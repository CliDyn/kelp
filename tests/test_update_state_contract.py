"""The module contract of auxiliary-stream fields and the hooks ``update_state`` and
``velocity_add``: ``FieldRequirement`` with streams, ``KernelSpec.statuses``,
``PropertySpec.restart`` and the integer fill values, and their checks in
``kelp.engine.registry.resolve_modules``.

Each test names the mutant of the source that turns it red.
"""
from __future__ import annotations

import dataclasses
import math
import warnings

import pytest

from kelp import api
from kelp.api import FieldRequirement, KernelSpec, PropertySpec
from kelp.core import properties
from kelp.core.properties import check_property_specs, fill_value
from kelp.engine import capabilities, registry
from kelp.engine.capabilities import RunFacts
from kelp.engine.registry import StreamField
from tests._module_probe import Probe, make_module
from tests._stage_probe import StageProbe
from tests._update_probe import UpdateProbe, UpdateProbeFrozen


@pytest.fixture
def sandbox(monkeypatch):
    """A registry with no runtime module; restored after the test."""
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    return monkeypatch


#: the streams of most tests: an atmosphere on a latitude-longitude grid, an ocean on the mesh
ATMOS = ("atmos", "cf_latlon", ("u10", "v10"))
OCEAN = ("ocean", "fesom2", ("chl",))


def _facts(streams=(ATMOS,), vertical="2d", time_dir=1.0, mesh="fesom2"):
    return RunFacts(backend="numba", mesh=mesh, vertical=vertical, integrator="rk4",
                    diffusion="off", composition=None, time_dir=time_dir,
                    aux_streams=tuple(streams))


def kern(*args):
    return args


def kern2(*args):
    return args


def _module(name, module_id, **kw):
    """make_module, with the proposal (ALIVE, NONE) when the module writes status.proposal."""
    cls = make_module(name, module_id, **kw)
    if "status.proposal" in kw.get("writes", ()):
        cls.proposals = lambda self: ((1, 0),)
    return cls


def _resolve(raw, facts):
    """resolve_modules with every warning turned into an error, so an unexpected one is seen."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return registry.resolve_modules(raw, facts)


# --- 1. a stream requirement is accepted ------------------------------------------------------

def test_stream_requirement_accepted(sandbox):
    """The conformance module's vector requirement on a configured stream resolves and is
    recorded with its limits; the module is the run's velocity writer.

    Mutant: the 3a refusal kept (every requirement but the masked primary "arrives in a later
    version") -> red (refused)."""
    registry.register_module(StageProbe)
    got = _resolve({"stage_probe": {"stream": "atmos", "units": "m s-1",
                                    "max_interval_s": 10800.0}}, _facts())
    assert got.stream_fields == (StreamField("stage_probe", 90, "atmos", "u10", "v10", None,
                                             "m s-1", "active_stage", 10800.0, None, None),)
    assert got.velocity_writers == ("stage_probe",)
    assert got.restart_free == () and got.frozen_backward == ()
    assert got.primary_mask is None


def test_runs_without_the_new_contract_resolve_as_before(sandbox):
    """A module with neither stream fields nor the new hooks gets the empty defaults.

    Mutant: velocity_writers filled from every writer of velocity.add -> red."""
    registry.register_module(Probe)
    got = _resolve({"probe": {}}, _facts(streams=()))
    assert (got.stream_fields, got.velocity_writers, got.restart_free,
            got.frozen_backward) == ((), (), (), ())


# --- 2. the refusals -------------------------------------------------------------------------

def _req(*args, **kw):
    return FieldRequirement(*args, **kw)


_U10_ACTIVE = _req("atmos", "u10", "active_stage", north="v10")
_CHL = _req("ocean", "chl", "passive_step")
_READ_U10 = ("field.u10", "field.v10", "field_ok.u10", "field_ok.v10")
_ADD = KernelSpec("velocity_add", kern, _READ_U10, ("du", "dv"))
_P = PropertySpec("p", "float64", initial=0.0, to_write=False)
_PHASE = PropertySpec("p", "float64", initial=0.0, restart=False)


def _update(inputs=("field.chl", "field_ok.chl"), outputs=("p",), fn=kern, **kw):
    return KernelSpec("update_state", fn, inputs, outputs, **kw)


def _post(inputs=("status0",), outputs=("status", "reason"), **kw):
    return KernelSpec("post_step", kern, inputs, outputs, **kw)


_REFUSALS = {
    "primary_passive": (
        dict(fields=(_req("primary", "temp", "passive_step"),)), (ATMOS,),
        "modules.f: field requirement FieldRequirement(stream='primary', var='temp', "
        "role='passive_step', evaluator=None, params=None, north=None, level=None, units=None, "
        "max_interval_s=None, warn_interval_s=None, source_var=None, depth_from=None, "
        "offset_const=None, cadence_key=None) reads the run's own output "
        "and needs source_var (the variable's name in the run's dataset)"),
    "unconfigured_stream": (
        dict(fields=(_CHL,)), (ATMOS,),
        "modules.f: the configuration has no data.aux_streams.ocean, from which the module "
        "reads the role 'chl'; valid: add that stream entry (configured: atmos)"),
    "missing_role": (
        dict(fields=(_req("atmos", "t2m", "passive_step"),)), (ATMOS,),
        "modules.f: data.aux_streams.atmos has no variable for the role 't2m', which the "
        "module reads; valid: add 't2m' under data.aux_streams.atmos.variables (it has u10, "
        "v10)"),
    "units_differ": (
        dict(fields=(_req("atmos", "u10", "passive_step", units="m s-1"),
                     _req("atmos", "u10", "active_stage", units="km h-1"))), (ATMOS,),
        "modules.f: the requirements of data.aux_streams.atmos role 'u10' differ in units: "
        "'m s-1' (module f) and 'km h-1' (module f); valid: the same north, level and units in "
        "every requirement of one role"),
    "vector_and_scalar": (
        dict(fields=(_U10_ACTIVE, _req("atmos", "v10", "passive_step"))), (ATMOS,),
        "modules.f: the role 'v10' of data.aux_streams.atmos is a vector component in a "
        "requirement of the module f and a scalar in one of the module f; valid: request it "
        "with its vector"),
    "field_without_ok": (
        dict(fields=(_CHL,), props=(_P,),
             kernels=(_update(inputs=("field.chl",)),)), (OCEAN,),
        "modules.f: kernel kern: reads field.chl without field_ok.chl; valid: both (the kernel "
        "decides what a missing sample means)"),
    "unread_requirement": (
        dict(fields=(_CHL,)), (OCEAN,),
        f"modules.f: field requirement {_CHL!r} is read by no kernel of the module; valid: a "
        "kernel input field.<role> or field_ok.<role> (of a velocity_add kernel for an "
        "active_stage field)"),
    "active_read_by_post_step": (
        dict(fields=(_U10_ACTIVE,), writes=("status.proposal",),
             kernels=(_post(inputs=("field.u10", "field_ok.u10")),)), (ATMOS,),
        "modules.f: kernel kern: reads field.u10, an active_stage field; a post_step kernel "
        "reads passive_step fields only"),
    "layer_in_2d": (
        dict(fields=(_CHL,), props=(_P,),
             kernels=(_update(inputs=("field.chl", "field_ok.chl", "layer")),)), (OCEAN,),
        "modules.f: kernel kern: reads layer; layer and layer_dz need a 3-D run, on_bed a "
        "3-D run on z-levels or on layers that follow the bottom"),
    "statuses_on_post_step": (
        dict(writes=("status.proposal",), kernels=(_post(statuses=("BEACHED",)),)), (),
        "modules.f: kernel kern: statuses are driven for update_state and field-kind "
        "velocity_lock kernels only; valid: "
        "statuses=('ALIVE',) on a post_step kernel"),
    "statuses_unknown": (
        dict(fields=(_CHL,), props=(_P,), kernels=(_update(statuses=("FROZEN",)),)), (OCEAN,),
        "modules.f: kernel kern: statuses entry 'FROZEN'; valid: ALIVE, SURFACED, SETTLED, "
        "BEACHED"),
    "statuses_empty": (
        dict(fields=(_CHL,), props=(_P,), kernels=(_update(statuses=()),)), (OCEAN,),
        "modules.f: kernel kern: statuses (); valid: a non-empty tuple of ALIVE, SURFACED, "
        "SETTLED, BEACHED, each once"),
    "statuses_twice": (
        dict(fields=(_CHL,), props=(_P,),
             kernels=(_update(statuses=("ALIVE", "BEACHED", "ALIVE")),)), (OCEAN,),
        "modules.f: kernel kern: statuses entry 'ALIVE' is given twice; valid: each status once"),
    "two_update_state": (
        dict(fields=(_CHL,), props=(_P,), kernels=(_update(), _update(fn=kern2))), (OCEAN,),
        "modules.f: two update_state kernels (kern, kern2); valid: at most one per module"),
    "velocity_add_outputs": (
        dict(fields=(_U10_ACTIVE,), writes=("velocity.add",),
             kernels=(KernelSpec("velocity_add", kern, _READ_U10, ("du",)),)), (ATMOS,),
        "modules.f: kernel kern: a velocity_add kernel has the outputs (du, dv) or (du, dv, "
        "fail), got ('du',)"),
    "velocity_add_without_resource": (
        dict(fields=(_U10_ACTIVE,), kernels=(_ADD,)), (ATMOS,),
        "modules.f: kernel kern: a velocity_add kernel needs the resource velocity.add in "
        "resources().writes"),
    "resource_without_velocity_add": (
        dict(writes=("velocity.add",)), (),
        "modules.f: writes velocity.add but has no velocity_add kernel; valid: a velocity_add "
        "kernel, or no velocity.add in resources().writes"),
    "restart_free_read": (
        dict(fields=(_CHL,), props=(_PHASE,), writes=("status.proposal",),
             kernels=(_update(), _post(inputs=("p",)))), (OCEAN,),
        "modules.f: kernel kern: property p is restart=False; a restart=False property has no "
        "reader in this version"),
    "restart_free_two_writers": (
        dict(fields=(_CHL,), props=(_PHASE,), writes=("status.proposal",),
             kernels=(_update(), _post(outputs=("status", "reason", "p")))), (OCEAN,),
        "modules.f: property 'p' (restart=False) is written by 2 kernels (kern, kern); valid: "
        "exactly one writer, an update_state kernel of the module"),
    "restart_free_init_writer": (
        dict(props=(_PHASE,), kernels=(KernelSpec("init_particles", kern, ("z",), ("p",)),)), (),
        "modules.f: property 'p' (restart=False) is written by the init_particles kernel kern; "
        "valid: exactly one writer, an update_state kernel of the module"),
    "restart_free_trajectory": (
        dict(props=(PropertySpec("p", "float64", initial=0.0, restart=False,
                                 scope="trajectory"),)), (),
        "modules.f: property 'p': restart=False needs scope 'record' (a value "
        "per record or per step, not continued after a restart)"),
    "field_of_another_module": (
        dict(fields=(_CHL,), props=(_P,),
             kernels=(_update(inputs=("field.chl", "field_ok.chl", "field.x",
                                      "field_ok.x")),)), (OCEAN,),
        "modules.f: kernel kern: reads field.x, which is no field of the module f; valid: "
        "field.chl, field_ok.chl"),
    "field_on_init": (
        dict(fields=(_CHL,), props=(_P,),
             kernels=(KernelSpec("init_particles", kern, ("field.chl", "field_ok.chl"),
                                 ("p",)),)), (OCEAN,),
        "modules.f: kernel kern: input 'field.chl' is not an input of the hook init_particles; "
        "valid: " + ", ".join(api.HOOK_INPUTS["init_particles"])
        + ", a property of the run, const.<name>, seed_column_<k> with k >= 7"),
    "update_writes_another_module": (
        dict(fields=(_CHL,), kernels=(_update(outputs=("probe_level",)),)), (OCEAN,),
        "modules.f: kernel kern: output 'probe_level' is a property of the module probe; valid: "
        "a property of the module f, or mask.<name>"),
    "geo_without_flag": (
        dict(fields=(_CHL,), props=(_P,),
             kernels=(_update(inputs=("field.chl", "field_ok.chl", "lon_geo")),)), (OCEAN,),
        "modules.f: kernel kern: reads lon_geo, which needs KernelSpec(..., needs_geo_pos=True)"),
}


@pytest.mark.parametrize("case", sorted(_REFUSALS))
def test_requirement_refusals(sandbox, case):
    """Each rule of the contract refused at resolution with its exact message, naming the
    module and, where one applies, the kernel.

    Mutants: each rule dropped -> red on its row (accepted, or refused later with another
    message); the repr of FieldRequirement without the new fields -> red (primary_passive)."""
    kw, streams, message = _REFUSALS[case]
    registry.register_module(_module("f", 50, **kw))
    raw = {"f": {}}
    if case == "update_writes_another_module":
        registry.register_module(Probe)
        raw["probe"] = {}
    with pytest.raises(ValueError) as exc:
        _resolve(raw, _facts(streams=streams))
    assert str(exc.value) == message


@pytest.mark.parametrize("kw,exc_type,message", [
    (dict(level="bottom"), ValueError, "FieldRequirement.level: 'bottom'; valid: None or 'top'"),
    (dict(max_interval_s=3600.0, warn_interval_s=7200.0), ValueError,
     "FieldRequirement.warn_interval_s: 7200.0 is above max_interval_s 3600.0; valid: "
     "warn_interval_s <= max_interval_s"),
    (dict(max_interval_s=0.0), ValueError,
     "FieldRequirement.max_interval_s: 0.0; valid: a positive finite number of seconds"),
    (dict(warn_interval_s=math.inf), ValueError,
     "FieldRequirement.warn_interval_s: inf; valid: a positive finite number of seconds"),
    (dict(max_interval_s=True), TypeError,
     "FieldRequirement.max_interval_s: True (bool); valid: a positive finite number of seconds"),
    (dict(north="u10"), ValueError,
     "FieldRequirement.north: 'u10' is the requirement's var; valid: the north component's "
     "role"),
    (dict(units=3), TypeError, "FieldRequirement.units: 3 (int); valid: a str or None"),
])
def test_requirement_shape_refused(kw, exc_type, message):
    """The requirement checks its own new fields.  Mutants: the level check, the limit checks,
    ``warn <= max`` or ``north != var`` dropped -> red on its row."""
    with pytest.raises(exc_type) as exc:
        FieldRequirement("atmos", "u10", "active_stage", **kw)
    assert str(exc.value) == message


def test_requirement_limits_stored_as_float():
    """An integer limit is kept as a float, so equal requirements compare and hash alike.
    Mutant: the value kept as given -> red (type int)."""
    req = FieldRequirement("atmos", "u10", "active_stage", max_interval_s=10800,
                           warn_interval_s=3600)
    assert type(req.max_interval_s) is float and type(req.warn_interval_s) is float
    assert req == FieldRequirement("atmos", "u10", "active_stage", max_interval_s=10800.0,
                                   warn_interval_s=3600.0)
    assert FieldRequirement("atmos", "u10", "active_stage", level="top").level == "top"


def test_update_probe_resolves_with_its_records(sandbox):
    """The update_state test module resolves: its field, its restart=False property, the
    statuses it runs on and both kernels.  Mutant: restart_free not recorded -> red."""
    registry.register_module(UpdateProbe)
    got = _resolve({"update_probe": {"phase_dtype": "float64", "statuses": ["ALIVE", "BEACHED"],
                                     "geo": True}}, _facts(streams=(OCEAN,)))
    assert got.stream_fields == (StreamField("update_probe", 91, "ocean", "chl", None, None, None,
                                             "passive_step", None, None, None),)
    assert got.restart_free == (("update_probe", "up_phase"),)
    assert got.velocity_writers == ()
    kernels = got.modules[0].kernels
    assert [k.hook for k in kernels] == ["update_state", "post_step"]
    assert kernels[0].statuses == ("ALIVE", "BEACHED")


def test_layer_inputs_in_3d(sandbox, monkeypatch):
    """``layer`` and ``layer_dz`` are inputs of a 3-D run, refused in 2-D; ``on_bed`` is refused on
    sigma too, where the capability row of the run is told first.  Mutants: the condition dropped
    -> red (2-D accepted); the input refused before the capability matrix -> red; ``on_bed``
    accepted on sigma -> red."""
    registry.register_module(UpdateProbe)
    raw = {"update_probe": {"phase_dtype": "float64", "layers": True, "post": False}}
    got = _resolve(raw, _facts(streams=(OCEAN,), vertical="z_level"))
    assert "layer_dz" in got.modules[0].kernels[0].inputs
    with pytest.raises(ValueError, match="row 'fesomc_sigma'"):
        _resolve(raw, _facts(streams=(OCEAN,), vertical="sigma", mesh="fesomc"))
    with pytest.raises(ValueError, match="layer and layer_dz need a 3-D run"):
        _resolve(raw, _facts(streams=(OCEAN,), vertical="2d"))
    monkeypatch.setattr(capabilities, "check_capabilities", lambda *a, **k: {})
    registry.register_module(_module("f", 50, fields=(_CHL,), props=(_P,), kernels=(
        _update(inputs=("field.chl", "field_ok.chl", "on_bed")),)))
    with pytest.raises(ValueError, match="reads on_bed; .* on_bed a 3-D run on z-levels or on layers"):
        _resolve({"f": {}}, _facts(streams=(OCEAN,), vertical="sigma", mesh="fesomc"))


def test_passive_field_read_by_velocity_add_and_post_step(sandbox):
    """A passive field may be read by a velocity_add kernel (the held step-start sample) and by
    a post_step kernel; a field requested in both roles is read through the active one by the
    velocity_add kernel and through the passive one by update_state.  Mutant: field inputs
    refused on post_step -> red."""
    passive = _req("atmos", "u10", "passive_step", north="v10")
    registry.register_module(_module(
        "a", 50, fields=(passive,), writes=("velocity.add", "status.proposal"),
        kernels=(_ADD, _post(inputs=("field.v10", "field_ok.v10")))))
    got = _resolve({"a": {}}, _facts())
    assert [f.kind for f in got.stream_fields] == ["passive_step"]
    registry.register_module(make_module(
        "b", 51, fields=(_U10_ACTIVE, passive), props=(_P,), writes=("velocity.add",),
        kernels=(_ADD, _update(inputs=("field_ok.u10",)))))
    got = _resolve({"b": {}}, _facts())
    assert [f.kind for f in got.stream_fields] == ["active_stage", "passive_step"]
    # without the passive requirement the update_state kernel has no sample to read
    registry.register_module(make_module(
        "c", 52, fields=(_U10_ACTIVE,), props=(_P,), writes=("velocity.add",),
        kernels=(_ADD, _update(inputs=("field_ok.u10",)))))
    with pytest.raises(ValueError) as exc:
        _resolve({"c": {}}, _facts())
    assert str(exc.value) == ("modules.c: kernel kern: reads field_ok.u10, an active_stage "
                              "field; an update_state kernel reads passive_step fields only")


# --- 3. a field_ok-only reader ---------------------------------------------------------------

def test_field_ok_only_reader_counts(sandbox):
    """An update_state kernel that reads only ``field_ok.ust0`` (a counter of missing samples)
    is a reader of the vector requirement; it writes a trajectory-scope int32 property.

    Mutant: the reader rule counts only field.<v> -> red (refused as read by no kernel)."""
    counter = PropertySpec("missing", "int32", initial=0, scope="trajectory")
    waves = ("waves", "cf_latlon", ("ust0", "vst0"))
    registry.register_module(make_module(
        "s", 50, props=(counter,),
        fields=(_req("waves", "ust0", "passive_step", north="vst0", units="m s-1"),),
        kernels=(_update(inputs=("missing", "field_ok.ust0"), outputs=("missing",)),)))
    got = _resolve({"s": {}}, _facts(streams=(waves,)))
    assert got.stream_fields[0].north == "vst0"
    registry.register_module(UpdateProbe)
    got = _resolve({"update_probe": {"kernel": "counter"}}, _facts(streams=(OCEAN,)))
    assert got.restart_free == ()


# --- 4. stream use ---------------------------------------------------------------------------

def test_unused_stream_and_role(sandbox):
    """A stream no module names is refused; a role no module names is left out of
    stream_fields without a word here (the warning comes once, where the run opens its
    streams).  Mutants: the stream check dropped -> red (accepted); a warning at every
    resolution -> red."""
    registry.register_module(UpdateProbe)
    raw = {"update_probe": {"phase_dtype": "float64"}}
    with pytest.raises(ValueError) as exc:
        _resolve(raw, _facts(streams=(OCEAN, ATMOS)))
    assert str(exc.value) == "data.aux_streams.atmos is read by no module; remove it"
    ocean = ("ocean", "fesom2", ("chl", "temp"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = registry.resolve_modules(raw, _facts(streams=(ocean,)))
    assert [f.role for f in got.stream_fields] == ["chl"]


# --- 5. the stream evaluator forms -----------------------------------------------------------

ICE = ("ice", "fesom2", ("u", "v", "a_ice", "m_ice"))
_ICE_MASKED = _req("ice", "a_ice", "active_stage", evaluator="masked_uv", params={"floor": 0.15})


def test_evaluator_forms_expand_then_refuse(sandbox):
    """A ``masked_uv`` requirement on a mesh stream expands into the vector (u, v) and the
    scalar concentration, a ``conc_at`` requirement into its scalar; both are exempt from the
    reader rule (no kernel reads them); the run resolves with the stream as its ice source
    (the core evaluates both).  On a latitude-longitude stream the evaluator is refused;
    another evaluator arrives later.

    Mutants: the expansion without the vector -> red; the reader rule applied to them -> red
    (refused as read by no kernel); the old last refusal kept -> red (refused)."""
    conc = _req("ice", "m_ice", "passive_step", evaluator="conc_at", params={"volume": 1.0})
    assert registry._expand_stream_fields("ice_mod", 50, _ICE_MASKED) == (
        StreamField("ice_mod", 50, "ice", "u", "v", None, None, "active_stage", None, None,
                    "masked_uv"),
        StreamField("ice_mod", 50, "ice", "a_ice", None, None, None, "active_stage", None, None,
                    "masked_uv"))
    assert registry._expand_stream_fields("ice_mod", 50, conc) == (
        StreamField("ice_mod", 50, "ice", "m_ice", None, None, None, "passive_step", None, None,
                    "conc_at"),)
    registry.register_module(make_module("ice_mod", 50, fields=(_ICE_MASKED, conc)))
    resolved = _resolve({"ice_mod": {}}, _facts(streams=(ICE,)))
    assert resolved.ice_source == registry.IceSource(
        module="ice_mod", kind="stream", stream="ice", conc="a_ice", floor=0.15,
        thick="m_ice", thick_is_volume=True)
    assert resolved.primary_mask is None
    assert [f.evaluator for f in resolved.stream_fields] == ["masked_uv", "masked_uv",
                                                             "conc_at"]
    # the expanded roles must exist
    with pytest.raises(ValueError) as exc:
        _resolve({"ice_mod": {}}, _facts(streams=(("ice", "fesom2", ("u", "a_ice", "m_ice")),)))
    assert str(exc.value) == (
        "modules.ice_mod: data.aux_streams.ice has no variable for the role 'v', which the "
        "module reads; valid: add 'v' under data.aux_streams.ice.variables (it has a_ice, "
        "m_ice, u)")
    with pytest.raises(ValueError) as exc:
        _resolve({"ice_mod": {}}, _facts(streams=(("ice", "cf_latlon", ICE[2]),)))
    assert str(exc.value) == (
        "modules.ice_mod: the ice velocity (roles 'u', 'v', 'a_ice') of data.aux_streams.ice "
        "must be on the run's own mesh, and the stream has the reader cf_latlon; valid: an aux "
        "stream with the reader of the run's mesh (fesom2, healpix, or one with velocities on the "
        "cell sides)")
    foo = dataclasses.replace(_ICE_MASKED, evaluator="foo")
    registry.register_module(make_module("other", 51, fields=(foo,)))
    with pytest.raises(ValueError) as exc:
        _resolve({"other": {}}, _facts(streams=(ICE,)))
    assert str(exc.value) == (f"modules.other: field requirement {foo!r}: evaluator 'foo' on "
                              "stream 'ice' arrives in a later version of KELP")


# --- 6. the driven hooks ---------------------------------------------------------------------

def test_driven_hooks_and_inputs():
    """``update_state`` and ``velocity_add`` are driven with the fixed inputs of the contract;
    ``base_velocity`` is not (``velocity_lock`` and ``post_resolve``:
    ``tests/test_module_lock_contract.py``).

    Mutant: a hook added to HOOK_INPUTS but not to DRIVEN_HOOKS -> red."""
    assert registry.DRIVEN_HOOKS == frozenset(api.HOOK_INPUTS)
    assert {"update_state", "velocity_add"} <= registry.DRIVEN_HOOKS
    assert not {"base_velocity"} & registry.DRIVEN_HOOKS
    assert api.HOOK_INPUTS["update_state"] == (
        "t", "age", "dt", "time_dir", "g", "z", "lon", "lat", "lon_geo", "lat_geo", "n_j2000",
        "status", "reason", "layer", "layer_dz", "on_bed", "pid", "release_g", "seed", "real_id",
        "module_id", "under_ice")
    assert api.HOOK_INPUTS["velocity_add"] == (
        "t", "age", "dt", "time_dir", "stage", "c_stage", "lon", "lat", "z", "lon_geo",
        "lat_geo", "u_base", "v_base", "status")
    assert registry.VELOCITY_WRITER_HOOKS == ("velocity_add", "velocity_lock")
    assert registry._STATUS_HOOKS == frozenset({"update_state"})


# --- 7. integer properties -------------------------------------------------------------------

def test_integer_property_spec_checks():
    """A record-scope integer property with flags passes; an initial value or a flag equal to
    the dtype's fill is refused; the fill values are netCDF's defaults.

    Mutants: the fill table off by one (``uint8: 254``) -> red; the flags rule kept to
    trajectory scope -> red (the property refused)."""
    phase = PropertySpec("dvm_phase", "uint8", initial=0, restart=False,
                         flags=((0, "night"), (1, "day")))
    assert check_property_specs([phase]) == (phase,)
    with pytest.raises(ValueError) as exc:
        check_property_specs([dataclasses.replace(phase, initial=255)])
    assert str(exc.value) == ("property 'dvm_phase': initial equals the fill 255 of a uint8 "
                              "record (the value where a record has none); valid: another "
                              "initial value")
    with pytest.raises(ValueError) as exc:
        check_property_specs([dataclasses.replace(phase, flags=((255, "x"),))])
    assert str(exc.value) == ("property 'dvm_phase': flag value 255 equals the fill 255 of a "
                              "uint8 record; valid: another flag value")
    assert properties.NC_FILL == {"int8": -127, "uint8": 255, "int32": -2147483647,
                                  "int64": -9223372036854775806}
    assert [fill_value(PropertySpec("p", d)) for d in ("uint8", "int8", "int32", "int64")] == [
        255, -127, -2147483647, -9223372036854775806]
    assert fill_value(PropertySpec("p", "float64")) is None
    assert fill_value(PropertySpec("p", "float32")) is None
    # an integer property not written per record keeps every initial value (no fill)
    quiet = PropertySpec("q", "uint8", initial=255, to_write=False)
    assert check_property_specs([quiet]) == (quiet,)
    with pytest.raises(ValueError, match="restart 1; valid: True or False"):
        check_property_specs([PropertySpec("q", "float64", restart=1)])


# --- 8. FREEZE_STATE in a backward run -------------------------------------------------------

def test_frozen_backward_listed(sandbox):
    """A FREEZE_STATE module with an update_state kernel is listed in a backward run only.
    Mutants: the direction ignored -> red (listed forward); the policy ignored -> red."""
    registry.register_module(UpdateProbeFrozen)
    registry.register_module(UpdateProbe)
    raw = {"update_probe_frozen": {"phase_dtype": "float64"}}
    got = _resolve(raw, _facts(streams=(OCEAN,), time_dir=-1.0))
    assert got.frozen_backward == ("update_probe_frozen",)
    got = _resolve(raw, _facts(streams=(OCEAN,), time_dir=1.0))
    assert got.frozen_backward == ()
    got = _resolve({"update_probe": {"phase_dtype": "float64"}},
                   _facts(streams=(OCEAN,), time_dir=-1.0))
    assert got.frozen_backward == ()


# --- 9. the API surface ----------------------------------------------------------------------

def test_api_surface_new_fields():
    """The new fields are appended at the end with defaults, so existing positional
    constructions are unchanged.  Mutant: a field inserted before the old ones -> red."""
    names = [f.name for f in dataclasses.fields(FieldRequirement)]
    assert names == ["stream", "var", "role", "evaluator", "params", "north", "level", "units",
                     "max_interval_s", "warn_interval_s", "source_var", "depth_from", "offset_const",
                     "cadence_key"]
    names = [f.name for f in dataclasses.fields(KernelSpec)]
    assert names == ["hook", "function", "inputs", "outputs", "needs_geo_pos", "write_when",
                     "statuses", "vel_lock_kind"]
    assert KernelSpec("post_step", print).statuses == ("ALIVE",)
    names = [f.name for f in dataclasses.fields(PropertySpec)]
    assert names == ["name", "dtype", "shape_tail", "initial", "units", "standard_name",
                     "long_name", "to_write", "scope", "flags", "comment", "restart",
                     "initial_from", "reset"]
    assert PropertySpec("p", "float64").restart is True
    names = [f.name for f in dataclasses.fields(RunFacts)][-4:]
    assert names == ["aux_streams", "sigma_mean", "sample_interp", "maps"]
    assert RunFacts("numba", "fesom2", "2d", "rk4", "off", None, 1.0).describe() == (
        "backend numba, mesh fesom2, vertical 2d, integrator rk4, diffusion off")


def test_run_facts_streams_and_uv_vertical():
    """``run_facts`` reads the stream names, readers and roles and ``mode.uv_vertical``.
    Mutant: the roles read from the variable names -> red."""
    from types import SimpleNamespace
    from kelp.core.config import AppConfig, MeshConfig, ModeConfig
    from kelp.engine.capabilities import run_facts
    cfg = AppConfig(mesh=MeshConfig(type="fesom2"), mode=ModeConfig(uv_vertical="layer"))
    assert run_facts(cfg).aux_streams == () and run_facts(cfg).uv_vertical == "layer"
    var = SimpleNamespace(role="swr", names=("avg_snswrf",), units=None)
    stream = SimpleNamespace(name="atmos", reader="cf_latlon", variables=(var,))
    cfg.data.aux_streams = {"atmos": stream}
    assert run_facts(cfg).aux_streams == (("atmos", "cf_latlon", ("swr",)),)


# --- kelp info and the probes ----------------------------------------------------------------

def test_info_lines_fields(sandbox):
    """A module with stream fields gets a ``fields:`` line after its properties; a module
    without keeps its block (``tests/test_module_registry.py::test_info_lines``).
    Mutant: the line left out -> red."""
    registry.register_module(StageProbe)
    got = _resolve({"stage_probe": {"stream": "atmos", "units": "m s-1"}}, _facts())
    lines = registry.info_lines(got)
    assert "      fields:        atmos u10/v10 active_stage [m s-1]" in lines
    assert lines.index("      fields:        atmos u10/v10 active_stage [m s-1]") == 3


def test_probe_kernels_follow_the_kernel_rules():
    """The kernels of the two test modules follow the rules of module kernels (ops only, no
    control flow, no allocation), so the generated drivers can compile them.  Mutant: an ``if``
    in a probe kernel -> red."""
    import tests._stage_probe as stage
    import tests._update_probe as update
    from tests.test_physics_ast import check_module
    assert check_module(stage) == []
    assert check_module(update) == []
