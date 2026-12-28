"""The module contract of the velocity lock, ``post_resolve``, ``status.initial`` and the ice
source: the reason code ``FROZEN_IN``, the two new driven hooks and their inputs,
``KernelSpec.vel_lock_kind``, the outputs of the new hooks, the ``restart=False`` reader
pattern, the optional methods ``initial_pairs`` and ``capability_name``, the requirement
forms of ``masked_uv`` and ``conc_at`` and :class:`kelp.engine.registry.IceSource`, as
``kelp.engine.registry.resolve_modules`` checks them.

Each test names in its docstring the change of the source that turns it red.
"""
from __future__ import annotations

import dataclasses
import warnings

import numpy as np
import pytest

from kelp import api
from kelp.api import FieldRequirement, KernelSpec, PropertySpec
from kelp.core.particles import (ParticleStatus, StatusReason, count_failure_reasons,
                                 failure_reason_to_string)
from kelp.engine import capabilities, registry
from kelp.engine.capabilities import CapabilityRow, RunFacts
from tests._module_probe import make_module


@pytest.fixture
def sandbox(monkeypatch):
    """A registry with no runtime module; restored after the test."""
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    return monkeypatch


@pytest.fixture
def no_last_refusal(sandbox):
    """Resolution without its last check, the refusal of the stream evaluator forms, which
    stays until the core evaluates them; every earlier check runs."""
    sandbox.setattr(registry, "_refuse_stream_evaluators", lambda fields: None, raising=False)
    return sandbox


#: an ice stream on the run's mesh: velocity and concentration, and with a volume per area
ICE = ("ice", "fesom2", ("u", "v", "a_ice"))
ICE_T = ("ice", "fesom2", ("u", "v", "a_ice", "m_ice"))
#: the facts a masked primary field accepts (pure-ice mode)
_PURE = dict(uv_interp="barycentric", pchip=False, sigma_layer=None,
             healpix_geometry="dual", on_exhausted="stop", var_uv_set=True,
             clock_declared=True, wet_mask_vars_set=False)

MASKED = FieldRequirement("ice", "a_ice", "active_stage", evaluator="masked_uv",
                          params={"floor": 0.01})
THICK = FieldRequirement("ice", "m_ice", "passive_step", evaluator="conc_at",
                         params={"volume": 1.0})
P_MASKED = FieldRequirement("primary", "a_ice", "active_stage", evaluator="masked_uv",
                            params={"floor": 0.01})
P_THICK = FieldRequirement("primary", "m_ice", "passive_step", evaluator="conc_at",
                           params={"volume": 1.0})


def _facts(streams=(ICE,), integrator="rk2", **kw):
    return RunFacts(backend="numba", mesh="fesom2", vertical="2d", integrator=integrator,
                    diffusion="off", composition=None, time_dir=1.0,
                    aux_streams=tuple(streams), **kw)


def _pure_facts():
    return _facts(streams=(), integrator="rk4", **_PURE)


def kern(*args):
    return args


def kern2(*args):
    return args


def _resolve(raw, facts=None):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return registry.resolve_modules(raw, _facts() if facts is None else facts)


def _refused(raw, facts=None) -> str:
    with pytest.raises(ValueError) as exc:
        _resolve(raw, facts)
    return str(exc.value)


def _lock(outputs=("alpha",), kind="state", inputs=("status", "reason"), fn=kern, **kw):
    return KernelSpec("velocity_lock", fn, tuple(inputs), tuple(outputs), vel_lock_kind=kind,
                      **kw)


def _lock_module(name="lk", module_id=50, *, kernels=None, writes=("velocity.lock",),
                 fields=(MASKED,), props=()):
    return make_module(name, module_id, kernels=(_lock(),) if kernels is None else kernels,
                       writes=writes, fields=fields, props=props)


def _resolve_kernel(name="pr", module_id=50, *, kernels, props=(), fields=(MASKED,),
                    writes=(), proposals=None):
    cls = make_module(name, module_id, kernels=kernels, props=props, fields=fields,
                      writes=writes)
    if proposals is not None:
        cls.proposals = lambda self: proposals
    registry.register_module(cls)
    return cls


# --- 1. the reason code ---------------------------------------------------------------------

def test_frozen_in_code():
    """``FROZEN_IN`` is reason 11 after ``GROUNDED``, named ``frozen_in``, and the reason
    summary counts it.

    Red on the old source: ``StatusReason`` has no ``FROZEN_IN`` (AttributeError)."""
    assert int(StatusReason.FROZEN_IN) == 11
    assert [int(r) for r in StatusReason][10:12] == [10, 11]
    assert failure_reason_to_string(11) == "frozen_in"
    reasons = np.array([0, 11, 0], dtype=np.int8)
    counts = count_failure_reasons(reasons)
    assert counts["frozen_in"] == 1
    assert list(counts)[-1] == "frozen_in"
    assert "frozen_in" not in count_failure_reasons(np.zeros(3, np.int8))


# --- 2. the driven hooks ----------------------------------------------------------------------

def test_driven_hooks():
    """``velocity_lock`` and ``post_resolve`` are driven, with the fixed inputs of the
    contract (the last ten of ``velocity_lock`` for a kernel of kind ``field`` only);
    ``post_step`` gains the five ice inputs and, at the end, the four inputs of the step.

    Red on the old source: neither hook in ``DRIVEN_HOOKS`` nor in ``HOOK_INPUTS``."""
    assert {"velocity_lock", "post_resolve"} <= registry.DRIVEN_HOOKS
    assert registry.DRIVEN_HOOKS == frozenset(api.HOOK_INPUTS)
    assert set(api.KNOWN_HOOKS) - registry.DRIVEN_HOOKS == {"base_velocity"}
    assert api.HOOK_INPUTS["velocity_lock"] == (
        "t", "g", "dt", "time_dir", "status", "reason", "pid", "release_g", "real_id",
        "module_id", "stage", "c_stage", "lon", "lat", "z", "lock_conc", "lock_conc_ok",
        "lock_uv_ok", "lock_thick", "lock_thick_ok")
    assert api.HOOK_INPUTS["post_resolve"] == (
        "t", "g", "dt", "time_dir", "status_base", "reason_base", "status0", "reason0",
        "status", "reason", "lon", "lat", "lon_geo", "lat_geo", "pid", "release_g", "seed",
        "real_id", "module_id", "ice_conc", "ice_conc_ok", "ice_speed", "ice_all_masked",
        "ice_end_all_masked", "ice_outside", "ice_conc0", "ice_conc0_ok", "ice_thick",
        "ice_thick_ok", "ice_thick0", "ice_thick0_ok")
    assert api.HOOK_INPUTS["post_step"][-11:-1] == (
        "ice_end_all_masked", "ice_thick", "ice_thick_ok", "ice_thick0", "ice_thick0_ok",
        "u_start", "v_start", "eta_nn", "held", "slid")
    assert api.HOOK_INPUTS["post_step"][:-11] == (
        "t", "age", "dt", "time_dir", "z", "lon", "lat", "pid", "release_g", "g", "seed",
        "real_id", "module_id", "z_top", "z_bot", "bed_layer_dz", "bed_layer_share", "status0", "reason0", "status",
        "reason",
        "ice_conc", "ice_conc_ok", "ice_conc0", "ice_conc0_ok", "ice_speed", "ice_all_masked",
        "ice_outside", "coastal", "depth_nn", "lon_geo", "lat_geo", "cal_md0", "cal_md",
        "cal_dyear")
    assert "post_resolve" in registry._GEO_HOOKS
    assert "reason_base" in registry.REASON_INPUTS
    assert [f.name for f in dataclasses.fields(KernelSpec)][-1] == "vel_lock_kind"
    assert KernelSpec("post_step", print).vel_lock_kind is None


# --- 3. vel_lock_kind and the outputs of a lock -----------------------------------------------

_KH_WRITES = ("velocity.lock", "diffusion.kh_scale")


_LOCK_CASES = [
    ("field_kh_output", lambda: (_lock(outputs=("alpha", "kh_scale"), kind="field"),),
     _KH_WRITES,
     "modules.lk: kernel kern: a velocity lock of kind field has no kh_scale output in this "
     "version of KELP; a kh_scale that changes with position needs a drift term (Kh times its "
     "gradient) that KELP does not have; valid: no kh_scale output (horizontal diffusion "
     "unchanged), or vel_lock_kind state"),
    ("field_kh_resource", lambda: (_lock(kind="field"),), _KH_WRITES,
     "modules.lk: kernel kern: the module writes diffusion.kh_scale, which a velocity lock of "
     "kind field does not give; valid: no diffusion.kh_scale in resources().writes, or "
     "vel_lock_kind state"),
    ("field_outputs", lambda: (_lock(outputs=("beta",), kind="field"),), ("velocity.lock",),
     "modules.lk: kernel kern: a velocity_lock kernel of kind field has the output (alpha), "
     "got ('beta',)"),
    ("field_statuses_beached", lambda: (_lock(kind="field", statuses=("BEACHED",)),),
     ("velocity.lock",),
     "modules.lk: kernel kern: statuses ('BEACHED',); valid: a non-empty set of ALIVE, "
     "SURFACED for vel_lock_kind field"),
    ("field_statuses_dup", lambda: (_lock(kind="field", statuses=("ALIVE", "ALIVE")),),
     ("velocity.lock",),
     "modules.lk: kernel kern: statuses ('ALIVE', 'ALIVE'); valid: a non-empty set of ALIVE, "
     "SURFACED for vel_lock_kind field"),
    ("field_statuses_empty", lambda: (_lock(kind="field", statuses=()),), ("velocity.lock",),
     "modules.lk: kernel kern: statuses (); valid: a non-empty set of ALIVE, SURFACED for "
     "vel_lock_kind field"),
    ("state_statuses", lambda: (_lock(statuses=("SURFACED",)),), ("velocity.lock",),
     "modules.lk: kernel kern: statuses are driven for update_state and field-kind "
     "velocity_lock kernels only; valid: "
     "statuses=('ALIVE',) on a velocity_lock kernel"),
    *((f"state_reads_{x}", lambda x=x: (_lock(inputs=("status", x)),), ("velocity.lock",),
       f"modules.lk: kernel kern: input {x} is read only by a velocity lock of kind field; "
       "valid: t, g, dt, time_dir, status, reason, pid, release_g, real_id, module_id, the "
       "module's properties and constants")
      for x in ("stage", "c_stage", "lon", "lat", "z", "lock_conc", "lock_conc_ok",
                "lock_uv_ok")),
    ("missing_kind", lambda: (_lock(kind=None),), ("velocity.lock",),
     "modules.lk: kernel kern: vel_lock_kind: None; valid: state, field"),
    ("other_kind", lambda: (_lock(kind="x"),), ("velocity.lock",),
     "modules.lk: kernel kern: vel_lock_kind: 'x'; valid: state, field"),
    ("kind_on_post_step",
     lambda: (_lock(), KernelSpec("post_resolve", kern2, ("status",), (), vel_lock_kind="state")),
     ("velocity.lock",),
     "modules.lk: kernel kern2: vel_lock_kind is only for velocity_lock kernels"),
    ("alpha_without_resource", lambda: (_lock(),), (),
     "modules.lk: kernel kern: output alpha needs the resource velocity.lock in "
     "resources().writes"),
    ("kh_without_resource", lambda: (_lock(outputs=("alpha", "kh_scale")),), ("velocity.lock",),
     "modules.lk: kernel kern: output kh_scale needs the resource diffusion.kh_scale in "
     "resources().writes"),
    ("kh_resource_without_output", lambda: (_lock(),), _KH_WRITES,
     "modules.lk: kernel kern: the module writes diffusion.kh_scale, so its velocity_lock "
     "kernel has the output kh_scale; valid: the outputs (alpha, kh_scale), or no "
     "diffusion.kh_scale in resources().writes"),
    ("bad_outputs", lambda: (_lock(outputs=("kh_scale", "alpha")),), _KH_WRITES,
     "modules.lk: kernel kern: a velocity_lock kernel of kind state has the outputs (alpha) "
     "or (alpha, kh_scale), got ('kh_scale', 'alpha')"),
    ("two_locks", lambda: (_lock(), _lock(fn=kern2)), ("velocity.lock",),
     "modules.lk: two velocity_lock kernels (kern, kern2); valid: at most one per module"),
    ("write_when", lambda: (_lock(write_when=(("a", "mask.a"),)),), ("velocity.lock",),
     "modules.lk: kernel kern: write_when is driven for post_step, update_state and "
     "post_resolve kernels only; valid: "
     "write_when=() on a velocity_lock kernel"),
]


@pytest.mark.parametrize("case,kernels,writes,message", _LOCK_CASES,
                         ids=[c[0] for c in _LOCK_CASES])
def test_vel_lock_kind_rules(no_last_refusal, case, kernels, writes, message):
    """Each rule of the kind, the outputs, the statuses, the inputs and the resources of a lock
    refused with its message (the accepted forms: :func:`test_vel_lock_state_accepted`,
    :func:`test_vel_lock_field_accepted`).

    Red on the old source: ``velocity_lock`` is not driven (every case refused with "hook
    'velocity_lock' is not driven"); mutants: the ``kh_scale`` resource rule one-sided
    (``diffusion.kh_scale`` with the outputs ``("alpha",)`` accepted) -> the case
    ``kh_resource_without_output`` red."""
    registry.register_module(_lock_module(kernels=kernels(), writes=writes))
    assert _refused({"lk": {}}) == message


def test_vel_lock_state_accepted(no_last_refusal):
    """A state lock with ``("alpha",)`` and one with ``("alpha", "kh_scale")`` and both
    resources resolve; the module is the run's lock writer and a velocity writer.

    Red on the old source: the hook is not driven."""
    registry.register_module(_lock_module(kernels=(_lock(outputs=("alpha", "kh_scale")),),
                                          writes=_KH_WRITES))
    got = _resolve({"lk": {}})
    assert got.lock_writer == "lk"
    assert got.velocity_writers == ("lk",)
    assert got.needs_reasons is True          # the kernel reads reason
    registry.register_module(_lock_module("lk2", 51))
    got = _resolve({"lk2": {}})
    assert got.lock_writer == "lk2"


def test_vel_lock_field_accepted(no_last_refusal):
    """A field lock with the output ``alpha`` resolves with each set of statuses and with the
    stage inputs; the result says so (``field_lock``), and a state lock's does not.

    Red on the old source: the kind is refused ("arrives in a later version")."""
    for n, statuses in enumerate((("ALIVE",), ("SURFACED",), ("ALIVE", "SURFACED"))):
        name = f"fl{n}"
        registry.register_module(_lock_module(name, 50 + n, kernels=(
            _lock(kind="field", statuses=statuses,
                  inputs=("stage", "c_stage", "lon", "lat", "z", "lock_conc", "lock_conc_ok",
                          "lock_uv_ok", "status")),)))
        got = _resolve({name: {}})
        assert got.lock_writer == name and got.velocity_writers == (name,)
        assert got.field_lock is True
    registry.register_module(_lock_module("st", 60))
    assert _resolve({"st": {}}).field_lock is False


# --- 4. the lock needs the ice velocity -------------------------------------------------------

def test_lock_needs_masked_uv(no_last_refusal):
    """A lock writer in a run without a ``masked_uv`` requirement is refused with the message;
    with one in another module it resolves.

    Red on the old source: the hook is not driven (another message)."""
    registry.register_module(_lock_module(fields=()))
    assert _refused({"lk": {}}, _facts(streams=())) == (
        "modules.lk: velocity_lock needs the ice velocity: a masked_uv field requirement")
    registry.register_module(make_module("ice", 51, fields=(MASKED,)))
    got = _resolve({"lk": {}, "ice": {}})
    assert got.lock_writer == "lk" and got.ice_source.module == "ice"


# --- 5. the outputs of post_resolve ------------------------------------------------------------

def test_post_resolve_outputs(no_last_refusal):
    """A ``status`` output refused; a second ``post_resolve`` kernel in one module refused;
    ``write_when`` accepted; ``lon_geo`` without ``needs_geo_pos`` refused (the message of the
    other hooks), with it accepted.

    Red on the old source: ``post_resolve`` is not driven; mutant: ``post_resolve`` left out
    of ``_GEO_HOOKS`` -> the accepted geographic kernel red."""
    props = ("q",)
    registry.register_module(make_module("a", 50, props=props, kernels=(
        KernelSpec("post_resolve", kern, ("status", "q"), ("status", "q")),)))
    assert _refused({"a": {}}, _facts(streams=())) == (
        "modules.a: kernel kern: a post_resolve kernel writes properties of its module and "
        "write masks only, got ('status', 'q'); valid: no status, reason or z")
    registry.register_module(make_module("b", 51, props=props, kernels=(
        KernelSpec("post_resolve", kern, ("status",), ("q",)),
        KernelSpec("post_resolve", kern2, ("status",), ("q",)))))
    assert _refused({"b": {}}, _facts(streams=())) == (
        "modules.b: two post_resolve kernels (kern, kern2); valid: at most one per module")
    registry.register_module(make_module("c", 52, props=props, kernels=(
        KernelSpec("post_resolve", kern, ("status", "q"), ("q", "mask.q"),
                   write_when=(("q", "mask.q"),)),)))
    got = _resolve({"c": {}}, _facts(streams=()))
    assert [k.hook for k in got.modules[0].kernels] == ["post_resolve"]
    registry.register_module(make_module("d", 53, props=props, kernels=(
        KernelSpec("post_resolve", kern, ("lon_geo",), ("q",)),)))
    assert _refused({"d": {}}, _facts(streams=())) == (
        "modules.d: kernel kern: reads lon_geo, which needs KernelSpec(..., "
        "needs_geo_pos=True)")
    registry.register_module(make_module("e", 54, props=props, kernels=(
        KernelSpec("post_resolve", kern, ("lon_geo", "lat_geo"), ("q",),
                   needs_geo_pos=True),)))
    _resolve({"e": {}}, _facts(streams=()))


# --- 6. reason_base tracks reasons --------------------------------------------------------------

def test_reason_base_tracks_reasons(sandbox):
    """A module whose ``post_resolve`` kernel reads only ``reason_base`` makes the run track
    reasons.

    Mutant: ``REASON_INPUTS`` without ``reason_base`` -> red (``needs_reasons`` false); red
    on the old source: the hook is not driven."""
    registry.register_module(make_module("a", 50, props=("q",), kernels=(
        KernelSpec("post_resolve", kern, ("reason_base",), ("q",)),)))
    got = _resolve({"a": {}}, _facts(streams=()))
    assert got.needs_reasons is True
    registry.register_module(make_module("b", 51, props=("q2",), kernels=(
        KernelSpec("post_resolve", kern, ("status_base",), ("q2",)),)))
    assert _resolve({"b": {}}, _facts(streams=())).needs_reasons is False


# --- 7. the restart=False reader pattern ---------------------------------------------------------

RULE = ("a restart=False property is read only in the step that writes it; valid: written by "
        "the module's post_step kernel without a write mask and read by its post_resolve "
        "kernel, or (record output) written by one update_state kernel and read by none")
_FORCED = PropertySpec("f", "float64", initial=0.0, to_write=False, restart=False)
_PROPOSE = ((1, 0),)


def _post(inputs=("status",), outputs=("status", "reason", "f"), write_when=()):
    return KernelSpec("post_step", kern, tuple(inputs), tuple(outputs), write_when=write_when)


def _resolve_post(inputs=("f",), outputs=("f",), write_when=()):
    return KernelSpec("post_resolve", kern2, tuple(inputs), tuple(outputs),
                      write_when=write_when)


def _pattern(sandbox, *, spec=_FORCED, post=None, resolve=None):
    cls = make_module("ice", 50, props=(spec, "other"), writes=("status.proposal",), kernels=(
        _post() if post is None else post, _resolve_post() if resolve is None else resolve))
    cls.proposals = lambda self: _PROPOSE
    registry.register_module(cls)
    return {"ice": {}}


def test_restart_false_pattern_two(sandbox):
    """Accepted: written by ``post_step`` without a mask, read and written without a mask by
    ``post_resolve``; the property is restart-free.  Refused with the rule: read by
    ``post_step``; written under a mask in ``post_step``; ``to_write=True`` with a
    ``post_resolve`` reader; not output by ``post_resolve``; output there under a mask.

    Red on the old source: ``post_resolve`` not driven and ``to_write=False`` refused for a
    restart=False property; mutant: the mask rule dropped -> the masked cases accepted."""
    raw = _pattern(sandbox)
    got = _resolve(raw, _facts(streams=()))
    assert got.restart_free == (("ice", "f"),)
    cases = {
        "read_by_post_step": dict(post=_post(inputs=("status", "f"))),
        "masked_in_post_step": dict(post=_post(outputs=("status", "reason", "f", "mask.f"),
                                               write_when=(("f", "mask.f"),))),
        "to_write_with_reader": dict(spec=dataclasses.replace(_FORCED, to_write=True)),
        "not_output_by_post_resolve": dict(resolve=_resolve_post(outputs=("other",))),
        "masked_in_post_resolve": dict(resolve=_resolve_post(
            outputs=("f", "mask.f"), write_when=(("f", "mask.f"),))),
    }
    for case, kw in cases.items():
        sandbox.setattr(registry, "_RUNTIME_MODULES", {})
        raw = _pattern(sandbox, **kw)
        message = _refused(raw, _facts(streams=()))
        assert message.endswith(RULE), (case, message)
        assert message.startswith("modules.ice: "), (case, message)


# --- 8. status.initial ----------------------------------------------------------------------------

_W = PropertySpec("depth0", "float64", initial=0.0, to_write=False)


def _initial_module(outputs=("status", "reason"), writes=("status.initial",),
                    pairs=((6, 11),)):
    cls = make_module("ini", 50, props=(_W,), writes=writes, kernels=(
        KernelSpec("init_particles", kern, ("z",), tuple(outputs)),))
    if pairs is not None:
        cls.initial_pairs = lambda self: pairs
    return cls


@pytest.mark.parametrize("outputs", [("status", "reason"), ("status", "reason", "depth0")])
def test_status_initial_outputs_accepted(sandbox, outputs):
    """``("status", "reason")`` and ``("status", "reason", "depth0")`` with the resource and
    ``initial_pairs() == ((6, 11),)`` resolve; the run records the pair.

    Red on the old source: an init_particles kernel has exactly one output."""
    registry.register_module(_initial_module(outputs))
    got = _resolve({"ini": {}}, _facts(streams=()))
    assert got.initial == ((6, 11),)


_INITIAL_CASES = [
    ("outputs_without_resource", dict(writes=(), pairs=None),
     "modules.ini: kernel kern: the outputs status and reason need the resource "
     "status.initial in resources().writes"),
    ("resource_without_outputs", dict(outputs=("depth0",)),
     "modules.ini: a module that writes status.initial has exactly one init_particles kernel "
     "with the outputs (status, reason[, property]); found 0"),
    ("empty_pairs", dict(pairs=()),
     "modules.ini: status.initial needs initial_pairs(); valid: pairs of ALIVE or SURFACED "
     "with a reason"),
    ("beached_pair", dict(pairs=((2, 0),)),
     "modules.ini: initial_pairs[0]: (beached, none) is not an initial state; valid: pairs "
     "of ALIVE or SURFACED with a reason"),
    ("bad_third", dict(outputs=("status", "reason", "x")),
     "modules.ini: kernel kern: an init_particles kernel of a module that writes "
     "status.initial has the outputs (status, reason) or (status, reason, <float64 or int64 property "
     "of the module ini>), got ('status', 'reason', 'x'); valid: depth0"),
    ("pairs_without_resource", dict(outputs=("depth0",), writes=()),
     "modules.ini: initial_pairs need the resource status.initial in resources().writes"),
]


@pytest.mark.parametrize("case,kw,message", _INITIAL_CASES,
                         ids=[c[0] for c in _INITIAL_CASES])
def test_status_initial_outputs_refused(sandbox, case, kw, message):
    """Refused: the outputs without the resource; the resource without them; an empty
    ``initial_pairs()``; a pair ``(2, 0)`` (BEACHED); a third output that is no float64
    property; pairs without the resource.

    Red on the old source: the first case refused with "exactly one output", the others
    accepted or refused with another message."""
    registry.register_module(_initial_module(**kw))
    assert _refused({"ini": {}}, _facts(streams=())) == message


# --- 9. initial_pairs reach the declared codes ----------------------------------------------------

def test_initial_pairs_declared(sandbox):
    """``(6, 11)`` from ``initial_pairs()`` reaches the declared statuses and reasons and makes
    the run track reasons, for a module with no proposal and no reason input.

    Mutant: ``needs_reasons`` without ``initial_pairs`` -> red (false); red on the old
    source: the pair is not read."""
    registry.register_module(_initial_module())
    got = _resolve({"ini": {}}, _facts(streams=()))
    assert int(ParticleStatus.SURFACED) in got.declared.statuses
    assert int(StatusReason.FROZEN_IN) in got.declared.reasons
    assert got.needs_reasons is True
    assert got.modules[0].optional["initial_pairs"] == ((6, 11),)


# --- 10. the conc_at forms ------------------------------------------------------------------------

VOLUME = 'conc_at needs params {"volume": 0 or 1}'


def test_conc_at_params(no_last_refusal):
    """``conc_at`` without ``params["volume"]`` refused; with 0.0 / 1.0 accepted beside a
    ``masked_uv`` on the same stream; on another source than the ``masked_uv`` refused; two
    ``masked_uv`` requirements refused.

    Red on the old source: a stream ``conc_at`` with params "arrives in a later version";
    mutant: the same-source rule dropped -> the other-stream case accepted."""
    bare = FieldRequirement("ice", "m_ice", "passive_step", evaluator="conc_at")
    registry.register_module(make_module("a", 50, fields=(MASKED, bare)))
    assert _refused({"a": {}}, _facts(streams=(ICE_T,))) == (
        f"modules.a: field requirement {bare!r}: {VOLUME}")
    half = dataclasses.replace(THICK, params={"volume": 0.5})
    registry.register_module(make_module("a2", 55, fields=(MASKED, half)))
    assert _refused({"a2": {}}, _facts(streams=(ICE_T,))) == (
        f"modules.a2: field requirement {half!r}: {VOLUME}")
    for k, volume in enumerate((0.0, 1.0)):
        req = dataclasses.replace(THICK, params={"volume": volume})
        registry.register_module(make_module(f"b{k}", 51 + k, fields=(MASKED, req)))
        got = _resolve({f"b{k}": {}}, _facts(streams=(ICE_T,)))
        assert got.ice_source.thick == "m_ice"
        assert got.ice_source.thick_is_volume is bool(volume)
    ice2 = ("ice2", "fesom2", ("m_ice",))
    other = dataclasses.replace(THICK, stream="ice2")
    registry.register_module(make_module("c", 53, fields=(MASKED, other)))
    assert _refused({"c": {}}, _facts(streams=(ICE, ice2))) == (
        f"modules.c: field requirement {other!r}: conc_at needs a masked_uv requirement on "
        "the same source")
    registry.register_module(make_module("d", 54, fields=(MASKED,)))
    registry.register_module(make_module("e", 56, fields=(dataclasses.replace(
        MASKED, stream="ice3"),)))
    ice3 = ("ice3", "healpix", ("u", "v", "a_ice"))
    assert _refused({"d": {}, "e": {}}, _facts(streams=(ICE, ice3))) == (
        "modules: one masked_uv field requirement per run: d (stream ice) and e (stream "
        "ice3) both request masked_uv")


# --- 11. the ice source ---------------------------------------------------------------------------

def test_ice_source_record(no_last_refusal):
    """A primary ``masked_uv`` gives ``IceSource(kind="primary", stream="primary", ...)`` and
    ``primary_mask`` as in pure-ice mode; a stream one ``kind="stream"`` and ``primary_mask`` None;
    ``thick`` and ``thick_is_volume`` follow the ``conc_at`` requirement.

    Red on the old source: no ``IceSource`` (ImportError at the attribute)."""
    registry.register_module(make_module("pure", 50, fields=(P_MASKED,)))
    got = _resolve({"pure": {}}, _pure_facts())
    assert got.ice_source == registry.IceSource(module="pure", kind="primary",
                                                stream="primary", conc="a_ice", floor=0.01,
                                                thick=None, thick_is_volume=False)
    assert got.primary_mask == ("pure", "a_ice", 0.01)
    thick = dataclasses.replace(THICK, params={"volume": 0.0})
    registry.register_module(make_module("two", 51, fields=(MASKED, thick)))
    got = _resolve({"two": {}}, _facts(streams=(ICE_T,)))
    assert got.ice_source == registry.IceSource(module="two", kind="stream", stream="ice",
                                                conc="a_ice", floor=0.01, thick="m_ice",
                                                thick_is_volume=False)
    assert got.primary_mask is None
    assert type(got.ice_source.floor) is float
    registry.register_module(make_module("none", 52, props=("q",)))
    assert _resolve({"none": {}}, _facts(streams=())).ice_source is None
    with pytest.raises(dataclasses.FrozenInstanceError):
        got.ice_source.floor = 0.5


# --- 12. capability_name ------------------------------------------------------------------------

def test_capability_name_default(sandbox):
    """A module without ``capability_name`` is matched by its name; with it, by the name it
    returns (the module's name stays the key and the message's).

    Red on the old source: ``check_capabilities`` takes no capability names; mutant: the
    default ``capability_name`` an empty name -> the default case red."""
    rows = (CapabilityRow("only_x", "*", "*", "*", "*", "*", "x/a", True, "x in mode a"),
            CapabilityRow("x_other", "*", "*", "*", "*", "*", "x", False, "x only in mode a"),
            CapabilityRow("default", "*", "*", "*", "*", "*", "*", True, "default"))
    sandbox.setattr(capabilities, "ROWS", rows)
    cls = make_module("x", 50, props=("q",))
    registry.register_module(cls)
    assert _refused({"x": {}}, _facts(streams=())).endswith("row 'x_other': x only in mode a")
    cls.capability_name = lambda self: "x/a"
    got = _resolve({"x": {}}, _facts(streams=()))
    assert got.modules[0].capability.row_id == "only_x"
    assert got.modules[0].optional["capability_name"] == "x/a"
    got = capabilities.check_capabilities(_facts(streams=()), ["x"], rows,
                                          capability_names={"x": "x/a"})
    assert got["x"].row_id == "only_x"
    del cls.capability_name
    sandbox.setattr(capabilities, "ROWS", rows[2:])
    got = _resolve({"x": {}}, _facts(streams=()))
    assert got.modules[0].optional["capability_name"] == "x"


# --- 13. a primary conc_at ------------------------------------------------------------------------

def test_primary_conc_at(sandbox):
    """A pure-ice test module with a primary ``masked_uv`` and a primary ``conc_at``
    (``volume`` 1.0) resolves with ``ice_source.thick`` set and ``thick_is_volume`` true,
    ``primary_mask`` as in pure-ice mode; the ``conc_at`` alone, or two primary ``conc_at``,
    refused.

    Red on the old source: the primary ``conc_at`` "arrives in a later version of KELP"."""
    registry.register_module(make_module("pure", 50, fields=(P_MASKED, P_THICK)))
    got = _resolve({"pure": {}}, _pure_facts())
    assert got.ice_source.thick == "m_ice" and got.ice_source.thick_is_volume is True
    assert got.ice_source.kind == "primary"
    assert got.primary_mask == ("pure", "a_ice", 0.01)
    registry.register_module(make_module("alone", 51, fields=(P_THICK,)))
    assert _refused({"alone": {}}, _pure_facts()) == (
        f"modules.alone: field requirement {P_THICK!r}: conc_at needs a masked_uv requirement "
        "on the same source")
    second = dataclasses.replace(P_THICK, var="h_ice", params={"volume": 0.0})
    registry.register_module(make_module("two", 52, fields=(P_MASKED, P_THICK, second)))
    assert _refused({"two": {}}, _pure_facts()) == (
        f"modules.two: field requirement {second!r} arrives in a later version of KELP")


# --- 14. the ice inputs need their source -------------------------------------------------------

def _reader(hook, x, name="r", module_id=60, fields=()):
    if hook == "post_step":
        kernel = KernelSpec("post_step", kern, ("status0", x), ("status", "reason"))
        writes = ("status.proposal",)
    else:
        kernel = KernelSpec("post_resolve", kern, ("status0", x), ("q",))
        writes = ()
    cls = make_module(name, module_id, props=("q",), writes=writes, kernels=(kernel,),
                      fields=fields)
    if hook == "post_step":
        cls.proposals = lambda self: _PROPOSE
    registry.register_module(cls)
    return {name: {}}


def test_ice_inputs_need_their_source(no_last_refusal):
    """A ``post_resolve`` kernel reading ``ice_conc`` in a run without a ``masked_uv`` refused;
    a stream-source run reading ``ice_conc0`` or ``ice_outside`` refused; ``ice_thick``
    without a ``conc_at`` refused; ``ice_conc`` on a stream source accepted on ``post_step``
    and ``post_resolve``.

    Red on the old source: ``post_resolve`` is not driven, and ``ice_conc`` of a ``post_step``
    kernel on a stream source is refused because ``primary_mask`` is None; mutant: the check
    kept to ``post_step`` -> the ``post_resolve`` refusal red."""
    raw = _reader("post_resolve", "ice_conc")
    assert _refused(raw, _facts(streams=())) == (
        "modules.r: kernel kern: reads ice_conc, which needs a module with a masked_uv field "
        "requirement (pure-ice mode)")
    registry.register_module(make_module("ice", 50, fields=(MASKED,)))
    for k, x in enumerate(("ice_conc0", "ice_outside", "ice_thick0")):
        raw = _reader("post_resolve", x, name=f"s{k}", module_id=61 + k)
        assert _refused(dict(raw, ice={})) == (
            f"modules.s{k}: kernel kern: reads {x}, which needs the masked_uv field "
            "requirement on the primary stream (pure-ice mode)")
    for k, x in enumerate(("ice_thick", "ice_thick_ok")):
        raw = _reader("post_step", x, name=f"t{k}", module_id=65 + k)
        assert _refused(dict(raw, ice={})) == (
            f"modules.t{k}: kernel kern: reads {x}, which needs a conc_at field requirement "
            "beside the run's masked_uv one")
    for k, hook in enumerate(("post_step", "post_resolve")):
        raw = _reader(hook, "ice_conc", name=f"a{k}", module_id=70 + k)
        got = _resolve(dict(raw, ice={}))
        assert got.ice_source.kind == "stream"
        raw = _reader(hook, "ice_end_all_masked", name=f"e{k}", module_id=72 + k)
        _resolve(dict(raw, ice={}))
    registry.register_module(make_module("thick", 75, fields=(MASKED, THICK)))
    raw = _reader("post_resolve", "ice_thick_ok", name="u", module_id=76)
    assert _resolve(dict(raw, thick={}), _facts(streams=(ICE_T,))).ice_source.thick == "m_ice"
    raw = _reader("post_step", "ice_end_all_masked", name="n", module_id=77)
    assert _refused(raw, _facts(streams=())) == (
        "modules.n: kernel kern: reads ice_end_all_masked, which needs a module with a "
        "masked_uv field requirement")
