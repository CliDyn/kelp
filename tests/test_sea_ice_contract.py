"""The masked primary field in the module contract: ``FieldRequirement.params``,
the one accepted field requirement (``masked_uv`` on the primary stream),
``ResolvedModules.primary_mask``, the run facts it needs and their refusals,
and the capability rows of the module ``sea_ice``.

Each test names the mutant of the source that turns it red.
"""
from __future__ import annotations

import dataclasses
import math
from types import MappingProxyType

import numpy as np
import pytest

from kelp.api import FieldRequirement
from kelp.core.config import (AppConfig, DataConfig, DiffusionConfig, MeshConfig, ModeConfig,
                              NumericsConfig, TimeConfig)
from kelp.engine import registry
from kelp.engine.capabilities import RunFacts, run_facts, verdict
from tests._module_masked import Masked, make_masked
from tests._module_probe import make_module


@pytest.fixture
def sandbox(monkeypatch):
    """A registry with no runtime module; restored after the test."""
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    return monkeypatch


def _facts(mesh="fesom2", vertical="2d", integrator="rk4", diffusion="off", **kw):
    return RunFacts(backend="numba", mesh=mesh, vertical=vertical, integrator=integrator,
                    diffusion=diffusion, composition=None, time_dir=1.0, **kw)


#: the facts a run with a masked primary field accepts
_GOOD = dict(uv_interp="barycentric", elem_search="local", pchip=False, sigma_layer=None,
             healpix_geometry="dual", on_exhausted="stop", var_uv_set=True, clock_declared=True,
             wet_mask_vars_set=False)


def _good(mesh="fesom2", **changes):
    kw = dict(_GOOD, **changes)
    if mesh == "healpix" and "wet_mask_vars_set" not in changes:
        kw["wet_mask_vars_set"] = True
    return _facts(mesh=mesh, **kw)


_MASKED = FieldRequirement("primary", "a_ice", "active_stage", evaluator="masked_uv",
                           params={"floor": 0.01})


# --- FieldRequirement.params -------------------------------------------------------------


def test_field_requirement_params_read_only():
    """``params`` is stored as a read-only copy; keys are ``str``, values finite
    real numbers (``bool`` refused).  Mutant: ``params`` kept as the caller's
    dict -> red (the assignment succeeds, and the caller's later change shows)."""
    given = {"floor": 0.01}
    req = FieldRequirement("primary", "a_ice", "active_stage", "masked_uv", params=given)
    assert isinstance(req.params, MappingProxyType)
    with pytest.raises(TypeError):
        req.params["floor"] = 0.5
    given["floor"] = 0.5
    assert req.params["floor"] == 0.01
    assert type(req.params["floor"]) is float
    assert FieldRequirement("primary", "a_ice", "active_stage").params is None
    # integers and NumPy reals are numbers; stored as float
    req = FieldRequirement("p", "v", "active_stage", params={"a": 1, "b": np.float32(0.5)})
    assert dict(req.params) == {"a": 1.0, "b": 0.5}
    assert all(type(v) is float for v in req.params.values())
    # equal requirements compare equal and hash alike
    assert _MASKED == FieldRequirement("primary", "a_ice", "active_stage", "masked_uv",
                                       params={"floor": 0.01})
    assert hash(_MASKED) == hash(FieldRequirement("primary", "a_ice", "active_stage", "masked_uv",
                                                  params={"floor": 0.01}))


@pytest.mark.parametrize("params,exc,text", [
    ({"floor": math.nan}, ValueError, "'floor'"),
    ({"floor": math.inf}, ValueError, "'floor'"),
    ({"floor": -math.inf}, ValueError, "'floor'"),
    ({"floor": True}, TypeError, "'floor'"),
    ({"floor": "0.01"}, TypeError, "'floor'"),
    ({"floor": None}, TypeError, "'floor'"),
    ({1: 0.01}, TypeError, "1"),
    ([("floor", 0.01)], TypeError, "params"),
])
def test_field_requirement_params_refused(params, exc, text):
    """Mutants: the finiteness check dropped (NaN, inf pass); the ``bool``
    exclusion dropped (``True`` passes as 1.0); the key check dropped."""
    with pytest.raises(exc) as err:
        FieldRequirement("primary", "a_ice", "active_stage", "masked_uv", params=params)
    assert text in str(err.value)
    assert str(err.value).startswith("FieldRequirement.params")


# --- the one accepted requirement --------------------------------------------------------


def test_masked_requirement_records_primary_mask(sandbox):
    """``primary_mask = (module, var, floor)``; a run without the requirement
    gives None.  Mutant: the record dropped (None) -> red; the floor taken from
    another key -> red (0.02 below)."""
    registry.register_module(Masked)
    got = registry.resolve_modules({"masked": {"conc_var": "a_ice"}}, _good())
    assert got.primary_mask == ("masked", "a_ice", 0.01)
    assert type(got.primary_mask[2]) is float
    assert got.primary_ice is None
    got = registry.resolve_modules({"masked": {"conc_var": "siconc", "floor": 0.02}},
                                   _good(mesh="healpix"))
    assert got.primary_mask == ("masked", "siconc", 0.02)
    registry.register_module(make_module("plain", 50))
    got = registry.resolve_modules({"plain": {}}, _facts())
    assert got.primary_mask is None and got.primary_ice is None
    # primary_ice is set by dataclasses.replace, as the preflight does
    assert dataclasses.replace(got, primary_ice="decision").primary_ice == "decision"


@pytest.mark.parametrize("fields", [
    (dataclasses.replace(_MASKED, stream="aux"),),
    (dataclasses.replace(_MASKED, role="passive_step"),),
    (dataclasses.replace(_MASKED, evaluator=None),),
    (dataclasses.replace(_MASKED, evaluator="masked_w"),),
    (dataclasses.replace(_MASKED, params=None),),
    (dataclasses.replace(_MASKED, params={"floor": 0.0}),),
    (dataclasses.replace(_MASKED, params={"floor": 1.0}),),
    (dataclasses.replace(_MASKED, params={"floor": -0.1}),),
    (dataclasses.replace(_MASKED, params={"level": 0.01}),),
    (dataclasses.replace(_MASKED, params={"floor": 0.01, "x": 1.0}),),
    (FieldRequirement("ocean", "temp", "passive_step"),),
    (_MASKED, dataclasses.replace(_MASKED, var="b_ice")),
    (_MASKED, _MASKED),
], ids=["stream", "role", "no_evaluator", "evaluator", "no_params", "floor_0", "floor_1",
        "floor_negative", "other_key", "extra_key", "passive", "two", "two_equal"])
def test_other_field_requirements_refused(sandbox, fields):
    """Every requirement on the primary stream but one ``masked_uv`` with
    ``{"floor": f}``, ``0 < f < 1``, arrives later; so does a second one of a
    module; a requirement on another stream needs that stream in
    ``data.aux_streams``, which these facts do not have.  Mutants: the stream,
    role, evaluator or key checks dropped; ``<=`` for ``<`` at either end of
    the floor; only the first requirement checked."""
    registry.register_module(make_module("f", 50, fields=fields))
    with pytest.raises(ValueError) as exc:
        registry.resolve_modules({"f": {}}, _good())
    bad = fields[-1]
    if bad.stream != "primary":
        roles = {"aux": "roles 'u', 'v', 'a_ice'", "ocean": "role 'temp'"}[bad.stream]
        assert str(exc.value) == (f"modules.f: the configuration has no "
                                  f"data.aux_streams.{bad.stream}, from which the module reads "
                                  f"the {roles}; valid: add that stream entry "
                                  "(configured: none)")
        return
    assert str(exc.value) == (f"modules.f: field requirement {bad!r} arrives in a later "
                              "version of KELP")


def test_field_requirement_items_typed(sandbox):
    """``required_fields`` gives FieldRequirement items.  Mutant: the type check
    dropped (an AttributeError instead)."""
    registry.register_module(make_module("f", 50, fields=(("primary", "a_ice"),)))
    with pytest.raises(TypeError, match="modules.f: required_fields must give FieldRequirement"):
        registry.resolve_modules({"f": {}}, _good())


def test_second_masked_module_refused(sandbox):
    """One primary-field mask per run.  Mutant: the across-module check dropped
    (the second mask silently overrides) -> red."""
    registry.register_module(Masked)
    registry.register_module(make_masked("other_mask", 71))
    with pytest.raises(ValueError) as exc:
        registry.resolve_modules({"other_mask": {}, "masked": {}}, _good())
    assert str(exc.value) == ("modules: one primary-field mask per run: masked and other_mask "
                              "both request masked_uv")


# --- the facts a masked primary field needs -----------------------------------------------

_CLOCK = ("modules.masked: pure ice needs a declared clock: end-stamped means (e.g. FESOM2 output "
          "stamped at the end of the day) -> data.time_averaging: mean; means stamped at the "
          "window centre -> data.time_stamp: centre and data.time_window: calendar_day; means "
          "stamped at the window start -> data.time_stamp: start and data.time_window: "
          "calendar_day")


@pytest.mark.parametrize("mesh,changes,message", [
    ("fesom2", dict(uv_interp="leastsq"),
     "modules.masked: the masked stencil is barycentric; set numerics.uv_interp: barycentric "
     "(got leastsq)"),
    ("healpix", dict(uv_interp="edge_leastsq"),
     "modules.masked: the masked stencil is barycentric; set numerics.uv_interp: barycentric "
     "(got edge_leastsq)"),
    ("fesom2", dict(elem_search="walk"),
     "modules.masked: numerics.elem_search: walk is not supported with pure ice in this "
     "version"),
    ("fesom2", dict(pchip=True),
     "modules.masked: numerics.temporal_reconstruction: pchip is not supported with pure ice "
     "in this version"),
    ("fesom2", dict(sigma_layer=1),
     "modules.masked: pure ice tracks the surface field; mode.sigma_layer must be null or 0 "
     "(got 1)"),
    ("fesom2", dict(var_uv_set=False),
     "modules.masked: name the ice velocity explicitly: set mode.var_u and mode.var_v (e.g. "
     "uice, vice)"),
    ("fesom2", dict(clock_declared=False), _CLOCK),
    ("healpix", dict(healpix_geometry="pixel"),
     "modules.masked: pure ice needs mesh.healpix_geometry: dual (node scalars)"),
    ("fesom2", dict(on_exhausted="cycle"),
     "modules.masked: time.on_exhausted: cycle is not supported with pure ice in this version"),
    ("healpix", dict(wet_mask_vars_set=False),
     "modules.masked: the wet mask must come from an ocean-velocity store: set "
     "mesh.wet_mask_vars"),
], ids=["uv_interp", "uv_interp_healpix", "walk", "pchip", "sigma_layer", "var_uv", "clock",
        "pixel", "cycle", "wet_mask_vars"])
def test_pure_ice_facts_refusals(sandbox, mesh, changes, message):
    """Each fact a masked primary field cannot run with is refused, with the
    message naming the key; the same facts without the mask resolve.
    Mutants: any one check dropped -> its case red."""
    registry.register_module(Masked)
    registry.register_module(make_module("plain", 50))
    with pytest.raises(ValueError) as exc:
        registry.resolve_modules({"masked": {}}, _good(mesh=mesh, **changes))
    assert str(exc.value) == message
    got = registry.resolve_modules({"plain": {}}, _good(mesh=mesh, **changes))
    assert got.primary_mask is None


def test_pure_ice_facts_accepted_values(sandbox):
    """``mode.sigma_layer: 0``, ``wet_mask_vars`` unset on FESOM2 and the pixel
    geometry fact of a non-HEALPix run are accepted.  Mutants: ``sigma_layer``
    refused when not None; the wet-mask or geometry checks not gated on the
    HEALPix mesh -> red."""
    registry.register_module(Masked)
    for facts in (_good(sigma_layer=0), _good(wet_mask_vars_set=False),
                  _good(healpix_geometry="pixel"), _good(mesh="healpix", sigma_layer=0)):
        assert registry.resolve_modules({"masked": {}}, facts).primary_mask is not None


# --- capability rows -----------------------------------------------------------------------


@pytest.mark.parametrize("facts,row,allowed", [
    (_facts(mesh="fesom2"), "sea_ice_fesom2", True),
    (_facts(mesh="fesom2", integrator="euler"), "sea_ice_fesom2", True),
    (_facts(mesh="healpix", integrator="rk2"), "sea_ice_healpix", True),
    (_facts(mesh="fesomc"), "sea_ice_other", False),
    (_facts(mesh="side"), "sea_ice_side", True),
    (_facts(mesh="side", diffusion="uniform"), "sea_ice_other", False),
    (_facts(mesh="nemo"), "sea_ice_other", False),
    (_facts(mesh="fesom14"), "sea_ice_other", False),
    (_facts(mesh="fesom2", vertical="z_level"), "sea_ice_other", False),
    (_facts(mesh="healpix", vertical="z_level"), "sea_ice_other", False),
    (_facts(mesh="fesom2", diffusion="uniform"), "sea_ice_other", False),
    (_facts(mesh="healpix", diffusion="em"), "sea_ice_other", False),
    (_facts(mesh="fesom2", integrator="rk45"), "rk45", False),
    (_facts(mesh="fesomc", vertical="sigma"), "fesomc_sigma", False),
    (_facts(mesh="side", vertical="z_level"), "side_3d", False),
])
def test_sea_ice_capability_rows(facts, row, allowed):
    """``sea_ice`` runs 2-D on fesom2, healpix and with velocities on the cell
    sides, with diffusion off; RK45 is still refused by its own first row.
    Mutant: the sea_ice rows placed after
    ``default`` -> red (``default`` answers)."""
    got = verdict(facts, "sea_ice/pure")
    assert (got.row_id, got.allowed) == (row, allowed)
    if row == "sea_ice_other":
        assert got.reason == ("pure-ice mode runs 2-D on fesom2, on healpix or on meshes with "
                              "velocities on the cell sides, with horizontal diffusion off, in "
                              "this version")


def test_sea_ice_rows_match_only_sea_ice():
    """Another module on fesom2 2-D gets ``default``.  Mutant: a sea_ice row
    with module ``*`` -> red."""
    for mesh in ("fesom2", "healpix", "fesomc"):
        assert verdict(_facts(mesh=mesh), "probe").row_id == "default"
    assert verdict(_facts(mesh="fesom2", diffusion="uniform"), "probe").row_id == "default"


# --- run facts -----------------------------------------------------------------------------


def _config(**kw):
    mode = dict(Fdrift3D=False)
    mode.update(kw.pop("mode", {}))
    return AppConfig(mode=ModeConfig(**mode), mesh=MeshConfig(**kw.pop("mesh", {})),
                     numerics=NumericsConfig(**kw.pop("numerics", {})),
                     data=DataConfig(**kw.pop("data", {})), time=TimeConfig(**kw.pop("time", {})))


def test_run_facts_pure_ice_fields():
    """``run_facts`` fills the masked-primary facts from the configuration.
    Mutant: any one field left at its default -> red."""
    base = run_facts(_config())
    assert (base.uv_interp, base.elem_search, base.pchip, base.sigma_layer,
            base.healpix_geometry, base.on_exhausted, base.var_uv_set, base.clock_declared,
            base.wet_mask_vars_set) == ("leastsq", "local", False, None, "dual", "stop", False,
                                        False, False)
    facts = run_facts(_config(
        mode=dict(var_u="uice", var_v="vice", sigma_layer=0),
        mesh=dict(type="healpix", healpix_geometry="pixel"),
        numerics=dict(uv_interp="barycentric", elem_search="walk",
                      temporal_reconstruction="pchip"),
        data=dict(time_averaging="mean"), time=dict(on_exhausted="cycle")))
    assert (facts.uv_interp, facts.elem_search, facts.pchip, facts.sigma_layer,
            facts.healpix_geometry, facts.on_exhausted, facts.var_uv_set,
            facts.clock_declared) == ("barycentric", "walk", True, 0, "pixel", "cycle", True,
                                      True)
    # one of the two names unset, or empty, is not "both set"
    assert not run_facts(_config(mode=dict(var_u="uice"))).var_uv_set
    assert not run_facts(_config(mode=dict(var_u="uice", var_v=""))).var_uv_set
    # a stamp option declares the clock as well
    assert run_facts(_config(data=dict(time_stamp="centre",
                                       time_window="calendar_day"))).clock_declared


def test_run_facts_wet_mask_vars_and_bare_objects():
    """``wet_mask_vars_set`` from ``mesh.wet_mask_vars`` (read with a default, so
    a configuration without the key gives False); an object without ``time`` or
    ``data`` sections gives the defaults.  Mutant: ``getattr`` without a default
    -> red (AttributeError)."""
    cfg = _config()
    cfg.mesh.wet_mask_vars = ["uo", "vo"]
    assert run_facts(cfg).wet_mask_vars_set
    cfg.mesh.wet_mask_vars = None
    assert not run_facts(cfg).wet_mask_vars_set
    from types import SimpleNamespace
    bare = SimpleNamespace(mode=SimpleNamespace(Fdrift3D=False, time_dir=1.0),
                           mesh=SimpleNamespace(type="fesom2"),
                           numerics=SimpleNamespace(integrator="rk2",
                                                    diffusion=DiffusionConfig()))
    facts = run_facts(bare)
    assert (facts.uv_interp, facts.elem_search, facts.pchip, facts.sigma_layer,
            facts.healpix_geometry, facts.on_exhausted, facts.var_uv_set, facts.clock_declared,
            facts.wet_mask_vars_set) == ("leastsq", "local", False, None, "dual", "stop", False,
                                         False, False)


def test_run_facts_describe_unchanged():
    """``describe()`` names the first five facts only, as before; the new facts
    stay out of the text.  Mutant: a new fact added to ``describe`` -> red."""
    facts = run_facts(_config(
        mode=dict(var_u="uice", var_v="vice"), mesh=dict(type="healpix"),
        numerics=dict(uv_interp="barycentric", integrator="rk4"),
        data=dict(time_averaging="mean"), time=dict(on_exhausted="cycle")))
    assert facts.describe() == ("backend numba, mesh healpix, vertical 2d, integrator rk4, "
                                "diffusion off")
