"""The run shape a module learns before it declares anything (``Module.for_run``), the
``sigma_mean`` run fact and the built-in module table.

Each test names the mutant of the source that turns it red.
"""
from __future__ import annotations

import dataclasses

import pytest

import kelp.api as api
from kelp import resume
from kelp.api.ids import BUILTIN_MODULE_IDS
from kelp.core.config import AppConfig, MeshConfig, ModeConfig, NumericsConfig
from kelp.engine import capabilities, registry
from kelp.engine.capabilities import RunFacts
from tests._shape_probe import ShapeEcho, ShapeRetype, ShapeSubclass


@pytest.fixture
def sandbox(monkeypatch):
    """A registry with no runtime module; restored after the test."""
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    return monkeypatch


def _facts(vertical="2d", sigma_layer=None, sigma_mean=False, **kw):
    return RunFacts(backend="numba", mesh=kw.pop("mesh", "fesom2"), vertical=vertical,
                    integrator=kw.pop("integrator", "rk2"), diffusion="off", composition=None,
                    time_dir=1.0, sigma_layer=sigma_layer, sigma_mean=sigma_mean, **kw)


def _spy_parse(monkeypatch, cls):
    """Wraps ``cls.parse_config``; the returned list holds every instance it returned."""
    seen = []
    original = cls.parse_config

    def parse(klass, raw):
        inst = original(raw)
        seen.append(inst)
        return inst

    monkeypatch.setattr(cls, "parse_config", classmethod(parse))
    return seen


# --- RunShape -----------------------------------------------------------------------------

def test_run_shape_is_frozen_and_exported():
    """``RunShape("2d")`` has no sigma layer and no sigma mean; it is frozen and part of
    ``kelp.api``. Mutant: the dataclass not frozen -> red (the assignment passes)."""
    shape = api.RunShape("2d")
    assert shape.vertical == "2d" and shape.sigma_layer is None and shape.sigma_mean is False
    with pytest.raises(dataclasses.FrozenInstanceError):
        shape.vertical = "z_level"
    assert "RunShape" in api.__all__
    from kelp.api import specs
    assert "RunShape" in specs.__all__ and api.RunShape is specs.RunShape


# --- for_run ------------------------------------------------------------------------------

def test_for_run_receives_the_facts(sandbox):
    """A module that keeps the shape it is given: in a 2-D run with ``sigma_layer = 0`` it is
    ``RunShape("2d", 0, False)``, in a 3-D z-level run ``RunShape("z_level", None, False)``
    (and ``mode.sigma_mean`` passed on in a 2-D FESOM-C run); the module declares one property
    more in 2-D. Mutant: the ``for_run`` call skipped ->
    red (no shape stored; the same one property in both runs)."""
    registry.register_module(ShapeEcho)
    flat = registry.resolve_modules({"shape_echo": {}}, _facts("2d", sigma_layer=0))
    deep = registry.resolve_modules({"shape_echo": {}}, _facts("z_level"))
    assert flat.modules[0].module._shape == api.RunShape("2d", 0, False)
    assert deep.modules[0].module._shape == api.RunShape("z_level", None, False)
    assert [p.name for p in flat.modules[0].properties] == ["echo_any", "echo_flat"]
    assert [p.name for p in deep.modules[0].properties] == ["echo_any"]
    mean = registry.resolve_modules({"shape_echo": {}},
                                    _facts("2d", sigma_mean=True, mesh="fesomc"))
    assert mean.modules[0].module._shape == api.RunShape("2d", None, True)


def test_for_run_result_read_by_every_later_step(sandbox):
    """The instance ``for_run`` returns is the one the resolution keeps: its 2-D property is
    in the resolved module's properties, in the run's properties and in the ``kelp info``
    lines; ``ResolvedModule.module`` is that instance (not the parsed one), and
    ``ResolvedModule.config`` is the parsed canonical configuration. Mutant: ``properties()``
    read from the parsed instance -> red (``echo_flat`` missing)."""
    registry.register_module(ShapeEcho)
    parsed = _spy_parse(sandbox, ShapeEcho)
    got = registry.resolve_modules({"shape_echo": {}}, _facts("2d"))
    mod = got.modules[0]
    assert len(parsed) == 1 and mod.module is not parsed[0]
    assert mod.module._shape == api.RunShape("2d") and parsed[0]._shape is None
    assert "echo_flat" in [p.name for p in mod.properties]
    assert "echo_flat" in [p.name for p in got.properties]
    assert any("echo_flat float64" in line for line in registry.info_lines(got))
    assert mod.config == {"refuse": False}
    assert got.record == {"shape_echo": {"config": {"refuse": False}, "id": 94,
                                         "version": "1.0"}}


def test_for_run_subclass_refused(sandbox):
    """``for_run`` returns an instance of a subclass: refused, naming both classes.
    Mutant: ``isinstance`` in place of ``type(...) is`` -> red (accepted)."""
    registry.register_module(ShapeSubclass)
    with pytest.raises(TypeError) as exc:
        registry.resolve_modules({"shape_subclass": {}}, _facts("2d"))
    assert str(exc.value) == ("modules.shape_subclass: for_run must return an instance of "
                              "ShapeSubclass, got tests._shape_probe.ShapeSubclassChild")


def test_for_run_changed_configuration_refused(sandbox):
    """``for_run`` turns ``n = 1`` into ``n = 1.0``: equal as Python values, different as
    canonical JSON, so refused. Mutant: the canonical configurations compared as Python
    mappings -> red (accepted)."""
    registry.register_module(ShapeRetype)
    with pytest.raises(TypeError) as exc:
        registry.resolve_modules({"shape_retype": {"n": 1}}, _facts("2d"))
    assert str(exc.value) == "modules.shape_retype: for_run must not change the configuration"


def test_for_run_value_error_prefixed(sandbox):
    """A ``ValueError`` of ``for_run`` is the run's refusal, prefixed with the section.
    Mutant: the error passed on bare -> red (message ``no``)."""
    registry.register_module(ShapeEcho)
    with pytest.raises(ValueError) as exc:
        registry.resolve_modules({"shape_echo": {"refuse": True}}, _facts("2d"))
    assert str(exc.value) == "modules.shape_echo: no"


# --- modules without for_run --------------------------------------------------------------

_BUOYANCY = {
    "constant": {"source": "constant", "value": 1.0e-3},
    "seed_column": {"source": "seed_column", "column": 7},
    "uniform": {"source": "uniform", "low": -1.0e-3, "high": 2.0e-3},
    "normal": {"source": "normal", "mean": 5.0e-4, "sd": 1.0e-3},
    "lognormal": {"source": "lognormal", "median": 100.0 / 86400.0, "sigma_ln": 0.5},
}
_DVM = {
    "solar_switch": {"rule": "solar_switch", "w_down": 0.01, "day_band": [100.0, 150.0],
                     "night_band": [0.0, 30.0]},
    "isolume": {"rule": "isolume", "w_down": 0.01, "i_pref": 5.0e-3,
                "light": {"source": "solar", "i_zen": 1.0}},
    "fixed_band": {"rule": "fixed_band", "w_down": 0.01, "band": [50.0, 80.0]},
}
_ICE_FACTS = dict(integrator="rk4", uv_interp="barycentric", var_uv_set=True,
                  clock_declared=True)

_CASES = (
    [(f"buoyancy-{k}", "buoyancy",
      {"w_sink": v, "surface_outcome": "clamp_alive", "bed_outcome": "clamp_alive"},
      lambda: _facts("z_level")) for k, v in _BUOYANCY.items()]
    + [(f"dvm-{k}", "dvm", v, lambda: _facts("z_level")) for k, v in _DVM.items()]
    + [("sea_ice", "sea_ice", {"conc_var": "a_ice"}, lambda: _facts("2d", **_ICE_FACTS))])

_SET_FIELDS = ("properties", "record", "attribute", "facts", "declared", "needs_reasons",
               "primary_mask", "stream_fields", "velocity_writers", "restart_free",
               "frozen_backward")
_MODULE_FIELDS = ("name", "version", "module_id", "config", "properties", "writes", "reads",
                  "backward", "capability", "kernels")


def _same(a, b) -> bool:
    """Equal, or (a NaN initial value of a property) equal in their text."""
    return a == b or repr(a) == repr(b)


def _resolve(monkeypatch, name, section, facts):
    cls = registry._module_class(name)
    parsed = _spy_parse(monkeypatch, cls)
    got = registry.resolve_modules({name: section}, facts)
    return got, parsed


@pytest.mark.parametrize("label,name,section,facts", _CASES, ids=[c[0] for c in _CASES])
def test_modules_without_for_run_unchanged(monkeypatch, label, name, section, facts):
    """A built-in module without ``for_run``, and pure sea ice and buoyancy on z-levels, whose
    ``for_run`` is the module itself, resolves to the very instance ``parse_config`` returned, and the resolution is the
    one with the ``for_run`` step replaced by the identity, field by field (every ``KernelSpec``
    included). Mutant: a default step that re-parses the
    canonical configuration for modules without ``for_run`` -> red (``is`` fails)."""
    assert hasattr(registry._module_class(name), "for_run") == (name in ("sea_ice", "buoyancy"))
    got, parsed = _resolve(monkeypatch, name, section, facts())
    assert len(parsed) == 1 and got.modules[0].module is parsed[0]
    monkeypatch.setattr(registry, "_apply_for_run",
                        lambda name, cls, inst, config, facts: inst)
    ref, _ = _resolve(monkeypatch, name, section, facts())
    for field in _SET_FIELDS:
        assert _same(getattr(got, field), getattr(ref, field)), field
    assert len(got.modules) == len(ref.modules) == 1
    a, b = got.modules[0], ref.modules[0]
    for field in _MODULE_FIELDS:
        assert _same(getattr(a, field), getattr(b, field)), field
    assert dict(a.rng_streams) == dict(b.rng_streams)
    assert dict(a.optional) == dict(b.optional)
    assert type(a.module) is type(b.module)
    assert a.module.canonical_config() == b.module.canonical_config()
    for ka, kb in zip(a.kernels, b.kernels):
        assert ka == kb


def test_canonical_text_matches_resume(monkeypatch):
    """The engine's canonical text of a configuration is the run record's canonical JSON
    (``kelp.resume`` is not imported by the engine, so the expression is written twice).
    Mutant: ``sort_keys`` dropped -> red (the keys ``b``, ``a`` keep their order)."""
    configs = [{"b": [1, 1.0, True], "a": {"x": None}}]
    for label, name, section, facts in (_CASES[0], _CASES[5], _CASES[-1]):
        got, _ = _resolve(monkeypatch, name, section, facts())
        configs.append(got.modules[0].config)
    for c in configs:
        assert registry._canonical_text(c) == resume._canonical_json(c)


# --- run facts and the built-in table -----------------------------------------------------

def test_run_facts_sigma_mean():
    """``mode.sigma_mean`` reaches the run facts; ``describe()`` does not show it.
    Mutant: the field not filled in ``run_facts`` -> red (False with the key)."""
    def cfg(**mode):
        return AppConfig(mode=ModeConfig(**mode), mesh=MeshConfig(type="fesom2"),
                         numerics=NumericsConfig(integrator="rk2"))
    with_mean = capabilities.run_facts(cfg(sigma_mean=True))
    without = capabilities.run_facts(cfg())
    assert with_mean.vertical == "2d" and with_mean.sigma_mean is True
    assert without.sigma_mean is False
    assert with_mean.describe() == without.describe() == (
        "backend numba, mesh fesom2, vertical 2d, integrator rk2, diffusion off")


def test_builtin_ids_and_table():
    """The ids and import paths of the two horizontal-drift modules. Mutant: an entry
    dropped from either table -> red."""
    assert BUILTIN_MODULE_IDS["windage"] == 35
    assert BUILTIN_MODULE_IDS["stokes"] == 36
    assert registry.BUILTIN_MODULES["windage"] == "kelp.modules.windage:Windage"
    assert registry.BUILTIN_MODULES["stokes"] == "kelp.modules.stokes:Stokes"
