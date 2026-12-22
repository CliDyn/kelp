"""The module registry (``kelp.engine.registry``): registration, the built-in
table, the resolution of a ``modules:`` section and its refusals, the record
and the ``kelp info`` block.

Each test names the mutant of the source that turns it red.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import kelp.api.ids as api_ids
from kelp.api import KNOWN_HOOKS, REQUIRED_ATTRIBUTES, REQUIRED_METHODS, FieldRequirement, KernelSpec
from kelp.core.config import AppConfig, DiffusionConfig, MeshConfig, ModeConfig, NumericsConfig
from kelp.core.properties import PropertySpec
from kelp.engine import registry, resources
from kelp.engine.capabilities import RunFacts
from kelp.engine.resources import ModuleSel, PairRule
from tests._module_probe import Echo, Probe, make_module


@pytest.fixture
def sandbox(monkeypatch):
    """A registry with no runtime module; restored after the test."""
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    return monkeypatch


def _facts(mesh="fesom2", vertical="2d", integrator="rk2", diffusion="off", composition=None,
           time_dir=1.0):
    return RunFacts(backend="numba", mesh=mesh, vertical=vertical, integrator=integrator,
                    diffusion=diffusion, composition=composition, time_dir=time_dir)


def _with_probe():
    registry.register_module(Probe)


# --- registration --------------------------------------------------------------------------

@pytest.mark.parametrize("member", REQUIRED_ATTRIBUTES + REQUIRED_METHODS)
def test_register_refuses_a_missing_member(sandbox, member):
    with pytest.raises(TypeError) as exc:
        registry.register_module(make_module("m", 50, drop=(member,)))
    assert repr(member) in str(exc.value)


@pytest.mark.parametrize("kw,rule", [
    (dict(name="Probe"), "must match [a-z]"), (dict(name="2x"), "must match [a-z]"),
    (dict(name=""), "must match [a-z]"),
    (dict(version="1 0"), "no space, no colon"), (dict(version="1:0"), "no space, no colon"),
    (dict(version=""), "no space, no colon"),
    (dict(module_id=True), "module_id True is a bool; give a Python int"),
    (dict(module_id=40.0), "is a float; give a Python int"),
    (dict(module_id=np.int64(40)), "is a numpy.int64; give a Python int"),
    (dict(module_id="40"), "is a str; give a Python int"),
    (dict(module_id=31), "module_id 31 outside [32, 65536)"),
    (dict(module_id=2 ** 16), "module_id 65536 outside [32, 65536)"),
])
def test_register_refusals(sandbox, kw, rule):
    """Each refused with its own rule. Mutants: ``isinstance(id, int)`` (``True``
    then refused only as out of range, another rule); the name or version
    pattern dropped."""
    args = dict(name="m", module_id=50, version="1.0")
    args.update(kw)
    version = args.pop("version")
    cls = make_module(args["name"], args["module_id"], version=version)
    with pytest.raises(ValueError) as exc:
        registry.register_module(cls)
    assert rule in str(exc.value)


def test_register_accepts_bounds(sandbox):
    """Mutant: ``<=`` at ``MODULE_ID_MIN`` (32 refused), ``<=`` at the limit.
    Without built-in modules, so that id 32 is free."""
    sandbox.setattr(api_ids, "BUILTIN_MODULE_IDS", {})
    sandbox.setattr(registry, "BUILTIN_MODULES", {})
    registry.register_module(make_module("low", 32))
    registry.register_module(make_module("high", 2 ** 16 - 1))
    assert registry.known_modules() == ("high", "low")


def test_register_refuses_collisions(sandbox):
    registry.register_module(make_module("probe", 43))
    with pytest.raises(ValueError, match="module_id 43"):
        registry.register_module(make_module("other", 43))
    with pytest.raises(ValueError, match="'probe'"):
        registry.register_module(make_module("probe", 42))


def test_register_refuses_builtin_name_and_id(sandbox):
    """With an id table and a built-in table, a runtime module may take neither
    the built-in's id nor its name. Mutant: the id table imported by name into
    the registry (bound at import, the patched id 41 not seen)."""
    sandbox.setattr(api_ids, "BUILTIN_MODULE_IDS", {"ice": 41})
    sandbox.setattr(registry, "BUILTIN_MODULES", {"ice": "x:y"})
    with pytest.raises(ValueError, match="module_id 41"):
        registry.register_module(make_module("other", 41))
    with pytest.raises(ValueError, match="'ice'"):
        registry.register_module(make_module("ice", 42))


def test_register_returns_the_class(sandbox):
    cls = make_module("deco", 60)
    assert registry.register_module(cls) is cls
    assert "deco" in registry.known_modules()


# --- built-in modules --------------------------------------------------------------------

def test_builtin_loaded_lazily_and_checked(sandbox):
    """Mutants: the id-table check dropped; the uniqueness check of
    ``register_module`` reused at load (the first case refused); the
    ``cls.name == name`` check dropped."""
    sandbox.setattr(registry, "BUILTIN_MODULES", {"probe": "tests._module_probe:Probe"})
    sandbox.setattr(api_ids, "BUILTIN_MODULE_IDS", {"probe": 43})
    assert registry.known_modules() == ("probe",)
    got = registry.resolve_modules({"probe": {}}, _facts())
    assert got.modules[0].module_id == 43
    sandbox.setattr(api_ids, "BUILTIN_MODULE_IDS", {"probe": 41})
    with pytest.raises(ValueError, match="41"):
        registry.resolve_modules({"probe": {}}, _facts())
    sandbox.setattr(api_ids, "BUILTIN_MODULE_IDS", {})
    with pytest.raises(ValueError, match="id table"):
        registry.resolve_modules({"probe": {}}, _facts())
    sandbox.setattr(registry, "BUILTIN_MODULES", {"ice": "tests._module_probe:Probe"})
    sandbox.setattr(api_ids, "BUILTIN_MODULE_IDS", {"ice": 43})
    with pytest.raises(ValueError, match="'probe'"):
        registry.resolve_modules({"ice": {}}, _facts())


def test_builtin_collides_with_a_runtime_module(sandbox):
    registry.register_module(make_module("other", 43))
    sandbox.setattr(registry, "BUILTIN_MODULES", {"probe": "tests._module_probe:Probe"})
    sandbox.setattr(api_ids, "BUILTIN_MODULE_IDS", {"probe": 43})
    with pytest.raises(ValueError, match="'other'"):
        registry.resolve_modules({"probe": {}}, _facts())


# --- the raw section ---------------------------------------------------------------------

@pytest.mark.parametrize("raw", [[], False, "probe", 0])
def test_bad_top_level_refused(sandbox, raw):
    """Mutant: the emptiness shortcut before the Mapping check (``[]`` and
    ``False`` give None)."""
    _with_probe()
    with pytest.raises(ValueError, match="the section must be a mapping"):
        registry.resolve_modules(raw, _facts())
    with pytest.raises(ValueError, match="the section must be a mapping"):
        registry.resolve_config(SimpleNamespace(modules=raw))


def test_unknown_and_bad_raw(sandbox):
    with pytest.raises(ValueError) as exc:
        registry.resolve_modules({"icebergs": {}}, _facts())
    assert str(exc.value) == "modules: unknown module 'icebergs'; known modules: bgc_traits, biofouling, buoyancy, dvm, oil, regulated_sinking, sea_ice, stokes, windage"
    _with_probe()
    registry.register_module(Echo)
    with pytest.raises(ValueError) as exc:
        registry.resolve_modules({"icebergs": {}}, _facts())
    assert str(exc.value) == "modules: unknown module 'icebergs'; known modules: bgc_traits, biofouling, buoyancy, dvm, echo, oil, probe, regulated_sinking, sea_ice, stokes, windage"
    sandbox.setattr(registry, "BUILTIN_MODULES", {})
    sandbox.setattr(registry, "_RUNTIME_MODULES", {})
    with pytest.raises(ValueError) as exc:
        registry.resolve_modules({"icebergs": {}}, _facts())
    assert str(exc.value) == "modules: unknown module 'icebergs'; known modules: none in this version"
    _with_probe()
    registry.register_module(Echo)
    with pytest.raises(ValueError, match="the settings of 'probe' must be a mapping"):
        registry.resolve_modules({"probe": [1]}, _facts())
    with pytest.raises(ValueError, match="module names"):
        registry.resolve_modules({1: {}}, _facts())
    assert registry.resolve_modules(None, _facts()) is None
    assert registry.resolve_modules({}, _facts()) is None
    assert registry.resolve_config(SimpleNamespace(modules=None)) is None
    got = registry.resolve_modules({"probe": None}, _facts())
    assert got.record["probe"]["config"] == {"backward": "allow", "flag": 255, "level": 0.25}


def test_resolve_config_empty_needs_no_facts(sandbox):
    """Mutant: ``run_facts`` called before the emptiness check (AttributeError)."""
    assert registry.resolve_config(SimpleNamespace(modules={})) is None
    assert registry.resolve_config(SimpleNamespace(modules=None)) is None


def test_module_config_error_names_the_module(sandbox):
    _with_probe()
    with pytest.raises(ValueError) as exc:
        registry.resolve_modules({"probe": {"levle": 1.0}}, _facts())
    assert str(exc.value).startswith("modules.probe: unknown keys ['levle']")


def test_parse_config_must_return_an_instance(sandbox):
    cls = make_module("m", 50)
    cls.parse_config = classmethod(lambda c, raw: None)
    registry.register_module(cls)
    with pytest.raises(TypeError, match="modules.m: parse_config"):
        registry.resolve_modules({"m": {}}, _facts())


# --- the canonical config ----------------------------------------------------------------

@pytest.mark.parametrize("value,type_name", [
    (np.float32(0.5), "numpy.float32"), (np.float64(0.5), "numpy.float64"),
    (np.int64(3), "numpy.int64"), (np.bool_(True), "numpy.bool"),
    (np.array([1.0]), "numpy.ndarray"), (float("nan"), "nan"), (float("inf"), "inf"),
    ({1: 2}, "int"), ([1, np.float32(2.0)], "numpy.float32"),
])
def test_canonical_config_refused(sandbox, value, type_name):
    """A YAML float is a Python float; a NumPy scalar in a config built in Python
    is refused, not converted, naming the key path and the type. Mutant:
    ``isinstance(v, float)`` (lets ``numpy.float64`` through)."""
    registry.register_module(Echo)
    with pytest.raises(ValueError) as exc:
        registry.resolve_modules({"echo": {"value": value}}, _facts())
    msg = str(exc.value)
    assert msg.startswith("modules.echo.value") and type_name in msg, msg


def test_canonical_config_message():
    reg = registry
    with pytest.raises(ValueError) as exc:
        reg._check_json(np.float32(0.5), "modules.probe.level")
    assert str(exc.value) == ("modules.probe.level: numpy.float32 is not a JSON value; "
                              "give a Python float")


@pytest.mark.parametrize("value,recorded", [
    (0.5, 0.5), (1, 1), (True, True), (False, False), ("a", "a"), (None, None),
    ([1, 2], [1, 2]), ((1, 2), [1, 2]), ({"k": 1}, {"k": 1}), ([{"k": [0.5]}], [{"k": [0.5]}]),
])
def test_canonical_config_accepted(sandbox, value, recorded):
    """Mutant: ``type(v) in (int, float, ...)`` without ``bool`` (True refused)."""
    registry.register_module(Echo)
    got = registry.resolve_modules({"echo": {"value": value}}, _facts())
    stored = got.record["echo"]["config"]["value"]
    assert stored == recorded and type(stored) is type(recorded)


def test_canonical_config_must_be_a_mapping(sandbox):
    cls = make_module("m", 50)
    cls.canonical_config = lambda self: [1]
    registry.register_module(cls)
    with pytest.raises(TypeError, match="modules.m: canonical_config"):
        registry.resolve_modules({"m": {}}, _facts())


# --- properties, fields, hooks, streams, backward ----------------------------------------

def test_properties_checked_per_module_and_together(sandbox):
    registry.register_module(make_module("bad", 50, props=(PropertySpec("x", "float16"),)))
    with pytest.raises(ValueError) as exc:
        registry.resolve_modules({"bad": {}}, _facts())
    assert str(exc.value).startswith("modules.bad: property 'x'")
    registry.register_module(make_module("a", 51, props=("x",)))
    registry.register_module(make_module("b", 52, props=("x",)))
    with pytest.raises(ValueError) as exc:
        registry.resolve_modules({"b": {}, "a": {}}, _facts())
    assert "property 'x' is declared by modules 'a' and 'b'" in str(exc.value)
    registry.register_module(make_module("ws", 53, props=(PropertySpec("wet_streak", "int32"),)))
    with pytest.raises(ValueError, match="modules.ws: property 'wet_streak': the name is reserved"):
        registry.resolve_modules({"ws": {}}, _facts())
    registry.register_module(make_module("c", 54, props=("y", "c_z")))
    _with_probe()
    got = registry.resolve_modules({"probe": {}, "c": {}, "a": {}}, _facts())
    names = [p.name for p in got.properties]
    assert names == sorted(names) == ["c_z", "probe_count", "probe_flag", "probe_level", "x", "y"]
    by_name = {m.name: m for m in got.modules}
    assert [p.name for p in by_name["c"].properties] == ["c_z", "y"]


def test_required_fields_refused(sandbox):
    """A sample of a primary field without its ``source_var`` is refused, and so is a
    requirement on a stream the run does not configure (the accepted forms:
    ``tests/test_primary_passive.py``, ``tests/test_sea_ice_contract.py`` and
    ``tests/test_update_state_contract.py``). Mutant: the check of the requirement's form
    dropped."""
    registry.register_module(make_module(
        "f", 50, fields=(FieldRequirement("primary", "temp", "passive_step"),)))
    with pytest.raises(ValueError) as exc:
        registry.resolve_modules({"f": {}}, _facts())
    assert str(exc.value) == ("modules.f: field requirement FieldRequirement(stream='primary', "
                              "var='temp', role='passive_step', evaluator=None, params=None, "
                              "north=None, level=None, units=None, max_interval_s=None, "
                              "warn_interval_s=None, source_var=None) reads the run's own output "
                              "and needs source_var (the variable's name in the run's dataset)")
    registry.register_module(make_module(
        "g", 51, fields=(FieldRequirement("ocean", "temp", "passive_step"),)))
    with pytest.raises(ValueError) as exc:
        registry.resolve_modules({"g": {}}, _facts())
    assert str(exc.value) == ("modules.g: field requirement FieldRequirement(stream='ocean', "
                              "var='temp', role='passive_step', evaluator=None, params=None, "
                              "north=None, level=None, units=None, max_interval_s=None, "
                              "warn_interval_s=None, source_var=None) requires "
                              "data.aux_streams.ocean, which the configuration does not have")


@pytest.mark.parametrize("hook", sorted(set(KNOWN_HOOKS) - registry.DRIVEN_HOOKS))
def test_hooks(sandbox, hook):
    """Every hook not driven is refused (the driven ones: ``tests/test_module_hooks.py``).
    Mutant: the check of ``DRIVEN_HOOKS`` dropped -> red."""
    registry.register_module(make_module("k", 50, kernels=(KernelSpec(hook, print),)))
    with pytest.raises(ValueError) as exc:
        registry.resolve_modules({"k": {}}, _facts())
    assert str(exc.value) == f"modules.k: hook {hook!r} is not driven by this version of KELP"


def test_unknown_hook_and_wrong_kernel_type(sandbox):
    registry.register_module(make_module("k", 50, kernels=(KernelSpec("velocity_hack", print),)))
    with pytest.raises(ValueError) as exc:
        registry.resolve_modules({"k": {}}, _facts())
    assert str(exc.value) == ("modules.k: unknown hook 'velocity_hack'; known hooks: "
                              + ", ".join(KNOWN_HOOKS))
    registry.register_module(make_module("t", 51, kernels=(("post_step", print),)))
    with pytest.raises(TypeError, match="modules.t: .*KernelSpec"):
        registry.resolve_modules({"t": {}}, _facts())


@pytest.mark.parametrize("streams,exc_type", [
    ({"a": 1, "b": 1}, ValueError), ({"a": -1}, ValueError), ({"a": 2 ** 16}, ValueError),
    ({"a": True}, TypeError), ({"a": np.int64(1)}, TypeError), ({"": 0}, ValueError),
    ({1: 0}, TypeError),
])
def test_rng_streams_refused(sandbox, streams, exc_type):
    registry.register_module(make_module("r", 50, streams=streams))
    with pytest.raises(exc_type, match="modules.r: rng_streams"):
        registry.resolve_modules({"r": {}}, _facts())


def test_rng_streams_kept(sandbox):
    registry.register_module(make_module("r", 50, streams={"init_draw": 0, "jibe": 2}))
    got = registry.resolve_modules({"r": {}}, _facts())
    assert dict(got.modules[0].rng_streams) == {"init_draw": 0, "jibe": 2}


def test_backward_policy_from_the_parsed_config(sandbox):
    """Mutant: the policy read from the class instead of the instance (the
    ``refuse`` case passes)."""
    _with_probe()
    with pytest.raises(ValueError) as exc:
        registry.resolve_modules({"probe": {"backward": "refuse"}}, _facts(time_dir=-1.0))
    assert str(exc.value) == ("modules.probe: backward tracking refused by the module "
                              "(backward policy refuse)")
    got = registry.resolve_modules({"probe": {"backward": "refuse"}}, _facts(time_dir=1.0))
    assert got.modules[0].backward.value == "refuse"
    for raw in ({}, {"backward": "freeze_state"}):
        got = registry.resolve_modules({"probe": raw}, _facts(time_dir=-1.0))
        assert got.modules[0].backward.value == raw.get("backward", "allow")
    registry.register_module(make_module("s", 50, backward=SimpleNamespace(value="allow")))
    registry.register_module(make_module("t", 51))
    registry._RUNTIME_MODULES["t"].backward_policy = lambda self: "allow"
    for name in ("s", "t"):
        with pytest.raises(TypeError, match=f"modules.{name}: backward_policy"):
            registry.resolve_modules({name: {}}, _facts())


# --- resources, pair rules, capabilities -------------------------------------------------

def test_resources_through_the_registry(sandbox):
    registry.register_module(make_module("a", 50, writes=("velocity.lock",)))
    registry.register_module(make_module("b", 51, writes=("velocity.lock",)))
    with pytest.raises(ValueError, match="resource 'velocity.lock' takes one writer"):
        registry.resolve_modules({"a": {}, "b": {}}, _facts())
    registry.register_module(make_module("v1", 52, writes=("velocity.vertical",)))
    registry.register_module(make_module("v2", 53, writes=("velocity.vertical",)))
    got = registry.resolve_modules({"v1": {}, "v2": {}}, _facts())
    assert [m.name for m in got.modules] == ["v1", "v2"]
    registry.register_module(make_module("z", 54, props=("zp",)))
    registry.register_module(make_module("y", 55, reads=("extras.zp",), writes=("velocity.base",)))
    registry.register_module(make_module("x", 56, reads=("velocity.base",)))
    got = registry.resolve_modules({"x": {}, "y": {}, "z": {}}, _facts())
    assert [m.name for m in got.modules] == ["z", "y", "x"]
    assert got.modules[0].writes == frozenset({"extras.zp"})
    with pytest.raises(ValueError, match="modules.y: reads 'extras.zp'"):
        registry.resolve_modules({"x": {}, "y": {}}, _facts())


def test_read_without_a_writer_through_the_registry(sandbox):
    """A module reading a single-writer resource no active module writes, and the
    core property, is accepted and ordered by name. Mutant: the writer looked up
    strictly in the run order (``KeyError``)."""
    registry.register_module(make_module("r", 50, reads=("velocity.base", "extras.wet_streak")))
    registry.register_module(make_module("q", 51))
    got = registry.resolve_modules({"r": {}, "q": {}}, _facts())
    assert [m.name for m in got.modules] == ["q", "r"]
    got = registry.resolve_modules({"r": {}}, _facts())
    assert [m.name for m in got.modules] == ["r"]


def test_resources_must_be_resources(sandbox):
    cls = make_module("m", 50)
    cls.resources = lambda self: {"writes": ()}
    registry.register_module(cls)
    with pytest.raises(TypeError, match="modules.m: resources"):
        registry.resolve_modules({"m": {}}, _facts())


def test_pair_rules_through_the_registry(sandbox):
    registry.register_module(make_module("lock", 50, writes=("velocity.lock",)))
    with pytest.raises(ValueError, match="rule 'lock_combined'"):
        registry.resolve_modules({"lock": {}}, _facts(integrator="euler", diffusion="em",
                                                      composition="combined"))
    registry.resolve_modules({"lock": {}}, _facts(integrator="rk2", diffusion="em",
                                                  composition="split_rk"))
    sandbox.setattr(resources, "PAIR_RULES", (PairRule("t", ModuleSel("a"), ModuleSel("b"), "r"),))
    registry.register_module(make_module("a", 51))
    registry.register_module(make_module("b", 52))
    with pytest.raises(ValueError, match="rule 't': module 'a' and module 'b': r"):
        registry.resolve_modules({"b": {}, "a": {}}, _facts())
    registry.resolve_modules({"a": {}}, _facts())


@pytest.mark.parametrize("facts,row", [
    (_facts(integrator="rk45"), "rk45"),
    (_facts(mesh="nemo_cgrid", vertical="z_level"), "nemo_cgrid_3d"),
    (_facts(mesh="fesomc", vertical="sigma"), "fesomc_sigma"),
])
def test_capability_through_the_registry(sandbox, facts, row):
    _with_probe()
    with pytest.raises(ValueError, match=f"module 'probe' is not supported with .*row {row!r}"):
        registry.resolve_modules({"probe": {}}, facts)


def test_capability_allowed_on_healpix(sandbox):
    _with_probe()
    got = registry.resolve_modules({"probe": {}}, _facts(mesh="healpix", vertical="z_level",
                                                         integrator="rk4"))
    assert got.modules[0].capability.row_id == "default"


def test_em_with_rk45_refused_by_the_capability_row(sandbox):
    """``em`` diffusion with RK45, which the composition rule refuses with
    ``NotImplementedError``, is refused by the ``rk45`` row with a
    ``ValueError`` when a module is configured. Mutant: ``run_facts`` lets the
    ``NotImplementedError`` through."""
    _with_probe()
    cfg = AppConfig(mode=ModeConfig(), mesh=MeshConfig(type="fesom2"),
                    numerics=NumericsConfig(integrator="rk45",
                                            diffusion=DiffusionConfig(enabled=True, scheme="em")))
    cfg.modules = {"probe": {}}
    with pytest.raises(ValueError, match="row 'rk45'"):
        registry.resolve_config(cfg)


def test_resolve_config_reads_the_run(sandbox):
    _with_probe()
    cfg = AppConfig(mode=ModeConfig(time_dir=-1.0), mesh=MeshConfig(type="healpix"),
                    numerics=NumericsConfig(integrator="rk2"))
    cfg.modules = {"probe": {"backward": "refuse"}}
    with pytest.raises(ValueError, match="backward tracking refused"):
        registry.resolve_config(cfg)
    cfg.modules = {"probe": {}}
    got = registry.resolve_config(cfg)
    assert got.facts.mesh == "healpix" and got.facts.time_dir == -1.0


# --- optional methods, record, attribute, info lines -------------------------------------

def test_optional_methods(sandbox):
    """Mutant: a missing optional method raises."""
    sandbox.setattr(registry, "OPTIONAL_METHODS", {"later_method": lambda m: "default"})
    _with_probe()
    got = registry.resolve_modules({"probe": {}}, _facts())
    assert got.modules[0].optional["later_method"] == "default"
    cls = make_module("own", 50)
    cls.later_method = lambda self: "own"
    registry.register_module(cls)
    got = registry.resolve_modules({"own": {}}, _facts())
    assert got.modules[0].optional["later_method"] == "own"


def test_record_and_attribute(sandbox):
    _with_probe()
    got = registry.resolve_modules({"probe": {"level": 0.5}}, _facts())
    assert got.record == {"probe": {"config": {"backward": "allow", "flag": 255, "level": 0.5},
                                    "id": 43, "version": "1.0"}}
    assert got.attribute == "probe:1.0"
    assert [p.name for p in got.properties] == ["probe_count", "probe_flag", "probe_level"]
    registry.register_module(make_module("aaa", 50, reads=("extras.probe_flag",), version="2.1"))
    got = registry.resolve_modules({"aaa": {}, "probe": {}}, _facts())
    assert [m.name for m in got.modules] == ["probe", "aaa"]
    assert got.attribute == "probe:1.0 aaa:2.1"
    assert got.record["aaa"] == {"config": {}, "id": 50, "version": "2.1"}


PROBE_BLOCK = [
    "  Modules:           probe",
    "    probe 1.0 (id 43)",
    "      properties:    probe_count int32 initial 7, probe_flag uint8 initial 255, "
    "probe_level float64 initial 0.25",
    "      writes:        extras.probe_count, extras.probe_flag, extras.probe_level",
    "      reads:         none",
    "      backward:      allow",
    "      capability:    allowed (row default)",
]


def test_info_lines(sandbox):
    _with_probe()
    got = registry.resolve_modules({"probe": {}}, _facts())
    assert registry.info_lines(got) == PROBE_BLOCK
    registry.register_module(make_module("aaa", 50, reads=("extras.probe_flag", "velocity.add"),
                                         writes=("velocity.vertical",)))
    got = registry.resolve_modules({"aaa": {}, "probe": {}}, _facts())
    lines = registry.info_lines(got)
    assert lines[0] == "  Modules:           probe, aaa"
    assert lines[1:7] == PROBE_BLOCK[1:]
    assert lines[7:] == [
        "    aaa 1.0 (id 50)",
        "      properties:    none",
        "      writes:        velocity.vertical",
        "      reads:         extras.probe_flag, velocity.add",
        "      backward:      allow",
        "      capability:    allowed (row default)",
    ]
