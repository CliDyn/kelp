"""Which module properties a run writes to the trajectory output, and the rules checked
when the modules are resolved: ``PropertySpec.to_write`` (default True, a Python or
NumPy bool), ``written_properties``, written integer properties (their record fill) and the refusal
of a written property named like a ``mode.sample_vars`` field, ``RunFacts.sample_vars``,
and the ``output:`` line of ``kelp info``.

Every refusal is checked through ``load_config`` on a YAML configuration and through
``kelp info`` and ``kelp run`` on the same file, with nothing written into the run
folder.  Each test names the mutant of the source that turns it red.
"""
from __future__ import annotations

import numpy as np
import pytest

from kelp.api import PropertySpec
from kelp.core.config import AppConfig, MeshConfig, ModeConfig, NumericsConfig, load_config
from kelp.core.properties import WET_STREAK, check_property_specs, written_properties
from kelp.engine import registry
from kelp.engine.capabilities import RunFacts, run_facts
from tests._info_refusal import refusal
from tests._module_probe import Probe, make_module

#: the interfaces of the one-column case, m
LEVELS = (0.0, 10.0, 25.0, 50.0)


@pytest.fixture
def sandbox(monkeypatch, tmp_path):
    """A registry with no runtime module, restored after the test; generated drivers in a
    folder of the test's own."""
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path / "generated"))
    return monkeypatch


def _facts():
    return RunFacts(backend="numba", mesh="fesom2", vertical="z_level", integrator="euler",
                    diffusion="off", composition=None, time_dir=1.0)


def _runnable(tmp_path, name, modules, *, sample_vars=None):
    """A configured 3-D run of the one-column case in ``tmp_path / name``: ``(config path,
    run folder)``; the mesh and the data in ``tmp_path / "data"``."""
    from tests._column_mesh import column_config, column_files, seed_rows
    data_dir = tmp_path / "data"
    if (data_dir / "data.nc").exists():
        mesh, data = data_dir / "fesom.mesh.diag.nc", data_dir / "data.nc"
    else:
        mesh, data = column_files(data_dir, LEVELS, n_time=2)
    mode = None if sample_vars is None else {"sample_vars": list(sample_vars)}
    run_dir = tmp_path / name
    cfg = column_config(run_dir, mesh, data, seed_rows([5.0, 20.0]), dt=600.0, n_steps=2,
                        modules=modules, mode=mode)
    return cfg, run_dir


def _assert_refused(cfg, run_dir, want):
    """``load_config``, ``kelp info`` and ``kelp run`` refuse ``cfg`` with exactly ``want``
    (``kelp info`` as one error line, exit status 1), and the run folder holds nothing
    new."""
    from kelp.cli.main import main
    from tests._info_refusal import info_error
    before = sorted(p.name for p in run_dir.iterdir())
    with pytest.raises(ValueError) as exc:
        load_config(str(cfg))
    assert str(exc.value) == want
    assert info_error(cfg) == want
    with refusal(ValueError) as exc:
        main(["run", str(cfg)])
    assert str(exc.value) == want
    assert sorted(p.name for p in run_dir.iterdir()) == before


def _fill_message(module, prop, dtype, fill):
    return (f"modules.{module}: property '{prop}': initial equals the fill {fill} of a {dtype} "
            "record (the value where a record has none); valid: another initial value")


def _sampled_message(module, prop):
    return (f"modules.{module}: property '{prop}' is written to the trajectory output, and "
            "mode.sample_vars writes a sampled field of the same name; valid: a property name "
            "not in mode.sample_vars, or PropertySpec(..., to_write=False)")


def test_to_write_default_and_core_property():
    """A property is written by default; the core property ``wet_streak`` is not;
    ``written_properties`` keeps the given order and drops the unwritten ones.

    Mutants: the default ``to_write = False`` -> red; ``WET_STREAK`` without
    ``to_write=False`` -> red."""
    assert PropertySpec("p", "float64").to_write is True
    assert WET_STREAK.to_write is False
    z = PropertySpec("z_kept", "float64")
    a = PropertySpec("a_out", "float32")
    hidden = PropertySpec("m_hidden", "float64", to_write=False)
    assert written_properties([z, hidden, a]) == (z, a)
    assert written_properties([hidden]) == ()
    assert written_properties(()) == ()


def test_to_write_must_be_a_bool():
    """``check_property_specs`` refuses a ``to_write`` that is not a bool, ``int`` 1 and 0
    included; ``True``, ``False`` and ``numpy.bool_`` pass.

    Mutants: the check dropped -> red; ``isinstance(x, (bool, int))`` (lets 1 through) -> red."""
    for value in (1, 0, "yes", None, 1.0):
        with pytest.raises(ValueError) as exc:
            check_property_specs([PropertySpec("p", "float64", to_write=value)])
        assert str(exc.value) == f"property 'p': to_write {value!r}; valid: True or False"
    for value in (True, False, np.bool_(True)):
        spec = PropertySpec("p", "float64", to_write=value)
        assert check_property_specs([spec]) == (spec,)


@pytest.mark.parametrize("dtype, fill", [("int8", -127), ("int32", -2147483647),
                                         ("int64", -9223372036854775806), ("uint8", 255)])
def test_written_integer_property(sandbox, tmp_path, dtype, fill):
    """A written integer property resolves, from ``load_config``, as does the same property
    with ``to_write=False`` and written float properties beside it; a written integer
    property whose initial value equals its dtype's record fill is refused before any
    output, from ``load_config``, ``kelp info`` and ``kelp run``.

    Mutants: the old refusal of written integers kept -> red; the fill check dropped -> red
    on the refused run; the fill check ignoring ``to_write`` -> red on the unwritten
    property with the fill as initial value."""
    registry.register_module(make_module("hits", 60, props=(
        PropertySpec("n_hits", dtype, initial=0),)))
    cfg, _ = _runnable(tmp_path, "written", {"hits": {}})
    assert load_config(str(cfg)).modules == {"hits": {}}

    registry.register_module(make_module("filled", 63, props=(
        PropertySpec("n_filled", dtype, initial=fill),)))
    cfg, run_dir = _runnable(tmp_path, "refused", {"filled": {}})
    _assert_refused(cfg, run_dir, _fill_message("filled", "n_filled", dtype, fill))

    # the fill of int64 is beyond the bound of any int64 property (2**53)
    kept = -2 ** 53 if dtype == "int64" else fill
    registry.register_module(make_module("kept", 61, props=(
        PropertySpec("n_kept", dtype, initial=kept, to_write=False),)))
    registry.register_module(make_module("floats", 62, props=(
        PropertySpec("f_single", "float32"), PropertySpec("f_double", "float64"))))
    for name, modules in (("kept", {"kept": {}}), ("floats", {"floats": {}}),
                          ("both", {"kept": {}, "floats": {}, "hits": {}})):
        cfg, _ = _runnable(tmp_path, name, modules)
        assert load_config(str(cfg)).modules == modules


def test_written_property_named_like_a_sampled_field(sandbox, tmp_path):
    """A written property named like a ``mode.sample_vars`` entry is refused before any
    output, from ``load_config``, ``kelp info`` and ``kelp run``; the same property with
    ``to_write=False``, or the written property with other sampled fields, resolves.

    Mutants: the check reads ``RunFacts`` without ``sample_vars`` filled (``run_facts``
    leaves ``()``) -> red; the check ignoring ``to_write`` -> red on the unwritten
    property."""
    registry.register_module(make_module("thermo", 60, props=(
        PropertySpec("temp", "float64", initial=0.0),)))
    cfg, run_dir = _runnable(tmp_path, "refused", {"thermo": {}}, sample_vars=["salt", "temp"])
    _assert_refused(cfg, run_dir, _sampled_message("thermo", "temp"))

    cfg, _ = _runnable(tmp_path, "other", {"thermo": {}}, sample_vars=["salt"])
    assert load_config(str(cfg)).modules == {"thermo": {}}
    registry.register_module(make_module("quiet", 61, props=(
        PropertySpec("temp", "float64", initial=0.0, to_write=False),)))
    cfg, _ = _runnable(tmp_path, "quiet", {"quiet": {}}, sample_vars=["temp"])
    assert load_config(str(cfg)).modules == {"quiet": {}}


def test_run_facts_sample_vars():
    """``RunFacts.sample_vars`` holds ``mode.sample_vars`` in their order, ``()`` without;
    it is not part of ``describe()``; a hand-built ``RunFacts`` gets ``()``.

    Mutant: the field filled from ``statistics.variables`` -> red."""
    def config(sample_vars):
        return AppConfig(mode=ModeConfig(Fdrift3D=True, sample_vars=sample_vars),
                         mesh=MeshConfig(type="fesom2"),
                         numerics=NumericsConfig(integrator="euler"))

    with_vars = run_facts(config(["temp", "salt"]))
    assert with_vars.sample_vars == ("temp", "salt")
    without = run_facts(config([]))
    assert without.sample_vars == ()
    assert with_vars.describe() == without.describe() == (
        "backend numba, mesh fesom2, vertical z_level, integrator euler, diffusion off")
    assert _facts().sample_vars == ()


def test_info_output_line(sandbox):
    """``kelp info`` prints ``output:`` right after a module's ``properties:`` line, naming
    its written properties only; a module without a written property prints no such line.

    Mutants: the line for every property -> red; the line always printed (``output:
    none``) -> red on the probe."""
    from tests.test_module_registry import PROBE_BLOCK
    section = {"w_sink": {"source": "constant", "value": 1.0e-3},
               "surface_outcome": "clamp_alive", "bed_outcome": "clamp_alive"}
    lines = registry.info_lines(registry.resolve_modules({"buoyancy": section}, _facts()))
    at = lines.index("      properties:    w_sink float64 initial 0.0")
    assert lines[at + 1] == "      output:        w_sink"
    assert sum(line.startswith("      output:") for line in lines) == 1

    registry.register_module(make_module("mix", 60, props=(
        PropertySpec("b_hidden", "float32", to_write=False), PropertySpec("c_out", "float64"),
        PropertySpec("a_out", "float64"))))
    lines = registry.info_lines(registry.resolve_modules({"mix": {}}, _facts()))
    at = [i for i, line in enumerate(lines) if line.startswith("      properties:")]
    assert len(at) == 1
    assert lines[at[0] + 1] == "      output:        a_out, c_out"

    registry.register_module(Probe)
    lines = registry.info_lines(registry.resolve_modules({"probe": {}}, _facts()))
    assert lines == PROBE_BLOCK
