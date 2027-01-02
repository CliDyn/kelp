"""The ``modules:`` section of the configuration (``AppConfig.modules``) and its
resolution by the module registry when a config is loaded.

Each test names the mutant of the source that turns it red.
"""
from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from kelp.core import config as core_config
from kelp.core.config import AppConfig, load_config
from kelp.engine import registry
from tests._module_probe import Probe

_ALL_EXAMPLES = sorted((Path(__file__).parents[1] / "examples").glob("config_*.yaml"))
#: the examples without a ``modules:`` section, and those with one (each loads)
EXAMPLES = [p for p in _ALL_EXAMPLES if "\nmodules:" not in "\n" + p.read_text(encoding="utf-8")]
MODULE_EXAMPLES = [p for p in _ALL_EXAMPLES if p not in EXAMPLES]

MINIMAL_YAML = """\
mode:
  Fdrift2D: true
  Fdrift3D: false
  time_dir: 1.0
numerics:
  dt: 600.0
  output_freq: 2
  integrator: {integrator}
{diffusion}mesh:
  type: fesom2
  meshpath: mesh
data:
  ncinput: data/run.nc
  inicloud: data/particles.dat
  outstem: output/drift
time:
  start_time_idx: 0
  end_time_idx: 10
"""


def _write(tmp_path, modules_text, integrator="rk2", diffusion=""):
    path = tmp_path / "config.yaml"
    path.write_text(MINIMAL_YAML.format(integrator=integrator, diffusion=diffusion) + modules_text)
    return path


@pytest.fixture
def sandbox(monkeypatch):
    """A registry with no runtime module; restored after the test."""
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    return monkeypatch


def _dump(cfg):
    return json.dumps(dataclasses.asdict(cfg), default=repr, sort_keys=True)


def test_appconfig_fields():
    """Red on a source without the field."""
    assert [f.name for f in dataclasses.fields(AppConfig)] == [
        "mode", "numerics", "mesh", "data", "time", "statistics", "modules"]
    a, b = AppConfig(), AppConfig()
    assert a.modules == {} and b.modules == {}
    assert a.modules is not b.modules


def test_examples_are_there():
    assert len(EXAMPLES) >= 13          # the folder is found; new examples join by themselves
    assert [p.name for p in MODULE_EXAMPLES] == [
        "config_bgc_traits.yaml", "config_biofouling.yaml", "config_dvm_field_light.yaml",
        "config_iceberg.yaml", "config_oil_3d.yaml",
        "config_sea_ice_fesom2.yaml", "config_sea_ice_healpix.yaml",
        "config_sea_ice_two_state.yaml", "config_sediment.yaml",
        "config_sediment_fesomc.yaml", "config_surface_drift.yaml",
        "config_tides.yaml"]


@pytest.mark.parametrize("path", MODULE_EXAMPLES, ids=[p.name for p in MODULE_EXAMPLES])
def test_module_examples_load(path):
    """An example with a ``modules:`` section loads and keeps it."""
    cfg = load_config(str(path))
    expected = {"config_bgc_traits.yaml": {"bgc_traits"},
                "config_biofouling.yaml": {"biofouling"},
                "config_dvm_field_light.yaml": {"dvm"},
                "config_iceberg.yaml": {"iceberg"},
                "config_oil_3d.yaml": {"oil", "stokes"},
                "config_sediment.yaml": {"buoyancy"},
                "config_sediment_fesomc.yaml": {"buoyancy"},
                "config_surface_drift.yaml": {"windage", "stokes"},
                "config_tides.yaml": {"tides"},
                }.get(path.name, {"sea_ice"})
    assert set(cfg.modules) == expected


@pytest.mark.parametrize("path", EXAMPLES, ids=[p.name for p in EXAMPLES])
def test_examples_load_with_empty_modules(path, monkeypatch):
    """An example without the section, with ``modules: {}`` and with ``modules:``
    (null) loads to the same configuration. Mutant: the None branch of
    ``AppConfig.__post_init__`` removed (``load_config`` normalises nothing)."""
    base = load_config(str(path))
    assert base.modules == {}
    reference = _dump(base)
    original = core_config._load_yaml
    for value in ({}, None):
        def patched(p, _value=value):
            data = original(p)
            data["modules"] = _value
            return data
        monkeypatch.setattr(core_config, "_load_yaml", patched)
        cfg = load_config(str(path))
        assert cfg.modules == {} and type(cfg.modules) is dict
        assert _dump(cfg) == reference
    assert AppConfig(modules=None).modules == {}


@pytest.mark.parametrize("text,shown", [("modules: []\n", "list []"),
                                        ("modules: false\n", "bool False"),
                                        ("modules: probe\n", "str 'probe'")])
def test_non_mapping_refused(tmp_path, text, shown):
    """Mutant: ``data.get("modules") or {}`` in ``load_config`` (lets ``[]`` and
    ``false`` through)."""
    with pytest.raises(ValueError) as exc:
        load_config(str(_write(tmp_path, text)))
    assert str(exc.value) == ("config section 'modules' must be a mapping of module names to "
                              f"their settings (or empty), got {shown}")
    with pytest.raises(ValueError, match="config section 'modules' must be a mapping"):
        AppConfig(modules=[1])


def test_empty_and_null_sections_in_yaml(tmp_path):
    for text in ("modules: {}\n", "modules:\n"):
        cfg = load_config(str(_write(tmp_path, text)))
        assert cfg.modules == {}


def test_load_resolves_modules(tmp_path, sandbox):
    """Mutant: the registry call in ``load_config`` removed (no refusal at load)."""
    registry.register_module(Probe)
    cfg = load_config(str(_write(tmp_path, "modules:\n  probe:\n    level: 0.5\n")))
    assert cfg.modules == {"probe": {"level": 0.5}}
    with pytest.raises(ValueError, match="modules: unknown module 'icebergs'"):
        load_config(str(_write(tmp_path, "modules:\n  icebergs: {}\n")))
    with pytest.raises(ValueError, match="module 'probe' is not supported with .*row 'rk45'"):
        load_config(str(_write(tmp_path, "modules:\n  probe: {}\n", integrator="rk45")))


def test_em_with_rk45_refused_at_load(tmp_path, sandbox):
    """``em`` diffusion with RK45, which the composition rule refuses with
    ``NotImplementedError``, is refused at load by the ``rk45`` row with a
    ``ValueError`` when a module is configured; without a module the config
    loads as before (the run refuses it). Mutant: ``run_facts`` lets the
    ``NotImplementedError`` through."""
    registry.register_module(Probe)
    diffusion = "  diffusion:\n    enabled: true\n    scheme: em\n"
    with pytest.raises(ValueError, match="row 'rk45'"):
        load_config(str(_write(tmp_path, "modules:\n  probe: {}\n", integrator="rk45",
                               diffusion=diffusion)))
    cfg = load_config(str(_write(tmp_path, "", integrator="rk45", diffusion=diffusion)))
    assert cfg.modules == {} and cfg.numerics.diffusion.scheme == "em"


def test_config_import_stays_light(tmp_path):
    """In a fresh interpreter a config without the section imports neither the
    engine nor the api; a non-empty section imports them. Mutant: the registry
    imported at module level in ``core/config.py``."""
    with_section = _write(tmp_path, "modules:\n  icebergs: {}\n")
    code = ("import sys\n"
            "def loaded():\n"
            "    return sorted(m for m in sys.modules if m.split('.')[:2] in "
            "(['kelp', 'engine'], ['kelp', 'api']))\n"
            "import kelp.core.config as c\n"
            f"c.load_config({str(EXAMPLES[0])!r})\n"
            "print('WITHOUT', loaded())\n"
            "try:\n"
            f"    c.load_config({str(with_section)!r})\n"
            "except ValueError as exc:\n"
            "    print('REFUSED', exc)\n"
            "print('WITH', loaded())\n")
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    assert out.returncode == 0, out.stderr
    assert "WITHOUT []" in out.stdout, out.stdout
    assert "REFUSED modules: unknown module 'icebergs'" in out.stdout, out.stdout
    with_line = [ln for ln in out.stdout.splitlines() if ln.startswith("WITH ")][0]
    assert "'kelp.engine.registry'" in with_line and "'kelp.api'" in with_line, out.stdout
