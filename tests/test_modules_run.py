"""Physics modules in a run: the properties a configured module declares are
carried, checkpointed and resumed; the ``modules`` section of the run record
and of the statistics compatibility record, the trajectory attribute
``modules`` and the ``Modules:`` block of ``kelp info``; every comparison site
sees the section; nothing changes for a run without modules.

Each test names the mutant of the source that turns it red.
"""
from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import warnings
from contextlib import redirect_stdout
from pathlib import Path
from typing import Dict

import numpy as np
import pytest
import yaml

from kelp.core.properties import PropertySpec
from kelp.engine import registry
from tests import _resume_helpers as rh
from tests import _stats_synth as synth
from tests._module_probe import Echo, Probe, make_module, register_probe_code, with_modules

REPO = Path(__file__).resolve().parents[1]
GRID = {"g": {"lonlat": {"lon": [3, 7, 0.5], "lat": [3, 7, 0.5]}}}
COUNTS = {"grids": GRID, "items": [{"name": "n", "type": "counts", "by": ["cell"], "grid": "g"}]}
PROBE_RECORD = {"probe": {"config": {"backward": "allow", "flag": 255, "level": 0.5}, "id": 43,
                          "version": "1.0"}}


@pytest.fixture
def sandbox(monkeypatch):
    """A registry with no runtime module; restored after the test."""
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    return monkeypatch


@pytest.fixture
def probe(sandbox):
    """The registry sandbox with :class:`Probe` registered."""
    registry.register_module(Probe)
    return sandbox


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _case(tmp_path, ext, *, statistics=None, n_steps=8, **kw):
    return synth.case_2d_yaml(tmp_path, ext=ext, n_steps=n_steps, integrator="rk2",
                              temporal_interp=True, statistics=statistics, **kw)


def _edit_level(cfg, level):
    doc = yaml.safe_load(Path(cfg).read_text())
    doc["modules"]["probe"]["level"] = level
    Path(cfg).write_text(yaml.safe_dump(doc, sort_keys=False))


def _drop_modules(cfg):
    doc = yaml.safe_load(Path(cfg).read_text())
    doc.pop("modules", None)
    Path(cfg).write_text(yaml.safe_dump(doc, sort_keys=False))


def _cut(cfg, step):
    """One CLI job in resume mode, cut after global step ``step`` (rc 75)."""
    import kelp.resume
    from kelp.cli.main import main
    orig = kelp.resume.WallBudget.should_stop
    kelp.resume.WallBudget.should_stop = lambda self, g: int(g) == int(step)
    try:
        rc = main(["run", str(cfg), "--resume", "--max-wall", "600m"])
    finally:
        kelp.resume.WallBudget.should_stop = orig
    assert rc == 75


def _all_mtimes(paths) -> Dict[str, tuple]:
    """mtime and content hash of every file below ``paths``."""
    out: Dict[str, tuple] = {}
    for p in paths:
        p = Path(p)
        if not p.exists():
            out[str(p)] = None
            continue
        files = [p] if p.is_file() else sorted(f for f in p.rglob("*") if f.is_file())
        for f in files:
            out[str(f)] = (os.stat(f).st_mtime_ns, hashlib.sha256(f.read_bytes()).hexdigest())
    return out


def _restart_file(directory):
    """The one standalone restart of a run in resume mode (``out_restart.nc``,
    or ``out_stats_restart.nc`` beside a statistics store)."""
    found = sorted(Path(directory).glob("out*_restart.nc"))
    assert len(found) == 1, found
    return found[0]


def _outputs(tmp_path, ext):
    paths = [tmp_path / f"out{ext}"] + sorted(Path(tmp_path).glob("out*_restart.nc"))
    if (tmp_path / "out_stats.zarr").exists():
        paths.append(tmp_path / "out_stats.zarr")
    return paths


def _global_attrs(path):
    path = Path(path)
    if path.suffix == ".zarr":
        import zarr
        return dict(zarr.open_group(str(path), mode="r").attrs)
    import netCDF4
    with netCDF4.Dataset(str(path)) as ds:
        return {k: ds.getncattr(k) for k in ds.ncattrs()}


def _restart(path):
    from kelp.writers import load_restart
    return load_restart(str(path))


def _stats_root(path):
    import zarr
    return dict(zarr.open_group(str(path), mode="r").attrs)


def _canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def _assert_probe_restart(path, level=0.25):
    import netCDF4
    r = _restart(path)
    ex = r["state"].extras
    n = r["state"].n_particles
    assert ex["probe_count"].dtype == np.int32 and np.all(ex["probe_count"] == 7)
    assert ex["probe_flag"].dtype == np.uint8 and np.all(ex["probe_flag"] == 255)
    assert ex["probe_level"].dtype == np.float64
    assert np.array_equal(ex["probe_level"], np.broadcast_to(np.asarray(level, float), (n,)))
    with netCDF4.Dataset(str(path)) as ds:
        words = str(ds.getncattr("restart_optional")).split()
        for name in ("probe_count", "probe_flag", "probe_level"):
            assert f"restart_extra_{name}" in ds.variables
            assert f"restart_extra_{name}" in words


# ---------------------------------------------------------------------------
# 1-5: properties across checkpoints and resumes; the record compared
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("ext", [".nc", ".zarr"])
def test_properties_carried_checkpointed_and_resumed(tmp_path, probe, ext):
    """An uncut run and the same run cut twice are equal bit for bit, and the
    final restart holds the probe's three properties. Mutants: ``properties=``
    dropped from the realization call (no ``restart_extra_*``); passed only
    for a fresh start (the second job is refused: "not declared by the run")."""
    cfg = with_modules(_case(tmp_path, ext, statistics=COUNTS if ext == ".zarr" else None),
                       {"probe": {}})
    rh.uncut(cfg)
    ref_dir = tmp_path / "ref"
    rh.move_outputs(tmp_path, ref_dir)
    rcs = rh.jobs(cfg, (2, 5))
    assert rcs == [75, 75, 0]
    rh.assert_runs_equal(tmp_path, ref_dir, label=ext)
    _assert_probe_restart(_restart_file(tmp_path))


def test_resume_reads_properties_from_the_restart(tmp_path, probe):
    """Values written into the restart after the first job reach the last
    restart unchanged (nothing in this version changes them, so they are set
    by hand to tell them apart from the initial ones). Mutant: the resumed
    call starts from the initial values of the specs."""
    import netCDF4
    cfg = with_modules(_case(tmp_path, ".nc"), {"probe": {}})
    _cut(cfg, 2)
    restart = tmp_path / "out_restart.nc"
    with netCDF4.Dataset(str(restart), "a") as ds:
        n = ds.variables["restart_extra_probe_level"].shape[0]
        ds.variables["restart_extra_probe_level"][:] = 0.5 + np.arange(n)
    assert rh.jobs(cfg, ()) == [0]
    got = _restart(restart)["state"].extras["probe_level"]
    assert np.array_equal(got, 0.5 + np.arange(n))


def test_changed_module_config_refused_before_output(tmp_path, probe):
    """A resume with another module config, another module version, without
    the section, or (for a run started without modules) with one, is refused
    naming the key, before any output. Mutant: the ``run_record`` attachment
    removed (the resume continues)."""
    from kelp.cli.main import main
    cfg = with_modules(_case(tmp_path, ".zarr", statistics=COUNTS), {"probe": {"level": 0.5}})
    _cut(cfg, 2)
    outs = _outputs(tmp_path, ".zarr")
    before = _all_mtimes(outs)
    _edit_level(cfg, 0.75)
    with pytest.raises(ValueError, match=r"at modules\.probe\.config\.level: 0\.5 in the "
                                         r"checkpoint, 0\.75 now"):
        main(["run", str(cfg), "--resume"])
    assert _all_mtimes(outs) == before
    _edit_level(cfg, 0.5)
    probe.setattr(Probe, "version", "1.1")
    with pytest.raises(ValueError, match=r"at modules\.probe\.version: "):
        main(["run", str(cfg), "--resume"])
    assert _all_mtimes(outs) == before
    probe.setattr(Probe, "version", "1.0")
    _drop_modules(cfg)
    with pytest.raises(ValueError, match=r"at modules: "):
        main(["run", str(cfg), "--resume"])
    assert _all_mtimes(outs) == before

    other = tmp_path / "other"
    other.mkdir()
    cfg2 = _case(other, ".zarr", statistics=COUNTS)
    _cut(cfg2, 2)
    outs2 = _outputs(other, ".zarr")
    before2 = _all_mtimes(outs2)
    with_modules(cfg2, {"probe": {}})
    with pytest.raises(ValueError, match=r"at modules: "):
        main(["run", str(cfg2), "--resume"])
    assert _all_mtimes(outs2) == before2


@pytest.mark.parametrize("ext", [".nc", ".zarr"])
def test_changed_module_config_refused_without_statistics(tmp_path, probe, ext):
    """Without a statistics section the run record is the only guard: a
    resume with another module config is refused naming the key, before any
    output. Mutant: the ``run_record`` attachment removed (the resume
    continues: DID NOT RAISE)."""
    from kelp.cli.main import main
    cfg = with_modules(_case(tmp_path, ext), {"probe": {"level": 0.5}})
    _cut(cfg, 2)
    outs = _outputs(tmp_path, ext)
    assert not (tmp_path / "out_stats.zarr").exists()
    before = _all_mtimes(outs)
    _edit_level(cfg, 0.75)
    with pytest.raises(ValueError, match=r"at modules\.probe\.config\.level: 0\.5 in the "
                                         r"checkpoint, 0\.75 now"):
        main(["run", str(cfg), "--resume"])
    assert _all_mtimes(outs) == before


def test_complete_run_with_changed_modules_is_refused(tmp_path, probe, capsys):
    """Mutant: ``"modules"`` missing from the quick check of a complete run
    (it prints "nothing to do")."""
    from kelp.cli.main import main
    cfg = with_modules(_case(tmp_path, ".zarr"), {"probe": {"level": 0.5}})
    rh.uncut(cfg)
    capsys.readouterr()
    outs = _outputs(tmp_path, ".zarr")
    before = _all_mtimes(outs)
    assert main(["run", str(cfg), "--resume"]) == 0
    assert "nothing to do" in capsys.readouterr().out
    _edit_level(cfg, 0.75)
    with pytest.raises(ValueError, match=r"modules\.probe\.config\.level"):
        main(["run", str(cfg), "--resume"])
    assert "nothing to do" not in capsys.readouterr().out
    assert _all_mtimes(outs) == before


def test_properties_checked_before_the_store_is_reopened(tmp_path, probe):
    """A resume whose module declares another property set (the same name,
    version and config, so the run record is equal) is refused by the resume
    check, before the store is reopened. Mutant: the check removed (the
    refusal then comes later, from the realization, with another message)."""
    from kelp.cli.main import main
    cfg = with_modules(_case(tmp_path, ".zarr", statistics=COUNTS), {"probe": {}})
    _cut(cfg, 2)
    outs = _outputs(tmp_path, ".zarr")
    before = _all_mtimes(outs)
    own = Probe.properties
    probe.setattr(Probe, "properties",
                  lambda self: own(self) + (PropertySpec("probe_extra", "int8", to_write=False),))
    with pytest.raises(ValueError, match=(
            r"resume: the checkpoint .*_restart\.nc carries the properties probe_count "
            r"int32, probe_flag uint8, probe_level float64, the run declares probe_count "
            r"int32, probe_extra int8, probe_flag uint8, probe_level float64")):
        main(["run", str(cfg), "--resume"])
    assert _all_mtimes(outs) == before


# ---------------------------------------------------------------------------
# 6-8: the attribute and the two records, absent and present
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("ext", [".nc", ".zarr"])
def test_writer_attribute_names_modules_in_run_order(tmp_path, sandbox, ext):
    """The attribute lists the modules in run order (the writer of a property
    before its reader), not in the order of the YAML. Mutants: the attribute
    built from the YAML order; the attribute set after the writer is created
    (absent)."""
    from kelp.tracking import run_tracking
    from kelp.core.config import load_config
    registry.register_module(make_module("b_mod", 50, props=("p_b",)))
    registry.register_module(make_module("a_mod", 51, reads=("extras.p_b",)))
    cfg = with_modules(_case(tmp_path, ext), {"a_mod": {}, "b_mod": {}})
    assert list(yaml.safe_load(cfg.read_text())["modules"]) == ["a_mod", "b_mod"]
    run_tracking(load_config(str(cfg)))
    assert _global_attrs(tmp_path / f"out{ext}")["modules"] == "b_mod:1.0 a_mod:1.0"


def _records(tmp_path, ext=".zarr"):
    """The run record of the trajectory store and of the restart, the
    statistics root ``compat`` and the ``compat`` of the restart's statistics."""
    attrs = _global_attrs(tmp_path / f"out{ext}")
    r = _restart(_restart_file(tmp_path))
    return {"store": json.loads(attrs["kelp_run_record"]),
            "restart": json.loads(r["run_record"]),
            "stats": _stats_root(tmp_path / "out_stats.zarr")["compat"],
            "restart_stats": r["statistics"]["meta"]["compat"],
            "attrs": attrs}


@pytest.mark.parametrize("section", ["absent", "empty", "null"])
def test_empty_modules_section_is_byte_identical(tmp_path, section):
    """A run with ``modules: {}`` or ``modules:`` (null) equals the run without
    the key bit for bit, and none of the five places holds a ``modules`` entry.
    Mutants: an unconditional attachment in ``run_record``, in
    ``compat_record`` or of the attribute."""
    cfg = _case(tmp_path, ".zarr", statistics=COUNTS)
    assert rh.jobs(cfg, (3,)) == [75, 0]
    ref = tmp_path / "ref"
    rh.move_outputs(tmp_path, ref)
    if section != "absent":
        with_modules(cfg, {} if section == "empty" else None)
        assert "modules" in yaml.safe_load(cfg.read_text())
    assert rh.jobs(cfg, (3,)) == [75, 0]
    rh.assert_runs_equal(tmp_path, ref, label=section)
    rec = _records(tmp_path)
    assert "modules" not in rec["attrs"]
    assert "modules" not in rec["store"] and "modules" not in rec["restart"]
    assert "modules" not in rec["stats"] and "modules" not in rec["restart_stats"]


def test_modules_section_present_and_exact(tmp_path, probe):
    """The ``modules`` section of both run records, of the statistics root
    ``compat`` and of the restart's statistics ``compat``, and the attribute."""
    cfg = with_modules(_case(tmp_path, ".zarr", statistics=COUNTS), {"probe": {"level": 0.5}})
    assert rh.jobs(cfg, (3,)) == [75, 0]
    rec = _records(tmp_path)
    assert rec["store"]["modules"] == PROBE_RECORD
    assert rec["restart"]["modules"] == PROBE_RECORD
    text = _canonical(PROBE_RECORD)
    want = {"text": text, "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}
    assert rec["stats"]["modules"] == want
    assert rec["restart_stats"]["modules"] == want
    assert rec["attrs"]["modules"] == "probe:1.0"


# ---------------------------------------------------------------------------
# 9-10: the statistics leg path and the statistics merge
# ---------------------------------------------------------------------------

def test_statistics_leg_resume_compares_modules(tmp_path, probe):
    """A statistics leg resumed from a restart written with another module
    config is refused in preflight, before any writer. Mutant: ``"modules"``
    missing from the compared sections of the statistics resume."""
    from kelp.statistics.collection import StatisticsSet
    from kelp.writers import load_restart
    from tests.test_statistics_restart import _config, _init, _leg, _numerics
    case = synth.case_2d(n_time=20)
    cfg = _config(case, _numerics("rk2"), tmp_path, n_steps=16)
    cfg1 = dataclasses.replace(cfg, modules={"probe": {"level": 0.5}})
    restart = tmp_path / "r.nc"
    _leg(case, cfg1, _init(), store=tmp_path / "l1.zarr", restart=restart, n_steps=8)
    r = load_restart(str(restart))
    cfg2 = dataclasses.replace(cfg, modules={"probe": {"level": 0.75}})

    def _begin(self, **k):
        raise AssertionError("begin was reached: the resume was not refused by preflight")

    probe.setattr(StatisticsSet, "begin", _begin)
    seg = tmp_path / "seg.nc"
    with pytest.raises(ValueError, match=r"modules\.probe\.config\.level differs"):
        _leg(case, cfg2, r["state"], store=tmp_path / "l2.zarr", restart=restart, n_steps=8,
             start_step_i=8, R=r["statistics"], path=seg)
    assert not seg.exists() and not (tmp_path / "l2.zarr").exists()


def _hand_store(tmp, name, modules, particle_offset):
    """A statistics store of three particles written by hand (no tracker), its
    configuration carrying ``modules``."""
    from kelp.core.config import AppConfig, MeshConfig, NumericsConfig
    from kelp.core.particles import make_state
    from kelp.statistics.collection import build_statistics_set
    from kelp.statistics.config import parse_statistics
    from tests.test_statistics_merge import EPOCH, HAND, _hand_case
    case = _hand_case(EPOCH)
    num = NumericsConfig(dt=3600.0, integrator="euler")
    cfg = AppConfig(mode=case.mode, numerics=num, mesh=MeshConfig(type="fesom2"),
                    statistics=parse_statistics(HAND, Path(tmp)), modules=modules)
    path = Path(tmp) / name
    n, steps = 3, 4
    stats = build_statistics_set(cfg, case.mesh, case.ds, n_particles=n, planned_steps=steps,
                                 output_path=str(path), particle_offset=particle_offset)
    lon, lat = np.full(n, 5.0), np.full(n, 5.0)
    stats.begin(mesh=case.mesh, state=make_state(lon, lat), mode=case.mode, numerics=num,
                t_g0=0.0, on_axis=True, epoch=EPOCH, dt=3600.0, direction=1, start_step_i=0,
                n_steps=steps, particle_offset=particle_offset, realization_id=0)
    for g in range(steps):
        stats.update(make_state(lon, lat), make_state(lon, lat), g)
    stats.commit(steps - 1)
    return path


def test_statistics_merge_compares_modules(tmp_path, probe):
    """Shards written with other module configs are refused naming
    ``modules``; equal ones merge and the merged root keeps the section.
    Mutant: ``"modules"`` missing from the compared sections of the merge."""
    from kelp.statistics.merge import concat_statistics
    a = _hand_store(tmp_path, "a.zarr", {"probe": {"level": 0.5}}, 10)
    b = _hand_store(tmp_path, "b.zarr", {"probe": {"level": 0.75}}, 13)
    with pytest.raises(ValueError, match=r"modules\.probe\.config\.level"):
        concat_statistics([str(a), str(b)], str(tmp_path / "m.zarr"), kind="shards",
                          expected_particles=6)
    assert not (tmp_path / "m.zarr").exists()
    c = _hand_store(tmp_path, "c.zarr", {"probe": {"level": 0.5}}, 13)
    merged = concat_statistics([str(a), str(c)], str(tmp_path / "m.zarr"), kind="shards",
                               expected_particles=6)
    assert _stats_root(merged)["compat"]["modules"] == _stats_root(a)["compat"]["modules"]
    assert json.loads(_stats_root(merged)["compat"]["modules"]["text"]) == PROBE_RECORD


# ---------------------------------------------------------------------------
# 11-12: realizations; refusals before any output
# ---------------------------------------------------------------------------

def test_every_realization_carries_the_properties(tmp_path, probe):
    """Mutant: ``properties=`` only for the first realization."""
    from kelp.tracking import run_tracking
    import zarr
    cfg = synth.case_2d_config(tmp_path, ext=".zarr", n_steps=6, num_runs=2, run_interval=2,
                               checkpoint_freq=3)
    cfg = dataclasses.replace(cfg, modules={"probe": {}})
    run_tracking(cfg)
    for ire in (0, 1):
        out = tmp_path / f"out_r{ire}.zarr"
        assert _global_attrs(out)["modules"] == "probe:1.0"
        g = zarr.open_group(str(out), mode="r")
        for name, value, dtype in (("probe_count", 7, np.int32), ("probe_flag", 255, np.uint8),
                                   ("probe_level", 0.25, np.float64)):
            arr = np.asarray(g[f"restart_extra_{name}"])
            assert arr.dtype == dtype and np.all(arr == value), (ire, name)


@pytest.mark.parametrize("kind", ["rk45", "backward"])
def test_refused_module_config_leaves_no_output(tmp_path, probe, kind):
    """A config built in Python (no ``load_config``) is resolved by the run
    before any output. Mutant: the resolution moved after the writer is
    opened (a store exists)."""
    from kelp.tracking import run_tracking
    if kind == "rk45":
        cfg = synth.case_2d_config(tmp_path, ext=".zarr", n_steps=4, integrator="rk45",
                                   temporal_interp=False)
        cfg = dataclasses.replace(cfg, modules={"probe": {}})
        match = r"row 'rk45'"
    else:
        cfg = synth.case_2d_config(tmp_path, ext=".zarr", n_steps=4, time_dir=-1.0,
                                   start_time_idx=5)
        cfg = dataclasses.replace(cfg, modules={"probe": {"backward": "refuse"}})
        match = r"backward tracking refused by the module"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match=match):
            run_tracking(cfg)
    assert not (tmp_path / "out.zarr").exists()
    assert not list(tmp_path.glob("out*restart*"))


# ---------------------------------------------------------------------------
# 13-14: kelp info
# ---------------------------------------------------------------------------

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


def _info(cfg, *extra):
    from kelp.cli.main import main
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = main(["info", str(cfg), *extra])
    assert rc == 0
    return buf.getvalue()


def _untimed(lines):
    """The lines without their elapsed times (``(0.2s)``), which vary between calls."""
    return [re.sub(r"\(\d+\.\d+s\)", "(s)", ln) for ln in lines]


def test_kelp_info_modules_block(tmp_path, probe):
    """The block follows the release lines and the ``Run:`` line and comes before the float32 line;
    in a fresh interpreter ``kelp info`` prints it without importing the
    tracking loop. Mutants: the block printed after the float32 line;
    ``info_lines`` imported through ``kelp.tracking``."""
    cfg = _case(tmp_path, ".zarr", max_age_days=0.25, output_float32=True)
    plain = _info(cfg)
    assert "Modules:" not in plain
    with_modules(cfg, {"probe": {}})
    lines = _info(cfg).splitlines()
    i = lines.index(PROBE_BLOCK[0])
    assert lines[i:i + len(PROBE_BLOCK)] == PROBE_BLOCK
    release = next(k for k, ln in enumerate(lines) if ln.startswith("  Max age:"))
    float32 = next(k for k, ln in enumerate(lines) if ln.startswith("  Trajectory output: float32"))
    assert lines[release + 1].split()[0] == "Run:"
    assert release + 2 == i and i + len(PROBE_BLOCK) == float32
    without = [ln for k, ln in enumerate(lines) if not i <= k < i + len(PROBE_BLOCK)]
    assert _untimed(without) == _untimed(plain.splitlines())

    code = (register_probe_code()
            + "import sys\n"
              "from kelp.cli.main import main\n"
              f"rc = main(['info', {str(cfg)!r}])\n"
              "heavy = [m for m in ('kelp.tracking', 'kelp.numerics.integrators') "
              "if m in sys.modules]\n"
              "print('RC', rc, 'IMPORTED', heavy)\n")
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, cwd=str(REPO),
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    assert out.returncode == 0, out.stderr
    assert "RC 0 IMPORTED []" in out.stdout, (out.stdout, out.stderr)
    assert "\n".join(PROBE_BLOCK) in out.stdout


def test_kelp_info_resume_names_modules(tmp_path, probe):
    """Mutant: ``"modules"`` missing from the quick check of ``kelp info``
    (it says "resumable")."""
    cfg = with_modules(_case(tmp_path, ".zarr"), {"probe": {"level": 0.5}})
    doc = yaml.safe_load(cfg.read_text())
    doc["numerics"].update({"resume": "auto", "max_wall_minutes": 55})
    cfg.write_text(yaml.safe_dump(doc, sort_keys=False))
    _cut(cfg, 2)
    assert "    state:           resumable" in _info(cfg).splitlines()
    _edit_level(cfg, 0.75)
    state = [ln for ln in _info(cfg).splitlines() if ln.startswith("    state:")]
    assert state == ["    state:           not resumable: modules.probe.config.level is 0.5 at "
                     "the checkpoint, 0.75 in this configuration"]


@pytest.fixture
def echo(sandbox):
    """The registry sandbox with :class:`Echo` registered."""
    registry.register_module(Echo)
    return sandbox


def _edit_echo(cfg, value):
    doc = yaml.safe_load(Path(cfg).read_text())
    doc["modules"]["echo"]["value"] = value
    Path(cfg).write_text(yaml.safe_dump(doc, sort_keys=False))


def test_first_difference_exact_under_modules_only():
    """Under ``modules`` a leaf is compared as canonical JSON text, so ``1``
    and ``1.0``, ``[{"k": true}]`` and ``[{"k": 1}]`` differ; the sections of
    KELP itself keep Python equality (``3600`` equals ``3600.0``, a bool
    still differs from an int). Mutants: leaves compared by Python equality
    under ``modules`` (the module cases give None); every leaf compared as
    text (the ``run`` case gives a difference)."""
    from kelp.resume import _canonical_json, first_difference

    def rec(dt, value):
        return _canonical_json({"run": {"numerics": {"dt": dt}},
                                "modules": {"m": {"config": {"value": value}, "id": 41,
                                                  "version": "1.0"}}})

    assert first_difference(rec(3600, 1), rec(3600, 1.0)) == (
        "modules.m.config.value", 1, 1.0)
    assert first_difference(rec(3600, [{"k": True}]), rec(3600, [{"k": 1}])) == (
        "modules.m.config.value", [{"k": True}], [{"k": 1}])
    assert first_difference(rec(3600, [True]), rec(3600, [1]),
                            sections=("run", "data_stat", "outputs", "modules")) == (
        "modules.m.config.value", [True], [1])
    assert first_difference(rec(3600, [1, 2]), rec(3600, [1, 2])) is None
    # the sections of KELP itself: the comparison of 1.3.0
    assert first_difference(rec(3600, 1), rec(3600.0, 1)) is None
    assert first_difference(rec(True, 1), rec(1, 1)) == ("run.numerics.dt", True, 1)


@pytest.mark.parametrize("ext", [".nc", ".zarr"])
def test_module_bool_to_int_refused_on_a_cut_run(tmp_path, echo, ext):
    """Without statistics the run record is the only guard: a module setting
    changed from ``[true]`` to ``[1]`` is refused naming the key, before the
    trajectory store is reopened (not by the store's reopen check), and
    nothing is written. Mutant: leaves under ``modules`` compared by Python
    equality (the opaque reopen error)."""
    from kelp.cli.main import main
    cfg = with_modules(_case(tmp_path, ext), {"echo": {"value": [True]}})
    _cut(cfg, 2)
    outs = _outputs(tmp_path, ext)
    assert not (tmp_path / "out_stats.zarr").exists()
    before = _all_mtimes(outs)
    _edit_echo(cfg, [1])
    with pytest.raises(ValueError, match=r"at modules\.echo\.config\.value: \[True\] in the "
                                         r"checkpoint, \[1\] now"):
        main(["run", str(cfg), "--resume"])
    assert _all_mtimes(outs) == before


def test_module_bool_to_int_refused_on_a_complete_run(tmp_path, echo, capsys):
    """A complete run whose module setting changed from ``[true]`` to ``[1]``
    is refused, not "nothing to do". Mutant: leaves under ``modules``
    compared by Python equality (exit 0, nothing to do)."""
    from kelp.cli.main import main
    cfg = with_modules(_case(tmp_path, ".zarr"), {"echo": {"value": [True]}})
    rh.uncut(cfg)
    capsys.readouterr()
    outs = _outputs(tmp_path, ".zarr")
    before = _all_mtimes(outs)
    _edit_echo(cfg, [1])
    with pytest.raises(ValueError, match=r"modules\.echo\.config\.value"):
        main(["run", str(cfg), "--resume"])
    assert "nothing to do" not in capsys.readouterr().out
    assert _all_mtimes(outs) == before


def test_kelp_info_resume_names_a_bool_to_int_change(tmp_path, echo):
    """Mutant: leaves under ``modules`` compared by Python equality (it says
    "resumable")."""
    cfg = with_modules(_case(tmp_path, ".zarr"), {"echo": {"value": [True]}})
    doc = yaml.safe_load(cfg.read_text())
    doc["numerics"].update({"resume": "auto", "max_wall_minutes": 55})
    cfg.write_text(yaml.safe_dump(doc, sort_keys=False))
    _cut(cfg, 2)
    assert "    state:           resumable" in _info(cfg).splitlines()
    _edit_echo(cfg, [1])
    state = [ln for ln in _info(cfg).splitlines() if ln.startswith("    state:")]
    assert state == ["    state:           not resumable: modules.echo.config.value is [True] "
                     "at the checkpoint, [1] in this configuration"]


def test_records_without_modules_import_no_registry(tmp_path):
    """Without ``modules:`` the run record, the statistics compatibility
    record and ``kelp info --resume`` (on a run cut by a checkpoint, so its
    quick check of the record runs) leave the module registry and ``kelp.api``
    unimported, in a fresh interpreter (of ``kelp.engine`` only the status
    codes, which the statistics items import). Mutant: the registry imported
    in ``resume.modules_section`` before its emptiness check."""
    cfg = _case(tmp_path, ".zarr", statistics=COUNTS)
    doc = yaml.safe_load(cfg.read_text())
    assert "modules" not in doc
    doc["numerics"].update({"resume": "auto", "max_wall_minutes": 55})
    cfg.write_text(yaml.safe_dump(doc, sort_keys=False))
    _cut(cfg, 2)
    code = ("import json, sys\n"
            "from types import SimpleNamespace\n"
            "from kelp import resume\n"
            "from kelp.cli.main import main\n"
            "from kelp.core.config import load_config\n"
            "from kelp.statistics.collection import compat_record\n"
            f"cfg = load_config({str(cfg)!r})\n"
            "rec = json.loads(resume.run_record(cfg, None, selection={}, outputs={}))\n"
            "comp = compat_record(cfg, None, temporal_interp=True, composition=None,\n"
            "                     time_averaging='instant',\n"
            "                     inputs=SimpleNamespace(provenance={}))\n"
            f"rc = main(['info', {str(cfg)!r}, '--resume'])\n"
            "loaded = sorted(m for m in sys.modules if m.split('.')[:2] == ['kelp', 'api']\n"
            "                or (m.startswith('kelp.engine.') and m != 'kelp.engine.status'))\n"
            "print('RC', rc, 'LOADED', loaded, 'SECTIONS', 'modules' in rec, 'modules' in comp)\n")
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, cwd=str(REPO),
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    assert out.returncode == 0, out.stderr
    assert "    state:           resumable" in out.stdout.splitlines(), out.stdout
    assert "RC 0 LOADED [] SECTIONS False False" in out.stdout, (out.stdout, out.stderr)


# ---------------------------------------------------------------------------
# 15: concatenation of trajectory shards
# ---------------------------------------------------------------------------

def test_concat_refuses_shards_with_other_modules(tmp_path, probe):
    """Shards of which one ran with the probe and one without are refused
    naming ``modules``; shards that both ran with it concatenate and keep the
    attribute."""
    sys.path.insert(0, str(REPO / "utils"))
    try:
        from concat_trajectories import concat_trajectories
        from split_seeds import split_seeds
    finally:
        sys.path.remove(str(REPO / "utils"))
    from kelp.tracking import run_tracking
    cfg = synth.case_2d_config(tmp_path, ext=".zarr", n_particles=6, n_steps=4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        files = split_seeds(cfg.data.inicloud, 2, outdir=tmp_path / "sh")

    def shard(k, modules):
        out = tmp_path / ("with" if modules else "without") / f"s{k}.zarr"
        out.parent.mkdir(exist_ok=True)
        data = dataclasses.replace(cfg.data, inicloud=str(files[k]), output_path=str(out))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            run_tracking(dataclasses.replace(cfg, data=data, modules=modules))
        return out

    with_probe = [shard(0, {"probe": {}}), shard(1, {"probe": {}})]
    mixed = [with_probe[0], shard(1, {})]
    with pytest.raises(ValueError, match="modules"):
        concat_trajectories(mixed, tmp_path / "m_mixed.zarr")
    merged = tmp_path / "m.zarr"
    concat_trajectories(with_probe, merged)
    assert _global_attrs(merged)["modules"] == "probe:1.0"
