"""The resume keys, the run record, the checkpoint discovery and the wall
budget clock (``kelp.resume``).

Every test builds its files in ``tmp_path``: a synthetic 2-D case
(``tests._stats_synth.case_2d_config``), restart files written by hand with
netCDF4, trajectory stores written by ``TrajectoryWriter`` and statistics
stores created by ``StatisticsStore``.
"""
from __future__ import annotations

import dataclasses
import json
import os
import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tests import _stats_synth as synth

GRID = {"g": {"lonlat": {"lon": [3, 7, 0.5], "lat": [3, 7, 0.5]}}}
COUNTS = {"grids": GRID, "items": [{"name": "n", "type": "counts", "by": ["cell"], "grid": "g"}]}
MESH = SimpleNamespace(rotation_angles=None, _gh_cell_size=0.5)

#: The compatibility record's skip list before the resume keys existed.
OLD_COMPAT_SKIP = {
    "data": ("output_path", "inicloud", "particle_offset"),
    "numerics": ("output_freq", "output_flush_every", "checkpoint_freq", "prefetch_size",
                 "shared_fields_dir", "shared_fields_generation"),
}


def _with(cfg, **changes):
    """``cfg`` with ``<section>__<field>=value`` replaced."""
    sections = {}
    for key, value in changes.items():
        sec, _, name = key.partition("__")
        sections.setdefault(sec, {})[name] = value
    for sec, kw in sections.items():
        cfg = dataclasses.replace(cfg, **{sec: dataclasses.replace(getattr(cfg, sec), **kw)})
    return cfg


# ---------------------------------------------------------------------------
# keys
# ---------------------------------------------------------------------------

def test_numerics_keys_validation():
    """The two keys default to off and refuse what they cannot mean.

    Red on a source without the fields: ``NumericsConfig`` has no
    ``resume`` attribute (and the keyword raises ``TypeError``)."""
    from kelp.core.config import NumericsConfig

    n = NumericsConfig()
    assert n.resume == "never"
    assert n.max_wall_minutes is None
    assert NumericsConfig(resume="auto").resume == "auto"
    for kw, key in (({"resume": "yes"}, "numerics.resume"),
                    ({"resume": True}, "numerics.resume"),
                    ({"max_wall_minutes": 0}, "numerics.max_wall_minutes"),
                    ({"max_wall_minutes": -1}, "numerics.max_wall_minutes"),
                    ({"max_wall_minutes": float("nan")}, "numerics.max_wall_minutes"),
                    ({"max_wall_minutes": float("inf")}, "numerics.max_wall_minutes"),
                    ({"max_wall_minutes": True}, "numerics.max_wall_minutes"),
                    ({"max_wall_minutes": "55m"}, "numerics.max_wall_minutes")):
        with pytest.raises(ValueError, match=key.replace(".", r"\.")):
            NumericsConfig(**kw)
    m = NumericsConfig(max_wall_minutes=55)
    assert m.max_wall_minutes == 55.0 and isinstance(m.max_wall_minutes, float)


def test_numerics_keys_from_yaml(tmp_path):
    """``load_config`` passes both keys through to ``NumericsConfig``."""
    import yaml
    from kelp.core.config import load_config

    path = synth.case_2d_yaml(tmp_path)
    data = yaml.safe_load(path.read_text())
    data["numerics"]["resume"] = "auto"
    data["numerics"]["max_wall_minutes"] = 90
    path.write_text(yaml.safe_dump(data))
    cfg = load_config(str(path))
    assert cfg.numerics.resume == "auto"
    assert cfg.numerics.max_wall_minutes == 90.0


def test_parse_wall():
    """Minutes from ``<N>m``, ``<N>h`` or a plain number; anything else is
    refused with the valid forms listed."""
    from kelp.resume import parse_wall

    assert parse_wall("55m") == 55.0
    assert parse_wall("1.5h") == 90.0
    assert parse_wall("40") == 40.0
    assert parse_wall(" 2h ") == 120.0
    assert parse_wall("0.5") == 0.5
    for bad in ("", "0", "0m", "-5m", "5s", "1d", "nan", "inf", "m", "1e3", "5 m"):
        with pytest.raises(ValueError, match=r"55m.*1\.5h"):
            parse_wall(bad)


def test_resume_mode():
    from kelp.core.config import NumericsConfig
    from kelp.resume import resume_mode

    assert not resume_mode(NumericsConfig())
    assert resume_mode(NumericsConfig(resume="auto"))
    assert resume_mode(NumericsConfig(max_wall_minutes=10))


# ---------------------------------------------------------------------------
# the compatibility record and the run record
# ---------------------------------------------------------------------------

def _compat(cfg):
    from kelp.statistics.collection import compat_record, resolve_inputs
    return compat_record(cfg, MESH, temporal_interp=True, composition=None,
                         time_averaging="instant", inputs=resolve_inputs(cfg.statistics))


def test_compat_record_unchanged(tmp_path):
    """The compatibility record of a store is what it was before the resume
    keys: the keys are skipped, so setting them changes no section.

    Mutant: the keys missing from ``_COMPAT_SKIP["numerics"]`` -> the ``run``
    text carries ``resume`` and ``max_wall_minutes`` and differs from the
    text built with the old skip list."""
    from kelp.readers._declare import record_mesh_section
    from kelp.statistics.collection import _COMPAT_DROP_IF_NONE, _canonical_json

    cfg = synth.case_2d_config(tmp_path, statistics=COUNTS, n_steps=4)
    keyed = _with(cfg, numerics__resume="auto", numerics__max_wall_minutes=55.0)
    rec, rec_keyed = _compat(cfg), _compat(keyed)
    assert rec == rec_keyed

    run = {}
    for name in ("mode", "numerics", "mesh", "data", "time"):
        section = getattr(keyed, name)
        d = record_mesh_section(section) if name == "mesh" else dataclasses.asdict(section)
        for key in OLD_COMPAT_SKIP.get(name, ()):
            d.pop(key, None)
        d.pop("resume", None)
        d.pop("max_wall_minutes", None)
        d.pop("fill_gaps", None)
        d.pop("stop_every", None)
        d.pop("prefetch_background", None)     # a later operational key, skipped too
        d.pop("output_float32", None)          # a later output key, skipped too
        d.pop("ts_convention", None)           # a later key: never in the run section (statistics only)
        if name == "numerics":                 # a later key: only with the vertical kick
            d["diffusion"].pop("az_dt_sub_max", None)
            for later in ("var_kh", "var_kh_factor"):       # later keys: only where they are set
                d["diffusion"].pop(later, None)
        for key in _COMPAT_DROP_IF_NONE.get(name, ()):
            if d.get(key) is None:
                d.pop(key, None)
        run[name] = d
    assert rec_keyed["run"]["text"] == _canonical_json(run)

    from kelp.resume import path_fingerprint
    data_stat = {"mesh.meshpath": path_fingerprint(cfg.mesh.meshpath),
                 "data.ncinput": path_fingerprint(cfg.data.ncinput)}
    assert rec["data_stat"]["text"] == _canonical_json(data_stat)


def test_path_fingerprint_same_as_tracking(tmp_path):
    """``resume.path_fingerprint`` gives what ``tracking._path_fingerprint``
    gives: a file, a directory, a glob, a list, a missing path."""
    from kelp.resume import path_fingerprint
    from kelp.tracking import _path_fingerprint

    (tmp_path / "a.nc").write_bytes(b"12345")
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "x").write_bytes(b"1")
    for p in (str(tmp_path / "a.nc"), str(tmp_path / "d"), str(tmp_path / "*.nc"),
              [str(tmp_path / "a.nc"), str(tmp_path / "d")], str(tmp_path / "none"),
              str(tmp_path / "none_*.nc")):
        assert path_fingerprint(p) == _path_fingerprint(p)


def test_drop_if_none_matches_compat():
    """The run record drops the keys the compatibility record drops at ``None``."""
    from kelp.resume import RUN_RECORD_DROP_IF_NONE
    from kelp.statistics.collection import _COMPAT_DROP_IF_NONE

    assert RUN_RECORD_DROP_IF_NONE == _COMPAT_DROP_IF_NONE


def _record(cfg, **kw):
    from kelp.resume import outputs_section, run_record
    args = dict(temporal_interp=True, composition=None, time_averaging="instant",
                selection={"n_particles": 6},
                outputs=outputs_section(cfg, output_path=cfg.data.output_path,
                                        particle_offset=0, temporal_interp=True))
    args.update(kw)
    return run_record(cfg, MESH, **args)


def test_run_record_sections(tmp_path):
    """The run record: ``run`` keeps ``output_freq`` and the configured
    ``dt`` and leaves out the I/O keys; ``data_stat`` fingerprints the seed
    file; ``first_difference`` names the first differing key path."""
    from kelp.resume import first_difference, run_sections, RUN_RECORD_SKIP

    cfg = synth.case_2d_config(tmp_path, statistics=COUNTS, n_steps=4)
    text = _record(cfg)
    rec = json.loads(text)
    assert sorted(rec) == ["data_stat", "outputs", "resolved", "run", "selection"]
    assert text == json.dumps(rec, sort_keys=True, separators=(",", ":"))
    num = rec["run"]["numerics"]
    assert "output_freq" in num
    for key in ("checkpoint_freq", "resume", "max_wall_minutes", "stop_every",
                "output_flush_every", "prefetch_size", "shared_fields_dir",
                "shared_fields_generation"):
        assert key not in num, key
    for key in ("output_path", "inicloud", "particle_offset"):
        assert key not in rec["run"]["data"], key
    assert "max_age_days" not in rec["run"]["time"]
    assert "release_dates" not in rec["run"]["time"]
    assert "data.inicloud" in rec["data_stat"]
    assert "mesh.meshpath" in rec["data_stat"] and "data.ncinput" in rec["data_stat"]
    assert rec["selection"] == {"n_particles": 6}
    assert rec["resolved"]["dt"] == 3600.0

    assert json.loads(_record(_with(cfg, numerics__dt=1800.0)))["run"] != rec["run"]
    assert _record(_with(cfg, numerics__checkpoint_freq=5)) == text
    assert _record(_with(cfg, numerics__resume="auto", numerics__max_wall_minutes=3.0)) == text
    assert json.loads(_record(_with(cfg, numerics__output_freq=2)))["run"] != rec["run"]
    assert json.loads(_record(_with(cfg, time__max_age_days=2.0)))["run"]["time"][
        "max_age_days"] == 2.0

    other = _record(_with(cfg, numerics__dt=1800.0))
    assert first_difference(text, other) == ("run.numerics.dt", 3600.0, 1800.0)
    assert first_difference(text, text) is None
    sel = _record(cfg, selection={"n_particles": 7})
    assert first_difference(text, sel) == ("selection.n_particles", 6, 7)
    assert first_difference(text, sel, sections=("run", "data_stat")) is None

    # the configured dt (None when unset) stays in run; the resolved one in resolved
    unset = _with(cfg, numerics__dt=None)
    rec_u = json.loads(_record(_with(cfg, numerics__dt=3600.0), configured_dt=None))
    assert rec_u["run"]["numerics"]["dt"] is None
    assert rec_u["resolved"]["dt"] == 3600.0
    assert rec_u["run"] == json.loads(_record(unset))["run"]

    secs = run_sections(cfg, skip=RUN_RECORD_SKIP)
    assert sorted(secs) == ["data_stat", "run"]
    assert run_sections(cfg, MESH, temporal_interp=True, skip=RUN_RECORD_SKIP)[
        "resolved"]["temporal_interp"] is True
    # a record without a mesh holds no resolved section
    from kelp.resume import run_record
    assert "resolved" not in json.loads(run_record(cfg, None, selection={}, outputs={}))


def test_outputs_section(tmp_path):
    """The outputs section: the statistics compatibility dict with the job
    number, the trajectory selection as the thinned file's attribute, the
    trajectory format, the particle offset and the effective temporal
    interpolation; every one of them changes the record."""
    from kelp.resume import first_difference, outputs_section
    from kelp.statistics.config import parse_statistics

    cfg = synth.case_2d_config(tmp_path, statistics=COUNTS, n_steps=4)
    out = outputs_section(cfg, output_path=cfg.data.output_path, particle_offset=0,
                          temporal_interp=True)
    stats = cfg.statistics.compat_dict()
    stats["job"] = 0
    assert out == {"statistics": stats, "trajectories": "all", "trajectory_format": "netcdf",
                   "data.particle_offset": 0, "temporal_interp": True}

    def traj(section):
        c = dataclasses.replace(cfg, statistics=parse_statistics(
            {**COUNTS, "trajectories": section}, tmp_path))
        return outputs_section(c, output_path=c.data.output_path, particle_offset=0,
                               temporal_interp=True)

    assert traj({"every_nth": 3})["trajectories"] == "every_nth:3"
    assert traj({"sample": 0.5, "seed": 4})["trajectories"] == "sample:0.5:4"
    n = traj("none")
    assert n["trajectories"] == "none" and n["trajectory_format"] is None
    bare = dataclasses.replace(cfg, statistics=None)
    b = outputs_section(bare, output_path=str(tmp_path / "o.zarr"), particle_offset=3,
                        temporal_interp=False)
    assert b == {"statistics": None, "trajectories": "all", "trajectory_format": "zarr",
                 "data.particle_offset": 3, "temporal_interp": False}

    base = _record(cfg)
    for kw, key in (({"particle_offset": 2}, "outputs.data.particle_offset"),
                    ({"temporal_interp": False}, "outputs.temporal_interp")):
        args = dict(output_path=cfg.data.output_path, particle_offset=0, temporal_interp=True)
        args.update(kw)
        other = _record(cfg, outputs=outputs_section(cfg, **args))
        assert first_difference(base, other, sections=("run", "data_stat", "outputs"))[0] == key


# ---------------------------------------------------------------------------
# destinations
# ---------------------------------------------------------------------------

def test_run_destinations(tmp_path):
    from kelp.resume import RunDestinations, run_destinations
    from kelp.statistics.config import check_destinations, parse_statistics

    stats = parse_statistics({**COUNTS, "output_path": str(tmp_path / "out_stats.zarr")},
                             tmp_path)
    cfg = SimpleNamespace(statistics=stats)
    traj = str(tmp_path / "out.zarr")
    d = run_destinations(cfg, traj, trajectories=True)
    assert d == RunDestinations(restart=str(tmp_path / "out_stats_restart.nc"),
                                trajectory=traj, statistics=str(tmp_path / "out_stats.zarr"))
    assert d.restart == check_destinations(stats, [traj], checkpointing=True)[0].restart
    assert run_destinations(cfg, traj, trajectories=False).trajectory is None
    # the default store beside the trajectory file
    dflt = SimpleNamespace(statistics=parse_statistics(COUNTS, tmp_path))
    assert run_destinations(dflt, str(tmp_path / "o.nc"), trajectories=True).restart == \
        str(tmp_path / "o_stats_restart.nc")

    bare = SimpleNamespace(statistics=None)
    for name in ("out.zarr", "out.nc"):
        d = run_destinations(bare, str(tmp_path / name), trajectories=True)
        assert d.restart == str(tmp_path / "out_restart.nc")
        assert d.trajectory == str(tmp_path / name) and d.statistics is None
    with pytest.raises(ValueError, match="destination"):
        run_destinations(bare, None, trajectories=True)
    with pytest.raises(ValueError, match="destination"):
        run_destinations(bare, str(tmp_path / "out.nc"), trajectories=False)


# ---------------------------------------------------------------------------
# checkpoint discovery
# ---------------------------------------------------------------------------

def _write_restart(path, *, step_i=7, file_idx=2, valid=1, record="{\"run\":1}",
                   n_records=8, sim_time=25200.0, t_g0=0.0, complete=False,
                   statistics=None, extra=None):
    """A restart file with the resume attributes, written by hand."""
    import netCDF4
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("trajectory", 2)
        ds.createVariable("restart_lon", "f8", ("trajectory",))[:] = [1.0, 2.0]
        for name, val in (("restart_step_i", step_i), ("restart_file_idx", file_idx),
                          ("restart_valid", valid)):
            ds.createVariable(name, "i4")[...] = val
        if record is not None:
            ds.setncattr("restart_run_record", record)
        if n_records is not None:
            ds.setncattr("restart_n_records", np.int64(n_records))
        if sim_time is not None:
            ds.setncattr("restart_sim_time", np.float64(sim_time))
        if t_g0 is not None:
            ds.setncattr("restart_t_g0", np.float64(t_g0))
        if complete:
            ds.setncattr("restart_run_complete", np.int32(1))
        if statistics is not None:
            ds.setncattr("restart_statistics", json.dumps(statistics))
        for k, v in (extra or {}).items():
            ds.setncattr(k, v)
    return str(path)


def test_find_checkpoint(tmp_path):
    from kelp.resume import CheckpointRef, find_checkpoint, read_checkpoint_header, \
        remove_partial_files

    path = str(tmp_path / "out_restart.nc")
    assert find_checkpoint([path]) is None
    tmp_sibling = tmp_path / "out_restart.nc.tmp123"
    tmp_sibling.write_bytes(b"partial")
    assert find_checkpoint([path]) is None            # a partial file is ignored

    _write_restart(path, complete=True,
                   statistics={"format": 3, "store_uuid": "u-1", "generation": 4})
    ref = find_checkpoint([path])
    assert ref == CheckpointRef(path=path, step_i=7, file_idx=2, n_records=8, run_complete=True,
                                run_record="{\"run\":1}", sim_time=25200.0, t_g0=0.0,
                                store_uuid="u-1", generation=4)
    assert isinstance(ref.n_records, int) and isinstance(ref.t_g0, float)
    plain = read_checkpoint_header(_write_restart(tmp_path / "b.nc", sim_time=None))
    assert plain.sim_time is None and plain.run_complete is False
    assert plain.store_uuid is None and plain.generation is None

    # two candidates: the larger step
    later = _write_restart(tmp_path / "c.nc", step_i=11)
    assert find_checkpoint([path, later]).path == later
    assert find_checkpoint([later, path, str(tmp_path / "missing.nc")]).path == later

    for kw, reason in (({"valid": 0}, "restart_valid"),
                       ({"record": None}, "restart_run_record"),
                       ({"n_records": None}, "restart_n_records"),
                       ({"t_g0": None}, "restart_t_g0")):
        bad = _write_restart(tmp_path / f"bad_{reason}.nc", **kw)
        with pytest.raises(ValueError, match=rf"{bad}.* is not complete .*{reason}.*remove"):
            find_checkpoint([bad])
        with pytest.raises(ValueError, match="is not complete"):
            find_checkpoint([path, bad])               # refused, never skipped
    junk = tmp_path / "junk.nc"
    junk.write_bytes(b"not a netcdf file")
    with pytest.raises(ValueError, match=r"junk\.nc"):
        find_checkpoint([str(junk)])

    assert remove_partial_files(path) == [str(tmp_sibling)]
    assert not tmp_sibling.exists() and os.path.exists(path)
    assert remove_partial_files(path) == []


def _traj_store(path, n_records, record):
    from kelp.core.particles import make_state
    from kelp.writers import TrajectoryWriter

    meta = None if record is None else {"kelp_run_record": record}
    w = TrajectoryWriter(str(path), 2, metadata=meta)
    w.open()
    st = make_state(np.array([1.0, 2.0]), np.array([1.0, 2.0]))
    for k in range(n_records):
        w.append(st, float(k) * 3600.0)
    w.close()
    return str(path)


def _ref(path, **kw):
    from kelp.resume import CheckpointRef
    base = dict(path=str(path), step_i=2, file_idx=0, n_records=3, run_complete=False,
                run_record="{\"run\":1}", sim_time=None, t_g0=0.0, store_uuid=None,
                generation=None)
    base.update(kw)
    return CheckpointRef(**base)


@pytest.mark.parametrize("ext", [".nc", ".zarr"])
def test_verify_checkpoint_trajectory(tmp_path, ext):
    from kelp.resume import RunDestinations, verify_checkpoint

    rec = "{\"run\":1}"
    traj = _traj_store(tmp_path / f"out{ext}", 3, rec)
    dests = RunDestinations(restart=str(tmp_path / "out_restart.nc"), trajectory=traj,
                            statistics=None)
    verify_checkpoint(_ref(dests.restart), dests)
    verify_checkpoint(_ref(dests.restart, n_records=2), dests)    # more records: truncated later
    with pytest.raises(ValueError, match="holds 3 records"):
        verify_checkpoint(_ref(dests.restart, n_records=4), dests)
    with pytest.raises(ValueError, match="another run"):
        verify_checkpoint(_ref(dests.restart, run_record="{\"run\":2}"), dests)
    bare = _traj_store(tmp_path / f"bare{ext}", 3, None)
    with pytest.raises(ValueError, match="another run"):
        verify_checkpoint(_ref(dests.restart), dataclasses.replace(dests, trajectory=bare))
    with pytest.raises(ValueError, match="missing"):
        verify_checkpoint(_ref(dests.restart), dataclasses.replace(
            dests, trajectory=str(tmp_path / f"gone{ext}")))


def test_verify_checkpoint_statistics(tmp_path):
    """The statistics store must be the restart's (``store_uuid``) and hold the
    named generation complete; statistics on one side only are refused."""
    from kelp.resume import RunDestinations, verify_checkpoint
    from kelp.statistics.store import StatisticsStore, complete_generations

    spath = str(tmp_path / "out_stats.zarr")
    store = StatisticsStore.create(spath, {})
    store.commit_generation(0, covered=(0, 0), dense={}, coords={}, item_attrs={},
                            tables={}, coverage={})
    assert complete_generations(spath) == [0]
    dests = RunDestinations(restart=str(tmp_path / "out_stats_restart.nc"), trajectory=None,
                            statistics=spath)
    ref = _ref(dests.restart, n_records=0, store_uuid=store.uuid, generation=0)
    verify_checkpoint(ref, dests)
    with pytest.raises(ValueError, match="store_uuid"):
        verify_checkpoint(dataclasses.replace(ref, store_uuid="other"), dests)
    with pytest.raises(ValueError, match="generation 5 is not complete"):
        verify_checkpoint(dataclasses.replace(ref, generation=5), dests)
    with pytest.raises(ValueError, match="holds no statistics state"):
        verify_checkpoint(dataclasses.replace(ref, store_uuid=None, generation=None), dests)
    with pytest.raises(ValueError, match="writes no statistics"):
        verify_checkpoint(ref, dataclasses.replace(dests, statistics=None))
    with pytest.raises(ValueError, match="missing"):
        verify_checkpoint(ref, dataclasses.replace(dests, statistics=str(tmp_path / "x.zarr")))
    os.remove(os.path.join(spath, "gen_000000", "record", "zarr.json"))
    with pytest.raises(ValueError, match="generation 0 is not complete"):
        verify_checkpoint(ref, dests)


# ---------------------------------------------------------------------------
# the wall budget
# ---------------------------------------------------------------------------

class _Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def test_wall_budget_margin():
    """``margin = max(last 20 steps) + 1.5 x max(checkpoints, else max(60 s,
    0.05 x budget)) + 10 s``; the stop flips exactly when ``elapsed + margin``
    exceeds the budget, and at once after ``request_stop``."""
    from kelp.resume import WallBudget

    clock = _Clock()
    b = WallBudget(30.0, clock=clock)
    B = 1800.0
    assert b.budget_s == B
    assert b.elapsed() == 0.0
    assert b.margin() == 0 + 1.5 * max(60.0, 0.05 * B) + 10
    big = WallBudget(2000.0, clock=clock)
    assert big.margin() == 1.5 * (0.05 * 120000.0) + 10
    for s in (1.0, 5.0, 2.0):
        b.note_step(s)
    b.note_checkpoint(4.0)
    assert b.margin() == 5 + 6 + 10
    clock.t = 100.0 + B - 21.0
    assert not b.should_stop(3)                         # elapsed + margin == B
    clock.t += 1e-6
    assert b.should_stop(3)
    clock.t = 100.0
    assert not b.should_stop(3)
    b.request_stop()
    assert b.should_stop(3)
    # only the last 20 steps count
    w = WallBudget(30.0, clock=clock)
    w.note_step(50.0)
    for _ in range(20):
        w.note_step(1.0)
    assert w.margin() == 1.0 + 1.5 * 90.0 + 10
    s = WallBudget(1.0, start=90.0, clock=clock)
    assert s.elapsed() == 10.0
    for bad in (0, -1, float("nan")):
        with pytest.raises(ValueError):
            WallBudget(bad)


def test_install_sigterm():
    """SIGTERM asks the budget to stop at the next step boundary; the restore
    function puts the previous handler back."""
    from kelp.resume import WallBudget, install_sigterm

    before = signal.getsignal(signal.SIGTERM)
    b = WallBudget(60.0)
    restore = install_sigterm(b)
    try:
        assert not b.should_stop(0)
        os.kill(os.getpid(), signal.SIGTERM)
        assert b.should_stop(0)
    finally:
        restore()
    assert signal.getsignal(signal.SIGTERM) is before


def test_resume_module_is_light():
    """``kelp.resume`` imports no tracking loop, no numerics, no numba and
    no statistics collection (``kelp info`` imports it)."""
    code = ("import sys\nimport kelp.resume\n"
            "heavy = [m for m in ('kelp.tracking', 'kelp.numerics', 'numba', "
            "'kelp.statistics.collection') if m in sys.modules]\n"
            "print('IMPORTED', heavy)\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    assert out.returncode == 0, out.stderr
    assert "IMPORTED []" in out.stdout, (out.stdout, out.stderr)


def test_exit_budget():
    from kelp.resume import EXIT_BUDGET
    assert EXIT_BUDGET == 75
