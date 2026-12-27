"""In-run statistics in a configured run: ``run_tracking`` and ``kelp info``.

``run_tracking`` builds one statistics set per realization and preflights
every one of them before the first writer of any realization exists, so a
refusal leaves no output; the start of every realization comes from one
helper (``tracking._realization_starts``) that the preflight and the loop
share.  The memory estimate (inputs from metadata first, then the working set
of each realization) is printed and enforced across realizations; the store
carries the compatibility record and the expected particle range.  ``kelp
info`` prints the section's summary without importing the tracking loop.
"""
from __future__ import annotations

import dataclasses
import gc
import os
import re
import shutil
import subprocess
import sys
import weakref
import zlib
from pathlib import Path

import numpy as np
import pytest

from tests._info_refusal import refusal
from tests import _stats_synth as synth

REPO = Path(__file__).resolve().parents[1]

#: A counts item on the 0.5-degree cells of the synthetic mesh.
GRID = {"g": {"lonlat": {"lon": [3, 7, 0.5], "lat": [3, 7, 0.5]}}}
COUNTS = {"grids": GRID, "items": [{"name": "n", "type": "counts", "by": ["cell"], "grid": "g"}]}
#: Cell centres of :data:`GRID` along each axis.
CENTRES = 3.25 + 0.5 * np.arange(8)


def _section(**top):
    out = {"grids": GRID, "items": [{"name": "n", "type": "counts", "by": ["cell"],
                                     "grid": "g"}]}
    out.update(top)
    return out


def _attrs(store):
    import zarr
    return dict(zarr.open_group(str(store), mode="r").attrs)


def _generations(store):
    from kelp.statistics.store import complete_generations
    return complete_generations(str(store))


def _nc(path):
    """Variables (raw values) and attributes of a NetCDF trajectory file."""
    import netCDF4
    with netCDF4.Dataset(str(path)) as ds:
        ds.set_auto_mask(False)
        vars_ = {k: np.array(v[...]) for k, v in ds.variables.items()}
        vattrs = {k: {a: v.getncattr(a) for a in v.ncattrs()} for k, v in ds.variables.items()}
        attrs = {a: ds.getncattr(a) for a in ds.ncattrs()}
    return vars_, vattrs, attrs


def _same(a, b) -> bool:
    if isinstance(a, (np.ndarray, np.generic)) or isinstance(b, (np.ndarray, np.generic)):
        a, b = np.asarray(a), np.asarray(b)
        return (a.dtype == b.dtype and a.shape == b.shape
                and np.array_equal(a, b, equal_nan=a.dtype.kind == "f"))
    return a == b


def _write_labels(path, *, lon=CENTRES, lat=CENTRES, corrupt=False):
    """A label file on the cell centres (``lab``: (lat, lon) int32, zlib chunk).

    ``corrupt``: the compressed chunk of ``lab`` is overwritten, so reading the
    label values fails while the coordinates and the metadata still read.
    """
    import xarray as xr
    lab = (np.arange(lon.size * lat.size, dtype=np.int32).reshape(lat.size, lon.size) % 5)
    ds = xr.Dataset({"lab": (("lat", "lon"), lab)},
                    coords={"lon": np.asarray(lon, dtype=np.float64),
                            "lat": np.asarray(lat, dtype=np.float64)})
    ds.to_netcdf(path, encoding={"lab": {"zlib": True, "complevel": 4, "shuffle": False,
                                         "chunksizes": lab.shape}})
    if corrupt:
        raw = bytearray(Path(path).read_bytes())
        comp = zlib.compress(lab.astype("<i4").tobytes(), 4)
        i = bytes(raw).find(comp)
        assert i >= 0, "the compressed chunk was not found in the file"
        for k in range(i + 2, i + len(comp) - 4):
            raw[k] = 0xAB
        Path(path).write_bytes(bytes(raw))
    return path


def _write_lines(path):
    import json
    gj = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"name": "s1"},
         "geometry": {"type": "LineString", "coordinates": [[4.6, 3.2], [4.6, 6.8]]}},
        {"type": "Feature", "properties": {"name": "s2"},
         "geometry": {"type": "LineString", "coordinates": [[5.6, 3.2], [5.6, 6.8]]}}]}
    Path(path).write_text(json.dumps(gj))
    return path


def _rewrite_data(cfg, fn):
    """Rewrite the run's data file through ``fn(dataset) -> dataset``."""
    import xarray as xr
    path = cfg.data.ncinput
    with xr.open_dataset(path, decode_times=False) as ds:
        new = fn(ds.load())
    os.remove(path)
    new.to_netcdf(path)


# ---------------------------------------------------------------------------
# The run writes the store and the summary; the trajectories are untouched
# ---------------------------------------------------------------------------

def test_run_tracking_writes_the_store_and_the_line(tmp_path, capsys):
    from kelp.tracking import run_tracking

    cfg = synth.case_2d_config(tmp_path / "a", statistics=COUNTS, n_steps=4)
    run_tracking(cfg)
    out = capsys.readouterr().out
    lines = [ln for ln in out.splitlines() if ln.startswith("  Statistics:")]
    assert len(lines) == 1, out
    assert lines[0].startswith("  Statistics:        ")       # padded like "  Beaching:"
    store = tmp_path / "a" / "out_stats.zarr"
    assert _generations(store) == [1]

    base = synth.case_2d_config(tmp_path / "b", n_steps=4)
    run_tracking(base)
    v1, va1, a1 = _nc(tmp_path / "a" / "out.nc")
    v0, va0, a0 = _nc(tmp_path / "b" / "out.nc")
    assert sorted(v1) == sorted(v0)
    for k in v0:
        assert _same(v1[k], v0[k]), k
        assert sorted(va1[k]) == sorted(va0[k]), k
        for a in va0[k]:
            assert _same(va1[k][a], va0[k][a]), (k, a)
    assert sorted(a1) == sorted(a0)
    for a in a0:
        assert _same(a1[a], a0[a]), a
    # the compatibility record names the run's resolved time averaging
    import json
    compat = _attrs(store)["compat"]
    assert json.loads(compat["resolved"]["text"])["time_averaging"] == a0["time_averaging"]


# ---------------------------------------------------------------------------
# The start of every realization
# ---------------------------------------------------------------------------

def _old_loop_starts(start_idx, sim_time_start, *, num_runs, run_interval, file_times,
                     n_time_total, on_exhausted, dt, cyc):
    """The shift at the end of the realization loop before the helper,
    transcribed: the start of each realization is what the loop body saw."""
    from kelp.tracking import _index_to_sim_time
    out = []
    for _ire in range(num_runs):
        out.append((start_idx, sim_time_start))
        prev_idx = start_idx
        start_idx += run_interval
        if (
            sim_time_start is not None
            and file_times is not None
            and n_time_total > 0
        ):
            sim_time_start += (
                _index_to_sim_time(start_idx, file_times, n_time_total,
                                   on_exhausted, dt=dt, cycle=cyc)
                - _index_to_sim_time(prev_idx, file_times, n_time_total,
                                     on_exhausted, dt=dt, cycle=cyc)
            )
    return out


@pytest.mark.parametrize("on_exhausted, n_time, start", [("stop", 9, 0), ("cycle", 5, 1)])
def test_realization_starts_helper(on_exhausted, n_time, start):
    from kelp.tracking import _index_to_sim_time, _realization_starts

    file_times = 3600.0 * np.arange(n_time) + 3e-06
    sim0 = file_times[start] + 1000.0            # between two records
    kw = dict(num_runs=4, run_interval=2, file_times=file_times, n_time_total=n_time,
              on_exhausted=on_exhausted, dt=3600.0, cyc=None)
    if on_exhausted == "cycle":                 # the last two starts wrap
        assert start + 2 * 2 >= n_time and start + 3 * 2 >= n_time
    for sim in (sim0, None):
        got = _realization_starts(start, sim, **kw)
        want = _old_loop_starts(start, sim, **kw)
        assert [(i, None if t is None else float.hex(t)) for i, t in got] == \
               [(i, None if t is None else float.hex(t)) for i, t in want]
    if on_exhausted == "cycle":
        return
    # the mutant's single expression differs in at least one realization here
    # (realization 2: 0x1.e140000192a72p+13 repeated, ...73p+13 in one expression)
    got = _realization_starts(start, sim0, **kw)
    one = [sim0 + (_index_to_sim_time(start + k * 2, file_times, n_time, on_exhausted,
                                      dt=3600.0, cycle=None)
                   - _index_to_sim_time(start, file_times, n_time, on_exhausted, dt=3600.0,
                                        cycle=None))
           for k in range(4)]
    assert any(float.hex(t) != float.hex(o) for (_i, t), o in zip(got, one))


@pytest.mark.parametrize("with_stats", [False, True])
def test_start_time_idx_attribute_of_every_realization(tmp_path, with_stats):
    from kelp.tracking import run_tracking

    cfg = synth.case_2d_config(tmp_path, statistics=COUNTS if with_stats else None,
                               n_steps=2, num_runs=2, run_interval=2)
    run_tracking(cfg)
    starts = [_nc(tmp_path / f"out_r{k}.nc")[2]["start_time_idx"] for k in range(2)]
    assert starts == [0, 2]
    if with_stats:
        assert [_attrs(tmp_path / f"out_r{k}_stats.zarr")["realization"]
                for k in range(2)] == [0, 1]


# ---------------------------------------------------------------------------
# Refusals come before any output of any realization
# ---------------------------------------------------------------------------

def _refusal_case(tmp_path, name):
    """``(config, message pattern)`` of one refused configuration."""
    kw = {}
    stats = _section()
    if name == "labels_off_grid":
        _write_labels(tmp_path / "lab.nc", lon=CENTRES + 0.1)
        stats = {"grids": GRID,
                 "labels": {"lab": {"grid": "g", "file": str(tmp_path / "lab.nc"),
                                    "var": "lab"}},
                 "items": [{"name": "n", "type": "counts", "by": ["label"], "labels": "lab"}]}
        pat = "cell centres"
    elif name == "max_memory":
        stats = _section(max_memory_gb=0.000001)
        pat = "max_memory_gb"
    elif name == "headroom_bound":
        stats = _section(headroom={"particles": 2 ** 40, "steps": 2 ** 23})
        pat = r"2\*\*63"
    elif name == "headroom_particles":
        stats = _section(headroom={"particles": 3, "steps": 100})
        kw["n_particles"] = 6
        pat = "headroom.particles"
    elif name == "sampling_off_grid":
        stats = {"grids": GRID, "items": [{"name": "n", "type": "counts", "by": ["cell"],
                                           "grid": "g", "every_steps": 2}]}
        kw.update(integrator="euler", start_date="2001-01-31T00:30:00")
        pat = "off the sampling grid"
    elif name == "depth_in_2d":
        stats = {"grids": GRID, "depth_bins": {"d": [0, 10, 100]},
                 "items": [{"name": "n", "type": "counts", "by": ["cell", "depth"],
                            "grid": "g", "depth_bins": "d"}]}
        pat = "needs a 3-D run"
    elif name == "release_depth_in_2d":
        # a 2-D run has no release depth (the seed loader's 0.0 is no depth)
        stats = {"cohorts": {"by": ["release_depth"], "release_depth": {"edges_m": [0, 10]}},
                 "items": [{"name": "n", "type": "counts", "by": ["cohort"]}]}
        pat = r"statistics\.cohorts\.by: release_depth needs a 3-D run"
    elif name == "crossings_depth_in_2d":
        stats = {"depth_bins": {"d": [0, 10, 100]},
                 "items": [{"name": "c", "type": "crossings", "by": ["line", "depth"],
                            "depth_bins": "d",
                            "lines": {"inline": [{"name": "s",
                                                  "coords": [[4.6, 3.5], [4.6, 6.5]]}]}}]}
        pat = r"items\[0\]\.by: depth needs a 3-D run"
    elif name == "line_depth_range_in_2d":
        stats = {"items": [{"name": "c", "type": "crossings", "by": ["line"],
                            "lines": {"inline": [{"name": "s", "depth_range": [0, 50],
                                                  "coords": [[4.6, 3.5], [4.6, 6.5]]}]}}]}
        pat = "has a depth_range, which needs a 3-D run"
    elif name == "crossings_periodic":
        stats = {"items": [{"name": "c", "type": "crossings", "by": ["line"],
                            "lines": {"inline": [{"name": "s",
                                                  "coords": [[4.6, 3.5], [4.6, 6.5]]}]}}]}
        kw["periodic_lon"] = (3.0, 7.0)
        pat = "periodic"
    elif name == "horizon_periodic":
        # in a 2-D run the horizon item is refused for its dimension first
        stats = {"items": [{"name": "h", "type": "horizon_crossings", "by": ["direction"],
                            "depth": 50.0}]}
        kw["periodic_lat"] = (3.0, 7.0)
        pat = "horizon_crossings"
    elif name == "calendar_window_without_epoch":
        stats = {"grids": GRID, "windows": {"d": {"every": "1D"}},
                 "items": [{"name": "n", "type": "counts", "by": ["cell", "window"],
                            "grid": "g", "window": "d"}]}
        kw["file_dt"] = 3600.0
        pat = "calendar axis"
    elif name == "store_is_trajectory":
        stats = _section(output_path=str(tmp_path / "out.zarr"))
        kw["ext"] = ".zarr"
        pat = "same path"
    elif name == "trajectory_is_restart":
        stats = _section(output_path=str(tmp_path / "s.zarr"))
        kw.update(checkpoint_freq=2, output_path=str(tmp_path / "s_restart.nc"))
        pat = "same path"
    elif name == "store_is_trajectory_through_a_link":
        (tmp_path / "actual").mkdir()
        os.symlink(tmp_path / "actual", tmp_path / "alias")
        stats = _section(output_path=str(tmp_path / "actual" / "out.zarr"))
        kw["output_path"] = str(tmp_path / "alias" / "out.zarr")
        pat = "same path"
    elif name == "store_inside_netcdf_trajectory":
        stats = _section(output_path=str(tmp_path / "out.nc" / "stats.zarr"))
        pat = "lies inside"
    else:
        raise AssertionError(name)
    cfg = synth.case_2d_config(tmp_path, statistics=stats, n_steps=4, **kw)
    if name == "calendar_window_without_epoch":
        def no_epoch(ds):
            ds["time"].attrs = {}
            return ds
        _rewrite_data(cfg, no_epoch)
    return cfg, pat


@pytest.mark.parametrize("name", [
    "labels_off_grid", "max_memory", "headroom_bound", "headroom_particles",
    "sampling_off_grid", "depth_in_2d", "crossings_periodic", "horizon_periodic",
    "calendar_window_without_epoch", "store_is_trajectory", "trajectory_is_restart",
    "release_depth_in_2d", "crossings_depth_in_2d", "line_depth_range_in_2d",
    "store_is_trajectory_through_a_link", "store_inside_netcdf_trajectory"])
def test_refusals_leave_no_output(tmp_path, name):
    from kelp.tracking import run_tracking

    cfg, pat = _refusal_case(tmp_path, name)
    before = set(os.listdir(tmp_path))
    with pytest.raises(ValueError, match=pat):
        run_tracking(cfg)
    assert sorted(set(os.listdir(tmp_path)) - before) == []
    if (tmp_path / "actual").is_dir():
        assert os.listdir(tmp_path / "actual") == []


def test_trajectory_override_through_a_link_refused_before_output(tmp_path):
    """The trajectory output override (``run_tracking(output_path=...)``, the
    CLI's ``-o``) named through a symbolic link is compared as the file
    system resolves it: equal to the statistics store, it is refused before
    any output, naming both paths."""
    from kelp.tracking import run_tracking

    (tmp_path / "actual").mkdir()
    os.symlink(tmp_path / "actual", tmp_path / "alias")
    store = str(tmp_path / "actual" / "out.zarr")
    traj = str(tmp_path / "alias" / "out.zarr")
    cfg = synth.case_2d_config(tmp_path, statistics=_section(output_path=store), n_steps=2,
                               ext=".zarr")
    before = set(os.listdir(tmp_path))
    with pytest.raises(ValueError, match="same path") as exc:
        run_tracking(cfg, output_path=traj)
    assert store in str(exc.value) and traj in str(exc.value)
    assert sorted(set(os.listdir(tmp_path)) - before) == []
    assert os.listdir(tmp_path / "actual") == []


def test_fresh_run_removes_the_old_statistics_restart(tmp_path, monkeypatch):
    """A fresh run that replaces an existing store removes the standalone
    restart the earlier run left beside it before the store is replaced, so
    a kill in the new run's first checkpoint leaves no loadable restart that
    names a generation of the deleted store."""
    from kelp.statistics import store as sstore
    from kelp.tracking import run_tracking
    from kelp.writers import load_restart

    cfg = synth.case_2d_config(tmp_path, statistics=COUNTS, n_steps=2, checkpoint_freq=1)
    run_tracking(cfg)
    restart = tmp_path / "out_stats_restart.nc"
    store = tmp_path / "out_stats.zarr"
    assert restart.exists() and _generations(store) == [2]
    old_uuid = _attrs(store)["store_uuid"]

    class Killed(Exception):
        pass

    def fault(point):
        if point == "snapshot":
            raise Killed(point)
    monkeypatch.setattr(sstore, "_fault", fault)
    with pytest.raises(Killed):
        run_tracking(cfg)
    new_uuid = _attrs(store)["store_uuid"]
    assert new_uuid != old_uuid and _generations(store) == []
    if restart.exists():                      # a restart, if any, names the new store
        meta = load_restart(str(restart))["statistics"]["meta"]
        assert meta["store_uuid"] == new_uuid, (meta["store_uuid"], old_uuid)
        assert meta["generation"] in _generations(store)
    assert not restart.exists()


def test_refusal_in_a_later_realization_leaves_no_output(tmp_path):
    from kelp.tracking import run_tracking

    stats = {"grids": GRID, "items": [{"name": "n", "type": "counts", "by": ["cell"],
                                       "grid": "g", "every_steps": 2}]}
    cfg = synth.case_2d_config(tmp_path, statistics=stats, n_steps=2, num_runs=2,
                               run_interval=1, integrator="euler", dt=7200.0)
    with pytest.raises(ValueError, match="realization 1") as exc:
        run_tracking(cfg)
    assert "off the sampling grid" in str(exc.value)
    assert not (tmp_path / "out_r0.nc").exists()
    assert not (tmp_path / "out_r0_stats.zarr").exists()
    assert not (tmp_path / "out_r1.nc").exists()


@pytest.mark.parametrize("variant", ["start_date", "cycle"])
def test_statistics_clock_in_every_realization(tmp_path, variant):
    from kelp.tracking import run_tracking

    if variant == "start_date":
        cfg = synth.case_2d_config(tmp_path, statistics=COUNTS, n_steps=2, num_runs=3,
                                   run_interval=1, integrator="euler",
                                   start_date="2001-01-31T00:30:00")
    else:
        cfg = synth.case_2d_config(tmp_path, statistics=COUNTS, n_steps=2, num_runs=3,
                                   run_interval=3, start_time_idx=5, on_exhausted="cycle")
        _rewrite_data(cfg, lambda ds: ds.isel(time=slice(0, 8)))
    run_tracking(cfg)
    dt = float(cfg.numerics.dt)
    hexes = []
    for k in range(3):
        first = float(_nc(tmp_path / f"out_r{k}.nc")[0]["time"][0])
        a = _attrs(tmp_path / f"out_r{k}_stats.zarr")
        assert a["t_g0_hex"] == float.hex(first - dt), k
        hexes.append(a["t_g0_hex"])
    assert len(set(hexes)) == 3


def test_multi_realization_stores(tmp_path):
    from kelp.tracking import run_tracking

    cfg = synth.case_2d_config(tmp_path, statistics=COUNTS, n_steps=2, num_runs=2,
                               run_interval=1)
    run_tracking(cfg)
    a0 = _attrs(tmp_path / "out_r0_stats.zarr")
    a1 = _attrs(tmp_path / "out_r1_stats.zarr")
    assert (a0["realization"], a1["realization"]) == (0, 1)
    assert a0["t_g0"] != a1["t_g0"]
    assert _generations(tmp_path / "out_r0_stats.zarr") == [1]
    assert _generations(tmp_path / "out_r1_stats.zarr") == [1]


# ---------------------------------------------------------------------------
# Inputs once, memory across realizations, finished sets dropped
# ---------------------------------------------------------------------------

def _spy_sets(monkeypatch, keep="strong"):
    """Record every set ``build_statistics_set`` returns (strong or weak refs)."""
    from kelp.statistics import collection
    built = []
    real = collection.build_statistics_set

    def spy(*a, **kw):
        s = real(*a, **kw)
        built.append(s if keep == "strong" else weakref.ref(s))
        return s
    monkeypatch.setattr(collection, "build_statistics_set", spy)
    return built


def test_inputs_are_built_once(tmp_path, monkeypatch, capsys):
    from kelp.statistics import collection
    from kelp.tracking import run_tracking

    _write_labels(tmp_path / "lab.nc")
    _write_lines(tmp_path / "lines.geojson")
    stats = {"grids": GRID,
             "labels": {"lab": {"grid": "g", "file": str(tmp_path / "lab.nc"), "var": "lab"}},
             "items": [{"name": "n", "type": "counts", "by": ["label"], "labels": "lab"},
                       {"name": "c", "type": "crossings", "by": ["line"],
                        "lines": {"file": str(tmp_path / "lines.geojson")}}]}
    cfg = synth.case_2d_config(tmp_path, statistics=stats, n_steps=2, num_runs=3,
                               run_interval=1)
    calls = []
    real = collection.resolve_inputs

    def counting(*a, **kw):
        calls.append(1)
        return real(*a, **kw)
    monkeypatch.setattr(collection, "resolve_inputs", counting)
    built = _spy_sets(monkeypatch)
    run_tracking(cfg)
    out = capsys.readouterr().out
    assert len(calls) == 1
    assert len(built) == 3
    assert all(s.inputs.labels["lab"] is built[0].inputs.labels["lab"] for s in built)
    m = re.search(r"inputs [^(]*\((\d+) B", out)
    assert m, out
    assert int(m.group(1)) == built[0].inputs.nbytes


def _peak_cfg(tmp_path, max_memory_gb=None):
    stats = {"grids": {"g": {"lonlat": {"lon": [3, 7, 0.01], "lat": [3, 7, 0.01]}}},
             "items": [{"name": "n", "type": "counts", "by": ["cell"], "grid": "g"}]}
    if max_memory_gb is not None:
        stats["max_memory_gb"] = max_memory_gb
    return synth.case_2d_config(tmp_path, statistics=stats, n_steps=2, num_runs=3,
                                run_interval=1)


def test_memory_peak_across_realizations(tmp_path, monkeypatch, capsys):
    from kelp.tracking import run_tracking

    built = _spy_sets(monkeypatch)
    run_tracking(_peak_cfg(tmp_path / "a"))
    out = capsys.readouterr().out
    assert len(built) == 3
    mem = [dict(s.memory) for s in built]
    inputs = mem[0]["inputs"]
    working = [m["total"] - m["inputs"] for m in mem]
    assert [s.plan.nbytes_working for s in built] == working
    assert all(m["inputs"] == inputs for m in mem)
    w = max(working)
    assert working == [w, w, w]
    plans = sum(s.plan.nbytes_plan for s in built)
    assert plans < w
    peak = inputs + w + plans
    m = re.search(r"peak [^(]*\((\d+) B\)", out)
    assert m, out
    assert int(m.group(1)) == peak

    # above the true peak, below the sum of the three working sets: runs
    run_tracking(_peak_cfg(tmp_path / "b", (inputs + 2 * w) / 2 ** 30))
    assert _generations(tmp_path / "b" / "out_r2_stats.zarr") == [1]
    # one byte below the peak: refused before any output
    cfg = _peak_cfg(tmp_path / "c", (peak - 1) / 2 ** 30)
    before = set(os.listdir(tmp_path / "c"))
    with pytest.raises(ValueError, match="max_memory_gb"):
        run_tracking(cfg)
    assert sorted(set(os.listdir(tmp_path / "c")) - before) == []


def test_finished_sets_are_dropped(tmp_path, monkeypatch):
    from kelp.statistics.collection import StatisticsSet
    from kelp.tracking import run_tracking

    refs = _spy_sets(monkeypatch, keep="weak")
    seen = {}
    real_begin = StatisticsSet.begin

    def probe(self, **kw):
        if self.realization_id == 1:
            gc.collect()
            seen["alive"] = refs[0]() is not None
        return real_begin(self, **kw)
    monkeypatch.setattr(StatisticsSet, "begin", probe)
    cfg = synth.case_2d_config(tmp_path, statistics=COUNTS, n_steps=2, num_runs=2,
                               run_interval=1)
    run_tracking(cfg)
    assert seen == {"alive": False}


# ---------------------------------------------------------------------------
# kelp run -o / kelp info
# ---------------------------------------------------------------------------

def _yaml_config(tmp_path, stats, *, n_steps=2):
    import yaml
    cfg = synth.case_2d_config(tmp_path, n_steps=n_steps)
    doc = {"mode": {"Fdrift2D": True, "Fdrift3D": False},
           "numerics": {"dt": 3600.0, "integrator": "rk2", "temporal_interp": True},
           "mesh": {"type": "fesom2", "meshpath": cfg.mesh.meshpath},
           "data": {"ncinput": cfg.data.ncinput, "inicloud": cfg.data.inicloud,
                    "output_path": cfg.data.output_path, "time_averaging": "instant"},
           "time": {"start_time_idx": 0, "n_steps": n_steps},
           "statistics": stats}
    path = Path(tmp_path) / "cfg.yaml"
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    return path


def test_cli_output_override_moves_the_default_store(tmp_path, monkeypatch):
    from kelp.cli.main import main
    from kelp.statistics import config as stats_config

    yml = _yaml_config(tmp_path, COUNTS)
    other = tmp_path / "other.zarr"
    assert main(["run", str(yml), "-o", str(other)]) == 0
    assert (tmp_path / "other_stats.zarr").is_dir()
    assert not (tmp_path / "out_stats.zarr").exists()
    assert _generations(tmp_path / "other_stats.zarr") == [1]

    # with checkpoints the statistics restart file follows the override too
    seen = []
    real = stats_config.check_destinations

    def spy(*a, **kw):
        d = real(*a, **kw)
        seen.append(d)
        return d
    monkeypatch.setattr(stats_config, "check_destinations", spy)
    other2 = tmp_path / "other2.zarr"
    assert main(["run", str(yml), "-o", str(other2), "--checkpoint-freq", "2"]) == 0
    assert seen[-1][0].store == str(tmp_path / "other2_stats.zarr")
    assert seen[-1][0].restart == str(tmp_path / "other2_stats_restart.nc")
    assert seen[-1][0].trajectory == str(other2)

    # an explicit store on the overridden trajectory path: refused, nothing written
    yml = _yaml_config(tmp_path / "x", _section(output_path=str(tmp_path / "x" / "other.zarr")))
    before = set(os.listdir(tmp_path / "x"))
    with refusal(ValueError, match="same path"):
        main(["run", str(yml), "-o", str(tmp_path / "x" / "other.zarr")])
    assert sorted(set(os.listdir(tmp_path / "x")) - before) == []


def _info(cfg_path):
    code = ("import sys\n"
            "from kelp.cli.main import main\n"
            f"rc = main(['info', {str(cfg_path)!r}])\n"
            "heavy = [m for m in ('kelp.tracking', "
            "'kelp.numerics.integrators') if m in sys.modules]\n"
            "print('RC', rc, 'IMPORTED', heavy)\n")
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})


def test_info_prints_the_summary_without_tracking(tmp_path):
    out = _info(_yaml_config(tmp_path / "a", COUNTS))
    assert out.returncode == 0, out.stderr
    assert "RC 0 IMPORTED []" in out.stdout, (out.stdout, out.stderr)
    stat = [ln for ln in out.stdout.splitlines() if ln.startswith("  Statistics:")]
    assert len(stat) == 1, out.stdout
    assert "64 bins" in out.stdout, out.stdout             # 8 x 8 cells, known from the config

    # a label file: the label values are not read (the chunk is unreadable)
    (tmp_path / "b").mkdir()
    lab = _write_labels(tmp_path / "b" / "lab.nc", corrupt=True)
    stats = {"grids": GRID,
             "labels": {"lab": {"grid": "g", "file": str(lab), "var": "lab"}},
             "items": [{"name": "n", "type": "counts", "by": ["label"], "labels": "lab"}]}
    out = _info(_yaml_config(tmp_path / "b", stats))
    assert out.returncode == 0, out.stderr
    assert "RC 0 IMPORTED []" in out.stdout, (out.stdout, out.stderr)
    assert "bins: known at run start" in out.stdout, out.stdout
    import xarray as xr
    with xr.open_dataset(lab) as ds:                      # the variable really is unreadable
        with pytest.raises(Exception):
            ds["lab"].values

    # without a step count the peak is left to the run
    from kelp.statistics.config import info_lines
    cfg = synth.case_2d_config(tmp_path / "c", statistics=COUNTS, n_steps=2)
    cfg = dataclasses.replace(cfg, time=dataclasses.replace(cfg.time, n_steps=None))
    lines = info_lines(cfg, None)
    assert lines[-1] == "    peak memory: printed by the run (needs time.n_steps)"


def test_info_prints_the_weights(tmp_path):
    """With statistics.weights kelp info reads the seed file's fifth column and
    prints the weights line of the run's summary; without the seed file it says
    the column is known at run start; a seed file without the column is
    refused as the run refuses it.  Nothing of the tracking loop is imported."""
    from kelp.core.config import load_config
    from kelp.statistics.config import info_lines

    stats = {"grids": GRID, "weights": {"quantum": 0.5, "units": "Sv"},
             "items": [{"name": "n", "type": "counts", "by": ["cell"], "grid": "g",
                        "weighted": True}]}
    yml = _yaml_config(tmp_path, stats)
    seeds = Path(load_config(str(yml)).data.inicloud)
    pos = [ln.split()[:2] for ln in seeds.read_text().splitlines() if ln.strip()]
    seeds.write_text("".join(f"{lon} {lat} 0.0 0 {0.5 * (i + 1)!r}\n"
                             for i, (lon, lat) in enumerate(pos)))
    out = _info(yml)
    assert out.returncode == 0, out.stderr
    assert "RC 0 IMPORTED []" in out.stdout, (out.stdout, out.stderr)
    lines = out.stdout.splitlines()
    want = "    weights: quantum 0.5 Sv, max |q_p| = 6, largest relative rounding error 0"
    assert want in lines, out.stdout
    assert lines[lines.index(want) - 1].lstrip().startswith("item n "), out.stdout
    # no seed file yet: the column is known at run start
    cfg = load_config(str(yml))
    cfg = dataclasses.replace(cfg, data=dataclasses.replace(
        cfg.data, inicloud=str(tmp_path / "missing.dat")))
    assert "    weights: quantum 0.5 Sv; the weight column is known at run start" in \
        info_lines(cfg, None)
    # a seed file without the fifth column: refused, as kelp run refuses it
    seeds.write_text("".join(f"{lon} {lat} 0.0 0\n" for lon, lat in pos))
    out = _info(yml)
    assert "RC 1 IMPORTED []" in out.stdout, (out.stdout, out.stderr)
    assert "error: statistics:" in out.stderr and "no fifth column" in out.stderr, out.stderr


@pytest.mark.parametrize("stats, pat", [
    (dict(COUNTS, cohorts={"by": ["release_depth"]},
          items=[{"name": "n", "type": "counts", "by": ["cohort"]}]),
     "release_depth needs a 3-D run"),
    (dict(COUNTS, depth_bins={"z": [0.0, 50.0]},
          items=[{"name": "n", "type": "counts", "by": ["cell", "depth"], "grid": "g",
                  "depth_bins": "z"}]),
     "depth needs a 3-D run"),
], ids=["release_depth_in_2d", "depth_in_2d"])
def test_info_refuses_what_the_config_decides(tmp_path, stats, pat):
    """kelp info refuses what the configuration alone decides, as kelp run does
    (docs/configuration/statistics_checks.md §7.5): exit 1 and the reason on stderr, not a summary."""
    out = _info(_yaml_config(tmp_path, stats))
    assert "RC 1 IMPORTED []" in out.stdout, (out.stdout, out.stderr)
    assert "error: statistics:" in out.stderr and pat in out.stderr, out.stderr
    assert "  Statistics:" not in out.stdout, out.stdout


def test_info_window_bins_wait_for_dt(tmp_path):
    """Without a step length the window bins are left to the run, not reported as 1."""
    from kelp.statistics.config import info_lines
    stats = dict(COUNTS, windows={"w": {"every_days": 1.0}},
                 items=[{"name": "n", "type": "counts", "by": ["window"], "window": "w"}])
    cfg = synth.case_2d_config(tmp_path, statistics=stats, n_steps=100)
    cfg = dataclasses.replace(cfg, numerics=dataclasses.replace(cfg.numerics, dt=None))
    item = [ln for ln in info_lines(cfg, None) if ln.lstrip().startswith("item n ")]
    assert item and "bins: known at run start" in item[0], item


def test_info_checks_snapshot_ages(tmp_path):
    """kelp info checks the ages of a snapshots item against numerics.dt when the
    config sets it, never against a dt detected from the time axis."""
    from kelp.statistics.config import info_lines
    suffix = "; ages: whole-step check known at run start"

    def cfg_for(ages, *, dt, cohorts=None, by=("cell",), sub="a"):
        item = {"name": "s", "type": "snapshots", "by": list(by), "ages_days": ages}
        if "cell" in by:
            item["grid"] = "g"
        stats = dict(COUNTS, items=[item])
        if cohorts is not None:
            stats["labels"] = {"src": {"grid": "g", "boxes": {"all": [3, 7, 3, 7]}}}
            stats["cohorts"] = cohorts
        cfg = synth.case_2d_config(tmp_path / sub, statistics=stats, n_steps=10)
        return dataclasses.replace(cfg, numerics=dataclasses.replace(cfg.numerics, dt=dt))

    def item_line(lines):
        found = [ln for ln in lines if ln.lstrip().startswith("item s ")]
        assert len(found) == 1, lines
        return found[0]

    with pytest.raises(ValueError, match=r"statistics\.items\[0\]\.ages_days\[0\].*7\.2 steps"):
        info_lines(cfg_for([0.3], dt=3600.0), None)
    line = item_line(info_lines(cfg_for([0.3], dt=None, sub="b"), None))
    assert "64 bins" in line and line.endswith(suffix), line          # 64 cells x 1 age
    line = item_line(info_lines(cfg_for([0.125, 0.25], dt=3600.0, sub="c"), None))
    assert "128 bins" in line and "ages:" not in line, line           # 64 cells x 2 ages
    # a time axis with hourly stamps, numerics.dt unset: the detected dt is not used for a refusal
    line = item_line(info_lines(cfg_for([0.3], dt=None, sub="d"), synth.case_2d().ds))
    assert line.endswith(suffix), line
    # bins known at run start (cohorts by release label): the ages are still checked
    rl = {"by": ["release_label"], "release_label": {"labels": "src"}}
    line = item_line(info_lines(cfg_for([0.3], dt=None, cohorts=rl, by=("cell", "cohort"),
                                        sub="e"), None))
    assert "bins: known at run start" in line and line.endswith(suffix), line
    with pytest.raises(ValueError, match="7.2 steps"):
        info_lines(cfg_for([0.3], dt=3600.0, cohorts=rl, by=("cell", "cohort"), sub="f"), None)


def test_info_runs_on_the_example_config(tmp_path):
    """The statistics lines of kelp info for examples/config_statistics.yaml,
    with a seed file (so the release cohorts and every item's bins are known)
    and a time axis with a calendar (its monthly windows)."""
    import xarray as xr
    import yaml

    from kelp.core.config import load_config
    from kelp.statistics.config import info_lines
    # kelp info reads the shape of every static field and reference: give the
    # example's three input files synthetic stand-ins on its grids
    raw = yaml.safe_load((REPO / "examples" / "config_statistics.yaml").read_text())
    st = raw["statistics"]
    (lon0, lon1, dlon), (lat0, lat1, dlat) = (st["grids"]["ll25"]["lonlat"]["lon"],
                                              st["grids"]["ll25"]["lonlat"]["lat"])
    lon_c = lon0 + (np.arange(round((lon1 - lon0) / dlon)) + 0.5) * dlon
    lat_c = lat0 + (np.arange(round((lat1 - lat0) / dlat)) + 0.5) * dlat
    for name, f in st["fields"].items():
        da = xr.DataArray(np.zeros((lat_c.size, lon_c.size), np.float32), dims=("lat", "lon"),
                          coords={"lat": lat_c, "lon": lon_c})
        f["file"] = str(tmp_path / f"{name}.nc")
        xr.Dataset({f["var"]: da}).to_netcdf(f["file"])
    for name, r in st["references"].items():
        n_layers = len(st["depth_bins"][r["depth_bins"]]) - 1
        n_cells = 12 * int(st["grids"][r["grid"]]["healpix"]) ** 2
        zero = np.zeros((n_layers, n_cells), np.float32)
        r["file"] = str(tmp_path / f"{name}.nc")
        xr.Dataset({r["u"]: (("layer", "cell"), zero),
                    r["v"]: (("layer", "cell"), zero)}).to_netcdf(r["file"])
    example = tmp_path / "config_statistics.yaml"
    example.write_text(yaml.safe_dump(raw, sort_keys=False))
    cfg = load_config(str(example))
    seeds = tmp_path / "seeds_3d.dat"
    # six columns: the example's statistics.pairs reads the cluster id; one pair
    seeds.write_text("-20.0 55.0 10.0 0 0 1\n-5.0 60.0 300.0 0 0 1\n")
    cfg = dataclasses.replace(cfg, data=dataclasses.replace(cfg.data, inicloud=str(seeds)))
    ds = synth.case_2d(calendar="proleptic_gregorian").ds
    # the derived sigma2 reads the units of its theta variable from the dataset
    ds = ds.assign(avg_thetao=xr.DataArray(np.zeros(ds.sizes["time"]), dims=("time",),
                                           attrs={"units": "K"}))
    lines = info_lines(cfg, ds)
    assert any(ln.lstrip().startswith("derived: sigma2 = TEOS-10 sigma2") and "avg_thetao [K]" in ln
               for ln in lines), lines
    names = [it.name for it in cfg.statistics.items]
    for name in names:
        found = [ln for ln in lines if ln.lstrip().startswith(f"item {name} ")]
        assert len(found) == 1, (name, lines)
        assert "known at run start" not in found[0], found[0]
    (snap,) = [ln for ln in lines if ln.lstrip().startswith("item where_after ")]
    assert "(snapshots, by [cell, cohort])" in snap and "ages:" not in snap, snap
    assert "147456 bins" in snap, snap                    # 49152 pixels x 1 cohort x 3 ages
    assert any(ln.lstrip().startswith("pairs: 1 pairs in 1 clusters") for ln in lines), lines


# ---------------------------------------------------------------------------
# The estimate, the compatibility record, the expected particle range
# ---------------------------------------------------------------------------

def test_memory_estimate(tmp_path):
    from kelp.statistics.config import memory_estimate, parse_statistics

    stats = parse_statistics({
        "grids": GRID,
        "labels": {"strips": {"grid": "g", "boxes": {"a": [3, 5, 3, 7], "b": [5, 7, 3, 7]}}},
        "age_bins": {"daily": {"every_days": 1, "max_days": 365}},
        "cohorts": {"by": ["release_time", "release_depth"]},
        "items": [{"name": "strip", "type": "counts", "by": ["label", "cohort", "age"],
                   "labels": "strips", "age_bins": "daily"}]}, tmp_path)
    shapes = {"strip": {"count": (("layer", "label", "cohort", "age"), (34, 100, 30, 365)),
                        "outside": (("layer",), (34,))}}
    parts = memory_estimate(stats, n_particles=1000, shapes=shapes, n_generations=3,
                            inputs_bytes=4096)
    d = dict(parts)
    assert d["strip.count"] == 297_840_000
    assert d["strip.outside"] == 34 * 8
    assert d["inputs"] == 4096
    labels = [k for k, _ in parts]
    i = labels.index("total")
    assert d["total"] == sum(v for _, v in parts[:i])
    assert d["write volume"] == 3 * (297_840_000 + 34 * 8)


def test_memory_estimate_with_weights(tmp_path):
    from kelp.statistics.config import memory_estimate, parse_statistics

    section = {
        "grids": GRID,
        "labels": {"strips": {"grid": "g", "boxes": {"a": [3, 5, 3, 7], "b": [5, 7, 3, 7]}}},
        "age_bins": {"daily": {"every_days": 1, "max_days": 365}},
        "cohorts": {"by": ["release_time", "release_depth"]},
        "items": [{"name": "strip", "type": "counts", "by": ["label", "cohort", "age"],
                   "labels": "strips", "age_bins": "daily"}]}
    count = (("layer", "label", "cohort", "age"), (34, 100, 30, 365))
    outside = (("layer",), (34,))
    plain = dict(memory_estimate(parse_statistics(section, tmp_path), n_particles=1000,
                                 shapes={"strip": {"count": count, "outside": outside}},
                                 n_generations=3, inputs_bytes=4096))
    section["weights"] = {"quantum": 0.5, "units": "Sv"}
    section["items"][0]["weighted"] = True
    stats = parse_statistics(section, tmp_path)
    shapes = {"strip": {"count": count, "outside": outside, "weight": count,
                        "outside_weight": outside}}
    parts = memory_estimate(stats, n_particles=1000, shapes=shapes, n_generations=3,
                            inputs_bytes=4096)
    d = dict(parts)
    snapshot = 2 * (297_840_000 + 34 * 8)
    assert d["strip.weight"] == 297_840_000 and d["strip.outside_weight"] == 34 * 8
    assert d["particle state"] == 8 * 1000 + 4 * 1000 + 8 * 1000       # release steps, cohorts, q_p
    assert d["checkpoint copies"] == 8 * 1000 + 4 * 1000 + snapshot     # q_p is never checkpointed
    assert d["scratch"] == plain["scratch"] + 8 * 1000                  # the gathered q_p
    assert d["write volume"] == 3 * snapshot
    labels = [k for k, _ in parts]
    assert d["total"] == sum(v for _, v in parts[:labels.index("total")])


def test_memory_estimate_counts_the_snapshot_scratch(tmp_path):
    """A ``snapshots`` item's per-step pass over every particle: the age in
    steps and the index of its age (int64 each), the step of that index (int64)
    and the match (bool), 25 bytes per particle, on top of the binning."""
    from kelp.statistics.config import memory_estimate, parse_statistics

    section = {"grids": GRID, "items": [
        {"name": "s", "type": "snapshots", "by": ["cell"], "grid": "g",
         "ages_days": [0.125, 0.25]},
        {"name": "n", "type": "counts", "by": ["cell"], "grid": "g"}]}
    shapes = {"s": {"count": (("cell", "snapshot_age"), (64, 2)),
                    "outside": (("snapshot_age",), (2,)),
                    "ended": (("snapshot_age", "end_state"), (2, 2))},
              "n": {"count": (("cell",), (64,)), "outside": ((), ())}}
    d = dict(memory_estimate(parse_statistics(section, tmp_path), n_particles=1000,
                             shapes=shapes, n_generations=1, inputs_bytes=0))
    assert d["scratch"] == 2 * 1000 * (8 + 4 * 1) + 25 * 1000


def _compat(cfg, inputs, **kw):
    from types import SimpleNamespace
    from kelp.statistics.collection import compat_record
    mesh = SimpleNamespace(rotation_angles=None, _gh_cell_size=0.5)
    base = dict(temporal_interp=True, composition=None, time_averaging="instant")
    base.update(kw)
    return compat_record(cfg, mesh, inputs=inputs, **base)


def test_compat_record(tmp_path):
    import json
    from kelp.statistics.collection import resolve_inputs

    cfg = synth.case_2d_config(tmp_path, statistics=COUNTS, n_steps=4)
    inputs = resolve_inputs(cfg.statistics)
    rec = _compat(cfg, inputs)
    assert sorted(rec) == ["data_stat", "provenance", "resolved", "run", "statistics"]
    for sec in rec.values():
        import hashlib
        assert sec["sha256"] == hashlib.sha256(sec["text"].encode("utf-8")).hexdigest()
    json.loads(rec["run"]["text"])

    def run_hash(**changes):
        sections = {}
        for key, value in changes.items():
            sec, _, field = key.partition("__")
            sections.setdefault(sec, {})[field] = value
        c = cfg
        for sec, kw in sections.items():
            c = dataclasses.replace(c, **{sec: dataclasses.replace(getattr(c, sec), **kw)})
        return _compat(c, inputs)["run"]["sha256"]

    h0 = rec["run"]["sha256"]
    for same in ({"data__output_path": "elsewhere/x.nc"}, {"data__inicloud": "elsewhere/s"},
                 {"numerics__checkpoint_freq": 5}, {"numerics__output_freq": 3}):
        assert run_hash(**same) == h0, same
    seeded = dataclasses.replace(cfg.numerics.diffusion, seed=cfg.numerics.diffusion.seed + 7)
    for diff in ({"numerics__dt": 1800.0}, {"numerics__integrator": "rk4"},
                 {"numerics__diffusion": seeded},
                 {"numerics__sample_interp": "barycentric"}, {"time__n_steps": 5}):
        assert run_hash(**diff) != h0, diff

    def stats_hash(boxes):
        from kelp.statistics.config import parse_statistics
        s = parse_statistics({"grids": GRID, "labels": {"b": {"grid": "g", "boxes": boxes}},
                              "items": [{"name": "n", "type": "counts", "by": ["label"],
                                         "labels": "b"}]}, tmp_path)
        c = dataclasses.replace(cfg, statistics=s)
        return _compat(c, resolve_inputs(s))["statistics"]["sha256"]

    assert stats_hash({"a": [3, 6, 3, 7], "b": [4, 7, 3, 7]}) != \
        stats_hash({"b": [4, 7, 3, 7], "a": [3, 6, 3, 7]})


def test_expected_particles(tmp_path):
    from kelp.tracking import run_tracking
    sys.path.insert(0, str(REPO / "utils"))
    try:
        from split_seeds import split_seeds
    finally:
        sys.path.remove(str(REPO / "utils"))

    # unsharded: [0, P]
    cfg = synth.case_2d_config(tmp_path / "u", statistics=COUNTS, n_steps=2, n_particles=6)
    run_tracking(cfg)
    a = _attrs(tmp_path / "u" / "out_stats.zarr")
    assert a["expected_particles"] == [0, 6]
    assert a["headroom_scope"] == [6, 2]

    # a shard of split_seeds, its manifest beside it: the full range
    files = split_seeds(cfg.data.inicloud, 2, outdir=tmp_path / "sh")
    assert Path(files[1]).name == "seeds_shard001.dat"
    shard = dataclasses.replace(cfg, data=dataclasses.replace(
        cfg.data, inicloud=str(files[1]), output_path=str(tmp_path / "sh" / "o1.nc")))
    run_tracking(shard)
    a = _attrs(tmp_path / "sh" / "o1_stats.zarr")
    assert a["particle_range"] == [3, 6]
    assert a["expected_particles"] == [0, 6]
    assert a["headroom_scope"] == [6, 2]

    # a shard with a header and no manifest: absent
    (tmp_path / "hand").mkdir()
    shutil.copy(files[1], tmp_path / "hand" / "seeds.dat")
    hand = dataclasses.replace(cfg, data=dataclasses.replace(
        cfg.data, inicloud=str(tmp_path / "hand" / "seeds.dat"),
        output_path=str(tmp_path / "hand" / "o.nc")))
    run_tracking(hand)
    a = _attrs(tmp_path / "hand" / "o_stats.zarr")
    assert "expected_particles" not in a
    assert a["headroom_scope"] == [3, 2]
