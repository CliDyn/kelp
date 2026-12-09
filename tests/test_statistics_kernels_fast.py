"""Parity and edge-case tests for parallel statistics kernels and batched sampling.

Verifies bit-identity between the compiled Numba paths and the NumPy/Python
fallbacks for:
- ``LonLatGrid.cell_of``, ``DepthBins.index``, and ``HealpixGrid.cell_of``
- bucket-partitioned ``scatter_add`` (unweighted, weighted, and bounds errors)
- ``Sums.update`` bucketed path and batched ``StepView.sample_many``
- ``FieldEvents.update`` tiled entry scan and parallel ``_scan_pending_end``

All data is synthetic.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from kelp.core.config import NumericsConfig
from kelp.core.particles import ParticleStatus, make_state
from kelp.statistics import base as stats_base
from kelp.statistics import field_events as stats_fe
from kelp.statistics import grids as stats_grids
from kelp.statistics import sums as stats_sums
from kelp.statistics.base import (
    SCATTER_PARTIAL_MAX_BINS,
    StepView,
    _scatter_add_kernel,
    _scatter_add_weighted_kernel,
    scatter_add,
)
from kelp.statistics.config import GridSpec
from kelp.statistics.grids import DepthBins, LonLatGrid, build_grid
from kelp.statistics.read import open_statistics
from tests import _stats_synth as synth

_ALIVE = int(ParticleStatus.ALIVE)
_BEACHED = int(ParticleStatus.BEACHED)
_OUTSIDE = int(ParticleStatus.OUTSIDE)


def _assert_arrays_equal(a: np.ndarray, b: np.ndarray) -> None:
    assert a.dtype == b.dtype
    assert a.shape == b.shape
    np.testing.assert_array_equal(a, b)


# ---------------------------------------------------------------------------
# Grid and depth-bin kernels
# ---------------------------------------------------------------------------

def test_lonlat_cell_of_matches_fallback_regular_and_irregular(monkeypatch) -> None:
    rng = np.random.default_rng(101)
    n = 4096
    lon = rng.uniform(-720.0, 720.0, size=n)
    lat = rng.uniform(-95.0, 95.0, size=n)
    # Inject exact boundaries, seam values, NaNs, and infinities
    lon[:12] = [-180.0, 0.0, 180.0, 360.0, -360.0, -1e-15, 1e-15, 359.9999999999999,
                np.nan, np.inf, -np.inf, 10.0]
    lat[:12] = [-80.0, -30.0, 0.0, 90.0, -90.0, -30.0 - 1e-15, -80.0 + 1e-15, -45.0,
                -50.0, -50.0, -50.0, np.nan]

    grids = [
        build_grid(GridSpec("g_full", "lonlat", lon=(-180.0, 180.0, 0.25), lat=(-80.0, -30.0, 0.25))),
        build_grid(GridSpec("g_reg", "lonlat", lon=(10.0, 50.0, 0.5), lat=(-70.0, -40.0, 0.5))),
        LonLatGrid(
            "g_irreg",
            np.array([0.0, 0.1, 0.4, 1.2, 5.0, 20.0, 100.0, 360.0], dtype=np.float64),
            np.array([-85.0, -70.0, -60.5, -55.0, -42.25, -30.0], dtype=np.float64),
        ),
    ]
    for g in grids:
        # Exact cell edges also tested explicitly
        lon_t = lon.copy()
        lat_t = lat.copy()
        lon_t[12:12 + min(20, g.lon_edges.size)] = g.lon_edges[:min(20, g.lon_edges.size)]
        lat_t[12:12 + min(20, g.lat_edges.size)] = g.lat_edges[:min(20, g.lat_edges.size)]

        fast = g.cell_of(lon_t, lat_t)
        monkeypatch.setattr(stats_grids, "HAS_NUMBA", False)
        ref = g.cell_of(lon_t, lat_t)
        monkeypatch.setattr(stats_grids, "HAS_NUMBA", True)
        _assert_arrays_equal(fast, ref)


def test_depth_bins_and_healpix_box_match_fallback(monkeypatch) -> None:
    rng = np.random.default_rng(202)
    n = 4096
    z = rng.uniform(-50.0, 6000.0, size=n)
    edges = np.array([0.0, 10.0, 50.0, 200.0, 1000.0, 4000.0], dtype=np.float64)
    z[:10] = [0.0, 10.0, 50.0, 200.0, 1000.0, 4000.0, -1e-12, np.nan, np.inf, -np.inf]
    db = DepthBins("d", edges)

    fast_d = db.index(z)
    monkeypatch.setattr(stats_grids, "HAS_NUMBA", False)
    ref_d = db.index(z)
    monkeypatch.setattr(stats_grids, "HAS_NUMBA", True)
    _assert_arrays_equal(fast_d, ref_d)

    hp = build_grid(GridSpec("hp_box", "healpix", nside=16,
                             box=(-60.0, 60.0, -80.0, -30.0)))
    lon = rng.uniform(-180.0, 180.0, size=n)
    lat = rng.uniform(-89.0, 89.0, size=n)
    lon[0] = np.nan
    lat[1] = np.nan

    fast_h = hp.cell_of(lon, lat)
    monkeypatch.setattr(stats_grids, "HAS_NUMBA", False)
    ref_h = hp.cell_of(lon, lat)
    monkeypatch.setattr(stats_grids, "HAS_NUMBA", True)
    _assert_arrays_equal(fast_h, ref_h)


# ---------------------------------------------------------------------------
# Bucket-partitioned scatter_add
# ---------------------------------------------------------------------------

def test_scatter_add_bucketed_matches_serial_and_bounds(monkeypatch) -> None:
    rng = np.random.default_rng(303)
    n_bins = SCATTER_PARTIAL_MAX_BINS + 50_000
    n_pts = 12_000
    idx = rng.integers(0, n_bins, size=n_pts, dtype=np.int64)
    idx[::17] = -1
    weights = rng.integers(-50, 200, size=n_pts, dtype=np.int64)

    # Unweighted: bucketed parallel vs serial Numba vs NumPy
    out_fast = np.zeros(n_bins, dtype=np.int64)
    scatter_add(out_fast, idx)

    out_ser = np.zeros(n_bins, dtype=np.int64)
    _scatter_add_kernel(out_ser, idx)
    _assert_arrays_equal(out_fast, out_ser)

    out_np = np.zeros(n_bins, dtype=np.int64)
    monkeypatch.setattr(stats_base, "_HAVE_NUMBA", False)
    scatter_add(out_np, idx)
    monkeypatch.setattr(stats_base, "_HAVE_NUMBA", True)
    _assert_arrays_equal(out_fast, out_np)

    # Weighted: bucketed parallel vs serial Numba vs NumPy
    out_wf = np.zeros(n_bins, dtype=np.int64)
    scatter_add(out_wf, idx, weights)

    out_ws = np.zeros(n_bins, dtype=np.int64)
    _scatter_add_weighted_kernel(out_ws, idx, weights)
    _assert_arrays_equal(out_wf, out_ws)

    out_wnp = np.zeros(n_bins, dtype=np.int64)
    monkeypatch.setattr(stats_base, "_HAVE_NUMBA", False)
    scatter_add(out_wnp, idx, weights)
    monkeypatch.setattr(stats_base, "_HAVE_NUMBA", True)
    _assert_arrays_equal(out_wf, out_wnp)

    # Out-of-bounds must report the exact first bad index
    bad = idx.copy()
    bad[4000] = n_bins + 7
    bad[9000] = -2
    with pytest.raises(IndexError, match=str(n_bins + 7)):
        scatter_add(np.zeros(n_bins, dtype=np.int64), bad)


# ---------------------------------------------------------------------------
# Sums bucketed path and batched StepView.sample_many
# ---------------------------------------------------------------------------

def test_sums_bucketed_and_sample_many_single_call(tmp_path: Path, monkeypatch) -> None:
    case = synth.case_2d(n_time=6, node_velocity=True)
    nn = case.mesh.n_nodes
    shape = (6, nn)
    rng = np.random.default_rng(404)
    ds = xr.Dataset(
        {
            "unod": (("time", "nod2"), np.full(shape, 0.2, dtype=np.float64)),
            "vnod": (("time", "nod2"), np.full(shape, -0.1, dtype=np.float64)),
            "ssh": (("time", "nod2"), np.zeros(shape, dtype=np.float64)),
            "thetao": (("time", "nod2"), 2.0 + 0.5 * rng.standard_normal(shape), {"units": "degC"}),
            "so": (("time", "nod2"), 34.5 + 0.2 * rng.standard_normal(shape), {"units": "psu"}),
        },
        coords={"time": case.ds.coords["time"]},
    )
    import dataclasses
    case = dataclasses.replace(case, ds=ds)

    n_p = 4096
    lon = rng.uniform(3.2, 6.8, size=n_p)
    lat = rng.uniform(3.2, 6.8, size=n_p)
    st0 = make_state(lon, lat)
    st1 = st0.replace(lon=np.clip(lon + 0.02, 3.1, 6.9), lat=np.clip(lat - 0.01, 3.1, 6.9))

    # Grid with > SCATTER_PARTIAL_MAX_BINS cells so bucketed Sums path triggers
    # 520 * 520 = 270,400 cells > 200,000
    sec = {
        "grids": {"fine": {"lonlat": {"lon": [3.0, 7.0, 4.0 / 520.0], "lat": [3.0, 7.0, 4.0 / 520.0]}}},
        "variables": ["thetao", "so"],
        "quantities": {
            "thetao": {"max": 50.0, "quantum": 1e-4},
            "so": {"max": 50.0, "quantum": 1e-4},
        },
        "items": [
            {
                "name": "ts_sum",
                "type": "sums",
                "grid": "fine",
                "by": ["cell"],
                "quantities": ["thetao", "so"],
                "products": [["thetao", "so"]],
            },
        ],
    }
    num = NumericsConfig(dt=synth.FILE_DT, integrator="euler", temporal_interp=True,
                         uv_interp="barycentric", w_interp="barycentric", sample_interp="barycentric")

    # Intercept EndpointSampler.sample_scalars to verify one batched call per step
    from kelp.statistics.sampler import EndpointSampler
    from kelp.tracking import run_single_realization
    calls = []
    orig_sample_scalars = EndpointSampler.sample_scalars

    def _spy_scalars(self, names, where, mask, *args, **kwargs):
        calls.append(tuple(names))
        return orig_sample_scalars(self, names, where, mask, *args, **kwargs)

    monkeypatch.setattr(EndpointSampler, "sample_scalars", _spy_scalars)

    def _run_sums_case(tag: str) -> Path:
        out = tmp_path / f"{tag}_stats.zarr"
        stats = synth.stats_for(dict(sec, output_path=str(out)), case, tmp_path / tag,
                                n_particles=n_p, planned_steps=2, numerics=num)
        n_time = int(case.ds.sizes["time"])
        stats.preflight(
            state=st0, mesh=case.mesh, mode=case.mode, numerics=num, ds=case.ds,
            sim_time_start=None, start_time_idx=0, file_times=case.file_times,
            n_time_total=n_time, on_exhausted="stop", temporal_interp=True,
            dt=float(num.dt), direction=1, start_step_i=0,
            n_steps=2, particle_offset=0, realization_id=0)
        run_single_realization(
            case.mesh, case.ds, case.reader, st0, case.mode, num,
            start_time_idx=0, n_steps=2, n_time_total=n_time,
            on_exhausted="stop", temporal_interp=True, file_times=case.file_times,
            file_dt=case.file_dt, sample_vars=stats.read_vars() or None,
            particle_offset=0, stats=stats)
        return out

    p_fast = _run_sums_case("fast")

    # One batched call with both scalars per step -> 2 calls total (not 4)
    assert calls == [("thetao", "so"), ("thetao", "so")]

    # Compare bit-identically against NumPy fallback
    monkeypatch.setattr(stats_sums, "_HAVE_NUMBA", False)
    monkeypatch.setattr(stats_grids, "HAS_NUMBA", False)
    p_ref = _run_sums_case("ref")
    monkeypatch.setattr(stats_sums, "_HAVE_NUMBA", True)
    monkeypatch.setattr(stats_grids, "HAS_NUMBA", True)

    ds_f = open_statistics(str(p_fast)).items["ts_sum"]
    ds_r = open_statistics(str(p_ref)).items["ts_sum"]
    assert int(ds_f["n"].sum()) > 0
    for v in ds_f.data_vars:
        _assert_arrays_equal(ds_f[v].values, ds_r[v].values)


# ---------------------------------------------------------------------------
# FieldEvents tiled entry scan and parallel pending-end scan
# ---------------------------------------------------------------------------

def _write_multi_entry_field(path: Path, n_entries: int = 4) -> Path:
    lon_e = np.arange(3.0, 7.0 + 0.125, 0.25, dtype=np.float64)
    lat_e = np.arange(3.0, 7.0 + 0.125, 0.25, dtype=np.float64)
    lon_c = 0.5 * (lon_e[:-1] + lon_e[1:])
    lat_c = 0.5 * (lat_e[:-1] + lat_e[1:])
    xx, yy = np.meshgrid(lon_c, lat_c)
    # Create a NaN gap corner around lon > 6.5, lat > 6.5
    base = np.where((xx > 6.5) & (yy > 6.5), np.nan, yy)
    arr = np.stack([base + 0.15 * e for e in range(n_entries)], axis=0)
    ds = xr.Dataset(
        {"f": (("field", "lat", "lon"), arr)},
        coords={"field": np.arange(n_entries), "lon": lon_c, "lat": lat_c},
    )
    ds.to_netcdf(path)
    return path


def test_field_events_fast_path_and_parallel_scan_bit_identical(tmp_path: Path, monkeypatch) -> None:
    field_path = _write_multi_entry_field(tmp_path / "f4.nc", n_entries=4)
    n_p = 4096
    rng = np.random.default_rng(505)
    lon = rng.uniform(3.3, 6.2, size=n_p)
    lat = rng.uniform(3.8, 4.6, size=n_p)

    # Build 6 steps exercising:
    # - step 0: release
    # - step 1: mass crossing above level 4.5 (creates > 2048 pending slots!)
    # - step 2: some particles return (fail hold), some enter NaN gap, some beach, some exit
    # - step 3: gap particles return (after_gap), beached particles resuspend, holds stay open
    # - step 4: parallel _scan_pending_end confirms the > 2048 pending passes (hold_days = 3/24 = 3h)
    # - step 5: another crossing burst
    s = [make_state(lon.copy(), lat.copy())]

    # Step 1: 3000 particles cross upward across 4.5..5.2
    lon1 = lon.copy()
    lat1 = lat.copy()
    lat1[:3000] = 5.3 + rng.uniform(0.0, 0.3, size=3000)
    s.append(make_state(lon1, lat1))

    # Step 2: 200 bounce back below 4.5, 50 enter NaN gap, 40 beach, 30 exit
    lon2, lat2 = lon1.copy(), lat1.copy()
    st2 = np.full(n_p, _ALIVE, dtype=np.int8)
    lat2[:200] = 4.1
    lon2[200:250] = 6.75
    lat2[200:250] = 6.75
    st2[250:290] = _BEACHED
    st2[290:320] = _OUTSIDE
    lat2[320:3000] += 0.05
    s.append(make_state(lon2, lat2).replace(status=st2))

    # Step 3: gap returns (after_gap), 20 beached resuspend, rest drift slightly
    lon3, lat3 = lon2.copy(), lat2.copy()
    st3 = st2.copy()
    lon3[200:250] = 4.5
    lat3[200:250] = 4.2
    st3[250:270] = _ALIVE
    lat3[250:270] = 4.9
    lat3[320:3000] += 0.03
    s.append(make_state(lon3, lat3).replace(status=st3))

    # Step 4: holds of 3 hours confirm via parallel _scan_pending_end (since scan_limit > 2048)
    lon4, lat4 = lon3.copy(), lat3.copy()
    lat4[320:3000] += 0.02
    s.append(make_state(lon4, lat4).replace(status=st3))

    # Step 5: downward crossing across 4.8 and 4.5
    lon5, lat5 = lon4.copy(), lat4.copy()
    lat5[500:1500] = 4.2
    s.append(make_state(lon5, lat5).replace(status=st3))

    steps = [(s[k], s[k + 1]) for k in range(len(s) - 1)]
    sec = {
        "grids": {"g4": {"lonlat": {"lon": [3.0, 7.0, 0.25], "lat": [3.0, 7.0, 0.25]}}},
        "fields": {"f4": {"grid": "g4", "file": str(field_path), "var": "f"}},
        "items": [
            {
                "name": "ev",
                "type": "field_events",
                "field": "f4",
                "levels": [4.5, 5.0],
                "holds": [
                    {"offset": 0.0, "days": 0.0},
                    {"offset": 0.0, "days": 3.0 / 24.0},
                    {"offset": 0.1, "days": 2.0 / 24.0},
                ],
                "stream": False,
                "pending_capacity": 12,
                "by": ["field", "level", "hold", "direction"],
            },
        ],
    }

    def _run_once(tag: str):
        case = synth.case_2d(n_time=10)
        out = tmp_path / f"{tag}_stats.zarr"
        num = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
        stats = synth.stats_for(dict(sec, output_path=str(out)), case, tmp_path / tag,
                                n_particles=n_p, planned_steps=len(steps), numerics=num)
        stats.begin(mesh=case.mesh, state=steps[0][0], mode=case.mode, numerics=num, t_g0=0.0,
                    on_axis=True, epoch=None, dt=3600.0, direction=1, start_step_i=0,
                    n_steps=len(steps), particle_offset=0, realization_id=0)
        for g, (a, b) in enumerate(steps):
            stats.update(a, b, g)
        item = stats._items["ev"]
        state_out = item.state_out()
        attrs = item.attrs()
        stats.commit(len(steps) - 1)
        return out, state_out, attrs

    out_fast, st_fast, attrs_fast = _run_once("fast")
    # Ensure we genuinely crossed the parallel pending-scan threshold (>= 2048)
    assert attrs_fast["pending_high_water"] >= 2048

    monkeypatch.setattr(stats_fe, "HAS_NUMBA", False)
    out_ref, st_ref, attrs_ref = _run_once("ref")
    monkeypatch.setattr(stats_fe, "HAS_NUMBA", True)

    ds_f = open_statistics(str(out_fast)).items["ev"]
    ds_r = open_statistics(str(out_ref)).items["ev"]
    assert int(ds_f["count"].sum()) > 0
    assert int(ds_f["failed"].sum()) > 0
    assert int(ds_f["unresolved"].sum()) > 0
    for v in ds_f.data_vars:
        _assert_arrays_equal(ds_f[v].values, ds_r[v].values)
    assert set(st_fast) == set(st_ref)
    for k in st_fast:
        _assert_arrays_equal(st_fast[k].data, st_ref[k].data)
    assert attrs_fast["pending_high_water"] == attrs_ref["pending_high_water"]
    assert attrs_fast["pending_now"] == attrs_ref["pending_now"]


def test_sample_many_preserves_one_snapshot_shortcut_for_static_scalar(tmp_path: Path) -> None:
    """Batching a static scalar with a time-varying scalar preserves the static rounding."""
    import dataclasses
    from kelp.tracking import run_single_realization

    case = synth.case_2d(n_time=4, node_velocity=True)
    nn = case.mesh.n_nodes
    nt = 4
    # Static 1-D field (no time dim) at 3.5 (exact half-integer with quantum 1.0 -> rint(3.5)=4)
    # Time-varying field changes with time; dt=300s gives alpha=1/12 where
    # (1 - 1/12)*3.5 + (1/12)*3.5 == 3.4999999999999996 (rint -> 3 if wrongly blended!).
    so_arr = np.broadcast_to(
        (34.0 + 0.1 * np.arange(nt, dtype=np.float64))[:, None], (nt, nn)
    ).copy()
    ds = xr.Dataset(
        {
            "unod": (("time", "nod2"), np.zeros((nt, nn), dtype=np.float64)),
            "vnod": (("time", "nod2"), np.zeros((nt, nn), dtype=np.float64)),
            "ssh": (("time", "nod2"), np.zeros((nt, nn), dtype=np.float64)),
            "deptho": (("nod2",), np.full(nn, 3.5, dtype=np.float64)),
            "so": (("time", "nod2"), so_arr),
        },
        coords={"time": case.ds.coords["time"]},
    )
    case = dataclasses.replace(case, ds=ds)

    lon = np.array([4.3, 4.7, 5.1, 5.3, 4.9, 5.5], dtype=np.float64)
    lat = np.array([4.3, 4.8, 5.2, 4.95, 5.05, 5.4], dtype=np.float64)
    st0 = make_state(lon, lat)
    num = NumericsConfig(
        dt=300.0, integrator="euler", temporal_interp=True,
        uv_interp="barycentric", w_interp="barycentric", sample_interp="nearest",
    )

    def _run_with(quantities, tag: str) -> int:
        out = tmp_path / f"{tag}_stats.zarr"
        q_defs = {
            "deptho": {"max": 50.0, "quantum": 1.0},
            "so": {"max": 50.0, "quantum": 0.01},
        }
        sec = {
            "output_path": str(out),
            "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 4.0], "lat": [3.0, 7.0, 4.0]}}},
            "variables": list(quantities),
            "quantities": {q: q_defs[q] for q in quantities},
            "items": [{
                "name": "m", "type": "sums", "grid": "g", "by": ["cell"],
                "quantities": list(quantities),
            }],
        }
        stats = synth.stats_for(sec, case, tmp_path / tag,
                                n_particles=lon.size, planned_steps=1, numerics=num)
        stats.preflight(
            state=st0, mesh=case.mesh, mode=case.mode, numerics=num, ds=case.ds,
            sim_time_start=None, start_time_idx=0, file_times=case.file_times,
            n_time_total=nt, on_exhausted="stop", temporal_interp=True,
            dt=300.0, direction=1, start_step_i=0,
            n_steps=1, particle_offset=0, realization_id=0)
        run_single_realization(
            case.mesh, case.ds, case.reader, st0, case.mode, num,
            start_time_idx=0, n_steps=1, n_time_total=nt,
            on_exhausted="stop", temporal_interp=True, file_times=case.file_times,
            file_dt=case.file_dt, sample_vars=stats.read_vars() or None,
            particle_offset=0, stats=stats)
        res = open_statistics(str(out)).items["m"]
        return int(res["sum_deptho"].values.sum())

    single_sum = _run_with(["deptho"], "single")
    batched_sum = _run_with(["deptho", "so"], "batched")
    assert single_sum == 4 * lon.size
    assert batched_sum == single_sum


def test_sums_bucket_passes_reject_out_of_range_bin_index() -> None:
    """Bucket count and partition kernels must ignore/flag bin index >= n_bins."""
    n_bins = 16
    n_stripes = 4
    n_threads = 4
    out_bidx = np.array([[-1, 15, 16]], dtype=np.int64)
    # Partition kernel must never write past n_stripes (canary column 4)
    offsets = np.zeros((n_threads, n_stripes + 1), dtype=np.int64)
    offsets[:, n_stripes] = 2
    p_b = np.full(4, -1, dtype=np.int64)
    p_k = np.full(4, -1, dtype=np.int64)
    stats_sums._sums_partition_buckets_kernel(out_bidx, n_bins, n_stripes, offsets, p_b, p_k)
    assert np.all(offsets[:, n_stripes] == 2)
    assert int((p_b == 16).sum()) == 0
    assert int((p_b == 15).sum()) == 1

    # Count kernel must never write past n_stripes and must flag bin 16
    counts = np.zeros((n_threads, n_stripes + 1), dtype=np.int64)
    bad_flags = np.full(n_threads, -1, dtype=np.int64)
    stats_sums._sums_count_buckets_kernel(out_bidx, n_bins, n_stripes, counts, bad_flags)
    assert int(counts[:, n_stripes].sum()) == 0
    assert np.any(bad_flags >= 0)
    assert int(bad_flags[bad_flags >= 0][0]) == 16
