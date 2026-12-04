"""In-run statistics: the ``pair_separation`` item (great-circle separation
kernel, activity and permanent closure, checkpoint state and end-of-store
table, histograms and fixed-point moments at listed ages).

All tests use synthetic data in ``tmp_path``.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pytest
import xarray as xr

from kelp.core.config import AppConfig, DataConfig, MeshConfig, NumericsConfig, TimeConfig
from kelp.core.geometry import METERS_PER_DEG_LAT
from kelp.core.particles import ParticleStatus, make_state
from kelp.statistics.base import check_headroom
from kelp.statistics.clock import StatsClock
from kelp.statistics.config import info_lines, parse_statistics
from kelp.statistics.quantities import resolve_quantities
from kelp.statistics.read import open_statistics
from kelp.writers import load_restart, write_restart_file
from tests import _stats_synth as synth
from tests._stats_tracks import drive

ALIVE = int(ParticleStatus.ALIVE)
BEACHED = int(ParticleStatus.BEACHED)
OUTSIDE = int(ParticleStatus.OUTSIDE)
NOT_RELEASED = int(ParticleStatus.NOT_RELEASED)
DT = 3600.0

_DEG2RAD = math.pi / 180.0
_M_PER_DEG = float(METERS_PER_DEG_LAT)
_R_ARC = _M_PER_DEG * 180.0 / math.pi


def _sep(lon_a: float, lat_a: float, lon_b: float, lat_b: float) -> float:
    """Reference scalar haversine distance in metres on the arc sphere."""
    w = lon_b - lon_a
    if w >= 180.0:
        w -= 360.0
    elif w < -180.0:
        w += 360.0
    pa = lat_a * _DEG2RAD
    pb = lat_b * _DEG2RAD
    sp = math.sin(0.5 * (pb - pa))
    sl = math.sin(0.5 * (w * _DEG2RAD))
    h = sp * sp + math.cos(pa) * math.cos(pb) * (sl * sl)
    if h > 1.0:
        h = 1.0
    return 2.0 * _R_ARC * math.asin(math.sqrt(h))


def _comp(lon_a: float, lat_a: float, lon_b: float, lat_b: float) -> Tuple[float, float]:
    """Reference scalar displacement components ``(dx, dy)`` in metres."""
    w = lon_b - lon_a
    if w >= 180.0:
        w -= 360.0
    elif w < -180.0:
        w += 360.0
    dx = w * math.cos((0.5 * (lat_a + lat_b)) * _DEG2RAD) * _M_PER_DEG
    dy = (lat_b - lat_a) * _M_PER_DEG
    return dx, dy


def _bits(x: float) -> int:
    return int(np.float64(x).view(np.uint64))


def _pair_set(
    tmp_path: Path,
    section: Dict[str, Any],
    lon0: Sequence[float],
    lat0: Sequence[float],
    release: Sequence[int],
    cluster_ids: Sequence[int],
    *,
    n_steps: int = 10,
    dt: float = DT,
    direction: int = 1,
    output_path: Optional[str] = None,
    particle_offset: int = 0,
    data: Optional[DataConfig] = None,
    particle_groups: Optional[np.ndarray] = None,
    preflight: bool = False,
):
    """Build and begin a hand-driven statistics set with ``particle_pairs``."""
    case = synth.case_2d(n_time=4)
    rs = np.asarray(release, dtype=np.int32)
    init = make_state(np.asarray(lon0, dtype=np.float64), np.asarray(lat0, dtype=np.float64))
    init = init.replace(
        release_step=rs,
        status=np.where(rs > 0, NOT_RELEASED, ALIVE).astype(init.status.dtype),
    )
    numerics = NumericsConfig(dt=float(dt), integrator="euler", temporal_interp=True)
    kw: Dict[str, Any] = dict(
        n_particles=init.n_particles,
        planned_steps=n_steps,
        numerics=numerics,
        output_path=output_path,
        particle_offset=particle_offset,
        particle_pairs=np.asarray(cluster_ids, dtype=np.int64),
    )
    if data is not None:
        kw["data"] = data
    if particle_groups is not None:
        kw["particle_groups"] = particle_groups
    stats = synth.stats_for(section, case, tmp_path, **kw)
    if preflight:
        stats.preflight(
            state=init, mesh=case.mesh, mode=case.mode, numerics=numerics, ds=case.ds,
            sim_time_start=0.0, start_time_idx=0, file_times=case.file_times,
            n_time_total=int(case.ds.sizes["time"]), on_exhausted="stop",
            temporal_interp=True, dt=float(dt), direction=direction,
            start_step_i=0, n_steps=n_steps, particle_offset=particle_offset,
            realization_id=0,
        )
    stats.begin(
        mesh=case.mesh, state=init, mode=case.mode, numerics=numerics, t_g0=0.0,
        on_axis=True, epoch=None, dt=float(dt), direction=direction, start_step_i=0,
        n_steps=n_steps, particle_offset=particle_offset, realization_id=0,
    )
    return stats, init


def _hand_run(
    tmp_path: Path,
    section: Dict[str, Any],
    lon0: Sequence[float],
    lat0: Sequence[float],
    release: Sequence[int],
    cluster_ids: Sequence[int],
    track: Sequence[Tuple[Any, Any, Any]],
    *,
    n_steps: Optional[int] = None,
    dt: float = DT,
    direction: int = 1,
    output_path: Optional[str] = None,
    particle_offset: int = 0,
    data: Optional[DataConfig] = None,
    particle_groups: Optional[np.ndarray] = None,
    commit: bool = True,
):
    """Build, hand-drive along ``track`` and commit a paired statistics set."""
    n_steps = len(track) if n_steps is None else n_steps
    stats, init = _pair_set(
        tmp_path, section, lon0, lat0, release, cluster_ids,
        n_steps=n_steps, dt=dt, direction=direction, output_path=output_path,
        particle_offset=particle_offset, data=data, particle_groups=particle_groups,
    )
    drive(stats, init, track)
    payload = None
    if commit:
        payload = stats.commit(n_steps - 1 if n_steps > 0 else None)
    return stats, init, payload


def _cut(stats, name: str):
    """Simulate a leg cut on one item: save its state, commit part 1, restart it."""
    item = stats._items[name]
    saved = item.state_out()
    first = item.commit()
    item.start(stats.ctx, {k: arr.data.copy() for k, arr in saved.items()})
    return first, saved


def _three_pair_setup():
    """Three pairs A, B, C whose post-step-1 separations fall in bins 1, 2, 2."""
    # Pair A: (0, 0) and (0, 0.005) before step 1 -> (0, 0.015) after step 1 (1666.8 m)
    # Pair B: (10, 60) and (10.04, 60) (2222.4 m)
    # Pair C: (0, 0) and (0.02, 0.01) (2484.7 m)
    lon_init = [0.0, 0.0, 10.0, 10.04, 0.0, 0.02]
    lat_init = [0.0, 0.005, 60.0, 60.0, 0.0, 0.01]
    lon_s1 = [0.0, 0.0, 10.0, 10.04, 0.0, 0.02]
    lat_s1 = [0.0, 0.015, 60.0, 60.0, 0.0, 0.01]
    alive6 = [ALIVE] * 6
    track = [
        (lon_init, lat_init, alive6),
        (lon_s1, lat_s1, alive6),
    ]
    return lon_init, lat_init, [0] * 6, [1, 1, 2, 2, 3, 3], track


def _write_groups_file(path: Path, particle: Sequence[int], group: Sequence[int],
                       var: str = "group") -> Path:
    ds = xr.Dataset(
        {
            "particle": ("row", np.asarray(particle, dtype=np.int64)),
            var: ("row", np.asarray(group, dtype=np.int32)),
        },
        attrs={"group_values": np.unique(np.asarray(group, dtype=np.int32)).tolist()},
    )
    ds.to_netcdf(path)
    return path


# ---------------------------------------------------------------------------
# Separation and components scalar expressions and per-pair kernel
# ---------------------------------------------------------------------------

def test_separation_and_components_are_the_pinned_expressions():
    from kelp.statistics.pair_separation import R_ARC, components, separation

    assert _bits(R_ARC) == _bits(_R_ARC)

    rng = np.random.default_rng(20261204)
    n = 2000
    # Scales from ~1e-5 deg (~1 m) up to ~179 deg (hemisphere), plus antimeridian pairs.
    lon_a = rng.uniform(-180.0, 180.0, n)
    lat_a = rng.uniform(-85.0, 85.0, n)
    log_scale = rng.uniform(-5.0, 2.25, n)
    dlon = rng.choice([-1.0, 1.0], n) * (10.0 ** log_scale)
    dlat = rng.choice([-1.0, 1.0], n) * np.minimum(10.0 ** log_scale, 85.0 - np.abs(lat_a))
    lon_b = ((lon_a + dlon + 180.0) % 360.0) - 180.0
    lat_b = np.clip(lat_a + dlat, -89.9, 89.9)
    # Explicit pairs across 180 E
    lon_a[:100] = 180.0 - rng.uniform(1e-5, 2.0, 100)
    lon_b[:100] = -180.0 + rng.uniform(1e-5, 2.0, 100)

    for i in range(n):
        la, pha, lb, phb = float(lon_a[i]), float(lat_a[i]), float(lon_b[i]), float(lat_b[i])
        d = separation(la, pha, lb, phb)
        d_ref = _sep(la, pha, lb, phb)
        assert _bits(d) == _bits(d_ref), f"pair {i}: {d!r} != {d_ref!r}"
        assert _bits(separation(lb, phb, la, pha)) == _bits(d), f"swap asymmetry at {i}"

        dx, dy = components(la, pha, lb, phb)
        dx_ref, dy_ref = _comp(la, pha, lb, phb)
        assert _bits(dx) == _bits(dx_ref), f"dx pair {i}: {dx!r} != {dx_ref!r}"
        assert _bits(dy) == _bits(dy_ref), f"dy pair {i}: {dy!r} != {dy_ref!r}"

    # Antimeridian continuity: pair across 180 E vs shifted to 10 E
    for eps in (2e-6, 1e-4, 0.05, 1.5):
        d_am = separation(180.0 - eps, 25.0, -180.0 + eps, 25.0 + eps)
        d_10 = separation(10.0 - eps, 25.0, 10.0 + eps, 25.0 + eps)
        assert abs(d_am - d_10) / d_10 < 1e-7
        dx_am, dy_am = components(180.0 - eps, 25.0, -180.0 + eps, 25.0 + eps)
        dx_10, dy_10 = components(10.0 - eps, 25.0, 10.0 + eps, 25.0 + eps)
        assert abs(dx_am - dx_10) / abs(dx_10) < 1e-7
        assert _bits(dy_am) == _bits(dy_10)


def test_kernel_does_not_depend_on_threads_or_batch(tmp_path):
    rng = np.random.default_rng(42)
    n_pairs = 50_000
    n_p = 2 * n_pairs
    lon0 = rng.uniform(-180.0, 180.0, n_p)
    lat0 = rng.uniform(-80.0, 80.0, n_p)
    lon1 = ((lon0 + rng.uniform(-0.5, 0.5, n_p) + 180.0) % 360.0) - 180.0
    lat1 = np.clip(lat0 + rng.uniform(-0.5, 0.5, n_p), -85.0, 85.0)
    ids = np.repeat(np.arange(1, n_pairs + 1, dtype=np.int64), 2)
    rel = np.zeros(n_p, dtype=np.int32)
    section = {
        "pairs": {"max_cluster": 2},
        "items": [{"name": "ps", "type": "pair_separation", "ages_days": [1.0 / 24.0],
                   "moments": True}],
    }
    alive = np.full(n_p, ALIVE, dtype=np.int32)

    def _run_d1(k_pairs: int) -> np.ndarray:
        m = 2 * k_pairs
        stats, init = _pair_set(
            tmp_path, section, lon0[:m], lat0[:m], rel[:m], ids[:m], n_steps=1,
        )
        drive(stats, init, [(lon1[:m], lat1[:m], alive[:m])])
        return stats._items["ps"]._d1.copy()

    try:
        import numba
    except ImportError:
        d_full = _run_d1(n_pairs)
        d_half = _run_d1(n_pairs // 2)
        assert np.array_equal(d_full[:n_pairs // 2].view(np.uint64), d_half.view(np.uint64))
        return

    before = numba.get_num_threads()
    many = min(8, numba.config.NUMBA_NUM_THREADS)
    try:
        numba.set_num_threads(1)
        d_t1 = _run_d1(n_pairs)
        d_half = _run_d1(n_pairs // 2)
        numba.set_num_threads(many)
        d_tm = _run_d1(n_pairs)
    finally:
        numba.set_num_threads(before)

    assert np.array_equal(d_t1.view(np.uint64), d_tm.view(np.uint64))
    assert np.array_equal(d_t1[:n_pairs // 2].view(np.uint64), d_half.view(np.uint64))


# ---------------------------------------------------------------------------
# Histograms, moments and symmetry
# ---------------------------------------------------------------------------

def test_histogram_and_moments_at_an_age(tmp_path):
    store = tmp_path / "hm.zarr"
    lon0, lat0, rel, ids, track = _three_pair_setup()
    section = {
        "pairs": {"max_cluster": 2},
        "items": [{
            "name": "ps", "type": "pair_separation",
            "ages_days": [2.0 / 24.0, 4.0 / 24.0],
            "separation_bins_km": [0.0, 1.0, 2.0, 5.0],
            "moments": True,
        }],
    }
    _hand_run(tmp_path, section, lon0, lat0, rel, ids, track, output_path=str(store))
    ds = open_statistics(str(store)).items["ps"]
    assert ds["hist"].values[0].tolist() == [0, 1, 2]
    assert int(ds["n"][0]) == 3
    assert [int(ds[v][0]) for v in ("sum_d", "sum_d__d", "sum_dx__dx", "sum_dy__dy", "sum_dx__dy")] == [
        64, 289 + 484 + 625, 484 + 484, 289 + 121, 242,
    ]
    np.testing.assert_allclose(ds["mean_d"].values[0], 6400.0 / 3.0)
    # Age 4 steps was not reached: n == 0 -> mean_d is NaN; integers stay int64
    assert int(ds["n"][1]) == 0
    assert np.isnan(ds["mean_d"].values[1])
    assert ds["sum_d"].dtype == np.int64


def test_bins_are_half_open_and_the_rest_is_outside(tmp_path):
    # Case 1: d = 5000.4 m -> hist_outside 1; two members at one point -> d == 0.0 -> bin 0
    assert _sep(0.0, 0.0, 0.0, 0.0) == 0.0
    store1 = tmp_path / "b1.zarr"
    section1 = {
        "pairs": {"max_cluster": 2},
        "items": [{
            "name": "ps", "type": "pair_separation",
            "ages_days": [1.0 / 24.0],
            "separation_bins_km": [0.0, 1.0, 2.0, 5.0],
        }],
    }
    lon0 = [0.0, 0.0, 0.0, 0.0]
    lat0 = [0.0, 0.0, 0.0, 0.045]
    _hand_run(
        tmp_path, section1, lon0, lat0, [0, 0, 0, 0], [1, 1, 2, 2],
        [(lon0, lat0, [ALIVE] * 4)], output_path=str(store1),
    )
    ds1 = open_statistics(str(store1)).items["ps"]
    assert ds1["hist"].values[0].tolist() == [1, 0, 0]
    assert int(ds1["hist_outside"][0]) == 1

    # Case 2: exact interior edge goes to the upper bin [lo, hi)
    chosen_lat = None
    d1 = 0.0
    for cand in (0.015, 0.02, 0.025, 0.03, 0.035):
        cand_d = _sep(0.0, 0.0, 0.0, cand)
        if (cand_d / 1000.0) * 1000.0 == cand_d:
            chosen_lat = cand
            d1 = cand_d
            break
    assert chosen_lat is not None
    store2 = tmp_path / "b2.zarr"
    section2 = {
        "pairs": {"max_cluster": 2},
        "items": [{
            "name": "ps", "type": "pair_separation",
            "ages_days": [1.0 / 24.0],
            "separation_bins_km": [0.0, d1 / 1000.0, 5.0],
        }],
    }
    _hand_run(
        tmp_path, section2, [0.0, 0.0], [0.0, chosen_lat], [0, 0], [1, 1],
        [([0.0, 0.0], [0.0, chosen_lat], [ALIVE, ALIVE])], output_path=str(store2),
    )
    ds2 = open_statistics(str(store2)).items["ps"]
    assert ds2["hist"].values[0].tolist() == [0, 1]
    assert int(ds2["hist_outside"][0]) == 0


def test_products_do_not_change_when_members_swap_rows(tmp_path):
    # Include the three pairs plus a pair with distinct latitudes (30 N and 45 N)
    # so any asymmetry in the latitude factor of dx changes sum_dx__dx and sum_dx__dy.
    lon_init = [0.0, 0.0, 10.0, 10.04, 0.0, 0.02, 0.0, 0.5]
    lat_init = [0.0, 0.005, 60.0, 60.0, 0.0, 0.01, 30.0, 45.0]
    lon_s1 = [0.0, 0.0, 10.0, 10.04, 0.0, 0.02, 0.0, 0.5]
    lat_s1 = [0.0, 0.015, 60.0, 60.0, 0.0, 0.01, 30.0, 45.0]
    alive8 = [ALIVE] * 8
    ids = [1, 1, 2, 2, 3, 3, 4, 4]
    rel = [0] * 8
    section = {
        "pairs": {"max_cluster": 2},
        "items": [{
            "name": "ps", "type": "pair_separation",
            "ages_days": [2.0 / 24.0],
            "separation_bins_km": [0.0, 1.0, 2.0, 5.0],
            "moments": True,
        }],
    }
    s_orig = tmp_path / "orig.zarr"
    _hand_run(
        tmp_path, section, lon_init, lat_init, rel, ids,
        [(lon_init, lat_init, alive8), (lon_s1, lat_s1, alive8)],
        output_path=str(s_orig),
    )
    swap = [1, 0, 3, 2, 5, 4, 7, 6]
    s_swap = tmp_path / "swap.zarr"
    _hand_run(
        tmp_path, section,
        [lon_init[i] for i in swap], [lat_init[i] for i in swap], rel, ids,
        [([lon_init[i] for i in swap], [lat_init[i] for i in swap], alive8),
         ([lon_s1[i] for i in swap], [lat_s1[i] for i in swap], alive8)],
        output_path=str(s_swap),
    )
    ds1 = open_statistics(str(s_orig)).items["ps"]
    ds2 = open_statistics(str(s_swap)).items["ps"]
    for v in ds1.data_vars:
        np.testing.assert_array_equal(ds1[v].values, ds2[v].values, err_msg=v)


def test_cluster_of_three_gives_three_pairs(tmp_path):
    store = tmp_path / "c3.zarr"
    section = {
        "pairs": {"max_cluster": 3},
        "items": [{"name": "ps", "type": "pair_separation", "ages_days": [1.0 / 24.0],
                   "moments": True}],
    }
    lon = [0.0, 0.01, 0.02]
    lat = [0.0, 0.0, 0.01]
    _hand_run(
        tmp_path, section, lon, lat, [0, 0, 0], [5, 5, 5],
        [(lon, lat, [ALIVE, ALIVE, ALIVE])], output_path=str(store),
    )
    res = open_statistics(str(store))
    assert int(res.items["ps"]["n"][0]) == 3
    tbl = res.table("ps")
    assert list(zip(tbl["a"].values.tolist(), tbl["b"].values.tolist())) == [
        (0, 1), (0, 2), (1, 2),
    ]


# ---------------------------------------------------------------------------
# Activity, closure, permanence and release edge cases
# ---------------------------------------------------------------------------

def test_member_lost_closes_the_pair(tmp_path):
    store = tmp_path / "close.zarr"
    section = {
        "pairs": {"max_cluster": 2},
        "items": [{
            "name": "ps", "type": "pair_separation",
            "ages_days": [1.0 / 24.0, 2.0 / 24.0, 4.0 / 24.0],
            "moments": True,
        }],
    }
    lon = [0.0, 0.0]
    lat = [0.0, 0.01]
    track = [
        (lon, lat, [ALIVE, ALIVE]),      # step 0 -> age 1: active
        (lon, lat, [ALIVE, BEACHED]),    # step 1 -> age 2: closes (closed_n = 2, cause = 0)
        (lon, lat, [ALIVE, BEACHED]),    # step 2
        (lon, lat, [ALIVE, BEACHED]),    # step 3 -> age 4: closed
    ]
    _hand_run(tmp_path, section, lon, lat, [0, 0], [1, 1], track, output_path=str(store))
    res = open_statistics(str(store))
    ds = res.items["ps"]
    assert ds["n"].values.tolist() == [1, 0, 0]
    assert ds["closed"].sel(cause="beached").values.tolist() == [0, 1, 1]
    assert ds["closed"].sel(cause="outside").values.tolist() == [0, 0, 0]
    tbl = res.table("ps")
    assert int(tbl["closed_n"][0]) == 2
    assert int(tbl["cause"][0]) == 0


def test_closure_is_permanent_after_resuspension(tmp_path):
    lon = [0.0, 0.0]
    lat = [0.0, 0.01]
    section = {
        "pairs": {"max_cluster": 2},
        "items": [{
            "name": "ps", "type": "pair_separation",
            "ages_days": [1.0 / 24.0, 2.0 / 24.0, 4.0 / 24.0],
            "moments": True,
        }],
    }
    track = [
        (lon, lat, [ALIVE, ALIVE]),      # step 0 -> age 1: active
        (lon, lat, [ALIVE, BEACHED]),    # step 1 -> age 2: closed (closed_n = 2)
        (lon, lat, [ALIVE, ALIVE]),      # step 2: resuspended
        (lon, lat, [ALIVE, ALIVE]),      # step 3 -> age 4: both ALIVE before & after, must stay closed
    ]
    # Uncut drive
    store = tmp_path / "resusp.zarr"
    _hand_run(tmp_path, section, lon, lat, [0, 0], [1, 1], track, output_path=str(store))
    res = open_statistics(str(store))
    ds = res.items["ps"]
    assert ds["n"].values.tolist() == [1, 0, 0]
    assert ds["closed"].sel(cause="beached").values.tolist() == [0, 1, 1]
    assert int(res.table("ps")["closed_n"][0]) == 2

    # Cut between beaching (after step 1) and resuspension (step 2), and check table + arrays
    stats, init = _pair_set(tmp_path, section, lon, lat, [0, 0], [1, 1], n_steps=4)
    drive(stats, init, track[:2], start_step=0)
    part1, _saved = _cut(stats, "ps")
    mid = init.replace(status=np.asarray(track[1][2], dtype=init.status.dtype))
    drive(stats, mid, track[2:], start_step=2)
    part2 = stats._items["ps"].commit()
    assert (part1["n"].data + part2["n"].data).tolist() == [1, 0, 0]
    assert (part1["closed"].data + part2["closed"].data)[:, 0].tolist() == [0, 1, 1]
    assert int(stats._items["ps"].write_open_state()["closed_n"].data[0]) == 2

    # Cut after resuspension (after step 2) before age 4: closure must still survive restart
    stats2, init2 = _pair_set(tmp_path, section, lon, lat, [0, 0], [1, 1], n_steps=4)
    drive(stats2, init2, track[:3], start_step=0)
    p1_b, _ = _cut(stats2, "ps")
    mid2 = init2.replace(status=np.asarray(track[2][2], dtype=init2.status.dtype))
    drive(stats2, mid2, track[3:], start_step=3)
    p2_b = stats2._items["ps"].commit()
    assert (p1_b["n"].data + p2_b["n"].data).tolist() == [1, 0, 0]
    assert (p1_b["closed"].data + p2_b["closed"].data)[:, 0].tolist() == [0, 1, 1]
    assert int(stats2._items["ps"].write_open_state()["closed_n"].data[0]) == 2


def test_both_members_stop_in_one_step(tmp_path):
    store = tmp_path / "both.zarr"
    section = {
        "pairs": {"max_cluster": 2},
        "items": [{"name": "ps", "type": "pair_separation", "ages_days": [3.0 / 24.0],
                   "moments": True}],
    }
    lon = [0.0, 0.0, 1.0, 1.0]
    lat = [0.0, 0.01, 0.0, 0.01]
    track = [
        (lon, lat, [ALIVE, ALIVE, ALIVE, ALIVE]),
        (lon, lat, [ALIVE, ALIVE, ALIVE, ALIVE]),
        # Pair 0: a BEACHED, b OUTSIDE; Pair 1: a OUTSIDE, b BEACHED
        (lon, lat, [BEACHED, OUTSIDE, OUTSIDE, BEACHED]),
    ]
    _hand_run(
        tmp_path, section, lon, lat, [0, 0, 0, 0], [1, 1, 2, 2], track, output_path=str(store),
    )
    res = open_statistics(str(store))
    tbl = res.table("ps")
    assert tbl["closed_n"].values.tolist() == [3, 3]
    assert tbl["cause"].values.tolist() == [1, 1]
    assert int(res.items["ps"]["closed"].sel(cause="outside")[0]) == 2
    assert int(res.items["ps"]["closed"].sel(cause="beached")[0]) == 0


def test_member_lost_in_the_first_step(tmp_path):
    store = tmp_path / "first.zarr"
    section = {
        "pairs": {"max_cluster": 2},
        "items": [{"name": "ps", "type": "pair_separation",
                   "ages_days": [1.0 / 24.0, 2.0 / 24.0], "moments": True}],
    }
    lon = [0.0, 0.0, 1.0, 1.0]
    lat = [0.0, 0.01, 0.0, 0.01]
    rel = [0, 0, 2, 2]
    track = [
        (lon, lat, [ALIVE, OUTSIDE, NOT_RELEASED, NOT_RELEASED]),  # step 0: pair 0 closes at 1
        (lon, lat, [ALIVE, OUTSIDE, NOT_RELEASED, NOT_RELEASED]),  # step 1
        (lon, lat, [ALIVE, OUTSIDE, ALIVE, OUTSIDE]),              # step 2: pair 1 closes at 3
        (lon, lat, [ALIVE, OUTSIDE, ALIVE, OUTSIDE]),              # step 3
    ]
    _hand_run(tmp_path, section, lon, lat, rel, [1, 1, 2, 2], track, output_path=str(store))
    res = open_statistics(str(store))
    tbl = res.table("ps")
    assert tbl["closed_n"].values.tolist() == [1, 3]
    assert tbl["cause"].values.tolist() == [1, 1]
    ds = res.items["ps"]
    assert ds["n"].values.tolist() == [0, 0]
    assert ds["closed"].sel(cause="outside").values.tolist() == [2, 2]


def test_member_not_alive_at_release(tmp_path):
    store = tmp_path / "not_alive_rel.zarr"
    section = {
        "pairs": {"max_cluster": 2},
        "items": [{"name": "ps", "type": "pair_separation",
                   "ages_days": [1.0 / 24.0, 2.0 / 24.0], "moments": True}],
    }
    lon = np.array([0.0, 0.0])
    lat = np.array([0.0, 0.01])
    stats, init = _pair_set(tmp_path, section, lon, lat, [0, 0], [1, 1],
                            n_steps=2, output_path=str(store))
    # Hand-built pre-step state at release step r=0 where member b is already BEACHED
    prev0 = init.replace(status=np.array([ALIVE, BEACHED], dtype=init.status.dtype))
    st0 = init.replace(status=np.array([ALIVE, BEACHED], dtype=init.status.dtype))
    stats.update(prev0, st0, 0)
    stats.update(st0, st0, 1)
    stats.commit(1)
    res = open_statistics(str(store))
    tbl = res.table("ps")
    assert int(tbl["started"][0]) == 1
    assert int(tbl["closed_n"][0]) == 0
    assert int(tbl["cause"][0]) == 0
    ds = res.items["ps"]
    assert ds["n"].values.tolist() == [0, 0]
    assert ds["closed"].sel(cause="beached").values.tolist() == [1, 1]


def test_never_released_pair_keeps_none_values(tmp_path):
    store = tmp_path / "never.zarr"
    section = {
        "pairs": {"max_cluster": 2},
        "items": [{
            "name": "ps", "type": "pair_separation",
            "ages_days": [1.0 / 24.0, 2.0 / 24.0],
            "separation_bins_km": [0.0, 1.0, 5.0],
            "moments": True,
        }],
    }
    lon = [0.0, 0.0]
    lat = [0.0, 0.01]
    track = [(lon, lat, [NOT_RELEASED, NOT_RELEASED])] * 3
    _hand_run(tmp_path, section, lon, lat, [10, 10], [1, 1], track, output_path=str(store))
    res = open_statistics(str(store))
    tbl = res.table("ps")
    assert int(tbl["started"][0]) == 0
    assert int(tbl["k"][0]) == 0
    assert int(tbl["last_g"][0]) == -1
    assert float(tbl["last_frac"][0]) == 0.0
    assert int(tbl["closed_n"][0]) == -1
    assert int(tbl["cause"][0]) == -1
    ds = res.items["ps"]
    for v in ("hist", "hist_outside", "n", "beyond", "invalid", "closed",
              "sum_d", "sum_d__d", "sum_dx__dx", "sum_dy__dy", "sum_dx__dy"):
        assert np.all(ds[v].values == 0), v


def test_pair_released_in_a_later_leg(tmp_path):
    # Pair 0 released at step 0, closes at step 1 (beached), resuspended at step 6;
    # Pair 1 released at step 5, stays alive through step 9.
    section = {
        "pairs": {"max_cluster": 2},
        "items": [{
            "name": "ps", "type": "pair_separation",
            "ages_days": [2.0 / 24.0, 4.0 / 24.0, 8.0 / 24.0],
            "separation_bins_km": [0.0, 1.0, 2.0, 5.0],
            "moments": True,
        }],
    }
    lon = [0.0, 0.0, 0.0, 0.0]
    lat0 = [0.0, 0.015, 0.0, 0.01]
    rel = [0, 0, 5, 5]
    ids = [1, 1, 2, 2]
    track = []
    for g in range(10):
        lat_g = [0.0, 0.015, 0.0, 0.01 + 0.002 * max(0, g - 4)]
        st0 = [ALIVE, ALIVE] if g == 0 else ([ALIVE, BEACHED] if g < 6 else [ALIVE, ALIVE])
        st1 = [NOT_RELEASED, NOT_RELEASED] if g < 5 else [ALIVE, ALIVE]
        track.append((lon, lat_g, st0 + st1))

    # Uncut drive
    stats_full, init_full = _pair_set(tmp_path, section, lon, lat0, rel, ids, n_steps=10)
    drive(stats_full, init_full, track)
    full_dense = stats_full._items["ps"].commit()
    full_table = stats_full._items["ps"].write_open_state()

    # Cut before step 4
    stats_cut, init_cut = _pair_set(tmp_path, section, lon, lat0, rel, ids, n_steps=10)
    drive(stats_cut, init_cut, track[:4], start_step=0)
    part1, _saved = _cut(stats_cut, "ps")
    mid = init_cut.replace(
        lon=np.asarray(track[3][0], dtype=np.float64),
        lat=np.asarray(track[3][1], dtype=np.float64),
        status=np.asarray(track[3][2], dtype=init_cut.status.dtype),
    )
    drive(stats_cut, mid, track[4:], start_step=4)
    part2 = stats_cut._items["ps"].commit()
    cut_table = stats_cut._items["ps"].write_open_state()

    for name in full_dense:
        np.testing.assert_array_equal(
            part1[name].data + part2[name].data, full_dense[name].data, err_msg=name,
        )
    for col in full_table:
        np.testing.assert_array_equal(cut_table[col].data, full_table[col].data, err_msg=col)


# ---------------------------------------------------------------------------
# Denominator identities, beyond_max, headroom, primary_array, preflight
# ---------------------------------------------------------------------------

def test_denominator_identities(tmp_path):
    rng = np.random.default_rng(777)
    n_pairs = 120
    n_p = 2 * n_pairs
    n_steps = 10
    ages_steps = [1, 3, 6]

    # Assign per-pair release steps (0, 2, 4, 8 -> some never reach age 6),
    # cohorts via release_label (some pairs outside all boxes -> cohort -1),
    # and groups (0, 1, 2).
    pair_rel = rng.choice([0, 2, 4, 8], size=n_pairs)
    pair_box = rng.choice([0, 1, 2], size=n_pairs)  # 2 -> outside boxes -> no cohort
    pair_grp = rng.choice([10, 20, 30], size=n_pairs)

    lon0 = np.empty(n_p, dtype=np.float64)
    lat0 = np.empty(n_p, dtype=np.float64)
    rel = np.empty(n_p, dtype=np.int32)
    grp = np.empty(n_p, dtype=np.int32)
    ids = np.repeat(np.arange(1, n_pairs + 1, dtype=np.int64), 2)
    for p in range(n_pairs):
        a, b = 2 * p, 2 * p + 1
        rel[a] = rel[b] = int(pair_rel[p])
        grp[a] = grp[b] = int(pair_grp[p])
        base_lat = 4.0 if pair_box[p] == 0 else (6.0 if pair_box[p] == 1 else 12.0)
        lon0[a] = 5.0
        lon0[b] = 5.0 + float(rng.uniform(0.0, 0.04))
        lat0[a] = base_lat
        lat0[b] = base_lat + float(rng.uniform(0.0, 0.04))

    gfile = _write_groups_file(tmp_path / "groups.nc", np.arange(n_p), grp)

    # Build random track with beaching, outside, resuspension, and a few NaNs
    track = []
    cur_lon, cur_lat = lon0.copy(), lat0.copy()
    cur_st = np.where(rel > 0, NOT_RELEASED, ALIVE).astype(np.int32)
    for g in range(n_steps):
        cur_st = np.where((cur_st == NOT_RELEASED) & (g >= rel), ALIVE, cur_st)
        nxt_lon = cur_lon + rng.uniform(-0.02, 0.02, n_p)
        nxt_lat = cur_lat + rng.uniform(-0.02, 0.02, n_p)
        nxt_st = cur_st.copy()
        for i in range(n_p):
            if cur_st[i] == ALIVE:
                u = rng.random()
                if u < 0.05:
                    nxt_st[i] = BEACHED
                elif u < 0.09:
                    nxt_st[i] = OUTSIDE
            elif cur_st[i] == BEACHED and rng.random() < 0.3:
                nxt_st[i] = ALIVE
        # Inject a few NaN positions on alive particles so `invalid` is exercised
        if g == 2:
            alive_i = np.flatnonzero(nxt_st == ALIVE)
            if alive_i.size >= 4:
                nxt_lon[alive_i[:4]] = np.nan
        track.append((nxt_lon, nxt_lat, nxt_st))
        cur_lon, cur_lat, cur_st = nxt_lon, nxt_lat, nxt_st

    section = {
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 1.0], "lat": [3.0, 7.0, 1.0]}}},
        "labels": {"reg": {"grid": "g", "boxes": {
            "south": [3.0, 7.0, 3.0, 5.0],
            "north": [3.0, 7.0, 5.0, 7.0],
        }}},
        "cohorts": {"by": ["release_label"], "release_label": {"labels": "reg"}},
        "groups": {"file": str(gfile), "var": "group"},
        "pairs": {"max_cluster": 2},
        "quantities": {"separation": {"max": 3000.0}},
        "beyond_max": "count",
        "items": [{
            "name": "ps", "type": "pair_separation",
            "by": ["cohort", "group"],
            "ages_days": [s / 24.0 for s in ages_steps],
            "separation_bins_km": [0.0, 1.5, 3.5],
            "moments": True,
        }],
    }
    store = tmp_path / "ident.zarr"
    _hand_run(tmp_path, section, lon0, lat0, rel, ids, track, output_path=str(store))
    ds = open_statistics(str(store)).items["ps"]

    # Verify non-trivial coverage of side arrays
    assert int(ds["no_cohort"].sum()) > 0
    assert int(ds["hist_outside"].sum()) > 0
    assert int(ds["beyond"].sum()) > 0
    assert int(ds["closed"].sum()) > 0
    assert int(ds["invalid"].sum()) > 0

    for j, n_j in enumerate(ages_steps):
        reached = int(np.sum((pair_rel + n_j) <= n_steps))
        lhs_hist = (
            int(ds["hist"].isel(pair_age=j).sum())
            + int(ds["hist_outside"].isel(pair_age=j).sum())
            + int(ds["invalid"].isel(pair_age=j).sum())
            + int(ds["closed"].isel(pair_age=j).sum())
            + int(ds["no_cohort"].isel(pair_age=j))
        )
        lhs_mom = (
            int(ds["n"].isel(pair_age=j).sum())
            + int(ds["beyond"].isel(pair_age=j).sum())
            + int(ds["invalid"].isel(pair_age=j).sum())
            + int(ds["closed"].isel(pair_age=j).sum())
            + int(ds["no_cohort"].isel(pair_age=j))
        )
        assert lhs_hist == reached
        assert lhs_mom == reached
        # Per (cohort, group) cell identity
        per_hist = (
            ds["hist"].isel(pair_age=j).sum("separation")
            + ds["hist_outside"].isel(pair_age=j)
        )
        per_mom = ds["n"].isel(pair_age=j) + ds["beyond"].isel(pair_age=j)
        np.testing.assert_array_equal(per_hist.values, per_mom.values)


def test_beyond_max_modes(tmp_path):
    lon0, lat0, rel, ids, track = _three_pair_setup()
    base = {
        "pairs": {"max_cluster": 2},
        "quantities": {"separation": {"max": 2000.0}},
        "items": [{
            "name": "ps", "type": "pair_separation",
            "ages_days": [2.0 / 24.0],
            "separation_bins_km": [0.0, 1.0, 2.0, 5.0],
            "moments": True,
        }],
    }
    # refuse (default): pair B has particles 2 and 3 (d = 2222.4 m) at step 1
    with pytest.raises(ValueError, match=r"separation.*step 1.*2.*3"):
        _hand_run(tmp_path, dict(base), lon0, lat0, rel, ids, track, commit=False)

    # count at max=2000: pairs B and C are beyond, hist unchanged
    base_count2000 = dict(base, beyond_max="count")
    store0 = tmp_path / "bm_count2000.zarr"
    _hand_run(tmp_path, base_count2000, lon0, lat0, rel, ids, track, output_path=str(store0))
    ds0 = open_statistics(str(store0)).items["ps"]
    assert int(ds0["beyond"][0]) == 2
    assert int(ds0["n"][0]) == 1
    assert ds0["hist"].values[0].tolist() == [0, 1, 2]

    # count at max=2300: only pair C (2484.7 m) is beyond -> beyond == 1, n == 2, hist unchanged
    base_count = dict(base, beyond_max="count", quantities={"separation": {"max": 2300.0}})
    store = tmp_path / "bm_count.zarr"
    _hand_run(tmp_path, base_count, lon0, lat0, rel, ids, track, output_path=str(store))
    ds = open_statistics(str(store)).items["ps"]
    assert int(ds["beyond"][0]) == 1
    assert int(ds["n"][0]) == 2
    assert ds["hist"].values[0].tolist() == [0, 1, 2]


def test_headroom_of_a_cluster_of_8(tmp_path):
    def _preflight(max_cluster: int, scope_particles: int):
        section = {
            "pairs": {"max_cluster": max_cluster},
            "headroom": {"particles": scope_particles, "steps": 9000},
            "items": [{
                "name": "ps", "type": "pair_separation",
                "ages_days": [1.0 / 24.0], "moments": True,
            }],
        }
        return _pair_set(
            tmp_path, section, [0.0, 0.0], [0.0, 0.01], [0, 0], [1, 1],
            n_steps=2, preflight=True,
        )

    # max_cluster 8 passes at 2e7, refused at 6e7; max_cluster 2 passes at 6e7
    stats_ok, _ = _preflight(8, 20_000_000)
    with pytest.raises(ValueError, match=r"sum_d__d.*statistics\.quantities\.separation\.quantum >="):
        _preflight(8, 60_000_000)
    _preflight(2, 60_000_000)

    # sum_d carries quantities == ("separation",) and names the key when it overflows
    item = stats_ok._items["ps"]
    clock = StatsClock(0.0, DT, 1)
    q = resolve_quantities(parse_statistics({
        "pairs": {"max_cluster": 8},
        "items": [{"name": "ps", "type": "pair_separation", "ages_days": [1.0 / 24.0],
                   "moments": True}],
    }, tmp_path), scope_steps=9000, three_d=False)
    accs = {acc.name: acc for acc in item.accumulators_for(1, clock, 9000, q)}
    assert accs["sum_d"].quantities == ("separation",)
    with pytest.raises(ValueError, match=r"statistics\.quantities\.separation\.quantum >="):
        check_headroom(
            [("ps", accs["sum_d"])],
            run_particles=1, run_steps=1,
            scope_particles=2 * 10 ** 13, scope_steps=9000,
            quantities=q,
        )


def test_primary_array_follows_the_keys(tmp_path):
    seeds = tmp_path / "seeds.txt"
    seeds.write_text("0.0 0.0 0.0 0 1.0 1\n0.0 0.01 0.0 0 1.0 1\n", encoding="utf-8")
    case = synth.case_2d(n_time=4)

    variants = [
        ({"ages_days": [1.0 / 24.0], "separation_bins_km": [0.0, 1.0, 5.0], "moments": True}, "hist"),
        ({"ages_days": [1.0 / 24.0], "separation_bins_km": [0.0, 1.0, 5.0]}, "hist"),
        ({"ages_days": [1.0 / 24.0], "moments": True}, "n"),
    ]
    for opts, expected in variants:
        section = {
            "pairs": {"max_cluster": 2},
            "items": [{"name": "ps", "type": "pair_separation", **opts}],
        }
        stats, _ = _pair_set(
            tmp_path, section, [0.0, 0.0], [0.0, 0.01], [0, 0], [1, 1],
            n_steps=2, preflight=True,
        )
        assert stats._items["ps"].primary_array == expected
        slines = "\n".join(stats.summary_lines())
        assert "bins" in slines

        cfg = AppConfig(
            mesh=MeshConfig(type="fesom2", meshpath=""),
            data=DataConfig(inicloud=str(seeds)),
            mode=case.mode,
            numerics=NumericsConfig(dt=DT, integrator="euler", temporal_interp=True),
            time=TimeConfig(n_steps=2),
            statistics=parse_statistics(section, tmp_path),
        )
        ilines = "\n".join(info_lines(cfg, case.ds))
        assert "bins" in ilines

    # Scale-passage mode is not yet supported
    scales_section = {
        "pairs": {"max_cluster": 2},
        "items": [{"name": "ps", "type": "pair_separation", "scales_km": [1.0, 2.0]}],
    }
    with pytest.raises(NotImplementedError):
        _pair_set(tmp_path, scales_section, [0.0, 0.0], [0.0, 0.01], [0, 0], [1, 1], n_steps=2)


def test_ages_must_be_whole_steps(tmp_path):
    store = tmp_path / "bad_age.zarr"
    section = {
        "pairs": {"max_cluster": 2},
        "items": [{"name": "ps", "type": "pair_separation",
                   "ages_days": [1.5 / 24.0], "moments": True}],
    }
    with pytest.raises(ValueError, match=r"ages_days\[0\]"):
        _pair_set(
            tmp_path, section, [0.0, 0.0], [0.0, 0.01], [0, 0], [1, 1],
            n_steps=4, output_path=str(store), preflight=True,
        )
    assert not store.exists()


# ---------------------------------------------------------------------------
# Restart round-trip, table sorting, backward runs, attributes
# ---------------------------------------------------------------------------

def test_restart_round_trip_of_the_pair_state(tmp_path):
    section = {
        "pairs": {"max_cluster": 2},
        "items": [{"name": "ps", "type": "pair_separation",
                   "ages_days": [1.0 / 24.0], "moments": True}],
    }
    for tag, n_pairs in (("zero", 0), ("five", 5)):
        n_p = 4 if n_pairs == 0 else 2 * n_pairs
        ids = [0] * n_p if n_pairs == 0 else np.repeat(np.arange(1, n_pairs + 1), 2).tolist()
        lon = np.zeros(n_p)
        lat = np.arange(n_p, dtype=np.float64) * 0.01
        rel = [0] * n_p
        st0 = [ALIVE] * n_p
        st1 = list(st0)
        if n_pairs >= 2:
            st1[1] = BEACHED
            st1[3] = OUTSIDE
        stats, init, payload = _hand_run(
            tmp_path, section, lon, lat, rel, ids,
            [(lon, lat, st0), (lon, lat, st1)],
            output_path=str(tmp_path / f"{tag}.zarr"),
        )
        rfile = tmp_path / f"restart_{tag}.nc"
        end_state = init.replace(status=np.asarray(st1, dtype=init.status.dtype))
        write_restart_file(str(rfile), end_state, step_i=2, file_idx=0, statistics=payload)
        loaded = load_restart(str(rfile))
        st_in = loaded["statistics"]
        assert st_in is not None
        meta_arrs = st_in["meta"]["arrays"]["ps"]
        orig_arrs = payload["arrays"]["ps"]
        assert set(meta_arrs) == set(orig_arrs)
        for col, sa in orig_arrs.items():
            assert meta_arrs[col]["dims"] == ["pair"]
            got = st_in["arrays"]["ps"][col]
            assert got.dtype == sa.data.dtype
            assert got.shape == (n_pairs,)
            np.testing.assert_array_equal(got, sa.data)


def test_resume_without_a_state_array_is_refused(tmp_path):
    section = {
        "pairs": {"max_cluster": 2},
        "items": [{"name": "ps", "type": "pair_separation",
                   "ages_days": [1.0 / 24.0], "moments": True}],
    }
    stats, _ = _pair_set(
        tmp_path, section, [0.0, 0.0, 1.0, 1.0], [0.0, 0.01, 0.0, 0.01],
        [0, 0, 0, 0], [1, 1, 2, 2], n_steps=2,
    )
    item = stats._items["ps"]
    saved = {k: arr.data.copy() for k, arr in item.state_out().items()}

    # Missing array
    missing = dict(saved)
    missing.pop("closed_n")
    with pytest.raises(ValueError, match="closed_n"):
        item.start(stats.ctx, missing)

    # Wrong pair count
    wrong = {k: np.concatenate([v, v[:1]]) for k, v in saved.items()}
    with pytest.raises(
        ValueError,
        match=r"statistics item 'ps': the restart holds the state of 3 pairs, the cluster column gives 2",
    ):
        item.start(stats.ctx, wrong)


def test_table_is_sorted_and_global(tmp_path):
    shard_dir = tmp_path / "shard"
    shard_dir.mkdir()
    seeds = shard_dir / "seeds_001.txt"
    seeds.write_text(
        "# kelp particle_offset 100\n"
        "0.0 0.0 0.0 0 1.0 2\n"
        "0.0 0.01 0.0 0 1.0 1\n"
        "0.0 0.02 0.0 0 1.0 2\n"
        "0.0 0.03 0.0 0 1.0 1\n",
        encoding="utf-8",
    )
    np.savez(
        shard_dir / "shards_meta.npz",
        offsets=np.array([0, 100], dtype=np.int64),
        counts=np.array([100, 4], dtype=np.int64),
        first_offset=np.int64(0),
        n_total=np.int64(104),
        source="orig.txt",
        keep_pairs=np.bool_(True),
    )
    section = {
        "pairs": {"max_cluster": 2},
        "items": [{"name": "ps", "type": "pair_separation",
                   "ages_days": [1.0 / 24.0], "moments": True}],
    }
    store = tmp_path / "tbl.zarr"
    lon = [0.0, 0.0, 0.0, 0.0]
    lat = [0.0, 0.01, 0.02, 0.03]
    _hand_run(
        tmp_path, section, lon, lat, [0, 0, 0, 0], [2, 1, 2, 1],
        [(lon, lat, [ALIVE] * 4)],
        output_path=str(store), particle_offset=100,
        data=DataConfig(inicloud=str(seeds), particle_offset=100),
    )
    tbl = open_statistics(str(store)).table("ps")
    a = tbl["a"].values.tolist()
    b = tbl["b"].values.tolist()
    assert a == [100, 101] and b == [102, 103]
    assert list(zip(a, b)) == sorted(zip(a, b))
    assert tbl["last_covered_step"].dims == ("pair",)
    assert tbl["last_covered_step"].values.tolist() == [0, 0]


def test_backward_run_counts_in_the_runs_order(tmp_path):
    lon0, lat0, rel, ids, track = _three_pair_setup()
    section = {
        "pairs": {"max_cluster": 2},
        "items": [{
            "name": "ps", "type": "pair_separation",
            "ages_days": [2.0 / 24.0],
            "separation_bins_km": [0.0, 1.0, 2.0, 5.0],
            "moments": True,
        }],
    }
    s_fwd = tmp_path / "fwd.zarr"
    s_bwd = tmp_path / "bwd.zarr"
    _hand_run(tmp_path, section, lon0, lat0, rel, ids, track, direction=1, output_path=str(s_fwd))
    _hand_run(tmp_path, section, lon0, lat0, rel, ids, track, direction=-1, output_path=str(s_bwd))
    ds_f = open_statistics(str(s_fwd)).items["ps"]
    ds_b = open_statistics(str(s_bwd)).items["ps"]
    for v in ds_f.data_vars:
        np.testing.assert_array_equal(ds_f[v].values, ds_b[v].values, err_msg=v)
    assert "backward" in str(ds_b.attrs["time_order"]).lower()


def test_attributes(tmp_path):
    lon0, lat0, rel, ids, track = _three_pair_setup()
    sec_full = {
        "pairs": {"max_cluster": 2},
        "items": [{
            "name": "ps", "type": "pair_separation",
            "ages_days": [2.0 / 24.0],
            "separation_bins_km": [0.0, 1.0, 2.0, 5.0],
            "moments": True,
        }],
    }
    s1 = tmp_path / "a1.zarr"
    _hand_run(tmp_path, sec_full, lon0, lat0, rel, ids, track, output_path=str(s1))
    attrs1 = open_statistics(str(s1)).items["ps"].attrs
    assert attrs1["measure"] == "pairs"
    assert "111120" in str(attrs1["distance"])
    assert "backward" in str(attrs1["time_order"])
    assert attrs1["pair_steps"] == [2]
    assert attrs1["rounding_term"] == 100.0 ** 2 / 12.0
    assert attrs1["max_cluster"] == 2
    assert attrs1["beyond_max"] == "refuse"
    assert "separation" in attrs1["quantities"]
    assert "components" in attrs1
    assert "pairs" not in attrs1

    # Same section with 5 pairs -> identical item attributes
    s2 = tmp_path / "a2.zarr"
    lon5 = [0.0] * 10
    lat5 = [0.0, 0.01] * 5
    ids5 = [1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
    _hand_run(
        tmp_path, sec_full, lon5, lat5, [0] * 10, ids5,
        [(lon5, lat5, [ALIVE] * 10), (lon5, lat5, [ALIVE] * 10)],
        output_path=str(s2),
    )
    attrs2 = open_statistics(str(s2)).items["ps"].attrs
    assert attrs1 == attrs2

    # Bins-only item: no quantities, rounding_term, beyond_max, components
    sec_bins = {
        "pairs": {"max_cluster": 2},
        "items": [{
            "name": "ps", "type": "pair_separation",
            "ages_days": [2.0 / 24.0],
            "separation_bins_km": [0.0, 1.0, 2.0, 5.0],
        }],
    }
    s3 = tmp_path / "a3.zarr"
    _hand_run(tmp_path, sec_bins, lon0, lat0, rel, ids, track, output_path=str(s3))
    attrs3 = open_statistics(str(s3)).items["ps"].attrs
    assert attrs3["measure"] == "pairs"
    assert attrs3["pair_steps"] == [2]
    assert attrs3["max_cluster"] == 2
    assert "pairs" not in attrs3
    for absent in ("quantities", "rounding_term", "beyond_max", "components"):
        assert absent not in attrs3
