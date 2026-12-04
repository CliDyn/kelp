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
        ({"scales_km": [1.0, 2.0]}, "reached"),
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
    for absent in ("quantities", "rounding_term", "beyond_max", "components",
                   "tau_quantum_s", "scales_m"):
        assert absent not in attrs3


# ---------------------------------------------------------------------------
# FSLE scale passages, exit times and event rows
# ---------------------------------------------------------------------------

def _collect_rows(res, item: str) -> Dict[str, np.ndarray]:
    blocks = list(res.rows(item))
    if not blocks:
        return {}
    keys = list(blocks[0].keys())
    return {k: np.concatenate([b[k] for b in blocks]) for k in keys}


def _state_at(init, step_tuple):
    lon, lat, st = step_tuple
    return init.replace(
        lon=np.asarray(lon, dtype=np.float64),
        lat=np.asarray(lat, dtype=np.float64),
        status=np.asarray(st, dtype=init.status.dtype),
    )


def _meridian_track(ys: Sequence[float], statuses: Optional[Sequence[Sequence[int]]] = None):
    out = []
    for i, y in enumerate(ys):
        st = [ALIVE, ALIVE] if statuses is None else list(statuses[i])
        out.append(([0.0, 0.0], [0.0, float(y)], st))
    return out


def test_passage_rule():
    from kelp.statistics.pair_separation import passages

    s = np.array([1000.0, 2000.0, 4000.0])
    assert passages(500.0, 1000.0, 0, s).tolist() == [1.0]
    assert passages(500.0, np.nextafter(1000.0, 0.0), 0, s).size == 0
    assert passages(500.0, 4500.0, 0, s).tolist() == [0.125, 0.375, 0.875]
    assert passages(1500.0, 4500.0, 1, s).tolist() == [
        (2000.0 - 1500.0) / 3000.0, (4000.0 - 1500.0) / 3000.0,
    ]
    assert passages(2500.0, 2600.0, 1, s).tolist() == [0.0]
    assert passages(500.0, 900.0, 3, s).size == 0


def test_passages_and_exit_times(tmp_path):
    store = tmp_path / "fsle_basic.zarr"
    section = {
        "pairs": {"max_cluster": 2},
        "items": [{
            "name": "ps", "type": "pair_separation",
            "scales_km": [1.0, 2.0, 4.0, 8.0],
            "log": True,
        }],
    }
    track = _meridian_track([0.015, 0.015, 0.045, 0.045])
    _hand_run(
        tmp_path, section, [0.0, 0.0], [0.0, 0.005], [0, 0], [1, 1],
        track, output_path=str(store),
    )
    res = open_statistics(str(store))
    ds = res.items["ps"]
    assert ds["reached"].values.tolist() == [1, 1, 1, 0]
    assert ds["completed"].values.tolist() == [1, 1, 0, 0]
    assert ds["sum_tau"].values.tolist() == [6120, 2160, 0, 0]
    np.testing.assert_array_equal(ds["scale_km"].values, [1.0, 2.0, 4.0, 8.0])
    assert ds.attrs["tau_quantum_s"] == 1.0
    assert ds.attrs["scales_m"] == [1000.0, 2000.0, 4000.0, 8000.0]
    assert "pairs" not in ds.attrs

    rows = _collect_rows(res, "ps")
    tuples = list(zip(
        rows["scale"].tolist(), rows["g"].tolist(),
        rows["ordinal"].tolist(), rows["tau_valid"].tolist(),
    ))
    assert tuples == [(0, 0, 0, 0), (1, 2, 0, 1), (2, 2, 1, 1)]
    assert rows["particle"].tolist() == [0, 0, 0]
    assert rows["partner"].tolist() == [1, 1, 1]

    d005 = _sep(0.0, 0.0, 0.0, 0.005)
    d015 = _sep(0.0, 0.0, 0.0, 0.015)
    d045 = _sep(0.0, 0.0, 0.0, 0.045)
    exp_fracs = [
        (1000.0 - d005) / (d015 - d005),
        (2000.0 - d015) / (d045 - d015),
        (4000.0 - d015) / (d045 - d015),
    ]
    for got, exp in zip(rows["frac"].tolist(), exp_fracs):
        assert _bits(got) == _bits(exp)

    tbl = res.table("ps")
    assert int(tbl["k"][0]) == 3
    assert int(tbl["last_g"][0]) == 2
    assert _bits(float(tbl["last_frac"][0])) == _bits(exp_fracs[2])


def test_scale_passed_at_release_starts_no_interval(tmp_path):
    store = tmp_path / "fsle_rel.zarr"
    section = {
        "pairs": {"max_cluster": 2},
        "items": [{
            "name": "ps", "type": "pair_separation",
            "scales_km": [1.0, 2.0, 4.0, 8.0],
            "log": True,
        }],
    }
    track = _meridian_track([0.015, 0.03])
    stats, init = _pair_set(
        tmp_path, section, [0.0, 0.0], [0.0, 0.015], [0, 0], [1, 1],
        n_steps=2, output_path=str(store),
    )
    drive(stats, init, track[:1], start_step=0)
    assert int(stats._items["ps"].state_out()["k"].data[0]) == 1
    assert int(stats._items["ps"].state_out()["last_g"].data[0]) == -1
    drive(stats, _state_at(init, track[0]), track[1:], start_step=1)
    stats.commit(1)

    res = open_statistics(str(store))
    ds = res.items["ps"]
    assert ds["reached"].values.tolist() == [0, 1, 0, 0]
    assert ds["completed"].values.tolist() == [0, 0, 0, 0]
    assert ds["sum_tau"].values.tolist() == [0, 0, 0, 0]

    rows = _collect_rows(res, "ps")
    assert list(zip(
        rows["scale"].tolist(), rows["g"].tolist(),
        rows["ordinal"].tolist(), rows["tau_valid"].tolist(),
    )) == [(1, 1, 0, 0)]
    d015 = _sep(0.0, 0.0, 0.0, 0.015)
    d030 = _sep(0.0, 0.0, 0.0, 0.03)
    assert _bits(float(rows["frac"][0])) == _bits((2000.0 - d015) / (d030 - d015))


def test_release_above_every_scale(tmp_path):
    store = tmp_path / "fsle_above.zarr"
    section = {
        "pairs": {"max_cluster": 2},
        "items": [{
            "name": "ps", "type": "pair_separation",
            "scales_km": [1.0, 2.0, 4.0, 8.0],
            "log": True,
        }],
    }
    track = _meridian_track([0.2, 0.3])
    stats, init = _pair_set(
        tmp_path, section, [0.0, 0.0], [0.0, 0.09], [0, 0], [1, 1],
        n_steps=2, output_path=str(store),
    )
    drive(stats, init, track[:1], start_step=0)
    assert int(stats._items["ps"].state_out()["k"].data[0]) == 4
    drive(stats, _state_at(init, track[0]), track[1:], start_step=1)
    stats.commit(1)

    res = open_statistics(str(store))
    ds = res.items["ps"]
    for v in ("reached", "completed", "sum_tau"):
        assert ds[v].values.tolist() == [0, 0, 0, 0]
    assert list(res.rows("ps")) == []
    assert int(res.table("ps")["k"][0]) == 4
    assert int(res.table("ps")["last_g"][0]) == -1


def test_a_scale_is_reached_once(tmp_path):
    store = tmp_path / "fsle_once.zarr"
    section = {
        "pairs": {"max_cluster": 2},
        "items": [{
            "name": "ps", "type": "pair_separation",
            "scales_km": [1.0, 2.0, 4.0, 8.0],
            "log": True,
        }],
    }
    track = _meridian_track([0.015, 0.005, 0.015, 0.025])
    _hand_run(
        tmp_path, section, [0.0, 0.0], [0.0, 0.005], [0, 0], [1, 1],
        track, output_path=str(store),
    )
    res = open_statistics(str(store))
    ds = res.items["ps"]
    assert ds["reached"].values.tolist() == [1, 1, 0, 0]
    assert ds["completed"].values.tolist() == [1, 0, 0, 0]
    assert ds["sum_tau"].values.tolist() == [10440, 0, 0, 0]

    rows = _collect_rows(res, "ps")
    assert list(zip(
        rows["scale"].tolist(), rows["g"].tolist(),
        rows["ordinal"].tolist(), rows["tau_valid"].tolist(),
    )) == [(0, 0, 0, 0), (1, 3, 0, 1)]
    d005 = _sep(0.0, 0.0, 0.0, 0.005)
    d015 = _sep(0.0, 0.0, 0.0, 0.015)
    d025 = _sep(0.0, 0.0, 0.0, 0.025)
    assert _bits(float(rows["frac"][0])) == _bits((1000.0 - d005) / (d015 - d005))
    assert _bits(float(rows["frac"][1])) == _bits((2000.0 - d015) / (d025 - d015))


def test_no_passage_in_the_closing_step(tmp_path):
    store = tmp_path / "fsle_close.zarr"
    section = {
        "pairs": {"max_cluster": 2},
        "items": [{
            "name": "ps", "type": "pair_separation",
            "scales_km": [1.0, 2.0, 4.0, 8.0],
            "log": True,
        }],
    }
    track = _meridian_track(
        [0.015, 0.045],
        statuses=[[ALIVE, ALIVE], [ALIVE, BEACHED]],
    )
    _hand_run(
        tmp_path, section, [0.0, 0.0], [0.0, 0.005], [0, 0], [1, 1],
        track, output_path=str(store),
    )
    res = open_statistics(str(store))
    ds = res.items["ps"]
    assert ds["reached"].values.tolist() == [1, 0, 0, 0]
    assert ds["completed"].values.tolist() == [0, 0, 0, 0]
    rows = _collect_rows(res, "ps")
    assert list(zip(
        rows["scale"].tolist(), rows["g"].tolist(),
        rows["ordinal"].tolist(), rows["tau_valid"].tolist(),
    )) == [(0, 0, 0, 0)]
    tbl = res.table("ps")
    assert int(tbl["closed_n"][0]) == 2
    assert int(tbl["cause"][0]) == 0
    assert int(tbl["k"][0]) == 1


def test_exit_time_histogram_and_outside(tmp_path):
    store = tmp_path / "fsle_hist.zarr"
    section = {
        "pairs": {"max_cluster": 2},
        "items": [{
            "name": "ps", "type": "pair_separation",
            "scales_km": [1.0, 2.0, 4.0, 8.0],
            "tau_bins_days": [0.0, 0.05, 0.1],
        }],
    }
    # Pair 0: first scenario (tau0 = 6120 s = 0.0708 d in bin 1; tau1 = 2160 s = 0.025 d in bin 0)
    # Pair 1: reaches scale 0 at step 0 (frac ~ 0.4), reaches scale 1 at step 7 (tau ~ 0.29 d -> outside)
    lon = [0.0, 0.0, 1.0, 1.0]
    lat0 = [0.0, 0.005, 0.0, 0.005]
    ys0 = [0.015, 0.015, 0.045, 0.045, 0.045, 0.045, 0.045, 0.045]
    ys1 = [0.015, 0.015, 0.015, 0.015, 0.015, 0.015, 0.015, 0.025]
    track = [(lon, [0.0, y0, 0.0, y1], [ALIVE] * 4) for y0, y1 in zip(ys0, ys1)]
    _hand_run(
        tmp_path, section, lon, lat0, [0] * 4, [1, 1, 2, 2],
        track, output_path=str(store),
    )
    ds = open_statistics(str(store)).items["ps"]
    assert ds["hist_tau"].values.tolist() == [[0, 1], [1, 0], [0, 0], [0, 0]]
    assert ds["tau_outside"].values.tolist() == [1, 0, 0, 0]
    assert ds["completed"].values.tolist() == [2, 1, 0, 0]
    np.testing.assert_array_equal(ds["tau_lo_days"].values, [0.0, 0.05])
    np.testing.assert_array_equal(ds["tau_hi_days"].values, [0.05, 0.1])


def test_rows_are_canonical_and_ordinals_rank_by_frac(tmp_path):
    store = tmp_path / "fsle_canon.zarr"
    section = {
        "pairs": {"max_cluster": 2},
        "items": [{
            "name": "ps", "type": "pair_separation",
            "scales_km": [1.0, 2.0, 4.0, 8.0],
            "log": True,
        }],
    }
    # Pair 0 (particles 0, 1): passes scales 0, 1, 2 in step 0 (ordinals 0, 1, 2), scale 3 in step 2.
    # Pair 1 (particles 2, 3): passes scales 0, 1, 2 in step 1 (ordinals 0, 1, 2).
    lon = [0.0, 0.0, 1.0, 1.0]
    lat0 = [0.0, 0.005, 0.0, 0.005]
    track = [
        (lon, [0.0, 0.045, 0.0, 0.005], [ALIVE] * 4),  # step 0: pair 0 crosses 1, 2, 4 km
        (lon, [0.0, 0.045, 0.0, 0.045], [ALIVE] * 4),  # step 1: pair 1 crosses 1, 2, 4 km
        (lon, [0.0, 0.090, 0.0, 0.045], [ALIVE] * 4),  # step 2: pair 0 crosses 8 km
    ]
    _hand_run(
        tmp_path, section, lon, lat0, [0] * 4, [1, 1, 2, 2],
        track, output_path=str(store),
    )
    res = open_statistics(str(store))
    assert res.record["streams"]["ps"]["subkey"] == ["partner"]
    rows = _collect_rows(res, "ps")
    keys = list(zip(
        rows["particle"].tolist(), rows["partner"].tolist(),
        rows["g"].tolist(), rows["ordinal"].tolist(),
    ))
    assert keys == sorted(keys)
    assert keys == [
        (0, 1, 0, 0), (0, 1, 0, 1), (0, 1, 0, 2), (0, 1, 2, 0),
        (2, 3, 1, 0), (2, 3, 1, 1), (2, 3, 1, 2),
    ]
    assert rows["scale"].tolist() == [0, 1, 2, 3, 0, 1, 2]
    # Within each multi-scale step, fracs are strictly increasing with ordinal
    assert rows["frac"][0] < rows["frac"][1] < rows["frac"][2]
    assert rows["frac"][4] < rows["frac"][5] < rows["frac"][6]


def test_log_false_writes_no_rows(tmp_path):
    store = tmp_path / "fsle_nolog.zarr"
    section = {
        "pairs": {"max_cluster": 2},
        "items": [{
            "name": "ps", "type": "pair_separation",
            "scales_km": [1.0, 2.0, 4.0, 8.0],
            "log": False,
        }],
    }
    track = _meridian_track([0.015, 0.015, 0.045, 0.045])
    stats, _init, _payload = _hand_run(
        tmp_path, section, [0.0, 0.0], [0.0, 0.005], [0, 0], [1, 1],
        track, output_path=str(store),
    )
    assert stats._items["ps"].streams() == {}
    assert stats._items["ps"].take_stream_rows() == {}
    res = open_statistics(str(store))
    assert "ps" not in res.record.get("streams", {})
    assert res.items["ps"]["reached"].values.tolist() == [1, 1, 1, 0]
    with pytest.raises(ValueError, match="has no rows"):
        list(res.rows("ps"))


def test_pairs_without_cohort_are_counted_apart(tmp_path):
    store = tmp_path / "fsle_nocoh.zarr"
    section = {
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 1.0], "lat": [3.0, 7.0, 1.0]}}},
        "labels": {"reg": {"grid": "g", "boxes": {"box": [3.0, 7.0, 3.0, 7.0]}}},
        "cohorts": {"by": ["release_label"], "release_label": {"labels": "reg"}},
        "pairs": {"max_cluster": 2},
        "items": [{
            "name": "ps", "type": "pair_separation",
            "by": ["cohort"],
            "scales_km": [1.0, 2.0, 4.0, 8.0],
            "tau_bins_days": [0.0, 0.05, 0.1],
            "log": True,
        }],
    }
    # Pair 0 inside box (lat 4.0 -> cohort 0); Pair 1 outside box (lat 12.0 -> cohort -1).
    lon = [5.0, 5.0, 5.0, 5.0]
    lat0 = [4.0, 4.005, 12.0, 12.005]
    ys = [0.015, 0.015, 0.045, 0.045]
    track = [(lon, [4.0, 4.0 + y, 12.0, 12.0 + y], [ALIVE] * 4) for y in ys]
    _hand_run(
        tmp_path, section, lon, lat0, [0] * 4, [1, 1, 2, 2],
        track, output_path=str(store),
    )
    res = open_statistics(str(store))
    ds = res.items["ps"]
    assert ds["no_cohort_reached"].values.tolist() == [1, 1, 1, 0]
    assert ds["reached"].values[:, 0].tolist() == [1, 1, 1, 0]
    assert ds["completed"].values[:, 0].tolist() == [1, 1, 0, 0]
    assert ds["sum_tau"].values[:, 0].tolist() == [6120, 2160, 0, 0]
    assert ds["hist_tau"].values[:, :, 0].tolist() == [[0, 1], [1, 0], [0, 0], [0, 0]]
    # Both pairs (including the cohortless pair 2, 3) have their rows written
    rows = _collect_rows(res, "ps")
    assert rows["particle"].tolist() == [0, 0, 0, 2, 2, 2]
    assert rows["partner"].tolist() == [1, 1, 1, 3, 3, 3]
    assert rows["scale"].tolist() == [0, 1, 2, 0, 1, 2]
    assert rows["tau_valid"].tolist() == [0, 1, 1, 0, 1, 1]


def test_restart_round_trip_keeps_an_open_interval(tmp_path):
    section = {
        "pairs": {"max_cluster": 2},
        "items": [{
            "name": "ps", "type": "pair_separation",
            "scales_km": [1.0, 2.0, 4.0, 8.0],
            "tau_bins_days": [0.0, 0.05, 0.1],
            "log": True,
        }],
    }
    # Pair 0: first scenario (open interval after step 1: k=1, last_g=0, last_frac=frac0; crosses 2 & 4 km in step 2).
    # Pair 1: crosses 1 km in step 0, member b beached in step 1 (closed_n=2), resuspended in step 2,
    #         moves to 0.045 in step 3 (must stay closed after the cut!).
    lon = [0.0, 0.0, 1.0, 1.0]
    lat0 = [0.0, 0.005, 0.0, 0.005]
    track = [
        (lon, [0.0, 0.015, 0.0, 0.015], [ALIVE, ALIVE, ALIVE, ALIVE]),     # step 0
        (lon, [0.0, 0.015, 0.0, 0.015], [ALIVE, ALIVE, ALIVE, BEACHED]),   # step 1 (pair 1 closes)
        (lon, [0.0, 0.045, 0.0, 0.015], [ALIVE, ALIVE, ALIVE, ALIVE]),     # step 2 (pair 1 resuspended)
        (lon, [0.0, 0.045, 0.0, 0.045], [ALIVE, ALIVE, ALIVE, ALIVE]),     # step 3 (pair 1 stays closed)
    ]

    # Uncut reference
    s_uncut = tmp_path / "uncut.zarr"
    _hand_run(tmp_path, section, lon, lat0, [0] * 4, [1, 1, 2, 2], track, output_path=str(s_uncut))
    res_u = open_statistics(str(s_uncut))
    ds_u = res_u.items["ps"]
    rows_u = _collect_rows(res_u, "ps")
    tbl_u = res_u.table("ps")

    # Part 1: drive steps 0..1, write restart file, reload through load_restart
    s_p1 = tmp_path / "p1.zarr"
    stats1, init1 = _pair_set(
        tmp_path, section, lon, lat0, [0] * 4, [1, 1, 2, 2],
        n_steps=4, output_path=str(s_p1),
    )
    drive(stats1, init1, track[:2], start_step=0)
    mid_state = _state_at(init1, track[1])
    payload1 = stats1.commit(1)
    rfile = tmp_path / "restart.nc"
    write_restart_file(str(rfile), mid_state, step_i=2, file_idx=0, statistics=payload1)
    loaded = load_restart(str(rfile))
    st_in = loaded["statistics"]["arrays"]["ps"]
    assert st_in["k"].tolist() == [1, 1]
    assert st_in["last_g"].tolist() == [0, 0]
    d005 = _sep(0.0, 0.0, 0.0, 0.005)
    d015 = _sep(0.0, 0.0, 0.0, 0.015)
    assert _bits(float(st_in["last_frac"][0])) == _bits((1000.0 - d005) / (d015 - d005))
    assert st_in["closed_n"].tolist() == [-1, 2]

    # Cut drive using _cut on one set: part 1 + part 2 arrays, rows, and final table equal uncut
    stats_c, init_c = _pair_set(tmp_path, section, lon, lat0, [0] * 4, [1, 1, 2, 2], n_steps=4)
    drive(stats_c, init_c, track[:2], start_step=0)
    mid_c = _state_at(init_c, track[1])
    rows1 = stats_c._items["ps"].take_stream_rows()[None]
    part1, _saved = _cut(stats_c, "ps")
    # Restart item directly from load_restart arrays to test the serialized payload round-trip
    stats_c._items["ps"].start(stats_c.ctx, st_in)
    drive(stats_c, mid_c, track[2:], start_step=2)
    rows2 = stats_c._items["ps"].take_stream_rows()[None]
    part2 = stats_c._items["ps"].commit()
    tbl_c = stats_c._items["ps"].write_open_state()

    for name in ("reached", "completed", "sum_tau", "hist_tau", "tau_outside"):
        np.testing.assert_array_equal(
            part1[name].data + part2[name].data, ds_u[name].values, err_msg=name,
        )
    comb_rows = {k: np.concatenate([rows1[k], rows2[k]]) for k in rows1}
    order = np.lexsort((comb_rows["ordinal"], comb_rows["g"],
                        comb_rows["partner"], comb_rows["particle"]))
    for col in comb_rows:
        np.testing.assert_array_equal(comb_rows[col][order], rows_u[col], err_msg=col)
    for col in tbl_c:
        np.testing.assert_array_equal(tbl_c[col].data, tbl_u[col].values, err_msg=col)


def test_headroom_of_the_exit_time_sum(tmp_path):
    section = {
        "pairs": {"max_cluster": 6},
        "items": [{
            "name": "ps", "type": "pair_separation",
            "scales_km": [1.0, 2.0, 4.0],
            "tau_bins_days": [0.0, 1.0, 5.0],
        }],
    }
    stats, _ = _pair_set(
        tmp_path, section, [0.0, 0.0], [0.0, 0.01], [0, 0], [1, 1], n_steps=2,
    )
    item = stats._items["ps"]
    clock = StatsClock(0.0, DT, 1)
    q = resolve_quantities(parse_statistics(section, tmp_path), scope_steps=9000, three_d=False)

    accs = {acc.name: acc for acc in item.accumulators_for(1, clock, 9000, q)}
    assert set(accs) == {"reached", "completed", "sum_tau", "hist_tau", "tau_outside"}
    st = accs["sum_tau"]
    assert st.max_term == math.ceil(9000 * DT)
    assert st.step_bound == 1
    assert st.multiplicity == 3  # ceil((6 - 1) / 2)
    assert st.quantities == ()

    # Zero-step scope must clamp max_term to 1 (no Accumulator refusal)
    accs0 = {acc.name: acc for acc in item.accumulators_for(1, clock, 0, q)}
    assert accs0["sum_tau"].max_term == 1


def test_in_run_passages_equal_a_direct_reconstruction(tmp_path):
    rng = np.random.default_rng(20261205)
    n_pairs = 300
    n_p = 2 * n_pairs
    n_steps = 60
    scales_km = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
    scales_m = np.array(scales_km, dtype=np.float64) * 1000.0
    tau_bins_days = [0.0, 0.05, 0.15, 0.4, 1.0]
    tau_edges_s = np.array(tau_bins_days, dtype=np.float64) * 86400.0

    pair_rel = rng.choice([0, 0, 0, 5, 15, 70], size=n_pairs)  # 70 -> never released
    lon0 = np.empty(n_p, dtype=np.float64)
    lat0 = np.empty(n_p, dtype=np.float64)
    rel = np.empty(n_p, dtype=np.int32)
    ids = np.repeat(np.arange(1, n_pairs + 1, dtype=np.int64), 2)
    for p in range(n_pairs):
        a, b = 2 * p, 2 * p + 1
        rel[a] = rel[b] = int(pair_rel[p])
        # Mix normal longitudes and antimeridian-straddling longitudes; some start above scales
        base_lon = 179.99 if p % 5 == 0 else float(rng.uniform(-40.0, 40.0))
        base_lat = float(rng.uniform(-50.0, 50.0))
        init_d = float(rng.choice([0.001, 0.003, 0.008, 0.025, 0.18]))
        lon0[a], lat0[a] = base_lon, base_lat
        lon0[b] = ((base_lon + init_d + 180.0) % 360.0) - 180.0
        lat0[b] = base_lat + init_d * 0.5

    # Build random-walk track with occasional big jumps (multi-scale steps), beaching,
    # resuspension and losses.
    cur_lon, cur_lat = lon0.copy(), lat0.copy()
    cur_st = np.where(rel > 0, NOT_RELEASED, ALIVE).astype(np.int32)
    hist_lon = [cur_lon.copy()]
    hist_lat = [cur_lat.copy()]
    hist_st0 = []
    hist_st1 = []
    track = []
    for g in range(n_steps):
        st0 = np.where((cur_st == NOT_RELEASED) & (g >= rel), ALIVE, cur_st)
        hist_st0.append(st0.copy())
        scale_step = np.where(rng.random(n_p) < 0.08, 0.045, 0.008)
        nxt_lon = ((cur_lon + rng.normal(0.0, scale_step) + 180.0) % 360.0) - 180.0
        nxt_lat = np.clip(cur_lat + rng.normal(0.0, scale_step), -80.0, 80.0)
        nxt_st = st0.copy()
        for i in range(n_p):
            if st0[i] == ALIVE:
                u = rng.random()
                if u < 0.008:
                    nxt_st[i] = BEACHED
                elif u < 0.014:
                    nxt_st[i] = OUTSIDE
            elif st0[i] == BEACHED and rng.random() < 0.25:
                nxt_st[i] = ALIVE
        track.append((nxt_lon, nxt_lat, nxt_st))
        hist_lon.append(nxt_lon.copy())
        hist_lat.append(nxt_lat.copy())
        hist_st1.append(nxt_st.copy())
        cur_lon, cur_lat, cur_st = nxt_lon, nxt_lat, nxt_st

    section = {
        "pairs": {"max_cluster": 2},
        "items": [{
            "name": "ps", "type": "pair_separation",
            "scales_km": scales_km,
            "tau_bins_days": tau_bins_days,
            "log": True,
        }],
    }
    store = tmp_path / "recon.zarr"
    _hand_run(tmp_path, section, lon0, lat0, rel, ids, track, output_path=str(store))
    res = open_statistics(str(store))
    ds = res.items["ps"]
    rows = _collect_rows(res, "ps")
    tbl = res.table("ps")

    # Independent direct reconstruction: per pair, find active span, then per scale
    # find the first step in the active span with d1 >= scale.
    n_sc = len(scales_m)
    n_tb = len(tau_edges_s) - 1
    exp_reached = np.zeros(n_sc, dtype=np.int64)
    exp_completed = np.zeros(n_sc, dtype=np.int64)
    exp_sum_tau = np.zeros(n_sc, dtype=np.int64)
    exp_hist_tau = np.zeros((n_sc, n_tb), dtype=np.int64)
    exp_tau_out = np.zeros(n_sc, dtype=np.int64)
    exp_k = np.zeros(n_pairs, dtype=np.int16)
    exp_lg = np.full(n_pairs, -1, dtype=np.int64)
    exp_lf = np.zeros(n_pairs, dtype=np.float64)
    exp_started = np.zeros(n_pairs, dtype=np.uint8)
    exp_closed_n = np.full(n_pairs, -1, dtype=np.int64)
    exp_cause = np.full(n_pairs, -1, dtype=np.int8)
    exp_rows: List[Tuple[int, int, int, int, float, int, int]] = []
    n_rel_above = 0
    n_resusp_closed = 0

    for p in range(n_pairs):
        a, b = 2 * p, 2 * p + 1
        r = int(pair_rel[p])
        if r >= n_steps:
            continue
        exp_started[p] = 1
        d_rel = _sep(float(hist_lon[r][a]), float(hist_lat[r][a]),
                     float(hist_lon[r][b]), float(hist_lat[r][b]))
        k0 = sum(1 for sm in scales_m if sm <= d_rel)
        if k0 > 0:
            n_rel_above += 1

        # Active span [r, end_g)
        active_steps: List[Tuple[int, float, float]] = []
        closed = False
        for g in range(r, n_steps):
            if (hist_st0[g][a] == ALIVE and hist_st0[g][b] == ALIVE
                    and hist_st1[g][a] == ALIVE and hist_st1[g][b] == ALIVE):
                d0 = _sep(float(hist_lon[g][a]), float(hist_lat[g][a]),
                          float(hist_lon[g][b]), float(hist_lat[g][b]))
                d1 = _sep(float(hist_lon[g + 1][a]), float(hist_lat[g + 1][a]),
                          float(hist_lon[g + 1][b]), float(hist_lat[g + 1][b]))
                active_steps.append((g, d0, d1))
            else:
                exp_closed_n[p] = g + 1
                exp_cause[p] = 1 if (hist_st1[g][a] == OUTSIDE or hist_st1[g][b] == OUTSIDE) else 0
                closed = True
                # Track if both members become ALIVE again after closure
                for g2 in range(g + 1, n_steps):
                    if hist_st1[g2][a] == ALIVE and hist_st1[g2][b] == ALIVE:
                        n_resusp_closed += 1
                        break
                break
        del closed

        # Per scale >= k0, first step in active_steps with d1 >= scale
        passages_p: List[Tuple[int, int, float]] = []  # (scale, g, frac)
        for k in range(k0, n_sc):
            sm = float(scales_m[k])
            for g, d0, d1 in active_steps:
                if d1 >= sm:
                    frac = 0.0 if d0 >= sm else (sm - d0) / (d1 - d0)
                    passages_p.append((k, g, frac))
                    break
            else:
                break  # scales are increasing; higher scales cannot be crossed before k

        exp_k[p] = k0 + len(passages_p)
        prev_g = -1
        prev_f = 0.0
        # Assign ordinals per step g
        step_ord: Dict[int, int] = {}
        for k, g, frac in passages_p:
            exp_reached[k] += 1
            valid = prev_g >= 0
            if valid:
                tau = (float(g - prev_g) + (frac - prev_f)) * DT
                exp_completed[k - 1] += 1
                exp_sum_tau[k - 1] += int(np.rint(tau))
                tb = int(np.searchsorted(tau_edges_s, tau, side="right")) - 1
                if 0 <= tb < n_tb:
                    exp_hist_tau[k - 1, tb] += 1
                else:
                    exp_tau_out[k - 1] += 1
            ord_j = step_ord.get(g, 0)
            step_ord[g] = ord_j + 1
            exp_rows.append((a, b, k, g, frac, ord_j, 1 if valid else 0))
            prev_g, prev_f = g, frac
        exp_lg[p] = prev_g
        exp_lf[p] = prev_f

    # Verify the synthetic scenario actually exercises all corner cases
    assert n_rel_above > 0
    assert n_resusp_closed > 0
    assert int(exp_hist_tau.sum()) > 0
    assert int(exp_tau_out.sum()) > 0
    assert any(r[5] > 0 for r in exp_rows)  # multi-scale step (ordinal > 0)

    # Compare dense arrays
    np.testing.assert_array_equal(ds["reached"].values, exp_reached)
    np.testing.assert_array_equal(ds["completed"].values, exp_completed)
    np.testing.assert_array_equal(ds["sum_tau"].values, exp_sum_tau)
    np.testing.assert_array_equal(ds["hist_tau"].values, exp_hist_tau)
    np.testing.assert_array_equal(ds["tau_outside"].values, exp_tau_out)

    # Identities
    np.testing.assert_array_equal(
        ds["hist_tau"].sum("tau_bin").values + ds["tau_outside"].values,
        ds["completed"].values,
    )
    assert np.all(ds["completed"].values <= ds["reached"].values)
    assert int(ds["completed"].values[-1]) == 0

    # Compare table
    np.testing.assert_array_equal(tbl["k"].values, exp_k)
    np.testing.assert_array_equal(tbl["last_g"].values, exp_lg)
    np.testing.assert_array_equal(
        tbl["last_frac"].values.view(np.uint64), exp_lf.view(np.uint64),
    )
    np.testing.assert_array_equal(tbl["started"].values, exp_started)
    np.testing.assert_array_equal(tbl["closed_n"].values, exp_closed_n)
    np.testing.assert_array_equal(tbl["cause"].values, exp_cause)

    # Compare rows in canonical order
    exp_rows.sort(key=lambda r: (r[0], r[1], r[3], r[5]))
    assert rows["particle"].tolist() == [r[0] for r in exp_rows]
    assert rows["partner"].tolist() == [r[1] for r in exp_rows]
    assert rows["scale"].tolist() == [r[2] for r in exp_rows]
    assert rows["g"].tolist() == [r[3] for r in exp_rows]
    assert rows["ordinal"].tolist() == [r[5] for r in exp_rows]
    assert rows["tau_valid"].tolist() == [r[6] for r in exp_rows]
    exp_f_arr = np.array([r[4] for r in exp_rows], dtype=np.float64)
    np.testing.assert_array_equal(rows["frac"].view(np.uint64), exp_f_arr.view(np.uint64))


def test_release_separation_equal_to_scale_starts_no_interval(tmp_path):
    chosen_lat = None
    d0 = 0.0
    for cand in (0.015, 0.02, 0.025, 0.03, 0.035):
        cand_d = _sep(0.0, 0.0, 0.0, cand)
        if (cand_d / 1000.0) * 1000.0 == cand_d:
            chosen_lat = cand
            d0 = cand_d
            break
    assert chosen_lat is not None
    scale_eq_km = d0 / 1000.0
    assert scale_eq_km * 1000.0 == d0

    store = tmp_path / "fsle_rel_exact.zarr"
    section = {
        "pairs": {"max_cluster": 2},
        "items": [{
            "name": "ps", "type": "pair_separation",
            "scales_km": [0.5, scale_eq_km, 4.0, 8.0],
            "log": True,
        }],
    }
    track = _meridian_track([chosen_lat, 0.045])
    stats, init = _pair_set(
        tmp_path, section, [0.0, 0.0], [0.0, chosen_lat], [0, 0], [1, 1],
        n_steps=2, output_path=str(store),
    )
    drive(stats, init, track[:1], start_step=0)
    assert int(stats._items["ps"].state_out()["k"].data[0]) == 2
    assert int(stats._items["ps"].state_out()["last_g"].data[0]) == -1

    drive(stats, _state_at(init, track[0]), track[1:], start_step=1)
    stats.commit(1)

    res = open_statistics(str(store))
    ds = res.items["ps"]
    assert ds["reached"].values.tolist() == [0, 0, 1, 0]
    assert ds["completed"].values.tolist() == [0, 0, 0, 0]
    assert ds["sum_tau"].values.tolist() == [0, 0, 0, 0]

    rows = _collect_rows(res, "ps")
    assert list(zip(
        rows["scale"].tolist(), rows["g"].tolist(),
        rows["ordinal"].tolist(), rows["tau_valid"].tolist(),
    )) == [(2, 1, 0, 0)]
    d045 = _sep(0.0, 0.0, 0.0, 0.045)
    assert _bits(float(rows["frac"][0])) == _bits((4000.0 - d0) / (d045 - d0))
    tbl = res.table("ps")
    assert int(tbl["k"][0]) == 3
    assert int(tbl["last_g"][0]) == 1


def test_exit_time_on_exact_tau_bin_edge(tmp_path):
    # Pick two latitudes whose exact separations round-trip through kilometres.
    exact_lats: List[Tuple[float, float]] = []
    for cand in (0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04):
        cand_d = _sep(0.0, 0.0, 0.0, cand)
        if (cand_d / 1000.0) * 1000.0 == cand_d:
            exact_lats.append((cand, cand_d))
            if len(exact_lats) == 2:
                break
    assert len(exact_lats) == 2
    (y0, s0), (y1, s1) = exact_lats
    assert (s0 / 1000.0) * 1000.0 == s0
    assert (s1 / 1000.0) * 1000.0 == s1

    # 0.125 d = 3 * 3600 s and 0.25 d = 6 * 3600 s are exact in IEEE 754 float64.
    assert 0.125 * 86400.0 == 3.0 * DT
    assert 0.25 * 86400.0 == 6.0 * DT

    store = tmp_path / "fsle_tau_edge.zarr"
    section = {
        "pairs": {"max_cluster": 2},
        "items": [{
            "name": "ps", "type": "pair_separation",
            "scales_km": [s0 / 1000.0, s1 / 1000.0, 10.0],
            "tau_bins_days": [0.0, 0.125, 0.25],
            "log": True,
        }],
    }
    # Pair 0: hits s0 at step 0 (frac=1), s1 at step 1 (frac=1) -> tau = 3600 s (bin 0).
    # Pair 1: hits s0 at step 0 (frac=1), s1 at step 3 (frac=1) -> tau = 10800 s == 0.125 d (bin 1).
    # Pair 2: hits s0 at step 0 (frac=1), s1 at step 6 (frac=1) -> tau = 21600 s == 0.25 d (outside).
    lon = [0.0, 0.0, 1.0, 1.0, 2.0, 2.0]
    lat0 = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    ys_p0 = [y0, y1, y1, y1, y1, y1, y1]
    ys_p1 = [y0, y0, y0, y1, y1, y1, y1]
    ys_p2 = [y0, y0, y0, y0, y0, y0, y1]
    track = [
        (lon, [0.0, a, 0.0, b, 0.0, c], [ALIVE] * 6)
        for a, b, c in zip(ys_p0, ys_p1, ys_p2)
    ]
    _hand_run(
        tmp_path, section, lon, lat0, [0] * 6, [1, 1, 2, 2, 3, 3],
        track, output_path=str(store),
    )
    res = open_statistics(str(store))
    ds = res.items["ps"]
    assert ds["reached"].values.tolist() == [3, 3, 0]
    assert ds["completed"].values.tolist() == [3, 0, 0]
    assert ds["sum_tau"].values.tolist() == [3600 + 10800 + 21600, 0, 0]
    assert ds["hist_tau"].values.tolist() == [[1, 1], [0, 0], [0, 0]]
    assert ds["tau_outside"].values.tolist() == [1, 0, 0]

    rows = _collect_rows(res, "ps")
    assert np.all(rows["frac"] == 1.0)


def test_fsle_by_group_and_by_group_cohort(tmp_path):
    scales_km = [1.0, 2.0, 4.0, 8.0]
    scales_m = np.array(scales_km, dtype=np.float64) * 1000.0
    tau_bins_days = [0.0, 0.06, 0.15]
    tau_edges_s = np.array(tau_bins_days, dtype=np.float64) * 86400.0

    # 5 pairs across 3 groups [10, 20, 30] and 2 cohorts (south=0, north=1) plus 1 cohortless pair:
    # Pair 0: group 10, south -> crosses 1 km (g=0), 2 & 4 km (g=1)
    # Pair 1: group 20, south -> crosses 1 km (g=0), 2 km (g=3, tau in bin 1)
    # Pair 2: group 30, north -> crosses 1 km (g=0), 2 km (g=5, tau outside)
    # Pair 3: group 10, north -> crosses 1 km (g=0), 2 km (g=2, tau in bin 1), 4 km (g=4, tau in bin 1)
    # Pair 4: group 20, outside boxes (no cohort) -> crosses 1 km (g=0), 2 km (g=1, tau in bin 0)
    base_lats = [4.0, 4.0, 6.0, 6.0, 12.0]
    pair_groups = [10, 20, 30, 10, 20]
    pair_cohorts = [0, 0, 1, 1, -1]
    group_vals = [10, 20, 30]
    ys_per_pair = [
        [0.015, 0.045, 0.045, 0.045, 0.045, 0.045],
        [0.015, 0.015, 0.015, 0.025, 0.025, 0.025],
        [0.015, 0.015, 0.015, 0.015, 0.015, 0.025],
        [0.015, 0.015, 0.025, 0.025, 0.045, 0.045],
        [0.015, 0.025, 0.025, 0.025, 0.025, 0.025],
    ]
    n_pairs = len(base_lats)
    n_p = 2 * n_pairs
    n_steps = len(ys_per_pair[0])
    lon = [5.0] * n_p
    lat0: List[float] = []
    grp_arr: List[int] = []
    for bl, gv in zip(base_lats, pair_groups):
        lat0.extend([bl, bl + 0.005])
        grp_arr.extend([gv, gv])
    ids = np.repeat(np.arange(1, n_pairs + 1, dtype=np.int64), 2).tolist()
    rel = [0] * n_p

    track = []
    for g in range(n_steps):
        lat_g: List[float] = []
        for p, bl in enumerate(base_lats):
            lat_g.extend([bl, bl + ys_per_pair[p][g]])
        track.append((lon, lat_g, [ALIVE] * n_p))

    gfile = _write_groups_file(tmp_path / "fsle_groups.nc", np.arange(n_p), grp_arr)

    # Independent computation of every FSLE array for both by-shapes.
    n_sc = len(scales_m)
    n_tb = len(tau_edges_s) - 1
    n_g = len(group_vals)
    n_c = 2
    g_reached = np.zeros((n_sc, n_g), dtype=np.int64)
    g_completed = np.zeros((n_sc, n_g), dtype=np.int64)
    g_sum_tau = np.zeros((n_sc, n_g), dtype=np.int64)
    g_hist_tau = np.zeros((n_sc, n_tb, n_g), dtype=np.int64)
    g_tau_out = np.zeros((n_sc, n_g), dtype=np.int64)

    gc_reached = np.zeros((n_sc, n_g, n_c), dtype=np.int64)
    gc_completed = np.zeros((n_sc, n_g, n_c), dtype=np.int64)
    gc_sum_tau = np.zeros((n_sc, n_g, n_c), dtype=np.int64)
    gc_hist_tau = np.zeros((n_sc, n_tb, n_g, n_c), dtype=np.int64)
    gc_tau_out = np.zeros((n_sc, n_g, n_c), dtype=np.int64)
    gc_no_coh = np.zeros(n_sc, dtype=np.int64)

    for p in range(n_pairs):
        bl = base_lats[p]
        gi = group_vals.index(pair_groups[p])
        ci = pair_cohorts[p]
        ys = [0.005] + ys_per_pair[p]
        ds_p = [_sep(5.0, bl, 5.0, bl + y) for y in ys]
        kk = sum(1 for sm in scales_m if sm <= ds_p[0])
        lg = -1
        lf = 0.0
        for g in range(n_steps):
            d0, d1 = ds_p[g], ds_p[g + 1]
            while kk < n_sc and d1 >= scales_m[kk]:
                sm = float(scales_m[kk])
                frac = 0.0 if d0 >= sm else (sm - d0) / (d1 - d0)
                g_reached[kk, gi] += 1
                if ci < 0:
                    gc_no_coh[kk] += 1
                else:
                    gc_reached[kk, gi, ci] += 1
                if lg >= 0:
                    tau = (float(g - lg) + (frac - lf)) * DT
                    t_int = int(np.rint(tau))
                    tb = int(np.searchsorted(tau_edges_s, tau, side="right")) - 1
                    g_completed[kk - 1, gi] += 1
                    g_sum_tau[kk - 1, gi] += t_int
                    if 0 <= tb < n_tb:
                        g_hist_tau[kk - 1, tb, gi] += 1
                    else:
                        g_tau_out[kk - 1, gi] += 1
                    if ci >= 0:
                        gc_completed[kk - 1, gi, ci] += 1
                        gc_sum_tau[kk - 1, gi, ci] += t_int
                        if 0 <= tb < n_tb:
                            gc_hist_tau[kk - 1, tb, gi, ci] += 1
                        else:
                            gc_tau_out[kk - 1, gi, ci] += 1
                lg, lf = g, frac
                kk += 1

    # 1. by: [group]
    sec_g = {
        "groups": {"file": str(gfile), "var": "group"},
        "pairs": {"max_cluster": 2},
        "items": [{
            "name": "ps", "type": "pair_separation",
            "by": ["group"],
            "scales_km": scales_km,
            "tau_bins_days": tau_bins_days,
        }],
    }
    store_g = tmp_path / "fsle_by_group.zarr"
    _hand_run(tmp_path, sec_g, lon, lat0, rel, ids, track, output_path=str(store_g))
    ds_g = open_statistics(str(store_g)).items["ps"]
    assert ds_g["reached"].dims == ("scale", "group")
    assert ds_g["completed"].dims == ("scale", "group")
    assert ds_g["sum_tau"].dims == ("scale", "group")
    assert ds_g["hist_tau"].dims == ("scale", "tau_bin", "group")
    assert ds_g["tau_outside"].dims == ("scale", "group")
    assert "no_cohort_reached" not in ds_g
    assert ds_g["group"].values.tolist() == group_vals
    np.testing.assert_array_equal(ds_g["reached"].values, g_reached)
    np.testing.assert_array_equal(ds_g["completed"].values, g_completed)
    np.testing.assert_array_equal(ds_g["sum_tau"].values, g_sum_tau)
    np.testing.assert_array_equal(ds_g["hist_tau"].values, g_hist_tau)
    np.testing.assert_array_equal(ds_g["tau_outside"].values, g_tau_out)

    # 2. by: [group, cohort]
    sec_gc = {
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 1.0], "lat": [3.0, 7.0, 1.0]}}},
        "labels": {"reg": {"grid": "g", "boxes": {
            "south": [3.0, 7.0, 3.0, 5.0],
            "north": [3.0, 7.0, 5.0, 7.0],
        }}},
        "cohorts": {"by": ["release_label"], "release_label": {"labels": "reg"}},
        "groups": {"file": str(gfile), "var": "group"},
        "pairs": {"max_cluster": 2},
        "items": [{
            "name": "ps", "type": "pair_separation",
            "by": ["group", "cohort"],
            "scales_km": scales_km,
            "tau_bins_days": tau_bins_days,
        }],
    }
    store_gc = tmp_path / "fsle_by_group_cohort.zarr"
    _hand_run(tmp_path, sec_gc, lon, lat0, rel, ids, track, output_path=str(store_gc))
    ds_gc = open_statistics(str(store_gc)).items["ps"]
    assert ds_gc["reached"].dims == ("scale", "group", "cohort")
    assert ds_gc["completed"].dims == ("scale", "group", "cohort")
    assert ds_gc["sum_tau"].dims == ("scale", "group", "cohort")
    assert ds_gc["hist_tau"].dims == ("scale", "tau_bin", "group", "cohort")
    assert ds_gc["tau_outside"].dims == ("scale", "group", "cohort")
    assert ds_gc["no_cohort_reached"].dims == ("scale",)
    assert ds_gc["group"].values.tolist() == group_vals

    # Order cohort axis by release_label (south=0, north=1)
    coh_order = [ds_gc["release_label"].values.tolist().index(lbl) for lbl in (0, 1)]
    np.testing.assert_array_equal(ds_gc["reached"].isel(cohort=coh_order).values, gc_reached)
    np.testing.assert_array_equal(ds_gc["completed"].isel(cohort=coh_order).values, gc_completed)
    np.testing.assert_array_equal(ds_gc["sum_tau"].isel(cohort=coh_order).values, gc_sum_tau)
    np.testing.assert_array_equal(ds_gc["hist_tau"].isel(cohort=coh_order).values, gc_hist_tau)
    np.testing.assert_array_equal(ds_gc["tau_outside"].isel(cohort=coh_order).values, gc_tau_out)
    np.testing.assert_array_equal(ds_gc["no_cohort_reached"].values, gc_no_coh)


def test_nonfinite_separation_skipped_in_passages(tmp_path):
    from kelp.statistics.pair_separation import (
        _count_passages_kernel,
        _passages_kernel,
        passages,
    )

    scales = np.array([1000.0, 2000.0, 4000.0], dtype=np.float64)
    assert passages(math.nan, 3000.0, 0, scales).size == 0
    assert passages(500.0, math.nan, 0, scales).size == 0
    assert passages(500.0, math.inf, 0, scales).size == 0

    # Direct kernel parity: pair 0 has d0=NaN, pair 1 has d1=NaN, pair 2 is finite.
    def _run_direct(count_fn, pass_fn):
        a = np.array([0, 2, 4], dtype=np.int64)
        b = np.array([1, 3, 5], dtype=np.int64)
        code = np.array([1, 1, 1], dtype=np.int8)
        d0 = np.array([math.nan, 1500.0, 1500.0], dtype=np.float64)
        d1 = np.array([3000.0, math.nan, 2500.0], dtype=np.float64)
        tau_edges = np.array([0.0, 8640.0, 86400.0], dtype=np.float64)
        k_arr = np.array([1, 1, 1], dtype=np.int16)
        last_g = np.array([0, 0, 0], dtype=np.int64)
        last_frac = np.array([0.4, 0.4, 0.4], dtype=np.float64)
        reached = np.zeros(3, dtype=np.int64)
        completed = np.zeros(3, dtype=np.int64)
        sum_tau = np.zeros(3, dtype=np.int64)
        hist_tau = np.zeros(6, dtype=np.int64)
        tau_out = np.zeros(3, dtype=np.int64)
        e64 = np.empty(0, dtype=np.int64)
        e32 = np.empty(0, dtype=np.int32)
        n_rows = int(count_fn(code, k_arr, d0, d1, scales))
        r_p = np.empty(n_rows, dtype=np.int64)
        r_q = np.empty(n_rows, dtype=np.int64)
        r_sc = np.empty(n_rows, dtype=np.int16)
        r_g = np.empty(n_rows, dtype=np.int64)
        r_f = np.empty(n_rows, dtype=np.float64)
        r_o = np.empty(n_rows, dtype=np.int32)
        r_v = np.empty(n_rows, dtype=np.int8)
        written = int(pass_fn(
            a, b, code, d0, d1, scales, tau_edges, 2, DT, 0,
            False, e32, False, e32,
            1, 0, 0, 2, 1, 0, 0,
            k_arr, last_g, last_frac,
            reached, completed, sum_tau, hist_tau, tau_out, e64,
            True, r_p, r_q, r_sc, r_g, r_f, r_o, r_v,
        ))
        return (n_rows, written, k_arr, last_g, last_frac,
                reached, completed, sum_tau, hist_tau, tau_out,
                r_p, r_q, r_sc, r_g, r_f, r_o, r_v)

    res_jit = _run_direct(_count_passages_kernel, _passages_kernel)
    assert res_jit[0] == 1 and res_jit[1] == 1
    assert res_jit[2].tolist() == [1, 1, 2]
    assert res_jit[3].tolist() == [0, 0, 2]
    assert np.all(np.isfinite(res_jit[4]))
    assert res_jit[5].tolist() == [0, 1, 0]
    assert res_jit[6].tolist() == [1, 0, 0]
    assert res_jit[7].tolist() == [int(np.rint((2.0 + (0.5 - 0.4)) * DT)), 0, 0]
    assert res_jit[10].tolist() == [4] and res_jit[11].tolist() == [5]
    if hasattr(_passages_kernel, "py_func"):
        res_py = _run_direct(_count_passages_kernel.py_func, _passages_kernel.py_func)
        for a_val, b_val in zip(res_jit, res_py):
            if isinstance(a_val, np.ndarray):
                np.testing.assert_array_equal(a_val, b_val)
            else:
                assert a_val == b_val

    # End-to-end item drive: pair 0 has a NaN position at step 1 (d1=NaN, then step 2 d0=NaN),
    # then resumes finite positions at step 3; pair 1 stays finite throughout.
    store = tmp_path / "fsle_nan.zarr"
    section = {
        "pairs": {"max_cluster": 2},
        "items": [{
            "name": "ps", "type": "pair_separation",
            "scales_km": [1.0, 2.0, 4.0],
            "tau_bins_days": [0.0, 0.1, 1.0],
            "log": True,
        }],
    }
    lon0 = [0.0, 0.0, 1.0, 1.0]
    lat0 = [0.0, 0.005, 0.0, 0.005]
    track = [
        ([0.0, 0.0, 1.0, 1.0], [0.0, 0.015, 0.0, 0.015], [ALIVE] * 4),
        ([0.0, math.nan, 1.0, 1.0], [0.0, 0.015, 0.0, 0.015], [ALIVE] * 4),
        ([0.0, 0.0, 1.0, 1.0], [0.0, 0.030, 0.0, 0.025], [ALIVE] * 4),
        ([0.0, 0.0, 1.0, 1.0], [0.0, 0.045, 0.0, 0.025], [ALIVE] * 4),
    ]
    _hand_run(
        tmp_path, section, lon0, lat0, [0] * 4, [1, 1, 2, 2],
        track, output_path=str(store),
    )
    res = open_statistics(str(store))
    ds = res.items["ps"]
    assert ds["reached"].values.tolist() == [2, 2, 1]
    assert ds["completed"].values.tolist() == [2, 1, 0]

    d005 = _sep(0.0, 0.0, 0.0, 0.005)
    d015 = _sep(0.0, 0.0, 0.0, 0.015)
    d025 = _sep(0.0, 0.0, 0.0, 0.025)
    d030 = _sep(0.0, 0.0, 0.0, 0.030)
    d045 = _sep(0.0, 0.0, 0.0, 0.045)
    f0 = (1000.0 - d005) / (d015 - d005)
    f_p0_s2 = (4000.0 - d030) / (d045 - d030)
    f_p1_s1 = (2000.0 - d015) / (d025 - d015)
    tau_p0_01 = (3.0 + (0.0 - f0)) * DT
    tau_p0_12 = (0.0 + (f_p0_s2 - 0.0)) * DT
    tau_p1_01 = (2.0 + (f_p1_s1 - f0)) * DT
    assert ds["sum_tau"].values.tolist() == [
        int(np.rint(tau_p0_01)) + int(np.rint(tau_p1_01)),
        int(np.rint(tau_p0_12)),
        0,
    ]
    tbl = res.table("ps")
    assert tbl["k"].values.tolist() == [3, 2]
    assert tbl["last_g"].values.tolist() == [3, 2]
    assert _bits(float(tbl["last_frac"][0])) == _bits(f_p0_s2)
    assert _bits(float(tbl["last_frac"][1])) == _bits(f_p1_s1)
    rows = _collect_rows(res, "ps")
    assert list(zip(
        rows["particle"].tolist(), rows["partner"].tolist(),
        rows["scale"].tolist(), rows["g"].tolist(),
        rows["ordinal"].tolist(), rows["tau_valid"].tolist(),
    )) == [
        (0, 1, 0, 0, 0, 0),
        (0, 1, 1, 3, 0, 1),
        (0, 1, 2, 3, 1, 1),
        (2, 3, 0, 0, 0, 0),
        (2, 3, 1, 2, 0, 1),
    ]
