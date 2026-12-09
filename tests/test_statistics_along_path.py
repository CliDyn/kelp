"""Tests for the table-only ``along_path`` item (path length, extrema,
exposure with decay, surface and mixed-layer contact).

``along_path`` has no dense arrays (``primary_array = None``, ``shapes() = {}``,
``commit() = {}``) and writes one end-of-store table with a row per particle:
``path_m`` (and ``path_vertical_m`` in 3-D runs only) for ``path_length: true``,
``min_<q>``, ``max_<q>``, ``min_n_<q>``, ``max_n_<q>`` per entry of ``extrema``,
``exposure_s`` on ``(particle, region, decay)`` (with table coordinates
``region``, optional ``region_name`` and ``decay_per_day``) for ``exposure``,
and ``first_contact_n``, ``last_contact_n``, ``contact_entries``,
``steps_in_layer`` for ``surface_contact``.  Samples are taken at the release
instant (``g == r`` and pre-step ALIVE) and at every step end with post-hook
status ALIVE; ties keep the first occurrence; NaN samples and NaN limits are
skipped.
"""
from __future__ import annotations

import copy
import dataclasses
import math

import numpy as np
import pytest
import xarray as xr

from kelp.core.config import ModeConfig, NumericsConfig
from kelp.core.geometry import METERS_PER_DEG_LAT
from kelp.core.particles import ParticleStatus, make_state
from kelp.statistics.config import info_lines, parse_statistics
from kelp.statistics.grids import ang2pix_nest, wrap180
from kelp.statistics.merge import concat_statistics
from kelp.statistics.read import open_statistics
from kelp.tracking import run_single_realization, run_tracking
from kelp.writers import load_restart, write_restart_file
from tests import _stats_synth as synth
from tests import _stats_tracks as tracks

_ALIVE = int(ParticleStatus.ALIVE)
_BEACHED = int(ParticleStatus.BEACHED)
_OUTSIDE = int(ParticleStatus.OUTSIDE)
_NOT_RELEASED = int(ParticleStatus.NOT_RELEASED)


def _hand_set(tmp_path, section, init, *, three_d: bool = True, n_steps: int = 10,
              store_path=None, start_step_i: int = 0, restart=None,
              planned_steps: int | None = None):
    """Build and begin a hand-driven statistics set on a synthetic case."""
    case = synth.case_3d(n_time=4) if three_d else synth.case_2d(n_time=4)
    numerics = NumericsConfig(
        dt=3600.0, integrator="euler", temporal_interp=True,
        uv_interp="barycentric" if three_d else "leastsq",
    )
    planned = int(n_steps if planned_steps is None else planned_steps)
    stats = synth.stats_for(
        section, case, tmp_path, n_particles=init.n_particles,
        planned_steps=planned, numerics=numerics,
        output_path=None if store_path is None else str(store_path),
        start_step_i=start_step_i, restart=restart,
    )
    if restart is not None:
        stats.preflight(
            state=init, mesh=case.mesh, mode=case.mode, numerics=numerics,
            ds=case.ds, sim_time_start=float(start_step_i) * 3600.0, start_time_idx=0,
            file_times=case.file_times, n_time_total=len(case.file_times),
            on_exhausted="stop", temporal_interp=True, dt=3600.0, direction=1,
            start_step_i=start_step_i, n_steps=n_steps, particle_offset=0,
            realization_id=0,
        )
    stats.begin(
        mesh=case.mesh, state=init, mode=case.mode, numerics=numerics,
        t_g0=0.0, on_axis=True, epoch=None, dt=3600.0, direction=1,
        start_step_i=start_step_i, n_steps=n_steps, particle_offset=0,
        realization_id=0,
    )
    return stats


def _write_lonlat_field(path, lon_spec, lat_spec, data, *, var="val", dims=("lat", "lon")):
    """Write a static lon-lat field NetCDF file matching ``lon_spec`` / ``lat_spec``."""
    lon0, lon1, dlon = lon_spec
    lat0, lat1, dlat = lat_spec
    lon_c = np.arange(lon0 + 0.5 * dlon, lon1, dlon, dtype=np.float64)
    lat_c = np.arange(lat0 + 0.5 * dlat, lat1, dlat, dtype=np.float64)
    xr.Dataset(
        {var: (dims, np.asarray(data, dtype=np.float64))},
        coords={"lon": ("lon", lon_c), "lat": ("lat", lat_c)},
    ).to_netcdf(path)
    return str(path), lon_c, lat_c


def _write_healpix_field(path, nside: int, data, *, var="val"):
    """Write a static HEALPix NEST field NetCDF file of full length ``12 * nside**2``."""
    n_cells = 12 * nside * nside
    assert np.asarray(data).shape[-1] == n_cells
    dims = ("cell",) if np.asarray(data).ndim == 1 else ("field", "cell")
    xr.Dataset({var: (dims, np.asarray(data, dtype=np.float64))}).to_netcdf(path)
    return str(path)


def _segment_length(lon0: float, lat0: float, lon1: float, lat1: float) -> float:
    """Scalar tangent-plane segment length at the mean latitude."""
    c = math.cos(math.radians(0.5 * (lat0 + lat1)))
    dx = float(wrap180(lon1 - lon0)) * c * METERS_PER_DEG_LAT
    dy = (lat1 - lat0) * METERS_PER_DEG_LAT
    return math.sqrt(dx * dx + dy * dy)


# ---------------------------------------------------------------------------
# Path length
# ---------------------------------------------------------------------------

def test_straight_track_of_known_length(tmp_path):
    section = {
        "items": [{"name": "path", "type": "along_path", "path_length": True}],
    }
    init = make_state(np.array([4.0]), np.array([0.0]), z=np.array([5.0]))
    store = tmp_path / "straight.zarr"
    stats = _hand_set(tmp_path, section, init, three_d=True, n_steps=6, store_path=store)

    track = [
        ([4.01], [0.0], [_ALIVE]),
        ([4.02], [0.0], [_ALIVE]),
        ([4.03], [0.0], [_ALIVE]),
        ([4.04], [0.0], [_ALIVE]),
        ([4.05], [0.0], [_ALIVE]),
        ([4.05], [0.01], [_ALIVE]),
    ]
    zs = [[5.0], [5.0], [5.0], [5.0], [5.0], [8.0]]
    tracks.drive(stats, init, track, z=zs)
    stats.commit(5)

    res = open_statistics(str(store))
    t = res.table("path")
    assert abs(float(t["path_m"][0]) - 6 * 0.01 * 111120.0) < 1e-6
    assert float(t["path_vertical_m"][0]) == 3.0
    assert res.items["path"].attrs["measure"] == "per-particle accumulators"
    assert res.items["path"].attrs["first_last_order"] == "the run's order of steps"


def test_segment_uses_the_mean_latitude_and_the_short_way_across_180(tmp_path):
    section = {
        "items": [{"name": "path", "type": "along_path", "path_length": True}],
    }
    # Particle 0: lat 59.99 -> 60.01, dlon 0.02 (mean lat 60 deg)
    # Particle 1: lon 179.995 -> -179.995 at the equator (short way across 180)
    # Particle 2: lat 59.99 -> 60.01, lon 10.0 -> 10.12 (hypot differs from sqrt(dx*dx+dy*dy))
    init = make_state(
        np.array([10.0, 179.995, 10.0]),
        np.array([59.99, 0.0, 59.99]),
        z=np.array([5.0, 5.0, 5.0]),
    )
    store = tmp_path / "metric.zarr"
    stats = _hand_set(tmp_path, section, init, three_d=True, n_steps=1, store_path=store)

    tracks.drive(
        stats, init,
        [([10.02, -179.995, 10.12], [60.01, 0.0, 60.01], [_ALIVE, _ALIVE, _ALIVE])],
        z=[[5.0, 5.0, 5.0]],
    )
    stats.commit(0)

    t = open_statistics(str(store)).table("path")
    want0 = math.sqrt(
        (0.02 * math.cos(math.radians(60.0)) * METERS_PER_DEG_LAT) ** 2
        + (0.02 * METERS_PER_DEG_LAT) ** 2
    )
    assert abs(float(t["path_m"][0]) - want0) / want0 < 1e-9
    assert float(t["path_m"][0]) == _segment_length(10.0, 59.99, 10.02, 60.01)

    want1 = 0.01 * METERS_PER_DEG_LAT
    assert abs(float(t["path_m"][1]) - want1) / want1 < 1e-9
    assert float(t["path_m"][1]) == _segment_length(179.995, 0.0, -179.995, 0.0)

    # Exact bit comparison distinguishes sqrt(dx*dx + dy*dy) from hypot(dx, dy)
    want2 = _segment_length(10.0, 59.99, 10.12, 60.01)
    c2 = math.cos(math.radians(0.5 * (59.99 + 60.01)))
    dx2 = float(wrap180(10.12 - 10.0)) * c2 * METERS_PER_DEG_LAT
    dy2 = (60.01 - 59.99) * METERS_PER_DEG_LAT
    assert want2 != math.hypot(dx2, dy2)
    assert float(t["path_m"][2]) == want2


def test_path_counts_steps_with_pre_step_alive_that_moved(tmp_path):
    section = {
        "items": [{"name": "path", "type": "along_path", "path_length": True}],
    }
    # 4 particles:
    # 0: ALIVE -> BEACHED with movement (counts)
    # 1: ALIVE -> OUTSIDE reverted, no movement (adds 0)
    # 2: BEACHED -> BEACHED (pre BEACHED, adds 0)
    # 3: BEACHED -> ALIVE resuspension with position change (pre BEACHED, adds 0)
    init = make_state(
        np.array([4.0, 4.0, 4.0, 4.0]),
        np.array([0.0, 0.0, 0.0, 0.0]),
        z=np.array([5.0, 5.0, 5.0, 5.0]),
    ).replace(status=np.array([_ALIVE, _ALIVE, _BEACHED, _BEACHED], dtype=np.int32))

    store = tmp_path / "eligibility.zarr"
    stats = _hand_set(tmp_path, section, init, three_d=True, n_steps=2, store_path=store)

    tracks.drive(
        stats, init,
        [
            ([4.01, 4.0, 4.0, 4.02], [0.0, 0.0, 0.0, 0.0],
             [_BEACHED, _OUTSIDE, _BEACHED, _ALIVE]),
            # Step 1: particle 0 is now BEACHED (stays 0 added), particle 3 is now ALIVE and moves
            ([4.01, 4.0, 4.0, 4.03], [0.0, 0.0, 0.0, 0.0],
             [_BEACHED, _OUTSIDE, _BEACHED, _ALIVE]),
        ],
        z=[
            [7.0, 5.0, 5.0, 10.0],
            [7.0, 5.0, 5.0, 11.0],
        ],
    )
    stats.commit(1)

    t = open_statistics(str(store)).table("path")
    assert float(t["path_m"][0]) == _segment_length(4.0, 0.0, 4.01, 0.0)
    assert float(t["path_vertical_m"][0]) == 2.0
    assert float(t["path_m"][1]) == 0.0 and float(t["path_vertical_m"][1]) == 0.0
    assert float(t["path_m"][2]) == 0.0 and float(t["path_vertical_m"][2]) == 0.0
    # Particle 3 only counted step 1 (4.02 -> 4.03, dz 1.0), NOT step 0 (resuspension)
    assert float(t["path_m"][3]) == _segment_length(4.02, 0.0, 4.03, 0.0)
    assert float(t["path_vertical_m"][3]) == 1.0


# ---------------------------------------------------------------------------
# Extrema: ties, release instant, NaN, fields, sampled variables
# ---------------------------------------------------------------------------

def test_extremum_met_twice_keeps_the_first_occurrence(tmp_path):
    section = {
        "items": [{"name": "ext", "type": "along_path", "extrema": ["z"]}],
    }
    init = make_state(np.array([4.5]), np.array([4.5]), z=np.array([10.0])).replace(
        status=np.array([_NOT_RELEASED], dtype=np.int32),
        release_step=np.array([3], dtype=np.int32),
    )
    store = tmp_path / "ties.zarr"
    stats = _hand_set(tmp_path, section, init, three_d=True, n_steps=8, store_path=store)

    # Steps 0..2: not released; step 3: released with z=10 at n=3, ends at z=5 (n=4);
    # steps 4..7: step ends n=5..8 with z = 7, 5, 12, 12
    track = [([4.5], [4.5], [_NOT_RELEASED])] * 3 + [([4.5], [4.5], [_ALIVE])] * 5
    zs = [[10.0], [10.0], [10.0], [5.0], [7.0], [5.0], [12.0], [12.0]]
    tracks.drive(stats, init, track, z=zs)
    stats.commit(7)

    res = open_statistics(str(store))
    t = res.table("ext")
    assert (float(t["min_z"][0]), int(t["min_n_z"][0]),
            float(t["max_z"][0]), int(t["max_n_z"][0])) == (5.0, 4, 12.0, 7)
    assert res.items["ext"].attrs["extrema_units"]["z"] == "m"


def test_release_instant_is_a_sample(tmp_path):
    section = {
        "items": [{"name": "ext", "type": "along_path", "extrema": ["z"]}],
    }
    # Particle 0: released at step 2 with z=2, deeper afterwards -> min_z=2, min_n_z=2
    # Particle 1: released at step 2 with z=2, equals 2 at step end 3 -> tie won by release instant 2
    init = make_state(
        np.array([4.5, 4.5]), np.array([4.5, 4.5]), z=np.array([2.0, 2.0]),
    ).replace(
        status=np.array([_NOT_RELEASED, _NOT_RELEASED], dtype=np.int32),
        release_step=np.array([2, 2], dtype=np.int32),
    )
    store = tmp_path / "rel.zarr"
    stats = _hand_set(tmp_path, section, init, three_d=True, n_steps=5, store_path=store)

    track = [
        ([4.5, 4.5], [4.5, 4.5], [_NOT_RELEASED, _NOT_RELEASED]),
        ([4.5, 4.5], [4.5, 4.5], [_NOT_RELEASED, _NOT_RELEASED]),
        ([4.5, 4.5], [4.5, 4.5], [_ALIVE, _ALIVE]),
        ([4.5, 4.5], [4.5, 4.5], [_ALIVE, _ALIVE]),
        ([4.5, 4.5], [4.5, 4.5], [_ALIVE, _ALIVE]),
    ]
    zs = [
        [2.0, 2.0],
        [2.0, 2.0],
        [5.0, 2.0],
        [8.0, 4.0],
        [10.0, 6.0],
    ]
    tracks.drive(stats, init, track, z=zs)
    stats.commit(4)

    t = open_statistics(str(store)).table("ext")
    assert float(t["min_z"][0]) == 2.0 and int(t["min_n_z"][0]) == 2
    assert float(t["max_z"][0]) == 10.0 and int(t["max_n_z"][0]) == 5
    assert float(t["min_z"][1]) == 2.0 and int(t["min_n_z"][1]) == 2


def test_nan_samples_are_skipped_and_no_sample_gives_none(tmp_path):
    lon_spec = (3.0, 7.0, 1.0)
    lat_spec = (3.0, 7.0, 1.0)
    # 4 x 4 cell centres: 3.5, 4.5, 5.5, 6.5; put NaN in the east half (columns 2, 3)
    data = np.array([
        [1.0, 2.0, np.nan, np.nan],
        [3.0, 4.0, np.nan, np.nan],
        [5.0, 6.0, np.nan, np.nan],
        [7.0, 8.0, np.nan, np.nan],
    ])
    fpath, _, _ = _write_lonlat_field(tmp_path / "f.nc", lon_spec, lat_spec, data)
    section = {
        "grids": {"g": {"lonlat": {"lon": list(lon_spec), "lat": list(lat_spec)}}},
        "fields": {"f": {"grid": "g", "file": fpath, "var": "val"}},
        "items": [{"name": "ext", "type": "along_path", "extrema": ["z", "f"]}],
    }
    # Particle 0: starts in finite region (3.5, 3.5 -> f=1.0), visits NaN (6.0, 4.5), returns (3.5, 5.5 -> f=5.0)
    # Particle 1: stays in NaN region (6.0, 4.5) the entire time -> f is NaN / -1, z is finite
    # Particle 2: starts OUTSIDE and stays OUTSIDE -> never ALIVE, both z and f are NaN / -1
    init = make_state(
        np.array([3.5, 6.0, 3.5]),
        np.array([3.5, 4.5, 3.5]),
        z=np.array([4.0, 9.0, 3.0]),
    ).replace(status=np.array([_ALIVE, _ALIVE, _OUTSIDE], dtype=np.int32))
    store = tmp_path / "nan_skip.zarr"
    stats = _hand_set(tmp_path, section, init, three_d=True, n_steps=2, store_path=store)

    tracks.drive(
        stats, init,
        [
            ([6.0, 6.0, 3.5], [4.5, 4.5, 3.5], [_ALIVE, _ALIVE, _OUTSIDE]),
            ([3.5, 6.0, 3.5], [5.5, 4.5, 3.5], [_ALIVE, _ALIVE, _OUTSIDE]),
        ],
        z=[[6.0, 9.0, 3.0], [5.0, 9.0, 3.0]],
    )
    stats.commit(1)

    t = open_statistics(str(store)).table("ext")
    assert (float(t["min_f"][0]), int(t["min_n_f"][0]),
            float(t["max_f"][0]), int(t["max_n_f"][0])) == (1.0, 0, 5.0, 2)
    assert np.isnan(float(t["min_f"][1])) and np.isnan(float(t["max_f"][1]))
    assert int(t["min_n_f"][1]) == -1 and int(t["max_n_f"][1]) == -1
    assert float(t["min_z"][1]) == 9.0 and int(t["min_n_z"][1]) == 0
    for col in ("min_z", "max_z", "min_f", "max_f"):
        assert np.isnan(float(t[col][2])), col
    for col in ("min_n_z", "max_n_z", "min_n_f", "max_n_f"):
        assert int(t[col][2]) == -1, col


def test_extremum_of_a_field_is_bilinear_and_healpix_is_nearest(tmp_path):
    lon_spec = (3.0, 7.0, 1.0)
    lat_spec = (3.0, 7.0, 1.0)
    lon_c = np.arange(3.5, 7.0, 1.0, dtype=np.float64)
    lat_c = np.arange(3.5, 7.0, 1.0, dtype=np.float64)
    LON, LAT = np.meshgrid(lon_c, lat_c)
    plane = 2.0 * LON + 3.0 * LAT
    ll_path, _, _ = _write_lonlat_field(tmp_path / "ll.nc", lon_spec, lat_spec, plane)

    nside = 4
    hp_vals = np.arange(12 * nside * nside, dtype=np.float64) * 1.5 + 0.25
    hp_path = _write_healpix_field(tmp_path / "hp.nc", nside, hp_vals)

    section = {
        "grids": {
            "ll": {"lonlat": {"lon": list(lon_spec), "lat": list(lat_spec)}},
            "hp": {"healpix": nside},
        },
        "fields": {
            "f_ll": {"grid": "ll", "file": ll_path, "var": "val"},
            "f_hp": {"grid": "hp", "file": hp_path, "var": "val"},
        },
        "items": [{"name": "ext", "type": "along_path", "extrema": ["f_ll", "f_hp"]}],
    }
    # Positions strictly between lon-lat centres so bilinear differs from nearest cell
    pts = [(4.2, 4.1), (4.8, 5.3), (3.8, 3.9)]
    init = make_state(np.array([pts[0][0]]), np.array([pts[0][1]]), z=np.array([5.0]))
    store = tmp_path / "fields.zarr"
    stats = _hand_set(tmp_path, section, init, three_d=True, n_steps=2, store_path=store)

    tracks.drive(
        stats, init,
        [([pts[1][0]], [pts[1][1]], [_ALIVE]), ([pts[2][0]], [pts[2][1]], [_ALIVE])],
        z=[[5.0], [5.0]],
    )
    stats.commit(1)

    res = open_statistics(str(store))
    t = res.table("ext")
    ll_exp = [2.0 * x + 3.0 * y for x, y in pts]
    assert abs(float(t["min_f_ll"][0]) - min(ll_exp)) < 1e-12
    assert int(t["min_n_f_ll"][0]) == int(np.argmin(ll_exp))
    assert abs(float(t["max_f_ll"][0]) - max(ll_exp)) < 1e-12
    assert int(t["max_n_f_ll"][0]) == int(np.argmax(ll_exp))

    hp_pix = ang2pix_nest(nside, np.array([p[0] for p in pts]), np.array([p[1] for p in pts]))
    hp_exp = [float(hp_vals[int(p)]) for p in hp_pix]
    assert float(t["min_f_hp"][0]) == min(hp_exp)
    assert int(t["min_n_f_hp"][0]) == int(np.argmin(hp_exp))
    assert float(t["max_f_hp"][0]) == max(hp_exp)
    assert int(t["max_n_f_hp"][0]) == int(np.argmax(hp_exp))

    assert res.items["ext"].attrs["extrema_units"]["f_ll"] is None
    assert res.items["ext"].attrs["extrema_units"]["f_hp"] is None


def test_extremum_of_a_sampled_variable(tmp_path):
    case = synth.case_3d(n_time=10, scalars=True, node_velocity=True)
    numerics = NumericsConfig(
        dt=3600.0, integrator="rk2", temporal_interp=True, uv_interp="barycentric",
    )
    init = make_state(
        np.array([4.2, 5.0, 5.6]),
        np.array([4.3, 5.1, 4.8]),
        z=np.array([15.0, 35.0, 60.0]),
    )
    section = {
        "variables": ["thetao"],
        "items": [{"name": "ext", "type": "along_path", "extrema": ["thetao", "z"]}],
    }
    store = tmp_path / "var.zarr"
    dump = []
    stats = synth.stats_for(
        section, case, tmp_path, n_particles=3, planned_steps=6,
        numerics=numerics, output_path=str(store), sample_dump=dump,
    )
    n_time = int(case.ds.sizes["time"])
    stats.preflight(
        state=init, mesh=case.mesh, mode=case.mode, numerics=numerics, ds=case.ds,
        sim_time_start=None, start_time_idx=0, file_times=case.file_times,
        n_time_total=n_time, on_exhausted="stop", temporal_interp=True,
        dt=float(numerics.dt), direction=1, start_step_i=0, n_steps=6,
        particle_offset=0, realization_id=0,
    )
    run_single_realization(
        case.mesh, case.ds, case.reader, init, case.mode, numerics,
        start_time_idx=0, n_steps=6, n_time_total=n_time, on_exhausted="stop",
        temporal_interp=True, file_times=case.file_times, file_dt=case.file_dt,
        sample_vars=stats.read_vars(), stats=stats,
    )

    res = open_statistics(str(store))
    t = res.table("ext")
    assert res.items["ext"].attrs["extrema_units"]["thetao"] == "degC"
    assert res.items["ext"].attrs["extrema_units"]["z"] == "m"

    # Reconstruct per-particle (instant, value) pairs from the sampler dump
    per_p = [[], [], []]
    for rec in dump:
        if rec["quantity"] != "thetao":
            continue
        inst = int(rec["g"]) if rec["where"] == "start" else int(rec["g"]) + 1
        idxs = np.asarray(rec["index"], dtype=np.int64)
        vals = np.asarray(rec["value"], dtype=np.float64)
        for p, v in zip(idxs.tolist(), vals.tolist()):
            if not math.isnan(v):
                per_p[p].append((inst, float(v)))
    for p in range(3):
        assert len(per_p[p]) == 7            # release instant + 6 ALIVE step ends
        min_v = min(v for _, v in per_p[p])
        max_v = max(v for _, v in per_p[p])
        min_n = next(n for n, v in per_p[p] if v == min_v)
        max_n = next(n for n, v in per_p[p] if v == max_v)
        assert float(t["min_thetao"][p]) == min_v
        assert int(t["min_n_thetao"][p]) == min_n
        assert float(t["max_thetao"][p]) == max_v
        assert int(t["max_n_thetao"][p]) == max_n


def test_first_sample_nan_does_not_set_the_step(tmp_path):
    lon_spec = (3.0, 7.0, 1.0)
    lat_spec = (3.0, 7.0, 1.0)
    # NaN in the west half (columns 0, 1); finite in the east half (columns 2, 3)
    data = np.array([
        [np.nan, np.nan, 10.0, 20.0],
        [np.nan, np.nan, 12.0, 22.0],
        [np.nan, np.nan, 14.0, 24.0],
        [np.nan, np.nan, 16.0, 26.0],
    ])
    fpath, _, _ = _write_lonlat_field(tmp_path / "f_nan.nc", lon_spec, lat_spec, data)
    section = {
        "grids": {"g": {"lonlat": {"lon": list(lon_spec), "lat": list(lat_spec)}}},
        "fields": {"f": {"grid": "g", "file": fpath, "var": "val"}},
        "items": [{"name": "ext", "type": "along_path", "extrema": ["f"]}],
    }
    init = make_state(np.array([3.5]), np.array([3.5]), z=np.array([5.0]))
    store = tmp_path / "first_nan.zarr"
    stats = _hand_set(tmp_path, section, init, three_d=True, n_steps=3, store_path=store)

    # Step 0 (n=0 release and n=1 step end): still in NaN patch
    s0 = init
    s1 = s0.replace(lon=np.array([4.0]), lat=np.array([3.5]))
    stats.update(s0, s1, 0)
    stats.commit(0)
    t0 = open_statistics(str(store)).table("ext")
    assert np.isnan(float(t0["min_f"][0])) and np.isnan(float(t0["max_f"][0]))
    assert int(t0["min_n_f"][0]) == -1 and int(t0["max_n_f"][0]) == -1

    # Step 1 (n=2): moves to (5.5, 4.5) -> first finite sample = 12.0 at n=2
    s2 = s1.replace(lon=np.array([5.5]), lat=np.array([4.5]))
    stats.update(s1, s2, 1)
    # Step 2 (n=3): moves to (6.5, 5.5) -> 24.0 at n=3
    s3 = s2.replace(lon=np.array([6.5]), lat=np.array([5.5]))
    stats.update(s2, s3, 2)
    stats.commit(2)

    t = open_statistics(str(store)).table("ext")
    assert float(t["min_f"][0]) == 12.0 and int(t["min_n_f"][0]) == 2
    assert float(t["max_f"][0]) == 24.0 and int(t["max_n_f"][0]) == 3


# ---------------------------------------------------------------------------
# Refusal before output, 2-D layout, backward flow sense, never-released
# ---------------------------------------------------------------------------

def test_field_with_several_entries_is_refused_before_any_output(tmp_path):
    lon_spec = (3.0, 7.0, 1.0)
    lat_spec = (3.0, 7.0, 1.0)
    data = np.ones((3, 4, 4), dtype=np.float64)
    fpath, _, _ = _write_lonlat_field(
        tmp_path / "multi.nc", lon_spec, lat_spec, data, dims=("field", "lat", "lon"),
    )
    section = {
        "grids": {"g": {"lonlat": {"lon": list(lon_spec), "lat": list(lat_spec)}}},
        "fields": {"f": {"grid": "g", "file": fpath, "var": "val"}},
        "items": [{"name": "path", "type": "along_path", "extrema": ["f"]}],
    }
    cfg = synth.case_2d_config(tmp_path / "run", statistics=section, n_steps=3)
    traj_path = tmp_path / "run" / "out.nc"
    store_path = tmp_path / "run" / "out_stats.zarr"

    want_msg = (
        "statistics item 'path': extrema field 'f' has 3 entries; "
        "valid: a field without a field dim"
    )
    with pytest.raises(ValueError, match=want_msg):
        run_tracking(cfg)
    assert not traj_path.exists()
    assert not store_path.exists()

    with xr.open_dataset(cfg.data.ncinput) as ds:
        with pytest.raises(ValueError, match=want_msg):
            info_lines(cfg, ds)


def test_2d_run_has_no_vertical_path_column(tmp_path):
    section = {
        "items": [{"name": "path", "type": "along_path", "path_length": True}],
    }
    case = synth.case_2d(n_time=6)
    numerics = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    init = make_state(np.array([4.5, 5.0]), np.array([4.5, 5.0]))
    store = tmp_path / "twod.zarr"
    rst = tmp_path / "twod_restart.nc"
    stats = synth.stats_for(
        section, case, tmp_path, n_particles=2, planned_steps=4,
        numerics=numerics, output_path=str(store),
    )
    item = stats.item("path")
    assert item.state_bytes_for(10, three_d=False) == 80
    assert item.state_bytes_for(10, three_d=True) == 160
    assert item.state_bytes(10) == 160

    synth.run(case, init, numerics, n_steps=4, stats=stats, checkpoint_freq=2, restart_path=rst)

    # The memory estimate uses the 2-D byte count (8 B/particle, not 16)
    assert stats._memory_kw["state_bytes"]["path"] == 2 * 8

    t = open_statistics(str(store)).table("path")
    assert "path_m" in t
    assert "path_vertical_m" not in t
    assert (t["path_m"].values > 0.0).all()

    loaded = load_restart(str(rst))["statistics"]["arrays"]["path"]
    assert "path_m" in loaded
    assert "path_vertical_m" not in loaded


def test_velocity_extrema_are_flow_velocities_in_a_backward_run(tmp_path):
    case = synth.case_2d(n_time=8)
    nn = case.mesh.n_nodes
    n_t = case.ds.sizes["time"]
    ds = case.ds.assign(
        unod=(("time", "nod2"), np.full((n_t, nn), 0.3, dtype=np.float64)),
        vnod=(("time", "nod2"), np.zeros((n_t, nn), dtype=np.float64)),
    )
    case = synth.Case(
        mesh=case.mesh, ds=ds, reader=case.reader,
        mode=ModeConfig(Fdrift2D=True, Fdrift3D=False, var_u="unod", var_v="vnod", time_dir=-1.0),
        file_times=case.file_times, file_dt=case.file_dt,
    )
    numerics = NumericsConfig(
        dt=3600.0, integrator="euler", temporal_interp=True, uv_interp="barycentric",
    )
    init = make_state(np.array([5.5, 5.8]), np.array([5.0, 5.2]))
    section = {
        "items": [{"name": "vel", "type": "along_path", "extrema": ["u"]}],
    }
    store = tmp_path / "bwd.zarr"
    stats = synth.stats_for(
        section, case, tmp_path, n_particles=2, planned_steps=4,
        numerics=numerics, output_path=str(store),
    )
    synth.run(case, init, numerics, n_steps=4, direction=-1, stats=stats)

    res = open_statistics(str(store))
    t = res.table("vel")
    np.testing.assert_allclose(t["min_u"].values, 0.3, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(t["max_u"].values, 0.3, rtol=0.0, atol=1e-12)
    assert res.items["vel"].attrs["extrema_units"]["u"] == "m s-1"
    assert res.items["vel"].attrs["first_last_order"] == "the run's order of steps"


def test_never_released_particle_keeps_none_values(tmp_path):
    lon_spec = (3.0, 7.0, 1.0)
    lat_spec = (3.0, 7.0, 1.0)
    fpath, _, _ = _write_lonlat_field(tmp_path / "f.nc", lon_spec, lat_spec, np.full((4, 4), 5.0))
    section = {
        "grids": {"g": {"lonlat": {"lon": list(lon_spec), "lat": list(lat_spec)}}},
        "labels": {"regs": {"grid": "g", "boxes": {"box0": [3.0, 7.0, 3.0, 7.0]}}},
        "fields": {"f": {"grid": "g", "file": fpath, "var": "val"}},
        "items": [{
            "name": "path", "type": "along_path",
            "path_length": True,
            "extrema": ["z", "f"],
            "exposure": {"labels": "regs", "decay_per_day": [0.0, 0.5]},
            "surface_contact": {"depth": 15.0},
        }],
    }
    init = make_state(
        np.array([4.5, 4.5]), np.array([4.5, 4.5]), z=np.array([10.0, 10.0]),
    ).replace(
        status=np.array([_ALIVE, _NOT_RELEASED], dtype=np.int32),
        release_step=np.array([0, 100], dtype=np.int32),
    )
    store = tmp_path / "never.zarr"
    stats = _hand_set(tmp_path, section, init, three_d=True, n_steps=5, store_path=store)

    track = [([4.5 + 0.02 * (k + 1), 4.5], [4.5, 4.5], [_ALIVE, _NOT_RELEASED]) for k in range(5)]
    zs = [[10.0 + k + 1.0, 10.0] for k in range(5)]
    tracks.drive(stats, init, track, z=zs)
    stats.commit(4)

    t = open_statistics(str(store)).table("path")
    assert float(t["path_m"][1]) == 0.0
    assert float(t["path_vertical_m"][1]) == 0.0
    for col in ("min_z", "max_z", "min_f", "max_f"):
        assert np.isnan(float(t[col][1])), col
    for col in ("min_n_z", "max_n_z", "min_n_f", "max_n_f"):
        assert int(t[col][1]) == -1, col
    np.testing.assert_array_equal(t["exposure_s"][1].values, np.zeros((1, 2), dtype=np.float64))
    assert [int(t[c][1]) for c in (
        "first_contact_n", "last_contact_n", "contact_entries", "steps_in_layer"
    )] == [-1, -1, 0, 0]


# ---------------------------------------------------------------------------
# Reproducibility across threads, batches, leg cuts, merges and restarts
# ---------------------------------------------------------------------------

def test_values_do_not_depend_on_threads_or_batch(tmp_path):
    import numba

    lon_spec = (3.0, 7.0, 1.0)
    lat_spec = (3.0, 7.0, 1.0)
    lon_c = np.arange(3.5, 7.0, 1.0, dtype=np.float64)
    lat_c = np.arange(3.5, 7.0, 1.0, dtype=np.float64)
    LON, LAT = np.meshgrid(lon_c, lat_c)
    fpath, _, _ = _write_lonlat_field(tmp_path / "f.nc", lon_spec, lat_spec, 1.7 * LON - 0.9 * LAT)
    section = {
        "grids": {"g": {"lonlat": {"lon": list(lon_spec), "lat": list(lat_spec)}}},
        "labels": {"regs": {"grid": "g", "boxes": {
            "west": [3.0, 5.0, 3.0, 7.0],
            "east": [5.0, 7.0, 3.0, 7.0],
        }}},
        "fields": {"f": {"grid": "g", "file": fpath, "var": "val"}},
        "items": [{
            "name": "path", "type": "along_path",
            "path_length": True,
            "extrema": ["z", "f"],
            "exposure": {"labels": "regs", "decay_per_day": [0.0, 0.3, 1.2]},
            "surface_contact": {"depth": 35.0},
        }],
    }

    rng = np.random.default_rng(42)
    n_steps = 8
    n_sel = 7
    n_big = 1000
    lon_big = rng.uniform(3.6, 6.4, (n_steps + 1, n_big))
    lat_big = rng.uniform(3.6, 6.4, (n_steps + 1, n_big))
    z_big = rng.uniform(1.0, 80.0, (n_steps + 1, n_big))
    # Place the 7 tracked particles at scattered indices inside the 1000-particle batch
    pick = np.array([0, 3, 17, 128, 511, 777, 999], dtype=np.int64)
    cols = ("path_m", "path_vertical_m", "min_z", "max_z", "min_n_z", "max_n_z",
            "min_f", "max_f", "min_n_f", "max_n_f", "exposure_s",
            "first_contact_n", "last_contact_n", "contact_entries", "steps_in_layer")

    def _run_batch(indices, tag):
        idx = np.asarray(indices, dtype=np.int64)
        init = make_state(lon_big[0, idx].copy(), lat_big[0, idx].copy(), z=z_big[0, idx].copy())
        st_path = tmp_path / f"b_{tag}.zarr"
        st = _hand_set(tmp_path, section, init, three_d=True, n_steps=n_steps, store_path=st_path)
        track = [(lon_big[k + 1, idx], lat_big[k + 1, idx],
                  np.full(idx.size, _ALIVE, dtype=np.int32)) for k in range(n_steps)]
        zs = [z_big[k + 1, idx] for k in range(n_steps)]
        tracks.drive(st, init, track, z=zs)
        st.commit(n_steps - 1)
        return open_statistics(str(st_path)).table("path")

    before = numba.get_num_threads()
    many = min(8, numba.config.NUMBA_NUM_THREADS)
    try:
        numba.set_num_threads(1)
        t_alone = [_run_batch([p], f"alone_{k}") for k, p in enumerate(pick)]
        t_7_1 = _run_batch(pick, "b7_t1")
        t_1000_1 = _run_batch(np.arange(n_big), "b1000_t1")
        numba.set_num_threads(many)
        t_7_m = _run_batch(pick, f"b7_t{many}")
        t_1000_m = _run_batch(np.arange(n_big), f"b1000_t{many}")
    finally:
        numba.set_num_threads(before)

    for col in cols:
        ref = t_7_1[col].values
        alone = np.concatenate([tb[col].values for tb in t_alone])
        assert alone.tobytes() == ref.tobytes(), f"alone vs 7 ({col})"
        assert t_7_m[col].values.tobytes() == ref.tobytes(), f"7 ({many}T) vs 7 (1T) ({col})"
        assert t_1000_1[col].values[pick].tobytes() == ref.tobytes(), f"1000 (1T) vs 7 ({col})"
        assert t_1000_m[col].values[pick].tobytes() == ref.tobytes(), f"1000 ({many}T) vs 7 ({col})"


def test_release_instant_sample_is_taken_once_across_a_leg_cut(tmp_path):
    section = {
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 1.0], "lat": [3.0, 7.0, 1.0]}}},
        "labels": {"regs": {"grid": "g", "boxes": {"all": [3.0, 7.0, 3.0, 7.0]}}},
        "items": [{
            "name": "path", "type": "along_path",
            "path_length": True,
            "extrema": ["z"],
            "exposure": {"labels": "regs", "decay_per_day": [0.0, 0.5]},
            "surface_contact": {"depth": 5.0},
        }],
    }
    # 4 particles:
    # 0: released at step 5 with z=2.0 (extreme + contact at release), then z=10..14 at n=6..10
    # 1: released at step 7 (in leg 2) with z=1.0 (extreme + contact at release), then z=8..10 at n=8..10
    # 2: released at step 0 with z=10.0, beaches at step 5 with z=0.5 (post BEACHED: not sampled),
    #    stays BEACHED for steps 6..9
    # 3: released at step 0 with z=10.0, enters contact at n=5 (z=3.0) and stays in contact across
    #    both leg cuts (n=5, 6, 7), then leaves (z=12.0) -> single contact episode (entries=1)
    n_steps = 10
    init = make_state(
        np.array([4.0, 4.2, 4.4, 4.6]),
        np.array([4.0, 4.0, 4.0, 4.0]),
        z=np.array([2.0, 1.0, 10.0, 10.0]),
    ).replace(
        status=np.array([_NOT_RELEASED, _NOT_RELEASED, _ALIVE, _ALIVE], dtype=np.int32),
        release_step=np.array([5, 7, 0, 0], dtype=np.int32),
    )

    track = []
    zs = []
    for g in range(n_steps):
        lon = [
            4.0 + (0.01 * (g - 4) if g >= 5 else 0.0),
            4.2 + (0.01 * (g - 6) if g >= 7 else 0.0),
            4.4 + 0.01 * min(g + 1, 6),
            4.6 + 0.01 * (g + 1),
        ]
        lat = [4.0, 4.0, 4.0, 4.0]
        st = [
            _ALIVE if g >= 5 else _NOT_RELEASED,
            _ALIVE if g >= 7 else _NOT_RELEASED,
            _ALIVE if g < 5 else _BEACHED,
            _ALIVE,
        ]
        z_step = [
            10.0 + (g - 5) if g >= 5 else 2.0,
            8.0 + (g - 7) if g >= 7 else 1.0,
            10.0 if g < 5 else 0.5,
            3.0 if 4 <= g <= 6 else 12.0,
        ]
        track.append((lon, lat, st))
        zs.append(z_step)

    # Uncut run
    s_full = tmp_path / "full.zarr"
    st_full = _hand_set(tmp_path, section, init, three_d=True, n_steps=n_steps, store_path=s_full)
    tracks.drive(st_full, init, track, z=zs)
    st_full.commit(n_steps - 1)
    want = open_statistics(str(s_full)).table("path")

    # Sanity check on the uncut run itself
    assert float(want["min_z"][0]) == 2.0 and int(want["min_n_z"][0]) == 5
    assert float(want["min_z"][1]) == 1.0 and int(want["min_n_z"][1]) == 7
    assert float(want["min_z"][2]) == 10.0 and int(want["min_n_z"][2]) == 0
    assert [int(want[c][0]) for c in (
        "first_contact_n", "last_contact_n", "contact_entries", "steps_in_layer"
    )] == [5, 5, 1, 0]
    assert [int(want[c][1]) for c in (
        "first_contact_n", "last_contact_n", "contact_entries", "steps_in_layer"
    )] == [7, 7, 1, 0]
    assert [int(want[c][2]) for c in (
        "first_contact_n", "last_contact_n", "contact_entries", "steps_in_layer"
    )] == [-1, -1, 0, 0]
    assert [int(want[c][3]) for c in (
        "first_contact_n", "last_contact_n", "contact_entries", "steps_in_layer"
    )] == [5, 7, 1, 3]

    cols = ("path_m", "path_vertical_m", "min_z", "max_z", "min_n_z", "max_n_z",
            "exposure_s", "first_contact_n", "last_contact_n",
            "contact_entries", "steps_in_layer")

    # Legs cut at 5 (leg 2 starts at r=5) and cut at 6 (leg 2 starts at r+1=6)
    for cut in (5, 6):
        s1 = tmp_path / f"leg1_c{cut}.zarr"
        s2 = tmp_path / f"leg2_c{cut}.zarr"
        sm = tmp_path / f"merged_c{cut}.zarr"
        rst_path = tmp_path / f"rst_c{cut}.nc"

        st1 = _hand_set(tmp_path, section, init, three_d=True, n_steps=cut,
                        planned_steps=n_steps, store_path=s1)
        tracks.drive(st1, init, track[:cut], z=zs[:cut], start_step=0)
        payload = st1.commit(cut - 1)
        state_at_cut = init.replace(
            lon=np.asarray(track[cut - 1][0], dtype=np.float64),
            lat=np.asarray(track[cut - 1][1], dtype=np.float64),
            z=np.asarray(zs[cut - 1], dtype=np.float64),
            status=np.asarray(track[cut - 1][2], dtype=init.status.dtype),
        )
        write_restart_file(str(rst_path), state_at_cut, step_i=cut - 1, file_idx=0,
                           statistics=payload)
        loaded = load_restart(str(rst_path))["statistics"]

        st2 = _hand_set(tmp_path, section, state_at_cut, three_d=True, n_steps=n_steps - cut,
                        planned_steps=n_steps, store_path=s2, start_step_i=cut, restart=loaded)
        tracks.drive(st2, state_at_cut, track[cut:], z=zs[cut:], start_step=cut)
        st2.commit(n_steps - 1)

        concat_statistics([str(s1), str(s2)], str(sm), kind="legs")
        got = open_statistics(str(sm)).table("path")
        for col in cols:
            assert got[col].values.tobytes() == want[col].values.tobytes(), f"cut={cut} {col}"


def test_table_only_item_through_commit_merges_and_open(tmp_path):
    section = {
        "items": [{"name": "path", "type": "along_path", "path_length": True, "extrema": ["z"]}],
    }
    case = synth.case_3d(n_time=14, calendar="proleptic_gregorian")
    numerics = NumericsConfig(
        dt=3600.0, integrator="euler", temporal_interp=True, uv_interp="barycentric",
    )
    # 4 particles: particle 3 is never released (release_step 100 -> -1 must stay -1 on jobs rebase)
    init = make_state(
        np.array([4.4, 4.6, 4.8, 5.0]),
        np.array([4.5, 4.7, 4.9, 5.1]),
        z=np.array([15.0, 25.0, 35.0, 45.0]),
    ).replace(
        status=np.array([_ALIVE, _ALIVE, _ALIVE, _NOT_RELEASED], dtype=np.int32),
        release_step=np.array([0, 0, 0, 100], dtype=np.int32),
    )

    # Single run (table-only section: no dense items at all)
    s_full = tmp_path / "full.zarr"
    st_full = synth.stats_for(section, case, tmp_path, n_particles=4, planned_steps=6,
                              numerics=numerics, output_path=str(s_full))
    synth.run(case, init, numerics, n_steps=6, stats=st_full)

    res_full = open_statistics(str(s_full))
    t_full = res_full.table("path")
    assert set(t_full.data_vars) >= {
        "path_m", "path_vertical_m", "min_z", "max_z", "min_n_z", "max_n_z", "last_covered_step",
    }
    np.testing.assert_array_equal(t_full["last_covered_step"].values, np.full(4, 5, dtype=np.int64))
    assert int(t_full["min_n_z"][3]) == -1 and int(t_full["max_n_z"][3]) == -1
    assert (t_full["min_n_z"].values[:3] >= 0).all()

    cols = ("path_m", "path_vertical_m", "min_z", "max_z", "min_n_z", "max_n_z")

    # --kind legs
    s_l1, s_l2, s_lm = tmp_path / "l1.zarr", tmp_path / "l2.zarr", tmp_path / "lm.zarr"
    rst = tmp_path / "leg_rst.nc"
    st_l1 = synth.stats_for(section, case, tmp_path, n_particles=4, planned_steps=6,
                            numerics=numerics, output_path=str(s_l1))
    synth.run(case, init, numerics, n_steps=3, stats=st_l1, checkpoint_freq=3, restart_path=rst)
    r1 = load_restart(str(rst))
    st_l2 = synth.stats_for(section, case, tmp_path, n_particles=4, planned_steps=6,
                            numerics=numerics, output_path=str(s_l2), start_step_i=3,
                            restart=r1["statistics"])
    synth.run(case, r1["state"], numerics, n_steps=3, stats=st_l2, start_step_i=3,
              sim_time_start=3.0 * numerics.dt)
    concat_statistics([str(s_l1), str(s_l2)], str(s_lm), kind="legs")
    t_legs = open_statistics(str(s_lm)).table("path")
    for col in cols:
        assert t_legs[col].values.tobytes() == t_full[col].values.tobytes(), f"legs {col}"
    np.testing.assert_array_equal(t_legs["last_covered_step"].values, np.full(4, 5, dtype=np.int64))

    # --kind shards (2 shards of 2 particles each)
    s_sh0, s_sh1, s_shm = tmp_path / "sh0.zarr", tmp_path / "sh1.zarr", tmp_path / "shm.zarr"
    for offset, sub, sp in ((0, init.subset(np.array([0, 1])), s_sh0),
                            (2, init.subset(np.array([2, 3])), s_sh1)):
        st_sh = synth.stats_for(section, case, tmp_path, n_particles=2, planned_steps=6,
                                numerics=numerics, output_path=str(sp), particle_offset=offset)
        st_sh.expected_particles = (0, 4)
        synth.run(case, sub, numerics, n_steps=6, stats=st_sh, particle_offset=offset)
    concat_statistics([str(s_sh0), str(s_sh1)], str(s_shm), kind="shards", expected_particles=4)
    t_shards = open_statistics(str(s_shm)).table("path")
    for col in cols:
        assert t_shards[col].values.tobytes() == t_full[col].values.tobytes(), f"shards {col}"

    # --kind jobs (job 0 starts at t=0, job 1 starts 4 hours later -> rebase = 4)
    sec_j0 = copy.deepcopy(section)
    sec_j0["job"] = 0
    sec_j0["headroom"] = {"particles": 100, "steps": 100}
    sec_j1 = copy.deepcopy(section)
    sec_j1["job"] = 1
    sec_j1["headroom"] = {"particles": 100, "steps": 100}
    s_j0, s_j1, s_jm = tmp_path / "j0.zarr", tmp_path / "j1.zarr", tmp_path / "jm.zarr"
    st_j0 = synth.stats_for(sec_j0, case, tmp_path, n_particles=4, planned_steps=6,
                            numerics=numerics, output_path=str(s_j0))
    synth.run(case, init, numerics, n_steps=6, stats=st_j0)
    st_j1 = synth.stats_for(sec_j1, case, tmp_path, n_particles=4, planned_steps=6,
                            numerics=numerics, output_path=str(s_j1))
    synth.run(case, init, numerics, n_steps=6, stats=st_j1, sim_time_start=4.0 * 3600.0)

    t_j0 = open_statistics(str(s_j0)).table("path")
    t_j1 = open_statistics(str(s_j1)).table("path")
    concat_statistics([str(s_j0), str(s_j1)], str(s_jm), kind="jobs")
    t_jobs = open_statistics(str(s_jm)).table("path")

    np.testing.assert_array_equal(t_jobs["job"].values, np.array([0, 0, 0, 0, 1, 1, 1, 1]))
    np.testing.assert_array_equal(
        t_jobs["last_covered_step"].values, np.array([5, 5, 5, 5, 9, 9, 9, 9]),
    )
    # Float columns concatenated, never added
    for col in ("path_m", "path_vertical_m", "min_z", "max_z"):
        want_cat = np.concatenate([t_j0[col].values, t_j1[col].values])
        assert t_jobs[col].values.tobytes() == want_cat.tobytes(), f"jobs {col}"
    # Step columns rebased by +4 for job 1 where >= 0, while -1 stays -1
    for col in ("min_n_z", "max_n_z"):
        v0 = t_j0[col].values
        v1 = t_j1[col].values
        v1_rebased = np.where(v1 >= 0, v1 + 4, v1)
        np.testing.assert_array_equal(t_jobs[col].values, np.concatenate([v0, v1_rebased]))
        assert int(t_jobs[col].values[7]) == -1


def test_restart_round_trip_and_resume_without_a_column_is_refused(tmp_path):
    section = {
        "items": [{"name": "path", "type": "along_path", "path_length": True, "extrema": ["z"]}],
    }
    init = make_state(np.array([4.0, 4.5]), np.array([4.0, 4.5]), z=np.array([10.0, 20.0]))
    track = [
        ([4.02, 4.52], [4.0, 4.5], [_ALIVE, _ALIVE]),
        ([4.04, 4.54], [4.0, 4.5], [_ALIVE, _ALIVE]),
        ([4.06, 4.56], [4.0, 4.5], [_ALIVE, _ALIVE]),
        ([4.08, 4.58], [4.0, 4.5], [_ALIVE, _ALIVE]),
    ]
    zs = [[8.0, 22.0], [12.0, 18.0], [15.0, 25.0], [9.0, 19.0]]

    # Uncut reference
    s_ref = tmp_path / "ref.zarr"
    st_ref = _hand_set(tmp_path, section, init, three_d=True, n_steps=4, store_path=s_ref)
    tracks.drive(st_ref, init, track, z=zs)
    st_ref.commit(3)
    want = open_statistics(str(s_ref)).table("path")

    # Leg 1 -> write_restart_file -> load_restart -> Leg 2
    s1, s2 = tmp_path / "r1.zarr", tmp_path / "r2.zarr"
    rst_path = tmp_path / "rst.nc"
    st1 = _hand_set(tmp_path, section, init, three_d=True, n_steps=2, planned_steps=4,
                    store_path=s1)
    tracks.drive(st1, init, track[:2], z=zs[:2], start_step=0)
    payload = st1.commit(1)
    mid_state = init.replace(
        lon=np.asarray(track[1][0], dtype=np.float64),
        lat=np.asarray(track[1][1], dtype=np.float64),
        z=np.asarray(zs[1], dtype=np.float64),
    )
    write_restart_file(str(rst_path), mid_state, step_i=1, file_idx=0, statistics=payload)
    loaded = load_restart(str(rst_path))["statistics"]

    st2 = _hand_set(tmp_path, section, mid_state, three_d=True, n_steps=2, planned_steps=4,
                    store_path=s2, start_step_i=2, restart=loaded)
    tracks.drive(st2, mid_state, track[2:], z=zs[2:], start_step=2)
    st2.commit(3)
    got = open_statistics(str(s2)).table("path")
    for col in ("path_m", "path_vertical_m", "min_z", "max_z", "min_n_z", "max_n_z"):
        assert got[col].values.tobytes() == want[col].values.tobytes(), col

    # Missing column in restart state is refused by name
    for drop_col in ("path_m", "min_n_z"):
        broken = copy.deepcopy(loaded)
        del broken["arrays"]["path"][drop_col]
        with pytest.raises(ValueError, match=f"path.*{drop_col}"):
            _hand_set(tmp_path, section, mid_state, three_d=True, n_steps=2, planned_steps=4,
                      store_path=tmp_path / f"bad_{drop_col}.zarr", start_step_i=2,
                      restart=broken)

    # Wrong shape in restart state is refused
    bad_shape = copy.deepcopy(loaded)
    bad_shape["arrays"]["path"]["path_m"] = np.zeros(5, dtype=np.float64)
    with pytest.raises(ValueError, match="path.*path_m.*shape"):
        _hand_set(tmp_path, section, mid_state, three_d=True, n_steps=2, planned_steps=4,
                  store_path=tmp_path / "bad_shape.zarr", start_step_i=2, restart=bad_shape)


# ---------------------------------------------------------------------------
# Exposure with decay
# ---------------------------------------------------------------------------

def _write_two_layer_labels(path, lon_spec, lat_spec, data, *, var="lab"):
    """Write a two-layer integer label NetCDF file on a lon-lat grid."""
    lon0, lon1, dlon = lon_spec
    lat0, lat1, dlat = lat_spec
    lon_c = np.arange(lon0 + 0.5 * dlon, lon1, dlon, dtype=np.float64)
    lat_c = np.arange(lat0 + 0.5 * dlat, lat1, dlat, dtype=np.float64)
    xr.Dataset(
        {var: (("layer", "lat", "lon"), np.asarray(data, dtype=np.int32))},
        coords={"lon": ("lon", lon_c), "lat": ("lat", lat_c)},
    ).to_netcdf(path)
    return str(path)


def test_exposure_without_decay_is_the_time_inside(tmp_path):
    case = synth.case_3d(n_time=10, node_velocity=True)
    numerics = NumericsConfig(
        dt=3600.0, integrator="rk2", temporal_interp=True, uv_interp="barycentric",
    )
    boxes = {
        "west": [3.5, 4.7, 3.5, 6.5],
        "mid": [4.7, 5.4, 3.5, 6.5],
        "east": [5.4, 6.5, 3.5, 6.5],
    }
    section = {
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.25], "lat": [3.0, 7.0, 0.25]}}},
        "labels": {"regs": {"grid": "g", "boxes": boxes}},
        "items": [
            {"name": "cnt", "type": "counts", "labels": "regs", "by": ["label"]},
            {
                "name": "exp", "type": "along_path",
                "exposure": {"labels": "regs", "decay_per_day": [0.0]},
            },
        ],
    }
    init = make_state(
        np.array([4.0, 4.6, 5.1, 5.7, 3.2]),
        np.array([4.5, 5.0, 5.2, 4.8, 4.5]),
        z=np.array([15.0, 25.0, 35.0, 45.0, 20.0]),
    )
    store = tmp_path / "exp_nodecay.zarr"
    stats = synth.stats_for(
        section, case, tmp_path, n_particles=5, planned_steps=6,
        numerics=numerics, output_path=str(store),
    )
    item = stats.item("exp")
    assert item.state_bytes_for(5, three_d=True) == 5 * 8 * 3 * 1
    assert item.state_bytes_for(5, three_d=False) == 5 * 8 * 3 * 1
    synth.run(case, init, numerics, n_steps=6, stats=stats)

    res = open_statistics(str(store))
    t = res.table("exp")
    counts = res.items["cnt"]
    np.testing.assert_array_equal(
        t["exposure_s"].isel(decay=0).sum("particle").values / 3600.0,
        counts["count"].isel(layer=0).values,
    )
    np.testing.assert_array_equal(t["region"].values, np.array([0, 1, 2], dtype=np.int32))
    np.testing.assert_array_equal(t["region_name"].values, np.array(["west", "mid", "east"]))
    np.testing.assert_array_equal(t["decay_per_day"].values, np.array([0.0], dtype=np.float64))


def test_exposure_with_decay_uses_the_age_at_the_step_end(tmp_path):
    # One particle released at step 3 (so release instant is inside box 0 at n=3,
    # which must add nothing), then inside box 0 ONLY at step ends of age 17
    # (n=20) and 24 (n=27) steps; dt = 3600 s, decays [0.0, 0.5] per day.
    section = {
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 1.0], "lat": [3.0, 7.0, 1.0]}}},
        "labels": {"regs": {"grid": "g", "boxes": {"box0": [4.0, 5.0, 4.0, 5.0]}}},
        "items": [{
            "name": "exp", "type": "along_path",
            "exposure": {"labels": "regs", "decay_per_day": [0.0, 0.5]},
        }],
    }
    rel_step = 3
    n_steps = 28
    init = make_state(np.array([4.5]), np.array([4.5]), z=np.array([10.0])).replace(
        status=np.array([_NOT_RELEASED], dtype=np.int32),
        release_step=np.array([rel_step], dtype=np.int32),
    )
    store = tmp_path / "exp_decay.zarr"
    stats = _hand_set(tmp_path, section, init, three_d=True, n_steps=n_steps, store_path=store)

    track = []
    zs = []
    for g in range(n_steps):
        if g < rel_step:
            track.append(([4.5], [4.5], [_NOT_RELEASED]))
        else:
            age_end = (g + 1) - rel_step
            lon_end = 4.5 if age_end in (17, 24) else 5.5
            track.append(([lon_end], [4.5], [_ALIVE]))
        zs.append([10.0])
    tracks.drive(stats, init, track, z=zs)
    stats.commit(n_steps - 1)

    t = open_statistics(str(store)).table("exp")
    want = (
        math.exp(-(0.5 * (17.0 * 3600.0 / 86400.0))) * 3600.0
        + math.exp(-(0.5 * (24.0 * 3600.0 / 86400.0))) * 3600.0
    )
    assert float(t["exposure_s"][0, 0, 1]) == want == 4709.839167556284
    assert float(t["exposure_s"][0, 0, 0]) == 7200.0
    # Verify that the two age product forms differ in the last bits at age 17
    alt = (
        math.exp(-(0.5 * (17.0 * (3600.0 / 86400.0)))) * 3600.0
        + math.exp(-(0.5 * (24.0 * (3600.0 / 86400.0)))) * 3600.0
    )
    assert alt != want


def test_exposure_uses_the_configured_layer(tmp_path):
    lon_spec = (3.0, 7.0, 1.0)
    lat_spec = (3.0, 7.0, 1.0)
    # 2 layers on a 4 x 4 grid; layer 0 puts west half = 0, east half = 1,
    # while layer 1 puts south half = 1, north half = 0 (distinct counts).
    layer0 = np.array([
        [0, 0, 1, 1],
        [0, 0, 1, 1],
        [0, 0, 1, 1],
        [0, 0, 1, 1],
    ], dtype=np.int32)
    layer1 = np.array([
        [1, 1, 1, 1],
        [1, 1, 1, 1],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
    ], dtype=np.int32)
    lpath = _write_two_layer_labels(
        tmp_path / "labels2.nc", lon_spec, lat_spec, np.stack([layer0, layer1], axis=0),
    )

    section = {
        "grids": {"g": {"lonlat": {"lon": list(lon_spec), "lat": list(lat_spec)}}},
        "labels": {"regs": {"grid": "g", "file": lpath, "var": "lab"}},
        "items": [
            {"name": "cnt", "type": "counts", "labels": "regs", "by": ["label"]},
            {
                "name": "exp", "type": "along_path",
                "exposure": {"labels": "regs", "layer": 1, "decay_per_day": [0.0]},
            },
        ],
    }
    # Particles stay in the southwest quadrant (lon 3.5..4.5, lat 3.5..4.5):
    # layer 0 -> all in label 0; layer 1 -> all in label 1.
    init = make_state(np.array([3.5, 4.2]), np.array([3.5, 4.1]), z=np.array([10.0, 10.0]))
    store = tmp_path / "exp_layer.zarr"
    stats = _hand_set(tmp_path, section, init, three_d=True, n_steps=4, store_path=store)

    track = [([3.6 + 0.05 * k, 4.3 + 0.05 * k], [3.6, 4.2], [_ALIVE, _ALIVE]) for k in range(4)]
    zs = [[10.0, 10.0] for _ in range(4)]
    tracks.drive(stats, init, track, z=zs)
    stats.commit(3)

    res = open_statistics(str(store))
    t = res.table("exp")
    cnt = res.items["cnt"]["count"]
    got = t["exposure_s"].isel(decay=0).sum("particle").values / 3600.0
    np.testing.assert_array_equal(got, cnt.isel(layer=1).values)
    assert not np.array_equal(got, cnt.isel(layer=0).values)
    assert "region_name" not in t

    # Omitted or out-of-range layer on multi-layer labels is refused before any output
    for bad_exp in (
        {"labels": "regs", "decay_per_day": [0.0]},
        {"labels": "regs", "layer": 2, "decay_per_day": [0.0]},
    ):
        bad_sec = {
            "grids": {"g": {"lonlat": {"lon": list(lon_spec), "lat": list(lat_spec)}}},
            "labels": {"regs": {"grid": "g", "file": lpath, "var": "lab"}},
            "items": [{"name": "exp", "type": "along_path", "exposure": bad_exp}],
        }
        cfg = synth.case_2d_config(tmp_path / f"bad_{bad_exp.get('layer')}",
                                   statistics=bad_sec, n_steps=2)
        with pytest.raises(ValueError, match="exposure\\.layer"):
            run_tracking(cfg)
        assert not (tmp_path / f"bad_{bad_exp.get('layer')}" / "out.nc").exists()
        with xr.open_dataset(cfg.data.ncinput) as ds:
            with pytest.raises(ValueError, match="exposure\\.layer"):
                info_lines(cfg, ds)


def test_checkpoint_with_named_regions(tmp_path):
    case = synth.case_3d(n_time=10, node_velocity=True)
    numerics = NumericsConfig(
        dt=3600.0, integrator="euler", temporal_interp=True, uv_interp="barycentric",
    )
    boxes = {
        "alpha": [3.5, 4.9, 3.5, 6.5],
        "beta": [4.9, 6.5, 3.5, 6.5],
    }
    section = {
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.25], "lat": [3.0, 7.0, 0.25]}}},
        "labels": {"regs": {"grid": "g", "boxes": boxes}},
        "items": [{
            "name": "exp", "type": "along_path",
            "exposure": {"labels": "regs", "decay_per_day": [0.0, 0.5]},
        }],
    }
    init = make_state(
        np.array([4.3, 4.8, 5.2]),
        np.array([4.5, 5.0, 4.7]),
        z=np.array([15.0, 25.0, 35.0]),
    )

    # Uncut reference
    s_full = tmp_path / "full.zarr"
    st_full = synth.stats_for(
        section, case, tmp_path, n_particles=3, planned_steps=6,
        numerics=numerics, output_path=str(s_full),
    )
    synth.run(case, init, numerics, n_steps=6, stats=st_full)
    t_full = open_statistics(str(s_full)).table("exp")
    assert "region_name" in t_full
    np.testing.assert_array_equal(t_full["region_name"].values, np.array(["alpha", "beta"]))

    # Leg 1 with checkpoint_freq > 0 -> restart file -> Leg 2 -> merge
    s_l1, s_l2, s_lm = tmp_path / "l1.zarr", tmp_path / "l2.zarr", tmp_path / "lm.zarr"
    rst = tmp_path / "named_rst.nc"
    st_l1 = synth.stats_for(
        section, case, tmp_path, n_particles=3, planned_steps=6,
        numerics=numerics, output_path=str(s_l1),
    )
    synth.run(case, init, numerics, n_steps=3, stats=st_l1, checkpoint_freq=3, restart_path=rst)
    r1 = load_restart(str(rst))
    arrs = r1["statistics"]["arrays"]["exp"]
    assert "exposure_s" in arrs
    assert "region_name" not in arrs
    assert "region" not in arrs
    assert "decay_per_day" not in arrs

    st_l2 = synth.stats_for(
        section, case, tmp_path, n_particles=3, planned_steps=6,
        numerics=numerics, output_path=str(s_l2), start_step_i=3,
        restart=r1["statistics"],
    )
    synth.run(case, r1["state"], numerics, n_steps=3, stats=st_l2, start_step_i=3,
              sim_time_start=3.0 * numerics.dt)
    concat_statistics([str(s_l1), str(s_l2)], str(s_lm), kind="legs")

    t_merged = open_statistics(str(s_lm)).table("exp")
    assert t_merged["exposure_s"].values.tobytes() == t_full["exposure_s"].values.tobytes()
    np.testing.assert_array_equal(t_merged["region"].values, t_full["region"].values)
    np.testing.assert_array_equal(t_merged["region_name"].values, t_full["region_name"].values)
    np.testing.assert_array_equal(t_merged["decay_per_day"].values, t_full["decay_per_day"].values)


def test_beached_and_outside_particles_are_in_no_region(tmp_path):
    section = {
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 1.0], "lat": [3.0, 7.0, 1.0]}}},
        "labels": {"regs": {"grid": "g", "boxes": {"box0": [3.0, 7.0, 3.0, 7.0]}}},
        "items": [{
            "name": "exp", "type": "along_path",
            "exposure": {"labels": "regs", "decay_per_day": [0.0]},
        }],
    }
    # 0: ALIVE at n=1, BEACHED at n=2, 3 (still inside box coordinates) -> 3600 s
    # 1: ALIVE at n=1, OUTSIDE at n=2, 3 (still inside box coordinates) -> 3600 s
    # 2: BEACHED at start and throughout -> 0 s
    init = make_state(
        np.array([4.5, 4.5, 4.5]),
        np.array([4.5, 4.5, 4.5]),
        z=np.array([10.0, 10.0, 10.0]),
    ).replace(status=np.array([_ALIVE, _ALIVE, _BEACHED], dtype=np.int32))
    store = tmp_path / "exp_ended.zarr"
    stats = _hand_set(tmp_path, section, init, three_d=True, n_steps=3, store_path=store)

    track = [
        ([4.5, 4.5, 4.5], [4.5, 4.5, 4.5], [_ALIVE, _ALIVE, _BEACHED]),
        ([4.5, 4.5, 4.5], [4.5, 4.5, 4.5], [_BEACHED, _OUTSIDE, _BEACHED]),
        ([4.5, 4.5, 4.5], [4.5, 4.5, 4.5], [_BEACHED, _OUTSIDE, _BEACHED]),
    ]
    zs = [[10.0, 10.0, 10.0]] * 3
    tracks.drive(stats, init, track, z=zs)
    stats.commit(2)

    t = open_statistics(str(store)).table("exp")
    np.testing.assert_array_equal(
        t["exposure_s"].values[:, 0, 0], np.array([3600.0, 3600.0, 0.0]),
    )


# ---------------------------------------------------------------------------
# Surface and mixed-layer contact
# ---------------------------------------------------------------------------

def test_contact_at_the_release_instant(tmp_path):
    section = {
        "items": [{"name": "sc", "type": "along_path", "surface_contact": {"depth": 10.0}}],
    }
    # Release step 2; z at release instant and after steps: 5 | 5, 15, 10, 10, 30
    init = make_state(np.array([4.5]), np.array([4.5]), z=np.array([5.0])).replace(
        status=np.array([_NOT_RELEASED], dtype=np.int32),
        release_step=np.array([2], dtype=np.int32),
    )
    store = tmp_path / "sc_rel.zarr"
    stats = _hand_set(tmp_path, section, init, three_d=True, n_steps=7, store_path=store)
    assert stats.item("sc").state_bytes_for(10, three_d=True) == 280
    assert stats.item("sc").sample_needs() == (frozenset(), False)

    track = [([4.5], [4.5], [_NOT_RELEASED])] * 2 + [([4.5], [4.5], [_ALIVE])] * 5
    zs = [[5.0], [5.0], [5.0], [15.0], [10.0], [10.0], [30.0]]
    tracks.drive(stats, init, track, z=zs)
    stats.commit(6)

    res = open_statistics(str(store))
    t = res.table("sc")
    assert [int(t[c][0]) for c in (
        "first_contact_n", "last_contact_n", "contact_entries", "steps_in_layer"
    )] == [2, 6, 2, 3]
    assert res.items["sc"].attrs["contact_depth_m"] == 10.0
    assert "contact_variable" not in res.items["sc"].attrs


def test_contact_at_the_release_instant_of_step_0_counts_one_entry(tmp_path):
    section = {
        "items": [{"name": "sc", "type": "along_path", "surface_contact": {"depth": 10.0}}],
    }
    # Particle 0: released at step 0 with z=5, leaves layer at n=1 (z=20) -> [0, 0, 1, 0]
    # Particle 1: released at step 0 with z=5, stays in layer at n=1 (z=5) -> [0, 1, 1, 1]
    init = make_state(
        np.array([4.5, 4.5]), np.array([4.5, 4.5]), z=np.array([5.0, 5.0]),
    )
    store = tmp_path / "sc_step0.zarr"
    stats = _hand_set(tmp_path, section, init, three_d=True, n_steps=2, store_path=store)

    track = [
        ([4.5, 4.5], [4.5, 4.5], [_ALIVE, _ALIVE]),
        ([4.5, 4.5], [4.5, 4.5], [_ALIVE, _ALIVE]),
    ]
    zs = [[20.0, 5.0], [20.0, 20.0]]
    tracks.drive(stats, init, track, z=zs)
    stats.commit(1)

    t = open_statistics(str(store)).table("sc")
    assert [int(t[c][0]) for c in (
        "first_contact_n", "last_contact_n", "contact_entries", "steps_in_layer"
    )] == [0, 0, 1, 0]
    assert [int(t[c][1]) for c in (
        "first_contact_n", "last_contact_n", "contact_entries", "steps_in_layer"
    )] == [0, 1, 1, 1]


def test_contact_exactly_at_the_limit_counts(tmp_path):
    section = {
        "items": [{"name": "sc", "type": "along_path", "surface_contact": {"depth": 10.0}}],
    }
    # Particle 0: z=20 at release, hits z=10.0 exactly at n=1, then z=20 at n=2 -> [1, 1, 1, 1]
    # Particle 1: z=10.0 exactly at release, z=20 at n=1 and n=2 -> [0, 0, 1, 0]
    init = make_state(
        np.array([4.5, 4.5]), np.array([4.5, 4.5]), z=np.array([20.0, 10.0]),
    )
    store = tmp_path / "sc_exact.zarr"
    stats = _hand_set(tmp_path, section, init, three_d=True, n_steps=2, store_path=store)

    track = [
        ([4.5, 4.5], [4.5, 4.5], [_ALIVE, _ALIVE]),
        ([4.5, 4.5], [4.5, 4.5], [_ALIVE, _ALIVE]),
    ]
    zs = [[10.0, 20.0], [20.0, 20.0]]
    tracks.drive(stats, init, track, z=zs)
    stats.commit(1)

    t = open_statistics(str(store)).table("sc")
    assert [int(t[c][0]) for c in (
        "first_contact_n", "last_contact_n", "contact_entries", "steps_in_layer"
    )] == [1, 1, 1, 1]
    assert [int(t[c][1]) for c in (
        "first_contact_n", "last_contact_n", "contact_entries", "steps_in_layer"
    )] == [0, 0, 1, 0]


def test_beaching_ends_an_episode_and_resuspension_inside_begins_one(tmp_path):
    section = {
        "items": [{"name": "sc", "type": "along_path", "surface_contact": {"depth": 10.0}}],
    }
    # Particle 0: deep n=0..4, in contact at n=5, BEACHED at n=6, 7 (z=5), ALIVE in contact at n=8
    #             -> first=5, last=8, contact_entries=2, steps_in_layer=2
    # Particle 1: deep n=0..4, in contact at n=5, BEACHED at n=6 (z=5), ALIVE in contact at n=7, 8
    #             -> first=5, last=8, contact_entries=2, steps_in_layer=3
    init = make_state(
        np.array([4.5, 4.5]), np.array([4.5, 4.5]), z=np.array([20.0, 20.0]),
    )
    store = tmp_path / "sc_beach.zarr"
    stats = _hand_set(tmp_path, section, init, three_d=True, n_steps=8, store_path=store)

    # g=0..7 -> step ends n=1..8
    track = [
        ([4.5, 4.5], [4.5, 4.5], [_ALIVE, _ALIVE]),       # n=1
        ([4.5, 4.5], [4.5, 4.5], [_ALIVE, _ALIVE]),       # n=2
        ([4.5, 4.5], [4.5, 4.5], [_ALIVE, _ALIVE]),       # n=3
        ([4.5, 4.5], [4.5, 4.5], [_ALIVE, _ALIVE]),       # n=4
        ([4.5, 4.5], [4.5, 4.5], [_ALIVE, _ALIVE]),       # n=5 (in contact)
        ([4.5, 4.5], [4.5, 4.5], [_BEACHED, _BEACHED]),   # n=6 (beached at z=5)
        ([4.5, 4.5], [4.5, 4.5], [_BEACHED, _ALIVE]),     # n=7 (p0 beached, p1 resuspended)
        ([4.5, 4.5], [4.5, 4.5], [_ALIVE, _ALIVE]),       # n=8 (p0 resuspended, p1 in contact)
    ]
    zs = [
        [20.0, 20.0],
        [20.0, 20.0],
        [20.0, 20.0],
        [20.0, 20.0],
        [5.0, 5.0],
        [5.0, 5.0],
        [5.0, 5.0],
        [5.0, 5.0],
    ]
    tracks.drive(stats, init, track, z=zs)
    stats.commit(7)

    t = open_statistics(str(store)).table("sc")
    assert [int(t[c][0]) for c in (
        "first_contact_n", "last_contact_n", "contact_entries", "steps_in_layer"
    )] == [5, 8, 2, 2]
    assert [int(t[c][1]) for c in (
        "first_contact_n", "last_contact_n", "contact_entries", "steps_in_layer"
    )] == [5, 8, 2, 3]


def test_mixed_layer_from_a_variable(tmp_path):
    case = synth.case_3d(n_time=10, scalars=True, node_velocity=True)
    numerics = NumericsConfig(
        dt=3600.0, integrator="rk2", temporal_interp=True, uv_interp="barycentric",
        output_freq=1,
    )
    # thetao ~ 10 + 0.5*(lat - 5) - 0.01*z + 2e-5*t (~9.5..11.0); place particles
    # below, near and above the threshold so contact transitions occur.
    init = make_state(
        np.array([4.2, 4.6, 5.0, 5.4]),
        np.array([4.3, 4.8, 5.2, 5.5]),
        z=np.array([7.0, 10.1, 10.4, 25.0]),
    )
    section = {
        "variables": ["thetao"],
        "items": [{"name": "sc", "type": "along_path", "surface_contact": {"mld": "thetao"}}],
    }
    store = tmp_path / "sc_mld.zarr"
    dump = []
    stats = synth.stats_for(
        section, case, tmp_path, n_particles=4, planned_steps=6,
        numerics=numerics, output_path=str(store), sample_dump=dump,
    )
    assert stats.item("sc").sample_needs() == (frozenset({"thetao"}), True)
    n_time = int(case.ds.sizes["time"])
    stats.preflight(
        state=init, mesh=case.mesh, mode=case.mode, numerics=numerics, ds=case.ds,
        sim_time_start=None, start_time_idx=0, file_times=case.file_times,
        n_time_total=n_time, on_exhausted="stop", temporal_interp=True,
        dt=float(numerics.dt), direction=1, start_step_i=0, n_steps=6,
        particle_offset=0, realization_id=0,
    )
    rec = run_single_realization(
        case.mesh, case.ds, case.reader, init, case.mode, numerics,
        start_time_idx=0, n_steps=6, n_time_total=n_time, on_exhausted="stop",
        temporal_interp=True, file_times=case.file_times, file_dt=case.file_dt,
        sample_vars=stats.read_vars(), stats=stats,
    )

    res = open_statistics(str(store))
    t = res.table("sc")
    assert res.items["sc"].attrs["contact_variable"] == "thetao"
    assert "contact_depth_m" not in res.items["sc"].attrs

    # Independent reconstruction from the initial/recorded depths and the sampler dump
    z_at = [init.z] + list(rec.zs)
    assert len(z_at) == 7
    mld_at = [{} for _ in range(4)]
    for entry in dump:
        if entry["quantity"] != "thetao":
            continue
        inst = int(entry["g"]) if entry["where"] == "start" else int(entry["g"]) + 1
        for p, v in zip(np.asarray(entry["index"], dtype=np.int64).tolist(),
                        np.asarray(entry["value"], dtype=np.float64).tolist()):
            mld_at[p][inst] = float(v)

    # Confirm the case actually exercises both contact and non-contact
    saw_in, saw_out = False, False
    for p in range(4):
        assert len(mld_at[p]) == 7          # release instant + 6 ALIVE step ends
        first_n, last_n, entries, steps = -1, -1, 0, 0
        for inst in sorted(mld_at[p]):
            z_p = float(z_at[inst][p])
            lim = mld_at[p][inst]
            if not math.isnan(lim) and z_p <= lim:
                saw_in = True
                if last_n < 0 or last_n != inst - 1:
                    entries += 1
                if first_n < 0:
                    first_n = inst
                last_n = inst
                if inst > 0:
                    steps += 1
            else:
                saw_out = True
        assert [int(t[c][p]) for c in (
            "first_contact_n", "last_contact_n", "contact_entries", "steps_in_layer"
        )] == [first_n, last_n, entries, steps], f"particle {p}"
    assert saw_in and saw_out


def test_nan_limit_is_no_contact(tmp_path):
    case = synth.case_3d(n_time=8, scalars=True, node_velocity=True)
    # Put NaN in thetao on the west half (lon < 5.0) and a finite limit (20.0) on the east half
    lon = np.asarray(case.mesh.nodes_lon)
    arr = np.full_like(case.ds["thetao"].values, 20.0, dtype=np.float64)
    arr[:, :, lon < 5.0] = np.nan
    ds = case.ds.assign(thetao=(case.ds["thetao"].dims, arr, {"units": "m"}))
    case = dataclasses.replace(case, ds=ds)

    numerics = NumericsConfig(
        dt=3600.0, integrator="euler", temporal_interp=True, uv_interp="barycentric",
    )
    # Particle 0 stays in the west half (lon=3.6, NaN limit) at z=1.0 -> no contact
    # Particle 1 starts at lon=5.6 (east half, limit=20.0) at z=5.0 -> in contact every instant
    init = make_state(
        np.array([3.6, 5.6]), np.array([4.5, 4.5]), z=np.array([1.0, 5.0]),
    )
    section = {
        "variables": ["thetao"],
        "items": [{"name": "sc", "type": "along_path", "surface_contact": {"mld": "thetao"}}],
    }
    store = tmp_path / "sc_nan.zarr"
    stats = synth.stats_for(
        section, case, tmp_path, n_particles=2, planned_steps=4,
        numerics=numerics, output_path=str(store),
    )
    n_time = int(case.ds.sizes["time"])
    stats.preflight(
        state=init, mesh=case.mesh, mode=case.mode, numerics=numerics, ds=case.ds,
        sim_time_start=None, start_time_idx=0, file_times=case.file_times,
        n_time_total=n_time, on_exhausted="stop", temporal_interp=True,
        dt=float(numerics.dt), direction=1, start_step_i=0, n_steps=4,
        particle_offset=0, realization_id=0,
    )
    run_single_realization(
        case.mesh, case.ds, case.reader, init, case.mode, numerics,
        start_time_idx=0, n_steps=4, n_time_total=n_time, on_exhausted="stop",
        temporal_interp=True, file_times=case.file_times, file_dt=case.file_dt,
        sample_vars=stats.read_vars(), stats=stats,
    )

    t = open_statistics(str(store)).table("sc")
    assert [int(t[c][0]) for c in (
        "first_contact_n", "last_contact_n", "contact_entries", "steps_in_layer"
    )] == [-1, -1, 0, 0]
    assert [int(t[c][1]) for c in (
        "first_contact_n", "last_contact_n", "contact_entries", "steps_in_layer"
    )] == [0, 4, 1, 4]


def test_surface_contact_needs_3d_and_the_variable_in_the_read_set(tmp_path):
    # 1. surface_contact in a 2-D run is refused before any output
    sec_2d = {
        "items": [{"name": "sc", "type": "along_path", "surface_contact": {"depth": 10.0}}],
    }
    cfg_2d = synth.case_2d_config(tmp_path / "run_2d", statistics=sec_2d, n_steps=3)
    with pytest.raises(ValueError, match="surface_contact.*3-D"):
        run_tracking(cfg_2d)
    assert not (tmp_path / "run_2d" / "out.nc").exists()
    assert not (tmp_path / "run_2d" / "out_stats.zarr").exists()
    with xr.open_dataset(cfg_2d.data.ncinput) as ds:
        with pytest.raises(ValueError, match="surface_contact.*3-D"):
            info_lines(cfg_2d, ds)

    # 2. mld variable not listed in statistics.variables is refused by the parser
    sec_no_var = {
        "items": [{"name": "sc", "type": "along_path", "surface_contact": {"mld": "mld_var"}}],
    }
    with pytest.raises(ValueError, match="surface_contact\\.mld.*statistics\\.variables"):
        parse_statistics(sec_no_var, str(tmp_path))

    # 3. mld variable is in stats.read_vars() and stats.sample_needs(); missing from ds fails
    case = synth.case_3d(n_time=6, scalars=False)
    numerics = NumericsConfig(
        dt=3600.0, integrator="euler", temporal_interp=True, uv_interp="barycentric",
    )
    sec_missing_ds = {
        "variables": ["mld_var"],
        "items": [{"name": "sc", "type": "along_path", "surface_contact": {"mld": "mld_var"}}],
    }
    init = make_state(np.array([4.5]), np.array([4.5]), z=np.array([10.0]))
    store = tmp_path / "missing_ds.zarr"
    stats = synth.stats_for(
        sec_missing_ds, case, tmp_path, n_particles=1, planned_steps=3,
        numerics=numerics, output_path=str(store),
    )
    assert stats.read_vars() == ["mld_var"]
    assert stats.sample_needs == frozenset({"mld_var"})
    assert stats.needs_start is True
    n_time = int(case.ds.sizes["time"])
    with pytest.raises((KeyError, ValueError), match="mld_var"):
        run_single_realization(
            case.mesh, case.ds, case.reader, init, case.mode, numerics,
            start_time_idx=0, n_steps=3, n_time_total=n_time, on_exhausted="stop",
            temporal_interp=True, file_times=case.file_times, file_dt=case.file_dt,
            sample_vars=stats.read_vars(), stats=stats,
        )


def test_backward_run_keeps_the_runs_order(tmp_path):
    case = synth.case_3d(n_time=10, node_velocity=True)
    # Both particles start inside the layer and stay in it; the contact kernel
    # itself is direction-free (tested on transitions in the forward runs), so
    # this run pins the run's order of steps and the backward decay with |dt|.
    case = dataclasses.replace(
        case,
        mode=dataclasses.replace(case.mode, time_dir=-1.0),
    )
    numerics = NumericsConfig(
        dt=3600.0, integrator="euler", temporal_interp=True, uv_interp="barycentric",
    )
    section = {
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 1.0], "lat": [3.0, 7.0, 1.0]}}},
        "labels": {"regs": {"grid": "g", "boxes": {"box0": [3.0, 7.0, 3.0, 7.0]}}},
        "items": [{
            "name": "bwd", "type": "along_path",
            "exposure": {"labels": "regs", "decay_per_day": [0.0, 0.5]},
            "surface_contact": {"depth": 15.0},
        }],
    }
    init = make_state(
        np.array([5.5, 5.5]), np.array([5.0, 5.2]), z=np.array([5.0, 10.0]),
    )
    store = tmp_path / "bwd_contact.zarr"
    stats = synth.stats_for(
        section, case, tmp_path, n_particles=2, planned_steps=5,
        numerics=numerics, output_path=str(store),
    )
    synth.run(case, init, numerics, n_steps=5, direction=-1, stats=stats)

    res = open_statistics(str(store))
    t = res.table("bwd")
    assert res.items["bwd"].attrs["first_last_order"] == "the run's order of steps"
    for p in range(2):
        fn = int(t["first_contact_n"][p])
        ln = int(t["last_contact_n"][p])
        assert 0 <= fn <= ln <= 5
        assert int(t["contact_entries"][p]) >= 1
        assert int(t["steps_in_layer"][p]) >= 1
        # Exposure decays with positive run-order age (so decayed < undecayed)
        assert float(t["exposure_s"][p, 0, 0]) == 5 * 3600.0
        assert 0.0 < float(t["exposure_s"][p, 0, 1]) < float(t["exposure_s"][p, 0, 0])
        # the age after the n-th step of the run is n * |dt|
        want = 0.0
        for n in range(1, 6):
            want = want + math.exp(-(0.5 * (float(n) * 3600.0 / 86400.0))) * 3600.0
        assert float(t["exposure_s"][p, 0, 1]) == pytest.approx(want, rel=1e-14)


def test_exposure_and_contact_through_merges_and_restart_checks(tmp_path):
    case = synth.case_3d(n_time=14, calendar="proleptic_gregorian")
    numerics = NumericsConfig(
        dt=3600.0, integrator="euler", temporal_interp=True, uv_interp="barycentric",
    )
    section = {
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 1.0], "lat": [3.0, 7.0, 1.0]}}},
        "labels": {"regs": {"grid": "g", "boxes": {
            "west": [3.0, 5.0, 3.0, 7.0],
            "east": [5.0, 7.0, 3.0, 7.0],
        }}},
        "items": [{
            "name": "ap", "type": "along_path",
            "exposure": {"labels": "regs", "decay_per_day": [0.0, 0.5]},
            "surface_contact": {"depth": 20.0},
        }],
    }
    # Particle 0, 1 in contact (z=10, 15); particle 2 deep (z=60, no contact -> -1);
    # particle 3 never released (release_step 100 -> -1)
    init = make_state(
        np.array([4.4, 5.2, 4.6, 5.0]),
        np.array([4.5, 4.7, 4.9, 5.1]),
        z=np.array([10.0, 15.0, 60.0, 10.0]),
    ).replace(
        status=np.array([_ALIVE, _ALIVE, _ALIVE, _NOT_RELEASED], dtype=np.int32),
        release_step=np.array([0, 0, 0, 100], dtype=np.int32),
    )

    # Shards merge
    s_full = tmp_path / "full.zarr"
    st_full = synth.stats_for(section, case, tmp_path, n_particles=4, planned_steps=5,
                              numerics=numerics, output_path=str(s_full))
    synth.run(case, init, numerics, n_steps=5, stats=st_full)
    t_full = open_statistics(str(s_full)).table("ap")

    s_sh0, s_sh1, s_shm = tmp_path / "sh0.zarr", tmp_path / "sh1.zarr", tmp_path / "shm.zarr"
    for offset, sub, sp in ((0, init.subset(np.array([0, 1])), s_sh0),
                            (2, init.subset(np.array([2, 3])), s_sh1)):
        st_sh = synth.stats_for(section, case, tmp_path, n_particles=2, planned_steps=5,
                                numerics=numerics, output_path=str(sp), particle_offset=offset)
        st_sh.expected_particles = (0, 4)
        synth.run(case, sub, numerics, n_steps=5, stats=st_sh, particle_offset=offset)
    concat_statistics([str(s_sh0), str(s_sh1)], str(s_shm), kind="shards", expected_particles=4)
    t_sh = open_statistics(str(s_shm)).table("ap")
    for col in ("exposure_s", "first_contact_n", "last_contact_n",
                "contact_entries", "steps_in_layer"):
        assert t_sh[col].values.tobytes() == t_full[col].values.tobytes(), f"shards {col}"

    # Jobs merge: rebase = +4 for job 1 on first_contact_n and last_contact_n where >= 0; -1 stays
    sec_j0 = copy.deepcopy(section)
    sec_j0["job"] = 0
    sec_j0["headroom"] = {"particles": 100, "steps": 100}
    sec_j1 = copy.deepcopy(section)
    sec_j1["job"] = 1
    sec_j1["headroom"] = {"particles": 100, "steps": 100}
    s_j0, s_j1, s_jm = tmp_path / "j0.zarr", tmp_path / "j1.zarr", tmp_path / "jm.zarr"
    st_j0 = synth.stats_for(sec_j0, case, tmp_path, n_particles=4, planned_steps=5,
                            numerics=numerics, output_path=str(s_j0))
    synth.run(case, init, numerics, n_steps=5, stats=st_j0)
    st_j1 = synth.stats_for(sec_j1, case, tmp_path, n_particles=4, planned_steps=5,
                            numerics=numerics, output_path=str(s_j1))
    synth.run(case, init, numerics, n_steps=5, stats=st_j1, sim_time_start=4.0 * 3600.0)
    t_j0 = open_statistics(str(s_j0)).table("ap")
    t_j1 = open_statistics(str(s_j1)).table("ap")
    concat_statistics([str(s_j0), str(s_j1)], str(s_jm), kind="jobs")
    t_jobs = open_statistics(str(s_jm)).table("ap")

    want_exp = np.concatenate([t_j0["exposure_s"].values, t_j1["exposure_s"].values], axis=0)
    assert t_jobs["exposure_s"].values.tobytes() == want_exp.tobytes()
    for col in ("first_contact_n", "last_contact_n"):
        v0 = t_j0[col].values
        v1 = t_j1[col].values
        v1_rebased = np.where(v1 >= 0, v1 + 4, v1)
        np.testing.assert_array_equal(t_jobs[col].values, np.concatenate([v0, v1_rebased]))
        assert int(t_jobs[col].values[6]) == -1     # job 1 particle 2 (deep)
        assert int(t_jobs[col].values[7]) == -1     # job 1 particle 3 (never released)

    # Restart checks: missing exposure_s or first_contact_n, and wrong exposure_s shape refused
    rst = tmp_path / "chk.nc"
    s_chk = tmp_path / "chk.zarr"
    st_chk = synth.stats_for(section, case, tmp_path, n_particles=4, planned_steps=5,
                             numerics=numerics, output_path=str(s_chk))
    synth.run(case, init, numerics, n_steps=2, stats=st_chk, checkpoint_freq=2, restart_path=rst)
    r_chk = load_restart(str(rst))
    for drop_col in ("exposure_s", "first_contact_n"):
        broken = copy.deepcopy(r_chk["statistics"])
        del broken["arrays"]["ap"][drop_col]
        st_bad = synth.stats_for(
            section, case, tmp_path, n_particles=4, planned_steps=5,
            numerics=numerics, output_path=str(tmp_path / f"bad_{drop_col}.zarr"),
            start_step_i=2, restart=broken,
        )
        with pytest.raises(ValueError, match=f"ap.*{drop_col}"):
            synth.run(case, r_chk["state"], numerics, n_steps=3, stats=st_bad,
                      start_step_i=2, sim_time_start=2.0 * numerics.dt)
    bad_shape = copy.deepcopy(r_chk["statistics"])
    bad_shape["arrays"]["ap"]["exposure_s"] = np.zeros((4, 1, 2), dtype=np.float64)
    st_shape = synth.stats_for(
        section, case, tmp_path, n_particles=4, planned_steps=5,
        numerics=numerics, output_path=str(tmp_path / "bad_exp_shape.zarr"),
        start_step_i=2, restart=bad_shape,
    )
    with pytest.raises(ValueError, match="ap.*exposure_s.*shape"):
        synth.run(case, r_chk["state"], numerics, n_steps=3, stats=st_shape,
                  start_step_i=2, sim_time_start=2.0 * numerics.dt)


def test_jobs_merge_keeps_float_extremum_prefixed_with_n(tmp_path):
    """A float extremum whose name begins with ``n_`` is never rebased as a
    step column in a ``jobs`` merge; its integer step columns are rebased."""
    lon_spec, lat_spec = (3.0, 7.0, 1.0), (3.0, 7.0, 1.0)
    fpath, _, _ = _write_lonlat_field(
        tmp_path / "n_phy.nc", lon_spec, lat_spec, np.full((4, 4), 2.5, dtype=np.float64),
    )
    case = synth.case_2d(n_time=12, calendar="proleptic_gregorian")
    numerics = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    # Particle 2 is never released so -1 stays -1 under jobs rebase
    init = make_state(
        np.array([4.5, 5.0, 4.5]), np.array([4.5, 5.0, 4.5]),
    ).replace(
        status=np.array([_ALIVE, _ALIVE, _NOT_RELEASED], dtype=np.int32),
        release_step=np.array([0, 0, 100], dtype=np.int32),
    )

    def _section(job: int) -> dict:
        return {
            "job": job,
            "headroom": {"particles": 100, "steps": 100},
            "grids": {"g": {"lonlat": {"lon": list(lon_spec), "lat": list(lat_spec)}}},
            "fields": {"n_phy": {"grid": "g", "file": fpath, "var": "val"}},
            "items": [{"name": "ap", "type": "along_path", "extrema": ["n_phy"]}],
        }

    s0, s1, sm = tmp_path / "j0.zarr", tmp_path / "j1.zarr", tmp_path / "jm.zarr"
    st0 = synth.stats_for(_section(0), case, tmp_path, n_particles=3, planned_steps=4,
                          numerics=numerics, output_path=str(s0))
    synth.run(case, init, numerics, n_steps=4, stats=st0)
    st1 = synth.stats_for(_section(1), case, tmp_path, n_particles=3, planned_steps=4,
                          numerics=numerics, output_path=str(s1))
    synth.run(case, init, numerics, n_steps=4, stats=st1, sim_time_start=4.0 * 3600.0)

    t0 = open_statistics(str(s0)).table("ap")
    t1 = open_statistics(str(s1)).table("ap")
    concat_statistics([str(s0), str(s1)], str(sm), kind="jobs")
    tm = open_statistics(str(sm)).table("ap")

    for col in ("min_n_phy", "max_n_phy"):
        want = np.concatenate([t0[col].values, t1[col].values])
        assert tm[col].dtype == np.float64
        assert tm[col].values.tobytes() == want.tobytes(), f"{col}: got {tm[col].values}"
    for col in ("min_n_n_phy", "max_n_n_phy"):
        v0 = t0[col].values
        v1 = t1[col].values
        want = np.concatenate([v0, np.where(v1 >= 0, v1 + 4, v1)])
        assert tm[col].dtype == np.int64
        np.testing.assert_array_equal(tm[col].values, want)
        assert int(tm[col].values[2]) == -1 and int(tm[col].values[5]) == -1
        assert int(tm[col].values[3]) == 4 and int(tm[col].values[4]) == 4


@pytest.mark.parametrize("pair", [("z", "n_z"), ("n_z", "z"), ("phy", "n_phy")])
def test_colliding_extrema_names_refused_by_parse_statistics(tmp_path, pair):
    """``x`` and ``n_x`` in one item collide in ``min_n_x`` / ``max_n_x``."""
    lon_spec, lat_spec = (3.0, 7.0, 1.0), (3.0, 7.0, 1.0)
    fpath, _, _ = _write_lonlat_field(tmp_path / "f.nc", lon_spec, lat_spec, np.ones((4, 4)))
    a, b = pair
    base = a if b == f"n_{a}" else b
    prefixed = f"n_{base}"
    section = {
        "grids": {"g": {"lonlat": {"lon": list(lon_spec), "lat": list(lat_spec)}}},
        "fields": {prefixed: {"grid": "g", "file": fpath, "var": "val"}},
        "items": [{"name": "ap", "type": "along_path", "extrema": list(pair)}],
    }
    if base != "z":
        section["variables"] = [base]

    with pytest.raises(ValueError) as exc:
        parse_statistics(section, tmp_path)
    msg = str(exc.value)
    assert msg.startswith("statistics.items[0].extrema:"), msg
    assert repr(base) in msg and repr(prefixed) in msg, msg
    assert "valid: rename one of them, or put them in two along_path items" in msg, msg


def test_colliding_extrema_names_refused_by_info_lines(tmp_path):
    """``info_lines`` (and ``run_tracking`` before any output) refuses colliding
    ``x`` / ``n_x`` extrema with the same message."""
    lon_spec, lat_spec = (3.0, 7.0, 1.0), (3.0, 7.0, 1.0)
    fpath, _, _ = _write_lonlat_field(tmp_path / "f.nc", lon_spec, lat_spec, np.ones((4, 4)))
    valid_section = {
        "grids": {"g": {"lonlat": {"lon": list(lon_spec), "lat": list(lat_spec)}}},
        "fields": {"n_u": {"grid": "g", "file": fpath, "var": "val"}},
        "items": [{"name": "ap", "type": "along_path", "extrema": ["u"]}],
    }
    cfg = synth.case_2d_config(tmp_path / "run", statistics=valid_section, n_steps=2)
    bad_item = dataclasses.replace(
        cfg.statistics.items[0],
        options={**cfg.statistics.items[0].options, "extrema": ("u", "n_u")},
    )
    bad_cfg = dataclasses.replace(
        cfg, statistics=dataclasses.replace(cfg.statistics, items=(bad_item,)),
    )

    with xr.open_dataset(bad_cfg.data.ncinput) as ds:
        with pytest.raises(ValueError) as exc_info:
            info_lines(bad_cfg, ds)
    msg = str(exc_info.value)
    assert msg.startswith("statistics.items[0].extrema:"), msg
    assert "'u'" in msg and "'n_u'" in msg, msg
    assert "valid: rename one of them, or put them in two along_path items" in msg, msg

    with pytest.raises(ValueError) as exc_run:
        run_tracking(bad_cfg)
    assert str(exc_run.value) == msg
    assert not (tmp_path / "run" / "out.nc").exists()
    assert not (tmp_path / "run" / "out_stats.zarr").exists()


@pytest.mark.parametrize("builtin", ("z", "u", "v", "w"))
def test_field_named_like_builtin_extremum_is_refused(tmp_path, builtin):
    """A ``statistics.fields`` entry named ``z``, ``u``, ``v``, or ``w`` cannot
    be used in ``along_path.extrema`` (it would be shadowed by the built-in)."""
    lon_spec, lat_spec = (3.0, 7.0, 1.0), (3.0, 7.0, 1.0)
    fpath, _, _ = _write_lonlat_field(tmp_path / f"f_{builtin}.nc", lon_spec, lat_spec, np.ones((4, 4)))
    section = {
        "grids": {"g": {"lonlat": {"lon": list(lon_spec), "lat": list(lat_spec)}}},
        "fields": {builtin: {"grid": "g", "file": fpath, "var": "val"}},
        "items": [{"name": "ap", "type": "along_path", "extrema": [builtin]}],
    }
    with pytest.raises(ValueError) as exc:
        parse_statistics(section, tmp_path)
    msg = str(exc.value)
    assert msg.startswith("statistics.items[0].extrema[0]:"), msg
    assert f"{builtin!r} is both a built-in quantity and a field; valid: rename the field" in msg, msg
