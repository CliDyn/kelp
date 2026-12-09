"""Level sets, step crossings, starts and ends, and exploratory row streams of ``field_events``.

Synthetic grids, fields and tracks in ``tmp_path`` only; no external data.
"""
from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pytest
import xarray as xr

from kelp.core.config import AppConfig, MeshConfig, NumericsConfig
from kelp.core.particles import FailureReason, ParticleStatus, make_state
from kelp.statistics.collection import build_statistics_set
from kelp.statistics.config import info_lines, memory_estimate, parse_statistics
from kelp.statistics.field_events import (FIELD_DIRECTION_CONVENTION, STATUS_KINDS, LevelSets,
                                          band_of, build_level_sets, elapsed, step_events)
from kelp.statistics.hashing import PURPOSE_STREAM, hash_sampled
from kelp.statistics.lines import find_horizon_crossings, segment_points
from kelp.statistics.merge import concat_statistics
from kelp.statistics.read import open_statistics
from kelp.statistics.store import read_generation
from kelp.writers import load_restart, write_restart_file
from tests import _stats_synth as synth

_ALIVE = int(ParticleStatus.ALIVE)
_BEACHED = int(ParticleStatus.BEACHED)
_OUTSIDE = int(ParticleStatus.OUTSIDE)
_NOT_RELEASED = int(ParticleStatus.NOT_RELEASED)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_lat_field(path: Path, lon_edges=(3.0, 7.0, 0.25), lat_edges=(3.0, 7.0, 0.25), *,
                     lat_mask=None, n_entries: int = 1) -> Path:
    """Write a static field ``f`` equal to latitude on a lon-lat grid.

    ``lat_mask`` (callable ``(lon, lat) -> bool``) sets cells outside the mask
    to NaN.  With ``n_entries > 1`` entry ``k`` is ``lat + 0.2 * k``.
    """
    lon0, lon1, dlon = lon_edges
    lat0, lat1, dlat = lat_edges
    lon_e = np.arange(lon0, lon1 + 0.5 * dlon, dlon, dtype=np.float64)
    lat_e = np.arange(lat0, lat1 + 0.5 * dlat, dlat, dtype=np.float64)
    lon_c = 0.5 * (lon_e[:-1] + lon_e[1:])
    lat_c = 0.5 * (lat_e[:-1] + lat_e[1:])
    xx, yy = np.meshgrid(lon_c, lat_c)
    base = yy.copy()
    if lat_mask is not None:
        base = np.where(lat_mask(xx, yy), base, np.nan)
    if n_entries == 1:
        ds = xr.Dataset({"f": (("lat", "lon"), base)}, coords={"lon": lon_c, "lat": lat_c})
    else:
        arr = np.stack([base + 0.2 * k for k in range(n_entries)], axis=0)
        ds = xr.Dataset({"f": (("field", "lat", "lon"), arr)},
                        coords={"field": np.arange(n_entries), "lon": lon_c, "lat": lat_c})
    ds.to_netcdf(path)
    return path


def _write_labels_file(path: Path, lon_edges=(3.0, 7.0, 0.25), lat_edges=(3.0, 7.0, 0.25), *,
                       n_layers: int = 2) -> Path:
    """Write a multi-layer label file on the matching lon-lat grid."""
    lon0, lon1, dlon = lon_edges
    lat0, lat1, dlat = lat_edges
    lon_e = np.arange(lon0, lon1 + 0.5 * dlon, dlon, dtype=np.float64)
    lat_e = np.arange(lat0, lat1 + 0.5 * dlat, dlat, dtype=np.float64)
    lon_c = 0.5 * (lon_e[:-1] + lon_e[1:])
    lat_c = 0.5 * (lat_e[:-1] + lat_e[1:])
    data = np.zeros((n_layers, lat_c.size, lon_c.size), dtype=np.int32)
    ds = xr.Dataset({"label": (("layer", "lat", "lon"), data)},
                    coords={"lon": lon_c, "lat": lat_c})
    ds.to_netcdf(path)
    return path


def _collect_rows(res, item: str, stream: Optional[str]) -> Dict[str, np.ndarray]:
    blocks = list(res.rows(item, stream=stream))
    if not blocks:
        return {}
    return {c: np.concatenate([b[c] for b in blocks]) for c in blocks[0]}


def _drive_tracks(tmp_path: Path, section: dict, steps: List[tuple], *,
                  release_step: Optional[np.ndarray] = None, direction: int = 1,
                  dt: float = 3600.0, track_reason: bool = False,
                  particle_offset: int = 0) -> Path:
    """Drive a statistics set step by step with explicit states.

    ``steps`` is a list of ``(prev_state, next_state)`` pairs for ``g = 0, 1, ...``.
    """
    case = synth.case_2d(n_time=max(len(steps) + 2, 4))
    n_steps = len(steps)
    p0 = steps[0][0]
    if release_step is not None:
        p0 = p0.replace(release_step=np.asarray(release_step, dtype=np.int32))
    store_path = tmp_path / "run_stats.zarr"
    sec = dict(section, output_path=str(store_path))
    num = NumericsConfig(dt=float(dt), integrator="euler", temporal_interp=True)
    stats = synth.stats_for(sec, case, tmp_path, n_particles=p0.n_particles,
                            planned_steps=n_steps, numerics=num,
                            particle_offset=particle_offset)
    stats.begin(mesh=case.mesh, state=p0, mode=case.mode, numerics=num, t_g0=0.0,
                on_axis=True, epoch=None, dt=float(dt), direction=direction, start_step_i=0,
                n_steps=n_steps, particle_offset=particle_offset, realization_id=0)
    for g, (s0, s1) in enumerate(steps):
        if not track_reason:
            s0 = s0.replace(failure_reason=None)
            s1 = s1.replace(failure_reason=None)
        stats.update(s0, s1, g)
    stats.commit(n_steps - 1 if n_steps else None)
    return store_path


def _mk_state(lon, lat, z=None, *, status=None, reason=None, release_step=None):
    lon_a = np.asarray(lon, dtype=np.float64)
    lat_a = np.asarray(lat, dtype=np.float64)
    z_a = np.zeros_like(lon_a) if z is None else np.asarray(z, dtype=np.float64)
    st = make_state(lon_a, lat_a, z_a)
    kw = {}
    if status is not None:
        kw["status"] = np.asarray(status, dtype=st.status.dtype)
    if reason is not None:
        kw["failure_reason"] = np.asarray(reason, dtype=np.uint8)
    if release_step is not None:
        kw["release_step"] = np.asarray(release_step, dtype=np.int32)
    return st.replace(**kw) if kw else st


# ---------------------------------------------------------------------------
# Pure units: level sets, bands, crossings of a step, segment_points
# ---------------------------------------------------------------------------

def test_evenly_spaced_levels_share_values():
    levels = [round(-1.2 + 0.1 * k, 10) for k in range(17)]
    ls = build_level_sets(levels, [0.05, 0.10, 0.15])
    assert isinstance(ls, LevelSets)
    assert ls.values.size == 39 and ls.pair_value.size == 119
    assert ls.values.dtype == np.float64
    assert ls.pair_value.dtype == np.int16 and ls.pair_level.dtype == np.int16
    assert ls.pair_sign.dtype == np.int8 and ls.pair_offset.dtype == np.float64
    assert ls.level_value.dtype == np.int16
    assert np.all(np.diff(ls.values) > 0)
    assert all(ls.values[ls.level_value[k]] == lv for k, lv in enumerate(levels))
    # level entries in the pair table carry sign 0 and offset 0.0
    zeros = ls.pair_sign == 0
    assert int(zeros.sum()) == len(levels)
    assert np.all(ls.pair_offset[zeros] == 0.0)
    assert np.all(ls.pair_value[zeros] == ls.level_value[ls.pair_level[zeros]])
    # too many distinct values (> 32766) is refused
    with pytest.raises(ValueError, match="32766"):
        build_level_sets([float(k) for k in range(1024)],
                         [0.01 * (j + 1) for j in range(16)])


def test_band_of():
    out = band_of(np.array([1.0, 2.0]), np.array([0.5, 1.0, 1.5, 2.0, 2.5, np.nan]))
    assert out.dtype == np.int16
    assert out.tolist() == [0, 1, 1, 2, 2, -1]
    assert band_of(np.array([1.0, 2.0]), np.array([-np.inf, np.inf])).tolist() == [-1, -1]


def test_crossings_of_one_step_in_travel_order():
    vals = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    ev = step_events(vals,
                     np.array([0.5, 3.5, 1.5, np.nan, 2.0]),
                     np.array([3.5, 0.5, 1.5, 2.5, 1.5]))
    # particle 0 rises across 1, 2, 3; particle 1 falls across 3, 2, 1;
    # particle 2 same band; particle 3 NaN; particle 4 starts on 2.0 and falls (frac 0.0)
    assert ev.particle.tolist() == [0, 0, 0, 1, 1, 1, 4]
    assert ev.value.tolist() == [0, 1, 2, 2, 1, 0, 1]
    assert ev.frac.tolist() == pytest.approx([1 / 6, 0.5, 5 / 6, 1 / 6, 0.5, 5 / 6, 0.0])
    assert not np.signbit(ev.frac[-1])                    # no negative zero
    assert ev.rising.tolist() == [True, True, True, False, False, False, False]
    assert ev.ordinal.tolist() == [0, 1, 2, 0, 1, 2, 0]
    # eligible mask excludes particle 1
    ev_m = step_events(vals,
                       np.array([0.5, 3.5, 1.5, np.nan, 2.0]),
                       np.array([3.5, 0.5, 1.5, 2.5, 1.5]),
                       eligible=np.array([True, False, True, True, True]))
    assert ev_m.particle.tolist() == [0, 0, 0, 4]
    # Python fallback matches the compiled kernel bit for bit
    from kelp.statistics import field_events as fe_mod
    if hasattr(fe_mod._fill_step_events, "py_func"):
        orig = fe_mod._fill_step_events
        fe_mod._fill_step_events = orig.py_func
        try:
            ev_py = step_events(vals,
                                np.array([0.5, 3.5, 1.5, np.nan, 2.0]),
                                np.array([3.5, 0.5, 1.5, 2.5, 1.5]))
        finally:
            fe_mod._fill_step_events = orig
        for f in ("particle", "value", "frac", "rising", "ordinal"):
            assert np.array_equal(getattr(ev, f), getattr(ev_py, f))


def test_segment_points_endpoints_and_seam():
    lon0 = np.array([179.0, 370.0, 5.0])
    lat0 = np.array([10.0, 20.0, 4.0])
    z0 = np.array([1.0, 2.0, 10.0])
    lon1 = np.array([-179.0, 372.0, 7.0])
    lat1 = np.array([12.0, 24.0, 8.0])
    z1 = np.array([5.0, 6.0, 30.0])
    idx = np.array([0, 1, 1, 2], dtype=np.int64)
    frac = np.array([0.5, 0.0, 1.0, 0.25], dtype=np.float64)
    lon, lat, z = segment_points(lon0, lat0, z0, lon1, lat1, z1, idx, frac)
    assert lon[0] == -180.0 and lat[0] == 11.0 and z[0] == 3.0
    assert lon[1] == 10.0 and lat[1] == 20.0 and z[1] == 2.0
    assert lon[2] == 12.0 and lat[2] == 24.0 and z[2] == 6.0
    assert lon[3] == 5.5 and lat[3] == 5.0 and z[3] == 15.0
    # matches find_horizon_crossings bit for bit on a horizon crossing
    hev = find_horizon_crossings(15.0, lon0, lat0, z0, lon1, lat1, z1, np.ones(3, dtype=bool))
    slon, slat, sz = segment_points(lon0, lat0, z0, lon1, lat1, z1, hev.particle, hev.frac)
    assert np.array_equal(slon, hev.lon)
    assert np.array_equal(slat, hev.lat)
    assert np.array_equal(sz, hev.z)


# ---------------------------------------------------------------------------
# End-to-end stream tests
# ---------------------------------------------------------------------------

def test_touch_from_below_counts_twice_and_from_above_never(tmp_path):
    # grid centres on multiples of 0.25 (edges shifted by 0.125 so centres are 3.0, 3.25, ..., 7.0)
    fpath = _write_lat_field(tmp_path / "lat.nc",
                             lon_edges=(2.875, 7.125, 0.25), lat_edges=(2.875, 7.125, 0.25))
    section = {
        "grids": {"g": {"lonlat": {"lon": [2.875, 7.125, 0.25], "lat": [2.875, 7.125, 0.25]}}},
        "fields": {"lat": {"grid": "g", "file": str(fpath), "var": "f"}},
        "items": [{"name": "fe", "type": "field_events", "field": "lat",
                   "levels": [5.0], "stream": True}],
    }
    # particle 0: 4.75 -> 5.0 -> 4.75 (touch from below); particle 1: 5.25 -> 5.0 -> 5.25 (from above)
    s0 = _mk_state([5.0, 5.0], [4.75, 5.25])
    s1 = _mk_state([5.0, 5.0], [5.00, 5.00])
    s2 = _mk_state([5.0, 5.0], [4.75, 5.25])
    store = _drive_tracks(tmp_path, section, [(s0, s1), (s1, s2)])
    res = open_statistics(str(store))
    vrows = _collect_rows(res, "fe", "values")
    below_m = vrows["particle"] == 0
    above_m = vrows["particle"] == 1
    got_below = list(zip(vrows["g"][below_m].tolist(), vrows["frac"][below_m].tolist(),
                         vrows["direction"][below_m].tolist()))
    assert got_below == [(0, 1.0, 0), (1, 0.0, 1)]
    assert int(above_m.sum()) == 0


def test_status_rows_and_their_order(tmp_path):
    # field defined only for lat in [4.0, 6.0] (centres 4.125 .. 5.875)
    fpath = _write_lat_field(tmp_path / "lat.nc",
                             lat_mask=lambda x, y: (y >= 4.0) & (y <= 6.0))
    section = {
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.25], "lat": [3.0, 7.0, 0.25]}}},
        "fields": {"lat": {"grid": "g", "file": str(fpath), "var": "f"}},
        "items": [{"name": "fe", "type": "field_events", "field": "lat",
                   "levels": [5.0], "stream": True}],
    }
    # Particle 0: released outside field (lat 3.5) at r=0, stays outside on step 0, enters field on step 1
    #   (lat 3.5 -> 4.5: after_gap at (1, 1.0)), leaves field AND beaches on step 2 (lat 4.5 -> 6.5: gap at
    #   (2, 0.0) and beached at (2, 1.0)), resuspended on step 3 (lat 6.5 -> 5.2: resuspended at (3, 1.0)),
    #   goes outside mesh on step 4 (reason = OUT_OF_BOUNDS)
    # Particle 1: delayed release at r=1 inside the field (lat 4.5)
    r_step = np.array([0, 1], dtype=np.int32)
    step0_a = _mk_state([5.0, 5.0], [3.5, 4.5], status=[_ALIVE, _NOT_RELEASED],
                        reason=[0, 0], release_step=r_step)
    step0_b = _mk_state([5.0, 5.0], [3.6, 4.5], status=[_ALIVE, _NOT_RELEASED],
                        reason=[0, 0], release_step=r_step)
    step1_a = _mk_state([5.0, 5.0], [3.6, 4.5], status=[_ALIVE, _ALIVE],
                        reason=[0, 0], release_step=r_step)
    step1_b = _mk_state([5.0, 5.0], [4.5, 4.7], status=[_ALIVE, _ALIVE],
                        reason=[0, 0], release_step=r_step)
    step2_a = _mk_state([5.0, 5.0], [4.5, 4.7], status=[_ALIVE, _ALIVE],
                        reason=[0, 0], release_step=r_step)
    step2_b = _mk_state([5.0, 5.0], [6.5, 4.7], status=[_BEACHED, _ALIVE],
                        reason=[0, 0], release_step=r_step)
    step3_a = _mk_state([5.0, 5.0], [6.5, 4.7], status=[_BEACHED, _ALIVE],
                        reason=[0, 0], release_step=r_step)
    step3_b = _mk_state([5.0, 5.0], [5.2, 4.7], status=[_ALIVE, _ALIVE],
                        reason=[0, 0], release_step=r_step)
    step4_a = _mk_state([5.0, 5.0], [5.2, 4.7], status=[_ALIVE, _ALIVE],
                        reason=[0, 0], release_step=r_step)
    step4_b = _mk_state([5.0, 5.0], [5.3, 4.7], status=[_OUTSIDE, _ALIVE],
                        reason=[int(FailureReason.OUT_OF_BOUNDS), 0], release_step=r_step)

    store = _drive_tracks(
        tmp_path, section,
        [(step0_a, step0_b), (step1_a, step1_b), (step2_a, step2_b),
         (step3_a, step3_b), (step4_a, step4_b)],
        release_step=r_step, track_reason=True,
    )
    res = open_statistics(str(store))
    ds = res.items["fe"]
    assert ds.attrs["status_kinds"] == list(STATUS_KINDS)
    assert ds.attrs["direction_convention"] == FIELD_DIRECTION_CONVENTION
    assert "measure" in ds.attrs
    assert ds.coords["value"].values.tolist() == [5.0]
    assert ds.coords["level"].values.tolist() == [5.0]
    assert ds.coords["field"].values.tolist() == [0]
    assert "pair_value" in ds.coords and ds.coords["pair_value"].dims == ("pair",)

    srows = _collect_rows(res, "fe", "status")
    p0 = srows["particle"] == 0
    got0 = list(zip(srows["g"][p0].tolist(), srows["frac"][p0].tolist(),
                    srows["ordinal"][p0].tolist(), srows["kind"][p0].tolist(),
                    srows["reason"][p0].tolist()))
    # step 0: release (0) then gap (1) at (0, 0.0)
    # step 1: after_gap (2) at (1, 1.0)
    # step 2: gap (1) at (2, 0.0) then beached (4) at (2, 1.0)
    # step 3: resuspended (3) at (3, 1.0)
    # step 4: outside (5) at (4, 1.0) with OUT_OF_BOUNDS
    assert got0 == [
        (0, 0.0, 0, 0, 0),
        (0, 0.0, 1, 1, 0),
        (1, 1.0, 0, 2, 0),
        (2, 0.0, 0, 1, 0),
        (2, 1.0, 1, 4, 0),
        (3, 1.0, 0, 3, 0),
        (4, 1.0, 0, 5, int(FailureReason.OUT_OF_BOUNDS)),
    ]
    vals0 = srows["value"][p0]
    assert np.isnan(vals0[0]) and np.isnan(vals0[1])        # release + gap outside
    assert vals0[2] == pytest.approx(4.5)                   # after_gap value = F1
    assert vals0[3] == pytest.approx(4.5)                   # gap value = F0
    assert np.isnan(vals0[4])                               # beached outside field: F1 is NaN
    assert vals0[5] == pytest.approx(5.2)                   # resuspended value = F1
    assert vals0[6] == pytest.approx(5.3)                   # outside value = F1

    # particle 1: delayed release at step 1 inside the field
    p1 = srows["particle"] == 1
    assert list(zip(srows["g"][p1].tolist(), srows["frac"][p1].tolist(),
                    srows["ordinal"][p1].tolist(), srows["kind"][p1].tolist())) == [
        (1, 0.0, 0, 0),
    ]
    assert srows["value"][p1][0] == pytest.approx(4.5)

    # without failure reason tracking, outside rows record reason 0
    store_nr = _drive_tracks(
        tmp_path / "no_reason", section,
        [(step4_a, step4_b)], release_step=r_step, track_reason=False,
    )
    sr_nr = _collect_rows(open_statistics(str(store_nr)), "fe", "status")
    out_m = sr_nr["kind"] == 5
    assert int(out_m.sum()) == 1 and sr_nr["reason"][out_m].tolist() == [0]


def test_stream_rows_match_the_crossings_item_on_straight_lines(tmp_path):
    fpath = _write_lat_field(tmp_path / "lat.nc")
    levels = [4.9, 5.1, 5.3]
    inline = [{"name": f"lat_{k}", "coords": [[3.0, lv], [7.0, lv]]}
              for k, lv in enumerate(levels)]
    case = synth.case_2d(n_time=12, u=0.1, v=0.8)
    store = tmp_path / "cmp_stats.zarr"
    section = {
        "output_path": str(store),
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.25], "lat": [3.0, 7.0, 0.25]}}},
        "fields": {"lat": {"grid": "g", "file": str(fpath), "var": "f"}},
        "items": [
            {"name": "x", "type": "crossings", "by": ["line", "direction"],
             "lines": {"inline": inline}, "log": True},
            {"name": "fe", "type": "field_events", "field": "lat",
             "levels": levels, "stream": True},
        ],
    }
    init = make_state(np.array([4.0, 4.5, 5.0]), np.array([4.7, 4.85, 5.0]))
    num = NumericsConfig(dt=3600.0, integrator="rk2", temporal_interp=True)
    stats = synth.stats_for(section, case, tmp_path, n_particles=3, planned_steps=10,
                            numerics=num)
    synth.run(case, init, num, n_steps=10, stats=stats)
    res = open_statistics(str(store))
    xrows = _collect_rows(res, "x", None)
    frows = _collect_rows(res, "fe", "values")
    assert xrows["particle"].size > 0
    assert frows["particle"].size == xrows["particle"].size

    # compare sorted by (particle, g, level/line)
    def key(r, col):
        order = np.lexsort((r[col], r["g"], r["particle"]))
        return {k: r[k][order] for k in ("particle", "g", "direction", "frac", "lon", "lat", "z", col)}

    xk = key(xrows, "line")
    fk = key(frows, "value")
    assert np.array_equal(xk["particle"], fk["particle"])
    assert np.array_equal(xk["g"], fk["g"])
    assert np.array_equal(xk["direction"], fk["direction"])
    assert np.array_equal(xk["line"], fk["value"])
    assert np.allclose(xk["frac"], fk["frac"], atol=1e-9, rtol=0.0)
    assert np.allclose(xk["lat"], fk["lat"], atol=1e-9, rtol=0.0)


def test_backward_run_flips_the_direction(tmp_path):
    fpath = _write_lat_field(tmp_path / "lat.nc")
    section = {
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.25], "lat": [3.0, 7.0, 0.25]}}},
        "fields": {"lat": {"grid": "g", "file": str(fpath), "var": "f"}},
        "items": [{"name": "fe", "type": "field_events", "field": "lat",
                   "levels": [5.0], "stream": True}],
    }
    # Step moves southward (5.2 -> 4.8): rising in physical time when running backward!
    s0 = _mk_state([5.0], [5.2])
    s1 = _mk_state([5.0], [4.8])
    fwd = _drive_tracks(tmp_path / "fwd", section, [(s0, s1)], direction=1)
    bwd = _drive_tracks(tmp_path / "bwd", section, [(s0, s1)], direction=-1)
    rf = _collect_rows(open_statistics(str(fwd)), "fe", "values")
    rb = _collect_rows(open_statistics(str(bwd)), "fe", "values")
    assert rf["direction"].tolist() == [1]
    assert rb["direction"].tolist() == [0]


def test_stream_sample_keeps_the_hashed_particles(tmp_path):
    fpath = _write_lat_field(tmp_path / "lat.nc")
    p_count = 40
    seed, job = 7, 3
    case = synth.case_2d(n_time=6, u=0.0, v=1.0)
    store = tmp_path / "samp_stats.zarr"
    section = {
        "output_path": str(store),
        "job": job,
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.25], "lat": [3.0, 7.0, 0.25]}}},
        "fields": {"lat": {"grid": "g", "file": str(fpath), "var": "f"}},
        "items": [{"name": "fe", "type": "field_events", "field": "lat",
                   "levels": [5.0], "stream": {"sample": 0.5, "seed": seed}}],
    }
    init = make_state(np.full(p_count, 5.0), np.full(p_count, 4.95))
    num = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    stats = synth.stats_for(section, case, tmp_path, n_particles=p_count, planned_steps=4,
                            numerics=num)
    synth.run(case, init, num, n_steps=4, stats=stats)
    res = open_statistics(str(store))
    want = set(np.flatnonzero(
        hash_sampled(PURPOSE_STREAM, seed, job, np.arange(p_count, dtype=np.int64), 0.5)
    ).tolist())
    assert 0 < len(want) < p_count
    vrows = _collect_rows(res, "fe", "values")
    srows = _collect_rows(res, "fe", "status")
    assert set(vrows["particle"].tolist()) == want
    assert set(srows["particle"].tolist()) == want


def test_stream_sample_is_the_same_in_shards(tmp_path):
    fpath = _write_lat_field(tmp_path / "lat.nc")
    p_count = 30
    seed, job = 11, 2
    section = {
        "job": job,
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.25], "lat": [3.0, 7.0, 0.25]}}},
        "fields": {"lat": {"grid": "g", "file": str(fpath), "var": "f"}},
        "items": [{"name": "fe", "type": "field_events", "field": "lat",
                   "levels": [5.0], "stream": {"sample": 0.5, "seed": seed}}],
    }
    s0 = _mk_state(np.full(p_count, 5.0), np.full(p_count, 4.8))
    s1 = _mk_state(np.full(p_count, 5.0), np.full(p_count, 5.2))
    full_path = _drive_tracks(tmp_path / "full", section, [(s0, s1)], particle_offset=0)
    sh0_path = _drive_tracks(
        tmp_path / "sh0", section,
        [(_mk_state(np.full(15, 5.0), np.full(15, 4.8)),
          _mk_state(np.full(15, 5.0), np.full(15, 5.2)))],
        particle_offset=0,
    )
    sh1_path = _drive_tracks(
        tmp_path / "sh1", section,
        [(_mk_state(np.full(15, 5.0), np.full(15, 4.8)),
          _mk_state(np.full(15, 5.0), np.full(15, 5.2)))],
        particle_offset=15,
    )
    full_v = _collect_rows(open_statistics(str(full_path)), "fe", "values")
    sh0_v = _collect_rows(open_statistics(str(sh0_path)), "fe", "values")
    sh1_v = _collect_rows(open_statistics(str(sh1_path)), "fe", "values")
    assert np.array_equal(full_v["particle"],
                          np.concatenate([sh0_v["particle"], sh1_v["particle"]]))


def test_stream_properties(tmp_path):
    from kelp.tracking import run_single_realization

    fpath = _write_lat_field(tmp_path / "lat.nc",
                             lat_mask=lambda x, y: (y >= 4.0) & (y <= 6.0))
    case = synth.case_2d(n_time=8, u=0.0, v=0.8, scalars=True)
    mode = dataclasses.replace(case.mode, sample_vars=["thetao"])
    store = tmp_path / "prop_stats.zarr"
    section = {
        "output_path": str(store),
        "variables": ["thetao"],
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.25], "lat": [3.0, 7.0, 0.25]}}},
        "fields": {"lat": {"grid": "g", "file": str(fpath), "var": "f"}},
        "items": [{"name": "fe", "type": "field_events", "field": "lat",
                   "levels": [5.0], "stream": True, "log_properties": ["thetao"]}],
    }
    # particle 0 crosses 5.0 inside the field (lat 4.95 -> ~5.05);
    # particle 1 starts outside the field (lat 4.10, below hull 4.125) and enters it on step 0
    # (after_gap at (0, 1.0)), then stays inside without crossing 5.0 on steps 1..3
    init = make_state(np.array([5.0, 5.0]), np.array([4.95, 4.10]))
    num = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    dump: list = []
    cfg = AppConfig(mode=mode, numerics=num, mesh=MeshConfig(type="fesom2"),
                    statistics=parse_statistics(section, tmp_path))
    from kelp.statistics.collection import build_statistics_set
    stats = build_statistics_set(cfg, case.mesh, case.ds, n_particles=2, particle_offset=0,
                                 planned_steps=4, sample_dump=dump)
    stats.preflight(state=init, mesh=case.mesh, mode=mode, numerics=num, ds=case.ds,
                    sim_time_start=None, start_time_idx=0, file_times=case.file_times,
                    n_time_total=8, on_exhausted="stop", temporal_interp=True, dt=3600.0,
                    direction=1, start_step_i=0, n_steps=4, particle_offset=0, realization_id=0)
    run_single_realization(case.mesh, case.ds, case.reader, init, mode, num,
                           start_time_idx=0, n_steps=4, n_time_total=8,
                           temporal_interp=True, file_times=case.file_times,
                           file_dt=case.file_dt, sample_vars=["thetao"], stats=stats)
    res = open_statistics(str(store))
    assert res.items["fe"].attrs["log_properties"] == [["thetao", "degC"]]

    vrows = _collect_rows(res, "fe", "values")
    assert vrows["particle"].tolist() == [0]
    want_v = synth.linear_value("thetao", vrows["lon"], vrows["lat"], 0.0, vrows["time"])
    assert np.allclose(vrows["prop_thetao"], want_v, atol=1e-11, rtol=0.0)

    srows = _collect_rows(res, "fe", "status")
    # particle 0: release (0, 0.0); particle 1: release (0, 0.0), gap (0, 0.0), after_gap (0, 1.0)
    assert set(srows["frac"].tolist()) == {0.0, 1.0}
    want_s = synth.linear_value("thetao", srows["lon"], srows["lat"], 0.0, srows["time"])
    assert np.allclose(srows["prop_thetao"], want_s, atol=1e-11, rtol=0.0)

    # only particles with a row in a step are sampled (steps 1..3 have no rows for particle 1)
    for rec in dump:
        if rec["g"] >= 1:
            assert 1 not in rec["index"].tolist()


def test_healpix_field_and_periodic_window_are_refused(tmp_path):
    fpath = _write_lat_field(tmp_path / "lat.nc")
    # 1. HEALPix field refused at parse time
    bad_hp = {
        "grids": {"hp": {"healpix": 8}},
        "fields": {"f": {"grid": "hp", "file": str(fpath), "var": "f"}},
        "items": [{"name": "fe", "type": "field_events", "field": "f", "stream": True}],
    }
    with pytest.raises(ValueError, match="lon-lat grid"):
        parse_statistics(bad_hp, tmp_path)

    # 2. Periodic window refused at run start and in kelp info
    good = {
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.25], "lat": [3.0, 7.0, 0.25]}}},
        "fields": {"lat": {"grid": "g", "file": str(fpath), "var": "f"}},
        "items": [{"name": "fe", "type": "field_events", "field": "lat", "stream": True}],
    }
    case = synth.case_2d(n_time=4)
    num_p = NumericsConfig(dt=3600.0, periodic_lon=(3.0, 7.0))
    with pytest.raises(ValueError, match="periodic_lon"):
        synth.stats_for(good, case, tmp_path, n_particles=2, planned_steps=2, numerics=num_p)
    cfg = AppConfig(mode=case.mode, numerics=num_p, mesh=MeshConfig(type="fesom2"),
                    statistics=parse_statistics(good, tmp_path))
    with pytest.raises(ValueError, match="periodic_lon"):
        info_lines(cfg, case.ds)


def test_multi_entry_field_ordinals_and_coords(tmp_path):
    fpath = _write_lat_field(tmp_path / "lat2.nc", n_entries=2)
    section = {
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.25], "lat": [3.0, 7.0, 0.25]}}},
        "fields": {"lat": {"grid": "g", "file": str(fpath), "var": "f"}},
        "items": [{"name": "fe", "type": "field_events", "field": "lat",
                   "levels": [5.0, 5.1], "stream": {"offsets": [0.05]}}],
    }
    # values = [4.95, 5.0, 5.05, 5.1, 5.15]; entry 0 = lat, entry 1 = lat + 0.2;
    # step lat 4.8 -> 5.2 crosses all 5 values in entry 0, and [5.05, 5.1, 5.15] in entry 1
    s0 = _mk_state([5.0], [4.8])
    s1 = _mk_state([5.0], [5.2])
    store = _drive_tracks(tmp_path, section, [(s0, s1)])
    res = open_statistics(str(store))
    ds = res.items["fe"]
    assert ds.coords["field"].values.tolist() == [0, 1]
    assert ds.coords["value"].values.tolist() == [4.95, 5.0, 5.05, 5.1, 5.15]
    assert ds.coords["level_value"].values.tolist() == [1, 3]
    assert ds.coords["pair_value"].values.size == 6
    vrows = _collect_rows(res, "fe", "values")
    assert list(zip(vrows["field"].tolist(), vrows["value"].tolist(),
                    vrows["ordinal"].tolist())) == [
        (0, 0, 0), (0, 1, 1), (0, 2, 2), (0, 3, 3), (0, 4, 4),
        (1, 2, 5), (1, 3, 6), (1, 4, 7),
    ]
    srows = _collect_rows(res, "fe", "status")
    assert list(zip(srows["field"].tolist(), srows["kind"].tolist(),
                    srows["ordinal"].tolist())) == [
        (0, 0, 0), (1, 0, 1),
    ]


def test_holds_and_label_per_entry_validation(tmp_path):
    f1 = _write_lat_field(tmp_path / "f1.nc", n_entries=1)
    f2 = _write_lat_field(tmp_path / "f2.nc", n_entries=2)
    lab3 = _write_labels_file(tmp_path / "lab3.nc", n_layers=3)
    lab2 = _write_labels_file(tmp_path / "lab2.nc", n_layers=2)

    base = {
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.25], "lat": [3.0, 7.0, 0.25]}}},
        "fields": {"f1": {"grid": "g", "file": str(f1), "var": "f"},
                   "f2": {"grid": "g", "file": str(f2), "var": "f"}},
        "labels": {
            "box1": {"grid": "g", "boxes": {"a": [3.0, 5.0, 3.0, 7.0]}},
            "lay2": {"grid": "g", "file": str(lab2), "var": "label"},
            "lay3": {"grid": "g", "file": str(lab3), "var": "label"},
        },
    }

    # default is False
    parsed = parse_statistics({**base, "items": [
        {"name": "fe", "type": "field_events", "field": "f1", "stream": True},
    ]}, tmp_path)
    assert parsed.items[0].options["label_per_entry"] is False

    # stream-only kelp info works cleanly (no count array)
    case = synth.case_2d(n_time=4)
    num = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    cfg_stream = AppConfig(mode=case.mode, numerics=num, mesh=MeshConfig(type="fesom2"),
                           statistics=parsed)
    lines = info_lines(cfg_stream, case.ds)
    assert any("fe (field_events" in ln for ln in lines)

    # label_per_entry: true without holds or without by: label refused at parse time
    with pytest.raises(ValueError, match="label_per_entry"):
        parse_statistics({**base, "items": [
            {"name": "fe", "type": "field_events", "field": "f1", "stream": True,
             "label_per_entry": True},
        ]}, tmp_path)
    with pytest.raises(ValueError, match="label"):
        parse_statistics({**base, "items": [
            {"name": "fe", "type": "field_events", "field": "f1",
             "holds": [{"offset": 0.1, "days": 1}], "label_per_entry": True},
        ]}, tmp_path)

    # mismatched layer count vs field entries: refused in BOTH kelp info and preflight,
    # naming both numbers (both boxes=1 vs 2 entries, and file=3 layers vs 2 entries)
    for label_name, n_lay in (("box1", "1"), ("lay3", "3")):
        bad = parse_statistics({**base, "items": [
            {"name": "fe", "type": "field_events", "field": "f2",
             "holds": [{"offset": 0.1, "days": 1}],
             "by": ["label"], "labels": label_name, "label_per_entry": True},
        ]}, tmp_path)
        cfg_bad = AppConfig(mode=case.mode, numerics=num, mesh=MeshConfig(type="fesom2"),
                            statistics=bad)
        with pytest.raises(ValueError) as exc_info:
            info_lines(cfg_bad, case.ds)
        msg_info = str(exc_info.value)
        assert msg_info.startswith("statistics.items[0].label_per_entry")
        assert n_lay in msg_info and "2" in msg_info and "valid:" in msg_info

        stats = synth.stats_for(bad, case, tmp_path, n_particles=2, planned_steps=2, numerics=num)
        init = _mk_state([5.0, 5.0], [5.0, 5.0])
        with pytest.raises(ValueError) as exc_pre:
            stats.preflight(state=init, mesh=case.mesh, mode=case.mode, numerics=num, ds=case.ds,
                            sim_time_start=None, start_time_idx=0, file_times=case.file_times,
                            n_time_total=4, on_exhausted="stop", temporal_interp=True, dt=3600.0,
                            direction=1, start_step_i=0, n_steps=2, particle_offset=0,
                            realization_id=0)
        msg_pre = str(exc_pre.value)
        assert msg_pre.startswith("statistics.items[0].label_per_entry")
        assert n_lay in msg_pre and "2" in msg_pre and "valid:" in msg_pre

    # matching layer count (2 layers == 2 entries): both kelp info and preflight succeed,
    # and the dense count array drops the layer dim
    ok_holds = parse_statistics({**base, "items": [
        {"name": "fe", "type": "field_events", "field": "f2",
         "holds": [{"offset": 0.1, "days": 1}],
         "by": ["label"], "labels": "lay2", "label_per_entry": True},
    ]}, tmp_path)
    cfg_ok = AppConfig(mode=case.mode, numerics=num, mesh=MeshConfig(type="fesom2"),
                       statistics=ok_holds)
    assert any("fe (field_events" in ln for ln in info_lines(cfg_ok, case.ds))
    stats_ok = synth.stats_for(ok_holds, case, tmp_path, n_particles=2, planned_steps=2,
                               numerics=num)
    stats_ok.preflight(state=_mk_state([5.0, 5.0], [5.0, 5.0]), mesh=case.mesh, mode=case.mode,
                       numerics=num, ds=case.ds, sim_time_start=None, start_time_idx=0,
                       file_times=case.file_times, n_time_total=4, on_exhausted="stop",
                       temporal_interp=True, dt=3600.0, direction=1, start_step_i=0, n_steps=2,
                       particle_offset=0, realization_id=0)
    assert stats_ok.plan.shapes["fe"]["count"][0] == ("label",)


def test_info_refuses_level_sets_above_limit_with_unknown_by_axes(tmp_path):
    f1 = _write_lat_field(tmp_path / "f1.nc", n_entries=1)
    lab2 = _write_labels_file(tmp_path / "lab2.nc", n_layers=2)
    levels = [float(k) for k in range(1024)]
    holds = [{"offset": 0.01 * (j + 1), "days": 1} for j in range(16)]
    case = synth.case_2d(n_time=4)
    num = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)

    # 1. Label file (label values not read by kelp info -> unknown is not None)
    sec_lab = {
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.25], "lat": [3.0, 7.0, 0.25]}}},
        "fields": {"f1": {"grid": "g", "file": str(f1), "var": "f"}},
        "labels": {"lay2": {"grid": "g", "file": str(lab2), "var": "label"}},
        "items": [
            {"name": "fe", "type": "field_events", "field": "f1",
             "levels": levels, "holds": holds, "by": ["hold", "label"],
             "labels": "lay2"},
        ],
    }
    parsed_lab = parse_statistics(sec_lab, tmp_path)
    cfg_lab = AppConfig(mode=case.mode, numerics=num, mesh=MeshConfig(type="fesom2"),
                        statistics=parsed_lab)
    with pytest.raises(ValueError) as exc_lab:
        info_lines(cfg_lab, case.ds)
    msg_lab = str(exc_lab.value)
    assert msg_lab.startswith("statistics.items[0]: ")
    assert "33792" in msg_lab and "32766" in msg_lab and "valid:" in msg_lab

    # Message body matches the run's refusal from build_statistics_set
    with pytest.raises(ValueError) as exc_run:
        synth.stats_for(parsed_lab, case, tmp_path, n_particles=2, planned_steps=2, numerics=num)
    run_body = str(exc_run.value).split(": ", 1)[1]
    assert msg_lab == f"statistics.items[0]: {run_body}"

    # 2. Window axis without time.n_steps (also unknown to kelp info) at item index 1
    sec_win = {
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.25], "lat": [3.0, 7.0, 0.25]}}},
        "fields": {"f1": {"grid": "g", "file": str(f1), "var": "f"}},
        "windows": {"daily": {"every_days": 1}},
        "items": [
            {"name": "c", "type": "counts", "by": ["cell"], "grid": "g"},
            {"name": "fe", "type": "field_events", "field": "f1",
             "levels": levels, "holds": holds, "by": ["hold", "window"],
             "window": "daily"},
        ],
    }
    cfg_win = AppConfig(mode=case.mode, numerics=num, mesh=MeshConfig(type="fesom2"),
                        statistics=parse_statistics(sec_win, tmp_path))
    with pytest.raises(ValueError) as exc_win:
        info_lines(cfg_win, case.ds)
    assert str(exc_win.value) == f"statistics.items[1]: {run_body}"


# ---------------------------------------------------------------------------
# Holds: helpers and hand scenarios
# ---------------------------------------------------------------------------

def _exact_grid_section(field_path: Path, item: dict, **top_extra) -> dict:
    """Section with the exact-multiple-of-0.25 lat grid and one ``field_events`` item."""
    sec = {
        "grids": {"g": {"lonlat": {"lon": [2.875, 7.125, 0.25], "lat": [2.875, 7.125, 0.25]}}},
        "fields": {"lat": {"grid": "g", "file": str(field_path), "var": "f"}},
        "items": [item],
    }
    sec.update(top_extra)
    return sec


def _drive_track_seq(tmp_path: Path, section: dict, lats_seq, *,
                     statuses_seq=None, z_seq=None, lons_seq=None,
                     dt: float = 3600.0, direction: int = 1,
                     t_g0: float = 0.0, calendar: bool = False,
                     particle_offset: int = 0, particle_weights=None,
                     release_step=None, track_reason: bool = False,
                     reasons_seq=None, three_d: bool = False):
    """Drive one or more particles through a sequence of positions.

    ``lats_seq`` has length ``n_steps + 1`` (release state, then after each step);
    each entry is either a scalar (one particle) or a 1-D sequence of length ``P``.
    Returns ``(store_path, stats)``.
    """
    n_steps = len(lats_seq) - 1
    first = np.atleast_1d(np.asarray(lats_seq[0], dtype=np.float64))
    n_p = int(first.size)

    def _arr(seq, idx, default_val):
        if seq is None:
            return np.full(n_p, default_val, dtype=np.float64)
        a = np.atleast_1d(np.asarray(seq[idx]))
        return np.broadcast_to(a, (n_p,)).copy()

    case = synth.case_2d(
        n_time=max(n_steps + 2, 4),
        calendar="standard" if calendar else None,
        t0="2020-01-01T00:00:00" if calendar else None,
    )
    if three_d:
        case = dataclasses.replace(case, mode=dataclasses.replace(case.mode, Fdrift2D=False, Fdrift3D=True))
    num = NumericsConfig(dt=float(dt), integrator="euler", temporal_interp=True)
    store_path = tmp_path / "run_stats.zarr"
    sec = dict(section, output_path=str(store_path))
    stats = synth.stats_for(
        sec, case, tmp_path, n_particles=n_p, planned_steps=n_steps,
        numerics=num, particle_offset=particle_offset,
        particle_weights=particle_weights,
    )
    from kelp.readers import time_axis_epoch
    epoch = time_axis_epoch(case.ds) if calendar else None
    states = []
    for t in range(n_steps + 1):
        st_arr = (_arr(statuses_seq, t, _ALIVE).astype(np.int8)
                  if statuses_seq is not None else np.full(n_p, _ALIVE, dtype=np.int8))
        rs_arr = (None if not track_reason else
                  (_arr(reasons_seq, t, 0).astype(np.uint8)
                   if reasons_seq is not None else np.zeros(n_p, dtype=np.uint8)))
        states.append(_mk_state(
            _arr(lons_seq, t, 5.0),
            _arr(lats_seq, t, 5.0),
            _arr(z_seq, t, 0.0),
            status=st_arr,
            reason=rs_arr,
            release_step=release_step,
        ))
    init = states[0]
    if not track_reason:
        init = init.replace(failure_reason=None)
    stats.begin(
        mesh=case.mesh, state=init, mode=case.mode, numerics=num,
        t_g0=float(t_g0), on_axis=True, epoch=epoch, dt=float(dt),
        direction=direction, start_step_i=0, n_steps=n_steps,
        particle_offset=particle_offset, realization_id=0,
    )
    for g in range(n_steps):
        s0, s1 = states[g], states[g + 1]
        if not track_reason:
            s0 = s0.replace(failure_reason=None)
            s1 = s1.replace(failure_reason=None)
        stats.update(s0, s1, g)
    stats.commit(n_steps - 1 if n_steps else None)
    return store_path, stats


def _scenario_item(holds, *, by=("hold", "level", "direction"), log=True, **extra):
    it = {
        "name": "fe", "type": "field_events", "field": "lat",
        "levels": [5.0], "holds": holds, "by": list(by), "log": log,
    }
    it.update(extra)
    return it


def test_side_hold_confirmed_exactly_at_T(tmp_path):
    fpath = _write_lat_field(tmp_path / "lat.nc",
                             lon_edges=(2.875, 7.125, 0.25), lat_edges=(2.875, 7.125, 0.25))
    holds = [{"offset": 0.5, "days": 2.5 / 24.0, "hold": "side", "candidate": "first", "log": True}]
    sec = _exact_grid_section(fpath, _scenario_item(holds))
    track = [4.75, 5.25, 5.25, 5.75, 5.75, 5.75]

    # after step 3 (4 steps executed): elapsed = 1.5 < 2.5 -> still pending
    store3, _ = _drive_track_seq(tmp_path / "s3", sec, track[:5])
    res3 = open_statistics(str(store3))
    assert int(res3.items["fe"]["count"].sum()) == 0
    assert int(res3.table("fe").sizes["pending"]) == 1

    # after step 4 (5 steps executed): elapsed = 2.5 >= 2.5 -> confirmed at (4, 1.0)
    store4, _ = _drive_track_seq(tmp_path / "s4", sec, track)
    res4 = open_statistics(str(store4))
    ds = res4.items["fe"]
    assert ds["count"].values.tolist() == [[[1, 0]]]
    assert int(ds["failed"].sum()) == 0
    assert int(ds["unresolved"].sum()) == 0
    assert int(ds["from_start"].sum()) == 0
    assert ds.attrs["measure"] == "hold events at the pass"
    assert int(res4.table("fe").sizes["pending"]) == 0
    hrows = _collect_rows(res4, "fe", "holds")
    assert hrows["particle"].tolist() == [0]
    assert hrows["g"].tolist() == [2]
    assert hrows["frac"].tolist() == [pytest.approx(0.5)]
    assert hrows["direction"].tolist() == [0]
    assert hrows["kind"].tolist() == [0]
    assert hrows["at_g"].tolist() == [4]
    assert hrows["at_frac"].tolist() == [1.0]


def test_side_hold_failed_by_the_level(tmp_path):
    fpath = _write_lat_field(tmp_path / "lat.nc",
                             lon_edges=(2.875, 7.125, 0.25), lat_edges=(2.875, 7.125, 0.25))
    holds = [{"offset": 0.5, "days": 2.5 / 24.0, "hold": "side", "candidate": "first", "log": True}]
    sec = _exact_grid_section(fpath, _scenario_item(holds))
    store, _ = _drive_track_seq(tmp_path, sec, [4.75, 5.25, 5.75, 4.75])
    res = open_statistics(str(store))
    ds = res.items["fe"]
    assert int(ds["count"].sum()) == 0
    assert ds["failed"].values.tolist() == [[[1, 0]]]
    assert _collect_rows(res, "fe", "holds") == {}


def test_offset_hold_failed_by_the_return(tmp_path):
    fpath = _write_lat_field(tmp_path / "lat.nc",
                             lon_edges=(2.875, 7.125, 0.25), lat_edges=(2.875, 7.125, 0.25))
    holds = [{"offset": 0.5, "days": 2.5 / 24.0, "hold": "offset", "candidate": "first", "log": True}]
    sec = _exact_grid_section(fpath, _scenario_item(holds))
    track = [4.75, 5.25, 5.75, 5.25, 5.75, 5.75, 5.75, 5.75]
    store, _ = _drive_track_seq(tmp_path, sec, track)
    ds = open_statistics(str(store)).items["fe"]
    assert int(ds["failed"].sum()) == 1
    assert int(ds["count"].sum()) == 0


def test_candidate_any_takes_the_next_pass(tmp_path):
    fpath = _write_lat_field(tmp_path / "lat.nc",
                             lon_edges=(2.875, 7.125, 0.25), lat_edges=(2.875, 7.125, 0.25))
    holds = [{"offset": 0.5, "days": 2.5 / 24.0, "hold": "offset", "candidate": "any", "log": True}]
    sec = _exact_grid_section(fpath, _scenario_item(holds))
    track = [4.75, 5.25, 5.75, 5.25, 5.75, 5.75, 5.75, 5.75]
    store, _ = _drive_track_seq(tmp_path, sec, track)
    res = open_statistics(str(store))
    ds = res.items["fe"]
    assert int(ds["failed"].sum()) == 1
    assert int(ds["count"].sum()) == 1
    hrows = _collect_rows(res, "fe", "holds")
    assert hrows["g"].tolist() == [3]
    assert hrows["frac"].tolist() == [pytest.approx(0.5)]
    assert hrows["at_g"].tolist() == [5]
    assert hrows["at_frac"].tolist() == [1.0]


def test_from_start_interval_is_not_an_event(tmp_path):
    fpath = _write_lat_field(tmp_path / "lat.nc",
                             lon_edges=(2.875, 7.125, 0.25), lat_edges=(2.875, 7.125, 0.25))
    holds = [{"offset": 0.5, "days": 0.0, "hold": "side", "candidate": "first", "log": True}]
    sec = _exact_grid_section(fpath, _scenario_item(holds))
    store, _ = _drive_track_seq(tmp_path, sec, [5.25, 5.75, 5.25, 5.75])
    res = open_statistics(str(store))
    ds = res.items["fe"]
    assert int(ds["from_start"].sum()) == 1
    assert int(ds["count"].sum()) == 0
    assert _collect_rows(res, "fe", "holds") == {}


def test_unresolved_by_beaching(tmp_path):
    fpath = _write_lat_field(tmp_path / "lat.nc",
                             lon_edges=(2.875, 7.125, 0.25), lat_edges=(2.875, 7.125, 0.25))
    holds = [{"offset": 0.5, "days": 2.5 / 24.0, "hold": "side", "candidate": "first", "log": True}]
    sec = _exact_grid_section(fpath, _scenario_item(holds))
    track = [4.75, 5.25, 5.25, 5.75, 5.75]
    statuses = [_ALIVE, _ALIVE, _ALIVE, _ALIVE, _BEACHED]
    store, _ = _drive_track_seq(tmp_path, sec, track, statuses_seq=statuses)
    res = open_statistics(str(store))
    ds = res.items["fe"]
    assert int(ds["count"].sum()) == 0
    assert int(ds["unresolved"].sel(cause="beached").sum()) == 1
    assert int(ds["unresolved"].sel(cause="gap").sum()) == 0
    assert int(ds["unresolved"].sel(cause="outside").sum()) == 0
    hrows = _collect_rows(res, "fe", "holds")
    assert hrows["kind"].tolist() == [2]
    assert hrows["at_g"].tolist() == [3]
    assert hrows["at_frac"].tolist() == [1.0]


def test_unresolved_by_a_gap(tmp_path):
    fpath = _write_lat_field(
        tmp_path / "lat.nc",
        lon_edges=(2.875, 7.125, 0.25), lat_edges=(2.875, 7.125, 0.25),
        lat_mask=lambda x, y: (y >= 4.0) & (y <= 6.0),
    )
    holds = [{"offset": 0.5, "days": 2.5 / 24.0, "hold": "side", "candidate": "first", "log": True}]
    sec = _exact_grid_section(fpath, _scenario_item(holds))
    # step 3 moves out of the valid field (lat 5.75 -> 6.5, NaN)
    track = [4.75, 5.25, 5.25, 5.75, 6.5]
    store, _ = _drive_track_seq(tmp_path, sec, track)
    res = open_statistics(str(store))
    ds = res.items["fe"]
    assert int(ds["count"].sum()) == 0
    assert int(ds["unresolved"].sel(cause="gap").sum()) == 1
    hrows = _collect_rows(res, "fe", "holds")
    assert hrows["kind"].tolist() == [1]
    assert hrows["at_g"].tolist() == [3]
    assert hrows["at_frac"].tolist() == [0.0]


def test_unresolved_by_leaving_the_domain(tmp_path):
    fpath = _write_lat_field(tmp_path / "lat.nc",
                             lon_edges=(2.875, 7.125, 0.25), lat_edges=(2.875, 7.125, 0.25))
    holds = [{"offset": 0.5, "days": 2.5 / 24.0, "hold": "side", "candidate": "first", "log": True}]
    sec = _exact_grid_section(fpath, _scenario_item(holds))
    track = [4.75, 5.25, 5.25, 5.75, 5.75]
    statuses = [_ALIVE, _ALIVE, _ALIVE, _ALIVE, _OUTSIDE]
    store, _ = _drive_track_seq(tmp_path, sec, track, statuses_seq=statuses)
    res = open_statistics(str(store))
    ds = res.items["fe"]
    assert int(ds["count"].sum()) == 0
    assert int(ds["unresolved"].sel(cause="outside").sum()) == 1
    assert int(ds["unresolved"].sel(cause="beached").sum()) == 0
    assert int(ds["unresolved"].sel(cause="gap").sum()) == 0
    assert int(res.table("fe").sizes["pending"]) == 0
    hrows = _collect_rows(res, "fe", "holds")
    assert hrows["kind"].tolist() == [3]
    assert hrows["at_g"].tolist() == [3]
    assert hrows["at_frac"].tolist() == [1.0]


def test_level_hold_T0_counts_every_crossing(tmp_path):
    fpath = _write_lat_field(tmp_path / "lat.nc",
                             lon_edges=(2.875, 7.125, 0.25), lat_edges=(2.875, 7.125, 0.25))
    holds = [{"offset": 0.0, "days": 0.0, "hold": "side", "candidate": "first", "log": True}]
    sec = _exact_grid_section(fpath, _scenario_item(holds))
    store, _ = _drive_track_seq(tmp_path, sec, [4.75, 5.25, 4.75, 5.25])
    ds = open_statistics(str(store)).items["fe"]
    assert ds["count"].values.tolist() == [[[2, 1]]]


def test_two_counts_of_one_hold_in_one_step(tmp_path):
    fpath = _write_lat_field(tmp_path / "lat.nc",
                             lon_edges=(2.875, 7.125, 0.25), lat_edges=(2.875, 7.125, 0.25))
    holds = [{"offset": 0.5, "days": 0.375 / 24.0, "hold": "side", "candidate": "first", "log": True}]
    sec = _exact_grid_section(fpath, _scenario_item(holds))
    store, _ = _drive_track_seq(tmp_path, sec, [4.75, 5.25, 4.25, 6.25])
    res = open_statistics(str(store))
    ds = res.items["fe"]
    assert ds["count"].values.tolist() == [[[1, 1]]]
    hrows = _collect_rows(res, "fe", "holds")
    assert hrows["direction"].tolist() == [1, 0]
    assert hrows["g"].tolist() == [1, 2]
    assert hrows["at_g"].tolist() == [2, 2]
    assert hrows["at_frac"].tolist() == [pytest.approx(0.375), 1.0]


def test_hold_with_log_false_writes_no_row(tmp_path):
    fpath = _write_lat_field(tmp_path / "lat.nc",
                             lon_edges=(2.875, 7.125, 0.25), lat_edges=(2.875, 7.125, 0.25))
    holds = [
        {"offset": 0.5, "days": 0.0, "hold": "side", "candidate": "first", "log": True},
        {"offset": 0.25, "days": 0.0, "hold": "side", "candidate": "first", "log": False},
    ]
    sec = _exact_grid_section(fpath, _scenario_item(holds))
    store, _ = _drive_track_seq(tmp_path, sec, [4.75, 5.25, 5.75])
    res = open_statistics(str(store))
    ds = res.items["fe"]
    assert ds["count"].values[0, 0, 0] == 1
    assert ds["count"].values[1, 0, 0] == 1
    hrows = _collect_rows(res, "fe", "holds")
    assert hrows["hold"].tolist() == [0]


def test_backward_run_flips_the_direction_of_holds(tmp_path):
    fpath = _write_lat_field(tmp_path / "lat.nc",
                             lon_edges=(2.875, 7.125, 0.25), lat_edges=(2.875, 7.125, 0.25))
    holds = [{"offset": 0.5, "days": 0.0, "hold": "side", "candidate": "first", "log": True}]
    sec = _exact_grid_section(fpath, _scenario_item(holds))
    store, _ = _drive_track_seq(tmp_path, sec, [4.75, 5.25, 5.75], direction=-1)
    ds = open_statistics(str(store)).items["fe"]
    assert ds["count"].values.tolist() == [[[0, 1]]]


# ---------------------------------------------------------------------------
# Holds: balance, state, pending table, restart, look-back, labels, capacity
# ---------------------------------------------------------------------------

def test_each_outcome_balances_with_its_outside_array(tmp_path):
    fpath = _write_lat_field(
        tmp_path / "lat.nc",
        lon_edges=(2.875, 7.125, 0.25), lat_edges=(2.875, 7.125, 0.25),
        lat_mask=lambda x, y: (y >= 4.0) & (y <= 6.0),
    )
    holds = [
        {"offset": 0.5, "days": 2.5 / 24.0, "hold": "side", "candidate": "first", "log": True},
        {"offset": 0.5, "days": 0.0, "hold": "side", "candidate": "first", "log": False},
    ]
    item = _scenario_item(
        holds,
        by=("hold", "level", "direction", "depth", "window"),
        depth_bins="d", window="w",
    )
    sec = _exact_grid_section(
        fpath, item,
        depth_bins={"d": [0.0, 10.0]},        # depths >= 10 fall outside
        windows={"w": {"every": "1D"}},
    )
    # 4 particles:
    # particle 0: confirmed (in-bin z=5)
    # particle 1: confirmed (out-of-bin z=20)
    # particle 2: failed (out-of-bin z=20)
    # particle 3: unresolved by gap (out-of-bin z=20) + from_start (in-bin z=5)
    lats = [
        [4.75, 4.75, 4.75, 5.25],
        [5.25, 5.25, 5.25, 5.75],   # particle 3 from_start on hold 0 and 1 (z=5 -> inside)
        [5.75, 5.75, 5.75, 4.75],   # particles 0,1,2 pass -> hold 1 confirms, hold 0 pending
        [5.75, 5.75, 4.75, 4.25],   # particle 2 fails hold 0; particle 3 passes lower side
        [5.75, 5.75, 4.75, 6.50],   # particles 0,1 confirm hold 0; particle 3 gap at (4,0.0)
        [5.75, 5.75, 4.75, 6.50],
    ]
    zs = [
        [5.0, 20.0, 20.0, 5.0],
        [5.0, 20.0, 20.0, 5.0],
        [5.0, 20.0, 20.0, 20.0],
        [5.0, 20.0, 20.0, 20.0],
        [5.0, 20.0, 20.0, 20.0],
        [5.0, 20.0, 20.0, 20.0],
    ]
    # particle 3 starts at 5.25->5.75 (z=5): from_start=2 (both holds), inside.
    # At step 1->2: particles 0(z=5), 1(z=20), 2(z=20) pass 5.5 -> hold 1 confirms (1 in, 2 out), hold 0 pending.
    # At step 2->3: particle 2 crosses 5.0 -> hold 0 fails (1 out); particle 3(z=20) passes 4.5 -> hold 1 confirms (1 out), hold 0 pending.
    # At step 3->4: particle 3 goes to 6.5 (NaN) -> gap: particle 3 hold 0 unresolved (1 out);
    #   particles 0,1 confirm hold 0 at step 3 scan (elapsed = 4 - 1.5 = 2.5).
    # Total expected: count=6 (2 in, 4 out), failed=1 (0 in, 1 out), unresolved=1 (0 in, 1 out), from_start=2 (2 in, 0 out)
    store, _ = _drive_track_seq(tmp_path, sec, lats, z_seq=zs, calendar=True, three_d=True)
    ds = open_statistics(str(store)).items["fe"]
    expected = {"count": (2, 4), "failed": (0, 1), "unresolved": (0, 1), "from_start": (2, 0)}
    for name, (want_in, want_out) in expected.items():
        assert int(ds[name].sum()) == want_in, name
        assert int(ds[f"{name}_outside"].sum()) == want_out, name


def test_band_state_equals_the_recomputed_band(tmp_path):
    fpath = _write_lat_field(tmp_path / "lat.nc",
                             lon_edges=(2.875, 7.125, 0.25), lat_edges=(2.875, 7.125, 0.25),
                             lat_mask=lambda x, y: (y >= 3.5) & (y <= 6.5))
    holds = [{"offset": 0.25, "days": 2.0 / 24.0, "hold": "side", "candidate": "first", "log": False}]
    sec = _exact_grid_section(fpath, _scenario_item(holds, levels=[4.5, 5.0, 5.5], log=False))
    rng = np.random.default_rng(12345)
    n_p, n_steps = 40, 25
    case = synth.case_2d(n_time=n_steps + 2)
    num = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    stats = synth.stats_for(sec, case, tmp_path, n_particles=n_p, planned_steps=n_steps,
                            numerics=num)
    lats = rng.uniform(3.2, 6.8, size=n_p)
    st_code = np.full(n_p, _ALIVE, dtype=np.int8)
    s_prev = _mk_state(np.full(n_p, 5.0), lats, status=st_code).replace(failure_reason=None)
    stats.begin(mesh=case.mesh, state=s_prev, mode=case.mode, numerics=num, t_g0=0.0,
                on_axis=True, epoch=None, dt=3600.0, direction=1, start_step_i=0,
                n_steps=n_steps, particle_offset=0, realization_id=0)
    fe = stats.item("fe")
    for g in range(n_steps):
        nxt_lat = np.clip(lats + rng.normal(0.0, 0.4, size=n_p), 3.1, 6.9)
        nxt_st = st_code.copy()
        # some particles beach, some resuspend, some go outside, some stay still
        move_mask = rng.random(n_p) > 0.2
        nxt_lat = np.where((st_code == _ALIVE) & move_mask, nxt_lat, lats)
        nxt_st[(st_code == _ALIVE) & (rng.random(n_p) < 0.08)] = _BEACHED
        nxt_st[(st_code == _ALIVE) & (rng.random(n_p) < 0.04)] = _OUTSIDE
        nxt_st[(st_code == _BEACHED) & (rng.random(n_p) < 0.3)] = _ALIVE
        s_next = _mk_state(np.full(n_p, 5.0), nxt_lat, status=nxt_st).replace(failure_reason=None)
        stats.update(s_prev, s_next, g)
        # Recompute expected band from s_next
        f_recomp = fe._field.at(0, s_next.lon, s_next.lat)
        b_recomp = band_of(fe._ls.values, f_recomp)
        b_recomp = np.where(nxt_st == _ALIVE, b_recomp, -1).astype(np.int16)
        assert np.array_equal(fe._band[:, 0], b_recomp), f"mismatch at step {g}"
        s_prev, lats, st_code = s_next, nxt_lat, nxt_st


def test_pending_table_is_sorted_and_global(tmp_path):
    fpath = _write_lat_field(tmp_path / "lat.nc",
                             lon_edges=(2.875, 7.125, 0.25), lat_edges=(2.875, 7.125, 0.25))
    holds = [
        {"offset": 0.25, "days": 5.0 / 24.0, "hold": "side", "candidate": "first", "log": False},
        {"offset": 0.50, "days": 5.0 / 24.0, "hold": "side", "candidate": "first", "log": False},
    ]
    sec = _exact_grid_section(
        fpath, _scenario_item(holds, levels=[4.5, 5.0], log=False, pending_capacity=4.0))
    # Insert out of order: particles 1 and 2 pass on step 0, particle 0 passes on step 1
    lats = [
        [4.25, 4.25, 4.25],
        [4.25, 5.75, 5.75],   # particles 1 and 2 cross both levels and pass offsets on step 0
        [5.75, 5.75, 5.75],   # particle 0 crosses both levels and passes offsets on step 1
    ]
    store, _ = _drive_track_seq(tmp_path, sec, lats, particle_offset=100)
    tab = open_statistics(str(store)).table("fe")
    p = tab["particle"].values
    assert p.size >= 6
    assert (p >= 100).all()
    keys = list(zip(p.tolist(), tab["field"].values.tolist(),
                    tab["level"].values.tolist(), tab["hold"].values.tolist()))
    assert keys == sorted(keys)


def test_restart_round_trip_keeps_every_pending_pass(tmp_path):
    fpath = _write_lat_field(tmp_path / "lat.nc",
                             lon_edges=(2.875, 7.125, 0.25), lat_edges=(2.875, 7.125, 0.25))
    holds = [{"offset": 0.5, "days": 5.0 / 24.0, "hold": "side", "candidate": "first", "log": True}]
    sec = _exact_grid_section(fpath, _scenario_item(holds))
    # Case 1: 0 pending records
    s0 = _mk_state([5.0] * 5, [4.75] * 5)
    store0, stats0 = _drive_track_seq(tmp_path / "r0", sec, [[4.75] * 5, [4.75] * 5])
    payload0 = stats0.commit(0)
    rpath0 = tmp_path / "r0_restart.nc"
    write_restart_file(str(rpath0), s0, 0, 0, statistics=payload0)
    loaded0 = load_restart(str(rpath0))["statistics"]
    assert loaded0["arrays"]["fe"]["pending_particle"].shape == (0,)

    # Case 2: 5 pending records
    store5, stats5 = _drive_track_seq(
        tmp_path / "r5", sec, [[4.75] * 5, [5.25] * 5, [5.75] * 5])
    payload5 = stats5.commit(1)
    rpath5 = tmp_path / "r5_restart.nc"
    write_restart_file(str(rpath5), _mk_state([5.0] * 5, [5.75] * 5), 1, 0, statistics=payload5)
    loaded5 = load_restart(str(rpath5))["statistics"]
    arrs = loaded5["arrays"]["fe"]
    assert arrs["pending_particle"].tolist() == [0, 1, 2, 3, 4]
    assert arrs["pending_g"].tolist() == [1, 1, 1, 1, 1]
    assert np.allclose(arrs["pending_frac"], 0.5)
    assert arrs["band"].shape == (5, 1)
    assert arrs["done"].shape == (5, 1, 1)


def test_resume_without_a_state_array_is_refused(tmp_path):
    fpath = _write_lat_field(tmp_path / "lat.nc",
                             lon_edges=(2.875, 7.125, 0.25), lat_edges=(2.875, 7.125, 0.25))
    holds = [{"offset": 0.5, "days": 5.0 / 24.0, "hold": "side", "candidate": "first", "log": False}]
    sec = _exact_grid_section(fpath, _scenario_item(holds, log=False))
    _, stats1 = _drive_track_seq(tmp_path / "leg1", sec, [[4.75], [5.25], [5.75]])
    payload = stats1.commit(1)
    rpath = tmp_path / "leg1_restart.nc"
    write_restart_file(str(rpath), _mk_state([5.0], [5.75]), 1, 0, statistics=payload)
    loaded = load_restart(str(rpath))["statistics"]
    del loaded["arrays"]["fe"]["done"]

    case = synth.case_2d(n_time=6)
    num = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    stats2 = synth.stats_for(sec, case, tmp_path / "leg2", n_particles=1, planned_steps=2,
                             numerics=num, start_step_i=2, restart=loaded)
    st = _mk_state([5.0], [5.75]).replace(failure_reason=None)
    stats2.preflight(state=st, mesh=case.mesh, mode=case.mode, numerics=num, ds=case.ds,
                     sim_time_start=2 * 3600.0, start_time_idx=0, file_times=case.file_times,
                     n_time_total=6, on_exhausted="stop", temporal_interp=True, dt=3600.0,
                     direction=1, start_step_i=2, n_steps=1, particle_offset=0, realization_id=0)
    with pytest.raises(ValueError, match="done"):
        stats2.begin(mesh=case.mesh, state=st, mode=case.mode, numerics=num, t_g0=0.0,
                     on_axis=True, epoch=None, dt=3600.0, direction=1, start_step_i=2,
                     n_steps=1, particle_offset=0, realization_id=0)


def _run_two_legs_manual(tmp_path: Path, sec_base: dict, lats_seq, cut: int, *,
                         direction: int = 1, t_g0: float = 0.0, dt: float = 3600.0,
                         calendar: bool = True, leg2_sec_override: Optional[dict] = None):
    """Run an uncut run and a two-leg run cut after step ``cut - 1``, return ``(uncut, leg1, leg2, merged)``."""
    n_steps = len(lats_seq) - 1
    n_p = int(np.atleast_1d(lats_seq[0]).size)
    case = synth.case_2d(
        n_time=max(n_steps + 2, 4),
        calendar="standard" if calendar else None,
        t0="2020-01-01T00:00:00" if calendar else None,
    )
    num = NumericsConfig(dt=float(dt), integrator="euler", temporal_interp=True)
    from kelp.readers import time_axis_epoch
    epoch = time_axis_epoch(case.ds) if calendar else None

    def _state(t):
        a = np.atleast_1d(np.asarray(lats_seq[t], dtype=np.float64))
        return _mk_state(np.full(n_p, 5.0), a).replace(failure_reason=None)

    # Uncut
    uncut_path = tmp_path / "uncut_stats.zarr"
    sec_u = dict(sec_base, output_path=str(uncut_path))
    st_u = synth.stats_for(sec_u, case, tmp_path / "u", n_particles=n_p, planned_steps=n_steps,
                           numerics=num)
    st_u.begin(mesh=case.mesh, state=_state(0), mode=case.mode, numerics=num, t_g0=float(t_g0),
               on_axis=True, epoch=epoch, dt=float(dt), direction=direction, start_step_i=0,
               n_steps=n_steps, particle_offset=0, realization_id=0)
    for g in range(n_steps):
        st_u.update(_state(g), _state(g + 1), g)
    st_u.commit(n_steps - 1)

    # Leg 1: steps 0 .. cut - 1
    leg1_path = tmp_path / "leg1_stats.zarr"
    sec_1 = dict(sec_base, output_path=str(leg1_path))
    st_1 = synth.stats_for(sec_1, case, tmp_path / "l1", n_particles=n_p, planned_steps=n_steps,
                           numerics=num)
    st_1.begin(mesh=case.mesh, state=_state(0), mode=case.mode, numerics=num, t_g0=float(t_g0),
               on_axis=True, epoch=epoch, dt=float(dt), direction=direction, start_step_i=0,
               n_steps=cut, particle_offset=0, realization_id=0)
    for g in range(cut):
        st_1.update(_state(g), _state(g + 1), g)
    payload = st_1.commit(cut - 1)
    rpath = tmp_path / "leg1_restart.nc"
    write_restart_file(str(rpath), _state(cut), cut - 1, 0, statistics=payload)
    restart_stats = load_restart(str(rpath))["statistics"]

    # Leg 2: steps cut .. n_steps - 1
    leg2_path = tmp_path / "leg2_stats.zarr"
    sec_2 = dict(leg2_sec_override or sec_base, output_path=str(leg2_path))
    st_2 = synth.stats_for(sec_2, case, tmp_path / "l2", n_particles=n_p, planned_steps=n_steps,
                           numerics=num, start_step_i=cut, restart=restart_stats)
    sim_t_start = float(t_g0) + cut * float(dt) * direction
    st_2.preflight(state=_state(cut), mesh=case.mesh, mode=case.mode, numerics=num, ds=case.ds,
                   sim_time_start=sim_t_start, start_time_idx=0, file_times=case.file_times,
                   n_time_total=max(n_steps + 2, 4), on_exhausted="cycle", temporal_interp=True,
                   dt=float(dt), direction=direction, start_step_i=cut, n_steps=n_steps - cut,
                   particle_offset=0, realization_id=0)
    st_2.begin(mesh=case.mesh, state=_state(cut), mode=case.mode, numerics=num, t_g0=float(t_g0),
               on_axis=True, epoch=epoch, dt=float(dt), direction=direction, start_step_i=cut,
               n_steps=n_steps - cut, particle_offset=0, realization_id=0)
    for g in range(cut, n_steps):
        st_2.update(_state(g), _state(g + 1), g)
    st_2.commit(n_steps - 1)

    merged_path = tmp_path / "merged_stats.zarr"
    concat_statistics([str(leg1_path), str(leg2_path)], str(merged_path), kind="legs")
    return uncut_path, leg1_path, leg2_path, merged_path


def test_pass_in_one_leg_is_confirmed_in_the_next_and_counted_in_the_window_of_the_pass(tmp_path):
    fpath = _write_lat_field(tmp_path / "lat.nc",
                             lon_edges=(2.875, 7.125, 0.25), lat_edges=(2.875, 7.125, 0.25))
    holds = [{"offset": 0.5, "days": 2.5 / 24.0, "hold": "side", "candidate": "first", "log": True}]
    item = _scenario_item(holds, by=("hold", "level", "direction", "window"), window="daily")
    sec = _exact_grid_section(fpath, item, windows={"daily": {"every": "1D"}})
    # 28 steps (dt=3600s, t_g0=0 -> 2020-01-01 00:00):
    # step 22: 4.75 -> 5.25; step 23 (23:00-24:00 of day 1): 5.25 -> 5.75 (pass at 23:30 day 1)
    # leg 2 starts at step 24 (day 2 00:00); confirmed at step 25 end (day 2 02:00)
    lats = [4.75] * 23 + [5.25, 5.75, 5.75, 5.75, 5.75, 5.75]
    uncut, leg1, leg2, merged = _run_two_legs_manual(tmp_path, sec, lats, cut=24, direction=1,
                                                     t_g0=0.0)
    ds2 = open_statistics(str(leg2)).items["fe"]
    assert 20200101 in ds2.coords["window"].values.tolist()
    assert int(ds2["count"].sel(window=20200101, direction=0).sum()) == 1
    assert int(ds2["count"].sel(window=20200102).sum()) == 0
    assert int(ds2["count_outside"].sum()) == 0

    ds_u = open_statistics(str(uncut)).items["fe"]
    ds_m = open_statistics(str(merged)).items["fe"]
    assert np.array_equal(ds_m["window"].values, ds_u["window"].values)
    for name in ("count", "failed", "unresolved", "from_start",
                 "count_outside", "failed_outside", "unresolved_outside", "from_start_outside"):
        assert np.array_equal(ds_m[name].values, ds_u[name].values), name


def test_look_back_at_step_0_and_on_an_empty_leg(tmp_path):
    fpath = _write_lat_field(tmp_path / "lat.nc",
                             lon_edges=(2.875, 7.125, 0.25), lat_edges=(2.875, 7.125, 0.25))
    holds = [{"offset": 0.5, "days": 2.0, "hold": "side", "candidate": "first", "log": False}]
    item = _scenario_item(holds, by=("hold", "window"), window="daily", log=False)
    sec = _exact_grid_section(fpath, item, windows={"daily": {"every": "1D"}})
    case = synth.case_2d(n_time=10, calendar="standard", t0="2020-01-01T00:00:00")
    num = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    from kelp.readers import time_axis_epoch
    epoch = time_axis_epoch(case.ds)
    st0 = _mk_state([5.0], [4.75]).replace(failure_reason=None)

    # Start at step 0 with look-back L=48: clamped at 0 -> no windows before 20200101
    store_s0 = tmp_path / "s0_stats.zarr"
    stats_s0 = synth.stats_for(dict(sec, output_path=str(store_s0)), case, tmp_path / "s0",
                               n_particles=1, planned_steps=3, numerics=num)
    stats_s0.begin(mesh=case.mesh, state=st0, mode=case.mode, numerics=num, t_g0=0.0,
                   on_axis=True, epoch=epoch, dt=3600.0, direction=1, start_step_i=0,
                   n_steps=3, particle_offset=0, realization_id=0)
    for g in range(3):
        stats_s0.update(st0, st0, g)
    stats_s0.commit(2)
    ds_s0 = open_statistics(str(store_s0)).items["fe"]
    assert ds_s0.coords["window"].values.tolist() == [20200101]

    # Empty leg starting at step 0 (n_steps=0): keeps NO window despite L=48
    store_e0 = tmp_path / "empty0_stats.zarr"
    stats_e0 = synth.stats_for(dict(sec, output_path=str(store_e0)), case, tmp_path / "empty0",
                               n_particles=1, planned_steps=0, numerics=num)
    stats_e0.begin(mesh=case.mesh, state=st0, mode=case.mode, numerics=num, t_g0=0.0,
                   on_axis=True, epoch=epoch, dt=3600.0, direction=1, start_step_i=0,
                   n_steps=0, particle_offset=0, realization_id=0)
    stats_e0.commit(None)
    assert open_statistics(str(store_e0)).items["fe"].coords["window"].values.size == 0

    # Resumed empty leg starting at step 3 (n_steps=0, with restart from step 2): keeps NO window
    payload_s0 = stats_s0.commit(2)
    rpath_s0 = tmp_path / "s0_restart.nc"
    write_restart_file(str(rpath_s0), st0, 2, 0, statistics=payload_s0)
    loaded_s0 = load_restart(str(rpath_s0))["statistics"]
    store_e = tmp_path / "empty_stats.zarr"
    stats_e = synth.stats_for(dict(sec, output_path=str(store_e)), case, tmp_path / "empty",
                              n_particles=1, planned_steps=3, numerics=num,
                              start_step_i=3, restart=loaded_s0)
    stats_e.preflight(state=st0, mesh=case.mesh, mode=case.mode, numerics=num, ds=case.ds,
                      sim_time_start=3 * 3600.0, start_time_idx=0, file_times=case.file_times,
                      n_time_total=10, on_exhausted="stop", temporal_interp=True, dt=3600.0,
                      direction=1, start_step_i=3, n_steps=0, particle_offset=0, realization_id=0)
    stats_e.begin(mesh=case.mesh, state=st0, mode=case.mode, numerics=num, t_g0=0.0,
                  on_axis=True, epoch=epoch, dt=3600.0, direction=1, start_step_i=3,
                  n_steps=0, particle_offset=0, realization_id=0)
    stats_e.commit(None)
    ds_e = open_statistics(str(store_e)).items["fe"]
    assert ds_e.coords["window"].values.size == 0


def test_look_back_in_a_backward_run(tmp_path):
    fpath = _write_lat_field(tmp_path / "lat.nc",
                             lon_edges=(2.875, 7.125, 0.25), lat_edges=(2.875, 7.125, 0.25))
    holds = [{"offset": 0.5, "days": 2.5 / 24.0, "hold": "side", "candidate": "first", "log": True}]
    item = _scenario_item(holds, by=("hold", "level", "direction", "window"), window="daily")
    sec = _exact_grid_section(fpath, item, windows={"daily": {"every": "1D"}})
    # Backward run starting at 2020-01-03 00:00 (2 * 86400 s):
    # step 23 runs 2020-01-02 01:00 -> 2020-01-02 00:00, pass at (23, 0.5) = 2020-01-02 00:30 (day 2)
    # leg 2 starts at step 24 (2020-01-02 00:00 -> 2020-01-01 23:00, day 1), confirms at step 25 end
    lats = [4.75] * 23 + [5.25, 5.75, 5.75, 5.75, 5.75, 5.75]
    uncut, leg1, leg2, merged = _run_two_legs_manual(
        tmp_path, sec, lats, cut=24, direction=-1, t_g0=2.0 * 86400.0)
    ds2 = open_statistics(str(leg2)).items["fe"]
    assert 20200102 in ds2.coords["window"].values.tolist()
    assert int(ds2["count"].sel(window=20200102, direction=1).sum()) == 1
    assert int(ds2["count"].sel(window=20200102, direction=0).sum()) == 0
    assert int(ds2["count_outside"].sum()) == 0

    ds_u = open_statistics(str(uncut)).items["fe"]
    ds_m = open_statistics(str(merged)).items["fe"]
    assert np.array_equal(ds_m["window"].values, ds_u["window"].values)
    assert np.array_equal(ds_m["count"].values, ds_u["count"].values)


def test_hold_events_with_two_label_layers(tmp_path):
    fpath = _write_lat_field(tmp_path / "lat.nc",
                             lon_edges=(2.875, 7.125, 0.25), lat_edges=(2.875, 7.125, 0.25))
    # 2-layer label file on matching grid: layer 0 has label 1 everywhere;
    # layer 1 has label 0 for lon < 5.0 and -1 (outside) for lon >= 5.0
    lon_e = np.arange(2.875, 7.125 + 0.125, 0.25)
    lat_e = np.arange(2.875, 7.125 + 0.125, 0.25)
    lon_c = 0.5 * (lon_e[:-1] + lon_e[1:])
    lat_c = 0.5 * (lat_e[:-1] + lat_e[1:])
    xx, _yy = np.meshgrid(lon_c, lat_c)
    ldata = np.empty((2, lat_c.size, lon_c.size), dtype=np.int32)
    ldata[0] = 1
    ldata[1] = np.where(xx < 5.0, 0, -1)
    lpath = tmp_path / "lab2.nc"
    xr.Dataset({"label": (("layer", "lat", "lon"), ldata)},
               coords={"lon": lon_c, "lat": lat_c}).to_netcdf(lpath)

    holds = [{"offset": 0.5, "days": 0.0, "hold": "side", "candidate": "first", "log": False}]
    item = _scenario_item(holds, by=("hold", "label"), labels="l2", log=False)
    sec = _exact_grid_section(
        fpath, item,
        labels={"l2": {"grid": "g", "file": str(lpath), "var": "label"}},
    )
    # p0 at lon=4.5 (inside both layers: layer 0 -> 1, layer 1 -> 0)
    # p1 at lon=5.5 (layer 0 -> 1, layer 1 -> -1 outside!)
    store, stats = _drive_track_seq(
        tmp_path, sec,
        [[4.75, 4.75], [5.25, 5.25], [5.75, 5.75]],
        lons_seq=[[4.5, 5.5]] * 3,
    )
    ds = open_statistics(str(store)).items["fe"]
    assert ds["count"].dims == ("hold", "layer", "label")
    assert ds["count"].values[0, 0, 1] == 2    # both p0 and p1 in layer 0 label 1
    assert ds["count"].values[0, 1, 0] == 1    # only p0 in layer 1 label 0
    assert ds["count_outside"].dims == ("layer",)
    assert ds["count_outside"].values.tolist() == [0, 1]   # p1 outside layer 1 only
    # multiplicity of count includes the 2 layers: 1 field * 1 level * 2 dirs * 2 layers = 4
    accs = {a.name: a for a in stats.item("fe").accumulators()}
    assert accs["count"].multiplicity == 4


def test_resume_with_a_smaller_capacity_than_the_restart_holds_is_refused(tmp_path):
    fpath = _write_lat_field(tmp_path / "lat.nc",
                             lon_edges=(2.875, 7.125, 0.25), lat_edges=(2.875, 7.125, 0.25))
    holds = [{"offset": 0.5, "days": 5.0 / 24.0, "hold": "side", "candidate": "first", "log": False}]
    sec_big = _exact_grid_section(fpath, _scenario_item(holds, log=False, pending_capacity=1.0))
    # 4 particles, 3 of them have pending passes
    lats = [[4.75, 4.75, 4.75, 4.75], [5.25, 5.25, 5.25, 4.75], [5.75, 5.75, 5.75, 4.75]]
    _, stats1 = _drive_track_seq(tmp_path / "leg1", sec_big, lats)
    payload = stats1.commit(1)
    rpath = tmp_path / "leg1_restart.nc"
    st_end = _mk_state([5.0] * 4, lats[-1])
    write_restart_file(str(rpath), st_end, 1, 0, statistics=payload)
    loaded = load_restart(str(rpath))["statistics"]

    # Resume with pending_capacity=0.5 (capacity 2 records for 4 particles, needs 3)
    sec_small = _exact_grid_section(fpath, _scenario_item(holds, log=False, pending_capacity=0.5))
    case = synth.case_2d(n_time=6)
    num = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    stats2 = synth.stats_for(sec_small, case, tmp_path / "leg2", n_particles=4, planned_steps=2,
                             numerics=num, start_step_i=2, restart=loaded)
    st_res = st_end.replace(failure_reason=None)
    stats2.preflight(state=st_res, mesh=case.mesh, mode=case.mode, numerics=num, ds=case.ds,
                     sim_time_start=2 * 3600.0, start_time_idx=0, file_times=case.file_times,
                     n_time_total=6, on_exhausted="stop", temporal_interp=True, dt=3600.0,
                     direction=1, start_step_i=2, n_steps=1, particle_offset=0, realization_id=0)
    with pytest.raises(ValueError) as exc:
        stats2.begin(mesh=case.mesh, state=st_res, mode=case.mode, numerics=num, t_g0=0.0,
                     on_axis=True, epoch=None, dt=3600.0, direction=1, start_step_i=2,
                     n_steps=1, particle_offset=0, realization_id=0)
    msg = str(exc.value)
    assert "pending_capacity" in msg and "needs 3" in msg


def test_resume_converts_pending_particles_to_local_indices(tmp_path):
    fpath = _write_lat_field(tmp_path / "lat.nc",
                             lon_edges=(2.875, 7.125, 0.25), lat_edges=(2.875, 7.125, 0.25))
    holds = [{"offset": 0.5, "days": 2.5 / 24.0, "hold": "side", "candidate": "first", "log": True}]
    sec = _exact_grid_section(fpath, _scenario_item(holds))
    # Shard with particle_offset=100, 2 particles (global 100, 101)
    lats = [[4.75, 4.75], [5.25, 5.25], [5.75, 4.75]]
    _, stats1 = _drive_track_seq(tmp_path / "s1", sec, lats, particle_offset=100)
    payload = stats1.commit(1)
    rpath = tmp_path / "s1_restart.nc"
    st_end = _mk_state([5.0, 5.0], lats[-1])
    write_restart_file(str(rpath), st_end, 1, 0, particle_offset=100, statistics=payload)
    loaded = load_restart(str(rpath))["statistics"]
    assert loaded["arrays"]["fe"]["pending_particle"].tolist() == [100]

    # Valid resume at offset 100 confirms global particle 100
    case = synth.case_2d(n_time=8)
    num = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    store2 = tmp_path / "s2_stats.zarr"
    stats2 = synth.stats_for(dict(sec, output_path=str(store2)), case, tmp_path / "s2",
                             n_particles=2, particle_offset=100, planned_steps=2,
                             numerics=num, start_step_i=2, restart=loaded)
    st_r = st_end.replace(failure_reason=None)
    stats2.preflight(state=st_r, mesh=case.mesh, mode=case.mode, numerics=num, ds=case.ds,
                     sim_time_start=2 * 3600.0, start_time_idx=0, file_times=case.file_times,
                     n_time_total=8, on_exhausted="stop", temporal_interp=True, dt=3600.0,
                     direction=1, start_step_i=2, n_steps=3, particle_offset=100, realization_id=0)
    stats2.begin(mesh=case.mesh, state=st_r, mode=case.mode, numerics=num, t_g0=0.0,
                 on_axis=True, epoch=None, dt=3600.0, direction=1, start_step_i=2,
                 n_steps=3, particle_offset=100, realization_id=0)
    for g in range(2, 5):
        stats2.update(st_r, st_r, g)
    stats2.commit(4)
    hrows = _collect_rows(open_statistics(str(store2)), "fe", "holds")
    assert hrows["particle"].tolist() == [100]

    # Corrupt pending_particle to 99 (outside [100, 102)): refused
    bad_loaded = load_restart(str(rpath))["statistics"]
    bad_loaded["arrays"]["fe"]["pending_particle"] = np.array([99], dtype=np.int64)
    stats_bad = synth.stats_for(sec, case, tmp_path / "sbad", n_particles=2, particle_offset=100,
                                planned_steps=2, numerics=num, start_step_i=2, restart=bad_loaded)
    stats_bad.preflight(state=st_r, mesh=case.mesh, mode=case.mode, numerics=num, ds=case.ds,
                        sim_time_start=2 * 3600.0, start_time_idx=0, file_times=case.file_times,
                        n_time_total=8, on_exhausted="stop", temporal_interp=True, dt=3600.0,
                        direction=1, start_step_i=2, n_steps=1, particle_offset=100,
                        realization_id=0)
    with pytest.raises(ValueError, match="belong to other particles"):
        stats_bad.begin(mesh=case.mesh, state=st_r, mode=case.mode, numerics=num, t_g0=0.0,
                        on_axis=True, epoch=None, dt=3600.0, direction=1, start_step_i=2,
                        n_steps=1, particle_offset=100, realization_id=0)


def test_pending_records_carry_properties_only_for_logged_holds(tmp_path):
    fpath = _write_lat_field(tmp_path / "lat.nc",
                             lon_edges=(2.875, 7.125, 0.25), lat_edges=(2.875, 7.125, 0.25))
    holds = [{"offset": 0.5, "days": 5.0 / 24.0, "hold": "side", "candidate": "first", "log": True}]
    item = _scenario_item(holds, stream=True, log=False, log_properties=["thetao"],
                          pending_capacity=1.0)
    sec = _exact_grid_section(fpath, item, variables=["thetao"])
    case = synth.case_2d(n_time=6, scalars=True)
    num = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    stats = synth.stats_for(sec, case, tmp_path, n_particles=10, planned_steps=2, numerics=num)
    fe = stats.item("fe")
    # 6 * E * P (bands) + 1 * E * K * P (done uint8) + C * 58 (no prop_thetao!)
    assert fe.state_bytes(10) == 6 * 10 + 1 * 10 + 10 * 58
    st0 = _mk_state([5.0] * 10, [4.75] * 10).replace(failure_reason=None)
    stats.begin(mesh=case.mesh, state=st0, mode=case.mode, numerics=num, t_g0=0.0,
                on_axis=True, epoch=None, dt=3600.0, direction=1, start_step_i=0,
                n_steps=2, particle_offset=0, realization_id=0)
    sout = fe.state_out()
    assert "pending_prop_thetao" not in sout
    wout = fe.write_open_state()
    assert "prop_thetao" not in wout


def test_no_buffer_when_every_hold_has_days_0(tmp_path):
    fpath = _write_lat_field(tmp_path / "lat.nc",
                             lon_edges=(2.875, 7.125, 0.25), lat_edges=(2.875, 7.125, 0.25))
    holds = [{"offset": 0.5, "days": 0.0, "hold": "side", "candidate": "first", "log": True}]
    sec = _exact_grid_section(fpath, _scenario_item(holds, pending_capacity=2.0))
    store, stats = _drive_track_seq(tmp_path, sec, [[4.75] * 10, [5.25] * 10, [5.75] * 10])
    ds = open_statistics(str(store)).items["fe"]
    assert ds.attrs["pending_capacity_records"] == 0
    assert ds.attrs["pending_high_water"] == 0
    assert ds.attrs["pending_now"] == 0
    # state_bytes has bands (6*P) + done (1*P) and NO pending buffer term
    assert stats.item("fe").state_bytes(10) == 6 * 10 + 1 * 10


def test_look_back_does_not_change_a_shared_window_item(tmp_path):
    fpath = _write_lat_field(tmp_path / "lat.nc",
                             lon_edges=(2.875, 7.125, 0.25), lat_edges=(2.875, 7.125, 0.25))
    holds = [{"offset": 0.5, "days": 2.5 / 24.0, "hold": "side", "candidate": "first", "log": False}]
    fe_item = _scenario_item(holds, by=("hold", "window"), window="daily", log=False)
    cnt_item = {"name": "cnt", "type": "counts", "by": ["window"], "window": "daily"}
    x_item = {
        "name": "x", "type": "crossings", "by": ["line", "window"], "window": "daily",
        "lines": {"inline": [{"name": "lat5", "coords": [[3.0, 5.0], [7.0, 5.0]]}]},
    }
    sec = {
        "grids": {"g": {"lonlat": {"lon": [2.875, 7.125, 0.25], "lat": [2.875, 7.125, 0.25]}}},
        "fields": {"lat": {"grid": "g", "file": str(fpath), "var": "f"}},
        "windows": {"daily": {"every": "1D"}},
        "items": [fe_item, cnt_item, x_item],
    }
    lats = [4.75] * 23 + [5.25, 5.75, 5.75, 5.75, 5.75, 5.75]
    _u, _l1, leg2, _m = _run_two_legs_manual(tmp_path, sec, lats, cut=24, direction=1, t_g0=0.0)
    res2 = open_statistics(str(leg2))
    # field_events keeps day 1 (look-back) + day 2; counts and crossings keep day 2 ONLY
    assert res2.items["fe"].coords["window"].values.tolist() == [20200101, 20200102]
    assert res2.items["cnt"].coords["window"].values.tolist() == [20200102]
    assert res2.items["x"].coords["window"].values.tolist() == [20200102]


def test_capacity_stop_and_resume_with_a_larger_capacity(tmp_path):
    fpath = _write_lat_field(tmp_path / "lat.nc",
                             lon_edges=(2.875, 7.125, 0.25), lat_edges=(2.875, 7.125, 0.25))
    holds = [{"offset": 0.5, "days": 4.0 / 24.0, "hold": "side", "candidate": "first", "log": True}]
    sec_small = _exact_grid_section(fpath, _scenario_item(holds, pending_capacity=0.25))
    sec_big = _exact_grid_section(fpath, _scenario_item(holds, pending_capacity=1.0))

    # 4 particles, 10 steps (0..9):
    # Steps 0..3: all cross level 5.0 (no pass yet); checkpoint at step 3 (0 pending)
    # Step 5: p0 and p1 both pass 5.5 -> needs 2 records, capacity 0.25 * 4 = 1 -> ValueError!
    lats = [
        [4.75, 4.75, 4.75, 4.75],   # init
        [5.25, 5.25, 4.75, 4.75],   # step 0
        [5.25, 5.25, 4.75, 4.75],   # step 1
        [5.25, 5.25, 4.75, 4.75],   # step 2
        [5.25, 5.25, 4.75, 4.75],   # step 3 (checkpoint here)
        [5.25, 5.25, 4.75, 4.75],   # step 4
        [5.75, 5.75, 4.75, 4.75],   # step 5 -> 2 passes!
        [5.75, 5.75, 4.75, 4.75],   # step 6
        [5.75, 5.75, 4.75, 4.75],   # step 7
        [5.75, 5.75, 4.75, 4.75],   # step 8
        [5.75, 5.75, 4.75, 4.75],   # step 9 -> confirmed at step 9
    ]
    n_steps = 10
    case = synth.case_2d(n_time=n_steps + 2)
    num = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)

    def _st(t):
        return _mk_state([5.0] * 4, lats[t]).replace(failure_reason=None)

    # Uncut reference with capacity 1.0
    uncut_path, _ = _drive_track_seq(tmp_path / "uncut", sec_big, lats)

    # Run with capacity 0.25, checkpoint at step 3, stop at step 5
    leg1_path = tmp_path / "leg1_stats.zarr"
    rpath = tmp_path / "leg1_restart.nc"
    st1 = synth.stats_for(dict(sec_small, output_path=str(leg1_path)), case, tmp_path / "l1",
                          n_particles=4, planned_steps=n_steps, numerics=num)
    st1.begin(mesh=case.mesh, state=_st(0), mode=case.mode, numerics=num, t_g0=0.0,
              on_axis=True, epoch=None, dt=3600.0, direction=1, start_step_i=0,
              n_steps=n_steps, particle_offset=0, realization_id=0)
    for g in range(4):
        st1.update(_st(g), _st(g + 1), g)
    payload = st1.commit(3)
    write_restart_file(str(rpath), _st(4), 3, 0, statistics=payload)
    st1.update(_st(4), _st(5), 4)
    with pytest.raises(ValueError) as exc:
        st1.update(_st(5), _st(6), 5)
    msg = str(exc.value)
    assert "pending_capacity" in msg and "2" in msg and "step 5" in msg

    # Resume from step-3 checkpoint with pending_capacity 1.0 and complete steps 4..9
    loaded = load_restart(str(rpath))["statistics"]
    leg2_path = tmp_path / "leg2_stats.zarr"
    st2 = synth.stats_for(dict(sec_big, output_path=str(leg2_path)), case, tmp_path / "l2",
                          n_particles=4, planned_steps=n_steps, numerics=num,
                          start_step_i=4, restart=loaded)
    st2.preflight(state=_st(4), mesh=case.mesh, mode=case.mode, numerics=num, ds=case.ds,
                  sim_time_start=4 * 3600.0, start_time_idx=0, file_times=case.file_times,
                  n_time_total=n_steps + 2, on_exhausted="cycle", temporal_interp=True,
                  dt=3600.0, direction=1, start_step_i=4, n_steps=n_steps - 4,
                  particle_offset=0, realization_id=0)
    st2.begin(mesh=case.mesh, state=_st(4), mode=case.mode, numerics=num, t_g0=0.0,
              on_axis=True, epoch=None, dt=3600.0, direction=1, start_step_i=4,
              n_steps=n_steps - 4, particle_offset=0, realization_id=0)
    for g in range(4, n_steps):
        st2.update(_st(g), _st(g + 1), g)
    st2.commit(n_steps - 1)

    merged_path = tmp_path / "merged_stats.zarr"
    concat_statistics([str(leg1_path), str(leg2_path)], str(merged_path), kind="legs")
    res_u = open_statistics(str(uncut_path))
    res_m = open_statistics(str(merged_path))
    for name in ("count", "failed", "unresolved", "from_start",
                 "count_outside", "failed_outside", "unresolved_outside", "from_start_outside"):
        assert np.array_equal(res_m.items["fe"][name].values, res_u.items["fe"][name].values)
    hu = _collect_rows(res_u, "fe", "holds")
    hm = _collect_rows(res_m, "fe", "holds")
    for col in hu:
        assert np.array_equal(hm[col], hu[col]), col


def test_headroom_with_and_without_direction(tmp_path):
    fpath = _write_lat_field(tmp_path / "lat.nc",
                             lon_edges=(2.875, 7.125, 0.25), lat_edges=(2.875, 7.125, 0.25))
    holds = [
        {"offset": 0.25, "days": 0.0, "hold": "side", "candidate": "first", "log": False},
        {"offset": 0.50, "days": 0.0, "hold": "side", "candidate": "first", "log": False},
    ]
    # Pick headroom scope * weight_term so direction unlisted (mult 2) overflows 2**63 while
    # direction listed (mult 1) passes! (Also need outside array to pass or test count specifically.)
    # Choose 1 hold, 1 level, 1 field:
    #   by=[hold, level, direction] -> count mult=1, outside mult=2
    #   by=[hold, level]            -> count mult=2, outside mult=2
    # Better: use by=[hold, level, direction, window] vs by=[hold, level, window] so window
    # bounds count (step_bound=25) while outside has no step_bound; wait: then outside is larger!
    # Instead test directly via accumulators_for AND via preflight refusal on count!
    case = synth.case_2d(n_time=6)
    num = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    weights_spec = {"quantum": 1.0, "units": "kg"}

    sec_no_dir = _exact_grid_section(
        fpath, _scenario_item(holds, levels=[4.5, 5.0, 5.5], by=("hold",), log=False, weighted=True),
        weights=weights_spec, headroom={"particles": 1000, "steps": 1000},
    )
    sec_with_dir = _exact_grid_section(
        fpath, _scenario_item(holds, levels=[4.5, 5.0, 5.5], by=("hold", "direction"), log=False,
                              weighted=True),
        weights=weights_spec, headroom={"particles": 1000, "steps": 1000},
    )
    st_nd = synth.stats_for(sec_no_dir, case, tmp_path / "nd", n_particles=2, planned_steps=2,
                            numerics=num, particle_weights=np.array([10.0, 10.0]))
    st_wd = synth.stats_for(sec_with_dir, case, tmp_path / "wd", n_particles=2, planned_steps=2,
                            numerics=num, particle_weights=np.array([10.0, 10.0]))
    # 2 holds, 1 field, 3 levels:
    # without direction (by=[hold]): count mult = 1 * 3 * 2 = 6; outside mult = 2 * 2 * 1 * 3 = 12
    # with direction (by=[hold, direction]): count mult = 1 * 3 * 1 = 3; outside mult = 12
    from kelp.statistics.clock import StatsClock
    clk = StatsClock(0.0, 3600.0, 1)
    a_nd = {a.name: a for a in st_nd.item("fe").accumulators_for(10, clk, 1000, {})}
    a_wd = {a.name: a for a in st_wd.item("fe").accumulators_for(10, clk, 1000, {})}
    assert a_nd["count"].multiplicity == 6 and a_nd["weight"].max_term == 10
    assert a_wd["count"].multiplicity == 3 and a_wd["weight"].max_term == 10
    assert a_nd["count_outside"].multiplicity == 12 and a_nd["count_outside"].step_bound is None
    assert a_wd["count_outside"].multiplicity == 12

    # Preflight refusal when scope * mult * weight_term >= 2**63, accepted when reduced
    big_w = np.array([float(10 ** 12), float(10 ** 12)])
    sec_refuse = _exact_grid_section(
        fpath, _scenario_item(holds, levels=[4.5, 5.0, 5.5], by=("hold",), log=False, weighted=True),
        weights=weights_spec, headroom={"particles": 10 ** 4, "steps": 10 ** 3},
    )
    # 10^4 * 10^3 * 12 * 10^12 = 1.2e20 >= 2**63 (~9.22e18) -> refused!
    st_ref = synth.stats_for(sec_refuse, case, tmp_path / "ref", n_particles=2, planned_steps=2,
                             numerics=num, particle_weights=big_w)
    init = _mk_state([5.0, 5.0], [5.0, 5.0]).replace(failure_reason=None)
    with pytest.raises(ValueError, match="2\\*\\*63"):
        st_ref.preflight(state=init, mesh=case.mesh, mode=case.mode, numerics=num, ds=case.ds,
                         sim_time_start=None, start_time_idx=0, file_times=case.file_times,
                         n_time_total=6, on_exhausted="stop", temporal_interp=True, dt=3600.0,
                         direction=1, start_step_i=0, n_steps=2, particle_offset=0,
                         realization_id=0)


def test_weighted_twins(tmp_path):
    fpath = _write_lat_field(
        tmp_path / "lat.nc",
        lon_edges=(2.875, 7.125, 0.25), lat_edges=(2.875, 7.125, 0.25),
        lat_mask=lambda x, y: (y >= 4.0) & (y <= 6.0),
    )
    holds = [{"offset": 0.5, "days": 2.5 / 24.0, "hold": "side", "candidate": "first", "log": False}]
    item = _scenario_item(holds, by=("hold", "direction", "depth"), depth_bins="d",
                          log=False, weighted=True)
    sec = _exact_grid_section(
        fpath, item,
        depth_bins={"d": [0.0, 10.0]},
        weights={"quantum": 0.5, "units": "kg"},
    )
    # particle 0 (w=2.0, q=4): confirmed inside; particle 1 (w=3.5, q=7): confirmed outside (z=20)
    # particle 2 (w=1.5, q=3): failed inside; particle 3 (w=5.0, q=10): unresolved by gap inside;
    # particle 4 (w=2.5, q=5): from_start inside
    lats = [
        [4.75, 4.75, 4.75, 4.75, 5.25],
        [5.25, 5.25, 5.25, 5.25, 5.75],
        [5.75, 5.75, 5.75, 5.75, 5.75],
        [5.75, 5.75, 4.75, 6.50, 5.75],
        [5.75, 5.75, 4.75, 6.50, 5.75],
        [5.75, 5.75, 4.75, 6.50, 5.75],
    ]
    zs = [[5.0, 20.0, 5.0, 5.0, 5.0]] * 6
    w = np.array([2.0, 3.5, 1.5, 5.0, 2.5])
    store, _ = _drive_track_seq(tmp_path, sec, lats, z_seq=zs, particle_weights=w, three_d=True)
    res = open_statistics(str(store))
    ds = res.items["fe"]
    raw = read_generation(str(store))["dense"]["fe"]
    assert raw["weight"][0].dtype == np.int64
    assert int(raw["weight"][0].sum()) == 4
    assert int(raw["count_outside_weight"][0]) == 7
    assert int(raw["failed_weight"][0].sum()) == 3
    assert int(raw["unresolved_weight"][0].sum()) == 10
    assert int(raw["from_start_weight"][0].sum()) == 5
    # Decoded float64 with units
    assert ds["weight"].sum().item() == pytest.approx(2.0)
    assert ds["weight"].attrs["units"] == "kg"
    assert ds["count_outside_weight"].item() == pytest.approx(3.5)
    assert ds["failed_weight"].sum().item() == pytest.approx(1.5)
    assert ds["unresolved_weight"].sum().item() == pytest.approx(5.0)
    assert ds["from_start_weight"].sum().item() == pytest.approx(2.5)


def test_default_empty_by_produces_scalar_counts_and_1d_unresolved_with_weights(tmp_path):
    fpath = _write_lat_field(
        tmp_path / "lat.nc",
        lon_edges=(2.875, 7.125, 0.25), lat_edges=(2.875, 7.125, 0.25),
        lat_mask=lambda x, y: (y >= 4.0) & (y <= 6.0),
    )
    holds = [{"offset": 0.5, "days": 2.5 / 24.0, "hold": "side", "candidate": "first", "log": False}]
    # Omit "by" completely so the default empty by: [] is exercised.
    item_unw = {
        "name": "fe", "type": "field_events", "field": "lat",
        "levels": [5.0], "holds": holds, "log": False,
    }
    sec_unw = _exact_grid_section(fpath, item_unw)
    assert parse_statistics(sec_unw, tmp_path).items[0].by == ()

    item_w = dict(item_unw, weighted=True)
    sec_w = _exact_grid_section(fpath, item_w, weights={"quantum": 0.5, "units": "kg"})
    assert parse_statistics(sec_w, tmp_path).items[0].by == ()

    # 6 particles covering every outcome and every unresolved cause:
    # p0 (w=1.0, q=2): confirmed; p1 (w=1.5, q=3): failed; p2 (w=2.0, q=4): from_start;
    # p3 (w=2.5, q=5): unresolved(gap); p4 (w=3.0, q=6): unresolved(beached);
    # p5 (w=3.5, q=7): unresolved(outside)
    lats = [
        [4.75, 4.75, 5.25, 4.75, 4.75, 4.75],
        [5.25, 5.25, 5.75, 5.25, 5.25, 5.25],
        [5.75, 5.75, 5.75, 5.75, 5.75, 5.75],
        [5.75, 4.75, 5.75, 6.50, 5.75, 5.75],
        [5.75, 4.75, 5.75, 6.50, 5.75, 5.75],
    ]
    statuses = [
        [_ALIVE, _ALIVE, _ALIVE, _ALIVE, _ALIVE, _ALIVE],
        [_ALIVE, _ALIVE, _ALIVE, _ALIVE, _ALIVE, _ALIVE],
        [_ALIVE, _ALIVE, _ALIVE, _ALIVE, _ALIVE, _ALIVE],
        [_ALIVE, _ALIVE, _ALIVE, _ALIVE, _BEACHED, _OUTSIDE],
        [_ALIVE, _ALIVE, _ALIVE, _ALIVE, _BEACHED, _OUTSIDE],
    ]
    weights = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5])

    store_unw, _ = _drive_track_seq(tmp_path / "unw", sec_unw, lats, statuses_seq=statuses)
    ds_unw = open_statistics(str(store_unw)).items["fe"]
    for name in ("count", "failed", "from_start",
                 "count_outside", "failed_outside", "unresolved_outside", "from_start_outside"):
        assert ds_unw[name].dims == () and ds_unw[name].shape == (), name
    assert ds_unw["unresolved"].dims == ("cause",) and ds_unw["unresolved"].shape == (3,)
    assert "weight" not in ds_unw
    assert int(ds_unw["count"].item()) == 1
    assert int(ds_unw["failed"].item()) == 1
    assert int(ds_unw["from_start"].item()) == 1
    assert ds_unw["unresolved"].values.tolist() == [1, 1, 1]

    store_w, _ = _drive_track_seq(
        tmp_path / "w", sec_w, lats, statuses_seq=statuses, particle_weights=weights)
    ds_w = open_statistics(str(store_w)).items["fe"]
    raw_w = read_generation(str(store_w))["dense"]["fe"]
    for name in ("count", "failed", "from_start",
                 "weight", "failed_weight", "from_start_weight",
                 "count_outside", "failed_outside", "unresolved_outside", "from_start_outside",
                 "count_outside_weight", "failed_outside_weight",
                 "unresolved_outside_weight", "from_start_outside_weight"):
        assert ds_w[name].dims == () and ds_w[name].shape == (), name
    for name in ("unresolved", "unresolved_weight"):
        assert ds_w[name].dims == ("cause",) and ds_w[name].shape == (3,), name

    assert int(ds_w["count"].item()) == 1
    assert int(ds_w["failed"].item()) == 1
    assert int(ds_w["from_start"].item()) == 1
    assert ds_w["unresolved"].values.tolist() == [1, 1, 1]
    assert int(raw_w["weight"][0]) == 2
    assert int(raw_w["failed_weight"][0]) == 3
    assert int(raw_w["from_start_weight"][0]) == 4
    assert raw_w["unresolved_weight"][0].tolist() == [5, 6, 7]
    assert ds_w["weight"].item() == pytest.approx(1.0)
    assert ds_w["weight"].attrs["units"] == "kg"
    assert ds_w["failed_weight"].item() == pytest.approx(1.5)
    assert ds_w["from_start_weight"].item() == pytest.approx(2.0)
    assert ds_w["unresolved_weight"].sel(cause="gap").item() == pytest.approx(2.5)
    assert ds_w["unresolved_weight"].sel(cause="beached").item() == pytest.approx(3.0)
    assert ds_w["unresolved_weight"].sel(cause="outside").item() == pytest.approx(3.5)
    assert ds_w["unresolved_weight"].attrs["units"] == "kg"
    for name in ("count_outside", "failed_outside", "unresolved_outside", "from_start_outside"):
        assert int(ds_w[name].item()) == 0
        assert ds_w[f"{name}_weight"].item() == pytest.approx(0.0)


def test_more_than_eight_holds_use_uint16_done_bitmask(tmp_path):
    fpath = _write_lat_field(tmp_path / "lat.nc",
                             lon_edges=(2.875, 7.125, 0.25), lat_edges=(2.875, 7.125, 0.25))
    # 10 holds: indices 0..7 confirm immediately on step 0 (bits 0..7);
    # indices 8 and 9 use candidate: any and days > 0 (bits 8 and 9 in uint16).
    holds = [
        {"offset": round(0.025 * (j + 1), 4), "days": 0.0,
         "hold": "side", "candidate": "first", "log": False}
        for j in range(8)
    ] + [
        {"offset": 0.5, "days": 2.5 / 24.0, "hold": "offset", "candidate": "any", "log": False},
        {"offset": 0.5, "days": 3.5 / 24.0, "hold": "offset", "candidate": "any", "log": True},
    ]
    sec = _exact_grid_section(
        fpath, _scenario_item(holds, log=True, pending_capacity=4.0),
    )

    # 2 particles, 9 steps (0..8), cut for restart after step 1 (cut=2) while bits 0..9 are all set:
    # p0: passes 5.5 at (1, 0.5), holds through step 3 (hold 8 confirms, bit 8 stays set),
    #     returns at (4, 0.5) (hold 9 fails, bit 9 cleared while bit 8 stays set),
    #     re-passes at (5, 0.5) (hold 8 blocked by bit 8; hold 9 re-admitted), holds to confirm at step 8.
    # p1: passes 5.5 at (1, 0.5), returns at (2, 0.5) (holds 8 and 9 fail, bits 8 and 9 cleared),
    #     re-passes at (3, 0.5), holds to confirm hold 8 at step 5 and hold 9 at step 6.
    lats = [
        [4.75, 4.75],
        [5.25, 5.25],
        [5.75, 5.75],
        [5.75, 5.25],
        [5.75, 5.75],
        [5.25, 5.75],
        [5.75, 5.75],
        [5.75, 5.75],
        [5.75, 5.75],
        [5.75, 5.75],
    ]
    n_p, n_steps, cut = 2, 9, 2
    case = synth.case_2d(n_time=n_steps + 2)
    num = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)

    def _st(t):
        return _mk_state([5.0, 5.0], lats[t]).replace(failure_reason=None)

    # Uncut run
    uncut_path = tmp_path / "uncut_stats.zarr"
    st_u = synth.stats_for(dict(sec, output_path=str(uncut_path)), case, tmp_path / "u",
                           n_particles=n_p, planned_steps=n_steps, numerics=num)
    fe_u = st_u.item("fe")
    # state_bytes: 6*E*P (bands) + 2*E*K*P (uint16 done) + cap*58 (no log_properties)
    assert fe_u.state_bytes(10) == 6 * 10 + 2 * 10 + 40 * 58
    st_u.begin(mesh=case.mesh, state=_st(0), mode=case.mode, numerics=num, t_g0=0.0,
               on_axis=True, epoch=None, dt=3600.0, direction=1, start_step_i=0,
               n_steps=n_steps, particle_offset=0, realization_id=0)
    assert fe_u._done.dtype == np.uint16
    for g in range(n_steps):
        st_u.update(_st(g), _st(g + 1), g)
    st_u.commit(n_steps - 1)

    # Leg 1 (steps 0..1) + restart round trip of uint16 done with bits 8 and 9 set
    leg1_path = tmp_path / "leg1_stats.zarr"
    st_1 = synth.stats_for(dict(sec, output_path=str(leg1_path)), case, tmp_path / "l1",
                           n_particles=n_p, planned_steps=n_steps, numerics=num)
    st_1.begin(mesh=case.mesh, state=_st(0), mode=case.mode, numerics=num, t_g0=0.0,
               on_axis=True, epoch=None, dt=3600.0, direction=1, start_step_i=0,
               n_steps=cut, particle_offset=0, realization_id=0)
    for g in range(cut):
        st_1.update(_st(g), _st(g + 1), g)
    payload = st_1.commit(cut - 1)
    rpath = tmp_path / "leg1_restart.nc"
    write_restart_file(str(rpath), _st(cut), cut - 1, 0, statistics=payload)
    loaded = load_restart(str(rpath))["statistics"]
    assert loaded["arrays"]["fe"]["done"].dtype == np.uint16
    assert loaded["arrays"]["fe"]["done"].tolist() == [[[0x03FF]], [[0x03FF]]]

    # Leg 2 (steps 2..8) resumed from restart
    leg2_path = tmp_path / "leg2_stats.zarr"
    st_2 = synth.stats_for(dict(sec, output_path=str(leg2_path)), case, tmp_path / "l2",
                           n_particles=n_p, planned_steps=n_steps, numerics=num,
                           start_step_i=cut, restart=loaded)
    st_2.preflight(state=_st(cut), mesh=case.mesh, mode=case.mode, numerics=num, ds=case.ds,
                   sim_time_start=cut * 3600.0, start_time_idx=0, file_times=case.file_times,
                   n_time_total=n_steps + 2, on_exhausted="cycle", temporal_interp=True,
                   dt=3600.0, direction=1, start_step_i=cut, n_steps=n_steps - cut,
                   particle_offset=0, realization_id=0)
    st_2.begin(mesh=case.mesh, state=_st(cut), mode=case.mode, numerics=num, t_g0=0.0,
               on_axis=True, epoch=None, dt=3600.0, direction=1, start_step_i=cut,
               n_steps=n_steps - cut, particle_offset=0, realization_id=0)
    assert st_2.item("fe")._done.dtype == np.uint16
    assert st_2.item("fe")._done.tolist() == [[[0x03FF]], [[0x03FF]]]
    for g in range(cut, n_steps):
        st_2.update(_st(g), _st(g + 1), g)
    st_2.commit(n_steps - 1)

    merged_path = tmp_path / "merged_stats.zarr"
    concat_statistics([str(leg1_path), str(leg2_path)], str(merged_path), kind="legs")

    res_u = open_statistics(str(uncut_path))
    res_m = open_statistics(str(merged_path))
    ds_u = res_u.items["fe"]
    ds_m = res_m.items["fe"]

    # Exact counts on holds 8 and 9 (and all 10 holds match uncut vs merged legs)
    assert ds_u["count"].values[8, 0, :].tolist() == [2, 0]
    assert ds_u["failed"].values[8, 0, :].tolist() == [1, 0]
    assert ds_u["count"].values[9, 0, :].tolist() == [2, 0]
    assert ds_u["failed"].values[9, 0, :].tolist() == [2, 0]
    assert int(ds_u["unresolved"].values[9].sum()) == 0
    assert int(ds_u["from_start"].values[9].sum()) == 0
    for name in ("count", "failed", "unresolved", "from_start"):
        assert np.array_equal(ds_m[name].values, ds_u[name].values), name

    hu = _collect_rows(res_u, "fe", "holds")
    hm = _collect_rows(res_m, "fe", "holds")
    assert hu["particle"].tolist() == [0, 1]
    assert hu["hold"].tolist() == [9, 9]
    assert hu["g"].tolist() == [5, 3]
    assert hu["frac"].tolist() == [pytest.approx(0.5), pytest.approx(0.5)]
    assert hu["kind"].tolist() == [0, 0]
    assert hu["at_g"].tolist() == [8, 6]
    assert hu["at_frac"].tolist() == [1.0, 1.0]
    for col in hu:
        assert np.array_equal(hm[col], hu[col]), col


def _direct_holds_reference(lats, statuses, levels, holds, dt):
    """Independent interval-by-interval computation on the exact field F = lat (NaN outside [4, 6])."""
    n_steps = len(lats) - 1
    n_p = len(lats[0])
    ls = build_level_sets(levels, [h["offset"] for h in holds])
    vals = ls.values

    def _fval(y):
        # Bilinear on grid centres 3.0, 3.25, ..., 7.0 with valid centres in [4.0, 6.0]:
        # y == 6.0 selects cell [6.0, 6.25], whose upper corner 6.25 is NaN -> NaN.
        return y if (4.0 <= y < 6.0) else np.nan

    def _b(v):
        return -1 if not np.isfinite(v) else int(np.searchsorted(vals, v, side="right"))

    def _first_scan_step(pg, pf, T):
        s = pg + max(0, int(math.ceil(T + pf)) - 1)
        while s > pg and elapsed(pg, pf, s, 0.0) >= T:
            s -= 1
        while elapsed(pg, pf, s + 1, 0.0) < T:
            s += 1
        return s

    def _pass_pos(p, pg, pf):
        plon, plat, pz = segment_points(
            np.array([5.0]), np.array([lats[pg][p]]), np.array([0.0]),
            np.array([5.0]), np.array([lats[pg + 1][p]]), np.array([0.0]),
            np.array([0]), np.array([pf]),
        )
        return float(plon[0]), float(plat[0]), float(pz[0])

    counts = np.zeros((len(holds), len(levels), 2), dtype=np.int64)
    failed = np.zeros((len(holds), len(levels), 2), dtype=np.int64)
    unresolved = np.zeros((len(holds), len(levels), 2, 3), dtype=np.int64)
    from_start = np.zeros((len(holds), len(levels), 2), dtype=np.int64)
    pending_keys = set()
    hold_rows: List[dict] = []

    for p in range(n_p):
        cands_by_step: Dict[int, List[tuple]] = {}

        def _record_cand(pg, vi_rank, pidx, hi, row):
            cands_by_step.setdefault(pg, []).append((vi_rank, int(pidx), hi, row))

        def _make_row(k, hi, pg, pf, pdir, kind, at_g, at_frac):
            plon, plat, pz = _pass_pos(p, pg, pf)
            return {
                "particle": p, "field": 0, "level": k, "hold": hi,
                "g": pg, "frac": pf, "direction": pdir,
                "kind": kind, "at_g": at_g, "at_frac": at_frac,
                "lon": plon, "lat": plat, "z": pz,
            }

        def _resolve_pending(k, hi, logged, T, pend, end_g, end_f, end_kind):
            pg, pf, pdir, vr, pidx = pend
            s_conf = _first_scan_step(pg, pf, T)
            if end_kind in ("return", "level"):
                if s_conf < end_g:
                    counts[hi, k, pdir] += 1
                    row = _make_row(k, hi, pg, pf, pdir, 0, s_conf, 1.0) if logged else None
                    _record_cand(pg, vr, pidx, hi, row)
                    return True
                if elapsed(pg, pf, end_g, end_f) >= T:
                    counts[hi, k, pdir] += 1
                    row = _make_row(k, hi, pg, pf, pdir, 0, end_g, end_f) if logged else None
                    _record_cand(pg, vr, pidx, hi, row)
                    return True
                failed[hi, k, pdir] += 1
                _record_cand(pg, vr, pidx, hi, None)
                return False
            if s_conf < end_g:
                counts[hi, k, pdir] += 1
                row = _make_row(k, hi, pg, pf, pdir, 0, s_conf, 1.0) if logged else None
                _record_cand(pg, vr, pidx, hi, row)
                return True
            if end_kind == "open":
                pending_keys.add((p, 0, k, hi))
                _record_cand(pg, vr, pidx, hi, None)
                return False
            cidx = {"gap": 0, "beached": 1, "outside": 2}[end_kind]
            unresolved[hi, k, pdir, cidx] += 1
            if logged:
                at_g = end_g if end_kind == "gap" else end_g - 1
                at_f = 0.0 if end_kind == "gap" else 1.0
                row = _make_row(k, hi, pg, pf, pdir, cidx + 1, at_g, at_f)
            else:
                row = None
            _record_cand(pg, vr, pidx, hi, row)
            return False

        # Build intervals per level directly from the track
        for k, lv in enumerate(levels):
            intervals = []
            cur = None
            for g in range(n_steps):
                s0, s1 = statuses[g][p], statuses[g + 1][p]
                f0, f1 = _fval(lats[g][p]), _fval(lats[g + 1][p])
                moved = lats[g][p] != lats[g + 1][p]
                if g == 0 and s0 == _ALIVE:
                    if np.isfinite(f0):
                        cur = {"from_start": True, "side": 1 if f0 >= lv else -1, "events": []}
                    else:
                        cur = None
                elig = (s0 == _ALIVE) and (s1 in (_ALIVE, _BEACHED)) and moved
                if elig:
                    if not np.isfinite(f0) and np.isfinite(f1):
                        cur = {"from_start": True, "side": 1 if f1 >= lv else -1, "events": []}
                    elif np.isfinite(f0) and not np.isfinite(f1):
                        if cur is not None:
                            cur["end"] = (g, 0.0, "gap")
                            intervals.append(cur)
                            cur = None
                    elif np.isfinite(f0) and np.isfinite(f1):
                        b0, b1 = _b(f0), _b(f1)
                        if b0 != b1:
                            rising = b1 > b0
                            seq = range(b0, b1) if rising else range(b0 - 1, b1 - 1, -1)
                            for vi_rank, vi in enumerate(seq):
                                fr = (vals[vi] - f0) / (f1 - f0)
                                fr = 0.0 if fr == 0.0 else min(max(fr, 0.0), 1.0)
                                for pidx in np.flatnonzero((ls.pair_value == vi) & (ls.pair_level == k)):
                                    sg = int(ls.pair_sign[pidx])
                                    dd = float(ls.pair_offset[pidx])
                                    if sg == 0:
                                        if cur is not None:
                                            cur["end"] = (g, fr, "level")
                                            intervals.append(cur)
                                        cur = {"from_start": False,
                                               "side": 1 if rising else -1,
                                               "start_crossing": (g, fr, 0 if rising else 1,
                                                                  vi_rank, int(pidx)),
                                               "events": []}
                                    else:
                                        away = (sg > 0 and rising) or (sg < 0 and not rising)
                                        cur["events"].append(("pass" if away else "return",
                                                              dd, g, fr, 0 if rising else 1,
                                                              vi_rank, int(pidx)))
                if s0 == _ALIVE and s1 in (_BEACHED, _OUTSIDE):
                    if cur is not None:
                        cur["end"] = (g + 1, 0.0, "beached" if s1 == _BEACHED else "outside")
                        intervals.append(cur)
                        cur = None
                if s0 == _BEACHED and s1 == _ALIVE:
                    if np.isfinite(f1):
                        cur = {"from_start": True, "side": 1 if f1 >= lv else -1, "events": []}
                    else:
                        cur = None
            if cur is not None:
                cur["end"] = (n_steps, 0.0, "open")
                intervals.append(cur)

            # Evaluate each hold on each interval independently
            for hi, h in enumerate(holds):
                D = float(h["offset"])
                T = float(h["days"]) * 86400.0 / dt
                hkind = h["hold"]
                cand_mode = h["candidate"]
                logged = bool(h["log"])
                for iv in intervals:
                    end_g, end_f, end_kind = iv["end"]
                    if D == 0.0:
                        if iv["from_start"]:
                            continue
                        pg, pf, pdir, vr, pidx = iv["start_crossing"]
                        if T == 0.0:
                            counts[hi, k, pdir] += 1
                            row = _make_row(k, hi, pg, pf, pdir, 0, pg, pf) if logged else None
                            _record_cand(pg, vr, pidx, hi, row)
                            continue
                        _resolve_pending(k, hi, logged, T, (pg, pf, pdir, vr, pidx),
                                         end_g, end_f, end_kind)
                    else:
                        done = False
                        pend = None
                        for etype, dd, eg, ef, edir, vr, pidx in iv["events"]:
                            if dd != D:
                                continue
                            if etype == "pass":
                                if done:
                                    continue
                                done = True
                                if iv["from_start"]:
                                    from_start[hi, k, edir] += 1
                                elif T == 0.0:
                                    counts[hi, k, edir] += 1
                                    row = _make_row(k, hi, eg, ef, edir, 0, eg, ef) if logged else None
                                    _record_cand(eg, vr, pidx, hi, row)
                                else:
                                    pend = (eg, ef, edir, vr, pidx)
                            elif etype == "return" and hkind == "offset" and pend is not None:
                                confirmed = _resolve_pending(
                                    k, hi, logged, T, pend, eg, ef, "return")
                                pend = None
                                if not confirmed and cand_mode == "any":
                                    done = False
                        if pend is not None:
                            _resolve_pending(k, hi, logged, T, pend, end_g, end_f, end_kind)

        # Assign per-step candidate ordinals in crossing order
        for pg, entries in cands_by_step.items():
            entries.sort(key=lambda item: (item[0], item[1], item[2]))
            for ov, (_vr, _pidx, _hi, row) in enumerate(entries):
                if row is not None:
                    row["ordinal"] = ov
                    hold_rows.append(row)

    hold_rows.sort(
        key=lambda r: (r["particle"], r["field"], r["level"], r["hold"], r["g"], r["ordinal"]))
    return counts, failed, unresolved, from_start, pending_keys, hold_rows


def test_in_run_counts_equal_a_direct_every_step_computation(tmp_path):
    fpath = _write_lat_field(
        tmp_path / "lat.nc",
        lon_edges=(2.875, 7.125, 0.25), lat_edges=(2.875, 7.125, 0.25),
        lat_mask=lambda x, y: (y >= 4.0) & (y <= 6.0),
    )
    levels = [4.5, 5.0, 5.5]
    holds = [
        {"offset": 0.25, "days": 2.5 / 24.0, "hold": "side", "candidate": "first", "log": True},
        {"offset": 0.25, "days": 0.0, "hold": "side", "candidate": "first", "log": False},
        {"offset": 0.25, "days": 2.5 / 24.0, "hold": "offset", "candidate": "first", "log": True},
        {"offset": 0.25, "days": 1.5 / 24.0, "hold": "offset", "candidate": "any", "log": True},
        {"offset": 0.0, "days": 3.0 / 24.0, "hold": "side", "candidate": "first", "log": True},
        {"offset": 0.0, "days": 0.0, "hold": "side", "candidate": "first", "log": False},
    ]
    sec = _exact_grid_section(
        fpath,
        _scenario_item(holds, levels=levels, by=("hold", "level", "direction"),
                       pending_capacity=16.0),
    )
    rng = np.random.default_rng(20261203)
    n_p, n_steps = 200, 60
    # Lattice values (multiples of 0.125) plus continuous values, gaps, beaching, resuspension
    lats = [np.empty(n_p, dtype=np.float64)]
    lats[0][:100] = rng.choice(np.arange(3.75, 6.375, 0.125), size=100)
    lats[0][100:] = rng.uniform(3.75, 6.25, size=100)
    statuses = [np.full(n_p, _ALIVE, dtype=np.int8)]
    for g in range(n_steps):
        cur_y = lats[-1].copy()
        cur_s = statuses[-1].copy()
        step_dy = np.empty(n_p, dtype=np.float64)
        step_dy[:100] = rng.choice([-0.5, -0.25, 0.0, 0.25, 0.5], size=100)
        step_dy[100:] = rng.normal(0.0, 0.3, size=100)
        nxt_y = np.where(cur_s == _ALIVE, np.clip(cur_y + step_dy, 3.5, 6.5), cur_y)
        nxt_s = cur_s.copy()
        nxt_s[(cur_s == _ALIVE) & (rng.random(n_p) < 0.015)] = _BEACHED
        nxt_s[(cur_s == _ALIVE) & (rng.random(n_p) < 0.01)] = _OUTSIDE
        nxt_s[(cur_s == _BEACHED) & (rng.random(n_p) < 0.2)] = _ALIVE
        lats.append(nxt_y)
        statuses.append(nxt_s)

    store, _ = _drive_track_seq(tmp_path, sec, lats, statuses_seq=statuses)
    res = open_statistics(str(store))
    ds = res.items["fe"]
    want_c, want_f, want_u, want_fs, want_pend, want_hrows = _direct_holds_reference(
        lats, statuses, levels, holds, dt=3600.0)
    assert np.array_equal(ds["count"].values, want_c)
    assert np.array_equal(ds["failed"].values, want_f)
    assert np.array_equal(ds["unresolved"].values, want_u)
    assert np.array_equal(ds["from_start"].values, want_fs)
    tab = res.table("fe")
    got_pend = set(zip(tab["particle"].values.tolist(), tab["field"].values.tolist(),
                       tab["level"].values.tolist(), tab["hold"].values.tolist()))
    assert got_pend == want_pend
    got_hrows = _collect_rows(res, "fe", "holds")
    assert len(want_hrows) > 0
    assert set(got_hrows["kind"].tolist()) == {0, 1, 2, 3}
    assert got_hrows["particle"].size == len(want_hrows)
    for col in ("particle", "field", "level", "hold", "g", "ordinal", "direction", "kind", "at_g"):
        want_col = np.array([r[col] for r in want_hrows], dtype=got_hrows[col].dtype)
        assert np.array_equal(got_hrows[col], want_col), col
    for col in ("frac", "at_frac", "lon", "lat", "z"):
        want_col = np.array([r[col] for r in want_hrows], dtype=np.float64)
        assert np.array_equal(got_hrows[col], want_col), col


def test_label_per_entry_bins_each_entry_from_its_own_layer_and_shrinks_arrays(tmp_path):
    # Two-entry field: entry 0 = lat, entry 1 = lat + 0.2
    fpath = _write_lat_field(
        tmp_path / "lat2.nc",
        lon_edges=(2.875, 7.125, 0.25), lat_edges=(2.875, 7.125, 0.25), n_entries=2,
    )
    # Two-layer label file where layers differ at the pass position:
    # At lon=4.5: layer 0 has label 0, layer 1 has label 1
    # At lon=5.5: layer 0 has label 2, layer 1 has -1 (outside!)
    lon_e = np.arange(2.875, 7.125 + 0.125, 0.25)
    lat_e = np.arange(2.875, 7.125 + 0.125, 0.25)
    lon_c = 0.5 * (lon_e[:-1] + lon_e[1:])
    lat_c = 0.5 * (lat_e[:-1] + lat_e[1:])
    xx, _yy = np.meshgrid(lon_c, lat_c)
    ldata = np.empty((2, lat_c.size, lon_c.size), dtype=np.int32)
    ldata[0] = np.where(xx < 5.0, 0, 2)
    ldata[1] = np.where(xx < 5.0, 1, -1)
    lpath = tmp_path / "lab2.nc"
    xr.Dataset({"label": (("layer", "lat", "lon"), ldata)},
               coords={"lon": lon_c, "lat": lat_c}).to_netcdf(lpath)

    holds = [{"offset": 0.5, "days": 0.0, "hold": "side", "candidate": "first", "log": False}]
    base_top = {
        "grids": {"g": {"lonlat": {"lon": [2.875, 7.125, 0.25], "lat": [2.875, 7.125, 0.25]}}},
        "fields": {"lat": {"grid": "g", "file": str(fpath), "var": "f"}},
        "labels": {"l2": {"grid": "g", "file": str(lpath), "var": "label"}},
    }
    sec_per = dict(base_top, items=[_scenario_item(
        holds, by=("field", "label"), labels="l2", label_per_entry=True, log=False)])
    sec_all = dict(base_top, items=[_scenario_item(
        holds, by=("field", "label"), labels="l2", label_per_entry=False, log=False)])

    # Two particles at lon=4.5 and lon=5.5, moving 4.5 -> 5.2 -> 5.8 (both entries cross 5.0 and pass 5.5)
    store_per, stats_per = _drive_track_seq(
        tmp_path / "per", sec_per,
        [[4.5, 4.5], [5.2, 5.2], [5.8, 5.8]],
        lons_seq=[[4.5, 5.5]] * 3,
    )
    store_all, stats_all = _drive_track_seq(
        tmp_path / "all", sec_all,
        [[4.5, 4.5], [5.2, 5.2], [5.8, 5.8]],
        lons_seq=[[4.5, 5.5]] * 3,
    )
    ds_per = open_statistics(str(store_per)).items["fe"]
    ds_all = open_statistics(str(store_all)).items["fe"]
    # Dense arrays drop the 'layer' dim
    assert ds_per["count"].dims == ("field", "label")
    assert ds_per["count"].shape == (2, 3)
    assert ds_per["count_outside"].dims == ()
    assert ds_all["count"].dims == ("field", "layer", "label")
    assert ds_all["count"].shape == (2, 2, 3)
    # Entry 0 reads layer 0: p0 -> label 0, p1 -> label 2
    assert ds_per["count"].values[0].tolist() == [1, 0, 1]
    # Entry 1 reads layer 1: p0 -> label 1, p1 -> -1 (outside!)
    assert ds_per["count"].values[1].tolist() == [0, 1, 0]
    assert int(ds_per["count_outside"].item()) == 1

    # Array size is halved vs label_per_entry: false (summary_lines and info_lines)
    mem_per = dict(stats_per.memory)
    mem_all = dict(stats_all.memory)
    assert mem_per["fe.count"] * 2 == mem_all["fe.count"]
    assert any("6 bins" in ln for ln in stats_per.summary_lines())
    assert any("12 bins" in ln for ln in stats_all.summary_lines())

    # Check kelp info on boxes label (known n_labels without reading values)
    f1 = _write_lat_field(tmp_path / "lat1.nc",
                          lon_edges=(2.875, 7.125, 0.25), lat_edges=(2.875, 7.125, 0.25), n_entries=1)
    sec_info = {
        "grids": {"g": {"lonlat": {"lon": [2.875, 7.125, 0.25], "lat": [2.875, 7.125, 0.25]}}},
        "fields": {"lat": {"grid": "g", "file": str(f1), "var": "f"}},
        "labels": {"b": {"grid": "g", "boxes": {"a": [3.0, 5.0, 3.0, 7.0],
                                                "b": [5.0, 7.0, 3.0, 7.0]}}},
        "items": [_scenario_item(holds, by=("field", "label"), labels="b",
                                 label_per_entry=True, log=False)],
    }
    case = synth.case_2d(n_time=4)
    num = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    cfg = AppConfig(mode=case.mode, numerics=num, mesh=MeshConfig(type="fesom2"),
                    statistics=parse_statistics(sec_info, tmp_path))
    lines = info_lines(cfg, case.ds)
    assert any("2 bins" in ln for ln in lines)


def test_generation_lines_printed_on_commit_and_checkpoint(tmp_path, capsys):
    fpath = _write_lat_field(tmp_path / "lat.nc",
                             lon_edges=(2.875, 7.125, 0.25), lat_edges=(2.875, 7.125, 0.25))
    holds = [{"offset": 0.25, "days": 5.0 / 24.0, "hold": "side", "candidate": "first", "log": False}]
    store = tmp_path / "gl_stats.zarr"
    sec = _exact_grid_section(
        fpath, _scenario_item(holds, log=False, pending_capacity=2.0),
        output_path=str(store),
    )
    case = synth.case_2d(n_time=8, u=0.0, v=1.0)
    num = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True, checkpoint_freq=2)
    init = make_state(np.array([5.0, 5.0]), np.array([4.95, 4.95]))
    stats = synth.stats_for(sec, case, tmp_path, n_particles=2, planned_steps=4, numerics=num)
    rpath = tmp_path / "gl_restart.nc"
    capsys.readouterr()
    synth.run(case, init, num, n_steps=4, stats=stats, restart_path=str(rpath))
    out = capsys.readouterr().out
    glines = stats.generation_lines()
    assert len(glines) == 1
    assert glines[0].startswith("    fe: pending passes ")
    assert "high-water" in glines[0] and "of 4" in glines[0]
    assert "    fe: pending passes " in out


def test_logged_hold_properties_from_pass_step_and_python_fallback(tmp_path):
    from kelp.statistics import field_events as fe_mod
    from kelp.tracking import run_single_realization

    fpath = _write_lat_field(tmp_path / "lat.nc",
                             lon_edges=(2.875, 7.125, 0.25), lat_edges=(2.875, 7.125, 0.25))
    case = synth.case_2d(n_time=12, u=0.0, v=0.8, scalars=True)
    mode = dataclasses.replace(case.mode, sample_vars=["thetao"])
    holds = [{"offset": 0.05, "days": 2.0 / 24.0, "hold": "side", "candidate": "first", "log": True}]
    store = tmp_path / "hp_stats.zarr"
    section = {
        "output_path": str(store),
        "variables": ["thetao"],
        "grids": {"g": {"lonlat": {"lon": [2.875, 7.125, 0.25], "lat": [2.875, 7.125, 0.25]}}},
        "fields": {"lat": {"grid": "g", "file": str(fpath), "var": "f"}},
        "items": [{"name": "fe", "type": "field_events", "field": "lat",
                   "levels": [5.0], "holds": holds, "by": ["hold", "direction"],
                   "log": True, "log_properties": ["thetao"], "stream": True}],
    }
    init = make_state(np.array([5.0, 5.0]), np.array([4.95, 4.98]))
    num = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    cfg = AppConfig(mode=mode, numerics=num, mesh=MeshConfig(type="fesom2"),
                    statistics=parse_statistics(section, tmp_path))
    stats = build_statistics_set(cfg, case.mesh, case.ds, n_particles=2, particle_offset=0,
                                 planned_steps=8)
    stats.preflight(state=init, mesh=case.mesh, mode=mode, numerics=num, ds=case.ds,
                    sim_time_start=None, start_time_idx=0, file_times=case.file_times,
                    n_time_total=12, on_exhausted="stop", temporal_interp=True, dt=3600.0,
                    direction=1, start_step_i=0, n_steps=8, particle_offset=0, realization_id=0)
    run_single_realization(case.mesh, case.ds, case.reader, init, mode, num,
                           start_time_idx=0, n_steps=8, n_time_total=12,
                           temporal_interp=True, file_times=case.file_times,
                           file_dt=case.file_dt, sample_vars=["thetao"], stats=stats)
    res = open_statistics(str(store))
    hrows = _collect_rows(res, "fe", "holds")
    assert hrows["particle"].size == 2
    assert (hrows["at_g"] > hrows["g"]).all()
    # prop_thetao on the confirmed hold row equals the value at the PASS instant (g, frac)
    want_prop = synth.linear_value("thetao", hrows["lon"], hrows["lat"], 0.0, hrows["time"])
    assert np.allclose(hrows["prop_thetao"], want_prop, atol=1e-11, rtol=0.0)

    # Python fallback of the hold kernels matches compiled Numba bit for bit
    if hasattr(fe_mod._process_entry_crossings, "py_func"):
        orig = (fe_mod._process_entry_crossings, fe_mod._close_pending_particles,
                fe_mod._scan_pending_end, fe_mod._elapsed_jit)
        fe_mod._process_entry_crossings = orig[0].py_func
        fe_mod._close_pending_particles = orig[1].py_func
        fe_mod._scan_pending_end = orig[2].py_func
        fe_mod._elapsed_jit = orig[3].py_func
        try:
            store_py = tmp_path / "hp_py_stats.zarr"
            cfg_py = AppConfig(mode=mode, numerics=num, mesh=MeshConfig(type="fesom2"),
                               statistics=parse_statistics(dict(section, output_path=str(store_py)),
                                                           tmp_path))
            stats_py = build_statistics_set(cfg_py, case.mesh, case.ds, n_particles=2,
                                            particle_offset=0, planned_steps=8)
            stats_py.preflight(state=init, mesh=case.mesh, mode=mode, numerics=num, ds=case.ds,
                               sim_time_start=None, start_time_idx=0, file_times=case.file_times,
                               n_time_total=12, on_exhausted="stop", temporal_interp=True,
                               dt=3600.0, direction=1, start_step_i=0, n_steps=8,
                               particle_offset=0, realization_id=0)
            run_single_realization(case.mesh, case.ds, case.reader, init, mode, num,
                                   start_time_idx=0, n_steps=8, n_time_total=12,
                                   temporal_interp=True, file_times=case.file_times,
                                   file_dt=case.file_dt, sample_vars=["thetao"], stats=stats_py)
        finally:
            (fe_mod._process_entry_crossings, fe_mod._close_pending_particles,
             fe_mod._scan_pending_end, fe_mod._elapsed_jit) = orig
        res_py = open_statistics(str(store_py))
        hrows_py = _collect_rows(res_py, "fe", "holds")
        for col in hrows:
            assert np.array_equal(hrows[col], hrows_py[col]), col
        assert np.array_equal(res.items["fe"]["count"].values, res_py.items["fe"]["count"].values)


