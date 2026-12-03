"""Level sets, step crossings, starts and ends, and exploratory row streams of ``field_events``.

Synthetic grids, fields and tracks in ``tmp_path`` only; no external data.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pytest
import xarray as xr

from kelp.core.config import AppConfig, MeshConfig, NumericsConfig
from kelp.core.particles import FailureReason, ParticleStatus, make_state
from kelp.statistics.config import info_lines, parse_statistics
from kelp.statistics.field_events import (FIELD_DIRECTION_CONVENTION, STATUS_KINDS, LevelSets,
                                          band_of, build_level_sets, step_events)
from kelp.statistics.hashing import PURPOSE_STREAM, hash_sampled
from kelp.statistics.lines import find_horizon_crossings, segment_points
from kelp.statistics.read import open_statistics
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

    # matching layer count (2 layers == 2 entries): kelp info passes for file labels;
    # preflight raises NotImplementedError because holds are not implemented yet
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
    with pytest.raises(NotImplementedError):
        stats_ok.preflight(state=_mk_state([5.0, 5.0], [5.0, 5.0]), mesh=case.mesh, mode=case.mode,
                           numerics=num, ds=case.ds, sim_time_start=None, start_time_idx=0,
                           file_times=case.file_times, n_time_total=4, on_exhausted="stop",
                           temporal_interp=True, dt=3600.0, direction=1, start_step_i=0, n_steps=2,
                           particle_offset=0, realization_id=0)
