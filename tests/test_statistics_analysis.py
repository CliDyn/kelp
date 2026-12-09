"""Post-run analysis helpers in :mod:`kelp.statistics.analysis`.

Synthetic grids, fields, references and tracks in ``tmp_path`` only; no
external data.
"""
from __future__ import annotations

import dataclasses
import json
import shutil
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pytest
import xarray as xr

import kelp
from kelp.core.config import DataConfig, NumericsConfig
from kelp.core.geometry import METERS_PER_DEG_LAT
from kelp.core.particles import FailureReason, ParticleStatus, make_state
from kelp.statistics.analysis import (
    bin_table,
    class_spread,
    compare_statistics,
    connectivity,
    davis_diffusivity,
    diffusivity,
    dispersion,
    dt_crossings,
    eke,
    excursions,
    field_intervals,
    first_stay_survival,
    ftle,
    ftle_from_positions,
    positions_at_age,
    stays,
    survival,
    transit_times,
    velocity_autocovariance,
    write_groups,
)
from kelp.statistics.base import DenseArray, StateArray
from kelp.statistics.clock import Coverage, StatsClock
from kelp.statistics.config import GroupsSpec, WeightsSpec
from kelp.statistics.groups import load_groups, read_group_values, trajectory_key
from kelp.statistics.field_events import (
    HOLD_KIND_BEACHED,
    HOLD_KIND_CONFIRMED,
    HOLD_KIND_GAP,
    HOLD_KIND_OUTSIDE,
    UNRESOLVED_CAUSES,
)
from kelp.statistics.merge import concat_statistics
from kelp.statistics.read import open_statistics
from kelp.statistics.regions import CAUSE_BEACHED, CAUSE_LEFT, CAUSE_OUTSIDE
from kelp.statistics.store import StatisticsStore
from kelp.statistics.weights import resolve_weights
from kelp.writers import load_restart
from tests import _stats_synth as synth
from tests._stats_tracks import REGIONS_SECTION, drive

_ALIVE = int(ParticleStatus.ALIVE)
_BEACHED = int(ParticleStatus.BEACHED)
_OUTSIDE = int(ParticleStatus.OUTSIDE)
_NOT_RELEASED = int(ParticleStatus.NOT_RELEASED)

_WALK_HOLDS: List[dict] = [
    {"offset": 0.5, "days": 2.5 / 24.0, "hold": "side", "candidate": "first", "log": True},
    {"offset": 0.5, "days": 0.0, "hold": "side", "candidate": "first", "log": False},
    {"offset": 0.25, "days": 2.5 / 24.0, "hold": "offset", "candidate": "first", "log": True},
    {"offset": 0.25, "days": 1.5 / 24.0, "hold": "offset", "candidate": "any", "log": True},
    {"offset": 0.0, "days": 3.0 / 24.0, "hold": "side", "candidate": "first", "log": True},
    {"offset": 0.0, "days": 0.0, "hold": "side", "candidate": "first", "log": False},
]


# ---------------------------------------------------------------------------
# Synthetic helpers
# ---------------------------------------------------------------------------

def _write_lat_field(path: Path, lon_edges=(2.875, 7.125, 0.25),
                     lat_edges=(2.875, 7.125, 0.25), *, lat_mask=None,
                     n_entries: int = 1, bias: float = 0.0) -> Path:
    """Write a static field ``f`` equal to ``lat + bias`` on a lon-lat grid."""
    lon0, lon1, dlon = lon_edges
    lat0, lat1, dlat = lat_edges
    lon_e = np.arange(lon0, lon1 + 0.5 * dlon, dlon, dtype=np.float64)
    lat_e = np.arange(lat0, lat1 + 0.5 * dlat, dlat, dtype=np.float64)
    lon_c = 0.5 * (lon_e[:-1] + lon_e[1:])
    lat_c = 0.5 * (lat_e[:-1] + lat_e[1:])
    xx, yy = np.meshgrid(lon_c, lat_c)
    base = yy + float(bias)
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


def _write_reference(path: Path, u_val: float, v_val: float,
                     lon_edges=(3.0, 7.0, 1.0), lat_edges=(3.0, 7.0, 1.0)) -> Path:
    """Write a constant 2-D reference velocity file on a lon-lat grid."""
    lon_e = np.arange(lon_edges[0], lon_edges[1] + 0.5 * lon_edges[2], lon_edges[2])
    lat_e = np.arange(lat_edges[0], lat_edges[1] + 0.5 * lat_edges[2], lat_edges[2])
    lon_c = 0.5 * (lon_e[:-1] + lon_e[1:])
    lat_c = 0.5 * (lat_e[:-1] + lat_e[1:])
    shape = (lat_c.size, lon_c.size)
    ds = xr.Dataset(
        {"u_ref": (("lat", "lon"), np.full(shape, float(u_val), dtype=np.float64)),
         "v_ref": (("lat", "lon"), np.full(shape, float(v_val), dtype=np.float64))},
        coords={"lon": lon_c, "lat": lat_c},
    )
    ds.to_netcdf(path)
    return path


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


def _drive_track_seq(tmp_path: Path, section: dict, lats_seq: List[np.ndarray], *,
                     statuses_seq: Optional[List[np.ndarray]] = None,
                     release_step: Optional[np.ndarray] = None,
                     dt: float = 3600.0, direction: int = 1,
                     t_g0: float = 0.0, epoch: Optional[tuple] = None,
                     store_name: str = "run_stats.zarr",
                     planned_steps: Optional[int] = None) -> Path:
    """Drive a statistics set step by step along explicit latitude trajectories."""
    n_steps = len(lats_seq) - 1
    n_p = int(lats_seq[0].size)
    lon = np.full(n_p, 5.0, dtype=np.float64)
    if statuses_seq is None:
        statuses_seq = [np.full(n_p, _ALIVE, dtype=np.int8) for _ in range(n_steps + 1)]
    rstep = (np.zeros(n_p, dtype=np.int32) if release_step is None
             else np.asarray(release_step, dtype=np.int32))
    steps = []
    for g in range(n_steps):
        s0 = statuses_seq[g].copy()
        s1 = statuses_seq[g + 1].copy()
        # Honor delayed release: particles stay NOT_RELEASED until g == release_step
        pre_rel = g < rstep
        s0[pre_rel] = _NOT_RELEASED
        s1[g + 1 < rstep] = _NOT_RELEASED
        steps.append((
            _mk_state(lon, lats_seq[g], status=s0, release_step=rstep),
            _mk_state(lon, lats_seq[g + 1], status=s1, release_step=rstep),
        ))
    cal = None if epoch is None else epoch[1]
    case = synth.case_2d(n_time=max(n_steps + 2, 4), calendar=cal)
    store_path = tmp_path / store_name
    sec = dict(section, output_path=str(store_path))
    num = NumericsConfig(dt=float(dt), integrator="euler", temporal_interp=True)
    p_steps = n_steps if planned_steps is None else int(planned_steps)
    stats = synth.stats_for(sec, case, tmp_path, n_particles=n_p,
                            planned_steps=p_steps, numerics=num)
    stats.begin(mesh=case.mesh, state=steps[0][0], mode=case.mode, numerics=num,
                t_g0=float(t_g0), on_axis=True, epoch=epoch, dt=float(dt),
                direction=direction, start_step_i=0, n_steps=n_steps,
                particle_offset=0, realization_id=0)
    for g, (st0, st1) in enumerate(steps):
        stats.update(st0.replace(failure_reason=None), st1.replace(failure_reason=None), g)
    stats.commit(n_steps - 1 if n_steps else None)
    return store_path


def _grid_field_section(fpath: Path, item: dict, *,
                        lon_edges=(2.875, 7.125, 0.25),
                        lat_edges=(2.875, 7.125, 0.25),
                        job: int = 0) -> dict:
    return {
        "job": job,
        "grids": {"g": {"lonlat": {"lon": list(lon_edges), "lat": list(lat_edges)}}},
        "fields": {"f": {"grid": "g", "file": str(fpath), "var": "f"}},
        "items": [item],
    }


def _hold_index(res, hold: dict, item: str = "fronts") -> int:
    ds = res.items[item]
    off = float(hold["offset"])
    days = float(hold["days"])
    hkind = hold.get("hold", "side")
    cand = hold.get("candidate", "first")
    for idx in range(int(ds.sizes["hold"])):
        if (float(ds["hold_offset"].values[idx]) == off
                and float(ds["hold_days"].values[idx]) == days
                and str(ds["hold_kind"].values[idx]) == hkind
                and str(ds["hold_candidate"].values[idx]) == cand):
            return idx
    raise AssertionError(f"hold {hold!r} not found in {item!r}")


def _pending_keys_from_table(tab, h: int, *, with_job: bool = False) -> set:
    mask = tab["hold"].values == h
    if with_job:
        return set(zip(
            tab["job"].values[mask].tolist(),
            tab["particle"].values[mask].tolist(),
            tab["field"].values[mask].tolist(),
            tab["level"].values[mask].tolist(),
            tab["g"].values[mask].tolist(),
        ))
    return set(zip(
        tab["particle"].values[mask].tolist(),
        tab["field"].values[mask].tolist(),
        tab["level"].values[mask].tolist(),
        tab["g"].values[mask].tolist(),
    ))


def _pending_keys_from_ev(pend: dict, *, with_job: bool = False) -> set:
    if with_job:
        return set(zip(
            pend["job"].tolist(),
            pend["particle"].tolist(),
            pend["field"].tolist(),
            pend["level"].tolist(),
            pend["g"].tolist(),
        ))
    return set(zip(
        pend["particle"].tolist(),
        pend["field"].tolist(),
        pend["level"].tolist(),
        pend["g"].tolist(),
    ))


@pytest.fixture(scope="module")
def walk_store(tmp_path_factory):
    """200 random-walk particles, 60 steps, levels [4.5, 5.0, 5.5], gaps,
    beaching, resuspension, a delayed release, all 6 holds, log and stream."""
    tmp = tmp_path_factory.mktemp("walk_store")
    fpath = _write_lat_field(
        tmp / "lat.nc",
        lat_mask=lambda x, y: (y >= 4.0) & (y <= 6.0),
    )
    item = {
        "name": "fronts",
        "type": "field_events",
        "field": "f",
        "levels": [4.5, 5.0, 5.5],
        "holds": _WALK_HOLDS,
        "by": ["hold", "level", "direction"],
        "log": True,
        "stream": True,
        "pending_capacity": 16.0,
    }
    sec = _grid_field_section(fpath, item)
    rng = np.random.default_rng(20261204)
    n_p, n_steps = 200, 60
    rstep = np.zeros(n_p, dtype=np.int32)
    rstep[180:] = 10  # delayed release

    lats = [np.empty(n_p, dtype=np.float64)]
    lats[0][:100] = rng.choice(np.arange(3.75, 6.375, 0.125), size=100)
    lats[0][100:] = rng.uniform(3.75, 6.25, size=100)
    statuses = [np.where(rstep == 0, _ALIVE, _NOT_RELEASED).astype(np.int8)]
    for g in range(n_steps):
        cur_y = lats[-1].copy()
        cur_s = statuses[-1].copy()
        # Activate particles released at step g
        cur_s[rstep == g] = _ALIVE
        statuses[-1] = cur_s.copy()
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
    store = _drive_track_seq(tmp, sec, lats, statuses_seq=statuses, release_step=rstep)
    return store


# ---------------------------------------------------------------------------
# dt_crossings and hold-row parity against in-run field_events
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("hold", [
    dict(offset=0.5, days=2.5 / 24.0, hold="side"),
    dict(offset=0.5, days=0.0),
    dict(offset=0.25, days=2.5 / 24.0, hold="offset"),
    dict(offset=0.25, days=1.5 / 24.0, hold="offset", candidate="any"),
    dict(offset=0.0, days=3.0 / 24.0),
    dict(offset=0.0, days=0.0),
])
def test_in_run_counts_equal_dt_crossings_on_the_stream(hold, walk_store):
    res = open_statistics(str(walk_store))
    ds = res.items["fronts"]
    ev = dt_crossings(
        res, "fronts", hold["offset"], hold["days"],
        hold=hold.get("hold", "side"),
        candidate=hold.get("candidate", "first"),
    )
    h = _hold_index(res, hold)

    # Totals and per-(level, direction) counts match for every outcome
    assert int(ds["count"].sel(hold=h).sum() + ds["count_outside"]) >= 0
    assert int(ds["count"].sel(hold=h).sum()) == ev["confirmed"]["g"].size
    assert int(ds["failed"].sel(hold=h).sum()) == ev["failed"]["g"].size
    assert int(ds["unresolved"].sel(hold=h).sum()) == ev["unresolved"]["g"].size
    assert int(ds["from_start"].sel(hold=h).sum()) == ev["from_start"]["g"].size
    for k in range(int(ds.sizes["level"])):
        for d in (0, 1):
            for ds_name, ev_name in (
                ("count", "confirmed"),
                ("failed", "failed"),
                ("from_start", "from_start"),
            ):
                got = int(((ev[ev_name]["level"] == k) & (ev[ev_name]["direction"] == d)).sum())
                want = int(ds[ds_name].sel(hold=h, level=ds["level"].values[k], direction=d))
                assert got == want, f"{hold}: {ds_name} level={k} dir={d}: {got} != {want}"
            for c_idx, cname in enumerate(UNRESOLVED_CAUSES):
                got = int(((ev["unresolved"]["level"] == k)
                           & (ev["unresolved"]["direction"] == d)
                           & (ev["unresolved"]["cause"] == cname)).sum())
                want = int(ds["unresolved"].sel(
                    hold=h, level=ds["level"].values[k], direction=d, cause=cname))
                assert got == want, f"{hold}: unresolved({cname}) level={k} dir={d}"
    assert _pending_keys_from_table(res.table("fronts"), h) == _pending_keys_from_ev(ev["pending"])


def test_hold_rows_equal_the_confirmed_and_unresolved_events(walk_store):
    res = open_statistics(str(walk_store))
    blocks = list(res.rows("fronts", stream="holds"))
    assert blocks
    hrows = {c: np.concatenate([b[c] for b in blocks]) for c in blocks[0]}
    kind_to_cause = {
        HOLD_KIND_GAP: "gap",
        HOLD_KIND_BEACHED: "beached",
        HOLD_KIND_OUTSIDE: "outside",
    }
    for h_idx, hold in enumerate(_WALK_HOLDS):
        if not hold["log"]:
            assert not np.any(hrows["hold"] == h_idx)
            continue
        ev = dt_crossings(
            res, "fronts", hold["offset"], hold["days"],
            hold=hold["hold"], candidate=hold["candidate"],
        )
        m_conf = (hrows["hold"] == h_idx) & (hrows["kind"] == HOLD_KIND_CONFIRMED)
        got_conf = sorted(zip(
            hrows["particle"][m_conf].tolist(),
            hrows["field"][m_conf].tolist(),
            hrows["level"][m_conf].tolist(),
            hrows["g"][m_conf].tolist(),
            hrows["frac"][m_conf].tolist(),
            hrows["direction"][m_conf].tolist(),
        ))
        want_conf = sorted(zip(
            ev["confirmed"]["particle"].tolist(),
            ev["confirmed"]["field"].tolist(),
            ev["confirmed"]["level"].tolist(),
            ev["confirmed"]["g"].tolist(),
            ev["confirmed"]["frac"].tolist(),
            ev["confirmed"]["direction"].tolist(),
        ))
        assert got_conf == want_conf

        m_un = (hrows["hold"] == h_idx) & (hrows["kind"] != HOLD_KIND_CONFIRMED)
        got_un = sorted(zip(
            hrows["particle"][m_un].tolist(),
            hrows["field"][m_un].tolist(),
            hrows["level"][m_un].tolist(),
            hrows["g"][m_un].tolist(),
            hrows["frac"][m_un].tolist(),
            hrows["direction"][m_un].tolist(),
            [kind_to_cause[int(k)] for k in hrows["kind"][m_un].tolist()],
        ))
        want_un = sorted(zip(
            ev["unresolved"]["particle"].tolist(),
            ev["unresolved"]["field"].tolist(),
            ev["unresolved"]["level"].tolist(),
            ev["unresolved"]["g"].tolist(),
            ev["unresolved"]["frac"].tolist(),
            ev["unresolved"]["direction"].tolist(),
            ev["unresolved"]["cause"].tolist(),
        ))
        assert got_un == want_un


# ---------------------------------------------------------------------------
# field_intervals, excursions, survival
# ---------------------------------------------------------------------------

def test_field_intervals_of_a_hand_track(tmp_path):
    fpath = _write_lat_field(
        tmp_path / "lat.nc",
        lat_mask=lambda x, y: (y >= 4.0) & (y <= 6.0),
    )
    item = {
        "name": "fe",
        "type": "field_events",
        "field": "f",
        "levels": [5.0],
        "stream": {"offsets": [0.25, 0.5]},
    }
    sec = _grid_field_section(fpath, item)
    # Single particle:
    # g=0: 4.5 -> 5.5  (release at 4.5 side -1; crosses 4.75 ret, 5.0 lv at 0.5, 5.25 pass at 0.75, 5.5 pass at 1.0)
    # g=1: 5.5 -> 5.1  (crosses 5.5 ret at 0.0, 5.25 ret at 0.625; stays on side +1)
    # g=2: 5.1 -> 4.9  (crosses 5.0 lv at 0.5; now side -1)
    # g=3: 4.9 -> 3.6  (NaN -> gap at (3, 0.0))
    # g=4: 3.6 -> 5.2  (after_gap at (4, 1.0), side +1)
    # g=5: 5.2 -> 5.2  (beached at (5, 1.0))
    # g=6: 5.2 -> 4.8  (resuspended at (6, 1.0), side -1)
    # g=7: 4.8 -> 4.8  (remains open at S+1 = 8)
    lats = [np.array([y], dtype=np.float64) for y in (4.5, 5.5, 5.1, 4.9, 3.6, 5.2, 5.2, 4.8, 4.8)]
    statuses = [
        np.array([s], dtype=np.int8)
        for s in (_ALIVE, _ALIVE, _ALIVE, _ALIVE, _ALIVE, _ALIVE, _BEACHED, _ALIVE, _ALIVE)
    ]
    store = _drive_track_seq(tmp_path, sec, lats, statuses_seq=statuses)
    res = open_statistics(str(store))
    iv = field_intervals(res, "fe", level=0, field=0)

    assert "job" not in iv
    assert iv["particle"].tolist() == [0, 0, 0, 0, 0]
    assert iv["begin_kind"].tolist() == ["release", "crossing", "crossing", "after_gap", "resuspended"]
    assert iv["end_kind"].tolist() == ["crossing", "crossing", "gap", "beached", "open"]
    assert iv["side"].tolist() == [-1, 1, -1, 1, -1]
    assert iv["begin_g"].tolist() == [0, 0, 2, 4, 6]
    np.testing.assert_allclose(iv["begin_frac"], [0.0, 0.5, 0.5, 1.0, 1.0])
    assert iv["end_g"].tolist() == [0, 2, 3, 5, 8]
    np.testing.assert_allclose(iv["end_frac"], [0.5, 0.5, 0.0, 1.0, 0.0])

    # Passes and returns for offset 0.25 and 0.5 on interval 1 (side +1, g 0.5 -> 2.5)
    p25 = iv["passes"][0.25]
    r25 = iv["returns"][0.25]
    s1, e1 = int(p25["offsets"][1]), int(p25["offsets"][2])
    assert p25["g"][s1:e1].tolist() == [0]
    np.testing.assert_allclose(p25["frac"][s1:e1], [0.75])
    sr1, er1 = int(r25["offsets"][1]), int(r25["offsets"][2])
    assert r25["g"][sr1:er1].tolist() == [1]
    np.testing.assert_allclose(r25["frac"][sr1:er1], [0.625])

    p50 = iv["passes"][0.5]
    r50 = iv["returns"][0.5]
    s1, e1 = int(p50["offsets"][1]), int(p50["offsets"][2])
    assert p50["g"][s1:e1].tolist() == [0]
    np.testing.assert_allclose(p50["frac"][s1:e1], [1.0])
    sr1, er1 = int(r50["offsets"][1]), int(r50["offsets"][2])
    assert r50["g"][sr1:er1].tolist() == [1]
    np.testing.assert_allclose(r50["frac"][sr1:er1], [0.0])


def test_excursions_and_censoring(tmp_path):
    fpath = _write_lat_field(
        tmp_path / "lat.nc",
        lat_mask=lambda x, y: (y >= 4.0) & (y <= 6.0),
    )
    item = {
        "name": "fe",
        "type": "field_events",
        "field": "f",
        "levels": [5.0],
        "stream": {"offsets": [0.25, 0.5]},
    }
    sec = _grid_field_section(fpath, item)
    # Particle 0 (home=-1 from release at 4.5):
    #   excursion 1: crosses 5.0 at (0, 0.5), passes 5.25 at (0, 0.75), returns across 5.0 at (2, 0.5)
    #     -> duration = 2.0 * 3600 = 7200 s, max_offset = 0.25, censored = False
    #   excursion 2: crosses 5.0 at (3, 0.5), passes 5.25 and 5.5 at g=4, remains open at S+1=6
    #     -> duration = 2.5 * 3600 = 9000 s, max_offset = 0.5, censored = True
    # Particle 1 (home=-1 from release at 4.5):
    #   excursion: crosses 5.0 at (1, 0.5) to 5.1 (never passes 0.25), beaches at (3, 1.0) -> eval (4, 0.0)
    #     -> duration = 2.5 * 3600 = 9000 s, max_offset = 0.0, censored = True
    lats = [
        np.array([4.5, 4.5]),
        np.array([5.4, 4.5]),
        np.array([5.4, 5.1]),
        np.array([4.6, 5.1]),
        np.array([5.4, 5.1]),
        np.array([5.6, 5.1]),
        np.array([5.6, 5.1]),
    ]
    statuses = [
        np.array([_ALIVE, _ALIVE], dtype=np.int8),
        np.array([_ALIVE, _ALIVE], dtype=np.int8),
        np.array([_ALIVE, _ALIVE], dtype=np.int8),
        np.array([_ALIVE, _ALIVE], dtype=np.int8),
        np.array([_ALIVE, _BEACHED], dtype=np.int8),
        np.array([_ALIVE, _BEACHED], dtype=np.int8),
        np.array([_ALIVE, _BEACHED], dtype=np.int8),
    ]
    store = _drive_track_seq(tmp_path, sec, lats, statuses_seq=statuses, dt=3600.0)
    res = open_statistics(str(store))

    exc = excursions(res, "fe", level=0, home="release")
    assert exc["particle"].tolist() == [0, 0, 1]
    assert exc["side"].tolist() == [1, 1, 1]
    assert exc["censored"].tolist() == [False, True, True]
    np.testing.assert_allclose(exc["max_offset"], [0.25, 0.5, 0.0])
    # Check exact durations:
    # p0 exc1: begin (0, (5.0-4.5)/(5.4-4.5)=5/9), end (2, (5.0-5.4)/(4.6-5.4)=0.5)
    # p0 exc2: begin (3, (5.0-4.6)/(5.4-4.6)=0.5), end (6, 0.0) -> 2.5 * 3600
    # p1 exc1: begin (1, (5.0-4.5)/(5.1-4.5)=5/6), end beached at (3, 1.0) -> eval (4, 0.0) -> (3 - 5/6) * 3600
    want_dur = np.array([
        (2.0 + 0.5 - 5.0 / 9.0) * 3600.0,
        2.5 * 3600.0,
        (3.0 - 5.0 / 6.0) * 3600.0,
    ])
    np.testing.assert_allclose(exc["duration_s"], want_dur)

    # Explicit home=+1 flips to side -1 intervals
    exc_above = excursions(res, "fe", level=0, home=1)
    assert np.all(exc_above["side"] == -1)
    assert exc_above["particle"].size > 0

    with pytest.raises(ValueError, match="home"):
        excursions(res, "fe", level=0, home="invalid")


def test_survival_against_a_hand_case():
    out = survival(np.array([1.0, 2.0, 2.0, 3.0, 4.0]),
                   np.array([0, 0, 1, 0, 1], dtype=bool))
    np.testing.assert_allclose(out["time"], [1.0, 2.0, 3.0])
    np.testing.assert_allclose(out["survival"], [0.8, 0.6, 0.3])
    assert out["at_risk"].tolist() == [5, 4, 2]
    assert out["events"].tolist() == [1, 1, 1]
    assert out["censored_fraction"] == pytest.approx(0.4)

    # Empty input and all-censored input
    empty = survival(np.array([]), np.array([], dtype=bool))
    assert empty["time"].size == 0 and np.isnan(empty["censored_fraction"])
    all_c = survival(np.array([1.0, 2.0]), np.array([True, True]))
    assert all_c["time"].size == 0 and all_c["censored_fraction"] == 1.0


# ---------------------------------------------------------------------------
# eke
# ---------------------------------------------------------------------------

def _run_const_vel_sums(tmp_path: Path, *, u: float, v: float,
                        ref_u: float, ref_v: float,
                        quantities_cfg: Optional[dict] = None,
                        item_quantities=("u", "v", "u_eddy", "v_eddy"),
                        item_products=(("u", "u"), ("v", "v"),
                                       ("u_eddy", "u_eddy"), ("v_eddy", "v_eddy")),
                        n_steps: int = 2, n_particles: int = 2,
                        store_name: str = "sums.zarr") -> Path:
    ref_path = _write_reference(tmp_path / "ref.nc", ref_u, ref_v,
                                lon_edges=(3.0, 7.0, 2.0), lat_edges=(3.0, 7.0, 2.0))
    case = synth.case_2d(n_time=n_steps + 2, u=u, v=v)
    store_path = tmp_path / store_name
    sec: dict = {
        "output_path": str(store_path),
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 2.0], "lat": [3.0, 7.0, 2.0]}}},
        "references": {"r": {"grid": "g", "file": str(ref_path), "u": "u_ref", "v": "v_ref"}},
        "items": [{
            "name": "eddies",
            "type": "sums",
            "grid": "g",
            "by": ["cell"],
            "quantities": list(item_quantities),
            "products": [list(p) for p in item_products],
            "reference": "r",
        }],
    }
    if quantities_cfg:
        sec["quantities"] = quantities_cfg
    num = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    lon = np.full(n_particles, 4.0, dtype=np.float64)
    lat = np.full(n_particles, 4.0, dtype=np.float64)
    state = make_state(lon, lat, np.zeros(n_particles))
    stats = synth.stats_for(
        sec, case, tmp_path, n_particles=n_particles, planned_steps=n_steps,
        numerics=num,
    )
    synth.run(case, state, num, n_steps=n_steps, stats=stats)
    return store_path


def test_eke_of_a_known_eddy_field(tmp_path):
    # Two particles in the same cell with alternating u_eddy = +0.1 and -0.1:
    # u(lat) = 0.3 + 0.2 * (lat - 4.5), v = 0, ref_u = 0.3, ref_v = 0.
    # At lat = 5.0: u = 0.4 (u_eddy = +0.1); at lat = 4.0: u = 0.2 (u_eddy = -0.1).
    # Since v = 0, lat is constant across steps and EKE about the reference (and about the
    # Lagrangian mean, since mean_u == 0.3) equals (0.1^2 + (-0.1)^2) / (2 * 2) = 0.005 m2 s-2.
    ref_path = _write_reference(tmp_path / "ref_lin.nc", 0.3, 0.0,
                                lon_edges=(3.0, 7.0, 4.0), lat_edges=(3.0, 7.0, 4.0))
    case = synth.case_2d(n_time=4, u=0.0, v=0.0)
    lon_n = np.asarray(case.mesh.nodes_lon)
    lat_n = np.asarray(case.mesh.nodes_lat)
    u_nod = np.broadcast_to(0.3 + 0.2 * (lat_n - 4.5), (4, lon_n.size)).copy()
    v_nod = np.zeros((4, lon_n.size), dtype=np.float64)
    case.ds["unod"] = (("time", "nod2"), u_nod)
    case.ds["vnod"] = (("time", "nod2"), v_nod)
    case.mode = case.mode.__class__(Fdrift2D=True, Fdrift3D=False, var_u="unod", var_v="vnod")

    store_path = tmp_path / "eddy_stats.zarr"
    sec = {
        "output_path": str(store_path),
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 4.0], "lat": [3.0, 7.0, 4.0]}}},
        "references": {"r": {"grid": "g", "file": str(ref_path), "u": "u_ref", "v": "v_ref"}},
        "items": [{
            "name": "eddies",
            "type": "sums",
            "grid": "g",
            "by": ["cell"],
            "quantities": ["u", "v", "u_eddy", "v_eddy"],
            "products": [["u", "u"], ["v", "v"], ["u_eddy", "u_eddy"], ["v_eddy", "v_eddy"]],
            "reference": "r",
        }],
    }
    num = NumericsConfig(dt=60.0, integrator="euler", temporal_interp=True,
                         uv_interp="barycentric")
    state = make_state(np.array([4.5, 4.5]), np.array([5.0, 4.0]), np.zeros(2))
    stats = synth.stats_for(sec, case, tmp_path, n_particles=2, planned_steps=2, numerics=num)
    synth.run(case, state, num, n_steps=2, stats=stats)

    res = open_statistics(str(store_path))
    e_ref = eke(res, "eddies", about="reference")
    e_lag = eke(res, "eddies", about="lagrangian_mean")
    assert e_ref.dims == ("cell",)
    np.testing.assert_allclose(e_ref.values, [0.005], atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(e_lag.values, [0.005], atol=1e-12, rtol=1e-12)


def test_eke_uses_each_component_s_quantum(tmp_path):
    # u has quantum 2e-3, v keeps default 1e-3; u_eddy = 0.04, v_eddy = 0.05
    # Exact EKE about reference = (0.04^2 + 0.05^2) / 2 = 0.00205
    # If q_u**2 were wrongly used for v_eddy too, the v term would be 4x too large -> 0.0058.
    store = _run_const_vel_sums(
        tmp_path, u=0.24, v=0.15, ref_u=0.20, ref_v=0.10,
        quantities_cfg={"u": {"quantum": 2e-3}},
        n_steps=2, n_particles=2, store_name="q_diff.zarr",
    )
    res = open_statistics(str(store))
    e_ref = eke(res, "eddies", about="reference")
    # Cell 0 has all particles; other cells have n == 0 -> NaN
    np.testing.assert_allclose(e_ref.values[0], 0.5 * (0.04 ** 2 + 0.05 ** 2), atol=1e-12)
    assert np.all(np.isnan(e_ref.values[1:]))

    # Also check about="lagrangian_mean" with distinct quanta (constant velocity -> 0.0)
    e_lag = eke(res, "eddies", about="lagrangian_mean")
    np.testing.assert_allclose(e_lag.values[0], 0.0, atol=1e-12)
    assert np.all(np.isnan(e_lag.values[1:]))


def test_eke_refuses_missing_arrays_and_bad_about(tmp_path):
    store = _run_const_vel_sums(
        tmp_path, u=0.2, v=0.1, ref_u=0.1, ref_v=0.0,
        item_quantities=("u", "u_eddy"),
        item_products=(("u_eddy", "u_eddy"),),
        store_name="missing_v.zarr",
    )
    res = open_statistics(str(store))
    with pytest.raises(ValueError, match="sum_v_eddy__v_eddy"):
        eke(res, "eddies", about="reference")
    with pytest.raises(ValueError, match="sum_v"):
        eke(res, "eddies", about="lagrangian_mean")
    with pytest.raises(ValueError, match="reference, lagrangian_mean"):
        eke(res, "eddies", about="other")


# ---------------------------------------------------------------------------
# Jobs-merged store and refusals of dt_crossings
# ---------------------------------------------------------------------------

def test_dt_crossings_on_a_jobs_merged_store(tmp_path):
    fpath = _write_lat_field(
        tmp_path / "lat.nc",
        lat_mask=lambda x, y: (y >= 4.0) & (y <= 6.0),
    )
    holds = [
        {"offset": 0.25, "days": 5.0 / 24.0, "hold": "side", "candidate": "first", "log": True},
        {"offset": 0.25, "days": 2.0 / 24.0, "hold": "offset", "candidate": "any", "log": True},
        {"offset": 0.0, "days": 4.0 / 24.0, "hold": "side", "candidate": "first", "log": True},
    ]
    item = {
        "name": "fronts",
        "type": "field_events",
        "field": "f",
        "levels": [5.0],
        "holds": holds,
        "by": ["hold", "level", "direction"],
        "log": True,
        "stream": True,
        "pending_capacity": 8.0,
    }
    dt = 3600.0
    # Job 0: covers steps 0..7 (8 steps), t_g0 = 0.0.
    #   Particle 0: crosses 5.0 at step 1 (4.5->5.5), passes 5.25 at (1, 0.75) -> confirmed at step 6
    #   Particle 1: crosses 5.0 at step 5 (4.5->5.5), passes 5.25 at (5, 0.75) -> elapsed at job 0 end
    #     (8, 0.0) is 2.25 < 5.0 -> STILL PENDING at job 0's end!
    #     (If wrongly censored at job 1's end = 20, elapsed would be 14.25 >= 5.0 -> wrongly confirmed!)
    lats0 = [
        np.array([4.5, 4.5]),  # g=0
        np.array([4.5, 4.5]),  # g=1
        np.array([5.5, 4.5]),  # g=2 (p0 crossed at g=1)
        np.array([5.5, 4.5]),  # g=3
        np.array([5.5, 4.5]),  # g=4
        np.array([5.5, 4.5]),  # g=5
        np.array([5.5, 5.5]),  # g=6 (p1 crossed at g=5)
        np.array([5.5, 5.5]),  # g=7
        np.array([5.5, 5.5]),  # end of g=7
    ]
    epoch = ("seconds since 2001-01-31 00:00:00", "proleptic_gregorian")
    sec0 = dict(_grid_field_section(fpath, item, job=0), headroom={"particles": 10, "steps": 40})
    s0 = _drive_track_seq(
        tmp_path, sec0, lats0,
        dt=dt, t_g0=0.0, epoch=epoch, store_name="job0.zarr",
    )

    # Job 1: starts 12 steps later (t_g0 = 12 * 3600 -> rebase = 12), covers 8 steps (common 12..19).
    #   Same local particle indices 0 and 1!
    #   Particle 0: starts at 5.5 (side +1), crosses down to 4.5 at step 1 (common g=13),
    #     passes 4.75 at (13, 0.75) -> confirmed at step 6 (common g=18).
    #     (If grouped by particle alone, job 0's p0 and job 1's p0 would fuse into one track!)
    #   Particle 1: starts at 4.5, crosses 5.0 at step 6 (common g=18), passes 5.25 -> pending at end (20).
    lats1 = [
        np.array([5.5, 4.5]),  # local g=0 (common 12)
        np.array([5.5, 4.5]),  # local g=1 (common 13)
        np.array([4.5, 4.5]),  # local g=2 (p0 crossed down at local 1)
        np.array([4.5, 4.5]),  # local g=3
        np.array([4.5, 4.5]),  # local g=4
        np.array([4.5, 4.5]),  # local g=5
        np.array([4.5, 4.5]),  # local g=6 (common 18)
        np.array([4.5, 5.5]),  # local g=7 (p1 crossed up at local 6)
        np.array([4.5, 5.5]),  # end of local g=7 (common 19, censor 20)
    ]
    sec1 = dict(_grid_field_section(fpath, item, job=1), headroom={"particles": 10, "steps": 40})
    s1 = _drive_track_seq(
        tmp_path, sec1, lats1,
        dt=dt, t_g0=12.0 * dt, epoch=epoch, store_name="job1.zarr",
    )

    merged = tmp_path / "merged_jobs.zarr"
    concat_statistics([str(s0), str(s1)], str(merged), kind="jobs")
    res = open_statistics(str(merged))
    ds = res.items["fronts"]
    tab = res.table("fronts")

    for h_idx, h in enumerate(holds):
        ev = dt_crossings(
            res, "fronts", h["offset"], h["days"],
            hold=h["hold"], candidate=h["candidate"],
        )
        assert "job" in ev["confirmed"] and "job" in ev["pending"]
        assert int(ds["count"].sel(hold=h_idx).sum()) == ev["confirmed"]["g"].size
        assert int(ds["failed"].sel(hold=h_idx).sum()) == ev["failed"]["g"].size
        assert int(ds["unresolved"].sel(hold=h_idx).sum()) == ev["unresolved"]["g"].size
        assert int(ds["from_start"].sel(hold=h_idx).sum()) == ev["from_start"]["g"].size
        assert _pending_keys_from_table(tab, h_idx, with_job=True) == _pending_keys_from_ev(
            ev["pending"], with_job=True)

    # Specifically verify job 0's particle 1 stayed pending for the 5-hour hold
    ev0 = dt_crossings(res, "fronts", 0.25, 5.0 / 24.0, hold="side", candidate="first")
    assert (0, 1, 0, 0, 5) in _pending_keys_from_ev(ev0["pending"], with_job=True)
    assert (1, 1, 0, 0, 18) in _pending_keys_from_ev(ev0["pending"], with_job=True)

    # Also verify field_intervals and excursions carry job and censor job 0 at step 8, job 1 at 20
    iv = field_intervals(res, "fronts", level=0, field=0)
    assert "job" in iv
    j0_open = (iv["job"] == 0) & (iv["end_kind"] == "open")
    j1_open = (iv["job"] == 1) & (iv["end_kind"] == "open")
    assert np.all(iv["end_g"][j0_open] == 8)
    assert np.all(iv["end_g"][j1_open] == 20)
    exc = excursions(res, "fronts", level=0, home="release")
    assert "job" in exc and exc["particle"].size > 0


def test_dt_crossings_refuses_an_offset_that_was_not_streamed(tmp_path):
    fpath = _write_lat_field(tmp_path / "lat.nc")
    item_stream = {
        "name": "fe",
        "type": "field_events",
        "field": "f",
        "levels": [4.5, 5.5],
        "stream": {"offsets": [0.25]},
    }
    item_nostream = {
        "name": "fe_no_stream",
        "type": "field_events",
        "field": "f",
        "levels": [5.0],
        "holds": [{"offset": 0.25, "days": 0.0}],
        "by": ["hold"],
    }
    sec = {
        "grids": {"g": {"lonlat": {"lon": [2.875, 7.125, 0.25],
                                   "lat": [2.875, 7.125, 0.25]}}},
        "fields": {"f": {"grid": "g", "file": str(fpath), "var": "f"}},
        "items": [item_stream, item_nostream],
    }
    lats = [np.array([4.0]), np.array([6.0])]
    store = _drive_track_seq(tmp_path, sec, lats)
    res = open_statistics(str(store))

    with pytest.raises(ValueError, match=r"0\.25"):
        dt_crossings(res, "fe", offset=0.5, hold_days=0.0)
    with pytest.raises(ValueError, match=r"level.*0.*1|valid:.*0"):
        dt_crossings(res, "fe", offset=0.25, hold_days=0.0, level=5)
    with pytest.raises(ValueError, match=r"field.*valid:.*0"):
        dt_crossings(res, "fe", offset=0.25, hold_days=0.0, field=2)
    with pytest.raises(ValueError, match=r"stream"):
        dt_crossings(res, "fe_no_stream", offset=0.25, hold_days=0.0)
    with pytest.raises(ValueError, match=r"field.*valid:.*0"):
        field_intervals(res, "fe", level=0, field=2)
    with pytest.raises(ValueError, match=r"level"):
        field_intervals(res, "fe", level=9)


def test_dt_crossings_backward_run_and_multi_entry_field(tmp_path):
    fpath = _write_lat_field(tmp_path / "lat2.nc", n_entries=2)
    holds = [
        {"offset": 0.25, "days": 2.0 / 24.0, "hold": "side", "candidate": "first", "log": True},
        {"offset": 0.0, "days": 0.0, "hold": "side", "candidate": "first", "log": False},
    ]
    item = {
        "name": "fe",
        "type": "field_events",
        "field": "f",
        "levels": [5.0],
        "holds": holds,
        "by": ["hold", "field", "level", "direction"],
        "stream": True,
        "pending_capacity": 4.0,
    }
    lats = [np.array([4.5]), np.array([5.5]), np.array([5.5]), np.array([5.5]), np.array([5.5])]
    store = _drive_track_seq(
        tmp_path, _grid_field_section(fpath, item), lats, direction=-1, t_g0=4.0 * 3600.0,
    )
    res = open_statistics(str(store))
    ds = res.items["fe"]
    for h_idx, h in enumerate(holds):
        ev = dt_crossings(res, "fe", h["offset"], h["days"])
        assert int(ds["count"].sel(hold=h_idx).sum()) == ev["confirmed"]["g"].size
        # In backward run, rising in step order has physical direction == 1
        assert np.all(ev["confirmed"]["direction"] == 1)
        for e in (0, 1):
            ev_e = dt_crossings(res, "fe", h["offset"], h["days"], field=e)
            assert np.all(ev_e["confirmed"]["field"] == e)
            assert int(ds["count"].sel(hold=h_idx, field=e).sum()) == ev_e["confirmed"]["g"].size


# ---------------------------------------------------------------------------
# compare_statistics
# ---------------------------------------------------------------------------

def _run_simple_counts(tmp_path: Path, name: str, *, u: float = 0.3,
                       window_every: str = "1D", job: int = 0,
                       max_memory_gb: float = 4.0, trajectories="none",
                       headroom: Optional[dict] = None,
                       extra_items: Optional[List[dict]] = None,
                       extra_top: Optional[dict] = None,
                       n_steps: int = 6) -> Path:
    case = synth.case_2d(n_time=n_steps + 2, u=u, v=0.0, calendar="proleptic_gregorian")
    store_path = tmp_path / f"{name}.zarr"
    sec: dict = {
        "output_path": str(store_path),
        "max_memory_gb": max_memory_gb,
        "job": job,
        "trajectories": trajectories,
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 2.0], "lat": [3.0, 7.0, 2.0]}}},
        "windows": {"w": {"every": window_every}},
        "items": [{
            "name": "c",
            "type": "counts",
            "grid": "g",
            "window": "w",
            "by": ["cell", "window"],
        }],
    }
    if headroom is not None:
        sec["headroom"] = headroom
    if extra_top:
        sec.update(extra_top)
    if extra_items:
        sec["items"] = list(sec["items"]) + list(extra_items)
    num = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    state = make_state(np.array([4.0, 4.5]), np.array([4.0, 4.5]), np.zeros(2))
    stats = synth.stats_for(sec, case, tmp_path, n_particles=2, planned_steps=n_steps, numerics=num)
    synth.run(case, state, num, n_steps=n_steps, stats=stats)
    return store_path


def test_compare_statistics_ignores_paths_caps_and_jobs(tmp_path):
    s1 = _run_simple_counts(
        tmp_path, "ctrl", u=0.2, job=0, max_memory_gb=2.0, trajectories="all",
        headroom={"particles": 100, "steps": 100},
    )
    s2 = _run_simple_counts(
        tmp_path, "pert", u=0.5, job=7, max_memory_gb=8.0, trajectories="none",
        headroom={"particles": 500, "steps": 500},
    )
    out = compare_statistics([str(s1), str(s2)], names=["ctrl", "pert"])
    assert list(out.keys()) == ["c"]
    ds = out["c"]
    assert ds.coords["run"].values.tolist() == ["ctrl", "pert"]
    assert ds["count"].dims[0] == "run"
    assert ds.sel(run="ctrl")["count"].sum() == ds.sel(run="pert")["count"].sum()


def test_compare_statistics_refuses_another_window_definition(tmp_path):
    s1 = _run_simple_counts(tmp_path, "w1", window_every="1D")
    s2 = _run_simple_counts(tmp_path, "w2", window_every="1M")
    with pytest.raises(ValueError, match=r"windows\.w.*1D.*1M|windows\.w.*1M.*1D"):
        compare_statistics([str(s1), str(s2)])


def test_compare_statistics_ignores_pending_capacity_and_input_folders(tmp_path):
    dir_a = tmp_path / "folder_a"
    dir_b = tmp_path / "folder_b"
    dir_a.mkdir()
    dir_b.mkdir()
    fa = _write_lat_field(dir_a / "field.nc")
    fb = dir_b / "field_copy.nc"
    shutil.copyfile(fa, fb)

    def _make(sub: Path, fpath: Path, cap: float, name: str) -> Path:
        item = {
            "name": "fe",
            "type": "field_events",
            "field": "f",
            "levels": [5.0],
            "holds": [{"offset": 0.25, "days": 2.0 / 24.0}],
            "by": ["hold", "level"],
            "pending_capacity": cap,
        }
        lats = [np.array([4.5]), np.array([5.5]), np.array([5.5]), np.array([5.5])]
        return _drive_track_seq(sub, _grid_field_section(fpath, item), lats, store_name=name)

    s1 = _make(dir_a, fa, 1.0, "a.zarr")
    s2 = _make(dir_b, fb, 2.5, "b.zarr")
    out = compare_statistics([str(s1), str(s2)], names=["run_a", "run_b"])
    assert list(out.keys()) == ["fe"]
    assert out["fe"].coords["run"].values.tolist() == ["run_a", "run_b"]


def test_compare_statistics_refuses_a_changed_input_file(tmp_path):
    fa = _write_lat_field(tmp_path / "f.nc", bias=0.0)
    item = {
        "name": "fe",
        "type": "field_events",
        "field": "f",
        "levels": [5.0],
        "holds": [{"offset": 0.25, "days": 0.0}],
        "by": ["hold", "level"],
    }
    lats = [np.array([4.5]), np.array([5.5])]
    s1 = _drive_track_seq(tmp_path, _grid_field_section(fa, item), lats, store_name="v1.zarr")

    # Overwrite the SAME path with a slightly changed value
    _write_lat_field(fa, bias=0.01)
    s2 = _drive_track_seq(tmp_path, _grid_field_section(fa, item), lats, store_name="v2.zarr")
    with pytest.raises(ValueError, match=r"fields\.f\.file"):
        compare_statistics([str(s1), str(s2)])


def test_compare_statistics_mixes_format_1_and_2(tmp_path):
    s1 = _run_simple_counts(tmp_path, "fmt1")
    extra_sums = [{
        "name": "m",
        "type": "sums",
        "grid": "g",
        "window": "w",
        "by": ["cell", "window"],
        "quantities": ["u"],
    }]
    s2 = _run_simple_counts(tmp_path, "fmt2", extra_items=extra_sums)
    assert open_statistics(str(s1)).attrs["kelp_statistics_format"] == 1
    assert open_statistics(str(s2)).attrs["kelp_statistics_format"] == 2

    out = compare_statistics([str(s1), str(s2)], names=["old", "new"])
    assert list(out.keys()) == ["c"]
    assert out["c"].coords["run"].values.tolist() == ["old", "new"]
    np.testing.assert_array_equal(
        out["c"].sel(run="old")["count"].values,
        out["c"].sel(run="new")["count"].values,
    )

    # An item missing in one store is refused by name when requested, or when same-format stores differ
    with pytest.raises(ValueError, match="m"):
        compare_statistics([str(s1), str(s2)], items=["c", "m"])

    s3 = _run_simple_counts(tmp_path, "fmt1_extra", extra_items=[{
        "name": "f",
        "type": "failures",
        "grid": "g",
        "by": ["cell"],
    }])
    with pytest.raises(ValueError, match="f"):
        compare_statistics([str(s1), str(s3)])


# ---------------------------------------------------------------------------
# Import hygiene: never imported by a run
# ---------------------------------------------------------------------------

def test_analysis_is_not_imported_by_a_run(tmp_path):
    import os

    repo_root = Path(__file__).resolve().parents[1]
    code = f"""
import sys
from pathlib import Path
import numpy as np
from kelp.core.config import NumericsConfig
from kelp.core.particles import make_state
from tests import _stats_synth as synth

tmp = Path({str(tmp_path)!r})
case = synth.case_2d(n_time=4, u=0.2, v=0.0)
sec = {{
    "output_path": str(tmp / "run.zarr"),
    "grids": {{"g": {{"lonlat": {{"lon": [3.0, 7.0, 2.0], "lat": [3.0, 7.0, 2.0]}}}}}},
    "items": [{{"name": "c", "type": "counts", "grid": "g", "by": ["cell"]}}],
}}
num = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
state = make_state(np.array([4.0]), np.array([4.0]), np.zeros(1))
stats = synth.stats_for(sec, case, tmp, n_particles=1, planned_steps=2, numerics=num)
synth.run(case, state, num, n_steps=2, stats=stats)
assert "kelp.statistics.analysis" not in sys.modules, "analysis was imported by a run"
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{repo_root / 'src'}:{repo_root}"
    env["OMP_NUM_THREADS"] = "2"
    env["NUMBA_NUM_THREADS"] = "2"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, check=False, env=env,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


# ---------------------------------------------------------------------------
# Region helpers: first_stay_survival, stays, transit_times, connectivity
# ---------------------------------------------------------------------------

_REG_LAT = 5.25
_X, _A1, _A2, _B1, _O = 3.75, 4.25, 4.75, 5.25, 6.25
_REG_A, _REG_B = 0, 1


def _drive_hand_store(
    tmp_path: Path,
    section: Dict[str, Any],
    lon0: Sequence[float],
    lat0: Sequence[float],
    release: Sequence[int],
    track: Sequence[Tuple[Sequence[float], Sequence[float], Sequence[int]]],
    *,
    dt: float = 3600.0,
    direction: int = 1,
    t_g0: float = 0.0,
    epoch: Optional[Tuple[str, str]] = None,
    store_name: str = "stats.zarr",
    particle_weights=None,
) -> Path:
    """Build and hand-drive a statistics set with explicit ``t_g0`` and ``epoch``."""
    n_steps = len(track)
    cal = None if epoch is None else epoch[1]
    case = synth.case_2d(n_time=max(n_steps + 2, 4), calendar=cal)
    rs = np.asarray(release, dtype=np.int32)
    init = make_state(np.asarray(lon0, dtype=np.float64), np.asarray(lat0, dtype=np.float64))
    init = init.replace(
        release_step=rs,
        status=np.where(rs > 0, _NOT_RELEASED, _ALIVE).astype(init.status.dtype),
    )
    store_path = tmp_path / store_name
    sec = dict(section, output_path=str(store_path))
    num = NumericsConfig(dt=float(dt), integrator="euler", temporal_interp=True)
    stats = synth.stats_for(
        sec, case, tmp_path, n_particles=init.n_particles, planned_steps=n_steps,
        numerics=num, particle_weights=particle_weights,
    )
    stats.begin(
        mesh=case.mesh, state=init, mode=case.mode, numerics=num,
        t_g0=float(t_g0), on_axis=True, epoch=epoch, dt=float(dt),
        direction=direction, start_step_i=0, n_steps=n_steps,
        particle_offset=0, realization_id=0,
    )
    drive(stats, init, track)
    stats.commit(n_steps - 1 if n_steps > 0 else None)
    return store_path


def _hand_six_particles_track():
    """Six particles over 8 steps (dt=3600) with first stays in A of:
    particle 0: 2 h left (plus a later 2 h stay), particle 1: 3 h left,
    particle 2: 3 h open, particle 3: 5 h beached, particle 4: 5 h left,
    particle 5: 7 h open."""
    lon0 = [_X, _X, _X, _X, _X, _X]
    lat0 = [_REG_LAT] * 6
    release = [0] * 6
    # Step end n = g + 1 (g = 0 .. 7 -> n = 1 .. 8):
    # particle 0: A at g=0,1 (n=1,2), X at g=2 (n=3 exit -> 2h left), X g=3, A g=4,5 (n=5,6), X g=6,7
    # particle 1: A at g=0,1,2, X at g=3 (n=4 exit -> 3h left), X g=4..7
    # particle 2: X at g=0..3, A at g=4..7 (n=5 entry, open at n=8 -> 3h open)
    # particle 3: A at g=0..4, BEACHED at g=5 (n=6 exit -> 5h beached), BEACHED g=6,7
    # particle 4: A at g=0..4, X at g=5 (n=6 exit -> 5h left), X g=6,7
    # particle 5: A at g=0..7 (n=1 entry, open at n=8 -> 7h open)
    lons_per_step = [
        [_A1, _A1, _X,  _A1, _A1, _A1],  # g=0 (n=1)
        [_A2, _A2, _X,  _A2, _A2, _A2],  # g=1 (n=2)
        [_O,  _A1, _X,  _A1, _A1, _A1],  # g=2 (n=3)
        [_O,  _O,  _X,  _A2, _A2, _A2],  # g=3 (n=4)
        [_A1, _O,  _A1, _A1, _A1, _A1],  # g=4 (n=5)
        [_A2, _O,  _A2, _A2, _O,  _A2],  # g=5 (n=6)
        [_O,  _O,  _A1, _A2, _O,  _A1],  # g=6 (n=7)
        [_O,  _O,  _A2, _A2, _O,  _A2],  # g=7 (n=8)
    ]
    st_per_step = [
        [_ALIVE, _ALIVE, _ALIVE, _ALIVE,   _ALIVE, _ALIVE],
        [_ALIVE, _ALIVE, _ALIVE, _ALIVE,   _ALIVE, _ALIVE],
        [_ALIVE, _ALIVE, _ALIVE, _ALIVE,   _ALIVE, _ALIVE],
        [_ALIVE, _ALIVE, _ALIVE, _ALIVE,   _ALIVE, _ALIVE],
        [_ALIVE, _ALIVE, _ALIVE, _ALIVE,   _ALIVE, _ALIVE],
        [_ALIVE, _ALIVE, _ALIVE, _BEACHED, _ALIVE, _ALIVE],
        [_ALIVE, _ALIVE, _ALIVE, _BEACHED, _ALIVE, _ALIVE],
        [_ALIVE, _ALIVE, _ALIVE, _BEACHED, _ALIVE, _ALIVE],
    ]
    track = [(lo, lat0, st) for lo, st in zip(lons_per_step, st_per_step)]
    return lon0, lat0, release, track


def test_first_stay_survival_against_a_hand_case(tmp_path):
    lon0, lat0, release, track = _hand_six_particles_track()
    sec = REGIONS_SECTION(per_particle=True, log=True)
    store = _drive_hand_store(tmp_path, sec, lon0, lat0, release, track, dt=3600.0)
    res = open_statistics(str(store))

    out = first_stay_survival(res, "meander", 0, by=None)
    np.testing.assert_allclose(out["time"], [2.0 * 3600.0, 3.0 * 3600.0, 5.0 * 3600.0])
    np.testing.assert_allclose(out["survival"], [5.0 / 6.0, 2.0 / 3.0, 4.0 / 9.0])
    assert out["at_risk"].tolist() == [6, 5, 3]
    assert out["events"].tolist() == [1, 1, 1]
    assert out["n"] == 6
    assert (
        out["censored_open"],
        out["censored_beached"],
        out["censored_outside"],
        out["censored_fraction"],
    ) == (2, 1, 0, 0.5)

    # Region specified as (layer, label) gives the identical result
    out_tup = first_stay_survival(res, "meander", (0, 0), by=None)
    np.testing.assert_allclose(out_tup["survival"], out["survival"])

    # Neither per_particle nor log is refused naming both options
    sec_none = REGIONS_SECTION(per_particle=False, log=False)
    store_none = _drive_hand_store(
        tmp_path, sec_none, lon0, lat0, release, track, store_name="none.zarr",
    )
    res_none = open_statistics(str(store_none))
    with pytest.raises(ValueError, match=r"per_particle.*log|log.*per_particle"):
        first_stay_survival(res_none, "meander", 0, by=None)

    # OUTSIDE exit is counted in censored_outside
    sec_out = REGIONS_SECTION(per_particle=True, log=False)
    st_out = _drive_hand_store(
        tmp_path, sec_out, [_X, _X], [_REG_LAT, _REG_LAT], [0, 0],
        [
            ([_A1, _A1], [_REG_LAT, _REG_LAT], [_ALIVE, _ALIVE]),
            ([_A2, _A2], [_REG_LAT, _REG_LAT], [_ALIVE, _OUTSIDE]),
            ([_O,  _A2], [_REG_LAT, _REG_LAT], [_ALIVE, _OUTSIDE]),
        ],
        store_name="outside.zarr",
    )
    out_o = first_stay_survival(open_statistics(str(st_out)), "meander", 0, by=None)
    assert (out_o["censored_open"], out_o["censored_beached"], out_o["censored_outside"]) == (0, 0, 1)


def test_first_stay_survival_from_rows_equals_from_the_table(tmp_path):
    lon0, lat0, release, track = _hand_six_particles_track()
    # Release particles 0..2 in gate west and particles 3..5 outside to test cohort grouping
    lon0_c = [_X, _X, _X, _O, _O, _O]
    sec_tab = dict(
        REGIONS_SECTION(per_particle=True, log=False, by=["cohort"]),
        cohorts={"by": ["release_label"], "release_label": {"labels": "gates"}},
    )
    sec_row = dict(
        REGIONS_SECTION(per_particle=False, log=True, by=["cohort"]),
        cohorts={"by": ["release_label"], "release_label": {"labels": "gates"}},
    )
    st_tab = _drive_hand_store(
        tmp_path, sec_tab, lon0_c, lat0, release, track, store_name="tab.zarr",
    )
    st_row = _drive_hand_store(
        tmp_path, sec_row, lon0_c, lat0, release, track, store_name="row.zarr",
    )
    r_tab = open_statistics(str(st_tab))
    r_row = open_statistics(str(st_row))

    a_all = first_stay_survival(r_tab, "meander", 0, by=None)
    b_all = first_stay_survival(r_row, "meander", 0, by=None)
    for k in ("time", "survival", "at_risk", "events"):
        np.testing.assert_allclose(a_all[k], b_all[k])
    for k in ("n", "censored_open", "censored_beached", "censored_outside", "censored_fraction"):
        assert a_all[k] == b_all[k]

    a_coh = first_stay_survival(r_tab, "meander", 0, by="cohort")
    b_coh = first_stay_survival(r_row, "meander", 0, by="cohort")
    assert set(a_coh.keys()) == set(b_coh.keys())
    for c in a_coh:
        for k in ("time", "survival", "at_risk", "events"):
            np.testing.assert_allclose(a_coh[c][k], b_coh[c][k])
        for k in ("n", "censored_open", "censored_beached", "censored_outside"):
            assert a_coh[c][k] == b_coh[c][k]


def test_first_stay_survival_on_a_jobs_merged_store(tmp_path):
    dt = 3600.0
    epoch = ("seconds since 2001-01-31 00:00:00", "proleptic_gregorian")
    # Job 0: 5 steps (0..4, censor_n = 5), t_g0 = 0.
    #   p0 enters A at g=1 (n_entry=2) and stays open -> censored at 5 - 2 = 3 h.
    # Job 1: 10 steps (local 0..9, common 10..19, censor_n = 20), t_g0 = 10 * dt.
    #   p0 enters A at local g=0 (common n=11), leaves at local g=4 (common n=15) -> 4 h left.
    #   p1 enters A at local g=3 (common n=14), stays open -> censored at 20 - 14 = 6 h.
    # True durations: [3 h open, 4 h left, 6 h open] -> at t=4 h: at_risk=2, survival=1/2.
    # If job 0 were censored at job 1's end (20), p0 would have duration 18 h -> at_risk=3, survival=2/3!
    track0 = [
        ([_X],  [_REG_LAT], [_ALIVE]),  # g=0 (n=1)
        ([_A1], [_REG_LAT], [_ALIVE]),  # g=1 (n=2, entry)
        ([_A2], [_REG_LAT], [_ALIVE]),  # g=2
        ([_A1], [_REG_LAT], [_ALIVE]),  # g=3
        ([_A2], [_REG_LAT], [_ALIVE]),  # g=4 (last_covered=4 -> censor 5)
    ]
    track1 = [
        ([_A1, _X],  [_REG_LAT, _REG_LAT], [_ALIVE, _ALIVE]),  # g=0 (n=11, p0 entry)
        ([_A2, _X],  [_REG_LAT, _REG_LAT], [_ALIVE, _ALIVE]),  # g=1
        ([_A1, _X],  [_REG_LAT, _REG_LAT], [_ALIVE, _ALIVE]),  # g=2
        ([_A2, _A1], [_REG_LAT, _REG_LAT], [_ALIVE, _ALIVE]),  # g=3 (n=14, p1 entry)
        ([_O,  _A2], [_REG_LAT, _REG_LAT], [_ALIVE, _ALIVE]),  # g=4 (n=15, p0 exit -> 4h)
        ([_O,  _A1], [_REG_LAT, _REG_LAT], [_ALIVE, _ALIVE]),  # g=5
        ([_O,  _A2], [_REG_LAT, _REG_LAT], [_ALIVE, _ALIVE]),  # g=6
        ([_O,  _A1], [_REG_LAT, _REG_LAT], [_ALIVE, _ALIVE]),  # g=7
        ([_O,  _A2], [_REG_LAT, _REG_LAT], [_ALIVE, _ALIVE]),  # g=8
        ([_O,  _A1], [_REG_LAT, _REG_LAT], [_ALIVE, _ALIVE]),  # g=9 (last_covered=19 -> censor 20)
    ]
    for tag, pp, lg in (("table", True, False), ("rows", False, True)):
        base = dict(REGIONS_SECTION(per_particle=pp, log=lg), headroom={"particles": 10, "steps": 40})
        s0 = _drive_hand_store(
            tmp_path, dict(base, job=0), [_X], [_REG_LAT], [0], track0,
            dt=dt, t_g0=0.0, epoch=epoch, store_name=f"{tag}_j0.zarr",
        )
        s1 = _drive_hand_store(
            tmp_path, dict(base, job=1), [_X, _X], [_REG_LAT, _REG_LAT], [0, 0], track1,
            dt=dt, t_g0=10.0 * dt, epoch=epoch, store_name=f"{tag}_j1.zarr",
        )
        merged = tmp_path / f"{tag}_merged.zarr"
        concat_statistics([str(s0), str(s1)], str(merged), kind="jobs")
        res = open_statistics(str(merged))
        out = first_stay_survival(res, "meander", 0, by=None)
        assert out["n"] == 3
        np.testing.assert_allclose(out["time"], [4.0 * dt])
        assert out["at_risk"].tolist() == [2]
        np.testing.assert_allclose(out["survival"], [0.5])
        assert (out["censored_open"], out["censored_beached"], out["censored_outside"]) == (2, 0, 0)


def test_stays_and_min_days(tmp_path):
    dt = 3600.0
    # 6 steps (g=0..5 -> n=1..6, censor_n=6):
    # particle 0: X | A1, X, A1, A2, A2, X -> stays [1, 2) (1 h left) and [3, 6) (3 h left)
    # particle 1: X | A1, A2, A1, BEACHED, BEACHED, BEACHED -> stay [1, 4) (3 h beached, censored)
    # particle 2: X | X,  X,  A1, A2, A1, A2 -> open stay [3, open@6) (3 h open, censored)
    track = [
        ([_A1, _A1, _X],  [_REG_LAT] * 3, [_ALIVE, _ALIVE,   _ALIVE]),  # g=0 (n=1)
        ([_X,  _A2, _X],  [_REG_LAT] * 3, [_ALIVE, _ALIVE,   _ALIVE]),  # g=1 (n=2)
        ([_A1, _A1, _A1], [_REG_LAT] * 3, [_ALIVE, _ALIVE,   _ALIVE]),  # g=2 (n=3)
        ([_A2, _A1, _A2], [_REG_LAT] * 3, [_ALIVE, _BEACHED, _ALIVE]),  # g=3 (n=4)
        ([_A2, _A1, _A1], [_REG_LAT] * 3, [_ALIVE, _BEACHED, _ALIVE]),  # g=4 (n=5)
        ([_X,  _A1, _A2], [_REG_LAT] * 3, [_ALIVE, _BEACHED, _ALIVE]),  # g=5 (n=6)
    ]
    sec = REGIONS_SECTION(log=True, per_particle=False)
    store = _drive_hand_store(tmp_path, sec, [_X] * 3, [_REG_LAT] * 3, [0] * 3, track, dt=dt)
    res = open_statistics(str(store))

    all_s = stays(res, "meander")
    assert all_s["particle"].tolist() == [0, 0, 1, 2]
    assert all_s["region"].tolist() == [_REG_A] * 4
    assert all_s["entry_n"].tolist() == [1, 3, 1, 3]
    assert all_s["exit_n"].tolist() == [2, 6, 4, -1]
    assert all_s["cause"].tolist() == [CAUSE_LEFT, CAUSE_LEFT, CAUSE_BEACHED, -1]
    np.testing.assert_allclose(all_s["duration_days"], [1 / 24, 3 / 24, 3 / 24, 3 / 24])
    assert all_s["censored"].tolist() == [False, False, True, True]

    # min_days = 2/24: particle 0 gets its second stay (3 h, uncensored), particle 1 beached
    # (3 h, censored), particle 2 open stay (3 h, censored)
    filt = stays(res, "meander", min_days=2.0 / 24.0)
    assert filt["particle"].tolist() == [0, 1, 2]
    assert filt["entry_n"].tolist() == [3, 1, 3]
    assert filt["exit_n"].tolist() == [6, 4, -1]
    np.testing.assert_allclose(filt["duration_days"], [3 / 24, 3 / 24, 3 / 24])
    assert filt["censored"].tolist() == [False, True, True]


def test_transit_times_last_is_the_default(tmp_path):
    dt = 3600.0
    # p0: released in A, stays in A (g=0, n=1), exits A (g=1, n=2), re-enters A (g=2, n=3),
    #     exits A (g=3, n=4), enters B (g=4, n=5) -> exits of A at 2 and 4, entry into B at 5.
    # p1: released in A, exits A (g=1, n=2), stays outside -> never arrives.
    track = [
        ([_A2, _A2], [_REG_LAT, _REG_LAT], [_ALIVE, _ALIVE]),  # g=0 (n=1)
        ([_X,  _X],  [_REG_LAT, _REG_LAT], [_ALIVE, _ALIVE]),  # g=1 (n=2: exits A)
        ([_A1, _X],  [_REG_LAT, _REG_LAT], [_ALIVE, _ALIVE]),  # g=2 (n=3: p0 re-enters A)
        ([_X,  _X],  [_REG_LAT, _REG_LAT], [_ALIVE, _ALIVE]),  # g=3 (n=4: p0 exits A)
        ([_B1, _X],  [_REG_LAT, _REG_LAT], [_ALIVE, _ALIVE]),  # g=4 (n=5: p0 enters B)
    ]
    sec = REGIONS_SECTION(log=True, per_particle=False)
    store = _drive_hand_store(tmp_path, sec, [_A1, _A1], [_REG_LAT, _REG_LAT], [0, 0], track, dt=dt)
    res = open_statistics(str(store))

    t_last = transit_times(res, "meander", _REG_A, _REG_B)
    assert t_last["particle"].tolist() == [0]
    assert t_last["exit_n"].tolist() == [4]
    assert t_last["entry_n"].tolist() == [5]
    np.testing.assert_allclose(t_last["transit_time_s"], [1.0 * dt])
    assert t_last["not_arrived"]["particle"].tolist() == [1]
    assert t_last["n_exited"] == 2
    assert t_last["censored_fraction"] == pytest.approx(0.5)

    t_first = transit_times(res, "meander", _REG_A, _REG_B, which="first")
    assert t_first["particle"].tolist() == [0]
    assert t_first["exit_n"].tolist() == [2]
    assert t_first["entry_n"].tolist() == [5]
    np.testing.assert_allclose(t_first["transit_time_s"], [3.0 * dt])
    assert t_first["not_arrived"]["particle"].tolist() == [1]


def test_transit_time_of_a_direct_step_is_zero(tmp_path):
    dt = 3600.0
    # p0: A1 | A2, B1 -> exit of A at (1, 1.0) n=2 and entry into B at (1, 1.0) n=2 -> time 0.0
    # p1: B1 | A1, B1 -> enters B by release at n=0 (before exiting A!), exits B and enters A at n=1,
    #     then directly exits A and enters B at n=2 -> must pick n_d=2 (not n_d=0 < n_o=2), time 0.0.
    track = [
        ([_A2, _A1], [_REG_LAT, _REG_LAT], [_ALIVE, _ALIVE]),  # g=0 (n=1)
        ([_B1, _B1], [_REG_LAT, _REG_LAT], [_ALIVE, _ALIVE]),  # g=1 (n=2)
    ]
    sec = REGIONS_SECTION(log=True, per_particle=False)
    store = _drive_hand_store(tmp_path, sec, [_A1, _B1], [_REG_LAT, _REG_LAT], [0, 0], track, dt=dt)
    res = open_statistics(str(store))

    for which in ("last", "first"):
        tt = transit_times(res, "meander", _REG_A, _REG_B, which=which)
        assert tt["particle"].tolist() == [0, 1]
        assert tt["exit_n"].tolist() == [2, 2]
        assert tt["entry_n"].tolist() == [2, 2]
        np.testing.assert_allclose(tt["transit_time_s"], [0.0, 0.0])
        assert tt["not_arrived"]["particle"].size == 0


def test_connectivity_by_first_entry(tmp_path):
    # 4 particles: 2 released in A (cohort A), 2 released in B (cohort B).
    # particle 0 (A) -> enters B; particle 1 (A) -> stays in A; particle 2 (B) -> enters A;
    # particle 3 (B) -> enters A.
    # Fraction entering region A: cohort A = 2/2 = 1.0 (released inside), cohort B = 2/2 = 1.0.
    # Fraction entering region B: cohort A = 1/2 = 0.5, cohort B = 2/2 = 1.0.
    sec = dict(
        REGIONS_SECTION(by=["cohort"], first_entries=True),
        cohorts={"by": ["release_label"], "release_label": {"labels": "sectors"}},
    )
    track = [
        ([_B1, _A2, _A1, _A2], [_REG_LAT] * 4, [_ALIVE] * 4),
        ([_B1, _A2, _A1, _A2], [_REG_LAT] * 4, [_ALIVE] * 4),
    ]
    store = _drive_hand_store(
        tmp_path, sec, [_A1, _A1, _B1, _B1], [_REG_LAT] * 4, [0] * 4, track,
    )
    res = open_statistics(str(store))
    conn = connectivity(res, "meander", kind="first_entry")
    assert conn.dims == ("region", "cohort")
    # Identify cohort indices by release_label coordinate
    rl = conn.coords["release_label"].values.tolist()
    c_a = rl.index(0)
    c_b = rl.index(1)
    assert float(conn.values[_REG_A, c_a]) == pytest.approx(1.0)
    assert float(conn.values[_REG_B, c_a]) == pytest.approx(0.5)
    assert float(conn.values[_REG_A, c_b]) == pytest.approx(1.0)
    assert float(conn.values[_REG_B, c_b]) == pytest.approx(1.0)


def test_connectivity_by_time_and_at_age(tmp_path):
    dt = 3600.0
    # 4 particles: 2 released in A, 2 released in B; 4 steps (g=0..3).
    # particle 0 (A): rests in A all 4 steps
    # particle 1 (A): rests in A for 2 steps, then moves to O (outside labels) for 2 steps
    # particle 2 (B): rests in B for 1 step, beaches at step 1 (BEACHED for g=1,2,3)
    # particle 3 (B): rests in B all 4 steps
    sec = {
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}},
        "labels": {
            "sectors": {
                "grid": "g",
                "boxes": {"A": [4.0, 5.0, 3.0, 7.0], "B": [5.0, 6.0, 3.0, 7.0]},
            },
        },
        "cohorts": {"by": ["release_label"], "release_label": {"labels": "sectors"}},
        "items": [
            {"name": "c1", "type": "counts", "labels": "sectors", "by": ["label", "cohort"]},
            {"name": "c2", "type": "counts", "labels": "sectors", "by": ["label", "cohort"],
             "every_steps": 2},
            {"name": "sn", "type": "snapshots", "labels": "sectors", "by": ["cohort", "label"],
             "ages_days": [2.0 / 24.0, 4.0 / 24.0]},
        ],
    }
    track = [
        ([_A1, _A1, _B1, _B1], [_REG_LAT] * 4, [_ALIVE, _ALIVE, _ALIVE,   _ALIVE]),  # g=0 (age 1)
        ([_A1, _A1, _B1, _B1], [_REG_LAT] * 4, [_ALIVE, _ALIVE, _BEACHED, _ALIVE]),  # g=1 (age 2)
        ([_A1, _O,  _B1, _B1], [_REG_LAT] * 4, [_ALIVE, _ALIVE, _BEACHED, _ALIVE]),  # g=2 (age 3)
        ([_A1, _O,  _B1, _B1], [_REG_LAT] * 4, [_ALIVE, _ALIVE, _BEACHED, _ALIVE]),  # g=3 (age 4)
    ]
    store = _drive_hand_store(
        tmp_path, sec, [_A1, _A1, _B1, _B1], [_REG_LAT] * 4, [0] * 4, track, dt=dt,
    )
    res = open_statistics(str(store))

    t1 = connectivity(res, "c1", kind="time")
    t2 = connectivity(res, "c1", kind="time", counts_item="c2")
    rl = t1.coords["release_label"].values.tolist()
    c_a, c_b = rl.index(0), rl.index(1)
    # Cohort A: particle 0 has 4 steps in A, particle 1 has 2 steps in A -> mean 3 * dt s.
    # With every_steps=2 (step ends 2 and 4, i.e. g=1 and g=3): particle 0 has 2 samples,
    # particle 1 has 1 sample -> (2 + 1) * 2 * dt / 2 = 3 * dt s (equals the every-step value!).
    assert float(t1.sel(layer=0, label=0).values[c_a]) == pytest.approx(3.0 * dt)
    assert float(t2.sel(layer=0, label=0).values[c_a]) == pytest.approx(3.0 * dt)
    # Cohort B: particle 2 has 1 step in B (g=0), particle 3 has 4 steps in B -> mean 2.5 * dt s.
    assert float(t1.sel(layer=0, label=1).values[c_b]) == pytest.approx(2.5 * dt)
    # With every_steps=2 (g=1, 3): particle 2 is already beached (0 samples), particle 3 has 2
    # samples -> (0 + 2) * 2 * dt / 2 = 2 * dt s.
    assert float(t2.sel(layer=0, label=1).values[c_b]) == pytest.approx(2.0 * dt)

    # at_age from snapshots item sn:
    at_age = connectivity(res, "c1", kind="at_age", snapshots_item="sn")
    sn_ds = res.items["sn"]
    rl_sn = sn_ds.coords["release_label"].values.tolist()
    ca_s, cb_s = rl_sn.index(0), rl_sn.index(1)
    # Age 2 steps (index 0): cohort A has 2 in A (denom 2 -> 1.0); cohort B has 1 in B, 1 beached (denom 2 -> 0.5)
    assert float(at_age.sel(layer=0, label=0).isel(cohort=ca_s, snapshot_age=0)) == pytest.approx(1.0)
    assert float(at_age.sel(layer=0, label=1).isel(cohort=cb_s, snapshot_age=0)) == pytest.approx(0.5)
    # Age 4 steps (index 1): cohort A has 1 in A, 1 outside (denom 2 -> 0.5); cohort B has 1 in B, 1 beached (0.5)
    assert float(at_age.sel(layer=0, label=0).isel(cohort=ca_s, snapshot_age=1)) == pytest.approx(0.5)
    assert float(at_age.sel(layer=0, label=1).isel(cohort=cb_s, snapshot_age=1)) == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Moment helpers: dispersion, diffusivity, davis_diffusivity, velocity_autocovariance
# ---------------------------------------------------------------------------

def _write_synthetic_age_moments(
    tmp_path: Path,
    name: str,
    ages_days: Sequence[float],
    dense_map: Dict[str, Tuple[np.ndarray, Tuple[str, ...]]],
    *,
    blocks: Dict[str, Dict[str, Any]],
    symbols: Dict[str, str],
    quantities: Dict[str, Dict[str, Any]],
    velocity: Optional[str] = None,
    dt: float = 3600.0,
    n_particles: int = 2,
    weight_quantum: Optional[float] = None,
) -> Path:
    """Write a minimal valid format-2 store holding one ``age_moments`` item."""
    store_path = tmp_path / name
    clock = StatsClock(0.0, dt, 1, None, None)
    item_cfg: Dict[str, Any] = {
        "name": "m",
        "type": "age_moments",
        "by": [],
        "options": {
            "ages_days": [float(a) for a in ages_days],
            "age_bins": None,
            "displacement": "displacement" in blocks,
            "across": symbols.get("c"),
            "along": symbols.get("a"),
            "velocity": "velocity" in blocks,
            "reference": None,
            "davis": "davis" in blocks,
            "weighted": weight_quantum is not None,
        },
    }
    stats_cfg = {"items": [item_cfg]}
    root_attrs: Dict[str, Any] = {
        "statistics_config": json.dumps(stats_cfg, sort_keys=True, separators=(",", ":")),
        "input_provenance": "{}",
        "job": 0,
        "realization": 0,
        "particle_offset": 0,
        "n_particles": n_particles,
        "particle_range": [0, n_particles],
        "leg_first_step": 0,
        "planned_steps": 100,
        "headroom_scope": [n_particles, 100],
        "kelp_version": kelp.__version__,
    }
    root_attrs.update(clock.to_attrs())
    store = StatisticsStore.create(str(store_path), root_attrs, fmt=2)
    dense = {"m": {k: DenseArray(np.asarray(a, dtype=np.int64), dims) for k, (a, dims) in dense_map.items()}}
    coords = {
        "m": {
            "ages_days": np.asarray(ages_days, dtype=np.float64),
            "end_state": np.array(["beached", "outside"], dtype=str),
        }
    }
    coord_dims = {
        "m": {
            "ages_days": "moment_age",
            "end_state": "end_state",
        }
    }
    iattrs: Dict[str, Any] = {
        "measure": "particles at age",
        "moment_steps": [int(round(a * 86400.0 / dt)) for a in ages_days],
        "blocks": blocks,
        "symbols": symbols,
        "quantities": quantities,
        "rounding_term": {q: float(v["quantum"]) ** 2 / 12.0 for q, v in quantities.items()},
        "beyond_max": "count",
    }
    if velocity is not None:
        iattrs["velocity"] = velocity
    if weight_quantum is not None:
        iattrs["weight_quantum"] = float(weight_quantum)
    tables = {"_set": {"particle": StateArray(np.arange(n_particles, dtype=np.int64), ("particle",))}}
    cov = {"m": dataclasses.asdict(Coverage(0, 99, 1, 0, None, 0))}
    store.commit_generation(
        0, covered=(0, 99), dense=dense, coords=coords, item_attrs={"m": iattrs},
        tables=tables, coverage=cov, coord_dims=coord_dims,
    )
    return store_path


def test_dispersion_of_known_sums(tmp_path):
    dt = 3600.0
    # Two particles at equator: dx = 1000 m and 3000 m, dy = 2000 m and 6000 m (exact multiples of 100 m)
    dlon = np.array([1000.0, 3000.0]) / METERS_PER_DEG_LAT
    dlat = np.array([2000.0, 6000.0]) / METERS_PER_DEG_LAT
    sec = {
        "items": [{"name": "m", "type": "age_moments", "ages_days": [1.0 / 24.0],
                   "displacement": True}],
    }
    track = [(dlon, dlat, [_ALIVE, _ALIVE])]
    store = _drive_hand_store(tmp_path, sec, [0.0, 0.0], [0.0, 0.0], [0, 0], track, dt=dt)
    res = open_statistics(str(store))
    disp = dispersion(res, "m")
    assert int(disp["n_disp"].values[0]) == 2
    assert float(disp["mean_dx"].values[0]) == pytest.approx(2000.0)
    assert float(disp["mean_dy"].values[0]) == pytest.approx(4000.0)
    assert float(disp["var_xx"].values[0]) == pytest.approx(1.0e6)
    assert float(disp["var_yy"].values[0]) == pytest.approx(4.0e6)
    assert float(disp["cov_xy"].values[0]) == pytest.approx(2.0e6)


def test_dispersion_keeps_the_blocks_counts_apart(tmp_path):
    dt = 3600.0
    # Field f = lat valid only for lat in [4.0, 6.0]; p0 stays inside (lat 4.5 -> 5.5, c = 1.0),
    # p1 moves outside field domain (lat 4.5 -> 6.5, c = NaN) while displacement is valid for both!
    fpath = _write_lat_field(
        tmp_path / "f.nc",
        lat_mask=lambda x, y: (y >= 4.0) & (y <= 6.0),
    )
    sec = {
        "grids": {"g": {"lonlat": {"lon": [2.875, 7.125, 0.25], "lat": [2.875, 7.125, 0.25]}}},
        "fields": {"f": {"grid": "g", "file": str(fpath), "var": "f"}},
        "quantities": {"f": {"quantum": 0.01, "max": 10.0}},
        "items": [{"name": "m", "type": "age_moments", "ages_days": [1.0 / 24.0],
                   "displacement": True, "across": "f"}],
    }
    track = [([5.0, 5.0], [5.5, 6.5], [_ALIVE, _ALIVE])]
    store = _drive_hand_store(tmp_path, sec, [5.0, 5.0], [4.5, 4.5], [0, 0], track, dt=dt)
    res = open_statistics(str(store))
    disp = dispersion(res, "m")
    assert int(disp["n_disp"].values[0]) == 2
    assert int(disp["n_field"].values[0]) == 1
    assert float(disp["mean_c"].values[0]) == pytest.approx(1.0, abs=1e-6)
    assert float(disp["var_cc"].values[0]) == pytest.approx(0.0, abs=1e-10)
    assert float(disp["var_yy"].values[0]) > 0.0


def test_weighted_dispersion_cancels_the_weight_quantum(tmp_path):
    dt = 3600.0
    dlon = np.array([1000.0, 3000.0]) / METERS_PER_DEG_LAT
    sec = {
        "weights": {"quantum": 1e-3, "units": "Sv"},
        "items": [{"name": "m", "type": "age_moments", "ages_days": [1.0 / 24.0],
                   "displacement": True, "weighted": True}],
    }
    w = resolve_weights(WeightsSpec(quantum=1e-3, units="Sv"), np.array([0.25, 1.5]), n_particles=2)
    track = [(dlon, [0.0, 0.0], [_ALIVE, _ALIVE])]
    store = _drive_hand_store(
        tmp_path, sec, [0.0, 0.0], [0.0, 0.0], [0, 0], track, dt=dt, particle_weights=w,
    )
    res = open_statistics(str(store))
    disp = dispersion(res, "m", weighted=True)
    want_mean = (0.25 * 1000.0 + 1.5 * 3000.0) / 1.75
    want_var = (0.25 * 1.0e6 + 1.5 * 9.0e6) / 1.75 - want_mean ** 2
    assert float(disp["mean_dx"].values[0]) == pytest.approx(want_mean, rel=1e-9)
    assert float(disp["var_xx"].values[0]) == pytest.approx(want_var, rel=1e-9)
    assert float(disp["weight_disp"].values[0]) == pytest.approx(1.75, rel=1e-12)
    assert disp["weight_disp"].attrs.get("units") == "Sv"


def test_diffusivity_on_uneven_ages(tmp_path):
    dt = 3600.0
    K_true = 1000.0
    steps = np.array([2, 4, 10, 20, 50, 80], dtype=np.int64)
    ages_days = steps * dt / 86400.0
    q = 100.0
    # 2 * K * t_k / q**2 = 2 * 1000 * 3600 * step_k / 10000 = 720 * step_k (exact integer!)
    n = np.full(steps.size, 2, dtype=np.int64)
    sum_xx = n * (720 * steps)
    zeros = np.zeros(steps.size, dtype=np.int64)
    dense = {
        "n_disp": (n, ("moment_age",)),
        "invalid_disp": (zeros, ("moment_age",)),
        "beyond_disp": (zeros, ("moment_age",)),
        "sum_dx": (zeros, ("moment_age",)),
        "sum_dy": (zeros, ("moment_age",)),
        "sum_dx__dx": (sum_xx, ("moment_age",)),
        "sum_dy__dy": (sum_xx, ("moment_age",)),
        "sum_dx__dy": (zeros, ("moment_age",)),
        "ended": (np.zeros((steps.size, 2), dtype=np.int64), ("moment_age", "end_state")),
    }
    blocks = {"displacement": {"count": "n_disp", "sums": ["sum_dx", "sum_dy", "sum_dx__dx", "sum_dy__dy", "sum_dx__dy"]}}
    symbols = {"dx": "dx", "dy": "dy"}
    quants = {"dx": {"quantum": q, "max": 5e7, "units": "m"}, "dy": {"quantum": q, "max": 5e7, "units": "m"}}
    store = _write_synthetic_age_moments(
        tmp_path, "uneven.zarr", ages_days, dense,
        blocks=blocks, symbols=symbols, quantities=quants, dt=dt,
    )
    res = open_statistics(str(store))
    diff = diffusivity(res, "m", "xx")
    np.testing.assert_allclose(diff["K"].values, np.full(steps.size, K_true), rtol=1e-12, atol=1e-12)

    # Single-age item is refused
    one_store = _write_synthetic_age_moments(
        tmp_path, "one_age.zarr", [ages_days[0]],
        {k: (v[:1], d) for k, (v, d) in dense.items()},
        blocks=blocks, symbols=symbols, quantities=quants, dt=dt,
    )
    with pytest.raises(ValueError, match="at least 2 ages"):
        diffusivity(open_statistics(str(one_store)), "m", "xx")


def _run_meridional_walk_diffusivity(tmp_path: Path, n_particles: int, seed: int, tag: str) -> np.ndarray:
    dt = 3600.0
    K_true = 1000.0
    v_drift = 0.05  # 5 cm/s mean drift
    steps = [2, 4, 10, 20, 50, 80]
    ages_days = [s * dt / 86400.0 for s in steps]
    n_steps = max(steps)
    rng = np.random.default_rng(seed)
    sigma_y = np.sqrt(2.0 * K_true * dt)
    lon = np.zeros(n_particles, dtype=np.float64)
    lat = np.zeros(n_particles, dtype=np.float64)
    st_alive = np.full(n_particles, _ALIVE, dtype=np.int8)
    track = []
    cur_lat = lat.copy()
    for _ in range(n_steps):
        dy = v_drift * dt + sigma_y * rng.standard_normal(n_particles)
        cur_lat = cur_lat + dy / METERS_PER_DEG_LAT
        track.append((lon, cur_lat.copy(), st_alive))
    sec = {
        "items": [{"name": "m", "type": "age_moments", "ages_days": ages_days,
                   "displacement": True}],
    }
    store = _drive_hand_store(
        tmp_path, sec, lon, lat, np.zeros(n_particles, dtype=np.int32), track,
        dt=dt, store_name=f"rw_{tag}.zarr",
    )
    res = open_statistics(str(store))
    return diffusivity(res, "m", "yy")["K"].values


def test_diffusivity_of_a_random_walk(tmp_path):
    K_true = 1000.0
    K_20k = _run_meridional_walk_diffusivity(tmp_path, 20000, seed=20261204, tag="20k")
    err_20k = np.abs(K_20k / K_true - 1.0)
    assert np.all(err_20k < 0.08), f"relative errors at 20k: {err_20k}"

    K_2k = _run_meridional_walk_diffusivity(tmp_path, 2000, seed=20261204, tag="2k")
    err_2k = np.abs(K_2k / K_true - 1.0)
    assert float(err_2k.max()) > float(err_20k.max())


def test_diffusivity_is_not_clipped(tmp_path):
    dt = 3600.0
    # Contracting ensemble: two particles start at dy=0, jump to +-5000 m at step 1, then converge
    # to +-4000, +-2000, +-1000 m at steps 2, 3, 4 -> variance strictly decreases -> every K_k < 0.
    d_m = [5000.0, 4000.0, 2000.0, 1000.0]
    track = [
        ([0.0, 0.0], np.array([-d, d]) / METERS_PER_DEG_LAT, [_ALIVE, _ALIVE])
        for d in d_m
    ]
    sec = {
        "items": [{"name": "m", "type": "age_moments",
                   "ages_days": [1 / 24, 2 / 24, 3 / 24, 4 / 24],
                   "displacement": True}],
    }
    store = _drive_hand_store(tmp_path, sec, [0.0, 0.0], [0.0, 0.0], [0, 0], track, dt=dt)
    res = open_statistics(str(store))
    K = diffusivity(res, "m", "yy")["K"].values
    assert np.all(K < 0.0), f"expected all K_k < 0, got {K}"


def test_plateau_mean_and_spread(tmp_path):
    dt = 3600.0
    # Ages 1, 2, 3, 4, 5 days; construct exact variances so K = [100, 200, 300, 400, 500] roughly
    ages_days = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    q = 100.0
    # Use var_k = [0, 200, 600, 1200, 2000] * 86400 ->
    # K[0] = (200-0)/(2*1) = 100; K[1] = (600-0)/(2*2) = 150; K[2] = (1200-200)/(2*2) = 250;
    # K[3] = (2000-600)/(2*2) = 350; K[4] = (2000-1200)/(2*1) = 400.
    vars_m2 = np.array([0.0, 200.0, 600.0, 1200.0, 2000.0]) * 86400.0
    n = np.full(5, 10, dtype=np.int64)
    sum_xx = np.rint(n * vars_m2 / (q ** 2)).astype(np.int64)
    zeros = np.zeros(5, dtype=np.int64)
    dense = {
        "n_disp": (n, ("moment_age",)),
        "invalid_disp": (zeros, ("moment_age",)),
        "beyond_disp": (zeros, ("moment_age",)),
        "sum_dx": (zeros, ("moment_age",)),
        "sum_dy": (zeros, ("moment_age",)),
        "sum_dx__dx": (sum_xx, ("moment_age",)),
        "sum_dy__dy": (zeros, ("moment_age",)),
        "sum_dx__dy": (zeros, ("moment_age",)),
        "ended": (np.zeros((5, 2), dtype=np.int64), ("moment_age", "end_state")),
    }
    blocks = {"displacement": {"count": "n_disp", "sums": ["sum_dx", "sum_dy", "sum_dx__dx", "sum_dy__dy", "sum_dx__dy"]}}
    symbols = {"dx": "dx", "dy": "dy"}
    quants = {"dx": {"quantum": q, "max": 5e7, "units": "m"}, "dy": {"quantum": q, "max": 5e7, "units": "m"}}
    store = _write_synthetic_age_moments(
        tmp_path, "plateau.zarr", ages_days, dense,
        blocks=blocks, symbols=symbols, quantities=quants, dt=dt,
    )
    res = open_statistics(str(store))
    diff = diffusivity(res, "m", "xx", plateau_days=(2.0, 4.0))
    np.testing.assert_allclose(diff["K"].values, [100.0, 150.0, 250.0, 350.0, 400.0], rtol=1e-12)
    assert float(diff["plateau_mean"].values) == pytest.approx(250.0, rel=1e-12)
    assert float(diff["plateau_std"].values) == pytest.approx(np.std([150.0, 250.0, 350.0]), rel=1e-12)

    with pytest.raises(ValueError, match="plateau_days"):
        diffusivity(res, "m", "xx", plateau_days=(10.0, 20.0))


def test_davis_diffusivity_of_a_uniform_shear(tmp_path):
    # Uniform meridional shear u(lat) = 0.2 + 0.3 * (lat - 4.0), v = 0 -> each particle moves
    # strictly zonally at constant speed u_p so u_t == u_r == u_p and dx == u_p * t (perfect correlation).
    case = synth.case_2d(n_time=6, u=0.0, v=0.0)
    lat_n = np.asarray(case.mesh.nodes_lat)
    u_nod = np.broadcast_to(0.2 + 0.3 * (lat_n - 4.0), (6, lat_n.size)).copy()
    v_nod = np.zeros((6, lat_n.size), dtype=np.float64)
    case.ds["unod"] = (("time", "nod2"), u_nod)
    case.ds["vnod"] = (("time", "nod2"), v_nod)
    case.mode = case.mode.__class__(Fdrift2D=True, Fdrift3D=False, var_u="unod", var_v="vnod")

    store_path = tmp_path / "shear.zarr"
    dt = 3600.0
    sec = {
        "output_path": str(store_path),
        "quantities": {"dx": {"quantum": 1.0, "max": 1.0e6}, "dy": {"quantum": 1.0, "max": 1.0e6}},
        "items": [{
            "name": "m",
            "type": "age_moments",
            "ages_days": [2.0 / 24.0, 4.0 / 24.0],
            "displacement": True,
            "velocity": True,
            "davis": True,
        }],
    }
    num = NumericsConfig(dt=dt, integrator="euler", temporal_interp=True, uv_interp="barycentric")
    lats = np.array([4.0, 4.5, 5.0, 5.5, 6.0], dtype=np.float64)
    lons = np.full(lats.size, 4.0, dtype=np.float64)
    state = make_state(lons, lats, np.zeros(lats.size))
    stats = synth.stats_for(sec, case, tmp_path, n_particles=lats.size, planned_steps=4, numerics=num)
    synth.run(case, state, num, n_steps=4, stats=stats)

    res = open_statistics(str(store_path))
    dav = davis_diffusivity(res, "m")
    disp = dispersion(res, "m")
    acv = velocity_autocovariance(res, "m")
    std_dx = np.sqrt(disp["var_xx"].values)
    std_u = np.sqrt(acv["R_uu"].values)  # u_r == u_t -> R_uu == var(u)
    np.testing.assert_allclose(dav["K_end_xx"].values, std_u * std_dx, rtol=1e-6)
    np.testing.assert_allclose(dav["K_release_xx"].values, std_u * std_dx, rtol=1e-6)
    np.testing.assert_allclose(dav["K_end_yy"].values, 0.0, atol=1e-12)
    np.testing.assert_allclose(dav["K_end_xy"].values, 0.0, atol=1e-12)
    assert dav["K_end_xx"].attrs.get("units") == "m2 s-1"


def test_velocity_autocovariance_and_time_scale(tmp_path):
    ages_days = [1.0, 2.0, 3.0]
    cases = [
        ([0.5, 0.0, -0.5], 1.0, True),
        ([0.5, -0.5, -0.9], 0.875, True),
        ([-0.5, 0.2, 0.1], 1.0 / 3.0, True),
        ([0.8, 0.5, 0.2], 1.9, False),
    ]
    q = 1e-3
    vel_sums = [
        "sum_ur", "sum_ut", "sum_ur__ur", "sum_ut__ut", "sum_ur__ut",
        "sum_vr", "sum_vt", "sum_vr__vr", "sum_vt__vt", "sum_vr__vt",
        "sum_ur__vt", "sum_vr__ut",
    ]
    blocks = {"velocity": {"count": "n_vel", "sums": vel_sums}}
    symbols = {"ur": "u", "ut": "u", "vr": "v", "vt": "v"}
    quants = {"u": {"quantum": q, "max": 6.0, "units": "m s-1"}, "v": {"quantum": q, "max": 6.0, "units": "m s-1"}}

    for idx, (rhos, want_t, want_zero) in enumerate(cases):
        n = np.full(3, 100, dtype=np.int64)
        zeros = np.zeros(3, dtype=np.int64)
        # var(u_r) = var(u_t) = 100 * q^2; sum_ur__ut = rhos * 10000 -> rho_uu == rhos exactly
        diag = np.full(3, 10000, dtype=np.int64)
        cross_u = np.rint(np.asarray(rhos) * 10000.0).astype(np.int64)
        # Distinct vv correlation (first case) and non-zero uv/vu cross-covariance
        cross_v = np.rint(np.asarray([0.5, 0.0, -0.5]) * 10000.0).astype(np.int64)
        cross_uv = np.rint(np.asarray([0.25, 0.1, -0.1]) * 10000.0).astype(np.int64)
        cross_vu = np.rint(np.asarray([-0.25, 0.0, 0.1]) * 10000.0).astype(np.int64)
        dense = {
            "n_vel": (n, ("moment_age",)),
            "invalid_vel": (zeros, ("moment_age",)),
            "beyond_vel": (zeros, ("moment_age",)),
            "sum_ur": (zeros, ("moment_age",)),
            "sum_ut": (zeros, ("moment_age",)),
            "sum_ur__ur": (diag, ("moment_age",)),
            "sum_ut__ut": (diag, ("moment_age",)),
            "sum_ur__ut": (cross_u, ("moment_age",)),
            "sum_vr": (zeros, ("moment_age",)),
            "sum_vt": (zeros, ("moment_age",)),
            "sum_vr__vr": (diag, ("moment_age",)),
            "sum_vt__vt": (diag, ("moment_age",)),
            "sum_vr__vt": (cross_v, ("moment_age",)),
            "sum_ur__vt": (cross_uv, ("moment_age",)),
            "sum_vr__ut": (cross_vu, ("moment_age",)),
            "ended": (np.zeros((3, 2), dtype=np.int64), ("moment_age", "end_state")),
        }
        store = _write_synthetic_age_moments(
            tmp_path, f"acv_{idx}.zarr", ages_days, dense,
            blocks=blocks, symbols=symbols, quantities=quants, velocity="plain",
        )
        acv = velocity_autocovariance(open_statistics(str(store)), "m")
        np.testing.assert_allclose(acv["rho_uu"].values, rhos, atol=1e-12)
        np.testing.assert_allclose(acv["R_uu"].values, np.asarray(rhos) * 100.0 * q ** 2, atol=1e-15)
        np.testing.assert_allclose(acv["rho_uv"].values, [0.25, 0.1, -0.1], atol=1e-12)
        np.testing.assert_allclose(acv["rho_vu"].values, [-0.25, 0.0, 0.1], atol=1e-12)
        assert float(acv["integral_time_uu_days"].values) == pytest.approx(want_t, rel=1e-12, abs=1e-12)
        assert bool(acv["reached_zero_uu"].values) is want_zero
        assert float(acv["integral_time_vv_days"].values) == pytest.approx(1.0, rel=1e-12)
        assert bool(acv["reached_zero_vv"].values) is True
        # Integral time scale is defined for uu and vv only
        assert not any("uv" in v and "integral" in v for v in acv.data_vars)
        assert not any("vu" in v and "integral" in v for v in acv.data_vars)


# ---------------------------------------------------------------------------
# write_groups and compare_statistics with groups
# ---------------------------------------------------------------------------

def test_write_groups_round_trip(tmp_path):
    lon0, lat0, release, track = _hand_six_particles_track()
    sec = REGIONS_SECTION(per_particle=True, log=False)
    store = _drive_hand_store(tmp_path, sec, lon0, lat0, release, track, store_name="pass1.zarr")
    res = open_statistics(str(store))

    vals = np.array([2, 0, 2, 5, 0, 5], dtype=np.int32)
    gpath = tmp_path / "groups.nc"
    write_groups(str(gpath), res, vals)

    with xr.open_dataset(gpath) as gds:
        assert gds["particle"].values.tolist() == [0, 1, 2, 3, 4, 5]
        assert gds["job"].values.tolist() == [0] * 6
        assert gds["group"].values.tolist() == vals.tolist()
        assert gds["group"].dtype == np.int32
        gv = np.atleast_1d(np.asarray(gds.attrs["group_values"], dtype=np.int32))
        assert gv.tolist() == [0, 2, 5]
        assert isinstance(gds.attrs["trajectory_key"], str) and len(gds.attrs["trajectory_key"]) == 64
        assert gds.attrs["kelp_version"] == kelp.__version__
        jobs_attr = json.loads(gds.attrs["jobs"])
        assert len(jobs_attr) == 1
        assert jobs_attr[0]["job"] == 0
        assert jobs_attr[0]["n_particles"] == 6
        assert jobs_attr[0]["t_g0_hex"] == res.attrs["t_g0_hex"]
        assert jobs_attr[0]["release_fingerprint"] == res.attrs["release_fingerprint"]

    spec = GroupsSpec(file=str(gpath), var="group")
    meta = read_group_values(spec)
    assert meta["values"].tolist() == [0, 2, 5]
    assert meta["trajectory_key"] == trajectory_key(res.attrs["compat"])
    assert meta["jobs"][0]["release_fingerprint"] == res.attrs["release_fingerprint"]
    loaded = load_groups(spec, meta["values"], job=0, particle_offset=0, n_particles=6)
    np.testing.assert_array_equal(meta["values"][loaded.index], vals)

    # Single-group file (NetCDF returns scalar attribute -> np.atleast_1d recovers [7])
    gpath_one = tmp_path / "groups_one.nc"
    write_groups(str(gpath_one), res, np.full(6, 7, dtype=np.int32), var="fate")
    with xr.open_dataset(gpath_one) as gds:
        assert "fate" in gds
        assert np.atleast_1d(np.asarray(gds.attrs["group_values"], dtype=np.int32)).tolist() == [7]

    # Refusals: wrong length, negative, non-integer (each names store path and helper)
    for bad_vals, pattern in (
        (np.array([0, 1]), "length"),
        (np.array([0, -1, 0, 0, 0, 0]), ">= 0"),
        (np.array([0.5] * 6), "integer"),
    ):
        with pytest.raises(ValueError, match=pattern) as exc_info:
            write_groups(str(tmp_path / "bad.nc"), res, bad_vals)
        assert str(store) in str(exc_info.value)
        assert "write_groups" in str(exc_info.value)


def test_write_groups_from_a_jobs_merged_store(tmp_path):
    dt = 3600.0
    epoch = ("seconds since 2001-01-31 00:00:00", "proleptic_gregorian")
    base = dict(REGIONS_SECTION(per_particle=True, log=False), headroom={"particles": 10, "steps": 40})
    s0 = _drive_hand_store(
        tmp_path, dict(base, job=0), [_A1, _X], [_REG_LAT, _REG_LAT], [0, 0],
        [([_A2, _X], [_REG_LAT, _REG_LAT], [_ALIVE, _ALIVE])],
        dt=dt, t_g0=0.0, epoch=epoch, store_name="wg_j0.zarr",
    )
    s1 = _drive_hand_store(
        tmp_path, dict(base, job=1), [_A1, _B1, _X], [_REG_LAT] * 3, [0] * 3,
        [([_B1, _B1, _X], [_REG_LAT] * 3, [_ALIVE] * 3)],
        dt=dt, t_g0=12.0 * dt, epoch=epoch, store_name="wg_j1.zarr",
    )
    merged = tmp_path / "wg_merged.zarr"
    concat_statistics([str(s0), str(s1)], str(merged), kind="jobs")
    r0 = open_statistics(str(s0))
    r1 = open_statistics(str(s1))
    res = open_statistics(str(merged))

    vals = np.array([1, 0, 2, 1, 0], dtype=np.int32)
    gpath = tmp_path / "merged_groups.nc"
    write_groups(str(gpath), res, vals)

    with xr.open_dataset(gpath) as gds:
        assert gds["job"].values.tolist() == [0, 0, 1, 1, 1]
        assert gds["particle"].values.tolist() == [0, 1, 0, 1, 2]
        assert gds["group"].values.tolist() == vals.tolist()
        assert np.atleast_1d(np.asarray(gds.attrs["group_values"], dtype=np.int32)).tolist() == [0, 1, 2]
        jobs_attr = json.loads(gds.attrs["jobs"])
        by_job = {int(e["job"]): e for e in jobs_attr}
        assert set(by_job.keys()) == {0, 1}
        assert by_job[0]["n_particles"] == 2
        assert by_job[0]["t_g0_hex"] == float.hex(0.0)
        assert by_job[0]["release_fingerprint"] == r0.attrs["release_fingerprint"]
        assert by_job[1]["n_particles"] == 3
        assert by_job[1]["t_g0_hex"] == float.hex(12.0 * dt)
        assert by_job[1]["release_fingerprint"] == r1.attrs["release_fingerprint"]

    spec = GroupsSpec(file=str(gpath), var="group")
    meta = read_group_values(spec)
    assert meta["values"].tolist() == [0, 1, 2]
    assert meta["trajectory_key"] == trajectory_key(res.attrs["compat"])
    assert meta["jobs"][0]["release_fingerprint"] == r0.attrs["release_fingerprint"]
    assert meta["jobs"][1]["release_fingerprint"] == r1.attrs["release_fingerprint"]
    loaded_j0 = load_groups(spec, meta["values"], job=0, particle_offset=0, n_particles=2)
    np.testing.assert_array_equal(meta["values"][loaded_j0.index], [1, 0])
    # Shard of job 1: particles [1, 3) -> group values [1, 0]
    loaded_j1_shard = load_groups(spec, meta["values"], job=1, particle_offset=1, n_particles=2)
    np.testing.assert_array_equal(meta["values"][loaded_j1_shard.index], [1, 0])


def test_compare_statistics_ignores_the_groups_file(tmp_path):
    case = synth.case_2d(n_time=8, u=0.2, v=0.0, calendar="proleptic_gregorian")
    dt = 3600.0
    num = NumericsConfig(dt=dt, integrator="euler", temporal_interp=True)
    lons = np.array([4.0, 4.2, 4.4, 4.6], dtype=np.float64)
    lats = np.full(4, 5.0, dtype=np.float64)
    state = make_state(lons, lats, np.zeros(4))

    # First pass to produce a valid store for write_groups
    p1_path = tmp_path / "p1.zarr"
    sec_p1 = {
        "output_path": str(p1_path),
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 1.0], "lat": [3.0, 7.0, 1.0]}}},
        "labels": {"sectors": {"grid": "g", "boxes": {"A": [4.0, 5.0, 3.0, 7.0], "B": [5.0, 6.0, 3.0, 7.0]}}},
        "items": [{"name": "reg", "type": "regions", "labels": "sectors", "per_particle": True}],
    }
    st_p1 = synth.stats_for(sec_p1, case, tmp_path, n_particles=4, planned_steps=3, numerics=num)
    synth.run(case, state, num, n_steps=3, stats=st_p1)
    r_p1 = open_statistics(str(p1_path))

    # Two different groups files assigning particles differently over the same group values [0, 1]
    g1 = tmp_path / "groups_one.nc"
    g2 = tmp_path / "groups_two.nc"
    g3 = tmp_path / "groups_three.nc"
    write_groups(str(g1), r_p1, np.array([0, 1, 0, 1], dtype=np.int32))
    write_groups(str(g2), r_p1, np.array([1, 0, 1, 0], dtype=np.int32))
    write_groups(str(g3), r_p1, np.array([0, 2, 0, 2], dtype=np.int32))

    def _run_grouped(tag: str, gfile: Path) -> Path:
        out_p = tmp_path / f"{tag}.zarr"
        sec = {
            "output_path": str(out_p),
            "groups": {"file": str(gfile), "var": "group"},
            "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 1.0], "lat": [3.0, 7.0, 1.0]}}},
            "items": [{"name": "c", "type": "counts", "grid": "g", "by": ["cell", "group"]}],
        }
        st = synth.stats_for(sec, case, tmp_path, n_particles=4, planned_steps=3, numerics=num)
        synth.run(case, state, num, n_steps=3, stats=st)
        return out_p

    s1 = _run_grouped("run1", g1)
    s2 = _run_grouped("run2", g2)
    out = compare_statistics([str(s1), str(s2)], names=["run1", "run2"])
    assert list(out.keys()) == ["c"]
    ds = out["c"]
    assert ds.coords["group"].values.tolist() == [0, 1]
    np.testing.assert_array_equal(ds.sel(run="run1")["count"].values, open_statistics(str(s1)).items["c"]["count"].values)
    np.testing.assert_array_equal(ds.sel(run="run2")["count"].values, open_statistics(str(s2)).items["c"]["count"].values)

    # Another set of group values [0, 2] is another coordinate and is refused, naming item and both stores
    s3 = _run_grouped("run3", g3)
    with pytest.raises(ValueError, match=r"c.*group|group.*c") as exc_info:
        compare_statistics([str(s1), str(s3)])
    assert str(s1) in str(exc_info.value)
    assert str(s3) in str(exc_info.value)


# ---------------------------------------------------------------------------
# Zero-variance and single-sample moments, release fingerprints, refusals
# ---------------------------------------------------------------------------

def test_uniform_flow_moments_zero_variance_and_nan_correlation(tmp_path):
    dt = 3600.0
    num = NumericsConfig(dt=dt, integrator="euler", temporal_interp=True)
    for u_val, n_part in ((0.011, 1), (0.025, 3)):
        case = synth.case_2d(n_time=6, u=u_val, v=0.0)
        store_path = tmp_path / f"unif_{u_val}_{n_part}.zarr"
        sec = {
            "output_path": str(store_path),
            "items": [{
                "name": "m",
                "type": "age_moments",
                "ages_days": [1.0 / 24.0, 2.0 / 24.0, 3.0 / 24.0],
                "displacement": True,
                "velocity": True,
                "davis": True,
            }],
        }
        lons = np.linspace(4.0, 4.5, n_part)
        lats = np.full(n_part, 5.0)
        state = make_state(lons, lats, np.zeros(n_part))
        stats = synth.stats_for(sec, case, tmp_path, n_particles=n_part, planned_steps=4, numerics=num)
        synth.run(case, state, num, n_steps=4, stats=stats)

        res = open_statistics(str(store_path))
        acv = velocity_autocovariance(res, "m")
        disp = dispersion(res, "m")
        dav = davis_diffusivity(res, "m")
        assert np.all(acv["R_uu"].values == 0.0)
        assert np.all(np.isnan(acv["rho_uu"].values))
        assert np.isnan(float(acv["integral_time_uu_days"].values))
        assert bool(acv["reached_zero_uu"].values) is False
        assert np.all(disp["var_xx"].values == 0.0)
        assert np.all(dav["K_end_xx"].values == 0.0)

    # Sign-flipped constant velocity pairs: u_r = +u, u_t = -u
    q = 1e-3
    vel_sums = [
        "sum_ur", "sum_ut", "sum_ur__ur", "sum_ut__ut", "sum_ur__ut",
        "sum_vr", "sum_vt", "sum_vr__vr", "sum_vt__vt", "sum_vr__vt",
        "sum_ur__vt", "sum_vr__ut",
    ]
    blocks = {"velocity": {"count": "n_vel", "sums": vel_sums}}
    symbols = {"ur": "u", "ut": "u", "vr": "v", "vt": "v"}
    quants = {"u": {"quantum": q, "max": 6.0, "units": "m s-1"},
              "v": {"quantum": q, "max": 6.0, "units": "m s-1"}}
    zeros = np.zeros(3, dtype=np.int64)
    for tag, iu, n_p in (("flip_n1", 11, 1), ("flip_n3", 25, 3)):
        n_arr = np.full(3, n_p, dtype=np.int64)
        dense = {
            "n_vel": (n_arr, ("moment_age",)),
            "invalid_vel": (zeros, ("moment_age",)),
            "beyond_vel": (zeros, ("moment_age",)),
            "sum_ur": (np.full(3, n_p * iu, dtype=np.int64), ("moment_age",)),
            "sum_ut": (np.full(3, -n_p * iu, dtype=np.int64), ("moment_age",)),
            "sum_ur__ur": (np.full(3, n_p * iu * iu, dtype=np.int64), ("moment_age",)),
            "sum_ut__ut": (np.full(3, n_p * iu * iu, dtype=np.int64), ("moment_age",)),
            "sum_ur__ut": (np.full(3, -n_p * iu * iu, dtype=np.int64), ("moment_age",)),
            "sum_vr": (zeros, ("moment_age",)),
            "sum_vt": (zeros, ("moment_age",)),
            "sum_vr__vr": (zeros, ("moment_age",)),
            "sum_vt__vt": (zeros, ("moment_age",)),
            "sum_vr__vt": (zeros, ("moment_age",)),
            "sum_ur__vt": (zeros, ("moment_age",)),
            "sum_vr__ut": (zeros, ("moment_age",)),
            "ended": (np.zeros((3, 2), dtype=np.int64), ("moment_age", "end_state")),
        }
        st = _write_synthetic_age_moments(
            tmp_path, f"{tag}.zarr", [1.0, 2.0, 3.0], dense,
            blocks=blocks, symbols=symbols, quantities=quants, velocity="plain", n_particles=n_p,
        )
        acv = velocity_autocovariance(open_statistics(str(st)), "m")
        assert np.all(acv["R_uu"].values == 0.0)
        assert np.all(np.isnan(acv["rho_uu"].values))
        assert np.isnan(float(acv["integral_time_uu_days"].values))
        assert bool(acv["reached_zero_uu"].values) is False

    # Constant-value bin in dispersion with non-dyadic quantum gives exact 0.0 variance
    disp_blocks = {
        "displacement": {"count": "n_disp", "sums": ["sum_dx", "sum_dy", "sum_dx__dx", "sum_dy__dy", "sum_dx__dy"]},
        "field": {"count": "n_field", "sums": ["sum_c", "sum_c__c"]},
    }
    disp_syms = {"dx": "dx", "dy": "dy", "c": "fc"}
    disp_q = {
        "dx": {"quantum": 1e-3, "max": 5e7, "units": "m"},
        "dy": {"quantum": 1e-3, "max": 5e7, "units": "m"},
        "fc": {"quantum": 1e-3, "max": 100.0, "units": "1"},
    }
    n3 = np.full(2, 3, dtype=np.int64)
    z2 = np.zeros(2, dtype=np.int64)
    ic = 25
    disp_dense = {
        "n_disp": (n3, ("moment_age",)),
        "invalid_disp": (z2, ("moment_age",)),
        "beyond_disp": (z2, ("moment_age",)),
        "sum_dx": (np.full(2, 3 * ic, dtype=np.int64), ("moment_age",)),
        "sum_dy": (np.full(2, 3 * ic, dtype=np.int64), ("moment_age",)),
        "sum_dx__dx": (np.full(2, 3 * ic * ic, dtype=np.int64), ("moment_age",)),
        "sum_dy__dy": (np.full(2, 3 * ic * ic, dtype=np.int64), ("moment_age",)),
        "sum_dx__dy": (np.full(2, 3 * ic * ic, dtype=np.int64), ("moment_age",)),
        "n_field": (n3, ("moment_age",)),
        "invalid_field": (z2, ("moment_age",)),
        "beyond_field": (z2, ("moment_age",)),
        "sum_c": (np.full(2, 3 * ic, dtype=np.int64), ("moment_age",)),
        "sum_c__c": (np.full(2, 3 * ic * ic, dtype=np.int64), ("moment_age",)),
        "ended": (np.zeros((2, 2), dtype=np.int64), ("moment_age", "end_state")),
    }
    st_const = _write_synthetic_age_moments(
        tmp_path, "const_disp.zarr", [1.0, 2.0], disp_dense,
        blocks=disp_blocks, symbols=disp_syms, quantities=disp_q, n_particles=3,
    )
    d_const = dispersion(open_statistics(str(st_const)), "m")
    assert np.all(d_const["var_xx"].values == 0.0)
    assert np.all(d_const["var_yy"].values == 0.0)
    assert np.all(d_const["cov_xy"].values == 0.0)
    assert np.all(d_const["var_cc"].values == 0.0)


def test_single_sample_large_weighted_moments_exact_zero_and_nan_corr(tmp_path):
    # W * I^2 > 2^53 so even integer-unit division rounds to a small positive residual without n <= 1 masking.
    W = 1_000_000_007
    I = 4001
    n1 = np.full(2, 1, dtype=np.int64)
    w1 = np.full(2, W, dtype=np.int64)
    z2 = np.zeros(2, dtype=np.int64)
    ws = np.full(2, W * I, dtype=np.int64)
    wss = np.full(2, W * I * I, dtype=np.int64)
    dense = {
        "n_disp": (n1, ("moment_age",)),
        "n_disp_weight": (w1, ("moment_age",)),
        "invalid_disp": (z2, ("moment_age",)),
        "beyond_disp": (z2, ("moment_age",)),
        "sum_dx": (np.full(2, I, dtype=np.int64), ("moment_age",)),
        "sum_dy": (z2, ("moment_age",)),
        "sum_dx__dx": (np.full(2, I * I, dtype=np.int64), ("moment_age",)),
        "sum_dy__dy": (z2, ("moment_age",)),
        "sum_dx__dy": (z2, ("moment_age",)),
        "wsum_dx": (ws, ("moment_age",)),
        "wsum_dy": (z2, ("moment_age",)),
        "wsum_dx__dx": (wss, ("moment_age",)),
        "wsum_dy__dy": (z2, ("moment_age",)),
        "wsum_dx__dy": (z2, ("moment_age",)),
        "n_vel": (n1, ("moment_age",)),
        "n_vel_weight": (w1, ("moment_age",)),
        "invalid_vel": (z2, ("moment_age",)),
        "beyond_vel": (z2, ("moment_age",)),
        "sum_ur": (np.full(2, I, dtype=np.int64), ("moment_age",)),
        "sum_ut": (np.full(2, I, dtype=np.int64), ("moment_age",)),
        "sum_ur__ur": (np.full(2, I * I, dtype=np.int64), ("moment_age",)),
        "sum_ut__ut": (np.full(2, I * I, dtype=np.int64), ("moment_age",)),
        "sum_ur__ut": (np.full(2, I * I, dtype=np.int64), ("moment_age",)),
        "sum_vr": (z2, ("moment_age",)),
        "sum_vt": (z2, ("moment_age",)),
        "sum_vr__vr": (z2, ("moment_age",)),
        "sum_vt__vt": (z2, ("moment_age",)),
        "sum_vr__vt": (z2, ("moment_age",)),
        "sum_ur__vt": (z2, ("moment_age",)),
        "sum_vr__ut": (z2, ("moment_age",)),
        "wsum_ur": (ws, ("moment_age",)),
        "wsum_ut": (ws, ("moment_age",)),
        "wsum_ur__ur": (wss, ("moment_age",)),
        "wsum_ut__ut": (wss, ("moment_age",)),
        "wsum_ur__ut": (wss, ("moment_age",)),
        "wsum_vr": (z2, ("moment_age",)),
        "wsum_vt": (z2, ("moment_age",)),
        "wsum_vr__vr": (z2, ("moment_age",)),
        "wsum_vt__vt": (z2, ("moment_age",)),
        "wsum_vr__vt": (z2, ("moment_age",)),
        "wsum_ur__vt": (z2, ("moment_age",)),
        "wsum_vr__ut": (z2, ("moment_age",)),
        "n_davis": (n1, ("moment_age",)),
        "n_davis_weight": (w1, ("moment_age",)),
        "invalid_davis": (z2, ("moment_age",)),
        "beyond_davis": (z2, ("moment_age",)),
        "sum_ut__dx": (np.full(2, I * I, dtype=np.int64), ("moment_age",)),
        "sum_ut__dy": (z2, ("moment_age",)),
        "sum_vt__dx": (z2, ("moment_age",)),
        "sum_vt__dy": (z2, ("moment_age",)),
        "sum_ur__dx": (np.full(2, I * I, dtype=np.int64), ("moment_age",)),
        "sum_ur__dy": (z2, ("moment_age",)),
        "sum_vr__dx": (z2, ("moment_age",)),
        "sum_vr__dy": (z2, ("moment_age",)),
        "sum_davis_ut": (np.full(2, I, dtype=np.int64), ("moment_age",)),
        "sum_davis_vt": (z2, ("moment_age",)),
        "sum_davis_ur": (np.full(2, I, dtype=np.int64), ("moment_age",)),
        "sum_davis_vr": (z2, ("moment_age",)),
        "sum_davis_dx": (np.full(2, I, dtype=np.int64), ("moment_age",)),
        "sum_davis_dy": (z2, ("moment_age",)),
        "wsum_ut__dx": (wss, ("moment_age",)),
        "wsum_ut__dy": (z2, ("moment_age",)),
        "wsum_vt__dx": (z2, ("moment_age",)),
        "wsum_vt__dy": (z2, ("moment_age",)),
        "wsum_ur__dx": (wss, ("moment_age",)),
        "wsum_ur__dy": (z2, ("moment_age",)),
        "wsum_vr__dx": (z2, ("moment_age",)),
        "wsum_vr__dy": (z2, ("moment_age",)),
        "wsum_davis_ut": (ws, ("moment_age",)),
        "wsum_davis_vt": (z2, ("moment_age",)),
        "wsum_davis_ur": (ws, ("moment_age",)),
        "wsum_davis_vr": (z2, ("moment_age",)),
        "wsum_davis_dx": (ws, ("moment_age",)),
        "wsum_davis_dy": (z2, ("moment_age",)),
        "ended": (np.zeros((2, 2), dtype=np.int64), ("moment_age", "end_state")),
    }
    blocks = {
        "displacement": {"count": "n_disp", "sums": ["sum_dx", "sum_dy", "sum_dx__dx", "sum_dy__dy", "sum_dx__dy"]},
        "velocity": {"count": "n_vel", "sums": [
            "sum_ur", "sum_ut", "sum_ur__ur", "sum_ut__ut", "sum_ur__ut",
            "sum_vr", "sum_vt", "sum_vr__vr", "sum_vt__vt", "sum_vr__vt",
            "sum_ur__vt", "sum_vr__ut",
        ]},
        "davis": {"count": "n_davis", "sums": [
            "sum_ut__dx", "sum_ut__dy", "sum_vt__dx", "sum_vt__dy",
            "sum_ur__dx", "sum_ur__dy", "sum_vr__dx", "sum_vr__dy",
            "sum_davis_ut", "sum_davis_vt", "sum_davis_ur", "sum_davis_vr",
            "sum_davis_dx", "sum_davis_dy",
        ]},
    }
    symbols = {
        "dx": "dx", "dy": "dy", "ur": "u", "ut": "u", "vr": "v", "vt": "v",
        "davis_ut": "u", "davis_vt": "v", "davis_ur": "u", "davis_vr": "v",
        "davis_dx": "dx", "davis_dy": "dy",
    }
    quants = {
        "dx": {"quantum": 1.0, "max": 5e7, "units": "m"},
        "dy": {"quantum": 1.0, "max": 5e7, "units": "m"},
        "u": {"quantum": 1e-3, "max": 6.0, "units": "m s-1"},
        "v": {"quantum": 1e-3, "max": 6.0, "units": "m s-1"},
    }
    st = _write_synthetic_age_moments(
        tmp_path, "single_weighted.zarr", [1.0, 2.0], dense,
        blocks=blocks, symbols=symbols, quantities=quants,
        velocity="plain", n_particles=1, weight_quantum=1e-6,
    )
    res = open_statistics(str(st))
    disp = dispersion(res, "m", weighted=True)
    dav = davis_diffusivity(res, "m", weighted=True)
    acv = velocity_autocovariance(res, "m", weighted=True)
    assert np.all(disp["var_xx"].values == 0.0)
    assert np.all(dav["K_end_xx"].values == 0.0)
    assert np.all(acv["R_uu"].values == 0.0)
    assert np.all(np.isnan(acv["rho_uu"].values))
    assert np.isnan(float(acv["integral_time_uu_days"].values))
    assert bool(acv["reached_zero_uu"].values) is False


def test_write_groups_preserves_release_fingerprint_through_legs_merge(tmp_path):
    case = synth.case_2d(n_time=10, u=0.2, v=0.0, calendar="proleptic_gregorian")
    dt = 3600.0
    num = NumericsConfig(dt=dt, integrator="euler", temporal_interp=True)
    lons = np.array([4.0, 4.2, 4.4, 4.6], dtype=np.float64)
    lats = np.full(4, 5.0, dtype=np.float64)
    state = make_state(lons, lats, np.zeros(4))

    sec_p1 = {
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}},
        "labels": {"sectors": {"grid": "g", "boxes": {"A": [4.0, 5.0, 3.0, 7.0], "B": [5.0, 6.0, 3.0, 7.0]}}},
        "items": [{"name": "reg", "type": "regions", "labels": "sectors", "per_particle": True}],
    }
    leg0 = tmp_path / "leg0.zarr"
    leg1 = tmp_path / "leg1.zarr"
    traj0 = tmp_path / "traj0.nc"
    rst0 = tmp_path / "leg0_restart.nc"
    st0 = synth.stats_for(dict(sec_p1, output_path=str(leg0)), case, tmp_path,
                          n_particles=4, planned_steps=4, numerics=num)
    synth.run(case, state, num, n_steps=2, stats=st0, path=str(traj0),
              checkpoint_freq=2, restart_path=str(rst0))
    ckpt = load_restart(str(rst0))
    st1 = synth.stats_for(dict(sec_p1, output_path=str(leg1)), case, tmp_path,
                          n_particles=4, planned_steps=4, numerics=num, restart=ckpt["statistics"])
    synth.run(case, ckpt["state"], num, n_steps=2, stats=st1, start_step_i=2, sim_time_start=2.0 * dt)

    merged = tmp_path / "legs_merged.zarr"
    concat_statistics([str(leg0), str(leg1)], str(merged), kind="legs")
    r_leg0 = open_statistics(str(leg0))
    r_legs = open_statistics(str(merged))
    want_fp = r_leg0.attrs["release_fingerprint"]
    assert r_legs.attrs["jobs"][0].get("release_fingerprint") == want_fp

    gpath = tmp_path / "g_legs.nc"
    write_groups(str(gpath), r_legs, np.array([0, 1, 0, 1], dtype=np.int32))
    meta = read_group_values(GroupsSpec(file=str(gpath), var="group"))
    assert meta["jobs"][0].get("release_fingerprint") == want_fp

    sec_p2 = {
        "groups": {"file": str(gpath), "var": "group"},
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}},
        "items": [{"name": "c", "type": "counts", "grid": "g", "by": ["cell", "group"]}],
    }
    # Unchanged second pass runs cleanly
    st_ok = synth.stats_for(dict(sec_p2, output_path=str(tmp_path / "p2_ok.zarr")), case, tmp_path,
                            n_particles=4, planned_steps=4, numerics=num)
    synth.run(case, state, num, n_steps=4, stats=st_ok)

    # Shifted seed positions of the same length are refused by release fingerprint
    bad_state = make_state(lons + 0.01, lats, np.zeros(4))
    st_bad = synth.stats_for(dict(sec_p2, output_path=str(tmp_path / "p2_bad.zarr")), case, tmp_path,
                             n_particles=4, planned_steps=4, numerics=num)
    with pytest.raises(ValueError, match=r"release fingerprint.*job 0"):
        synth.run(case, bad_state, num, n_steps=4, stats=st_bad)


def test_shards_merge_carries_no_release_fingerprint(tmp_path):
    # A shard's fingerprint covers only its own particles: a shards merge keeps none,
    # so a second pass over the whole job is not refused by a partial fingerprint.
    case = synth.case_2d(n_time=10, u=0.2, v=0.0, calendar="proleptic_gregorian")
    dt = 3600.0
    num = NumericsConfig(dt=dt, integrator="euler", temporal_interp=True)
    lons = np.array([4.0, 4.2, 4.4, 4.6], dtype=np.float64)
    lats = np.full(4, 5.0, dtype=np.float64)
    sec_p1 = {
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}},
        "labels": {"sectors": {"grid": "g", "boxes": {"A": [4.0, 5.0, 3.0, 7.0], "B": [5.0, 6.0, 3.0, 7.0]}}},
        "headroom": {"particles": 4, "steps": 4},
        "items": [{"name": "reg", "type": "regions", "labels": "sectors", "per_particle": True}],
    }
    stores = []
    for k, (lo, hi) in enumerate(((0, 2), (2, 4))):
        out = tmp_path / f"shard{k}.zarr"
        st = synth.stats_for(dict(sec_p1, output_path=str(out)), case, tmp_path,
                             n_particles=hi - lo, planned_steps=4, numerics=num,
                             particle_offset=lo, data=DataConfig(particle_offset=lo))
        synth.run(case, make_state(lons[lo:hi], lats[lo:hi], np.zeros(hi - lo)), num,
                  n_steps=4, stats=st, path=str(tmp_path / f"traj{k}.nc"), particle_offset=lo)
        stores.append(str(out))
    merged = tmp_path / "shards_merged.zarr"
    concat_statistics(stores, str(merged), kind="shards", expected_particles=4)
    r_sh = open_statistics(str(merged))
    assert "release_fingerprint" not in r_sh.attrs
    assert all("release_fingerprint" not in j for j in r_sh.attrs["jobs"])

    gpath = tmp_path / "g_shards.nc"
    write_groups(str(gpath), r_sh, np.array([0, 1, 0, 1], dtype=np.int32))
    meta = read_group_values(GroupsSpec(file=str(gpath), var="group"))
    assert meta["jobs"][0].get("release_fingerprint") is None
    sec_p2 = {
        "groups": {"file": str(gpath), "var": "group"},
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}},
        "items": [{"name": "c", "type": "counts", "grid": "g", "by": ["cell", "group"]}],
    }
    st2 = synth.stats_for(dict(sec_p2, output_path=str(tmp_path / "p2.zarr")), case, tmp_path,
                          n_particles=4, planned_steps=4, numerics=num)
    synth.run(case, make_state(lons, lats, np.zeros(4)), num, n_steps=4, stats=st2)


def test_write_groups_preserves_release_fingerprint_through_jobs_merge(tmp_path):
    case = synth.case_2d(n_time=10, u=0.2, v=0.0, calendar="proleptic_gregorian")
    dt = 3600.0
    num = NumericsConfig(dt=dt, integrator="euler", temporal_interp=True)
    lons0 = np.array([4.0, 4.2, 4.4], dtype=np.float64)
    lons1 = np.array([4.1, 4.3, 4.5, 4.7], dtype=np.float64)
    state0 = make_state(lons0, np.full(3, 5.0), np.zeros(3))
    state1 = make_state(lons1, np.full(4, 5.0), np.zeros(4))

    sec_p1 = {
        "headroom": {"particles": 10, "steps": 20},
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}},
        "labels": {"sectors": {"grid": "g", "boxes": {"A": [4.0, 5.0, 3.0, 7.0], "B": [5.0, 6.0, 3.0, 7.0]}}},
        "items": [{"name": "reg", "type": "regions", "labels": "sectors", "per_particle": True}],
    }
    j0 = tmp_path / "j0.zarr"
    j1 = tmp_path / "j1.zarr"
    st0 = synth.stats_for(dict(sec_p1, output_path=str(j0), job=0), case, tmp_path,
                          n_particles=3, planned_steps=4, numerics=num)
    synth.run(case, state0, num, n_steps=4, stats=st0, sim_time_start=0.0)
    st1 = synth.stats_for(dict(sec_p1, output_path=str(j1), job=1), case, tmp_path,
                          n_particles=4, planned_steps=4, numerics=num)
    synth.run(case, state1, num, n_steps=4, stats=st1, sim_time_start=dt)

    merged = tmp_path / "jobs_merged.zarr"
    concat_statistics([str(j0), str(j1)], str(merged), kind="jobs")
    r_j0 = open_statistics(str(j0))
    r_j1 = open_statistics(str(j1))
    r_jobs = open_statistics(str(merged))
    assert "release_fingerprint" not in r_jobs.attrs
    by_job_store = {int(e["job"]): e for e in r_jobs.attrs["jobs"]}
    assert by_job_store[0].get("release_fingerprint") == r_j0.attrs["release_fingerprint"]
    assert by_job_store[1].get("release_fingerprint") == r_j1.attrs["release_fingerprint"]

    gpath = tmp_path / "g_jobs.nc"
    write_groups(str(gpath), r_jobs, np.array([0, 1, 0, 1, 2, 0, 2], dtype=np.int32))
    meta = read_group_values(GroupsSpec(file=str(gpath), var="group"))
    assert meta["jobs"][0].get("release_fingerprint") == r_j0.attrs["release_fingerprint"]
    assert meta["jobs"][1].get("release_fingerprint") == r_j1.attrs["release_fingerprint"]

    sec_p2 = {
        "job": 1,
        "headroom": {"particles": 10, "steps": 20},
        "groups": {"file": str(gpath), "var": "group"},
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}},
        "items": [{"name": "c", "type": "counts", "grid": "g", "by": ["cell", "group"]}],
    }
    # Unchanged second pass for job 1 succeeds
    st_ok = synth.stats_for(dict(sec_p2, output_path=str(tmp_path / "p2_j1_ok.zarr")), case, tmp_path,
                            n_particles=4, planned_steps=4, numerics=num)
    synth.run(case, state1, num, n_steps=4, stats=st_ok, sim_time_start=dt)

    # Shifted seed positions for job 1 are refused naming job 1
    bad_state1 = make_state(lons1 + 0.01, np.full(4, 5.0), np.zeros(4))
    st_bad = synth.stats_for(dict(sec_p2, output_path=str(tmp_path / "p2_j1_bad.zarr")), case, tmp_path,
                             n_particles=4, planned_steps=4, numerics=num)
    with pytest.raises(ValueError, match=r"release fingerprint.*job 1"):
        synth.run(case, bad_state1, num, n_steps=4, stats=st_bad, sim_time_start=dt)


@pytest.fixture(scope="module")
def _refusal_store(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("refusal_store")
    dt = 3600.0
    case = synth.case_2d(n_time=6, u=0.1, v=0.0)
    st = tmp / "refusal.zarr"
    sec = {
        "output_path": str(st),
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}},
        "labels": {"sectors": {"grid": "g", "boxes": {"A": [4.0, 5.0, 3.0, 7.0], "B": [5.0, 6.0, 3.0, 7.0]}}},
        "items": [
            {"name": "c", "type": "counts", "grid": "g", "by": ["cell"]},
            {"name": "r_bare", "type": "regions", "labels": "sectors",
             "per_particle": False, "log": False, "first_entries": False},
            {"name": "r_fe", "type": "regions", "labels": "sectors",
             "per_particle": False, "log": False, "first_entries": True},
            {"name": "sn_bare", "type": "snapshots", "labels": "sectors",
             "by": ["label"], "ages_days": [1.0 / 24.0]},
            {"name": "m_one", "type": "age_moments", "ages_days": [1.0 / 24.0],
             "displacement": True},
            {"name": "m_two", "type": "age_moments", "ages_days": [1.0 / 24.0, 2.0 / 24.0],
             "displacement": True},
            {"name": "m_vel", "type": "age_moments", "ages_days": [1.0 / 24.0, 2.0 / 24.0],
             "velocity": True},
        ],
    }
    num = NumericsConfig(dt=dt, integrator="euler", temporal_interp=True)
    state = make_state(np.array([4.25]), np.array([5.25]), np.zeros(1))
    stats = synth.stats_for(sec, case, tmp, n_particles=1, planned_steps=2, numerics=num)
    synth.run(case, state, num, n_steps=2, stats=stats)
    return st, open_statistics(str(st))


@pytest.mark.parametrize("case_id,item_name,helper_name,call", [
    ("missing_item_fss", "nope", "first_stay_survival", lambda r: first_stay_survival(r, "nope", 0, by=None)),
    ("missing_item_disp", "nope", "dispersion", lambda r: dispersion(r, "nope")),
    ("wrong_type_fss", "c", "first_stay_survival", lambda r: first_stay_survival(r, "c", 0, by=None)),
    ("wrong_type_stays", "c", "stays", lambda r: stays(r, "c")),
    ("wrong_type_tt", "c", "transit_times", lambda r: transit_times(r, "c", 0, 1)),
    ("wrong_type_conn_fe", "c", "connectivity", lambda r: connectivity(r, "c", kind="first_entry")),
    ("wrong_type_conn_time", "r_bare", "connectivity", lambda r: connectivity(r, "r_bare", kind="time")),
    ("wrong_type_conn_age", "c", "connectivity", lambda r: connectivity(r, "c", kind="at_age")),
    ("wrong_type_disp", "c", "dispersion", lambda r: dispersion(r, "c")),
    ("wrong_type_diff", "c", "diffusivity", lambda r: diffusivity(r, "c", "xx")),
    ("wrong_type_davis", "c", "davis_diffusivity", lambda r: davis_diffusivity(r, "c")),
    ("wrong_type_acv", "c", "velocity_autocovariance", lambda r: velocity_autocovariance(r, "c")),
    ("bad_by", "r_bare", "first_stay_survival", lambda r: first_stay_survival(r, "r_bare", 0, by="bad")),
    ("bad_reg_int", "r_bare", "first_stay_survival", lambda r: first_stay_survival(r, "r_bare", 99, by=None)),
    ("bad_reg_tuple", "r_bare", "first_stay_survival", lambda r: first_stay_survival(r, "r_bare", (5, 0), by=None)),
    ("bad_reg_type", "r_bare", "first_stay_survival", lambda r: first_stay_survival(r, "r_bare", "A", by=None)),
    ("fss_no_cohorts", "r_bare", "first_stay_survival", lambda r: first_stay_survival(r, "r_bare", 0, by="cohort")),
    ("fss_no_pp_or_log", "r_bare", "first_stay_survival", lambda r: first_stay_survival(r, "r_bare", 0, by=None)),
    ("bad_min_days_neg", "r_bare", "stays", lambda r: stays(r, "r_bare", min_days=-1.0)),
    ("bad_min_days_str", "r_bare", "stays", lambda r: stays(r, "r_bare", min_days="nope")),
    ("stays_no_log", "r_bare", "stays", lambda r: stays(r, "r_bare")),
    ("bad_which", "r_bare", "transit_times", lambda r: transit_times(r, "r_bare", 0, 1, which="bad")),
    ("tt_no_log", "r_bare", "transit_times", lambda r: transit_times(r, "r_bare", 0, 1)),
    ("bad_kind", "c", "connectivity", lambda r: connectivity(r, "c", kind="bad")),
    ("conn_no_fe", "r_bare", "connectivity", lambda r: connectivity(r, "r_bare", kind="first_entry")),
    ("conn_fe_no_cohort", "r_fe", "connectivity", lambda r: connectivity(r, "r_fe", kind="first_entry")),
    ("conn_time_no_dims", "c", "connectivity", lambda r: connectivity(r, "c", kind="time")),
    ("conn_age_no_cohort", "sn_bare", "connectivity", lambda r: connectivity(r, "sn_bare", kind="at_age")),
    ("disp_unweighted", "m_two", "dispersion", lambda r: dispersion(r, "m_two", weighted=True)),
    ("disp_no_block", "m_vel", "dispersion", lambda r: dispersion(r, "m_vel")),
    ("diff_bad_comp", "m_two", "diffusivity", lambda r: diffusivity(r, "m_two", "zz")),
    ("diff_missing_var", "m_two", "diffusivity", lambda r: diffusivity(r, "m_two", "cc")),
    ("diff_one_age", "m_one", "diffusivity", lambda r: diffusivity(r, "m_one", "xx")),
    ("diff_bad_plateau_shape", "m_two", "diffusivity", lambda r: diffusivity(r, "m_two", "xx", plateau_days=(1.0,))),
    ("diff_bad_plateau_order", "m_two", "diffusivity", lambda r: diffusivity(r, "m_two", "xx", plateau_days=(2.0, 1.0))),
    ("diff_empty_plateau", "m_two", "diffusivity", lambda r: diffusivity(r, "m_two", "xx", plateau_days=(10.0, 20.0))),
    ("diff_unweighted", "m_two", "diffusivity", lambda r: diffusivity(r, "m_two", "xx", weighted=True)),
    ("davis_no_block", "m_two", "davis_diffusivity", lambda r: davis_diffusivity(r, "m_two")),
    ("davis_unweighted", "m_two", "davis_diffusivity", lambda r: davis_diffusivity(r, "m_two", weighted=True)),
    ("acv_no_block", "m_two", "velocity_autocovariance", lambda r: velocity_autocovariance(r, "m_two")),
    ("acv_unweighted", "m_vel", "velocity_autocovariance", lambda r: velocity_autocovariance(r, "m_vel", weighted=True)),
    ("pos_no_table", "sn_bare", "positions_at_age", lambda r: positions_at_age(r, "sn_bare", 1.0 / 24.0)),
    ("pos_wrong_type", "c", "positions_at_age", lambda r: positions_at_age(r, "c", 1.0 / 24.0)),
    ("ftle_no_seed_grid", "sn_bare", "ftle", lambda r: ftle(r, "sn_bare", 1.0 / 24.0)),
    ("ftle_wrong_type", "c", "ftle", lambda r: ftle(r, "c", 1.0 / 24.0)),
    ("cs_no_class", "c", "class_spread", lambda r: class_spread(r, "c", "count")),
    ("cs_missing_arr", "c", "class_spread", lambda r: class_spread(r, "c", "nope")),
    ("bt_missing_table", "c", "bin_table", lambda r: bin_table(r, "c", "path_m", by="cohort")),
    ("bt_no_classes", "_set", "bin_table", lambda r: bin_table(r, "_set", "particle", by="class")),
    ("bt_no_groups", "_set", "bin_table", lambda r: bin_table(r, "_set", "particle", by="group")),
    ("bt_no_cohorts", "_set", "bin_table", lambda r: bin_table(r, "_set", "particle", by="cohort")),
])
def test_helper_refusals_name_store_item_and_helper(_refusal_store, case_id, item_name, helper_name, call):
    st_path, res = _refusal_store
    with pytest.raises(ValueError) as exc_info:
        call(res)
    msg = str(exc_info.value)
    assert str(st_path) in msg, f"{case_id}: missing store path in {msg!r}"
    assert repr(item_name) in msg, f"{case_id}: missing item {item_name!r} in {msg!r}"
    assert helper_name in msg, f"{case_id}: missing helper {helper_name!r} in {msg!r}"


# ---------------------------------------------------------------------------
# Additional coverage: multi-layer regions, weighted/empty moments,
# backward runs, and grouped multi-layer at-age connectivity
# ---------------------------------------------------------------------------

def _write_two_layer_labels(path: Path) -> Path:
    lon_edges = np.arange(3.0, 7.01, 0.5)
    lat_edges = np.arange(3.0, 7.01, 0.5)
    lon_c = 0.5 * (lon_edges[:-1] + lon_edges[1:])
    lat_c = 0.5 * (lat_edges[:-1] + lat_edges[1:])
    xx, _yy = np.meshgrid(lon_c, lat_c)
    lab = np.full((2, lat_c.size, lon_c.size), -1, dtype=np.int32)
    lab[0, (xx >= 4.0) & (xx < 5.0)] = 0
    lab[0, (xx >= 5.0) & (xx < 6.0)] = 1
    lab[1, (xx >= 4.0) & (xx < 5.5)] = 0
    lab[1, (xx >= 5.5) & (xx < 6.0)] = 1
    xr.Dataset(
        {"lab": (("layer", "lat", "lon"), lab)},
        coords={"lon": lon_c, "lat": lat_c},
    ).to_netcdf(path)
    return path


def test_first_stay_survival_empty_all_censored_from_release_and_multilayer(tmp_path):
    dt = 3600.0
    lpath = _write_two_layer_labels(tmp_path / "two_layers.nc")
    sec = {
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}},
        "labels": {"L": {"grid": "g", "file": str(lpath), "var": "lab"}},
        "cohorts": {"by": ["release_label"], "release_label": {"labels": "L", "layer": 0}},
        "items": [
            {"name": "reg_tab", "type": "regions", "labels": "L", "by": ["cohort"],
             "per_particle": True, "log": False},
            {"name": "reg_rows", "type": "regions", "labels": "L", "by": ["cohort"],
             "per_particle": False, "log": True},
        ],
    }
    # 4 particles:
    # p0: released in A0 & A1 (4.25), g=0 -> 5.25 (exits A0 at n=1, stays in A1), g=1 -> 5.75 (exits A1 at n=2, enters B1), g=2 -> 5.75
    # p1: released in A0 & A1 (4.25), g=0 -> 4.25, g=1 -> 3.25 (exits A0 & A1 at n=2), g=2 -> 3.25
    # p2: released in B0 & A1 (5.25), g=0 -> 5.25, g=1 -> 5.25 BEACHED (exits B0 & A1 at n=2 beached), g=2 -> 5.25 BEACHED
    # p3: released outside (3.25), g=0..1 -> 3.25, g=2 -> 4.25 (enters A0 & A1 at n=3, open with duration 0)
    lon0 = [4.25, 4.25, 5.25, 3.25]
    lat0 = [5.25] * 4
    track = [
        ([5.25, 4.25, 5.25, 3.25], lat0, [_ALIVE, _ALIVE, _ALIVE, _ALIVE]),
        ([5.75, 3.25, 5.25, 3.25], lat0, [_ALIVE, _ALIVE, _BEACHED, _ALIVE]),
        ([5.75, 3.25, 5.25, 4.25], lat0, [_ALIVE, _ALIVE, _BEACHED, _ALIVE]),
    ]
    st = _drive_hand_store(tmp_path, sec, lon0, lat0, [0] * 4, track, dt=dt, store_name="ml.zarr")
    res = open_statistics(str(st))

    # Table vs rows parity across both layers (0 and 1)
    for lay in (0, 1):
        for lab_i in (0, 1):
            a = first_stay_survival(res, "reg_tab", (lay, lab_i), by=None)
            b = first_stay_survival(res, "reg_rows", (lay, lab_i), by=None)
            for k in ("time", "survival", "at_risk", "events"):
                np.testing.assert_allclose(a[k], b[k])
            for k in ("n", "censored_open", "censored_beached", "censored_outside"):
                assert a[k] == b[k]
            if np.isnan(a["censored_fraction"]):
                assert np.isnan(b["censored_fraction"])
            else:
                assert a["censored_fraction"] == b["censored_fraction"]

    # Layer 1, label 0: stays starting at release (p0 2h left, p1 2h left, p2 2h beached) + p3 0h open
    s_10 = first_stay_survival(res, "reg_tab", (1, 0), by=None)
    assert s_10["n"] == 4
    np.testing.assert_allclose(s_10["time"], [2.0 * dt])
    assert s_10["at_risk"].tolist() == [3]
    assert s_10["events"].tolist() == [2]
    np.testing.assert_allclose(s_10["survival"], [1.0 / 3.0])
    assert (s_10["censored_open"], s_10["censored_beached"], s_10["censored_outside"]) == (1, 1, 0)

    # Layer 1, label 1: only p0 enters at n=2 and stays open -> all censored (censored_fraction == 1.0)
    s_11 = first_stay_survival(res, "reg_tab", (1, 1), by=None)
    assert s_11["n"] == 1
    assert s_11["time"].size == 0
    assert s_11["survival"].size == 0
    assert s_11["censored_open"] == 1
    assert s_11["censored_fraction"] == 1.0

    # Empty risk set: cohort released in B0 (label 1) never enters layer 1, label 1 -> n == 0, NaN fraction
    rl = res.items["reg_tab"].coords["release_label"].values.tolist()
    c_b0 = rl.index(1)
    by_coh = first_stay_survival(res, "reg_tab", (1, 1), by="cohort")
    assert by_coh[c_b0]["n"] == 0
    assert by_coh[c_b0]["time"].size == 0
    assert np.isnan(by_coh[c_b0]["censored_fraction"])


def test_weighted_and_zero_count_bins_across_moment_helpers(tmp_path):
    from kelp.statistics.store import read_generation

    case = synth.case_2d(n_time=8, u=0.0, v=0.0)
    lat_n = np.asarray(case.mesh.nodes_lat)
    u_nod = np.broadcast_to(0.1 + 0.3 * (lat_n - 4.0), (8, lat_n.size)).copy()
    v_nod = np.broadcast_to(0.05 + 0.2 * (lat_n - 4.0), (8, lat_n.size)).copy()
    case.ds["unod"] = (("time", "nod2"), u_nod)
    case.ds["vnod"] = (("time", "nod2"), v_nod)
    case.mode = case.mode.__class__(Fdrift2D=True, Fdrift3D=False, var_u="unod", var_v="vnod")

    dt = 3600.0
    num = NumericsConfig(dt=dt, integrator="euler", temporal_interp=True, uv_interp="barycentric")

    # 6 particles: 3 released at step 0 (cohort 0), 3 at step 3 (cohort 1 -> ages 2,3,4 have n == 0)
    lons = np.full(6, 4.0, dtype=np.float64)
    lats = np.array([4.2, 4.8, 5.4, 4.3, 4.9, 5.5], dtype=np.float64)
    rs = np.array([0, 0, 0, 3, 3, 3], dtype=np.int32)
    state = make_state(lons, lats, np.zeros(6)).replace(
        release_step=rs,
        status=np.where(rs > 0, _NOT_RELEASED, _ALIVE).astype(np.int8),
    )

    gpath = tmp_path / "groups.nc"
    xr.Dataset(
        {"particle": (("row",), np.arange(6, dtype=np.int64)),
         "group": (("row",), np.array([0, 0, 1, 0, 1, 1], dtype=np.int32))}
    ).to_netcdf(gpath)

    lon_c = np.arange(3.0, 7.01, 0.25)
    lat_c = np.arange(3.0, 7.01, 0.25)
    xx, yy = np.meshgrid(lon_c, lat_c)
    fpath = tmp_path / "fields.nc"
    xr.Dataset(
        {"c": (("lat", "lon"), yy.astype(np.float64)),
         "a": (("lat", "lon"), xx.astype(np.float64))},
        coords={"lon": lon_c, "lat": lat_c},
    ).to_netcdf(fpath)

    weights = resolve_weights(
        WeightsSpec(quantum=1e-3, units="Sv"),
        np.array([0.2, 0.5, 1.3, 0.4, 0.8, 1.6]),
        n_particles=6,
    )
    st_path = tmp_path / "weighted_moments.zarr"
    sec = {
        "output_path": str(st_path),
        "weights": {"quantum": 1e-3, "units": "Sv"},
        "groups": {"file": str(gpath), "var": "group"},
        "grids": {"g": {"lonlat": {"lon": [2.875, 7.125, 0.25], "lat": [2.875, 7.125, 0.25]}}},
        "fields": {
            "fc": {"grid": "g", "file": str(fpath), "var": "c"},
            "fa": {"grid": "g", "file": str(fpath), "var": "a"},
        },
        "cohorts": {"by": ["release_time"]},
        "quantities": {
            "dx": {"quantum": 2.0, "max": 1e6},
            "dy": {"quantum": 5.0, "max": 1e6},
            "u": {"quantum": 1e-3, "max": 6.0},
            "v": {"quantum": 2e-3, "max": 6.0},
            "fc": {"quantum": 1e-4, "max": 10.0},
            "fa": {"quantum": 2e-4, "max": 10.0},
        },
        "items": [{
            "name": "m",
            "type": "age_moments",
            "ages_days": [1.0 / 24.0, 2.0 / 24.0, 3.0 / 24.0, 4.0 / 24.0],
            "by": ["cohort", "group"],
            "displacement": True,
            "across": "fc",
            "along": "fa",
            "velocity": True,
            "davis": True,
            "weighted": True,
        }],
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        stats = synth.stats_for(sec, case, tmp_path, n_particles=6, planned_steps=4,
                                numerics=num, particle_weights=weights)
        synth.run(case, state, num, n_steps=4, stats=stats)

    res = open_statistics(str(st_path))
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        disp = dispersion(res, "m", weighted=True)
        diff_x = diffusivity(res, "m", "xx", plateau_days=(1.0 / 24.0, 3.0 / 24.0), weighted=True)
        diff_c = diffusivity(res, "m", "cc", weighted=True)
        diff_a = diffusivity(res, "m", "aa", weighted=True)
        dav = davis_diffusivity(res, "m", weighted=True)
        acv = velocity_autocovariance(res, "m", weighted=True)
    assert len(wrec) == 0, f"unexpected warnings: {[str(w.message) for w in wrec]}"

    # Independent verification against raw integer generation arrays for cohort 0, group 0
    raw = read_generation(str(st_path), res.generation, verify=False)["dense"]["m"]
    w_d = raw["n_disp_weight"][0][:, 0, 0].astype(np.float64)
    mix = raw["wsum_dx"][0][:, 0, 0].astype(np.float64) / w_d
    miy = raw["wsum_dy"][0][:, 0, 0].astype(np.float64) / w_d
    cxy = (raw["wsum_dx__dy"][0][:, 0, 0].astype(np.float64) / w_d - mix * miy) * (2.0 * 5.0)
    np.testing.assert_allclose(disp["cov_xy"].values[:, 0, 0], cxy, rtol=1e-13)

    w_dav = raw["n_davis_weight"][0][:, 0, 0].astype(np.float64)
    mi_vt = raw["wsum_davis_vt"][0][:, 0, 0].astype(np.float64) / w_dav
    mi_dx = raw["wsum_davis_dx"][0][:, 0, 0].astype(np.float64) / w_dav
    k_yx = (raw["wsum_vt__dx"][0][:, 0, 0].astype(np.float64) / w_dav - mi_vt * mi_dx) * (2e-3 * 2.0)
    np.testing.assert_allclose(dav["K_end_yx"].values[:, 0, 0], k_yx, rtol=1e-13)

    w_v = raw["n_vel_weight"][0][:, 0, 0].astype(np.float64)
    mi_ur = raw["wsum_ur"][0][:, 0, 0].astype(np.float64) / w_v
    mi_ut = raw["wsum_ut"][0][:, 0, 0].astype(np.float64) / w_v
    r_uu = (raw["wsum_ur__ut"][0][:, 0, 0].astype(np.float64) / w_v - mi_ur * mi_ut) * (1e-3 ** 2)
    np.testing.assert_allclose(acv["R_uu"].values[:, 0, 0], r_uu, rtol=1e-13)

    # Check weighted diffusivity matches finite difference of weighted variance
    vxx = disp["var_xx"].values[:, 0, 0]
    t = disp.coords["ages_days"].values * 86400.0
    assert float(diff_x["K"].values[0, 0, 0]) == pytest.approx((vxx[1] - vxx[0]) / (2.0 * (t[1] - t[0])), rel=1e-12)
    assert np.all(np.isfinite(diff_c["K"].values[:, 0, 0]))
    assert np.all(np.isfinite(diff_a["K"].values[:, 0, 0]))

    # n == 0 bins (cohort 1, ages 2..4) are NaN across all four helpers
    assert np.all(np.isnan(disp["mean_dx"].values[1:, 1, :]))
    assert np.all(np.isnan(disp["var_cc"].values[1:, 1, :]))
    assert np.all(np.isnan(diff_x["K"].values[1:, 1, :]))
    assert np.all(np.isnan(dav["K_end_xx"].values[1:, 1, :]))
    assert np.all(np.isnan(acv["R_uu"].values[1:, 1, :]))
    assert np.all(np.isnan(acv["rho_uu"].values[1:, 1, :]))
    assert np.all(np.isnan(acv["integral_time_uu_days"].values[1, :]))
    assert np.all(~acv["reached_zero_uu"].values[1, :])

    # Single-particle bin (cohort 0, group 1): exact 0.0 variance and NaN correlation
    assert np.all(disp["var_xx"].values[:, 0, 1] == 0.0)
    assert np.all(dav["K_end_xx"].values[:, 0, 1] == 0.0)
    assert np.all(acv["R_uu"].values[:, 0, 1] == 0.0)
    assert np.all(np.isnan(acv["rho_uu"].values[:, 0, 1]))
    assert np.isnan(float(acv["integral_time_uu_days"].values[0, 1]))


def test_backward_run_diffusivity_and_davis_diffusivity(tmp_path):
    case = synth.case_2d(n_time=8, u=0.0, v=0.0)
    lat_n = np.asarray(case.mesh.nodes_lat)
    u_nod = np.broadcast_to(0.2 + 0.3 * (lat_n - 4.0), (8, lat_n.size)).copy()
    v_nod = np.zeros((8, lat_n.size), dtype=np.float64)
    case.ds["unod"] = (("time", "nod2"), u_nod)
    case.ds["vnod"] = (("time", "nod2"), v_nod)
    case.mode = case.mode.__class__(Fdrift2D=True, Fdrift3D=False, var_u="unod", var_v="vnod", time_dir=-1)

    dt = 3600.0
    st_path = tmp_path / "backward.zarr"
    sec = {
        "output_path": str(st_path),
        "quantities": {"dx": {"quantum": 1.0, "max": 1.0e6}, "dy": {"quantum": 1.0, "max": 1.0e6}},
        "items": [{
            "name": "m",
            "type": "age_moments",
            "ages_days": [1.0 / 24.0, 2.0 / 24.0, 3.0 / 24.0, 4.0 / 24.0],
            "displacement": True,
            "velocity": True,
            "davis": True,
        }],
    }
    num = NumericsConfig(dt=dt, integrator="euler", temporal_interp=True, uv_interp="barycentric")
    lats = np.array([4.0, 4.5, 5.0, 5.5, 6.0], dtype=np.float64)
    lons = np.full(lats.size, 5.5, dtype=np.float64)
    state = make_state(lons, lats, np.zeros(lats.size))
    stats = synth.stats_for(sec, case, tmp_path, n_particles=lats.size, planned_steps=4, numerics=num)
    synth.run(case, state, num, n_steps=4, direction=-1, stats=stats)

    res = open_statistics(str(st_path))
    disp = dispersion(res, "m")
    diff = diffusivity(res, "m", "xx")
    dav = davis_diffusivity(res, "m")
    acv = velocity_autocovariance(res, "m")

    # Backward uniform shear: dx = -u * |tau| -> var_xx grows with |tau| (diff > 0), Davis K_end_xx < 0
    assert np.all(disp["mean_dx"].values < 0.0)
    assert np.all(diff["K"].values > 0.0)
    assert np.all(dav["K_end_xx"].values < 0.0)
    std_dx = np.sqrt(disp["var_xx"].values)
    std_u = np.sqrt(acv["R_uu"].values)
    np.testing.assert_allclose(dav["K_end_xx"].values, -std_u * std_dx, rtol=1e-5)
    np.testing.assert_allclose(diff["K"].values[1:-1], -dav["K_end_xx"].values[1:-1], rtol=1e-4)


def test_connectivity_at_age_by_cohort_group_and_multilayer(tmp_path):
    dt = 3600.0
    lpath = _write_two_layer_labels(tmp_path / "two_layers.nc")
    gpath = tmp_path / "groups.nc"
    xr.Dataset(
        {"particle": (("row",), np.arange(4, dtype=np.int64)),
         "group": (("row",), np.array([0, 1, 0, 1], dtype=np.int32))}
    ).to_netcdf(gpath)

    sec = {
        "groups": {"file": str(gpath), "var": "group"},
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}},
        "labels": {"L": {"grid": "g", "file": str(lpath), "var": "lab"}},
        "cohorts": {"by": ["release_label"], "release_label": {"labels": "L", "layer": 0}},
        "items": [{
            "name": "sn",
            "type": "snapshots",
            "labels": "L",
            "by": ["cohort", "group", "label"],
            "ages_days": [1.0 / 24.0, 2.0 / 24.0],
        }],
    }
    # 4 particles:
    # p0 (cohort A0, group 0): g=0 -> 4.25 (A0, A1), g=1 -> 5.25 (B0, A1)
    # p1 (cohort A0, group 1): g=0 -> 5.75 (B0, B1), g=1 -> 3.25 (outside both layers)
    # p2 (cohort B0, group 0): g=0 -> 5.25 (B0, A1), g=1 -> 5.25 BEACHED
    # p3 (cohort B0, group 1): released at step 1 -> reaches age 1 at g=1 (5.75: B0, B1), never reaches age 2!
    lon0 = [4.25, 4.25, 5.25, 5.25]
    lat0 = [5.25] * 4
    track = [
        ([4.25, 5.75, 5.25, 5.25], lat0, [_ALIVE, _ALIVE, _ALIVE, _NOT_RELEASED]),  # g=0
        ([5.25, 3.25, 5.25, 5.75], lat0, [_ALIVE, _ALIVE, _BEACHED, _ALIVE]),       # g=1
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        st = _drive_hand_store(tmp_path, sec, lon0, lat0, [0, 0, 0, 1], track, dt=dt, store_name="conn_age.zarr")
    res = open_statistics(str(st))
    conn = connectivity(res, "sn", kind="at_age")
    assert set(conn.dims) == {"snapshot_age", "cohort", "group", "layer", "label"}

    sn_ds = res.items["sn"]
    rl = sn_ds.coords["release_label"].values.tolist()
    c_a, c_b = rl.index(0), rl.index(1)

    # Per-group denominators (1 particle per (cohort, group)):
    # Age 1 (index 0):
    #   (c_a, g=0) -> p0 at 4.25: layer 0 label 0 = 1.0, layer 1 label 0 = 1.0
    assert float(conn.isel(snapshot_age=0, cohort=c_a).sel(group=0, layer=0, label=0)) == pytest.approx(1.0)
    assert float(conn.isel(snapshot_age=0, cohort=c_a).sel(group=0, layer=1, label=0)) == pytest.approx(1.0)
    #   (c_a, g=1) -> p1 at 5.75: layer 0 label 1 = 1.0, layer 1 label 1 = 1.0
    assert float(conn.isel(snapshot_age=0, cohort=c_a).sel(group=1, layer=0, label=1)) == pytest.approx(1.0)
    assert float(conn.isel(snapshot_age=0, cohort=c_a).sel(group=1, layer=1, label=1)) == pytest.approx(1.0)
    # Age 2 (index 1):
    #   (c_a, g=0) -> p0 at 5.25: layer 0 label 1 = 1.0, layer 1 label 0 = 1.0
    assert float(conn.isel(snapshot_age=1, cohort=c_a).sel(group=0, layer=0, label=1)) == pytest.approx(1.0)
    assert float(conn.isel(snapshot_age=1, cohort=c_a).sel(group=0, layer=1, label=0)) == pytest.approx(1.0)
    #   (c_a, g=1) -> p1 outside: both labels = 0.0 (denom = 1)
    assert float(conn.isel(snapshot_age=1, cohort=c_a).sel(group=1, layer=0, label=0)) == pytest.approx(0.0)
    assert float(conn.isel(snapshot_age=1, cohort=c_a).sel(group=1, layer=1, label=1)) == pytest.approx(0.0)
    #   (c_b, g=1) -> p3 never reached age 2 (censored -> denom = 0 -> NaN)
    assert np.all(np.isnan(conn.isel(snapshot_age=1, cohort=c_b).sel(group=1).values))

    # Row-sum identity == 1 per (snapshot_age, cohort, group, layer) wherever denom > 0
    denom = sn_ds["count"].sum("label") + sn_ds["outside"] + sn_ds["ended"].sum("end_state")
    frac_sum = conn.sum("label") + (sn_ds["outside"] + sn_ds["ended"].sum("end_state")) / xr.where(denom > 0, denom, 1.0)
    valid_vals = frac_sum.where(denom > 0).values
    np.testing.assert_allclose(valid_vals[~np.isnan(valid_vals)], 1.0)


# ---------------------------------------------------------------------------
# Positions at ages, FTLE, geometry connectivity, class_spread, bin_table,
# and classes in compare_statistics
# ---------------------------------------------------------------------------

def _strain_lattice(nr: int, nc: int, spacing_deg: float, lat_c: float, lon_c: float,
                    strain: float, tau_s: float):
    """Build a regular lon-lat lattice and its pure-strain image at ``tau_s``."""
    lats_1d = lat_c + (np.arange(nr, dtype=np.float64) - 0.5 * (nr - 1)) * spacing_deg
    lons_1d = lon_c + (np.arange(nc, dtype=np.float64) - 0.5 * (nc - 1)) * spacing_deg
    rlon, rlat = np.meshgrid(lons_1d, lats_1d)
    amp = float(np.exp(strain * tau_s))
    lon = lon_c + amp * (rlon - lon_c)
    lat = lat_c + (rlat - lat_c) / amp
    return rlon, rlat, lon, lat


def _tangent_to_lonlat(lon_c: float, lat_c: float, x_m: np.ndarray, y_m: np.ndarray):
    """Map local tangent-plane metres about ``(lon_c, lat_c)`` to ``(lon, lat)``."""
    lat = lat_c + y_m / METERS_PER_DEG_LAT
    lon = lon_c + x_m / (np.cos(np.radians(lat_c)) * METERS_PER_DEG_LAT)
    return lon, lat


def _sphere_rotate_about_centre(rlon: np.ndarray, rlat: np.ndarray,
                                lon_c: float, lat_c: float, angle_deg: float):
    """Exact spherical rigid rotation by ``angle_deg`` around the radial axis
    through ``(lon_c, lat_c)`` (an exact isometry on the sphere)."""
    # Unit vectors of the points
    lo = np.radians(rlon)
    la = np.radians(rlat)
    vx = np.cos(la) * np.cos(lo)
    vy = np.cos(la) * np.sin(lo)
    vz = np.sin(la)
    # Rotation axis k through (lon_c, lat_c)
    loc = np.radians(lon_c)
    lac = np.radians(lat_c)
    kx = np.cos(lac) * np.cos(loc)
    ky = np.cos(lac) * np.sin(loc)
    kz = np.sin(lac)
    # Rodrigues' formula: v' = v cos(a) + (k x v) sin(a) + k (k . v) (1 - cos(a))
    a = np.radians(angle_deg)
    ca, sa = float(np.cos(a)), float(np.sin(a))
    kdotv = kx * vx + ky * vy + kz * vz
    cx = ky * vz - kz * vy
    cy = kz * vx - kx * vz
    cz = kx * vy - ky * vx
    rx = vx * ca + cx * sa + kx * kdotv * (1.0 - ca)
    ry = vy * ca + cy * sa + ky * kdotv * (1.0 - ca)
    rz = np.clip(vz * ca + cz * sa + kz * kdotv * (1.0 - ca), -1.0, 1.0)
    return np.degrees(np.arctan2(ry, rx)), np.degrees(np.arcsin(rz))


def _strain_case_2d(n_time: int, strain: float, lon_c: float = 5.0, lat_c: float = 5.0):
    """2-D node-velocity case with linear strain u = s * dx, v = -s * dy about (lon_c, lat_c)."""
    case = synth.case_2d(n_time=n_time, u=0.0, v=0.0)
    lon_n = np.asarray(case.mesh.nodes_lon, dtype=np.float64)
    lat_n = np.asarray(case.mesh.nodes_lat, dtype=np.float64)
    c_ref = float(np.cos(np.radians(lat_c)))
    u_nod = np.broadcast_to(strain * (lon_n - lon_c) * c_ref * METERS_PER_DEG_LAT,
                            (n_time, lon_n.size)).copy()
    v_nod = np.broadcast_to(-strain * (lat_n - lat_c) * METERS_PER_DEG_LAT,
                            (n_time, lat_n.size)).copy()
    case.ds["unod"] = (("time", "nod2"), u_nod)
    case.ds["vnod"] = (("time", "nod2"), v_nod)
    case.mode = case.mode.__class__(Fdrift2D=True, Fdrift3D=False, var_u="unod", var_v="vnod")
    return case


def _write_geojson_boxes(path: Path, boxes: Dict[str, Sequence[float]]) -> Path:
    features = []
    for name, (x0, x1, y0, y1) in boxes.items():
        features.append({
            "type": "Feature",
            "properties": {"name": name},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]],
            },
        })
    path.write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    return path


def test_linear_strain_gives_its_strain_rate():
    s = 2.0e-6
    tau = 5.0 * 86400.0
    rl, rp, lon, lat = _strain_lattice(9, 11, 0.01, 60.0, 10.0, s, tau)
    f = ftle_from_positions(rl, rp, lon, lat, np.ones((9, 11), dtype=bool), tau)
    assert f.shape == (9, 11)
    assert np.all(np.isfinite(f))
    assert np.nanmax(np.abs(f / s - 1.0)) < 2e-3


def test_finer_lattice_is_closer():
    s = 2.0e-6
    tau = 5.0 * 86400.0
    errs = []
    for spacing in (0.02, 0.01, 0.005):
        rl, rp, lon, lat = _strain_lattice(9, 11, spacing, 60.0, 10.0, s, tau)
        f = ftle_from_positions(rl, rp, lon, lat, np.ones((9, 11), dtype=bool), tau)
        errs.append(float(np.nanmax(np.abs(f / s - 1.0))))
    assert errs[2] < errs[1] < errs[0]
    assert errs[0] < 3e-3 and errs[1] < 2e-3 and errs[2] < 1e-3


def test_rigid_rotation_at_60n_has_no_stretching():
    tau = 5.0 * 86400.0
    for spacing in (0.01, 0.2):
        lats_1d = 60.0 + (np.arange(9, dtype=np.float64) - 4.0) * spacing
        lons_1d = 10.0 + (np.arange(11, dtype=np.float64) - 5.0) * spacing
        rl, rp = np.meshgrid(lons_1d, lats_1d)
        lon, lat = _sphere_rotate_about_centre(rl, rp, 10.0, 60.0, 35.0)
        f = ftle_from_positions(rl, rp, lon, lat, np.ones((9, 11), dtype=bool), tau)
        assert np.all(np.isfinite(f))
        assert float(np.nanmax(np.abs(f))) * tau < 2e-3


def test_lattice_turned_against_the_parallels():
    s = 2.0e-6
    tau = 5.0 * 86400.0
    amp = float(np.exp(s * tau))
    lat_c, lon_c = 60.0, 10.0
    # Build a lattice rotated 30 degrees in the local tangent plane
    du = 1000.0
    dv = 1500.0
    u_ax = (np.arange(9, dtype=np.float64) - 4.0) * du
    v_ax = (np.arange(11, dtype=np.float64) - 5.0) * dv
    vv, uu = np.meshgrid(v_ax, u_ax)
    theta = np.radians(30.0)
    x0 = uu * np.cos(theta) - vv * np.sin(theta)
    y0 = uu * np.sin(theta) + vv * np.cos(theta)
    rl, rp = _tangent_to_lonlat(lon_c, lat_c, x0, y0)
    # Apply pure strain along geographic axes in the tangent plane
    lon, lat = _tangent_to_lonlat(lon_c, lat_c, amp * x0, y0 / amp)
    f = ftle_from_positions(rl, rp, lon, lat, np.ones((9, 11), dtype=bool), tau)
    assert np.all(np.isfinite(f))
    assert float(np.nanmax(np.abs(f / s - 1.0))) < 3e-3


def test_missing_neighbour_is_one_sided_and_missing_node_is_nan():
    s = 2.0e-6
    tau = 5.0 * 86400.0
    spacing = 0.01
    rl, rp, lon, lat = _strain_lattice(9, 11, spacing, 60.0, 10.0, s, tau)
    valid = np.ones((9, 11), dtype=bool)
    valid[4, 5] = False
    # Shift retained position of the invalid node by 0.3 spacings
    lon = lon.copy()
    lat = lat.copy()
    lon[4, 5] += 0.3 * spacing
    lat[4, 5] -= 0.3 * spacing

    f = ftle_from_positions(rl, rp, lon, lat, valid, tau)
    assert np.isnan(f[4, 5])
    assert int(np.count_nonzero(np.isnan(f))) == 1
    for r, c in ((3, 5), (5, 5), (4, 4), (4, 6)):
        assert abs(float(f[r, c]) / s - 1.0) < 2e-3


def test_direction_without_a_valid_pair_is_nan():
    s = 2.0e-6
    tau = 5.0 * 86400.0
    rl, rp, lon, lat = _strain_lattice(5, 6, 0.01, 60.0, 10.0, s, tau)
    valid = np.ones((5, 6), dtype=bool)
    valid[0, 1] = False
    f = ftle_from_positions(rl, rp, lon, lat, valid, tau)
    assert np.isnan(f[0, 0])
    assert np.isnan(f[0, 1])
    assert np.isfinite(f[1, 0])
    assert np.isfinite(f[0, 2])


def test_ftle_from_a_store(tmp_path):
    from kelp.core.config import AppConfig, MeshConfig, TimeConfig
    from kelp.statistics.collection import build_statistics_set
    from kelp.statistics.config import parse_statistics

    s = 5.0e-6
    dt = 3600.0
    age_days = 0.25  # 6 steps
    n_steps = 10
    case = _strain_case_2d(n_time=n_steps + 2, strain=s, lon_c=5.0, lat_c=5.0)
    num = NumericsConfig(dt=dt, integrator="rk4", temporal_interp=True, uv_interp="barycentric")

    nr, nc = 5, 6
    # Rectangular lattice with distinct row/col spacings to break row/col symmetry
    lats_1d = 5.0 + (np.arange(nr, dtype=np.float64) - 2.0) * 0.05
    lons_1d = 5.0 + (np.arange(nc, dtype=np.float64) - 2.5) * 0.02
    lon_g, lat_g = np.meshgrid(lons_1d, lats_1d)
    lon_p = np.concatenate([lon_g.ravel(), lon_g.ravel()])
    lat_p = np.concatenate([lat_g.ravel(), lat_g.ravel()])
    rs = np.concatenate([np.zeros(nr * nc, dtype=np.int32),
                         np.full(nr * nc, 2, dtype=np.int32)])
    state = make_state(lon_p, lat_p, np.zeros_like(lon_p)).replace(
        release_step=rs,
        status=np.where(rs > 0, _NOT_RELEASED, _ALIVE).astype(np.int32),
    )

    store = tmp_path / "strain_ftle.zarr"
    sec = {
        "output_path": str(store),
        "seed_grid": {"shape": [nr, nc]},
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}},
        "items": [{
            "name": "ages",
            "type": "snapshots",
            "grid": "g",
            "by": ["cell"],
            "ages_days": [age_days],
            "per_particle": True,
        }],
    }
    parsed = parse_statistics(sec, tmp_path)
    cfg = AppConfig(mode=case.mode, numerics=num, mesh=MeshConfig(type="fesom2"),
                    time=TimeConfig(n_steps=n_steps, n_pulses=2, pulse_interval=2),
                    statistics=parsed)
    stats = build_statistics_set(cfg, case.mesh, case.ds, n_particles=2 * nr * nc,
                                 particle_offset=0, planned_steps=n_steps,
                                 output_path=str(store))
    synth.run(case, state, num, n_steps=n_steps, stats=stats)

    res = open_statistics(str(store))
    da = ftle(res, "ages", age_days)
    assert da.dims == ("pulse", "row", "column")
    assert da.shape == (2, nr, nc)
    assert da.attrs["units"] == "s-1"

    # Matches direct call on table arrays
    t_ages = res.table("ages")
    t_set = res.table("_set")
    want = ftle_from_positions(
        t_set["release_lon"].values.reshape(2, nr, nc),
        t_set["release_lat"].values.reshape(2, nr, nc),
        t_ages["lon"].isel(snapshot_age=0).values.reshape(2, nr, nc),
        t_ages["lat"].isel(snapshot_age=0).values.reshape(2, nr, nc),
        (t_ages["state"].isel(snapshot_age=0).values == 1).reshape(2, nr, nc),
        age_days * 86400.0,
    )
    np.testing.assert_array_equal(da.values, want)
    # Also recovers the flow's strain rate tightly (sensitive to tau, reshape, release positions)
    assert float(np.nanmax(np.abs(da.values / s - 1.0))) < 5e-3


def test_degenerate_nodes_are_nan_not_an_error():
    tau = 5.0 * 86400.0
    rl, rp, lon, lat = _strain_lattice(5, 6, 0.01, 60.0, 10.0, 2.0e-6, tau)
    valid = np.ones((5, 6), dtype=bool)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # Every particle collapsed to one point at the age (lambda_max == 0)
        f_col = ftle_from_positions(rl, rp, np.full_like(lon, 10.0),
                                    np.full_like(lat, 60.0), valid, tau)
        assert f_col.shape == (5, 6)
        assert np.all(np.isnan(f_col))

        # Every row released at one latitude (det == 0)
        f_det = ftle_from_positions(rl, np.full_like(rp, 60.0), lon, lat, valid, tau)
        assert f_det.shape == (5, 6)
        assert np.all(np.isnan(f_det))


def test_leading_axes_and_three_integer_lattices(tmp_path):
    from kelp.core.config import AppConfig, MeshConfig, TimeConfig
    from kelp.statistics.collection import build_statistics_set
    from kelp.statistics.config import parse_statistics

    tau = 5.0 * 86400.0
    rng = np.random.default_rng(12345)
    rl_list, rp_list, lo_list, la_list, va_list = [], [], [], [], []
    for p in range(2):
        rl_l, rp_l, lo_l, la_l, va_l = [], [], [], [], []
        for lv in range(3):
            s = (1.5 + 0.3 * p + 0.2 * lv) * 1e-6
            rl, rp, lo, la = _strain_lattice(9, 11, 0.01, 55.0 + lv, 10.0 + p, s, tau)
            v = rng.random((9, 11)) > 0.1
            rl_l.append(rl); rp_l.append(rp); lo_l.append(lo); la_l.append(la); va_l.append(v)
        rl_list.append(rl_l); rp_list.append(rp_l); lo_list.append(lo_l); la_list.append(la_l); va_list.append(va_l)

    rl4 = np.asarray(rl_list)
    rp4 = np.asarray(rp_list)
    lo4 = np.asarray(lo_list)
    la4 = np.asarray(la_list)
    va4 = np.asarray(va_list)
    got4 = ftle_from_positions(rl4, rp4, lo4, la4, va4, tau)
    assert got4.shape == (2, 3, 9, 11)
    for p in range(2):
        for lv in range(3):
            want2 = ftle_from_positions(rl4[p, lv], rp4[p, lv], lo4[p, lv], la4[p, lv], va4[p, lv], tau)
            np.testing.assert_array_equal(got4[p, lv], want2)

    # Configured 3-D run with seed_grid [2, 5, 6] and 2 pulses
    n_lev, nr, nc = 2, 5, 6
    n_pulse = n_lev * nr * nc
    dt = 3600.0
    age_days = 2.0 / 24.0
    n_steps = 5
    case = synth.case_3d(n_time=n_steps + 2)
    num = NumericsConfig(dt=dt, integrator="rk2", temporal_interp=True, uv_interp="barycentric")

    lats_1d = 4.6 + np.arange(nr, dtype=np.float64) * 0.05
    lons_1d = 4.6 + np.arange(nc, dtype=np.float64) * 0.05
    lon_g, lat_g = np.meshgrid(lons_1d, lats_1d)
    levs = np.array([10.0, 30.0])
    lon_3d = np.broadcast_to(lon_g[None, :, :], (n_lev, nr, nc)).ravel()
    lat_3d = np.broadcast_to(lat_g[None, :, :], (n_lev, nr, nc)).ravel()
    z_3d = np.broadcast_to(levs[:, None, None], (n_lev, nr, nc)).ravel()

    lon_all = np.concatenate([lon_3d, lon_3d])
    lat_all = np.concatenate([lat_3d, lat_3d])
    z_all = np.concatenate([z_3d, z_3d])
    rs = np.concatenate([np.zeros(n_pulse, dtype=np.int32),
                         np.full(n_pulse, 1, dtype=np.int32)])
    state = make_state(lon_all, lat_all, z_all).replace(
        release_step=rs,
        status=np.where(rs > 0, _NOT_RELEASED, _ALIVE).astype(np.int32),
    )

    store = tmp_path / "ftle3d.zarr"
    sec = {
        "output_path": str(store),
        "seed_grid": {"shape": [n_lev, nr, nc]},
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}},
        "items": [{
            "name": "ages",
            "type": "snapshots",
            "grid": "g",
            "by": ["cell"],
            "ages_days": [age_days],
            "per_particle": True,
        }],
    }
    parsed = parse_statistics(sec, tmp_path)
    cfg = AppConfig(mode=case.mode, numerics=num, mesh=MeshConfig(type="fesom2"),
                    time=TimeConfig(n_steps=n_steps, n_pulses=2, pulse_interval=1),
                    statistics=parsed)
    stats = build_statistics_set(cfg, case.mesh, case.ds, n_particles=2 * n_pulse,
                                 particle_offset=0, planned_steps=n_steps,
                                 output_path=str(store))
    synth.run(case, state, num, n_steps=n_steps, stats=stats)

    res = open_statistics(str(store))
    da = ftle(res, "ages", age_days)
    assert da.dims == ("pulse", "level", "row", "column")
    assert da.shape == (2, n_lev, nr, nc)
    assert da.attrs["units"] == "s-1"
    assert np.all(np.isfinite(da.values))


def test_ftle_refuses_an_incomplete_lattice(tmp_path):
    from kelp.core.config import AppConfig, MeshConfig, TimeConfig
    from kelp.statistics.collection import build_statistics_set
    from kelp.statistics.config import parse_statistics

    dt = 3600.0
    age_days = 1.0 / 24.0
    n_steps = 4
    nr, nc = 5, 6
    n_lat = nr * nc  # 30
    case = _strain_case_2d(n_time=n_steps + 6, strain=5.0e-6)
    num = NumericsConfig(dt=dt, integrator="euler", temporal_interp=True, uv_interp="barycentric")

    lats_1d = 4.6 + np.arange(nr, dtype=np.float64) * 0.05
    lons_1d = 4.6 + np.arange(nc, dtype=np.float64) * 0.05
    lon_g, lat_g = np.meshgrid(lons_1d, lats_1d)
    lon2 = np.concatenate([lon_g.ravel(), lon_g.ravel()])
    lat2 = np.concatenate([lat_g.ravel(), lat_g.ravel()])
    rs2 = np.concatenate([np.zeros(n_lat, dtype=np.int32), np.full(n_lat, 1, dtype=np.int32)])
    state2 = make_state(lon2, lat2, np.zeros(2 * n_lat)).replace(
        release_step=rs2,
        status=np.where(rs2 > 0, _NOT_RELEASED, _ALIVE).astype(np.int32),
    )

    # 1. Shard whose row count (30) happens to equal 1 * prod(shape) of a 2-pulse (60) run
    # Write a shard seed file + shards_meta.npz so seed_grid is accepted at start
    s0_seeds = tmp_path / "shard_0.txt"
    s0_seeds.write_text("# kelp particle_offset 0\n" + "".join(
        f"{lo:.6f} {la:.6f}\n" for lo, la in zip(lon2[:n_lat], lat2[:n_lat])
    ))
    np.savez(tmp_path / "shards_meta.npz",
             first_offset=np.int64(0),
             offsets=np.array([0, n_lat], dtype=np.int64),
             counts=np.array([n_lat, n_lat], dtype=np.int64),
             n_total=np.int64(2 * n_lat))
    shard0 = tmp_path / "shard0.zarr"
    sec_grid = {
        "output_path": str(shard0),
        "seed_grid": {"shape": [nr, nc]},
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}},
        "items": [{
            "name": "ages",
            "type": "snapshots",
            "grid": "g",
            "by": ["cell"],
            "ages_days": [age_days],
            "per_particle": True,
        }],
    }
    cfg_s0 = AppConfig(
        mode=case.mode, numerics=num, mesh=MeshConfig(type="fesom2"),
        data=DataConfig(inicloud=str(s0_seeds), particle_offset=0),
        time=TimeConfig(n_steps=n_steps, n_pulses=2, pulse_interval=1),
        statistics=parse_statistics(sec_grid, tmp_path),
    )
    st_s0 = build_statistics_set(cfg_s0, case.mesh, case.ds, n_particles=n_lat,
                                 particle_offset=0, planned_steps=n_steps,
                                 output_path=str(shard0))
    synth.run(case, state2.subset(slice(0, n_lat)), num, n_steps=n_steps,
              stats=st_s0, particle_offset=0)
    res_s0 = open_statistics(str(shard0))
    assert res_s0.attrs["particle_range"] == [0, n_lat]
    assert res_s0.attrs["expected_particles"] == [0, 2 * n_lat]
    with pytest.raises(ValueError, match="ftle"):
        ftle(res_s0, "ages", age_days)

    # 2. Store without seed_grid
    no_sg = tmp_path / "no_sg.zarr"
    sec_no_sg = dict(sec_grid, output_path=str(no_sg))
    sec_no_sg.pop("seed_grid")
    st_no_sg = synth.stats_for(sec_no_sg, case, tmp_path, n_particles=n_lat,
                               planned_steps=n_steps, numerics=num)
    synth.run(case, state2.subset(slice(0, n_lat)), num, n_steps=n_steps, stats=st_no_sg)
    with pytest.raises(ValueError, match="seed_grid"):
        ftle(open_statistics(str(no_sg)), "ages", age_days)

    # 3. Store without positions table (per_particle: false)
    no_pp = tmp_path / "no_pp.zarr"
    sec_no_pp = {
        "output_path": str(no_pp),
        "seed_grid": {"shape": [nr, nc]},
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}},
        "items": [{
            "name": "ages",
            "type": "snapshots",
            "grid": "g",
            "by": ["cell"],
            "ages_days": [age_days],
            "per_particle": False,
        }],
    }
    st_no_pp = synth.stats_for(sec_no_pp, case, tmp_path, n_particles=n_lat,
                               planned_steps=n_steps, numerics=num)
    synth.run(case, state2.subset(slice(0, n_lat)), num, n_steps=n_steps, stats=st_no_pp)
    with pytest.raises(ValueError, match="per_particle"):
        ftle(open_statistics(str(no_pp)), "ages", age_days)

    # 4. Jobs-merged store without job= is refused; with job= succeeds; bad job= refused
    case_cal = _strain_case_2d(n_time=n_steps + 6, strain=5.0e-6)
    case_cal.ds = case_cal.ds.assign_coords(
        time=synth._time_coord(n_steps + 6, "proleptic_gregorian", None)
    )
    jstores = []
    for jb, start_idx in ((0, 0), (1, 2)):
        jp = tmp_path / f"ftle_j{jb}.zarr"
        sec_j = dict(sec_grid, output_path=str(jp), job=jb,
                     headroom={"particles": 100, "steps": 20})
        st_j = synth.stats_for(sec_j, case_cal, tmp_path, n_particles=n_lat,
                               planned_steps=n_steps, numerics=num)
        synth.run(case_cal, state2.subset(slice(0, n_lat)), num, n_steps=n_steps,
                  stats=st_j, sim_time_start=float(start_idx) * dt)
        jstores.append(str(jp))
    jmerged = tmp_path / "ftle_jobs.zarr"
    concat_statistics(jstores, str(jmerged), kind="jobs")
    res_jm = open_statistics(str(jmerged))
    with pytest.raises(ValueError, match="job"):
        ftle(res_jm, "ages", age_days)
    with pytest.raises(ValueError, match="job"):
        ftle(res_jm, "ages", age_days, job=99)
    da_j0 = ftle(res_jm, "ages", age_days, job=0)
    da_s0_full = ftle(open_statistics(jstores[0]), "ages", age_days)
    np.testing.assert_array_equal(da_j0.values, da_s0_full.values)


def test_three_shards_give_the_ftle_of_the_single_run(tmp_path):
    from kelp.core.config import AppConfig, MeshConfig, TimeConfig
    from kelp.statistics.collection import build_statistics_set
    from kelp.statistics.config import parse_statistics

    dt = 3600.0
    age_days = 2.0 / 24.0
    n_steps = 4
    nr, nc = 5, 6
    n_total = nr * nc  # 30
    case = _strain_case_2d(n_time=n_steps + 2, strain=5.0e-6)
    num = NumericsConfig(dt=dt, integrator="rk2", temporal_interp=True, uv_interp="barycentric")

    lats_1d = 4.6 + np.arange(nr, dtype=np.float64) * 0.05
    lons_1d = 4.6 + np.arange(nc, dtype=np.float64) * 0.05
    lon_g, lat_g = np.meshgrid(lons_1d, lats_1d)
    init = make_state(lon_g.ravel(), lat_g.ravel(), np.zeros(n_total))

    sec = {
        "seed_grid": {"shape": [nr, nc]},
        "headroom": {"particles": n_total, "steps": n_steps},
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}},
        "items": [{
            "name": "ages",
            "type": "snapshots",
            "grid": "g",
            "by": ["cell"],
            "ages_days": [age_days],
            "per_particle": True,
        }],
    }
    full = tmp_path / "full.zarr"
    st_full = synth.stats_for(dict(sec, output_path=str(full)), case, tmp_path,
                              n_particles=n_total, planned_steps=n_steps, numerics=num)
    synth.run(case, init, num, n_steps=n_steps, stats=st_full)

    cuts = [0, 9, 21, n_total]
    offsets = np.array(cuts[:-1], dtype=np.int64)
    counts = np.diff(cuts).astype(np.int64)
    np.savez(tmp_path / "shards_meta.npz", first_offset=np.int64(0),
             offsets=offsets, counts=counts, n_total=np.int64(n_total))
    shard_stores = []
    for k, (lo, hi) in enumerate(zip(cuts[:-1], cuts[1:])):
        sf = tmp_path / f"shard_{k}.txt"
        sf.write_text(f"# kelp particle_offset {lo}\n" + "".join(
            f"{a:.6f} {b:.6f}\n" for a, b in zip(init.lon[lo:hi], init.lat[lo:hi])
        ))
        out = tmp_path / f"shard_{k}.zarr"
        cfg_k = AppConfig(
            mode=case.mode, numerics=num, mesh=MeshConfig(type="fesom2"),
            data=DataConfig(inicloud=str(sf), particle_offset=lo),
            time=TimeConfig(n_steps=n_steps),
            statistics=parse_statistics(dict(sec, output_path=str(out)), tmp_path),
        )
        st_k = build_statistics_set(cfg_k, case.mesh, case.ds, n_particles=hi - lo,
                                    particle_offset=lo, planned_steps=n_steps,
                                    output_path=str(out))
        synth.run(case, init.subset(slice(lo, hi)), num, n_steps=n_steps,
                  stats=st_k, particle_offset=lo)
        shard_stores.append(str(out))

    merged = tmp_path / "shards_merged.zarr"
    concat_statistics(shard_stores, str(merged), kind="shards", expected_particles=n_total)
    da_full = ftle(open_statistics(str(full)), "ages", age_days)
    da_merged = ftle(open_statistics(str(merged)), "ages", age_days)
    np.testing.assert_array_equal(da_merged.values, da_full.values)


def test_positions_at_age(tmp_path):
    dt = 3600.0
    ages = [1.0 / 24.0, 3.0 / 24.0]
    n_steps = 4
    case3 = synth.case_3d(n_time=n_steps + 6, calendar="proleptic_gregorian")
    num3 = NumericsConfig(dt=dt, integrator="rk2", temporal_interp=True, uv_interp="barycentric")
    init3 = make_state(
        np.array([4.6, 4.7, 4.8]),
        np.array([4.6, 4.7, 4.8]),
        z=np.array([10.0, 20.0, 30.0]),
    )
    sec = {
        "headroom": {"particles": 20, "steps": 20},
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}},
        "items": [{
            "name": "ages",
            "type": "snapshots",
            "grid": "g",
            "by": ["cell"],
            "ages_days": ages,
            "per_particle": True,
        }],
    }
    j0 = tmp_path / "p3d_j0.zarr"
    j1 = tmp_path / "p3d_j1.zarr"
    st0 = synth.stats_for(dict(sec, output_path=str(j0), job=0), case3, tmp_path,
                          n_particles=3, planned_steps=n_steps, numerics=num3)
    synth.run(case3, init3, num3, n_steps=n_steps, stats=st0, sim_time_start=0.0)
    st1 = synth.stats_for(dict(sec, output_path=str(j1), job=1), case3, tmp_path,
                          n_particles=3, planned_steps=n_steps, numerics=num3)
    synth.run(case3, init3, num3, n_steps=n_steps, stats=st1, sim_time_start=2.0 * dt)

    res0 = open_statistics(str(j0))
    pos0 = positions_at_age(res0, "ages", ages[1])
    assert dict(pos0.sizes) == {"particle": 3}
    for col in ("lon", "lat", "z", "state", "release_lon", "release_lat", "release_z", "release_n"):
        assert col in pos0
    assert "particle" in pos0
    assert "job" not in pos0
    np.testing.assert_array_equal(pos0["particle"].values, np.array([0, 1, 2], dtype=np.int64))
    np.testing.assert_array_equal(pos0["lon"].values, res0.table("ages")["lon"].isel(snapshot_age=1).values)
    np.testing.assert_array_equal(pos0["z"].values, res0.table("ages")["z"].isel(snapshot_age=1).values)
    np.testing.assert_array_equal(pos0["release_lon"].values, res0.table("_set")["release_lon"].values)

    # Wrong age refused listing valid ages
    with pytest.raises(ValueError, match="ages_days"):
        positions_at_age(res0, "ages", 99.0)

    # Jobs-merged store carries job column
    jm = tmp_path / "p3d_jobs.zarr"
    concat_statistics([str(j0), str(j1)], str(jm), kind="jobs")
    res_jm = open_statistics(str(jm))
    pos_jm = positions_at_age(res_jm, "ages", ages[0])
    assert pos_jm.sizes["particle"] == 6
    assert "job" in pos_jm
    np.testing.assert_array_equal(pos_jm["job"].values, np.array([0, 0, 0, 1, 1, 1], dtype=np.int64))
    np.testing.assert_array_equal(pos_jm["particle"].values, np.array([0, 1, 2, 0, 1, 2], dtype=np.int64))

    # 2-D store omits z but keeps release_z
    case2 = synth.case_2d(n_time=n_steps + 2)
    num2 = NumericsConfig(dt=dt, integrator="euler", temporal_interp=True)
    p2 = tmp_path / "p2d.zarr"
    st2 = synth.stats_for(dict(sec, output_path=str(p2)), case2, tmp_path,
                          n_particles=3, planned_steps=n_steps, numerics=num2)
    synth.run(case2, make_state(np.array([4.5, 4.6, 4.7]), np.array([4.5, 4.6, 4.7])),
              num2, n_steps=n_steps, stats=st2)
    pos2 = positions_at_age(open_statistics(str(p2)), "ages", ages[0])
    assert "z" not in pos2
    assert "release_z" in pos2


def test_connectivity_at_age_classifies_every_particle_once(tmp_path):
    dt = 3600.0
    age_days = 2.0 / 24.0
    sec = {
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}},
        "items": [{
            "name": "ages",
            "type": "snapshots",
            "grid": "g",
            "by": ["cell"],
            "ages_days": [age_days],
            "per_particle": True,
        }],
    }
    # 7 particles across 2 source boxes (S0: lon 3.5..4.5, S1: lon 4.5..5.5) and none (lon 6.2):
    # p0: S0 -> D0 (alive at n=2, lon 4.2)
    # p1: S0 -> D1 (alive at n=2, lon 5.2)
    # p2: S0 -> beached at n=2
    # p3: S1 -> outside at n=2
    # p4: S1 -> never released (release_step=5 > 2 steps) -> not_reached
    # p5: S1 -> none dest (alive at n=2, lon 6.3)
    # p6: none source (lon 6.2) -> D1 (alive at n=2, lon 5.3)
    lon0 = [4.0, 4.1, 4.2, 5.0, 5.1, 5.2, 6.2]
    lat0 = [5.0] * 7
    rstep = [0, 0, 0, 0, 5, 0, 0]
    track = [
        ([4.1, 4.8, 4.2, 5.0, 5.1, 5.8, 5.8], lat0,
         [_ALIVE, _ALIVE, _BEACHED, _OUTSIDE, _NOT_RELEASED, _ALIVE, _ALIVE]),
        ([4.2, 5.2, 4.2, 5.0, 5.1, 6.3, 5.3], lat0,
         [_ALIVE, _ALIVE, _BEACHED, _OUTSIDE, _NOT_RELEASED, _ALIVE, _ALIVE]),
    ]
    st = _drive_hand_store(tmp_path, sec, lon0, lat0, rstep, track, dt=dt, store_name="conn_hand.zarr")
    res = open_statistics(str(st))

    sources = {"S0": [3.5, 4.5, 4.0, 6.0], "S1": [4.5, 5.5, 4.0, 6.0]}
    destinations = {"D0": [3.5, 4.5, 4.0, 6.0], "D1": [4.5, 5.5, 4.0, 6.0]}
    out = connectivity(res, "ages", kind="at_age", age_days=age_days,
                       sources=sources, destinations=destinations)

    assert out["count"].dtype == np.int64
    assert out["ended"].dtype == np.int64
    assert out["not_reached"].dtype == np.int64
    assert out.coords["source"].values.tolist() == ["S0", "S1", "none"]
    assert out.coords["destination"].values.tolist() == ["D0", "D1", "none"]
    assert out.coords["end_state"].values.tolist() == ["beached", "outside"]

    assert int(out["count"].sum() + out["ended"].sum() + out["not_reached"].sum()) == 7
    # Exact matrix
    np.testing.assert_array_equal(out["count"].values, [[1, 1, 0], [0, 0, 1], [0, 1, 0]])
    np.testing.assert_array_equal(out["ended"].values, [[1, 0], [0, 1], [0, 0]])
    np.testing.assert_array_equal(out["not_reached"].values, [0, 1, 0])
    # Per-source row sum
    row_sum = out["count"].sum("destination") + out["ended"].sum("end_state") + out["not_reached"]
    np.testing.assert_array_equal(row_sum.values, [3, 3, 1])


def test_connectivity_with_polygons_and_with_label_arrays(tmp_path):
    dt = 3600.0
    age_days = 1.0 / 24.0
    sec = {
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}},
        "items": [{
            "name": "ages",
            "type": "snapshots",
            "grid": "g",
            "by": ["cell"],
            "ages_days": [age_days],
            "per_particle": True,
        }],
    }
    lon0 = [4.0, 5.0, 6.0]
    lat0 = [5.0, 5.0, 5.0]
    track = [([4.0, 5.0, 6.0], [5.0, 5.0, 5.0], [_ALIVE, _ALIVE, _ALIVE])]
    st = _drive_hand_store(tmp_path, sec, lon0, lat0, [0, 0, 0], track, dt=dt, store_name="conn_poly.zarr")
    res = open_statistics(str(st))

    boxes = {"A": [3.5, 4.5, 4.5, 5.5], "B": [4.5, 5.5, 4.5, 5.5]}
    poly_path = _write_geojson_boxes(tmp_path / "polys.geojson", boxes)
    out_poly = connectivity(res, "ages", kind="at_age", age_days=age_days,
                            sources=poly_path, destinations=poly_path)
    out_box = connectivity(res, "ages", kind="at_age", age_days=age_days,
                           sources=boxes, destinations=boxes)
    np.testing.assert_array_equal(out_poly["count"].values, out_box["count"].values)
    assert out_poly.coords["source"].values.tolist() == ["A", "B", "none"]

    # Non-contiguous integer label arrays {-1, 3, 7}
    src_arr = np.array([3, 7, -1], dtype=np.int64)
    dst_arr = np.array([7, 3, 7], dtype=np.int64)
    out_arr = connectivity(res, "ages", kind="at_age", age_days=age_days,
                           sources=src_arr, destinations=dst_arr)
    assert out_arr.coords["source"].values.tolist() == ["3", "7", "none"]
    assert out_arr.coords["destination"].values.tolist() == ["3", "7", "none"]
    np.testing.assert_array_equal(out_arr["count"].values, [[0, 1, 0], [1, 0, 0], [0, 1, 0]])

    # Value < -1 or wrong length -> ValueError
    with pytest.raises(ValueError, match="connectivity"):
        connectivity(res, "ages", kind="at_age", age_days=age_days,
                     sources=np.array([-2, 0, 1]), destinations=dst_arr)
    with pytest.raises(ValueError, match="connectivity"):
        connectivity(res, "ages", kind="at_age", age_days=age_days,
                     sources=np.array([0, 1]), destinations=dst_arr)


def test_connectivity_without_geometry_is_the_dense_form(tmp_path):
    dt = 3600.0
    age_days = 1.0 / 24.0
    sec = {
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}},
        "labels": {"L": {"grid": "g", "boxes": {"A": [3.5, 4.5, 4.0, 6.0], "B": [4.5, 5.5, 4.0, 6.0]}}},
        "cohorts": {"by": ["release_label"], "release_label": {"labels": "L"}},
        "items": [
            {"name": "sn", "type": "snapshots", "labels": "L",
             "by": ["cohort", "label"], "ages_days": [age_days], "per_particle": True},
            {"name": "reg", "type": "regions", "labels": "L", "by": ["cohort"]},
        ],
    }
    track = [([4.0, 5.0], [5.0, 5.0], [_ALIVE, _ALIVE])]
    st = _drive_hand_store(tmp_path, sec, [4.0, 5.0], [5.0, 5.0], [0, 0], track, dt=dt,
                           store_name="conn_dense.zarr")
    res = open_statistics(str(st))

    dense = connectivity(res, "reg", kind="at_age", snapshots_item="sn")
    assert isinstance(dense, xr.DataArray)
    assert dense.attrs["kind"] == "at_age"
    assert dense.attrs["units"] == "1"

    boxes = {"A": [3.5, 4.5, 4.0, 6.0]}
    # Sources alone, destinations alone, age_days alone, missing age_days, wrong kind -> ValueError
    with pytest.raises(ValueError, match="connectivity"):
        connectivity(res, "sn", kind="at_age", age_days=age_days, sources=boxes)
    with pytest.raises(ValueError, match="connectivity"):
        connectivity(res, "sn", kind="at_age", age_days=age_days, destinations=boxes)
    with pytest.raises(ValueError, match="connectivity"):
        connectivity(res, "sn", kind="at_age", age_days=age_days)
    with pytest.raises(ValueError, match="connectivity"):
        connectivity(res, "sn", kind="at_age", sources=boxes, destinations=boxes)
    with pytest.raises(ValueError, match="connectivity"):
        connectivity(res, "reg", kind="first_entry", age_days=age_days,
                     sources=boxes, destinations=boxes)


def test_connectivity_at_age_by_class_uses_per_class_denominator(tmp_path):
    dt = 3600.0
    age_days = 1.0 / 24.0
    n_p = 20
    # Particles in cohort 0, spanning 4 classes:
    # p0..p11 inside boxes A/B (alive), p12..p15 outside boxes (alive),
    # p16..p17 beached, p18..p19 outside domain -> outside > 0 and ended > 0.
    lon0 = np.full(n_p, 4.0, dtype=np.float64)
    lat0 = np.full(n_p, 5.0, dtype=np.float64)
    lon1 = np.array(
        [4.0, 4.2, 4.1, 4.3, 5.0, 5.2, 5.1, 5.3, 4.0, 5.0, 4.2, 5.2,
         6.3, 6.4, 6.5, 6.6,
         4.0, 5.0, 4.0, 5.0],
        dtype=np.float64,
    )
    lat1 = np.full(n_p, 5.0, dtype=np.float64)
    st1 = np.array(
        [_ALIVE] * 16 + [_BEACHED, _BEACHED, _OUTSIDE, _OUTSIDE],
        dtype=np.int8,
    )
    sec = {
        "classes": {"count": 4, "seed": 20261203},
        "cohorts": {"by": ["release_time"]},
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}},
        "labels": {"L": {"grid": "g", "boxes": {"A": [3.5, 4.5, 4.0, 6.0], "B": [4.5, 5.5, 4.0, 6.0]}}},
        "items": [{
            "name": "sn_cls",
            "type": "snapshots",
            "labels": "L",
            "by": ["cohort", "class", "label"],
            "ages_days": [age_days],
        }],
    }
    track = [(lon1.tolist(), lat1.tolist(), st1.tolist())]
    st = _drive_hand_store(tmp_path, sec, lon0.tolist(), lat0.tolist(), [0] * n_p, track,
                           dt=dt, store_name="conn_cls.zarr")
    res = open_statistics(str(st))
    ds = res.items["sn_cls"]
    assert int(ds["outside"].sum()) > 0
    assert int(ds["ended"].sum()) > 0

    conn = connectivity(res, "sn_cls", kind="at_age")
    assert set(conn.dims) == {"snapshot_age", "cohort", "class", "layer", "label"}
    denom = ds["count"].sum("label") + ds["outside"] + ds["ended"].sum("end_state")
    assert "class" in denom.dims
    want = (ds["count"].astype(np.float64) / xr.where(denom > 0, denom, 1.0)).where(denom > 0)
    np.testing.assert_allclose(conn.values, want.values, rtol=1e-12, atol=1e-12)
    # Row-sum identity == 1 per (snapshot_age, cohort, class, layer) wherever denom > 0
    frac_sum = conn.sum("label") + (ds["outside"] + ds["ended"].sum("end_state")) / xr.where(denom > 0, denom, 1.0)
    valid_vals = frac_sum.where(denom > 0).values
    np.testing.assert_allclose(valid_vals[~np.isnan(valid_vals)], 1.0)


def test_bin_table_by_group_reads_the_groups_file(tmp_path):
    dt = 3600.0
    n_steps = 3
    case = synth.case_2d(n_time=n_steps + 6, u=0.3, v=0.0, calendar="proleptic_gregorian")
    num = NumericsConfig(dt=dt, integrator="euler", temporal_interp=True)

    # Groups file covering job 0 (3 particles) and job 1 (3 particles) with values [0, 10, 20]
    gpath = tmp_path / "groups.nc"
    gvals_j0 = np.array([0, 10, 20], dtype=np.int32)
    gvals_j1 = np.array([20, 0, 10], dtype=np.int32)
    xr.Dataset({
        "particle": (("row",), np.array([0, 1, 2, 0, 1, 2], dtype=np.int64)),
        "job": (("row",), np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)),
        "grp": (("row",), np.concatenate([gvals_j0, gvals_j1])),
    }).to_netcdf(gpath)

    sec_base = {
        "groups": {"file": str(gpath), "var": "grp"},
        "headroom": {"particles": 20, "steps": 20},
        "items": [{"name": "ap", "type": "along_path", "path_length": True}],
    }
    state0 = make_state(np.array([4.0, 4.2, 4.4]), np.array([4.0, 5.0, 6.0]))
    state1 = make_state(np.array([4.1, 4.3, 4.5]), np.array([4.5, 5.5, 6.0]))

    s0 = tmp_path / "grp_j0.zarr"
    s1 = tmp_path / "grp_j1.zarr"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        st0 = synth.stats_for(dict(sec_base, output_path=str(s0), job=0), case, tmp_path,
                              n_particles=3, planned_steps=n_steps, numerics=num)
        synth.run(case, state0, num, n_steps=n_steps, stats=st0, sim_time_start=0.0)
        st1 = synth.stats_for(dict(sec_base, output_path=str(s1), job=1), case, tmp_path,
                              n_particles=3, planned_steps=n_steps, numerics=num)
        synth.run(case, state1, num, n_steps=n_steps, stats=st1, sim_time_start=2.0 * dt)

    # 1. Unmerged store (root attrs have job & particle_range, NO jobs attr)
    res0 = open_statistics(str(s0))
    assert "jobs" not in res0.attrs
    bt0 = bin_table(res0, "ap", "path_m", by="group")
    assert bt0.coords["group"].values.tolist() == [0, 10, 20]
    bt0_arr = bin_table(res0, "ap", "path_m", by=gvals_j0)
    assert bt0_arr.coords["bin"].values.tolist() == [0, 10, 20]
    for v in ("n", "sum", "mean", "min", "max"):
        np.testing.assert_array_equal(bt0[v].values, bt0_arr[v].values)

    # 2. Jobs-merged store
    jm = tmp_path / "grp_jobs.zarr"
    concat_statistics([str(s0), str(s1)], str(jm), kind="jobs")
    res_jm = open_statistics(str(jm))
    bt_jm = bin_table(res_jm, "ap", "path_m", by="group")
    assert bt_jm.coords["group"].values.tolist() == [0, 10, 20]
    bt_jm_arr = bin_table(res_jm, "ap", "path_m", by=np.concatenate([gvals_j0, gvals_j1]))
    for v in ("n", "sum", "mean", "min", "max"):
        np.testing.assert_array_equal(bt_jm[v].values, bt_jm_arr[v].values)

    # 3. Tampered groups file is refused by SHA-256
    xr.Dataset({
        "particle": (("row",), np.array([0, 1, 2, 0, 1, 2], dtype=np.int64)),
        "job": (("row",), np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)),
        "grp": (("row",), np.array([10, 0, 20, 20, 0, 10], dtype=np.int32)),
    }).to_netcdf(gpath)
    with pytest.raises(ValueError, match="SHA-256"):
        bin_table(res0, "ap", "path_m", by="group")


def test_bin_table_empty_bins_and_rows_without_a_bin(tmp_path):
    dt = 3600.0
    fpath = _write_lat_field(tmp_path / "lat.nc")
    sec = {
        "classes": {"count": 8, "seed": 7},
        "grids": {"g": {"lonlat": {"lon": [2.875, 7.125, 0.25], "lat": [2.875, 7.125, 0.25]}}},
        "labels": {"L": {"grid": "g", "boxes": {"A": [3.5, 4.5, 4.0, 6.0], "B": [4.5, 5.5, 4.0, 6.0]}}},
        "fields": {"f": {"grid": "g", "file": str(fpath), "var": "f"}},
        "cohorts": {"by": ["release_label"], "release_label": {"labels": "L"}},
        "items": [
            {"name": "ap", "type": "along_path", "path_length": True},
            {"name": "fe", "type": "field_events", "field": "f", "levels": [5.0],
             "holds": [{"offset": 0.25, "days": 1.0}], "by": ["hold"]},
        ],
    }
    # 3 particles: p0 in A, p1 in B, p2 outside both boxes -> cohort == -1
    lon0 = [4.0, 5.0, 6.2]
    lat0 = [5.0, 5.0, 5.0]
    track = [
        ([4.1, 5.2, 6.3], [5.0, 5.0, 5.0], [_ALIVE, _ALIVE, _ALIVE]),
        ([4.2, 5.4, 6.4], [5.0, 5.0, 5.0], [_ALIVE, _ALIVE, _ALIVE]),
    ]
    st = _drive_hand_store(tmp_path, sec, lon0, lat0, [0, 0, 0], track, dt=dt, store_name="bt_empty.zarr")
    res = open_statistics(str(st))

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # K = 8 classes on 3 particles -> at least 5 empty bins
        by_cls = bin_table(res, "ap", "path_m", by="class")
        assert by_cls.coords["class"].values.tolist() == list(range(8))
        empty = by_cls["n"].values == 0
        assert int(np.count_nonzero(empty)) >= 5
        assert np.all(by_cls["sum"].values[empty] == 0.0)
        assert np.all(np.isnan(by_cls["mean"].values[empty]))
        assert np.all(np.isnan(by_cls["min"].values[empty]))
        assert np.all(np.isnan(by_cls["max"].values[empty]))
        assert int(by_cls["n"].sum()) == 3

        # By cohort: p2 has cohort -1 -> left out, counted in n_without_bin
        by_coh = bin_table(res, "ap", "path_m", by="cohort")
        assert by_coh.attrs["n_without_bin"] == 1
        assert int(by_coh["n"].sum()) == 2
        assert by_coh.sizes["cohort"] == int(res.table("_set").sizes["cohort"])

    # Pending table of field_events has row_dim == "pending" -> ValueError
    with pytest.raises(ValueError, match="particle"):
        bin_table(res, "fe", "g", by="class")


def test_class_spread_of_a_fraction_at_an_age(tmp_path):
    dt = 3600.0
    age_days = 1.0 / 24.0
    n_p = 24
    rng = np.random.default_rng(77)
    lon0 = rng.uniform(3.6, 5.4, size=n_p)
    lat0 = np.full(n_p, 5.0)
    lon1 = rng.uniform(3.6, 6.2, size=n_p)
    status1 = np.full(n_p, _ALIVE, dtype=np.int8)
    status1[-3:] = _BEACHED

    sec = {
        "classes": {"count": 4, "seed": 19},
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}},
        "labels": {"L": {"grid": "g", "boxes": {"A": [3.5, 4.5, 4.0, 6.0], "B": [4.5, 5.5, 4.0, 6.0]}}},
        "cohorts": {"by": ["release_label"], "release_label": {"labels": "L"}},
        "items": [
            {"name": "sn_cls", "type": "snapshots", "labels": "L",
             "by": ["cohort", "class", "label"], "ages_days": [age_days]},
            {"name": "sn_plain", "type": "snapshots", "labels": "L",
             "by": ["cohort", "label"], "ages_days": [age_days]},
        ],
    }
    track = [(lon1.tolist(), lat0.tolist(), status1.tolist())]
    st = _drive_hand_store(tmp_path, sec, lon0.tolist(), lat0.tolist(), [0] * n_p, track,
                           dt=dt, store_name="cls_frac.zarr")
    res = open_statistics(str(st))

    ds_cls = res.items["sn_cls"]
    ds_plain = res.items["sn_plain"]
    denom_cls = (
        ds_cls["count"].sum("label")
        + ds_cls["outside"]
        + ds_cls["ended"].sum("end_state")
    )
    sp = class_spread(res, "sn_cls", ds_cls["count"].isel(label=0), ratio_to=denom_cls)
    assert "class" not in sp.dims
    denom_plain = (
        ds_plain["count"].sum("label")
        + ds_plain["outside"]
        + ds_plain["ended"].sum("end_state")
    )
    want_frac = (ds_plain["count"].isel(label=0) / denom_plain).values
    np.testing.assert_allclose(sp["ratio"].values, want_frac, rtol=1e-12)
    assert np.all(np.isfinite(sp["standard_error"].values))


def test_class_spread_inputs_are_checked():
    class _MockResult:
        def __init__(self, items):
            self.path = "<mock>"
            self.items = items

    a = xr.DataArray([10.0, 14.0, 12.0, 8.0], dims=("class",), coords={"class": [0, 1, 2, 3]})
    b = xr.DataArray([20.0, 22.0, 20.0, 18.0], dims=("class",), coords={"class": [0, 1, 2, 3]})
    b_no_cls = xr.DataArray([80.0], dims=("bin",))
    b_diff_coord = xr.DataArray([20.0, 22.0, 20.0, 18.0], dims=("class",), coords={"class": [1, 2, 3, 4]})
    res = _MockResult({
        "it1": xr.Dataset({"num": a}),
        "it2": xr.Dataset({"den": b}),
    })

    # ratio_to as (other_item, array) is accepted
    sp = class_spread(res, "it1", "num", ratio_to=("it2", "den"))
    assert float(sp["ratio"]) == pytest.approx(44.0 / 80.0)
    assert np.isfinite(float(sp["standard_error"]))

    # ratio_to without a class dim -> ValueError
    with pytest.raises(ValueError, match="class"):
        class_spread(res, "it1", "num", ratio_to=b_no_cls)

    # different class coordinates -> ValueError
    with pytest.raises(ValueError, match="class"):
        class_spread(res, "it1", "num", ratio_to=b_diff_coord)

    # One class holds the whole denominator (leave-one-out denominator == 0):
    # ratio finite, standard_error NaN, zero warnings
    a_one = xr.DataArray([5.0, 0.0, 0.0, 0.0], dims=("class",), coords={"class": [0, 1, 2, 3]})
    b_one = xr.DataArray([10.0, 0.0, 0.0, 0.0], dims=("class",), coords={"class": [0, 1, 2, 3]})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sp_one = class_spread(res, "it1", a_one, ratio_to=b_one)
    assert float(sp_one["ratio"]) == pytest.approx(0.5)
    assert np.isnan(float(sp_one["standard_error"]))

    # All-zero denominator: both ratio and standard_error NaN, zero warnings
    b_zero = xr.DataArray([0.0, 0.0, 0.0, 0.0], dims=("class",), coords={"class": [0, 1, 2, 3]})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sp_zero = class_spread(res, "it1", a_one, ratio_to=b_zero)
    assert np.isnan(float(sp_zero["ratio"]))
    assert np.isnan(float(sp_zero["standard_error"]))


def test_compare_statistics_compares_classes(tmp_path):
    dt = 3600.0
    n_steps = 2
    case = synth.case_2d(n_time=n_steps + 2)
    num = NumericsConfig(dt=dt, integrator="euler", temporal_interp=True)
    state = make_state(np.array([4.0, 4.5, 5.0, 5.5]), np.array([5.0, 5.0, 5.0, 5.0]))

    def _run_store(name: str, extra: dict, *, by=("cell",)):
        p = tmp_path / f"{name}.zarr"
        sec = {
            "output_path": str(p),
            "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 1.0], "lat": [3.0, 7.0, 1.0]}}},
            "items": [{"name": "c", "type": "counts", "grid": "g", "by": list(by)}],
        }
        sec.update(extra)
        st = synth.stats_for(sec, case, tmp_path, n_particles=4, planned_steps=n_steps, numerics=num)
        synth.run(case, state, num, n_steps=n_steps, stats=st)
        return str(p)

    s_a = _run_store("a", {"classes": {"count": 4, "seed": 1}}, by=("cell", "class"))
    s_same = _run_store("same", {"classes": {"count": 4, "seed": 1}}, by=("cell", "class"))
    s_cnt = _run_store("cnt", {"classes": {"count": 8, "seed": 1}}, by=("cell", "class"))
    s_seed = _run_store("seed", {"classes": {"count": 4, "seed": 2}}, by=("cell", "class"))
    s_plain_cls = _run_store("pcls", {"classes": {"count": 4, "seed": 1}}, by=("cell",))
    s_nocls = _run_store("nocls", {}, by=("cell",))
    s_opts = _run_store(
        "opts",
        {"classes": {"count": 4, "seed": 1}, "end_record": True,
         "seed_grid": {"shape": [2, 2]}, "trajectories": {"sample": 0.5, "seed": 3}},
        by=("cell", "class"),
    )

    # Equal classes stack
    stacked = compare_statistics([s_a, s_same], names=["r0", "r1"])
    assert stacked["c"].sizes["run"] == 2

    # Differences in classes.count, classes.seed, and missing classes -> refused with 'statistics.classes'
    with pytest.raises(ValueError, match=r"statistics\.classes"):
        compare_statistics([s_a, s_cnt])
    with pytest.raises(ValueError, match=r"statistics\.classes"):
        compare_statistics([s_a, s_seed])
    with pytest.raises(ValueError, match=r"statistics\.classes"):
        compare_statistics([s_plain_cls, s_nocls])

    # Differences only in trajectories, end_record, seed_grid still stack
    stacked_opts = compare_statistics([s_a, s_opts], names=["base", "opts"])
    assert stacked_opts["c"].sizes["run"] == 2


def test_class_spread_of_a_sum_and_of_a_ratio():
    class _MockResult:
        def __init__(self, items):
            self.path = "<mock>"
            self.items = items

    a = np.array([10.0, 14.0, 12.0, 8.0])
    b = np.array([20.0, 22.0, 20.0, 18.0])
    ds = xr.Dataset({
        "a": (("class",), a),
        "b": (("class",), b),
    }, coords={"class": [0, 1, 2, 3]})
    res = _MockResult({"m": ds})

    sp_sum = class_spread(res, "m", "a")
    assert float(sp_sum["total"]) == pytest.approx(44.0)
    want_se_sum = float(np.sqrt(4.0 * np.var(a, ddof=1)))
    assert float(sp_sum["standard_error"]) == pytest.approx(want_se_sum, rel=1e-12)

    sp_rat = class_spread(res, "m", "a", ratio_to="b")
    assert float(sp_rat["ratio"]) == pytest.approx(0.55)
    # Explicit delete-one-class jackknife: R_(k) = (44 - a_k) / (80 - b_k)
    r_jk = np.array([34.0 / 60.0, 30.0 / 58.0, 32.0 / 60.0, 36.0 / 62.0])
    want_se_rat = float(np.sqrt((3.0 / 4.0) * np.sum((r_jk - r_jk.mean()) ** 2)))
    assert float(sp_rat["standard_error"]) == pytest.approx(want_se_rat, rel=1e-12)


def test_class_spread_matches_the_binomial_error_on_average():
    rng = np.random.default_rng(20261204)
    n_bins = 2000
    k = 8
    n_per_class = 50
    p_hit = 0.25
    counts = rng.binomial(n_per_class, p_hit, size=(n_bins, k)).astype(np.float64)
    da = xr.DataArray(counts, dims=("bin", "class"), coords={"class": np.arange(k)})

    sp = class_spread(None, "x", da)
    true_sd = float(np.sqrt(k * n_per_class * p_hit * (1.0 - p_hit)))
    mean_se = float(sp["standard_error"].mean())
    assert abs(mean_se / true_sd - 1.0) < 0.10


def test_class_spread_refuses_an_array_without_class(tmp_path):
    case = synth.case_2d(n_time=4)
    num = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    p = tmp_path / "nocls.zarr"
    sec = {
        "output_path": str(p),
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 1.0], "lat": [3.0, 7.0, 1.0]}}},
        "items": [{"name": "c", "type": "counts", "grid": "g", "by": ["cell"]}],
    }
    st = synth.stats_for(sec, case, tmp_path, n_particles=2, planned_steps=2, numerics=num)
    synth.run(case, make_state(np.array([4.0, 5.0]), np.array([5.0, 5.0])), num, n_steps=2, stats=st)
    res = open_statistics(str(p))
    with pytest.raises(ValueError, match="class_spread") as exc:
        class_spread(res, "c", "count")
    assert str(p) in str(exc.value) and "'c'" in str(exc.value)


def _run_class_sums_store(tmp_path: Path) -> Any:
    """A 3-D weighted run with ``sums`` and ``age_moments`` items with and without ``class``."""
    dt = 3600.0
    n_steps = 4
    case = synth.case_3d(n_time=n_steps + 2, scalars=True)
    num = NumericsConfig(dt=dt, integrator="rk2", temporal_interp=True, uv_interp="barycentric")
    rng = np.random.default_rng(101)
    n_p = 32
    init = make_state(rng.uniform(4.2, 5.5, size=n_p), rng.uniform(4.2, 5.5, size=n_p),
                      rng.uniform(5.0, 25.0, size=n_p))
    w = resolve_weights(WeightsSpec(quantum=0.01, units="kg"), rng.uniform(1.0, 5.0, size=n_p),
                        n_particles=n_p)
    store = tmp_path / "cls_sums.zarr"
    sums_opts = {"labels": "L", "quantities": ["u", "v"], "products": [["u", "v"]], "weighted": True}
    am_opts = {"ages_days": [1.0 / 24.0, 2.0 / 24.0], "displacement": True, "weighted": True}
    sec = {
        "output_path": str(store),
        "classes": {"count": 4, "seed": 99},
        "weights": {"quantum": 0.01, "units": "kg"},
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 2.0], "lat": [3.0, 7.0, 2.0]}}},
        "labels": {"L": {"grid": "g", "boxes": {"A": [3.0, 5.0, 3.0, 7.0], "B": [5.0, 7.0, 3.0, 7.0]}}},
        "items": [
            dict(sums_opts, name="s_cls", type="sums", by=["label", "class"]),
            dict(sums_opts, name="s_all", type="sums", by=["label"]),
            dict(am_opts, name="am_cls", type="age_moments", by=["class"]),
            dict(am_opts, name="am_all", type="age_moments", by=[]),
        ],
    }
    st = synth.stats_for(sec, case, tmp_path, n_particles=n_p, planned_steps=n_steps,
                         numerics=num, particle_weights=w)
    synth.run(case, init, num, n_steps=n_steps, stats=st)
    return open_statistics(str(store))


def test_class_spread_decodes_named_sums_with_their_quanta(tmp_path):
    res = _run_class_sums_store(tmp_path)
    s_all = res.items["s_all"]
    am_all = res.items["am_all"]
    cases = [
        ("s_cls", "sum_u", "n", s_all["mean_u"]),
        ("s_cls", "sum_v", "n", s_all["mean_v"]),
        ("s_cls", "sum_u__v", "n", s_all["moment_u__v"]),
        ("s_cls", "wsum_u", "n_weight", s_all["wmean_u"]),
        ("s_cls", "wsum_u__v", "n_weight", s_all["wmoment_u__v"]),
        ("am_cls", "sum_dx", "n_disp", am_all["mean_dx"]),
        ("am_cls", "sum_dy", "n_disp", am_all["mean_dy"]),
        ("am_cls", "wsum_dx", "n_disp_weight", am_all["wmean_dx"]),
    ]
    for item, arr, den, want in cases:
        sp = class_spread(res, item, arr, ratio_to=den)
        got = sp["ratio"].transpose(*want.dims).values
        assert np.isfinite(want.values).any(), (item, arr)
        np.testing.assert_allclose(got, want.values, rtol=1e-12, atol=1e-15,
                                   equal_nan=True, err_msg=f"{item}:{arr}/{den}")
    # The (item, array) form decodes too
    sp_pair = class_spread(res, "s_cls", ("am_cls", "sum_dx"), ratio_to=("am_cls", "n_disp"))
    np.testing.assert_allclose(sp_pair["ratio"].values, am_all["mean_dx"].values,
                               rtol=1e-12, equal_nan=True)
    # The decoded sum of a class array: total = decoded sum over the classes
    q_u = float(res.items["s_cls"].attrs["quantities"]["u"]["quantum"])
    sp_tot = class_spread(res, "s_cls", "sum_u")
    want_tot = res.items["s_cls"]["sum_u"].sum("class").values.astype(np.float64) * q_u
    np.testing.assert_allclose(sp_tot["total"].values, want_tot, rtol=1e-12)
    # A DataArray is taken as supplied (raw integers stay raw)
    sp_raw = class_spread(res, "s_cls", res.items["s_cls"]["sum_u"], ratio_to="n")
    np.testing.assert_allclose(sp_raw["ratio"].transpose(*s_all["mean_u"].dims).values * q_u,
                               s_all["mean_u"].values, rtol=1e-12, equal_nan=True)


def test_class_spread_refuses_misaligned_other_coordinates():
    class _MockResult:
        def __init__(self, items):
            self.path = "<mock>"
            self.items = items

    a = xr.DataArray([[1.0, 2.0]], dims=("foo", "class"), coords={"foo": [0], "class": [0, 1]})
    b = xr.DataArray([[1.0, 2.0]], dims=("foo", "class"), coords={"foo": [1], "class": [0, 1]})
    res = _MockResult({"it1": xr.Dataset({"num": a})})
    with pytest.raises(ValueError, match="class_spread") as exc:
        class_spread(res, "it1", a, ratio_to=b)
    msg = str(exc.value)
    assert "<mock>" in msg and "'it1'" in msg and "foo" in msg


def test_class_spread_with_one_empty_class():
    a = xr.DataArray([3.0, 0.0, 5.0, 4.0], dims=("class",), coords={"class": [0, 1, 2, 3]})
    b = xr.DataArray([10.0, 0.0, 12.0, 8.0], dims=("class",), coords={"class": [0, 1, 2, 3]})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sp = class_spread(None, "x", a, ratio_to=b)
        sp_sum = class_spread(None, "x", b)
    assert float(sp["ratio"]) == pytest.approx(12.0 / 30.0)
    r_jk = np.array([9.0 / 20.0, 12.0 / 30.0, 7.0 / 18.0, 8.0 / 22.0])
    want_se = float(np.sqrt((3.0 / 4.0) * np.sum((r_jk - r_jk.mean()) ** 2)))
    assert float(sp["standard_error"]) == pytest.approx(want_se, rel=1e-12)
    assert float(sp_sum["total"]) == pytest.approx(30.0)
    assert float(sp_sum["standard_error"]) == pytest.approx(
        float(np.sqrt(4.0 * np.var(b.values, ddof=1))), rel=1e-12)


def test_connectivity_refuses_boxes_off_the_box_contract(tmp_path):
    age_days = 1.0 / 24.0
    sec = {
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}},
        "items": [{"name": "ages", "type": "snapshots", "grid": "g", "by": ["cell"],
                   "ages_days": [age_days], "per_particle": True}],
    }
    track = [([4.1, 5.1], [5.0, 5.0], [_ALIVE, _ALIVE])]
    st = _drive_hand_store(tmp_path, sec, [4.0, 5.0], [5.0, 5.0], [0, 0], track,
                           store_name="conn_boxes.zarr")
    res = open_statistics(str(st))
    ok = {"A": [3.5, 4.5, 4.0, 6.0]}
    for bad in ([0.0, 400.0, -10.0, 10.0], [3.5, 4.5, -95.0, 6.0], [3.5, 4.5, 4.0, 91.0]):
        for kw in ({"sources": {"X": bad}, "destinations": ok},
                   {"sources": ok, "destinations": {"X": bad}}):
            with pytest.raises(ValueError, match=r"lon0 \+ 360") as exc:
                connectivity(res, "ages", kind="at_age", age_days=age_days, **kw)
            msg = str(exc.value)
            assert "-90 <= lat0 < lat1 <= 90" in msg and repr(bad) in msg
    # A box exactly 360 degrees wide and one touching the poles are accepted
    full = {"G": [-180.0, 180.0, -90.0, 90.0]}
    out = connectivity(res, "ages", kind="at_age", age_days=age_days, sources=full, destinations=full)
    assert int(out["count"].sel(source="G", destination="G")) == 2


def test_ftle_from_positions_across_the_antimeridian():
    s = 2.0e-6
    tau = 5.0 * 86400.0
    rl0, rp, lon0, lat = _strain_lattice(9, 11, 0.01, 60.0, 0.0, s, tau)
    f_ref = ftle_from_positions(rl0, rp, lon0, lat, np.ones((9, 11), dtype=bool), tau)

    def wrap(x):
        return ((x + 180.0) % 360.0) - 180.0

    # Same lattice moved to 180 E: the columns straddle +-180 in both release and final positions
    rl = wrap(rl0 + 180.0)
    lon = wrap(lon0 + 180.0)
    assert (rl < 0.0).any() and (rl > 0.0).any() and (lon < 0.0).any() and (lon > 0.0).any()
    f = ftle_from_positions(rl, rp, lon, lat, np.ones((9, 11), dtype=bool), tau)
    assert np.all(np.isfinite(f))
    np.testing.assert_allclose(f, f_ref, rtol=1e-9)
    assert float(np.nanmax(np.abs(f / s - 1.0))) < 2e-3


def test_ftle_on_a_backward_run(tmp_path):
    s = 5.0e-6
    dt = 3600.0
    age_days = 0.25
    n_steps = 6
    case = _strain_case_2d(n_time=n_steps + 2, strain=s, lon_c=5.0, lat_c=5.0)
    num = NumericsConfig(dt=dt, integrator="rk4", temporal_interp=True, uv_interp="barycentric")
    nr, nc = 5, 6
    lats_1d = 5.0 + (np.arange(nr, dtype=np.float64) - 2.0) * 0.02
    lons_1d = 5.0 + (np.arange(nc, dtype=np.float64) - 2.5) * 0.05
    lon_g, lat_g = np.meshgrid(lons_1d, lats_1d)
    state = make_state(lon_g.ravel(), lat_g.ravel(), np.zeros(nr * nc))
    store = tmp_path / "ftle_back.zarr"
    sec = {
        "output_path": str(store),
        "seed_grid": {"shape": [nr, nc]},
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}},
        "items": [{"name": "ages", "type": "snapshots", "grid": "g", "by": ["cell"],
                   "ages_days": [age_days], "per_particle": True}],
    }
    stats = synth.stats_for(sec, case, tmp_path, n_particles=nr * nc, planned_steps=n_steps,
                            numerics=num)
    synth.run(case, state, num, n_steps=n_steps, direction=-1, stats=stats)
    res = open_statistics(str(store))
    assert int(res.clock.direction) == -1
    da = ftle(res, "ages", age_days)
    assert da.attrs["direction"] == -1
    t_ages = res.table("ages")
    t_set = res.table("_set")
    want = ftle_from_positions(
        t_set["release_lon"].values.reshape(1, nr, nc),
        t_set["release_lat"].values.reshape(1, nr, nc),
        t_ages["lon"].isel(snapshot_age=0).values.reshape(1, nr, nc),
        t_ages["lat"].isel(snapshot_age=0).values.reshape(1, nr, nc),
        (t_ages["state"].isel(snapshot_age=0).values == 1).reshape(1, nr, nc),
        age_days * 86400.0,
    )
    np.testing.assert_array_equal(da.values, want)
    # Backward in time the strain stretches along y at the same rate: positive FTLE ~ s
    assert np.all(np.isfinite(da.values))
    assert float(np.nanmax(np.abs(da.values / s - 1.0))) < 5e-3
    # The particles moved backward: x contracted and y stretched about the centre
    lat_end = t_ages["lat"].isel(snapshot_age=0).values
    assert np.ptp(lat_end) > np.ptp(lat_g)


def test_bin_table_by_cohort_class_and_another_table(tmp_path):
    from kelp.statistics.hashing import hash_classes

    dt = 3600.0
    n_steps = 4
    n_p = 10
    sec = {
        "classes": {"count": 4, "seed": 17},
        "end_record": True,
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}},
        "labels": {"L": {"grid": "g", "boxes": {"A": [3.5, 4.5, 4.0, 6.0], "B": [4.5, 5.5, 4.0, 6.0]}}},
        "cohorts": {"by": ["release_label"], "release_label": {"labels": "L"}},
        "items": [{
            "name": "ap",
            "type": "along_path",
            "path_length": True,
            "exposure": {"labels": "L", "decay_per_day": [0.0, 0.5]},
        }],
    }
    lon0 = [3.7, 3.8, 3.9, 4.0, 4.1, 4.7, 4.8, 4.9, 5.0, 5.1]
    lat0 = [5.0] * n_p
    # p0..p4 in cohort A, p5..p9 in cohort B; p2 beaches, p7 goes outside
    track = []
    cur_lon = list(lon0)
    cur_st = [_ALIVE] * n_p
    for step in range(n_steps):
        nxt_lon = [x + (0.05 * (i + 1) if cur_st[i] == _ALIVE else 0.0) for i, x in enumerate(cur_lon)]
        nxt_st = list(cur_st)
        if step == 1:
            nxt_st[2] = _BEACHED
            nxt_st[7] = _OUTSIDE
        track.append((nxt_lon, lat0, nxt_st))
        cur_lon, cur_st = nxt_lon, nxt_st

    st = _drive_hand_store(tmp_path, sec, lon0, lat0, [0] * n_p, track, dt=dt, store_name="bt_all.zarr")
    res = open_statistics(str(st))
    path_m = res.table("ap")["path_m"].values

    # By cohort
    bc = bin_table(res, "ap", "path_m", by="cohort")
    coh = res.table("_set")["cohort"].values
    for c in range(bc.sizes["cohort"]):
        vals = path_m[coh == c]
        assert int(bc["n"].values[c]) == vals.size
        assert float(bc["sum"].values[c]) == pytest.approx(float(vals.sum()))
        assert float(bc["mean"].values[c]) == pytest.approx(float(vals.mean()))
        assert float(bc["min"].values[c]) == pytest.approx(float(vals.min()))
        assert float(bc["max"].values[c]) == pytest.approx(float(vals.max()))

    # By class on the full store
    bk = bin_table(res, "ap", "path_m", by="class")
    want_cls = hash_classes(17, 0, np.arange(n_p, dtype=np.int64), 4)
    for k in range(4):
        vals = path_m[want_cls == k]
        assert int(bk["n"].values[k]) == vals.size
        if vals.size:
            assert float(bk["sum"].values[k]) == pytest.approx(float(vals.sum()))

    # By class on an UNMERGED SHARD with particle_offset > 0 (must use global particle, not row index!)
    offset = 100
    case = synth.case_2d(n_time=n_steps + 2, u=0.3, v=0.0)
    num = NumericsConfig(dt=dt, integrator="euler", temporal_interp=True)
    sh_path = tmp_path / "bt_shard.zarr"
    st_sh = synth.stats_for(
        dict(sec, output_path=str(sh_path)), case, tmp_path,
        n_particles=n_p, particle_offset=offset, planned_steps=n_steps,
        numerics=num, data=DataConfig(particle_offset=offset),
    )
    init_sh = make_state(np.array(lon0), np.linspace(4.0, 6.0, n_p))
    synth.run(case, init_sh, num, n_steps=n_steps, stats=st_sh, particle_offset=offset)
    res_sh = open_statistics(str(sh_path))
    bk_sh = bin_table(res_sh, "ap", "path_m", by="class")
    pm_sh = res_sh.table("ap")["path_m"].values
    global_cls = hash_classes(17, 0, np.arange(offset, offset + n_p, dtype=np.int64), 4)
    local_cls = hash_classes(17, 0, np.arange(0, n_p, dtype=np.int64), 4)
    assert not np.array_equal(global_cls, local_cls)
    for k in range(4):
        vals = pm_sh[global_cls == k]
        assert int(bk_sh["n"].values[k]) == vals.size
        if vals.size:
            assert float(bk_sh["sum"].values[k]) == pytest.approx(float(vals.sum()))

    # By another table's column: ("_set", "end_status")
    be = bin_table(res, "ap", "path_m", by=("_set", "end_status"))
    assert be.coords["end_status"].values.tolist() == [0, 1, 2]
    es = res.table("_set")["end_status"].values
    for code_i, code in enumerate((0, 1, 2)):
        vals = path_m[es == code]
        assert int(be["n"].values[code_i]) == vals.size
        assert float(be["sum"].values[code_i]) == pytest.approx(float(vals.sum()))

    # Multi-dim column: exposure_s (particle, region, decay)
    bexp = bin_table(res, "ap", "exposure_s", by="cohort")
    assert bexp["mean"].dims == ("cohort", "region", "decay")
    assert "decay_per_day" in bexp.coords


def test_bin_table_on_a_jobs_merged_store_uses_job_and_particle(tmp_path):
    from kelp.statistics.hashing import hash_classes

    dt = 3600.0
    n_steps = 3
    n_p = 8
    case = synth.case_2d(n_time=n_steps + 6, u=0.3, v=0.0, calendar="proleptic_gregorian")
    num = NumericsConfig(dt=dt, integrator="euler", temporal_interp=True)
    sec = {
        "classes": {"count": 4, "seed": 23},
        "headroom": {"particles": 32, "steps": 20},
        "items": [{"name": "ap", "type": "along_path", "path_length": True}],
    }
    s0 = tmp_path / "bt_j0.zarr"
    s1 = tmp_path / "bt_j1.zarr"
    # Give job 0 and job 1 distinct latitudes so path_m differs across particles
    state0 = make_state(np.full(n_p, 4.0), np.linspace(3.5, 6.0, n_p))
    state1 = make_state(np.full(n_p, 4.5), np.linspace(4.0, 6.5, n_p))
    st0 = synth.stats_for(dict(sec, output_path=str(s0), job=0), case, tmp_path,
                          n_particles=n_p, planned_steps=n_steps, numerics=num)
    synth.run(case, state0, num, n_steps=n_steps, stats=st0, sim_time_start=0.0)
    st1 = synth.stats_for(dict(sec, output_path=str(s1), job=1), case, tmp_path,
                          n_particles=n_p, planned_steps=n_steps, numerics=num)
    synth.run(case, state1, num, n_steps=n_steps, stats=st1, sim_time_start=2.0 * dt)

    jm = tmp_path / "bt_jobs.zarr"
    concat_statistics([str(s0), str(s1)], str(jm), kind="jobs")
    res = open_statistics(str(jm))
    bk = bin_table(res, "ap", "path_m", by="class")

    pm = res.table("ap")["path_m"].values
    cls0 = hash_classes(23, 0, np.arange(n_p, dtype=np.int64), 4)
    cls1 = hash_classes(23, 1, np.arange(n_p, dtype=np.int64), 4)
    assert not np.array_equal(cls0, cls1)
    want_cls = np.concatenate([cls0, cls1])
    for k in range(4):
        vals = pm[want_cls == k]
        assert int(bk["n"].values[k]) == vals.size
        assert float(bk["sum"].values[k]) == pytest.approx(float(vals.sum()))


def test_analysis_is_not_imported_by_a_tables_and_classes_run(tmp_path):
    import os

    repo_root = Path(__file__).resolve().parents[1]
    code = f"""
import sys
from pathlib import Path
import numpy as np
from kelp.core.config import NumericsConfig
from kelp.core.particles import make_state
from tests import _stats_synth as synth

tmp = Path({str(tmp_path)!r})
case = synth.case_2d(n_time=4, u=0.2, v=0.0)
sec = {{
    "output_path": str(tmp / "run.zarr"),
    "classes": {{"count": 4, "seed": 5}},
    "end_record": True,
    "seed_grid": {{"shape": [2, 2]}},
    "grids": {{"g": {{"lonlat": {{"lon": [3.0, 7.0, 2.0], "lat": [3.0, 7.0, 2.0]}}}}}},
    "items": [
        {{"name": "ap", "type": "along_path", "path_length": True}},
        {{"name": "ages", "type": "snapshots", "grid": "g", "by": ["cell", "class"],
          "ages_days": [1.0 / 24.0], "per_particle": True}},
    ],
}}
num = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
state = make_state(np.array([4.0, 4.5, 4.0, 4.5]), np.array([4.0, 4.0, 4.5, 4.5]))
stats = synth.stats_for(sec, case, tmp, n_particles=4, planned_steps=2, numerics=num)
synth.run(case, state, num, n_steps=2, stats=stats)
assert "kelp.statistics.analysis" not in sys.modules, "analysis was imported by a run"
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{repo_root / 'src'}:{repo_root}"
    env["OMP_NUM_THREADS"] = "2"
    env["NUMBA_NUM_THREADS"] = "2"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, check=False, env=env,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
