"""Post-run analysis helpers in :mod:`kelp.statistics.analysis`.

Synthetic grids, fields, references and tracks in ``tmp_path`` only; no
external data.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pytest
import xarray as xr

from kelp.core.config import NumericsConfig
from kelp.core.particles import FailureReason, ParticleStatus, make_state
from kelp.statistics.analysis import (
    compare_statistics,
    dt_crossings,
    eke,
    excursions,
    field_intervals,
    survival,
)
from kelp.statistics.field_events import (
    HOLD_KIND_BEACHED,
    HOLD_KIND_CONFIRMED,
    HOLD_KIND_GAP,
    HOLD_KIND_OUTSIDE,
    UNRESOLVED_CAUSES,
)
from kelp.statistics.merge import concat_statistics
from kelp.statistics.read import open_statistics
from tests import _stats_synth as synth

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
