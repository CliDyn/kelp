"""The three instants of a hold row of ``field_events`` (``log_instants``): the
interval's level crossing, the decision instant and the largest offset reached.

Hand tracks on a field equal to latitude (levels and offsets exact in binary),
properties linear in position and time (:func:`tests._stats_synth.linear_value`
through a sampler stand-in), random walks checked against the every-step
values of the field.  The tests run both code paths of ``field_events``: the
fast path (more than 2048 particles, steps without a release or a sampled
stream) and the general path.  Synthetic data in ``tmp_path`` only.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pytest

from kelp.core.config import AppConfig, MeshConfig, NumericsConfig, TimeConfig
from kelp.core.particles import ParticleStatus, make_state
from kelp.statistics import field_events as fe_mod
from kelp.statistics.collection import build_statistics_set
from kelp.statistics.config import parse_statistics
from kelp.statistics.field_events import HOLD_COLUMNS, HOLD_INSTANT_COLUMNS
from kelp.statistics.read import open_statistics
from tests import _stats_synth as synth
from tests.test_statistics_field_events import _collect_rows, _mk_state, _write_lat_field

_ALIVE = int(ParticleStatus.ALIVE)
_BEACHED = int(ParticleStatus.BEACHED)
_OUTSIDE = int(ParticleStatus.OUTSIDE)
_EXPIRED = int(ParticleStatus.EXPIRED)
_NOT_RELEASED = int(ParticleStatus.NOT_RELEASED)

DT = 3600.0
#: Particles of the fast-path variant (``HAS_NUMBA and P >= 2048``).
N_FAST = 2500
#: Latitude of the resting particles that pad a hand track to the fast path.
PAD_LAT = 3.5

_EDGES = (2.875, 7.125, 0.25)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class _LinearSampler:
    """Stand-in for the set's endpoint sampler: the fields of
    :data:`tests._stats_synth.LINEAR` at the state's positions and the end's
    instant (``g * dt`` at the start, ``(g + 1) * dt`` at the end)."""

    def __init__(self, dt: float) -> None:
        self.dt = float(dt)
        self.g = 0
        self.prev = self.state = None

    def bind(self, g, prev_state, state, fields) -> None:
        del fields
        self.g, self.prev, self.state = int(g), prev_state, state

    def unbind(self) -> None:
        self.prev = self.state = None

    def sample(self, quantity: str, where: str, mask: np.ndarray) -> np.ndarray:
        st = self.prev if where == "start" else self.state
        t = (self.g + (0 if where == "start" else 1)) * self.dt
        x = synth.linear_value(quantity, st.lon, st.lat, st.z, t)
        return np.where(mask, x, np.nan)


def _theta(lat, t, lon=5.0, z=0.0) -> np.ndarray:
    return synth.linear_value("thetao", lon, lat, z, t)


def _section(field_path: Path, holds, *, levels=(5.0,), log_instants=True, props=("thetao",),
             **extra) -> dict:
    item = {"name": "fe", "type": "field_events", "field": "lat", "levels": list(levels),
            "holds": holds, "by": ["hold", "level", "direction"], "log": True}
    if props:
        item["log_properties"] = list(props)
    if log_instants:
        item["log_instants"] = True
    item.update(extra)
    sec = {
        "grids": {"g": {"lonlat": {"lon": [2.875, 7.125, 0.25], "lat": [2.875, 7.125, 0.25]}}},
        "fields": {"lat": {"grid": "g", "file": str(field_path), "var": "f"}},
        "items": [item],
    }
    if props:
        sec["variables"] = ["thetao"]
    return sec


def _drive(tmp_path: Path, section: dict, lats, *, lons=None, zs=None, statuses=None,
           release_step=None, three_d: bool = False, max_age_steps: Optional[int] = None):
    """Drive the set through explicit states; ``lats`` etc. are ``(n_steps + 1, P)``.

    The sampler of the set is replaced by :class:`_LinearSampler`.  Returns
    ``(store_path, stats)``.
    """
    lats = np.asarray(lats, dtype=np.float64)
    n_steps, n_p = lats.shape[0] - 1, lats.shape[1]
    lons = np.full_like(lats, 5.0) if lons is None else np.asarray(lons, dtype=np.float64)
    zs = np.zeros_like(lats) if zs is None else np.asarray(zs, dtype=np.float64)
    statuses = (np.full(lats.shape, _ALIVE, dtype=np.int8) if statuses is None
                else np.asarray(statuses, dtype=np.int8))
    case = synth.case_2d(n_time=max(n_steps + 2, 4), scalars=not three_d)
    if three_d:
        case = dataclasses.replace(case, mode=dataclasses.replace(
            case.mode, Fdrift2D=False, Fdrift3D=True))
    num = NumericsConfig(dt=DT, integrator="euler", temporal_interp=True)
    store_path = tmp_path / "run_stats.zarr"
    kw = {}
    begin_kw = {}
    if max_age_steps is not None:
        kw["time"] = TimeConfig(max_age_days=int(max_age_steps) * DT / 86400.0)
        begin_kw["max_age_steps"] = int(max_age_steps)
    stats = synth.stats_for(dict(section, output_path=str(store_path)), case, tmp_path,
                            n_particles=n_p, planned_steps=n_steps, numerics=num, **kw)
    states = [_mk_state(lons[t], lats[t], zs[t], status=statuses[t], release_step=release_step)
              .replace(failure_reason=None) for t in range(n_steps + 1)]
    stats.begin(mesh=case.mesh, state=states[0], mode=case.mode, numerics=num, t_g0=0.0,
                on_axis=True, epoch=None, dt=DT, direction=1, start_step_i=0,
                n_steps=n_steps, particle_offset=0, realization_id=0, **begin_kw)
    fields = None
    if stats._sampler is not None:
        stats._sampler = _LinearSampler(DT)
        fields = object()
    for g in range(n_steps):
        stats.update(states[g], states[g + 1], g, fields)
    stats.commit(n_steps - 1)
    return store_path, stats


def _pad(lats, path: str, statuses=None):
    """The hand tracks ``lats`` (``(n_steps + 1, n)``), padded with resting
    particles to :data:`N_FAST` on the fast path."""
    lats = np.asarray(lats, dtype=np.float64)
    st = (np.full(lats.shape, _ALIVE, dtype=np.int8) if statuses is None
          else np.asarray(statuses, dtype=np.int8))
    if path == "general":
        return lats, st
    extra = N_FAST - lats.shape[1]
    lats = np.concatenate([lats, np.full((lats.shape[0], extra), PAD_LAT)], axis=1)
    st = np.concatenate([st, np.full((st.shape[0], extra), _ALIVE, dtype=np.int8)], axis=1)
    return lats, st


def _rows(store) -> Dict[str, np.ndarray]:
    return _collect_rows(open_statistics(str(store)), "fe", "holds")


def _row(rows, **sel) -> Dict[str, object]:
    m = np.ones(rows["particle"].size, dtype=bool)
    for k, v in sel.items():
        m &= rows[k] == v
    assert int(m.sum()) == 1, (sel, int(m.sum()))
    i = int(np.flatnonzero(m)[0])
    return {c: a[i] for c, a in rows.items()}


def _count_fast(monkeypatch) -> Dict[str, int]:
    calls = {"fast": 0}
    scan = fe_mod._fe_scan_all_entries_count

    def counting(*args):
        calls["fast"] += 1
        return scan(*args)

    monkeypatch.setattr(fe_mod, "_fe_scan_all_entries_count", counting)
    return calls


@pytest.fixture(params=["fast", "general"])
def both_paths(request):
    """The two code paths of ``field_events``: ``fast`` (2500 particles, steps
    without a release after step 0) and ``general`` (few particles, releases)."""
    if request.param == "fast" and not fe_mod.HAS_NUMBA:
        pytest.skip("the fast path needs Numba")
    return request.param


@pytest.fixture
def lat_field(tmp_path):
    return _write_lat_field(tmp_path / "lat.nc", lon_edges=_EDGES, lat_edges=_EDGES)


#: Holds of the random walks: two side holds, an offset hold under
#: ``candidate: any``, level holds with and without a duration, a pass hold with
#: ``days: 0``.
WALK_HOLDS = [
    {"offset": 0.25, "days": 2.0 / 24.0, "hold": "side", "candidate": "first", "log": True},
    {"offset": 0.25, "days": 3.0 / 24.0, "hold": "offset", "candidate": "any", "log": True},
    {"offset": 0.0, "days": 1.5 / 24.0, "hold": "side", "candidate": "first", "log": True},
    {"offset": 0.0, "days": 0.0, "hold": "side", "candidate": "first", "log": True},
    {"offset": 0.125, "days": 0.0, "hold": "side", "candidate": "first", "log": True},
]
WALK_LEVELS = (4.75, 5.25)


def _walk(path: str, *, n_steps: int = 14, seed: int = 7, three_d: bool = False):
    """Random walks in latitude (and depth in 3-D); ``(lats, lons, zs,
    statuses, release_step)``.  ``general``: 6 particles released at steps 0
    to 3; ``fast``: :data:`N_FAST` particles released at step 0."""
    rng = np.random.default_rng(seed)
    n_p = N_FAST if path == "fast" else 6
    n_steps = n_steps if path == "fast" else 40
    lat0 = rng.uniform(4.3, 5.7, n_p)
    lats = lat0 + np.concatenate([np.zeros((1, n_p)),
                                  np.cumsum(rng.normal(0.0, 0.15, (n_steps, n_p)), axis=0)])
    lats = np.clip(lats, 3.6, 6.4)
    lons = np.broadcast_to(rng.uniform(4.0, 6.0, n_p), lats.shape).copy()
    zs = (np.abs(np.cumsum(rng.normal(0.0, 5.0, (n_steps + 1, n_p)), axis=0)) + 10.0
          if three_d else np.zeros_like(lats))
    st = np.full(lats.shape, _ALIVE, dtype=np.int8)
    release = np.zeros(n_p, dtype=np.int32)
    if path == "general":
        release = np.array([0, 0, 1, 2, 3, 0], dtype=np.int32)
        for i, r in enumerate(release):
            st[:r + 1, i] = np.where(np.arange(r + 1) < r, _NOT_RELEASED, _ALIVE)
            lats[:r + 1, i] = lats[r, i]
            zs[:r + 1, i] = zs[r, i]
    return lats, lons, zs, st, release


def _walk_run(tmp_path, lat_field, path, *, three_d=False, log_instants=True, **extra):
    lats, lons, zs, st, release = _walk(path, three_d=three_d)
    sec = _section(lat_field, WALK_HOLDS, levels=WALK_LEVELS, log_instants=log_instants,
                   props=() if three_d else ("thetao",), pending_capacity=8.0, **extra)
    store, stats = _drive(tmp_path, sec, lats, lons=lons, zs=zs, statuses=st,
                          release_step=release, three_d=three_d)
    return _rows(store), stats, (lats, lons, zs, st)


def _step_end_values(stats, lats, lons) -> np.ndarray:
    """The field at every state ``(n_steps + 1, P)``, as the item evaluates it."""
    field = stats._items["fe"]._field
    return np.stack([field.at(0, lons[t], lats[t]) for t in range(lats.shape[0])])


def _eligible_steps(lats, lons, zs, st) -> np.ndarray:
    """bool ``(n_steps, P)``: pre ALIVE, post ALIVE / BEACHED / EXPIRED, moved."""
    s0, s1 = st[:-1], st[1:]
    moved = (lats[:-1] != lats[1:]) | (lons[:-1] != lons[1:]) | (zs[:-1] != zs[1:])
    return (s0 == _ALIVE) & ((s1 == _ALIVE) | (s1 == _BEACHED) | (s1 == _EXPIRED)) & moved


# ---------------------------------------------------------------------------
# Hand tracks
# ---------------------------------------------------------------------------

#: Two hand tracks after one resting step (so every event falls on a step without
#: a release); level 5.0, a side hold of offset 0.5 and 1.25 steps.
#: A: crossing (1, 0.5), pass (3, 0.5), confirmed at the step-end scan (4, 1.0).
#: B: crossing (1, 0.5), pass (2, 0.875), confirmed at the level crossing of step 4
#: (frac 0.36); that crossing begins the next interval, whose pass (4, 0.68) is
#: confirmed at the scan (5, 1.0) with the largest offset 1.0 at the end of step 4.
HAND_A = [4.75, 4.75, 5.25, 5.375, 5.625, 5.5625, 5.5625]
HAND_B = [4.9375, 4.9375, 5.0625, 5.5625, 5.5625, 4.0, 4.25]
HAND_HOLDS = [{"offset": 0.5, "days": 1.25 / 24.0, "hold": "side", "candidate": "first",
               "log": True}]


def _hand_rows(tmp_path, lat_field, path, tracks, holds, **extra):
    lats, st = _pad(np.array(tracks, dtype=np.float64).T, path)
    store, stats = _drive(tmp_path, _section(lat_field, holds, **extra), lats, statuses=st)
    return _rows(store), stats, lats


def _seg_lat(lat0, lat1, frac):
    return np.float64(lat0) + np.float64(frac) * (np.float64(lat1) - np.float64(lat0))


def test_rows_carry_the_three_instants_on_a_hand_track(tmp_path, lat_field, both_paths,
                                                       monkeypatch):
    calls = _count_fast(monkeypatch)
    rows, stats, _ = _hand_rows(tmp_path, lat_field, both_paths, [HAND_A, HAND_B], HAND_HOLDS)
    if both_paths == "fast":
        assert calls["fast"] > 0
    assert [c for c in rows if c != "time"] == ([c for c, _ in HOLD_COLUMNS] + ["prop_thetao"]
                          + [c for c, _ in HOLD_INSTANT_COLUMNS]
                          + ["x_prop_thetao", "at_prop_thetao"])
    assert rows["particle"].size == 3

    # A: crossing (1, 0.5) at lat 5.0, pass (3, 0.5), scan (4, 1.0)
    a = _row(rows, particle=0)
    assert (a["g"], a["frac"], a["at_g"], a["at_frac"]) == (3, 0.5, 4, 1.0)
    assert (a["x_g"], a["x_frac"]) == (1, 0.5)
    assert (a["x_lon"], a["x_lat"], a["x_z"]) == (5.0, 5.0, 0.0)
    assert (a["at_lon"], a["at_lat"], a["at_z"]) == (5.0, 5.5625, 0.0)
    assert a["max_offset"] == 0.625                 # the end of step 3, largest of the interval
    x0, x1 = _theta(4.75, 1 * DT), _theta(5.25, 2 * DT)
    assert a["x_prop_thetao"] == x0 + 0.5 * (x1 - x0)
    assert a["at_prop_thetao"] == _theta(5.5625, 5 * DT)

    # B, first row: confirmed at the level crossing of step 4
    b1 = _row(rows, particle=1, direction=0)
    fr = (5.0 - 5.5625) / (4.0 - 5.5625)
    assert (b1["g"], b1["frac"], b1["at_g"], b1["at_frac"]) == (2, 0.875, 4, fr)
    assert (b1["x_g"], b1["x_frac"], b1["x_lat"]) == (1, 0.5, 5.0)
    assert b1["max_offset"] == 0.5625               # not the far value at the end of step 4
    assert b1["at_lat"] == _seg_lat(5.5625, 4.0, fr)
    y0, y1 = _theta(5.5625, 4 * DT), _theta(4.0, 5 * DT)
    assert b1["at_prop_thetao"] == y0 + fr * (y1 - y0)
    x0, x1 = _theta(4.9375, 1 * DT), _theta(5.0625, 2 * DT)
    assert b1["x_prop_thetao"] == x0 + 0.5 * (x1 - x0)

    # B, second row: the interval begun at that crossing; its largest offset is the end
    # of the crossing step
    b2 = _row(rows, particle=1, direction=1)
    assert (b2["g"], b2["at_g"], b2["at_frac"]) == (4, 5, 1.0)
    assert b2["frac"] == (4.5 - 5.5625) / (4.0 - 5.5625)
    assert (b2["x_g"], b2["x_frac"]) == (4, fr)
    assert b2["max_offset"] == 1.0
    assert b2["at_lat"] == 4.25
    assert b2["at_prop_thetao"] == _theta(4.25, 6 * DT)


def test_decision_at_a_level_crossing_keeps_the_crossing_of_the_old_interval(
        tmp_path, lat_field, both_paths):
    rows, _, _ = _hand_rows(tmp_path, lat_field, both_paths, [HAND_B], HAND_HOLDS)
    old = _row(rows, particle=0, direction=0)
    new = _row(rows, particle=0, direction=1)
    # the old interval's row: its own crossing, although the kernel overwrote it
    assert (old["x_g"], old["x_frac"]) == (1, 0.5)
    assert (old["x_lon"], old["x_lat"], old["x_z"]) == (5.0, 5.0, 0.0)
    x0, x1 = _theta(4.9375, 1 * DT), _theta(5.0625, 2 * DT)
    assert old["x_prop_thetao"] == x0 + 0.5 * (x1 - x0)
    # the decision at the crossing is the next interval's crossing, bit for bit
    assert (new["x_g"], new["x_frac"]) == (old["at_g"], old["at_frac"])
    for c in ("lon", "lat", "z", "prop_thetao"):
        assert new[f"x_{c}"] == old[f"at_{c}"], c


def test_zero_day_pass_in_the_crossing_step_reports_the_offset_and_this_crossing(
        tmp_path, lat_field, both_paths):
    holds = [{"offset": 0.5, "days": 0.0, "hold": "side", "candidate": "first", "log": True}]
    # 0: crossing (1, 0.25) and pass (1, 0.75) in one step, the step ends 0.75 beyond
    # 1: crossing (1, 0.5), pass (2, 0.5) in the next step
    tracks = [[4.75, 4.75, 5.75, 5.875], [4.75, 4.75, 5.25, 5.75]]
    rows, _, _ = _hand_rows(tmp_path, lat_field, both_paths, tracks, holds)
    r0 = _row(rows, particle=0)
    assert (r0["g"], r0["frac"], r0["at_g"], r0["at_frac"]) == (1, 0.75, 1, 0.75)
    assert r0["max_offset"] == 0.5
    assert (r0["x_g"], r0["x_frac"], r0["x_lat"]) == (1, 0.25, 5.0)
    x0, x1 = _theta(4.75, 1 * DT), _theta(5.75, 2 * DT)
    assert r0["x_prop_thetao"] == x0 + 0.25 * (x1 - x0)
    r1 = _row(rows, particle=1)
    assert (r1["g"], r1["at_g"], r1["x_g"], r1["x_frac"]) == (2, 2, 1, 0.5)
    assert r1["max_offset"] == 0.5


def test_candidate_any_rows_share_the_last_crossing(tmp_path, lat_field, both_paths):
    holds = [{"offset": 0.5, "days": 2.5 / 24.0, "hold": "offset", "candidate": "any",
              "log": True},
             {"offset": 0.5, "days": 1.0 / 24.0, "hold": "side", "candidate": "first",
              "log": True}]
    # crossing (1, 0.5); offset hold: pass (2, 0.5) failed by the return (3, 0.5), the
    # next candidate (4, 0.5) confirmed at (6, 1.0); side hold: pass (2, 0.5) confirmed
    # at the scan (3, 1.0), the return through D ends no side interval.  Every row
    # carries the one crossing of the interval.
    track = [4.75, 4.75, 5.25, 5.75, 5.25, 5.75, 5.75, 5.75, 5.75]
    rows, _, _ = _hand_rows(tmp_path, lat_field, both_paths, [track], holds,
                            pending_capacity=2.0)
    assert rows["particle"].size == 2
    off = _row(rows, hold=0)
    side = _row(rows, hold=1)
    assert (off["g"], off["frac"], off["at_g"], off["at_frac"]) == (4, 0.5, 6, 1.0)
    assert (side["g"], side["frac"], side["at_g"], side["at_frac"]) == (2, 0.5, 3, 1.0)
    for r in (off, side):
        assert (r["x_g"], r["x_frac"], r["x_lat"]) == (1, 0.5, 5.0)
    assert off["max_offset"] == 0.75
    assert side["max_offset"] == 0.75


def test_max_offset_of_unresolved_rows_by_each_cause(tmp_path, both_paths):
    field = _write_lat_field(tmp_path / "lat.nc", lon_edges=_EDGES, lat_edges=_EDGES,
                             lat_mask=lambda x, y: y <= 6.0)
    holds = [{"offset": 0.5, "days": 10.0 / 24.0, "hold": "side", "candidate": "first",
              "log": True}]
    # every track: crossing (1, 0.5), pass (2, 0.5), then
    # 0: step 3 to 5.875, step 4 into the gap (NaN at 6.5), step 5 back (after_gap)
    # 1: step 4 strands at 5.875 (BEACHED); 2: step 4 leaves the domain at 5.95
    tracks = [[4.75, 4.75, 5.25, 5.75, 5.875, 6.5, 5.875],
              [4.75, 4.75, 5.25, 5.75, 5.625, 5.875, 5.875],
              [4.75, 4.75, 5.25, 5.75, 5.625, 5.95, 5.95]]
    statuses = np.full((7, 3), _ALIVE, dtype=np.int8)
    statuses[5:, 1] = _BEACHED
    statuses[5:, 2] = _OUTSIDE
    lats, st = _pad(np.array(tracks).T, both_paths, statuses)
    store, stats = _drive(tmp_path / "a", _section(field, holds), lats, statuses=st)
    rows = _rows(store)
    gap = _row(rows, particle=0)
    assert (gap["kind"], gap["at_g"], gap["at_frac"]) == (fe_mod.HOLD_KIND_GAP, 4, 0.0)
    assert gap["max_offset"] == 0.875               # the value before the step
    assert (gap["x_g"], gap["x_frac"]) == (1, 0.5)
    assert (gap["at_lat"], gap["at_prop_thetao"]) == (5.875, _theta(5.875, 4 * DT))
    bea = _row(rows, particle=1)
    assert (bea["kind"], bea["at_g"], bea["at_frac"]) == (fe_mod.HOLD_KIND_BEACHED, 4, 1.0)
    assert bea["max_offset"] == 0.875               # includes the stranding position
    assert (bea["at_lat"], bea["at_prop_thetao"]) == (5.875, _theta(5.875, 5 * DT))
    out = _row(rows, particle=2)
    assert (out["kind"], out["at_g"], out["at_frac"]) == (fe_mod.HOLD_KIND_OUTSIDE, 4, 1.0)
    assert out["max_offset"] == 0.75                # not the position outside the domain
    # the gap and the end reset the interval state; the after_gap start keeps none
    item = stats._items["fe"]
    assert item._x_g[:3, 0, 0].tolist() == [-1, -1, -1]
    assert np.isnan(item._x_frac[:3, 0, 0]).all() and np.isnan(item._x_lat[:3, 0, 0]).all()
    assert item._x_ext[:3, 0, 0].tolist() == [0.875, 0.0, 0.0]

    # expiry: the expiry step does not move the particle, the value is the one before
    tracks = [[4.75, 4.75, 5.25, 5.75, 5.75]]
    statuses = np.full((5, 1), _ALIVE, dtype=np.int8)
    statuses[4, 0] = _EXPIRED
    lats, st = _pad(np.array(tracks).T, both_paths, statuses)
    if both_paths == "fast":
        st[4, 1:] = _EXPIRED                        # every particle released at 0 expires
    store, _ = _drive(tmp_path / "b", _section(field, holds), lats, statuses=st,
                      max_age_steps=3)
    exp = _row(_rows(store), particle=0)
    assert (exp["kind"], exp["at_g"], exp["at_frac"]) == (fe_mod.HOLD_KIND_EXPIRED, 3, 1.0)
    assert exp["max_offset"] == 0.75


# ---------------------------------------------------------------------------
# Random walks
# ---------------------------------------------------------------------------

def test_offset_zero_rows_equal_their_crossing(tmp_path, lat_field, both_paths):
    rows, _, _ = _walk_run(tmp_path, lat_field, both_paths)
    lvl0 = np.isin(rows["hold"], [2, 3])
    assert lvl0.sum() > (20 if both_paths == "fast" else 2)
    for a, b in (("x_g", "g"), ("x_frac", "frac"), ("x_lon", "lon"), ("x_lat", "lat"),
                 ("x_z", "z"), ("x_prop_thetao", "prop_thetao")):
        assert np.array_equal(rows[a][lvl0], rows[b][lvl0]), a
    # a level hold decided immediately has no offset to reach
    assert (rows["max_offset"][rows["hold"] == 3] == 0.0).all()


def test_days_zero_rows_equal_their_pass(tmp_path, lat_field, both_paths):
    rows, _, _ = _walk_run(tmp_path, lat_field, both_paths)
    d0 = np.isin(rows["hold"], [3, 4])
    assert d0.sum() > (20 if both_paths == "fast" else 2)
    for a, b in (("at_g", "g"), ("at_frac", "frac"), ("at_lon", "lon"), ("at_lat", "lat"),
                 ("at_z", "z"), ("at_prop_thetao", "prop_thetao")):
        assert np.array_equal(rows[a][d0], rows[b][d0]), a


@pytest.mark.parametrize("three_d", [False, True], ids=["2d", "3d"])
def test_max_offset_at_least_the_offset_of_every_confirmed_row(tmp_path, lat_field,
                                                               both_paths, three_d):
    rows, stats, (lats, lons, zs, st) = _walk_run(tmp_path, lat_field, both_paths,
                                                  three_d=three_d)
    offsets = np.array([h["offset"] for h in WALK_HOLDS])
    days = np.array([h["days"] for h in WALK_HOLDS])
    kinds = np.array([h["hold"] for h in WALK_HOLDS])
    conf = rows["kind"] == fe_mod.HOLD_KIND_CONFIRMED
    assert conf.sum() > (50 if both_paths == "fast" else 4)
    assert (rows["max_offset"][conf] >= offsets[rows["hold"][conf]]).all()
    # the crossing comes no later than the pass, the pass no later than the decision
    xg, xf = rows["x_g"], rows["x_frac"]
    assert ((xg < rows["g"]) | ((xg == rows["g"]) & (xf <= rows["frac"]))).all()
    assert (xg >= 0).all()
    # the largest offset from the every-step values of the field
    F = _step_end_values(stats, lats, lons)
    elig = _eligible_steps(lats, lons, zs, st)
    lv = np.array(WALK_LEVELS)
    n_checked = 0
    for r in range(rows["particle"].size):
        i, k, h = int(rows["particle"][r]), int(rows["level"][r]), int(rows["hold"][r])
        x_g, at_g, at_f = int(xg[r]), int(rows["at_g"][r]), float(rows["at_frac"][r])
        last = at_g if at_f == 1.0 else at_g - 1     # the last step end at or before the decision
        ends = [abs(F[g + 1, i] - lv[k]) for g in range(x_g, last + 1)
                if elig[g, i] and np.isfinite(F[g + 1, i])]
        stepmax = max([0.0] + ends)
        got = float(rows["max_offset"][r])
        if at_f == 1.0:                               # a step-end decision
            assert got == stepmax, r
        elif days[h] == 0.0:                          # the pass itself
            assert got == max(stepmax, offsets[h]), r
        elif kinds[h] == "side":                      # at a level crossing
            assert got == stepmax, r
        else:                                         # a level crossing or a return through D
            assert got in (stepmax, max(stepmax, offsets[h])), r
        n_checked += 1
    assert n_checked == rows["particle"].size


def test_both_paths_give_the_same_rows(tmp_path, lat_field, monkeypatch):
    if not fe_mod.HAS_NUMBA:
        pytest.skip("the fast path needs Numba")
    calls = _count_fast(monkeypatch)
    fast, _, _ = _walk_run(tmp_path / "fast", lat_field, "fast")
    n_fast = calls["fast"]
    assert n_fast > 0
    # a stream that samples every particle takes the general path in every step
    general, _, _ = _walk_run(tmp_path / "general", lat_field, "fast", stream=True)
    assert calls["fast"] == n_fast
    assert fast["particle"].size > 100
    assert list(fast) == list(general)
    for c in fast:
        assert np.array_equal(fast[c], general[c], equal_nan=True), c


def test_max_offset_grows_in_steps_without_a_band_change(tmp_path, lat_field, monkeypatch):
    if not fe_mod.HAS_NUMBA:
        pytest.skip("the fast path needs Numba")
    calls = _count_fast(monkeypatch)
    holds = [{"offset": 0.5, "days": 4.0 / 24.0, "hold": "side", "candidate": "first",
              "log": True}]
    # crossing in step 1, pass of 5.5 in step 2, then three steps inside the band beyond
    # 5.5 with no band change of any particle, decided by the scan of step 6
    track = [4.75, 4.75, 5.25, 5.625, 5.75, 5.875, 5.9375, 5.8125]
    rows, _, _ = _hand_rows(tmp_path, lat_field, "fast", [track], holds)
    assert calls["fast"] > 0
    r = _row(rows, particle=0)
    assert (r["g"], r["at_g"], r["at_frac"]) == (2, 6, 1.0)
    assert r["max_offset"] == 0.9375


def test_decision_samples_equal_those_of_a_sums_item_in_the_same_step(tmp_path, lat_field):
    from kelp.tracking import run_single_realization

    case = synth.case_2d(n_time=14, u=0.0, v=0.8, scalars=True)
    mode = dataclasses.replace(case.mode, sample_vars=["thetao"])
    holds = [{"offset": 0.05, "days": 2.0 / 24.0, "hold": "side", "candidate": "first",
              "log": True},
             {"offset": 0.0, "days": 0.0, "hold": "side", "candidate": "first", "log": True}]
    init = make_state(np.array([5.0, 5.0, 5.2]), np.array([4.95, 4.98, 4.9]))
    num = NumericsConfig(dt=DT, integrator="euler", temporal_interp=True)

    def one_run(name, with_sums):
        sec = _section(lat_field, holds)
        sec["output_path"] = str(tmp_path / f"{name}_stats.zarr")
        if with_sums:
            sec["quantities"] = {"thetao": {"quantum": 1e-6, "max": 100.0}}
            sec["items"].append({"name": "s", "type": "sums", "quantities": ["thetao"],
                                 "products": [], "by": ["cell"], "grid": "g"})
        cfg = AppConfig(mode=mode, numerics=num, mesh=MeshConfig(type="fesom2"),
                        statistics=parse_statistics(sec, tmp_path))
        stats = build_statistics_set(cfg, case.mesh, case.ds, n_particles=3,
                                     particle_offset=0, planned_steps=10)
        stats.preflight(state=init, mesh=case.mesh, mode=mode, numerics=num, ds=case.ds,
                        sim_time_start=None, start_time_idx=0, file_times=case.file_times,
                        n_time_total=14, on_exhausted="stop", temporal_interp=True, dt=DT,
                        direction=1, start_step_i=0, n_steps=10, particle_offset=0,
                        realization_id=0)
        run_single_realization(case.mesh, case.ds, case.reader, init, mode, num,
                               start_time_idx=0, n_steps=10, n_time_total=14,
                               temporal_interp=True, file_times=case.file_times,
                               file_dt=case.file_dt, sample_vars=["thetao"], stats=stats)
        return _collect_rows(open_statistics(sec["output_path"]), "fe", "holds")

    alone = one_run("alone", False)
    shared = one_run("shared", True)
    assert alone["particle"].size >= 6
    assert (alone["at_frac"] == 1.0).any() and (alone["at_frac"] < 1.0).any()
    for c in alone:
        assert np.array_equal(alone[c], shared[c], equal_nan=True), c
    # the samples are the linear field at the instants and positions of the row
    t_x = (alone["x_g"] + alone["x_frac"]) * DT
    t_at = (alone["at_g"] + alone["at_frac"]) * DT
    want_x = synth.linear_value("thetao", alone["x_lon"], alone["x_lat"], 0.0, t_x)
    want_at = synth.linear_value("thetao", alone["at_lon"], alone["at_lat"], 0.0, t_at)
    assert np.allclose(alone["x_prop_thetao"], want_x, atol=1e-11, rtol=0.0)
    assert np.allclose(alone["at_prop_thetao"], want_at, atol=1e-11, rtol=0.0)


def test_rows_without_log_instants_are_unchanged(tmp_path, lat_field, both_paths):
    plain, stats, _ = _walk_run(tmp_path / "plain", lat_field, both_paths, log_instants=False)
    with_x, stats_x, _ = _walk_run(tmp_path / "x", lat_field, both_paths)
    assert [c for c in plain if c != "time"] == [c for c, _ in HOLD_COLUMNS] + ["prop_thetao"]
    assert plain["particle"].size > 0
    for c in plain:
        assert np.array_equal(plain[c], with_x[c], equal_nan=True), c
    item = stats._items["fe"]
    assert item._x_g is None and item._x_ext is None and item._x_prop is None
    assert item.streams()["holds"].step_columns == ("g", "at_g")
    assert stats_x._items["fe"].streams()["holds"].step_columns == ("g", "at_g", "x_g")


def test_rows_without_numba_equal_the_compiled_rows(tmp_path, lat_field, monkeypatch):
    if not hasattr(fe_mod._process_entry_crossings, "py_func"):
        pytest.skip("Numba is not installed: the Python path is the only one")
    compiled, _, _ = _walk_run(tmp_path / "jit", lat_field, "general")
    monkeypatch.setattr(fe_mod, "HAS_NUMBA", False)
    for name in ("_process_entry_crossings", "_close_pending_particles", "_scan_pending_end",
                 "_elapsed_jit"):
        monkeypatch.setattr(fe_mod, name, getattr(fe_mod, name).py_func)
    python, _, _ = _walk_run(tmp_path / "py", lat_field, "general")
    assert compiled["particle"].size > 4
    assert list(compiled) == list(python)
    for c in compiled:
        assert np.array_equal(compiled[c], python[c], equal_nan=True), c


# ---------------------------------------------------------------------------
# Restart, the end-of-store pending table and the three merges
# ---------------------------------------------------------------------------

def _drive_leg(tmp_path: Path, section: dict, lats, statuses, *, start: int, stop: int,
               name: str, restart: Optional[dict] = None):
    """Drive steps ``start .. stop - 1`` of the tracks ``lats`` (``(n_steps + 1,
    P)``, lon 5, surface) with the set's sampler replaced by
    :class:`_LinearSampler`; a leg after the first resumes from ``restart``.
    Returns ``(store_path, stats, payload)`` (``payload``: the restart content
    of the last commit)."""
    lats = np.asarray(lats, dtype=np.float64)
    n_steps, n_p = lats.shape[0] - 1, lats.shape[1]
    case = synth.case_2d(n_time=max(n_steps + 2, 4))
    num = NumericsConfig(dt=DT, integrator="euler", temporal_interp=True)
    store_path = tmp_path / f"{name}_stats.zarr"
    stats = synth.stats_for(dict(section, output_path=str(store_path)), case,
                            tmp_path / name, n_particles=n_p, planned_steps=n_steps,
                            numerics=num, start_step_i=start, restart=restart)
    states = [_mk_state(np.full(n_p, 5.0), lats[t], status=statuses[t])
              .replace(failure_reason=None) for t in range(n_steps + 1)]
    kw = dict(mesh=case.mesh, state=states[start], mode=case.mode, numerics=num, dt=DT,
              direction=1, start_step_i=start, n_steps=stop - start, particle_offset=0,
              realization_id=0)
    if restart is not None:
        stats.preflight(ds=case.ds, sim_time_start=start * DT, start_time_idx=0,
                        file_times=case.file_times, n_time_total=max(n_steps + 2, 4),
                        on_exhausted="cycle", temporal_interp=True, **kw)
    stats.begin(t_g0=0.0, on_axis=True, epoch=None, **kw)
    fields = None
    if stats._sampler is not None:
        stats._sampler = _LinearSampler(DT)
        fields = object()
    for g in range(start, stop):
        stats.update(states[g], states[g + 1], g, fields)
    payload = stats.commit(stop - 1)
    return store_path, stats, payload


def _restart_of(tmp_path: Path, payload, lats, statuses, step: int) -> dict:
    """``payload`` through a restart file written at ``step`` and read back."""
    from kelp.writers import load_restart, write_restart_file

    n_p = lats.shape[1]
    path = tmp_path / f"restart_{step}.nc"
    write_restart_file(str(path), _mk_state(np.full(n_p, 5.0), lats[step],
                                            status=statuses[step]),
                       step - 1, 0, statistics=payload)
    return load_restart(str(path))["statistics"]


def _table(store) -> Dict[str, np.ndarray]:
    tab = open_statistics(str(store)).table("fe")
    return {name: np.asarray(tab[name].values) for name in tab.data_vars}


#: Level 5.0, one side hold of offset 0.25 and three steps.  Cut after step 1:
#: 0: crossing (1, 2/3) in the first leg, pass (3, 1/3) and decision (6, 1.0) in the second;
#: 1: crossing (1, 0.4) and pass (1, 0.8) in the first leg, largest offset 0.375 at its
#:    end, decided at the scan (4, 1.0) of the second leg below that value;
#: 2: crossing (1, 2/3) in the first leg, pass (6, 0.5) censored at the store end.
RESTART_TRACKS = [[4.75, 4.75, 5.125, 5.1875, 5.375, 5.375, 5.375, 5.375, 5.375],
                  [4.75, 4.75, 5.375, 5.3125, 5.3125, 5.3125, 5.3125, 5.3125, 5.3125],
                  [4.75, 4.75, 5.125, 5.125, 5.125, 5.125, 5.125, 5.375, 5.375]]
RESTART_HOLDS = [{"offset": 0.25, "days": 3.0 / 24.0, "hold": "side", "candidate": "first",
                  "log": True}]


def _uncut_and_legs(tmp_path, lat_field, path, *, cut: int = 2, tracks=RESTART_TRACKS,
                    with_payload: bool = False):
    lats, st = _pad(np.array(tracks, dtype=np.float64).T, path)
    sec = _section(lat_field, RESTART_HOLDS)
    n_steps = lats.shape[0] - 1
    uncut, st_u, _ = _drive_leg(tmp_path, sec, lats, st, start=0, stop=n_steps, name="uncut")
    leg1, _, payload = _drive_leg(tmp_path, sec, lats, st, start=0, stop=cut, name="leg1")
    restart = _restart_of(tmp_path, payload, lats, st, cut)
    if with_payload:
        return sec, lats, st, uncut, st_u, leg1, restart, payload
    return sec, lats, st, uncut, st_u, leg1, restart


def test_instants_restart_round_trip(tmp_path, lat_field, both_paths):
    from kelp.statistics.merge import concat_statistics

    sec, lats, st, uncut, st_u, leg1, restart = _uncut_and_legs(tmp_path, lat_field,
                                                                both_paths)
    n_steps = lats.shape[0] - 1
    leg2, st_2, _ = _drive_leg(tmp_path, sec, lats, st, start=2, stop=n_steps, name="leg2",
                               restart=restart)
    merged = tmp_path / "merged_stats.zarr"
    concat_statistics([str(leg1), str(leg2)], str(merged), kind="legs")

    want, got = _rows(uncut), _rows(merged)
    assert want["particle"].size == 2
    # the closed forms: the crossing of the first leg, the largest offset reached there
    r0, r1 = _row(want, particle=0), _row(want, particle=1)
    assert (r0["x_g"], r0["x_frac"], r0["g"], r0["at_g"]) == (1, 0.25 / 0.375, 3, 6)
    assert (r1["x_g"], r1["x_frac"], r1["g"], r1["at_g"]) == (1, 0.4, 1, 4)
    assert r1["max_offset"] == 0.375
    assert list(got) == list(want)
    for c in want:
        assert np.array_equal(got[c], want[c], equal_nan=True), c
    tw, tg = _table(uncut), _table(merged)
    assert tw["particle"].tolist() == [2]
    assert (tw["x_g"][0], tw["x_frac"][0], tw["max_offset"][0]) == (1, 0.25 / 0.375, 0.375)
    assert sorted(tg) == sorted(tw)
    for c in tw:
        assert np.array_equal(tg[c], tw[c], equal_nan=True), c
    # the resumed interval state is the state of the uncut run
    a, b = st_u._items["fe"], st_2._items["fe"]
    for attr in ("_x_g", "_x_frac", "_x_lon", "_x_lat", "_x_z", "_x_ext", "_x_prop"):
        assert np.array_equal(getattr(a, attr), getattr(b, attr), equal_nan=True), attr


def test_instants_restart_with_an_open_interval_and_no_pending_pass(tmp_path, lat_field,
                                                                    both_paths):
    from kelp.statistics.merge import concat_statistics

    # cut after step 1: the particle has crossed 5.0 at (1, 2/3) and not yet reached the
    # offset 5.25, so the checkpoint holds an open interval and no pending pass
    sec, lats, st, uncut, st_u, leg1, restart, payload = _uncut_and_legs(
        tmp_path, lat_field, both_paths, tracks=RESTART_TRACKS[:1], with_payload=True)
    arrays = payload["arrays"]["fe"]
    pending = sorted(k for k in arrays if k.startswith("pending_"))
    assert pending and all(arrays[k].data.size == 0 for k in pending)
    assert (arrays["x_g"].data[0, 0, 0], arrays["x_frac"].data[0, 0, 0]) == (1, 0.25 / 0.375)
    assert (restart["arrays"]["fe"]["x_g"] >= 0).sum() == 1

    n_steps = lats.shape[0] - 1
    leg2, st_2, _ = _drive_leg(tmp_path, sec, lats, st, start=2, stop=n_steps, name="leg2",
                               restart=restart)
    merged = tmp_path / "merged_stats.zarr"
    concat_statistics([str(leg1), str(leg2)], str(merged), kind="legs")
    want, got = _rows(uncut), _rows(merged)
    r0 = _row(want, particle=0)
    assert (r0["x_g"], r0["x_frac"], r0["g"], r0["at_g"]) == (1, 0.25 / 0.375, 3, 6)
    assert list(got) == list(want)
    for c in want:
        assert np.array_equal(got[c], want[c], equal_nan=True), c
    tw, tg = _table(uncut), _table(merged)
    assert sorted(tg) == sorted(tw)
    for c in tw:
        assert np.array_equal(tg[c], tw[c], equal_nan=True), c
    a, b = st_u._items["fe"], st_2._items["fe"]
    for attr in ("_x_g", "_x_frac", "_x_lon", "_x_lat", "_x_z", "_x_ext", "_x_prop"):
        assert np.array_equal(getattr(a, attr), getattr(b, attr), equal_nan=True), attr


def test_resume_without_an_instant_state_array_is_refused(tmp_path, lat_field):
    sec, lats, st, _u, _s, _l, restart = _uncut_and_legs(tmp_path, lat_field, "general")
    n_steps = lats.shape[0] - 1
    arrays = restart["arrays"]["fe"]
    assert arrays["x_ext"].shape == (3, 1, 1)

    gone = dict(restart, arrays=dict(restart["arrays"], fe={
        k: v for k, v in arrays.items() if k != "x_ext"}))
    with pytest.raises(ValueError, match="the restart state has no 'x_ext'"):
        _drive_leg(tmp_path, sec, lats, st, start=2, stop=n_steps, name="gone", restart=gone)

    bad = dict(restart, arrays=dict(restart["arrays"], fe=dict(
        arrays, x_prop_thetao=np.zeros((3, 1, 2)))))
    with pytest.raises(ValueError, match=r"'x_prop_thetao' has the shape \(3, 1, 2\); "
                                         r"valid: \(3, 1, 1\)"):
        _drive_leg(tmp_path, sec, lats, st, start=2, stop=n_steps, name="bad", restart=bad)


def test_restart_pending_arrays_have_no_instant_columns(tmp_path, lat_field):
    lats, st = _pad(np.array(RESTART_TRACKS, dtype=np.float64).T, "general")
    payloads = {}
    for key in (False, True):
        sec = _section(lat_field, RESTART_HOLDS, log_instants=key)
        _, _, payloads[key] = _drive_leg(tmp_path, sec, lats, st, start=0, stop=7,
                                         name=f"k{int(key)}")
    plain, with_x = payloads[False]["arrays"]["fe"], payloads[True]["arrays"]["fe"]
    instants = {"x_g", "x_frac", "x_lon", "x_lat", "x_z", "x_ext", "x_prop_thetao"}
    assert set(with_x) - set(plain) == instants
    assert sorted(k for k in with_x if k.startswith("pending_")) == sorted(
        k for k in plain if k.startswith("pending_"))
    assert with_x["pending_particle"].data.tolist() == [2]
    for k in instants:
        assert with_x[k].dims == ("particle", "entry", "level"), k
        assert with_x[k].data.shape == (3, 1, 1), k
    assert with_x["x_g"].data[:, 0, 0].tolist() == [1, 1, 1]
    # the expected keys of a resumed run are exactly what the restart holds
    item = build_statistics_set(
        AppConfig(mode=synth.case_2d().mode, numerics=NumericsConfig(dt=DT),
                  mesh=MeshConfig(type="fesom2"),
                  statistics=parse_statistics(
                      dict(_section(lat_field, RESTART_HOLDS),
                           output_path=str(tmp_path / "x_stats.zarr")), tmp_path)),
        synth.case_2d().mesh, synth.case_2d().ds, n_particles=3, particle_offset=0,
        planned_steps=8)._items["fe"]
    assert sorted(item._expected_state_keys()) == sorted(with_x)


#: Two levels 4.75 and 5.25, a side hold of offset 0.25 and ten steps: the
#: crossings (1, 0.5) of 4.75 and (3, 0.5) of 5.25, the passes (2, 0.5) of 5.0
#: and (4, 0.5) of 5.5, both pending at the store end.
PENDING_TRACK = [4.625, 4.625, 4.875, 5.125, 5.375, 5.625, 5.625]


def test_pending_table_carries_the_crossing(tmp_path, lat_field, both_paths):
    holds = [{"offset": 0.25, "days": 10.0 / 24.0, "hold": "side", "candidate": "first",
              "log": True}]
    lats, st = _pad(np.array([PENDING_TRACK]).T, both_paths)
    store, stats = _drive(tmp_path, _section(lat_field, holds, levels=(4.75, 5.25),
                                             pending_capacity=2.0), lats, statuses=st)
    tab = _table(store)
    names = list(stats._items["fe"].write_open_state())
    assert names[-7:] == ["x_g", "x_frac", "x_lon", "x_lat", "x_z", "max_offset",
                          "x_prop_thetao"]
    assert tab["particle"].tolist() == [0, 0]
    assert tab["level"].tolist() == [0, 1]
    assert tab["g"].tolist() == [2, 4]
    assert tab["x_g"].tolist() == [1, 3]
    assert tab["x_frac"].tolist() == [0.5, 0.5]
    assert tab["x_lat"].tolist() == [4.75, 5.25]
    assert tab["x_lon"].tolist() == [5.0, 5.0] and tab["x_z"].tolist() == [0.0, 0.0]
    assert tab["max_offset"].tolist() == [0.875, 0.375]     # the running largest offsets
    want = [_theta(4.625, 1 * DT) + 0.5 * (_theta(4.875, 2 * DT) - _theta(4.625, 1 * DT)),
            _theta(5.125, 3 * DT) + 0.5 * (_theta(5.375, 4 * DT) - _theta(5.125, 3 * DT))]
    assert tab["x_prop_thetao"].tolist() == want
    # a table without the key has today's columns
    plain, _ = _drive(tmp_path / "plain", _section(lat_field, holds, levels=(4.75, 5.25),
                                                    pending_capacity=2.0, log_instants=False),
                      lats, statuses=st)
    tp = _table(plain)
    assert sorted(tab) == sorted(set(tp) | {"x_g", "x_frac", "x_lon", "x_lat", "x_z",
                                            "max_offset", "x_prop_thetao"})
    for c in tp:
        assert np.array_equal(tp[c], tab[c], equal_nan=True), c


# -- the three merges of configured runs -------------------------------------

def _with_instants(monkeypatch):
    """The configured case of ``tests/test_statistics_format2_chain.py`` with
    ``log_instants`` on its ``field_events`` item."""
    from tests import test_statistics_format2_chain as f2

    base = f2._section

    def section(*args, **kw):
        sec = base(*args, **kw)
        for item in sec["items"]:
            if item["type"] == "field_events":
                item["log_instants"] = True
        return sec

    monkeypatch.setattr(f2, "_section", section)
    return f2


def _assert_instant_rows_present(f2, store: Path) -> None:
    from kelp.statistics.store import complete_generations, read_generation, read_record

    gen_n = complete_generations(str(store))[-1]
    rec = read_record(str(store), gen_n)
    rows = f2._canonical_rows(store, gen_n, "fronts__holds", rec["streams"]["fronts__holds"])
    assert rows["x_g"].size > 0 and (rows["x_g"] >= 0).all()
    tab = read_generation(str(store), gen_n)["tables"]["fronts"]
    assert "x_g" in tab and tab["x_g"][0].size > 0


@pytest.mark.chain
def test_instant_rows_merge_over_legs_shards_and_jobs(tmp_path, monkeypatch):
    from kelp.statistics.store import complete_generations, read_generation, read_record
    from tests import _stats_chain as chain

    f2 = _with_instants(monkeypatch)
    # shards and legs
    cfg = f2._load(f2._make_case(tmp_path / "base"))
    whole = f2._run_cfg(f2._variant(cfg, tmp_path / "whole.nc"))
    _assert_instant_rows_present(f2, whole)
    files = f2._split(Path(cfg.data.inicloud), 2, tmp_path / "sh")
    shards = [f2._run_cfg(f2._variant(cfg, tmp_path / f"s{i}.nc", inicloud=f))
              for i, f in enumerate(files)]
    f2.assert_content_equal(f2._merge(shards[::-1], tmp_path / "m_sh.zarr", "shards"), whole,
                            label="shards")
    out = chain.run_legs(cfg, tmp_path / "legs", every=f2.LEG_CUT)
    legs = [Path(s) for s in out["stores"]]
    assert len(legs) == 2
    f2.assert_content_equal(f2._merge(legs[::-1], tmp_path / "m_legs.zarr", "legs"), whole,
                            label="legs")

    # jobs: two pulsed jobs against the run of all their pulses
    seeds = [(3.60, 4.45, 0, 1.0), (3.80, 4.95, 7200, 1.25), (4.00, 5.45, 0, 0.5),
             (4.20, 4.65, 3600, 2.0), (4.40, 5.15, 0, 0.75), (4.60, 5.55, 7200, 1.5),
             (4.10, 4.35, 0, 0.0), (4.50, 4.85, 0, 1.0), (4.80, 5.30, 3600, 0.5),
             (5.00, 4.75, 0, 1.75), (6.79, 4.39, 0, 1.0), (6.81, 4.89, 0, 0.75),
             (6.77, 5.39, 0, 0.5)]
    n_p, rebase, n_total = len(seeds), 24, 44
    base = f2._load(f2._make_case(tmp_path / "jbase", n_steps=n_total, n_time=n_total + 4,
                                  diffusion=False, beaching="on_failure", seeds=seeds,
                                  oscillating_v=True, n_pulses=2,
                                  pulse_interval=12 * 3600.0))
    base = dataclasses.replace(base, time=dataclasses.replace(base.time, start_date=None,
                                                              start_time_idx=0))
    j0 = f2._run_cfg(f2._variant(base, tmp_path / "j0.nc", job=0))
    j1 = f2._run_cfg(f2._variant(base, tmp_path / "j1.nc", job=1, start_time_idx=rebase,
                                 n_steps=n_total - rebase))
    combined = f2._run_cfg(f2._variant(base, tmp_path / "comb.nc", n_pulses=4))
    merged = f2._merge([j1, j0], tmp_path / "m_jobs.zarr", "jobs")
    gen_n = complete_generations(str(merged))[-1]
    rows = f2._canonical_rows(merged, gen_n, "fronts__holds",
                              read_record(str(merged), gen_n)["streams"]["fronts__holds"])
    in_j1 = rows["job"] == 1
    assert in_j1.any() and rows["x_g"][in_j1].min() >= rebase
    pend = read_generation(str(merged), gen_n)["tables"]["fronts"]
    p_j1 = pend["job"][0] == 1
    assert (pend["x_g"][0][p_j1] >= rebase).any()
    f2.assert_content_equal(merged, combined,
                            particle_map=lambda job, p: np.where(job == 0, p, 2 * n_p + p),
                            label="jobs")


def test_pending_x_g_rebased_in_a_jobs_merge(tmp_path, monkeypatch):
    import subprocess
    import sys

    import yaml

    from kelp.statistics.store import complete_generations, read_generation

    f2 = _with_instants(monkeypatch)
    cfg_yaml = f2._make_case(tmp_path / "base", n_steps=30, n_time=44)
    doc = yaml.safe_load(cfg_yaml.read_text(encoding="utf-8"))
    assert doc["statistics"]["items"][2]["log_instants"] is True
    inputs = []
    for job, start in ((0, "2001-01-31T00:00"), (1, "2001-01-31T09:00")):
        y = f2._yaml_variant(cfg_yaml, f"j{job}.yaml",
                             statistics=dict(doc["statistics"], job=job),
                             time={"start_date": start},
                             data={"output_path": str(tmp_path / f"j{job}.nc")})
        inputs.append(f2._run_cfg(f2._load(y)))
    out = tmp_path / "cli.zarr"
    tool = str(f2.REPO / "utils" / "concat_statistics.py")
    res = subprocess.run([sys.executable, tool, "--kind", "jobs", str(out),
                          *(str(p) for p in inputs)],
                         env=f2._fresh_env(), capture_output=True, text=True)
    assert res.returncode == 0, res.stderr

    merged = read_generation(str(out), complete_generations(str(out))[-1])["tables"]["fronts"]
    job = merged["job"][0]
    for k, store in enumerate(inputs):
        own = read_generation(str(store), complete_generations(str(store))[-1])["tables"]["fronts"]
        g_own, x_own = own["g"][0], own["x_g"][0]
        sel = job == k
        assert g_own.size > 0 and (x_own >= 0).any()
        shift = merged["g"][0][sel] - g_own
        assert np.unique(shift).size == 1
        if k == 1:
            assert int(shift[0]) == 9                # nine hours later on the common grid
        want = np.where(x_own >= 0, x_own + shift, x_own)
        assert np.array_equal(merged["x_g"][0][sel], want)
