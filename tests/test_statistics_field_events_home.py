"""The home rule of ``field_events`` holds (``hold: home``).

A home hold runs as ``hold: side`` and counts only the confirmed decisions
whose interval lies on the side other than the particle's home; such a kept
decision moves home to its side, the other confirmed decisions are
``returned``.  Home is set at the first start with a finite field value
(release, after_gap, resuspension) and never reset.  Rows of an item with a
home hold carry ``home_change`` (1 kept, 0 returned or unresolved, -1 other
holds).  Hand tracks on a field equal to latitude, random walks with gaps,
strandings and exits, both code paths of ``field_events`` (the fast path of
more than 2048 particles in steps without a release, and the general path),
forward and backward runs.  Synthetic data in ``tmp_path`` only.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pytest

from kelp.core.particles import ParticleStatus
from kelp.statistics import field_events as fe_mod
from kelp.statistics.config import parse_statistics
from kelp.statistics.merge import concat_statistics
from kelp.statistics.read import open_statistics
from tests import test_statistics_change_sums as cs
from tests.test_statistics_field_events import (_collect_rows, _drive_track_seq,
                                                _exact_grid_section, _write_lat_field)
from tests.test_statistics_field_events_instants import _drive_leg, _restart_of

_ALIVE = int(ParticleStatus.ALIVE)
_BEACHED = int(ParticleStatus.BEACHED)
_OUTSIDE = int(ParticleStatus.OUTSIDE)
_NOT_RELEASED = int(ParticleStatus.NOT_RELEASED)

N_FAST = 2500
PAD_LAT = 3.5
_EDGES = (2.875, 7.125, 0.25)
KEYS = ("hold", "level", "direction")
CONFIRMED = fe_mod.HOLD_KIND_CONFIRMED

HOME = {"offset": 0.25, "days": 2.0 / 24.0, "hold": "home", "candidate": "first", "log": True}
SIDE = dict(HOME, hold="side")

#: Release below 5.0, one resting step.  Up and hold: pass (1, 0.8), confirmed at
#: the scan of step 3 (above).  Down: pass (4, 5/6), failed by the level at (5, 0.5).
#: Up and hold: pass (5, 5/6), confirmed at the scan of step 7 (above again).  Down
#: and hold: pass (8, 5/6), confirmed at the scan of step 10 (below).
HAND = [4.75, 4.75, 5.375, 5.375, 5.375, 4.625, 5.375, 5.375, 5.375, 4.625, 4.625, 4.625]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

@pytest.fixture(params=["fast", "general"])
def both_paths(request):
    """The two code paths of ``field_events``: ``fast`` (2500 particles, steps
    without a release after step 0) and ``general`` (few particles)."""
    if request.param == "fast" and not fe_mod.HAS_NUMBA:
        pytest.skip("the fast path needs Numba")
    return request.param


def _field(tmp_path: Path, *, masked: bool = False) -> Path:
    """Latitude on the exact 0.25-degree grid; ``masked``: NaN outside 4 <= lat <= 6."""
    mask = (lambda x, y: (y >= 4.0) & (y <= 6.0)) if masked else None
    return _write_lat_field(tmp_path / "lat.nc", lon_edges=_EDGES, lat_edges=_EDGES,
                            lat_mask=mask)


def _item(holds, *, by=KEYS, log=True, **extra) -> dict:
    it = {"name": "fe", "type": "field_events", "field": "lat", "levels": [5.0],
          "holds": [dict(h) for h in holds], "by": list(by), "log": log,
          "pending_capacity": 4.0}
    it.update(extra)
    return it


def _counting_fast(monkeypatch) -> Dict[str, int]:
    calls = {"fast": 0}
    scan = fe_mod._fe_scan_all_entries_count

    def counting(*args):
        calls["fast"] += 1
        return scan(*args)

    monkeypatch.setattr(fe_mod, "_fe_scan_all_entries_count", counting)
    return calls


def _run(tmp_path: Path, sec: dict, tracks, path: str, *, statuses=None, direction: int = 1,
         release=None, weights=None):
    """Drive the tracks (one list per particle, ``n_steps + 1`` positions);
    padded with resting particles to :data:`N_FAST` on the fast path.
    Returns ``(store, stats)``."""
    lats = np.array(tracks, dtype=np.float64).T
    st = (np.full(lats.shape, _ALIVE, dtype=np.int8) if statuses is None
          else np.array(statuses, dtype=np.int8).T)
    rel = None if release is None else np.asarray(release, dtype=np.int32)
    w = None if weights is None else np.asarray(weights, dtype=np.float64)
    if path == "fast" and lats.shape[1] < N_FAST:
        extra = N_FAST - lats.shape[1]
        lats = np.concatenate([lats, np.full((lats.shape[0], extra), PAD_LAT)], axis=1)
        st = np.concatenate([st, np.full((st.shape[0], extra), _ALIVE, dtype=np.int8)], axis=1)
        if rel is not None:
            rel = np.concatenate([rel, np.zeros(extra, dtype=np.int32)])
        if w is not None:
            w = np.concatenate([w, np.ones(extra)])
    return _drive_track_seq(tmp_path, sec, list(lats), statuses_seq=list(st),
                            direction=direction, release_step=rel, particle_weights=w)


def _dense(store: Path) -> Dict[str, np.ndarray]:
    ds = open_statistics(str(store)).items["fe"]
    return {name: np.asarray(ds[name].values) for name in ds.data_vars}


def _rows(store: Path) -> Dict[str, np.ndarray]:
    return _collect_rows(open_statistics(str(store)), "fe", "holds")


def _home_state(stats) -> np.ndarray:
    return stats._items["fe"]._home


def _walk_with_ends(path: str, seed: int = 11):
    """Random walks in latitude with gaps (the masked field), strandings
    followed by a resuspension, and exits: ``(lats, statuses, release)``, each
    ``(n_steps + 1, P)`` except ``release``.  ``fast``: 2500 particles released at
    step 0, 16 steps; ``general``: 6 particles released at steps 0 to 3, 40 steps."""
    rng = np.random.default_rng(seed)
    n_p, n_steps = {"fast": (N_FAST, 16), "general": (6, 40)}[path]
    lat0 = rng.uniform(4.3, 5.7, n_p)
    lats = lat0 + np.concatenate([np.zeros((1, n_p)),
                                  np.cumsum(rng.normal(0.0, 0.18, (n_steps, n_p)), axis=0)])
    lats = np.clip(lats, 3.7, 6.3)
    st = np.full(lats.shape, _ALIVE, dtype=np.int8)
    release = (np.zeros(n_p, dtype=np.int32) if path == "fast"
               else np.array([0, 0, 1, 2, 3, 0], dtype=np.int32))
    for i in range(n_p):
        r = int(release[i])
        st[:r, i] = _NOT_RELEASED
        lats[:r + 1, i] = lats[r, i]
        u = rng.uniform()
        if u < 0.35:
            # stranded for two steps, then resuspended
            s = int(rng.integers(r + 2, n_steps - 4))
            st[s + 1:s + 3, i] = _BEACHED
            lats[s + 2, i] = lats[s + 1, i]
        elif u < 0.45:
            # leaves the domain
            s = int(rng.integers(r + 2, n_steps - 1))
            st[s + 1:, i] = _OUTSIDE
            lats[s + 1:, i] = lats[s + 1, i]
    if path == "general":
        # one stranding and one exit for sure
        st[11:13, 1] = _BEACHED
        lats[12, 1] = lats[11, 1]
        st[30:, 5] = _OUTSIDE
        lats[30:, 5] = lats[30, 5]
    return lats, st, release


#: Home holds with their side twins: a hold with a duration, a pass hold with
#: ``days: 0`` (immediate decisions), a level hold with a duration.
TWIN_HOLDS = [
    dict(HOME), dict(SIDE),
    {"offset": 0.125, "days": 0.0, "hold": "home", "candidate": "first", "log": True},
    {"offset": 0.125, "days": 0.0, "hold": "side", "candidate": "first", "log": True},
    {"offset": 0.0, "days": 1.5 / 24.0, "hold": "home", "candidate": "first", "log": False},
    {"offset": 0.0, "days": 1.5 / 24.0, "hold": "side", "candidate": "first", "log": False},
]
TWIN_PAIRS = ((0, 1), (2, 3), (4, 5))


# ---------------------------------------------------------------------------
# The rule on hand tracks
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("direction", [1, -1], ids=["forward", "backward"])
def test_home_rule_on_a_hand_track(tmp_path, both_paths, direction, monkeypatch):
    calls = _counting_fast(monkeypatch)
    sec = _exact_grid_section(_field(tmp_path), _item([HOME, SIDE]))
    store, stats = _run(tmp_path / "run", sec, [HAND], both_paths, direction=direction)
    if both_paths == "fast":
        assert calls["fast"] > 0
    d = _dense(store)
    # physical direction of a move up the field: 0 forward, 1 backward
    up, down = (0, 1) if direction > 0 else (1, 0)
    count = np.zeros((2, 1, 2), dtype=np.int64)
    count[1, 0, up], count[1, 0, down] = 2, 1          # the side rule
    count[0, 0, up], count[0, 0, down] = 1, 1          # the home rule
    returned = np.zeros_like(count)
    returned[0, 0, up] = 1                             # above again: home is above
    failed = np.zeros_like(count)
    failed[:, 0, down] = 1
    assert d["count"].tolist() == count.tolist()
    assert d["returned"].tolist() == returned.tolist()
    assert d["failed"].tolist() == failed.tolist()
    assert int(d["returned_outside"]) == 0
    rows = _rows(store)
    home = rows["hold"] == 0
    assert rows["g"][home].tolist() == [1, 5, 8]
    assert rows["at_g"][home].tolist() == [3, 7, 10]
    assert rows["home_change"][home].tolist() == [1, 0, 1]
    assert (rows["home_change"][~home] == -1).all()
    # the home of the particle ends below
    assert _home_state(stats)[0].tolist() == [[[0]]]


def test_home_filter_follows_the_order_of_the_step(tmp_path, both_paths):
    # days = 0.5 step: the pass (2, 0.6) of the interval above is still pending at the
    # end of step 2 (elapsed 0.4) and is confirmed at the level crossing (3, 0.2)
    # (elapsed 0.6); the pass (3, 0.3) of the interval below is confirmed by the scan
    # at (3, 1.0) (elapsed 0.7).  Home: below at the release, above after the first,
    # below after the second; both kept.
    holds = [{"offset": 0.125, "days": 0.5 / 24.0, "hold": "home", "candidate": "first",
              "log": True},
             {"offset": 0.125, "days": 0.5 / 24.0, "hold": "side", "candidate": "first",
              "log": True}]
    sec = _exact_grid_section(_field(tmp_path), _item(holds))
    track = [4.75, 4.75, 4.9375, 5.25, 4.0, 4.0]
    store, stats = _run(tmp_path / "run", sec, [track], both_paths)
    d = _dense(store)
    assert d["count"].tolist() == [[[1, 1]], [[1, 1]]]
    assert int(d["returned"].sum()) == 0
    rows = _rows(store)
    home = rows["hold"] == 0
    assert rows["at_g"][home].tolist() == [3, 3]
    assert rows["at_frac"][home].tolist() == [pytest.approx(0.2), 1.0]
    assert rows["direction"][home].tolist() == [0, 1]
    assert rows["home_change"][home].tolist() == [1, 1]
    assert _home_state(stats)[0].tolist() == [[[0]]]


def test_home_not_reset_at_gaps(tmp_path, both_paths):
    # up and hold: kept, home above; a gap (lat 6.5 has no field value) and the
    # return below it (after_gap); up and hold: above again, returned
    sec = _exact_grid_section(_field(tmp_path, masked=True), _item([HOME, SIDE]))
    track = [4.75, 4.75, 5.375, 5.375, 5.375, 6.5, 4.625, 5.375, 5.375, 5.375]
    store, stats = _run(tmp_path / "run", sec, [track], both_paths)
    d = _dense(store)
    assert d["count"].tolist() == [[[1, 0]], [[2, 0]]]
    assert d["returned"].tolist() == [[[1, 0]], [[0, 0]]]
    assert _home_state(stats)[0].tolist() == [[[1]]]
    rows = _rows(store)
    assert rows["home_change"][rows["hold"] == 0].tolist() == [1, 0]
    assert rows["home_change"][rows["hold"] == 1].tolist() == [-1, -1]


def test_home_set_at_the_first_finite_start(tmp_path, both_paths):
    sec = _exact_grid_section(_field(tmp_path, masked=True), _item([HOME, SIDE]))
    # released where the field has no value: home stays unknown
    _, stats = _run(tmp_path / "rel", sec, [[6.5, 6.5]], both_paths)
    assert _home_state(stats)[0].tolist() == [[[-1]]]
    # the first after_gap (above) sets it; down and hold: kept; up and hold: kept
    track = [6.5, 6.5, 5.375, 4.625, 4.625, 4.625, 5.375, 5.375, 5.375]
    _, stats = _run(tmp_path / "ag1", sec, [track[:3]], both_paths)
    assert _home_state(stats)[0].tolist() == [[[1]]]
    store, stats = _run(tmp_path / "ag", sec, [track], both_paths)
    d = _dense(store)
    assert d["count"].tolist() == [[[1, 1]], [[1, 1]]]
    assert int(d["returned"].sum()) == 0
    # stranded and resuspended where the field has no value: home stays unknown; a
    # second resuspension above sets it; down and hold: kept
    track = [6.5, 6.5, 6.5, 6.5, 6.5, 6.5, 5.375, 4.625, 4.625, 4.625]
    status = [_ALIVE, _ALIVE, _BEACHED, _BEACHED, _ALIVE, _BEACHED, _ALIVE, _ALIVE, _ALIVE,
              _ALIVE]
    _, stats = _run(tmp_path / "rs1", sec, [track[:5]], both_paths, statuses=[status[:5]])
    assert _home_state(stats)[0].tolist() == [[[-1]]]
    _, stats = _run(tmp_path / "rs2", sec, [track[:7]], both_paths, statuses=[status[:7]])
    assert _home_state(stats)[0].tolist() == [[[1]]]
    store, _ = _run(tmp_path / "rs", sec, [track], both_paths, statuses=[status])
    d = _dense(store)
    assert d["count"].tolist() == [[[0, 1]], [[0, 1]]]
    assert int(d["returned"].sum()) == 0


def test_home_change_column(tmp_path, both_paths):
    # particle 0: the hand track (kept, returned, kept); particle 1: up and hold,
    # then stranded with a pending pass (unresolved); particle 2: up and hold,
    # then a pending pass ended by a gap
    holds = [HOME, SIDE, dict(HOME, days=3.0 / 24.0, log=False)]
    sec = _exact_grid_section(_field(tmp_path, masked=True), _item(holds))
    n = len(HAND)
    p1 = [4.75, 4.75, 5.375, 5.375, 5.375, 4.625] + [4.625] * (n - 6)
    s1 = [_ALIVE] * 6 + [_BEACHED] * (n - 6)
    p2 = [4.75, 4.75, 5.375, 5.375, 5.375, 4.625, 6.5] + [6.5] * (n - 7)
    store, _ = _run(tmp_path / "run", sec, [HAND, p1, p2], both_paths,
                    statuses=[[_ALIVE] * n, s1, [_ALIVE] * n])
    rows = _rows(store)
    # the last stored column (the reader appends the decoded ``time``)
    cols = [c for c in rows if c != "time"]
    assert cols[-1] == "home_change" and rows["home_change"].dtype == np.int8
    d = _dense(store)
    home, side = rows["hold"] == 0, rows["hold"] == 1
    conf = rows["kind"] == CONFIRMED
    assert set(rows["hold"].tolist()) == {0, 1}                # hold 2 is not logged
    assert (rows["home_change"][side] == -1).all()
    assert (rows["home_change"][home & ~conf] == 0).all()
    assert int((home & ~conf).sum()) == 2                      # stranded, gap
    assert sorted(rows["kind"][home & ~conf].tolist()) == [fe_mod.HOLD_KIND_GAP,
                                                           fe_mod.HOLD_KIND_BEACHED]
    # the log alone gives both definitions
    for name, sel in (("count", home & conf & (rows["home_change"] == 1)),
                      ("returned", home & conf & (rows["home_change"] == 0))):
        got = np.zeros(2, dtype=np.int64)
        np.add.at(got, rows["direction"][sel].astype(np.int64), 1)
        assert d[name][0, 0].tolist() == got.tolist(), name
    side_conf = np.zeros(2, dtype=np.int64)
    np.add.at(side_conf, rows["direction"][side & conf].astype(np.int64), 1)
    home_conf = np.zeros(2, dtype=np.int64)
    np.add.at(home_conf, rows["direction"][home & conf].astype(np.int64), 1)
    assert d["count"][1, 0].tolist() == side_conf.tolist() == home_conf.tolist()
    assert int(d["returned"].sum()) == 1
    assert int(d["returned"][1:].sum()) == 0
    # without a home hold: no column
    sec2 = _exact_grid_section(_field(tmp_path, masked=True), _item([SIDE]))
    store2, _ = _run(tmp_path / "side", sec2, [HAND], both_paths)
    assert "home_change" not in _rows(store2)
    assert "returned" not in _dense(store2)


# ---------------------------------------------------------------------------
# Random walks: the home twin balances with the side twin
# ---------------------------------------------------------------------------

def test_home_twin_balances_with_the_side_twin(tmp_path, both_paths, monkeypatch):
    calls = _counting_fast(monkeypatch)
    lats, st, release = _walk_with_ends(both_paths)
    n_p = lats.shape[1]
    w = np.random.default_rng(3).integers(1, 6, n_p) * 0.5
    item = _item(TWIN_HOLDS, levels=[4.75, 5.25], pending_capacity=8.0, weighted=True)
    sec = _exact_grid_section(_field(tmp_path, masked=True), item,
                              weights={"quantum": 0.5, "units": "kg"})
    store, _ = _run(tmp_path / "run", sec, list(lats.T), both_paths, statuses=list(st.T),
                    release=release, weights=w)
    d = _dense(store)
    raw = cs._raw(store, "fe")
    rows = _rows(store)
    if both_paths == "fast":
        assert calls["fast"] > 0
        kinds = set(rows["kind"].tolist())
        assert {fe_mod.HOLD_KIND_GAP, fe_mod.HOLD_KIND_BEACHED,
                fe_mod.HOLD_KIND_OUTSIDE} <= kinds
    for ih, is_ in TWIN_PAIRS:
        for name in ("failed", "unresolved", "from_start"):
            assert np.array_equal(raw[name][ih], raw[name][is_]), (name, ih)
            assert np.array_equal(raw[f"{name}_weight"][ih], raw[f"{name}_weight"][is_])
        assert np.array_equal(raw["count"][ih] + raw["returned"][ih], raw["count"][is_]), ih
        assert np.array_equal(raw["weight"][ih] + raw["returned_weight"][ih],
                              raw["weight"][is_]), ih
        assert int(raw["returned"][is_].sum()) == 0
        assert int(raw["count"][ih].sum()) > 0
    min_ret = 20 if both_paths == "fast" else 1
    assert int(raw["returned"].sum()) >= min_ret
    assert int(raw["returned_outside"]) == 0 and int(raw["returned_outside_weight"]) == 0
    assert d["returned_weight"].sum() == pytest.approx(raw["returned_weight"].sum() * 0.5)


def test_change_sums_balance_with_count_with_a_home_hold(tmp_path, both_paths):
    # the change sums take the kept events of a home hold only; equal to the Python
    # integer sums of the twin's rows with home_change 1 (or -1 for other holds)
    holds = [dict(h, log=True) for h in TWIN_HOLDS]
    lats, lons, zs, st, release = cs._walk(both_paths)
    items = [cs._fe("fe", holds, levels=(4.75, 5.25), pending_capacity=8.0),
             cs._twin(holds, levels=(4.75, 5.25), pending_capacity=8.0)]
    sec = cs._section(_field(tmp_path), items, quantities=cs._theta_q(1e-5, 40.0, 20.0))
    store, _ = cs._drive(tmp_path / "run", sec, lats, lons=lons, zs=zs, statuses=st,
                         release_step=release)
    raw = cs._raw(store, "fe")
    cs._balance(raw)
    assert int(raw["returned"].sum()) > (20 if both_paths == "fast" else 0)
    rows = cs._rows(store)
    keep = (rows["kind"] != CONFIRMED) | (rows["home_change"] != 0)
    rows = {c: a[keep] for c, a in rows.items()}
    props, quanta, imax, products = cs._quantities_of(store)
    want = cs._python_sums(rows, props, quanta, imax, products, raw["count"].shape)
    cs._assert_sums_equal(raw, want)


# ---------------------------------------------------------------------------
# Restart, parser message, the filter without Numba
# ---------------------------------------------------------------------------

def test_home_restart_round_trip(tmp_path, both_paths):
    # cut after step 4: home is above from the first leg; the second leg's decision
    # above (step 7) is returned only through the restored home
    sec = _exact_grid_section(_field(tmp_path), _item([HOME, SIDE]))
    lats = np.array([HAND, list(reversed(HAND))], dtype=np.float64).T
    st = np.full(lats.shape, _ALIVE, dtype=np.int8)
    if both_paths == "fast":
        lats = np.concatenate([lats, np.full((lats.shape[0], N_FAST - 2), PAD_LAT)], axis=1)
        st = np.full(lats.shape, _ALIVE, dtype=np.int8)
    n_steps = lats.shape[0] - 1
    cut = 5
    uncut, st_u, _ = _drive_leg(tmp_path, sec, lats, st, start=0, stop=n_steps, name="uncut")
    leg1, _, payload = _drive_leg(tmp_path, sec, lats, st, start=0, stop=cut, name="leg1")
    arr = payload["arrays"]["fe"]["home"]
    assert tuple(arr.dims) == ("particle", "entry", "level", "home_hold")
    assert arr.data.dtype == np.int8 and arr.data[0].tolist() == [[[1]]]
    restart = _restart_of(tmp_path, payload, lats, st, cut)
    leg2, st_2, _ = _drive_leg(tmp_path, sec, lats, st, start=cut, stop=n_steps, name="leg2",
                               restart=restart)
    merged = tmp_path / "merged_stats.zarr"
    concat_statistics([str(leg1), str(leg2)], str(merged), kind="legs")
    du, dm = _dense(uncut), _dense(merged)
    assert int(du["returned"].sum()) == 2
    for name in ("count", "returned", "failed", "unresolved", "from_start"):
        assert np.array_equal(dm[name], du[name]), name
    want, got = _rows(uncut), _rows(merged)
    assert list(got) == list(want)
    for c in want:
        assert np.array_equal(got[c], want[c], equal_nan=True), c
    assert np.array_equal(_home_state(st_u), _home_state(st_2))
    # a restart without the state is refused by name
    gone = dict(restart, arrays=dict(restart["arrays"], fe={
        k: v for k, v in restart["arrays"]["fe"].items() if k != "home"}))
    with pytest.raises(ValueError, match="the restart state has no 'home'"):
        _drive_leg(tmp_path, sec, lats, st, start=cut, stop=n_steps, name="gone",
                   restart=gone)
    bad = dict(restart, arrays=dict(restart["arrays"], fe=dict(
        restart["arrays"]["fe"], home=np.zeros((lats.shape[1], 1, 1, 2), dtype=np.int8))))
    with pytest.raises(ValueError, match=r"'home' has the shape"):
        _drive_leg(tmp_path, sec, lats, st, start=cut, stop=n_steps, name="bad", restart=bad)


def test_home_with_candidate_any_refused(tmp_path):
    raw = _exact_grid_section(_field(tmp_path), _item([dict(HOME, candidate="any")]))
    with pytest.raises(ValueError) as err:
        parse_statistics(raw, tmp_path)
    assert str(err.value) == (
        "statistics.items[0].holds[0]: hold home does not take candidate: any (it counts "
        "the decisions of hold: side); valid: hold: home with candidate: first")


def test_home_filter_without_numba_equals_the_compiled_filter(monkeypatch):
    if not fe_mod.HAS_NUMBA:
        pytest.skip("the comparison needs Numba")
    rng = np.random.default_rng(5)
    n, p, e, k = 400, 7, 2, 3
    home_index = np.array([0, -1, 1], dtype=np.int64)
    part = rng.integers(0, p, n)
    entry = rng.integers(0, e, n)
    level = rng.integers(0, k, n)
    hold = rng.integers(0, 3, n)
    direction = rng.integers(0, 2, n)
    start = rng.integers(0, 2, (p, e, k, 2)).astype(np.int8)
    for fwd in (True, False):
        h1 = start.copy()
        keep1 = fe_mod._home_filter(h1, home_index, part, entry, level, hold, direction, fwd)
        monkeypatch.setattr(fe_mod, "HAS_NUMBA", False)
        h2 = start.copy()
        keep2 = fe_mod._home_filter(h2, home_index, part, entry, level, hold, direction, fwd)
        monkeypatch.setattr(fe_mod, "HAS_NUMBA", True)
        assert np.array_equal(keep1, keep2) and np.array_equal(h1, h2)
        assert keep1[home_index[hold] < 0].all()
        assert 0 < int(keep1.sum()) < n
    # a sequential rule: two events of one key on one side keep only the first
    h = np.zeros((1, 1, 1, 1), dtype=np.int8)
    z = np.zeros(2, dtype=np.int64)
    keep = fe_mod._home_filter(h, np.array([0]), z, z, z, z, z, True)
    assert keep.tolist() == [True, False] and int(h[0, 0, 0, 0]) == 1
    monkeypatch.setattr(fe_mod, "HAS_NUMBA", False)
    with pytest.raises(AssertionError, match="unknown home"):
        fe_mod._home_filter(np.full((1, 1, 1, 1), -1, dtype=np.int8), np.array([0]),
                            z[:1], z[:1], z[:1], z[:1], z[:1], True)


# ---------------------------------------------------------------------------
# Outside bins of returned events; configured runs cut into shards, legs, jobs
# ---------------------------------------------------------------------------

def _two_layer_labels(tmp_path: Path) -> Path:
    """Labels on the exact 0.25-degree grid: layer 0 is label 1 everywhere,
    layer 1 is label 0 west of lon 4 and outside (-1) elsewhere."""
    import xarray as xr

    lo, hi, d = _EDGES
    edges = np.arange(lo, hi + 0.5 * d, d)
    centres = 0.5 * (edges[:-1] + edges[1:])
    xx, _yy = np.meshgrid(centres, centres)
    data = np.empty((2, centres.size, centres.size), dtype=np.int32)
    data[0] = 1
    data[1] = np.where(xx < 4.0, 0, -1)
    path = tmp_path / "labels.nc"
    xr.Dataset({"label": (("layer", "lat", "lon"), data)},
               coords={"lon": centres, "lat": centres}).to_netcdf(path)
    return path


def test_returned_outside_decoded_with_dims_and_units(tmp_path, both_paths):
    """Returned events whose label is outside a layer go to ``returned_outside``
    (and its weight twin) of that layer, with the dims and units of
    ``count_outside``."""
    fpath = _field(tmp_path)
    lpath = _two_layer_labels(tmp_path)
    item = _item([HOME, SIDE], by=("hold", "level", "direction", "label"), labels="zones",
                 weighted=True)
    sec = _exact_grid_section(fpath, item, weights={"quantum": 0.5, "units": "kg"},
                              labels={"zones": {"grid": "g", "file": str(lpath),
                                                "var": "label"}})
    store, _stats = _run(tmp_path / "run", sec, [HAND], both_paths, weights=[1.5])
    ds = open_statistics(str(store)).items["fe"]
    for name in ("returned", "returned_weight"):
        assert ds[name].dims == ("hold", "level", "direction", "layer", "label")
    for name in ("returned_outside", "returned_outside_weight", "count_outside"):
        assert ds[name].dims == ("layer",)
    for name in ("returned_weight", "returned_outside_weight"):
        assert ds[name].attrs.get("units") == "kg"
    # every event is at lon 5: inside layer 0 (label 1), outside layer 1
    ret = np.asarray(ds["returned"].values)
    assert int(ret[0, 0, 0, 0, 1]) == 1 and int(ret.sum()) == 1     # home: up, returned
    assert np.asarray(ds["returned_outside"].values).tolist() == [0, 1]
    assert np.allclose(ds["returned_outside_weight"].values, [0.0, 1.5])
    assert np.allclose(ds["returned_weight"].values, 1.5 * ret)
    # kept home decisions (2) and side decisions (3) are outside layer 1 as well
    assert np.asarray(ds["count_outside"].values).tolist() == [0, 5]
    cnt = np.asarray(ds["count"].values)
    assert np.array_equal(cnt[0, ..., 0, :] + ret[0, ..., 0, :], cnt[1, ..., 0, :])


def _home_configured(monkeypatch):
    """The configured case of ``tests/test_statistics_format2_chain.py`` with a
    two-entry field (``F`` and ``10 - F``), weights and two home holds on its
    ``field_events`` item, each the twin of a side hold (holds 0/2 and 1/3)."""
    import xarray as xr

    from tests import test_statistics_format2_chain as f2

    base_section = f2._section

    def section(*args, **kw):
        sec = base_section(*args, **kw)
        for item in sec["items"]:
            if item["type"] == "field_events":
                side = [dict(h) for h in item["holds"]]
                item["holds"] = ([dict(side[0], hold="home"), dict(side[1], hold="home")]
                                 + side)
                item["by"] = ["hold", "field", "level", "direction", "window"]
                item["weighted"] = True
        return sec

    def field_file(path: Path) -> Path:
        lon_c = (np.arange(f2.GRID_LON[0], f2.GRID_LON[1], f2.GRID_LON[2])
                 + 0.5 * f2.GRID_LON[2])
        lat_c = (np.arange(f2.GRID_LAT[0], f2.GRID_LAT[1], f2.GRID_LAT[2])
                 + 0.5 * f2.GRID_LAT[2])
        lon2d, lat2d = np.meshgrid(lon_c, lat_c)
        f0 = lat2d + 0.2 * np.sin(lon2d)
        xr.Dataset({"F": (("field", "lat", "lon"), np.stack([f0, 10.0 - f0]),
                          {"units": "m"})},
                   coords={"lat": ("lat", lat_c), "lon": ("lon", lon_c)}).to_netcdf(path)
        return path

    monkeypatch.setattr(f2, "_section", section)
    monkeypatch.setattr(f2, "_write_field_file", field_file)
    return f2


def _assert_home_twins(store: Path) -> int:
    """Each home hold plus its returned events equals its side twin, in count
    and weight; returns the number of returned events."""
    raw = cs._raw(store, "fronts")
    for home, side in ((0, 2), (1, 3)):
        assert np.array_equal(raw["count"][home] + raw["returned"][home], raw["count"][side])
        assert np.array_equal(raw["weight"][home] + raw["returned_weight"][home],
                              raw["weight"][side])
    return int(raw["returned"].sum())


@pytest.mark.chain
def test_home_hold_merges_over_shards_legs_and_jobs(tmp_path, monkeypatch):
    """A configured run with home holds equals its shards merged, its legs
    merged (the home state carried by the restart files) and its pulsed jobs
    merged."""
    import dataclasses

    from kelp.writers import load_restart
    from tests import _stats_chain as chain

    f2 = _home_configured(monkeypatch)
    cfg = f2._load(f2._make_case(tmp_path / "base"))
    whole = f2._run_cfg(f2._variant(cfg, tmp_path / "whole.nc"))
    assert _assert_home_twins(whole) > 0
    rows = _collect_rows(open_statistics(str(whole)), "fronts", "holds")
    assert [c for c in rows if c != "time"][-1] == "home_change"
    assert set(np.unique(rows["home_change"]).tolist()) == {-1, 0, 1}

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
    home = np.asarray(load_restart(str(out["restarts"][0]))["statistics"]["arrays"]
                      ["fronts"]["home"])
    assert home.dtype == np.int8 and home.shape[1:] == (2, 3, 2)   # entry, level, home hold
    assert {0, 1} <= set(np.unique(home).tolist())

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
    assert _assert_home_twins(combined) > 0
    f2.assert_content_equal(f2._merge([j1, j0], tmp_path / "m_jobs.zarr", "jobs"), combined,
                            particle_map=lambda job, p: np.where(job == 0, p, 2 * n_p + p),
                            label="jobs")
