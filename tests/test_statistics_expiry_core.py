"""In-run statistics with ``time.max_age_days``: the expired status in the core items.

A particle released at step ``r`` with a maximum age of ``N`` steps moves in
the steps ``r ... r + N - 1``; it becomes EXPIRED (status 5) at the start of
step ``e = r + N``, with the pre and the post position of that step equal.
The tests drive a set by hand (``hand_set`` / ``hand_step`` of
``tests/_stats_synth.py`` and ``drive`` of ``tests/_stats_tracks.py``) with
statuses that follow this rule, so every expected number follows from the
item rules alone:

- ``snapshots``: an EXPIRED particle at an age goes to ``ended`` "expired"
  (``end_state`` index 2) and to the positions code 4;
- ``failures``: ``alive_to_expired`` and ``beached_to_expired`` follow the
  three transitions of a run without the key;
- ``counts`` and ``sums`` never count an EXPIRED particle;
- a crossing in a step whose post status is EXPIRED is counted, as one whose
  post status is BEACHED;
- the end record: ``end_status`` 3 "expired", ``end_n = g + 1``, the post
  position;
- the set's ``expiry`` flag (``time.max_age_days`` set) and the call's
  ``max_age_steps`` must agree.

Without the key every shape, coordinate and attribute is the one of a run
without it.
"""
from __future__ import annotations

import numpy as np
import pytest

import kelp.statistics.items  # noqa: F401  (registers the item types)
from kelp.core.config import (AppConfig, DataConfig, MeshConfig, NumericsConfig,
                              TimeConfig)
from kelp.core.particles import ParticleStatus, make_state
from kelp.statistics.read import open_statistics
from tests import _stats_synth as synth
from tests import _stats_tracks as tracks

ALIVE = int(ParticleStatus.ALIVE)
BEACHED = int(ParticleStatus.BEACHED)
OUTSIDE = int(ParticleStatus.OUTSIDE)
NOT_RELEASED = int(ParticleStatus.NOT_RELEASED)
EXPIRED = int(ParticleStatus.EXPIRED)

DT = 3600.0
GRIDS = {"g": {"lonlat": {"lon": [3, 7, 0.5], "lat": [3, 7, 0.5]}}}


def _snap_section(**kw):
    return {"grids": GRIDS,
            "items": [dict({"name": "s", "type": "snapshots", "by": ["cell"], "grid": "g",
                            "ages_days": [0.125]}, **kw)]}


def _numerics():
    return NumericsConfig(dt=DT, integrator="euler", temporal_interp=True)


def _dense(stats, name):
    return {k: (v.data, v.dims) for k, v in stats.item(name).commit().items()}


# ---------------------------------------------------------------------------
# snapshots
# ---------------------------------------------------------------------------

def test_snapshots_closure_with_expiry(tmp_path):
    """Age 3 steps (``ages_days`` 0.125), ``N = 2``, every particle released at 0:
    p0 stays ALIVE (no expiry in the hand-made statuses), p1 is EXPIRED at the
    end of step 2 (its retirement step ``e = 0 + 2``), p2 BEACHED from step 1.

    Red on the source without the expired end state (``ended`` keeps two
    entries; p1 matches no branch and leaves the row sum) and on the mutant
    that drops ``end[~counted & (s1 == EXPIRED)] = 2`` (``ended[0] == [1, 0,
    0]``; the row sum is 2)."""
    stats, init = synth.hand_set(tmp_path, _snap_section(per_particle=True),
                                 [4.1] * 3, [4.1] * 3, [0, 0, 0], max_age_steps=2)
    synth.hand_step(stats, init, 0, [ALIVE, ALIVE, ALIVE])
    synth.hand_step(stats, init, 1, [ALIVE, ALIVE, BEACHED])
    synth.hand_step(stats, init, 2, [ALIVE, EXPIRED, BEACHED])
    d = _dense(stats, "s")
    item = stats.item("s")
    assert d["ended"][1] == ("snapshot_age", "end_state")
    assert d["ended"][0].shape == (1, 3)
    assert d["ended"][0][0].tolist() == [1, 0, 1]
    assert item.coords()["end_state"].tolist() == ["beached", "outside", "expired"]
    row = int(d["count"][0].sum()) + int(d["outside"][0].sum()) + int(d["ended"][0].sum())
    assert row == 3
    pos = item.write_open_state()
    assert pos["state"].data[:, 0].tolist() == [1, 4, 2]
    assert item.attrs()["position_states"][-1] == "expired"
    assert item.attrs()["position_states"] == ["not_reached", "alive", "beached",
                                               "outside", "expired"]


def test_snapshots_at_the_max_age_count_the_particle(tmp_path):
    """``N = 3`` and the age 3 steps: the particle's state at age N is its
    ordinary ALIVE state at the end of its last step of motion (step 2); it
    becomes EXPIRED only at the start of step 3.  The snapshot counts it at
    its position, as a run without the key does."""
    stats, init = synth.hand_set(tmp_path, _snap_section(), [4.1], [4.1], [0],
                                 max_age_steps=3)
    for g in range(3):
        synth.hand_step(stats, init, g, [ALIVE])
    tracks.drive(stats, init, [([4.1], [4.1], [EXPIRED])], start_step=3)
    d = _dense(stats, "s")
    assert int(d["count"][0].sum()) == 1
    assert d["ended"][0].tolist() == [[0, 0, 0]]


def test_snapshots_without_the_key_keep_their_shapes(tmp_path):
    stats, init = synth.hand_set(tmp_path, _snap_section(per_particle=True),
                                 [4.1] * 2, [4.1] * 2, [0, 0])
    for g in range(3):
        synth.hand_step(stats, init, g, [ALIVE, BEACHED])
    d = _dense(stats, "s")
    item = stats.item("s")
    assert d["ended"][0].shape == (1, 2)
    assert d["ended"][0][0].tolist() == [1, 0]
    assert item.coords()["end_state"].tolist() == ["beached", "outside"]
    assert item.attrs()["position_states"] == ["not_reached", "alive", "beached", "outside"]
    assert stats.item("s").expiry is False


# ---------------------------------------------------------------------------
# failures
# ---------------------------------------------------------------------------

def test_failures_closure_with_expiry(tmp_path):
    """``N = 2``: p0 (released at 0) moves in steps 0, 1 and is ALIVE -> EXPIRED
    in step 2; p1 (released at 1) is ALIVE -> BEACHED in step 1 and BEACHED ->
    EXPIRED at the start of step 3 (``e = 1 + 2``).

    Red on the source without the two transitions (the transition dim keeps 3
    entries) and on the mutant that loops over ``TRANSITIONS`` alone in
    ``Failures.update`` (the totals ``[1, 0, 0, 0, 0]``)."""
    section = {"grids": GRIDS,
               "items": [{"name": "f", "type": "failures", "grid": "g", "by": ["cell"]}]}
    stats, init = synth.hand_set(tmp_path, section, [4.1, 4.6], [4.1, 4.6], [0, 1],
                                 max_age_steps=2)
    lon, lat = [4.1, 4.6], [4.1, 4.6]
    tracks.drive(stats, init, [
        (lon, lat, [ALIVE, NOT_RELEASED]),
        (lon, lat, [ALIVE, BEACHED]),
        (lon, lat, [EXPIRED, BEACHED]),
        (lon, lat, [EXPIRED, EXPIRED]),
    ])
    d = _dense(stats, "f")
    item = stats.item("f")
    names = item.coords()["transition"].tolist()
    assert names == ["alive_to_beached", "alive_to_outside", "beached_to_alive",
                     "alive_to_expired", "beached_to_expired"]
    count, dims = d["count"]
    assert dims[-1] == "transition"
    totals = count.reshape(-1, count.shape[-1]).sum(axis=0).tolist()
    assert totals == [1, 0, 0, 1, 1]
    t = dict(zip(names, totals))
    ended = (t["alive_to_beached"] + t["alive_to_outside"] + t["alive_to_expired"]
             - t["beached_to_alive"])
    assert ended == 2
    # final end states: beached = in - out, expired = both ways in
    assert t["alive_to_beached"] - t["beached_to_alive"] - t["beached_to_expired"] == 0
    assert t["alive_to_expired"] + t["beached_to_expired"] == 2


def test_failures_without_the_key_keep_three_transitions(tmp_path):
    section = {"grids": GRIDS,
               "items": [{"name": "f", "type": "failures", "grid": "g", "by": ["cell"]}]}
    stats, init = synth.hand_set(tmp_path, section, [4.1], [4.1], [0])
    tracks.drive(stats, init, [([4.1], [4.1], [BEACHED])])
    d = _dense(stats, "f")
    assert stats.item("f").coords()["transition"].tolist() == [
        "alive_to_beached", "alive_to_outside", "beached_to_alive"]
    assert d["count"][0].shape[-1] == 3
    assert d["count"][0].reshape(-1, 3).sum(axis=0).tolist() == [1, 0, 0]


# ---------------------------------------------------------------------------
# counts and sums
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("status", ["alive", "alive_and_beached"])
def test_counts_and_sums_exclude_expired(tmp_path, status):
    """3 particles, ``N = 3``, 6 steps: each moves in steps 0, 1, 2 and is
    EXPIRED from the start of step 3.  ``counts`` (either ``status``) and the
    sample count ``n`` of a ``sums`` item of ``age`` add 3 x 3 = 9.

    The expired status needs no new code here; red on the mutant that keeps
    ``s1 == EXPIRED`` in ``Counts.update`` (18)."""
    section = {"grids": GRIDS, "items": [
        {"name": "c", "type": "counts", "grid": "g", "by": ["cell"], "status": status},
        {"name": "m", "type": "sums", "grid": "g", "by": ["cell"], "quantities": ["age"]},
    ]}
    stats, init = synth.hand_set(tmp_path, section, [4.1, 4.6, 5.1], [4.1] * 3, [0, 0, 0],
                                 max_age_steps=3)
    for g in range(6):
        synth.hand_step(stats, init, g, [ALIVE] * 3 if g < 3 else [EXPIRED] * 3)
    assert int(_dense(stats, "c")["count"][0].sum()) == 9
    assert int(_dense(stats, "m")["n"][0].sum()) == 9


# ---------------------------------------------------------------------------
# crossings
# ---------------------------------------------------------------------------

def test_crossing_in_the_expiry_step_counts(tmp_path):
    """A step whose pre status is ALIVE and whose post status is EXPIRED is
    eligible like one that ends BEACHED: the crossing of the meridian 4.5 E
    between 4.1 and 4.9 E counts.  (A run moves no particle in its expiry
    step, so this pins the predicate alone.)

    Red on the base ``_crossing_eligible`` (post status ALIVE or BEACHED
    only: count 0)."""
    section = {"items": [{"name": "sec", "type": "crossings", "by": ["line"],
                          "lines": {"inline": [{"name": "m",
                                                "coords": [[4.5, 3.0], [4.5, 7.0]]}]}}]}
    stats, init = synth.hand_set(tmp_path, section, [4.1], [5.0], [0], max_age_steps=1)
    tracks.drive(stats, init, [([4.1], [5.0], [ALIVE]), ([4.9], [5.0], [EXPIRED])])
    assert int(_dense(stats, "sec")["count"][0].sum()) == 1


# ---------------------------------------------------------------------------
# end record
# ---------------------------------------------------------------------------

def test_end_record_expired(tmp_path):
    """``N = 2``: p0 (released at 0) ALIVE -> EXPIRED in step 2 records
    ``end_n = 3``, ``end_status = 3`` and the post position; p1 (released at
    1) BEACHED in step 1, EXPIRED in step 3: ``end_n = 4``, ``end_status = 3``
    replaces the beached end.

    Red on the source without the expired end (``end_status`` stays 0 and 1)."""
    section = {"grids": GRIDS, "end_record": True,
               "items": [{"name": "c", "type": "counts", "grid": "g", "by": ["cell"]}]}
    store = tmp_path / "end.zarr"
    stats, init = synth.hand_set(tmp_path, section, [4.1, 4.6], [4.1, 4.6], [0, 1],
                                 max_age_steps=2, output_path=str(store))
    tracks.drive(stats, init, [
        ([4.2, 4.6], [4.2, 4.6], [ALIVE, NOT_RELEASED]),
        ([4.3, 4.7], [4.3, 4.7], [ALIVE, BEACHED]),
        ([4.3, 4.7], [4.3, 4.7], [EXPIRED, BEACHED]),
        ([4.3, 4.7], [4.3, 4.7], [EXPIRED, EXPIRED]),
    ])
    stats.commit(3)
    res = open_statistics(str(store))
    t = res.table("_set")
    assert t["end_n"].values.tolist() == [3, 4]
    assert t["end_status"].values.tolist() == [3, 3]
    assert t["end_lon"].values.tolist() == [4.3, 4.7]
    assert t["end_lat"].values.tolist() == [4.3, 4.7]
    assert res.attrs["end_status_codes"] == ["none", "beached", "outside", "expired"]


def test_end_record_codes_without_the_key(tmp_path):
    section = {"grids": GRIDS, "end_record": True,
               "items": [{"name": "c", "type": "counts", "grid": "g", "by": ["cell"]}]}
    store = tmp_path / "end.zarr"
    stats, init = synth.hand_set(tmp_path, section, [4.1], [4.1], [0],
                                 output_path=str(store))
    synth.hand_step(stats, init, 0, [ALIVE])
    stats.commit(0)
    assert open_statistics(str(store)).attrs["end_status_codes"] == [
        "none", "beached", "outside"]


# ---------------------------------------------------------------------------
# the set's flag against the call
# ---------------------------------------------------------------------------

def _built(tmp_path, section, *, max_age_days=None, n=1):
    case = synth.case_2d(n_time=4)
    numerics = _numerics()
    kw = {} if max_age_days is None else {"time": TimeConfig(max_age_days=max_age_days)}
    stats = synth.stats_for(section, case, tmp_path, n_particles=n, planned_steps=10,
                            numerics=numerics, **kw)
    init = make_state(np.full(n, 4.1), np.full(n, 4.1))
    return stats, case, numerics, init


def _begin(stats, case, numerics, init, max_age_steps):
    stats.begin(mesh=case.mesh, state=init, mode=case.mode, numerics=numerics, t_g0=0.0,
                on_axis=True, epoch=None, dt=DT, direction=1, start_step_i=0, n_steps=10,
                particle_offset=0, realization_id=0, max_age_steps=max_age_steps)


def test_begin_refuses_mismatch(tmp_path):
    """Red on the source without the check (``begin`` takes no
    ``max_age_steps``, or accepts any value)."""
    stats, case, numerics, init = _built(tmp_path, _snap_section(),
                                         max_age_days=3 * DT / 86400.0)
    assert stats.expiry is True
    assert stats.item("s").expiry is True
    with pytest.raises(RuntimeError, match="max_age"):
        _begin(stats, case, numerics, init, None)
    stats, case, numerics, init = _built(tmp_path, _snap_section())
    assert stats.expiry is False
    with pytest.raises(RuntimeError, match="max_age"):
        _begin(stats, case, numerics, init, 3)


def test_plan_shapes_with_expiry(tmp_path):
    """``ended`` of a snapshots item has 3 ``end_state`` entries with the key
    and 2 without, in the shapes the set computes at ``begin`` and in ``kelp
    info`` (``info_lines`` builds the item with ``expiry`` set from
    ``time.max_age_days``: its byte total is that of the set's shapes).

    Red on the mutant that leaves ``item.expiry`` unset in ``info_lines``
    (the bytes of the line with the key are those of two entries)."""
    from kelp.statistics.config import format_bytes, info_lines, parse_statistics

    case = synth.case_2d(n_time=12)
    totals = {}
    for key, days in (("with", 3 * DT / 86400.0), ("without", None)):
        stats, case_, numerics, init = _built(tmp_path, _snap_section(), max_age_days=days)
        _begin(stats, case_, numerics, init, None if days is None else 3)
        shapes = stats.plan.shapes["s"]
        assert shapes["ended"][1] == ((1, 3) if days is not None else (1, 2))
        nbytes = sum(8 * int(np.prod(s)) for _d, s in shapes.values())
        cfg = AppConfig(mode=case.mode, numerics=numerics, mesh=MeshConfig(type="fesom2"),
                        time=TimeConfig(start_time_idx=0, n_steps=6, max_age_days=days),
                        data=DataConfig(output_path=str(tmp_path / "traj.nc")),
                        statistics=parse_statistics(_snap_section(), tmp_path))
        (line,) = [ln for ln in info_lines(cfg, case.ds) if "s (snapshots" in ln]
        assert f", {format_bytes(nbytes)}" in line, (line, nbytes)
        totals[key] = nbytes
    assert totals["with"] - totals["without"] == 8


# ---------------------------------------------------------------------------
# secondary rules: by keys, weights, status alive_and_beached, track_reason,
# resuspension before the expiry
# ---------------------------------------------------------------------------

def _groups_by_particle(path, groups):
    import xarray as xr

    n = len(groups)
    xr.Dataset({"particle": (("particle",), np.arange(n, dtype=np.int64)),
                "grp": (("particle",), np.asarray(groups, dtype=np.int32))},
               attrs={"group_values": sorted(set(groups))}).to_netcdf(path)
    return path


def _sum_but(da, keep):
    return da.sum([d for d in da.dims if d not in keep])


@pytest.mark.filterwarnings("ignore:statistics.groups:RuntimeWarning")
def test_secondary_rules_with_expiry(tmp_path):
    """``N = 3`` steps, 6 particles on a 2-D case with failure reasons
    tracked, release-time cohorts, groups, hash classes and weights ``1 ...
    6`` at quantum 0.5 (``q = 2 ... 12``); the statuses follow the rule
    through ``expire_aged`` at the start of every step:

    - p0 (r = 0) moves in steps 0, 1, 2, EXPIRED at the start of step 3;
    - p1 (r = 0) BEACHED in step 2 (its last step of motion), EXPIRED in 3;
    - p2 (r = 0) OUTSIDE (reason 2) in step 2, never expires;
    - p3 (r = 0) BEACHED in step 1, resuspended in step 2, EXPIRED in 3;
    - p4 (r = 1) moves in steps 1, 2, 3, EXPIRED at the start of step 4;
    - p5 (r = 0) BEACHED from its release, EXPIRED in step 3.

    Snapshots at ages N = 3 and N + 1 = 4 steps: at age N every particle is
    in its ordinary state (``ended`` beached 2, outside 1, expired 0; with
    ``status: alive_and_beached`` the beached ones are counted), at age
    N + 1 five are ended "expired" in both items; the weights of ``ended``
    follow; every row closes on the 6 particles.  ``failures`` (weighted, by
    reason): ``[2, 1, 1, 3, 2]`` particles, ``[6, 3, 4, 10, 8]`` kg, the
    expired transitions at reason 0.  The end record keeps p3's
    resuspension and ends p1 and p5 (BEACHED -> EXPIRED) as expired."""
    import dataclasses

    from kelp.core.particles import FailureReason
    from kelp.core.release import expire_aged

    case = synth.case_2d(n_time=8)
    mode = dataclasses.replace(case.mode, track_failure_reason=True)
    case = dataclasses.replace(case, mode=mode)
    numerics = _numerics()
    age_days = [3 * DT / 86400.0, 4 * DT / 86400.0]
    section = {
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 1.0], "lat": [3.0, 7.0, 1.0]}}},
        "cohorts": {"by": ["release_time"], "release_time": {"bins_days": DT / 86400.0}},
        "groups": {"file": str(_groups_by_particle(tmp_path / "groups.nc",
                                                   [10, 10, 10, 20, 20, 20])),
                   "var": "grp"},
        "classes": {"count": 2, "seed": 7},
        "weights": {"quantum": 0.5, "units": "kg"},
        "end_record": True,
        "items": [
            {"name": "fail", "type": "failures", "grid": "g", "by": ["cell"],
             "weighted": True},
            {"name": "snap", "type": "snapshots", "grid": "g",
             "by": ["cell", "cohort", "group", "class"], "ages_days": age_days,
             "per_particle": True, "weighted": True},
            {"name": "snap_ab", "type": "snapshots", "grid": "g",
             "by": ["cell", "cohort", "group", "class"], "ages_days": age_days,
             "status": "alive_and_beached"},
        ],
    }
    rs = np.array([0, 0, 0, 0, 1, 0], dtype=np.int32)
    init = make_state(np.full(6, 4.1), np.full(6, 4.1)).replace(
        release_step=rs,
        status=np.array([ALIVE, ALIVE, ALIVE, ALIVE, NOT_RELEASED, BEACHED], dtype=np.int8),
        failure_reason=np.zeros(6, dtype=np.int8))
    store = tmp_path / "sec.zarr"
    stats = synth.stats_for(section, case, tmp_path, n_particles=6, planned_steps=6,
                            numerics=numerics, time=TimeConfig(max_age_days=3 * DT / 86400.0),
                            particle_weights=np.arange(1.0, 7.0), output_path=str(store))
    stats.begin(mesh=case.mesh, state=init, mode=mode, numerics=numerics, t_g0=0.0,
                on_axis=True, epoch=None, dt=DT, direction=1, start_step_i=0, n_steps=6,
                particle_offset=0, realization_id=0, max_age_steps=3)
    state = init
    for g in range(6):
        s = state.status.copy()
        s[(s == NOT_RELEASED) & (rs <= g)] = ALIVE
        prev = state.replace(status=s)
        state = expire_aged(prev, g, 3, include_beached=True)
        lon, st, fr = state.lon.copy(), state.status.copy(), state.failure_reason.copy()
        for p in (0, 1, 2, 4):
            if st[p] == ALIVE:
                lon[p] = 4.2 + 0.2 * g
        if g == 2 and st[1] == ALIVE:
            st[1] = BEACHED
        if g == 2 and st[2] == ALIVE:
            st[2] = OUTSIDE
            fr[2] = int(FailureReason.OUT_OF_BOUNDS)
        if g == 1 and st[3] == ALIVE:
            st[3] = BEACHED
        elif g == 2 and st[3] == BEACHED:
            st[3] = ALIVE
            lon[3] = 4.4
        state = state.replace(lon=lon, status=st, failure_reason=fr)
        stats.update(prev, state, g)
    stats.commit(5)
    res = open_statistics(str(store))

    f = res.items["fail"]
    assert f.coords["transition"].values.tolist() == [
        "alive_to_beached", "alive_to_outside", "beached_to_alive",
        "alive_to_expired", "beached_to_expired"]
    assert _sum_but(f["count"], ("transition",)).values.tolist() == [2, 1, 1, 3, 2]
    assert _sum_but(f["weight"], ("transition",)).values.tolist() == [6.0, 3.0, 4.0, 10.0, 8.0]
    by_reason = _sum_but(f["count"], ("transition", "reason")).transpose("transition", "reason")
    assert int(by_reason[1, 2]) == 1
    assert int(by_reason[3, 0]) == 3 and int(by_reason[4, 0]) == 2

    for name, ended_n in (("snap", [2, 1, 0]), ("snap_ab", [0, 1, 0])):
        sn = res.items[name]
        assert sn.coords["end_state"].values.tolist() == ["beached", "outside", "expired"]
        ended = _sum_but(sn["ended"], ("snapshot_age", "end_state")).transpose(
            "snapshot_age", "end_state")
        assert ended.values.tolist() == [ended_n, [0, 1, 5]], name
        rows = (_sum_but(sn["count"], ("snapshot_age",)) + _sum_but(sn["outside"], ("snapshot_age",))
                + _sum_but(sn["ended"], ("snapshot_age",)))
        assert rows.values.tolist() == [6, 6], name
    sn = res.items["snap"]
    ew = _sum_but(sn["ended_weight"], ("snapshot_age", "end_state")).transpose(
        "snapshot_age", "end_state")
    assert ew.values.tolist() == [[8.0, 3.0, 0.0], [0.0, 3.0, 18.0]]
    assert sn.attrs["position_states"] == ["not_reached", "alive", "beached", "outside",
                                           "expired"]
    pt = res.table("snap")
    assert pt["state"].values[:, 0].tolist() == [1, 2, 3, 1, 1, 2]
    assert pt["state"].values[:, 1].tolist() == [4, 4, 3, 4, 4, 4]

    t = res.table("_set")
    assert res.attrs["end_status_codes"] == ["none", "beached", "outside", "expired"]
    assert t["end_n"].values.tolist() == [4, 4, 3, 4, 5, 4]
    assert t["end_status"].values.tolist() == [3, 3, 2, 3, 3, 3]
    assert t["end_reason"].values.tolist() == [0, 0, 2, 0, 0, 0]
    assert t["resuspensions"].values.tolist() == [0, 0, 0, 1, 0, 0]
    assert t["end_lon"].values.tolist()[0] == pytest.approx(4.6)


# ---------------------------------------------------------------------------
# begin refusal, legs, shards, jobs
# ---------------------------------------------------------------------------

_MERGE_SECTION = {
    "grids": GRIDS, "end_record": True,
    "items": [
        {"name": "f", "type": "failures", "grid": "g", "by": ["cell"]},
        {"name": "s", "type": "snapshots", "grid": "g", "by": ["cell"],
         "ages_days": [2 * DT / 86400.0, 3 * DT / 86400.0], "per_particle": True},
    ],
}


def test_begin_refusal_leaves_no_store_and_keeps_the_restart(tmp_path):
    """A set built with ``time.max_age_days`` and begun without
    ``max_age_steps`` refuses before it creates the store or removes the
    restart file."""
    case = synth.case_2d(n_time=8)
    numerics = _numerics()
    store = tmp_path / "never.zarr"
    restart = tmp_path / "restart.nc"
    restart.write_text("keep")
    stats = synth.stats_for(_MERGE_SECTION, case, tmp_path, n_particles=2, planned_steps=6,
                            numerics=numerics, time=TimeConfig(max_age_days=2 * DT / 86400.0),
                            output_path=str(store))
    with pytest.raises(RuntimeError, match="max_age"):
        stats.begin(mesh=case.mesh, state=make_state(np.array([4.1, 4.2]), np.array([4.1, 4.2])),
                    mode=case.mode, numerics=numerics, t_g0=0.0, on_axis=True, epoch=None,
                    dt=DT, direction=1, start_step_i=0, n_steps=6, particle_offset=0,
                    realization_id=0, restart_path=str(restart), max_age_steps=None)
    assert not store.exists()
    assert restart.read_text() == "keep"


def _preflight_begin(stats, case, numerics, state, *, start, n_steps, max_age_steps):
    stats.preflight(state=state, mesh=case.mesh, mode=case.mode, numerics=numerics, ds=case.ds,
                    sim_time_start=None, start_time_idx=start, file_times=case.file_times,
                    n_time_total=8, on_exhausted="stop", temporal_interp=True, dt=DT,
                    direction=1, start_step_i=start, n_steps=n_steps, particle_offset=0,
                    realization_id=0)
    stats.begin(mesh=case.mesh, state=state, mode=case.mode, numerics=numerics,
                t_g0=float(case.file_times[0]), on_axis=True, epoch=None, dt=DT, direction=1,
                start_step_i=start, n_steps=n_steps, particle_offset=0, realization_id=0,
                max_age_steps=max_age_steps)


def test_legs_with_expiry_and_refused_resume(tmp_path):
    """Two legs of 3 steps, ``N = 2``: p0 moves in steps 0, 1, p1 BEACHED in
    step 1; both EXPIRED from step 2.  The merged legs carry the expired
    end, positions code 4, ``ended`` expired 2 at age 3 and the transitions
    ``alive_to_expired`` / ``beached_to_expired``; a second leg without the
    key or with another maximum age is refused at its preflight."""
    from kelp.statistics.merge import concat_statistics

    case = synth.case_2d(n_time=8)
    numerics = _numerics()
    time2 = TimeConfig(max_age_days=2 * DT / 86400.0)
    init = make_state(np.array([4.1, 4.2]), np.array([4.1, 4.2]))
    store1 = tmp_path / "leg1.zarr"
    st1 = synth.stats_for(_MERGE_SECTION, case, tmp_path, n_particles=2, planned_steps=6,
                          numerics=numerics, time=time2, output_path=str(store1))
    _preflight_begin(st1, case, numerics, init, start=0, n_steps=3, max_age_steps=2)
    tracks.drive(st1, init, [
        ([4.1, 4.2], [4.1, 4.2], [ALIVE, ALIVE]),
        ([4.2, 4.3], [4.1, 4.2], [ALIVE, BEACHED]),
        ([4.2, 4.3], [4.1, 4.2], [EXPIRED, EXPIRED]),
    ])
    payload = st1.commit(2)
    restart = {"meta": payload["meta"],
               "arrays": {grp: {k: v.data for k, v in arrs.items()}
                          for grp, arrs in payload["arrays"].items()}}
    at3 = init.replace(lon=np.array([4.2, 4.3]),
                       status=np.array([EXPIRED, EXPIRED], dtype=np.int8))

    for name, kw in (("nokey", {}), ("other", {"time": TimeConfig(max_age_days=3 * DT / 86400.0)})):
        bad = synth.stats_for(_MERGE_SECTION, case, tmp_path, n_particles=2, planned_steps=6,
                              numerics=numerics, restart=restart, start_step_i=3,
                              output_path=str(tmp_path / f"leg2_{name}.zarr"), **kw)
        with pytest.raises(ValueError, match="max_age_days"):
            _preflight_begin(bad, case, numerics, at3, start=3, n_steps=3,
                             max_age_steps=None if not kw else 3)
        assert not (tmp_path / f"leg2_{name}.zarr").exists()

    store2 = tmp_path / "leg2.zarr"
    st2 = synth.stats_for(_MERGE_SECTION, case, tmp_path, n_particles=2, planned_steps=6,
                          numerics=numerics, time=time2, restart=restart, start_step_i=3,
                          output_path=str(store2))
    _preflight_begin(st2, case, numerics, at3, start=3, n_steps=3, max_age_steps=2)
    tracks.drive(st2, at3, [([4.2, 4.3], [4.1, 4.2], [EXPIRED, EXPIRED])] * 3, start_step=3)
    st2.commit(5)

    merged = tmp_path / "legs.zarr"
    concat_statistics([str(store1), str(store2)], str(merged), kind="legs")
    m = open_statistics(str(merged))
    assert m.attrs["end_status_codes"] == ["none", "beached", "outside", "expired"]
    assert m.table("_set")["end_status"].values.tolist() == [3, 3]
    assert m.table("_set")["end_n"].values.tolist() == [3, 3]
    assert m.table("s")["state"].values.tolist() == [[1, 4], [2, 4]]
    assert m.items["s"]["ended"].values.tolist() == [[1, 0, 0], [0, 0, 2]]
    assert m.items["f"]["count"].sum(dim="cell").values.tolist() == [1, 0, 0, 1, 1]


def _one_particle_store(tmp_path, name, *, max_age_steps, offset=0, job=0, t_g0=0.0,
                        data=None):
    """One particle, 4 steps from 4.1 E: with ``max_age_steps = N`` it moves
    in steps 0 .. N - 1 (0.1 degree a step) and is EXPIRED from step ``N``
    (``N = 2``: from step 2, ``N = 3``: in step 3); without the key it moves
    on."""
    case = synth.case_2d(n_time=10)
    numerics = _numerics()
    section = dict(_MERGE_SECTION, job=job, headroom={"particles": 10, "steps": 20})
    kw, bkw = {}, {}
    if data is not None:
        kw["data"] = data
    if max_age_steps is not None:
        kw["time"] = TimeConfig(max_age_days=max_age_steps * DT / 86400.0)
        bkw["max_age_steps"] = max_age_steps
    path = tmp_path / f"{name}.zarr"
    init = make_state(np.array([4.1]), np.array([4.1]))
    stats = synth.stats_for(section, case, tmp_path, n_particles=1, planned_steps=4,
                            numerics=numerics, particle_offset=offset, output_path=str(path),
                            **kw)
    stats.begin(mesh=case.mesh, state=init, mode=case.mode, numerics=numerics, t_g0=t_g0,
                on_axis=True, epoch=("seconds since 2001-01-01 00:00:00", "proleptic_gregorian"),
                dt=DT, direction=1, start_step_i=0, n_steps=4, particle_offset=offset,
                realization_id=0, **bkw)
    if max_age_steps is not None:
        last = 4.1 + 0.1 * max_age_steps
        track = [([4.2 + 0.1 * k], [4.1], [ALIVE]) if k < max_age_steps
                 else ([last], [4.1], [EXPIRED]) for k in range(4)]
    else:
        track = [([4.2 + 0.1 * k], [4.1], [ALIVE]) for k in range(4)]
    tracks.drive(stats, init, track)
    stats.commit(3)
    return path


def _check_expired_merge(m):
    assert m.attrs["end_status_codes"] == ["none", "beached", "outside", "expired"]
    assert m.table("_set")["end_status"].values.tolist() == [3, 3]
    assert m.items["s"]["ended"].values.tolist() == [[0, 0, 0], [0, 0, 2]]
    assert m.items["f"]["count"].sum(dim="cell").values.tolist() == [0, 0, 0, 2, 0]


def test_shards_with_expiry_and_refused_mixed_merge(tmp_path):
    from kelp.statistics.merge import concat_statistics

    sdir = tmp_path / "seeds"
    sdir.mkdir()
    np.savez(sdir / "shards_meta.npz", first_offset=0, n_total=2,
             offsets=np.array([0, 1], dtype=np.int64), counts=np.array([1, 1], dtype=np.int64))
    files = []
    for k in range(2):
        f = sdir / f"s{k}.dat"
        f.write_text(f"# kelp particle_offset {k}\n4.1 4.1\n")
        files.append(DataConfig(inicloud=str(f)))
    sh0 = _one_particle_store(tmp_path, "sh0", max_age_steps=2, offset=0, data=files[0])
    sh1 = _one_particle_store(tmp_path, "sh1", max_age_steps=2, offset=1, data=files[1])
    sh1_no = _one_particle_store(tmp_path, "sh1_no", max_age_steps=None, offset=1, data=files[1])

    merged = tmp_path / "shards.zarr"
    concat_statistics([str(sh0), str(sh1)], str(merged), kind="shards", expected_particles=2)
    _check_expired_merge(open_statistics(str(merged)))

    bad = tmp_path / "shards_bad.zarr"
    with pytest.raises(ValueError, match="max_age_days"):
        concat_statistics([str(sh0), str(sh1_no)], str(bad), kind="shards", expected_particles=2)
    assert not bad.exists()


def test_jobs_with_expiry_and_refused_mixed_merge(tmp_path):
    """Job 1 starts 2 steps after job 0: its ``end_n`` is rebased from 3 to 5.
    A job with another maximum age merges (every input sets the key): its
    particle, retired at step 3 of its own run, keeps ``end_status`` 3 and
    has ``end_n`` 4 rebased to 6, and it is still alive at the snapshot age
    of 3 steps.  A job without the key is refused."""
    from kelp.statistics.merge import concat_statistics

    j0 = _one_particle_store(tmp_path, "j0", max_age_steps=2, job=0)
    j1 = _one_particle_store(tmp_path, "j1", max_age_steps=2, job=1, t_g0=2 * DT)
    merged = tmp_path / "jobs.zarr"
    concat_statistics([str(j0), str(j1)], str(merged), kind="jobs")
    m = open_statistics(str(merged))
    _check_expired_merge(m)
    assert m.table("_set")["end_n"].values.tolist() == [3, 5]

    other = _one_particle_store(tmp_path, "j1_other", max_age_steps=3, job=1, t_g0=2 * DT)
    assert open_statistics(str(other)).table("_set")["end_n"].values.tolist() == [4]
    mixed = tmp_path / "jobs_other.zarr"
    concat_statistics([str(j0), str(other)], str(mixed), kind="jobs")
    mo = open_statistics(str(mixed))
    assert mo.attrs["end_status_codes"] == ["none", "beached", "outside", "expired"]
    assert mo.table("_set")["end_status"].values.tolist() == [3, 3]
    assert mo.table("_set")["end_n"].values.tolist() == [3, 6]
    assert mo.items["s"]["ended"].values.tolist() == [[0, 0, 0], [0, 0, 1]]
    assert mo.items["f"]["count"].sum(dim="cell").values.tolist() == [0, 0, 0, 2, 0]

    none = _one_particle_store(tmp_path, "j1_none", max_age_steps=None, job=1, t_g0=2 * DT)
    bad = tmp_path / "jobs_bad_none.zarr"
    with pytest.raises(ValueError, match="max_age_days"):
        concat_statistics([str(j0), str(none)], str(bad), kind="jobs")
    assert not bad.exists()
