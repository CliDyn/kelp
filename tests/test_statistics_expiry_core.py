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
