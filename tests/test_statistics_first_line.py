"""In-run statistics: the first line reached of a ``crossings`` item (``first_of_set``).

With ``first_of_set: true`` a ``crossings`` item keeps, per particle, the
first crossing of any of its lines that it keeps (inside the line's depth
range): the line, the step, the fraction and the direction in physical time
(``first_hit_line``, ``first_hit_g``, ``first_hit_frac``,
``first_hit_direction``; ``-1``, ``-1``, NaN, ``-1`` while there is none).
The hit is binned once, with the keys of that crossing, into the dense array
``first_hit`` (dims of ``count``), or into ``first_hit_outside`` when a key
is ``-1``; a weighted item adds the particle's weight to the twins.  The
state goes through restarts and legs; a jobs merge rebases ``first_hit_g``
where it is ``>= 0``.  An item without the key is the item it always was.

The tests drive sets by hand (``begin`` and ``update`` with hand-made
states) on inline lines, and run ``case_2d`` (``u = 0.3`` m/s east, about
0.0097 degrees of longitude per hourly step) where the run matters.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

import kelp.statistics.items  # noqa: F401  (registers the item types)
from kelp.core.config import NumericsConfig
from kelp.core.particles import ParticleStatus, make_state
from kelp.statistics import lines as L
from tests import _stats_chain as chain
from tests import _stats_synth as synth

ALIVE = int(ParticleStatus.ALIVE)
NOT_RELEASED = int(ParticleStatus.NOT_RELEASED)

#: The first-hit columns of the table and their values while there is no hit.
FIRST_HIT = {"first_hit_line": (np.int32, -1), "first_hit_g": (np.int64, -1),
             "first_hit_frac": (np.float64, np.nan), "first_hit_direction": (np.int8, -1)}
#: The per-particle summary of ``per_particle: true``, in its order.
SUMMARY = ["count", "net", "first_g", "first_frac", "first_direction", "first_segment",
           "last_g", "last_frac", "last_direction", "last_segment"]
ORDER = "the run's order of steps; within a step by frac, then piece"


def _euler(**kw):
    return NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True, **kw)


def _numerics_3d(**kw):
    return NumericsConfig(dt=1800.0, integrator="euler", uv_interp="barycentric",
                          w_interp="barycentric", temporal_interp=True, **kw)


def _parallel(name, lat, lon0=4.5, lon1=5.5, **kw):
    """An eastward line at ``lat``: its + side (on its left) is the north."""
    return {"name": name, "coords": [[lon0, lat], [lon1, lat]], **kw}


def _meridian(name, lon, lat0=3.0, lat1=7.0, **kw):
    """A northward line at ``lon``: its + side (on its left) is the west."""
    return {"name": name, "coords": [[lon, lat0], [lon, lat1]], **kw}


def _item(name, by, lines, **kw):
    return {"name": name, "type": "crossings", "by": by, "lines": {"inline": lines}, **kw}


def _state(lon, lat, z=None, **kw):
    st = make_state(np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64),
                    None if z is None else np.asarray(z, dtype=np.float64))
    return st.replace(**kw) if kw else st


def _hand(tmp_path, section, n, *, n_steps=10, case=None, numerics=None, direction=1,
          state=None, **kw):
    """A set begun by hand at global step 0 (record clock origin 0)."""
    case = synth.case_2d(n_time=4) if case is None else case
    numerics = _euler() if numerics is None else numerics
    stats = synth.stats_for(section, case, tmp_path, n_particles=n, planned_steps=n_steps,
                            numerics=numerics, **kw)
    st = _state(np.full(n, 5.0), np.full(n, 5.0)) if state is None else state
    stats.begin(mesh=case.mesh, state=st, mode=case.mode, numerics=numerics, t_g0=0.0,
                on_axis=True, epoch=None, dt=float(numerics.dt), direction=direction,
                start_step_i=0, n_steps=n_steps, particle_offset=0, realization_id=0)
    return stats


def _dense(stats, name):
    return {k: v.data for k, v in stats.item(name).commit().items()}


def _table(stats, name):
    return {k: v.data for k, v in stats.item(name).write_open_state().items()}


def _assert_none(t, rows):
    """The first-hit columns of ``rows`` hold the values of "no hit"."""
    for col, (dtype, fill) in FIRST_HIT.items():
        assert t[col].dtype == dtype, col
        v = t[col][rows]
        assert (np.all(np.isnan(v)) if np.isnan(fill) else np.all(v == fill)), col


# ---------------------------------------------------------------------------
# The counting rule
# ---------------------------------------------------------------------------

def test_two_lines_crossed_in_one_step_count_the_first_only(tmp_path):
    section = {"items": [_item("x", ["line"], [_parallel("s", 5.2), _parallel("n", 5.4)],
                               first_of_set=True)]}
    stats = _hand(tmp_path, section, 1)
    a = _state([5.0], [5.1])
    b = a.replace(lat=np.array([5.5]))
    stats.update(a, b, 0)
    d, t = _dense(stats, "x"), _table(stats, "x")
    assert d["count"].tolist() == [1, 1]                    # both crossings counted
    assert d["first_hit"].tolist() == [1, 0]                # the particle once, at its first
    assert int(d["first_hit_outside"]) == 0
    assert t["first_hit_line"].tolist() == [0] and t["first_hit_g"].tolist() == [0]
    assert t["first_hit_frac"][0] == pytest.approx(0.25, abs=1e-12)
    assert t["first_hit_direction"].tolist() == [0]         # - side (south) to + side
    for col, (dtype, _fill) in FIRST_HIT.items():
        assert stats.item("x").state_out()[col].dims == ("particle",), col
        assert t[col].dtype == dtype and t[col].shape == (1,), col


def test_equal_fracs_take_the_lower_piece(tmp_path):
    # two lines on one place, in opposite vertex orders: the step meets both at the
    # same frac, and the piece of the first line is the event with ordinal 0
    first = _parallel("first", 5.3, 5.5, 4.5)               # westward: + side is the south
    second = _parallel("second", 5.3)                       # eastward: + side is the north
    section = {"items": [_item("x", ["line"], [first, second], first_of_set=True,
                               log=True)]}
    stats = _hand(tmp_path, section, 1)
    a = _state([5.0], [5.1])
    b = a.replace(lat=np.array([5.5]))
    ls = stats.inputs.line_sets["x"]
    ev = L.find_crossings(ls, a.lon, a.lat, a.z, b.lon, b.lat, b.z, np.ones(1, dtype=bool))
    assert ev.frac.size == 2 and ev.frac[0] == ev.frac[1]
    assert ls.piece_line[ev.piece].tolist() == [0, 1] and ev.ordinal.tolist() == [0, 1]
    stats.update(a, b, 0)
    t = _table(stats, "x")
    assert t["first_hit_line"].tolist() == [0]
    assert t["first_hit_direction"].tolist() == [1]         # + side to - side of ``first``
    assert _dense(stats, "x")["first_hit"].tolist() == [1, 0]
    assert stats.item("x").take_rows()["direction"].tolist() == [1, 0]


def test_later_crossings_do_not_change_the_hit(tmp_path):
    section = {"items": [_item("x", ["line"], [_meridian("w", 5.0), _meridian("e", 5.1)],
                               first_of_set=True)]}
    stats = _hand(tmp_path, section, 2)
    a = _state([4.99, 4.0], [5.0, 5.0])
    b = a.replace(lon=np.array([5.01, 4.01]))
    c = a.replace(lon=np.array([5.11, 4.02]))
    stats.update(a, b, 2)                                   # p0 crosses w
    t0 = {k: v.copy() for k, v in _table(stats, "x").items()}
    stats.update(b, c, 3)                                   # p0 crosses e
    stats.update(c, b, 4)                                   # and back across e
    stats.update(b, a, 5)                                   # and back across w
    d, t = _dense(stats, "x"), _table(stats, "x")
    assert d["count"].tolist() == [2, 2]
    assert d["first_hit"].tolist() == [1, 0] and int(d["first_hit_outside"]) == 0
    for col in FIRST_HIT:
        np.testing.assert_array_equal(t[col], t0[col], err_msg=col)
    assert t["first_hit_line"].tolist() == [0, -1] and t["first_hit_g"].tolist() == [2, -1]
    assert t["first_hit_direction"].tolist() == [1, -1]


def test_first_hit_outside_the_bins_still_ends_the_search(tmp_path):
    # 3-D, by [line, depth] with the depth bin [0, 40) m: particle 0 at about 45 m
    # (a) crosses ``deep`` (depth range 100-200 m) in step 0: no crossing, no hit;
    # (b) crosses ``mid`` in step 1 at about 44.5 m: the first kept crossing, outside
    #     the depth bins, so it ends the search in first_hit_outside;
    # then crosses ``top`` in step 2 at 30 m, inside the bins: counted, no second hit.
    # Particle 1 crosses ``top`` at 20 m in step 2: its hit is inside the bins.
    case = synth.case_3d(n_time=8)
    numerics = _numerics_3d()
    lines = [_meridian("deep", 5.0, depth_range=[100.0, 200.0]), _meridian("mid", 5.1),
             _meridian("top", 5.2)]
    section = {"depth_bins": {"d": [0.0, 40.0]},
               "items": [_item("x", ["line", "depth"], lines, depth_bins="d",
                               first_of_set=True, per_particle=True)]}
    s0 = _state([4.95, 5.15], [5.0, 5.2], [45.0, 20.0])
    stats = _hand(tmp_path, section, 2, case=case, numerics=numerics, state=s0)
    s1 = s0.replace(lon=np.array([5.05, 5.15]))
    s2 = s0.replace(lon=np.array([5.15, 5.15]), z=np.array([44.0, 20.0]))
    s3 = s0.replace(lon=np.array([5.25, 5.25]), z=np.array([30.0, 20.0]))
    stats.update(s0, s1, 0)
    t = _table(stats, "x")
    _assert_none(t, [0, 1])                                 # (a): no hit yet
    stats.update(s1, s2, 1)
    stats.update(s2, s3, 2)
    d, t = _dense(stats, "x"), _table(stats, "x")
    assert t["first_hit_line"].tolist() == [1, 2] and t["first_hit_g"].tolist() == [1, 2]
    assert int(d["first_hit_outside"]) == 1                 # (b)
    assert d["first_hit"].tolist() == [[0], [0], [1]]       # particle 1 only
    assert d["count"].tolist() == [[0], [0], [2]] and int(d["outside"]) == 1
    assert t["count"].tolist() == [[0, 1, 1], [0, 0, 1]]
    assert int(d["first_hit"].sum()) + int(d["first_hit_outside"]) \
        == int((t["first_hit_g"] >= 0).sum())


def test_depth_rejected_crossing_before_two_kept_ones_in_one_step(tmp_path):
    # 3-D, one step g = 9 at 45 m from 4.95 E to 5.25 E crosses, in this order, ``deep``
    # (line 1, depth range 100-200 m: no crossing), ``mid`` (line 2, frac 0.5) and
    # ``far`` (line 0): the first kept crossing is ``mid``, whose ordinal is 0 only
    # after the re-rank of the kept events.  Particle 0 is released north of every
    # source box (no cohort): its hit goes to first_hit_outside with its weight 10.0;
    # particle 1 (cohort ``south``, weight 1.0) makes the same step.
    from kelp.statistics import open_statistics
    case = synth.case_3d(n_time=8)
    numerics = _numerics_3d()
    lines = [_meridian("far", 5.2), _meridian("deep", 5.0, depth_range=[100.0, 200.0]),
             _meridian("mid", 5.1)]
    section = {"grids": {"g": {"lonlat": {"lon": [3, 7, 0.5], "lat": [3, 7, 0.5]}}},
               "labels": {"src": {"grid": "g", "boxes": {"south": [3, 7, 3, 5],
                                                         "north": [3, 7, 5, 6]}}},
               "cohorts": {"by": ["release_label"], "release_label": {"labels": "src"}},
               "weights": {"quantum": 0.5},
               "items": [_item("x", ["cohort", "line"], lines, weighted=True,
                               first_of_set=True, log=True)]}
    store = tmp_path / "s.zarr"
    s0 = _state([4.95, 4.95], [6.5, 4.5], [45.0, 45.0])
    stats = _hand(tmp_path, section, 2, case=case, numerics=numerics, state=s0,
                  particle_weights=np.array([10.0, 1.0]), output_path=str(store))
    assert stats.ctx.cohort.tolist()[0] == -1 and stats.ctx.cohort.tolist()[1] >= 0
    s1 = s0.replace(lon=np.array([5.25, 5.25]))
    stats.update(s0, s1, 9)
    stats.commit(9)                                         # the rows go to the store
    res = open_statistics(str(store))
    rows = {k: np.concatenate([b[k] for b in res.rows("x")])
            for k in ("particle", "line", "ordinal", "frac")}
    by_ordinal = np.lexsort((rows["ordinal"], rows["particle"]))
    rows = {k: v[by_ordinal] for k, v in rows.items()}
    assert rows["particle"].tolist() == [0, 0, 1, 1]
    assert rows["line"].tolist() == [2, 0, 2, 0] and rows["ordinal"].tolist() == [0, 1, 0, 1]
    t = _table(stats, "x")
    assert t["first_hit_line"].tolist() == [2, 2]
    assert t["first_hit_g"].tolist() == [9, 9]
    assert t["first_hit_frac"][0] == pytest.approx(0.5, abs=1e-12)
    assert t["first_hit_frac"].tolist() == rows["frac"][[0, 2]].tolist()
    assert t["first_hit_direction"].tolist() == [1, 1]     # east: + side (west) to - side
    d = _dense(stats, "x")
    south = int(stats.ctx.cohort[1])
    want = np.zeros_like(d["first_hit"])
    want[south, 2] = 1
    assert d["first_hit"].tolist() == want.tolist()
    assert d["first_hit_weight"].tolist() == (2 * want).tolist()       # q = 1.0 / 0.5
    assert int(d["first_hit_outside"]) == 1 and int(d["first_hit_outside_weight"]) == 20
    assert int(d["outside"]) == 2 and int(d["outside_weight"]) == 40   # both kept crossings
    ds = res.items["x"]
    assert float(ds["first_hit_outside_weight"].values) == 10.0
    assert int(ds["first_hit_outside"].values) == 1


def test_particles_without_a_hit_keep_the_none_values(tmp_path):
    section = {"items": [_item("x", ["line"], [_meridian("m", 5.0)], first_of_set=True)]}
    rs = np.array([0, 0, 5], dtype=np.int32)
    st = _state([4.99, 4.0, 4.99], [5.0, 5.0, 6.0], release_step=rs,
                status=np.array([ALIVE, ALIVE, NOT_RELEASED], dtype=np.int32))
    stats = _hand(tmp_path, section, 3, state=st)
    t = _table(stats, "x")
    _assert_none(t, [0, 1, 2])
    # p0 crosses; p1 moves without crossing; p2 is never released (it would cross)
    post = st.replace(lon=np.array([5.01, 4.01, 5.01]))
    stats.update(st, post, 0)
    t = _table(stats, "x")
    assert t["first_hit_g"].tolist() == [0, -1, -1]
    _assert_none(t, [1, 2])
    assert _dense(stats, "x")["first_hit"].tolist() == [1]


def test_line_names_are_stored_without_line_in_by(tmp_path):
    from kelp.statistics import open_statistics
    lines = [_meridian("west", 5.0), _meridian("east", 5.1)]
    section = {"items": [_item("x", ["direction"], lines, first_of_set=True),
                         _item("plain", ["direction"], lines)]}
    store = tmp_path / "s.zarr"
    stats = _hand(tmp_path, section, 1, output_path=str(store), n_steps=2)
    a = _state([4.99], [5.0])
    stats.update(a, a.replace(lon=np.array([5.11])), 0)
    stats.update(a.replace(lon=np.array([5.11])), a.replace(lon=np.array([5.12])), 1)
    stats.commit(1)
    assert stats.item("x").coords()["line"].tolist() == ["west", "east"]
    assert "line" not in stats.item("plain").coords()
    res = open_statistics(str(store))
    ds = res.items["x"]
    assert ds["line"].values.tolist() == ["west", "east"]
    assert ds["first_hit"].dims == ("direction",) and ds["first_hit"].values.tolist() == [0, 1]
    assert "line" not in res.items["plain"].coords
    tab = res.table("x")
    assert tab["first_hit_line"].values.tolist() == [0]
    assert ds.attrs["first_hit_order"] == ORDER
    assert "first_hit_order" not in res.items["plain"].attrs


def test_direction_is_physical_in_a_backward_run(tmp_path):
    # the backward run retraces the forward run: its particles move west in step order,
    # and the water still moves east (direction 1 of a northward line)
    case = synth.case_2d(n_time=14)
    numerics = _euler()
    section = {"items": [_item("x", ["direction"], [_meridian("m", 5.05)],
                               first_of_set=True)]}
    fwd_init = _state([4.95, 5.0], [4.5, 5.5])
    fwd = synth.stats_for(section, case, tmp_path, n_particles=2, planned_steps=12,
                          numerics=numerics)
    end = synth.run(case, fwd_init, numerics, n_steps=12, stats=fwd)["record"].to_arrays()
    bwd = synth.stats_for(section, case, tmp_path, n_particles=2, planned_steps=12,
                          numerics=numerics)
    synth.run(case, _state(end["lon"][-1], end["lat"][-1]), numerics, n_steps=12,
              direction=-1, stats=bwd)
    assert bwd.plan.clock.direction == -1
    for stats in (fwd, bwd):
        assert _dense(stats, "x")["first_hit"].tolist() == [0, 2]
        assert _table(stats, "x")["first_hit_direction"].tolist() == [1, 1]


def test_weighted_first_hit_by_line_is_the_section_matrix(tmp_path):
    from kelp.statistics import open_statistics
    # four particles, released at steps 0, 0, 1, 1 (two cohorts), weights 0.5, 1, 2, 4
    # at the quantum 0.5 (q = 1, 2, 4, 8); p0 and p2 first reach ``w``, p1 and p3 ``e``;
    # p0 then reaches ``e`` too, which is counted but is not its first line
    section = {"weights": {"quantum": 0.5, "units": "Sv"},
               "cohorts": {"by": ["release_time"]},
               "items": [_item("x", ["cohort", "line"], [_meridian("w", 5.0),
                                                         _meridian("e", 5.1)],
                               weighted=True, first_of_set=True)]}
    store = tmp_path / "s.zarr"
    stats, init = synth.hand_set(tmp_path, section, [4.99, 5.09, 4.99, 5.09],
                                 [4.0, 4.5, 5.0, 5.5], [0, 0, 1, 1], n_steps=4,
                                 particle_weights=np.array([0.5, 1.0, 2.0, 4.0]),
                                 output_path=str(store))
    alive = np.full(4, ALIVE, dtype=init.status.dtype)
    s0 = init
    stats.update(s0, s0, 0)                                 # nobody moves
    s1 = init.replace(status=alive)
    s2 = s1.replace(lon=np.array([5.01, 5.11, 5.01, 5.11]))
    stats.update(s1, s2, 1)
    s3 = s2.replace(lon=np.array([5.11, 5.12, 5.02, 5.12]))
    stats.update(s2, s3, 2)
    stats.update(s3, s3, 3)
    d = _dense(stats, "x")
    assert d["first_hit"].tolist() == [[1, 1], [1, 1]]
    assert d["first_hit_weight"].tolist() == [[1, 2], [4, 8]]       # cohort x line, in q
    assert d["weight"].tolist() == [[1, 3], [4, 8]]                 # p0 counted at e too
    assert int(d["first_hit_outside"]) == 0 and int(d["first_hit_outside_weight"]) == 0
    stats.commit(3)
    ds = open_statistics(str(store)).items["x"]
    np.testing.assert_array_equal(ds["first_hit_weight"].values, [[0.5, 1.0], [2.0, 4.0]])
    assert ds["first_hit_weight"].dims == ("cohort", "line")


def test_combined_with_the_summary(tmp_path):
    from tests.test_statistics_crossings import BANDS_LAT, BANDS_LON, STRAIGHT, VEE, ZIG
    case = synth.case_2d(n_time=10)
    numerics = _euler()
    lines = [ZIG, VEE, STRAIGHT]
    section = {"items": [_item("both", ["line"], lines, per_particle=True, log=True,
                               first_of_set=True),
                         _item("summary", ["line"], lines, per_particle=True, log=True)]}
    stats = synth.stats_for(section, case, tmp_path, n_particles=4, planned_steps=8,
                            numerics=numerics)
    synth.run(case, _state(BANDS_LON, BANDS_LAT), numerics, n_steps=8, stats=stats)
    both, plain = stats.item("both").write_open_state(), stats.item("summary").write_open_state()
    assert list(both) == SUMMARY + list(FIRST_HIT)
    assert list(plain) == SUMMARY
    for col in SUMMARY:
        assert both[col].dims == plain[col].dims == ("particle", "line"), col
        np.testing.assert_array_equal(both[col].data, plain[col].data, err_msg=col)
    db, dp = _dense(stats, "both"), _dense(stats, "summary")
    np.testing.assert_array_equal(db["count"], dp["count"])
    np.testing.assert_array_equal(db["outside"], dp["outside"])
    rb, rp = stats.item("both").take_rows(), stats.item("summary").take_rows()
    for col in rp:
        np.testing.assert_array_equal(rb[col], rp[col], err_msg=col)
    # the hit is the first row of every particle in (g, ordinal) order
    t = {k: v.data for k, v in both.items()}
    for p in range(4):
        mine = np.flatnonzero(rb["particle"] == p)
        if mine.size == 0:
            assert t["first_hit_g"][p] == -1
            continue
        k = mine[np.lexsort((rb["ordinal"][mine], rb["g"][mine]))[0]]
        assert (t["first_hit_line"][p], t["first_hit_g"][p], t["first_hit_direction"][p]) \
            == (rb["line"][k], rb["g"][k], rb["direction"][k]), p
        assert t["first_hit_frac"][p] == rb["frac"][k], p
    assert t["first_hit_line"].tolist() == [0, 1, 2, -1]
    assert db["first_hit"].tolist() == [1, 1, 1]


# ---------------------------------------------------------------------------
# Restart, legs and merges
# ---------------------------------------------------------------------------

def _caps_section():
    """Per seed of the leg driver's 2-D case, two meridians east of it: ``w<i>``
    reached in about step 3, ``e<i>`` in about step 6 (u = 0.3 m/s east)."""
    seeds = [(3.5 + 3.0 * ((i * 0.6180339887498949) % 1.0),
              3.5 + 3.0 * ((i * 0.7548776662466927 + 0.5) % 1.0)) for i in range(6)]
    lines = []
    for i, (x, y) in enumerate(seeds):
        lines.append(_meridian(f"w{i}", round(x + 0.03, 6), round(y - 0.1, 6),
                               round(y + 0.1, 6)))
        lines.append(_meridian(f"e{i}", round(x + 0.06, 6), round(y - 0.1, 6),
                               round(y + 0.1, 6)))
    return {"items": [_item("x", ["line"], lines, first_of_set=True)]}


def test_leg_cut_after_the_first_crossing(tmp_path):
    from tests.test_statistics_merge import _gen, _load, _merge, _uncut, assert_stores_equal
    section = _caps_section()
    y = synth.case_2d_yaml(tmp_path, n_steps=12, statistics=section)
    ref = _uncut(y)
    out = chain.run_legs(_load(y), tmp_path / "w", every=4, cuts=(5,))
    assert len(out["stores"]) >= 3
    merged = _merge(out["stores"], tmp_path / "m.zarr", "legs")
    assert_stores_equal(merged, ref)
    g = _gen(merged)
    count = g["dense"]["x"]["count"][0]
    first = g["dense"]["x"]["first_hit"][0]
    assert count.sum() == 12 and first.sum() == 6            # every particle crosses both
    assert first.reshape(6, 2).tolist() == [[1, 0]] * 6     # and reaches w<i> first
    t = g["tables"]["x"]
    assert t["first_hit_line"][0].tolist() == [0, 2, 4, 6, 8, 10]
    hits = t["first_hit_g"][0]
    assert np.all((hits >= 2) & (hits <= 4))                # before the cut at step 5


def test_restart_without_a_first_hit_column_is_refused(tmp_path):
    section = {"items": [_item("x", ["line"], [_meridian("m", 5.0)], first_of_set=True)]}
    stats = _hand(tmp_path, section, 2)
    a = _state([4.99, 4.0], [5.0, 5.0])
    stats.update(a, a.replace(lon=np.array([5.01, 4.01])), 3)
    state = {k: v.data for k, v in stats.item("x").state_out().items()}
    assert sorted(state) == sorted(FIRST_HIT)
    other = _hand(tmp_path, section, 2)
    item = other.item("x")
    item.start(other.ctx, state)
    state["first_hit_g"][0] = 99                            # the item keeps its own copy
    t = _table(other, "x")
    assert t["first_hit_g"].tolist() == [3, -1] and t["first_hit_line"].tolist() == [0, -1]
    for col in FIRST_HIT:
        with pytest.raises(ValueError, match=f"'{col}'"):
            item.start(other.ctx, {k: v for k, v in state.items() if k != col})
    with pytest.raises(ValueError, match="first_hit_frac.*shape"):
        item.start(other.ctx, dict(state, first_hit_frac=np.zeros(3)))


def _job_stores(tmp_path, section):
    from tests.test_statistics_merge import _hand_store
    # job 0 from step 0: p0 crosses in step 1; job 1 starts 8 steps later: p0 in its step 3
    start = ([4.99, 4.5], [5.0, 5.0])
    a = _hand_store(tmp_path, "a.zarr", dict(section, job=0), n_steps=4, n_particles=2,
                    start=start, moves={1: ([4.99, 4.5], [5.0, 5.0], [5.01, 4.5], [5.0, 5.0])})
    b = _hand_store(tmp_path, "b.zarr", dict(section, job=1), t_g0=8 * 3600.0, n_steps=4,
                    n_particles=2, start=start,
                    moves={3: ([4.99, 4.5], [5.0, 5.0], [5.01, 4.5], [5.0, 5.0])})
    return a, b


def test_jobs_merge_rebases_first_hit_g_where_it_holds_a_step(tmp_path):
    from tests.test_statistics_merge import _gen, _merge, _root
    section = {"headroom": {"particles": 4, "steps": 20},
               "items": [_item("x", ["line"], [_meridian("m", 5.0)], first_of_set=True,
                               per_particle=True)]}
    a, b = _job_stores(tmp_path, section)
    assert _gen(b)["tables"]["x"]["first_hit_g"][0].tolist() == [3, -1]
    merged = _merge([a, b], tmp_path / "m.zarr", "jobs")
    assert [(j["job"], j["rebase"]) for j in _root(merged)["jobs"]] == [(0, 0), (1, 8)]
    t = _gen(merged)["tables"]["x"]
    assert t["first_hit_g"][0].tolist() == [1, -1, 11, -1]
    assert t["first_hit_line"][0].tolist() == [0, -1, 0, -1]
    assert t["first_g"][0][:, 0].tolist() == [1, 0, 11, 0]  # where count > 0, as before
    assert t["count"][0][:, 0].tolist() == [1, 0, 1, 0]
    assert _gen(merged)["dense"]["x"]["first_hit"][0].tolist() == [2]


def test_jobs_merge_of_a_table_without_the_summary(tmp_path):
    from tests.test_statistics_merge import _gen, _merge
    section = {"headroom": {"particles": 4, "steps": 20},
               "items": [_item("x", ["line"], [_meridian("m", 5.0)], first_of_set=True)]}
    a, b = _job_stores(tmp_path, section)
    assert "count" not in _gen(b)["tables"]["x"]
    merged = _merge([a, b], tmp_path / "m.zarr", "jobs")
    t = _gen(merged)["tables"]["x"]
    assert t["first_hit_g"][0].tolist() == [1, -1, 11, -1]
    assert t["job"][0].tolist() == [0, 0, 1, 1]


# ---------------------------------------------------------------------------
# Without the key; headroom; kelp info
# ---------------------------------------------------------------------------

def test_item_without_the_key_is_unchanged(tmp_path):
    from kelp.statistics.items import Crossings
    lines = [_meridian("m", 5.0), _meridian("n", 5.1)]
    for extra in ({}, {"first_of_set": False}):
        section = {"items": [_item("x", ["line"], lines, per_particle=True, **extra),
                             _item("y", ["direction"], lines, **extra)]}
        stats = _hand(tmp_path, section, 2)
        x, y = stats.item("x"), stats.item("y")
        kw = dict(windows={}, cohort_table=None, three_d=False, track_reason=False)
        assert list(x.shapes(**kw)) == ["count", "outside"]
        assert list(y.shapes(**kw)) == ["count", "outside"]
        assert [a.name for a in x.accumulators()] == ["count", "outside"]
        assert list(x.state_out()) == SUMMARY and list(x.write_open_state()) == SUMMARY
        assert y.state_out() == {} and y.write_open_state() == {}
        assert list(x.attrs()) == ["direction_convention", "first_last_order"]
        assert list(x.commit()) == ["count", "outside"]
        assert list(x.coords()) == ["line"] and list(y.coords()) == ["direction"]
        assert x.state_bytes(10) == 58 * 10 * 2 and y.state_bytes(10) == 0
    assert (Crossings.table_step_rule("first_g"), Crossings.table_step_rule("last_g"),
            Crossings.table_step_rule("first_hit_g")) == ("count", "count", "nonneg")


def test_headroom_of_first_hit(tmp_path):
    lines = [_meridian("m", 5.0), _meridian("n", 5.1)]
    section = {"weights": {"quantum": 1.0},
               "items": [_item("x", ["line"], lines, first_of_set=True, weighted=True)]}
    stats = _hand(tmp_path, section, 2, particle_weights=np.array([1.0, 5.0]))
    item = stats.item("x")
    pieces = int(stats.inputs.line_sets["x"].n_pieces)
    acc = {a.name: (a.multiplicity, a.max_term, a.step_bound) for a in item.accumulators(5)}
    assert acc == {"count": (pieces, 1, None), "outside": (pieces, 1, None),
                   "weight": (pieces, 5, None), "outside_weight": (pieces, 5, None),
                   "first_hit": (1, 1, 1), "first_hit_outside": (1, 1, 1),
                   "first_hit_weight": (1, 5, 1), "first_hit_outside_weight": (1, 5, 1)}
    kw = dict(windows={}, cohort_table=None, three_d=False, track_reason=False)
    sh = item.shapes(**kw)
    assert list(sh) == ["count", "outside", "weight", "outside_weight", "first_hit",
                        "first_hit_outside", "first_hit_weight", "first_hit_outside_weight"]
    assert sh["first_hit"] == sh["count"] and sh["first_hit_outside"] == ((), ())
    assert item.state_bytes(10) == 21 * 10


def test_kelp_info_and_the_summary_name_the_first_line_state(tmp_path):
    from kelp.statistics.config import info_lines
    from tests.test_statistics_table_info import _preflight_set
    lines = [_meridian("m", 5.0), _meridian("n", 5.1)]
    for key, want in ((True, True), (False, False), (None, False)):
        extra = {} if key is None else {"first_of_set": key}
        section = {"items": [_item("x", ["line"], lines, **extra)]}
        cfg = synth.case_2d_config(tmp_path / f"c{key}", statistics=section)
        (line,) = [ln for ln in info_lines(cfg, None) if "item x (crossings" in ln]
        assert line.endswith("; first line reached: 21 B per particle") == want, line
        if want:
            assert "48 B" in line          # count 2, outside, first_hit 2, first_hit_outside
    case = synth.case_2d(n_time=8)
    lines = [_meridian("m", 5.0), _meridian("n", 5.1)]
    mem, summary = {}, {}
    for key in (True, None):
        extra = {} if key is None else {"first_of_set": key}
        st = _preflight_set({"items": [_item("x", ["line"], lines, **extra)]}, case,
                            tmp_path / f"p{key}", n_particles=10)
        mem[key] = dict(st.memory)
        (summary[key],) = [ln for ln in st.summary_lines() if ln.lstrip().startswith("x (")]
    assert summary[True] == "    x (crossings, by [line]): 2 bins, 48 B; first line reached: " \
        "21 B per particle", summary[True]
    assert summary[None] == "    x (crossings, by [line]): 2 bins, 24 B", summary[None]
    assert mem[True]["particle state"] - mem[None]["particle state"] == 21 * 10
    assert mem[True]["checkpoint copies"] - mem[None]["checkpoint copies"] == 21 * 10 + 24
