"""In-run statistics: the ``crossings`` and ``horizon_crossings`` items.

The runs use flows whose crossings are known in advance: ``case_2d`` with a
constant ``u = 0.3`` m/s east (a particle moves ``3600 * 0.3 / (cos(lat) *
111120)`` degrees per hourly Euler step) and a steady 3-D variant of
``case_3d`` (``u = 0.3`` m/s east, ``w`` constant: 3.6 m down per 30-minute
step).  Where a test compares with the trajectory, the every-step records of
the same configuration (``output_freq=1``) give the steps, with the release
state prepended as the first step's start.  The tests that pin which particles
are eligible drive a set directly (``begin`` and ``update`` with hand-made
states).
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

import kelp.statistics.items  # noqa: F401  (registers the item types)
from kelp.core.config import NumericsConfig
from kelp.core.particles import ParticleStatus, make_state
from kelp.statistics import lines as L
from kelp.statistics.base import Accumulator
from tests import _stats_synth as synth

ALIVE = int(ParticleStatus.ALIVE)
BEACHED = int(ParticleStatus.BEACHED)
OUTSIDE = int(ParticleStatus.OUTSIDE)
NOT_RELEASED = int(ParticleStatus.NOT_RELEASED)

#: The columns of a logged crossings item, in order.
ROW_COLUMNS = {"particle": np.int64, "line": np.int32, "segment": np.int32, "piece": np.int32,
               "g": np.int64, "frac": np.float64, "ordinal": np.int32, "direction": np.int8,
               "lon": np.float64, "lat": np.float64, "z": np.float64}
#: The per-particle summary of a crossings item and the value of a missing entry.
TABLE = {"count": (np.int64, 0), "net": (np.int64, 0),
         "first_g": (np.int64, 0), "first_frac": (np.float64, np.nan),
         "first_direction": (np.int8, 0), "first_segment": (np.int32, 0),
         "last_g": (np.int64, 0), "last_frac": (np.float64, np.nan),
         "last_direction": (np.int8, 0), "last_segment": (np.int32, 0)}

LINES_CONVENTION = ("0: from the - side to the + side (the + side is on the left of the "
                    "line's vertex order); 1: the reverse; in physical time, also in a "
                    "backward run")
HORIZON_CONVENTION = ("0: downward (z increasing through the horizon); 1: upward; in "
                      "physical time, also in a backward run")

# Lines in separate latitude bands of the 2-D mesh (u = 0.3 m/s east, hourly Euler steps):
# ``zig`` is met three times by the particle at 4 N, in steps 0, 3 and 5, with the
# step directions 1, 0, 1 (its legs run north, south-east, north); ``vee`` is met twice
# by the particle at 5 N, both times in step 3 (at frac ~0.26 and ~0.71); ``straight``
# once by the particle at 6 N, in step 0.  The particle at 6.8 N meets none.
ZIG = {"name": "zig", "coords": [[4.505, 3.5], [4.505, 4.5], [4.555, 3.5], [4.555, 4.5]]}
VEE = {"name": "vee", "coords": [[4.730, 4.6], [4.734, 5.5], [4.738, 4.6]]}
STRAIGHT = {"name": "straight", "coords": [[5.0, 5.6], [5.0, 6.4]]}
BANDS_LON = [4.50, 4.70, 4.995, 3.5]
BANDS_LAT = [4.0, 5.0, 6.0, 6.8]


def _euler(**kw):
    return NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True, **kw)


def _numerics_3d(**kw):
    return NumericsConfig(dt=1800.0, integrator="euler", uv_interp="barycentric",
                          w_interp="barycentric", temporal_interp=True, **kw)


def _state(lon, lat, z=None, **kw):
    st = make_state(np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64),
                    None if z is None else np.asarray(z, dtype=np.float64))
    return st.replace(**kw) if kw else st


def _delta(lat, dt=3600.0, u=0.3):
    """Degrees of longitude a particle at ``lat`` moves in one step."""
    return dt * u / (np.cos(np.deg2rad(lat)) * 111120.0)


def _meridian(name, lon, lat0=3.0, lat1=7.0, **kw):
    """A northward line at ``lon``: its + side (on its left) is the west."""
    return {"name": name, "coords": [[lon, lat0], [lon, lat1]], **kw}


def _crossings(name, by, lines, **kw):
    return {"name": name, "type": "crossings", "by": by, "lines": {"inline": lines}, **kw}


def _steady_3d(n_time, w=-2e-3):
    """``case_3d`` with ``u = 0.3`` m/s east, ``v = 0`` and a constant ``w`` (file
    convention positive up: ``w = -2e-3`` moves a particle 3.6 m down per 30 minutes)."""
    case = synth.case_3d(n_time=n_time)
    ds = case.ds.copy(deep=True)
    ds["unod"][:] = 0.3
    ds["vnod"][:] = 0.0
    ds["w"][:] = w
    return dataclasses.replace(case, ds=ds)


def _stats(case, tmp_path, section, *, n_particles, planned_steps, numerics, **kw):
    return synth.stats_for(section, case, tmp_path, n_particles=n_particles,
                           planned_steps=planned_steps, numerics=numerics, **kw)


def _dense(stats, name):
    return {k: v.data for k, v in stats.item(name).commit().items()}


def _table(stats, name):
    return {k: v.data for k, v in stats.item(name).write_open_state().items()}


def _records(case, init, numerics, n_steps, **kw):
    """The every-step records of the configuration (``output_freq=1``)."""
    num = dataclasses.replace(numerics, output_freq=1)
    rec = synth.run(case, init, num, n_steps=n_steps, **kw)["record"].to_arrays()
    assert rec["status"].shape == (n_steps, init.n_particles)
    return rec


def _steps(init, rec):
    """``(lon0, lat0, z0, lon1, lat1, z1)`` of every step, each ``(T, P)``, the
    release state prepended as the start of step 0."""
    out = []
    for k, v in (("lon", init.lon), ("lat", init.lat), ("z", init.z)):
        out.append(np.vstack([np.asarray(v)[None, :], rec[k][:-1]]))
    return (*out, rec["lon"], rec["lat"], rec["z"])


def _bands_section(**item_kw):
    return {"items": [_crossings("sec", ["line"], [ZIG, VEE, STRAIGHT], **item_kw)]}


def _begin(stats, case, state, numerics, n_steps, *, t_g0=0.0, direction=1):
    stats.begin(mesh=case.mesh, state=state, mode=case.mode, numerics=numerics, t_g0=t_g0,
                on_axis=True, epoch=None, dt=float(numerics.dt), direction=direction,
                start_step_i=0, n_steps=n_steps, particle_offset=0, realization_id=0)


# ---------------------------------------------------------------------------
# crossings
# ---------------------------------------------------------------------------

def test_crossings_counted_once_each(tmp_path):
    case = synth.case_2d(n_time=26)
    lon_line = 5.12
    init = _state([4.95, 4.97, 4.99, 5.01, 5.03], [3.5, 4.2, 5.0, 5.8, 6.5])
    p, n = init.n_particles, 24
    section = {"items": [_crossings("sec", ["line", "direction"], [_meridian("m", lon_line)],
                                    per_particle=True, log=True)]}
    numerics = _euler()
    stats = _stats(case, tmp_path, section, n_particles=p, planned_steps=n, numerics=numerics)
    synth.run(case, init, numerics, n_steps=n, stats=stats)
    snap = stats.item("sec").commit()
    assert snap["count"].dims == ("line", "direction") and snap["outside"].dims == ()
    d = _dense(stats, "sec")
    assert d["count"].dtype == np.int64
    assert int(d["count"].sum()) == p and int(d["outside"]) == 0
    assert d["count"].tolist() == [[0, p]]           # eastward water across a northward line

    lon0, _, _, lon1, _, _ = _steps(init, _records(case, init, numerics, n))
    change = (lon0 <= lon_line) != (lon1 <= lon_line)   # the + side holds the line itself
    assert np.all(change.sum(axis=0) == 1)
    want_g = np.argmax(change, axis=0)
    rows = stats.item("sec").take_rows()
    by_particle = np.argsort(rows["particle"], kind="stable")      # rows come in step order
    assert rows["particle"][by_particle].tolist() == list(range(p))
    assert rows["g"][by_particle].tolist() == want_g.tolist()
    assert np.all(np.diff(rows["g"]) >= 0)
    tab = _table(stats, "sec")
    assert tab["count"][:, 0].tolist() == [1] * p
    assert tab["first_g"][:, 0].tolist() == want_g.tolist() == tab["last_g"][:, 0].tolist()


def test_direction_is_physical_in_a_backward_run(tmp_path):
    # a section line: the backward run retraces the forward run, its particles move
    # west in step order, and the water still moves east
    case = synth.case_2d(n_time=14)
    numerics = _euler()
    section = {"items": [_crossings("sec", ["direction"], [_meridian("m", 5.05)],
                                    per_particle=True, log=True)]}
    fwd_init = _state([4.95, 5.0], [4.5, 5.5])
    fwd = _stats(case, tmp_path, section, n_particles=2, planned_steps=12, numerics=numerics)
    end = synth.run(case, fwd_init, numerics, n_steps=12, stats=fwd)["record"].to_arrays()
    bwd_init = _state(end["lon"][-1], end["lat"][-1])
    bwd = _stats(case, tmp_path, section, n_particles=2, planned_steps=12, numerics=numerics)
    back = synth.run(case, bwd_init, numerics, n_steps=12, direction=-1,
                     stats=bwd)["record"].to_arrays()
    np.testing.assert_allclose(back["lon"][-1], fwd_init.lon, rtol=0, atol=1e-9)
    assert bwd.plan.clock.direction == -1
    for stats in (fwd, bwd):
        assert _dense(stats, "sec")["count"].tolist() == [0, 2]
        assert stats.item("sec").take_rows()["direction"].tolist() == [1, 1]
        tab = _table(stats, "sec")
        assert tab["first_direction"][:, 0].tolist() == [1, 1]
        attrs = stats.item("sec").attrs()
        assert attrs["direction_convention"] == LINES_CONVENTION
        assert attrs["first_last_order"] == "the run's order of steps"

    # a horizon: water moving down crosses it downward in both run directions
    deep = _steady_3d(n_time=8)
    num3 = _numerics_3d()
    hsec = {"items": [{"name": "h", "type": "horizon_crossings", "depth": 20.0,
                       "by": ["direction"]}]}
    for direction, z in ((1, 18.2), (-1, 21.8)):
        stats = _stats(deep, tmp_path, hsec, n_particles=1, planned_steps=4, numerics=num3)
        synth.run(deep, _state([4.7], [5.0], [z]), num3, n_steps=4, direction=direction,
                  stats=stats)
        assert _dense(stats, "h")["count"].tolist() == [1, 0], direction
        assert stats.item("h").attrs()["direction_convention"] == HORIZON_CONVENTION


def test_window_and_age_of_the_event_time(tmp_path):
    case = synth.case_2d(n_time=30, calendar="proleptic_gregorian")
    dl = _delta(5.0)
    lon_a = 4.5
    lon_line = lon_a + 23.5 * dl                     # particle a meets it at 23:30 on day 0
    init = _state([lon_a, lon_a - dl], [5.0, 5.0])   # particle b one step later, at 00:30
    section = {"windows": {"daily": {"every": "1D"}},
               "age_bins": {"day": {"every_days": 1, "max_days": 2}},
               "items": [_crossings("sec", ["window", "age"], [_meridian("m", lon_line)],
                                    window="daily", age_bins="day", log=True)]}
    numerics = _euler()
    stats = _stats(case, tmp_path, section, n_particles=2, planned_steps=26, numerics=numerics)
    synth.run(case, init, numerics, n_steps=26, stats=stats)
    rows = stats.item("sec").take_rows()
    assert rows["particle"].tolist() == [0, 1]
    assert rows["g"].tolist() == [23, 24]            # step 23 ends at midnight
    assert np.all((rows["frac"] > 0.4) & (rows["frac"] < 0.6))
    d = _dense(stats, "sec")
    # a: day 2001-01-31 and age 23.5 h (bin 0); b: 2001-02-01 and age 24.5 h (bin 1)
    assert d["count"].tolist() == [[1, 0], [0, 1]]
    assert int(d["outside"]) == 0
    assert stats.item("sec").coords()["window"].tolist() == [20010131, 20010201]


def test_depth_bin_at_the_interpolated_depth(tmp_path):
    case = _steady_3d(n_time=8)
    numerics = _numerics_3d()
    lon_line = 4.9 + 2.5 * _delta(5.0, dt=1800.0)   # met half way through step 2
    init = _state([4.9], [5.0], [30.0])
    section = {"depth_bins": {"d": [0.0, 40.0, 100.0]},
               "items": [_crossings("sec", ["depth"], [_meridian("m", lon_line, 4.5, 5.5)],
                                    depth_bins="d", log=True)]}
    stats = _stats(case, tmp_path, section, n_particles=1, planned_steps=6, numerics=numerics)
    synth.run(case, init, numerics, n_steps=6, stats=stats)
    rows = stats.item("sec").take_rows()
    assert rows["g"].tolist() == [2]
    _, _, z0, _, _, z1 = _steps(init, _records(case, init, numerics, 6))
    frac = rows["frac"][0]
    assert rows["z"][0] == z0[2, 0] + frac * (z1[2, 0] - z0[2, 0])
    assert z0[2, 0] < rows["z"][0] < 40.0 <= z1[2, 0]      # the bins of the two differ
    assert _dense(stats, "sec")["count"].tolist() == [1, 0]


def test_line_depth_range(tmp_path):
    case = _steady_3d(n_time=8, w=0.0)
    numerics = _numerics_3d()
    # the first three particles pass both lines in step 2, the deep one first; each line
    # is crossed only by the particles within its depth range [lo, hi): the third, at
    # exactly 50 m, by ``deep`` only; the fourth, one step behind at 5 m, meets both
    # lines in step 3, outside both ranges, so that step keeps no crossing at all
    shallow = _meridian("shallow", 4.912, 4.5, 5.5, depth_range=[10.0, 50.0])
    deep = _meridian("deep", 4.911, 4.5, 5.5, depth_range=[50.0, 100.0])
    init = _state([4.9, 4.9, 4.9, 4.9 - _delta(4.8, dt=1800.0)], [5.0, 5.2, 5.4, 4.8],
                  [20.0, 60.0, 50.0, 5.0])
    section = {"items": [_crossings("sec", ["line"], [shallow, deep], per_particle=True,
                                    log=True)]}
    stats = _stats(case, tmp_path, section, n_particles=4, planned_steps=6, numerics=numerics)
    rec = synth.run(case, init, numerics, n_steps=6, stats=stats)["record"].to_arrays()
    assert np.all(rec["lon"][1, :3] < 4.911) and np.all(rec["lon"][2, :3] > 4.912)
    assert rec["lon"][2, 3] < 4.911 and rec["lon"][3, 3] > 4.912
    np.testing.assert_array_equal(rec["z"][-1], [20.0, 60.0, 50.0, 5.0])  # each at its depth
    ls = stats.inputs.line_sets["sec"]
    ev = L.find_crossings(ls, *(s[3] for s in _steps(init, rec)), np.ones(4, dtype=bool))
    assert ev.particle.tolist() == [3, 3]          # step 3: two crossings, both dropped
    d = _dense(stats, "sec")
    assert d["count"].tolist() == [1, 2] and int(d["outside"]) == 0
    assert _table(stats, "sec")["count"].tolist() == [[1, 0], [0, 1], [0, 1], [0, 0]]
    rows = stats.item("sec").take_rows()
    assert rows["particle"].tolist() == [0, 1, 2] and rows["line"].tolist() == [0, 1, 1]
    assert rows["g"].tolist() == [2, 2, 2]
    # the ordinal ranks the particle's crossings of the item: the dropped one does not count
    assert rows["ordinal"].tolist() == [0, 0, 0]


def test_out_of_bin_crossing_kept_by_per_particle_and_log(tmp_path):
    # the crossing's age lies past the last age bin: it adds 1 to ``outside`` and none
    # to ``count``, and the per-particle summary and the log still take it
    case = synth.case_2d(n_time=4)
    numerics = _euler()
    section = {"age_bins": {"a": {"every_days": 0.25, "max_days": 0.5}},
               "items": [_crossings("sec", ["line", "age"], [_meridian("m", 5.0)],
                                    age_bins="a", per_particle=True, log=True)]}
    stats = _stats(case, tmp_path, section, n_particles=2, planned_steps=24, numerics=numerics)
    prev = _state([4.99, 4.0], [5.0, 5.0])
    post = prev.replace(lon=np.array([5.01, 4.01]))
    _begin(stats, case, prev, numerics, 24)
    stats.update(prev, post, 20)                     # age 20.5 h, the bins end at 12 h
    d = _dense(stats, "sec")
    assert d["count"].shape == (1, 2)
    assert int(d["outside"]) == 1 and int(d["count"].sum()) == 0
    t = _table(stats, "sec")
    assert t["count"][:, 0].tolist() == [1, 0]
    assert (t["first_g"][0, 0], t["last_g"][0, 0], t["first_direction"][0, 0]) == (20, 20, 1)
    rows = stats.item("sec").take_rows()
    assert rows["particle"].tolist() == [0] and rows["g"].tolist() == [20]
    assert rows["line"].tolist() == [0] and rows["direction"].tolist() == [1]


def test_line_segment_axis(tmp_path):
    case = synth.case_2d(n_time=14)
    line = {"name": "m", "coords": [[5.1, 3.0], [5.1, 5.0], [5.1, 7.0]], "segment_ids": [2, 0, 0]}
    init = _state([5.0, 5.0, 5.0], [4.0, 6.0, 6.5])          # one south, two north
    section = {"items": [_crossings("seg", ["line_segment"], [line], log=True),
                         _crossings("both", ["line", "line_segment"], [line])]}
    numerics = _euler()
    stats = _stats(case, tmp_path, section, n_particles=3, planned_steps=12, numerics=numerics)
    synth.run(case, init, numerics, n_steps=12, stats=stats)
    assert _dense(stats, "seg")["count"].tolist() == [2, 0, 1]
    assert stats.item("seg").take_rows()["segment"].tolist() == [2, 0, 0]
    assert stats.item("seg").coords()["line_segment"].tolist() == [0, 1, 2]
    snap = stats.item("both").commit()
    assert snap["count"].dims == ("line", "line_segment")
    assert snap["count"].data.tolist() == [[2, 0, 1]]
    assert stats.item("both").coords()["line"].tolist() == ["m"]


def test_per_particle_first_last_count(tmp_path):
    case = synth.case_2d(n_time=10)
    init = _state(BANDS_LON, BANDS_LAT)
    section = _bands_section(per_particle=True, log=True)
    numerics = _euler()
    stats = _stats(case, tmp_path, section, n_particles=4, planned_steps=8, numerics=numerics)
    synth.run(case, init, numerics, n_steps=8, stats=stats)
    item = stats.item("sec")
    state = item.state_out()
    table = item.write_open_state()
    assert list(table) == list(TABLE)
    for name, (dtype, _fill) in TABLE.items():
        assert table[name].dims == ("particle", "line"), name
        assert table[name].data.dtype == dtype, name
        np.testing.assert_array_equal(state[name].data, table[name].data)
    t = {k: v.data for k, v in table.items()}
    rows = item.take_rows()
    zig, vee, straight = 0, 1, 2
    # particle 0 meets zig three times: steps 0, 3, 5, directions 1, 0, 1
    a = rows["particle"] == 0
    assert rows["g"][a].tolist() == [0, 3, 5] and rows["direction"][a].tolist() == [1, 0, 1]
    assert t["count"][0].tolist() == [3, 0, 0]
    assert t["first_g"][0, zig] == 0 < t["last_g"][0, zig] == 5
    assert t["first_direction"][0, zig] == 1 != rows["direction"][a][1]
    assert (t["first_segment"][0, zig], t["last_segment"][0, zig]) == (0, 2)
    # particle 1 meets vee twice in step 3
    b = rows["particle"] == 1
    assert rows["g"][b].tolist() == [3, 3] and rows["ordinal"][b].tolist() == [0, 1]
    assert t["count"][1].tolist() == [0, 2, 0]
    assert t["first_g"][1, vee] == t["last_g"][1, vee] == 3
    assert 0.0 < t["first_frac"][1, vee] < t["last_frac"][1, vee] < 1.0
    assert (t["first_direction"][1, vee], t["last_direction"][1, vee]) == (1, 0)
    # particle 2 meets straight once, in step 0
    assert t["count"][2].tolist() == [0, 0, 1]
    assert t["first_g"][2, straight] == t["last_g"][2, straight] == 0
    # particle 3 meets nothing: count 0 is the only sign of a missing entry
    assert t["count"][3].tolist() == [0, 0, 0]
    # net: +1 per crossing in direction 0, -1 per crossing in direction 1
    assert t["net"].tolist() == [[-1, 0, 0], [0, 0, 0], [0, 0, -1], [0, 0, 0]]
    assert ((t["count"] - t["net"]) % 2 == 0).all()                  # parity: net and count agree mod 2
    assert t["first_g"][3].tolist() == [0, 0, 0] and np.all(np.isnan(t["first_frac"][3]))
    # every missing entry holds the fill values
    missing = t["count"] == 0
    for name, (_dtype, fill) in TABLE.items():
        if name == "count":
            continue
        vals = t[name][missing]
        assert (np.all(np.isnan(vals)) if np.isnan(fill) else np.all(vals == fill)), name


def test_net_is_direction_0_minus_direction_1(tmp_path):
    """The per-particle net summed over the particles is the item's count of
    direction 0 minus that of direction 1, per line (forward and backward)."""
    case = synth.case_2d(n_time=10)
    numerics = _euler()
    section = {"items": [_crossings("sec", ["line", "direction"], [ZIG, VEE, STRAIGHT],
                                    per_particle=True)]}
    runs = ((1, BANDS_LON, [[1, 2], [1, 1], [0, 1]], [-1, 0, -1]),
            (-1, [4.60, 4.80, 5.005, 3.5], [[1, 1], [1, 1], [0, 1]], [0, 0, -1]))
    for direction, lon, want_dense, expected in runs:
        stats = _stats(case, tmp_path, section, n_particles=4, planned_steps=8,
                       numerics=numerics)
        synth.run(case, _state(lon, BANDS_LAT), numerics, n_steps=8, direction=direction,
                  stats=stats)
        assert stats.plan.clock.direction == direction
        dense = _dense(stats, "sec")["count"]
        assert dense.tolist() == want_dense, direction
        t = _table(stats, "sec")
        assert t["net"].sum(axis=0).tolist() == (dense[:, 0] - dense[:, 1]).tolist() \
            == expected, direction
        assert t["count"].sum(axis=0).tolist() == dense.sum(axis=1).tolist(), direction


def test_net_of_a_touch_and_return(tmp_path):
    """Hand-driven (as test_per_particle_state_in_continues): a northward meridian at
    5.0 E (its + side is the west); p0 starts east (5.01), lands exactly on the line,
    goes back east; p1 starts west (4.99), lands on the line, goes back west.  A
    particle on the line counts as east of it: p0 never crosses, p1 crosses onto the
    line at the end of the first step and back at the start of the second."""
    case = synth.case_2d(n_time=4)
    numerics = _euler()
    section = {"items": [_crossings("sec", ["line"], [_meridian("m", 5.0)], per_particle=True)]}
    stats = _stats(case, tmp_path, section, n_particles=2, planned_steps=4, numerics=numerics)
    a = _state([5.01, 4.99], [5.0, 5.0])
    on = a.replace(lon=np.array([5.0, 5.0]))
    _begin(stats, case, a, numerics, 4)
    stats.update(a, on, 0)
    stats.update(on, a, 1)
    t = _table(stats, "sec")
    assert t["count"][:, 0].tolist() == [0, 2] and t["net"][:, 0].tolist() == [0, 0]
    assert (t["first_direction"][1, 0], t["last_direction"][1, 0]) == (1, 0)
    assert (t["first_frac"][1, 0], t["last_frac"][1, 0]) == (1.0, 0.0)
    assert (t["first_g"][1, 0], t["last_g"][1, 0]) == (0, 1)


def test_log_rows(tmp_path):
    case = synth.case_2d(n_time=10)
    init = _state(BANDS_LON, BANDS_LAT)
    section = _bands_section(log=True)
    numerics = _euler()
    stats = _stats(case, tmp_path, section, n_particles=4, planned_steps=8, numerics=numerics,
                   particle_offset=1000)
    synth.run(case, init, numerics, n_steps=8, stats=stats, particle_offset=1000)
    item = stats.item("sec")
    assert item.stream_columns() == {k: np.dtype(v) for k, v in ROW_COLUMNS.items()}
    rows = item.take_rows()
    assert list(rows) == list(ROW_COLUMNS)
    for k, dtype in ROW_COLUMNS.items():
        assert rows[k].dtype == dtype, k
    assert len(rows["g"]) == 6
    # step order, then particle, then ordinal; particle is the global index
    key = np.lexsort((rows["ordinal"], rows["particle"], rows["g"]))
    np.testing.assert_array_equal(key, np.arange(6))
    assert rows["particle"].tolist() == [1000, 1002, 1000, 1001, 1001, 1000]
    assert rows["line"].tolist() == [0, 2, 0, 1, 1, 0]
    assert np.all((rows["lon"] >= -180.0) & (rows["lon"] < 180.0))
    # the events are those of the crossing rule on the recorded steps
    steps = _steps(init, _records(case, init, numerics, 8, particle_offset=1000))
    ls = stats.inputs.line_sets["sec"]
    for g in np.unique(rows["g"]):
        ev = L.find_crossings(ls, *(s[g] for s in steps), np.ones(4, dtype=bool))
        mine = rows["g"] == g
        np.testing.assert_array_equal(rows["particle"][mine] - 1000, ev.particle)
        np.testing.assert_array_equal(rows["piece"][mine], ev.piece)
        np.testing.assert_array_equal(rows["frac"][mine], ev.frac)
        np.testing.assert_array_equal(rows["ordinal"][mine], ev.ordinal)
        np.testing.assert_array_equal(rows["lon"][mine], ev.lon)
        np.testing.assert_array_equal(rows["lat"][mine], ev.lat)
        np.testing.assert_array_equal(rows["segment"][mine], ls.piece_segment[ev.piece])
    assert item.take_rows()["g"].size == 0                  # taken once


def test_first_step_crossing_from_the_release_position(tmp_path):
    case = synth.case_2d(n_time=10)
    init = _state([4.995, 4.0], [5.0, 4.0], release_step=np.array([3, 0], dtype=np.int32),
                  status=np.array([NOT_RELEASED, ALIVE], dtype=np.int32))
    section = {"items": [_crossings("sec", ["line"], [_meridian("m", 5.0, 4.5, 5.5)],
                                    per_particle=True, log=True)]}
    numerics = _euler()
    stats = _stats(case, tmp_path, section, n_particles=2, planned_steps=8, numerics=numerics)
    synth.run(case, init, numerics, n_steps=8, stats=stats)
    assert _dense(stats, "sec")["count"].tolist() == [1]
    tab = _table(stats, "sec")
    assert tab["count"][:, 0].tolist() == [1, 0]
    assert tab["first_g"][0, 0] == 3
    rows = stats.item("sec").take_rows()
    assert rows["g"].tolist() == [3] and rows["particle"].tolist() == [0]


def test_step_ending_beached_counts(tmp_path):
    case = synth.case_2d(n_time=4)
    numerics = _euler()
    section = {"items": [_crossings("sec", [], [_meridian("m", 5.0)], log=True)]}
    stats = _stats(case, tmp_path, section, n_particles=4, planned_steps=1, numerics=numerics)
    prev = _state([4.99] * 4, [4.0, 4.5, 5.0, 5.5],
                  status=np.array([ALIVE, ALIVE, ALIVE, BEACHED], dtype=np.int32))
    post = prev.replace(lon=np.full(4, 5.01),
                        status=np.array([BEACHED, ALIVE, OUTSIDE, ALIVE], dtype=np.int32))
    _begin(stats, case, prev, numerics, 1)
    stats.update(prev, post, 0)
    # ALIVE -> BEACHED and ALIVE -> ALIVE count; ALIVE -> OUTSIDE and BEACHED -> ALIVE do not
    assert int(_dense(stats, "sec")["count"]) == 2
    assert stats.item("sec").take_rows()["particle"].tolist() == [0, 1]


def test_reverted_step_gives_no_event(tmp_path):
    case = synth.case_2d(n_time=4)
    numerics = _euler()
    section = {"items": [_crossings("sec", [], [_meridian("m", 5.0)], log=True)]}
    stats = _stats(case, tmp_path, section, n_particles=3, planned_steps=2, numerics=numerics)
    prev = _state([4.99, 5.0, 4.98], [4.0, 4.5, 5.0])
    # step 0: the first two are reverted to their start (one of them on the line) and beach
    post = prev.replace(lon=np.array([4.99, 5.0, 4.985]),
                        status=np.array([BEACHED, BEACHED, ALIVE], dtype=np.int32))
    _begin(stats, case, prev, numerics, 2)
    stats.update(prev, post, 0)
    assert int(_dense(stats, "sec")["count"] + _dense(stats, "sec")["outside"]) == 0
    assert stats.item("sec").take_rows()["g"].size == 0
    # step 1: the third crosses; it is counted in that step only
    nxt = post.replace(lon=np.array([4.99, 5.0, 5.01]))
    stats.update(post, nxt, 1)
    assert int(_dense(stats, "sec")["count"]) == 1
    rows = stats.item("sec").take_rows()
    assert rows["g"].tolist() == [1] and rows["particle"].tolist() == [2]


def test_per_particle_state_in_continues(tmp_path):
    """``start`` takes the summary of a restart and continues it."""
    case = synth.case_2d(n_time=4)
    numerics = _euler()
    section = {"items": [_crossings("sec", ["line"], [_meridian("m", 5.0)], per_particle=True)]}
    prev = _state([4.99, 4.0], [5.0, 5.0])
    post = prev.replace(lon=np.array([5.01, 4.01]))
    first = _stats(case, tmp_path, section, n_particles=2, planned_steps=8, numerics=numerics)
    _begin(first, case, prev, numerics, 8)
    first.update(prev, post, 2)
    state = {k: v.data for k, v in first.item("sec").state_out().items()}
    assert state["count"][:, 0].tolist() == [1, 0]
    assert state["net"][:, 0].tolist() == [-1, 0]                # direction 1: + side to - side

    second = _stats(case, tmp_path, section, n_particles=2, planned_steps=8, numerics=numerics)
    _begin(second, case, post, numerics, 8)
    second.item("sec").start(second.ctx, state)
    state["count"][0, 0] = 99                                # the item keeps its own copy
    back = post.replace(lon=np.array([4.99, 4.02]))
    second.update(post, back, 5)
    t = _table(second, "sec")
    assert t["count"][:, 0].tolist() == [2, 0]
    assert (t["first_g"][0, 0], t["first_direction"][0, 0]) == (2, 1)
    assert (t["last_g"][0, 0], t["last_direction"][0, 0]) == (5, 0)
    assert t["net"][:, 0].tolist() == [0, 0]
    bad = dict(state, count=np.zeros((3, 1), dtype=np.int64))
    with pytest.raises(ValueError, match="count"):
        second.item("sec").start(second.ctx, bad)
    with pytest.raises(ValueError, match="'net'"):
        second.item("sec").start(second.ctx, {k: v for k, v in state.items() if k != "net"})


# ---------------------------------------------------------------------------
# horizon_crossings
# ---------------------------------------------------------------------------

def test_horizon_by_label_direction_window(tmp_path):
    case = _steady_3d(n_time=8)
    numerics = _numerics_3d()
    dl = _delta(5.0, dt=1800.0)
    # x: reaches the horizon exactly at the end of step 2 (the horizon is its recorded
    # depth there); a: in step 0 it meets the horizon at frac 0.3, in the west box, and
    # the box edge at lon 5 at frac 0.7, so its post-step position is in the east box;
    # e: meets the horizon at frac 0.5 of step 0 in the east box
    lon = [4.6, 5.0 - 0.7 * dl, 5.3]
    lat = [4.5, 5.0, 5.0]
    z = [30.0, 40.8 - 0.3 * 3.6, 40.8 - 0.5 * 3.6]
    init = _state(lon, lat, z)
    rec = _records(case, init, numerics, 6)
    depth = float(rec["z"][2, 0])
    assert rec["z"][1, 0] < depth < 50.0 and depth > 25.0     # between two level depths
    _, _, z0, _, _, z1 = _steps(init, rec)
    np.testing.assert_allclose((depth - z0[0, 1:]) / (z1[0, 1:] - z0[0, 1:]), [0.3, 0.5],
                               atol=1e-9)
    assert rec["lon"][0, 1] > 5.0 > init.lon[1]
    section = {"windows": {"w": {"every_days": 0.0625}},          # three steps each
               "items": [{"name": "h", "type": "horizon_crossings", "depth": depth,
                          "area": {"boxes": {"west": [4.0, 5.0, 4.0, 6.0],
                                             "east": [5.0, 6.0, 4.0, 6.0]}},
                          "by": ["label", "direction", "window"], "window": "w"}]}
    stats = _stats(case, tmp_path, section, n_particles=3, planned_steps=6, numerics=numerics)
    synth.run(case, init, numerics, n_steps=6, stats=stats)
    snap = stats.item("h").commit()
    assert snap["count"].dims == ("label", "direction", "window")
    want = np.zeros((2, 2, 3), dtype=np.int64)
    want[0, 0, 0] = 1               # a, at the interpolated point (west)
    want[0, 0, 1] = 1               # x, once, at the end of step 2 = the start of window 1
    want[1, 0, 0] = 1               # e
    np.testing.assert_array_equal(snap["count"].data, want)
    assert int(snap["outside"].data) == 0
    co = stats.item("h").coords()
    assert co["label"].tolist() == [0, 1] and co["label_name"].tolist() == ["west", "east"]
    assert co["direction"].tolist() == [0, 1] and co["window"].tolist() == [0, 1, 2]
    dims = stats.item("h").coord_dims()
    assert all(dims[k] in snap["count"].dims for k in co)


def test_horizon_area_restricts_without_label(tmp_path):
    case = _steady_3d(n_time=6)
    numerics = _numerics_3d()
    init = _state([4.7, 5.5], [5.0, 5.0], [18.2, 18.2])       # inside / outside the box
    section = {"items": [{"name": "boxed", "type": "horizon_crossings", "depth": 20.0,
                          "area": {"boxes": {"inner": [4.5, 5.0, 4.5, 5.5]}},
                          "by": ["direction"]},
                         {"name": "all", "type": "horizon_crossings", "depth": 20.0,
                          "by": ["direction"]}]}
    stats = _stats(case, tmp_path, section, n_particles=2, planned_steps=4, numerics=numerics)
    synth.run(case, init, numerics, n_steps=4, stats=stats)
    boxed, every = _dense(stats, "boxed"), _dense(stats, "all")
    assert boxed["count"].tolist() == [1, 0] and int(boxed["outside"]) == 1
    assert every["count"].tolist() == [2, 0] and int(every["outside"]) == 0


def test_horizon_area_from_labels(tmp_path):
    case = _steady_3d(n_time=6)
    numerics = _numerics_3d()
    init = _state([4.7, 5.5, 5.2], [5.0, 5.0, 5.8], [18.2, 18.2, 18.2])
    section = {"grids": {"g": {"lonlat": {"lon": [4.0, 6.0, 0.5], "lat": [4.0, 6.0, 0.5]}}},
               "labels": {"sides": {"grid": "g", "boxes": {"w": [4.0, 5.0, 4.0, 5.5],
                                                          "e": [5.0, 6.0, 4.0, 5.5]}}},
               "items": [{"name": "h", "type": "horizon_crossings", "depth": 20.0,
                          "area": {"labels": "sides"}, "by": ["label"]}]}
    stats = _stats(case, tmp_path, section, n_particles=3, planned_steps=4, numerics=numerics)
    synth.run(case, init, numerics, n_steps=4, stats=stats)
    d = _dense(stats, "h")
    assert d["count"].tolist() == [1, 1] and int(d["outside"]) == 1   # the third is north
    assert stats.item("h").coords()["label_name"].tolist() == ["w", "e"]


# ---------------------------------------------------------------------------
# Refusals, the contract, the empty step, threads
# ---------------------------------------------------------------------------

def test_horizon_refused_in_2d(tmp_path):
    case = synth.case_2d(n_time=4)
    section = {"items": [{"name": "h", "type": "horizon_crossings", "depth": 20.0,
                          "by": ["direction"]}]}
    with pytest.raises(ValueError, match=r"items\[0\]\.type: horizon_crossings needs a 3-D run"):
        _stats(case, tmp_path, section, n_particles=1, planned_steps=2, numerics=_euler())


@pytest.mark.parametrize("periodic", ["periodic_lon", "periodic_lat"])
@pytest.mark.parametrize("kind", ["crossings", "horizon_crossings"])
def test_crossing_types_refused_with_periodic(kind, periodic, tmp_path):
    if kind == "crossings":
        case = synth.case_2d(n_time=4)
        item = _crossings("x", ["line"], [_meridian("m", 5.0)])
        numerics = _euler(**{periodic: (3.5, 6.5)})
    else:
        case = synth.case_3d(n_time=4)
        item = {"name": "x", "type": "horizon_crossings", "depth": 20.0, "by": ["direction"]}
        numerics = _numerics_3d(**{periodic: (4.2, 5.8)})
    with pytest.raises(ValueError, match=rf"items\[0\]: a {kind} item .*numerics\.{periodic}"):
        _stats(case, tmp_path, {"items": [item]}, n_particles=1, planned_steps=2,
               numerics=numerics)


def test_multiplicity_is_the_number_of_pieces(tmp_path):
    case = _steady_3d(n_time=4)
    section = {"items": [_crossings("sec", ["line"], [_meridian("m", 5.0), ZIG],
                                    per_particle=True, log=True),
                         _crossings("plain", ["line"], [ZIG]),
                         {"name": "h", "type": "horizon_crossings", "depth": 20.0,
                          "by": ["direction"]}]}
    stats = _stats(case, tmp_path, section, n_particles=3, planned_steps=2,
                   numerics=_numerics_3d())
    sec, plain, hor = stats.item("sec"), stats.item("plain"), stats.item("h")
    ls = stats.inputs.line_sets["sec"]
    assert ls.n_pieces > 50
    assert sec.accumulators()[0].multiplicity == ls.n_pieces
    assert sec.accumulators() == [Accumulator("count", ls.n_pieces, 1),
                                  Accumulator("outside", ls.n_pieces, 1)]
    assert hor.accumulators() == [Accumulator("count", 1, 1), Accumulator("outside", 1, 1)]
    assert sec.state_bytes(1000) == 58 * 1000 * 2 and plain.state_bytes(1000) == 0
    assert hor.state_bytes(1000) == 0
    for item in (sec, plain, hor):
        assert item.window_rule == "event"
    assert sec.type == "crossings" and hor.type == "horizon_crossings"
    assert sec.step_columns == ("first_g", "last_g", "g")
    assert plain.stream_columns() is None and hor.stream_columns() is None


def test_step_without_events(tmp_path):
    case = synth.case_2d(n_time=8)
    init = _state([4.0, 4.5], [4.0, 6.0])                     # the line is never reached
    section = {"items": [_crossings("sec", ["line", "direction"], [_meridian("m", 6.0)],
                                    per_particle=True, log=True),
                         _crossings("quiet", ["line"], [_meridian("m", 6.0)])]}
    numerics = _euler()
    stats = _stats(case, tmp_path, section, n_particles=2, planned_steps=6, numerics=numerics)
    synth.run(case, init, numerics, n_steps=6, stats=stats)
    d = _dense(stats, "sec")
    assert d["count"].shape == (1, 2) and not d["count"].any() and int(d["outside"]) == 0
    rows = stats.item("sec").take_rows()
    assert list(rows) == list(ROW_COLUMNS)
    for k, dtype in ROW_COLUMNS.items():
        assert rows[k].dtype == dtype and rows[k].shape == (0,), k
    t = _table(stats, "sec")
    for name, (dtype, fill) in TABLE.items():
        assert t[name].shape == (2, 1) and t[name].dtype == dtype, name
        assert np.all(np.isnan(t[name])) if np.isnan(fill) else np.all(t[name] == fill), name
    quiet = stats.item("quiet")
    assert quiet.take_rows() is None and quiet.state_out() == {}
    assert quiet.write_open_state() == {}


def test_threads_1_and_8_equal(tmp_path):
    import numba
    case = synth.case_2d(n_time=10, calendar="proleptic_gregorian")
    i = np.arange(60, dtype=np.float64)
    lon = np.concatenate([4.46 + 0.05 * ((i * 0.618034) % 1.0), 4.68 + 0.05 * ((i * 0.381966) % 1.0)])
    lat = np.concatenate([3.6 + 0.8 * ((i * 0.754878) % 1.0), 4.65 + 0.8 * ((i * 0.569840) % 1.0)])
    init = _state(lon, lat)
    section = {"windows": {"w": {"every_days": 0.125}},
               "age_bins": {"a": {"every_days": 0.125, "max_days": 0.5}},
               "items": [_crossings("sec", ["line", "line_segment", "direction", "window", "age"],
                                    [ZIG, VEE, STRAIGHT], window="w", age_bins="a",
                                    per_particle=True, log=True)]}
    numerics = _euler()
    before = numba.get_num_threads()
    results = []
    try:
        for threads in (1, min(8, numba.config.NUMBA_NUM_THREADS)):
            numba.set_num_threads(threads)
            stats = _stats(case, tmp_path, section, n_particles=init.n_particles,
                           planned_steps=8, numerics=numerics)
            synth.run(case, init, numerics, n_steps=8, stats=stats)
            item = stats.item("sec")
            results.append((_dense(stats, "sec"), _table(stats, "sec"), item.take_rows()))
    finally:
        numba.set_num_threads(before)
    (d1, t1, r1), (d8, t8, r8) = results
    for one, many in ((d1, d8), (t1, t8), (r1, r8)):
        assert list(one) == list(many)
        for k in one:
            np.testing.assert_array_equal(one[k], many[k], k)
    assert int(d1["count"].sum()) > 60
    assert r1["g"].size == int(d1["count"].sum() + d1["outside"])
    assert np.any(t1["count"] >= 2)
