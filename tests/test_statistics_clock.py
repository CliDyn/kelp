"""Tests for kelp.statistics.clock: the record clock of the statistics, time
windows, age bins, the follow-up rule, the sampling grid, the cohort table
and the coverage counts (``steps_in_window``).

Pure functions on synthetic numbers; nothing here reads a file.  The time
arithmetic is pinned bit for bit: every statistics time is computed with the
integer part first, ``(t_g0 + (g * direction) * dt) + (frac * dt) * direction``.
"""
import math

import numpy as np
import pytest

from kelp.statistics.clock import (
    AgeBins,
    Coverage,
    StatsClock,
    Windows,
    age_seconds,
    cohort_table,
    follow_up_ok,
    resolve_windows,
    sample_phase,
    sampled,
    steps_in_window,
)
from kelp.statistics.config import (
    AgeBinsSpec,
    CohortSpec,
    ReleaseDepthSpec,
    ReleaseLabelSpec,
    ReleaseTimeSpec,
    WindowSpec,
)
from tests._bitwise import assert_bitwise

DAY = 86400.0
HOUR = 3600.0
DAILY = WindowSpec("daily", every="1D")
MONTHLY = WindowSpec("monthly", every="1M")


def _key(windows: Windows, t):
    """The key of the window holding ``t``, ``None`` outside every window."""
    i = int(windows.index(t))
    return None if i < 0 else int(windows.keys[i])


# ---------------------------------------------------------------------------
# The clock
# ---------------------------------------------------------------------------

def test_step_end_equals_writer_label():
    rng = np.random.default_rng(20261130)
    dts = (60.0, 600.0, 1800.0, 3600.0, 10000.0, 86400.0)
    for _ in range(200):
        t_g0 = float(rng.integers(0, 10**9, endpoint=True))
        dt = float(dts[int(rng.integers(0, len(dts)))])
        g = int(rng.integers(0, 10**6, endpoint=True))
        for direction in (1, -1):
            clock = StatsClock(t_g0, dt, direction)
            label = t_g0 + (g + 1) * dt * direction       # the writer's record label
            assert_bitwise(np.float64(clock.time(g, 1.0)), np.float64(label),
                           f"time({g}, 1.0) t_g0={t_g0} dt={dt} dir={direction}")
            assert_bitwise(np.float64(clock.step_end(g)), np.float64(label),
                           f"step_end({g})")
    # the array form gives the same bits
    t_g0, dt = 123456789.0, 600.0
    gs = rng.integers(0, 10**6, size=500, endpoint=True)
    for direction in (1, -1):
        clock = StatsClock(t_g0, dt, direction)
        labels = np.array([t_g0 + (int(g) + 1) * dt * direction for g in gs])
        assert_bitwise(clock.time(gs, 1.0), labels, "time(array, 1.0)")
        assert_bitwise(clock.step_end(gs), labels, "step_end(array)")


def test_time_integer_part_first():
    f = 0.6399999999999996
    units = "seconds since 2001-01-01 00:00:00"
    a = StatsClock(10000.0, 10000.0, 1, units, "standard")
    b = StatsClock(0.0, 10000.0, 1, units, "standard")
    # the same instant: step 7 of a run started one step later, step 8 of the other
    assert_bitwise(np.float64(a.time(7, f)), np.float64(b.time(8, f)), "time at 7 / 8")
    wa = resolve_windows(DAILY, a, 0, 20)
    wb = resolve_windows(DAILY, b, 0, 21)
    assert _key(wa, a.time(7, f)) == _key(wb, b.time(8, f))
    for frac, key in ((0.63, 20010101), (0.65, 20010102)):
        assert _key(wa, a.time(7, frac)) == key
        assert _key(wb, b.time(8, frac)) == key
    assert_bitwise(age_seconds(7, f, 2, 10000.0), age_seconds(8, f, 3, 10000.0), "age")


def test_event_time_backward():
    clock = StatsClock(86400.0, 3600.0, -1)
    assert clock.time(3, 0.25) == 86400 - 3.25 * 3600
    assert clock.time(0, 0.0) == 86400.0
    assert clock.step_end(0) == 86400.0 - 3600.0


def test_clock_attrs_round_trip():
    t_g0 = 0.1 + 0.2 + 86400.0                  # a value with no short decimal form
    clock = StatsClock(t_g0, 8640.1, -1, "seconds since 2001-01-01 00:00:00", "noleap")
    attrs = clock.to_attrs()
    assert attrs["t_g0_hex"] == float.hex(t_g0)
    assert attrs["direction"] == -1 and attrs["dt"] == 8640.1
    assert attrs["time_units"] == "seconds since 2001-01-01 00:00:00"
    assert attrs["time_calendar"] == "noleap"
    assert StatsClock.from_attrs(attrs) == clock
    # t_g0 is read from the hex text, not from the decimal attribute
    blurred = dict(attrs, t_g0=float(np.float32(t_g0)))
    assert float.hex(StatsClock.from_attrs(blurred).t_g0) == float.hex(t_g0)
    # without a calendar axis the two time keys are absent
    plain = StatsClock(0.0, 3600.0, 1)
    assert "time_units" not in plain.to_attrs() and "time_calendar" not in plain.to_attrs()
    assert StatsClock.from_attrs(plain.to_attrs()) == plain
    assert not plain.has_calendar and clock.has_calendar
    assert plain.integer_valued and not clock.integer_valued
    assert not StatsClock(86400.5, 3600.0, 1).integer_valued
    with pytest.raises(ValueError, match="direction"):
        StatsClock(0.0, 3600.0, 0)


# ---------------------------------------------------------------------------
# Windows
# ---------------------------------------------------------------------------

def test_calendar_day_windows():
    clock = StatsClock(0.0, 3600.0, 1, "seconds since 2001-01-31 00:00:00", "noleap")
    w = resolve_windows(DAILY, clock, 0, 46)
    assert w.kind == "calendar_day" and w.name == "daily"
    assert w.keys.dtype == np.int64 and w.keys.tolist() == [20010131, 20010201]
    assert w.start.tolist() == [0.0, DAY] and w.end.tolist() == [DAY, 2 * DAY]
    assert w.index(clock.time(23, 0.0)) == 0
    assert w.index(clock.step_end(23)) == 1
    assert w.index(clock.step_end(22)) == 0
    got = w.index(np.array([-1.0, 0.0, DAY - 1e-9, DAY, 2 * DAY]))
    assert got.dtype == np.int32 and got.tolist() == [-1, 0, 0, 1, -1]


def test_calendar_month_windows():
    c360 = StatsClock(0.0, 3600.0, 1, "seconds since 2001-01-30 00:00:00", "360_day")
    w = resolve_windows(MONTHLY, c360, 0, 46)
    assert w.kind == "calendar_month"
    assert w.keys.dtype == np.int64 and w.keys.tolist() == [200101, 200102]
    assert w.start[1] == DAY and w.start[0] == -29 * DAY and w.end[1] == 31 * DAY
    noleap = StatsClock(0.0, 3600.0, 1, "seconds since 2000-02-28 00:00:00", "noleap")
    w2 = resolve_windows(MONTHLY, noleap, 0, 46)
    assert w2.keys.tolist() == [200002, 200003]
    assert w2.start[1] == DAY
    assert _key(w2, noleap.step_end(23)) == 200003


def test_calendar_windows_from_year_one():
    # standard and julian have no year zero (the year before 1 is -1); the
    # month stepping must not ask for year 0 for its margin
    for cal in ("standard", "julian", "proleptic_gregorian", "noleap"):
        c = StatsClock(0.0, 3600.0, 1, "seconds since 0001-01-01 00:00:00", cal)
        wm = resolve_windows(MONTHLY, c, 0, 23)
        assert wm.keys.tolist() == [101], cal
        assert wm.start.tolist() == [0.0] and wm.end.tolist() == [31 * DAY], cal
        wd = resolve_windows(DAILY, c, 0, 23)
        assert wd.keys.tolist() == [10101, 10102], cal
    # backward across the start of year 1 on standard: December of the year -1
    back = StatsClock(DAY, 3600.0, -1, "seconds since 0001-01-01 00:00:00", "standard")
    wb = resolve_windows(MONTHLY, back, 0, 47)
    assert wb.keys.size == 2 and wb.keys[-1] == 101
    assert wb.start.tolist() == [-31 * DAY, 0.0] and wb.end.tolist() == [0.0, 31 * DAY]
    assert _key(wb, back.step_end(30)) == int(wb.keys[0])


def test_calendar_windows_need_a_calendar():
    clock = StatsClock(0.0, 3600.0, 1)
    for spec in (DAILY, MONTHLY):
        with pytest.raises(ValueError, match="calendar") as err:
            resolve_windows(spec, clock, 0, 10)
        assert "every: 1D | 1M" in str(err.value) and "calendar axis" in str(err.value)
        with pytest.raises(ValueError, match="calendar axis"):
            resolve_windows(spec, clock, 0, -1)           # an empty range too
    # an ISO origin of a fixed window needs one too
    with pytest.raises(ValueError, match="calendar axis"):
        resolve_windows(WindowSpec("ten", every_days=10.0, origin="2001-01-03T00:00:00"),
                        clock, 0, 10)


def test_backward_window_attribution():
    clock = StatsClock(31 * DAY, 3600.0, -1, "seconds since 2001-01-01 00:00:00", "standard")
    w = resolve_windows(DAILY, clock, 0, 47)
    assert w.keys.tolist() == [20010130, 20010131, 20010201]
    assert _key(w, clock.step_end(0)) == 20010131          # 23:00 the day before
    assert _key(w, clock.step_end(23)) == 20010131         # 00:00 on 31 January
    assert _key(w, clock.step_end(24)) == 20010130


def test_fixed_windows():
    t0 = 5 * DAY + 7 * HOUR                     # the default origin is the first step start
    clock = StatsClock(t0, 3600.0, 1)
    w = resolve_windows(WindowSpec("ten", every_days=10.0), clock, 0, 479)
    assert w.kind == "fixed"
    assert w.keys.dtype == np.int64 and w.keys.tolist() == [0, 1, 2]
    assert w.start[1] == t0 + 10 * DAY and w.end[1] == t0 + 20 * DAY
    assert _key(w, clock.step_end(239)) == 1               # exactly 10 days
    assert _key(w, clock.step_end(238)) == 0
    back = StatsClock(t0, 3600.0, -1)
    wb = resolve_windows(WindowSpec("ten", every_days=10.0), back, 0, 479)
    assert wb.keys.tolist() == [-2, -1, 0]
    assert _key(wb, back.step_end(0)) == -1
    assert _key(wb, back.step_end(239)) == -1
    assert _key(wb, back.step_end(240)) == -2
    # an ISO origin on a calendar axis
    cal = StatsClock(t0, 3600.0, 1, "seconds since 2001-01-01 00:00:00", "noleap")
    wi = resolve_windows(WindowSpec("ten", every_days=10.0, origin="2001-01-03T00:00:00"),
                         cal, 0, 479)
    assert wi.start[0] == 2 * DAY and wi.keys.tolist() == [0, 1, 2]
    assert _key(wi, cal.step_end(0)) == 0
    assert _key(wi, cal.time(0, 0.0) + (7 * DAY - 7 * HOUR)) == 1
    # one membership rule, k = floor((t - origin) / width), also where the
    # nominal bound origin + k * width rounds onto a step end
    fine = StatsClock(DAY, 60.0, 1)
    width = 0.07 * 86400.0
    t = fine.step_end(503)
    assert t == 116640.0 and DAY + 5 * width == 116640.0
    assert math.floor((t - DAY) / width) == 4
    wf = resolve_windows(WindowSpec("w", every_days=0.07), fine, 0, 503)
    assert wf.keys.tolist() == [0, 1, 2, 3, 4]
    assert _key(wf, t) == 4
    ends = fine.step_end(np.arange(504))
    oracle = np.bincount(np.floor((ends - DAY) / width).astype(np.int64), minlength=5)
    assert oracle.tolist() == [100, 101, 101, 101, 101]
    assert steps_in_window([Coverage(0, 503)], fine, wf).tolist() == oracle.tolist()


# ---------------------------------------------------------------------------
# Age, follow-up, sampling
# ---------------------------------------------------------------------------

def test_age_bins_half_open():
    bins = AgeBins.from_spec(AgeBinsSpec("days1", every_days=1.0, max_days=3.0))
    assert bins.n == 3 and bins.edges_days.tolist() == [0.0, 1.0, 2.0, 3.0]
    a = age_seconds(23, 1.0, 0, 3600.0)
    assert a == 86400.0
    # whole steps first: (g - r) * dt + frac * dt; the fraction added to the
    # step count first, ((g - r) + frac) * dt, gives 56400.0 (mutant M2i)
    assert_bitwise(age_seconds(7, 0.6399999999999996, 2, 10000.0),
                   np.float64(56399.99999999999), "age, integer part first")
    assert bins.index(a) == 1
    assert bins.index(86399.0) == 0
    assert bins.index(0.0) == 0
    assert bins.index(3 * DAY) == -1
    assert bins.index(-1.0) == -1
    got = bins.index(np.array([0.0, DAY, 2 * DAY, 3 * DAY - 1.0, 3 * DAY, -0.5]))
    assert got.dtype == np.int32 and got.tolist() == [0, 1, 2, 2, -1, -1]


def test_follow_up_exact_at_step_resolution():
    assert follow_up_ok(239, 480, 3600.0, 10.0) is True
    assert follow_up_ok(240, 480, 3600.0, 10.0) is False


def test_default_sampling_needs_no_grid():
    clock = StatsClock(1800.0, 3600.0, 1)                  # a start at half past the hour
    assert sample_phase(clock, 1, 0.0) == 0
    assert all(sampled(g, 1, 0, 1) for g in range(200))
    with pytest.raises(ValueError):
        sample_phase(clock, 2, 0.0)
    with pytest.raises(ValueError):
        sample_phase(StatsClock(3600.0 + 1e-7, 3600.0, 1), 2, 0.0)   # no tolerance
    # the same start is on the grid of an origin at half past
    assert sample_phase(clock, 2, 1800.0) == 0


def test_sampling_grid():
    clock = StatsClock(5 * 3600.0, 3600.0, 1)
    assert sample_phase(clock, 2, 0.0) == 1
    got = [g for g in range(30) if sampled(g, 2, 1, 1)]
    assert got == [g for g in range(30) if (5 + g + 1) % 2 == 0] == list(range(0, 30, 2))
    back = StatsClock(7 * 3600.0, 3600.0, -1)
    phase = sample_phase(back, 3, 0.0)
    got = [g for g in range(30) if sampled(g, 3, phase, -1)]
    assert got == list(range(0, 30, 3))
    ends = np.array([back.step_end(g) for g in range(30)])
    on_grid = [g for g in range(30) if ends[g] % (3 * 3600.0) == 0.0]
    assert got == on_grid
    # the array form
    assert np.flatnonzero(sampled(np.arange(30), 3, phase, -1)).tolist() == got
    with pytest.raises(ValueError) as err:
        sample_phase(StatsClock(1800.0, 3600.0, 1), 2, 0.0)
    text = str(err.value)
    assert "1800" in text and "3600" in text and "every_steps_origin" in text


# ---------------------------------------------------------------------------
# Cohorts
# ---------------------------------------------------------------------------

def test_cohort_table_by_value():
    clock = StatsClock(0.0, 3600.0, 1)
    rs = np.array([0, 0, 24, 24], dtype=np.int32)
    z = np.array([15.0, 200.0, 15.0, 200.0])
    idx, table = cohort_table(rs, z, None, CohortSpec(("release_time", "release_depth")), clock)
    assert idx.dtype == np.int32 and idx.tolist() == [0, 1, 2, 3]
    assert list(table) == ["release_step", "release_depth", "release_time"]
    assert table["release_step"].dtype == np.int64
    assert table["release_step"].tolist() == [0, 0, 24, 24]
    assert table["release_depth"].dtype == np.float64
    assert table["release_depth"].tolist() == [15.0, 200.0, 15.0, 200.0]
    assert table["release_time"].tolist() == [0.0, 0.0, 86400.0, 86400.0]
    # the particle order and the order of `by` do not change the table
    perm = np.array([3, 1, 0, 2])
    idx2, table2 = cohort_table(rs[perm], z[perm], None,
                                CohortSpec(("release_depth", "release_time")), clock)
    assert idx2.tolist() == idx[perm].tolist()
    assert {k: v.tolist() for k, v in table2.items()} == {k: v.tolist() for k, v in table.items()}
    # bins of release depth: the lower edge of the bin
    spec = CohortSpec(("release_time", "release_depth"),
                      release_depth=ReleaseDepthSpec((0.0, 100.0, 350.0)))
    idx, table = cohort_table(rs, z, None, spec, clock)
    assert table["release_depth"].tolist() == [0.0, 100.0, 0.0, 100.0]
    assert idx.tolist() == [0, 1, 2, 3]
    idx, table = cohort_table(rs, np.array([15.0, 200.0, 15.0, 400.0]), None, spec, clock)
    assert idx.tolist() == [0, 1, 2, -1]
    assert table["release_depth"].tolist() == [0.0, 100.0, 0.0]
    # a release before the run's first step is the cohort of step 0
    idx, table = cohort_table(np.array([-1, 0, 3]), None, None,
                              CohortSpec(("release_time",)), clock)
    assert idx.tolist() == [0, 0, 1] and table["release_step"].tolist() == [0, 3]
    # release labels: -1 is no cohort
    idx, table = cohort_table(None, None, np.array([3, -1, 3, 5]),
                              CohortSpec(("release_label",), release_label=ReleaseLabelSpec("s")),
                              clock)
    assert idx.tolist() == [0, -1, 0, 1]
    assert table["release_label"].dtype == np.int32 and table["release_label"].tolist() == [3, 5]
    # no particle: an empty table of the right columns
    idx, table = cohort_table(np.zeros(0, np.int32), np.zeros(0), None,
                              CohortSpec(("release_time", "release_depth")), clock)
    assert idx.shape == (0,) and table["release_step"].shape == (0,)


def test_cohort_bins_days():
    clock = StatsClock(7200.0, 3600.0, 1)                  # the default origin is t_g0
    spec = CohortSpec(("release_time",), release_time=ReleaseTimeSpec(5.0))
    idx, table = cohort_table(np.array([0, 119, 120]), None, None, spec, clock)
    assert table["release_bin"].dtype == np.int64 and table["release_bin"].tolist() == [0, 1]
    assert idx.tolist() == [0, 0, 1]
    assert "release_step" not in table and "release_time" not in table
    back = StatsClock(7200.0, 3600.0, -1)
    idx, table = cohort_table(np.array([0, 1]), None, None, spec, back)
    assert table["release_bin"].tolist() == [-1, 0] and idx.tolist() == [1, 0]
    # an ISO origin on a calendar axis
    cal = StatsClock(7200.0, 3600.0, 1, "seconds since 2001-01-01 00:00:00", "standard")
    iso = CohortSpec(("release_time",),
                     release_time=ReleaseTimeSpec(5.0, origin="2000-12-31T00:00:00"))
    # T_rel - origin = 2 h + 1 d + r h: bin 1 starts at r = 94
    idx, table = cohort_table(np.array([0, 93, 94]), None, None, iso, cal)
    assert table["release_bin"].tolist() == [0, 1] and idx.tolist() == [0, 0, 1]


# ---------------------------------------------------------------------------
# Coverage
# ---------------------------------------------------------------------------

def test_steps_in_window_union():
    clock = StatsClock(0.0, 3600.0, 1, "seconds since 2001-01-01 00:00:00", "standard")
    w72 = resolve_windows(DAILY, clock, 0, 71)
    got = steps_in_window([Coverage(0, 47), Coverage(0, 47, rebase=24)], clock, w72)
    assert got.dtype == np.int64 and got.tolist() == [23, 24, 24, 1]
    w48 = resolve_windows(DAILY, clock, 0, 47)
    assert steps_in_window([Coverage(0, 47), Coverage(0, 47)], clock, w48).tolist() == [23, 24, 1]
    assert steps_in_window([Coverage(0, 47, every_steps=2, phase=0)],
                           clock, w48).tolist() == [11, 12, 1]
    w24 = resolve_windows(DAILY, clock, 0, 23)
    assert steps_in_window([Coverage(0, 47, last_counted_g=23)], clock, w24).tolist() == [23, 1]
    assert steps_in_window([Coverage(0, 47)], clock, w48, from_g=24).tolist() == [0, 23, 1]
    # sampling and the cutoff act on each coverage's own steps, then the
    # rebase, then from_g (a filter after the rebase, mutant M2j: [0, 8, 0, 0])
    back = StatsClock(0.0, 3600.0, -1, "seconds since 2001-02-01 00:00:00", "standard")
    wb = resolve_windows(DAILY, back, 0, 71)
    assert wb.keys.tolist() == [20010129, 20010130, 20010131, 20010201]
    covs = [Coverage(0, 47, 3, 1, 42), Coverage(0, 47, 3, 0, last_counted_g=42, rebase=25)]
    assert steps_in_window(covs, back, wb, from_g=32).tolist() == [7, 5, 0, 0]
    # an empty leg covers nothing
    assert steps_in_window([Coverage(10, 9)], clock, w48).tolist() == [0, 0, 0]
    assert steps_in_window([], clock, w48).tolist() == [0, 0, 0]


def test_cohort_table_empty_columns_own_their_data():
    # every particle without a cohort: zero-length columns of the column types
    # that own their data (no view into a particle-length array)
    clock = StatsClock(0.0, 3600.0, 1)
    n = 1000
    spec = CohortSpec(("release_time", "release_depth", "release_label"),
                      release_label=ReleaseLabelSpec("s"))
    idx, table = cohort_table(np.arange(n), np.full(n, 5.0), np.full(n, -1), spec, clock)
    assert (idx == -1).all()
    assert list(table) == ["release_step", "release_depth", "release_label", "release_time"]
    dtypes = {"release_step": np.int64, "release_depth": np.float64, "release_label": np.int32,
              "release_time": np.float64}
    for name, col in table.items():
        assert col.shape == (0,) and col.dtype == dtypes[name], name
        assert col.base is None, f"{name} is a view of an array of {col.base.size} entries"
    spec = CohortSpec(("release_time",), release_time=ReleaseTimeSpec(1.0))
    _, table = cohort_table(np.arange(3), None, None, spec, clock)
    assert table["release_bin"].base is None
