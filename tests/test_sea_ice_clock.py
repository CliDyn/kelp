"""The clock of a pure-ice run: the declared clock, the header pass over the
source stamps and their time bounds, the cadence measured on the source
stamps, and the cumulative clock of discrete mode.

Every dataset is built in memory with a CF time coordinate and decoded by
xarray, as a reader's opener decodes it.  Each test names the mutant that
turns it red.
"""

from __future__ import annotations

import dataclasses
import datetime
import types

import cftime
import numpy as np
import pytest
import xarray as xr

from kelp.engine.primary_ice import (
    SourceAxis,
    bounds_check,
    cadence_decision,
    cadence_warning,
    calendar_form,
    check_discrete_clock,
    clock_text,
    records_read,
    source_axis,
)

DAY = 86400.0


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _ds(dates, calendar="standard", units="days since 2005-01-01", bounds=None,
        decode=True):
    """A one-variable dataset whose ``time`` coordinate holds ``dates``
    (``(y, m, d, H, M, S)`` tuples) encoded with ``units`` and ``calendar``;
    ``bounds``: ``(lower, upper)`` date tuples per record, written as a CF
    ``time_bnds`` variable named by the coordinate's ``bounds`` attribute."""
    cdates = [cftime.datetime(*d, calendar=calendar) for d in dates]
    nums = np.asarray(cftime.date2num(cdates, units, calendar=calendar), dtype=np.float64)
    attrs = {"units": units, "calendar": calendar}
    if bounds is not None:
        attrs["bounds"] = "time_bnds"
    ds = xr.Dataset({"uice": ("time", np.zeros(len(dates)))},
                    coords={"time": ("time", nums, attrs)})
    if bounds is not None:
        lo = cftime.date2num([cftime.datetime(*b[0], calendar=calendar) for b in bounds],
                             units, calendar=calendar)
        hi = cftime.date2num([cftime.datetime(*b[1], calendar=calendar) for b in bounds],
                             units, calendar=calendar)
        ds["time_bnds"] = (("time", "nv"), np.stack([lo, hi], axis=1).astype(np.float64))
    return xr.decode_cf(ds) if decode else ds


def _days(start, n, step_days=1.0, calendar="standard"):
    """``n`` date tuples from ``start`` every ``step_days`` days in ``calendar``."""
    t0 = cftime.datetime(*start, calendar=calendar)
    out = []
    for k in range(n):
        t = t0 + datetime.timedelta(days=step_days * k)
        out.append((t.year, t.month, t.day, t.hour, t.minute, t.second))
    return out


def _daily_noleap(y, m, d, n):
    """Daily date labels counted in a 365-day year: ``n`` stamps at 12:00 from
    ``y-m-d`` stepping through a 365-day year (29 February never named)."""
    out = []
    for _ in range(n):
        out.append((y, m, d, 12, 0, 0))
        d += 1
        if d > [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][m - 1]:
            d, m = 1, m + 1
            if m > 12:
                m, y = 1, y + 1
    return out


def _cadence(sources, indices=None):
    axis = source_axis(sources)
    if indices is None:
        indices = np.arange(axis.seconds.size)
    return cadence_decision(axis, np.asarray(indices))


# ---------------------------------------------------------------------------
# 1. the cadence table
# ---------------------------------------------------------------------------

_MONTH_STARTS_2005 = [(2005, m, 1, 0, 0, 0) for m in range(1, 13)]

_CADENCE_ROWS = [
    # daily means, 365 records
    ("daily_365", lambda: [("a.nc", _ds(_days((2005, 1, 1, 12, 0, 0), 365)))], "accept"),
    # 6-hourly
    ("six_hourly", lambda: [("a.nc", _ds(_days((2005, 1, 1, 0, 0, 0), 101, 0.25)))], "accept"),
    # monthly means
    ("monthly", lambda: [("a.nc", _ds(_MONTH_STARTS_2005))], 31),
    # daily with one missing day after record 100
    ("missing_day", lambda: [("a.nc", _ds(
        _days((2005, 1, 1, 12, 0, 0), 101) + _days((2005, 4, 13, 12, 0, 0), 101)))], "refuse"),
    # yearly files: daily, then 12-hourly
    ("daily_then_12h", lambda: [
        ("y2005.nc", _ds(_days((2005, 1, 1, 0, 0, 0), 365))),
        ("y2006.nc", _ds(_days((2006, 1, 1, 0, 0, 0), 731, 0.5), units="days since 2006-01-01"))],
     "refuse"),
    # 5-day means
    ("five_day", lambda: [("a.nc", _ds(_days((2005, 1, 3, 0, 0, 0), 73, 5.0)))], 5),
    # monthly means, 360-day calendar
    ("monthly_360", lambda: [("a.nc", _ds([(2005, m, 1, 0, 0, 0) for m in range(1, 13)],
                                          calendar="360_day"))], 30),
    # noleap daily across 28 February 2004 (a leap year in the standard calendar)
    ("noleap_feb", lambda: [("a.nc", _ds(_daily_noleap(2004, 2, 20, 20), calendar="noleap",
                                         units="days since 2004-01-01"))], "accept"),
    # standard calendar, 29 February 2004 missing
    ("standard_feb_gap", lambda: [("a.nc", _ds(_daily_noleap(2004, 2, 20, 20),
                                               units="days since 2004-01-01"))], "refuse"),
    # intervals 86 340, 86 280, 86 400 s: a spread of 120 s
    ("spread_120s", lambda: [("a.nc", _ds([(2005, 1, 1, 0, 0, 0), (2005, 1, 1, 23, 59, 0),
                                           (2005, 1, 2, 23, 57, 0), (2005, 1, 3, 23, 57, 0)]))],
     "refuse"),
]


@pytest.mark.parametrize("name, build, expected", _CADENCE_ROWS, ids=[r[0] for r in _CADENCE_ROWS])
def test_cadence_table(name, build, expected):
    """The cadence rows of the preflight table: daily and 6-hourly accepted;
    5-day, monthly and 360-day monthly too, with their longest interval in
    days; a missing day, daily then 12-hourly, a standard-calendar 29 February gap and intervals of 86 340, 86 280,
    86 400 s refused; ``noleap`` daily stamps across 28 February 2004
    accepted (86 400 s in their own calendar; coerced to the standard
    calendar the interval is 172 800 s).

    Mutant: the spread measured against the first interval -> red on
    ``spread_120s`` (|86 280 - 86 340| = 60 passes).  Mutant: stamps coerced
    to the Gregorian calendar -> red on ``noleap_feb``.
    """
    sources = build()
    if expected != "refuse":
        cad, n = _cadence(sources)
        assert n == source_axis(sources).seconds.size
        assert cad in ((DAY, DAY / 4) if expected == "accept" else (expected * DAY,))
    else:
        with pytest.raises(ValueError):
            _cadence(sources)


def test_cadence_messages_name_records_and_stamps():
    """The refusal names the largest interval (the first one on a tie), its
    two records with their stamps; a spread refusal names the smallest
    interval too.

    Intervals 86 340, 86 280,
    86 400 s: the largest 86 400 s between records 2 and 3, the smallest
    86 280 s between records 1 and 2.  A missing day after record 100:
    172 800 s between records 100 and 101.
    """
    with pytest.raises(ValueError) as e:
        _cadence(_CADENCE_ROWS[-1][1]())
    msg = str(e.value)
    assert "86400 s between record 2 (2005-01-02T23:57:00) and record 3 (2005-01-03T23:57:00)" in msg
    assert "86280 s between record 1 (2005-01-01T23:59:00) and record 2 (2005-01-02T23:57:00)" in msg

    with pytest.raises(ValueError) as e:
        _cadence(_CADENCE_ROWS[3][1]())
    msg = str(e.value)
    assert "172800 s" in msg
    assert "record 100 (2005-04-11T12:00:00)" in msg
    assert "record 101 (2005-04-13T12:00:00)" in msg


def test_cadence_noleap_in_its_own_calendar():
    """``noleap`` stamps 2004-02-28 12:00 and 2004-03-01 12:00 are one day
    apart in their calendar; the same labels in the standard calendar are two.

    Mutant: stamps coerced to the Gregorian calendar -> red (172 800 s).
    """
    axis = source_axis([("a.nc", _ds(_daily_noleap(2004, 2, 20, 20), calendar="noleap",
                                     units="days since 2004-01-01"))])
    assert axis.labels[8] == "2004-02-28T12:00:00"
    assert axis.labels[9] == "2004-03-01T12:00:00"
    assert np.all(np.diff(axis.seconds) == DAY)
    std = source_axis([("a.nc", _ds(_daily_noleap(2004, 2, 20, 20), units="days since 2004-01-01"))])
    assert std.seconds[9] - std.seconds[8] == 2 * DAY


# ---------------------------------------------------------------------------
# 2. the cadence on the source stamps, not on the shifted axis
# ---------------------------------------------------------------------------


def test_cadence_on_source_stamps_six_hourly_gap():
    """Six-hourly source stamps at hours 0, 6, 18, 24 (the record of hour 12
    missing).  On the source stamps the records the run needs are refused,
    naming records 1 and 2 (43 200 s apart): with records 0-3 and with
    records 1-3.  The midpoint shift of end-stamped means places them at
    -3, 3, 12, 21 h; over records 1-3 that axis is 9 h, 9 h apart, which the
    same rule accepts — the gap is gone, which is why the source stamps are
    used.

    Mutant: the cadence measured on the midpoint-shifted axis -> red (records
    1-3 accepted).
    """
    hours = [(2005, 1, 1, 0, 0, 0), (2005, 1, 1, 6, 0, 0), (2005, 1, 1, 18, 0, 0),
             (2005, 1, 2, 0, 0, 0)]
    axis = source_axis([("a.nc", _ds(hours))])
    np.testing.assert_array_equal(axis.seconds, [0.0, 21600.0, 64800.0, 86400.0])
    for needed in ([0, 1, 2, 3], [1, 2, 3]):
        with pytest.raises(ValueError) as e:
            cadence_decision(axis, np.asarray(needed))
        msg = str(e.value)
        assert "43200 s between record 1 (2005-01-01T06:00:00) and record 2 (2005-01-01T18:00:00)" in msg

    from kelp.readers import _shift_to_midpoints
    shifted_s = _shift_to_midpoints(axis.seconds)
    np.testing.assert_array_equal(shifted_s / 3600.0, [-3.0, 3.0, 12.0, 21.0])
    shifted = SourceAxis(seconds=shifted_s, labels=axis.labels, files=axis.files, widths=None)
    assert cadence_decision(shifted, np.asarray([1, 2, 3])) == (32400.0, 3)


# ---------------------------------------------------------------------------
# 3. at least one interval
# ---------------------------------------------------------------------------


def test_cadence_needs_two_records():
    """One record cannot establish a cadence and is refused; a one-step
    interpolation run reads its two bracket records, which can.

    Mutant: no minimum record count -> red (one record accepted, or a
    ``max`` of an empty array).
    """
    one = source_axis([("a.nc", _ds([(2005, 1, 1, 12, 0, 0)]))])
    with pytest.raises(ValueError, match="^the ice cadence cannot be established from one record$"):
        cadence_decision(one, np.asarray([0]))

    sources = [("a.nc", _ds(_days((2005, 1, 1, 12, 0, 0), 10)))]
    axis = source_axis(sources)
    ft = axis.seconds.copy()
    for dt in (DAY, 3600.0):
        idx = records_read(temporal_interp=True, start_idx=0, sim_time_start=None,
                           file_times=ft, n_steps=1, dt=dt, time_dir=1)
        np.testing.assert_array_equal(idx, [0, 1])
        assert cadence_decision(axis, idx) == (DAY, 2)


# ---------------------------------------------------------------------------
# 4. the header pass over yearly files
# ---------------------------------------------------------------------------


def test_source_axis_yearly_files():
    """Two yearly files with their own epochs (``days since 2005-01-01`` and
    ``days since 2006-01-01``, standard calendar), daily stamps at 23:15 (the
    end of the CORE2 daily windows): one continuous axis of 730 records in
    seconds after the first stamp, record ``k`` of the second file is merged
    record ``365 + k``, labels in the calendar.  A ``noleap`` file: 2004 has
    365 days, record 59 is 1 March.  An undecoded source (numbers with CF
    units) gives the same axis as the decoded one.  A source without a
    ``time`` dimension, and a file in another calendar, are refused naming
    the path.

    Mutant: each file's seconds counted from its own epoch -> red
    (``seconds[365]`` 0 instead of 365 days).
    """
    f5 = _ds(_days((2005, 1, 1, 23, 15, 0), 365), units="days since 2005-01-01")
    f6 = _ds(_days((2006, 1, 1, 23, 15, 0), 365), units="days since 2006-01-01")
    axis = source_axis([("p2005.nc", f5), ("p2006.nc", f6)])
    assert axis.seconds.dtype == np.float64
    np.testing.assert_array_equal(axis.seconds, np.arange(730) * DAY)
    assert axis.files == (("p2005.nc", 0, 365), ("p2006.nc", 365, 365))
    assert axis.labels[0] == "2005-01-01T23:15:00"
    assert axis.labels[364] == "2005-12-31T23:15:00"
    assert axis.labels[365] == "2006-01-01T23:15:00"
    assert len(axis.labels) == 730
    assert axis.widths is None

    raw = source_axis([("p2005.nc", _ds(_days((2005, 1, 1, 23, 15, 0), 365), decode=False)),
                       ("p2006.nc", _ds(_days((2006, 1, 1, 23, 15, 0), 365),
                                        units="days since 2006-01-01", decode=False))])
    np.testing.assert_array_equal(raw.seconds, axis.seconds)
    assert raw.labels == axis.labels

    nl = source_axis([("nl.nc", _ds(_days((2004, 1, 1, 12, 0, 0), 365, calendar="noleap"),
                                    calendar="noleap", units="days since 2004-01-01"))])
    assert nl.labels[59] == "2004-03-01T12:00:00"
    assert nl.labels[-1] == "2004-12-31T12:00:00"
    np.testing.assert_array_equal(nl.seconds, np.arange(365) * DAY)

    no_time = xr.Dataset({"uice": ("x", np.zeros(3))})
    with pytest.raises(ValueError, match="nt.nc"):
        source_axis([("p2005.nc", f5), ("nt.nc", no_time)])
    with pytest.raises(ValueError, match="nl.nc.*calendar"):
        source_axis([("p2005.nc", f5),
                     ("nl.nc", _ds(_days((2006, 1, 1, 12, 0, 0), 3, calendar="noleap"),
                                   calendar="noleap", units="days since 2006-01-01"))])


# ---------------------------------------------------------------------------
# 5. bounds unlike the cadence
# ---------------------------------------------------------------------------


def test_bounds_width_unlike_cadence():
    """Daily means stamped at the end of their day with CF time bounds; the
    first window is 12 h (a segment that began at noon): refused naming
    record 0, its stamp and both bounds.  Full-day bounds are accepted; a
    needed range that starts after the short window is accepted.  A source
    without bounds: ``widths is None`` and nothing is checked (the run
    treats the first record as a full window).  A second file without
    bounds after one with them: its widths are NaN and not checked.

    Mutant: bounds ignored -> red (the 12-h window accepted).
    """
    stamps = _days((2005, 1, 2, 0, 0, 0), 10)
    full = [(_days((2005, 1, 1, 0, 0, 0), 10)[k], s) for k, s in enumerate(stamps)]
    short = [((2005, 1, 1, 12, 0, 0), stamps[0])] + full[1:]

    axis = source_axis([("a.nc", _ds(stamps, bounds=short))])
    np.testing.assert_array_equal(axis.widths, [43200.0] + [DAY] * 9)
    cad, n = cadence_decision(axis, np.arange(10))
    assert (cad, n) == (DAY, 10)
    with pytest.raises(ValueError) as e:
        bounds_check(axis, np.arange(10), cad)
    msg = str(e.value)
    assert "record 0 (2005-01-02T00:00:00)" in msg
    assert "2005-01-01T12:00:00" in msg and "2005-01-02T00:00:00" in msg
    assert "43200 s" in msg
    bounds_check(axis, np.arange(1, 10), cad)

    good = source_axis([("a.nc", _ds(stamps, bounds=full))])
    bounds_check(good, np.arange(10), DAY)

    bare = source_axis([("a.nc", _ds(stamps))])
    assert bare.widths is None
    bounds_check(bare, np.arange(10), DAY)

    stamps2 = _days((2005, 1, 12, 0, 0, 0), 5)
    mixed = source_axis([("a.nc", _ds(stamps, bounds=full)), ("b.nc", _ds(stamps2))])
    assert mixed.widths.shape == (15,)
    assert np.all(np.isnan(mixed.widths[10:]))
    bounds_check(mixed, np.arange(15), DAY)


# ---------------------------------------------------------------------------
# 6. the records a run reads
# ---------------------------------------------------------------------------


def test_records_read_both_modes():
    """Interpolation mode: every record of every bracket from the first
    step's to the last step's, the arrival record included, in travel order;
    discrete mode: each step's record and its next one; both clipped to the
    axis.

    6-hourly axis (records every 21 600 s), dt = 3 600 s: forward from
    record 0 over 30 steps ends ON record 5 -> 0..5; 31 steps -> 0..6; from
    10 800 s over 6 steps (end 32 400 s) -> 0, 1, 2; backward from record 10
    over 30 steps -> 10..5; backward from 205 200 s over 6 steps (end
    183 600 s) -> 10, 9, 8.  Daily axis of 10 records, discrete: forward
    from 3 over 5 steps -> 3..8; backward from 3 over 5 steps -> 3..0; from
    7 over 5 steps -> 7..9; interpolation past the end -> clipped to 9.

    Mutant: the arrival record left out -> red (0..4 for a run ending on
    record 5, 0..5 for 31 steps).
    """
    six = np.arange(41) * 21600.0
    kw = dict(temporal_interp=True, file_times=six, dt=3600.0)
    np.testing.assert_array_equal(
        records_read(start_idx=0, sim_time_start=None, n_steps=30, time_dir=1, **kw), range(6))
    np.testing.assert_array_equal(
        records_read(start_idx=0, sim_time_start=None, n_steps=31, time_dir=1, **kw), range(7))
    np.testing.assert_array_equal(
        records_read(start_idx=0, sim_time_start=10800.0, n_steps=6, time_dir=1, **kw), [0, 1, 2])
    np.testing.assert_array_equal(
        records_read(start_idx=10, sim_time_start=None, n_steps=30, time_dir=-1, **kw),
        [10, 9, 8, 7, 6, 5])
    np.testing.assert_array_equal(
        records_read(start_idx=10, sim_time_start=205200.0, n_steps=6, time_dir=-1, **kw),
        [10, 9, 8])

    daily = np.arange(10) * DAY
    dkw = dict(temporal_interp=False, sim_time_start=None, file_times=daily, dt=DAY)
    np.testing.assert_array_equal(records_read(start_idx=3, n_steps=5, time_dir=1, **dkw),
                                  [3, 4, 5, 6, 7, 8])
    np.testing.assert_array_equal(records_read(start_idx=3, n_steps=5, time_dir=-1, **dkw),
                                  [3, 2, 1, 0])
    np.testing.assert_array_equal(records_read(start_idx=7, n_steps=5, time_dir=1, **dkw),
                                  [7, 8, 9])
    np.testing.assert_array_equal(
        records_read(temporal_interp=True, start_idx=6, sim_time_start=None, file_times=daily,
                     n_steps=10, dt=DAY, time_dir=1), [6, 7, 8, 9])


# ---------------------------------------------------------------------------
# 7. the cumulative discrete clock
# ---------------------------------------------------------------------------


def test_discrete_clock_cumulative():
    """Discrete mode labels step boundary ``g`` by ``T(start) + g·dir·|dt|``
    and reads record ``start + g·dir``.

    Daily records: dt = 86 400 s over 200 boundaries accepted.  dt =
    86 399 s: every interval is within 1 s of dt (the legacy per-axis check
    accepts it), but the labels drift by 1 s per boundary and pass
    ``max(0.1, 1e-3·86 399) = 86.399`` s at boundary 87: refused there, 87 s
    off; backward from record 299 the same at boundary 87, record 212.  A
    2-day gap after record 100: a run reading records 0..100 is accepted
    (the legacy whole-axis check refuses that axis as irregular); a run over
    150 steps is refused at boundary 101, 86 400 s off; backward from record
    150 over 49 steps (down to record 101) accepted, over 50 steps refused
    at boundary 50 (record 100).

    Mutant: a per-interval check -> red on dt = 86 399 (accepted).  Mutant:
    the whole axis checked -> red on the gap after the run (refused).
    """
    from kelp.tracking import _check_discrete_dt

    daily = np.arange(300) * DAY
    check_discrete_clock(daily, None, start_idx=0, n_steps=200, dt=DAY, time_dir=1)

    assert np.all(np.abs(np.diff(daily) - 86399.0) <= 1.0)
    _check_discrete_dt(86399.0, False, None, daily)          # legacy: accepted
    labels = [f"L{k}" for k in range(300)]
    with pytest.raises(ValueError) as e:
        check_discrete_clock(daily, labels, start_idx=0, n_steps=200, dt=86399.0, time_dir=1)
    assert str(e.value) == (
        "discrete mode advances one record per step: record 87 (L87) is 87 s off the step "
        "grid at boundary 87; set numerics.dt to the record interval, or "
        "numerics.temporal_interp: true")
    with pytest.raises(ValueError) as e:
        check_discrete_clock(daily, None, start_idx=299, n_steps=200, dt=86399.0, time_dir=-1)
    assert str(e.value).startswith(
        "discrete mode advances one record per step: record 212 (18316800 s) is 87 s off "
        "the step grid at boundary 87;")

    gap = np.where(np.arange(300) <= 100, np.arange(300), np.arange(300) + 1) * DAY
    with pytest.raises(ValueError, match="irregular"):
        _check_discrete_dt(DAY, False, None, gap)             # legacy: the whole axis
    check_discrete_clock(gap, None, start_idx=0, n_steps=100, dt=DAY, time_dir=1)
    with pytest.raises(ValueError, match="record 101 .* is 86400 s off the step grid at boundary 101;"):
        check_discrete_clock(gap, None, start_idx=0, n_steps=150, dt=DAY, time_dir=1)
    check_discrete_clock(gap, None, start_idx=150, n_steps=49, dt=DAY, time_dir=-1)
    with pytest.raises(ValueError, match="record 100 .* is 86400 s off the step grid at boundary 50;"):
        check_discrete_clock(gap, None, start_idx=150, n_steps=50, dt=DAY, time_dir=-1)

    # a run reaching past the axis end checks only the records on the axis
    check_discrete_clock(daily, None, start_idx=250, n_steps=100, dt=DAY, time_dir=1)


def test_discrete_clock_tolerance_floor():
    """The tolerance is ``max(0.1 s, 1e-3·|dt|)``: with dt = 60 s on
    one-minute records, a record 0.09 s off passes and one 0.11 s off is
    refused.

    Mutant: tolerance 1e-3·|dt| alone (0.06 s) -> red on 0.09 s.
    """
    t = np.arange(20) * 60.0
    t[5] += 0.09
    check_discrete_clock(t, None, start_idx=0, n_steps=19, dt=60.0, time_dir=1)
    t[5] += 0.02
    with pytest.raises(ValueError, match="record 5 .* at boundary 5;"):
        check_discrete_clock(t, None, start_idx=0, n_steps=19, dt=60.0, time_dir=1)


# ---------------------------------------------------------------------------
# 8. the declared clock
# ---------------------------------------------------------------------------


def test_clock_text():
    """The three declared clocks in words; no clock declared is refused
    with the three cases.

    Mutant: the stamp options checked after ``time_averaging`` -> no red
    (the two never appear together in a run); mutant: no refusal -> red.
    """
    from kelp.core.config import DataConfig

    assert clock_text(DataConfig(time_averaging="mean")) == (
        "time_averaging: mean (end-stamped means at window midpoints)")
    assert clock_text(DataConfig(time_averaging="instant")) == "time_averaging: instant"
    assert clock_text(DataConfig(time_stamp="start", time_window="calendar_day")) == (
        "time_stamp: start, time_window: calendar_day (each record at its window centre)")
    assert clock_text(DataConfig(time_stamp="centre", time_window="calendar_day",
                                 time_offset="-1 h")) == (
        "time_stamp: centre, time_window: calendar_day, time_offset: -1 h "
        "(each record at its window centre)")
    with pytest.raises(ValueError) as e:
        clock_text(DataConfig())
    assert str(e.value) == (
        "pure ice needs a declared clock: end-stamped means (e.g. FESOM2 output stamped at the end "
        "of the day) -> data.time_averaging: mean; means stamped at the window centre -> "
        "data.time_stamp: centre and data.time_window: calendar_day; means stamped at the window "
        "start -> data.time_stamp: start and data.time_window: calendar_day")
    assert clock_text(types.SimpleNamespace(time_averaging="instant")) == "time_averaging: instant"


# ---------------------------------------------------------------------------
# the mixed Julian/Gregorian standard calendar
# ---------------------------------------------------------------------------


@pytest.mark.filterwarnings("ignore:Unable to decode time axis")
@pytest.mark.parametrize("dates", [
    [(100, 2, 27, 12, 0, 0), (100, 2, 28, 12, 0, 0), (100, 2, 29, 12, 0, 0), (100, 3, 1, 12, 0, 0)],
    [(1500, 2, 27, 12, 0, 0), (1500, 2, 28, 12, 0, 0), (1500, 2, 29, 12, 0, 0),
     (1500, 3, 1, 12, 0, 0)],
    [(1582, 10, 3, 12, 0, 0), (1582, 10, 4, 12, 0, 0), (1582, 10, 15, 12, 0, 0),
     (1582, 10, 16, 12, 0, 0)],
], ids=["year_0100_leap_day", "year_1500_leap_day", "reform_1582"])
def test_standard_calendar_before_the_reform(dates):
    """The CF ``standard`` calendar is Julian before 15 October 1582: 29
    February 100 and 1500 exist, and 4 October 1582 is followed by 15
    October.  Daily stamps across these dates are 86 400 s apart in the axis'
    own calendar and the cadence is accepted, decoded (cftime values from
    xarray) and undecoded (numbers with CF units) alike; the labels keep the
    calendar's dates.

    Mutant: standard-calendar stamps converted to proleptic Gregorian
    datetimes -> red (29 February 100 / 1500 does not exist there: ``day is
    out of range for month``; 4 -> 15 October 1582 is 950 400 s and refused).
    """
    units = "days since 0001-01-01"
    for decode in (True, False):
        axis = source_axis([("a.nc", _ds(dates, units=units, decode=decode))])
        np.testing.assert_array_equal(np.diff(axis.seconds), [DAY] * 3)
        assert cadence_decision(axis, np.arange(4)) == (DAY, 4)
        assert axis.labels[2] == "%04d-%02d-%02dT12:00:00" % dates[2][:3]


def test_datetime64_takes_the_coordinate_calendar():
    """A file decoded to ``datetime64`` and the next file decoded to cftime
    values (a date past the ``datetime64[ns]`` range, or an opener with
    cftime) belong to one axis when the coordinate's calendar is the same:
    ``proleptic_gregorian`` maps the ``datetime64`` values to proleptic
    Gregorian cftime dates, ``standard`` to the mixed calendar.  Daily
    stamps across the two files are 86 400 s apart; a ``datetime64`` file
    next to a cftime file of another calendar is refused.

    Mutant: ``datetime64`` always mapped to the standard calendar -> red
    (the proleptic pair refused: ``the time axis calendar ... differs``).
    """
    for cal, cls in (("proleptic_gregorian", cftime.DatetimeProlepticGregorian),
                     ("standard", cftime.DatetimeGregorian)):
        a = _ds([(2261, 12, 30, 12, 0, 0), (2261, 12, 31, 12, 0, 0)], calendar=cal,
                units="days since 2261-01-01")
        assert np.issubdtype(a["time"].values.dtype, np.datetime64)
        b = xr.Dataset({"uice": ("time", np.zeros(2))},
                       coords={"time": ("time", np.array([cls(2262, 1, 1, 12), cls(2262, 1, 2, 12)],
                                                         dtype=object))})
        axis = source_axis([("a.nc", a), ("b.nc", b)])
        np.testing.assert_array_equal(axis.seconds, np.arange(4) * DAY)
        assert axis.labels[2] == "2262-01-01T12:00:00"
    a = _ds([(2261, 12, 30, 12, 0, 0), (2261, 12, 31, 12, 0, 0)], units="days since 2261-01-01")
    b = xr.Dataset({"uice": ("time", np.zeros(1))},
                   coords={"time": ("time", np.array([cftime.DatetimeProlepticGregorian(2262, 1, 1, 12)],
                                                     dtype=object))})
    with pytest.raises(ValueError, match="b.nc: the time axis calendar"):
        source_axis([("a.nc", a), ("b.nc", b)])


# ---------------------------------------------------------------------------
# the tolerance bands at their edges
# ---------------------------------------------------------------------------


def _axis_of(seconds, widths=None):
    seconds = np.asarray(seconds, dtype=np.float64)
    labels = tuple(f"L{k}" for k in range(seconds.size))
    bounds = None if widths is None else tuple(("lo", "hi") for _ in range(seconds.size))
    return SourceAxis(seconds=seconds, labels=labels, files=(("a.nc", 0, seconds.size),),
                      widths=(None if widths is None else np.asarray(widths, dtype=np.float64)),
                      bounds=bounds)


def test_cadence_band_edges():
    """One day plus 60 s: an interval of 86 460 s is silent, 86 461 s
    gives a warning.  The spread: intervals 86 340 and 86 400 s (60 s apart)
    accepted, 86 339 and 86 400 s (61 s) refused.

    Mutant: no 60 s on the one-day bound -> red (86 460 warned about).  Mutant: no
    60 s on the spread -> red (86 340 / 86 400 refused).
    """
    assert cadence_decision(_axis_of([0.0, 86460.0]), np.arange(2)) == (86460.0, 2)
    assert cadence_decision(_axis_of([0.0, 86461.0]), np.arange(2)) == (86461.0, 2)
    assert cadence_warning(86460.0) is None
    assert cadence_warning(5 * DAY) == (
        "the records of the ice velocity are up to 5 days (432000 s) apart, more than a day; means "
        "over longer periods give too slow a drift of the ice, and interpolation in time does not "
        "bring it back")
    assert cadence_decision(_axis_of([0.0, 86340.0, 172740.0]), np.arange(3)) == (86400.0, 3)
    with pytest.raises(ValueError, match="not evenly spaced"):
        cadence_decision(_axis_of([0.0, 86339.0, 172739.0]), np.arange(3))


def _calendar_axis(stamps, widths=None):
    t = [cftime.datetime(*s, calendar="standard") for s in stamps]
    axis = _axis_of([(x - t[0]).total_seconds() for x in t], widths=widths)
    return dataclasses.replace(axis, months=np.asarray([12 * x.year + x.month for x in t]))


def test_calendar_months_are_evenly_spaced():
    """Month ends 28 to 31 days apart, forward and backward, and years; a month left out, and
    intervals that happen to lie between 28 and 31 days without being months, are refused.  Bounds
    of one month pass, a window of two days does not.

    Mutants: the calendar not asked -> red (February); the length alone asked -> red (the last
    case); the bounds against the longest month -> red."""
    ends = [(2005, 1, 31), (2005, 2, 28), (2005, 3, 31), (2005, 4, 30)]
    month = [31 * DAY, 28 * DAY, 31 * DAY, 30 * DAY]
    axis = _calendar_axis(ends, widths=month)
    for idx in (np.arange(4), np.arange(4)[::-1]):
        assert cadence_decision(axis, idx) == (31 * DAY, 4)
        assert calendar_form(axis, idx) == "month"
        bounds_check(axis, idx, 31 * DAY)
    with pytest.raises(ValueError, match="averaging window of record 1"):
        bounds_check(_calendar_axis(ends, widths=[month[0], 2 * DAY] + month[2:]), np.arange(4),
                     31 * DAY)
    years = _calendar_axis([(2003, 7, 1), (2004, 7, 1), (2005, 7, 1)])
    assert cadence_decision(years, np.arange(3)) == (366 * DAY, 3)
    for stamps in (ends[:1] + ends[2:], [(2005, 1, 1), (2005, 1, 31), (2005, 3, 1)]):
        with pytest.raises(ValueError, match="not evenly spaced"):
            cadence_decision(_calendar_axis(stamps), np.arange(3))


@pytest.mark.parametrize("width, ok", [(86340.0, True), (86460.0, True), (86339.0, False),
                                       (86461.0, False)])
def test_bounds_band_edges(width, ok):
    """A bounds width within 60 s of the 86 400 s cadence is accepted
    (86 340 and 86 460 s), one second more is refused (86 339 and 86 461 s).

    Mutant: no 60 s band on the bounds -> red (86 340 and 86 460 refused).
    """
    axis = _axis_of([0.0, DAY], widths=[DAY, width])
    if ok:
        bounds_check(axis, np.arange(2), DAY)
    else:
        with pytest.raises(ValueError, match="record 1 \\(L1\\)"):
            bounds_check(axis, np.arange(2), DAY)


def test_records_read_snap_band():
    """The loop puts a time within its snap band of a record ON that record:
    the band is ``1e-5·max(|dt|, 1)`` (0.864 s for dt = 86 400 s) in
    time-interpolated RK2/RK4 runs and ``5e-10·max(|dt|, 1)`` for Euler
    (``tracking.py``, ``_snapshot_band`` and the Euler band).  Daily records,
    dt = 86 400 s, one step:

    - forward from 0.432 s (half the RK band) below record 1: RK reads
      records 1, 2 (the step starts on record 1); Euler reads 0, 1, 2 (the
      query stays in the bracket [0, 1]); the default band is the RK one;
    - backward from 0.432 s above record 1: RK reads 1, 0; Euler 2, 1, 0;
    - forward from record 1 with dt = 86 400.432 s (the end 0.432 s past
      record 2): RK reads 1, 2; Euler 1, 2, 3.

    Mutant: no band (``tol = 0``) -> red (RK reads record 0 forward, record 2
    backward, record 3 at the end).
    """
    ft = np.arange(10) * DAY
    rk = 1e-5 * DAY
    euler = 5e-10 * DAY
    kw = dict(temporal_interp=True, start_idx=1, file_times=ft, n_steps=1)
    fwd = dict(sim_time_start=DAY - 0.432, dt=DAY, time_dir=1, **kw)
    np.testing.assert_array_equal(records_read(**fwd), [1, 2])
    np.testing.assert_array_equal(records_read(snap=rk, **fwd), [1, 2])
    np.testing.assert_array_equal(records_read(snap=euler, **fwd), [0, 1, 2])
    bwd = dict(sim_time_start=DAY + 0.432, dt=DAY, time_dir=-1, **kw)
    np.testing.assert_array_equal(records_read(snap=rk, **bwd), [1, 0])
    np.testing.assert_array_equal(records_read(snap=euler, **bwd), [2, 1, 0])
    end = dict(sim_time_start=None, dt=DAY + 0.432, time_dir=1, **kw)
    np.testing.assert_array_equal(records_read(snap=rk, **end), [1, 2])
    np.testing.assert_array_equal(records_read(snap=euler, **end), [1, 2, 3])


def test_clock_text_instant_stamps():
    """Snapshots (``time_stamp: instant``) sit at their stamps, not at a
    window centre: no centre suffix.

    Mutant: the centre suffix for every stamp -> red.
    """
    from kelp.core.config import DataConfig

    assert clock_text(DataConfig(time_stamp="instant", time_window="6 h")) == (
        "time_stamp: instant, time_window: 6 h")
