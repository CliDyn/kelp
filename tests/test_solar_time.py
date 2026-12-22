"""The solar time argument on the host (``kelp.engine.solar_time``).

``days_since_j2000(times, units, calendar)`` gives the time argument ``n = JD(UT) −
2451545.0`` of the low-precision solar formulas of the Astronomical Almanac (Michalsky
1988; as printed by Zhang et al. 2021) for run-clock times in seconds since the epoch
``units`` of a model time axis.  At whole seconds it must equal, bit for bit, the
reference ``(t − datetime(2000, 1, 1, 12)).total_seconds() / 86400.0`` of the Gregorian
instant ``t``; a fraction of a second is added to the exact second count before the one
division.  Model calendars map to a Gregorian instant: ``standard``, ``gregorian`` and
``proleptic_gregorian`` exactly, ``noleap`` and ``365_day`` by their labels, ``360_day``,
``all_leap`` and ``366_day`` by the day of the year, keeping the UT time of day.

No run and no compiled code: the JIT and no-JIT runs of this file agree trivially.
Each test names in its docstring the mutant of the source that turns it red.
"""
from __future__ import annotations

import datetime as _dt

import numpy as np
import pytest

from kelp.engine import solar_time
from kelp.engine.solar_time import CALENDAR_MAPPINGS, calendar_mapping, days_since_j2000

_J2000 = _dt.datetime(2000, 1, 1, 12, 0, 0)
_VALID = ("standard, gregorian, proleptic_gregorian, noleap, 365_day, 360_day, "
          "all_leap, 366_day")


def _reference_n(g: _dt.datetime) -> float:
    """``n`` of the Gregorian (UT) instant ``g``, formed as the reference does."""
    return (g - _J2000).total_seconds() / 86400.0


def _seconds(g: _dt.datetime, epoch: _dt.datetime) -> float:
    """Seconds from ``epoch`` to ``g`` on a Gregorian axis (exact at whole seconds)."""
    return (g - epoch).total_seconds()


def _units(epoch: _dt.datetime) -> str:
    return "seconds since " + epoch.strftime("%Y-%m-%d %H:%M:%S")


# The check points of the solar formulas, the leap years after 2000 (the leap count of
# the published code is one day off in them), and one instant at which the whole days
# plus the fraction of a day round differently from the one division.
_CHECK_POINTS = ("2009-05-01T00:00", "2009-05-01T12:00", "2005-12-14T01:30",
                 "2009-06-21T00:00", "2009-12-21T11:00", "1958-01-01T06:00",
                 "2049-09-22T18:00")
_LEAP_YEARS_AFTER_2000 = ("2004-01-01T00:00", "2008-02-29T12:00", "2008-03-01T06:00",
                          "2024-06-15T12:00", "2048-12-31T18:00")
_ROUNDING = "2000-05-01T00:01:16"      # S / 86400.0 = 120.50087962962964


def _sweep():
    """1 January 00:00, 1 March 06:00 and 31 December 18:00 of every year 1958–2049."""
    out = []
    for year in range(1958, 2050):
        out += [_dt.datetime(year, 1, 1), _dt.datetime(year, 3, 1, 6),
                _dt.datetime(year, 12, 31, 18)]
    return out


@pytest.mark.parametrize("epoch", [_dt.datetime(2000, 1, 1), _dt.datetime(2009, 5, 1)])
def test_days_since_j2000_at_whole_seconds(epoch):
    """At whole seconds ``n`` equals ``(t − J2000).total_seconds() / 86400.0`` exactly,
    for the check points, the leap years after 2000, the instant that separates the
    rounding of whole days plus a fraction (2000-05-01T00:01:16, ``n =
    120.50087962962964``) and every year 1958–2049; the shape of ``times`` is kept.

    Mutants: ``n = D + s / 86400.0`` (whole days ``D`` plus the remaining seconds ``s`` as
    a fraction of a day) → red at 2000-05-01T00:01:16 (one unit in the last place); a
    leap-count formula (the published ``xleap = int(dyear / 4) + 1``) → red one day off in
    every leap year after 2000.
    """
    instants = [_dt.datetime.fromisoformat(s)
                for s in _CHECK_POINTS + _LEAP_YEARS_AFTER_2000 + (_ROUNDING,)]
    instants += _sweep()
    units = _units(epoch)
    t = np.array([_seconds(g, epoch) for g in instants], dtype=np.float64)
    want = np.array([_reference_n(g) for g in instants], dtype=np.float64)
    for cal in ("proleptic_gregorian", "standard", "gregorian"):
        n = days_since_j2000(t, units, cal)
        assert n.dtype == np.float64 and n.shape == t.shape
        bad = [(g.isoformat(), float(a), float(b))
               for g, a, b in zip(instants, n, want) if a != b]
        assert not bad, (cal, bad[:5])
    # the rounding instant, by its literal value
    g = _dt.datetime.fromisoformat(_ROUNDING)
    assert days_since_j2000(_seconds(g, epoch), units, "proleptic_gregorian") \
        == 120.50087962962964
    # shape: a 2-D array and a scalar
    t2 = t[:6].reshape(2, 3)
    n2 = days_since_j2000(t2, units, "proleptic_gregorian")
    assert n2.shape == (2, 3)
    assert np.array_equal(n2.ravel(), want[:6])
    assert days_since_j2000(float(t[0]), units, "proleptic_gregorian").shape == ()


def test_fraction_of_a_second():
    """A fraction of a second is added to the exact second count: ``t = s + 0.25`` gives
    ``(S + 0.25) / 86400.0``; ``t = −0.5`` gives the instant half a second before the
    epoch; an epoch with a fractional second (``seconds since 2009-05-01 00:00:00.5``)
    keeps it in every calendar.

    Mutant: ``round(t)`` in place of ``floor(t)`` → red where the date of the next second
    maps to another day: ``noleap`` half a second before 2008-03-01 (2008-02-29 in place
    of 2008-02-28) and ``360_day`` a quarter second before day 37 (2009-02-06 in place of
    2009-02-05).
    """
    epoch = _dt.datetime(2009, 5, 1)
    units = _units(epoch)
    for iso in _CHECK_POINTS:
        g = _dt.datetime.fromisoformat(iso)
        s = _seconds(g, epoch)
        S = (g - _J2000).total_seconds()
        for cal in ("proleptic_gregorian", "standard", "gregorian"):
            assert days_since_j2000(s + 0.25, units, cal) == (S + 0.25) / 86400.0, (iso, cal)
    S0 = (epoch - _J2000).total_seconds()
    for cal in ("proleptic_gregorian", "standard", "noleap", "365_day"):
        assert days_since_j2000(-0.5, units, cal) == (S0 - 0.5) / 86400.0, cal
    # half a second before 2009-05-01 of 360_day (day 120 → 2 May) and all_leap (day 121
    # → 1 May), the time of day kept
    assert days_since_j2000(-0.5, units, "360_day") \
        == _reference_n(_dt.datetime(2009, 5, 2, 23, 59, 59, 500000))
    assert days_since_j2000(-0.5, units, "all_leap") \
        == _reference_n(_dt.datetime(2009, 5, 1, 23, 59, 59, 500000))
    # an epoch with half a second: the exact calendars and the labels
    units_half = "seconds since 2009-05-01 00:00:00.5"
    for cal in ("proleptic_gregorian", "standard", "gregorian", "noleap", "365_day"):
        assert days_since_j2000(0.0, units_half, cal) == (S0 + 0.5) / 86400.0, cal
        assert days_since_j2000(3600.25, units_half, cal) == (S0 + 3600.75) / 86400.0, cal
    # 360_day 2009-05-01 is day 121 → Gregorian day of year 123 (3 May), time of day kept
    g = _dt.datetime(2009, 5, 3, 0, 0, 0, 500000)
    assert days_since_j2000(0.0, units_half, "360_day") == _reference_n(g)
    # where the next second is another Gregorian day
    g = _dt.datetime(2008, 2, 28, 23, 59, 59, 500000)
    assert days_since_j2000(-0.5, "seconds since 2008-03-01 00:00:00", "noleap") \
        == _reference_n(g)
    g = _dt.datetime(2009, 2, 5, 23, 59, 59, 750000)
    assert days_since_j2000(-0.25, "seconds since 2009-02-07 00:00:00", "360_day") \
        == _reference_n(g)


# model calendar, year, model day of year, UT seconds of the day → the Gregorian instant
_CALENDAR_TABLE = [
    ("360_day", 2009, 36, 43200, "2009-02-05T12:00:00"),
    ("360_day", 2009, 37, 0, "2009-02-07T00:00:00"),
    ("360_day", 2009, 360, 64800, "2009-12-31T18:00:00"),
    ("all_leap", 2009, 60, 43200, "2009-03-01T12:00:00"),
    ("all_leap", 2009, 366, 21600, "2009-12-31T06:00:00"),
    ("all_leap", 2008, 366, 21600, "2008-12-31T06:00:00"),
    ("366_day", 2009, 366, 21600, "2009-12-31T06:00:00"),
]


@pytest.mark.parametrize("cal, year, doy, sec, iso", _CALENDAR_TABLE)
def test_calendar_table(cal, year, doy, sec, iso):
    """``360_day``, ``all_leap`` and ``366_day`` map the model day of year ``d`` to the
    Gregorian day of year ``⌊(d − 1)·N_G/N_M + ½⌋ + 1`` of the same year and keep the UT
    time of day; ``n`` equals the reference ``n`` of that Gregorian instant exactly.
    Day 37 of ``360_day`` falls on a half day (``36·365/360 = 36.5``) and is rounded up
    to 7 February.

    Mutants: ``//`` replaced by ``round`` of a float division → red on day 37 (rounded
    to even, 6 February); the whole model instant scaled by ``N_G/N_M`` → red on every
    row (the time of day drifts by 20 min per model day).
    """
    units = f"seconds since {year}-01-01 00:00:00"
    t = (doy - 1) * 86400.0 + sec
    want = _reference_n(_dt.datetime.fromisoformat(iso))
    assert days_since_j2000(t, units, cal) == want
    assert days_since_j2000(t, units, cal.upper()) == want


def test_noleap_labels_and_standard():
    """``noleap`` and ``365_day`` read their labels as a Gregorian date (2009-03-01 →
    2009-03-01; 2008-03-01 → 2008-03-01, although 2008 is a Gregorian leap year);
    ``standard`` and ``gregorian`` equal ``proleptic_gregorian`` after 1582 and give the
    Julian dates of the mixed calendar before 1582-10-15 (1582-10-04 is the day before
    1582-10-15).

    Mutants: ``noleap`` read as a day count from the epoch → red on 2008-03-01
    (2008-02-29); ``standard`` read by its labels → red before 1582-10-15 (ten days off).
    """
    for cal in ("noleap", "365_day", "NoLeap"):
        assert days_since_j2000(59 * 86400.0, "seconds since 2009-01-01 00:00:00", cal) \
            == _reference_n(_dt.datetime(2009, 3, 1))
        assert days_since_j2000(59 * 86400.0, "seconds since 2008-01-01 00:00:00", cal) \
            == _reference_n(_dt.datetime(2008, 3, 1))
        # times of day and seconds kept
        assert days_since_j2000(59 * 86400.0 + 3723.0, "seconds since 2008-01-01", cal) \
            == _reference_n(_dt.datetime(2008, 3, 1, 1, 2, 3))
    epoch = _dt.datetime(1990, 6, 1, 3)
    units = _units(epoch)
    instants = [_dt.datetime.fromisoformat(s) for s in _CHECK_POINTS + _LEAP_YEARS_AFTER_2000]
    t = np.array([_seconds(g, epoch) for g in instants])
    want = days_since_j2000(t, units, "proleptic_gregorian")
    for cal in ("standard", "gregorian", "Standard", "GREGORIAN"):
        assert np.array_equal(days_since_j2000(t, units, cal), want), cal
    # the mixed calendar: one Julian day before 1582-10-15 is 1582-10-04, the proleptic
    # Gregorian 1582-10-14
    for cal in ("standard", "gregorian"):
        assert days_since_j2000(-86400.0, "seconds since 1582-10-15 00:00:00", cal) \
            == _reference_n(_dt.datetime(1582, 10, 14))


def test_calendar_refusals():
    """``calendar_mapping`` gives the mapping of every calendar name (compared lower-case)
    and refuses any other calendar, and ``None``, with a message that names it and the
    valid list; ``days_since_j2000`` refuses the same, and an axis not in seconds.

    Mutant: the list without ``366_day`` → red (``366_day`` refused).
    """
    assert dict(CALENDAR_MAPPINGS) == {
        "standard": "exact", "gregorian": "exact", "proleptic_gregorian": "exact",
        "noleap": "labels", "365_day": "labels",
        "360_day": "day_of_year", "all_leap": "day_of_year", "366_day": "day_of_year"}
    for name, mapping in CALENDAR_MAPPINGS.items():
        assert calendar_mapping(name) == mapping
        assert calendar_mapping(name.upper()) == mapping
    assert calendar_mapping("Gregorian") == "exact"
    assert calendar_mapping("NOLEAP") == "labels"
    assert calendar_mapping("366_day") == "day_of_year"
    for bad, shown in (("julian", "'julian'"), ("none", "'none'"), (None, "None")):
        with pytest.raises(ValueError) as exc:
            calendar_mapping(bad)
        assert str(exc.value) == (f"time axis calendar {shown}: the solar time argument "
                                  f"n_j2000 supports {_VALID}")
        with pytest.raises(ValueError, match="the solar time argument n_j2000 supports"):
            days_since_j2000(0.0, "seconds since 2000-01-01 00:00:00", bad)
    with pytest.raises(ValueError, match="seconds since"):
        days_since_j2000(0.0, "days since 2000-01-01 00:00:00", "standard")


def test_imports_no_backend():
    """The module is host code: it names neither the compiled backend nor the modules.

    Mutant: an import of ``kelp.backends`` at module level → red.
    """
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(solar_time))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            names.add("." * node.level + (node.module or ""))
    assert not any("backends" in n or "modules" in n for n in names), names


def test_sub_second_carry_across_a_skipped_day():
    """When the epoch's fraction of a second and the time's fraction add up to a whole
    second, the carry is made in the model calendar before the date is mapped: across a
    day the Gregorian year has and the model calendar does not (or the other way round),
    a carry made after the mapping is a whole day off.

    Mutant: the fractions added after the mapping (no carry) → red by one day on each
    row.
    """
    g = _dt.datetime(2008, 3, 1)
    assert days_since_j2000(59 * 86400.0 - 0.5, "seconds since 2008-01-01 00:00:00.5",
                            "noleap") == _reference_n(g)
    g = _dt.datetime(2009, 2, 7, 0, 0, 0, 250000)
    assert days_since_j2000(36 * 86400.0 - 0.25, "seconds since 2009-01-01 00:00:00.5",
                            "360_day") == _reference_n(g)
    g = _dt.datetime(2009, 7, 3, 0, 0, 0, 250000)
    assert days_since_j2000(184 * 86400.0 - 0.25, "seconds since 2009-01-01 00:00:00.5",
                            "all_leap") == _reference_n(g)
    # a time a hair below the epoch rounds to the epoch itself (t - floor(t) == 1.0)
    assert days_since_j2000(-1e-17, "seconds since 2008-03-01 00:00:00", "noleap") \
        == _reference_n(_dt.datetime(2008, 3, 1))
