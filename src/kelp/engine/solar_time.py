"""The solar time argument of a run: days since J2000.0 from the run clock.

The low-precision solar formulas of the Astronomical Almanac (Michalsky 1988, as
printed by Zhang et al. 2021, Sect. 2.1) take the time argument ``n = JD(UT) −
2451545.0``, the days since 2000-01-01 12:00 UT.  :func:`days_since_j2000` forms it on
the host for run-clock times ``t`` in seconds since the epoch of the forcing time axis
(``units = "seconds since …"``, the epoch of :func:`kelp.readers.time_axis_epoch`) in
the axis's calendar:

- ``s = floor(t)`` and ``frac = t − s``; the model date of ``s`` comes from
  ``cftime.num2date``;
- the model date maps to a Gregorian (UT) instant ``G`` by the calendar's mapping
  (:data:`CALENDAR_MAPPINGS`), and ``S`` is the exact count of seconds from
  2000-01-01 12:00 to ``G``;
- ``n = (S + frac) / 86400.0``: one division of the exact second count.

At whole seconds this equals, bit for bit, ``(G − datetime(2000, 1, 1, 12))
.total_seconds() / 86400.0``.  Whole days plus the remaining seconds as a fraction of
a day round differently in the last bit (e.g. at 2000-05-01T00:01:16, where the one
division gives ``120.50087962962964``), and a year-and-leap-day count of the kind
printed with the formulas is one day off throughout the leap years after 2000; neither
is used.

The calendar mappings (names compared lower-case):

- ``"exact"`` (``standard``, ``gregorian``, ``proleptic_gregorian``): the model date is
  the instant; the difference to J2000.0 is taken in the calendar itself, so
  ``standard`` dates before 1582-10-15 are the Julian dates of the mixed calendar;
- ``"labels"`` (``noleap``, ``365_day``): year, month, day and time of day are read as
  a Gregorian date;
- ``"day_of_year"`` (``360_day``, ``all_leap``, ``366_day``): model day of year ``d``
  (1 … ``N_M``, ``N_M`` = 360 or 366) is the Gregorian day of year ``⌊(d − 1)·N_G/N_M +
  ½⌋ + 1`` of the same year (``N_G`` = 366 in a Gregorian leap year, else 365; integer
  arithmetic, so day 37 of ``360_day`` — ``36·365/360 = 36.5`` — is 7 February), and
  the UT time of day is kept.  Scaling the whole model instant by ``N_G/N_M`` instead
  would move the time of day by 20 min per model day.

Any other calendar (``julian``, ``none``, …) and an axis without a calendar is refused.

:func:`calendar_md` gives the calendar inputs of a ``post_step`` kernel
(``cal_md0``, ``cal_md``, ``cal_dyear``): the date of a run-clock time in the axis'
own calendar (no mapping to Gregorian instants) as ``100·month + day + seconds of the
day / 86400`` and the year; it takes the calendars of :data:`CALENDAR_MAPPINGS` and
``julian``.

This module imports NumPy at its top and ``cftime`` inside the functions.
"""
from __future__ import annotations

import datetime as _dt
import warnings
from types import MappingProxyType
from typing import Mapping, Optional, Tuple

import numpy as np

#: calendar name (lower case) → how its dates map to a Gregorian (UT) instant
CALENDAR_MAPPINGS: Mapping[str, str] = MappingProxyType({
    "standard": "exact",
    "gregorian": "exact",
    "proleptic_gregorian": "exact",
    "noleap": "labels",
    "365_day": "labels",
    "360_day": "day_of_year",
    "all_leap": "day_of_year",
    "366_day": "day_of_year",
})

_DAYS_IN_MODEL_YEAR = {"360_day": 360, "all_leap": 366, "366_day": 366}
_SECONDS_PER_DAY = 86400.0


def calendar_mapping(calendar: Optional[str]) -> str:
    """The mapping of a time axis calendar to Gregorian instants.

    Parameters
    ----------
    calendar : str or None
        The CF calendar of the time axis; compared lower-case.

    Returns
    -------
    str
        ``"exact"``, ``"labels"`` or ``"day_of_year"`` (:data:`CALENDAR_MAPPINGS`).

    Raises
    ------
    ValueError
        For ``None`` and any calendar not in :data:`CALENDAR_MAPPINGS`, naming it and
        the valid list.
    """
    mapping = (CALENDAR_MAPPINGS.get(calendar.lower())
               if isinstance(calendar, str) else None)
    if mapping is None:
        raise ValueError(
            f"time axis calendar {calendar!r}: the solar time argument n_j2000 "
            f"supports {', '.join(CALENDAR_MAPPINGS)}")
    return mapping


def _is_gregorian_leap(year: int) -> bool:
    return (year % 4 == 0 and year % 100 != 0) or year % 400 == 0


def _seconds_since_j2000(d, mapping: str, calendar: str) -> float:
    """Exact seconds from 2000-01-01 12:00 UT to the Gregorian instant of the model
    date ``d`` (a cftime datetime of ``calendar``)."""
    import cftime

    if mapping == "exact":
        # in the calendar itself: the mixed calendar's Julian dates stay right
        j2000 = type(d)(2000, 1, 1, 12, 0, 0, has_year_zero=d.has_year_zero)
        return (d - j2000).total_seconds()
    if mapping == "labels":
        g = cftime.datetime(d.year, d.month, d.day, d.hour, d.minute, d.second,
                            d.microsecond, calendar="proleptic_gregorian",
                            has_year_zero=d.has_year_zero)
    else:
        n_m = _DAYS_IN_MODEL_YEAR[calendar]
        n_g = 366 if _is_gregorian_leap(d.year) else 365
        day = (2 * (d.dayofyr - 1) * n_g + n_m) // (2 * n_m)
        g = cftime.datetime(d.year, 1, 1, calendar="proleptic_gregorian",
                            has_year_zero=d.has_year_zero) + _dt.timedelta(
            days=day, hours=d.hour, minutes=d.minute, seconds=d.second,
            microseconds=d.microsecond)
    j2000 = cftime.datetime(2000, 1, 1, 12, 0, 0, calendar="proleptic_gregorian",
                            has_year_zero=g.has_year_zero)
    return (g - j2000).total_seconds()


def days_since_j2000(times, units: str, calendar: str) -> np.ndarray:
    """``n = JD(UT) − 2451545.0`` of run-clock times on a model time axis.

    Parameters
    ----------
    times : array_like of float
        Seconds since the epoch of ``units`` (negative before it).
    units : str
        ``"seconds since YYYY-MM-DD hh:mm:ss[.f]"``, the epoch of the time axis.
    calendar : str
        The axis's CF calendar (:data:`CALENDAR_MAPPINGS`; compared lower-case).

    Returns
    -------
    numpy.ndarray
        float64 days since 2000-01-01 12:00 UT, the shape of ``times``; at whole
        seconds bit for bit ``(G − J2000.0).total_seconds() / 86400.0`` of the
        Gregorian instant ``G``.

    Raises
    ------
    ValueError
        For a calendar outside :data:`CALENDAR_MAPPINGS` or ``None``, and for units
        that are not ``seconds since`` an epoch.
    """
    mapping = calendar_mapping(calendar)
    cal = calendar.lower()
    if not str(units).strip().lower().startswith("seconds since "):
        raise ValueError(
            f"time axis units {units!r}: the solar time argument n_j2000 needs a run "
            f"clock in 'seconds since' an epoch")
    import cftime

    t = np.asarray(times, dtype=np.float64)
    whole = np.floor(t)
    frac = t - whole
    flat = whole.ravel()
    with warnings.catch_warnings():
        # dates before year 1 are outside CF; the arithmetic below still holds
        warnings.simplefilter("ignore", cftime.CFWarning)
        dates = cftime.num2date(flat, units, calendar=cal, only_use_cftime_datetimes=True)
    dates = np.atleast_1d(dates)
    frac = frac.ravel()
    if mapping != "exact":
        # the epoch's fraction of a second and the time's fraction may add up to a
        # whole second: carry it in the model calendar BEFORE the date is mapped, or
        # the carry lands a whole day off across a day one calendar has and the other
        # does not (t - floor(t) may also round to 1.0 just below a whole second)
        import datetime as _dt
        for i, d in enumerate(dates):
            total = d.microsecond / 1_000_000.0 + float(frac[i])
            if total >= 1.0:
                dates[i] = d.replace(microsecond=0) + _dt.timedelta(seconds=1)
                frac[i] = total - 1.0
    secs = np.array([_seconds_since_j2000(d, mapping, cal) for d in dates],
                    dtype=np.float64).reshape(t.shape)
    return (secs + frac.reshape(t.shape)) / _SECONDS_PER_DAY


#: the calendars of :func:`calendar_md`: those of :data:`CALENDAR_MAPPINGS` and ``julian``
CALENDAR_MD_CALENDARS = tuple(CALENDAR_MAPPINGS) + ("julian",)


def calendar_md(t: float, units: str, calendar: str) -> Tuple[float, int]:
    """The calendar date of a run-clock time as ``(100·month + day + s/86400, year)``.

    The date is that of the time axis' own calendar (labels, not a Gregorian
    instant): ``s`` is the seconds since midnight of that day.  Whole seconds
    are split off as :func:`days_since_j2000` splits them: the date of
    ``floor(t)`` comes from ``cftime.num2date``, and the epoch's fraction of
    a second plus ``t − floor(t)`` is added to the seconds of the day (a sum
    of a whole second or more carries into the next second first, so the
    value at midnight is the next day's ``100·month + day``).

    Parameters
    ----------
    t : float
        Seconds since the epoch of ``units`` (negative before it).
    units : str
        ``"seconds since YYYY-MM-DD hh:mm:ss[.f]"``, the epoch of the time axis.
    calendar : str
        The axis's CF calendar (:data:`CALENDAR_MD_CALENDARS`; compared lower-case).

    Returns
    -------
    (float, int)
        ``100·month + day + seconds_of_day / 86400`` and the calendar year,
        e.g. ``(314.5, 2005)`` for 2005-03-14T12:00.

    Raises
    ------
    ValueError
        For a calendar outside :data:`CALENDAR_MD_CALENDARS` or ``None`` (naming it
        and the valid list), and for units that are not ``seconds since`` an epoch.
    """
    cal = calendar.lower() if isinstance(calendar, str) else None
    if cal not in CALENDAR_MD_CALENDARS:
        raise ValueError(
            f"time axis calendar {calendar!r}: the calendar inputs cal_md0, cal_md, cal_dyear "
            f"support {', '.join(CALENDAR_MD_CALENDARS)}")
    if not str(units).strip().lower().startswith("seconds since "):
        raise ValueError(
            f"time axis units {units!r}: the calendar inputs cal_md0, cal_md, cal_dyear need "
            f"a run clock in 'seconds since' an epoch")
    import cftime

    t = float(t)
    whole = float(np.floor(t))
    frac = t - whole
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", cftime.CFWarning)
        d = cftime.num2date(whole, units, calendar=cal, only_use_cftime_datetimes=True)
    part = d.microsecond / 1_000_000.0 + frac
    if part >= 1.0:
        d = d.replace(microsecond=0) + _dt.timedelta(seconds=1)
        part -= 1.0
    seconds = float(d.hour * 3600 + d.minute * 60 + d.second) + part
    return 100.0 * d.month + d.day + seconds / _SECONDS_PER_DAY, int(d.year)
