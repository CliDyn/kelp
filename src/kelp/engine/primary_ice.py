"""Pure ice: the primary velocity of a run interpolated with a concentration mask.

This module holds the run-level decisions of a pure-ice run that are made
from the data before any output.  The time axis:

- :func:`clock_text` — the run's declared clock in words (a pure-ice run
  must declare it; the default guess of an ocean run is not taken);
- :func:`source_axis` — the header pass over the sources of the ice
  velocity: every record's decoded stamp as written (before the midpoint
  shift of ``time_averaging: mean`` and before the stamp options place
  anything), differenced in the axis' own calendar, and the widths of the
  CF time bounds where the time coordinate names them;
- :func:`records_read` — the record indices a run reads, in travel order;
- :func:`cadence_decision` — the record interval on the source stamps over
  those records, regular to 60 s or by calendar months or years
  (:func:`calendar_form`); above one day it draws a warning
  (:func:`cadence_warning`);
- :func:`bounds_check` — a record whose averaging window (its CF bounds)
  differs from the cadence by more than 60 s, or is no calendar month or year, is refused;
- :func:`check_discrete_clock` — discrete mode reads one record per step,
  so every record the run reads must sit on the step grid, cumulatively.

The units of the concentration, decided from the values (never from the
``units`` attribute):

- :func:`conc_segments` — the source files of the concentration the run
  reads, in travel order, with each file's records on the merged axis;
- :func:`units_scan` — the scan of one file's record maxima from the first
  record the run reads there to the end of the file;
- :func:`units_recheck` — the decision across the files;
- :func:`decide_units` — the scale (1 or 0.01), the decision text and the
  warning when the attribute disagrees.

The functions work on arrays and on datasets the caller opened; the
readers, the resolved axis and the run clock are not changed.  Imports of
:mod:`kelp.readers` are made inside the functions.
"""

from __future__ import annotations

import datetime as _dt
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional, Sequence, Tuple

import numpy as np

#: a longer record interval of an ice velocity draws a warning, s (one day)
WARN_INTERVAL_S = 86400.0
#: tolerance of the cadence, of the spread of the intervals and of a bounds width, s
CADENCE_TOL_S = 60.0
#: how the ice velocity of a mesh with velocities on the cell sides is read; a file does not
#: say whether that is where its speeds are
SIDE_SPEEDS_TEXT = "taken as normal speeds at the U and V points"

#: why a pure-ice run needs a declared clock, and the three cases
CLOCK_REFUSAL = (
    "pure ice needs a declared clock: end-stamped means (e.g. FESOM2 output stamped at the end "
    "of the day) -> data.time_averaging: mean; means stamped at the window centre -> "
    "data.time_stamp: centre and data.time_window: calendar_day; means stamped at the window "
    "start -> data.time_stamp: start and data.time_window: calendar_day")

_CALENDAR_ALIASES = {"gregorian": "standard", "365_day": "noleap", "366_day": "all_leap"}


def _seconds_text(x: float) -> str:
    """Seconds as text, whole numbers without an exponent (``2678400``)."""
    return f"{float(x):.10g}"


# ---------------------------------------------------------------------------
# The declared clock
# ---------------------------------------------------------------------------


def clock_text(data_cfg, from_files: bool = False) -> str:
    """The run's declared clock in words; ``from_files``: of a reader that places the records
    from what the files say (``ReaderDeclaration.clock_from_files``).

    Parameters
    ----------
    data_cfg : DataConfig or an object with ``time_averaging`` and,
        optionally, ``time_stamp``, ``time_window``, ``time_offset``.

    Returns
    -------
    str
        ``"time_averaging: mean (end-stamped means at window midpoints)"``,
        ``"time_averaging: instant"``, or ``"time_stamp: <s>, time_window:
        <w>[, time_offset: <o>] (each record at its window centre)"`` (no
        suffix for ``time_stamp: instant``: snapshots sit at their stamps), or
        ``"the clock of the files (each record at its window centre)"``.

    Raises
    ------
    ValueError
        No clock declared (:data:`CLOCK_REFUSAL`).
    """
    stamp = getattr(data_cfg, "time_stamp", None)
    if stamp is not None:
        text = f"time_stamp: {stamp}, time_window: {getattr(data_cfg, 'time_window', None)}"
        offset = getattr(data_cfg, "time_offset", None)
        if offset is not None:
            text += f", time_offset: {offset}"
        if str(stamp) == "instant":
            return text
        return text + " (each record at its window centre)"
    averaging = getattr(data_cfg, "time_averaging", None)
    if averaging == "mean":
        return "time_averaging: mean (end-stamped means at window midpoints)"
    if averaging == "instant":
        return "time_averaging: instant"
    if from_files:
        return "the clock of the files (each record at its window centre)"
    raise ValueError(CLOCK_REFUSAL)


# ---------------------------------------------------------------------------
# The header pass: source stamps and bounds
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SourceAxis:
    """The source stamps of the ice velocity, merged over its files.

    Attributes
    ----------
    seconds : float64 array (N,)
        Every record's decoded stamp in seconds after the first record of the
        first source, differenced in the axis' own calendar.
    labels : tuple of str (N,)
        ISO text of each stamp in its calendar (``2005-01-01T23:15:00``).
    files : tuple of ``(path, first merged index, record count)``
        One entry per source, in the order given (the time order).
    widths : float64 array (N,) or None
        The CF bounds width of each record in seconds, NaN for the records of
        a source without bounds; None when no source has bounds.
    bounds : tuple or None
        ``(lower, upper)`` ISO text of each record's bounds, None for a record
        without; None when no source has bounds.
    leads : float64 array (N,) or None
        The stamp minus the lower bound of each record in seconds, NaN and None as
        ``widths``.
    months : int64 array (N,) or None
        ``12·year + month`` of each stamp.
    """

    seconds: np.ndarray
    labels: Tuple[str, ...]
    files: Tuple[Tuple[str, int, int], ...]
    widths: Optional[np.ndarray] = None
    bounds: Optional[Tuple[Optional[Tuple[str, str]], ...]] = None
    leads: Optional[np.ndarray] = None
    months: Optional[np.ndarray] = None


def _decode_numbers(values, units: str, calendar: str, path: str, what: str):
    """Numbers with a CF ``units`` attribute as cftime datetimes of ``calendar``."""
    import cftime
    if " since " not in str(units).lower():
        raise ValueError(
            f"{path}: the {what} has no calendar epoch (units {units!r}); the ice clock reads "
            "decoded calendar stamps")
    return np.asarray(cftime.num2date(np.asarray(values), units, calendar=calendar,
                                      only_use_cftime_datetimes=True), dtype=object)


def _calendar_name(name) -> str:
    """A CF calendar name with its aliases folded (``gregorian`` -> ``standard``, ...)."""
    c = str(name or "standard").strip().lower()
    return _CALENDAR_ALIASES.get(c, c)


def _instants(values, path: str, coord_calendar: str = "standard"):
    """``(instants, calendar)`` of decoded time values, as cftime datetimes of the axis'
    own calendar, so differences stay in that calendar.

    cftime values keep their class (``standard`` / ``gregorian`` stays the mixed
    Julian/Gregorian calendar of :class:`cftime.DatetimeGregorian`, with 29 February 1500
    and the step from 4 to 15 October 1582 one day).  ``datetime64`` and plain
    :class:`datetime.datetime` values carry no calendar of their own: they take the
    class of ``coord_calendar`` (``proleptic_gregorian`` ->
    :class:`cftime.DatetimeProlepticGregorian`, anything else ->
    :class:`cftime.DatetimeGregorian`)."""
    import cftime
    plain_cal = _calendar_name(coord_calendar)
    if plain_cal != "proleptic_gregorian":
        plain_cal = "standard"
    plain_cls = (cftime.DatetimeProlepticGregorian if plain_cal == "proleptic_gregorian"
                 else cftime.DatetimeGregorian)

    def _plain(d):
        return plain_cls(d.year, d.month, d.day, d.hour, d.minute, d.second, d.microsecond)

    values = np.asarray(values)
    if np.issubdtype(values.dtype, np.datetime64):
        us = values.astype("datetime64[us]")
        return [_plain(t.item()) for t in us], plain_cal
    out, cal = [], None
    for v in values.ravel():
        if isinstance(v, _dt.datetime) and not hasattr(v, "calendar"):
            c, inst = plain_cal, _plain(v)
        else:
            c = getattr(v, "calendar", None)
            if not c:
                raise ValueError(f"{path}: a time value {v!r} has no calendar")
            c, inst = _calendar_name(c), v
        if cal is None:
            cal = c
        elif c != cal:
            raise ValueError(f"{path}: time values in the calendars {cal!r} and {c!r}")
        out.append(inst)
    return out, (cal or plain_cal)


def _iso(t) -> str:
    return t.isoformat()


def _decoded(var, coord, path: str, what: str):
    """The decoded values of a time variable (``coord`` gives units and calendar to an
    undecoded bounds variable that carries none)."""
    vals = np.asarray(var.values)
    if np.issubdtype(vals.dtype, np.number):
        units = (var.attrs.get("units") or var.encoding.get("units")
                 or coord.attrs.get("units") or coord.encoding.get("units") or "")
        calendar = (var.attrs.get("calendar") or var.encoding.get("calendar")
                    or coord.attrs.get("calendar") or coord.encoding.get("calendar")
                    or "standard")
        vals = _decode_numbers(vals, units, calendar, path, what)
    return vals


def source_axis(sources: Sequence[Tuple[str, object]], time_name: str = "time") -> SourceAxis:
    """The header pass: the decoded source stamps and bounds of the ice velocity.

    Parameters
    ----------
    sources : sequence of ``(path, xarray.Dataset)``
        Each source as the reader's own opener opened it, in time order,
        before any midpoint shift or stamp placement.  Record ``k`` of source
        ``j`` is merged record ``sum(n_i for i < j) + k``.
    time_name : str
        The time coordinate (and dimension).

    Returns
    -------
    SourceAxis

    Raises
    ------
    ValueError
        A source without the time dimension, a time axis without a calendar
        epoch, or a source in another calendar than the first one (each
        naming the path).
    """
    instants, labels, files = [], [], []
    widths, bounds, leads = [], [], []
    any_bounds = False
    ref_cal, ref_path = None, None
    merged = 0
    for path, ds in sources:
        path = str(path)
        if time_name not in ds.dims or time_name not in ds.variables:
            raise ValueError(f"{path}: no {time_name!r} dimension; the ice clock reads the "
                             "time axis of every source of the ice velocity")
        coord = ds[time_name]
        coord_cal = coord.attrs.get("calendar") or coord.encoding.get("calendar") or "standard"
        inst, cal = _instants(_decoded(coord, coord, path, "time coordinate"), path, coord_cal)
        if ref_cal is None:
            ref_cal, ref_path = cal, path
        elif cal != ref_cal:
            raise ValueError(f"{path}: the time axis calendar {cal!r} differs from {ref_cal!r} "
                             f"of {ref_path}")
        n = len(inst)
        files.append((path, merged, n))
        merged += n
        instants.extend(inst)
        labels.extend(_iso(t) for t in inst)
        bname = coord.attrs.get("bounds") or coord.encoding.get("bounds")
        if bname and bname in ds.variables:
            bvals = _decoded(ds[bname], coord, path, f"time bounds {bname!r}")
            if bvals.ndim != 2 or bvals.shape[0] != n or bvals.shape[1] != 2:
                raise ValueError(f"{path}: the time bounds {bname!r} are not ({time_name}, 2)")
            lo, cal_lo = _instants(bvals[:, 0], path, coord_cal)
            hi, cal_hi = _instants(bvals[:, 1], path, coord_cal)
            if cal_lo != cal or cal_hi != cal:
                raise ValueError(f"{path}: the time bounds {bname!r} are in another calendar "
                                 f"than the time coordinate ({cal!r})")
            any_bounds = True
            widths.extend((b - a).total_seconds() for a, b in zip(lo, hi))
            leads.extend((t - a).total_seconds() for t, a in zip(inst, lo))
            bounds.extend((_iso(a), _iso(b)) for a, b in zip(lo, hi))
        else:
            widths.extend([math.nan] * n)
            leads.extend([math.nan] * n)
            bounds.extend([None] * n)
    if instants:
        t0 = instants[0]
        seconds = np.array([(t - t0).total_seconds() for t in instants], dtype=np.float64)
    else:
        seconds = np.zeros(0, dtype=np.float64)
    return SourceAxis(
        seconds=seconds, labels=tuple(labels), files=tuple(files),
        widths=(np.asarray(widths, dtype=np.float64) if any_bounds else None),
        bounds=(tuple(bounds) if any_bounds else None),
        leads=(np.asarray(leads, dtype=np.float64) if any_bounds else None),
        months=np.asarray([12 * t.year + t.month for t in instants], dtype=np.int64))


# ---------------------------------------------------------------------------
# The records a run reads
# ---------------------------------------------------------------------------


def records_read(*, temporal_interp: bool, start_idx: int, sim_time_start: Optional[float],
                 file_times: np.ndarray, n_steps: int, dt: float, time_dir: int,
                 snap: Optional[float] = None) -> np.ndarray:
    """The record indices a run reads, in travel order, clipped to the axis.

    Parameters
    ----------
    temporal_interp : bool
        True: interpolation mode — every record of every bracket from the
        first step's to the last step's, the arrival record included (the
        first record at or past the run's end time along ``time_dir``).
        False: discrete mode — every step's record ``start_idx + g·dir`` and
        its next one, ``g = 0 … n_steps``.
    start_idx, sim_time_start
        The run clock's start (:func:`kelp.readers.run_clock_start`, or a
        later realization's start).
    file_times : float64 array (N,)
        The RESOLVED record axis (seconds); the indices are the same on the
        source stamps.
    n_steps : int
    dt : float
        Step length, s (its magnitude is used).
    time_dir : int
        +1 forward, -1 backward.
    snap : float, optional
        The run loop's snap band, s: a time this close to a record counts as
        on it (``tracking.py``: ``_snapshot_band(dt) = 1e-5·max(|dt|, 1)`` for
        time-interpolated RK2/RK4, ``5e-10·max(|dt|, 1)`` for Euler).  The
        caller passes the band of its integrator; None means the RK band.
        Backward starts use ``max(1e-6, snap)``, as the loop's downward shift.
        Not read in discrete mode.

    Returns
    -------
    int64 array
    """
    ft = np.asarray(file_times, dtype=np.float64)
    n = ft.size
    direction = 1 if time_dir >= 0 else -1
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    if not temporal_interp:
        idx = int(start_idx) + direction * np.arange(int(n_steps) + 1, dtype=np.int64)
        return idx[(idx >= 0) & (idx < n)]
    from .preflight import preflight_clock
    _, t_first, t_last = preflight_clock(
        temporal_interp=True, sim_time_start=sim_time_start, start_idx=int(start_idx),
        file_times=ft, n_time_total=n, n_steps=int(n_steps), dt=abs(float(dt)),
        time_dir=direction, on_exhausted="stop", cycle=None)
    # the run loop's snap band: a time this close to a record is on it
    tol = (1e-5 * max(abs(float(dt)), 1.0)) if snap is None else float(snap)
    if direction < 0:
        tol = max(1e-6, tol)
    if direction > 0:
        first = int(np.searchsorted(ft, t_first + tol, side="right")) - 1
        last = int(np.searchsorted(ft, t_last - tol, side="left"))
    else:
        first = int(np.searchsorted(ft, t_first - tol, side="left"))
        last = int(np.searchsorted(ft, t_last + tol, side="right")) - 1
    first = min(max(first, 0), n - 1)
    last = min(max(last, 0), n - 1)
    if (last - first) * direction < 0:
        last = first
    return np.arange(first, last + direction, direction, dtype=np.int64)


# ---------------------------------------------------------------------------
# The cadence and the bounds
# ---------------------------------------------------------------------------


def _record_text(axis: SourceAxis, k: int) -> str:
    return f"record {int(k)} ({axis.labels[int(k)]})"


def calendar_form(axis: SourceAxis, indices: np.ndarray) -> Optional[str]:
    """``"month"`` or ``"year"`` when every two consecutive records of ``indices`` are one calendar
    month (28 to 31 days) or one calendar year (360 to 366 days) apart, else None."""
    from .streams import _is_month, _is_year
    idx = np.asarray(indices, dtype=np.int64)
    if axis.months is None or idx.size < 2:
        return None
    steps = list(zip(np.abs(np.diff(np.asarray(axis.seconds, dtype=np.float64)[idx])),
                     np.abs(np.diff(np.asarray(axis.months, dtype=np.int64)[idx])), strict=True))
    for form, holds in (("month", _is_month), ("year", _is_year)):
        if all(holds(float(d), int(dm)) for d, dm in steps):
            return form
    return None


def cadence_warning(cadence_s: float) -> Optional[str]:
    """The warning on ice records more than a day (and 60 s) apart, None for shorter intervals."""
    if cadence_s <= WARN_INTERVAL_S + CADENCE_TOL_S:
        return None
    from .streams import SLOW_ICE_TEXT, _interval_text
    return (f"the records of the ice velocity are up to {_interval_text(cadence_s)} apart, more "
            f"than a day; {SLOW_ICE_TEXT}")


def cadence_decision(axis: SourceAxis, indices: np.ndarray) -> Tuple[float, int]:
    """The record interval of the ice velocity on its source stamps.

    The intervals ``|Δt|`` between consecutive entries of ``indices`` (the
    records the run reads, :func:`records_read`) are taken on
    ``axis.seconds``.  At least one interval is needed; the largest minus the
    smallest is at most 60 s, except between records one calendar month or
    year apart (:func:`calendar_form`).

    Returns
    -------
    (float, int)
        The largest interval in seconds and the number of records.

    Raises
    ------
    ValueError
        Fewer than two records; a spread above 60 s.  The message names the
        largest and the smallest interval (the first on a tie), their records
        and the stamps.
    """
    idx = np.asarray(indices, dtype=np.int64)
    if idx.size < 2:
        raise ValueError("the ice cadence cannot be established from one record")
    sec = np.asarray(axis.seconds, dtype=np.float64)[idx]
    d = np.abs(np.diff(sec))
    i_max = int(np.argmax(d))
    d_max = float(d[i_max])
    largest = (f"{_seconds_text(d_max)} s between {_record_text(axis, idx[i_max])} and "
               f"{_record_text(axis, idx[i_max + 1])}")
    i_min = int(np.argmin(d))
    d_min = float(d[i_min])
    if d_max - d_min > CADENCE_TOL_S and calendar_form(axis, idx) is None:
        raise ValueError(
            f"the ice velocity records are not evenly spaced (to within "
            f"{_seconds_text(CADENCE_TOL_S)} s): the largest interval is {largest}, the "
            f"smallest {_seconds_text(d_min)} s between {_record_text(axis, idx[i_min])} and "
            f"{_record_text(axis, idx[i_min + 1])}")
    return d_max, int(idx.size)


def bounds_check(axis: SourceAxis, indices: np.ndarray, cadence_s: float) -> None:
    """Refuse a record whose CF bounds width differs from the cadence by more than 60 s; between
    records one calendar month or year apart, one whose width is not that of a month or a year.

    No-op when no source has bounds (``axis.widths is None``); records of a
    source without bounds (NaN widths) are not checked.  Only ``indices``
    (the records the run reads) are looked at.

    Raises
    ------
    ValueError
        Naming the first such record (index and stamp), its width and both
        bounds.
    """
    if axis.widths is None:
        return
    w = np.asarray(axis.widths, dtype=np.float64)
    form = calendar_form(axis, indices)
    lo_w, hi_w = {"month": (28 * 86400.0, 31 * 86400.0), "year": (360 * 86400.0, 366 * 86400.0),
                  None: (float(cadence_s), float(cadence_s))}[form]
    for k in np.asarray(indices, dtype=np.int64):
        width = float(w[k])
        if math.isfinite(width) and not (lo_w - CADENCE_TOL_S <= width <= hi_w + CADENCE_TOL_S):
            lo, hi = (axis.bounds[k] if axis.bounds is not None and axis.bounds[k] is not None
                      else ("?", "?"))
            raise ValueError(
                f"the averaging window of {_record_text(axis, k)} is {_seconds_text(width)} s "
                f"long (time bounds {lo} to {hi}), unlike the record interval "
                f"{_seconds_text(cadence_s)} s")


# ---------------------------------------------------------------------------
# The discrete clock
# ---------------------------------------------------------------------------


def check_discrete_clock(file_times: np.ndarray, labels: Optional[Sequence[str]], *,
                         start_idx: int, n_steps: int, dt: float, time_dir: int,
                         start_step: int = 0) -> None:
    """Discrete mode: every record the run reads sits on the step grid, cumulatively.

    The grid is the one of the run's origin: global step 0 starts on record
    ``k0 = start_idx − start_step·time_dir``.  For every global boundary
    ``g = start_step … start_step + n_steps`` whose record ``k = k0 +
    g·time_dir`` lies on the axis: ``|file_times[k] − (file_times[k0] +
    g·time_dir·|dt|)| ≤ max(0.1, 1e-3·|dt|)``.  So a call that continues a
    run (``start_step > 0``, a resumed leg) checks its boundaries against the
    grid the uncut run checked, never re-anchored on the record it resumes
    from.  Records outside the run's range are not looked at, so a gap
    elsewhere in the archive is not refused; a ``dt`` a little off the record
    interval is refused once the labels have drifted past the tolerance.

    Parameters
    ----------
    file_times : float64 array (N,)
        The RESOLVED record axis, s.  None or empty: nothing to check.
    labels : sequence of str or None
        Text of each record's time for the message; None: the time in seconds.
    start_idx, n_steps, dt, time_dir
        The call's discrete clock: its start record and step count.
    start_step : int
        The global step the call starts with (0: a fresh run).  When the
        origin record ``k0`` is not on the axis (a direct caller's
        inconsistent values) the call's start record is the anchor, at
        boundary ``start_step``.

    Raises
    ------
    ValueError
        At the first boundary off the grid, naming the record, its time, the
        difference and the boundary.
    """
    if file_times is None:
        return
    ft = np.asarray(file_times, dtype=np.float64)
    n = ft.size
    s = int(start_idx)
    if n == 0 or not 0 <= s < n:
        return
    direction = 1 if time_dir >= 0 else -1
    step = abs(float(dt))
    tol = max(0.1, 1e-3 * step)
    g0 = max(int(start_step), 0)
    k0 = s - g0 * direction
    if not 0 <= k0 < n:
        k0, g_anchor = s, g0
    else:
        g_anchor = 0
    t0 = ft[k0]
    for g in range(g0, g0 + int(n_steps) + 1):
        k = k0 + (g - g_anchor) * direction
        if not 0 <= k < n:
            break
        diff = abs(ft[k] - (t0 + (g - g_anchor) * direction * step))
        if diff > tol:
            label = labels[k] if labels is not None else f"{_seconds_text(ft[k])} s"
            raise ValueError(
                f"discrete mode advances one record per step: record {k} ({label}) is {diff:g} s "
                f"off the step grid at boundary {g}; set numerics.dt to the record interval, or "
                "numerics.temporal_interp: true")


# ---------------------------------------------------------------------------
# The units of the concentration, decided from the values
# ---------------------------------------------------------------------------

#: the largest record maximum of a fraction (a remap may overshoot 1 a little)
FRACTION_MAX = 1.01
#: the top of the band ``(FRACTION_MAX, AMBIGUOUS_MAX]``: neither a plausible
#: fraction nor an ice record in percent; the scan looks further
AMBIGUOUS_MAX = 15.0
#: the largest record maximum of a percentage
PERCENT_MAX = 101.0

_PERCENT_TOKENS = ("%", "percent", "percentage", "pct")
_FRACTION_TOKENS = ("1", "fraction", "frac", "0-1", "dimensionless", "")


@dataclass(frozen=True)
class UnitsScan:
    """The units scan of one segment (:func:`units_scan`).

    Attributes
    ----------
    kind : str
        ``"fraction"``, ``"percent"``, ``"ambiguous"`` (every record with ice
        has a maximum in ``(1.01, 15]``), ``"none"`` (no record with ice) or
        ``"refused"`` (a deciding maximum above 101).
    index : int or None
        The deciding record (position in the segment); None for
        ``"ambiguous"`` and ``"none"``.
    m : float or None
        The deciding record's maximum; for ``"ambiguous"`` the largest
        maximum of the band; None for ``"none"``.
    """

    kind: str
    index: Optional[int] = None
    m: Optional[float] = None


def _num(x: float) -> str:
    """A maximum as text: six significant digits, a whole number with ``.0``."""
    t = f"{float(x):.6g}"
    if not any(c in t for c in ".einf"):
        t += ".0"
    return t


def units_scan(maxima, start: int, direction: int) -> UnitsScan:
    """The units scan of one segment's record maxima.

    From record ``start`` along ``direction`` to the end of the segment in
    that direction (past the run's last record too).  A record whose maximum
    is not finite or ``<= 0`` holds no ice.  The first record with ice
    decides: ``M <= 1.01`` fraction, ``15 < M <= 101`` percent, ``M > 101``
    refused; ``1.01 < M <= 15`` opens the band, in which the first later
    maximum above 15 decides (percent, or refused above 101); none to the end
    -> ambiguous.  No record with ice -> none.

    Parameters
    ----------
    maxima : sequence of float
        The maximum over the run's nodes of each record of the segment, in
        file order; anything with ``len`` and indexing (read lazily: the scan
        stops at the deciding record).
    start : int
        Position of the first record the run reads in the segment.
    direction : int
        +1 forward, -1 backward.

    Returns
    -------
    UnitsScan
    """
    n = len(maxima)
    s = int(start)
    if not 0 <= s < n:
        raise ValueError(f"units scan: start record {s} outside the {n} records of the segment")
    step = 1 if direction >= 0 else -1
    stop = n if step > 0 else -1
    band_max = None
    for k in range(s, stop, step):
        raw = maxima[k]
        m = math.nan if raw is None else float(raw)
        if not math.isfinite(m) or m <= 0.0:
            continue
        if band_max is None:
            if FRACTION_MAX < m <= AMBIGUOUS_MAX:
                band_max = m
                continue
            if m <= FRACTION_MAX:
                return UnitsScan("fraction", k, m)
        elif m <= AMBIGUOUS_MAX:
            band_max = max(band_max, m)
            continue
        if m <= PERCENT_MAX:
            return UnitsScan("percent", k, m)
        return UnitsScan("refused", k, m)
    if band_max is not None:
        return UnitsScan("ambiguous", None, band_max)
    return UnitsScan("none", None, None)


def _at(scan: UnitsScan, label: str, stamps) -> str:
    """``record <k> (<time>) of <label>``, the time when the stamps are known."""
    k = int(scan.index)
    when = f" ({stamps[k]})" if stamps is not None and k < len(stamps) else ""
    return f"record {k}{when} of {label}"


def declared_units(text: Optional[str]) -> Optional[str]:
    """``"fraction"`` or ``"percent"`` of a units text of the configuration (the tokens of
    :func:`attribute_disagrees`); None for no text or another word."""
    t = (text or "").strip().lower()
    if t in _PERCENT_TOKENS:
        return "percent"
    return "fraction" if t and t in _FRACTION_TOKENS else None


def units_recheck(scans: Sequence[UnitsScan], labels: Sequence[str], *,
                  stamps: Optional[Sequence[Sequence[str]]] = None,
                  declared: Optional[str] = None, key: Optional[str] = None) -> str:
    """The decision across the segments a run reads, in travel order.

    The first segment must decide fraction or percent; one without any ice takes the units the
    configuration declares (as does an ambiguous one declared in percent).  A later segment is
    accepted when it decides the same units, when it holds no ice (``none``:
    no ice is 0 in both units, e.g. an ice-free year in a regional crop), or
    when it is ambiguous and the run is percent (a file with little ice);
    everything else is refused (the other units, an ambiguous segment in a
    fraction run, a maximum above 101).

    Parameters
    ----------
    scans : sequence of UnitsScan
        One per segment, in the order the run reads them.
    labels : sequence of str
        The segments' names (file or store paths).
    stamps : sequence of sequences of str, optional
        Per segment the text of each record's time, for the messages.
    declared : str, optional
        ``"fraction"`` or ``"percent"``: the units the configuration declares
        (:func:`declared_units`), used only where the values cannot decide.
    key : str, optional
        The setting that declares them, for the refusal.

    Returns
    -------
    str
        ``"fraction"`` or ``"percent"``.

    Raises
    ------
    ValueError
        Naming the segment, the record (index and time) and the maximum.
    """
    if not scans:
        raise ValueError("the concentration units cannot be decided: the run reads no record")

    def st(i):
        return stamps[i] if stamps is not None else None

    def refused(scan, i):
        return (f"the concentration maximum {_num(scan.m)} at {_at(scan, labels[i], st(i))} "
                f"is above {_num(PERCENT_MAX)}: neither a fraction nor a percentage")

    first = scans[0]
    way_out = f"; valid: {key}" if key else ""
    if first.kind == "none" or (first.kind == "ambiguous" and declared == "percent"):
        first = UnitsScan(declared or first.kind, None, None)
    if first.kind == "refused":
        raise ValueError(refused(first, 0))
    if first.kind == "ambiguous":
        raise ValueError(
            f"the concentration units cannot be decided from the values: every record with ice "
            f"of {labels[0]}, from the first record the run reads to the end of the file, has a "
            f"maximum in ({_num(FRACTION_MAX)}, {_num(AMBIGUOUS_MAX)}] (largest "
            f"{_num(first.m)}): neither a fraction nor a percentage with ice above "
            f"{_num(AMBIGUOUS_MAX)}{way_out}")
    if first.kind == "none":
        raise ValueError(
            f"the concentration units cannot be decided from the values: {labels[0]} has no "
            "record with ice (a finite maximum above 0) from the first record the run reads to "
            f"the end of the file{way_out}")
    kind = first.kind
    decided = (f"is declared as {kind}" if first.m is None else
               f"decided {kind} (maximum {_num(first.m)} at {_at(first, labels[0], st(0))})")
    for i in range(1, len(scans)):
        sc = scans[i]
        if (sc.kind in (kind, "none")
                or (sc.kind == "ambiguous" and kind == "percent")):
            continue
        if sc.kind == "refused":
            raise ValueError(refused(sc, i))
        if sc.kind == "ambiguous":
            raise ValueError(
                f"the concentration of {labels[i]} has only maxima in ({_num(FRACTION_MAX)}, "
                f"{_num(AMBIGUOUS_MAX)}] (largest {_num(sc.m)}), which are not fractions; the "
                f"run {decided}")
        raise ValueError(
            f"the concentration units change between the files: {labels[i]} decides {sc.kind} "
            f"(maximum {_num(sc.m)} at {_at(sc, labels[i], st(i))}); the run {decided}")
    return kind


def attribute_disagrees(units_attr: Optional[str], kind: str) -> bool:
    """True when a ``units`` attribute says the other units than ``kind``.

    Percent tokens: ``%``, ``percent``, ``percentage``, ``pct``; fraction
    tokens: ``1``, ``fraction``, ``frac``, ``0-1``, ``dimensionless`` (case
    and outer blanks ignored).  No attribute, an empty one or another word
    disagrees with nothing."""
    attr = (units_attr or "").strip().lower()
    if kind == "fraction":
        return attr in _PERCENT_TOKENS
    if kind == "percent":
        return attr != "" and attr in _FRACTION_TOKENS
    return False


def _units_words(kind: str, first: UnitsScan, label: str) -> str:
    """The decision in words: the deciding record of the first segment, or the declaration."""
    if first.kind == kind:
        return f"{kind} (max {_num(first.m)} at record {int(first.index)} of {label})"
    return f"{kind} (declared; no record of {label} decides it)"


def _units_warning(units: Optional[str], declared: Optional[str], name: str, kind: str,
                   text: str, first: UnitsScan, key: Optional[str] = None) -> Optional[str]:
    """The warning where the ``units`` attribute, or the units the configuration declares, say
    the other units than the values.  Where the first segment (``first``) decided nothing the
    declaration holds: then the attribute is compared with the setting ``key`` (None: whoever
    read the declaration has compared them, :func:`kelp.engine.units.check_units`)."""
    if first.kind != kind:
        if key is None or not attribute_disagrees(units, kind):
            return None
        return (f"the units attribute {units!r} of {name} disagrees with {key}: {declared!r}; "
                f"using {text}")
    if declared is not None and attribute_disagrees(declared, kind):
        what = f"the units {declared!r} the configuration declares for {name} disagree"
    elif attribute_disagrees(units, kind):
        what = f"the units attribute {units!r} of {name} disagrees"
    else:
        return None
    return f"{what} with the values; using {text} (the units are decided from the values)"


def units_attribute(ds, conc_var: str) -> Optional[str]:
    """The ``units`` attribute of ``conc_var`` in ``ds`` (attributes, then
    encoding), None when it has none."""
    var = ds[conc_var]
    u = var.attrs.get("units", var.encoding.get("units"))
    return None if u is None else str(u)


@dataclass(frozen=True)
class Segment:
    """One source file or store of the concentration the run reads.

    Attributes
    ----------
    label : str
        Its path.
    merged : int64 array
        The merged record index of each of its records, in file order.
    start : int
        Position in ``merged`` of the first record the run reads there.
    stamps : tuple of str
        Each record's decoded stamp as written in the source (ISO text).
    """

    label: str
    merged: np.ndarray
    start: int
    stamps: Tuple[str, ...] = ()


def _conc_sources(reader_name: str, ds, config, conc_var: str):
    """``[(path, opener)]`` of the sources of ``conc_var``, in time order; those of
    ``variable_files`` where the reader has it."""
    from pathlib import Path
    import xarray as xr
    from kelp.readers import _detect_engine, get_reader
    own = getattr(get_reader(reader_name), "variable_files", None)
    if own is not None:
        return own(config, conc_var)

    def plain(p):
        return lambda: xr.open_dataset(str(p), engine=_detect_engine(p), decode_times=False)

    main = config.data.ncinput
    if reader_name == "healpix":
        from kelp.readers.healpix import _open_healpix_store, _variable_sources
        path = _variable_sources(ds).get(str(conc_var)) or main
        return [(str(path), lambda: _open_healpix_store(path))]
    # ``~`` expanded before the engine is detected, as Fesom2Reader.open_dataset
    # does (a Zarr store without the suffix is found by its metadata file)
    src = Path(main).expanduser()
    if reader_name == "fesom2":
        if src.is_dir() and _detect_engine(src) != "zarr":
            from kelp.readers.fesom2 import _fesom2_var_files
            files = _fesom2_var_files(src, conc_var)
            if files:
                return [(str(f), plain(f)) for f in files]
    return [(str(src), plain(src))]


def conc_segments(reader_name: str, ds, config, conc_var: str, indices: np.ndarray,
                  time_dir: int):
    """The source files of the concentration a run reads, in the order it reads them.

    FESOM2 yearly layout: one segment per ``<conc_var>.fesom.<YYYY>.nc``
    whose records meet ``indices``; its records are mapped to the merged axis
    by order (record ``k`` of the ``j``-th file is merged record ``sum(n_i,
    i < j) + k``, the order the reader combines the yearly files in), from a
    header-only open of each file with the reader's opener
    (:func:`source_axis`).  A single file or store is one segment;
    HEALPix: the store holding ``conc_var`` (a ``data.ncinput_scalars`` store
    joined into ``ds``, else the main store ``data.ncinput``).  A file the run
    does not reach is neither a segment nor opened for values.

    Parameters
    ----------
    reader_name : str
        ``config.mesh.type``.
    ds : xarray.Dataset
        The run's opened dataset.
    config : AppConfig
        ``data.ncinput`` is read.
    conc_var : str
    indices : int array
        The merged records the run reads, in travel order
        (:func:`records_read`).
    time_dir : int
        +1 forward, -1 backward.

    Returns
    -------
    list of Segment
        In travel order; ``start`` is the first record the run reads in the
        segment (the run's start record in the first, the segment's first
        record in the travel direction in later ones).

    Raises
    ------
    ValueError
        ``conc_var`` not in ``ds`` (listing the variables present); the
        sources' records not adding up to the dataset's.
    """
    if conc_var not in ds.variables:
        raise ValueError(f"{conc_var} is not in the dataset; variables present: "
                         f"{sorted(str(v) for v in ds.data_vars)}")
    opened = []
    try:
        for path, opener in _conc_sources(reader_name, ds, config, conc_var):
            opened.append((path, opener()))
        axis = source_axis(opened)
    finally:
        for _, d in opened:
            d.close()
    n_total = int(ds.sizes.get("time", 0))
    n_sources = sum(n for _, _, n in axis.files)
    if n_sources != n_total:
        raise ValueError(
            f"the source files of {conc_var} hold {n_sources} records, the dataset {n_total}; "
            f"files: {[p for p, _, _ in axis.files]}")
    idx = np.asarray(indices, dtype=np.int64).ravel()
    found = []
    for path, first, n in axis.files:
        inside = np.nonzero((idx >= first) & (idx < first + n))[0]
        if inside.size == 0:
            continue
        pos = int(inside[0])
        found.append((pos, Segment(label=path,
                                   merged=np.arange(first, first + n, dtype=np.int64),
                                   start=int(idx[pos]) - first,
                                   stamps=tuple(axis.labels[first:first + n]))))
    found.sort(key=lambda t: t[0])
    return [seg for _, seg in found]


class _RecordMaxima:
    """The maximum over the run's nodes of each record of a segment, read
    on first access through the reader's scalar read."""

    def __init__(self, reader, ds, mesh, mode, conc_var, merged, read_kw):
        self._args = (reader, ds, mesh, mode, conc_var, read_kw)
        self._merged = merged
        self._cache = {}

    def __len__(self):
        return int(len(self._merged))

    def __getitem__(self, k):
        k = int(k)
        if k not in self._cache:
            reader, ds, mesh, mode, conc_var, read_kw = self._args
            arr = reader.read_scalar_fields(ds, int(self._merged[k]), mesh, [conc_var], mode,
                                            **read_kw)[conc_var]
            a = np.asarray(arr, dtype=np.float64)
            a = a[np.isfinite(a)]
            self._cache[k] = float(a.max()) if a.size else math.nan
        return self._cache[k]


def decide_units(reader, ds, mesh, config, conc_var: str, indices: np.ndarray,
                 time_dir: int, declared: Optional[str] = None
                 ) -> Tuple[float, str, Optional[str]]:
    """The units of the concentration, decided from the values.

    Per segment (:func:`conc_segments`) the maxima over the run's nodes of
    each record from the first record the run reads there to the end of the
    file in the travel direction (:func:`units_scan`, read lazily through
    ``reader.read_scalar_fields``, the path of the per-step scalars, with
    ``readers.open_water_kwargs``, so a record without a finite value in a
    HEALPix concentration store is open water, a record without ice); the
    segments together decide (:func:`units_recheck`).  Never from the
    ``units`` attribute: an attribute that disagrees gives the warning.

    Parameters
    ----------
    reader : reader class
    ds : xarray.Dataset
    mesh : Mesh
    config : AppConfig
        ``mesh.type``, ``data.ncinput`` and ``mode`` are read.
    conc_var : str
    indices : int array
        The merged records the run reads, in travel order.
    time_dir : int
    declared : str, optional
        ``modules.sea_ice.conc_units``: the units where no record holds ice.

    Returns
    -------
    (float, str, str or None)
        ``scale`` (1.0 fraction, 0.01 percent); the decision text
        ``"<fraction|percent> (max <M> at record <k> of <segment>)"``; the
        warning when the ``units`` attribute or ``declared`` disagrees, else None.

    Raises
    ------
    ValueError
        The refusals of :func:`conc_segments` and :func:`units_recheck`.
    """
    from kelp.readers import open_water_kwargs
    mesh_type = config.mesh.type
    segs = conc_segments(mesh_type, ds, config, conc_var, indices, time_dir)
    read_kw = open_water_kwargs(mesh_type, (None, conc_var, None))
    direction = 1 if time_dir >= 0 else -1
    scans = [units_scan(_RecordMaxima(reader, ds, mesh, config.mode, conc_var, s.merged,
                                      read_kw), s.start, direction) for s in segs]
    labels = [s.label for s in segs]
    kind = units_recheck(scans, labels, stamps=[s.stamps for s in segs],
                         declared=declared_units(declared),
                         key='modules.sea_ice.conc_units: "1" (fraction) or "%"')
    text = _units_words(kind, scans[0], labels[0])
    warning = _units_warning(units_attribute(ds, conc_var), declared, conc_var, kind, text,
                             scans[0], "modules.sea_ice.conc_units")
    return (1.0 if kind == "fraction" else 0.01), text, warning


class _StreamMaxima:
    """The maximum over the run's nodes of each record of one file of a stream
    role, read on first access through the stream reader's record read (open
    water allowed, no guard)."""

    def __init__(self, reader, ds, grid, mode, role, names, level, first, n):
        self._args = (reader, ds, grid, mode, role, names, level)
        self._first = int(first)
        self._n = int(n)
        self._cache = {}

    def __len__(self):
        return self._n

    def __getitem__(self, k):
        k = int(k)
        if k not in self._cache:
            reader, ds, grid, mode, role, names, level = self._args
            arr = reader.read_stream_record(ds, self._first + k, grid, {role: names}, level,
                                            mode, open_water_ok=(role,), ice_guard=None)[role]
            a = np.asarray(arr, dtype=np.float64)
            a = a[np.isfinite(a)]
            self._cache[k] = float(a.max()) if a.size else math.nan
        return self._cache[k]


def stream_units(reader, ds, grid, mode, source, role: str, indices, *, direction: int,
                 names=None, level=None, declared: Optional[str] = None):
    """The units of an ice stream's concentration role, decided from the values.

    The rule of :func:`decide_units` on a stream: one segment per file of the role's
    source variable (``source.files``, ``source.file_counts``: file ``j`` holds the
    records ``sum(file_counts[:j]) .. + file_counts[j] - 1``) that ``indices`` meet,
    in the order the run reads them; each scanned by :func:`units_scan` from the first
    record the run reads there to the end of the file in the travel direction, the
    maxima read lazily through ``reader.read_stream_record(..., open_water_ok=(role,),
    ice_guard=None)``; the segments decided together by :func:`units_recheck`.  Never
    from the ``units`` attribute: one that disagrees gives the warning of :func:`decide_units`.
    The decision text (``units_text``, the ``ice_conc_units_decision`` attribute) names
    the file by its base name; the refusals and the warning keep the full path.

    Parameters
    ----------
    reader : stream reader class
    ds : xarray.Dataset
        The opened stream.
    grid : MeshGrid
    mode : the run's mode settings
    source : SourceVar
        The time axis and files of the role's (first) source variable.
    role : str
        The concentration role.
    indices : int array
        The stream records the run reads, in travel order.
    direction : int
        +1 forward, -1 backward.
    names : tuple of str, optional
        The role's source variables (summed); default ``(source.name,)``.
    level : str or None
        The role's level.
    declared : str, optional
        The role's ``units:`` entry: the units where no record holds ice.

    Returns
    -------
    kelp.engine.streams.StreamIce

    Raises
    ------
    ValueError
        The refusals of :func:`units_recheck`.
    """
    from .streams import StreamIce
    names = tuple(names) if names else (str(source.name),)
    counts = tuple(int(n) for n in (getattr(source, "file_counts", ()) or ()))
    files = tuple(source.files)
    if not counts:
        counts = (int(len(source.source_labels)),)
        files = files[:1] or ("?",)
    idx = np.asarray(indices, dtype=np.int64).ravel()
    found = []
    first = 0
    for path, n in zip(files, counts):
        inside = np.nonzero((idx >= first) & (idx < first + n))[0]
        if inside.size:
            pos = int(inside[0])
            found.append((pos, str(path), first, n, int(idx[pos]) - first,
                          tuple(source.source_labels[first:first + n])))
        first += n
    found.sort(key=lambda t: t[0])
    step = 1 if direction >= 0 else -1
    scans = [units_scan(_StreamMaxima(reader, ds, grid, mode, role, names, level, f0, n),
                        start, step) for _pos, _path, f0, n, start, _st in found]
    labels = [path for _pos, path, _f0, _n, _start, _st in found]
    kind = units_recheck(scans, labels, stamps=[st for *_rest, st in found],
                         declared=declared_units(declared),
                         key=f'the units in the stream\'s variables, {role}: {{name: '
                             f'{source.name}, units: "1"}} (fraction) or "%"')
    text = _units_words(kind, scans[0], labels[0])
    attr = source.units_attr
    warning = _units_warning(attr, declared, source.name, kind, text, scans[0])
    # the attribute names the file by its base name, as the aux_stream_<name> attributes
    # do, so shards and resumed legs whose data sit in another folder compare equal
    return StreamIce(role=str(role), scale=1.0 if kind == "fraction" else 0.01,
                     units_text=_units_words(kind, scans[0], Path(str(labels[0])).name),
                     units_warning=warning,
                     units_attribute=None if attr is None else str(attr))


# ---------------------------------------------------------------------------
# The run-level decision: the preflight of every realization
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IceDecision:
    """The data decisions of a pure-ice run for one realization (its own window).

    Made by :func:`preflight_ice` before any output; the run attaches it to
    the realization's preflighted modules as ``ResolvedModules.primary_ice``
    and builds the ice step and the reads from it.

    Attributes
    ----------
    module : str
        The module that masks the primary field.
    conc_var : str
        The concentration variable.
    floor : float
        The validity floor of a node (inclusive).
    scale : float
        1.0 for a fraction, 0.01 for percent (decided from the values).
    units_text : str
        The units decision in words (:func:`decide_units`).
    units_warning : str or None
        The warning when the ``units`` attribute disagrees with the values.
    units_attribute : str or None
        The ``units`` attribute of the concentration, None when it has none.
    frame_text : str
        The vector frame of the sources of ``u`` and ``v``
        (:func:`kelp.readers.check_fesom_frame`, the distinct outcomes joined).
    clock_text : str
        The declared clock in words (:func:`clock_text`).
    cadence_s : float
        The record interval on the source stamps, s.
    n_records : int
        The number of records the run reads.
    discrete : bool
        The run's time mode (``numerics.temporal_interp: false``).
    wet_mask_text : str or None
        HEALPix: where the wet mask comes from; None otherwise.
    on_sides : bool
        The ice velocity is on the cell sides, and the ice that of the containing cell.
    """

    module: str
    conc_var: str
    floor: float
    scale: float
    units_text: str
    units_warning: Optional[str]
    units_attribute: Optional[str]
    frame_text: str
    clock_text: str
    cadence_s: float
    n_records: int
    discrete: bool
    wet_mask_text: Optional[str]
    on_sides: bool = False


def _vector_sources(reader_name: str, ds, config, var: str, separate):
    """``[(path, opener)]`` of the sources of the vector component ``var``:
    the yearly files of a FESOM2 directory, the separate file(s) ``separate``
    (``data.ncinput_v``) when given, the store a HEALPix variable was joined
    from, else ``data.ncinput``."""
    if separate:
        from kelp.readers import _detect_engine
        import xarray as xr
        paths = [separate] if isinstance(separate, str) else list(separate)
        if reader_name == "healpix":
            from kelp.readers.healpix import _open_healpix_store
            return [(str(p), (lambda p=p: _open_healpix_store(p))) for p in paths]
        return [(str(p), (lambda p=p: xr.open_dataset(str(p), engine=_detect_engine(p),
                                                      decode_times=False)))
                for p in paths]
    return _conc_sources(reader_name, ds, config, var)


def ice_sources(config, reader_name: str, ds) -> list:
    """The header pass: the sources of ``mode.var_u``, opened header-only
    with the reader's own opener, in time order (the FESOM2 yearly files,
    else ``data.ncinput``; on HEALPix the main store).  The caller closes
    them.

    Returns
    -------
    list of (str, xarray.Dataset)
    """
    opened = []
    try:
        for path, opener in _conc_sources(reader_name, ds, config, str(config.mode.var_u)):
            opened.append((path, opener()))
    except BaseException:
        for _, d in opened:
            d.close()
        raise
    return opened


def _frame_texts(sources) -> list:
    """The frame summary of each opened source (the rule itself ran in the readers)."""
    from kelp.readers import check_fesom_frame
    return [check_fesom_frame(d.attrs, path) for path, d in sources]


def frame_summary(config, reader_name: str, ds, u_sources=None) -> str:
    """The vector frame of the sources of ``u`` and ``v``: the distinct
    outcomes of :func:`kelp.readers.check_fesom_frame` on each source's
    global attributes, in order, joined by ``"; "``.  ``u_sources`` are the
    already opened sources of ``u`` (:func:`ice_sources`); the sources of
    ``v`` are opened header-only and closed here."""
    texts = []
    if u_sources is None:
        u_sources = ice_sources(config, reader_name, ds)
        try:
            texts.extend(_frame_texts(u_sources))
        finally:
            for _, d in u_sources:
                d.close()
    else:
        texts.extend(_frame_texts(u_sources))
    separate = getattr(config.data, "ncinput_v", "") or None
    if reader_name == "healpix":
        separate = None          # a joined v names its store in the dataset
    opened = []
    try:
        for path, opener in _vector_sources(reader_name, ds, config, str(config.mode.var_v),
                                            separate):
            opened.append((path, opener()))
        texts.extend(_frame_texts(opened))
    finally:
        for _, d in opened:
            d.close()
    distinct = []
    for t in texts:
        if t not in distinct:
            distinct.append(t)
    return "; ".join(distinct)


def _shortest_edges(mesh) -> np.ndarray:
    """The great-circle length (m, on ``mesh.r_earth``) of each node's
    shortest incident element edge; ``inf`` for a node of no element."""
    from kelp.core.geometry import great_circle_distance
    en = np.asarray(mesh.elem_nodes)
    n_nodes = int(np.asarray(mesh.nodes_lon).shape[0])
    lon = np.asarray(mesh.nodes_lon, dtype=np.float64)
    lat = np.asarray(mesh.nodes_lat, dtype=np.float64)
    h = np.full(n_nodes, np.inf, dtype=np.float64)
    nv = en.shape[1]
    for k in range(nv):
        a = en[:, k]
        b = en[:, (k + 1) % nv]
        # a padded slot (-1) closes the ring at the last valid vertex
        if nv > 3:
            b = np.where(b < 0, en[:, 0], b)
        ok = (a >= 0) & (b >= 0) & (a != b)
        a, b = a[ok], b[ok]
        d = great_circle_distance(lon[a], lat[a], lon[b], lat[b], radius=float(mesh.r_earth))
        np.minimum.at(h, a, d)
        np.minimum.at(h, b, d)
    return h


def speed_warning(mesh, u, v, A, scale: float, floor: float, dt: float) -> Optional[str]:
    """The step-length warning of a pure-ice run on one record.

    Over the nodes with a finite concentration ``A·scale ≥ floor`` and
    finite ``u``, ``v``: ``q = |u_ice|·|dt| / h_node`` with ``h_node`` the
    node's shortest incident edge (great-circle length on ``mesh.r_earth``).
    A warning when the 99th percentile of ``q`` exceeds 0.5; None otherwise
    (also without such nodes).
    """
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    a = np.asarray(A, dtype=np.float64) * float(scale)
    ice = np.isfinite(a) & (a >= float(floor)) & np.isfinite(u) & np.isfinite(v)
    if not np.any(ice):
        return None
    h = _shortest_edges(mesh)
    q = np.hypot(u[ice], v[ice]) * abs(float(dt)) / h[ice]
    p99 = float(np.percentile(q, 99.0))
    if not p99 > 0.5:
        return None
    return ("the ice moves more than half the shortest incident edge in one step at more "
            f"than 1 % of the ice nodes (99th percentile {p99:.3g}); consider a smaller "
            "numerics.dt")


def _snap_band(integrator: str, temporal_interp: bool, dt: float) -> float:
    """The run loop's snap band (``tracking.py``): ``1e-5·max(|dt|, 1)`` for a
    time-interpolated multistage integrator, else ``5e-10·max(|dt|, 1)``."""
    if temporal_interp and integrator in ("rk2", "rk4", "rk45"):
        return 1e-5 * max(abs(float(dt)), 1.0)
    return 5e-10 * max(abs(float(dt)), 1.0)


def _thick_what(thick_is_volume: bool) -> str:
    """The words of a refusal about the ``conc_at`` variable of a pure-ice run."""
    return "ice volume variable" if thick_is_volume else "ice thickness variable"


def _decide(config, mesh, reader, ds, conc_var: str, floor: float, module: str, *,
            start_idx: int, sim_time_start: Optional[float], file_times, n_steps: int,
            dt: float, time_dir: int, temporal_interp: bool,
            thick_var: Optional[str] = None, thick_is_volume: bool = False,
            conc_units: Optional[str] = None) -> IceDecision:
    import warnings
    reader_name = str(config.mesh.type)
    if thick_var is not None and thick_var not in ds.variables:
        raise ValueError(f"the {_thick_what(thick_is_volume)} {thick_var!r} (the conc_at "
                         "field requirement) is not in the dataset")
    # the velocity layout: FESIM writes its velocities on the nodes, a C-grid model on the
    # cell sides
    on_sides = mesh.sides is not None
    probe = getattr(reader, "probe_uv_layout", None)
    if probe is not None and probe(ds, config.mode, mesh) != ("side" if on_sides else "node"):
        raise ValueError("element u, v are refused: FESIM velocities are node fields")
    from ..readers._declare import declaration
    clock = clock_text(config.data, declaration(reader_name).clock_from_files)
    if file_times is None:
        raise ValueError("the time axis of the ice velocity could not be decoded; pure ice "
                         "reads the record times (a time coordinate with a calendar epoch)")
    direction = 1 if time_dir >= 0 else -1
    # the header pass: the source stamps and bounds of u, before any placement
    u_sources = ice_sources(config, reader_name, ds)
    try:
        axis = source_axis(u_sources)
        frame = ("none: speeds through the cell sides" if on_sides
                 else frame_summary(config, reader_name, ds, u_sources=u_sources))
    finally:
        for _, d in u_sources:
            d.close()
    indices = records_read(temporal_interp=bool(temporal_interp), start_idx=int(start_idx),
                           sim_time_start=sim_time_start, file_times=file_times,
                           n_steps=int(n_steps), dt=float(dt), time_dir=direction,
                           snap=_snap_band(config.numerics.integrator, bool(temporal_interp),
                                           float(dt)))
    if axis.seconds.size != np.asarray(file_times).size:
        raise ValueError(f"the sources of {config.mode.var_u} hold {axis.seconds.size} records, "
                         f"the dataset {np.asarray(file_times).size}")
    cadence_s, n_records = cadence_decision(axis, indices)
    bounds_check(axis, indices, cadence_s)
    text = cadence_warning(cadence_s)
    if text is not None:
        warnings.warn(f"modules.{module}: {text}", UserWarning, stacklevel=3)
    if not temporal_interp:
        check_discrete_clock(file_times, axis.labels, start_idx=int(start_idx),
                             n_steps=int(n_steps), dt=float(dt), time_dir=direction)
    scale, units_text, units_warning = decide_units(reader, ds, mesh, config, conc_var,
                                                    indices, direction, declared=conc_units)
    if units_warning is not None:
        warnings.warn(units_warning, UserWarning, stacklevel=3)
    wet_mask_text = None
    if reader_name == "healpix":
        names = list(getattr(config.mesh, "wet_mask_vars", None) or ())
        wet_mask_text = f"{', '.join(names)} at record 0 of {config.mesh.meshpath}"
    # the step-length warning on the start record, read with the concentration
    # (on HEALPix and on cell sides as the steps read it: open water allowed, no zeroing)
    n_time = int(np.asarray(file_times).size)
    k0 = max(0, min(int(start_idx), n_time - 1))
    # the thickness or volume (conc_at) is probed in the same read: present and on the nodes,
    # with velocities on the cell sides on the cells
    read_kw = {"sample_vars": [conc_var] + ([thick_var] if thick_var is not None else [])}
    if reader_name == "healpix":
        from kelp.readers.healpix import IceReadArgs
        read_kw["ice"] = IceReadArgs(conc_var=conc_var, floor=float(floor), scale=float(scale),
                                     thick_var=thick_var)
    elif on_sides:
        read_kw["keep_gaps"] = True
    elif hasattr(reader, "ice_read_kwargs"):
        read_kw.update(reader.ice_read_kwargs(
            conc_var=conc_var, floor=float(floor), scale=float(scale), thick_var=thick_var,
            thick_is_volume=thick_is_volume))
    try:
        rec = reader.read_velocities(ds, k0, mesh, config.mode, **read_kw)
    except ValueError as exc:
        if thick_var is None or repr(thick_var) not in str(exc):
            raise
        raise ValueError(f"the {_thick_what(thick_is_volume)} {thick_var!r}: {exc}") from exc
    if thick_var is not None:
        h = np.asarray((rec.scalars or {}).get(thick_var))
        n, what = ((mesh.n_elements, "cell") if on_sides else (mesh.n_nodes, "node"))
        if h.ndim != 1 or h.size != int(n):
            raise ValueError(f"the {_thick_what(thick_is_volume)} {thick_var!r} is not a {what} "
                             f"field: shape {h.shape} at record {k0}, expected ({int(n)},)")
    text = None if on_sides else speed_warning(mesh, rec.u, rec.v, (rec.scalars or {})[conc_var],
                                               scale, floor, dt)
    if text is not None:
        warnings.warn(text, UserWarning, stacklevel=3)
    return IceDecision(module=str(module), conc_var=str(conc_var), floor=float(floor),
                       scale=float(scale), units_text=units_text, units_warning=units_warning,
                       units_attribute=units_attribute(ds, conc_var), frame_text=frame,
                       clock_text=clock, cadence_s=float(cadence_s), n_records=int(n_records),
                       discrete=not bool(temporal_interp), wet_mask_text=wet_mask_text,
                       on_sides=on_sides)


def preflight_ice(config, mesh, reader, ds, resolved, *, start_idx: int,
                  sim_time_start: Optional[float], file_times, n_steps: int, dt: float,
                  time_dir: int, temporal_interp: bool, realization: int) -> IceDecision:
    """The data checks and decisions of a pure-ice run for one realization.

    In order: the velocity layout (node fields, or speeds on the sides of a
    mesh with ``sides``); the header pass over
    the sources of ``mode.var_u`` (:func:`ice_sources`, :func:`source_axis`);
    the records the realization reads (:func:`records_read`, with the run
    loop's snap band); the cadence on the source stamps
    (:func:`cadence_decision`) and the bounds (:func:`bounds_check`); in
    discrete mode the cumulative clock (:func:`check_discrete_clock`) on the
    resolved axis; the units (:func:`decide_units`; its warning is emitted);
    the vector frame (:func:`frame_summary`; speeds through cell sides have
    none); the wet-mask text (HEALPix);
    the start record, read with the concentration (on HEALPix the pure-ice
    read ``ice=``, on cell sides ``keep_gaps=True``), and on it the
    step-length warning (:func:`speed_warning`; not on cell sides).
    With a ``conc_at`` thickness or volume on the primary
    stream (``resolved.ice_source.thick``) the variable is probed in the
    same read: missing from the dataset, or not a field of the nodes (the
    cells), it is refused with its name.  Nothing is written.

    Parameters
    ----------
    config : AppConfig
    mesh : Mesh
    reader : reader class
    ds : xarray.Dataset
        The run's opened dataset.
    resolved : ResolvedModules
        ``primary_mask`` is set.
    start_idx, sim_time_start
        The realization's start.
    file_times : float64 array
        The resolved record axis (s).
    n_steps : int
    dt : float
    time_dir : int
    temporal_interp : bool
    realization : int
        The realization's index; named in the message when ``time.num_runs``
        is above 1.

    Returns
    -------
    IceDecision

    Raises
    ------
    ValueError
        ``modules.<module>: [realization <k>: ]<refusal>``.
    """
    from .preflight import _module_error
    module, conc_var, floor = resolved.primary_mask
    src = getattr(resolved, "ice_source", None)
    thick = (str(src.thick) if src is not None and src.kind == "primary"
             and src.thick is not None else None)
    conc_units = next((m.config.get("conc_units") for m in resolved.modules
                       if m.name == str(module)), None)
    try:
        return _decide(config, mesh, reader, ds, str(conc_var), float(floor), str(module),
                       start_idx=start_idx, sim_time_start=sim_time_start,
                       file_times=file_times, n_steps=n_steps, dt=dt, time_dir=time_dir,
                       temporal_interp=temporal_interp, thick_var=thick,
                       thick_is_volume=bool(thick is not None and src.thick_is_volume),
                       conc_units=conc_units)
    except ValueError as exc:
        text = str(exc)
        if int(getattr(config.time, "num_runs", 1) or 1) > 1:
            text = f"realization {int(realization)}: {text}"
        raise _module_error(str(module), ValueError(text)) from exc


# ---------------------------------------------------------------------------
# The end-of-step evaluation
# ---------------------------------------------------------------------------


def post_eval(state, mesh, vel, vel_next, dt_to_next, dt, time_dir, ice, run_mask) -> dict:
    """The concentration, the ice speed and the coastal flag at the step end.

    For the particles of ``run_mask`` (the post-hook statuses the resolver
    does not ignore) at their post-hook position, on the field the record
    sampler uses at the step end: interpolation mode the step's stage pair
    at ``alpha = dt / dt_to_next`` (``dt`` the loop's step length, so a step
    that snapped onto a record evaluates there exactly), or ``alpha = 0`` on
    the step's field without a next record; discrete mode the end-of-step
    record (the step's own record when there is none).

    Parameters
    ----------
    state : ParticleState
        The post-hook state.
    mesh : Mesh
    vel, vel_next, dt_to_next
        The step's fields, as the step function got them.
    dt : float
        The step length.
    time_dir : float
    ice : IceStepArgs
    run_mask : bool array (P,)

    Returns
    -------
    dict
        ``ice_conc``, ``ice_conc_ok``, ``ice_speed``, ``coastal`` and
        ``ice_end_all_masked`` (the stencil has no valid node), with a
        thickness variable (``ice.thick_name``) also ``ice_thick``,
        ``ice_thick_ok``: float64 arrays of length ``P``, zeros outside
        ``run_mask`` (and where no element contains the position).  The first
        four are those of :func:`kelp.numerics.ice_drift.ice_post_eval`, bit
        for bit.  With velocities on the cell sides:
        :func:`kelp.numerics.side_ice.side_ice_inputs` on the same fields.
    """
    if mesh.sides is not None:
        from kelp.numerics.side_ice import side_ice_inputs, side_step_records
        return side_ice_inputs(
            mesh, side_step_records(ice, vel, vel_next, dt_to_next, dt, time_dir),
            float(time_dir) * float(dt), time_dir, state.lon, state.lat, run_mask)
    from kelp.core.mesh import build_boundary_info
    from kelp.numerics import ice_drift
    from kelp.numerics.ice_drift import _ice_fields, _thick_fields
    (u_a, v_a, A_a, u_b, v_b, A_b, u_t, v_t, A_t,
     alpha0) = _ice_fields(vel, vel_next, ice.conc_name, discrete=ice.discrete, start=False)
    thick_name = getattr(ice, "thick_name", None)
    if thick_name is not None:
        H_a, H_b, H_t = _thick_fields(vel, vel_next, thick_name, discrete=ice.discrete,
                                      start=False)
    else:
        H_a = H_b = H_t = A_a
    if ice.discrete:
        alpha = 1.0
    elif vel_next is None or not dt_to_next:
        alpha = 0.0
    else:
        alpha = float(dt) / float(dt_to_next)
    build_boundary_info(mesh)
    P = int(state.n_particles)
    out_conc = np.zeros(P, dtype=np.float64)
    out_ok = np.zeros(P, dtype=np.uint8)
    out_speed = np.zeros(P, dtype=np.float64)
    out_coastal = np.zeros(P, dtype=np.uint8)
    out_end = np.zeros(P, dtype=np.uint8)
    out_thick = np.zeros(P, dtype=np.float64)
    out_thick_ok = np.zeros(P, dtype=np.uint8)
    ice_drift.ice_post_eval(P, np.ascontiguousarray(state.lon, dtype=np.float64),
                            np.ascontiguousarray(state.lat, dtype=np.float64),
                            np.ascontiguousarray(state.nearest_node),
                            np.ascontiguousarray(run_mask, dtype=np.bool_),
                            mesh.node_to_elems, mesh.node_to_elems_count, mesh.elem_nodes,
                            mesh.nodes_lon, mesh.nodes_lat,
                            u_a, v_a, u_b, v_b, u_t, v_t, A_a, A_b, A_t,
                            float(alpha0), float(alpha), float(ice.scale), float(ice.floor),
                            float(time_dir), float(mesh.r_earth), mesh._elem_is_coastal,
                            out_conc, out_ok, out_speed, out_coastal,
                            H_a, H_b, H_t, thick_name is not None,
                            bool(getattr(ice, "thick_is_volume", False)),
                            out_end, out_thick, out_thick_ok)
    out = {"ice_conc": out_conc, "ice_conc_ok": out_ok.astype(np.float64),
           "ice_speed": out_speed, "coastal": out_coastal.astype(np.float64),
           "ice_end_all_masked": out_end.astype(np.float64)}
    if thick_name is not None:
        out["ice_thick"] = out_thick
        out["ice_thick_ok"] = out_thick_ok.astype(np.float64)
    return out


def ice_inputs(post: dict, ice) -> dict:
    """The pure-ice inputs of the ``post_step`` kernels: the end-of-step
    values of :func:`post_eval` and the step's scratch of ``ice`` (``ice_conc0``,
    ``ice_conc0_ok``, ``ice_all_masked``, ``ice_outside``; with a thickness
    variable also ``ice_thick0``, ``ice_thick0_ok``), all float64."""
    out = dict(post)
    out["ice_conc0"] = np.asarray(ice.conc0, dtype=np.float64)
    out["ice_conc0_ok"] = np.asarray(ice.conc0_ok, dtype=np.float64)
    out["ice_all_masked"] = np.asarray(ice.all_masked, dtype=np.float64)
    out["ice_outside"] = np.asarray(ice.outside, dtype=np.float64)
    if getattr(ice, "thick_name", None) is not None:
        out["ice_thick0"] = np.asarray(ice.thick0, dtype=np.float64)
        out["ice_thick0_ok"] = np.asarray(ice.thick0_ok, dtype=np.float64)
    return out


def ice_stream_records(step_records, times, ice_source, scale: float, band: float):
    """The :class:`kelp.numerics.ice_drift.IceStreamRecords` of one step of an ice stream.

    Parameters
    ----------
    step_records : mapping of int to dict
        ``{record index: {role: float64 node array}}``: the records the step reads (the
        stream cache's records of the step; ``u``, ``v`` in the tracking frame).
    times : float64 array
        The stream's placed record times on the run clock (``StreamPlan.axis.seconds``).
    ice_source : kelp.engine.registry.IceSource
        The run's ice source (``conc`` the concentration role, ``thick`` the thickness or
        volume role or None, ``floor``).
    scale : float
        The concentration's units scale (``StreamPlan.ice.scale``).
    band : float
        The band within which a sample time is on a record (``streams.stream_band``).

    Returns
    -------
    IceStreamRecords
        The records in ascending index order: their times and ``(R, N)`` stacks.  The
        record rule on this subset gives the records of the full axis for every sample
        time of the step (each such time's records are in the subset).
    """
    from kelp.numerics.ice_drift import IceStreamRecords
    keys = sorted(int(k) for k in step_records)
    T = np.asarray(times, dtype=np.float64)
    recs = [step_records[k] for k in keys]

    def stack(role):
        return np.ascontiguousarray(np.stack([np.asarray(r[role], dtype=np.float64)
                                              for r in recs]))
    thick = ice_source.thick
    return IceStreamRecords(
        times=np.ascontiguousarray(T[keys]), u=stack("u"), v=stack("v"),
        conc=stack(ice_source.conc), thick=stack(thick) if thick is not None else None,
        thick_is_volume=bool(ice_source.thick_is_volume), scale=float(scale),
        floor=float(ice_source.floor), band=float(band))


def stream_ice_inputs(state, mesh, records, t_end: float, time_dir, run_mask,
                      all_masked=None) -> dict:
    """The ice inputs of the ``post_step`` kernels of a run whose ice source is a stream.

    The end-of-step evaluation (:func:`kelp.numerics.ice_drift.ice_post_eval_stream`) at
    the post-hook positions and the step end ``t_end`` on ``records``
    (:class:`kelp.numerics.ice_drift.IceStreamRecords`), for the particles of
    ``run_mask``.

    Returns
    -------
    dict
        ``ice_conc``, ``ice_conc_ok``, ``ice_speed``, ``coastal``, ``ice_end_all_masked``,
        ``ice_all_masked`` (``all_masked``, the scratch of the step's ice lock; zeros
        without one) and, with a thickness role, ``ice_thick``, ``ice_thick_ok``: float64
        arrays of length ``P``.  ``ice_conc0*``, ``ice_outside``, ``ice_thick0*`` are
        pure-ice inputs and absent.
    """
    if mesh.sides is not None:
        from kelp.numerics.side_ice import side_ice_inputs
        out = side_ice_inputs(mesh, records, t_end, time_dir, state.lon, state.lat, run_mask)
        out["ice_all_masked"] = (np.zeros(state.n_particles) if all_masked is None
                                 else np.asarray(all_masked, dtype=np.float64))
        return out
    from kelp.core.mesh import build_boundary_info
    from kelp.numerics.ice_drift import ice_post_eval_stream
    build_boundary_info(mesh)
    P = int(state.n_particles)
    out_conc = np.zeros(P, dtype=np.float64)
    out_ok = np.zeros(P, dtype=np.uint8)
    out_speed = np.zeros(P, dtype=np.float64)
    out_coastal = np.zeros(P, dtype=np.uint8)
    out_end = np.zeros(P, dtype=np.uint8)
    out_thick = np.zeros(P, dtype=np.float64)
    out_thick_ok = np.zeros(P, dtype=np.uint8)
    has_h = records.thick is not None
    ice_post_eval_stream(P, np.ascontiguousarray(state.lon, dtype=np.float64),
                         np.ascontiguousarray(state.lat, dtype=np.float64),
                         np.ascontiguousarray(state.nearest_node),
                         np.ascontiguousarray(run_mask, dtype=np.bool_), float(t_end),
                         mesh.node_to_elems, mesh.node_to_elems_count, mesh.elem_nodes,
                         mesh.nodes_lon, mesh.nodes_lat,
                         records.times, records.u, records.v, records.conc,
                         records.thick if has_h else records.conc, has_h,
                         bool(records.thick_is_volume), float(records.scale),
                         float(records.floor), float(records.band), float(time_dir),
                         float(mesh.r_earth), mesh._elem_is_coastal,
                         out_conc, out_ok, out_speed, out_coastal,
                         out_end, out_thick, out_thick_ok)
    am = (np.zeros(P, dtype=np.float64) if all_masked is None
          else np.asarray(all_masked, dtype=np.float64))
    out = {"ice_conc": out_conc, "ice_conc_ok": out_ok.astype(np.float64),
           "ice_speed": out_speed, "coastal": out_coastal.astype(np.float64),
           "ice_all_masked": am, "ice_end_all_masked": out_end.astype(np.float64)}
    if has_h:
        out["ice_thick"] = out_thick
        out["ice_thick_ok"] = out_thick_ok.astype(np.float64)
    return out


# ---------------------------------------------------------------------------
# The texts of a pure-ice run: the kelp info block and the global attributes
# ---------------------------------------------------------------------------

#: the meaning of the ice end, per time direction (the ``ice_end_meaning`` attribute)
END_MEANING_FORWARD = ("concentration below conc_min at the particle (melt, divergence or "
                       "drift into open water), or no ice node in the element")
END_MEANING_SIDES = ("concentration below conc_min at the particle (melt, divergence or "
                     "drift into open water), or no ice velocity in the cell")
END_MEANING_BACKWARD = "concentration below conc_min going back in time: formation"

#: every global attribute :func:`ice_attributes` can set (each is a core attribute name)
ICE_ATTRIBUTE_NAMES = (
    "ice_conc_var", "ice_conc_min", "ice_conc_floor", "ice_conc_units_decision",
    "ice_conc_units_attribute", "ice_conc_interp", "ice_vector_frame", "ice_wet_mask_source",
    "ice_clock", "ice_end_meaning")

#: the column of the values of the ``kelp info`` block (two spaces, the label padded to 15)
_LABEL_WIDTH = 15


def _setting(module_cfg, key: str):
    """A setting of the module that masks the primary field: a key of a
    mapping, else an attribute of the configured module; None when it has
    none."""
    if module_cfg is None:
        return None
    if isinstance(module_cfg, Mapping):
        return module_cfg.get(key)
    try:
        return getattr(module_cfg, key)
    except AttributeError:
        return None


def _plural(n: int, word: str) -> str:
    return f"{int(n)} {word}" + ("" if int(n) == 1 else "s")


def _n_fast_steps(module_cfg, dt) -> Optional[int]:
    """The resolved ``n_fast`` of the module (its ``n_fast_steps(dt)``, else
    the setting when it is a number)."""
    fn = _setting(module_cfg, "n_fast_steps")
    if callable(fn) and dt:
        return int(fn(float(dt)))
    value = _setting(module_cfg, "n_fast")
    return None if value is None else int(value)


def info_block(decision: IceDecision, config, module_cfg, *,
               dt: Optional[float] = None) -> list:
    """The ``kelp info`` block of a pure-ice run (one realization's decision).

    Parameters
    ----------
    decision : IceDecision
    config : AppConfig
        ``mode.var_u``, ``mode.var_v``, ``numerics.temporal_interp`` and
        (without ``dt``) ``numerics.dt`` are read.
    module_cfg : the configured module that masks the primary field, or its
        settings as a dict
        ``conc_min``, ``min_ice_free_steps``, ``landfast`` (with ``u_fast``,
        ``A_fast``, ``n_fast``, ``release_steps``, ``landfast_gate``,
        ``depth_max``), ``year_class`` and ``diagnostics`` (with ``thickness_var``,
        ``volume_var``) are read where the module has them;
        a line whose settings the module lacks is left out.
    dt : float, optional
        The run's step (s), for the resolved ``n_fast``; default
        ``numerics.dt``.

    Returns
    -------
    list of str
        ``Sea ice (pure-ice mode, modules.<m>):`` and the lines ``velocity``,
        ``concentration``, ``vector frame``, ``clock``, ``cadence``, ``wet
        mask`` (HEALPix only), ``end``, ``landfast``, ``year class``,
        ``diagnostics`` (only with ``diagnostics: true``), each label padded
        so that the values start at column 17.
    """
    if dt is None:
        dt = getattr(config.numerics, "dt", None)
    lines = [f"Sea ice (pure-ice mode, modules.{decision.module}):"]

    def row(label: str, value: str) -> None:
        lines.append(f"  {label + ':':<{_LABEL_WIDTH}}{value}")

    floor = _num_short(decision.floor)
    row("velocity", f"{config.mode.var_u}, {config.mode.var_v} (primary 2-D field), " + (
        f"{SIDE_SPEEDS_TEXT}; none in a cell with {decision.conc_var} < {floor}"
        if decision.on_sides else
        f"stencil masked where {decision.conc_var} < {floor} (masked_barycentric)"))
    attr = decision.units_attribute
    if attr is None:
        note = "no units attribute"
    elif attribute_disagrees(attr, "fraction" if decision.scale == 1.0 else "percent"):
        note = f'units attribute "{attr}" disagrees'
    else:
        note = f'units attribute "{attr}" agrees'
    row("concentration", f"{decision.conc_var}, decided {decision.units_text}; {note}")
    row("vector frame", decision.frame_text)
    mode = "discrete mode" if decision.discrete else "interpolation mode"
    row("clock", f"{decision.clock_text}; {mode}")
    row("cadence", f"{_seconds_text(decision.cadence_s)} s over the "
                   f"{_plural(decision.n_records, 'record')} the run reads")
    if decision.wet_mask_text is not None:
        row("wet mask", decision.wet_mask_text)
    conc_min = _setting(module_cfg, "conc_min")
    n_free = _setting(module_cfg, "min_ice_free_steps")
    if conc_min is not None and n_free is not None:
        row("end", f"RETIRED/ICE_ABSENT after {_plural(n_free, 'step end')} with "
                   f"A < {_num_short(conc_min)}, or at once when a stage has no ice "
                   + ("velocity in its cell" if decision.on_sides else "node"))
    landfast = _setting(module_cfg, "landfast")
    if landfast is not None:
        if not landfast:
            row("landfast", "off")
        else:
            gate = str(_setting(module_cfg, "landfast_gate"))
            if gate == "depth":
                gate = f"depth (depth_max {_num_short(_setting(module_cfg, 'depth_max'))} m)"
            n_fast = _n_fast_steps(module_cfg, dt)
            row("landfast", f"on (u_fast {_num_short(_setting(module_cfg, 'u_fast'))} m/s, "
                            f"A_fast {_num_short(_setting(module_cfg, 'A_fast'))}, "
                            f"n_fast {_plural(n_fast, 'step')}, "
                            f"release {_plural(_setting(module_cfg, 'release_steps'), 'step')}, "
                            f"gate {gate})")
    year_class = _setting(module_cfg, "year_class")
    if year_class is not None:
        row("year class", "on" if year_class else "off")
    if _setting(module_cfg, "diagnostics"):
        text = "time in ice, smallest concentration"
        for key, word in (("thickness_var", "thickness"), ("volume_var", "volume")):
            name = _setting(module_cfg, key)
            if name is not None:
                text += f", {word} '{name}'"
        row("diagnostics", text)
    return lines


def _num_short(x) -> str:
    """A setting as text: up to ten significant digits, no exponent for
    ordinary values (``0.01``, ``0.85``, ``25``)."""
    return f"{float(x):.10g}"


def ice_attributes(decision: IceDecision, config, module_cfg, time_dir) -> dict:
    """The core's global attributes of a pure-ice run's trajectory store.

    Parameters
    ----------
    decision : IceDecision
        The realization's decision.
    config : AppConfig
        Not read today; kept for the signature of the texts.
    module_cfg : the configured module that masks the primary field, or its
        settings as a dict (``conc_min`` is read where the module has it).
    time_dir : int or float
        The run's time direction (the meaning of the ice end).

    Returns
    -------
    dict
        ``ice_conc_var``, ``ice_conc_floor`` (float), ``ice_conc_min``
        (float; with a ``conc_min`` setting), ``ice_conc_units_decision``,
        ``ice_conc_units_attribute`` (only when the store has one),
        ``ice_conc_interp = "masked_barycentric"`` (with velocities on the
        cell sides ``"cell value"``), ``ice_vector_frame``,
        ``ice_wet_mask_source`` (HEALPix), ``ice_clock``,
        ``ice_end_meaning`` (with a ``conc_min`` setting; forward: melt,
        divergence or drift into open water, or no ice node, on cell sides
        no ice velocity in the cell; backward:
        formation).  Every name is in :data:`ICE_ATTRIBUTE_NAMES`.
    """
    out = {"ice_conc_var": str(decision.conc_var)}
    conc_min = _setting(module_cfg, "conc_min")
    if conc_min is not None:
        out["ice_conc_min"] = float(conc_min)
    out["ice_conc_floor"] = float(decision.floor)
    out["ice_conc_units_decision"] = str(decision.units_text)
    if decision.units_attribute is not None:
        out["ice_conc_units_attribute"] = str(decision.units_attribute)
    out["ice_conc_interp"] = "cell value" if decision.on_sides else "masked_barycentric"
    out["ice_vector_frame"] = str(decision.frame_text)
    if decision.wet_mask_text is not None:
        out["ice_wet_mask_source"] = str(decision.wet_mask_text)
    out["ice_clock"] = str(decision.clock_text)
    if conc_min is not None:
        forward = END_MEANING_SIDES if decision.on_sides else END_MEANING_FORWARD
        out["ice_end_meaning"] = forward if float(time_dir) >= 0 else END_MEANING_BACKWARD
    return out
