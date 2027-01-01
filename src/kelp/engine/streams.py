"""Auxiliary streams on the run clock: placement, calendars, coverage, cadence.

An auxiliary stream (``data.aux_streams.<name>``) is opened by its reader
(:mod:`kelp.readers.streams`); this module puts its record instants on the
run clock and checks, before any output, that the run can read it:

- **placement** (:func:`place_stream`): the stream's instants (its unified
  ``cftime`` dates, placed by its clock) in seconds since the primary's first
  raw record, ``cftime.date2num`` in the stream's calendar; under
  ``time_averaging: mean`` the midpoint shift of the primary
  (``readers._shift_to_midpoints``) is applied to these seconds.  The
  calendars of the stream and of the run must be of one class (CF §4.4.1):
  ``standard``/``gregorian``/``proleptic_gregorian`` (on or after
  1582-10-15), ``noleap``/``365_day``, ``all_leap``/``366_day``, ``360_day``,
  ``julian``;
- **the records of a sample time** (:func:`stream_records`): on a record
  (within ``band``) that record alone, between two records both with the
  linear weight; the rule depends on the time only, not on the direction;
- **the stage clock** (:func:`stage_times`, :func:`planned_steps`,
  :func:`planned_sample_times`): every sample time of a stream comes from the
  loop's own ``(t_start, step_len)`` sequence, replayed without a field read;
- **repeated streams** (``time.on_exhausted: cycle``; :func:`cycle_pass`,
  :func:`repeat_axis`): the records of one period of the run's own records,
  repeated with that period, so a stream stays in phase with the ocean.  The
  pass is written out over the span the run samples (``PlacedAxis.seconds``,
  one increasing axis for every reader of times) and ``PlacedAxis.file_index``
  names the record of the file behind each entry;
- **coverage** (:func:`check_coverage`), **regular stamps of means**
  (:func:`check_mean_stamps`) and **cadence** on the source stamps
  (:func:`check_cadence`), per realization;
- the plan of each stream (:class:`StreamPlan`, :func:`resolve_streams`), the
  facts module preflights read (:func:`stream_field_infos`), the global
  attributes (:func:`stream_attributes`) and the ``kelp info`` block
  (:func:`info_lines`).
"""
from __future__ import annotations

import dataclasses
import json
import math
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "PlacedAxis", "STAGE_C", "StreamClock", "StreamIce", "StreamPlan", "calendar_class", "cadence_range",
    "check_cadence", "check_coverage", "check_mean_stamps", "cycle_pass", "info_lines",
    "place_stream", "planned_sample_times", "planned_steps", "records_bound", "repeat_axis",
    "resolve_streams",
    "sample_offsets", "stage_ages", "stage_times", "stream_attributes", "stream_band",
    "stream_field_infos", "stream_records",
]

#: the stage coefficients ``c_k`` of each integrator (the time of stage ``k`` is
#: ``t_start + time_dir·c_k·step_len``)
STAGE_C: Dict[str, Tuple[float, ...]] = {
    "euler": (0.0,), "rk2": (0.0, 0.5), "rk4": (0.0, 0.5, 0.5, 1.0)}

#: the tolerance of the regularity and cadence checks, s (``primary_ice.CADENCE_TOL_S``)
INTERVAL_TOLERANCE_S = 60.0

_DAY = 86400.0
_GREGORIAN_LABELS = ("standard", "gregorian", "proleptic_gregorian")
_CLASSES = {"standard": "gregorian", "gregorian": "gregorian",
            "proleptic_gregorian": "gregorian", "noleap": "noleap", "365_day": "noleap",
            "all_leap": "all_leap", "366_day": "all_leap", "360_day": "360_day",
            "julian": "julian"}
_NO_EPOCH = ("the run's time axis has no calendar epoch (a bare unit or an index axis); a "
             "stream cannot be placed on a clock without dates")


def _prefix(name: str) -> str:
    return f"data.aux_streams.{name}"


# ---------------------------------------------------------------------------
# calendars and placement
# ---------------------------------------------------------------------------

def calendar_class(name: Optional[str]) -> str:
    """The CF calendar class of ``name`` (§4.4.1 of the CF conventions).

    ``"gregorian"`` for ``standard``, ``gregorian`` and
    ``proleptic_gregorian`` (one class on or after 1582-10-15); ``"noleap"``
    for ``noleap`` and ``365_day``; ``"all_leap"`` for ``all_leap`` and
    ``366_day``; ``"360_day"``; ``"julian"``.

    Raises
    ------
    ValueError
        A calendar outside these names.
    """
    key = (name or "standard").strip().lower()
    if key not in _CLASSES:
        raise ValueError(f"calendar {name!r} is not a CF calendar KELP places; valid: "
                         f"{', '.join(_CLASSES)}")
    return _CLASSES[key]


def _canonical(name: Optional[str]) -> str:
    from ..readers.fesom14._timeaxis import _canonical_calendar
    return _canonical_calendar(name or "standard")


def _convert_arguments(source: str, target: str) -> str:
    """The arguments of xarray's ``convert_calendar`` from one calendar to another (a 360-day
    calendar on either side needs ``align_on``)."""
    return repr(target) + (", align_on='date'" if "360_day" in (source, target) else "")


@dataclass(frozen=True, eq=False)
class PlacedAxis:
    """The records of one stream on the run clock.

    Attributes
    ----------
    name : str
        The stream.
    seconds : ndarray
        float64: the placed instants, seconds of the run clock (after the
        midpoint shift under ``time_averaging: mean``).
    source_seconds : ndarray
        float64: the source stamps, seconds after the stream's first stamp in
        its unified calendar (before any shift or placement).
    source_labels : tuple of str
        ISO 8601 text of the source stamps.
    months : ndarray
        int64 ``12·year + month`` of each source stamp.
    calendar : str
        The stream's unified calendar.
    clock_text : str
        The stream's clock (``time_averaging: mean`` or ``time_stamp: ...,
        time_window: ...``).
    origin_units : str or None
        ``seconds since <origin>`` of the run clock, in ``calendar``; None
        when unknown (the placed instants are then shown in seconds).
    run_calendar : str or None
        The run's calendar as its time axis names it.
    file_index : ndarray or None
        int64, under ``time.on_exhausted: cycle`` only: the record of the stream
        behind each entry of ``seconds``, which then holds the pass written out
        over the span of the run (:func:`repeat_axis`).  None: entry ``i`` is
        record ``i``.
    period : float or None
        The period of the pass, s (with ``file_index``).
    pass_seconds : ndarray or None
        The placed instants of the one pass (with ``file_index``): what the texts
        show, for ``seconds`` depends on the length of the run.
    """
    name: str
    seconds: np.ndarray
    source_seconds: np.ndarray
    source_labels: Tuple[str, ...]
    months: np.ndarray
    calendar: str
    clock_text: str
    origin_units: Optional[str] = None
    run_calendar: Optional[str] = None
    file_index: Optional[np.ndarray] = None
    period: Optional[float] = None
    pass_seconds: Optional[np.ndarray] = None

    @property
    def shown(self) -> np.ndarray:
        """The placed instants the texts name: those of the one pass of a repeated stream,
        else all."""
        return self.seconds if self.pass_seconds is None else self.pass_seconds

    def iso(self, t: float) -> str:
        """The instant ``t`` (seconds of the run clock) as ISO 8601 text."""
        if self.origin_units is None:
            return f"{float(t):.6g} s"
        import cftime
        return cftime.num2date(float(t), self.origin_units, calendar=self.calendar).isoformat()


def _clock_text(spec) -> str:
    if spec.time_stamp is not None:
        parts = [f"time_stamp: {spec.time_stamp}", f"time_window: {spec.time_window}"]
        if spec.time_offset is not None:
            parts.append(f"time_offset: {spec.time_offset}")
        return ", ".join(parts)
    return f"time_averaging: {spec.time_averaging}"


def _fields_text(t) -> str:
    return (f"{t.year:04d}-{t.month:02d}-{t.day:02d} {t.hour:02d}:{t.minute:02d}:"
            f"{t.second:02d}.{t.microsecond:06d}")


def place_stream(name: str, spec, var, origin: Optional[str],
                 origin_calendar: Optional[str]) -> PlacedAxis:
    """Place the records of one stream on the run clock.

    Parameters
    ----------
    name : str
        The stream.
    spec : AuxStreamConfig or EddyVelocityConfig
        Its settings (the clock form, the head of the messages).
    var : kelp.readers.streams.SourceVar
        The time axis of the stream (every variable of a stream shares it).
    origin : str or None
        ``seconds since <first raw record of the primary>`` (the run clock;
        :func:`kelp.readers.time_axis_epoch`); None: no calendar epoch.
    origin_calendar : str or None
        The primary's calendar.

    Returns
    -------
    PlacedAxis

    Raises
    ------
    ValueError
        The run without a calendar epoch; calendars of different classes
        (naming both); in the Gregorian class with different labels, an
        origin or an instant before 1582-10-15; placed instants that are not
        strictly increasing.
    """
    import cftime

    from ..readers import _shift_to_midpoints
    from ..readers.fesom14._timeaxis import _after_gregorian_start, _recalendar

    where = spec.prefix.removesuffix(": ")
    if origin is None:
        raise ValueError(f"{where}: {_NO_EPOCH}")
    stream_cal = _canonical(var.calendar)
    run_cal = _canonical(origin_calendar)
    try:
        cls_stream, cls_run = calendar_class(stream_cal), calendar_class(run_cal)
    except ValueError as exc:
        raise ValueError(f"{where}: {exc}") from None
    if cls_stream != cls_run:
        raise ValueError(f"{where}: the stream's calendar {var.calendar} and the run's "
                         f"calendar {origin_calendar} are of different classes; a stream is "
                         "placed on the run clock in the run's calendar class only: convert the "
                         "file to the run's calendar first, for example with xarray, "
                         f"ds.convert_calendar({_convert_arguments(stream_cal, run_cal)}) "
                         "(docs/aux_streams.md §4)")
    o = cftime.num2date(0.0, origin, calendar=run_cal)
    units = origin
    if stream_cal != run_cal:
        # the Gregorian class with two labels: one calendar on or after 1582-10-15 only
        moved = _recalendar(o, stream_cal)
        if moved is None:
            raise ValueError(f"{where}: the run's origin {o.isoformat()} ({origin_calendar}) "
                             f"lies before 1582-10-15, where {origin_calendar} and the "
                             f"stream's {var.calendar} differ; give both one calendar")
        units = f"seconds since {_fields_text(moved)}"
        for t in list(var.instants) + list(var.source_stamps):
            if not _after_gregorian_start(t):
                raise ValueError(f"{where}: the record {t.isoformat()} ({var.calendar}) lies "
                                 f"before 1582-10-15, where {var.calendar} and the run's "
                                 f"{origin_calendar} differ; give both one calendar")
    instants = [t if t.calendar == stream_cal else _recalendar(t, stream_cal)
                for t in var.instants]
    seconds = np.asarray(cftime.date2num(instants, units, calendar=stream_cal),
                         dtype=np.float64)
    if spec.time_averaging == "mean":
        seconds = _shift_to_midpoints(seconds)
    if seconds.size > 1 and not np.all(np.diff(seconds) > 0.0):
        k = int(np.flatnonzero(np.diff(seconds) <= 0.0)[0])
        raise ValueError(f"{where}: the records are not strictly increasing in time (records "
                         f"{k} and {k + 1}: {var.source_labels[k]}, "
                         f"{var.source_labels[k + 1]})")
    stamps = [t if t.calendar == stream_cal else _recalendar(t, stream_cal)
              for t in var.source_stamps]
    src = np.asarray(cftime.date2num(stamps, f"seconds since {_fields_text(stamps[0])}",
                                     calendar=stream_cal), dtype=np.float64)
    months = np.asarray([12 * t.year + t.month for t in stamps], dtype=np.int64)
    return PlacedAxis(name=name, seconds=seconds, source_seconds=src,
                      source_labels=tuple(var.source_labels), months=months,
                      calendar=stream_cal, clock_text=_clock_text(spec), origin_units=units,
                      run_calendar=origin_calendar)


# ---------------------------------------------------------------------------
# the records of a sample time
# ---------------------------------------------------------------------------

def stream_band(dt: float) -> float:
    """The band within which a sample time is ON a record, s: the run's own
    snapshot band (``1e-5·max(|dt|, 1)``)."""
    return 1e-5 * max(abs(float(dt)), 1.0)


def stream_records(s: float, T: np.ndarray, band: float) -> Tuple[int, int, float]:
    """The records of the stream read at the sample time ``s``.

    Returns
    -------
    (ia, ib, alpha)
        ``(k, k, 0.0)`` when ``|s − T[k]| <= band`` for the nearest ``k``
        (that record alone); else ``(a, a + 1, (s − T[a]) / (T[a+1] − T[a]))``
        with ``T[a] < s < T[a+1]``.

    Raises
    ------
    ValueError
        ``s`` not covered: ``T[0] − s > band`` or ``s − T[-1] > band``.  This
        is the predicate of :func:`check_coverage`, formed by the same
        subtractions, so every time the coverage check accepts resolves here
        (a time ``T[k] ± band`` rounded away from ``T[k]`` included).
    """
    T = np.asarray(T, dtype=np.float64)
    s = float(s)
    n = T.size
    if n == 0 or not _covered(s, s, T, band):
        raise ValueError(f"the sample time {s!r} s lies outside the stream's records "
                         f"[{T[0] if n else float('nan')!r} - band, "
                         f"{T[-1] if n else float('nan')!r} + band]")
    j = int(np.searchsorted(T, s))
    best = None
    for k in (j - 1, j):
        if 0 <= k < n and (best is None or abs(s - T[k]) < abs(s - T[best])):
            best = k
    if best is not None and abs(s - T[best]) <= band:
        return best, best, 0.0
    # covered and more than band from every record: T[0] < s < T[-1], so
    # T[j - 1] < s < T[j]
    a = j - 1
    return a, a + 1, (s - T[a]) / (T[a + 1] - T[a])


def _covered(lo: float, hi: float, T: np.ndarray, band: float) -> bool:
    """The coverage predicate of :func:`check_coverage` and
    :func:`stream_records`: ``T[0] − lo <= band`` and ``hi − T[-1] <= band``
    (the subtractions the record rule makes, so both agree to the last bit)."""
    return bool(T[0] - lo <= band and hi - T[-1] <= band)


def _records_of(times: np.ndarray, T: np.ndarray, band: float) -> Tuple[np.ndarray, np.ndarray]:
    """``(ia, ib)`` of :func:`stream_records` for every time (vectorised; the
    times must be covered)."""
    T = np.asarray(T, dtype=np.float64)
    times = np.asarray(times, dtype=np.float64)
    n = T.size
    j = np.searchsorted(T, times)
    lo = np.clip(j - 1, 0, n - 1)
    hi = np.clip(j, 0, n - 1)
    near = np.where(np.abs(times - T[lo]) <= np.abs(times - T[hi]), lo, hi)
    on = np.abs(times - T[near]) <= band
    ia = np.where(on, near, lo)
    ib = np.where(on, near, hi)
    return ia.astype(np.int64), ib.astype(np.int64)


# ---------------------------------------------------------------------------
# the stage clock and the planned walk
# ---------------------------------------------------------------------------

def stage_times(t_start: float, step_len: float, time_dir: float,
                c: Sequence[float]) -> np.ndarray:
    """The stage times of one step: ``t_start + (time_dir·c_k)·step_len``."""
    return np.asarray([t_start + (time_dir * ck) * step_len for ck in c], dtype=np.float64)


def stage_ages(age0: float, step_len: float, c: Sequence[float]) -> np.ndarray:
    """The stage ages of one step: ``age0 + c_k·step_len``."""
    return np.asarray([age0 + ck * step_len for ck in c], dtype=np.float64)


def planned_steps(*, use_tinterp, multistage, file_times, n_time_total, on_exhausted, cycle,
                  dt, direction, sim_time_start, t_g0, start_step, n_steps, snap,
                  start_time_idx: int = 0) -> np.ndarray:
    """The ``(t_start, step_len)`` of every step one realization will make.

    The loop's own walk, replayed without a field read: in the
    time-interpolated mode ``_resolve_time_bracket`` (stop where it returns
    None), ``_bracket_dt_to_next`` and ``_step_clock`` of
    :mod:`kelp.tracking`, then ``sim_time = sim_time_end`` or ``sim_time +
    dt·direction``; in discrete mode ``t_start = t_g0 + (g·direction)·dt``,
    ``step_len = dt``, stopping (unless ``on_exhausted == "cycle"``) at the
    first step whose record ``start_time_idx + step_i·direction`` is outside
    ``[0, n_time_total)``.

    Parameters
    ----------
    use_tinterp, multistage : bool
        ``numerics.temporal_interp`` and an RK2/RK4/RK45 integrator.
    file_times, n_time_total, on_exhausted, cycle
        The primary's record times as the loop has them.
    dt : float
        ``|dt|``, s.
    direction : int
        +1 forward, −1 backward.
    sim_time_start : float or None
        The realization's first ``sim_time`` (time-interpolated mode); None:
        ``file_times[start_time_idx]`` (under ``cycle`` whole periods on for an
        index outside the records).
    t_g0 : float or None
        The record clock at global step 0 (discrete mode); None: the loop's
        ``_record_clock_origin``.
    start_step : int
        The global step of the first step.
    n_steps : int
    snap : float or None
        The loop's snapshot band; None: the loop's rule.
    start_time_idx : int
        The realization's start record.

    Returns
    -------
    ndarray
        ``(n, 2)`` float64.
    """
    from ..tracking import (_bracket_dt_to_next, _record_clock_origin, _resolve_time_bracket,
                            _snapshot_band, _step_clock)
    from ..readers import _index_to_sim_time

    dt = float(dt)
    direction = int(direction)
    rk_snap = bool(use_tinterp) and bool(multistage)
    if snap is None:
        snap = _snapshot_band(dt) if rk_snap else 5e-10 * max(float(dt), 1.0)
    rows: List[Tuple[float, float]] = []
    if use_tinterp:
        if sim_time_start is not None:
            sim_time = sim_time_start
        elif on_exhausted == "cycle":        # the start of a later realization wraps, as the loop's
            sim_time = _index_to_sim_time(start_time_idx, file_times, n_time_total, on_exhausted,
                                          dt=dt, cycle=cycle)
        else:
            sim_time = file_times[start_time_idx]
        for _step_i in range(int(n_steps)):
            bracket = _resolve_time_bracket(sim_time, file_times, n_time_total, on_exhausted,
                                            direction=direction, cycle=cycle, snap=snap)
            if bracket is None:
                break
            dt_to_next = _bracket_dt_to_next(bracket, direction)
            step_len, sim_time_end, _ = _step_clock(
                sim_time, bracket if rk_snap else None, dt_to_next, dt, direction,
                rk_snap=rk_snap, snap=snap, file_times=file_times, n_time_total=n_time_total,
                on_exhausted=on_exhausted, cycle=cycle)
            rows.append((float(sim_time), float(step_len)))
            if sim_time_end is not None:
                sim_time = sim_time_end
            else:
                sim_time += dt * direction
    else:
        if t_g0 is None:
            t_g0, _ = _record_clock_origin(
                use_tinterp=False, sim_time=None, start_time_idx=start_time_idx,
                axis=file_times, n_time_total=n_time_total, on_exhausted=on_exhausted, dt=dt,
                direction=direction, start_step_i=start_step)
        for step_i in range(int(n_steps)):
            file_idx = start_time_idx + step_i * direction
            if on_exhausted != "cycle" and (file_idx < 0 or file_idx >= n_time_total):
                break
            g = start_step + step_i
            rows.append((float(t_g0 + (g * direction) * dt), dt))
    return np.asarray(rows, dtype=np.float64).reshape(-1, 2)


def planned_sample_times(steps: np.ndarray, c: Sequence[float], *, passive: bool,
                         active: bool, plan_end: bool, time_dir: float) -> np.ndarray:
    """Every time the run samples a stream over ``steps`` (sorted, unique).

    ``passive``: ``t_start`` of every step; ``active``: every stage time
    (:func:`stage_times`); ``plan_end``: the step end ``t_start +
    time_dir·step_len``.
    """
    steps = np.asarray(steps, dtype=np.float64).reshape(-1, 2)
    t, L = steps[:, 0], steps[:, 1]
    parts = []
    if passive:
        parts.append(t)
    if active:
        for ck in c:
            parts.append(t + (time_dir * ck) * L)
    if plan_end:
        parts.append(t + time_dir * L)
    if not parts:
        return np.empty(0, dtype=np.float64)
    return np.unique(np.concatenate(parts))


def sample_offsets(c: Sequence[float], *, passive: bool, active: bool,
                   plan_end: bool) -> Tuple[float, ...]:
    """The distinct sample offsets of a step, in units of ``step_len``
    (sorted): 0 for ``passive``, every ``c_k`` for ``active``, 1 for
    ``plan_end``."""
    offs = set()
    if passive:
        offs.add(0.0)
    if active:
        offs.update(float(x) for x in c)
    if plan_end:
        offs.add(1.0)
    return tuple(sorted(offs))


def records_bound(T: np.ndarray, dt: float, offsets: Sequence[float], *,
                  steps: int = 1) -> int:
    """The most records of a stream that ``steps`` consecutive steps of
    length ``dt`` read, whatever the phase of the steps on the records.

    The sample times of the steps span ``L = ((steps − 1) + max(offsets))·dt``;
    a time between two records reads both, one on a record reads it alone,
    so the records read are at most the ``ceil(L / I)`` records strictly
    inside the span (``I`` the stream's shortest record interval) and the
    two around its ends, and at most two per sample time:
    ``min(n_records, ceil(L / I) + 2, 2·len(offsets)·steps)``.  An RK4 step
    (offsets 0, ½, 1) with ``dt`` three record intervals reads at most 5
    records; with the next step read ahead (``steps = 2``), at most 8.
    0 without an offset or a record.
    """
    T = np.asarray(T, dtype=np.float64)
    n = int(T.size)
    if n == 0 or not offsets or steps < 1:
        return 0
    if n == 1:
        return 1
    shortest = float(np.min(np.diff(T)))
    span = ((int(steps) - 1) + max(float(x) for x in offsets)) * abs(float(dt))
    # the 1e-9 keeps a span of whole intervals (3 intervals: 3, not 4)
    by_span = int(math.ceil(span / shortest - 1e-9)) + 2
    by_count = 2 * len(offsets) * int(steps)
    return int(min(n, by_span, by_count))


# ---------------------------------------------------------------------------
# coverage, regularity, cadence
# ---------------------------------------------------------------------------

def check_coverage(axis: PlacedAxis, times: np.ndarray, band: float, *, where: str,
                   direction: int = 1) -> None:
    """Refuse sample times outside the closed span ``[T[0] − band, T[-1] + band]``.

    The message names the stream, its first and last placed instants, the
    span the run needs, and the first possible start and last possible end
    of a run in the time direction ``direction``.
    """
    times = np.asarray(times, dtype=np.float64)
    if times.size == 0:
        return
    T = axis.seconds
    lo, hi = float(times.min()), float(times.max())
    if _covered(lo, hi, T, band):
        return
    raise ValueError(f"{where}: the stream {axis.name} does not cover the run: its records lie "
                     f"at {axis.iso(T[0])} .. {axis.iso(T[-1])} (placed), the run samples it at "
                     f"{axis.iso(lo)} .. {axis.iso(hi)}; "
                     + (f"with these records a run starts at {axis.iso(T[0])} at the earliest and "
                        f"ends at {axis.iso(T[-1])} at the latest" if direction >= 0 else
                        f"with these records a backward run starts at {axis.iso(T[-1])} at the "
                        f"latest and ends at {axis.iso(T[0])} at the earliest")
                     + " (time.start_date, time.duration_days); a longer run needs more records")


def _period_text(period: float) -> str:
    """A period in words: whole days or hours, else its seconds with all their digits."""
    if float(period) == round(float(period)):
        return _interval_text(period)
    return f"{float(period):.10g} s"


def cycle_pass(axis: PlacedAxis, file_times, n_time_total: int, cycle, band: float, *,
               where: str) -> Tuple[int, int, float]:
    """The records of a stream that repeat with the run's own (``time.on_exhausted: cycle``).

    The period ``P`` is that of the run's records (``readers._cycle_period``).
    One pass holds the records with ``W - band <= T < W + P - band``.  ``W`` is
    the run's first record time where the stream holds the period from there,
    else the nearest start for which it does: under daily means (the first at
    12:00) the stream of a calendar year begins at 00:00, and its first morning
    serves the end of the pass.

    Returns
    -------
    (first, last, period)
        The first and the last record of the pass, and ``P`` in seconds.

    Raises
    ------
    ValueError
        A run of one record (it has no period); fewer than two records of the
        stream in a pass; a stream shorter than the period (more than 1.5 of its
        longest interval from its last record to its first of the next pass);
        a pass that begins further from the run's first record than the longest
        interval of the two (another year).
    """
    from ..readers import _cycle_period
    n = int(n_time_total)
    if file_times is None or n < 2:
        raise ValueError(f"{where}: the run's own forcing has one record, so "
                         "time.on_exhausted: cycle gives no period with which the stream "
                         f"{axis.name} could repeat; valid: records of the run over one period, "
                         "or time.on_exhausted: stop")
    ft = np.asarray(file_times, dtype=np.float64)[:n]
    period = float(_cycle_period(ft, n, cycle))
    T = axis.seconds
    longest = float(np.diff(T).max()) if T.size > 1 else 0.0
    last_interval = float(T[-1] - T[-2]) if T.size > 1 else 0.0
    start = float(max(min(float(ft[0]), float(T[-1]) + last_interval - period), float(T[0])))
    inside = np.flatnonzero((T >= start - band) & (T < start + period - band))
    spans = (f"the records of the stream lie at {axis.iso(T[0])} .. {axis.iso(T[-1])} (placed), "
             f"those of the run at {axis.iso(ft[0])} .. {axis.iso(ft[-1])}")
    repeats = (f"time.on_exhausted: cycle repeats the run's own records, and the stream with them, "
               f"every {_period_text(period)}")
    valid = ("valid: a stream that holds the period of the run's records, or "
             "time.on_exhausted: stop")
    if inside.size < 2:
        raise ValueError(f"{where}: the stream {axis.name} has {inside.size} "
                         f"record{'s' if inside.size != 1 else ''} in the period of the run, and "
                         f"at least two are needed to repeat it: {repeats}; {spans}; {valid}")
    first, last = int(inside[0]), int(inside[-1])
    seam = period - float(T[last] - T[first])
    if seam > 1.5 * longest:
        raise ValueError(f"{where}: the stream {axis.name} is shorter than the period of the run: "
                         f"{repeats}; {spans}; from the last record of the stream to its first of "
                         f"the next pass {_period_text(seam)} would pass, and its records are at "
                         f"most {_period_text(longest)} apart; {valid}")
    if abs(start - float(ft[0])) > max(longest, float(np.diff(ft).max())):
        raise ValueError(f"{where}: the stream {axis.name} does not hold the period of the run: "
                         f"{repeats}; {spans}; {valid}")
    return first, last, period


def repeat_axis(axis: PlacedAxis, first: int, last: int, period: float, lo: float,
                hi: float) -> PlacedAxis:
    """The records ``first .. last`` of a stream repeated with ``period`` over the sample
    times ``lo .. hi``, and one pass more on each side (the steps read ahead)."""
    one = axis.seconds[first:last + 1]
    k = np.arange(math.floor((lo - one[0]) / period) - 1, math.floor((hi - one[0]) / period) + 2)
    return dataclasses.replace(
        axis, seconds=(one[None, :] + period * k[:, None].astype(np.float64)).ravel(),
        file_index=np.tile(np.arange(first, last + 1, dtype=np.int64), k.size),
        period=period, pass_seconds=one)


def cadence_range(axis: PlacedAxis, times: np.ndarray, band: float, *,
                  mean: bool) -> np.ndarray:
    """The record indices ``ia_min … ib_max`` that the sample times read; one
    record earlier under ``mean`` when it exists (the midpoint of record ``i``
    is formed from the stamps ``i − 1`` and ``i``)."""
    times = np.asarray(times, dtype=np.float64)
    if times.size == 0:
        return np.empty(0, dtype=np.int64)
    ia, ib = _records_of(times, axis.seconds, band)
    lo, hi = int(ia.min()), int(ib.max())
    if mean and lo > 0:
        lo -= 1
    return np.arange(lo, hi + 1, dtype=np.int64)


def _interval_text(seconds: float) -> str:
    s = float(seconds)
    if s >= _DAY and abs(s / _DAY - round(s / _DAY)) < 1e-9:
        d = int(round(s / _DAY))
        return f"{d} day{'s' if d != 1 else ''} ({s:.0f} s)"
    if s >= 3600.0 and abs(s / 3600.0 - round(s / 3600.0)) < 1e-9:
        return f"{int(round(s / 3600.0))} h ({s:.0f} s)"
    return f"{s:g} s"


def _interval_span(indices: np.ndarray, n_records: int) -> Tuple[int, int]:
    """The records whose consecutive intervals are checked: the range, or for
    a one-record range the record and its neighbours."""
    lo, hi = int(indices[0]), int(indices[-1])
    if lo == hi:
        lo, hi = max(lo - 1, 0), min(hi + 1, n_records - 1)
    return lo, hi


def _is_month(d: float, dm: int) -> bool:
    tol = INTERVAL_TOLERANCE_S
    return dm == 1 and 28 * _DAY - tol <= d <= 31 * _DAY + tol


def _is_year(d: float, dm: int) -> bool:
    tol = INTERVAL_TOLERANCE_S
    return dm == 12 and 360 * _DAY - tol <= d <= 366 * _DAY + tol


def check_mean_stamps(seconds: np.ndarray, months: np.ndarray, labels: Sequence[str],
                      indices: np.ndarray, *, name: str, n_records: int,
                      where: Optional[str] = None) -> Optional[str]:
    """Refuse a mean stream whose source stamps are not regular over ``indices``.

    The midpoint shift infers each window from the neighbouring stamps, right
    only when the windows tile at one cadence.  The form is decided by the
    first interval: **calendar month** (month index ``12·year + month`` +1,
    28 to 31 days ± 60 s), **calendar year** (+12, 360 to 366 days ± 60 s),
    else **fixed** (every interval within 60 s of the first, which must be
    shorter than 28 days − 60 s; a longer one of neither calendar form is
    refused).  A one-index range is checked on its adjacent intervals.  ``where``
    begins the texts; default ``data.aux_streams.<name>``.

    Returns
    -------
    str or None
        The warning for the month and year forms (the midpoints are not the
        calendar centres; the stamp options place them there); None otherwise.

    Raises
    ------
    ValueError
        Naming the first irregular interval, its two stamps and the remedy.
    """
    indices = np.asarray(indices, dtype=np.int64)
    if indices.size == 0 or n_records < 2:
        return None
    seconds = np.asarray(seconds, dtype=np.float64)
    months = np.asarray(months, dtype=np.int64)
    lo, hi = _interval_span(indices, n_records)
    if hi <= lo:
        return None
    where = _prefix(name) if where is None else where
    tol = INTERVAL_TOLERANCE_S
    d0, dm0 = float(seconds[lo + 1] - seconds[lo]), int(months[lo + 1] - months[lo])
    if _is_month(d0, dm0):
        form, ok = "month", _is_month
    elif _is_year(d0, dm0):
        form, ok = "year", _is_year
    elif d0 < 28 * _DAY - tol:
        form, ok = "fixed", (lambda d, dm: abs(d - d0) <= tol)
    else:
        form, ok = None, None
    for i in range(lo, hi):
        d, dm = float(seconds[i + 1] - seconds[i]), int(months[i + 1] - months[i])
        if ok is None or not ok(d, dm):
            what = {"month": "consecutive calendar months", "year": "consecutive calendar years",
                    "fixed": f"one fixed interval ({_interval_text(d0)})",
                    None: "one fixed interval shorter than 28 days, calendar months or "
                          "calendar years"}[form]
            raise ValueError(
                f"{where}: time_averaging: mean needs regular record stamps ({what}); "
                f"the interval between records {i} and {i + 1} ({labels[i]} .. "
                f"{labels[i + 1]}) is {_interval_text(d)}, month index +{dm}; valid: only the "
                "records on one side of this interval, or the windows declared with time_stamp and "
                "time_window (with data.fill_gaps: true where a record is missing)")
    if form in ("month", "year"):
        unit = "calendar_month" if form == "month" else "calendar_year"
        return (f"{where}: time_averaging: mean places these {form}ly means at the "
                f"midpoints of their stamps, which are not the centres of the calendar "
                f"{form}s; time_stamp: end (or start) with time_window: {unit} places each "
                "record at its window centre")
    return None


#: the module configuration keys that set the cadence limit of a module's requirements
CADENCE_KEYS = ("max_forcing_interval_h", "max_bgc_interval_s")


def cadence_keys(resolved) -> Dict[str, str]:
    """``{module name: its configuration key that sets the cadence limit}``; a module
    whose configuration has none is left out."""
    return {rm.name: key for rm in getattr(resolved, "modules", ()) or ()
            for key in CADENCE_KEYS if key in (rm.config or {})}


#: the end of the warning on ice records more than a day apart (Docquier et al., 2017: monthly
#: means drift at about half the speed of daily ones)
SLOW_ICE_TEXT = ("means over longer periods give too slow a drift of the ice, and interpolation in "
                 "time does not bring it back")


def long_interval_text(limit: float, module: Optional[str], key: Optional[str]) -> str:
    """What the warning on a long record interval says after the interval: the threshold, its key
    and what the run does.  Without a key the threshold is the module's own; one of a day is that
    of the ice."""
    limit = float(limit)
    if module and key:
        return (f"longer than the {limit:g} s of modules.{module}.{key}; the run interpolates "
                "linearly in time between the records and misses all that is shorter (a larger "
                f"{key} silences this warning)")
    if limit == _DAY:
        return f"longer than a day; {SLOW_ICE_TEXT}"
    return f"longer than the {limit:g} s the module's sources resolve"


def merge_roles(texts: Sequence[str]) -> List[str]:
    """The texts with one for the roles and the realizations whose interval has the same source, the
    same length and the same threshold: ``roles <a>, <b>: the interval between <the first>``."""
    merged: Dict[Any, Tuple[str, List[str]]] = {}
    for text in texts:
        found = re.search(r"\brole (\S+): the interval between .*? is ", text)
        if found is None:
            merged.setdefault(text, (text, []))
            continue
        key = (text[:found.start()], text[found.end():])
        merged.setdefault(key, (text[found.end(1):], []))[1].append(found.group(1))
    return [rest if not roles else
            f"{key[0]}role{'s' if len(set(roles)) > 1 else ''} {', '.join(dict.fromkeys(roles))}"
            f"{rest}" for key, (rest, roles) in merged.items()]


def check_cadence(seconds: np.ndarray, labels: Sequence[str], indices: np.ndarray, *,
                  max_interval_s: Optional[float], warn_interval_s: Optional[float], name: str,
                  role: str, n_records: int, module: Optional[str] = None,
                  key: Optional[str] = None, where: Optional[str] = None) -> Optional[str]:
    """Check the record interval a module allows, on the SOURCE stamps.

    ``seconds`` are the source stamps (before any midpoint shift or
    placement), ``indices`` the cadence range; a one-index range is checked
    on its adjacent intervals.  A stream with one record has no interval: with
    ``max_interval_s`` it is refused.  An interval longer than ``max_interval_s + 60``
    is refused; the first longer than ``warn_interval_s + 60`` gives the
    returned warning (:func:`long_interval_text`).  When the module has a key that sets the limit
    (``key``), the refusal names ``modules.<module>`` and that key.
    ``where`` (a variable of the run's own output) takes the place of the
    stream in every text, e.g. ``data.ncinput``; without it the texts name
    ``data.aux_streams.<name>``.

    Raises
    ------
    ValueError
        As described, naming the interval, its two records and their stamps.
    """
    if max_interval_s is None and warn_interval_s is None:
        return None
    head = _prefix(name) if where is None else where
    records = "the stream records" if where is None else "the records"
    if n_records == 1:
        if max_interval_s is None:
            return None
        if where is not None:
            raise ValueError(f"{where}: the record interval of {role} cannot be established: it "
                             "has one record")
        raise ValueError(f"{_prefix(name)}: the cadence of stream {name} cannot be established: "
                         "it has one record")
    indices = np.asarray(indices, dtype=np.int64)
    if indices.size == 0:
        return None
    seconds = np.asarray(seconds, dtype=np.float64)
    lo, hi = _interval_span(indices, n_records)
    tol = INTERVAL_TOLERANCE_S
    warning = None
    for i in range(lo, hi):
        d = float(seconds[i + 1] - seconds[i])
        interval = (f"the interval between records {i} and {i + 1} ({labels[i]} .. "
                    f"{labels[i + 1]}) is {_interval_text(d)}")
        if max_interval_s is not None and d > float(max_interval_s) + tol:
            if module and key:
                raise ValueError(f"{head}: role {role}: {interval}, longer than the limit "
                                 f"of {float(max_interval_s):g} s of modules.{module}; give "
                                 f"{records} at the module's cadence, or raise "
                                 f"modules.{module}.{key}")
            raise ValueError(f"{head}: role {role}: {interval}, longer than the module's "
                             f"limit of {float(max_interval_s):g} s; give {records} at "
                             "the module's cadence")
        if (warning is None and warn_interval_s is not None
                and d > float(warn_interval_s) + tol):
            warning = (f"{head}: role {role}: {interval}, "
                       f"{long_interval_text(warn_interval_s, module, key)}")
    return warning


# ---------------------------------------------------------------------------
# the plan of a run's streams
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StreamClock:
    """The run clock the streams are planned on (as the loop has it).

    ``starts`` of :func:`resolve_streams` gives each realization's
    ``(start_time_idx, sim_time_start)``.
    """
    temporal_interp: bool
    integrator: str
    file_times: Any
    n_time_total: int
    on_exhausted: str
    cycle: Any
    dt: float
    direction: int
    n_steps: int


@dataclass(frozen=True)
class StreamIce:
    """The ice of a stream holding a ``masked_uv`` requirement: the units of
    its concentration role, decided from the values
    (:func:`kelp.engine.primary_ice.stream_units`).

    Attributes
    ----------
    role : str
        The concentration role.
    scale : float
        1.0 for a fraction, 0.01 for percent.
    units_text : str
        The decision in words (the ``ice_conc_units_decision`` attribute; the file
        named by its base name, as in the ``aux_stream_<name>`` attributes).
    units_warning : str or None
        The warning when the variable's ``units`` attribute disagrees with the
        values.
    units_attribute : str or None
        The variable's ``units`` attribute, None when it has none.
    """
    role: str
    scale: float
    units_text: str
    units_warning: Optional[str]
    units_attribute: Optional[str]

    @property
    def units_word(self) -> str:
        """``"fraction"`` or ``"percent"``."""
        return "fraction" if self.scale == 1.0 else "percent"


@dataclass(frozen=True, eq=False)
class StreamPlan:
    """One stream of a run, checked before any output.

    Attributes
    ----------
    axis : PlacedAxis
    grid : MeshGrid, LatLonGrid or HealpixGrid
    fields : tuple of StreamField
        The run's requirements on the stream, in module order.
    resident_records : int
        The most records one step reads (0 without a planned step).
    resident_bytes : int
        ``resident_records`` times the size of one record of the roles read.
    plan_end : bool
        The step end is among the sample times.
    spec : AuxStreamConfig
        The stream's settings, reduced to the roles the run reads.
    ds : xarray.Dataset
        The opened stream.
    units : mapping of str to (str or None)
        The units in effect per role read.
    has_depth : mapping of str to bool
        Per role read: a source variable has a vertical dimension.
    coverage : str
        The coverage verdict printed by ``kelp info``.
    warnings : tuple of str
        The stream's warnings (units, regularity, cadence).
    ice : StreamIce or None
        The concentration's units decision of a stream holding a
        ``masked_uv`` requirement; None otherwise.
    area : str or None
        The area of a stream on a grid of its own (latitude-longitude, a HEALPix
        extract) that does not cover the run's mesh, and what happens outside it; None
        where it covers the mesh.
    """
    axis: PlacedAxis
    grid: Any
    fields: Tuple[Any, ...]
    resident_records: int
    resident_bytes: int
    plan_end: bool
    spec: Any = None
    ds: Any = field(default=None, repr=False)
    units: Mapping[str, Optional[str]] = field(default_factory=dict)
    has_depth: Mapping[str, bool] = field(default_factory=dict)
    coverage: str = ""
    warnings: Tuple[str, ...] = ()
    ice: Optional[StreamIce] = None
    area: Optional[str] = None


def _roles(fields) -> List[Tuple[str, Any]]:
    """``(role, field)`` of every role read, the north role of a vector field
    after its east role, each role once (its first field)."""
    out: Dict[str, Any] = {}
    for f in fields:
        out.setdefault(f.role, f)
        if f.north:
            out.setdefault(f.north, f)
    return list(out.items())


def _vertical_size(ds, n: str) -> Optional[int]:
    extra = [d for d in ds[n].dims if d != "time"][:-1]
    return int(ds.sizes[extra[0]]) if extra else None


def _check_grid(name, spec, grid, ds, fields, mode_cfg) -> None:
    """The refusals that need the opened grid, before any record is read."""
    from ..readers.streams import HealpixGrid, LatLonGrid
    where = _prefix(name)
    if isinstance(grid, HealpixGrid):
        for f in fields:
            if f.evaluator is not None:
                raise ValueError(
                    f"{where}: the ice velocity that modules.{f.module} reads must be on the "
                    f"run's own mesh, and the stream is on HEALPix pixels (nside {grid.nside}, "
                    f"{grid.order} ordering) that are not its nodes; valid: an aux stream with "
                    "the reader of the run's mesh (healpix: at the nside and ordering of the "
                    "run's own store, with mesh.healpix_geometry: dual)")
    is_3d = bool(getattr(mode_cfg, "Fdrift3D", False))
    names_of = {v.role: v.names for v in spec.variables}
    for role, f in _roles(fields):
        members = names_of[role]
        if isinstance(grid, HealpixGrid):
            for n in members:
                if n in grid.verticals and f.level != "top":
                    raise ValueError(f"{where}: {n}: full 3-D sampling on a HEALPix stream is "
                                     "refused in this version; ask for its top level "
                                     "(level: top)")
            continue
        if isinstance(grid, LatLonGrid):
            for n in members:
                if n not in grid.verticals:
                    continue
                vdim, coord = grid.verticals[n]
                if f.level != "top":
                    raise ValueError(f"{where}: {n}: full 3-D sampling on a latitude-longitude "
                                     "stream is refused in this version; ask for its top level "
                                     "(level: top)")
                if np.asarray(coord).size == 0:
                    raise ValueError(f"{where}: {n}: cannot tell the top level: its vertical "
                                     f"dimension {vdim!r} has no numeric coordinate")
            continue
        layouts = getattr(grid, "layouts", {})
        if f.level is None and is_3d and len(members) > 1:
            kinds = [(n, layouts.get(n)) for n in members]
            for n, k in kinds[1:]:
                if k != kinds[0][1]:
                    raise ValueError(
                        f"{where}: the variables of role {role} lie on different vertical "
                        f"layouts ({kinds[0][0]}: {kinds[0][1]}, {n}: {k}); sum fields on one "
                        "vertical axis")
        layer = getattr(mode_cfg, "sigma_layer", None)
        if f.level is None and not is_3d and layer is not None:
            for n in members:
                size = _vertical_size(ds, n) if layouts.get(n, "2d") != "2d" else None
                if size is not None and not 0 <= int(layer) < size:
                    raise ValueError(
                        f"{where}: {n}: mode.sigma_layer {int(layer)} is outside its {size} "
                        "levels; a 2-D run reads a 3-D stream variable at mode.sigma_layer "
                        f"(valid: 0 .. {size - 1}, or level: top on the requirement)")


def _record_values(grid, name: str, f, mode_cfg) -> int:
    """The values of one record of a role as the run holds it: the
    latitude-longitude grid after the dropped cyclic column or the pixels of a
    HEALPix grid (such a stream is read at its top level), or the run's mesh
    nodes times the levels in use (the ``mode.max_levels`` cut) for a
    full-depth 3-D role."""
    if hasattr(grid, "nlat"):
        return int(grid.nlat) * int(grid.nlon)
    if hasattr(grid, "nside"):
        return int(grid.ncells)
    n = int(grid.n_nodes)
    layout = grid.layouts.get(name, "2d")
    if (f.level == "top" or not bool(getattr(mode_cfg, "Fdrift3D", False))
            or layout not in ("layer", "interface")):
        return n
    # the interfaces in use: the run and kelp info cut mesh.sigma by
    # mode.max_levels before the streams are resolved (_open_run_dataset)
    k_t = int(np.asarray(grid.mesh.sigma).size)
    return n * (k_t if layout == "interface" else max(k_t - 1, 1))


def _resident(grid, ds, spec, fields, mode_cfg, steps_list, c, kinds, band, T,
              *, dt: float, ahead: int = 0) -> Tuple[int, int]:
    """The most records the run's cache of the stream holds and their bytes
    (an estimate: one float64 array per role and record): the bound
    :func:`records_bound` of one step of ``dt`` and the ``ahead`` steps read
    ahead (``numerics.prefetch_background``); 0 without a planned step."""
    names_of = {v.role: v.names for v in spec.variables}
    per_record = 0
    for role, f in _roles(fields):
        per_record += 8 * _record_values(grid, names_of[role][0], f, mode_cfg)
    passive, active, plan_end, _time_dir = kinds
    n_planned = max((int(np.asarray(s).reshape(-1, 2).shape[0]) for s in steps_list),
                    default=0)
    if n_planned == 0:
        return 0, 0
    offsets = sample_offsets(c, passive=passive, active=active, plan_end=plan_end)
    most = records_bound(T, dt, offsets, steps=1 + min(int(ahead), n_planned - 1))
    return most, most * per_record


def stream_steps_ahead(depth: int) -> int:
    """The steps whose stream records are read ahead when the primary's cache
    reads ``depth`` records ahead: one step more than ``depth``, 0 without.

    All background reads run one after the other in the order they are queued.
    The step that needs a new primary record queues the one after it, a long
    read that is needed only a record interval later.  With the streams one
    step further ahead, the small records of the next step are already in
    front of that read and the next step does not wait for it.
    """
    return int(depth) + 1 if depth else 0


def _ahead_depth(numerics) -> int:
    """The steps whose stream records the run reads ahead
    (``numerics.prefetch_background``: false / true / 1 / 2, see
    :func:`stream_steps_ahead`)."""
    return stream_steps_ahead(int(getattr(numerics, "prefetch_background", False) or 0))


def area_text(grid) -> str:
    """The area of a stream's own grid, e.g. ``longitude -9 .. -7.5, latitude 49 .. 53``, or
    ``a HEALPix extract of 5000 cells (0.64 % of the sphere)``."""
    if hasattr(grid, "nside"):
        share = 100.0 * grid.ncells / (12 * grid.nside ** 2)
        return f"a HEALPix extract of {grid.ncells} cells ({share:.3g} % of the sphere)"
    lon = "all longitudes" if grid.periodic else (f"longitude {float(grid.lon[0]):g} .. "
                                                  f"{float(grid.lon[-1]):g}")
    return f"{lon}, latitude {float(grid.lat[0]):g} .. {float(grid.lat[-1]):g}"


def _stopping_modules(resolved, name: str) -> List[str]:
    """The modules whose velocity term stops a particle where the stream has no value."""
    active = {f.module for f in resolved.stream_fields
              if f.stream == name and f.kind == "active_stage" and f.evaluator is None}
    return [m.name for m in resolved.modules
            if m.name in active and m.config.get("on_missing") != "zero"
            and any(k.hook == "velocity_add" and "fail" in k.outputs for k in m.kernels)]


def _area(grid, mesh, particles, stopping: List[str]) -> Tuple[Optional[str], Optional[str]]:
    """``(area line, warning)`` of a stream: None and None where its grid covers the mesh;
    the warning where particles start outside it and are stopped for that."""
    from .velocity_terms import _geographic, outside_grid
    lon, lat = np.asarray(mesh.nodes_lon), np.asarray(mesh.nodes_lat)
    if getattr(mesh, "rotation_angles", None) is not None:
        lon, lat = _geographic(lon, lat, mesh.rotation_angles)
    out = outside_grid(grid, lon, lat)
    if not out.any():
        return None, None
    text = (f"{area_text(grid)}: smaller than the ocean mesh ({100.0 * float(out.mean()):.3g} % of "
            "the mesh nodes lie outside")
    n = total = 0
    if particles is not None and len(particles[0]):
        total = len(particles[0])
        n = int(np.count_nonzero(outside_grid(grid, *particles)))
        text += f", {n} of {total} particles start outside"
    text += ")"
    who = " and ".join(stopping)
    if stopping:
        text += (f"; a particle that leaves the area is stopped by {who} and gets the status "
                 "'outside'")
    if not (n and stopping):
        return text, None
    return text, (f"{n} of {total} particles start outside the area of the stream "
                  f"({area_text(grid)}); {who} stops such a particle in the first step that "
                  "needs a value there (status 'outside'): take a forcing file that covers the seeds")


def resolve_streams(config, mesh, resolved, ds_primary, *, starts,
                    clock: Optional[StreamClock], warn: bool = True,
                    particles: Optional[Tuple[np.ndarray, np.ndarray]] = None
                    ) -> Dict[str, StreamPlan]:
    """Open, place and check every stream the run's modules read, before any output.

    Called by the run (``tracking._preflight_run_modules``) and by ``kelp
    info`` after the module resolution, before the modules' preflight (so a
    module preflight sees :func:`stream_field_infos` of the result).  Per
    stream: the stream opened by its reader with only the roles the run reads
    (``vector_roles``: the roles of every vector requirement); the grid refusals (full 3-D or an unknown top
    level on a latitude-longitude or HEALPix stream, sea ice on a HEALPix stream off the
    run's mesh, members of a list role on different
    layouts in a 3-D run, ``mode.sigma_layer`` outside a variable's levels in
    a 2-D run); placement; units per role; then per realization coverage,
    regular stamps under ``mean`` and the cadence limits; under
    ``time.on_exhausted: cycle`` instead the records of one period
    (:func:`cycle_pass`), stamps and cadence over that pass and its seam, and the
    pass repeated over the run (:func:`repeat_axis`); in a 3-D HEALPix run
    the first record of each 3-D variable read in full depth (its last plane).

    Parameters
    ----------
    config : AppConfig
    mesh : Mesh
    resolved : ResolvedModules or None
    ds_primary : xarray.Dataset
        The primary dataset as the run opened it (its first raw record is the
        run clock's origin).
    starts : sequence
        ``(start_time_idx, sim_time_start)`` of every realization.
    clock : StreamClock or None
        None (``kelp info`` without a step or a step count): coverage and
        cadence are not checked.
    warn : bool
        Issue the stream's warnings (``kelp info`` prints them in its block
        instead).
    particles : (lon, lat), optional
        The geographic positions the particles start at (the area of a stream).

    Returns
    -------
    dict
        ``{stream name: StreamPlan}`` (empty without streams).

    Warns
    -----
    UserWarning
        Unread roles, units, regularity and cadence warnings (also kept in
        ``StreamPlan.warnings``).
    """
    streams = getattr(config.data, "aux_streams", None) or {}
    all_fields = tuple(getattr(resolved, "stream_fields", ()) or ())
    keys = cadence_keys(resolved)
    if not streams or not all_fields:
        return {}
    from ..readers import (centred_mean_text, gap_verdict, get_reader, missing_records,
                           time_axis_epoch)
    from ..readers.streams import source_vars
    from .units import check_units

    epoch = time_axis_epoch(ds_primary)
    origin, origin_cal = (epoch if epoch is not None else (None, None))
    plans: Dict[str, StreamPlan] = {}
    for name, spec in streams.items():
        fields = tuple(f for f in all_fields if f.stream == name)
        if not fields:
            continue
        where = _prefix(name)
        roles = {r for r, _ in _roles(fields)}
        spec_run = dataclasses.replace(
            spec, variables=tuple(v for v in spec.variables if v.role in roles),
            fill_gaps=bool(config.data.fill_gaps))
        vector_roles = tuple(dict.fromkeys(
            r for f in fields if f.north for r in (f.role, f.north)))
        reader = get_reader(spec.reader)
        ds = reader.open_stream(spec_run, mesh, config.mode, vector_roles=vector_roles)
        grid = reader.stream_grid(ds, spec_run, mesh, config.mode)
        _check_grid(name, spec_run, grid, ds, fields, config.mode)
        svars = {sv.name: sv for sv in source_vars(ds)}
        first = next(iter(svars.values()))
        axis = place_stream(name, spec, first, origin, origin_cal)
        notes: List[str] = []
        unread = [v.role for v in spec.variables if v.role not in roles]
        if unread:
            notes.append(f"{where}: no module reads the variables {', '.join(unread)}; they are "
                         "not opened")
        if (spec.time_averaging == "mean" and spec.time_offset is None
                and axis.seconds.size > 1):
            text = centred_mean_text(f"{where}.", spec.reader, first.centred)
            if text is not None:
                notes.append(text)

        # units, per requirement (a role read by two modules is checked for each)
        units: Dict[str, Optional[str]] = {}
        names_of = {v.role: v for v in spec_run.variables}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for f in fields:
                for role in (f.role,) + ((f.north,) if f.north else ()):
                    v = names_of[role]
                    members = [(n, svars[n].units_attr) for n in v.names]
                    units[role] = check_units(f.units, members, v.units, where, role=role)
        for w in caught:
            text = str(w.message)
            if text not in notes:
                notes.append(text)
        from ..readers.streams import HealpixGrid, LatLonGrid
        own_grid = isinstance(grid, (LatLonGrid, HealpixGrid))
        if own_grid:
            depth = {r: any(n in grid.verticals for n in names_of[r].names) for r in units}
        else:
            depth = {r: any(grid.layouts.get(n, "2d") != "2d" for n in names_of[r].names)
                     for r in units}

        plan_end = any(f.evaluator == "masked_uv" for f in fields)
        # a conc_at field is evaluated by the core at the step end: no step-start time
        passive = any(f.kind == "passive_step" and f.evaluator is None for f in fields)
        active = any(f.kind == "active_stage" for f in fields)
        steps_list: List[np.ndarray] = []
        coverage = "not checked (kelp info needs numerics.dt and the step count)"
        first_record = 0
        # the records every realization reads, or those of the pass (the units scan of an ice
        # concentration)
        read_records: List[np.ndarray] = []
        if clock is not None:
            band = stream_band(clock.dt)
            c = STAGE_C.get(clock.integrator, (0.0,))
            if active and clock.integrator not in STAGE_C:
                raise ValueError(f"{where}: an active_stage field is sampled at the stages of "
                                 f"euler, rk2 or rk4; the run's integrator is "
                                 f"{clock.integrator}")
            multistage = clock.integrator in ("rk2", "rk4", "rk45")
            mean = spec.time_averaging == "mean"
            # the first and the last sample time of every realization (none without a step):
            # the records in between follow from the two
            ends: List[np.ndarray] = []
            for start_idx, sim_start in starts:
                steps = planned_steps(
                    use_tinterp=bool(clock.temporal_interp), multistage=multistage,
                    file_times=clock.file_times, n_time_total=clock.n_time_total,
                    on_exhausted=clock.on_exhausted, cycle=clock.cycle, dt=clock.dt,
                    direction=clock.direction, sim_time_start=sim_start, t_g0=None,
                    start_step=0, n_steps=clock.n_steps, snap=None,
                    start_time_idx=int(start_idx))
                steps_list.append(steps)
                times = planned_sample_times(steps, c, passive=passive, active=active,
                                             plan_end=plan_end, time_dir=clock.direction)
                ends.append(times[[0, -1]] if times.size else times)
            n_rec = int(axis.source_seconds.size)

            def check_records(rng) -> None:
                """Regular stamps and cadence over the records ``rng`` of the stream."""
                texts = []
                if mean:
                    texts.append(check_mean_stamps(axis.source_seconds, axis.months,
                                                   axis.source_labels, rng, name=name,
                                                   n_records=n_rec))
                elif spec.time_averaging == "instant" and rng.size and (gap := missing_records(
                        axis.source_seconds, axis.source_labels.__getitem__,
                        (int(rng[0]), int(rng[-1])))):
                    texts.append(gap_verdict(where, gap, fill=spec_run.fill_gaps))
                for f in fields:
                    texts.append(check_cadence(
                        axis.source_seconds, axis.source_labels, rng,
                        max_interval_s=f.max_interval_s, warn_interval_s=f.warn_interval_s,
                        name=name, role=f.role, n_records=n_rec, module=f.module,
                        key=f.cadence_key or keys.get(f.module)))
                notes.extend(t for t in dict.fromkeys(texts) if t is not None and t not in notes)

            if clock.on_exhausted == "cycle":
                first_used, last_used, period = cycle_pass(
                    axis, clock.file_times, clock.n_time_total, clock.cycle, band, where=where)
                # the pass and its seam, whatever part of it the run reads
                check_records(np.arange(max(first_used - int(mean), 0), last_used + 1,
                                        dtype=np.int64))
                notes.extend(t for t in _seam_notes(axis, first_used, last_used, period, fields,
                                                    keys) if t not in notes)
                sampled = np.concatenate([e for e in ends if e.size]
                                         or [axis.seconds[[first_used]]])
                axis = repeat_axis(axis, first_used, last_used, period, float(sampled.min()),
                                   float(sampled.max()))
                # the units of an ice concentration too: one decision for every length of the run
                read_records.append(np.arange(first_used, last_used + 1, dtype=np.int64))
            spans = []
            for k, times in enumerate(ends):
                if times.size == 0:
                    continue
                label = f"{where} (realization {k})" if len(starts) > 1 else where
                check_coverage(axis, times, band, where=label,
                               direction=clock.direction)
                spans.append((float(times[0]), float(times[-1])))
                if axis.file_index is not None:
                    if k == 0:
                        first_record = int(axis.file_index[_records_of(times, axis.seconds,
                                                                       band)[0][0]])
                    continue
                rng = cadence_range(axis, times, band, mean=mean)
                read_records.append(cadence_range(axis, times, band, mean=False))
                if k == 0:
                    first_record = int(rng[0])
                check_records(rng)
            if spans:
                lo = min(a for a, _ in spans)
                hi = max(b for _, b in spans)
                coverage = (f"covered: the run samples it at {axis.iso(lo)} .. {axis.iso(hi)}"
                            + (f" over {len(starts)} realizations" if len(starts) > 1 else ""))
            else:
                coverage = "covered: the run makes no step"
            if axis.period is not None:
                coverage += (f"; repeats every {_period_text(axis.period)}, the records "
                             f"{axis.iso(axis.shown[0])} .. {axis.iso(axis.shown[-1])}")
            resident = _resident(grid, ds, spec_run, fields, config.mode, steps_list, c,
                                 (passive, active, plan_end, clock.direction), band,
                                 axis.seconds, dt=clock.dt,
                                 ahead=_ahead_depth(getattr(config, "numerics", None)))
        else:
            resident = (0, 0)
        # a 3-D HEALPix run: the last plane of a K-entry variable is checked at its read,
        # so the first record is read now, before any output
        if getattr(grid, "kind", None) == "healpix" and bool(getattr(config.mode, "Fdrift3D",
                                                                       False)):
            for role, f in _roles(fields):
                if f.level is not None:
                    continue
                full = [n for n in names_of[role].names if grid.layouts.get(n, "2d") != "2d"]
                if full:
                    try:
                        reader.read_stream_record(ds, first_record, grid, full, None,
                                                  config.mode)
                    except ValueError as exc:
                        raise ValueError(f"{where}: {exc}") from None
        area = None
        if own_grid:
            area, text = _area(grid, mesh, particles, _stopping_modules(resolved, name))
            if text is not None:
                notes.append(f"{where}: {text}")
        ice = None
        masked = [f for f in fields if f.evaluator == "masked_uv" and f.north is None]
        if masked:
            ice = _ice_units(name, reader, ds, grid, config.mode, svars, names_of,
                             masked[0], read_records, clock, int(axis.source_seconds.size))
            if ice.units_warning is not None and ice.units_warning not in notes:
                notes.append(ice.units_warning)
        notes = merge_roles(notes)
        if warn:
            for text in notes:
                warnings.warn(text, UserWarning, stacklevel=2)
        plans[name] = StreamPlan(
            axis=axis, grid=grid, fields=fields, resident_records=int(resident[0]),
            resident_bytes=int(resident[1]), plan_end=plan_end, spec=spec_run, ds=ds,
            units=units, has_depth=depth, coverage=coverage, warnings=tuple(notes), ice=ice, area=area)
    return plans


def _seam_notes(axis: PlacedAxis, first: int, last: int, period: float, fields,
                keys: Mapping[str, str]) -> List[str]:
    """The cadence rule of every field on the interval from the last record of a pass to the
    first of the next one (source stamps): the warnings; a refusal raises ValueError."""
    from .primary_cadence import PrimaryAxis, check_seam
    stamps = PrimaryAxis(axis.source_seconds, axis.source_labels, _prefix(axis.name))
    seam = period - float(axis.source_seconds[last] - axis.source_seconds[first])
    texts = [check_seam(stamps, f.role, seam, f.max_interval_s, f.warn_interval_s, f.module,
                        f.cadence_key or keys.get(f.module), first=first, last=last)
             for f in fields]
    return [t for t in dict.fromkeys(texts) if t is not None]


def _ice_units(name, reader, ds, grid, mode_cfg, svars, names_of, field, read_records,
               clock, n_records: int) -> StreamIce:
    """The units decision of the concentration role of a stream's ``masked_uv`` field
    (:func:`kelp.engine.primary_ice.stream_units`): over the union of every
    realization's records in travel order, or every record of the stream forward
    without a clock; refusals name the stream and the role."""
    from .primary_ice import stream_units
    role = field.role
    v = names_of[role]
    source = svars[v.names[0]]
    if clock is None or not read_records:
        indices = np.arange(n_records, dtype=np.int64)
        direction = 1
    else:
        indices = np.unique(np.concatenate(read_records)).astype(np.int64)
        direction = 1 if clock.direction >= 0 else -1
        if direction < 0:
            indices = indices[::-1]
    try:
        return stream_units(reader, ds, grid, mode_cfg, source, role, indices,
                            direction=direction, names=tuple(v.names), level=field.level,
                            declared=v.units)
    except ValueError as exc:
        raise ValueError(f"{_prefix(name)}: variables.{role}: {exc}") from None


def stream_field_infos(plans: Mapping[str, StreamPlan]) -> Mapping[Tuple[str, str], Any]:
    """``{(stream, role): StreamFieldInfo}`` of every role the run reads (read-only);
    ``ice_units`` (``"fraction"`` / ``"percent"``) on the concentration role of a
    ``masked_uv`` requirement."""
    from ..api.preflight import StreamFieldInfo
    out = {}
    for name, plan in plans.items():
        names_of = {v.role: v.names for v in plan.spec.variables}
        for role, units in plan.units.items():
            ice = plan.ice
            out[(name, role)] = StreamFieldInfo(
                stream=name, role=role, source_names=tuple(names_of[role]), units=units,
                has_depth=bool(plan.has_depth.get(role, False)),
                ice_units=(ice.units_word if ice is not None and ice.role == role else None))
    return MappingProxyType(out)


def _intervals_text(axis: PlacedAxis) -> str:
    T = axis.shown
    if T.size < 2:
        return "one record"
    d = np.diff(T)
    if float(d.max() - d.min()) <= 1e-3:
        return f"{float(d[0]):g} s"
    return f"irregular, min {float(d.min()):g} s .. max {float(d.max()):g} s"


def stream_attributes(plans: Mapping[str, StreamPlan]) -> Dict[str, str]:
    """The global attributes of a run with streams: ``aux_stream_<name>`` (the
    stream's canonical settings as canonical JSON, each entry of ``path`` reduced to
    its file name — a glob to its base name as written — so shards and resumed legs
    whose data sit in another folder compare equal, while the names keep the
    provenance) and ``aux_stream_<name>_time``
    (``"<clock>; <first> .. <last>; <interval>"``, for a repeated stream the records of
    one pass and ``"; repeats every <period>"``: the same text for every length of the
    run); for a stream holding a ``masked_uv``
    requirement also ``ice_conc_units_decision`` and, when its concentration variable
    has a ``units`` attribute, ``ice_conc_units_attribute``."""
    out: Dict[str, str] = {}
    for name, plan in plans.items():
        canonical = dict(plan.spec.canonical())
        canonical["path"] = [Path(str(p)).name for p in canonical.get("path") or ()]
        out[f"aux_stream_{name}"] = json.dumps(canonical, sort_keys=True,
                                               separators=(",", ":"), default=str)
        T = plan.axis.shown
        out[f"aux_stream_{name}_time"] = (f"{plan.axis.clock_text}; {plan.axis.iso(T[0])} .. "
                                          f"{plan.axis.iso(T[-1])}; {_intervals_text(plan.axis)}")
        if plan.axis.period is not None:
            out[f"aux_stream_{name}_time"] += f"; repeats every {_period_text(plan.axis.period)}"
        if plan.ice is not None:
            # the units decision of the ice concentration, under the core's names
            out["ice_conc_units_decision"] = str(plan.ice.units_text)
            if plan.ice.units_attribute is not None:
                out["ice_conc_units_attribute"] = str(plan.ice.units_attribute)
    return out


def _grid_text(plan: StreamPlan, mode_cfg) -> str:
    g = plan.grid
    if hasattr(g, "nlat"):
        text = f"{g.nlon} x {g.nlat} latitude-longitude"
        if g.periodic:
            text += ", periodic in longitude"
        if g.drop_last_lon:
            text += "; the cyclic longitude column dropped"
        if g.flip_lat:
            text += "; latitudes flipped (descending in the files)"
        if g.flip_lon:
            text += "; longitudes flipped (descending in the files)"
        return text
    if hasattr(g, "nside"):
        return (f"HEALPix nside {g.nside}, {g.order} ordering, {g.ncells} cells"
                + ("" if g.index is None else " (a regional extract)"))
    text = f"the run mesh ({g.n_nodes} {'cells' if g.kind == 'side' else 'nodes'})"
    sizes = sorted({_vertical_size(plan.ds, n) for n, k in g.layouts.items() if k != "2d"}
                   - {None})
    if sizes:
        text += ", 3-D on " + " / ".join(str(s) for s in sizes) + " levels"
    return text


def info_lines(plans: Mapping[str, StreamPlan], mode_cfg=None, *,
               with_warnings: bool = True) -> List[str]:
    """The ``Auxiliary streams`` block of ``kelp info`` and the run summary
    (empty without streams); ``with_warnings`` adds the stream's warnings."""
    if not plans:
        return []
    lines = ["Auxiliary streams (data.aux_streams):"]
    for name, plan in plans.items():
        spec, axis = plan.spec, plan.axis
        files = sorted({p for sv in _source_vars(plan) for p in sv.files})
        shown = ", ".join(Path(p).name for p in spec.path)
        lines.append(f"  {name}: {spec.reader}, {shown} ({len(files)} file"
                     f"{'s' if len(files) != 1 else ''})")
        lines.append(f"    {'grid:':<11}{_grid_text(plan, mode_cfg)}")
        if plan.area is not None:
            lines.append(f"    {'area:':<11}{plan.area}")
        T, n_rec = axis.shown, axis.source_seconds.size
        lines.append(f"    {'clock:':<11}{axis.clock_text}; "
                     + (f"{T.size} of " if T.size != n_rec else "") + f"{n_rec} record"
                     f"{'s' if n_rec != 1 else ''}, {axis.iso(T[0])} .. {axis.iso(T[-1])}, "
                     f"{_intervals_text(axis)}"
                     + ("" if axis.period is None else
                        f", repeats every {_period_text(axis.period)}"))
        run_cal = axis.run_calendar
        if run_cal is not None and _canonical(run_cal) != axis.calendar:
            cal = f"{axis.calendar} (the run: {run_cal}; one class after 1582-10-15)"
        else:
            cal = f"{axis.calendar} (the run's)"
        lines.append(f"    {'calendar:':<11}{cal}")
        lines.append(f"    {'coverage:':<11}{plan.coverage}")
        names_of = {v.role: v for v in spec.variables}
        parts = []
        for role, units in plan.units.items():
            v = names_of[role]
            if v.units is not None:
                src = "units: entry"
            elif units is not None:
                src = "units attribute"
            else:
                src = None
            bracket = f"{units}, {src}" if src else "no units"
            uses = "; ".join(f"{f.kind} ({f.module})" for f in plan.fields
                             if f.role == role or f.north == role)
            parts.append(f"{role} <- {' + '.join(v.names)} [{bracket}], {uses}")
        lines.append(f"    {'variables:':<11}" + parts[0])
        for p in parts[1:]:
            lines.append(f"    {'':<11}{p}")
        if getattr(plan.grid, "kind", None) == "side" and plan.ice is not None:
            from .primary_ice import SIDE_SPEEDS_TEXT
            lines.append(f"    {'':<11}ice velocity: {SIDE_SPEEDS_TEXT}")
        lines.append(f"    {'resident:':<11}up to {plan.resident_records} record"
                     f"{'s' if plan.resident_records != 1 else ''}, "
                     f"{plan.resident_bytes / 1e6:.1f} MB")
        for w in (plan.warnings if with_warnings else ()):
            lines.append(f"    warning: {w}")
    return lines


def _source_vars(plan: StreamPlan):
    from ..readers.streams import source_vars
    return source_vars(plan.ds)
