"""The statistics clock: record-clock times, windows, age bins, follow-up,
the sampling grid, the cohort table and the coverage counts.

Every statistics time is on the format-2 record clock of the trajectory
writer, never on the accumulated forcing time: global step ``g`` runs from
``t_g0 + g*dt*direction`` to ``t_g0 + (g + 1)*dt*direction``, where ``t_g0``
is the start of global step 0 (``tracking._record_clock_origin``).  An event
at the fraction ``frac`` of step ``g`` has the time

    (t_g0 + (g * direction) * dt) + (frac * dt) * direction

evaluated with the integer part first: ``g * direction`` is an exact integer
multiplied by ``dt`` once, and the fraction term is added last.  With
whole-second ``t_g0`` and ``dt`` the step start is then an exact integer, so
a step end equals the writer's record label ``t_g0 + (g + 1)*dt*direction``
bit for bit, and a run whose steps are renumbered by a whole number of steps
gives the same times.  For a ``dt`` that is not a whole number of seconds a
step end may differ from the writer's label by roundoff.  Ages follow the
same order: ``(g - r)*dt + frac*dt``.

The functions here are pure NumPy (and ``cftime`` for calendar windows); the
formulas are fixed, so another implementation that uses the same expressions
in the same order gets the same bits.
"""
from __future__ import annotations

import datetime as _dt
import math
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from numpy.typing import ArrayLike

from .config import AgeBinsSpec, CohortSpec, WindowSpec, whole_ratio

#: A float64 scalar for scalar inputs, an array for array inputs.
FloatOrArray = Union[float, np.ndarray]
#: A Python bool for a scalar input, a bool array for an array input.
BoolOrArray = Union[bool, np.ndarray]

__all__ = [
    "StatsClock", "Windows", "resolve_windows", "AgeBins", "age_seconds",
    "follow_up_ok", "sample_phase", "sampled", "cohort_table", "Coverage",
    "steps_in_window", "window_step_bound", "age_step_bound", "every_steps_bound",
]

_SECONDS_PER_DAY = 86400.0


# ---------------------------------------------------------------------------
# The clock
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StatsClock:
    """The record clock of a run: global step ``g`` runs from
    ``t_g0 + g*dt*direction`` to ``t_g0 + (g + 1)*dt*direction``.

    Parameters
    ----------
    t_g0 : float
        Start of global step 0, in seconds on the forcing time axis.
    dt : float
        Step length in seconds (> 0).
    direction : int
        +1 forward, -1 backward.
    units, calendar : str, optional
        CF ``units`` (``"seconds since ..."``) and ``calendar`` of the axis
        when it carries a calendar epoch; ``None`` otherwise (relative times
        only: no calendar windows, no ISO origins).
    """
    t_g0: float
    dt: float
    direction: int
    units: Optional[str] = None
    calendar: Optional[str] = None

    def __post_init__(self) -> None:
        t_g0, dt = float(self.t_g0), float(self.dt)
        if self.direction not in (1, -1):
            raise ValueError(f"StatsClock: direction must be +1 or -1, got {self.direction!r}")
        if not math.isfinite(t_g0):
            raise ValueError(f"StatsClock: t_g0 must be finite, got {self.t_g0!r}")
        if not (math.isfinite(dt) and dt > 0.0):
            raise ValueError(f"StatsClock: dt must be a finite number > 0, got {self.dt!r}")
        object.__setattr__(self, "t_g0", t_g0)
        object.__setattr__(self, "dt", dt)
        object.__setattr__(self, "direction", int(self.direction))
        if self.units is not None:
            object.__setattr__(self, "units", str(self.units))
        if self.calendar is not None:
            object.__setattr__(self, "calendar", str(self.calendar))

    def time(self, g: ArrayLike, frac: ArrayLike) -> FloatOrArray:
        """Time of the fraction ``frac`` of step ``g``, integer part first.

        ``(t_g0 + (g * direction) * dt) + (frac * dt) * direction``.

        Parameters
        ----------
        g : int or array_like of int
            Global step(s).
        frac : float or array_like of float
            Fraction(s) of the step in ``[0, 1]``; ``1.0`` is the step end.

        Returns
        -------
        numpy.float64 or numpy.ndarray
            Seconds on the clock axis (an array when either input is one).
        """
        gi = np.asarray(g, dtype=np.int64)
        fr = np.asarray(frac, dtype=np.float64)
        return (self.t_g0 + (gi * self.direction) * self.dt) + (fr * self.dt) * self.direction

    def step_end(self, g: ArrayLike) -> FloatOrArray:
        """End time of step ``g``: ``time(g, 1.0)`` (an array for an array ``g``)."""
        return self.time(g, 1.0)

    @property
    def has_calendar(self) -> bool:
        """Whether the clock axis carries a calendar epoch (``units`` and ``calendar``)."""
        return self.units is not None and self.calendar is not None

    @property
    def integer_valued(self) -> bool:
        """Whether ``t_g0`` and ``dt`` are whole numbers of seconds."""
        return self.t_g0.is_integer() and self.dt.is_integer()

    def to_attrs(self) -> Dict[str, Any]:
        """The clock as attributes: ``t_g0``, ``t_g0_hex`` (``float.hex``),
        ``dt``, ``direction``, and ``time_units`` / ``time_calendar`` (absent
        without a calendar axis)."""
        out: Dict[str, Any] = {
            "t_g0": self.t_g0,
            "t_g0_hex": float.hex(self.t_g0),
            "dt": self.dt,
            "direction": self.direction,
        }
        if self.units is not None:
            out["time_units"] = self.units
        if self.calendar is not None:
            out["time_calendar"] = self.calendar
        return out

    @classmethod
    def from_attrs(cls, attrs: Mapping[str, Any]) -> "StatsClock":
        """The clock of :meth:`to_attrs`; ``t_g0`` is read from ``t_g0_hex``."""
        units = attrs.get("time_units")
        calendar = attrs.get("time_calendar")
        return cls(t_g0=float.fromhex(str(attrs["t_g0_hex"])),
                   dt=float(attrs["dt"]),
                   direction=int(attrs["direction"]),
                   units=None if units is None else str(units),
                   calendar=None if calendar is None else str(calendar))


# ---------------------------------------------------------------------------
# Windows
# ---------------------------------------------------------------------------

_WINDOW_KINDS = ("calendar_day", "calendar_month", "fixed")


def _fixed_key(t: ArrayLike, origin: float, every_days: float) -> np.ndarray:
    """The key of a fixed window: ``floor((t - origin) / (every_days * 86400.0))``
    (float64, NaN for a NaN ``t``).  The only membership rule of fixed windows."""
    return np.floor((np.asarray(t, dtype=np.float64) - origin)
                    / (every_days * _SECONDS_PER_DAY))


@dataclass(frozen=True, eq=False)
class Windows:
    """Consecutive time windows in increasing time order.

    Membership of an instant ``t``:

    - calendar windows: ``start <= t < end``, where the bounds are the exact
      calendar midnights or month starts on the clock axis;
    - fixed windows: the key ``k = floor((t - origin) / (every_days *
      86400.0))`` alone.  ``start = origin + k * (every_days * 86400.0)``
      and ``end`` (the same with ``k + 1``) are the nominal bounds, kept for
      display and for comparing time ranges; they never decide membership.
      When the width or the origin is not a whole number of seconds, a
      nominal bound can round onto an instant that the key formula puts in
      the previous window (``every_days: 0.07``, origin 86400 s: the instant
      116640.0 s equals the rounded start of key 5 but has key 4).

    Attributes
    ----------
    name : str
        The window definition's name.
    kind : str
        ``"calendar_day"`` (keys ``YYYYMMDD``), ``"calendar_month"``
        (``YYYYMM``) or ``"fixed"`` (the integer index ``k`` from the origin).
    keys : numpy.ndarray
        int64 ``(W,)``, increasing.
    start, end : numpy.ndarray
        float64 ``(W,)``, seconds on the clock axis.
    origin : float, optional
        Fixed windows (required): the origin in seconds on the clock axis.
    every_days : float, optional
        Fixed windows (required): the window length in days.
    """
    name: str
    kind: str
    keys: np.ndarray
    start: np.ndarray
    end: np.ndarray
    origin: Optional[float] = None
    every_days: Optional[float] = None

    def __post_init__(self) -> None:
        if self.kind not in _WINDOW_KINDS:
            raise ValueError(f"Windows {self.name!r}: kind {self.kind!r}; "
                             f"valid: {', '.join(_WINDOW_KINDS)}")
        if self.kind == "fixed" and (self.origin is None or self.every_days is None):
            raise ValueError(f"Windows {self.name!r}: fixed windows need origin and every_days")

    def index(self, t: ArrayLike) -> np.ndarray:
        """Index of the window that holds ``t``; -1 outside every window.

        Calendar windows: ``start <= t < end``.  Fixed windows: the window
        whose key is ``floor((t - origin) / (every_days * 86400.0))``.

        Parameters
        ----------
        t : float or array_like
            Seconds on the clock axis.

        Returns
        -------
        numpy.ndarray
            int32, the shape of ``t`` (0-d for a scalar).
        """
        t = np.asarray(t, dtype=np.float64)
        n = self.keys.size
        if n == 0:
            return np.full(t.shape, -1, dtype=np.int32)
        if self.kind == "fixed":
            kf = _fixed_key(t, self.origin, self.every_days)
            finite = np.isfinite(kf)
            k = np.where(finite, kf, 0.0).astype(np.int64)
            pos = np.clip(np.searchsorted(self.keys, k), 0, n - 1)
            ok = finite & (self.keys[pos] == k)
            return np.where(ok, pos, -1).astype(np.int32)
        i = np.searchsorted(self.start, t, side="right") - 1
        ok = (i >= 0) & (t < self.end[np.clip(i, 0, n - 1)])
        return np.where(ok, i, -1).astype(np.int32)


def _parse_iso(text: str) -> Tuple[int, int, int, int, int, int]:
    """``YYYY-MM-DDTHH:MM:SS`` (the parser's normal form) → its six fields."""
    date, _, hms = text.partition("T")
    y, mo, d = (int(x) for x in date.split("-"))
    h, mi, s = (int(x) for x in (hms or "00:00:00").split(":"))
    return y, mo, d, h, mi, s


def _origin_seconds(origin: Optional[str], clock: StatsClock, path: str) -> float:
    """An origin in seconds on the clock axis: ``clock.t_g0`` when ``None``,
    an ISO date converted on the clock's calendar axis otherwise."""
    if origin is None:
        return clock.t_g0
    if not clock.has_calendar:
        raise ValueError(
            f"{path}: an ISO origin ({origin!r}) needs a calendar axis; this run's time "
            "axis has no calendar epoch (no 'seconds since' units and calendar); "
            "valid: no origin (the run's first step start)")
    import cftime
    try:
        when = cftime.datetime(*_parse_iso(origin), calendar=clock.calendar)
        return float(cftime.date2num(when, clock.units, calendar=clock.calendar))
    except ValueError as exc:
        raise ValueError(f"{path}: {origin!r} is not a date of the calendar "
                         f"{clock.calendar!r} ({exc})") from None


def _steps_range(clock: StatsClock, g_first: int, g_last: int) -> Tuple[float, float]:
    """The closed time range covered by the steps ``g_first … g_last``."""
    t_a = float(clock.time(g_first, 0.0))
    t_b = float(clock.step_end(g_last))
    return (t_a, t_b) if t_a <= t_b else (t_b, t_a)


def _calendar_windows(spec: WindowSpec, clock: StatsClock, a: float, b: float) -> Windows:
    import cftime

    monthly = spec.every == "1M"
    cal, units = clock.calendar, clock.units

    def period_start(d):
        day = 1 if monthly else d.day
        return cftime.datetime(d.year, d.month, day, calendar=cal,
                               has_year_zero=d.has_year_zero)

    def shift(d, n):
        if not monthly:
            return d + _dt.timedelta(days=n)
        # month arithmetic on the astronomical year (with a year 0); a
        # calendar without year 0 (standard, julian) numbers the year
        # before 1 as -1
        hyz = d.has_year_zero
        year = d.year if (hyz or d.year > 0) else d.year + 1
        m = d.month - 1 + n
        year += m // 12
        if not hyz and year <= 0:
            year -= 1
        return cftime.datetime(year, m % 12 + 1, 1, calendar=cal, has_year_zero=hyz)

    with warnings.catch_warnings():
        # the margin dates may lie before year 1, which CF does not cover
        warnings.simplefilter("ignore", cftime.CFWarning)
        da = cftime.num2date(a, units, calendar=cal, only_use_cftime_datetimes=True)
        db = cftime.num2date(b, units, calendar=cal, only_use_cftime_datetimes=True)
        # one period of margin on each side: the conversion to dates rounds to
        # microseconds, the boundaries below are compared in seconds
        first, last = shift(period_start(da), -1), shift(period_start(db), 2)
        dates: List[Any] = [first]
        while dates[-1] < last:
            dates.append(shift(dates[-1], 1))
        bounds = np.asarray(cftime.date2num(dates, units, calendar=cal), dtype=np.float64)
    if monthly:
        keys = np.array([d.year * 100 + d.month for d in dates[:-1]], dtype=np.int64)
    else:
        keys = np.array([d.year * 10000 + d.month * 100 + d.day for d in dates[:-1]],
                        dtype=np.int64)
    start, end = bounds[:-1], bounds[1:]
    keep = (start <= b) & (end > a)
    return Windows(spec.name, "calendar_month" if monthly else "calendar_day",
                   keys[keep], start[keep].copy(), end[keep].copy())


def resolve_windows(spec: WindowSpec, clock: StatsClock, g_first: int, g_last: int) -> Windows:
    """Every window of ``spec`` that meets the closed time range of the steps
    ``g_first … g_last`` (from the start of ``g_first`` to the end of
    ``g_last``, in either run direction).

    ``every: 1D | 1M`` are the calendar days and months of the clock's
    ``units`` / ``calendar`` (keys ``YYYYMMDD`` / ``YYYYMM``), refused without
    a calendar axis (also for an empty range).  ``every_days: N``: the keys
    ``floor((t - origin) / (N * 86400.0))`` of the range's two ends and every
    key between them (the membership rule of :class:`Windows`), with the
    nominal bounds ``origin + k * (N * 86400.0)``; ``origin`` is the ISO date
    of ``spec`` on the calendar axis, else ``clock.t_g0``.  An empty range
    (``g_last < g_first``) gives no window.

    Raises
    ------
    ValueError
        A calendar window or an ISO origin on a clock without a calendar axis.
    """
    path = f"statistics.windows.{spec.name}"
    calendar = spec.every is not None
    if calendar and not clock.has_calendar:
        raise ValueError(
            f"{path}: every: 1D | 1M needs a calendar axis; this run's time axis has "
            "no calendar epoch (no 'seconds since' units and calendar); "
            "valid: every_days: N")
    origin = None if calendar else _origin_seconds(spec.origin, clock, f"{path}.origin")
    every_days = None if calendar else float(spec.every_days)
    if g_last < g_first:
        kind = ("fixed" if not calendar
                else "calendar_month" if spec.every == "1M" else "calendar_day")
        return Windows(spec.name, kind, np.zeros(0, dtype=np.int64),
                       np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64),
                       origin, every_days)
    a, b = _steps_range(clock, g_first, g_last)
    if calendar:
        return _calendar_windows(spec, clock, a, b)
    k_lo = int(_fixed_key(a, origin, every_days))
    k_hi = int(_fixed_key(b, origin, every_days))
    ks = np.arange(k_lo, k_hi + 1, dtype=np.int64)
    width = every_days * _SECONDS_PER_DAY
    return Windows(spec.name, "fixed", ks, origin + ks * width, origin + (ks + 1) * width,
                   origin, every_days)


# ---------------------------------------------------------------------------
# Age, follow-up, sampling
# ---------------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class AgeBins:
    """Age bins of ``every_days`` up to ``max_days``: bin ``k`` holds the ages
    in ``[k, k + 1) * every_days`` days, ``k < n = max_days / every_days``
    (a whole number to 1e-9 relative, ``config.whole_ratio``: 0.3 / 0.1 is 3)."""
    every_days: float
    max_days: float
    name: Optional[str] = None

    def __post_init__(self) -> None:
        n = whole_ratio(self.max_days, self.every_days) if self.every_days > 0 else None
        if n is None or n < 1:
            raise ValueError(f"age bins {self.name!r}: max_days ({self.max_days}) must be a "
                             f"whole multiple of every_days ({self.every_days})")

    @classmethod
    def from_spec(cls, spec: AgeBinsSpec) -> "AgeBins":
        """The bins of a parsed ``statistics.age_bins`` definition."""
        return cls(float(spec.every_days), float(spec.max_days), spec.name)

    @property
    def n(self) -> int:
        """The number of bins, the whole number ``max_days / every_days`` is."""
        return int(whole_ratio(self.max_days, self.every_days))

    @property
    def edges_days(self) -> np.ndarray:
        """float64 ``(n + 1,)``: the bin edges in days."""
        return self.every_days * np.arange(self.n + 1, dtype=np.float64)

    def index(self, age_s: ArrayLike) -> np.ndarray:
        """``floor(age_s / (every_days * 86400.0))``; -1 when negative or ``>= n``.

        Returns
        -------
        numpy.ndarray
            int32, the shape of ``age_s`` (0-d for a scalar).
        """
        k = np.floor(np.asarray(age_s, dtype=np.float64) / (self.every_days * _SECONDS_PER_DAY))
        ok = (k >= 0.0) & (k < self.n)
        return np.where(ok, k, -1.0).astype(np.int32)


def age_seconds(g: ArrayLike, frac: ArrayLike, release_step: ArrayLike,
                dt: float) -> FloatOrArray:
    """Age at the fraction ``frac`` of step ``g`` of a particle released at
    step ``release_step``: ``(g - r) * dt + frac * dt`` (whole steps first;
    ``frac = 1.0`` at a step end).

    Returns
    -------
    numpy.ndarray or numpy.float64
        Seconds, positive in the run's direction.
    """
    gi = np.asarray(g, dtype=np.int64)
    ri = np.asarray(release_step, dtype=np.int64)
    return (gi - ri) * dt + np.asarray(frac, dtype=np.float64) * dt


def follow_up_ok(g: int, planned_steps: int, dt: float, min_days: float) -> bool:
    """Whether the end of step ``g`` leaves at least ``min_days`` of follow-up
    to the planned end of the run: ``(planned_steps - (g + 1)) * dt >=
    min_days * 86400.0``."""
    return bool((int(planned_steps) - (int(g) + 1)) * float(dt)
                >= float(min_days) * _SECONDS_PER_DAY)


def sample_phase(clock: StatsClock, every_steps: int, origin: float) -> int:
    """The phase of the sampling grid ``origin + k * every_steps * dt``.

    ``every_steps == 1``: 0, nothing is checked (every executed step is
    sampled, wherever the run starts).  ``every_steps = N > 1``: the run is
    on the grid only when ``t_g0 - origin == k * dt`` exactly for
    ``k = round((t_g0 - origin) / dt)``; the phase is ``k mod N``.

    Raises
    ------
    ValueError
        ``N > 1`` and the run's step grid is off the sampling grid (the
        message gives ``t_g0``, the origin, ``dt`` and the nearest grid
        instant).
    """
    n = int(every_steps)
    if n == 1:
        return 0
    if n < 1:
        raise ValueError(f"every_steps: got {every_steps!r}; valid: an integer >= 1")
    origin = float(origin)
    k = round((clock.t_g0 - origin) / clock.dt)
    if clock.t_g0 - origin != k * clock.dt:
        raise ValueError(
            f"every_steps: {n}: the run's steps are off the sampling grid: t_g0 = "
            f"{clock.t_g0!r} s is not every_steps_origin + k*dt (every_steps_origin = "
            f"{origin!r} s, dt = {clock.dt!r} s); the nearest grid instant is "
            f"{origin + k * clock.dt!r} s; valid: an every_steps_origin on the run's "
            "step grid, or every_steps: 1")
    return k % n


def sampled(g: ArrayLike, every_steps: int, phase: int, direction: int) -> BoolOrArray:
    """Whether step ``g`` is sampled: always for ``every_steps == 1``, else
    when ``(phase + direction * (g + 1)) % every_steps == 0`` (its step end
    lies on the sampling grid, in either run direction).

    Returns
    -------
    bool or numpy.ndarray of bool
        An array for an array ``g``.
    """
    if every_steps == 1:
        return True if np.ndim(g) == 0 else np.ones(np.shape(g), dtype=bool)
    out = (phase + direction * (np.asarray(g, dtype=np.int64) + 1)) % every_steps == 0
    return bool(out) if out.ndim == 0 else out


# ---------------------------------------------------------------------------
# Step bounds: the most steps of one particle with an event in one bin of an axis
# ---------------------------------------------------------------------------

def _days_step_bound(days: float, dt: float, exact_edges: bool = True) -> int:
    """The most steps of one particle, ``dt`` apart, with an event in a
    half-open time interval of ``days`` days: ``ceil(W / dt) + 1`` with ``W =
    days * 86400`` when ``W`` and ``dt`` are whole numbers of seconds and
    ``exact_edges`` (the times and the bin edges are then whole seconds too);
    otherwise ``floor(W / dt + 1e-6) + 2``, which is one more when ``W / dt``
    lies within 1e-6 of a whole number.

    The steps that meet a half-open interval of length ``W`` (an event
    anywhere in the step, its ends included) start in a half-open interval
    of length ``W + dt``: at most ``ceil(W / dt) + 1`` of them; the step ends
    alone are at most ``ceil(W / dt)``.  When the times and the edges are
    whole seconds they are exact in float64, and the bound holds as it
    stands.  Otherwise the rounding of the times can move an event that lies
    on a bin edge into the bin before (a time that changes its float
    exponent between the two edges of a bin is rounded at one edge and not
    at the other), so when a bin holds a whole number of steps one more step
    can meet it.  ``2**63`` (no bound) when the ratio is not finite.
    """
    w = float(days) * _SECONDS_PER_DAY
    dt = float(dt)
    ratio = w / dt
    if not math.isfinite(ratio):
        return 2 ** 63
    if exact_edges and w.is_integer() and dt.is_integer():
        return int(math.ceil(ratio)) + 1
    return int(math.floor(ratio + 1e-6)) + 2


def _whole_edges(spec: WindowSpec, clock: StatsClock) -> bool:
    """Whether the step times of ``clock`` and the window edges of ``spec``
    are whole seconds: ``t_g0`` and the origin of fixed windows (an ISO
    origin on the calendar axis, else ``t_g0``); for calendar windows, a
    midnight on the clock axis (``False`` without a calendar axis)."""
    if not float(clock.t_g0).is_integer():
        return False
    if spec.every is None:
        origin = _origin_seconds(spec.origin, clock, f"statistics.windows.{spec.name}.origin")
        return float(origin).is_integer()
    if not clock.has_calendar:
        return False
    import cftime
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", cftime.CFWarning)
        d0 = cftime.num2date(0.0, clock.units, calendar=clock.calendar,
                             only_use_cftime_datetimes=True)
        midnight = cftime.datetime(d0.year, d0.month, d0.day, calendar=clock.calendar,
                                   has_year_zero=d0.has_year_zero)
        return float(cftime.date2num(midnight, clock.units,
                                     calendar=clock.calendar)).is_integer()


def window_step_bound(spec: WindowSpec, clock: StatsClock) -> int:
    """The most steps of one run with an event in one window of ``spec``.

    The bound uses the calendar upper limit of the definition, never the
    dates of a leg: 31 days for ``every: 1M``, 1 day for ``every: 1D``, N
    days for ``every_days: N``, each as ``ceil(days * 86400 / dt) + 1``
    (step-end and mid-step events alike) when the width, ``dt``, the
    clock's ``t_g0`` and the window edges are whole seconds; otherwise one
    more when a window holds a whole number of steps (see
    :func:`_days_step_bound`).  So every leg of a run has the same bound,
    whichever months it covers.

    Parameters
    ----------
    spec : WindowSpec
        The window definition.
    clock : StatsClock
        The run's clock (``dt``, ``t_g0``, and the calendar axis of a
        calendar window or an ISO origin).

    Returns
    -------
    int
        The bound (>= 1).

    Raises
    ------
    ValueError
        An ISO origin on a clock without a calendar axis (as
        :func:`resolve_windows`).
    """
    if spec.every == "1M":
        days = 31.0
    elif spec.every == "1D":
        days = 1.0
    elif spec.every_days is not None:
        days = float(spec.every_days)
    else:
        raise ValueError(f"window_step_bound: window {spec.name!r} sets neither every nor "
                         "every_days")
    return _days_step_bound(days, clock.dt, _whole_edges(spec, clock))


def age_step_bound(bins: AgeBins, dt: float) -> int:
    """The most steps of one particle with an event in one age bin:
    ``ceil(every_days * 86400 / dt) + 1`` (every bin has the width
    ``every_days``; step-end and mid-step events alike; one more for a width
    or ``dt`` that is not whole seconds when a bin holds a whole number of
    steps).  An age ``(g - r) * dt + frac * dt`` does not depend on
    ``t_g0``.

    Returns
    -------
    int
        The bound (>= 1).
    """
    return _days_step_bound(bins.every_days, dt)


def every_steps_bound(scope_steps: int, n: int) -> int:
    """The most sampled step ends in ``scope_steps`` steps under ``every_steps:
    n``: ``ceil(scope_steps / n) + 1`` (integer arithmetic).

    Returns
    -------
    int
        The bound (>= 1).
    """
    n = int(n)
    if n < 1:
        raise ValueError(f"every_steps_bound: every_steps {n!r}; valid: an integer >= 1")
    return -(-int(scope_steps) // n) + 1


# ---------------------------------------------------------------------------
# Cohorts
# ---------------------------------------------------------------------------

def cohort_table(release_step: Optional[ArrayLike], release_z: Optional[ArrayLike],
                 release_label: Optional[ArrayLike], spec: CohortSpec,
                 clock: StatsClock) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """The cohort of every particle and the table of cohorts by value.

    Key columns, in this order, each present only when its key is in
    ``spec.by`` (the order of ``by`` does not matter):

    - ``release_time`` → ``release_step`` int64 ``= max(r, 0)``; with
      ``release_time.bins_days`` → ``release_bin`` int64 ``= floor((T_rel -
      origin) / (bins_days * 86400.0))``, ``T_rel = t_g0 + max(r, 0) * dt *
      direction``, ``origin`` the ISO date on the calendar axis or ``t_g0``;
    - ``release_depth`` → float64, the release depth, or with ``edges_m`` the
      lower edge of its bin ``[lo, hi)`` (outside the edges, or not finite:
      no cohort);
    - ``release_label`` → int32 (-1: no cohort).

    The table holds the sorted unique rows (lexicographic in the column
    order); with ``release_step`` a derived column ``release_time = t_g0 +
    (release_step * direction) * dt`` follows the key columns.

    Parameters
    ----------
    release_step, release_z, release_label : array_like or None
        Per-particle release step, release depth (metres, positive down) and
        release label; each is needed only when its key is in ``spec.by``.
    spec : CohortSpec
    clock : StatsClock

    Returns
    -------
    (numpy.ndarray, dict)
        int32 ``(P,)`` row index per particle (-1: no cohort), and the table
        columns ``{name: (C,)}``.
    """
    by = set(spec.by)
    given = [a for a in (release_step, release_z, release_label) if a is not None]
    if not given:
        raise ValueError("cohort_table: no release array given")
    n = int(np.asarray(given[0]).shape[0])
    valid = np.ones(n, dtype=bool)
    columns: List[Tuple[str, np.ndarray]] = []

    if "release_time" in by:
        if release_step is None:
            raise ValueError("cohort_table: release_time is a cohort key; release_step is needed")
        r = np.maximum(np.asarray(release_step, dtype=np.int64), 0)
        if spec.release_time is None:
            columns.append(("release_step", r))
        else:
            origin = _origin_seconds(spec.release_time.origin, clock,
                                     "statistics.cohorts.release_time.origin")
            t_rel = clock.t_g0 + r * clock.dt * clock.direction
            width = float(spec.release_time.bins_days) * _SECONDS_PER_DAY
            columns.append(("release_bin",
                            np.floor((t_rel - origin) / width).astype(np.int64)))
    if "release_depth" in by:
        if release_z is None:
            raise ValueError("cohort_table: release_depth is a cohort key; release_z is needed")
        z = np.asarray(release_z, dtype=np.float64) + 0.0        # -0.0 → 0.0
        if spec.release_depth is None:
            valid &= np.isfinite(z)
            depth = z
        else:
            edges = np.asarray(spec.release_depth.edges_m, dtype=np.float64)
            j = np.searchsorted(edges, z, side="right") - 1
            inside = np.isfinite(z) & (j >= 0) & (j < edges.size - 1)
            valid &= inside
            depth = np.where(inside, edges[np.clip(j, 0, edges.size - 1)], 0.0)
        columns.append(("release_depth", depth))
    if "release_label" in by:
        if release_label is None:
            raise ValueError("cohort_table: release_label is a cohort key; "
                             "release_label is needed")
        lab = np.asarray(release_label).astype(np.int32)
        valid &= lab != -1
        columns.append(("release_label", lab))

    sel = np.flatnonzero(valid)
    index = np.full(n, -1, dtype=np.int32)
    table: Dict[str, np.ndarray] = {}
    if sel.size:
        vals = [col[sel] for _, col in columns]
        order = np.lexsort(vals[::-1])                 # the first column is the primary key
        sorted_vals = [v[order] for v in vals]
        new_row = np.ones(sel.size, dtype=bool)
        if sel.size > 1:
            new_row[1:] = np.any(np.stack([v[1:] != v[:-1] for v in sorted_vals]), axis=0)
        row_sorted = np.cumsum(new_row) - 1
        index[sel[order]] = row_sorted.astype(np.int32)
        for (name, _), v in zip(columns, sorted_vals):
            table[name] = v[new_row]
    else:
        for name, col in columns:            # owning and typed: no view of a (P,) array
            table[name] = np.zeros(0, dtype=col.dtype)
    if "release_step" in table:
        table["release_time"] = (clock.t_g0
                                 + (table["release_step"] * clock.direction) * clock.dt)
    return index, table


# ---------------------------------------------------------------------------
# Coverage
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Coverage:
    """The covered steps of one store: ``g_first … g_last`` (inclusive;
    ``g_last = g_first - 1`` for an empty leg), the sampling grid of an item
    (``every_steps``, ``phase``), the follow-up cutoff ``last_counted_g``
    (``None``: none) and the ``rebase`` added to every ``g`` in a jobs merge."""
    g_first: int
    g_last: int
    every_steps: int = 1
    phase: int = 0
    last_counted_g: Optional[int] = None
    rebase: int = 0

    def __post_init__(self) -> None:
        if self.g_last < self.g_first - 1:
            raise ValueError(f"Coverage: g_last ({self.g_last}) < g_first - 1 ({self.g_first - 1})")
        if self.every_steps < 1 or not 0 <= self.phase < self.every_steps:
            raise ValueError(f"Coverage: every_steps ({self.every_steps}) must be >= 1 and "
                             f"0 <= phase ({self.phase}) < every_steps")
        if self.rebase < 0:
            raise ValueError(f"Coverage: rebase ({self.rebase}) must be >= 0")


def steps_in_window(coverages: Sequence[Coverage], clock: StatsClock, windows: Windows, *,
                    from_g: Optional[int] = None) -> np.ndarray:
    """The number of covered (sampled) step ends per window.

    For every coverage: the steps ``g_first … g_last`` that are sampled and
    not after ``last_counted_g``, plus ``rebase``; with ``from_g`` only the
    values ``>= from_g``.  The union over the coverages (a step covered twice
    counts once) is counted per window with
    ``windows.index(clock.step_end(g))``.

    Returns
    -------
    numpy.ndarray
        int64 ``(W,)``.
    """
    parts = []
    for cov in coverages:
        g = np.arange(cov.g_first, cov.g_last + 1, dtype=np.int64)
        if cov.every_steps > 1:
            g = g[sampled(g, cov.every_steps, cov.phase, clock.direction)]
        if cov.last_counted_g is not None:
            g = g[g <= cov.last_counted_g]
        g = g + cov.rebase
        if from_g is not None:
            g = g[g >= from_g]
        parts.append(g)
    n = windows.keys.size
    if not parts:
        return np.zeros(n, dtype=np.int64)
    steps = np.unique(np.concatenate(parts))
    idx = windows.index(clock.step_end(steps))
    return np.bincount(idx[idx >= 0], minlength=n).astype(np.int64)
