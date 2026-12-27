"""Delayed / staggered particle release (TODO 2.5).

Release tracers from the same location(s) at different times within a single
run / output file.  All particles are pre-allocated and the not-yet-released
ones are FROZEN (``ParticleStatus.NOT_RELEASED`` → excluded from ``alive_mask``
→ not advected) until their release step, instead of growing the pool mid-run
(which would break the fixed-``trajectory``-dimension streaming writer).

Release time is an OFFSET in seconds from the run start, converted to a step
index ``release_step = round(release_sec / dt)``; activation is
``global_step_i >= release_step``.  Because the run advances ``step_i`` as
0,1,2,… regardless of direction, the mechanism is direction-agnostic (a
backward run decrements ``sim_time`` but increments ``step_i``).
"""
from __future__ import annotations

import math
import numbers
import os
import re
import warnings
from typing import List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .particles import (MOBILE_STATUSES, ParticleState, ParticleStatus, StatusReason, in_set,
                        make_state)


#: Relative tolerance band for whole-step grid checks: ``band = STEP_GRID_REL_BAND * max(|dt|, 1.0)`` s.
STEP_GRID_REL_BAND: float = 1e-5

#: Largest number of steps ``time.max_age_days`` may resolve to (exclusive): ``2**62``.
_MAX_AGE_STEPS_LIMIT: int = 1 << 62


def parse_iso_date(
    text: str, *, key: str = "start_date",
) -> Tuple[int, int, int, int, int, int, int]:
    """Parse an ISO date or timestamp into ``(Y, M, D, h, m, s, us)``.

    Does not validate the date against a specific calendar; the caller builds
    a calendar-aware date in the dataset's calendar.
    """
    m = re.fullmatch(
        r"\s*(-?\d{1,6})-(\d{1,2})-(\d{1,2})"
        r"(?:[T ](\d{1,2})(?::(\d{1,2})(?::(\d{1,2})(?:\.(\d{1,6}))?)?)?)?\s*",
        str(text),
    )
    if m is None:
        raise ValueError(
            f"{key} '{text}' is not an ISO date "
            "(YYYY-MM-DD[THH[:MM[:SS[.ffffff]]]])."
        )
    y, mo, d, hh, mi, ss, frac = m.groups()
    us = int((frac or "0").ljust(6, "0"))
    return (int(y), int(mo), int(d), int(hh or 0), int(mi or 0), int(ss or 0), us)


def resolve_max_age_steps(
    max_age_days: Optional[float], dt: float,
) -> Optional[int]:
    """Convert ``time.max_age_days`` into a whole number of steps of ``|dt|``.

    Returns ``None`` when ``max_age_days`` is ``None``.  Refuses values that
    are less than one step or deviate from an integer multiple of ``|dt|`` by
    more than ``STEP_GRID_REL_BAND * max(|dt|, 1.0)`` seconds.
    """
    if max_age_days is None:
        return None
    if (isinstance(max_age_days, bool)
            or not isinstance(max_age_days, numbers.Real)
            or not math.isfinite(float(max_age_days))
            or float(max_age_days) <= 0.0):
        raise ValueError(
            "time.max_age_days must be a finite number of days > 0, got "
            f"{max_age_days!r}"
        )
    abs_dt = abs(float(dt))
    if not math.isfinite(abs_dt) or abs_dt <= 0.0:
        raise ValueError(
            f"resolve_max_age_steps needs a finite non-zero dt, got {dt!r}"
        )
    days = float(max_age_days)
    age_sec = days * 86400.0
    ratio = age_sec / abs_dt
    if not math.isfinite(ratio) or ratio >= float(_MAX_AGE_STEPS_LIMIT):
        raise ValueError(
            f"time.max_age_days = {days:.12g} d is too large for |dt| = "
            f"{abs_dt:.12g} s: it is {ratio:.6g} steps, the limit is 2**62 steps"
        )
    n_steps = int(round(ratio))
    band = STEP_GRID_REL_BAND * max(abs_dt, 1.0)

    def _steps(n: int) -> str:
        return f"{n} step" if n == 1 else f"{n} steps"

    def _choices(lo_n: int, hi_n: int) -> str:
        return (f"nearest valid values: {_steps(lo_n)} "
                f"({lo_n * abs_dt / 86400.0:.10g} d) or {_steps(hi_n)} "
                f"({hi_n * abs_dt / 86400.0:.10g} d)")

    if n_steps < 1:
        raise ValueError(
            f"time.max_age_days = {days:.12g} d must be at least one step of "
            f"|dt| = {abs_dt:.12g} s (ratio = {ratio:.12g} steps); "
            f"{_choices(1, 2)}"
        )
    if abs(age_sec - n_steps * abs_dt) > band:
        lo_n = max(1, math.floor(ratio))
        hi_n = lo_n + 1
        raise ValueError(
            f"time.max_age_days = {days:.12g} d is not a whole number of steps of "
            f"|dt| = {abs_dt:.12g} s (ratio = {ratio:.12g} steps); "
            f"{_choices(lo_n, hi_n)}"
        )
    return n_steps


def expire_aged(
    state: ParticleState,
    global_step_i: int,
    max_age_steps: Optional[int],
    *,
    include_beached: bool,
    include_settled: bool = False,
) -> ParticleState:
    """Mark particles that have reached ``max_age_steps`` as ``EXPIRED``.

    Evaluated at the start of step ``global_step_i`` (after activation and
    pre-step captures, before the integrator call): a particle with
    ``global_step_i - max(release_step, 0) >= max_age_steps`` becomes
    ``EXPIRED`` if it is in the mobile set (``MOBILE_STATUSES``: ``ALIVE``
    or ``SURFACED``), or ``BEACHED`` when ``include_beached`` is True.
    ``OUTSIDE`` and ``NOT_RELEASED`` particles are untouched.  A ``BEACHED``
    particle whose ``failure_reason`` is ``LANDFAST`` and a ``SETTLED`` one
    whose reason is ``GROUNDED`` (set only by a module, which alone can
    release them) expire whatever ``include_beached`` is; other ``SETTLED``
    particles do when ``include_settled`` is True (a module of the run lifts
    them off the bed again), and ``RETIRED`` ones never do.  The reason of an
    expiring ``SURFACED``, ``SETTLED`` or ``LANDFAST`` particle is cleared to 0
    (the reason describes the current status).  Returns the same
    ``ParticleState`` object when nothing changes, and keeps the
    ``failure_reason`` array when no expiring particle is one of those three.
    """
    if max_age_steps is None:
        return state
    n_max = int(max_age_steps)
    g = int(global_step_i)
    rs = state.release_step
    if rs is None and g < n_max:
        return state
    fr = state.failure_reason
    beached = state.status == ParticleStatus.BEACHED
    eligible = in_set(state.status, MOBILE_STATUSES)
    if include_beached:
        eligible = eligible | beached
    # landfast, grounded, or settled where grains are lifted again: held until a module lets go
    at_rest = None
    if fr is not None:
        settled = state.status == ParticleStatus.SETTLED
        at_rest = ((beached & (fr == StatusReason.LANDFAST))
                   | (settled & (include_settled | (fr == StatusReason.GROUNDED))))
        eligible = eligible | at_rest
    if rs is None:
        to_exp = eligible
    else:
        r = np.maximum(np.asarray(rs, dtype=np.int64), 0)
        to_exp = ((g - r) >= n_max) & eligible
    if not np.any(to_exp):
        return state
    status = state.status.copy()
    status[to_exp] = ParticleStatus.EXPIRED
    if fr is not None:
        # the reason describes the current status: an expiring SURFACED
        # particle drops SURFACE_HIT, an expiring LANDFAST or SETTLED one its
        # reason, as an expiring ALIVE or BEACHED one carries NONE (the array
        # is kept when no such particle expires)
        clear = to_exp & ((state.status == ParticleStatus.SURFACED) | at_rest)
        if np.any(clear):
            fr = fr.copy()
            fr[clear] = 0
            return state.replace(status=status, failure_reason=fr)
    return state.replace(status=status)


def expired_hidden(
    state: ParticleState,
    global_step_i: int,
    max_age_steps: Optional[int],
    output_freq: int,
) -> Optional[np.ndarray]:
    """Boolean mask of ``EXPIRED`` particles whose record values should be NaN.

    With retirement step ``e = max(release_step, 0) + max_age_steps``, hides
    expired particles where ``global_step_i - e >= output_freq`` so that the
    first record at or after ``e`` keeps the final position and later records
    are NaN.  Returns ``None`` when no particle is hidden.
    """
    if max_age_steps is None:
        return None
    is_exp = state.status == ParticleStatus.EXPIRED
    if not np.any(is_exp):
        return None
    n_max = int(max_age_steps)
    g = int(global_step_i)
    eff = max(int(output_freq), 1)
    rs = state.release_step
    if rs is None:
        e = n_max
        if g - e < eff:
            return None
        return is_exp
    r = np.maximum(np.asarray(rs, dtype=np.int64), 0)
    e = r + n_max
    mask = is_exp & ((g - e) >= eff)
    if not np.any(mask):
        return None
    return mask


def release_clock_origin(
    *,
    temporal_interp: bool,
    sim_time_start: Optional[float],
    start_idx: int,
    file_times: Optional[np.ndarray],
    n_time_total: int,
    dt: float,
) -> float:
    """Record-clock origin ``T_g0`` for realization 0 at ``start_step_i = 0``.

    Matches the record clock origin used by the tracking loop:
    in interpolated mode, ``sim_time_start`` if set else
    ``file_times[start_idx]``; in discrete mode,
    ``file_times[0] + start_idx * dt`` when ``n_time_total == 1`` else
    ``file_times[start_idx]``.
    """
    if temporal_interp and sim_time_start is not None:
        return float(sim_time_start)
    if file_times is None:
        raise ValueError(
            "time.release_dates need a time axis with a calendar epoch"
        )
    ft = np.asarray(file_times, dtype=np.float64)
    n_tot = int(n_time_total)
    idx = int(start_idx)
    if n_tot <= 0 or len(ft) < n_tot:
        raise ValueError(
            "time.release_dates need a time axis with a calendar epoch "
            f"(got {len(ft)} records for n_time_total={n_tot})"
        )
    if not (0 <= idx < n_tot):
        raise ValueError(
            "time.release_dates need the run to start on a record of the "
            f"forcing (start_time_idx={idx} is outside [0, {n_tot}))"
        )
    if not temporal_interp and n_tot == 1:
        return float(ft[0]) + float(idx) * float(dt)
    return float(ft[idx])


def release_date_offsets(
    dates: Sequence[str],
    *,
    t_g0: float,
    epoch: Optional[Tuple[str, str]],
    dt: float,
    direction: int,
    n_steps: int,
) -> np.ndarray:
    """Resolve calendar ``time.release_dates`` to exact ``k * |dt|`` offsets.

    Each date is parsed in the forcing calendar, checked for strict order
    along ``direction``, checked to fall in the run window (steps
    ``0 .. n_steps - 1``, each end with the band below) and then verified to
    lie on the step grid from ``t_g0`` within
    ``STEP_GRID_REL_BAND * max(|dt|, 1.0)`` seconds.
    """
    if not dates:
        raise ValueError("time.release_dates must be a non-empty list of ISO dates")
    if epoch is None or not epoch[0] or not epoch[1]:
        raise ValueError(
            "time.release_dates needs a time axis with a calendar epoch"
        )
    units, calendar = epoch
    abs_dt = abs(float(dt))
    if not math.isfinite(abs_dt) or abs_dt <= 0.0:
        raise ValueError(
            f"release_date_offsets needs a finite non-zero dt, got {dt!r}"
        )
    dir_sign = 1 if int(direction) >= 0 else -1
    n_tot_steps = int(n_steps)
    if n_tot_steps < 1:
        raise ValueError(
            f"release_date_offsets needs n_steps >= 1, got {n_steps!r}"
        )
    band = STEP_GRID_REL_BAND * max(abs_dt, 1.0)

    import cftime

    def _iso(sec: float) -> str:
        return cftime.num2date(float(sec), units, calendar=calendar).isoformat()

    t0 = float(t_g0)
    t0_iso = _iso(t0)
    last_off = (n_tot_steps - 1) * abs_dt
    last_iso = _iso(t0 + last_off * dir_sign)
    steps: List[int] = []
    prev_off: Optional[float] = None
    prev_k: Optional[int] = None

    for i, raw in enumerate(dates):
        text = str(raw).strip()
        comps = parse_iso_date(text, key=f"time.release_dates[{i}]")
        try:
            when = cftime.datetime(*comps, calendar=calendar)
            t = float(cftime.date2num(when, units, calendar=calendar))
        except ValueError as exc:
            raise ValueError(
                f"time.release_dates[{i}] '{text}' is not a date of the "
                f"calendar '{calendar}': {exc}"
            ) from None

        off = (t - t0) * dir_sign
        if prev_off is not None and off <= prev_off:
            raise ValueError(
                f"time.release_dates[{i}] '{text}' must be strictly ordered "
                "along the run direction (forward: increasing, backward: "
                "decreasing)"
            )
        if off < -band:
            raise ValueError(
                f"time.release_dates[{i}] '{text}' is before the run start: "
                f"outside the run window {t0_iso} .. {last_iso} "
                f"(steps 0 .. {n_tot_steps - 1})"
            )
        if off > last_off + band:
            raise ValueError(
                f"time.release_dates[{i}] '{text}' is after the last step: "
                f"outside the run window {t0_iso} .. {last_iso} "
                f"(steps 0 .. {n_tot_steps - 1})"
            )
        ratio = off / abs_dt
        k = int(round(ratio))
        if abs(off - k * abs_dt) > band:
            k_lo = math.floor(ratio)
            k_hi = k_lo + 1
            lo_iso = _iso(t0 + k_lo * abs_dt * dir_sign)
            hi_iso = _iso(t0 + k_hi * abs_dt * dir_sign)
            raise ValueError(
                f"time.release_dates[{i}] '{text}' is not a whole number of "
                f"steps of numerics.dt ({abs_dt:g} s) from the run start "
                f"{t0_iso}; nearest valid instants: {lo_iso} and {hi_iso}"
            )
        if prev_k is not None and k <= prev_k:
            raise ValueError(
                f"time.release_dates[{i}] '{text}' must be strictly ordered "
                "along the run direction (forward: increasing, backward: "
                "decreasing)"
            )
        # a step shorter than the band can still round outside the window
        if k < 0 or k > n_tot_steps - 1:
            raise ValueError(
                f"time.release_dates[{i}] '{text}' (step {k}) is outside the "
                f"run window {t0_iso} .. {last_iso} (steps 0 .. {n_tot_steps - 1})"
            )
        prev_off = off
        prev_k = k
        steps.append(k)

    return np.asarray(steps, dtype=np.float64) * abs_dt


def release_schedule_rows(
    *,
    n_pulses: int,
    pulse_interval: float,
    release_offsets: Optional[np.ndarray],
    dt: float,
    max_age_steps: Optional[int],
) -> List[Tuple[int, float, int, Optional[int]]]:
    """Build per-pulse schedule summary rows.

    Each tuple is ``(pulse, offset_s, release_step, last_step_of_motion)``,
    where ``last_step_of_motion`` is ``release_step + max_age_steps - 1`` when
    ``max_age_steps`` is set and ``None`` otherwise.
    """
    n_p = int(n_pulses)
    abs_dt = abs(float(dt))
    if not math.isfinite(abs_dt) or abs_dt <= 0.0:
        raise ValueError(
            f"release_schedule_rows needs a finite non-zero dt, got {dt!r}"
        )
    if release_offsets is not None:
        offs = np.asarray(release_offsets, dtype=np.float64)
        if offs.ndim != 1 or offs.shape[0] != n_p:
            raise ValueError(
                f"release_offsets length {offs.shape} does not match "
                f"n_pulses={n_p}"
            )
    else:
        offs = np.arange(n_p, dtype=np.float64) * float(pulse_interval)
    n_max = None if max_age_steps is None else int(max_age_steps)
    rows: List[Tuple[int, float, int, Optional[int]]] = []
    for p in range(n_p):
        off_s = float(offs[p])
        r_step = int(np.rint(off_s / abs_dt))
        last = None if n_max is None else r_step + n_max - 1
        rows.append((p, off_s, r_step, last))
    return rows


def build_release_state(lon, lat, z=None, release_sec=None, *,
                        n_pulses: int = 1, pulse_interval: float = 0.0,
                        dt: float, start_step_i: int = 0,
                        release_offsets: Optional[Sequence[float]] = None) -> ParticleState:
    """Build a :class:`ParticleState` with per-particle delayed-release steps.

    Seeds ``(lon, lat, z, release_sec)`` — ``release_sec`` an offset in seconds
    from the run start (default 0) — are replicated ``n_pulses`` times; pulse
    ``p`` (0-based) adds ``release_offsets[p]`` (when given) or
    ``p * pulse_interval`` seconds to each seed's base release.
    ``release_step = round(total_sec / dt)``.  Particles whose
    ``release_step <= start_step_i`` start ``ALIVE``; the rest start
    ``NOT_RELEASED``.  Total particles ``= n_pulses * len(lon)``.

    When the schedule is trivial (all pulse offsets 0 and all ``release_sec ==
    0``) a plain :func:`make_state` is returned (``release_step=None``, all
    ``ALIVE``) so the no-feature path is byte-identical.

    Note
    ----
    A delayed particle, *after* it activates, follows the same trajectory as a
    normally-seeded particle ONLY in a deterministic flow.  With stochastic
    diffusion the counter-RNG keys on the GLOBAL step index, so a particle
    released at step ``K`` draws its kicks at steps ``K, K+1, …`` (not ``0,
    1, …``) — its stochastic path differs from a step-0 particle's, by design
    (and is itself reproducible / restart-safe).
    """
    lon = np.asarray(lon, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    S = lon.shape[0]
    z = np.zeros(S, dtype=np.float64) if z is None else np.asarray(z, dtype=np.float64)
    release_sec = (np.zeros(S, dtype=np.float64) if release_sec is None
                   else np.asarray(release_sec, dtype=np.float64))
    if release_sec.shape[0] != S:
        raise ValueError(
            f"release_sec length {release_sec.shape[0]} != number of seeds {S}")
    if not np.all(np.isfinite(release_sec)):
        # A non-finite release would otherwise slip the trivial all-ALIVE path
        # (NaN > 0 is False) or cast to a bogus int32 step (inf -> INT32_MIN ->
        # immediate activation).
        raise ValueError("release_sec must be finite")
    if np.any(release_sec < 0.0):
        raise ValueError("release_sec must be >= 0 (offset from run start)")

    n_pulses = int(n_pulses)
    if n_pulses < 1:
        raise ValueError(f"n_pulses must be >= 1, got {n_pulses}")
    pulse_interval = float(pulse_interval)
    if not np.isfinite(pulse_interval):
        raise ValueError("pulse_interval must be finite")
    offs = None
    if release_offsets is not None:
        offs = np.asarray(release_offsets, dtype=np.float64)
        if offs.ndim != 1 or offs.shape[0] != n_pulses:
            raise ValueError(
                f"release_offsets length {offs.shape} must equal n_pulses={n_pulses}")
        if pulse_interval != 0.0:
            raise ValueError(
                "pulse_interval must be 0 when release_offsets is provided "
                f"(got {pulse_interval!r})")
        if not np.all(np.isfinite(offs)):
            raise ValueError("release_offsets must be finite")
        if np.any(offs < 0.0):
            raise ValueError("release_offsets must be >= 0 (offset from run start)")
    elif n_pulses > 1 and not (pulse_interval > 0.0):
        raise ValueError(
            "pulse_interval must be > 0 when n_pulses > 1 (else every pulse "
            "would release at the same time)")
    if dt is None or not (float(dt) > 0.0):
        raise ValueError("build_release_state needs a positive dt")
    dt = float(dt)

    # Trivial schedule -> identical to a normal seed load (byte-identity).
    if (n_pulses == 1 and not np.any(release_sec > 0.0)
            and (offs is None or not np.any(offs > 0.0))):
        return make_state(lon, lat, z)

    lon_a = np.tile(lon, n_pulses)
    lat_a = np.tile(lat, n_pulses)
    z_a = np.tile(z, n_pulses)
    if offs is not None:
        pulse_offset = np.repeat(offs, S)
    else:
        pulse_offset = (np.repeat(np.arange(n_pulses, dtype=np.float64), S)
                        * pulse_interval)
    total_sec = np.tile(release_sec, n_pulses) + pulse_offset

    steps_float = total_sec / dt
    # Guard the int32 cast: a release offset beyond ~2.1e9 steps (absurd, but a
    # huge release_sec / tiny dt could reach it) would silently wrap negative.
    if np.any(np.abs(steps_float) >= np.iinfo(np.int32).max):
        raise ValueError(
            "release time / dt exceeds the int32 step range; reduce release_sec "
            "or increase dt")
    release_step = np.rint(steps_float).astype(np.int32)
    if np.any(np.abs(steps_float - release_step) > 1e-6):
        warnings.warn(
            "delayed release: some release times are not a whole multiple of "
            "dt; rounded to the nearest step.", RuntimeWarning, stacklevel=2)

    st = make_state(lon_a, lat_a, z_a)
    status = st.status.copy()
    status[release_step > int(start_step_i)] = ParticleStatus.NOT_RELEASED
    return st.replace(status=status, release_step=release_step)


def activate_released(state: ParticleState, global_step_i: int) -> ParticleState:
    """Flip ``NOT_RELEASED → ALIVE`` where ``global_step_i >= release_step``.

    Returns the SAME object when nothing activates (or ``release_step`` is
    ``None``), so the steady path is allocation-free / byte-identical.
    ``nearest_node`` is left as-is — the next integrator step fills it for the
    newly-alive particles via its alive-only nearest-node search.
    """
    rs = state.release_step
    if rs is None:
        return state
    to_activate = ((state.status == ParticleStatus.NOT_RELEASED)
                   & (int(global_step_i) >= rs))
    if not np.any(to_activate):
        return state
    status = state.status.copy()
    status[to_activate] = ParticleStatus.ALIVE
    return state.replace(status=status)


def mask_dormant_for_record(
    state: ParticleState,
    sampled: Optional[dict] = None,
    *,
    hidden: Optional[np.ndarray] = None,
    fills: Optional[Mapping[str, int]] = None,
) -> Tuple[ParticleState, Optional[dict]]:
    """NaN-mask dormant (``NOT_RELEASED``) and ``hidden`` rows for OUTPUT only.

    Returns ``(rec_state, sampled)`` — a COPY of ``state`` with ``lon/lat/z``
    (and ``u/v/w`` when present) set to NaN where ``status == NOT_RELEASED``
    or ``hidden`` is True, plus a copy of the ``sampled`` dict with the same
    rows NaN'd (a key of ``fills``, an integer record property, keeps its
    dtype and gets its fill value ``fills[key]`` instead).  Returns the SAME objects when there are no dormant or hidden
    particles (byte-identical default path).  The original state's coords are
    left intact — the NaN is output-only.  ``status`` is left untouched.
    """
    dormant = state.status == ParticleStatus.NOT_RELEASED
    if hidden is not None:
        dormant = dormant | np.asarray(hidden, dtype=bool)
    if not np.any(dormant):
        return state, sampled

    def _nan(a):
        if a is None:
            return None
        b = a.astype(np.float64, copy=True)
        b[dormant] = np.nan
        return b

    rec = state.replace(
        lon=_nan(state.lon), lat=_nan(state.lat), z=_nan(state.z),
        u=_nan(state.u), v=_nan(state.v), w=_nan(state.w),
    )
    out_sampled = sampled
    if sampled:
        out_sampled = {}
        for k, v in sampled.items():
            if fills and k in fills:
                vv = np.array(v, copy=True)
                vv[dormant] = fills[k]
            else:
                vv = np.asarray(v, dtype=np.float64).copy()
                vv[dormant] = np.nan
            out_sampled[k] = vv
    return rec, out_sampled


def mask_inactive_velocity(state: ParticleState,
                           prev_status) -> ParticleState:
    """NaN-mask ``u/v/w`` for OUTPUT where the particle did not move with
    them through the whole step.

    ``prev_status`` is the status after the release activation and before
    the step; ``state.status`` is the status after the step and the
    beaching hook.  ``u`` and ``v`` are defined only where both are in the
    mobile set (``MOBILE_STATUSES``: ``ALIVE`` or ``SURFACED``), ``w`` only
    where both are in the column set (``COLUMN_STATUSES``: ``ALIVE``; a
    SURFACED particle stays on ``z = 0``).  So the record in which a
    particle dies or strands, every later record of a dead, stranded,
    settled, retired or dormant particle, and a particle resuspended during
    this step (the kernels skipped it and wrote 0) get NaN in all three;
    a record of a SURFACED particle, and the one in which it becomes or
    stops being SURFACED, get NaN in ``w`` only (output format 2).  Each
    mask counts only when its arrays are there (``w`` is None in 2-D).
    Returns the SAME object when nothing is masked, and passes an array
    whose mask is not applied on as the same array; the input arrays are
    never modified.
    """
    if state.u is None and state.v is None and state.w is None:
        return state
    st, pv = state.status, np.asarray(prev_status)
    bad_uv = ~(in_set(st, MOBILE_STATUSES) & in_set(pv, MOBILE_STATUSES))
    bad_w = (st != ParticleStatus.ALIVE) | (pv != ParticleStatus.ALIVE)   # the column set
    mask_uv = (state.u is not None or state.v is not None) and bool(bad_uv.any())
    mask_w = state.w is not None and bool(bad_w.any())
    if not (mask_uv or mask_w):
        return state

    def _nan(a, mask):
        if a is None:
            return None
        b = np.array(a, dtype=np.float64, copy=True)
        b[mask] = np.nan
        return b

    return state.replace(
        u=_nan(state.u, bad_uv) if mask_uv else state.u,
        v=_nan(state.v, bad_uv) if mask_uv else state.v,
        w=_nan(state.w, bad_w) if mask_w else state.w)


#: header that ``utils/split_seeds.py`` writes into every shard seed file
PARTICLE_OFFSET_TAG = "kelp particle_offset"


#: largest offset the uint64 random keys accept without wrapping (signed range)
PARTICLE_OFFSET_MAX = 2 ** 63 - 1


def check_particle_offset(value) -> int:
    """``value`` as an int in ``[0, 2**63)`` (an integer type or an integer
    string), else ``ValueError`` — the one rule for ``data.particle_offset``,
    the seed header and the ``particle_offset=`` keyword of the entry points."""
    import numbers
    bad = ValueError(f"particle_offset must be an integer in [0, 2**63), got {value!r}")
    if isinstance(value, (bool, np.bool_)):
        raise bad
    if isinstance(value, str):
        try:
            value = int(value.strip())
        except ValueError:
            raise bad from None
    if not isinstance(value, numbers.Integral):
        raise bad
    value = int(value)
    if not 0 <= value <= PARTICLE_OFFSET_MAX:
        raise bad
    return value


def _header_tokens(line: str):
    """The tokens of a header line candidate, or None.

    A comment that mentions ``particle_offset`` or ``particle-offset`` (any
    case) is a header candidate and must read exactly
    ``# kelp particle_offset N`` with N plain ASCII digits (anything after a
    further ``#`` is a comment); a near miss is refused rather than read as 0.
    ``kelp particle offset ...`` (spaces) is a candidate too; other prose such
    as "particle offset from the coast" is not.
    """
    body = line.strip().lstrip("#").split("#", 1)[0]
    if not (re.search(r"particle[_-]offset", body, re.IGNORECASE)
            or re.match(r"\s*kelp\s+particle\s+offset", body, re.IGNORECASE)):
        return None
    return body.split()


def read_particle_offset(path) -> Optional[int]:
    """The ``# kelp particle_offset N`` header of a seed file, or ``None``.

    ``utils/split_seeds.py`` writes it as the first line of every shard: the
    global index of the shard's first particle in the full release, so the
    shard's random draws are keyed like the unsharded run's.  Only the comment
    block before the first data row is searched.  Any comment there that
    mentions ``particle_offset`` must read exactly ``# kelp particle_offset N``
    (N plain digits, below 2**63; ``kelp`` in any case): a near miss such as
    ``particle_offset: 5`` or prose about it is refused, never read as 0. Two
    headers are refused.
    """
    found = None
    with open(path, encoding="utf-8-sig") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            if not s.startswith("#"):
                break                       # the header precedes the data
            body = _header_tokens(s)
            if body is None:
                continue
            if (len(body) != 3 or body[0].lower() != "kelp"
                    or body[1] != "particle_offset"
                    or not (body[2].isascii() and body[2].isdigit())):
                raise ValueError(
                    f"seed file {path!r}: malformed header {s!r} (expected "
                    f"'# {PARTICLE_OFFSET_TAG} N')")
            try:
                off = check_particle_offset(body[2])
            except ValueError:
                raise ValueError(
                    f"seed file {path!r}: malformed header {s!r}") from None
            if found is not None:
                raise ValueError(
                    f"seed file {path!r}: two '{PARTICLE_OFFSET_TAG}' headers")
            found = off
    return found


def resolve_particle_offset(
    inicloud: Optional[str],
    cfg_offset: Optional[int],
    *,
    n_pulses: int,
) -> int:
    """Resolve the run's ``particle_offset`` from ``data.particle_offset`` and
    the seed file's ``# kelp particle_offset N`` header.

    When both are present they must agree.  Any shard header or configured
    ``data.particle_offset`` (including 0) is refused when ``n_pulses > 1``:
    a pulsed release replicates the seed set, so a shard's particles are not
    a contiguous block of the full release.  When ``inicloud`` is empty,
    ``None``, or not an existing file, no header is read.
    """
    header = (read_particle_offset(inicloud)
              if inicloud and os.path.isfile(inicloud) else None)
    cfg_off = None if cfg_offset is None else check_particle_offset(cfg_offset)
    if cfg_off is not None and header is not None and cfg_off != header:
        raise ValueError(
            f"data.particle_offset = {cfg_off} disagrees with the seed file's "
            f"'# kelp particle_offset {header}' header "
            f"({inicloud}); drop one of them")
    offset = int(cfg_off if cfg_off is not None else (header or 0))
    if (header is not None or cfg_off is not None) and int(n_pulses) > 1:
        raise ValueError(
            "a pulsed release (time.n_pulses > 1 or time.release_dates with "
            "more than one date) cannot be sharded: the release replicates "
            "the seed set, so a shard's particles are not a block of the full "
            "release (data.particle_offset / the shard header). Run the "
            "pulsed release unsharded.")
    return offset


def _not_a_table(path, exc: Exception) -> ValueError:
    """What is wrong with a seed file NumPy cannot read as a table of numbers: its first line
    that is not numbers, with the way out for a header line and for commas."""
    def number(token):
        try:
            float(token)
        except ValueError:
            return False
        return True

    with open(path, encoding="utf-8-sig") as fh:
        rows = [(n, text.split("#", 1)[0].strip()) for n, text in enumerate(fh, start=1)]
    rows = [(n, text) for n, text in rows if text]
    bad = next(((n, text) for n, text in rows if not all(map(number, text.split()))), None)
    if bad is None:
        return ValueError(f"seed file {path!r}: {exc}")
    n, text = bad
    shown = text if len(text) <= 60 else text[:57] + "..."
    out = f"seed file {path!r}: line {n} holds text where numbers are expected ({shown!r})"
    if n == rows[0][0] and not any(map(number, text.replace(",", " ").split())):
        out += ": remove the header line or start it with #"
    if any("," in t for _n, t in rows):
        out += "; the columns are separated by blanks, not by commas"
    return ValueError(out)


def read_seeds_with_release(path: str):
    """Read a seed file ``lon lat [depth] [release_sec]`` (``#`` comments).

    Returns ``(lon, lat, z, release_sec)`` as float64 arrays; ``z`` is zeros and
    ``release_sec`` is zeros when their columns are absent.  This is the
    delayed-release-aware companion to :meth:`ParticleState.load` (which reads
    only ``lon lat [depth]``).  A line that is not numbers (a header without
    ``#``, commas between the columns) is refused with the file and the line
    named.
    """
    try:
        data = np.loadtxt(path, comments="#", dtype=np.float64)
    except ValueError as exc:
        raise _not_a_table(path, exc) from None
    if data.ndim == 1:
        data = data.reshape(1, -1)
    if data.shape[1] < 2:
        raise ValueError(
            f"seed file {path!r} needs at least lon, lat columns")
    lon = data[:, 0]
    lat = data[:, 1]
    n = lon.shape[0]
    z = data[:, 2] if data.shape[1] >= 3 else np.zeros(n, dtype=np.float64)
    release_sec = (data[:, 3] if data.shape[1] >= 4
                   else np.zeros(n, dtype=np.float64))
    return lon, lat, z, release_sec


def _seed_weight(path: str, n: int, token: str) -> float:
    """The weight ``token`` of line ``n``, refused when not a finite number."""
    try:
        w = float(token)
    except ValueError:
        raise ValueError(
            f"seed file {path!r}: line {n}: the weight {token!r} is not a "
            "number; valid: a finite number in the fifth column") from None
    if not np.isfinite(w):
        raise ValueError(
            f"seed file {path!r}: line {n}: the weight {token!r} is not finite; "
            "valid: a finite number in the fifth column")
    return w


def read_seed_weights(path: str) -> np.ndarray:
    """Read the particle weights of a seed file: the fifth column of every row.

    The weight is the fifth whitespace-separated field of each data row
    (``lon lat depth release_sec weight``; depth and release_sec must then be
    written, 0 allowed).  ``#`` starts a comment, on its own line or after the
    fields; blank lines are skipped, so the rows are those of
    :func:`read_seeds_with_release`, which ignores the fifth column.  Used when
    ``statistics.weights`` is set; further columns are ignored.

    Parameters
    ----------
    path : str
        The seed file.

    Returns
    -------
    numpy.ndarray
        float64, one weight per data row, in the file's order.

    Raises
    ------
    ValueError
        For the first row with fewer than five fields, and for a weight that is
        not a finite number; the message names the line of the file (1-based,
        comment lines counted).
    """
    out = []
    with open(path, encoding="utf-8-sig") as fh:
        for n, line in enumerate(fh, start=1):
            fields = line.split("#", 1)[0].split()
            if not fields:
                continue
            if len(fields) < 5:
                raise ValueError(
                    f"seed file {path!r}: line {n} has no fifth column (the weight); "
                    "statistics.weights needs 'lon lat depth release_sec weight' on every "
                    "row (depth and release_sec may be 0)")
            out.append(_seed_weight(path, n, fields[4]))
    return np.asarray(out, dtype=np.float64)


def read_seed_weights_optional(path: str) -> Optional[np.ndarray]:
    """The weight column of a seed file, or None when the file has none.

    The rows, the comment rules and the checks of a value are those of
    :func:`read_seed_weights`; the column is there when every data row has at
    least five fields.  Used for a particle property that starts from the
    weights (``PropertySpec.initial_from``), where the column is optional.

    Parameters
    ----------
    path : str
        The seed file.

    Returns
    -------
    numpy.ndarray or None
        float64, one weight per data row, in the file's order; None when no
        data row has a fifth field.

    Raises
    ------
    ValueError
        When some rows have a fifth field and others not (the first line of
        each kind is named; 1-based, comment lines counted), and for a weight
        that is not a finite number.
    """
    out = []
    first_with = first_without = None
    with open(path, encoding="utf-8-sig") as fh:
        for n, line in enumerate(fh, start=1):
            fields = line.split("#", 1)[0].split()
            if not fields:
                continue
            if len(fields) < 5:
                first_without = first_without or n
            else:
                first_with = first_with or n
            if first_with and first_without:
                raise ValueError(
                    f"seed file {path!r}: line {first_without} has no fifth column while line "
                    f"{first_with} has one; valid: a weight on every row or on none")
            if first_with:
                out.append(_seed_weight(path, n, fields[4]))
    return np.asarray(out, dtype=np.float64) if first_with else None


def read_seed_column(path: str, k: int) -> np.ndarray:
    """Read column ``k`` (1-based) of every data row of a seed file.

    The rows and the comment rules are those of :func:`read_seed_weights`:
    ``#`` starts a comment, on its own line or after the fields, blank lines
    are skipped.  Used by physics modules whose kernels read
    ``seed_column_<k>``; a pulsed release tiles the result like the weights.

    Parameters
    ----------
    path : str
        The seed file.
    k : int
        The column, counted from 1 (``lon`` is column 1).

    Returns
    -------
    numpy.ndarray
        float64, one value per data row, in the file's order.

    Raises
    ------
    ValueError
        For ``k`` not an integer >= 1; for the first row with fewer than
        ``k`` fields, and for a value that is not a finite number; the
        message names the file, the line of the file (1-based, comment lines
        counted) and the column.
    """
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError(f"seed file {path!r}: column {k!r}; valid: an integer >= 1")
    k = int(k)
    out = []
    with open(path, encoding="utf-8-sig") as fh:
        for n, line in enumerate(fh, start=1):
            fields = line.split("#", 1)[0].split()
            if not fields:
                continue
            if len(fields) < k:
                raise ValueError(
                    f"seed file {path!r}: line {n} has {len(fields)} columns, no column {k}; "
                    f"valid: at least {k} columns on every row")
            token = fields[k - 1]
            try:
                value = float(token)
            except ValueError:
                raise ValueError(
                    f"seed file {path!r}: line {n}: column {k}: {token!r} is not a number; "
                    f"valid: a finite number in column {k}") from None
            if not np.isfinite(value):
                raise ValueError(
                    f"seed file {path!r}: line {n}: column {k}: {token!r} is not finite; "
                    f"valid: a finite number in column {k}")
            out.append(value)
    return np.asarray(out, dtype=np.float64)


#: upper exclusive limit for exact integer representation in float64 (2**53)
_PAIR_ID_LIMIT = float(1 << 53)


def read_seed_pairs(path: str) -> np.ndarray:
    """Read the cluster identifiers of a seed file: the sixth column of every row.

    The cluster id is the sixth whitespace-separated field of each data row
    (``lon lat depth release_sec weight cluster``; depth, release_sec and weight
    must be written, 0 allowed).  ``#`` starts a comment, on its own line or
    after the fields; blank lines are skipped, matching
    :func:`read_seeds_with_release` and :func:`read_seed_weights`.  The fifth
    field must parse as a float (ignored when weights are not configured); the
    sixth must parse as a finite whole number in ``[0, 2**53)`` (so ``3`` and
    ``3.0000000`` both give ``3``).  Further columns are ignored.

    Parameters
    ----------
    path : str
        The seed file.

    Returns
    -------
    numpy.ndarray
        int64, one cluster id per data row, in the file's order.

    Raises
    ------
    ValueError
        For the first row with fewer than six fields, a non-numeric fifth
        field, or a sixth field that is not a finite whole number in
        ``[0, 2**53)``; the message names the file and 1-based line (comment
        lines counted).
    """
    out = []
    with open(path, encoding="utf-8-sig") as fh:
        for n, line in enumerate(fh, start=1):
            fields = line.split("#", 1)[0].split()
            if not fields:
                continue
            if len(fields) < 6:
                raise ValueError(
                    f"seed file {path!r}: line {n} has no sixth column (the cluster id); "
                    "statistics.pairs needs 'lon lat depth release_sec weight cluster' on "
                    "every row (depth, release_sec and weight may be 0)")
            try:
                float(fields[4])
            except ValueError:
                raise ValueError(
                    f"seed file {path!r}: line {n}: the fifth column {fields[4]!r} is not "
                    "a number; valid: a number in the fifth column") from None
            try:
                v = float(fields[5])
            except ValueError:
                raise ValueError(
                    f"seed file {path!r}: line {n}: the cluster id {fields[5]!r} is not a "
                    "number; valid: a whole number >= 0 and < 2**53 in the sixth column"
                ) from None
            if not (math.isfinite(v) and v.is_integer() and 0.0 <= v < _PAIR_ID_LIMIT):
                raise ValueError(
                    f"seed file {path!r}: line {n}: the cluster id {fields[5]!r} is "
                    "invalid; valid: a whole number >= 0 and < 2**53 in the sixth column")
            out.append(int(v))
    return np.asarray(out, dtype=np.int64)


__all__ = [
    "STEP_GRID_REL_BAND",
    "parse_iso_date",
    "resolve_max_age_steps",
    "expire_aged",
    "expired_hidden",
    "release_clock_origin",
    "release_date_offsets",
    "release_schedule_rows",
    "build_release_state",
    "activate_released",
    "mask_dormant_for_record",
    "read_seeds_with_release",
    "read_seed_weights",
    "read_seed_weights_optional",
    "read_seed_column",
    "read_seed_pairs",
    "read_particle_offset",
    "resolve_particle_offset",
    "check_particle_offset",
    "PARTICLE_OFFSET_TAG",
]
