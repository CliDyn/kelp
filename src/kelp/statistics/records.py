"""Set-level per-particle records stored in the ``_set`` table.

:class:`SetRecords` tracks the standing end record of each particle when
``statistics.end_record: true`` is configured: the step end of the standing
outcome (``end_n``, int64, ``-1`` while ALIVE or not released), the outcome
code (``end_status``, int8: ``0`` none, ``1`` beached, ``2`` outside, and
``3`` expired in a run with ``time.max_age_days``; :data:`END_STATUS`,
:data:`END_STATUS_EXPIRY`), the failure reason (``end_reason``, int8, only when the
run tracks failure reasons), the geographic position (``end_lon``, ``end_lat``,
``end_z``, float64, ``NaN`` when none) and the number of resuspensions
(``resuspensions``, int32).

:data:`SET_STEP_RULES` declares the jobs-merge rebase rule of the step columns
that belong to the ``_set`` table (``end_n`` and ``release_n``: rebased where
``>= 0``).  This module is import-light (NumPy and core particle status codes
only).
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from ..core.particles import ParticleStatus
from .base import RunContext, StateArray, StepView

__all__ = ["END_STATUS", "END_STATUS_EXPIRY", "SET_STEP_RULES", "SetRecords",
           "release_columns"]

_ALIVE = int(ParticleStatus.ALIVE)
_BEACHED = int(ParticleStatus.BEACHED)
_OUTSIDE = int(ParticleStatus.OUTSIDE)
_EXPIRED = int(ParticleStatus.EXPIRED)

#: Labels of the ``end_status`` codes 0, 1, 2.
END_STATUS: Tuple[str, ...] = ("none", "beached", "outside")
#: Labels of the ``end_status`` codes 0 ... 3 of a run with ``time.max_age_days``.
END_STATUS_EXPIRY: Tuple[str, ...] = END_STATUS + ("expired",)

#: Step columns of ``tables/_set`` and their jobs-merge rebase rule.
SET_STEP_RULES: Dict[str, str] = {"end_n": "nonneg", "release_n": "nonneg"}

_COLUMNS: Tuple[Tuple[str, object, object], ...] = (
    ("end_n", np.int64, -1),
    ("end_status", np.int8, 0),
    ("end_reason", np.int8, 0),
    ("end_lon", np.float64, np.nan),
    ("end_lat", np.float64, np.nan),
    ("end_z", np.float64, np.nan),
    ("resuspensions", np.int32, 0),
)


class SetRecords:
    """Set-level per-particle end record (``statistics.end_record``).

    Updated once per executed step from the pre-step and post-hook states:

    - a particle whose pre-step status at its release step ``g == r`` is
      ``BEACHED`` or ``OUTSIDE`` records ``end_n = r``, ``end_status = 1``
      or ``2``, ``end_reason = 0`` (when tracked) and its pre-step geographic
      position;
    - ``ALIVE -> BEACHED`` or ``ALIVE -> OUTSIDE`` records ``end_n = g + 1``,
      ``end_status = 1`` or ``2``, ``end_reason = reason1`` (when tracked)
      and the post-hook geographic position;
    - ``BEACHED -> ALIVE`` clears ``end_n`` to ``-1``, ``end_status`` and
      ``end_reason`` to ``0``, the positions to ``NaN`` and increments
      ``resuspensions`` by 1;
    - ``ALIVE -> EXPIRED`` or ``BEACHED -> EXPIRED`` (a run with
      ``time.max_age_days``) records ``end_n = g + 1``, ``end_status = 3``,
      ``end_reason = reason1`` (when tracked) and the post-hook geographic
      position; it replaces the beached end of a BEACHED particle.

    Parameters
    ----------
    expiry : bool
        True in a run with ``time.max_age_days``: :attr:`end_status_codes`
        is :data:`END_STATUS_EXPIRY`, else :data:`END_STATUS`.  The update
        rule is the same either way (status 5 occurs only with the key).
    """

    def __init__(self, *, expiry: bool = False) -> None:
        self.expiry: bool = bool(expiry)
        self._started: bool = False
        self._track_reason: bool = False
        self._end_n: Optional[np.ndarray] = None
        self._end_status: Optional[np.ndarray] = None
        self._end_reason: Optional[np.ndarray] = None
        self._end_lon: Optional[np.ndarray] = None
        self._end_lat: Optional[np.ndarray] = None
        self._end_z: Optional[np.ndarray] = None
        self._resuspensions: Optional[np.ndarray] = None

    @property
    def end_status_codes(self) -> Tuple[str, ...]:
        """Labels of the ``end_status`` codes (attribute ``end_status_codes``)."""
        return END_STATUS_EXPIRY if self.expiry else END_STATUS

    def state_bytes(self, n_particles: int, track_reason: bool) -> int:
        """Bytes of per-particle end-record state (38 B with reason, 37 B without)."""
        return int(n_particles) * (38 if track_reason else 37)

    @staticmethod
    def _active_columns(track_reason: bool) -> Tuple[Tuple[str, object, object], ...]:
        if track_reason:
            return _COLUMNS
        return tuple(c for c in _COLUMNS if c[0] != "end_reason")

    def start(self, ctx: RunContext, state_in: Optional[Dict[str, np.ndarray]]) -> None:
        """Allocate fresh end-record arrays or restore them from ``state_in``.

        Parameters
        ----------
        ctx : RunContext
            Working context of the call (particle count and ``track_reason``).
        state_in : dict of str to numpy.ndarray, optional
            The ``_set`` group of a statistics restart payload on a resumed
            call; ``None`` on a fresh call.

        Raises
        ------
        ValueError
            A resumed call whose ``state_in`` lacks a required end-record
            array or carries an array of the wrong shape.
        """
        n = int(ctx.n_particles)
        track_reason = bool(ctx.track_reason)
        cols: Dict[str, np.ndarray] = {}
        for name, dtype, fill in self._active_columns(track_reason):
            if state_in is None:
                cols[name] = np.full(n, fill, dtype=dtype)
                continue
            if name not in state_in:
                raise ValueError(
                    f"statistics: the restart has no array '_set/{name}', which "
                    "statistics.end_record needs; valid: the statistics restart of the "
                    "interrupted run")
            arr = np.asarray(state_in[name])
            if arr.shape != (n,):
                raise ValueError(
                    f"statistics: the restart array '_set/{name}' has the shape {arr.shape}; "
                    f"valid: ({n},) (the call's particles)")
            cols[name] = np.array(arr, dtype=dtype, order="C", copy=True)
        self._track_reason = track_reason
        self._end_n = cols["end_n"]
        self._end_status = cols["end_status"]
        self._end_reason = cols.get("end_reason")
        self._end_lon = cols["end_lon"]
        self._end_lat = cols["end_lat"]
        self._end_z = cols["end_z"]
        self._resuspensions = cols["resuspensions"]
        self._started = True

    def update(self, view: StepView) -> None:
        """Update the end record from one executed step."""
        g = int(view.g)
        r = view.ctx.release_step
        s0, s1 = view.status0, view.status1

        rna = (g == r) & ((s0 == _BEACHED) | (s0 == _OUTSIDE))
        if rna.any():
            idx = np.flatnonzero(rna)
            self._end_n[idx] = r[idx]
            self._end_status[idx] = np.where(s0[idx] == _BEACHED, 1, 2).astype(np.int8)
            if self._track_reason:
                self._end_reason[idx] = 0
            self._end_lon[idx] = view.lon0[idx]
            self._end_lat[idx] = view.lat0[idx]
            self._end_z[idx] = view.z0[idx]

        changed = np.flatnonzero(s0 != s1)
        if changed.size == 0:
            return
        a, b = s0[changed], s1[changed]

        to_beached = (a == _ALIVE) & (b == _BEACHED)
        to_outside = (a == _ALIVE) & (b == _OUTSIDE)
        ended = to_beached | to_outside
        if ended.any():
            sel = changed[ended]
            self._end_n[sel] = g + 1
            self._end_status[sel] = np.where(to_beached[ended], 1, 2).astype(np.int8)
            if self._track_reason:
                self._end_reason[sel] = view.reason1[sel].astype(np.int8, copy=False)
            self._end_lon[sel] = view.lon1[sel]
            self._end_lat[sel] = view.lat1[sel]
            self._end_z[sel] = view.z1[sel]

        to_expired = ((a == _ALIVE) | (a == _BEACHED)) & (b == _EXPIRED)
        if to_expired.any():
            sel = changed[to_expired]
            self._end_n[sel] = g + 1
            self._end_status[sel] = 3
            if self._track_reason:
                self._end_reason[sel] = view.reason1[sel].astype(np.int8, copy=False)
            self._end_lon[sel] = view.lon1[sel]
            self._end_lat[sel] = view.lat1[sel]
            self._end_z[sel] = view.z1[sel]

        resusp = (a == _BEACHED) & (b == _ALIVE)
        if resusp.any():
            sel = changed[resusp]
            self._end_n[sel] = -1
            self._end_status[sel] = 0
            if self._track_reason:
                self._end_reason[sel] = 0
            self._end_lon[sel] = np.nan
            self._end_lat[sel] = np.nan
            self._end_z[sel] = np.nan
            self._resuspensions[sel] += 1

    def arrays(self) -> Dict[str, StateArray]:
        """Return copies of the end-record columns for ``tables/_set`` and restarts."""
        if not self._started:
            raise RuntimeError("statistics: SetRecords.arrays() before start()")
        out: Dict[str, StateArray] = {
            "end_n": StateArray(self._end_n.copy(), ("particle",)),
            "end_status": StateArray(self._end_status.copy(), ("particle",)),
        }
        if self._track_reason:
            out["end_reason"] = StateArray(self._end_reason.copy(), ("particle",))
        out["end_lon"] = StateArray(self._end_lon.copy(), ("particle",))
        out["end_lat"] = StateArray(self._end_lat.copy(), ("particle",))
        out["end_z"] = StateArray(self._end_z.copy(), ("particle",))
        out["resuspensions"] = StateArray(self._resuspensions.copy(), ("particle",))
        return out


def release_columns(ctx: RunContext) -> Dict[str, StateArray]:
    """Per-particle release columns for ``tables/_set`` from ``ctx``.

    Returns copies of ``release_lon``, ``release_lat``, ``release_z``
    (float64, geographic; ``release_z`` is included in 2-D runs as the
    seed's value) and ``release_n`` (int64, ``ctx.release_step``), each
    along the ``("particle",)`` dimension.  These columns are derived from
    the run context on every leg and are not stored in the statistics
    restart.

    Parameters
    ----------
    ctx : RunContext
        Working context with ``release_lon``, ``release_lat`` and
        ``release_z`` populated.

    Returns
    -------
    dict of str to StateArray
        ``{"release_lon", "release_lat", "release_z", "release_n"}``.

    Raises
    ------
    RuntimeError
        ``ctx.release_lon``, ``ctx.release_lat`` or ``ctx.release_z`` is
        missing.
    """
    if ctx.release_lon is None or ctx.release_lat is None or ctx.release_z is None:
        raise RuntimeError(
            "statistics: release_columns() requires RunContext.release_lon/release_lat/release_z"
        )
    return {
        "release_lon": StateArray(np.array(ctx.release_lon, dtype=np.float64, copy=True),
                                  ("particle",)),
        "release_lat": StateArray(np.array(ctx.release_lat, dtype=np.float64, copy=True),
                                  ("particle",)),
        "release_z": StateArray(np.array(ctx.release_z, dtype=np.float64, copy=True),
                                ("particle",)),
        "release_n": StateArray(np.array(ctx.release_step, dtype=np.int64, copy=True),
                                ("particle",)),
    }
