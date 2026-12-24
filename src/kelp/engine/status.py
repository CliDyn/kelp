"""Status and reason codes a run declares.

A run writes only the codes it declares.  In this version the declared
statuses are ``ALIVE``, ``BEACHED``, ``OUTSIDE`` and ``NOT_RELEASED``, plus
``EXPIRED`` with ``time.max_age_days``; the declared reasons are ``NONE``,
``INTERPOLATION_FAILED``, ``OUT_OF_BOUNDS``, ``SURFACE_HIT`` and
``BOTTOM_HIT``.  The module status codes of :class:`~kelp.core.particles.ParticleStatus`
(6-8) are declared only by a run whose modules state a boundary outcome or a
proposal that produces them (:func:`kelp.engine.registry.resolve_modules`
passes them as extras); the module reason codes of
:class:`~kelp.core.particles.StatusReason` (5-12) are declared, in the same way,
only by a run whose modules propose them or give them as an initial state.  The
declared sets equal the flag tables the trajectory writer puts on the
``status`` and ``failure_reason`` variables, and the declared reasons are the
coordinate of the ``reason`` dim of a ``failures`` statistics item.

The resolver (:func:`resolve`, :func:`resolve_state`) settles every status
change after the start of the step, after release and expiry: the beaching
hook's outcome is its base, and each other source of a status change hands
it a :class:`StatusProposal`.  In a run with a running vertical column step
or ``post_step`` kernels, ``tracking.py`` passes the resulting proposals into
:func:`resolve_state`; in runs without proposals, the step loop calls it with
an empty sequence and gets the same state back.

This module imports only the standard library, numpy and
``kelp.core.particles``; never the tracking, writer or statistics modules.
"""
from __future__ import annotations

import numbers
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence, Tuple

import numpy as np

from ..core.particles import ParticleState, ParticleStatus, StatusReason

__all__ = ["DeclaredCodes", "declared_codes", "NO_CHANGE", "RANK", "IGNORE_PROPOSALS",
           "StatusProposal", "resolve", "resolve_state"]

#: The statuses every run declares.
_BASE_STATUSES: Tuple[int, ...] = (int(ParticleStatus.ALIVE), int(ParticleStatus.BEACHED),
                                   int(ParticleStatus.OUTSIDE),
                                   int(ParticleStatus.NOT_RELEASED))
#: The reasons every run declares.
_BASE_REASONS: Tuple[int, ...] = (int(StatusReason.NONE), int(StatusReason.INTERPOLATION_FAILED),
                                  int(StatusReason.OUT_OF_BOUNDS), int(StatusReason.SURFACE_HIT),
                                  int(StatusReason.BOTTOM_HIT))


@dataclass(frozen=True)
class DeclaredCodes:
    """The status and reason codes a run declares.

    Attributes
    ----------
    statuses : tuple of int
        Sorted, unique :class:`~kelp.core.particles.ParticleStatus` codes.
    reasons : tuple of int
        Sorted, unique :class:`~kelp.core.particles.StatusReason` codes.
    releases_settled : bool
        A module of the run lets a ``SETTLED`` particle move again (its
        optional method ``releases_settled``); False by default.
    """
    statuses: Tuple[int, ...]
    reasons: Tuple[int, ...]
    releases_settled: bool = False


def _checked(values: Iterable[int], enum, arg: str) -> Tuple[int, ...]:
    """Each value as an int, refused unless it is an integer member of ``enum``."""
    members = {int(m) for m in enum}
    out = []
    for v in values:
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, numbers.Integral):
            raise ValueError(f"declared_codes: {arg} must hold integer codes, got {v!r} "
                             f"(allowed: {sorted(members)})")
        if int(v) not in members:
            raise ValueError(f"declared_codes: {arg} holds {int(v)}, which is not a "
                             f"{enum.__name__} code (allowed: {sorted(members)})")
        out.append(int(v))
    return tuple(out)


def declared_codes(max_age: bool, extra_statuses: Iterable[int] = (),
                   extra_reasons: Iterable[int] = (),
                   releases_settled: bool = False) -> DeclaredCodes:
    """The status and reason codes a run declares.

    Parameters
    ----------
    max_age : bool
        Whether the run sets ``time.max_age_days`` (declares ``EXPIRED``).
    extra_statuses, extra_reasons : iterable of int
        Further codes to declare (the reserved codes of a physics module);
        each must be an integer member of ``ParticleStatus`` /
        ``StatusReason``.
    releases_settled : bool
        Carried into the result as it is.

    Returns
    -------
    DeclaredCodes
        The sorted, unique sets: statuses 1-4 (and 5 with ``max_age``),
        reasons 0-4, with the extras merged in.

    Raises
    ------
    ValueError
        An extra code is not an integer (a ``bool`` or a float is refused,
        not converted) or not a member of its enum; the message names the
        argument.
    """
    statuses = _BASE_STATUSES + ((int(ParticleStatus.EXPIRED),) if max_age else ())
    statuses += _checked(extra_statuses, ParticleStatus, "extra_statuses")
    reasons = _BASE_REASONS + _checked(extra_reasons, StatusReason, "extra_reasons")
    return DeclaredCodes(statuses=tuple(sorted(set(statuses))),
                         reasons=tuple(sorted(set(reasons))),
                         releases_settled=releases_settled)


# ---------------------------------------------------------------------------
# The status resolver
# ---------------------------------------------------------------------------

#: A proposal's status for a particle it requests nothing for.
NO_CHANGE = 0

#: The rank of each status a proposal may request; the highest rank wins.
#: ``NOT_RELEASED`` cannot be proposed: a slot becomes active only by its
#: release.
RANK = {
    int(ParticleStatus.OUTSIDE): 7,
    int(ParticleStatus.EXPIRED): 6,
    int(ParticleStatus.RETIRED): 5,
    int(ParticleStatus.BEACHED): 4,
    int(ParticleStatus.SETTLED): 3,
    int(ParticleStatus.SURFACED): 2,
    int(ParticleStatus.ALIVE): 1,
}

#: Particles with one of these statuses after the beaching hook ignore every
#: proposal (terminal and dormant particles).
IGNORE_PROPOSALS = frozenset({int(ParticleStatus.OUTSIDE), int(ParticleStatus.EXPIRED),
                              int(ParticleStatus.RETIRED), int(ParticleStatus.NOT_RELEASED)})

#: Status code -> rank (0 for ``NO_CHANGE`` and ``NOT_RELEASED``).
_RANK_OF = np.zeros(max(int(s) for s in ParticleStatus) + 1, dtype=np.int64)
for _s, _r in RANK.items():
    _RANK_OF[_s] = _r
#: Rank -> status code.
_STATUS_OF = np.zeros(max(RANK.values()) + 1, dtype=np.int64)
for _s, _r in RANK.items():
    _STATUS_OF[_r] = _s
del _s, _r
_PROPOSABLE = frozenset({NO_CHANGE} | set(RANK))
_REASONS = frozenset(int(r) for r in StatusReason)
#: A key ``rank * _KEY_BASE + reason`` orders by rank, then by reason.
_KEY_BASE = 256


@dataclass(frozen=True, eq=False)
class StatusProposal:
    """One source's requested status change for every particle.

    Attributes
    ----------
    status : np.ndarray, shape (P,), integer
        ``NO_CHANGE`` (0) where the source requests nothing, else the
        requested status: a key of :data:`RANK`.
    reason : np.ndarray, shape (P,), integer
        The :class:`~kelp.core.particles.StatusReason` code of the request.
    z_override : np.ndarray or None, shape (P,), float
        A new depth (m, positive down) applied only if this proposal wins;
        NaN (or ``None`` for every particle) = none.  Finite or NaN only.
    """
    status: np.ndarray
    reason: np.ndarray
    z_override: Optional[np.ndarray] = None


def _check_proposal(k: int, prop: StatusProposal, n: int) -> None:
    """Refuse a proposal that breaks the contract; the message names the
    proposal's index and the field."""
    fields = [("status", prop.status, "iu"), ("reason", prop.reason, "iu")]
    if prop.z_override is not None:
        fields.append(("z_override", prop.z_override, "f"))
    for name, arr, kinds in fields:
        a = np.asarray(arr)
        if a.shape != (n,):
            raise ValueError(f"resolve: proposal {k}: {name} must have the shape ({n},), "
                             f"got {a.shape}")
        if a.dtype.kind not in kinds:
            want = "an integer" if kinds == "iu" else "a floating-point"
            raise ValueError(f"resolve: proposal {k}: {name} must be of {want} dtype "
                             f"(bool refused), got {a.dtype}")
    bad = np.setdiff1d(np.unique(np.asarray(prop.status)), np.array(sorted(_PROPOSABLE)))
    if bad.size:
        raise ValueError(f"resolve: proposal {k}: status holds {bad.tolist()}; allowed are "
                         f"{NO_CHANGE} (no change) and the ranked statuses {sorted(RANK)}")
    bad = np.setdiff1d(np.unique(np.asarray(prop.reason)), np.array(sorted(_REASONS)))
    if bad.size:
        raise ValueError(f"resolve: proposal {k}: reason holds {bad.tolist()}, which is not "
                         f"a StatusReason code (allowed: {sorted(_REASONS)})")
    if prop.z_override is not None and np.any(np.isinf(prop.z_override)):
        raise ValueError(f"resolve: proposal {k}: z_override holds an infinite value; "
                         f"a depth override is finite, or NaN for none")


def resolve(status_after_activation: np.ndarray, status_now: np.ndarray,
            reason_now: Optional[np.ndarray], z_now: np.ndarray,
            proposals: Sequence[StatusProposal]
            ) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray]:
    """Settle the proposed status changes of one step.

    The rules, per particle:

    * a particle whose ``status_now`` is ``OUTSIDE``, ``EXPIRED``,
      ``RETIRED`` or ``NOT_RELEASED`` (:data:`IGNORE_PROPOSALS`) keeps
      everything;
    * ``NO_CHANGE`` requests nothing;
    * a particle whose status changed in this step (``status_now`` differs
      from ``status_after_activation``) stays at least one step: a proposal
      ranked below its current status is dropped, one of an equal or higher
      rank stays allowed;
    * the winner has the highest :data:`RANK`, then the larger reason; the
      order of the proposals does not matter;
    * a winning status other than ``status_now`` sets the winner's reason; a
      winning status equal to ``status_now`` can only raise the reason
      (the larger of the current and the winner's);
    * the depth becomes the largest finite ``z_override`` among the
      proposals with the winner's status and reason, unless the winning
      status equals ``status_now`` and the winner's reason is below the
      current one; NaN means none.

    Parameters
    ----------
    status_after_activation : np.ndarray, shape (P,)
        Each particle's status at the start of the step, after release and
        expiry.
    status_now : np.ndarray, shape (P,)
        The status after the beaching hook (the base of the resolution).
    reason_now : np.ndarray or None, shape (P,)
        The current reasons; ``None`` when the run does not track them (the
        statuses are resolved all the same, ties by the proposals' reasons).
    z_now : np.ndarray, shape (P,)
        The current depths.
    proposals : sequence of StatusProposal

    Returns
    -------
    status, reason, z : np.ndarray, np.ndarray or None, np.ndarray
        With no proposals, or no particle with a winning request, the three
        inputs themselves; else new arrays of the input dtypes (``reason``
        ``None`` when ``reason_now`` is ``None``).  The inputs are never
        modified.

    Raises
    ------
    ValueError
        A proposal whose ``status``, ``reason`` or ``z_override`` is not of
        the shape ``(P,)``, whose ``status`` or ``reason`` is not of an
        integer dtype (``bool`` refused), whose ``z_override`` is not of a
        floating-point dtype or holds an infinite value, whose ``status``
        is neither ``NO_CHANGE`` nor a key of :data:`RANK`, or whose
        ``reason`` is not a ``StatusReason`` code; the message names the
        proposal's index and the field.
    """
    proposals = tuple(proposals)
    if not proposals:
        return status_now, reason_now, z_now
    n = int(np.shape(status_now)[0])
    for k, prop in enumerate(proposals):
        _check_proposal(k, prop, n)

    now = np.asarray(status_now)
    rank_now = _RANK_OF[now]
    open_ = ~np.isin(now, np.array(sorted(IGNORE_PROPOSALS)))
    entered = now != np.asarray(status_after_activation)

    keys = []
    best = np.full(n, -1, dtype=np.int64)
    for prop in proposals:
        st = np.asarray(prop.status)
        rank = _RANK_OF[st]
        allowed = (st != NO_CHANGE) & open_ & ~(entered & (rank < rank_now))
        key = np.where(allowed, rank * _KEY_BASE + np.asarray(prop.reason, dtype=np.int64), -1)
        keys.append(key)
        np.maximum(best, key, out=best)
    won = best >= 0
    if not np.any(won):
        return status_now, reason_now, z_now

    win_status = np.where(won, _STATUS_OF[np.maximum(best, 0) // _KEY_BASE], now)
    win_reason = best % _KEY_BASE
    win_z = np.full(n, np.nan)
    for prop, key in zip(proposals, keys):
        if prop.z_override is None:
            continue
        match = won & (key == best)
        win_z = np.where(match, np.fmax(win_z, np.asarray(prop.z_override, dtype=np.float64)),
                         win_z)
    # -0.0 + 0.0 is +0.0 and NaN stays NaN: ``fmax`` keeps its first operand
    # of two zeros, so without this the sign of a zero depth would depend on
    # the order of the proposals
    win_z = win_z + 0.0

    same = won & (win_status == now)
    apply_z = won & ~np.isnan(win_z)
    if reason_now is None:
        reason = None
    else:
        r_now = np.asarray(reason_now)
        apply_z &= ~same | (win_reason >= r_now)
        reason = np.where(won & ~same, win_reason,
                          np.where(same, np.maximum(r_now, win_reason), r_now)
                          ).astype(r_now.dtype)
    status = win_status.astype(now.dtype)
    z = np.where(apply_z, win_z, z_now).astype(np.asarray(z_now).dtype, copy=False)
    return status, reason, z


def resolve_state(state: ParticleState, status_after_activation: np.ndarray,
                  proposals: Sequence[StatusProposal] = ()) -> ParticleState:
    """:func:`resolve` on a state.

    Parameters
    ----------
    state : ParticleState
        The state after the beaching hook.
    status_after_activation : np.ndarray, shape (P,)
        Each particle's status at the start of the step, after release and
        expiry.
    proposals : sequence of StatusProposal

    Returns
    -------
    ParticleState
        ``state`` itself when there are no proposals or no particle has a
        winning request (a winning request that changes no value still gives
        a new state); else ``state.replace(status=..., failure_reason=..., z=...)``,
        which carries every other field and the properties.  ``state`` is
        never modified.
    """
    proposals = tuple(proposals)
    if not proposals:
        return state
    status, reason, z = resolve(status_after_activation, state.status,
                                state.failure_reason, state.z, proposals)
    if status is state.status and reason is state.failure_reason and z is state.z:
        return state
    return state.replace(status=status, failure_reason=reason, z=z)
