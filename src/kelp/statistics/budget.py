"""The ``budget`` statistics item: particle and mass counts by status over time.

At every sampled step end (``every_steps``, ``every_steps_origin``), every
particle of the run adds 1 (and its integer weight ``q_p`` when ``weighted:
true``) to the bin of its post-hook status (``not_released``, ``alive``,
``beached``, ``outside``, and ``expired`` in a run with ``time.max_age_days``:
the item flag ``expiry``, :data:`STATUSES_EXPIRY`; then ``surfaced``,
``settled``, ``retired`` for each of these statuses the run's modules declare:
the item flag ``declared``, :func:`budget_statuses`) and its ``by`` keys
(``window`` required, plus any of ``cohort``, ``class``, ``group``).

Routing of one sampled step end, in order:

1. If the step end lies outside the resolved window table (``window_end < 0``),
   all ``P`` particles add to the scalar ``outside`` (and ``sum(q_p)`` to
   ``outside_weight``) and nothing else is touched.
2. Otherwise, when ``cohort`` is in ``by``, particles without a cohort
   (``cohort == -1``) add to ``no_cohort[window, status]`` (and
   ``no_cohort_weight``).
3. All remaining particles add to ``count[*by, status]`` (and ``weight``).

So for every window the sum over ``status`` (and the other ``by`` dims plus
``no_cohort``) equals ``P`` times the sampled step ends of the window.  The
item keeps no per-particle state and merges by addition.
"""
from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np

from ..core.particles import ParticleStatus, status_to_string
from . import clock as _clock
from .base import (Accumulator, DenseArray, ResolvedInputs, RunContext, StepView,
                   register_item, scatter_add)
from .clock import StatsClock, Windows
from .config import ItemSpec
from .items import (Counts, _COORD_DIM, _coord_dims, _with_weight_accumulators,
                    _with_weight_twins)
from .quantities import Quantity

__all__ = ["STATUSES", "STATUSES_EXPIRY", "Budget", "budget_statuses"]

#: The coordinate of the ``status`` dim of a ``budget`` item, in this order.
STATUSES: Tuple[str, ...] = ("not_released", "alive", "beached", "outside")
#: :data:`STATUSES` of an item with the flag ``expiry`` (``time.max_age_days``):
#: index 4 is the expired status.
STATUSES_EXPIRY: Tuple[str, ...] = STATUSES + ("expired",)

_STATUS_CODES: Tuple[int, ...] = (
    int(ParticleStatus.NOT_RELEASED),
    int(ParticleStatus.ALIVE),
    int(ParticleStatus.BEACHED),
    int(ParticleStatus.OUTSIDE),
)
#: Size of a lookup table over every status code (0-8).
_N_CODES: int = max(int(c) for c in ParticleStatus) + 1

_BUDGET_COORD_DIM: Dict[str, str] = {**_COORD_DIM, "status": "status"}


def budget_statuses(expiry: bool, declared: Tuple[int, ...]) -> Tuple[Tuple[str, int], ...]:
    """The entries of the ``status`` axis of a ``budget`` item, in order.

    Parameters
    ----------
    expiry : bool
        The item flag ``expiry`` (``time.max_age_days`` set).
    declared : tuple of int
        The item flag ``declared``: the module status codes (6-8) the run's
        modules declare.

    Returns
    -------
    tuple of (str, int)
        ``(label, status code)`` of each entry: :data:`STATUSES`, then
        ``expired`` with ``expiry``, then the label of each declared code in
        code order (``surfaced``, ``settled``, ``retired``).
    """
    codes = list(_STATUS_CODES)
    if expiry:
        codes.append(int(ParticleStatus.EXPIRED))
    codes.extend(sorted({int(c) for c in declared}))
    return tuple((status_to_string(ParticleStatus(c)), c) for c in codes)


@register_item("budget")
class Budget(Counts):
    """Particle and mass budget across all statuses at sampled step ends.

    At every step end on the sampling grid (``every_steps``,
    ``every_steps_origin``; no follow-up cutoff), every particle of the run is
    counted by its post-hook status in ``count`` with dims ``(*by, "status")``,
    ``no_cohort`` with dims ``("window", "status")`` when ``cohort`` is in
    ``by``, or the scalar ``outside`` when the step end lies outside the
    resolved window table.  With ``weighted: true`` the int64 twins ``weight``,
    ``no_cohort_weight`` and ``outside_weight`` add ``q_p`` at the same places.
    The ``status`` axis is :data:`STATUSES`, or :data:`STATUSES_EXPIRY` with
    the flag ``expiry`` (``time.max_age_days``), followed by the label of each
    module status of the flag ``declared`` (:func:`budget_statuses`), so the
    sum over ``status`` stays ``P`` per sampled step end in every run.
    """

    window_rule = "step_end"

    def __init__(self, spec: ItemSpec, inputs: ResolvedInputs) -> None:
        super().__init__(spec, inputs)
        self._by_cohort: bool = "cohort" in spec.by
        self._no_cohort: Optional[np.ndarray] = None
        self._no_cohort_weight: Optional[np.ndarray] = None
        # formed in start(): the flags expiry and declared are set after construction
        self._status_lut: Optional[np.ndarray] = None

    def _statuses(self) -> Tuple[str, ...]:
        """The coordinate of the ``status`` dim of this item."""
        return tuple(lab for lab, _ in budget_statuses(self.expiry, self.declared))

    def _status_index(self, status: np.ndarray) -> np.ndarray:
        """Map ``ParticleStatus`` codes to indices into :meth:`_statuses`
        (-1: a code not on the axis)."""
        lut = self._status_lut
        s = np.asarray(status, dtype=np.int64)
        ok = (s >= 0) & (s < lut.size)
        return np.where(ok, lut[np.where(ok, s, 0)], -1)

    # -- shapes and headroom -----------------------------------------------

    def _extra_dims(self, track_reason: bool) -> List[Tuple[str, int]]:
        del track_reason
        return [("status", len(self._statuses()))]

    def shapes(self, *, windows: Mapping[str, Windows],
               cohort_table: Optional[Dict[str, np.ndarray]], three_d: bool,
               track_reason: bool) -> Dict[str, Tuple[Tuple[str, ...], Tuple[int, ...]]]:
        """``count``: ``(*by, "status")``; ``outside``: scalar ``()``;
        ``no_cohort``: ``("window", "status")`` with ``cohort`` in ``by``;
        a weighted item adds their twins ``weight``, ``outside_weight`` and
        ``no_cohort_weight``."""
        out = super().shapes(windows=windows, cohort_table=cohort_table,
                             three_d=three_d, track_reason=track_reason)
        if self._by_cohort:
            n_win = int(windows[self.spec.window].keys.size)
            out["no_cohort"] = (("window", "status"), (n_win, len(self._statuses())))
        return _with_weight_twins(out, self._weighted)

    def accumulators(self, weight_term: int = 1) -> List[Accumulator]:
        """``count``, ``outside`` and (with ``cohort`` in ``by``) ``no_cohort``,
        each with multiplicity 1, plus their weight twins when weighted."""
        out = [Accumulator("count", 1, 1), Accumulator("outside", 1, 1)]
        if self._by_cohort:
            out.append(Accumulator("no_cohort", 1, 1))
        return _with_weight_accumulators(out, self._weighted, weight_term)

    def accumulators_for(self, weight_term: int, clock: StatsClock, scope_steps: int,
                         quantities: Mapping[str, Quantity]) -> List[Accumulator]:
        """The int64 headroom accumulators of every array of the item.

        ``count``, ``no_cohort`` (when ``cohort`` is in ``by``) and their
        weight twins carry multiplicity 1 and ``step_bound`` equal to the
        smaller of the window bound and, for ``every_steps > 1``,
        ``every_steps_bound``; ``outside`` and ``outside_weight`` keep no step
        bound.
        """
        del quantities
        sp = self.spec
        bounds: List[int] = []
        if "window" in sp.by and sp.window is not None:
            bounds.append(_clock.window_step_bound(self.inputs.window_specs[sp.window], clock))
        if self._every > 1:
            bounds.append(_clock.every_steps_bound(scope_steps, self._every))
        sb: Optional[int] = min(bounds) if bounds else None
        accs: List[Accumulator] = [Accumulator("count", 1, 1, step_bound=sb)]
        if self._by_cohort:
            accs.append(Accumulator("no_cohort", 1, 1, step_bound=sb))
        accs.append(Accumulator("outside", 1, 1))
        if self._weighted:
            wt = int(weight_term)
            accs.append(Accumulator("weight", 1, wt, step_bound=sb))
            if self._by_cohort:
                accs.append(Accumulator("no_cohort_weight", 1, wt, step_bound=sb))
            accs.append(Accumulator("outside_weight", 1, wt))
        return accs

    # -- run ---------------------------------------------------------------

    def start(self, ctx: RunContext, state_in: Optional[Dict[str, np.ndarray]]) -> None:
        """Allocate the dense arrays of this leg, resolve the sampling phase
        and form the status table from the flags ``expiry`` and ``declared``."""
        super().start(ctx, state_in)
        lut = np.full(_N_CODES, -1, dtype=np.int64)
        for idx, (_, code) in enumerate(budget_statuses(self.expiry, self.declared)):
            lut[code] = idx
        self._status_lut = lut
        sh = self.shapes(windows=ctx.windows, cohort_table=ctx.cohort_table,
                         three_d=ctx.three_d, track_reason=ctx.track_reason)
        self._no_cohort = (np.zeros(sh["no_cohort"][1], dtype=np.int64)
                           if "no_cohort" in sh else None)
        if self._weighted:
            self._no_cohort_weight = (np.zeros(sh["no_cohort"][1], dtype=np.int64)
                                      if "no_cohort" in sh else None)
        else:
            self._no_cohort_weight = None

    def update(self, view: StepView) -> None:
        ctx = self._ctx
        g = view.g
        if self._every > 1 and not _clock.sampled(g, self._every, self._phase,
                                                  ctx.clock.direction):
            return
        w = view.window_end(self.spec.window)
        if w < 0:
            self._outside[()] += np.int64(ctx.n_particles)
            if self._weighted:
                self._outside_weight[()] += np.sum(ctx.weight_q, dtype=np.int64)
            return
        st = self._status_index(view.status1)
        n_status = len(self._statuses())
        if self._by_cohort:
            none = ctx.cohort < 0
            if none.any():
                st_nc = st[none]
                bad_nc = st_nc < 0
                nc_idx = np.where(bad_nc, np.int64(-1), np.int64(w) * n_status + st_nc)
                scatter_add(self._no_cohort, nc_idx)
                has_bad_nc = bool(bad_nc.any())
                if has_bad_nc:
                    self._outside[()] += np.int64(np.count_nonzero(bad_nc))
                if self._weighted:
                    q_nc = ctx.weight_q[none]
                    scatter_add(self._no_cohort_weight, nc_idx, q_nc)
                    if has_bad_nc:
                        self._outside_weight[()] += np.sum(q_nc[bad_nc], dtype=np.int64)
                sel = np.flatnonzero(~none)
                if sel.size == 0:
                    return
                st_sel = st[sel]
            else:
                sel = np.arange(ctx.n_particles, dtype=np.int64)
                st_sel = st
        else:
            sel = np.arange(ctx.n_particles, dtype=np.int64)
            st_sel = st
        if sel.size == 0:
            return
        cidx, bad = self._index(view, sel, [("status", st_sel)])
        cidx_i64 = cidx.astype(np.int64, copy=False)
        scatter_add(self._count, cidx_i64)
        has_bad = bool(bad.any())
        if has_bad:
            self._outside[()] += np.int64(np.count_nonzero(bad))
        if self._weighted:
            q = ctx.weight_q[sel]
            scatter_add(self._weight, cidx_i64, q)
            if has_bad:
                self._outside_weight[()] += np.sum(q[bad], dtype=np.int64)

    def commit(self) -> Dict[str, DenseArray]:
        """Copies of ``count``, ``outside``, ``no_cohort`` (with ``cohort`` in
        ``by``) and, weighted, of their twins (this leg), in the order of
        :meth:`shapes`."""
        out = super().commit()
        if self._no_cohort is not None:
            out["no_cohort"] = DenseArray(self._no_cohort.copy(), self._dims["no_cohort"])
        if self._weighted and self._no_cohort_weight is not None:
            out["no_cohort_weight"] = DenseArray(self._no_cohort_weight.copy(),
                                                 self._dims["no_cohort_weight"])
        return {name: out[name] for name in self._dims}

    def _extra_coords(self) -> Dict[str, np.ndarray]:
        return {"status": np.array(self._statuses(), dtype=str)}

    def coord_dims(self) -> Dict[str, str]:
        """The dim of each coordinate of :meth:`coords`."""
        return _coord_dims(self.coords(), self._ctx.cohort_table, self.spec.by, _BUDGET_COORD_DIM)

    def attrs(self) -> Dict[str, object]:
        """``every_steps``, ``sample_phase`` (``every_steps > 1`` only) and
        ``measure = "particles at sampled step ends"``."""
        self._require()
        out: Dict[str, object] = {"every_steps": self._every}
        if self._every > 1:
            out["sample_phase"] = int(self._phase)
        out["measure"] = "particles at sampled step ends"
        return out
