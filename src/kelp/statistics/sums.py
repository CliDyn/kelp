"""In-run fixed-point sums and products of sampled quantities (``sums``).

At every step that is sampled (``every_steps``; always for 1) and leaves
``min_follow_up_days`` of follow-up to the planned end of the run, every
particle whose post-hook status is ALIVE is sampled at the step end for each
listed quantity and binned at its post-hook position by the item's ``by``
keys, as for :class:`~kelp.statistics.items.Counts`.

Every listed quantity enters the integer sums as ``I(x) = rint(x / quantum)``
(half to even, tested against its integer bound in float64 before the cast;
see :mod:`kelp.statistics.quantities`).  An eddy velocity ``u_eddy`` /
``v_eddy`` is the exact integer difference ``I(u) - I(u_ref)`` /
``I(v) - I(v_ref)`` against the item's reference velocity
(:class:`~kelp.statistics.fields.ReferenceInput`), formed in float64 from
``rounded(u, Q["u"])`` without applying the bound of ``u`` (or ``v``) unless
``u`` (or ``v``) is itself listed.

Validity is matched across all listed quantities of the item:

- under ``statistics.beyond_max: refuse``, any eligible particle with a finite
  sample of a listed quantity beyond its bound stops the run at that step,
  binned or not;
- otherwise, a sample whose bin index is outside adds to ``outside``
  (per layer for a label item) whatever its validity;
- else a non-finite quantity (or invalid reference) adds to ``invalid``;
- else a finite quantity beyond its bound adds to ``beyond``;
- else the sample adds 1 to ``n``, ``I(q)`` to each ``sum_<q>`` and
  ``I(a) * I(b)`` to each ``sum_<a>__<b>``.

With ``weighted: true``, the item also accumulates the int64 count twins
``n_weight``, ``invalid_weight``, ``beyond_weight``, ``outside_weight`` (sums
of ``q_p``) and the int64 weighted sums ``wsum_<q>`` (``q_p * I(q)``) and
``wsum_<a>__<b>`` (``q_p * I(a) * I(b)``).

The module imports neither :mod:`kelp.tracking` nor
:mod:`kelp.statistics.sampler`.
"""
from __future__ import annotations

from typing import ClassVar, Dict, FrozenSet, List, Mapping, Optional, Tuple

import numpy as np

from ..core.particles import ParticleStatus
from . import clock as _clock
from .base import (Accumulator, DenseArray, ResolvedInputs, RunContext, StepView,
                   register_item, scatter_add)
from .clock import StatsClock, Windows
from .config import ItemSpec
from .items import (Counts, _last_counted_g, _require_group, _require_weight_q,
                    _scatter_weights, _strides)
from .quantities import EDDY_COMPONENT, Quantity, integer_samples, rounded

__all__ = ["Sums"]

_ALIVE = int(ParticleStatus.ALIVE)


@register_item("sums")
class Sums(Counts):
    """Fixed-point sums and products of sampled quantities per bin.

    Inherits the sampling schedule (``every_steps``, ``every_steps_origin``),
    follow-up cutoff (``min_follow_up_days``), binning (:meth:`_index`) and
    coordinates (:meth:`coords`) of :class:`~kelp.statistics.items.Counts`;
    eligible particles are always those with post-hook status ``ALIVE``.
    """

    primary_array: ClassVar[str] = "n"

    def __init__(self, spec: ItemSpec, inputs: ResolvedInputs) -> None:
        super().__init__(spec, inputs)
        self._status = "alive"
        opts = spec.options
        self._quantities: Tuple[str, ...] = tuple(str(q) for q in opts["quantities"])
        self._products: Tuple[Tuple[str, str], ...] = tuple(
            (str(a), str(b)) for a, b in opts.get("products", ()))
        ref_name = opts.get("reference")
        self._ref_name: Optional[str] = None if ref_name is None else str(ref_name)
        self._reference = (inputs.references[self._ref_name]
                           if self._ref_name is not None else None)
        self._n: Optional[np.ndarray] = None
        self._invalid: Optional[np.ndarray] = None
        self._beyond: Optional[np.ndarray] = None
        self._sums: Dict[str, np.ndarray] = {}
        self._prod_sums: Dict[Tuple[str, str], np.ndarray] = {}
        self._n_weight: Optional[np.ndarray] = None
        self._invalid_weight: Optional[np.ndarray] = None
        self._beyond_weight: Optional[np.ndarray] = None
        self._wsums: Dict[str, np.ndarray] = {}
        self._wprod_sums: Dict[Tuple[str, str], np.ndarray] = {}

    # -- sampling needs ----------------------------------------------------

    def sample_needs(self) -> Tuple[FrozenSet[str], bool]:
        """The quantities sampled at the step end (``u_eddy`` maps to ``u``,
        ``v_eddy`` to ``v``; ``z`` and ``age`` come from the states)."""
        return frozenset(EDDY_COMPONENT.get(q, q) for q in self._quantities), False

    def scratch_bytes(self, n_particles: int) -> int:
        """Per-step integer sample scratch (``8 * len(quantities) * P``)."""
        return 8 * len(self._quantities) * int(n_particles)

    # -- shapes and headroom -----------------------------------------------

    def shapes(self, *, windows: Mapping[str, Windows],
               cohort_table: Optional[Dict[str, np.ndarray]], three_d: bool,
               track_reason: bool) -> Dict[str, Tuple[Tuple[str, ...], Tuple[int, ...]]]:
        """``n``, ``invalid``, ``beyond``, ``sum_<q>``, ``sum_<a>__<b>`` on
        the ``by`` dims (``label`` as ``layer, label``); ``outside`` on
        ``(layer,)`` for a label item, else ``()``; with ``weighted: true``,
        the twins ``n_weight``, ``invalid_weight``, ``beyond_weight``,
        ``outside_weight``, ``wsum_<q>`` and ``wsum_<a>__<b>``."""
        base = super().shapes(windows=windows, cohort_table=cohort_table,
                              three_d=three_d, track_reason=track_reason)
        bin_ds = base["count"]
        out_ds = base["outside"]
        out: Dict[str, Tuple[Tuple[str, ...], Tuple[int, ...]]] = {
            "n": bin_ds,
            "invalid": bin_ds,
            "beyond": bin_ds,
        }
        for q in self._quantities:
            out[f"sum_{q}"] = bin_ds
        for a, b in self._products:
            out[f"sum_{a}__{b}"] = bin_ds
        out["outside"] = out_ds
        if self._weighted:
            out["n_weight"] = bin_ds
            out["invalid_weight"] = bin_ds
            out["beyond_weight"] = bin_ds
            out["outside_weight"] = out_ds
            for q in self._quantities:
                out[f"wsum_{q}"] = bin_ds
            for a, b in self._products:
                out[f"wsum_{a}__{b}"] = bin_ds
        return out

    def accumulators(self, weight_term: int = 1) -> List[Accumulator]:
        """Count accumulators alone (preflight uses :meth:`accumulators_for`)."""
        mult = self._n_layers
        accs = [Accumulator("n", mult, 1), Accumulator("invalid", mult, 1),
                Accumulator("beyond", mult, 1), Accumulator("outside", mult, 1)]
        if self._weighted:
            wt = int(weight_term)
            accs += [Accumulator("n_weight", mult, wt),
                     Accumulator("invalid_weight", mult, wt),
                     Accumulator("beyond_weight", mult, wt),
                     Accumulator("outside_weight", mult, wt)]
        return accs

    def accumulators_for(self, weight_term: int, clock: StatsClock, scope_steps: int,
                         quantities: Mapping[str, Quantity]) -> List[Accumulator]:
        """The int64 headroom accumulators of every array of the item.

        The per-bin ``step_bound`` is the smallest of the window bound
        (``window`` in ``by``), the age bound (``age`` in ``by``) and
        ``every_steps_bound`` (``every_steps > 1``); ``outside`` and its
        weight twin keep no step bound.
        """
        sp = self.spec
        bounds: List[int] = []
        if "window" in sp.by and sp.window is not None:
            bounds.append(_clock.window_step_bound(self.inputs.window_specs[sp.window], clock))
        if "age" in sp.by and sp.age_bins is not None:
            bounds.append(_clock.age_step_bound(self.inputs.age_bins[sp.age_bins], clock.dt))
        if self._every > 1:
            bounds.append(_clock.every_steps_bound(scope_steps, self._every))
        sb: Optional[int] = min(bounds) if bounds else None

        mult = self._n_layers
        accs: List[Accumulator] = [
            Accumulator("n", mult, 1, step_bound=sb),
            Accumulator("invalid", mult, 1, step_bound=sb),
            Accumulator("beyond", mult, 1, step_bound=sb),
        ]
        for q in self._quantities:
            iq = int(quantities[q].i_max)
            accs.append(Accumulator(f"sum_{q}", mult, iq, step_bound=sb, quantities=(q,)))
        for a, b in self._products:
            iab = int(quantities[a].i_max) * int(quantities[b].i_max)
            accs.append(Accumulator(f"sum_{a}__{b}", mult, iab, step_bound=sb,
                                    quantities=(a, b)))
        accs.append(Accumulator("outside", mult, 1))
        if self._weighted:
            wt = int(weight_term)
            accs += [
                Accumulator("n_weight", mult, wt, step_bound=sb),
                Accumulator("invalid_weight", mult, wt, step_bound=sb),
                Accumulator("beyond_weight", mult, wt, step_bound=sb),
                Accumulator("outside_weight", mult, wt),
            ]
            for q in self._quantities:
                iq = int(quantities[q].i_max)
                accs.append(Accumulator(f"wsum_{q}", mult, iq * wt, step_bound=sb,
                                        quantities=(q,)))
            for a, b in self._products:
                iab = int(quantities[a].i_max) * int(quantities[b].i_max)
                accs.append(Accumulator(f"wsum_{a}__{b}", mult, iab * wt, step_bound=sb,
                                        quantities=(a, b)))
        return accs

    # -- run ---------------------------------------------------------------

    def start(self, ctx: RunContext, state_in: Optional[Dict[str, np.ndarray]]) -> None:
        """Allocate the dense int64 accumulators of this leg (no per-particle state)."""
        needed = list(self._quantities) + [EDDY_COMPONENT[q] for q in self._quantities
                                           if q in EDDY_COMPONENT]
        missing = [q for q in needed if q not in ctx.quantities]
        if missing:
            raise ValueError(f"statistics item {self.name!r}: RunContext.quantities lacks "
                             f"{', '.join(sorted(set(missing)))}")
        sh = self.shapes(windows=ctx.windows, cohort_table=ctx.cohort_table,
                         three_d=ctx.three_d, track_reason=ctx.track_reason)
        self._ctx = ctx
        self._dims = {name: dims for name, (dims, _shape) in sh.items()}
        bdims, bshape = sh["n"]
        oshape = sh["outside"][1]
        self._stride = dict(zip(bdims, _strides(bshape)))
        if "group" in self.spec.by:
            _require_group(self.name, ctx)
        self._n = np.zeros(bshape, dtype=np.int64)
        self._invalid = np.zeros(bshape, dtype=np.int64)
        self._beyond = np.zeros(bshape, dtype=np.int64)
        self._outside = np.zeros(oshape, dtype=np.int64)
        self._sums = {q: np.zeros(bshape, dtype=np.int64) for q in self._quantities}
        self._prod_sums = {pair: np.zeros(bshape, dtype=np.int64) for pair in self._products}
        if self._weighted:
            _require_weight_q(self.name, ctx)
            self._n_weight = np.zeros(bshape, dtype=np.int64)
            self._invalid_weight = np.zeros(bshape, dtype=np.int64)
            self._beyond_weight = np.zeros(bshape, dtype=np.int64)
            self._outside_weight = np.zeros(oshape, dtype=np.int64)
            self._wsums = {q: np.zeros(bshape, dtype=np.int64) for q in self._quantities}
            self._wprod_sums = {pair: np.zeros(bshape, dtype=np.int64)
                                for pair in self._products}
        else:
            self._n_weight = None
            self._invalid_weight = None
            self._beyond_weight = None
            self._outside_weight = None
            self._wsums = {}
            self._wprod_sums = {}
        self._phase = _clock.sample_phase(ctx.clock, self._every, self._origin_seconds(ctx))
        self._last_counted_g = (None if self._min_days is None else
                                _last_counted_g(ctx.planned_steps, ctx.clock.dt, self._min_days))

    def update(self, view: StepView) -> None:
        """Account one executed step."""
        ctx = self._ctx
        g = view.g
        if self._every > 1 and not _clock.sampled(g, self._every, self._phase,
                                                  ctx.clock.direction):
            return
        if self._min_days is not None and not _clock.follow_up_ok(
                g, ctx.planned_steps, ctx.clock.dt, self._min_days):
            return
        keep = view.status1 == _ALIVE
        sel = np.flatnonzero(keep)
        n = int(sel.size)
        if n == 0:
            return

        Q = ctx.quantities
        sampled: Dict[str, np.ndarray] = {}
        ints: Dict[str, np.ndarray] = {}
        finites: Dict[str, np.ndarray] = {}
        beyonds: Dict[str, np.ndarray] = {}
        raw_vals: Dict[str, np.ndarray] = {}

        for q in self._quantities:
            if q in EDDY_COMPONENT:
                continue
            xq = view.sample(q, "end", keep)[sel]
            sampled[q] = xq
            iq, fin, bey = integer_samples(xq, Q[q])
            ints[q] = iq
            finites[q] = fin
            beyonds[q] = bey
            raw_vals[q] = xq

        if self._reference is not None:
            ref = self._reference
            ref_cell = view.cell(ref.grid)[sel]
            ref_layer = (view.depth_bin(ref.depth_bins)[sel]
                         if ref.depth_bins is not None
                         else np.zeros(n, dtype=np.int64))
            ref_u, ref_v, ref_ok = ref.at(ref_cell, ref_layer)
            ref_by_eddy = {"u_eddy": ref_u, "v_eddy": ref_v}
            for q in self._quantities:
                if q not in EDDY_COMPONENT:
                    continue
                comp = EDDY_COMPONENT[q]
                xc = sampled.get(comp)
                if xc is None:
                    xc = view.sample(comp, "end", keep)[sel]
                    sampled[comp] = xc
                qc = Q[comp]
                qe = Q[q]
                rc = rounded(xc, qc)
                ref_c = ref_by_eddy[q]
                with np.errstate(invalid="ignore"):
                    re = rc - ref_c.astype(np.float64)
                fin_e = np.isfinite(xc) & ref_ok
                with np.errstate(invalid="ignore"):
                    bey_e = fin_e & ~(np.abs(re) <= qe.i_max)
                ints[q] = np.where(fin_e & ~bey_e, re, 0.0).astype(np.int64)
                finites[q] = fin_e
                beyonds[q] = bey_e
                raw_vals[q] = xc - ref_c.astype(np.float64) * qc.quantum

        # Under beyond_max: refuse, any listed quantity beyond its bound stops the run
        # before binning or updating any accumulator.
        if ctx.beyond_max == "refuse":
            for q in self._quantities:
                bey = beyonds[q]
                if bey.any():
                    j = int(np.flatnonzero(bey)[0])
                    pid = int(ctx.particle_offset) + int(sel[j])
                    val = float(raw_vals[q][j])
                    qq = Q[q]
                    fix = ("a larger statistics.headroom.steps" if q == "age"
                           else f"a larger statistics.quantities.{q}.max")
                    raise ValueError(
                        f"statistics item {self.name!r}: quantity {q!r} = {val!r} at step {g} "
                        f"(particle {pid}) is beyond its bound max = {qq.max!r} "
                        f"(i_max {qq.i_max}); valid: {fix}, or statistics.beyond_max: count")

        cidx, bad = self._index(view, sel)
        all_finite = np.ones(n, dtype=bool)
        any_beyond = np.zeros(n, dtype=bool)
        for q in self._quantities:
            all_finite &= finites[q]
            any_beyond |= beyonds[q]
        valid = all_finite & ~any_beyond
        invalid = ~all_finite
        beyond = all_finite & any_beyond

        has_valid = bool(valid.any())
        has_invalid = bool(invalid.any())
        has_beyond = bool(beyond.any())
        if has_valid:
            ival = {q: ints[q][valid] for q in self._quantities}
            pval = {pair: ival[pair[0]] * ival[pair[1]] for pair in self._products}
        if self._weighted:
            q_sel = ctx.weight_q[sel]
            q_valid = q_sel[valid] if has_valid else None
            q_invalid = q_sel[invalid] if has_invalid else None
            q_beyond = q_sel[beyond] if has_beyond else None
            if has_valid:
                wival = {q: q_valid * ival[q] for q in self._quantities}
                wpval = {pair: q_valid * pval[pair] for pair in self._products}

        rows = cidx if self._labelled else (cidx,)
        for row in rows:
            if has_valid:
                cv = row[valid]
                scatter_add(self._n, cv)
                for q in self._quantities:
                    scatter_add(self._sums[q], cv, ival[q])
                for pair in self._products:
                    scatter_add(self._prod_sums[pair], cv, pval[pair])
                if self._weighted:
                    scatter_add(self._n_weight, cv, q_valid)
                    for q in self._quantities:
                        scatter_add(self._wsums[q], cv, wival[q])
                    for pair in self._products:
                        scatter_add(self._wprod_sums[pair], cv, wpval[pair])
            if has_invalid:
                ci = row[invalid]
                scatter_add(self._invalid, ci)
                if self._weighted:
                    scatter_add(self._invalid_weight, ci, q_invalid)
            if has_beyond:
                cb = row[beyond]
                scatter_add(self._beyond, cb)
                if self._weighted:
                    scatter_add(self._beyond_weight, cb, q_beyond)

        # Outside is counted whatever the validity, as in Counts.
        if self._labelled:
            layer = np.arange(bad.shape[0], dtype=np.int64)[:, None]
            oidx = np.where(bad, layer, -1)
        else:
            oidx = np.where(bad, 0, -1)
        scatter_add(self._outside, oidx.astype(np.int64, copy=False).reshape(-1))
        if self._weighted:
            _scatter_weights(self._outside_weight, oidx, q_sel)

    def commit(self) -> Dict[str, DenseArray]:
        """Copies of all dense int64 arrays of this leg."""
        self._require()
        out: Dict[str, DenseArray] = {
            "n": DenseArray(self._n.copy(), self._dims["n"]),
            "invalid": DenseArray(self._invalid.copy(), self._dims["invalid"]),
            "beyond": DenseArray(self._beyond.copy(), self._dims["beyond"]),
        }
        for q in self._quantities:
            name = f"sum_{q}"
            out[name] = DenseArray(self._sums[q].copy(), self._dims[name])
        for pair in self._products:
            name = f"sum_{pair[0]}__{pair[1]}"
            out[name] = DenseArray(self._prod_sums[pair].copy(), self._dims[name])
        out["outside"] = DenseArray(self._outside.copy(), self._dims["outside"])
        if self._weighted:
            out["n_weight"] = DenseArray(self._n_weight.copy(), self._dims["n_weight"])
            out["invalid_weight"] = DenseArray(self._invalid_weight.copy(),
                                               self._dims["invalid_weight"])
            out["beyond_weight"] = DenseArray(self._beyond_weight.copy(),
                                              self._dims["beyond_weight"])
            out["outside_weight"] = DenseArray(self._outside_weight.copy(),
                                               self._dims["outside_weight"])
            for q in self._quantities:
                name = f"wsum_{q}"
                out[name] = DenseArray(self._wsums[q].copy(), self._dims[name])
            for pair in self._products:
                name = f"wsum_{pair[0]}__{pair[1]}"
                out[name] = DenseArray(self._wprod_sums[pair].copy(), self._dims[name])
        return out

    def attrs(self) -> Dict[str, object]:
        """``quantities``, ``rounding_term``, ``beyond_max``, ``reference``,
        ``every_steps``, ``sample_phase`` (N > 1 only),
        ``min_follow_up_days``, ``last_counted_g`` and ``measure``."""
        ctx = self._require()
        Q = ctx.quantities
        out: Dict[str, object] = {
            "quantities": {
                q: {"quantum": float(Q[q].quantum), "max": float(Q[q].max), "units": Q[q].units}
                for q in self._quantities
            },
            "rounding_term": {
                q: float(Q[q].quantum) ** 2 / 12.0 for q in self._quantities
            },
            "beyond_max": str(ctx.beyond_max),
            "reference": self._ref_name,
            "every_steps": self._every,
        }
        if self._every > 1:
            out["sample_phase"] = int(self._phase)
        out["min_follow_up_days"] = self._min_days
        out["last_counted_g"] = self._last_counted_g
        out["measure"] = "particle-step sums"
        return out
