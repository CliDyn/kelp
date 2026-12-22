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

An item of ``delta_<name>`` quantities (``<name>`` a scalar of
``statistics.variables`` or ``statistics.derived``, or ``z``; such an item
lists no plain quantity) sums the change of ``<name>`` over each sampled step
instead: only particles whose pre-step and post-step status are both ALIVE are
eligible, and each enters ``dI = rint(x1 / q) - rint(x0 / q)`` of its
step-start and step-end samples ``x0``, ``x1`` with the quantum ``q`` of
``<name>`` (the difference of the two rounded ends, so the changes over a
stretch of steps add up to the difference of the rounded end values).  ``dI``
is handed to the same integer rules with quantum 1 and the bound of
``delta_<name>``: an end not finite makes the sample invalid; an end whose
``|rint(x / q)|`` reaches ``2**53`` makes it beyond (the finite sentinel
``copysign(1e300, x1 - x0)``), as does ``|dI|`` above the bound.  A refusal
under ``beyond_max: refuse`` reports the physical change ``x1 - x0``.  The
attribute ``rounding_term`` of a change is ``quantum**2 / 6`` (two rounded
ends), not the ``quantum**2 / 12`` of a quantity rounded once.

The module imports neither :mod:`kelp.tracking` nor
:mod:`kelp.statistics.sampler`.
"""
from __future__ import annotations

import math
from typing import ClassVar, Dict, FrozenSet, List, Mapping, Optional, Tuple

import numpy as np

from ..core.particles import ParticleStatus
from . import clock as _clock
from .base import (Accumulator, DenseArray, PARTIAL_MAX_TOTAL_BYTES, ResolvedInputs, RunContext,
                   SCATTER_PARTIAL_MAX_BINS, StepView, _use_partials, register_item, scatter_add)
from .clock import StatsClock, Windows
from .config import ItemSpec
from .fields import REFERENCE_INVALID
from .items import (Counts, _last_counted_g, _require_group, _require_hash_class,
                    _require_weight_q, _scatter_weights, _strides)
from .quantities import EDDY_COMPONENT, Quantity, integer_samples, rounded

try:
    from numba import get_num_threads, njit, prange
    _HAVE_NUMBA = True
except ImportError:  # pragma: no cover
    _HAVE_NUMBA = False
    prange = range

    def get_num_threads() -> int:
        return 1

__all__ = ["Sums"]

_ALIVE = int(ParticleStatus.ALIVE)
#: The prefix of a per-step change quantity.
_DELTA_PREFIX = "delta_"
#: ``|rint(x / q)|`` from which an end of a change has no exact integer value.
_DELTA_HUGE = float(2 ** 53)
#: The finite value a change with such an end enters the integer rules as
#: (with its sign): beyond every bound, but finite, so it is never invalid.
_DELTA_SENTINEL = 1e300


if _HAVE_NUMBA:
    @njit(parallel=True, cache=True)
    def _sums_prepare_kernel(
        sel,
        r0, r1, r2, r3, r4, r5, r6, r7, n_qc,
        q_quantum, q_imax, q_eddy_code,
        has_ref, ref_cell, has_ref_depth, ref_layer, ref_iu, ref_iv, ref_invalid,
        by0, by1, by2, by3, by4, n_by,
        sb0, sb1, sb2, sb3, sb4, base_offset, window_bad,
        has_class, hash_class, stride_class,
        has_label, labels_2d, n_layers, stride_layer, stride_label,
        weighted, weight_q,
        out_iq, out_flag, out_bidx, t_first_bey, t_outside, t_outside_w,
    ):  # pragma: no cover - compiled
        n_sel = sel.shape[0]
        n_threads = t_first_bey.shape[0]
        chunk = (n_sel + n_threads - 1) // n_threads
        for t in prange(n_threads):
            lo = t * chunk
            hi = lo + chunk
            if hi > n_sel:
                hi = n_sel
            for j in range(n_qc):
                t_first_bey[t, j] = -1
            for lay in range(n_layers):
                t_outside[t, lay] = 0
                t_outside_w[t, lay] = 0
            for k in range(lo, hi):
                p = sel[k]
                ru_v = 0
                rv_v = 0
                ref_ok = False
                if has_ref:
                    rc = int(ref_cell[p])
                    rl = int(ref_layer[p]) if has_ref_depth else 0
                    if rc >= 0 and rl >= 0:
                        ru_v = int(ref_iu[rl, rc])
                        rv_v = int(ref_iv[rl, rc])
                        ref_ok = (ru_v != ref_invalid) and (rv_v != ref_invalid)
                    if not ref_ok:
                        ru_v = 0
                        rv_v = 0

                all_fin = True
                any_bey = False
                for j in range(n_qc):
                    if j == 0:
                        x = r0[p]
                    elif j == 1:
                        x = r1[p]
                    elif j == 2:
                        x = r2[p]
                    elif j == 3:
                        x = r3[p]
                    elif j == 4:
                        x = r4[p]
                    elif j == 5:
                        x = r5[p]
                    elif j == 6:
                        x = r6[p]
                    else:
                        x = r7[p]
                    ec = q_eddy_code[j]
                    if ec == 0:
                        r = np.rint(x / q_quantum[j])
                        fin = math.isfinite(x)
                        bey = fin and not (abs(r) <= q_imax[j])
                        out_iq[k, j] = np.int64(r) if (fin and not bey) else np.int64(0)
                    else:
                        rc_f = np.rint(x / q_quantum[j])
                        ref_c = ru_v if ec == 1 else rv_v
                        re = rc_f - float(ref_c)
                        fin = math.isfinite(x) and ref_ok
                        bey = fin and not (abs(re) <= q_imax[j])
                        out_iq[k, j] = np.int64(re) if (fin and not bey) else np.int64(0)
                    if not fin:
                        all_fin = False
                    if bey:
                        any_bey = True
                        if t_first_bey[t, j] < 0:
                            t_first_bey[t, j] = k

                if not all_fin:
                    out_flag[k] = np.int8(2)
                elif any_bey:
                    out_flag[k] = np.int8(3)
                else:
                    out_flag[k] = np.int8(1)

                flat = base_offset
                bad = window_bad
                if n_by > 0:
                    iv = np.int64(by0[p])
                    if iv < 0:
                        bad = True
                    else:
                        flat += iv * sb0
                if n_by > 1:
                    iv = np.int64(by1[p])
                    if iv < 0:
                        bad = True
                    else:
                        flat += iv * sb1
                if n_by > 2:
                    iv = np.int64(by2[p])
                    if iv < 0:
                        bad = True
                    else:
                        flat += iv * sb2
                if n_by > 3:
                    iv = np.int64(by3[p])
                    if iv < 0:
                        bad = True
                    else:
                        flat += iv * sb3
                if n_by > 4:
                    iv = np.int64(by4[p])
                    if iv < 0:
                        bad = True
                    else:
                        flat += iv * sb4
                if has_class:
                    flat += np.int64(hash_class[p]) * stride_class

                qp = weight_q[p] if weighted else np.int64(0)
                if not has_label:
                    if bad:
                        out_bidx[0, k] = -1
                        t_outside[t, 0] += 1
                        if weighted:
                            t_outside_w[t, 0] += qp
                    else:
                        out_bidx[0, k] = flat
                else:
                    for lay in range(n_layers):
                        lv = np.int64(labels_2d[lay, p])
                        if bad or lv < 0:
                            out_bidx[lay, k] = -1
                            t_outside[t, lay] += 1
                            if weighted:
                                t_outside_w[t, lay] += qp
                        else:
                            out_bidx[lay, k] = flat + lay * stride_layer + lv * stride_label

    @njit(parallel=True, cache=True)
    def _sums_prepare_extra_q_kernel(
        sel, q_off,
        r0, r1, r2, r3, r4, r5, r6, r7, n_qc,
        q_quantum, q_imax, q_eddy_code,
        has_ref, ref_cell, has_ref_depth, ref_layer, ref_iu, ref_iv, ref_invalid,
        out_iq, out_flag, t_first_bey,
    ):  # pragma: no cover - compiled
        n_sel = sel.shape[0]
        n_threads = t_first_bey.shape[0]
        chunk = (n_sel + n_threads - 1) // n_threads
        for t in prange(n_threads):
            lo = t * chunk
            hi = lo + chunk
            if hi > n_sel:
                hi = n_sel
            for j in range(n_qc):
                t_first_bey[t, q_off + j] = -1
            for k in range(lo, hi):
                p = sel[k]
                ru_v = 0
                rv_v = 0
                ref_ok = False
                if has_ref:
                    rc = int(ref_cell[p])
                    rl = int(ref_layer[p]) if has_ref_depth else 0
                    if rc >= 0 and rl >= 0:
                        ru_v = int(ref_iu[rl, rc])
                        rv_v = int(ref_iv[rl, rc])
                        ref_ok = (ru_v != ref_invalid) and (rv_v != ref_invalid)
                    if not ref_ok:
                        ru_v = 0
                        rv_v = 0
                fl = out_flag[k]
                all_fin = fl != 2
                any_bey = fl == 3
                for j in range(n_qc):
                    qj = q_off + j
                    if j == 0:
                        x = r0[p]
                    elif j == 1:
                        x = r1[p]
                    elif j == 2:
                        x = r2[p]
                    elif j == 3:
                        x = r3[p]
                    elif j == 4:
                        x = r4[p]
                    elif j == 5:
                        x = r5[p]
                    elif j == 6:
                        x = r6[p]
                    else:
                        x = r7[p]
                    ec = q_eddy_code[qj]
                    if ec == 0:
                        r = np.rint(x / q_quantum[qj])
                        fin = math.isfinite(x)
                        bey = fin and not (abs(r) <= q_imax[qj])
                        out_iq[k, qj] = np.int64(r) if (fin and not bey) else np.int64(0)
                    else:
                        rc_f = np.rint(x / q_quantum[qj])
                        ref_c = ru_v if ec == 1 else rv_v
                        re = rc_f - float(ref_c)
                        fin = math.isfinite(x) and ref_ok
                        bey = fin and not (abs(re) <= q_imax[qj])
                        out_iq[k, qj] = np.int64(re) if (fin and not bey) else np.int64(0)
                    if not fin:
                        all_fin = False
                    if bey:
                        any_bey = True
                        if t_first_bey[t, qj] < 0:
                            t_first_bey[t, qj] = k
                if not all_fin:
                    out_flag[k] = np.int8(2)
                elif any_bey:
                    out_flag[k] = np.int8(3)
                else:
                    out_flag[k] = np.int8(1)

    @njit(parallel=True, cache=True)
    def _sums_scatter_partials_kernel(
        sel, out_bidx, out_flag, out_iq,
        n_q, n_prod, prod_a, prod_b, weighted, weight_q, partials,
    ):  # pragma: no cover - compiled
        n_layers = out_bidx.shape[0]
        n_sel = sel.shape[0]
        n_threads = partials.shape[0]
        half = 3 + n_q + n_prod
        chunk = (n_sel + n_threads - 1) // n_threads
        for t in prange(n_threads):
            lo = t * chunk
            hi = lo + chunk
            if hi > n_sel:
                hi = n_sel
            for k in range(lo, hi):
                fl = out_flag[k]
                qp = weight_q[sel[k]] if weighted else np.int64(0)
                for lay in range(n_layers):
                    b = out_bidx[lay, k]
                    if b < 0:
                        continue
                    if fl == 1:
                        partials[t, b, 0] += 1
                        for j in range(n_q):
                            partials[t, b, 3 + j] += out_iq[k, j]
                        for pi in range(n_prod):
                            partials[t, b, 3 + n_q + pi] += (
                                out_iq[k, prod_a[pi]] * out_iq[k, prod_b[pi]]
                            )
                        if weighted:
                            partials[t, b, half] += qp
                            for j in range(n_q):
                                partials[t, b, half + 3 + j] += qp * out_iq[k, j]
                            for pi in range(n_prod):
                                partials[t, b, half + 3 + n_q + pi] += qp * (
                                    out_iq[k, prod_a[pi]] * out_iq[k, prod_b[pi]]
                                )
                    elif fl == 2:
                        partials[t, b, 1] += 1
                        if weighted:
                            partials[t, b, half + 1] += qp
                    elif fl == 3:
                        partials[t, b, 2] += 1
                        if weighted:
                            partials[t, b, half + 2] += qp

    @njit(parallel=True, cache=True)
    def _sums_count_buckets_kernel(out_bidx, n_bins, n_stripes, counts,
                                   bad_flags):  # pragma: no cover
        n_layers = out_bidx.shape[0]
        n_sel = out_bidx.shape[1]
        n_threads = counts.shape[0]
        chunk = (n_sel + n_threads - 1) // n_threads
        for t in prange(n_threads):
            lo = t * chunk
            hi = lo + chunk
            if hi > n_sel:
                hi = n_sel
            for s in range(n_stripes):
                counts[t, s] = 0
            bad = np.int64(-1)
            for lay in range(n_layers):
                for k in range(lo, hi):
                    b = out_bidx[lay, k]
                    if b >= 0:
                        if b >= n_bins:
                            bad = b
                            break
                        s = (b * n_stripes) // n_bins
                        counts[t, s] += 1
                if bad >= 0:
                    break
            bad_flags[t] = bad

    @njit(parallel=True, cache=True)
    def _sums_partition_buckets_kernel(out_bidx, n_bins, n_stripes, offsets,
                                       p_b, p_k):  # pragma: no cover
        n_layers = out_bidx.shape[0]
        n_sel = out_bidx.shape[1]
        n_threads = offsets.shape[0]
        chunk = (n_sel + n_threads - 1) // n_threads
        for t in prange(n_threads):
            lo = t * chunk
            hi = lo + chunk
            if hi > n_sel:
                hi = n_sel
            for lay in range(n_layers):
                for k in range(lo, hi):
                    b = out_bidx[lay, k]
                    if 0 <= b < n_bins:
                        s = (b * n_stripes) // n_bins
                        pos = offsets[t, s]
                        p_b[pos] = b
                        p_k[pos] = k
                        offsets[t, s] = pos + 1

    @njit(parallel=True, cache=True)
    def _sums_scatter_buckets_kernel(
        sel, p_b, p_k, bucket_bounds, out_flag, out_iq,
        q_off, n_sc, p_off, n_pc, prod_a, prod_b,
        do_counts, weighted, weight_q,
        acc_n, acc_inv, acc_bey,
        s0, s1, s2, s3, s4, s5, s6, s7,
        p0, p1, p2, p3, p4, p5, p6, p7,
    ):  # pragma: no cover - compiled
        n_stripes = bucket_bounds.shape[0] - 1
        for st in prange(n_stripes):
            lo = bucket_bounds[st]
            hi = bucket_bounds[st + 1]
            for pos in range(lo, hi):
                b = p_b[pos]
                k = p_k[pos]
                fl = out_flag[k]
                if fl == 1:
                    if weighted:
                        qp = weight_q[sel[k]]
                        if do_counts:
                            acc_n[b] += qp
                        if n_sc > 0:
                            s0[b] += qp * out_iq[k, q_off]
                        if n_sc > 1:
                            s1[b] += qp * out_iq[k, q_off + 1]
                        if n_sc > 2:
                            s2[b] += qp * out_iq[k, q_off + 2]
                        if n_sc > 3:
                            s3[b] += qp * out_iq[k, q_off + 3]
                        if n_sc > 4:
                            s4[b] += qp * out_iq[k, q_off + 4]
                        if n_sc > 5:
                            s5[b] += qp * out_iq[k, q_off + 5]
                        if n_sc > 6:
                            s6[b] += qp * out_iq[k, q_off + 6]
                        if n_sc > 7:
                            s7[b] += qp * out_iq[k, q_off + 7]
                        if n_pc > 0:
                            p0[b] += qp * (out_iq[k, prod_a[p_off]] * out_iq[k, prod_b[p_off]])
                        if n_pc > 1:
                            p1[b] += qp * (out_iq[k, prod_a[p_off + 1]] * out_iq[k, prod_b[p_off + 1]])
                        if n_pc > 2:
                            p2[b] += qp * (out_iq[k, prod_a[p_off + 2]] * out_iq[k, prod_b[p_off + 2]])
                        if n_pc > 3:
                            p3[b] += qp * (out_iq[k, prod_a[p_off + 3]] * out_iq[k, prod_b[p_off + 3]])
                        if n_pc > 4:
                            p4[b] += qp * (out_iq[k, prod_a[p_off + 4]] * out_iq[k, prod_b[p_off + 4]])
                        if n_pc > 5:
                            p5[b] += qp * (out_iq[k, prod_a[p_off + 5]] * out_iq[k, prod_b[p_off + 5]])
                        if n_pc > 6:
                            p6[b] += qp * (out_iq[k, prod_a[p_off + 6]] * out_iq[k, prod_b[p_off + 6]])
                        if n_pc > 7:
                            p7[b] += qp * (out_iq[k, prod_a[p_off + 7]] * out_iq[k, prod_b[p_off + 7]])
                    else:
                        if do_counts:
                            acc_n[b] += 1
                        if n_sc > 0:
                            s0[b] += out_iq[k, q_off]
                        if n_sc > 1:
                            s1[b] += out_iq[k, q_off + 1]
                        if n_sc > 2:
                            s2[b] += out_iq[k, q_off + 2]
                        if n_sc > 3:
                            s3[b] += out_iq[k, q_off + 3]
                        if n_sc > 4:
                            s4[b] += out_iq[k, q_off + 4]
                        if n_sc > 5:
                            s5[b] += out_iq[k, q_off + 5]
                        if n_sc > 6:
                            s6[b] += out_iq[k, q_off + 6]
                        if n_sc > 7:
                            s7[b] += out_iq[k, q_off + 7]
                        if n_pc > 0:
                            p0[b] += out_iq[k, prod_a[p_off]] * out_iq[k, prod_b[p_off]]
                        if n_pc > 1:
                            p1[b] += out_iq[k, prod_a[p_off + 1]] * out_iq[k, prod_b[p_off + 1]]
                        if n_pc > 2:
                            p2[b] += out_iq[k, prod_a[p_off + 2]] * out_iq[k, prod_b[p_off + 2]]
                        if n_pc > 3:
                            p3[b] += out_iq[k, prod_a[p_off + 3]] * out_iq[k, prod_b[p_off + 3]]
                        if n_pc > 4:
                            p4[b] += out_iq[k, prod_a[p_off + 4]] * out_iq[k, prod_b[p_off + 4]]
                        if n_pc > 5:
                            p5[b] += out_iq[k, prod_a[p_off + 5]] * out_iq[k, prod_b[p_off + 5]]
                        if n_pc > 6:
                            p6[b] += out_iq[k, prod_a[p_off + 6]] * out_iq[k, prod_b[p_off + 6]]
                        if n_pc > 7:
                            p7[b] += out_iq[k, prod_a[p_off + 7]] * out_iq[k, prod_b[p_off + 7]]
                elif do_counts:
                    if fl == 2:
                        acc_inv[b] += weight_q[sel[k]] if weighted else np.int64(1)
                    elif fl == 3:
                        acc_bey[b] += weight_q[sel[k]] if weighted else np.int64(1)


def _sums_scatter_striped_kernel(
    sel, p_b, p_k, bucket_bounds, out_flag, out_iq,
    q_off, n_sc, p_off, n_pc, prod_a, prod_b,
    do_counts, use_weight, weight_q,
    acc_n, acc_inv, acc_bey,
    s0, s1, s2, s3, s4, s5, s6, s7,
    p0, p1, p2, p3, p4, p5, p6, p7,
):
    """Scatter pre-partitioned disjoint bin stripes into flat ``Sums`` accumulators."""
    _sums_scatter_buckets_kernel(
        sel, p_b, p_k, bucket_bounds, out_flag, out_iq,
        q_off, n_sc, p_off, n_pc, prod_a, prod_b,
        do_counts, use_weight, weight_q,
        acc_n, acc_inv, acc_bey,
        s0, s1, s2, s3, s4, s5, s6, s7,
        p0, p1, p2, p3, p4, p5, p6, p7,
    )


def _unit_quantity(q: Quantity) -> Quantity:
    """``q`` with quantum 1: the rule of a value already in integer units."""
    return Quantity(q.name, q.units, 1.0, q.max, q.i_max)


@register_item("sums")
class Sums(Counts):
    """Fixed-point sums and products of sampled quantities per bin.

    Inherits the sampling schedule (``every_steps``, ``every_steps_origin``),
    follow-up cutoff (``min_follow_up_days``), binning (:meth:`_index`) and
    coordinates (:meth:`coords`) of :class:`~kelp.statistics.items.Counts`;
    eligible particles are those with post-hook status ``ALIVE`` (for an
    item of ``delta_<name>`` quantities, also with pre-step status ``ALIVE``).
    """

    primary_array: ClassVar[str] = "n"

    def __init__(self, spec: ItemSpec, inputs: ResolvedInputs) -> None:
        super().__init__(spec, inputs)
        self._status = "alive"
        opts = spec.options
        self._quantities: Tuple[str, ...] = tuple(str(q) for q in opts["quantities"])
        # an item of per-step changes lists delta_<name> quantities only (the
        # parser refuses a mix with plain quantities)
        self._delta: bool = all(q.startswith(_DELTA_PREFIX) for q in self._quantities)
        self._delta_base: Tuple[str, ...] = (
            tuple(q[len(_DELTA_PREFIX):] for q in self._quantities) if self._delta else ())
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
        self._q_quantum: Optional[np.ndarray] = None
        self._q_imax: Optional[np.ndarray] = None
        self._q_eddy_code: Optional[np.ndarray] = None
        self._prod_a: Optional[np.ndarray] = None
        self._prod_b: Optional[np.ndarray] = None
        self._sums_flat: List[np.ndarray] = []
        self._prods_flat: List[np.ndarray] = []
        self._wsums_flat: List[np.ndarray] = []
        self._wprods_flat: List[np.ndarray] = []
        self._dummy_i64: np.ndarray = np.zeros(1, dtype=np.int64)
        self._dummy_i32: np.ndarray = np.zeros(1, dtype=np.int32)
        self._dummy_i32_2d: np.ndarray = np.zeros((1, 1), dtype=np.int32)
        self._dummy_f64: np.ndarray = np.zeros(1, dtype=np.float64)
        self._dummy_u8: np.ndarray = np.zeros(1, dtype=np.uint8)

    # -- sampling needs ----------------------------------------------------

    def sample_needs(self) -> Tuple[FrozenSet[str], bool]:
        """The quantities sampled at the step end (``u_eddy`` maps to ``u``,
        ``v_eddy`` to ``v``; ``z`` and ``age`` come from the states); for an
        item of ``delta_<name>`` quantities the names ``<name>``, sampled at
        both ends of the step."""
        if self._delta:
            return frozenset(self._delta_base), True
        return frozenset(EDDY_COMPONENT.get(q, q) for q in self._quantities), False

    def scratch_bytes(self, n_particles: int) -> int:
        """Per-step integer sample scratch (``8 * len(quantities) * P``); an
        item of ``delta_<name>`` quantities adds its float64 changes, integer
        and physical (``16 * len(quantities) * P``)."""
        per = 24 if self._delta else 8
        return per * len(self._quantities) * int(n_particles)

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
        needed = (list(self._quantities) + list(self._delta_base)
                  + [EDDY_COMPONENT[q] for q in self._quantities if q in EDDY_COMPONENT])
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
        if "class" in self.spec.by:
            _require_hash_class(self.name, ctx)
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

        Q = ctx.quantities
        q_to_idx = {q: i for i, q in enumerate(self._quantities)}
        # a change enters the kernels already in integer units (quantum 1)
        self._q_quantum = np.array(
            [1.0 if self._delta else float(Q[EDDY_COMPONENT.get(q, q)].quantum)
             for q in self._quantities],
            dtype=np.float64,
        )
        self._q_imax = np.array(
            [float(Q[q].i_max) for q in self._quantities], dtype=np.float64,
        )
        self._q_eddy_code = np.array(
            [1 if q == "u_eddy" else (2 if q == "v_eddy" else 0) for q in self._quantities],
            dtype=np.int8,
        )
        self._prod_a = np.array([q_to_idx[a] for a, _ in self._products], dtype=np.int32)
        self._prod_b = np.array([q_to_idx[b] for _, b in self._products], dtype=np.int32)
        self._sums_flat = [self._sums[q].reshape(-1) for q in self._quantities]
        self._prods_flat = [self._prod_sums[p].reshape(-1) for p in self._products]
        if self._weighted:
            self._wsums_flat = [self._wsums[q].reshape(-1) for q in self._quantities]
            self._wprods_flat = [self._wprod_sums[p].reshape(-1) for p in self._products]
        else:
            self._wsums_flat = []
            self._wprods_flat = []

    def _delta_changes(self, view: StepView,
                       keep: np.ndarray) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """Per ``delta_<name>`` quantity: the integer change ``dI`` (float64
        ``(P,)``, integer-valued; NaN where an end is not finite, the finite
        sentinel ``copysign(1e300, x1 - x0)`` where an end's ``|rint(x / q)|``
        reaches ``2**53``) and the physical change ``x1 - x0`` (for the
        refusal message), for the particles of ``keep``."""
        Q = self._ctx.quantities
        bases = list(dict.fromkeys(self._delta_base))
        x0s = view.sample_many(bases, "start", keep)
        x1s = view.sample_many(bases, "end", keep)
        out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for q, base in zip(self._quantities, self._delta_base):
            x0 = np.asarray(x0s[base], dtype=np.float64)
            x1 = np.asarray(x1s[base], dtype=np.float64)
            r0 = rounded(x0, Q[base])
            r1 = rounded(x1, Q[base])
            fin = np.isfinite(x0) & np.isfinite(x1)
            with np.errstate(invalid="ignore", over="ignore"):
                change = x1 - x0
                huge = fin & ~((np.abs(r0) < _DELTA_HUGE) & (np.abs(r1) < _DELTA_HUGE))
                d = np.where(fin, r1 - r0, np.nan)
            d[huge] = np.copysign(_DELTA_SENTINEL, change[huge])
            out[q] = (d, change)
        return out

    def _update_numpy(self, view: StepView, keep: np.ndarray, sel: np.ndarray) -> None:
        """Pure-NumPy fallback when Numba is unavailable."""
        ctx = self._ctx
        g = view.g
        n = int(sel.size)
        Q = ctx.quantities
        sampled: Dict[str, np.ndarray] = {}
        ints: Dict[str, np.ndarray] = {}
        finites: Dict[str, np.ndarray] = {}
        beyonds: Dict[str, np.ndarray] = {}
        raw_vals: Dict[str, np.ndarray] = {}

        if self._delta:
            for q, (d_full, change) in self._delta_changes(view, keep).items():
                iq, fin, bey = integer_samples(d_full[sel], _unit_quantity(Q[q]))
                ints[q] = iq
                finites[q] = fin
                beyonds[q] = bey
                raw_vals[q] = change[sel]
        for q in self._quantities:
            if q in EDDY_COMPONENT or self._delta:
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

        if self._labelled:
            layer = np.arange(bad.shape[0], dtype=np.int64)[:, None]
            oidx = np.where(bad, layer, -1)
        else:
            oidx = np.where(bad, 0, -1)
        scatter_add(self._outside, oidx.astype(np.int64, copy=False).reshape(-1))
        if self._weighted:
            _scatter_weights(self._outside_weight, oidx, q_sel)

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
        # ALIVE only: a SURFACED, SETTLED or RETIRED particle (statuses of
        # modules) is never summed in this version of KELP
        keep = view.status1 == _ALIVE
        if self._delta:
            # a change counts over a step from ALIVE to ALIVE only
            keep = keep & (view.status0 == _ALIVE)
        sel = np.flatnonzero(keep).astype(np.int64, copy=False)
        n = int(sel.size)
        if n == 0:
            return
        if not _HAVE_NUMBA:
            self._update_numpy(view, keep, sel)
            return

        Q = ctx.quantities
        changes: Dict[str, np.ndarray] = {}
        if self._delta:
            raw_list: List[np.ndarray] = []
            for q, (d_full, change) in self._delta_changes(view, keep).items():
                raw_list.append(np.ascontiguousarray(d_full, dtype=np.float64))
                changes[q] = change
        else:
            unique_comps = list(dict.fromkeys(EDDY_COMPONENT.get(q, q)
                                              for q in self._quantities))
            sampled_full = {
                comp: np.ascontiguousarray(arr, dtype=np.float64)
                for comp, arr in view.sample_many(unique_comps, "end", keep).items()
            }
            raw_list = [sampled_full[EDDY_COMPONENT.get(q, q)] for q in self._quantities]

        has_ref = self._reference is not None
        if has_ref:
            ref = self._reference
            ref_cell = np.ascontiguousarray(view.cell(ref.grid), dtype=np.int32)
            has_ref_depth = ref.depth_bins is not None
            ref_layer = (np.ascontiguousarray(view.depth_bin(ref.depth_bins), dtype=np.int32)
                         if has_ref_depth else self._dummy_i32)
            ref_iu = ref.iu
            ref_iv = ref.iv
        else:
            ref_cell = self._dummy_i32
            has_ref_depth = False
            ref_layer = self._dummy_i32
            ref_iu = self._dummy_i32_2d
            ref_iv = self._dummy_i32_2d

        sp, st = self.spec, self._stride
        by_list: List[np.ndarray] = []
        by_stride_list: List[int] = []
        base_offset = 0
        window_bad = False
        has_class = False
        hash_class = self._dummy_u8
        stride_class = 0
        labels_2d = self._dummy_i32_2d
        stride_layer = 0
        stride_label = 0
        for key in sp.by:
            if key == "window":
                w = view.window_end(sp.window)
                if w < 0:
                    window_bad = True
                else:
                    base_offset += int(w) * int(st["window"])
            elif key == "cell":
                by_list.append(np.ascontiguousarray(view.cell(sp.grid), dtype=np.int32))
                by_stride_list.append(int(st["cell"]))
            elif key == "depth":
                by_list.append(np.ascontiguousarray(view.depth_bin(sp.depth_bins), dtype=np.int32))
                by_stride_list.append(int(st["depth"]))
            elif key == "cohort":
                by_list.append(np.ascontiguousarray(ctx.cohort, dtype=np.int32))
                by_stride_list.append(int(st["cohort"]))
            elif key == "age":
                by_list.append(np.ascontiguousarray(view.age_bin_end(sp.age_bins), dtype=np.int32))
                by_stride_list.append(int(st["age"]))
            elif key == "group":
                by_list.append(np.ascontiguousarray(ctx.group, dtype=np.int32))
                by_stride_list.append(int(st["group"]))
            elif key == "class":
                has_class = True
                hash_class = np.ascontiguousarray(ctx.hash_class, dtype=np.uint8)
                stride_class = int(st["class"])
            elif key == "label":
                labels_2d = np.ascontiguousarray(view.label(sp.labels), dtype=np.int32)
                stride_layer = int(st["layer"])
                stride_label = int(st["label"])
        n_by = len(by_list)
        by_pad = by_list + [self._dummy_i32] * (5 - n_by)
        sb_pad = by_stride_list + [0] * (5 - n_by)

        n_q = len(self._quantities)
        n_prod = len(self._products)
        n_layers = self._n_layers if self._labelled else 1
        n_threads = max(1, int(get_num_threads()))
        weight_q = (np.ascontiguousarray(ctx.weight_q, dtype=np.int64)
                    if self._weighted else self._dummy_i64)

        out_iq = np.empty((n, n_q), dtype=np.int64)
        out_flag = np.empty(n, dtype=np.int8)
        out_bidx = np.empty((n_layers, n), dtype=np.int64)
        t_first_bey = np.empty((n_threads, n_q), dtype=np.int64)
        t_outside = np.empty((n_threads, n_layers), dtype=np.int64)
        t_outside_w = np.empty((n_threads, n_layers), dtype=np.int64)

        n_qc0 = min(n_q, 8)
        r_pad0 = raw_list[:n_qc0] + [self._dummy_f64] * (8 - n_qc0)
        _sums_prepare_kernel(
            sel,
            r_pad0[0], r_pad0[1], r_pad0[2], r_pad0[3],
            r_pad0[4], r_pad0[5], r_pad0[6], r_pad0[7], n_qc0,
            self._q_quantum, self._q_imax, self._q_eddy_code,
            has_ref, ref_cell, has_ref_depth, ref_layer, ref_iu, ref_iv, int(REFERENCE_INVALID),
            by_pad[0], by_pad[1], by_pad[2], by_pad[3], by_pad[4], n_by,
            sb_pad[0], sb_pad[1], sb_pad[2], sb_pad[3], sb_pad[4],
            int(base_offset), window_bad,
            has_class, hash_class, int(stride_class),
            self._labelled, labels_2d, n_layers, stride_layer, stride_label,
            self._weighted, weight_q,
            out_iq, out_flag, out_bidx, t_first_bey, t_outside, t_outside_w,
        )
        for q_off in range(8, n_q, 8):
            n_qc = min(n_q - q_off, 8)
            r_pad = raw_list[q_off:q_off + n_qc] + [self._dummy_f64] * (8 - n_qc)
            _sums_prepare_extra_q_kernel(
                sel, q_off,
                r_pad[0], r_pad[1], r_pad[2], r_pad[3],
                r_pad[4], r_pad[5], r_pad[6], r_pad[7], n_qc,
                self._q_quantum, self._q_imax, self._q_eddy_code,
                has_ref, ref_cell, has_ref_depth, ref_layer, ref_iu, ref_iv,
                int(REFERENCE_INVALID),
                out_iq, out_flag, t_first_bey,
            )

        # Under beyond_max: refuse, any listed quantity beyond its bound stops the run
        # before updating any accumulator.
        if ctx.beyond_max == "refuse":
            for j, q in enumerate(self._quantities):
                col = t_first_bey[:, j]
                hits = col[col >= 0]
                if hits.size:
                    k_first = int(hits.min())
                    p_idx = int(sel[k_first])
                    pid = int(ctx.particle_offset) + p_idx
                    if self._delta:
                        val = float(changes[q][p_idx])
                    elif self._q_eddy_code[j] == 0:
                        val = float(raw_list[j][p_idx])
                    else:
                        ref = self._reference
                        rc = int(ref_cell[p_idx])
                        rl = int(ref_layer[p_idx]) if has_ref_depth else 0
                        ref_c = int(ref.iu[rl, rc] if self._q_eddy_code[j] == 1 else ref.iv[rl, rc])
                        comp = EDDY_COMPONENT[q]
                        val = float(raw_list[j][p_idx]) - float(ref_c) * Q[comp].quantum
                    qq = Q[q]
                    fix = ("a larger statistics.headroom.steps" if q == "age"
                           else f"a larger statistics.quantities.{q}.max")
                    raise ValueError(
                        f"statistics item {self.name!r}: quantity {q!r} = {val!r} at step {g} "
                        f"(particle {pid}) is beyond its bound max = {qq.max!r} "
                        f"(i_max {qq.i_max}); valid: {fix}, or statistics.beyond_max: count")

        acc_n = self._n.reshape(-1)
        acc_inv = self._invalid.reshape(-1)
        acc_bey = self._beyond.reshape(-1)
        acc_nw = self._n_weight.reshape(-1) if self._weighted else self._dummy_i64
        acc_invw = self._invalid_weight.reshape(-1) if self._weighted else self._dummy_i64
        acc_beyw = self._beyond_weight.reshape(-1) if self._weighted else self._dummy_i64

        n_bins = int(acc_n.size)
        n_slots = (3 + n_q + n_prod) * (2 if self._weighted else 1)
        if n_bins > 0:
            if n_threads > 1 and _use_partials(n_bins, n_slots, n_threads):
                partials = np.zeros((n_threads, n_bins, n_slots), dtype=np.int64)
                _sums_scatter_partials_kernel(
                    sel, out_bidx, out_flag, out_iq,
                    n_q, n_prod, self._prod_a, self._prod_b, self._weighted, weight_q, partials,
                )
                for t in range(1, n_threads):
                    partials[0] += partials[t]
                reduced = partials[0]
                half = 3 + n_q + n_prod
                acc_n += reduced[:, 0]
                acc_inv += reduced[:, 1]
                acc_bey += reduced[:, 2]
                for j, fv in enumerate(self._sums_flat):
                    fv += reduced[:, 3 + j]
                for pi, fv in enumerate(self._prods_flat):
                    fv += reduced[:, 3 + n_q + pi]
                if self._weighted:
                    acc_nw += reduced[:, half]
                    acc_invw += reduced[:, half + 1]
                    acc_beyw += reduced[:, half + 2]
                    for j, fv in enumerate(self._wsums_flat):
                        fv += reduced[:, half + 3 + j]
                    for pi, fv in enumerate(self._wprods_flat):
                        fv += reduced[:, half + 3 + n_q + pi]
            else:
                n_stripes = min(n_threads, n_bins)
                counts = np.empty((n_threads, n_stripes), dtype=np.int64)
                bad_flags = np.empty(n_threads, dtype=np.int64)
                _sums_count_buckets_kernel(out_bidx, n_bins, n_stripes, counts, bad_flags)
                bad_hits = bad_flags[bad_flags >= 0]
                if bad_hits.size:
                    raise IndexError(
                        f"statistics item {self.name!r}: bin index {int(bad_hits[0])} "
                        f"is out of range for {n_bins} bins")
                bucket_totals = counts.sum(axis=0)
                bucket_bounds = np.empty(n_stripes + 1, dtype=np.int64)
                bucket_bounds[0] = 0
                np.cumsum(bucket_totals, out=bucket_bounds[1:])
                total_valid = int(bucket_bounds[n_stripes])
                if total_valid > 0:
                    offsets = np.empty((n_threads, n_stripes), dtype=np.int64)
                    offsets[0] = bucket_bounds[:-1]
                    if n_threads > 1:
                        np.cumsum(counts[:-1], axis=0, out=offsets[1:])
                        offsets[1:] += bucket_bounds[:-1]
                    p_b = np.empty(total_valid, dtype=np.int64)
                    p_k = np.empty(total_valid, dtype=np.int64)
                    _sums_partition_buckets_kernel(
                        out_bidx, n_bins, n_stripes, offsets, p_b, p_k)
                    n_chunks = max(1, (n_q + 7) // 8, (n_prod + 7) // 8)
                    for c_idx in range(n_chunks):
                        q_off = c_idx * 8
                        p_off = c_idx * 8
                        n_sc = max(0, min(8, n_q - q_off))
                        n_pc = max(0, min(8, n_prod - p_off))
                        s_pad = self._sums_flat[q_off:q_off + n_sc] + [self._dummy_i64] * (8 - n_sc)
                        p_pad = self._prods_flat[p_off:p_off + n_pc] + [self._dummy_i64] * (8 - n_pc)
                        _sums_scatter_striped_kernel(
                            sel, p_b, p_k, bucket_bounds, out_flag, out_iq,
                            q_off, n_sc, p_off, n_pc, self._prod_a, self._prod_b,
                            c_idx == 0, False, weight_q,
                            acc_n, acc_inv, acc_bey,
                            s_pad[0], s_pad[1], s_pad[2], s_pad[3],
                            s_pad[4], s_pad[5], s_pad[6], s_pad[7],
                            p_pad[0], p_pad[1], p_pad[2], p_pad[3],
                            p_pad[4], p_pad[5], p_pad[6], p_pad[7],
                        )
                        if self._weighted:
                            ws_pad = self._wsums_flat[q_off:q_off + n_sc] + [self._dummy_i64] * (8 - n_sc)
                            wp_pad = self._wprods_flat[p_off:p_off + n_pc] + [self._dummy_i64] * (8 - n_pc)
                            _sums_scatter_striped_kernel(
                                sel, p_b, p_k, bucket_bounds, out_flag, out_iq,
                                q_off, n_sc, p_off, n_pc, self._prod_a, self._prod_b,
                                c_idx == 0, True, weight_q,
                                acc_nw, acc_invw, acc_beyw,
                                ws_pad[0], ws_pad[1], ws_pad[2], ws_pad[3],
                                ws_pad[4], ws_pad[5], ws_pad[6], ws_pad[7],
                                wp_pad[0], wp_pad[1], wp_pad[2], wp_pad[3],
                                wp_pad[4], wp_pad[5], wp_pad[6], wp_pad[7],
                            )

        if self._labelled:
            self._outside += t_outside.sum(axis=0)
            if self._weighted:
                self._outside_weight += t_outside_w.sum(axis=0)
        else:
            self._outside[()] += int(t_outside[:, 0].sum())
            if self._weighted:
                self._outside_weight[()] += int(t_outside_w[:, 0].sum())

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
        ``min_follow_up_days``, ``last_counted_g`` and ``measure``.

        ``rounding_term`` is the variance the rounding adds to a mean square
        (recorded, never subtracted): ``quantum**2 / 12`` for a quantity
        rounded once, ``quantum**2 / 6`` for a ``delta_<name>`` quantity, the
        difference of two independently rounded ends."""
        ctx = self._require()
        Q = ctx.quantities
        out: Dict[str, object] = {
            "quantities": {
                q: {"quantum": float(Q[q].quantum), "max": float(Q[q].max), "units": Q[q].units}
                for q in self._quantities
            },
            "rounding_term": {
                q: float(Q[q].quantum) ** 2 / (6.0 if self._delta else 12.0)
                for q in self._quantities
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
