"""In-run fixed-point moments at listed particle ages (``age_moments``).

Each particle contributes at most once per listed age ``tau_k``, at the end of
the global step ``g`` whose age in steps ``(g + 1) - max(release_step, 0)``
equals the whole-step count ``n_k = tau_k * 86400 / dt``.  Eligibility at a
matched age is decided in strict order:

1. With ``cohort`` in ``by``, a particle without a cohort (-1) adds 1 to
   ``no_cohort[k]``.
2. With ``field_index`` in ``by``, a particle without a finite field entry at
   release (``k0 == -1``) adds 1 to ``no_field[k]``.
3. A particle whose post-hook status is not ``ALIVE`` adds 1 to
   ``ended[k, end_state, <by>]`` (0: ``beached``, 1: ``outside``; with
   ``time.max_age_days``, 2: ``expired``).  A particle whose maximum age is
   ``N`` steps is ALIVE at age ``N`` (the end of its last step of motion) and
   ended ``expired`` from age ``N + 1``.
4. Otherwise each enabled block (``displacement``, ``across`` / ``along``,
   ``velocity``, ``davis``) is evaluated with matched validity across all
   values of the block: every value finite and within its bound adds to the
   block's count and every sum of the block; any non-finite value adds to
   ``invalid_<block>``; all finite with any value beyond its bound adds to
   ``beyond_<block>`` (under ``beyond_max: count``) or stops the run (under
   ``beyond_max: refuse``).

Zonal displacement uses an integer turn counter ``turns`` (int16 per particle,
checkpointed) so displacements remain continuous across the antimeridian:
``dx = ((lon + 360 * turns) - lon_r) * cos(lat_r * DEG2RAD) * METERS_PER_DEG_LAT``
and ``dy = (lat - lat_r) * METERS_PER_DEG_LAT``.  ``turns`` changes only in a
step with pre-step status ``ALIVE``, post-hook status ``ALIVE`` or ``BEACHED``,
and both longitudes finite: ``+1`` when ``lon1 - lon0 < -180.0``, ``-1`` when
``lon1 - lon0 > 180.0``.

When ``velocity`` is enabled, each particle's release velocity ``u_release``,
``v_release`` (int32 per particle, checkpointed) is sampled at the start of its
release step ``g == release_step`` (pre-step status ``ALIVE``) and stored as an
integer sample (plain ``u`` / ``v`` or integer-difference eddy velocity
``I(u) - I(u_ref)`` / ``I(v) - I(v_ref)`` against ``reference``), with
:data:`RELEASE_INVALID` for non-finite samples and :data:`RELEASE_BEYOND` for
samples beyond the velocity bound under ``beyond_max: count`` (refused at the
release step under ``beyond_max: refuse``).  Because the release velocity is
kept as int32 with two reserved values, a velocity bound ``i_max >= 2**31 - 1``
is refused in :meth:`AgeMoments.accumulators_for` (preflight, before any
output).

The release field index ``k0`` and release field values ``c_r = F_k0(x_r)`` and
``a_r = A_k0(x_r)`` are recomputed from the geographic release positions at
every start and are never checkpointed.

The module imports neither :mod:`kelp.tracking` nor
:mod:`kelp.statistics.sampler`.
"""
from __future__ import annotations

import math
from typing import ClassVar, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..core.geometry import DEG2RAD, METERS_PER_DEG_LAT
from ..core.particles import ParticleStatus
from .base import (Accumulator, DenseArray, PARTIAL_MAX_TOTAL_BYTES, ResolvedInputs, RunContext,
                   StateArray, Statistic, StepView, _use_partials, register_item, scatter_add)
from .clock import StatsClock, Windows
from .config import ItemSpec, check_along_across, snapshot_steps
from .fields import REFERENCE_INVALID
from .items import (END_STATES, END_STATES_EXPIRY, _class_values, _coord_dims, _group_values,
                    _n_classes, _n_cohorts, _n_groups, _require_group, _require_hash_class,
                    _require_weight_q, _strides)
from .quantities import Quantity, integer_samples, rounded

try:
    from numba import get_num_threads, njit, prange
    _HAVE_NUMBA = True
except ImportError:  # pragma: no cover
    _HAVE_NUMBA = False
    prange = range

    def get_num_threads() -> int:
        return 1

__all__ = ["AgeMoments", "RELEASE_INVALID", "RELEASE_BEYOND", "DISPLACEMENT_CONVENTION",
           "release_field_index"]

_ALIVE = int(ParticleStatus.ALIVE)
_BEACHED = int(ParticleStatus.BEACHED)
_OUTSIDE = int(ParticleStatus.OUTSIDE)
_EXPIRED = int(ParticleStatus.EXPIRED)
#: Maximum ``n_bins * n_slots`` per thread for per-thread partial accumulation
#: (additionally bounded across all threads by :data:`PARTIAL_MAX_TOTAL_BYTES`).
_AGE_MOMENTS_PARTIAL_MAX_ELEMS = 262144
_N_UNWEIGHTED_SLOTS = 48
_N_WEIGHTED_SLOTS = 96
#: Per-particle scratch of the striped block accumulation path
#: (``out_ints (n_sel, 8)`` int64 + ``out_flags (n_sel, 3)`` int8).
_STRIPED_SCRATCH_BYTES = 8 * 8 + 3 * 1

#: Reserved int32 value for a release velocity sample that is not finite.
RELEASE_INVALID = -2 ** 31
#: Reserved int32 value for a release velocity sample beyond its bound (``beyond_max: count``).
RELEASE_BEYOND = -2 ** 31 + 1
#: Exclusive upper limit on ``i_max`` for int32 release velocities with two reserved values.
_INT32_LIMIT = 2 ** 31 - 1

#: Convention stored in the ``displacement_convention`` item attribute.
DISPLACEMENT_CONVENTION = (
    "dx east, dy north in metres from the release position; physical, also in a backward run"
)

#: Coordinate -> dim map for ``age_moments`` (cohort table columns map to ``cohort``).
_COORD_DIM: Mapping[str, str] = {
    "ages_days": "moment_age",
    "end_state": "end_state",
    "field_index": "field_index",
    "group": "group",
    "class": "class",
}

_DISP_SUMS: Tuple[str, ...] = ("sum_dx", "sum_dy", "sum_dx__dx", "sum_dy__dy", "sum_dx__dy")
_VEL_SUMS: Tuple[str, ...] = (
    "sum_ur", "sum_ut", "sum_ur__ur", "sum_ut__ut", "sum_ur__ut",
    "sum_vr", "sum_vt", "sum_vr__vr", "sum_vt__vt", "sum_vr__vt",
    "sum_ur__vt", "sum_vr__ut",
)
_DAVIS_SUMS: Tuple[str, ...] = (
    "sum_ut__dx", "sum_ut__dy", "sum_vt__dx", "sum_vt__dy",
    "sum_ur__dx", "sum_ur__dy", "sum_vr__dx", "sum_vr__dy",
    "sum_davis_ut", "sum_davis_vt", "sum_davis_ur", "sum_davis_vr",
    "sum_davis_dx", "sum_davis_dy",
)

#: Ordered slot names for the fused accumulation kernels (0..47 unweighted, +48 weighted).
_SLOT_NAMES: Tuple[str, ...] = (
    # 0..7: displacement
    "n_disp", "invalid_disp", "beyond_disp",
    "sum_dx", "sum_dy", "sum_dx__dx", "sum_dy__dy", "sum_dx__dy",
    # 8..15: field
    "n_field", "invalid_field", "beyond_field",
    "sum_c", "sum_c__c", "sum_a", "sum_a__a", "sum_a__c",
    # 16..30: velocity
    "n_vel", "invalid_vel", "beyond_vel",
    "sum_ur", "sum_ut", "sum_ur__ur", "sum_ut__ut", "sum_ur__ut",
    "sum_vr", "sum_vt", "sum_vr__vr", "sum_vt__vt", "sum_vr__vt",
    "sum_ur__vt", "sum_vr__ut",
    # 31..47: davis
    "n_davis", "invalid_davis", "beyond_davis",
    "sum_ut__dx", "sum_ut__dy", "sum_vt__dx", "sum_vt__dy",
    "sum_ur__dx", "sum_ur__dy", "sum_vr__dx", "sum_vr__dy",
    "sum_davis_ut", "sum_davis_vt", "sum_davis_ur", "sum_davis_vr",
    "sum_davis_dx", "sum_davis_dy",
)

_COUNT_SLOTS = frozenset({
    "n_disp", "invalid_disp", "beyond_disp",
    "n_field", "invalid_field", "beyond_field",
    "n_vel", "invalid_vel", "beyond_vel",
    "n_davis", "invalid_davis", "beyond_davis",
})


if _HAVE_NUMBA:
    @njit(parallel=True, cache=True)
    def _age_moments_step_kernel(
        g, release_step, steps, s0, s1,
        has_disp, lon0, lon1, turns,
        has_vel, rel_mask, matched_k, t_rel_cnt, t_match_cnt,
    ):  # pragma: no cover - compiled
        n_p = s0.shape[0]
        n_steps_k = steps.shape[0]
        n_threads = t_match_cnt.shape[0]
        chunk = (n_p + n_threads - 1) // n_threads
        for t in prange(n_threads):
            lo = t * chunk
            hi = lo + chunk
            if hi > n_p:
                hi = n_p
            r_cnt = np.int64(0)
            m_cnt = np.int64(0)
            for i in range(lo, hi):
                a0 = s0[i]
                a1 = s1[i]
                if has_disp:
                    if a0 == _ALIVE and (a1 == _ALIVE or a1 == _BEACHED):
                        x0 = lon0[i]
                        x1 = lon1[i]
                        if math.isfinite(x0) and math.isfinite(x1):
                            dlon = x1 - x0
                            if dlon < -180.0:
                                turns[i] = np.int16(turns[i] + 1)
                            elif dlon > 180.0:
                                turns[i] = np.int16(turns[i] - 1)
                rs = release_step[i]
                if has_vel:
                    rm = (rs == g) and (a0 == _ALIVE)
                    rel_mask[i] = rm
                    if rm:
                        r_cnt += 1
                age_n = (g + 1) - rs
                lo_s = 0
                hi_s = n_steps_k
                while lo_s < hi_s:
                    mid = (lo_s + hi_s) >> 1
                    if steps[mid] < age_n:
                        lo_s = mid + 1
                    else:
                        hi_s = mid
                if lo_s < n_steps_k and steps[lo_s] == age_n:
                    matched_k[i] = np.int32(lo_s)
                    m_cnt += 1
                else:
                    matched_k[i] = np.int32(-1)
            t_rel_cnt[t] = r_cnt
            t_match_cnt[t] = m_cnt

    @njit(parallel=True, cache=True)
    def _compact_matched_kernel(matched_k, t_offs, out_sel, out_k):  # pragma: no cover
        n_p = matched_k.shape[0]
        n_threads = t_offs.shape[0] - 1
        chunk = (n_p + n_threads - 1) // n_threads
        for t in prange(n_threads):
            lo = t * chunk
            hi = lo + chunk
            if hi > n_p:
                hi = n_p
            pos = t_offs[t]
            for i in range(lo, hi):
                ki = matched_k[i]
                if ki >= 0:
                    out_sel[pos] = i
                    out_k[pos] = np.int64(ki)
                    pos += 1

    @njit(parallel=True, cache=True)
    def _age_moments_accum_partials_kernel(
        sel, bidx, weighted, weight_q,
        has_disp, lon1, lat1, lon_r, lat_r, turns, coslat,
        dx_q, dx_imax, dy_q, dy_imax,
        has_across, has_along, c_raw, c_r, c_q, c_imax, a_raw, a_r, a_q, a_imax,
        has_vel, has_ref, xut_full, xvt_full,
        ref_cell, has_ref_depth, ref_layer, ref_iu, ref_iv, ref_invalid,
        u_q, u_imax, v_q, v_imax,
        ur_raw, vr_raw, rel_invalid, rel_beyond,
        has_davis,
        t_acc, t_first_bey,
    ):  # pragma: no cover - compiled
        n_sel = sel.shape[0]
        n_threads = t_acc.shape[0]
        chunk = (n_sel + n_threads - 1) // n_threads
        for t in prange(n_threads):
            lo = t * chunk
            hi = lo + chunk
            if hi > n_sel:
                hi = n_sel
            for qj in range(6):
                t_first_bey[t, qj] = -1
            for m in range(lo, hi):
                p = sel[m]
                b = bidx[m]
                qp = weight_q[p] if weighted else np.int64(0)

                ix = np.int64(0)
                iy = np.int64(0)
                d_fin = False
                d_bey = False
                if has_disp:
                    dx = ((lon1[p] + 360.0 * float(turns[p])) - lon_r[p]) * coslat[p] * METERS_PER_DEG_LAT
                    dy = (lat1[p] - lat_r[p]) * METERS_PER_DEG_LAT
                    rx = np.rint(dx / dx_q)
                    fin_x = math.isfinite(dx)
                    bey_x = fin_x and not (abs(rx) <= dx_imax)
                    ry = np.rint(dy / dy_q)
                    fin_y = math.isfinite(dy)
                    bey_y = fin_y and not (abs(ry) <= dy_imax)
                    if bey_x and t_first_bey[t, 0] < 0:
                        t_first_bey[t, 0] = m
                    if bey_y and t_first_bey[t, 1] < 0:
                        t_first_bey[t, 1] = m
                    d_fin = fin_x and fin_y
                    d_bey = bey_x or bey_y
                    ix = np.int64(rx) if (fin_x and not bey_x) else np.int64(0)
                    iy = np.int64(ry) if (fin_y and not bey_y) else np.int64(0)
                    if not d_fin:
                        t_acc[t, b, 1] += 1
                        if weighted:
                            t_acc[t, b, 49] += qp
                    elif d_bey:
                        t_acc[t, b, 2] += 1
                        if weighted:
                            t_acc[t, b, 50] += qp
                    else:
                        ix2 = ix * ix
                        iy2 = iy * iy
                        ixy = ix * iy
                        t_acc[t, b, 0] += 1
                        t_acc[t, b, 3] += ix
                        t_acc[t, b, 4] += iy
                        t_acc[t, b, 5] += ix2
                        t_acc[t, b, 6] += iy2
                        t_acc[t, b, 7] += ixy
                        if weighted:
                            t_acc[t, b, 48] += qp
                            t_acc[t, b, 51] += qp * ix
                            t_acc[t, b, 52] += qp * iy
                            t_acc[t, b, 53] += qp * ix2
                            t_acc[t, b, 54] += qp * iy2
                            t_acc[t, b, 55] += qp * ixy

                if has_across:
                    cv = c_raw[m] - c_r[p]
                    rc = np.rint(cv / c_q)
                    fin_c = math.isfinite(cv)
                    bey_c = fin_c and not (abs(rc) <= c_imax)
                    if bey_c and t_first_bey[t, 2] < 0:
                        t_first_bey[t, 2] = m
                    ic = np.int64(rc) if (fin_c and not bey_c) else np.int64(0)
                    if has_along:
                        av = a_raw[m] - a_r[p]
                        ra = np.rint(av / a_q)
                        fin_a = math.isfinite(av)
                        bey_a = fin_a and not (abs(ra) <= a_imax)
                        if bey_a and t_first_bey[t, 3] < 0:
                            t_first_bey[t, 3] = m
                        ia = np.int64(ra) if (fin_a and not bey_a) else np.int64(0)
                        f_fin = fin_c and fin_a
                        f_bey = bey_c or bey_a
                    else:
                        ia = np.int64(0)
                        f_fin = fin_c
                        f_bey = bey_c
                    if not f_fin:
                        t_acc[t, b, 9] += 1
                        if weighted:
                            t_acc[t, b, 57] += qp
                    elif f_bey:
                        t_acc[t, b, 10] += 1
                        if weighted:
                            t_acc[t, b, 58] += qp
                    else:
                        ic2 = ic * ic
                        t_acc[t, b, 8] += 1
                        t_acc[t, b, 11] += ic
                        t_acc[t, b, 12] += ic2
                        if has_along:
                            ia2 = ia * ia
                            iac = ia * ic
                            t_acc[t, b, 13] += ia
                            t_acc[t, b, 14] += ia2
                            t_acc[t, b, 15] += iac
                        if weighted:
                            t_acc[t, b, 56] += qp
                            t_acc[t, b, 59] += qp * ic
                            t_acc[t, b, 60] += qp * ic2
                            if has_along:
                                t_acc[t, b, 61] += qp * ia
                                t_acc[t, b, 62] += qp * ia2
                                t_acc[t, b, 63] += qp * iac

                i_ur = np.int64(0)
                i_ut = np.int64(0)
                i_vr = np.int64(0)
                i_vt = np.int64(0)
                v_fin = False
                v_bey = False
                if has_vel:
                    xu = xut_full[p]
                    xv = xvt_full[p]
                    if has_ref:
                        rcell = int(ref_cell[p])
                        rlay = int(ref_layer[p]) if has_ref_depth else 0
                        ref_ok = False
                        ru_v = 0
                        rv_v = 0
                        if rcell >= 0 and rlay >= 0:
                            ru_v = int(ref_iu[rlay, rcell])
                            rv_v = int(ref_iv[rlay, rcell])
                            ref_ok = (ru_v != ref_invalid) and (rv_v != ref_invalid)
                        if not ref_ok:
                            ru_v = 0
                            rv_v = 0
                        ru = np.rint(xu / u_q)
                        reu = ru - float(ru_v)
                        fin_ut = math.isfinite(xu) and ref_ok
                        bey_ut = fin_ut and not (abs(reu) <= u_imax)
                        i_ut = np.int64(reu) if (fin_ut and not bey_ut) else np.int64(0)

                        rv = np.rint(xv / v_q)
                        rev = rv - float(rv_v)
                        fin_vt = math.isfinite(xv) and ref_ok
                        bey_vt = fin_vt and not (abs(rev) <= v_imax)
                        i_vt = np.int64(rev) if (fin_vt and not bey_vt) else np.int64(0)
                    else:
                        ru = np.rint(xu / u_q)
                        fin_ut = math.isfinite(xu)
                        bey_ut = fin_ut and not (abs(ru) <= u_imax)
                        i_ut = np.int64(ru) if (fin_ut and not bey_ut) else np.int64(0)

                        rv = np.rint(xv / v_q)
                        fin_vt = math.isfinite(xv)
                        bey_vt = fin_vt and not (abs(rv) <= v_imax)
                        i_vt = np.int64(rv) if (fin_vt and not bey_vt) else np.int64(0)
                    if bey_ut and t_first_bey[t, 4] < 0:
                        t_first_bey[t, 4] = m
                    if bey_vt and t_first_bey[t, 5] < 0:
                        t_first_bey[t, 5] = m

                    ur0 = int(ur_raw[p])
                    vr0 = int(vr_raw[p])
                    fin_ur = ur0 != rel_invalid
                    fin_vr = vr0 != rel_invalid
                    bey_ur = ur0 == rel_beyond
                    bey_vr = vr0 == rel_beyond
                    i_ur = np.int64(ur0) if (fin_ur and not bey_ur) else np.int64(0)
                    i_vr = np.int64(vr0) if (fin_vr and not bey_vr) else np.int64(0)
                    v_fin = fin_ur and fin_vr and fin_ut and fin_vt
                    v_bey = bey_ur or bey_vr or bey_ut or bey_vt
                    if not v_fin:
                        t_acc[t, b, 17] += 1
                        if weighted:
                            t_acc[t, b, 65] += qp
                    elif v_bey:
                        t_acc[t, b, 18] += 1
                        if weighted:
                            t_acc[t, b, 66] += qp
                    else:
                        ur2 = i_ur * i_ur
                        ut2 = i_ut * i_ut
                        urut = i_ur * i_ut
                        vr2 = i_vr * i_vr
                        vt2 = i_vt * i_vt
                        vrvt = i_vr * i_vt
                        urvt = i_ur * i_vt
                        vrut = i_vr * i_ut
                        t_acc[t, b, 16] += 1
                        t_acc[t, b, 19] += i_ur
                        t_acc[t, b, 20] += i_ut
                        t_acc[t, b, 21] += ur2
                        t_acc[t, b, 22] += ut2
                        t_acc[t, b, 23] += urut
                        t_acc[t, b, 24] += i_vr
                        t_acc[t, b, 25] += i_vt
                        t_acc[t, b, 26] += vr2
                        t_acc[t, b, 27] += vt2
                        t_acc[t, b, 28] += vrvt
                        t_acc[t, b, 29] += urvt
                        t_acc[t, b, 30] += vrut
                        if weighted:
                            t_acc[t, b, 64] += qp
                            t_acc[t, b, 67] += qp * i_ur
                            t_acc[t, b, 68] += qp * i_ut
                            t_acc[t, b, 69] += qp * ur2
                            t_acc[t, b, 70] += qp * ut2
                            t_acc[t, b, 71] += qp * urut
                            t_acc[t, b, 72] += qp * i_vr
                            t_acc[t, b, 73] += qp * i_vt
                            t_acc[t, b, 74] += qp * vr2
                            t_acc[t, b, 75] += qp * vt2
                            t_acc[t, b, 76] += qp * vrvt
                            t_acc[t, b, 77] += qp * urvt
                            t_acc[t, b, 78] += qp * vrut

                if has_davis:
                    all_fin = d_fin and v_fin
                    any_bey = d_bey or v_bey
                    if not all_fin:
                        t_acc[t, b, 32] += 1
                        if weighted:
                            t_acc[t, b, 80] += qp
                    elif any_bey:
                        t_acc[t, b, 33] += 1
                        if weighted:
                            t_acc[t, b, 81] += qp
                    else:
                        ut_dx = i_ut * ix
                        ut_dy = i_ut * iy
                        vt_dx = i_vt * ix
                        vt_dy = i_vt * iy
                        ur_dx = i_ur * ix
                        ur_dy = i_ur * iy
                        vr_dx = i_vr * ix
                        vr_dy = i_vr * iy
                        t_acc[t, b, 31] += 1
                        t_acc[t, b, 34] += ut_dx
                        t_acc[t, b, 35] += ut_dy
                        t_acc[t, b, 36] += vt_dx
                        t_acc[t, b, 37] += vt_dy
                        t_acc[t, b, 38] += ur_dx
                        t_acc[t, b, 39] += ur_dy
                        t_acc[t, b, 40] += vr_dx
                        t_acc[t, b, 41] += vr_dy
                        t_acc[t, b, 42] += i_ut
                        t_acc[t, b, 43] += i_vt
                        t_acc[t, b, 44] += i_ur
                        t_acc[t, b, 45] += i_vr
                        t_acc[t, b, 46] += ix
                        t_acc[t, b, 47] += iy
                        if weighted:
                            t_acc[t, b, 79] += qp
                            t_acc[t, b, 82] += qp * ut_dx
                            t_acc[t, b, 83] += qp * ut_dy
                            t_acc[t, b, 84] += qp * vt_dx
                            t_acc[t, b, 85] += qp * vt_dy
                            t_acc[t, b, 86] += qp * ur_dx
                            t_acc[t, b, 87] += qp * ur_dy
                            t_acc[t, b, 88] += qp * vr_dx
                            t_acc[t, b, 89] += qp * vr_dy
                            t_acc[t, b, 90] += qp * i_ut
                            t_acc[t, b, 91] += qp * i_vt
                            t_acc[t, b, 92] += qp * i_ur
                            t_acc[t, b, 93] += qp * i_vr
                            t_acc[t, b, 94] += qp * ix
                            t_acc[t, b, 95] += qp * iy

    @njit(parallel=True, cache=True)
    def _age_moments_prepare_large_kernel(
        sel,
        has_disp, lon1, lat1, lon_r, lat_r, turns, coslat,
        dx_q, dx_imax, dy_q, dy_imax,
        has_across, has_along, c_raw, c_r, c_q, c_imax, a_raw, a_r, a_q, a_imax,
        has_vel, has_ref, xut_full, xvt_full,
        ref_cell, has_ref_depth, ref_layer, ref_iu, ref_iv, ref_invalid,
        u_q, u_imax, v_q, v_imax,
        ur_raw, vr_raw, rel_invalid, rel_beyond,
        # Per-particle integer outputs (M, 8): ix, iy, ic, ia, i_ur, i_ut, i_vr, i_vt
        # Per-particle flags (M, 3): disp_fl, field_fl, vel_fl (1=valid, 2=invalid, 3=beyond)
        out_ints, out_flags, t_first_bey,
    ):  # pragma: no cover - compiled
        n_sel = sel.shape[0]
        n_threads = t_first_bey.shape[0]
        chunk = (n_sel + n_threads - 1) // n_threads
        for t in prange(n_threads):
            lo = t * chunk
            hi = lo + chunk
            if hi > n_sel:
                hi = n_sel
            for qj in range(6):
                t_first_bey[t, qj] = -1
            for m in range(lo, hi):
                p = sel[m]
                if has_disp:
                    dx = ((lon1[p] + 360.0 * float(turns[p])) - lon_r[p]) * coslat[p] * METERS_PER_DEG_LAT
                    dy = (lat1[p] - lat_r[p]) * METERS_PER_DEG_LAT
                    rx = np.rint(dx / dx_q)
                    fin_x = math.isfinite(dx)
                    bey_x = fin_x and not (abs(rx) <= dx_imax)
                    ry = np.rint(dy / dy_q)
                    fin_y = math.isfinite(dy)
                    bey_y = fin_y and not (abs(ry) <= dy_imax)
                    if bey_x and t_first_bey[t, 0] < 0:
                        t_first_bey[t, 0] = m
                    if bey_y and t_first_bey[t, 1] < 0:
                        t_first_bey[t, 1] = m
                    out_ints[m, 0] = np.int64(rx) if (fin_x and not bey_x) else np.int64(0)
                    out_ints[m, 1] = np.int64(ry) if (fin_y and not bey_y) else np.int64(0)
                    d_fin = fin_x and fin_y
                    d_bey = bey_x or bey_y
                    out_flags[m, 0] = np.int8(2) if not d_fin else (np.int8(3) if d_bey else np.int8(1))
                if has_across:
                    cv = c_raw[m] - c_r[p]
                    rc = np.rint(cv / c_q)
                    fin_c = math.isfinite(cv)
                    bey_c = fin_c and not (abs(rc) <= c_imax)
                    if bey_c and t_first_bey[t, 2] < 0:
                        t_first_bey[t, 2] = m
                    out_ints[m, 2] = np.int64(rc) if (fin_c and not bey_c) else np.int64(0)
                    if has_along:
                        av = a_raw[m] - a_r[p]
                        ra = np.rint(av / a_q)
                        fin_a = math.isfinite(av)
                        bey_a = fin_a and not (abs(ra) <= a_imax)
                        if bey_a and t_first_bey[t, 3] < 0:
                            t_first_bey[t, 3] = m
                        out_ints[m, 3] = np.int64(ra) if (fin_a and not bey_a) else np.int64(0)
                        f_fin = fin_c and fin_a
                        f_bey = bey_c or bey_a
                    else:
                        f_fin = fin_c
                        f_bey = bey_c
                    out_flags[m, 1] = np.int8(2) if not f_fin else (np.int8(3) if f_bey else np.int8(1))
                if has_vel:
                    xu = xut_full[p]
                    xv = xvt_full[p]
                    if has_ref:
                        rcell = int(ref_cell[p])
                        rlay = int(ref_layer[p]) if has_ref_depth else 0
                        ref_ok = False
                        ru_v = 0
                        rv_v = 0
                        if rcell >= 0 and rlay >= 0:
                            ru_v = int(ref_iu[rlay, rcell])
                            rv_v = int(ref_iv[rlay, rcell])
                            ref_ok = (ru_v != ref_invalid) and (rv_v != ref_invalid)
                        if not ref_ok:
                            ru_v = 0
                            rv_v = 0
                        ru = np.rint(xu / u_q)
                        reu = ru - float(ru_v)
                        fin_ut = math.isfinite(xu) and ref_ok
                        bey_ut = fin_ut and not (abs(reu) <= u_imax)
                        i_ut = np.int64(reu) if (fin_ut and not bey_ut) else np.int64(0)
                        rv = np.rint(xv / v_q)
                        rev = rv - float(rv_v)
                        fin_vt = math.isfinite(xv) and ref_ok
                        bey_vt = fin_vt and not (abs(rev) <= v_imax)
                        i_vt = np.int64(rev) if (fin_vt and not bey_vt) else np.int64(0)
                    else:
                        ru = np.rint(xu / u_q)
                        fin_ut = math.isfinite(xu)
                        bey_ut = fin_ut and not (abs(ru) <= u_imax)
                        i_ut = np.int64(ru) if (fin_ut and not bey_ut) else np.int64(0)
                        rv = np.rint(xv / v_q)
                        fin_vt = math.isfinite(xv)
                        bey_vt = fin_vt and not (abs(rv) <= v_imax)
                        i_vt = np.int64(rv) if (fin_vt and not bey_vt) else np.int64(0)
                    if bey_ut and t_first_bey[t, 4] < 0:
                        t_first_bey[t, 4] = m
                    if bey_vt and t_first_bey[t, 5] < 0:
                        t_first_bey[t, 5] = m
                    ur0 = int(ur_raw[p])
                    vr0 = int(vr_raw[p])
                    fin_ur = ur0 != rel_invalid
                    fin_vr = vr0 != rel_invalid
                    bey_ur = ur0 == rel_beyond
                    bey_vr = vr0 == rel_beyond
                    out_ints[m, 4] = np.int64(ur0) if (fin_ur and not bey_ur) else np.int64(0)
                    out_ints[m, 5] = i_ut
                    out_ints[m, 6] = np.int64(vr0) if (fin_vr and not bey_vr) else np.int64(0)
                    out_ints[m, 7] = i_vt
                    v_fin = fin_ur and fin_vr and fin_ut and fin_vt
                    v_bey = bey_ur or bey_vr or bey_ut or bey_vt
                    out_flags[m, 2] = np.int8(2) if not v_fin else (np.int8(3) if v_bey else np.int8(1))

    @njit(parallel=True, cache=True)
    def _am_stripe_disp_kernel(
        sel, bidx, n_bins, n_stripes, weighted, weight_q,
        out_ints, out_flags,
        a0, a1, a2, a3, a4, a5, a6, a7,
    ):  # pragma: no cover - compiled
        n_sel = sel.shape[0]
        for s in prange(n_stripes):
            lo = (s * n_bins) // n_stripes
            hi = ((s + 1) * n_bins) // n_stripes
            for m in range(n_sel):
                b = bidx[m]
                if b < lo or b >= hi:
                    continue
                df = out_flags[m, 0]
                if df == 1:
                    ix = out_ints[m, 0]
                    iy = out_ints[m, 1]
                    ix2 = ix * ix
                    iy2 = iy * iy
                    ixy = ix * iy
                    if weighted:
                        qp = weight_q[sel[m]]
                        a0[b] += qp
                        a3[b] += qp * ix
                        a4[b] += qp * iy
                        a5[b] += qp * ix2
                        a6[b] += qp * iy2
                        a7[b] += qp * ixy
                    else:
                        a0[b] += 1
                        a3[b] += ix
                        a4[b] += iy
                        a5[b] += ix2
                        a6[b] += iy2
                        a7[b] += ixy
                elif df == 2:
                    a1[b] += weight_q[sel[m]] if weighted else np.int64(1)
                elif df == 3:
                    a2[b] += weight_q[sel[m]] if weighted else np.int64(1)

    @njit(parallel=True, cache=True)
    def _am_stripe_field_kernel(
        sel, bidx, n_bins, n_stripes, weighted, weight_q, has_along,
        out_ints, out_flags,
        a0, a1, a2, a3, a4, a5, a6, a7,
    ):  # pragma: no cover - compiled
        n_sel = sel.shape[0]
        for s in prange(n_stripes):
            lo = (s * n_bins) // n_stripes
            hi = ((s + 1) * n_bins) // n_stripes
            for m in range(n_sel):
                b = bidx[m]
                if b < lo or b >= hi:
                    continue
                ff = out_flags[m, 1]
                if ff == 1:
                    ic = out_ints[m, 2]
                    ic2 = ic * ic
                    if weighted:
                        qp = weight_q[sel[m]]
                        a0[b] += qp
                        a3[b] += qp * ic
                        a4[b] += qp * ic2
                        if has_along:
                            ia = out_ints[m, 3]
                            a5[b] += qp * ia
                            a6[b] += qp * (ia * ia)
                            a7[b] += qp * (ia * ic)
                    else:
                        a0[b] += 1
                        a3[b] += ic
                        a4[b] += ic2
                        if has_along:
                            ia = out_ints[m, 3]
                            a5[b] += ia
                            a6[b] += ia * ia
                            a7[b] += ia * ic
                elif ff == 2:
                    a1[b] += weight_q[sel[m]] if weighted else np.int64(1)
                elif ff == 3:
                    a2[b] += weight_q[sel[m]] if weighted else np.int64(1)

    @njit(parallel=True, cache=True)
    def _am_stripe_vel_kernel(
        sel, bidx, n_bins, n_stripes, weighted, weight_q,
        out_ints, out_flags,
        a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14,
    ):  # pragma: no cover - compiled
        n_sel = sel.shape[0]
        for s in prange(n_stripes):
            lo = (s * n_bins) // n_stripes
            hi = ((s + 1) * n_bins) // n_stripes
            for m in range(n_sel):
                b = bidx[m]
                if b < lo or b >= hi:
                    continue
                vf = out_flags[m, 2]
                if vf == 1:
                    i_ur = out_ints[m, 4]
                    i_ut = out_ints[m, 5]
                    i_vr = out_ints[m, 6]
                    i_vt = out_ints[m, 7]
                    ur2 = i_ur * i_ur
                    ut2 = i_ut * i_ut
                    urut = i_ur * i_ut
                    vr2 = i_vr * i_vr
                    vt2 = i_vt * i_vt
                    vrvt = i_vr * i_vt
                    urvt = i_ur * i_vt
                    vrut = i_vr * i_ut
                    if weighted:
                        qp = weight_q[sel[m]]
                        a0[b] += qp
                        a3[b] += qp * i_ur
                        a4[b] += qp * i_ut
                        a5[b] += qp * ur2
                        a6[b] += qp * ut2
                        a7[b] += qp * urut
                        a8[b] += qp * i_vr
                        a9[b] += qp * i_vt
                        a10[b] += qp * vr2
                        a11[b] += qp * vt2
                        a12[b] += qp * vrvt
                        a13[b] += qp * urvt
                        a14[b] += qp * vrut
                    else:
                        a0[b] += 1
                        a3[b] += i_ur
                        a4[b] += i_ut
                        a5[b] += ur2
                        a6[b] += ut2
                        a7[b] += urut
                        a8[b] += i_vr
                        a9[b] += i_vt
                        a10[b] += vr2
                        a11[b] += vt2
                        a12[b] += vrvt
                        a13[b] += urvt
                        a14[b] += vrut
                elif vf == 2:
                    a1[b] += weight_q[sel[m]] if weighted else np.int64(1)
                elif vf == 3:
                    a2[b] += weight_q[sel[m]] if weighted else np.int64(1)

    @njit(parallel=True, cache=True)
    def _am_stripe_davis_kernel(
        sel, bidx, n_bins, n_stripes, weighted, weight_q,
        out_ints, out_flags,
        a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16,
    ):  # pragma: no cover - compiled
        n_sel = sel.shape[0]
        for s in prange(n_stripes):
            lo = (s * n_bins) // n_stripes
            hi = ((s + 1) * n_bins) // n_stripes
            for m in range(n_sel):
                b = bidx[m]
                if b < lo or b >= hi:
                    continue
                df = out_flags[m, 0]
                vf = out_flags[m, 2]
                if df == 2 or vf == 2:
                    a1[b] += weight_q[sel[m]] if weighted else np.int64(1)
                elif df == 3 or vf == 3:
                    a2[b] += weight_q[sel[m]] if weighted else np.int64(1)
                else:
                    ix = out_ints[m, 0]
                    iy = out_ints[m, 1]
                    i_ur = out_ints[m, 4]
                    i_ut = out_ints[m, 5]
                    i_vr = out_ints[m, 6]
                    i_vt = out_ints[m, 7]
                    ut_dx = i_ut * ix
                    ut_dy = i_ut * iy
                    vt_dx = i_vt * ix
                    vt_dy = i_vt * iy
                    ur_dx = i_ur * ix
                    ur_dy = i_ur * iy
                    vr_dx = i_vr * ix
                    vr_dy = i_vr * iy
                    if weighted:
                        qp = weight_q[sel[m]]
                        a0[b] += qp
                        a3[b] += qp * ut_dx
                        a4[b] += qp * ut_dy
                        a5[b] += qp * vt_dx
                        a6[b] += qp * vt_dy
                        a7[b] += qp * ur_dx
                        a8[b] += qp * ur_dy
                        a9[b] += qp * vr_dx
                        a10[b] += qp * vr_dy
                        a11[b] += qp * i_ut
                        a12[b] += qp * i_vt
                        a13[b] += qp * i_ur
                        a14[b] += qp * i_vr
                        a15[b] += qp * ix
                        a16[b] += qp * iy
                    else:
                        a0[b] += 1
                        a3[b] += ut_dx
                        a4[b] += ut_dy
                        a5[b] += vt_dx
                        a6[b] += vt_dy
                        a7[b] += ur_dx
                        a8[b] += ur_dy
                        a9[b] += vr_dx
                        a10[b] += vr_dy
                        a11[b] += i_ut
                        a12[b] += i_vt
                        a13[b] += i_ur
                        a14[b] += i_vr
                        a15[b] += ix
                        a16[b] += iy


def release_field_index(F: np.ndarray) -> np.ndarray:
    """Index of the entry with smallest ``|F_k|`` at release, per particle.

    Parameters
    ----------
    F : numpy.ndarray
        2-D array of shape ``(K, P)`` holding the field values of the ``K``
        entries at the release positions of ``P`` particles.

    Returns
    -------
    numpy.ndarray
        int32 array of shape ``(P,)``: for each particle, the entry ``k`` in
        ``0 ... K - 1`` minimizing ``|F[k, p]|`` among finite entries (the
        smallest ``k`` wins a tie), or ``-1`` when no entry is finite.
    """
    arr = np.asarray(F, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"release_field_index: expected a 2-D (K, P) array, got shape {arr.shape}")
    k, p = arr.shape
    if p == 0:
        return np.empty(0, dtype=np.int32)
    if k == 0:
        return np.full(p, -1, dtype=np.int32)
    fin = np.isfinite(arr)
    any_fin = fin.any(axis=0)
    abs_v = np.where(fin, np.abs(arr), np.inf)
    best = np.argmin(abs_v, axis=0).astype(np.int32)
    return np.where(any_fin, best, np.int32(-1)).astype(np.int32)


@register_item("age_moments")
class AgeMoments(Statistic):
    """Fixed-point displacement and cross-field moments at listed particle ages."""

    needs_release_positions: ClassVar[bool] = True

    def __init__(self, spec: ItemSpec, inputs: ResolvedInputs) -> None:
        super().__init__(spec, inputs)
        opts = spec.options
        self._ages: Tuple[float, ...] = tuple(float(a) for a in opts["ages_days"])
        self._displacement: bool = bool(opts.get("displacement", False))
        across_name = opts.get("across")
        along_name = opts.get("along")
        self._across_name: Optional[str] = None if across_name is None else str(across_name)
        self._along_name: Optional[str] = None if along_name is None else str(along_name)
        self._velocity: bool = bool(opts.get("velocity", False))
        ref_name = opts.get("reference")
        self._ref_name: Optional[str] = None if ref_name is None else str(ref_name)
        self._davis: bool = bool(opts.get("davis", False))
        self._weighted: bool = bool(opts.get("weighted", False))
        self._by_cohort: bool = "cohort" in spec.by
        self._by_field_index: bool = "field_index" in spec.by
        self._by_group: bool = "group" in spec.by
        self._by_class: bool = "class" in spec.by

        self._across = (inputs.fields[self._across_name]
                        if self._across_name is not None else None)
        self._along = (inputs.fields[self._along_name]
                       if self._along_name is not None else None)
        self._reference = (inputs.references[self._ref_name]
                           if self._ref_name is not None else None)
        self._u_qname: str = "u_eddy" if self._ref_name is not None else "u"
        self._v_qname: str = "v_eddy" if self._ref_name is not None else "v"
        if self._along is not None:
            check_along_across(self._along.n_entries, self._across.n_entries,
                               self._along_name, self._across_name, self.name)

        if self._displacement:
            self.primary_array = "n_disp"
        elif self._across is not None:
            self.primary_array = "n_field"
        else:
            self.primary_array = "n_vel"

        self._ctx: Optional[RunContext] = None
        self._steps: Optional[np.ndarray] = None
        self._dims: Dict[str, Tuple[str, ...]] = {}
        self._stride: Dict[str, int] = {}
        self._estride: Dict[str, int] = {}
        self._arrays: Dict[str, np.ndarray] = {}
        self._turns: Optional[np.ndarray] = None
        self._u_release: Optional[np.ndarray] = None
        self._v_release: Optional[np.ndarray] = None
        self._coslat: Optional[np.ndarray] = None
        self._k0: Optional[np.ndarray] = None
        self._c_r: Optional[np.ndarray] = None
        self._a_r: Optional[np.ndarray] = None
        self._slot_targets: List[Tuple[int, np.ndarray]] = []
        self._slot_flats: List[np.ndarray] = []
        self._dummy_i64: np.ndarray = np.zeros(1, dtype=np.int64)
        self._dummy_i32: np.ndarray = np.zeros(1, dtype=np.int32)
        self._dummy_i32_2d: np.ndarray = np.zeros((1, 1), dtype=np.int32)
        self._dummy_i16: np.ndarray = np.zeros(1, dtype=np.int16)
        self._dummy_f64: np.ndarray = np.zeros(1, dtype=np.float64)

    # -- sampling needs ----------------------------------------------------

    def sample_needs(self) -> Tuple[FrozenSet[str], bool]:
        """``({"u", "v"}, True)`` when ``velocity`` is on (start + end), else empty."""
        if self._velocity:
            return frozenset({"u", "v"}), True
        return frozenset(), False

    # -- helpers -----------------------------------------------------------

    def _field_sums(self) -> Tuple[str, ...]:
        if self._across is None:
            return ()
        if self._along is not None:
            return ("sum_c", "sum_c__c", "sum_a", "sum_a__a", "sum_a__c")
        return ("sum_c", "sum_c__c")

    def _require(self) -> RunContext:
        if self._ctx is None:
            raise RuntimeError(f"statistics item {self.name!r}: start() has not been called")
        return self._ctx

    # -- preflight, shapes, memory, headroom -------------------------------

    def check_plan(self, clock: StatsClock, path: str) -> None:
        """Refuse ages that are not whole, distinct steps of ``clock.dt``."""
        snapshot_steps(self._ages, clock.dt, path)

    def state_bytes(self, n_particles: int) -> int:
        """``2 * P`` bytes for ``turns`` (``displacement``) plus ``8 * P`` bytes for
        ``u_release`` and ``v_release`` (``velocity``)."""
        n = int(n_particles)
        return (2 * n if self._displacement else 0) + (8 * n if self._velocity else 0)

    def scratch_bytes(self, n_particles: int) -> int:
        """``20 * P`` bytes for ``k0``, ``c_r`` and ``a_r`` when ``across`` is on,
        plus ``67 * P`` bytes for the striped block-accumulation scratch
        (``out_ints`` and ``out_flags``)."""
        n = int(n_particles)
        return (20 * n if self._across is not None else 0) + _STRIPED_SCRATCH_BYTES * n

    def shapes(self, *, windows: Mapping[str, Windows],
               cohort_table: Optional[Dict[str, np.ndarray]], three_d: bool,
               track_reason: bool) -> Dict[str, Tuple[Tuple[str, ...], Tuple[int, ...]]]:
        """Dense array shapes of all enabled blocks and side arrays."""
        del windows, three_d, track_reason
        k_ages = len(self._ages)
        by_dims: List[str] = []
        by_shape: List[int] = []
        for key in self.spec.by:
            if key == "cohort":
                by_dims.append("cohort")
                by_shape.append(_n_cohorts(cohort_table, self.name))
            elif key == "field_index":
                by_dims.append("field_index")
                by_shape.append(int(self._across.n_entries))
            elif key == "group":
                by_dims.append("group")
                by_shape.append(_n_groups(self.inputs, self.name))
            elif key == "class":
                by_dims.append("class")
                by_shape.append(_n_classes(self.inputs, self.name))
            else:
                raise ValueError(f"statistics item {self.name!r}: by key {key!r} is not "
                                 f"available for a {self.type} item")

        bdims = ("moment_age",) + tuple(by_dims)
        bshape = (k_ages,) + tuple(by_shape)
        bds = (bdims, bshape)
        edims = ("moment_age", "end_state") + tuple(by_dims)
        n_end = len(END_STATES_EXPIRY if self.expiry else END_STATES)
        eshape = (k_ages, n_end) + tuple(by_shape)

        counts: List[str] = []
        sums: List[str] = []
        out: Dict[str, Tuple[Tuple[str, ...], Tuple[int, ...]]] = {}

        if self._displacement:
            for c in ("n_disp", "invalid_disp", "beyond_disp"):
                out[c] = bds
                counts.append(c)
            for s in _DISP_SUMS:
                out[s] = bds
                sums.append(s)

        if self._across is not None:
            for c in ("n_field", "invalid_field", "beyond_field"):
                out[c] = bds
                counts.append(c)
            for s in self._field_sums():
                out[s] = bds
                sums.append(s)

        if self._velocity:
            for c in ("n_vel", "invalid_vel", "beyond_vel"):
                out[c] = bds
                counts.append(c)
            for s in _VEL_SUMS:
                out[s] = bds
                sums.append(s)

        if self._davis:
            for c in ("n_davis", "invalid_davis", "beyond_davis"):
                out[c] = bds
                counts.append(c)
            for s in _DAVIS_SUMS:
                out[s] = bds
                sums.append(s)

        out["ended"] = (edims, eshape)
        counts.append("ended")
        if self._by_cohort:
            out["no_cohort"] = (("moment_age",), (k_ages,))
            counts.append("no_cohort")
        if self._by_field_index:
            out["no_field"] = (("moment_age",), (k_ages,))
            counts.append("no_field")

        if self._weighted:
            for c in counts:
                out[f"{c}_weight"] = out[c]
            for s in sums:
                out[f"w{s}"] = out[s]

        return out

    def accumulators(self, weight_term: int = 1) -> List[Accumulator]:
        """Count accumulators with ``step_bound = 1`` (preflight uses :meth:`accumulators_for`)."""
        counts: List[str] = []
        if self._displacement:
            counts += ["n_disp", "invalid_disp", "beyond_disp"]
        if self._across is not None:
            counts += ["n_field", "invalid_field", "beyond_field"]
        if self._velocity:
            counts += ["n_vel", "invalid_vel", "beyond_vel"]
        if self._davis:
            counts += ["n_davis", "invalid_davis", "beyond_davis"]
        counts.append("ended")
        if self._by_cohort:
            counts.append("no_cohort")
        if self._by_field_index:
            counts.append("no_field")
        out = [Accumulator(c, 1, 1, step_bound=1) for c in counts]
        if self._weighted:
            wt = int(weight_term)
            out += [Accumulator(f"{c}_weight", 1, wt, step_bound=1) for c in counts]
        return out

    def accumulators_for(self, weight_term: int, clock: StatsClock, scope_steps: int,
                         quantities: Mapping[str, Quantity]) -> List[Accumulator]:
        """Int64 headroom accumulators for every array (``multiplicity = 1``,
        ``step_bound = 1``)."""
        del clock, scope_steps
        wt = int(weight_term) if self._weighted else 1
        accs = self.accumulators(wt)

        sum_specs: List[Tuple[str, Tuple[str, ...]]] = []
        if self._displacement:
            sum_specs += [
                ("sum_dx", ("dx",)),
                ("sum_dy", ("dy",)),
                ("sum_dx__dx", ("dx", "dx")),
                ("sum_dy__dy", ("dy", "dy")),
                ("sum_dx__dy", ("dx", "dy")),
            ]
        if self._across is not None:
            an = self._across_name
            sum_specs += [
                ("sum_c", (an,)),
                ("sum_c__c", (an, an)),
            ]
            if self._along is not None:
                al = self._along_name
                sum_specs += [
                    ("sum_a", (al,)),
                    ("sum_a__a", (al, al)),
                    ("sum_a__c", (al, an)),
                ]
        if self._velocity:
            uq, vq = self._u_qname, self._v_qname
            for qn in (uq, vq):
                qq = quantities[qn]
                if int(qq.i_max) >= _INT32_LIMIT:
                    raise ValueError(
                        f"statistics.quantities.{qn}: max / quantum = {qq.max!r} / "
                        f"{qq.quantum!r} gives i_max {qq.i_max} >= 2**31 - 1; the release "
                        "velocity is kept as int32 with two reserved values; valid: a larger "
                        "quantum or a smaller max")
            sum_specs += [
                ("sum_ur", (uq,)),
                ("sum_ut", (uq,)),
                ("sum_ur__ur", (uq, uq)),
                ("sum_ut__ut", (uq, uq)),
                ("sum_ur__ut", (uq, uq)),
                ("sum_vr", (vq,)),
                ("sum_vt", (vq,)),
                ("sum_vr__vr", (vq, vq)),
                ("sum_vt__vt", (vq, vq)),
                ("sum_vr__vt", (vq, vq)),
                ("sum_ur__vt", (uq, vq)),
                ("sum_vr__ut", (vq, uq)),
            ]
        if self._davis:
            uq, vq = self._u_qname, self._v_qname
            sum_specs += [
                ("sum_ut__dx", (uq, "dx")),
                ("sum_ut__dy", (uq, "dy")),
                ("sum_vt__dx", (vq, "dx")),
                ("sum_vt__dy", (vq, "dy")),
                ("sum_ur__dx", (uq, "dx")),
                ("sum_ur__dy", (uq, "dy")),
                ("sum_vr__dx", (vq, "dx")),
                ("sum_vr__dy", (vq, "dy")),
                ("sum_davis_ut", (uq,)),
                ("sum_davis_vt", (vq,)),
                ("sum_davis_ur", (uq,)),
                ("sum_davis_vr", (vq,)),
                ("sum_davis_dx", ("dx",)),
                ("sum_davis_dy", ("dy",)),
            ]

        for name, qnames in sum_specs:
            term = 1
            for q in qnames:
                term *= int(quantities[q].i_max)
            accs.append(Accumulator(name, 1, term, step_bound=1, quantities=qnames))
            if self._weighted:
                accs.append(Accumulator(f"w{name}", 1, term * wt, step_bound=1, quantities=qnames))

        return accs

    # -- run ---------------------------------------------------------------

    def start(self, ctx: RunContext, state_in: Optional[Dict[str, np.ndarray]]) -> None:
        """Allocate leg accumulators, restore per-particle state on resume, and
        precompute release quantities (``cos(lat_r)``, ``k0``, ``c_r``, ``a_r``)."""
        needed: List[str] = []
        if self._displacement:
            needed += ["dx", "dy"]
        if self._across_name is not None:
            needed.append(self._across_name)
        if self._along_name is not None:
            needed.append(self._along_name)
        if self._velocity:
            needed += ["u", "v"]
            if self._reference is not None:
                needed += ["u_eddy", "v_eddy"]
        missing = [q for q in needed if q not in ctx.quantities]
        if missing:
            raise ValueError(f"statistics item {self.name!r}: RunContext.quantities lacks "
                             f"{', '.join(sorted(set(missing)))}")

        n_p = int(ctx.n_particles)
        if (ctx.release_lon is None or ctx.release_lat is None
                or np.shape(ctx.release_lon) != (n_p,) or np.shape(ctx.release_lat) != (n_p,)):
            raise ValueError(
                f"statistics item {self.name!r}: RunContext.release_lon/release_lat of shape "
                f"({n_p},) are required")

        self._steps = np.asarray(
            snapshot_steps(self._ages, ctx.clock.dt, f"statistics item {self.name!r}"),
            dtype=np.int64,
        )
        sh = self.shapes(windows=ctx.windows, cohort_table=ctx.cohort_table,
                         three_d=ctx.three_d, track_reason=ctx.track_reason)
        self._ctx = ctx
        self._dims = {name: dims for name, (dims, _shape) in sh.items()}
        bdims, bshape = sh[self.primary_array]
        self._stride = dict(zip(bdims, _strides(bshape)))
        edims, eshape = sh["ended"]
        self._estride = dict(zip(edims, _strides(eshape)))
        self._arrays = {name: np.zeros(shape, dtype=np.int64)
                        for name, (_dims, shape) in sh.items()}
        if self._by_group:
            _require_group(self.name, ctx)
        if self._by_class:
            _require_hash_class(self.name, ctx)
        if self._weighted:
            _require_weight_q(self.name, ctx)

        if self._displacement:
            self._coslat = np.cos(np.asarray(ctx.release_lat, dtype=np.float64) * DEG2RAD)
            if state_in is None:
                self._turns = np.zeros(n_p, dtype=np.int16)
            else:
                if "turns" not in state_in:
                    valid_names = ("turns, u_release, v_release"
                                   if self._velocity else "turns")
                    raise ValueError(
                        f"statistics item {self.name!r}: the restart state has no 'turns'; "
                        f"valid: {valid_names}")
                a = np.asarray(state_in["turns"])
                if a.shape != (n_p,):
                    raise ValueError(
                        f"statistics item {self.name!r}: the restart state's 'turns' has the "
                        f"shape {a.shape}; valid: {(n_p,)} (particles)")
                self._turns = np.array(a, dtype=np.int16, order="C")
        else:
            self._coslat = None
            self._turns = None

        if self._velocity:
            if state_in is None:
                self._u_release = np.full(n_p, RELEASE_INVALID, dtype=np.int32)
                self._v_release = np.full(n_p, RELEASE_INVALID, dtype=np.int32)
            else:
                valid_names = ("turns, u_release, v_release"
                               if self._displacement else "u_release, v_release")
                for sname, attr in (("u_release", "_u_release"), ("v_release", "_v_release")):
                    if sname not in state_in:
                        raise ValueError(
                            f"statistics item {self.name!r}: the restart state has no {sname!r}; "
                            f"valid: {valid_names}")
                    a = np.asarray(state_in[sname])
                    if a.shape != (n_p,):
                        raise ValueError(
                            f"statistics item {self.name!r}: the restart state's {sname!r} has "
                            f"the shape {a.shape}; valid: {(n_p,)} (particles)")
                    setattr(self, attr, np.array(a, dtype=np.int32, order="C"))
        else:
            self._u_release = None
            self._v_release = None

        if self._across is not None:
            n_entries = int(self._across.n_entries)
            best_abs = np.full(n_p, np.inf, dtype=np.float64)
            k0 = np.full(n_p, -1, dtype=np.int32)
            c_r = np.full(n_p, np.nan, dtype=np.float64)
            for e in range(n_entries):
                vals = self._across.at(e, ctx.release_lon, ctx.release_lat)
                with np.errstate(invalid="ignore"):
                    av = np.abs(vals)
                    better = np.isfinite(vals) & (av < best_abs)
                if better.any():
                    best_abs[better] = av[better]
                    k0[better] = np.int32(e)
                    c_r[better] = vals[better]
            self._k0 = k0
            self._c_r = c_r
            if self._along is not None:
                a_r = np.full(n_p, np.nan, dtype=np.float64)
                for e in range(n_entries):
                    m = k0 == e
                    if m.any():
                        a_r[m] = self._along.at(e, ctx.release_lon, ctx.release_lat, m)[m]
                self._a_r = a_r
            else:
                self._a_r = None
        else:
            self._k0 = None
            self._c_r = None
            self._a_r = None

        self._slot_targets = []
        slot_flat_list: List[np.ndarray] = [self._dummy_i64] * _N_WEIGHTED_SLOTS
        for s_idx, name in enumerate(_SLOT_NAMES):
            if name in self._arrays:
                flat_v = self._arrays[name].reshape(-1)
                self._slot_targets.append((s_idx, flat_v))
                slot_flat_list[s_idx] = flat_v
                if self._weighted:
                    wname = f"{name}_weight" if name in _COUNT_SLOTS else f"w{name}"
                    wflat_v = self._arrays[wname].reshape(-1)
                    self._slot_targets.append((_N_UNWEIGHTED_SLOTS + s_idx, wflat_v))
                    slot_flat_list[_N_UNWEIGHTED_SLOTS + s_idx] = wflat_v
        self._slot_flats = slot_flat_list

    def _refuse_beyond(self, qname: str, raw: np.ndarray, bey: np.ndarray,
                       sel: np.ndarray, g: int) -> None:
        j = int(np.flatnonzero(bey)[0])
        pid = int(self._ctx.particle_offset) + int(sel[j])
        val = float(raw[j])
        qq = self._ctx.quantities[qname]
        raise ValueError(
            f"statistics item {self.name!r}: quantity {qname!r} = {val!r} at step {g} "
            f"(particle {pid}) is beyond its bound max = {qq.max!r} "
            f"(i_max {qq.i_max}); valid: a larger statistics.quantities.{qname}.max, "
            "or statistics.beyond_max: count")

    def _vel_integers(
        self, xu: np.ndarray, xv: np.ndarray, view: StepView, sel: np.ndarray,
        *, at_start: bool,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray,
               np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Convert float64 velocity samples on ``sel`` to integer samples,
        finiteness flags, beyond-bound flags and raw values (plain or eddy)."""
        ctx = self._ctx
        Q = ctx.quantities
        if self._reference is None:
            iu, fin_u, bey_u = integer_samples(xu, Q["u"])
            iv, fin_v, bey_v = integer_samples(xv, Q["v"])
            return iu, fin_u, bey_u, xu, iv, fin_v, bey_v, xv

        ref = self._reference
        cell = view.cell0(ref.grid)[sel] if at_start else view.cell(ref.grid)[sel]
        if ref.depth_bins is not None:
            layer = (ctx.inputs.depth_bins[ref.depth_bins].index(view.z0[sel])
                     if at_start else view.depth_bin(ref.depth_bins)[sel])
        else:
            layer = np.zeros(sel.size, dtype=np.int64)
        ref_u, ref_v, ref_ok = ref.at(cell, layer)

        qu, que = Q["u"], Q["u_eddy"]
        ru = rounded(xu, qu)
        with np.errstate(invalid="ignore"):
            reu = ru - ref_u.astype(np.float64)
        fin_u = np.isfinite(xu) & ref_ok
        with np.errstate(invalid="ignore"):
            bey_u = fin_u & ~(np.abs(reu) <= que.i_max)
        iu = np.where(fin_u & ~bey_u, reu, 0.0).astype(np.int64)
        raw_u = xu - ref_u.astype(np.float64) * qu.quantum

        qv, qve = Q["v"], Q["v_eddy"]
        rv = rounded(xv, qv)
        with np.errstate(invalid="ignore"):
            rev = rv - ref_v.astype(np.float64)
        fin_v = np.isfinite(xv) & ref_ok
        with np.errstate(invalid="ignore"):
            bey_v = fin_v & ~(np.abs(rev) <= qve.i_max)
        iv = np.where(fin_v & ~bey_v, rev, 0.0).astype(np.int64)
        raw_v = xv - ref_v.astype(np.float64) * qv.quantum

        return iu, fin_u, bey_u, raw_u, iv, fin_v, bey_v, raw_v

    def update(self, view: StepView) -> None:
        """Update per-step state (``turns``, release velocities) and accumulate
        moments for particles reaching a listed age."""
        ctx = self._ctx
        arrs = self._arrays
        n_p = int(ctx.n_particles)
        steps = self._steps

        if _HAVE_NUMBA and n_p > 0:
            n_threads = max(1, int(get_num_threads()))
            rel_mask = np.empty(n_p, dtype=np.bool_) if self._velocity else np.empty(1, dtype=np.bool_)
            matched_k = np.empty(n_p, dtype=np.int32)
            t_rel_cnt = np.empty(n_threads, dtype=np.int64)
            t_match_cnt = np.empty(n_threads, dtype=np.int64)
            _age_moments_step_kernel(
                int(view.g), ctx.release_step, steps, view.status0, view.status1,
                self._displacement, view.lon0, view.lon1,
                self._turns if self._displacement else self._dummy_i16,
                self._velocity, rel_mask, matched_k, t_rel_cnt, t_match_cnt,
            )
            has_rel = self._velocity and int(t_rel_cnt.sum()) > 0
            if has_rel:
                rel_sel = np.flatnonzero(rel_mask)
                xu0 = view.sample("u", "start", rel_mask)[rel_sel]
                xv0 = view.sample("v", "start", rel_mask)[rel_sel]
                (iu0, fin_u0, bey_u0, raw_u0,
                 iv0, fin_v0, bey_v0, raw_v0) = self._vel_integers(
                    xu0, xv0, view, rel_sel, at_start=True)
                if ctx.beyond_max == "refuse":
                    if bey_u0.any():
                        self._refuse_beyond(self._u_qname, raw_u0, bey_u0, rel_sel, view.g)
                    if bey_v0.any():
                        self._refuse_beyond(self._v_qname, raw_v0, bey_v0, rel_sel, view.g)
                self._u_release[rel_sel] = np.where(
                    ~fin_u0, np.int32(RELEASE_INVALID),
                    np.where(bey_u0, np.int32(RELEASE_BEYOND), iu0.astype(np.int32)),
                )
                self._v_release[rel_sel] = np.where(
                    ~fin_v0, np.int32(RELEASE_INVALID),
                    np.where(bey_v0, np.int32(RELEASE_BEYOND), iv0.astype(np.int32)),
                )

            t_offs = np.zeros(n_threads + 1, dtype=np.int64)
            np.cumsum(t_match_cnt, out=t_offs[1:])
            tot_match = int(t_offs[-1])
            if tot_match == 0:
                return
            sel = np.empty(tot_match, dtype=np.int64)
            k = np.empty(tot_match, dtype=np.int64)
            _compact_matched_kernel(matched_k, t_offs, sel, k)
        else:
            # 1. Integer turn counter on every step (displacement enabled).
            if self._displacement:
                s0 = view.status0
                s1 = view.status1
                elig_t = (s0 == _ALIVE) & ((s1 == _ALIVE) | (s1 == _BEACHED))
                if elig_t.any():
                    lon0 = view.lon0
                    lon1 = view.lon1
                    fin_t = elig_t & np.isfinite(lon0) & np.isfinite(lon1)
                    if fin_t.any():
                        with np.errstate(invalid="ignore"):
                            dlon = lon1 - lon0
                            pos = fin_t & (dlon < -180.0)
                            neg = fin_t & (dlon > 180.0)
                        if pos.any():
                            self._turns[pos] += np.int16(1)
                        if neg.any():
                            self._turns[neg] -= np.int16(1)

            # 1b. Release velocity at the start of each particle's release step.
            if self._velocity:
                rel_mask = (view.g == ctx.release_step) & (view.status0 == _ALIVE)
                if rel_mask.any():
                    rel_sel = np.flatnonzero(rel_mask)
                    xu0 = view.sample("u", "start", rel_mask)[rel_sel]
                    xv0 = view.sample("v", "start", rel_mask)[rel_sel]
                    (iu0, fin_u0, bey_u0, raw_u0,
                     iv0, fin_v0, bey_v0, raw_v0) = self._vel_integers(
                        xu0, xv0, view, rel_sel, at_start=True)
                    if ctx.beyond_max == "refuse":
                        if bey_u0.any():
                            self._refuse_beyond(self._u_qname, raw_u0, bey_u0, rel_sel, view.g)
                        if bey_v0.any():
                            self._refuse_beyond(self._v_qname, raw_v0, bey_v0, rel_sel, view.g)
                    self._u_release[rel_sel] = np.where(
                        ~fin_u0, np.int32(RELEASE_INVALID),
                        np.where(bey_u0, np.int32(RELEASE_BEYOND), iu0.astype(np.int32)),
                    )
                    self._v_release[rel_sel] = np.where(
                        ~fin_v0, np.int32(RELEASE_INVALID),
                        np.where(bey_v0, np.int32(RELEASE_BEYOND), iv0.astype(np.int32)),
                    )

            # 2. Match particles reaching one of the listed ages at this step end.
            n = (view.g + 1) - ctx.release_step
            k = np.searchsorted(steps, n)
            np.minimum(k, steps.size - 1, out=k)
            sel = np.flatnonzero(steps[k] == n)
            if sel.size == 0:
                return
            k = k[sel].astype(np.int64)

        q = ctx.weight_q[sel] if self._weighted else None

        # 3. Eligibility in strict order: no_cohort -> no_field -> ended -> blocks.
        coh: Optional[np.ndarray] = None
        if self._by_cohort:
            coh = ctx.cohort[sel].astype(np.int64)
            none_c = coh < 0
            if none_c.any():
                scatter_add(arrs["no_cohort"], k[none_c])
                if q is not None:
                    scatter_add(arrs["no_cohort_weight"], k[none_c], q[none_c])
                keep = ~none_c
                sel, k, coh = sel[keep], k[keep], coh[keep]
                if q is not None:
                    q = q[keep]
                if sel.size == 0:
                    return

        fi: Optional[np.ndarray] = None
        if self._by_field_index:
            fi = self._k0[sel].astype(np.int64)
            none_f = fi < 0
            if none_f.any():
                scatter_add(arrs["no_field"], k[none_f])
                if q is not None:
                    scatter_add(arrs["no_field_weight"], k[none_f], q[none_f])
                keep = ~none_f
                sel, k, fi = sel[keep], k[keep], fi[keep]
                if coh is not None:
                    coh = coh[keep]
                if q is not None:
                    q = q[keep]
                if sel.size == 0:
                    return

        grp: Optional[np.ndarray] = (ctx.group[sel].astype(np.int64)
                                     if self._by_group else None)
        cls: Optional[np.ndarray] = (ctx.hash_class[sel].astype(np.int64)
                                     if self._by_class else None)
        s1 = view.status1[sel]
        alive = s1 == _ALIVE
        if not alive.all():
            not_alive = ~alive
            end = np.full(sel.size, -1, dtype=np.int64)
            end[not_alive & (s1 == _BEACHED)] = 0
            end[not_alive & (s1 == _OUTSIDE)] = 1
            end[not_alive & (s1 == _EXPIRED)] = 2                 # only with time.max_age_days
            hit = end >= 0
            if hit.any():
                es = self._estride
                eidx = k[hit] * es["moment_age"] + end[hit] * es["end_state"]
                if coh is not None:
                    eidx = eidx + coh[hit] * es["cohort"]
                if fi is not None:
                    eidx = eidx + fi[hit] * es["field_index"]
                if grp is not None:
                    eidx = eidx + grp[hit] * es["group"]
                if cls is not None:
                    eidx = eidx + cls[hit] * es["class"]
                scatter_add(arrs["ended"], eidx)
                if q is not None:
                    scatter_add(arrs["ended_weight"], eidx, q[hit])
            sel = sel[alive]
            k = k[alive]
            if coh is not None:
                coh = coh[alive]
            if fi is not None:
                fi = fi[alive]
            if grp is not None:
                grp = grp[alive]
            if cls is not None:
                cls = cls[alive]
            if q is not None:
                q = q[alive]
            if sel.size == 0:
                return

        bs = self._stride
        bidx = k * bs["moment_age"]
        if coh is not None:
            bidx = bidx + coh * bs["cohort"]
        if fi is not None:
            bidx = bidx + fi * bs["field_index"]
        if grp is not None:
            bidx = bidx + grp * bs["group"]
        if cls is not None:
            bidx = bidx + cls * bs["class"]
        bidx = np.ascontiguousarray(bidx, dtype=np.int64)
        sel = np.ascontiguousarray(sel, dtype=np.int64)

        Q = ctx.quantities
        if _HAVE_NUMBA:
            self._update_blocks_parallel(view, sel, bidx)
            return

        lon1 = view.lon1[sel]
        lat1 = view.lat1[sel]

        # 4. Evaluate blocks and check beyond_max: refuse before mutating accumulators.
        disp_data = None
        if self._displacement:
            lon_r = ctx.release_lon[sel]
            lat_r = ctx.release_lat[sel]
            turns_f = self._turns[sel].astype(np.float64)
            dx = ((lon1 + 360.0 * turns_f) - lon_r) * self._coslat[sel] * METERS_PER_DEG_LAT
            dy = (lat1 - lat_r) * METERS_PER_DEG_LAT
            ix, fin_x, bey_x = integer_samples(dx, Q["dx"])
            iy, fin_y, bey_y = integer_samples(dy, Q["dy"])
            if ctx.beyond_max == "refuse":
                if bey_x.any():
                    self._refuse_beyond("dx", dx, bey_x, sel, view.g)
                if bey_y.any():
                    self._refuse_beyond("dy", dy, bey_y, sel, view.g)
            disp_data = (ix, iy, fin_x & fin_y, bey_x | bey_y)

        field_data = None
        if self._across is not None:
            k0_s = self._k0[sel]
            c = np.full(sel.size, np.nan, dtype=np.float64)
            uniq_e = [int(e) for e in np.unique(k0_s) if e >= 0]
            for e in uniq_e:
                m = k0_s == e
                c[m] = self._across.at(e, lon1[m], lat1[m]) - self._c_r[sel[m]]
            ic, fin_c, bey_c = integer_samples(c, Q[self._across_name])
            if ctx.beyond_max == "refuse" and bey_c.any():
                self._refuse_beyond(self._across_name, c, bey_c, sel, view.g)
            if self._along is not None:
                a = np.full(sel.size, np.nan, dtype=np.float64)
                for e in uniq_e:
                    m = k0_s == e
                    a[m] = self._along.at(e, lon1[m], lat1[m]) - self._a_r[sel[m]]
                ia, fin_a, bey_a = integer_samples(a, Q[self._along_name])
                if ctx.beyond_max == "refuse" and bey_a.any():
                    self._refuse_beyond(self._along_name, a, bey_a, sel, view.g)
                field_data = (ic, ia, fin_c & fin_a, bey_c | bey_a)
            else:
                field_data = (ic, None, fin_c, bey_c)

        vel_data = None
        if self._velocity:
            end_mask = np.zeros(ctx.n_particles, dtype=bool)
            end_mask[sel] = True
            xut = view.sample("u", "end", end_mask)[sel]
            xvt = view.sample("v", "end", end_mask)[sel]
            (i_ut, fin_ut, bey_ut, raw_ut,
             i_vt, fin_vt, bey_vt, raw_vt) = self._vel_integers(
                xut, xvt, view, sel, at_start=False)
            if ctx.beyond_max == "refuse":
                if bey_ut.any():
                    self._refuse_beyond(self._u_qname, raw_ut, bey_ut, sel, view.g)
                if bey_vt.any():
                    self._refuse_beyond(self._v_qname, raw_vt, bey_vt, sel, view.g)
            ur_raw = self._u_release[sel]
            vr_raw = self._v_release[sel]
            fin_ur = ur_raw != RELEASE_INVALID
            fin_vr = vr_raw != RELEASE_INVALID
            bey_ur = ur_raw == RELEASE_BEYOND
            bey_vr = vr_raw == RELEASE_BEYOND
            i_ur = np.where(fin_ur & ~bey_ur, ur_raw, 0).astype(np.int64)
            i_vr = np.where(fin_vr & ~bey_vr, vr_raw, 0).astype(np.int64)
            vel_data = (i_ur, i_ut, i_vr, i_vt,
                        fin_ur & fin_vr & fin_ut & fin_vt,
                        bey_ur | bey_vr | bey_ut | bey_vt)

        # 5. Scatter-add each block.
        if disp_data is not None:
            ix, iy, all_fin, any_bey = disp_data
            valid = all_fin & ~any_bey
            invalid = ~all_fin
            beyond = all_fin & any_bey
            if valid.any():
                bv = bidx[valid]
                vx, vy = ix[valid], iy[valid]
                vx2, vy2, vxy = vx * vx, vy * vy, vx * vy
                scatter_add(arrs["n_disp"], bv)
                scatter_add(arrs["sum_dx"], bv, vx)
                scatter_add(arrs["sum_dy"], bv, vy)
                scatter_add(arrs["sum_dx__dx"], bv, vx2)
                scatter_add(arrs["sum_dy__dy"], bv, vy2)
                scatter_add(arrs["sum_dx__dy"], bv, vxy)
                if q is not None:
                    qv = q[valid]
                    scatter_add(arrs["n_disp_weight"], bv, qv)
                    scatter_add(arrs["wsum_dx"], bv, qv * vx)
                    scatter_add(arrs["wsum_dy"], bv, qv * vy)
                    scatter_add(arrs["wsum_dx__dx"], bv, qv * vx2)
                    scatter_add(arrs["wsum_dy__dy"], bv, qv * vy2)
                    scatter_add(arrs["wsum_dx__dy"], bv, qv * vxy)
            if invalid.any():
                bi = bidx[invalid]
                scatter_add(arrs["invalid_disp"], bi)
                if q is not None:
                    scatter_add(arrs["invalid_disp_weight"], bi, q[invalid])
            if beyond.any():
                bb = bidx[beyond]
                scatter_add(arrs["beyond_disp"], bb)
                if q is not None:
                    scatter_add(arrs["beyond_disp_weight"], bb, q[beyond])

        if field_data is not None:
            ic, ia, all_fin, any_bey = field_data
            valid = all_fin & ~any_bey
            invalid = ~all_fin
            beyond = all_fin & any_bey
            if valid.any():
                bv = bidx[valid]
                vc = ic[valid]
                vc2 = vc * vc
                scatter_add(arrs["n_field"], bv)
                scatter_add(arrs["sum_c"], bv, vc)
                scatter_add(arrs["sum_c__c"], bv, vc2)
                if ia is not None:
                    va = ia[valid]
                    va2, vac = va * va, va * vc
                    scatter_add(arrs["sum_a"], bv, va)
                    scatter_add(arrs["sum_a__a"], bv, va2)
                    scatter_add(arrs["sum_a__c"], bv, vac)
                if q is not None:
                    qv = q[valid]
                    scatter_add(arrs["n_field_weight"], bv, qv)
                    scatter_add(arrs["wsum_c"], bv, qv * vc)
                    scatter_add(arrs["wsum_c__c"], bv, qv * vc2)
                    if ia is not None:
                        scatter_add(arrs["wsum_a"], bv, qv * va)
                        scatter_add(arrs["wsum_a__a"], bv, qv * va2)
                        scatter_add(arrs["wsum_a__c"], bv, qv * vac)
            if invalid.any():
                bi = bidx[invalid]
                scatter_add(arrs["invalid_field"], bi)
                if q is not None:
                    scatter_add(arrs["invalid_field_weight"], bi, q[invalid])
            if beyond.any():
                bb = bidx[beyond]
                scatter_add(arrs["beyond_field"], bb)
                if q is not None:
                    scatter_add(arrs["beyond_field_weight"], bb, q[beyond])

        if vel_data is not None:
            i_ur, i_ut, i_vr, i_vt, v_fin, v_bey = vel_data
            valid = v_fin & ~v_bey
            invalid = ~v_fin
            beyond = v_fin & v_bey
            if valid.any():
                bv = bidx[valid]
                vur, vut = i_ur[valid], i_ut[valid]
                vvr, vvt = i_vr[valid], i_vt[valid]
                vel_terms = (
                    ("sum_ur", vur),
                    ("sum_ut", vut),
                    ("sum_ur__ur", vur * vur),
                    ("sum_ut__ut", vut * vut),
                    ("sum_ur__ut", vur * vut),
                    ("sum_vr", vvr),
                    ("sum_vt", vvt),
                    ("sum_vr__vr", vvr * vvr),
                    ("sum_vt__vt", vvt * vvt),
                    ("sum_vr__vt", vvr * vvt),
                    ("sum_ur__vt", vur * vvt),
                    ("sum_vr__ut", vvr * vut),
                )
                scatter_add(arrs["n_vel"], bv)
                for sname, sval in vel_terms:
                    scatter_add(arrs[sname], bv, sval)
                if q is not None:
                    qv = q[valid]
                    scatter_add(arrs["n_vel_weight"], bv, qv)
                    for sname, sval in vel_terms:
                        scatter_add(arrs[f"w{sname}"], bv, qv * sval)
            if invalid.any():
                bi = bidx[invalid]
                scatter_add(arrs["invalid_vel"], bi)
                if q is not None:
                    scatter_add(arrs["invalid_vel_weight"], bi, q[invalid])
            if beyond.any():
                bb = bidx[beyond]
                scatter_add(arrs["beyond_vel"], bb)
                if q is not None:
                    scatter_add(arrs["beyond_vel_weight"], bb, q[beyond])

        if self._davis:
            ix, iy, d_fin, d_bey = disp_data
            i_ur, i_ut, i_vr, i_vt, v_fin, v_bey = vel_data
            all_fin = d_fin & v_fin
            any_bey = d_bey | v_bey
            valid = all_fin & ~any_bey
            invalid = ~all_fin
            beyond = all_fin & any_bey
            if valid.any():
                bv = bidx[valid]
                vx, vy = ix[valid], iy[valid]
                vur, vut = i_ur[valid], i_ut[valid]
                vvr, vvt = i_vr[valid], i_vt[valid]
                davis_terms = (
                    ("sum_ut__dx", vut * vx),
                    ("sum_ut__dy", vut * vy),
                    ("sum_vt__dx", vvt * vx),
                    ("sum_vt__dy", vvt * vy),
                    ("sum_ur__dx", vur * vx),
                    ("sum_ur__dy", vur * vy),
                    ("sum_vr__dx", vvr * vx),
                    ("sum_vr__dy", vvr * vy),
                    ("sum_davis_ut", vut),
                    ("sum_davis_vt", vvt),
                    ("sum_davis_ur", vur),
                    ("sum_davis_vr", vvr),
                    ("sum_davis_dx", vx),
                    ("sum_davis_dy", vy),
                )
                scatter_add(arrs["n_davis"], bv)
                for sname, sval in davis_terms:
                    scatter_add(arrs[sname], bv, sval)
                if q is not None:
                    qv = q[valid]
                    scatter_add(arrs["n_davis_weight"], bv, qv)
                    for sname, sval in davis_terms:
                        scatter_add(arrs[f"w{sname}"], bv, qv * sval)
            if invalid.any():
                bi = bidx[invalid]
                scatter_add(arrs["invalid_davis"], bi)
                if q is not None:
                    scatter_add(arrs["invalid_davis_weight"], bi, q[invalid])
            if beyond.any():
                bb = bidx[beyond]
                scatter_add(arrs["beyond_davis"], bb)
                if q is not None:
                    scatter_add(arrs["beyond_davis_weight"], bb, q[beyond])

    def _update_blocks_parallel(self, view: StepView, sel: np.ndarray, bidx: np.ndarray) -> None:
        """Fused parallel block evaluation and accumulation for alive age-matched particles."""
        ctx = self._ctx
        Q = ctx.quantities
        n_sel = int(sel.size)
        n_threads = max(1, int(get_num_threads()))
        n_bins = int(self._arrays[self.primary_array].size)
        weighted = self._weighted
        weight_q = (np.ascontiguousarray(ctx.weight_q, dtype=np.int64)
                    if weighted else self._dummy_i64)

        has_disp = self._displacement
        if has_disp:
            dx_q, dx_imax = float(Q["dx"].quantum), float(Q["dx"].i_max)
            dy_q, dy_imax = float(Q["dy"].quantum), float(Q["dy"].i_max)
            lon_r = ctx.release_lon
            lat_r = ctx.release_lat
            turns = self._turns
            coslat = self._coslat
        else:
            dx_q = dy_q = 1.0
            dx_imax = dy_imax = 1.0
            lon_r = lat_r = coslat = self._dummy_f64
            turns = self._dummy_i16

        has_across = self._across is not None
        has_along = self._along is not None
        if has_across:
            c_q = float(Q[self._across_name].quantum)
            c_imax = float(Q[self._across_name].i_max)
            k0_s = self._k0[sel]
            lon1_s = view.lon1[sel]
            lat1_s = view.lat1[sel]
            n_entries = int(self._across.n_entries)
            if n_entries == 1 and bool(np.all(k0_s == 0)):
                c_raw = np.ascontiguousarray(self._across.at(0, lon1_s, lat1_s), dtype=np.float64)
                a_raw = (np.ascontiguousarray(self._along.at(0, lon1_s, lat1_s), dtype=np.float64)
                         if has_along else self._dummy_f64)
            else:
                c_raw = np.full(n_sel, np.nan, dtype=np.float64)
                a_raw = np.full(n_sel, np.nan, dtype=np.float64) if has_along else self._dummy_f64
                for e in range(n_entries):
                    m = k0_s == e
                    if m.any():
                        c_raw[m] = self._across.at(e, lon1_s[m], lat1_s[m])
                        if has_along:
                            a_raw[m] = self._along.at(e, lon1_s[m], lat1_s[m])
            c_r = self._c_r
            if has_along:
                a_q = float(Q[self._along_name].quantum)
                a_imax = float(Q[self._along_name].i_max)
                a_r = self._a_r
            else:
                a_q = 1.0
                a_imax = 1.0
                a_r = self._dummy_f64
        else:
            c_q = c_imax = a_q = a_imax = 1.0
            c_raw = c_r = a_raw = a_r = self._dummy_f64

        has_vel = self._velocity
        has_ref = has_vel and (self._reference is not None)
        if has_vel:
            end_mask = np.zeros(ctx.n_particles, dtype=bool)
            end_mask[sel] = True
            xut_full = np.ascontiguousarray(view.sample("u", "end", end_mask), dtype=np.float64)
            xvt_full = np.ascontiguousarray(view.sample("v", "end", end_mask), dtype=np.float64)
            u_q = float(Q["u"].quantum)
            v_q = float(Q["v"].quantum)
            u_imax = float(Q[self._u_qname].i_max)
            v_imax = float(Q[self._v_qname].i_max)
            ur_raw = self._u_release
            vr_raw = self._v_release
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
        else:
            xut_full = xvt_full = self._dummy_f64
            u_q = u_imax = v_q = v_imax = 1.0
            ur_raw = vr_raw = ref_cell = ref_layer = self._dummy_i32
            has_ref_depth = False
            ref_iu = ref_iv = self._dummy_i32_2d

        n_slots = _N_WEIGHTED_SLOTS if weighted else _N_UNWEIGHTED_SLOTS
        use_partials = _use_partials(n_bins, n_slots, n_threads, _AGE_MOMENTS_PARTIAL_MAX_ELEMS)
        t_first_bey = np.empty((n_threads, 6), dtype=np.int64)

        def _check_refusal() -> None:
            if ctx.beyond_max != "refuse":
                return
            q_order = (
                (0, "dx"),
                (1, "dy"),
                (2, self._across_name),
                (3, self._along_name),
                (4, self._u_qname),
                (5, self._v_qname),
            )
            for idx_q, qname in q_order:
                if qname is None:
                    continue
                col = t_first_bey[:, idx_q]
                hits = col[col >= 0]
                if not hits.size:
                    continue
                m_first = int(hits.min())
                p_idx = int(sel[m_first])
                if idx_q == 0:
                    val = (((float(view.lon1[p_idx]) + 360.0 * float(self._turns[p_idx]))
                            - float(ctx.release_lon[p_idx]))
                           * float(self._coslat[p_idx]) * METERS_PER_DEG_LAT)
                elif idx_q == 1:
                    val = (float(view.lat1[p_idx]) - float(ctx.release_lat[p_idx])) * METERS_PER_DEG_LAT
                elif idx_q == 2:
                    val = float(c_raw[m_first]) - float(self._c_r[p_idx])
                elif idx_q == 3:
                    val = float(a_raw[m_first]) - float(self._a_r[p_idx])
                elif idx_q == 4:
                    if has_ref:
                        rc = int(ref_cell[p_idx])
                        rl = int(ref_layer[p_idx]) if has_ref_depth else 0
                        val = float(xut_full[p_idx]) - float(ref_iu[rl, rc]) * u_q
                    else:
                        val = float(xut_full[p_idx])
                else:
                    if has_ref:
                        rc = int(ref_cell[p_idx])
                        rl = int(ref_layer[p_idx]) if has_ref_depth else 0
                        val = float(xvt_full[p_idx]) - float(ref_iv[rl, rc]) * v_q
                    else:
                        val = float(xvt_full[p_idx])
                qq = Q[qname]
                pid = int(ctx.particle_offset) + p_idx
                raise ValueError(
                    f"statistics item {self.name!r}: quantity {qname!r} = {val!r} at step "
                    f"{view.g} (particle {pid}) is beyond its bound max = {qq.max!r} "
                    f"(i_max {qq.i_max}); valid: a larger statistics.quantities.{qname}.max, "
                    "or statistics.beyond_max: count")

        if use_partials:
            t_acc = np.zeros((n_threads, n_bins, n_slots), dtype=np.int64)
            _age_moments_accum_partials_kernel(
                sel, bidx, weighted, weight_q,
                has_disp, view.lon1, view.lat1, lon_r, lat_r, turns, coslat,
                dx_q, dx_imax, dy_q, dy_imax,
                has_across, has_along, c_raw, c_r, c_q, c_imax, a_raw, a_r, a_q, a_imax,
                has_vel, has_ref, xut_full, xvt_full,
                ref_cell, has_ref_depth, ref_layer, ref_iu, ref_iv, int(REFERENCE_INVALID),
                u_q, u_imax, v_q, v_imax,
                ur_raw, vr_raw, int(RELEASE_INVALID), int(RELEASE_BEYOND),
                self._davis,
                t_acc, t_first_bey,
            )
            _check_refusal()
            for t in range(1, n_threads):
                t_acc[0] += t_acc[t]
            reduced = t_acc[0]
            for s_idx, flat_v in self._slot_targets:
                flat_v += reduced[:, s_idx]
        else:
            out_ints = np.empty((n_sel, 8), dtype=np.int64)
            out_flags = np.empty((n_sel, 3), dtype=np.int8)
            _age_moments_prepare_large_kernel(
                sel,
                has_disp, view.lon1, view.lat1, lon_r, lat_r, turns, coslat,
                dx_q, dx_imax, dy_q, dy_imax,
                has_across, has_along, c_raw, c_r, c_q, c_imax, a_raw, a_r, a_q, a_imax,
                has_vel, has_ref, xut_full, xvt_full,
                ref_cell, has_ref_depth, ref_layer, ref_iu, ref_iv, int(REFERENCE_INVALID),
                u_q, u_imax, v_q, v_imax,
                ur_raw, vr_raw, int(RELEASE_INVALID), int(RELEASE_BEYOND),
                out_ints, out_flags, t_first_bey,
            )
            _check_refusal()
            if n_bins > 0:
                n_stripes = min(n_threads, n_bins)
                sf = self._slot_flats
                passes = (False, True) if weighted else (False,)
                for is_w in passes:
                    off = _N_UNWEIGHTED_SLOTS if is_w else 0
                    if has_disp:
                        _am_stripe_disp_kernel(
                            sel, bidx, n_bins, n_stripes, is_w, weight_q,
                            out_ints, out_flags,
                            sf[off + 0], sf[off + 1], sf[off + 2], sf[off + 3],
                            sf[off + 4], sf[off + 5], sf[off + 6], sf[off + 7],
                        )
                    if has_across:
                        _am_stripe_field_kernel(
                            sel, bidx, n_bins, n_stripes, is_w, weight_q, has_along,
                            out_ints, out_flags,
                            sf[off + 8], sf[off + 9], sf[off + 10], sf[off + 11],
                            sf[off + 12], sf[off + 13], sf[off + 14], sf[off + 15],
                        )
                    if has_vel:
                        _am_stripe_vel_kernel(
                            sel, bidx, n_bins, n_stripes, is_w, weight_q,
                            out_ints, out_flags,
                            sf[off + 16], sf[off + 17], sf[off + 18], sf[off + 19],
                            sf[off + 20], sf[off + 21], sf[off + 22], sf[off + 23],
                            sf[off + 24], sf[off + 25], sf[off + 26], sf[off + 27],
                            sf[off + 28], sf[off + 29], sf[off + 30],
                        )
                    if self._davis:
                        _am_stripe_davis_kernel(
                            sel, bidx, n_bins, n_stripes, is_w, weight_q,
                            out_ints, out_flags,
                            sf[off + 31], sf[off + 32], sf[off + 33], sf[off + 34],
                            sf[off + 35], sf[off + 36], sf[off + 37], sf[off + 38],
                            sf[off + 39], sf[off + 40], sf[off + 41], sf[off + 42],
                            sf[off + 43], sf[off + 44], sf[off + 45], sf[off + 46],
                            sf[off + 47],
                        )

    def state_out(self) -> Dict[str, StateArray]:
        """Checkpoint state: ``turns`` (int16 ``(particle,)``) with ``displacement``
        and ``u_release`` / ``v_release`` (int32 ``(particle,)``) with ``velocity``."""
        self._require()
        out: Dict[str, StateArray] = {}
        if self._displacement:
            out["turns"] = StateArray(self._turns.copy(), ("particle",))
        if self._velocity:
            out["u_release"] = StateArray(self._u_release.copy(), ("particle",))
            out["v_release"] = StateArray(self._v_release.copy(), ("particle",))
        return out

    def commit(self) -> Dict[str, DenseArray]:
        """Copies of all dense int64 arrays of this leg, in the order of :meth:`shapes`."""
        self._require()
        return {name: DenseArray(self._arrays[name].copy(), self._dims[name])
                for name in self._dims}

    def coords(self) -> Dict[str, np.ndarray]:
        """Coordinates of ``moment_age``, ``end_state``, ``cohort`` and ``field_index``."""
        ctx = self._require()
        out: Dict[str, np.ndarray] = {
            "ages_days": np.array(self._ages, dtype=np.float64),
            "end_state": np.array(END_STATES_EXPIRY if self.expiry else END_STATES, dtype=str),
        }
        if self._by_cohort:
            for col, v in ctx.cohort_table.items():
                out[col] = np.asarray(v).copy()
        if self._by_field_index:
            out["field_index"] = np.arange(int(self._across.n_entries), dtype=np.int32)
        if self._by_group:
            out["group"] = _group_values(self.inputs, self.name)
        if self._by_class:
            out["class"] = _class_values(self.inputs, self.name)
        return out

    def coord_dims(self) -> Dict[str, str]:
        """The dim of each coordinate of :meth:`coords`."""
        return _coord_dims(self.coords(), self._ctx.cohort_table, self.spec.by, _COORD_DIM)

    def attrs(self) -> Dict[str, object]:
        """Metadata of the item's store group."""
        ctx = self._require()
        Q = ctx.quantities
        blocks: Dict[str, Dict[str, object]] = {}
        symbols: Dict[str, str] = {}
        qorder: List[str] = []

        if self._displacement:
            blocks["displacement"] = {"count": "n_disp", "sums": list(_DISP_SUMS)}
            symbols["dx"] = "dx"
            symbols["dy"] = "dy"
            qorder += ["dx", "dy"]

        if self._across is not None:
            blocks["field"] = {"count": "n_field", "sums": list(self._field_sums())}
            symbols["c"] = self._across_name
            qorder.append(self._across_name)
            if self._along is not None:
                symbols["a"] = self._along_name
                if self._along_name not in qorder:
                    qorder.append(self._along_name)

        if self._velocity:
            uq, vq = self._u_qname, self._v_qname
            blocks["velocity"] = {"count": "n_vel", "sums": list(_VEL_SUMS)}
            symbols["ur"] = uq
            symbols["ut"] = uq
            symbols["vr"] = vq
            symbols["vt"] = vq
            for qn in (uq, vq):
                if qn not in qorder:
                    qorder.append(qn)

        if self._davis:
            uq, vq = self._u_qname, self._v_qname
            blocks["davis"] = {"count": "n_davis", "sums": list(_DAVIS_SUMS)}
            symbols["davis_ut"] = uq
            symbols["davis_vt"] = vq
            symbols["davis_ur"] = uq
            symbols["davis_vr"] = vq
            symbols["davis_dx"] = "dx"
            symbols["davis_dy"] = "dy"

        quantities_meta = {
            qn: {"quantum": float(Q[qn].quantum), "max": float(Q[qn].max), "units": Q[qn].units}
            for qn in qorder
        }
        rounding_term = {qn: float(Q[qn].quantum) ** 2 / 12.0 for qn in qorder}

        out: Dict[str, object] = {
            "measure": "particles at age",
            "moment_steps": [int(s) for s in self._steps],
            "blocks": blocks,
            "symbols": symbols,
            "quantities": quantities_meta,
            "rounding_term": rounding_term,
            "beyond_max": str(ctx.beyond_max),
            "displacement_convention": DISPLACEMENT_CONVENTION,
        }
        if self._velocity:
            out["velocity"] = "eddy" if self._reference is not None else "plain"
            out["reference"] = self._ref_name
        return out
