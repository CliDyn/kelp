"""Bit-for-bit parity and thread-count determinism for parallel statistics accumulation.

Tests cover:
- ``base.scatter_add`` (both per-thread partials and disjoint bin-stripe forms,
  dense and sparse random bins, weighted and unweighted, out-of-range prefix
  semantics);
- ``Sums.update`` (fused parallel quantization, reference lookup, eddy
  differences, integer-sample products, weighted and unweighted, labelled and
  unlabelled, small and large bin targets, ``beyond_max`` count and refuse);
- ``field_events`` (parallel ``band_of``, and full multi-step
  ``FieldEvents.update`` with holds, gaps, streams, labels, weights and row
  properties);
- ``AgeMoments.update`` (parallel per-step ``turns`` and age-match pass,
  antimeridian wrapping, fused parallel moment accumulation across all four
  blocks, weighted and unweighted, small and large bin targets, ``beyond_max``);
- ``Regions`` (parallel ``step_events`` and fused ``steps_inside`` + transition
  scan in ``Regions.update``, multi-layer labels, stays, per-particle table,
  weights and event rows).

All data is synthetic.  Reference implementations are private copies of the
serial paths kept inside this module.
"""
from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np
import pytest

try:
    import numba
    _HAVE_NUMBA = True
except ImportError:  # pragma: no cover
    _HAVE_NUMBA = False

from kelp.core.geometry import DEG2RAD, METERS_PER_DEG_LAT
from kelp.core.particles import ParticleState, ParticleStatus
from kelp.statistics import age_moments as am_mod
from kelp.statistics import base as base_mod
from kelp.statistics import clock as clock_mod
from kelp.statistics import field_events as fe_mod
from kelp.statistics import regions as reg_mod
from kelp.statistics import sums as sums_mod
from kelp.statistics.age_moments import AgeMoments, RELEASE_BEYOND, RELEASE_INVALID
from kelp.statistics.base import ResolvedInputs, RunContext, StepView
from kelp.statistics.clock import AgeBins, StatsClock, Windows
from kelp.statistics.config import (
    GridSpec, ItemSpec, WindowSpec,
)
from kelp.statistics.field_events import (
    CAUSE_BEACHED, CAUSE_GAP, CAUSE_OUTSIDE, FieldEvents,
    HOLD_KIND_CONFIRMED, STATUS_AFTER_GAP, STATUS_BEACHED, STATUS_GAP,
    STATUS_OUTSIDE, STATUS_RELEASE, STATUS_RESUSPENDED,
    _capacity_error, _crossing_eligible, _event_property,
    _process_entry_crossings,
)
from kelp.statistics.fields import FieldInput, REFERENCE_INVALID, ReferenceInput
from kelp.statistics.grids import DepthBins, Labels, build_grid
from kelp.statistics.items import _rank_within_particle, _scatter_weights
from kelp.statistics.lines import segment_points
from kelp.statistics.quantities import EDDY_COMPONENT, Quantity, integer_samples, rounded
from kelp.statistics.regions import (
    CAUSE_BEACHED as REG_CAUSE_BEACHED,
    CAUSE_LEFT as REG_CAUSE_LEFT,
    CAUSE_OUTSIDE as REG_CAUSE_OUTSIDE,
    KIND_ENTRY, KIND_EXIT, Regions, _empty_events,
)
from kelp.statistics.sums import Sums

_ALIVE = int(ParticleStatus.ALIVE)
_BEACHED = int(ParticleStatus.BEACHED)
_OUTSIDE = int(ParticleStatus.OUTSIDE)
_NOT_RELEASED = int(ParticleStatus.NOT_RELEASED)


def _thread_counts() -> Tuple[int, ...]:
    """Thread counts 1, 2, 3 bounded by the active Numba thread cap."""
    if not _HAVE_NUMBA:
        return (1,)
    cap = int(numba.config.NUMBA_NUM_THREADS)
    return tuple(t for t in (1, 2, 3) if t <= cap)


def _with_threads(n_threads: int, fn):
    if not _HAVE_NUMBA:
        return fn()
    before = numba.get_num_threads()
    try:
        numba.set_num_threads(n_threads)
        return fn()
    finally:
        numba.set_num_threads(before)


# ---------------------------------------------------------------------------
# Minimal mock sampler / StepView helper
# ---------------------------------------------------------------------------

class _MockSampler:
    """Deterministic per-step endpoint sampler returning precomputed arrays."""

    def __init__(self, start_vals: Mapping[str, np.ndarray],
                 end_vals: Mapping[str, np.ndarray]) -> None:
        self._start = dict(start_vals)
        self._end = dict(end_vals)

    def _get(self, name: str, where: str, mask: np.ndarray) -> np.ndarray:
        src = self._start if where == "start" else self._end
        arr = src.get(name)
        if arr is None:
            return np.full(mask.shape, np.nan, dtype=np.float64)
        return np.where(mask, arr, np.nan)

    def sample(self, quantity: str, where: str, mask: np.ndarray) -> np.ndarray:
        return self._get(quantity, where, mask)

    def sample_uv(self, where: str, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return self._get("u", where, mask), self._get("v", where, mask)


def _make_state(lon: np.ndarray, lat: np.ndarray, z: np.ndarray,
                status: np.ndarray,
                reason: Optional[np.ndarray] = None) -> ParticleState:
    n = lon.shape[0]
    st = ParticleState(
        lon=np.asarray(lon, dtype=np.float64),
        lat=np.asarray(lat, dtype=np.float64),
        z=np.asarray(z, dtype=np.float64),
        status=np.asarray(status, dtype=np.int8),
        nearest_node=np.full(n, -1, dtype=np.int32),
    )
    if reason is not None:
        st = st.replace(failure_reason=np.asarray(reason, dtype=np.int8))
    return st


# ---------------------------------------------------------------------------
# Serial reference implementations (copied from the pre-parallel versions)
# ---------------------------------------------------------------------------

def _ref_scatter_add(acc: np.ndarray, flat_index: np.ndarray,
                     weights: Optional[np.ndarray] = None) -> None:
    flat = acc.reshape(-1)
    idx = np.ascontiguousarray(flat_index, dtype=np.int64).reshape(-1)
    ok = idx >= 0
    if weights is None:
        np.add.at(flat, idx[ok], 1)
    else:
        w = np.ascontiguousarray(weights, dtype=np.int64).reshape(-1)
        np.add.at(flat, idx[ok], w[ok])


def _ref_sums_update(item: Sums, view: StepView) -> None:
    """Reference copy of the serial ``Sums.update``."""
    ctx = item._ctx
    g = view.g
    if item._every > 1 and not clock_mod.sampled(g, item._every, item._phase,
                                                 ctx.clock.direction):
        return
    if item._min_days is not None and not clock_mod.follow_up_ok(
            g, ctx.planned_steps, ctx.clock.dt, item._min_days):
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

    for q in item._quantities:
        if q in EDDY_COMPONENT:
            continue
        xq = view.sample(q, "end", keep)[sel]
        sampled[q] = xq
        iq, fin, bey = integer_samples(xq, Q[q])
        ints[q] = iq
        finites[q] = fin
        beyonds[q] = bey
        raw_vals[q] = xq

    if item._reference is not None:
        ref = item._reference
        ref_cell = view.cell(ref.grid)[sel]
        ref_layer = (view.depth_bin(ref.depth_bins)[sel]
                     if ref.depth_bins is not None
                     else np.zeros(n, dtype=np.int64))
        ref_u, ref_v, ref_ok = ref.at(ref_cell, ref_layer)
        ref_by_eddy = {"u_eddy": ref_u, "v_eddy": ref_v}
        for q in item._quantities:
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
        for q in item._quantities:
            bey = beyonds[q]
            if bey.any():
                j = int(np.flatnonzero(bey)[0])
                pid = int(ctx.particle_offset) + int(sel[j])
                val = float(raw_vals[q][j])
                qq = Q[q]
                fix = ("a larger statistics.headroom.steps" if q == "age"
                       else f"a larger statistics.quantities.{q}.max")
                raise ValueError(
                    f"statistics item {item.name!r}: quantity {q!r} = {val!r} at step {g} "
                    f"(particle {pid}) is beyond its bound max = {qq.max!r} "
                    f"(i_max {qq.i_max}); valid: {fix}, or statistics.beyond_max: count")

    cidx, bad = item._index(view, sel)
    all_finite = np.ones(n, dtype=bool)
    any_beyond = np.zeros(n, dtype=bool)
    for q in item._quantities:
        all_finite &= finites[q]
        any_beyond |= beyonds[q]
    valid = all_finite & ~any_beyond
    invalid = ~all_finite
    beyond = all_finite & any_beyond

    has_valid = bool(valid.any())
    has_invalid = bool(invalid.any())
    has_beyond = bool(beyond.any())
    if has_valid:
        ival = {q: ints[q][valid] for q in item._quantities}
        pval = {pair: ival[pair[0]] * ival[pair[1]] for pair in item._products}
    if item._weighted:
        q_sel = ctx.weight_q[sel]
        q_valid = q_sel[valid] if has_valid else None
        q_invalid = q_sel[invalid] if has_invalid else None
        q_beyond = q_sel[beyond] if has_beyond else None
        if has_valid:
            wival = {q: q_valid * ival[q] for q in item._quantities}
            wpval = {pair: q_valid * pval[pair] for pair in item._products}

    rows = cidx if item._labelled else (cidx,)
    for row in rows:
        if has_valid:
            cv = row[valid]
            _ref_scatter_add(item._n, cv)
            for q in item._quantities:
                _ref_scatter_add(item._sums[q], cv, ival[q])
            for pair in item._products:
                _ref_scatter_add(item._prod_sums[pair], cv, pval[pair])
            if item._weighted:
                _ref_scatter_add(item._n_weight, cv, q_valid)
                for q in item._quantities:
                    _ref_scatter_add(item._wsums[q], cv, wival[q])
                for pair in item._products:
                    _ref_scatter_add(item._wprod_sums[pair], cv, wpval[pair])
        if has_invalid:
            ci = row[invalid]
            _ref_scatter_add(item._invalid, ci)
            if item._weighted:
                _ref_scatter_add(item._invalid_weight, ci, q_invalid)
        if has_beyond:
            cb = row[beyond]
            _ref_scatter_add(item._beyond, cb)
            if item._weighted:
                _ref_scatter_add(item._beyond_weight, cb, q_beyond)

    if item._labelled:
        layer = np.arange(bad.shape[0], dtype=np.int64)[:, None]
        oidx = np.where(bad, layer, -1)
    else:
        oidx = np.where(bad, 0, -1)
    _ref_scatter_add(item._outside, oidx.astype(np.int64, copy=False).reshape(-1))
    if item._weighted:
        for row_o in (oidx if oidx.ndim > 1 else (oidx,)):
            _ref_scatter_add(item._outside_weight, row_o, q_sel)


def _ref_band_of(values: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Reference copy of serial ``field_events.band_of``."""
    vals = np.ascontiguousarray(values, dtype=np.float64).reshape(-1)
    arr = np.asarray(F, dtype=np.float64).reshape(-1)
    fin = np.isfinite(arr)
    out = np.full(arr.shape[0], -1, dtype=np.int16)
    if fin.any():
        out[fin] = np.searchsorted(vals, arr[fin], side="right").astype(np.int16)
    return out


def _ref_scan_pending_end(
    g_end, hold_T_steps,
    p_particle, p_field, p_level, p_hold, p_direction, p_g, p_frac, p_ordinal,
    p_lon, p_lat, p_z, p_props,
    head, nxt, free_stack, pool_meta,
    out_part, out_field, out_level, out_hold, out_dir, out_g, out_frac, out_ord,
    out_lon, out_lat, out_z, out_props,
) -> int:
    """Reference copy of serial ``_scan_pending_end``."""
    cap = p_particle.shape[0]
    free_top = int(pool_meta[0])
    n_props = p_props.shape[1]
    n_out = 0
    for s in range(cap):
        i = int(p_particle[s])
        if i < 0:
            continue
        hh = int(p_hold[s])
        if float(g_end - int(p_g[s])) + (0.0 - float(p_frac[s])) >= float(hold_T_steps[hh]):
            out_part[n_out] = i
            out_field[n_out] = p_field[s]
            out_level[n_out] = p_level[s]
            out_hold[n_out] = hh
            out_dir[n_out] = p_direction[s]
            out_g[n_out] = p_g[s]
            out_frac[n_out] = p_frac[s]
            out_ord[n_out] = p_ordinal[s]
            out_lon[n_out] = p_lon[s]
            out_lat[n_out] = p_lat[s]
            out_z[n_out] = p_z[s]
            for ip in range(n_props):
                out_props[n_out, ip] = p_props[s, ip]
            n_out += 1
            prev = -1
            cur = int(head[i])
            while cur != -1:
                if cur == s:
                    if prev == -1:
                        head[i] = nxt[cur]
                    else:
                        nxt[prev] = nxt[cur]
                    nxt[cur] = -1
                    break
                prev = cur
                cur = int(nxt[cur])
            p_particle[s] = -1
            free_stack[free_top] = s
            free_top += 1
    pool_meta[0] = free_top
    return n_out


def _ref_field_events_update(item: FieldEvents, view: StepView) -> None:
    """Reference copy of serial ``FieldEvents.update`` (with holds)."""
    ctx = item._ctx
    g = int(view.g)
    n_particles = int(ctx.n_particles)
    n_entries = int(item._field.n_entries)
    vals = item._ls.values
    fwd = ctx.clock.direction > 0
    s0, s1 = view.status0, view.status1

    is_release = (g == ctx.release_step) & (s0 == _ALIVE)
    eligible = _crossing_eligible(view)
    is_resusp = (s0 == _BEACHED) & (s1 == _ALIVE)
    is_beached = (s0 == _ALIVE) & (s1 == _BEACHED)
    is_outside = (s0 == _ALIVE) & (s1 == _OUTSIDE)

    has_stream = item._stream is not False
    sampled = item._sampled
    has_sampled = has_stream and bool(sampled.any())
    reason_arr = view.reason1

    has_rel = bool(is_release.any())
    has_elig = bool(eligible.any())
    has_resusp = bool(is_resusp.any())
    resusp_idx = np.flatnonzero(is_resusp).astype(np.int64) if has_resusp else None
    resusp_b1: List[np.ndarray] = []

    need_f1 = eligible | is_resusp
    if has_sampled:
        need_f1 = need_f1 | (sampled & (is_beached | is_outside))
    has_f1 = bool(need_f1.any())

    cand_ord = np.zeros(n_particles, dtype=np.int32)
    n_hp = len(item._hold_props)

    new_slots_list: List[np.ndarray] = []
    imm_chunks: List[Tuple[np.ndarray, ...]] = []
    fs_chunks: List[Tuple[np.ndarray, ...]] = []
    dec_chunks: List[Tuple[np.ndarray, ...]] = []

    v_parts: List[np.ndarray] = []
    v_fields: List[np.ndarray] = []
    v_vals: List[np.ndarray] = []
    v_fracs: List[np.ndarray] = []
    v_dirs: List[np.ndarray] = []
    v_ords: List[np.ndarray] = []

    s_parts: List[np.ndarray] = []
    s_fields: List[np.ndarray] = []
    s_fracs: List[np.ndarray] = []
    s_kinds: List[np.ndarray] = []
    s_reasons: List[np.ndarray] = []
    s_fvals: List[np.ndarray] = []

    total_overflow = 0

    for e in range(n_entries):
        if has_rel:
            f0 = item._field.at(e, view.lon0, view.lat0, is_release)
            b0_rel = _ref_band_of(vals, f0)
            item._band[is_release, e] = b0_rel[is_release]
            item._band_lo[is_release, e] = b0_rel[is_release]
            item._band_hi[is_release, e] = b0_rel[is_release]
            item._done[is_release, e, :] = 0
        else:
            f0 = np.full(n_particles, np.nan, dtype=np.float64)

        if has_f1:
            f1 = item._field.at(e, view.lon1, view.lat1, need_f1)
            b1 = _ref_band_of(vals, f1)
        else:
            f1 = np.full(n_particles, np.nan, dtype=np.float64)
            b1 = np.full(n_particles, -1, dtype=np.int16)

        if has_resusp:
            resusp_b1.append(b1[resusp_idx].copy())

        changed = eligible & (item._band[:, e] != b1) if has_elig else np.zeros(n_particles, dtype=bool)
        has_chg = bool(changed.any())
        if has_chg:
            need_f0_extra = changed & ~is_release
            if need_f0_extra.any():
                f0_extra = item._field.at(e, view.lon0, view.lat0, need_f0_extra)
                f0 = np.where(need_f0_extra, f0_extra, f0)
            b0 = _ref_band_of(vals, f0)
            is_after_gap = changed & (b0 < 0) & (b1 >= 0)
            is_gap_elig = changed & (b0 >= 0) & (b1 < 0)
            has_cross = changed & (b0 >= 0) & (b1 >= 0) & (b0 != b1)
        else:
            b0 = None
            is_after_gap = np.zeros(n_particles, dtype=bool)
            is_gap_elig = np.zeros(n_particles, dtype=bool)
            has_cross = np.zeros(n_particles, dtype=bool)

        if is_after_gap.any():
            item._band[is_after_gap, e] = b1[is_after_gap]
            item._band_lo[is_after_gap, e] = b1[is_after_gap]
            item._band_hi[is_after_gap, e] = b1[is_after_gap]
            item._done[is_after_gap, e, :] = 0

        if is_gap_elig.any():
            g_idx = np.flatnonzero(is_gap_elig).astype(np.int64)
            item._close_slots(g_idx, np.full(g_idx.size, CAUSE_GAP, dtype=np.int8),
                              e, g, 0.0, g, 0.0)
            item._band[is_gap_elig, e] = -1
            item._band_lo[is_gap_elig, e] = -1
            item._band_hi[is_gap_elig, e] = -1
            item._done[is_gap_elig, e, :] = 0

        if has_cross.any():
            ev = fe_mod.step_events(vals, f0, f1, has_cross, b0=b0, b1=b1)
            if ev.particle.size:
                n_live = item._pending_cap - int(item._pool_meta[0])
                max_pass = int(item._val_hold_count[ev.value].sum())
                max_dec = max(n_live, 0)

                dec_part = np.empty(max_dec, dtype=np.int64)
                dec_field = np.empty(max_dec, dtype=np.int16)
                dec_level = np.empty(max_dec, dtype=np.int16)
                dec_hold = np.empty(max_dec, dtype=np.int8)
                dec_dir = np.empty(max_dec, dtype=np.int8)
                dec_g = np.empty(max_dec, dtype=np.int64)
                dec_frac = np.empty(max_dec, dtype=np.float64)
                dec_ord = np.empty(max_dec, dtype=np.int32)
                dec_lon = np.empty(max_dec, dtype=np.float64)
                dec_lat = np.empty(max_dec, dtype=np.float64)
                dec_z = np.empty(max_dec, dtype=np.float64)
                dec_props = np.empty((max_dec, n_hp), dtype=np.float64)
                dec_at_frac = np.empty(max_dec, dtype=np.float64)
                dec_conf = np.empty(max_dec, dtype=np.bool_)

                imm_part = np.empty(max_pass, dtype=np.int64)
                imm_level = np.empty(max_pass, dtype=np.int16)
                imm_hold = np.empty(max_pass, dtype=np.int8)
                imm_dir = np.empty(max_pass, dtype=np.int8)
                imm_frac = np.empty(max_pass, dtype=np.float64)
                imm_ord = np.empty(max_pass, dtype=np.int32)

                fs_part = np.empty(max_pass, dtype=np.int64)
                fs_level = np.empty(max_pass, dtype=np.int16)
                fs_hold = np.empty(max_pass, dtype=np.int8)
                fs_dir = np.empty(max_pass, dtype=np.int8)
                fs_frac = np.empty(max_pass, dtype=np.float64)
                new_sl = np.empty(max_pass, dtype=np.int32)
                xk = item._x_kernel_buffers(e, max_dec, max_pass, int(ev.particle.size))

                n_dec, n_imm, n_fs, n_new, ovf, _n_xc = _process_entry_crossings(
                    ev.particle, ev.value, ev.frac, ev.rising,
                    e, g, fwd,
                    item._val_pair_ptr, item._ls.pair_level, item._ls.pair_sign,
                    item._pair_hold_ptr, item._pair_hold_idx,
                    item._ls.level_value, item._hold_T_steps,
                    item._hold_is_offset, item._hold_cand_any,
                    item._bit_on, item._bit_off,
                    item._band_lo, item._band_hi, item._done, cand_ord,
                    item._p_particle, item._p_field, item._p_level, item._p_hold,
                    item._p_direction, item._p_g, item._p_frac, item._p_ordinal,
                    item._p_lon, item._p_lat, item._p_z, item._p_props,
                    item._head, item._nxt, item._free_stack, item._pool_meta,
                    dec_part, dec_field, dec_level, dec_hold, dec_dir, dec_g, dec_frac,
                    dec_ord, dec_lon, dec_lat, dec_z, dec_props, dec_at_frac, dec_conf,
                    imm_part, imm_level, imm_hold, imm_dir, imm_frac, imm_ord,
                    fs_part, fs_level, fs_hold, fs_dir, fs_frac,
                    new_sl,
                    item._track_x, item._hold_offset, *xk,
                )
                total_overflow += int(ovf)
                if n_dec:
                    dec_chunks.append((
                        dec_part[:n_dec], dec_field[:n_dec], dec_level[:n_dec],
                        dec_hold[:n_dec], dec_dir[:n_dec], dec_g[:n_dec], dec_frac[:n_dec],
                        dec_ord[:n_dec], dec_lon[:n_dec], dec_lat[:n_dec], dec_z[:n_dec],
                        dec_props[:n_dec], dec_at_frac[:n_dec], dec_conf[:n_dec],
                    ))
                if n_imm:
                    imm_chunks.append((
                        imm_part[:n_imm], np.full(n_imm, e, dtype=np.int16),
                        imm_level[:n_imm], imm_hold[:n_imm], imm_dir[:n_imm],
                        imm_frac[:n_imm], imm_ord[:n_imm],
                    ))
                if n_fs:
                    fs_chunks.append((
                        fs_part[:n_fs], np.full(n_fs, e, dtype=np.int16),
                        fs_level[:n_fs], fs_hold[:n_fs], fs_dir[:n_fs], fs_frac[:n_fs],
                    ))
                if n_new:
                    new_slots_list.append(new_sl[:n_new])
                if has_sampled:
                    sm = sampled[ev.particle]
                    if sm.any():
                        sp_p = ev.particle[sm]
                        step_dir = np.where(ev.rising[sm], 0, 1).astype(np.int8)
                        phys_dir = step_dir if fwd else (1 - step_dir).astype(np.int8)
                        v_parts.append(sp_p)
                        v_fields.append(np.full(sp_p.size, e, dtype=np.int16))
                        v_vals.append(ev.value[sm])
                        v_fracs.append(ev.frac[sm])
                        v_dirs.append(phys_dir)
                        v_ords.append(ev.ordinal[sm])
            item._band[has_cross, e] = b1[has_cross]

        if has_sampled:
            s_rel = is_release & sampled
            s_gap = ((is_release & ~np.isfinite(f0)) | is_gap_elig) & sampled
            s_ag = is_after_gap & sampled
            s_res = is_resusp & sampled
            s_bea = is_beached & sampled
            s_out = is_outside & sampled
            status_specs = (
                (s_rel, 0.0, STATUS_RELEASE, f0, False),
                (s_gap, 0.0, STATUS_GAP, f0, False),
                (s_ag, 1.0, STATUS_AFTER_GAP, f1, False),
                (s_res, 1.0, STATUS_RESUSPENDED, f1, False),
                (s_bea, 1.0, STATUS_BEACHED, f1, False),
                (s_out, 1.0, STATUS_OUTSIDE, f1, True),
            )
            for mask, frac_val, kind_code, src_f, with_reason in status_specs:
                if not mask.any():
                    continue
                idx = np.flatnonzero(mask).astype(np.int64)
                m = int(idx.size)
                s_parts.append(idx)
                s_fields.append(np.full(m, e, dtype=np.int16))
                s_fracs.append(np.full(m, frac_val, dtype=np.float64))
                s_kinds.append(np.full(m, kind_code, dtype=np.int8))
                if with_reason and reason_arr is not None:
                    s_reasons.append(reason_arr[idx].astype(np.int8))
                else:
                    s_reasons.append(np.zeros(m, dtype=np.int8))
                s_fvals.append(src_f[idx])

    if total_overflow > 0:
        raise _capacity_error(
            item.name, item._pending_cap, item._pending_capacity, n_particles,
            f"step {g}", item._pending_cap + total_overflow)

    new_slots = (np.concatenate(new_slots_list) if len(new_slots_list) > 1
                 else (new_slots_list[0] if new_slots_list else np.empty(0, dtype=np.int32)))
    if new_slots.size:
        ns_p = item._p_particle[new_slots]
        ns_fr = item._p_frac[new_slots]
        nlon, nlat, nz = segment_points(
            view.lon0, view.lat0, view.z0, view.lon1, view.lat1, view.z1, ns_p, ns_fr)
        item._p_lon[new_slots] = nlon
        item._p_lat[new_slots] = nlat
        item._p_z[new_slots] = nz

    if imm_chunks:
        im_p = np.concatenate([c[0] for c in imm_chunks])
        im_f = np.concatenate([c[1] for c in imm_chunks])
        im_l = np.concatenate([c[2] for c in imm_chunks])
        im_h = np.concatenate([c[3] for c in imm_chunks])
        im_d = np.concatenate([c[4] for c in imm_chunks])
        im_fr = np.concatenate([c[5] for c in imm_chunks])
        im_o = np.concatenate([c[6] for c in imm_chunks])
        im_lon, im_lat, im_z = segment_points(
            view.lon0, view.lat0, view.z0, view.lon1, view.lat1, view.z1, im_p, im_fr)
    else:
        im_p = None

    if fs_chunks:
        fs_p = np.concatenate([c[0] for c in fs_chunks])
        fs_f = np.concatenate([c[1] for c in fs_chunks])
        fs_l = np.concatenate([c[2] for c in fs_chunks])
        fs_h = np.concatenate([c[3] for c in fs_chunks])
        fs_d = np.concatenate([c[4] for c in fs_chunks])
        fs_fr = np.concatenate([c[5] for c in fs_chunks])
        fs_lon, fs_lat, fs_z = segment_points(
            view.lon0, view.lat0, view.z0, view.lon1, view.lat1, view.z1, fs_p, fs_fr)
    else:
        fs_p = None

    shared_x0 = None
    shared_x1 = None
    need_prop_names = (item._log_properties
                       if (item._has_logged_hold or (has_sampled and (v_parts or s_parts)))
                       else ())
    if need_prop_names:
        need_start = np.zeros(n_particles, dtype=bool)
        need_end = np.zeros(n_particles, dtype=bool)
        if item._has_logged_hold:
            if new_slots.size:
                ns_p = item._p_particle[new_slots]
                ns_fr = item._p_frac[new_slots]
                need_start[ns_p[ns_fr < 1.0]] = True
                need_end[ns_p[ns_fr > 0.0]] = True
            if im_p is not None:
                logged_im = item._hold_log[im_h]
                if logged_im.any():
                    lp = im_p[logged_im]
                    lfr = im_fr[logged_im]
                    need_start[lp[lfr < 1.0]] = True
                    need_end[lp[lfr > 0.0]] = True
        if has_sampled:
            for vp_c, vfr_c in zip(v_parts, v_fracs):
                need_start[vp_c[vfr_c < 1.0]] = True
                need_end[vp_c[vfr_c > 0.0]] = True
            for sp_c, sfr_c in zip(s_parts, s_fracs):
                need_start[sp_c[sfr_c == 0.0]] = True
                need_end[sp_c[sfr_c == 1.0]] = True
        has_ns = bool(need_start.any())
        has_ne = bool(need_end.any())
        if has_ns or has_ne:
            empty_nan = (None if (has_ns and has_ne)
                         else np.full(n_particles, np.nan, dtype=np.float64))
            shared_x0 = {}
            shared_x1 = {}
            for name in need_prop_names:
                shared_x0[name] = view.sample(name, "start", need_start) if has_ns else empty_nan
                shared_x1[name] = view.sample(name, "end", need_end) if has_ne else empty_nan
            if item._has_logged_hold and new_slots.size:
                ns_p = item._p_particle[new_slots]
                ns_fr = item._p_frac[new_slots]
                for ip, name in enumerate(item._hold_props):
                    item._p_props[new_slots, ip] = _event_property(
                        shared_x0[name][ns_p], shared_x1[name][ns_p], ns_fr)

    if has_sampled and (v_parts or s_parts):
        item._flush_stream_batches(
            view, g, list(zip(v_parts, v_fields, v_vals, v_fracs, v_dirs, v_ords)),
            list(zip(s_parts, s_fields, s_fracs, s_kinds, s_reasons, s_fvals)),
            shared_x0, shared_x1)

    if im_p is not None:
        im_g = np.full(im_p.size, g, dtype=np.int64)
        item._bin_events("count", im_p, im_f, im_l, im_h, im_d, im_g, im_fr,
                         im_lon, im_lat, im_z)
        if item._has_logged_hold:
            im_props = None
            if n_hp:
                im_props = np.empty((im_p.size, n_hp), dtype=np.float64)
                if shared_x0 is not None:
                    for ip, name in enumerate(item._hold_props):
                        im_props[:, ip] = _event_property(
                            shared_x0[name][im_p], shared_x1[name][im_p], im_fr)
                else:
                    im_props.fill(np.nan)
            item._emit_hold_rows(
                im_p, im_f, im_l, im_h, im_g, im_fr, im_o, im_d,
                np.full(im_p.size, HOLD_KIND_CONFIRMED, dtype=np.int8),
                im_g, im_fr, im_lon, im_lat, im_z, im_props)

    if fs_p is not None:
        fs_g = np.full(fs_p.size, g, dtype=np.int64)
        item._bin_events("from_start", fs_p, fs_f, fs_l, fs_h, fs_d, fs_g, fs_fr,
                         fs_lon, fs_lat, fs_z)

    if dec_chunks:
        dp = np.concatenate([c[0] for c in dec_chunks])
        df = np.concatenate([c[1] for c in dec_chunks])
        dl = np.concatenate([c[2] for c in dec_chunks])
        dh = np.concatenate([c[3] for c in dec_chunks])
        dd = np.concatenate([c[4] for c in dec_chunks])
        dg = np.concatenate([c[5] for c in dec_chunks])
        dfr = np.concatenate([c[6] for c in dec_chunks])
        do = np.concatenate([c[7] for c in dec_chunks])
        dlon = np.concatenate([c[8] for c in dec_chunks])
        dlat = np.concatenate([c[9] for c in dec_chunks])
        dz = np.concatenate([c[10] for c in dec_chunks])
        dprops = np.concatenate([c[11] for c in dec_chunks], axis=0) if n_hp else None
        dat_fr = np.concatenate([c[12] for c in dec_chunks])
        dconf = np.concatenate([c[13] for c in dec_chunks])
        if dconf.any():
            item._bin_events("count", dp[dconf], df[dconf], dl[dconf], dh[dconf],
                             dd[dconf], dg[dconf], dfr[dconf], dlon[dconf],
                             dlat[dconf], dz[dconf])
            if item._has_logged_hold:
                n_c = int(dconf.sum())
                item._emit_hold_rows(
                    dp[dconf], df[dconf], dl[dconf], dh[dconf], dg[dconf], dfr[dconf],
                    do[dconf], dd[dconf],
                    np.full(n_c, HOLD_KIND_CONFIRMED, dtype=np.int8),
                    np.full(n_c, g, dtype=np.int64), dat_fr[dconf],
                    dlon[dconf], dlat[dconf], dz[dconf],
                    dprops[dconf] if dprops is not None else None)
        dfail = ~dconf
        if dfail.any():
            item._bin_events("failed", dp[dfail], df[dfail], dl[dfail], dh[dfail],
                             dd[dfail], dg[dfail], dfr[dfail], dlon[dfail],
                             dlat[dfail], dz[dfail])

    if item._pending_cap > 0:
        n_live = item._pending_cap - int(item._pool_meta[0])
        if n_live > 0:
            sp_p = np.empty(n_live, dtype=np.int64)
            sp_f = np.empty(n_live, dtype=np.int16)
            sp_l = np.empty(n_live, dtype=np.int16)
            sp_h = np.empty(n_live, dtype=np.int8)
            sp_d = np.empty(n_live, dtype=np.int8)
            sp_g = np.empty(n_live, dtype=np.int64)
            sp_fr = np.empty(n_live, dtype=np.float64)
            sp_o = np.empty(n_live, dtype=np.int32)
            sp_lon = np.empty(n_live, dtype=np.float64)
            sp_lat = np.empty(n_live, dtype=np.float64)
            sp_z = np.empty(n_live, dtype=np.float64)
            sp_props = np.empty((n_live, n_hp), dtype=np.float64)
            n_sc = int(_ref_scan_pending_end(
                g + 1, item._hold_T_steps,
                item._p_particle, item._p_field, item._p_level, item._p_hold,
                item._p_direction, item._p_g, item._p_frac, item._p_ordinal,
                item._p_lon, item._p_lat, item._p_z, item._p_props,
                item._head, item._nxt, item._free_stack, item._pool_meta,
                sp_p, sp_f, sp_l, sp_h, sp_d, sp_g, sp_fr, sp_o,
                sp_lon, sp_lat, sp_z, sp_props,
            ))
            if n_sc > 0:
                item._bin_events("count", sp_p[:n_sc], sp_f[:n_sc], sp_l[:n_sc],
                                 sp_h[:n_sc], sp_d[:n_sc], sp_g[:n_sc], sp_fr[:n_sc],
                                 sp_lon[:n_sc], sp_lat[:n_sc], sp_z[:n_sc])
                if item._has_logged_hold:
                    item._emit_hold_rows(
                        sp_p[:n_sc], sp_f[:n_sc], sp_l[:n_sc], sp_h[:n_sc],
                        sp_g[:n_sc], sp_fr[:n_sc], sp_o[:n_sc], sp_d[:n_sc],
                        np.full(n_sc, HOLD_KIND_CONFIRMED, dtype=np.int8),
                        np.full(n_sc, g, dtype=np.int64),
                        np.full(n_sc, 1.0, dtype=np.float64),
                        sp_lon[:n_sc], sp_lat[:n_sc], sp_z[:n_sc],
                        sp_props[:n_sc] if n_hp else None)

    ended = is_beached | is_outside
    if ended.any():
        end_idx = np.flatnonzero(ended).astype(np.int64)
        end_cause = np.where(is_beached[end_idx], CAUSE_BEACHED, CAUSE_OUTSIDE).astype(np.int8)
        item._close_slots(end_idx, end_cause, -1, g + 1, 0.0, g, 1.0)
        item._band[ended, :] = -1
        item._band_lo[ended, :] = -1
        item._band_hi[ended, :] = -1
        item._done[ended, :, :] = 0

    if has_resusp:
        for e in range(n_entries):
            rb = resusp_b1[e]
            item._band[resusp_idx, e] = rb
            item._band_lo[resusp_idx, e] = rb
            item._band_hi[resusp_idx, e] = rb
            item._done[resusp_idx, e, :] = 0


def _ref_age_moments_update(item: AgeMoments, view: StepView) -> None:
    """Reference copy of serial ``AgeMoments.update``."""
    ctx = item._ctx
    arrs = item._arrays

    if item._displacement:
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
                    item._turns[pos] += np.int16(1)
                if neg.any():
                    item._turns[neg] -= np.int16(1)

    if item._velocity:
        rel_mask = (view.g == ctx.release_step) & (view.status0 == _ALIVE)
        if rel_mask.any():
            rel_sel = np.flatnonzero(rel_mask)
            xu0 = view.sample("u", "start", rel_mask)[rel_sel]
            xv0 = view.sample("v", "start", rel_mask)[rel_sel]
            (iu0, fin_u0, bey_u0, raw_u0,
             iv0, fin_v0, bey_v0, raw_v0) = item._vel_integers(
                xu0, xv0, view, rel_sel, at_start=True)
            if ctx.beyond_max == "refuse":
                if bey_u0.any():
                    item._refuse_beyond(item._u_qname, raw_u0, bey_u0, rel_sel, view.g)
                if bey_v0.any():
                    item._refuse_beyond(item._v_qname, raw_v0, bey_v0, rel_sel, view.g)
            item._u_release[rel_sel] = np.where(
                ~fin_u0, np.int32(RELEASE_INVALID),
                np.where(bey_u0, np.int32(RELEASE_BEYOND), iu0.astype(np.int32)),
            )
            item._v_release[rel_sel] = np.where(
                ~fin_v0, np.int32(RELEASE_INVALID),
                np.where(bey_v0, np.int32(RELEASE_BEYOND), iv0.astype(np.int32)),
            )

    steps = item._steps
    n = (view.g + 1) - ctx.release_step
    k = np.searchsorted(steps, n)
    np.minimum(k, steps.size - 1, out=k)
    sel = np.flatnonzero(steps[k] == n)
    if sel.size == 0:
        return
    k = k[sel].astype(np.int64)
    q = ctx.weight_q[sel] if item._weighted else None

    coh = None
    if item._by_cohort:
        coh = ctx.cohort[sel].astype(np.int64)
        none_c = coh < 0
        if none_c.any():
            _ref_scatter_add(arrs["no_cohort"], k[none_c])
            if q is not None:
                _ref_scatter_add(arrs["no_cohort_weight"], k[none_c], q[none_c])
            keep = ~none_c
            sel, k, coh = sel[keep], k[keep], coh[keep]
            if q is not None:
                q = q[keep]
            if sel.size == 0:
                return

    fi = None
    if item._by_field_index:
        fi = item._k0[sel].astype(np.int64)
        none_f = fi < 0
        if none_f.any():
            _ref_scatter_add(arrs["no_field"], k[none_f])
            if q is not None:
                _ref_scatter_add(arrs["no_field_weight"], k[none_f], q[none_f])
            keep = ~none_f
            sel, k, fi = sel[keep], k[keep], fi[keep]
            if coh is not None:
                coh = coh[keep]
            if q is not None:
                q = q[keep]
            if sel.size == 0:
                return

    grp = ctx.group[sel].astype(np.int64) if item._by_group else None
    cls = ctx.hash_class[sel].astype(np.int64) if item._by_class else None
    s1 = view.status1[sel]
    alive = s1 == _ALIVE
    if not alive.all():
        not_alive = ~alive
        end = np.full(sel.size, -1, dtype=np.int64)
        end[not_alive & (s1 == _BEACHED)] = 0
        end[not_alive & (s1 == _OUTSIDE)] = 1
        hit = end >= 0
        if hit.any():
            es = item._estride
            eidx = k[hit] * es["moment_age"] + end[hit] * es["end_state"]
            if coh is not None:
                eidx = eidx + coh[hit] * es["cohort"]
            if fi is not None:
                eidx = eidx + fi[hit] * es["field_index"]
            if grp is not None:
                eidx = eidx + grp[hit] * es["group"]
            if cls is not None:
                eidx = eidx + cls[hit] * es["class"]
            _ref_scatter_add(arrs["ended"], eidx)
            if q is not None:
                _ref_scatter_add(arrs["ended_weight"], eidx, q[hit])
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

    bs = item._stride
    bidx = k * bs["moment_age"]
    if coh is not None:
        bidx = bidx + coh * bs["cohort"]
    if fi is not None:
        bidx = bidx + fi * bs["field_index"]
    if grp is not None:
        bidx = bidx + grp * bs["group"]
    if cls is not None:
        bidx = bidx + cls * bs["class"]

    Q = ctx.quantities
    lon1 = view.lon1[sel]
    lat1 = view.lat1[sel]

    disp_data = None
    if item._displacement:
        lon_r = ctx.release_lon[sel]
        lat_r = ctx.release_lat[sel]
        turns_f = item._turns[sel].astype(np.float64)
        dx = ((lon1 + 360.0 * turns_f) - lon_r) * item._coslat[sel] * METERS_PER_DEG_LAT
        dy = (lat1 - lat_r) * METERS_PER_DEG_LAT
        ix, fin_x, bey_x = integer_samples(dx, Q["dx"])
        iy, fin_y, bey_y = integer_samples(dy, Q["dy"])
        if ctx.beyond_max == "refuse":
            if bey_x.any():
                item._refuse_beyond("dx", dx, bey_x, sel, view.g)
            if bey_y.any():
                item._refuse_beyond("dy", dy, bey_y, sel, view.g)
        disp_data = (ix, iy, fin_x & fin_y, bey_x | bey_y)

    field_data = None
    if item._across is not None:
        k0_s = item._k0[sel]
        c = np.full(sel.size, np.nan, dtype=np.float64)
        uniq_e = [int(e) for e in np.unique(k0_s) if e >= 0]
        for e in uniq_e:
            m = k0_s == e
            c[m] = item._across.at(e, lon1[m], lat1[m]) - item._c_r[sel[m]]
        ic, fin_c, bey_c = integer_samples(c, Q[item._across_name])
        if ctx.beyond_max == "refuse" and bey_c.any():
            item._refuse_beyond(item._across_name, c, bey_c, sel, view.g)
        if item._along is not None:
            a = np.full(sel.size, np.nan, dtype=np.float64)
            for e in uniq_e:
                m = k0_s == e
                a[m] = item._along.at(e, lon1[m], lat1[m]) - item._a_r[sel[m]]
            ia, fin_a, bey_a = integer_samples(a, Q[item._along_name])
            if ctx.beyond_max == "refuse" and bey_a.any():
                item._refuse_beyond(item._along_name, a, bey_a, sel, view.g)
            field_data = (ic, ia, fin_c & fin_a, bey_c | bey_a)
        else:
            field_data = (ic, None, fin_c, bey_c)

    vel_data = None
    if item._velocity:
        end_mask = np.zeros(ctx.n_particles, dtype=bool)
        end_mask[sel] = True
        xut = view.sample("u", "end", end_mask)[sel]
        xvt = view.sample("v", "end", end_mask)[sel]
        (i_ut, fin_ut, bey_ut, raw_ut,
         i_vt, fin_vt, bey_vt, raw_vt) = item._vel_integers(
            xut, xvt, view, sel, at_start=False)
        if ctx.beyond_max == "refuse":
            if bey_ut.any():
                item._refuse_beyond(item._u_qname, raw_ut, bey_ut, sel, view.g)
            if bey_vt.any():
                item._refuse_beyond(item._v_qname, raw_vt, bey_vt, sel, view.g)
        ur_raw = item._u_release[sel]
        vr_raw = item._v_release[sel]
        fin_ur = ur_raw != RELEASE_INVALID
        fin_vr = vr_raw != RELEASE_INVALID
        bey_ur = ur_raw == RELEASE_BEYOND
        bey_vr = vr_raw == RELEASE_BEYOND
        i_ur = np.where(fin_ur & ~bey_ur, ur_raw, 0).astype(np.int64)
        i_vr = np.where(fin_vr & ~bey_vr, vr_raw, 0).astype(np.int64)
        vel_data = (i_ur, i_ut, i_vr, i_vt,
                    fin_ur & fin_vr & fin_ut & fin_vt,
                    bey_ur | bey_vr | bey_ut | bey_vt)

    if disp_data is not None:
        ix, iy, all_fin, any_bey = disp_data
        valid = all_fin & ~any_bey
        invalid = ~all_fin
        beyond = all_fin & any_bey
        if valid.any():
            bv = bidx[valid]
            vx, vy = ix[valid], iy[valid]
            vx2, vy2, vxy = vx * vx, vy * vy, vx * vy
            _ref_scatter_add(arrs["n_disp"], bv)
            _ref_scatter_add(arrs["sum_dx"], bv, vx)
            _ref_scatter_add(arrs["sum_dy"], bv, vy)
            _ref_scatter_add(arrs["sum_dx__dx"], bv, vx2)
            _ref_scatter_add(arrs["sum_dy__dy"], bv, vy2)
            _ref_scatter_add(arrs["sum_dx__dy"], bv, vxy)
            if q is not None:
                qv = q[valid]
                _ref_scatter_add(arrs["n_disp_weight"], bv, qv)
                _ref_scatter_add(arrs["wsum_dx"], bv, qv * vx)
                _ref_scatter_add(arrs["wsum_dy"], bv, qv * vy)
                _ref_scatter_add(arrs["wsum_dx__dx"], bv, qv * vx2)
                _ref_scatter_add(arrs["wsum_dy__dy"], bv, qv * vy2)
                _ref_scatter_add(arrs["wsum_dx__dy"], bv, qv * vxy)
        if invalid.any():
            bi = bidx[invalid]
            _ref_scatter_add(arrs["invalid_disp"], bi)
            if q is not None:
                _ref_scatter_add(arrs["invalid_disp_weight"], bi, q[invalid])
        if beyond.any():
            bb = bidx[beyond]
            _ref_scatter_add(arrs["beyond_disp"], bb)
            if q is not None:
                _ref_scatter_add(arrs["beyond_disp_weight"], bb, q[beyond])

    if field_data is not None:
        ic, ia, all_fin, any_bey = field_data
        valid = all_fin & ~any_bey
        invalid = ~all_fin
        beyond = all_fin & any_bey
        if valid.any():
            bv = bidx[valid]
            vc = ic[valid]
            vc2 = vc * vc
            _ref_scatter_add(arrs["n_field"], bv)
            _ref_scatter_add(arrs["sum_c"], bv, vc)
            _ref_scatter_add(arrs["sum_c__c"], bv, vc2)
            if ia is not None:
                va = ia[valid]
                va2, vac = va * va, va * vc
                _ref_scatter_add(arrs["sum_a"], bv, va)
                _ref_scatter_add(arrs["sum_a__a"], bv, va2)
                _ref_scatter_add(arrs["sum_a__c"], bv, vac)
            if q is not None:
                qv = q[valid]
                _ref_scatter_add(arrs["n_field_weight"], bv, qv)
                _ref_scatter_add(arrs["wsum_c"], bv, qv * vc)
                _ref_scatter_add(arrs["wsum_c__c"], bv, qv * vc2)
                if ia is not None:
                    _ref_scatter_add(arrs["wsum_a"], bv, qv * va)
                    _ref_scatter_add(arrs["wsum_a__a"], bv, qv * va2)
                    _ref_scatter_add(arrs["wsum_a__c"], bv, qv * vac)
        if invalid.any():
            bi = bidx[invalid]
            _ref_scatter_add(arrs["invalid_field"], bi)
            if q is not None:
                _ref_scatter_add(arrs["invalid_field_weight"], bi, q[invalid])
        if beyond.any():
            bb = bidx[beyond]
            _ref_scatter_add(arrs["beyond_field"], bb)
            if q is not None:
                _ref_scatter_add(arrs["beyond_field_weight"], bb, q[beyond])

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
                ("sum_ur", vur), ("sum_ut", vut), ("sum_ur__ur", vur * vur),
                ("sum_ut__ut", vut * vut), ("sum_ur__ut", vur * vut),
                ("sum_vr", vvr), ("sum_vt", vvt), ("sum_vr__vr", vvr * vvr),
                ("sum_vt__vt", vvt * vvt), ("sum_vr__vt", vvr * vvt),
                ("sum_ur__vt", vur * vvt), ("sum_vr__ut", vvr * vut),
            )
            _ref_scatter_add(arrs["n_vel"], bv)
            for sname, sval in vel_terms:
                _ref_scatter_add(arrs[sname], bv, sval)
            if q is not None:
                qv = q[valid]
                _ref_scatter_add(arrs["n_vel_weight"], bv, qv)
                for sname, sval in vel_terms:
                    _ref_scatter_add(arrs[f"w{sname}"], bv, qv * sval)
        if invalid.any():
            bi = bidx[invalid]
            _ref_scatter_add(arrs["invalid_vel"], bi)
            if q is not None:
                _ref_scatter_add(arrs["invalid_vel_weight"], bi, q[invalid])
        if beyond.any():
            bb = bidx[beyond]
            _ref_scatter_add(arrs["beyond_vel"], bb)
            if q is not None:
                _ref_scatter_add(arrs["beyond_vel_weight"], bb, q[beyond])

    if item._davis:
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
                ("sum_ut__dx", vut * vx), ("sum_ut__dy", vut * vy),
                ("sum_vt__dx", vvt * vx), ("sum_vt__dy", vvt * vy),
                ("sum_ur__dx", vur * vx), ("sum_ur__dy", vur * vy),
                ("sum_vr__dx", vvr * vx), ("sum_vr__dy", vvr * vy),
                ("sum_davis_ut", vut), ("sum_davis_vt", vvt),
                ("sum_davis_ur", vur), ("sum_davis_vr", vvr),
                ("sum_davis_dx", vx), ("sum_davis_dy", vy),
            )
            _ref_scatter_add(arrs["n_davis"], bv)
            for sname, sval in davis_terms:
                _ref_scatter_add(arrs[sname], bv, sval)
            if q is not None:
                qv = q[valid]
                _ref_scatter_add(arrs["n_davis_weight"], bv, qv)
                for sname, sval in davis_terms:
                    _ref_scatter_add(arrs[f"w{sname}"], bv, qv * sval)
        if invalid.any():
            bi = bidx[invalid]
            _ref_scatter_add(arrs["invalid_davis"], bi)
            if q is not None:
                _ref_scatter_add(arrs["invalid_davis_weight"], bi, q[invalid])
        if beyond.any():
            bb = bidx[beyond]
            _ref_scatter_add(arrs["beyond_davis"], bb)
            if q is not None:
                _ref_scatter_add(arrs["beyond_davis_weight"], bb, q[beyond])


def _ref_regions_step_events(
    status0: np.ndarray, status1: np.ndarray, lab0: np.ndarray, lab1: np.ndarray,
    src0: np.ndarray, is_release: np.ndarray, n_labels: int, n_src: int,
) -> Dict[str, np.ndarray]:
    """Reference copy of serial ``regions.step_events``."""
    s0 = np.asarray(status0)
    s1 = np.asarray(status1)
    a0 = np.asarray(lab0, dtype=np.int32)
    a1 = np.asarray(lab1, dtype=np.int32)
    if a0.ndim == 1:
        a0 = a0[None, :]
    if a1.ndim == 1:
        a1 = a1[None, :]
    sr0 = np.asarray(src0, dtype=np.int32)
    rel = np.asarray(is_release, dtype=bool)
    nl = int(n_labels)
    ns = int(n_src)
    if s0.size == 0 or a0.shape[0] == 0:
        return _empty_events()
    alive0 = s0 == _ALIVE
    alive1 = s1 == _ALIVE
    L0 = np.where(alive0[None, :], a0, -1)
    L1 = np.where(alive1[None, :], a1, -1)
    m_rel = rel[None, :] & (L0 >= 0)
    m_exit = (L0 >= 0) & (L1 != L0)
    m_ent = (L1 >= 0) & (L1 != L0)
    any_p = np.any(m_rel | m_exit | m_ent, axis=0)
    if not any_p.any():
        return _empty_events()
    ps = np.flatnonzero(any_p)
    mask = np.stack([m_rel[:, ps].T, m_exit[:, ps].T, m_ent[:, ps].T], axis=2)
    ai, li, si = np.nonzero(mask)
    particle = ps[ai].astype(np.int64)
    layer = li.astype(np.int16)
    lab_ev = np.where(si == 2, L1[li, particle], L0[li, particle]).astype(np.int32)
    region = (li.astype(np.int32) * np.int32(nl) + lab_ev).astype(np.int32)
    frac = np.where(si == 0, 0.0, 1.0).astype(np.float64)
    kind = np.where(si == 1, KIND_EXIT, KIND_ENTRY).astype(np.int8)
    s0_ev = s0[particle]
    s1_ev = s1[particle]
    src_ev = sr0[particle]
    exit_code = np.where(s1_ev == _ALIVE, REG_CAUSE_LEFT,
                         np.where(s1_ev == _BEACHED, REG_CAUSE_BEACHED, REG_CAUSE_OUTSIDE))
    ent_code = np.where(s0_ev == _BEACHED, ns + 2,
                        np.where(src_ev >= 0, src_ev, ns))
    code = np.where(si == 0, ns + 1, np.where(si == 1, exit_code, ent_code)).astype(np.int32)
    ordinal = _rank_within_particle(particle)
    return {
        "particle": particle, "layer": layer, "region": region, "frac": frac,
        "kind": kind, "code": code, "ordinal": ordinal,
    }


def _ref_regions_update(item: Regions, view: StepView) -> None:
    """Reference copy of serial ``Regions.update``."""
    ctx = item._ctx
    lab0 = view.label0(item._labels_name)
    lab1 = view.label(item._labels_name)
    src0 = view.label0(item._source_labels_name)[item._source_layer]
    g = view.g
    is_release = g == ctx.release_step
    ev = _ref_regions_step_events(view.status0, view.status1, lab0, lab1, src0, is_release,
                                  item._n_labels, item._n_src)
    p = ev["particle"]
    n = int(p.size)
    if n > 0:
        layer = ev["layer"]
        region = ev["region"]
        frac = ev["frac"]
        kind = ev["kind"]
        code = ev["code"]
        is_entry = kind == KIND_ENTRY
        is_rel_entry = is_entry & (frac == 0.0)
        is_exit = kind == KIND_EXIT
        is_end_entry = is_entry & (frac == 1.0)
        if is_rel_entry.any():
            item._apply_entries(
                g, p[is_rel_entry], layer[is_rel_entry],
                region[is_rel_entry], code[is_rel_entry], 0.0)
        if is_exit.any():
            item._apply_exits(
                g, p[is_exit], layer[is_exit], region[is_exit], code[is_exit])
        if is_end_entry.any():
            item._apply_entries(
                g, p[is_end_entry], layer[is_end_entry],
                region[is_end_entry], code[is_end_entry], 1.0)
        if item._log:
            at_start = frac == 0.0
            lon = np.where(at_start, view.lon0[p], view.lon1[p]).astype(np.float64)
            lat = np.where(at_start, view.lat0[p], view.lat1[p]).astype(np.float64)
            z = np.where(at_start, view.z0[p], view.z1[p]).astype(np.float64)
            row: Dict[str, np.ndarray] = {
                "particle": p + np.int64(ctx.particle_offset),
                "layer": layer, "region": region,
                "g": np.full(n, g, dtype=np.int64), "frac": frac,
                "ordinal": ev["ordinal"], "kind": kind, "code": code,
                "lon": lon, "lat": lat, "z": z,
            }
            if item._log_properties:
                n_particles = view.status0.shape[0]
                need_start = np.zeros(n_particles, dtype=bool)
                need_end = np.zeros(n_particles, dtype=bool)
                if at_start.any():
                    need_start[p[at_start]] = True
                at_end = ~at_start
                if at_end.any():
                    need_end[p[at_end]] = True
                has_start = bool(need_start.any())
                has_end = bool(need_end.any())
                empty_nan = np.full(n_particles, np.nan, dtype=np.float64)
                for prop_name in item._log_properties:
                    x0 = view.sample(prop_name, "start", need_start) if has_start else empty_nan
                    x1 = view.sample(prop_name, "end", need_end) if has_end else empty_nan
                    row[f"prop_{prop_name}"] = np.where(at_start, x0[p], x1[p])
            item._rows.append(row)
    if item._per_particle:
        alive1 = view.status1 == _ALIVE
        if alive1.any():
            steps_in = item._table["steps_inside"]
            nl = np.int32(item._n_labels)
            for lay in range(item._n_layers):
                l1 = lab1[lay]
                in_reg = alive1 & (l1 >= 0)
                if in_reg.any():
                    ps = np.flatnonzero(in_reg)
                    reg = np.int32(lay) * nl + l1[ps]
                    steps_in[ps, reg] += 1


# ---------------------------------------------------------------------------
# 1. base.scatter_add
# ---------------------------------------------------------------------------

def test_scatter_add_parallel_partials_and_stripes_match_add_at():
    """Both small-target (partials) and large-target (stripes) scatter paths match ``np.add.at``."""
    threshold = base_mod.SCATTER_PARTIAL_MAX_BINS
    assert isinstance(threshold, int) and threshold > 0
    rng = np.random.default_rng(101)

    small_bins = min(257, threshold)
    large_bins = threshold + 4099
    n_items = 12000

    # Construct dense, sparse, and stripe-boundary cases for both target sizes.
    cases = []
    for n_bins in (small_bins, large_bins):
        # Dense random bins with negative skips
        dense = rng.integers(-5, n_bins, size=n_items, dtype=np.int64)
        # Ensure bin 0, last bin, and stripe boundary bins for T=2,3,4,8 are hit
        boundary_pts = [0, n_bins - 1]
        for n_s in (2, 3, 4, 8):
            for s in range(1, n_s):
                b = (s * n_bins) // n_s
                boundary_pts.extend([max(0, b - 1), b, min(n_bins - 1, b + 1)])
        dense[:len(boundary_pts)] = np.array(boundary_pts, dtype=np.int64)
        # Sparse: mostly -1 and a few clustered bins
        sparse = np.full(n_items, -1, dtype=np.int64)
        hot = rng.choice(n_items, size=n_items // 4, replace=False)
        sparse[hot] = rng.choice(
            np.array(sorted(set(boundary_pts + [17, n_bins // 2])), dtype=np.int64),
            size=hot.size,
        )
        w = rng.integers(-5000, 5000, size=n_items, dtype=np.int64)
        cases.append((n_bins, dense, w))
        cases.append((n_bins, sparse, w))

    for n_threads in _thread_counts():
        def _run():
            for n_bins, idx, w in cases:
                init = rng.integers(-10, 10, size=n_bins, dtype=np.int64)
                # Unweighted
                got = init.copy()
                ref = init.copy()
                base_mod.scatter_add(got, idx)
                _ref_scatter_add(ref, idx)
                assert np.array_equal(got, ref), (n_threads, n_bins, "unweighted")
                # Weighted
                got_w = init.copy()
                ref_w = init.copy()
                base_mod.scatter_add(got_w, idx, w)
                _ref_scatter_add(ref_w, idx, w)
                assert np.array_equal(got_w, ref_w), (n_threads, n_bins, "weighted")
        _with_threads(n_threads, _run)


def test_scatter_add_out_of_range_preserves_prefix_both_forms():
    """Out-of-range indices raise IndexError after adding only the valid prefix."""
    threshold = base_mod.SCATTER_PARTIAL_MAX_BINS
    for n_bins in (64, threshold + 513):
        n_items = 6000
        idx = np.arange(n_items, dtype=np.int64) % n_bins
        bad_pos = 3210
        idx[bad_pos] = n_bins
        w = np.arange(1, n_items + 1, dtype=np.int64)
        for n_threads in _thread_counts():
            def _run():
                acc = np.zeros(n_bins, dtype=np.int64)
                ref = np.zeros(n_bins, dtype=np.int64)
                _ref_scatter_add(ref, idx[:bad_pos])
                with pytest.raises(IndexError, match=f"index {n_bins} at position {bad_pos}"):
                    base_mod.scatter_add(acc, idx)
                assert np.array_equal(acc, ref)

                acc_w = np.zeros(n_bins, dtype=np.int64)
                ref_w = np.zeros(n_bins, dtype=np.int64)
                _ref_scatter_add(ref_w, idx[:bad_pos], w[:bad_pos])
                with pytest.raises(IndexError, match=f"index {n_bins} at position {bad_pos}"):
                    base_mod.scatter_add(acc_w, idx, w)
                assert np.array_equal(acc_w, ref_w)
            _with_threads(n_threads, _run)


# ---------------------------------------------------------------------------
# 2. Sums
# ---------------------------------------------------------------------------

def _sums_synthetic_setup(
    *, n_particles: int = 4096, large_bins: bool = False,
    weighted: bool = False, labelled: bool = False,
    beyond_max: str = "count", seed: int = 202,
):
    rng = np.random.default_rng(seed)
    clock = StatsClock(t_g0=0.0, dt=3600.0, direction=1, calendar=None)
    if large_bins:
        # 360 * 60 = 21600 cells * 4 depth * 2 windows = 172,800 bins (> SCATTER_PARTIAL_MAX_BINS)
        grid = build_grid(GridSpec("g", "lonlat", lon=(-180.0, 180.0, 1.0),
                                   lat=(-60.0, 60.0, 2.0)))
    else:
        grid = build_grid(GridSpec("g", "lonlat", lon=(-180.0, 180.0, 30.0),
                                   lat=(-60.0, 60.0, 30.0)))
    dbins = DepthBins("d", (0.0, 50.0, 200.0, 1000.0, 5000.0))
    abins = AgeBins(0.25, 1.0, "a")
    wspec = WindowSpec("w", every_days=2.0 / 24.0)
    win = clock_mod.resolve_windows(wspec, clock, 0, 4)

    n_cells = int(grid.n_cells)
    n_layers_ref = int(dbins.n)
    iu_ref = rng.integers(-500, 500, size=(n_layers_ref, n_cells), dtype=np.int32)
    iv_ref = rng.integers(-500, 500, size=(n_layers_ref, n_cells), dtype=np.int32)
    # Sprinkle REFERENCE_INVALID cells
    iu_ref[:, ::13] = REFERENCE_INVALID
    iv_ref[1::2, ::17] = REFERENCE_INVALID
    ref = ReferenceInput("mean_uv", "g", "d", iu_ref, iv_ref)

    lab_data = rng.integers(-1, 5, size=(2, n_cells), dtype=np.int32)
    labels = Labels("reg", "g", lab_data, names=("r0", "r1", "r2", "r3", "r4"))

    groups_meta = {"values": np.array([10, 20, 30], dtype=np.int32)}
    inputs = ResolvedInputs(
        grids={"g": grid},
        labels={"reg": labels},
        depth_bins={"d": dbins},
        age_bins={"a": abins},
        window_specs={"w": wspec},
        line_sets={},
        provenance={},
        nbytes=0,
        references={"mean_uv": ref},
        groups=groups_meta,
        n_classes=4,
    )

    quantities = {
        "u": Quantity("u", "m s-1", 1e-3, 6.0, 6000),
        "v": Quantity("v", "m s-1", 1e-3, 6.0, 6000),
        "u_eddy": Quantity("u_eddy", "m s-1", 1e-3, 12.0, 12000),
        "v_eddy": Quantity("v_eddy", "m s-1", 1e-3, 12.0, 12000),
        "thetao": Quantity("thetao", "degC", 1e-2, 40.0, 4000),
        "so": Quantity("so", "psu", 1e-2, 45.0, 4500),
        "z": Quantity("z", "m", 2.0, 12000.0, 6000),
        "age": Quantity("age", "steps", 1.0, 100.0, 100),
    }

    rel_step = rng.integers(0, 2, size=n_particles, dtype=np.int64)
    cohort = rng.integers(-1, 3, size=n_particles, dtype=np.int32)
    group = rng.integers(0, 3, size=n_particles, dtype=np.int32)
    hash_class = rng.integers(0, 4, size=n_particles, dtype=np.uint8)
    weight_q = rng.integers(1, 50, size=n_particles, dtype=np.int64) if weighted else None
    cohort_table = {"release_step": np.array([0, 1, 2], dtype=np.int64)}

    ctx = RunContext(
        clock=clock, n_particles=n_particles, particle_offset=100,
        start_step=0, n_steps=4, planned_steps=4, three_d=True, track_reason=True,
        release_step=rel_step, cohort=cohort, cohort_table=cohort_table,
        windows={"w": win}, inputs=inputs, weight_q=weight_q,
        quantities=quantities, beyond_max=beyond_max, variable_units={},
        group=group, hash_class=hash_class,
    )

    if labelled:
        spec = ItemSpec(
            name="s_lab", type="sums",
            by=("label", "cohort", "group", "class"),
            labels="reg",
            options={
                "quantities": ("u_eddy", "v_eddy", "thetao", "age"),
                "products": (("u_eddy", "u_eddy"), ("u_eddy", "v_eddy"), ("thetao", "age")),
                "reference": "mean_uv",
                "weighted": weighted,
            },
        )
    elif large_bins:
        spec = ItemSpec(
            name="s_cell", type="sums",
            by=("class", "cell", "depth", "window"),
            grid="g", depth_bins="d", window="w",
            options={
                "quantities": ("u", "v", "thetao", "so", "u_eddy", "v_eddy"),
                "products": (("u_eddy", "u_eddy"), ("v_eddy", "v_eddy"),
                             ("u_eddy", "v_eddy"), ("thetao", "so")),
                "reference": "mean_uv",
                "weighted": weighted,
            },
        )
    else:
        spec = ItemSpec(
            name="s_cell", type="sums",
            by=("class", "cell", "depth", "window", "cohort", "age", "group"),
            grid="g", depth_bins="d", window="w", age_bins="a",
            options={
                "quantities": ("u", "v", "thetao", "so", "u_eddy", "v_eddy"),
                "products": (("u_eddy", "u_eddy"), ("v_eddy", "v_eddy"),
                             ("u_eddy", "v_eddy"), ("thetao", "so")),
                "reference": "mean_uv",
                "weighted": weighted,
            },
        )

    lon0 = rng.uniform(-180.0, 180.0, n_particles)
    lat0 = rng.uniform(-65.0, 65.0, n_particles)
    z0 = rng.uniform(-5.0, 5200.0, n_particles)
    lon1 = rng.uniform(-180.0, 180.0, n_particles)
    lat1 = rng.uniform(-65.0, 65.0, n_particles)
    z1 = rng.uniform(-5.0, 5200.0, n_particles)
    status0 = np.full(n_particles, _ALIVE, dtype=np.int8)
    status1 = rng.choice([_ALIVE, _ALIVE, _ALIVE, _BEACHED, _OUTSIDE], size=n_particles).astype(np.int8)

    u = rng.uniform(-2.0, 2.0, n_particles)
    v = rng.uniform(-2.0, 2.0, n_particles)
    thetao = rng.uniform(-2.0, 35.0, n_particles)
    so = rng.uniform(25.0, 40.0, n_particles)
    # Inject exact half-to-even ties, fractional values, NaN, inf, and beyond-bound values
    u[:8] = np.array([0.0005, 0.0015, -0.0005, -0.0015, 1.0004, np.nan, np.inf, 9.5])
    v[:8] = np.array([0.0025, -0.0025, 0.0035, -0.0035, -1.0004, 0.2, -np.inf, -9.5])
    thetao[10:15] = np.array([np.nan, 45.0, 1.004, 1.005, 1.015])
    so[15:18] = np.array([np.nan, 50.0, 35.004])

    prev = _make_state(lon0, lat0, z0, status0)
    state = _make_state(lon1, lat1, z1, status1)
    sampler = _MockSampler(
        {"u": u, "v": v, "thetao": thetao, "so": so},
        {"u": u, "v": v, "thetao": thetao, "so": so},
    )
    view = StepView(1, ctx, prev, state, lon0, lat0, lon1, lat1, sampler=sampler)
    return spec, inputs, ctx, view


def test_sums_parallel_matches_reference():
    """Fused parallel ``Sums.update`` matches the serial reference bit for bit."""
    assert hasattr(sums_mod, "_sums_prepare_kernel")
    assert hasattr(sums_mod, "_sums_scatter_striped_kernel")
    assert hasattr(sums_mod, "_sums_scatter_partials_kernel")

    configs = [
        dict(large_bins=True, weighted=False, labelled=False, seed=201),
        dict(large_bins=True, weighted=True, labelled=False, seed=202),
        dict(large_bins=False, weighted=True, labelled=True, seed=203),
        dict(large_bins=False, weighted=False, labelled=True, seed=204),
        dict(large_bins=False, weighted=False, labelled=False, seed=205),
    ]
    for cfg in configs:
        spec, inputs, ctx, view = _sums_synthetic_setup(**cfg)
        ref_item = Sums(spec, inputs)
        ref_item.start(ctx, None)
        _ref_sums_update(ref_item, view)
        ref_out = ref_item.commit()

        for n_threads in _thread_counts():
            def _run():
                item = Sums(spec, inputs)
                item.start(ctx, None)
                item.update(view)
                got_out = item.commit()
                assert set(got_out) == set(ref_out)
                for name in ref_out:
                    assert np.array_equal(got_out[name].data, ref_out[name].data), (
                        cfg, n_threads, name)
            _with_threads(n_threads, _run)


def test_sums_product_uses_integer_samples_not_floats():
    """Product terms use exact int64 ``I(a) * I(b)``, not float64 products or raw-value rounding."""
    assert hasattr(sums_mod, "_sums_prepare_kernel")
    clock = StatsClock(t_g0=0.0, dt=3600.0, direction=1, calendar=None)
    grid = build_grid(GridSpec("g", "lonlat", lon=(-180.0, 180.0, 180.0),
                               lat=(-90.0, 90.0, 90.0)))
    inputs = ResolvedInputs(grids={"g": grid}, labels={}, depth_bins={},
                            age_bins={}, window_specs={}, line_sets={},
                            provenance={}, nbytes=0)
    # Fractional rounding case + huge integer sample (2**27 + 1)^2 > 2**53 (odd, inexact in float64)
    big_int = (1 << 27) + 1
    q_big = Quantity("u", "m s-1", 1e-6, float(big_int + 10) * 1e-6, big_int + 10)
    q_frac = Quantity("thetao", "degC", 1e-2, 100.0, 10000)
    n_p = 4
    ctx = RunContext(
        clock=clock, n_particles=n_p, particle_offset=0,
        start_step=0, n_steps=1, planned_steps=1, three_d=False, track_reason=False,
        release_step=np.zeros(n_p, dtype=np.int64), cohort=None, cohort_table=None,
        windows={}, inputs=inputs,
        quantities={"u": q_big, "thetao": q_frac},
        beyond_max="count", variable_units={},
    )
    spec = ItemSpec(
        name="prod_exact", type="sums", by=("cell",), grid="g",
        options={
            "quantities": ("u", "thetao"),
            "products": (("u", "u"), ("thetao", "thetao")),
        },
    )
    lon = np.full(n_p, 10.0)
    lat = np.full(n_p, 10.0)
    z = np.zeros(n_p)
    st = _make_state(lon, lat, z, np.full(n_p, _ALIVE, dtype=np.int8))
    u_vals = np.array([big_int * 1e-6, -big_int * 1e-6, 1.0000004, 0.0], dtype=np.float64)
    th_vals = np.array([1.004, 2.004, -3.004, 0.004], dtype=np.float64)
    sampler = _MockSampler({"u": u_vals, "thetao": th_vals},
                           {"u": u_vals, "thetao": th_vals})
    view = StepView(0, ctx, st, st, lon, lat, lon, lat, sampler=sampler)

    ref_item = Sums(spec, inputs)
    ref_item.start(ctx, None)
    _ref_sums_update(ref_item, view)
    ref_out = ref_item.commit()

    # Verify exact int64 parity of (2**27 + 1)^2 (odd lower bit lost if computed in float64)
    expected_u2 = (big_int * big_int) * 2 + 1000000 * 1000000
    assert int(ref_out["sum_u__u"].data.sum()) == expected_u2
    # Verify fractional values: rint(1.004/0.01) = 100, 100^2 = 10000 (not rint(1.004^2 / 1e-4) = 10080)
    expected_th2 = 100 * 100 + 200 * 200 + (-300) * (-300) + 0
    assert int(ref_out["sum_thetao__thetao"].data.sum()) == expected_th2

    for n_threads in _thread_counts():
        def _run():
            item = Sums(spec, inputs)
            item.start(ctx, None)
            item.update(view)
            got = item.commit()
            for name in ref_out:
                assert np.array_equal(got[name].data, ref_out[name].data), (n_threads, name)
        _with_threads(n_threads, _run)


def test_sums_beyond_max_refuse_matches_reference():
    """``beyond_max: refuse`` reports the exact first quantity/particle and mutates nothing."""
    assert hasattr(sums_mod, "_sums_prepare_kernel")
    spec, inputs, ctx, view = _sums_synthetic_setup(
        n_particles=1024, large_bins=False, weighted=False, labelled=False,
        beyond_max="refuse", seed=205,
    )
    ref_item = Sums(spec, inputs)
    ref_item.start(ctx, None)
    with pytest.raises(ValueError) as ref_exc:
        _ref_sums_update(ref_item, view)

    for n_threads in _thread_counts():
        def _run():
            item = Sums(spec, inputs)
            item.start(ctx, None)
            with pytest.raises(ValueError) as got_exc:
                item.update(view)
            assert str(got_exc.value) == str(ref_exc.value)
            for da in item.commit().values():
                assert np.all(da.data == 0)
        _with_threads(n_threads, _run)


def _sums_10q_10prod_setup(
    *, large_bins: bool, weighted: bool, beyond_max: str = "count",
    refuse_extra_only: bool = False, seed: int = 210,
):
    rng = np.random.default_rng(seed)
    n_p = 3000
    clock = StatsClock(t_g0=0.0, dt=3600.0, direction=1, calendar=None)
    if large_bins:
        # 180 * 60 = 10800 cells * 2 depths * 2 windows = 43200 bins;
        # n_slots = 23 (unw) / 46 (w) -> n_bins * n_slots >> SCATTER_PARTIAL_MAX_BINS
        grid = build_grid(GridSpec("g", "lonlat", lon=(-180.0, 180.0, 2.0),
                                   lat=(-60.0, 60.0, 2.0)))
    else:
        # 6 * 2 = 12 cells * 2 depths * 2 windows = 48 bins;
        # n_slots = 46 -> 48 * 46 = 2208 <= SCATTER_PARTIAL_MAX_BINS (partials path)
        grid = build_grid(GridSpec("g", "lonlat", lon=(-180.0, 180.0, 60.0),
                                   lat=(-60.0, 60.0, 60.0)))
    dbins = DepthBins("d", (0.0, 200.0, 5000.0))
    wspec = WindowSpec("w", every_days=2.0 / 24.0)
    win = clock_mod.resolve_windows(wspec, clock, 0, 4)

    n_cells = int(grid.n_cells)
    iu_ref = rng.integers(-400, 400, size=(2, n_cells), dtype=np.int32)
    iv_ref = rng.integers(-400, 400, size=(2, n_cells), dtype=np.int32)
    if not refuse_extra_only:
        iu_ref[:, ::11] = REFERENCE_INVALID
    ref = ReferenceInput("mean_uv", "g", "d", iu_ref, iv_ref)

    inputs = ResolvedInputs(
        grids={"g": grid}, labels={}, depth_bins={"d": dbins},
        age_bins={}, window_specs={"w": wspec}, line_sets={},
        provenance={}, nbytes=0, references={"mean_uv": ref},
    )
    qnames = ("u", "v", "w", "z", "age", "u_eddy", "v_eddy", "s1", "s2", "s3")
    prods = (
        ("u", "u"), ("v", "v"), ("u", "v"), ("u_eddy", "u_eddy"), ("v_eddy", "v_eddy"),
        ("u_eddy", "v_eddy"), ("s1", "s2"), ("s2", "s3"), ("s3", "s3"), ("s1", "age"),
    )
    quantities = {
        "u": Quantity("u", "m s-1", 1e-3, 6.0, 6000),
        "v": Quantity("v", "m s-1", 1e-3, 6.0, 6000),
        "w": Quantity("w", "m s-1", 2e-6, 1e-2, 5000),
        "z": Quantity("z", "m", 2.0, 12000.0, 6000),
        "age": Quantity("age", "steps", 1.0, 100.0, 100),
        "u_eddy": Quantity("u_eddy", "m s-1", 1e-3, 12.0, 12000),
        "v_eddy": Quantity("v_eddy", "m s-1", 1e-3, 12.0, 12000),
        "s1": Quantity("s1", "x", 1e-2, 50.0, 5000),
        "s2": Quantity("s2", "x", 1e-3, 50.0, 50000),
        "s3": Quantity("s3", "x", 1e-6, 10.0, 10000000),
    }

    rel_step = np.zeros(n_p, dtype=np.int64) if refuse_extra_only else rng.integers(0, 2, size=n_p, dtype=np.int64)
    weight_q = rng.integers(1, 40, size=n_p, dtype=np.int64) if weighted else None
    ctx = RunContext(
        clock=clock, n_particles=n_p, particle_offset=50,
        start_step=0, n_steps=4, planned_steps=4, three_d=True, track_reason=True,
        release_step=rel_step, cohort=None, cohort_table=None,
        windows={"w": win}, inputs=inputs, weight_q=weight_q,
        quantities=quantities, beyond_max=beyond_max, variable_units={},
    )
    spec = ItemSpec(
        name="s10", type="sums", by=("cell", "depth", "window"),
        grid="g", depth_bins="d", window="w",
        options={
            "quantities": qnames,
            "products": prods,
            "reference": "mean_uv",
            "weighted": weighted,
        },
    )

    lon = rng.uniform(-180.0, 180.0, n_p)
    lat = rng.uniform(-65.0, 65.0, n_p)
    z = np.full(n_p, 50.0) if refuse_extra_only else rng.uniform(-10.0, 5500.0, n_p)
    status = (np.full(n_p, _ALIVE, dtype=np.int8) if refuse_extra_only
              else rng.choice([_ALIVE, _ALIVE, _ALIVE, _BEACHED], size=n_p).astype(np.int8))

    if refuse_extra_only:
        vals = {k: np.zeros(n_p, dtype=np.float64) for k in ("u", "v", "w", "s1", "s2", "s3")}
        # Trigger beyond_max on quantity index 9 ("s3") across distinct thread chunks
        vals["s3"][1100] = 1e308
        vals["s3"][2400] = 15.0
    else:
        vals = {
            "u": rng.uniform(-2.0, 2.0, n_p),
            "v": rng.uniform(-2.0, 2.0, n_p),
            "w": rng.uniform(-5e-3, 5e-3, n_p),
            "s1": rng.uniform(-30.0, 30.0, n_p),
            "s2": rng.uniform(-30.0, 30.0, n_p),
            "s3": rng.uniform(-5.0, 5.0, n_p),
        }
        status[:30] = _ALIVE
        vals["u"][:8] = [0.0005, 0.0015, -0.0005, 6.0, -6.0, 6.001, np.nan, np.inf]
        vals["s2"][8:14] = [0.0005, 0.0015, 50.0, 50.001, np.nan, -np.inf]
        vals["s3"][14:22] = [1e308, -1e308, 10.0, -10.0, 10.0000005, 10.000001, -0.0, np.nan]

    prev = _make_state(lon, lat, z, status)
    state = _make_state(lon, lat, z, status)
    view = StepView(1, ctx, prev, state, lon, lat, lon, lat, sampler=_MockSampler(vals, vals))
    return spec, inputs, ctx, view


@pytest.mark.parametrize("large_bins", [False, True])
@pytest.mark.parametrize("weighted", [False, True])
def test_sums_10q_10prod_parallel_matches_reference(large_bins, weighted):
    """Multi-chunk ``Sums.update`` (10 quantities, 10 products) matches reference in partials and stripes."""
    assert hasattr(sums_mod, "_sums_prepare_extra_q_kernel")
    spec, inputs, ctx, view = _sums_10q_10prod_setup(
        large_bins=large_bins, weighted=weighted, beyond_max="count",
        seed=210 + int(large_bins) * 2 + int(weighted),
    )
    ref_item = Sums(spec, inputs)
    ref_item.start(ctx, None)
    _ref_sums_update(ref_item, view)
    ref_out = ref_item.commit()

    for n_threads in _thread_counts():
        def _run():
            item = Sums(spec, inputs)
            item.start(ctx, None)
            item.update(view)
            got_out = item.commit()
            assert set(got_out) == set(ref_out)
            for name in ref_out:
                assert np.array_equal(got_out[name].data, ref_out[name].data), (
                    large_bins, weighted, n_threads, name)
        _with_threads(n_threads, _run)


def test_sums_beyond_max_refuse_extra_quantity_index():
    """``beyond_max: refuse`` on quantity index >= 8 matches exact message and mutates nothing."""
    spec, inputs, ctx, view = _sums_10q_10prod_setup(
        large_bins=False, weighted=True, beyond_max="refuse",
        refuse_extra_only=True, seed=215,
    )
    ref_item = Sums(spec, inputs)
    ref_item.start(ctx, None)
    with pytest.raises(ValueError) as ref_exc:
        _ref_sums_update(ref_item, view)
    ref_msg = str(ref_exc.value)
    assert "quantity 's3'" in ref_msg
    assert "particle 1150" in ref_msg

    for n_threads in _thread_counts():
        def _run():
            item = Sums(spec, inputs)
            item.start(ctx, None)
            with pytest.raises(ValueError) as got_exc:
                item.update(view)
            assert str(got_exc.value) == ref_msg
            for da in item.commit().values():
                assert np.all(da.data == 0)
        _with_threads(n_threads, _run)


# ---------------------------------------------------------------------------
# 3. FieldEvents
# ---------------------------------------------------------------------------

def test_field_events_band_of_parallel():
    """Parallel ``band_of`` matches the serial reference bit for bit."""
    assert hasattr(fe_mod, "_band_of_kernel")
    assert not hasattr(fe_mod, "_scan_pending_end_dispatch")
    assert not hasattr(fe_mod, "_scan_slots_mark")
    assert not hasattr(fe_mod, "_scan_slots_gather")
    assert not hasattr(fe_mod, "_unlink_slots_serial")

    rng = np.random.default_rng(301)
    vals = np.linspace(-10.0, 10.0, 41, dtype=np.float64)
    F = rng.uniform(-12.0, 12.0, size=10000)
    F[:41] = vals  # exact threshold hits
    F[41:50] = np.array([np.nan, np.inf, -np.inf, -10.0 - 1e-12, 10.0 + 1e-12,
                         0.0, -0.0, np.nextafter(0.0, -1.0), np.nextafter(0.0, 1.0)])
    ref_b = _ref_band_of(vals, F)

    for n_threads in _thread_counts():
        def _run_band():
            got = fe_mod.band_of(vals, F)
            assert got.dtype == np.int16
            assert np.array_equal(got, ref_b), n_threads
            # Empty values array
            empty_got = fe_mod.band_of(np.empty(0, dtype=np.float64), F[:100])
            empty_ref = _ref_band_of(np.empty(0, dtype=np.float64), F[:100])
            assert np.array_equal(empty_got, empty_ref)
        _with_threads(n_threads, _run_band)


def _fe_synthetic_setup(*, weighted: bool, label_per_entry: bool, seed: int = 302):
    rng = np.random.default_rng(seed)
    n_p = 2500
    n_steps = 8
    clock = StatsClock(t_g0=0.0, dt=21600.0, direction=1, calendar=None)  # 6 h steps
    grid = build_grid(GridSpec("g", "lonlat", lon=(-60.0, 60.0, 10.0),
                               lat=(-40.0, 40.0, 10.0)))
    # 2-entry static lon-lat field with NaN gap patch
    lon_c = grid.lon_centres()
    lat_c = grid.lat_centres()
    X, Y = np.meshgrid(lon_c, lat_c)
    f_data = np.stack([
        0.05 * X + 0.03 * Y,
        -0.04 * X + 0.06 * Y,
    ], axis=0).astype(np.float64)
    f_data[:, 2:4, 4:6] = np.nan  # gap island
    field = FieldInput("f", grid, f_data)

    n_cells = int(grid.n_cells)
    lab_data = rng.integers(-1, 4, size=(2, n_cells), dtype=np.int32)
    labels = Labels("reg", "g", lab_data, names=("a", "b", "c", "d"))
    dbins = DepthBins("d", (0.0, 100.0, 500.0, 2000.0))
    abins = AgeBins(0.5, 2.5, "a")
    wspec = WindowSpec("w", every_days=1.0)
    win = clock_mod.resolve_windows(wspec, clock, 0, n_steps)

    inputs = ResolvedInputs(
        grids={"g": grid}, labels={"reg": labels}, depth_bins={"d": dbins},
        age_bins={"a": abins}, window_specs={"w": wspec}, line_sets={},
        provenance={}, nbytes=0, fields={"f": field},
        groups={"values": np.array([1, 2], dtype=np.int32)},
        n_classes=3,
    )
    rel_step = rng.integers(0, 2, size=n_p, dtype=np.int64)
    cohort = rng.integers(-1, 2, size=n_p, dtype=np.int32)
    group = rng.integers(0, 2, size=n_p, dtype=np.int32)
    hash_class = rng.integers(0, 3, size=n_p, dtype=np.uint8)
    weight_q = rng.integers(1, 20, size=n_p, dtype=np.int64) if weighted else None

    ctx = RunContext(
        clock=clock, n_particles=n_p, particle_offset=50,
        start_step=0, n_steps=n_steps, planned_steps=n_steps,
        three_d=True, track_reason=True,
        release_step=rel_step, cohort=cohort,
        cohort_table={"release_step": np.array([0, 1], dtype=np.int64)},
        windows={"w": win}, inputs=inputs, weight_q=weight_q,
        quantities={}, beyond_max="count", variable_units={"thetao": "degC"},
        group=group, hash_class=hash_class,
    )

    spec = ItemSpec(
        name="fe_test", type="field_events",
        by=("field", "level", "hold", "direction", "depth", "label", "cohort", "group", "class"),
        depth_bins="d", labels="reg", window="w", age_bins="a",
        options={
            "field": "f",
            "levels": (-1.0, 0.0, 1.0),
            "holds": (
                {"offset": 0.0, "days": 0.0, "hold": "side", "candidate": "first", "log": True},
                {"offset": 0.4, "days": 0.5, "hold": "side", "candidate": "first", "log": True},
                {"offset": 0.4, "days": 0.5, "hold": "offset", "candidate": "any", "log": False},
            ),
            "log": True,
            "log_properties": ("thetao",),
            "stream": {"offsets": (0.0, 0.4), "sample": 0.1, "seed": 7},
            "pending_capacity": 4.0,
            "label_per_entry": label_per_entry,
            "weighted": weighted,
        },
    )

    # Generate multi-step track with crossings, gaps, beaching, resuspension, outside
    lon = rng.uniform(-55.0, 55.0, n_p)
    lat = rng.uniform(-35.0, 35.0, n_p)
    z = rng.uniform(10.0, 1800.0, n_p)
    status = np.where(rel_step == 0, _ALIVE, _NOT_RELEASED).astype(np.int8)
    views = []
    for g in range(n_steps):
        s0 = status.copy()
        s0[rel_step == g] = _ALIVE
        lon0, lat0, z0 = lon.copy(), lat.copy(), z.copy()

        lon1 = np.clip(lon0 + rng.normal(0.0, 8.0, n_p), -58.0, 58.0)
        lat1 = np.clip(lat0 + rng.normal(0.0, 6.0, n_p), -38.0, 38.0)
        z1 = np.clip(z0 + rng.normal(0.0, 80.0, n_p), 0.0, 1950.0)
        s1 = s0.copy()
        # Transitions: beaching, resuspension, outside
        alive_idx = np.flatnonzero(s0 == _ALIVE)
        beached_idx = np.flatnonzero(s0 == _BEACHED)
        if alive_idx.size > 40:
            s1[alive_idx[:20]] = _BEACHED
            s1[alive_idx[20:30]] = _OUTSIDE
        if beached_idx.size > 5:
            s1[beached_idx[:5]] = _ALIVE
        reason = np.where(s1 == _OUTSIDE, 2, 0).astype(np.int8)

        th0 = rng.uniform(0.0, 30.0, n_p)
        th1 = rng.uniform(0.0, 30.0, n_p)
        prev = _make_state(lon0, lat0, z0, s0)
        state = _make_state(lon1, lat1, z1, s1, reason=reason)
        sampler = _MockSampler({"thetao": th0}, {"thetao": th1})
        views.append(StepView(g, ctx, prev, state, lon0, lat0, lon1, lat1, sampler=sampler))
        lon, lat, z, status = lon1, lat1, z1, s1

    return spec, inputs, ctx, views


def test_field_events_update_parallel_matches_reference():
    """Full ``FieldEvents.update`` matches serial reference across dense arrays, state and rows."""
    assert hasattr(fe_mod, "_band_of_kernel")
    for cfg in (
        dict(weighted=False, label_per_entry=False, seed=302),
        dict(weighted=True, label_per_entry=True, seed=303),
    ):
        spec, inputs, ctx, views = _fe_synthetic_setup(**cfg)
        ref_item = FieldEvents(spec, inputs)
        ref_item.start(ctx, None)
        for v in views:
            _ref_field_events_update(ref_item, v)
        ref_dense = ref_item.commit()
        ref_state = ref_item.state_out()
        ref_rows = ref_item.take_stream_rows()

        for n_threads in _thread_counts():
            def _run():
                item = FieldEvents(spec, inputs)
                item.start(ctx, None)
                for v in views:
                    item.update(v)
                got_dense = item.commit()
                got_state = item.state_out()
                got_rows = item.take_stream_rows()
                for k in ref_dense:
                    assert np.array_equal(got_dense[k].data, ref_dense[k].data), (cfg, n_threads, k)
                for k in ref_state:
                    assert np.array_equal(got_state[k].data, ref_state[k].data, equal_nan=True), (
                        cfg, n_threads, k)
                for sname in ref_rows:
                    for col in ref_rows[sname]:
                        assert np.array_equal(
                            got_rows[sname][col], ref_rows[sname][col], equal_nan=True
                        ), (cfg, n_threads, sname, col)
            _with_threads(n_threads, _run)


# ---------------------------------------------------------------------------
# 4. AgeMoments
# ---------------------------------------------------------------------------

def _am_synthetic_setup(
    *, weighted: bool, with_reference: bool, with_along: bool = True,
    beyond_max: str = "count", large_bins: bool = False, seed: int = 401,
):
    rng = np.random.default_rng(seed)
    n_p = 4096
    n_steps = 8
    clock = StatsClock(t_g0=0.0, dt=3600.0, direction=1, calendar=None)
    grid = build_grid(GridSpec("g", "lonlat", lon=(-180.0, 180.0, 30.0),
                               lat=(-60.0, 60.0, 30.0)))
    lon_c, lat_c = grid.lon_centres(), grid.lat_centres()
    X, Y = np.meshgrid(lon_c, lat_c)
    across_data = np.stack([0.1 * Y, -0.1 * Y + 2.0], axis=0).astype(np.float64)
    along_data = np.stack([0.05 * X, 0.05 * X - 1.0], axis=0).astype(np.float64)
    across_data[:, 0, 0] = np.nan
    across = FieldInput("c_fld", grid, across_data)
    along = FieldInput("a_fld", grid, along_data)

    dbins = DepthBins("d", (0.0, 200.0, 2000.0))
    iu_ref = rng.integers(-400, 400, size=(2, int(grid.n_cells)), dtype=np.int32)
    iv_ref = rng.integers(-400, 400, size=(2, int(grid.n_cells)), dtype=np.int32)
    iu_ref[:, ::11] = REFERENCE_INVALID
    ref = ReferenceInput("mean_uv", "g", "d", iu_ref, iv_ref)

    n_cohorts = 400 if large_bins else 3
    n_groups = 10 if large_bins else 2
    n_classes = 2 if large_bins else 4
    inputs = ResolvedInputs(
        grids={"g": grid}, labels={}, depth_bins={"d": dbins},
        age_bins={}, window_specs={}, line_sets={}, provenance={}, nbytes=0,
        fields={"c_fld": across, "a_fld": along},
        references={"mean_uv": ref},
        groups={"values": np.arange(n_groups, dtype=np.int32)},
        n_classes=n_classes,
    )
    quantities = {
        "dx": Quantity("dx", "m", 100.0, 5.0e7, 500000),
        "dy": Quantity("dy", "m", 100.0, 5.0e7, 500000),
        "u": Quantity("u", "m s-1", 1e-3, 6.0, 6000),
        "v": Quantity("v", "m s-1", 1e-3, 6.0, 6000),
        "u_eddy": Quantity("u_eddy", "m s-1", 1e-3, 12.0, 12000),
        "v_eddy": Quantity("v_eddy", "m s-1", 1e-3, 12.0, 12000),
        "c_fld": Quantity("c_fld", None, 1e-2, 50.0, 5000),
        "a_fld": Quantity("a_fld", None, 1e-2, 50.0, 5000),
    }

    rel_step = rng.integers(0, 2, size=n_p, dtype=np.int64)
    cohort = rng.integers(-1, n_cohorts, size=n_p, dtype=np.int32)
    group = rng.integers(0, n_groups, size=n_p, dtype=np.int32)
    hash_class = rng.integers(0, n_classes, size=n_p, dtype=np.uint8)
    weight_q = rng.integers(1, 30, size=n_p, dtype=np.int64) if weighted else None

    lon_r = rng.uniform(-180.0, 180.0, n_p)
    lat_r = rng.uniform(-55.0, 55.0, n_p)
    z_r = rng.uniform(10.0, 1500.0, n_p)
    # Place dedicated particles near the antimeridian for turn-counter coverage
    lon_r[:40] = 178.0
    lon_r[40:80] = -178.0
    lat_r[:80] = 0.0

    ctx = RunContext(
        clock=clock, n_particles=n_p, particle_offset=20,
        start_step=0, n_steps=n_steps, planned_steps=n_steps,
        three_d=True, track_reason=True,
        release_step=rel_step, cohort=cohort,
        cohort_table={"release_step": np.arange(n_cohorts, dtype=np.int64)},
        windows={}, inputs=inputs, weight_q=weight_q,
        quantities=quantities, beyond_max=beyond_max, variable_units={},
        release_lon=lon_r, release_lat=lat_r, release_z=z_r, group=group,
        hash_class=hash_class,
    )

    opts = {
        "ages_days": (2.0 / 24.0, 4.0 / 24.0, 6.0 / 24.0),
        "displacement": True,
        "across": "c_fld",
        "velocity": True,
        "davis": True,
        "weighted": weighted,
    }
    if with_along:
        opts["along"] = "a_fld"
    if with_reference:
        opts["reference"] = "mean_uv"

    spec = ItemSpec(
        name="am_test", type="age_moments",
        by=("cohort", "field_index", "group", "class"),
        options=opts,
    )

    lon = lon_r.copy()
    lat = lat_r.copy()
    z = z_r.copy()
    status = np.where(rel_step == 0, _ALIVE, _NOT_RELEASED).astype(np.int8)
    views = []
    for g in range(n_steps):
        s0 = status.copy()
        s0[rel_step == g] = _ALIVE
        lon0, lat0, z0 = lon.copy(), lat.copy(), z.copy()
        dlon = rng.normal(0.0, 12.0, n_p)
        # Force positive and negative antimeridian wraps, plus exact +-180 edge
        dlon[:40] = 5.0
        dlon[40:80] = -5.0
        lon1 = ((lon0 + dlon + 180.0) % 360.0) - 180.0
        if g == 2:
            lon0[80] = -180.0
            lon1[80] = 0.0   # dlon == +180.0 (no wrap)
            lon0[81] = 0.0
            lon1[81] = -180.0  # dlon == -180.0 (no wrap)
        lat1 = np.clip(lat0 + rng.normal(0.0, 3.0, n_p), -58.0, 58.0)
        z1 = np.clip(z0 + rng.normal(0.0, 40.0, n_p), 0.0, 1950.0)
        s1 = s0.copy()
        if g == 1:
            s1[10:15] = _BEACHED  # beached on crossing step still updates turns
            s1[15:20] = _OUTSIDE  # outside does NOT update turns
        u0 = rng.uniform(-2.0, 2.0, n_p)
        v0 = rng.uniform(-2.0, 2.0, n_p)
        u1 = rng.uniform(-2.0, 2.0, n_p)
        v1 = rng.uniform(-2.0, 2.0, n_p)
        u1[100:104] = np.array([np.nan, np.inf, 25.0, -25.0])
        v1[104:108] = np.array([np.nan, -np.inf, 25.0, -25.0])
        if g == 0 and beyond_max != "refuse":
            u0[110:113] = np.array([np.nan, 25.0, 0.0015])
            v0[110:113] = np.array([0.0005, np.nan, -25.0])

        prev = _make_state(lon0, lat0, z0, s0)
        state = _make_state(lon1, lat1, z1, s1)
        sampler = _MockSampler({"u": u0, "v": v0}, {"u": u1, "v": v1})
        views.append(StepView(g, ctx, prev, state, lon0, lat0, lon1, lat1, sampler=sampler))
        lon, lat, z, status = lon1, lat1, z1, s1

    return spec, inputs, ctx, views


def test_age_moments_parallel_matches_reference():
    """Fused parallel ``AgeMoments.update`` matches serial reference across all blocks and turns."""
    assert hasattr(am_mod, "_age_moments_step_kernel")
    assert hasattr(am_mod, "_age_moments_accum_partials_kernel")

    configs = [
        dict(weighted=False, with_reference=True, with_along=True, large_bins=False, seed=401),
        dict(weighted=True, with_reference=True, with_along=True, large_bins=False, seed=402),
        dict(weighted=False, with_reference=False, with_along=False, large_bins=False, seed=403),
        dict(weighted=True, with_reference=True, with_along=True, large_bins=True, seed=404),
    ]
    for cfg in configs:
        spec, inputs, ctx, views = _am_synthetic_setup(**cfg)
        ref_item = AgeMoments(spec, inputs)
        ref_item.start(ctx, None)
        for v in views:
            _ref_age_moments_update(ref_item, v)
        ref_dense = ref_item.commit()
        ref_state = ref_item.state_out()
        # Sanity check that antimeridian turns actually fired in both directions
        assert int(ref_state["turns"].data.max()) >= 1
        assert int(ref_state["turns"].data.min()) <= -1

        for n_threads in _thread_counts():
            def _run():
                item = AgeMoments(spec, inputs)
                item.start(ctx, None)
                for v in views:
                    item.update(v)
                got_dense = item.commit()
                got_state = item.state_out()
                for k in ref_dense:
                    assert np.array_equal(got_dense[k].data, ref_dense[k].data), (cfg, n_threads, k)
                for k in ref_state:
                    assert np.array_equal(got_state[k].data, ref_state[k].data), (cfg, n_threads, k)
            _with_threads(n_threads, _run)


@pytest.mark.parametrize("target_q", ["dx", "dy", "c_fld", "a_fld", "u_eddy", "v_eddy"])
def test_age_moments_beyond_max_refuse_matches_reference(target_q):
    """``AgeMoments`` under ``beyond_max: refuse`` matches exact error and accumulator state
    across all six refusal quantities in both partials and striped paths."""
    assert hasattr(am_mod, "_age_moments_accum_partials_kernel")
    rng = np.random.default_rng(405)
    n_p = 2500
    clock = StatsClock(t_g0=0.0, dt=3600.0, direction=1, calendar=None)
    grid = build_grid(GridSpec("g", "lonlat", lon=(-180.0, 180.0, 30.0),
                               lat=(-60.0, 60.0, 30.0)))
    lon_c, lat_c = grid.lon_centres(), grid.lat_centres()
    X, Y = np.meshgrid(lon_c, lat_c)
    c_arr = (0.1 * Y)[None, :, :].astype(np.float64)
    c_arr[0, 0, :] = np.nan
    across = FieldInput("c_fld", grid, c_arr)
    along = FieldInput("a_fld", grid, (0.05 * X)[None, :, :].astype(np.float64))
    dbins = DepthBins("d", (0.0, 200.0, 2000.0))
    iu = rng.integers(-300, 300, size=(2, int(grid.n_cells)), dtype=np.int32)
    iv = rng.integers(-300, 300, size=(2, int(grid.n_cells)), dtype=np.int32)
    ref = ReferenceInput("mean_uv", "g", "d", iu, iv)
    inputs = ResolvedInputs(
        grids={"g": grid}, labels={}, depth_bins={"d": dbins}, age_bins={},
        window_specs={}, line_sets={}, provenance={}, nbytes=0,
        fields={"c_fld": across, "a_fld": along}, references={"mean_uv": ref},
    )
    base_quantities = {
        "dx": Quantity("dx", "m", 100.0, 5.0e7, 500000),
        "dy": Quantity("dy", "m", 100.0, 5.0e7, 500000),
        "u": Quantity("u", "m s-1", 1e-3, 6.0, 6000),
        "v": Quantity("v", "m s-1", 1e-3, 6.0, 6000),
        "u_eddy": Quantity("u_eddy", "m s-1", 1e-3, 12.0, 12000),
        "v_eddy": Quantity("v_eddy", "m s-1", 1e-3, 12.0, 12000),
        "c_fld": Quantity("c_fld", None, 1e-2, 50.0, 5000),
        "a_fld": Quantity("a_fld", None, 1e-2, 50.0, 5000),
    }
    tight = {
        "dx": Quantity("dx", "m", 100.0, 1000.0, 10),
        "dy": Quantity("dy", "m", 100.0, 1000.0, 10),
        "c_fld": Quantity("c_fld", None, 1e-2, 0.05, 5),
        "a_fld": Quantity("a_fld", None, 1e-2, 0.05, 5),
        "u_eddy": Quantity("u_eddy", "m s-1", 1e-3, 0.5, 500),
        "v_eddy": Quantity("v_eddy", "m s-1", 1e-3, 0.5, 500),
    }
    q_mod = dict(base_quantities)
    q_mod[target_q] = tight[target_q]

    lon_r = rng.uniform(-170.0, 170.0, n_p)
    lat_r = rng.uniform(-50.0, 50.0, n_p)
    lat_r[:20] = -58.0
    z_r = rng.uniform(10.0, 150.0, n_p)
    rel_step = np.zeros(n_p, dtype=np.int64)

    lon1 = lon_r.copy()
    lat1 = lat_r.copy()
    # Displace particles in separate thread chunks so earliest-particle reduction is checked
    lon1[500] += 2.0
    lat1[500] += 2.0
    lon1[1500] += 3.0
    lat1[1500] += 3.0
    cells_r = grid.cell_of(lon_r, lat_r)
    u0 = iu[0, cells_r] * 1e-3
    v0 = iv[0, cells_r] * 1e-3
    u1 = u0.copy()
    v1 = v0.copy()
    if target_q == "u_eddy":
        u1[500] = u0[500] + 3.0
        u1[1500] = u0[1500] + 4.0
    elif target_q == "v_eddy":
        v1[500] = v0[500] + 3.0
        v1[1500] = v0[1500] + 4.0

    s0 = np.full(n_p, _ALIVE, dtype=np.int8)
    s1 = np.full(n_p, _ALIVE, dtype=np.int8)
    s1[25:35] = _BEACHED
    st0 = _make_state(lon_r, lat_r, z_r, s0)
    st1 = _make_state(lon1, lat1, z_r, s1)
    side_arrays = {"ended", "ended_weight", "no_cohort", "no_cohort_weight",
                   "no_field", "no_field_weight"}

    for large_bins in (False, True):
        n_cohorts = 3000 if large_bins else 2
        cohort = rng.integers(-1, n_cohorts, size=n_p, dtype=np.int32)
        cohort[500] = 0
        cohort[1500] = 0
        ctx = RunContext(
            clock=clock, n_particles=n_p, particle_offset=20,
            start_step=0, n_steps=1, planned_steps=1, three_d=True, track_reason=True,
            release_step=rel_step, cohort=cohort,
            cohort_table={"release_step": np.arange(n_cohorts, dtype=np.int64)},
            windows={}, inputs=inputs, weight_q=np.ones(n_p, dtype=np.int64),
            quantities=q_mod, beyond_max="refuse", variable_units={},
            release_lon=lon_r, release_lat=lat_r, release_z=z_r,
        )
        spec = ItemSpec(
            name="am_ref", type="age_moments", by=("cohort",),
            options={
                "ages_days": (1.0 / 24.0,),
                "displacement": True, "across": "c_fld", "along": "a_fld",
                "velocity": True, "davis": True, "reference": "mean_uv",
                "weighted": True,
            },
        )
        view = StepView(0, ctx, st0, st1, lon_r, lat_r, lon1, lat1,
                        sampler=_MockSampler({"u": u0, "v": v0}, {"u": u1, "v": v1}))

        ref_item = AgeMoments(spec, inputs)
        ref_item.start(ctx, None)
        with pytest.raises(ValueError) as ref_exc:
            _ref_age_moments_update(ref_item, view)
        ref_msg = str(ref_exc.value)
        assert f"quantity {target_q!r}" in ref_msg, ref_msg
        assert "particle 520" in ref_msg, ref_msg
        ref_after = ref_item.commit()

        for n_threads in _thread_counts():
            def _run():
                item = AgeMoments(spec, inputs)
                item.start(ctx, None)
                before_fail = {k: da.data.copy() for k, da in item.commit().items()}
                with pytest.raises(ValueError) as got_exc:
                    item.update(view)
                assert str(got_exc.value) == ref_msg
                after_fail = item.commit()
                for k in ref_after:
                    assert np.array_equal(after_fail[k].data, ref_after[k].data), (
                        target_q, large_bins, n_threads, k)
                    if k not in side_arrays:
                        assert np.array_equal(after_fail[k].data, before_fail[k]), (
                            target_q, large_bins, n_threads, k)
            _with_threads(n_threads, _run)


# ---------------------------------------------------------------------------
# 5. Regions
# ---------------------------------------------------------------------------

def test_regions_step_events_and_update_parallel_matches_reference():
    """Parallel ``regions.step_events`` and fused ``Regions.update`` match serial references."""
    assert hasattr(reg_mod, "_regions_count_kernel")
    assert hasattr(reg_mod, "_regions_fill_kernel")

    rng = np.random.default_rng(501)
    n_p = 4096
    n_layers = 3
    n_labels = 5
    n_src = 4

    # 1. Direct step_events parity
    s0 = rng.choice([_ALIVE, _ALIVE, _BEACHED, _OUTSIDE, _NOT_RELEASED], size=n_p).astype(np.int8)
    s1 = rng.choice([_ALIVE, _ALIVE, _BEACHED, _OUTSIDE], size=n_p).astype(np.int8)
    lab0 = rng.integers(-1, n_labels, size=(n_layers, n_p), dtype=np.int32)
    lab1 = rng.integers(-1, n_labels, size=(n_layers, n_p), dtype=np.int32)
    src0 = rng.integers(-1, n_src, size=n_p, dtype=np.int32)
    is_rel = (rng.random(n_p) < 0.25)

    ref_ev = _ref_regions_step_events(s0, s1, lab0, lab1, src0, is_rel, n_labels, n_src)
    assert ref_ev["particle"].size > 0
    for n_threads in _thread_counts():
        def _run_ev():
            got = reg_mod.step_events(s0, s1, lab0, lab1, src0, is_rel, n_labels, n_src)
            assert set(got) == set(ref_ev)
            for k in ref_ev:
                assert np.array_equal(got[k], ref_ev[k]), (n_threads, k)
        _with_threads(n_threads, _run_ev)

    # 2. Full multi-step Regions.update parity
    n_steps = 6
    clock = StatsClock(t_g0=0.0, dt=3600.0, direction=1, calendar=None)
    grid = build_grid(GridSpec("g", "lonlat", lon=(-60.0, 60.0, 20.0),
                               lat=(-40.0, 40.0, 20.0)))
    n_cells = int(grid.n_cells)
    reg_lab = Labels("reg", "g", rng.integers(-1, 4, size=(2, n_cells), dtype=np.int32),
                     names=("r0", "r1", "r2", "r3"))
    src_lab = Labels("src", "g", rng.integers(-1, 3, size=(1, n_cells), dtype=np.int32),
                     names=("s0", "s1", "s2"))
    abins = AgeBins(0.1, 0.5, "a")
    dbins = AgeBins(0.1, 0.5, "dur")
    wspec = WindowSpec("w", every_days=3.0 / 24.0)
    win = clock_mod.resolve_windows(wspec, clock, 0, n_steps)
    inputs = ResolvedInputs(
        grids={"g": grid}, labels={"reg": reg_lab, "src": src_lab},
        depth_bins={}, age_bins={"a": abins, "dur": dbins},
        window_specs={"w": wspec}, line_sets={}, provenance={}, nbytes=0,
        groups={"values": np.array([0, 1], dtype=np.int32)},
        n_classes=3,
    )

    rel_step = rng.integers(0, 2, size=n_p, dtype=np.int64)
    cohort = rng.integers(-1, 2, size=n_p, dtype=np.int32)
    group = rng.integers(0, 2, size=n_p, dtype=np.int32)
    hash_class = rng.integers(0, 3, size=n_p, dtype=np.uint8)
    weight_q = rng.integers(1, 25, size=n_p, dtype=np.int64)
    ctx = RunContext(
        clock=clock, n_particles=n_p, particle_offset=10,
        start_step=0, n_steps=n_steps, planned_steps=n_steps,
        three_d=True, track_reason=True,
        release_step=rel_step, cohort=cohort,
        cohort_table={"release_step": np.array([0, 1], dtype=np.int64)},
        windows={"w": win}, inputs=inputs, weight_q=weight_q,
        quantities={}, beyond_max="count", variable_units={"thetao": "degC"},
        group=group, hash_class=hash_class,
    )
    spec = ItemSpec(
        name="reg_test", type="regions",
        by=("window", "cohort", "age", "group", "class"),
        labels="reg", window="w", age_bins="a",
        options={
            "source_labels": {"labels": "src", "layer": 0},
            "duration_bins": "dur",
            "first_entries": True,
            "first_entry_ages_days": (0.0, 0.5),
            "per_particle": True,
            "log": True,
            "log_properties": ("thetao",),
            "weighted": True,
        },
    )

    lon = rng.uniform(-55.0, 55.0, n_p)
    lat = rng.uniform(-35.0, 35.0, n_p)
    z = rng.uniform(0.0, 500.0, n_p)
    status = np.where(rel_step == 0, _ALIVE, _NOT_RELEASED).astype(np.int8)
    views = []
    for g in range(n_steps):
        st0 = status.copy()
        st0[rel_step == g] = _ALIVE
        lon0, lat0, z0 = lon.copy(), lat.copy(), z.copy()
        lon1 = np.clip(lon0 + rng.normal(0.0, 18.0, n_p), -58.0, 58.0)
        lat1 = np.clip(lat0 + rng.normal(0.0, 15.0, n_p), -38.0, 38.0)
        z1 = np.clip(z0 + rng.normal(0.0, 20.0, n_p), 0.0, 500.0)
        st1 = st0.copy()
        alive_idx = np.flatnonzero(st0 == _ALIVE)
        beached_idx = np.flatnonzero(st0 == _BEACHED)
        if alive_idx.size > 30:
            st1[alive_idx[:15]] = _BEACHED
            st1[alive_idx[15:25]] = _OUTSIDE
        if beached_idx.size > 5:
            st1[beached_idx[:5]] = _ALIVE
        th0 = rng.uniform(0.0, 20.0, n_p)
        th1 = rng.uniform(0.0, 20.0, n_p)
        prev = _make_state(lon0, lat0, z0, st0)
        state = _make_state(lon1, lat1, z1, st1)
        sampler = _MockSampler({"thetao": th0}, {"thetao": th1})
        views.append(StepView(g, ctx, prev, state, lon0, lat0, lon1, lat1, sampler=sampler))
        lon, lat, z, status = lon1, lat1, z1, st1

    ref_item = Regions(spec, inputs)
    ref_item.start(ctx, None)
    for v in views:
        _ref_regions_update(ref_item, v)
    ref_dense = ref_item.commit()
    ref_state = ref_item.state_out()
    ref_rows = ref_item.take_rows()
    assert int(ref_state["steps_inside"].data.sum()) > 0

    for n_threads in _thread_counts():
        def _run():
            item = Regions(spec, inputs)
            item.start(ctx, None)
            for v in views:
                item.update(v)
            got_dense = item.commit()
            got_state = item.state_out()
            got_rows = item.take_rows()
            for k in ref_dense:
                assert np.array_equal(got_dense[k].data, ref_dense[k].data), (n_threads, k)
            for k in ref_state:
                assert np.array_equal(got_state[k].data, ref_state[k].data), (n_threads, k)
            for col in ref_rows:
                assert np.array_equal(got_rows[col], ref_rows[col], equal_nan=True), (
                    n_threads, col)
        _with_threads(n_threads, _run)


# ---------------------------------------------------------------------------
# 6. Total partial-buffer byte cap, thread-count switch, and memory estimate
# ---------------------------------------------------------------------------

def test_large_thread_count_switches_to_stripes(monkeypatch):
    """When ``n_threads`` pushes total partial bytes above ``PARTIAL_MAX_TOTAL_BYTES``,
    ``scatter_add``, ``Sums`` and ``AgeMoments`` switch to disjoint bin stripes and stay
    bit-for-bit equal to their references."""
    if not _HAVE_NUMBA:
        pytest.skip("requires Numba")

    assert base_mod.PARTIAL_MAX_TOTAL_BYTES == 32 * 2 ** 20
    big_threads = 128

    # 1. base.scatter_add: n_bins = 40000 <= SCATTER_PARTIAL_MAX_BINS,
    #    but 128 * 40000 * 8 = 40.96 MB > 32 MiB -> stripes path.
    rng = np.random.default_rng(601)
    n_bins = 40000
    assert n_bins <= base_mod.SCATTER_PARTIAL_MAX_BINS
    assert big_threads * n_bins * 8 > base_mod.PARTIAL_MAX_TOTAL_BYTES
    n_items = 4096
    idx = rng.integers(-2, n_bins, size=n_items, dtype=np.int64)
    w = rng.integers(-100, 100, size=n_items, dtype=np.int64)

    ref_u = np.zeros(n_bins, dtype=np.int64)
    ref_w = np.zeros(n_bins, dtype=np.int64)
    _ref_scatter_add(ref_u, idx)
    _ref_scatter_add(ref_w, idx, w)

    stripe_calls = {"u": 0, "w": 0}
    orig_su = base_mod._scatter_add_striped_kernel
    orig_sw = base_mod._scatter_add_weighted_striped_kernel

    def _forbid(*_a, **_kw):
        raise AssertionError("partials kernel must not run above PARTIAL_MAX_TOTAL_BYTES")

    def _spy_su(*a, **kw):
        stripe_calls["u"] += 1
        return orig_su(*a, **kw)

    def _spy_sw(*a, **kw):
        stripe_calls["w"] += 1
        return orig_sw(*a, **kw)

    with monkeypatch.context() as mp:
        mp.setattr(base_mod, "get_num_threads", lambda: big_threads)
        mp.setattr(base_mod, "_scatter_add_partials_kernel", _forbid)
        mp.setattr(base_mod, "_scatter_add_weighted_partials_kernel", _forbid)
        mp.setattr(base_mod, "_scatter_add_striped_kernel", _spy_su)
        mp.setattr(base_mod, "_scatter_add_weighted_striped_kernel", _spy_sw)

        got_u = np.zeros(n_bins, dtype=np.int64)
        base_mod.scatter_add(got_u, idx)
        assert np.array_equal(got_u, ref_u)

        got_w = np.zeros(n_bins, dtype=np.int64)
        base_mod.scatter_add(got_w, idx, w)
        assert np.array_equal(got_w, ref_w)
    assert stripe_calls == {"u": 1, "w": 1}

    # 2. Sums: 2160 bins * 26 slots = 56160 <= SCATTER_PARTIAL_MAX_BINS,
    #    but 128 * 56160 * 8 = 57.5 MB > 32 MiB -> stripes path.
    clock = StatsClock(t_g0=0.0, dt=3600.0, direction=1, calendar=None)
    grid_s = build_grid(GridSpec("gs", "lonlat", lon=(-180.0, 180.0, 10.0),
                                 lat=(-60.0, 60.0, 12.0)))  # 36 * 10 = 360 cells
    dbins_s = DepthBins("d", (0.0, 200.0, 5000.0))          # 2 depth bins
    wspec_s = WindowSpec("w", every_days=2.0 / 24.0)
    win_s = clock_mod.resolve_windows(wspec_s, clock, 0, 4)  # 3 windows -> 2160 bins
    iu_s = rng.integers(-400, 400, size=(2, int(grid_s.n_cells)), dtype=np.int32)
    iv_s = rng.integers(-400, 400, size=(2, int(grid_s.n_cells)), dtype=np.int32)
    ref_s = ReferenceInput("mean_uv", "gs", "d", iu_s, iv_s)
    inputs_s = ResolvedInputs(
        grids={"gs": grid_s}, labels={}, depth_bins={"d": dbins_s},
        age_bins={}, window_specs={"w": wspec_s}, line_sets={},
        provenance={}, nbytes=0, references={"mean_uv": ref_s},
    )
    q_s = {
        "u": Quantity("u", "m s-1", 1e-3, 6.0, 6000),
        "v": Quantity("v", "m s-1", 1e-3, 6.0, 6000),
        "u_eddy": Quantity("u_eddy", "m s-1", 1e-3, 12.0, 12000),
        "v_eddy": Quantity("v_eddy", "m s-1", 1e-3, 12.0, 12000),
        "thetao": Quantity("thetao", "degC", 1e-2, 40.0, 4000),
        "so": Quantity("so", "psu", 1e-2, 45.0, 4500),
    }
    n_ps = 2500
    ctx_s = RunContext(
        clock=clock, n_particles=n_ps, particle_offset=0,
        start_step=0, n_steps=4, planned_steps=4, three_d=True, track_reason=False,
        release_step=np.zeros(n_ps, dtype=np.int64), cohort=None, cohort_table=None,
        windows={"w": win_s}, inputs=inputs_s,
        weight_q=rng.integers(1, 20, size=n_ps, dtype=np.int64),
        quantities=q_s, beyond_max="count", variable_units={},
    )
    spec_s = ItemSpec(
        name="s_cap", type="sums", by=("cell", "depth", "window"),
        grid="gs", depth_bins="d", window="w",
        options={
            "quantities": ("u", "v", "thetao", "so", "u_eddy", "v_eddy"),
            "products": (("u_eddy", "u_eddy"), ("v_eddy", "v_eddy"),
                         ("u_eddy", "v_eddy"), ("thetao", "so")),
            "reference": "mean_uv", "weighted": True,
        },
    )
    lon_s = rng.uniform(-180.0, 180.0, n_ps)
    lat_s = rng.uniform(-60.0, 60.0, n_ps)
    z_s = rng.uniform(0.0, 4000.0, n_ps)
    st_s = _make_state(lon_s, lat_s, z_s, np.full(n_ps, _ALIVE, dtype=np.int8))
    vals_s = {
        "u": rng.uniform(-1.0, 1.0, n_ps), "v": rng.uniform(-1.0, 1.0, n_ps),
        "thetao": rng.uniform(0.0, 20.0, n_ps), "so": rng.uniform(30.0, 38.0, n_ps),
    }
    view_s = StepView(1, ctx_s, st_s, st_s, lon_s, lat_s, lon_s, lat_s,
                      sampler=_MockSampler(vals_s, vals_s))
    ref_sum = Sums(spec_s, inputs_s)
    ref_sum.start(ctx_s, None)
    assert ref_sum._n.size * 26 <= base_mod.SCATTER_PARTIAL_MAX_BINS
    assert big_threads * ref_sum._n.size * 26 * 8 > base_mod.PARTIAL_MAX_TOTAL_BYTES
    _ref_sums_update(ref_sum, view_s)
    ref_sum_out = ref_sum.commit()

    sums_striped = {"calls": 0}
    orig_sums_st = sums_mod._sums_scatter_striped_kernel

    def _spy_sums_st(*a, **kw):
        sums_striped["calls"] += 1
        return orig_sums_st(*a, **kw)

    with monkeypatch.context() as mp:
        mp.setattr(sums_mod, "get_num_threads", lambda: big_threads)
        mp.setattr(sums_mod, "_sums_scatter_partials_kernel", _forbid)
        mp.setattr(sums_mod, "_sums_scatter_striped_kernel", _spy_sums_st)
        it_s = Sums(spec_s, inputs_s)
        it_s.start(ctx_s, None)
        it_s.update(view_s)
        got_sum_out = it_s.commit()
    assert sums_striped["calls"] == 2  # unweighted + weighted passes
    for k in ref_sum_out:
        assert np.array_equal(got_sum_out[k].data, ref_sum_out[k].data), k

    # 3. AgeMoments: 1000 bins * 96 slots = 96000 <= _AGE_MOMENTS_PARTIAL_MAX_ELEMS,
    #    but 128 * 96000 * 8 = 98.3 MB > 32 MiB -> stripes path.
    n_pa = 1000
    n_coh = 1000
    grid_a = build_grid(GridSpec("ga", "lonlat", lon=(-180.0, 180.0, 60.0),
                                 lat=(-60.0, 60.0, 60.0)))
    inputs_a = ResolvedInputs(
        grids={"ga": grid_a}, labels={}, depth_bins={}, age_bins={},
        window_specs={}, line_sets={}, provenance={}, nbytes=0,
    )
    q_a = {
        "dx": Quantity("dx", "m", 100.0, 5.0e7, 500000),
        "dy": Quantity("dy", "m", 100.0, 5.0e7, 500000),
    }
    lon_r = rng.uniform(-170.0, 170.0, n_pa)
    lat_r = rng.uniform(-50.0, 50.0, n_pa)
    z_r = np.zeros(n_pa)
    ctx_a = RunContext(
        clock=clock, n_particles=n_pa, particle_offset=0,
        start_step=0, n_steps=1, planned_steps=1, three_d=False, track_reason=False,
        release_step=np.zeros(n_pa, dtype=np.int64),
        cohort=np.arange(n_pa, dtype=np.int32) % n_coh,
        cohort_table={"release_step": np.arange(n_coh, dtype=np.int64)},
        windows={}, inputs=inputs_a,
        weight_q=rng.integers(1, 20, size=n_pa, dtype=np.int64),
        quantities=q_a, beyond_max="count", variable_units={},
        release_lon=lon_r, release_lat=lat_r, release_z=z_r,
    )
    spec_a = ItemSpec(
        name="am_cap", type="age_moments", by=("cohort",),
        options={"ages_days": (1.0 / 24.0,), "displacement": True, "weighted": True},
    )
    lon1 = lon_r + rng.normal(0.0, 1.0, n_pa)
    lat1 = lat_r + rng.normal(0.0, 1.0, n_pa)
    st0_a = _make_state(lon_r, lat_r, z_r, np.full(n_pa, _ALIVE, dtype=np.int8))
    st1_a = _make_state(lon1, lat1, z_r, np.full(n_pa, _ALIVE, dtype=np.int8))
    view_a = StepView(0, ctx_a, st0_a, st1_a, lon_r, lat_r, lon1, lat1)

    ref_am = AgeMoments(spec_a, inputs_a)
    ref_am.start(ctx_a, None)
    n_bins_a = ref_am._arrays[ref_am.primary_array].size
    assert n_bins_a * am_mod._N_WEIGHTED_SLOTS <= am_mod._AGE_MOMENTS_PARTIAL_MAX_ELEMS
    assert big_threads * n_bins_a * am_mod._N_WEIGHTED_SLOTS * 8 > base_mod.PARTIAL_MAX_TOTAL_BYTES
    _ref_age_moments_update(ref_am, view_a)
    ref_am_out = ref_am.commit()

    am_striped = {"calls": 0}
    orig_am_prep = am_mod._age_moments_prepare_large_kernel

    def _spy_am_prep(*a, **kw):
        am_striped["calls"] += 1
        return orig_am_prep(*a, **kw)

    with monkeypatch.context() as mp:
        mp.setattr(am_mod, "get_num_threads", lambda: big_threads)
        mp.setattr(am_mod, "_age_moments_accum_partials_kernel", _forbid)
        mp.setattr(am_mod, "_age_moments_prepare_large_kernel", _spy_am_prep)
        it_a = AgeMoments(spec_a, inputs_a)
        it_a.start(ctx_a, None)
        it_a.update(view_a)
        got_am_out = it_a.commit()
    assert am_striped["calls"] == 1
    for k in ref_am_out:
        assert np.array_equal(got_am_out[k].data, ref_am_out[k].data), k


def test_parallel_partials_in_memory_estimate_preflight_and_info(tmp_path):
    """``PARTIAL_MAX_TOTAL_BYTES`` is counted once as ``parallel partials`` in
    ``memory_estimate``, preflight and ``info_lines``, and ``AgeMoments.scratch_bytes``
    counts the 67 B per particle striped scratch."""
    from kelp.core.config import AppConfig, DataConfig, MeshConfig, NumericsConfig, TimeConfig
    from kelp.statistics.collection import build_statistics_set
    from kelp.statistics.config import (
        format_bytes, info_lines, memory_estimate, parse_statistics,
    )
    from tests import _stats_synth as synth

    cap_bytes = base_mod.PARTIAL_MAX_TOTAL_BYTES
    assert cap_bytes == 32 * 2 ** 20

    # 1. memory_estimate: counts parallel partials once for P >= 2048 or sums/age_moments
    section_counts = {
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 1.0], "lat": [3.0, 7.0, 1.0]}}},
        "items": [{"name": "c", "type": "counts", "by": ["cell"], "grid": "g"}],
    }
    parsed_c = parse_statistics(section_counts, tmp_path)
    shapes_c = {"c": {"count": (("cell",), (16,)), "outside": ((), ())}}

    parts_big = memory_estimate(parsed_c, n_particles=2048, shapes=shapes_c,
                                n_generations=1, inputs_bytes=0)
    d_big = dict(parts_big)
    assert d_big["parallel partials"] == cap_bytes
    assert [k for k, _ in parts_big].count("parallel partials") == 1
    idx_tot = [k for k, _ in parts_big].index("total")
    assert d_big["total"] == sum(v for _, v in parts_big[:idx_tot])
    assert d_big["checkpoint copies"] < cap_bytes
    assert d_big["write volume"] < cap_bytes

    # 2. preflight cap check counts parallel partials and summary_lines prints it
    case = synth.case_2d(n_time=4)
    num = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    p = 2048
    init = _make_state(np.full(p, 5.0), np.full(p, 5.0), np.zeros(p),
                       np.full(p, _ALIVE, dtype=np.int8))
    tight_sec = dict(section_counts, max_memory_gb=16.0 / 1024.0)  # 16 MiB < 32 MiB
    st_tight = synth.stats_for(tight_sec, case, tmp_path / "tight", n_particles=p,
                               planned_steps=2, numerics=num)
    with pytest.raises(ValueError, match="parallel partials"):
        st_tight.preflight(state=init, mesh=case.mesh, mode=case.mode, numerics=num,
                           ds=case.ds, sim_time_start=None, start_time_idx=0,
                           file_times=case.file_times, n_time_total=4, on_exhausted="stop",
                           temporal_interp=True, dt=3600.0, direction=1, start_step_i=0,
                           n_steps=2, particle_offset=0, realization_id=0)

    ok_sec = dict(section_counts, max_memory_gb=1.0)
    st_ok = synth.stats_for(ok_sec, case, tmp_path / "ok", n_particles=p,
                            planned_steps=2, numerics=num)
    st_ok.preflight(state=init, mesh=case.mesh, mode=case.mode, numerics=num,
                    ds=case.ds, sim_time_start=None, start_time_idx=0,
                    file_times=case.file_times, n_time_total=4, on_exhausted="stop",
                    temporal_interp=True, dt=3600.0, direction=1, start_step_i=0,
                    n_steps=2, particle_offset=0, realization_id=0)
    assert dict(st_ok.memory)["parallel partials"] == cap_bytes
    assert any(f"parallel partials {format_bytes(cap_bytes)}" in ln
               for ln in st_ok.summary_lines())

    # 3. info_lines prints the parallel partials ceiling
    cfg = AppConfig(mode=case.mode, numerics=num, mesh=MeshConfig(type="fesom2"),
                    time=TimeConfig(start_time_idx=0, n_steps=2),
                    data=DataConfig(output_path=str(tmp_path / "traj.nc")),
                    statistics=parsed_c)
    ilines = info_lines(cfg, case.ds)
    assert any("parallel partials:" in ln and f"{cap_bytes} B" in ln for ln in ilines), ilines

    # 4. AgeMoments.scratch_bytes counts the 67 B striped scratch with and without across
    sec_am = {
        "items": [{"name": "disp", "type": "age_moments", "by": [],
                   "ages_days": [1.0 / 24.0], "displacement": True}],
    }
    cfg_am = AppConfig(mode=case.mode, numerics=num, mesh=MeshConfig(type="fesom2"),
                       time=TimeConfig(start_time_idx=0, n_steps=2),
                       data=DataConfig(output_path=str(tmp_path / "am.nc")),
                       statistics=parse_statistics(sec_am, tmp_path))
    st_am = build_statistics_set(cfg_am, case.mesh, case.ds, n_particles=100,
                                 planned_steps=2, particle_offset=0)
    assert st_am.item("disp").scratch_bytes(100) == 67 * 100
