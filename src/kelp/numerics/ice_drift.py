"""Pure sea-ice drift: the concentration-masked interpolation and the 2-D ice step.

A particle in pure-ice mode moves with the model's ice velocity, interpolated
with a concentration mask (``masked_uv``):

- a stencil node is valid when its concentration ``A``, ``u`` and ``v`` are
  finite and ``A >= floor`` (inclusive, as the sea-ice model's own test);
- the barycentric (triangle) or Wachspress (quad) weights are clamped at zero
  and renormalised over the valid nodes, so the masked value always lies
  between the valid nodes' values;
- no valid node: the velocity is zero and the stage is *all-masked*.

The concentration at the point (``conc_at``) uses every finite node, zeros
included (the linear concentration field); no finite node: not valid (counted
as ice-free by the stop rule), value 0.

The geometry (containment, compacted vertex ring, centroid-anchored
projection, polygon weights) and the per-vertex time blend are those of
:func:`kelp.numerics.interpolate._interp_barycentric_core_tinterp`, expression
for expression; ``u``, ``v`` and ``A`` are blended alike, so the mask sees the
concentration at the stage time.  The step kernels (Euler, RK2, RK4) evaluate
every stage at the positions and times of the fused barycentric kernels of
:mod:`kelp.numerics.integrators`:

- an outside stage ends the particle's step at once (position reverted,
  ``OUTSIDE``, ``INTERPOLATION_FAILED``);
- an all-masked stage adds zero velocity and the stages go on; when any stage
  was all-masked and none outside, the position is reverted, the status kept
  and the scratch flag ``all_masked`` set;
- otherwise the arrival gets the containment check of the fused kernels
  (outside: reverted, ``OUTSIDE``, ``OUT_OF_BOUNDS``).

Discrete mode reads every stage from the end-of-step record (the next record,
or the step's own record when there is none).  The step-start concentration
(``conc0``) comes from the step-start field.  No random numbers and no
cross-particle reductions: thread count and sharding cannot change a result.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

try:
    from numba import njit, prange
    HAS_NUMBA = True
except ImportError:  # pragma: no cover - the package depends on numba
    HAS_NUMBA = False

    def njit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator

    def prange(*args, **kwargs):
        return range(*args)

from ..core.geometry import DEG2RAD, METERS_PER_DEG_LAT
from ..core.mesh import (
    _find_containing_element_local,
    _polygon_weights,
    _require_node_xyz,
    grid_hash_dense_for_elements,
)
from ..core.particles import ParticleState
from .integrators import (
    _FR_INTERP,
    _FR_OOB,
    _exact_nearest_on,
    _fused_site_anchor,
    _merge_fused_failure,
    _mesh_gh_args,
    _validate_time_aware_inputs,
    _validate_time_aware_kwargs,
)

_SLM = METERS_PER_DEG_LAT

#: per-stage time fractions of the step, by integrator order
_STAGE_C = {1: (0.0,), 2: (0.0, 0.5), 4: (0.0, 0.5, 0.5, 1.0)}


# ---------------------------------------------------------------------------
# masked_uv and conc_at
# ---------------------------------------------------------------------------

@njit(cache=True)
def _masked_combine(w, u, v, A, nv, floor, time_dir):
    """The concentration mask and the concentration at the point on given
    weights.

    ``w`` the raw polygon weights, ``u``, ``v``, ``A`` the vertex values
    already blended in time and scaled; slots ``0 .. nv - 1``.  Valid node:
    ``A``, ``u``, ``v`` finite and ``A >= floor``; weight ``max(w, 0)`` on a
    valid node, else 0.  Sums run in ring order; a padded slot (weight 0,
    ``A`` NaN) adds ``+0.0`` to every sum.

    Returns ``(U, V, all_masked, A_p, A_ok)``: ``U``, ``V`` multiplied by
    ``time_dir`` and 0 when no node is valid (``all_masked``); ``A_p`` the
    concentration over the finite nodes, 0 when there is none
    (``A_ok`` false).
    """
    W = 0.0
    su = 0.0
    sv = 0.0
    Wf = 0.0
    sa = 0.0
    for k in range(nv):
        Ak = A[k]
        uk = u[k]
        vk = v[k]
        lam = w[k]
        lam_c = lam if lam > 0.0 else 0.0
        fin_a = math.isfinite(Ak)
        m = (fin_a and math.isfinite(uk) and math.isfinite(vk)
             and (Ak if fin_a else 0.0) >= floor)
        wk = lam_c if m else 0.0
        W += wk
        su += wk * (uk if m else 0.0)
        sv += wk * (vk if m else 0.0)
        wf = lam_c if fin_a else 0.0
        Wf += wf
        sa += wf * (Ak if fin_a else 0.0)
    has = W > 0.0
    D = W if has else 1.0
    U = time_dir * (su / D if has else 0.0)
    V = time_dir * (sv / D if has else 0.0)
    a_ok = Wf > 0.0
    Df = Wf if a_ok else 1.0
    A_p = sa / Df if a_ok else 0.0
    return U, V, not has, A_p, a_ok


@njit(cache=True)
def _masked_bary_elem(xp, yp, nn_node, time_dir, alpha0, alpha,
                      node_to_elems, node_to_elems_count,
                      elem_nodes, nodes_lon, nodes_lat,
                      u_a, v_a, u_b, v_b, u_t, v_t, A_a, A_b, A_t,
                      scale, floor, r_earth):
    """Masked ice velocity and concentration at one point.

    Geometry and time blend of
    :func:`kelp.numerics.interpolate._interp_barycentric_core_tinterp`
    (containment around ``nn_node``, compacted vertex ring, centroid-anchored
    metric projection, ``_polygon_weights``; per vertex the two-level blend
    with the endpoint shortcuts ``alpha < 1e-12``, ``alpha > 1 - 1e-12``,
    ``alpha0 == 0``), applied to ``u``, ``v`` and ``A`` alike; then
    ``A_k = A_blend * scale`` and :func:`_masked_combine`.

    Returns ``(elem, U, V, ok, all_masked, A_p, A_ok)``; no containing
    element, fewer than three vertices or degenerate weights:
    ``(-1, 0, 0, False, False, 0, False)``.
    """
    elem_id, in_dom = _find_containing_element_local(
        xp, yp, nn_node, node_to_elems, node_to_elems_count,
        elem_nodes, nodes_lon, nodes_lat)
    if not in_dom:
        return -1, 0.0, 0.0, False, False, 0.0, False
    max_v = elem_nodes.shape[1]
    verts = np.empty(max_v, dtype=np.int64)
    nv = 0
    for k in range(max_v):
        nd = int(elem_nodes[elem_id, k])
        if nd < 0:
            continue
        if nv > 0 and nd == verts[0]:
            continue          # FESOM-C tri stored as quad repeats vertex 0
        verts[nv] = nd
        nv += 1
    if nv < 3:
        return -1, 0.0, 0.0, False, False, 0.0, False
    DEG2R = 0.017453292519943295
    R = r_earth
    lon_ref = nodes_lon[verts[0]]
    dsum = 0.0; lat0 = 0.0
    for k in range(nv):
        dsum += ((nodes_lon[verts[k]] - lon_ref + 180.0) % 360.0) - 180.0
        lat0 += nodes_lat[verts[k]]
    lon0 = lon_ref + dsum / nv
    lat0 /= nv
    cosl = np.cos(lat0 * DEG2R)
    vx = np.empty(nv); vy = np.empty(nv)
    for k in range(nv):
        dlon = ((nodes_lon[verts[k]] - lon0 + 180.0) % 360.0) - 180.0
        vx[k] = dlon * DEG2R * R * cosl
        vy[k] = (nodes_lat[verts[k]] - lat0) * DEG2R * R
    dlon_p = ((xp - lon0 + 180.0) % 360.0) - 180.0
    px = dlon_p * DEG2R * R * cosl
    py = (yp - lat0) * DEG2R * R
    w = _polygon_weights(px, py, vx, vy, nv)
    if w[0] == -1.0:
        return -1, 0.0, 0.0, False, False, 0.0, False
    beta0 = 1.0 - alpha0
    beta = 1.0 - alpha
    un = np.empty(nv); vn = np.empty(nv); an = np.empty(nv)
    for k in range(nv):
        nd = verts[k]
        if alpha < 1e-12:
            if alpha0 == 0.0:
                uk = u_a[nd]
                vk = v_a[nd]
                ak = A_a[nd]
            else:
                uk = beta0 * u_a[nd] + alpha0 * u_b[nd]
                vk = beta0 * v_a[nd] + alpha0 * v_b[nd]
                ak = A_a[nd] + alpha0 * (A_b[nd] - A_a[nd])
        elif alpha > 1.0 - 1e-12:
            uk = u_t[nd]
            vk = v_t[nd]
            ak = A_t[nd]
        elif alpha0 == 0.0:
            uk = beta * u_a[nd] + alpha * u_t[nd]
            vk = beta * v_a[nd] + alpha * v_t[nd]
            ak = A_a[nd] + alpha * (A_t[nd] - A_a[nd])
        else:
            ua0 = beta0 * u_a[nd] + alpha0 * u_b[nd]
            va0 = beta0 * v_a[nd] + alpha0 * v_b[nd]
            aa0 = A_a[nd] + alpha0 * (A_b[nd] - A_a[nd])
            uk = beta * ua0 + alpha * u_t[nd]
            vk = beta * va0 + alpha * v_t[nd]
            ak = aa0 + alpha * (A_t[nd] - aa0)
        un[k] = uk
        vn[k] = vk
        an[k] = ak * scale
    U, V, all_masked, A_p, a_ok = _masked_combine(
        w, un, vn, an, nv, floor, time_dir)
    return elem_id, U, V, True, all_masked, A_p, a_ok


@njit(cache=True)
def _masked_bary_core(xp, yp, nn_node, time_dir, alpha0, alpha,
                      node_to_elems, node_to_elems_count,
                      elem_nodes, nodes_lon, nodes_lat,
                      u_a, v_a, u_b, v_b, u_t, v_t, A_a, A_b, A_t,
                      scale, floor, r_earth):
    """:func:`_masked_bary_elem` without the element:
    ``(U, V, ok, all_masked, A_p, A_ok)``."""
    _, U, V, ok, all_masked, A_p, a_ok = _masked_bary_elem(
        xp, yp, nn_node, time_dir, alpha0, alpha,
        node_to_elems, node_to_elems_count,
        elem_nodes, nodes_lon, nodes_lat,
        u_a, v_a, u_b, v_b, u_t, v_t, A_a, A_b, A_t,
        scale, floor, r_earth)
    return U, V, ok, all_masked, A_p, a_ok


# ---------------------------------------------------------------------------
# The step kernels
# ---------------------------------------------------------------------------

@njit(cache=True)
def _ice_conc0(i, lon0, lat0, node_i, time_dir,
               node_to_elems, node_to_elems_count,
               elem_nodes, nodes_lon, nodes_lat,
               us_a, vs_a, As_a, us_b, vs_b, As_b, alpha_s0,
               scale, floor, r_earth, conc0_out, conc0_ok_out):
    """Concentration at the step-start position on the step-start field."""
    _, _, _, _, A_p, a_ok = _masked_bary_core(
        lon0, lat0, node_i, time_dir, alpha_s0, 0.0,
        node_to_elems, node_to_elems_count,
        elem_nodes, nodes_lon, nodes_lat,
        us_a, vs_a, us_b, vs_b, us_a, vs_a, As_a, As_b, As_a,
        scale, floor, r_earth)
    conc0_out[i] = A_p
    conc0_ok_out[i] = 1 if a_ok else 0


@njit(parallel=True, cache=True)
def _ice_euler_2d(
    P, lons, lats, alive_mask, status_in,
    gh_offsets, gh_node_ids, gh_cell_size, gh_lon_min, gh_lat_min,
    gh_nx, gh_ny, gh_wrap_lon, gh_far_rows,
    node_to_elems_count, node_to_elems,
    elem_nodes, nodes_lon, nodes_lat, node_xyz,
    u_a, v_a, u_b, v_b, u_t, v_t, alpha0,
    alpha_k1,
    dt, time_dir, r_earth,
    lon_out, lat_out, status_out, nn_out, U_out, V_out, fr_out, exact,
    A_a, A_b, A_t, scale, floor,
    us_a, vs_a, As_a, us_b, vs_b, As_b, alpha_s0,
    all_masked_out, outside_out, conc0_out, conc0_ok_out,
):
    """Euler ice step, 2-D, node layout: one masked stage at the start, the
    update with the start latitude's metric, the arrival check."""
    ALIVE = 1
    OUTSIDE = 3
    for i in prange(P):
        if not alive_mask[i]:
            lon_out[i] = lons[i]
            lat_out[i] = lats[i]
            status_out[i] = status_in[i]
            continue
        lon0 = lons[i]
        lat0 = lats[i]
        node_i = _fused_site_anchor(
            lon0, lat0,
            gh_offsets, gh_node_ids, gh_cell_size,
            gh_lon_min, gh_lat_min, gh_nx, gh_ny, gh_wrap_lon,
            nodes_lon, nodes_lat, node_xyz, exact, gh_far_rows,
        )
        _ice_conc0(i, lon0, lat0, node_i, time_dir,
                   node_to_elems, node_to_elems_count,
                   elem_nodes, nodes_lon, nodes_lat,
                   us_a, vs_a, As_a, us_b, vs_b, As_b, alpha_s0,
                   scale, floor, r_earth, conc0_out, conc0_ok_out)

        U1, V1, ok1, am1, _, _ = _masked_bary_core(
            lon0, lat0, node_i, time_dir, alpha0, alpha_k1,
            node_to_elems, node_to_elems_count,
            elem_nodes, nodes_lon, nodes_lat,
            u_a, v_a, u_b, v_b, u_t, v_t, A_a, A_b, A_t,
            scale, floor, r_earth)
        U_out[i] = U1
        V_out[i] = V1
        if not ok1:
            lon_out[i] = lon0; lat_out[i] = lat0
            status_out[i] = OUTSIDE
            fr_out[i] = _FR_INTERP; nn_out[i] = node_i
            outside_out[i] = 1
            continue
        if am1:
            lon_out[i] = lon0; lat_out[i] = lat0
            status_out[i] = status_in[i]
            nn_out[i] = node_i
            all_masked_out[i] = 1
            continue

        z0 = math.cos(lat0 * DEG2RAD) * _SLM
        if z0 < 1.0:
            z0 = 1.0
        lon_new = lon0 + dt * U1 / z0
        lat_new = lat0 + dt * V1 / _SLM
        lon_new = ((lon_new + 180.0) % 360.0) - 180.0
        if lat_new > 90.0:
            lat_new = 90.0
        elif lat_new < -90.0:
            lat_new = -90.0

        nn_new = _fused_site_anchor(
            lon_new, lat_new,
            gh_offsets, gh_node_ids, gh_cell_size,
            gh_lon_min, gh_lat_min, gh_nx, gh_ny, gh_wrap_lon,
            nodes_lon, nodes_lat, node_xyz, exact, gh_far_rows,
        )
        _, in_dom = _find_containing_element_local(
            lon_new, lat_new, nn_new,
            node_to_elems, node_to_elems_count,
            elem_nodes, nodes_lon, nodes_lat,
        )
        if not in_dom:
            lon_out[i] = lon0; lat_out[i] = lat0
            status_out[i] = OUTSIDE
            fr_out[i] = _FR_OOB; nn_out[i] = node_i
            outside_out[i] = 1
        else:
            lon_out[i] = lon_new; lat_out[i] = lat_new
            status_out[i] = ALIVE
            nn_out[i] = nn_new


@njit(parallel=True, cache=True)
def _ice_rk2_2d(
    P, lons, lats, alive_mask, status_in,
    gh_offsets, gh_node_ids, gh_cell_size, gh_lon_min, gh_lat_min,
    gh_nx, gh_ny, gh_wrap_lon, gh_far_rows,
    node_to_elems_count, node_to_elems,
    elem_nodes, nodes_lon, nodes_lat, node_xyz,
    u_a, v_a, u_b, v_b, u_t, v_t, alpha0,
    alpha_k1, alpha_k2,
    dt, time_dir, r_earth,
    lon_out, lat_out, status_out, nn_out, U_out, V_out, fr_out, exact,
    A_a, A_b, A_t, scale, floor,
    us_a, vs_a, As_a, us_b, vs_b, As_b, alpha_s0,
    all_masked_out, outside_out, conc0_out, conc0_ok_out,
):
    """RK2 (midpoint) ice step, 2-D, node layout; stages, metric, wrap and
    clamp of ``_fused_rk2_step_2d_bary_tinterp``."""
    ALIVE = 1
    OUTSIDE = 3
    for i in prange(P):
        if not alive_mask[i]:
            lon_out[i] = lons[i]
            lat_out[i] = lats[i]
            status_out[i] = status_in[i]
            continue
        lon0 = lons[i]
        lat0 = lats[i]
        node_i = _fused_site_anchor(
            lon0, lat0,
            gh_offsets, gh_node_ids, gh_cell_size,
            gh_lon_min, gh_lat_min, gh_nx, gh_ny, gh_wrap_lon,
            nodes_lon, nodes_lat, node_xyz, exact, gh_far_rows,
        )
        _ice_conc0(i, lon0, lat0, node_i, time_dir,
                   node_to_elems, node_to_elems_count,
                   elem_nodes, nodes_lon, nodes_lat,
                   us_a, vs_a, As_a, us_b, vs_b, As_b, alpha_s0,
                   scale, floor, r_earth, conc0_out, conc0_ok_out)

        # K1 at (lon, lat), time alpha_k1
        U1, V1, ok1, am1, _, _ = _masked_bary_core(
            lon0, lat0, node_i, time_dir, alpha0, alpha_k1,
            node_to_elems, node_to_elems_count,
            elem_nodes, nodes_lon, nodes_lat,
            u_a, v_a, u_b, v_b, u_t, v_t, A_a, A_b, A_t,
            scale, floor, r_earth)
        U_out[i] = U1
        V_out[i] = V1
        if not ok1:
            lon_out[i] = lon0; lat_out[i] = lat0
            status_out[i] = OUTSIDE
            fr_out[i] = _FR_INTERP; nn_out[i] = node_i
            outside_out[i] = 1
            continue

        z0 = math.cos(lat0 * DEG2RAD) * _SLM
        if z0 < 1.0:
            z0 = 1.0
        lon_mid = lon0 + 0.5 * dt * U1 / z0
        lat_mid = lat0 + 0.5 * dt * V1 / _SLM
        lon_mid = ((lon_mid + 180.0) % 360.0) - 180.0
        if lat_mid > 90.0:
            lat_mid = 90.0
        elif lat_mid < -90.0:
            lat_mid = -90.0

        nn_mid = _fused_site_anchor(
            lon_mid, lat_mid,
            gh_offsets, gh_node_ids, gh_cell_size,
            gh_lon_min, gh_lat_min, gh_nx, gh_ny, gh_wrap_lon,
            nodes_lon, nodes_lat, node_xyz, exact, gh_far_rows,
        )
        # K2 at (lon_mid, lat_mid), time alpha_k2
        U2, V2, ok2, am2, _, _ = _masked_bary_core(
            lon_mid, lat_mid, nn_mid, time_dir, alpha0, alpha_k2,
            node_to_elems, node_to_elems_count,
            elem_nodes, nodes_lon, nodes_lat,
            u_a, v_a, u_b, v_b, u_t, v_t, A_a, A_b, A_t,
            scale, floor, r_earth)
        if not ok2:
            lon_out[i] = lon0; lat_out[i] = lat0
            status_out[i] = OUTSIDE
            fr_out[i] = _FR_INTERP; nn_out[i] = node_i
            outside_out[i] = 1
            continue
        if am1 or am2:
            lon_out[i] = lon0; lat_out[i] = lat0
            status_out[i] = status_in[i]
            nn_out[i] = node_i
            all_masked_out[i] = 1
            continue

        z0m = math.cos(lat_mid * DEG2RAD) * _SLM
        if z0m < 1.0:
            z0m = 1.0
        lon_new = lon0 + dt * U2 / z0m
        lat_new = lat0 + dt * V2 / _SLM
        lon_new = ((lon_new + 180.0) % 360.0) - 180.0
        if lat_new > 90.0:
            lat_new = 90.0
        elif lat_new < -90.0:
            lat_new = -90.0

        nn_new = _fused_site_anchor(
            lon_new, lat_new,
            gh_offsets, gh_node_ids, gh_cell_size,
            gh_lon_min, gh_lat_min, gh_nx, gh_ny, gh_wrap_lon,
            nodes_lon, nodes_lat, node_xyz, exact, gh_far_rows,
        )
        _, in_dom = _find_containing_element_local(
            lon_new, lat_new, nn_new,
            node_to_elems, node_to_elems_count,
            elem_nodes, nodes_lon, nodes_lat,
        )
        if not in_dom:
            lon_out[i] = lon0; lat_out[i] = lat0
            status_out[i] = OUTSIDE
            fr_out[i] = _FR_OOB; nn_out[i] = node_i
            outside_out[i] = 1
        else:
            lon_out[i] = lon_new; lat_out[i] = lat_new
            status_out[i] = ALIVE
            nn_out[i] = nn_new


@njit(parallel=True, cache=True)
def _ice_rk4_2d(
    P, lons, lats, alive_mask, status_in,
    gh_offsets, gh_node_ids, gh_cell_size, gh_lon_min, gh_lat_min,
    gh_nx, gh_ny, gh_wrap_lon, gh_far_rows,
    node_to_elems_count, node_to_elems,
    elem_nodes, nodes_lon, nodes_lat, node_xyz,
    u_a, v_a, u_b, v_b, u_t, v_t, alpha0,
    alpha_k1, alpha_k2, alpha_k3, alpha_k4,
    dt, time_dir, r_earth,
    lon_out, lat_out, status_out, nn_out, U_out, V_out, fr_out, exact,
    A_a, A_b, A_t, scale, floor,
    us_a, vs_a, As_a, us_b, vs_b, As_b, alpha_s0,
    all_masked_out, outside_out, conc0_out, conc0_ok_out,
):
    """RK4 ice step, 2-D, node layout; stages, metric, wrap and clamp of
    ``_fused_rk4_step_2d_bary_tinterp``."""
    ALIVE = 1
    OUTSIDE = 3
    for i in prange(P):
        if not alive_mask[i]:
            lon_out[i] = lons[i]
            lat_out[i] = lats[i]
            status_out[i] = status_in[i]
            continue
        lon0 = lons[i]
        lat0 = lats[i]
        node_i = _fused_site_anchor(
            lon0, lat0,
            gh_offsets, gh_node_ids, gh_cell_size,
            gh_lon_min, gh_lat_min, gh_nx, gh_ny, gh_wrap_lon,
            nodes_lon, nodes_lat, node_xyz, exact, gh_far_rows,
        )
        _ice_conc0(i, lon0, lat0, node_i, time_dir,
                   node_to_elems, node_to_elems_count,
                   elem_nodes, nodes_lon, nodes_lat,
                   us_a, vs_a, As_a, us_b, vs_b, As_b, alpha_s0,
                   scale, floor, r_earth, conc0_out, conc0_ok_out)

        # K1 at (lon0, lat0), time alpha_k1
        U1, V1, ok1, am1, _, _ = _masked_bary_core(
            lon0, lat0, node_i, time_dir, alpha0, alpha_k1,
            node_to_elems, node_to_elems_count,
            elem_nodes, nodes_lon, nodes_lat,
            u_a, v_a, u_b, v_b, u_t, v_t, A_a, A_b, A_t,
            scale, floor, r_earth)
        U_out[i] = U1
        V_out[i] = V1
        if not ok1:
            lon_out[i] = lon0; lat_out[i] = lat0
            status_out[i] = OUTSIDE
            fr_out[i] = _FR_INTERP; nn_out[i] = node_i
            outside_out[i] = 1
            continue
        z0_1 = math.cos(lat0 * DEG2RAD) * _SLM
        if z0_1 < 1.0:
            z0_1 = 1.0
        dlon1 = dt * U1 / z0_1
        dlat1 = dt * V1 / _SLM

        # K2 at (lon0 + dlon1/2, lat0 + dlat1/2), time alpha_k2
        lon2 = ((lon0 + 0.5 * dlon1) + 180.0) % 360.0 - 180.0
        lat2 = lat0 + 0.5 * dlat1
        if lat2 > 90.0: lat2 = 90.0
        elif lat2 < -90.0: lat2 = -90.0
        nn2 = _fused_site_anchor(
            lon2, lat2,
            gh_offsets, gh_node_ids, gh_cell_size,
            gh_lon_min, gh_lat_min, gh_nx, gh_ny, gh_wrap_lon,
            nodes_lon, nodes_lat, node_xyz, exact, gh_far_rows,
        )
        U2, V2, ok2, am2, _, _ = _masked_bary_core(
            lon2, lat2, nn2, time_dir, alpha0, alpha_k2,
            node_to_elems, node_to_elems_count,
            elem_nodes, nodes_lon, nodes_lat,
            u_a, v_a, u_b, v_b, u_t, v_t, A_a, A_b, A_t,
            scale, floor, r_earth)
        if not ok2:
            lon_out[i] = lon0; lat_out[i] = lat0
            status_out[i] = OUTSIDE
            fr_out[i] = _FR_INTERP; nn_out[i] = node_i
            outside_out[i] = 1
            continue
        z0_2 = math.cos(lat2 * DEG2RAD) * _SLM
        if z0_2 < 1.0: z0_2 = 1.0
        dlon2 = dt * U2 / z0_2
        dlat2 = dt * V2 / _SLM

        # K3 at (lon0 + dlon2/2, lat0 + dlat2/2), time alpha_k3
        lon3 = ((lon0 + 0.5 * dlon2) + 180.0) % 360.0 - 180.0
        lat3 = lat0 + 0.5 * dlat2
        if lat3 > 90.0: lat3 = 90.0
        elif lat3 < -90.0: lat3 = -90.0
        nn3 = _fused_site_anchor(
            lon3, lat3,
            gh_offsets, gh_node_ids, gh_cell_size,
            gh_lon_min, gh_lat_min, gh_nx, gh_ny, gh_wrap_lon,
            nodes_lon, nodes_lat, node_xyz, exact, gh_far_rows,
        )
        U3, V3, ok3, am3, _, _ = _masked_bary_core(
            lon3, lat3, nn3, time_dir, alpha0, alpha_k3,
            node_to_elems, node_to_elems_count,
            elem_nodes, nodes_lon, nodes_lat,
            u_a, v_a, u_b, v_b, u_t, v_t, A_a, A_b, A_t,
            scale, floor, r_earth)
        if not ok3:
            lon_out[i] = lon0; lat_out[i] = lat0
            status_out[i] = OUTSIDE
            fr_out[i] = _FR_INTERP; nn_out[i] = node_i
            outside_out[i] = 1
            continue
        z0_3 = math.cos(lat3 * DEG2RAD) * _SLM
        if z0_3 < 1.0: z0_3 = 1.0
        dlon3 = dt * U3 / z0_3
        dlat3 = dt * V3 / _SLM

        # K4 at (lon0 + dlon3, lat0 + dlat3), time alpha_k4
        lon4 = ((lon0 + dlon3) + 180.0) % 360.0 - 180.0
        lat4 = lat0 + dlat3
        if lat4 > 90.0: lat4 = 90.0
        elif lat4 < -90.0: lat4 = -90.0
        nn4 = _fused_site_anchor(
            lon4, lat4,
            gh_offsets, gh_node_ids, gh_cell_size,
            gh_lon_min, gh_lat_min, gh_nx, gh_ny, gh_wrap_lon,
            nodes_lon, nodes_lat, node_xyz, exact, gh_far_rows,
        )
        U4, V4, ok4, am4, _, _ = _masked_bary_core(
            lon4, lat4, nn4, time_dir, alpha0, alpha_k4,
            node_to_elems, node_to_elems_count,
            elem_nodes, nodes_lon, nodes_lat,
            u_a, v_a, u_b, v_b, u_t, v_t, A_a, A_b, A_t,
            scale, floor, r_earth)
        if not ok4:
            lon_out[i] = lon0; lat_out[i] = lat0
            status_out[i] = OUTSIDE
            fr_out[i] = _FR_INTERP; nn_out[i] = node_i
            outside_out[i] = 1
            continue
        if am1 or am2 or am3 or am4:
            lon_out[i] = lon0; lat_out[i] = lat0
            status_out[i] = status_in[i]
            nn_out[i] = node_i
            all_masked_out[i] = 1
            continue
        z0_4 = math.cos(lat4 * DEG2RAD) * _SLM
        if z0_4 < 1.0: z0_4 = 1.0
        dlon4 = dt * U4 / z0_4
        dlat4 = dt * V4 / _SLM

        # Weighted average
        dlon = (dlon1 + 2.0 * dlon2 + 2.0 * dlon3 + dlon4) / 6.0
        dlat = (dlat1 + 2.0 * dlat2 + 2.0 * dlat3 + dlat4) / 6.0
        lon_new = ((lon0 + dlon) + 180.0) % 360.0 - 180.0
        lat_new = lat0 + dlat
        if lat_new > 90.0: lat_new = 90.0
        elif lat_new < -90.0: lat_new = -90.0

        nn_new = _fused_site_anchor(
            lon_new, lat_new,
            gh_offsets, gh_node_ids, gh_cell_size,
            gh_lon_min, gh_lat_min, gh_nx, gh_ny, gh_wrap_lon,
            nodes_lon, nodes_lat, node_xyz, exact, gh_far_rows,
        )
        _, in_dom = _find_containing_element_local(
            lon_new, lat_new, nn_new,
            node_to_elems, node_to_elems_count,
            elem_nodes, nodes_lon, nodes_lat,
        )
        if not in_dom:
            lon_out[i] = lon0; lat_out[i] = lat0
            status_out[i] = OUTSIDE
            fr_out[i] = _FR_OOB; nn_out[i] = node_i
            outside_out[i] = 1
        else:
            lon_out[i] = lon_new; lat_out[i] = lat_new
            status_out[i] = ALIVE
            nn_out[i] = nn_new


_KERNELS = {1: _ice_euler_2d, 2: _ice_rk2_2d, 4: _ice_rk4_2d}


# ---------------------------------------------------------------------------
# The end-of-step evaluation
# ---------------------------------------------------------------------------

@njit(parallel=True, cache=True)
def ice_post_eval(P, lons, lats, nn, run_mask,
                  node_to_elems, node_to_elems_count,
                  elem_nodes, nodes_lon, nodes_lat,
                  u_a, v_a, u_b, v_b, u_t, v_t, A_a, A_b, A_t,
                  alpha0, alpha, scale, floor, time_dir, r_earth,
                  elem_is_coastal,
                  out_conc, out_conc_ok, out_speed, out_coastal):
    """Concentration, ice speed and the coastal flag at the step end.

    For every particle with ``run_mask`` set: the masked core at
    ``(lons, lats)`` from the anchor ``nn`` on the given fields at
    ``(alpha0, alpha)``; ``out_conc`` the concentration at the point (0 where
    not valid), ``out_conc_ok`` its validity, ``out_speed`` ``hypot(U, V)``
    (0 when all-masked), ``out_coastal`` the coastal flag of the containing
    element.  No containing element, no anchor (``nn < 0``) or not in the
    mask: zeros.
    """
    for i in prange(P):
        out_conc[i] = 0.0
        out_conc_ok[i] = 0
        out_speed[i] = 0.0
        out_coastal[i] = 0
        if not run_mask[i] or nn[i] < 0:
            continue
        elem, U, V, ok, _, A_p, a_ok = _masked_bary_elem(
            lons[i], lats[i], nn[i], time_dir, alpha0, alpha,
            node_to_elems, node_to_elems_count,
            elem_nodes, nodes_lon, nodes_lat,
            u_a, v_a, u_b, v_b, u_t, v_t, A_a, A_b, A_t,
            scale, floor, r_earth)
        if not ok:
            continue
        out_conc[i] = A_p
        out_conc_ok[i] = 1 if a_ok else 0
        out_speed[i] = math.hypot(U, V)
        out_coastal[i] = 1 if elem_is_coastal[elem] else 0


# ---------------------------------------------------------------------------
# Python side: the scratch, the field selection and the step
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class IceStepArgs:
    """What the ice step needs besides the velocity fields.

    ``conc_name`` the concentration variable among the fields' ``scalars``;
    ``floor`` the validity floor of a node (inclusive); ``scale`` 1.0 for a
    fraction, 0.01 for percent; ``discrete`` the run's time mode.  The
    scratch arrays (length ``P``) are zeroed and filled by every step:
    ``all_masked`` (uint8: a stage had no valid node, no stage was outside),
    ``outside`` (uint8: a stage or the arrival left the mesh), ``conc0``
    (float64) and ``conc0_ok`` (uint8): the concentration at the step-start
    position on the step-start field.
    """
    conc_name: str
    floor: float
    scale: float
    discrete: bool
    all_masked: np.ndarray
    outside: np.ndarray
    conc0: np.ndarray
    conc0_ok: np.ndarray

    @classmethod
    def make(cls, n_particles: int, conc_name: str, floor: float,
             scale: float, discrete: bool) -> "IceStepArgs":
        """Arguments with zeroed scratch arrays for ``n_particles``."""
        P = int(n_particles)
        if P < 0:
            raise ValueError(f"n_particles must be >= 0, got {n_particles}")
        if not (math.isfinite(float(floor)) and math.isfinite(float(scale))
                and float(scale) > 0.0):
            raise ValueError(
                f"ice floor and scale must be finite, scale > 0 "
                f"(got floor={floor!r}, scale={scale!r})")
        return cls(conc_name=str(conc_name), floor=float(floor),
                   scale=float(scale), discrete=bool(discrete),
                   all_masked=np.zeros(P, dtype=np.uint8),
                   outside=np.zeros(P, dtype=np.uint8),
                   conc0=np.zeros(P, dtype=np.float64),
                   conc0_ok=np.zeros(P, dtype=np.uint8))


def _conc_of(field, conc_name: str) -> np.ndarray:
    scalars = getattr(field, "scalars", None)
    if not scalars or conc_name not in scalars:
        raise ValueError(
            f"the ice concentration {conc_name!r} is not among the "
            f"velocity field's scalars ({sorted(scalars or {})}); "
            "read it with the field (mode.sample_vars / the reader's "
            "extra variables)")
    return scalars[conc_name]


def _node_arrays(field, conc_name: str):
    if getattr(field, "uv_layout", "element") != "node":
        raise ValueError(
            "the ice step needs node-layout velocities, got "
            f"{getattr(field, 'uv_layout', 'element')!r}")
    u, v, A = field.u, field.v, _conc_of(field, conc_name)
    for name, arr in (("u", u), ("v", v), (conc_name, A)):
        if arr.ndim != 1:
            raise ValueError(
                f"the ice step is 2-D: {name} has shape {arr.shape}")
    return u, v, A


def _ice_fields(vel, vel_next, conc_name: str, *, discrete: bool,
                start: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray,
                                      np.ndarray, np.ndarray, np.ndarray,
                                      np.ndarray, np.ndarray, np.ndarray,
                                      float]:
    """The fields a kernel blends: ``(u_a, v_a, A_a, u_b, v_b, A_b, u_t,
    v_t, A_t, alpha0)``.

    Interpolation mode: the raw bracket of a ``LazyLerpField``
    (``vel.vel_a``, ``vel.vel_b``, ``vel.alpha``) or ``(vel, vel, 0.0)`` for a
    plain field, the stage target ``vel_next`` (the bracket's first record
    when there is no next record); ``start`` changes nothing (the step start
    is the bracket at stage fraction 0).  Discrete mode: ``start=False`` the
    end-of-step record three times (``vel_next``, or ``vel`` when there is
    none), ``alpha0 = 0``; ``start=True`` the step's own record three times.
    Node layout only; ``A`` is ``field.scalars[conc_name]``.
    """
    if discrete:
        rec = vel if (start or vel_next is None) else vel_next
        u, v, A = _node_arrays(rec, conc_name)
        return u, v, A, u, v, A, u, v, A, 0.0
    va = getattr(vel, "vel_a", vel)
    vb = getattr(vel, "vel_b", vel)
    alpha0 = float(getattr(vel, "alpha", 0.0))
    target = vel_next if vel_next is not None else va
    u_a, v_a, A_a = _node_arrays(va, conc_name)
    u_b, v_b, A_b = _node_arrays(vb, conc_name)
    u_t, v_t, A_t = _node_arrays(target, conc_name)
    return u_a, v_a, A_a, u_b, v_b, A_b, u_t, v_t, A_t, alpha0


def _stage_alphas(order: int, discrete: bool, vel_next,
                  dt_to_next: Optional[float], dt: float):
    c = _STAGE_C[order]
    if discrete:
        return [1.0] * len(c)
    if vel_next is None:
        return [0.0] * len(c)
    return [float(ck) * dt / dt_to_next for ck in c]


def _anchor_exact(mesh) -> bool:
    """The anchors of the ocean path: in-kernel exact under
    ``mesh.exact_nearest``; otherwise the widened window where the density
    certificate proves it exact (the fused kernels), else the exact search
    (where the ocean path takes its exact unfused route)."""
    if _exact_nearest_on(mesh):
        return True
    return not grid_hash_dense_for_elements(mesh)


def ice_step_2d(state: ParticleState, vel, vel_next, dt_to_next, mesh,
                dt: float, time_dir: float, ice: IceStepArgs,
                order: int) -> ParticleState:
    """One 2-D ice step (Euler ``order=1``, RK2 ``2``, RK4 ``4``).

    Zeroes the scratch of ``ice``, picks the fields (:func:`_ice_fields`) and
    the stage fractions (interpolation mode ``c * dt / dt_to_next``, 0
    without a next record; discrete mode 1), runs the kernel on
    ``state.alive_mask`` and returns the new state with the stage-1 masked
    velocity as ``u``, ``v``.
    """
    if order not in _KERNELS:
        raise ValueError(f"ice step order must be 1, 2 or 4, got {order!r}")
    P = state.n_particles
    for name in ("all_masked", "outside", "conc0", "conc0_ok"):
        arr = getattr(ice, name)
        if arr.shape != (P,):
            raise ValueError(
                f"IceStepArgs.{name} has shape {arr.shape} for {P} particles")
    if ice.discrete:
        _validate_time_aware_kwargs(vel_next, dt_to_next)
    else:
        _validate_time_aware_inputs(vel, vel_next, dt_to_next, dt)
    fields = _ice_fields(vel, vel_next, ice.conc_name,
                         discrete=ice.discrete, start=False)
    start = _ice_fields(vel, vel_next, ice.conc_name,
                        discrete=ice.discrete, start=True)
    n_nodes = mesh.nodes_lon.shape[0]
    for arr in fields[:9] + start[:9]:
        if arr.shape[0] != n_nodes:
            raise ValueError(
                f"ice step: a field has {arr.shape[0]} values for {n_nodes} "
                "mesh nodes (not node layout?)")
    alphas = _stage_alphas(order, ice.discrete, vel_next, dt_to_next, dt)
    u_a, v_a, A_a, u_b, v_b, A_b, u_t, v_t, A_t, alpha0 = fields
    us_a, vs_a, As_a, us_b, vs_b, As_b, _, _, _, alpha_s0 = start

    ice.all_masked[:] = 0
    ice.outside[:] = 0
    ice.conc0[:] = 0.0
    ice.conc0_ok[:] = 0

    alive = state.alive_mask
    lon_out = state.lon.copy()
    lat_out = state.lat.copy()
    status_out = state.status.copy()
    nn_out = state.nearest_node.copy()
    U_out = np.zeros(P, dtype=np.float64)
    V_out = np.zeros(P, dtype=np.float64)
    fr_out = np.zeros(P, dtype=np.int8)

    _KERNELS[order](
        P, state.lon, state.lat, alive, state.status,
        *_mesh_gh_args(mesh),
        mesh.node_to_elems_count, mesh.node_to_elems,
        mesh.elem_nodes, mesh.nodes_lon, mesh.nodes_lat,
        _require_node_xyz(mesh),
        u_a, v_a, u_b, v_b, u_t, v_t, float(alpha0),
        *alphas,
        float(dt), float(time_dir), float(mesh.r_earth),
        lon_out, lat_out, status_out, nn_out, U_out, V_out, fr_out,
        _anchor_exact(mesh),
        A_a, A_b, A_t, float(ice.scale), float(ice.floor),
        us_a, vs_a, As_a, us_b, vs_b, As_b, float(alpha_s0),
        ice.all_masked, ice.outside, ice.conc0, ice.conc0_ok,
    )
    return state.replace(
        lon=lon_out, lat=lat_out, z=state.z.copy(),
        status=status_out, nearest_node=nn_out,
        u=U_out, v=V_out, w=None,
        failure_reason=_merge_fused_failure(state.failure_reason, fr_out),
    )
