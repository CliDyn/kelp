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
    _walk_update_elems,
)

_SLM = METERS_PER_DEG_LAT

#: per-stage time fractions of the step, by integrator order
_STAGE_C = {1: (0.0,), 2: (0.0, 0.5), 4: (0.0, 0.5, 0.5, 1.0)}

#: the concentration floor of a volume per area turned into a thickness,
#: ``h = m / max(A, 0.001)`` (FESOM2's own floor, ``ice_setup_step.F90:297``)
VOLUME_CONC_FLOOR = 0.001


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
def _stencil(xp, yp, nn_node, node_to_elems, node_to_elems_count,
             elem_nodes, nodes_lon, nodes_lat, r_earth):
    """The geometry of the masked stencil at one point.

    Containment around ``nn_node`` (``_find_containing_element_local``),
    the compacted vertex ring, the centroid-anchored metric projection and
    ``_polygon_weights``, expression for expression those of
    :func:`kelp.numerics.interpolate._interp_barycentric_core_tinterp`.

    Returns ``(elem, verts, nv, w)``: the containing element, its compacted
    vertices ``verts[:nv]`` and the raw polygon weights ``w[:nv]``; ``elem``
    is -1 (and ``nv`` 0) without a containing element, with fewer than three
    vertices or with degenerate weights.
    """
    elem_id, in_dom = _find_containing_element_local(
        xp, yp, nn_node, node_to_elems, node_to_elems_count,
        elem_nodes, nodes_lon, nodes_lat)
    max_v = elem_nodes.shape[1]
    verts = np.empty(max_v, dtype=np.int64)
    if not in_dom:
        return -1, verts, 0, np.zeros(max_v)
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
        return -1, verts, 0, np.zeros(max_v)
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
        return -1, verts, 0, w
    return elem_id, verts, nv, w


@njit(cache=True)
def _blend_vel(x_a, x_b, x_t, nd, alpha0, alpha):
    """One vertex of a velocity component at the stage time: the two-level
    blend of :func:`kelp.numerics.interpolate._interp_barycentric_core_tinterp`
    (``beta·x + alpha·y`` with the endpoint shortcuts ``alpha < 1e-12``,
    ``alpha > 1 - 1e-12``, ``alpha0 == 0``)."""
    if alpha < 1e-12:
        if alpha0 == 0.0:
            return x_a[nd]
        return (1.0 - alpha0) * x_a[nd] + alpha0 * x_b[nd]
    if alpha > 1.0 - 1e-12:
        return x_t[nd]
    if alpha0 == 0.0:
        return (1.0 - alpha) * x_a[nd] + alpha * x_t[nd]
    x0 = (1.0 - alpha0) * x_a[nd] + alpha0 * x_b[nd]
    return (1.0 - alpha) * x0 + alpha * x_t[nd]


@njit(cache=True)
def _blend_conc(x_a, x_b, x_t, nd, alpha0, alpha):
    """One vertex of the concentration (or the thickness) at the stage time:
    the same endpoint shortcuts as :func:`_blend_vel`, each blend written
    ``x0 + alpha·(x1 − x0)``, exact for equal records."""
    if alpha < 1e-12:
        if alpha0 == 0.0:
            return x_a[nd]
        return x_a[nd] + alpha0 * (x_b[nd] - x_a[nd])
    if alpha > 1.0 - 1e-12:
        return x_t[nd]
    if alpha0 == 0.0:
        return x_a[nd] + alpha * (x_t[nd] - x_a[nd])
    x0 = x_a[nd] + alpha0 * (x_b[nd] - x_a[nd])
    return x0 + alpha * (x_t[nd] - x0)


@njit(cache=True)
def _finite_combine(w, H, nv):
    """The ``conc_at`` value of the vertex values ``H`` on the raw weights
    ``w``: every finite node, zeros included, weight ``max(w, 0)``,
    renormalised; ``(value, ok)``, ``(0, False)`` without a finite node."""
    Wf = 0.0
    s = 0.0
    for k in range(nv):
        Hk = H[k]
        lam = w[k]
        lam_c = lam if lam > 0.0 else 0.0
        fin = math.isfinite(Hk)
        wf = lam_c if fin else 0.0
        Wf += wf
        s += wf * (Hk if fin else 0.0)
    ok = Wf > 0.0
    D = Wf if ok else 1.0
    return (s / D if ok else 0.0), ok


@njit(cache=True)
def _thick_of(hm, hm_ok, A_p, a_ok, h_volume):
    """The thickness from its ``conc_at`` sample ``hm``: itself, or a volume
    per area divided by ``max(A_p, VOLUME_CONC_FLOOR)`` (valid only where the
    concentration is); ``(h, ok)``, ``(0, False)`` where not valid."""
    if h_volume:
        ok = hm_ok and a_ok
        d = A_p if A_p > VOLUME_CONC_FLOOR else VOLUME_CONC_FLOOR
        h = hm / d
    else:
        ok = hm_ok
        h = hm
    return (h if ok else 0.0), ok


@njit(cache=True)
def _masked_bary_elem(xp, yp, nn_node, time_dir, alpha0, alpha,
                      node_to_elems, node_to_elems_count,
                      elem_nodes, nodes_lon, nodes_lat,
                      u_a, v_a, u_b, v_b, u_t, v_t, A_a, A_b, A_t,
                      scale, floor, r_earth):
    """Masked ice velocity and concentration at one point.

    Geometry (:func:`_stencil`) and time blend of
    :func:`kelp.numerics.interpolate._interp_barycentric_core_tinterp`
    (per vertex the two-level blend with the endpoint shortcuts
    ``alpha < 1e-12``, ``alpha > 1 - 1e-12``, ``alpha0 == 0``;
    :func:`_blend_vel` for ``u``, ``v``, :func:`_blend_conc` for ``A``);
    then ``A_k = A_blend * scale`` and :func:`_masked_combine`.

    Returns ``(elem, U, V, ok, all_masked, A_p, A_ok)``; no containing
    element, fewer than three vertices or degenerate weights:
    ``(-1, 0, 0, False, False, 0, False)``.
    """
    elem_id, verts, nv, w = _stencil(
        xp, yp, nn_node, node_to_elems, node_to_elems_count,
        elem_nodes, nodes_lon, nodes_lat, r_earth)
    if elem_id < 0:
        return -1, 0.0, 0.0, False, False, 0.0, False
    un = np.empty(nv); vn = np.empty(nv); an = np.empty(nv)
    for k in range(nv):
        nd = verts[k]
        un[k] = _blend_vel(u_a, u_b, u_t, nd, alpha0, alpha)
        vn[k] = _blend_vel(v_a, v_b, v_t, nd, alpha0, alpha)
        an[k] = _blend_conc(A_a, A_b, A_t, nd, alpha0, alpha) * scale
    U, V, all_masked, A_p, a_ok = _masked_combine(
        w, un, vn, an, nv, floor, time_dir)
    return elem_id, U, V, True, all_masked, A_p, a_ok


@njit(cache=True)
def _masked_bary_thick(xp, yp, nn_node, time_dir, alpha0, alpha,
                       node_to_elems, node_to_elems_count,
                       elem_nodes, nodes_lon, nodes_lat,
                       u_a, v_a, u_b, v_b, u_t, v_t, A_a, A_b, A_t,
                       H_a, H_b, H_t, h_volume, scale, floor, r_earth):
    """:func:`_masked_bary_elem` plus the thickness: ``H`` blended per vertex
    as the concentration (:func:`_blend_conc`, not scaled), sampled over its
    finite nodes (:func:`_finite_combine`) and formed by :func:`_thick_of`.

    Returns ``(elem, U, V, ok, all_masked, A_p, A_ok, h, h_ok)``; no
    containing element: ``(-1, 0, 0, False, False, 0, False, 0, False)``.
    """
    elem_id, verts, nv, w = _stencil(
        xp, yp, nn_node, node_to_elems, node_to_elems_count,
        elem_nodes, nodes_lon, nodes_lat, r_earth)
    if elem_id < 0:
        return -1, 0.0, 0.0, False, False, 0.0, False, 0.0, False
    un = np.empty(nv); vn = np.empty(nv); an = np.empty(nv); hn = np.empty(nv)
    for k in range(nv):
        nd = verts[k]
        un[k] = _blend_vel(u_a, u_b, u_t, nd, alpha0, alpha)
        vn[k] = _blend_vel(v_a, v_b, v_t, nd, alpha0, alpha)
        an[k] = _blend_conc(A_a, A_b, A_t, nd, alpha0, alpha) * scale
        hn[k] = _blend_conc(H_a, H_b, H_t, nd, alpha0, alpha)
    U, V, all_masked, A_p, a_ok = _masked_combine(
        w, un, vn, an, nv, floor, time_dir)
    hm, hm_ok = _finite_combine(w, hn, nv)
    h, h_ok = _thick_of(hm, hm_ok, A_p, a_ok, h_volume)
    return elem_id, U, V, True, all_masked, A_p, a_ok, h, h_ok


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


@njit(parallel=True, cache=True)
def _ice_thick0_2d(
    P, lons, lats, alive_mask,
    gh_offsets, gh_node_ids, gh_cell_size, gh_lon_min, gh_lat_min,
    gh_nx, gh_ny, gh_wrap_lon, gh_far_rows,
    node_to_elems_count, node_to_elems,
    elem_nodes, nodes_lon, nodes_lat, node_xyz, exact,
    us_a, vs_a, As_a, us_b, vs_b, As_b, Hs_a, Hs_b, alpha_s0,
    h_volume, time_dir, scale, floor, r_earth,
    thick0_out, thick0_ok_out,
):
    """The thickness at the step-start position on the step-start field
    (pure-ice mode with a thickness or volume variable): the anchor of the
    step kernels (:func:`_fused_site_anchor` at the step-start position) and
    the stencil of :func:`_ice_conc0`, beside it, for the particles of
    ``alive_mask``."""
    for i in prange(P):
        thick0_out[i] = 0.0
        thick0_ok_out[i] = 0
        if not alive_mask[i]:
            continue
        lon0 = lons[i]
        lat0 = lats[i]
        node_i = _fused_site_anchor(
            lon0, lat0,
            gh_offsets, gh_node_ids, gh_cell_size,
            gh_lon_min, gh_lat_min, gh_nx, gh_ny, gh_wrap_lon,
            nodes_lon, nodes_lat, node_xyz, exact, gh_far_rows,
        )
        _, _, _, _, _, _, _, h, h_ok = _masked_bary_thick(
            lon0, lat0, node_i, time_dir, alpha_s0, 0.0,
            node_to_elems, node_to_elems_count,
            elem_nodes, nodes_lon, nodes_lat,
            us_a, vs_a, us_b, vs_b, us_a, vs_a, As_a, As_b, As_a,
            Hs_a, Hs_b, Hs_a, h_volume, scale, floor, r_earth)
        thick0_out[i] = h
        thick0_ok_out[i] = 1 if h_ok else 0


# ---------------------------------------------------------------------------
# The end-of-step evaluation
# ---------------------------------------------------------------------------

@njit(parallel=True, cache=True)
def _ice_post_eval4(P, lons, lats, nn, run_mask,
                    node_to_elems, node_to_elems_count,
                    elem_nodes, nodes_lon, nodes_lat,
                    u_a, v_a, u_b, v_b, u_t, v_t, A_a, A_b, A_t,
                    alpha0, alpha, scale, floor, time_dir, r_earth,
                    elem_is_coastal,
                    out_conc, out_conc_ok, out_speed, out_coastal):
    """Concentration, ice speed and the coastal flag at the step end (the
    four-output form of :func:`ice_post_eval`).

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


@njit(parallel=True, cache=True)
def ice_post_eval_ext(P, lons, lats, nn, run_mask,
                      node_to_elems, node_to_elems_count,
                      elem_nodes, nodes_lon, nodes_lat,
                      u_a, v_a, u_b, v_b, u_t, v_t, A_a, A_b, A_t,
                      alpha0, alpha, scale, floor, time_dir, r_earth,
                      elem_is_coastal,
                      out_conc, out_conc_ok, out_speed, out_coastal,
                      H_a, H_b, H_t, has_h, h_volume,
                      out_end_all_masked, out_thick, out_thick_ok):
    """The four-output post evaluation with the end-of-step all-masked flag
    and the thickness (the arguments of the four-output form, then these).

    The four outputs of the four-output form are formed by the same stencil
    and are equal to its outputs bit for bit.
    ``out_end_all_masked`` 1 where the stencil at the point has no valid node
    (the stencil exists); with ``has_h`` the thickness of ``H``
    (:func:`_masked_bary_thick`: the ``conc_at`` sample, divided by
    ``max(A_p, VOLUME_CONC_FLOOR)`` when ``h_volume``) in ``out_thick`` and
    its validity in ``out_thick_ok``; zeros otherwise (``H_*`` not read).
    """
    for i in prange(P):
        out_conc[i] = 0.0
        out_conc_ok[i] = 0
        out_speed[i] = 0.0
        out_coastal[i] = 0
        out_end_all_masked[i] = 0
        out_thick[i] = 0.0
        out_thick_ok[i] = 0
        if not run_mask[i] or nn[i] < 0:
            continue
        if has_h:
            elem, U, V, ok, am, A_p, a_ok, h, h_ok = _masked_bary_thick(
                lons[i], lats[i], nn[i], time_dir, alpha0, alpha,
                node_to_elems, node_to_elems_count,
                elem_nodes, nodes_lon, nodes_lat,
                u_a, v_a, u_b, v_b, u_t, v_t, A_a, A_b, A_t,
                H_a, H_b, H_t, h_volume, scale, floor, r_earth)
        else:
            elem, U, V, ok, am, A_p, a_ok = _masked_bary_elem(
                lons[i], lats[i], nn[i], time_dir, alpha0, alpha,
                node_to_elems, node_to_elems_count,
                elem_nodes, nodes_lon, nodes_lat,
                u_a, v_a, u_b, v_b, u_t, v_t, A_a, A_b, A_t,
                scale, floor, r_earth)
            h = 0.0
            h_ok = False
        if not ok:
            continue
        out_conc[i] = A_p
        out_conc_ok[i] = 1 if a_ok else 0
        out_speed[i] = math.hypot(U, V)
        out_coastal[i] = 1 if elem_is_coastal[elem] else 0
        out_end_all_masked[i] = 1 if am else 0
        out_thick[i] = h
        out_thick_ok[i] = 1 if h_ok else 0


#: the number of arguments of the four-output form of :func:`ice_post_eval`
_POST_EVAL_ARGS4 = 30


def ice_post_eval(*args):
    """The end-of-step evaluation of a pure-ice run (compiled kernels).

    With the 30 arguments ``(P, lons, lats, nn, run_mask, node_to_elems,
    node_to_elems_count, elem_nodes, nodes_lon, nodes_lat, u_a, v_a, u_b, v_b,
    u_t, v_t, A_a, A_b, A_t, alpha0, alpha, scale, floor, time_dir, r_earth,
    elem_is_coastal, out_conc, out_conc_ok, out_speed, out_coastal)``: the
    concentration, the ice speed and the coastal flag at the step end
    (:func:`_ice_post_eval4`).  With ``H_a, H_b, H_t, has_h, h_volume,
    out_end_all_masked, out_thick, out_thick_ok`` appended (38 arguments):
    the same four outputs bit for bit, the end-of-step all-masked flag and
    the thickness (:func:`ice_post_eval_ext`).
    """
    if len(args) == _POST_EVAL_ARGS4:
        return _ice_post_eval4(*args)
    if len(args) == _POST_EVAL_ARGS4 + 8:
        return ice_post_eval_ext(*args)
    raise TypeError(f"ice_post_eval takes {_POST_EVAL_ARGS4} or {_POST_EVAL_ARGS4 + 8} "
                    f"arguments, got {len(args)}")


# ---------------------------------------------------------------------------
# The ice on an auxiliary stream of the run's mesh
# ---------------------------------------------------------------------------

@njit(cache=True)
def _stream_bracket(s, T, band):
    """The records of a stream read at the sample time ``s``: the rule of
    :func:`kelp.engine.streams.stream_records`, with the same comparisons
    and arithmetic.

    ``(k, k, 0.0)`` when the nearest record ``k`` lies within ``band`` of
    ``s``; else ``(a, a + 1, (s - T[a]) / (T[a+1] - T[a]))`` with
    ``T[a] < s < T[a+1]``.  ``s`` outside ``[T[0] - band, T[-1] + band]``
    (which the run's coverage check refuses before any output):
    ``(-1, -1, 0.0)``.
    """
    n = T.shape[0]
    if n == 0 or not (T[0] - s <= band and s - T[n - 1] <= band):
        return -1, -1, 0.0
    j = np.searchsorted(T, s)
    best = -1
    for k in (j - 1, j):
        if 0 <= k < n and (best < 0 or abs(s - T[k]) < abs(s - T[best])):
            best = k
    if best >= 0 and abs(s - T[best]) <= band:
        return best, best, 0.0
    a = j - 1
    return a, a + 1, (s - T[a]) / (T[a + 1] - T[a])


@njit(cache=True)
def _stream_masked_at(xp, yp, nn_node, s, time_dir,
                      node_to_elems, node_to_elems_count,
                      elem_nodes, nodes_lon, nodes_lat,
                      T, U, V, A, H, has_h, h_volume,
                      scale, floor, band, r_earth):
    """The masked ice velocity, the concentration and the thickness at one
    point and the sample time ``s``, on a stream's records.

    ``T`` the records' times on the run clock (ascending), ``U``, ``V``,
    ``A`` (and ``H`` with ``has_h``) their node values, shape ``(R, N)``.
    The records of ``s`` by :func:`_stream_bracket`; the geometry of
    :func:`_stencil`; per vertex the blend in time first (one record: its
    value; two: ``(1 - a)·x_a + a·x_b`` for ``u``, ``v`` and
    ``x_a + a·(x_b - x_a)`` for ``A`` and ``H``), then ``A·scale``, the mask
    and :func:`_masked_combine`; the thickness by :func:`_finite_combine`
    and :func:`_thick_of`.

    Returns ``(elem, U_p, V_p, ok, all_masked, A_p, A_ok, h_p, h_ok)``; no
    containing element or ``s`` not covered:
    ``(-1, 0, 0, False, False, 0, False, 0, False)``; ``h_p``, ``h_ok`` 0
    and False without ``has_h``.
    """
    ia, ib, a = _stream_bracket(s, T, band)
    if ia < 0:
        return -1, 0.0, 0.0, False, False, 0.0, False, 0.0, False
    elem_id, verts, nv, w = _stencil(
        xp, yp, nn_node, node_to_elems, node_to_elems_count,
        elem_nodes, nodes_lon, nodes_lat, r_earth)
    if elem_id < 0:
        return -1, 0.0, 0.0, False, False, 0.0, False, 0.0, False
    un = np.empty(nv); vn = np.empty(nv); an = np.empty(nv); hn = np.empty(nv)
    one = ia == ib
    b = 1.0 - a
    for k in range(nv):
        nd = verts[k]
        if one:
            uk = U[ia, nd]
            vk = V[ia, nd]
            ak = A[ia, nd]
            hk = H[ia, nd] if has_h else 0.0
        else:
            uk = b * U[ia, nd] + a * U[ib, nd]
            vk = b * V[ia, nd] + a * V[ib, nd]
            ak = A[ia, nd] + a * (A[ib, nd] - A[ia, nd])
            hk = (H[ia, nd] + a * (H[ib, nd] - H[ia, nd])) if has_h else 0.0
        un[k] = uk
        vn[k] = vk
        an[k] = ak * scale
        hn[k] = hk
    U_p, V_p, all_masked, A_p, a_ok = _masked_combine(
        w, un, vn, an, nv, floor, time_dir)
    if not has_h:
        return elem_id, U_p, V_p, True, all_masked, A_p, a_ok, 0.0, False
    hm, hm_ok = _finite_combine(w, hn, nv)
    h, h_ok = _thick_of(hm, hm_ok, A_p, a_ok, h_volume)
    return elem_id, U_p, V_p, True, all_masked, A_p, a_ok, h, h_ok


@njit(parallel=True, cache=True)
def ice_post_eval_stream(P, lons, lats, nn, run_mask, s_end,
                         node_to_elems, node_to_elems_count,
                         elem_nodes, nodes_lon, nodes_lat,
                         T, U, V, A, H, has_h, h_volume,
                         scale, floor, band, time_dir, r_earth,
                         elem_is_coastal,
                         out_conc, out_conc_ok, out_speed, out_coastal,
                         out_end_all_masked, out_thick, out_thick_ok):
    """The end-of-step evaluation on an ice stream: for every particle of
    ``run_mask`` with an anchor (``nn >= 0``), :func:`_stream_masked_at` at
    its position and the step end ``s_end``; the outputs of
    :func:`ice_post_eval_ext` (``out_end_all_masked`` 1 where the stencil
    has no valid node).  No containing element: zeros."""
    for i in prange(P):
        out_conc[i] = 0.0
        out_conc_ok[i] = 0
        out_speed[i] = 0.0
        out_coastal[i] = 0
        out_end_all_masked[i] = 0
        out_thick[i] = 0.0
        out_thick_ok[i] = 0
        if not run_mask[i] or nn[i] < 0:
            continue
        elem, U_p, V_p, ok, am, A_p, a_ok, h, h_ok = _stream_masked_at(
            lons[i], lats[i], nn[i], s_end, time_dir,
            node_to_elems, node_to_elems_count,
            elem_nodes, nodes_lon, nodes_lat,
            T, U, V, A, H, has_h, h_volume,
            scale, floor, band, r_earth)
        if not ok:
            continue
        out_conc[i] = A_p
        out_conc_ok[i] = 1 if a_ok else 0
        out_speed[i] = math.hypot(U_p, V_p)
        out_coastal[i] = 1 if elem_is_coastal[elem] else 0
        out_end_all_masked[i] = 1 if am else 0
        out_thick[i] = h
        out_thick_ok[i] = 1 if h_ok else 0


@dataclass(frozen=True)
class IceStreamRecords:
    """The records of an ice stream that one step reads.

    Attributes
    ----------
    times : float64 array (R,)
        The records' placed times on the run clock, ascending.
    u, v, conc : float64 arrays (R, N)
        The node values of the records (``u``, ``v`` in the tracking frame).
    thick : float64 array (R, N) or None
        The thickness or volume role, None without one.
    thick_is_volume : bool
        ``thick`` is a volume per area (divided by ``max(A, 0.001)``).
    scale : float
        The concentration's units scale (1.0 fraction, 0.01 percent).
    floor : float
        The stencil's concentration floor (inclusive).
    band : float
        The band within which a sample time is on a record, s.
    """
    times: np.ndarray
    u: np.ndarray
    v: np.ndarray
    conc: np.ndarray
    thick: Optional[np.ndarray]
    thick_is_volume: bool
    scale: float
    floor: float
    band: float


# ---------------------------------------------------------------------------
# The velocity lock: the ice velocity of a locked particle at every stage
# ---------------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class FieldLockTerms:
    """What a velocity lock of kind ``field`` needs at the stages of one step
    (``LockTerms.field``; read by :func:`kelp.engine.velocity_terms.stage_field_lock`).

    Attributes
    ----------
    lock : FieldLock
        The run's lock kernel (:class:`kelp.engine.column.FieldLock`).
    mesh : Mesh
        The run's mesh (the anchor and the stencil).
    records : IceStreamRecords
        The ice stream's records of the step.
    in_statuses : uint8 array (P,)
        1 where the step-start status is one of the kernel's statuses.
    status, reason : float64 arrays (P,)
        The real status and reason at the step start.
    properties : tuple of float64 arrays (P,)
        The properties the kernel reads, in its layout's order (without the
        ice thickness, which is sampled at every stage).
    release_g : uint64 array (P,)
        ``max(release step, 0)`` of each particle.
    pid_offset, real_id, g : int
        The global id of particle 0, the realization and the global step.
    t_start : float
        The step's start time on the run clock, s.
    c : tuple of float
        The stage fractions of the integrator.
    """
    lock: object
    mesh: object
    records: IceStreamRecords
    in_statuses: np.ndarray
    status: np.ndarray
    reason: np.ndarray
    properties: Tuple[np.ndarray, ...]
    release_g: np.ndarray
    pid_offset: int
    real_id: int
    g: int
    t_start: float
    c: Tuple[float, ...]


@dataclass(frozen=True, eq=False)
class LockTerms:
    """The velocity lock of one step (``VelocityTerms.lock``).

    Attributes
    ----------
    alpha : float64 array (P,)
        The lock of each particle for the whole step (0: the ocean velocity
        and its terms; 1: the ice velocity), from the step-start state.
    kh_scale : float64 array (P,) or None
        The horizontal diffusion of each particle (0: none), None when the
        lock writes none.
    records : IceStreamRecords
        The ice stream's records of the step (the lock velocity is the
        masked ice velocity on them, ``time_dir·masked_uv``).
    all_masked : uint8 array (P,)
        Scratch, zeroed and filled by the step: 1 where a stage of a locked
        particle had no valid ice node and no stage failed (the particle is
        held at its step-start position).
    time_dir : float
        +1 or -1, the direction of the step (the generic RK driver refuses a
        step whose ``time_dir`` differs).
    field : FieldLockTerms or None
        A lock of kind ``field``: ``alpha`` is formed at every stage inside
        the velocity terms' stage function; the ``alpha`` above is then all 0
        and not read, ``kh_scale`` None and ``all_masked`` stays 0 (no hold).
        None: the lock of kind ``state`` above.
    hint : int array (P,) or None
        The element of each particle at the step start (``numerics.elem_search: walk``), from
        which a mesh with velocities on the cell sides searches the cells of the stages.  The
        kernels for ice on the nodes have their own search and do not read it.
    """
    alpha: np.ndarray
    kh_scale: Optional[np.ndarray]
    records: IceStreamRecords
    all_masked: np.ndarray
    time_dir: float
    field: Optional[FieldLockTerms] = None
    hint: Optional[np.ndarray] = None

    def __post_init__(self):
        alpha = np.asarray(self.alpha)
        if alpha.dtype != np.float64 or alpha.ndim != 1:
            raise ValueError(f"LockTerms.alpha: a float64 array (P,), got {alpha.dtype} "
                             f"{alpha.shape}")
        P = alpha.shape[0]
        am = np.asarray(self.all_masked)
        if am.dtype != np.uint8 or am.shape != (P,):
            raise ValueError(f"LockTerms.all_masked: a uint8 array of shape ({P},), got "
                             f"{am.dtype} {am.shape}")
        if self.kh_scale is not None:
            kh = np.asarray(self.kh_scale)
            if kh.dtype != np.float64 or kh.shape != (P,):
                raise ValueError(f"LockTerms.kh_scale: a float64 array of shape ({P},), got "
                                 f"{kh.dtype} {kh.shape}")
        if float(self.time_dir) not in (1.0, -1.0):
            raise ValueError(f"LockTerms.time_dir must be +1 or -1, got {self.time_dir!r}")


def lock_stage_time(t_start: float, step_len: float, time_dir: float, c, k: int) -> float:
    """The time of stage ``k``: ``t_start + (time_dir·c_k)·step_len``, the expression of
    :func:`kelp.engine.streams.stage_times`."""
    return float(t_start) + (float(time_dir) * float(c[int(k)])) * float(step_len)


@njit(parallel=True, cache=True)
def _lock_stage_kernel(n, act, alpha, lons, lats, s, time_dir,
                       gh_offsets, gh_node_ids, gh_cell_size, gh_lon_min, gh_lat_min,
                       gh_nx, gh_ny, gh_wrap_lon, gh_far_rows,
                       node_to_elems_count, node_to_elems,
                       elem_nodes, nodes_lon, nodes_lat, node_xyz, exact,
                       T, U, V, A, scale, floor, band, r_earth,
                       U_w, V_w, ok_w, U_out, V_out, ok_out, am):
    """The stage velocity of the lock, per particle:

    ``U_lk = U_lock`` where finite, else 0 (``U_lock = time_dir·masked_uv`` at the stage
    position and time, evaluated only where ``alpha != 0`` and the slot is in ``act``);
    ``U_eff = U_w`` (``alpha == 0``), ``U_lk`` (``alpha == 1``), else ``(1 - alpha)·U_w +
    alpha·U_lk``; ``ok_eff = ok_w``, ``ok_lock`` (a containing element was found),
    ``ok_w and ok_lock``; ``V`` likewise.  A slot outside ``act`` keeps ``U_w``, ``V_w``,
    ``ok_w``.  ``am[i] = 1`` where ``alpha == 1`` and the stencil has no valid node (the
    stage contributes 0).  Selects only: a ``-0.0`` of ``U_w`` survives."""
    for i in prange(n):
        a = alpha[i]
        if a == 0.0 or act[i] == 0:
            U_out[i] = U_w[i]
            V_out[i] = V_w[i]
            ok_out[i] = ok_w[i]
            continue
        nn = _fused_site_anchor(
            lons[i], lats[i],
            gh_offsets, gh_node_ids, gh_cell_size,
            gh_lon_min, gh_lat_min, gh_nx, gh_ny, gh_wrap_lon,
            nodes_lon, nodes_lat, node_xyz, exact, gh_far_rows,
        )
        _elem, U_p, V_p, okl, all_m, _A_p, _a_ok, _h, _h_ok = _stream_masked_at(
            lons[i], lats[i], nn, s, time_dir,
            node_to_elems, node_to_elems_count,
            elem_nodes, nodes_lon, nodes_lat,
            T, U, V, A, A, False, False,
            scale, floor, band, r_earth)
        U_lk = U_p if math.isfinite(U_p) else 0.0
        V_lk = V_p if math.isfinite(V_p) else 0.0
        if a == 1.0:
            U_out[i] = U_lk
            V_out[i] = V_lk
            ok_out[i] = 1 if okl else 0
            if okl and all_m:
                am[i] = 1
        else:
            U_out[i] = (1.0 - a) * U_w[i] + a * U_lk
            V_out[i] = (1.0 - a) * V_w[i] + a * V_lk
            ok_out[i] = 1 if (ok_w[i] != 0 and okl) else 0


def lock_stage(lock: LockTerms, mesh, s: float, time_dir: float, lon, lat, U, V, ok, mask,
               *, am: np.ndarray, sl: Optional[slice] = None):
    """The lock's part of one integrator stage: the selects of :func:`_lock_stage_kernel`
    on the stage's ``U``, ``V``, ``ok`` (after the velocity terms and their guard).

    Parameters
    ----------
    lock : LockTerms
    mesh : Mesh
        The run's mesh (the anchor and the stencil).
    s : float
        The stage time on the run clock (:func:`lock_stage_time`).
    time_dir : float
        +1 or -1.
    lon, lat : float64 arrays (n,)
        The stage positions (tracking frame).
    U, V, ok : arrays (n,)
        The stage velocity (``time_dir·u``) and its verdict, after the terms.
    mask : bool or uint8 array (n,)
        The stage's mask: the lock is evaluated where it is set and ``alpha != 0``,
        whatever ``ok`` is.
    am : uint8 array (n,)
        Set to 1 (never cleared) where a locked stage had no valid ice node.
    sl : slice or None
        The slots of ``lock.alpha`` the arrays hold (a block of the fused twins).

    Returns
    -------
    (U_eff, V_eff, ok_eff)
        New float64 arrays and an array of ``ok``'s dtype.

    With velocities on the cell sides: :func:`kelp.numerics.side_ice.side_lock_stage`.
    """
    if mesh.sides is not None:
        from .side_ice import side_lock_stage
        return side_lock_stage(lock, mesh, s, time_dir, lon, lat, U, V, ok, mask, am=am)
    alpha = lock.alpha if sl is None else lock.alpha[sl]
    alpha = np.ascontiguousarray(alpha, dtype=np.float64)
    n = alpha.shape[0]
    rec = lock.records
    U_w = np.ascontiguousarray(U, dtype=np.float64)
    V_w = np.ascontiguousarray(V, dtype=np.float64)
    ok_in = np.asarray(ok)
    ok_w = np.ascontiguousarray(ok_in, dtype=np.uint8)
    act = np.ascontiguousarray(mask, dtype=np.uint8)
    U_out = np.empty(n, dtype=np.float64)
    V_out = np.empty(n, dtype=np.float64)
    ok_out = np.empty(n, dtype=np.uint8)
    _lock_stage_kernel(n, act, alpha,
                       np.ascontiguousarray(lon, dtype=np.float64),
                       np.ascontiguousarray(lat, dtype=np.float64),
                       float(s), float(time_dir),
                       *_mesh_gh_args(mesh),
                       mesh.node_to_elems_count, mesh.node_to_elems,
                       mesh.elem_nodes, mesh.nodes_lon, mesh.nodes_lat,
                       _require_node_xyz(mesh), _anchor_exact(mesh),
                       rec.times, rec.u, rec.v, rec.conc, float(rec.scale), float(rec.floor),
                       float(rec.band), float(mesh.r_earth),
                       U_w, V_w, ok_w, U_out, V_out, ok_out, am)
    return U_out, V_out, ok_out.astype(ok_in.dtype)


@njit(parallel=True, cache=True)
def _stream_masked_stage(mask, in_statuses, lons, lats, s, time_dir,
                         gh_offsets, gh_node_ids, gh_cell_size, gh_lon_min, gh_lat_min,
                         gh_nx, gh_ny, gh_wrap_lon, gh_far_rows,
                         node_to_elems_count, node_to_elems,
                         elem_nodes, nodes_lon, nodes_lat, node_xyz, exact,
                         T, U, V, A, H, has_h, h_volume, scale, floor, band, r_earth):
    """The ice of one stage for a lock of kind ``field``, per particle of ``sel = mask &
    in_statuses`` (whatever the ocean's verdict), at the stage position and the stage time
    ``s``; one containment for the velocity, the concentration and the thickness.  ``H`` the
    thickness, or with ``h_volume`` the volume per area, read only with ``has_h``.

    Returns ``(sel, U_lk, V_lk, ok_lock, lock_conc, lock_conc_ok, lock_uv_ok, lock_thick,
    lock_thick_ok)``: ``U_lk =
    time_dir·masked_uv`` where finite, else 0 (``V_lk`` likewise); ``ok_lock`` (uint8) a
    containing element was found; ``lock_conc`` the concentration over the stencil nodes with
    a finite value and ``lock_conc_ok`` (0/1) that there is one; ``lock_uv_ok`` (0/1) the
    masked stencil has a valid node; ``lock_thick`` the thickness (m) as :func:`_thick_of`
    forms it, 0 where not valid, and ``lock_thick_ok`` its validity (0/1), both 0 without
    ``has_h``.  All 0 outside ``sel``."""
    n = lons.shape[0]
    sel = np.empty(n, dtype=np.bool_)
    U_lk = np.zeros(n, dtype=np.float64)
    V_lk = np.zeros(n, dtype=np.float64)
    ok_lock = np.zeros(n, dtype=np.uint8)
    conc = np.zeros(n, dtype=np.float64)
    conc_ok = np.zeros(n, dtype=np.float64)
    uv_ok = np.zeros(n, dtype=np.float64)
    thick = np.zeros(n, dtype=np.float64)
    thick_ok = np.zeros(n, dtype=np.float64)
    for i in prange(n):
        sel[i] = (mask[i] != 0) and (in_statuses[i] != 0)
        if not sel[i]:
            continue
        nn = _fused_site_anchor(
            lons[i], lats[i],
            gh_offsets, gh_node_ids, gh_cell_size,
            gh_lon_min, gh_lat_min, gh_nx, gh_ny, gh_wrap_lon,
            nodes_lon, nodes_lat, node_xyz, exact, gh_far_rows,
        )
        _elem, U_p, V_p, okl, all_m, A_p, a_ok, h, h_ok = _stream_masked_at(
            lons[i], lats[i], nn, s, time_dir,
            node_to_elems, node_to_elems_count,
            elem_nodes, nodes_lon, nodes_lat,
            T, U, V, A, H, has_h, h_volume,
            scale, floor, band, r_earth)
        if not okl:
            continue
        ok_lock[i] = 1
        U_lk[i] = U_p if math.isfinite(U_p) else 0.0
        V_lk[i] = V_p if math.isfinite(V_p) else 0.0
        if a_ok:
            conc[i] = A_p
            conc_ok[i] = 1.0
        if not all_m:
            uv_ok[i] = 1.0
        if h_ok:
            thick[i] = h
            thick_ok[i] = 1.0
    return sel, U_lk, V_lk, ok_lock, conc, conc_ok, uv_ok, thick, thick_ok


@njit(parallel=True, cache=True)
def _field_alpha_rule(sel, alpha, uv_ok):
    """The rule on the ``alpha`` a field lock kernel returned, in place: over the slots of
    ``sel``, ``alpha = 0`` where ``uv_ok == 0`` (no lock velocity exists there).  Returns the
    first slot of ``sel`` whose returned value is not in ``[0, 1]`` (NaN included), the number
    of slots when there is none."""
    n = alpha.shape[0]
    first = n
    for i in prange(n):
        bad = n
        if sel[i]:
            if not (alpha[i] >= 0.0 and alpha[i] <= 1.0):
                bad = np.int64(i)
            elif uv_ok[i] == 0.0:
                alpha[i] = 0.0
        first = min(first, bad)
    return first


@njit(parallel=True, cache=True)
def _field_lock_select(alpha, U_lk, V_lk, ok_lock, U_w, V_w, ok_w):
    """The stage velocity under a field lock, the selects of :func:`_lock_stage_kernel` on
    lock values already formed: ``U_w``, ``ok_w`` as they are where ``alpha == 0`` (a ``-0.0``
    survives), ``U_lk``, ``ok_lock`` where ``alpha == 1``, else ``(1 - alpha)·U_w +
    alpha·U_lk`` with ``ok_w and ok_lock``; ``V`` likewise.  ``U_w``, ``V_w``, ``ok_w`` are
    the stage after the velocity terms and their guard."""
    n = alpha.shape[0]
    U_out = np.empty(n, dtype=np.float64)
    V_out = np.empty(n, dtype=np.float64)
    ok_out = np.empty_like(ok_w)
    for i in prange(n):
        a = alpha[i]
        if a == 0.0:
            U_out[i] = U_w[i]
            V_out[i] = V_w[i]
            ok_out[i] = ok_w[i]
        elif a == 1.0:
            U_out[i] = U_lk[i]
            V_out[i] = V_lk[i]
            ok_out[i] = ok_lock[i] != 0
        else:
            U_out[i] = (1.0 - a) * U_w[i] + a * U_lk[i]
            V_out[i] = (1.0 - a) * V_w[i] + a * V_lk[i]
            ok_out[i] = (ok_w[i] != 0) and (ok_lock[i] != 0)
    return U_out, V_out, ok_out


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
    position on the step-start field.  With ``thick_name`` (a thickness, or
    a volume per area when ``thick_is_volume``, among the fields' scalars)
    also ``thick0`` (float64) and ``thick0_ok`` (uint8): the thickness at the
    step-start position on the step-start field (a volume divided by
    ``max(A, VOLUME_CONC_FLOOR)``); None without it.
    """
    conc_name: str
    floor: float
    scale: float
    discrete: bool
    all_masked: np.ndarray
    outside: np.ndarray
    conc0: np.ndarray
    conc0_ok: np.ndarray
    thick_name: Optional[str] = None
    thick_is_volume: bool = False
    thick0: Optional[np.ndarray] = None
    thick0_ok: Optional[np.ndarray] = None

    @classmethod
    def make(cls, n_particles: int, conc_name: str, floor: float,
             scale: float, discrete: bool, *, thick_name: Optional[str] = None,
             thick_is_volume: bool = False) -> "IceStepArgs":
        """Arguments with zeroed scratch arrays for ``n_particles``."""
        P = int(n_particles)
        if P < 0:
            raise ValueError(f"n_particles must be >= 0, got {n_particles}")
        if not (math.isfinite(float(floor)) and math.isfinite(float(scale))
                and float(scale) > 0.0):
            raise ValueError(
                f"ice floor and scale must be finite, scale > 0 "
                f"(got floor={floor!r}, scale={scale!r})")
        thick = thick_name is not None
        return cls(conc_name=str(conc_name), floor=float(floor),
                   scale=float(scale), discrete=bool(discrete),
                   all_masked=np.zeros(P, dtype=np.uint8),
                   outside=np.zeros(P, dtype=np.uint8),
                   conc0=np.zeros(P, dtype=np.float64),
                   conc0_ok=np.zeros(P, dtype=np.uint8),
                   thick_name=str(thick_name) if thick else None,
                   thick_is_volume=bool(thick_is_volume) if thick else False,
                   thick0=np.zeros(P, dtype=np.float64) if thick else None,
                   thick0_ok=np.zeros(P, dtype=np.uint8) if thick else None)


def _conc_of(field, conc_name: str, what: str = "concentration") -> np.ndarray:
    """``field.scalars[conc_name]``; refused when it is not there, the
    variable named as the ice ``what`` (``"concentration"``, or
    ``"thickness"`` for the ``conc_at`` variable)."""
    scalars = getattr(field, "scalars", None)
    if not scalars or conc_name not in scalars:
        raise ValueError(
            f"the ice {what} {conc_name!r} is not among the "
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


def _thick_fields(vel, vel_next, thick_name: str, *, discrete: bool,
                  start: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(H_a, H_b, H_t)`` of the thickness (or volume) variable: the records
    :func:`_ice_fields` picks for the concentration, from the fields'
    ``scalars[thick_name]``."""
    if discrete:
        rec = vel if (start or vel_next is None) else vel_next
        H = _conc_of(rec, thick_name, "thickness")
        return H, H, H
    va = getattr(vel, "vel_a", vel)
    vb = getattr(vel, "vel_b", vel)
    target = vel_next if vel_next is not None else va
    return (_conc_of(va, thick_name, "thickness"), _conc_of(vb, thick_name, "thickness"),
            _conc_of(target, thick_name, "thickness"))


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
    velocity as ``u``, ``v``; the kernels search every element themselves, a
    carried ``state.elem`` is renewed at the end.  With velocities on the cell sides:
    :func:`kelp.numerics.side_ice.side_ice_step`.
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
    if mesh.sides is not None:
        from .side_ice import side_ice_step
        return side_ice_step(state, vel, vel_next, dt_to_next, mesh, dt, time_dir, ice, order)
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
    thick_start = None
    if ice.thick_name is not None:
        for name in ("thick0", "thick0_ok"):
            arr = getattr(ice, name)
            if arr is None or arr.shape != (P,):
                raise ValueError(
                    f"IceStepArgs.{name} has shape "
                    f"{None if arr is None else arr.shape} for {P} particles")
        thick_start = _thick_fields(vel, vel_next, ice.thick_name,
                                    discrete=ice.discrete, start=True)
        for arr in thick_start:
            if arr.shape[0] != n_nodes:
                raise ValueError(
                    f"ice step: the thickness has {arr.shape[0]} values for "
                    f"{n_nodes} mesh nodes (not node layout?)")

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
    if thick_start is not None:
        # beside conc0: the thickness at the step-start position (same anchor)
        _ice_thick0_2d(
            P, state.lon, state.lat, alive,
            *_mesh_gh_args(mesh),
            mesh.node_to_elems_count, mesh.node_to_elems,
            mesh.elem_nodes, mesh.nodes_lon, mesh.nodes_lat,
            _require_node_xyz(mesh), _anchor_exact(mesh),
            us_a, vs_a, As_a, us_b, vs_b, As_b,
            thick_start[0], thick_start[1], float(alpha_s0),
            bool(ice.thick_is_volume), float(time_dir), float(ice.scale),
            float(ice.floor), float(mesh.r_earth),
            ice.thick0, ice.thick0_ok,
        )
    return state.replace(
        lon=lon_out, lat=lat_out, z=state.z.copy(),
        status=status_out, nearest_node=nn_out,
        u=U_out, v=V_out, w=None,
        failure_reason=_merge_fused_failure(state.failure_reason, fr_out),
        elem=(None if state.elem is None else
              _walk_update_elems(mesh, lon_out, lat_out, state.elem, alive)[0]),
    )
