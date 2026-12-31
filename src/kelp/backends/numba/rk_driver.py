"""The generic RK driver: one integrator step with velocity terms.

:func:`generic_step` runs the step of an integrator family
(:func:`kelp.numerics.integrators._fused_choice`) with the ``velocity_add``
terms of a :class:`kelp.engine.velocity_terms.VelocityTerms` object (read by
attribute only: this module never imports :mod:`kelp.engine`).

**Fused twins** (the families of
:data:`kelp.numerics.integrators.FUSED_TWIN_FAMILIES`): the particle slots
run in contiguous blocks of ``block`` slots (:data:`DEFAULT_BLOCK`); per
block and stage ``k``:

1. the **ocean pass** (:func:`_ocean_2d`, :func:`_ocean_euler_3d`,
   :func:`_ocean_rk2_3d`): the stage anchor and the stage velocity ``U, V``
   (and ``W`` in 3-D) with its ``ok`` flag, by the reference kernel's own
   core and arithmetic (``_fused_site_anchor``; the leastsq cores steady or
   time-blended, ``_interp_barycentric_core_tinterp`` with ``alpha_k =
   c_k·dt/dt_to_next``; the 3-D layer and ``w`` arithmetic);
2. the **aux, term and guard steps**: ``terms.stage(k, ...)`` on the block
   (``U_w = select(S == 0, U, U + S)``, ``ok_w = ok`` cleared where a term
   fails);
3. the **combine pass** (:func:`_combine`): the stage-1 ``u, v`` written
   from ``U_w, V_w`` (and ``w`` from ``W``), a failed stage recorded, the
   reference's stage displacement and next stage position;
4. after the last stage the **final pass** (:func:`_final`): the reference's
   weighted sum, the end anchor, the arrival containment, the failure codes
   (a failed stage: reverted, ``OUTSIDE``, ``INTERPOLATION_FAILED``, the
   step-start anchor; an arrival outside: reverted, ``OUTSIDE``,
   ``OUT_OF_BOUNDS``) and the 3-D surface and bed clamp.

Every pass repeats the reference kernel's expressions in its order
(``fastmath`` off), so with every term zero the twin's output equals the
reference runner's bit for bit, for any block size and thread count.  The
3-D RK2 barycentric twin keeps the reference's anchor-heal handshake
(``_run_fused_3d_with_heal``) and its terminal unfused splice, run with the
terms as the stage hook.

**Unfused** (``"unfused"``): the matching unfused function of
:mod:`kelp.numerics.integrators` with ``stage_hook = terms.stage`` (whole
arrays) and no ``final_hook``.  The depth-linear 3-D families
(:data:`kelp.numerics.integrators.UNFUSED_WITH_TERMS`) run this way too: the
unfused functions read ``u, v`` at the depth of each stage.

**The 3-D step on cell sides** (``"side_3d"``):
:func:`kelp.numerics.side_velocity.side_step_3d` with the same stage hook (whole
arrays; the step makes its diffusion kicks itself).  It takes both kinds of
velocity lock.

**The velocity lock** (``terms.lock``, a
:class:`kelp.numerics.ice_drift.LockTerms`; None: none of what follows
runs).  At every stage, after the terms and their guard, the **lock pass**
(:func:`kelp.numerics.ice_drift.lock_stage`) gives a particle with
``alpha != 0`` of the stage's mask the ice velocity at the stage position
and time (``alpha == 1``: ``U_eff = U_lock`` and ``ok_eff = ok_lock``,
whatever the ocean's verdict) and records an all-masked stencil; in 3-D
``W`` is 0 where ``alpha == 1`` (the fused twins before the combine pass,
the unfused functions by their ``w_hold``).  After the last stage, a slot
with an all-masked stage and no failed stage is held at the step start
(position, depth, anchor, status; the arrival check skipped) and
``lock.all_masked`` is 1 there.  The unfused functions run the lock in
their ``stage_hook`` and the hold in their ``final_hook``.  A lock of kind
``field`` (``terms.lock.field``) is formed and applied inside
``terms.stage`` on every path: none of the passes above runs for it (no
separate lock pass, no ``w_hold``, no hold; ``lock.all_masked`` stays 0).

**Refused**: the families of
:data:`kelp.numerics.integrators.REFUSED_FAMILIES` (``ValueError`` naming
the family).
"""
from __future__ import annotations

import functools
import math

import numpy as np
from numba import njit, prange

from kelp.numerics import ice_drift as _ice
from kelp.numerics import integrators as _ig
from kelp.numerics.integrators import (
    _FR_INTERP, _FR_OOB, _SLM, DEG2RAD, _find_containing_element_local, _fused_site_anchor,
    _grid_hash_nearest_3x3, _grid_hash_nearest_exact,
)
from kelp.numerics.interpolate import (
    _interp_barycentric_core_tinterp, _interp_barycentric_core_tinterp_3d,
    _interp_leastsq_core, _interp_leastsq_core_tinterp,
)
from kelp.numerics.vertical import (
    W_LEASTSQ, W_NEAREST, _interp_w_bary_single_tinterp, _interp_w_leastsq_single,
    _interp_w_linear_single, _interp_w_linear_single_tinterp, find_layer,
)

__all__ = ["DEFAULT_BLOCK", "FAMILIES", "generic_step"]

#: particle slots per block of a fused twin
DEFAULT_BLOCK = 16384

_EULER = 1
_RK2 = 2
_RK4 = 4
#: the stage fractions of each integrator
_C = {_EULER: (0.0,), _RK2: (0.0, 0.5), _RK4: (0.0, 0.5, 0.5, 1.0)}
_NAMES = {_EULER: "euler", _RK2: "rk2", _RK4: "rk4"}
_KIND_OF = {"euler": _EULER, "rk2": _RK2, "rk4": _RK4}

#: interpolation cores of the 2-D ocean pass
_CORE_LS = 0       # _interp_leastsq_core on one field (steady)
_CORE_LS_T = 1     # _interp_leastsq_core_tinterp (bracket pair, stage target)
_CORE_BARY = 2     # _interp_barycentric_core_tinterp (node layout)

#: family -> (integrator kind, geometry, 2-D core); geometry "2d", "euler_3d" or "rk2_3d"
FAMILIES = {
    "euler_2d_ls": (_EULER, "2d", _CORE_LS),
    "euler_2d_ls_pair": (_EULER, "2d", _CORE_LS_T),
    "euler_3d": (_EULER, "euler_3d", -1),
    "rk2_2d_ls": (_RK2, "2d", _CORE_LS),
    "rk2_2d_ls_tinterp": (_RK2, "2d", _CORE_LS_T),
    "rk2_2d_bary_tinterp": (_RK2, "2d", _CORE_BARY),
    "rk2_3d_bary_tinterp": (_RK2, "rk2_3d", -1),
    "rk4_2d_ls": (_RK4, "2d", _CORE_LS),
    "rk4_2d_ls_tinterp": (_RK4, "2d", _CORE_LS_T),
    "rk4_2d_bary_tinterp": (_RK4, "2d", _CORE_BARY),
}


# ---------------------------------------------------------------------------
# The ocean passes
# ---------------------------------------------------------------------------

@njit(parallel=True, cache=True)
def _ocean_2d(core, n, act, lon_k, lat_k, alpha0, alpha_k, time_dir,
              gh_offsets, gh_node_ids, gh_cell_size, gh_lon_min, gh_lat_min,
              gh_nx, gh_ny, gh_wrap_lon, gh_far_rows,
              node_to_elems_count, node_to_elems, elem_center_lon, elem_center_lat,
              elem_nodes, nodes_lon, nodes_lat, node_xyz, r_earth,
              u_a, v_a, u_b, v_b, u_t, v_t, exact, nn_k, U, V, ok):
    """The stage anchor and velocity of the 2-D families at ``(lon_k, lat_k)``
    for the slots of ``act`` (``core``: :data:`_CORE_LS`, :data:`_CORE_LS_T`,
    :data:`_CORE_BARY`)."""
    for i in prange(n):
        if act[i] == 0:
            continue
        nn = _fused_site_anchor(
            lon_k[i], lat_k[i],
            gh_offsets, gh_node_ids, gh_cell_size,
            gh_lon_min, gh_lat_min, gh_nx, gh_ny, gh_wrap_lon,
            nodes_lon, nodes_lat, node_xyz, exact, gh_far_rows,
        )
        nn_k[i] = nn
        if core == 0:
            uu, vv, o = _interp_leastsq_core(
                lon_k[i], lat_k[i], nn, time_dir,
                node_to_elems_count, node_to_elems,
                elem_center_lon, elem_center_lat,
                u_a, v_a,
                elem_nodes, nodes_lon, nodes_lat,
            )
        elif core == 1:
            uu, vv, o = _interp_leastsq_core_tinterp(
                lon_k[i], lat_k[i], nn, time_dir, alpha0, alpha_k,
                node_to_elems_count, node_to_elems,
                elem_center_lon, elem_center_lat,
                u_a, v_a, u_b, v_b, u_t, v_t,
                elem_nodes, nodes_lon, nodes_lat,
            )
        else:
            uu, vv, o = _interp_barycentric_core_tinterp(
                lon_k[i], lat_k[i], nn, time_dir, alpha0, alpha_k,
                node_to_elems, node_to_elems_count,
                elem_nodes, nodes_lon, nodes_lat,
                u_a, v_a, u_b, v_b, u_t, v_t, r_earth,
            )
        U[i] = uu
        V[i] = vv
        ok[i] = 1 if o else 0


@njit(parallel=True, cache=True)
def _ocean_euler_3d(n, act, lon_k, lat_k, z_k, time_dir,
                    gh_offsets, gh_node_ids, gh_cell_size, gh_lon_min, gh_lat_min,
                    gh_nx, gh_ny, gh_wrap_lon, gh_far_rows,
                    node_to_elems_count, node_to_elems, elem_center_lon, elem_center_lat,
                    elem_nodes, nodes_lon, nodes_lat, node_xyz, node_depths, z_levels,
                    u_2d, v_2d, w_field, w_method, exact, nn_k, U, V, W, ok):
    """The stage of ``euler_3d`` (``_fused_euler_step_3d``): anchor, layer,
    leastsq ``u, v`` of the layer, ``w`` for every slot of ``act``."""
    for i in prange(n):
        if act[i] == 0:
            continue
        node_i = _fused_site_anchor(
            lon_k[i], lat_k[i],
            gh_offsets, gh_node_ids, gh_cell_size,
            gh_lon_min, gh_lat_min, gh_nx, gh_ny, gh_wrap_lon,
            nodes_lon, nodes_lat, node_xyz, exact, gh_far_rows,
        )
        nn_k[i] = node_i
        layer_i = find_layer(z_levels, z_k[i], node_depths[node_i])
        u_fi = u_2d[layer_i]
        v_fi = v_2d[layer_i]
        uu, vv, o = _interp_leastsq_core(
            lon_k[i], lat_k[i], node_i, time_dir,
            node_to_elems_count, node_to_elems,
            elem_center_lon, elem_center_lat,
            u_fi, v_fi,
            elem_nodes, nodes_lon, nodes_lat,
        )
        U[i] = uu
        V[i] = vv
        if w_method == W_LEASTSQ:
            ww, _ = _interp_w_leastsq_single(
                lon_k[i], lat_k[i], z_k[i], node_i,
                w_field, z_levels, time_dir, node_depths,
                nodes_lon, nodes_lat,
                node_to_elems, node_to_elems_count, elem_nodes,
            )
        else:
            ww = _interp_w_linear_single(w_field, z_levels, z_k[i], node_i, time_dir)
        W[i] = ww
        ok[i] = 1 if o else 0


@njit(parallel=True, cache=True)
def _ocean_rk2_3d(k, n, act, lon_k, lat_k, z_k, nn_in, alpha0, alpha_k, time_dir,
                  gh_offsets, gh_node_ids, gh_cell_size, gh_lon_min, gh_lat_min,
                  gh_nx, gh_ny, gh_wrap_lon, gh_far_rows,
                  node_to_elems_count, node_to_elems,
                  elem_nodes, nodes_lon, nodes_lat, node_xyz, node_depths, z_levels,
                  u_a, v_a, u_b, v_b, u_t, v_t, w_a, w_b, w_t, r_earth, w_code, exact,
                  ov_mid, nn_k, U, V, W, ok,
                  flagged, need_exact, flag_lon, flag_lat, flag_site):
    """Stage ``k`` of ``rk2_3d_bary_tinterp`` (``_fused_rk2_step_3d_bary_tinterp``):
    stage 0 on the runner's exact anchor ``nn_in``; stage 1 on the 3x3 (or
    exact) search with the heal override ``ov_mid``, an empty window flagging
    the slot (taken out of ``act``)."""
    for i in prange(n):
        if act[i] == 0:
            continue
        if k == 0:
            node = nn_in[i]
        else:
            if exact:
                node = _grid_hash_nearest_exact(
                    lon_k[i], lat_k[i],
                    gh_offsets, gh_node_ids, gh_cell_size,
                    gh_lon_min, gh_lat_min, gh_nx, gh_ny, gh_wrap_lon,
                    nodes_lon, nodes_lat, node_xyz, gh_far_rows,
                )
            else:
                node = _grid_hash_nearest_3x3(
                    lon_k[i], lat_k[i],
                    gh_offsets, gh_node_ids, gh_cell_size,
                    gh_lon_min, gh_lat_min, gh_nx, gh_ny, gh_wrap_lon,
                    nodes_lon, nodes_lat, node_xyz,
                )
            if node < 0:
                node = ov_mid[i]
            if node < 0:
                need_exact[i] = 1
                flag_site[i] = 1
                flag_lon[i] = lon_k[i]
                flag_lat[i] = lat_k[i]
                flagged[i] = 1
                act[i] = 0
                continue
        nn_k[i] = node
        layer = find_layer(z_levels, z_k[i], node_depths[node])
        uu, vv, o = _interp_barycentric_core_tinterp_3d(
            lon_k[i], lat_k[i], node, time_dir, layer, alpha0, alpha_k,
            node_to_elems, node_to_elems_count,
            elem_nodes, nodes_lon, nodes_lat,
            u_a, v_a, u_b, v_b, u_t, v_t, r_earth,
        )
        U[i] = uu
        V[i] = vv
        ok[i] = 1 if o else 0
        # w of stage 0 for every slot (the diagnostic), of stage 1 only after
        # its u/v verdict (the reference's order)
        if k == 0 or o:
            if w_code == W_NEAREST:
                ww = _interp_w_linear_single_tinterp(
                    w_a, w_b, w_t, alpha0, alpha_k,
                    z_levels, z_k[i], node, time_dir)
            else:
                ww, _wok = _interp_w_bary_single_tinterp(
                    lon_k[i], lat_k[i], z_k[i], node,
                    w_a, w_b, w_t, alpha0, alpha_k,
                    z_levels, time_dir, node_depths,
                    nodes_lon, nodes_lat,
                    node_to_elems, node_to_elems_count, elem_nodes)
            W[i] = ww


# ---------------------------------------------------------------------------
# The combine and final passes
# ---------------------------------------------------------------------------

@njit(parallel=True, cache=True)
def _combine(kind, k, n, act, Uw, Vw, okw, W, three_d, lon0, lat0, zs, lat_k, dt,
             dl, da, lon_c, lat_c, z_c, U_out, V_out, W_out, failed):
    """Stage ``k`` of integrator ``kind`` after the terms: the written stage-1
    velocity, a failed stage (out of ``act``), the stage displacement and the
    next stage position (or the end candidate of the last Euler / RK2 stage)."""
    for i in prange(n):
        if act[i] == 0:
            continue
        if k == 0:
            U_out[i] = Uw[i]
            V_out[i] = Vw[i]
            if three_d:
                W_out[i] = W[i]
        if okw[i] == 0:
            failed[i] = 1
            act[i] = 0
            continue
        if kind == 1:
            lat_rad = lat0[i] * DEG2RAD
            z0 = math.cos(lat_rad) * _SLM
            if z0 < 1.0:
                z0 = 1.0
            lon_new = lon0[i] + dt * Uw[i] / z0
            lat_new = lat0[i] + dt * Vw[i] / _SLM
            if three_d:
                z_c[i] = zs[i] + W[i] * dt
            lon_new = ((lon_new + 180.0) % 360.0) - 180.0
            if lat_new > 90.0:
                lat_new = 90.0
            elif lat_new < -90.0:
                lat_new = -90.0
            lon_c[i] = lon_new
            lat_c[i] = lat_new
        elif kind == 2:
            if k == 0:
                lat_rad = lat0[i] * DEG2RAD
                z0 = math.cos(lat_rad) * _SLM
                if z0 < 1.0:
                    z0 = 1.0
                lon_mid = lon0[i] + 0.5 * dt * Uw[i] / z0
                lat_mid = lat0[i] + 0.5 * dt * Vw[i] / _SLM
                lon_mid = ((lon_mid + 180.0) % 360.0) - 180.0
                if lat_mid > 90.0:
                    lat_mid = 90.0
                elif lat_mid < -90.0:
                    lat_mid = -90.0
                lon_c[i] = lon_mid
                lat_c[i] = lat_mid
                if three_d:
                    z_c[i] = zs[i] + W[i] * 0.5 * dt
            else:
                z0m = math.cos(lat_k[i] * DEG2RAD) * _SLM
                if z0m < 1.0:
                    z0m = 1.0
                lon_new = lon0[i] + dt * Uw[i] / z0m
                lat_new = lat0[i] + dt * Vw[i] / _SLM
                lon_new = ((lon_new + 180.0) % 360.0) - 180.0
                if lat_new > 90.0:
                    lat_new = 90.0
                elif lat_new < -90.0:
                    lat_new = -90.0
                lon_c[i] = lon_new
                lat_c[i] = lat_new
                if three_d:
                    z_c[i] = zs[i] + W[i] * dt
        else:
            z0_k = math.cos(lat_k[i] * DEG2RAD) * _SLM
            if z0_k < 1.0:
                z0_k = 1.0
            dlon = dt * Uw[i] / z0_k
            dlat = dt * Vw[i] / _SLM
            dl[k, i] = dlon
            da[k, i] = dlat
            if k < 2:
                lon_n = ((lon0[i] + 0.5 * dlon) + 180.0) % 360.0 - 180.0
                lat_n = lat0[i] + 0.5 * dlat
            elif k == 2:
                lon_n = ((lon0[i] + dlon) + 180.0) % 360.0 - 180.0
                lat_n = lat0[i] + dlat
            else:
                continue
            if lat_n > 90.0:
                lat_n = 90.0
            elif lat_n < -90.0:
                lat_n = -90.0
            lon_c[i] = lon_n
            lat_c[i] = lat_n


@njit(parallel=True, cache=True)
def _final(kind, n, alive, failed, flagged, three_d, rk2_3d, lon0, lat0, zs, status_in,
           lon_c, lat_c, z_c, dl, da, nn0,
           gh_offsets, gh_node_ids, gh_cell_size, gh_lon_min, gh_lat_min,
           gh_nx, gh_ny, gh_wrap_lon, gh_far_rows,
           node_to_elems_count, node_to_elems, elem_nodes, nodes_lon, nodes_lat, node_xyz,
           node_depths, z_levels, exact, ov_new,
           lon_out, lat_out, z_out, status_out, nn_out, fr_out,
           need_exact, flag_lon, flag_lat, flag_site, end_elem):
    """The end of the step of integrator ``kind``: the end position, its
    anchor, the arrival check, the failure codes, the 3-D clamp (``end_elem``
    of the block's length: at the surface only, and the element of the end is
    written; empty: to the bed of the nearest node too)."""
    ALIVE = 1
    OUTSIDE = 3
    for i in prange(n):
        if not alive[i] or flagged[i] != 0:
            lon_out[i] = lon0[i]
            lat_out[i] = lat0[i]
            if three_d:
                z_out[i] = zs[i]
            status_out[i] = status_in[i]
            continue
        if failed[i] != 0:
            lon_out[i] = lon0[i]
            lat_out[i] = lat0[i]
            if three_d:
                z_out[i] = zs[i]
            status_out[i] = OUTSIDE
            fr_out[i] = _FR_INTERP
            nn_out[i] = nn0[i]
            continue
        if kind == 4:
            dlon = (dl[0, i] + 2.0 * dl[1, i] + 2.0 * dl[2, i] + dl[3, i]) / 6.0
            dlat = (da[0, i] + 2.0 * da[1, i] + 2.0 * da[2, i] + da[3, i]) / 6.0
            lon_new = ((lon0[i] + dlon) + 180.0) % 360.0 - 180.0
            lat_new = lat0[i] + dlat
            if lat_new > 90.0:
                lat_new = 90.0
            elif lat_new < -90.0:
                lat_new = -90.0
        else:
            lon_new = lon_c[i]
            lat_new = lat_c[i]
        if rk2_3d:
            if exact:
                nn_new = _grid_hash_nearest_exact(
                    lon_new, lat_new,
                    gh_offsets, gh_node_ids, gh_cell_size,
                    gh_lon_min, gh_lat_min, gh_nx, gh_ny, gh_wrap_lon,
                    nodes_lon, nodes_lat, node_xyz, gh_far_rows,
                )
            else:
                nn_new = _grid_hash_nearest_3x3(
                    lon_new, lat_new,
                    gh_offsets, gh_node_ids, gh_cell_size,
                    gh_lon_min, gh_lat_min, gh_nx, gh_ny, gh_wrap_lon,
                    nodes_lon, nodes_lat, node_xyz,
                )
            if nn_new < 0:
                nn_new = ov_new[i]
            if nn_new < 0:
                need_exact[i] = 1
                flag_site[i] = 2
                flag_lon[i] = lon_new
                flag_lat[i] = lat_new
                lon_out[i] = lon0[i]
                lat_out[i] = lat0[i]
                z_out[i] = zs[i]
                status_out[i] = status_in[i]
                continue
        else:
            nn_new = _fused_site_anchor(
                lon_new, lat_new,
                gh_offsets, gh_node_ids, gh_cell_size,
                gh_lon_min, gh_lat_min, gh_nx, gh_ny, gh_wrap_lon,
                nodes_lon, nodes_lat, node_xyz, exact, gh_far_rows,
            )
        e_new, in_dom = _find_containing_element_local(
            lon_new, lat_new, nn_new,
            node_to_elems, node_to_elems_count,
            elem_nodes, nodes_lon, nodes_lat,
        )
        if not in_dom:
            lon_out[i] = lon0[i]
            lat_out[i] = lat0[i]
            if three_d:
                z_out[i] = zs[i]
            status_out[i] = OUTSIDE
            fr_out[i] = _FR_OOB
            nn_out[i] = nn0[i]
        else:
            lon_out[i] = lon_new
            lat_out[i] = lat_new
            if three_d:
                z_new = z_c[i]
                if z_new < z_levels[0]:
                    z_new = z_levels[0]
                if end_elem.shape[0] > 0:
                    end_elem[i] = e_new
                else:
                    bottom = node_depths[nn_new]
                    if z_new > bottom:
                        z_new = bottom
                z_out[i] = z_new
            status_out[i] = ALIVE
            nn_out[i] = nn_new


# ---------------------------------------------------------------------------
# The host side
# ---------------------------------------------------------------------------

_NO_ARRAY = np.zeros(1, dtype=np.float64)
_NO_INT = np.full(1, -1, dtype=np.int32)


def _row(a, layer):
    return a if a.ndim == 1 else a[layer, :]


def _inputs_2d(family, core, kind, vel, mesh, dt, layer, vel_next, dt_to_next):
    """``(alpha0, alphas, (u_a, v_a, u_b, v_b, u_t, v_t))`` of a 2-D family,
    with the reference runner's checks (``_run_fused_2d``,
    ``_run_fused_euler_2d_pair``, ``_run_fused_2d_tinterp``,
    ``_run_fused_2d_bary_tinterp``)."""
    n_stage = len(_C[kind])
    if core == _CORE_LS:
        u = _row(vel.u, layer)
        v = _row(vel.v, layer)
        return 0.0, (0.0,) * n_stage, (u, v, u, v, u, v)
    if kind == _EULER:     # euler_2d_ls_pair
        a, b = vel.vel_a, vel.vel_b
        u_b, v_b = _row(b.u, layer), _row(b.v, layer)
        return (float(vel.alpha), (0.0,),
                (_row(a.u, layer), _row(a.v, layer), u_b, v_b, u_b, v_b))
    _ig._validate_time_aware_inputs(vel, vel_next, dt_to_next, dt)
    if core == _CORE_BARY and getattr(vel_next, "uv_layout", "element") != "node":
        raise ValueError(
            "_run_fused_2d_bary_tinterp requires node-layout vel_next, "
            f"got {getattr(vel_next, 'uv_layout', 'element')!r}")
    a = getattr(vel, "vel_a", vel)
    b = getattr(vel, "vel_b", vel_next)
    alpha0 = float(getattr(vel, "alpha", 0.0))
    arrays = (_row(a.u, layer), _row(a.v, layer), _row(b.u, layer), _row(b.v, layer),
              _row(vel_next.u, layer), _row(vel_next.v, layer))
    if core == _CORE_BARY:
        n_nodes = mesh.nodes_lon.shape[0]
        for name, arr in zip(("u_a", "v_a", "u_b", "v_b", "u_t", "v_t"), arrays):
            if arr.shape[0] != n_nodes:
                raise ValueError(
                    f"_run_fused_2d_bary_tinterp: {name} has {arr.shape[0]} "
                    f"values for {n_nodes} mesh nodes (not node layout?)")
    alphas = tuple(float(c) * dt / dt_to_next for c in _C[kind])
    return alpha0, alphas, arrays


def _block_scratch(n):
    return dict(
        nn_k=np.zeros(n, dtype=np.int64), U=np.zeros(n), V=np.zeros(n), W=np.zeros(n),
        ok=np.zeros(n, dtype=np.uint8), dl=np.zeros((4, n)), da=np.zeros((4, n)),
        failed=np.zeros(n, dtype=np.uint8), flagged=np.zeros(n, dtype=np.uint8))


def _stage_call(terms, k, lon_k, lat_k, z_k, sc, act, dt, time_dir, sl):
    U_w, V_w, ok_w = terms.stage(k, lon_k, lat_k, z_k, sc["U"], sc["V"], sc["ok"],
                                 act, dt, time_dir, sl=sl)
    return (np.ascontiguousarray(U_w, dtype=np.float64),
            np.ascontiguousarray(V_w, dtype=np.float64),
            np.ascontiguousarray(ok_w, dtype=np.uint8))


def _blocks(P, block):
    for b0 in range(0, P, block):
        yield slice(b0, min(P, b0 + block))


def _run_twin(family, state, vel, mesh, dt, time_dir, layer, terms, alive, block, kw,
              outs, nn1=None, ov_mid=None, ov_new=None, end_elem=_ig._NO_ELEM):
    """Run the fused twin of ``family`` over ``alive`` in blocks, writing ``outs`` and, unless
    it is empty, ``end_elem``."""
    kind, geometry, core = FAMILIES[family]
    C = _C[kind]
    n_stage = len(C)
    gh = _ig._mesh_gh_args(mesh)
    node_xyz = _ig._require_node_xyz(mesh)
    exact = _ig._exact_nearest_on(mesh)
    three_d = geometry != "2d"
    rk2_3d = geometry == "rk2_3d"
    z_levels = _ig._get_z_levels(mesh) if three_d else _NO_ARRAY
    node_depths = np.asarray(mesh.depth, dtype=np.float64) if three_d else _NO_ARRAY
    if rk2_3d:
        exact = bool((mesh.metadata or {}).get("exact_nearest", False))
    lock = _lock_of(terms)
    for sl in _blocks(state.n_particles, block):
        n = sl.stop - sl.start
        al = np.ascontiguousarray(alive[sl])
        act = al.astype(np.uint8)
        lon0 = np.ascontiguousarray(state.lon[sl])
        lat0 = np.ascontiguousarray(state.lat[sl])
        zs = np.ascontiguousarray(state.z[sl])
        lon_k, lat_k, z_k = lon0.copy(), lat0.copy(), zs.copy()
        lon_c, lat_c, z_c = lon0.copy(), lat0.copy(), zs.copy()
        sc = _block_scratch(n)
        nn0 = None
        if lock is not None:
            am = np.zeros(n, dtype=np.uint8)
            w_hold = lock.alpha[sl] == 1.0
        for k in range(n_stage):
            if geometry == "2d":
                _ocean_2d(core, n, act, lon_k, lat_k, kw["alpha0"], kw["alphas"][k], time_dir,
                          *gh, mesh.node_to_elems_count, mesh.node_to_elems,
                          mesh.elem_center_lon, mesh.elem_center_lat, mesh.elem_nodes,
                          mesh.nodes_lon, mesh.nodes_lat, node_xyz, kw["r_earth"],
                          *kw["arrays"], exact, sc["nn_k"], sc["U"], sc["V"], sc["ok"])
            elif geometry == "euler_3d":
                _ocean_euler_3d(n, act, lon_k, lat_k, z_k, time_dir, *gh,
                                mesh.node_to_elems_count, mesh.node_to_elems,
                                mesh.elem_center_lon, mesh.elem_center_lat, mesh.elem_nodes,
                                mesh.nodes_lon, mesh.nodes_lat, node_xyz, node_depths, z_levels,
                                kw["u"], kw["v"], kw["w"], kw["w_method"], exact,
                                sc["nn_k"], sc["U"], sc["V"], sc["W"], sc["ok"])
            else:
                _ocean_rk2_3d(k, n, act, lon_k, lat_k, z_k, np.ascontiguousarray(nn1[sl]),
                              kw["alpha0"], kw["alphas"][k], time_dir, *gh,
                              mesh.node_to_elems_count, mesh.node_to_elems, mesh.elem_nodes,
                              mesh.nodes_lon, mesh.nodes_lat, node_xyz, node_depths, z_levels,
                              *kw["arrays"], kw["r_earth"], kw["w_code"], exact,
                              np.ascontiguousarray(ov_mid[sl]), sc["nn_k"], sc["U"], sc["V"],
                              sc["W"], sc["ok"], sc["flagged"], outs["need_exact"][sl],
                              outs["flag_lon"][sl], outs["flag_lat"][sl],
                              outs["flag_site"][sl])
            if k == 0:
                nn0 = sc["nn_k"].copy()
            U_w, V_w, ok_w = _stage_call(terms, k, lon_k, lat_k, z_k, sc, act, dt, time_dir, sl)
            if lock is not None:
                U_w, V_w, ok_w = _ice.lock_stage(
                    lock, mesh, _ice.lock_stage_time(terms.t_start, dt, time_dir, terms.c, k),
                    time_dir, lon_k, lat_k, U_w, V_w, ok_w, act, am=am, sl=sl)
                if three_d:
                    sc["W"][w_hold] = 0.0
            _combine(kind, k, n, act, U_w, V_w, ok_w, sc["W"], three_d, lon0, lat0, zs, lat_k,
                     dt, sc["dl"], sc["da"], lon_c, lat_c, z_c, outs["U"][sl], outs["V"][sl],
                     outs["W"][sl], sc["failed"])
            if k < n_stage - 1:
                lon_k, lon_c = lon_c, lon_k
                lat_k, lat_c = lat_c, lat_k
                z_k, z_c = z_c, z_k
        _final(kind, n, al, sc["failed"], sc["flagged"], three_d, rk2_3d, lon0, lat0, zs,
               np.ascontiguousarray(state.status[sl]), lon_c, lat_c, z_c, sc["dl"], sc["da"],
               nn0, *gh, mesh.node_to_elems_count, mesh.node_to_elems, mesh.elem_nodes,
               mesh.nodes_lon, mesh.nodes_lat, node_xyz, node_depths, z_levels, exact,
               _NO_INT if ov_new is None else np.ascontiguousarray(ov_new[sl]),
               outs["lon"][sl], outs["lat"][sl], outs["z"][sl], outs["status"][sl],
               outs["nn"][sl], outs["fr"][sl], outs["need_exact"][sl], outs["flag_lon"][sl],
               outs["flag_lat"][sl], outs["flag_site"][sl], end_elem[sl])
        if lock is not None:
            _hold_block(outs, sl, am, al, sc, lon0, lat0, zs, state.status[sl], nn0, three_d,
                        end_elem)


def _hold_block(outs, sl, am, al, sc, lon0, lat0, zs, status_in, nn0, three_d, end_elem):
    """The lock's hold of one block after the final pass: a slot with an all-masked stage,
    no failed stage and no flag gets its step-start position (and depth), status and anchor
    back, no failure code, no element of the end and no end-anchor flag; ``outs["am"]`` is 1
    there."""
    hold = (am != 0) & al & (sc["failed"] == 0) & (sc["flagged"] == 0)
    if hold.any():
        outs["lon"][sl][hold] = lon0[hold]
        outs["lat"][sl][hold] = lat0[hold]
        if three_d:
            outs["z"][sl][hold] = zs[hold]
        outs["status"][sl][hold] = status_in[hold]
        outs["nn"][sl][hold] = nn0[hold]
        outs["fr"][sl][hold] = 0
        if end_elem.size:
            end_elem[sl][hold] = -1
        end_flag = hold & (outs["flag_site"][sl] == 2)
        outs["need_exact"][sl][end_flag] = 0
        outs["flag_site"][sl][end_flag] = 0
        outs["flag_lon"][sl][end_flag] = 0.0
        outs["flag_lat"][sl][end_flag] = 0.0
    outs["am"][sl] = hold


def _fresh_outs(state, lock=None):
    P = state.n_particles
    outs = {"lon": state.lon.copy(), "lat": state.lat.copy(), "z": state.z.copy(),
            "status": state.status.copy(), "nn": state.nearest_node.copy(),
            "U": np.zeros(P), "V": np.zeros(P), "W": np.zeros(P),
            "fr": np.zeros(P, dtype=np.int8), "need_exact": np.zeros(P, dtype=np.int8),
            "flag_lon": np.zeros(P), "flag_lat": np.zeros(P),
            "flag_site": np.zeros(P, dtype=np.int8)}
    if lock is not None:
        outs["am"] = np.zeros(P, dtype=np.uint8)
    return outs


def _lock_of(terms):
    """The lock of the lock pass and the hold: ``terms.lock``, None without one and for a
    lock of kind ``field``, which ``terms.stage`` applies itself."""
    lock = getattr(terms, "lock", None)
    return None if getattr(lock, "field", None) is not None else lock


def _set_all_masked(terms, outs):
    """``lock.all_masked`` from the held slots of a fused twin (nothing without a lock)."""
    lock = _lock_of(terms)
    if lock is not None:
        lock.all_masked[:] = outs["am"]


def _fused_2d(family, state, vel, mesh, dt, time_dir, layer, terms, block, kwargs):
    kind, _geometry, core = FAMILIES[family]
    alpha0, alphas, arrays = _inputs_2d(family, core, kind, vel, mesh, dt, layer,
                                        kwargs.get("vel_next"), kwargs.get("dt_to_next"))
    kw = {"alpha0": alpha0, "alphas": alphas, "arrays": arrays,
          "r_earth": float(mesh.r_earth) if core == _CORE_BARY else 0.0}
    outs = _fresh_outs(state, _lock_of(terms))
    _run_twin(family, state, vel, mesh, dt, time_dir, layer, terms, state.alive_mask, block,
              kw, outs)
    _set_all_masked(terms, outs)
    return state.replace(
        lon=outs["lon"], lat=outs["lat"], z=state.z.copy(),
        status=outs["status"], nearest_node=outs["nn"],
        u=outs["U"], v=outs["V"], w=None,
        failure_reason=_ig._merge_fused_failure(state.failure_reason, outs["fr"]),
    )


def _fused_euler_3d(family, state, vel, mesh, dt, time_dir, layer, terms, block, end_elem,
                    kwargs):
    w_interp = kwargs.get("w_interp", "leastsq")
    kw = {"u": vel.u, "v": vel.v, "w": vel.w,
          "w_method": _ig._W_METHOD_MAP.get(w_interp, _ig.W_LEASTSQ)}
    outs = _fresh_outs(state, _lock_of(terms))
    _run_twin(family, state, vel, mesh, dt, time_dir, layer, terms, state.alive_mask, block,
              kw, outs, end_elem=end_elem)
    _set_all_masked(terms, outs)
    return state.replace(
        lon=outs["lon"], lat=outs["lat"], z=outs["z"],
        status=outs["status"], nearest_node=outs["nn"],
        u=outs["U"], v=outs["V"], w=outs["W"],
        failure_reason=_ig._merge_fused_failure(state.failure_reason, outs["fr"]),
    )


def _rk2_3d_inputs(vel, vel_next, dt_to_next, mesh, dt, w_code):
    """The reference runner's checks and arrays (``_run_fused_rk2_3d_bary_tinterp``)."""
    if w_code not in (_ig.W_NEAREST, _ig.W_BARYCENTRIC):
        raise ValueError(f"unsupported w_code {w_code} for the fused 3-D "
                         "barycentric kernel (nearest/barycentric only)")
    if getattr(vel, "uv_layout", "element") != "node":
        raise ValueError(
            "_run_fused_rk2_3d_bary_tinterp requires node-layout vel, "
            f"got {getattr(vel, 'uv_layout', 'element')!r}")
    if hasattr(vel, "vel_a") and float(getattr(vel, "alpha", 1.0)) == 0.0:
        raise ValueError(
            "_run_fused_rk2_3d_bary_tinterp: endpoint LazyLerpField "
            "payload (alpha0 == 0.0) is not supported by the fused "
            "kernel — use the unfused path")
    site = "_run_fused_rk2_3d_bary_tinterp"
    named = []
    if hasattr(vel, "vel_a"):
        named += [("vel.vel_a", vel.vel_a), ("vel.vel_b", vel.vel_b)]
    named.append(("vel", vel))
    if vel_next is not None:
        named.append(("vel_next", vel_next))
    placement = _ig._fused_3d_uv_placement(site, named)
    if placement != "layer":
        raise ValueError(f"the velocity terms have no twin of the depth-linear 3-D kernel "
                         f"(uv_vertical {placement!r})")
    if vel_next is None:
        a = getattr(vel, "vel_a", vel)
        u_a, v_a, w_a = a.u, a.v, a.w
        u_b, v_b, w_b = u_a, v_a, w_a
        u_t, v_t, w_t = u_a, v_a, w_a
        alpha0 = float(getattr(vel, "alpha", 0.0))
        if hasattr(vel, "vel_a"):
            b = vel.vel_b
            u_b, v_b, w_b = b.u, b.v, b.w
        alphas = (0.0, 0.0)
    else:
        _ig._validate_time_aware_inputs(vel, vel_next, dt_to_next, dt)
        if getattr(vel_next, "uv_layout", "element") != "node":
            raise ValueError(
                "_run_fused_rk2_3d_bary_tinterp requires node-layout "
                f"vel_next, got {getattr(vel_next, 'uv_layout', 'element')!r}")
        a = getattr(vel, "vel_a", vel)
        b = getattr(vel, "vel_b", vel_next)
        alpha0 = float(getattr(vel, "alpha", 0.0))
        u_a, v_a, w_a = a.u, a.v, a.w
        u_b, v_b, w_b = b.u, b.v, b.w
        u_t, v_t, w_t = vel_next.u, vel_next.v, vel_next.w
        alphas = tuple(float(c) * dt / dt_to_next for c in (0.0, 0.5))
        _ig._fused_3d_optional_payload_checks(a, b)
        _ig._fused_3d_optional_payload_checks(a, vel_next)
    _ig._fused_3d_bary_field_checks(
        mesh,
        [("u_a", u_a), ("v_a", v_a), ("u_b", u_b), ("v_b", v_b),
         ("u_t", u_t), ("v_t", v_t)],
        [("w_a", w_a), ("w_b", w_b), ("w_t", w_t)],
        uv_vertical=placement,
    )
    return {"alpha0": alpha0, "alphas": alphas,
            "arrays": (u_a, v_a, u_b, v_b, u_t, v_t, w_a, w_b, w_t),
            "r_earth": float(mesh.r_earth), "w_code": int(w_code)}


def _fused_rk2_3d(family, state, vel, mesh, dt, time_dir, layer, terms, block, end_elem,
                  kwargs):
    w_interp = kwargs.get("w_interp", "leastsq")
    w_code = _ig.W_NEAREST if w_interp == "nearest" else _ig.W_BARYCENTRIC
    vel_next = kwargs.get("vel_next")
    dt_to_next = kwargs.get("dt_to_next")
    kw = _rk2_3d_inputs(vel, vel_next, dt_to_next, mesh, dt, w_code)
    alive = state.alive_mask
    alive_idx = np.where(alive)[0]
    nn1 = state.nearest_node.copy()
    if alive_idx.size > 0:
        nn1[alive_idx] = _ig.find_nearest_nodes(mesh, state.lon[alive_idx],
                                                state.lat[alive_idx])

    def run_kernel(alive_arr, ov_mid, ov_new):
        outs = _fresh_outs(state, _lock_of(terms))
        _run_twin(family, state, vel, mesh, dt, time_dir, layer, terms, alive_arr, block, kw,
                  outs, nn1=nn1, ov_mid=ov_mid, ov_new=ov_new, end_elem=end_elem)
        return outs

    outs, flagged = _ig._run_fused_3d_with_heal(run_kernel, state, mesh, state.n_particles)
    _set_all_masked(terms, outs)
    result = state.replace(
        lon=outs["lon"], lat=outs["lat"], z=outs["z"],
        status=outs["status"], nearest_node=outs["nn"],
        u=outs["U"], v=outs["V"], w=outs["W"],
        failure_reason=_ig._merge_fused_failure(state.failure_reason, outs["fr"]),
    )
    if flagged.any():
        hook = functools.partial(terms.stage, step_len=dt, time_dir=time_dir)
        lock_kw = {}
        if _lock_of(terms) is not None:
            hooks = _LockHooks(terms, mesh, dt, time_dir, flagged & state.alive_mask)
            hook = hooks.stage
            lock_kw = hooks.keywords()
        result = _ig._splice_exact_rerun(
            result, state, flagged,
            lambda sub: _ig._rk2_step_unfused(
                sub, vel, mesh, dt, time_dir, 0, True,
                w_interp=_ig._W_CODE_NAME[int(w_code)],
                vel_next=vel_next, dt_to_next=dt_to_next,
                uv_interp="barycentric", stage_hook=hook, end_elem=end_elem, **lock_kw))
    return result


class _LockHooks:
    """The lock of an unfused step: :meth:`stage` (the terms, then
    :func:`kelp.numerics.ice_drift.lock_stage` on the stage's mask) and :meth:`final`
    (the hold: an all-masked stage and no failed one; ``lock.all_masked`` is written for
    the particles of ``alive``)."""

    def __init__(self, terms, mesh, dt, time_dir, alive):
        self.terms = terms
        self.lock = terms.lock
        self.mesh = mesh
        self.dt = dt
        self.time_dir = time_dir
        self.alive = np.asarray(alive, dtype=bool)
        self.am = np.zeros(self.alive.shape[0], dtype=np.uint8)

    def stage(self, k, lon, lat, z, U, V, ok, mask):
        U, V, ok = self.terms.stage(k, lon, lat, z, U, V, ok, mask, step_len=self.dt,
                                    time_dir=self.time_dir)
        s = _ice.lock_stage_time(self.terms.t_start, self.dt, self.time_dir, self.terms.c, k)
        return _ice.lock_stage(self.lock, self.mesh, s, self.time_dir, lon, lat, U, V, ok,
                               mask, am=self.am)

    def final(self, lon_new, lat_new, z_new, any_failed):
        hold = (self.am != 0) & self.alive & ~np.asarray(any_failed, dtype=bool)
        self.lock.all_masked[self.alive] = hold[self.alive]
        return hold

    def keywords(self):
        """The keywords of the unfused functions: ``final_hook`` and ``w_hold``."""
        return {"final_hook": self.final, "w_hold": self.lock.alpha == 1.0}


def _unfused(kind, state, vel, mesh, dt, time_dir, layer, terms, end_elem, kwargs):
    """The unfused function of ``kind`` with the terms as its stage hook, called with
    the step function's own arguments."""
    hook = functools.partial(terms.stage, step_len=dt, time_dir=time_dir)
    lock_kw = {}
    if _lock_of(terms) is not None:
        hooks = _LockHooks(terms, mesh, dt, time_dir, state.alive_mask)
        hook = hooks.stage
        lock_kw = hooks.keywords()
    w_interp = kwargs.get("w_interp", "leastsq")
    uv_interp = kwargs.get("uv_interp", "leastsq")
    edge_leastsq_bc = kwargs.get("edge_leastsq_bc", "freeslip")
    Dmin = kwargs.get("Dmin", 0.5)
    z0b_min = kwargs.get("z0b_min", 0.1)
    vel_next = kwargs.get("vel_next", None)
    dt_to_next = kwargs.get("dt_to_next", None)
    sigma_eta_end = kwargs.get("sigma_eta_end", None)
    sigma_eta_start = kwargs.get("sigma_eta_start", None)
    is3d = _ig._is_3d(vel)
    if kind == _EULER:
        if _ig.HAS_NUMBA and not is3d:
            return _ig._euler_step_unfused(state, vel, mesh, dt, time_dir, layer, is3d,
                                           w_interp=w_interp, Dmin=Dmin, z0b_min=z0b_min,
                                           uv_interp=uv_interp,
                                           edge_leastsq_bc=edge_leastsq_bc, stage_hook=hook,
                                           **lock_kw)
        return _ig._euler_step_unfused(state, vel, mesh, dt, time_dir, layer, is3d,
                                       w_interp=w_interp, vel_next=vel_next,
                                       dt_to_next=dt_to_next, Dmin=Dmin, z0b_min=z0b_min,
                                       uv_interp=uv_interp, edge_leastsq_bc=edge_leastsq_bc,
                                       sigma_eta_end=sigma_eta_end,
                                       sigma_eta_start=sigma_eta_start, stage_hook=hook,
                                       end_elem=end_elem, **lock_kw)
    fn = _ig._rk2_step_unfused if kind == _RK2 else _ig._rk4_step_unfused
    return fn(state, vel, mesh, dt, time_dir, layer, is3d,
              w_interp=w_interp, vel_next=vel_next, dt_to_next=dt_to_next,
              Dmin=Dmin, z0b_min=z0b_min, uv_interp=uv_interp,
              recon=kwargs.get("recon", None), edge_leastsq_bc=edge_leastsq_bc,
              sigma_eta_end=sigma_eta_end, sigma_eta_start=sigma_eta_start,
              stage_hook=hook, end_elem=end_elem, **lock_kw)


def _kind_of_terms(terms):
    n = len(tuple(terms.c))
    for kind, c in _C.items():
        if len(c) == n:
            return kind
    raise ValueError(f"the velocity terms' stage fractions c = {tuple(terms.c)} belong to no "
                     "integrator (Euler (0,), RK2 (0, 0.5), RK4 (0, 0.5, 0.5, 1))")


def generic_step(family: str, state, vel, mesh, dt: float, time_dir: float, layer: int,
                 terms, *, block: int = DEFAULT_BLOCK, end_elem=_ig._NO_ELEM, **kwargs):
    """One integrator step of ``family`` with the velocity terms ``terms``.

    Parameters
    ----------
    family : str
        The family :func:`kelp.numerics.integrators._fused_choice` names for
        this step: a name of :data:`FAMILIES` (the fused twins), ``"unfused"``
        or a family of :data:`kelp.numerics.integrators.UNFUSED_WITH_TERMS`
        (the same step), ``"side_3d"``, or a refused family.
    state, vel, mesh, dt, time_dir, layer
        The step function's arguments (``dt`` the step length, > 0).
    terms : VelocityTerms
        Read by attribute: ``c`` (the stage fractions; their count gives the
        integrator), the method ``stage`` (the aux, term and guard steps),
        ``t_start`` and ``lock`` (the velocity lock, or None; its
        ``all_masked`` is zeroed and filled by the step).
    block : int
        Particle slots per block of a fused twin (> 0); the result does not
        depend on it.
    end_elem : np.ndarray
        3-D on z-levels, as in :func:`kelp.numerics.integrators._rk4_step_unfused`:
        of length ``P``, the element where each particle ended is written and the
        depth is not clamped to the bed; empty: it is.
    **kwargs
        The step function's keyword arguments (``w_interp``, ``uv_interp``,
        ``vel_next``, ``dt_to_next``, ``recon``, ...), ``diffusion`` excluded
        (the step function applies its kicks to the result) except for
        ``"side_3d"``, whose step makes them; ``integrator``
        (``"euler"``, ``"rk2"``, ``"rk4"``) may name the integrator, which
        must agree with ``terms.c``.

    Returns
    -------
    ParticleState
        The state after the step, as the reference runner of the family
        returns it; bit for bit that state when every term is zero.

    Raises
    ------
    ValueError
        A refused or unknown family, a block size below 1, stage fractions of
        another integrator, a lock of another particle count or another
        ``time_dir`` than the step's.
    """
    block = int(block)
    if block < 1:
        raise ValueError(f"block must be >= 1, got {block}")
    kind = _kind_of_terms(terms)
    lock = getattr(terms, "lock", None)
    if lock is not None:
        if lock.alpha.shape[0] != state.n_particles:
            raise ValueError(f"the velocity lock has {lock.alpha.shape[0]} particles, the "
                             f"state {state.n_particles}")
        if float(lock.time_dir) != float(time_dir):
            raise ValueError(f"the velocity lock's time_dir {float(lock.time_dir):+g} is not "
                             f"the step's time_dir {float(time_dir):+g}")
        lock.all_masked[:] = 0
    named = kwargs.pop("integrator", None)
    if named is not None and _KIND_OF.get(named) != kind:
        raise ValueError(f"the velocity terms' stage fractions c = {tuple(terms.c)} are not "
                         f"those of the integrator {named!r}")
    if tuple(float(x) for x in terms.c) != _C[kind]:
        raise ValueError(f"the velocity terms' stage fractions c = {tuple(terms.c)}; "
                         f"{_NAMES[kind]} has {_C[kind]}")
    if family in _ig.REFUSED_FAMILIES:
        raise ValueError(f"the integrator family {family!r} has no twin in the generic RK "
                         "driver: velocity terms (velocity_add) are refused with it in this "
                         "version")
    if family == "side_3d":
        from kelp.numerics.side_velocity import side_step_3d
        kwargs["stage_hook"] = functools.partial(terms.stage, step_len=dt, time_dir=time_dir)
        if _lock_of(terms) is not None:
            hooks = _LockHooks(terms, mesh, dt, time_dir, state.alive_mask)
            kwargs.update(hooks.keywords(), stage_hook=hooks.stage, kh_scale=lock.kh_scale)
        return side_step_3d(state, vel, mesh, dt, time_dir, _NAMES[kind], kwargs)
    if family == "unfused" or family in _ig.UNFUSED_WITH_TERMS:
        return _unfused(kind, state, vel, mesh, dt, time_dir, layer, terms, end_elem, kwargs)
    if family not in FAMILIES:
        raise ValueError(f"unknown integrator family {family!r}; valid: "
                         f"{', '.join(sorted((*FAMILIES, *_ig.UNFUSED_WITH_TERMS)))}, "
                         "side_3d, unfused")
    fam_kind, geometry, _core = FAMILIES[family]
    if fam_kind != kind:
        raise ValueError(f"the family {family!r} is a {_NAMES[fam_kind]} family; the velocity "
                         f"terms' stage fractions are those of {_NAMES[kind]}")
    if geometry == "2d":
        return _fused_2d(family, state, vel, mesh, dt, time_dir, layer, terms, block, kwargs)
    if geometry == "euler_3d":
        return _fused_euler_3d(family, state, vel, mesh, dt, time_dir, layer, terms, block,
                               end_elem, kwargs)
    return _fused_rk2_3d(family, state, vel, mesh, dt, time_dir, layer, terms, block, end_elem,
                         kwargs)
