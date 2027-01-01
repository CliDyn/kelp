"""Scalar field sampling at particle positions.

Samples node-based scalar fields of shape ``(N,)`` (2D), ``(K-1, N)``
(mid-layer 3D) or ``(K, N)`` (interface 3D) at arbitrary particle
positions.  Supports four horizontal interpolation methods:

    "nearest"    — value at the nearest node (fast, no spatial smoothing)
    "leastsq"    — planar least-squares fit over the 1-ring stencil
    "barycentric"— barycentric blend inside the containing element
    "idw"        — inverse-distance-weighted 1-ring average

Design principles
-----------------
- **Direction-free**: every result is a plain scalar, unaffected by the
  direction of integration.  Any delegation to W-interpolation machinery
  MUST hardcode ``time_dir=+1.0`` so no sign is baked in.
- **Fallback semantics**: every method falls back gracefully to the
  nearest-node value when the stencil is degenerate (< 3 neighbours,
  singular normal matrix, no containing element found).
- **NaN for dead/invalid particles**: dead particles (``alive=False``)
  or particles with ``nearest < 0`` produce ``NaN`` in the output.

See docs/field_sampling.md.

Numba hot-path kernels use the project's standard try/except fallback
so the module is importable without Numba (tests run either way).
"""
from __future__ import annotations

import copy
from typing import NamedTuple, Sequence

import numpy as np

try:
    from numba import get_num_threads, get_thread_id, njit, prange
    HAS_NUMBA = True
except ImportError:  # pragma: no cover
    HAS_NUMBA = False

    def njit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator

    def prange(*args, **kwargs):
        return range(*args)

    def get_num_threads() -> int:
        return 1

    def get_thread_id() -> int:
        return 0


from ..core.mesh import Mesh, find_nearest_nodes, _seam_safe_lon0
from .diffusion import _interface
from .side_velocity import sample_side_cells
from .vertical import (
    _MAX_NEIGHBOURS,
    _collect_neighbour_nodes_into,
    interp_w_spatial,
)
from .vertical_sigma import interp_w_sigma_spatial, sigma_column_height


# ---------------------------------------------------------------------------
# Method code constants (int flags for Numba — no string dispatch inside njit)
# ---------------------------------------------------------------------------

S_NEAREST = 0
S_LEASTSQ = 1
S_BARYCENTRIC = 2
S_IDW = 3

_METHOD_CODES = {
    "nearest": S_NEAREST,
    "leastsq": S_LEASTSQ,
    "barycentric": S_BARYCENTRIC,
    "idw": S_IDW,
}

_VALID_METHODS = sorted(_METHOD_CODES)

# Unused columns at the end of a thread's short scratch row (64 bytes or
# more): rows of two threads in one cache line slow both threads down.
_ROW_GAP = 16


# ---------------------------------------------------------------------------
# Core 2D horizontal combine kernel
# ---------------------------------------------------------------------------
#
# Why a dedicated kernel instead of reusing vertical.py's per-method helpers
# (_interp_w_*_single): those bake vertical interpolation AND the integration
# ``time_dir`` sign into one fused W-kernel.  Scalar sampling is direction-free
# and needs the vertical interp done separately (with per-neighbour bottom-aware
# clamping in the 3D loops), so it operates on already-vertically-resolved node
# values — hence this standalone horizontal-only combine.

@njit(cache=True)
def _wachspress_weights_quad_into(
    px: float,
    py: float,
    x_n: np.ndarray,
    y_n: np.ndarray,
    out: np.ndarray,
) -> None:
    """Product-form Wachspress weights for a convex quad, written into *out*."""
    a0 = (x_n[0] - px) * (y_n[1] - py) - (x_n[1] - px) * (y_n[0] - py)
    a1 = (x_n[1] - px) * (y_n[2] - py) - (x_n[2] - px) * (y_n[1] - py)
    a2 = (x_n[2] - px) * (y_n[3] - py) - (x_n[3] - px) * (y_n[2] - py)
    a3 = (x_n[3] - px) * (y_n[0] - py) - (x_n[0] - px) * (y_n[3] - py)

    c0 = (x_n[0] - x_n[3]) * (y_n[1] - y_n[3]) - (x_n[1] - x_n[3]) * (y_n[0] - y_n[3])
    c1 = (x_n[1] - x_n[0]) * (y_n[2] - y_n[0]) - (x_n[2] - x_n[0]) * (y_n[1] - y_n[0])
    c2 = (x_n[2] - x_n[1]) * (y_n[3] - y_n[1]) - (x_n[3] - x_n[1]) * (y_n[2] - y_n[1])
    c3 = (x_n[3] - x_n[2]) * (y_n[0] - y_n[2]) - (x_n[0] - x_n[2]) * (y_n[3] - y_n[2])

    w0 = c0 * a1 * a2
    w1 = c1 * a2 * a3
    w2 = c2 * a3 * a0
    w3 = c3 * a0 * a1

    s = 0.0
    s += w0
    s += w1
    s += w2
    s += w3

    out[0] = w0 / s
    out[1] = w1 / s
    out[2] = w2 / s
    out[3] = w3 / s


@njit(cache=True)
def _plane_cofactors(a11, a12, a13, a22, a23, a33):
    """What the constant term of a least-squares plane needs of its symmetric
    normal matrix: ``(b11, b12, b13, inv, ok)``, the term being
    ``(b11 * f + b12 * f1 + b13 * f2) * inv``.  ``ok`` False: singular."""
    a21 = a12; a31 = a13; a32 = a23
    det = (a11 * a22 * a33
           + a12 * a23 * a31
           + a13 * a21 * a32
           - a13 * a22 * a31
           - a12 * a21 * a33
           - a11 * a23 * a32)
    # scale-relative singularity guard — see interpolate._plane_at_origin
    if abs(det) < 1e-12 or abs(det) < 1e-12 * abs(a11 * a22 * a33):
        return 0.0, 0.0, 0.0, 0.0, False
    inv = 1.0 / abs(det)
    b11 = a22 * a33 - a23 * a32
    b12 = a13 * a32 - a12 * a33
    b13 = a12 * a23 - a13 * a22
    return b11, b12, b13, inv, True


@njit(cache=True)
def _blend_stencil(vals, pos, w, nv):
    """Blend of the ``nv`` vertices (4, 3 or 0) of :func:`_find_bary_stencil`.

    ``vals[pos[k]]`` is the value of vertex ``k``; the result is ``vals[0]``,
    the nearest node's, without a stencil or where a vertex has no finite
    value (a coastal or bottom fill)."""
    if nv == 4:
        acc = 0.0
        for k in range(4):
            val = vals[pos[k]]
            if not np.isfinite(val):
                return vals[0]
            acc += w[k] * val
        return acc
    if nv == 3:
        v0 = vals[pos[0]]
        v1 = vals[pos[1]]
        v2 = vals[pos[2]]
        if np.isfinite(v0) and np.isfinite(v1) and np.isfinite(v2):
            return w[0] * v0 + w[1] * v1 + w[2] * v2
    return vals[0]


@njit(cache=True)
def _combine_horizontal(
    node_vals: np.ndarray,
    neigh: np.ndarray,
    n_neigh: int,
    lon_p: float,
    lat_p: float,
    nodes_lon: np.ndarray,
    nodes_lat: np.ndarray,
    nn: int,
    method_code: int,
    elem_nodes: np.ndarray,
    node_to_elems: np.ndarray,
    node_to_elems_count: np.ndarray,
    verts: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    wts: np.ndarray,
) -> float:
    """Combine 1-ring node values at particle position using chosen method.

    Parameters
    ----------
    node_vals : np.ndarray, shape ``(n_neigh,)``
        Scalar values at each neighbour node (same order as ``neigh``).
    neigh : np.ndarray, shape ``(64,)``
        Fixed-size neighbour node index array (first ``n_neigh`` valid).
    n_neigh : int
        Number of valid entries in ``neigh``.
    lon_p, lat_p : float
        Particle position in degrees.
    nodes_lon, nodes_lat : np.ndarray, shape ``(N,)``
        Mesh node coordinates in degrees.
    nn : int
        Nearest node index (= neigh[0]).
    method_code : int
        One of ``S_NEAREST``, ``S_LEASTSQ``, ``S_BARYCENTRIC``, ``S_IDW``.
    elem_nodes : np.ndarray, shape ``(E, max_verts)``
        Element connectivity (0-based, -1 padded).
    node_to_elems, node_to_elems_count : np.ndarray
        Node-to-element adjacency.
    verts, vx, vy, wts : np.ndarray
        Scratch of the caller for the barycentric method (nothing is
        allocated per particle): ``(max_verts,)`` the first three, ``(4,)``
        the last.

    Returns
    -------
    float
        Interpolated scalar value.  Falls back to ``node_vals[0]`` (the
        nearest-node value) on any degenerate case.
    """
    SLM = 111120.0  # METERS_PER_DEG_LAT
    DEG2R = 0.017453292519943295  # DEG2RAD

    # Fallback value: nearest-node
    fallback = node_vals[0]

    if method_code == S_NEAREST:
        return fallback

    # IDW: inverse-distance-squared weighting over the 1-ring
    if method_code == S_IDW:
        z0 = np.cos(lat_p * DEG2R) * SLM
        if z0 < 1.0:
            z0 = 1.0

        sum_w = 0.0
        sum_wv = 0.0
        for i in range(n_neigh):
            nd = neigh[i]
            dlon = ((nodes_lon[nd] - lon_p + 180.0) % 360.0) - 180.0
            dx = dlon * z0
            dy = (nodes_lat[nd] - lat_p) * SLM
            d2 = dx * dx + dy * dy

            if d2 < 1e-12:
                # Coincident with a node — return its RAW value, even a
                # fill NaN: the sample point IS that node, and blending
                # the remaining ring would invent water on a dry spot
                # (same raw contract as method='nearest').
                return node_vals[i]

            if not np.isfinite(node_vals[i]):
                # coastal/bottom fill value — skip, don't poison the sum
                continue

            w = 1.0 / d2
            sum_w += w
            sum_wv += w * node_vals[i]

        if sum_w < 1e-30:
            return fallback
        return sum_wv / sum_w

    # BARYCENTRIC: the containing element in the 1-ring of nn
    if method_code == S_BARYCENTRIC:
        # the positions in neigh replace the vertices in verts
        nv = _find_bary_stencil(
            lon_p, lat_p, nn, neigh, n_neigh, nodes_lon, nodes_lat,
            elem_nodes, node_to_elems, node_to_elems_count,
            verts, vx, vy, verts, wts)
        return _blend_stencil(node_vals, verts, wts, nv)

    # LEASTSQ: planar fit a0 + a1*dx + a2*dy over the 1-ring in
    # CENTERED metric coords (dx, dy relative to particle position —
    # eliminates catastrophic cancellation)
    if method_code == S_LEASTSQ:
        if n_neigh < 3:
            return fallback

        z0 = np.cos(lat_p * DEG2R) * SLM
        if z0 < 1.0:
            z0 = 1.0

        # Build symmetric 3×3 normal matrix and RHS
        a11 = 0.0; a12 = 0.0; a13 = 0.0
        a22 = 0.0; a23 = 0.0; a33 = 0.0
        f0 = 0.0; f1 = 0.0; f2 = 0.0

        n_fin = 0
        for i in range(n_neigh):
            nd = neigh[i]
            val = node_vals[i]
            if not np.isfinite(val):
                # coastal/bottom fill value — skip, don't poison the fit
                continue
            n_fin += 1

            dlon = ((nodes_lon[nd] - lon_p + 180.0) % 360.0) - 180.0
            ex = dlon * z0
            ey = (nodes_lat[nd] - lat_p) * SLM

            a11 += 1.0
            a12 += ex
            a13 += ey
            a22 += ex * ex
            a23 += ex * ey
            a33 += ey * ey
            f0 += val
            f1 += val * ex
            f2 += val * ey

        if n_fin < 3:
            return fallback          # not enough finite points for a plane

        b11, b12, b13, inv, ok = _plane_cofactors(a11, a12, a13, a22, a23, a33)
        if not ok:
            return fallback
        # At the particle (dx=dy=0), result is just a0
        return (b11 * f0 + b12 * f1 + b13 * f2) * inv

    # Unknown code — should not reach here
    return fallback


# ---------------------------------------------------------------------------
# 2D loop over all particles
# ---------------------------------------------------------------------------

@njit(parallel=True, cache=True)
def _loop_sample_2d_jit(
    values: np.ndarray,
    lons: np.ndarray,
    lats: np.ndarray,
    nearest: np.ndarray,
    alive: np.ndarray,
    method_code: int,
    nodes_lon: np.ndarray,
    nodes_lat: np.ndarray,
    elem_nodes: np.ndarray,
    node_to_elems: np.ndarray,
    node_to_elems_count: np.ndarray,
    out: np.ndarray,
    n_threads: int,
) -> None:
    """Parallel 2D sampling kernel with preallocated per-thread scratch."""
    P = lons.shape[0]
    nt = n_threads if n_threads > 0 else 1
    mv = elem_nodes.shape[1]
    if mv < 1:
        mv = 1
    sc_buf = np.empty((nt, _MAX_NEIGHBOURS), dtype=np.int32)
    sc_vals = np.empty((nt, _MAX_NEIGHBOURS), dtype=np.float64)
    sc_verts = np.empty((nt, mv + _ROW_GAP), dtype=np.int32)
    sc_vx = np.empty((nt, mv + _ROW_GAP), dtype=np.float64)
    sc_vy = np.empty((nt, mv + _ROW_GAP), dtype=np.float64)
    sc_wts = np.empty((nt, 4 + _ROW_GAP), dtype=np.float64)

    for i in prange(P):
        if not alive[i] or nearest[i] < 0:
            out[i] = np.nan
            continue

        tid = get_thread_id()
        buf = sc_buf[tid]
        node_vals = sc_vals[tid]
        nn = int(nearest[i])
        count = _collect_neighbour_nodes_into(
            nn, node_to_elems, node_to_elems_count, elem_nodes, buf
        )

        # Gather scalar values for neighbours
        for k in range(count):
            node_vals[k] = values[buf[k]]

        out[i] = _combine_horizontal(
            node_vals, buf, count,
            lons[i], lats[i],
            nodes_lon, nodes_lat, nn,
            method_code,
            elem_nodes, node_to_elems, node_to_elems_count,
            sc_verts[tid], sc_vx[tid], sc_vy[tid], sc_wts[tid],
        )


def _loop_sample_2d(
    values: np.ndarray,
    lons: np.ndarray,
    lats: np.ndarray,
    nearest: np.ndarray,
    alive: np.ndarray,
    method_code: int,
    nodes_lon: np.ndarray,
    nodes_lat: np.ndarray,
    elem_nodes: np.ndarray,
    node_to_elems: np.ndarray,
    node_to_elems_count: np.ndarray,
    out: np.ndarray,
) -> None:
    """Per-particle 2D sampling loop.

    Dead particles (``alive[i]=False``) or invalid nearest nodes
    (``nearest[i] < 0``) produce ``NaN`` in ``out``.
    """
    _loop_sample_2d_jit(
        values, lons, lats, nearest, alive, method_code,
        nodes_lon, nodes_lat, elem_nodes, node_to_elems, node_to_elems_count,
        out, max(1, int(get_num_threads())),
    )


# ---------------------------------------------------------------------------
# 3D z-level mid-layer: vertical linear interp then horizontal combine
# ---------------------------------------------------------------------------

@njit(cache=True)
def _mid_z_bracket(z_mids: np.ndarray, z: float) -> tuple[int, float]:
    """Vertical bracket ``(k, w)`` matching :func:`_interp_mid_linear_single`.

    Returns ``(-1, -1.0)`` when ``z_mids`` is empty; ``(k, -1.0)`` when the
    level ``k`` is taken directly (clamp, single layer, or degenerate dz);
    otherwise ``(k, w)`` with ``0 <= w < 1`` for linear interpolation between
    ``k`` and ``k + 1``.
    """
    K1 = z_mids.shape[0]
    if K1 == 0:
        return -1, -1.0
    if K1 == 1 or z <= z_mids[0]:
        return 0, -1.0
    if not (z < z_mids[K1 - 1]):
        return K1 - 1, -1.0
    lo = 0
    hi = K1 - 2
    while lo < hi:
        mid = (lo + hi) >> 1
        if z < z_mids[mid + 1]:
            hi = mid
        else:
            lo = mid + 1
    dz = z_mids[lo + 1] - z_mids[lo]
    if dz < 1e-12:
        return lo, -1.0
    return lo, (z - z_mids[lo]) / dz


# inline="always" on the small helpers of the bracketed samplers: as
# ordinary functions they cost those 10 to 30 % (measured).
@njit(cache=True, inline="always")
def _at_bracket(field, k, w, node):
    """Value of ``field`` ``(K-1, N)`` at one node in the bracket ``(k, w)`` of
    :func:`_mid_z_bracket`."""
    if k < 0:
        return 0.0
    if w < 0.0:
        return field[k, node]
    return (1.0 - w) * field[k, node] + w * field[k + 1, node]


@njit(cache=True)
def _interp_mid_linear_single(
    field: np.ndarray,
    z_mids: np.ndarray,
    z: float,
    node: int,
) -> float:
    """Linearly interpolate between mid-layer values at a single node.

    Parameters
    ----------
    field : np.ndarray, shape ``(K-1, N)``
        Mid-layer scalar field.
    z_mids : np.ndarray, shape ``(K-1,)``
        Mid-layer depths (positive-down metres), monotonically increasing.
    z : float
        Depth to evaluate at (positive-down metres).
    node : int
        Node index.

    Returns
    -------
    float
        Interpolated scalar value.  Clamped to first/last layer if outside
        the mid-layer range.

    Notes
    -----
    Direction-free: no time_dir applied.
    """
    K1 = z_mids.shape[0]
    if K1 == 0:
        return 0.0
    if K1 == 1:
        return field[0, node]

    # Clamp above first midpoint
    if z <= z_mids[0]:
        return field[0, node]
    # Clamp below last midpoint
    if z >= z_mids[K1 - 1]:
        return field[K1 - 1, node]

    # Linear bracket
    for k in range(K1 - 1):
        if z < z_mids[k + 1]:
            dz = z_mids[k + 1] - z_mids[k]
            if dz < 1e-12:
                return field[k, node]
            alpha = (z - z_mids[k]) / dz
            return (1.0 - alpha) * field[k, node] + alpha * field[k + 1, node]

    return field[K1 - 1, node]


@njit(parallel=True, cache=True)
def _loop_sample_mid_3d_jit(
    field: np.ndarray,
    z_mids: np.ndarray,
    zs: np.ndarray,
    lons: np.ndarray,
    lats: np.ndarray,
    nearest: np.ndarray,
    alive: np.ndarray,
    method_code: int,
    node_depths: np.ndarray,
    nodes_lon: np.ndarray,
    nodes_lat: np.ndarray,
    elem_nodes: np.ndarray,
    node_to_elems: np.ndarray,
    node_to_elems_count: np.ndarray,
    out: np.ndarray,
    n_threads: int,
) -> None:
    """Parallel 3D mid-layer sampling kernel with preallocated per-thread scratch."""
    P = lons.shape[0]
    nt = n_threads if n_threads > 0 else 1
    mv = elem_nodes.shape[1]
    if mv < 1:
        mv = 1
    sc_buf = np.empty((nt, _MAX_NEIGHBOURS), dtype=np.int32)
    sc_vals = np.empty((nt, _MAX_NEIGHBOURS), dtype=np.float64)
    sc_verts = np.empty((nt, mv + _ROW_GAP), dtype=np.int32)
    sc_vx = np.empty((nt, mv + _ROW_GAP), dtype=np.float64)
    sc_vy = np.empty((nt, mv + _ROW_GAP), dtype=np.float64)
    sc_wts = np.empty((nt, 4 + _ROW_GAP), dtype=np.float64)

    for i in prange(P):
        if not alive[i] or nearest[i] < 0:
            out[i] = np.nan
            continue

        tid = get_thread_id()
        buf = sc_buf[tid]
        node_vals = sc_vals[tid]
        nn = int(nearest[i])
        z_p = zs[i]

        count = _collect_neighbour_nodes_into(
            nn, node_to_elems, node_to_elems_count, elem_nodes, buf
        )

        kp = -2
        wp = -1.0
        for k in range(count):
            nd = buf[k]
            d_nd = node_depths[nd]
            if z_p < d_nd:
                if kp == -2:
                    kp, wp = _mid_z_bracket(z_mids, z_p)
                kj = kp
                wj = wp
            else:
                kj, wj = _mid_z_bracket(z_mids, d_nd)
            node_vals[k] = _at_bracket(field, kj, wj, nd)

        out[i] = _combine_horizontal(
            node_vals, buf, count,
            lons[i], lats[i],
            nodes_lon, nodes_lat, nn,
            method_code,
            elem_nodes, node_to_elems, node_to_elems_count,
            sc_verts[tid], sc_vx[tid], sc_vy[tid], sc_wts[tid],
        )


def _loop_sample_mid_3d(
    field: np.ndarray,
    z_mids: np.ndarray,
    zs: np.ndarray,
    lons: np.ndarray,
    lats: np.ndarray,
    nearest: np.ndarray,
    alive: np.ndarray,
    method_code: int,
    node_depths: np.ndarray,
    nodes_lon: np.ndarray,
    nodes_lat: np.ndarray,
    elem_nodes: np.ndarray,
    node_to_elems: np.ndarray,
    node_to_elems_count: np.ndarray,
    out: np.ndarray,
) -> None:
    """Per-particle 3D mid-layer sampling loop (z-level backend).

    For each particle: collect 1-ring neighbour nodes, apply bottom-aware
    z-clamping per neighbour, vertically interpolate ``field`` at each
    neighbour's clamped depth, then combine horizontally.
    """
    _loop_sample_mid_3d_jit(
        field, z_mids, zs, lons, lats, nearest, alive, method_code,
        node_depths, nodes_lon, nodes_lat, elem_nodes, node_to_elems,
        node_to_elems_count, out, max(1, int(get_num_threads())),
    )


# ---------------------------------------------------------------------------
# 3D sigma mid-layer: per-column sigma-aware vertical interp then combine
# ---------------------------------------------------------------------------

@njit(parallel=True, cache=True)
def _loop_sample_mid_sigma_jit(
    field: np.ndarray,
    sigma_lev: np.ndarray,
    zs: np.ndarray,
    lons: np.ndarray,
    lats: np.ndarray,
    nearest: np.ndarray,
    alive: np.ndarray,
    method_code: int,
    node_depths: np.ndarray,
    eta_nodes: np.ndarray,
    Dmin: float,
    nodes_lon: np.ndarray,
    nodes_lat: np.ndarray,
    elem_nodes: np.ndarray,
    node_to_elems: np.ndarray,
    node_to_elems_count: np.ndarray,
    out: np.ndarray,
    n_threads: int,
) -> None:
    """Parallel 3D sigma mid-layer sampling kernel with per-thread scratch; ``sigma_lev``
    ``(K,)``, or ``(K, N)`` with the levels of every node."""
    K1 = field.shape[0]  # K-1 mid-layers
    P = lons.shape[0]
    nt = n_threads if n_threads > 0 else 1
    mv = elem_nodes.shape[1]
    if mv < 1:
        mv = 1
    k_cap = K1 if K1 > 0 else 1
    sc_buf = np.empty((nt, _MAX_NEIGHBOURS), dtype=np.int32)
    sc_vals = np.empty((nt, _MAX_NEIGHBOURS), dtype=np.float64)
    sc_zmids = np.empty((nt, k_cap), dtype=np.float64)
    sc_verts = np.empty((nt, mv + _ROW_GAP), dtype=np.int32)
    sc_vx = np.empty((nt, mv + _ROW_GAP), dtype=np.float64)
    sc_vy = np.empty((nt, mv + _ROW_GAP), dtype=np.float64)
    sc_wts = np.empty((nt, 4 + _ROW_GAP), dtype=np.float64)

    for i in prange(P):
        if not alive[i] or nearest[i] < 0:
            out[i] = np.nan
            continue

        tid = get_thread_id()
        buf = sc_buf[tid]
        node_vals = sc_vals[tid]
        z_mids_col = sc_zmids[tid, :K1]
        nn = int(nearest[i])
        z_p = zs[i]

        count = _collect_neighbour_nodes_into(
            nn, node_to_elems, node_to_elems_count, elem_nodes, buf
        )

        for k in range(count):
            nd = buf[k]
            H = node_depths[nd] + eta_nodes[nd]
            if H < Dmin:
                H = Dmin
            z_eval = z_p if z_p < H else H

            for m in range(K1):
                sig_mid = 0.5 * (_interface(sigma_lev, m, nd) + _interface(sigma_lev, m + 1, nd))
                z_mids_col[m] = (1.0 - sig_mid) * H

            node_vals[k] = _interp_mid_linear_single(
                field, z_mids_col, z_eval, nd
            )

        out[i] = _combine_horizontal(
            node_vals, buf, count,
            lons[i], lats[i],
            nodes_lon, nodes_lat, nn,
            method_code,
            elem_nodes, node_to_elems, node_to_elems_count,
            sc_verts[tid], sc_vx[tid], sc_vy[tid], sc_wts[tid],
        )


def _loop_sample_mid_sigma(
    field: np.ndarray,
    sigma_lev: np.ndarray,
    zs: np.ndarray,
    lons: np.ndarray,
    lats: np.ndarray,
    nearest: np.ndarray,
    alive: np.ndarray,
    method_code: int,
    node_depths: np.ndarray,
    eta_nodes: np.ndarray,
    Dmin: float,
    nodes_lon: np.ndarray,
    nodes_lat: np.ndarray,
    elem_nodes: np.ndarray,
    node_to_elems: np.ndarray,
    node_to_elems_count: np.ndarray,
    out: np.ndarray,
) -> None:
    """Per-particle 3D sigma mid-layer sampling loop.

    For each neighbour node: compute local column depth H, sigma mid-layer
    depths, clamp z to H, then vertically interpolate ``field``.
    """
    _loop_sample_mid_sigma_jit(
        field, sigma_lev, zs, lons, lats, nearest, alive, method_code,
        node_depths, eta_nodes, Dmin, nodes_lon, nodes_lat, elem_nodes,
        node_to_elems, node_to_elems_count, out, max(1, int(get_num_threads())),
    )


# ---------------------------------------------------------------------------
# Fused bracketed multi-scalar sampling (shared geometry + vertical bracket)
# ---------------------------------------------------------------------------

@njit(cache=True)
def _leastsq_from_coords(
    node_vals: np.ndarray,
    ex: np.ndarray,
    ey: np.ndarray,
    count: int,
) -> float:
    """Planar least-squares fit given precomputed local coordinates ``(ex, ey)``."""
    fallback = node_vals[0]
    if count < 3:
        return fallback
    a11 = 0.0; a12 = 0.0; a13 = 0.0
    a22 = 0.0; a23 = 0.0; a33 = 0.0
    f0 = 0.0; f1 = 0.0; f2 = 0.0
    n_fin = 0
    for j in range(count):
        val = node_vals[j]
        if not np.isfinite(val):
            continue
        n_fin += 1
        x = ex[j]
        y = ey[j]
        a11 += 1.0
        a12 += x
        a13 += y
        a22 += x * x
        a23 += x * y
        a33 += y * y
        f0 += val
        f1 += val * x
        f2 += val * y
    if n_fin < 3:
        return fallback
    b11, b12, b13, inv, ok = _plane_cofactors(a11, a12, a13, a22, a23, a33)
    if not ok:
        return fallback
    return (b11 * f0 + b12 * f1 + b13 * f2) * inv


@njit(cache=True, inline="always")
def _ring_fit(nodes, count, lon_p, lat_p, nodes_lon, nodes_lat, ex, ey):
    """Offsets (m) of the ring's nodes from the particle, written to ``ex``,
    ``ey``, and the :func:`_plane_cofactors` of the plane fit over all of
    them (``ok`` False with fewer than three)."""
    SLM = 111120.0
    DEG2R = 0.017453292519943295
    z0 = np.cos(lat_p * DEG2R) * SLM
    if z0 < 1.0:
        z0 = 1.0
    a11 = 0.0; a12 = 0.0; a13 = 0.0
    a22 = 0.0; a23 = 0.0; a33 = 0.0
    for j in range(count):
        nd = nodes[j]
        dlon = ((nodes_lon[nd] - lon_p + 180.0) % 360.0) - 180.0
        x = dlon * z0
        y = (nodes_lat[nd] - lat_p) * SLM
        ex[j] = x
        ey[j] = y
        a11 += 1.0
        a12 += x
        a13 += y
        a22 += x * x
        a23 += x * y
        a33 += y * y
    if count < 3:
        return 0.0, 0.0, 0.0, 0.0, False
    return _plane_cofactors(a11, a12, a13, a22, a23, a33)


@njit(cache=True, inline="always")
def _fit_at_nodes(field, nodes, ex, ey, count, fit, vals):
    """The plane of :func:`_ring_fit` (``fit``) through ``field`` ``(N,)`` at
    the particle; a fit of its own where a value is not finite; the nearest
    node's value where there is none.  ``vals`` is scratch."""
    all_finite = True
    f0 = 0.0; f1 = 0.0; f2 = 0.0
    for j in range(count):
        val = field[nodes[j]]
        vals[j] = val
        if np.isfinite(val):
            f0 += val
            f1 += val * ex[j]
            f2 += val * ey[j]
        else:
            all_finite = False
    if not all_finite:
        return _leastsq_from_coords(vals, ex, ey, count)
    b11, b12, b13, inv, ok = fit
    if not ok:
        return vals[0]
    return (b11 * f0 + b12 * f1 + b13 * f2) * inv


@njit(cache=True, inline="always")
def _fit_at_brackets(field, nodes, k, w, ex, ey, count, fit, vals):
    """:func:`_fit_at_nodes` for ``field`` ``(K-1, N)`` in the brackets
    ``(k, w)`` of :func:`_node_brackets`."""
    all_finite = True
    f0 = 0.0; f1 = 0.0; f2 = 0.0
    for j in range(count):
        val = _at_bracket(field, k[j], w[j], nodes[j])
        vals[j] = val
        if np.isfinite(val):
            f0 += val
            f1 += val * ex[j]
            f2 += val * ey[j]
        else:
            all_finite = False
    if not all_finite:
        return _leastsq_from_coords(vals, ex, ey, count)
    b11, b12, b13, inv, ok = fit
    if not ok:
        return vals[0]
    return (b11 * f0 + b12 * f1 + b13 * f2) * inv


@njit(cache=True, inline="always")
def _inverse_distances(nodes, count, lon_p, lat_p, nodes_lon, nodes_lat, iw):
    """Inverse squared distances (1/m2) of the ring's nodes, written to
    ``iw``; returns the position of a node the particle sits on, else -1."""
    SLM = 111120.0
    DEG2R = 0.017453292519943295
    z0 = np.cos(lat_p * DEG2R) * SLM
    if z0 < 1.0:
        z0 = 1.0
    for j in range(count):
        nd = nodes[j]
        dlon = ((nodes_lon[nd] - lon_p + 180.0) % 360.0) - 180.0
        dx = dlon * z0
        dy = (nodes_lat[nd] - lat_p) * SLM
        d2 = dx * dx + dy * dy
        if d2 < 1e-12:
            return j
        iw[j] = 1.0 / d2
    return -1


@njit(cache=True, inline="always")
def _idw_at_nodes(field, nodes, iw, count):
    """Mean of the finite values of ``field`` ``(N,)`` at ``nodes`` with the
    weights ``iw``; the nearest node's value where there is none."""
    sum_w = 0.0
    sum_wv = 0.0
    for j in range(count):
        val = field[nodes[j]]
        if np.isfinite(val):
            sum_w += iw[j]
            sum_wv += iw[j] * val
    if sum_w < 1e-30:
        return field[nodes[0]]
    return sum_wv / sum_w


@njit(cache=True, inline="always")
def _idw_at_brackets(field, nodes, k, w, iw, count):
    """:func:`_idw_at_nodes` for ``field`` ``(K-1, N)`` in the brackets
    ``(k, w)`` of :func:`_node_brackets`."""
    sum_w = 0.0
    sum_wv = 0.0
    for j in range(count):
        val = _at_bracket(field, k[j], w[j], nodes[j])
        if np.isfinite(val):
            sum_w += iw[j]
            sum_wv += iw[j] * val
    if sum_w < 1e-30:
        return _at_bracket(field, k[0], w[0], nodes[0])
    return sum_wv / sum_w


@njit(cache=True)
def _find_bary_stencil(
    lon_p: float,
    lat_p: float,
    nn: int,
    buf: np.ndarray,
    count: int,
    nodes_lon: np.ndarray,
    nodes_lat: np.ndarray,
    elem_nodes: np.ndarray,
    node_to_elems: np.ndarray,
    node_to_elems_count: np.ndarray,
    verts: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    out_idx: np.ndarray,
    out_w: np.ndarray,
) -> int:
    """Locate the containing element and vertex weights once for barycentric sampling.

    Returns ``4`` (quad Wachspress weights in ``out_w[:4]``), ``3`` (triangle
    weights in ``out_w[:3]``), or ``0`` (fallback to nearest node ``buf[0]``).
    ``out_idx[:nv]`` stores the positions of the stencil vertices in ``buf``;
    it may be ``verts`` itself.
    """
    DEG2R = 0.017453292519943295
    R = 6371000.0
    n_elems = int(node_to_elems_count[nn])
    max_v = elem_nodes.shape[1]

    for k in range(n_elems):
        e = int(node_to_elems[nn, k])
        if e < 0:
            continue

        n_valid = 0
        for v in range(max_v):
            nd = int(elem_nodes[e, v])
            if nd < 0:
                continue
            if n_valid > 0 and nd == verts[0]:
                continue
            verts[n_valid] = nd
            n_valid += 1

        if n_valid < 3:
            continue

        lon0 = _seam_safe_lon0(nodes_lon, verts, n_valid)
        lat0 = 0.0
        for v in range(n_valid):
            lat0 += nodes_lat[verts[v]]
        lat0 /= n_valid
        cos_lat0 = np.cos(lat0 * DEG2R)

        for v in range(n_valid):
            dlon = ((nodes_lon[verts[v]] - lon0 + 180.0) % 360.0) - 180.0
            dlat = nodes_lat[verts[v]] - lat0
            vx[v] = dlon * DEG2R * R * cos_lat0
            vy[v] = dlat * DEG2R * R

        dlon_p = ((lon_p - lon0 + 180.0) % 360.0) - 180.0
        dlat_p = lat_p - lat0
        px = dlon_p * DEG2R * R * cos_lat0
        py = dlat_p * DEG2R * R

        for t in range(n_valid - 2):
            i0 = 0
            i1 = t + 1
            i2 = t + 2

            ax, ay = vx[i0], vy[i0]
            bx, by = vx[i1], vy[i1]
            cx, cy = vx[i2], vy[i2]

            denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
            if abs(denom) < 1e-14:
                continue

            w1 = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) / denom
            w2 = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) / denom
            w3 = 1.0 - w1 - w2

            eps = -1e-6
            if w1 >= eps and w2 >= eps and w3 >= eps:
                if n_valid == 4:
                    _wachspress_weights_quad_into(px, py, vx, vy, out_w)
                    for vi in range(4):
                        nvtx = verts[vi]
                        pos = -1
                        for j in range(count):
                            if buf[j] == nvtx:
                                pos = j
                                break
                        if pos < 0:
                            return 0
                        out_idx[vi] = pos
                    return 4

                n0v = verts[i0]
                n1v = verts[i1]
                n2v = verts[i2]
                p0 = -1; p1 = -1; p2 = -1
                for j in range(count):
                    if buf[j] == n0v:
                        p0 = j
                    if buf[j] == n1v:
                        p1 = j
                    if buf[j] == n2v:
                        p2 = j
                if p0 < 0 or p1 < 0 or p2 < 0:
                    return 0
                out_idx[0] = p0
                out_idx[1] = p1
                out_idx[2] = p2
                out_w[0] = w1
                out_w[1] = w2
                out_w[2] = w3
                return 3

    return 0


@njit(cache=True)
def _deep_bracket(z_mids: np.ndarray, d_nd: float, held: np.ndarray, node: int
                  ) -> tuple[int, float]:
    """The bracket of a node evaluated at its limit depth ``d_nd``.

    With ``held`` (one layer per node, :func:`_bed_columns`) and
    ``held[node] >= 0``: that layer alone, no weight on another one.  Else
    :func:`_mid_z_bracket` at ``d_nd`` (``held`` empty: the sampled scalars).
    """
    if held.shape[0] > 0 and held[node] >= 0:
        return int(held[node]), -1.0
    return _mid_z_bracket(z_mids, d_nd)


@njit(cache=True, inline="always")
def _node_brackets(nodes, count, z_p, node_depths, z_mids, held, k_out, w_out):
    """Vertical bracket of every node at the particle's depth, or at the
    node's own limit depth where that is higher (:func:`_deep_bracket`)."""
    kp = -2              # the particle's own bracket, searched once
    wp = -1.0
    for j in range(count):
        nd = nodes[j]
        d_nd = node_depths[nd]
        if z_p < d_nd:
            if kp == -2:
                kp, wp = _mid_z_bracket(z_mids, z_p)
            k_out[j] = kp
            w_out[j] = wp
        else:
            k_out[j], w_out[j] = _deep_bracket(z_mids, d_nd, held, nd)


@njit(cache=True, inline="always")
def _values_at_brackets(field, nodes, k, w, count, vals):
    """``field`` ``(K-1, N)`` at ``nodes`` in the brackets ``(k, w)``."""
    for j in range(count):
        vals[j] = _at_bracket(field, k[j], w[j], nodes[j])


@njit(cache=True, inline="always")
def _values_at_nodes(field, nodes, count, vals):
    """``field`` ``(N,)`` at ``nodes``."""
    for j in range(count):
        vals[j] = field[nodes[j]]


@njit(parallel=True, cache=True)
def _loop_sample_mid_3d_bracketed(
    fields_a,
    fields_b,
    alpha: float,
    use_two: bool,
    z_mids: np.ndarray,
    zs: np.ndarray,
    lons: np.ndarray,
    lats: np.ndarray,
    nearest: np.ndarray,
    idx: np.ndarray,
    method_code: int,
    node_depths: np.ndarray,
    nodes_lon: np.ndarray,
    nodes_lat: np.ndarray,
    elem_nodes: np.ndarray,
    node_to_elems: np.ndarray,
    node_to_elems_count: np.ndarray,
    out: np.ndarray,
    n_threads: int,
    held: np.ndarray,
) -> None:
    """Fused parallel 3-D z-level mid-layer bracketed sampler over ``idx``.

    ``held`` (int32) is empty, or one layer per node (:func:`_bed_columns`).
    """
    S = len(fields_a)
    M = idx.shape[0]
    beta = 1.0 - alpha

    if method_code == S_NEAREST:
        for m in prange(M):
            i = idx[m]
            nn = int(nearest[i])
            if nn < 0:
                for s in range(S):
                    out[s, m] = np.nan
                continue
            z_p = zs[i]
            d_nd = node_depths[nn]
            if z_p < d_nd:
                kj, wj = _mid_z_bracket(z_mids, z_p)
            else:
                kj, wj = _deep_bracket(z_mids, d_nd, held, nn)
            for s in range(S):
                ra = _at_bracket(fields_a[s], kj, wj, nn)
                if use_two:
                    rb = _at_bracket(fields_b[s], kj, wj, nn)
                    out[s, m] = beta * ra + alpha * rb
                else:
                    out[s, m] = ra
        return

    nt = n_threads if n_threads > 0 else 1
    sc_buf = np.empty((nt, _MAX_NEIGHBOURS), dtype=np.int32)
    sc_vals = np.empty((nt, _MAX_NEIGHBOURS), dtype=np.float64)
    sc_k = np.empty((nt, _MAX_NEIGHBOURS), dtype=np.int32)
    sc_w = np.empty((nt, _MAX_NEIGHBOURS), dtype=np.float64)

    if method_code == S_LEASTSQ:
        sc_ex = np.empty((nt, _MAX_NEIGHBOURS), dtype=np.float64)
        sc_ey = np.empty((nt, _MAX_NEIGHBOURS), dtype=np.float64)

        for m in prange(M):
            i = idx[m]
            nn = int(nearest[i])
            if nn < 0:
                for s in range(S):
                    out[s, m] = np.nan
                continue
            tid = get_thread_id()
            buf = sc_buf[tid]
            vals = sc_vals[tid]
            count = _collect_neighbour_nodes_into(
                nn, node_to_elems, node_to_elems_count, elem_nodes, buf
            )
            ex = sc_ex[tid]
            ey = sc_ey[tid]
            fit = _ring_fit(
                buf, count, lons[i], lats[i], nodes_lon, nodes_lat, ex, ey)
            kl = sc_k[tid]
            wl = sc_w[tid]
            _node_brackets(buf, count, zs[i], node_depths, z_mids, held,
                           kl, wl)
            for s in range(S):
                ra = _fit_at_brackets(fields_a[s], buf, kl, wl, ex, ey,
                                      count, fit, vals)
                if use_two:
                    rb = _fit_at_brackets(fields_b[s], buf, kl, wl, ex, ey,
                                          count, fit, vals)
                    out[s, m] = beta * ra + alpha * rb
                else:
                    out[s, m] = ra
        return

    if method_code == S_BARYCENTRIC:
        mv = elem_nodes.shape[1]
        if mv < 1:
            mv = 1
        sc_verts = np.empty((nt, mv + _ROW_GAP), dtype=np.int32)
        sc_vx = np.empty((nt, mv + _ROW_GAP), dtype=np.float64)
        sc_vy = np.empty((nt, mv + _ROW_GAP), dtype=np.float64)
        sc_bidx = np.empty((nt, 4 + _ROW_GAP), dtype=np.int32)
        sc_bw = np.empty((nt, 4 + _ROW_GAP), dtype=np.float64)
        # Slot 0 holds the nearest node; slots 1..4 hold the stencil vertices
        sc_nds = np.empty((nt, 5 + _ROW_GAP), dtype=np.int32)
        slots = np.arange(1, 5)

        for m in prange(M):
            i = idx[m]
            nn = int(nearest[i])
            if nn < 0:
                for s in range(S):
                    out[s, m] = np.nan
                continue
            tid = get_thread_id()
            buf = sc_buf[tid]
            vals = sc_vals[tid]
            count = _collect_neighbour_nodes_into(
                nn, node_to_elems, node_to_elems_count, elem_nodes, buf
            )
            bidx = sc_bidx[tid]
            bw = sc_bw[tid]
            nds = sc_nds[tid]
            nv = _find_bary_stencil(
                lons[i], lats[i], nn, buf, count,
                nodes_lon, nodes_lat,
                elem_nodes, node_to_elems, node_to_elems_count,
                sc_verts[tid], sc_vx[tid], sc_vy[tid], bidx, bw,
            )
            nds[0] = buf[0]
            for vi in range(nv):
                nds[1 + vi] = buf[bidx[vi]]
            kl = sc_k[tid]
            wl = sc_w[tid]
            _node_brackets(nds, 1 + nv, zs[i], node_depths, z_mids, held,
                           kl, wl)
            for s in range(S):
                _values_at_brackets(fields_a[s], nds, kl, wl, 1 + nv, vals)
                ra = _blend_stencil(vals, slots, bw, nv)
                if use_two:
                    _values_at_brackets(fields_b[s], nds, kl, wl, 1 + nv, vals)
                    rb = _blend_stencil(vals, slots, bw, nv)
                    out[s, m] = beta * ra + alpha * rb
                else:
                    out[s, m] = ra
        return

    # S_IDW
    sc_iw = np.empty((nt, _MAX_NEIGHBOURS), dtype=np.float64)
    for m in prange(M):
        i = idx[m]
        nn = int(nearest[i])
        if nn < 0:
            for s in range(S):
                out[s, m] = np.nan
            continue
        tid = get_thread_id()
        buf = sc_buf[tid]
        count = _collect_neighbour_nodes_into(
            nn, node_to_elems, node_to_elems_count, elem_nodes, buf
        )
        iw = sc_iw[tid]
        coinc = _inverse_distances(buf, count, lons[i], lats[i],
                                   nodes_lon, nodes_lat, iw)
        if coinc >= 0:
            # on a node: its value alone, finite or not (without a
            # weight the value of the first node is returned)
            buf[0] = buf[coinc]
            count = 1
            iw[0] = 0.0
        kl = sc_k[tid]
        wl = sc_w[tid]
        _node_brackets(buf, count, zs[i], node_depths, z_mids, held,
                       kl, wl)
        for s in range(S):
            ra = _idw_at_brackets(fields_a[s], buf, kl, wl, iw, count)
            if use_two:
                rb = _idw_at_brackets(fields_b[s], buf, kl, wl, iw, count)
                out[s, m] = beta * ra + alpha * rb
            else:
                out[s, m] = ra


@njit(parallel=True, cache=True)
def _loop_sample_2d_bracketed(
    fields_a,
    fields_b,
    alpha: float,
    use_two: bool,
    lons: np.ndarray,
    lats: np.ndarray,
    nearest: np.ndarray,
    idx: np.ndarray,
    method_code: int,
    nodes_lon: np.ndarray,
    nodes_lat: np.ndarray,
    elem_nodes: np.ndarray,
    node_to_elems: np.ndarray,
    node_to_elems_count: np.ndarray,
    out: np.ndarray,
    n_threads: int,
) -> None:
    """Fused parallel 2-D bracketed sampler over ``idx``."""
    S = len(fields_a)
    M = idx.shape[0]
    beta = 1.0 - alpha

    if method_code == S_NEAREST:
        for m in prange(M):
            i = idx[m]
            nn = int(nearest[i])
            if nn < 0:
                for s in range(S):
                    out[s, m] = np.nan
                continue
            for s in range(S):
                ra = fields_a[s][nn]
                if use_two:
                    rb = fields_b[s][nn]
                    out[s, m] = beta * ra + alpha * rb
                else:
                    out[s, m] = ra
        return

    nt = n_threads if n_threads > 0 else 1
    sc_buf = np.empty((nt, _MAX_NEIGHBOURS), dtype=np.int32)
    sc_vals = np.empty((nt, _MAX_NEIGHBOURS), dtype=np.float64)

    if method_code == S_LEASTSQ:
        sc_ex = np.empty((nt, _MAX_NEIGHBOURS), dtype=np.float64)
        sc_ey = np.empty((nt, _MAX_NEIGHBOURS), dtype=np.float64)

        for m in prange(M):
            i = idx[m]
            nn = int(nearest[i])
            if nn < 0:
                for s in range(S):
                    out[s, m] = np.nan
                continue
            tid = get_thread_id()
            buf = sc_buf[tid]
            vals = sc_vals[tid]
            count = _collect_neighbour_nodes_into(
                nn, node_to_elems, node_to_elems_count, elem_nodes, buf
            )
            ex = sc_ex[tid]
            ey = sc_ey[tid]
            fit = _ring_fit(
                buf, count, lons[i], lats[i], nodes_lon, nodes_lat, ex, ey)
            for s in range(S):
                ra = _fit_at_nodes(fields_a[s], buf, ex, ey, count, fit, vals)
                if use_two:
                    rb = _fit_at_nodes(fields_b[s], buf, ex, ey, count, fit, vals)
                    out[s, m] = beta * ra + alpha * rb
                else:
                    out[s, m] = ra
        return

    if method_code == S_BARYCENTRIC:
        mv = elem_nodes.shape[1]
        if mv < 1:
            mv = 1
        sc_verts = np.empty((nt, mv + _ROW_GAP), dtype=np.int32)
        sc_vx = np.empty((nt, mv + _ROW_GAP), dtype=np.float64)
        sc_vy = np.empty((nt, mv + _ROW_GAP), dtype=np.float64)
        sc_bidx = np.empty((nt, 4 + _ROW_GAP), dtype=np.int32)
        sc_bw = np.empty((nt, 4 + _ROW_GAP), dtype=np.float64)
        # Slot 0 holds the nearest node; slots 1..4 hold the stencil vertices
        sc_nds = np.empty((nt, 5 + _ROW_GAP), dtype=np.int32)
        slots = np.arange(1, 5)

        for m in prange(M):
            i = idx[m]
            nn = int(nearest[i])
            if nn < 0:
                for s in range(S):
                    out[s, m] = np.nan
                continue
            tid = get_thread_id()
            buf = sc_buf[tid]
            vals = sc_vals[tid]
            count = _collect_neighbour_nodes_into(
                nn, node_to_elems, node_to_elems_count, elem_nodes, buf
            )
            bidx = sc_bidx[tid]
            bw = sc_bw[tid]
            nds = sc_nds[tid]
            nv = _find_bary_stencil(
                lons[i], lats[i], nn, buf, count,
                nodes_lon, nodes_lat,
                elem_nodes, node_to_elems, node_to_elems_count,
                sc_verts[tid], sc_vx[tid], sc_vy[tid], bidx, bw,
            )
            nds[0] = buf[0]
            for vi in range(nv):
                nds[1 + vi] = buf[bidx[vi]]
            for s in range(S):
                _values_at_nodes(fields_a[s], nds, 1 + nv, vals)
                ra = _blend_stencil(vals, slots, bw, nv)
                if use_two:
                    _values_at_nodes(fields_b[s], nds, 1 + nv, vals)
                    rb = _blend_stencil(vals, slots, bw, nv)
                    out[s, m] = beta * ra + alpha * rb
                else:
                    out[s, m] = ra
        return

    # S_IDW
    sc_iw = np.empty((nt, _MAX_NEIGHBOURS), dtype=np.float64)
    for m in prange(M):
        i = idx[m]
        nn = int(nearest[i])
        if nn < 0:
            for s in range(S):
                out[s, m] = np.nan
            continue
        tid = get_thread_id()
        buf = sc_buf[tid]
        count = _collect_neighbour_nodes_into(
            nn, node_to_elems, node_to_elems_count, elem_nodes, buf
        )
        iw = sc_iw[tid]
        coinc = _inverse_distances(buf, count, lons[i], lats[i],
                                   nodes_lon, nodes_lat, iw)
        if coinc >= 0:
            # on a node: its value alone, finite or not (without a
            # weight the value of the first node is returned)
            buf[0] = buf[coinc]
            count = 1
            iw[0] = 0.0
        for s in range(S):
            ra = _idw_at_nodes(fields_a[s], buf, iw, count)
            if use_two:
                rb = _idw_at_nodes(fields_b[s], buf, iw, count)
                out[s, m] = beta * ra + alpha * rb
            else:
                out[s, m] = ra


# ---------------------------------------------------------------------------
# Sigma 3D dispatcher (interface + mid-layer)
# ---------------------------------------------------------------------------

def _sample_sigma_3d(
    values: np.ndarray,
    mesh: Mesh,
    lons: np.ndarray,
    lats: np.ndarray,
    zs: np.ndarray,
    nearest: np.ndarray,
    alive: np.ndarray,
    eta: np.ndarray | None,
    method: str,
    Dmin: float = 0.5,
) -> np.ndarray:
    """Sample a sigma 3D field ``(K, N)`` or ``(K-1, N)`` at particle positions.

    Interface fields ``(K, N)`` delegate to ``interp_w_sigma_spatial`` with
    ``time_dir=+1.0`` (direction-free rule).  Mid-layer fields ``(K-1, N)``
    use ``_loop_sample_mid_sigma`` which computes per-neighbour-column sigma
    interface depths inline: ``z_mid[m] = (1 - 0.5*(σ[m]+σ[m+1])) * H_col``, with the
    neighbour's own levels where they differ from node to node.

    Parameters
    ----------
    values : np.ndarray
        Shape ``(K, N)`` for interface fields, ``(K-1, N)`` for mid-layer.
    mesh : Mesh
        Sigma mesh (``mesh.vertical_coord == "sigma"``).
    lons, lats, zs : np.ndarray, shape ``(P,)``
        Particle positions.
    nearest : np.ndarray of int32, shape ``(P,)``
        Pre-computed nearest node indices.
    alive : np.ndarray of bool, shape ``(P,)``
    eta : np.ndarray or None, shape ``(N,)``
        Free-surface elevation per node.  Required for sigma meshes.
    method : str
        Interpolation method.

    Returns
    -------
    np.ndarray, shape ``(P,)``
    """
    if eta is None:
        raise ValueError(
            "eta (free-surface elevation) is required for sigma mesh sampling"
        )

    K = mesh.sigma.size
    P = lons.shape[0]
    out = np.full(P, np.nan)

    if values.shape[0] == K:
        # Interface field (K, N) — delegate to sigma W machinery with
        # time_dir=+1.0 (direction-free rule)
        if mesh.sigma_nodes is not None:
            # the kernels know equal layers: they get the nominal depth
            from .sigma_nodes import columns_at, nominal
            alive = alive & (nearest >= 0)
            H = sigma_column_height(mesh, lons, lats, nearest, eta, alive, method, Dmin)
            zs = nominal(mesh, columns_at(mesh, lons, lats, nearest, alive), zs / H) * H
        out = interp_w_sigma_spatial(
            values,
            mesh.sigma,
            zs,
            lons,
            lats,
            nearest,
            alive,
            mesh.depth,
            eta,
            Dmin=Dmin,
            time_dir=+1.0,
            method=method,
            mesh=mesh,
        )
        # NaN-mask dead/invalid particles
        # Load-bearing for nearest<0: the delegated W kernels skip dead particles but still index nearest as-is — do not remove.
        out[~alive | (nearest < 0)] = np.nan
        return out

    elif values.shape[0] == K - 1:
        # Mid-layer field (K-1, N)
        method_code = _METHOD_CODES[method]
        out = np.empty(P, dtype=np.float64)
        _loop_sample_mid_sigma(
            values,
            mesh.sigma if mesh.sigma_nodes is None else mesh.sigma_nodes,
            zs,
            lons,
            lats,
            nearest,
            alive,
            method_code,
            mesh.depth,
            eta,
            Dmin,
            mesh.nodes_lon,
            mesh.nodes_lat,
            mesh.elem_nodes,
            mesh.node_to_elems,
            mesh.node_to_elems_count,
            out,
        )
        return out

    else:
        raise ValueError(
            f"sigma 3D field shape[0]={values.shape[0]} does not match "
            f"K={K} (interface) or K-1={K - 1} (mid-layer) from mesh.sigma"
        )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def sample_field(
    values: np.ndarray,
    mesh: Mesh,
    lons: np.ndarray,
    lats: np.ndarray,
    zs: np.ndarray | None = None,
    *,
    nearest: np.ndarray | None = None,
    alive: np.ndarray | None = None,
    eta: np.ndarray | None = None,
    method: str = "leastsq",
    Dmin: float = 0.5,
    stretch: np.ndarray | None = None,
) -> np.ndarray:
    """Sample a scalar field at particle positions.

    Supports node-based fields of shape ``(N,)`` (2D), ``(K-1, N)``
    (3D mid-layer) or ``(K, N)`` (3D interface).  Four horizontal
    interpolation methods are provided (see module docstring).  On a mesh with
    ``mesh.sides`` the fields are cell values, ``(E,)`` or ``(K, E)``, and the
    result is the value in the containing cell, linear in depth between the centres of its
    layers, or that of the layer with ``method="nearest"``
    (:func:`.side_velocity.sample_side_cells`; ``eta`` and ``Dmin`` are not used).

    Direction-free: outputs are plain scalars, not multiplied by any
    integration-direction sign.  All internal delegations to W-machinery
    hardcode ``time_dir=+1.0``.

    Parameters
    ----------
    values : np.ndarray
        Scalar field, shape ``(N,)``, ``(K-1, N)``, or ``(K, N)``.
        The last axis must equal ``mesh.n_nodes``.  Element-based fields
        are not supported (raise ``ValueError``).
    mesh : Mesh
        Mesh with ``build_search`` already called.
    lons, lats : np.ndarray, shape ``(P,)``
        Particle longitude and latitude in degrees.
    zs : np.ndarray or None, shape ``(P,)``
        Particle depths (positive-down metres).  Required for 3D fields.
    nearest : np.ndarray of int32 or None, shape ``(P,)``
        Pre-computed nearest node indices.  If ``None``, computed via
        ``find_nearest_nodes``.  Pass ``nearest[i] = -1`` to force
        ``NaN`` for particle ``i``.
    alive : np.ndarray of bool or None, shape ``(P,)``
        Active-particle mask.  Defaults to all-True.  Dead particles
        (``alive[i] = False``) produce ``NaN`` in the output.
    eta : np.ndarray or None, shape ``(N,)``
        Free-surface elevation per node.  Required when ``mesh.vertical_coord
        == "sigma"`` and ``values.ndim == 2``.
    method : str
        Horizontal interpolation method: ``"nearest"``, ``"leastsq"``,
        ``"barycentric"``, or ``"idw"``.
    Dmin : float
        Minimum water-column thickness (m) of a sigma column,
        ``H = max(depth + eta, Dmin)`` -- pass the run's
        ``numerics.Dmin`` so the sample sits on the particle's column.
        Ignored on z-level meshes.
    stretch : np.ndarray or None, shape ``(E,)``
        With ``mesh.sides``, moving layers: ``VelocityField.stretch`` at the instant of the
        sample.  Not used on other meshes.

    Returns
    -------
    np.ndarray, shape ``(P,)``
        Sampled scalar values.  ``NaN`` for dead/invalid particles.

    Raises
    ------
    ValueError
        If ``method`` is not one of the four valid options (message contains
        ``"method"``).
    ValueError
        If ``values.shape[-1] != mesh.n_nodes`` (message contains ``"node"``).
    ValueError
        If a 3D field is requested but ``zs`` is ``None``.

    Notes
    -----
    Source-data NaNs (decoded ``_FillValue`` / masked cells, e.g. below-bottom
    padding) are FILTERED from the horizontal stencils: leastsq skips
    non-finite neighbours and needs >= 3 finite points (else nearest
    fallback), idw skips them (>= 1), a barycentric containing-element
    with a non-finite vertex falls back to
    the nearest value.  The nearest value itself is returned RAW — if the
    particle's own node carries fill, the honest answer is that fill.
    All-finite stencils are bit-identical to the unfiltered path.
    LIMITATION: interface-shaped ``(K, N)`` sampled fields delegate to
    the W-interpolation kernels (``interp_w_spatial``), which do NOT
    filter — a poisoned neighbour there still yields NaN (interface
    scalars are rare; the W kernels' own contract is unchanged).
    """
    if mesh.sides is not None:
        return sample_side_cells(values, mesh, lons, lats, zs, alive=alive, nearest=nearest,
                                 stretch=stretch, method=method)

    # -- Validate method ----------------------------------------------------
    if method not in _METHOD_CODES:
        raise ValueError(
            f"Unknown method '{method}'. Valid method values are: "
            f"{_VALID_METHODS}"
        )

    # -- Coerce inputs -------------------------------------------------------
    values = np.asarray(values, dtype=np.float64)
    lons = np.asarray(lons, dtype=np.float64)
    lats = np.asarray(lats, dtype=np.float64)
    P = lons.shape[0]

    # -- Validate field size -------------------------------------------------
    if values.shape[-1] != mesh.n_nodes:
        raise ValueError(
            f"values.shape[-1]={values.shape[-1]} does not match "
            f"mesh.n_nodes={mesh.n_nodes}. "
            "Element-based fields are not supported; provide a node-based field."
        )

    # -- Default nearest / alive --------------------------------------------
    if nearest is None:
        nearest = find_nearest_nodes(mesh, lons, lats)
    nearest = np.asarray(nearest, dtype=np.int32)

    if alive is None:
        alive = np.ones(P, dtype=np.bool_)
    alive = np.asarray(alive, dtype=np.bool_)

    # -- 2D field -----------------------------------------------------------
    if values.ndim == 1:
        out = np.empty(P, dtype=np.float64)
        method_code = _METHOD_CODES[method]
        _loop_sample_2d(
            values, lons, lats, nearest, alive, method_code,
            mesh.nodes_lon, mesh.nodes_lat,
            mesh.elem_nodes, mesh.node_to_elems, mesh.node_to_elems_count,
            out,
        )
        return out

    # -- 3D field -----------------------------------------------------------
    if values.ndim == 2:
        if zs is None:
            raise ValueError(
                "zs (particle depths) is required for 3D field sampling"
            )
        zs = np.asarray(zs, dtype=np.float64)

        # Sigma mesh: must come FIRST (mesh.z_levels raises for sigma)
        if mesh.vertical_coord == "sigma":
            return _sample_sigma_3d(
                values, mesh, lons, lats, zs, nearest, alive, eta, method,
                Dmin=Dmin,
            )

        # Z-level mesh
        K = mesh.sigma.size  # number of interface levels
        z_levels = mesh.z_levels  # shape (K,)

        if values.shape[0] == K:
            # Interface field (K, N) — delegate to W-interp machinery
            # time_dir=+1.0: direction-free rule
            out = interp_w_spatial(
                values,
                z_levels,
                zs,
                lons,
                lats,
                nearest,
                alive,
                time_dir=+1.0,
                method=method,
                mesh=mesh,
                node_depths=mesh.depth,
            )
            # NaN-mask dead/invalid
            # Load-bearing for nearest<0: the delegated W kernels skip dead particles but still index nearest as-is — do not remove.
            out[~alive | (nearest < 0)] = np.nan
            return out

        elif values.shape[0] == K - 1:
            # Mid-layer field (K-1, N)
            # Compute mid-layer depths from interface boundaries
            z_mids = 0.5 * (z_levels[:-1] + z_levels[1:])
            method_code = _METHOD_CODES[method]
            out = np.empty(P, dtype=np.float64)
            _loop_sample_mid_3d(
                values, z_mids, zs, lons, lats, nearest, alive,
                method_code,
                mesh.depth,
                mesh.nodes_lon, mesh.nodes_lat,
                mesh.elem_nodes, mesh.node_to_elems, mesh.node_to_elems_count,
                out,
            )
            return out

        else:
            raise ValueError(
                f"3D z-level field shape[0]={values.shape[0]} does not match "
                f"K={K} (interface) or K-1={K - 1} (mid-layer) from mesh.sigma"
            )

    raise ValueError(
        f"values must be 1D (N,) or 2D (K, N) or (K-1, N), got shape {values.shape}"
    )


class BedColumns(NamedTuple):
    """Where the scalars of each node's column end (:func:`_bed_columns`)."""
    layer_limit: np.ndarray      #: float64 (N,): a layer field is read above it as stored
    held: np.ndarray             #: int32 (N,): the layer whose value holds from there on, -1 none
    interface_limit: np.ndarray  #: float64 (N,): an interface field is read no deeper


#: ``held`` of the scalars without the rule
_NO_HELD = np.empty(0, dtype=np.int32)

#: relative tolerance between a floor and a mid-depth of the level table (single-precision files)
_FLOOR_RTOL = 1e-6


def _last_wet_layer(mesh: Mesh) -> np.ndarray:
    """The last wet layer of every node, int64 ``(N,)``, 0-based, clipped to the
    levels in use: ``mesh.metadata["node_last_layer"]``, else the deepest layer
    whose mid-depth lies above the floor (the rule of :func:`_bed_columns`)."""
    declared = (mesh.metadata or {}).get("node_last_layer")
    z = np.asarray(mesh.z_levels, dtype=np.float64)
    mids = 0.5 * (z[:-1] + z[1:])
    if declared is None:
        depth = np.asarray(mesh.depth, dtype=np.float64)
        last = np.searchsorted(mids * (1.0 + _FLOOR_RTOL), depth, side="left") - 1
    else:
        last = np.asarray(declared, dtype=np.int64)
    return np.clip(last, 0, mids.size - 1)


def _bed_columns(mesh: Mesh) -> BedColumns | None:
    """The last wet layer of every node, as the limits of the module scalars.

    ``None`` where the rule has nothing to do: on a sigma mesh, without a layer,
    and with ``mesh.metadata["scalars_filled_down"]`` (the reader continues
    every 3-D scalar downward from its last value).

    The last wet layer ``L`` of a node is ``mesh.metadata["node_last_layer"]``
    (int ``(N,)``; the FESOM2 reader, from the levels in the mesh file), cut to
    the levels in use.  Without it, ``L`` is the deepest layer whose mid-depth
    lies above the floor ``mesh.depth``: a floor on an interface ends the layer
    above it, and FESOM2 places a partial-cell floor between the mid-depth of
    the last wet layer and the mid-depth of the layer below, which stays dry.
    A floor on a mid-depth itself takes the layer above; the first layer is
    always wet.

    ``layer_limit = min(depth, mid[L])``; ``held = L`` where the floor is at
    or below ``mid[L]``, else -1 (the column ends at the floor, between two
    wet mid-depths).  ``interface_limit`` is the floor or, if shallower, the
    lower interface of ``L``, one bit above it so that the interface below
    has no weight.

    Built once per mesh and level table (``mesh._bed_columns``).
    """
    metadata = mesh.metadata or {}
    if (mesh.vertical_coord == "sigma" or mesh.sigma.size < 2
            or metadata.get("scalars_filled_down")):
        return None
    declared = metadata.get("node_last_layer")
    key = (mesh.sigma, mesh.depth, declared)
    cached = mesh._bed_columns
    if cached is not None and all(a is b for a, b in zip(cached[0], key)):
        return cached[1]
    z = np.asarray(mesh.z_levels, dtype=np.float64)
    mids = 0.5 * (z[:-1] + z[1:])
    depth = np.asarray(mesh.depth, dtype=np.float64)
    last = _last_wet_layer(mesh)
    mid = mids[last]
    held = np.where(depth >= mid * (1.0 - _FLOOR_RTOL), last, -1).astype(np.int32)
    lower = z[last + 1]
    lower = np.where(last + 1 < z.size - 1, np.nextafter(lower, -np.inf), lower)
    columns = BedColumns(layer_limit=np.minimum(depth, mid), held=held,
                         interface_limit=np.minimum(depth, lower))
    mesh._bed_columns = (key, columns)
    return columns


def sample_scalars_bracketed_compact(
    fields_a: Sequence[np.ndarray],
    fields_b: Sequence[np.ndarray] | None,
    alpha: float,
    mesh: Mesh,
    lons: np.ndarray,
    lats: np.ndarray,
    indices: np.ndarray,
    zs: np.ndarray | None = None,
    *,
    nearest: np.ndarray | None = None,
    eta_a: np.ndarray | None = None,
    eta_b: np.ndarray | None = None,
    method: str = "leastsq",
    Dmin: float = 0.5,
    alpha_snap: float = 1e-12,
    hold_bed: bool = False,
) -> list[np.ndarray]:
    """Sample one or more node-based scalars across a time bracket on ``indices``.

    Computes the 1-ring neighbourhood, local projection (or containing-element
    weights) and z-level vertical brackets once per indexed particle across all
    requested scalars and both snapshots, then blends
    ``(1.0 - alpha) * xa + alpha * xb`` bit for bit with separate
    :func:`sample_field` calls.

    Parameters
    ----------
    fields_a : sequence of np.ndarray
        Snapshot-``a`` scalar fields, each ``(N,)``, ``(K-1, N)`` or ``(K, N)``.
    fields_b : sequence of np.ndarray or None
        Snapshot-``b`` scalar fields matching ``fields_a``, or ``None`` for a
        single-snapshot sample.
    alpha : float
        Linear time-blend weight in ``[0, 1]``.  Values within ``alpha_snap``
        of ``0`` or ``1`` read a single snapshot without blending.
    mesh : Mesh
        Mesh with search structures built.
    lons, lats : np.ndarray, shape ``(P,)``
        Particle longitudes and latitudes in degrees.
    indices : np.ndarray, shape ``(M,)``
        Integer particle indices into ``lons``, ``lats``, ``zs`` and ``nearest``.
    zs : np.ndarray or None, shape ``(P,)``
        Particle depths (positive-down metres); required if any field is 2-D.
    nearest : np.ndarray of int32 or None, shape ``(P,)``
        Pre-computed nearest node indices aligned with ``lons`` (entries at
        ``indices`` must be valid or ``-1`` for ``NaN``).  If ``None``, nearest
        nodes are searched for the indexed particles only.
    eta_a, eta_b : np.ndarray or None, shape ``(N,)``
        Free-surface elevations for sigma meshes at snapshots ``a`` and ``b``.
    method : str
        Horizontal interpolation method: ``"nearest"``, ``"leastsq"``,
        ``"barycentric"``, or ``"idw"``.
    Dmin : float
        Minimum sigma column thickness (m).
    alpha_snap : float
        Threshold around ``0`` and ``1`` that selects a single snapshot.
    hold_bed : bool
        The rule of the scalars a module reads: below the mid-depth of a
        node's last wet layer the value of that layer holds, and nothing
        stored below the bed enters (:func:`_bed_columns`; an interface field
        ends at the lower interface of that layer).  Changes nothing on sigma
        meshes, whose layers end at the bed, and on meshes whose reader fills
        its scalars downward.  False (sampled scalars, statistics): a layer
        field is interpolated down to the node's floor.

    Returns
    -------
    list of np.ndarray
        One float64 array of shape ``(M,)`` per entry of ``fields_a``.
    """
    if method not in _METHOD_CODES:
        raise ValueError(
            f"Unknown method '{method}'. Valid method values are: "
            f"{_VALID_METHODS}"
        )

    raw_a = list(fields_a)
    n_scalars = len(raw_a)
    if n_scalars == 0:
        return []

    raw_b = None if fields_b is None else list(fields_b)
    if raw_b is not None and len(raw_b) != n_scalars:
        raise ValueError(
            f"fields_b length {len(raw_b)} does not match fields_a length {n_scalars}"
        )

    alpha_f = float(alpha)
    if raw_b is None or abs(alpha_f) < alpha_snap:
        use_two = False
        eff_a = raw_a
        eff_b = None
        eff_eta_a = eta_a
        eff_eta_b = None
    elif abs(alpha_f - 1.0) < alpha_snap:
        use_two = False
        eff_a = raw_b
        eff_b = None
        eff_eta_a = eta_b
        eff_eta_b = None
    elif (all(a is b for a, b in zip(raw_a, raw_b))
          and (mesh.vertical_coord != "sigma" or eta_a is eta_b)):
        # One snapshot only when both samples are the same: on a sigma mesh
        # the column height depth + eta also depends on the snapshot's eta.
        use_two = False
        eff_a = raw_a
        eff_b = None
        eff_eta_a = eta_a
        eff_eta_b = None
    else:
        use_two = True
        eff_a = raw_a
        eff_b = raw_b
        eff_eta_a = eta_a
        eff_eta_b = eta_b

    arr_a = [np.ascontiguousarray(a, dtype=np.float64) for a in eff_a]
    arr_b = ([np.ascontiguousarray(b, dtype=np.float64) for b in eff_b]
             if use_two else None)

    for k, a in enumerate(arr_a):
        if a.ndim not in (1, 2):
            raise ValueError(
                f"values must be 1D (N,) or 2D (K, N) or (K-1, N), got shape {a.shape}"
            )
        if a.shape[-1] != mesh.n_nodes:
            raise ValueError(
                f"values.shape[-1]={a.shape[-1]} does not match "
                f"mesh.n_nodes={mesh.n_nodes}. "
                "Element-based fields are not supported; provide a node-based field."
            )
        if arr_b is not None and arr_b[k].shape != a.shape:
            raise ValueError(
                f"fields_b[{k}] shape {arr_b[k].shape} does not match "
                f"fields_a[{k}] shape {a.shape}"
            )

    lons = np.asarray(lons, dtype=np.float64)
    lats = np.asarray(lats, dtype=np.float64)
    idx = np.ascontiguousarray(indices, dtype=np.int64)
    if idx.ndim != 1:
        raise ValueError(f"indices must be 1D, got shape {idx.shape}")
    M = int(idx.shape[0])
    P = int(lons.shape[0])

    need_z = any(a.ndim == 2 for a in arr_a)
    if need_z:
        if zs is None:
            raise ValueError(
                "zs (particle depths) is required for 3D field sampling"
            )
        zs = np.asarray(zs, dtype=np.float64)

    if M == 0:
        return [np.empty(0, dtype=np.float64) for _ in range(n_scalars)]

    if nearest is None:
        lons_eval = np.ascontiguousarray(lons[idx], dtype=np.float64)
        lats_eval = np.ascontiguousarray(lats[idx], dtype=np.float64)
        zs_eval = (np.ascontiguousarray(zs[idx], dtype=np.float64)
                   if need_z else None)
        nn_eval = np.ascontiguousarray(
            find_nearest_nodes(mesh, lons_eval, lats_eval), dtype=np.int32
        )
        idx_eval = np.arange(M, dtype=np.int64)
    else:
        nn_eval = np.asarray(nearest, dtype=np.int32)
        if nn_eval.shape != (P,):
            raise ValueError(
                f"nearest shape {nn_eval.shape} does not match particle count ({P},)"
            )
        lons_eval = lons
        lats_eval = lats
        zs_eval = zs
        idx_eval = idx

    method_code = _METHOD_CODES[method]
    is_sigma = mesh.vertical_coord == "sigma"
    K = mesh.sigma.size if (need_z and not is_sigma) else 0
    bed = _bed_columns(mesh) if (hold_bed and need_z) else None

    grp_2d: list[int] = []
    grp_mid3d: list[int] = []
    grp_other: list[int] = []
    for k, a in enumerate(arr_a):
        if a.ndim == 1:
            grp_2d.append(k)
        elif not is_sigma and a.shape[0] == K - 1:
            grp_mid3d.append(k)
        else:
            grp_other.append(k)

    results: list[np.ndarray | None] = [None] * n_scalars

    n_threads = max(1, int(get_num_threads()))

    if grp_2d:
        fa_t = tuple(arr_a[k] for k in grp_2d)
        fb_t = tuple(arr_b[k] for k in grp_2d) if use_two else fa_t
        out_2d = np.empty((len(grp_2d), M), dtype=np.float64)
        _loop_sample_2d_bracketed(
            fa_t, fb_t, alpha_f, use_two,
            lons_eval, lats_eval, nn_eval, idx_eval,
            method_code,
            mesh.nodes_lon, mesh.nodes_lat,
            mesh.elem_nodes, mesh.node_to_elems, mesh.node_to_elems_count,
            out_2d, n_threads,
        )
        for pos, k in enumerate(grp_2d):
            results[k] = out_2d[pos]

    if grp_mid3d:
        z_levels = mesh.z_levels
        z_mids = np.ascontiguousarray(
            0.5 * (z_levels[:-1] + z_levels[1:]), dtype=np.float64
        )
        fa_t = tuple(arr_a[k] for k in grp_mid3d)
        fb_t = tuple(arr_b[k] for k in grp_mid3d) if use_two else fa_t
        out_3d = np.empty((len(grp_mid3d), M), dtype=np.float64)
        _loop_sample_mid_3d_bracketed(
            fa_t, fb_t, alpha_f, use_two,
            z_mids, zs_eval, lons_eval, lats_eval, nn_eval, idx_eval,
            method_code,
            mesh.depth if bed is None else bed.layer_limit,
            mesh.nodes_lon, mesh.nodes_lat,
            mesh.elem_nodes, mesh.node_to_elems, mesh.node_to_elems_count,
            out_3d, n_threads, _NO_HELD if bed is None else bed.held,
        )
        for pos, k in enumerate(grp_mid3d):
            results[k] = out_3d[pos]

    if grp_other:
        # Sigma 3-D or z-level interface (K, N): evaluate compactly per snapshot
        lo_sub = lons_eval[idx_eval]
        la_sub = lats_eval[idx_eval]
        z_sub = zs_eval[idx_eval]
        nn_sub = nn_eval[idx_eval]
        alive_sub = np.ones(M, dtype=np.bool_)
        beta = 1.0 - alpha_f
        column = mesh
        if bed is not None:
            # interface fields (K, N): every column ends at bed.interface_limit
            # (the "nearest" method reads no node depths, so its depth is cut here)
            column = copy.copy(mesh)
            column.depth = bed.interface_limit
            if method == "nearest":
                has_node = nn_sub >= 0
                z_sub[has_node] = np.minimum(z_sub[has_node],
                                             bed.interface_limit[nn_sub[has_node]])
        for k in grp_other:
            xa = sample_field(
                arr_a[k], column, lo_sub, la_sub, zs=z_sub,
                nearest=nn_sub, alive=alive_sub, eta=eff_eta_a,
                method=method, Dmin=Dmin,
            )
            if use_two:
                xb = sample_field(
                    arr_b[k], column, lo_sub, la_sub, zs=z_sub,
                    nearest=nn_sub, alive=alive_sub, eta=eff_eta_b,
                    method=method, Dmin=Dmin,
                )
                results[k] = beta * xa + alpha_f * xb
            else:
                results[k] = xa

    return results  # type: ignore[return-value]


def sample_scalars_bracketed(
    fields_a: Sequence[np.ndarray],
    fields_b: Sequence[np.ndarray] | None,
    alpha: float,
    mesh: Mesh,
    lons: np.ndarray,
    lats: np.ndarray,
    zs: np.ndarray | None = None,
    *,
    nearest: np.ndarray | None = None,
    alive: np.ndarray | None = None,
    eta_a: np.ndarray | None = None,
    eta_b: np.ndarray | None = None,
    method: str = "leastsq",
    Dmin: float = 0.5,
    alpha_snap: float = 1e-12,
) -> list[np.ndarray]:
    """Sample one or more node-based scalars across a time bracket for all particles.

    Full-length wrapper around :func:`sample_scalars_bracketed_compact`: returns
    one float64 array of shape ``(P,)`` per scalar, with ``NaN`` where
    ``alive`` is ``False`` or ``nearest < 0``.
    """
    lons_arr = np.asarray(lons, dtype=np.float64)
    P = int(lons_arr.shape[0])
    n_scalars = len(fields_a)
    if n_scalars == 0:
        return []

    if alive is None:
        all_alive = True
        idx = np.arange(P, dtype=np.int64)
    else:
        alive_b = np.asarray(alive, dtype=np.bool_)
        all_alive = bool(alive_b.all())
        idx = np.arange(P, dtype=np.int64) if all_alive else np.flatnonzero(alive_b)

    compact = sample_scalars_bracketed_compact(
        fields_a, fields_b, alpha, mesh, lons_arr, lats, idx, zs=zs,
        nearest=nearest, eta_a=eta_a, eta_b=eta_b,
        method=method, Dmin=Dmin, alpha_snap=alpha_snap,
    )
    if all_alive:
        return compact
    out = []
    for arr in compact:
        full = np.full(P, np.nan, dtype=np.float64)
        if idx.size:
            full[idx] = arr
        out.append(full)
    return out


__all__ = [
    "sample_field",
    "sample_scalars_bracketed",
    "sample_scalars_bracketed_compact",
    "S_NEAREST",
    "S_LEASTSQ",
    "S_BARYCENTRIC",
    "S_IDW",
    "_METHOD_CODES",
    "_combine_horizontal",
    "_loop_sample_2d",
    "_interp_mid_linear_single",
    "_loop_sample_mid_3d",
    "_loop_sample_mid_sigma",
    "_sample_sigma_3d",
]
