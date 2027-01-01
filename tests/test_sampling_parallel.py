"""Parallel scalar sampling kernels, fused bracketed sampling, column
forward-fill, and record-step sampling guard.

Every parallel and fused kernel is checked bit for bit against a private copy
of the original reference implementation across thread counts 1, 2 and 3, on
synthetic triangular and quadrilateral meshes (2-D, 3-D z-level and sigma),
including NaN cells, surface and bottom clamping, antimeridian wrap, degenerate
stencils and dead particles.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from kelp.core.config import AppConfig, DataConfig, MeshConfig, ModeConfig, NumericsConfig, TimeConfig
from kelp.core.mesh import (
    Mesh,
    _polygon_weights,
    _seam_safe_lon0,
    build_node_to_elems,
    build_search,
    find_nearest_nodes,
)
from kelp.core.particles import ParticleStatus, make_state
from kelp.numerics.sampling import (
    S_BARYCENTRIC,
    S_IDW,
    S_LEASTSQ,
    S_NEAREST,
    _METHOD_CODES,
    _interp_mid_linear_single,
)
from tests._bitwise import assert_bitwise

try:
    import numba
    HAS_NUMBA = True
except ImportError:  # pragma: no cover
    HAS_NUMBA = False

METHODS = ("nearest", "leastsq", "barycentric", "idw")
THREAD_COUNTS = (1, 2, 3)


def _run_at_threads(n_threads: int, fn):
    """Run ``fn()`` with Numba set to ``n_threads`` (skip if above env cap)."""
    if not HAS_NUMBA:
        if n_threads != 1:
            pytest.skip("numba not installed")
        return fn()
    if n_threads > numba.config.NUMBA_NUM_THREADS:
        pytest.skip(
            f"n_threads={n_threads} exceeds NUMBA_NUM_THREADS="
            f"{numba.config.NUMBA_NUM_THREADS}"
        )
    before = numba.get_num_threads()
    try:
        numba.set_num_threads(n_threads)
        return fn()
    finally:
        numba.set_num_threads(before)


# ---------------------------------------------------------------------------
# Private copies of the original reference implementations (bit-for-bit oracle)
# ---------------------------------------------------------------------------

_REF_MAX_NEIGHBOURS = 64


def _ref_collect_neighbour_nodes(node_idx, node_to_elems, node_to_elems_count, elem_nodes):
    """Original allocating 1-ring helper (centre first, linear dedup, at most
    64 nodes), in plain Python so the oracle shares no code with the
    scratch-taking kernel."""
    buf = np.empty(_REF_MAX_NEIGHBOURS, dtype=np.int32)
    buf[0] = node_idx
    count = 1
    n_elems = int(node_to_elems_count[node_idx])
    max_v = elem_nodes.shape[1]
    for k in range(n_elems):
        e = int(node_to_elems[node_idx, k])
        if e < 0:
            continue
        for v in range(max_v):
            nd = int(elem_nodes[e, v])
            if nd < 0:
                continue
            found = False
            for j in range(count):
                if buf[j] == nd:
                    found = True
                    break
            if not found and count < _REF_MAX_NEIGHBOURS:
                buf[count] = nd
                count += 1
    return buf, count


def _ref_combine_horizontal(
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
) -> float:
    """The value at the particle from the 1-ring node values, written out with
    its own search of the containing element and its own fits."""
    SLM = 111120.0  # METERS_PER_DEG_LAT
    DEG2R = 0.017453292519943295  # DEG2RAD

    # Fallback value: nearest-node
    fallback = node_vals[0]

    if method_code == S_NEAREST:
        return fallback

    # -----------------------------------------------------------------
    # IDW: inverse-distance-squared weighting over the 1-ring
    # -----------------------------------------------------------------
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

    # -----------------------------------------------------------------
    # BARYCENTRIC: find the containing element via the 1-ring of nn
    # -----------------------------------------------------------------
    if method_code == S_BARYCENTRIC:
        R = 6371000.0  # R_EARTH_STANDARD

        n_elems = int(node_to_elems_count[nn])
        max_v = elem_nodes.shape[1]

        for k in range(n_elems):
            e = int(node_to_elems[nn, k])
            if e < 0:
                continue

            # Collect valid distinct vertices
            verts = np.empty(max_v, dtype=np.int32)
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

            # seam-safe origin: the raw vertex mean, or the first vertex plus the
            # mean wrapped offset for an element straddling +-180
            lon0 = _seam_safe_lon0(nodes_lon, verts, n_valid)
            lat0 = 0.0
            for v in range(n_valid):
                lat0 += nodes_lat[verts[v]]
            lat0 /= n_valid

            cos_lat0 = np.cos(lat0 * DEG2R)

            vx = np.empty(n_valid, dtype=np.float64)
            vy = np.empty(n_valid, dtype=np.float64)
            for v in range(n_valid):
                dlon = ((nodes_lon[verts[v]] - lon0 + 180.0) % 360.0) - 180.0
                dlat = nodes_lat[verts[v]] - lat0
                vx[v] = dlon * DEG2R * R * cos_lat0
                vy[v] = dlat * DEG2R * R

            dlon_p = ((lon_p - lon0 + 180.0) % 360.0) - 180.0
            dlat_p = lat_p - lat0
            px = dlon_p * DEG2R * R * cos_lat0
            py = dlat_p * DEG2R * R

            # Fan triangulation from vertex 0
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
                    # PERFORMANCE GATE: quads (n_valid == 4) use Wachspress
                    # weights (all four vertices, smooth, order-independent);
                    # triangles keep the inline 3-vertex blend below.
                    if n_valid == 4:
                        # Product-form Wachspress: no sentinel, valid on
                        # edges and vertices too.
                        wts = _polygon_weights(px, py, vx, vy, n_valid)
                        acc = 0.0
                        ok = True
                        for vi in range(n_valid):
                            nvtx = verts[vi]
                            vval = node_vals[0]
                            fnd = False
                            for j in range(n_neigh):
                                if neigh[j] == nvtx:
                                    vval = node_vals[j]
                                    fnd = True
                                    break
                            if not fnd or not np.isfinite(vval):
                                # missing vertex (defensive) or a
                                # coastal/bottom fill vertex — fall back
                                ok = False
                                break
                            acc += wts[vi] * vval
                        if ok:
                            return acc
                        return fallback

                    # Triangle path: blend the (i0, i1, i2) sub-triangle
                    # vertices.
                    n0v = verts[i0]
                    n1v = verts[i1]
                    n2v = verts[i2]

                    # Look up values for these vertex nodes from neigh array
                    val0 = node_vals[0]  # will be overwritten if found
                    val1 = node_vals[0]
                    val2 = node_vals[0]
                    found0 = False; found1 = False; found2 = False
                    for j in range(n_neigh):
                        if neigh[j] == n0v:
                            val0 = node_vals[j]; found0 = True
                        if neigh[j] == n1v:
                            val1 = node_vals[j]; found1 = True
                        if neigh[j] == n2v:
                            val2 = node_vals[j]; found2 = True

                    if not (found0 and found1 and found2):
                        # Missing vertex in 1-ring — fallback
                        # defensive: unreachable — 1-ring construction guarantees all vertices of nn's elements are in neigh
                        return fallback
                    if not (np.isfinite(val0) and np.isfinite(val1)
                            and np.isfinite(val2)):
                        # coastal/bottom fill vertex — fall back to nearest
                        return fallback

                    return w1 * val0 + w2 * val1 + w3 * val2

        # No containing element found in 1-ring — fallback
        return fallback

    # -----------------------------------------------------------------
    # LEASTSQ: planar fit a0 + a1*dx + a2*dy over the 1-ring in
    # CENTERED metric coords (dx, dy relative to particle position —
    # eliminates catastrophic cancellation)
    # -----------------------------------------------------------------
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

            # Centered metric coords relative to particle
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

        a21 = a12; a31 = a13; a32 = a23

        det = (a11 * a22 * a33
               + a12 * a23 * a31
               + a13 * a21 * a32
               - a13 * a22 * a31
               - a12 * a21 * a33
               - a11 * a23 * a32)

        # scale-relative singularity guard — see interpolate._plane_at_origin
        # (the node-1-ring stencil here is rarely rank-deficient, unlike
        # the element rings)
        if abs(det) < 1e-12 or abs(det) < 1e-12 * abs(a11 * a22 * a33):
            return fallback

        inv = 1.0 / abs(det)
        b11 = a22 * a33 - a23 * a32
        b12 = a13 * a32 - a12 * a33
        b13 = a12 * a23 - a13 * a22

        # At the particle (dx=dy=0), result is just a0
        a0 = (b11 * f0 + b12 * f1 + b13 * f2) * inv
        return a0

    # Unknown code — should not reach here
    return fallback


if HAS_NUMBA:
    _ref_combine_horizontal = numba.njit(_ref_combine_horizontal)


def _ref_loop_sample_2d(
    values, lons, lats, nearest, alive, method_code,
    nodes_lon, nodes_lat, elem_nodes, node_to_elems, node_to_elems_count, out,
):
    P = lons.shape[0]
    for i in range(P):
        if not alive[i] or nearest[i] < 0:
            out[i] = np.nan
            continue
        nn = int(nearest[i])
        buf, count = _ref_collect_neighbour_nodes(
            nn, node_to_elems, node_to_elems_count, elem_nodes
        )
        node_vals = np.empty(count, dtype=np.float64)
        for k in range(count):
            node_vals[k] = values[buf[k]]
        out[i] = _ref_combine_horizontal(
            node_vals, buf, count,
            lons[i], lats[i],
            nodes_lon, nodes_lat, nn,
            method_code,
            elem_nodes, node_to_elems, node_to_elems_count,
        )


def _ref_loop_sample_mid_3d(
    field, z_mids, zs, lons, lats, nearest, alive, method_code,
    node_depths, nodes_lon, nodes_lat, elem_nodes, node_to_elems,
    node_to_elems_count, out,
):
    P = lons.shape[0]
    for i in range(P):
        if not alive[i] or nearest[i] < 0:
            out[i] = np.nan
            continue
        nn = int(nearest[i])
        z_p = zs[i]
        buf, count = _ref_collect_neighbour_nodes(
            nn, node_to_elems, node_to_elems_count, elem_nodes
        )
        node_vals = np.empty(count, dtype=np.float64)
        for k in range(count):
            nd = buf[k]
            z_eval = z_p if z_p < node_depths[nd] else node_depths[nd]
            node_vals[k] = _interp_mid_linear_single(field, z_mids, z_eval, nd)
        out[i] = _ref_combine_horizontal(
            node_vals, buf, count,
            lons[i], lats[i],
            nodes_lon, nodes_lat, nn,
            method_code,
            elem_nodes, node_to_elems, node_to_elems_count,
        )


def _ref_loop_sample_mid_sigma(
    field, sigma_lev, zs, lons, lats, nearest, alive, method_code,
    node_depths, eta_nodes, Dmin, nodes_lon, nodes_lat,
    elem_nodes, node_to_elems, node_to_elems_count, out,
):
    K1 = field.shape[0]
    P = lons.shape[0]
    for i in range(P):
        if not alive[i] or nearest[i] < 0:
            out[i] = np.nan
            continue
        nn = int(nearest[i])
        z_p = zs[i]
        buf, count = _ref_collect_neighbour_nodes(
            nn, node_to_elems, node_to_elems_count, elem_nodes
        )
        node_vals = np.empty(count, dtype=np.float64)
        for k in range(count):
            nd = buf[k]
            H = node_depths[nd] + eta_nodes[nd]
            if H < Dmin:
                H = Dmin
            z_eval = z_p if z_p < H else H
            z_mids_col = np.empty(K1, dtype=np.float64)
            for m in range(K1):
                sig_mid = 0.5 * (sigma_lev[m] + sigma_lev[m + 1])
                z_mids_col[m] = (1.0 - sig_mid) * H
            node_vals[k] = _interp_mid_linear_single(field, z_mids_col, z_eval, nd)
        out[i] = _ref_combine_horizontal(
            node_vals, buf, count,
            lons[i], lats[i],
            nodes_lon, nodes_lat, nn,
            method_code,
            elem_nodes, node_to_elems, node_to_elems_count,
        )


def _ref_ffill_columns(arr: np.ndarray) -> np.ndarray:
    mask = np.isfinite(arr)
    idx = np.where(mask, np.arange(arr.shape[0])[:, None], 0)
    np.maximum.accumulate(idx, axis=0, out=idx)
    filled = arr[idx, np.arange(arr.shape[1])[None, :]]
    seen = np.maximum.accumulate(mask, axis=0)
    filled[~seen] = np.nan
    return np.ascontiguousarray(filled)


def _ref_blend(xa: np.ndarray, xb: np.ndarray | None, alpha: float,
               alpha_snap: float = 1e-12) -> np.ndarray:
    if xb is None or abs(alpha) < alpha_snap:
        return xa.copy()
    if abs(alpha - 1.0) < alpha_snap:
        return xb.copy()
    beta = 1.0 - alpha
    return beta * xa + alpha * xb


# ---------------------------------------------------------------------------
# Synthetic meshes & test fixtures
# ---------------------------------------------------------------------------

def _make_mesh(
    kind: str,
    *,
    vertical: str = "zlevel",
    seed: int = 17,
    lon0: float = 2.0,
    lat0: float = 40.0,
) -> Mesh:
    """Build a triangulated or quadrilateral synthetic mesh with varying
    bathymetry and varying node degrees (corner, edge, interior)."""
    rng = np.random.default_rng(seed)
    nx, ny = 9, 8
    xs = lon0 + np.linspace(0.0, 4.0, nx)
    ys = lat0 + np.linspace(0.0, 3.5, ny)
    gx, gy = np.meshgrid(xs, ys)
    # Small interior jitter so triangles/quads remain convex and non-degenerate
    jx = np.zeros_like(gx)
    jy = np.zeros_like(gy)
    jx[1:-1, 1:-1] = rng.uniform(-0.08, 0.08, size=(ny - 2, nx - 2))
    jy[1:-1, 1:-1] = rng.uniform(-0.08, 0.08, size=(ny - 2, nx - 2))
    lon = (gx + jx).ravel().astype(np.float64)
    lat = (gy + jy).ravel().astype(np.float64)
    # Wrap to [-180, 180) so antimeridian meshes wrap cleanly
    lon = ((lon + 180.0) % 360.0) - 180.0
    N = nx * ny

    elems = []
    if kind == "tri":
        for j in range(ny - 1):
            for i in range(nx - 1):
                n0 = j * nx + i
                n1, n2, n3 = n0 + 1, n0 + nx, n0 + nx + 1
                elems.append([n0, n1, n2])
                elems.append([n1, n3, n2])
    elif kind == "quad":
        for j in range(ny - 1):
            for i in range(nx - 1):
                n0 = j * nx + i
                n1, n2, n3 = n0 + 1, n0 + nx + 1, n0 + nx
                elems.append([n0, n1, n2, n3])
    else:
        raise ValueError(kind)

    elem_nodes = np.array(elems, dtype=np.int32)
    n2e, n2e_count = build_node_to_elems(N, elem_nodes)
    # Varying node depths (shallow coast to deep interior)
    depth = rng.uniform(15.0, 140.0, size=N).astype(np.float64)
    depth[0] = 8.0
    depth[nx - 1] = 12.0

    if vertical == "zlevel":
        sigma = np.array([0.0, 10.0, 25.0, 50.0, 90.0, 150.0], dtype=np.float64)
        vcoord = "zlevel"
    elif vertical == "sigma":
        sigma = np.array([1.0, 0.8, 0.55, 0.3, 0.1, 0.0], dtype=np.float64)
        vcoord = "sigma"
    else:
        raise ValueError(vertical)

    ec_lon = np.array([lon[e].mean() for e in elem_nodes], dtype=np.float64)
    ec_lat = np.array([lat[e].mean() for e in elem_nodes], dtype=np.float64)
    mesh = Mesh(
        name=f"synth_{kind}_{vertical}",
        nodes_lon=lon,
        nodes_lat=lat,
        depth=depth,
        elem_nodes=elem_nodes,
        elem_center_lon=ec_lon,
        elem_center_lat=ec_lat,
        node_to_elems=n2e,
        node_to_elems_count=n2e_count,
        sigma=sigma,
        vertical_coord=vcoord,
    )
    build_search(mesh)
    return mesh


def _make_particles(mesh: Mesh, n_particles: int = 320, *, seed: int = 31):
    """Build particle positions covering interior, corners, coincident nodes,
    surface, column bottom, dead particles, and invalid nearest indices."""
    rng = np.random.default_rng(seed)
    N = mesh.n_nodes
    # Alternate interior and boundary/corner nodes so consecutive particles on
    # the same thread have different 1-ring degrees (exposes stale scratch).
    deg = mesh.node_to_elems_count
    hi_nodes = np.flatnonzero(deg == deg.max())
    lo_nodes = np.flatnonzero(deg == deg.min())

    lons = np.empty(n_particles, dtype=np.float64)
    lats = np.empty(n_particles, dtype=np.float64)
    zs = np.empty(n_particles, dtype=np.float64)
    alive = np.ones(n_particles, dtype=np.bool_)

    for i in range(n_particles):
        if i % 4 == 0:
            nd = int(hi_nodes[i % hi_nodes.size])
        elif i % 4 == 1:
            nd = int(lo_nodes[i % lo_nodes.size])
        else:
            nd = int(rng.integers(0, N))
        # Jitter around chosen node; some particles sit exactly on a node
        if i % 17 == 0:
            lons[i] = mesh.nodes_lon[nd]
            lats[i] = mesh.nodes_lat[nd]
        else:
            lons[i] = ((mesh.nodes_lon[nd] + rng.uniform(-0.22, 0.22) + 180.0) % 360.0) - 180.0
            lats[i] = mesh.nodes_lat[nd] + rng.uniform(-0.22, 0.22)

        # Cover surface, above-surface, interior, exact bottom, and below-bottom
        mod = i % 10
        if mod == 0:
            zs[i] = 0.0
        elif mod == 1:
            zs[i] = -2.5
        elif mod == 2:
            zs[i] = float(mesh.depth[nd])
        elif mod == 3:
            zs[i] = float(mesh.depth[nd]) + 35.0
        else:
            zs[i] = float(rng.uniform(0.0, 145.0))

        if i % 23 == 0:
            alive[i] = False

    nearest = find_nearest_nodes(mesh, lons, lats).astype(np.int32)
    # Mark some particles with invalid nearest = -1
    nearest[7::29] = -1
    return lons, lats, zs, nearest, alive


def _make_field(shape, *, seed: int = 101, nan_frac: float = 0.12) -> np.ndarray:
    rng = np.random.default_rng(seed)
    arr = rng.uniform(-5.0, 35.0, size=shape).astype(np.float64)
    if nan_frac > 0.0:
        mask = rng.random(shape) < nan_frac
        arr[mask] = np.nan
    return np.ascontiguousarray(arr)


# ---------------------------------------------------------------------------
# 1. Scratch-taking 1-ring neighbour helper
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["tri", "quad"])
def test_collect_neighbour_nodes_into_matches_original_and_ignores_stale_tail(kind):
    from kelp.numerics.vertical import _MAX_NEIGHBOURS, _collect_neighbour_nodes_into

    mesh = _make_mesh(kind)
    buf = np.full(_MAX_NEIGHBOURS, 999999, dtype=np.int32)
    # Visit highest-degree nodes first, then lowest-degree nodes, reusing buf
    order = np.argsort(-mesh.node_to_elems_count)
    for nd in order:
        ref_buf, ref_cnt = _ref_collect_neighbour_nodes(
            int(nd), mesh.node_to_elems, mesh.node_to_elems_count, mesh.elem_nodes
        )
        got_cnt = _collect_neighbour_nodes_into(
            int(nd), mesh.node_to_elems, mesh.node_to_elems_count, mesh.elem_nodes, buf
        )
        assert got_cnt == ref_cnt
        np.testing.assert_array_equal(buf[:got_cnt], ref_buf[:ref_cnt])


def _make_star_mesh(degree: int = 80, *, vertical: str = "zlevel") -> Mesh:
    """Fan of ``degree`` triangles around node 0: its 1-ring holds
    ``degree + 1`` nodes, more than the 64-node stencil cap."""
    N = degree + 1
    ang = np.linspace(0.0, 2.0 * np.pi, degree, endpoint=False)
    lon = np.empty(N, dtype=np.float64)
    lat = np.empty(N, dtype=np.float64)
    lon[0], lat[0] = 10.0, 45.0
    lon[1:] = 10.0 + 0.5 * np.cos(ang)
    lat[1:] = 45.0 + 0.5 * np.sin(ang)
    elems = np.empty((degree, 3), dtype=np.int32)
    for k in range(degree):
        elems[k] = (0, 1 + k, 1 + (k + 1) % degree)
    n2e, n2e_count = build_node_to_elems(N, elems)
    depth = np.linspace(5.0, 120.0, N, dtype=np.float64)
    if vertical == "zlevel":
        sigma = np.array([0.0, 10.0, 30.0, 60.0, 100.0], dtype=np.float64)
    else:
        sigma = np.array([1.0, 0.75, 0.5, 0.2, 0.0], dtype=np.float64)
    mesh = Mesh(
        name=f"star{degree}_{vertical}",
        nodes_lon=lon,
        nodes_lat=lat,
        depth=depth,
        elem_nodes=elems,
        elem_center_lon=lon[elems].mean(axis=1),
        elem_center_lat=lat[elems].mean(axis=1),
        node_to_elems=n2e,
        node_to_elems_count=n2e_count,
        sigma=sigma,
        vertical_coord=vertical,
    )
    build_search(mesh)
    return mesh


def _star_particles(mesh: Mesh, n_particles: int = 240, *, seed: int = 1):
    """Particles around the hub; nearest alternates between the hub (degree
    80) and a rim node (degree 2), so one thread switches stencil sizes."""
    rng = np.random.default_rng(seed)
    ang = rng.uniform(0.0, 2.0 * np.pi, n_particles)
    rad = rng.uniform(0.0, 0.45, n_particles)
    lons = 10.0 + rad * np.cos(ang)
    lats = 45.0 + rad * np.sin(ang)
    zs = rng.uniform(-5.0, 130.0, n_particles)
    nearest = find_nearest_nodes(mesh, lons, lats).astype(np.int32)
    nearest[0::2] = 0
    nearest[1::2] = 75
    nearest[5::37] = -1
    alive = np.ones(n_particles, dtype=np.bool_)
    alive[::19] = False
    return lons, lats, zs, nearest, alive


def test_collect_neighbour_nodes_into_degree_above_cap_matches_original():
    from kelp.numerics.vertical import _MAX_NEIGHBOURS, _collect_neighbour_nodes_into

    mesh = _make_star_mesh(80)
    assert int(mesh.node_to_elems_count[0]) == 80
    buf = np.full(_MAX_NEIGHBOURS, -777, dtype=np.int32)
    for nd in (0, 1, 40, 80, 0, 2, 0):
        ref_buf, ref_cnt = _ref_collect_neighbour_nodes(
            nd, mesh.node_to_elems, mesh.node_to_elems_count, mesh.elem_nodes
        )
        got_cnt = _collect_neighbour_nodes_into(
            nd, mesh.node_to_elems, mesh.node_to_elems_count, mesh.elem_nodes, buf
        )
        assert got_cnt == ref_cnt, nd
        np.testing.assert_array_equal(buf[:got_cnt], ref_buf[:ref_cnt])
        if nd == 0:
            assert got_cnt == 64  # 81 ring nodes truncated at the cap


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("n_threads", THREAD_COUNTS)
def test_sampling_loops_degree_above_cap_match_reference_bitwise(method, n_threads):
    from kelp.numerics.sampling import (
        _loop_sample_2d,
        _loop_sample_mid_3d,
        _loop_sample_mid_sigma,
        sample_scalars_bracketed,
    )

    mcode = _METHOD_CODES[method]
    mesh = _make_star_mesh(80, vertical="zlevel")
    lons, lats, zs, nearest, alive = _star_particles(mesh, seed=1)
    z_levels = mesh.z_levels
    z_mids = 0.5 * (z_levels[:-1] + z_levels[1:])
    f2a = _make_field((mesh.n_nodes,), seed=121, nan_frac=0.15)
    f2b = _make_field((mesh.n_nodes,), seed=122, nan_frac=0.15)
    f3a = _make_field((z_mids.size, mesh.n_nodes), seed=123, nan_frac=0.15)
    f3b = _make_field((z_mids.size, mesh.n_nodes), seed=124, nan_frac=0.15)
    grid = (mesh.nodes_lon, mesh.nodes_lat,
            mesh.elem_nodes, mesh.node_to_elems, mesh.node_to_elems_count)

    def ref2(vals):
        out = np.empty(lons.size, dtype=np.float64)
        _ref_loop_sample_2d(vals, lons, lats, nearest, alive, mcode, *grid, out)
        return out

    def ref3(field):
        out = np.empty(lons.size, dtype=np.float64)
        _ref_loop_sample_mid_3d(field, z_mids, zs, lons, lats, nearest, alive, mcode,
                                mesh.depth, *grid, out)
        return out

    def run():
        o2 = np.empty(lons.size, dtype=np.float64)
        _loop_sample_2d(f2a, lons, lats, nearest, alive, mcode, *grid, o2)
        o3 = np.empty(lons.size, dtype=np.float64)
        _loop_sample_mid_3d(f3a, z_mids, zs, lons, lats, nearest, alive, mcode,
                            mesh.depth, *grid, o3)
        fused = sample_scalars_bracketed(
            (f2a, f3a), (f2b, f3b), 0.37, mesh, lons, lats, zs,
            nearest=nearest, alive=alive, method=method,
        )
        return o2, o3, fused

    o2, o3, (g2, g3) = _run_at_threads(n_threads, run)
    r2a, r3a = ref2(f2a), ref3(f3a)
    assert_bitwise(o2, r2a, f"star 2d {method} t={n_threads}")
    assert_bitwise(o3, r3a, f"star mid3d {method} t={n_threads}")
    assert_bitwise(g2, _ref_blend(r2a, ref2(f2b), 0.37), f"star fused 2d {method}")
    assert_bitwise(g3, _ref_blend(r3a, ref3(f3b), 0.37), f"star fused 3d {method}")

    mesh_s = _make_star_mesh(80, vertical="sigma")
    lons, lats, zs, nearest, alive = _star_particles(mesh_s, seed=2)
    fs = _make_field((mesh_s.sigma.size - 1, mesh_s.n_nodes), seed=125, nan_frac=0.15)
    eta = np.random.default_rng(126).uniform(-0.8, 0.8, size=mesh_s.n_nodes)
    grid_s = (mesh_s.nodes_lon, mesh_s.nodes_lat,
              mesh_s.elem_nodes, mesh_s.node_to_elems, mesh_s.node_to_elems_count)
    ref_s = np.empty(lons.size, dtype=np.float64)
    _ref_loop_sample_mid_sigma(fs, mesh_s.sigma, zs, lons, lats, nearest, alive, mcode,
                               mesh_s.depth, eta, 0.5, *grid_s, ref_s)

    def run_s():
        out = np.empty(lons.size, dtype=np.float64)
        _loop_sample_mid_sigma(fs, mesh_s.sigma, zs, lons, lats, nearest, alive, mcode,
                               mesh_s.depth, eta, 0.5, *grid_s, out)
        return out

    assert_bitwise(_run_at_threads(n_threads, run_s), ref_s,
                   f"star sigma {method} t={n_threads}")


# ---------------------------------------------------------------------------
# 2. Parallel loops: _loop_sample_2d, _loop_sample_mid_3d, _loop_sample_mid_sigma
# ---------------------------------------------------------------------------

def test_sampling_loops_are_numba_parallel():
    if not HAS_NUMBA:
        pytest.skip("numba not installed")
    from kelp.numerics.sampling import (
        _loop_sample_2d_jit,
        _loop_sample_mid_3d_jit,
        _loop_sample_mid_sigma_jit,
    )
    for fn in (_loop_sample_2d_jit, _loop_sample_mid_3d_jit, _loop_sample_mid_sigma_jit):
        assert fn.targetoptions.get("parallel") is True, fn.__name__


@pytest.mark.parametrize("kind", ["tri", "quad"])
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("n_threads", THREAD_COUNTS)
def test_loop_sample_2d_matches_reference_bitwise(kind, method, n_threads):
    from kelp.numerics.sampling import _loop_sample_2d

    mesh = _make_mesh(kind, lon0=178.0)  # crosses antimeridian
    lons, lats, _zs, nearest, alive = _make_particles(mesh, 260, seed=41)
    vals = _make_field((mesh.n_nodes,), seed=51, nan_frac=0.15)
    mcode = _METHOD_CODES[method]

    ref = np.empty(lons.size, dtype=np.float64)
    _ref_loop_sample_2d(
        vals, lons, lats, nearest, alive, mcode,
        mesh.nodes_lon, mesh.nodes_lat,
        mesh.elem_nodes, mesh.node_to_elems, mesh.node_to_elems_count, ref,
    )

    def run():
        out = np.empty(lons.size, dtype=np.float64)
        _loop_sample_2d(
            vals, lons, lats, nearest, alive, mcode,
            mesh.nodes_lon, mesh.nodes_lat,
            mesh.elem_nodes, mesh.node_to_elems, mesh.node_to_elems_count, out,
        )
        return out

    got = _run_at_threads(n_threads, run)
    assert_bitwise(got, ref, f"2d {kind} {method} t={n_threads}")


@pytest.mark.parametrize("kind", ["tri", "quad"])
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("n_threads", THREAD_COUNTS)
def test_loop_sample_mid_3d_matches_reference_bitwise(kind, method, n_threads):
    from kelp.numerics.sampling import _loop_sample_mid_3d

    mesh = _make_mesh(kind, vertical="zlevel", lon0=178.0)
    lons, lats, zs, nearest, alive = _make_particles(mesh, 260, seed=42)
    z_levels = mesh.z_levels
    z_mids = 0.5 * (z_levels[:-1] + z_levels[1:])
    field = _make_field((z_mids.size, mesh.n_nodes), seed=52, nan_frac=0.15)
    mcode = _METHOD_CODES[method]

    ref = np.empty(lons.size, dtype=np.float64)
    _ref_loop_sample_mid_3d(
        field, z_mids, zs, lons, lats, nearest, alive, mcode,
        mesh.depth, mesh.nodes_lon, mesh.nodes_lat,
        mesh.elem_nodes, mesh.node_to_elems, mesh.node_to_elems_count, ref,
    )

    def run():
        out = np.empty(lons.size, dtype=np.float64)
        _loop_sample_mid_3d(
            field, z_mids, zs, lons, lats, nearest, alive, mcode,
            mesh.depth, mesh.nodes_lon, mesh.nodes_lat,
            mesh.elem_nodes, mesh.node_to_elems, mesh.node_to_elems_count, out,
        )
        return out

    got = _run_at_threads(n_threads, run)
    assert_bitwise(got, ref, f"mid3d {kind} {method} t={n_threads}")


@pytest.mark.parametrize("kind", ["tri", "quad"])
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("n_threads", THREAD_COUNTS)
def test_loop_sample_mid_sigma_matches_reference_bitwise(kind, method, n_threads):
    from kelp.numerics.sampling import _loop_sample_mid_sigma

    mesh = _make_mesh(kind, vertical="sigma", seed=19)
    lons, lats, zs, nearest, alive = _make_particles(mesh, 260, seed=43)
    K1 = mesh.sigma.size - 1
    field = _make_field((K1, mesh.n_nodes), seed=53, nan_frac=0.15)
    eta = np.random.default_rng(63).uniform(-0.8, 0.8, size=mesh.n_nodes)
    Dmin = 0.5
    mcode = _METHOD_CODES[method]

    ref = np.empty(lons.size, dtype=np.float64)
    _ref_loop_sample_mid_sigma(
        field, mesh.sigma, zs, lons, lats, nearest, alive, mcode,
        mesh.depth, eta, Dmin, mesh.nodes_lon, mesh.nodes_lat,
        mesh.elem_nodes, mesh.node_to_elems, mesh.node_to_elems_count, ref,
    )

    def run():
        out = np.empty(lons.size, dtype=np.float64)
        _loop_sample_mid_sigma(
            field, mesh.sigma, zs, lons, lats, nearest, alive, mcode,
            mesh.depth, eta, Dmin, mesh.nodes_lon, mesh.nodes_lat,
            mesh.elem_nodes, mesh.node_to_elems, mesh.node_to_elems_count, out,
        )
        return out

    got = _run_at_threads(n_threads, run)
    assert_bitwise(got, ref, f"sigma {kind} {method} t={n_threads}")


# ---------------------------------------------------------------------------
# 3. Fused bracketed entry: sample_scalars_bracketed
# ---------------------------------------------------------------------------

def _ref_sample_one_old(values, mesh, lons, lats, zs, nearest, alive, eta, method, Dmin=0.5):
    """Reference single-snapshot sampling using the copied original loops."""
    mcode = _METHOD_CODES[method]
    out = np.empty(lons.size, dtype=np.float64)
    if values.ndim == 1:
        _ref_loop_sample_2d(
            values, lons, lats, nearest, alive, mcode,
            mesh.nodes_lon, mesh.nodes_lat,
            mesh.elem_nodes, mesh.node_to_elems, mesh.node_to_elems_count, out,
        )
        return out
    if mesh.vertical_coord == "sigma":
        _ref_loop_sample_mid_sigma(
            values, mesh.sigma, zs, lons, lats, nearest, alive, mcode,
            mesh.depth, eta, Dmin, mesh.nodes_lon, mesh.nodes_lat,
            mesh.elem_nodes, mesh.node_to_elems, mesh.node_to_elems_count, out,
        )
        return out
    z_levels = mesh.z_levels
    z_mids = 0.5 * (z_levels[:-1] + z_levels[1:])
    _ref_loop_sample_mid_3d(
        values, z_mids, zs, lons, lats, nearest, alive, mcode,
        mesh.depth, mesh.nodes_lon, mesh.nodes_lat,
        mesh.elem_nodes, mesh.node_to_elems, mesh.node_to_elems_count, out,
    )
    return out


@pytest.mark.parametrize("kind", ["tri", "quad"])
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("alpha", [0.0, 1.0, 1e-13, 1.0 - 1e-13, 0.25, 1.0 / 3.0, 0.7])
@pytest.mark.parametrize("n_threads", THREAD_COUNTS)
def test_sample_scalars_bracketed_mid3d_matches_old_blend_bitwise(kind, method, alpha, n_threads):
    from kelp.numerics.sampling import sample_scalars_bracketed

    mesh = _make_mesh(kind, vertical="zlevel", lon0=178.0)
    lons, lats, zs, nearest, alive = _make_particles(mesh, 200, seed=71)
    K1 = mesh.z_levels.size - 1
    s0_a = _make_field((K1, mesh.n_nodes), seed=81, nan_frac=0.12)
    s0_b = _make_field((K1, mesh.n_nodes), seed=82, nan_frac=0.12)
    s1_a = _make_field((K1, mesh.n_nodes), seed=83, nan_frac=0.05)
    s1_b = _make_field((K1, mesh.n_nodes), seed=84, nan_frac=0.05)

    refs = []
    for fa, fb in ((s0_a, s0_b), (s1_a, s1_b)):
        xa = _ref_sample_one_old(fa, mesh, lons, lats, zs, nearest, alive, None, method)
        xb = _ref_sample_one_old(fb, mesh, lons, lats, zs, nearest, alive, None, method)
        refs.append(_ref_blend(xa, xb, alpha))

    got = _run_at_threads(
        n_threads,
        lambda: sample_scalars_bracketed(
            (s0_a, s1_a), (s0_b, s1_b), alpha, mesh, lons, lats, zs,
            nearest=nearest, alive=alive, method=method,
        ),
    )
    assert len(got) == 2
    for k in range(2):
        assert_bitwise(got[k], refs[k], f"fused3d s={k} {kind} {method} a={alpha} t={n_threads}")


@pytest.mark.parametrize("kind", ["tri", "quad"])
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("alpha", [0.0, 0.37, 1.0])
def test_sample_scalars_bracketed_2d_and_mixed_bitwise(kind, method, alpha):
    from kelp.numerics.sampling import sample_scalars_bracketed

    mesh = _make_mesh(kind, vertical="zlevel")
    lons, lats, zs, nearest, alive = _make_particles(mesh, 180, seed=72)
    K1 = mesh.z_levels.size - 1
    f2_a = _make_field((mesh.n_nodes,), seed=91, nan_frac=0.10)
    f2_b = _make_field((mesh.n_nodes,), seed=92, nan_frac=0.10)
    f3_a = _make_field((K1, mesh.n_nodes), seed=93, nan_frac=0.10)
    f3_b = _make_field((K1, mesh.n_nodes), seed=94, nan_frac=0.10)

    refs = []
    for fa, fb in ((f2_a, f2_b), (f3_a, f3_b)):
        xa = _ref_sample_one_old(fa, mesh, lons, lats, zs, nearest, alive, None, method)
        xb = _ref_sample_one_old(fb, mesh, lons, lats, zs, nearest, alive, None, method)
        refs.append(_ref_blend(xa, xb, alpha))

    got = sample_scalars_bracketed(
        (f2_a, f3_a), (f2_b, f3_b), alpha, mesh, lons, lats, zs,
        nearest=nearest, alive=alive, method=method,
    )
    assert len(got) == 2
    for k in range(2):
        assert_bitwise(got[k], refs[k], f"mixed s={k} {kind} {method} a={alpha}")


@pytest.mark.parametrize("method", METHODS)
def test_sample_scalars_bracketed_sigma_bitwise(method):
    from kelp.numerics.sampling import sample_scalars_bracketed

    mesh = _make_mesh("tri", vertical="sigma", seed=29)
    lons, lats, zs, nearest, alive = _make_particles(mesh, 150, seed=73)
    K1 = mesh.sigma.size - 1
    fa = _make_field((K1, mesh.n_nodes), seed=95, nan_frac=0.1)
    fb = _make_field((K1, mesh.n_nodes), seed=96, nan_frac=0.1)
    rng = np.random.default_rng(97)
    eta_a = rng.uniform(-0.5, 0.5, size=mesh.n_nodes)
    eta_b = rng.uniform(-0.5, 0.5, size=mesh.n_nodes)
    alpha = 0.42

    xa = _ref_sample_one_old(fa, mesh, lons, lats, zs, nearest, alive, eta_a, method)
    xb = _ref_sample_one_old(fb, mesh, lons, lats, zs, nearest, alive, eta_b, method)
    ref = _ref_blend(xa, xb, alpha)

    (got,) = sample_scalars_bracketed(
        (fa,), (fb,), alpha, mesh, lons, lats, zs,
        nearest=nearest, alive=alive, eta_a=eta_a, eta_b=eta_b, method=method,
    )
    assert_bitwise(got, ref, f"sigma bracketed {method}")


@pytest.mark.parametrize("method", METHODS)
def test_sample_scalars_bracketed_blend_operand_order_bitwise(method):
    """Pin the exact IEEE operand order ``(1.0 - alpha) * xa + alpha * xb``.

    Distinct quiet-NaN payloads in snapshots ``a`` and ``b`` make addend
    order observable at the bit level: ``(1 - alpha) * a + alpha * b``
    preserves ``a``'s NaN payload, whereas ``alpha * b + (1 - alpha) * a``
    returns ``b``'s payload.
    """
    from kelp.numerics.sampling import sample_scalars_bracketed

    mesh = _make_mesh("tri", vertical="zlevel")
    lons, lats, zs, nearest, alive = _make_particles(mesh, 16, seed=77)
    K1 = mesh.z_levels.size - 1

    nan_a = np.frombuffer(bytes.fromhex("010000000000f87f"), dtype=np.float64)[0]
    nan_b = np.frombuffer(bytes.fromhex("020000000000f87f"), dtype=np.float64)[0]
    # 3-D and 2-D fields carrying distinct NaN payloads at all nodes so fallback
    # returns the exact payload from each snapshot (16 particles keeps NumPy's
    # AVX path in one uniform operand order).
    f3_a = np.full((K1, mesh.n_nodes), nan_a, dtype=np.float64)
    f3_b = np.full((K1, mesh.n_nodes), nan_b, dtype=np.float64)
    f2_a = np.full((mesh.n_nodes,), nan_a, dtype=np.float64)
    f2_b = np.full((mesh.n_nodes,), nan_b, dtype=np.float64)
    alpha = 0.3

    for fa, fb, label in ((f3_a, f3_b, "3d"), (f2_a, f2_b, "2d")):
        xa = _ref_sample_one_old(fa, mesh, lons, lats, zs, nearest, alive, None, method)
        xb = _ref_sample_one_old(fb, mesh, lons, lats, zs, nearest, alive, None, method)
        ref = _ref_blend(xa, xb, alpha)
        (got,) = sample_scalars_bracketed(
            (fa,), (fb,), alpha, mesh, lons, lats, zs if label == "3d" else None,
            nearest=nearest, alive=alive, method=method,
        )
        assert_bitwise(got, ref, f"blend order {label} {method}")


def test_sample_scalars_bracketed_single_snapshot_and_same_object():
    """fields_b=None and fields_b is fields_a skip the blend without touching
    a second snapshot."""
    from kelp.numerics.sampling import sample_scalars_bracketed

    mesh = _make_mesh("quad", vertical="zlevel")
    lons, lats, zs, nearest, alive = _make_particles(mesh, 100, seed=78)
    K1 = mesh.z_levels.size - 1
    fa = _make_field((K1, mesh.n_nodes), seed=88, nan_frac=0.05)
    ref = _ref_sample_one_old(fa, mesh, lons, lats, zs, nearest, alive, None, "leastsq")

    (got_none,) = sample_scalars_bracketed(
        (fa,), None, 0.35, mesh, lons, lats, zs,
        nearest=nearest, alive=alive, method="leastsq",
    )
    (got_same,) = sample_scalars_bracketed(
        (fa,), (fa,), 0.35, mesh, lons, lats, zs,
        nearest=nearest, alive=alive, method="leastsq",
    )
    assert_bitwise(got_none, ref, "fields_b=None")
    assert_bitwise(got_same, ref, "fields_b is fields_a")


@pytest.mark.parametrize("method", METHODS)
def test_sample_scalars_bracketed_sigma_same_array_distinct_eta_blends(method):
    """On a sigma mesh the column height depends on eta: the same (K-1, N)
    array with eta_a != eta_b is two different samples, so the result is the
    blend of two ``sample_field`` calls, not a single snapshot."""
    from kelp.numerics.sampling import (
        sample_field,
        sample_scalars_bracketed,
        sample_scalars_bracketed_compact,
    )

    mesh = _make_mesh("tri", vertical="sigma")
    lons, lats, zs, nearest, alive = _make_particles(mesh, 120, seed=45)
    K1 = mesh.sigma.size - 1
    fa = np.random.default_rng(4).uniform(0.0, 20.0, size=(K1, mesh.n_nodes))
    eta_a = np.full(mesh.n_nodes, -5.0)
    eta_b = np.full(mesh.n_nodes, +5.0)
    alpha = 0.5

    xa = sample_field(fa, mesh, lons, lats, zs=zs, nearest=nearest, alive=alive,
                      eta=eta_a, method=method)
    xb = sample_field(fa, mesh, lons, lats, zs=zs, nearest=nearest, alive=alive,
                      eta=eta_b, method=method)
    ref = _ref_blend(xa, xb, alpha)
    # The two etas really give different samples (the case is not vacuous)
    assert not np.array_equal(xa, xb, equal_nan=True)

    (got,) = sample_scalars_bracketed(
        (fa,), (fa,), alpha, mesh, lons, lats, zs,
        nearest=nearest, alive=alive, eta_a=eta_a, eta_b=eta_b, method=method,
    )
    assert_bitwise(got, ref, f"sigma same array, distinct eta {method}")

    idx = np.flatnonzero(alive).astype(np.int64)
    (got_c,) = sample_scalars_bracketed_compact(
        (fa,), (fa,), alpha, mesh, lons, lats, idx, zs,
        nearest=nearest, eta_a=eta_a, eta_b=eta_b, method=method,
    )
    assert_bitwise(got_c, ref[idx], f"compact sigma same array, distinct eta {method}")

    # The same array AND the same eta object stay a single snapshot
    (got_one,) = sample_scalars_bracketed(
        (fa,), (fa,), alpha, mesh, lons, lats, zs,
        nearest=nearest, alive=alive, eta_a=eta_a, eta_b=eta_a, method=method,
    )
    assert_bitwise(got_one, xa, f"sigma same array, same eta {method}")


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("alpha", [0.0, 0.33, 1.0])
@pytest.mark.parametrize("n_threads", THREAD_COUNTS)
def test_sample_scalars_bracketed_zlevel_interface_scalar_bitwise(method, alpha, n_threads):
    """A z-level interface (K, N) scalar, alone and next to a mid-layer one,
    equals the blend of two single-snapshot ``sample_field`` calls."""
    from kelp.numerics.sampling import sample_field, sample_scalars_bracketed

    mesh = _make_mesh("tri", vertical="zlevel", lon0=178.0)
    lons, lats, zs, nearest, alive = _make_particles(mesh, 120, seed=44)
    K = mesh.z_levels.size
    fa_if = _make_field((K, mesh.n_nodes), seed=111, nan_frac=0.08)
    fb_if = _make_field((K, mesh.n_nodes), seed=112, nan_frac=0.08)
    fa_mid = _make_field((K - 1, mesh.n_nodes), seed=113, nan_frac=0.08)
    fb_mid = _make_field((K - 1, mesh.n_nodes), seed=114, nan_frac=0.08)

    def ref_of(fa, fb):
        xa = sample_field(fa, mesh, lons, lats, zs=zs, nearest=nearest, alive=alive,
                          method=method)
        xb = sample_field(fb, mesh, lons, lats, zs=zs, nearest=nearest, alive=alive,
                          method=method)
        return _ref_blend(xa, xb, alpha)

    ref_if = ref_of(fa_if, fb_if)
    ref_mid = _ref_sample_one_old(fa_mid, mesh, lons, lats, zs, nearest, alive, None, method)
    ref_mid = _ref_blend(
        ref_mid,
        _ref_sample_one_old(fb_mid, mesh, lons, lats, zs, nearest, alive, None, method),
        alpha,
    )

    (got_if,) = _run_at_threads(
        n_threads,
        lambda: sample_scalars_bracketed(
            (fa_if,), (fb_if,), alpha, mesh, lons, lats, zs,
            nearest=nearest, alive=alive, method=method,
        ),
    )
    assert_bitwise(got_if, ref_if, f"z interface {method} a={alpha} t={n_threads}")

    got_if2, got_mid = _run_at_threads(
        n_threads,
        lambda: sample_scalars_bracketed(
            (fa_if, fa_mid), (fb_if, fb_mid), alpha, mesh, lons, lats, zs,
            nearest=nearest, alive=alive, method=method,
        ),
    )
    assert_bitwise(got_if2, ref_if, f"z interface mixed {method} a={alpha} t={n_threads}")
    assert_bitwise(got_mid, ref_mid, f"z mid mixed {method} a={alpha} t={n_threads}")


# ---------------------------------------------------------------------------
# 4. Compact variant over an index array: sample_scalars_bracketed_compact
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["tri", "quad"])
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("n_threads", THREAD_COUNTS)
def test_sample_scalars_bracketed_compact_matches_full_restricted(kind, method, n_threads):
    from kelp.numerics.sampling import (
        sample_scalars_bracketed,
        sample_scalars_bracketed_compact,
    )

    mesh = _make_mesh(kind, vertical="zlevel", lon0=178.0)
    lons, lats, zs, nearest, _alive = _make_particles(mesh, 240, seed=79)
    K1 = mesh.z_levels.size - 1
    s0_a = _make_field((K1, mesh.n_nodes), seed=101, nan_frac=0.12)
    s0_b = _make_field((K1, mesh.n_nodes), seed=102, nan_frac=0.12)
    s1_a = _make_field((mesh.n_nodes,), seed=103, nan_frac=0.12)
    s1_b = _make_field((mesh.n_nodes,), seed=104, nan_frac=0.12)
    alpha = 0.37

    full = sample_scalars_bracketed(
        (s0_a, s1_a), (s0_b, s1_b), alpha, mesh, lons, lats, zs,
        nearest=nearest, method=method,
    )

    rng = np.random.default_rng(105)
    index_sets = [
        np.empty(0, dtype=np.int64),
        np.array([7], dtype=np.int64),  # nearest[7] == -1
        np.array([0], dtype=np.int64),
        np.sort(rng.choice(lons.size, size=48, replace=False)).astype(np.int64),
        rng.permutation(lons.size)[:55].astype(np.int64),  # unsorted
        np.arange(lons.size, dtype=np.int64),
    ]

    for idx in index_sets:
        got = _run_at_threads(
            n_threads,
            lambda idx=idx: sample_scalars_bracketed_compact(
                (s0_a, s1_a), (s0_b, s1_b), alpha, mesh, lons, lats, idx, zs,
                nearest=nearest, method=method,
            ),
        )
        assert len(got) == 2
        for k in range(2):
            assert got[k].shape == (idx.size,)
            assert_bitwise(
                got[k], full[k][idx],
                f"compact s={k} M={idx.size} {kind} {method} t={n_threads}",
            )


# ---------------------------------------------------------------------------
# 5. EndpointSampler scalar path (fused vs dump / single-snapshot reference)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("alpha", [0.0, 0.35, 1.0])
def test_endpoint_sampler_scalars_fused_matches_dump_path_bitwise(dim, method, alpha):
    from kelp.statistics.base import Bracket, StepFields
    from kelp.statistics.sampler import EndpointSampler
    from tests import _stats_synth as synth

    case = (synth.case_2d(scalars=True, node_velocity=True)
            if dim == 2 else synth.case_3d(scalars=True, node_velocity=True))
    mode = dataclasses.replace(case.mode, sample_vars=["thetao", "so"])
    num = NumericsConfig(
        dt=float(synth.FILE_DT / 4.0), integrator="euler", temporal_interp=True,
        uv_interp="barycentric", w_interp="barycentric", sample_interp=method,
    )
    a = case.reader.read_velocities(case.ds, 1, case.mesh, mode, sample_vars=["thetao", "so"])
    b = case.reader.read_velocities(case.ds, 2, case.mesh, mode, sample_vars=["thetao", "so"])

    lon = np.array([4.7, 5.1, 5.3, 4.9, 5.05, 4.85, 5.0, 4.75])
    lat = np.array([4.8, 5.2, 4.95, 5.05, 4.9, 5.15, 5.0, 5.1])
    z = np.array([12.0, 30.0, 47.0, 20.0, 60.0, 8.0, 0.0, 120.0]) if dim == 3 else None
    st = make_state(lon, lat, z)
    mask = np.array([True, False, True, True, False, True, True, True])
    br = Bracket(a, b, float(alpha))
    fields = StepFields(br, br, case.mesh, num)

    dump = []
    s_ref = EndpointSampler(mesh=case.mesh, mode=mode, numerics=num,
                            three_d=(dim == 3), dump=dump, variables=("thetao", "so"))
    s_fused = EndpointSampler(mesh=case.mesh, mode=mode, numerics=num,
                              three_d=(dim == 3), dump=None, variables=("thetao", "so"))
    s_ref.bind(0, st, st, fields)
    s_fused.bind(0, st, st, fields)

    for q in ("thetao", "so"):
        ref_q = s_ref.sample(q, "end", mask)
        got_q = s_fused.sample(q, "end", mask)
        assert_bitwise(got_q, ref_q, f"sampler.sample {q} dim={dim} {method} a={alpha}")

    got_many = s_fused.sample_scalars(("thetao", "so"), "end", mask)
    assert len(got_many) == 2
    assert_bitwise(got_many[0], s_ref.sample("thetao", "end", mask), "sample_scalars[0]")
    assert_bitwise(got_many[1], s_ref.sample("so", "end", mask), "sample_scalars[1]")


# ---------------------------------------------------------------------------
# 6. Parallel column forward-fill: healpix._ffill_columns
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n_threads", THREAD_COUNTS)
@pytest.mark.parametrize("order", ["C", "F"])
def test_ffill_columns_matches_reference_bitwise(n_threads, order):
    from kelp.readers.healpix import _ffill_columns

    rng = np.random.default_rng(202)
    arr = rng.uniform(-10.0, 40.0, size=(24, 513)).astype(np.float64)
    # Leading surface NaNs, interior NaN gaps, bottom NaNs, all-NaN columns,
    # all-finite columns, and +/-inf values
    arr[rng.random(arr.shape) < 0.35] = np.nan
    arr[:, 0] = np.nan                  # all-NaN column
    arr[:, 1] = np.arange(24.0)         # all-finite column
    arr[0:3, 2] = np.nan                # leading NaNs then finite then bottom NaNs
    arr[3, 2] = 12.5
    arr[4:, 2] = np.nan
    arr[0, 3] = np.inf                  # leading inf -> NaN
    arr[1, 3] = 7.25
    arr[2, 3] = -np.inf                 # interior -inf -> filled from 7.25
    arr[3:, 3] = np.nan

    inp = np.array(arr, order=order, copy=True)
    inp_orig = inp.copy()
    ref = _ref_ffill_columns(inp)

    got = _run_at_threads(n_threads, lambda: _ffill_columns(inp))
    assert got.flags.c_contiguous
    assert_bitwise(got, ref, f"ffill order={order} t={n_threads}")
    # Default call does not mutate caller's array
    assert_bitwise(inp, inp_orig, "ffill input untouched")

    # In-place mode on C-contiguous copy gives identical bits and reuses buffer
    inp_c = np.ascontiguousarray(arr).copy()
    got_ip = _run_at_threads(n_threads, lambda: _ffill_columns(inp_c, inplace=True))
    assert got_ip is inp_c
    assert got_ip.flags.c_contiguous
    assert_bitwise(got_ip, ref, f"ffill inplace t={n_threads}")


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shape", [(0, 10), (6, 0), (1, 17), (12, 33)])
@pytest.mark.parametrize("order", ["C", "F"])
def test_ffill_columns_float32_and_empty_bitwise(dtype, shape, order):
    """float32 keeps its dtype and bits; empty (0, N) and (K, 0) arrays pass
    through; both modes match the original helper."""
    from kelp.readers.healpix import _ffill_columns

    rng = np.random.default_rng(203)
    arr = rng.uniform(-5.0, 5.0, size=shape).astype(dtype)
    if arr.size:
        arr[rng.random(shape) < 0.35] = np.nan
        if shape[0] >= 2 and shape[1] >= 4:
            arr[:, 0] = np.nan
            arr[0, 1] = -0.0
            arr[1:, 1] = np.nan
            arr[0, 2] = np.inf
            arr[1:, 2] = np.nan
            arr[0, 3] = 1.5
            arr[1, 3] = -np.inf
    inp = np.array(arr, order=order, copy=True)
    inp_orig = inp.copy()
    ref = _ref_ffill_columns(inp)
    assert ref.dtype == dtype

    got = _ffill_columns(inp)
    assert got.dtype == dtype
    assert got.shape == shape
    assert got.flags.c_contiguous
    assert_bitwise(got, ref, f"ffill {np.dtype(dtype).name} {shape} {order}")
    assert_bitwise(inp, inp_orig, "ffill input untouched")

    inp_ip = np.array(arr, order=order, copy=True)
    got_ip = _ffill_columns(inp_ip, inplace=True)
    assert got_ip.dtype == dtype
    assert got_ip.flags.c_contiguous
    assert_bitwise(got_ip, ref, f"ffill inplace {np.dtype(dtype).name} {shape} {order}")
    if inp_ip.flags.c_contiguous:
        assert got_ip is inp_ip


# ---------------------------------------------------------------------------
# 7. Record-step sampling guard (statistics.variables without mode.sample_vars)
# ---------------------------------------------------------------------------

def test_record_sampler_skipped_when_only_statistics_variables_set(tmp_path, monkeypatch):
    """A run with ``statistics.variables`` and no trajectory ``sample_vars``
    must not invoke ``_sample_record_fields``, and its trajectory output must
    be byte-identical to a run without ``statistics.variables``."""
    import kelp.tracking as tracking
    from kelp.tracking import run_single_realization
    from tests import _stats_synth as synth

    case = synth.case_3d(scalars=True, node_velocity=True)
    num = NumericsConfig(
        dt=float(synth.FILE_DT / 4.0), integrator="euler", temporal_interp=True,
        uv_interp="barycentric", w_interp="barycentric", sample_interp="leastsq",
        output_freq=2,
    )
    lon = np.array([4.7, 5.1, 5.3, 4.9, 5.05, 4.85])
    lat = np.array([4.8, 5.2, 4.95, 5.05, 4.9, 5.15])
    z = np.array([12.0, 30.0, 47.0, 20.0, 60.0, 8.0])
    init = make_state(lon, lat, z)
    n_time = int(case.ds.sizes["time"])
    n_steps = 6

    calls = {"n": 0}
    orig = tracking._sample_record_fields

    def counting(*args, **kwargs):
        calls["n"] += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(tracking, "_sample_record_fields", counting)

    # Baseline: no sample_vars at all
    rec_base = run_single_realization(
        case.mesh, case.ds, case.reader, init, case.mode, num,
        start_time_idx=0, n_steps=n_steps, n_time_total=n_time,
        temporal_interp=True, file_times=case.file_times, file_dt=case.file_dt,
        sample_vars=[], output_sample_vars=[],
    )
    assert calls["n"] == 0

    # Internal-only read set (e.g. statistics.variables) with empty output_sample_vars
    rec_stats_only = run_single_realization(
        case.mesh, case.ds, case.reader, init, case.mode, num,
        start_time_idx=0, n_steps=n_steps, n_time_total=n_time,
        temporal_interp=True, file_times=case.file_times, file_dt=case.file_dt,
        sample_vars=["thetao", "so"], output_sample_vars=[],
    )
    assert calls["n"] == 0
    assert rec_stats_only.sampled == {}
    for attr in ("lons", "lats", "zs", "statuses", "us", "vs", "ws", "times"):
        a = np.asarray(getattr(rec_base, attr))
        b = np.asarray(getattr(rec_stats_only, attr))
        assert_bitwise(b, a, f"record {attr}")

    # Partial output_sample_vars: only the kept variable is sampled at records
    sampled_names = []
    from kelp.numerics import sampling as _sampling
    orig_sf = _sampling.sample_field

    def spy_sf(values, *args, **kwargs):
        sampled_names.append(values.shape)
        return orig_sf(values, *args, **kwargs)

    monkeypatch.setattr(_sampling, "sample_field", spy_sf)
    rec_one = run_single_realization(
        case.mesh, case.ds, case.reader, init, case.mode, num,
        start_time_idx=0, n_steps=n_steps, n_time_total=n_time,
        temporal_interp=True, file_times=case.file_times, file_dt=case.file_dt,
        sample_vars=["thetao", "so"], output_sample_vars=["thetao"],
    )
    assert calls["n"] == 3  # steps 2, 4, 6
    assert list(rec_one.sampled) == ["thetao"]
    # Exactly 1 variable per record step (not 2)
    assert len(sampled_names) == 3
