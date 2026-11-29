"""Vertical velocity from continuity on HEALPix NEST pixels.

A HEALPix store often carries the layer velocities u, v and the sea-surface
height but no vertical velocity. This module rebuilds w on the interfaces of
the vertical table from continuity, one record at a time, on the full NEST
pixel grid (not on KELP's dual ``Mesh``):

- **geometry** (:func:`build_geometry`): each pixel is the spherical
  quadrilateral through its four HEALPix corners (healpy order N, W, S, E),
  its edges great-circle arcs between consecutive corners. Neighbouring
  pixels share the two corners of an edge, so the quadrilaterals tile the
  sphere exactly and the discrete Gauss theorem holds: the flux leaving one
  pixel through an edge enters its neighbour;
- **layer divergence** (:func:`layer_divergence`): the Cartesian velocity is
  reconstructed linearly at the four edge midpoints of each pixel (a
  least-squares fit over the wet 8-neighbours in the pixel's tangent plane);
  the flux through an edge is the mean of the two pixels' midpoint values
  dotted with the arc's outward unit normal, times the arc length. A dry
  pixel (NaN in u or v) passes no flux and gets divergence 0; the sum of
  ``divergence x area`` over the sphere is zero to rounding;
- **filter** (:func:`smooth_masked`, :func:`filter_passes`): passes of
  ``x_i += alpha * sum_j (x_j - x_i)`` over the wet edge neighbours j of each
  wet pixel i. The exchange is antisymmetric and the pixels have equal
  areas, so every pass keeps the sum over the mask exactly and nothing
  passes to dry pixels; n passes spread a point like a Gaussian with
  ``sigma**2 = 2 * alpha * n`` pixels**2 per axis;
- **coastal ring** (:func:`coast_ring`, :func:`fill_from_neighbours`): the
  wet pixels with a dry pixel among their 8 neighbours, refilled from the
  outside in with the mean of their already valid neighbours;
- **one record** (:func:`reconstruct_w_record`): top-down integration
  ``w(k) = F(d eta/dt) + sum_{j<k} F(div_j) h_j`` (F = the filter), positive
  UP like the stores' ``avg_wo``, the coastal ring refilled at each
  interface, and w = 0 at each column's bed interface.

The divergence and the filter accumulate in float64. The Numba kernels have
a pure-Python fallback that gives the same numbers (no reductions across
parallel iterations). Velocities are taken as Cartesian vectors tangent to
the unit sphere at the pixel centres (eastward ``u``, northward ``v``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

try:
    from numba import njit, prange
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False
    def njit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator
    def prange(*args, **kwargs):
        return range(*args)

from .core.geometry import R_EARTH_STANDARD

#: Earth radius of the reconstruction (m), the standard mean radius.
R_EARTH = R_EARTH_STANDARD
#: Weight of one filter pass (stable below 0.25 for four edge neighbours).
FILTER_ALPHA = 0.2
#: Passes of the coastal fill before a target keeps its own value.
FILL_MAX_PASS = 4


# ---------------------------------------------------------------------------
# Geometry kernels
# ---------------------------------------------------------------------------

@njit(parallel=True, cache=True)
def _match_edges(B, cand, tol2, nb_out):
    """Edge neighbour of each edge (corners e, e+1): the candidate that has
    both corners among its own four corners; -1 when none has."""
    n = B.shape[0]
    for i in prange(n):
        for e in range(4):
            a = e
            b = (e + 1) % 4
            found = -1
            for c in range(8):
                j = cand[i, c]
                if j < 0:
                    continue
                ha = False
                hb = False
                for q in range(4):
                    da = ((B[j, q, 0] - B[i, a, 0]) ** 2
                          + (B[j, q, 1] - B[i, a, 1]) ** 2
                          + (B[j, q, 2] - B[i, a, 2]) ** 2)
                    db = ((B[j, q, 0] - B[i, b, 0]) ** 2
                          + (B[j, q, 1] - B[i, b, 1]) ** 2
                          + (B[j, q, 2] - B[i, b, 2]) ** 2)
                    if da < tol2:
                        ha = True
                    if db < tol2:
                        hb = True
                if ha and hb:
                    found = j
                    break
            nb_out[i, e] = found


@njit(cache=True)
def _tri_excess(a, b, c):
    """Spherical excess of the triangle (a, b, c) of unit vectors."""
    det = (a[0] * (b[1] * c[2] - b[2] * c[1])
           - a[1] * (b[0] * c[2] - b[2] * c[0])
           + a[2] * (b[0] * c[1] - b[1] * c[0]))
    den = (1.0 + (a[0] * b[0] + a[1] * b[1] + a[2] * b[2])
           + (b[0] * c[0] + b[1] * c[1] + b[2] * c[2])
           + (c[0] * a[0] + c[1] * a[1] + c[2] * a[2]))
    return 2.0 * math.atan2(abs(det), den)


@njit(parallel=True, cache=True)
def _edge_geom(B, C, nL, area):
    """Pixel areas (two spherical triangles) and the outward arc normals
    times the arc angles."""
    n = B.shape[0]
    for i in prange(n):
        area[i] = (_tri_excess(B[i, 0], B[i, 1], B[i, 2])
                   + _tri_excess(B[i, 0], B[i, 2], B[i, 3]))
        for e in range(4):
            a = B[i, e]
            b = B[i, (e + 1) % 4]
            cx = a[1] * b[2] - a[2] * b[1]
            cy = a[2] * b[0] - a[0] * b[2]
            cz = a[0] * b[1] - a[1] * b[0]
            s = math.sqrt(cx * cx + cy * cy + cz * cz)
            ang = math.atan2(s, a[0] * b[0] + a[1] * b[1] + a[2] * b[2])
            nx = cx / s
            ny = cy / s
            nz = cz / s
            if nx * C[i, 0] + ny * C[i, 1] + nz * C[i, 2] > 0.0:
                nx = -nx
                ny = -ny
                nz = -nz
            nL[i, e, 0] = nx * ang
            nL[i, e, 1] = ny * ang
            nL[i, e, 2] = nz * ang


@njit(parallel=True, cache=True)
def _offsets(B, C, EE, EN, nb8, d8, dm):
    """Tangent-plane offsets (local east, north; unit sphere) of the 8
    neighbour centres and of the 4 edge midpoints of each pixel."""
    n = B.shape[0]
    for i in prange(n):
        for c in range(8):
            j = nb8[i, c]
            if j < 0:
                continue
            dx = C[j, 0] - C[i, 0]
            dy = C[j, 1] - C[i, 1]
            dz = C[j, 2] - C[i, 2]
            d8[i, c, 0] = dx * EE[i, 0] + dy * EE[i, 1] + dz * EE[i, 2]
            d8[i, c, 1] = dx * EN[i, 0] + dy * EN[i, 1] + dz * EN[i, 2]
        for e in range(4):
            a = B[i, e]
            b = B[i, (e + 1) % 4]
            mx = a[0] + b[0]
            my = a[1] + b[1]
            mz = a[2] + b[2]
            r = math.sqrt(mx * mx + my * my + mz * mz)
            mx = mx / r - C[i, 0]
            my = my / r - C[i, 1]
            mz = mz / r - C[i, 2]
            dm[i, e, 0] = mx * EE[i, 0] + my * EE[i, 1] + mz * EE[i, 2]
            dm[i, e, 1] = mx * EN[i, 0] + my * EN[i, 1] + mz * EN[i, 2]


# ---------------------------------------------------------------------------
# Divergence kernels
# ---------------------------------------------------------------------------

@njit(parallel=True, cache=True)
def _edge_values(u, v, EE, EN, nb8, d8, dm, Ve):
    """Cartesian velocity at the 4 edge midpoints from a linear least-squares
    fit of each Cartesian component over the wet neighbours (constant when
    fewer than 3 wet neighbours or a degenerate fit). Dry pixel: NaN."""
    n = u.shape[0]
    for i in prange(n):
        ui = u[i]
        vi = v[i]
        if not (ui == ui and vi == vi):
            for e in range(4):
                Ve[i, e, 0] = np.nan
                Ve[i, e, 1] = np.nan
                Ve[i, e, 2] = np.nan
            continue
        v0x = ui * EE[i, 0] + vi * EN[i, 0]
        v0y = ui * EE[i, 1] + vi * EN[i, 1]
        v0z = ui * EE[i, 2] + vi * EN[i, 2]
        sxx = 0.0
        sxy = 0.0
        syy = 0.0
        bx0 = 0.0
        by0 = 0.0
        bx1 = 0.0
        by1 = 0.0
        bx2 = 0.0
        by2 = 0.0
        m = 0
        for c in range(8):
            j = nb8[i, c]
            if j < 0:
                continue
            uj = u[j]
            vj = v[j]
            if not (uj == uj and vj == vj):
                continue
            dx = d8[i, c, 0]
            dy = d8[i, c, 1]
            fx = uj * EE[j, 0] + vj * EN[j, 0] - v0x
            fy = uj * EE[j, 1] + vj * EN[j, 1] - v0y
            fz = uj * EE[j, 2] + vj * EN[j, 2] - v0z
            sxx += dx * dx
            sxy += dx * dy
            syy += dy * dy
            bx0 += dx * fx
            by0 += dy * fx
            bx1 += dx * fy
            by1 += dy * fy
            bx2 += dx * fz
            by2 += dy * fz
            m += 1
        det = sxx * syy - sxy * sxy
        if m >= 3 and det > 1e-6 * (sxx + syy) * (sxx + syy):
            ax = (syy * bx0 - sxy * by0) / det
            ay = (sxx * by0 - sxy * bx0) / det
            bx = (syy * bx1 - sxy * by1) / det
            by = (sxx * by1 - sxy * bx1) / det
            cx = (syy * bx2 - sxy * by2) / det
            cy = (sxx * by2 - sxy * bx2) / det
        else:
            ax = 0.0
            ay = 0.0
            bx = 0.0
            by = 0.0
            cx = 0.0
            cy = 0.0
        for e in range(4):
            ex = dm[i, e, 0]
            ey = dm[i, e, 1]
            Ve[i, e, 0] = v0x + ax * ex + ay * ey
            Ve[i, e, 1] = v0y + bx * ex + by * ey
            Ve[i, e, 2] = v0z + cx * ex + cy * ey


@njit(parallel=True, cache=True)
def _div_from_edges(Ve, nb, nL, area, R, out):
    """Divergence (1/s) from the edge-midpoint values: flux through an edge
    between two wet pixels = mean of both pixels' values at that edge dotted
    with the outward normal times the arc angle; 0 on a dry pixel."""
    n = Ve.shape[0]
    for i in prange(n):
        if not (Ve[i, 0, 0] == Ve[i, 0, 0]):
            out[i] = 0.0
            continue
        s = 0.0
        for e in range(4):
            j = nb[i, e]
            if not (Ve[j, 0, 0] == Ve[j, 0, 0]):
                continue
            # the same edge seen from j: its index there
            ej = -1
            for q in range(4):
                if nb[j, q] == i:
                    ej = q
            s += 0.5 * ((Ve[i, e, 0] + Ve[j, ej, 0]) * nL[i, e, 0]
                        + (Ve[i, e, 1] + Ve[j, ej, 1]) * nL[i, e, 1]
                        + (Ve[i, e, 2] + Ve[j, ej, 2]) * nL[i, e, 2])
        out[i] = s / (area[i] * R)


# ---------------------------------------------------------------------------
# Filter, ring and fill kernels
# ---------------------------------------------------------------------------

@njit(parallel=True, cache=True)
def _smooth_pass(x, mask, nb, alpha, out):
    """One conservative pass over the masked pixels (edge neighbours)."""
    n = x.size
    for i in prange(n):
        if not mask[i]:
            out[i] = x[i]
            continue
        s = 0.0
        xi = x[i]
        for e in range(4):
            j = nb[i, e]
            if j >= 0 and mask[j]:
                s += x[j] - xi
        out[i] = xi + alpha * s


@njit(parallel=True, cache=True)
def _ring1(wet, nb8, out):
    """Wet pixels with a dry pixel among their 8 neighbours."""
    n = wet.shape[0]
    for i in prange(n):
        r = False
        if wet[i]:
            for c in range(8):
                j = nb8[i, c]
                if j >= 0 and not wet[j]:
                    r = True
                    break
        out[i] = r


@njit(parallel=True, cache=True)
def _fill_pass(w, target, source, nb8, out, done):
    """One fill pass: a target with source neighbours (of 8) takes their
    mean and is marked done; every other pixel keeps its value."""
    n = w.shape[0]
    for i in prange(n):
        out[i] = w[i]
        done[i] = not target[i]
        if target[i]:
            s = 0.0
            c = 0
            for q in range(8):
                j = nb8[i, q]
                if j >= 0 and source[j]:
                    x = w[j]
                    if x == x:
                        s += x
                        c += 1
            if c > 0:
                out[i] = s / c
                done[i] = True


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class HealpixGeometry:
    """Finite-volume geometry of the whole NEST grid at one nside.

    All vectors live on the unit sphere; the Earth radius enters only the
    divergence.

    Attributes
    ----------
    nside, npix : int
        HEALPix resolution and pixel count (``12 * nside**2``).
    C, EE, EN : np.ndarray, shape (npix, 3), float64
        Unit centre vector, local east and local north of each pixel.
    nb : np.ndarray, shape (npix, 4), int32
        Edge neighbour of edge e (corners e and e+1 in healpy's corner
        order N, W, S, E).
    nb8 : np.ndarray, shape (npix, 8), int32
        ``healpy.get_all_neighbours`` (-1 = missing: the pixels with seven
        neighbours).
    nL : np.ndarray, shape (npix, 4, 3), float64
        Outward unit normal of each edge arc times its arc angle.
    area : np.ndarray, shape (npix,), float64
        Pixel area on the unit sphere (sums to 4 pi).
    d8 : np.ndarray, shape (npix, 8, 2), float64
        Tangent-plane offsets (east, north) of the 8 neighbour centres.
    dm : np.ndarray, shape (npix, 4, 2), float64
        Tangent-plane offsets of the 4 edge midpoints.
    """

    nside: int
    npix: int
    C: np.ndarray
    EE: np.ndarray
    EN: np.ndarray
    nb: np.ndarray
    nb8: np.ndarray
    nL: np.ndarray
    area: np.ndarray
    d8: np.ndarray
    dm: np.ndarray


def _healpy():
    from .readers.healpix import _require_healpy
    return _require_healpy()


def _corners(nside: int, chunk: int = 2_000_000) -> np.ndarray:
    """Unit vectors of the four corners of every NEST pixel, (npix, 4, 3)."""
    hp = _healpy()
    npix = int(hp.nside2npix(nside))
    pix = np.arange(npix, dtype=np.int64)
    B = np.empty((npix, 4, 3), dtype=np.float64)
    for s in range(0, npix, chunk):
        b = hp.boundaries(nside, pix[s:s + chunk], step=1, nest=True)
        B[s:s + chunk] = np.transpose(np.asarray(b).reshape(-1, 3, 4),
                                      (0, 2, 1))
    return B


def build_geometry(nside: int, *, chunk: int = 2_000_000) -> HealpixGeometry:
    """Build the finite-volume geometry of the NEST grid at ``nside``.

    Parameters
    ----------
    nside : int
        HEALPix resolution (a power of two).
    chunk : int, optional
        Pixels per call of ``healpy.boundaries`` (bounds the temporary
        memory at large nside).

    Returns
    -------
    HealpixGeometry
        Centres, local bases, edge and 8-neighbour tables, arc normals,
        areas and tangent-plane offsets of every pixel.

    Raises
    ------
    RuntimeError
        If an edge has no neighbour sharing both of its corners.
    ImportError
        Without healpy.
    """
    hp = _healpy()
    nside = int(nside)
    npix = int(hp.nside2npix(nside))
    pix = np.arange(npix, dtype=np.int64)
    lon, lat = hp.pix2ang(nside, pix, nest=True, lonlat=True)
    lam = np.deg2rad(lon)
    phi = np.deg2rad(lat)
    del lon, lat
    sl, cl, sp, cp = np.sin(lam), np.cos(lam), np.sin(phi), np.cos(phi)
    del lam, phi
    C = np.stack([cp * cl, cp * sl, sp], axis=1)
    EE = np.stack([-sl, cl, np.zeros_like(sl)], axis=1)
    EN = np.stack([-sp * cl, -sp * sl, cp], axis=1)
    del sl, cl, sp, cp
    B = _corners(nside, chunk)
    cand = np.asarray(hp.get_all_neighbours(nside, pix, nest=True)).T.copy()
    nb = np.empty((npix, 4), dtype=np.int64)
    h = math.sqrt(4.0 * math.pi / npix)
    _match_edges(B, cand, (1e-6 * h) ** 2, nb)
    if (nb < 0).any():
        raise RuntimeError(
            f"HEALPix geometry at nside {nside}: {int((nb < 0).sum())} "
            "pixel edges without a neighbour sharing both corners")
    nb8 = cand.astype(np.int32)
    del cand
    nL = np.empty((npix, 4, 3), dtype=np.float64)
    area = np.empty(npix, dtype=np.float64)
    _edge_geom(B, C, nL, area)
    d8 = np.zeros((npix, 8, 2), dtype=np.float64)
    dm = np.zeros((npix, 4, 2), dtype=np.float64)
    _offsets(B, C, EE, EN, nb8, d8, dm)
    del B
    return HealpixGeometry(nside=nside, npix=npix, C=C, EE=EE, EN=EN,
                           nb=nb.astype(np.int32), nb8=nb8, nL=nL, area=area,
                           d8=d8, dm=dm)


def pixel_km(nside: int, radius: float = R_EARTH) -> float:
    """Pixel size in km: the square root of the pixel area.

    Parameters
    ----------
    nside : int
        HEALPix resolution.
    radius : float, optional
        Sphere radius in m (default :data:`R_EARTH`).

    Returns
    -------
    float
        ``sqrt(4 pi / npix) * radius / 1000`` (6.37 km at nside 1024).
    """
    npix = 12 * int(nside) * int(nside)
    return math.sqrt(4.0 * math.pi / npix) * float(radius) / 1000.0


# ---------------------------------------------------------------------------
# Divergence
# ---------------------------------------------------------------------------

def layer_divergence(u: np.ndarray, v: np.ndarray, geom: HealpixGeometry, *,
                     radius: float = R_EARTH,
                     out: Optional[np.ndarray] = None,
                     work: Optional[np.ndarray] = None) -> np.ndarray:
    """Horizontal divergence of one layer, in 1/s.

    Linear reconstruction of the Cartesian velocity to the edge midpoints
    (least squares over the wet 8-neighbours), flux through each edge
    between two wet pixels from the mean of both sides. Exactly
    conservative: ``sum(div * area)`` over the sphere vanishes to rounding.

    Parameters
    ----------
    u, v : np.ndarray, shape (npix,)
        Eastward and northward velocity (m/s, any float dtype; computed in
        float64). NaN in either = dry pixel.
    geom : HealpixGeometry
        Geometry of the grid.
    radius : float, optional
        Earth radius in m.
    out : np.ndarray, shape (npix,), float64, optional
        Result array (written and returned).
    work : np.ndarray, shape (npix, 4, 3), float64, optional
        Scratch for the edge-midpoint values.

    Returns
    -------
    np.ndarray, shape (npix,), float64
        Divergence; 0 on dry pixels.
    """
    n = geom.npix
    u = np.ascontiguousarray(u, dtype=np.float64)
    v = np.ascontiguousarray(v, dtype=np.float64)
    if u.shape != (n,) or v.shape != (n,):
        raise ValueError(
            f"layer_divergence: u and v must have shape ({n},), got "
            f"{u.shape} and {v.shape}")
    if out is None:
        out = np.empty(n, dtype=np.float64)
    elif out.shape != (n,) or out.dtype != np.float64:
        raise ValueError(f"layer_divergence: out must be float64 ({n},)")
    if work is None:
        work = np.empty((n, 4, 3), dtype=np.float64)
    elif work.shape != (n, 4, 3) or work.dtype != np.float64:
        raise ValueError(
            f"layer_divergence: work must be float64 ({n}, 4, 3)")
    _edge_values(u, v, geom.EE, geom.EN, geom.nb8, geom.d8, geom.dm, work)
    _div_from_edges(work, geom.nb, geom.nL, geom.area, float(radius), out)
    return out


# ---------------------------------------------------------------------------
# Filter
# ---------------------------------------------------------------------------

def filter_passes(sigma_px: float,
                  alpha: float = FILTER_ALPHA) -> Tuple[int, float]:
    """Number of filter passes for a Gaussian width, and the width they give.

    Parameters
    ----------
    sigma_px : float
        Wanted Gaussian width in pixels (positive, finite).
    alpha : float, optional
        Weight of one pass (positive).

    Returns
    -------
    n : int
        ``round(sigma_px**2 / (2 alpha))``.
    sigma : float
        The width the n passes give, ``sqrt(2 alpha n)`` pixels.

    Raises
    ------
    ValueError
        For a boolean, non-finite or non-positive width, a non-positive
        ``alpha``, or a width that rounds to 0 passes (``sigma_px <=
        sqrt(alpha)``).
    """
    if (isinstance(alpha, (bool, np.bool_))
            or not np.isfinite(alpha) or alpha <= 0):
        raise ValueError(
            f"filter alpha must be a positive number, got {alpha!r}")
    if (isinstance(sigma_px, (bool, np.bool_))
            or not np.isfinite(sigma_px) or sigma_px <= 0):
        raise ValueError(
            "filter width must be a positive finite number of pixels, got "
            f"{sigma_px!r}")
    alpha = float(alpha)
    n = int(round(float(sigma_px) ** 2 / (2.0 * alpha)))
    if n == 0:
        raise ValueError(
            f"filter width {float(sigma_px):.3g} px is below the minimum: "
            f"widths <= sqrt(alpha) = {math.sqrt(alpha):.3f} px round to 0 "
            f"passes; one pass gives sqrt(2 alpha) = "
            f"{math.sqrt(2.0 * alpha):.3f} px")
    return n, float(math.sqrt(2.0 * alpha * n))


def smooth_masked(x: np.ndarray, mask: np.ndarray, geom: HealpixGeometry,
                  n_passes: int, alpha: float = FILTER_ALPHA) -> np.ndarray:
    """Conservative smoothing of ``x`` over the masked pixels.

    Each pass adds ``alpha * sum_j (x_j - x_i)`` over the masked edge
    neighbours j of each masked pixel i: the sum over the mask is kept
    exactly, constants are kept, nothing passes to or across unmasked
    pixels.

    Parameters
    ----------
    x : np.ndarray, shape (npix,)
        Field; must be finite on ``mask`` (values elsewhere are ignored).
    mask : np.ndarray of bool, shape (npix,)
        Pixels that take part (wet pixels of the layer).
    geom : HealpixGeometry
        Geometry of the grid.
    n_passes : int
        Number of passes (0 = no smoothing), see :func:`filter_passes`.
    alpha : float, optional
        Weight of one pass.

    Returns
    -------
    np.ndarray, shape (npix,), float64
        The smoothed field on ``mask``, NaN elsewhere.

    Raises
    ------
    ValueError
        If ``x`` is not finite on ``mask``, or ``n_passes`` is not a
        non-negative integer.
    """
    if (isinstance(n_passes, (bool, np.bool_))
            or not isinstance(n_passes, (int, np.integer)) or n_passes < 0):
        raise ValueError(
            f"n_passes must be a non-negative integer, got {n_passes!r}")
    n = geom.npix
    mask = np.ascontiguousarray(mask, dtype=np.bool_)
    x = np.asarray(x, dtype=np.float64)
    if x.shape != (n,) or mask.shape != (n,):
        raise ValueError(
            f"smooth_masked: x and mask must have shape ({n},), got "
            f"{x.shape} and {mask.shape}")
    a = np.where(mask, x, 0.0)
    if not np.isfinite(a).all():
        raise ValueError("smooth_masked: x is not finite on the mask")
    if n_passes == 0:
        return np.where(mask, a, np.nan)
    b = np.empty_like(a)
    alpha = float(alpha)
    for _ in range(int(n_passes)):
        _smooth_pass(a, mask, geom.nb, alpha, b)
        a, b = b, a
    return np.where(mask, a, np.nan)


# ---------------------------------------------------------------------------
# Coastal ring and fill
# ---------------------------------------------------------------------------

def coast_ring(wet: np.ndarray, geom: HealpixGeometry) -> np.ndarray:
    """Coastal ring 1: wet pixels with a dry pixel among their 8 neighbours.

    Parameters
    ----------
    wet : np.ndarray of bool, shape (npix,)
        Wet pixels of one layer.
    geom : HealpixGeometry
        Geometry of the grid.

    Returns
    -------
    np.ndarray of bool, shape (npix,)
    """
    wet = np.ascontiguousarray(wet, dtype=np.bool_)
    if wet.shape != (geom.npix,):
        raise ValueError(f"coast_ring: wet must have shape ({geom.npix},)")
    out = np.empty(geom.npix, dtype=np.bool_)
    _ring1(wet, geom.nb8, out)
    return out


def fill_from_neighbours(w: np.ndarray, target: np.ndarray,
                         geom: HealpixGeometry,
                         max_pass: int = FILL_MAX_PASS) -> np.ndarray:
    """Replace ``w`` at the target pixels from the outside in.

    Sources start as the non-target pixels with a finite value. Each pass
    gives every remaining target that has at least one source among its 8
    neighbours the mean of those sources' values and counts it as a source
    from then on. Targets still without a source neighbour after
    ``max_pass`` passes keep their own value. A NaN target is filled too, so
    keep pixels that must stay NaN out of ``target``.

    Parameters
    ----------
    w : np.ndarray, shape (npix,)
        Field (NaN = no value).
    target : np.ndarray of bool, shape (npix,)
        Pixels to replace.
    geom : HealpixGeometry
        Geometry of the grid.
    max_pass : int, optional
        Maximum number of passes.

    Returns
    -------
    np.ndarray, shape (npix,), float64
        A new array; ``w`` is not modified.
    """
    n = geom.npix
    cur = np.array(w, dtype=np.float64)
    target = np.ascontiguousarray(target, dtype=np.bool_)
    if cur.shape != (n,) or target.shape != (n,):
        raise ValueError(
            f"fill_from_neighbours: w and target must have shape ({n},)")
    src = ~target & np.isfinite(cur)
    left = target.copy()
    out = np.empty_like(cur)
    done = np.empty(n, dtype=np.bool_)
    for _ in range(int(max_pass)):
        if not left.any():
            break
        _fill_pass(cur, left, src, geom.nb8, out, done)
        newly = left & done
        cur = out.copy()
        src = src | newly
        left = left & ~done
    return cur


# ---------------------------------------------------------------------------
# One record
# ---------------------------------------------------------------------------

def reconstruct_w_record(u: np.ndarray, v: np.ndarray, detadt: np.ndarray,
                         interfaces: np.ndarray, geom: HealpixGeometry, *,
                         n_passes: int = 0, coastal_fill: bool = True,
                         bed_zero: bool = True,
                         radius: float = R_EARTH) -> np.ndarray:
    """Vertical velocity on the interfaces of one record, positive up.

    Top-down integration of continuity from the sea surface::

        w(0) = F(d eta/dt)
        w(k) = w(0) + sum_{j<k} F(div_j) h_j

    with ``F`` the conservative masked filter (:func:`smooth_masked`;
    d eta/dt over the surface pixels, each layer's divergence over that
    layer's wet pixels) and ``h_j`` the layer thicknesses. ``w(k)`` is kept
    where the layer below interface k is wet and the column has a surface
    value. With ``coastal_fill`` the coastal ring 1 of the layer above each
    interface is then refilled from the outside in
    (:func:`fill_from_neighbours`). Last, the bed interface of each column
    (the bottom of its deepest wet layer) gets 0 (``bed_zero``) or the
    top-down value there, but only under a column that carries a value: a
    wet column without a surface value stays all NaN, so every column is a
    finite prefix.

    One layer at a time: u and v are converted to float64 per layer, the
    divergence and the filter run in float64; no ``(K-1, npix)``
    intermediate is kept.

    Parameters
    ----------
    u, v : np.ndarray, shape (K-1, npix)
        Eastward and northward layer velocities (m/s, any float dtype),
        NaN = dry.
    detadt : np.ndarray, shape (npix,)
        Sea-surface height tendency (m/s), NaN where the height is missing.
    interfaces : np.ndarray, shape (K,)
        Interface depths (m, positive down), ``interfaces[0] == 0``,
        strictly increasing.
    geom : HealpixGeometry
        Geometry of the grid (:func:`build_geometry`).
    n_passes : int, optional
        Filter passes (0 = no filter, the default), see
        :func:`filter_passes`.
    coastal_fill : bool, optional
        Refill coastal ring 1 at each interface (default True).
    bed_zero : bool, optional
        w = 0 at each column's bed interface (default True); False keeps
        the top-down value there.
    radius : float, optional
        Earth radius in m.

    Returns
    -------
    np.ndarray, shape (K, npix), float32
        w in m/s, positive up; NaN on land, below the bed and in columns
        without a surface value.

    Raises
    ------
    ValueError
        For an interface table not starting at 0 or not strictly
        increasing, for shapes other than ``u.shape == v.shape ==
        (K-1, npix)`` and ``detadt.shape == (npix,)``, or for a negative
        ``n_passes``.
    """
    z = np.asarray(interfaces, dtype=np.float64)
    if z.ndim != 1 or z.size < 2 or not np.isfinite(z).all():
        raise ValueError(
            "interfaces must be a 1-D table of at least two finite depths")
    if z[0] != 0.0:
        raise ValueError(
            f"interfaces must start at the sea surface (0 m), got {z[0]!r}")
    h = np.diff(z)
    if not (h > 0).all():
        raise ValueError("interfaces must be strictly increasing")
    K = z.size
    N = geom.npix
    u = np.asarray(u)
    v = np.asarray(v)
    detadt = np.asarray(detadt, dtype=np.float64)
    if u.shape != (K - 1, N) or v.shape != (K - 1, N):
        raise ValueError(
            f"u and v must have shape (K-1, npix) = ({K - 1}, {N}), got "
            f"{u.shape} and {v.shape}")
    if detadt.shape != (N,):
        raise ValueError(
            f"detadt must have shape (npix,) = ({N},), got {detadt.shape}")
    if (isinstance(n_passes, (bool, np.bool_))
            or not isinstance(n_passes, (int, np.integer)) or n_passes < 0):
        raise ValueError(
            f"n_passes must be a non-negative integer, got {n_passes!r}")

    def _wet(k):
        return np.isfinite(u[k]) & np.isfinite(v[k])

    surf = _wet(0) & np.isfinite(detadt)
    w_top = smooth_masked(detadt, surf, geom, n_passes)
    # deepest wet layer of each column, -1 on land (once, before the loop)
    kb = np.full(N, -1, dtype=np.int64)
    for k in range(K - 1):
        kb[_wet(k)] = k

    S = np.zeros(N, dtype=np.float64)
    out = np.full((K, N), np.nan, dtype=np.float32)
    d = np.empty(N, dtype=np.float64)
    work = np.empty((N, 4, 3), dtype=np.float64)
    wet_prev = None
    for k in range(K):
        if k <= K - 2:
            uk = np.asarray(u[k], dtype=np.float64)
            vk = np.asarray(v[k], dtype=np.float64)
            wet_k = np.isfinite(uk) & np.isfinite(vk)
            valid = wet_k & surf
            wf = np.where(valid, w_top + S, np.nan)
            if coastal_fill:
                # ring 1 of the layer above interface k (the top layer at 0)
                ring = coast_ring(wet_prev if k > 0 else wet_k, geom)
                wf = fill_from_neighbours(wf, ring & valid, geom)
        else:
            wf = np.full(N, np.nan)
        if k >= 1:
            # bed of the columns whose deepest wet layer is k-1, only under
            # a column that carries a value
            bed = (kb == k - 1) & np.isfinite(out[k - 1])
            wf[bed] = 0.0 if bed_zero else (w_top + S)[bed]
        out[k] = wf
        if k <= K - 2:
            layer_divergence(uk, vk, geom, radius=radius, out=d, work=work)
            dk = smooth_masked(np.where(wet_k, d, 0.0), wet_k, geom, n_passes)
            S += np.where(wet_k, dk, 0.0) * h[k]
            wet_prev = wet_k
    return out
