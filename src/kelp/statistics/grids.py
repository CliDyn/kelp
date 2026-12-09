"""Geometry inputs of the in-run statistics: grids, depth bins, labels, input hashes.

Every bin is half-open ``[lo, hi)``; a position outside every bin gets ``-1``.

**Lon-lat grids.**  ``lon: [start, stop, step]`` and ``lat: [start, stop, step]``
are cell EDGES.  The edges are one float array, computed once,
``edges[k] = start + k * step`` for ``k = 0 ... n``, and a position is binned
by ``np.searchsorted`` against it, after its longitude is shifted by whole
multiples of 360 into ``[start, start + 360)``.  A point equal to an edge
belongs to the cell that starts there; a point one float below it to the cell
before.  ``lon`` and ``lon + 360`` are different floats, so for a point within
a few ulps of an edge the two may fall on different sides -- each one always on
the same side.  The seam keeps its side: a point just west of ``start`` whose
shift rounds onto ``start + 360`` is outside a regional axis and in the last
column of a full-turn axis, never in column 0.  A grid with more cells than an
int32 index holds is refused.  A grid from a file takes the file's 1-D ``lon`` / ``lat``
coordinates as the cell CENTRES (regular to 1e-9 relative); its edges are
``(c[0] - step / 2) + k * step``.  A file bound to a grid (labels) must hold the
centres of the grid's edge array.

**HEALPix grids.**  NEST pixels from lon/lat through :func:`ang2pix_nest`, a
port of ``T_Healpix_Base::loc2pix`` (NEST scheme) of the HEALPix C++ library
(``healpix_base.cc``; Gorski et al. 2005, ApJ 622, 759) with the inputs formed
as healpy forms them for ``lonlat=True``, so a point gets healpy's pixel even on
a pixel boundary.  An optional ``box`` keeps the pixels whose CENTRES lie in it.

**Labels** are integer arrays ``(layer, cell)`` bound to a grid, from a file, or
rasterised by cell centre from boxes or GeoJSON polygons (the first listed
shape that contains the centre wins).  A polygon is planar in its raw
longitudes, the centre tested at ``lon`` and ``lon +- 360``; an edge longer
than 180 degrees of longitude (other than exactly 360) is refused.

**Rotated frames.**  :func:`geographic_positions` turns rotated-frame positions
into geographic ones for the statistics, particle by particle on all threads:
the arithmetic of ``core.rotation.unrotate_lonlat`` with the matrix product
written out as plain sums.  A particle's result does not depend on the other
particles of the call or on the thread count.  It equals ``unrotate_lonlat``
to rounding, not bit for bit (NumPy's matrix product and a merged sin/cos
call round differently): below 1e-11 degrees further than 10 km from a
geographic pole, growing towards the pole as the latitude from ``arcsin``
does in both.  :func:`geographic_vectors` turns the east and north
components of a vector at a rotated-frame position into geographic ones in
the same way (the twin of ``core.rotation.unrotate_vectors``).

**Input hashes** identify every input file in the output.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .config import GridSpec, LabelsSpec, band_label_size

try:
    from numba import njit, prange
    HAS_NUMBA = True
except ImportError:  # pragma: no cover
    HAS_NUMBA = False

    def njit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator

    prange = range

__all__ = [
    "wrap180", "geographic_positions", "geographic_vectors", "ang2pix_nest", "pix2ang_nest",
    "LonLatGrid", "HealpixGrid", "build_grid", "DepthBins", "Labels", "labels_shape",
    "load_labels", "label_layer", "boxes_label", "input_sha256",
]

#: Relative tolerance of every regularity and coordinate comparison.
REL_TOL = 1e-9
_INT32_MAX = 2 ** 31 - 1
_BOX_CHUNK = 1 << 22          # pixels per chunk when a box is resolved

# Constants of the HEALPix C++ library and of NumPy's degree conversions.
_INV_HALFPI = 0.6366197723675813430755350534900574   # healpix_base.cc inv_halfpi
_TWOPI = 6.283185307179586476925286766559005768394   # healpix_base.cc twopi
_HALFPI = 1.570796326794896619231321691639751442099  # healpix_base.cc halfpi
_DEG2RAD = math.pi / 180.0                           # numpy.radians: x * (pi / 180)
_RAD2DEG = 180.0 / math.pi                           # numpy.degrees: x * (180 / pi)
_THETA_HALFPI = np.pi / 2.0                          # healpy: theta = pi / 2 - radians(lat)
_JRLL = np.array([2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4], dtype=np.int64)
_JPLL = np.array([1, 3, 5, 7, 0, 2, 4, 6, 1, 3, 5, 7], dtype=np.int64)

Grid = Union["LonLatGrid", "HealpixGrid"]


def _readonly(a: np.ndarray) -> np.ndarray:
    a.flags.writeable = False
    return a


def _head(a: np.ndarray, n: int = 3) -> str:
    vals = ", ".join(repr(v) for v in np.ravel(a)[:n].tolist())
    return f"{tuple(np.shape(a))} [{vals}{', ...' if np.size(a) > n else ''}]"


# ---------------------------------------------------------------------------
# Longitude wrap
# ---------------------------------------------------------------------------

@njit(cache=True)
def wrap180(x: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """Longitude difference wrapped into ``(-180, 180]``.

    The signed remainder ``fmod(x, 360)`` (exact), then one whole turn added
    or taken away by direct comparison with ``-180`` and ``+180`` (exact as
    well), so every finite input lands in ``(-180, 180]``, its neighbours of
    ``+-180`` included; scalars or arrays, callable from compiled kernels.
    """
    r = np.fmod(x, 360.0)
    return r - 360.0 * (r > 180.0) + 360.0 * (r <= -180.0)


# ---------------------------------------------------------------------------
# Rotated frame -> geographic positions
# ---------------------------------------------------------------------------

@njit(parallel=True, cache=True)
def _unrotate_kernel(lon: np.ndarray, lat: np.ndarray,
                     R: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """``core.rotation.unrotate_lonlat`` for float64 arrays, one particle at a time.

    The same operations in the same order; the product ``xyz @ R`` as the
    plain sums ``x * R[0, j] + y * R[1, j] + z * R[2, j]``.
    """
    n = lon.shape[0]
    out_lon = np.empty(n, dtype=np.float64)
    out_lat = np.empty(n, dtype=np.float64)
    r00, r01, r02 = R[0, 0], R[0, 1], R[0, 2]
    r10, r11, r12 = R[1, 0], R[1, 1], R[1, 2]
    r20, r21, r22 = R[2, 0], R[2, 1], R[2, 2]
    for i in prange(n):
        lo = np.deg2rad(lon[i])
        la = np.deg2rad(lat[i])
        cl = np.cos(la)
        x = cl * np.cos(lo)
        y = cl * np.sin(lo)
        z = np.sin(la)
        gx = x * r00 + y * r10 + z * r20
        gy = x * r01 + y * r11 + z * r21
        gz = x * r02 + y * r12 + z * r22
        if gz > 1.0:                          # the clip of unrotate_lonlat
            gz = 1.0
        elif gz < -1.0:
            gz = -1.0
        lo_g = np.rad2deg(np.arctan2(gy, gx))
        out_lat[i] = np.rad2deg(np.arcsin(gz))
        out_lon[i] = ((lo_g + 180.0) % 360.0) - 180.0        # wrap to [-180, 180)
    return out_lon, out_lat


def geographic_positions(lon: np.ndarray, lat: np.ndarray,
                         R: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Rotated-frame positions -> geographic positions, for the statistics.

    Parameters
    ----------
    lon, lat : array_like, shape (P,)
        Rotated-frame longitude and latitude in degrees.
    R : np.ndarray
        Shape (3, 3) Euler rotation matrix (``core.rotation.euler_matrix``).

    Returns
    -------
    lon_geo, lat_geo : ndarray of float64, shape (P,)
        New arrays; the longitude wrapped to ``[-180, 180)``.

    Notes
    -----
    Each particle is converted on its own (all threads), so its result does
    not depend on the other particles of the call or on the thread count.
    Equal to ``core.rotation.unrotate_lonlat`` to rounding, not bit for bit
    (see the module docstring).  The trajectory writer keeps
    ``unrotate_lonlat``.
    """
    return _unrotate_kernel(np.ascontiguousarray(lon, dtype=np.float64),
                            np.ascontiguousarray(lat, dtype=np.float64),
                            np.ascontiguousarray(R, dtype=np.float64))


@njit(parallel=True, cache=True)
def _unrotate_vectors_kernel(u: np.ndarray, v: np.ndarray, lon: np.ndarray,
                             lat: np.ndarray,
                             R: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Rotated-frame east/north components at rotated positions -> geographic
    components at the geographic images, one particle at a time.

    The arithmetic of ``core.rotation.unrotate_vectors`` (the tangent vector
    ``u e_r + v n_r`` in Cartesian form, carried to the geographic frame by
    ``x @ R``, projected on the geographic east and north vectors), with
    the basis taken at the rotated position itself and every matrix product
    written out as plain sums.
    """
    n = u.shape[0]
    out_u = np.empty(n, dtype=np.float64)
    out_v = np.empty(n, dtype=np.float64)
    r00, r01, r02 = R[0, 0], R[0, 1], R[0, 2]
    r10, r11, r12 = R[1, 0], R[1, 1], R[1, 2]
    r20, r21, r22 = R[2, 0], R[2, 1], R[2, 2]
    for i in prange(n):
        lo = np.deg2rad(lon[i])
        la = np.deg2rad(lat[i])
        so, co = np.sin(lo), np.cos(lo)
        sa, ca = np.sin(la), np.cos(la)
        # the vector in the rotated frame: u e_r + v n_r
        vx = u[i] * (-so) + v[i] * (-sa * co)
        vy = u[i] * co + v[i] * (-sa * so)
        vz = v[i] * ca
        # and the position, both carried to the geographic frame (x @ R)
        gx = vx * r00 + vy * r10 + vz * r20
        gy = vx * r01 + vy * r11 + vz * r21
        gz = vx * r02 + vy * r12 + vz * r22
        px = ca * co
        py = ca * so
        pz = sa
        qx = px * r00 + py * r10 + pz * r20
        qy = px * r01 + py * r11 + pz * r21
        qz = px * r02 + py * r12 + pz * r22
        if qz > 1.0:
            qz = 1.0
        elif qz < -1.0:
            qz = -1.0
        lo_g = np.arctan2(qy, qx)
        la_g = np.arcsin(qz)
        sg, cg = np.sin(lo_g), np.cos(lo_g)
        sb, cb = np.sin(la_g), np.cos(la_g)
        out_u[i] = gx * (-sg) + gy * cg
        out_v[i] = gx * (-sb * cg) + gy * (-sb * sg) + gz * cb
    return out_u, out_v


def geographic_vectors(u: np.ndarray, v: np.ndarray, lon: np.ndarray, lat: np.ndarray,
                       R: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Rotated-frame vectors at rotated positions -> geographic east and north
    components at the same points, for the statistics.

    The per-particle twin of ``core.rotation.unrotate_vectors`` (which takes
    the geographic positions): the components ``u`` (east) and ``v`` (north)
    of the rotated frame at ``(lon, lat)`` of the rotated frame are turned
    to the geographic east and north at the geographic image of that point.
    The transform keeps the magnitude; a NaN component gives NaN.

    Parameters
    ----------
    u, v : array_like, shape (P,)
        East and north components in the rotated frame (any units).
    lon, lat : array_like, shape (P,)
        The points, rotated-frame longitude and latitude in degrees.
    R : np.ndarray
        Shape (3, 3) Euler rotation matrix (``core.rotation.euler_matrix``).

    Returns
    -------
    u_geo, v_geo : ndarray of float64, shape (P,)
        New arrays.

    Notes
    -----
    Each particle is converted on its own (all threads), so its result does
    not depend on the other particles of the call or on the thread count.
    Equal to ``unrotate_vectors`` at ``geographic_positions(lon, lat, R)``
    to rounding, not bit for bit.  At a geographic pole the east and north
    vectors are the limit at the longitude ``arctan2`` returns there.
    """
    return _unrotate_vectors_kernel(np.ascontiguousarray(u, dtype=np.float64),
                                    np.ascontiguousarray(v, dtype=np.float64),
                                    np.ascontiguousarray(lon, dtype=np.float64),
                                    np.ascontiguousarray(lat, dtype=np.float64),
                                    np.ascontiguousarray(R, dtype=np.float64))


# ---------------------------------------------------------------------------
# HEALPix NEST kernels
# ---------------------------------------------------------------------------

@njit(parallel=True, cache=True)
def ang2pix_nest(nside: int, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """NEST pixel ids of positions.

    Parameters
    ----------
    nside : int
        HEALPix resolution, a power of 2.
    lon, lat : ndarray of float64, shape (P,)
        Positions in degrees; any longitude branch.

    Returns
    -------
    ndarray of int64, shape (P,)
        The pixel ids; ``-1`` for a non-finite position.

    Notes
    -----
    ``T_Healpix_Base::loc2pix`` (NEST) of ``healpix_base.cc`` with the inputs
    of healpy's ``ang2pix(..., lonlat=True)``: ``theta = pi/2 - lat*(pi/180)``,
    ``phi = lon*(pi/180)`` normalised as healpy's wrapper does
    (``pointing::normalize``, ``phi = fmodulo(phi, twopi)``), then loc2pix's
    own ``tt = fmodulo(phi*inv_halfpi, 4)``, ``z = cos(theta)``, and
    ``sin(theta)`` near the poles (``theta < 0.01`` or ``theta > 3.14159 -
    0.01``) as in ``T_Healpix_Base::ang2pix``.  The same expressions in the
    same order give healpy's pixel even for a point on a pixel boundary.
    """
    n = lon.shape[0]
    out = np.empty(n, dtype=np.int64)
    order = 0
    while (1 << order) < nside:
        order += 1
    npface = nside * nside
    for i in prange(n):
        lo = lon[i]
        la = lat[i]
        if not (math.isfinite(lo) and math.isfinite(la)):
            out[i] = -1
            continue
        theta = _THETA_HALFPI - la * _DEG2RAD
        phi = lo * _DEG2RAD
        z = math.cos(theta)
        za = abs(z)
        # Two reductions, kept apart.  (1) healpy's wrapper normalises the
        # pointing before it calls ang2pix (pointing::normalize: theta =
        # fmodulo(theta, twopi), the identity for 0 <= theta <= pi, and
        # phi = fmodulo(phi, twopi)).  (2) loc2pix then reduces on its own,
        # tt = fmodulo(phi * inv_halfpi, 4).  (2) alone is not healpy's result
        # for longitudes outside [0, 360); after (1) it is the identity
        # (r * inv_halfpi <= 3.9999999999999996 for r < twopi), kept as written.
        if phi >= 0.0:                               # (1) fmodulo(phi, twopi)
            r = phi if phi < _TWOPI else np.fmod(phi, _TWOPI)
        else:
            r = np.fmod(phi, _TWOPI) + _TWOPI
            if r == _TWOPI:
                r = 0.0
        tt = r * _INV_HALFPI                         # (2) fmodulo(r * inv_halfpi, 4)
        if tt >= 4.0:
            tt = np.fmod(tt, 4.0)
        if za <= 2.0 / 3.0:                          # equatorial region
            t1 = nside * (0.5 + tt)
            t2 = nside * (z * 0.75)
            jp = int(t1 - t2)                        # ascending edge line
            jm = int(t1 + t2)                        # descending edge line
            ifp = jp >> order
            ifm = jm >> order
            if ifp == ifm:
                face = ifp | 4
            elif ifp < ifm:
                face = ifp
            else:
                face = ifm + 8
            ix = jm & (nside - 1)
            iy = nside - (jp & (nside - 1)) - 1
        else:                                        # polar region
            ntt = min(3, int(tt))
            tp = tt - ntt
            if theta < 0.01 or theta > 3.14159 - 0.01:
                tmp = nside * math.sin(theta) / math.sqrt((1.0 + za) / 3.0)
            else:
                tmp = nside * math.sqrt(3.0 * (1.0 - za))
            jp = min(int(tp * tmp), nside - 1)
            jm = min(int((1.0 - tp) * tmp), nside - 1)
            if z >= 0.0:
                face = ntt
                ix = nside - jm - 1
                iy = nside - jp - 1
            else:
                face = ntt + 8
                ix = jp
                iy = jm
        # xyf2nest: ix in the even bits, iy in the odd bits
        a = ix
        a = (a | (a << 16)) & 0x0000FFFF0000FFFF
        a = (a | (a << 8)) & 0x00FF00FF00FF00FF
        a = (a | (a << 4)) & 0x0F0F0F0F0F0F0F0F
        a = (a | (a << 2)) & 0x3333333333333333
        a = (a | (a << 1)) & 0x5555555555555555
        b = iy
        b = (b | (b << 16)) & 0x0000FFFF0000FFFF
        b = (b | (b << 8)) & 0x00FF00FF00FF00FF
        b = (b | (b << 4)) & 0x0F0F0F0F0F0F0F0F
        b = (b | (b << 2)) & 0x3333333333333333
        b = (b | (b << 1)) & 0x5555555555555555
        out[i] = face * npface + a + (b << 1)
    return out


@njit(parallel=True, cache=True)
def pix2ang_nest(nside: int, pix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Centres of NEST pixels.

    Parameters
    ----------
    nside : int
        HEALPix resolution, a power of 2.
    pix : ndarray of int64, shape (N,)
        Pixel ids in ``[0, 12 * nside**2)``.

    Returns
    -------
    lon, lat : ndarray of float64, shape (N,)
        Pixel centres in degrees, ``lon`` in ``[0, 360)``.

    Notes
    -----
    ``T_Healpix_Base::pix2loc`` (NEST) and ``pix2ang`` of ``healpix_base.cc``;
    degrees as healpy's ``pix2ang(..., lonlat=True)`` forms them.
    """
    n = pix.shape[0]
    lon = np.empty(n, dtype=np.float64)
    lat = np.empty(n, dtype=np.float64)
    order = 0
    while (1 << order) < nside:
        order += 1
    npface = nside * nside
    fact2 = 4.0 / (12 * npface)
    fact1 = (nside << 1) * fact2
    for i in prange(n):
        p = pix[i]
        face = p >> (2 * order)
        q = p & (npface - 1)
        # nest2xyf: compress the even bits to ix, the odd bits to iy
        a = q & 0x5555555555555555
        a = (a | (a >> 1)) & 0x3333333333333333
        a = (a | (a >> 2)) & 0x0F0F0F0F0F0F0F0F
        a = (a | (a >> 4)) & 0x00FF00FF00FF00FF
        a = (a | (a >> 8)) & 0x0000FFFF0000FFFF
        a = (a | (a >> 16)) & 0x00000000FFFFFFFF
        b = (q >> 1) & 0x5555555555555555
        b = (b | (b >> 1)) & 0x3333333333333333
        b = (b | (b >> 2)) & 0x0F0F0F0F0F0F0F0F
        b = (b | (b >> 4)) & 0x00FF00FF00FF00FF
        b = (b | (b >> 8)) & 0x0000FFFF0000FFFF
        b = (b | (b >> 16)) & 0x00000000FFFFFFFF
        ix = a
        iy = b
        jr = (_JRLL[face] << order) - ix - iy - 1
        have_sth = False
        sth = 0.0
        if jr < nside:
            nr = jr
            tmp = (nr * nr) * fact2
            z = 1.0 - tmp
            if z > 0.99:
                sth = math.sqrt(tmp * (2.0 - tmp))
                have_sth = True
        elif jr > 3 * nside:
            nr = nside * 4 - jr
            tmp = (nr * nr) * fact2
            z = tmp - 1.0
            if z < -0.99:
                sth = math.sqrt(tmp * (2.0 - tmp))
                have_sth = True
        else:
            nr = nside
            z = (2 * nside - jr) * fact1
        t = _JPLL[face] * nr + ix - iy
        if t < 0:
            t += 8 * nr
        if nr == nside:
            phi = 0.75 * _HALFPI * t * fact1
        else:
            phi = (0.5 * _HALFPI * t) / nr
        if have_sth:
            theta = math.atan2(sth, z)
        else:
            theta = math.acos(z)
        lon[i] = phi * _RAD2DEG
        lat[i] = 90.0 - theta * _RAD2DEG
    return lon, lat


# ---------------------------------------------------------------------------
# Boxes
# ---------------------------------------------------------------------------

def _in_box(lon: np.ndarray, lat: np.ndarray, box: Sequence[float]) -> np.ndarray:
    """``((lon - lon0) % 360) < ((lon1 - lon0) % 360)`` and ``lat0 <= lat < lat1``; a box
    of width exactly 360 holds every finite longitude."""
    lon0, lon1, lat0, lat1 = (float(v) for v in box)
    width = (lon1 - lon0) % 360.0
    lat_ok = (lat >= lat0) & (lat < lat1)
    if width == 0.0:
        # a full turn (lon1 = lon0 + 360) holds every finite longitude; the
        # remainder can round up to 360 just west of lon0, so it is not used
        return np.isfinite(lon) & lat_ok
    return (np.mod(lon - lon0, 360.0) < width) & lat_ok


def boxes_label(lon, lat, boxes: Sequence[Tuple[float, float, float, float]]) -> np.ndarray:
    """Index of the first box that contains each point.

    Parameters
    ----------
    lon, lat : array_like of float
        Points in degrees; any longitude branch.
    boxes : sequence of (lon0, lon1, lat0, lat1)
        Half-open in both directions: a point on a west or south edge is
        inside, on an east or north edge outside; ``lon1 = lon0 + 360`` spans
        every longitude.

    Returns
    -------
    ndarray of int32
        The box index, ``-1`` in none; the first listed box wins.
    """
    lon = np.asarray(lon, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    out = np.full(np.broadcast(lon, lat).shape, -1, dtype=np.int32)
    for b, box in enumerate(boxes):
        out[(out < 0) & _in_box(lon, lat, box)] = b
    return out


# ---------------------------------------------------------------------------
# Grids
# ---------------------------------------------------------------------------

def _edges_from_triple(triple: Sequence[float], path: str) -> np.ndarray:
    start, stop, step = (float(v) for v in triple)
    n = (stop - start) / step
    nint = int(round(n))
    if nint < 1 or abs(n - nint) > REL_TOL * n:
        raise ValueError(f"{path}: (stop - start) / step = {n!r} is not a whole number "
                         f"(to {REL_TOL:g} relative); valid: [start, stop, step] with "
                         f"stop - start a whole number of steps")
    return start + np.arange(nint + 1, dtype=np.float64) * step


def _edges_from_centres(c: np.ndarray, path: str) -> np.ndarray:
    c = np.asarray(c, dtype=np.float64)
    valid = "strictly increasing, regularly spaced 1-D cell centres (at least two)"
    if c.ndim != 1 or c.size < 2 or not np.all(np.isfinite(c)):
        raise ValueError(f"{path}: got coordinates {_head(c)}; valid: {valid}")
    step = (c[-1] - c[0]) / (c.size - 1)
    if not step > 0.0 or np.any(np.abs(np.diff(c) - step) > REL_TOL * step):
        raise ValueError(f"{path}: the coordinates {_head(c)} are not regular to "
                         f"{REL_TOL:g} relative (mean step {step!r}); valid: {valid}")
    return (c[0] - step / 2.0) + np.arange(c.size + 1, dtype=np.float64) * step


def _centres_of(edges: np.ndarray) -> np.ndarray:
    return 0.5 * (edges[:-1] + edges[1:])


def _coords_equal(file_c: np.ndarray, grid_c: np.ndarray, step: float) -> bool:
    if file_c.shape != grid_c.shape:
        return False
    tol = REL_TOL * np.maximum(np.abs(grid_c), step)
    return bool(np.all(np.abs(file_c - grid_c) <= tol))


@njit(parallel=True, cache=True)
def _lonlat_cell_of_kernel(lon: np.ndarray, lat: np.ndarray,
                           lon_edges: np.ndarray, lat_edges: np.ndarray,
                           inv_dlon: float, inv_dlat: float,
                           full_turn: bool, out: np.ndarray) -> None:
    """Regular lon-lat cell lookup with O(1) hint and exact edge check.

    Bit-identical to ``np.searchsorted(..., side="right") - 1`` for every
    float64 input, including NaN, infinities, exact edges and full-turn seams.
    """
    nlon = lon_edges.shape[0] - 1
    nlat = lat_edges.shape[0] - 1
    e0 = lon_edges[0]
    e_hi = lon_edges[nlon]
    lat0 = lat_edges[0]
    lat_hi = lat_edges[nlat]
    for p in prange(lon.shape[0]):
        lo = lon[p]
        la = lat[p]
        if not (math.isfinite(lo) and math.isfinite(la)):
            out[p] = np.int32(-1)
            continue
        if la < lat0 or la >= lat_hi:
            out[p] = np.int32(-1)
            continue
        k = math.floor((lo - e0) / 360.0)
        lon_s = lo - 360.0 * k
        if lon_s < e0:
            lon_s += 360.0
        if lon_s < e0:
            out[p] = np.int32(-1)
            continue
        if lon_s >= e_hi:
            if not full_turn:
                out[p] = np.int32(-1)
                continue
            i = nlon - 1
        else:
            i = int(math.floor((lon_s - e0) * inv_dlon))
            if i < 0:
                i = 0
            elif i >= nlon:
                i = nlon - 1
            while i > 0 and lon_s < lon_edges[i]:
                i -= 1
            while i + 1 < nlon and lon_s >= lon_edges[i + 1]:
                i += 1
        j = int(math.floor((la - lat0) * inv_dlat))
        if j < 0:
            j = 0
        elif j >= nlat:
            j = nlat - 1
        while j > 0 and la < lat_edges[j]:
            j -= 1
        while j + 1 < nlat and la >= lat_edges[j + 1]:
            j += 1
        out[p] = np.int32(j * nlon + i)


@njit(parallel=True, cache=True)
def _lookup_cells_kernel(pix: np.ndarray, lookup: np.ndarray, out: np.ndarray) -> None:
    """Map NEST pixel ids through a box lookup table (``-1`` where ``pix < 0``)."""
    for p in prange(pix.shape[0]):
        px = pix[p]
        out[p] = lookup[px] if px >= 0 else np.int32(-1)


@njit(parallel=True, cache=True)
def _depth_bin_kernel(edges: np.ndarray, z: np.ndarray, out: np.ndarray) -> None:
    """Half-open bin index ``[edges[k], edges[k + 1])``, ``-1`` outside or NaN."""
    n = edges.shape[0] - 1
    e0 = edges[0]
    e_hi = edges[n]
    for p in prange(z.shape[0]):
        v = z[p]
        if not math.isfinite(v) or v < e0 or v >= e_hi:
            out[p] = np.int32(-1)
            continue
        lo = 0
        hi = n
        while lo + 1 < hi:
            mid = (lo + hi) >> 1
            if edges[mid] <= v:
                lo = mid
            else:
                hi = mid
        out[p] = np.int32(lo)


class LonLatGrid:
    """A regular lon-lat grid of ``nlat * nlon`` cells, ``cell = j * nlon + i``.

    Parameters
    ----------
    name : str
        The grid's name in the configuration.
    lon_edges, lat_edges : ndarray of float64
        Strictly increasing cell edges, ``(nlon + 1,)`` and ``(nlat + 1,)``.
    """

    kind = "lonlat"

    def __init__(self, name: str, lon_edges: np.ndarray, lat_edges: np.ndarray) -> None:
        self.name = name
        self.lon_edges = _readonly(np.array(lon_edges, dtype=np.float64))
        self.lat_edges = _readonly(np.array(lat_edges, dtype=np.float64))
        self.nlon = self.lon_edges.size - 1
        self.nlat = self.lat_edges.size - 1
        self.n_cells = self.nlon * self.nlat
        if self.n_cells > _INT32_MAX:
            raise ValueError(f"statistics.grids.{name}: {self.nlon} x {self.nlat} = {self.n_cells} "
                             f"cells, more than an int32 cell index holds; valid: at most "
                             f"{_INT32_MAX} cells")
        span = float(self.lon_edges[-1] - self.lon_edges[0])
        self._full_turn = abs(span - 360.0) <= REL_TOL * 360.0
        self._inv_dlon = float(self.nlon) / span if span > 0.0 else 0.0
        lat_span = float(self.lat_edges[-1] - self.lat_edges[0])
        self._inv_dlat = float(self.nlat) / lat_span if lat_span > 0.0 else 0.0

    @property
    def full_turn(self) -> bool:
        """The longitude edges span 360 degrees (edge ``nlon`` is edge 0 one turn on)."""
        return bool(self._full_turn)

    def lon_centres(self) -> np.ndarray:
        """Centres of the longitude cells, ``(nlon,)``."""
        return _centres_of(self.lon_edges)

    def lat_centres(self) -> np.ndarray:
        """Centres of the latitude cells, ``(nlat,)``."""
        return _centres_of(self.lat_edges)

    def cell_of(self, lon, lat) -> np.ndarray:
        """Cell index of each position.

        Parameters
        ----------
        lon, lat : array_like of float
            Positions in degrees; any longitude branch.

        Returns
        -------
        ndarray of int32
            ``j * nlon + i``, ``-1`` outside the grid (half-open cells).

        Notes
        -----
        ``k = floor((lon - start) / 360)`` is never below the exact floor
        (rounding is monotonic and ``360 * k`` is exact), so the exact shifted
        value lies in ``[start, start + 360)``.  A computed ``lon_s >= start +
        360`` is therefore always a point just WEST of the seam whose shift
        rounded onto it, and it keeps that side: past the last edge (outside)
        on a regional axis, in the last column on a full-turn axis.  It is
        never shifted back to ``start``.
        """
        lon = np.asarray(lon, dtype=np.float64)
        lat = np.asarray(lat, dtype=np.float64)
        if HAS_NUMBA and lon.ndim == 1 and lat.ndim == 1 and lon.shape == lat.shape and lon.size >= 2048:
            out = np.empty(lon.shape[0], dtype=np.int32)
            _lonlat_cell_of_kernel(
                np.ascontiguousarray(lon), np.ascontiguousarray(lat),
                self.lon_edges, self.lat_edges,
                self._inv_dlon, self._inv_dlat, self._full_turn, out,
            )
            return out
        e0 = float(self.lon_edges[0])
        with np.errstate(invalid="ignore"):
            k = np.floor((lon - e0) / 360.0)
            lon_s = lon - 360.0 * k
            lon_s = np.where(lon_s < e0, lon_s + 360.0, lon_s)
        i = np.searchsorted(self.lon_edges, lon_s, side="right") - 1
        if self._full_turn:     # [last edge, start + 360]: the last column
            i = np.where((i >= self.nlon) & (lon_s >= e0), self.nlon - 1, i)
        j = np.searchsorted(self.lat_edges, lat, side="right") - 1
        ok = (i >= 0) & (i < self.nlon) & (j >= 0) & (j < self.nlat)
        return np.where(ok, j * self.nlon + i, -1).astype(np.int32)

    def centres(self) -> Tuple[np.ndarray, np.ndarray]:
        """Cell centres ``(lon, lat)``, ``(n_cells,)`` each, in the grid's own branch."""
        return (np.tile(self.lon_centres(), self.nlat),
                np.repeat(self.lat_centres(), self.nlon))

    def coords(self) -> Dict[str, np.ndarray]:
        """Coordinates over the cell axis: ``cell_lon``, ``cell_lat``."""
        lon_c, lat_c = self.centres()
        return {"cell_lon": lon_c, "cell_lat": lat_c}


def _pixels_in_box(nside: int, box: Sequence[float]) -> np.ndarray:
    npix = 12 * nside * nside
    keep = []
    for start in range(0, npix, _BOX_CHUNK):
        pix = np.arange(start, min(start + _BOX_CHUNK, npix), dtype=np.int64)
        lon_c, lat_c = pix2ang_nest(nside, pix)
        keep.append(pix[_in_box(lon_c, lat_c, box)])
    return np.concatenate(keep)


class HealpixGrid:
    """NEST pixels of one ``nside``, all of them or those whose centre lies in ``box``.

    Parameters
    ----------
    name : str
        The grid's name in the configuration.
    nside : int
        A power of 2.
    box : (lon0, lon1, lat0, lat1), optional
        Keeps the pixels whose centre has ``((lon_c - lon0) % 360) <
        ((lon1 - lon0) % 360 or 360)`` and ``lat0 <= lat_c < lat1``; cells are
        numbered in ascending pixel id.
    """

    kind = "healpix"

    def __init__(self, name: str, nside: int,
                 box: Optional[Tuple[float, float, float, float]] = None) -> None:
        self.name = name
        self.nside = int(nside)
        self.box = None if box is None else tuple(float(v) for v in box)
        npix = 12 * self.nside * self.nside
        path = f"statistics.grids.{name}"
        if box is None:
            if npix > _INT32_MAX:
                raise ValueError(f"{path}: nside {self.nside} without a box gives {npix} cells, "
                                 f"more than an int32 cell index holds; valid: a box, or "
                                 f"nside <= 8192")
            self._pixel = None
            self._lookup = None
            self.n_cells = npix
        else:
            pixel = _pixels_in_box(self.nside, self.box)
            if pixel.size == 0:
                raise ValueError(f"{path}.box: {list(self.box)} holds no pixel centre at nside "
                                 f"{self.nside}; valid: a larger box or a larger nside")
            if pixel.size > _INT32_MAX:
                raise ValueError(f"{path}: the box holds {pixel.size} cells, more than an int32 "
                                 f"cell index holds; valid: a smaller box or nside")
            lookup = np.full(npix, -1, dtype=np.int32)
            lookup[pixel] = np.arange(pixel.size, dtype=np.int32)
            self._pixel = _readonly(pixel)
            self._lookup = _readonly(lookup)
            self.n_cells = int(pixel.size)

    @property
    def pixel(self) -> np.ndarray:
        """NEST id of each cell, int64 ``(n_cells,)``."""
        if self._pixel is None:
            return np.arange(self.n_cells, dtype=np.int64)
        return self._pixel

    def cell_of(self, lon, lat) -> np.ndarray:
        """Cell index of each position (int32), ``-1`` outside the box."""
        lon = np.asarray(lon, dtype=np.float64)
        lat = np.asarray(lat, dtype=np.float64)
        shape = np.broadcast(lon, lat).shape
        pix = ang2pix_nest(self.nside,
                           np.ascontiguousarray(np.broadcast_to(lon, shape)).ravel(),
                           np.ascontiguousarray(np.broadcast_to(lat, shape)).ravel())
        if self._lookup is None:
            cell = pix.astype(np.int32)
        elif HAS_NUMBA and pix.size >= 2048:
            cell = np.empty(pix.shape[0], dtype=np.int32)
            _lookup_cells_kernel(pix, self._lookup, cell)
        else:
            cell = np.where(pix >= 0, self._lookup[pix], -1).astype(np.int32)
        return cell.reshape(shape)

    def centres(self) -> Tuple[np.ndarray, np.ndarray]:
        """Pixel centres ``(lon, lat)`` of the cells, ``lon`` in ``[0, 360)``."""
        return pix2ang_nest(self.nside, self.pixel)

    def coords(self) -> Dict[str, np.ndarray]:
        """Coordinates over the cell axis: ``pixel``."""
        return {"pixel": self.pixel}


def _grid_from_file(spec: GridSpec) -> LonLatGrid:
    import xarray as xr

    path = f"statistics.grids.{spec.name}.lonlat.file"
    with xr.open_dataset(spec.file, decode_times=False, mask_and_scale=False) as ds:
        coords = {}
        for axis in ("lon", "lat"):
            if axis not in ds.variables:
                raise ValueError(f"{path}: {spec.file} has no {axis!r} coordinate; valid: a file "
                                 f"with 1-D lon and lat coordinates (the cell centres)")
            coords[axis] = np.asarray(ds[axis].values, dtype=np.float64)
    lon_edges = _edges_from_centres(coords["lon"], f"{path} (lon)")
    lat_edges = _edges_from_centres(coords["lat"], f"{path} (lat)")
    span = lon_edges[-1] - lon_edges[0]
    if span > 360.0 * (1.0 + REL_TOL):
        raise ValueError(f"{path} (lon): the cells span {span!r} degrees; valid: at most 360")
    return LonLatGrid(spec.name, lon_edges, lat_edges)


def build_grid(spec: GridSpec) -> Grid:
    """The grid of a parsed ``statistics.grids`` entry.

    A lon-lat grid from ``[start, stop, step]`` is refused unless
    ``(stop - start) / step`` is a whole number to 1e-9 relative; from a file,
    unless its coordinates are regular to 1e-9 relative.
    """
    if spec.kind == "healpix":
        return HealpixGrid(spec.name, spec.nside, spec.box)
    if spec.file is not None:
        return _grid_from_file(spec)
    path = f"statistics.grids.{spec.name}.lonlat"
    return LonLatGrid(spec.name, _edges_from_triple(spec.lon, f"{path}.lon"),
                      _edges_from_triple(spec.lat, f"{path}.lat"))


# ---------------------------------------------------------------------------
# Depth bins
# ---------------------------------------------------------------------------

class DepthBins:
    """Half-open depth bins ``[edges[k], edges[k + 1])``, metres positive down.

    Parameters
    ----------
    name : str
        The bins' name in the configuration.
    edges : sequence of float
        At least two finite, strictly increasing values.
    """

    def __init__(self, name: str, edges: Sequence[float]) -> None:
        e = np.array(edges, dtype=np.float64)
        if e.ndim != 1 or e.size < 2 or not np.all(np.isfinite(e)) or np.any(np.diff(e) <= 0):
            raise ValueError(f"statistics.depth_bins.{name}: got {list(np.ravel(e))!r}; valid: "
                             f"at least two finite numbers, strictly increasing")
        self.name = name
        self.edges = _readonly(e)
        self.n = e.size - 1

    def index(self, z) -> np.ndarray:
        """Bin of each depth (int32), ``-1`` for ``z < edges[0]``, ``z >= edges[-1]`` or NaN."""
        z = np.asarray(z, dtype=np.float64)
        if HAS_NUMBA and z.ndim == 1 and z.size >= 2048:
            out = np.empty(z.shape[0], dtype=np.int32)
            _depth_bin_kernel(self.edges, np.ascontiguousarray(z), out)
            return out
        b = np.searchsorted(self.edges, z, side="right") - 1
        return np.where((b >= 0) & (b < self.n), b, -1).astype(np.int32)


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------

#: Cells per block of the point-major copy (:func:`point_major_into`).
_PM_BLOCK = 1 << 14


def point_major_into(src: np.ndarray, out: np.ndarray) -> None:
    """Copy ``src`` ``(K, n)`` into the first ``n`` rows of ``out`` ``(>= n, K)``.

    A plain copy of every value, block of cells by block of cells (each
    block's transpose stays in cache), so the point-major array holds the
    bits of the layer-major one.
    """
    n_k, n_c = src.shape
    if n_k == 1:
        out[:n_c, 0] = src[0]
        return
    for c0 in range(0, n_c, _PM_BLOCK):
        c1 = min(c0 + _PM_BLOCK, n_c)
        out[c0:c1, :] = src[:, c0:c1].T


@njit(parallel=True, cache=True)
def _labels_gather_kernel(ext: np.ndarray, cell: np.ndarray, out: np.ndarray) -> None:
    """``out[k, p] = ext[cell[p], k]``; a negative cell reads the last row (-1)."""
    n_k = ext.shape[1]
    last = ext.shape[0] - 1
    for p in prange(cell.shape[0]):
        c = cell[p]
        if c < 0:
            c = last
        for k in range(n_k):
            out[k, p] = ext[c, k]


class Labels:
    """Integer labels ``(n_layers, n_cells)`` of a grid's cells; ``-1`` = none.

    Parameters
    ----------
    name : str
        The labels' name in the configuration.
    grid : str
        The name of the grid they are bound to.
    data : array_like of int, shape (n_layers, n_cells)
        Values ``>= -1``.
    names : list of str, optional
        The name of each label (boxes and polygons).
    n_labels : int, optional
        Length of the label axis; default ``max(data) + 1`` (at least 1).

    Notes
    -----
    The labels are held point-major, ``(n_cells + 1, n_layers)``: the layers
    of one cell lie next to each other, so the lookup of all layers of a
    position touches one or two cache lines instead of one line per layer;
    the last row (-1 in every layer) is what a cell of -1 reads.  ``data``
    is the ``(n_layers, n_cells)`` view of the same bytes.
    """

    def __init__(self, name: str, grid: str, data: Any, names: Optional[List[str]] = None,
                 n_labels: Optional[int] = None) -> None:
        d = np.asarray(data)
        if d.ndim == 1:
            d = d[None, :]
        n_layers, n_cells = d.shape
        # one extra row of -1: ``at`` of cell -1 picks it
        ext = np.empty((n_cells + 1, n_layers), dtype=np.int32)
        point_major_into(d, ext)
        ext[n_cells, :] = -1
        if n_labels is None:
            n_labels = max(int(d.max()) + 1, 1) if d.size else 1
        self._set(name, grid, ext, names, n_labels)

    def _set(self, name: str, grid: str, ext: np.ndarray, names: Optional[List[str]],
             n_labels: int) -> None:
        self._ext_pm = _readonly(ext)
        self.name = name
        self.grid = grid
        self.data = self._ext_pm[:-1].T
        self.n_layers = int(ext.shape[1])
        self.nbytes = int(ext.nbytes)
        self.names = None if names is None else list(names)
        self.n_labels = int(n_labels)

    @classmethod
    def from_point_major(cls, name: str, grid: str, ext: np.ndarray,
                         names: Optional[List[str]], n_labels: int) -> "Labels":
        """Labels over a point-major array ``(n_cells + 1, n_layers)`` int32 as
        :class:`Labels` holds it (last row -1), used as given (no copy; e.g. a
        read-only map of a node-shared file)."""
        ext = np.asarray(ext)
        if ext.ndim != 2 or ext.dtype != np.int32 or ext.shape[0] < 1:
            raise ValueError(f"labels {name!r}: a point-major int32 array (n_cells + 1, "
                             f"n_layers) is needed, got {ext.dtype} {ext.shape}")
        obj = cls.__new__(cls)
        obj._set(name, grid, np.ascontiguousarray(ext), names, n_labels)
        return obj

    def at(self, cell) -> np.ndarray:
        """Labels of cells, int32 ``(n_layers, *cell.shape)`` (C order); ``-1`` where
        ``cell == -1``."""
        c = np.asarray(cell)
        if c.ndim == 1 and HAS_NUMBA and c.dtype.kind in "iu":
            out = np.empty((self.n_layers, c.shape[0]), dtype=np.int32)
            c_in = np.ascontiguousarray(c) if c.dtype in (np.int32, np.int64) else np.ascontiguousarray(c, dtype=np.int64)
            _labels_gather_kernel(self._ext_pm, c_in, out)
            return out
        return np.ascontiguousarray(np.moveaxis(self._ext_pm[c], -1, 0))


_NO_SEGMENT_LABELS = np.empty((0, 0), dtype=np.int32)


@njit(inline="always")
def band_label(value: float, width: float, segment: int, combine: int) -> int:
    """Derive one label. An unordered comparison excludes NaN."""
    if not abs(value) <= width or segment < 0:
        return np.int64(-1)
    side = np.int64(1) if value >= 0.0 else np.int64(0)
    if combine == 0:
        return side
    if combine == 1:
        return np.int64(segment)
    return np.int64(2) * np.int64(segment) + side


@njit(parallel=True, cache=True, nogil=True)
def _band_labels_kernel(values, segments, width, combine, out):
    has_seg = segments.size > 0
    for layer in prange(values.shape[0]):
        lay = np.int64(layer)
        for p in range(values.shape[1]):
            segment = np.int64(segments[lay, p]) if has_seg else lay
            out[lay, p] = np.int32(band_label(values[lay, p], width, segment, combine))


class DerivedLabels:
    """A field band with one layer per entry and no resident label map."""

    nbytes = 0
    names = None

    def __init__(self, spec: LabelsSpec, field: Any, source: Optional[Labels]) -> None:
        self.grid = spec.grid
        self.definition = spec.derived
        self.field = field
        self.n_layers = field.n_entries
        self.n_labels = band_label_size(
            spec, field.n_entries, source_layers=None if source is None else source.n_layers,
            source_count=None if source is None else source.n_labels,
        )
        self.combine = {"side": 0, "label": 1, "2*label+side": 2}[self.definition.combine]

    def from_values(self, values: np.ndarray, segments: Optional[np.ndarray]) -> np.ndarray:
        """Return int32 labels for the field and optional gridded segment samples."""
        out = np.empty(values.shape, dtype=np.int32)
        seg = _NO_SEGMENT_LABELS if segments is None else segments
        _band_labels_kernel(values, seg, self.definition.band_km, self.combine, out)
        return out


def label_layer(n_layers: int, layer: Optional[int], path: str) -> int:
    """The layer a label reference uses (``cohorts.release_label``, a horizon ``area``).

    ``layer`` may be omitted only when the labels have one layer.
    """
    valid = f"0 ... {n_layers - 1}" if n_layers > 1 else "0"
    if layer is None:
        if n_layers > 1:
            raise ValueError(f"{path}: missing; the labels have {n_layers} layers; valid: {valid}")
        return 0
    if not 0 <= int(layer) < n_layers:
        raise ValueError(f"{path}: layer {layer} does not exist; the labels have {n_layers} "
                         f"layer(s); valid: {valid}")
    return int(layer)


def _label_variable(ds: Any, spec: LabelsSpec, grid: Grid) -> Tuple[Any, int]:
    """The label variable of an open dataset, its dims and coordinates checked;
    returns ``(variable, n_layers)``."""
    path = f"statistics.labels.{spec.name}"
    if spec.var not in ds.variables:
        raise ValueError(f"{path}.var: {spec.var!r} is not a variable of {spec.file}; "
                         f"valid: {', '.join(sorted(map(str, ds.data_vars)))}")
    da = ds[spec.var]
    dims = tuple(da.dims)
    if grid.kind == "lonlat":
        forms = (("layer", "lat", "lon"), ("lat", "lon"))
    else:
        forms = (("layer", "cell"), ("cell",))
    if dims not in forms:
        raise ValueError(f"{path}: {spec.var!r} has dims {dims}; valid on the "
                         f"{grid.kind} grid {grid.name!r}: {' or '.join(map(str, forms))}")
    n_layers = int(da.sizes["layer"]) if "layer" in dims else 1
    if n_layers < 1:
        raise ValueError(f"{path}: {spec.var!r} has an empty layer dim; valid: at least one layer")
    if grid.kind == "lonlat":
        for axis, edges in (("lon", grid.lon_edges), ("lat", grid.lat_edges)):
            if axis not in ds.variables:
                raise ValueError(f"{path}: {spec.file} has no {axis!r} coordinate; valid: the "
                                 f"cell centres of grid {grid.name!r}")
            fc = np.asarray(ds[axis].values, dtype=np.float64)
            gc = _centres_of(edges)
            if not _coords_equal(fc, gc, float(edges[1] - edges[0])):
                raise ValueError(f"{path}: the file's {axis} coordinate {_head(fc)} does not "
                                 f"equal the cell centres of grid {grid.name!r} {_head(gc)} "
                                 f"(to {REL_TOL:g} relative); valid: the grid's cell centres")
    else:
        npix = 12 * grid.nside * grid.nside
        if int(da.sizes["cell"]) != npix:
            raise ValueError(f"{path}: the cell dim of {spec.var!r} has length "
                             f"{int(da.sizes['cell'])}; valid: {npix} (12 * nside**2 of grid "
                             f"{grid.name!r}, NEST order)")
    return da, n_layers


def _check_grid_name(spec: LabelsSpec, grid: Grid) -> None:
    if spec.grid != grid.name:
        raise ValueError(f"statistics.labels.{spec.name}.grid: bound to {spec.grid!r}, "
                         f"given grid {grid.name!r}; valid: {spec.grid}")


def labels_shape(spec: LabelsSpec, grid: Grid) -> Tuple[int, int]:
    """``(n_layers, n_cells)`` of labels, from the file's metadata only (no label values read).

    Boxes and polygons give one layer.
    """
    _check_grid_name(spec, grid)
    if spec.file is None:
        return 1, grid.n_cells
    import xarray as xr

    with xr.open_dataset(spec.file, decode_times=False, mask_and_scale=False) as ds:
        _da, n_layers = _label_variable(ds, spec, grid)
    return n_layers, grid.n_cells


def _check_nest_ids(ids: np.ndarray, npix: int, path: str, cname: str) -> None:
    """Pixel ids a file supplies must be the full ascending NEST sequence; the file
    is never reordered."""
    expected = np.arange(npix, dtype=np.int64)
    if ids.shape == expected.shape and np.array_equal(ids, expected):
        return
    where = ""
    if ids.shape == expected.shape:
        first = int(np.flatnonzero(ids != expected)[0])
        where = f"; first difference at position {first}: {ids[first].item()!r} instead of {first}"
    raise ValueError(f"{path}: the file's {cname} coordinate {_head(ids)} is not the ascending "
                     f"NEST pixel sequence {_head(expected)}{where}; valid: pixel ids 0 ... "
                     f"{npix - 1} in ascending NEST order (RING order, healpy's default, is not "
                     f"accepted; the file is not reordered)")


def _labels_from_file(spec: LabelsSpec, grid: Grid) -> Labels:
    import xarray as xr

    path = f"statistics.labels.{spec.name}"
    with xr.open_dataset(spec.file, decode_times=False, mask_and_scale=False) as ds:
        da, n_layers = _label_variable(ds, spec, grid)
        if not np.issubdtype(da.dtype, np.integer):
            raise ValueError(f"{path}: {spec.var!r} has dtype {da.dtype}; valid: an integer dtype")
        if grid.kind == "healpix":
            for cname in ("cell", "pixel"):
                if cname in ds.variables and tuple(ds[cname].dims) == ("cell",):
                    _check_nest_ids(np.asarray(ds[cname].values), 12 * grid.nside ** 2,
                                    path, cname)
        if "layer" not in da.dims:
            da = da.expand_dims("layer")
        data = np.empty((n_layers, grid.n_cells), dtype=np.int32)
        for k in range(n_layers):
            vals = np.asarray(da.isel(layer=k).values).ravel()
            if grid.kind == "healpix" and grid.box is not None:
                vals = vals[grid.pixel]
            lo, hi = int(vals.min()), int(vals.max())
            if lo < -1:
                raise ValueError(f"{path}: {spec.var!r} holds the value {lo}; valid: integers "
                                 f">= -1 (-1 = no label)")
            if hi >= _INT32_MAX:
                raise ValueError(f"{path}: {spec.var!r} holds the value {hi}; valid: integers "
                                 f"below {_INT32_MAX}")
            data[k] = vals
    return Labels(spec.name, grid.name, data)


def _check_edge_spans(ring: np.ndarray, file: str, path: str, n: int, name: str,
                      r: int) -> None:
    """Refuse a ring edge (the closing one included) that spans more than 180
    degrees of longitude and not exactly 360: an unsplit polygon across the
    antimeridian, which a planar polygon in raw longitudes cannot express."""
    span = np.abs(np.diff(ring[:, 0], append=ring[:1, 0]))
    bad = np.flatnonzero((span > 180.0) & (span != 360.0))
    if bad.size == 0:
        return
    e = int(bad[0])
    a, b = ring[e], ring[(e + 1) % ring.shape[0]]
    raise ValueError(
        f"{path}: {file}: polygon {name!r} (feature {n}), ring {r}, edge {e} from "
        f"[{a[0]:g}, {a[1]:g}] to [{b[0]:g}, {b[1]:g}] spans {span[e]:g} degrees of longitude; "
        f"polygons are taken in their raw longitudes, so an edge longer than 180 degrees "
        f"(other than a full turn of 360) is ambiguous; valid: edges of at most 180 degrees "
        f"of longitude or exactly 360 - split the polygon at the antimeridian (RFC 7946, "
        f"section 3.1.9) or give longitudes beyond 180 (e.g. 170..190)")


def _read_polygons(file: str, path: str) -> List[Tuple[str, List[np.ndarray]]]:
    valid = "a GeoJSON FeatureCollection of Polygon features, each with properties.name"
    with open(file) as fh:
        gj = json.load(fh)
    feats = gj.get("features") if isinstance(gj, dict) else None
    if not (isinstance(gj, dict) and gj.get("type") == "FeatureCollection"
            and isinstance(feats, list) and feats):
        raise ValueError(f"{path}: {file} is not a FeatureCollection with features; valid: {valid}")
    out: List[Tuple[str, List[np.ndarray]]] = []
    for n, feat in enumerate(feats):
        where = f"{path}: feature {n}"
        geom = feat.get("geometry") if isinstance(feat, dict) else None
        props = feat.get("properties") if isinstance(feat, dict) else None
        name = props.get("name") if isinstance(props, dict) else None
        if not isinstance(name, str) or not name:
            raise ValueError(f"{where} has no properties.name; valid: {valid}")
        if not isinstance(geom, dict) or geom.get("type") != "Polygon":
            gtype = geom.get("type") if isinstance(geom, dict) else None
            raise ValueError(f"{where} ({name!r}) is a {gtype!r}; valid: {valid}")
        rings = []
        for ring in geom.get("coordinates") or []:
            try:
                a = np.asarray(ring, dtype=np.float64)
            except (TypeError, ValueError):
                a = np.empty((0, 0))
            if a.ndim != 2 or a.shape[0] < 3 or a.shape[1] < 2 or not np.all(np.isfinite(a)):
                raise ValueError(f"{where} ({name!r}) has a ring that is not a list of at least "
                                 f"three [lon, lat] positions; valid: {valid}")
            _check_edge_spans(a[:, :2], file, path, n, name, len(rings))
            rings.append(a[:, :2])
        if not rings:
            raise ValueError(f"{where} ({name!r}) has no ring; valid: {valid}")
        out.append((name, rings))
    names = [name for name, _ in out]
    dup = sorted({x for x in names if names.count(x) > 1})
    if dup:
        raise ValueError(f"{path}: the polygon name(s) {dup} appear more than once; valid: "
                         f"distinct names")
    return out


def _polygons_label(lon: np.ndarray, lat: np.ndarray,
                    polygons: Sequence[Sequence[np.ndarray]]) -> np.ndarray:
    """Index of the first polygon that contains each point, ``-1`` in none.

    Each polygon is planar in its raw ``(lon, lat)`` (no wrapping of its
    vertices, as shapely and GeoPandas take it); a point is inside when the
    even-odd rule over all the polygon's rings holds for it at ``lon``,
    ``lon - 360`` or ``lon + 360``, so a polygon written as 170 .. 190 holds
    -175 and one from -180 to 180 every longitude.  A point on an edge follows
    the half-open crossing test (a west or south edge of a box inside, an east
    or north edge outside).
    """
    out = np.full(lon.shape, -1, dtype=np.int32)
    for p, rings in enumerate(polygons):
        xs = [r[:, 0] for r in rings]
        ys = [r[:, 1] for r in rings]
        ax, ay = np.concatenate(xs), np.concatenate(ys)
        x_lo, x_hi = ax.min(), ax.max()
        # outside the bounding box the crossing count is even (or zero)
        in_lat = np.flatnonzero((out < 0) & (lat >= ay.min()) & (lat <= ay.max()))
        for shift in (0.0, -360.0, 360.0):
            cand = in_lat[out[in_lat] < 0]
            x = lon[cand] + shift
            m = (x >= x_lo) & (x <= x_hi)
            cand, x, y = cand[m], x[m], lat[cand[m]]
            if cand.size == 0:
                continue
            inside = np.zeros(cand.size, dtype=bool)
            for rx, ry in zip(xs, ys):
                nv = rx.size
                for a in range(nv):
                    b = (a + 1) % nv
                    xi, yi, xj, yj = rx[a], ry[a], rx[b], ry[b]
                    if yi == yj:                    # never straddles y
                        continue
                    inside ^= ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / (yj - yi) + xi)
            out[cand[inside]] = p
    return out


def load_labels(spec: LabelsSpec, grid: Grid) -> Labels:
    """The labels of a parsed ``statistics.labels`` entry on its built grid.

    From a file: the variable has dims ``(layer, lat, lon)`` / ``(lat, lon)``
    on a lon-lat grid (its coordinates equal to the grid's cell centres to
    1e-9 relative) or ``(layer, cell)`` / ``(cell,)`` with ``12 * nside**2``
    cells in NEST order on a HEALPix grid; integer dtype, values ``>= -1``.
    From ``boxes`` or ``polygons``: one layer, rasterised by cell centre, the
    first listed shape wins; ``names`` are the shapes' names.  Polygons are
    planar in their raw longitudes (:func:`_polygons_label`); a ring edge
    spanning more than 180 degrees of longitude and not exactly 360 is refused
    with its polygon, ring and edge named.
    """
    _check_grid_name(spec, grid)
    if spec.file is not None:
        return _labels_from_file(spec, grid)
    lon_c, lat_c = grid.centres()
    if spec.boxes is not None:
        data = boxes_label(lon_c, lat_c, [box for _, box in spec.boxes])
        names = [name for name, _ in spec.boxes]
    else:
        polys = _read_polygons(spec.polygons, f"statistics.labels.{spec.name}.polygons")
        data = _polygons_label(lon_c, lat_c, [rings for _, rings in polys])
        names = [name for name, _ in polys]
    return Labels(spec.name, grid.name, data[None, :], names=names, n_labels=len(names))


# ---------------------------------------------------------------------------
# Input hashes
# ---------------------------------------------------------------------------

def _feed(h: Any, file: str) -> None:
    with open(file, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)


def input_sha256(path: str) -> str:
    """SHA-256 (hex) identifying an input.

    A file: the hash of its bytes.  A directory (a Zarr input): the hash over
    its files in sorted relative-path order (``/`` separators), each
    contributing its UTF-8 path and a NUL byte, its length as 8 little-endian
    bytes, and its bytes.
    """
    h = hashlib.sha256()
    if not os.path.isdir(path):
        _feed(h, path)
        return h.hexdigest()
    files = []
    for root, _dirs, names in os.walk(path):
        for name in names:
            full = os.path.join(root, name)
            files.append((os.path.relpath(full, path).replace(os.sep, "/"), full))
    files.sort()
    for rel, full in files:
        h.update(rel.encode("utf-8") + b"\0")
        h.update(os.path.getsize(full).to_bytes(8, "little"))
        _feed(h, full)
    return h.hexdigest()
