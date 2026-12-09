"""The face walk: which faces of a lon-lat grid a particle step crosses, in order.

A step ``P0 -> P1`` crosses the grid lines between the **edge counts** of its
two ends, and the walk moves from the start cell to the end cell one line at a
time, so that for every cell the signed crossings of its faces add up to the
change of its particle content, in integers, by construction.

**Edge counts.**  The count of a coordinate is the number of grid lines at or
below it (``searchsorted(edges, x, side="right")``):

- latitude ``r`` in ``0 ... nlat + 1``, row ``r - 1`` valid for ``1 <= r <= nlat``;
- depth ``d`` likewise against the depth edges (only when depth edges are given);
- longitude: ``M`` lines per turn -- ``M = nlon`` on a full-turn grid (edge
  ``nlon`` is edge 0 of the next turn), ``M = nlon + 1`` on a regional grid (the
  stretch from its last edge to its first edge one turn on is one pseudo-column
  outside the grid).  With ``e0 = lon_edges[0]``::

      k = floor((lon - e0) / 360);  lon_s = lon - 360 k
      if lon_s < e0:  lon_s += 360;  k -= 1
      c = searchsorted(lon_edges, lon_s, side="right")      # 1 ... nlon + 1
      if full_turn and c > nlon:  c = nlon                  # the last column
      C = c + M k                                           # unbounded

  which is the arithmetic of ``LonLatGrid.cell_of``: the column of a count is
  ``(C - 1) mod M``, valid when below ``nlon``.  A step's longitude difference
  is ``dlon = wrap180(lon1 - lon0)`` and ``n = rint((dlon - (lon1 - lon0)) /
  360)`` whole turns; its counts are ``C0 = C(lon0)`` and ``C1 = C(lon1) + M n``.
  The line with unbounded index ``l`` is edge ``l mod M`` of turn ``l div M``,
  at the longitude ``lon_edges[l mod M] + 360 (l div M)`` in the chart of
  ``lon0``.

The cell of an end by these counts equals ``LonLatGrid.cell_of`` and
``DepthBins.index`` of that end (:func:`end_cells`), so the end of one step and
the start of the next -- the same floats -- lie in the same cell.

**Crossed lines and their order.**  A family with counts ``a -> b`` crosses
the lines ``min(a, b) ... max(a, b) - 1``, with sign ``+1`` when ``b > a``
(toward the larger coordinate in step order) and ``-1`` otherwise.  Each line
gets ``frac = (line - a0) / da`` with ``(a0, da)`` = ``(lon0, dlon)``,
``(lat0, lat1 - lat0)`` or ``(z0, z1 - z0)``, set to 0 when ``da`` is 0 or the
quotient is not finite or not above 0, and to 1 above 1.  The lines of a step
are ordered by ``(frac, family, line)`` -- family 0 longitude (an ``east``
face), 1 latitude (``north``), 2 depth (``down``) -- and the walk starts from
the three start counts and moves the count of each line's family by its sign.
``frac`` decides the order and nothing else: the lines and the cell the walk
ends in come from the counts, so no rounding of ``frac`` can break the
identity.

**Faces.**  At each line the transverse indices are those of the walk's
current cell: row ``j = J - 1`` (``-1`` outside), column ``i = (I - 1) mod M``
(``-1`` when ``>= nlon``) and depth bin ``D - 1`` (``-1`` outside; 0 without
depth edges).  Flat face indices: east ``j * M + (l mod M)``, north
``l * nlon + i``, down ``(l * nlat + j) * nlon + i``; each ``-1`` when a
transverse index it uses is outside the grid.  The depth bin of the walk is
reported apart (``walk_bin``) and never makes an east or north face ``-1``.

The kernels run in two passes over particles (the number of events of a
particle is ``|C1 - C0| + |r1 - r0| + |d1 - d0|``, then the fill with a
per-particle insertion sort), compiled with a Python fallback; the result does
not depend on the thread count or on the other particles of the batch.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from numpy.typing import ArrayLike

from .grids import wrap180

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

__all__ = ["FaceEvents", "end_cells", "find_face_crossings"]

#: Names of the compiled kernels (the Python fallback swaps each for its
#: ``py_func``).
_KERNELS = ("_count_le", "_lon_count", "_line_frac", "_ends", "_less", "_sort_slice",
            "_count_pass", "_fill_pass", "_end_cells_kernel")


@dataclass(frozen=True, eq=False)
class FaceEvents:
    """Face crossings of one step, ordered by particle, then walk order.

    Attributes
    ----------
    particle : ndarray of int64
        Local particle index, ascending.
    family : ndarray of int8
        0 east (a longitude line), 1 north (a latitude line), 2 down (a depth edge).
    face : ndarray of int64
        Flat index in the family's own dims (east ``(lat, lon_edge)``, north
        ``(lat_edge, lon)``, down ``(depth_edge, lat, lon)``); ``-1``: no face
        (a transverse index of the walk outside the grid).
    walk_bin : ndarray of int32
        The walk's depth bin at the crossing (``-1`` outside the depth bins;
        0 without depth edges).
    sign : ndarray of int8
        ``+1`` toward the larger coordinate in step order, ``-1`` the reverse.
    frac : ndarray of float64
        Position of the crossing in the step, in ``[0, 1]``.
    """
    particle: np.ndarray
    family: np.ndarray
    face: np.ndarray
    walk_bin: np.ndarray
    sign: np.ndarray
    frac: np.ndarray


# ---------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------

@njit(cache=True)
def _count_le(a, x):
    """Number of entries of the ascending array ``a`` at or below ``x``
    (``searchsorted(a, x, side="right")``)."""
    lo = 0
    hi = a.shape[0]
    while lo < hi:
        mid = (lo + hi) >> 1
        if a[mid] <= x:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=True)
def _lon_count(lon_edges, nlon, m_turn, full_turn, x):
    """Unbounded longitude count of the finite longitude ``x``."""
    e0 = lon_edges[0]
    k = math.floor((x - e0) / 360.0)
    xs = x - 360.0 * k
    if xs < e0:
        xs = xs + 360.0
        k = k - 1
    c = _count_le(lon_edges, xs)
    if full_turn and c > nlon:
        c = nlon
    return c + m_turn * k


@njit(cache=True)
def _line_frac(line, a0, da):
    """``(line - a0) / da`` clipped to ``[0, 1]``: 0 when ``da`` is 0 or the
    quotient is not finite or not above 0, 1 above 1."""
    if da == 0.0:
        return 0.0
    f = (line - a0) / da
    if not math.isfinite(f):
        return 0.0
    if not f > 0.0:
        return 0.0
    if f > 1.0:
        return 1.0
    return f


@njit(cache=True)
def _ends(p, lon0, lat0, z0, lon1, lat1, z1, lon_edges, lat_edges, depth_edges, nlon, m_turn,
          full_turn, has_depth):
    """Edge counts of the two ends of particle ``p``'s step.

    Returns ``(ok, c0, c1, r0, r1, d0, d1, dlon)``; ``ok`` is False when a
    horizontal coordinate (or, with depth edges, a depth) is not finite."""
    x0 = lon0[p]
    y0 = lat0[p]
    x1 = lon1[p]
    y1 = lat1[p]
    if not (math.isfinite(x0) and math.isfinite(y0) and math.isfinite(x1)
            and math.isfinite(y1)):
        return False, 0, 0, 0, 0, 0, 0, 0.0
    d0 = 0
    d1 = 0
    if has_depth:
        w0 = z0[p]
        w1 = z1[p]
        if not (math.isfinite(w0) and math.isfinite(w1)):
            return False, 0, 0, 0, 0, 0, 0, 0.0
        d0 = _count_le(depth_edges, w0)
        d1 = _count_le(depth_edges, w1)
    dlon = wrap180(x1 - x0)
    n = int(np.rint((dlon - (x1 - x0)) / 360.0))
    c0 = _lon_count(lon_edges, nlon, m_turn, full_turn, x0)
    c1 = _lon_count(lon_edges, nlon, m_turn, full_turn, x1) + m_turn * n
    r0 = _count_le(lat_edges, y0)
    r1 = _count_le(lat_edges, y1)
    return True, c0, c1, r0, r1, d0, d1, dlon


@njit(cache=True)
def _less(fa, ka, la, fb, kb, lb):
    if fa != fb:
        return fa < fb
    if ka != kb:
        return ka < kb
    return la < lb


@njit(cache=True)
def _sort_slice(base, n, o_frac, o_family, o_line, o_sign):
    """Insertion sort of one particle's lines by (frac, family, line)."""
    for a in range(base + 1, base + n):
        fp = o_frac[a]
        kp = o_family[a]
        lp = o_line[a]
        sp = o_sign[a]
        b = a - 1
        while b >= base and _less(fp, kp, lp, o_frac[b], o_family[b], o_line[b]):
            o_frac[b + 1] = o_frac[b]
            o_family[b + 1] = o_family[b]
            o_line[b + 1] = o_line[b]
            o_sign[b + 1] = o_sign[b]
            b -= 1
        o_frac[b + 1] = fp
        o_family[b + 1] = kp
        o_line[b + 1] = lp
        o_sign[b + 1] = sp


@njit(parallel=True, cache=True)
def _count_pass(lon0, lat0, z0, lon1, lat1, z1, eligible, lon_edges, lat_edges, depth_edges,
                nlon, m_turn, full_turn, has_depth, counts):
    n = lon0.shape[0]
    for p in prange(n):
        cnt = 0
        if eligible[p]:
            ok, c0, c1, r0, r1, d0, d1, dlon = _ends(p, lon0, lat0, z0, lon1, lat1, z1,
                                                     lon_edges, lat_edges, depth_edges, nlon,
                                                     m_turn, full_turn, has_depth)
            if ok:
                cnt = abs(c1 - c0) + abs(r1 - r0) + abs(d1 - d0)
        counts[p] = cnt


@njit(parallel=True, cache=True)
def _fill_pass(lon0, lat0, z0, lon1, lat1, z1, lon_edges, lat_edges, depth_edges, nlon, nlat,
               m_turn, full_turn, has_depth, offsets, o_particle, o_family, o_face, o_walk_bin,
               o_sign, o_frac):
    n = lon0.shape[0]
    nd = depth_edges.shape[0] - 1
    for p in prange(n):
        base = offsets[p]
        cnt = offsets[p + 1] - base
        if cnt == 0:
            continue
        ok, c0, c1, r0, r1, d0, d1, dlon = _ends(p, lon0, lat0, z0, lon1, lat1, z1, lon_edges,
                                                 lat_edges, depth_edges, nlon, m_turn,
                                                 full_turn, has_depth)
        # the lines, unsorted; o_face holds the unbounded line index until the walk
        w = base
        s = 1 if c1 > c0 else -1
        for ell in range(min(c0, c1), max(c0, c1)):
            q = ell // m_turn
            m = ell - q * m_turn
            o_frac[w] = _line_frac(lon_edges[m] + 360.0 * q, lon0[p], dlon)
            o_family[w] = 0
            o_face[w] = ell
            o_sign[w] = s
            w += 1
        s = 1 if r1 > r0 else -1
        for ell in range(min(r0, r1), max(r0, r1)):
            o_frac[w] = _line_frac(lat_edges[ell], lat0[p], lat1[p] - lat0[p])
            o_family[w] = 1
            o_face[w] = ell
            o_sign[w] = s
            w += 1
        if has_depth:
            s = 1 if d1 > d0 else -1
            for ell in range(min(d0, d1), max(d0, d1)):
                o_frac[w] = _line_frac(depth_edges[ell], z0[p], z1[p] - z0[p])
                o_family[w] = 2
                o_face[w] = ell
                o_sign[w] = s
                w += 1
        _sort_slice(base, cnt, o_frac, o_family, o_face, o_sign)
        # the walk: every face from the cell the walk is in when it meets the line
        ci = c0
        cj = r0
        cd = d0
        for r in range(base, base + cnt):
            j = cj - 1 if (cj >= 1 and cj <= nlat) else -1
            i = (ci - 1) % m_turn
            if i >= nlon:
                i = -1
            if has_depth:
                dbin = cd - 1 if (cd >= 1 and cd <= nd) else -1
            else:
                dbin = 0
            ell = o_face[r]
            s = int(o_sign[r])
            fam = o_family[r]
            if fam == 0:
                o_face[r] = j * m_turn + ell % m_turn if j >= 0 else -1
                ci += s
            elif fam == 1:
                o_face[r] = ell * nlon + i if i >= 0 else -1
                cj += s
            else:
                o_face[r] = (ell * nlat + j) * nlon + i if (i >= 0 and j >= 0) else -1
                cd += s
            o_walk_bin[r] = dbin
            o_particle[r] = p


@njit(parallel=True, cache=True)
def _end_cells_kernel(lon, lat, z, lon_edges, lat_edges, depth_edges, nlon, nlat, m_turn,
                      full_turn, has_depth, o_col, o_row, o_dep):
    n = lon.shape[0]
    nd = depth_edges.shape[0] - 1
    for p in prange(n):
        x = lon[p]
        col = -1
        if math.isfinite(x):
            col = (_lon_count(lon_edges, nlon, m_turn, full_turn, x) - 1) % m_turn
            if col >= nlon:
                col = -1
        o_col[p] = col
        y = lat[p]
        row = -1
        if math.isfinite(y):
            r = _count_le(lat_edges, y)
            if r >= 1 and r <= nlat:
                row = r - 1
        o_row[p] = row
        dep = 0
        if has_depth:
            dep = -1
            zz = z[p]
            if math.isfinite(zz):
                d = _count_le(depth_edges, zz)
                if d >= 1 and d <= nd:
                    dep = d - 1
        o_dep[p] = dep


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------

def _grid_args(lon_edges, lat_edges, full_turn, depth_edges):
    le = np.ascontiguousarray(lon_edges, dtype=np.float64)
    ae = np.ascontiguousarray(lat_edges, dtype=np.float64)
    if le.ndim != 1 or le.size < 2 or ae.ndim != 1 or ae.size < 2:
        raise ValueError("lon_edges and lat_edges must be 1-D arrays of at least two edges")
    nlon = le.size - 1
    nlat = ae.size - 1
    full = bool(full_turn)
    m_turn = nlon if full else nlon + 1
    has_depth = depth_edges is not None
    if has_depth:
        de = np.ascontiguousarray(depth_edges, dtype=np.float64)
        if de.ndim != 1 or de.size < 2:
            raise ValueError("depth_edges must be a 1-D array of at least two edges")
    else:
        de = np.zeros(1, dtype=np.float64)
    return le, ae, de, nlon, nlat, m_turn, full, has_depth


def end_cells(lon_edges: ArrayLike, lat_edges: ArrayLike, full_turn: bool,
              depth_edges: Optional[ArrayLike], lon: ArrayLike, lat: ArrayLike,
              z: Optional[ArrayLike]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Column, row and depth bin of points by their edge counts.

    Parameters
    ----------
    lon_edges, lat_edges : array_like of float
        Strictly increasing cell edges of the lon-lat grid.
    full_turn : bool
        The longitude edges span 360 degrees.
    depth_edges : array_like of float or None
        Strictly increasing depth edges; None for no depth axis.
    lon, lat : array_like of float
        Positions in degrees, any longitude branch; broadcast together.
    z : array_like of float or None
        Depths (metres, positive down); read only with depth edges.

    Returns
    -------
    column, row, depth_bin : ndarray of int32
        Each ``-1`` outside its axis or for a coordinate that is not finite,
        independently of the others; the depth bin is 0 without depth edges.
        ``row * nlon + column`` (where both are valid) is
        ``LonLatGrid.cell_of`` and the depth bin is ``DepthBins.index``.
    """
    le, ae, de, nlon, nlat, m_turn, full, has_depth = _grid_args(lon_edges, lat_edges,
                                                                 full_turn, depth_edges)
    if has_depth:
        if z is None:
            raise ValueError("z is required with depth edges")
        x, y, zz = np.broadcast_arrays(np.asarray(lon, dtype=np.float64),
                                       np.asarray(lat, dtype=np.float64),
                                       np.asarray(z, dtype=np.float64))
    else:
        x, y = np.broadcast_arrays(np.asarray(lon, dtype=np.float64),
                                   np.asarray(lat, dtype=np.float64))
        zz = x
    shape = x.shape
    x = np.ascontiguousarray(x.ravel())
    y = np.ascontiguousarray(y.ravel())
    zz = np.ascontiguousarray(zz.ravel())
    col = np.empty(x.size, dtype=np.int32)
    row = np.empty(x.size, dtype=np.int32)
    dep = np.empty(x.size, dtype=np.int32)
    _end_cells_kernel(x, y, zz, le, ae, de, nlon, nlat, m_turn, full, has_depth, col, row, dep)
    return col.reshape(shape), row.reshape(shape), dep.reshape(shape)


def find_face_crossings(lon_edges: ArrayLike, lat_edges: ArrayLike, full_turn: bool,
                        depth_edges: Optional[ArrayLike], lon0: ArrayLike, lat0: ArrayLike,
                        z0: Optional[ArrayLike], lon1: ArrayLike, lat1: ArrayLike,
                        z1: Optional[ArrayLike], eligible: ArrayLike) -> FaceEvents:
    """Faces of a lon-lat grid crossed by the particle steps ``P0 -> P1``.

    Longitude and latitude lines are always walked, depth edges exactly when
    they are given.

    Parameters
    ----------
    lon_edges, lat_edges : array_like of float
        Strictly increasing cell edges of the grid.
    full_turn : bool
        The longitude edges span 360 degrees.
    depth_edges : array_like of float or None
        Strictly increasing depth edges (metres, positive down), or None.
    lon0, lat0, z0 : array_like of float, shape (P,)
        Step start: geographic degrees (any longitude branch) and depth; the
        depths are read only with depth edges (None allowed otherwise).
    lon1, lat1, z1 : array_like of float, shape (P,)
        Step end, likewise.
    eligible : array_like of bool, shape (P,)
        Particles whose steps are walked.  A particle that is not eligible,
        or whose four horizontal coordinates (with depth edges: also its two
        depths) are not all finite, gives no event.

    Returns
    -------
    FaceEvents
        Ordered by particle, then walk order (``frac``, family, line).

    Raises
    ------
    ValueError
        The arrays are not 1-D of one length, or the edges are malformed.
    """
    le, ae, de, nlon, nlat, m_turn, full, has_depth = _grid_args(lon_edges, lat_edges,
                                                                 full_turn, depth_edges)
    x0 = np.ascontiguousarray(lon0, dtype=np.float64)
    shp = x0.shape
    if not has_depth:
        z0 = np.zeros(shp) if z0 is None else z0
        z1 = np.zeros(shp) if z1 is None else z1
    arrs = [np.ascontiguousarray(a, dtype=np.float64) for a in (lon0, lat0, z0, lon1, lat1, z1)]
    ok = np.ascontiguousarray(eligible, dtype=np.bool_)
    if len(shp) != 1 or any(a.shape != shp for a in arrs) or ok.shape != shp:
        raise ValueError("lon0, lat0, z0, lon1, lat1, z1 and eligible must be 1-D arrays of "
                         "one length")
    x0, y0, w0, x1, y1, w1 = arrs
    n = x0.shape[0]
    counts = np.zeros(n, dtype=np.int64)
    _count_pass(x0, y0, w0, x1, y1, w1, ok, le, ae, de, nlon, m_turn, full, has_depth, counts)
    offsets = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    total = int(offsets[-1])
    out = FaceEvents(particle=np.empty(total, dtype=np.int64),
                     family=np.empty(total, dtype=np.int8),
                     face=np.empty(total, dtype=np.int64),
                     walk_bin=np.empty(total, dtype=np.int32),
                     sign=np.empty(total, dtype=np.int8),
                     frac=np.empty(total, dtype=np.float64))
    if total:
        _fill_pass(x0, y0, w0, x1, y1, w1, le, ae, de, nlon, nlat, m_turn, full, has_depth,
                   offsets, out.particle, out.family, out.face, out.walk_bin, out.sign, out.frac)
    return out
