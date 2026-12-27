"""Grids stored as several tiles that may be turned against each other.

A tile is a raster of its own: cell ``(j, i)`` has the corner ``(j, i)`` in its south-west and holds
the speeds of its west and south side.  Which tiles border on each other is in no file.  Two cells
are neighbours when they have two corners in common, and corners are the same when they lie at the
same place on the sphere (:func:`join_corners`).  So any set of tiles will do: a globe in 13 parts,
the six faces of a cube, some of either.

:func:`sides_across` finds for the east and north side of a cell the place of its speed, which the
cell on the other side stores.  At a turned joint the east side of one cell is the south side of
the next, or the north side of one the west side of the next.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np
import xarray as xr
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

__all__ = ["corners_from_sw", "join_corners", "on_sphere", "sides_across", "tile_dim", "tiles_first",
           "without_corner"]

#: names of the dimension that counts tiles, in any letter case
TILE_DIMS = ("tile", "face")
#: radius (m) of the sphere on which corners are compared
RADIUS = 6.37e6
#: relative difference between the stored length of a side and the distance of its corners
SAME_LENGTH = 0.02


def tile_dim(dims: Sequence) -> Optional[str]:
    """The one of ``dims`` that counts tiles, or None."""
    return next((d for d in dims if str(d).lower() in TILE_DIMS), None)


def tiles_first(da: xr.DataArray, after: int = 2, single: Sequence = ()) -> xr.DataArray:
    """``da`` with the dimension of the tiles in front of its last ``after`` other ones.

    Without such a dimension, or with it in its place, ``da`` itself.  Else it is read only when
    asked for, by chunks of one along the dimensions ``single``.
    """
    tile = tile_dim(da.dims)
    if tile is None:
        return da
    order = [d for d in da.dims if d != tile]
    order.insert(len(order) - after, tile)
    if tuple(order) == da.dims:
        return da
    return (da.chunk({d: 1 for d in single}) if single else da).transpose(*order)


def on_sphere(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """``(..., 3)`` points (m) at longitudes and latitudes (deg)."""
    a, b = np.deg2rad(np.asarray(lon, np.float64)), np.deg2rad(np.asarray(lat, np.float64))
    return RADIUS * np.stack([np.cos(b) * np.cos(a), np.cos(b) * np.sin(a), np.sin(b)], axis=-1)


def _same_place(points: np.ndarray, tol: float) -> Tuple[np.ndarray, np.ndarray]:
    """Points nearer than ``tol`` get one number, counted in the order of the points:
    ``(number of each, the first point of each number)``."""
    n = points.shape[0]
    pairs = cKDTree(points).query_pairs(tol, output_type="ndarray")
    label = connected_components(coo_matrix((np.ones(len(pairs), bool), pairs.T), shape=(n, n)),
                                 directed=False)[1]
    _, first, label = np.unique(label, return_index=True, return_inverse=True)
    rank = np.empty(first.size, np.int64)
    rank[np.argsort(first)] = np.arange(first.size)
    return rank[label.reshape(-1)], np.sort(first)


def join_corners(lon: np.ndarray, lat: np.ndarray, tol: float = 10.0
                 ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Number the corners of cells, one number for all that lie at one place.

    Parameters
    ----------
    lon, lat : np.ndarray, (C, 4)
        Corners (deg) of every cell, NaN where one is not known.
    tol : float
        Distance (m) in space below which two corners are one.  Copies of a corner in two tiles
        differ by up to a metre in single precision, and longitudes by a turn.

    Returns
    -------
    lon, lat : np.ndarray, (N,)
        The corners (deg), each as it is first named.
    quads : np.ndarray, (C, 4) int32
        The number of each corner; -1 where it is not known.
    """
    known = np.isfinite(lon) & np.isfinite(lat)
    # equal numbers first: inside a tile they are, and the search for near ones is short then
    _, first, exact = np.unique(lon[known] + 1j * lat[known], return_index=True, return_inverse=True)
    order = np.argsort(first)                   # in the order of the cells
    rank = np.empty(order.size, np.int64)
    rank[order] = np.arange(order.size)
    x, y = lon[known][first[order]], lat[known][first[order]]
    number, lead = _same_place(on_sphere(x, y), tol)
    quads = np.full(lon.shape, -1, np.int32)
    quads[known] = number[rank[exact.reshape(-1)]]
    return x[lead], y[lead], quads


def corners_from_sw(lon: np.ndarray, lat: np.ndarray, dx: np.ndarray, dy: np.ndarray,
                    tol: float = 10.0) -> Tuple[np.ndarray, np.ndarray]:
    """The four corners of cells of which only the south-west ones are stored.

    Inside a tile the other three are those of the next cells.  At its east and north rim they are
    south-west corners of other tiles: the stored one nearest to where the row or column goes on,
    if its distance is the length of the side.  The last corner of a tile is the one that ends the
    two sides there.

    Parameters
    ----------
    lon, lat : np.ndarray, (T, ny, nx)
        South-west corners (deg); NaN in cells that do not exist.
    dx, dy : np.ndarray, (T, ny, nx)
        Lengths (m) of the south and west sides.
    tol : float
        As in :func:`join_corners`.

    Returns
    -------
    lon, lat : np.ndarray, (T * ny * nx, 4)
        Corners SW, SE, NE, NW; NaN where no tile stores one.
    """
    T, ny, nx = lon.shape
    stored = np.flatnonzero((np.isfinite(lon) & np.isfinite(lat)).reshape(-1))
    points = on_sphere(lon.reshape(-1)[stored], lat.reshape(-1)[stored])
    number, first = _same_place(points, tol)
    points = points[first]
    corner = np.full((T, ny + 1, nx + 1), -1, np.int64)
    inner = np.full(lon.size, -1, np.int64)
    inner[stored] = number
    corner[:, :-1, :-1] = inner.reshape(lon.shape)
    tree = cKDTree(points)

    def go_on(last, before, length):
        """The corner that follows ``last`` in a row that comes from ``before``."""
        found = np.full(last.shape, -1, np.int64)
        ok = (last >= 0) & (before >= 0) & (length > 0)
        p, way = points[last[ok]], points[last[ok]] - points[before[ok]]
        far = np.linalg.norm(way, axis=-1, keepdims=True)
        size = length[ok]
        off, near = tree.query(p + way / np.where(far > 0, far, 1.0) * size[:, None])
        side = np.linalg.norm(points[near] - p, axis=-1)
        fits = (off < 0.5 * size) & (np.abs(side / size - 1.0) < SAME_LENGTH)
        found[ok] = np.where(fits, near, -1)
        return found

    if nx > 1:
        corner[:, :-1, nx] = go_on(corner[:, :-1, nx - 1], corner[:, :-1, nx - 2], dx[:, :, -1])
    if ny > 1:
        corner[:, ny, :-1] = go_on(corner[:, ny - 1, :-1], corner[:, ny - 2, :-1], dy[:, -1, :])

    # the sides known so far, from each of their ends
    ends = np.concatenate([np.stack([a.reshape(-1), b.reshape(-1)], axis=1) for a, b in (
        (corner[:, :, :-1], corner[:, :, 1:]), (corner[:, :-1], corner[:, 1:]))])
    ends = ends[(ends >= 0).all(axis=1)]
    ends = np.concatenate([ends, ends[:, ::-1]])
    ends = ends[np.argsort(ends[:, 0], kind="stable")]

    def next_to(c):
        a, b = np.searchsorted(ends[:, 0], [c, c + 1])
        return ends[a:b, 1]

    for t in range(T):
        sw, se, nw = corner[t, ny - 1, nx - 1], corner[t, ny - 1, nx], corner[t, ny, nx - 1]
        if min(sw, se, nw) >= 0:
            both = np.setdiff1d(np.intersect1d(next_to(se), next_to(nw)), [sw])
            if both.size == 1:
                corner[t, ny, nx] = both[0]

    ids = np.stack([corner[:, :-1, :-1], corner[:, :-1, 1:], corner[:, 1:, 1:], corner[:, 1:, :-1]],
                   axis=-1).reshape(-1, 4)
    ids[inner < 0] = -1
    lead = stored[first]
    return tuple(np.where(ids >= 0, a.reshape(-1)[lead][ids], np.nan) for a in (lon, lat))


def without_corner(quads: np.ndarray) -> np.ndarray:
    """The cells inside a grid of which one corner is stored nowhere.

    A cell at the rim lacks corners too, because the next tile is not there.  Inside, both sides
    that end in the missing corner belong to another cell, which lacks the same corner.

    Parameters
    ----------
    quads : np.ndarray, (C, 4)
        Corners in the order round the cell; -1 = not known.

    Returns
    -------
    np.ndarray of bool, (C,)
    """
    cells = np.flatnonzero((quads < 0).sum(axis=1) == 1)
    q = quads[cells]
    lacks = np.argmax(q < 0, axis=1)
    ends = np.stack([q[np.arange(cells.size), (lacks + k) % 4] for k in (1, 3)], axis=1)
    out = np.zeros(quads.shape[0], bool)
    if cells.size:
        out[cells] = (np.bincount(ends.reshape(-1))[ends] > 1).all(axis=1)
    return out


#: the two corners of the sides W, E, S, N
_ENDS = np.array([[0, 3], [1, 2], [0, 1], [3, 2]])


def sides_across(quads: np.ndarray, west: np.ndarray, south: np.ndarray
                 ) -> Tuple[np.ndarray, np.ndarray]:
    """The places where the speeds of all four sides of cells are stored.

    Parameters
    ----------
    quads : np.ndarray, (C, 4)
        Corners SW, SE, NE, NW (:func:`join_corners`); -1 = not known.
    west, south : np.ndarray of int, (C,)
        The place of the speed of the own west and south side; -1 in cells that do not exist.

    Returns
    -------
    points : np.ndarray, (C, 4)
        Places of the sides W, E, S, N in the dtype of ``west``.  E and N have the place of the W
        or S side of the cell that lies across; -1 where there is none.
    twice : np.ndarray, (M, 2)
        Pairs of cells whose own W or S sides are one and the same side, stored at two places with
        opposite directions.  No points can describe such a joint.
    """
    C = quads.shape[0]
    a, b = np.moveaxis(quads[:, _ENDS].astype(np.int64), -1, 0)
    # one number per side, the same for both of its cells; a side of no length is none
    key = np.where((np.minimum(a, b) >= 0) & (a != b),
                   np.minimum(a, b) * (int(quads.max(initial=0)) + 1) + np.maximum(a, b), -1)
    points = np.full((C, 4), -1, west.dtype)
    points[:, 0], points[:, 2] = west, south
    own_key = np.concatenate([key[:, 0], key[:, 2]])
    own = np.concatenate([west, south])
    there = np.flatnonzero((own_key >= 0) & (own >= 0))
    there = there[np.argsort(own_key[there], kind="stable")]
    keys = own_key[there]
    if keys.size:
        for side in (1, 3):
            at = np.minimum(np.searchsorted(keys, key[:, side]), keys.size - 1)
            points[:, side] = np.where((keys[at] == key[:, side]) & (west >= 0), own[there[at]], -1)
    same = np.flatnonzero(keys[1:] == keys[:-1])
    return points, np.stack([there[same], there[same + 1]], axis=1) % C
