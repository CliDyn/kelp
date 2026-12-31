"""The coast in the way of a step; icebergs at a coast and at the front of an ice shelf.

**A step over land.**  Wind, waves, ice and the diffusion kick know no coast, so a step may end in
the water behind a strip of land.  :func:`stopped_on_the_way` follows the straight line from the
start to the end of a step from element to element.  Where the line meets a coast, the step is let
go when the water leads to its end without going far aside (:data:`WAY_ROUND`): a curved path cuts
a cape that way.  Otherwise it is stopped.  The step loop asks :func:`crossed_land` directly after
the step function, only in a run with such a push.

**Icebergs.**  An iceberg is a particle ``SURFACED`` with the reason ``ICEBERG``.  A passive
particle whose step fails at the edge of the mesh leaves the run; a coast
takes from an iceberg only the motion against it.  :func:`hold_at_coast`
therefore lets it slide: from where the step began it goes along the edge
that its path meets.  Where nothing is left of the motion along the edge, it
stays where the step began and may drift away later.  The front of an ice
shelf acts in the same way: the mesh goes on under the shelf, where the
first wet layer lies below the ice (:func:`shelf_elements`).

A mesh with velocities on the cell sides (``mesh.sides``) goes on over a ring of
dry cells, which take the place of the shelf, and it knows which of its sides are
land and which are the open edge of a regional grid (:func:`water_neighbors`).
Through an open edge an iceberg leaves the run.

The step loop calls :func:`hold_at_coast` directly after the step function,
only in a run whose modules give the reason ``ICEBERG``.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree

try:
    from numba import get_num_threads, njit, prange
except ImportError:  # pragma: no cover - the package depends on numba
    prange = range

    def get_num_threads():
        return 1

    def njit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator

from ..core.geometry import DEG2RAD, METERS_PER_DEG_LAT
from ..core.mesh import (_lonlat_to_xyz, build_elem_neighbors, find_containing_elements,
                         find_nearest_nodes)
from ..core.particles import MOBILE_STATUSES, ParticleState, ParticleStatus, StatusReason, in_set
from ..core.side_grid import E, N, S, W

__all__ = ["OFF_EDGE_M", "WAY_ROUND", "FREE", "COAST", "OPEN", "shelf_elements", "water_neighbors",
           "stopped_on_the_way", "coast_distance", "crossed_land", "left_the_mesh",
           "slide_along_edge", "SLID", "NO_WAY", "LAND_FIRST", "along_the_ice", "along_the_pixels",
           "hold_at_coast"]

#: a sliding iceberg keeps this distance from the edges, m, so that no number of slides rounds it
#: out of the mesh; a slide shorter than this is none
OFF_EDGE_M = 0.01
#: a step over land is let go when the water leads to its end over edges that each have a point
#: inside an ellipse: the two ends are its foci, its long axis is this many times the straight
#: line.  So every single point of the way may take a detour of that length (an arc that turns by
#: 171 degrees is as long); the way as a whole is not measured and may be somewhat longer
WAY_ROUND = 1.5
#: what a step met on its way: nothing that stops it, a coast, an open edge of the mesh
FREE, COAST, OPEN = 0, 1, 2
#: what became of a way that a wall may end (:func:`along_the_ice`): the part along the wall is
#: kept, there is none, land or the edge of the mesh lies before the wall
SLID, NO_WAY, LAND_FIRST = 1, 0, -1
#: the most elements one path is followed through
_MAX_ELEMENTS = 256
#: ... and the most elements looked at for one way round
_MAX_AROUND = 4096
#: particles of one parallel block
_BLOCK = 4096
#: the parts of an edge in :func:`coast_distance`
_PARTS = 8
#: in the table of the neighbours: behind this edge the water goes on, the mesh does not
_OPEN = -2


def shelf_elements(mesh) -> Optional[np.ndarray]:
    """The elements an iceberg cannot enter, bool ``(E,)``: those under an ice shelf, or the dry
    cells of a mesh with velocities on the cell sides.

    An element is under a shelf when its first level is not the sea surface
    (``mesh.metadata["elem_ulevels"]`` above 1) or when one of its vertices
    lies under a shelf (``mesh.metadata["node_first_layer"]`` above 0).
    ``None`` when the mesh has neither array or no such element.
    """
    if mesh.sides is not None:
        return mesh.sides.cell_levels == 0
    md = mesh.metadata or {}
    ulevels, first_layer = md.get("elem_ulevels"), md.get("node_first_layer")
    shelf = np.zeros(mesh.n_elements, dtype=bool)
    if ulevels is not None:
        shelf |= np.asarray(ulevels) > 1
    if first_layer is not None:
        nodes = np.asarray(mesh.elem_nodes)      # padded with -1
        shelf |= ((nodes >= 0) & (np.asarray(first_layer)[nodes] > 0)).any(axis=1)
    return shelf if shelf.any() else None


def water_neighbors(mesh) -> np.ndarray:
    """The element behind each edge, int32 ``(E, max_verts)``, -1 where the open water ends.

    That is :func:`kelp.core.mesh.build_elem_neighbors`, where every edge without an element is
    a coast.  A mesh with velocities on the cell sides tells more: -1 stands behind every closed
    side, also one between two wet cells, and -2 behind an open side without a cell, the open
    edge of a regional grid.  The rows of the dry cells are not used.  Both tables are kept on
    the mesh.
    """
    neighbors = build_elem_neighbors(mesh)
    sides = mesh.sides
    if sides is None:
        return neighbors
    if mesh._water_neighbors is not None:
        return mesh._water_neighbors
    neighbors = neighbors.copy()
    wet = neighbors[:sides.n_wet]
    wet[wet < 0] = _OPEN
    # the corners are SW, SE, NE, NW, so the edges between them are S, E, N, W
    wet[sides.closed_sides[sides.cell_sides[:sides.n_wet][:, [S, E, N, W]]]] = -1
    mesh._water_neighbors = neighbors
    return neighbors


def _locate(mesh, lon, lat) -> Tuple[np.ndarray, np.ndarray]:
    """The containing element (-1: none) and the nearest node of each position."""
    nodes = find_nearest_nodes(mesh, lon, lat)
    elems, _inside = find_containing_elements(mesh, lon, lat, nodes)
    return elems, nodes


def _under(mesh, shelf: Optional[np.ndarray], elems, nodes) -> np.ndarray:
    """Which positions lie under a shelf: by the element, without one by the nearest node."""
    if shelf is None:
        return np.zeros(elems.shape, dtype=bool)
    first_layer = (mesh.metadata or {}).get("node_first_layer")
    by_node = False if first_layer is None else np.asarray(first_layer)[nodes] > 0
    return np.where(elems >= 0, shelf[elems], by_node)


@njit(cache=True)
def _ring(e, elem_nodes, verts):
    """The number of vertices of element ``e``; they are put into ``verts``, as in
    :func:`kelp.core.mesh.build_elem_neighbors`."""
    nv = 0
    for nd in elem_nodes[e]:
        if nd >= 0 and not (nv > 0 and nd == verts[0]):
            verts[nv] = nd
            nv += 1
    return nv


@njit(cache=True)
def _first_edge(e, x, y, dx, dy, lon0, lat0, c, elem_nodes, nodes_lon, nodes_lat, neighbors,
                closed, verts, xs, ys, depth):
    """The first edge of the open water that the straight path from ``(x, y)`` by ``(dx, dy)``
    crosses, followed from element ``e`` on: ``(t, nx, ny, dist, behind)`` with the share ``t``
    of the path up to it (2.0: none is crossed), its unit normal out of the water, the distance
    of the start from it and what ``neighbors`` has behind it (an element, -1 or :data:`_OPEN`).
    A path through too many elements gives the share 0 and no normal.  ``verts``, ``xs``, ``ys``:
    room for the vertices of an element.

    The plane is that of longitude (times ``c``) and latitude, in degrees from ``(lon0, lat0)``,
    where the edges are straight.  The path leaves a convex element through the edge it
    reaches first; the edge ends the open water when no element lies behind it, or one whose
    ``closed`` is above ``depth``: a mask with the depth 0, or the tops of the water."""
    for _ in range(_MAX_ELEMENTS):
        nv = _ring(e, elem_nodes, verts)
        for k in range(nv):
            xs[k] = (((nodes_lon[verts[k]] - lon0 + 180.0) % 360.0) - 180.0) * c
            ys[k] = nodes_lat[verts[k]] - lat0
        area = 0.0
        for k in range(nv):
            j = (k + 1) % nv
            area += (xs[k] - xs[0]) * (ys[j] - ys[0]) - (xs[j] - xs[0]) * (ys[k] - ys[0])
        turn = 1.0 if area > 0.0 else -1.0
        best = (2.0, 0.0, 0.0, 0.0, -1)
        out = -1
        for k in range(nv):
            j = (k + 1) % nv
            nx = turn * (ys[j] - ys[k])
            ny = -turn * (xs[j] - xs[k])
            length = math.sqrt(nx * nx + ny * ny)
            if length == 0.0:
                continue
            nx /= length
            ny /= length
            speed = dx * nx + dy * ny
            if speed <= 0.0:
                continue
            dist = (xs[k] - x) * nx + (ys[k] - y) * ny
            if dist / speed < best[0]:
                best = (dist / speed, nx, ny, dist, int(neighbors[e, k]))
                out = k
        if best[0] > 1.0:
            return 2.0, 0.0, 0.0, 0.0, -1
        e = neighbors[e, out]
        if e < 0 or closed[e] > depth:
            return best
    return 0.0, 0.0, 0.0, 0.0, -1            # not followed to its end: no way along


@njit(cache=True)
def _over(ax, ay, bx, by, x, y):
    """The length of the shortest way from ``(-x, -y)`` to ``(x, y)`` over a point of the edge
    from ``a`` to ``b``: where the line to the end, mirrored at the edge if it lies on the side
    of the start, cuts the edge, or at the corner next to that."""
    ex, ey = bx - ax, by - ay
    l2 = ex * ex + ey * ey
    s = 0.0
    if l2 > 0.0:
        s0, s1 = ((-x - ax) * ex + (-y - ay) * ey) / l2, ((x - ax) * ex + (y - ay) * ey) / l2
        d0, d1 = abs((-x - ax) * ey - (-y - ay) * ex), abs((x - ax) * ey - (y - ay) * ex)
        s = (s0 * d1 + s1 * d0) / (d0 + d1) if d0 + d1 > 0.0 else s0
        s = min(max(s, 0.0), 1.0)
    px, py = ax + s * ex, ay + s * ey
    return math.sqrt((px + x) ** 2 + (py + y) ** 2) + math.sqrt((px - x) ** 2 + (py - y) ** 2)


@njit(cache=True)
def _way_round(e0, e1, lon0, lat0, lon1, lat1, elem_nodes, nodes_lon, nodes_lat, neighbors, closed,
               verts, seen):
    """Whether the water leads from element ``e0`` to ``e1`` inside the ellipse of
    :data:`WAY_ROUND`: from element to element over edges that have a point in it.  1: yes, 0: no,
    -1: ``seen`` (room for the elements and for where each was come from) is full before either
    is known."""
    if e1 < 0 or closed[e1]:
        return 0
    dlon, dlat = ((lon1 - lon0 + 180.0) % 360.0) - 180.0, lat1 - lat0
    mid_lon, mid_lat = lon0 + 0.5 * dlon, lat0 + 0.5 * dlat
    c = math.cos(mid_lat * DEG2RAD)
    x, y = 0.5 * dlon * c, 0.5 * dlat
    most = WAY_ROUND * 2.0 * math.sqrt(x * x + y * y)
    seen[0, 0], seen[1, 0] = e0, 0
    n, i = 1, -1
    while i + 1 < n:
        i += 1
        e = seen[0, i]
        if e == e1:
            return 1
        nv = _ring(e, elem_nodes, verts)
        for k in range(nv):
            f = neighbors[e, k]
            if f < 0 or closed[f]:
                continue
            a, b = verts[k], verts[(k + 1) % nv]
            ax = (((nodes_lon[a] - mid_lon + 180.0) % 360.0) - 180.0) * c
            bx = (((nodes_lon[b] - mid_lon + 180.0) % 360.0) - 180.0) * c
            if _over(ax, nodes_lat[a] - mid_lat, bx, nodes_lat[b] - mid_lat, x, y) > most:
                continue
            known = False
            for j in range(seen[1, i], n):       # none beside ``e`` was found before its own
                if seen[0, j] == f:
                    known = True
                    break
            if known:
                continue
            if n == seen.shape[1]:
                return -1
            seen[0, n], seen[1, n] = f, i
            n += 1
    return 0


@njit(parallel=True, cache=True)
def _met(lon0, lat0, lon1, lat1, elem, elem_nodes, nodes_lon, nodes_lat, neighbors, closed):
    """What each straight line meets first, whatever ways round there are; a line through more
    than :data:`_MAX_ELEMENTS` elements counts as one that meets a coast."""
    n, width = lon0.shape[0], elem_nodes.shape[1]
    met = np.zeros(n, dtype=np.int8)
    for block in prange((n + _BLOCK - 1) // _BLOCK):
        verts, xs, ys = np.empty(width, dtype=np.int64), np.empty(width), np.empty(width)
        for i in range(block * _BLOCK, min(n, (block + 1) * _BLOCK)):
            if elem[i] < 0:
                continue
            # the share of a line does not depend on the scale of the longitudes: 1
            t, _, _, _, behind = _first_edge(
                elem[i], 0.0, 0.0, ((lon1[i] - lon0[i] + 180.0) % 360.0) - 180.0,
                lat1[i] - lat0[i], lon0[i], lat0[i], 1.0, elem_nodes, nodes_lon, nodes_lat,
                neighbors, closed, verts, xs, ys, 0.0)
            if t <= 1.0:
                met[i] = OPEN if behind == _OPEN else COAST
    return met


@njit(parallel=True, cache=True)
def _around(lon0, lat0, lon1, lat1, elem0, elem1, elem_nodes, nodes_lon, nodes_lat, neighbors,
            closed):
    """:func:`_way_round` for each row, asked from the other end where it is not known from the
    first: a small basin behind a wall ends the search there.  True also when neither knows."""
    out = np.zeros(lon0.shape[0], dtype=np.bool_)
    for i in prange(lon0.shape[0]):
        rest = (elem_nodes, nodes_lon, nodes_lat, neighbors, closed,
                np.empty(elem_nodes.shape[1], dtype=np.int64),
                np.empty((2, _MAX_AROUND), dtype=np.int64))
        found = _way_round(elem0[i], elem1[i], lon0[i], lat0[i], lon1[i], lat1[i], *rest)
        if found < 0:
            found = _way_round(elem1[i], elem0[i], lon1[i], lat1[i], lon0[i], lat0[i], *rest)
        out[i] = found != 0
    return out


def stopped_on_the_way(mesh, lon0, lat0, lon1, lat1, elem0, *, neighbors, closed) -> np.ndarray:
    """Which steps from ``(lon0, lat0)`` to ``(lon1, lat1)`` lead over land.

    A step is stopped when its straight line (in longitude and latitude, as the edges) meets an
    edge that ends the water, unless the water leads from its start to its end over edges that
    each have a point inside an ellipse: the two ends are the foci, the long axis is
    :data:`WAY_ROUND` times the line.  The way itself may be somewhat longer than that.  Not
    stopped is a step over the middle of a square island less than 0.90 times as wide as the step
    is long (the way round is then up to 1.8 times the line), of a thin one across the line less
    than 1.1 times, or over a cape that reaches less than about 0.56 times that beyond the line
    (0.47 for one 0.8 times as wide).  Start and end exchanged give the same.

    Parameters
    ----------
    lon0, lat0, lon1, lat1 : float64 (n,)
        The two ends, degrees, in the frame of the mesh.
    elem0 : int (n,)
        The elements of the starts, -1: none.
    neighbors : int32 (E, max_verts)
        :func:`water_neighbors` of the mesh.
    closed : bool (E,)
        The elements that count as land.

    Returns
    -------
    int8 (n,)
        :data:`FREE`, :data:`COAST`, or :data:`OPEN` where the line comes to an open edge of the
        mesh first.  ``FREE`` also where it cannot be told: no start element, or more than 4096
        elements to look at for the way round from either end.  A line through more than 256
        elements is not followed to its end; it counts as one that meets a coast, and the way
        round decides.
    """
    table = (mesh.elem_nodes, mesh.nodes_lon, mesh.nodes_lat, neighbors, closed)
    met = _met(lon0, lat0, lon1, lat1, elem0, *table)
    i = np.flatnonzero(met)
    if i.size:
        elem1, _nodes = _locate(mesh, lon1[i], lat1[i])
        met[i[_around(lon0[i], lat0[i], lon1[i], lat1[i], elem0[i], elem1, *table)]] = FREE
    return met


def coast_distance(mesh, neighbors, closed) -> np.ndarray:
    """A lower bound of the distance from each node to the edges that end the water, float64
    ``(N,)``, straight through the unit sphere; infinite on a mesh without such an edge."""
    ends = np.where(neighbors >= 0, closed[np.maximum(neighbors, 0)], True) & ~closed[:, None]
    # the corners of an edge are those of _ring
    nodes = mesh.elem_nodes
    used = (nodes >= 0) & ((np.arange(nodes.shape[1]) == 0) | (nodes != nodes[:, :1]))
    ring = np.take_along_axis(nodes, np.argsort(~used, axis=1, kind="stable"), axis=1)
    count = used.sum(axis=1)[:, None]
    e, k = np.nonzero(ends & (np.arange(nodes.shape[1]) < count))
    if not e.size:
        return np.full(mesh.n_nodes, np.inf)
    a, b = ring[e, k], ring[e, (k + 1) % count[e, 0]]
    dlon = ((mesh.nodes_lon[b] - mesh.nodes_lon[a] + 180.0) % 360.0) - 180.0
    dlat = mesh.nodes_lat[b] - mesh.nodes_lat[a]
    share = ((np.arange(_PARTS) + 0.5) / _PARTS)[:, None]
    points = _lonlat_to_xyz((mesh.nodes_lon[a] + share * dlon).ravel(),
                            (mesh.nodes_lat[a] + share * dlat).ravel())
    # no point of an edge is farther than half a part from the middle of its part (the cosine
    # along the edge is not larger than this)
    cos = np.cos(mesh.nodes_lat[a] * DEG2RAD) + np.abs(dlat) * DEG2RAD
    half = 0.5 * float(np.hypot(dlon * cos, dlat).max()) * DEG2RAD / _PARTS
    xyz = _lonlat_to_xyz(mesh.nodes_lon, mesh.nodes_lat)
    return cKDTree(points).query(xyz, workers=get_num_threads())[0] - half


@njit(parallel=True, cache=True)
def _may_meet(mobile, lon0, lat0, lon1, lat1, node, nodes_lon, nodes_lat, distance):
    """The mobile particles whose step may come to an edge that ends the water: the distance from
    any node to those edges is at most that to the particle, plus the step, plus the rest.  So
    the answer does not depend on which ``node`` is given (-1: none, look)."""
    out = np.zeros(lon0.shape[0], dtype=np.bool_)
    for i in prange(lon0.shape[0]):
        if not mobile[i]:
            continue
        nd = node[i]
        if nd < 0:
            out[i] = True
            continue
        y0, yn = lat0[i] * DEG2RAD, nodes_lat[nd] * DEG2RAD
        c0, cn = math.cos(y0), math.cos(yn)
        dlon = (((lon1[i] - lon0[i] + 180.0) % 360.0) - 180.0) * DEG2RAD
        dlat = (lat1[i] - lat0[i]) * DEG2RAD
        across = dlon * (c0 + abs(dlat))         # the cosine along the line is not larger
        away = math.sin(0.5 * (nodes_lon[nd] - lon0[i]) * DEG2RAD)
        up = math.sin(0.5 * (yn - y0))
        out[i] = not (2.0 * math.sqrt(up * up + c0 * cn * away * away)
                      + math.sqrt(across * across + dlat * dlat) < distance[nd])
    return out


def crossed_land(before: ParticleState, after: ParticleState, mesh, *, neighbors, closed,
                 distance) -> Optional[np.ndarray]:
    """:func:`stopped_on_the_way` for the particles that moved in a step, int8 ``(P,)``, or None
    when all are free.

    Parameters
    ----------
    before, after : ParticleState
        The state before and after the step function; a particle that is not mobile in both is
        free.
    neighbors, closed
        As for :func:`stopped_on_the_way`.
    distance : float64 (N,)
        :func:`coast_distance` with the same tables: only the particles near land are looked at,
        which changes no answer.
    """
    mobile = in_set(before.status, MOBILE_STATUSES) & in_set(after.status, MOBILE_STATUSES)
    i = np.flatnonzero(_may_meet(mobile, before.lon, before.lat, after.lon, after.lat,
                                 before.nearest_node, mesh.nodes_lon, mesh.nodes_lat, distance))
    if not i.size:
        return None
    ends = before.lon[i], before.lat[i], after.lon[i], after.lat[i]
    elem0, _nodes = _locate(mesh, *ends[:2])
    met = stopped_on_the_way(mesh, *ends, elem0, neighbors=neighbors, closed=closed)
    if not met.any():
        return None
    out = np.zeros(before.n_particles, dtype=np.int8)
    out[i] = met
    return out


def left_the_mesh(before: ParticleState, after: ParticleState, mesh, *, neighbors, closed
                  ) -> np.ndarray:
    """What the particles whose step failed met first on their way, int8 ``(P,)``: :data:`OPEN`
    where the straight line to where the step tried to go (``after.tried``: its end, or the stage
    that found no water) meets an open edge of the mesh before any coast, :data:`COAST` where it
    meets a coast first, :data:`FREE` where it meets none and for every other particle.  The line
    begins at the start of the step; that of a diffusion kick where the flow ended, and a flow
    that led over land has met the coast.

    Parameters
    ----------
    before, after : ParticleState
        The state before and after the step function.
    neighbors, closed
        As for :func:`stopped_on_the_way`.
    """
    out = np.zeros(before.n_particles, dtype=np.int8)
    i = np.flatnonzero(in_set(before.status, MOBILE_STATUSES)
                       & (after.status == ParticleStatus.OUTSIDE))
    if i.size:
        lon1, lat1, lon, lat = (x[i] for x in after.tried)
        elem, _nodes = _locate(mesh, lon, lat)
        met = _met(lon, lat, lon1, lat1, elem, mesh.elem_nodes, mesh.nodes_lon, mesh.nodes_lat,
                   neighbors, closed)
        flow = before.lon[i], before.lat[i], lon, lat
        over = stopped_on_the_way(mesh, *flow, _locate(mesh, *flow[:2])[0],
                                  neighbors=neighbors, closed=closed)
        out[i] = np.where(over == COAST, COAST, met)
    return out


@njit(cache=True)
def slide_along_edge(lon, lat, elem, u, v, seconds, elem_nodes, nodes_lon, nodes_lat, neighbors,
                     closed):
    """Where icebergs come to that a coast deflects.

    The path is ``(u, v)`` times ``seconds`` from the start.  Of the part
    beyond the first edge that ends the open water, only what goes along that
    edge is kept, from the start on; it ends before a second edge.  A path
    that crosses no edge is kept whole (a later stage of the step failed).
    A path or a slide that meets an open edge of the mesh leaves it there.

    Parameters
    ----------
    lon, lat : float64 (n,)
        The positions at the step start, degrees, in the frame of the mesh.
    elem : int (n,)
        The elements that contain them.
    u, v : float64 (n,)
        The velocity of the step, m/s.
    seconds : float
        The length of the step.
    elem_nodes, nodes_lon, nodes_lat, neighbors : np.ndarray
        The mesh and :func:`water_neighbors` of it.
    closed : bool (E,)
        The elements an iceberg cannot enter (:func:`shelf_elements`).

    Returns
    -------
    lon, lat, u, v : float64 (n,)
        The end positions and the velocities that lead there.
    slid : bool (n,)
        False where less than :data:`OFF_EDGE_M` is left: the start, at rest.
    leaves : bool (n,)
        True where the way goes through an open edge: also the start, at rest, and not ``slid``.
    """
    n = lon.shape[0]
    lon1, lat1, u1, v1 = lon.copy(), lat.copy(), np.zeros(n), np.zeros(n)
    slid, leaves = np.zeros(n, dtype=np.bool_), np.zeros(n, dtype=np.bool_)
    off = OFF_EDGE_M / METERS_PER_DEG_LAT
    width = elem_nodes.shape[1]
    room = np.empty(width, dtype=np.int64), np.empty(width), np.empty(width)
    for i in range(n):
        c = max(math.cos(lat[i] * DEG2RAD), 1.0 / METERS_PER_DEG_LAT)
        dx = u[i] * seconds / METERS_PER_DEG_LAT
        dy = v[i] * seconds / METERS_PER_DEG_LAT
        if not math.isfinite(dx + dy):
            continue
        mesh = (lon[i], lat[i], c, elem_nodes, nodes_lon, nodes_lat, neighbors, closed,
                *room, 0.0)
        t, nx, ny, dist, behind = _first_edge(elem[i], 0.0, 0.0, dx, dy, *mesh)
        leaves[i] = behind == _OPEN
        x = y = 0.0
        if t <= 1.0 and not leaves[i]:
            against = dx * nx + dy * ny
            dx -= against * nx
            dy -= against * ny
            inward = max(off - dist, 0.0)
            x, y = -inward * nx, -inward * ny
            t, _, _, dist, behind = _first_edge(elem[i], x, y, dx, dy, *mesh)
            leaves[i] = behind == _OPEN
            if t <= 1.0:             # the slide ends before the second edge
                part = t * max(1.0 - off / dist, 0.0) if dist > 0.0 else 0.0
                dx *= part
                dy *= part
        if leaves[i] or math.sqrt(dx * dx + dy * dy) < off:
            continue
        x += dx
        y += dy
        lon1[i] = ((lon[i] + x / c + 180.0) % 360.0) - 180.0
        lat1[i] = lat[i] + y
        u1[i] = x * METERS_PER_DEG_LAT / seconds
        v1[i] = y * METERS_PER_DEG_LAT / seconds
        slid[i] = True
    return lon1, lat1, u1, v1, slid, leaves


@njit(parallel=True, cache=True)
def along_the_ice(lon, lat, lon1, lat1, elem, depth, top, elem_nodes, nodes_lon, nodes_lat,
                  neighbors, through):
    """Where particles come to whose straight way ends at a wall: the face of the ice, or a step
    of the bed (:mod:`kelp.engine.bed`, with the signs of the depths turned).

    The wall is the first edge on the way from ``(lon, lat)`` to ``(lon1, lat1)`` behind which the
    water begins below the particle.  Of the whole way only the part along that edge is kept,
    from the start on: the particle keeps its distance from the edge.  Where that part meets a
    second wall, the part of the whole way along the second one is taken instead; where that one
    meets a wall too, the particle is in a corner and stays.

    Parameters
    ----------
    lon, lat, lon1, lat1 : float64 (n,)
        The two ends of the step, degrees, in the frame of the mesh.
    elem : int (n,)
        The elements of the starts, -1: none.
    depth : float64 (n,)
        The depths of the particles, m.
    top : float64 (E,)
        The top of the water of every element, m (:class:`kelp.numerics.ceiling.Ceiling`).
    elem_nodes, nodes_lon, nodes_lat, neighbors : np.ndarray
        The mesh and :func:`water_neighbors` of it.
    through : float64 (n,)
        The depth at which the way along the wall is looked at: an element whose top lies below it
        is the second wall.  Infinite: there is none, only land and the edge of the mesh end the
        way.

    Returns
    -------
    lon, lat : float64 (n,)
        The new places; what lies there is not looked at.
    found : int8 (n,)
        :data:`SLID`; with the start as the place :data:`LAND_FIRST` where the line comes to land
        or to the edge of the mesh before any such edge, and :data:`NO_WAY` where it meets neither
        or no way along a wall is free.
    """
    n = lon.shape[0]
    to_lon, to_lat, found = lon.copy(), lat.copy(), np.full(n, NO_WAY, dtype=np.int8)
    off = OFF_EDGE_M / METERS_PER_DEG_LAT
    width = elem_nodes.shape[1]
    for i in prange(n):
        if elem[i] < 0:
            continue
        room = np.empty(width, dtype=np.int64), np.empty(width), np.empty(width)
        c = max(math.cos(lat[i] * DEG2RAD), 1.0 / METERS_PER_DEG_LAT)
        dx = (((lon1[i] - lon[i] + 180.0) % 360.0) - 180.0) * c
        dy = lat1[i] - lat[i]
        mesh = (lon[i], lat[i], c, elem_nodes, nodes_lon, nodes_lat, neighbors, top, *room)
        t, nx, ny, dist, behind = _first_edge(elem[i], 0.0, 0.0, dx, dy, *mesh, depth[i])
        if t > 1.0 or behind < 0:
            if t <= 1.0 and (nx != 0.0 or ny != 0.0):        # else not followed to its end
                found[i] = LAND_FIRST
            continue
        way_x, way_y, x, y = dx, dy, 0.0, 0.0
        for _ in range(2):               # along the wall, then along a second one behind it
            against = way_x * nx + way_y * ny
            dx, dy = way_x - against * nx, way_y - against * ny
            if through[i] < np.inf:
                # looked at from a little before the wall, or a particle on it would meet it again
                inward = max(off - dist, 0.0)
                x, y = x - inward * nx, y - inward * ny
            t, nx, ny, dist, behind = _first_edge(elem[i], x, y, dx, dy, *mesh, through[i])
            if t > 1.0 or behind < 0:
                break
        if t <= 1.0:
            continue
        x = lon[i] + dx / c
        # turned only over the date line: a particle that does not move keeps its bits
        to_lon[i] = x if -180.0 <= x < 180.0 else ((x + 180.0) % 360.0) - 180.0
        to_lat[i] = lat[i] + dy
        found[i] = SLID
    return to_lon, to_lat, found


@njit(cache=True)
def _unit(lon, lat):
    """The unit vector of a place in degrees."""
    lon, lat = lon * DEG2RAD, lat * DEG2RAD
    c = math.cos(lat)
    return c * math.cos(lon), c * math.sin(lon), math.sin(lat)


@njit(cache=True)
def _degrees(x, y, z):
    """Longitude in [-180, 180) and latitude of the direction ``(x, y, z)``."""
    lon = math.atan2(y, x) / DEG2RAD
    return (lon if lon < 180.0 else lon - 360.0), math.atan2(z, math.sqrt(x * x + y * y)) / DEG2RAD


@njit(cache=True)
def _first_pixel(a, x, y, z, dx, dy, dz, depth, bed, node_to_elems, node_to_elems_count,
                 elem_nodes, nodes_lon, nodes_lat):
    """The first pixel with a bed above ``depth`` on the straight way from ``(x, y, z)`` by
    ``(dx, dy, dz)``, followed from pixel ``a`` on: ``(t, nx, ny, nz, dist)`` with the share ``t``
    of the way up to it (2.0: there is none), the unit vector from the centre of the pixel before
    it to its own and the distance of the start from the plane between them.  A way through too
    many pixels gives the share 0 and no vector.

    The search takes the nearest centre, so pixel ``a`` ends towards ``b`` at the plane through
    the centre of the sphere with ``p . (b - a) = 0``.  The neighbours are the pixels that share an
    element with ``a``."""
    for _ in range(_MAX_ELEMENTS):
        ax, ay, az = _unit(nodes_lon[a], nodes_lat[a])
        best, out = (2.0, 0.0, 0.0, 0.0, 0.0), -1
        for k in range(node_to_elems_count[a]):
            for b in elem_nodes[node_to_elems[a, k]]:
                if b < 0 or b == a:
                    continue
                nx, ny, nz = _unit(nodes_lon[b], nodes_lat[b])
                nx, ny, nz = nx - ax, ny - ay, nz - az
                length = math.sqrt(nx * nx + ny * ny + nz * nz)
                nx, ny, nz = nx / length, ny / length, nz / length
                speed = dx * nx + dy * ny + dz * nz
                if speed <= 0.0:
                    continue
                dist = -(x * nx + y * ny + z * nz)
                if dist / speed < best[0]:
                    best, out = (dist / speed, nx, ny, nz, dist), b
        if best[0] > 1.0:
            return 2.0, 0.0, 0.0, 0.0, 0.0
        if bed[out] < depth:
            return best
        a = out
    return 0.0, 0.0, 0.0, 0.0, 0.0


@njit(parallel=True, cache=True)
def along_the_pixels(lon, lat, lon1, lat1, node, elem, depth, bed, node_to_elems,
                     node_to_elems_count, elem_nodes, nodes_lon, nodes_lat, neighbors):
    """:func:`along_the_ice` for a step of the bed on a mesh whose nodes are the cells: the pixels
    of a HEALPix mesh.

    The wall is the plane halfway between the centre of the last open pixel on the way and that of
    the first one whose bed lies above the particle: there the nearest node changes.  The way is
    the chord between the two ends on the unit sphere; it loses its part along the line that joins
    the two centres.  Land is looked for in longitude and latitude, as everywhere.

    Parameters
    ----------
    lon, lat, lon1, lat1 : float64 (n,)
        The two ends of the step, degrees, in the frame of the mesh.
    node, elem : int (n,)
        The nearest nodes and the elements of the starts; -1 for an element: none.
    depth : float64 (n,)
        The depths of the particles, m.
    bed : float64 (N,)
        The bed of every node, m.
    node_to_elems, node_to_elems_count, elem_nodes, nodes_lon, nodes_lat, neighbors : np.ndarray
        The mesh and :func:`water_neighbors` of it.

    Returns
    -------
    lon, lat, found
        As for :func:`along_the_ice`; the second wall is the first pixel on the way along the first
        one whose bed lies above the particle.
    """
    n = lon.shape[0]
    to_lon, to_lat, found = lon.copy(), lat.copy(), np.full(n, NO_WAY, dtype=np.int8)
    off = OFF_EDGE_M / METERS_PER_DEG_LAT * DEG2RAD
    width = elem_nodes.shape[1]
    closed = np.zeros(elem_nodes.shape[0], dtype=np.bool_)       # no element is: land only
    for i in prange(n):
        if elem[i] < 0:
            continue
        room = np.empty(width, dtype=np.int64), np.empty(width), np.empty(width)
        mesh = (bed, node_to_elems, node_to_elems_count, elem_nodes, nodes_lon, nodes_lat)
        land = (lon[i], lat[i], 1.0, elem_nodes, nodes_lon, nodes_lat, neighbors, closed, *room, 0.0)
        x, y, z = _unit(lon[i], lat[i])
        dx, dy, dz = _unit(lon1[i], lat1[i])
        dx, dy, dz = dx - x, dy - y, dz - z
        t, nx, ny, nz, dist = _first_pixel(node[i], x, y, z, dx, dy, dz, depth[i], *mesh)
        t_land, mx, my, _, _ = _first_edge(
            elem[i], 0.0, 0.0, ((lon1[i] - lon[i] + 180.0) % 360.0) - 180.0, lat1[i] - lat[i], *land)
        if t_land < t and (mx != 0.0 or my != 0.0):
            found[i] = LAND_FIRST
            continue
        if t > 1.0 or (nx == 0.0 and ny == 0.0 and nz == 0.0):
            continue
        way_x, way_y, way_z, x0, y0, z0 = dx, dy, dz, x, y, z
        for _ in range(2):               # as in along_the_ice
            against = way_x * nx + way_y * ny + way_z * nz
            dx, dy, dz = way_x - against * nx, way_y - against * ny, way_z - against * nz
            inward = max(off - dist, 0.0)
            x, y, z = x - inward * nx, y - inward * ny, z - inward * nz
            t, nx, ny, nz, dist = _first_pixel(node[i], x, y, z, dx, dy, dz, depth[i], *mesh)
            lon2, lat2 = _degrees(x0 + dx, y0 + dy, z0 + dz)
            t_land = _first_edge(elem[i], 0.0, 0.0, ((lon2 - lon[i] + 180.0) % 360.0) - 180.0,
                                 lat2 - lat[i], *land)[0]
            if t > 1.0 or t_land < t:
                break
        if min(t, t_land) <= 1.0:
            continue
        to_lon[i], to_lat[i], found[i] = lon2, lat2, SLID
    return to_lon, to_lat, found


def hold_at_coast(before: ParticleState, after: ParticleState, status0: np.ndarray,
                  reason0: np.ndarray, mesh, *, shelf: Optional[np.ndarray],
                  first: np.ndarray, seconds: float, neighbors: Optional[np.ndarray] = None,
                  crossed: Optional[np.ndarray] = None
                  ) -> Tuple[ParticleState, np.ndarray, np.ndarray]:
    """Let icebergs that ran into a coast or an ice shelf slide along it, or hold them.

    An iceberg is stopped when its step failed (``OUTSIDE``), ended under a
    shelf or led over land (``crossed``), if the step began in an element
    that is not under a shelf.  It keeps its status and reason and the depth
    0.  With the velocity
    ``after.u``, ``after.v`` of the step start it slides from the position at
    the step start (:func:`slide_along_edge`); where that leaves no motion,
    or would end in no open water, it is held there.  ``u`` and ``v`` become
    the displacement over the step, 0 for a held iceberg.  One whose way or
    slide, or the line of its step, meets an open edge of the mesh leaves: ``OUTSIDE``
    (``OUT_OF_BOUNDS``) at the step start, with the velocity of the step.

    One that starts in no element stays ``OUTSIDE``; one released
    under a shelf becomes ``OUTSIDE`` (``OUT_OF_BOUNDS``) at its release
    position in its first step.  Other particles are never changed.

    Parameters
    ----------
    before, after : ParticleState
        The state before and after the step function (reasons tracked).
    status0, reason0 : np.ndarray, shape (P,)
        Status and reason of each particle at the step start.
    mesh : Mesh
    shelf : bool (E,) or None
        :func:`shelf_elements` of the mesh.
    first : bool (P,)
        The particles in the step of their release.
    seconds : float
        The length of the step.
    neighbors : int32 (E, max_verts), optional
        :func:`water_neighbors` of the mesh; without it the table is made here, at every call
        that has an iceberg to stop.
    crossed : int8 (P,), optional
        :func:`crossed_land` of the step.

    Returns
    -------
    state : ParticleState
        ``after`` itself when nothing changes.
    held, slid : uint8 (P,)
        1 for the icebergs that stayed at the step start, and for those that slid.
    """
    berg = (status0 == ParticleStatus.SURFACED) & (reason0 == StatusReason.ICEBERG)
    failed = berg & (after.status == ParticleStatus.OUTSIDE)
    stopped = failed.copy()             # failed, led over land, or ended under a shelf
    if crossed is not None:
        stopped |= berg & (crossed != FREE)
    look = stopped                      # the icebergs whose start is looked at
    if shelf is not None:
        i = np.flatnonzero(berg & ~failed)
        stopped[i] |= _under(mesh, shelf, *_locate(mesh, after.lon[i], after.lat[i]))
        look = stopped | (berg & first)
    held, slid = np.zeros(berg.shape, dtype=np.uint8), np.zeros(berg.shape, dtype=np.uint8)
    i = np.flatnonzero(look)
    if not i.size:
        return after, held, slid
    elems, nodes = _locate(mesh, before.lon[i], before.lat[i])
    under = _under(mesh, shelf, elems, nodes)
    hold = stopped[i] & (elems >= 0) & ~under
    gone = first[i] & ~failed[i] & under
    changed = hold | gone
    if not changed.any():
        return after, held, slid

    lon, lat, z = after.lon.copy(), after.lat.copy(), after.z.copy()
    status, reason = after.status.copy(), after.failure_reason.copy()
    nearest = after.nearest_node.copy()
    elem = None if after.elem is None else after.elem.copy()     # numerics.elem_search: walk
    back, out, both = i[hold], i[gone], i[changed]
    lon[both], lat[both], nearest[both] = before.lon[both], before.lat[both], nodes[changed]
    z[back], z[out] = 0.0, before.z[out]
    status[back], reason[back] = ParticleStatus.SURFACED, StatusReason.ICEBERG
    status[out], reason[out] = ParticleStatus.OUTSIDE, StatusReason.OUT_OF_BOUNDS

    u, v = after.u.copy(), after.v.copy()
    closed = np.zeros(mesh.n_elements, dtype=bool) if shelf is None else shelf
    lon1, lat1, u1, v1, moved, leaves = slide_along_edge(
        lon[back], lat[back], elems[hold], u[back], v[back], float(seconds), mesh.elem_nodes,
        mesh.nodes_lon, mesh.nodes_lat,
        water_neighbors(mesh) if neighbors is None else neighbors, closed)
    if crossed is not None:
        leaves |= crossed[back] == OPEN
    elems1, nodes1 = _locate(mesh, lon1, lat1)
    moved &= ~leaves & (elems1 >= 0) & ~_under(mesh, shelf, elems1, nodes1)
    to, away, stay = back[moved], back[leaves], back[~(moved | leaves)]
    lon[to], lat[to], nearest[to] = lon1[moved], lat1[moved], nodes1[moved]
    if elem is not None:
        elem[both] = elems[changed]
        elem[to] = elems1[moved]
    u[to], v[to] = u1[moved], v1[moved]
    u[stay], v[stay] = 0.0, 0.0
    held[stay], slid[to] = 1, 1
    status[away], reason[away] = ParticleStatus.OUTSIDE, StatusReason.OUT_OF_BOUNDS
    return after.replace(lon=lon, lat=lat, z=z, status=status, failure_reason=reason,
                         nearest_node=nearest, elem=elem, u=u, v=v), held, slid
