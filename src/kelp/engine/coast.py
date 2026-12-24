"""Icebergs at a coast and at the front of an ice shelf.

An iceberg is a particle ``SURFACED`` with the reason ``ICEBERG``.  A passive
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

try:
    from numba import njit
except ImportError:  # pragma: no cover - the package depends on numba
    def njit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator

from ..core.geometry import DEG2RAD, METERS_PER_DEG_LAT
from ..core.mesh import build_elem_neighbors, find_containing_elements, find_nearest_nodes
from ..core.particles import ParticleState, ParticleStatus, StatusReason
from ..core.side_grid import E, N, S, W

__all__ = ["OFF_EDGE_M", "shelf_elements", "water_neighbors", "slide_along_edge", "hold_at_coast"]

#: a sliding iceberg keeps this distance from the edges, m, so that no number of slides rounds it
#: out of the mesh; a slide shorter than this is none
OFF_EDGE_M = 0.01
#: the most elements one path is followed through
_MAX_ELEMENTS = 256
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
    edge of a regional grid.  The rows of the dry cells are not used.
    """
    neighbors = build_elem_neighbors(mesh)
    sides = mesh.sides
    if sides is None:
        return neighbors
    neighbors = neighbors.copy()                 # the table itself is kept on the mesh
    wet = neighbors[:sides.n_wet]
    wet[wet < 0] = _OPEN
    # the corners are SW, SE, NE, NW, so the edges between them are S, E, N, W
    wet[sides.closed_sides[sides.cell_sides[:sides.n_wet][:, [S, E, N, W]]]] = -1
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
def _first_edge(e, x, y, dx, dy, lon0, lat0, c, elem_nodes, nodes_lon, nodes_lat, neighbors,
                closed):
    """The first edge of the open water that the straight path from ``(x, y)`` by ``(dx, dy)``
    crosses, followed from element ``e`` on: ``(t, nx, ny, dist, is_open)`` with the share ``t``
    of the path up to it (2.0: none is crossed), its unit normal out of the water, the distance
    of the start from it and whether it is an open edge of the mesh, no coast.

    The plane is that of longitude (times ``c``) and latitude, in degrees from ``(lon0, lat0)``,
    where the edges are straight.  The path leaves a convex element through the edge it
    reaches first; the edge ends the open water when no element, or one of ``closed``, lies
    behind it."""
    verts = np.empty(elem_nodes.shape[1], dtype=np.int64)
    for _ in range(_MAX_ELEMENTS):
        nv = 0                       # the ring of the vertices, as in build_elem_neighbors
        for nd in elem_nodes[e]:
            if nd >= 0 and not (nv > 0 and nd == verts[0]):
                verts[nv] = nd
                nv += 1
        xs = (((nodes_lon[verts[:nv]] - lon0 + 180.0) % 360.0) - 180.0) * c
        ys = nodes_lat[verts[:nv]] - lat0
        area = 0.0
        for k in range(nv):
            j = (k + 1) % nv
            area += (xs[k] - xs[0]) * (ys[j] - ys[0]) - (xs[j] - xs[0]) * (ys[k] - ys[0])
        turn = 1.0 if area > 0.0 else -1.0
        best = (2.0, 0.0, 0.0, 0.0, False)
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
                best = (dist / speed, nx, ny, dist, neighbors[e, k] == _OPEN)
                out = k
        if best[0] > 1.0:
            return 2.0, 0.0, 0.0, 0.0, False
        e = neighbors[e, out]
        if e < 0 or closed[e]:
            return best
    return 0.0, 0.0, 0.0, 0.0, False         # not followed to its end: no way along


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
    for i in range(n):
        c = max(math.cos(lat[i] * DEG2RAD), 1.0 / METERS_PER_DEG_LAT)
        dx = u[i] * seconds / METERS_PER_DEG_LAT
        dy = v[i] * seconds / METERS_PER_DEG_LAT
        if not math.isfinite(dx + dy):
            continue
        mesh = (lon[i], lat[i], c, elem_nodes, nodes_lon, nodes_lat, neighbors, closed)
        t, nx, ny, dist, leaves[i] = _first_edge(elem[i], 0.0, 0.0, dx, dy, *mesh)
        x = y = 0.0
        if t <= 1.0 and not leaves[i]:
            against = dx * nx + dy * ny
            dx -= against * nx
            dy -= against * ny
            inward = max(off - dist, 0.0)
            x, y = -inward * nx, -inward * ny
            t, _, _, dist, leaves[i] = _first_edge(elem[i], x, y, dx, dy, *mesh)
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


def hold_at_coast(before: ParticleState, after: ParticleState, status0: np.ndarray,
                  reason0: np.ndarray, mesh, *, shelf: Optional[np.ndarray],
                  first: np.ndarray, seconds: float, neighbors: Optional[np.ndarray] = None
                  ) -> Tuple[ParticleState, np.ndarray, np.ndarray]:
    """Let icebergs that ran into a coast or an ice shelf slide along it, or hold them.

    An iceberg is stopped when its step failed (``OUTSIDE``) or ended under a
    shelf, if the step began in an element that is not under a shelf.  It
    keeps its status and reason and the depth 0.  With the velocity
    ``after.u``, ``after.v`` of the step start it slides from the position at
    the step start (:func:`slide_along_edge`); where that leaves no motion,
    or would end in no open water, it is held there.  ``u`` and ``v`` become
    the displacement over the step, 0 for a held iceberg.  One whose way or
    slide meets an open edge of the mesh leaves: ``OUTSIDE``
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

    Returns
    -------
    state : ParticleState
        ``after`` itself when nothing changes.
    held, slid : uint8 (P,)
        1 for the icebergs that stayed at the step start, and for those that slid.
    """
    berg = (status0 == ParticleStatus.SURFACED) & (reason0 == StatusReason.ICEBERG)
    failed = berg & (after.status == ParticleStatus.OUTSIDE)
    stopped = failed.copy()             # failed, or ended under a shelf
    look = failed                       # the icebergs whose start is looked at
    if shelf is not None:
        i = np.flatnonzero(berg & ~failed)
        stopped[i] = _under(mesh, shelf, *_locate(mesh, after.lon[i], after.lat[i]))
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
    elems1, nodes1 = _locate(mesh, lon1, lat1)
    moved &= (elems1 >= 0) & ~_under(mesh, shelf, elems1, nodes1)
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
