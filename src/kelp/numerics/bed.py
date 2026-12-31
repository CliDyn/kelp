"""The bed of the cell that holds a particle, on a mesh of z-levels.

The only place that says how deep the water is at a particle.  A cell is an
element of the mesh, or a node where the reader says that the node is the cell
(``mesh.metadata["node_is_cell"]``: the pixels of a HEALPix mesh).  The bed of
an element is ``mesh.metadata["elem_bed"]``; without it the shallowest of its
nodes, below which a part of its corners would be rock.

At exactly the depth of a level a particle is in the layer below it
(:func:`kelp.numerics.vertical.find_layer`), which beside a step of the bed is
rock in the element of the particle and water at its nearest node.  So the bed
of an element is the last number above it.  A node needs none of this: there
the layers end at its own depth.

A bottom cell of FESOM2 can reach below the lower level of its layer.  The
velocities end at that level, and so does the bed here.

Ask :func:`bed_of`, never the keys.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

try:
    from numba import njit, prange
except ImportError:  # pragma: no cover - the package depends on numba
    prange = range

    def njit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator

from ..core.mesh import Mesh, _polygon_contains_bool, find_containing_elements

#: a bed this close to a level, relative, is on it: rounded to single precision in a file
_ON_A_LEVEL = 1e-6


@dataclass(frozen=True)
class CellBed:
    """The bed of every cell of a mesh of z-levels."""
    depth: np.ndarray      #: (E,) float64, with ``of_node`` (N,): the deepest a particle can be
                           #: in the cell, metres, positive down
    of_node: bool          #: the node is the cell


def bed_of(mesh: Mesh) -> Optional[CellBed]:
    """The bed of the cells of ``mesh``; None on sigma layers, with velocities on the cell sides
    and without levels.

    The levels are those of the full table, the one before ``mode.max_levels``
    (``mesh.metadata["sigma_full"]``).
    """
    md = getattr(mesh, "metadata", None) or {}
    full = md.get("sigma_full")
    levels = np.abs(np.asarray(mesh.sigma if full is None else full, dtype=np.float64))
    if mesh.sides is not None or mesh.vertical_coord != "zlevel" or levels.size < 2:
        return None
    if md.get("node_is_cell"):
        return CellBed(depth=np.array(mesh.depth, dtype=np.float64), of_node=True)
    bed = md.get("elem_bed")
    if bed is None:
        nodes = np.asarray(mesh.elem_nodes)
        bed = np.where(nodes >= 0, np.asarray(mesh.depth, dtype=np.float64)[nodes], np.inf).min(axis=1)
    bed = np.abs(np.asarray(bed, dtype=np.float64))
    below = np.clip(np.searchsorted(levels, bed), 1, levels.size - 1)
    near = np.where(bed - levels[below - 1] < levels[below] - bed, levels[below - 1], levels[below])
    bed = np.where(np.abs(bed - near) <= _ON_A_LEVEL * near, near, bed)
    last = md.get("elem_last_layer")
    if last is not None:
        bed = np.minimum(bed, levels[np.minimum(np.asarray(last) + 1, levels.size - 1)])
    return CellBed(depth=np.where(bed > 0.0, np.nextafter(bed, 0.0), 0.0), of_node=False)


@njit(cache=True)
def _ring(elem_nodes, e):
    """The nodes of element ``e`` without the padding of a triangle among quads."""
    nodes = elem_nodes[e]
    if nodes.shape[0] == 4 and (nodes[3] < 0 or nodes[3] == nodes[0]):
        return nodes[:3]
    return nodes


@njit(parallel=True, cache=True)
def _deepest(lon, lat, elem, bed, node_to_elems, node_to_elems_count, elem_nodes, nodes_lon,
             nodes_lat):
    """For points on an edge or a node, within the tolerance of the element search: the element
    with the deepest bed of those that touch the point, written over the one found, ``elem``
    (>= 0).  Only deeper neighbours are looked at."""
    for i in prange(lon.shape[0]):
        found = best = elem[i]
        for node in _ring(elem_nodes, found):
            for k in range(node_to_elems_count[node]):
                e = node_to_elems[node, k]
                if bed[e] > bed[best]:
                    ring = _ring(elem_nodes, e)
                    if _polygon_contains_bool(nodes_lon[ring], nodes_lat[ring], lon[i], lat[i]):
                        best = e
        elem[i] = best


@njit(parallel=True, cache=True)
def _look_up(mask, elem, z, bed, beds, cells):
    """Write the cells ``elem`` and their beds where ``mask``; which points are to be searched (1: no
    cell) and which to be looked at for a deeper one (2: on or below the bed)."""
    todo = np.zeros(mask.shape[0], dtype=np.int8)
    for i in prange(mask.shape[0]):
        if mask[i]:
            e = elem[i]
            if e < 0:
                todo[i] = 1
            else:
                cells[i], beds[i] = e, bed[e]
                if z[i] >= bed[e]:
                    todo[i] = 2
    return todo


def beds_at(mesh: Mesh, bed: CellBed, lon: np.ndarray, lat: np.ndarray, nearest: np.ndarray,
            mask: np.ndarray, *, z: Optional[np.ndarray] = None,
            elem: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """The bed at points, and the cells that hold them.

    On an edge or a node, within the tolerance of the element search, the deepest bed of the
    elements that meet there: which one a search finds depends on their numbers.

    Parameters
    ----------
    mesh : Mesh
    bed : CellBed
        Of ``mesh``.
    lon, lat : ndarray, shape (P,)
        Positions in the frame of the mesh.
    nearest : ndarray of int, shape (P,)
        Nearest nodes; read where an element is searched and where the node is the cell (-1: no
        cell).
    mask : ndarray of bool, shape (P,)
        The points asked for.
    z : ndarray, shape (P,), optional
        Depths of the points.  With them the elements that meet at a point are looked at only
        where it lies on or below the bed of the one found: that costs nothing in open water, and
        a point on the bed or below it gets the same bed as without them.
    elem : ndarray of int, shape (P,), optional
        The containing elements where they are known (-1: searched); not written to.  Not read
        where the node is the cell.

    Returns
    -------
    (beds, cells) : ndarray float64 and int32, shape (P,)
        Metres, positive down, and the cells whose beds these are: elements, or nodes with
        ``bed.of_node``.  Outside ``mask`` or in no cell: infinite and -1.
    """
    n = mask.shape[0]
    beds, cells = np.full(n, np.inf), np.full(n, -1, dtype=np.int32)
    if z is None:
        z = np.full(n, np.inf)
    known = nearest if bed.of_node else elem if elem is not None else cells.copy()
    todo = _look_up(mask, known, z, bed.depth, beds, cells)
    if bed.of_node or not todo.any():
        return beds, cells
    i = np.flatnonzero(todo == 1)
    if i.size:
        at = np.asarray(find_containing_elements(mesh, lon[i], lat[i], nearest[i])[0], dtype=np.int32)
        cells[i], beds[i] = at, np.where(at >= 0, bed.depth[at], np.inf)
        todo[i] = np.where((at >= 0) & (z[i] >= beds[i]), 2, 0)
    i = np.flatnonzero(todo == 2)
    if i.size:
        at = cells[i]
        _deepest(lon[i], lat[i], at, bed.depth, mesh.node_to_elems, mesh.node_to_elems_count,
                 mesh.elem_nodes, mesh.nodes_lon, mesh.nodes_lat)
        cells[i], beds[i] = at, bed.depth[at]
    return beds, cells


def shallowest_around(mesh: Mesh, bed: CellBed) -> np.ndarray:
    """Float64 ``(N,)``: the shallowest bed among the elements in which the search from this nearest
    node (:func:`kelp.core.mesh.find_containing_elements`) can find a point: those that touch the
    node, and the elements around these.  A particle above it lies on no bed, whichever its element
    is.  Where the node is the cell, the bed of the node."""
    if bed.of_node:
        return bed.depth
    nodes = np.asarray(mesh.elem_nodes)
    valid = nodes >= 0
    of_elem = bed.depth
    for _ in range(2):
        out = np.full(mesh.n_nodes, np.inf)
        for corner, there in zip(nodes.T, valid.T):
            np.minimum.at(out, corner[there], of_elem[there])
        of_elem = np.where(valid, out[nodes], np.inf).min(axis=1)
    return out
