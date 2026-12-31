"""The upper limit of the water under an ice shelf.

On a mesh with ice-shelf cavities the water of an element starts at the base
of the ice, the upper interface of its first wet layer
(``mesh.metadata["elem_ulevels"]``, counted from 1): :class:`Ceiling` holds it
in metres.  A node starts with the shallowest element around it
(``mesh.metadata["node_first_layer"]``, counted from 0); :func:`fill_above`
gives the layers above it the value of its first wet layer, so that whatever
reads a node at or above the base reads water (:func:`layers_to_fill`: not in a
run of icebergs alone).  Ask :func:`ceiling_of`, never the keys: a mesh without
cavities may have them too.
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


@dataclass(frozen=True)
class Ceiling:
    """The base of the ice over every element of a mesh with cavities."""
    top: np.ndarray        #: (E,) float64, metres, positive down; 0.0 in the open sea; infinite
                           #: where ``mode.max_levels`` keeps no wet layer: closed at every depth
    layer: np.ndarray      #: (E,) float64, thickness of the first wet layer of the element (m);
                           #: 0.0 where ``mode.max_levels`` keeps no wet layer

    @property
    def n_under(self) -> int:
        """The number of elements under ice."""
        return int(np.count_nonzero(self.top > 0.0))


def ceiling_of(mesh: Mesh) -> Optional[Ceiling]:
    """The ceiling of ``mesh``; None without cavities (no key, or every element
    starts at the first level).

    Read from the full table of levels, the one before ``mode.max_levels``
    (``mesh.metadata["sigma_full"]``).
    """
    md = getattr(mesh, "metadata", None) or {}
    ulevels = md.get("elem_ulevels")
    if ulevels is None or not (np.asarray(ulevels) > 1).any():
        return None
    first = np.asarray(ulevels) - 1
    full = md.get("sigma_full")
    z = np.abs(np.asarray(mesh.sigma if full is None else full, dtype=np.float64))
    top = z[first]
    layer = z[np.minimum(first + 1, z.size - 1)] - top
    dry = top >= abs(float(mesh.sigma[-1]))
    top[dry], layer[dry] = np.inf, 0.0
    return Ceiling(top=top, layer=layer)


def node_tops(mesh: Mesh) -> np.ndarray:
    """The base of the ice at every node of a mesh with cavities, (N,) float64, m, positive down: the shallowest
    of the elements around it, so 0.0 at the front of an ice shelf and in the open sea."""
    md = mesh.metadata
    full = md.get("sigma_full")
    z = np.abs(np.asarray(mesh.sigma if full is None else full, dtype=np.float64))
    return z[np.asarray(md["node_first_layer"])]


@njit(parallel=True, cache=True)
def _shallowest(lon, lat, elem, top, node_to_elems, node_to_elems_count, elem_nodes, nodes_lon,
                nodes_lat):
    """For points on an edge or a node, within the tolerance of the element search: the element
    with the shallowest top of those that touch the point, written over the one found, ``elem``
    (>= 0).  Only shallower neighbours are looked at.  The elements are triangles, as in every mesh
    with cavities."""
    for i in prange(lon.shape[0]):
        found = best = elem[i]
        for node in elem_nodes[found]:
            for k in range(node_to_elems_count[node]):
                e = node_to_elems[node, k]
                if top[e] < top[best] and _polygon_contains_bool(
                        nodes_lon[elem_nodes[e]], nodes_lat[elem_nodes[e]], lon[i], lat[i]):
                    best = e
        elem[i] = best


def tops_at(mesh: Mesh, ceiling: Ceiling, lon: np.ndarray, lat: np.ndarray, nearest: np.ndarray,
            mask: np.ndarray, elem: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """The top of the water at points, and the elements that contain them.

    On an edge or a node, within the tolerance of the element search, the element with the
    shallowest top of those that meet there: which one the search finds depends on their numbers.

    Parameters
    ----------
    mesh : Mesh
    ceiling : Ceiling
        Of ``mesh``.
    lon, lat : ndarray, shape (P,)
        Positions in the frame of the mesh.
    nearest : ndarray of int, shape (P,)
        Nearest nodes; read where an element is searched.
    mask : ndarray of bool, shape (P,)
        The points asked for.
    elem : ndarray of int, shape (P,), optional
        The containing elements where they are known (-1: searched); not written to.

    Returns
    -------
    (tops, elem) : ndarray float64 and int32, shape (P,)
        Metres, positive down; infinite where ``mode.max_levels`` keeps no wet layer.  Outside
        ``mask`` or in no element: 0.0 and -1.
    """
    tops = np.zeros(mask.shape[0], dtype=np.float64)
    found = np.full(mask.shape[0], -1, dtype=np.int32)
    i = np.flatnonzero(mask)
    if i.size:
        if elem is not None:
            found[i] = elem[i]
        s = i[found[i] < 0]
        if s.size:
            found[s] = find_containing_elements(mesh, lon[s], lat[s], nearest[s])[0]
        i = i[found[i] >= 0]
        k = i[ceiling.top[found[i]] > 0.0]
        if k.size:
            at = found[k]
            _shallowest(lon[k], lat[k], at, ceiling.top, mesh.node_to_elems,
                        mesh.node_to_elems_count, mesh.elem_nodes, mesh.nodes_lon, mesh.nodes_lat)
            found[k] = at
        tops[i] = ceiling.top[found[i]]
    return tops, found


def layers_to_fill(mesh: Mesh) -> Optional[np.ndarray]:
    """``first_layer`` for :func:`fill_above`, or None where a reader leaves the layers in the ice
    as the file has them: without cavities, and in a run of icebergs alone
    (``mesh.metadata["ice_as_read"]``, set by :func:`kelp.readers.load_run_mesh`).  Icebergs stay
    in the open sea, where an interpolation from node to node would take the filled values for
    water beside them."""
    md = getattr(mesh, "metadata", None) or {}
    return None if md.get("ice_as_read") else md.get("node_first_layer")


def fill_above(a: np.ndarray, first_layer: np.ndarray) -> np.ndarray:
    """A layer field with the value of the first wet layer in the ice above it.

    Parameters
    ----------
    a : ndarray, shape (K-1, N)
        One record on the nodes, never written to.
    first_layer : ndarray of int, shape (N,)
        The first wet layer of every node, counted from 0.

    Returns
    -------
    ndarray
        The same dtype: rows above ``first_layer[n]`` hold ``a[first_layer[n], n]``.
        A node whose first wet layer is not among the rows (``mode.max_levels``)
        stays as it is; ``a`` itself when there is nothing to fill.
    """
    first = np.asarray(first_layer)
    n = np.flatnonzero((first > 0) & (first < a.shape[0]))
    if n.size == 0:
        return a
    k = first[n]
    out = np.array(a, copy=True)
    out[:, n] = np.where(np.arange(a.shape[0])[:, None] < k, a[k, n], a[:, n])
    return out
