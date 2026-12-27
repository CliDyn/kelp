"""Sigma levels that differ from node to node (``Mesh.sigma_nodes``).

A particle that is not moved through the levels by the water keeps its layer number ``s``: the
layer ``k`` plus the fraction of it that lies above the particle.  In depth it moves with the levels.
The kernels of the sigma step know one table for all nodes; on such a mesh that is ``mesh.sigma``
with ``n`` equal layers, ``1 - k / n``, and they are given the *nominal depth* ``H s / n`` in place
of the depth.  They then find layer and fraction by themselves, at the neighbours too.  This module
turns shares of the water ``p = z / H`` (0 at the surface, 1 at the bed) into ``s / n`` and back.

The levels at a point are those of the nodes of the containing element, blended with its weights
whatever ``w_interp`` is: weights that are not negative keep the levels in their order, and at the
centre of a triangle the layers are those of the model.  Outside every element they are those of the
nearest node.  The element is looked for among those of the nearest node and then among those of
their nodes: in a mesh with obtuse triangles the nearest node need not be one of its corners.

Within a step the layer number is written as a share ``q`` of the water in the column where the step
began: ``dq/dt = W / H * ratio`` with ``ratio`` the thickness (as a share) of the layer there over that
of the same layer here (:func:`carry`).  A step from a thin layer into a thick one then goes on by
metres, not by layers, and where all nodes have one table ``q`` is ``z / H`` and ``ratio`` is 1.
"""
from __future__ import annotations

from typing import NamedTuple, Tuple

import numpy as np

try:
    from numba import njit, prange
except ImportError:  # pragma: no cover
    def njit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator

    def prange(*args, **kwargs):
        return range(*args)

from .vertical_sigma import _bary_locate

__all__ = ["Columns", "carry", "columns_at", "layer", "nominal", "nominal_table"]


class Columns(NamedTuple):
    """The nodes whose levels make those of each particle."""

    nodes: np.ndarray           # (P, max_verts)
    weights: np.ndarray         # (P, max_verts)
    count: np.ndarray           # (P,), 0 for a particle left out


def nominal_table(n_levels: int) -> np.ndarray:
    """``mesh.sigma`` of a mesh with ``sigma_nodes``: ``n_levels - 1`` equal layers."""
    return 1.0 - np.arange(n_levels) / (n_levels - 1)


@njit(cache=True)
def _above(table, k, nodes, weights, count):
    """The share of the water above level ``k``.  Written with differences, so that equal tables
    give exactly their own value."""
    first = 1.0 - table[k, nodes[0]]
    p = first
    for j in range(1, count):
        p += weights[j] * ((1.0 - table[k, nodes[j]]) - first)
    return p


@njit(cache=True)
def _bracket(table, p, nodes, weights, count):
    """The layer of the share ``p`` and the shares above its two levels; the first or the last layer
    for a ``p`` outside the water."""
    last = table.shape[0] - 2
    up, k = _above(table, 0, nodes, weights, count), 0
    down = _above(table, 1, nodes, weights, count)
    while k < last and p >= down:
        k += 1
        up, down = down, _above(table, k + 1, nodes, weights, count)
    return k, up, down


@njit(cache=True)
def _locate(lon, lat, nearest, nodes_lon, nodes_lat, node_to_elems, node_to_elems_count, elem_nodes):
    """:func:`.vertical_sigma._bary_locate`, also around the nodes of the elements of ``nearest``."""
    found = _bary_locate(lon, lat, nearest, nodes_lon, nodes_lat, node_to_elems, node_to_elems_count,
                         elem_nodes)
    for k in range(node_to_elems_count[nearest]):
        for node in elem_nodes[node_to_elems[nearest, k]]:
            if found[2] > 0:
                return found
            if node >= 0 and node != nearest:
                found = _bary_locate(lon, lat, node, nodes_lon, nodes_lat, node_to_elems,
                                     node_to_elems_count, elem_nodes)
    return found


@njit(parallel=True, cache=True)
def _loop_columns(lons, lats, nearest, mask, nodes_lon, nodes_lat, node_to_elems,
                  node_to_elems_count, elem_nodes, nodes, weights, count):
    for i in prange(lons.shape[0]):
        if not mask[i]:
            continue
        verts, wts, n = _locate(lons[i], lats[i], nearest[i], nodes_lon, nodes_lat, node_to_elems,
                                node_to_elems_count, elem_nodes)
        total = 0.0
        for j in range(n):
            wts[j] = max(wts[j], 0.0)       # on an edge down to -1e-6, which could turn thin layers over
            total += wts[j]
        for j in range(n):
            nodes[i, j], weights[i, j] = verts[j], wts[j] / total
        if n == 0:
            nodes[i, 0], weights[i, 0], n = nearest[i], 1.0, 1
        count[i] = n


@njit(parallel=True, cache=True)
def _loop_nominal(table, nodes, weights, count, p, centres, out):
    n = table.shape[0] - 1
    for i in prange(p.shape[0]):
        if count[i] == 0:
            continue
        q = min(max(p[i], 0.0), 1.0)
        at = nodes[i], weights[i], count[i]
        k, up, down = _bracket(table, q, *at)
        if not centres:
            out[i] = (k + (q - up) / (down - up)) / n
            continue
        # linear between the middles of the layers, and from the outer ones to the surface and the bed
        middle = 0.5 * (up + down)
        if q < middle:
            before = 0.5 * (_above(table, k - 1, *at) + up) if k > 0 else 0.0
            s = k + 0.5 - (middle - q) / (middle - before) * (1.0 if k > 0 else 0.5)
        else:
            after = 0.5 * (down + _above(table, k + 2, *at)) if k < n - 1 else 1.0
            s = k + 0.5 + (q - middle) / (after - middle) * (1.0 if k < n - 1 else 0.5)
        out[i] = s / n


@njit(parallel=True, cache=True)
def _loop_carry(table, nodes0, weights0, count0, q, nodes1, weights1, count1, share, nominal_, ratio):
    n = table.shape[0] - 1
    for i in prange(q.shape[0]):
        if count0[i] == 0 or count1[i] == 0:
            continue
        k, up0, down0 = _bracket(table, q[i], nodes0[i], weights0[i], count0[i])
        up1 = _above(table, k, nodes1[i], weights1[i], count1[i])
        down1 = _above(table, k + 1, nodes1[i], weights1[i], count1[i])
        ratio[i] = (down0 - up0) / (down1 - up1)
        if q[i] < 0.0 or q[i] > 1.0:
            nominal_[i] = min(max(q[i], 0.0), 1.0)
            continue
        f = (q[i] - up0) / (down0 - up0)
        # the shift of the levels, so that equal tables give exactly q
        share[i] = q[i] + (1.0 - f) * (up1 - up0) + f * (down1 - down0)
        nominal_[i] = (k + f) / n


@njit(parallel=True, cache=True)
def _loop_layer(table, nodes, weights, count, p, k_out, part_out):
    for i in prange(p.shape[0]):
        if count[i] == 0:
            continue
        k, up, down = _bracket(table, p[i], nodes[i], weights[i], count[i])
        k_out[i], part_out[i] = k, down - up


def columns_at(mesh, lons, lats, nearest, mask) -> Columns:
    """The columns of the particles ``mask`` at ``lons``, ``lats`` with the nearest nodes
    ``nearest``."""
    lons, size = np.asarray(lons, dtype=np.float64), mesh.elem_nodes.shape[1]
    out = Columns(np.zeros((lons.size, size), np.int32), np.zeros((lons.size, size)),
                  np.zeros(lons.size, np.int32))
    _loop_columns(lons, np.asarray(lats, dtype=np.float64), np.asarray(nearest, dtype=np.int64),
                  np.asarray(mask), mesh.nodes_lon, mesh.nodes_lat, mesh.node_to_elems,
                  mesh.node_to_elems_count, mesh.elem_nodes, *out)
    return out


def nominal(mesh, columns: Columns, p, centres: bool = False) -> np.ndarray:
    """``s / n`` of the shares ``p`` of the water, held to 0 … 1; 0 for a particle left out.

    ``centres``: the coordinate in which a field on the middles of the layers that is linear in
    depth between them is read at its true weight (``uv_vertical: linear``)."""
    p = np.asarray(p, dtype=np.float64)
    out = np.zeros(p.size)
    _loop_nominal(mesh.sigma_nodes, *columns, p, centres, out)
    return out


def carry(mesh, start: Columns, q, here: Columns) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The level that is the share ``q`` of the column ``start``, in the column ``here``.

    Returns
    -------
    p, nominal, ratio : np.ndarray (P,)
        Its share of the water here, ``s / n``, and the thickness of its layer in ``start`` over
        that here, both as shares.  A ``q`` outside 0 … 1 comes back as it is (the clamp of the
        step follows), with the ratio of the outer layer."""
    q = np.asarray(q, dtype=np.float64)
    out = q.copy(), np.zeros(q.size), np.ones(q.size)
    _loop_carry(mesh.sigma_nodes, *start, q, *here, *out)
    return out


def layer(mesh, columns: Columns, p) -> Tuple[np.ndarray, np.ndarray]:
    """The layer that holds the share ``p`` of the water, and the share of the water it has."""
    p = np.asarray(p, dtype=np.float64)
    out = np.zeros(p.size, np.int32), np.zeros(p.size)
    _loop_layer(mesh.sigma_nodes, *columns, p, *out)
    return out
