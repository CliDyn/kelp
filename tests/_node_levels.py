"""Sigma levels that differ from node to node: the rule of ``SIGMA_GENERALIZED``, a strip of triangles
with them, and the flow of a stream function on it."""
from __future__ import annotations

import numpy as np

from kelp.core.io import VelocityField
from kelp.core.mesh import Mesh, build_node_to_elems, build_search
from kelp.core.particles import make_state
from kelp.numerics.integrators import euler_step, rk2_step, rk4_step
from kelp.numerics.sigma_nodes import nominal_table

M = 111120.0
STEP = {"euler": euler_step, "rk2": rk2_step, "rk4": rk4_step}


def generalized(h, n=20, upper=8, lower=4, thick=5.0):
    """``siglev (n + 1, N)``, 0 at the surface to -1 at the bed, as ``mod_setup.F`` makes it: ``upper``
    layers of ``thick`` metres at the surface, ``lower`` of them at the bed, equal ones between."""
    h = np.asarray(h, float)
    middle = (h - (upper + lower) * thick) / (n - upper - lower)
    layers = np.where((np.arange(n) < upper) | (np.arange(n) >= n - lower), thick, middle[:, None]).T
    p = np.concatenate([np.zeros((1, h.size)), np.cumsum(layers, 0)]) / h
    p[-1] = 1.0
    return -p


def strip(x, bed, *, rows=5, dy=None, table=generalized, x0=0.0):
    """A mesh of ``rows`` rows of nodes at ``x`` metres from the longitude ``x0``, around the equator;
    ``bed(x)`` metres deep and with the levels ``table(h)``.  ``table`` an array: one for all."""
    dy = (x[1] - x[0]) if dy is None else dy
    lon, lat = (a.ravel() for a in np.meshgrid(x0 + x / M, dy / M * (np.arange(rows) - (rows - 1) / 2)))
    nx = x.size
    k = (np.arange(nx - 1) + nx * np.arange(rows - 1)[:, None]).ravel()
    tri = np.concatenate([np.stack([k, k + 1, k + nx + 1], 1), np.stack([k, k + nx + 1, k + nx], 1)]).astype(np.int32)
    h = np.tile(np.asarray(bed(x), float), rows)
    n2e, count = build_node_to_elems(lon.size, tri)
    one = isinstance(table, np.ndarray)
    levels = None if one else np.ascontiguousarray(1.0 + table(h))
    mesh = Mesh("strip", lon, lat, h, tri, lon[tri].mean(1), lat[tri].mean(1), n2e, count,
                sigma=1.0 + table if one else nominal_table(levels.shape[0]), vertical_coord="sigma",
                sigma_nodes=levels)
    build_search(mesh)
    return mesh


def field(mesh, u, w=0.0, eta=0.0, **more):
    """A record: ``u`` per layer and element, ``w`` positive down per level and node."""
    k = mesh.sigma.size
    u = np.broadcast_to(u, (k - 1, mesh.n_elements)).astype(float)
    return VelocityField(u=u.copy(), v=np.zeros_like(u),
                         w=np.broadcast_to(w, (k, mesh.n_nodes)).astype(float).copy(),
                         eta=np.broadcast_to(eta, mesh.n_nodes).astype(float).copy(), uv_layout="element", **more)


def particles(x, z, y=0.0):
    x = np.atleast_1d(np.asarray(x, float))
    return make_state(x / M, np.broadcast_to(np.asarray(y, float) / M, x.size).copy(),
                      np.broadcast_to(np.asarray(z, float), x.size).copy())


def stream(mesh, psi):
    """``(u, w)`` of the transports ``psi(k, x)`` (m2/s) above every level, along x: ``u`` such that
    the layer of an element, ``D1 DZ1`` thick, carries them, ``w`` by the sum over the layers that
    ``vertvl_edge.F`` makes for the water that leaves the cell around a node."""
    tri, x = mesh.elem_nodes, mesh.nodes_lon * M
    y, share = mesh.nodes_lat * M, 1.0 - mesh.sigma_nodes
    xc = x[tri].mean(1)
    carried = np.diff(np.array([psi(k, xc) for k in range(share.shape[0])]), axis=0)
    thick = mesh.depth[tri].mean(1) * np.diff(share[:, tri].mean(2), axis=0)
    out, area = np.zeros((share.shape[0] - 1, mesh.n_nodes)), np.zeros(mesh.n_nodes)
    for j in range(3):
        a, b = tri[:, (j + 1) % 3], tri[:, (j + 2) % 3]
        # half the opposite side (counted anticlockwise), seen along x, is the border of the part of the cell in the triangle
        np.add.at(out.T, tri[:, j], (carried * 0.5 * (y[b] - y[a])).T)
        np.add.at(area, tri[:, j], 0.5 * np.abs((x[a] - x[tri[:, j]]) * (y[b] - y[tri[:, j]])
                                                - (x[b] - x[tri[:, j]]) * (y[a] - y[tri[:, j]])) / 3)
    w = np.concatenate([np.zeros((1, mesh.n_nodes)), -np.cumsum(out / area, 0)])
    return carried / thick, w
