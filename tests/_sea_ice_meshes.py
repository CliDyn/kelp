"""In-memory meshes for the sea-ice tests (no files).

Built the way the time-aware integrator tests build theirs:
``build_node_to_elems`` → ``Mesh(...)`` → ``build_search``, with the exact
nearest-node anchor switched on (the run default).

- :func:`lonlat_mesh` — a regular lon/lat patch, every rectangle split along
  its south-west to north-east diagonal into two counter-clockwise triangles;
- :func:`equator_strip_mesh` — plane strip cases on the sphere: node columns
  at longitude ``x_i / 111 120 m`` degrees and ``n_rows`` element rows
  between latitudes ``-delta`` and ``+delta``, so a particle on latitude 0
  with ``v = 0`` moves ``U * dt`` metres per step exactly (``cos 0 = 1``) and
  barycentric weights equal the plane ones (the weights are affine
  invariant);
- :func:`quad_mesh` — quads (and triangles padded with ``-1``) given by
  their vertex lists, for the Wachspress path of the dual HEALPix meshes.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from kelp.core.geometry import METERS_PER_DEG_LAT
from kelp.core.mesh import (
    Mesh,
    build_node_to_elems,
    build_search,
    set_exact_nearest,
)


def _finish(name: str, lon: np.ndarray, lat: np.ndarray,
            elem_nodes: np.ndarray) -> Mesh:
    lon = np.asarray(lon, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    elem_nodes = np.asarray(elem_nodes, dtype=np.int32)
    n_nodes = lon.shape[0]
    centre_lon = np.empty(elem_nodes.shape[0], dtype=np.float64)
    centre_lat = np.empty(elem_nodes.shape[0], dtype=np.float64)
    for e in range(elem_nodes.shape[0]):
        verts = elem_nodes[e][elem_nodes[e] >= 0]
        centre_lon[e] = lon[verts].mean()
        centre_lat[e] = lat[verts].mean()
    n2e, n2e_count = build_node_to_elems(n_nodes, elem_nodes)
    mesh = Mesh(name=name, nodes_lon=lon, nodes_lat=lat,
                depth=np.full(n_nodes, 1000.0, dtype=np.float64),
                elem_nodes=elem_nodes,
                elem_center_lon=centre_lon, elem_center_lat=centre_lat,
                node_to_elems=n2e, node_to_elems_count=n2e_count)
    build_search(mesh)
    set_exact_nearest(mesh, True)
    return mesh


def _grid_triangles(nx: int, ny: int) -> np.ndarray:
    """Two counter-clockwise triangles per rectangle of an ``nx`` x ``ny``
    node grid (row-major, x fastest), split along the SW-NE diagonal."""
    elems = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            sw = j * nx + i
            se = sw + 1
            nw = sw + nx
            ne = nw + 1
            elems.append([sw, se, ne])
            elems.append([sw, ne, nw])
    return np.asarray(elems, dtype=np.int32)


def lonlat_mesh(lon0: float, lon1: float, lat0: float, lat1: float,
                step_deg: float) -> Mesh:
    """Triangulated lon/lat patch ``[lon0, lon1] x [lat0, lat1]``."""
    nx = int(round((lon1 - lon0) / step_deg)) + 1
    ny = int(round((lat1 - lat0) / step_deg)) + 1
    xs = lon0 + step_deg * np.arange(nx, dtype=np.float64)
    ys = lat0 + step_deg * np.arange(ny, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys)
    return _finish("lonlat", gx.ravel(), gy.ravel(), _grid_triangles(nx, ny))


def equator_strip_mesh(x_nodes_m: Sequence[float], n_rows: int = 3,
                       delta_deg: float = 0.02) -> Mesh:
    """Plane strip on the equator: node column ``i`` at longitude
    ``x_nodes_m[i] / 111 120`` degrees, ``n_rows`` element rows between
    latitudes ``-delta_deg`` and ``+delta_deg``."""
    xs = np.asarray(x_nodes_m, dtype=np.float64) / METERS_PER_DEG_LAT
    ys = np.linspace(-delta_deg, delta_deg, n_rows + 1)
    gx, gy = np.meshgrid(xs, ys)
    return _finish("equator_strip", gx.ravel(), gy.ravel(),
                   _grid_triangles(xs.shape[0], ys.shape[0]))


def strip_column(mesh: Mesh, x_nodes_m: Sequence[float]) -> np.ndarray:
    """Column index ``i`` of every node of :func:`equator_strip_mesh`."""
    nx = len(x_nodes_m)
    return np.arange(mesh.n_nodes) % nx


def quad_mesh(nodes_lon: Sequence[float], nodes_lat: Sequence[float],
              elems: Sequence[Sequence[int]]) -> Mesh:
    """A mesh of quads (four vertex ids) and triangles (three ids, padded
    with ``-1``) on the given nodes."""
    rows = []
    for e in elems:
        e = list(e)
        rows.append(e + [-1] * (4 - len(e)))
    return _finish("quads", np.asarray(nodes_lon), np.asarray(nodes_lat),
                   np.asarray(rows, dtype=np.int32))
