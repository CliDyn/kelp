"""Averages of the ocean output over the depth range ``[0, D]`` of a particle.

A particle with a draft feels the current of the whole column down to its
keel.  Three evaluations at given positions, each with a depth ``D`` of its
own:

- :func:`column_uv`: the velocity of the top layer and the *anomaly*, the mean
  over ``[0, D]`` minus the top layer.  The mean is formed on every member of
  the run's own stencil (nodes of the containing element, or elements around
  the nearest node) and then interpolated as the run interpolates one layer.
  Below the bed of a member the velocity is zero.  A column that is uniform
  down to ``D`` gives an anomaly of exactly zero.  With ``at_depth`` the
  velocity of the layer that holds ``D`` takes the place of the mean; where
  ``D`` lies below the bed of a member, that of its last wet layer;
- :func:`column_top_uv`: the velocity of the top layer alone (also 2-D fields);
- :func:`column_scalar_mean`: the mean of a node scalar, or of a quadratic of
  it that is cut at zero.  Below the bed the last wet value of the node holds.

On a mesh with velocities on the cell sides (``mesh.sides``) the one member of
every stencil is the cell that contains the point.  The velocity of a layer is
that of the 3-D step in this layer (Delandmeter and van Sebille 2019), weighted
with the thicknesses of the sides and of the cell, so no layer flows through a
side that is closed there.  Layers that follow the bottom have thicknesses of their own in every cell:
each particle has the table of its cell.  Where the layers move (``stretch``) the table stays that
of the layers at rest: the depth asked for is divided by the stretch ``J`` of the cell at the
instant, and the transports the kernel blends are divided by it after the blend.

Values on the levels (``ColumnTable.line``) are joined by straight lines, as in the step
(:mod:`kelp.numerics.vertical_uv`): the mean is the integral of the line, the last wet level of a
column holds down to its bed, and the top is the value of the first level.

On sigma layers the table is one of shares of the water, 0 at the surface and 1 at the bed, and the depth
asked for is divided by the depth of the water at the particle: every member of the stencil gives the
layers of that one column, as in the step.  Where the levels differ from node to node each particle has
the table of its place (:mod:`kelp.numerics.sigma_nodes`).

Where the column of a node, an element or a cell ends is in a :class:`ColumnTable`.
The last wet layer reaches the bed, which may lie above or below the lower
interface of that layer (partial bottom cells).

The anchors, stencils, weights, plane fits and time blends are those of the
kernels of :mod:`kelp.numerics.interpolate` and :mod:`kelp.numerics.ice_drift`.
Every particle is computed on its own, so the result does not depend on the
number of threads.
"""
from __future__ import annotations

import copy
import math
from typing import NamedTuple, Optional, Tuple

import numpy as np

try:
    from numba import njit, prange
except ImportError:  # pragma: no cover - the package depends on numba
    def njit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator

    def prange(*args, **kwargs):
        return range(*args)

from ..core.mesh import _find_containing_element_local, _require_node_xyz, find_nearest_nodes
from .ice_drift import _stencil
from .integrators import _exact_nearest_on, _fused_site_anchor, _mesh_gh_args
from .interpolate import _leastsq_plane, _tinterp_point_uv
from .sampling import _last_wet_layer
from .side_velocity import (_ABSENT, _interp_side_core, _side_mesh_args, cell_floor, locate_cells,
                            one_record)


class ColumnTable(NamedTuple):
    """Where the water column of every carrier (node, element or cell) ends."""
    z: np.ndarray      #: float64 (K,): the interfaces in use, m, positive down; or (P, K), those
                       #: of each particle
    last: np.ndarray   #: int32 (C,): the last wet layer, 0-based, at most the last layer read;
                       #: -1 in a dry cell
    bed: np.ndarray    #: float64 (C,): the depth where that layer ends, m
    line: bool = False  #: the values are those of the levels ``z``, and ``last`` is the last wet level


def column_table(mesh, layout: str, n_layers: int, *, depths: bool = True,
                 placement: str = "layer") -> ColumnTable:
    """The columns of the nodes, the elements or the cells of a mesh.

    Parameters
    ----------
    mesh : Mesh
    layout : str
        ``"node"`` or ``"element"``, where the averaged field lives.  With
        ``mesh.sides`` it does not matter: currents and scalars have the
        columns of the cells.
    n_layers : int
        Number of layers read (fewer than the mesh has under
        ``mode.max_levels``).  A column that goes on below them ends at the
        lower interface of the last one.
    depths : bool
        False: only the layer at the bed will be asked for (``depth`` infinite with
        ``at_depth``).  With ``mesh.sides`` the interfaces are then numbers, not metres, so the
        layers may lie at other depths in every cell.
    placement : str
        ``"level"``: the values lie on the levels and ``n_layers`` counts these (nodes of
        z-level meshes only).  Every other ``VelocityField.uv_vertical``: on the layers; those
        that the step reads as a line through the layer centres too, for they are means over the
        layers, which a mean over a depth adds up.

    Returns
    -------
    ColumnTable

    Notes
    -----
    Nodes: the last wet layer of :func:`kelp.numerics.sampling._last_wet_layer`
    and the bed ``mesh.depth``.  Elements: ``mesh.metadata["elem_last_layer"]``
    and ``["elem_bed"]``; without one of them the smallest value of the
    element's vertices.  Cells: ``mesh.sides.cell_levels`` and the floor
    :func:`kelp.numerics.side_velocity.cell_floor`, all layers.  Sigma
    meshes: every column has all the layers, and the table is one of shares of the
    water depth, 0 at the surface and 1 at the bed.  Levels: the last wet one and
    the bed of :func:`kelp.numerics.vertical_uv.depth_points`.
    """
    if placement == "level":
        from .vertical_uv import depth_points
        points = depth_points(mesh, "level", layout)
        last, bed = np.minimum(points.last, n_layers - 1), points.bed
        # a column that goes on below the levels read ends at the last of them
        whole = (mesh.metadata or {}).get("sigma_full")
        whole = mesh.sigma if whole is None else whole
        if len(whole) > n_layers:
            bed = np.where(bed >= abs(float(whole[n_layers])), np.minimum(bed, points.p[n_layers - 1]), bed)
        return ColumnTable(z=np.array(points.p[:n_layers]), last=last.astype(np.int32),
                           bed=np.array(bed), line=True)
    if mesh.sides is not None:
        vertical = mesh.sides.vertical
        # layers of each cell its own: their numbers, till _of_cells takes the depths at the points
        own = vertical.interfaces.ndim == 2
        axis = np.arange(vertical.n_layers + 1) if own or not depths else vertical.interfaces
        return ColumnTable(z=np.array(axis, dtype=np.float64),
                           last=(mesh.sides.cell_levels - 1).astype(np.int32),
                           bed=cell_floor(mesh, np.arange(mesh.n_elements), True))
    if layout not in ("node", "element"):
        raise ValueError(f"layout must be 'node' or 'element', got {layout!r}")
    if n_layers < 1:
        raise ValueError(f"n_layers must be >= 1, got {n_layers}")
    if mesh.vertical_coord == "sigma":
        n_columns = mesh.n_elements if layout == "element" else mesh.n_nodes
        return ColumnTable(z=1.0 - np.asarray(mesh.sigma, dtype=np.float64),
                           last=np.full(n_columns, n_layers - 1, dtype=np.int32),
                           bed=np.ones(n_columns))
    metadata = mesh.metadata or {}
    z = np.array(mesh.z_levels, dtype=np.float64)
    # counted on the uncut level table, so that a column which goes on below
    # the layers read is told from one that ends in the last of them
    whole = mesh
    if metadata.get("sigma_full") is not None:
        whole = copy.copy(mesh)
        whole.sigma = metadata["sigma_full"]
    last = _last_wet_layer(whole)
    bed = np.array(mesh.depth, dtype=np.float64)
    if layout == "element":
        nodes = np.asarray(mesh.elem_nodes)

        def shallowest(of_node, pad):
            return np.where(nodes >= 0, of_node[nodes], pad).min(axis=1)

        declared = metadata.get("elem_last_layer")
        last = shallowest(last, last.max()) if declared is None else np.asarray(declared)
        declared = metadata.get("elem_bed")
        bed = (shallowest(bed, np.inf) if declared is None
               else np.array(declared, dtype=np.float64))
    deeper = last > n_layers - 1
    if deeper.any():
        last = np.where(deeper, n_layers - 1, last)
        bed = np.where(deeper, np.minimum(bed, z[n_layers]), bed)
    return ColumnTable(z=z, last=last.astype(np.int32), bed=bed)


@njit(cache=True)
def _member_column(c, depth, at_depth, z, last, bed, line, u_a, v_a, u_b, v_b, u_t, v_t, alpha0,
                   alpha):
    """The top layer of carrier ``c`` and the mean over ``[0, depth]`` (with
    ``at_depth`` the layer that holds ``depth``) minus it, at the stage time:
    ``(u0, v0, du, dv)``.

    The differences from the top layer are summed, not the values: equal
    layers give exactly zero.  Only layers that begin above ``depth`` and the
    bed are read; the part of ``[0, depth]`` below the bed is at rest.  With ``line`` the
    values are those of the levels ``z`` and the differences follow the line through them.
    """
    u0, v0 = _tinterp_point_uv(u_a, v_a, u_b, v_b, u_t, v_t, 0, c, alpha0, alpha)
    if not depth > 0.0:
        return u0, v0, 0.0, 0.0
    b = bed[c]
    m = last[c]
    if line:
        end = depth if at_depth else min(b, depth)
        su = 0.0
        sv = 0.0
        du = 0.0                     # the difference at the upper end of the segment
        dv = 0.0
        for k in range(m):
            o = min(z[k + 1], end) - z[k]
            if o <= 0.0:
                break
            part = o / (z[k + 1] - z[k])
            uk, vk = _tinterp_point_uv(u_a, v_a, u_b, v_b, u_t, v_t, k + 1, c, alpha0, alpha)
            eu = du + part * (uk - u0 - du)
            ev = dv + part * (vk - v0 - dv)
            su += 0.5 * o * (du + eu)
            sv += 0.5 * o * (dv + ev)
            du = eu
            dv = ev
        if at_depth:
            return u0, v0, du, dv
        if end > z[m]:               # the last wet level holds down to the bed
            su += (end - z[m]) * du
            sv += (end - z[m]) * dv
        if depth > b:
            su += (depth - b) * (0.0 - u0)
            sv += (depth - b) * (0.0 - v0)
        return u0, v0, su / depth, sv / depth
    if at_depth:
        k = 0                        # a depth on an interface is in the layer above it
        while k < m and z[k + 1] < depth:
            k += 1
        uk, vk = _tinterp_point_uv(u_a, v_a, u_b, v_b, u_t, v_t, k, c, alpha0, alpha)
        return u0, v0, uk - u0, vk - v0
    wet = min(b, depth)
    su = 0.0
    sv = 0.0
    for k in range(1, m + 1):
        # the last wet layer reaches the bed, above or below its interface
        o = (wet if k == m else min(z[k + 1], wet)) - z[k]
        if o <= 0.0:
            break
        uk, vk = _tinterp_point_uv(u_a, v_a, u_b, v_b, u_t, v_t, k, c, alpha0, alpha)
        su += o * (uk - u0)
        sv += o * (vk - v0)
    if depth > b:
        su += (depth - b) * (0.0 - u0)
        sv += (depth - b) * (0.0 - v0)
    return u0, v0, su / depth, sv / depth


@njit(parallel=True, cache=True)
def _loop_column_uv_node(
    lons, lats, depths, at_depth, sel,
    gh_offsets, gh_node_ids, gh_cell_size, gh_lon_min, gh_lat_min,
    gh_nx, gh_ny, gh_wrap_lon, gh_far_rows,
    node_to_elems, node_to_elems_count, elem_nodes, nodes_lon, nodes_lat, node_xyz, exact,
    r_earth, z, last, bed, line, u_a, v_a, u_b, v_b, u_t, v_t, alpha0, alpha,
    u_top, v_top, u_anom, v_anom, ok,
):
    """Node values, the weights of the containing element."""
    for i in prange(lons.shape[0]):
        if not sel[i]:
            continue
        zi = z[i] if z.shape[0] > 1 else z[0]
        nn = _fused_site_anchor(
            lons[i], lats[i], gh_offsets, gh_node_ids, gh_cell_size, gh_lon_min, gh_lat_min,
            gh_nx, gh_ny, gh_wrap_lon, nodes_lon, nodes_lat, node_xyz, exact, gh_far_rows)
        elem, verts, nv, w = _stencil(lons[i], lats[i], nn, node_to_elems, node_to_elems_count,
                                      elem_nodes, nodes_lon, nodes_lat, r_earth)
        if elem < 0:
            continue
        ut = 0.0
        vt = 0.0
        ud = 0.0
        vd = 0.0
        for j in range(nv):
            u0, v0, du, dv = _member_column(verts[j], depths[i], at_depth, zi, last, bed, line,
                                            u_a, v_a, u_b, v_b, u_t, v_t, alpha0, alpha)
            ut += w[j] * u0
            vt += w[j] * v0
            ud += w[j] * du
            vd += w[j] * dv
        u_top[i] = ut
        v_top[i] = vt
        u_anom[i] = ud + 0.0         # never -0.0
        v_anom[i] = vd + 0.0
        ok[i] = 1.0


@njit(parallel=True, cache=True)
def _loop_column_uv_elem(
    lons, lats, depths, at_depth, sel,
    gh_offsets, gh_node_ids, gh_cell_size, gh_lon_min, gh_lat_min,
    gh_nx, gh_ny, gh_wrap_lon, gh_far_rows,
    node_to_elems, node_to_elems_count, elem_nodes, nodes_lon, nodes_lat, node_xyz, exact,
    elem_center_lon, elem_center_lat, z, last, bed, line,
    u_a, v_a, u_b, v_b, u_t, v_t, alpha0, alpha,
    u_top, v_top, u_anom, v_anom, ok,
):
    """Element values, the plane fit around the nearest node; where it cannot
    be made, the element that contains the point."""
    # the members of a fit in their own order: member j is column j
    order = np.arange(node_to_elems.shape[1]).reshape(1, -1)
    for i in prange(lons.shape[0]):
        if not sel[i]:
            continue
        x = lons[i]
        y = lats[i]
        zi = z[i] if z.shape[0] > 1 else z[0]
        nn = _fused_site_anchor(
            x, y, gh_offsets, gh_node_ids, gh_cell_size, gh_lon_min, gh_lat_min,
            gh_nx, gh_ny, gh_wrap_lon, nodes_lon, nodes_lat, node_xyz, exact, gh_far_rows)
        n = node_to_elems_count[nn]
        val = np.empty((6, n))       # the rows: centre lon, lat; top u, v; anomaly u, v
        for j in range(n):
            e = node_to_elems[nn, j]
            val[0, j] = elem_center_lon[e]
            val[1, j] = elem_center_lat[e]
            val[2, j], val[3, j], val[4, j], val[5, j] = _member_column(
                e, depths[i], at_depth, zi, last, bed, line, u_a, v_a, u_b, v_b, u_t, v_t, alpha0, alpha)
        count = node_to_elems_count[nn:nn + 1]
        ut, vt, fit = _leastsq_plane(x, y, 0, 1.0, count, order, val[0], val[1], val[2], val[3])
        if fit:
            ud, vd, _ = _leastsq_plane(x, y, 0, 1.0, count, order, val[0], val[1], val[4], val[5])
        else:
            own, inside = _find_containing_element_local(
                x, y, nn, node_to_elems, node_to_elems_count, elem_nodes, nodes_lon, nodes_lat)
            if not inside:
                continue
            ut, vt, ud, vd = _member_column(own, depths[i], at_depth, zi, last, bed, line,
                                            u_a, v_a, u_b, v_b, u_t, v_t, alpha0, alpha)
        u_top[i] = ut
        v_top[i] = vt
        u_anom[i] = ud + 0.0         # never -0.0
        v_anom[i] = vd + 0.0
        ok[i] = 1.0


@njit(cache=True)
def _side_layers(x, y, e, side, u, ends, out_u, out_v):
    """The velocity of one record at a point of cell ``e`` in its first layers, as many as
    ``out_u`` and ``out_v`` ``(n, 1)`` hold; ``u`` are the speeds on the sides.  With ``ends``
    only the first and the last of these layers are computed, the others keep what they hold."""
    for k in range(out_u.shape[0]):
        if ends and 0 < k < out_u.shape[0] - 1:
            continue
        out_u[k, 0], out_v[k, 0], _, _ = _interp_side_core(x, y, float(k), 0, e, 1.0, *side,
                                                           one_record(u), one_record(_ABSENT))


@njit(parallel=True, cache=True)
def _loop_column_uv_side(
    lons, lats, depths, at_depth, sel,
    gh_offsets, gh_node_ids, gh_cell_size, gh_lon_min, gh_lat_min,
    gh_nx, gh_ny, gh_wrap_lon, gh_far_rows,
    node_to_elems, node_to_elems_count, elem_nodes, nodes_lon, nodes_lat, node_xyz, exact,
    side, z, last, bed, line, u_a, u_b, u_t, alpha0, alpha, u_top, v_top, u_anom, v_anom, ok,
):
    """Speeds on the sides of the cells: the velocities at the point in the layers the depth
    reaches are the one column of its cell."""
    for i in prange(lons.shape[0]):
        if not sel[i]:
            continue
        x = lons[i]
        y = lats[i]
        nn = _fused_site_anchor(
            x, y, gh_offsets, gh_node_ids, gh_cell_size, gh_lon_min, gh_lat_min,
            gh_nx, gh_ny, gh_wrap_lon, nodes_lon, nodes_lat, node_xyz, exact, gh_far_rows)
        e, inside = _find_containing_element_local(
            x, y, nn, node_to_elems, node_to_elems_count, elem_nodes, nodes_lon, nodes_lat)
        if not inside:
            continue
        zi = z[i] if z.shape[0] > 1 else z[0]
        n = 1
        if depths[i] > 0.0:          # else the table is not read
            while n <= last[e] and zi[n] < depths[i]:
                n += 1
        # the records u_a, v_a, u_b, v_b, u_t, v_t; one without a weight stays 0
        # with at_depth only the top layer and the layer that holds the depth (n - 1) are read
        val = np.zeros((6, n, 1))
        if alpha < 1.0:
            _side_layers(x, y, e, side, u_a, at_depth, val[0], val[1])
            if alpha0 > 0.0:
                _side_layers(x, y, e, side, u_b, at_depth, val[2], val[3])
        if alpha > 0.0:
            _side_layers(x, y, e, side, u_t, at_depth, val[4], val[5])
        ut, vt, ud, vd = _member_column(
            0, depths[i], at_depth, zi, last[e:e + 1], bed[e:e + 1], line,
            val[0], val[1], val[2], val[3], val[4], val[5], alpha0, alpha)
        u_top[i] = ut
        v_top[i] = vt
        u_anom[i] = ud + 0.0         # never -0.0
        v_anom[i] = vd + 0.0
        ok[i] = 1.0


def _of_cells(mesh, table: ColumnTable, stretch, alpha0, alpha, lon, lat, depth, sel):
    """``(table, J)`` at the points ``sel``, from the cells that contain them.

    The table: where the layers follow the bottom, with the interfaces of its cell for every point that has
    a finite ``depth`` above 0; else the one given.  ``J``: that of the records ``(J_a, J_b, J_t)``, blended
    as the kernels blend their fields, 1 elsewhere and outside every cell; None for layers at rest."""
    at_rest = mesh.sides.vertical.interfaces if mesh.sides.vertical is not None else np.empty(0)
    deep = sel & (depth > 0.0) & np.isfinite(depth)
    own = at_rest.ndim == 2 and deep.any()
    by = None if stretch is None else np.ones(lon.shape[0])
    i = np.flatnonzero(sel)
    if not i.size or (by is None and not own):
        return table, by
    e, found, _ = locate_cells(mesh, lon[i], lat[i])
    i, e = i[found], e[found]
    if by is not None:
        a, b, t = (j[e] for j in stretch)
        by[i] = (1.0 - alpha) * ((1.0 - alpha0) * a + alpha0 * b) + alpha * t
    if own:
        z = np.zeros((lon.shape[0], at_rest.shape[0]))
        z[i] = at_rest[:, e].T
        table = table._replace(z=z)
    return table, by


#: the least depth of the water (m) a depth is divided by
_LEAST_WATER_M = 1e-3


def _as_shares(mesh, table: ColumnTable, eta, alpha0, alpha, lon, lat, depth, sel):
    """The table and the depths ``depth`` (m) on sigma layers as shares of the water at the points ``sel``:
    ``H`` is the bed and the elevations ``eta`` of the records ``(a, b, t)``, blended in time as the kernels
    blend their fields and in space by the weights of the containing element, outside every element those of
    the nearest node.  A depth of 0 and an infinite one stay as they are."""
    from .sigma_nodes import columns_at, shares
    i = np.flatnonzero(sel & (depth > 0.0) & np.isfinite(depth))
    if not i.size:
        return table, depth
    x, y = lon[i], lat[i]
    columns = columns_at(mesh, x, y, find_nearest_nodes(mesh, x, y), np.ones(i.size, dtype=bool))
    a, b, t = (np.nan_to_num(np.asarray(e)[columns.nodes].astype(np.float64)) for e in eta)
    surface = (1.0 - alpha) * ((1.0 - alpha0) * a + alpha0 * b) + alpha * t
    water = (columns.weights * (np.asarray(mesh.depth)[columns.nodes] + surface)).sum(axis=1)
    depth = depth.copy()
    depth[i] /= np.maximum(water, _LEAST_WATER_M)
    if mesh.sigma_nodes is not None:
        z = np.zeros((lon.shape[0], table.z.size))
        z[i] = shares(mesh, columns)
        table = table._replace(z=z)
    return table, depth


def column_uv(mesh, table: ColumnTable, layout: str, arrays, alpha0: float, alpha: float,
              lon, lat, depth, sel, *, at_depth: bool = False,
              stretch=None) -> Tuple[np.ndarray, ...]:
    """The velocity of the top layer and the anomaly of the mean over ``[0, depth]``.

    Parameters
    ----------
    mesh : Mesh
        A mesh with its search structures built.
    table : ColumnTable
        :func:`column_table` of the same ``layout``.
    layout : str
        ``"node"`` (barycentric weights), ``"element"`` (least-squares plane) or
        ``"side"`` (speeds on the cell sides, the scheme of the 3-D step).
    arrays : tuple of np.ndarray
        ``(u_a, v_a, u_b, v_b, u_t, v_t)``, each ``(L, C)``: the records
        around the start of the step and the record the step moves to.  Of the
        layout ``"side"`` only the ``u`` are read, ``(L, S)`` with one speed per
        side, or ``(S,)``: the surface alone, without the thicknesses, as a 2-D
        run reads it.
    alpha0, alpha : float
        ``alpha0`` blends ``a`` and ``b`` to the start of the step, ``alpha``
        blends that with ``t`` to the stage time.
    lon, lat, depth : np.ndarray
        ``(n,)`` float64: positions in the frame of the mesh (degrees) and the
        depth to average down to (m).
    sel : np.ndarray
        ``(n,)`` bool: the particles to evaluate.
    at_depth : bool
        The anomaly of the layer that holds ``depth``, not of the mean.  An infinite depth
        gives the last wet layer.
    stretch : tuple of np.ndarray, optional
        Moving layers (layout ``"side"``): ``VelocityField.stretch`` of the records ``a``,
        ``b`` and ``t``; ``depth`` is then in metres below the moving surface.  None: layers at
        rest.  On sigma layers: the elevations of the nodes (m) of the three records; without them
        ``depth`` is a share of the water.

    Returns
    -------
    u_top, v_top, u_anom, v_anom, ok : np.ndarray
        float64 ``(n,)``; the mean (or the layer) is ``u_top + u_anom``.  ``ok`` is 1.0 where
        the point has a velocity; elsewhere, and outside ``sel``, all are 0.  In a dry cell
        the velocity is 0 with ``ok`` 1, as in the step.
    """
    if stretch is not None and mesh.vertical_coord == "sigma":
        table, depth = _as_shares(mesh, table, stretch, alpha0, alpha, lon, lat, depth, sel)
    by = None
    if mesh.sides is not None:
        table, by = _of_cells(mesh, table, stretch, alpha0, alpha, lon, lat, depth, sel)
        depth = depth if by is None else depth / by
    out = tuple(np.zeros(lon.shape[0]) for _ in range(5))
    search = (*_mesh_gh_args(mesh), mesh.node_to_elems, mesh.node_to_elems_count,
              mesh.elem_nodes, mesh.nodes_lon, mesh.nodes_lat, _require_node_xyz(mesh),
              _exact_nearest_on(mesh))
    each = table._replace(z=np.atleast_2d(table.z))
    if layout == "node":
        _loop_column_uv_node(lon, lat, depth, at_depth, sel, *search, float(mesh.r_earth), *each,
                             *arrays, float(alpha0), float(alpha), *out)
    elif layout == "side":
        # the values of the model's layers, also with mode.uv_vertical: linear: they are the
        # means over the layers, which a mean over a depth adds up
        _loop_column_uv_side(lon, lat, depth, at_depth, sel, *search,
                             _side_mesh_args(mesh, arrays[0].ndim == 2), *each,
                             *(np.ascontiguousarray(u).reshape(-1) for u in arrays[::2]),
                             float(alpha0), float(alpha), *out)
    else:
        _loop_column_uv_elem(lon, lat, depth, at_depth, sel, *search, mesh.elem_center_lon,
                             mesh.elem_center_lat, *each,
                             *arrays, float(alpha0), float(alpha), *out)
    return out if by is None else (*(x / by for x in out[:4]), out[4])


#: the table of :func:`column_top_uv`: at depth 0 no column is read
_NO_COLUMN = ColumnTable(np.zeros(1), np.zeros(1, dtype=np.int32), np.zeros(1), False)


def column_top_uv(mesh, layout: str, arrays, alpha0: float, alpha: float,
                  lon, lat, sel, *, stretch=None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The velocity of the top layer: ``(u_top, v_top, ok)`` of
    :func:`column_uv` (``stretch`` as there).  ``arrays`` may also be 2-D fields, each ``(C,)``."""
    if layout != "side":             # there the shape tells the surface from the layers
        arrays = [a[None, :] if a.ndim == 1 else a for a in arrays]
    u_top, v_top, _, _, ok = column_uv(mesh, _NO_COLUMN, layout, arrays, alpha0, alpha,
                                       lon, lat, np.zeros(lon.shape[0]), sel, stretch=stretch)
    return u_top, v_top, ok


@njit(parallel=True, cache=True)
def _loop_column_scalar(
    lons, lats, depths, sel,
    gh_offsets, gh_node_ids, gh_cell_size, gh_lon_min, gh_lat_min,
    gh_nx, gh_ny, gh_wrap_lon, gh_far_rows,
    node_to_elems, node_to_elems_count, elem_nodes, nodes_lon, nodes_lat, node_xyz, exact,
    r_earth, z, last, line, x_a, x_b, alpha, nearest, cells, quadratic, c1, c2, offset, value, ok,
):
    """Node scalar, layer by layer: sampled in space, blended in time, then
    averaged; the last layer of the table goes on to the depth asked for.  With
    ``cells`` (and ``nearest``) a scalar of the cells: that of the containing one.  With
    ``line`` the values are those of the levels, joined by straight lines."""
    n_layers = z.shape[1] if line else z.shape[1] - 1
    use_a = alpha <= 1.0 - 1e-12
    use_b = alpha >= 1e-12
    for i in prange(lons.shape[0]):
        if not sel[i]:
            continue
        nn = _fused_site_anchor(
            lons[i], lats[i], gh_offsets, gh_node_ids, gh_cell_size, gh_lon_min, gh_lat_min,
            gh_nx, gh_ny, gh_wrap_lon, nodes_lon, nodes_lat, node_xyz, exact, gh_far_rows)
        if cells:
            nn, inside = _find_containing_element_local(
                lons[i], lats[i], nn, node_to_elems, node_to_elems_count, elem_nodes,
                nodes_lon, nodes_lat)
            if not inside or last[nn] < 0:
                continue
        if nearest:
            verts = np.full(1, nn, dtype=np.int64)
            w = np.ones(1)
            nv = 1
        else:
            elem, verts, nv, w = _stencil(lons[i], lats[i], nn, node_to_elems,
                                          node_to_elems_count, elem_nodes, nodes_lon,
                                          nodes_lat, r_earth)
            if elem < 0:
                continue
        depth = depths[i]
        zi = z[i] if z.shape[0] > 1 else z[0]
        total = 0.0
        finite = True
        above = 0.0                  # with line: the value of the level above
        for k in range(n_layers):
            if line:                 # the segment that ends at level k
                o = min(zi[k], depth) - zi[k - 1] if k > 0 else 0.0
            else:
                o = (depth if k == n_layers - 1 else min(zi[k + 1], depth)) - zi[k]
            if k > 0 and not o > 0.0:
                break
            xa = 0.0
            xb = 0.0
            for j in range(nv):
                nd = verts[j]
                layer = min(k, last[nd])
                if use_a:
                    xa += w[j] * x_a[layer, nd]
                if use_b:
                    xb += w[j] * x_b[layer, nd]
            if not use_b:
                x = xa
            elif not use_a:
                x = xb
            else:
                x = (1.0 - alpha) * xa + alpha * xb
            if not math.isfinite(x):
                finite = False
                break
            x = x - offset
            if quadratic:
                x = max(c1 * x + c2 * x * x, 0.0)
            if not depth > 0.0:
                total = x            # no depth to average over: the top layer
                break
            if line:
                if k > 0:
                    total += o * (above + 0.5 * o / (zi[k] - zi[k - 1]) * (x - above))
                if k == n_layers - 1 and depth > zi[k]:
                    total += (depth - zi[k]) * x
                above = x
            else:
                total += o * x
        if finite:
            value[i] = total / depth if depth > 0.0 else total
            ok[i] = 1.0


def column_scalar_mean(mesh, table: ColumnTable, x_a, x_b, alpha: float, lon, lat, depth, sel, *,
                       method: str, params: Optional[Tuple[float, float]] = None,
                       offset: float = 0.0, stretch=None) -> Tuple[np.ndarray, np.ndarray]:
    """The mean of ``f(x - offset)`` over ``[0, depth]`` of a scalar ``x`` of the nodes, with
    ``mesh.sides`` of the cells.

    Parameters
    ----------
    mesh, lon, lat, depth, sel
        As in :func:`column_uv`.
    table : ColumnTable
        :func:`column_table` of the nodes.  Below its last wet layer a node (a
        cell) gives the value of that layer.
    x_a, x_b : np.ndarray
        ``(L, N)``, of the cells ``(L, E)``: the two records (``L`` levels with ``table.line``); the value is ``(1 - alpha) x_a + alpha x_b``.
        Within 1e-12 of 0 or 1 only one of them is read.
    alpha : float
    method : str
        ``"barycentric"`` (the containing element) or ``"nearest"`` (node).  With
        ``mesh.sides`` it is not looked at: the value is that of the containing cell.
    params : (float, float), optional
        ``(c1, c2)``: ``f(x) = max(c1 x + c2 x², 0)``, formed in every layer (on every level)
        before the mean.  None: ``f(x) = x``.
    offset : float
        Subtracted from the value first (e.g. 273.15 for kelvin).
    stretch : (np.ndarray, np.ndarray), optional
        Moving layers: ``VelocityField.stretch`` of the records ``a`` and ``b``, as in
        :func:`column_uv`; the value keeps its units.  On sigma layers their elevations.

    Returns
    -------
    value, ok : np.ndarray
        float64 ``(n,)``.  A depth of 0 or less gives the top layer.  ``ok``
        is 0.0, and the value 0, outside ``sel``, without a containing element
        (barycentric, cells), in a dry cell and where a layer that enters the mean is
        not finite.
    """
    cells = mesh.sides is not None
    if not cells and method not in ("barycentric", "nearest"):
        raise ValueError(f"method must be 'barycentric' or 'nearest', got {method!r}")
    c1, c2 = (0.0, 0.0) if params is None else params
    if stretch is not None and mesh.vertical_coord == "sigma":
        table, depth = _as_shares(mesh, table, (*stretch, stretch[1]), alpha, 0.0, lon, lat, depth, sel)
    elif cells:
        table, by = _of_cells(mesh, table, None if stretch is None else (*stretch, stretch[1]), alpha, 0.0,
                              lon, lat, depth, sel)
        depth = depth if by is None else depth / by
    value = np.zeros(lon.shape[0])
    ok = np.zeros(lon.shape[0])
    _loop_column_scalar(
        lon, lat, depth, sel, *_mesh_gh_args(mesh), mesh.node_to_elems, mesh.node_to_elems_count,
        mesh.elem_nodes, mesh.nodes_lon, mesh.nodes_lat, _require_node_xyz(mesh),
        _exact_nearest_on(mesh), float(mesh.r_earth), np.atleast_2d(table.z), table.last, table.line, x_a, x_b,
        float(alpha), cells or method == "nearest", cells, params is not None, float(c1),
        float(c2), float(offset), value, ok)
    return value, ok
