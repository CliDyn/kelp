"""The mesh of a model that stores its grid as a raster of cell corners.

A reader brings its grid into one form (:class:`RasterGrid`): every array has the shape
``(ny, nx)`` of the corners, cell ``(j, i)`` has the corner ``(j, i)`` in its south-west, the
speed U ``(j, i)`` on its west and V ``(j, i)`` on its south side.  So the last row of corners
starts no cell, and the last column only where the columns close around the Earth.
:func:`build_raster_mesh` makes the quadrilaterals from it, the sides with their numbers, and one
ring of land cells, which is what a coast is made of.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np
from scipy.ndimage import binary_dilation

from ..core.mesh import (Mesh, build_node_to_elems, build_search, find_nonconvex_quads,
                         validate_quad_convexity)
from ..core.side_grid import SideGrid, ZLevelSides, check_side_grid
from ._sides import compact_sides

__all__ = ["EDGES", "RasterGrid", "RasterIds", "build_raster_mesh"]

#: what ``mesh_layout`` says of the edges of a grid, by whether its columns close around the Earth
EDGES = {False: "all four edges open where wet",
         True: "periodic in x, the south and north edges open where wet"}


@dataclass(frozen=True)
class RasterGrid:
    """A grid on the raster ``(ny, nx)`` of its corners."""
    lon: np.ndarray             #: corners (deg) in the frame of the run
    lat: np.ndarray
    wrap: bool                  #: the last column of cells borders the first one
    has_cell: np.ndarray        #: the four corners and sides of the cell are in the raster
    wet: np.ndarray             #: the cells of the mesh; not read where ``has_cell`` is False
    land: np.ndarray            #: where a land cell may stand; False for water beyond an open edge
    width_u: np.ndarray         #: length (m) of the west side of a cell
    width_v: np.ndarray         #: length (m) of the south side
    area: np.ndarray            #: m2
    zw: Optional[np.ndarray]    #: (K+1,) interfaces of the layers (m, down); None = no levels


@dataclass(frozen=True)
class RasterIds:
    """Where the cells and sides of the mesh lie in the flat raster."""
    cells: np.ndarray           #: (E,) raster cell of each element, wet ones first
    used: np.ndarray            #: (S,) raster point of each side: all of U, then all of V plus ny * nx
    n_u: int                    #: number of U sides
    side_levels: np.ndarray     #: (S,) open levels, 0 = land


def _at_pole(quads, lon, lat) -> np.ndarray:
    """Cells with a pole at a corner, inside or at a side (one of the four sides then
    spans a quarter of a turn or more), and some of their neighbours."""
    span = np.diff(lon[quads], axis=1, append=lon[quads[:, :1]])
    span = np.abs((span + 180.0) % 360.0 - 180.0)
    return ((np.abs(lat[quads]) > 90.0 - 1e-6) | (span > 89.0)).any(axis=1)


def build_raster_mesh(grid: RasterGrid, name: str, head: str, columns: Callable,
                      r_earth: Optional[float] = None) -> Tuple[Mesh, RasterIds]:
    """The quadrilateral mesh of a raster: wet cells, then one ring of land cells.

    Parameters
    ----------
    grid : RasterGrid
    name : str
        ``Mesh.name``.
    head : str
        What the messages begin with, without the colon.
    columns : callable
        ``columns(cells, u_ids, v_ids)`` gives three pairs, of the cells, the U and the V sides
        at these flat raster indices: the number of open levels (int32, 0 = land) and the
        thickness (m) of the lowest one.  Called once, with the indices in use.
    r_earth : float, optional
        ``mesh.r_earth``.

    Returns
    -------
    Mesh
        With ``sides``, ready for the search; ``reader_data`` is left to the reader.
    RasterIds

    Raises
    ------
    ValueError
        No wet cell; a wet cell at a pole or not convex.
    """
    ny, nx = grid.lon.shape
    lon, lat = (grid.lon.reshape(-1) + 180.0) % 360.0 - 180.0, grid.lat.reshape(-1)
    wet = grid.wet & grid.has_cell
    if not wet.any():
        raise ValueError(f"{head}: no wet cell with its four sides")
    near = binary_dilation(np.pad(wet, ((0, 0), (1, 1)), mode="wrap" if grid.wrap else "constant"),
                           np.ones((3, 3)))[:, 1:-1]

    def quads(cells):
        """Corners SW, SE, NE, NW as raster indices."""
        j, i = divmod(cells, nx)
        e = (i + 1) % nx
        return np.stack([j * nx + i, j * nx + e, (j + 1) * nx + e, (j + 1) * nx + i], axis=1)

    ring = np.flatnonzero(near & ~wet & grid.land & grid.has_cell)
    q = quads(ring)
    keep = ~_at_pole(q, lon, lat)
    keep[find_nonconvex_quads(q, lon, lat)] = False
    cells = np.concatenate([np.flatnonzero(wet), ring[keep]])
    n_wet, corners = int(wet.sum()), quads(cells)
    pole = _at_pole(corners[:n_wet], lon, lat)
    if pole.any():
        j, i = divmod(int(cells[np.argmax(pole)]), nx)
        raise ValueError(f"{head}: {int(pole.sum())} wet cells lie at a pole of the run's "
                         f"frame, the first one is (j, i) = ({j}, {i}); set mesh.rotation: fesom2")

    nodes, elem = np.unique(corners, return_inverse=True)
    elem = elem.reshape(-1, 4).astype(np.int32)
    lon, lat = lon[nodes], lat[nodes]
    validate_quad_convexity(elem, lon, lat, source=head)
    # U (j, i) lies between the corners SW and NW, V (j, i) between SW and SE
    sw, se, _, nw = corners[:n_wet].T
    points = np.stack([sw, se, ny * nx + sw, ny * nx + nw], axis=1)
    cell_sides, sign, used = compact_sides(points, np.ones_like(points), cells.size - n_wet)
    n_u = int(np.searchsorted(used, ny * nx))
    u_ids, v_ids = used[:n_u], used[n_u:] - ny * nx
    (levels, bottom), *of_sides = columns(cells, u_ids, v_ids)
    side_levels, side_e3 = map(np.concatenate, zip(*of_sides))
    vertical, floor = None, bottom[:n_wet]
    if grid.zw is not None:
        vertical = ZLevelSides(grid.zw, bottom, side_levels - np.int32(1), side_e3, "shrunk")
        floor = grid.zw[levels[:n_wet] - 1] + floor
    depth = np.zeros(nodes.size)
    np.maximum.at(depth, elem[:n_wet], floor[:, None])

    first = lon[elem[:, :1]]
    centre = (first + (lon[elem] - first + 180.0) % 360.0 - 180.0).mean(axis=1)
    n2e, count = build_node_to_elems(nodes.size, elem)
    mesh = Mesh(name=name, nodes_lon=lon, nodes_lat=lat, depth=depth, elem_nodes=elem,
                elem_center_lon=(centre + 180.0) % 360.0 - 180.0,
                elem_center_lat=lat[elem].mean(axis=1), node_to_elems=n2e,
                node_to_elems_count=count, sigma=np.empty(0) if grid.zw is None else grid.zw,
                vertical_coord="zlevel", **({} if r_earth is None else {"r_earth": r_earth}))
    mesh.sides = SideGrid(
        cell_sides, sign, np.concatenate([grid.width_u.reshape(-1)[u_ids],
                                          grid.width_v.reshape(-1)[v_ids]]),
        grid.area.reshape(-1)[cells], levels, n_wet, side_levels == 0, vertical)
    check_side_grid(mesh.sides, elem)
    build_search(mesh)
    return mesh, RasterIds(cells, used, n_u, side_levels)
