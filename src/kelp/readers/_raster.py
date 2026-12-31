"""The mesh of a model with speeds on the sides of quadrilateral cells.

:func:`build_quad_mesh` makes it from single cells (:class:`QuadGrid`): each one names its four
corners and the four places where the speeds of its sides are stored.  It numbers nodes and sides
and adds one ring of land cells, which is what a coast is made of.

:func:`build_raster_mesh` stands in front of it for a grid stored as a raster of cell corners
(:class:`RasterGrid`): every array has the shape ``(ny, nx)`` of the corners, cell ``(j, i)`` has
the corner ``(j, i)`` in its south-west, the speed U ``(j, i)`` on its west and V ``(j, i)`` on
its south side.  So the last row of corners starts no cell, and the last column only where the
columns close around the Earth.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np

from ..core.mesh import (Mesh, build_node_to_elems, build_search, find_nonconvex_quads,
                         validate_quad_convexity)
from ..core.side_grid import SideGrid, ZLevelSides, check_side_grid
from ._sides import compact_sides

__all__ = ["EDGES", "QuadGrid", "QuadIds", "RasterGrid", "RasterIds", "build_quad_mesh",
           "build_raster_mesh"]

#: what ``mesh_layout`` says of the edges of a grid, by whether its columns close around the Earth
EDGES = {False: "all four edges open where wet",
         True: "periodic in x, the south and north edges open where wet"}


@dataclass(frozen=True)
class QuadGrid:
    """A grid of ``C`` single cells on ``N`` corners, with ``P`` places for the speeds of sides.

    Cells with a side in common name the same two corners and the same place for it.  The speed
    stored there is positive along the own axis of both, +xi (W, E) or +eta (S, N): the side is
    the west or south side of one cell and the east or north side of the other.
    """
    lon: np.ndarray             #: (N,) corners (deg) in the frame of the run
    lat: np.ndarray
    quads: np.ndarray           #: (C, 4) corners SW, SE, NE, NW of a cell; -1 = none
    points: np.ndarray          #: (C, 4) places of the sides W, E, S, N; -1 = none
    wet: np.ndarray             #: (C,) the cells of the mesh, if they have all corners and places
    land: np.ndarray            #: (C,) where a land cell may stand, if it has all corners
    width: np.ndarray           #: (P,) length (m) of the side at a place
    area: np.ndarray            #: (C,) m2
    zw: Optional[np.ndarray]    #: (K+1,) interfaces of the layers (m, down); None = no levels
    place: Callable[[int], str]  #: how a message names a cell
    #: (C, 4) +1 / -1, for a grid without such axes: -1 where the stored speed is positive against
    #: the axis of the cell; None = +1 everywhere
    signs: Optional[np.ndarray] = None


@dataclass(frozen=True)
class QuadIds:
    """Which cells and side places of a :class:`QuadGrid` the mesh uses."""
    cells: np.ndarray           #: (E,) cell of each element, wet ones first, each part ascending
    used: np.ndarray            #: (S,) place of each side, ascending
    side_levels: np.ndarray     #: (S,) open levels, 0 = land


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
    #: with ``wrap``: the last row of corners runs to a pole of the grid and back, the corner of
    #: column ``I`` is that of column ``(fold - I) % nx``; None = no fold
    fold: Optional[int] = None
    #: with ``fold``: it runs through the centres of the last row of cells, not through the last row of
    #: corners.  Then each cell of that row is there twice: column ``I`` is that of column
    #: ``(fold - 1 - I) % nx``, of which the mesh takes the first; the corners beyond the fold are those
    #: of the row before, the last row of ``lon`` and ``lat`` is not read
    fold_in_cells: bool = False


def is_folded(lon: np.ndarray, lat: np.ndarray, mirror: np.ndarray, near: float = 0.1) -> bool:
    """Whether each point of a row (deg) lies at the place of the one in column ``mirror`` of it: closer than
    ``near`` times the usual distance between neighbours.  Points without a place are left out."""
    lon, lat = np.deg2rad(lon), np.deg2rad(lat)
    row = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    apart = np.linalg.norm(row - row[:, mirror], axis=0)
    along = np.linalg.norm(np.diff(row, axis=1), axis=0)
    seen = np.isfinite(apart).any() and np.isfinite(along).any()
    return bool(seen and np.nanmedian(apart) < near * np.nanmedian(along))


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


def _bent(quads) -> np.ndarray:
    """Cells of which two corners are one."""
    q = np.sort(quads, axis=1)
    return (q[:, 1:] == q[:, :-1]).any(axis=1)


def build_quad_mesh(grid: QuadGrid, name: str, head: str, columns: Callable,
                    r_earth: Optional[float] = None) -> Tuple[Mesh, QuadIds]:
    """The quadrilateral mesh of single cells: wet cells, then one ring of land cells.

    The ring is the land cells that have a corner in common with a wet one.

    Parameters
    ----------
    grid : QuadGrid
    name : str
        ``Mesh.name``.
    head : str
        What the messages begin with, without the colon.
    columns : callable
        ``columns(cells, places)`` gives two pairs, of these cells and of the sides at these
        places: the number of open levels (int32, 0 = land) and the thickness (m) of the lowest
        one.  Called once, with the numbers in use.
    r_earth : float, optional
        ``mesh.r_earth``.

    Returns
    -------
    Mesh
        With ``sides``, ready for the search; ``reader_data`` is left to the reader.
    QuadIds

    Raises
    ------
    ValueError
        No wet cell; a wet cell at a pole, of which two corners are one, or not convex; sides that do not
        fit together.
    """
    lon, lat = (grid.lon + 180.0) % 360.0 - 180.0, grid.lat
    has_corners = (grid.quads >= 0).all(axis=1)
    wet = np.flatnonzero(grid.wet & has_corners & (grid.points >= 0).all(axis=1))
    if not wet.size:
        raise ValueError(f"{head}: no wet cell with its four sides")
    at_wet = np.zeros(lon.size, bool)
    at_wet[grid.quads[wet]] = True
    ring = np.flatnonzero(grid.land & ~grid.wet & has_corners)
    ring = ring[at_wet[grid.quads[ring]].any(axis=1)]
    q = grid.quads[ring]
    keep = ~_at_pole(q, lon, lat)
    keep[find_nonconvex_quads(q, lon, lat)] = False
    keep &= ~_bent(q)
    cells = np.concatenate([wet, ring[keep]])
    n_wet, corners = wet.size, grid.quads[cells]
    bent = _bent(corners[:n_wet])
    if bent.any():
        raise ValueError(f"{head}: {int(bent.sum())} wet cells lie at a pole of the grid, where its last row bends "
                         f"back on itself and two of their corners are one; the first one is "
                         f"{grid.place(int(cells[np.argmax(bent)]))}; there must be land at the poles of the grid")
    pole = _at_pole(corners[:n_wet], lon, lat)
    if pole.any():
        raise ValueError(f"{head}: {int(pole.sum())} wet cells lie at a pole of the run's frame, the "
                         f"first one is {grid.place(int(cells[np.argmax(pole)]))}; "
                         "set mesh.rotation: fesom2")

    nodes, elem = np.unique(corners, return_inverse=True)
    elem = elem.reshape(-1, 4).astype(np.int32)
    lon, lat = lon[nodes], lat[nodes]
    validate_quad_convexity(elem, lon, lat, source=head)
    points = grid.points[wet]
    cell_sides, sign, used = compact_sides(
        points, np.ones_like(points) if grid.signs is None else grid.signs[wet], cells.size - n_wet)
    (levels, bottom), (side_levels, side_e3) = columns(cells, used)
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
    mesh.sides = SideGrid(cell_sides, sign, grid.width[used], grid.area[cells], levels, n_wet,
                          side_levels == 0, vertical)
    check_side_grid(mesh.sides, elem)
    build_search(mesh)
    return mesh, QuadIds(cells, used, side_levels)


def _raster_quads(has_cell: np.ndarray, fold: Optional[int] = None, in_cells: bool = False):
    """``QuadGrid.quads``, ``points`` and ``signs`` of a raster; the places are all of U, then all of V.
    At a fold the first of two columns gives the corner and the place of the side, or, ``in_cells``, the cell."""
    ny, nx = has_cell.shape
    # numbers of 32 bits, as in the mesh: these two are the largest arrays of the whole build
    sw = np.arange(ny * nx, dtype=np.int32)
    se = sw - sw % nx + (sw + 1) % nx
    # U (j, i) lies between the corners SW and NW, V (j, i) between SW and SE
    quads = np.stack([sw, se, se + nx, sw + nx], axis=1)
    points = np.stack([sw, se, sw + ny * nx, sw + nx + ny * nx], axis=1)
    signs = None
    if fold is not None:
        top, column = np.s_[(ny - 2) * nx:(ny - 1) * nx], np.arange(nx)
        corner, side = (np.minimum(column, (fold - k - column) % nx) for k in (0, 1))
        base = (ny - 1) * nx
        signs = np.ones(quads.shape, np.int8)
        if in_cells:
            # beyond the fold lie the corners and the south sides of the same row
            for k in (2, 3):
                quads[top, k] = base - nx + (fold - quads[top, k] + base) % nx
            points[top, 3] = ny * nx + base - nx + (fold - 1 - column) % nx
            signs[top, 3] = -1
            has_cell = has_cell.copy()
            has_cell[-2] &= side == column
        else:
            for k in (2, 3):
                quads[top, k] = base + corner[quads[top, k] - base]
            points[top, 3] = ny * nx + base + side
            signs[top, 3] = np.where(side == column, 1, -1)
    quads[~has_cell.reshape(-1)] = points[~has_cell.reshape(-1)] = -1
    return quads, points, signs


def build_raster_mesh(grid: RasterGrid, name: str, head: str, columns: Callable,
                      r_earth: Optional[float] = None) -> Tuple[Mesh, RasterIds]:
    """The quadrilateral mesh of a raster: :func:`build_quad_mesh` with its cells.

    Parameters
    ----------
    grid : RasterGrid
    name, head, r_earth
        As in :func:`build_quad_mesh`.
    columns : callable
        ``columns(cells, u_ids, v_ids)`` gives three pairs, of the cells, the U and the V sides
        at these flat raster indices: the number of open levels (int32, 0 = land) and the
        thickness (m) of the lowest one.  Called once, with the indices in use.

    Returns
    -------
    Mesh
        As from :func:`build_quad_mesh`.
    RasterIds

    Raises
    ------
    ValueError
        As in :func:`build_quad_mesh`.
    """
    ny, nx = grid.lon.shape
    quads, points, signs = _raster_quads(grid.has_cell, grid.fold, grid.fold_in_cells)

    def of_quads(cells, places):
        n_u, places = np.searchsorted(places, ny * nx), places.astype(np.int64)
        of_cells, *of_sides = columns(cells, places[:n_u], places[n_u:] - ny * nx)
        return of_cells, tuple(map(np.concatenate, zip(*of_sides)))

    def place(cell):
        return "(j, i) = ({}, {})".format(*divmod(cell, nx))

    mesh, ids = build_quad_mesh(
        QuadGrid(lon=grid.lon.reshape(-1), lat=grid.lat.reshape(-1), quads=quads, points=points,
                 wet=grid.wet.reshape(-1), land=grid.land.reshape(-1),
                 width=np.concatenate([grid.width_u.reshape(-1), grid.width_v.reshape(-1)]),
                 area=grid.area.reshape(-1), zw=grid.zw, place=place, signs=signs),
        name, head, of_quads, r_earth)
    return mesh, RasterIds(ids.cells, ids.used.astype(np.int64),
                           int(np.searchsorted(ids.used, ny * nx)), ids.side_levels)
