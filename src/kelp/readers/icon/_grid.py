"""The mesh of ICON-O: triangles, each cut into three quadrilaterals.

The model turns the speeds normal to the edges into a vector at the centre of each triangle and
carries water with what these vectors give back at the edges (Korn 2017).  :class:`Transfer` goes
that second way, from the vectors in the files to the speeds on the sides of the mesh.

A triangle with the corners 0, 1, 2 (counterclockwise) has the edges ``k`` from corner ``k`` to
``k + 1``.  Its part ``k`` has the corners: corner ``k`` (SW), the middle of edge ``k`` (SE), the
barycentre (NE), the middle of edge ``k - 1`` (NW).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np

from ...core.mesh import Mesh
from .._raster import QuadGrid, build_quad_mesh
from .._records import held, open_raw_file
from .._sides import side_of_ice
from .._tiles import join_corners, on_sphere

HEAD = "mesh.type icon"
#: radius of the Earth in the model (m)
RADIUS = 6.371229e6
#: names of the corners of the cells: of the grid file, of output written by cdo, of CMIP6
CORNERS = (("clon_vertices", "clat_vertices"), ("clon_bnds", "clat_bnds"),
           ("vertices_longitude", "vertices_latitude"), ("lon_bnds", "lat_bnds"))
#: and of their centres
CENTRES = (("clon", "clat"), ("longitude", "latitude"), ("lon", "lat"))


@dataclass(frozen=True)
class Triangles:
    """The cells of a file, their corners counterclockwise, and their edges."""
    lon: np.ndarray             #: (V,) corners (deg)
    lat: np.ndarray
    corners: np.ndarray         #: (C, 3)
    edges: np.ndarray           #: (C, 3) edge ``k`` from corner ``k`` to ``k + 1``
    ends: np.ndarray            #: (E, 2) corners of an edge, the smaller number first
    cells: np.ndarray           #: (E, 2) cells of an edge; -1 = the file ends there
    out: np.ndarray             #: (C, 3) +1 where the normal of the edge points out of the cell, else -1
    centre: np.ndarray          #: (C, 3) centres of the model on the unit sphere


@dataclass(frozen=True)
class Transfer:
    """From u, v at the centres of the triangles to the speeds on the sides of the mesh."""
    cells: np.ndarray           #: (E, 2) of the edges in use
    weights: np.ndarray         #: (E, 4) of u and v of the first cell, u and v of the second
    levels: np.ndarray          #: (E,) open levels
    outer: np.ndarray           #: (S_o,) edge of each outer side; these sides come first
    inner: np.ndarray           #: (S_i, 2) the two edges a side inside a triangle takes its speed from
    share: np.ndarray           #: (S_i, 2) their weights

    def speeds(self, u: np.ndarray, v: np.ndarray, k: int, ice: bool = False) -> Tuple[np.ndarray, int]:
        """The speeds of one level on the sides.

        Parameters
        ----------
        u, v : np.ndarray, (C,)
            Level ``k`` in the triangles; NaN where the files have no number.
        k : int
        ice : bool
            NaN is a triangle without ice: an edge takes the speed of the other one, and is NaN where
            both have none (:func:`~kelp.readers._sides.side_of_ice`).

        Returns
        -------
        speeds : np.ndarray, (S,) float64
            m/s, 0 on closed sides.
        gaps : int
            Open edges without a number.
        """
        a, b = self.cells.T
        w = self.weights
        if ice:
            # east and north are unit vectors: the length of their two weights is the part of the triangle
            edge = side_of_ice(w[:, 0] * u[a] + w[:, 1] * v[a], w[:, 2] * u[b] + w[:, 3] * v[b],
                               np.hypot(w[:, 0], w[:, 1]), np.hypot(w[:, 2], w[:, 3]))
        else:
            edge = w[:, 0] * u[a] + w[:, 1] * v[a] + w[:, 2] * u[b] + w[:, 3] * v[b]
        edge[k >= self.levels] = 0.0
        return np.concatenate([edge[self.outer], (self.share * edge[self.inner]).sum(axis=1)]), int(np.isnan(edge).sum())


@dataclass(frozen=True)
class ReaderData:
    """``mesh.reader_data``: how to read a record."""
    cells: np.ndarray           #: (E,) triangle of each element
    n_cells: int                #: triangles of the files
    centres: np.ndarray         #: (C, 3) on the unit sphere
    transfer: Transfer
    layout: str
    land_moves: bool = False    #: files without missing values: land is what never moves


def _angle(a, b) -> np.ndarray:
    """The angle (rad) between unit vectors."""
    return 2.0 * np.arcsin(np.clip(0.5 * np.linalg.norm(a - b, axis=-1), 0.0, 1.0))


def _unit(a) -> np.ndarray:
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


def _points(lon, lat) -> np.ndarray:
    """Points (deg) on the unit sphere."""
    return _unit(on_sphere(lon, lat))


def _lonlat(p) -> Tuple[np.ndarray, np.ndarray]:
    return (np.degrees(np.arctan2(p[..., 1], p[..., 0])),
            np.degrees(np.arctan2(p[..., 2], np.hypot(p[..., 0], p[..., 1]))))


def degrees(ds, names, path) -> Tuple[np.ndarray, np.ndarray]:
    """Two coordinates of a file in degrees.  The bounds of a coordinate have its units."""
    out = []
    for name in names:
        var = ds[name]
        owner = next((v for v in ds.variables.values() if v.attrs.get("bounds") == name), var)
        units = str(var.attrs.get("units", owner.attrs.get("units", ""))).lower()
        a = var.values.astype(np.float64)
        if units.startswith("rad"):
            a = np.degrees(a)
        elif not units.startswith("deg"):
            raise ValueError(f"{HEAD}: {name} of {path} has the units {units!r}; valid: radian, degrees")
        out.append(a)
    return tuple(out)


def cell_centres(ds, path) -> Optional[np.ndarray]:
    """The centres of the cells on the unit sphere, None where the file has none."""
    names = next((p for p in CENTRES if all(n in ds.variables and ds[n].ndim == 1 for n in p)), None)
    return None if names is None else _points(*degrees(ds, names, path))


def load_triangles(path) -> Triangles:
    """Read the cells of ``mesh.meshpath``: the grid file of the model or a file of its output.

    Raises
    ------
    ValueError
        No corners in the file, or cells that are no triangles.
    """
    with open_raw_file(path) as ds:
        names = next((p for p in CORNERS if all(n in ds.variables for n in p)), None)
        centre = cell_centres(ds, path)
        if names is None or centre is None:
            raise ValueError(f"{HEAD}: {path} holds no centres and corners of the cells (clon, clat with "
                             "clon_vertices, clat_vertices or clon_bnds, clat_bnds); mesh.meshpath is the grid "
                             f"file of the ocean or a file of its output. It holds {held([ds])}")
        lon, lat = degrees(ds, names, path)
    if lon.ndim != 2 or lon.shape != (len(centre), 3):
        raise ValueError(f"{HEAD}: {names[0]} of {path} has the shape {lon.shape}; {len(centre)} triangles need "
                         f"({len(centre)}, 3)")
    if not (np.abs(lat) < 90.001).all():        # the pole itself is stored as 90.0000025
        raise ValueError(f"{HEAD}: {names[1]} of {path} has cells without corners")
    x, y, corners = join_corners(lon, lat)
    p = _points(x, y)
    turn = (np.cross(p[corners[:, 1]] - p[corners[:, 0]], p[corners[:, 2]] - p[corners[:, 0]]) * centre).sum(axis=1)
    if (turn == 0).any() or (np.sort(corners, axis=1)[:, 1:] == np.sort(corners, axis=1)[:, :-1]).any():
        raise ValueError(f"{HEAD}: {path} has cells without area")
    corners[turn < 0] = corners[turn < 0][:, ::-1]

    C, after = len(corners), corners[:, [1, 2, 0]]
    pairs = np.stack([np.minimum(corners, after), np.maximum(corners, after)], axis=-1).reshape(-1, 2)
    _, first, edges, count = np.unique(pairs[:, 0].astype(np.int64) * x.size + pairs[:, 1], return_index=True,
                                       return_inverse=True, return_counts=True)
    if (count > 2).any():
        raise ValueError(f"{HEAD}: {path} has edges with more than two cells")
    edges, places = edges.reshape(-1), np.arange(3 * C)
    last = np.empty(first.size, np.int64)
    last[edges] = places
    return Triangles(lon=x, lat=y, corners=corners, edges=edges.reshape(C, 3), ends=pairs[first],
                     cells=np.stack([first // 3, np.where(last > first, last // 3, -1)], axis=1),
                     # the normal lies to the right of the way from the first end to the second
                     out=np.where(corners < after, 1, -1), centre=centre)


def interfaces(centres: np.ndarray, name: str) -> np.ndarray:
    """The interfaces (m, down) of levels whose centres lie in the middle between them."""
    zw = np.zeros(centres.size + 1)
    for k, c in enumerate(centres):
        zw[k + 1] = 2.0 * c - zw[k]
    if not (np.diff(zw) > 0).all():
        raise ValueError(f"{HEAD}: the levels {name} ({centres[0]:g}, {centres[min(1, centres.size - 1)]:g} ... "
                         f"{centres[-1]:g} m) are not the middles of layers that begin at the surface; a 3-D run "
                         "needs all levels of the model")
    return zw


def _edge_weights(tri: Triangles) -> Tuple[np.ndarray, np.ndarray]:
    """``Transfer.cells`` and ``Transfer.weights`` of all edges."""
    p = _points(tri.lon, tri.lat)
    a, b = p[tri.ends[:, 0]], p[tri.ends[:, 1]]
    middle, normal = _unit(a + b), _unit(np.cross(b, a))
    east = _unit(np.stack([-tri.centre[:, 1], tri.centre[:, 0], np.zeros(len(tri.centre))], axis=-1))
    north = np.cross(tri.centre, east)
    one = tri.cells[:, 1] < 0
    cells = np.where(one[:, None], tri.cells[:, :1], tri.cells)
    way = np.stack([_angle(tri.centre[c], middle) for c in cells.T], axis=1)
    part = way / way.sum(axis=1, keepdims=True)         # the edge of a cut: half and half of its one cell
    weights = np.stack([part[:, j] * (axis[cells[:, j]] * normal).sum(axis=1)
                        for j in (0, 1) for axis in (east, north)], axis=1)
    return cells, weights


def build_mesh(tri: Triangles, levels: np.ndarray, zw: Optional[np.ndarray], three_d: bool,
               r_earth: Optional[float] = None, rotate: Optional[Callable] = None) -> Mesh:
    """The mesh of a run.

    Parameters
    ----------
    tri : Triangles
    levels : np.ndarray, (C,) int32
        Wet levels of each triangle, 0 on land.
    zw : np.ndarray, (K+1,), optional
        Interfaces of the levels (m, down); None where the files have no levels.
    three_d : bool
        False: the top level alone, ``zw`` gives the depth of the water.
    r_earth : float, optional
        ``mesh.r_earth``.
    rotate : callable, optional
        ``rotate(lon, lat)`` into the frame of the run.
    """
    C, V, E = len(tri.corners), tri.lon.size, len(tri.ends)
    p = _points(tri.lon, tri.lat)
    middle = _unit(p[tri.ends[:, 0]] + p[tri.ends[:, 1]])
    heart = _unit(p[tri.corners].sum(axis=1))
    lon, lat = (np.concatenate(c) for c in zip((tri.lon, tri.lat), _lonlat(middle), _lonlat(heart)))
    if rotate is not None:
        lon, lat = rotate(lon, lat)

    before = [2, 0, 1]                          # the edge that ends at corner k
    starts = tri.out > 0                        # edge k has corner k as its first end
    # places of the speeds: the two halves of every edge, then the three sides inside every triangle
    first_half = 2 * tri.edges + ~starts        # of edge k, beside corner k
    second_half = 2 * tri.edges + starts        # beside corner k + 1
    inside = 2 * E + np.arange(3 * C).reshape(C, 3)
    quads = np.stack([tri.corners, V + tri.edges, np.broadcast_to(V + E + np.arange(C)[:, None], (C, 3)),
                      V + tri.edges[:, before]], axis=-1).reshape(-1, 4)
    points = np.stack([second_half[:, before], inside, first_half, inside[:, before]], axis=-1).reshape(-1, 4)
    # W and S let water in along the axes of the part, so outward is against them
    signs = np.stack([-tri.out[:, before], np.ones((C, 3), int), -tri.out, -np.ones((C, 3), int)],
                     axis=-1).reshape(-1, 4)

    length = RADIUS * _angle(p[tri.ends[:, 0]], p[tri.ends[:, 1]])
    spoke = RADIUS * _angle(middle[tri.edges], heart[:, None])
    a, b, c = (p[tri.corners[:, k]] for k in range(3))
    area = 2.0 * RADIUS ** 2 * np.arctan2((a * np.cross(b, c)).sum(1),
                                          1.0 + (a * b).sum(1) + (b * c).sum(1) + (c * a).sum(1))
    one = tri.cells[:, 1] < 0
    edge_levels = np.minimum(levels[tri.cells[:, 0]], levels[np.where(one, tri.cells[:, 0], tri.cells[:, 1])])

    # thickness (m) of the lowest of n levels; in a 2-D run the depth of the water, 0 where not known
    lowest = np.zeros(int(levels.max(initial=0)) + 1) if zw is None else (
        np.concatenate([[0.0], np.diff(zw)]) if three_d else zw)

    def columns(cells, places):
        outer = places < 2 * E
        k = np.concatenate([edge_levels[places[outer] // 2], levels[(places[~outer] - 2 * E) // 3]])
        return tuple((n if three_d else np.minimum(n, 1), lowest[n]) for n in (levels[cells // 3], k))

    wet = np.repeat(levels > 0, 3)
    mesh, ids = build_quad_mesh(
        QuadGrid(lon=lon, lat=lat, quads=quads, points=points, signs=signs, wet=wet, land=~wet,
                 width=np.concatenate([np.repeat(0.5 * length, 2), spoke.reshape(-1)]),
                 area=np.repeat(area / 3.0, 3), zw=zw if three_d else None, place=lambda q: f"cell {q // 3}"),
        "icon", HEAD, columns, r_earth)

    # only the edges the mesh uses are kept
    outer = ids.used < 2 * E
    cell, k = divmod(ids.used[~outer] - 2 * E, 3)
    pair = np.stack([(k + 1) % 3, (k + 2) % 3], axis=1)
    pair_edges = tri.edges[cell[:, None], pair]
    share = tri.out[cell[:, None], pair] * length[pair_edges] / (6.0 * spoke[cell, k][:, None]) * [1.0, -1.0]
    kept, where = np.unique(np.concatenate([ids.used[outer] // 2, pair_edges.reshape(-1)]), return_inverse=True)
    cells, weights = _edge_weights(tri)
    n = int(outer.sum())
    cut = int(np.count_nonzero(one[kept] & (edge_levels[kept] > 0)))
    mesh.reader_data = ReaderData(
        cells=ids.cells // 3, n_cells=C, centres=tri.centre,
        transfer=Transfer(cells=cells[kept], weights=weights[kept], levels=edge_levels[kept],
                          outer=where[:n], inner=where[n:].reshape(-1, 2), share=share),
        layout=(f"{C} triangles, {int((levels > 0).sum())} of them wet, each cut into three quadrilaterals, "
                + (f"{zw.size - 1} levels, " if three_d else "") + f"{cut} open edges at the end of the file"))
    return mesh
