"""The mesh of one MITgcm grid file: cells from the corners ``XG, YG``, sides
with the open thicknesses ``hFacW, hFacS`` at rest.

Cell ``(j, i)`` has the corner ``(j, i)`` in its south-west, U ``(j, i)`` on its
west and V ``(j, i)`` on its south side.  What lies east of the last column and
north of the last row is in no array the reader can trust (a joined mnc file
holds there the value from the other side of the domain), so every array is cut
to the size of ``hFacC``: the columns are periodic or the last one is left out,
the last row always is.  The first row and, where the columns are not periodic,
the first column may be an open boundary of the model, where continuity gives
no vertical velocity: they are left out too, unless the file has ``maskInC``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import xarray as xr
from scipy.ndimage import binary_dilation

from ...core.mesh import (Mesh, build_node_to_elems, build_search, find_nonconvex_quads,
                          validate_quad_convexity)
from ...core.side_grid import SideGrid, ZLevelSides, check_side_grid
from .. import _detect_engine
from .._sides import compact_sides, gather

#: radius (m) of the sphere of a default run
R_SPHERE = 6.37e6
#: relative difference between a length of the file and its corners' distance
SAME_LENGTH = 0.02
#: dimensions that count records
TIME_DIMS = ("time", "t")


@dataclass(frozen=True)
class Grid:
    """The arrays of a grid file, cut to the ``(ny, nx)`` of ``hFacC``."""
    lon: np.ndarray             #: corners (deg), as in the file
    lat: np.ndarray
    hc: np.ndarray              #: (K, ny, nx) open part of cells, west and south sides
    hw: np.ndarray
    hs: np.ndarray
    inside: np.ndarray          #: False on and beyond an open boundary (``maskInC``)
    dxg: np.ndarray             #: lengths (m) of the south and west sides
    dyg: np.ndarray
    area: np.ndarray
    drf: np.ndarray             #: (K,) layers (m)
    wrap: bool                  #: the last column borders the first one
    x1d: Optional[np.ndarray]   #: 1-D corner coordinates, where the file has them
    y1d: Optional[np.ndarray]
    has_levels: bool
    has_mask: bool              #: the file has ``maskInC``


@dataclass(frozen=True)
class ReaderData:
    """``mesh.reader_data``: how to read a record (flat raster indices)."""
    cells: np.ndarray           #: (E,) raster cell of each element, wet ones first
    used: np.ndarray            #: (S,) raster point of each side: all of U, then all of V
    side_levels: np.ndarray     #: (S,) open levels, 0 = land
    shape: tuple                #: (ny, nx)
    layout: str
    x1d: Optional[np.ndarray]
    y1d: Optional[np.ndarray]
    has_levels: bool


def find(ds, *names) -> Optional[str]:
    """The first of ``names`` among the variables of ``ds``, in its spelling
    there; letter case does not count."""
    have = {str(v).lower(): v for v in ds.variables}
    return next((have[n.lower()] for n in names if n.lower() in have), None)


def _refuse_geometry(what: str):
    raise ValueError(f"MITgcm grid: {what}: a Cartesian grid, index coordinates, or the grid of "
                     "another run; XG and YG must be the longitudes and latitudes (degrees) of the "
                     "cell corners that dxG and dyG belong to")


def _distance(lon1, lat1, lon2, lat2):
    """Great-circle distance (m) of points in degrees."""
    a, b, dl = np.deg2rad(lat1), np.deg2rad(lat2), np.deg2rad(lon2 - lon1)
    h = np.sin(0.5 * (b - a)) ** 2 + np.cos(a) * np.cos(b) * np.sin(0.5 * dl) ** 2
    return 2.0 * R_SPHERE * np.arcsin(np.sqrt(np.minimum(h, 1.0)))


def _error(length, distance) -> float:
    """Median relative difference between lengths of the file and distances."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.median(np.abs(length / distance - 1.0)))


def _array(ds, name: str) -> np.ndarray:
    """A grid variable without its time dimension."""
    da = ds[name]
    if da.dims and str(da.dims[0]).lower() in TIME_DIMS:
        if da.shape[0] > 1:
            raise ValueError(f"MITgcm grid: {name} has {da.shape[0]} records; the reader takes the "
                             "layers at rest: give a grid file with one record")
        da = da[0]
    return da.values


def _layers(ds, drf: np.ndarray) -> None:
    """Refuse a vertical axis that is not depth from the surface."""
    for name in filter(None, (find(ds, n) for n in ("Z", "RC", "RF", "Zp1"))):
        if str(ds[name].attrs.get("units", "")).strip().lower() in ("pa", "pascal"):
            raise ValueError(f"MITgcm grid: {name} is in {ds[name].attrs['units']}: pressure "
                             "coordinates are not supported, the layers must be depths in metres")
    name = find(ds, "RF", "Zp1")
    if name is None:
        return
    rf = np.atleast_1d(ds[name].values).astype(np.float64)
    if (abs(rf[0]) > 1e-3 or rf.size != drf.size + 1
            or not np.allclose(np.abs(np.diff(rf)), drf, rtol=0.01, atol=0.0)):
        raise ValueError(f"MITgcm grid: the interfaces {name} = {rf[0]:g} .. {rf[-1]:g} do not start "
                         f"at 0 or do not fit the layers drF (sum {drf.sum():g} m): pressure "
                         "coordinates and a cut of the levels are not supported")


#: the variables of the grid file
GRID_NAMES = ("XG", "YG", "hFacC", "hFacW", "hFacS", "dxG", "dyG", "drF", "rA")


def load_grid(path) -> Grid:
    """Read the grid of one run (NetCDF or Zarr; names of mnc and of xmitgcm).

    Parameters
    ----------
    path : str or Path
        One file with ``XG, YG, hFacC, hFacW, hFacS, dxG, dyG, rA, drF``.

    Returns
    -------
    Grid

    Raises
    ------
    ValueError
        Naming what is missing or not supported.
    """
    with xr.open_dataset(path, engine=_detect_engine(path), decode_times=False) as ds:
        for d in ds.sizes:
            if str(d).lower() in ("face", "tile"):
                raise ValueError(f"MITgcm grid: the dimension {d!r}: grids of several faces or tiles "
                                 "(cubed sphere, llc) are not supported")
        name = {n: find(ds, n, *(("rAc",) if n == "rA" else ())) for n in GRID_NAMES}
        missing = [n for n, v in name.items() if v is None]
        if missing:
            raise ValueError(f"MITgcm grid: {path} has no {', '.join(missing)}; it holds "
                             + ", ".join(map(str, ds.variables)))
        hfac = {n: _array(ds, name[n]) for n in ("hFacC", "hFacW", "hFacS")}
        has_levels = hfac["hFacC"].ndim == 3
        ny, nx = hfac["hFacC"].shape[-2:]
        if int(ds.attrs.get("Nx", 0)) > nx or int(ds.attrs.get("Ny", 0)) > ny:
            raise ValueError(f"MITgcm grid: {path} holds {nx} x {ny} of the {ds.attrs['Nx']} x "
                             f"{ds.attrs['Ny']} cells, one tile of the run: join the tiles with "
                             "gluemncbig")

        def flat(n):
            return _array(ds, name[n]).astype(np.float64)[:ny, :nx]

        def corner(n, axis):
            """2-D corner coordinate; the file may hold it as one row or column."""
            a = _array(ds, name[n]).astype(np.float64)
            return (a[:ny, :nx] if a.ndim == 2 else
                    np.broadcast_to(np.expand_dims(a[:(ny, nx)[axis]], 1 - axis), (ny, nx)))

        def axis_values(dim, n):
            return ds[dim].values[:n].astype(np.float64) if dim in ds.variables else None

        drf = np.atleast_1d(ds[name["drF"]].values).astype(np.float64)
        _layers(ds, drf)
        lon, lat, dxg = corner("XG", 1), corner("YG", 0), flat("dxG")
        if np.abs(lat).max() > 90.0:
            _refuse_geometry(f"YG reaches {np.abs(lat).max():g}, no latitude")
        there = dxg[:, -1] > 0
        last, before = (_distance(lon[there, i], lat[there, i], lon[there, 0], lat[there, 0])
                        for i in (-1, -2))
        # the way on from the last corner to the first one is the last cell's own width, and
        # leads on, not back over the grid
        wrap = (bool(there.any()) and _error(dxg[there, -1], last) < SAME_LENGTH
                and bool(np.median(before - last) > 0))
        mask = find(ds, "maskInC")
        if mask is None:
            inside = np.ones((ny, nx), bool)
            inside[0] = False
            inside[:, 0] = wrap and inside[:, 0]
        else:
            inside = _array(ds, mask)[:ny, :nx] > 0
        return Grid(
            lon=lon, lat=lat, **{f"h{n[-1].lower()}": a.reshape((-1,) + a.shape[-2:])[:, :ny, :nx]
                                 for n, a in hfac.items()},
            inside=inside, has_mask=mask is not None,
            dxg=dxg, dyg=flat("dyG"), area=flat("rA"), drf=drf, wrap=wrap,
            x1d=axis_values(ds[name["hFacW"]].dims[-1], nx),
            y1d=axis_values(ds[name["hFacS"]].dims[-2], ny), has_levels=has_levels)


def _columns(h: np.ndarray, drf: np.ndarray, ids: np.ndarray, name: str):
    """Open levels and thickness (m) of the lowest one, of the columns ``ids``."""
    h = gather(h.reshape(h.shape[0], -1), ids)
    levels = np.count_nonzero(h > 0, axis=0)
    k, low = np.arange(h.shape[0])[:, None], np.maximum(levels - 1, 0)
    if not np.where(k < low, np.abs(h - 1.0) <= 1e-4, (h > 0) == (k < levels)).all():
        raise ValueError(f"MITgcm grid: {name} has partial cells above the lowest level: ice shelves "
                         "are not supported")
    return levels.astype(np.int32), np.where(levels > 0, h[low, np.arange(ids.size)] * drf[low], 0.0)


def _at_pole(quads, lon, lat) -> np.ndarray:
    """Cells with a pole at a corner, inside or at a side (one of the four sides then
    spans a quarter of a turn or more), and some of their neighbours."""
    span = np.diff(lon[quads], axis=1, append=lon[quads[:, :1]])
    span = np.abs((span + 180.0) % 360.0 - 180.0)
    return ((np.abs(lat[quads]) > 90.0 - 1e-6) | (span > 89.0)).any(axis=1)


def build_mesh(grid: Grid, name: str, r_earth: Optional[float] = None) -> Mesh:
    """The quadrilateral mesh of a grid: wet cells, then one ring of land cells.

    Parameters
    ----------
    grid : Grid
        ``lon`` and ``lat`` in the frame of the run.
    name : str
    r_earth : float, optional
        ``mesh.r_earth``.

    Returns
    -------
    Mesh
        With ``sides`` and ``reader_data`` (:class:`ReaderData`).

    Raises
    ------
    ValueError
        Corners that do not fit ``dxG`` and ``dyG``; a wet cell at a pole; partial
        cells above the lowest level; no wet cell.
    """
    ny, nx = grid.lon.shape
    lon, lat = (grid.lon.reshape(-1) + 180.0) % 360.0 - 180.0, grid.lat.reshape(-1)
    has_sides = np.ones((ny, nx), bool)
    has_sides[-1] = False
    has_sides[:, -1] = grid.wrap
    has_sides[-1, -1] = False
    water = (grid.hc > 0).any(axis=0)
    # maskInC may be 0 on land too: only water tells what lies beyond a boundary
    beyond = water & ~grid.inside
    wet = water & has_sides & ~beyond
    if not wet.any():
        raise ValueError("MITgcm grid: no wet cell with its four sides")
    near = binary_dilation(np.pad(wet, ((0, 0), (1, 1)), mode="wrap" if grid.wrap else "constant"),
                           np.ones((3, 3)))[:, 1:-1]

    def quads(cells):
        """Corners SW, SE, NE, NW as raster indices."""
        j, i = divmod(cells, nx)
        e = (i + 1) % nx
        return np.stack([j * nx + i, j * nx + e, (j + 1) * nx + e, (j + 1) * nx + i], axis=1)

    ring = np.flatnonzero(near & ~water & has_sides)
    q = quads(ring)
    keep = ~_at_pole(q, lon, lat)
    keep[find_nonconvex_quads(q, lon, lat)] = False
    cells = np.concatenate([np.flatnonzero(wet), ring[keep]])
    n_wet, corners = int(wet.sum()), quads(cells)
    sw, se, _, nw = corners[:n_wet].T
    err_x, err_y = (_error(a.reshape(-1)[sw], _distance(lon[sw], lat[sw], lon[to], lat[to]))
                    for a, to in ((grid.dxg, se), (grid.dyg, nw)))
    if not (err_x < SAME_LENGTH and err_y < SAME_LENGTH):
        _refuse_geometry(f"the distances between the corners differ from dyG by {err_y:.2g} and "
                         f"from dxG by {err_x:.2g} of them (medians)")
    pole = _at_pole(corners[:n_wet], lon, lat)
    if pole.any():
        j, i = divmod(int(cells[np.argmax(pole)]), nx)
        raise ValueError(f"MITgcm grid: {int(pole.sum())} wet cells lie at a pole of the run's "
                         f"frame, the first one is (j, i) = ({j}, {i}); set mesh.rotation: fesom2")

    nodes, elem = np.unique(corners, return_inverse=True)
    elem = elem.reshape(-1, 4).astype(np.int32)
    lon, lat = lon[nodes], lat[nodes]
    validate_quad_convexity(elem, lon, lat, source="MITgcm grid")
    # U (j, i) lies between the corners SW and NW, V (j, i) between SW and SE
    points = np.stack([sw, se, ny * nx + sw, ny * nx + nw], axis=1)
    cell_sides, sign, used = compact_sides(points, np.ones_like(points), cells.size - n_wet)
    on_u = used < ny * nx
    pu, pv = used[on_u], used[~on_u] - ny * nx
    levels, bottom = _columns(grid.hc, grid.drf, cells, "hFacC")
    side_levels, side_e3 = map(np.concatenate, zip(_columns(grid.hw, grid.drf, pu, "hFacW"),
                                                   _columns(grid.hs, grid.drf, pv, "hFacS")))
    zw = np.r_[0.0, np.cumsum(grid.drf)]
    vertical = ZLevelSides(zw, bottom, side_levels - np.int32(1), side_e3,
                           "shrunk") if grid.has_levels else None
    depth = np.zeros(nodes.size)
    np.maximum.at(depth, elem[:n_wet], (zw[levels - 1] + bottom)[:n_wet, None])

    first = lon[elem[:, :1]]
    centre = (first + (lon[elem] - first + 180.0) % 360.0 - 180.0).mean(axis=1)
    n2e, count = build_node_to_elems(nodes.size, elem)
    mesh = Mesh(name=name, nodes_lon=lon, nodes_lat=lat, depth=depth, elem_nodes=elem,
                elem_center_lon=(centre + 180.0) % 360.0 - 180.0,
                elem_center_lat=lat[elem].mean(axis=1), node_to_elems=n2e,
                node_to_elems_count=count, sigma=zw if grid.has_levels else np.empty(0),
                vertical_coord="zlevel", **({} if r_earth is None else {"r_earth": r_earth}))
    mesh.sides = SideGrid(
        cell_sides, sign, np.concatenate([grid.dyg.reshape(-1)[pu], grid.dxg.reshape(-1)[pv]]),
        grid.area.reshape(-1)[cells], levels, n_wet, side_levels == 0, vertical)
    check_side_grid(mesh.sides, elem)
    layout = (f"{ny} x {nx} cells (rows x columns), {len(grid.hc)} levels, "
              f"{'periodic' if grid.wrap else 'open'} in x, layer thicknesses at rest; "
              f"{int((water & ~beyond & ~has_sides).sum())} wet cells left out, whose east or north "
              "side is not in the file")
    if not grid.has_mask and beyond.any():
        layout += (f"; no maskInC: {int(beyond.sum())} wet cells of the first row or column left out, "
                   "which may be an open boundary of the model")
    mesh.reader_data = ReaderData(cells, used, side_levels, (ny, nx), layout, grid.x1d, grid.y1d,
                                  grid.has_levels)
    build_search(mesh)
    return mesh
