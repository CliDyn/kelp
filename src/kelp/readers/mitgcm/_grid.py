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

Several tiles (a dimension ``tile`` or ``face``, :mod:`kelp.readers._tiles`) are not made into
one raster.  Every cell has its own four corners, from ``XC_bnds, YC_bnds`` or from the
south-west corners of all tiles; what the raster knows by row and column (the next cell, the
rim) follows from the corners two cells have in common.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import xarray as xr

from ...core.mesh import Mesh
from .. import _detect_engine
from .._raster import EDGES, QuadGrid, RasterGrid, build_quad_mesh, build_raster_mesh
from .._records import is_time
from .._sides import gather
from .._tiles import (corners_from_sw, join_corners, on_sphere, sides_across, tile_dim, tiles_first,
                      without_corner)

#: radius (m) of the sphere of a default run
R_SPHERE = 6.37e6
#: relative difference between a length of the file and its corners' distance
SAME_LENGTH = 0.02
#: distance (m) in space below which two corners are one
SAME_CORNER = 10.0
#: dimensions that count records, in any letter case
TIME_DIMS = ("time", "T")


@dataclass(frozen=True)
class Grid:
    """The arrays of a grid file, cut to the ``(ny, nx)`` of ``hFacC``; those of several tiles are
    ``(tile, ny, nx)``."""
    lon: np.ndarray             #: corners (deg), as in the file; of tiles ``(N,)``, each one once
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
    quads: Optional[np.ndarray] = None      #: of tiles: (C, 4) corners of a cell, -1 = none
    tile: Optional[str] = None              #: the dimension that counts tiles
    tiles: Optional[np.ndarray] = None      #: its coordinate, where the file has one


@dataclass(frozen=True)
class ReaderData:
    """``mesh.reader_data``: how to read a record (flat indices ``(tile * ny + j) * nx + i``)."""
    cells: np.ndarray           #: (E,) raster cell of each element, wet ones first
    used: np.ndarray            #: (S,) raster point of each side: all of U, then all of V
    n_u: int                    #: number of U sides
    side_levels: np.ndarray     #: (S,) open levels, 0 = land
    shape: tuple                #: (ny, nx), of several tiles (tiles, ny, nx)
    layout: str
    x1d: Optional[np.ndarray]
    y1d: Optional[np.ndarray]
    has_levels: bool
    side_open: np.ndarray       #: (S,) open part (hFac at rest) of the lowest open level, 0 on land
    tile: Optional[str] = None              #: the dimension that counts tiles, None without one
    tiles: Optional[np.ndarray] = None      #: its coordinate, where the grid file has one
    moving_layers: Optional[str] = None     #: ``mesh.moving_layers``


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
    return _at_rest(ds, name).values


def _at_rest(ds, name: str) -> xr.DataArray:
    da = ds[name]
    if da.dims and is_time(da.dims[0], TIME_DIMS):
        if da.shape[0] > 1:
            raise ValueError(f"MITgcm grid: {name} has {da.shape[0]} records; the reader takes the "
                             "layers at rest: give a grid file with one record")
        da = da[0]
    return da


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
        name = {n: find(ds, n, *(("rAc",) if n == "rA" else ())) for n in GRID_NAMES}
        missing = [n for n, v in name.items() if v is None]
        if missing:
            raise ValueError(f"MITgcm grid: {path} has no {', '.join(missing)}; it holds "
                             + ", ".join(map(str, ds.variables)))
        if any(tile_dim(ds[name[n]].dims) for n in GRID_NAMES):
            return _load_tiles(ds, name)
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


def _load_tiles(ds, name: dict) -> Grid:
    """The grid of an open file whose variables have a dimension that counts tiles."""
    of_cells = _at_rest(ds, name["hFacC"])
    tile = next(d for n in GRID_NAMES for d in [tile_dim(ds[name[n]].dims)] if d)

    def stored(da, after=2):
        """The values with the tiles before the rows."""
        if tile not in da.dims:
            raise ValueError(f"MITgcm grid: {da.name} {da.dims} does not have the dimension {tile!r}, "
                             "which counts the tiles of the other variables")
        return tiles_first(da, after)

    of_cells = stored(of_cells)
    shape = of_cells.shape[-3:]

    def take(n):
        da = stored(_at_rest(ds, name[n]))
        if da.shape[-3:] != shape:
            raise ValueError(f"MITgcm grid: {da.name} has {' x '.join(map(str, da.shape[-3:]))} points, "
                             f"{of_cells.name} {' x '.join(map(str, shape))}: with several tiles every "
                             "variable must have as many rows and columns as the cells, no side twice")
        return da

    hw, hs = take("hFacW"), take("hFacS")
    hfac = [da.values.reshape((-1,) + shape) for da in (of_cells, hw, hs)]
    dxg, dyg, area, xg, yg = (take(n).values.astype(np.float64) for n in ("dxG", "dyG", "rA", "XG", "YG"))
    drf = np.atleast_1d(ds[name["drF"]].values).astype(np.float64)
    _layers(ds, drf)
    # blank tiles have no area; their corners may be 0, which is a place like any other
    cell = np.isfinite(area) & (area > 0) & np.isfinite(xg) & np.isfinite(yg)
    if not cell.any():
        raise ValueError(f"MITgcm grid: no cell has an area {name['rA']} above 0")
    if np.abs(yg[cell]).max() > 90.0:
        _refuse_geometry(f"YG reaches {np.abs(yg[cell]).max():g}, no latitude")
    xg, yg = (np.where(cell, a, np.nan) for a in (xg, yg))
    bounds = [find(ds, n) for n in ("XC_bnds", "YC_bnds")]
    if None in bounds:
        lon, lat = corners_from_sw(xg, yg, dxg, dyg, SAME_CORNER)
    else:
        lon, lat = (stored(_at_rest(ds, n), 3).values.astype(np.float64) for n in bounds)
        _check_bounds(lon, lat, xg, yg)
        lon, lat = (np.where(cell[..., None], a, np.nan).reshape(-1, 4) for a in (lon, lat))
    lon, lat, quads = join_corners(lon, lat, SAME_CORNER)
    mask = find(ds, "maskInC")
    inside = np.ones(shape, bool) if mask is None else stored(_at_rest(ds, mask)).values > 0
    axis = [ds[d].values.astype(np.float64) if d in ds.variables else None
            for d in (hw.dims[-1], hs.dims[-2])]
    return Grid(lon=lon, lat=lat, hc=hfac[0], hw=hfac[1], hs=hfac[2], inside=inside,
                has_mask=mask is not None, dxg=dxg, dyg=dyg, area=np.where(cell, area, 0.0), drf=drf,
                wrap=False, x1d=axis[0], y1d=axis[1], has_levels=of_cells.ndim == 4, quads=quads,
                tile=str(tile), tiles=ds[tile].values if tile in ds.variables else None)


def _check_bounds(lon, lat, xg, yg) -> None:
    """Refuse ``XC_bnds, YC_bnds`` ``(tile, ny, nx, 4)`` that are not the corners SW, SE, NE, NW
    of the cells: ``XG, YG`` hold the first, inside a tile the others too."""
    far = 0.0
    if lon.shape == xg.shape + (4,) == lat.shape:
        want, have = on_sphere(xg, yg), on_sphere(lon, lat)
        for k, (dj, di) in enumerate(((0, 0), (0, 1), (1, 1), (1, 0))):
            off = np.linalg.norm(have[:, :have.shape[1] - dj, :have.shape[2] - di, k]
                                 - want[:, dj:, di:], axis=-1)
            far = max(far, np.nanmax(off, initial=0.0))
        if far <= SAME_CORNER:
            return
    raise ValueError("MITgcm grid: XC_bnds and YC_bnds must hold the corners south-west, south-east, "
                     f"north-east, north-west of every cell, as XG and YG do; shape {lon.shape}, largest "
                     f"distance {far:.3g} m")


def _columns(h: np.ndarray, drf: np.ndarray, ids: np.ndarray, name: str):
    """Open levels and thickness (m) of the lowest one, of the columns ``ids``."""
    h = gather(h.reshape(h.shape[0], -1), ids)
    levels = np.count_nonzero(h > 0, axis=0)
    k, low = np.arange(h.shape[0])[:, None], np.maximum(levels - 1, 0)
    if not np.where(k < low, np.abs(h - 1.0) <= 1e-4, (h > 0) == (k < levels)).all():
        raise ValueError(f"MITgcm grid: {name} has partial cells above the lowest level: ice shelves "
                         "are not supported")
    return levels.astype(np.int32), np.where(levels > 0, h[low, np.arange(ids.size)] * drf[low], 0.0)


def _side_open(grid: Grid, used: np.ndarray, n_u: int) -> np.ndarray:
    """``ReaderData.side_open`` of the places ``used``, the first ``n_u`` of them on west sides:
    with layers of 1 m the lowest one is as thick as its open part."""
    return np.concatenate([_columns(h, np.ones_like(grid.drf), ids, n)[1] for h, ids, n in (
        (grid.hw, used[:n_u], "hFacW"), (grid.hs, used[n_u:] - grid.area.size, "hFacS"))])


def _check_lengths(grid: Grid, wet: np.ndarray) -> None:
    """Refuse corners whose distances are not the lengths of the file, over the cells ``wet``."""
    lon, lat, nx = grid.lon.reshape(-1), grid.lat.reshape(-1), grid.area.shape[-1]
    cells = np.flatnonzero(wet)
    if grid.quads is None:
        j, i = divmod(cells, nx)
        sw, se, nw = cells, j * nx + (i + 1) % nx, cells + nx
    else:
        sw, se, _, nw = grid.quads[cells].T
    err_x, err_y = (_error(a.reshape(-1)[cells], _distance(lon[sw], lat[sw], lon[to], lat[to]))
                    for a, to in ((grid.dxg, se), (grid.dyg, nw)))
    if not (err_x < SAME_LENGTH and err_y < SAME_LENGTH):
        _refuse_geometry(f"the distances between the corners differ from dyG by {err_y:.2g} and "
                         f"from dxG by {err_x:.2g} of them (medians)")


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
        cells above the lowest level; no wet cell; of tiles also a wet cell with a corner that no
        tile stores, and a side that two of them store.
    """
    if grid.quads is not None:
        return _build_tiles(grid, name, r_earth)
    ny, nx = grid.lon.shape
    has_cell = np.ones((ny, nx), bool)
    has_cell[-1] = False
    has_cell[:, -1] &= grid.wrap
    water = (grid.hc > 0).any(axis=0)
    # maskInC may be 0 on land too: only water tells what lies beyond a boundary
    beyond = water & ~grid.inside
    wet = water & has_cell & ~beyond
    if wet.any():
        _check_lengths(grid, wet)

    def columns(cells, u_ids, v_ids):
        return tuple(_columns(h, grid.drf, ids, n) for h, ids, n in (
            (grid.hc, cells, "hFacC"), (grid.hw, u_ids, "hFacW"), (grid.hs, v_ids, "hFacS")))

    mesh, ids = build_raster_mesh(
        RasterGrid(lon=grid.lon, lat=grid.lat, wrap=grid.wrap, has_cell=has_cell, wet=wet, land=~water,
                   width_u=grid.dyg, width_v=grid.dxg, area=grid.area,
                   zw=np.r_[0.0, np.cumsum(grid.drf)] if grid.has_levels else None),
        name, "MITgcm grid", columns, r_earth)
    layout = (f"{ny} x {nx} cells (rows x columns), {len(grid.hc)} levels, "
              f"{EDGES[grid.wrap]}, thicknesses of the grid file (at rest); "
              f"{int((water & ~beyond & ~has_cell).sum())} wet cells left out, whose east or north "
              "side is not in the file")
    if not grid.has_mask and beyond.any():
        layout += (f"; no maskInC: {int(beyond.sum())} wet cells of the first row or column left out, "
                   "which may be an open boundary of the model")
    mesh.reader_data = ReaderData(ids.cells, ids.used, ids.n_u, ids.side_levels, (ny, nx), layout,
                                  grid.x1d, grid.y1d, grid.has_levels,
                                  _side_open(grid, ids.used, ids.n_u))
    return mesh


def _build_tiles(grid: Grid, name: str, r_earth: Optional[float]) -> Mesh:
    """:func:`build_mesh` for several tiles.  The places of the sides are all of U, then all of V."""
    nt, ny, nx = grid.area.shape
    quads, C = grid.quads, grid.area.size

    def place(cell):
        return f"({grid.tile}, j, i) = ({cell // (ny * nx)}, {cell // nx % ny}, {cell % nx})"

    cell = grid.area.reshape(-1) > 0
    west = np.where(cell, np.arange(C, dtype=np.int64), -1)
    south = np.where(cell, west + C, -1)
    points, twice = sides_across(quads, west, south)
    water = cell & (grid.hc > 0).any(axis=0).reshape(-1)
    wet = water & grid.inside.reshape(-1)
    # asked before the rim is cut: such sides have no cell across, as those at the rim
    lost = wet & without_corner(quads)
    if lost.any():
        raise ValueError(f"MITgcm grid: {int(lost.sum())} wet cells have a corner that is the "
                         f"south-west corner of no cell, the first one is {place(int(np.argmax(lost)))}: "
                         "give a grid file with the corners of all cells, XC_bnds and YC_bnds "
                         f"({grid.tile}, j, i, 4), in the order south-west, south-east, north-east, "
                         "north-west")
    twice = twice[wet[twice].all(axis=1)]
    if twice.size:
        raise ValueError(f"MITgcm grid: {len(twice)} sides are stored by both of their cells, as the west "
                         f"or south side of each, the first one by {place(twice[0, 0])} and "
                         f"{place(twice[0, 1])}: at a joint of two tiles the east or north side of one "
                         "must be the west or south side of the other")
    if not grid.has_mask:                       # out: no cell across the own west or south side
        met = np.zeros(2 * C + 1, bool)         # the last one for places of -1
        met[points[:, [1, 3]]] = True
        wet &= met[west] & met[south]
    whole = (quads >= 0).all(axis=1) & (points >= 0).all(axis=1)
    if (wet & whole).any():
        _check_lengths(grid, wet & whole)

    def columns(cells, places):
        n_u = np.searchsorted(places, C)
        of_u, of_v = (_columns(h, grid.drf, ids, n) for h, ids, n in (
            (grid.hw, places[:n_u], "hFacW"), (grid.hs, places[n_u:] - C, "hFacS")))
        return _columns(grid.hc, grid.drf, cells, "hFacC"), tuple(map(np.concatenate, zip(of_u, of_v)))

    mesh, ids = build_quad_mesh(
        QuadGrid(lon=grid.lon, lat=grid.lat, quads=quads, points=points, wet=wet, land=~water,
                 width=np.concatenate([grid.dyg.reshape(-1), grid.dxg.reshape(-1)]),
                 area=grid.area.reshape(-1),
                 zw=np.r_[0.0, np.cumsum(grid.drf)] if grid.has_levels else None, place=place),
        name, "MITgcm grid", columns, r_earth)
    n_blank = int((~grid.area.reshape(nt, -1).any(axis=1)).sum())
    straight, turned = _joints(points[ids.cells[:mesh.sides.n_wet]], ids.cells[:mesh.sides.n_wet],
                               grid.area.shape)
    layout = (f"{nt} tiles of {ny} x {nx} cells (rows x columns)"
              + (f", {n_blank} of them blank" if n_blank else "")
              + f", {len(grid.hc)} levels, {straight + turned} joints with water, {turned} of them turned, "
              f"open where wet at the rim of the set, thicknesses of the grid file (at rest); "
              f"{int((wet & ~whole).sum())} wet cells left out, whose east or north side, or a corner of "
              "it, is not in the file")
    if not grid.has_mask and (water & ~wet).any():
        layout += (f"; no maskInC: {int((water & ~wet).sum())} wet cells without a cell across their west or south "
                   "side left out, which may be an open boundary of the model")
    n_u = int(np.searchsorted(ids.used, C))
    mesh.reader_data = ReaderData(ids.cells, ids.used, n_u, ids.side_levels, (nt, ny, nx), layout,
                                  grid.x1d, grid.y1d, grid.has_levels, _side_open(grid, ids.used, n_u),
                                  tile=grid.tile, tiles=grid.tiles)
    return mesh


def _joints(points: np.ndarray, cells: np.ndarray, shape: tuple) -> tuple:
    """The number of straight and of turned joints between tiles: pairs of tile edges with a side
    in common.  Over the cells ``cells`` with the places ``points`` of their sides."""
    nt, ny, nx = shape
    C, n = nt * ny * nx, ny * nx
    found = [set(), set()]
    for side, plain in ((1, 0), (3, 1)):
        row, column = cells // nx % ny, cells % nx
        rim = column == nx - 1 if side == 1 else row == ny - 1
        there = points[rim, side]
        kind = there // C                       # 0 = the west, 1 = the south side of the cell across
        pairs = np.unique(np.stack([cells[rim] // n, there % C // n, kind], axis=1), axis=0)
        for a, b, k in pairs:
            found[int(k != plain)].add((int(a), side, int(b), int(k)))
    return len(found[0]), len(found[1])
