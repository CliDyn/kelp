"""The mesh of a MOM6 run from its static file (``ocean_static.nc``) and the levels of its output.

The model stores the corner, u and v points of a grid in one of two ways.  *Symmetric*: one corner
more than cells in each direction, the corner ``[j, i]`` south-west of the cell ``[j, i]``, u on its
west and v on its south side.  *Not symmetric*: as many as cells, the corner north-east, u on the
east and v on the north side; the first row and column of cells then have no south or west side.
A part cut out of a symmetric file can have equal numbers too, so the places of the corners decide,
not the numbers (:func:`_corner_shift`).

On a global grid the last column of cells borders the first one.  North of some latitude it has two
poles on land; its last row of corners runs from one of them to the other and back, and v there stands
twice in the files, with opposite signs (:func:`_joints`).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from ...core.mesh import Mesh
from .._raster import RasterGrid, build_raster_mesh
from .._records import held, open_raw_file
from ._cmip6 import static_of

HEAD = "MOM6 reader"

#: a bottom layer thinner than this part of its level is left out
THIN = 0.1
#: names of the depth and the area of the cells in the static file
DEPTH, AREA = ("deptho", "depth_ocean"), ("areacello", "area_t")
#: the last two dimensions of a variable at the cell centres, on the u and on the v sides, in files of
#: the ocean (yh, xh, yq, xq) and of its sea ice (yT, xT, yB, xB)
CENTRE, ON_U, ON_V = (re.compile(p) for p in (
    r"[yj][hT](_sub\d+)? [xi][hT](_sub\d+)?", r"[yj][hT](_sub\d+)? [xi][qB](_sub\d+)?",
    r"[yj][qB](_sub\d+)? [xi][hT](_sub\d+)?"))
#: the levels in metres to which the model brings its own layers
LEVELS = re.compile(r"z\w*_l")
#: and their interfaces
FACES = re.compile(r"z\w*_i")


def lies(dims, place) -> bool:
    """Whether the last two of ``dims`` are those of :data:`CENTRE`, :data:`ON_U` or :data:`ON_V`."""
    return place.fullmatch(" ".join(map(str, dims[-2:]))) is not None


@dataclass(frozen=True)
class Grid:
    """What the static file says; the points in the order of the files."""
    lon_q: np.ndarray           #: corners (deg)
    lat_q: np.ndarray
    shift: int                  #: 0: symmetric, 1: not (:func:`_corner_shift`)
    wrap: bool                  #: the last column of cells borders the first one
    fold: Optional[int]         #: ``RasterGrid.fold`` of the corners
    depth: np.ndarray           #: (ny, nx) m, 0 on land
    area: np.ndarray            #: (ny, nx) m2
    width_u: np.ndarray         #: m, on the u points
    width_v: np.ndarray
    open_u: np.ndarray          #: the mask of the model on the u points
    open_v: np.ndarray
    axes: dict                  #: dimension -> its coordinate in the static file
    zw: Optional[np.ndarray]    #: (K+1,) interfaces of the levels (m, down); None = a 2-D run
    rho0: Optional[float]       #: the reference density in the file (kg m-3); the model writes none itself


@dataclass(frozen=True)
class ReaderData:
    """``mesh.reader_data``: how to read a record (flat indices into the arrays of the files)."""
    cells: np.ndarray           #: (E,) cell of each element
    u_ids: np.ndarray           #: the sides of the mesh: all of u, then all of v
    v_ids: np.ndarray
    side_levels: np.ndarray     #: (S,) open levels, 0 = land
    depth: np.ndarray           #: (n_wet,) depth (m) of the cells in the model
    shape: Tuple[int, int]      #: rows and columns of cells
    shape_q: Tuple[int, int]    #: of corners
    axes: dict                  #: :attr:`Grid.axes`
    rho0: Optional[float]       #: ``mesh.rho0`` or that of the static file (kg m-3)
    layout: str


def _xyz(lon, lat) -> np.ndarray:
    lon, lat = np.deg2rad(lon), np.deg2rad(lat)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def _corner_shift(lon_q, lat_q, lon, lat, wet, path) -> int:
    """0 where the corner ``[j, i]`` is the south-west one of the cell ``[j, i]``, 1 where it is the
    north-east one, told by the middle between the centres of the cells that meet there."""
    (ny, nx), (nyq, nxq) = lon.shape, lon_q.shape
    if (nyq, nxq) == (ny + 1, nx + 1):
        return 0
    if (nyq, nxq) != (ny, nx) or min(ny, nx) < 3:
        raise ValueError(f"{HEAD}: {path} has {ny} x {nx} cells and {nyq} x {nxq} corners; there must be "
                         "one corner more than cells in each direction, or as many: cut the dimensions "
                         "of the cells (xh, yh) and of the corners (xq, yq) alike")
    centre, corner = _xyz(lon, lat), _xyz(lon_q, lat_q)[:, 1:-1, 1:-1]
    here = centre[:, 1:-1, 1:-1]
    far = [np.linalg.norm(corner - 0.5 * (here + other), axis=0)
           for other in (centre[:, :-2, :-2], centre[:, 2:, 2:])]
    seen = np.isfinite(far[0]) & np.isfinite(far[1])
    seen &= wet[1:-1, 1:-1] if (seen & wet[1:-1, 1:-1]).any() else True
    share = float(np.mean((far[1] < far[0])[seen])) if seen.any() else 0.5
    if 0.01 < share < 0.99:
        raise ValueError(f"{HEAD}: the corners geolon_c, geolat_c of {path} lie neither south-west nor "
                         "north-east of the cells of the same index: not the corners of this grid")
    return int(share > 0.5)


def _joints(lon, lon_q, lat, lat_q, shift: int) -> Tuple[bool, Optional[int]]:
    """Whether the last column of cells borders the first one, and ``RasterGrid.fold`` where the last row of
    corners is folded: each corner there lies at the place of another one.

    The columns are neighbours where their centres are as far apart as half the width of both, each half the way
    from a centre to the middle between the two corners of one of its sides."""
    ny, nx = lon.shape
    if nx < 4:
        return False, None
    corner = _xyz(lon_q[:, [0, -1]], lat_q[:, [0, -1]])
    rows = slice(None) if len(lon_q) > ny else slice(1, None) if shift else slice(None, -1)
    centre = _xyz(lon[rows][:, [0, -1]], lat[rows][:, [0, -1]])
    half = np.linalg.norm(centre - 0.5 * (corner[:, 1:] + corner[:, :-1]), axis=0).sum(axis=1)
    apart = np.linalg.norm(centre[..., 0] - centre[..., 1], axis=0)
    seen = np.isfinite(apart) & np.isfinite(half)
    if not seen.any() or np.median(apart[seen]) > 1.25 * np.median(half[seen]):
        return False, None
    fold = nx - 2 if shift else 0
    if nx % 2:
        return True, None
    row = _xyz(lon_q[-1, :nx], lat_q[-1, :nx])
    apart = np.linalg.norm(row - row[:, (fold - np.arange(nx)) % nx], axis=0)
    along = np.linalg.norm(np.diff(row, axis=1), axis=0)
    seen = np.isfinite(apart).any() and np.isfinite(along).any()
    return True, fold if seen and np.nanmedian(apart) < 0.1 * np.nanmedian(along) else None


def level_axis(raws, name: str) -> np.ndarray:
    """The interfaces (m, down) of the levels of the variable ``name``."""
    raw = next(r for r in raws if name in r.variables)
    dim = str(raw[name].dims[1])
    units = str(raw[dim].attrs.get("units", "")) if dim in raw.variables else ""
    if not LEVELS.fullmatch(dim) or not units.lower().startswith("m"):
        raise ValueError(f"{HEAD}: {name} lies on the axis {dim} ({units or 'no units'}), the layers of the "
                         "model itself or of another coordinate; a 3-D run needs the output on levels in "
                         "metres (axis z_l, module ocean_model_z of the diag_table, files named *_z*)")
    edges = str(raw[dim].attrs.get("edges", dim[:-1] + "i"))
    found = next((r for r in raws if edges in r.variables), None)
    if found is None:
        raise ValueError(f"{HEAD}: the files of data.ncinput hold {dim} without its interfaces {edges}: keep "
                         f"{edges} when the files are cut")
    zw = found[edges].values.astype(np.float64)
    if zw.size != raw.sizes[dim] + 1 or abs(zw[0]) > 1e-3 or not (np.diff(zw) > 0).all():
        raise ValueError(f"{HEAD}: {edges} holds {zw.size} interfaces from {zw[0]:g} to {zw[-1]:g} m for "
                         f"{raw.sizes[dim]} levels; a 3-D run needs all levels, counted down from 0 m")
    return zw


def refuse_below_the_surface(raws, da) -> None:
    """Refuse a variable with levels in a 2-D run, which takes the first one, unless that is the surface."""
    dim, remedy = str(da.dims[1]), ("a 2-D run needs the fields at the surface, such as ssu and ssv, or output on "
                                    "levels in metres from the surface down")
    if dim == "zl":
        return
    if not LEVELS.fullmatch(dim):
        raise ValueError(f"{HEAD}: {da.name} lies on the axis {dim}, whose first layer is not the surface; {remedy}")
    raw = next(r for r in raws if da.name in r.variables)
    edges = str(raw[dim].attrs.get("edges", dim[:-1] + "i")) if dim in raw.variables else ""
    found = next((r for r in raws if edges in r.variables), None)
    if found is not None:
        zw = found[edges].values.astype(np.float64)
        top = zw[zw <= float(raw[dim][0])].max(initial=0.0)
        if top > 1e-3:
            raise ValueError(f"{HEAD}: the first level of {da.name} begins at {top:g} m, not at the surface; {remedy}")


def load_grid(path, zw: Optional[np.ndarray] = None) -> Grid:
    """Read the static file of a run.

    Parameters
    ----------
    path : str
        ``ocean_static.nc``.
    zw : np.ndarray, optional
        The interfaces of the levels (:func:`level_axis`), for a 3-D run.

    Returns
    -------
    Grid

    Raises
    ------
    ValueError
        Naming what is missing or not supported.
    """
    with static_of(open_raw_file(path), _joints) as ds:
        def values(*names, needed=True):
            name = next((n for n in names if n in ds.variables), None)
            if name is None:
                if not needed:
                    return None
                raise ValueError(f"{HEAD}: {path} holds no {' or '.join(names)}; mesh.meshpath is the static "
                                 f"file of the run (ocean_static.nc), or the file of deptho of a CMIP6 archive. It holds {held([ds])}")
            var = ds[name]
            a = np.squeeze(var.values).astype(np.float64)
            if a.ndim != 2:
                raise ValueError(f"{HEAD}: {name} {var.dims} of {path} is no map")
            for fill in ("_FillValue", "missing_value"):
                if fill in var.attrs:
                    a[a == np.float64(np.ravel(var.attrs[fill])[0])] = np.nan
            return np.where(np.abs(a) < 1e19, a, np.nan)

        lon, lat, lon_q, lat_q = (values(n) for n in ("geolon", "geolat", "geolon_c", "geolat_c"))
        depth, area = np.nan_to_num(values(*DEPTH)), np.nan_to_num(values(*AREA))
        wet = values("wet", needed=False)
        depth = np.where((depth > 0) & (True if wet is None else np.nan_to_num(wet) > 0.5), depth, 0.0)
        shift = _corner_shift(lon_q, lat_q, lon, lat, depth > 0, path)
        wrap, fold = _joints(lon, lon_q, lat, lat_q, shift)
        # the water of a strait narrower than its cell passes through the open width
        width_u, width_v = (np.nan_to_num(values(*n)) for n in (("dyCuo", "dyCu"), ("dxCvo", "dxCv")))
        # they say which sides of the edge and of masked cells let water in
        open_u, open_v = (np.nan_to_num(values(n)) > 0.5 for n in ("wet_u", "wet_v"))
        axes = {str(d): ds[d].values.astype(np.float64) for d in ds.dims
                if d in ds.variables and ds[d].ndim == 1}
        rho = next((float(np.ravel(ds[n].values)[0]) for n in ("rhozero", "Rho_0") if n in ds.variables), None)
    (ny, nx), (nyq, nxq) = depth.shape, lon_q.shape
    if zw is not None and depth.max() > zw[-1] + 0.01:
        raise ValueError(f"{HEAD}: the levels end at {zw[-1]:g} m and the sea floor lies at {depth.max():g} m; a 3-D "
                         "run needs all levels: do not cut the files in depth")
    for name, a, want in (("geolat", lat, (ny, nx)), (AREA[0], area, (ny, nx)), ("geolat_c", lat_q, (nyq, nxq)),
                          ("dyCu", width_u, (ny, nxq)), ("dxCv", width_v, (nyq, nx)),
                          ("wet_u", open_u, (ny, nxq)), ("wet_v", open_v, (nyq, nx))):
        if a.shape != want:
            raise ValueError(f"{HEAD}: {name} of {path} has {a.shape} points, {want} are needed for "
                             f"{ny} x {nx} cells and {nyq} x {nxq} corners")
    return Grid(lon_q=lon_q, lat_q=lat_q, shift=shift, wrap=wrap, fold=fold, depth=depth, area=area, width_u=width_u, width_v=width_v,
                open_u=open_u, open_v=open_v, axes=axes, zw=zw, rho0=rho)


def levels_of(depth: np.ndarray, zw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The wet levels of cells of this depth and the thickness (m) of the lowest one.  A bottom layer
    thinner than :data:`THIN` of its level is left out."""
    dz = np.diff(zw)
    levels = np.searchsorted(zw[:-1], depth, side="left").astype(np.int32)      # tops above the floor
    low = np.maximum(levels - 1, 0)
    bottom = np.minimum(depth - zw[low], dz[low])
    thin = (levels > 1) & (bottom < THIN * dz[low])
    levels = levels - thin.astype(np.int32)
    return levels, np.where(levels == 0, 0.0, np.where(thin, dz[np.maximum(levels - 1, 0)], bottom))


def build_mesh(grid: Grid, name: str, *, rotate=None, r_earth: Optional[float] = None,
               rho0: Optional[float] = None) -> Mesh:
    """The quadrilateral mesh of a grid: wet cells, then one ring of land cells.

    Parameters
    ----------
    grid : Grid
    name : str
    rotate : callable, optional
        ``rotate(lon, lat)``: the corners in the frame of the run.
    r_earth : float, optional
        ``mesh.r_earth``.
    rho0 : float, optional
        ``mesh.rho0``.

    Returns
    -------
    Mesh
        With ``sides`` and ``reader_data`` (:class:`ReaderData`).

    Raises
    ------
    ValueError
        No wet cell; a wet cell at a pole or with a corner without a place.
    """
    (ny, nx), (Ny, file_x), o = grid.depth.shape, grid.lon_q.shape, grid.shift
    # around the Earth: a column of corners for each of cells, the one more of a symmetric file is the first
    Nx = nx if grid.wrap else file_x
    # the cell with the corner [J, I] in its south-west is [J + o, I + o]
    j, i = (np.arange(n) + o for n in (Ny, Nx))
    if grid.wrap:
        i %= nx
    has_cell = np.zeros((Ny, Nx), bool)
    has_cell[:-1] = ((j < ny)[:, None] & (i < nx))[:-1]
    if not grid.wrap:
        has_cell[:, -1] = False
    # the column across the fold of the sides in the last row
    mirror = None if grid.fold is None else (grid.fold - 1 - np.arange(Nx)) % Nx

    def on_raster(a, dj, di):
        """``a[J + dj, I + di]`` at every corner, 0 beyond the edge of the file."""
        out = np.zeros((Ny, Nx), a.dtype)
        part = a[dj:dj + Ny, (np.arange(Nx) + di) % Nx] if grid.wrap else a[dj:dj + Ny, di:di + Nx]
        out[:part.shape[0], :part.shape[1]] = part
        return out

    depth, area = on_raster(grid.depth, o, o), on_raster(grid.area, o, o)
    placed = (np.isfinite(grid.lon_q) & np.isfinite(grid.lat_q))[:, :Nx]
    pair = placed & np.roll(placed, -1, axis=1)
    corners = np.zeros_like(placed)
    corners[:-1] = pair[:-1] & pair[1:]
    if not grid.wrap:
        corners[:, -1] = False
    wet = depth > 0
    blank = int(np.count_nonzero(wet & has_cell & ~corners))
    if blank:
        raise ValueError(f"{HEAD}: {blank} wet cells have a corner without a place (geolon_c, geolat_c blank): "
                         "the static file was written with land processors left out; fill the two from "
                         "ocean_hgrid.nc of the run")

    # a side is as deep as the shallower of its cells; where the mask of the model lets water in from a
    # masked cell or over the edge of the file, as the one cell
    def side_depth(axis, mask):
        here = np.where(has_cell, depth, 0.0)
        behind = np.roll(here, 1, axis=axis)
        if axis == 0 or not grid.wrap:
            behind[(slice(None),) * axis + (0,)] = 0.0
        if axis == 0 and mirror is not None:
            here[-1] = here[-2, mirror]
        lower, one = np.minimum(here, behind), np.maximum(here, behind)
        beyond = mask & (lower == 0) & (one > 0)
        return np.where(mask, np.where(beyond, one, lower), 0.0), beyond

    depth_u, beyond_u = side_depth(1, on_raster(grid.open_u, o, 0))
    depth_v, beyond_v = side_depth(0, on_raster(grid.open_v, 0, o))
    # no land cell behind an open boundary
    land = ~wet & corners
    land &= ~(beyond_u | beyond_v)
    land &= ~np.roll(beyond_u, -1, axis=1)          # column 0 of a grid that is not closed has no cell behind
    land[:-1] &= ~beyond_v[1:]

    def of(a):
        def at(ids):
            d = a.reshape(-1)[ids]
            if grid.zw is None:
                return (d > 0).astype(np.int32), np.where(d > 0, d, 0.0)
            return levels_of(d, grid.zw)
        return at

    def columns(cells, u_ids, v_ids):
        return of(depth)(cells), of(depth_u)(u_ids), of(depth_v)(v_ids)

    lon, lat = (np.where(placed, a[:, :Nx], 0.0) for a in (grid.lon_q, grid.lat_q))
    mesh, ids = build_raster_mesh(
        RasterGrid(*((lon, lat) if rotate is None else rotate(lon, lat)), wrap=grid.wrap, has_cell=has_cell,
                   wet=wet, land=land, width_u=on_raster(grid.width_u, o, 0),
                   width_v=on_raster(grid.width_v, 0, o), area=area, zw=grid.zw,
                   fold=grid.fold),
        name, HEAD, columns, r_earth)

    (uj, ui), (vj, vi) = divmod(ids.used[:ids.n_u], Nx), divmod(ids.used[ids.n_u:] - Ny * Nx, Nx)
    cj, ci = divmod(ids.cells, Nx)
    n, K = mesh.sides.n_wet, 0 if grid.zw is None else grid.zw.size - 1
    edge = int(np.count_nonzero((mesh.sides.side_cells[:, 1] < 0) & (ids.side_levels > 0)))
    lost = int(np.count_nonzero(grid.depth > 0)) - n
    mesh.reader_data = ReaderData(
        cells=np.minimum(cj + o, ny - 1) * nx + ((ci + o) % nx if grid.wrap else np.minimum(ci + o, nx - 1)),
        u_ids=(uj + o) * file_x + ui, v_ids=vj * nx + (vi + o) % nx, side_levels=ids.side_levels,
        depth=depth.reshape(-1)[ids.cells[:n]], shape=(ny, nx), shape_q=(Ny, file_x),
        axes=grid.axes, rho0=grid.rho0 if rho0 is None else rho0,
        layout=(f"{ny} x {nx} cells (rows x columns), {'not symmetric' if o else 'symmetric'} (corner [j, i] "
                f"{'north-east' if o else 'south-west'} of cell [j, i]), "
                + ("closed around the Earth, " if grid.wrap else "")
                + ("folded in the north, " if grid.fold is not None else "")
                + (f"{K} levels, " if K else "") + f"{edge} open sides at the edge"
                + (f"; {lost} wet cells at the edge of the files have no side there and are left out" if lost else "")))
    return mesh
