"""The mesh of an Oceananigans output file: a ``LatitudeLongitudeGrid``, a ``TripolarGrid`` or another
curvilinear grid on the sphere, with a sea floor.

The file holds the faces and centres of its axes, so the corners of the cells are known, and it
has one face more than cells in a bounded direction: no row or column is lost.  u lies on the
west, v on the south side of a cell, layer 0 is the deepest; heights are positive up.  The names
hold Greek letters, written here as escapes.

A curvilinear file has the places of its points in arrays of two dimensions, which have no values of
their own: :func:`open_file` gives them the names of the other grid, so that nothing behind it knows.
A tripolar grid is folded in the north (``tripolar_grid.jl`` of the model): through the last row of v,
which is then there twice, or through the centres of the last row of cells, which is there twice and
has no row of v north of it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import xarray as xr

from ...core.mesh import Mesh
from .._raster import RasterGrid, build_raster_mesh, is_folded
from .._records import held, open_raw_file, uneven_records

HEAD = "Oceananigans reader"

LON_F, LON_C = "\u03bb_faa", "\u03bb_caa"
LAT_F, LAT_C = "\u03c6_afa", "\u03c6_aca"
WIDTH_U, WIDTH_V = "\u0394y_fca", "\u0394x_cfa"
#: of a curvilinear file: its dimensions, the variable whose first row or column stands for their
#: values, the corners and the centres of the cells, the area
CURVED = {"i_faa": LON_F, "i_caa": LON_C, "j_afa": LAT_F, "j_aca": LAT_C}
_LINES = {LON_F: "\u03bb_fca", LON_C: "\u03bb_cfa", LAT_F: "\u03c6_cfa", LAT_C: "\u03c6_fca"}
CORNERS, CENTRES, AREA = ("\u03bb_ffa", "\u03c6_ffa"), ("\u03bb_cca", "\u03c6_cca"), "Az_cca"
#: the sea surface height as users write it, and as the model calls it
ETA = ("eta", "\u03b7")
#: the last two dimensions of a variable at the cell centres, of u and of v
CENTRE, ON_U, ON_V = (LAT_C, LON_C), (LAT_C, LON_F), (LAT_F, LON_C)
#: ``schedule`` of a file of means
MEANS = "AveragedTimeInterval"

EDGES = ("west", "east", "south", "north")


@dataclass(frozen=True)
class Grid:
    """What one output file says about the grid; layer 0 is the top one.  Of a curvilinear grid
    ``lon_f`` to ``lat_c`` are the places along its first row or column."""
    lon_f: np.ndarray           #: (nx+1,), or (nx,) where the columns close around the Earth
    lat_f: np.ndarray           #: (ny+1,)
    lon_c: np.ndarray
    lat_c: np.ndarray
    depth_c: np.ndarray         #: (K,) depth (m) of the layer centres
    zw: Optional[np.ndarray]    #: (K+1,) interfaces (m, down); None = the file holds no whole layers
    levels: np.ndarray          #: (ny, nx) int32, wet layers
    bottom: np.ndarray          #: (ny, nx) thickness (m) of the lowest one; without ``zw`` the depth
    width_u: np.ndarray         #: (ny, lon_f.size)
    width_v: np.ndarray         #: (ny+1, nx)
    radius: float               #: of the model's sphere (m)
    outer_open: dict            #: edge -> bool per row or column: water flows through its outer side
    moves: bool                 #: the vertical axis is the one of layers that move
    has_eta: bool
    attrs: dict                 #: global attributes of the file
    dated: bool                 #: its clock holds dates
    #: of a curvilinear grid: longitude and latitude of the corners ``(lat_f.size, lon_f.size)``, area
    #: (m2) of the cells, ``RasterGrid.fold`` and ``fold_in_cells``
    corners: Optional[Tuple[np.ndarray, np.ndarray]] = None
    area: Optional[np.ndarray] = None
    fold: Optional[int] = None
    fold_in_cells: bool = False

    @property
    def wrap(self) -> bool:
        return self.lon_f.size == self.lon_c.size


@dataclass(frozen=True)
class ReaderData:
    """``mesh.reader_data``: how to read a record (flat indices into the arrays of the files)."""
    cells: np.ndarray           #: (E,) cell of each element; any cell for land outside the file
    u_ids: np.ndarray           #: the sides of the mesh: all of u, then all of v
    v_ids: np.ndarray
    side_levels: np.ndarray     #: (S,) open layers, 0 = land
    axes: dict                  #: the coordinates ``xg, yg, x, y`` of the opened dataset
    depth_c: np.ndarray         #: (K,) depth (m) of the layer centres
    has_levels: bool
    moves: bool                 #: the layers of a 3-D run are to move
    time_origin: Optional[str]  #: ``mesh.time_origin``
    #: edge -> the outer sides of water taken as walls: their places in ``side_levels``, and in the
    #: rows or columns of the files
    walls: dict
    layout: str


def open_file(path) -> xr.Dataset:
    """One file as it is; the dimensions of a curvilinear one renamed to those of a lon-lat grid, with the
    places along the first row or column as their values: they tell one grid from another."""
    raw = open_raw_file(path)
    curved = {old: new for old, new in CURVED.items() if old in raw.dims}
    if not curved:
        return raw
    out = raw.rename(curved)
    along = {}
    for dim, name in _LINES.items():
        if dim in out.dims and name in out.variables:
            line = out[name].variable
            along[dim] = (dim, line.isel({d: 0 for d in line.dims if d != dim}).values.astype(np.float64))
    out = out.assign_coords(along)
    out.set_close(raw.close)
    return out


def velocity_name(raws, which: str, given: Optional[str], hint: str = "") -> str:
    """The name of u or v in the files: the configured one, else ``which`` itself."""
    name = given or which
    if not any(name in r.variables for r in raws):
        raise ValueError(f"{HEAD}: {name} is not in the files, which hold {held(raws)}; "
                         f"set mode.var_{which}{hint}")
    return name


def span(seconds) -> str:
    """A length of time in words."""
    for unit, size in (("day", 86400.0), ("hour", 3600.0), ("minute", 60.0), ("second", 1.0)):
        if seconds >= size:
            break
    n = seconds / size
    return f"{n:g} {unit}{'' if n == 1 else 's'}"


def means(attrs) -> Tuple[Optional[float], Optional[float]]:
    """Averaging window and output interval (s) of a file of means; None where unknown."""
    if attrs.get("schedule") != MEANS:
        return None, None

    def number(name):
        value = attrs.get(name)
        return float(value) if isinstance(value, (int, float, np.number)) else None
    return number("time_averaging_window"), number("interval")


def _refuse_other_grids(ds, path) -> None:
    if re.search(r"_rank\d+\.nc$", str(path)):
        raise ValueError(f"{HEAD}: {path} is the file of one rank; join the ranks first")
    names = set(map(str, ds.variables)) | set(map(str, ds.dims))
    if names & {"xC", "xF", "yC", "yF", "zC", "zF"}:
        raise ValueError(f"{HEAD}: the names xC, yC, zC are those of Oceananigans before 0.96, "
                         "without the grid in the file; write the output again with 0.96 or later")
    if names & {"x_caa", "x_faa", "y_aca", "y_afa"}:
        raise ValueError(f"{HEAD}: the grid is a box in metres (x_caa, y_aca): it has no place on "
                         "the Earth; only grids on the sphere are supported")
    if _is_curvilinear(ds):
        missing = [n for n in (*CORNERS, *CENTRES, *_LINES.values()) if n not in names]
        if missing:
            raise ValueError(f"{HEAD}: {path} has no {', '.join(missing)}, the places of the points of a "
                             "curvilinear grid: write the file with the model's NetCDFWriter")
    missing = [n for n in (LON_F, LON_C, LAT_F, LAT_C) if n not in names]
    if missing:
        raise ValueError(f"{HEAD}: {path} has no {', '.join(missing)}, the axes of a "
                         f"LatitudeLongitudeGrid; it holds {', '.join(sorted(names))}")
    if "output_includes_halos" in ds.attrs:
        raise ValueError(f"{HEAD}: the file holds halo cells; write it with with_halos = false")
    missing = [n for n in (WIDTH_U, WIDTH_V, *((AREA,) if _is_curvilinear(ds) else ())) if n not in names]
    if missing:
        raise ValueError(f"{HEAD}: {', '.join(missing)} is not in the file: write it with "
                         "include_grid_metrics = true")
    if "bottom_height" not in names:
        raise ValueError(f"{HEAD}: bottom_height is not in the file: write it with "
                         "include_grid_metrics = true; a run without an immersed boundary (a flat "
                         "floor everywhere) has none and is not supported")


def _is_curvilinear(ds) -> bool:
    """Whether a file opened by :func:`open_file` had no axes of its own."""
    return any(name in ds.variables for name in (*CORNERS, *CENTRES))


def _points(lon, lat) -> np.ndarray:
    """Places (deg) as points of the unit sphere, the three coordinates first."""
    lon, lat = np.deg2rad(lon), np.deg2rad(lat)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def _joints(corners, centres, width_v, radius: float) -> Tuple[Optional[int], bool]:
    """``RasterGrid.fold`` and ``fold_in_cells`` of a curvilinear grid.  Refused where the sizes of the
    arrays are those of a grid that closes or is folded and the places of the points are not."""
    (ny, nx), (nyf, nxf) = centres[0].shape, corners[0].shape
    part = "a part of the grid (indices of the writer) is not supported"
    if (nyf - ny, nxf - nx) not in ((0, 0), (1, 0), (1, 1)):
        raise ValueError(f"{HEAD}: {ny} x {nx} cells with {nyf} x {nxf} corners (rows x columns): {part}")
    if nxf > nx:
        return None, False
    # the south side of the last column ends where the first column begins
    lon, lat = (np.deg2rad(a[:, [-1, 0]]) for a in corners)
    chord = np.sqrt(np.sin(0.5 * (lat[:, 1] - lat[:, 0])) ** 2
                    + np.cos(lat[:, 0]) * np.cos(lat[:, 1]) * np.sin(0.5 * (lon[:, 1] - lon[:, 0])) ** 2)
    length = 2.0 * radius * np.arcsin(np.clip(chord, 0.0, 1.0))
    # and its centre lies between its two sides of u, not beside them
    first, last = (_points(*(a[:, k] for a in corners)) for k in (0, -1))
    middle = (first[:, 1:] + last[:, 1:] + first[:, :-1] + last[:, :-1]) / 4.0
    off = np.linalg.norm(middle - _points(*(a[:nyf - 1, -1] for a in centres)), axis=0) * radius
    if (np.median(np.abs(length - width_v[:, -1])) > 0.01 * np.median(width_v[:, -1])
            or not np.median(off) < 0.5 * np.median(width_v[:, -1])):
        raise ValueError(f"{HEAD}: {nx} columns of cells with {nxf} faces that do not close around the Earth: "
                         f"a box periodic in x, or {part}")
    column = np.arange(nx)
    if nyf > ny:
        return (0 if nx % 2 == 0 and is_folded(corners[0][-1], corners[1][-1], -column % nx) else None), False
    # a pole of the grid on a side of u, or at the centre of a cell.  The two copies of a cell have one place;
    # the last centres before a fold through the corners are only near to each other
    for fold in (0, nx - 1):
        if nx % 2 == 0 and is_folded(centres[0][-1], centres[1][-1], (fold - 1 - column) % nx, 0.01):
            return fold, True
    raise ValueError(f"{HEAD}: {ny} rows of cells with {nyf} faces, and the last row is not folded: {part}")


def _refuse_open_ends(lon_f, lon_c, lat_f, lat_c) -> None:
    """As many faces as cells: only columns that close around the Earth."""
    if lat_f.size != lat_c.size + 1:
        raise ValueError(f"{HEAD}: {lat_c.size} rows of cells with {lat_f.size} faces, "
                         f"{lat_c.size + 1} are needed: a part of the grid (indices of the writer) "
                         "is not supported")
    # the last cell reaches as far beyond its centre as it does before it
    if lon_f.size != lon_c.size + 1 and not (
            lon_f.size == lon_c.size
            and abs(2.0 * lon_c[-1] - lon_f[-1] - lon_f[0] - 360.0) < 1e-3 * (lon_c[-1] - lon_f[-1])):
        raise ValueError(f"{HEAD}: {lon_c.size} columns of cells with {lon_f.size} faces that do not "
                         "close around the Earth: a box periodic in longitude or a part of the grid "
                         "(indices of the writer) is not supported")


def outer_flow(u, v, wrap: bool, folded: bool = False) -> dict:
    """Edge -> bool per row or column: whether water passes the outermost side of the grid, at any
    level in one of up to six uneven records of ``u`` and ``v`` ``(time[, z], y, x)``.  A record
    that is not looked at is checked when it is read (:func:`refuse_flow_through_walls`).  One of the two
    may be None: its edges are then left out."""
    out = {}
    for da, axis, edges in ((u, -1, EDGES[:2]), (v, -2, EDGES[2:])):
        if da is None or axis == -1 and wrap:
            continue
        n = da.shape[0]
        for edge, end in zip(edges, (0,) if axis == -2 and folded else (0, -1)):
            line = da.isel({da.dims[axis]: end})
            out[edge] = np.any([(np.nan_to_num(line[k].values) != 0).reshape(-1, line.shape[-1]).any(0)
                                for k in uneven_records(n)], axis=0)
    return out


def refuse_flow_through_walls(flow: dict, when) -> None:
    """Refuse the record of the time ``when`` where water crosses sides that were taken as walls;
    ``flow``: edge -> how many (:data:`ReaderData.walls`)."""
    if any(flow.values()):
        raise ValueError(f"{HEAD}: water crosses the edge of the grid at "
                         + ", ".join(f"{e} {k} sides" for e, k in flow.items() if k)
                         + f" in the record of {when}, but the speeds there are 0 in mesh.meshpath, a "
                         "wall, in the records looked at. Give as mesh.meshpath a file in which water "
                         "crosses this edge; one record is enough")


def _radius(lon, lat, width_u) -> float:
    """Of the model's sphere (m), from the corners (deg) and the lengths of the sides of u: their rows end
    at the corners of the next row, which a grid folded in its cells does not store for the last one."""
    lon, lat = np.deg2rad(lon), np.deg2rad(lat)
    chord = np.sqrt(np.sin(0.5 * np.diff(lat, axis=0)) ** 2
                    + np.cos(lat[1:]) * np.cos(lat[:-1]) * np.sin(0.5 * np.diff(lon, axis=0)) ** 2)
    angle = 2.0 * np.arcsin(np.clip(chord, 0.0, 1.0))
    good = angle > 1e-9
    return float(np.median(width_u[:len(angle)][good] / angle[good]))


def _beyond(lon, lat, wrap: bool, north: bool) -> Tuple[np.ndarray, np.ndarray]:
    """The corners with one row or column more at each outer edge, as far away as the last two are apart;
    ``north``: there too."""
    p = _points(lon, lat)
    if not wrap:
        p = np.concatenate([2 * p[..., :1] - p[..., 1:2], p, 2 * p[..., -1:] - p[..., -2:-1]], axis=2)
    p = np.concatenate([2 * p[:, :1] - p[:, 1:2], p, *((2 * p[:, -1:] - p[:, -2:-1],) if north else ())], axis=1)
    p /= np.linalg.norm(p, axis=0)
    return np.rad2deg(np.arctan2(p[1], p[0])), np.rad2deg(np.arcsin(np.clip(p[2], -1.0, 1.0)))


def load_grid(path, var_u: Optional[str] = None, var_v: Optional[str] = None,
              var_eta: Optional[str] = None) -> Grid:
    """Read the grid of one run from an output file.

    Parameters
    ----------
    path : str
        A file with ``bottom_height`` and the side lengths.  Its u and v tell which outer sides
        are open: the model writes a wall and an open boundary alike.
    var_u, var_v, var_eta : str, optional
        The names of the ``mode`` section.

    Returns
    -------
    Grid

    Raises
    ------
    ValueError
        Naming what is missing or not supported.
    """
    with open_file(path) as ds:
        _refuse_other_grids(ds, path)

        def values(name):
            return ds[name].values.astype(np.float64)

        lon_f, lon_c, lat_f, lat_c = (values(n) for n in (LON_F, LON_C, LAT_F, LAT_C))
        width_u, width_v, curved = values(WIDTH_U), values(WIDTH_V), {}
        if _is_curvilinear(ds):
            corners = tuple(values(n) for n in CORNERS)
            radius = _radius(*corners, width_u)
            fold, in_cells = _joints(corners, tuple(values(n) for n in CENTRES), width_v, radius)
            curved = dict(corners=corners, area=values(AREA), fold=fold, fold_in_cells=in_cells)
        else:
            _refuse_open_ends(lon_f, lon_c, lat_f, lat_c)
            radius = float(np.median(width_u / np.deg2rad(np.diff(lat_f))[:, None]))
        axis = "r" if "r_aaf" in ds.variables else "z"
        depth_c, zw = (0.0 - values(axis + end)[::-1] for end in ("_aac", "_aaf"))
        if zw.size != depth_c.size + 1:
            zw = None
        elif abs(zw[0]) > 1e-3:
            raise ValueError(f"{HEAD}: the top of the grid lies at {-zw[0]:g} m; depths are counted "
                             "from the sea surface at 0 m")

        floor = 0.0 - values("bottom_height")
        if "peripheral_nodes_ccc" in ds.variables:
            wet = values("peripheral_nodes_ccc")[::-1] == 0
        elif zw is None:
            wet = floor[None] > 0
        else:
            # a cell is dry when its top lies at or below the floor, kept in single precision
            wet = zw[:-1, None, None] < floor * (1.0 - 1e-6)
        if zw is None:
            wet = wet[:1]
        levels = np.count_nonzero(wet, axis=0).astype(np.int32)
        under_land = (wet & (np.arange(len(wet))[:, None, None] >= levels)).any(axis=0)
        if under_land.any():
            raise ValueError(f"{HEAD}: {np.count_nonzero(under_land)} columns have land above water "
                             "(an ice shelf): not supported")
        if zw is None:
            bottom = floor
        else:
            low = np.maximum(levels - 1, 0)
            bottom = np.minimum(floor - zw[low], np.diff(zw)[low])

        wrap, folded = lon_f.size == lon_c.size, curved.get("fold") is not None
        flow = {e: np.zeros(lat_c.size if e in EDGES[:2] else lon_c.size, bool)
                for e in EDGES[2 if wrap else 0:3 if folded else 4]}
        # a file of one of the two shows its own edges; other dimensions are refused at the opening
        speeds = (ds[n] if n in ds.variables and ds[n].size and ds[n].dims[-2:] == on else None
                  for n, on in ((var_u or "u", ON_U), (var_v or "v", ON_V)))
        flow.update(outer_flow(*speeds, wrap, folded))
        return Grid(
            lon_f=lon_f, lat_f=lat_f, lon_c=lon_c, lat_c=lat_c, depth_c=depth_c, zw=zw, levels=levels,
            bottom=np.where(levels > 0, bottom, 0.0), width_u=width_u, width_v=width_v,
            radius=radius, outer_open=flow,
            moves=axis == "r", has_eta=any(n in ds.variables for n in ((var_eta,) if var_eta else ETA)),
            attrs=dict(ds.attrs), dated=" since " in str(ds["time"].attrs.get("units", "")), **curved)


def _layout(grid: Grid, walls: dict, moves: bool, origin: Optional[str]) -> str:
    """One line on how the grid was read; ``walls``: edge -> (closed, all) outer sides of water."""
    ny, nx = grid.levels.shape
    of_layers = ("layers at rest" + ("" if not grid.moves else " (mesh.moving_layers: off)") if not moves
                 else "layers move with eta (r axes)" if grid.has_eta
                 else "axes of moving layers (r), but no eta in this file")
    shut = [e for e, (closed, n) in walls.items() if closed == n > 0]
    flow = [e + (f" ({n - closed} of {n} sides)" if closed else "")
            for e, (closed, n) in walls.items() if closed < n]
    edges = [f"{what}: {', '.join(names)}" for what, names in (("walls", shut), ("open", flow)) if names]
    window, interval = means(grid.attrs)
    kind = ("" if grid.attrs.get("schedule") != MEANS else "; means" if window is None else
            f"; means over {span(window)}")
    start = grid.attrs.get("start_date")
    clock = ("dates in the files" if grid.dated else
             f"origin {origin} (mesh.time_origin)" if origin else
             f"origin {start} (start_date of the file)" if start else
             "seconds without a date; mesh.time_origin gives one")
    fold = ("" if grid.fold is None else "folded in the north; " if not grid.fold_in_cells else
            "folded in the north (half of the last row of cells is a copy); ")
    return (f"{ny} x {nx} cells (rows x columns), {len(grid.depth_c)} levels, "
            f"{'' if grid.corners is None else 'curvilinear; '}"
            f"{'periodic in x; ' if grid.wrap else ''}{fold}{'; '.join(edges) or 'land at every edge'}; "
            f"{of_layers}{kind}; {clock}")


def build_mesh(grid: Grid, name: str, *, rotate=None, r_earth: Optional[float] = None,
               moving_layers: str = "auto", time_origin: Optional[str] = None) -> Mesh:
    """The quadrilateral mesh of a grid: wet cells, then one ring of land cells.

    The raster has one cell more on every side than the file, so that a wall at the edge of the
    grid is a coast like any other.

    Parameters
    ----------
    grid : Grid
    name : str
    rotate : callable, optional
        ``rotate(lon, lat)``: the corners in the frame of the run.
    r_earth : float, optional
        ``mesh.r_earth``.
    moving_layers, time_origin : str, optional
        The options of the ``mesh:`` section.

    Returns
    -------
    Mesh
        With ``sides`` and ``reader_data`` (:class:`ReaderData`).

    Raises
    ------
    ValueError
        No wet cell; a wet cell at a pole.
    """
    folded = grid.fold is not None
    (ny, nx), wrap, west = grid.levels.shape, grid.wrap, 0 if grid.wrap else 1

    def longer(a):
        return np.r_[2.0 * a[0] - a[1], a, 2.0 * a[-1] - a[-2]]

    if grid.corners is None:
        lon_f = grid.lon_f if wrap else longer(grid.lon_f)
        lat_f = np.clip(longer(grid.lat_f), -90.0, 90.0)
        lon, lat = np.meshgrid(lon_f, lat_f)
        dlon = np.diff(lon_f, append=lon_f[0] + 360.0 if wrap else lon_f[-1])
        dsin = np.diff(np.sin(np.deg2rad(lat_f)), append=np.sin(np.deg2rad(lat_f[-1])))
        area = grid.radius ** 2 * dsin[:, None] * np.deg2rad(dlon)
    else:
        # the row beyond a fold in the cells is not read (RasterGrid.fold_in_cells)
        lon, lat = _beyond(*grid.corners, wrap, not folded or grid.fold_in_cells)
    shape = Ny, Nx = lon.shape

    def on_raster(a, fill):
        out = np.full(shape, fill, a.dtype)
        out[1:1 + a.shape[0], west:west + a.shape[1]] = a
        return out

    has_cell = np.ones(shape, bool)
    has_cell[-1] = False
    has_cell[:, -1] &= wrap
    levels, bottom = on_raster(grid.levels, 0), on_raster(grid.bottom, 0.0)
    if grid.corners is not None:
        area = on_raster(grid.area, 0.0)
    wet, land = levels > 0, levels == 0

    # beyond an open outer side: no land, and the side is as thick as its one cell
    side_levels_of, side_bottom_of = levels.copy(), bottom.copy()
    rows, cols = np.s_[1:1 + ny], np.s_[west:west + nx]
    places = {"west": (np.s_[rows, 0], np.s_[rows, 1]), "east": (np.s_[rows, nx + 1], np.s_[rows, nx]),
              "south": (np.s_[0, cols], np.s_[1, cols]),
              "north": (np.s_[ny + 1, cols], np.s_[ny, cols])}
    if folded and not grid.fold_in_cells:       # north of the last row lies that row itself
        for a in (side_levels_of, side_bottom_of):
            a[ny + 1] = a[ny][(grid.fold - 1 - np.arange(nx)) % nx]
    for edge, is_open in grid.outer_open.items():
        outside, inside = places[edge]
        land[outside] = ~is_open
        side_levels_of[outside] = np.where(is_open, levels[inside], 0)
        side_bottom_of[outside] = np.where(is_open, bottom[inside], 0.0)
    if not wrap:
        flow = grid.outer_open
        for j, row, end in ((0, "south", 0), (ny + 1, "north", -1)):       # only a grid that closes is folded
            for i, column, last in ((0, "west", 0), (nx + 1, "east", -1)):
                land[j, i] = not (flow[row][last] or flow[column][end])

    layers = np.array([np.inf]) if grid.zw is None else np.diff(grid.zw)

    def of_sides(a, b):
        """Open levels and the thickness of the lowest one between the raster cells a and b."""
        n_a, n_b = side_levels_of.reshape(-1)[a], side_levels_of.reshape(-1)[b]
        n = np.minimum(n_a, n_b)
        full = layers[np.maximum(n - 1, 0)]
        e3 = np.minimum(*(np.where(n == m, side_bottom_of.reshape(-1)[c], full)
                          for m, c in ((n_a, a), (n_b, b))))
        return n, np.where(n > 0, e3, 0.0)

    def columns(cells, u_ids, v_ids):
        j, i = divmod(u_ids, Nx)
        return ((levels.reshape(-1)[cells], bottom.reshape(-1)[cells]),
                of_sides(j * Nx + (i - 1) % Nx, u_ids), of_sides(v_ids - Nx, v_ids))

    mesh, ids = build_raster_mesh(
        RasterGrid(*((lon, lat) if rotate is None else rotate(lon, lat)), wrap=wrap, has_cell=has_cell,
                   wet=wet, land=land, width_u=on_raster(grid.width_u, 0.0),
                   width_v=on_raster(grid.width_v, 0.0),
                   area=area, zw=grid.zw, fold=grid.fold, fold_in_cells=grid.fold_in_cells),
        name, HEAD, columns, r_earth)

    n_u = ids.n_u
    (uj, ui), (vj, vi) = divmod(ids.used[:n_u], Nx), divmod(ids.used[n_u:] - Ny * Nx, Nx)
    cj, ci = divmod(ids.cells, Nx)
    outer = {}
    if not wrap:
        outer.update(west=(np.flatnonzero(ui == 1), uj), east=(np.flatnonzero(ui == nx + 1), uj))
    outer["south"] = (np.flatnonzero(vj == 1), vi)
    if not folded:
        outer["north"] = (np.flatnonzero(vj == ny + 1), vi)
    first = {"west": 0, "east": 0, "south": n_u, "north": n_u}
    walls, count = {}, {}
    for edge, (at, along) in outer.items():
        closed = ids.side_levels[at + first[edge]] == 0
        walls[edge] = (at[closed] + first[edge], along[at[closed]] - (1 if edge in EDGES[:2] else west))
        count[edge] = (int(closed.sum()), at.size)
    moves = grid.moves and moving_layers == "auto"
    mesh.reader_data = ReaderData(
        cells=np.clip(cj - 1, 0, ny - 1) * nx + np.clip(ci - west, 0, nx - 1),
        u_ids=(uj - 1) * grid.lon_f.size + ui - west, v_ids=(vj - 1) * nx + vi - west,
        side_levels=ids.side_levels,
        axes={"xg": grid.lon_f, "yg": grid.lat_f, "x": grid.lon_c, "y": grid.lat_c},
        depth_c=grid.depth_c, has_levels=grid.zw is not None, moves=moves, time_origin=time_origin,
        walls=walls,
        layout=_layout(grid, count, moves, time_origin))
    return mesh
