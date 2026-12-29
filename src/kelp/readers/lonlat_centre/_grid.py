"""The mesh of currents given at the centres of a longitude-latitude grid.

The cells are those of the grid itself: their corners lie half way between the points of the
files, so every wet point is a cell and the coast is a wall.  Land is what has no number in the
first record of the currents.  In 3-D the floor comes from the static file, because the currents
may go on below it: the layers under the floor are cut and the lowest one is partial.  The speeds of
the sea ice have no number in open water: in a run on them land is what has no floor in the static file.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import xarray as xr

from ...core.geometry import METERS_PER_DEG_LAT
from ...core.mesh import Mesh
from .. import files_text, set_meshpath
from .._lonlat import TIME_DIMS, AxisNames, find_coord, lonlat_axes
from .._raster import EDGES, RasterGrid, build_raster_mesh
from .._records import files, held, holders, join, open_raw_file
from .._sides import refuse_other_times

HEAD = "cell-centre reader"
#: a cell needs this much water (m), its lowest layer too
THIN = 0.1
#: part of the standard_name of an ice velocity
SEA_ICE = "sea_ice"
#: points of two files are the same within this part of the spacing
SAME_POINT = 0.01

#: of each component: the direction in its standard_name, the usual name, and how a name begins
#: that belongs to the other horizontal one
_ROLES = {"u": ("eastward", "uo", "vo"), "v": ("northward", "vo", "u"), "w": ("upward", "wo", None)}


@dataclass(frozen=True)
class ReaderData:
    """``mesh.reader_data``: how to read a record."""
    cells: np.ndarray           #: (E,) flat index of each element in the rows and columns of the files
    n_u: int                    #: number of sides that carry u (W, E); those with v follow
    side_levels: np.ndarray     #: (S,) open levels, 0 = land
    lon: np.ndarray             #: the axes as in the files
    lat: np.ndarray
    z: Optional[np.ndarray]     #: (K,) levels (m); None in 2-D
    layout: str
    of_ice: bool = False        #: made for the speeds of the sea ice: land comes from the static file
    told: set = field(default_factory=set)      #: what this run has been warned about


def find_velocity(raws: Sequence[xr.Dataset], role: str, given: Optional[str], hint: str = "") -> str:
    """The name of ``u``, ``v`` or ``w`` in the files: the configured one, else the variable with
    its ``standard_name``, else its usual name; ``hint``: what else to do when there is none."""
    direction, usual, others = _ROLES[role]
    key = f"mode.var_{role}"
    if given:
        if not any(given in r.variables for r in raws):
            raise ValueError(f"{HEAD}: {key}: {given!r} is not in the files, which hold {held(raws)}")
        return given
    label = f"{direction}_sea_water_velocity"
    found = list(dict.fromkeys(str(n) for r in raws for n, v in r.data_vars.items()
                               if v.attrs.get("standard_name") == label))
    for n in found:
        if others and n.lower().startswith(others):
            raise ValueError(f"{HEAD}: {n} is labelled {label}; set mode.var_u and mode.var_v to say "
                             "which is which")
    if not found and any(usual in r.variables for r in raws):
        found = [usual]
    if not found:
        raise ValueError(f"{HEAD}: no {direction} velocity in the files, which hold {held(raws)}; "
                         + (hint or f"set {key}"))
    if len(found) > 1:
        raise ValueError(f"{HEAD}: {' and '.join(found)} are {'both' if len(found) == 2 else 'all'} "
                         f"{direction} velocities; set {key}")
    return found[0]


def points(raw: xr.Dataset, name: str) -> Tuple[np.ndarray, np.ndarray]:
    """The longitudes and latitudes of the last two dimensions of a variable, as in the file."""
    spec, dims = AxisNames(f"{HEAD}: ", "the reader"), raw[name].dims
    try:
        (lat, y), (lon, x) = (find_coord(raw, spec, c, "the file") for c in ("latitude", "longitude"))
    except ValueError:
        y = x = None
    if dims[-2:] != (y, x):
        raise ValueError(f"{HEAD}: lon and lat must be axes (1-D), known by their standard_name or "
                         f"units: a rotated or projected grid is not supported; {name} has the "
                         f"dimensions {dims}")
    return raw[lon].values, raw[lat].values


def levels(raw: xr.Dataset, name: str) -> Optional[np.ndarray]:
    """The depths (m) of the levels of a variable ``(time[, z], y, x)``; None without levels."""
    dims = raw[name].dims
    if len(dims) == 3:
        return None
    axis = raw[dims[1]] if len(dims) == 4 and dims[1] in raw.variables else None
    z = np.empty(0) if axis is None else axis.values.astype(np.float64)
    if not (z.size and z[0] >= 0 and (np.diff(z) > 0).all()
            and str(axis.attrs.get("positive", "down")).lower() == "down"):
        raise ValueError(f"{HEAD}: {name} has the dimensions {dims}; the second one must be the depth "
                         "in metres, positive down and growing downward from the surface")
    return z


def same_points(what: str, got: tuple, u_what: str, want: tuple) -> None:
    """Refuse a variable whose axes ``(lon, lat)`` are not those of u."""
    (x, y), (x_u, y_u) = got, want
    text = f"{what} has {y.size} x {x.size} points, {u_what} has {y_u.size} x {x_u.size}"
    for a, b, axis in ((x, x_u, "longitude"), (y, y_u, "latitude")):
        if a.size == b.size:
            far = np.abs(a - b) > SAME_POINT * np.abs(np.diff(b)).min()
            if not far.any():
                continue
            k = int(np.argmax(far))
            text += f", but {axis} {k} is {a[k]:.6g} against {b[k]:.6g}"
        raise ValueError(f"{HEAD}: {text}; all variables of a run must be on the points of the "
                         "currents")


@dataclass(frozen=True)
class Currents:
    """u and v of a run as in the files, not read yet."""
    paths: List[str]
    raws: List[xr.Dataset]          #: ``data.ncinput``
    v_raws: List[xr.Dataset]        #: ``data.ncinput_v``, else the same list
    u: xr.DataArray                 #: ``(time[, z], y, x)``
    v: xr.DataArray
    lon: np.ndarray
    lat: np.ndarray
    z: Optional[np.ndarray]

    @property
    def u_what(self) -> str:
        """u and its files, for a message."""
        return (f"{self.u.name} "
                f"({files_text([p for p, _ in holders(self.paths, self.raws, self.u.name, HEAD, TIME_DIMS)])})")

    def check(self, da: xr.DataArray, raws: Sequence[xr.Dataset], what: str) -> Optional[np.ndarray]:
        """Refuse a variable of other times or points than u; its levels."""
        raw = next(r for r in raws if da.name in r.variables)
        same_points(what, points(raw, da.name), self.u_what, (self.lon, self.lat))
        refuse_other_times(HEAD, what, da["time"].values, self.u_what, self.u["time"].values)
        return levels(raw, da.name)


def open_currents(path, v_path, mode_cfg) -> Currents:
    """Find u and v in ``data.ncinput`` and ``data.ncinput_v`` and join them over their files.

    Raises
    ------
    ValueError
        No or several candidates; axes that are not longitude and latitude; v at other
        times, points or levels; fewer than two levels in a 3-D run.
    """
    three_d = bool(getattr(mode_cfg, "Fdrift3D", False))
    paths = files(path, "ncinput", HEAD)
    raws = [open_raw_file(p) for p in paths]
    v_raws = [open_raw_file(p) for p in files(v_path, "ncinput_v", HEAD)] if v_path else raws
    u_name = find_velocity(raws, "u", getattr(mode_cfg, "var_u", None))
    v_name = find_velocity(v_raws, "v", getattr(mode_cfg, "var_v", None),
                           "" if v_path else "set mode.var_v, or data.ncinput_v where it has files of its own")
    u, v = (join(r, n, HEAD, TIME_DIMS, three_d) for r, n in ((raws, u_name), (v_raws, v_name)))
    first = next(r for r in raws if u_name in r.variables)
    out = Currents(paths, raws, v_raws, u, v, *points(first, u_name), levels(first, u_name))
    z = out.check(v, v_raws, v_name)
    if (z is None) != (out.z is None) or z is not None and not np.array_equal(z, out.z):
        raise ValueError(f"{HEAD}: {v_name} has other levels than {u_name}")
    if three_d and (z is None or z.size < 2):
        raise ValueError(f"{HEAD}: a 3-D run needs at least two levels, {u_name} has "
                         f"{'none' if z is None else z.size}")
    return out


def _edges(a: np.ndarray) -> np.ndarray:
    """Half way between the points of an increasing axis; the outer ones half a step outside."""
    mid = 0.5 * (a[1:] + a[:-1])
    return np.r_[1.5 * a[0] - 0.5 * a[1], mid, 1.5 * a[-1] - 0.5 * a[-2]]


def interfaces(z: np.ndarray) -> np.ndarray:
    """The interfaces (m, down) of the layers around the levels ``z``: the surface, half way between
    two levels, and half a step below the last one."""
    return np.r_[0.0, _edges(z)[1:]]


def _match(have: np.ndarray, want: np.ndarray, axis: str) -> np.ndarray:
    """The index in ``have`` of every point of ``want``."""
    turn = 360.0 if axis == "longitude" else np.inf
    have, want = have.astype(np.float64), want.astype(np.float64)
    step = np.abs(np.diff(want)).min()
    out = np.empty(want.size, np.int64)
    for i, x in enumerate(want):
        off = np.abs(have - x)
        off = np.minimum(off, np.abs(turn - off))
        out[i] = k = np.argmin(off)
        if not off[k] <= SAME_POINT * step:
            raise ValueError(f"{HEAD}: the static file does not hold the points of the currents: {axis} "
                             f"{x:.6g} is {off[k] / step:.2g} steps from the nearest one")
    return out


def _floor(path: str, lon: np.ndarray, lat: np.ndarray) -> Tuple[np.ndarray, str]:
    """The depth of the floor (m) at the points of the currents, and its name in the static file."""
    with open_raw_file(path) as raw:
        found = [str(n) for n, v in raw.data_vars.items()
                 if v.attrs.get("standard_name") == "sea_floor_depth_below_geoid"]
        name = next(iter(found or [n for n in ("deptho",) if n in raw.variables]), None)
        if name is None:
            raise ValueError(f"{HEAD}: no depth of the sea floor (deptho) in {path}, which holds "
                             f"{held([raw])}")
        x, y = points(raw, name)
        rows, cols = _match(y, lat, "latitude"), _match(x, lon, "longitude")
        h = xr.decode_cf(raw[[name]], decode_coords=False)[name]
        if h.ndim != 2:
            raise ValueError(f"{HEAD}: {name} ({path}) has the dimensions {h.dims}; the depth of the "
                             "sea floor must be (lat, lon)")
        return h.values[np.ix_(rows, cols)].astype(np.float64), name


def _wet_levels(cur: Currents, n_levels: int) -> np.ndarray:
    """How many levels from the top have numbers in both u and v of the first record, read
    level by level, on the rows and columns of the files."""
    first = [a.isel(time=0) for a in (cur.u, cur.v)]
    open_, count = True, 0
    for k in range(n_levels):
        for a in first:
            open_ = open_ & np.isfinite((a if a.ndim == 2 else a[k]).values)
        count = count + open_
    return count


def load(mesh_cfg, data_cfg, mode_cfg) -> Mesh:
    """The mesh of a run: wet cells, then one ring of land cells.

    Parameters
    ----------
    mesh_cfg : MeshConfig
        ``meshpath``: the static file with the depth of the floor, required in 3-D.
    data_cfg : DataConfig
        ``ncinput`` and ``ncinput_v``: the first record says where land is.
    mode_cfg : ModeConfig

    Returns
    -------
    Mesh
        With ``sides`` and ``reader_data`` (:class:`ReaderData`).

    Raises
    ------
    ValueError
        What :func:`open_currents` refuses; a 3-D run without the static file; a static
        file without the points of the currents; no wet cell.
    """
    three_d = bool(mode_cfg.Fdrift3D)
    static = mesh_cfg.meshpath
    if three_d and not static:
        raise ValueError(f"{HEAD}: mode.Fdrift3D needs the depth of the sea floor: set mesh.meshpath to "
                         "the static file of the product (deptho); the currents may go on below the "
                         "floor")
    static = static and set_meshpath(mesh_cfg, holds="the depth of the sea floor")
    cur = open_currents(data_cfg.ncinput, data_cfg.ncinput_v, mode_cfg)
    of_ice = SEA_ICE in str(cur.u.attrs.get("standard_name", ""))
    try:
        if of_ice and not static:
            raise ValueError(f"{HEAD}: {cur.u.name} is the velocity of the sea ice, which has no number in open "
                             "water: set mesh.meshpath to the static file of the product (deptho), which says "
                             "where land is")
        by_file = (np.ones((cur.lat.size, cur.lon.size), int) if of_ice
                   else _wet_levels(cur, cur.z.size if three_d else 1))
    finally:
        for raw in {id(r): r for r in cur.raws + cur.v_raws}.values():
            raw.close()

    # the raster of the mesh: both axes increasing, each cell with its place in the files
    axes = lonlat_axes(cur.lon, cur.lat, f"{HEAD}: ")
    wrap = axes.periodic
    rows = np.arange(cur.lat.size)[::-1 if axes.flip_lat else 1]
    cols = np.arange(cur.lon.size)[::-1 if axes.flip_lon else 1][:axes.lon.size]
    x, y = _edges(axes.lon), _edges(axes.lat)
    if wrap:
        x[0] = 0.5 * (axes.lon[-1] - 360.0 + axes.lon[0])
        x[-1] = x[0] + 360.0
    # a cell that reaches a pole has no four sides
    off_pole = np.abs(y) < 90.0 - SAME_POINT * np.diff(axes.lat).min()
    keep = np.flatnonzero(off_pole[1:] & off_pole[:-1])
    n_pole, rows, y = rows.size - keep.size, rows[keep], y[keep[0]:keep[-1] + 2]
    ny, nx, across = rows.size, cols.size, cols.size + (not wrap)
    in_file = rows[:, None] * cur.lon.size + cols
    count = by_file.reshape(-1)[in_file]

    floor, name = np.zeros((ny, nx)), None
    if static:
        depth, name = _floor(static, cur.lon, cur.lat)
        floor = np.nan_to_num(depth.reshape(-1)[in_file])
    cut = gap = np.zeros((ny, nx), bool)
    zw = None
    n = count
    if three_d:
        zw = interfaces(cur.z)
        n = np.minimum(count, np.searchsorted(zw[:-1], floor - THIN, side="right"))
        cut = (n == cur.z.size) & (floor > zw[-1])
        floor = np.where(cut, zw[-1], floor)
        gap = (n > 0) & (n < cur.z.size) & (floor > np.append(cur.z, np.inf)[n])
    elif static:
        n = np.where(floor >= THIN, count, 0)
    if cut.any():
        warnings.warn(f"{HEAD}: the currents end above the floor in {int(cut.sum())} cells, whose floor "
                      f"is set to the lower edge of the last level, {zw[-1]:g} m: give the currents "
                      "with all levels where particles go so deep", RuntimeWarning, stacklevel=2)
    bottom = np.where(n > 0, floor - (zw[np.maximum(n - 1, 0)] if three_d else 0.0), 0.0)
    layers = np.diff(zw) if three_d else np.zeros(1)

    def pad(a):
        """An array of the cells on the raster of the corners."""
        return np.pad(a, ((0, 1), (0, across - nx)))

    has_cell = pad(np.ones((ny, nx), bool))
    n_flat, bottom_flat, there = pad(n).reshape(-1), pad(bottom).reshape(-1), has_cell.reshape(-1)

    def of_sides(ids, before, inside):
        """Open levels and lowest thickness of the sides ``ids``, each between the cell of the same
        index and the cell ``before`` it: as deep as the shallower one.  At the rim (``inside``
        False: nothing before; or no cell there) they are those of the one cell."""
        pair = np.where(there[ids], ids, before), np.where(inside, before, ids)
        n_open = np.minimum(n_flat[pair[0]], n_flat[pair[1]])
        own = (np.where(n_flat[c] == n_open, bottom_flat[c], layers[np.maximum(n_open - 1, 0)])
               for c in pair)
        return n_open.astype(np.int32), np.where(n_open > 0, np.minimum(*own), 0.0)

    def columns(cells, u_ids, v_ids):
        i = u_ids % across
        return ((n_flat[cells].astype(np.int32), bottom_flat[cells]),
                of_sides(u_ids, np.where(i > 0, u_ids - 1, u_ids - 1 + across), wrap | (i > 0)),
                of_sides(v_ids, v_ids - across, v_ids >= across))

    # lengths with the metres per degree of the step, so that a uniform flow stays uniform
    metre, d_lon, d_lat = METERS_PER_DEG_LAT, np.diff(x), np.diff(y)
    lon, lat = np.meshgrid(x[:across], y)
    grid = RasterGrid(
        lon=lon, lat=lat, wrap=wrap, has_cell=has_cell, wet=pad(n > 0), land=~pad(n > 0),
        width_u=np.broadcast_to(metre * np.append(d_lat, 0.0)[:, None], lon.shape),
        width_v=metre * np.cos(np.deg2rad(lat)) * np.append(d_lon, 0.0)[:across],
        area=pad(metre ** 2 * np.rad2deg(np.diff(np.sin(np.deg2rad(y))))[:, None] * d_lon), zw=zw)
    from ..fesom2 import _resolve_rotation_angles
    angles = _resolve_rotation_angles(mesh_cfg)
    if angles is not None:
        # points only: the speeds are normal to the sides in any frame
        from ...core.rotation import euler_matrix, rotate_lonlat
        grid = replace(grid, **dict(zip(("lon", "lat"), rotate_lonlat(lon, lat, euler_matrix(*angles)))))
    mesh, ids = build_raster_mesh(grid, "lonlat_centre", HEAD, columns, mesh_cfg.r_earth)
    mesh.rotation_angles = angles

    layout = (f"{ny} x {nx} cells (rows x columns), {f'{cur.z.size} levels' if three_d else 'the top level'}, "
              f"{EDGES[wrap]}, layers at rest; ")
    if static:
        layout += f"floor from {Path(static).name} ({name}): "
    layout += f"{mesh.sides.n_wet} wet cells"
    if static:
        layout += f", {int(((count > 0) & (n == 0)).sum())} made land (less than {THIN:g} m of water)"
    if three_d:
        layout += f", {int(cut.sum())} cut at the last level"
    if gap.any():
        layout += (f", {int(gap.sum())} without a number at a level above the floor (the last "
                   "number holds down to it)")
    if n_pole:
        layout += f"; {n_pole} row{'s' * (n_pole > 1)} left out, whose cells reach a pole"
    mesh.reader_data = ReaderData(
        cells=pad(in_file).reshape(-1)[ids.cells], n_u=ids.n_u, side_levels=ids.side_levels,
        lon=cur.lon, lat=cur.lat, z=cur.z if three_d else None, of_ice=of_ice,
        layout=layout + "; speeds averaged from the centres to the sides")
    return mesh
