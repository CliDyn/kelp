"""The mesh of a run of ROMS (Rutgers, UCLA) or CROCO, whose layers follow the bottom.

The rho points of a file are the cells, u and v lie between two of them, psi at the corners; the
outer rows and columns of rho are the boundary of the model and give no cells.  So cell ``(j, i)``
is rho ``(j + 1, i + 1)``, with psi ``(j, i)`` in its south-west, ``u[j + 1, i]`` on its west and
``v[j, i + 1]`` on its south side.  The files count the layers from the bottom up; here and in the
mesh the top one comes first.

The two transforms of the vertical (ROMS, ``set_depth.F``; the second one is that of Shchepetkin and
McWilliams, 2005) give layers that are all stretched by one factor when the surface moves,
``J = 1 + zeta / h``.  A side is as thick as the plain mean of its two rho points
(``set_massflux.F``), also where one of them is land.

In a run whose cells can fall dry (``WET_DRY``) the ground may lie above the zero of the model, with a depth
``h`` below 0.  The layers share the water ``h + zeta`` by ``h`` alone, so such a run is described with a depth
at rest of its own, ``h`` but at least :data:`LEAST_REST`, and ``J = (h + zeta) / rest`` (:class:`Grid`).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import xarray as xr

from ...core.mesh import Mesh
from .._raster import RasterGrid, build_raster_mesh
from .._records import files, open_raw_file, uneven_records
from .._sides import follow_the_bottom

HEAD = "ROMS reader"

EDGES = ("west", "east", "south", "north")

#: 1 where a cell has water, in the files of a run whose cells can fall dry
WETDRY = "wetdry_mask_rho"

#: the least depth (m) at rest of the cells of such a run
LEAST_REST = 1.0


class Layers(NamedTuple):
    """The transform of the vertical; ``s`` and ``C`` at the interfaces, the bottom (-1) first."""
    form: int                   #: 1 or 2, ``Vtransform``
    s: np.ndarray               #: (K+1,)
    C: np.ndarray               #: (K+1,)
    hc: float                   #: m

    def thickness(self, h: np.ndarray) -> np.ndarray:
        """Thickness (m) at rest of the layers of columns with the depths ``h (n,)``, the top layer
        first, ``(K, n)``."""
        s, C, hc = self.s[:, None], self.C[:, None], self.hc
        if self.form == 1:
            z = hc * (s - C) + C * h
        else:
            z = h * (hc * s + C * h) / (hc + h)
        return np.diff(z, axis=0)[::-1]

    def share(self, h: np.ndarray) -> np.ndarray:
        """Part of the layers in the water of columns with the depths ``h (n,)``, below 0 on ground above the
        zero of the model, the top layer first, ``(K, n)``."""
        s, C, hc = self.s[:, None], self.C[:, None], self.hc
        with np.errstate(divide="ignore", invalid="ignore"):
            z = hc * (s - C) / h + C if self.form == 1 else (hc * s + C * h) / (hc + h)
        return np.diff(z, axis=0)[::-1]


@dataclass(frozen=True)
class Grid:
    """What the files say about the grid, on the points of the files."""
    lon: np.ndarray             #: (ny-1, nx-1) corners (psi)
    lat: np.ndarray
    wet: np.ndarray             #: (ny, nx) bool, rho
    h: np.ndarray               #: (ny, nx) depth (m) at rest; where it is none on land, the least of the water
    width_u: np.ndarray         #: (ny, nx-1) length (m) of the sides of u
    width_v: np.ndarray         #: (ny-1, nx)
    area: np.ndarray            #: (ny, nx) m2
    open_u: np.ndarray          #: (ny, nx-1) bool: water flows through the side
    open_v: np.ndarray          #: (ny-1, nx)
    river_u: np.ndarray         #: (ny, nx-1) bool: ... although the mask is land
    river_v: np.ndarray         #: (ny-1, nx)
    layers: Optional[Layers]    #: None = a 2-D run
    said: Tuple[str, ...]       #: for the line on the layout
    model_h: Optional[np.ndarray] = None    #: (ny, nx) h of the model where cells can fall dry, else None

    def layers_at(self, points: np.ndarray) -> np.ndarray:
        """Thickness (m) at rest of the layers at flat rho points, the top one first, ``(K, n)``."""
        h = self.h.reshape(-1)[points]
        if self.model_h is None:
            return self.layers.thickness(h)
        water = self.wet.reshape(-1)[points]
        return h * self.layers.share(np.where(water, self.model_h.reshape(-1)[points], h))


class Rim(NamedTuple):
    """The open sides with one cell of the mesh: at the edge of the grid and at rivers."""
    sides: np.ndarray           #: (n,)
    inside: np.ndarray          #: (n,) the cell
    outside: np.ndarray         #: (n,) flat rho point behind the side
    h: np.ndarray               #: (n,) depth (m) there; inf on land, which has no surface that moves
    part: np.ndarray            #: (K, n) part of the cell in the thickness of the side at rest


@dataclass(frozen=True)
class ReaderData:
    """``mesh.reader_data``: how to read a record (flat indices into the arrays of the files)."""
    cells: np.ndarray           #: (E,) rho point of each element
    u_ids: np.ndarray           #: the sides of the mesh: all of u, then all of v
    v_ids: np.ndarray
    closed: np.ndarray          #: (S,) bool
    walls: np.ndarray           #: the closed sides of water
    rivers: np.ndarray          #: the open sides behind which is land
    shape: Tuple[int, int]      #: rows and columns of rho
    n_layers: int               #: 0 in a 2-D run
    rim: Optional[Rim]          #: None in a 2-D run
    time_origin: Optional[str]  #: ``mesh.time_origin``
    layout: str
    model_h: Optional[np.ndarray] = None    #: (R,) h of the model at the rho points, None where no cell falls dry


def _values(raw: xr.Dataset, name: str) -> np.ndarray:
    """A variable without a time, its fill value turned to NaN."""
    return xr.decode_cf(raw[[name]], decode_coords=False, decode_times=False)[name].values


class _Statics:
    """The static fields of a run: from the first of the files that holds them."""

    def __init__(self, raws: Sequence[xr.Dataset], paths: Sequence[str]):
        self.raws, self.paths = raws, ", ".join(dict.fromkeys(map(str, paths)))

    def holds(self, *names: str) -> bool:
        return any(n in r.variables for n in names for r in self.raws)

    def raster(self, name: str, why: str = "") -> np.ndarray:
        """``(rows, columns)`` float64."""
        raw = next((r for r in self.raws if name in r.variables), None)
        if raw is None:
            raise ValueError(f"{HEAD}: {name} is not in {self.paths}{why or '; give a history or grid file of the run as mesh.meshpath'}")
        a = _values(raw, name)
        if a.ndim != 2:
            raise ValueError(f"{HEAD}: {name} has the dimensions {raw[name].dims}; one raster of rows and "
                             "columns is needed" + (": a bed that moves is not supported" if name == "h" else ""))
        return a.astype(np.float64)

    def of_levels(self, *names: str) -> Optional[np.ndarray]:
        """The first of the names that is a variable or a global attribute, float64; None without."""
        for name in names:
            for raw in self.raws:
                if name in raw.variables:
                    return np.asarray(_values(raw, name), np.float64)
                if name in raw.attrs:
                    return np.asarray(raw.attrs[name], np.float64)
        return None

    def options(self) -> set:
        """The options the model was compiled with; one with a ``!`` before it was off."""
        return {w for r in self.raws for key in ("CPP_options", "CPP-options")
                for w in re.split(r"[\s,]+", str(r.attrs.get(key, "")))}

    def attribute(self, name: str) -> str:
        return next((str(r.attrs[name]) for r in self.raws if name in r.attrs), "")


def _corners(st: _Statics) -> Tuple[np.ndarray, np.ndarray]:
    """psi, or the mean of the four rho points around it, also where a file holds psi without
    values, one number everywhere."""
    if not st.holds("lon_rho") and not st.holds("lon_psi"):
        raise ValueError(f"{HEAD}: there is no lon_rho in {st.paths}"
                         + (", only x_rho in metres: such a box has no place on the Earth"
                            if st.holds("x_rho") else "; give the grid file of the run as mesh.meshpath "
                            "(history files of CROCO may hold no coordinates)")
                         + "; the reader needs longitudes and latitudes")
    if st.holds("lon_psi") and st.holds("lat_psi"):
        psi = st.raster("lon_psi"), st.raster("lat_psi")
        if any(np.ptp(a) > 0 for a in psi) or not st.holds("lon_rho"):
            return psi
    lon, lat = st.raster("lon_rho"), st.raster("lat_rho")
    lon, lat = (np.stack([a[1:, 1:], a[1:, :-1], a[:-1, 1:], a[:-1, :-1]]) for a in (lon, lat))
    lon = lon[0] + (lon - lon[0] + 180.0) % 360.0 - 180.0       # each four on one side of the date line
    return lon.mean(axis=0), lat.mean(axis=0)


def _transform(st: _Statics, given: Optional[int]) -> int:
    """``Vtransform`` of the files, else ``mesh.vertical_transform``; never guessed."""
    form = st.of_levels("Vtransform")
    if form is None and st.attribute("VertCoordType") == "NEW":
        form = 2
    if form is None:
        if given is None:
            raise ValueError(f"{HEAD}: the files do not say which transform of the vertical the model "
                             "used (Vtransform): set mesh.vertical_transform: 2 (always so in UCLA ROMS "
                             "and in CROCO of today) or 1 (the older form); the setup of the run says "
                             "which")
        return given
    form = int(form)
    if form not in (1, 2):
        raise ValueError(f"{HEAD}: Vtransform is {form}; 1 and 2 are supported")
    if given not in (None, form):
        raise ValueError(f"{HEAD}: mesh.vertical_transform is {given}, the files say {form}; remove the key")
    return form


def _layers(st: _Statics, given: Optional[int]) -> Layers:
    """The transform of a 3-D run."""
    form = _transform(st, given)
    C, hc = st.of_levels("Cs_w"), st.of_levels("hc")
    missing = [n for n, a in (("Cs_w", C), ("hc", hc)) if a is None]
    if missing:
        raise ValueError(f"{HEAD}: {' and '.join(missing)} is neither a variable nor an attribute of "
                         f"{st.paths}: a 3-D run needs the stretching of the layers; give a history file")
    s = st.of_levels("s_w", "sc_w")
    if s is None:
        s = np.linspace(-1.0, 0.0, C.size)      # UCLA writes none: its layers are even in s
    if s.shape != C.shape or C.size < 2 or not all(
            abs(a[0] + 1.0) < 1e-6 and abs(a[-1]) < 1e-6 and (np.diff(a) >= 0).all() for a in (s, C)):
        raise ValueError(f"{HEAD}: s_w ({s.size} values) and Cs_w ({C.size}) must both rise from -1 at the "
                         "bottom to 0 at the surface")
    return Layers(form, s, C, float(hc))


def _refuse_other_columns(st: _Statics, wet: np.ndarray, h: np.ndarray, dries: bool) -> None:
    """Refuse a 3-D run whose columns are not stretched by one factor over a bed at rest."""
    options = st.options()
    if st.holds("zice") and np.any(st.raster("zice")[wet] != 0):
        raise ValueError(f"{HEAD}: the run has an ice shelf (zice): not supported in 3-D")
    if "NBQ_MASS" in options:
        raise ValueError(f"{HEAD}: NBQ_MASS: the thickness of the layers holds the density: not supported")
    if "SED_MORPH" in options or st.holds("bath"):
        raise ValueError(f"{HEAD}: the bed moves in this run (SED_MORPH, bath): not supported in 3-D")
    if not (np.isfinite(h[wet]) if dries else h[wet] > 0).all():
        raise ValueError(f"{HEAD}: {np.count_nonzero(~(h[wet] > 0))} wet cells have no depth h above 0")


def _speeds_on_land(raws: List[xr.Dataset], name: str, land: np.ndarray) -> np.ndarray:
    """Where the sides ``land (rows, columns)`` have a speed other than 0 at any level, in up to six
    records: rivers.  A closed side has the fill value or 0."""
    out = np.zeros(land.shape, bool)
    records = [(r, k) for r in raws if name in r.variables for k in range(r[name].shape[0])]
    for raw, k in (records[k] for k in uneven_records(len(records)) if records):
        if raw[name].shape[-2:] != land.shape:
            return out                          # refused at the opening
        a = _values(raw.isel({raw[name].dims[0]: slice(k, k + 1)}), name)
        a = a.reshape(-1, land.size)[:, land.reshape(-1)]
        out[land] |= (np.nan_to_num(a) != 0).any(axis=0)
    return out


def _data_files(data_cfg) -> Dict[str, List[str]]:
    """Up to six files of u and of v."""
    out = {"u": [], "v": []}
    if data_cfg is None or not getattr(data_cfg, "ncinput", ""):
        return out
    out["u"] = out["v"] = files(data_cfg.ncinput, "ncinput", HEAD)
    if getattr(data_cfg, "ncinput_v", ""):
        out["v"] = files(data_cfg.ncinput_v, "ncinput_v", HEAD)
    return {c: [paths[k] for k in sorted(uneven_records(len(paths)))] for c, paths in out.items()}


def _cells_dry(st: _Statics, data_cfg) -> bool:
    """Whether cells can fall dry: the model says so, or the mask lies in up to six files of the scalars."""
    if st.holds(WETDRY) or "WET_DRY" in st.options():
        return True
    given = getattr(data_cfg, "ncinput_scalars", "")
    if not given:
        return False
    paths = files(given, "ncinput_scalars", HEAD)
    for k in sorted(uneven_records(len(paths))):
        with open_raw_file(paths[k]) as raw:
            if WETDRY in raw.variables:
                return True
    return False


def _refuse_other_h(raws: Sequence[xr.Dataset], h: np.ndarray, wet: np.ndarray, path: str) -> None:
    """The depths in the files of the speeds must be those of ``mesh.meshpath``."""
    own = next((_values(r, "h") for r in raws if "h" in r.variables), None)
    if own is None or own.ndim != 2:
        return
    if own.shape != h.shape or not np.allclose(own[wet], h[wet], rtol=1e-4):
        what = (f"{own.shape} rho points against {h.shape}" if own.shape != h.shape else
                f"up to {np.nanmax(np.abs(own - h)[wet]):g} m apart")
        raise ValueError(f"{HEAD}: the depths h of data.ncinput and of {path} are not the same ({what}): "
                         "give a file of the same run as mesh.meshpath, best one of its history files")


def load_grid(path: str, data_cfg=None, *, three_d: bool, var_u: Optional[str] = None,
              var_v: Optional[str] = None, transform: Optional[int] = None) -> Grid:
    """Read the grid of one run.

    Parameters
    ----------
    path : str
        A history, average or grid file.  What it lacks (a grid file has no layers) is taken from
        the first file of ``data.ncinput``.
    data_cfg : DataConfig, optional
        ``ncinput`` and ``ncinput_v``: their speeds show the rivers, as do those of ``path``.
    three_d : bool
        False: the vertical is not read, and nothing about it is refused.
    var_u, var_v : str, optional
        The names of the ``mode`` section.
    transform : int, optional
        ``mesh.vertical_transform``.

    Returns
    -------
    Grid

    Raises
    ------
    ValueError
        Naming what is missing or not supported.
    """
    paths = _data_files(data_cfg)
    opened = {p: open_raw_file(p) for p in dict.fromkeys([str(path), *paths["u"], *paths["v"]])}
    try:
        used = list(dict.fromkeys([str(path), *paths["u"][:1]]))
        st = _Statics([opened[p] for p in used], used)
        lon, lat = _corners(st)
        h, pm, pn = (st.raster(n) for n in ("h", "pm", "pn"))
        ny, nx = h.shape
        wet = st.raster("mask_rho") > 0.5 if st.holds("mask_rho") else np.ones(h.shape, bool)
        for name, a in (("pm", pm), ("pn", pn), ("mask_rho", wet), ("the corners (psi)", np.pad(lon, (0, 1)))):
            if a.shape != h.shape:
                raise ValueError(f"{HEAD}: {name} and h do not belong together: {a.shape} and {h.shape} "
                                 "rho points")
        _refuse_other_h([opened[p] for p in paths["u"][:1]], h, wet, path)
        layers, dries = None, _cells_dry(st, data_cfg)
        if three_d:
            _refuse_other_columns(st, wet, h, dries)
            layers = _layers(st, transform)

        sides, rivers = {}, {}
        for c, name, a, b in (("u", var_u or "u", np.s_[:, :-1], np.s_[:, 1:]),
                              ("v", var_v or "v", np.s_[:-1], np.s_[1:])):
            both = wet[a] & wet[b]
            if st.holds(f"mask_{c}"):
                both &= st.raster(f"mask_{c}") > 0.5
            land = ~both & (wet[a] | wet[b])
            rivers[c] = np.logical_or.reduce([_speeds_on_land(of, name, land) for of in (
                [opened[str(path)]], [opened[p] for p in paths[c] if p != str(path)])])
            sides[c] = both | rivers[c]

        said = [] if st.holds("mask_rho") else ["no mask_rho: all water"]
        if (st.options() & {"EW_PERIODIC", "NS_PERIODIC"}
                or re.search(r"\bPer\b", st.attribute("NLM_LBC"))):
            said.append("periodic in the model, its edges taken as open")
        if dries:
            said.append("cells can fall dry")
        if layers is not None:
            said.insert(0, f"{layers.C.size - 1} layers that follow the bottom (transform {layers.form}, "
                           f"hc = {layers.hc:g} m)")
        rest = np.where(wet, np.maximum(h, LEAST_REST), h) if dries else h
        with np.errstate(divide="ignore", invalid="ignore"):
            return Grid(
                lon=lon, lat=lat, wet=wet, h=np.where(rest > 0, rest, np.min(rest[wet], initial=np.inf)),
                model_h=h if dries else None,
                width_u=2.0 / (pn[:, 1:] + pn[:, :-1]), width_v=2.0 / (pm[1:] + pm[:-1]),
                area=1.0 / (pm * pn), open_u=sides["u"], open_v=sides["v"], river_u=rivers["u"],
                river_v=rivers["v"], layers=layers, said=tuple(said))
    finally:
        for raw in opened.values():
            raw.close()


def _layout(grid: Grid, outside: np.ndarray, time_origin: Optional[str]) -> str:
    """One line on how the grid was read; ``outside``: the rho points behind its open edges."""
    ny, nx = grid.wet.shape
    j, i = divmod(outside, nx)
    count = [(e, int(np.count_nonzero(at))) for e, at in zip(EDGES, (i == 0, i == nx - 1, j == 0, j == ny - 1))]
    edges = ", ".join(f"{e} ({n} sides)" for e, n in count if n)
    n = int(np.count_nonzero(grid.river_u) + np.count_nonzero(grid.river_v))
    parts = [f"{ny - 2} x {nx - 2} cells (rows x columns)", *grid.said,
             f"open edges: {edges}" if edges else "no open edge"]
    if n:
        parts.append(f"rivers: {n} sides of land with a flow")
    if time_origin:
        parts.append(f"origin {time_origin} (mesh.time_origin)")
    return "; ".join(parts)


def build_mesh(grid: Grid, name: str, *, rotate=None, r_earth: Optional[float] = None,
               time_origin: Optional[str] = None) -> Mesh:
    """The quadrilateral mesh of a grid: wet cells, then one ring of land cells.

    Parameters
    ----------
    grid : Grid
    name : str
    rotate : callable, optional
        ``rotate(lon, lat)``: the corners in the frame of the run.
    r_earth : float, optional
        ``mesh.r_earth``.
    time_origin : str, optional
        ``mesh.time_origin``.

    Returns
    -------
    Mesh
        With ``sides`` and ``reader_data`` (:class:`ReaderData`).

    Raises
    ------
    ValueError
        No wet cell; a wet cell at a pole; layers without thickness.
    """
    ny, nx = grid.wet.shape
    shape = Ny, Nx = ny - 1, nx - 1                 # the corners

    def of_cells(a):
        """The interior rho points on the raster of the corners."""
        out = np.zeros(shape, a.dtype)
        out[:-1, :-1] = a[1:-1, 1:-1]
        return out

    # no land cell behind a river: its side is an open edge of the mesh
    land = ~grid.wet
    for flow, a, b in ((grid.river_u, np.s_[:, :-1], np.s_[:, 1:]), (grid.river_v, np.s_[:-1], np.s_[1:])):
        for at in (a, b):
            land[at] &= ~flow

    h, wet = grid.h.reshape(-1), grid.wet.reshape(-1)

    def rho_of_cells(cells):
        j, i = divmod(np.asarray(cells, np.int64), Nx)
        return (j + 1) * nx + i + 1

    def u_of(ids):
        """u at raster points, and the rho points west and east of it."""
        j, i = divmod(ids, Nx)
        return (j + 1) * (nx - 1) + i, (j + 1) * nx + i

    def v_of(ids):
        j, i = divmod(ids, Nx)
        return j * nx + i + 1, j * nx + i + 1

    def columns(cells, u_ids, v_ids):
        c = rho_of_cells(cells)
        return [(on.astype(np.int32), np.where(on, 1.0, 0.0) if deep is None else deep) for on, deep in (
            (wet[c], np.where(wet[c], h[c], 0.0)), (grid.open_u.reshape(-1)[u_of(u_ids)[0]], None),
            (grid.open_v.reshape(-1)[v_of(v_ids)[0]], None))]

    mesh, ids = build_raster_mesh(
        RasterGrid(*((grid.lon, grid.lat) if rotate is None else rotate(grid.lon, grid.lat)), wrap=False,
                   has_cell=of_cells(np.ones((ny, nx), bool)), wet=of_cells(grid.wet), land=of_cells(land),
                   width_u=grid.width_u[1:], width_v=grid.width_v[:, 1:], area=of_cells(grid.area), zw=None),
        name, HEAD, columns, r_earth)

    cells = rho_of_cells(ids.cells)
    (u_ids, west), (v_ids, south) = u_of(ids.used[:ids.n_u]), v_of(ids.used[ids.n_u:] - Ny * Nx)
    low, high = np.concatenate([west, south]), np.concatenate([west + 1, south + nx])

    sides = mesh.sides
    at = np.flatnonzero((sides.side_cells[:, 1] < 0) & ~sides.closed_sides)
    inside = sides.side_cells[at, 0]
    outside = np.where(low[at] == cells[inside], high[at], low[at])
    rim = None
    if grid.layers is not None:
        of = grid.layers_at
        cell_h, side_h = of(cells), 0.5 * (of(low) + of(high))
        thin = ~(cell_h > 0).all(axis=0)
        if thin.any() or not (side_h > 0).all():
            raise ValueError(f"{HEAD}: {np.count_nonzero(thin)} cells ({np.count_nonzero(thin & wet[cells])} of them "
                             "in the water) have layers without a thickness above 0, with the transform "
                             f"{grid.layers.form} and hc = {grid.layers.hc:g} m: is it the one of the run?")
        follow_the_bottom(mesh, cell_h, side_h)
        rim = Rim(at, inside, outside, np.where(wet[outside], h[outside], np.inf),
                  0.5 * cell_h[:, inside] / side_h[:, at])
    closed, of_water = ids.side_levels == 0, np.zeros(ids.side_levels.size, bool)
    of_water[sides.cell_sides[:sides.n_wet]] = True
    mesh.reader_data = ReaderData(
        cells=cells, u_ids=u_ids, v_ids=v_ids, closed=closed, walls=np.flatnonzero(closed & of_water),
        rivers=np.flatnonzero(np.concatenate([grid.river_u.reshape(-1)[u_ids], grid.river_v.reshape(-1)[v_ids]])),
        shape=(ny, nx),
        n_layers=0 if grid.layers is None else grid.layers.C.size - 1, rim=rim, time_origin=time_origin,
        layout=_layout(grid, outside[wet[outside]], time_origin),
        model_h=None if grid.model_h is None else grid.model_h.reshape(-1))
    return mesh
