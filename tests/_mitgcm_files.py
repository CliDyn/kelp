"""Synthetic MITgcm files for ``tests/test_mitgcm_reader.py``.

:func:`make` builds the grid and the data of one run from the geometry alone: a sphere
of 6370 km, columns of equal width, rows of uneven width, layers ``DZ``, a sea floor
with partial cells and islands.  A flow is the volume flux per metre of depth through a
side between two points; the speed in the file is that flux over the side's own width
and open thickness.  Three forms:

- ``xmitgcm``: 1-D corners ``XG, YG``, as many as cells; ``positive: down`` on negative depths;
- ``gluemncbig``: mnc's old names, one more column and row than cells, filled with the
  value from the other side of the domain;
- ``gluemnc``: mnc's names since checkpoint69j, without that column and row.
"""
from dataclasses import dataclass, field

import numpy as np
import xarray as xr

M = 111120.0                                    # m per degree in KELP
R = 6.37e6                                      # m, the model's sphere
DZ = np.array([10.0, 20.0, 30.0, 40.0])
ZW = np.r_[0.0, np.cumsum(DZ)]
FORMS = ("xmitgcm", "gluemncbig", "gluemnc")

#: variables of the data file by form: U, V, W, temperature, salinity, surface height
NAMES = {"xmitgcm": ("UVEL", "VVEL", "WVEL", "THETA", "SALT", "ETAN"),
         "gluemncbig": ("U", "V", "W", "Temp", "S", "Eta"),
         "gluemnc": ("U", "V", "W", "Temp", "S", "Eta")}
#: dimensions time, layer, upper face, interface, y, y corner, x, x corner
DIMS = {"xmitgcm": ("time", "Z", "Zl", "Zp1", "YC", "YG", "XC", "XG"),
        "gluemncbig": ("T", "Z", "Zl", "Zp1", "Y", "Yp1", "X", "Xp1"),
        "gluemnc": ("T", "Z", "Zl", "Zp1", "Y", "Yp1", "X", "Xp1")}


@dataclass
class Box:
    """``west`` + columns of ``dlon`` degrees, rows between the latitudes ``edges``."""
    west: float
    dlon: float
    nx: int
    edges: np.ndarray
    levels: np.ndarray = field(default=None)    # (ny, nx) wet levels
    share: np.ndarray = field(default=None)     # (ny, nx) open part of the lowest one

    @property
    def ny(self):
        return self.edges.size - 1

    @property
    def corners(self):
        """``(ny + 1, nx + 1)`` longitudes and latitudes."""
        return np.meshgrid(self.west + self.dlon * np.arange(self.nx + 1), self.edges)


def box(west, dlon, nx, south, north, ny, *, seed=1, lowest=3, islands=()):
    """Uneven rows between two latitudes; ``lowest`` to 4 wet levels, the lowest one
    partly open; land at the cells ``islands``."""
    rng = np.random.default_rng(seed)
    rows = 1.0 + 0.4 * rng.random(ny)
    edges = south + (north - south) * np.r_[0.0, np.cumsum(rows) / rows.sum()]
    levels = rng.integers(lowest, DZ.size + 1, (ny, nx))
    for j, i in islands:
        levels[j, i] = 0
    return Box(west, dlon, nx, edges, levels, 0.3 + 0.6 * rng.random((ny, nx)))


def around(psi):
    """The flow ``u = -d(psi)/dy, v = d(psi)/dx``; ``psi(lon, lat)`` in m2/s."""
    return lambda xa, ya, xb, yb: psi(xa, ya) - psi(xb, yb)


def uniform(u, v):
    return around(lambda x, y: (v * x - u * y) * M)


def _hfac(b: Box):
    k = np.arange(DZ.size)[:, None, None]
    c = np.where(k < b.levels, np.where(k == b.levels - 1, b.share, 1.0), 0.0)
    # the arrays of the model are periodic in both directions, whatever the domain
    return c, np.minimum(c, np.roll(c, 1, axis=2)), np.minimum(c, np.roll(c, 1, axis=1))


def make(form, flow, b: Box, *, amp=(1.0, 1.0), dt_file=86400, profile=(1.0,) * 4, true_speed=False,
         land=0.0, units="seconds since 2020-01-01", calendar="standard", inside=True, corners=None):
    """The datasets ``(grid, data)`` of one run.

    ``amp``: a factor per record, ``dt_file`` seconds apart.  ``profile``: a factor per
    layer.  The flux through a side is ``flow`` times the reference layer, also where the
    side is thinner; with ``true_speed`` it is ``flow`` times the open thickness.
    ``land``: the value on closed sides and in closed cells.  ``inside``: ``maskInC``,
    ``True`` for 1 everywhere, ``None`` for a file without it.
    ``corners``: other longitudes and latitudes of the same grid points.
    """
    t, z, zl, zp, y, yg, x, xg = DIMS[form]
    lon, lat = b.corners
    hc, hw, hs = _hfac(b)
    dlat = np.diff(b.edges)[:, None]
    dyg = np.broadcast_to(R * np.deg2rad(dlat), (b.ny, b.nx))
    dxg = R * np.deg2rad(b.dlon) * np.cos(np.deg2rad(lat[:-1, :-1]))
    area = np.broadcast_to(R ** 2 * np.deg2rad(b.dlon) * np.diff(np.sin(np.deg2rad(b.edges)))[:, None],
                           (b.ny, b.nx))
    flux_u = flow(lon[:-1, :-1], lat[:-1, :-1], lon[1:, :-1], lat[1:, :-1])     # SW -> NW
    flux_v = flow(lon[:-1, 1:], lat[:-1, 1:], lon[:-1, :-1], lat[:-1, :-1])     # SE -> SW
    layer = np.asarray(profile)[:, None, None]

    def speed(flux, width, h):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(h > 0, layer * flux / width / (1.0 if true_speed else h), 0.0)
    u, v = speed(flux_u, dyg, hw), speed(flux_v, dxg, hs)
    tr_u, tr_v = u * hw * dyg * DZ[:, None, None], v * hs * dxg * DZ[:, None, None]
    out = np.roll(tr_u, -1, axis=2) - tr_u + np.roll(tr_v, -1, axis=1) - tr_v
    w = -np.cumsum(out[::-1], axis=0)[::-1] / area                              # up, upper face

    rec = np.asarray(amp, float)[:, None, None, None]
    n_rec = len(amp)
    jj, ii = np.mgrid[0:b.ny, 0:b.nx]
    mark = np.where(hc > 0, cell_mark(np.arange(4)[:, None, None], jj, ii), land)
    closed = lambda a, h: np.where(h > 0, rec * a, land)
    name = dict(zip(("u", "v", "w", "t", "s", "eta"), NAMES[form]))
    data = xr.Dataset({
        name["u"]: ((t, z, y, xg), closed(u, hw)),
        name["v"]: ((t, z, yg, x), closed(v, hs)),
        name["w"]: ((t, zl, y, x), rec * w),
        name["t"]: ((t, z, y, x), np.broadcast_to(mark, (n_rec,) + hc.shape)),
        name["s"]: ((t, z, y, x), np.broadcast_to(mark + 0.5, (n_rec,) + hc.shape)),
        name["eta"]: ((t, y, x), np.broadcast_to(cell_mark(0, jj, ii), (n_rec, b.ny, b.nx))),
        "iter": (t, 100 * np.arange(1, n_rec + 1))})
    old = form == "gluemncbig"
    lon2, lat2 = b.corners if corners is None else corners
    cx, cy = lon2[:-1, :-1], lat2[:-1, :-1]
    centre_z = -(ZW[:-1] + 0.5 * DZ)
    if form == "xmitgcm":
        grid = {"hFacC": ((z, y, x), hc), "hFacW": ((z, y, xg), hw), "hFacS": ((z, yg, x), hs),
                "rA": ((y, x), area)}
        axes = {xg: cx[0], yg: cy[:, 0]}
    else:
        grid = {"HFacC" if old else "hFacC": ((z, y, x), hc),
                "HFacW" if old else "hFacW": ((z, y, xg), hw),
                "HFacS" if old else "hFacS": ((z, yg, x), hs),
                "rA" if old else "rAc": ((y, x), area),
                "XG" if old else "xG": ((yg, xg), cx), "YG" if old else "yG": ((yg, xg), cy),
                "RF" if old else "rF": (zp, -ZW)}
        axes = {xg: lon[0, :-1], yg: lat[:-1, 0]}
    grid = xr.Dataset({**grid, "dxG": ((yg, x), dxg), "dyG": ((y, xg), dyg), "drF": (z, DZ)})
    if inside is not None:
        grid["maskInC"] = (y, x), np.broadcast_to(np.asarray(inside, float), (b.ny, b.nx))
    if old:                                     # the value of the other side of the domain
        grid, data = (ds.pad({xg: (0, 1), yg: (0, 1)}, mode="wrap") for ds in (grid, data))
        axes = {xg: lon[0], yg: lat[:, 0]}
        for n, a in (("XG", lon2), ("YG", lat2)):
            grid[n] = (yg, xg), a
        grid.attrs = data.attrs = {"Nx": b.nx, "Ny": b.ny, "sNx": 4, "sNy": 4}
    axes[z] = centre_z
    grid, data = grid.assign_coords(axes), data.assign_coords(axes)
    data = data.assign_coords({t: (t, dt_file * np.arange(float(n_rec)), {"units": units})})
    if " since " in units:
        data[t].attrs["calendar"] = calendar
    grid[zp] = zp, -ZW
    for ds in (grid, data):
        ds[z].attrs = {"units": "m", "positive": "down" if form == "xmitgcm" else "up"}
        if form != "xmitgcm":                   # mnc says so on every grid
            ds[xg].attrs["units"] = "degrees_east"
    return grid, data


def cell_mark(k, j, i):
    """A number that names the cell: level, row, column."""
    return 1.0 + 10000.0 * k + 100.0 * j + i


def save(folder, grid, data, *, grid_name="grid.nc", data_name="data.nc"):
    folder.mkdir(parents=True, exist_ok=True)
    fill = {v: {"_FillValue": None} for ds in (grid, data) for v in ds.variables}
    for ds, name in ((grid, grid_name), (data, data_name)):
        ds.to_netcdf(folder / name, encoding={v: fill[v] for v in ds.variables})


def write(folder, form, flow, b, **more):
    """``grid.nc`` and ``data.nc`` in ``folder``; the arguments of :func:`make`."""
    grid, data = make(form, flow, b, **more)
    save(folder, grid, data)
    return grid, data
