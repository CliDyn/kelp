"""Synthetic MITgcm files for ``tests/test_mitgcm_reader.py`` and ``tests/test_mitgcm_tiles.py``.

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


# ---------------------------------------------------------------------------
# several tiles
# ---------------------------------------------------------------------------

#: the way of a tile over the corners of a raster: +xi and +eta as (columns, rows)
PLAIN, QUARTER, HALF, BACK = (((1, 0), (0, 1)), ((0, 1), (-1, 0)), ((-1, 0), (0, -1)),
                              ((0, -1), (1, 0)))
#: dimensions of the tiles, layers, y, y corner, x, x corner; the last three of a grid variable
LAYOUTS = {"ecco": ("tile", "k", "j", "j_g", "i", "i_g"), "llc": ("face", "k", "j", "j_g", "i", "i_g"),
           "cs": ("face", "k", "j", "j_g", "i", "i_g")}


def four_quarters(n, m):
    """Four quarters of ``n x n`` cells around the corner ``(m, m)``, each turned another way and cut
    into four tiles of one orientation: ``(corner (column, row), way)`` of 16 tiles.  Every east or
    north side at a joint is a west or south side beyond it: 16 straight and 8 turned joints, of
    these 4 from east to south and 4 from north to west."""
    out, h = [], n // 2
    for (x, y), way in (((m - n, m - n), PLAIN), ((m, m), QUARTER), ((m + n, m + n), HALF), ((m, m), BACK)):
        (ax, ay), (bx, by) = way
        out += [((x + h * (a * ax + b * bx), y + h * (a * ay + b * by)), way) for b in (0, 1) for a in (0, 1)]
    return out


def in_tiles(grid, data, corners, tiles, size, layout, *, bounds=None, blank=None):
    """The datasets of :func:`make`, form ``xmitgcm``, cut into tiles.

    ``corners``: ``(ny + 1, nx + 1)`` longitudes and latitudes of the raster.  ``tiles``: the corner
    ``(column, row)`` of each one and its way over the raster (:func:`four_quarters`), of ``size``
    cells a side.  ``layout``: ``ecco`` (single precision, the corners of all cells, each copy of a
    corner rounded in its own way), ``llc`` or ``cs`` (what xmitgcm writes: only south-west corners;
    in ``cs`` the tiles stand between the rows and the columns).  ``bounds``: with the corners of
    all cells or without.  ``blank``: the value of the corners of one more tile without cells.
    """
    tile, k, y, yg, x, xg = LAYOUTS[layout]
    nt = len(tiles)
    jj, ii = np.mgrid[0:size, 0:size]
    col, row = (np.stack([p[c] + ii * way[0][c] + jj * way[1][c] for p, way in tiles]) for c in (0, 1))
    xi, eta = (np.array([way[n] for _, way in tiles])[:, :, None, None] for n in (0, 1))
    at = np.floor(row + 0.5 * (xi + eta)[:, 1]).astype(int), np.floor(col + 0.5 * (xi + eta)[:, 0]).astype(int)

    def cells(da):
        return da.values[..., at[0], at[1]]

    def sides(u, v, along, across, signed):
        """The sides from a corner on along one axis of the tile; the speed across them."""
        lying = along[:, 0] != 0                        # on a parallel: a V of the raster
        r, c = np.minimum(row, row + along[:, 1]), np.minimum(col, col + along[:, 0])
        a = np.where(lying, v.values[..., r, c], u.values[..., r, c])
        return a * np.where(lying, across[:, 1], across[:, 0]) if signed else a

    place = {"c": (y, x), "u": (y, xg), "v": (yg, x), "q": (yg, xg)}
    vars_ = {}
    for w, u, v, name in (("u", "hFacW", "hFacS", "hFacW"), ("v", "hFacW", "hFacS", "hFacS"),
                          ("u", "dyG", "dxG", "dyG"), ("v", "dyG", "dxG", "dxG")):
        a, b = (eta, xi) if w == "u" else (xi, eta)
        vars_[name] = w, sides(grid[u], grid[v], a, b, False)
    vars_ |= {n: ("c", cells(grid[n])) for n in ("hFacC", "rA", "maskInC") if n in grid}
    out = {}
    for w, a, b, name in (("u", eta, xi, "UVEL"), ("v", xi, eta, "VVEL")):
        out[name] = w, sides(data.UVEL, data.VVEL, a, b, True)
    out |= {n: ("c", cells(data[n])) for n in ("THETA", "SALT", "ETAN")}

    lon, lat = corners
    points = [np.stack([a[row + dy, col + dx] for dx, dy in (
        (0 * xi[:, 0], 0 * xi[:, 1]), (xi[:, 0], xi[:, 1]), ((xi + eta)[:, 0], (xi + eta)[:, 1]),
        (eta[:, 0], eta[:, 1]))], axis=-1) for a in (lon, lat)]
    if layout == "ecco":
        rng = np.random.default_rng(8)
        points = [a + rng.normal(0.0, 3e-7, a.shape) for a in points]
        points[1] = np.clip(points[1], -90.0, 90.0)
    vars_ |= {"XG": ("q", points[0][..., 0]), "YG": ("q", points[1][..., 0])}
    if layout == "ecco" if bounds is None else bounds:
        vars_ |= {"XC_bnds": ("b", points[0]), "YC_bnds": ("b", points[1])}
    place["b"] = (y, x)

    def variable(name, w, a, lead):
        a = np.array(a)
        if blank is not None:
            more = np.zeros((*a.shape[:len(lead)], 1, *a.shape[len(lead) + 1:]))
            more[:] = blank if name in ("XG", "YG") else np.nan if name[1:] == "VEL" else 0.0
            a = np.concatenate([a, more], axis=len(lead))
        dims = [*lead, tile, *place[w], *(("nb",) if w == "b" else ())]
        if layout == "cs":
            n = len(lead)
            a, dims = np.moveaxis(a, n, n + 1), [*lead, dims[n + 1], tile, *dims[n + 2:]]
        return tuple(dims), a.astype(np.float32 if layout == "ecco" else np.float64)

    axes = {tile: np.arange(nt + (blank is not None)), **{d: np.arange(size) for d in (y, yg, x, xg)}}
    g = xr.Dataset({n: variable(n, w, a, (k,) * n.startswith("hFac")) for n, (w, a) in vars_.items()},
                   coords=axes)
    g["drF"], g["Z"], g["Zp1"] = (k, DZ), (k, -(ZW[:-1] + 0.5 * DZ)), ("k_p1", -ZW)
    d = xr.Dataset({n: variable(n, w, a, ("time", k) if n != "ETAN" else ("time",))
                    for n, (w, a) in out.items()}, coords={**axes, "time": data.time.variable})
    d["Z"] = k, -(ZW[:-1] + 0.5 * DZ)
    return g, d


def three_rhombi(flow, stored, *, n=10, h=0.1, bounds=False, dt_file=86400):
    """Three tiles of ``n x n`` rhombic cells around one corner at 5 E 0 N, layout ``llc``.

    ``stored``: the corner is the south-west one of a tile, the south-east one of the second and the
    north-east one of the third; else it is the south-east one of all three, so no tile stores it.
    Every pair of tiles has a joint.  ``flow`` as in :func:`make`.
    """
    d = h * np.array([[np.cos(a), np.sin(a)] for a in np.deg2rad([90.0, 210.0, 330.0])])
    ways = ([(0 * d[0], d[0], d[1]), (n * d[2], -d[2], d[1]), (n * (d[2] + d[0]), -d[2], -d[0])] if stored
            else [(n * d[(t + 1) % 3], -d[(t + 1) % 3], d[t]) for t in range(3)])
    j, i = np.mgrid[0:n + 1, 0:n + 1][..., None]
    p = np.stack([o + i * a + j * b for o, a, b in ways]) + [5.0, 0.0]          # (3, n + 1, n + 1, 2)
    sw, se, ne, nw = p[:, :-1, :-1], p[:, :-1, 1:], p[:, 1:, 1:], p[:, 1:, :-1]
    rad = R * np.deg2rad(1.0)

    def length(a, b):
        mid = np.cos(np.deg2rad(0.5 * (a[..., 1] + b[..., 1])))
        return rad * np.hypot((b[..., 0] - a[..., 0]) * mid, b[..., 1] - a[..., 1])

    def flux(a, b):
        return flow(a[..., 0], a[..., 1], b[..., 0], b[..., 1])
    diag, other = ne - sw, nw - se
    area = 0.5 * np.abs(diag[..., 0] * other[..., 1] - diag[..., 1] * other[..., 0]) * rad ** 2
    wide_u, wide_v = length(sw, nw), length(sw, se)
    f, q, ones = "face", lambda c: (("face", "j_g", "i_g"), sw[..., c]), np.ones((DZ.size, 3, n, n))
    grid = xr.Dataset({
        "XG": q(0), "YG": q(1), "rA": ((f, "j", "i"), area), "dyG": ((f, "j", "i_g"), wide_u),
        "dxG": ((f, "j_g", "i"), wide_v), "hFacC": (("k", f, "j", "i"), ones),
        "hFacW": (("k", f, "j", "i_g"), ones.copy()), "hFacS": (("k", f, "j_g", "i"), ones.copy()),
        "drF": ("k", DZ)})
    if bounds:
        for c, name in enumerate(("XC_bnds", "YC_bnds")):
            grid[name] = (f, "j", "i", "nb"), np.stack([a[..., c] for a in (sw, se, ne, nw)], axis=-1)
    every = np.ones((2, DZ.size, 1, 1, 1))
    data = xr.Dataset({"UVEL": (("time", "k", f, "j", "i_g"), every * flux(sw, nw) / wide_u),
                       "VVEL": (("time", "k", f, "j_g", "i"), every * flux(se, sw) / wide_v)},
                      coords={"time": ("time", dt_file * np.arange(2.0), {"units": "seconds since 2020-01-01"})})
    return grid, data
