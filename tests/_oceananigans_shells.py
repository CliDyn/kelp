"""Synthetic output of Oceananigans on a curvilinear grid, for ``tests/test_oceananigans_curvilinear.py``.

:class:`Shell` places the points of a tripolar grid (Murray 1996: ellipses and hyperbolas with one
focus at each northern pole of the grid) or of a turned lon-lat grid.  Names and dimensions follow the headers
of real files: dimensions ``i_faa, i_caa, j_afa, j_aca`` without values, places as arrays of two dimensions.

The tripolar grid is folded in the north in one of three ways:

- ``upivot``: the last row of CELLS lies on the fold and is written twice; a pole on a u side;
- ``tpivot``: the same, a pole at the centre of a cell;
- ``fpivot``: the last row of v sides lies on the fold and is written twice; a pole at a corner.

Murray, R. J. (1996): Explicit generation of orthogonal grids for ocean models.  J. Comput. Phys., 126, 251-273.
Nothing here comes from the reader.
"""
import numpy as np
import xarray as xr

LAM, PHI, DEL = "\u03bb", "\u03c6", "\u0394"
#: the sphere of KELP, 111 120 m per degree
R = np.rad2deg(111120.0)
FOLDED = ("upivot", "tpivot", "fpivot")
POLE_LON, POLE_LAT = 70.0, 55.0


def xyz(lon, lat):
    lon, lat = np.deg2rad(lon), np.deg2rad(lat)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)


def lonlat(p):
    return np.rad2deg(np.arctan2(p[..., 1], p[..., 0])), np.rad2deg(np.arcsin(np.clip(p[..., 2], -1, 1)))


def arc(a, b):
    return 2.0 * np.arcsin(np.clip(0.5 * np.linalg.norm(a - b, axis=-1), 0.0, 1.0))


def tripolar(lon, lat):
    """Places (points in space) of the coordinates of the grid, ``lat`` up to and beyond 90."""
    a = np.tan(np.deg2rad(0.5 * (90.0 - POLE_LAT)))
    psi = np.arcsinh(np.tan(np.deg2rad(0.5 * (90.0 - lat))) / a)[:, None]
    lon = np.deg2rad(lon)
    x, y = a * np.cos(lon) * np.cosh(psi), a * np.sin(lon) * np.sinh(psi)
    return xyz(np.rad2deg(np.arctan2(y, x)) + POLE_LON + 180.0, 90.0 - 2.0 * np.rad2deg(np.arctan(np.hypot(x, y))))


def turned(lon, lat):
    """A lon-lat grid whose own north pole lies at 140 E, 35 N."""
    p, (b, c) = xyz(*np.meshgrid(lon, lat)), np.deg2rad([55.0, 140.0])
    y = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    z = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return p @ (z @ y).T


class Shell:
    """``(ny, nx)`` cells as the files hold them, interfaces ``zw`` (m, down), depth ``floor(centres)``."""

    def __init__(self, kind, shape=(24, 40), zw=(0.0, 50.0, 120.0), floor=None, south=35.0):
        self.kind, (self.ny, self.nx) = kind, shape
        self.zw, self.folded = np.asarray(zw, float), kind in FOLDED
        (ny, nx), step = shape, 360.0 / shape[1]
        if self.folded:
            lon_f = -180.0 + step * np.arange(nx + 1) + (0.5 * step if kind == "tpivot" else 0.0)
            lat_f = (np.linspace(south, 90.0, ny + 1) if kind == "fpivot" else
                     south + (np.arange(ny + 1) - 0.5) * (90.0 - south) / (ny - 1))
            place = tripolar
        else:
            lon_f, lat_f, place = np.linspace(-20.0, 20.0, nx + 1), np.linspace(-15.0, 18.0, ny + 1), turned
        lon_c, lat_c = 0.5 * (lon_f[1:] + lon_f[:-1]), 0.5 * (lat_f[1:] + lat_f[:-1])
        #: all corners and centres, also those the files leave out
        self.corners, self.centres = place(lon_f, lat_f), place(lon_c, lat_c)
        self.on_u, self.on_v = place(lon_f, lat_c), place(lon_c, lat_f)
        self.floor = np.full(shape, self.zw[-1]) if floor is None else np.asarray(floor(self.centres), float)
        if self.folded:                                 # land at the poles of the grid, and in the first row
            for lon in (POLE_LON, POLE_LON + 180.0):
                self.floor[np.rad2deg(arc(self.centres, xyz(lon, POLE_LAT))) < 9.0] = 0.0
            self.floor[0] = 0.0
        #: rows of v in the files, and the column across the fold of a cell and of a side of u
        self.rows_v = ny if kind in ("upivot", "tpivot") else ny + 1
        i, turn = np.arange(nx), 1 if kind == "tpivot" else 0
        self.across, self.across_u = (nx - 1 - turn - i) % nx, (nx - turn - i) % nx

    @property
    def once(self):
        """The cells without the second copies of the last row."""
        out = np.ones((self.ny, self.nx), bool)
        if self.rows_v == self.ny:
            out[-1] = np.arange(self.nx) <= self.across
        return out

    @property
    def dy_u(self):
        return R * arc(self.corners[1:], self.corners[:-1])

    @property
    def dx_v(self):
        return R * arc(self.corners[:, 1:], self.corners[:, :-1])

    @property
    def area(self):
        q = self.corners
        a, b, c, d = q[:-1, :-1], q[:-1, 1:], q[1:, 1:], q[1:, :-1]

        def triangle(a, b, c):
            up = np.abs(np.einsum("...i,...i", a, np.cross(b, c)))
            return 2.0 * np.arctan2(up, 1 + sum(np.einsum("...i,...i", p, r) for p, r in ((a, b), (b, c), (c, a))))
        return R ** 2 * (triangle(a, b, c) + triangle(a, c, d))

    def around(self, a):
        """``(.., rows, nx)`` with the column before the first and one row more on both ends: the neighbours."""
        west = a[..., -1:] if self.folded else 0 * a[..., -1:]
        a = np.concatenate([west, a, a[..., :1] if self.folded else 0 * a[..., :1]], -1)
        row = 0 * a[..., :1, :]
        if self.folded:
            beyond = a[..., -2 if self.rows_v == self.ny else -1, 1:-1][..., self.across]
            north = np.concatenate([beyond[..., -1:], beyond, beyond[..., :1]], -1)[..., None, :]
        else:
            north = row
        return np.concatenate([row, a, north], -2)

    def thickness(self):
        """The top layer first: cells ``(K, ny, nx)``, u sides ``(K, ny, nx+1)``, v sides ``(K, ny+1, nx)``."""
        top, low = self.zw[:-1, None, None], self.zw[1:, None, None]
        c = np.clip(np.minimum(low, self.floor) - top, 0.0, None)
        a = self.around(c)
        return (c, np.minimum(a[:, 1:-1, 1:], a[:, 1:-1, :-1]), np.minimum(a[:, 1:, 1:-1], a[:, :-1, 1:-1]))

    def fold(self, u, v):
        """Speeds on all sides, also those the files leave out: the copies across the fold with the other sign."""
        u, v = u.copy(), v.copy()
        if self.folded:
            u[..., -1] = u[..., 0]
        if self.kind == "fpivot":
            v[..., -1, :] = np.where(np.arange(self.nx) > self.across, -v[..., -1, self.across], v[..., -1, :])
        elif self.folded:
            v[..., -1, :] = -v[..., -2, :][..., self.across]
            first = np.arange(self.nx) > self.across_u
            u[..., -1, :-1] = np.where(first, -u[..., -1, self.across_u], u[..., -1, :-1])
            u[..., -1, -1] = u[..., -1, 0]
        return u, v

    def speeds(self, records=1, seed=1):
        rng, K = np.random.default_rng(seed), self.zw.size - 1
        u, v = self.fold(rng.normal(size=(records, K, self.ny, self.nx + 1)),
                         rng.normal(size=(records, K, self.ny + 1, self.nx)))
        _, tu, tv = self.thickness()
        return np.where(tu > 0, u, 0.0), np.where(tv > 0, v, 0.0)

    def turning(self, spin, records=2):
        """Speeds of a solid rotation ``spin`` (1/s): its exact flows through all sides."""
        q = self.corners @ np.asarray(spin)
        with np.errstate(divide="ignore", invalid="ignore"):
            u, v = R ** 2 * np.diff(q, axis=0) / self.dy_u, -R ** 2 * np.diff(q, axis=1) / self.dx_v
        _, tu, tv = self.thickness()
        return tuple(np.where(t > 0, np.nan_to_num(a), 0.0)[None].repeat(records, 0) for a, t in ((u, tu), (v, tv)))

    def flows(self, u, v):
        """Volume flows (m3/s) through the sides."""
        _, tu, tv = self.thickness()
        return u * tu * self.dy_u, v * tv * self.dx_v


def write(path, s, u, v, *, eta=None, moving=False, times=None, change=None):
    """Write one file.  ``u (time, K, ny, nx+1)``, ``v (time, K, ny+1, nx)`` on all sides, the top layer first."""
    Z, nt = "r" if moving else "z", len(u)
    nxf = s.nx if s.folded else s.nx + 1
    c = s.thickness()[0][::-1]
    index = lambda j, i: (f"j_a{j}a", f"i_{i}aa")
    data, coords = {}, {}
    for j, i, p, dx, dy in (("c", "c", s.centres, None, None), ("c", "f", s.on_u, None, s.dy_u),
                            ("f", "c", s.on_v, s.dx_v, None), ("f", "f", s.corners, None, None)):
        cut = np.s_[:s.rows_v if j == "f" else s.ny, :nxf if i == "f" else s.nx]
        lon, lat = lonlat(p[cut])
        coords[f"{LAM}_{i}{j}a"], coords[f"{PHI}_{i}{j}a"] = (index(j, i), lon), (index(j, i), lat)
        for name, a in ((f"{DEL}x", dx), (f"{DEL}y", dy)):
            if a is not None:
                data[f"{name}_{i}{j}a"] = (index(j, i), a[cut])
    zf = 0.0 - s.zw[::-1]
    T = np.arange(s.ny * s.nx).reshape(s.ny, s.nx) + 1e4 * np.arange(s.zw.size - 1)[:, None, None]
    data.update({
        "Az_cca": (index("c", "c"), s.area), "bottom_height": (index("c", "c"), np.where(s.floor > 0, -s.floor, 10.0)),
        "peripheral_nodes_ccc": ((f"{Z}_aac", *index("c", "c")), (c == 0).astype(float)),
        "u": (("time", f"{Z}_aac", *index("c", "f")), u[:, ::-1, :, :nxf]),
        "v": (("time", f"{Z}_aac", *index("f", "c")), v[:, ::-1, :s.rows_v]),
        "T": (("time", f"{Z}_aac", *index("c", "c")), np.where(c > 0, T[::-1], 0.0)[None].repeat(nt, 0))})
    if eta is not None:
        data["eta"] = (("time", *index("c", "c")), np.where(s.floor > 0, eta, 0.0))
    times = 3600.0 * np.arange(nt) if times is None else np.asarray(times, float)
    out = xr.Dataset(data, coords={**coords, "time": ("time", times, {"units": "seconds"}), f"{Z}_aaf": zf,
                                   f"{Z}_aac": 0.5 * (zf[1:] + zf[:-1])})
    out.attrs = {"schedule": "TimeInterval", "interval": 3600.0, "start_date": "2024-01-01T00:00:00"}
    out = out if change is None else change(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_netcdf(path, encoding={n: {"_FillValue": None} for n in out.variables}, unlimited_dims=["time"])
    return path
