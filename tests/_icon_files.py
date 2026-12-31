"""Synthetic files of ICON-O: a patch of triangles, written as the model or as CMIP6 writes them.

Nothing here comes from the reader: the transports through the edges and the vertical velocity are
worked out again, one edge at a time.
"""
import math

import numpy as np
import xarray as xr

R = 6.371229e6
RAD = math.pi / 180.0
FILL = 1.0e20


def xyz(lon, lat):
    lon, lat = np.asarray(lon) * RAD, np.asarray(lat) * RAD
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)


def arc(a, b):
    """The angle between two points by the formula of haversines, from (lon, lat) in degrees."""
    (x1, y1), (x2, y2) = np.asarray(a) * RAD, np.asarray(b) * RAD
    h = math.sin((y2 - y1) / 2) ** 2 + math.cos(y1) * math.cos(y2) * math.sin((x2 - x1) / 2) ** 2
    return 2.0 * math.asin(math.sqrt(h))


class Patch:
    """Triangles of about 0.2 degrees; ``levels`` counts the water of each one.  The cells at the rim are
    land, as is an island."""

    def __init__(self, nx=9, ny=8, west=10.0, south=50.0, step=0.2, zw=(0.0, 10.0, 30.0, 60.0), island=True, seed=1):
        self.zw = np.asarray(zw, float)
        i, j = np.meshgrid(np.arange(nx + 1), np.arange(ny + 1))
        rng = np.random.default_rng(seed)
        inner = (i > 0) & (i < nx) & (j > 0) & (j < ny)
        shake = np.where(inner, 1.0, 0.0) * rng.uniform(-0.08, 0.08, (2, ny + 1, nx + 1)) * step
        self.lon = (west + step * 1.5 * (i + 0.5 * (j % 2)) + shake[0]).ravel()
        self.lat = (south + step * 0.85 * j + shake[1]).ravel()
        at = lambda a, b: b * (nx + 1) + a
        tri = []
        for b in range(ny):
            for a in range(nx):
                if b % 2 == 0:
                    tri += [(at(a, b), at(a + 1, b), at(a, b + 1)), (at(a + 1, b), at(a + 1, b + 1), at(a, b + 1))]
                else:
                    tri += [(at(a, b), at(a + 1, b), at(a + 1, b + 1)), (at(a, b), at(a + 1, b + 1), at(a, b + 1))]
        self.tri = np.array(tri)
        self.levels = rng.integers(1, self.zw.size, len(tri))
        self.levels[~inner.ravel()[self.tri].all(1)] = 0
        if island:
            self.levels[len(tri) // 2 + nx // 2] = 0
        p = xyz(self.lon, self.lat)[self.tri]
        n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])          # the circumcentre
        n /= np.linalg.norm(n, axis=1)[:, None]
        self.clon, self.clat = np.arctan2(n[:, 1], n[:, 0]) / RAD, np.arcsin(n[:, 2]) / RAD

    @property
    def size(self):
        return len(self.tri)

    def cut(self, keep):
        """The cells ``keep`` alone, as after a cut of the files."""
        out = object.__new__(Patch)
        out.__dict__ = {**self.__dict__, **{k: getattr(self, k)[keep] for k in ("tri", "levels", "clon", "clat")}}
        return out

    def through(self, u, v, k, has=None):
        """``(cells, 3)`` the transport (m3/s) out of every cell through the edge from corner c to c + 1.
        ``has``: the cells with ice; an edge takes the speed of these alone, NaN where there is none."""
        dz, out = np.diff(self.zw)[k], np.zeros((self.size, 3))
        cells = {}
        for t, corners in enumerate(self.tri):
            for c in range(3):
                cells.setdefault(frozenset((corners[c], corners[(c + 1) % 3])), []).append((t, c))
        for ends, sides in cells.items():
            if any(self.levels[t] <= k for t, _ in sides):
                continue
            a, b = ((self.lon[n], self.lat[n]) for n in ends)
            m = xyz(*a) + xyz(*b)
            mlon, mlat = math.atan2(m[1], m[0]) / RAD, math.asin(m[2] / np.linalg.norm(m)) / RAD
            far = [arc((self.clon[t], self.clat[t]), (mlon, mlat)) * (has is None or bool(has[t])) for t, _ in sides]
            for t, c in sides:
                # outward: across the way from corner c to c + 1, away from the third corner
                p, q, o = (xyz(self.lon[n], self.lat[n]) for n in (self.tri[t][c], self.tri[t][(c + 1) % 3],
                                                                  self.tri[t][(c + 2) % 3]))
                normal = np.cross(q, p)
                normal /= np.linalg.norm(normal)
                if normal @ o > 0:
                    normal = -normal
                if not any(far):
                    out[t, c] = np.nan
                    continue
                for (s, _), way in zip(sides, far):
                    if not way:
                        continue
                    x, y = self.clon[s] * RAD, self.clat[s] * RAD
                    vector = (u[s] * np.array([-math.sin(x), math.cos(x), 0.0])
                              + v[s] * np.array([-math.sin(y) * math.cos(x), -math.sin(y) * math.sin(x), math.cos(y)]))
                    out[t, c] += way / sum(far) * (vector @ normal) * arc(a, b) * R * dz
        return out

    def area(self):
        """m2, by the excess of the angles."""
        p, out = xyz(self.lon, self.lat)[self.tri], np.zeros(self.size)
        for t in range(self.size):
            for c in range(3):
                a, b, d = p[t, c], p[t, (c + 1) % 3], p[t, (c + 2) % 3]
                x, y = np.cross(a, b), np.cross(a, d)
                out[t] += math.acos(x @ y / np.linalg.norm(x) / np.linalg.norm(y))
        return (out - math.pi) * R ** 2


def write(folder, patch, u, v, *, style="model", times=None, land=FILL, scalars=None, turn=True, axis=None):
    """Write ``u``, ``v`` ``(time, level, cell)``; returns ``(mesh.meshpath, data.ncinput)``.

    ``style``: ``model`` (a grid file in radians; the output holds no coordinates of the cells) or ``cmip6``
    (every variable in a file with corners in degrees and time bounds).  ``land``: what stands there.
    ``axis``: values and units of the time in place of days since 2020-01-01.
    ``turn``: every second cell names its corners clockwise, as the grid of the model does.
    """
    nt, K, C = u.shape
    dry = np.broadcast_to(np.arange(K)[:, None] >= patch.levels, u.shape)
    tri = patch.tri.copy()
    if turn:
        tri[::2] = tri[::2, ::-1]
    centres = 0.5 * (patch.zw[1:] + patch.zw[:-1])
    fields = {("u", "v")[n]: np.where(dry, land, a) for n, a in enumerate((u, v))}
    fields.update({n: np.where(dry if a.ndim == 3 else dry[:, 0], land, a) for n, a in (scalars or {}).items()})
    enc = {"_FillValue": FILL if land == FILL else None}
    t = np.arange(nt) + 1.0 if times is None else np.asarray(times, float)
    if style == "model":
        xr.Dataset({"clon_vertices": (("cell", "nv"), patch.lon[tri] * RAD, {"units": "radian"}),
                    "clat_vertices": (("cell", "nv"), patch.lat[tri] * RAD, {"units": "radian"})},
                   coords={"clon": ("cell", patch.clon * RAD, {"units": "radian"}),
                           "clat": ("cell", patch.clat * RAD, {"units": "radian"})}).to_netcdf(folder / "grid.nc")
        ds = xr.Dataset({n: (("time", "depth", "ncells") if a.ndim == 3 else ("time", "ncells"), a,
                             {"units": "m s-1" if n in "uv" else "degC"}) for n, a in fields.items()},
                        coords={"depth": ("depth", centres, {"units": "m"}),
                                "time": ("time", t, {"units": "days since 2020-01-01", "calendar": "proleptic_gregorian"})})
        if axis is not None:
            ds["time"] = ("time", np.asarray(axis[0], float), {**ds["time"].attrs, "units": axis[1]})
        ds.to_netcdf(folder / "oce.nc", encoding={n: enc for n in fields})
        return folder / "grid.nc", folder / "oce.nc"
    for n, a in fields.items():
        name = {"u": "uo", "v": "vo"}.get(n, n)
        ds = xr.Dataset(
            {name: (("time", "lev", "i") if a.ndim == 3 else ("time", "i"), a, {"units": "m s-1" if n in "uv" else "degC"}),
             "time_bnds": (("time", "bnds"), np.stack([t - 0.5, t + 0.5], 1)),
             "vertices_longitude": (("i", "vertices"), patch.lon[tri] % 360.0),
             "vertices_latitude": (("i", "vertices"), patch.lat[tri])},
            coords={"longitude": ("i", patch.clon % 360.0, {"units": "degrees_east", "bounds": "vertices_longitude"}),
                    "latitude": ("i", patch.clat, {"units": "degrees_north", "bounds": "vertices_latitude"}),
                    "lev": ("lev", centres, {"units": "m"}),
                    "time": ("time", t, {"units": "days since 2020-01-01", "bounds": "time_bnds"})})
        ds.to_netcdf(folder / f"{name}.nc", encoding={name: enc})
    return folder / "uo.nc", [str(folder / f"{ {'u': 'uo', 'v': 'vo'}.get(n, n)}.nc") for n in fields]
