"""Synthetic output of FVCOM, as ``mod_ncdio.F`` lays it out, and the same flow as a FESOM-C file."""
from __future__ import annotations

import netCDF4
import numpy as np

M = 111120.0                    # metres per degree of latitude in the step of the tracker
SIGLEV = np.array([0.0, -0.1, -0.3, -0.6, -1.0])
DT = 3600.0


class Case:
    """A grid of ``nx`` x ``ny`` nodes, ``step`` degrees apart, each square cut into two triangles, and a
    flow given by functions of (lon, lat, sigma from 0 to -1, seconds).  ``siglev``: one table, or a
    function of the depths of the nodes that gives the levels ``(K, N)``."""

    def __init__(self, nx=9, ny=7, step=0.01, lon0=0.0, lat0=0.0, bed=lambda x, y: 20.0 + 0 * x,
                 zeta=lambda x, y, t: 0 * x, u=lambda x, y, s, t: 0.1 + 0 * x, v=lambda x, y, s, t: 0 * x,
                 omega=lambda x, y, s, t: 0 * x, n_times=4, siglev=SIGLEV, clockwise=True):
        x, y = np.meshgrid(lon0 + step * np.arange(nx), lat0 + step * np.arange(ny))
        self.lon, self.lat = x.ravel(), y.ravel()
        k = (np.arange(nx - 1) + nx * np.arange(ny - 1)[:, None]).ravel()
        tri = np.concatenate([np.stack([k, k + nx + 1, k + 1], 1), np.stack([k, k + nx, k + nx + 1], 1)])
        self.tri = tri if clockwise else tri[:, ::-1]
        self.h = np.asarray(bed(self.lon, self.lat), float)
        self.t = DT * np.arange(n_times)
        if callable(siglev):
            self.siglev = np.asarray(siglev(self.h), float)
            lay = (0.5 * (self.siglev[:-1] + self.siglev[1:]))[:, self.tri].mean(2)
        else:
            self.siglev = np.repeat(np.asarray(siglev, float)[:, None], self.lon.size, 1)
            lay = 0.5 * (self.siglev[:-1, 0] + self.siglev[1:, 0])
        lonc, latc = self.lon[self.tri].mean(1), self.lat[self.tri].mean(1)
        self.zeta = np.array([zeta(self.lon, self.lat, t) for t in self.t], float)
        self.u, self.v = (np.array([[f(lonc, latc, s, t) for s in lay] for t in self.t], float) for f in (u, v))
        lev = self.siglev if callable(siglev) else self.siglev[:, 0]
        self.omega = np.array([[omega(self.lon, self.lat, s, t) for s in lev] for t in self.t], float)
        self.extra = {}             # name -> (dimensions, values)


def itime(nc, seconds, since="1858-11-17 00:00:00", day=60000, time_type="f4"):
    """``Itime``, ``Itime2`` and ``time`` for ``seconds`` after the start of ``day``."""
    ms = np.round(np.asarray(seconds) * 1000).astype(np.int64)
    for name, values, kind, units in (
            ("time", day + np.asarray(seconds) / 86400.0, time_type, f"days since {since}"),
            ("Itime", day + ms // 86_400_000, "i4", f"days since {since}"),
            ("Itime2", ms % 86_400_000, "i4", "msec since 00:00:00")):
        v = nc.createVariable(name, kind, ("time",))
        v[:] = values
        v.units = units


def write(path, case: Case, *, records=slice(None), clock=itime, skip=(), title="channel", ucf=False,
          system="GeoReferenced", real="f8", wet=None, rename=None):
    """One output file.  ``skip``: variables left out; ``rename``: other names of variables."""
    rename = rename or {}
    with netCDF4.Dataset(str(path), "w") as nc:
        nc.title = title
        if system:
            nc.CoordinateSystem = system
        for dim, size in (("nele", len(case.tri)), ("node", case.lon.size), ("siglay", len(case.siglev) - 1),
                          ("siglev", len(case.siglev)), ("three", 3), ("time", None)):
            nc.createDimension(dim, size)
        clock(nc, case.t[records])
        lay = 0.5 * (case.siglev[:-1] + case.siglev[1:])
        columns = {
            "lon": (("node",), case.lon), "lat": (("node",), case.lat), "h": (("node",), case.h),
            "x": (("node",), case.lon * M), "y": (("node",), case.lat * M),
            "lonc": (("nele",), case.lon[case.tri].mean(1)), "latc": (("nele",), case.lat[case.tri].mean(1)),
            "siglay": (("siglay", "node"), lay), "siglev": (("siglev", "node"), case.siglev),
            "zeta": (("time", "node"), case.zeta[records]), "u": (("time", "siglay", "nele"), case.u[records]),
            "v": (("time", "siglay", "nele"), case.v[records]),
            "omega": (("time", "siglev", "node"), case.omega[records]),
            "ww": (("time", "siglay", "nele"), 0 * case.u[records] + 9.0),
            **{n: (d, a[records] if d[0] == "time" else a) for n, (d, a) in case.extra.items()}}
        if wet is not None:
            columns["wet_nodes"] = (("time", "node"), wet[records])
        for name, (dims, values) in columns.items():
            if name not in skip:
                kind = "i4" if name == "wet_nodes" else "f4" if name == "siglev" else real
                nc.createVariable(rename.get(name, name), kind, dims)[:] = values
        nc.createVariable("grid1" if ucf else "nv", "i4", ("three", "nele"))[:] = case.tri.T + 1
        if ucf:
            nc["grid1"].start_index = 0
        if "omega" not in skip:
            nc[rename.get("omega", "omega")].units = "s-1"
    return path


def write_fesomc(path, case: Case):
    """The same flow under the names and in the layout of FESOM-C."""
    with netCDF4.Dataset(str(path), "w") as nc:
        k = len(case.siglev)
        for dim, size in (("nele", len(case.tri)), ("node", case.lon.size), ("sigmam1", k - 1), ("sigma", k),
                          ("maxnod", 4), ("time", None)):
            nc.createDimension(dim, size)
        t = nc.createVariable("time", "f8", ("time",))
        t[:], t.units = case.t, "seconds since 2023-02-25 00:00:00"
        for name, dims, values in (
                ("lon", ("node",), case.lon), ("lat", ("node",), case.lat), ("depth", ("node",), case.h),
                ("sigma_lev", ("sigma",), 1.0 + case.siglev[:, 0].astype("f4").astype(float)),
                ("eta", ("time", "node"), case.zeta),
                ("u", ("time", "sigmam1", "nele"), case.u), ("v", ("time", "sigmam1", "nele"), case.v),
                ("w", ("time", "sigma", "node"), case.omega),
                *((name, *more) for name, more in case.extra.items() if "nele" not in more[0])):
            nc.createVariable(name, "f8", dims)[:] = values
        nc.createVariable("nv", "i4", ("nele", "maxnod"))[:] = np.pad(case.tri + 1, ((0, 0), (0, 1)))
    return path
