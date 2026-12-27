"""Synthetic output of Oceananigans for ``tests/test_oceananigans_reader.py``.

:func:`make` writes what the NetCDF writer of version 0.120 writes for a
``LatitudeLongitudeGrid`` with partial cells: the names and dimensions of :data:`VARIABLES`, taken
from the headers of real files (layers at rest and moving, snapshots and means), layer 0 the
deepest, one face more than cells in a bounded direction, 0 on land.  Its w is that of the model:
continuity upward from the floor, relative to the moving layers.  Nothing here comes from the
reader.
"""
from dataclasses import dataclass

import numpy as np
import xarray as xr

R = 6.371e6                                     # m, the model's sphere
LAM, PHI, DEL, ETA = "\u03bb", "\u03c6", "\u0394", "\u03b7"
LON_F, LON_C, LAT_F, LAT_C = f"{LAM}_faa", f"{LAM}_caa", f"{PHI}_afa", f"{PHI}_aca"

#: variable -> its dimensions; Z is ``z``, or ``r`` where the layers move
VARIABLES = {
    "bottom_height": (LAT_C, LON_C),
    **{f"{kind}_nodes_{at}": dims for kind in ("inactive", "peripheral") for at, dims in (
        ("ccc", ("Z_aac", LAT_C, LON_C)), ("ccf", ("Z_aaf", LAT_C, LON_C)),
        ("cfc", ("Z_aac", LAT_F, LON_C)), ("fcc", ("Z_aac", LAT_C, LON_F)))},
    **{f"{DEL}{d}_{at}": dims for d in "xy" for at, dims in (
        ("cca", (LAT_C, LON_C)), ("cfa", (LAT_F, LON_C)), ("fca", (LAT_C, LON_F)),
        ("ffa", (LAT_F, LON_F)))},
    f"{DEL}Z_aac": ("Z_aac",), f"{DEL}Z_aaf": ("Z_aaf",),
    f"{DEL}{LAM}_caa": (LON_C,), f"{DEL}{LAM}_faa": (LON_F,),
    f"{DEL}{PHI}_aca": (LAT_C,), f"{DEL}{PHI}_afa": (LAT_F,),
    "S": ("time", "Z_aac", LAT_C, LON_C), "T": ("time", "Z_aac", LAT_C, LON_C),
    "eta": ("time", "Z_aaf_2", LAT_C, LON_C),
    "u": ("time", "Z_aac", LAT_C, LON_F), "v": ("time", "Z_aac", LAT_F, LON_C),
    "w": ("time", "Z_aaf", LAT_C, LON_C)}
LOCATION = {"u": "(Face, Center, Center)", "v": "(Center, Face, Center)", "w": "(Center, Center, Face)",
            "T": "(Center, Center, Center)", "S": "(Center, Center, Center)",
            "eta": "(Center, Center, Face)", "bottom_height": "(Center, Center, Nothing)"}


@dataclass
class Box:
    """``faces`` of the columns (one per column where ``around`` the Earth) and of the rows
    (deg), interfaces ``zw`` of the layers (m, down, the surface first), depth ``floor`` of every
    cell (0 = land)."""
    lon_f: np.ndarray
    lat_f: np.ndarray
    zw: np.ndarray
    floor: np.ndarray
    around: bool = False

    @property
    def shape(self):
        return self.floor.shape

    @property
    def lon_c(self):
        east = np.r_[self.lon_f[1:], self.lon_f[0] + 360.0] if self.around else self.lon_f[1:]
        return 0.5 * (east + self.lon_f[:east.size])

    @property
    def dlon(self):
        return 2.0 * (self.lon_c - self.lon_f[:self.lon_c.size])

    @property
    def area(self):
        return R ** 2 * np.diff(np.sin(np.deg2rad(self.lat_f)))[:, None] * np.deg2rad(self.dlon)

    @property
    def dy_u(self):
        """Lengths of the sides of u ``(ny, faces)``."""
        return np.repeat(R * np.deg2rad(np.diff(self.lat_f))[:, None], self.lon_f.size, axis=1)

    @property
    def dx_v(self):
        return R * np.cos(np.deg2rad(self.lat_f))[:, None] * np.deg2rad(self.dlon)

    def thickness(self):
        """At rest, the DEEPEST layer first: cells, u sides, v sides.  An outer side is as thick as
        its one cell."""
        top, low = self.zw[:-1, None, None], self.zw[1:, None, None]
        c = np.clip(np.minimum(low, self.floor) - top, 0.0, None)[::-1]
        c[c < 1e-6 * self.zw[-1]] = 0.0
        west = np.roll(c, 1, axis=2) if self.around else np.concatenate([c[..., :1], c[..., :-1]], 2)
        u = np.minimum(west, c)
        u = u if self.around else np.concatenate([u, c[..., -1:]], 2)
        v = np.concatenate([c[:, :1], np.minimum(c[:, 1:], c[:, :-1]), c[:, -1:]], 1)
        return c, u, v


def side_eta(b: Box, eta):
    """The plain mean of the two cells of a side; an outer side takes its one cell."""
    if b.around:
        u = 0.5 * (np.roll(eta, 1, axis=1) + eta)
    else:
        u = np.concatenate([eta[:, :1], 0.5 * (eta[:, 1:] + eta[:, :-1]), eta[:, -1:]], 1)
    return u, np.concatenate([eta[:1], 0.5 * (eta[1:] + eta[:-1]), eta[-1:]], 0)


def stretches(b: Box, eta):
    """``(h + eta) / h`` of the cells, and of the sides with the mean eta over their own depth."""
    out = []
    for h, e in zip((d.sum(0) for d in b.thickness()), (eta, *side_eta(b, eta))):
        out.append(np.where(h > 0, 1.0 + e / np.where(h > 0, h, 1.0), 1.0))
    return out


def model_w(b: Box, u, v, eta=None):
    """w (m/s, up) on the interfaces, the deepest first; ``eta``: relative to moving layers."""
    c, tu, tv = b.thickness()
    if eta is not None:
        _, su, sv = stretches(b, eta)
        tu, tv = tu * su, tv * sv
    fu, fv = u * tu * b.dy_u, v * tv * b.dx_v
    east = np.roll(fu, -1, axis=2) if b.around else fu[..., 1:]
    out = east - fu[..., :b.shape[1]] + fv[:, 1:] - fv[:, :-1]
    w = np.concatenate([0 * c[:1], -np.cumsum(out, 0)]) / b.area
    if eta is None:
        return w
    h = c.sum(0)
    part = np.concatenate([0 * c[:1], np.cumsum(c, 0)]) / np.where(h > 0, h, 1.0)
    return w - part * w[-1]


def make(path, b: Box, u, v, *, eta=None, moving=False, times=None, window=None, start="2024-01-01T00:00:00",
         units="seconds", peripheral=True, scalars=None, change=None):
    """Write one file and return its dataset.

    ``u (time, K, ny, faces)``, ``v (time, K, ny + 1, nx)``: the TOP layer first, m/s; made 0 on
    closed sides.  ``eta (time, ny, nx)``.  ``window``: a file of means over that time (s).
    ``scalars``: name -> ``(time, K, ny, nx)``, the top layer first; else T is the number of the
    cell in its layer plus 1000 times the layer from the top, S is T + 0.5.  ``change``: what is
    done to the dataset before it is written.
    """
    Z = "r" if moving else "z"
    K, (ny, nx) = b.zw.size - 1, b.shape
    c, tu, tv = b.thickness()
    u, v = (np.where(t > 0, np.asarray(a, float)[:, ::-1], 0.0) for a, t in ((u, tu), (v, tv)))
    nt = len(u)
    times = 3600.0 * np.arange(nt) if times is None else np.asarray(times, float)
    e = np.zeros((nt, ny, nx)) if eta is None else np.where(b.floor > 0, eta, 0.0)
    dry = c == 0
    if scalars is None:
        T = np.arange(ny * nx).reshape(ny, nx) + 1000.0 * np.arange(K)[:, None, None]
        scalars = {"T": np.broadcast_to(T, (nt, K, ny, nx)), "S": np.broadcast_to(T, (nt, K, ny, nx)) + 0.5}
    lon_f, lat_f, zf = b.lon_f, b.lat_f, 0.0 - b.zw[::-1]
    coslat_c = np.cos(np.deg2rad(0.5 * (lat_f[1:] + lat_f[:-1])))
    dlam, dphi = np.deg2rad(b.dlon), np.deg2rad(np.diff(lat_f))
    dlam_f = np.resize(dlam, lon_f.size)
    node_f = np.zeros((K + 1, ny, nx))
    node_f[0], node_f[-1], node_f[1:-1] = 1, 1, dry[1:] | dry[:-1]
    closed_u, closed_v = tu == 0, tv == 0
    if not b.around:
        closed_u[..., [0, -1]] = True
    closed_v[:, [0, -1]] = True
    data = {
        "bottom_height": -b.floor,
        **{f"{kind}_nodes_{at}": a for kind in ("inactive", "peripheral") for at, a in (
            ("ccc", dry), ("ccf", node_f), ("cfc", closed_v), ("fcc", closed_u))},
        f"{DEL}x_cca": R * np.outer(coslat_c, dlam), f"{DEL}x_cfa": b.dx_v,
        f"{DEL}x_fca": R * np.outer(coslat_c, dlam_f),
        f"{DEL}x_ffa": R * np.outer(np.cos(np.deg2rad(lat_f)), dlam_f),
        f"{DEL}y_cca": R * np.repeat(dphi[:, None], nx, 1), f"{DEL}y_fca": b.dy_u,
        f"{DEL}y_cfa": R * np.repeat(np.resize(dphi, ny + 1)[:, None], nx, 1),
        f"{DEL}y_ffa": R * np.repeat(np.resize(dphi, ny + 1)[:, None], lon_f.size, 1),
        f"{DEL}Z_aac": np.diff(zf), f"{DEL}Z_aaf": np.resize(np.diff(zf), K + 1),
        f"{DEL}{LAM}_caa": b.dlon, f"{DEL}{LAM}_faa": np.resize(b.dlon, lon_f.size),
        f"{DEL}{PHI}_aca": np.diff(lat_f), f"{DEL}{PHI}_afa": np.resize(np.diff(lat_f), ny + 1),
        "u": u, "v": v,
        "w": np.stack([model_w(b, a, d, f if moving else None) for a, d, f in zip(u, v, e)]),
        "eta": e[:, None],
        **{n: np.where(dry, 0.0, np.asarray(a)[:, ::-1]) for n, a in scalars.items()}}
    dims_of = {**{n: VARIABLES["T"] for n in scalars}, **VARIABLES}
    named = lambda text: text.replace("Z_", f"{Z}_")
    out = xr.Dataset(
        {named(n): (tuple(map(named, dims_of[n])), np.asarray(a).astype(np.float32),
                    {"location": LOCATION[n]} if n in LOCATION else {}) for n, a in data.items()},
        coords={"time": ("time", times, {"units": units, "long_name": "Time"}), LON_F: lon_f, LON_C: b.lon_c,
                LAT_F: lat_f, LAT_C: 0.5 * (lat_f[1:] + lat_f[:-1]), f"{Z}_aaf": zf,
                f"{Z}_aac": 0.5 * (zf[1:] + zf[:-1]), f"{Z}_aaf_2": zf[-1:]})
    if eta is None:
        out = out.drop_vars(["eta", f"{Z}_aaf_2"])
    if not peripheral:
        out = out.drop_vars([n for n in out if "_nodes_" in n])
    every = float(np.diff(times)[-1]) if nt > 1 else 3600.0
    out.attrs = {"Oceananigans": "This file was generated using Oceananigans v0.120.1", "interval": every,
                 "schedule": "TimeInterval" if window is None else "AveragedTimeInterval",
                 **({} if start is None else {"start_date": start}),
                 **({} if window is None else {"time_averaging_window": float(window),
                                               "time_averaging_stride": 1})}
    if change is not None:
        out = change(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_netcdf(path, encoding={n: {"_FillValue": None} for n in out.variables}, unlimited_dims=["time"])
    return out
