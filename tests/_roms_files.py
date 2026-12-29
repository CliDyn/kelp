"""Synthetic output of ROMS and CROCO for ``tests/test_roms_reader.py``.

:func:`make` writes the names, dimensions and attributes of four families of files (:data:`FAMILIES`):
Rutgers ROMS (from the headers of real history files), UCLA ROMS, CROCO of today, and ROMS-AGRIF with the
older CROCO.  The layers count from the bottom up.  The arithmetic follows the source of the model
and shares nothing with the reader:

- ``z_w``: ``set_depth.F``; form 2 of the transform is that of Shchepetkin and McWilliams (2005);
- a side is as thick as the plain mean of its two rho points: ``set_massflux.F``;
- W: ``omega.F``, the sum of the fluxes from the bottom, less its part of the value at the surface.

Speeds, scalars and results are given and returned with the TOP layer first.
"""
from dataclasses import dataclass, field

import numpy as np
import xarray as xr

R = 6371315.0
#: family -> (names of the last two dimensions of u and of v, time dimension, time variables)
FAMILIES = {"rutgers": ((("eta_u", "xi_u"), ("eta_v", "xi_v")), "ocean_time", ("ocean_time",)),
            "ucla": ((("eta_rho", "xi_u"), ("eta_v", "xi_rho")), "time", ("ocean_time",)),
            "croco": ((("eta_rho", "xi_u"), ("eta_v", "xi_rho")), "time", ("time",)),
            "agrif": ((("eta_rho", "xi_u"), ("eta_v", "xi_rho")), "time", ("scrum_time", "time"))}
EPOCH = "seconds since 2020-01-01 00:00:00"


@dataclass
class Case:
    """The rho points ``(ny, nx)``, the outer rows and columns included; ``h`` (m) and ``mask``."""
    h: np.ndarray
    mask: np.ndarray
    hc: float = 20.0
    form: int = 2
    K: int = 4
    west: float = 5.0                       #: longitude of the first psi column
    south: float = 50.0
    d: tuple = (0.02, 0.01)                 #: spacing (deg) in x and y
    rivers: list = field(default_factory=list)      #: ("u" | "v", j, i) indices in the file

    @property
    def lon_psi(self):
        ny, nx = self.h.shape
        return np.tile(self.west + self.d[0] * np.arange(nx - 1), (ny - 1, 1))

    @property
    def lat_psi(self):
        ny, nx = self.h.shape
        return np.tile((self.south + self.d[1] * np.arange(ny - 1))[:, None], (1, nx - 1))

    @property
    def rho(self):
        """Longitude and latitude of the rho points."""
        ny, nx = self.h.shape
        return np.meshgrid(self.west + self.d[0] * (np.arange(nx) - 0.5),
                           self.south + self.d[1] * (np.arange(ny) - 0.5))

    @property
    def pm(self):
        return 1.0 / (R * np.cos(np.deg2rad(self.rho[1])) * np.deg2rad(self.d[0]))

    @property
    def pn(self):
        return np.full(self.h.shape, 1.0 / (R * np.deg2rad(self.d[1])))

    @property
    def s_w(self):
        return np.linspace(-1.0, 0.0, self.K + 1)

    @property
    def Cs_w(self):
        s = self.s_w
        return (1.0 - np.cosh(3.0 * s)) / (np.cosh(3.0) - 1.0)

    def z_w(self, zeta=0.0):
        """Heights (m, up) of the interfaces ``(K + 1, ny, nx)``, the bottom first."""
        s, C, h = self.s_w[:, None, None], self.Cs_w[:, None, None], self.h
        if self.form == 1:
            z0 = self.hc * (s - C) + C * h
            return z0 + zeta * (1.0 + z0 / h)
        return zeta + (zeta + h) * (self.hc * s + C * h) / (self.hc + h)

    def Hz(self, zeta=0.0):
        """Thickness (m) of the layers, the bottom first; land has zeta = 0."""
        return np.diff(self.z_w(np.where(self.mask > 0, zeta, 0.0)), axis=0)

    @property
    def open_sides(self):
        """Where u and v are more than the fill value: between water, and the rivers."""
        m = self.mask > 0
        out = {"u": m[:, 1:] & m[:, :-1], "v": m[1:] & m[:-1]}
        for which, j, i in self.rivers:
            out[which][j, i] = True
        return out["u"], out["v"]

    def fluxes(self, u, v, zeta):
        """``Huon, Hvom`` (m3/s), the bottom layer first, of speeds with the top layer first."""
        Hz, (on_u, on_v) = self.Hz(zeta), self.open_sides
        wide_u = 2.0 / (self.pn[:, 1:] + self.pn[:, :-1])
        wide_v = 2.0 / (self.pm[1:] + self.pm[:-1])
        return (np.where(on_u, u[::-1], 0) * 0.5 * (Hz[:, :, 1:] + Hz[:, :, :-1]) * wide_u,
                np.where(on_v, v[::-1], 0) * 0.5 * (Hz[:, 1:] + Hz[:, :-1]) * wide_v)

    def model_w(self, u, v, zeta):
        """omega (m/s, positive DOWN) of the interior rho points, the surface first."""
        Hu, Hv = self.fluxes(u, v, zeta)
        out = Hu[:, 1:-1, 1:] - Hu[:, 1:-1, :-1] + Hv[:, 1:, 1:-1] - Hv[:, :-1, 1:-1]
        W = -np.concatenate([0 * out[:1], np.cumsum(out, 0)])
        z = self.z_w(np.where(self.mask > 0, zeta, 0.0))[:, 1:-1, 1:-1]
        W = W - W[-1] * (z - z[0]) / (z[-1] - z[0])
        return -(W * (self.pm * self.pn)[1:-1, 1:-1])[::-1]

    def rise(self, u, v, zeta):
        """d zeta / dt (m/s) of the interior rho points."""
        Hu, Hv = self.fluxes(u, v, zeta)
        out = Hu[:, 1:-1, 1:] - Hu[:, 1:-1, :-1] + Hv[:, 1:, 1:-1] - Hv[:, :-1, 1:-1]
        return -out.sum(0) * (self.pm * self.pn)[1:-1, 1:-1]


def make(path, c: Case, u, v, zeta, *, family="rutgers", times=None, scalars=None, grid=True, change=None,
         dcrit=None):
    """Write one file and return its dataset.

    ``u (time, K, ny, nx - 1)``, ``v (time, K, ny - 1, nx)``, ``zeta (time, ny, nx)``, ``scalars``:
    name -> ``(time, K or K + 1, ny, nx)`` or ``(time, ny, nx)``.  Rutgers has the fill value 1e37
    where the mask of the model is 0, the others have 0 there.  ``grid``: with the static fields.
    ``change``: what is done to the dataset before it is written.
    ``dcrit``: the run was made with WET_DRY and this depth (m) of the water in dry cells (``wetdry.F``):
    zeta is at least ``dcrit - h``, and a side between two dry cells has no speed and the fill value.
    """
    if dcrit is not None:
        zeta = np.maximum(zeta, dcrit - c.h)
        dry = zeta + c.h <= dcrit + 1e-9
    (on_u, on_v), tdim, clocks = FAMILIES[family]
    rutgers, rho = family == "rutgers", ("eta_rho", "xi_rho")
    open_u, open_v = c.open_sides
    times = 3600.0 * np.arange(len(u)) if times is None else np.asarray(times, float)

    def record(a, dims, mask):
        a = np.asarray(a, float)
        a = np.where(mask, a[:, ::-1] if a.ndim == 4 else a, 1e37 if rutgers else 0.0).astype("f4")
        level = {c.K: ("s_rho",), c.K + 1: ("s_w",)}[a.shape[1]] if a.ndim == 4 else ()
        return (tdim, *level, *dims), a, {"_FillValue": np.float32(1e37)} if rutgers else {}

    wet = c.mask > 0
    ds = xr.Dataset({"u": record(u, on_u, open_u), "v": record(v, on_v, open_v),
                     "zeta": record(zeta, rho, wet),
                     **{n: record(a, rho, wet) for n, a in (scalars or {}).items()}})
    if dcrit is not None:
        for name, both in (("u", dry[:, :, 1:] & dry[:, :, :-1]), ("v", dry[:, 1:] & dry[:, :-1])):
            ds[name] = ds[name].where(~both[:, None], 1e37 if rutgers else 0.0).astype("f4")
        ds["wetdry_mask_rho"] = (tdim, *rho), np.where(dry, 0.0, 1.0)
    dated = family in ("rutgers", "croco")
    for name in clocks:
        ds[name] = tdim, times, ({"units": EPOCH, "calendar": "proleptic_gregorian"} if dated
                                 else {"units": "second"})
    if grid:
        lon, lat = c.rho
        ds = ds.assign(h=(rho, c.h), pm=(rho, c.pm), pn=(rho, c.pn), mask_rho=(rho, c.mask.astype(float)),
                       lon_rho=(rho, lon), lat_rho=(rho, lat))
        half = 0.5 / c.K
        s_r = c.s_w[1:] - half
        if rutgers:
            psi = ("eta_psi", "xi_psi")
            m = c.mask.astype(float)
            ds = ds.assign(lon_psi=(psi, c.lon_psi), lat_psi=(psi, c.lat_psi),
                           mask_u=(on_u, m[:, 1:] * m[:, :-1]), mask_v=(on_v, m[1:] * m[:-1]))
        if family == "ucla":
            ds.attrs.update(hc=c.hc, Cs_w=c.Cs_w, Cs_r=s_r, theta_s=6.0, theta_b=2.0)
        else:
            s, C = ("sc_", "Cs_r") if family == "agrif" else ("s_", "Cs_rho" if family == "croco" else "Cs_r")
            lev = {"rho": "s_rho", "r": "s_rho", "w": "s_w"}
            ds = ds.assign({s + ("r" if family == "agrif" else "rho"): (lev["r"], s_r), s + "w": ("s_w", c.s_w),
                            C: ("s_rho", s_r), "Cs_w": ("s_w", c.Cs_w), "hc": ((), c.hc),
                            "Vtransform": ((), np.int32(c.form))})
        if family == "croco":
            ds.attrs["VertCoordType"] = "NEW"
    if change is not None:
        ds = change(ds)
    ds.to_netcdf(path)
    return ds
