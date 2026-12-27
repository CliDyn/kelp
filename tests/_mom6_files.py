"""Synthetic output of MOM6 for ``tests/test_mom6_reader.py``.

:func:`write` makes the static file and the output of a small regional grid, with the names, dimensions,
attributes and the three layouts of real files (:data:`LAYOUTS`).  The arithmetic follows the model and
shares nothing with the reader: on a side a level is as thick as the mean of its two cells
(``MOM_diag_remap.F90``), stretched evenly by the sea surface (z*).
"""
from dataclasses import dataclass, field

import numpy as np
import xarray as xr

R = 6.371e6
RHO = 1035.0
EPOCH = "days since 2000-01-01 00:00:00"
#: symmetric; the part [0:-1, 0:-1] cut out of a symmetric file; not symmetric
LAYOUTS = ("symmetric", "cut", "plain")
FILL = 1.0e20


@dataclass
class Case:
    """Cells ``(ny, nx)`` of depth ``depth`` (m, 0 = land), interfaces ``zw`` (m, down)."""
    depth: np.ndarray
    zw: np.ndarray
    west: float = 5.0
    south: float = 50.0
    d: tuple = (0.2, 0.1)
    open_edges: tuple = ()          #: ("u" | "v", j, i) sides at which a masked or missing cell lets water in
    static: dict = field(default_factory=dict)

    @property
    def lon_q(self):
        ny, nx = self.depth.shape
        return np.tile(self.west + self.d[0] * np.arange(nx + 1), (ny + 1, 1))

    @property
    def lat_q(self):
        ny, nx = self.depth.shape
        return np.tile((self.south + self.d[1] * np.arange(ny + 1))[:, None], (1, nx + 1))

    @property
    def dy_u(self):
        ny, nx = self.depth.shape
        return np.full((ny, nx + 1), R * np.deg2rad(self.d[1]))

    @property
    def dx_v(self):
        return R * np.cos(np.deg2rad(self.lat_q[:, 1:])) * np.deg2rad(self.d[0])

    @property
    def area(self):
        s = np.sin(np.deg2rad(self.lat_q[:, 1:]))
        return R ** 2 * np.diff(s, axis=0) * np.deg2rad(self.d[0])

    @property
    def cell_h(self):
        """(K, ny, nx) at rest, down to the floor of the model."""
        return np.clip(self.depth - self.zw[:-1, None, None], 0.0, np.diff(self.zw)[:, None, None])

    def masks(self):
        """Open sides of the model."""
        wet = np.pad(self.depth > 0, 1)
        u, v = wet[1:-1, 1:] & wet[1:-1, :-1], wet[1:, 1:-1] & wet[:-1, 1:-1]
        for which, j, i in self.open_edges:
            {"u": u, "v": v}[which][j, i] = True
        return u, v

    def side_h(self, eta=0.0):
        """(K, ...) of the u and the v sides now: the mean of the two cells, at an open edge the one cell."""
        J = 1.0 + np.divide(eta * np.ones(self.depth.shape), self.depth, out=np.zeros(self.depth.shape),
                            where=self.depth > 0)
        h, there = np.pad(self.cell_h * J, ((0, 0), (1, 1), (1, 1))), np.pad(self.depth > 0, 1)
        out = []
        for axis, cut in ((2, np.s_[:, 1:-1]), (1, np.s_[:, :, 1:-1])):
            a, b = (np.take(h, np.arange(h.shape[axis] - 1) + k, axis) for k in (0, 1))
            n = sum(np.take(there, np.arange(h.shape[axis] - 1) + k, axis - 1).astype(int) for k in (0, 1))
            out.append(((a + b) / np.maximum(n, 1))[cut])
        return out


def _part(a, layout, at):
    """The points a file of this layout holds; ``at``: h, u, v, q."""
    if layout == "symmetric":
        return a
    if layout == "cut":
        ny, nx = (a.shape[-2] - (at in "vq"), a.shape[-1] - (at in "uq"))
        return a[..., :ny, :nx]
    return a[..., int(at in "vq"):, int(at in "uq"):]


DIMS = {"h": ("yh", "xh"), "u": ("yh", "xq"), "v": ("yq", "xh"), "q": ("yq", "xq")}


def write(folder, c: Case, u, v, *, layout="symmetric", eta=0.0, times=None, transports=True, speeds=False,
          rho=RHO, scalars=None, calendar="gregorian", change=None, change_static=None):
    """Write ``static.nc`` and ``out.nc`` and return their paths.

    ``u (time, K, ny, nx+1)``, ``v (time, K, ny+1, nx)`` in m/s, the speeds of the model on its sides;
    ``eta (time, ny, nx)`` m; ``scalars``: name -> ``(time, K, ny, nx)`` or ``(time, ny, nx)``.
    """
    ny, nx = c.depth.shape
    lon, lat = (0.25 * (a[1:, 1:] + a[1:, :-1] + a[:-1, 1:] + a[:-1, :-1]) for a in (c.lon_q, c.lat_q))
    open_u, open_v = c.masks()
    axes = {"xh": lon[0], "yh": lat[:, 0], "xq": c.lon_q[0], "yq": c.lat_q[:, 0]}

    def coords(at):
        y, x = DIMS[at]
        return {y: _part(np.tile(axes[y][:, None], (1, 2)), layout, "v" if y == "yq" else "h")[:, 0],
                x: _part(np.tile(axes[x], (2, 1)), layout, "u" if x == "xq" else "h")[0]}

    st = {}
    for name, at, a in (("geolon", "h", lon), ("geolat", "h", lat), ("geolon_c", "q", c.lon_q),
                        ("geolat_c", "q", c.lat_q), ("deptho", "h", np.where(c.depth > 0, c.depth, FILL)),
                        ("areacello", "h", c.area), ("wet", "h", c.depth > 0), ("wet_u", "u", open_u),
                        ("wet_v", "v", open_v), ("dyCu", "u", c.dy_u), ("dxCv", "v", c.dx_v)):
        st[name] = (DIMS[at], _part(a, layout, at).astype(np.float64), {"missing_value": FILL, "_FillValue": FILL})
    st = xr.Dataset(st, coords={**coords("h"), **coords("q")}).assign(c.static)
    st = st if change_static is None else change_static(st)
    st.to_netcdf(folder / "static.nc")

    nt, K = len(u), c.zw.size - 1
    eta = np.broadcast_to(eta, (nt, ny, nx))
    days = 10.0 * np.arange(nt) if times is None else np.asarray(times, float)
    data = {}

    def put(name, at, a, units, wet, **attrs):
        z = ("z_l",) if a.ndim == 4 else ()
        a = np.where(np.isfinite(a) & wet, a, FILL)
        data[name] = (("time", *z, *DIMS[at]), _part(a, layout, at),
                      {"units": units, "_FillValue": FILL, "missing_value": FILL, "cell_methods": "time: mean", **attrs})

    for at, speed, width, is_open, (mass, own) in (("u", u, c.dy_u, open_u, ("umo", "uo")),
                                                   ("v", v, c.dx_v, open_v, ("vmo", "vo"))):
        h = np.stack([c.side_h(e)["uv".index(at)] for e in eta])
        wet = is_open & (h > 0)
        if transports:
            put(mass, at, rho * np.asarray(speed, float) * width * h, "kg s-1", wet)
        if speeds:
            put(own, at, np.asarray(speed, float), "m s-1", wet)
    put("ssh", "h", np.array(eta), "m", c.depth > 0)
    for name, a in (scalars or {}).items():
        a = np.asarray(a, float)
        put(name, "h", a, "degC", c.cell_h > 0 if a.ndim == 4 else c.depth > 0)
    ds = xr.Dataset(data, coords={**coords("h"), **coords("q"), "time": ("time", days, {
        "units": EPOCH, "calendar": calendar, "axis": "T"}),
        "z_l": ("z_l", 0.5 * (c.zw[1:] + c.zw[:-1]), {"units": "meters", "positive": "down", "edges": "z_i"}),
        "z_i": ("z_i", c.zw.astype(float), {"units": "meters", "positive": "down"})})
    ds = ds if change is None else change(ds)
    ds.to_netcdf(folder / "out.nc")
    return folder / "static.nc", folder / "out.nc"
