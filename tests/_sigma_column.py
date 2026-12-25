"""A flat FESOM-C sigma case: configured 3-D runs over one water depth and a moving surface.

The mesh has 3 x 3 nodes around (5, 0), one cell of each pair of columns apart from the next: the
western half quadrilaterals, the eastern half triangles, so one file holds both shapes.  The
velocities stand on the cells, one eastward speed per layer, the temperature and the salinity on
the nodes, one value per layer.  Everything is written into the folder a test gives.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

#: 10 layers of one thickness, and 6 that are thin at the surface and at the bed
EVEN = np.linspace(1.0, 0.0, 11)
UNEVEN = np.array([1.0, 0.95, 0.8, 0.5, 0.2, 0.05, 0.0])
#: a point inside a quadrilateral, and one inside a triangle
IN_QUAD, IN_TRIANGLE = (4.4, 0.3), (5.6, 0.2)


def _cells():
    """``(lon, lat)`` of the nodes and the 1-based ``nv``: a triangle repeats its first node."""
    gx, gy = np.meshgrid([4.0, 5.0, 6.0], [-1.0, 0.0, 1.0])
    nv = []
    for j in (0, 3):
        nv.append([j, j + 1, j + 4, j + 3])
        nv += [[j + 1, j + 2, j + 4, j + 1], [j + 2, j + 5, j + 4, j + 2]]
    return gx.ravel(), gy.ravel(), np.array(nv, dtype=np.int32) + 1


def sigma_file(path: Path, depth, eta, *, sigma=EVEN, u=None, record_dt=600.0, scalars=None,
               t0="2000-01-01 00:00:00") -> Path:
    """Write the case: ``eta`` one elevation (m) per record, ``u`` the speed (m/s) of each layer
    (or one row per record), ``scalars`` ``{name: (value per layer or row per record, units)}``."""
    import xarray as xr
    lon, lat, nv = _cells()
    n_time, k = len(eta), len(sigma)

    def rows(values):
        return np.broadcast_to(np.asarray(values, dtype=np.float64), (n_time, k - 1))

    corners = [np.unique(c) - 1 for c in nv]
    cells = (n_time, len(nv), k - 1)
    speed = np.broadcast_to(rows(0.0 if u is None else u)[:, None, :], cells).copy()
    ds = xr.Dataset({
        "lon": ("node", lon), "lat": ("node", lat),
        "depth": ("node", np.broadcast_to(np.asarray(depth, dtype=np.float64), lon.shape).copy()),
        "nv": (("nele", "four"), nv),
        "lon_elem": ("nele", np.array([lon[c].mean() for c in corners])),
        "lat_elem": ("nele", np.array([lat[c].mean() for c in corners])),
        "sigma_lev": ("sigma", np.asarray(sigma, dtype=np.float64)),
        "u": (("time", "nele", "sigmam1"), speed),
        "v": (("time", "nele", "sigmam1"), np.zeros(cells)),
        "w": (("time", "node", "sigma"), np.zeros((n_time, lon.size, k))),
        "eta": (("time", "node"), np.repeat(np.asarray(eta, float)[:, None], lon.size, axis=1)),
    }, coords={"time": ("time", np.arange(n_time) * float(record_dt),
                        {"units": f"seconds since {t0}"})})
    for name, (values, units) in (scalars or {}).items():
        ds[name] = (("time", "node", "sigmam1"),
                    np.broadcast_to(rows(values)[:, None, :], (n_time, lon.size, k - 1)).copy(),
                    {"units": units})
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(path)
    return path


def seed_rows(depths, *, at=IN_TRIANGLE, columns=()) -> list:
    """Seed rows at the point ``at`` (or one point per row), with extra columns from 7 on."""
    points = [at] * len(depths) if np.ndim(at) == 1 else list(at)
    return [(*p, float(z), 0.0, 1.0, 0.0, *(float(c[i]) for c in columns))
            for i, (p, z) in enumerate(zip(points, depths))]


def sigma_config(folder: Path, data: Path, seeds, buoyancy: dict, *, dt=600.0, steps=2,
                 numerics=None, mode=None, time_=None, modules=None, output="out.nc",
                 streams=None) -> Path:
    """The YAML of a run of the case in ``folder``."""
    import yaml

    from tests._gen_golden_stores import _yaml3d
    cfg = _yaml3d(Path(folder), mesh={"type": "fesomc", "meshpath": str(data)}, data=data,
                  seeds=seeds, mode=dict(mode or {}),
                  numerics={"dt": float(dt), "integrator": "euler", "w_interp": "leastsq",
                            "temporal_interp": True, "output_float32": False, **(numerics or {})},
                  time_={"start_time_idx": 0, "n_steps": int(steps), **(time_ or {})},
                  modules={"buoyancy": buoyancy, **(modules or {})}, output=output)
    if streams is not None:
        doc = yaml.safe_load(cfg.read_text())
        doc["data"]["aux_streams"] = streams
        cfg.write_text(yaml.safe_dump(doc))
    return cfg
