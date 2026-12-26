"""Synthetic cases of the surface-drift runs: wind and wave streams beside a FESOM2 run.

Only files in ``tmp_path``:

- :func:`fesom2_mesh` — a UGRID FESOM2 mesh diagnostic of a regular lon/lat
  patch (``tests/_fesom2_synth.grid_geometry``, each cell split along its
  south-west to north-east diagonal), with the interfaces ``z_levels`` of a
  3-D z-level run;
- :func:`fesom2_flow` — the ocean of the run on the mesh's nodes (or
  elements): ``u``, ``v`` on ``(time, nod2)`` in 2-D; ``unod``, ``vnod`` on
  ``(time, nz1, nod2)``, ``w`` on ``(time, nz, nod2)`` (positive up, as
  FESOM2 writes it) and ``ssh`` = 0 in 3-D;
- :func:`wind_file`, :func:`wave_file` — CF latitude-longitude NetCDF files
  (the ``cf_latlon`` stream reader) of the 10-m wind and of the wave
  parameters, with ``units`` attributes;
- :func:`seeds_file`, :func:`config` — the seed file (every number written
  with ``repr``, so a seed is the float the test holds) and the YAML of the
  run;
- :func:`run` — the run in resume mode (``kelp run --resume``, as
  ``tests/_column_runs.py``), :func:`traj` the arrays of its trajectory store,
  :func:`attrs` its global attributes.

Every value argument is a number or a callable ``f(t, lon, lat)`` of the
record time ``t`` (s since the epoch) and the coordinates (degrees, arrays of
the grid's points).  The expected positions of the tests come from
:func:`rk4_exact` and :func:`rk4_geo`, plain float64 code of this file, never
from the code under test.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Union

import numpy as np
import xarray as xr

#: metres per degree of latitude (the run's metric)
M = 111120.0
#: the time axis of every file
EPOCH = "seconds since 2005-01-01 00:00:00"
H = 3600.0

Value = Union[float, Callable[..., Any]]


def _values(value: Value, t: float, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    out = value(t, lon, lat) if callable(value) else value
    return np.broadcast_to(np.asarray(out, dtype=np.float64), np.shape(lon)).copy()


def _time(times) -> dict:
    return {"time": ("time", np.asarray(times, dtype=np.float64),
                     {"units": EPOCH, "calendar": "standard"})}


def hourly(n: int, first: int = 0) -> np.ndarray:
    """``n`` hourly record times (s) from hour ``first`` of the epoch."""
    return (np.arange(n, dtype=np.float64) + first) * H


# ---------------------------------------------------------------------------
# the run's mesh and ocean
# ---------------------------------------------------------------------------

def fesom2_mesh(tmp_path, *, lon0: float, lat0: float, nx: int, ny: int, step: float,
                z_levels: Optional[Sequence[float]] = None, name: str = "mesh") -> Path:
    """``<tmp_path>/<name>/fesom.mesh.diag.nc``: ``nx`` x ``ny`` nodes from ``(lon0,
    lat0)`` every ``step`` degrees; ``z_levels`` the interfaces (m, positive down,
    first 0) of a 3-D run, the bed at the last one everywhere (default: the 2-D
    table of ``tests/_fesom2_synth``).  The rotation of a run is a run option
    (:func:`config`), the file is geographic."""
    from tests._fesom2_synth import grid_geometry, write_meshdiag
    d = Path(tmp_path) / name
    d.mkdir(parents=True, exist_ok=True)
    lon, lat, tri = grid_geometry(nx, ny, lon0, lat0, step)
    kw: Dict[str, Any] = {}
    if z_levels is not None:
        lev = np.asarray(z_levels, dtype=np.float64)
        kw = {"zbar": -lev, "zbar_n_bottom": np.full(lon.size, -lev[-1])}
    return write_meshdiag(d / "fesom.mesh.diag.nc", "ugrid", geometry=(lon, lat, tri), **kw)


def mesh_points(mesh: Path, layout: str = "node"):
    """``(lon, lat, levels)`` of a mesh written by :func:`fesom2_mesh`: the nodes (or the
    element centres, the mean of their three nodes) and the interfaces."""
    with xr.open_dataset(str(mesh)) as ds:
        lon = np.asarray(ds["lon"].values, dtype=np.float64)
        lat = np.asarray(ds["lat"].values, dtype=np.float64)
        levels = np.asarray(ds["nz"].values, dtype=np.float64)
        tri = np.asarray(ds["face_nodes"].values, dtype=np.int64) - 1
    if layout == "elem":
        lon, lat = lon[tri].mean(axis=1), lat[tri].mean(axis=1)
    return lon, lat, levels


def fesom2_flow(path, mesh: Path, times, u: Value, v: Value, w: Optional[Value] = None, *,
                layout: str = "node") -> Path:
    """The ocean of the run at ``times`` (s): 2-D (``w`` None) ``u``, ``v`` on ``(time,
    nod2)`` (``layout='elem'``: ``(time, elem)``); 3-D ``unod``, ``vnod`` (the same value on
    every layer), ``w`` on every interface (positive up) and ``ssh`` = 0."""
    lon, lat, levels = mesh_points(mesh, layout)
    space = "nod2" if layout == "node" else "elem"
    n_t = len(times)
    if w is None:
        data = {nm: (("time", space), np.stack([_values(f, t, lon, lat) for t in times]))
                for nm, f in (("u", u), ("v", v))}
    else:
        nlev = levels.size
        lay = lambda f: np.stack([np.repeat(_values(f, t, lon, lat)[None, :], nlev - 1, axis=0)
                                  for t in times])
        if layout != "node":
            raise ValueError("3-D flows are written on the nodes")
        wv = np.stack([np.repeat(_values(w, t, lon, lat)[None, :], nlev, axis=0) for t in times])
        data = {"unod": (("time", "nz1", space), lay(u)), "vnod": (("time", "nz1", space), lay(v)),
                "w": (("time", "nz", space), wv),
                "ssh": (("time", space), np.zeros((n_t, lon.size)))}
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    xr.Dataset(data, coords=_time(times)).to_netcdf(p)
    return p


# ---------------------------------------------------------------------------
# streams
# ---------------------------------------------------------------------------

def _latlon_file(path, times, fields: Mapping[str, Value], units: Mapping[str, str], *, lon,
                 lat, masks: Optional[Mapping[str, Any]] = None) -> Path:
    lat = np.asarray(lat, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)
    LA, LO = np.meshgrid(lat, lon, indexing="ij")
    data = {}
    for nm, f in fields.items():
        rec = np.stack([_values(f, t, LO, LA) for t in times])
        m = (masks or {}).get(nm)
        if m is not None:
            for k, t in enumerate(times):
                rec[k][_mask(m, t, LO, LA)] = np.nan
        data[nm] = (("time", "lat", "lon"), rec, {"units": units[nm]})
    ds = xr.Dataset(data, coords={**_time(times),
                                  "lat": ("lat", lat, {"units": "degrees_north",
                                                       "standard_name": "latitude"}),
                                  "lon": ("lon", lon, {"units": "degrees_east",
                                                       "standard_name": "longitude"})})
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.unlink(missing_ok=True)       # a run before may still hold the old file open: HDF5 refuses to write over it
    ds.to_netcdf(p)
    return p


def _mask(m, t, lon, lat) -> np.ndarray:
    """A box ``(lon_min, lon_max, lat_min, lat_max)`` (grid points inside, bounds included)
    or a callable ``m(t, lon, lat)`` -> bool."""
    if callable(m):
        return np.asarray(m(t, lon, lat), dtype=bool)
    x0, x1, y0, y1 = m
    return (lon >= x0) & (lon <= x1) & (lat >= y0) & (lat <= y1)


def wind_file(path, times, u10: Value, v10: Value, *, lon, lat, units: str = "m s**-1",
              nan_box=None) -> Path:
    """A ``cf_latlon`` file of ``u10``, ``v10`` on the grid ``lon`` x ``lat`` (1-D, degrees)
    at ``times``; ``nan_box`` (a box or a callable, see :func:`_mask`) NaN in both."""
    masks = None if nan_box is None else {"u10": nan_box, "v10": nan_box}
    return _latlon_file(path, times, {"u10": u10, "v10": v10}, {"u10": units, "v10": units},
                        lon=lon, lat=lat, masks=masks)


def wave_file(path, times, ust0: Value, vst0: Value, hs: Optional[Value] = None,
              period: Optional[Value] = None, *, period_name: str = "tm01", lon, lat,
              masks: Optional[Mapping[str, Any]] = None) -> Path:
    """A ``cf_latlon`` file of the surface Stokes vector ``ust0``, ``vst0`` (m s-1) and, when
    given, ``hs`` (m) and the period ``<period_name>`` (s); ``masks`` ``{variable: box or
    callable}`` NaN in that variable."""
    fields: Dict[str, Value] = {"ust0": ust0, "vst0": vst0}
    units = {"ust0": "m s-1", "vst0": "m s-1", "hs": "m", period_name: "s"}
    if hs is not None:
        fields["hs"] = hs
    if period is not None:
        fields[period_name] = period
    return _latlon_file(path, times, fields, units, lon=lon, lat=lat, masks=masks)


def stream(path, roles: Mapping[str, Any], *, reader: str = "cf_latlon",
           time_averaging: str = "instant") -> dict:
    """A ``data.aux_streams`` entry: ``roles`` ``{role: variable}`` (or the mapping form
    ``{role: {name: ..., units: ...}}``)."""
    return {"reader": reader, "path": str(path), "variables": dict(roles),
            "time_averaging": time_averaging}


WIND_ROLES = {"u10": "u10", "v10": "v10"}
WAVE_ROLES = {"ust0": "ust0", "vst0": "vst0", "hs": "hs", "tm01": "tm01"}


# ---------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------

def seeds_file(path, rows: Sequence[Sequence[float]]) -> Path:
    """A seed file of ``rows``, every number written with ``repr`` (exact)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(" ".join(repr(float(x)) for x in r) + "\n" for r in rows))
    return p


def config(tmp_path, mesh: Path, data: Path, *, modules: Optional[Mapping[str, Any]],
           streams: Optional[Mapping[str, Any]], integrator: str = "rk4", dt: float = 600.0,
           n_steps: int, seeds, three_d: bool = False, start: int = 0,
           rotation: Optional[str] = None, uv_interp: str = "barycentric",
           numerics: Optional[Mapping[str, Any]] = None, output: str = "out.nc",
           **mode) -> Path:
    """The YAML ``<tmp_path>/config.yaml`` of a FESOM2 run (node velocities, barycentric):
    ``n_steps`` steps of ``dt`` from record ``start``, ``seeds`` rows (written to
    ``seeds.dat``) or a seed file, ``modules`` and ``streams`` (``data.aux_streams``) as
    given (None: no section), ``rotation`` the ``mesh.rotation``; ``mode`` keys update the
    mode section (``time_dir``, ``track_failure_reason``, ...)."""
    import yaml
    tmp = Path(tmp_path)
    tmp.mkdir(parents=True, exist_ok=True)
    seed = Path(seeds) if isinstance(seeds, (str, Path)) else seeds_file(tmp / "seeds.dat", seeds)
    if three_d:
        md = {"Fdrift2D": False, "Fdrift3D": True, "var_u": "unod", "var_v": "vnod",
              "var_w": "w", "var_eta": "ssh"}
    else:
        md = {"Fdrift2D": True, "Fdrift3D": False, "var_u": "u", "var_v": "v"}
    md["time_dir"] = 1.0
    md.update(mode)
    num = {"integrator": integrator, "dt": float(dt), "uv_interp": uv_interp,
           "temporal_interp": True, "output_freq": 1}
    if three_d:
        num["w_interp"] = "barycentric"
    num.update(dict(numerics or {}))
    msh: Dict[str, Any] = {"type": "fesom2", "meshpath": str(mesh)}
    if rotation is not None:
        msh["rotation"] = rotation
    dat: Dict[str, Any] = {"ncinput": str(data), "inicloud": str(seed),
                           "output_path": str(tmp / output), "time_averaging": "instant"}
    if streams:
        dat["aux_streams"] = dict(streams)
    doc: Dict[str, Any] = {"mode": md, "numerics": num, "mesh": msh, "data": dat,
                           "time": {"start_time_idx": int(start), "n_steps": int(n_steps)}}
    if modules is not None:
        doc["modules"] = dict(modules)
    path = tmp / "config.yaml"
    path.write_text(yaml.safe_dump(_plain(doc), sort_keys=False))
    return path


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    return value


def run(cfg: Path) -> Dict[str, Path]:
    """Run ``cfg`` uncut in resume mode (``kelp run --resume``); ``traj`` and ``restart``
    of its folder."""
    import warnings
    from contextlib import redirect_stdout
    import io
    from tests import _resume_helpers as rh
    with redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rh.uncut(cfg)
    traj_path, _stats, restart = rh._discover_outputs(Path(cfg).parent)
    return {"traj": traj_path, "restart": restart}


def traj(path: Path) -> Dict[str, np.ndarray]:
    """Every variable of a trajectory store (NetCDF, times not decoded)."""
    with xr.open_dataset(str(path), decode_times=False) as ds:
        return {k: np.asarray(ds[k].values) for k in ds.variables}


def attrs(path: Path) -> Dict[str, Any]:
    """The global attributes of a trajectory store."""
    with xr.open_dataset(str(path), decode_times=False) as ds:
        return dict(ds.attrs)


def ends(t: Mapping[str, np.ndarray]):
    """``(lon, lat)`` of every particle at the last record."""
    return t["lon"][:, -1], t["lat"][:, -1]


# ---------------------------------------------------------------------------
# the test's own integration
# ---------------------------------------------------------------------------

def _gd(lat_deg: float) -> float:
    return math.log(math.tan(math.pi / 4.0 + 0.5 * math.radians(lat_deg)))


def rk4_exact(lon: float, lat: float, u: float, v: float, T: float):
    """The exact end after ``T`` s of ``dlat/dt = v/M``, ``dlon/dt = u/(M·cos lat)`` for a
    constant velocity ``(u, v)`` (m/s), the curve RK4 follows to its truncation error:
    ``lat1 = lat + v·T/M``, ``lon1 = lon + (u/v)·(180/π)·[ln tan(π/4 + lat/2)]`` from
    ``lat`` to ``lat1`` (``lon + u·T/(M·cos lat)`` for ``v = 0``)."""
    lat1 = lat + v * T / M
    if v == 0.0:
        return lon + u * T / (M * math.cos(math.radians(lat))), lat1
    return lon + (u / v) * (_gd(lat1) - _gd(lat)) / math.radians(1.0), lat1


def rk4_geo(lon, lat, velocity: Callable, dt: float, n: int, t0: float = 0.0,
            time_dir: float = 1.0):
    """``n`` RK4 steps of ``d(lon, lat)/dt = (u / max(cos(lat)·M, 1), v / M)`` in degrees
    (the run's metric) from ``t0``; ``velocity(t, lon, lat)`` returns the physical ``(u,
    v)`` in m/s; ``time_dir = -1`` integrates backward in time."""
    lon = np.asarray(lon, dtype=np.float64).copy()
    lat = np.asarray(lat, dtype=np.float64).copy()

    def deriv(t, lo, la):
        u, v = velocity(t, lo, la)
        z0 = np.maximum(np.cos(la * math.pi / 180.0) * M, 1.0)
        return time_dir * u / z0, time_dir * v / M

    t = t0
    for _ in range(n):
        h = time_dir * 0.5 * dt
        a1, b1 = deriv(t, lon, lat)
        a2, b2 = deriv(t + h, lon + 0.5 * dt * a1, lat + 0.5 * dt * b1)
        a3, b3 = deriv(t + h, lon + 0.5 * dt * a2, lat + 0.5 * dt * b2)
        a4, b4 = deriv(t + 2 * h, lon + dt * a3, lat + dt * b3)
        lon = lon + dt * (a1 + 2.0 * a2 + 2.0 * a3 + a4) / 6.0
        lat = lat + dt * (b1 + 2.0 * b2 + 2.0 * b3 + b4) / 6.0
        t = t + 2 * h
    return lon, lat


def chord_m(lon1, lat1, lon2, lat2, radius: float = 6371000.0):
    """Chord distance (m) between points on a sphere of ``radius``."""
    def xyz(lo, la):
        lo = np.deg2rad(np.asarray(lo, dtype=np.float64))
        la = np.deg2rad(np.asarray(la, dtype=np.float64))
        return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)
    return radius * np.linalg.norm(xyz(lon1, lat1) - xyz(lon2, lat2), axis=-1)


def local_m(lon0, lat0, lon1, lat1):
    """East and north displacement (m) between two points with the run's metric at the
    mean latitude."""
    lat_m = np.deg2rad(0.5 * (np.asarray(lat0) + np.asarray(lat1)))
    return ((np.asarray(lon1) - lon0) * M * np.cos(lat_m), (np.asarray(lat1) - lat0) * M)
