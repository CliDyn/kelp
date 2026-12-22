"""Synthetic cases for the in-run statistics tests (no external data).

* :func:`case_2d` — a flat triangle mesh from 3 to 7 degrees E and N at 0.5
  degrees (the layout of ``tests/test_beaching.py::_grid_mesh``), FESOM2
  element u/v, hourly records;
* :func:`case_3d` — the 3-D node case of the golden runs
  (``tests/_gen_golden_3d.py::_run_mesh`` and ``_fesom2_node_ds``, whose
  defaults are left as they are: the golden files depend on them);
* the keywords ``scalars`` and ``node_velocity`` of the case builders add
  the scalars ``thetao`` and ``so`` on the nodes, and replace u/v by node
  velocities ``unod`` / ``vnod``, all linear in longitude, latitude, depth
  and time (:data:`LINEAR`, :func:`linear_value`); with their defaults every
  case is what it was;
* :func:`case_2d_config` — the 2-D case on disk, as an ``AppConfig`` for
  ``run_tracking``;
* :func:`case_2d_yaml` — the same case written as a YAML configuration (for
  the leg driver of the campaign templates);
* :func:`run` — one ``run_single_realization`` call (temporal
  interpolation), with an optional statistics set and trajectory file;
* :func:`stats_for` — a statistics set for a case;
* :func:`hand_set` / :func:`hand_step` — a set begun by hand on the 2-D
  case and driven step by step with a resting state whose statuses each
  step sets.

Nothing here imports ``kelp.statistics`` at import time, so the module also
runs on a source without it (the dormant baseline generator uses it there).
"""
from __future__ import annotations

import dataclasses
import datetime as _dt
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

#: First record of the cases with a calendar axis (``360_day``: :data:`T0_360_DAY`).
T0 = "2001-01-31T00:00"
#: First record on the ``360_day`` calendar, which has no 31st.
T0_360_DAY = "2001-01-30T00:00"
#: Record spacing of every case (seconds).
FILE_DT = 3600.0
#: Node coordinates of the 2-D mesh along each axis: 3, 3.5, ..., 7 degrees.
GRID_AXIS = 3.0 + 0.5 * np.arange(9, dtype=np.float64)

#: The linear fields of the cases with ``scalars=True`` / ``node_velocity=True``:
#: ``(a0, a_lon, a_lat, a_z, a_t)`` of ``a0 + a_lon (lon - 5) + a_lat (lat - 5)
#: + a_z z + a_t t``, with ``lon``, ``lat`` in degrees, ``z`` the depth (m,
#: positive down; 0 in 2-D, the mid-layer depth in 3-D) and ``t`` the seconds
#: since the first record.
LINEAR: Dict[str, tuple] = {
    "thetao": (10.0, 0.0, 0.5, -0.01, 2e-5),
    "so": (35.0, 0.1, 0.0, 0.0, 1e-5),
    "unod": (0.3, 0.02, 0.01, -1e-4, 1e-6),
    "vnod": (0.05, 0.01, -0.02, 5e-5, 5e-7),
}
#: The ``units`` attribute of each scalar of :data:`LINEAR`.
SCALAR_UNITS = {"thetao": "degC", "so": "psu"}


def linear_value(name: str, lon, lat, z, t) -> np.ndarray:
    """The field ``name`` of :data:`LINEAR` at ``(lon, lat, z, t)`` (broadcast)."""
    a0, a_lon, a_lat, a_z, a_t = LINEAR[name]
    lon, lat, z, t = (np.asarray(x, dtype=np.float64) for x in (lon, lat, z, t))
    return a0 + a_lon * (lon - 5.0) + a_lat * (lat - 5.0) + a_z * z + a_t * t


def _linear_vars(names, lon, lat, times, depth=None, dim: str = "nz1") -> Dict[str, Any]:
    """``{name: (dims, values[, attrs])}`` of the :data:`LINEAR` fields ``names`` on
    the nodes ``(lon, lat)`` at the record times ``times`` (seconds since the first
    record): ``(time, nod2)``, or ``(time, <dim>, nod2)`` at the depths ``depth``."""
    t = np.asarray(times, dtype=np.float64)
    out: Dict[str, Any] = {}
    for name in names:
        if depth is None:
            dims = ("time", "nod2")
            vals = linear_value(name, lon[None, :], lat[None, :], 0.0, t[:, None])
        else:
            dims = ("time", dim, "nod2")
            vals = linear_value(name, lon[None, None, :], lat[None, None, :],
                                np.asarray(depth, dtype=np.float64)[None, :, None],
                                t[:, None, None])
        units = SCALAR_UNITS.get(name)
        out[name] = (dims, vals) if units is None else (dims, vals, {"units": units})
    return out


@dataclass
class Case:
    """A synthetic dataset on its mesh, ready for ``run_single_realization``."""
    mesh: object
    ds: object
    reader: object
    mode: object
    file_times: np.ndarray
    file_dt: float


def _time_coord(n_time: int, calendar: Optional[str], t0: Optional[str]) -> np.ndarray:
    """Hourly stamps: seconds without epoch (``calendar`` None), datetime64
    from ``t0`` (``"proleptic_gregorian"``) or cftime stamps of the calendar.
    ``t0`` None: :data:`T0`, or :data:`T0_360_DAY` on the ``360_day`` calendar."""
    if t0 is None:
        t0 = T0_360_DAY if calendar == "360_day" else T0
    hours = np.arange(n_time, dtype=np.int64)
    if calendar is None:
        return hours.astype(np.float64) * FILE_DT
    if calendar == "proleptic_gregorian":
        return np.datetime64(t0, "s") + (hours * int(FILE_DT)).astype("timedelta64[s]")
    import cftime
    date, _, hm = t0.partition("T")
    y, mo, d = (int(x) for x in date.split("-"))
    h, mi = (int(x) for x in (hm or "00:00").split(":")[:2])
    start = cftime.datetime(y, mo, d, h, mi, calendar=calendar)
    return np.array([start + _dt.timedelta(seconds=int(k) * int(FILE_DT)) for k in hours],
                    dtype=object)


def _grid_triangles(nx: int, ny: int) -> np.ndarray:
    """0-based triangles of ``tests/test_beaching.py::_grid_mesh`` (two per cell)."""
    elems = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            n0 = j * nx + i
            n1, n2 = n0 + 1, n0 + nx
            elems.append([n0, n1, n2])
            elems.append([n1, n2 + 1, n2])
    return np.array(elems, dtype=np.int32)


def case_2d(*, n_time: int = 8, u: float = 0.3, v: float = 0.0,
            calendar: Optional[str] = None, t0: Optional[str] = None,
            scalars: bool = False, node_velocity: bool = False) -> Case:
    """The flat 2-D case: constant element ``u``/``v`` (m/s), zero ``ssh``.

    Parameters
    ----------
    n_time : int
        Number of hourly records.
    u, v : float
        Velocity on every element and record.
    calendar : str, optional
        ``None``: a numeric time axis in seconds without epoch;
        ``"proleptic_gregorian"``: datetime64 stamps from ``t0``;
        ``"noleap"`` / ``"360_day"`` (any cftime calendar): cftime stamps.
    t0 : str, optional
        First stamp of a calendar axis (default :data:`T0`; ``360_day``:
        :data:`T0_360_DAY`).
    scalars : bool
        Add ``thetao`` and ``so`` on the nodes (:data:`LINEAR`, depth 0).
    node_velocity : bool
        Node velocities ``unod`` / ``vnod`` of :data:`LINEAR` (depth 0) in place
        of the element ``u`` / ``v`` (``u``, ``v`` are then not used); the mode
        names them, and a run needs ``numerics.uv_interp: barycentric``.
    """
    import xarray as xr
    from kelp.core.config import ModeConfig
    from kelp.readers import get_reader
    from tests.test_beaching import _grid_mesh

    mesh = _grid_mesh(GRID_AXIS, GRID_AXIS)
    ne, nn = mesh.n_elements, mesh.n_nodes
    times = np.arange(n_time, dtype=np.float64) * FILE_DT
    lon, lat = np.asarray(mesh.nodes_lon), np.asarray(mesh.nodes_lat)
    if node_velocity:
        dvars: Dict[str, Any] = _linear_vars(("unod", "vnod"), lon, lat, times)
        mode = ModeConfig(Fdrift2D=True, Fdrift3D=False, var_u="unod", var_v="vnod")
    else:
        dvars = {"u": (("time", "elem"), np.full((n_time, ne), float(u))),
                 "v": (("time", "elem"), np.full((n_time, ne), float(v)))}
        mode = ModeConfig(Fdrift2D=True, Fdrift3D=False)
    dvars["ssh"] = (("time", "nod2"), np.zeros((n_time, nn)))
    if scalars:
        dvars.update(_linear_vars(("thetao", "so"), lon, lat, times))
    ds = xr.Dataset(dvars, coords={"time": _time_coord(n_time, calendar, t0)})
    return Case(mesh=mesh, ds=ds, reader=get_reader("fesom2"), mode=mode,
                file_times=times, file_dt=FILE_DT)


def case_3d(*, n_time: int = 8, eta=None, calendar: Optional[str] = None,
            depth=None, scalars: bool = False, node_velocity: bool = False) -> Case:
    """The 3-D FESOM2 node case of the golden runs.

    Parameters
    ----------
    n_time : int
        Number of hourly records.
    eta : array_like, optional
        ``ssh`` per record (default zeros).
    calendar : str, optional
        As in :func:`case_2d` (stamps from :data:`T0`; ``360_day``:
        :data:`T0_360_DAY`).
    depth : callable, optional
        ``depth(lon, lat)`` of the nodes (default 100 m everywhere).
    scalars : bool
        Add ``thetao`` and ``so`` on the nodes and mid-layers ``(time, nz1,
        nod2)``, :data:`LINEAR` at the mid-layer depths.
    node_velocity : bool
        ``unod`` / ``vnod`` of :data:`LINEAR` at the mid-layer depths in place
        of the golden ones (``w`` and ``ssh`` as they are).
    """
    from kelp.core.config import ModeConfig
    from kelp.readers import get_reader
    from tests._gen_golden_3d import RUN_FILE_DT, _fesom2_node_ds, _run_mesh

    if depth is None:
        def depth(lon, lat):
            return np.full(np.shape(lon), 100.0)
    mesh = _run_mesh(depth)
    eta = np.zeros(n_time) if eta is None else np.asarray(eta, dtype=np.float64)
    ds = _fesom2_node_ds(mesh, n_time, eta)
    if scalars or node_velocity:
        sig = np.asarray(mesh.sigma, dtype=np.float64)
        mid = 0.5 * (sig[:-1] + sig[1:])
        times = np.arange(n_time, dtype=np.float64) * float(RUN_FILE_DT)
        lon, lat = np.asarray(mesh.nodes_lon), np.asarray(mesh.nodes_lat)
        names = (("unod", "vnod") if node_velocity else ()) + (("thetao", "so") if scalars else ())
        for name, var in _linear_vars(names, lon, lat, times, depth=mid).items():
            ds[name] = var
    if calendar is not None:
        ds = ds.assign_coords(time=_time_coord(n_time, calendar, None))
    mode = ModeConfig(Fdrift2D=False, Fdrift3D=True, var_u="unod", var_v="vnod",
                      var_w="w", var_eta="ssh")
    return Case(mesh=mesh, ds=ds, reader=get_reader("fesom2"), mode=mode,
                file_times=np.arange(n_time, dtype=np.float64) * RUN_FILE_DT,
                file_dt=float(RUN_FILE_DT))


def _seed_rows(n: int) -> str:
    """``n`` seed lines spread over the inner part of the 2-D mesh."""
    rows = []
    for i in range(n):
        lon = 3.5 + 3.0 * ((i * 0.6180339887498949) % 1.0)
        lat = 3.5 + 3.0 * ((i * 0.7548776662466927 + 0.5) % 1.0)
        rows.append(f"{lon:.6f} {lat:.6f}\n")
    return "".join(rows)


def case_2d_config(tmp_path, *, ext: str = ".nc", n_particles: int = 6, n_steps: int = 8,
                   statistics: Optional[dict] = None, n_time: Optional[int] = None,
                   scalars: bool = False, node_velocity: bool = False, **overrides: Any):
    """The 2-D case on disk, as an ``AppConfig`` for ``run_tracking``.

    A FESOM2 mesh diagnostic (``tests/_fesom2_synth.write_meshdiag``, UGRID,
    the triangles of :func:`case_2d`), a data file with ``u = 0.3`` m/s east,
    ``v = 0`` and ``ssh = 0`` on hourly records stamped from 2001-01-31T00:00
    (proleptic Gregorian), enough records for every realization, a seed file
    of ``n_particles`` rows and ``data.output_path = tmp_path / ("out" +
    ext)``; ``numerics``: ``dt = 3600``, ``rk2``, ``temporal_interp``.

    Parameters
    ----------
    tmp_path : path-like
        Directory of the files (created when missing).
    ext : str
        ``".nc"`` or ``".zarr"``: the trajectory format.
    n_particles, n_steps : int
    statistics : dict, optional
        A ``statistics:`` section; ``None`` builds the ``AppConfig`` without
        the ``statistics`` keyword (so the helper also runs on a source
        without it).
    n_time : int, optional
        Number of hourly records of the data file (default: ``n_steps + 2``
        plus the records the later realizations start after).
    scalars : bool
        The data file also holds ``thetao`` and ``so`` on the nodes
        (:data:`LINEAR`, depth 0, ``t`` from the first record).
    node_velocity : bool
        The data file holds ``unod`` / ``vnod`` of :data:`LINEAR` (depth 0)
        in place of ``u`` / ``v``; ``mode.var_u`` / ``var_v`` name them and
        ``numerics.uv_interp`` is ``barycentric`` (an override may set it).
    **overrides
        Fields of ``mode``, ``numerics``, ``mesh``, ``data`` or ``time`` by
        name (e.g. ``num_runs=2, run_interval=2``); a name must belong to
        exactly one section.
    """
    import xarray as xr
    from kelp.core.config import (AppConfig, DataConfig, MeshConfig, ModeConfig,
                                  NumericsConfig, TimeConfig)
    from tests._fesom2_synth import write_meshdiag

    tmp = Path(tmp_path)
    tmp.mkdir(parents=True, exist_ok=True)
    nx = GRID_AXIS.size
    gx, gy = np.meshgrid(GRID_AXIS, GRID_AXIS)
    tri = _grid_triangles(nx, nx)
    mesh_path = write_meshdiag(tmp / "fesom.mesh.diag.nc", "ugrid",
                               geometry=(gx.ravel(), gy.ravel(), tri + 1))
    num_runs = int(overrides.get("num_runs", 1))
    run_interval = int(overrides.get("run_interval", 0))
    if n_time is None:
        n_time = int(n_steps) + 2 + max(num_runs - 1, 0) * run_interval
    n_time = int(n_time)
    ne, nn = tri.shape[0], nx * nx
    times = np.arange(n_time, dtype=np.float64) * FILE_DT
    if node_velocity:
        dvars: Dict[str, Any] = _linear_vars(("unod", "vnod"), gx.ravel(), gy.ravel(), times)
    else:
        dvars = {"u": (("time", "elem"), np.full((n_time, ne), 0.3)),
                 "v": (("time", "elem"), np.zeros((n_time, ne)))}
    dvars["ssh"] = (("time", "nod2"), np.zeros((n_time, nn)))
    if scalars:
        dvars.update(_linear_vars(("thetao", "so"), gx.ravel(), gy.ravel(), times))
    data = xr.Dataset(
        dvars,
        coords={"time": ("time", times,
                         {"units": "seconds since 2001-01-31 00:00:00",
                          "calendar": "proleptic_gregorian"})})
    nc = tmp / "vel.nc"
    data.to_netcdf(nc)
    seeds = tmp / "seeds.dat"
    seeds.write_text(_seed_rows(int(n_particles)))

    mode = (ModeConfig(Fdrift2D=True, Fdrift3D=False, var_u="unod", var_v="vnod")
            if node_velocity else ModeConfig(Fdrift2D=True, Fdrift3D=False))
    numerics = (NumericsConfig(dt=3600.0, integrator="rk2", temporal_interp=True,
                               uv_interp="barycentric")
                if node_velocity else
                NumericsConfig(dt=3600.0, integrator="rk2", temporal_interp=True))
    sections: Dict[str, Any] = {
        "mode": mode,
        "numerics": numerics,
        "mesh": MeshConfig(type="fesom2", meshpath=str(mesh_path)),
        "data": DataConfig(ncinput=str(nc), inicloud=str(seeds),
                           output_path=str(tmp / f"out{ext}"), time_averaging="instant"),
        "time": TimeConfig(start_time_idx=0, n_steps=int(n_steps)),
    }
    by_section: Dict[str, Dict[str, Any]] = {}
    for key, value in overrides.items():
        owners = [name for name, obj in sections.items()
                  if key in {f.name for f in dataclasses.fields(obj)}]
        if len(owners) != 1:
            raise TypeError(f"case_2d_config: override {key!r} matches the sections "
                            f"{owners}; valid: a field of exactly one of {sorted(sections)}")
        by_section.setdefault(owners[0], {})[key] = value
    for name, kw in by_section.items():
        sections[name] = dataclasses.replace(sections[name], **kw)
    if statistics is not None:
        from kelp.statistics.config import parse_statistics
        sections["statistics"] = parse_statistics(statistics, tmp)
    return AppConfig(**sections)


def _yaml_value(value: Any) -> Any:
    """A configuration value as plain YAML data."""
    if dataclasses.is_dataclass(value):
        return _yaml_value(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {k: _yaml_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_yaml_value(v) for v in value]
    return value


def case_2d_yaml(tmp_path, *, name: str = "config.yaml", statistics: Optional[dict] = None,
                 scalars: bool = False, node_velocity: bool = False, **kw: Any) -> Path:
    """:func:`case_2d_config` written as a YAML file the leg driver can load.

    The files of :func:`case_2d_config` are written to ``tmp_path``; the YAML
    file holds every field of the five run sections that differs from its
    default, with ``time.start_date`` set to the first record (:data:`T0`,
    in place of ``start_time_idx``), an explicit ``numerics.dt``, forward
    tracking (``mode.time_dir: 1.0``), ``time.on_exhausted: stop`` and the
    ``statistics`` section as given (its paths relative to ``tmp_path``).

    Parameters
    ----------
    tmp_path : path-like
        Directory of the files and of the YAML file.
    name : str
        File name of the YAML file.
    statistics : dict, optional
        A raw ``statistics:`` section (parsed once by
        :func:`case_2d_config`, so a wrong section fails here).
    scalars, node_velocity : bool
        As in :func:`case_2d_config`.
    **kw
        Keywords of :func:`case_2d_config` (``n_steps``, ``n_particles``,
        ``n_time``, section fields by name, ...).

    Returns
    -------
    pathlib.Path
        The YAML file.
    """
    import yaml

    tmp = Path(tmp_path)
    cfg = case_2d_config(tmp, statistics=statistics, scalars=scalars,
                         node_velocity=node_velocity, **kw)
    doc: Dict[str, Dict[str, Any]] = {}
    for section in ("mode", "numerics", "mesh", "data", "time"):
        obj = getattr(cfg, section)
        default = type(obj)()
        doc[section] = {f.name: _yaml_value(getattr(obj, f.name))
                        for f in dataclasses.fields(obj)
                        if getattr(obj, f.name) != getattr(default, f.name)}
    doc["time"].pop("start_time_idx", None)
    if doc["time"].get("release_dates") is not None:
        doc["time"].pop("n_pulses", None)
    doc["time"]["start_date"] = T0
    doc["time"]["on_exhausted"] = "stop"
    doc["mode"]["time_dir"] = 1.0
    doc["numerics"]["dt"] = float(cfg.numerics.dt)
    if statistics is not None:
        doc["statistics"] = _yaml_value(statistics)
    path = tmp / name
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(doc, fh, sort_keys=False)
    return path


def run(case: Case, init_state, numerics, *, n_steps: int, direction: int = 1, stats=None,
        path=None, start_step_i: int = 0, checkpoint_freq: int = 0, restart_path=None,
        particle_offset: int = 0, sim_time_start: Optional[float] = None, wet_streak=None,
        preflight: bool = True, verbose: bool = False, realization_id: int = 0,
        max_age_steps: Optional[int] = None, modules=None, sample_vars=None) -> dict:
    """One ``run_single_realization`` call with ``temporal_interp=True``.

    The run starts at record 0 (forward) or at the last record (backward),
    or at ``sim_time_start``.  With ``stats`` and ``preflight`` it first
    calls ``stats.preflight`` with the same arguments.  With ``path`` the
    records go to a trajectory file (NetCDF or Zarr by its suffix).
    ``restart_path`` (the standalone statistics restart of the checkpoints) is
    passed on only when given, ``realization_id`` to the preflight and the run,
    ``max_age_steps`` (the resolved maximum particle age in steps) to the run
    only when given, and so are ``modules`` (a ``ResolvedModules``, e.g.
    ``tests._module_probe.outcomes_resolved(...)``) and ``sample_vars`` (the
    scalars sampled at the records, e.g. ``["thetao"]`` on a case with
    ``scalars=True``).

    Returns
    -------
    dict
        ``{"record": TrajectoryRecord, "path": path}``.
    """
    from kelp.tracking import run_single_realization

    mode = dataclasses.replace(case.mode, time_dir=float(direction))
    n_time = int(case.ds.sizes["time"])
    start_time_idx = 0 if direction > 0 else n_time - 1
    kw: Dict[str, Any] = dict(
        start_time_idx=start_time_idx, n_steps=n_steps, n_time_total=n_time,
        verbose=verbose, checkpoint_freq=checkpoint_freq, temporal_interp=True,
        file_times=case.file_times, file_dt=case.file_dt, sim_time_start=sim_time_start,
        start_step_i=start_step_i, start_wet_streak=wet_streak,
        particle_offset=particle_offset, realization_id=realization_id)
    if restart_path is not None:
        kw["restart_path"] = restart_path
    if max_age_steps is not None:
        kw["max_age_steps"] = int(max_age_steps)
    if modules is not None:
        kw["modules"] = modules
    if sample_vars is not None:
        kw["sample_vars"] = list(sample_vars)
    if stats is not None:
        kw["stats"] = stats
        if preflight:
            stats.preflight(
                state=init_state, mesh=case.mesh, mode=mode, numerics=numerics, ds=case.ds,
                sim_time_start=sim_time_start, start_time_idx=start_time_idx,
                file_times=case.file_times, n_time_total=n_time, on_exhausted="stop",
                temporal_interp=True, dt=float(numerics.dt), direction=int(direction),
                start_step_i=start_step_i, n_steps=n_steps,
                particle_offset=particle_offset, realization_id=realization_id)
    writer = None
    if path is not None:
        from kelp.writers import TrajectoryWriter
        writer = TrajectoryWriter(str(path), init_state.n_particles)
        writer.open()
    try:
        record = run_single_realization(case.mesh, case.ds, case.reader, init_state, mode,
                                        numerics, writer=writer, **kw)
    finally:
        if writer is not None:
            writer.close()
    return {"record": record, "path": path}


def stats_for(section, case: Case, tmp_path, *, n_particles: int, planned_steps: int,
              numerics, **kw: Any):
    """A statistics set for ``case``.

    ``section`` is a ``statistics:`` section (parsed with ``tmp_path`` as the
    config directory) or an already parsed ``StatisticsConfig``; the
    ``AppConfig`` around it has the case's ``mode`` and the given
    ``numerics`` (and any ``data`` or ``time`` section given as ``data=`` /
    ``time=``, e.g. a ``DataConfig(particle_offset=...)`` of a shard or a
    ``TimeConfig(max_age_days=...)``, and a ``modules`` section given as
    ``modules=``, e.g. ``{"outcomes": {"surface": "to_surfaced"}}``).  The
    other ``**kw`` go to ``build_statistics_set`` (``particle_offset``
    default 0).
    """
    from kelp.core.config import AppConfig, MeshConfig
    from kelp.statistics.collection import build_statistics_set
    from kelp.statistics.config import StatisticsConfig, parse_statistics

    parsed = (section if isinstance(section, StatisticsConfig)
              else parse_statistics(section, Path(tmp_path)))
    data = kw.pop("data", None)
    time = kw.pop("time", None)
    modules = kw.pop("modules", None)
    extra: Dict[str, Any] = {}
    if modules is not None:
        extra["modules"] = modules
    if data is not None:
        extra["data"] = data
    if time is not None:
        extra["time"] = time
    cfg = AppConfig(mode=case.mode, numerics=numerics, mesh=MeshConfig(type="fesom2"),
                    statistics=parsed, **extra)
    kw.setdefault("particle_offset", 0)
    return build_statistics_set(cfg, case.mesh, case.ds, n_particles=n_particles,
                                planned_steps=planned_steps, **kw)


def hand_set(tmp_path, section, lon, lat, release, *, n_steps: int = 10, direction: int = 1,
             dt: float = 3600.0, max_age_steps: Optional[int] = None, **kw: Any):
    """A statistics set begun by hand on :func:`case_2d` (four records).

    The state stands at ``(lon, lat)`` with the given release steps
    (``NOT_RELEASED`` where the release step is > 0, else ``ALIVE``);
    ``numerics``: ``dt``, Euler, temporal interpolation.  ``begin`` runs
    without a preflight (its plan is made there), at global step 0 with the
    record clock origin 0.0.  ``**kw`` goes to ``build_statistics_set``
    (through :func:`stats_for`).  With ``max_age_steps`` the configuration
    sets ``time.max_age_days = max_age_steps * dt / 86400`` (merged into a
    ``time=`` section of the caller) and ``begin`` gets ``max_age_steps``.  Drive the steps with :func:`hand_step`.

    Returns
    -------
    (StatisticsSet, ParticleState)
        The set and the initial state.
    """
    from kelp.core.config import NumericsConfig
    from kelp.core.particles import ParticleStatus, make_state

    case = case_2d(n_time=4)
    rs = np.asarray(release, dtype=np.int32)
    init = make_state(np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64))
    init = init.replace(release_step=rs, status=np.where(
        rs > 0, int(ParticleStatus.NOT_RELEASED), int(ParticleStatus.ALIVE)
    ).astype(init.status.dtype))
    numerics = NumericsConfig(dt=float(dt), integrator="euler", temporal_interp=True)
    begin_kw: Dict[str, Any] = {}
    if max_age_steps is not None:
        import dataclasses

        from kelp.core.config import TimeConfig
        days = int(max_age_steps) * float(dt) / 86400.0
        kw["time"] = (dataclasses.replace(kw["time"], max_age_days=days)
                      if kw.get("time") is not None else TimeConfig(max_age_days=days))
        begin_kw["max_age_steps"] = int(max_age_steps)
    stats = stats_for(section, case, tmp_path, n_particles=init.n_particles,
                      planned_steps=n_steps, numerics=numerics, **kw)
    stats.begin(mesh=case.mesh, state=init, mode=case.mode, numerics=numerics, t_g0=0.0,
                on_axis=True, epoch=None, dt=float(dt), direction=direction, start_step_i=0,
                n_steps=n_steps, particle_offset=0, realization_id=0, **begin_kw)
    return stats, init


def hand_step(stats, init, g: int, status) -> None:
    """``stats.update`` of global step ``g`` with the resting state of
    :func:`hand_set` at the given statuses (before and after the step)."""
    st = init.replace(status=np.asarray(status).astype(init.status.dtype))
    stats.update(st, st, g)
