"""A flat one-column synthetic case: configured 3-D runs where only the column step moves a particle.

The case is a UGRID FESOM2 mesh diagnostic (a 5 x 5 node grid around
(5, 5), one flat bed, any table of interfaces) and a data file of node
velocities on a CF time axis with ``unod = vnod = w = ssh = 0`` everywhere,
optionally with a field of ``A_z`` (``Av`` on the interfaces, the same
profile at every node and record) and with scalars (temperature, algae, ...)
given as a profile over depth or as one value per record.  Every particle then stays at its
horizontal position and sees the same column, so a depth distribution is
the result of the vertical column step alone (settling, the diffusion kick,
the outcomes at the surface and the bed).  Everything is written into the
folder a test gives (``tmp_path``).
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from tests._stats_synth import FILE_DT  # the record interval of the data file, s

#: the horizontal position of every seed: inside an element, away from its edges
SEED_LON, SEED_LAT = 5.05, 4.95


def column_mesh(z_levels: Sequence[float], depth: Optional[float] = None, *,
                center: Tuple[float, float] = (5.0, 5.0)):
    """The in-memory mesh of the case (``tests.test_3d_analytical._make_mesh``): a 5 x 5 node
    grid of +-1 degree around ``center`` (lon, lat; default (5, 5)), interfaces ``z_levels``
    (m, positive down), the bed at ``depth`` everywhere (default: the last interface)."""
    from tests.test_3d_analytical import _make_mesh
    levels = np.asarray(z_levels, dtype=np.float64)
    bed = float(levels[-1]) if depth is None else float(depth)
    return _make_mesh(float(center[0]), float(center[1]), span=1.0, nx=5, ny=5,
                      z_levels=list(levels), bottom_depth=bed)


def _az_profile(av, levels: np.ndarray) -> np.ndarray:
    if callable(av):
        return np.asarray(av(levels), dtype=np.float64)
    profile = np.broadcast_to(np.asarray(av, dtype=np.float64), levels.shape)
    return np.array(profile, dtype=np.float64)


def _record_series(name: str, values, n_time: int) -> np.ndarray:
    series = np.asarray(values, dtype=np.float64)
    if series.shape != (n_time,):
        raise ValueError(f"{name}: expected one value per record ({n_time}), got shape {series.shape}")
    return series


def _scalar_variable(name: str, values, units: Optional[str], n_time: int, n_nodes: int,
                     mids: Optional[np.ndarray]):
    """``(dims, array, attrs)`` of a scalar: on ``(time, nz1, nod2)`` with ``mids`` (the
    layer-mid depths, m), else on ``(time, nod2)``."""
    if mids is None:
        dims, shape = ("time", "nod2"), (n_time, n_nodes)
        source = _record_series(name, values, n_time)[:, None]
    else:
        dims, shape = ("time", "nz1", "nod2"), (n_time, mids.size, n_nodes)
        source = (np.asarray(values(mids), dtype=np.float64)[None, :, None] if callable(values)
                  else _record_series(name, values, n_time)[:, None, None])
    attrs = {} if units is None else {"units": str(units)}
    return dims, np.ascontiguousarray(np.broadcast_to(source, shape)), attrs


def column_files(workdir: Path, z_levels: Sequence[float], *, depth: Optional[float] = None,
                 n_time: int = 4, av: Union[None, float, Sequence[float],
                                            Callable[[np.ndarray], np.ndarray]] = None,
                 center: Tuple[float, float] = (5.0, 5.0), t0: Optional[str] = None,
                 calendar: str = "proleptic_gregorian", time_units: Optional[str] = None,
                 scalars: Optional[Mapping[str, Tuple[
                     Union[Callable[[np.ndarray], np.ndarray], Sequence[float]],
                     Optional[str]]]] = None,
                 record_dt: Optional[float] = None,
                 scalars_2d: Optional[Mapping[str, Tuple[Sequence[float], Optional[str]]]] = None
                 ) -> Tuple[Path, Path]:
    """Write the case into ``workdir``: ``(mesh path, data path)``.

    Parameters
    ----------
    z_levels : sequence of float
        The interfaces, m, positive down (the first need not be 0).
    depth : float, optional
        The bed of every node, m; default the last interface.
    n_time : int
        The number of records, :data:`FILE_DT` apart (see ``record_dt``).
    av : None, number, sequence or callable
        ``A_z`` at the interfaces (m² s⁻¹): one number, one value per
        interface, or a function of the interface depths; None writes no
        ``Av`` variable.
    center : (float, float)
        The centre (lon, lat) of the node grid, degrees.
    t0 : str, optional
        The epoch of the time axis, ``"YYYY-MM-DD hh:mm:ss"``: the axis is
        ``"seconds since <t0>"`` in ``calendar``.  Default: the hourly axis
        of ``tests._gen_golden_stores._cf_time`` (``proleptic_gregorian``).
    calendar : str
        The calendar of the axis with ``t0``.
    time_units : str, optional
        The ``units`` of a numeric axis without a calendar epoch (e.g.
        ``"seconds"``); wins over ``t0`` and ``calendar``.
    scalars : mapping, optional
        ``{name: (values, units)}``, written on ``(time, nz1, nod2)``.
        ``values`` is a function of the layer-mid depths (m; the profile is
        the same at every record and node) or a sequence of ``n_time``
        values, one per record (the same at every depth and node; ``nan``
        makes the whole record NaN).  ``units`` None writes no ``units``
        attribute.
    record_dt : float, optional
        The record spacing, s, in place of :data:`FILE_DT`; without ``t0``
        and ``time_units`` the axis is then
        ``"seconds since 2000-01-01 00:00:00"``.
    scalars_2d : mapping, optional
        ``{name: (one value per record, units)}``, written on
        ``(time, nod2)``: fields without a vertical dimension.
    """
    from types import SimpleNamespace

    import xarray as xr

    from kelp.readers import get_reader
    from tests._fesom2_synth import write_meshdiag
    from tests._gen_golden_stores import _cf_time

    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    levels = np.asarray(z_levels, dtype=np.float64)
    mesh = column_mesh(levels, depth, center=center)
    mesh_path = write_meshdiag(
        workdir / "fesom.mesh.diag.nc", "ugrid",
        geometry=(np.asarray(mesh.nodes_lon), np.asarray(mesh.nodes_lat),
                  np.asarray(mesh.elem_nodes) + 1),
        zbar=-levels, zbar_n_bottom=-np.asarray(mesh.depth, dtype=np.float64))
    k, n = levels.size, mesh.n_nodes
    zeros_mid = np.zeros((int(n_time), k - 1, n))
    zeros_ifc = np.zeros((int(n_time), k, n))
    ds = xr.Dataset({
        "unod": (("time", "nz1", "nod2"), zeros_mid),
        "vnod": (("time", "nz1", "nod2"), zeros_mid.copy()),
        "w": (("time", "nz", "nod2"), zeros_ifc),
        "ssh": (("time", "nod2"), np.zeros((int(n_time), n))),
    })
    if av is not None:
        profile = _az_profile(av, levels)
        ds["Av"] = (("time", "nz", "nod2"),
                    np.ascontiguousarray(np.broadcast_to(profile[None, :, None],
                                                         (int(n_time), k, n))))
    mids = 0.5 * (levels[:-1] + levels[1:])
    for mapping, at in ((scalars, mids), (scalars_2d, None)):
        for name, (values, units) in (mapping or {}).items():
            ds[name] = _scalar_variable(name, values, units, int(n_time), n, at)
    step = FILE_DT if record_dt is None else float(record_dt)
    if record_dt is not None and t0 is None:
        t0 = "2000-01-01 00:00:00"
    if time_units is not None:
        axis = ("time", np.arange(int(n_time), dtype=np.float64) * step,
                {"units": str(time_units)})
    elif t0 is not None:
        axis = ("time", np.arange(int(n_time), dtype=np.float64) * step,
                {"units": f"seconds since {t0}", "calendar": str(calendar)})
    else:
        axis = _cf_time(n_time)
    ds = ds.assign_coords(time=axis)
    data_path = workdir / "data.nc"
    ds.to_netcdf(data_path)
    loaded = get_reader("fesom2").load_mesh(
        SimpleNamespace(type="fesom2", meshpath=str(mesh_path)))
    np.testing.assert_array_equal(loaded.depth, mesh.depth)
    np.testing.assert_array_equal(loaded.sigma, levels)
    return mesh_path, data_path


def seed_rows(depths: Sequence[float], *, columns: Optional[Sequence[Sequence[float]]] = None,
              center: Tuple[float, float] = (5.0, 5.0)) -> list:
    """Seed rows at :data:`SEED_LON`, :data:`SEED_LAT` and each depth (m); with ``center``
    (the grid centre of :func:`column_mesh`) at the same offset from that centre.

    With ``columns`` (one sequence of values per extra column), each row
    carries the release time 0 s, the weight 1 and the cluster id 0 in
    columns 4-6, then the values of ``columns`` from column 7 on.
    """
    lon = SEED_LON + (float(center[0]) - 5.0)
    lat = SEED_LAT + (float(center[1]) - 5.0)
    rows = []
    for i, z in enumerate(depths):
        row = [lon, lat, float(z)]
        if columns is not None:
            row += [0.0, 1.0, 0.0] + [float(col[i]) for col in columns]
        rows.append(tuple(row))
    return rows


def column_config(workdir: Path, mesh: Path, data: Path, seeds, *, dt: float, n_steps: int,
                  modules=None, diffusion=None, integrator: str = "euler",
                  mode: Optional[dict] = None, numerics: Optional[dict] = None,
                  time_: Optional[dict] = None, statistics=None,
                  output: str = "out.nc") -> Path:
    """The YAML of a run of the case in ``workdir`` (``config.yaml``; the seeds in ``seeds.dat``
    unless ``seeds`` is a path); node velocities, time-interpolated, output every step."""
    from tests._gen_golden_stores import _ZMODE, _yaml3d
    num = {"dt": float(dt), "integrator": integrator, "uv_interp": "barycentric",
           "w_interp": "barycentric", "temporal_interp": True}
    if diffusion is not None:
        num["diffusion"] = diffusion
    num.update(numerics or {})
    return _yaml3d(Path(workdir), mesh={"type": "fesom2", "meshpath": str(mesh)}, data=data,
                   seeds=seeds, mode={**_ZMODE, **(mode or {})}, numerics=num,
                   time_={"start_time_idx": 0, "n_steps": int(n_steps), **(time_ or {})},
                   statistics=statistics, modules=modules, output=output)
