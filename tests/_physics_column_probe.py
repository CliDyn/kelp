"""A drifting particle with a draft, for tests of the time loop (not collected).

:class:`DraftProbe` (``draft_probe``, id 122) makes every particle an iceberg (``SURFACED``,
reason ``ICEBERG``) with the depth ``probe_depth`` of seed column 7.  Its settings:

- ``anomaly`` (default true): a ``velocity_add`` kernel adds the mean of the run's current over
  ``[0, probe_depth]`` minus the top layer; false: a kernel that adds nothing;
- ``sample`` (default none): the samples of the step start copied into properties:
  ``mean`` (the mean current), ``top`` (the current of the top layer), ``temp`` (of the variable
  ``temp``: the mean, the mean of ``max(c1 T + c2 T², 0)`` in °C, the value at ``probe_depth``
  and the value at the surface);
- ``ground`` (default false): a particle whose depth exceeds the bed plus the elevation is
  ``SETTLED``, reason ``GROUNDED``, and drifts again when it does not;
- ``offset`` (default 0): the constant subtracted from ``temp`` for the second mean.

The ``post_step`` kernel copies its inputs ``u_start``, ``v_start``, ``eta_nn`` into properties,
counts the steps with ``held`` in ``probe_held`` and adds ``g + 1`` to ``probe_last``, which is
reset at every step (``PropertySpec(reset=True)``).  Every step the leg's observer appends a copy
of ``probe_last`` and of the statuses to :data:`WATCHED`.

:func:`case` writes a FESOM2 box and its output into a folder and returns the YAML of a run.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence, Union

import numpy as np

from kelp.api import (BackwardPolicy, FieldRequirement, KernelSpec, Preflight, PropertySpec,
                      Resources, ops)

DAY, HOUR = 86400.0, 3600.0
#: the interfaces (m) of the box, and the current (m/s) and the temperature of its six layers
LEVELS = (0.0, 10.0, 25.0, 50.0, 100.0, 200.0, 400.0)
SHEAR = np.array([0.30, 0.25, 0.20, 0.10, 0.05, 0.0])
TEMP = np.array([5.0, 4.0, 3.0, 2.0, 1.0, 0.0])
#: the mean of SHEAR over [0, 70 m]
MEAN_70 = (10 * 0.30 + 15 * 0.25 + 25 * 0.20 + 20 * 0.10) / 70.0
#: c1, c2 of the averaged quadratic
RATE = (0.00762, 0.00129)
#: ``(probe_last, status0, status)`` of every step the observer saw
WATCHED: list = []


def init_berg(depth):
    """``(SURFACED, ICEBERG)`` and the depth."""
    return (6, 12, depth + 0.0)


def add_nothing(time_dir):
    """No velocity."""
    return (0.0 * time_dir, 0.0 * time_dir)


def add_anomaly(time_dir, u, v, u_ok, v_ok):
    """The anomaly where it is valid."""
    ok = u_ok * v_ok
    return (time_dir * u * ok, time_dir * v * ok)


def _status(status0, depth, bed, eta, ground):
    deep = depth > bed + eta
    grounds = (ground != 0) & deep & (status0 == 6)
    floats = (ground != 0) & (deep == 0) & (status0 == 7)
    return (ops.select(grounds, 7, ops.select(floats, 6, 0)),
            ops.select(grounds, 10, ops.select(floats, 12, 0)))


def _copies(g, u0, v0, eta, held, n_held, last, um, vm, um_ok, vm_ok, ut, vt, ut_ok, vt_ok, tmean,
            trate, tkeel, ttop, tmean_ok, trate_ok, tkeel_ok, ttop_ok):
    return (u0 + 0.0, v0 + 0.0, eta + 0.0, n_held + held, last + (g + 1.0),
            um + 0.0, vm + 0.0, um_ok * vm_ok, ut + 0.0, vt + 0.0, ut_ok * vt_ok, tmean + 0.0,
            trate + 0.0, tkeel + 0.0, ttop + 0.0, tmean_ok * trate_ok * tkeel_ok * ttop_ok)


def post_probe(z_top, status0, depth, bed, ground, g, u0, v0, eta, held, n_held, last, um, vm,
               um_ok, vm_ok, ut, vt, ut_ok, vt_ok, tmean, trate, tkeel, ttop, tmean_ok, trate_ok,
               tkeel_ok, ttop_ok):
    """The status, the depth 0 and copies of the inputs."""
    status, reason = _status(status0, depth, bed, eta, ground)
    return (status, reason, z_top, *_copies(
        g, u0, v0, eta, held, n_held, last, um, vm, um_ok, vm_ok, ut, vt, ut_ok, vt_ok, tmean,
        trate, tkeel, ttop, tmean_ok, trate_ok, tkeel_ok, ttop_ok))


def post_probe_2d(status0, depth, bed, ground, g, u0, v0, eta, held, n_held, last, um, vm, um_ok,
                  vm_ok, ut, vt, ut_ok, vt_ok, tmean, trate, tkeel, ttop, tmean_ok, trate_ok,
                  tkeel_ok, ttop_ok):
    """:func:`post_probe` without a depth."""
    status, reason = _status(status0, depth, bed, eta, ground)
    return (status, reason, *_copies(
        g, u0, v0, eta, held, n_held, last, um, vm, um_ok, vm_ok, ut, vt, ut_ok, vt_ok, tmean,
        trate, tkeel, ttop, tmean_ok, trate_ok, tkeel_ok, ttop_ok))


_COPIES = ("probe_u0", "probe_v0", "probe_eta", "probe_held", "probe_last", "probe_um", "probe_vm",
           "probe_m_ok", "probe_ut", "probe_vt", "probe_t_ok", "probe_tmean", "probe_trate",
           "probe_tkeel", "probe_ttop", "probe_temp_ok")
_SAMPLES = {"mean": ("u_mean", "v_mean"), "top": ("u_top", "v_top"),
            "temp": ("t_mean", "t_rate", "t_keel", "t_top")}


class _Watch:
    """The observer of one leg."""

    def update(self, arrays):
        WATCHED.append(tuple(np.array(arrays[n]) for n in ("probe_last", "status0", "status")))

    def summary(self):
        return None


class DraftProbe:
    """See the module docstring."""
    name = "draft_probe"
    version = "1.0"
    module_id = 122
    _DEFAULTS = {"anomaly": True, "sample": (), "ground": False, "offset": 0.0}

    def __init__(self, settings, two_d=False):
        self.settings, self.two_d = settings, two_d

    @classmethod
    def parse_config(cls, raw):
        return cls({**cls._DEFAULTS, **raw})

    def for_run(self, shape):
        return type(self)(self.settings, shape.vertical == "2d")

    def canonical_config(self):
        return {**self.settings, "sample": list(self.settings["sample"])}

    def properties(self):
        return (PropertySpec("probe_depth", "float64", initial=0.0),
                *(PropertySpec(n, "int32" if n == "probe_held" else "float64", initial=0,
                               reset=n == "probe_last") for n in _COPIES))

    def required_fields(self):
        own = [("primary", "u_anom", "active_stage", "column_anomaly", "v_anom", None, True)
               ] if self.settings["anomaly"] else []
        sample = self.settings["sample"]
        if "mean" in sample:
            own.append(("primary", "u_mean", "passive_step", "column_mean", "v_mean", None, True))
        if "top" in sample:
            own.append(("primary", "u_top", "passive_step", "column_top", "v_top", None, False))
        out = [FieldRequirement(stream, role, kind, evaluator=evaluator, north=north,
                                source_var=var, depth_from="probe_depth" if deep else None)
               for stream, role, kind, evaluator, north, var, deep in own]
        if "temp" in sample:
            out += [FieldRequirement("primary", role, "passive_step", source_var="temp", **kw)
                    for role, kw in (
                        ("t_mean", dict(evaluator="column_mean", depth_from="probe_depth")),
                        ("t_rate", dict(evaluator="column_mean", depth_from="probe_depth",
                                        params=dict(zip(("c1", "c2"), RATE)),
                                        offset_const="t_offset")),
                        ("t_keel", dict(depth_from="probe_depth")), ("t_top", {}))]
        return tuple(out)

    def resources(self):
        return Resources(writes=("velocity.add", "status.initial", "status.proposal"))

    def backward_policy(self):
        return BackwardPolicy.REFUSE

    def rng_streams(self):
        return {}

    def initial_pairs(self):
        return ((6, 12),)

    def proposals(self):
        return ((6, 12), (7, 10))

    def preflight(self, context):
        return Preflight(constants={"ground": float(self.settings["ground"]), "zero": 0.0,
                                    "one": 1.0, "t_offset": float(self.settings["offset"])})

    def leg_monitor(self, dt):
        return _Watch()

    def kernels(self):
        def sampled(what):
            roles = _SAMPLES[what]
            if what not in self.settings["sample"]:
                return ("const.zero",) * len(roles) + ("const.one",) * len(roles)
            return (*(f"field.{r}" for r in roles), *(f"field_ok.{r}" for r in roles))
        inputs = ("status0", "probe_depth", "depth_nn", "const.ground", "g", "u_start", "v_start",
                  "eta_nn", "held", "probe_held", "probe_last", *sampled("mean"),
                  *sampled("top"), *sampled("temp"))
        add = (KernelSpec("velocity_add", add_anomaly,
                          ("time_dir", "field.u_anom", "field.v_anom", "field_ok.u_anom",
                           "field_ok.v_anom"), ("du", "dv")) if self.settings["anomaly"] else
               KernelSpec("velocity_add", add_nothing, ("time_dir",), ("du", "dv")))
        post = (KernelSpec("post_step", post_probe_2d, inputs,
                           ("status", "reason", *_COPIES)) if self.two_d else
                KernelSpec("post_step", post_probe, ("z_top", *inputs),
                           ("status", "reason", "z", *_COPIES)))
        return (KernelSpec("init_particles", init_berg, ("seed_column_7",),
                           ("status", "reason", "probe_depth")), add, post)


# ---------------------------------------------------------------------------
# a box and a run
# ---------------------------------------------------------------------------

Field = Union[float, np.ndarray, Callable[..., Any]]


def box(tmp: Path, *, half: float = 4.0, step: float = 1.0, bed: Any = 400.0,
        levels: Sequence[float] = LEVELS, **kw) -> Path:
    """The mesh file of ``[-half, half]`` degrees around (5, 5) every ``step`` degrees, with the
    bed at ``bed`` (m; a number or a function of lon and lat)."""
    from tests._fesom2_synth import grid_geometry, write_meshdiag
    n = int(round(2 * half / step)) + 1
    lon, lat, tri = grid_geometry(n, n, 5.0 - half, 5.0 - half, step)
    depth = bed(lon, lat) if callable(bed) else np.full(lon.size, float(bed))
    tmp.mkdir(parents=True, exist_ok=True)
    return write_meshdiag(tmp / "fesom.mesh.diag.nc", "ugrid", geometry=(lon, lat, tri),
                          zbar=-np.asarray(levels), zbar_n_bottom=-np.asarray(depth, float), **kw)


def flow(tmp: Path, mesh: Path, u: Field, v: Field = 0.0, *, layout: str = "node",
         two_d: bool = False, temp: Optional[Field] = None, ssh: Any = None,
         n_time: int = 6, record_dt: float = DAY) -> Path:
    """The output on ``mesh``.  ``u``, ``v`` and ``temp`` are numbers, one value per layer, or
    functions ``f(k, lon, lat)`` of the record giving ``(layers, points)`` (or something that
    broadcasts to it); ``ssh`` one elevation per record or a function ``f(k, lon, lat)`` (None:
    not in the file)."""
    import xarray as xr

    from tests._surface_drift_synth import mesh_points
    lon, lat, levels = mesh_points(mesh)
    x, y, _ = mesh_points(mesh, "elem") if layout == "element" else (lon, lat, None)
    n_lay = 1 if two_d else levels.size - 1

    def rows(f, px, py):
        out = np.empty((n_time, n_lay, px.size))
        for k in range(n_time):
            a = np.asarray(f(k, px, py) if callable(f) else f, dtype=np.float64)
            out[k] = a[:n_lay, None] if a.ndim == 1 and a.size == levels.size - 1 else a
        return out[:, 0] if two_d else out

    space = "nod2" if layout == "node" else "elem"
    dims = ("time", space) if two_d else ("time", "nz1", space)
    data = {"u": (dims, rows(u, x, y)), "v": (dims, rows(v, x, y))}
    if not two_d:
        data["w"] = (("time", "nz", "nod2"), np.zeros((n_time, levels.size, lon.size)))
    if temp is not None:
        data["temp"] = (("time", "nz1", "nod2"), rows(temp, lon, lat), {"units": "degC"})
    if ssh is not None:
        rec = (np.stack([ssh(k, lon, lat) for k in range(n_time)]) if callable(ssh)
               else np.repeat(np.asarray(ssh, float)[:, None], lon.size, 1))
        data["ssh"] = (("time", "nod2"), rec)
    path = tmp / "flow.nc"
    xr.Dataset(data, coords={"time": ("time", np.arange(n_time) * float(record_dt), {
        "units": "seconds since 2001-01-01 00:00:00", "calendar": "standard"})}).to_netcdf(path)
    return path


def case(tmp, *, seeds, dt: float, n_steps: int, mesh: Optional[Path] = None,
         data: Optional[Path] = None, bed: Any = 400.0, grid: Optional[Mapping[str, Any]] = None,
         probe: Optional[Mapping[str, Any]] = None, integrator: str = "rk2",
         numerics: Optional[Mapping[str, Any]] = None, mode: Optional[Mapping[str, Any]] = None,
         mesh_: Optional[Mapping[str, Any]] = None, time_: Optional[Mapping[str, Any]] = None,
         data_: Optional[Mapping[str, Any]] = None, output: str = "out.nc", modules=None,
         **flow_kw) -> Path:
    """The YAML ``<tmp>/config.yaml`` of a run of the probe.  ``seeds``: rows ``(lon, lat,
    draft)`` or ``(lon, lat, draft, release time in s)``; the other keywords are those of
    :func:`box`, :func:`flow` and the sections of the configuration."""
    import yaml
    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    two_d = bool(flow_kw.get("two_d", False))
    layout = flow_kw.get("layout", "node")
    if mesh is None:
        mesh = box(tmp, bed=bed, **(grid or {}))
    if data is None:
        data = flow(tmp, mesh, **flow_kw)
    rows = [(s[0], s[1], 0.0, s[3] if len(s) > 3 else 0.0, 1.0, 0, s[2]) for s in seeds]
    (tmp / "seeds.dat").write_text(
        "".join(" ".join(repr(float(x)) for x in row) + "\n" for row in rows))
    md = {"Fdrift2D": two_d, "Fdrift3D": not two_d, "var_u": "u", "var_v": "v", "time_dir": 1.0}
    if not two_d:
        md["var_w"] = "w"
    num = {"integrator": integrator, "dt": float(dt), "temporal_interp": True, "output_freq": 1,
           "uv_interp": "barycentric" if layout == "node" else "leastsq",
           "sample_interp": "barycentric"}
    if not two_d:
        num["w_interp"] = "barycentric" if layout == "node" else "leastsq"
    doc = {"mode": {**md, **(mode or {})}, "numerics": {**num, **(numerics or {})},
           "mesh": {"type": "fesom2", "meshpath": str(mesh), **(mesh_ or {})},
           "data": {"ncinput": str(data), "inicloud": str(tmp / "seeds.dat"),
                    "output_path": str(tmp / output), "time_averaging": "instant",
                    **(data_ or {})},
           "time": {"start_time_idx": 0, "n_steps": int(n_steps), **(time_ or {})},
           "modules": {"draft_probe": dict(probe or {})} if modules is None else modules}
    if not doc["modules"]:
        del doc["modules"]
    path = tmp / "config.yaml"
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    return path


def launch(cfg: Path) -> str:
    """Run ``cfg``; the path of its trajectory store (of one realization)."""
    import contextlib
    import io
    import warnings

    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    config = load_config(str(cfg))
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_tracking(config)
    return config.data.output_path


def run(cfg: Path) -> Mapping[str, np.ndarray]:
    """Run ``cfg`` and give every variable of its trajectory store."""
    return read(launch(cfg))


def read(path) -> Mapping[str, np.ndarray]:
    """Every variable of a trajectory store."""
    import xarray as xr
    engine = "zarr" if str(path).endswith(".zarr") else None
    with xr.open_dataset(str(path), engine=engine, decode_times=False) as ds:
        return {k: np.asarray(ds[k].values) for k in ds.variables}
