"""The velocity a configured run reads, at any point and release instant.

:func:`sample_velocity` (and :class:`FlowSampler`, which keeps the data open
for many calls) answers: what horizontal velocity does the run of this
configuration see at ``(lon, lat[, z])`` when a particle is released there
``release_sec`` seconds after the start?  The answer is the endpoint sample
of the in-run statistics (``kelp.statistics.sampler``) — the velocity the run's
unfused Euler step evaluates first at the point, with the run's
``numerics.uv_interp``, its layer or depth rule and, on the NEMO C-grid path,
its face fluxes — in geographic east and north components (m/s, the sense of
the flow, also in a backward run), NaN where the run has no velocity
(outside the mesh; on the C-grid path outside every cell).

**The time axis** is the run's own, opened with the helpers a run and
``kelp info`` share: the record times from the reader or the stamp options
(``data.time_stamp`` / ``data.time_window``), or shifted to the window
centres under ``data.time_averaging: mean`` (unset: the mesh type's default,
``mean`` for FESOM2 and HEALPix, ``instant`` for the others, as a run
assumes it); the start at
``time.start_date``, forward or backward (``mode.time_dir``).  A release
offset ``release_sec`` stands for the release step ``r = rint(release_sec /
dt)`` (the rule of the seed files' fourth column) and the instant
``t_start + r * dt * direction`` on the forcing clock.  With temporal
interpolation the sample is the blend of the two records around that instant
(``time.on_exhausted: cycle`` wraps it as the run does); in discrete mode it
is the record ``start + r * direction`` (modulo the records under
``cycle``).  With ``numerics.temporal_reconstruction: pchip`` the sample is
still the linear blend of the two bracketing records.  The sample equals the
run's step-start sample of the release step bit for bit when the instant is
a record, and to the rounding of the time weight otherwise (the run advances
its clock step by step).

**Rotated meshes**: the points are rotated into the mesh frame as the run
rotates its seeds, and the velocity is turned back to geographic east and
north at the point.  **Periodic windows** (``numerics.periodic_lon`` /
``periodic_lat``): a point in the ghost band is folded into the window, as
the run folds its seeds before the first step.

**Refused**, naming the key, before any data variable is read: a
configuration without ``numerics.dt`` (a run would detect it from the
records), without ``time.start_date`` (a run that starts at
``time.start_time_idx`` or, backward, at ``time.end_time_idx``), and a
dataset whose time coordinate cannot be decoded into dates.  A configuration the run refuses for its ``dt`` (the step grid
of RK integrators, the record spacing of discrete mode) is not checked
again.  Multi-realization runs: the first realization's start.

The module imports the tracking machinery; ``kelp.statistics`` reaches it
lazily, and neither a run nor ``kelp info`` imports it.  It opens its own
dataset and keeps its own snapshot cache: nothing is shared with a running
loop and nothing is written into the configuration.  It reads, in the
calling thread, exactly the records an instant needs (at most two, and the
records of the previous instant are dropped): ``numerics.shared_fields_dir``,
``numerics.prefetch_size`` and ``numerics.prefetch_background`` are not used
(they change where a run's records come from and when they are read, never
their values), and no statistics input of the ``statistics:`` section is
loaded.
"""
from __future__ import annotations

import inspect
import math
import os
from typing import Any, Optional, Tuple

import numpy as np

from ..core.mesh import apply_grid_hash_cell_rule, set_exact_nearest, set_grid_hash_cell
from ..core.particles import make_state
from ..readers import (_open_run_dataset, _prepare_dataset, _record_time_mode,
                       _resolve_start_date, _shift_to_midpoints, _time_option_kwargs,
                       default_time_averaging, exact_cycle, extract_time_info, get_reader)
# The private names below are this module's contract with tracking.py: the seed
# rotation and the periodic fold of a run's release, its time bracket, snapshot
# band, discrete-cycle refusal, statistics bracket, periodic-window check and
# snapshot cache.
from ..tracking import (_apply_periodic_wrap, _maybe_rotate_seeds, _refuse_discrete_exact_cycle,
                        _resolve_time_bracket, _snapshot_band, _statistics_bracket,
                        _validate_periodic_windows, _VelCache)
from .base import Bracket, StepFields
from .sampler import EndpointSampler

__all__ = ["FlowSampler", "sample_velocity"]

_MULTISTAGE = ("rk2", "rk4", "rk45")


def _load(config: Any) -> Any:
    """An ``AppConfig``, or the configuration file it is loaded from."""
    if isinstance(config, (str, os.PathLike)):
        from ..core.config import load_config
        return load_config(str(config))
    return config


class FlowSampler:
    """The velocity a configured run reads, with the data kept open.

    Parameters
    ----------
    config : AppConfig or path-like
        The run's configuration (or its YAML file).  It is read, never
        changed.

    Attributes
    ----------
    dt : float
        The run's step (s), ``numerics.dt``.
    direction : int
        ``+1`` forward, ``-1`` backward (``mode.time_dir``).
    three_d : bool
        A 3-D run (``mode.Fdrift3D``): :meth:`velocity` needs depths.

    Raises
    ------
    ValueError
        ``numerics.dt`` missing; ``time.start_date`` missing; the time
        coordinate cannot be decoded; the refusals of the shared helpers
        (the stamp options, ``time.start_date`` off the records, discrete
        mode on a cycle of unequal averaging windows).  The dataset is
        closed again when any step after its opening raises.

    Notes
    -----
    Use as a context manager, or call :meth:`close`.
    """

    def __init__(self, config: Any) -> None:
        cfg = _load(config)
        num, t, data, mode = cfg.numerics, cfg.time, cfg.data, cfg.mode
        # 1. what the configuration alone decides
        if num.dt is None:
            raise ValueError(
                "numerics.dt: missing: the release instants are whole steps of dt; "
                "valid: the run's dt in seconds")
        dt = float(num.dt)
        if not (math.isfinite(dt) and dt > 0.0):
            raise ValueError(f"numerics.dt: {num.dt!r} is not a step; valid: the run's "
                             "dt in seconds, a finite number above 0")
        if t.start_date is None:
            raise ValueError(
                "time.start_date: missing: sample_velocity takes the start of the run "
                "from a date, as the leg driver does; valid: an ISO date on the time "
                "axis of the data")
        _time_option_kwargs(cfg)
        resolved = _record_time_mode(cfg)
        time_avg = None                       # the record times are already resolved
        if resolved is None:
            # unset: the mesh type's default, as the run assumes it
            time_avg = (data.time_averaging if data.time_averaging is not None
                        else default_time_averaging(cfg.mesh.type))
            if time_avg not in ("mean", "instant"):
                raise ValueError(
                    f"data.time_averaging: {time_avg!r} is not valid; valid: mean, instant, "
                    "or data.time_stamp with data.time_window")
        self.dt = dt
        self.direction = 1 if mode.time_dir >= 0 else -1
        self.three_d = bool(mode.Fdrift3D)
        self._mode = mode
        self._numerics = num
        self._on_exhausted = t.on_exhausted

        # 2. the mesh and the dataset, as a run opens them
        reader = get_reader(cfg.mesh.type)
        if "mode_cfg" in inspect.signature(reader.load_mesh).parameters:
            mesh = reader.load_mesh(cfg.mesh, mode_cfg=mode)
        else:
            mesh = reader.load_mesh(cfg.mesh)
        set_exact_nearest(mesh, bool(cfg.mesh.exact_nearest))
        if cfg.mesh.grid_hash_cell_size is not None:
            set_grid_hash_cell(mesh, cfg.mesh.grid_hash_cell_size)
        else:
            apply_grid_hash_cell_rule(mesh, cfg.mesh.grid_hash_cell_rule)
        periodic = (getattr(num, "periodic_lon", None), getattr(num, "periodic_lat", None))
        if periodic != (None, None):
            # the windows are checked against the mesh as a run checks them
            if getattr(mesh, "rotation_angles", None) is not None:
                raise ValueError(
                    "numerics.periodic_lon/periodic_lat apply to mesh-frame coordinates "
                    "and cannot be combined with mesh.rotation")
            _validate_periodic_windows(mesh, periodic[0], periodic[1], warn=True)
        ds = _open_run_dataset(reader, mesh, cfg)
        try:
            _prepare_dataset(reader, mesh, ds, mode)
            # 3. the record times
            file_times, _file_dt = extract_time_info(ds)
            if file_times is None:
                raise ValueError(
                    "data.ncinput: the time coordinate 'time' could not be decoded "
                    "(extract_time_info); valid: a time axis of dates, which "
                    "time.start_date needs")
            if time_avg == "mean":
                file_times = _shift_to_midpoints(file_times)
            # 4. the start
            self._temporal = bool(num.temporal_interp)
            start_idx, t_start = _resolve_start_date(ds, t.start_date, file_times,
                                                     self._temporal)
            n_time = int(ds.sizes["time"])
            cycle = (exact_cycle(ds, file_times, n_time)
                     if self._on_exhausted == "cycle" else None)
            if not self._temporal:
                _refuse_discrete_exact_cycle(cycle)
            angles = getattr(mesh, "rotation_angles", None)
            R = None
            if angles is not None:
                from ..core.rotation import euler_matrix
                R = euler_matrix(*angles)
            self._sampler = EndpointSampler(mesh=mesh, mode=mode, numerics=num,
                                            three_d=self.three_d, R=R)
        except BaseException:
            ds.close()
            raise
        self._reader = reader
        self._mesh = mesh
        self._ds = ds
        self._file_times = np.asarray(file_times, dtype=np.float64)
        self._n_time = n_time
        self._cycle = cycle
        self._start_idx = int(start_idx)
        self._t_start = float(t_start)
        self._snap = (_snapshot_band(dt) if num.integrator in _MULTISTAGE
                      else 5e-10 * max(dt, 1.0))
        self._walk = getattr(num, "elem_search", "local") == "walk"
        self._periodic = periodic
        self._cache = _VelCache(velocity_float32=bool(getattr(num, "velocity_float32", False)),
                                prefetch_size=1, direction=self.direction, n_time=n_time,
                                cycle=(self._on_exhausted == "cycle"))

    # -- the instant -------------------------------------------------------------

    def release_instant(self, release_sec: float) -> Tuple[int, float]:
        """The release step and instant of a release offset.

        Parameters
        ----------
        release_sec : float
            The release offset (s), finite and >= 0: the fourth column of a
            seed file.

        Returns
        -------
        (int, float)
            The release step ``r = rint(release_sec / dt)`` and its instant
            ``t_start + r * dt * direction`` on the forcing clock (seconds
            since the first record of the dataset).

        Raises
        ------
        ValueError
            ``release_sec`` negative or not finite.
        """
        try:
            sec = float(release_sec)
        except (TypeError, ValueError):
            raise ValueError(f"release_sec: {release_sec!r} is not a number; valid: a "
                             "finite offset >= 0 in seconds") from None
        if not math.isfinite(sec) or sec < 0.0:
            raise ValueError(f"release_sec: {release_sec!r}; valid: a finite offset >= 0 "
                             "in seconds")
        r = int(np.rint(sec / self.dt))
        return r, self._t_start + r * self.dt * self.direction

    def _records_text(self) -> str:
        ft = self._file_times
        return (f"the records span {ft[0]:g} .. {ft[-1]:g} s of the forcing clock "
                f"({self._n_time} records, time.on_exhausted: {self._on_exhausted})")

    def _bracket(self, r: int, t: float) -> Bracket:
        """The forcing of release step ``r`` at the instant ``t``."""
        reader, ds, mesh, mode = self._reader, self._ds, self._mesh, self._mode

        def get(i):
            return self._cache.get(i, reader, ds, mesh, mode)

        if self._temporal:
            br = _resolve_time_bracket(t, self._file_times, self._n_time, self._on_exhausted,
                                       direction=self.direction, cycle=self._cycle,
                                       snap=self._snap)
            if br is None:
                raise ValueError(
                    f"release instant {t:g} s (release step {r}) is outside the records: "
                    f"{self._records_text()}; valid: an instant inside the records, or "
                    "time.on_exhausted: cycle")
            self._cache.evict_except({int(br[0]), int(br[1])})
            return _statistics_bracket(br, get)
        idx = self._start_idx + r * self.direction
        if self._on_exhausted == "cycle":
            idx %= self._n_time
        elif idx < 0 or idx >= self._n_time:
            raise ValueError(
                f"release instant {t:g} s (release step {r}) reads record {idx}, outside "
                f"the records: {self._records_text()}; valid: an instant inside the "
                "records, or time.on_exhausted: cycle")
        self._cache.evict_except({idx})
        vel = get(idx)
        return Bracket(vel, vel, 0.0)

    # -- the sample --------------------------------------------------------------

    def velocity(self, lon: Any, lat: Any, z: Any = None, *,
                 release_sec: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
        """The velocity at points for particles released ``release_sec`` after
        the start.

        Parameters
        ----------
        lon, lat : array_like
            Geographic positions (degrees), broadcast with ``z`` to one 1-D
            shape (scalars give one point).
        z : array_like, optional
            Depths (m, positive down): required in a 3-D run, refused in a
            2-D one.
        release_sec : float
            The release offset (s), finite and >= 0.

        Returns
        -------
        (numpy.ndarray, numpy.ndarray)
            Eastward and northward velocity (m/s, float64, geographic, the
            sense of the flow), NaN where the run has no velocity.  Empty
            input gives two empty arrays without reading the data.

        Raises
        ------
        ValueError
            A bad ``release_sec``; ``z`` missing in 3-D or given in 2-D;
            shapes that do not broadcast to one 1-D shape; an instant outside
            the records under ``time.on_exhausted: stop``.
        """
        if self._ds is None:
            raise ValueError("FlowSampler: closed; valid: a sampler that is still open")
        r, t = self.release_instant(release_sec)
        if self.three_d and z is None:
            raise ValueError("z: missing: the run is 3-D (mode.Fdrift3D: true); valid: a "
                             "depth in metres, positive down, for every point")
        if not self.three_d and z is not None:
            raise ValueError("z: the run is 2-D (mode.Fdrift3D: false), so it reads no "
                             "depth; valid: z=None")
        arrays = [np.asarray(a, dtype=np.float64) for a in
                  ((lon, lat, z) if self.three_d else (lon, lat))]
        try:
            arrays = np.broadcast_arrays(*arrays)
        except ValueError:
            raise ValueError("lon, lat, z: the shapes " + ", ".join(
                str(a.shape) for a in arrays) + " do not broadcast; valid: arrays of "
                "one 1-D shape, or scalars") from None
        if arrays[0].ndim > 1:
            raise ValueError(f"lon, lat, z: broadcast to the shape {arrays[0].shape}; valid: "
                             "one 1-D shape, or scalars")
        pts = [np.array(np.atleast_1d(a), dtype=np.float64) for a in arrays]
        n = pts[0].shape[0]
        if n == 0:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
        bracket = self._bracket(r, t)
        state = make_state(pts[0], pts[1], pts[2] if self.three_d else None)
        if self._walk:
            # the run carries elements under the edge walk; the sampler searches them
            state = state.replace(elem=np.full(n, -1, dtype=np.int32))
        state = _maybe_rotate_seeds(state, self._mesh)
        # a point in the ghost band of a periodic window is where the run folds it
        state = _apply_periodic_wrap(state, self._mesh, self._periodic[0], self._periodic[1],
                                     include_dormant=True)
        sampler = self._sampler
        sampler.bind(0, state, state, StepFields(start=bracket, end=bracket, mesh=self._mesh,
                                                 numerics=self._numerics))
        try:
            # u and v in one pass (what sample("u") and sample("v") return)
            u, v = sampler.sample_uv("start", np.ones(n, dtype=bool))
        finally:
            sampler.unbind()
        return u, v

    # -- lifetime ----------------------------------------------------------------

    def close(self) -> None:
        """Close the dataset and drop the snapshots (idempotent)."""
        ds, self._ds = getattr(self, "_ds", None), None
        cache = getattr(self, "_cache", None)
        if cache is not None:
            cache.close()
            cache.evict_except(set())
        if ds is not None:
            ds.close()

    def __enter__(self) -> "FlowSampler":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def sample_velocity(config: Any, lon: Any, lat: Any, z: Any = None, *,
                    release_sec: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """The velocity a configured run reads at points, for one release offset.

    Opens the data, samples and closes it again; for many calls keep a
    :class:`FlowSampler` open instead.

    Parameters
    ----------
    config : AppConfig or path-like
        The run's configuration (or its YAML file); never changed.
    lon, lat : array_like
        Geographic positions (degrees), broadcast with ``z`` to one 1-D shape.
    z : array_like, optional
        Depths (m, positive down): required in a 3-D run, refused in a 2-D one.
    release_sec : float
        The release offset (s, finite, >= 0); the instant is that of the
        release step ``rint(release_sec / dt)``.

    Returns
    -------
    (numpy.ndarray, numpy.ndarray)
        Eastward and northward velocity (m/s, geographic, the sense of the
        flow), NaN where the run has no velocity.

    Raises
    ------
    ValueError
        The refusals of :class:`FlowSampler` and :meth:`FlowSampler.velocity`.
    """
    with FlowSampler(config) as sampler:
        return sampler.velocity(lon, lat, z, release_sec=release_sec)
