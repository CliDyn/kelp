"""The velocity a configured run reads, at any point and release instant.

:func:`sample_velocity` (and :class:`FlowSampler`, which keeps the data open
for many calls) answers: what horizontal velocity does the run of this
configuration see at ``(lon, lat[, z])`` when a particle is released there
``release_sec`` seconds after the start?  The answer is the velocity the
run's step evaluates first at the point: the run's field at the instant (the
field values of the two records blended in time, then interpolated in space,
the step's order), sampled by the in-run statistics' endpoint sampler
(``kelp.statistics.sampler``) with the run's ``numerics.uv_interp``, its
layer or depth rule and, with velocities on the cell sides, its side fluxes — in
geographic east and north components (m/s, the sense of the flow, also in a
backward run), NaN where the run has no velocity (outside the mesh; on the
C-grid path outside every cell; in a 3-D run inside an ice shelf, above the
top of the element).

**The time axis** is the run's own, opened with the helpers a run and
``kelp info`` share: the record times from the reader or the stamp options
(``data.time_stamp`` / ``data.time_window``), or shifted to the window
centres under ``data.time_averaging: mean`` (unset: the default that the reader
of the mesh type declares, as a run assumes it); the start at
``time.start_date``, forward or backward (``mode.time_dir``).  A release
offset ``release_sec`` stands for the release step ``r = rint(release_sec /
dt)`` (the rule of the seed files' fourth column).  With temporal
interpolation its instant is the run's clock at the start of step ``r``:
advanced by ``dt`` per step, and set onto a record whenever a multistage
step (RK2, RK4, RK45) reaches it to within the snapshot band; the field is
the blend of the two records around that instant (``time.on_exhausted:
cycle`` wraps it as the run does).  In discrete mode it is the record
``start + r * direction`` (modulo the records under ``cycle``).  With
``numerics.temporal_reconstruction: pchip`` the field is still the linear
blend of the two bracketing records.  On a sigma mesh the layer
is taken from the surface at the instant, as the run's step does at its
start.  The sample equals the start velocity of the run's step at the
release step bit for bit (with PCHIP: on a record).

**Rotated meshes**: the points are rotated into the mesh frame as the run
rotates its seeds, and the velocity is turned back to geographic east and
north at the point.  **Periodic windows** (``numerics.periodic_lon`` /
``periodic_lat``): a point in the ghost band is folded into the window, as
the run folds its seeds before the first step.

**Refused**, naming the key, before any data variable is read: a
configuration without ``numerics.dt`` (a run would detect it from the
records), without ``time.start_date`` (a run that starts at
``time.start_time_idx`` or, backward, at ``time.end_time_idx``), and a
dataset whose time coordinate cannot be decoded into dates.  Every other
configuration a run refuses before its first step is refused here with the
run's own functions, messages and order: ``mode.uv_vertical``, the discrete
cycle and ``dt``, the realizations' starts and the step grid of RK
integrators, ``time.max_age_days``, ``time.release_dates``, the diffusion
composition, the probes of ``mode.sample_vars`` and
``beaching.dry_mask_var``, the option checks (velocity layout, velocities on
the cell sides, what the reader refuses itself, spatial Kh, the periodic windows,
rk45, Az) and the
beaching inputs.  Left to the run: the refusals of its seeds, outputs,
restarts (resume mode) and of the ``statistics:`` section, which the sampler
does not read.  A record the run's step at the instant reads (the bracket,
the next record of a discrete step, the four records of a PCHIP stencil, in
the run's order) is read, so a reader's refusal of it comes up here as in
the run.  Multi-realization runs: the first realization's start (the
others' starts are checked).

The module imports the tracking machinery; ``kelp.statistics`` reaches it
lazily, and neither a run nor ``kelp info`` imports it.  It opens its own
dataset and keeps its own snapshot cache: nothing is shared with a running
loop and nothing is written into the configuration.  It reads, in the
calling thread, the records the run's step at an instant reads (two, four
with a PCHIP stencil; the records of the previous instant are dropped):
``numerics.shared_fields_dir``,
``numerics.prefetch_size`` and ``numerics.prefetch_background`` are not used
(they change where a run's records come from and when they are read, never
their values), and no statistics input of the ``statistics:`` section is
loaded.
"""
from __future__ import annotations

import math
import os
import warnings
from typing import Any, Tuple

import numpy as np

from ..core.mesh import (apply_grid_hash_cell_rule, find_containing_elements,
                         find_nearest_nodes, set_exact_nearest, set_grid_hash_cell)
from ..core.particles import make_state
from ..readers._kh import check_kh_source
from ..readers import (_open_run_dataset, _prepare_dataset, _record_time_mode,
                       _realization_starts, _resolve_start_date, _shift_to_midpoints, _time_option_kwargs,
                       averaging_warnings, check_az_source, check_missing_records, declared_window,
                       default_time_averaging, exact_cycle,
                       extract_time_info,
                       get_reader, load_run_mesh, refuse_stream_only)
# The private names below are this module's contract with tracking.py (and the
# integrators): the seed rotation and the periodic fold of a run's release; its
# step clock (time bracket, snapshot band, the step that ends on a record); the
# records a step reads (velocity payload, PCHIP stencil) and the surface of a
# sigma step's start; the refusals a run makes before its first step (the
# functions run_tracking calls: mode.uv_vertical, the discrete cycle and dt,
# the starts and the step grid, the release dates, the diffusion composition,
# the scalar probes, the option checks, the beaching inputs, and the layout
# check of the first step); the snapshot cache.
from ..core.config import resolve_n_steps
from ..core.release import resolve_max_age_steps
from ..numerics.bed import bed_of, beds_at
from ..numerics.ceiling import ceiling_of, tops_at
from ..numerics.integrators import _sigma_col_H, _sigma_stage_field
from ..numerics.side_velocity import cell_floor
from ..side_checks import (_check_uv_vertical_option, _uv_vertical_option, _validate_uv_compat, refuse_run,
                           refuse_run_options)
from ..tracking import (_apply_periodic_wrap, _build_vel_payload, _check_discrete_dt,
                        _eta_at_time, _index_to_sim_time, _maybe_rotate_seeds,
                        _probe_scalars, _refuse_beaching_inputs, _refuse_discrete_exact_cycle,
                        _refuse_run_starts, _release_date_offsets, _resolve_composition,
                        _resolve_recon_stencil, _resolve_time_bracket, _snapshot_band,
                        _step_end_on_record, _VelCache)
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
        A configuration whose modules mask the primary velocity (pure ice,
        ``ResolvedModules.primary_mask``), add velocity terms
        (``ResolvedModules.velocity_writers``) or lock the particles to the ice
        velocity (``ResolvedModules.lock_writer``); ``numerics.dt`` missing;
        ``time.start_date`` missing; the time coordinate cannot be decoded;
        every refusal a run makes before its first step, with the run's
        functions and messages (the stamp options, ``time.start_date`` off the
        records, the discrete cycle and ``dt``, the realizations' starts and the
        step grid, ``time.max_age_days``, ``time.release_dates``, the scalar
        probes, the velocity layout, ``mode.uv_vertical``, the periodic
        windows, the beaching inputs, ...).
    NotImplementedError
        The run's refusals of that kind: the options velocities on the
        cell sides do not support, a 3-D run of a reader that is 2-D only, rk45 in 3-D or off
        leastsq, a diffusion composition the integrator lacks.

    The dataset is closed again when any step after its opening raises.

    Notes
    -----
    Use as a context manager, or call :meth:`close`.
    """

    def __init__(self, config: Any) -> None:
        cfg = _load(config)
        num, t, data, mode = cfg.numerics, cfg.time, cfg.data, cfg.mode
        # 1. what the configuration alone decides
        if getattr(cfg, "modules", None):
            from ..engine.registry import resolve_config
            resolved = resolve_config(cfg)
            mask = resolved.primary_mask
            if mask is not None:
                raise ValueError(
                    f"FlowSampler: modules.{mask[0]} masks the primary velocity with the "
                    f"concentration {mask[1]!r} (pure ice); this sampler interpolates the "
                    "unmasked primary velocity, not the velocity the run moves with; not "
                    "available with pure ice in this version")
            writers = tuple(resolved.velocity_writers)
            if writers and getattr(resolved, "lock_writer", None) is not None:
                from .config import LOCK_VELOCITY_TEXT
                raise ValueError(
                    f"FlowSampler: {LOCK_VELOCITY_TEXT.format(item='u and v')} (modules: "
                    f"{', '.join(writers)}); not available with a velocity lock in this "
                    "version")
            if writers:
                raise ValueError(
                    "FlowSampler: u and v are the primary velocity sample, not the particle's "
                    "velocity, in a run with velocity terms (modules: "
                    f"{', '.join(writers)}); not available with velocity terms in this version")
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
                raise ValueError(        # the run's message
                    f"data.time_averaging must be 'mean' or 'instant', got '{time_avg}'")
        self.dt = dt
        self.direction = 1 if mode.time_dir >= 0 else -1
        self.three_d = bool(mode.Fdrift3D)
        self._mode = mode
        self._numerics = num
        self._on_exhausted = t.on_exhausted

        # 2. the mesh and the dataset, as a run opens them
        reader = get_reader(cfg.mesh.type)
        refuse_stream_only(reader, cfg.mesh.type)
        mesh = load_run_mesh(reader, cfg)
        refuse_run(cfg, reader, mesh)
        # mode.uv_vertical against the mesh and the reader, as a run checks it
        _check_uv_vertical_option(_uv_vertical_option(mode), fdrift3d=bool(mode.Fdrift3D),
                                  mesh=mesh, uv_interp=num.uv_interp, reader=reader)
        set_exact_nearest(mesh, bool(cfg.mesh.exact_nearest))
        if cfg.mesh.grid_hash_cell_size is not None:
            set_grid_hash_cell(mesh, cfg.mesh.grid_hash_cell_size)
        else:
            apply_grid_hash_cell_rule(mesh, cfg.mesh.grid_hash_cell_rule)
        periodic = (getattr(num, "periodic_lon", None), getattr(num, "periodic_lat", None))
        ds = _open_run_dataset(reader, mesh, cfg)
        try:
            _prepare_dataset(reader, mesh, ds, mode)
            check_az_source(cfg, reader, mesh, ds)
            check_kh_source(cfg, reader, mesh, ds)
            # 3. the record times
            for text, category in averaging_warnings(cfg, ds):
                warnings.warn(text, category, stacklevel=2)
            n_time = int(ds.sizes["time"])
            file_times, file_dt = extract_time_info(ds)
            if file_times is None:
                raise ValueError(
                    "data.ncinput: the time coordinate 'time' could not be decoded "
                    "(extract_time_info); valid: a time axis of dates, which "
                    "time.start_date needs")
            if time_avg == "mean":
                file_times = _shift_to_midpoints(file_times, declared_window(ds))
            if num.file_dt is not None:
                file_dt = num.file_dt
            self._temporal = bool(num.temporal_interp)
            cycle = (exact_cycle(ds, file_times, n_time)
                     if self._on_exhausted == "cycle" else None)
            # 4. the run's refusals before its first step, with its functions
            # and in its order (the ones a run makes on its seeds, outputs,
            # restarts and statistics stay with the run)
            if not self._temporal:
                _refuse_discrete_exact_cycle(cycle)
            _check_discrete_dt(dt, self._temporal, file_dt, file_times, n_records=n_time)
            start_idx, t_start = _resolve_start_date(ds, t.start_date, file_times,
                                                     self._temporal)
            n_steps = resolve_n_steps(t, dt)
            _refuse_run_starts(cfg, start_idx=start_idx, sim_time_start=t_start,
                               file_times=file_times, n_time_total=n_time,
                               on_exhausted=self._on_exhausted,
                               temporal_interp=self._temporal, dt=dt, cyc=cycle,
                               n_steps=n_steps)
            gap = check_missing_records(
                cfg, ds, file_times=file_times, n_time_total=n_time, n_steps=n_steps, dt=dt,
                time_dir=self.direction, temporal_interp=self._temporal,
                on_exhausted=self._on_exhausted, cyc=cycle,
                starts=_realization_starts(
                    start_idx, t_start, num_runs=t.num_runs, run_interval=t.run_interval,
                    file_times=file_times, n_time_total=n_time, on_exhausted=self._on_exhausted,
                    dt=dt, cyc=cycle))
            if gap is not None:
                warnings.warn(gap, RuntimeWarning, stacklevel=2)
            if data.eddy_velocity is not None:
                from ..readers._eddy import refuse_outside_eddy_records
                refuse_outside_eddy_records(
                    cfg, ds, start_idx=start_idx, sim_time_start=t_start, file_times=file_times,
                    n_time_total=n_time, temporal_interp=self._temporal, dt=dt, cyc=cycle,
                    n_steps=n_steps)
            resolve_max_age_steps(t.max_age_days, dt)
            _release_date_offsets(cfg, ds, temporal_interp=self._temporal,
                                  sim_time_start=t_start, start_idx=start_idx,
                                  file_times=file_times, n_time_total=n_time, dt=dt,
                                  n_steps=n_steps)
            if num.diffusion.enabled:
                _resolve_composition(num.diffusion, num.integrator)
            if mode.sample_vars:
                _probe_scalars(reader, ds, mesh, mode, start_idx, n_time,
                               list(mode.sample_vars))
            refuse_run_options(cfg, reader, mesh, ds)
            beach = getattr(num, "beaching", None)
            if beach is not None and beach.enabled:
                _refuse_beaching_inputs(cfg, ds)
                if beach.dry_mask_var:
                    _probe_scalars(reader, ds, mesh, mode, start_idx, n_time,
                                   [beach.dry_mask_var])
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
        # the run's snapshot band and step clock: a multistage step that reaches
        # the record ahead to within the band ends on it, and the clock is set
        # there; any other step advances it by dt
        self._rk_snap = self._temporal and num.integrator in _MULTISTAGE
        self._snap = _snapshot_band(dt) if self._rk_snap else 5e-10 * max(dt, 1.0)
        self._clock = [float(t_start)]          # the run's clock at the start of step g
        self._pchip = (self._temporal and num.integrator in _MULTISTAGE
                       and getattr(num, "temporal_reconstruction", "linear") == "pchip")
        self._sigma = (self.three_d
                       and getattr(mesh, "vertical_coord", "zlevel") == "sigma")
        self._ceiling = ceiling_of(mesh) if self.three_d else None
        self._layout_checked = False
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
            The release step ``r = rint(release_sec / dt)`` and its instant on
            the forcing clock (seconds since the first record of the dataset):
            with temporal interpolation the run's clock at the start of step
            ``r`` (advanced by ``dt`` per step and set onto each record a
            multistage step ends on), in discrete mode the time of the record
            ``start + r * direction``.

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
        if not self._temporal:
            return r, _index_to_sim_time(self._start_idx + r * self.direction, self._file_times,
                                         self._n_time, self._on_exhausted, dt=self.dt,
                                         cycle=self._cycle)
        return r, self._clock_at(r)

    def _clock_at(self, r: int) -> float:
        """The run's clock at the start of step ``r`` (each step from the last one
        known, kept for later calls).

        The reference is the clock of the step loop of
        ``tracking._run_single_realization`` (``sim_time``: ``+ dt * direction``
        per step, ``_step_end_on_record`` for a multistage step that ends on the
        record ahead); the tests pin this one to it bit for bit."""
        clk = self._clock
        ft, n, onx, cyc = self._file_times, self._n_time, self._on_exhausted, self._cycle
        while len(clk) <= r:
            sim = clk[-1]
            nxt = sim + self.dt * self.direction
            br = (_resolve_time_bracket(sim, ft, n, onx, direction=self.direction, cycle=cyc,
                                        snap=self._snap) if self._rk_snap else None)
            if br is not None:
                # the distance to the record ahead, as the step's velocity payload has it
                idx_a, idx_b, ta, tb, tw = br
                ahead = None
                if idx_a != idx_b:
                    ahead = tb - tw if self.direction >= 0 else tw - ta
                    if self.direction < 0 and ahead <= 1e-6:
                        ahead = None
                if ahead is not None and abs(self.dt - ahead) <= self._snap:
                    nxt = _step_end_on_record(sim, tw, ahead, self.direction, ft, n, onx, cyc)
            clk.append(float(nxt))
        return clk[r]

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
            # the records the run's step reads at this instant (a reader's refusal
            # of one of them comes up here, as in the run): the bracket, and the
            # four records of a PCHIP stencil
            stencil = _resolve_recon_stencil(br, self._n_time) if self._pchip else None
            extra = set(stencil[0]) if stencil is not None else None
            vel, _vel_next, _dt_next, _idx = _build_vel_payload(
                br, self._cache, reader, ds, mesh, mode, direction=self.direction,
                keep_extra=extra)
            for i in (stencil[0] if stencil is not None else ()):
                get(i)                          # in the stencil's order, as the run reads it
            self._check_layout(vel)
            # the field at the instant, as the step starts from it: the payload's
            # field (the two records' values blended in time, then interpolated
            # in space by the sampler, the run's order)
            field = vel
            if self._sigma:
                # on a sigma mesh with the layer of the surface at the instant
                # (linear in time)
                eta0 = _eta_at_time(t, self._file_times, self._n_time, self._on_exhausted,
                                    self.direction, self._cache, reader, ds, mesh, mode,
                                    None, None, pchip=False, cycle=self._cycle,
                                    snap=self._snap)
                field = _sigma_stage_field(vel, eta0)
            return Bracket(field, field, 0.0)
        idx = self._start_idx + r * self.direction
        if self._on_exhausted == "cycle":
            idx %= self._n_time
        elif idx < 0 or idx >= self._n_time:
            raise ValueError(
                f"release instant {t:g} s (release step {r}) reads record {idx}, outside "
                f"the records: {self._records_text()}; valid: an instant inside the "
                "records, or time.on_exhausted: cycle")
        # the run's discrete step reads the next record too, where there is one
        nxt = idx + self.direction
        if self._on_exhausted == "cycle" and self._n_time > 1:
            keep = {idx, nxt % self._n_time}
        elif 0 <= nxt < self._n_time:
            keep = {idx, nxt}
        else:
            keep = {idx}
        vel = get(idx)
        for i in sorted(keep - {idx}):
            get(i)
        self._cache.evict_except(keep)
        self._check_layout(vel)
        return Bracket(vel, vel, 0.0)

    def _check_layout(self, vel: Any) -> None:
        """The run's check of the velocity layout at its first step, for readers
        without the metadata probe."""
        if not self._layout_checked:
            _validate_uv_compat(getattr(vel, "uv_layout", "element"), self._numerics.uv_interp,
                                uv_vertical_option=_uv_vertical_option(self._mode),
                                mesh=self._mesh)
            self._layout_checked = True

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
            sense of the flow), NaN where the run has no velocity: outside
            the mesh, and in 3-D above the base of an ice shelf (the top of
            the element that contains the point).  Empty
            input gives two empty arrays without reading the data.

        Raises
        ------
        ValueError
            A bad ``release_sec``; ``z`` missing in 3-D or given in 2-D;
            shapes that do not broadcast to one 1-D shape; an instant outside
            the records under ``time.on_exhausted: stop``; a reader's refusal
            of a record the run's step at the instant reads.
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
        if self._ceiling is not None:
            nearest = find_nearest_nodes(self._mesh, state.lon, state.lat)
            tops, _ = tops_at(self._mesh, self._ceiling, state.lon, state.lat, nearest,
                              np.ones(n, dtype=bool))
            ice = state.z < tops
            u, v = np.where(ice, np.nan, u), np.where(ice, np.nan, v)
        return u, v

    def bed_depth(self, lon: Any, lat: Any, *, release_sec: float = 0.0) -> np.ndarray:
        """The depth of the bottom that bounds a particle of the run at points.

        The run keeps a particle at or above this depth:
        on a z-level mesh (FESOM2, HEALPix, FESOM 1.4) the bed of the cell
        that holds the point (:mod:`kelp.numerics.bed`: the element, the
        deepest of those that meet there; on HEALPix the pixel; outside the
        mesh the depth of the nearest node), and never below the
        deepest level of the mesh, where the layers of the data end; on a
        sigma mesh the column height ``H = max(depth + eta, Dmin)``
        at the point and the release instant, interpolated as the run's step
        interpolates it (``numerics.w_interp``), times ``1 - sigma[-1]``: the
        depth of the deepest interface of the mesh (``H`` itself unless
        ``mode.max_levels`` cut the levels above the bed); with velocities on the cell sides the
        floor of the cell that contains the point, the depth of its
        fractional level coordinate ``s = nlev`` (the top of its deepest wet
        level plus that level's thickness: the partial bottom cell's own
        thickness for ``shrunk`` partial cells), at and below which the run's
        velocity is zero (0 in a dry cell, NaN outside every cell); where the layers
        move, the floor below the moving surface at the release instant.  The point is taken as
        :meth:`velocity` takes it (rotated into the mesh frame, folded into a
        periodic window).

        Parameters
        ----------
        lon, lat : array_like
            Geographic positions (degrees), broadcast to one 1-D shape.
        release_sec : float
            The release offset (s), finite and >= 0 (only a sigma mesh and moving
            layers read the surface at its instant).

        Returns
        -------
        numpy.ndarray
            Depths (m, positive down), float64.

        Raises
        ------
        ValueError
            A 2-D run (no depth); a bad ``release_sec``; shapes that do not
            broadcast to one 1-D shape.
        """
        if self._ds is None:
            raise ValueError("FlowSampler: closed; valid: a sampler that is still open")
        if not self.three_d:
            raise ValueError("bed_depth: the run is 2-D (mode.Fdrift3D: false); valid: a "
                             "3-D run")
        r, t = self.release_instant(release_sec)
        try:
            lo, la = np.broadcast_arrays(np.asarray(lon, dtype=np.float64),
                                         np.asarray(lat, dtype=np.float64))
        except ValueError:
            raise ValueError(f"lon, lat: the shapes {np.shape(lon)}, {np.shape(lat)} do not "
                             "broadcast; valid: arrays of one 1-D shape, or scalars") from None
        if lo.ndim > 1:
            raise ValueError(f"lon, lat: broadcast to the shape {lo.shape}; valid: one 1-D "
                             "shape, or scalars")
        lo = np.array(np.atleast_1d(lo), dtype=np.float64)
        la = np.array(np.atleast_1d(la), dtype=np.float64)
        n = lo.shape[0]
        if n == 0:
            return np.empty(0, dtype=np.float64)
        mesh = self._mesh
        state = make_state(lo, la, np.zeros(n))
        state = _maybe_rotate_seeds(state, mesh)
        state = _apply_periodic_wrap(state, mesh, self._periodic[0], self._periodic[1],
                                     include_dormant=True)
        nn = find_nearest_nodes(mesh, state.lon, state.lat)
        if mesh.sides is not None:
            # the floor of the containing cell
            stretch = (None if mesh.sides.moving is None else self._bracket(r, t).a.stretch)
            return cell_floor(mesh, *find_containing_elements(mesh, state.lon, state.lat, nn),
                              stretch=stretch)
        if self._sigma:
            # the column the run's sigma step clamps a particle to, at the instant
            snap = self._bracket(r, t).a
            H = np.asarray(_sigma_col_H(mesh, state.lon, state.lat, nn, snap.eta,
                                        np.ones(n, dtype=bool), self._numerics.w_interp,
                                        self._numerics.Dmin), dtype=np.float64)
            # the deepest interface of the mesh, z = (1 - sigma[-1]) H: the bed itself
            # (sigma 0) unless mode.max_levels cut the levels above it, below which
            # the run reads the deepest kept layer (vertical_sigma.find_layer_sigma)
            s_last = float(np.asarray(mesh.sigma, dtype=np.float64)[-1])
            return (1.0 - s_last) * H if s_last != 0.0 else H
        depth = np.asarray(mesh.depth, dtype=np.float64)[nn]
        cell_bed = bed_of(mesh)
        if cell_bed is not None:
            beds, cells = beds_at(mesh, cell_bed, state.lon, state.lat, nn, np.ones(n, dtype=bool))
            depth = np.where(cells >= 0, beds, depth)
        return np.minimum(depth, float(np.asarray(mesh.z_levels, dtype=np.float64)[-1]))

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
