"""The init pass, the vertical column step and the post-step hook of a run with physics modules.

A run whose modules have an ``init_particles`` kernel gives each particle its
property values once, when it starts to move (:class:`InitStep`): at the start
of a fresh call for every particle already released, and in every step for
the particles that step releases.  A 3-D run whose vertical column step runs
(a ``vertical_velocity`` term or the ``A_z`` kick) moves the depth of every
``ALIVE`` particle after the integrator, before the periodic fold
(:class:`ColumnStep`): ``N_sub`` sub-steps of the ``A_z`` kick, the terms and
the boundary outcomes, then one status proposal for the resolver.  A 3-D
run whose modules have a ``post_step`` kernel calls those kernels in every
step after the periodic fold and the beaching hook, before the resolver
(:class:`PostStep`): for every particle the resolver does not ignore, with
the bounds of its end-of-step column at the folded position; each kernel
gives one more status proposal.

All three call the generated drivers of :mod:`kelp.backends.numba.hook_drivers`,
built once per run into the folder :func:`build_drivers` names (beside the
run's output).  ``kelp.backends`` is imported only inside the functions and
classes here, so importing this module loads no compiled backend.

A column term may read the solar time argument ``n_j2000`` of each sub-step
(:func:`kelp.engine.solar_time.days_since_j2000` of the sub-step's run-clock
time on the epoch and calendar of the forcing time axis, formed once per step
on the host) and the geographic position ``lon_geo``, ``lat_geo`` (the
post-step position un-rotated from the frame of ``mesh.rotation``); the
column step forms them only when a term reads them.

The column step keeps nothing between steps except the record monitor of the
``A_z`` field (which records it has checked), and the post-step hook keeps
nothing, so a resumed, sharded or threaded run gives the bytes of the uncut
run.
"""
from __future__ import annotations

import math
import warnings
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..api import Boundaries, Outcome
from ..core.particles import ParticleState, ParticleStatus, StatusReason
from .preflight import DEFAULT_AZ_GUARD_F, NO_EPOCH_TEXT, ColumnPlan, az_curvature_bound
from .status import IGNORE_PROPOSALS, NO_CHANGE, StatusProposal

__all__ = ["ColumnStep", "InitStep", "PostStep", "build_drivers", "hand_over_kick",
           "kernel_seeds", "make_post_step", "make_steps", "run_constants", "run_outcomes"]

_INIT = "init_particles"
_COLUMN = "vertical_velocity"
_SEED_COLUMN = "seed_column_"
#: the column inputs of the geographic position (the post-step position, un-rotated)
_GEO = ("lon_geo", "lat_geo")
#: the status of each non-default outcome (CLAMP_ALIVE keeps the particle ALIVE)
_OUTCOME_STATUS = {
    Outcome.TO_SURFACED: int(ParticleStatus.SURFACED),
    Outcome.TO_SETTLED: int(ParticleStatus.SETTLED),
    Outcome.TO_RETIRED: int(ParticleStatus.RETIRED),
}


def build_drivers(resolved, run_folder: Optional[Path]) -> Optional[Path]:
    """Write the init, column and post-step driver files of a preflighted run.

    The files of ``resolved.plan.init``, ``resolved.plan.column`` and
    ``resolved.plan.post`` go into
    :func:`~kelp.backends.numba.driver_gen.generated_dir` of ``run_folder``
    (``KELP_GENERATED_DIR``, else ``<run_folder>/kelp_generated``, else
    ``NUMBA_CACHE_DIR/kelp_generated``), created if absent; nothing is
    compiled here.

    Returns
    -------
    Path or None
        That folder; None (and nothing touched) when the run has no init
        driver, no running column step and no ``post_step`` kernel.

    Raises
    ------
    RuntimeError
        No folder, or the folder cannot be created or written.
    """
    plan = getattr(resolved, "plan", None)
    drivers = () if plan is None else (plan.init, plan.column, plan.post)
    if all(driver is None for driver in drivers):
        return None
    from kelp.backends.numba import driver_gen
    folder = driver_gen.generated_dir(run_folder)
    for driver in drivers:
        if driver is not None:
            source, fingerprint = driver[0], driver[1]
            driver_gen.build(source, fingerprint, folder=folder)
    return folder


# ---------------------------------------------------------------------------
# The run inputs of the drivers
# ---------------------------------------------------------------------------


def _module_seed(module, default_seed: int) -> int:
    """A module's seed: its own ``seed`` setting when set, else the diffusion seed."""
    seed = (module.config or {}).get("seed")
    return int(default_seed) if seed is None else int(seed)


def run_constants(resolved, layout) -> np.ndarray:
    """The float64 array of the run constants a driver's ``layout`` reads, in layout order.

    Each key ``"<module id>:<name>"`` is the value ``name`` of that module's
    ``Preflight.constants`` (``resolved.plan.constants``).
    """
    names = {m.module_id: m.name for m in resolved.modules}
    values = []
    for key in layout.constants:
        module_id, name = key.split(":", 1)
        values.append(float(resolved.plan.constants[names[int(module_id)]][name]))
    return np.asarray(values, dtype=np.float64)


def kernel_seeds(resolved, kernels, default_seed: int) -> Tuple[int, ...]:
    """The seed of each bound kernel: the seed of its module."""
    by_id = {m.module_id: m for m in resolved.modules}
    return tuple(_module_seed(by_id[k.module_id], default_seed) for k in kernels)


def _outcome_codes(outcome: Outcome, reason: StatusReason) -> Tuple[int, int, bool]:
    if outcome == Outcome.CLAMP_ALIVE:
        return int(ParticleStatus.ALIVE), int(StatusReason.NONE), False
    return _OUTCOME_STATUS[outcome], int(reason), True


def run_outcomes(resolved) -> Tuple[Tuple[int, int, bool], Tuple[int, int, bool]]:
    """``(top, bottom)``: the ``(status, reason, stop)`` of the run's outcome at the sea
    surface and at the bed (one writer each; ``clamp_alive`` when no module states one)."""
    top = bottom = Outcome.CLAMP_ALIVE
    for m in resolved.modules:
        bounds = m.optional.get("boundaries", Boundaries())
        if bounds.surface != Outcome.CLAMP_ALIVE:
            top = bounds.surface
        if bounds.bottom != Outcome.CLAMP_ALIVE:
            bottom = bounds.bottom
    return (_outcome_codes(top, StatusReason.SURFACE_HIT),
            _outcome_codes(bottom, StatusReason.BOTTOM_HIT))


def _release_g(state: ParticleState) -> np.ndarray:
    """``max(release step, 0)`` of every particle as uint64 (0 without release steps)."""
    if state.release_step is None:
        return np.zeros(state.n_particles, dtype=np.uint64)
    return np.maximum(np.asarray(state.release_step, dtype=np.int64), 0).astype(np.uint64)


def _particle_arrays(names: Sequence[str], state: ParticleState,
                     seed_columns: Mapping[int, np.ndarray],
                     geo: Optional[Mapping[str, np.ndarray]] = None) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for name in names:
        if name in ("z", "lon", "lat"):
            out[name] = np.ascontiguousarray(getattr(state, name), dtype=np.float64)
        elif name in _GEO:
            out[name] = geo[name]
        elif name.startswith(_SEED_COLUMN):
            out[name] = seed_columns[int(name[len(_SEED_COLUMN):])]
        else:
            out[name] = np.ascontiguousarray(state.extras[name], dtype=np.float64)
    return out


# ---------------------------------------------------------------------------
# The init pass
# ---------------------------------------------------------------------------


class InitStep:
    """The ``init_particles`` kernels of a run, applied to the particles of a mask.

    Parameters
    ----------
    plan : ColumnPlan
        The run's preflight (``plan.init`` is not None).
    folder : Path or None
        The folder of the generated drivers (None: ``generated_dir()``).
    seed_columns : mapping of int to float64 array
        Column ``k`` of the seed file (tiled for pulses) for every
        ``seed_column_<k>`` the kernels read.
    constants : float64 array
        The run constants of the layout (:func:`run_constants`).
    seeds : tuple of int
        One seed per kernel (:func:`kernel_seeds`).
    """

    def __init__(self, plan: ColumnPlan, folder: Optional[Path], *, seed_columns, constants,
                 seeds) -> None:
        from kelp.backends.numba.hook_drivers import InitDriver
        _source, _fp, layout, kernels = plan.init
        self.driver = InitDriver(kernels, layout, folder=folder)
        self._layout = layout
        self._seed_columns = dict(seed_columns or {})
        for name in layout.particle:
            if name.startswith(_SEED_COLUMN):
                k = int(name[len(_SEED_COLUMN):])
                if k not in self._seed_columns:
                    raise ValueError(f"seed_columns: the init kernels read {name}; valid: "
                                     f"seed_columns={{{k}: column {k} of the seed file}}")
        self._constants = np.asarray(constants, dtype=np.float64)
        self._seeds = tuple(seeds)

    def run(self, state: ParticleState, mask: np.ndarray, *, g: int, t: float, dt: float,
            time_dir: float, real_id: int, particle_offset: int) -> ParticleState:
        """``state`` with each init property written for the particles of ``mask``
        (the other particles keep their values); the same object when ``mask`` is empty."""
        mask = np.ascontiguousarray(mask, dtype=np.bool_)
        if not mask.any():
            return state
        n = state.n_particles
        for k, column in self._seed_columns.items():
            if np.shape(column) != (n,):
                raise ValueError(f"seed_columns[{k}]: {np.shape(column)[0] if np.ndim(column) else 0} "
                                 f"values for {n} particles; valid: one per particle")
        out = {name: np.array(state.extras[name], dtype=np.float64, copy=True)
               for name in self.driver.outputs}
        particle = _particle_arrays(self._layout.particle, state, self._seed_columns)
        self.driver(mask, pid_offset=int(particle_offset), release_g=_release_g(state), g=int(g),
                    real_id=int(real_id), t=float(t), dt=abs(float(dt)),
                    time_dir=float(time_dir), seeds=self._seeds or None,
                    consts=self._constants if self._constants.size else None,
                    particle=particle, out=out)
        return state.with_extras(**out)


# ---------------------------------------------------------------------------
# The vertical column step
# ---------------------------------------------------------------------------


def _sigma_bed(mesh, numerics, multistage: bool, state_pre, state, mask, *, vel, vel_next,
               dt_to_next, recon, step_len, sigma_eta_start, sigma_eta_end) -> np.ndarray:
    """The bed ``max(max(H, Dmin) - z0b_min, 0)`` of every particle's end-of-step column
    on a sigma mesh: ``H`` at the position and nearest node of ``state`` (``mask``; 1.0
    elsewhere) with the step's end surface (``recon`` only for a multi-stage integrator)."""
    from ..numerics.integrators import _sigma_col_H, _sigma_kick_col
    eta_end, w_interp = _sigma_kick_col(
        state_pre, vel, mesh, step_len, True, numerics.w_interp, vel_next, dt_to_next,
        recon if multistage else None, sigma_eta_end, sigma_eta_start)
    H = _sigma_col_H(mesh, state.lon, state.lat, state.nearest_node, eta_end, mask,
                     w_interp, numerics.Dmin)
    return np.maximum(np.maximum(H, float(numerics.Dmin)) - float(numerics.z0b_min), 0.0)


def hand_over_kick(diff_args):
    """The diffusion arguments of the step function of a run whose column step is active.

    The ``A_z`` kick moves into the column step: the step function gets
    ``az_enabled`` off.  The refusal of ``em``/``m1`` with ``A_z`` is made
    first, on the original arguments, as the step function made it before.
    None stays None.
    """
    if diff_args is None:
        return None
    from ..numerics.integrators import _reject_em_m1_az
    _reject_em_m1_az(diff_args)
    return diff_args._replace(az_enabled=False)


class ColumnStep:
    """The vertical column step of a run whose column step runs.

    Parameters
    ----------
    plan : ColumnPlan
        The run's preflight (``plan.column`` is not None).
    mesh : Mesh
    numerics : NumericsConfig
        ``w_interp``, ``Dmin``, ``z0b_min``, ``integrator``, ``dt`` and the
        ``diffusion`` block (``var_az``, ``az_guard_f``).
    folder : Path or None
        The folder of the generated drivers (None: ``generated_dir()``).
    file_times : float array or None
        The record times, named by the ``A_z`` record monitor.
    constants : float64 array
        The run constants of the layout (:func:`run_constants`).
    outcomes : ((int, int, bool), (int, int, bool))
        :func:`run_outcomes`.
    epoch : (str, str) or None
        ``(units, calendar)`` of the forcing time axis
        (:func:`kelp.readers.time_axis_epoch`): the run clock is seconds since
        that epoch.  Read only when a term reads ``n_j2000``.

    Raises
    ------
    ValueError
        A term reads ``n_j2000`` and ``epoch`` is None, or its calendar is
        not one :func:`kelp.engine.solar_time.calendar_mapping` maps.
    """

    def __init__(self, plan: ColumnPlan, mesh, numerics, folder: Optional[Path], *, file_times,
                 constants, outcomes, epoch: Optional[Tuple[str, str]] = None) -> None:
        from kelp.backends.numba.hook_drivers import ColumnDriver
        _source, _fp, layout, kernels = plan.column
        self.driver = ColumnDriver(kernels, layout, folder=folder)
        #: ``(units, calendar)`` of the solar time argument; None when no term reads it
        self._epoch = None
        if self.driver.reads_n_j2000:
            from .solar_time import calendar_mapping
            if epoch is None:
                raise ValueError(NO_EPOCH_TEXT)
            calendar_mapping(epoch[1])
            self._epoch = (str(epoch[0]), str(epoch[1]))
        #: the rotation matrix of the geographic position; None when no term reads it or the
        #: mesh is geographic
        self._geo = any(name in layout.particle for name in _GEO)
        self._rotation = None
        angles = getattr(mesh, "rotation_angles", None)
        if self._geo and angles is not None:
            from ..core.rotation import euler_matrix
            self._rotation = euler_matrix(*angles)
        self.plan = plan
        self._layout = layout
        self._constants = np.asarray(constants, dtype=np.float64)
        self._top, self._bottom = outcomes
        self._mesh = mesh
        self._numerics = numerics
        self._sigma = getattr(mesh, "vertical_coord", "zlevel") == "sigma"
        self._depth = np.ascontiguousarray(mesh.depth, dtype=np.float64)
        if self._sigma:
            self._z_levels = None
            self._z_top = 0.0
        else:
            self._z_levels = np.ascontiguousarray(mesh.z_levels, dtype=np.float64)
            self._z_top = float(self._z_levels[0])
        self._dt = abs(float(numerics.dt))
        self._multistage = numerics.integrator in ("rk2", "rk4")
        diffusion = numerics.diffusion
        f = getattr(diffusion, "az_guard_f", None)
        self._f = DEFAULT_AZ_GUARD_F if f is None else float(f)
        #: the A_z record monitor runs with the kick and an A_z field (z-level meshes)
        self.monitoring = bool(plan.kick and getattr(diffusion, "var_az", None)
                               and not self._sigma)
        self._file_times = None if file_times is None else np.asarray(file_times)
        self._checked: set = set()
        self._min_bound = math.inf
        self._max_share = 0.0

    def _kick(self, diff_args, vel):
        """``(kick, az_field, az_const)`` as the 1.3.1 kick decides them."""
        if diff_args is None or not diff_args.az_enabled:
            return False, None, 0.0
        az_field = getattr(vel, "az", None)
        az_const = float(diff_args.az_const)
        if az_const < 0.0:
            az_const = 0.0
        if az_field is None and diff_args.az_requires_field:
            raise ValueError(
                "diffusion.var_az is configured but the velocity payload "
                "carries no az field — refusing to silently fall back to "
                "az_const (check the reader / temporal-interp payload)")
        if az_field is None and az_const == 0.0:
            return False, None, 0.0
        if self._sigma and az_field is not None:
            raise ValueError(
                "diffusion.var_az is not supported on sigma meshes (v1) "
                "— use the constant az_const source instead")
        return True, az_field, az_const

    def _sigma_bed(self, state_pre, state, mask, *, vel, vel_next, dt_to_next, recon, step_len,
                   sigma_eta_start, sigma_eta_end) -> np.ndarray:
        """The bed ``max(max(H, Dmin) - z0b_min, 0)`` of every particle's end-of-step column."""
        return _sigma_bed(self._mesh, self._numerics, self._multistage, state_pre, state, mask,
                          vel=vel, vel_next=vel_next, dt_to_next=dt_to_next, recon=recon,
                          step_len=step_len, sigma_eta_start=sigma_eta_start,
                          sigma_eta_end=sigma_eta_end)

    def step(self, state_pre: ParticleState, state: ParticleState, *, vel, vel_next, dt_to_next,
             recon, step_len: float, sigma_eta_start, sigma_eta_end, diff_args, t_n: float,
             g: int, time_dir: float, real_id: int,
             particle_offset: int) -> Tuple[ParticleState, StatusProposal]:
        """One column step of the post-step ``state``.

        Returns the state with the new depths (every ``ALIVE`` particle; on
        sigma meshes also every ``SETTLED`` one, put on its bed of this
        step) and the proposal of the boundary outcomes.
        """
        kick, az_field, az_const = self._kick(diff_args, vel)
        alive = np.ascontiguousarray(state.status == ParticleStatus.ALIVE)
        nn = np.ascontiguousarray(state.nearest_node, dtype=np.int32)
        settled = None
        if self._sigma:
            settled = state.status == ParticleStatus.SETTLED
            z_bot = self._sigma_bed(state_pre, state, alive | settled, vel=vel, vel_next=vel_next,
                                    dt_to_next=dt_to_next, recon=recon, step_len=step_len,
                                    sigma_eta_start=sigma_eta_start, sigma_eta_end=sigma_eta_end)
        else:
            # the bed of each alive particle's column (the nearest node of the
            # post-step state); the driver reads no other entry
            z_bot = np.full(state.n_particles, self._z_top, dtype=np.float64)
            z_bot[alive] = np.maximum(self._depth[nn[alive]], self._z_top)
        z_bot = np.ascontiguousarray(z_bot, dtype=np.float64)
        has_field = bool(kick and az_field is not None)
        if diff_args is not None:
            seed, real, pid_offset, step_i = (diff_args.seed, diff_args.real_id,
                                              diff_args.pid_offset, diff_args.step_i)
        else:
            seed, real, pid_offset, step_i = (int(self._numerics.diffusion.seed), real_id,
                                              particle_offset, g)
        n_sub = self.plan.n_sub
        dt_sub = float(step_len) / n_sub
        n_j2000 = None
        if self._epoch is not None:
            # the instant of each sub-step, as the driver forms t_k
            from .solar_time import days_since_j2000
            times = float(t_n) + (np.arange(n_sub, dtype=np.float64) * dt_sub) * float(time_dir)
            n_j2000 = np.ascontiguousarray(days_since_j2000(times, *self._epoch),
                                           dtype=np.float64)
        z_out, status, reason = self.driver(
            alive, np.ascontiguousarray(state.z, dtype=np.float64), z_bot, nn, _release_g(state),
            pid_offset=int(pid_offset), seed=int(seed), real_id=int(real), g=int(step_i),
            t_n=float(t_n), time_dir=float(time_dir), dt=self._dt,
            dt_sub=dt_sub, n_sub=n_sub, kick=kick, zlevel=not self._sigma,
            has_field=has_field,
            az_field=np.ascontiguousarray(az_field, dtype=np.float64) if has_field else None,
            az_const=az_const, z_levels=self._z_levels if has_field else None,
            node_depth=self._depth if has_field else None, z_top=self._z_top,
            top=self._top, bottom=self._bottom,
            consts=self._constants if self._constants.size else None,
            particle=_particle_arrays(self._layout.particle, state, {},
                                      self._geo_position(state)),
            n_j2000=n_j2000)
        if settled is not None and settled.any():
            z_out[settled] = z_bot[settled]
        return state.replace(z=z_out), StatusProposal(status=status, reason=reason)

    def _geo_position(self, state: ParticleState) -> Optional[Dict[str, np.ndarray]]:
        """``lon_geo``, ``lat_geo`` of every particle: the post-step position, un-rotated from
        the mesh frame (the position itself on a geographic mesh); None when no term reads
        them."""
        if not self._geo:
            return None
        lon = np.ascontiguousarray(state.lon, dtype=np.float64)
        lat = np.ascontiguousarray(state.lat, dtype=np.float64)
        if self._rotation is not None:
            from ..core.rotation import unrotate_lonlat
            lon, lat = unrotate_lonlat(lon, lat, self._rotation)
            lon = np.ascontiguousarray(lon, dtype=np.float64)
            lat = np.ascontiguousarray(lat, dtype=np.float64)
        return {"lon_geo": lon, "lat_geo": lat}

    # -- the A_z record monitor -------------------------------------------

    def _record_name(self, index: int) -> str:
        if self._file_times is not None and 0 <= index < len(self._file_times):
            return f"the record at t = {float(self._file_times[index]):g} s"
        return f"record {index}"

    def visit_records(self, records: Sequence[Tuple[int, object]]) -> None:
        """Check the ``A_z`` field of each record not checked before.

        ``records`` are ``(record index, payload)`` pairs: the payloads of
        the records a step reads (never a blend of two).  Each record's
        bound (:func:`~kelp.engine.preflight.az_curvature_bound` with the
        nominal ``dt_sub``) is computed once; the first violation of a
        record warns (``RuntimeWarning``).  Never refuses, never changes
        ``N_sub``.
        """
        if not self.monitoring:
            return
        for index, payload in records:
            index = int(index)
            if index in self._checked:
                continue
            az = getattr(payload, "az", None)
            if az is None:
                continue
            self._checked.add(index)
            _timescale, bound, share = az_curvature_bound(az, self._z_levels, self._depth,
                                                          self._f, self.plan.dt_sub)
            self._min_bound = min(self._min_bound, bound)
            self._max_share = max(self._max_share, share)
            if share > 0.0:
                warnings.warn(
                    f"the A_z kick: dt_sub {self.plan.dt_sub:g} s exceeds f·min 1/|A_z''| = "
                    f"{bound:g} s (f {self._f:g}) at {share:.3%} of the wet interior "
                    f"interfaces of {self._record_name(index)}", RuntimeWarning, stacklevel=2)

    def summary_line(self) -> Optional[str]:
        """The end-of-run line of the ``A_z`` record monitor: the smallest bound and the
        largest share over the records checked (None when it checked none)."""
        if not self.monitoring or not self._checked:
            return None
        bound = f"{self._min_bound:g} s" if math.isfinite(self._min_bound) else "none (A_z linear)"
        return (f"  {'A_z records:':<19}{len(self._checked)} checked, min bound {bound} "
                f"(f {self._f:g}), largest share above it {self._max_share:.3%} "
                f"(dt_sub {self.plan.dt_sub:g} s)")


def make_steps(resolved, mesh, numerics, folder: Optional[Path], *, file_times,
               seed_columns, epoch: Optional[Tuple[str, str]] = None
               ) -> Tuple[Optional[InitStep], Optional[ColumnStep]]:
    """The :class:`InitStep` and :class:`ColumnStep` of a preflighted run (None for
    the one it does not have); ``epoch`` is ``(units, calendar)`` of the forcing time
    axis (:func:`kelp.readers.time_axis_epoch`), read by the column step only when a
    term reads ``n_j2000``."""
    plan = resolved.plan
    default_seed = int(numerics.diffusion.seed)
    init = column = None
    if plan.init is not None:
        layout, kernels = plan.init[2], plan.init[3]
        init = InitStep(plan, folder, seed_columns=seed_columns,
                        constants=run_constants(resolved, layout),
                        seeds=kernel_seeds(resolved, kernels, default_seed))
    if plan.column is not None:
        column = ColumnStep(plan, mesh, numerics, folder, file_times=file_times,
                            constants=run_constants(resolved, plan.column[2]),
                            outcomes=run_outcomes(resolved), epoch=epoch)
    return init, column


# ---------------------------------------------------------------------------
# The post-step hook
# ---------------------------------------------------------------------------


def _pairs_text(pairs) -> str:
    return ", ".join(f"({int(s)}, {int(r)})" for s, r in pairs) or "none"


class PostStep:
    """The ``post_step`` kernels of a run: one :class:`StatusProposal` per kernel.

    Parameters
    ----------
    plan : ColumnPlan
        The run's preflight (``plan.post`` is not None).
    mesh : Mesh
    numerics : NumericsConfig
        ``dt``, ``integrator``, ``w_interp``, ``Dmin`` and ``z0b_min``.
    folder : Path or None
        The folder of the generated drivers (None: ``generated_dir()``).
    constants : float64 array
        The run constants of the layout (:func:`run_constants`).
    seeds : tuple of int
        One seed per kernel (:func:`kernel_seeds`).
    proposals : tuple of (str, tuple of (int, int))
        Per kernel, its module's name and ``proposals()`` (the canonical
        pairs of the resolution).
    """

    def __init__(self, plan: ColumnPlan, mesh, numerics, folder: Optional[Path], *, constants,
                 seeds: Tuple[int, ...],
                 proposals: Tuple[Tuple[str, Tuple[Tuple[int, int], ...]], ...]) -> None:
        from kelp.backends.numba.hook_drivers import PostDriver
        _source, _fp, layout, kernels = plan.post
        self.driver = PostDriver(kernels, layout, folder=folder)
        self._layout = layout
        self._constants = np.asarray(constants, dtype=np.float64)
        self._seeds = tuple(seeds)
        self._proposals = tuple(proposals)
        #: the statuses the kernels may propose (their modules' ``proposals()``)
        self.statuses = frozenset(int(s) for _name, pairs in self._proposals for s, _r in pairs)
        if len(self._proposals) != len(self.driver.kernels):
            raise ValueError(f"proposals: {len(self._proposals)} given, one per kernel "
                             f"({len(self.driver.kernels)}) needed")
        self._names = tuple(getattr(k.spec.function, "__name__", repr(k.spec.function))
                            for k in self.driver.kernels)
        self._mesh = mesh
        self._numerics = numerics
        self._sigma = getattr(mesh, "vertical_coord", "zlevel") == "sigma"
        self._depth = np.ascontiguousarray(mesh.depth, dtype=np.float64)
        self._z_top = 0.0 if self._sigma else float(mesh.z_levels[0])
        self._dt = abs(float(numerics.dt))
        self._multistage = numerics.integrator in ("rk2", "rk4")
        self._ignore = np.array(sorted(IGNORE_PROPOSALS))

    def _z_bot(self, state: ParticleState, mask: np.ndarray, *, vel, vel_next, dt_to_next,
               recon, step_len, sigma_eta_start, sigma_eta_end) -> np.ndarray:
        """The bed of each particle's end-of-step column (the mask), raised to the top."""
        if self._sigma:
            bed = _sigma_bed(self._mesh, self._numerics, self._multistage, state, state, mask,
                             vel=vel, vel_next=vel_next, dt_to_next=dt_to_next, recon=recon,
                             step_len=step_len, sigma_eta_start=sigma_eta_start,
                             sigma_eta_end=sigma_eta_end)
            return np.ascontiguousarray(np.maximum(bed, self._z_top), dtype=np.float64)
        nn = np.asarray(state.nearest_node)
        z_bot = np.full(state.n_particles, self._z_top, dtype=np.float64)
        z_bot[mask] = np.maximum(self._depth[nn[mask]], self._z_top)
        return z_bot

    def _check(self, k: int, status: np.ndarray, reason: np.ndarray, z: Optional[np.ndarray],
               z_bot: np.ndarray) -> None:
        """Refuse a pair kernel ``k`` proposed that its module's ``proposals()`` does not list,
        then a fired ``SURFACED`` proposal whose depth is not ``z_top`` or a fired ``SETTLED``
        one whose depth is not the particle's ``z_bot`` (exactly the bound the kernel was
        given; no depth, ``z`` None or NaN, is refused too)."""
        fired = status != NO_CHANGE
        if not fired.any():
            return
        name, pairs = self._proposals[k]
        proposed = np.unique(np.stack([status[fired], reason[fired]], axis=1).astype(np.int64),
                             axis=0)
        allowed = {(int(s), int(r)) for s, r in pairs}
        for s, r in proposed.tolist():
            if (s, r) not in allowed:
                raise ValueError(f"modules.{name}: kernel {self._names[k]} proposed ({s}, {r}), "
                                 f"which is not among the module's proposals(); valid: "
                                 f"{_pairs_text(pairs)}")
        depth = np.full(status.shape, np.nan) if z is None else np.asarray(z, dtype=np.float64)
        bounds = ((int(ParticleStatus.SURFACED), np.full(status.shape, self._z_top),
                   "the sea surface z_top", "", "z_top"),
                  (int(ParticleStatus.SETTLED), z_bot, "the bed z_bot", " of the particle",
                   "z_bot"))
        for code, bound, where, whose, given in bounds:
            off = np.flatnonzero((status == code) & ~(depth == bound))
            if off.size:
                i = int(off[0])
                at = ("without a depth" if np.isnan(depth[i])
                      else f"at the depth {float(depth[i])!r} m")
                label = ParticleStatus(code).name.lower()
                raise ValueError(f"modules.{name}: kernel {self._names[k]} proposed {label} "
                                 f"{at}, not at {where} = {float(bound[i])!r} m{whose}; valid: a "
                                 f"{label} proposal returns the input {given} as its depth")

    def step(self, state: ParticleState, status0: np.ndarray, reason0: Optional[np.ndarray], *,
             vel, vel_next, dt_to_next, recon, step_len: float, sigma_eta_start, sigma_eta_end,
             t_n: float, g: int, time_dir: float, real_id: int,
             particle_offset: int) -> Tuple[StatusProposal, ...]:
        """The proposals of the kernels for the post-hook ``state`` (after the periodic fold).

        ``status0`` and ``reason0`` are each particle's status and reason at the
        step start, after release and expiry (``reason0`` None: zeros, as the
        post-hook reason when the state tracks none).  The kernels run for the
        particles whose post-hook status the resolver does not ignore; the
        others get ``NO_CHANGE``.

        Raises
        ------
        ValueError
            A kernel proposed a ``(status, reason)`` pair its module's
            ``proposals()`` does not list, ``SURFACED`` at a depth other
            than ``z_top`` or ``SETTLED`` at a depth other than the
            particle's ``z_bot``.
        """
        n = state.n_particles
        mask = np.ascontiguousarray(~np.isin(state.status, self._ignore))
        z_bot = self._z_bot(state, mask, vel=vel, vel_next=vel_next, dt_to_next=dt_to_next,
                            recon=recon, step_len=step_len, sigma_eta_start=sigma_eta_start,
                            sigma_eta_end=sigma_eta_end)
        zeros = np.zeros(n, dtype=np.int8)

        def codes(a):
            return zeros if a is None else np.ascontiguousarray(a, dtype=np.int8)

        outs = self.driver(
            mask, status0=codes(status0), reason0=codes(reason0), status=codes(state.status),
            reason=codes(state.failure_reason), z_top=self._z_top, z_bot=z_bot,
            release_g=_release_g(state), pid_offset=int(particle_offset),
            seeds=self._seeds or None, g=int(g), real_id=int(real_id), t=float(t_n),
            dt=self._dt, time_dir=float(time_dir),
            consts=self._constants if self._constants.size else None,
            particle=_particle_arrays(self._layout.particle, state, {}))
        proposals = []
        for k, (status, reason, z) in enumerate(outs):
            self._check(k, status, reason, z, z_bot)
            proposals.append(StatusProposal(status=status, reason=reason, z_override=z))
        return tuple(proposals)


def make_post_step(resolved, mesh, numerics, folder: Optional[Path]) -> Optional[PostStep]:
    """The :class:`PostStep` of a preflighted run; None when its plan has no ``post_step``
    driver (no module has a ``post_step`` kernel)."""
    plan = getattr(resolved, "plan", None)
    if plan is None or plan.post is None:
        return None
    layout, kernels = plan.post[2], plan.post[3]
    by_id = {m.module_id: m for m in resolved.modules}
    proposals = tuple((by_id[k.module_id].name,
                       tuple(by_id[k.module_id].optional.get("proposals", ())))
                      for k in kernels)
    return PostStep(plan, mesh, numerics, folder, constants=run_constants(resolved, layout),
                    seeds=kernel_seeds(resolved, kernels, int(numerics.diffusion.seed)),
                    proposals=proposals)
