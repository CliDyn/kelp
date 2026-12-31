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

A ``post_step`` kernel also runs in 2-D runs (where it reads no column bound),
and may read the geographic position, ``depth_nn`` (the depth of each
particle's nearest node; on a mesh with velocities on the cell sides and
levels, in 2-D too, the floor of its cell), ``bed_layer_dz`` (there, in 3-D: the
thickness of the lowest layer of that cell at the end of the step), ``bed_layer_share`` (on
sigma layers: its share of the water at the particle), the pure-ice arrays of the step (the ``ice``
mapping of :meth:`PostStep.step`) and the calendar inputs ``cal_md0``,
``cal_md``, ``cal_dyear`` (:func:`kelp.engine.solar_time.calendar_md` of the
step's start and end on the epoch and calendar of the forcing time axis);
its property writes come back from :meth:`PostStep.step` as arrays the loop
puts into the state.  Property inputs of every dtype reach a kernel as
float64 copies.

A kernel output for an ``int64`` property must be integral and of a magnitude
up to ``2**53``: the ``post_step``, ``update_state`` and ``post_resolve``
drivers cast it under that guard, :meth:`InitStep.run` checks and casts the
float64 output of an ``init_particles`` kernel on the host, and either stops
the run naming the module, the kernel, the property, the particle and the step.

A run whose modules have an ``update_state`` kernel runs Stage 2 of the step
(:class:`UpdateStep`) after activation, expiry and the init pass, before the
integrator: each kernel, in module order, for the particles of its
``KernelSpec.statuses``, with the step-start inputs (``t``, ``age``, the
position, ``status``, ``reason``, ``layer``/``layer_dz``/``on_bed`` of a 3-D run, the solar
time ``n_j2000`` at ``t``) and the held samples of the passive fields
(:func:`kelp.engine.velocity_terms.sample_passive`); its property writes come
back as arrays the loop puts into the state, with one "stored this step"
flag per ``restart=False`` property.  The same samples reach every sub-step of
the column step and the ``post_step`` kernels (``samples=`` of
:meth:`ColumnStep.step` and :meth:`PostStep.step`).

A run whose modules have a ``post_resolve`` kernel runs Stage 7b of the step
(:class:`ResolveStep`) right after the status resolution, before the clock
advance, the in-run statistics and the record: each kernel, in module order,
for every particle whose resolved pair of the previous step (the baseline,
taken at the top of the step body, before release and expiry) is not
``OUTSIDE``, ``EXPIRED`` or ``RETIRED`` and whose resolved status of this step
is not ``NOT_RELEASED``; it reads the baseline, the step-start pair and the
resolved pair, and its property writes come back as arrays the loop puts into
the state.

The column step, the post-step hook and the update step keep nothing between
steps, so a resumed, sharded or threaded run gives the bytes of the uncut run.
"""
from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..api import HOOK_INPUTS, Boundaries, Outcome
from ..core.particles import ParticleState, ParticleStatus, StatusReason
from ..numerics.az_substeps import az_columns
from ..numerics.bed import bed_of, beds_at, shallowest_around
from .preflight import NO_CALENDAR_EPOCH_TEXT, NO_EPOCH_TEXT, ColumnPlan
from .status import IGNORE_PROPOSALS, NO_CHANGE, StatusProposal

__all__ = ["ColumnStep", "FieldLock", "InitStep", "LockStep", "PostStep", "ResolveStep",
           "UpdateStep", "build_drivers", "hand_over_kick", "kernel_seeds", "make_add_drivers",
           "make_field_lock", "make_lock_step", "make_post_step", "make_resolve_step", "make_steps",
           "make_update_step", "run_constants", "run_outcomes"]

_INIT = "init_particles"
_COLUMN = "vertical_velocity"
_SEED_COLUMN = "seed_column_"
#: the layout prefixes of a field sample and its validity (hook_drivers.field_key / field_ok_key)
_FIELD_PREFIXES = ("field:", "field_ok:")
#: the update_state inputs of the step-start layer (3-D z-level runs)
_LAYERS = ("layer", "layer_dz")
#: the update_state input "the particle is at or below the bed" (3-D z-level runs)
_ON_BED = "on_bed"
#: the input of the column and the update step that says who is below an ice shelf
_UNDER_ICE = "under_ice"
#: the column inputs of the geographic position (the post-step position, un-rotated)
_GEO = ("lon_geo", "lat_geo")
#: the post_step ice inputs (from the ``ice`` mapping of PostStep.step): the pure-ice eight,
#: the end-of-step all-masked flag and the thickness
_ICE = ("ice_conc", "ice_conc_ok", "ice_conc0", "ice_conc0_ok", "ice_speed", "ice_all_masked",
        "ice_outside", "coastal", "ice_end_all_masked", "ice_thick", "ice_thick_ok",
        "ice_thick0", "ice_thick0_ok")
#: the post_step inputs the step loop forms (the ``step_inputs`` mapping of PostStep.step)
_STEP = ("u_start", "v_start", "eta_nn", "held", "slid")
#: the velocity_lock inputs of the ice thickness at a stage (arguments of FieldLock.stage)
_LOCK_THICK = ("lock_thick", "lock_thick_ok")
#: the post_resolve inputs of the ice source (the ``ice`` mapping of ResolveStep.run)
_RESOLVE_ICE = tuple(name for name in HOOK_INPUTS["post_resolve"] if name.startswith("ice_"))
#: the statuses whose particle a post_resolve kernel no longer books (the baseline's)
_RESOLVE_DONE = (int(ParticleStatus.OUTSIDE), int(ParticleStatus.EXPIRED),
                 int(ParticleStatus.RETIRED))
#: the post_step calendar inputs
_CALENDAR = ("cal_md0", "cal_md", "cal_dyear")
#: the status of each non-default outcome (CLAMP_ALIVE keeps the particle ALIVE)
_OUTCOME_STATUS = {
    Outcome.TO_SURFACED: int(ParticleStatus.SURFACED),
    Outcome.TO_SETTLED: int(ParticleStatus.SETTLED),
    Outcome.TO_RETIRED: int(ParticleStatus.RETIRED),
}


def build_drivers(resolved, run_folder: Optional[Path]) -> Optional[Path]:
    """Write the init, column, post-step, update, velocity_add, post_resolve and velocity_lock
    driver files of a preflighted run.

    The files of ``resolved.plan.init``, ``resolved.plan.column``,
    ``resolved.plan.post``, ``resolved.plan.update``, ``resolved.plan.resolve``,
    ``resolved.plan.lock`` and each of ``resolved.plan.add`` go into
    :func:`~kelp.backends.numba.driver_gen.generated_dir` of ``run_folder``
    (``KELP_GENERATED_DIR``, else ``<run_folder>/kelp_generated``, else
    ``NUMBA_CACHE_DIR/kelp_generated``), created if absent; nothing is
    compiled here.

    Returns
    -------
    Path or None
        That folder; None (and nothing touched) when the run has no init
        driver, no running column step, no ``post_step``, no ``update_state``,
        no ``velocity_add``, no ``post_resolve`` and no ``velocity_lock`` kernel.

    Raises
    ------
    RuntimeError
        No folder, or the folder cannot be created or written.
    """
    plan = getattr(resolved, "plan", None)
    drivers = () if plan is None else ((plan.init, plan.column, plan.post)
                                       + tuple(getattr(plan, "add", None) or ())
                                       + (getattr(plan, "update", None),
                                          getattr(plan, "resolve", None),
                                          getattr(plan, "lock", None)))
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


def make_add_drivers(resolved, folder: Optional[Path]) -> Tuple[Tuple[object, np.ndarray], ...]:
    """``(driver, constants)`` of each ``velocity_add`` kernel of a preflighted run, in
    module order: the ``AddDriver`` built from ``resolved.plan.add`` (its file in
    ``folder``, :func:`build_drivers`) and the float64 run constants its layout reads
    (:func:`run_constants`).  Empty without such a kernel.  The tuples feed
    ``VelocityTerms(adds=..., constants=...)``
    (:mod:`kelp.engine.velocity_terms`)."""
    plan = resolved.plan
    if plan is None or not getattr(plan, "add", None):
        return ()
    from kelp.backends.numba.hook_drivers import AddDriver
    out = []
    for _source, _fp, layout, kernels in plan.add:
        out.append((AddDriver(kernels, layout, folder=folder), run_constants(resolved, layout)))
    return tuple(out)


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


def _sample_arrays(samples) -> Dict[str, np.ndarray]:
    """The layout keys of held samples: ``field:<mid>:<role>`` and ``field_ok:<mid>:<role>``
    of every ``(stream, module_id, role) -> (field, ok)`` entry."""
    out: Dict[str, np.ndarray] = {}
    for (_stream, mid, role), (field, ok) in (samples or {}).items():
        out[f"field:{int(mid)}:{role}"] = np.ascontiguousarray(field, dtype=np.float64)
        out[f"field_ok:{int(mid)}:{role}"] = np.ascontiguousarray(ok, dtype=np.float64)
    return out


def _particle_arrays(names: Sequence[str], state: ParticleState,
                     seed_columns: Mapping[int, np.ndarray],
                     geo: Optional[Mapping[str, np.ndarray]] = None,
                     extra: Optional[Mapping[str, np.ndarray]] = None,
                     samples=None) -> Dict[str, np.ndarray]:
    """The float64 arrays of the layout ``names``: positions, the geographic position
    (``geo``), seed columns, the arrays of ``extra`` (``depth_nn``, the pure-ice arrays and
    the step inputs of the post step, ``reason`` and ``layer``/``layer_dz``/``on_bed`` of the
    update step, ``under_ice``), the field samples of
    ``samples`` (``(stream, module_id, role) -> (field, ok)``, the held Stage-2 samples,
    under ``field:<mid>:<role>`` / ``field_ok:<mid>:<role>``) and properties (a float64 copy
    of any dtype).

    Raises
    ------
    ValueError
        The layout reads a field sample that ``samples`` does not give.
    """
    out: Dict[str, np.ndarray] = {}
    fields = None
    for name in names:
        if name.startswith(_FIELD_PREFIXES):
            if fields is None:
                fields = _sample_arrays(samples)
            if name not in fields:
                raise ValueError(f"samples: the kernels read the field sample {name!r}, which "
                                 "samples does not give; valid: the Stage-2 samples of the run "
                                 "(kelp.engine.velocity_terms.sample_passive)")
            out[name] = fields[name]
        elif name in ("z", "lon", "lat"):
            out[name] = np.ascontiguousarray(getattr(state, name), dtype=np.float64)
        elif name in _GEO:
            out[name] = geo[name]
        elif extra is not None and name in extra:
            out[name] = extra[name]
        elif name == _UNDER_ICE:            # a run without an ice shelf
            out[name] = np.zeros(state.n_particles)
        elif name.startswith(_SEED_COLUMN):
            out[name] = seed_columns[int(name[len(_SEED_COLUMN):])]
        else:
            out[name] = np.ascontiguousarray(state.extras[name], dtype=np.float64)
    return out


def _ice_above(under_ice: Optional[np.ndarray]) -> Dict[str, np.ndarray]:
    """The kernel input ``under_ice`` (0/1) from the particles below an ice shelf; empty in a run
    without one."""
    return {} if under_ice is None else {
        _UNDER_ICE: np.ascontiguousarray(under_ice, dtype=np.float64)}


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
    z_top : float
        The depth of the sea surface (0.0 in 2-D, ``mesh.z_levels[0]`` on a
        z-level mesh): the depth of a particle given the initial status
        ``SURFACED``.  Read only with a kernel that gives the initial status.
    initial : tuple of (int, int)
        The ``(status, reason)`` pairs of the modules' ``initial_pairs()``
        (``ResolvedModules.initial``); every pair the kernel gives must be
        among them.
    writer : str
        The name of the module whose kernel gives the initial status (named by
        the refusal of a pair outside ``initial``).
    module_of : mapping of int to str, or None
        Module id -> module name, for the refusal of a value an ``int64``
        property cannot hold (None: the refusal gives the id).

    With a kernel that gives the initial status (a module that writes
    ``status.initial``), :meth:`run` sets ``status`` and ``failure_reason``
    of the ``ALIVE`` particles of its mask from the kernel's codes and puts
    those it makes ``SURFACED`` on ``z_top``; the release variables keep
    the seed's values.  Without one, :meth:`run` writes properties only.
    """

    def __init__(self, plan: ColumnPlan, folder: Optional[Path], *, seed_columns, constants,
                 seeds, z_top: float = 0.0, initial: Sequence[Tuple[int, int]] = (),
                 writer: str = "", module_of: Optional[Mapping[int, str]] = None) -> None:
        from kelp.backends.numba.hook_drivers import InitDriver
        _source, _fp, layout, kernels = plan.init
        self.driver = InitDriver(kernels, layout, folder=folder)
        self._z_top = float(z_top)
        self._initial = tuple((int(s), int(r)) for s, r in initial)
        self._writer = str(writer)
        self._module_of = dict(module_of or {})
        k = self.driver.status_kernel
        self._status_fn = (None if k is None else
                           getattr(self.driver.kernels[k].spec.function, "__name__",
                                   repr(self.driver.kernels[k].spec.function)))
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
            time_dir: float, real_id: int, particle_offset: int,
            tops: Optional[np.ndarray] = None) -> ParticleState:
        """``state`` with each init property written for the particles of ``mask``
        (the other particles keep their values) and, with a kernel that gives the
        initial status, the status, reason and depth of the ``ALIVE`` particles of
        ``mask`` set (see the class); the same object when ``mask`` is empty.  The
        input state's arrays are never written (convention 4).

        The driver writes every output as float64.  An output of an ``int64``
        property is checked for the particles of ``mask`` before it is cast
        (a cast first would cut 2.5 to 2 unseen).

        ``tops`` (a run with particles below the base of an ice shelf) is that base at each
        particle, 0 in the open sea: a particle that would start at the surface starts ``ALIVE``
        on the base instead.

        Raises
        ------
        ValueError
            The kernel gave a ``(status, reason)`` pair that is not among the
            modules' ``initial_pairs()``, naming the module, the kernel and the
            pair; or a value for an ``int64`` property that is not integral or
            beyond ``2**53`` (the smallest such particle; the first output in
            the kernels' order when it has two).
        """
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
        codes = self.driver(mask, pid_offset=int(particle_offset), release_g=_release_g(state),
                            g=int(g), real_id=int(real_id), t=float(t), dt=abs(float(dt)),
                            time_dir=float(time_dir), seeds=self._seeds or None,
                            consts=self._constants if self._constants.size else None,
                            particle=particle, out=out)
        state = state.with_extras(**self._cast_int64(state, mask, out, g=g,
                                                     particle_offset=particle_offset))
        if codes is None:
            return state
        return self._initial_state(state, mask, *codes, tops)

    def _cast_int64(self, state: ParticleState, mask: np.ndarray, out: Dict[str, np.ndarray], *,
                    g: int, particle_offset: int) -> Dict[str, np.ndarray]:
        """``out`` with each output of an ``int64`` property checked over ``mask``, then cast
        into a copy of the property (the other particles keep their value bit for bit)."""
        names = [name for name in out if state.extras[name].dtype == np.int64]
        if not names:
            return out
        from kelp.backends.numba.hook_drivers import check_int64_flags, int64_refused
        writers = {name: kernel for kernel in self.driver.kernels for name in names
                   if name in kernel.spec.outputs}
        check_int64_flags(writers, names, [mask & int64_refused(out[name]) for name in names],
                          [out[name] for name in names], pid_offset=particle_offset, g=g,
                          module_of=self._module_of)
        cast = dict(out)
        for name in names:
            cast[name] = np.array(state.extras[name], dtype=np.int64, copy=True)
            cast[name][mask] = out[name][mask].astype(np.int64)
        return cast

    def _initial_state(self, state: ParticleState, mask: np.ndarray, out_status: np.ndarray,
                       out_reason: np.ndarray, tops: Optional[np.ndarray] = None
                       ) -> ParticleState:
        """``state`` with the kernel's codes applied to the ``ALIVE`` particles of ``mask``
        (a particle the start pass finds in another status keeps it) and ``z = z_top``
        where the new status is ``SURFACED``; under an ice shelf (``tops`` > 0) there is no
        surface, such a particle, unless it is an iceberg, stays ``ALIVE`` with ``z = tops``.
        New arrays, the input's unchanged."""
        apply = mask & (np.asarray(state.status) == ParticleStatus.ALIVE)
        if not apply.any():
            return state
        given = np.unique(np.stack([out_status[apply], out_reason[apply]], axis=1)
                          .astype(np.int64), axis=0)
        allowed = set(self._initial)
        for s, r in given.tolist():
            if (s, r) not in allowed:
                raise ValueError(f"modules.{self._writer}: kernel {self._status_fn} gave the "
                                 f"initial state ({s}, {r}), which is not among the module's "
                                 f"initial_pairs(); valid: {_pairs_text(self._initial)}")
        status = np.array(state.status, copy=True)
        status[apply] = out_status[apply].astype(status.dtype)
        reason = (np.zeros(state.n_particles, dtype=np.int8) if state.failure_reason is None
                  else np.array(state.failure_reason, copy=True))
        reason[apply] = out_reason[apply].astype(reason.dtype)
        below = None
        if tops is not None:
            below = (apply & (tops > 0.0) & (status == ParticleStatus.SURFACED)
                     & (reason != int(StatusReason.ICEBERG)))
            status[below], reason[below] = ParticleStatus.ALIVE, StatusReason.NONE
        changes = {"status": status, "failure_reason": reason}
        if state.z is not None:
            z = np.array(state.z, dtype=np.float64, copy=True)
            z[apply & (status == ParticleStatus.SURFACED)] = self._z_top
            if below is not None:
                z[below] = tops[below]
            changes["z"] = z
        return state.replace(**changes)


# ---------------------------------------------------------------------------
# The vertical column step
# ---------------------------------------------------------------------------


def _sigma_column(mesh, numerics, multistage: bool, state_pre, state, mask, *, vel, vel_next,
                  dt_to_next, recon, step_len, sigma_eta_start, sigma_eta_end
                  ) -> Tuple[np.ndarray, np.ndarray]:
    """The bed ``max(H - z0b_min, 0)`` and the height ``H``, at least ``Dmin``, of every
    particle's end-of-step column on a sigma mesh: ``H`` at the position and nearest node of
    ``state`` (``mask``; 1.0 elsewhere) with the step's end surface (``recon`` only for a
    multi-stage integrator)."""
    from ..numerics.integrators import _sigma_col_H, _sigma_kick_col
    eta_end, w_interp = _sigma_kick_col(
        state_pre, vel, mesh, step_len, True, numerics.w_interp, vel_next, dt_to_next,
        recon if multistage else None, sigma_eta_end, sigma_eta_start)
    H = _sigma_col_H(mesh, state.lon, state.lat, state.nearest_node, eta_end, mask,
                     w_interp, numerics.Dmin)
    H = np.maximum(H, float(numerics.Dmin))
    return np.maximum(H - float(numerics.z0b_min), 0.0), H


def _on_the_bed(state: ParticleState) -> np.ndarray:
    """The ``SETTLED`` particles that lie on the bed: not a berg aground, which stays at the surface."""
    settled = state.status == ParticleStatus.SETTLED
    if state.failure_reason is not None:
        settled &= state.failure_reason != int(StatusReason.GROUNDED)
    return settled


def _sigma_bed(*args, **kw) -> np.ndarray:
    """The bed of :func:`_sigma_column`."""
    return _sigma_column(*args, **kw)[0]


def _surface_depth(mesh) -> float:
    """The depth of the sea surface: the first interface of z-levels, else 0."""
    return float(mesh.z_levels[0]) if getattr(mesh, "vertical_coord", "zlevel") == "zlevel" else 0.0


def _zlevel_bed(mesh, state: ParticleState, nn: np.ndarray, mask: np.ndarray, z_top: float,
                stretch=None, *, bed=None, elem: Optional[np.ndarray] = None) -> np.ndarray:
    """The bed (m) at which the column step holds each particle of ``mask`` on a z-level mesh, not
    above ``z_top`` (``z_top`` outside ``mask``).

    It is that of the cell of the particle (:func:`kelp.numerics.bed.beds_at` with ``bed``, the
    :class:`~kelp.numerics.bed.CellBed` of the mesh); outside every element the depth of the
    nearest node ``nn``.  ``elem``: the elements where they are known (-1: searched).  With
    velocities on the cell sides :func:`kelp.numerics.side_velocity.module_bed`, at the instant of
    ``stretch`` (moving layers).

    On an edge between two beds a particle above both has the bed of the element found, one below
    that the deepest.  One exactly on the bed of the element found was put there, and stays."""
    if mesh.sides is not None:
        from ..numerics.side_velocity import module_bed
        return module_bed(mesh, state.lon, state.lat, nn, mask, z_top, stretch, state.z)
    beds = beds_at(mesh, bed, state.lon, state.lat, nn, mask, elem=elem,
                   z=np.nextafter(state.z, -np.inf))[0]
    out = np.full(state.n_particles, z_top, dtype=np.float64)
    at = np.flatnonzero(mask)
    beds = np.where(np.isfinite(beds[at]), beds[at], np.asarray(mesh.depth)[nn[at]])
    out[at] = np.maximum(beds, z_top)
    return out


def _bed_layer(mesh, state: ParticleState, mask: np.ndarray, stretch=None) -> np.ndarray:
    """The thickness (m) of the lowest layer in the containing cell of each particle of ``mask``
    (:func:`kelp.numerics.side_velocity.module_bed_layer`), at the instant of ``stretch``."""
    from ..numerics.side_velocity import module_bed_layer
    return module_bed_layer(mesh, state.lon, state.lat, np.asarray(state.nearest_node), mask,
                            stretch, state.z)


def _bed_share(mesh, state: ParticleState, mask: np.ndarray) -> np.ndarray:
    """The share of the water that the lowest layer of a sigma mesh has at each particle of
    ``mask``."""
    if mesh.sigma_nodes is None:
        return np.full(state.n_particles, abs(float(mesh.sigma[-2]) - float(mesh.sigma[-1])))
    from ..numerics.sigma_nodes import columns_at, layer
    columns = columns_at(mesh, state.lon, state.lat, state.nearest_node, mask)
    return layer(mesh, columns, np.ones(state.n_particles))[1]


def _water_at_rest(mesh, state: ParticleState, on: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The containing cell of the particles ``on`` (indices; 0 outside every cell) and the depth of
    its water at rest (m; 0 on land and outside every cell).  The true depth, also where the floor
    of a partial cell is counted lower (``cell_metres`` ``"porous"``)."""
    from ..core.mesh import find_containing_elements
    e, ok = find_containing_elements(mesh, state.lon[on], state.lat[on],
                                     np.asarray(state.nearest_node)[on])
    e = np.where(ok, e, 0)
    return e, mesh.sides.vertical.floor(e, np.where(ok, mesh.sides.cell_levels[e], 0), true=True)


def cell_elevation(mesh, state: ParticleState, mask: np.ndarray, stretch) -> np.ndarray:
    """The elevation of the sea surface (m) over the particles of ``mask`` that moving layers
    give, ``(J - 1)`` times the depth of the containing cell at rest: with ``depth_nn``, the
    depth at rest, it adds up to the depth of the water now.  0 outside ``mask``, on land and
    outside every cell."""
    eta = np.zeros(state.n_particles, dtype=np.float64)
    on = np.flatnonzero(mask & (np.asarray(state.nearest_node) >= 0))
    e, rest = _water_at_rest(mesh, state, on)
    eta[on] = (stretch[e] - 1.0) * rest
    return eta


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
        ``w_interp``, ``Dmin``, ``z0b_min``, ``integrator``, ``dt`` and
        ``diffusion.seed``.
    folder : Path or None
        The folder of the generated drivers (None: ``generated_dir()``).
    constants : float64 array
        The run constants of the layout (:func:`run_constants`).
    outcomes : ((int, int, bool), (int, int, bool))
        :func:`run_outcomes`.
    epoch : (str, str) or None
        ``(units, calendar)`` of the forcing time axis
        (:func:`kelp.readers.time_axis_epoch`): the run clock is seconds since
        that epoch.  Read when a term reads ``n_j2000``.

    Raises
    ------
    ValueError
        A term reads ``n_j2000`` and ``epoch`` is None, or its calendar is
        not one :func:`kelp.engine.solar_time.calendar_mapping` maps.
    """

    def __init__(self, plan: ColumnPlan, mesh, numerics, folder: Optional[Path], *,
                 constants, outcomes, epoch: Optional[Tuple[str, str]] = None) -> None:
        from kelp.backends.numba.hook_drivers import ColumnDriver
        _source, _fp, layout, kernels = plan.column
        self.driver = ColumnDriver(kernels, layout, folder=folder, stretch=plan.kick_stretch,
                                   tops=plan.tops)
        #: the least stretch the sub-steps were chosen for; None: no module asked, or told
        self._least = plan.dz_min_stretch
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
        self._rotation = _rotation_of(mesh, self._geo)
        self.plan = plan
        self._layout = layout
        self._constants = np.asarray(constants, dtype=np.float64)
        self._top, self._bottom = outcomes
        self._mesh = mesh
        self._numerics = numerics
        self._sigma = getattr(mesh, "vertical_coord", "zlevel") == "sigma"
        #: the beds of the cells; None on a sigma mesh and with velocities on the cell sides
        self._bed = bed_of(mesh)
        #: the interfaces of a field of A_z, on a sigma mesh on the axis ``1 - sigma``; None where
        #: the run can have none
        self._z_levels = None
        if plan.kick_stretch or not self._sigma:
            self._z_levels = np.ascontiguousarray(az_columns(mesh)[0], dtype=np.float64)
        self._z_top = _surface_depth(mesh)
        self._dt = abs(float(numerics.dt))
        self._multistage = numerics.integrator in ("rk2", "rk4")

    def _kick(self, diff_args, vel):
        """``(kick, az_field, az_const)`` as the core kick decides them."""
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
        return True, az_field, az_const

    def step(self, state_pre: ParticleState, state: ParticleState, *, vel, vel_next, dt_to_next,
             recon, step_len: float, sigma_eta_start, sigma_eta_end, diff_args, t_n: float,
             g: int, time_dir: float, real_id: int,
             particle_offset: int, samples=None, stretch_end=None,
             tops: Optional[np.ndarray] = None, under_ice: Optional[np.ndarray] = None,
             elem: Optional[np.ndarray] = None) -> Tuple[ParticleState, StatusProposal]:
        """One column step of the post-step ``state``.

        ``samples`` are the held Stage-2 samples of the step
        (``(stream, module_id, role) -> (field, ok)``): every sub-step reads
        the step-start sample; required when a term reads a field.
        ``stretch_end`` (moving layers) is the stretch of the cells at the
        end of the step: the columns are those of that instant.
        ``tops`` (needed with ``plan.tops``) is the base of the ice shelf above
        each particle after the step, 0 in the open sea: its column begins there,
        and it stays ``ALIVE`` where it reaches it.  ``under_ice`` (0/1) is the
        input of that name, at the step start.  ``elem`` (z-levels with velocities on nodes
        or elements) are the elements of the particles after the step, -1 or None: searched.

        Returns the state with the new depths (every ``ALIVE`` particle; on
        sigma meshes and with moving layers also every ``SETTLED`` one, put
        on its bed of this step; one that is ``GROUNDED`` stays at the
        surface) and the proposal of the boundary outcomes.
        """
        kick, az_field, az_const = self._kick(diff_args, vel)
        alive = np.ascontiguousarray(state.status == ParticleStatus.ALIVE)
        z_in = state.z
        nn = np.ascontiguousarray(state.nearest_node, dtype=np.int32)
        settled = stretch = None
        if self._sigma:
            settled = _on_the_bed(state)
            z_bot, height = _sigma_column(
                self._mesh, self._numerics, self._multistage, state_pre, state, alive | settled,
                vel=vel, vel_next=vel_next, dt_to_next=dt_to_next, recon=recon, step_len=step_len,
                sigma_eta_start=sigma_eta_start, sigma_eta_end=sigma_eta_end)
            if self.driver.takes_stretch:
                # a field A_z lives on layers at rest on 1 - sigma, stretched by this height
                stretch = np.ascontiguousarray(height, dtype=np.float64)
        elif self._mesh.sides is not None:
            # the column is the cell that holds the particle at the end of the step; its
            # bed is that of _zlevel_bed.  A kick starts inside the column: without Kh the
            # step function did not know of it (hand_over_kick) and left the depth alone
            from ..numerics.side_velocity import (SideColumn, into_column, side_column,
                                                  side_column_at)
            column = side_column_at(self._mesh, state.lon, state.lat, nn, alive, self._z_top,
                                    stretch_end, state.z)
            if stretch_end is not None:
                # no step has moved a settled particle: its depth is that of the start of the step
                settled = _on_the_bed(state)
                at = side_column_at(self._mesh, state.lon, state.lat, nn, settled, self._z_top,
                                    vel.stretch, state.z)
                rest = side_column(self._mesh, at.cell, at.wet, self._z_top, stretch_end)
                column = SideColumn(*(np.where(settled, new, old)
                                      for new, old in zip(rest, column)))
                settled &= column.wet
                if self._least is not None:
                    self._tell_thinner(column.stretch[alive & column.wet])
            z_bot, nn, stretch = column.bed, column.cell, column.stretch
            if kick:
                z_in = into_column(z_in, column, self._z_top)
        else:
            # the bed of each alive particle's column; the driver reads no other entry
            z_bot = _zlevel_bed(self._mesh, state, nn, alive, self._z_top, bed=self._bed, elem=elem)
            if tops is not None:
                z_bot = np.maximum(z_bot, tops)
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
            alive, np.ascontiguousarray(z_in, dtype=np.float64), z_bot, nn, _release_g(state),
            pid_offset=int(pid_offset), seed=int(seed), real_id=int(real), g=int(step_i),
            t_n=float(t_n), time_dir=float(time_dir), dt=self._dt,
            dt_sub=dt_sub, n_sub=n_sub, kick=kick, zlevel=not self._sigma,
            has_field=has_field,
            az_field=np.ascontiguousarray(az_field, dtype=np.float64) if has_field else None,
            az_const=az_const, z_levels=self._z_levels if has_field else None,
            z_top=self._z_top,
            top=self._top, bottom=self._bottom,
            consts=self._constants if self._constants.size else None,
            particle=_particle_arrays(self._layout.particle, state, {},
                                      self._geo_position(state), _ice_above(under_ice),
                                      samples=samples),
            n_j2000=n_j2000,
            stretch=stretch if has_field or self.driver.takes_stretch else None, tops=tops)
        if settled is not None and settled.any():
            z_out[settled] = z_bot[settled]
        return state.replace(z=z_out), StatusProposal(status=status, reason=reason)

    def _tell_thinner(self, stretch: np.ndarray) -> None:
        """One warning in a run, at the first particles whose layers are more than 5 % thinner than
        those the sub-steps were chosen for."""
        if stretch.size and stretch.min() < 0.95 * self._least:
            warnings.warn(
                f"moving layers: particles are where the layers are {stretch.min():.3g} times as "
                f"thick as at rest, thinner than in the records looked at before the run "
                f"({self._least:.3g}); the number of sub-steps was chosen for those and may be too "
                f"small there: a shorter numerics.dt gives more", UserWarning, stacklevel=2)
            self._least = None

    def _geo_position(self, state: ParticleState) -> Optional[Dict[str, np.ndarray]]:
        """``lon_geo``, ``lat_geo`` of every particle: the post-step position, un-rotated from
        the mesh frame (the position itself on a geographic mesh); None when no term reads
        them."""
        if not self._geo:
            return None
        return _geo_position(state, self._rotation)


def _rotation_of(mesh, reads_geo: bool):
    """The rotation matrix of the geographic position: None when nothing reads it or the mesh
    is geographic."""
    angles = getattr(mesh, "rotation_angles", None)
    if not reads_geo or angles is None:
        return None
    from ..core.rotation import euler_matrix
    return euler_matrix(*angles)


def _geo_position(state: ParticleState, rotation) -> Dict[str, np.ndarray]:
    """``lon_geo``, ``lat_geo``: the position of ``state`` un-rotated by ``rotation`` (the
    position itself when ``rotation`` is None)."""
    lon = np.ascontiguousarray(state.lon, dtype=np.float64)
    lat = np.ascontiguousarray(state.lat, dtype=np.float64)
    if rotation is not None:
        from ..core.rotation import unrotate_lonlat
        lon, lat = unrotate_lonlat(lon, lat, rotation)
        lon = np.ascontiguousarray(lon, dtype=np.float64)
        lat = np.ascontiguousarray(lat, dtype=np.float64)
    return {"lon_geo": lon, "lat_geo": lat}


def _module_names(resolved) -> Dict[int, str]:
    """Module id -> module name of the run's modules (what a refusal names)."""
    return {m.module_id: m.name for m in resolved.modules}


def _initial_status(resolved, mesh, kernels) -> dict:
    """The keywords of :class:`InitStep` for a kernel that gives the initial status:
    ``z_top`` (0.0 in a 2-D or sigma run, ``mesh.z_levels[0]`` on z-levels), the
    modules' ``initial`` pairs and the ``writer`` module's name; empty without such a
    kernel (``mesh`` is then not read)."""
    setter = next((k for k in kernels if tuple(k.spec.outputs[:2]) == ("status", "reason")),
                  None)
    if setter is None:
        return {}
    vertical = getattr(getattr(resolved, "facts", None), "vertical", "2d")
    z_top = 0.0 if vertical == "2d" else _surface_depth(mesh)
    by_id = _module_names(resolved)
    return {"z_top": z_top, "initial": tuple(getattr(resolved, "initial", ())),
            "writer": by_id.get(setter.module_id, "")}


def make_steps(resolved, mesh, numerics, folder: Optional[Path], *, seed_columns,
               epoch: Optional[Tuple[str, str]] = None
               ) -> Tuple[Optional[InitStep], Optional[ColumnStep]]:
    """The :class:`InitStep` and :class:`ColumnStep` of a preflighted run (None for
    the one it does not have); ``epoch`` is ``(units, calendar)`` of the forcing time
    axis (:func:`kelp.readers.time_axis_epoch`), read by the column step only when a
    term reads ``n_j2000``.  A kernel that gives the initial status gets the
    surface depth (0.0 in 2-D and on sigma meshes, ``mesh.z_levels[0]`` on
    z-levels) and the run's ``initial_pairs()``."""
    plan = resolved.plan
    default_seed = int(numerics.diffusion.seed)
    init = column = None
    if plan.init is not None:
        layout, kernels = plan.init[2], plan.init[3]
        init = InitStep(plan, folder, seed_columns=seed_columns,
                        constants=run_constants(resolved, layout),
                        seeds=kernel_seeds(resolved, kernels, default_seed),
                        module_of=_module_names(resolved),
                        **_initial_status(resolved, mesh, kernels))
    if plan.column is not None:
        column = ColumnStep(plan, mesh, numerics, folder,
                            constants=run_constants(resolved, plan.column[2]),
                            outcomes=run_outcomes(resolved), epoch=epoch)
    return init, column


# ---------------------------------------------------------------------------
# The post-step hook
# ---------------------------------------------------------------------------


def _pairs_text(pairs) -> str:
    return ", ".join(f"({int(s)}, {int(r)})" for s, r in pairs) or "none"


class PostStep:
    """The ``post_step`` kernels of a run: one :class:`StatusProposal` per kernel and the
    properties they write.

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
    two_d : bool
        A 2-D run: the kernels get ``z_top = 0`` and a zero ``z_bot`` (no
        kernel of a 2-D run reads them) and the mesh's levels are not read.
    epoch : (str, str) or None
        ``(units, calendar)`` of the forcing time axis
        (:func:`kelp.readers.time_axis_epoch`); read only when a kernel reads
        ``cal_md0``, ``cal_md`` or ``cal_dyear``.
    module_of : mapping of int to str, or None
        Module id -> module name (:class:`InitStep`).
    bed : BedMap or None
        The map of the bed (:mod:`kelp.engine.maps`); None = the bed of the mesh.

    Raises
    ------
    ValueError
        A kernel reads a calendar input and ``epoch`` is None or its calendar
        is not one :func:`kelp.engine.solar_time.calendar_md` handles
        (``modules.<name>: kernel <fn>: ...``).
    """

    def __init__(self, plan: ColumnPlan, mesh, numerics, folder: Optional[Path], *, constants,
                 seeds: Tuple[int, ...],
                 proposals: Tuple[Tuple[str, Tuple[Tuple[int, int], ...]], ...],
                 two_d: bool = False, epoch: Optional[Tuple[str, str]] = None,
                 module_of: Optional[Mapping[int, str]] = None, bed=None) -> None:
        from kelp.backends.numba.hook_drivers import PostDriver
        _source, _fp, layout, kernels = plan.post
        self.driver = PostDriver(kernels, layout, folder=folder, module_of=module_of,
                                 tops=plan.tops)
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
        #: ``(units, calendar)`` of the calendar inputs; None when no kernel reads them
        self._epoch = None
        if self.driver.reads_calendar:
            from .solar_time import calendar_md
            k = next(j for j, kernel in enumerate(self.driver.kernels)
                     if set(_CALENDAR) & set(kernel.spec.inputs))
            where = f"modules.{self._proposals[k][0]}: kernel {self._names[k]}"
            if epoch is None:
                raise ValueError(f"{where}: {NO_CALENDAR_EPOCH_TEXT}")
            try:
                calendar_md(0.0, str(epoch[0]), epoch[1])
            except ValueError as exc:
                raise ValueError(f"{where}: {exc}") from exc
            self._epoch = (str(epoch[0]), str(epoch[1]))
        self._geo = any(name in layout.particle for name in _GEO)
        self._rotation = _rotation_of(mesh, self._geo)
        self._ice = tuple(name for name in layout.particle if name in _ICE)
        self._step = tuple(name for name in layout.particle if name in _STEP)
        self._reads_depth = "depth_nn" in layout.particle or "depth_map_ok" in layout.particle
        self._reads_bed_layer = "bed_layer_dz" in layout.particle
        self._reads_bed_share = "bed_layer_share" in layout.particle
        self._cell_bed = None if two_d else bed_of(mesh)
        self._bed = bed
        self._bed_rotation = _rotation_of(mesh, bed is not None)
        self._mesh = mesh
        self._numerics = numerics
        self._two_d = bool(two_d)
        self._sigma = getattr(mesh, "vertical_coord", "zlevel") == "sigma"
        if self._two_d:
            self._z_top = 0.0
            self._depth = (np.ascontiguousarray(mesh.depth, dtype=np.float64)
                           if self._reads_depth else None)
        else:
            self._depth = np.ascontiguousarray(mesh.depth, dtype=np.float64)
            self._z_top = _surface_depth(mesh)
        self._zero_bot: Optional[np.ndarray] = None
        self._dt = abs(float(numerics.dt))
        self._multistage = numerics.integrator in ("rk2", "rk4")
        self._ignore = np.array(sorted(IGNORE_PROPOSALS))

    def _z_bot(self, state: ParticleState, mask: np.ndarray, *, vel, vel_next, dt_to_next,
               recon, step_len, sigma_eta_start, sigma_eta_end, stretch_end, elem) -> np.ndarray:
        """The bed of each particle's end-of-step column (the mask), raised to the top; zeros
        in a 2-D run (allocated once)."""
        if self._two_d:
            if self._zero_bot is None or self._zero_bot.shape[0] != state.n_particles:
                self._zero_bot = np.zeros(state.n_particles, dtype=np.float64)
            return self._zero_bot
        if self._sigma:
            bed = _sigma_bed(self._mesh, self._numerics, self._multistage, state, state, mask,
                             vel=vel, vel_next=vel_next, dt_to_next=dt_to_next, recon=recon,
                             step_len=step_len, sigma_eta_start=sigma_eta_start,
                             sigma_eta_end=sigma_eta_end)
            return np.ascontiguousarray(np.maximum(bed, self._z_top), dtype=np.float64)
        return _zlevel_bed(self._mesh, state, np.asarray(state.nearest_node), mask, self._z_top,
                           stretch_end, bed=self._cell_bed, elem=elem)

    def _check(self, k: int, status: np.ndarray, reason: np.ndarray, z: Optional[np.ndarray],
               z_bot: np.ndarray, tops: Optional[np.ndarray] = None) -> None:
        """Refuse a pair kernel ``k`` proposed that its module's ``proposals()`` does not list,
        then a fired ``SURFACED`` proposal whose depth is not ``z_top`` (3-D only: a 2-D run
        has no column, its kernels output no depth and the particle stays at z 0), a fired
        (``SETTLED``, ``GROUNDED``) one (aground, but still at the surface) by the same rule,
        or any other fired ``SETTLED`` one whose depth is not the particle's ``z_bot`` (exactly
        the bound the kernel was given; no depth, ``z`` None or NaN, is refused too).
        ``tops``: the ``z_top`` of each particle in a run below ice shelves."""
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
        settled = status == int(ParticleStatus.SETTLED)
        grounded = settled & (reason == int(StatusReason.GROUNDED))
        z_top = np.full(status.shape, self._z_top) if tops is None else tops
        surface = "the sea surface z_top"
        bounds = ((status == int(ParticleStatus.SURFACED), "surfaced", "surfaced", z_top,
                   surface, "", "z_top"),
                  (grounded, "settled (grounded)", "grounded", z_top, surface, "", "z_top"),
                  (settled & ~grounded, "settled", "settled", z_bot, "the bed z_bot",
                   " of the particle", "z_bot"))
        if self._two_d:
            bounds = bounds[2:]
        for asked, label, kind, bound, where, whose, given in bounds:
            off = np.flatnonzero(asked & ~(depth == bound))
            if off.size:
                i = int(off[0])
                at = ("without a depth" if np.isnan(depth[i])
                      else f"at the depth {float(depth[i])!r} m")
                raise ValueError(f"modules.{name}: kernel {self._names[k]} proposed {label} "
                                 f"{at}, not at {where} = {float(bound[i])!r} m{whose}; valid: a "
                                 f"{kind} proposal returns the input {given} as its depth")

    def _extra(self, state: ParticleState, mask: np.ndarray,
               ice: Optional[Mapping[str, np.ndarray]],
               step_inputs: Optional[Mapping[str, np.ndarray]] = None, stretch_end=None
               ) -> Optional[Dict[str, np.ndarray]]:
        """``depth_nn``, ``bed_layer_dz``, ``bed_layer_share``, the pure-ice arrays and the
        step inputs the layout reads (None when it reads none)."""
        if not (self._ice or self._reads_depth or self._reads_bed_layer or self._reads_bed_share
                or self._step):
            return None
        extra: Dict[str, np.ndarray] = {}
        if self._ice:
            if ice is None:
                raise ValueError(f"ice: the post_step kernels read {', '.join(self._ice)}; "
                                 "valid: the mapping of the pure-ice inputs of the step")
            for name in self._ice:
                if name not in ice:
                    raise ValueError(f"ice: the array {name!r} is missing; the post_step "
                                     f"kernels read {', '.join(self._ice)}")
                extra[name] = np.ascontiguousarray(ice[name], dtype=np.float64)
        if self._step:
            if step_inputs is None:
                raise ValueError(f"step_inputs: the post_step kernels read "
                                 f"{', '.join(self._step)}; valid: the mapping of these inputs "
                                 "of the step")
            for name in self._step:
                if name not in step_inputs:
                    raise ValueError(f"step_inputs: the array {name!r} is missing; the post_step "
                                     f"kernels read {', '.join(self._step)}")
                extra[name] = np.ascontiguousarray(step_inputs[name], dtype=np.float64)
        if self._reads_depth:
            extra["depth_nn"], extra["depth_map_ok"] = self._bed_depth(state, mask)
        if self._reads_bed_layer:
            extra["bed_layer_dz"] = _bed_layer(self._mesh, state, mask, stretch_end)
        if self._reads_bed_share:
            extra["bed_layer_share"] = _bed_share(self._mesh, state, mask)
        return extra

    def _mesh_depth(self, state: ParticleState, mask: np.ndarray) -> np.ndarray:
        """The depth of each nearest node, for the particles the kernels run on (0 elsewhere); on a
        mesh with velocities on the cell sides and levels the depth of the containing cell, at
        rest where the layers move (``eta_nn`` holds the rest, :func:`cell_elevation`)."""
        nn = np.asarray(state.nearest_node)
        depth_nn = np.zeros(state.n_particles, dtype=np.float64)
        on = mask & (nn >= 0)
        if self._mesh.sides is not None and self._mesh.sides.vertical is not None:
            depth_nn[on] = _water_at_rest(self._mesh, state, np.flatnonzero(on))[1]
        else:
            depth_nn[on] = self._depth[nn[on]]
        return depth_nn

    def _bed_depth(self, state: ParticleState, mask: np.ndarray
                   ) -> Tuple[np.ndarray, np.ndarray]:
        """The depth of the bed at the particles the kernels run on, that of the mesh or, where
        the run's map has a value, of the map; and 1.0 where it is the map's (0.0 elsewhere)."""
        depth, from_map = self._mesh_depth(state, mask), np.zeros(state.n_particles)
        if self._bed is not None:
            on = np.flatnonzero(mask)
            geo = _geo_position(state, self._bed_rotation)
            found = self._bed.depth(geo["lon_geo"][on], geo["lat_geo"][on],
                                    state.extras[self._bed.length][on])
            has = np.isfinite(found)
            depth[on[has]], from_map[on[has]] = found[has], 1.0
        return depth, from_map

    def _calendar(self, t_n: float, step_len: float, time_dir: float):
        """``(cal_md0, cal_md, cal_dyear)`` of the step from ``t_n`` to
        ``t_n + step_len·time_dir`` (None when no kernel reads them)."""
        if self._epoch is None:
            return None
        from .solar_time import calendar_md
        md0, year0 = calendar_md(float(t_n), *self._epoch)
        md1, year1 = calendar_md(float(t_n) + float(step_len) * float(time_dir), *self._epoch)
        return (md0, md1, float(year1 - year0))

    @staticmethod
    def _below_the_ice(status, reason, z, tops) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The proposal without what holds at the sea surface only (``SURFACED``, ``GROUNDED``)
        where the base of an ice shelf is above the particle."""
        drop = (tops > 0.0) & ((status == int(ParticleStatus.SURFACED))
                               | ((status == int(ParticleStatus.SETTLED))
                                  & (reason == int(StatusReason.GROUNDED))))
        return (np.where(drop, np.int8(NO_CHANGE), status), np.where(drop, np.int8(0), reason),
                np.where(drop, np.nan, z))

    @property
    def ice_names(self) -> Tuple[str, ...]:
        """The ice inputs the kernels read (names of :data:`_ICE`, in layout order)."""
        return self._ice

    @property
    def step_names(self) -> Tuple[str, ...]:
        """The step inputs the kernels read (names of :data:`_STEP`, in layout order)."""
        return self._step

    def step(self, state: ParticleState, status0: np.ndarray, reason0: Optional[np.ndarray], *,
             vel, vel_next, dt_to_next, recon, step_len: float, sigma_eta_start, sigma_eta_end,
             t_n: float, g: int, time_dir: float, real_id: int, particle_offset: int,
             ice: Optional[Mapping[str, np.ndarray]] = None, samples=None,
             step_inputs: Optional[Mapping[str, np.ndarray]] = None, stretch_end=None,
             tops: Optional[np.ndarray] = None, elem: Optional[np.ndarray] = None
             ) -> Tuple[Tuple[StatusProposal, ...], Dict[str, np.ndarray]]:
        """The proposals of the kernels for the post-hook ``state`` (after the periodic fold)
        and the properties they write.

        ``status0`` and ``reason0`` are each particle's status and reason at the
        step start, after release and expiry (``reason0`` None: zeros, as the
        post-hook reason when the state tracks none).  The kernels run for the
        particles whose post-hook status the resolver does not ignore; the
        others get ``NO_CHANGE``.  ``ice`` maps the pure-ice inputs the layout
        reads (``ice_*``, ``coastal``) to arrays of length ``P``; ``samples``
        are the held Stage-2 samples of the step (required when a kernel reads
        a field); ``step_inputs`` maps the names of :attr:`step_names` to
        arrays of length ``P`` (required when a kernel reads one);
        ``stretch_end`` (moving layers) is the stretch of the cells at the end
        of the step, the instant of ``z_bot``.  ``tops`` is that of
        :meth:`ColumnStep.step`: it is the ``z_top`` of the kernels, and a
        proposal of ``SURFACED`` or ``GROUNDED`` below an ice shelf is dropped.
        ``elem`` is that of :meth:`ColumnStep.step`, at the folded position.

        Returns
        -------
        (proposals, writes)
            One :class:`StatusProposal` per kernel, and a dict of each written
            property to a new array in its own dtype (the value of ``state``
            where no kernel stored one); empty without written properties.
            ``state`` itself is not changed.

        Raises
        ------
        ValueError
            A kernel proposed a ``(status, reason)`` pair its module's
            ``proposals()`` does not list, ``SURFACED`` at a depth other
            than ``z_top`` or ``SETTLED`` at a depth other than the
            particle's ``z_bot``; the layout reads a pure-ice input and
            ``ice`` does not give it, or a step input and ``step_inputs``
            does not give it.
        """
        n = state.n_particles
        mask = np.ascontiguousarray(~np.isin(state.status, self._ignore))
        z_bot = self._z_bot(state, mask, vel=vel, vel_next=vel_next, dt_to_next=dt_to_next,
                            recon=recon, step_len=step_len, sigma_eta_start=sigma_eta_start,
                            sigma_eta_end=sigma_eta_end, stretch_end=stretch_end, elem=elem)
        if tops is not None:
            z_bot = np.maximum(z_bot, tops)
        zeros = np.zeros(n, dtype=np.int8)

        def codes(a):
            return zeros if a is None else np.ascontiguousarray(a, dtype=np.int8)

        extra = self._extra(state, mask, ice, step_inputs, stretch_end)
        geo = _geo_position(state, self._rotation) if self._geo else None
        writes = {name: np.array(state.extras[name], dtype=np.dtype(dtype), copy=True, order="C")
                  for name, dtype in self.driver.written}
        outs = self.driver(
            mask, status0=codes(status0), reason0=codes(reason0), status=codes(state.status),
            reason=codes(state.failure_reason), z_top=self._z_top, z_bot=z_bot,
            release_g=_release_g(state), pid_offset=int(particle_offset),
            seeds=self._seeds or None, g=int(g), real_id=int(real_id), t=float(t_n),
            dt=self._dt, time_dir=float(time_dir),
            consts=self._constants if self._constants.size else None,
            particle=_particle_arrays(self._layout.particle, state, {}, geo, extra,
                                      samples=samples),
            written=writes or None, calendar=self._calendar(t_n, step_len, time_dir),
            tops=tops)
        proposals = []
        for k, (status, reason, z) in enumerate(outs):
            self._check(k, status, reason, z, z_bot, tops)
            if tops is not None:
                status, reason, z = self._below_the_ice(status, reason, z, tops)
            proposals.append(StatusProposal(status=status, reason=reason, z_override=z))
        return tuple(proposals), writes


def make_post_step(resolved, mesh, numerics, folder: Optional[Path], *,
                   epoch: Optional[Tuple[str, str]] = None, bed=None) -> Optional[PostStep]:
    """The :class:`PostStep` of a preflighted run; None when its plan has no ``post_step``
    driver (no module has a ``post_step`` kernel).  ``epoch`` is ``(units, calendar)`` of the
    forcing time axis (:func:`kelp.readers.time_axis_epoch`), read only when a kernel reads a
    calendar input (refused without one, as the preflight refuses it).  ``bed`` is the map of the
    bed (:class:`kelp.engine.maps.BedMap`), None = the bed of the mesh."""
    plan = getattr(resolved, "plan", None)
    if plan is None or plan.post is None:
        return None
    layout, kernels = plan.post[2], plan.post[3]
    by_id = {m.module_id: m for m in resolved.modules}
    proposals = tuple((by_id[k.module_id].name,
                       tuple(by_id[k.module_id].optional.get("proposals", ())))
                      for k in kernels)
    facts = getattr(resolved, "facts", None)
    return PostStep(plan, mesh, numerics, folder, constants=run_constants(resolved, layout),
                    seeds=kernel_seeds(resolved, kernels, int(numerics.diffusion.seed)),
                    proposals=proposals, two_d=getattr(facts, "vertical", None) == "2d",
                    epoch=epoch, module_of=_module_names(resolved), bed=bed)


# ---------------------------------------------------------------------------
# Stage 2: the update step
# ---------------------------------------------------------------------------


class UpdateStep:
    """The ``update_state`` kernels of a run: Stage 2 of every step.

    Parameters
    ----------
    plan : ColumnPlan
        The run's preflight (``plan.update`` is not None).
    mesh : Mesh
        The run's mesh: the levels and the bed of ``layer`` / ``layer_dz`` / ``on_bed``,
        the rotation of ``lon_geo`` / ``lat_geo``.
    numerics : NumericsConfig
        ``w_interp``, ``Dmin`` and ``z0b_min``, which give the depth of the water and the bed on a
        sigma mesh.
    folder : Path or None
        The folder of the generated drivers (None: ``generated_dir()``).
    constants : float64 array
        The run constants of the layout (:func:`run_constants`).
    seeds : tuple of int
        One seed per kernel (:func:`kernel_seeds`).
    epoch : (str, str) or None
        ``(units, calendar)`` of the forcing time axis, read only when a
        kernel reads ``n_j2000``.
    module_of : mapping of int to str, or None
        Module id -> module name (:class:`InitStep`).

    Raises
    ------
    ValueError
        A kernel reads ``n_j2000`` and ``epoch`` is None, or its calendar is
        not one :func:`kelp.engine.solar_time.calendar_mapping` maps.
    """

    def __init__(self, plan: ColumnPlan, mesh, numerics, folder: Optional[Path], *, constants,
                 seeds: Tuple[int, ...], epoch: Optional[Tuple[str, str]] = None,
                 module_of: Optional[Mapping[int, str]] = None) -> None:
        from kelp.backends.numba.hook_drivers import UpdateDriver
        _source, _fp, layout, kernels = plan.update
        self.driver = UpdateDriver(kernels, layout, folder=folder, module_of=module_of)
        self._layout = layout
        self._constants = np.asarray(constants, dtype=np.float64)
        self._seeds = tuple(seeds)
        self._epoch = None
        if self.driver.reads_n_j2000:
            from .solar_time import calendar_mapping
            if epoch is None:
                raise ValueError(NO_EPOCH_TEXT)
            calendar_mapping(epoch[1])
            self._epoch = (str(epoch[0]), str(epoch[1]))
        self._geo = any(name in layout.particle for name in _GEO)
        self._rotation = _rotation_of(mesh, self._geo)
        self._layers = any(name in layout.particle for name in _LAYERS)
        self._on_bed = _ON_BED in layout.particle
        self._reason = "reason" in layout.particle
        self._mesh = mesh
        self._numerics = numerics
        #: the beds of the cells, and above which depth no cell near a node has one
        self._bed = bed_of(mesh) if self._on_bed else None
        self._no_bed_above = None if self._bed is None else shallowest_around(mesh, self._bed)
        #: the status codes some kernel runs on (the layer and the bed are found for these)
        self._codes = tuple(sorted({int(ParticleStatus[name]) for k in self.driver.kernels
                                    for name in (k.spec.statuses or ("ALIVE",))}))
        #: the restart=False properties whose stored flag the step returns
        self.stored_names = tuple(self.driver.stored)

    def _columns(self, state: ParticleState) -> Tuple[np.ndarray, np.ndarray]:
        """``(mask, nn)``: the particles some kernel runs on and the step-start nearest node.

        A particle that has not moved yet (released at this step, or seeded
        without an anchor) carries no nearest node (-1): its node is found
        here from its position, for this call only; the carried state is
        not changed (the integrator anchors it as before)."""
        mask = np.ascontiguousarray(np.isin(state.status, self._codes))
        nn = np.array(state.nearest_node, dtype=np.int32, copy=True, order="C")
        unset = mask & (nn < 0)
        if unset.any():
            from ..core.mesh import find_nearest_nodes
            nn[unset] = find_nearest_nodes(self._mesh, state.lon[unset], state.lat[unset])
        return mask, nn

    def _bed_array(self, state: ParticleState, mask: np.ndarray, nn: np.ndarray,
                   stretch=None, eta=None) -> np.ndarray:
        """``on_bed``: 1 where the step-start depth is at or below the bed of the column step.

        The comparison is exact: the column step gives a particle it clamps the depth of the bed
        itself, after the horizontal move of the step, and the next step starts from that position
        and nearest node, so :func:`_zlevel_bed` returns the same number: also where the layers
        move, since the stretch at the end of a step and at the start of the next is one array.
        On a mesh of :func:`~kelp.numerics.bed.bed_of` the cell is searched only for the particles
        that are as deep as a bed near them.
        On a sigma mesh the height of the water is interpolated anew, with a rounding error: there a
        particle less than ``_BED_ROUNDING_M`` above the bed lies on it."""
        if self._mesh.vertical_coord == "sigma":
            from ..numerics.integrators import _BED_ROUNDING_M, _sigma_col_H
            H = _sigma_col_H(self._mesh, state.lon, state.lat, nn, np.asarray(eta, dtype=np.float64), mask,
                             self._numerics.w_interp, float(self._numerics.Dmin))
            bed = np.maximum(H - float(self._numerics.z0b_min), 0.0)
            return np.ascontiguousarray(mask & (np.asarray(state.z) >= bed - _BED_ROUNDING_M),
                                        dtype=np.float64)
        if self._bed is not None:
            mask = mask & (np.asarray(state.z) >= self._no_bed_above[nn])
        bed = _zlevel_bed(self._mesh, state, nn, mask, _surface_depth(self._mesh), stretch,
                          bed=self._bed)
        return np.ascontiguousarray(mask & (np.asarray(state.z) >= bed), dtype=np.float64)

    def _layer_arrays(self, state: ParticleState, mask: np.ndarray, nn: np.ndarray,
                      stretch=None, eta=None) -> Dict[str, np.ndarray]:
        """``layer`` and ``layer_dz`` of every particle at the step start: the layer of the
        run's 3-D step (``numerics.integrators._compute_layers`` with the step-start
        nearest node) and the full thickness of that layer of the level table; with
        velocities on the cell sides the layer of the containing cell and its thickness
        there and then (:func:`kelp.numerics.side_velocity.module_layer`); on a sigma mesh the
        layer in the column of the particle, whose depth the 3-D step takes from the surface
        ``eta`` at the step start, and the share of that depth that the layer has."""
        from ..numerics.integrators import _compute_layers, _get_z_levels, _sigma_col_H
        if self._mesh.sides is not None:
            from ..numerics.side_velocity import module_layer
            layer, dz = module_layer(self._mesh, state.lon, state.lat, state.z, nn, mask, stretch)
            return {"layer": layer, "layer_dz": dz}
        if self._mesh.vertical_coord == "sigma":
            from ..numerics.vertical_sigma import find_layers_sigma
            Dmin = float(self._numerics.Dmin)
            eta = np.asarray(eta, dtype=np.float64)
            sigma = np.asarray(self._mesh.sigma, dtype=np.float64)
            H = _sigma_col_H(self._mesh, state.lon, state.lat, nn, eta, mask,
                             self._numerics.w_interp, Dmin)
            if self._mesh.sigma_nodes is not None:
                from ..numerics.sigma_nodes import columns_at, layer as layer_at
                columns = columns_at(self._mesh, state.lon, state.lat, nn, mask)
                layer, share = layer_at(self._mesh, columns, np.asarray(state.z) / H)
                return {"layer": np.ascontiguousarray(layer, dtype=np.float64),
                        "layer_dz": share * H}
            layer = find_layers_sigma(sigma, np.ascontiguousarray(state.z, np.float64), nn,
                                      self._mesh.depth, eta, mask, Dmin, H_particle=H)
            return {"layer": np.ascontiguousarray(layer, dtype=np.float64),
                    "layer_dz": np.ascontiguousarray(np.abs(np.diff(sigma))[layer] * H)}
        layer = _compute_layers(self._mesh, None, np.ascontiguousarray(state.z, np.float64),
                                nn, mask)
        z_levels = np.asarray(_get_z_levels(self._mesh), dtype=np.float64)
        layer = np.asarray(layer, dtype=np.int64)
        dz = z_levels[layer + 1] - z_levels[layer]
        return {"layer": np.ascontiguousarray(layer, dtype=np.float64),
                "layer_dz": np.ascontiguousarray(dz, dtype=np.float64)}

    def run(self, state: ParticleState, *, t: float, g: int, dt_abs: float, time_dir: float,
            samples=None, real_id: int, seed: Optional[Tuple[int, ...]] = None,
            pid_offset: int, release_g: Optional[np.ndarray] = None,
            epoch: Optional[Tuple[str, str]] = None, stretch=None, eta=None,
            under_ice: Optional[np.ndarray] = None
            ) -> Tuple[ParticleState, Dict[str, np.ndarray]]:
        """Stage 2 of the step starting at ``t`` (global step ``g``) for the step-start
        ``state``.

        Parameters
        ----------
        t : float
            The step's start on the run clock (s).
        dt_abs : float
            The configured step ``|numerics.dt|``.
        samples : mapping or None
            The held Stage-2 samples (``(stream, module_id, role) -> (field, ok)``);
            required when a kernel reads a field.
        seed : tuple of int, optional
            One seed per kernel; default the seeds of the constructor.
        pid_offset : int
            The global id of particle 0 (the shard offset).
        release_g : uint64 array, optional
            ``max(release step, 0)``; default from ``state``.
        epoch : (str, str), optional
            Overrides the constructor's epoch of ``n_j2000``.
        stretch : float64 array (E,), optional
            Moving layers: the stretch of the cells at the start of the step, for ``layer``,
            ``layer_dz`` and ``on_bed``.
        eta : float64 array (N,), optional
            Sigma meshes: the elevation of the surface at the nodes at the start of the step,
            for ``layer``, ``layer_dz`` and ``on_bed``.
        under_ice : bool array of length ``P``, optional
            The input of that name; needed when a kernel reads it.

        Returns
        -------
        (state, stored)
            ``state`` with every written property (in its own dtype; the
            value of ``state`` where no kernel stored one) and one uint8 array
            per ``restart=False`` written property, 1 where a kernel stored it
            in this call.
        """
        n = state.n_particles
        writes = {name: np.array(state.extras[name], dtype=np.dtype(dtype), copy=True, order="C")
                  for name, dtype in self.driver.written}
        stored = {name: np.zeros(n, dtype=np.uint8) for name in self.driver.stored}
        extra = _ice_above(under_ice)
        if self._layers or self._on_bed:
            mask, nn = self._columns(state)
            if self._layers:
                extra |= self._layer_arrays(state, mask, nn, stretch, eta)
            if self._on_bed:
                extra[_ON_BED] = self._bed_array(state, mask, nn, stretch, eta)
        if self._reason:
            # untracked reasons (no module of the run gives one): 0
            extra["reason"] = (np.zeros(n) if state.failure_reason is None else
                               np.ascontiguousarray(state.failure_reason, dtype=np.float64))
        geo = _geo_position(state, self._rotation) if self._geo else None
        n_j2000 = None
        ep = self._epoch if epoch is None or self._epoch is None else (str(epoch[0]),
                                                                       str(epoch[1]))
        if ep is not None:
            from .solar_time import days_since_j2000
            n_j2000 = float(np.asarray(days_since_j2000(np.array([float(t)]), *ep),
                                       dtype=np.float64)[0])
        self.driver(
            np.ascontiguousarray(state.status, dtype=np.int8),
            release_g=_release_g(state) if release_g is None else release_g,
            pid_offset=int(pid_offset),
            seeds=(tuple(seed) if seed is not None else self._seeds) or None, g=int(g),
            real_id=int(real_id), t=float(t), dt=abs(float(dt_abs)), time_dir=float(time_dir),
            consts=self._constants if self._constants.size else None,
            particle=_particle_arrays(self._layout.particle, state, {}, geo, extra,
                                      samples=samples),
            written=writes or None, stored=stored or None, n_j2000=n_j2000)
        if writes:
            state = state.with_extras(**writes)
        return state, stored


def make_update_step(resolved, mesh, numerics, folder: Optional[Path], *,
                     epoch: Optional[Tuple[str, str]] = None) -> Optional[UpdateStep]:
    """The :class:`UpdateStep` of a preflighted run; None when its plan has no update driver
    (no module runs an ``update_state`` kernel in this run).  ``epoch`` is ``(units,
    calendar)`` of the forcing time axis, read only when a kernel reads ``n_j2000``."""
    plan = getattr(resolved, "plan", None)
    if plan is None or getattr(plan, "update", None) is None:
        return None
    layout, kernels = plan.update[2], plan.update[3]
    return UpdateStep(plan, mesh, numerics, folder, constants=run_constants(resolved, layout),
                      seeds=kernel_seeds(resolved, kernels, int(numerics.diffusion.seed)),
                      epoch=epoch, module_of=_module_names(resolved))


# ---------------------------------------------------------------------------
# The velocity lock of the step
# ---------------------------------------------------------------------------

#: the statuses the velocity_lock kernel runs for (the particles the integrator moves)
_LOCK_STATUSES = (int(ParticleStatus.ALIVE), int(ParticleStatus.SURFACED))


class LockStep:
    """The ``velocity_lock`` kernel of a run (kind ``state``): the lock of every particle
    for one step, from the step-start state.

    Parameters
    ----------
    plan : ColumnPlan
        The run's preflight (``plan.lock`` is not None).
    folder : Path or None
        The folder of the generated drivers (None: ``generated_dir()``).
    constants : float64 array
        The run constants of the layout (:func:`run_constants`).
    module_name : str
        The name of the module of the kernel (the refusals name it).
    """

    def __init__(self, plan: ColumnPlan, folder: Optional[Path], *, constants,
                 module_name: str) -> None:
        from kelp.backends.numba.hook_drivers import LockDriver
        _source, _fp, layout, kernels = plan.lock
        self.driver = LockDriver(kernels, layout, folder=folder)
        self._layout = layout
        self._constants = np.asarray(constants, dtype=np.float64)
        self.module_name = str(module_name)
        self._name = getattr(self.driver.kernels[0].spec.function, "__name__",
                             str(self.driver.kernels[0].spec.function))
        #: the kernel writes kh_scale
        self.writes_kh = bool(self.driver.writes_kh)

    def _check(self, output: str, values: np.ndarray) -> None:
        bad = ~((values == 0.0) | (values == 1.0))
        if bad.any():
            value = float(values[np.flatnonzero(bad)[0]])
            raise ValueError(f"modules.{self.module_name}: kernel {self._name} returned "
                             f"{output} {value!r}; valid: 0 or 1 for vel_lock_kind state")

    def run(self, state: ParticleState, status0: np.ndarray, reason0: Optional[np.ndarray], *,
            t: float, g: int, dt: float, time_dir: float, real_id: int,
            particle_offset: int) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """The lock of step ``g`` (start ``t``) for the particles whose step-start status
        ``status0`` is ``ALIVE`` or ``SURFACED``.

        Parameters
        ----------
        state : ParticleState
            The step-start state (its properties are the kernel's layout arrays).
        status0, reason0 : arrays of length ``P``
            The status and reason at the step start (``reason0`` None: zeros).
        t : float
            The step's start on the run clock (s).
        dt : float
            The configured step (its magnitude is passed).
        time_dir : float
            +1 or -1.
        real_id, particle_offset : int
            The realization and the global id of particle 0.

        Returns
        -------
        (alpha, kh_scale)
            float64 arrays of length ``P``, 0.0 outside the mask; ``kh_scale``
            None when the kernel writes none.

        Raises
        ------
        ValueError
            A value other than exactly 0.0 or 1.0: "modules.<m>: kernel <fn>
            returned alpha <value>; valid: 0 or 1 for vel_lock_kind state" (the
            same for ``kh_scale``).
        """
        n = state.n_particles
        status0 = np.ascontiguousarray(status0, dtype=np.int8)
        reason0 = (np.zeros(n, dtype=np.int8) if reason0 is None
                   else np.ascontiguousarray(reason0, dtype=np.int8))
        mask = np.ascontiguousarray(np.isin(status0, _LOCK_STATUSES))
        alpha, kh = self.driver(
            mask, t=float(t), g=int(g), dt=abs(float(dt)), time_dir=float(time_dir),
            status=status0, reason=reason0, pid_offset=int(particle_offset),
            release_g=_release_g(state), real_id=int(real_id),
            consts=self._constants if self._constants.size else None,
            particle=_particle_arrays(self._layout.particle, state, {}))
        self._check("alpha", alpha)
        if kh is not None:
            self._check("kh_scale", kh)
        return alpha, kh


def make_lock_step(resolved, folder: Optional[Path]) -> Optional[LockStep]:
    """The :class:`LockStep` of a preflighted run; None when its plan has no
    ``velocity_lock`` driver or the driver of a kernel of kind ``field``
    (:func:`make_field_lock`)."""
    plan = getattr(resolved, "plan", None)
    if plan is None or getattr(plan, "lock", None) is None:
        return None
    layout, kernels = plan.lock[2], plan.lock[3]
    if kernels[0].spec.vel_lock_kind == "field":
        return None
    names = {m.module_id: m.name for m in resolved.modules}
    return LockStep(plan, folder, constants=run_constants(resolved, layout),
                    module_name=names[int(kernels[0].module_id)])


class FieldLock:
    """The ``velocity_lock`` kernel of a run of kind ``field``: the blending factor
    ``alpha`` of the ice velocity at every integrator stage.

    Parameters
    ----------
    plan : ColumnPlan
        The run's preflight (``plan.lock`` holds the driver of a field kernel).
    folder : Path or None
        The folder of the generated drivers (None: ``generated_dir()``).
    constants : float64 array
        The run constants of the layout (:func:`run_constants`).
    module_name : str
        The name of the module of the kernel (the refusals name it).
    statuses : sequence of str
        The step-start statuses whose particles the kernel runs for.
    """

    def __init__(self, plan: ColumnPlan, folder: Optional[Path], *, constants,
                 module_name: str, statuses: Sequence[str]) -> None:
        from kelp.backends.numba.hook_drivers import FieldLockDriver
        _source, _fp, layout, kernels = plan.lock
        self.driver = FieldLockDriver(kernels, layout, folder=folder)
        #: the properties and the thickness arrays among the layout's arrays, each in its order
        self._properties = tuple(n for n in self.driver.particle if n not in _LOCK_THICK)
        self._thick = tuple(n for n in self.driver.particle if n in _LOCK_THICK)
        self._constants = np.asarray(constants, dtype=np.float64)
        self.module_name = str(module_name)
        self.statuses = tuple(statuses)
        self._codes = tuple(int(ParticleStatus[name]) for name in self.statuses)
        function = self.driver.kernels[0].spec.function
        self._name = getattr(function, "__name__", str(function))

    def terms(self, state: ParticleState, status0: np.ndarray, reason0: Optional[np.ndarray], *,
              mesh, records, t_start: float, c: Sequence[float], g: int, real_id: int,
              particle_offset: int):
        """The :class:`~kelp.numerics.ice_drift.FieldLockTerms` of step ``g`` (start
        ``t_start``): ``state`` the step-start state (its properties are the kernel's layout
        arrays), ``status0``, ``reason0`` the real pair at the step start (``reason0`` None:
        zeros), ``records`` the ice stream's records of the step, ``c`` the stage fractions."""
        from kelp.numerics.ice_drift import FieldLockTerms
        particle = _particle_arrays(self._properties, state, {})
        reason = (np.zeros(state.n_particles) if reason0 is None
                  else np.asarray(reason0).astype(np.float64))
        return FieldLockTerms(
            lock=self, mesh=mesh, records=records,
            in_statuses=np.isin(np.asarray(status0), self._codes).astype(np.uint8),
            status=np.asarray(status0).astype(np.float64), reason=reason,
            properties=tuple(particle[name] for name in self._properties),
            release_g=_release_g(state), pid_offset=int(particle_offset), real_id=int(real_id),
            g=int(g), t_start=float(t_start), c=tuple(float(x) for x in c))

    def stage(self, alpha_mask: np.ndarray, k: int, t_k: float, c_k: float, *, dt: float,
              time_dir: float, g: int, status, reason, lon, lat, z, lock_conc, lock_conc_ok,
              lock_uv_ok, pid_offset: int, release_g, real_id: int,
              properties: Sequence[np.ndarray] = (), lock_thick: Optional[np.ndarray] = None,
              lock_thick_ok: Optional[np.ndarray] = None) -> np.ndarray:
        """``alpha`` of stage ``k`` (time ``t_k``, fraction ``c_k``) for the particles of
        ``alpha_mask``, 0.0 for the others and where ``lock_uv_ok`` is 0 (whatever the kernel
        returned there).

        The arrays (float64; ``release_g`` uint64) hold the slots of one block or of the whole
        run, ``pid_offset`` the global id of their first slot; ``properties`` the properties
        the kernel reads, in the order of :meth:`terms`; ``lock_thick``, ``lock_thick_ok`` the
        ice thickness at the stage and its validity, needed only where the kernel reads them.

        Raises
        ------
        ValueError
            The kernel reads ``lock_thick`` or ``lock_thick_ok`` and it is not given.
            A returned value outside ``[0, 1]`` or not finite: "modules.<m>: kernel <fn>
            returned alpha <x> for particle <pid> at step <g>, stage <k>; valid: a value in
            [0, 1] for vel_lock_kind field" (the first such slot).
        """
        from kelp.numerics.ice_drift import _field_alpha_rule
        particle = dict(zip(self._properties, properties))
        given = {"lock_thick": lock_thick, "lock_thick_ok": lock_thick_ok}
        for name in self._thick:
            if given[name] is None:
                raise ValueError(f"modules.{self.module_name}: kernel {self._name} reads {name}, "
                                 "which this stage does not give; valid: the ice thickness of "
                                 "the run's conc_at field requirement")
            particle[name] = given[name]
        alpha = self.driver(
            alpha_mask, t=t_k, stage=k, c_stage=c_k, dt=dt, time_dir=time_dir, g=g,
            status=status, reason=reason, lon=lon, lat=lat, z=z, lock_conc=lock_conc,
            lock_conc_ok=lock_conc_ok, lock_uv_ok=lock_uv_ok, pid_offset=pid_offset,
            release_g=release_g, real_id=real_id,
            consts=self._constants if self._constants.size else None,
            particle=particle)
        bad = int(_field_alpha_rule(alpha_mask, alpha, lock_uv_ok))
        if bad < alpha.shape[0]:
            raise ValueError(f"modules.{self.module_name}: kernel {self._name} returned alpha "
                             f"{float(alpha[bad])!r} for particle {int(pid_offset) + bad} at "
                             f"step {int(g)}, stage {int(k)}; valid: a value in [0, 1] for "
                             "vel_lock_kind field")
        return alpha


def make_field_lock(resolved, folder: Optional[Path]) -> Optional[FieldLock]:
    """The :class:`FieldLock` of a preflighted run; None when its plan has no
    ``velocity_lock`` driver or the driver of a kernel of kind ``state``
    (:func:`make_lock_step`)."""
    plan = getattr(resolved, "plan", None)
    if plan is None or getattr(plan, "lock", None) is None:
        return None
    layout, kernels = plan.lock[2], plan.lock[3]
    if kernels[0].spec.vel_lock_kind != "field":
        return None
    names = {m.module_id: m.name for m in resolved.modules}
    return FieldLock(plan, folder, constants=run_constants(resolved, layout),
                     module_name=names[int(kernels[0].module_id)],
                     statuses=kernels[0].spec.statuses)


# ---------------------------------------------------------------------------
# Stage 7b: the post_resolve step
# ---------------------------------------------------------------------------


class ResolveStep:
    """The ``post_resolve`` kernels of a run: Stage 7b of every step.

    Parameters
    ----------
    plan : ColumnPlan
        The run's preflight (``plan.resolve`` is not None).
    mesh : Mesh
        The run's mesh: the rotation of ``lon_geo`` / ``lat_geo``.
    folder : Path or None
        The folder of the generated drivers (None: ``generated_dir()``).
    constants : float64 array
        The run constants of the layout (:func:`run_constants`).
    seeds : tuple of int
        One seed per kernel (:func:`kernel_seeds`).
    module_of : mapping of int to str, or None
        Module id -> module name (:class:`InitStep`).
    """

    def __init__(self, plan: ColumnPlan, mesh, folder: Optional[Path], *, constants,
                 seeds: Tuple[int, ...],
                 module_of: Optional[Mapping[int, str]] = None) -> None:
        from kelp.backends.numba.hook_drivers import ResolveDriver
        _source, _fp, layout, kernels = plan.resolve
        self.driver = ResolveDriver(kernels, layout, folder=folder, module_of=module_of)
        self._layout = layout
        self._constants = np.asarray(constants, dtype=np.float64)
        self._seeds = tuple(seeds)
        self._geo = any(name in layout.particle for name in _GEO)
        self._rotation = _rotation_of(mesh, self._geo)
        #: the ice inputs the kernels read (the ``ice`` mapping of :meth:`run` gives them)
        self.ice_names = tuple(name for name in layout.particle if name in _RESOLVE_ICE)
        self._done = np.array(_RESOLVE_DONE)

    def slots(self, status_base: np.ndarray, status: np.ndarray) -> np.ndarray:
        """The particles the kernels run for: the baseline status is not ``OUTSIDE``,
        ``EXPIRED`` or ``RETIRED`` and the resolved status is not ``NOT_RELEASED`` (a
        particle released and lost in one step is one of them)."""
        return np.ascontiguousarray(~np.isin(status_base, self._done)
                                    & (np.asarray(status) != int(ParticleStatus.NOT_RELEASED)))

    def run(self, state: ParticleState, status_base: np.ndarray,
            reason_base: Optional[np.ndarray], status0: np.ndarray,
            reason0: Optional[np.ndarray], *, t_end: float, g: int, dt: float, time_dir: float,
            real_id: int, particle_offset: int,
            ice: Optional[Mapping[str, np.ndarray]] = None) -> Dict[str, np.ndarray]:
        """The properties the kernels write for the resolved ``state`` of step ``g``.

        Parameters
        ----------
        state : ParticleState
            The state after the status resolution (its status and reason are
            the resolved pair, its position the post-hook position).
        status_base, reason_base : arrays of length ``P``
            The resolved pair of the previous step, taken before release and
            expiry (``reason_base`` None: zeros).
        status0, reason0 : arrays of length ``P``
            The pair at the step start, after release and expiry
            (``reason0`` None: zeros).
        t_end : float
            The step's end on the run clock (``t_start + time_dir·step_len``).
        dt : float
            The configured step (its magnitude is passed).
        ice : mapping or None
            The ice inputs of the step (``ice_*``, float64 arrays of length
            ``P``); required when a kernel reads one.

        Returns
        -------
        dict
            Each written property to a new array in its own dtype (the value
            of ``state`` where no kernel stored one); empty without written
            properties.  ``state`` itself is not changed.

        Raises
        ------
        ValueError
            A kernel reads an ice input that ``ice`` does not give.
        """
        n = state.n_particles
        zeros = np.zeros(n, dtype=np.int8)

        def codes(a):
            return zeros if a is None else np.ascontiguousarray(a, dtype=np.int8)

        mask = self.slots(np.asarray(status_base), state.status)
        extra = None
        if self.ice_names:
            if ice is None:
                raise ValueError(f"ice: the post_resolve kernels read {', '.join(self.ice_names)}; "
                                 "valid: the mapping of the ice inputs of the step")
            extra = {}
            for name in self.ice_names:
                if name not in ice:
                    raise ValueError(f"ice: the array {name!r} is missing; the post_resolve "
                                     f"kernels read {', '.join(self.ice_names)}")
                extra[name] = np.ascontiguousarray(ice[name], dtype=np.float64)
        geo = _geo_position(state, self._rotation) if self._geo else None
        writes = {name: np.array(state.extras[name], dtype=np.dtype(dtype), copy=True, order="C")
                  for name, dtype in self.driver.written}
        self.driver(
            mask, status_base=codes(status_base), reason_base=codes(reason_base),
            status0=codes(status0), reason0=codes(reason0), status=codes(state.status),
            reason=codes(state.failure_reason), t=float(t_end), g=int(g), dt=abs(float(dt)),
            time_dir=float(time_dir), release_g=_release_g(state),
            pid_offset=int(particle_offset), seeds=self._seeds or None, real_id=int(real_id),
            consts=self._constants if self._constants.size else None,
            particle=_particle_arrays(self._layout.particle, state, {}, geo, extra),
            written=writes or None)
        return writes


def make_resolve_step(resolved, mesh, numerics, folder: Optional[Path]) -> Optional[ResolveStep]:
    """The :class:`ResolveStep` of a preflighted run; None when its plan has no
    ``post_resolve`` driver (no module has a ``post_resolve`` kernel)."""
    plan = getattr(resolved, "plan", None)
    if plan is None or getattr(plan, "resolve", None) is None:
        return None
    layout, kernels = plan.resolve[2], plan.resolve[3]
    return ResolveStep(plan, mesh, folder, constants=run_constants(resolved, layout),
                       seeds=kernel_seeds(resolved, kernels, int(numerics.diffusion.seed)),
                       module_of=_module_names(resolved))
