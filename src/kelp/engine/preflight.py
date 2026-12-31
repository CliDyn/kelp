"""The data-aware preflight of physics modules and the numbers of the vertical column step.

Once the mesh, the dataset, the time axis, the step and the seeds of a run
are known, and before any output exists, :func:`preflight_modules` asks each
module of a :class:`~kelp.engine.registry.ResolvedModules` for its
:class:`kelp.api.Preflight` (its ``preflight(context)``, default
``Preflight()``) and forms the run's :class:`ColumnPlan`:

- whether the vertical column step is *active* (a 3-D run whose modules
  write ``velocity.vertical``, ``boundary.surface`` or ``boundary.bottom``)
  and whether it *runs* (active, with a ``vertical_velocity`` term or the
  ``A_z`` kick);
- its number of sub-steps ``N_sub = max(1, N_Az, every module's n_sub,
  ceil(|dt| / dt_sub_max) of every "set" guard)``, with ``N_Az`` the
  sub-steps of the ``A_z`` kick (:func:`kelp.numerics.az_substeps.az_sub_steps`)
  when the column step runs with it, and the nominal sub-step ``|dt| / N_sub``;
- the warnings of the modules' "warn" sub-step guards and outer-step guards
  (with a guard's ``particle_bounds``, also the number and share of the
  particles whose own bound the step exceeds; the bounds are dropped from
  the stored results);
- the global attributes: the core's ``column_*`` (only when the column step
  runs) and each module's ``<module>_*``, all independent of the particles
  of a shard;
- the rendered init, column and post-step drivers and their fingerprints (no
  file is written here: the run writes the files later, after every refusal).

:func:`build_context` forms the :class:`kelp.api.PreflightContext` both the
run and ``kelp info`` pass, on the clock of :func:`preflight_clock`;
:func:`run_folder_of` and :func:`resolve_generated_dir` give the folder of
the generated drivers;
:func:`check_preflighted` refuses, on the direct API, modules that need a
preflight and did not get one.

``kelp.backends`` is imported only inside functions: by
:func:`preflight_modules` when a driver is rendered and by
:func:`resolve_generated_dir`.  A run whose modules have no kernel and no
running column step never loads it.
"""
from __future__ import annotations

import dataclasses
import math
import numbers
import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..api import Boundaries, Outcome, Preflight, PreflightContext, RunSubsteps
from ..core.config import az_kick_runs, check_az_dt_sub_max
from ..core.particles import ParticleStatus
from ..numerics.az_substeps import az_dt_sub_max, az_sub_steps
from ..side_checks import particle_ceiling
from .registry import ResolvedModules, column_active

__all__ = ["CORE_ATTRIBUTES", "ColumnPlan", "RESERVED_ATTRIBUTE_PREFIXES", "build_context",
           "check_preflighted", "dz_min", "preflight_clock", "preflight_lines",
           "preflight_modules", "preflight_realizations", "primary_depths", "primary_units",
           "realization_lines", "resolve_generated_dir", "run_folder_of"]

#: the refusal of a column term that reads n_j2000 on a time axis without a calendar epoch
NO_EPOCH_TEXT = ("the solar time argument n_j2000 needs a time axis with a calendar epoch "
                 "(units 'seconds since …')")
#: the refusal of a post_step kernel that reads cal_md0, cal_md or cal_dyear on a time axis
#: without a calendar epoch
NO_CALENDAR_EPOCH_TEXT = ("the calendar inputs cal_md0, cal_md and cal_dyear need a time axis "
                          "with a calendar epoch (units 'seconds since …')")
#: the calendar inputs of a post_step kernel
_CALENDAR_INPUTS = ("cal_md0", "cal_md", "cal_dyear")
#: the prefix of the core's attributes of the vertical column step
_CORE_PREFIX = "column_"
_INIT = "init_particles"
_COLUMN = "vertical_velocity"
_POST = "post_step"
_ADD = "velocity_add"
_UPDATE = "update_state"
_RESOLVE = "post_resolve"
_LOCK = "velocity_lock"
_CONST = "const."
_CONST_INT = "const_int."
_SEED_COLUMN = "seed_column_"
#: constants are exact in float64 up to this magnitude when they are integers
_INT_LIMIT = 2 ** 53
#: The global attributes of a trajectory store that the core writes (the run's metadata,
#: the writer's own and the provenance stamps): a module attribute may not take one of these
#: names, nor a name that starts with one of :data:`RESERVED_ATTRIBUTE_PREFIXES` (the restart
#: block's ``restart_*`` and the auxiliary streams' ``aux_stream_*``).
CORE_ATTRIBUTES = frozenset({
    "Conventions", "backward_frozen_modules", "beaching_criteria", "beaching_depth_min",
    "beaching_enabled", "beaching_realization_id", "beaching_resuspension", "beaching_seed", "beaching_use_eta",
    "diffusion_az_const", "diffusion_az_enabled", "diffusion_az_n_sub", "diffusion_composition", "diffusion_enabled",
    "diffusion_kh_meridional", "diffusion_kh_zonal", "diffusion_realization_id",
    "diffusion_scheme", "diffusion_seed", "diffusion_var_az", "diffusion_var_kh", "diffusion_var_kh_factor", "dt", "eddy_velocity",
    "eddy_velocity_time", "edge_leastsq_bc",
    "elem_search", "exact_nearest", "featureType", "grid_hash_cell", "grid_hash_cell_rule",
    "history", "ice_clock", "ice_conc_floor", "ice_conc_interp", "ice_conc_min",
    "ice_conc_units_attribute", "ice_conc_units_decision", "ice_conc_var", "ice_end_meaning",
    "ice_vector_frame", "ice_wet_mask_source", "integrator", "kelp_output_format", "kelp_run_record", "kelp_version",
    "max_age_days", "max_age_steps", "mesh_layout", "mesh_type", "mode_3d", "modules", "modules_realization_id",
    "modules_record", "modules_seeds", "moving_layers", "n_particles_run",
    "n_pulses", "n_steps", "output_float32", "partial_cells",
    "particle_offset", "periodic_lat", "periodic_lon", "prefetch_size", "random_draws",
    "release_dates", "rk45_h_min", "rk45_tol_m", "rotation_angles", "sample_interp",
    "side_thickness", "start_time_idx", "statistics_trajectories", "temporal_interp", "temporal_reconstruction",
    "time_averaging", "time_dir", "time_offset", "time_stamp", "time_window", "uv_interp",
    "uv_vertical", "velocity_add_modules", "velocity_float32", "w_contract", "w_interp",
    "w_positive", "w_source",
})
#: the prefixes of the global attributes the core writes under a variable name
RESERVED_ATTRIBUTE_PREFIXES = ("restart_", "aux_stream_")
_UNPREFLIGHTED = ("modules that need a preflight: call kelp.engine.preflight.preflight_modules "
                  "first; valid: modules=preflight_modules(...)")


@dataclass(frozen=True)
class ColumnPlan:
    """The preflight result of a run with modules (``ResolvedModules.plan``).

    Attributes
    ----------
    active : bool
        The vertical column step is active: a 3-D run whose modules write
        ``velocity.vertical``, ``boundary.surface`` or ``boundary.bottom``.
    runs : bool
        It is active and has work: a ``vertical_velocity`` term or the kick.
    kick : bool
        The ``A_z`` kick moves into the column step (active, and the kick
        runs in this run).
    n_sub : int
        The run's number of sub-steps.
    dt_sub : float
        The nominal sub-step ``|dt| / n_sub``, s.
    attributes : mapping
        The global attributes of the trajectory store: ``column_*`` and
        ``<module>_*``.
    lines : tuple of str
        The lines of ``kelp info`` and of the run log, warnings included.
    init, column : tuple or None
        ``(source, fingerprint, layout, kernels)`` of the init driver (a
        module has an ``init_particles`` kernel) and of the column driver
        (the column step runs); None otherwise.
    constants : mapping
        Module name -> its run constants (``Preflight.constants`` as floats).
    post : tuple or None
        ``(source, fingerprint, layout, kernels)`` of the post-step driver (a
        module has a ``post_step`` kernel); None otherwise.
    add : tuple or None
        One ``(source, fingerprint, layout, kernels)`` per ``velocity_add``
        kernel, in module order (one driver per kernel; the generic RK driver
        sums their terms in this order); None without such a kernel.
    update : tuple or None
        ``(source, fingerprint, layout, kernels)`` of the ``update_state``
        driver (Stage 2 of the step: the kernels in module order, the
        modules of ``ResolvedModules.frozen_backward`` left out); None when
        no module runs an ``update_state`` kernel in this run.
    resolve : tuple or None
        ``(source, fingerprint, layout, kernels)`` of the ``post_resolve``
        driver (Stage 7b of the step, after the status resolution: the
        kernels in module order); None without a ``post_resolve`` kernel.
    lock : tuple or None
        ``(source, fingerprint, layout, kernels)`` of the ``velocity_lock``
        driver (the one lock kernel of the run, of kind ``state`` or
        ``field``, each with its own template); None without a
        ``velocity_lock`` kernel.
    kick_stretch : bool
        A kick in a field ``A_z`` with moving layers or on a sigma mesh, where the height of the
        water is the stretch: the column driver takes the stretch of the particles' columns.
    dz_min_stretch : float or None
        Moving layers: the least stretch the answers of ``PreflightContext.dz_min`` hold for;
        None when no module asked, and for layers at rest.
    tops : bool
        Particles may be below the base of an ice shelf (``PreflightContext.under_ice``): the
        column and the post-step driver take the top of each particle's water.
    """
    active: bool
    runs: bool
    kick: bool
    n_sub: int
    dt_sub: float
    attributes: Mapping[str, object]
    lines: Tuple[str, ...]
    init: Optional[Tuple[str, str, Any, Tuple[Any, ...]]]
    column: Optional[Tuple[str, str, Any, Tuple[Any, ...]]]
    constants: Mapping[str, Mapping[str, float]]
    post: Optional[Tuple[str, str, Any, Tuple[Any, ...]]] = None
    add: Optional[Tuple[Tuple[str, str, Any, Tuple[Any, ...]], ...]] = None
    update: Optional[Tuple[str, str, Any, Tuple[Any, ...]]] = None
    resolve: Optional[Tuple[str, str, Any, Tuple[Any, ...]]] = None
    lock: Optional[Tuple[str, str, Any, Tuple[Any, ...]]] = None
    kick_stretch: bool = False
    dz_min_stretch: Optional[float] = None
    tops: bool = False


# ---------------------------------------------------------------------------
# The run folder and the folder of the generated drivers
# ---------------------------------------------------------------------------


def run_folder_of(output_path: Optional[str], statistics) -> Optional[Path]:
    """The folder of a run's output, beside which its drivers are written.

    In this order: the parent of ``statistics.output_path`` when the run
    writes no trajectory store (``statistics.trajectories`` is ``none``) and
    that path is set; else the parent of ``output_path`` (the trajectory
    file or Zarr store) when it is set; else the parent of
    ``statistics.output_path`` when set; else None.  Relative paths are
    resolved against the working folder.  Standard library only; nothing
    is created.

    Parameters
    ----------
    output_path : str or None
        The trajectory output path (``data.output_path``; empty or None: no
        trajectory store).
    statistics : StatisticsConfig or None
        The run's ``statistics:`` section.
    """
    stats_path = getattr(statistics, "output_path", None) if statistics is not None else None
    trajectories = getattr(statistics, "trajectories", None)
    no_store = getattr(trajectories, "kind", None) == "none"
    if no_store and stats_path:
        return Path(stats_path).resolve().parent
    if output_path:
        return Path(output_path).resolve().parent
    if stats_path:
        return Path(stats_path).resolve().parent
    return None


def resolve_generated_dir(run_folder: Optional[Path]) -> Optional[Path]:
    """The folder of the generated drivers of a run, without creating it.

    ``$KELP_GENERATED_DIR``; else ``<run_folder>/kelp_generated``; else
    ``$NUMBA_CACHE_DIR/kelp_generated``; else None (see
    :func:`kelp.backends.numba.driver_gen.resolve_generated_dir`, imported
    here on first use).
    """
    from kelp.backends.numba.driver_gen import resolve_generated_dir as _resolve
    return _resolve(run_folder)


# ---------------------------------------------------------------------------
# The numerical rules
# ---------------------------------------------------------------------------


def dz_min(mesh_kind: str, z_levels, depth, z_lo: float, z_hi: float, *, sigma=None) -> float:
    """The smallest full layer thickness between the depths ``z_lo`` and ``z_hi``, m.

    z-level and HEALPix meshes (``mesh_kind`` other than ``"sigma"``): the
    smallest ``z_levels[k+1] - z_levels[k]`` over the layers that overlap
    ``[z_lo, z_hi]`` and lie above the deepest wet bed (top shallower than
    ``max(depth)``); a layer cut by the range or by the bed counts with its
    full spacing.  ``inf`` when no layer qualifies.  Sigma meshes: the
    smallest ``|Δσ|`` of the sigma interfaces ``sigma`` times the median wet
    column depth (``median(depth[depth > 0])``); the range is not read.  ``sigma`` ``(K, N)``, the
    levels of every node: the median over the wet nodes of the thinnest layer of each.
    """
    depth = np.asarray(depth, dtype=np.float64)
    if mesh_kind == "sigma":
        if sigma is None or np.asarray(sigma).size < 2:
            raise ValueError("dz_min: a sigma mesh needs its sigma interfaces (mesh.sigma)")
        steps = np.abs(np.diff(np.asarray(sigma, dtype=np.float64), axis=0))
        if steps.ndim == 2:
            thinnest = (steps.min(axis=0) * depth)[depth > 0.0]
            return float(np.median(thinnest)) if thinnest.size else math.inf
        steps = steps[steps > 0.0]
        wet = depth[depth > 0.0]
        if steps.size == 0 or wet.size == 0:
            return math.inf
        return float(steps.min() * np.median(wet))
    if z_levels is None or np.asarray(z_levels).size < 2:
        raise ValueError("dz_min: the run has no vertical axis (no z-levels); valid: a 3-D "
                         "z-level, HEALPix or sigma mesh")
    z = np.asarray(z_levels, dtype=np.float64)
    deepest = float(depth.max()) if depth.size else 0.0
    top, bottom = z[:-1], z[1:]
    keep = (top < z_hi) & (bottom > z_lo) & (top < deepest)
    if not np.any(keep):
        return math.inf
    return float((bottom - top)[keep].min())


#: the log line of a module that keeps particles moving at the bed, with velocities on the
#: cell sides
_BED_STEPS_TEXT = ("the floor is a staircase of cells: a particle held at the bed moves with the "
                   "bottom current as far as the next higher step and stays in front of it while "
                   "the current points there; the run gives no transport up a slope along the bed")
#: the line of a module whose particles would leave the water at the sea surface
_BASE_OF_ICE_TEXT = ("under an ice shelf a particle that reaches the ice stays alive on its base; "
                     "surface_outcome holds in the open sea")


def _dz_min_sides(mesh, z_lo: float, z_hi: float) -> float:
    """:func:`dz_min` with velocities on the cell sides: the smallest thickness of the layers
    of the wet cells that overlap ``[z_lo, z_hi]``, each with its own thickness
    (:class:`kelp.core.side_grid.SideLayers`, ``thinnest``).  Moving layers: every layer as
    thick, and as deep, as with the least stretch of the records that were looked at."""
    sides = mesh.sides
    return sides.vertical.thinnest(z_lo, z_hi, sides.cell_levels[:sides.n_wet],
                                   1.0 if sides.moving is None else sides.moving.least)


# ---------------------------------------------------------------------------
# The context
# ---------------------------------------------------------------------------


def preflight_clock(*, temporal_interp: bool, sim_time_start: Optional[float], start_idx: int,
                    file_times, n_time_total: int, n_steps, dt: float,
                    time_dir: float, on_exhausted: str,
                    cycle: Optional[Tuple[float, float]]) -> Tuple[int, float, float]:
    """``(idx0, t_first, t_last)`` of the preflight context: the first record a run reads,
    the time of its first step and the time ``n_steps`` steps later along ``time_dir``.

    The run and ``kelp info`` both form them here, from the run clock's start
    (``start_idx``, ``sim_time_start`` and the record times ``file_times`` as
    :func:`kelp.readers.run_clock_start` resolves them, and each later
    realization's start from :func:`kelp.readers._realization_starts`), as the
    tracking loop does: ``idx0`` is the record the first step reads
    (``start_idx`` wrapped into the axis under ``on_exhausted: cycle``, else
    clipped into it); ``t_first`` is ``sim_time_start`` when a
    time-interpolated run sets it, else the unwrapped time of ``start_idx``
    (:func:`kelp.readers._index_to_sim_time`, whole forcing periods added
    under ``cycle``; the exact ``cycle`` period only for a time-interpolated
    run, as the loop), at ``start_idx * dt`` without record times.
    """
    from ..readers import _index_to_sim_time
    direction = 1 if time_dir >= 0 else -1
    n_time = int(n_time_total)
    cycling = on_exhausted == "cycle" and n_time > 0
    if cycling:
        idx0 = int(start_idx) % n_time
    else:
        idx0 = max(0, min(int(start_idx), n_time - 1))
    if temporal_interp and sim_time_start is not None:
        t_first = float(sim_time_start)
    elif file_times is not None and len(file_times) > idx0:
        t_first = float(_index_to_sim_time(
            int(start_idx), file_times, n_time, on_exhausted, dt=float(dt),
            cycle=(cycle if temporal_interp else None)))
    else:
        t_first = float(int(start_idx) if cycling else idx0) * float(dt)
    t_last = t_first + float(n_steps or 0) * float(dt) * direction
    return idx0, t_first, t_last


def build_context(config, mesh, *, dt, time_dir, integrator, time_units, calendar, t_first,
                  t_last, n_particles, particle_offset, release_step, seed_path,
                  first_record, stream_fields=None, primary_units=None,
                  release_z=None, primary_depths=None) -> PreflightContext:
    """The :class:`kelp.api.PreflightContext` of a run, from the values its caller has.

    Parameters
    ----------
    config : AppConfig
    mesh : Mesh
        ``z_levels`` is ``mesh.z_levels`` on z-level and HEALPix meshes and
        None on sigma meshes, where ``dz_min`` reads ``mesh.sigma``, and where the layers
        follow the bottom.
        ``mesh.metadata`` gives ``mesh_cut`` and ``bed_stepped`` (set by the
        reader) and the level table before ``mode.max_levels``
        (``sigma_full``); the element areas are formed on the first
        ``context.mesh_share()``.  With
        velocities on the cell sides ``depth`` holds the floors of the wet cells.
    dt, time_dir, integrator, time_units, calendar, t_first, t_last
        As the run resolved them.
    n_particles, particle_offset : int
    release_step : int array (P,) or None
        None: every particle released at step 0.
    seed_path : str or None
        The seed file (``data.inicloud``).  None, empty or a missing file:
        ``n_particles = 0``, ``seed_column(k)`` refuses and
        ``seed_weights()`` is None.
    first_record : callable or None
        Returns the payload of the record the run's global step 0 starts
        in; called once, on the first ``context.first_record()``.
    stream_fields : mapping or None
        ``{(stream, role): StreamFieldInfo}`` of the run's auxiliary streams
        (:func:`kelp.engine.streams.stream_field_infos`); None: empty.
    primary_units : mapping or None
        ``{source_var: units}`` of the scalars of the run's own output the
        modules read (:func:`primary_units`); None: empty.
    release_z : float array (P,) or None
        The release depth of each particle (the ``z`` of
        :func:`kelp.core.release.build_release_state`).  None: read here from
        the seed file and repeated ``time.n_pulses`` times.  Ignored without a
        seed file.
    primary_depths : mapping or None
        ``{source_var: whether it has a vertical dimension}`` of the same
        scalars (:func:`primary_depths`); None: empty.

    The context's ``modules`` is empty here; :func:`preflight_modules` fills
    it with the canonical configs of the resolved modules before a module
    sees it.
    """
    from . import capabilities

    facts = capabilities.run_facts(config)
    numerics = config.numerics
    diffusion = numerics.diffusion
    beaching = getattr(numerics, "beaching", None)
    has_seeds = bool(seed_path) and os.path.isfile(str(seed_path))
    if not has_seeds:
        n_particles = 0
    n_particles = int(n_particles)
    n_pulses = int(getattr(getattr(config, "time", None), "n_pulses", 1) or 1)
    if release_step is None:
        release_step = np.zeros(n_particles, dtype=np.int64)
    if not has_seeds:
        release_z = np.zeros(0)
    elif release_z is None:
        from ..core.release import read_seeds_with_release
        release_z = np.tile(read_seeds_with_release(str(seed_path))[2], n_pulses)
    stat_weights = getattr(getattr(config, "statistics", None), "weights", None)
    if stat_weights is not None:
        stat_weights = MappingProxyType({key: getattr(stat_weights, key, None)
                                         for key in ("property", "quantum", "max", "units")})
    sigma_mesh = getattr(mesh, "vertical_coord", "zlevel") == "sigma"
    z_levels = (np.asarray(mesh.z_levels, dtype=np.float64)
                if getattr(mesh, "vertical_coord", "zlevel") == "zlevel" else None)
    depth = np.asarray(mesh.depth, dtype=np.float64)
    sigma = np.asarray(mesh.sigma, dtype=np.float64) if sigma_mesh else None
    kind = "sigma" if sigma_mesh else "z_level"
    mesh_facts = getattr(mesh, "metadata", None) or {}
    full = mesh_facts.get("sigma_full")
    z_levels_full = (z_levels if z_levels is None or full is None
                     else np.abs(np.asarray(full, dtype=np.float64)))

    share: List[float] = []

    def mesh_share() -> float:
        if not share:
            from ..core.mesh import build_elem_areas
            share.append(float(build_elem_areas(mesh).sum()
                               / (4.0 * math.pi * float(mesh.r_earth) ** 2)))
        return share[0]

    on_sides, bed_layer = mesh.sides is not None and mesh.sides.vertical is not None, None
    if on_sides:
        # the bottom belongs to the cells: a node says nothing about it
        from ..numerics.side_velocity import cell_floor, cell_thickness
        wet = np.arange(mesh.sides.n_wet)
        depth = cell_floor(mesh, wet, np.ones(wet.size, dtype=bool))
        bed_layer = cell_thickness(mesh, wet, np.ones(wet.size, dtype=bool),
                                   mesh.sides.cell_levels[wet] - 1)[1]
    elif sigma_mesh and mesh.sigma_nodes is not None:
        bed_layer = ((mesh.sigma_nodes[-2] - mesh.sigma_nodes[-1])
                     * np.maximum(depth, float(numerics.Dmin)))[depth > 0.0]

    def seed_column(k: int) -> np.ndarray:
        if not has_seeds:
            raise ValueError(f"seed_column_{k}: the run has no seed file (data.inicloud is "
                             "empty or the file does not exist); valid: a seed file with at "
                             f"least {k} columns")
        from ..core.release import read_seed_column
        return np.tile(read_seed_column(str(seed_path), k), n_pulses)

    weights: List[Optional[np.ndarray]] = []

    def seed_weights() -> Optional[np.ndarray]:
        if not weights:
            from ..core.release import read_seed_weights_optional
            w = read_seed_weights_optional(str(seed_path)) if has_seeds else None
            if w is not None:
                w = np.tile(w, n_pulses)
                w.flags.writeable = False
            weights.append(w)
        return weights[0]

    cache: List[Any] = []

    def record() -> Any:
        if not cache:
            if first_record is None:
                raise ValueError("first_record: the run supplied no first record")
            cache.append(first_record())
        return cache[0]

    def layer(z_lo: float, z_hi: float) -> float:
        if on_sides:
            return _dz_min_sides(mesh, z_lo, z_hi)
        return dz_min(kind, z_levels, depth, z_lo, z_hi,
                      sigma=sigma if mesh.sigma_nodes is None else mesh.sigma_nodes)

    return PreflightContext(
        mesh_type=str(config.mesh.type), backend=facts.backend, vertical=facts.vertical,
        z_levels=z_levels, depth=depth, Dmin=float(numerics.Dmin),
        z0b_min=float(numerics.z0b_min), dt=float(dt), time_dir=float(time_dir),
        integrator=str(integrator), time_units=str(time_units), calendar=calendar,
        t_first=float(t_first), t_last=float(t_last), az_enabled=az_kick_runs(diffusion),
        az_const=float(diffusion.az_const), var_az=diffusion.var_az,
        n_particles=n_particles, particle_offset=int(particle_offset),
        release_step=np.asarray(release_step, dtype=np.int64), modules={},
        diffusion_seed=int(diffusion.seed), _seed_column=seed_column, _first_record=record,
        _dz_min=layer, stream_fields=dict(stream_fields or {}),
        _seed_weights=seed_weights, _primary_units=dict(primary_units or {}),
        ts_convention=str(config.data.ts_convention),
        resuspension=(str(beaching.resuspension) if getattr(beaching, "enabled", False)
                      else "never"),
        release_z=np.asarray(release_z, dtype=np.float64), _statistics_weights=stat_weights,
        _primary_depths=dict(primary_depths or {}),
        mesh_cut=mesh_facts.get("mesh_cut"),
        beaching_enabled=bool(getattr(beaching, "enabled", False)),
        z_levels_full=z_levels_full, bed_stepped=bool(mesh_facts.get("bed_stepped", False)),
        open_edges_known=mesh.sides is not None,
        maps=_map_texts(getattr(config.data, "maps", None)),
        _mesh_share=mesh_share, sigma=sigma,
        w_interp=str(getattr(numerics, "w_interp", "leastsq")),
        _least_stretch=(float(mesh.sides.moving.least)
                        if on_sides and mesh.sides.moving is not None else None),
        under_ice=particle_ceiling(config.mode, config.modules, mesh) is not None,
        depth_is_water=(not on_sides
                        or getattr(mesh.sides.vertical, "cell_metres", None) != "porous"),
        bed_layer=bed_layer)


def _map_texts(maps) -> Mapping[str, str]:
    """``context.maps`` of ``data.maps``."""
    if not maps:
        return MappingProxyType({})
    from .maps import map_text
    return MappingProxyType({name: map_text(spec) for name, spec in maps.items()})


def primary_units(resolved: Optional[ResolvedModules], ds) -> Dict[str, Optional[str]]:
    """``{source_var: units attribute or None}`` of the scalars of the run's own output the
    modules read once per step, from the opened dataset ``ds`` (no data read).

    Called before the modules' preflight, which may ask for them
    (``context.field_units``).

    Raises
    ------
    ValueError
        A variable the dataset does not hold; a variable whose units are not in the units
        class its requirement names.
    """
    out: Dict[str, Optional[str]] = {}
    fields = (*getattr(resolved, "primary_fields", ()), *getattr(resolved, "column_fields", ()))
    for f in fields:
        if f.source_var is None:        # the run's own velocity
            continue
        if f.source_var not in ds.variables:
            # the key of the module's section that names it
            section = getattr(resolved, "record", {}).get(f.module, {}).get("config", {})
            key = next((k for k, v in section.items() if v == f.source_var
                        or isinstance(v, (list, tuple)) and f.source_var in v), None)
            key = "" if key is None else f"{key}: "
            has = ", ".join(sorted(str(v) for v in ds.data_vars)) or "none"
            raise ValueError(f"modules.{f.module}: {key}the variable '{f.source_var}' is not in "
                             f"the run's dataset (needed once per step for {f.role}); valid: a "
                             f"variable of data.ncinput or data.ncinput_scalars (there: {has})")
        units = ds[f.source_var].attrs.get("units")
        units = None if units is None else str(units).strip()
        if f.units is not None:
            from .units import UNIT_CLASSES, units_class
            if units_class(units) != f.units:
                shown = "no units attribute" if units is None else f"the units {units!r}"
                raise ValueError(f"modules.{f.module}: the variable '{f.source_var}' of the run's "
                                 f"dataset has {shown}; {f.role} needs {f.units}, and KELP "
                                 f"converts no units; valid: {', '.join(UNIT_CLASSES[f.units])}")
        out[f.source_var] = units
    return out


def _bind_field_units(m, context: PreflightContext):
    """``context.field_units`` of the resolved module ``m``: the units of a field ``m``
    requests, by stream and role.  A primary role goes through the module's own
    requirement to its ``source_var``, so two modules may give one role to two variables."""
    from .registry import _PASSIVE_PRIMARY, _expand_stream_fields, _primary_source
    source: Dict[str, str] = {}
    streams = set()
    for req in m.module.required_fields():
        if _primary_source(req) is not None:
            source[req.var] = _primary_source(req)
        elif req.stream != _PASSIVE_PRIMARY[0]:
            for f in _expand_stream_fields(m.name, m.module_id, req):
                streams.update((f.stream, r) for r in (f.role, f.north) if r is not None)

    def field_units(stream: str, role: str) -> Optional[str]:
        if stream == _PASSIVE_PRIMARY[0] and role in source:
            if source[role] not in context._primary_units:
                raise ValueError(f"modules.{m.name}: field_units('{stream}', '{role}'): the "
                                 "context holds no units of the run's dataset; valid: "
                                 "build_context(primary_units=primary_units(resolved, ds))")
            return context._primary_units[source[role]]
        if (stream, role) in streams:
            info = context.stream_field(stream, role)
            return None if info is None else info.units
        raise ValueError(f"modules.{m.name}: field_units('{stream}', '{role}'): the module "
                         "requests no such field; valid: a role of its field requirements")

    return field_units


def primary_depths(resolved: Optional[ResolvedModules], ds, mesh_type: str,
                   on_sides: bool = False) -> Dict[str, bool]:
    """``{source_var: whether it has a vertical dimension}`` of the scalars of the run's own
    output the modules read once per step, by the rule of the mesh type's reader (dimension
    names only, no data read; the variables are in ``ds``: :func:`primary_units`).

    ``on_sides``: the mesh has velocities on the cell sides (``mesh.sides``); its readers
    name the vertical dimension ``z``."""
    out: Dict[str, bool] = {}
    for name in getattr(resolved, "primary_scalars", ()):
        dims = tuple(ds[name].dims)
        if mesh_type == "fesom2":
            from ..readers.fesom2 import _VERT_DIMS
            out[name] = any(d in _VERT_DIMS for d in dims)
        elif mesh_type == "healpix":
            from ..readers.healpix import _vertical_dim
            out[name] = _vertical_dim(ds[name]) is not None
        elif mesh_type == "fesom14":
            from ..readers.fesom14.reader import _classify, _is_levelwise
            out[name] = _classify(dims, _is_levelwise(ds)) in ("levelwise", "nodes3d")
        else:
            from ..readers import _VERTICAL_DIM_HINTS
            out[name] = any((d in _VERTICAL_DIM_HINTS and d != "time") or (on_sides and d == "z")
                            for d in dims)
    return out


def _bind_field_has_depth(m, context: PreflightContext):
    """``context.field_has_depth`` of the resolved module ``m``, bound as
    :func:`_bind_field_units`."""
    from .registry import _PASSIVE_PRIMARY, _expand_stream_fields, _primary_source
    source: Dict[str, str] = {}
    levels: Dict[tuple, Optional[str]] = {}
    for req in m.module.required_fields():
        if _primary_source(req) is not None:
            source[req.var] = _primary_source(req)
        elif req.stream != _PASSIVE_PRIMARY[0]:
            for f in _expand_stream_fields(m.name, m.module_id, req):
                levels.update({(f.stream, r): f.level for r in (f.role, f.north)
                               if r is not None})

    def field_has_depth(stream: str, role: str) -> bool:
        call = f"modules.{m.name}: field_has_depth('{stream}', '{role}')"
        if stream == _PASSIVE_PRIMARY[0] and role in source:
            if source[role] not in context._primary_depths:
                raise ValueError(f"{call}: the context holds no dimensions of the run's dataset; "
                                 "valid: build_context(primary_depths=primary_depths(resolved, "
                                 "ds, mesh_type))")
            return context._primary_depths[source[role]]
        if (stream, role) in levels:
            info = context.stream_field(stream, role)
            if info is None:
                raise ValueError(f"{call}: the context holds no fields of the run's streams; "
                                 "valid: build_context(stream_fields=stream_field_infos(plans))")
            return bool(info.has_depth) and levels[(stream, role)] is None
        raise ValueError(f"{call}: the module requests no such field; valid: a role of its field "
                         "requirements")

    return field_has_depth


# ---------------------------------------------------------------------------
# Checks of a module's preflight result
# ---------------------------------------------------------------------------


def _is_real(value) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, (bool, np.bool_))


def _positive_bound(where: str, value) -> float:
    if not (_is_real(value) and math.isfinite(float(value)) and float(value) > 0.0):
        raise ValueError(f"{where} {value!r}; valid: a finite number > 0 (s)")
    return float(value)


def _constant(where: str, value) -> float:
    if not _is_real(value):
        raise ValueError(f"{where}: {value!r} is a {type(value).__name__}; valid: a finite "
                         "real number (int or float, not a boolean)")
    if isinstance(value, numbers.Integral):
        if abs(int(value)) > _INT_LIMIT:
            raise ValueError(f"{where}: {value!r}; valid: an integer of magnitude <= 2**53 "
                             "(exact in float64)")
        return float(int(value))
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{where}: {value!r}; valid: a finite real number")
    return value


def _module_error(name: str, exc: Exception) -> ValueError:
    text = str(exc)
    if text.startswith(f"modules.{name}"):
        return ValueError(text)
    return ValueError(f"modules.{name}: {text}")


def _check_result(name: str, pf) -> Dict[str, float]:
    """The run constants of ``pf`` as floats; refuses a result that is not a Preflight, a guard
    bound that is not a finite number > 0 and a constant that is not a finite real number."""
    if not isinstance(pf, Preflight):
        raise TypeError(f"modules.{name}: preflight must return a kelp.api.Preflight, got "
                        f"{type(pf).__name__}")
    for g in pf.substep_guards:
        _positive_bound(f"modules.{name}: the sub-step guard {g.name!r}: dt_sub_max",
                        g.dt_sub_max)
    for g in pf.outer_guards:
        _positive_bound(f"modules.{name}: the outer-step guard {g.name!r}: dt_max", g.dt_max)
    constants: Dict[str, float] = {}
    for key, value in pf.constants.items():
        if not isinstance(key, str):
            raise ValueError(f"modules.{name}: Preflight.constants: the name {key!r} is not a "
                             "str")
        constants[key] = _constant(f"modules.{name}: Preflight.constants[{key!r}]", value)
    return constants


def _check_attributes(name: str, attrs) -> Dict[str, object]:
    """The module's attributes: names ``<name>_<...>``; values str, int, float or a tuple of
    floats."""
    if not isinstance(attrs, Mapping):
        raise ValueError(f"modules.{name}: attributes must return a mapping of name to value, got "
                         f"{type(attrs).__name__}")
    prefix = f"{name}_"
    out: Dict[str, object] = {}
    for key, value in attrs.items():
        if not (isinstance(key, str) and key.startswith(prefix) and len(key) > len(prefix)):
            raise ValueError(f"modules.{name}: attribute {key!r}: the name must start with "
                             f"{prefix!r}; valid: {prefix}<name> (the names {_CORE_PREFIX}* "
                             "belong to the vertical column step)")
        where = f"modules.{name}: attribute {key!r}"
        valid = "valid: a str, an int, a finite float or a tuple of finite floats"
        if isinstance(value, str):
            out[key] = value
        elif isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{where}: {value!r} is a boolean; {valid}")
        elif isinstance(value, numbers.Integral):
            out[key] = int(value)
        elif isinstance(value, numbers.Real):
            if not math.isfinite(float(value)):
                raise ValueError(f"{where}: {value!r} is not finite; {valid}")
            out[key] = float(value)
        elif type(value) is tuple:
            items = []
            for item in value:
                if not (_is_real(item) and math.isfinite(float(item))):
                    raise ValueError(f"{where}: the item {item!r}; {valid}")
                items.append(float(item))
            out[key] = tuple(items)
        else:
            raise ValueError(f"{where}: {type(value).__name__} value; {valid}")
    return out


# ---------------------------------------------------------------------------
# The preflight
# ---------------------------------------------------------------------------


def _bound(resolved: ResolvedModules, hook: str):
    from kelp.backends.numba.driver_gen import bind_kernel
    return tuple(bind_kernel(spec, m.module_id) for m in resolved.modules for spec in m.kernels
                 if spec.hook == hook)


def _under_ice(m):
    """The module ``m`` with the kernels it has for a run with particles below an ice shelf."""
    kernels = getattr(m.module, "kernels_under_ice", None)
    return m if kernels is None else dataclasses.replace(m, kernels=tuple(kernels()))


def _refuse_far_samples(resolved: ResolvedModules, context: PreflightContext) -> None:
    """Under an ice shelf a field of a stream with a depth, taken with ``numerics.sample_interp``
    ``leastsq`` or ``idw``, holds water of nodes that lie in the ice there
    (:func:`kelp.side_checks.refuse_under_ice` says it of the run's own output)."""
    method = resolved.facts.sample_interp
    deep = [f"{f.stream}.{f.role}" for f in resolved.stream_fields if f.level != "top"
            and (info := context.stream_fields.get((f.stream, f.role))) is not None
            and info.has_depth]
    if deep and method in ("leastsq", "idw"):
        raise ValueError(
            f"numerics.sample_interp {method!r} is not supported in 3-D on a mesh with ice-shelf "
            f"cavities for a field with a depth (data.aux_streams: {', '.join(deep)}): it takes "
            "values of neighbours that may lie in the ice; set barycentric (or nearest)")


def _render(kernels, hook: str, kind: str, properties=(), *, stretch: bool = False,
            tops: bool = False):
    """``(source, fingerprint, layout, kernels)`` of a driver: rendered and walked, no file.
    ``properties`` (the run's ``PropertySpec`` objects) give the dtypes of the properties a
    ``post_step``, ``update_state`` or ``post_resolve`` kernel writes; ``stretch`` is
    ``ColumnPlan.kick_stretch``, for the column driver, ``tops`` ``ColumnPlan.tops``, for that and
    the post-step driver."""
    from kelp.backends.numba import hook_drivers
    from kelp.backends.numba.fingerprint import fingerprint_from_walk, walk_for_driver
    layout = hook_drivers.layout_of(kernels, hook, properties=properties)
    render = {"init": hook_drivers.render_init_driver,
              "column": hook_drivers.render_column_driver,
              "post": hook_drivers.render_post_driver,
              "add": hook_drivers.render_add_driver,
              "update": hook_drivers.render_update_driver,
              "resolve": hook_drivers.render_resolve_driver,
              "lock": hook_drivers.render_lock_driver,
              "field_lock": hook_drivers.render_field_lock_driver}[kind]
    variant = {name: True for name, on in (("stretch", stretch), ("tops", tops)) if on}
    source = render(kernels, layout, **variant)
    walked = walk_for_driver([k.spec.function for k in kernels], hook_drivers.TEMPLATE_ROOTS[kind])
    return source, fingerprint_from_walk(source, walked), layout, tuple(kernels)


#: the start of a warning's line among the preflight lines
_WARNING_LINE = "  warning: "


def _warn(text: str, lines: List[str], told: Optional[set]) -> None:
    """The line of a warning; issued as a UserWarning unless ``told`` (the texts already
    issued; None: issue nothing) holds it."""
    if told is not None and text not in told:
        told.add(text)
        warnings.warn(text, UserWarning, stacklevel=3)
    lines.append(f"{_WARNING_LINE}{text}")


def _module_preflight(method, context: PreflightContext) -> Tuple[Preflight, List[str]]:
    """``method(context)`` and the texts of the UserWarnings the module gives in it (each
    once); any other warning passes on."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pf = method(context)
    texts: List[str] = []
    for w in caught:
        if w.category is not UserWarning:
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
        elif str(w.message) not in texts:
            texts.append(str(w.message))
    return pf, texts


def _half_step(guard: str) -> str:
    """How to see whether the bound of a layer crossing matters, which takes the thinnest layer
    of the whole mesh; empty for the other guards."""
    return ("; a second run with half the present step shows whether the result needs it"
            if guard.startswith("layer crossing") else "")


def _beyond(bounds, step: float, label: str) -> str:
    """The count text of a guard's per-particle bounds: the particles whose own bound the
    run's ``step`` exceeds (empty without bounds)."""
    if bounds is None:
        return ""
    total = int(bounds.size)
    n = int(np.count_nonzero(bounds < step))
    share = n / total if total else 0.0
    return (f"; the {label} of {step:g} s exceeds the own bound of {n} of {total} particles "
            f"({share:.3%})")


def _without_particle_bounds(pf: Preflight) -> Preflight:
    """``pf`` with its guards' per-particle bounds dropped (one float per particle each)."""
    if not any(g.particle_bounds is not None
               for g in pf.substep_guards + pf.outer_guards):
        return pf
    return dataclasses.replace(
        pf,
        substep_guards=tuple(dataclasses.replace(g, particle_bounds=None)
                             for g in pf.substep_guards),
        outer_guards=tuple(dataclasses.replace(g, particle_bounds=None)
                           for g in pf.outer_guards))


def _value_text(value) -> str:
    if isinstance(value, float):
        return f"{value:g}"
    if isinstance(value, tuple):
        return "(" + ", ".join(f"{v:g}" for v in value) + ")"
    if isinstance(value, str):
        return repr(value)
    return str(value)


def preflight_modules(resolved: Optional[ResolvedModules], context: PreflightContext, *,
                      diffusion=None, warn: bool = True, told: Optional[set] = None,
                      fits: Optional[Callable[[float], Optional[str]]] = None
                      ) -> Optional[ResolvedModules]:
    """The preflight of the modules of a run: a new ``ResolvedModules`` with each module's
    ``preflight`` and the run's ``plan`` (a :class:`ColumnPlan`).

    Pure: modules' ``preflight`` and ``attributes`` are called, the drivers
    are rendered and walked, no file is written and no folder created.

    Parameters
    ----------
    resolved : ResolvedModules or None
        None gives None.
    context : PreflightContext
        From :func:`build_context`.
    diffusion : DiffusionConfig, optional
        ``numerics.diffusion``: the key ``az_dt_sub_max`` (unset without it).
    warn : bool
        Issue the warnings (the guards' and the modules' own) as UserWarnings;
        False (``kelp info``, which prints the lines): only their lines
        ``  warning: ...`` in ``plan.lines``.
    told : set, optional
        The warning texts already issued (updated): none is issued twice.
    fits : callable, optional
        ``limit -> "dt = <s> s"``: the largest step at most ``limit`` seconds long that lands on
        the records of the run, or None (:func:`kelp.readers.fitting_dt`); the text of an outer
        guard names it.  Without it the text gives the guard's limit alone.

    Raises
    ------
    ValueError
        Before any output, naming the key and the valid values: when the
        column step is active, ``az_dt_sub_max`` not a finite number > 0 (a reader
        without an ``A_z`` field is refused before,
        :func:`kelp.readers.check_az_source`); a module's refusal
        (``modules.<name>: ...``), a guard bound that is not a finite number
        > 0, a constant that is not a finite real number, a ``const.<name>``
        or ``const_int.<name>`` a kernel reads that its module's
        ``Preflight.constants`` does not give, an ``offset_const`` of a
        field requirement it does not give, a ``const_int.<name>`` whose
        value is not integral with a magnitude <= 2**53, a seed
        column an init kernel reads that the seed file lacks,
        a module attribute with a name outside ``<module>_*``, a name the
        core writes (:data:`CORE_ATTRIBUTES`, ``restart_*``) or another module
        writes, or a value of another type; after the modules' own
        preflights, a running column step with a term that reads
        ``n_j2000`` when ``context.calendar`` is None (no calendar epoch) or
        a calendar :func:`kelp.engine.solar_time.calendar_mapping` does not
        map (``modules.<name>: kernel <fn>: ...``).  Such a term adds the
        line ``Solar time: calendar <c>, mapping <m>``.  A ``post_step``
        kernel that reads ``cal_md0``, ``cal_md`` or ``cal_dyear`` when
        ``context.calendar`` is None (:data:`NO_CALENDAR_EPOCH_TEXT`) or a
        calendar :func:`kelp.engine.solar_time.calendar_md` does not handle
        (``modules.<name>: kernel <fn>: ...``).
    """
    if resolved is None:
        return None
    if context.under_ice:
        _refuse_far_samples(resolved, context)
        resolved = dataclasses.replace(resolved, modules=tuple(map(_under_ice, resolved.modules)))
    dt = abs(float(context.dt))
    active = column_active(resolved)
    kick = active and bool(context.az_enabled)
    has_terms = active and any(spec.hook == _COLUMN for m in resolved.modules
                               for spec in m.kernels)
    runs = has_terms or kick
    sub_key = getattr(diffusion, "az_dt_sub_max", None)
    if active:
        check_az_dt_sub_max(diffusion)
    context = dataclasses.replace(
        context, modules={m.name: m.config for m in resolved.modules},
        statuses=frozenset(ParticleStatus(c).name for c in resolved.declared.statuses))
    asked: List[bool] = []              # a module asked for the thinnest layer
    if context._least_stretch is not None:
        thinnest = context._dz_min

        def noted(z_lo: float, z_hi: float) -> float:
            asked.append(True)
            return thinnest(z_lo, z_hi)
        context = dataclasses.replace(context, _dz_min=noted)

    told = (set() if told is None else told) if warn else None
    results: Dict[str, Preflight] = {}
    module_warnings: Dict[str, List[str]] = {}
    constants: Dict[str, Dict[str, float]] = {}
    for m in resolved.modules:
        method = getattr(m.module, "preflight", None)
        try:
            pf, module_warnings[m.name] = (
                _module_preflight(method, dataclasses.replace(
                    context, _field_units=_bind_field_units(m, context),
                    _field_has_depth=_bind_field_has_depth(m, context)))
                if method is not None else (Preflight(), []))
        except ValueError as exc:
            raise _module_error(m.name, exc) from exc
        constants[m.name] = _check_result(m.name, pf)
        results[m.name] = pf
        for f in getattr(resolved, "column_fields", ()):
            if (f.module == m.name and f.offset_const is not None
                    and f.offset_const not in constants[m.name]):
                raise ValueError(f"modules.{m.name}: {f.evaluator} of '{f.source_var}' ({f.role}): "
                                 f"offset_const {f.offset_const!r} is not a run constant of the "
                                 "module; valid: the names of its Preflight.constants "
                                 f"({', '.join(sorted(constants[m.name])) or 'none'})")
        for spec in m.kernels:
            for x in spec.inputs:
                if not x.startswith((_CONST, _CONST_INT)):
                    continue
                const = x[x.index(".") + 1:]
                if const not in constants[m.name]:
                    fn = getattr(spec.function, "__name__", repr(spec.function))
                    given = ", ".join(sorted(constants[m.name])) or "none"
                    raise ValueError(f"modules.{m.name}: kernel {fn}: {x} is not a run constant "
                                     f"of the module; valid: the names of its "
                                     f"Preflight.constants ({given})")
                if x.startswith(_CONST_INT):
                    value = constants[m.name][const]
                    if not value.is_integer() or abs(value) > _INT_LIMIT:
                        fn = getattr(spec.function, "__name__", repr(spec.function))
                        raise ValueError(f"modules.{m.name}: kernel {fn}: {x} = {value!r} is not "
                                         "an integer; valid: an integral value with |value| <= "
                                         "2**53")
        seen = set()
        for spec in m.kernels:
            if spec.hook != _INIT:
                continue
            for x in spec.inputs:
                if x.startswith(_SEED_COLUMN) and x not in seen:
                    seen.add(x)
                    try:
                        context.seed_column(int(x[len(_SEED_COLUMN):]))
                    except ValueError as exc:
                        raise _module_error(m.name, exc) from exc

    # the solar time argument: a running column term that reads n_j2000 needs the calendar
    # epoch of the forcing axis and a calendar the solar time maps
    solar_mapping = None
    if has_terms:
        for m in resolved.modules:
            for spec in m.kernels:
                if spec.hook != _COLUMN or "n_j2000" not in spec.inputs:
                    continue
                fn = getattr(spec.function, "__name__", repr(spec.function))
                if context.calendar is None:
                    raise ValueError(f"modules.{m.name}: kernel {fn}: {NO_EPOCH_TEXT}")
                from .solar_time import calendar_mapping
                try:
                    solar_mapping = calendar_mapping(context.calendar)
                except ValueError as exc:
                    raise ValueError(f"modules.{m.name}: kernel {fn}: {exc}") from exc

    # the calendar inputs: a post_step kernel that reads cal_md0, cal_md or cal_dyear needs the
    # calendar epoch of the forcing axis and a calendar calendar_md handles
    # an update_state kernel that reads n_j2000 needs the same (it runs in every run with it,
    # not only with column terms)
    frozen = set(getattr(resolved, "frozen_backward", ()) or ())
    for m in resolved.modules:
        if m.name in frozen:
            continue
        for spec in m.kernels:
            if spec.hook != _UPDATE or "n_j2000" not in spec.inputs:
                continue
            fn = getattr(spec.function, "__name__", repr(spec.function))
            if context.calendar is None:
                raise ValueError(f"modules.{m.name}: kernel {fn}: {NO_EPOCH_TEXT}")
            from .solar_time import calendar_mapping
            try:
                solar_mapping = calendar_mapping(context.calendar)
            except ValueError as exc:
                raise ValueError(f"modules.{m.name}: kernel {fn}: {exc}") from exc

    for m in resolved.modules:
        for spec in m.kernels:
            if spec.hook != _POST or not set(_CALENDAR_INPUTS) & set(spec.inputs):
                continue
            fn = getattr(spec.function, "__name__", repr(spec.function))
            if context.calendar is None:
                raise ValueError(f"modules.{m.name}: kernel {fn}: {NO_CALENDAR_EPOCH_TEXT}")
            from .solar_time import calendar_md
            try:
                calendar_md(float(context.t_first), context.time_units, context.calendar)
            except ValueError as exc:
                raise ValueError(f"modules.{m.name}: kernel {fn}: {exc}") from exc

    # the number of sub-steps
    n_sub = 1
    if kick:
        n_sub = max(n_sub, az_sub_steps(dt, sub_key, context.var_az))
    for pf in results.values():
        n_sub = max(n_sub, pf.n_sub)
        for g in pf.substep_guards:
            if g.action == "set":
                n_sub = max(n_sub, math.ceil(dt / float(g.dt_sub_max)))
    dt_sub = dt / n_sub

    lines: List[str] = []
    if runs:
        what = []
        if kick:
            what.append("the A_z kick" + (f" (A_z = {context.var_az})" if context.var_az else ""))
        n_terms = sum(1 for m in resolved.modules for s in m.kernels if s.hook == _COLUMN)
        if n_terms:
            what.append(f"{n_terms} vertical velocity term" + ("s" if n_terms > 1 else ""))
        lines.append(f"  {'Column step:':<19}N_sub {n_sub}, dt_sub {dt_sub:g} s, "
                     + " and ".join(what))
    if solar_mapping is not None:
        lines.append(f"  {'Solar time:':<19}calendar {context.calendar}, mapping {solar_mapping}")
    if active and not kick and sub_key is not None:
        _warn("numerics.diffusion.az_dt_sub_max: no effect in this run (the A_z kick is off)",
              lines, told)
    # the sub-step guards only when sub-steps run; the outer guards always
    for m in resolved.modules:
        pf = results[m.name]
        if runs:
            for g in pf.substep_guards:
                if g.action == "warn" and dt_sub > float(g.dt_sub_max):
                    need = math.ceil(dt / float(g.dt_sub_max))
                    detail = f" ({g.detail})" if g.detail else ""
                    _warn(f"modules.{m.name}: the sub-step guard {g.name!r}{detail} needs dt_sub "
                          f"<= {float(g.dt_sub_max):g} s; the run's dt_sub is {dt_sub:g} s; "
                          f"N_sub = {need} satisfies it"
                          + _beyond(g.particle_bounds, dt_sub, "dt_sub"), lines, told)
        for g in pf.outer_guards:
            if dt > float(g.dt_max):
                detail = f" ({g.detail})" if g.detail else ""
                step = None if fits is None else fits(float(g.dt_max))
                cure = (f"a dt of at most {float(g.dt_max):g} s that fits the records satisfies it"
                        if step is None else
                        f"{step} satisfies it and fits the records")
                _warn(f"modules.{m.name}: the outer-step guard {g.name!r}{detail} needs "
                      f"|dt| <= {float(g.dt_max):g} s; the run's dt is {dt:g} s; "
                      f"{cure} (more sub-steps do not help)" + _half_step(g.name)
                      + _beyond(g.particle_bounds, dt, "dt"), lines, told)
        for text in module_warnings[m.name]:
            _warn(text, lines, told)
        # the module's own lines (Preflight.notes), after its guard lines
        label = f"modules.{m.name}:"
        label = f"{label:<19}" if len(label) < 19 else f"{label} "
        for note in pf.notes:
            lines.append(f"  {label}{note}")
        if (m.capability.mesh == "side" and context.vertical == "z_level"
                and m.config.get("bed_outcome") == "clamp_alive"):
            lines.append(f"  {label}{_BED_STEPS_TEXT}")
        if (context.under_ice
                and m.optional.get("boundaries", Boundaries()).surface != Outcome.CLAMP_ALIVE):
            lines.append(f"  {label}{_BASE_OF_ICE_TEXT}")
    # the per-particle bounds served the lines only: the stored results keep none
    results = {name: _without_particle_bounds(pf) for name, pf in results.items()}

    # the attributes
    attributes: Dict[str, object] = {}
    if runs:
        attributes["column_n_sub"] = int(n_sub)
        attributes["column_dt_sub_s"] = float(dt_sub)
        if kick:
            longest = az_dt_sub_max(sub_key, context.var_az)
            if longest is not None:
                attributes["column_az_dt_sub_max_s"] = float(longest)
    run_substeps = RunSubsteps(n_sub=int(n_sub), dt_sub=float(dt_sub))
    for m in resolved.modules:
        method = getattr(m.module, "attributes", None)
        if method is None:
            continue
        try:
            got = method(results[m.name], run_substeps)
        except ValueError as exc:
            raise _module_error(m.name, exc) from exc
        for key, value in _check_attributes(m.name, got).items():
            if key in CORE_ATTRIBUTES or key.startswith(RESERVED_ATTRIBUTE_PREFIXES):
                raise ValueError(f"modules.{m.name}: attribute {key!r} is a global attribute "
                                 "the core writes; valid: another name <module>_<name>")
            if key in attributes:
                raise ValueError(f"modules.{m.name}: attribute {key!r} is written by another "
                                 "module of the run; valid: a name no other module writes")
            attributes[key] = value
    if attributes:
        lines.append(f"  {'Attributes:':<19}" + ", ".join(
            f"{k} = {_value_text(v)}" for k, v in attributes.items()))

    # the drivers (rendered and walked, never written here)
    init = column = None
    kick_stretch = (kick and bool(context.var_az)
                    and (context._least_stretch is not None or context.vertical == "sigma"))
    if any(spec.hook == _INIT for m in resolved.modules for spec in m.kernels):
        init = _render(_bound(resolved, _INIT), _INIT, "init")
    if runs:
        column = _render(_bound(resolved, _COLUMN), _COLUMN, "column", stretch=kick_stretch,
                         tops=context.under_ice)
    post = None
    if any(spec.hook == _POST for m in resolved.modules for spec in m.kernels):
        post = _render(_bound(resolved, _POST), _POST, "post", resolved.properties,
                       tops=context.under_ice)
    # one velocity_add driver per kernel, in module order
    add = None
    if any(spec.hook == _ADD for m in resolved.modules for spec in m.kernels):
        add = tuple(_render((kernel,), _ADD, "add") for kernel in _bound(resolved, _ADD))
    # the update_state driver of Stage 2: the kernels in module order, a module frozen in this
    # backward run left out (its kernel is skipped and draws nothing)
    update = None
    updating = ()
    if any(spec.hook == _UPDATE for m in resolved.modules if m.name not in frozen
           for spec in m.kernels):
        updating = tuple(k for k in _bound(resolved, _UPDATE)
                         if not any(m.module_id == k.module_id and m.name in frozen
                                    for m in resolved.modules))
    if updating:
        update = _render(updating, _UPDATE, "update", resolved.properties)
    # the post_resolve driver of Stage 7b: the kernels in module order
    resolve = None
    if any(spec.hook == _RESOLVE for m in resolved.modules for spec in m.kernels):
        resolve = _render(_bound(resolved, _RESOLVE), _RESOLVE, "resolve", resolved.properties)
    # the velocity_lock driver: the run's one lock kernel
    lock = None
    if any(spec.hook == _LOCK for m in resolved.modules for spec in m.kernels):
        lock = _render(_bound(resolved, _LOCK), _LOCK,
                       "field_lock" if resolved.field_lock else "lock")

    plan = ColumnPlan(
        active=active, runs=runs, kick=kick, n_sub=int(n_sub), dt_sub=float(dt_sub),
        attributes=MappingProxyType(attributes), lines=tuple(lines), init=init, column=column,
        constants=MappingProxyType({k: MappingProxyType(v) for k, v in constants.items()}),
        post=post, add=add, update=update, resolve=resolve, lock=lock, kick_stretch=kick_stretch,
        dz_min_stretch=context._least_stretch if asked else None, tops=context.under_ice)
    modules = tuple(dataclasses.replace(m, preflight=results[m.name]) for m in resolved.modules)
    return dataclasses.replace(resolved, modules=modules, plan=plan)


def _driver_names(resolved: ResolvedModules) -> Tuple[Optional[str], ...]:
    plan = resolved.plan
    names = tuple(None if d is None else d[1] for d in (plan.init, plan.column, plan.post))
    names += tuple(d[1] for d in (plan.add or ()))
    if plan.update is not None:
        names += (("update", plan.update[1]),)
    if getattr(plan, "resolve", None) is not None:
        names += (("resolve", plan.resolve[1]),)
    if getattr(plan, "lock", None) is not None:
        names += (("lock", plan.lock[1]),)
    return names


def preflight_realizations(resolved: Optional[ResolvedModules], starts: Sequence[Any],
                           context_of: Callable[[Any], PreflightContext], *,
                           diffusion=None, warn: bool = True,
                           fits: Optional[Callable[[float], Optional[str]]] = None
                           ) -> Tuple[Optional[ResolvedModules], ...]:
    """The preflight of every realization of a run (``time.num_runs``), in order.

    Each realization starts at its own record, so each gets its own
    :func:`preflight_modules` on ``context_of(start)``: its context
    (``t_first``, ``t_last``, the first record), constants, guards,
    warnings and attributes.  Realizations with one start share one
    preflight (a run whose realizations all start together is preflighted
    once, as a single run).  The run and ``kelp info`` call it before any
    output, so a refusal of a later realization writes nothing.

    Parameters
    ----------
    resolved : ResolvedModules or None
        None gives one None per start.
    starts : sequence of hashable
        The start of each realization (``(start_idx, sim_time_start)`` of
        :func:`kelp.readers._realization_starts`).
    context_of : callable
        ``start -> PreflightContext`` (:func:`build_context` on the clock of
        :func:`preflight_clock` at that start).
    diffusion : DiffusionConfig, optional
        As for :func:`preflight_modules`.
    warn : bool
        As for :func:`preflight_modules`; a text several realizations give is
        issued once.
    fits : callable, optional
        As for :func:`preflight_modules`; one step for all realizations.

    Raises
    ------
    ValueError
        The refusals of :func:`preflight_modules`; the drivers of a later
        realization differing from realization 0's (the drivers do not depend
        on the clock and are built once: a module whose preflight changes what
        its kernels compile is refused).
    """
    if resolved is None:
        return tuple(None for _ in starts)
    done: Dict[Any, ResolvedModules] = {}
    told: set = set()
    out: List[ResolvedModules] = []
    for start in starts:
        if start not in done:
            done[start] = preflight_modules(resolved, context_of(start), diffusion=diffusion,
                                            warn=warn, told=told, fits=fits)
        out.append(done[start])
    first = _driver_names(out[0])
    for n, r in enumerate(out[1:], 1):
        if _driver_names(r) != first:
            raise ValueError(f"the generated drivers of realization {n} differ from those of "
                             "realization 0 (a module's preflight changed the code or the "
                             "values its kernels compile); valid: kernels that read the run's "
                             "clock through Preflight.constants")
    return tuple(out)


def realization_lines(preflighted: Sequence[Optional[ResolvedModules]], *,
                      run_folder: Optional[Path] = None, folder_line: bool = False,
                      with_warnings: bool = True) -> Tuple[str, ...]:
    """The preflight lines of the realizations of a run (:func:`preflight_realizations`).

    Realization 0's :func:`preflight_lines` (with ``run_folder`` and
    ``folder_line``), then, for each later realization whose lines differ
    from realization 0's, its lines, each prefixed ``Realization <n>:``.
    One realization, or realizations with one start: realization 0's lines
    alone, as a single run prints them.  ``with_warnings`` False (the run, which
    issues them) leaves the ``warning:`` lines out.
    """
    if not preflighted:
        return ()
    def shown(resolved, **kw):
        return tuple(x for x in preflight_lines(resolved, **kw)
                     if with_warnings or not x.startswith(_WARNING_LINE))

    lines = list(shown(preflighted[0], run_folder=run_folder, folder_line=folder_line))
    base = shown(preflighted[0])
    for n, r in enumerate(preflighted[1:], 1):
        own = shown(r)
        if own != base:
            lines.extend(f"  Realization {n}: {line.lstrip()}" for line in own)
    return tuple(lines)


def preflight_lines(resolved: Optional[ResolvedModules], *, run_folder: Optional[Path] = None,
                    folder_line: bool = False) -> Tuple[str, ...]:
    """The preflight lines of ``kelp info`` and the run log.

    ``resolved.plan.lines`` (none without modules or without a plan), then,
    with ``folder_line`` and only when a driver would be built (an init
    driver, a running column step, a ``post_step``, an ``update_state``, a
    ``velocity_add``, a ``post_resolve`` or a ``velocity_lock`` kernel), the folder of
    the generated drivers from :func:`resolve_generated_dir` (``none: set
    KELP_GENERATED_DIR`` when there is none); no folder is created.
    """
    plan = getattr(resolved, "plan", None)
    if plan is None:
        return ()
    lines = list(plan.lines)
    if folder_line and (plan.init is not None or plan.column is not None
                        or plan.post is not None or plan.add is not None
                        or plan.update is not None
                        or getattr(plan, "resolve", None) is not None
                        or getattr(plan, "lock", None) is not None):
        folder = resolve_generated_dir(run_folder)
        lines.append(f"  {'Driver folder:':<19}"
                     + (str(folder) if folder is not None else "none: set KELP_GENERATED_DIR"))
    return tuple(lines)


def check_preflighted(resolved: Optional[ResolvedModules], *, kick_runs: bool) -> None:
    """Refuse modules that need a preflight and have none, or a preflight of
    another ``A_z`` kick (the direct API).

    A run needs a plan when a module has an ``init_particles``, a
    ``post_step``, an ``update_state``, a ``velocity_add``, a
    ``post_resolve`` or a ``velocity_lock`` kernel, or a
    field of an auxiliary stream (``resolved.stream_fields``), or when its
    vertical column step runs (active,
    with a ``vertical_velocity`` term or ``kick_runs``).  Without a plan
    (``resolved.plan is None``) such modules are refused; nothing is
    recomputed.  With a plan of an active
    column step, ``plan.kick`` must be ``kick_runs`` (the run hands the kick
    to the column step, which runs it only when its plan has it).

    A run with a masked primary field (``resolved.primary_mask``, pure ice)
    needs the data decisions of its preflight (``resolved.primary_ice``,
    :func:`kelp.engine.primary_ice.preflight_ice`); without them it is
    refused, with or without a plan.

    Raises
    ------
    ValueError
        "modules.<m>: the pure-ice decisions come from the run's preflight:
        ..."; "modules that need a preflight: call
        kelp.engine.preflight.preflight_modules first; ..." or "modules
        preflighted with the A_z kick off for a run with the A_z kick on:
        call kelp.engine.preflight.preflight_modules with this run's
        numerics.diffusion; ..." (and the reverse).  A plan without the
    ``post_resolve`` driver (``plan.resolve`` None) for modules with a
    ``post_resolve`` kernel, or without the ``velocity_lock`` driver
    (``plan.lock`` None) for modules with a ``velocity_lock`` kernel, is
    refused with the first of these texts.
    """
    if resolved is None:
        return
    mask = getattr(resolved, "primary_mask", None)
    if mask is not None and getattr(resolved, "primary_ice", None) is None:
        raise ValueError(f"modules.{mask[0]}: the pure-ice decisions come from the run's "
                         "preflight: call run_tracking, or preflight the modules first "
                         "(kelp.engine.primary_ice.preflight_ice for each realization, "
                         "attached as ResolvedModules.primary_ice)")
    plan = resolved.plan
    if plan is not None:
        if plan.active and bool(plan.kick) != bool(kick_runs):
            planned, run = ("on", "off") if plan.kick else ("off", "on")
            raise ValueError(f"modules preflighted with the A_z kick {planned} for a run with the "
                             f"A_z kick {run}: call kelp.engine.preflight.preflight_modules with "
                             "this run's numerics.diffusion; valid: "
                             "modules=preflight_modules(..., diffusion=...)")
        # a plan made without the post_resolve driver (e.g. by an earlier preflight)
        if getattr(plan, "resolve", None) is None and any(
                spec.hook == _RESOLVE for m in resolved.modules for spec in m.kernels):
            raise ValueError(_UNPREFLIGHTED)
        if getattr(plan, "lock", None) is None and any(
                spec.hook == _LOCK for m in resolved.modules for spec in m.kernels):
            raise ValueError(_UNPREFLIGHTED)
        return
    hooks = {spec.hook for m in resolved.modules for spec in m.kernels}
    needs = (_INIT in hooks or _POST in hooks or _ADD in hooks or _UPDATE in hooks
             or _RESOLVE in hooks or _LOCK in hooks or bool(getattr(resolved, "stream_fields", ()))
             or (column_active(resolved) and (_COLUMN in hooks or bool(kick_runs))))
    if needs:
        raise ValueError(_UNPREFLIGHTED)
