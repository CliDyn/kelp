"""Main tracking simulation loop.

Wires together: reader → mesh → particles → integrator → output.
Mirrors the Fortran ``drift-fesom-3d.f90`` realization/time loop.

Supports two velocity modes:

* **Discrete** (default, ``temporal_interp=False``):
  one file time index per tracking step — original behaviour.
* **Temporal interpolation** (``temporal_interp=True``):
  velocity is linearly interpolated between two adjacent file
  snapshots.  ``dt`` can be smaller than the file time step.
"""
from __future__ import annotations

import copy
import functools
import time as _time
import warnings
from concurrent.futures import CancelledError
from contextlib import ExitStack
from dataclasses import dataclass, field
from threading import Event, Thread
from dataclasses import replace as _dc_replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .core.config import (
    AppConfig, ModeConfig, NumericsConfig, DiffusionConfig, TimeConfig,
    az_kick_runs, check_az_dt_sub_max, diffusion_3d_refusal, eddy_velocity_paths,
    kh_field, kh_kick_runs, refuse_unread_streams, resolve_composition, resolve_n_steps, resolve_time_params,
)
from . import seedcheck
from .numerics.diffusion import DiffusionStepArgs
from .numerics.integrators import _DL_ELEMENT_UV_INTERP, get_integrator
from .core.geometry import DEG2RAD
from .core.io import LazyLerpField, VelocityField
from .core.mesh import (Mesh, find_containing_elements, find_containing_elements_walk,
                        find_nearest_nodes)
from .core.particles import (COASTAL_STATUSES, IMMOBILE_STATUSES, MOBILE_STATUSES,
                             MODULE_STATUSES, FailureReason, ParticleState, ParticleStatus,
                             StatusReason,
                             count_by_status, describe_statuses, in_set, make_state)
from .core.properties import (INT64_EXACT, NC_FILL, WET_STREAK, Extras, PropertySpec, build_extras,
                              check_property_specs, reset_values, trajectory_properties,
                              written_properties)
from .core.release import (activate_released, expire_aged, expired_hidden,
                           mask_dormant_for_record, mask_inactive_velocity)
from .engine.status import IGNORE_PROPOSALS, declared_codes, resolve_state
from .numerics.vertical_uv import (check_depth_linear_record,
                                   refuse_elem_cavities)
from .readers import (EDDY_POSITION, get_reader, extract_time_info, time_axis_epoch,
                      NO_EPOCH_NOTE, _added_read_vars, _apply_max_levels, _open_mode,
                      _describe_record_times, _open_run_dataset, check_az_source,
                      _prepare_dataset, _record_time_mode,
                      _time_metadata, _time_option_kwargs, exact_cycle,
                      load_run_mesh, open_water_kwargs, refuse_stream_only)
from .readers import (_iso_components, _shift_to_midpoints,  # noqa: F401
                      _resolve_start_date, averaging_warnings, default_time_averaging,
                      declared_window, resolved_time_averaging, run_auto_dt, run_record_axis)
# the start of each realization on the forcing clock: shared with the
# preflight of the physics modules and `kelp info`
from .readers import _index_to_sim_time, _realization_starts, refuse_realization_starts
# the step of a run against its records, and what it can reach: shared with `kelp info`
from .readers import (_check_discrete_dt, _check_step_grid, _cycle_period,  # noqa: F401
                      _refuse_discrete_exact_cycle, _snapshot_band, fitting_dt, forcing_end_text,
                      off_the_records, refuse_step_grid_starts, run_lines)
from .readers._kh import check_kh_source, kh_check, kh_columns
from .side_checks import (check_layout, ice_shelf_line, kick_size_line, long_step_text, particle_ceiling,
                          refuse_run, refuse_under_ice, sample_rule, unread_sampling_text)


# ---------------------------------------------------------------------------
# Trajectory storage (in-memory, kept for backward compat + small runs)
# ---------------------------------------------------------------------------

@dataclass
class TrajectoryRecord:
    """Collected trajectory snapshots for one realization.

    Attributes
    ----------
    lons : list of np.ndarray
        Longitude at each output step, shape (P,) each.
    lats : list of np.ndarray
    zs : list of np.ndarray
    times : list of float
        Time of each output snapshot, in seconds on the forcing time axis
        (the end of the recorded step; output format 2 — both modes).
    us, vs, ws : list of np.ndarray
        Velocity diagnostics, one ``(P,)`` array per snapshot once any
        snapshot carried them (NaN where a snapshot did not); ``ws`` stays
        empty in 2-D.
    sampled : dict of str -> list of np.ndarray
        Per-step sampled scalar values, keyed by variable name; each
        snapshot is a ``(P,)`` array.  Empty unless ``append`` is called
        with ``sampled=``.
    release_lon, release_lat, release_z, release_time : np.ndarray or None
        Per-particle release position (geographic) and instant, set by
        :meth:`set_release`.
    stopped_by_budget : bool
        True when the run stopped at the wall-clock budget after writing a checkpoint

    Notes
    -----
    All record points of a run must pass the same sampled keys — the
    per-key lists are obs-aligned only then (the streaming writer path
    NaN-backfills late-appearing keys instead).
    """
    lons: List[np.ndarray] = field(default_factory=list)
    lats: List[np.ndarray] = field(default_factory=list)
    zs: List[np.ndarray] = field(default_factory=list)
    statuses: List[np.ndarray] = field(default_factory=list)
    times: List[float] = field(default_factory=list)
    us: List[np.ndarray] = field(default_factory=list)
    vs: List[np.ndarray] = field(default_factory=list)
    ws: List[np.ndarray] = field(default_factory=list)
    sampled: Dict[str, List[np.ndarray]] = field(default_factory=dict)
    release_lon: Optional[np.ndarray] = None
    release_lat: Optional[np.ndarray] = None
    release_z: Optional[np.ndarray] = None
    release_time: Optional[np.ndarray] = None
    stopped_by_budget: bool = False

    def append(self, state: ParticleState, t: float,
               sampled: Optional[Dict[str, np.ndarray]] = None) -> None:
        """Append one snapshot; ``sampled`` (optional) is an obs-aligned
        ``{var_name: (P,) array}`` dict of per-particle sampled scalars."""
        n_prev = len(self.times)
        nan = np.full(state.lon.shape[0], np.nan)
        self.lons.append(state.lon.copy())
        self.lats.append(state.lat.copy())
        self.zs.append(state.z.copy())
        self.statuses.append(state.status.copy())
        self.times.append(t)
        # Velocity lists stay aligned with the positions: the first snapshot
        # that carries a component back-fills NaN for the earlier ones, a
        # later snapshot without it appends NaN; no component is invented
        # (2-D has no w).
        if state.u is not None or self.us:
            if not self.us and n_prev:
                self.us.extend(nan.copy() for _ in range(n_prev))
                self.vs.extend(nan.copy() for _ in range(n_prev))
            self.us.append(nan.copy() if state.u is None else state.u.copy())
            self.vs.append(nan.copy() if state.v is None else state.v.copy())
        if state.w is not None or self.ws:
            if not self.ws and n_prev:
                self.ws.extend(nan.copy() for _ in range(n_prev))
            self.ws.append(nan.copy() if state.w is None else state.w.copy())
        if sampled:
            for k, v in sampled.items():
                self.sampled.setdefault(k, []).append(
                    np.asarray(v, dtype=np.float64).copy())

    def set_release(self, lon, lat, z, time) -> None:
        """Store the per-particle release position and instant (copies)."""
        self.release_lon = np.array(lon, dtype=np.float64, copy=True)
        self.release_lat = np.array(lat, dtype=np.float64, copy=True)
        self.release_z = np.array(z, dtype=np.float64, copy=True)
        self.release_time = np.array(time, dtype=np.float64, copy=True)

    @property
    def n_steps(self) -> int:
        return len(self.times)

    def to_arrays(self):
        """Stack snapshots into (T, P) arrays; ``release_*`` are ``(P,)``."""
        result = {
            "lon": np.array(self.lons),      # (T, P)
            "lat": np.array(self.lats),
            "z": np.array(self.zs),
            "status": np.array(self.statuses),  # (T, P)
            "time": np.array(self.times, dtype=np.float64),
        }
        if self.us:
            result["vel_u"] = np.array(self.us)
            result["vel_v"] = np.array(self.vs)
        if self.ws:
            result["vel_w"] = np.array(self.ws)
        for k, lst in self.sampled.items():
            result[k] = np.array(lst)      # (T, P)
        if self.release_lon is not None:
            result["release_lon"] = self.release_lon.copy()
            result["release_lat"] = self.release_lat.copy()
            result["release_z"] = self.release_z.copy()
            result["release_time"] = self.release_time.copy()
        return result


# ---------------------------------------------------------------------------
# Scalar sampling at record points
# ---------------------------------------------------------------------------

def _sample_record_fields(state, mesh, vel, sample_interp, Dmin=0.5,
                          names=None):
    """Sample ``vel.scalars`` at post-step particle positions (record points).

    Returns an obs-aligned ``{var_name: (P,) array}`` dict, or ``None`` when
    the velocity field carries no scalars (dormant path) or ``names`` filters
    all of them out.  Uses the fresh post-step ``state.nearest_node`` and
    post-step positions; particles outside the mobile set (alive or
    surfaced, ``MOBILE_STATUSES``) yield ``NaN`` (the sampler's contract).
    Sigma column geometry pulls eta from the *same* field the scalars came
    from (``vel.eta``), moving layers their stretch.  Sampling is direction-free — no
    ``time_dir`` enters here.  ``Dmin`` is the run's minimum sigma-column
    thickness (``numerics.Dmin``), the same floor the step uses.  When
    ``names`` is given, only variables in ``names`` are sampled.
    """
    if not getattr(vel, "scalars", None):
        return None
    keep = None if names is None else set(names)
    if keep is not None and not keep:
        return None
    from .numerics.sampling import sample_field
    alive = in_set(state.status, MOBILE_STATUSES)
    out = {}
    for name, arr in vel.scalars.items():
        if keep is not None and name not in keep:
            continue
        out[name] = sample_field(
            arr, mesh, state.lon, state.lat,
            zs=state.z if arr.ndim == 2 else None,
            nearest=state.nearest_node, alive=alive,
            eta=vel.eta, method=sample_interp, Dmin=Dmin,
            stretch=getattr(vel, "stretch", None))
    return out or None


def _without_scalars(vel, names):
    """Keep the original arrays but omit scalars unused by this consumer."""
    if isinstance(vel, LazyLerpField):
        return LazyLerpField(_without_scalars(vel.vel_a, names),
                             _without_scalars(vel.vel_b, names), vel.alpha)
    if vel is None or not vel.scalars:
        return vel
    return _dc_replace(vel, scalars={name: arr for name, arr in vel.scalars.items()
                                     if name not in names})


#: the post-hook statuses whose particles the post_step kernels skip (as an array)
_IGNORE_PROPOSALS = np.array(sorted(IGNORE_PROPOSALS), dtype=np.int32)


# ---------------------------------------------------------------------------
# Beaching post-step hook (TODO 2.2)
# ---------------------------------------------------------------------------


def _apply_beaching_hook(state, prev_status, mesh, vel, run_cfg, wet_streak,
                         real_id, step_i, dt, prev_reason=None, met=None):
    """Apply the beaching criteria + resuspension to a post-step state.

    Per-run constants ride ``run_cfg`` (a ``BeachRunConfig``, built once in
    ``run_single_realization``'s startup gate); only per-step variability
    (``state``, ``vel``, ``wet_streak``, ``real_id``, ``step_i``, ``dt``)
    is passed positionally — the ``DiffusionStepArgs`` house pattern.

    Order (spec Architecture §3):
      1. ``on_failure`` remap: a particle newly killed by the integrator
         this step (in the coastal set before the step, ALIVE or SURFACED,
         and OUTSIDE after it; position already reverted = frozen anchor)
         becomes BEACHED when its anchor sits in coastal CONTEXT
         (``H_raw < zone_depth`` OR the anchor's containing element
         touches the edge of the mesh with an edge or a corner,
         ``run_cfg.elem_touches``).  A failed step that began further
         inside stays OUTSIDE.  So does a particle that was an iceberg
         (SURFACED with the reason ICEBERG) before the step, by
         ``prev_reason``, the reasons at the step start (None: every
         particle is treated alike).  ``met`` (int8 ``(P,)``,
         :func:`kelp.engine.coast.left_the_mesh`; None: the mesh does not
         tell its coasts from its open edges) comes before the context: a step
         that met an open edge first has left the mesh and stays OUTSIDE,
         one that met a coast first is BEACHED wherever it began.
      2. ``evaluate_beaching`` on the (possibly remapped) state: depth /
         coastal_element / stochastic criteria for the coastal set
         (``numerics.beaching.coastal_set``: ALIVE and SURFACED, but not a
         SURFACED particle with the reason FROZEN_IN or ICEBERG; SETTLED and
         RETIRED never beach) + resuspension; the kernel returns boolean
         decisions which are applied here.  A SURFACED particle that beaches loses
         its reason (0): a stranding is not a surface arrival; an ALIVE one
         keeps its reason.  A resuspended particle comes back ALIVE (never
         SURFACED), with the reason 0.

    Same-step flicker (accepted v1 behaviour, spec §Interaction rules): a
    particle remapped OUTSIDE→BEACHED in step 1 enters step 2 as BEACHED and
    — with a wet anchor and ``min_wet_steps=1`` — may release immediately.

    Returns ``(state, wet_streak)`` (immutable update via ``.replace``).
    """
    from .numerics.beaching import (
        BeachingStepArgs, coastal_set, evaluate_beaching, _RESUSP_CODES,
    )

    beach_cfg = run_cfg.cfg
    crit = run_cfg.crit
    elem_coastal = run_cfg.elem_coastal
    need_topo = run_cfg.need_topo
    # the elements a failed step ends in at a coast
    elem_touches = (elem_coastal if run_cfg.elem_touches is None
                    else run_cfg.elem_touches)
    beach_seed = run_cfg.seed
    beach_zone = run_cfg.zone

    nn = state.nearest_node
    use_eta = beach_cfg.use_eta
    P = state.lon.shape[0]

    # Masks that drive both the containment subset and the two phases
    # below.  Computed up front so the containing-element lookup can run
    # on only the particles that consume it (perf gate — see below).
    # the coastal set of the criteria (a SURFACED particle frozen into the ice is not in it)
    coastal_mask = coastal_set(state.status, state.failure_reason)
    beached_mask = state.status == ParticleStatus.BEACHED
    # Newly killed by the integrator this step (coastal set -> OUTSIDE,
    # position already reverted to a frozen in-domain anchor) — the
    # on_failure remap consumes these even though they are OUTSIDE.
    newly_failed_mask = (state.status == ParticleStatus.OUTSIDE) & in_set(
        prev_status, COASTAL_STATUSES)
    if prev_reason is not None:
        newly_failed_mask &= ~((prev_status == ParticleStatus.SURFACED)
                               & (prev_reason == StatusReason.ICEBERG))
    if met is not None:
        from .engine.coast import COAST, OPEN
        newly_failed_mask &= met != OPEN

    # Defensive anchor refresh: a particle that fails on its FIRST step (or
    # on the unfused 3D-RK / sigma and diffusion combined/split-kick failure
    # paths) can still carry the fresh-state nearest_node == -1 — then h_f
    # would be inf and the containment subset would skip it, so the context
    # gate could never remap it (silent on_failure degradation).  Positions
    # are already reverted by the integrator, so the refreshed nearest_node
    # IS the pre-step anchor.  Recompute it for those rows before both the
    # containment lookup and the H_raw read below see ``nn``.
    stale = newly_failed_mask & (nn < 0)
    if stale.any():
        from .core.mesh import find_nearest_nodes
        nn_fix = nn.copy()
        nn_fix[stale] = find_nearest_nodes(
            mesh, state.lon[stale], state.lat[stale])
        state = state.replace(nearest_node=nn_fix)
        nn = state.nearest_node

    # Containing element of each particle (anchor for dead ones — the
    # integrator keeps the pre-step nearest_node on failure, so this is
    # the in-domain anchor element).  Computed once when topology is built,
    # and ONLY for the particles that actually use it: the coastal set
    # (criteria + zone-OR), BEACHED (resuspension), and newly-failed
    # (on_failure remap); with on_failure alone for the newly failed only.
    # Skipping the dead-and-settled majority avoids the measured ~8.8x
    # containment waste at high mortality (reviewer perf gate).  Non-subset
    # rows stay -1 so the downstream ``inside`` guards treat them as
    # out-of-domain.
    containing = None
    if need_topo or elem_touches is not None:
        containing = np.full(P, -1, dtype=np.int32)
        sub = newly_failed_mask
        if need_topo:
            sub = sub | coastal_mask | beached_mask
        if sub.any():
            idx = np.nonzero(sub)[0]
            ce, _ = find_containing_elements(
                mesh, state.lon[idx], state.lat[idx], nn[idx])
            containing[idx] = ce

    # --- 1. on_failure context-gated remap (OUTSIDE -> BEACHED) ---
    if "on_failure" in crit:
        newly = newly_failed_mask
        if newly.any():
            # kept in sync with beaching.evaluate_beaching's h_raw (raw,
            # unclamped): mesh.depth[nn] (+ vel.eta[nn] when use_eta).
            h_f = np.full(P, np.inf)
            valid = (nn >= 0) & (mesh.sides is None)
            h_f[valid] = mesh.depth[nn[valid]]
            if use_eta:
                h_f[valid] = h_f[valid] + np.nan_to_num(vel.eta[nn[valid]])
            context = h_f < beach_zone
            if containing is not None and elem_touches is not None:
                inside = containing >= 0
                cc = np.zeros(P, dtype=np.bool_)
                cc[inside] = elem_touches[containing[inside]]
                context = context | cc
            if met is not None:
                context = context | (met == COAST)
            remap = newly & context
            if remap.any():
                new_status = state.status.copy()
                new_status[remap] = ParticleStatus.BEACHED
                # BEACHED via remap is reversible, not a death: clear the
                # freshly stamped code so failure_reason keeps its
                # cause-of-death semantics (a later REAL death re-stamps).
                if state.failure_reason is not None:
                    fr = state.failure_reason.copy()
                    fr[remap] = 0
                    state = state.replace(failure_reason=fr)
                state = state.replace(status=new_status)

    # --- 2. criteria + resuspension via the numerics kernel ---
    dry_mask = None
    if beach_cfg.dry_mask_var:
        scalars = getattr(vel, "scalars", None) or {}
        dm = scalars.get(beach_cfg.dry_mask_var)
        if dm is not None:
            dry_mask = dm[0] if dm.ndim > 1 else dm   # surface layer if 3D

    args = BeachingStepArgs(
        use_depth="depth" in crit,
        use_coastal="coastal_element" in crit,
        use_stochastic="stochastic" in crit,
        depth_min=beach_cfg.depth_min,
        use_eta=use_eta,
        zone_depth=beach_zone,
        t_beach=beach_cfg.t_beach or 0.0,
        resuspension=_RESUSP_CODES[beach_cfg.resuspension],
        rewet_hysteresis=beach_cfg.rewet_hysteresis,
        min_wet_steps=beach_cfg.min_wet_steps,
        t_resuspend=beach_cfg.t_resuspend or 0.0,
        seed=beach_seed,
        real_id=real_id,
        step_i=step_i,
        dt=dt,
        pid_offset=int(getattr(run_cfg, "pid_offset", 0)),
    )
    to_beach, to_release, wet_streak = evaluate_beaching(
        state, mesh, vel, args, dry_mask=dry_mask,
        elem_is_coastal=elem_coastal, containing_elems=containing,
        wet_streak=wet_streak)

    if to_beach.any() or to_release.any():
        new_status = state.status.copy()
        # resuspended particles live again — drop any stale code
        clear = to_release
        surfaced_beached = to_beach & (state.status == ParticleStatus.SURFACED)
        if surfaced_beached.any():
            clear = clear | surfaced_beached    # a beached slick is not a surface arrival
        new_status[to_beach] = ParticleStatus.BEACHED
        new_status[to_release] = ParticleStatus.ALIVE
        if state.failure_reason is not None and clear.any():
            fr = state.failure_reason.copy()
            fr[clear] = 0
            state = state.replace(failure_reason=fr)
        state = state.replace(status=new_status)

    return state, wet_streak


# ---------------------------------------------------------------------------
# mode.uv_vertical: layer-centred u/v evaluated linearly in depth
# ---------------------------------------------------------------------------

#: values of ``mode.uv_vertical`` (== core.config._VALID_UV_VERTICAL_OPTION)
_UV_VERTICAL_OPTIONS = ("layer", "linear")

#: ``mode.uv_vertical: linear`` on a z-level or sigma mesh: the u/v
#: interpolators that evaluate a depth-linear field, per u/v layout (the
#: integrators' entry table, ``integrators._check_depth_linear_entry``;
#: speeds on the cell sides: ``numerics.side_velocity._side_speed``)
_LINEAR_UV_INTERP = {"node": ("barycentric",),
                     "element": _DL_ELEMENT_UV_INTERP,
                     "side": ("side",)}


def _linear_uv_interp_table() -> str:
    return "; ".join(
        f"{layout} layout: " + ", ".join(repr(n) for n in names)
        for layout, names in _LINEAR_UV_INTERP.items())


def _linear_option_layout_error(uv_layout, uv_interp=None) -> ValueError:
    """The refusal of ``mode.uv_vertical: linear`` for a u/v layout outside
    the table, or (``uv_interp`` given) an interpolator outside the
    layout's row."""
    if uv_layout not in _LINEAR_UV_INTERP:
        return ValueError(
            "mode.uv_vertical: 'linear' needs node, element or side layout u/v, "
            f"got uv_layout={uv_layout!r} (drop the option)")
    return ValueError(
        f"mode.uv_vertical: 'linear' on {uv_layout} layout u/v (uv_layout="
        f"{uv_layout!r}) needs numerics.uv_interp "
        + " or ".join(repr(n) for n in _LINEAR_UV_INTERP[uv_layout])
        + f", got {uv_interp!r}")


def _check_linear_element_mesh(mesh) -> None:
    """Refuse ``mode.uv_vertical: linear`` on element-layout u/v where a
    z-level mesh cannot support it: no element bottoms
    (``mesh.metadata["uv_data_last_elem"]`` / ``["elem_bed"]``, which the
    FESOM2 reader sets from the mesh diagnostic's ``nlevels`` or
    ``zbar_e_bottom``), or ice-shelf cavities
    (``mesh.metadata["elem_ulevels"]`` above 1 anywhere).  The message
    names the mesh file (``mesh.metadata["meshpath"]``).  A sigma mesh
    (FESOM-C) passes: every layer of every element is wet, so it needs no
    element bottoms and has no cavities.
    """
    if getattr(mesh, "vertical_coord", "zlevel") == "sigma":
        return
    md = getattr(mesh, "metadata", None) or {}
    meshpath = md.get("meshpath")
    where = f"mesh {meshpath!r}" if meshpath else "this mesh"
    missing = [k for k in ("uv_data_last_elem", "elem_bed")
               if md.get(k) is None]
    if missing:
        raise ValueError(
            "mode.uv_vertical: 'linear' on element-layout u/v needs each "
            f"element's bottom, and {where} declares none ("
            + " and ".join(f"mesh.metadata[{k!r}]" for k in missing)
            + " not set): the mesh diagnostic has neither nlevels nor "
            "zbar_e_bottom (an ASCII mesh directory never has them); use "
            "the run's full fesom.mesh.diag.nc, or re-extract the region "
            "with utils/extract_fesom_region.py, which keeps them")
    refuse_elem_cavities(mesh)


def _check_uv_vertical_option(option: str, *, fdrift3d: bool, mesh, uv_interp,
                              reader) -> None:
    """Refuse ``mode.uv_vertical`` where the run's facts rule it out.

    Checked after the mesh is loaded (``run_tracking``) and at the entry of
    ``run_single_realization``: the value, and for ``"linear"`` 3-D
    tracking, a z-level or sigma mesh (FESOM-C: the integrators evaluate
    u/v at the sigma fraction ``s = z / H_p``), a ``numerics.uv_interp`` of
    the layout table (node layout: ``barycentric``; element layout:
    ``leastsq``, ``edge_leastsq``, ``barycentric``; cell sides: ``side`` —
    the interpolators that evaluate depth-linear u/v) and a reader whose u/v are layer-centred (a
    reader that stores them on levels, ``native_uv_vertical = "level"``, is
    depth-linear without the option).  The layout itself, its row of the
    table and a z-level mesh's element bottoms are checked where the layout
    is known (``_validate_uv_compat``: the pre-writer probe, the entry
    probe of ``run_single_realization``, the step-0 guard; and the cache
    marking).
    """
    if option not in _UV_VERTICAL_OPTIONS:
        raise ValueError(
            f"mode.uv_vertical must be one of {_UV_VERTICAL_OPTIONS}, got "
            f"{option!r}")
    if option != "linear":
        return
    if not fdrift3d:
        raise ValueError(
            "mode.uv_vertical: 'linear' needs 3-D tracking (mode.Fdrift3D: "
            "true)")
    coord = getattr(mesh, "vertical_coord", "zlevel")
    if coord not in ("zlevel", "sigma", "terrain"):
        raise ValueError(
            "mode.uv_vertical: 'linear' needs a z-level or sigma mesh or layers that "
            "follow the bottom, this "
            f"mesh has vertical_coord {coord!r}")
    if not any(uv_interp in names for names in _LINEAR_UV_INTERP.values()):
        raise ValueError(
            "mode.uv_vertical: 'linear' needs a u/v interpolator that "
            f"evaluates depth-linear fields ({_linear_uv_interp_table()}), "
            f"got numerics.uv_interp {uv_interp!r}")
    if getattr(reader, "native_uv_vertical", "layer") == "level":
        name = getattr(reader, "__name__", type(reader).__name__)
        raise ValueError(
            f"mode.uv_vertical: 'linear' is for layer-centred u/v; reader "
            f"{name} stores u/v on the levels (native_uv_vertical='level'), "
            "which are always interpolated linearly in depth — remove the "
            "option")


def _field_is_3d(vel) -> bool:
    """u on depth points and a w field (a lazy blend answers from its
    parents, nothing is blended)."""
    if isinstance(vel, LazyLerpField):
        return _field_is_3d(vel.vel_a) and _field_is_3d(vel.vel_b)
    return vel.w is not None and getattr(vel.u, "ndim", 1) == 2


def _as_layer_linear(vel):
    """A shallow copy marked ``"layer_linear"``: the same arrays."""
    if isinstance(vel, LazyLerpField):
        return LazyLerpField(_as_layer_linear(vel.vel_a),
                             _as_layer_linear(vel.vel_b), vel.alpha)
    return _dc_replace(vel, uv_vertical="layer_linear")


def _mark_depth_linear(vel, option: str, mesh, *, record: str = ""):
    """Apply ``mode.uv_vertical`` to a field read for a run.

    Every store site of the velocity cache passes its fields through here,
    so the cached object is the marked and checked one, and every record a
    run reads is checked once (the interpolators and the step functions
    do not check again).

    - option ``"layer"``, field ``"layer"``: returned untouched (no copy,
      no check — the default path stays bit-identical);
    - option ``"linear"``, field ``"layer"``: a shallow copy carrying
      ``uv_vertical="layer_linear"`` (the same arrays), refused for a 2-D
      field (no w or 1-D u), for a layout other than ``"node"``,
      ``"element"`` or ``"side"``, and for element layout on a z-level mesh without the
      element bottoms or with ice-shelf cavities
      (:func:`_check_linear_element_mesh`; a sigma mesh needs neither);
    - a field already ``"layer_linear"`` with option ``"linear"``: returned
      as is;
    - a ``"level"`` field (a reader whose data sit on levels): kept as is
      with option ``"layer"``, refused with ``"linear"``;
    - a ``"layer_linear"`` field with option ``"layer"``: refused (a field
      marked by another run's option).

    A depth-linear result on nodes or elements passes
    :func:`~kelp.numerics.vertical_uv.check_depth_linear_record` (named by
    ``record``); on cell sides a closed side holds 0 and is not read.

    Parameters
    ----------
    vel : VelocityField or LazyLerpField
    option : str
        ``mode.uv_vertical``: ``"layer"`` or ``"linear"``.
    mesh : Mesh
        The mesh the run evaluates the field on (not read for a layer
        field with option ``"layer"``); element layout on a z-level mesh:
        its metadata holds the element bottoms.
    record : str, keyword-only
        Names the record in a refusal, e.g. ``"time index 12"``.

    Returns
    -------
    VelocityField or LazyLerpField

    Raises
    ------
    ValueError
        An unknown option, an unsupported combination, or a non-finite u/v
        value at a usable depth point.
    """
    placement = getattr(vel, "uv_vertical", "layer")
    if option == "layer":
        if placement == "layer":
            return vel
        if placement == "layer_linear":
            raise ValueError(
                "a field marked uv_vertical='layer_linear' reached a run "
                "with mode.uv_vertical 'layer'"
                + (f" ({record})" if record else ""))
    elif option == "linear":
        if placement == "level":
            raise ValueError(
                "mode.uv_vertical: 'linear' is for layer-centred u/v; this "
                "field stores u/v on the levels (uv_vertical='level'), which "
                "are always interpolated linearly in depth — remove the "
                "option")
        if placement == "layer":
            if not _field_is_3d(vel):
                raise ValueError(
                    "mode.uv_vertical: 'linear' needs a 3-D field (u/v on "
                    "the layers and a w field)"
                    + (f"; {record}" if record else ""))
            layout = getattr(vel, "uv_layout", "element")
            if layout not in _LINEAR_UV_INTERP:
                raise _linear_option_layout_error(layout)
            if layout == "element":
                _check_linear_element_mesh(mesh)
            vel = _as_layer_linear(vel)
    else:
        raise ValueError(
            f"mode.uv_vertical must be one of {_UV_VERTICAL_OPTIONS}, got "
            f"{option!r}")
    if getattr(vel, "uv_layout", "element") != "side":
        check_depth_linear_record(vel, mesh, record=record)
    return vel


# ---------------------------------------------------------------------------
# Velocity cache for temporal interpolation
# ---------------------------------------------------------------------------

def _uv_vertical_option(mode) -> str:
    """``mode.uv_vertical`` ("layer" when the mode has none, e.g. None)."""
    return getattr(mode, "uv_vertical", "layer")


class _ReadCancel(Event):
    """Include stop requests in the reader's cancellation checks."""

    def __init__(self, *stops):
        super().__init__()
        self._stops = tuple(s for s in stops if s is not None)

    def is_set(self) -> bool:
        # A SIGTERM handler only assigns a flag. Cache lock waits already
        # poll is_set(), so the handler need not acquire the Event lock.
        return super().is_set() or any(s.stop_requested for s in self._stops)


class _AheadRead:
    """One record read by a helper thread (``numerics.prefetch_background``).

    ``job`` returns ``{record index: field}``; :meth:`result` waits for it and
    returns that mapping, including any original exceptions by record.
    The cache joins every thread before closing. A queued job starts
    once the preceding read ends, so reader calls never overlap.
    """

    def __init__(self, index: int, job, after: "Optional[_AheadRead]" = None,
                 budget=None, stop_flag=None):
        self.index = int(index)
        self._out = {}
        self._cancel = (Event() if budget is None and stop_flag is None
                        else _ReadCancel(budget, stop_flag))
        self._thread = Thread(target=self._run, args=(job, after, budget),
                              name=f"kelp-read-{index}")
        self._thread.start()

    def _run(self, job, after, budget) -> None:
        if after is not None:
            after.wait()
        if self._cancel.is_set():
            return
        started = _time.perf_counter() if budget is not None else 0.0
        try:
            self._out = job(cancel=self._cancel)
        except BaseException as exc:
            self._out = {self.index: exc}
        finally:
            if budget is not None:
                budget.note_read(_time.perf_counter() - started)

    def cancel(self) -> None:
        """Drop a queued read or interrupt a wait for a publisher lock."""
        self._cancel.set()

    def wait(self) -> None:
        """Wait until the read has ended (its result stays here)."""
        self._thread.join()

    def result(self):
        self.wait()
        out, self._out = self._out, {}
        return out


class _ReadQueue:
    """The single background reader of a run with auxiliary streams.

    The primary's cache (:class:`_VelCache`) and every stream's cache
    (:class:`_StreamCache`) queue their helper reads behind :attr:`tail`, the
    last read queued by any of them, so the reads run one at a time in the
    order they were queued and reader calls never overlap.  A read in the
    steps (a miss) first waits for every queued read (:meth:`wait_all`).  A
    run without streams has no queue: its cache chains its own reads.
    """

    def __init__(self):
        self.tail: "Optional[_AheadRead]" = None

    def wait_all(self) -> None:
        """Wait until every queued read has ended (each read starts after
        the one before it has ended)."""
        if self.tail is not None:
            self.tail.wait()


def _background_depth(numerics) -> int:
    """Records read ahead by the helper thread: 0 (off), 1 or 2
    (``numerics.prefetch_background``: false / true / 1 / 2)."""
    value = getattr(numerics, "prefetch_background", False)
    if value is True:
        return 1
    if value is False or value is None:
        return 0
    return int(value)


def _hdf5_free(ds, *more) -> bool:
    """Whether no variable of ``ds`` (and of every dataset in ``more``) is
    read through the NetCDF / HDF5 libraries: each one is held in memory or
    read lazily from a Zarr store.

    Then a helper read never runs HDF5 code, and the NetCDF writes of the
    step loop need not wait for it.  Anything not recognised (a dask graph,
    another backend, an object that is no xarray dataset) counts as HDF5.
    The run passes its primary dataset and the dataset of every auxiliary
    stream and of the eddy-induced velocity: the helper reads them all, so all
    must be free.
    """
    if more:
        return all(_hdf5_free(d) for d in (ds,) + tuple(more))
    variables = getattr(ds, "variables", None)
    if variables is None:
        return False
    try:
        items = list(variables.values())
    except Exception:
        return False
    for var in items:
        obj = getattr(getattr(var, "variable", var), "_data", None)
        for _ in range(16):
            if obj is None:
                return False
            if isinstance(obj, np.ndarray):
                break
            name = type(obj).__name__
            if name.startswith("Zarr") or name == "PandasIndexingAdapter":
                break
            if name in ("LazilyIndexedArray", "LazilyVectorizedIndexedArray",
                        "CopyOnWriteArray", "MemoryCachedArray",
                        "NumpyIndexingAdapter", "_ElementwiseFunctionArray",
                        "StackedBytesArray", "CharacterArrayCoder",
                        "NativeEndiannessArray", "BoolTypeArray"):
                obj = getattr(obj, "array", None)
                continue
            return False
        else:
            return False
    return True


#: ``numerics.prefetch_background`` is possible in this process (None: not
#: decided yet; see :func:`_background_reads_safe`).
_BACKGROUND_SAFE: Optional[bool] = None


def _background_reads_safe() -> bool:
    """Whether a helper thread may read records while the steps run.

    The readers run compiled parallel kernels (a column fill, a blend) in the
    helper thread while the step runs its own: Numba's ``workqueue``
    threading layer cannot launch kernels from two threads at once, so with
    it the records are read in the steps (one warning); ``omp`` and ``tbb``
    can.
    """
    global _BACKGROUND_SAFE
    if _BACKGROUND_SAFE is None:
        try:
            import numba
            from .core.io import HAS_NUMBA, _blend_kernel
        except Exception:                       # pragma: no cover - no numba
            _BACKGROUND_SAFE = True
            return True
        if not HAS_NUMBA or numba.config.DISABLE_JIT:
            _BACKGROUND_SAFE = True
            return True
        try:
            layer = numba.threading_layer()
        except ValueError:                      # no parallel kernel ran yet
            one = np.zeros(1)
            _blend_kernel(one, one, 0.0, np.empty(1))
            layer = numba.threading_layer()
        _BACKGROUND_SAFE = layer != "workqueue"
        if not _BACKGROUND_SAFE:
            warnings.warn(
                "numerics.prefetch_background: Numba's 'workqueue' threading "
                "layer cannot run compiled kernels from two threads at once; "
                "the records are read in the steps (set NUMBA_THREADING_LAYER "
                "to omp or tbb for background reads)", RuntimeWarning)
    return _BACKGROUND_SAFE


def _kh_check_of_records(diffusion, mesh, ds):
    """The check of ``diffusion.var_kh`` in every record a run reads (``_VelCache``), or None."""
    name = kh_field(diffusion)
    if name is None:
        return None
    check = kh_check(name, mesh, ds)
    return lambda vel, record: check(vel.scalars[name], record)


class _VelCache:
    """Cache for adjacent velocity fields to avoid re-reading.

    With ``prefetch_size > 1`` (TODO 5.2) a cache miss bulk-loads a window of
    that many consecutive snapshots in the travel direction in ONE
    ``isel(time=slice).load()`` — fewer file seeks / dask computes on big meshes
    where I/O dominates.  ``prefetch_size == 1`` (default) reads one timestep at
    a time, byte-identical to the historical behaviour.

    With ``background=1`` (``numerics.prefetch_background: true``) a helper
    thread reads the next record the run will miss (the next window under
    ``prefetch_size > 1``) while the steps run, with the same reader calls a
    miss would make, so every field is the one the synchronous read gives,
    bit for bit, scalars of ``statistics.variables`` included.  With
    ``background=2`` the helper reads the next two such records one after
    the other (the second starts when the first ends), so a slow read can
    borrow the time of a fast one.  Reader calls never overlap: queued reads
    run one at a time, and a miss first waits for every read in flight.  A
    failed helper read raises its original exception when the record is
    needed. Memory:
    ``background`` records (windows) more than the synchronous cache.
    """

    def __init__(self, velocity_float32: bool = False,
                 prefetch_size: int = 1, direction: int = 1,
                 n_time: Optional[int] = None, cycle: bool = False,
                 shared=None, background: int = 0, budget=None,
                 stop_flag=None, read_kwargs=None, queue=None, check=None):
        self._cache = {}   # file_idx -> VelocityField
        # check(vel, file_idx): raises on a record the run cannot use; None: no check
        self._check = check
        # the run's single background reader when the run has auxiliary
        # streams (_ReadQueue); None: the reads chain among themselves
        self._queue = queue
        # keywords every read_velocities call of the run gets (a pure-ice
        # HEALPix run: ``ice``); empty for every other run
        self._read_kwargs = dict(read_kwargs or {})
        # Node-shared snapshot cache (core.shared_fields.SharedFieldCache):
        # the first co-resident process reads+publishes each snapshot, the
        # rest attach the same bytes read-only. Fail-OPEN: any shared-layer
        # error downgrades to plain local reads with one warning.
        self._shared = shared
        if self._shared is not None and prefetch_size > 1:
            warnings.warn(
                "shared_fields: prefetch_size is forced to 1 — the shared "
                "writer already amortizes reads across processes.",
                RuntimeWarning)
            prefetch_size = 1
        # Keep u/v/w in float32 (native FESOM2 dtype) to halve snapshot memory
        # (TODO 5.3). Default False -> read upcasts to float64 (byte-identical).
        self._velocity_float32 = bool(velocity_float32)
        self._prefetch = max(1, int(prefetch_size))
        # Disable prefetch under cyclic forcing: the window is clamped at the
        # seam (no wrap), so ahead-snapshots get loaded then evicted before the
        # wrap reuses them -> a net I/O *regression* on short-cycle runs. Fall
        # back to per-timestep reads (correct + never worse).
        if cycle:
            self._prefetch = 1
        self._direction = 1 if direction >= 0 else -1
        self._n_time = n_time
        self._cycle = bool(cycle)
        self._n_window_loads = 0   # diagnostics / test hook
        depth = int(background) if background else 0
        if depth and not _background_reads_safe():
            depth = 0
        self._depth = depth        # records the helper reads ahead (0: off)
        self._background = depth > 0
        self._budget = budget
        self._stop_flag = stop_flag
        self._ahead_limit: Optional[int] = None
        self._aheads = []          # the helper's reads, oldest first
        self._ahead_errors = {}
        self._n_ahead_used = 0     # diagnostics / test hook: helper reads taken

    @property
    def _ahead(self):
        """The oldest helper read not yet taken (None: none)."""
        return self._aheads[0] if self._aheads else None

    def _kw(self, diffusion, sample_vars):
        # Only forward optional kwargs when set: keeps the dormant path
        # byte-identical and compatible with readers predating a kwarg.
        kw = {"diffusion": diffusion}
        if sample_vars:
            kw["sample_vars"] = sample_vars
        if self._velocity_float32:
            kw["velocity_float32"] = True
        kw.update(self._read_kwargs)
        return kw

    def get(self, file_idx: int, reader, ds, mesh, mode,
            diffusion=None, sample_vars=None) -> VelocityField:
        # take the helper's reads, oldest first, until the record is cached;
        # a record no helper read holds then waits for all of them (a miss
        # must not overlap a read in flight)
        while (file_idx not in self._cache and file_idx not in self._ahead_errors
               and self._aheads):
            self._take_ahead()
        if file_idx in self._ahead_errors:
            raise self._ahead_errors[file_idx]
        if file_idx not in self._cache:
            if self._queue is not None:
                # a stream's helper read may be in flight
                self._queue.wait_all()
            self._cache.update(self._read_record(
                file_idx, reader, ds, mesh, mode, self._kw(diffusion, sample_vars)))
        vel = self._cache[file_idx]
        if self._background:
            self._start_ahead(file_idx, reader, ds, mesh, mode,
                              self._kw(diffusion, sample_vars))
        return vel

    def _read_record(self, file_idx, reader, ds, mesh, mode, kw, *, cancel=None):
        """The records a read supplies, including per-record helper errors."""
        # Every store site passes the field through _accept (mode.uv_vertical):
        # the cached object is the marked, checked one.
        if self._shared is not None:
            try:
                vel = self._shared_get(file_idx, reader, ds, mesh, mode, kw,
                                       cancel=cancel)
            except _SnapshotReadError as exc:
                raise exc.error from None
            except CancelledError:
                if cancel is not None and cancel.is_set():
                    return {}
                raise
            except Exception as exc:
                # every resident record is now a private copy: bound the
                # extra memory of the read ahead to one record
                note = ""
                if self._depth > 1:
                    self._depth = 1
                    note = (" Background read ahead reduced to 1 record to "
                            "bound memory; this process now holds private "
                            "copies of its resident records (the memory of a "
                            "run without shared_fields_dir).")
                warnings.warn(
                    f"shared_fields disabled for this run: {exc!r} — "
                    f"falling back to local reads.{note}", RuntimeWarning)
                self._shared = None
            else:
                # outside the fail-open try: a refused record is an error of
                # the data, not of the shared layer
                return {file_idx: self._accept(vel, file_idx, mesh, mode)}
        if self._prefetch > 1:
            return self._load_window(file_idx, reader, ds, mesh, mode, kw,
                                     cancel=cancel)
        if cancel is not None and cancel.is_set():
            return {}
        return {file_idx: self._accept(reader.read_velocities(ds, file_idx, mesh, mode, **kw),
                                       file_idx, mesh, mode)}

    def _accept(self, vel, file_idx, mesh, mode) -> VelocityField:
        """The field as it enters the cache: marked, and refused where the run cannot use it."""
        vel = _mark_depth_linear(vel, _uv_vertical_option(mode), mesh,
                                 record=f"time index {file_idx}")
        if self._check is not None:
            self._check(vel, file_idx)
        return vel

    # -- numerics.prefetch_background -------------------------------------
    def _pending(self) -> set:
        """The records the helper's reads hold or will hold."""
        out = set()
        for a in self._aheads:
            out.add(a.index)
            if self._prefetch > 1:
                out.update(a.index + self._direction * k
                           for k in range(self._prefetch))
        return out

    def _next_missing(self, file_idx, ds) -> Optional[int]:
        """The first record after ``file_idx`` in the travel direction that
        is neither cached nor read by the helper (within the windows and a
        PCHIP stencil), or None."""
        n_time = self._n_time if self._n_time is not None else ds.sizes["time"]
        pending = self._pending()
        j = file_idx
        for _ in range(self._prefetch * self._depth + 4):
            j += self._direction
            if self._cycle:
                j %= n_time
            elif not 0 <= j < n_time:
                return None
            if self._past_ahead_limit(j):
                return None
            if j not in self._cache and j not in pending and j not in self._ahead_errors:
                return j
        return None

    def _past_ahead_limit(self, index: int) -> bool:
        return (self._ahead_limit is not None
                and (index - self._ahead_limit) * self._direction > 0)

    def _start_ahead(self, file_idx, reader, ds, mesh, mode, kw) -> None:
        """Queue helper reads of the next records the run will miss, up to
        ``depth`` reads in flight or waiting to be taken."""
        while len(self._aheads) < self._depth:
            if ((self._budget is not None and self._budget.stop_requested)
                    or (self._stop_flag is not None and self._stop_flag.stop_requested)):
                return
            j = self._next_missing(file_idx, ds)
            if j is None:
                return
            after = self._aheads[-1] if self._aheads else None
            if self._queue is not None:
                after = self._queue.tail
            job = functools.partial(self._read_record, j, reader, ds, mesh, mode, kw)
            ahead = _AheadRead(j, job, after, self._budget, self._stop_flag)
            self._aheads.append(ahead)
            if self._queue is not None:
                self._queue.tail = ahead

    def _take_ahead(self) -> None:
        """Take the oldest read, keeping its results by record index."""
        got = self._aheads[0].result()
        self._aheads.pop(0)
        for i, vel in got.items():
            if isinstance(vel, BaseException):
                self._ahead_errors[i] = vel
            else:
                self._cache.setdefault(i, vel)
        self._n_ahead_used += bool(got)

    def settle(self) -> None:
        """Wait until no helper read is in flight.

        Called before the run writes a NetCDF file (a NetCDF trajectory
        record, a checkpoint) when an input is read through NetCDF / HDF5:
        those libraries are not thread-safe, and such a read in the helper
        must not overlap the write.  The records read stay with the helper
        until a step needs them (put in the cache now, the next eviction
        would drop them and the step would read them again).  With
        auxiliary streams the streams' reads are waited for too (one queue).
        """
        for ahead in self._aheads:
            ahead.wait()
        if self._queue is not None:
            self._queue.wait_all()

    def close(self) -> None:
        """Wait for the helper read in flight and drop every read (end of
        the run); a queued read that has not started does not start."""
        for ahead in reversed(self._aheads):
            ahead.cancel()
        for ahead in self._aheads:
            ahead.wait()
        self._aheads.clear()
        self._ahead_errors.clear()

    def _shared_get(self, file_idx, reader, ds, mesh, mode,
                    kw, *, cancel=None) -> VelocityField:
        """Attach the published snapshot, or win the election and build it."""
        key = f"t{file_idx:08d}"

        def build():
            try:
                vel = reader.read_velocities(ds, file_idx, mesh, mode, **kw)
            except Exception as exc:
                raise _SnapshotReadError(exc) from exc
            return _flatten_vel(vel)

        opts = {"cancel": cancel} if cancel is not None else {}
        (arrays, meta), published = self._shared.get_or_publish(key, build, **opts)
        if published:
            # only the writer collects — one gc per snapshot advance;
            # a straggler that still needs a collected key just rebuilds.
            # Only record keys ("t…"): the statistics inputs ("s…") stay.
            keep = {f"t{i:08d}"
                    for i in range(file_idx - _SHARED_GC_WINDOW,
                                   file_idx + _SHARED_GC_WINDOW + 1)
                    if i >= 0}
            self._shared.gc(keep=keep, prefix="t", **opts)
        return _assemble_vel(arrays, meta)

    def _load_window(self, start, reader, ds, mesh, mode, kw, *, cancel=None):
        """Bulk-load a window of prefetch_size consecutive snapshots (one read).

        The window runs in the travel direction from ``start``; indices outside
        ``[0, n_time)`` are dropped (no cycle-seam wrap — a wrapped index gets
        its own small window on its own miss).  Reading from the in-memory
        window gives values identical to reading the lazy ``ds`` at the global
        index, so trajectories are bit-identical to ``prefetch_size == 1``.
        Returns the records read (those already cached are left out).
        """
        n_time = self._n_time if self._n_time is not None else ds.sizes["time"]
        idxs = [start + self._direction * k for k in range(self._prefetch)]
        idxs = [i for i in idxs if 0 <= i < n_time]
        if cancel is not None:
            idxs = [i for i in idxs if not self._past_ahead_limit(i)]
        if not idxs:
            # ``start`` itself out of range (caller bug — every production caller
            # passes a clamped index): read it directly so the error, if any,
            # comes from the reader, not a 0-length window slice.
            return {start: self._accept(reader.read_velocities(ds, start, mesh, mode, **kw),
                                        start, mesh, mode)}
        lo, hi = min(idxs), max(idxs) + 1
        if cancel is not None and cancel.is_set():
            return {}
        try:
            window = ds.isel(time=slice(lo, hi)).load()
        except Exception as exc:
            if cancel is None:
                raise
            return dict.fromkeys(idxs, exc)
        self._n_window_loads += 1
        out = {}
        for i in idxs:
            if cancel is not None and cancel.is_set():
                break
            if i not in self._cache:
                try:
                    out[i] = self._accept(
                        reader.read_velocities(window, i - lo, mesh, mode, **kw), i, mesh, mode)
                except Exception as exc:
                    # A look-ahead record the run may never use (e.g. past
                    # the end of a partly covering W file) must not fail the
                    # requested one: it is read, and refused, on demand.
                    if cancel is not None:
                        out[i] = exc
                    elif i == start:
                        raise
        return out

    def evict_except(self, keep: set):
        """Remove cached entries not in *keep*.

        With prefetch on, also retain the still-ahead window so the loop's
        per-step ``evict_except({file_idx, next_idx})`` does not drop the
        bulk-loaded block before it is consumed (memory stays ~prefetch_size).
        """
        keep = set(keep)
        if self._prefetch > 1 and keep:
            front = max(keep) if self._direction > 0 else min(keep)
            keep |= {front + self._direction * k
                     for k in range(self._prefetch)}
        for k in list(self._cache):
            if k not in keep:
                del self._cache[k]


class _StreamCache:
    """The records of one auxiliary stream that the steps read
    (``data.aux_streams``), keyed by their entry on the stream's time axis
    (``plan.axis.seconds``): the stream record index, but for a stream that
    repeats (``time.on_exhausted: cycle``), where ``plan.axis.file_index``
    gives the record and only the read (:meth:`_read`) needs it.

    Per step the loop asks :meth:`records_for_step` for the records the
    step's sample times need (from the stage clock of
    :mod:`kelp.engine.streams`: the step start for ``passive_step`` roles,
    every stage time for ``active_stage`` roles, the step end with
    ``plan_end``; one record on a record instant, else the two around it),
    evicts the others (:meth:`evict_except`) and reads them (:meth:`get`).
    A record is read once, by the stream's reader (``read_stream_record``,
    one call per level of the roles read), as float64, its vector pairs
    rotated into the tracking frame on the run's mesh
    (``numerics.stream_sampling.rotate_record_vectors``; a record on a grid of
    its own, latitude-longitude or HEALPix, stays geographic and is rotated
    where it is sampled).

    With ``background`` (``numerics.prefetch_background``) :meth:`prefetch`
    queues the records of the next step(s) as one helper read behind the
    last read of the run's single background reader (``queue``, shared with
    the primary's :class:`_VelCache`), so reader calls never overlap; at most
    ``background`` such reads wait to be taken.  A read in the steps first
    waits for every queued read.  Values are the same either way.  A failed
    helper read raises its original exception when the record is needed.
    Streams never enter the shared-fields cache: each process reads its own.

    ``ice`` (the stream of the run's ice source: ``(conc_role, thick_role or
    None, scale, floor)``): every read passes ``open_water_ok`` (``u``, ``v``,
    the concentration and the thickness role) and the read holding ``u``,
    ``v`` and the concentration the reader's ice guard ``(conc, "u", "v",
    scale, floor)``; a ``conc_at`` field plans no step-start time (the core
    evaluates it at the step end).

    Attributes (diagnostics): ``n_reads`` (records read), ``n_ahead_used``
    (records taken from helper reads), ``peak`` (the most records held at
    once, the helper's included).
    """

    def __init__(self, plan, reader, ds, mesh, mode, *, band: float,
                 background: int = 0, queue: "Optional[_ReadQueue]" = None,
                 budget=None, stop_flag=None, ice=None):
        self.plan = plan
        self.name = plan.axis.name
        self.ds = ds
        self._reader = reader
        self._grid = plan.grid
        self._mesh = mesh
        self._mode = mode
        self._T = np.asarray(plan.axis.seconds, dtype=np.float64)
        self._file_index = getattr(plan.axis, "file_index", None)
        self._band = float(band)
        fields = tuple(plan.fields)
        self._passive = any(f.kind == "passive_step" and getattr(f, "evaluator", None) is None
                            for f in fields)
        self._active = any(f.kind == "active_stage" for f in fields)
        self._plan_end = bool(plan.plan_end)
        # the roles read, grouped by level (one reader call per level): each
        # role once, at its first field's level, a north role after its east
        names_of = {v.role: tuple(v.names) for v in plan.spec.variables}
        groups: Dict[Optional[str], Dict[str, Tuple[str, ...]]] = {}
        seen = set()
        for f in fields:
            for role in (f.role,) + ((f.north,) if f.north else ()):
                if role not in seen:
                    seen.add(role)
                    groups.setdefault(f.level, {})[role] = names_of[role]
        self._groups = tuple(groups.items())
        self._pairs = tuple(dict.fromkeys((f.role, f.north) for f in fields if f.north))
        # the reads of the ice roles: open water allowed, the guard on the read of u, v, conc
        self._read_kw: Dict[Optional[str], Dict[str, Any]] = {}
        if ice is not None:
            conc, thick, scale, floor = ice
            open_ok = ("u", "v", conc) + ((thick,) if thick is not None else ())
            for level, names in self._groups:
                kw: Dict[str, Any] = {"open_water_ok": open_ok}
                if {"u", "v", conc} <= set(names):
                    kw["ice_guard"] = (conc, "u", "v", float(scale), float(floor))
                self._read_kw[level] = kw
        self._depth = int(background) if background else 0
        self._queue = queue
        self._budget = budget
        self._stop_flag = stop_flag
        self._cache: Dict[int, Dict[str, np.ndarray]] = {}
        self._aheads: list = []          # (indices, _AheadRead), oldest first
        self._ahead_errors: Dict[int, BaseException] = {}
        self.n_reads = 0
        self.n_ahead_used = 0
        self.peak = 0

    # -- the records of a step --------------------------------------------
    def _times(self, t_start, step_len, time_dir, c) -> np.ndarray:
        from .engine.streams import planned_sample_times
        return planned_sample_times(
            np.array([[float(t_start), float(step_len)]], dtype=np.float64), c,
            passive=self._passive, active=self._active, plan_end=self._plan_end,
            time_dir=float(time_dir))

    def records_for_step(self, t_start: float, step_len: float, time_dir: float,
                         c: Sequence[float]) -> Tuple[int, ...]:
        """The record indices the step ``(t_start, step_len)`` reads (sorted).

        Raises ValueError for a sample time the stream does not cover (the
        run's preflight refuses such a run before any output).
        """
        from .engine.streams import stream_records
        out = set()
        for s in self._times(t_start, step_len, time_dir, c):
            ia, ib, _ = stream_records(float(s), self._T, self._band)
            out.update((int(ia), int(ib)))
        return tuple(sorted(out))

    def _records_ahead(self, t_start, step_len, time_dir, c) -> Tuple[int, ...]:
        """:meth:`records_for_step` of a predicted step, sample times the
        stream does not cover left out (a step the run may not make)."""
        from .engine.streams import stream_records
        out = set()
        for s in self._times(t_start, step_len, time_dir, c):
            try:
                ia, ib, _ = stream_records(float(s), self._T, self._band)
            except ValueError:
                continue
            out.update((int(ia), int(ib)))
        return tuple(sorted(out))

    def max_records(self, dt: float, c: Sequence[float]) -> int:
        """The most records this cache holds at once for steps of length
        ``dt`` (``engine.streams.records_bound`` over one step and the steps
        read ahead): the bound the run prints."""
        from .engine.streams import records_bound, sample_offsets
        offsets = sample_offsets(c, passive=self._passive, active=self._active,
                                 plan_end=self._plan_end)
        return records_bound(self._T, dt, offsets, steps=1 + self._depth)

    # -- reads -------------------------------------------------------------
    def _read(self, index: int, *, cancel=None) -> Dict[int, Dict[str, np.ndarray]]:
        """``{index: record}`` (``{}`` when cancelled)."""
        from .numerics.stream_sampling import rotate_record_vectors
        record = int(index if self._file_index is None else self._file_index[index])
        rec: Dict[str, np.ndarray] = {}
        for level, names in self._groups:
            if cancel is not None and cancel.is_set():
                return {}
            got = self._reader.read_stream_record(self.ds, record, self._grid, names,
                                                  level, self._mode,
                                                  **self._read_kw.get(level, {}))
            for key, arr in got.items():
                rec[key] = np.asarray(arr, dtype=np.float64)
        if self._pairs:
            rec = rotate_record_vectors(rec, self._grid, self._pairs)
        self.n_reads += 1
        return {int(index): rec}

    def _read_ahead(self, indices, *, cancel=None):
        """The helper's job: each record of ``indices`` or its exception."""
        out = {}
        for i in indices:
            if cancel is not None and cancel.is_set():
                break
            try:
                out.update(self._read(i, cancel=cancel))
            except Exception as exc:
                out[int(i)] = exc
        return out

    def _pending(self) -> set:
        return {i for todo, _ in self._aheads for i in todo}

    def _note_peak(self) -> None:
        self.peak = max(self.peak, len(set(self._cache) | self._pending()))

    def _take_ahead(self) -> None:
        todo, ahead = self._aheads[0]
        got = ahead.result()
        self._aheads.pop(0)
        for i, rec in got.items():
            if isinstance(rec, BaseException):
                self._ahead_errors[i] = rec
            else:
                self._cache.setdefault(i, rec)
                self.n_ahead_used += 1

    def get(self, index: int) -> Dict[str, np.ndarray]:
        """Record ``index``: ``{role: float64 array}`` (the cached one, one
        taken from the helper, or read now)."""
        index = int(index)
        while (index not in self._cache and index not in self._ahead_errors
               and self._aheads):
            self._take_ahead()
        if index in self._ahead_errors:
            raise self._ahead_errors[index]
        if index not in self._cache:
            if self._queue is not None:
                # a helper read of the run may be in flight
                self._queue.wait_all()
            self._cache.update(self._read(index))
        self._note_peak()
        return self._cache[index]

    def evict_except(self, indices) -> None:
        """Drop every cached record not in ``indices``."""
        keep = {int(i) for i in indices}
        for k in list(self._cache):
            if k not in keep:
                del self._cache[k]

    def prefetch(self, indices) -> None:
        """Queue one helper read of the records of ``indices`` neither held
        nor queued (nothing without ``background``, after a stop request,
        or with ``background`` reads already waiting)."""
        if not self._depth or len(self._aheads) >= self._depth:
            return
        if ((self._budget is not None and self._budget.stop_requested)
                or (self._stop_flag is not None and self._stop_flag.stop_requested)):
            return
        pending = self._pending()
        todo = tuple(dict.fromkeys(
            int(i) for i in indices
            if int(i) not in self._cache and int(i) not in pending
            and int(i) not in self._ahead_errors))
        if not todo:
            return
        if self._queue is not None:
            after = self._queue.tail
        else:
            after = self._aheads[-1][1] if self._aheads else None
        job = functools.partial(self._read_ahead, todo)
        ahead = _AheadRead(todo[0], job, after, self._budget, self._stop_flag)
        self._aheads.append((todo, ahead))
        if self._queue is not None:
            self._queue.tail = ahead
        self._note_peak()

    def close(self) -> None:
        """Wait for the helper read in flight and drop every read; a queued
        read that has not started does not start."""
        for _todo, ahead in reversed(self._aheads):
            ahead.cancel()
        for _todo, ahead in self._aheads:
            ahead.wait()
        self._aheads.clear()
        self._ahead_errors.clear()


def _module_arrays(module, state) -> Dict[str, np.ndarray]:
    """What a module's ``leg_summary`` and ``leg_monitor`` read: the live arrays of its
    properties and the ``status`` of every particle (the monitor also gets ``status0`` and
    the ice samples of the step)."""
    return {**{p.name: state.extras[p.name] for p in module.properties},
            "status": state.status}


def _velocity_terms_setup(add_drivers, stream_caches, integrator: str,
                          n_particles: int, columns=()) -> Dict[str, Any]:
    """What the velocity terms of every step share: the ``velocity_add`` drivers and
    their constants (``engine.column.make_add_drivers``), the stage fractions of the
    integrator, the properties the drivers read, whether a driver reads the geographic
    position, and the ``active_stage`` fields of each stream cache (its name, plan,
    fields ``(module_id, role, north)`` and placed times), the book of the particles
    the terms stop (``engine.velocity_terms.StreamStops``), and the means of the run's own
    velocity over a depth (``columns``: the ``active_stage`` ``ColumnField`` entries; the
    properties that give their depths join those the drivers read)."""
    from .engine.streams import STAGE_C
    from .engine.velocity_terms import StreamStops
    names = []
    geo = False
    for drv, _consts in add_drivers:
        for name in drv.particle:
            if not name.startswith(("field:", "field_ok:")) and name not in names:
                names.append(name)
        for kernel in drv.kernels:
            if {"lon_geo", "lat_geo"} & set(kernel.spec.inputs):
                geo = True
    names.extend(dict.fromkeys(f.depth_from for f in columns if f.depth_from not in names))
    active = []
    for cache in stream_caches:
        fields = tuple((int(f.module_id), f.role, f.north) for f in cache.plan.fields
                       if f.kind == "active_stage" and getattr(f, "evaluator", None) is None)
        if fields:
            active.append((cache.name, cache.plan, fields,
                           np.ascontiguousarray(cache.plan.axis.seconds, dtype=np.float64)))
    return {"adds": tuple(d for d, _c in add_drivers),
            "constants": tuple(c for _d, c in add_drivers),
            "c": STAGE_C.get(integrator, (0.0,)), "properties": tuple(names),
            "needs_geo_pos": geo, "active": tuple(active), "stops": StreamStops(n_particles),
            "columns": tuple((int(f.module_id), f.role, f.north, f.depth_from)
                             for f in columns)}


def _stream_stop_lines(stops, plans, status) -> List[str]:
    """The closing lines of a leg on the particles stopped for want of a stream's value
    (``stops``: ``StreamStops``; ``plans``: ``{stream: StreamPlan}``): how many left the area
    of the stream's files, how many met a missing value inside it."""
    from .core.particles import status_to_string
    from .engine.streams import area_text
    lines = []
    gone = ~in_set(status, MOBILE_STATUSES)
    for name, why in stops.why.items():
        for code in (stops.OUTSIDE, stops.MISSING):
            rows = (why == code) & gone
            n = int(np.count_nonzero(rows))
            if n:
                # only a stream on a grid of its own has an area to leave
                text = ("at a place where the stream has no value" if code == stops.MISSING else
                        f"because they left the area of the stream ({area_text(plans[name].grid)})")
                now = " or ".join(status_to_string(int(s)) for s in np.unique(status[rows]))
                lines.append(f"  {f'Stream {name}:':<19}{n} of {status.size} particles were "
                             f"stopped {text}; their status is '{now}' although they are still "
                             "inside the ocean mesh")
    return lines


def _step_velocity_terms(setup, state, *, t_start: float, g: int, dt: float, records,
                         samples, mesh, sample_interp: str, on_family, lock=None, columns=None,
                         covered=None, below_ice=None):
    """The ``VelocityTerms`` of one step (``engine.velocity_terms``): the active sources
    over the step's stream records (``records``: ``{stream: {index: record}}``), the held
    Stage-2 samples, the properties of ``state`` (after Stage 2) as float64, the stage
    clock from ``t_start``, the step-start age ``(g - max(release step, 0))·dt`` of every
    particle, its real status (``SURFACED`` included), ``on_family``, told the
    family the step function takes, the step's velocity lock ``lock``
    (``numerics.ice_drift.LockTerms`` or None), the run's own velocity for the means
    over a depth (``columns``: ``engine.velocity_terms.ColumnSource`` or None), and the
    particles below an ice shelf (``covered``, or None) with the search for the points below
    it (``below_ice``)."""
    from .engine.column import _release_g
    from .engine.streams import stream_band
    from .engine.velocity_terms import ActiveSource, VelocityTerms
    band = stream_band(dt)
    active = tuple(
        ActiveSource(stream=name, grid=plan.grid, times=times, records=records[name],
                     band=band, fields=fields, method=str(sample_interp))
        for name, plan, fields, times in setup["active"])
    age0 = (np.float64(g) - _release_g(state).astype(np.float64)) * float(dt)
    props = {name: np.ascontiguousarray(state.extras[name], dtype=np.float64)
             for name in setup["properties"]}
    return VelocityTerms(adds=setup["adds"], active=active, passive=dict(samples or {}),
                         properties=props, constants=setup["constants"], t_start=float(t_start),
                         age0=age0, c=setup["c"],
                         status=np.asarray(state.status).astype(np.float64),
                         needs_geo_pos=setup["needs_geo_pos"],
                         angles=getattr(mesh, "rotation_angles", None), on_family=on_family,
                         lock=lock, stops=setup["stops"], columns=columns, covered=covered,
                         below_ice=below_ice)


class _FamilyLog:
    """The integrator families a leg with velocity terms takes (logged only, never
    persisted): :meth:`at` gives the ``on_family`` of step ``g``, which counts the
    family the step function takes and prints ``velocity terms: step <g>: family <f>``
    at the first step of the leg and wherever the family changes; :meth:`summary` is
    the leg summary's line of steps per family (None before any step)."""

    def __init__(self) -> None:
        self.last: Optional[str] = None
        self.counts: Dict[str, int] = {}

    def at(self, g: int):
        def note(family: str) -> None:
            if family != self.last:
                print(f"  velocity terms: step {g}: family {family}")
                self.last = family
            self.counts[family] = self.counts.get(family, 0) + 1
        return note

    def summary(self) -> Optional[str]:
        if not self.counts:
            return None
        return "  velocity terms: steps per family: " + ", ".join(
            f"{name} {count}" for name, count in self.counts.items())


def _stream_step(caches, t_start: float, step_len: float, direction: int,
                 c: Sequence[float], *, dt: float, ahead: int
                 ) -> Dict[str, Dict[int, Dict[str, np.ndarray]]]:
    """The auxiliary-stream records of one step: for each cache the records
    of ``(t_start, step_len)`` (the others evicted first), then, with
    ``ahead`` > 0, the records of the next ``ahead`` steps queued on the
    background reader (predicted as steps of ``dt`` from this step's end;
    a wrong prediction only costs a read in the step).

    Returns ``{stream: {record index: record}}``.
    """
    out = {}
    for cache in caches:
        idx = cache.records_for_step(t_start, step_len, direction, c)
        cache.evict_except(idx)
        out[cache.name] = {i: cache.get(i) for i in idx}
    if ahead > 0:
        t = t_start + direction * step_len
        for _k in range(int(ahead)):
            for cache in caches:
                cache.prefetch(cache._records_ahead(t, dt, direction, c))
            t = t + direction * dt
    return out


# --- node-shared snapshot cache glue (core.shared_fields) ------------------
class _SnapshotReadError(Exception):
    """Distinguish a reader error from a failure of the cache files."""

    def __init__(self, error: Exception):
        self.error = error


#: gc window: snapshots kept around the writer's current index (±);
#: a straggler process outside it simply rebuilds via get_or_publish
_SHARED_GC_WINDOW = 3

#: VelocityField array attributes that ride the shared store
_SHARED_VEL_FIELDS = ("u", "v", "eta", "w", "kh_zonal", "kh_meridional",
                      "az", "stretch")


def _flatten_vel(vel: VelocityField):
    """VelocityField -> (arrays dict, JSON-able meta) for publishing."""
    arrays = {}
    for f in _SHARED_VEL_FIELDS:
        a = getattr(vel, f)
        if a is not None:
            arrays[f] = a
    # uv_vertical rides in the meta; an attached field is checked in its
    # own process (the store site in _VelCache.get)
    meta = {"uv_layout": vel.uv_layout, "kh_layout": vel.kh_layout,
            "uv_vertical": vel.uv_vertical,
            "scalar_names": sorted(vel.scalars) if vel.scalars else []}
    for nm in meta["scalar_names"]:
        arrays["scalar__" + nm] = vel.scalars[nm]
    return arrays, meta


def _assemble_vel(arrays, meta) -> VelocityField:
    """Inverse of `_flatten_vel` over mmap-attached arrays."""
    scal = {nm: arrays["scalar__" + nm]
            for nm in meta.get("scalar_names", [])}
    return VelocityField(
        u=arrays["u"], v=arrays["v"], eta=arrays.get("eta"),
        w=arrays.get("w"), kh_zonal=arrays.get("kh_zonal"),
        kh_meridional=arrays.get("kh_meridional"),
        kh_layout=meta.get("kh_layout"),
        uv_layout=meta.get("uv_layout", "element"),
        scalars=scal or None, az=arrays.get("az"),
        uv_vertical=meta.get("uv_vertical", "layer"),
        stretch=arrays.get("stretch"))


def _kelp_version() -> str:
    """Engine version for output provenance: the package version plus the
    commit when the source is a git checkout — read from ``.git`` directly,
    so it does not depend on a ``git`` binary on the compute node (shards
    of one run must stamp the same string)."""
    from pathlib import Path
    from . import __version__
    try:
        git = Path(__file__).resolve().parents[2] / ".git"
        if git.is_file():                      # worktree: "gitdir: <path>"
            txt = git.read_text().strip()
            if txt.startswith("gitdir:"):
                g = Path(txt.split(":", 1)[1].strip())
                git = g if g.is_absolute() else (git.parent / g)
        head = (git / "HEAD").read_text().strip()
        if head.startswith("ref:"):
            ref = head.split(":", 1)[1].strip()
            common = git
            if (git / "commondir").exists():
                common = (git / (git / "commondir").read_text().strip())
            sha = None
            for base in (git, common):
                if (base / ref).exists():
                    sha = (base / ref).read_text().strip()
                    break
            if sha is None and (common / "packed-refs").exists():
                for line in (common / "packed-refs").read_text().splitlines():
                    if line.endswith(" " + ref):
                        sha = line.split()[0]
                        break
        else:
            sha = head
        if sha:
            return f"{__version__}+g{sha[:9]}"
    except Exception:
        pass
    return str(__version__)


def _shared_fields_generation(numerics) -> Optional[str]:
    """Run generation of the shared snapshot cache, or None.

    The explicit ``numerics.shared_fields_generation``, else
    ``$KELP_SHARED_FIELDS_GENERATION``, else the SLURM array job id (array
    tasks = shards share it) or job id, plus the srun step id when set (the
    tasks of one ``srun`` share it; two sequential steps do not).  Two runs
    started one after the other in the same batch step without srun share
    the SLURM value — give each its own explicit generation.
    """
    import os as _os
    explicit = (getattr(numerics, "shared_fields_generation", None)
                or _os.environ.get("KELP_SHARED_FIELDS_GENERATION"))
    if explicit:
        return str(explicit)
    job = (_os.environ.get("SLURM_ARRAY_JOB_ID")
           or _os.environ.get("SLURM_JOB_ID"))
    if not job:
        return None
    step = _os.environ.get("SLURM_STEP_ID")
    return f"slurm:{job}" + (f".{step}" if step else "")


def _shared_fields_tag(config, primary_mask=None, ice_thick=None,
                       primary_scalars=()) -> str:
    """Shared-cache namespace tag for a run configuration.

    Particle shards of one run differ ONLY in seed file and output path
    — both excluded here — so they land in one namespace and share
    snapshots; anything that changes what ``read_velocities`` returns
    (data stores, variable names, mode, dtype, rotation, diffusion
    fields, the beaching dry mask, the scalars ``statistics.variables``
    adds to the read set, the concentration of a pure-ice run) changes the
    tag and gets its own namespace.

    ``primary_mask`` is the run's ``ResolvedModules.primary_mask`` (module,
    concentration variable, floor) or None: with it the tag carries
    ``ice_conc`` and, on HEALPix (whose reads with ``ice`` keep non-finite
    u, v), ``ice_no_zero``; ``mesh.wet_mask_vars`` enters only when set, so
    every other configuration keeps the tag it had before.  ``ice_thick``
    (the thickness or volume variable a pure-ice run reads with the
    concentration) enters as ``ice_thick`` only when set, and
    ``primary_scalars`` (the scalars of the run's own output its modules read
    once per step) only when there are any.
    """
    import hashlib
    import json
    from dataclasses import asdict

    from .readers._declare import record_mesh_section
    mesh_ident = record_mesh_section(config.mesh)
    if mesh_ident.get("wet_mask_vars") is None:
        mesh_ident.pop("wet_mask_vars", None)
    mode_ident = asdict(config.mode)
    if mode_ident["w_source"] is None:
        del mode_ident["w_source"]
    ident = {
        "mesh": mesh_ident,
        "mode": mode_ident,
        "data": {k: getattr(config.data, k, None)
                 for k in ("ncinput", "ncinput_u", "ncinput_v",
                           "ncinput_w", "ncinput_eta")},
        "velocity_float32": getattr(config.numerics,
                                    "velocity_float32", False),
        "diffusion": None,
    }
    # healpix separate scalar stores: only when set, so a config without
    # them keeps the tag it had before the key existed
    if getattr(config.data, "ncinput_scalars", ""):
        ident["data"]["ncinput_scalars"] = config.data.ncinput_scalars
    diff = getattr(config.numerics, "diffusion", None)
    if diff is not None and getattr(diff, "enabled", False):
        ident["diffusion"] = {
            k: getattr(diff, k, None)
            for k in ("scheme", "var_kh_zonal", "var_kh_meridional",
                      "var_az", "az_enabled")}
        if kh_field(diff) is not None:
            ident["diffusion"]["var_kh"] = kh_field(diff)
    # beaching's dry mask rides the scalar payload (run_tracking appends
    # it to the read set) — it must namespace the cache too (review
    # review 2026-08: a shared snapshot without it would silently
    # degrade beaching to dry_mask=None)
    beach = getattr(config.numerics, "beaching", None)
    if beach is not None and getattr(beach, "enabled", False):
        ident["beaching_dry_mask_var"] = getattr(beach,
                                                 "dry_mask_var", None)
    # the scalars of statistics.variables ride the scalar payload too (the
    # run reads them with every snapshot); only when a name is added, so a
    # config without them keeps the tag it had before the key existed
    added = _added_read_vars(config)
    if added:
        ident["statistics_variables"] = sorted(set(added))
    # pure ice: the concentration rides the scalar payload, and the reads on
    # HEALPix (``ice``) and on cell sides (``keep_gaps``) leave non-finite u, v
    # unzeroed
    if primary_mask is not None:
        ident["ice_conc"] = str(primary_mask[1])
        if config.mesh.type == "healpix" or config.numerics.uv_interp == "side":
            ident["ice_no_zero"] = 1
    if ice_thick is not None:
        ident["ice_thick"] = str(ice_thick)
    if primary_scalars:
        ident["primary_scalars"] = sorted(set(primary_scalars))
    # icebergs alone read the layers in the ice of a shelf as the file has them, every other run
    # reads water there (numerics.ceiling.layers_to_fill)
    if (config.mesh.type == "fesom2" and config.mode.Fdrift3D
            and set(config.modules or ()) == {"iceberg"}):
        ident["ice_as_read"] = 1
    # Identity of what is READ, not just where: a store rewritten at the
    # same path, a changed file set in a data directory, or a new engine
    # must get a fresh namespace (review 2026-09-22, F08).  Stat-based —
    # size + mtime of files and of a directory's top-level entries — so it
    # is cheap on multi-TB archives; shards of one run see the same stats.
    # A rewrite that preserves every stat needs a new shared_fields_dir.
    ident["data_stat"] = {
        k: _path_fingerprint(v) for k, v in (
            ("mesh", getattr(config.mesh, "meshpath", None)),
            *((k, getattr(config.data, k, None))
              for k in ("ncinput", "ncinput_u", "ncinput_v", "ncinput_w",
                        "ncinput_eta", "ncinput_scalars")))
        if v}
    # the eddy-induced velocity is part of the velocity a snapshot holds: its
    # settings and files, only when set
    if (eddy := getattr(config.data, "eddy_velocity", None)) is not None:
        ident["data"]["eddy_velocity"] = eddy.canonical()
        ident["data_stat"]["eddy_velocity"] = _path_fingerprint(
            list(eddy_velocity_paths(config.data)))
    ident["engine"] = _kelp_version()
    # The run GENERATION: stats cannot see an in-place rewrite of a nested
    # Zarr chunk (review 2026-09-23), so a namespace is also private to one
    # run.  Without one there is no namespace (the caller falls back to
    # local reads with a warning — review round 2: a local run had
    # generation None and shared stale snapshots with the next one).
    gen = _shared_fields_generation(config.numerics)
    if gen is None:
        raise ValueError(
            "the shared snapshot cache needs a run generation that the "
            "run's shards share and no other run uses: set "
            "numerics.shared_fields_generation (or the environment variable "
            "KELP_SHARED_FIELDS_GENERATION); under SLURM the job id and srun "
            "step are used automatically")
    ident["generation"] = gen
    payload = json.dumps(ident, sort_keys=True, default=str)
    return hashlib.sha1(payload.encode()).hexdigest()[:16]


def _primary_thick(modules) -> Optional[str]:
    """The thickness or volume variable of a pure-ice run's ``conc_at`` requirement (the
    run's ice source on the primary stream), None without one."""
    src = getattr(modules, "ice_source", None) if modules is not None else None
    if src is None or src.kind != "primary":
        return None
    return src.thick


#: the post_step inputs every pure-ice step passes (the end flag and the thickness only
#: when a kernel reads them)
_PURE_ICE_INPUTS = frozenset(("ice_conc", "ice_conc_ok", "ice_conc0", "ice_conc0_ok",
                              "ice_speed", "ice_all_masked", "ice_outside", "coastal"))


# The stat-based identity of an input path lives in kelp.resume (light, no
# tracking import: `kelp info` and the statistics compatibility record use it);
# the old name stays for callers of this module.
from .resume import path_fingerprint as _path_fingerprint  # noqa: E402


def _open_shared_cache(config, primary_mask=None, ice_thick=None, primary_scalars=()):
    """The node-shared snapshot cache of a run (``numerics.shared_fields_dir``),
    or None when the key is unset or the cache cannot open.  ``primary_mask``,
    ``ice_thick`` and ``primary_scalars`` as in :func:`_shared_fields_tag`."""
    shared_dir = getattr(config.numerics, "shared_fields_dir", None)
    if not shared_dir:
        return None
    try:
        from .core.shared_fields import SharedFieldCache
        return SharedFieldCache(shared_dir, _shared_fields_tag(config, primary_mask, ice_thick,
                                                              primary_scalars))
    except Exception as exc:
        warnings.warn(f"shared_fields disabled: {exc!r} — local reads.",
                      RuntimeWarning)
        return None


def _statistics_variable_bytes(reader, ds, mesh, mode, index, names, shared, *,
                               open_water=None):
    """Validate the initial scalar records and return their decoded sizes.
    ``open_water``: the keyword of a pure-ice HEALPix run's concentration
    reads (``readers.open_water_kwargs``), passed to ``read_scalar_fields``
    only when non-empty."""
    ow = dict(open_water or {})

    def probe():
        sizes = {}
        for name in names:
            try:
                got = reader.read_scalar_fields(ds, index, mesh, [name], mode, **ow)
            except (ValueError, KeyError) as exc:
                raise ValueError(
                    f"statistics.variables: {name!r} cannot be read from the "
                    f"run's dataset at the start record ({exc}); valid: the "
                    "name of a scalar variable the dataset holds") from exc
            sizes[name] = int(np.asarray(got[name]).nbytes)
            del got
        return sizes

    def build():
        try:
            return {}, probe()
        except Exception as exc:
            raise _SnapshotReadError(exc) from exc

    if shared is not None:
        try:
            (_, sizes), _ = shared.get_or_publish(f"probe{index:08d}", build)
        except _SnapshotReadError as exc:
            raise exc.error from None
        except Exception as exc:
            warnings.warn(f"shared_fields: reading the statistics variable sizes "
                          f"in this process: {exc!r}", RuntimeWarning)
        else:
            return {name: sizes[name] for name in names}
    return probe()


# ---------------------------------------------------------------------------
# Time-averaging midpoint shift
# ---------------------------------------------------------------------------

def _refuse_run_options(config, reader, mesh, ds, resolved=None) -> None:
    """The refusals of option combinations a run makes before any output
    exists, on the loaded mesh and the opened dataset (metadata only): the
    u/v layout against ``numerics.uv_interp``, spatial Kh on the readers
    without it and in 3-D, the combined diffusion drift, the periodic windows
    and the rk45 limits.  ``run_tracking`` and
    ``kelp.statistics.FlowSampler`` call it, and before it, with the mesh just
    loaded, ``side_checks.refuse_run`` and, with the dataset just opened,
    ``readers.check_az_source``.  ``resolved``: the run's ``ResolvedModules``, or None."""
    # -- uv_interp x uv_layout fail-fast (pre-writer; spec 2026-06-06) --
    # The probe is metadata-only (dims/sizes).  Readers without it keep
    # the step-0 in-loop guard as backstop.
    probe_fn = getattr(reader, "probe_uv_layout", None)
    probed = None if probe_fn is None else probe_fn(ds, config.mode, mesh)
    check_layout(config, mesh, probed)
    refuse_under_ice(config, mesh, ds, probed, resolved)
    if probed is not None:
        # mode.uv_vertical: linear also refuses element u/v on a mesh
        # without the element bottoms or with ice-shelf cavities here
        _validate_uv_compat(probed,
                            config.numerics.uv_interp,
                            uv_vertical_option=_uv_vertical_option(
                                config.mode),
                            mesh=mesh)
    if (getattr(mesh, "metadata", None)
            and mesh.metadata.get("healpix_geometry") == "pixel"
            and config.numerics.diffusion.enabled
            and config.numerics.diffusion.scheme in ("em", "m1")):
        # Pre-writer twin of the reader's fail-fast: without it the
        # NotImplementedError fires on the first velocity read, AFTER
        # the output file was created (2026-08 review round 3).
        raise ValueError(
            "healpix pixel geometry v1 does not support spatial Kh "
            "fields (em/m1 diffusion) — use the dual geometry or "
            "uniform Kh.")
    if (config.mesh.type == "fesom14"
            and config.numerics.diffusion.enabled
            and config.numerics.diffusion.scheme in ("em", "m1")):
        # Same pre-writer rule: the reader never reads diffusivity fields,
        # so the step would fail on the missing Kh after the output exists.
        raise ValueError(
            f"mesh.type 'fesom14': diffusion scheme "
            f"{config.numerics.diffusion.scheme!r} reads spatial Kh fields "
            "(diffusion.var_kh_zonal / var_kh_meridional), which FESOM 1.4 "
            "output does not carry. Use diffusion.scheme: uniform with "
            "kh_zonal / kh_meridional.")
    # -- spatially varying Kh in 3-D (pre-writer): the 3-D steps implement
    # neither the combined nor the split_rk kick; without this the
    # integrator's refusal fired in step 0, after the writer had created the
    # output (the integrator check stays as the backstop for direct callers)
    refusal = diffusion_3d_refusal(config.numerics.diffusion,
                                   config.numerics.integrator, config.mode)
    if refusal is not None:
        raise ValueError(refusal)
    # -- combined-diffusion x uv_interp fail-fast (pre-writer) --
    # em/m1 + Euler auto-resolves to composition='combined', whose drift
    # kernel is element-centre leastsq math; without this guard the
    # conflict only surfaced inside step 0, AFTER the writer had created
    # the output file (review 2026-07-02; the run_single_realization /
    # euler_step check remains as the backstop for direct callers).
    _diff_pre = config.numerics.diffusion
    if (_diff_pre.enabled and _diff_pre.scheme in ("em", "m1")
            and config.numerics.uv_interp != "leastsq"
            and _resolve_composition(
                _diff_pre, config.numerics.integrator) == "combined"):
        raise ValueError(
            "diffusion scheme 'em'/'m1' with integrator 'euler' resolves "
            "to composition='combined', whose drift kernel is element-"
            "centre leastsq math — incompatible with numerics.uv_interp="
            f"{config.numerics.uv_interp!r}.  Use uv_interp: leastsq, or "
            "integrator rk2/rk4 with diffusion.composition: split_rk.")

    # -- periodic-window fail-fasts (pre-writer) --
    # The windows act on MESH-FRAME coordinates; a rotated mesh would
    # fold rotated longitudes while the user reasons geographically.
    # The raising sanity checks (window/mesh non-overlap, dateline
    # straddle) also run here so a typo'd config cannot leave an empty
    # output file behind; run_single_realization repeats both (with the
    # ghost-side warnings) as the direct-caller backstop.
    if (getattr(config.numerics, "periodic_lon", None) is not None
            or getattr(config.numerics, "periodic_lat", None) is not None):
        if getattr(mesh, "rotation_angles", None) is not None:
            raise ValueError(
                "numerics.periodic_lon/periodic_lat apply to MESH-FRAME "
                "coordinates and cannot be combined with mesh.rotation "
                "(the fold would act on rotated longitudes)."
            )
        _validate_periodic_windows(
            mesh, getattr(config.numerics, "periodic_lon", None),
            getattr(config.numerics, "periodic_lat", None), warn=False)

    # -- rk45 fail-fasts (pre-writer, TODO 2.3) --
    # The adaptive integrator is v1-narrow: 2-D + leastsq + linear time
    # interpolation only.  Reject unsupported combinations BEFORE the
    # writer creates the output file (node-layout + leastsq is already
    # rejected by the uv-compat probe above).
    if config.numerics.integrator == "rk45":
        if config.mode.Fdrift3D:
            raise NotImplementedError(
                "integrator 'rk45' is 2-D only (v1); use rk2/rk4 for 3-D "
                "runs")
        if config.numerics.uv_interp != "leastsq":
            raise NotImplementedError(
                "integrator 'rk45' supports uv_interp='leastsq' only "
                f"(v1), got {config.numerics.uv_interp!r} — node-layout "
                "runs need rk2/rk4 + barycentric")
        if getattr(config.numerics, "temporal_reconstruction",
                   "linear") == "pchip":
            raise ValueError(
                "integrator 'rk45' does not support "
                "temporal_reconstruction='pchip' (v1) — per-particle "
                "substep times cannot use the 4-snapshot bundle yet")
        if getattr(config.numerics, "elem_search", "local") == "walk":
            raise ValueError(
                "elem_search='walk' is not supported with integrator "
                "'rk45' (v1): carried elements would be neither used nor "
                "updated")


def _refuse_run_starts(config, *, start_idx, sim_time_start, file_times,
                       n_time_total, on_exhausted, temporal_interp, dt, cyc,
                       n_steps) -> None:
    """The refusals of the realizations' starts a run makes before any
    output exists: under ``on_exhausted: stop`` every start on the records,
    (:func:`kelp.readers.refuse_realization_starts`, which ``kelp info``
    calls too), and in a time-interpolated RK run every start on the step
    grid (``_check_step_grid``).  ``run_tracking`` and
    ``kelp.statistics.FlowSampler`` call it."""
    # Under "stop" every realization must start on a record (cycle wraps);
    # one function with `kelp info`
    refuse_realization_starts(config, start_idx=start_idx, sim_time_start=sim_time_start,
                              file_times=file_times, n_time_total=n_time_total,
                              on_exhausted=on_exhausted, temporal_interp=temporal_interp,
                              dt=dt, cyc=cyc)

    # A time-interpolated RK run takes steps that land on every record they
    # reach (_check_step_grid): refused here, before any output exists, for
    # every realization's start (run_single_realization repeats the check);
    # one function with `kelp info`
    refuse_step_grid_starts(config, start_idx=start_idx, sim_time_start=sim_time_start,
                            file_times=file_times, n_time_total=n_time_total,
                            on_exhausted=on_exhausted, temporal_interp=temporal_interp,
                            dt=dt, cyc=cyc, n_steps=n_steps)

def _release_date_offsets(config, ds, *, temporal_interp, sim_time_start,
                          start_idx, file_times, n_time_total, dt, n_steps):
    """The release offsets (s) of ``time.release_dates``, or None without the
    key; refused when the dates and ``time.n_pulses`` disagree or a date is
    not a whole number of steps from the record clock origin
    (``core.release.release_date_offsets``).  ``run_tracking`` and
    ``kelp.statistics.FlowSampler`` call it."""
    from .core.release import release_clock_origin, release_date_offsets
    release_dates = config.time.release_dates
    release_offsets = None
    if release_dates is not None:
        if len(release_dates) != int(config.time.n_pulses):
            raise ValueError(
                f"time.release_dates holds {len(release_dates)} date(s) but "
                f"time.n_pulses = {config.time.n_pulses}; with release_dates "
                "leave n_pulses unset (it is the number of dates)")
        t_g0_release = release_clock_origin(
            temporal_interp=bool(temporal_interp), sim_time_start=sim_time_start,
            start_idx=start_idx, file_times=file_times,
            n_time_total=n_time_total, dt=dt)
        release_offsets = release_date_offsets(
            release_dates, t_g0=t_g0_release, epoch=time_axis_epoch(ds), dt=dt,
            direction=1 if config.mode.time_dir >= 0 else -1, n_steps=n_steps)
    return release_offsets


def _probe_scalars(reader, ds, mesh, mode, start_idx, n_time_total, names,
                   **open_water):
    """Read the scalar fields ``names`` at the start index (clamped into the
    records), so a missing or misplaced variable is refused before any output
    exists.  ``run_tracking`` (``mode.sample_vars``, ``beaching.dry_mask_var``)
    and ``kelp.statistics.FlowSampler`` call it.  ``open_water``: the keyword
    of a pure-ice HEALPix run's concentration reads
    (``readers.open_water_kwargs``; empty for every other run)."""
    probe_idx = max(0, min(int(start_idx), n_time_total - 1))
    reader.read_scalar_fields(ds, probe_idx, mesh, names, mode, **open_water)


def _refuse_beaching_inputs(config, ds) -> None:
    """The refusals of a beaching configuration on the opened dataset:
    ``beaching.use_eta`` without a sea-surface height.  ``run_tracking`` and
    ``kelp.statistics.FlowSampler`` call it (beaching enabled)."""
    beach_cfg = config.numerics.beaching
    eta_names = ["ssh", "eta", "zos"]
    cfg_eta = getattr(config.mode, "var_eta", None)
    if cfg_eta:
        eta_names.append(cfg_eta)
    if (beach_cfg.use_eta and "fesom14_has_eta" in ds.attrs
            and not int(ds.attrs["fesom14_has_eta"])):
        # the FESOM 1.4 reader opened no sea-surface height: eta = 0
        name = cfg_eta or "zos"
        raise ValueError(
            "beaching.use_eta: true needs the sea-surface height, but no "
            f"file under data.ncinput holds {name!r} (FESOM 1.4 data "
            "without it has eta = 0 everywhere, so eta never dries a "
            f"node). Add the {name!r} files to data.ncinput (or set "
            "mode.var_eta to the name the files use), or set "
            "beaching.use_eta: false")
    if beach_cfg.use_eta and not any(k in ds for k in eta_names):
        raise ValueError(
            "beaching.use_eta=true requires an ssh/eta/zos (or the "
            "configured mode.var_eta) variable in the dataset (the "
            "FESOM2 reader otherwise substitutes zeros, hiding all "
            "eta-driven drying).")


# --- u/v interpolation x layout compatibility (spec 2026-06-06) ---
def _validate_uv_compat(uv_layout: str, uv_interp: str,
                        uv_vertical_option: str = "layer", *,
                        mesh=None) -> None:
    """leastsq / edge_leastsq are element-centre math and cannot consume
    node-based velocities — fail with the actionable fix.  With
    ``mode.uv_vertical: linear`` the layout and the interpolator must be
    in the layout table (node layout: ``barycentric``; element layout:
    ``leastsq``, ``edge_leastsq``, ``barycentric``; cell sides: ``side``),
    and element-layout u/v on a z-level ``mesh`` (when given) need the element bottoms and no
    ice-shelf cavities (:func:`_check_linear_element_mesh`; a sigma mesh
    needs neither)."""
    if (uv_layout == "side") != (uv_interp == "side"):
        raise ValueError(
            "numerics.uv_interp 'side' and velocities on the cell sides "
            f"(uv_layout='side') go together; got uv_layout={uv_layout!r}, "
            f"uv_interp={uv_interp!r}.")
    if uv_layout == "node" and uv_interp in ("leastsq", "edge_leastsq"):
        raise ValueError(
            "node-based velocities (uv_layout='node', e.g. FESOM2 "
            "unod/vnod) require numerics.uv_interp: 'barycentric' — "
            f"{uv_interp!r} interpolates element-centre values.")
    if uv_vertical_option != "linear":
        return
    if uv_interp not in _LINEAR_UV_INTERP.get(uv_layout, ()):
        raise _linear_option_layout_error(uv_layout, uv_interp)
    if uv_layout == "element" and mesh is not None:
        _check_linear_element_mesh(mesh)


# --- rotated-frame boundary (spec 2026-06-06: Seeds / Output / Checkpoints) ---
def _validate_periodic_windows(mesh, periodic_lon, periodic_lat,
                               warn=True):
    """Sanity-check periodic windows against the mesh (fail fast on the
    configs whose failure mode would otherwise be silent).

    Raises
    ------
    ValueError
        * window and mesh extent do not overlap (every fold would land
          off-mesh — silent mass death);
        * with ``periodic_lon``: the mesh straddles the ±180 branch cut
          (the integrators normalize positions to [-180, 180) after
          every displacement, so a position crossing the cut RELOCATES
          into the mesh's far side and the fold teleports it — round-2
          review measured a 340° jump; dateline channels are
          unsupported with periodic lon windows).

    Warns (``warn=True``)
    ---------------------
    RuntimeWarning per window side the mesh does not extend past —
    particles crossing that side die OUTSIDE before the fold can catch
    them (the ghost-band contract).

    Longitude comparisons are BRANCH-AWARE: mesh node lons are unwrapped
    around the window centre first, so a mesh stored in the 0..360
    branch (e.g. nodes 349..356 with window [-10, -5]) validates
    correctly (review round 2: raw min/max false-rejected it).
    """
    for _axis, _win, _vals in (
        ("lon", periodic_lon, mesh.nodes_lon),
        ("lat", periodic_lat, mesh.nodes_lat),
    ):
        if _win is None:
            continue
        lo, hi = float(_win[0]), float(_win[1])
        if _axis == "lon":
            # Window-branch view of the mesh (unwrap around the window
            # centre — 0..360-branch meshes validate correctly).
            c = 0.5 * (lo + hi)
            m = c + ((np.asarray(_vals) - c + 180.0) % 360.0) - 180.0
            vmin, vmax = float(np.min(m)), float(np.max(m))
            # SYMMETRIC dateline rule (round-3 review: the previous
            # wrap-span heuristic caught +180 but not -180): the whole
            # mesh — channel AND ghost band — must sit strictly inside
            # (-180, 180) in the window's branch.  The integrators
            # normalize positions to that branch after every
            # displacement, so a mesh reaching the cut either gets
            # crossings RELOCATED into its far side (teleported fold) or
            # has its ghost band made unreachable (silent mass death at
            # the seam).  Global meshes wrap natively at ±180 and need
            # no periodic window — also rejected here.
            if vmin <= -180.0 or vmax >= 180.0:
                raise ValueError(
                    "numerics.periodic_lon: the mesh (in the window's "
                    "branch) touches or crosses the ±180 cut — tracking "
                    "normalizes positions to [-180, 180) after every "
                    "displacement, which would teleport folds or make "
                    "the ghost band unreachable. The channel INCLUDING "
                    "its ghost band must lie strictly inside (-180, "
                    "180); global meshes wrap natively and need no "
                    "periodic window."
                )
        else:
            vmin = float(np.min(_vals))
            vmax = float(np.max(_vals))
        if vmax <= lo or vmin >= hi:
            raise ValueError(
                f"numerics.periodic_{_axis} window [{lo}, {hi}] does "
                f"not overlap the mesh extent [{vmin}, {vmax}] — "
                f"every fold would land off-mesh."
            )
        if not warn:
            continue
        if vmin >= lo:
            warnings.warn(
                f"mesh does not extend past the WEST/SOUTH side of "
                f"the periodic_{_axis} window [{lo}, {hi}] (mesh "
                f"{_axis} min = {vmin}): particles crossing that "
                f"side die OUTSIDE before the fold — add a ghost "
                f"band there if that side is reachable.",
                RuntimeWarning,
            )
        if vmax <= hi:
            warnings.warn(
                f"mesh does not extend past the EAST/NORTH side of "
                f"the periodic_{_axis} window [{lo}, {hi}] (mesh "
                f"{_axis} max = {vmax}): particles crossing that "
                f"side die OUTSIDE before the fold — add a ghost "
                f"band there if that side is reachable.",
                RuntimeWarning,
            )


def _apply_periodic_wrap(state, mesh, periodic_lon, periodic_lat,
                         include_dormant=False):
    """Fold the particles still drifting (the mobile set: alive or
    surfaced, ``MOBILE_STATUSES``) back into the periodic window(s).

    The ghost-band contract: the mesh extends beyond the window by at
    least one step's displacement, particles track INTO the ghost band,
    and this post-step fold maps them back — so containment/search
    machinery needs no seam awareness.  In-window particles are bitwise
    untouched (only out-of-window ones are rewritten); dead/beached/
    settled/retired/not-released particles keep their positions (death
    records stay where they died).  Wrapped particles get a FRESH
    nearest-node anchor at the folded position (the pre-fold anchor points at the
    ghost band, and beaching/sampling read it this same step) and a
    reset carried element under edge-walk tracking (the next walk
    re-seeds via its global fallback).  ``include_dormant=True`` (the
    INIT fold only) also folds NOT_RELEASED seeds, so a delayed-release
    particle placed in the ghost band activates at the folded position
    instead of dying where an immediate seed would survive.  Returns the
    SAME object when both windows are None or nothing crossed —
    byte-identity.
    """
    if periodic_lon is None and periodic_lat is None:
        return state
    lon = state.lon
    lat = state.lat
    alive = in_set(state.status, MOBILE_STATUSES)
    if include_dormant:
        alive = alive | (state.status == ParticleStatus.NOT_RELEASED)
    moved = np.zeros(state.n_particles, dtype=bool)
    new_lon, new_lat = lon, lat
    if periodic_lon is not None:
        x0, x1 = float(periodic_lon[0]), float(periodic_lon[1])
        need = alive & ((lon < x0) | (lon >= x1))
        if need.any():
            folded = x0 + np.mod(lon - x0, x1 - x0)
            # float mod can round a tiny negative onto the full period —
            # keep the fold strictly inside [x0, x1)
            folded = np.where(folded >= x1, x0, folded)
            new_lon = np.where(need, folded, lon)
            moved |= need
    if periodic_lat is not None:
        y0, y1 = float(periodic_lat[0]), float(periodic_lat[1])
        need = alive & ((lat < y0) | (lat >= y1))
        if need.any():
            folded = y0 + np.mod(lat - y0, y1 - y0)
            folded = np.where(folded >= y1, y0, folded)
            new_lat = np.where(need, folded, lat)
            moved |= need
    if not moved.any():
        return state
    idx = np.where(moved)[0]
    nn = state.nearest_node.copy()
    nn[idx] = find_nearest_nodes(mesh, new_lon[idx], new_lat[idx])
    kw = dict(lon=new_lon, lat=new_lat, nearest_node=nn)
    if state.elem is not None:
        elem = state.elem.copy()
        elem[idx] = -1
        kw["elem"] = elem
    return state.replace(**kw)


def _on_land(mesh, lon, lat, nearest_node, elem=None):
    """Which of the points lie in a dry cell of ``mesh.sides`` (``cell_levels == 0``).  With the
    cells the particles carry (``elem``) the search starts there: the same answer, three times
    as fast."""
    if elem is not None:
        elem, inside = find_containing_elements_walk(mesh, lon, lat, elem)
    else:
        elem, inside = find_containing_elements(mesh, lon, lat, nearest_node)
    return inside & (mesh.sides.cell_levels[np.where(inside, elem, 0)] == 0)


def _end_on_land(before, after, mesh, *, strand=False, crossed=None):
    """End the particles whose step led over land (``crossed``) and, on a mesh with
    velocities on the cell sides (``mesh.sides``), those on land.

    No current crosses a closed side, but a long step can cut a corner of the coast, and wind,
    waves and the diffusion kick know of none; a sinking particle on land would settle at the
    surface, and there is no water to sample.  An ended particle is ``OUTSIDE`` /
    ``OUT_OF_BOUNDS`` at its step-start position, with the anchor of that
    position and its step-start element, as where a step leaves the mesh; with
    ``strand`` it is ``BEACHED`` there, without a reason, and may return.  A
    trial point of the integrator on land is no end: it has zero current and
    the terms.

    Parameters
    ----------
    before, after : ParticleState
        The states handed to and returned by the step function: a particle
        ends when its end point lies on land.  With the same state twice, at
        the start of a step before the modules run: when it is on land
        already (a seed).
    mesh : Mesh
    strand : bool
        Beaching is on, on a mesh with ``sides``: a step onto or over land strands the
        particle.  On the other meshes the beaching hook decides, as for every step that
        leaves the mesh.
    crossed : int8 (P,), optional
        :func:`kelp.engine.coast.crossed_land` of the step.  Over an open edge of the mesh the
        particle has left it: ``OUTSIDE`` also with ``strand``.

    Returns
    -------
    state : ParticleState
        ``after`` itself when no particle ends.
    n : int
        How many particles ended at land.
    """
    idx = np.flatnonzero(in_set(after.status, MOBILE_STATUSES))
    if not idx.size:
        return after, 0
    lost = np.zeros(idx.size, dtype=bool)
    if mesh.sides is not None:
        lon, lat, nn = after.lon[idx], after.lat[idx], after.nearest_node[idx]
        elem = None if after.elem is None else after.elem[idx]
        if after is before and elem is None:
            nn = find_nearest_nodes(mesh, lon, lat)  # a particle released this step has none
        lost = _on_land(mesh, lon, lat, nn, elem)
    left = np.zeros(after.n_particles, dtype=bool)      # over an open edge
    if crossed is not None:
        from .engine.coast import FREE, OPEN
        lost |= crossed[idx] != FREE
        left = crossed == OPEN
    if not lost.any():
        return after, 0
    gone = idx[lost]
    stranded = strand & ~left[gone]
    out = {name: getattr(after, name).copy()
           for name in ("lon", "lat", "z", "status", "nearest_node")}
    for name in ("lon", "lat", "z"):
        out[name][gone] = getattr(before, name)[gone]
    out["nearest_node"][gone] = find_nearest_nodes(mesh, before.lon[gone], before.lat[gone])
    out["status"][gone] = np.where(stranded, ParticleStatus.BEACHED, ParticleStatus.OUTSIDE)
    if after.elem is not None:
        out["elem"] = after.elem.copy()
        out["elem"][gone] = before.elem[gone]
    if after.failure_reason is not None:
        out["failure_reason"] = after.failure_reason.copy()
        out["failure_reason"][gone] = np.where(stranded, FailureReason.NONE,
                                               FailureReason.OUT_OF_BOUNDS)
    return after.replace(**out), int(np.count_nonzero(~left[gone]))


def _rest_in_layer(state, prev_status, mesh, start, end):
    """Moving layers: the depth of the particles that lie where the step began follows the column.

    A ``BEACHED`` particle, and one that this step ended at its step-start position, was not moved
    by the step.  Depths count from the moving surface: it keeps its share of the column, ``z``
    times ``end / start``, else it could return below a floor that has come up.

    Parameters
    ----------
    state : ParticleState
        After the step, before the beaching hook.
    prev_status : np.ndarray
        The statuses at the start of the step.
    mesh : Mesh
    start, end : np.ndarray, (E,)
        The stretch of the cells at the start and at the end of the step.

    Returns
    -------
    ParticleState
        ``state`` itself when no particle rests.
    """
    ended = (state.status == ParticleStatus.OUTSIDE) & in_set(prev_status, MOBILE_STATUSES)
    idx = np.flatnonzero(ended | (state.status == ParticleStatus.BEACHED))
    if not idx.size:
        return state
    cell, found = find_containing_elements(mesh, state.lon[idx], state.lat[idx],
                                           state.nearest_node[idx])
    idx, cell = idx[found], cell[found]
    z = state.z.copy()
    z[idx] *= end[cell] / start[cell]
    return state.replace(z=z)


def _step_direct(step_fn, state, *args, **kwargs):
    """``step_fn(state, ...)``: the step of a run that declares no SURFACED status."""
    return step_fn(state, *args, **kwargs)


def _step_mobile(step_fn, state, *args, **kwargs):
    """``step_fn`` with SURFACED particles shown as ALIVE; afterwards SURFACED
    is restored where the particle is still ALIVE, with ``z = 0``.

    A surfaced particle drifts with the flow at the surface: the step
    function moves it as an alive one, and the wrapper puts it back on
    ``z = 0`` (a vertical displacement of the step is dropped).  One that
    fails in the step stays as the step function left it (OUTSIDE, its
    position reverted, its reason set when reasons are tracked).  The
    status array keeps its dtype.  The step function cannot tell these
    particles from the others, so the diffusion arguments name them
    (``DiffusionStepArgs.surfaced``).  Without a SURFACED particle:
    ``step_fn(state, ...)`` itself, the same call (the same state object
    in, the step function's result object out).  The step functions
    called directly see no SURFACED handling: their kernels skip every
    status other than ALIVE.
    """
    surfaced = state.status == ParticleStatus.SURFACED
    if not surfaced.any():
        return step_fn(state, *args, **kwargs)
    if kwargs.get("diffusion") is not None:
        kwargs["diffusion"] = kwargs["diffusion"]._replace(surfaced=surfaced)
    shown = state.status.copy()
    shown[surfaced] = ParticleStatus.ALIVE
    out = step_fn(state.replace(status=shown), *args, **kwargs)
    kept = surfaced & (out.status == ParticleStatus.ALIVE)   # a failed one stays OUTSIDE, position reverted
    status = out.status.copy()
    status[kept] = ParticleStatus.SURFACED
    z = out.z.copy()
    z[kept] = 0.0
    return out.replace(status=status, z=z)


def _check_release_depths(z, name: str, *, continued: bool = False) -> None:
    """Refuse negative release depths of a 3-D run (``name``: where they come from).

    A run that goes on from its checkpoint (``continued``) started these particles at the
    surface long ago: it is warned and goes on as it began.
    """
    text = seedcheck.negative_depth_text(z)
    if text is None:
        return
    if continued:
        warnings.warn(f"{name}: {text}; this run started them there and goes on from its "
                      "checkpoint", UserWarning, stacklevel=3)
        return
    raise ValueError(f"{name}: {text}")


def _maybe_rotate_seeds(state, mesh):
    """Rotate USER/geographic seed positions into the mesh frame.

    No-op (same object) when the mesh is geographic.  Applied ONLY at
    the two user entry points (run_tracking seed load, track_particles)
    — run_single_realization treats its init_state as already in-frame
    (restart states arrive rotated).
    """
    angles = getattr(mesh, "rotation_angles", None)
    if angles is None:
        return state
    from .core.rotation import euler_matrix, rotate_lonlat
    R = euler_matrix(*angles)
    lon_r, lat_r = rotate_lonlat(state.lon, state.lat, R)
    return state.replace(lon=lon_r, lat=lat_r)


def _geo_view_for_record(state, mesh, vel_base=None):
    """Geographic COPY of the state for output (positions + vel vectors).

    The internal state stays rotated; this view feeds record/writer only.
    Returns the SAME object when the mesh is geographic (byte-identity), but
    for a longitude outside -180..180: a seed given in 0..360 keeps its number
    until the particle first moves, and a particle that ends before that
    would be written in another convention than the others.
    ``vel_base`` = ``(lon, lat)`` in the MESH frame where ``u``/``v`` were
    evaluated (the step's start position); the geographic components of a
    tangent vector depend on its base point, so un-rotating at the record
    (end) position turned the vector by the frame's change of direction
    along the step (~0.4 % at 80 °N over a day, ~180° across the pole).
    ``None`` = the record position (rk45 evaluates at the end).
    """
    angles = getattr(mesh, "rotation_angles", None)
    if angles is None:
        far = np.abs(state.lon) > 180.0
        if not far.any():
            return state
        from .core.geometry import wrap_lon
        return state.replace(lon=np.where(far, wrap_lon(state.lon), state.lon))
    from .core.rotation import (euler_matrix, unrotate_lonlat,
                                 unrotate_vectors)
    R = euler_matrix(*angles)
    lon_g, lat_g = unrotate_lonlat(state.lon, state.lat, R)
    kw = dict(lon=lon_g, lat=lat_g)
    if state.u is not None:
        if vel_base is None:
            blon, blat = lon_g, lat_g
        else:
            blon, blat = unrotate_lonlat(vel_base[0], vel_base[1], R)
        u_g, v_g = unrotate_vectors(state.u, state.v, blon, blat, R)
        kw.update(u=u_g, v=v_g)
    return state.replace(**kw)


def _record_clock_origin(*, use_tinterp, sim_time, start_time_idx, axis,
                         n_time_total, on_exhausted, dt, direction,
                         start_step_i):
    """``(T_g0, on_axis)`` for the record labels of output format 2.

    ``T_g0`` is the time of the START of global step 0, so the record written
    after global step ``g`` is labelled ``T_g0 + (g + 1)·dt·direction`` in
    both modes.  Interpolated mode: the run's first ``sim_time`` minus the
    steps already done.  Discrete mode: the time of the record where global
    step 0 started, ``start_time_idx − start_step_i·direction`` on ``axis``
    (the UNWRAPPED index a resume passes; a single record is that record) —
    anchoring on the resumed segment's own start record instead made the
    labels depend on the chain cuts wherever the record spacing differs from
    ``dt`` within ``_check_discrete_dt``'s tolerance (review 2026-10-13);
    ``sim_time_start`` does not decide the label (the reads follow the start
    index).  Without an axis, records are taken ``dt`` apart from record 0.
    ``on_axis`` says whether the clock is measured on the forcing axis —
    only then may the output carry the forcing's calendar epoch.
    """
    if use_tinterp:
        return float(sim_time) - start_step_i * dt * direction, True
    idx0 = int(start_time_idx) - int(start_step_i) * int(direction)
    if axis is not None and len(axis) >= n_time_total and n_time_total > 0:
        if n_time_total == 1:
            # one record repeated with period dt (the advertised
            # forcing_cycle_period): record idx0 of the unwrapped axis
            return float(axis[0]) + float(idx0) * float(dt), True
        # discrete mode only, which an exact cycle never reaches (refused
        # by _refuse_discrete_exact_cycle): the legacy rule
        return _index_to_sim_time(idx0, axis, n_time_total,
                                  on_exhausted, cycle=None), True
    return float(idx0) * float(dt), False


def _release_arrays(state, mesh, t_g0, dt, direction):
    """Geographic release positions and release instants of every particle.

    The instant is the start of the particle's release step ``r``
    (``release_step``; activation happens before the integrator of global
    step ``r``): ``T_g0 + max(r, 0)·dt·direction`` — always defined.  The
    positions come from ``state.release_*`` (mesh frame, un-rotated here);
    NaN when the state does not know them (a restart written before output
    format 2).
    """
    n = state.n_particles
    r = (np.zeros(n) if state.release_step is None
         else np.maximum(np.asarray(state.release_step, dtype=np.float64),
                         0.0))
    t = t_g0 + r * dt * direction
    if state.release_lon is None:
        nan = np.full(n, np.nan)
        return nan, nan.copy(), nan.copy(), t
    lon, lat = state.release_lon, state.release_lat
    angles = getattr(mesh, "rotation_angles", None)
    if angles is not None:
        from .core.rotation import euler_matrix, unrotate_lonlat
        lon, lat = unrotate_lonlat(lon, lat, euler_matrix(*angles))
    return (np.array(lon, dtype=np.float64, copy=True),
            np.array(lat, dtype=np.float64, copy=True),
            np.array(state.release_z, dtype=np.float64, copy=True), t)


def _validate_restart_frame(restart_angles, mesh):
    """Reject resuming a checkpoint in a different coordinate frame.

    Caller-driven resume recipe::

        r = load_restart(path)
        _validate_restart_frame(r["rotation_angles"], mesh)
        _validate_restart_uv_vertical(r["uv_vertical"], mode)
        run_single_realization(..., init_state=r["state"],
                               start_step_i=r["step_i"] + 1, ...)
    """
    mesh_angles = getattr(mesh, "rotation_angles", None)
    ra = tuple(restart_angles) if restart_angles is not None else None
    ma = tuple(mesh_angles) if mesh_angles is not None else None
    if ra != ma:
        raise ValueError(
            f"checkpoint frame {ra} does not match mesh frame {ma}; "
            "resume with the same mesh.rotation as the original run")


def _validate_restart_uv_vertical(restart_value, mode) -> None:
    """Reject resuming a checkpoint under another ``mode.uv_vertical``.

    ``restart_value`` is ``load_restart(path)["uv_vertical"]``: the rule
    the checkpoint was written with, ``None`` for a checkpoint without it
    (a ``"layer"`` run, or a file written before the option existed).  A
    resumed segment must keep the rule, or one trajectory mixes the
    piecewise-constant and the depth-linear u/v.  Caller-driven, like
    :func:`_validate_restart_frame`::

        r = load_restart(path)
        _validate_restart_frame(r["rotation_angles"], mesh)
        _validate_restart_uv_vertical(r["uv_vertical"], mode)
        run_single_realization(..., init_state=r["state"], ...)

    Raises
    ------
    ValueError
        The two rules differ (the message names both).
    """
    stored = "layer" if restart_value is None else str(restart_value)
    current = _uv_vertical_option(mode)
    if stored != current:
        raise ValueError(
            f"the checkpoint was written with mode.uv_vertical {stored!r}, "
            f"this run has {current!r}; resume with mode.uv_vertical: "
            f"{stored} (a rule change mixes two vertical u/v rules in one "
            "trajectory — start a new run from the seeds to change it)")


def _validate_restart_max_age(restart_value: Optional[int],
                              max_age_steps: Optional[int]) -> None:
    """Reject resuming a checkpoint under another maximum particle age.

    ``restart_value`` is ``load_restart(path)["max_age_steps"]``: the
    resolved step count of ``time.max_age_days`` the checkpoint was written
    with, ``None`` for a checkpoint of a run without the key (or written
    before the key existed); ``max_age_steps`` is this run's value
    (``resolve_max_age_steps(config.time.max_age_days, dt)``).  Caller-driven,
    like :func:`_validate_restart_frame`::

        r = load_restart(path)
        _validate_restart_max_age(r["max_age_steps"], max_age_steps)
        run_single_realization(..., init_state=r["state"],
                               max_age_steps=max_age_steps, ...)

    Raises
    ------
    ValueError
        The two values differ (the message names both; ``None`` as "off").
    """
    stored = None if restart_value is None else int(restart_value)
    current = None if max_age_steps is None else int(max_age_steps)
    if stored == current:
        return

    def _show(v):
        return "off" if v is None else f"{v} steps"

    raise ValueError(
        f"the checkpoint was written with time.max_age_days {_show(stored)}, "
        f"this run has {_show(current)}; resume with the same "
        "time.max_age_days and numerics.dt as the run that wrote the "
        "restart; a particle's expiry would otherwise change mid-run")


def _resolve_composition(diff_cfg, integrator_name: str) -> str:
    """The resolved diffusion composition (kelp.core.config.resolve_composition)."""
    return resolve_composition(diff_cfg, integrator_name)


def _compute_default_dres_m(mesh) -> float:
    """Mesh-derived default for ``DiffusionConfig.dres_m``.

    The central-difference gradient samples Kh at ``±dres_m`` around the
    particle.  A reasonable default is the median element edge length —
    short enough to resolve gradients on the local stencil, long enough
    to avoid land-mask noise — clipped to ``[100 m, 50 km]`` to handle
    both fine FESOM-C and coarse FESOM2 global meshes.

    The computation walks each element's edges in metres using the
    centre-element's latitude for the longitude metric — exact enough
    for a heuristic default; per-element local metrics would make the
    formula prettier but would not change the clipped result.
    """
    elem_nodes = mesh.elem_nodes
    nodes_lon = mesh.nodes_lon
    nodes_lat = mesh.nodes_lat
    if elem_nodes.shape[0] == 0:
        return 1000.0  # degenerate mesh fallback

    # Sample at most 5000 elements to keep the cost trivial on global meshes.
    n_e = elem_nodes.shape[0]
    if n_e > 5000:
        rng = np.random.default_rng(0)  # deterministic
        idx = rng.choice(n_e, 5000, replace=False)
    else:
        idx = np.arange(n_e)

    lengths = []
    SLM = 111120.0
    for e in idx:
        verts = elem_nodes[e]
        verts = verts[verts >= 0]
        if verts.size < 2:
            continue
        # Triangle: 3 edges; quad: 4 edges (with last-to-first wrap).
        for k in range(verts.size):
            a = int(verts[k])
            b = int(verts[(k + 1) % verts.size])
            if a == b:
                continue
            lat_mid = 0.5 * (nodes_lat[a] + nodes_lat[b])
            z0 = max(np.cos(lat_mid * DEG2RAD) * SLM, 1.0)
            # Dateline-safe lon delta — without this, an edge crossing
            # ±180° would measure as ~360° and dominate the median,
            # forcing the default toward the 50 km clip on global meshes.
            dlon_deg = ((nodes_lon[a] - nodes_lon[b]) + 180.0) % 360.0 - 180.0
            dx = dlon_deg * z0
            dy = (nodes_lat[a] - nodes_lat[b]) * SLM
            lengths.append(np.hypot(dx, dy))
    if not lengths:
        return 1000.0
    median = float(np.median(lengths))
    return float(np.clip(median, 100.0, 50000.0))


# The start-date helpers (``_shift_to_midpoints``, ``_iso_components``,
# ``_resolve_start_date``) live in :mod:`kelp.readers`, which ``kelp info``
# uses without the tracking loop; the names imported at the top of this
# module are the ones ``run_tracking`` calls.


# ---------------------------------------------------------------------------
# Single-realization tracking
# ---------------------------------------------------------------------------

def _zero_velocity_diagnostics(state, vel):
    """``state`` with zero velocity diagnostics, the arrays an integrator
    leaves on a step without living particles: ``u``, ``v``, and ``w`` when
    ``vel`` is a 3-D field (the integrators' own test)."""
    from .numerics.integrators import _is_3d
    z = np.zeros(state.n_particles, dtype=np.float64)
    return state.replace(u=z, v=z.copy(), w=z.copy() if _is_3d(vel) else None)


def _run_single_realization(
    mesh: Mesh,
    ds,
    reader,
    init_state: ParticleState,
    mode: ModeConfig,
    numerics: NumericsConfig,
    start_time_idx: int,
    n_steps: Optional[int] = None,
    n_time_total: Optional[int] = None,
    on_exhausted: str = "stop",
    verbose: bool = False,
    shared_cache=None,
    *,
    end_time_idx: Optional[int] = None,
    writer=None,
    checkpoint_freq: int = 0,
    temporal_interp: bool = False,
    file_times: Optional[np.ndarray] = None,
    file_dt: Optional[float] = None,
    sim_time_start: Optional[float] = None,
    realization_id: int = 0,
    start_step_i: int = 0,
    sample_vars: Optional[List[str]] = None,
    sample_interp: str = "leastsq",
    output_sample_vars: Optional[List[str]] = None,
    start_wet_streak: Optional[np.ndarray] = None,
    particle_offset: int = 0,
    stats=None,
    restart_path: Optional[str] = None,
    max_age_steps: Optional[int] = None,
    run_record: Optional[str] = None,
    budget=None,
    stop_every: Optional[int] = None,
    stop_flag=None,
    record_t_g0: Optional[float] = None,
    properties: Sequence[PropertySpec] = (),
    modules=None,
    generated_folder=None,
    module_seed_columns: Optional[Mapping[int, np.ndarray]] = None,
    aux_streams: Optional[Mapping[str, object]] = None,
    bed_map=None,
    seed_weights: Optional[np.ndarray] = None,
    start_nodes: Optional[np.ndarray] = None,
    _resources: ExitStack,
) -> TrajectoryRecord:
    """Run one realization of particle tracking.

    Parameters
    ----------
    mesh : Mesh
    ds : xr.Dataset (or similar)
        Open velocity dataset.  One opened with ``reader.open_dataset``
        carries the raw time stamps: with the stamp options
        (``data.time_stamp`` / ``data.time_window``) of a reader that does
        not resolve its record times, call
        ``readers.apply_time_options(ds, config.data, config.mesh.type)``
        once before (a second call shifts again); ``run_tracking`` and
        ``readers._open_run_dataset`` do it.  A dataset resolved by
        ``apply_time_options`` or by the FESOM 1.4 reader carries the
        averaging windows (the coordinate ``readers.TIME_WINDOWS``); with
        ``on_exhausted="cycle"`` the forcing period is read from it (the
        sum of the windows when they differ in length, and discrete mode is
        then refused); a dataset without it keeps the legacy period, the
        span of the records plus the last interval, and so does the axis
        synthesised from ``file_dt`` when ``file_times`` is not given.
    reader : reader class
        Must have ``read_velocities(ds, timestep, mesh, mode)``.
    init_state : ParticleState
        Initial particle positions (will be copied).
    mode : ModeConfig
    numerics : NumericsConfig
    start_time_idx : int
        First file time index.
    n_steps : int or None
        Number of tracking steps.  Takes priority over ``end_time_idx``.
    n_time_total : int or None
        Total number of time steps in the dataset (for bounds checking
        and cycling).  If None, defaults to ``ds.sizes['time']``.
    on_exhausted : str
        ``"stop"`` (default) or ``"cycle"``.
    verbose : bool
        Print progress.
    end_time_idx : int or None
        Legacy parameter.  If ``n_steps`` is not given, computes
        ``n_steps = end_time_idx - start_time_idx``.
    writer : TrajectoryWriter or None
        If given, trajectory snapshots are streamed to this writer
        (must already be opened) and the returned in-memory
        TrajectoryRecord stays empty (records go to one or the other).
    checkpoint_freq : int
        If > 0 and writer is given, write a restart checkpoint every
        this many steps.
    temporal_interp : bool
        If True, linearly interpolate velocity fields between adjacent
        file time steps.  Requires ``file_times``.
    file_times : np.ndarray or None
        Seconds-since-start for each file time index (from
        ``extract_time_info``).  Required when ``temporal_interp=True``.
    file_dt : float or None
        Optional bookkeeping; nominal file time step in seconds.  Not
        required — time brackets are derived from ``file_times``.
    sim_time_start : float or None
        Override the initial simulation time (seconds, same reference as
        ``file_times``).  Used by ``start_date`` to begin between file
        snapshots.  If None, defaults to ``file_times[start_time_idx]``.
    realization_id : int
        Index of the current realization in a multi-run loop.  Used as
        the second key in the diffusion RNG tuple so that distinct
        realizations get independent stochastic streams.  Default 0.
    start_step_i : int
        Global step offset for the diffusion RNG and checkpoint
        bookkeeping.  Set to ``load_restart(...)["step_i"] + 1`` when
        resuming from a writer checkpoint so the diffusion stream
        continues from the right point.  The local loop counter inside
        this function still runs ``0..n_steps - 1``; the diffusion
        kick keys on ``start_step_i + step_i`` and the checkpoint
        records the same global value.  Default 0 (fresh run).
    sample_vars : list of str or None
        Node-based dataset variable names to sample at each record point.
        ``None`` or empty → dormant path (no reads, no sampling, no new
        output variables — byte-identical to no-sampling).
    sample_interp : str
        Horizontal interpolation method for scalar sampling
        (``"nearest" | "leastsq" | "barycentric" | "idw"``).  Default
        ``"leastsq"``.
    output_sample_vars : list of str or None
        Subset of ``sample_vars`` that should actually appear in the
        trajectory output.  ``sample_vars`` may include variables read
        only for internal use (e.g. the beaching ``dry_mask_var``); those
        not in ``output_sample_vars`` are dropped before writing.  ``None``
        → equal to ``sample_vars`` (everything read is written).
    particle_offset : int
        Global index of ``init_state``'s particle 0 in the full (unsharded)
        release.  Every random draw (diffusion kicks, the vertical Az kick,
        stochastic beaching and resuspension) is keyed by ``particle_offset
        + i``, so a shard of a release draws exactly the numbers of the
        unsharded run.  Default 0.
    stats : kelp.statistics.StatisticsSet or None
        In-run statistics of this call (``build_statistics_set``; call its
        ``preflight`` with this call's arguments before any writer is
        opened).  The loop calls ``stats.begin`` once the record clock origin
        is known and ``stats.update(prev_state, state, global_step)`` after
        every executed step (after the beaching hook and the time advance);
        for a set that samples the forcing (``stats.sample_needs`` not
        empty) with ``fields=StepFields(start, end, mesh, numerics)``: the
        forcing brackets of the step's start and end instants, read through
        the velocity cache with ``sample_vars`` (so ``sample_vars`` must
        hold ``stats.read_vars()``; ``run_tracking`` passes them);
        after a loop that ended normally ``stats.commit(last executed step)``
        writes the final generation of the statistics store, then
        ``stats.retire_previous()``.  With ``checkpoint_freq > 0`` every
        checkpoint step (``(global step + 1) % checkpoint_freq == 0``, with
        or without a writer) and the last executed step are statistics
        checkpoints: ``stats.commit(g)``, then the standalone restart
        ``write_restart_file(restart_path, ..., statistics=payload)`` (a
        temporary file renamed into place), then ``stats.retire_previous()``;
        a last step that was a checkpoint step already makes no new
        generation.  The trajectories are not changed, and the writer's own
        checkpoints never hold statistics.  Its ``trajectories`` selection
        decides what is recorded: ``all`` every particle, as without
        statistics; ``every_nth: N`` or ``sample: p`` only the selected
        particles (by global index ``particle_offset + i``; the writer, of
        ``stats.n_trajectories(...)`` trajectories, gets their global ids,
        release values and records, and no embedded restart block: the
        standalone restart holds every particle); ``none`` nothing (no
        sampling at the record points, no writer allowed, an empty returned
        record).  ``None`` (default): no statistics.
    restart_path : str or None
        The standalone restart file of the statistics checkpoints (NetCDF;
        the file the next leg resumes from, ``load_restart(path)`` with its
        ``"statistics"`` state).  Required with ``stats`` and
        ``checkpoint_freq > 0``, refused without ``stats`` (``ValueError``
        before anything is read or written) unless ``run_record`` is given
        (resume mode: the checkpoint of the run, with or without ``stats``).  A fresh call (``stats``
        without a restart) removes a file an earlier run left there just
        before its statistics store is replaced (``stats.begin``).
    max_age_steps : int or None
        The resolved maximum particle age in steps
        (``core.release.resolve_max_age_steps(time.max_age_days, dt)``);
        ``None`` (default): no maximum age, and an ``init_state`` holding
        EXPIRED particles (status 5) is refused.  A particle released at
        global step ``r`` (``release_step``, ``None`` = 0) moves in the steps
        ``r .. r+N-1`` and becomes EXPIRED at the start of step ``r + N``,
        before the integrator call (ALIVE always; BEACHED when
        ``beaching.resuspension`` is not ``never``); its first record after
        that step keeps its final position, later records are NaN.  The
        writer gets the status flag ``5 expired`` and the global attribute
        ``max_age_steps``; the statistics restarts store it.  A resumed call
        passes the value the restart was written with
        (:func:`_validate_restart_max_age`).
    start_wet_streak : np.ndarray or None
        Initial beaching consecutive-wet-step counter (int32 ``(P,)``).
        Used by ``load_restart`` to resume the resuspension state bit-for-bit.
        ``None`` → ``init_state.extras["wet_streak"]`` when the state
        carries it, else all-zeros.  With beaching enabled the run carries
        the streak as the core property ``state.extras["wet_streak"]`` and
        every checkpoint writes it from there (``restart_wet_streak``); with
        beaching off a given streak is dropped.
    run_record : str or None
        Resume mode (:func:`kelp.resume.run_record`, the canonical JSON that
        identifies the run): ``restart_path`` is then required, with or
        without ``stats``.  Every checkpoint (each ``checkpoint_freq`` step,
        the budget stop, the end of the loop) goes through
        :func:`_resume_checkpoint`: the writer flushed, the statistics
        generation committed, the standalone restart at ``restart_path``
        renamed into place with the resume attributes (``run_record``, the
        record count, the exact ``sim_time`` in interpolated mode, the record
        clock origin ``t_g0``), then the previous generation retired.  The
        writer's own checkpoint block is not written.  A loop that ends
        normally (its steps done, or the forcing exhausted under ``stop``)
        removes the base generation of a continued statistics set and marks
        the restart complete (``writers.mark_restart_complete``); when no
        step ran in a resumed call (``start_step_i > 0``) the existing
        restart is marked.  ``None`` (default): none of this.
    budget : kelp.resume.WallBudget or None
        The wall budget of the job (needs ``run_record``).  Checked after
        every step but the last of the call, after the record and the
        periodic checkpoint; when ``budget.should_stop(global step)`` the
        loop stops there, writes the checkpoint of that step (unless the
        periodic one just did), removes the base generation of a continued
        statistics set, prints one line, and the returned record has
        ``stopped_by_budget = True``.  The step durations (without the time
        of a checkpoint in that step) go to ``budget.note_step``, the
        checkpoint durations to ``budget.note_checkpoint``, and completed
        background read durations to ``budget.note_read``.
    record_t_g0 : float or None
        The exact record clock origin ``T_g0`` a resume-mode restart stores
        (``load_restart(path)["t_g0"]``): used in place of the value
        recomputed from the call's start, so the labels and release times of
        a resumed call are those of the uncut run for any ``dt``.  ``None``
        (default): recomputed.
    properties : sequence of kelp.core.properties.PropertySpec
        Per-particle properties of the run (``()``, the default: none).
        Checked with ``check_property_specs`` (a reserved name such as
        ``wet_streak`` is refused).  Each starts from
        ``init_state.extras[name]`` when given (its dtype must be the
        spec's), else from ``spec.initial``; rides in ``state.extras``
        through every step unchanged and is checkpointed as
        ``restart_extra_<name>``.  Refused before any output: an
        ``init_state.extras`` key that is not declared (other than
        ``wet_streak``), and, in a resumed call (``start_step_i > 0``), a
        declared property missing from ``init_state.extras`` (pass the
        state of ``load_restart`` and the same ``properties``).  No
        trajectory variable is written for a property given here, whatever
        its ``to_write``.
    modules : kelp.engine.registry.ResolvedModules or None
        The run's physics modules (``resolve_config(config)``; ``None``, the
        default: none).  With ``modules`` the properties are
        ``modules.properties`` (a non-empty ``properties`` next to it is
        refused), and the module statuses the modules declare
        (``modules.declared.statuses`` among SURFACED, SETTLED and RETIRED)
        are the ones the call accepts: a SURFACED particle drifts with the
        flow at ``z = 0`` (the step functions see it as ALIVE), is folded at
        a periodic window, re-anchored and sampled at the record like an
        ALIVE one; SETTLED and RETIRED particles stay where they are.  The
        loop wraps the step function only when SURFACED is declared.
        Refused before any output: an initial state holding a status 6-8
        the modules do not declare (``modules=None`` declares none; resume
        with the ``modules`` section of the run that wrote the restart), a
        ``stats`` set built for other module statuses than the ones
        ``modules`` declares (``StatisticsSet.declared``), and a ``stats``
        section that ``kelp.statistics.config.check_statuses`` refuses for
        this call (an item type that does not handle the declared module
        statuses; a status set naming a status the call cannot hold).
        Modules with an ``init_particles`` kernel, or whose vertical column
        step runs (a 3-D run, a module writing ``velocity.vertical`` or a
        boundary, with a ``vertical_velocity`` term or the ``A_z`` kick),
        must come from ``kelp.engine.preflight.preflight_modules``: without
        a plan they are refused before any output.  The column step then
        moves the depth of every ``ALIVE`` particle after the step function
        (which no longer applies the ``A_z`` kick) and before the periodic
        fold; the init kernels give each particle its property values when
        it starts to move.  Every property of ``modules.properties`` with
        ``to_write`` (``written_properties``) is a record variable of the
        call's ``writer`` (declared before the first record, also in a
        reopened store, which must hold it) and of the returned record:
        at each record the particle's current value where the record's
        position is finite, NaN where it is not (not yet released, or
        expired before an earlier record).  Refused before any output: a
        written property named like a sampled field the call writes
        (``output_sample_vars``, else ``sample_vars``).
    generated_folder : path, optional
        The folder of the generated drivers (``run_tracking`` passes the one
        ``kelp.engine.column.build_drivers`` wrote into); None:
        ``generated_dir()`` (``KELP_GENERATED_DIR``, else
        ``NUMBA_CACHE_DIR/kelp_generated``).
    module_seed_columns : mapping of int to float64 array, optional
        Column ``k`` of the seed file, one value per particle (tiled for
        pulses), for every ``seed_column_<k>`` an init kernel reads.
    bed_map : BedMap, optional
        The map of the bed of a run whose modules ask for one
        (``kelp.engine.maps.load_run_map``); such a run is refused without it.
    seed_weights : float64 array (P,), optional
        The weight column of the seed file, one value per particle (tiled for
        pulses): the start values of the module property with
        ``initial_from="seed_weight"``.  ``init_state.extras[name]`` wins
        where given (a resumed call: the restart's values).  None: the
        property starts at its ``initial`` in every slot, also for a direct
        caller whose seed file has the column.
    start_nodes : int32 array (P,), optional
        ``find_nearest_nodes`` of the initial positions on this mesh, when the
        caller has them already (``run_tracking``, from the check of the
        seeds); None: searched here.

    Returns
    -------
    TrajectoryRecord

    Notes
    -----
    ``mode.uv_vertical: "linear"`` (layer-centred u/v linear in depth) gets
    the refusals of ``run_tracking`` here too, the layout ones (the layout
    table, an element mesh's bottoms and cavities) from the reader's
    ``probe_uv_layout`` right after the ``prepare`` hook, before any read
    and before anything is written.  A depth-linear run (the
    option, or a reader with ``native_uv_vertical = "level"``) applies
    ``mode.max_levels`` to ``mesh.sigma`` itself, from the uncut table kept
    in ``mesh.metadata["sigma_full"]`` (None restores it); a mesh cut that
    way earlier is re-cut to this call's limit whatever the option.  A
    reader's optional ``prepare(mesh, ds[, *, mode_cfg])`` hook runs at
    every call, after that cut, with this call's ``mode`` when its
    signature names ``mode_cfg`` (``_prepare_dataset``).
    """
    from .core.release import check_particle_offset
    # None (a restart written without an offset) means an unsharded run
    particle_offset = check_particle_offset(
        0 if particle_offset is None else particle_offset)
    # the maximum particle age: a whole number of steps >= 1, or None; code 5
    # (EXPIRED) only ever exists in a run with the key
    if max_age_steps is not None:
        if (isinstance(max_age_steps, (bool, np.bool_))
                or not isinstance(max_age_steps, (int, np.integer))
                or int(max_age_steps) < 1):
            raise ValueError(
                f"max_age_steps must be an integer >= 1 or None, got "
                f"{max_age_steps!r}")
        max_age_steps = int(max_age_steps)
    elif np.any(np.asarray(init_state.status) == ParticleStatus.EXPIRED):
        raise ValueError(
            "the initial state holds EXPIRED particles (status 5) but "
            "time.max_age_days is not set (max_age_steps=None); resume with "
            "the time.max_age_days and numerics.dt of the run that wrote the "
            "restart")
    # the physics modules: the properties come from them, and the module
    # statuses (6-8) they declare are the only ones the initial state may hold
    if modules is not None:
        # modules that need a preflight (an init kernel, or a column step that
        # runs) and have none are refused: there is no recompute path
        from .engine.preflight import check_preflighted
        check_preflighted(modules, kick_runs=az_kick_runs(numerics.diffusion))
        # a passive field is sampled at Stage 2 from its stream's plan: a
        # direct call without that plan is refused (nothing is opened here)
        for _f in getattr(modules, "stream_fields", ()):
            if (_f.kind == "passive_step" and _f.evaluator is None
                    and _f.stream not in (aux_streams or {})):
                raise ValueError(
                    f"modules.{_f.module}: the field {_f.role!r} of the stream "
                    f"{_f.stream!r} is sampled at every step from that stream, "
                    "and aux_streams gives no plan of it; valid: aux_streams="
                    "the stream plans of the run's preflight (run_tracking "
                    "makes them from data.aux_streams)")
        _use = getattr(modules, "bed_map", None)
        if _use is not None and bed_map is None:
            raise ValueError(
                f"modules.{_use.module}: the bed comes from the map {_use.map!r} and bed_map "
                "does not give it; valid: bed_map=kelp.engine.maps.load_run_map(config, mesh, "
                "modules) (run_tracking makes it from data.maps)")
        if len(tuple(properties)):
            raise ValueError(
                "modules and properties were both given; the properties of a run "
                "with modules are modules.properties; valid: modules=... and no "
                "properties, or properties=... and modules=None")
        properties = modules.properties
        module_statuses = tuple(s for s in modules.declared.statuses
                                if s in MODULE_STATUSES)
        # the module properties this call writes to the trajectory output: at
        # every record, and once per trajectory (scope "trajectory")
        written = written_properties(modules.properties)
        summary_specs = trajectory_properties(modules.properties)
    else:
        module_statuses = ()
        written = ()
        summary_specs = ()
    # the integer record properties keep their dtype in the records: their
    # fill where a record has no value (a dormant or hidden row)
    record_fills = {spec.name: NC_FILL[np.dtype(spec.dtype).name] for spec in written
                    if np.dtype(spec.dtype).name in NC_FILL}
    if written or summary_specs:
        # a configured run never gets here: resolve_modules refuses a written
        # property named like an entry of mode.sample_vars
        _sampled_out = set(output_sample_vars if output_sample_vars is not None
                           else (sample_vars or ()))
        _clash = [spec.name for spec in written + summary_specs
                  if spec.name in _sampled_out]
        if _clash:
            raise ValueError(
                f"run_single_realization: the module properties {', '.join(_clash)} are "
                "written to the trajectory output, and the sampled fields of this call "
                "write variables of the same names; valid: sampled fields of other "
                "names, or properties with to_write=False")
    _held = sorted(int(s) for s in np.unique(np.asarray(init_state.status))
                   if int(s) in MODULE_STATUSES and int(s) not in module_statuses)
    if _held:
        _declared = (", ".join(ParticleStatus(s).name.lower() for s in module_statuses)
                     or "none")
        raise ValueError(
            "the initial state holds particles with the statuses "
            + ", ".join(f"{ParticleStatus(s).name.lower()} ({s})" for s in _held)
            + f", which the modules of this run do not declare (module statuses "
            f"declared: {_declared}); resume with the modules section of the run "
            "that wrote the restart (modules=kelp.engine.registry.resolve_config(config))")
    # modules that need failure reasons need the array on the initial state (a
    # configured run allocates it: mode.track_failure_reason, or modules that need reasons)
    if modules is not None and modules.needs_reasons and init_state.failure_reason is None:
        raise ValueError(
            "the modules of this run need failure reasons (they state a boundary outcome, "
            "propose statuses or read a reason) but the initial state has no failure_reason "
            "array; a configured run allocates it as under mode.track_failure_reason: true; "
            "valid: init_state.replace(failure_reason=numpy.zeros(n_particles, "
            "dtype=numpy.int8)), or modules that need no reasons")
    # the statistics check: the set's labels follow the module statuses it was
    # built for, so a set built for other ones is refused; then the section
    # itself against this call's statuses (a set constructed by hand included)
    if stats is not None:
        built = tuple(int(c) for c in getattr(stats, "declared", ()))
        if built != tuple(sorted(int(c) for c in module_statuses)):
            def _names(codes):
                return ", ".join(ParticleStatus(c).name.lower() for c in codes) or "none"
            raise ValueError(
                f"run_single_realization: the statistics set was built for the module "
                f"statuses {_names(built)}, but the modules of this run declare "
                f"{_names(sorted(module_statuses))}; valid: a set built by "
                "build_statistics_set from the configuration whose modules section this "
                "run uses (modules=kelp.engine.registry.resolve_config(config))")
        from .statistics.config import check_statuses
        check_statuses(stats.cfg, declared=(modules.declared if modules is not None else None),
                       expiry=max_age_steps is not None,
                       primary_mask=(modules.primary_mask if modules is not None else None),
                       velocity_writers=(tuple(getattr(modules, "velocity_writers", ()))
                                         if modules is not None else ()),
                       lock_writer=(getattr(modules, "lock_writer", None)
                                    if modules is not None else None),
                       # without modules the property list of a direct caller
                       properties=(tuple(properties) if modules is not None or len(tuple(properties))
                                   else None),
                       property_modules=getattr(modules, "property_modules", None))
    # the step function is wrapped only when the modules declare SURFACED
    wrap_mobile = int(ParticleStatus.SURFACED) in module_statuses
    # the standalone statistics restart: refused or required before the
    # statistics store exists and before any step
    if budget is not None and run_record is None:
        raise ValueError(
            "budget (a wall budget) needs run_record: the stop writes a resume-mode "
            "checkpoint; valid: run_record=kelp.resume.run_record(...) and a restart_path, "
            "or budget=None")
    if stop_flag is not None and run_record is None:
        raise ValueError(
            "stop_flag needs run_record: the stop writes a resume-mode "
            "checkpoint; valid: run_record=kelp.resume.run_record(...) and a restart_path, "
            "or stop_flag=None")
    if stop_every is not None:
        if isinstance(stop_every, bool) or not isinstance(stop_every, int) or stop_every < 1:
            raise ValueError(
                f"stop_every must be an integer >= 1 (or None), got {stop_every!r}")
        if run_record is None:
            raise ValueError(
                "stop_every needs run_record: the stop writes a resume-mode "
                "checkpoint; valid: run_record=kelp.resume.run_record(...) and a "
                "restart_path, or stop_every=None")
    if run_record is not None and restart_path is None:
        raise ValueError(
            "run_record (resume mode) needs restart_path, the standalone restart every "
            "checkpoint is written to; valid: a restart_path (run_tracking uses "
            "kelp.resume.run_destinations(...).restart)")
    if restart_path is not None and stats is None and run_record is None:
        raise ValueError(
            "restart_path is the standalone restart of the statistics checkpoints and "
            "needs stats; valid: restart_path=None without stats (the writer's checkpoints "
            "hold the trajectory restart)")
    if stats is not None and checkpoint_freq > 0 and restart_path is None:
        raise ValueError(
            f"checkpoint_freq = {checkpoint_freq} with stats needs restart_path, the standalone "
            "restart file the statistics checkpoints are written to; valid: a restart_path "
            "(run_tracking uses <store without .zarr>_restart.nc), or checkpoint_freq = 0")
    # the trajectory selection of a statistics run (statistics.trajectories):
    # traj_sel None = every particle (all, and every run without statistics);
    # thinned (every_nth / sample) = the local indices of the selected
    # particles; none = no records at all.  A writer must hold exactly the
    # selected particles.
    traj_sel = None
    no_records = False
    if stats is not None:
        no_records = stats.trajectories.kind == "none"
        if stats.trajectories.thinned:
            traj_sel = stats.selection(particle_offset, init_state.n_particles)
        if writer is not None:
            n_traj = stats.n_trajectories(particle_offset, init_state.n_particles)
            if n_traj is None:
                raise ValueError(
                    "statistics.trajectories: none writes no trajectory file, but a writer "
                    "was given; valid: writer=None")
            if int(getattr(writer, "n_particles", n_traj)) != n_traj:
                raise ValueError(
                    f"the writer holds {writer.n_particles} trajectories, but "
                    f"statistics.trajectories ({stats.trajectories.kind}) selects {n_traj} "
                    f"of the call's {init_state.n_particles} particles; valid: a writer of "
                    f"stats.n_trajectories(particle_offset, n_particles) = {n_traj} "
                    "trajectories")
    # -- resolve n_steps (backward compat) --
    if n_steps is None:
        if end_time_idx is not None:
            # one rule with config.resolve_time_params: end - start steps
            # (this path added one more step until 2026-10-04)
            n_steps = end_time_idx - start_time_idx
            # Legacy: backward tracking started from end_time_idx
            if mode.time_dir < 0:
                start_time_idx = end_time_idx
        else:
            raise ValueError("Must provide either n_steps or end_time_idx")

    if n_time_total is None:
        n_time_total = ds.sizes["time"]

    step_fn = get_integrator(numerics.integrator)
    dt = numerics.dt
    time_dir = mode.time_dir
    output_freq = numerics.output_freq
    direction = 1 if time_dir >= 0 else -1
    # A resume computes ``start0 + n * time_dir`` with the config's FLOAT
    # time_dir; a float index reached xarray's isel and the checkpoint.
    if int(start_time_idx) != start_time_idx:
        raise ValueError(
            f"start_time_idx must be a whole record index, got "
            f"{start_time_idx!r}")
    start_time_idx = int(start_time_idx)
    # Euler has a single stage, so vel_next/dt_to_next don't affect it —
    # suppress the dt > dt_to_next warning for Euler to avoid false positives.
    _is_multistage = numerics.integrator in ("rk2", "rk4", "rk45")

    # Diffusion gate.  The composition rules spell out the
    # composition matrix; ``_resolve_composition`` enforces it.
    diff_cfg: DiffusionConfig = numerics.diffusion
    integrator_name = numerics.integrator
    composition_resolved = _resolve_composition(diff_cfg, integrator_name)
    # Uniform-scheme SCALARS carry the same diagonal-tensor semantics as
    # the em/m1 fields: under a rotated frame an unequal pair is applied
    # along the ROTATED axes (the ellipse turns with the frame).  The
    # field case warns in the readers; the scalar case warns here.
    if (diff_cfg.enabled and diff_cfg.scheme == "uniform"
            and getattr(mesh, "rotation_angles", None) is not None
            and diff_cfg.kh_zonal != diff_cfg.kh_meridional):
        warnings.warn(
            "ANISOTROPIC uniform Kh (kh_zonal != kh_meridional) under "
            "mesh.rotation: the pair is applied along the ROTATED axes, "
            "not geographic east/north. Use equal values under rotation; "
            "see docs/coordinate_frame.md §3.",
            RuntimeWarning,
        )

    # Horizontal u/v interpolation method ("leastsq" default /
    # "barycentric" / "edge_leastsq").  A step-0 guard below pins it
    # against the actual uv_layout the reader returns.
    uv_interp_resolved = numerics.uv_interp
    # Boundary-ghost value for edge_leastsq (inert for other methods).
    edge_lsq_bc_resolved = getattr(numerics, "edge_leastsq_bc", "freeslip")

    # mode.uv_vertical (depth-linear layer u/v): the run_tracking refusals
    # again, for direct callers, before any read.  A depth-linear run (the
    # option, or a reader whose u/v sit on levels) cuts the mesh to
    # mode.max_levels here as run_tracking does, so the levels, the
    # depth-point tables and the reader's arrays agree on every entry point;
    # a mesh cut earlier by the same helper is re-cut to this run's limit
    # (run_tracking's own cut: a no-op).  Layer runs on an uncut mesh keep
    # the historical behaviour (no cut here).
    uv_vertical_option = _uv_vertical_option(mode)
    _check_uv_vertical_option(
        uv_vertical_option, fdrift3d=bool(getattr(mode, "Fdrift3D", False)),
        mesh=mesh, uv_interp=uv_interp_resolved, reader=reader)
    if (uv_vertical_option == "linear"
            or getattr(reader, "native_uv_vertical", "layer") == "level"
            or "sigma_full" in (getattr(mesh, "metadata", None) or {})):
        _apply_max_levels(mesh, mode)
    # the reader's mesh-relative dataset hook, at every entry (after the
    # cut above: it sees the levels in use), with this call's mode
    _prepare_dataset(reader, mesh, ds, mode,
                     ice=getattr(modules, "primary_mask", None) is not None)
    probe_fn = getattr(reader, "probe_uv_layout", None)
    if uv_vertical_option == "linear" and probe_fn is not None:
        # the layout facts of run_tracking's pre-writer probe, for direct
        # callers too: before any read and before anything is written to
        # a caller's writer (metadata only)
        _validate_uv_compat(probe_fn(ds, mode, mesh), uv_interp_resolved,
                            uv_vertical_option=uv_vertical_option,
                            mesh=mesh)

    # Mesh-derived default for ``dres_m``:
    # median element edge length, clipped to [100 m, 50 km], computed
    # once per realization.  ``DiffusionConfig.dres_m`` overrides if
    # the user sets it explicitly.  Only needed for em/m1 schemes.
    dres_m_resolved = 0.0
    if diff_cfg.enabled and composition_resolved in ("combined", "split_rk"):
        if diff_cfg.dres_m is not None:
            dres_m_resolved = float(diff_cfg.dres_m)
        else:
            dres_m_resolved = _compute_default_dres_m(mesh)

    # -- Beaching gate (TODO 2.2).  Dormant (None / enabled=False) →
    # byte-identical no-beaching path: no topology build, no hook, no
    # status remap.  Resolve all per-run constants once here.
    beach_cfg = getattr(numerics, "beaching", None)
    beach_enabled = beach_cfg is not None and beach_cfg.enabled
    beach_run_cfg = None
    if beach_enabled:
        from .numerics.beaching import BeachRunConfig
        # Entry-point fail-fasts (spec 9/9b).  ``run_tracking`` performs the
        # same checks against the dataset and wires the internal read list,
        # but a direct ``run_single_realization`` / ``track_particles`` caller
        # bypasses that path — so re-assert them here rather than silently
        # substituting zeros (use_eta) or skipping the dry-mask read.
        eta_names = ["ssh", "eta", "zos"]
        cfg_eta = getattr(mode, "var_eta", None)
        if cfg_eta:
            eta_names.append(cfg_eta)
        if beach_cfg.use_eta and not any(k in ds for k in eta_names):
            raise ValueError(
                "beaching.use_eta=true requires an ssh/eta/zos (or the "
                "configured mode.var_eta) variable in the dataset (the "
                "FESOM2 reader otherwise substitutes zeros, hiding all "
                "eta-driven drying).")
        if beach_cfg.dry_mask_var and (
                sample_vars is None
                or beach_cfg.dry_mask_var not in sample_vars):
            raise ValueError(
                "beaching.dry_mask_var requires the run_tracking wiring (the "
                "variable must be in the internal sample list).")
        beach_crit = frozenset(beach_cfg.criteria)
        # Boundary topology + containing-element lookup are needed when
        # EITHER the deterministic coastal criterion OR the stochastic
        # criterion is active (the stochastic zone-OR keys on topology
        # data availability — Task-3 contract).
        need_topo = bool({"coastal_element", "stochastic"} & beach_crit)
        elem_coastal = elem_touches = open_edges = None
        # on_failure looks the element of a failed step up in the same flags
        if need_topo or "on_failure" in beach_crit:
            from .core.mesh import build_boundary_info
            build_boundary_info(mesh)
            if need_topo:
                elem_coastal = mesh._elem_is_coastal
            if "on_failure" in beach_crit:
                elem_touches = mesh._elem_touches_coast
                if mesh.sides is not None:
                    # the mesh tells its coasts from its open edges: what a step that
                    # leaves it met first decides
                    from .engine import coast
                    open_edges = {"neighbors": coast.water_neighbors(mesh),
                                  "closed": coast.shelf_elements(mesh)}
        # seed falls back to the diffusion seed when unset (spec).
        beach_seed = (beach_cfg.seed if beach_cfg.seed is not None
                      else numerics.diffusion.seed)
        beach_zone = (beach_cfg.zone_depth if beach_cfg.zone_depth is not None
                      else 2.0 * beach_cfg.depth_min)
        # Bundle all per-run constants once (house pattern; the hook then
        # carries only per-step variability).
        beach_run_cfg = BeachRunConfig(
            cfg=beach_cfg, crit=beach_crit, need_topo=need_topo,
            elem_coastal=elem_coastal, seed=beach_seed, zone=beach_zone,
            pid_offset=int(particle_offset), elem_touches=elem_touches,
            open_edges=open_edges,
        )
    # the maximum particle age also retires stranded particles when they can
    # be resuspended (BEACHED is final under resuspension: never)
    expire_beached = bool(beach_enabled and beach_cfg.resuspension != "never")
    # ... and settled ones where a module can lift them off the bed again
    expire_settled = modules is not None and modules.declared.releases_settled
    # -- Per-particle properties (state.extras), fixed for the whole call:
    # the module properties and, exactly when beaching is on, the core
    # property wet_streak.  Refusals before any output.
    run_extras = _start_extras(init_state, properties, start_wet_streak,
                               beach_enabled=beach_enabled,
                               resumed=int(start_step_i) > 0,
                               seed_weights=seed_weights,
                               particle_offset=int(particle_offset),
                               property_owners={p.name: m.name
                                                for m in getattr(modules, "modules", ())
                                                for p in m.properties})
    if output_sample_vars is None:
        output_sample_vars = sample_vars
    stats_only = (set(stats.read_vars()) - set(output_sample_vars or ())
                  if stats is not None else set())
    if beach_enabled:
        stats_only.discard(beach_cfg.dry_mask_var)
    if getattr(modules, "primary_mask", None) is not None:
        # the ice step reads the concentration (and a thickness) from the payload
        stats_only.discard(modules.primary_mask[1])
        if _primary_thick(modules) is not None:
            stats_only.discard(_primary_thick(modules))
    # the scalars the modules read once per step stay in the step's payload
    stats_only.difference_update(getattr(modules, "primary_scalars", ()))
    # so does the field of the horizontal kick
    stats_only.discard(kh_field(diff_cfg))

    # Temporal interpolation setup — file_dt is not required, file_times suffice.
    # Requested interpolation WITHOUT a physical axis is an error: the old
    # silent fallback advanced one snapshot per step instead (review
    # 2026-09-22).
    if temporal_interp and file_times is None and file_dt is None:
        # a direct caller passed no record times: read them from the dataset
        # (run_tracking always passes them, midpoint-shifted when averaged)
        file_times, file_dt = extract_time_info(ds)
    declared_axis = False
    if temporal_interp and file_times is None and file_dt:
        # the caller declared the snapshot interval (as run_tracking does
        # with numerics.file_dt): synthesise the axis (review 2026-09-23)
        file_times = np.arange(n_time_total, dtype=np.float64) * float(file_dt)
        declared_axis = True
    if temporal_interp and file_times is None:
        raise ValueError(
            "temporal_interp is on but the dataset has no usable time axis "
            "(no decodable 'time' coordinate with physical units); set "
            "numerics.file_dt to declare the snapshot interval, or turn "
            "temporal_interp off")
    if file_times is not None and len(file_times) > n_time_total:
        # the run reads records 0..n_time_total-1 only: ONE active axis for
        # the brackets, the exhaustion checks, the cycle period and the
        # record clock (PR review 2026-10-14)
        file_times = np.asarray(file_times)[:n_time_total]
    # direct callers (track_particles, chain drivers) often pass no record
    # times: read the axis from the dataset for this check only (passing it
    # on would switch on the discrete path's vel_next).
    _chk_times, _chk_dt = file_times, file_dt
    if not temporal_interp and file_times is None:
        # the dataset's own axis decides when it has one (a direct caller's
        # file_dt let monthly records pass; review 2026-10-04)
        _ax_times, _ax_dt = extract_time_info(ds)
        if _ax_times is not None:
            _chk_times, _chk_dt = _ax_times, (_ax_dt if file_dt is None else file_dt)
    # the cycle rule of this call, once: the exact period and seam when the
    # dataset carries averaging windows of unequal length, else None (the
    # legacy rule; always None under stop).  An axis synthesised from the
    # caller's file_dt declares equally spaced records: the windows belong
    # to the decoded axis, not to it, so it keeps the legacy rule.
    cyc = (exact_cycle(ds, _chk_times, n_time_total)
           if on_exhausted == "cycle" and not declared_axis else None)
    if not temporal_interp:
        _refuse_discrete_exact_cycle(cyc)        # the backstop for direct callers
    ice_decision = getattr(modules, "primary_ice", None) if modules is not None else None
    if ice_decision is None:
        _check_discrete_dt(numerics.dt, temporal_interp, _chk_dt, _chk_times,
                           n_records=n_time_total)
    else:
        # a pure-ice run: the records this call reads sit on its step grid,
        # cumulatively (the preflight checked each realization; this is the
        # backstop for direct callers)
        if bool(ice_decision.discrete) != (not temporal_interp):
            raise ValueError(
                f"modules.{ice_decision.module}: the pure-ice decisions were made for "
                f"temporal_interp: {not ice_decision.discrete}, this call has "
                f"temporal_interp: {bool(temporal_interp)}; preflight the modules with "
                "the run's time mode")
        if not temporal_interp:
            # on the grid of the run's origin (global step 0), so a resumed
            # call checks what the uncut run checked
            from .engine.primary_ice import check_discrete_clock
            check_discrete_clock(_chk_times, None, start_idx=int(start_time_idx),
                                 n_steps=int(n_steps), dt=float(numerics.dt),
                                 time_dir=direction, start_step=int(start_step_i))
    use_tinterp = temporal_interp and file_times is not None
    _sigma3d = (getattr(mesh, "vertical_coord", "zlevel") == "sigma"
                and bool(getattr(mode, "Fdrift3D", False)))
    # PCHIP temporal reconstruction (4-snapshot) — only in tinterp mode.
    recon_enabled = use_tinterp and numerics.temporal_reconstruction == "pchip"
    requested_ahead = _background_depth(numerics)
    # a pure-ice run: the ice step's arguments (the scratch of every step) and,
    # on HEALPix and on cell sides, the pure-ice read of every record (open
    # water, no zeroing)
    ice_args = None
    ice_read_kwargs = None
    if ice_decision is not None:
        from .numerics.ice_drift import IceStepArgs
        from .core.mesh import build_boundary_info
        _thick = _primary_thick(modules)
        ice_args = IceStepArgs.make(
            init_state.n_particles, ice_decision.conc_var, ice_decision.floor,
            ice_decision.scale, discrete=not use_tinterp, thick_name=_thick,
            thick_is_volume=(_thick is not None and modules.ice_source.thick_is_volume))
        # the coastal flags of the post-step evaluation, built once
        build_boundary_info(mesh)
        from .readers import _READERS
        if reader is _READERS.get("healpix"):
            from .readers.healpix import IceReadArgs
            ice_read_kwargs = {"ice": IceReadArgs(conc_var=ice_decision.conc_var,
                                                  floor=ice_decision.floor,
                                                  scale=ice_decision.scale,
                                                  thick_var=_primary_thick(modules))}
        elif mesh.sides is not None:
            ice_read_kwargs = {"keep_gaps": True}
        elif hasattr(reader, "ice_read_kwargs"):
            ice_read_kwargs = reader.ice_read_kwargs(
                conc_var=ice_decision.conc_var, floor=ice_decision.floor,
                scale=ice_decision.scale, thick_var=_thick, thick_is_volume=ice_args.thick_is_volume)
    # a value missing in a scalar a module reads stays missing (the module counts it)
    _module_scalars = tuple(getattr(modules, "primary_scalars", ()))
    if _module_scalars and hasattr(reader, "module_read_kwargs"):
        ice_read_kwargs = {**(ice_read_kwargs or {}),
                           **reader.module_read_kwargs(_module_scalars)}
    # auxiliary streams (data.aux_streams): their reads share the primary's
    # single background reader (one queue), so reader calls never overlap
    _stream_queue = _ReadQueue() if aux_streams else None
    vel_cache = _VelCache(
        velocity_float32=getattr(numerics, "velocity_float32", False),
        prefetch_size=getattr(numerics, "prefetch_size", 1),
        direction=direction, n_time=n_time_total,
        cycle=(on_exhausted == "cycle"),
        shared=shared_cache,
        background=requested_ahead, budget=budget, stop_flag=stop_flag,
        read_kwargs=ice_read_kwargs, queue=_stream_queue,
        check=_kh_check_of_records(diff_cfg, mesh, ds))
    _resources.callback(vel_cache.close)
    # one cache per stream, beside the primary's; never in the shared-fields
    # cache (each process reads its streams)
    stream_caches: List[_StreamCache] = []
    _stream_c: Tuple[float, ...] = (0.0,)
    _streams_ahead = 0
    if aux_streams:
        from .engine.streams import STAGE_C, stream_band, stream_steps_ahead
        _streams_ahead = stream_steps_ahead(vel_cache._depth if vel_cache._background else 0)
        _stream_c = STAGE_C.get(numerics.integrator, (0.0,))
        _src = getattr(modules, "ice_source", None) if modules is not None else None
        for _plan in aux_streams.values():
            _ice = None
            if (_src is not None and _src.kind == "stream" and _src.stream == _plan.axis.name
                    and _plan.ice is not None):
                _ice = (_src.conc, _src.thick, _plan.ice.scale, _src.floor)
            _sc = _StreamCache(_plan, get_reader(_plan.spec.reader), _plan.ds, mesh, mode,
                               band=stream_band(dt),
                               background=_streams_ahead,
                               queue=_stream_queue, budget=budget, stop_flag=stop_flag,
                               ice=_ice)
            _resources.callback(_sc.close)
            stream_caches.append(_sc)
    # a NetCDF file written by the loop (a trajectory record, a checkpoint)
    # waits for the helper's reads only when an input is read through
    # NetCDF / HDF5 (not thread-safe); Zarr inputs never wait.  The helper
    # reads the streams and the eddy-induced velocity too: every store must be
    # HDF5-free
    _eddy_ds = ()
    if EDDY_POSITION in getattr(ds, "coords", ()):
        from .readers._eddy import eddy_source
        _eddy_ds = (eddy_source(ds).ds,)
    _settle_writes = vel_cache._background and not _hdf5_free(
        ds, *(sc.ds for sc in stream_caches), *_eddy_ds)
    _writes_netcdf = (writer is not None and _settle_writes
                      and not str(getattr(writer, "path", "")).endswith(".zarr"))
    if requested_ahead:
        if vel_cache._background:
            print(f"  prefetch_background: {vel_cache._depth} "
                  f"{'window(s)' if vel_cache._prefetch > 1 else 'record(s)'} read ahead"
                  + (f"; auxiliary streams: the records of {_streams_ahead} step(s) "
                     "read ahead" if stream_caches else "")
                  + ("; NetCDF writes wait for input reads" if _settle_writes else ""))
        else:
            print("  prefetch_background: off (Numba threading layer)")
    if use_tinterp:
        # simulation time in seconds, relative to file_times[0]
        if sim_time_start is not None:
            sim_time = sim_time_start
        elif 0 <= start_time_idx < n_time_total:
            sim_time = file_times[start_time_idx]
        elif on_exhausted == "cycle":
            # a later realization's start (start + k·run_interval) wraps by
            # whole forcing periods, as the discrete reads do
            sim_time = _index_to_sim_time(start_time_idx, file_times,
                                          n_time_total, on_exhausted, dt=dt,
                                          cycle=cyc)
        else:
            # past the end was an IndexError; a negative index silently
            # read the end of the axis
            raise ValueError(
                f"start_time_idx {start_time_idx} is outside the records "
                f"[0, {n_time_total}) of the forcing (on_exhausted: stop); "
                f"start on a record, or set on_exhausted: cycle")
        # every record this run reaches lies on its step grid (RK2/RK4/RK45;
        # run_tracking checks it before any output exists, this is the
        # backstop for direct callers and later realizations)
        _check_step_grid(integrator=numerics.integrator, temporal_interp=True,
                         file_times=file_times, n_time_total=n_time_total,
                         on_exhausted=on_exhausted, cycle=cyc, dt=dt,
                         sim_time=sim_time, n_steps=n_steps,
                         direction=direction)

    # -- Physics modules: the init pass and the vertical column step (their
    # generated drivers are built here: a direct caller without
    # generated_folder gets generated_dir()).  The step function hands the
    # A_z kick to an active column step.
    module_plan = getattr(modules, "plan", None) if modules is not None else None
    init_step = column_step = None
    column_hand_over = None
    if module_plan is not None:
        from .engine.column import hand_over_kick, make_steps
        if module_plan.active:
            column_hand_over = hand_over_kick
        if module_plan.init is not None or module_plan.column is not None:
            # the epoch of the forcing axis: the solar time argument of a column term
            init_step, column_step = make_steps(
                modules, mesh, numerics, generated_folder,
                seed_columns=module_seed_columns, epoch=time_axis_epoch(ds))
    # The sub-steps of the A_z kick of the step function (no active column step)
    az_n_sub = 1
    if (column_hand_over is None and getattr(mode, "Fdrift3D", False)
            and az_kick_runs(numerics.diffusion)):
        from .numerics.az_substeps import az_sub_steps
        check_az_dt_sub_max(numerics.diffusion)
        az_n_sub = az_sub_steps(dt, numerics.diffusion.az_dt_sub_max, numerics.diffusion.var_az)
    # The post_step kernels of the modules: after the beaching hook, before the
    # resolver (None without a post_step kernel: the loop is unchanged)
    post_step = None
    if module_plan is not None and module_plan.post is not None:
        from .engine.column import make_post_step
        # the epoch of the forcing axis: the calendar inputs of a post_step kernel
        post_step = make_post_step(modules, mesh, numerics, generated_folder,
                                   epoch=time_axis_epoch(ds), bed=bed_map)
    # Stage 7b, the post_resolve kernels of the modules: after the resolver, before
    # the clock advance, the statistics and the record (None without such a kernel:
    # the loop is unchanged)
    resolve_step = None
    if module_plan is not None and getattr(module_plan, "resolve", None) is not None:
        from .engine.column import make_resolve_step
        resolve_step = make_resolve_step(modules, mesh, numerics, generated_folder)
    # Stage 2 of the step (after activation, expiry and the init pass, before
    # the integrator): the passive stream samples at the step start and the
    # update_state kernels; neither exists without them (the loop is unchanged)
    update_step = None
    if module_plan is not None and getattr(module_plan, "update", None) is not None:
        from .engine.column import make_update_step
        update_step = make_update_step(modules, mesh, numerics, generated_folder,
                                       epoch=time_axis_epoch(ds))
    # the streams sampled at Stage 2 (their passive_step fields), the names of
    # the restart=False properties, and the count of missing samples per field
    stage2_plans = ()
    if modules is not None and aux_streams:
        _passive_streams = {f.stream for f in getattr(modules, "stream_fields", ())
                            if f.kind == "passive_step" and f.evaluator is None}
        stage2_plans = tuple(p for name, p in aux_streams.items()
                             if name in _passive_streams)
    # the scalars of the run's own output sampled at Stage 2
    primary_fields = tuple(getattr(modules, "primary_fields", ()))
    # ... those read at the depth a property gives, and the averages over such a depth: at
    # Stage 2 and, in the velocity terms, at every stage (the tables of the columns are built
    # at their first use)
    primary_depths = tuple(dict.fromkeys(
        f.depth_from for f in primary_fields if f.depth_from is not None))
    column_fields = tuple(f for f in getattr(modules, "column_fields", ())
                          if f.kind == "passive_step")
    active_columns = tuple(f for f in getattr(modules, "column_fields", ())
                           if f.kind == "active_stage")
    column_tables: Dict[Tuple[str, int, bool], Any] = {}
    # the properties that start anew at every step
    reset_specs = tuple(p for p in properties if p.reset)
    # icebergs are held at a coast and at the front of an ice shelf (engine.coast)
    hold = modules is not None and int(StatusReason.ICEBERG) in modules.declared.reasons
    shelf = None
    if hold:
        from .engine.coast import hold_at_coast, shelf_elements, water_neighbors
        shelf, neighbors = shelf_elements(mesh), water_neighbors(mesh)
    restart_free = frozenset(
        prop for _m, prop in (getattr(modules, "restart_free", ()) if modules is not None
                              else ()))
    stage2_missing: Dict[Tuple[str, int, str], List[int]] = {}
    # the observers of this leg (modules with leg_monitor), in memory only
    leg_monitors = []
    for _m in (modules.modules if modules is not None else ()):
        _monitor = getattr(_m.module, "leg_monitor", lambda _dt: None)(float(dt))
        if _monitor is not None:
            leg_monitors.append((_m, _monitor))
    # The velocity terms (velocity_add kernels): their drivers and run constants, built
    # once; every step then hands the step function its VelocityTerms (the generic RK
    # driver).  Nothing of it exists without such a kernel (the loop is unchanged).
    add_drivers = ()
    if module_plan is not None and getattr(module_plan, "add", None):
        from .engine.column import make_add_drivers
        add_drivers = make_add_drivers(modules, generated_folder)
    terms_setup = None
    family_log = _FamilyLog()
    # the run's ice source on an auxiliary stream: the end-of-step evaluation of the
    # post_step kernels reads it (None for every other run: the loop is unchanged)
    ice_stream = None
    _isrc = getattr(modules, "ice_source", None) if modules is not None else None
    if _isrc is not None and _isrc.kind == "stream" and aux_streams:
        from .core.mesh import build_boundary_info
        build_boundary_info(mesh)
        ice_stream = (_isrc, aux_streams[_isrc.stream])
    # The velocity lock (a velocity_lock kernel): the lock of every particle from the
    # step-start state, then the ice velocity of the locked ones at every stage (the
    # generic RK driver); a kernel of kind "field" (field_lock) forms the lock at every
    # stage instead.  Nothing of it exists without such a kernel
    lock_step = field_lock = None
    if module_plan is not None and getattr(module_plan, "lock", None) is not None:
        from .engine.column import make_field_lock, make_lock_step
        lock_step = make_lock_step(modules, generated_folder)
        field_lock = make_field_lock(modules, generated_folder)
        if ice_stream is None:
            raise ValueError("modules: a velocity_lock kernel needs the ice velocity of a "
                             "masked_uv field requirement on an auxiliary stream")
    if add_drivers or lock_step is not None or field_lock is not None:
        terms_setup = _velocity_terms_setup(add_drivers, stream_caches, numerics.integrator,
                                            init_state.n_particles, active_columns)
    # velocities on cell sides: a particle that starts on land ends
    # before the modules run, one carried there before the column step, which knows no bed
    # there (_end_on_land; with beaching it strands); how many of those that count as outside
    # were pushed and how many started on land in this call
    coast_rule = mesh.sides is not None
    # where a step that leaves the mesh is asked what it met first, its coast or an open edge: the
    # beaching hook needs it for on_failure, the count at the end in a run without beaching
    open_edges = beach_run_cfg.open_edges if beach_enabled else None
    if coast_rule and not beach_enabled:
        from .engine import coast
        open_edges = {"neighbors": coast.water_neighbors(mesh),
                      "closed": coast.shelf_elements(mesh)}
    on_land = [0, 0]
    # an ice shelf: the particles stay below its base (engine.ceiling), the seeds inside it are
    # put on it.  A run on a mesh without cavities does not come there
    ceiling = particle_ceiling(mode, [m.name for m in getattr(modules, "modules", ())], mesh)
    place_released = None
    reads_cover = False                 # something of the run differs under the ice
    below_ice = None
    if ceiling is not None:
        from .engine import ceiling as ice_base
        in_ice = [0, 0, 0]                              # seeds, steps at the face, onto the base
        ever = np.zeros((2, init_state.n_particles), dtype=bool)

        def place_released(state, mask):
            state, n, tops = ice_base.place_released(state, mask, mesh, ceiling)
            in_ice[0] += n
            return state, tops
        below_ice = functools.partial(ice_base.points_under_ice, mesh, ceiling)
        reads_cover = bool(stage2_plans or add_drivers) or any(
            s is not None and "under_ice" in s.driver.layout.particle
            for s in (update_step, column_step))
    # there the A_z kick of a run without an active column step is taken out of the step function
    # too and made after the rule of the ice, which knows the column the particle ends in; the
    # horizontal kick (walk_2d) in every run, so that the ice can refuse it alone
    kick_below_ice = None
    if ceiling is not None and column_hand_over is None and az_kick_runs(numerics.diffusion):
        from .engine.column import hand_over_kick as column_hand_over
        from .numerics.integrators import _apply_split_az_kick as kick_below_ice
    # moving layers: the stretch at the end of the last step made
    stretch_end = None
    # what moves the particles without regard to the coast: icebergs, velocity terms and locks,
    # pure ice and the horizontal kick (that of the 3-D step on cell sides looks itself); then
    # the line of every step is followed (engine.coast).  A run without them does not come there
    coast_line = None
    # (hastings1970 looks itself on every mesh, at the line of its own kick)
    walk_looks = diff_cfg.scheme == "hastings1970" and kh_kick_runs(diff_cfg)
    walk_2d = diff_cfg.enabled and not walk_looks and (
        diff_cfg.kh_zonal > 0.0 or diff_cfg.kh_meridional > 0.0
        or diff_cfg.scheme in ("em", "m1"))        # their fields may have the default names
    if (hold or terms_setup is not None or ice_args is not None
            or (walk_2d and not (mesh.sides is not None and mode.Fdrift3D))):
        from .engine import coast
        # under an ice shelf only the icebergs cannot go
        _closed = shelf if hold else coast.shelf_elements(mesh) if mesh.sides is not None else None
        if _closed is None:
            _closed = np.zeros(mesh.n_elements, dtype=bool)
        coast_line = {"neighbors": coast.water_neighbors(mesh), "closed": _closed}
        coast_line["distance"] = coast.coast_distance(mesh, **coast_line)
    kh_wet = kh_columns(mesh) if walk_looks and diff_cfg.var_kh is not None else None
    # where the line of the flow is followed or the base of the ice looked at, that kick is made
    # after these rules, which would judge the flow and the kick as one step, and A_z after it; so
    # is the uniform kick of a 3-D step on cell sides, which looks at the coast itself too
    kick_after = None
    if (walk_looks and (coast_line is not None or ceiling is not None)
            or walk_2d and coast_line is not None and mesh.sides is not None and mode.Fdrift3D):
        from .numerics.integrators import split_kicks as kick_after
    kick_beside_ice = None
    if ceiling is not None and walk_2d:
        from .numerics.integrators import _apply_split_diffusion_kick, _lock_kh_scale
        from .numerics.integrators import _restore_locked_kick

        def kick_beside_ice(state, start, vel, dt_step, diffusion, terms):
            # as the step functions make it; a kick off the mesh ends at the start of the step
            kicked = _apply_split_diffusion_kick(start, state, mesh, dt_step, diffusion, vel)
            kh_scale = _lock_kh_scale(terms)
            return kicked if kh_scale is None else _restore_locked_kick(state, kicked, kh_scale)

    # Copy initial state
    state = init_state.replace(
        lon=init_state.lon.copy(),
        lat=init_state.lat.copy(),
        z=init_state.z.copy(),
        status=init_state.status.copy(),
        nearest_node=init_state.nearest_node.copy(),
        extras=run_extras,
    )
    if (mesh.metadata or {}).get("exact_nearest", False):
        # a checkpoint written before the guard carries approximate anchors;
        # re-anchor once so the first unfused step starts exact too (the
        # fused kernels re-anchor in-kernel anyway) — idempotent otherwise
        alive0 = np.flatnonzero(in_set(state.status, MOBILE_STATUSES))
        if alive0.size:
            nn0 = state.nearest_node.copy()
            nn0[alive0] = (
                find_nearest_nodes(mesh, state.lon[alive0], state.lat[alive0])
                if start_nodes is None else np.asarray(start_nodes)[alive0])
            state = state.replace(nearest_node=nn0)

    # -- Periodic boundary windows (idealized channel domains) --
    # Resolved once; None/None keeps every wrap call a cheap no-op.
    # Seeds placed in the ghost band (delayed-release ones included) fold
    # in before the first step.
    periodic_lon = getattr(numerics, "periodic_lon", None)
    periodic_lat = getattr(numerics, "periodic_lat", None)
    if periodic_lon is not None or periodic_lat is not None:
        # Windows are MESH-FRAME coordinates: combining them with a
        # rotated mesh would fold rotated longitudes while the user
        # reasons in geographic ones — silent nonsense; fail fast (the
        # same posture every rotation-incompatible subsystem takes).
        if getattr(mesh, "rotation_angles", None) is not None:
            raise ValueError(
                "numerics.periodic_lon/periodic_lat apply to MESH-FRAME "
                "coordinates and cannot be combined with mesh.rotation "
                "(the fold would act on rotated longitudes)."
            )
        # Ghost-band / branch sanity (branch-aware; raises on the
        # silent-failure configs, warns per missing ghost side).
        _validate_periodic_windows(mesh, periodic_lon, periodic_lat,
                                   warn=True)
    state = _apply_periodic_wrap(state, mesh, periodic_lon, periodic_lat,
                                 include_dormant=True)

    # -- Edge-walk element tracking (numerics.elem_search: walk) --
    # Named in no configuration (a direct call): as AppConfig sets it.
    # Config is authoritative: "walk" seeds the carried elements with ONE
    # global search at initialization (a restart state that already
    # carries them is resumed warm); "local" strips any carried elems so
    # a walk-run checkpoint resumed under local behaves byte-identically
    # to a pure local run.  The integrators key on state.elem is not None.
    elem_search = getattr(numerics, "elem_search", None)
    if elem_search is None:
        elem_search = "walk" if mesh.sides is not None else "local"
    if elem_search == "walk":
        if state.elem is None:
            from .core.mesh import find_nearest_nodes as _fnn
            nn0 = _fnn(mesh, state.lon, state.lat)
            el0, _ = find_containing_elements(mesh, state.lon, state.lat,
                                              nn0)
            state = state.replace(elem=el0.astype(np.int32))
        else:
            state = state.replace(elem=state.elem.copy())
    elif state.elem is not None:
        state = state.replace(elem=None)

    # -- Release positions (output format 2) --
    # A run that starts at global step 0 releases its particles here: the
    # seeds after the periodic fold, NOT_RELEASED ones included.  They ride
    # the state and every checkpoint, so each segment of a resumed chain
    # writes the same release_* variables.
    if state.release_lon is None:
        if start_step_i == 0:
            state = state.replace(release_lon=state.lon.copy(),
                                  release_lat=state.lat.copy(),
                                  release_z=state.z.copy())
        else:
            warnings.warn(
                "resumed run without release positions (a restart written "
                "before output format 2): release_lon/lat/z are NaN in this "
                "output", RuntimeWarning, stacklevel=2)

    # Rotated-frame provenance, even for caller-supplied writers: run_tracking
    # also sets this via construction metadata, so a doubled set is harmless
    # (overwrites with the same value).  Output positions are geographic
    # regardless; the attr documents the run's frame.
    angles = getattr(mesh, "rotation_angles", None)
    if writer is not None and angles is not None:
        writer.set_global_attr("rotation_angles", list(angles))
    # Provenance: stamped here too, so outputs written through this function
    # with a caller's writer (resumable-chain drivers, track_particles) carry
    # the engine and the W contract (review 2026-09-23); run_tracking's
    # construction metadata sets the same values.
    if writer is not None:
        writer.set_global_attr("kelp_version", _kelp_version())
        # the shard's place in the full release (random-draw keys; the
        # sharding concat checks it against the shard order)
        writer.set_global_attr("particle_offset", int(particle_offset))
        # whether this run draws random numbers at all (diffusion, stochastic
        # stranding or resuspension): the concat tool refuses shards whose
        # offsets do not follow the merge order when they do (or say nothing)
        writer.set_global_attr("random_draws", int(_draws_random_numbers(
            numerics, modules, column_runs=column_step is not None)))
        writer.set_global_attr("temporal_interp", int(bool(temporal_interp)))
        writer.set_global_attr("temporal_reconstruction", str(
            getattr(numerics, "temporal_reconstruction", "linear")))
        if getattr(mode, "Fdrift3D", False) and numerics.uv_interp != "side":   # side: W is recomputed
            writer.set_global_attr("w_interp", str(
                getattr(numerics, "w_interp", "leastsq")))
            writer.set_global_attr("w_positive", str(
                getattr(mode, "w_positive", "auto")))
            writer.set_global_attr("w_contract", "reader-converted-2026-09-23")
        if getattr(mode, "w_source", None) is not None:
            writer.set_global_attr("w_source", mode.w_source)
        if uv_vertical_option == "linear":
            # recorded only when on: option-off outputs carry no new attr
            writer.set_global_attr("uv_vertical", "linear")
        moving = None if mesh.sides is None else mesh.sides.moving
        if moving is not None:
            writer.set_global_attr("moving_layers", "yes")
            writer.set_global_attr("side_thickness", moving.side_thickness)
            writer.set_depth_comment("metres below the moving surface")
    # Same pattern for periodic windows: caller-supplied writers get the
    # attrs too (run_tracking also sets them via construction metadata —
    # a doubled set overwrites with the same value).
    if writer is not None:
        if periodic_lon is not None:
            writer.set_global_attr("periodic_lon", list(periodic_lon))
        if periodic_lat is not None:
            writer.set_global_attr("periodic_lat", list(periodic_lat))

    # -- Record clock, epoch and release output (output format 2) --
    # One label formula for both modes, T_g0 + (g + 1)·dt·direction, with
    # T_g0 the time of the start of global step 0: labels do not depend on
    # how a run is cut into chain segments.  The epoch is stamped only when
    # the clock is measured on the forcing axis.
    _axis = file_times if file_times is not None else _chk_times
    if _axis is not None and len(_axis) > n_time_total:
        # the run uses records 0..n_time_total-1 only: the cycle period of
        # the reads, so of the clock too (round 2 review)
        _axis = _axis[:n_time_total]
    t_g0, on_axis = _record_clock_origin(
        use_tinterp=use_tinterp, sim_time=(sim_time if use_tinterp else None),
        start_time_idx=start_time_idx, axis=_axis, n_time_total=n_time_total,
        on_exhausted=on_exhausted, dt=dt, direction=direction,
        start_step_i=start_step_i)
    if record_t_g0 is not None:
        # a resumed call: the exact origin the restart stores, not the one
        # recomputed from the call's start (bit for bit for any dt)
        t_g0 = float(record_t_g0)
    _tops = None
    if place_released is not None and start_step_i == 0:
        state, _tops = place_released(state, state.status != ParticleStatus.NOT_RELEASED)
    if init_step is not None and start_step_i == 0:
        # the start pass of a fresh call: every particle already released
        # (a resumed call has the values of its restart)
        state = init_step.run(state, state.status != ParticleStatus.NOT_RELEASED, g=0,
                              t=t_g0, dt=dt, time_dir=direction, real_id=realization_id,
                              particle_offset=particle_offset, tops=_tops)
    release = _release_arrays(state, mesh, t_g0, dt, direction)
    if stats is not None:
        stats.begin(mesh=mesh, state=state, mode=mode, numerics=numerics, t_g0=t_g0,
                    on_axis=on_axis, epoch=(time_axis_epoch(ds) if on_axis else None),
                    dt=dt, direction=direction, start_step_i=start_step_i,
                    n_steps=n_steps, particle_offset=particle_offset,
                    realization_id=realization_id, restart_path=restart_path,
                    **({"max_age_steps": max_age_steps}
                       if max_age_steps is not None else {}))
    if writer is not None:
        epoch = time_axis_epoch(ds) if on_axis else None
        cycle_period = None
        if on_exhausted == "cycle":
            cycle_period = cyc[0] if cyc is not None else (
                float(_axis[-1] - _axis[0] + (_axis[-1] - _axis[-2]))
                if on_axis and _axis is not None and len(_axis) > 1
                else float(n_time_total) * float(dt))
        if epoch is not None:
            writer.set_time_units(epoch[0], epoch[1],
                                  cycle_period=cycle_period)
        else:
            writer.set_time_units("seconds", origin_note=NO_EPOCH_NOTE,
                                  cycle_period=cycle_period)
        if traj_sel is not None:
            # thinned selection (every_nth / sample): the selected particles under their global ids
            writer.set_trajectory_ids(int(particle_offset) + traj_sel)
            writer.write_release(*(a[traj_sel] for a in release))
        else:
            if int(particle_offset):
                writer.set_trajectory_ids(int(particle_offset)
                                          + np.arange(state.n_particles))
            writer.write_release(*release)
        # every segment and shard gets the same variables, even one whose
        # particles are all dead and so never record a velocity
        if modules is None:
            writer.declare_velocity(w=bool(getattr(mode, "Fdrift3D", False)))
        else:
            from .engine.registry import velocity_long_names
            writer.declare_velocity(w=bool(getattr(mode, "Fdrift3D", False)),
                                    long_names=velocity_long_names(modules))
        if written:
            # the written module properties: declared up front, so every
            # segment and shard holds them even without a record; found again
            # in a reopened store, refused when such a store lacks one
            writer.declare_properties(written)
        if summary_specs:
            # the per-trajectory properties: (trajectory,) variables holding
            # their initial values, kept as they are in a reopened store
            writer.declare_summaries(summary_specs)
            if start_step_i > 0:
                # a call from a restart: the values of the checkpoint it
                # continues, so a store truncated at reopen never pairs its
                # records with the summaries of a later state
                _write_summaries(writer, state, summary_specs, traj_sel)
        if max_age_steps is not None:
            # only with the key: the status flags gain 5 / expired, and the
            # trajectory checkpoints carry the step count for a resume
            writer.declare_expired_status()
            writer.set_global_attr("max_age_steps", int(max_age_steps))
        if module_statuses:
            # only with module statuses: the flags list exactly the run's declared
            # codes; the velocity comments name SURFACED only when a particle can
            # become SURFACED: the column step runs, or a post_step kernel may
            # propose SURFACED (a SURFACED particle drifts with the flow, so its
            # u and v are finite in the records of the steps that move it)
            surfaced_moves = column_step is not None or (
                post_step is not None and int(ParticleStatus.SURFACED) in post_step.statuses)
            # or a module gives SURFACED as the initial status (status.initial)
            surfaced_moves = surfaced_moves or int(ParticleStatus.SURFACED) in {
                s for s, _r in getattr(modules, "initial", ())}
            writer.declare_statuses(declared_codes(max_age_steps is not None, module_statuses).statuses,
                                    surfaced_moves=surfaced_moves)
        if modules is not None:
            # only with reasons beyond 0-4 (e.g. ICE_ABSENT, LANDFAST): the
            # failure_reason flags list exactly the run's declared reasons
            from .statistics.config import BASE_REASONS, run_reasons
            reason_codes = run_reasons(modules.declared)
            if reason_codes != BASE_REASONS:
                writer.declare_reasons(reason_codes)

    record = TrajectoryRecord()
    if not no_records:      # none: the record stays empty, release included
        record.set_release(*(release if traj_sel is None
                             else tuple(a[traj_sel] for a in release)))
    vel = None
    _step_times = [] if verbose else None
    _phase_times = [] if verbose else None  # (io, step, beach, rec, stat) per step, 6.6
    _downgrade_count = 0  # how many steps had to drop time-aware RK to steady
    _recon_edge_warned = False  # one-time warn when PCHIP falls back to linear

    # For human-readable time display in verbose mode
    _ds_times = None
    _t0_epoch = None  # epoch seconds of file_times[0], for sim_time → datetime
    if verbose and "time" in ds.dims:
        _ds_times = ds["time"].values
        if np.issubdtype(_ds_times.dtype, np.datetime64):
            _t0_epoch = _ds_times[0]

    # Snapshot band.  Time-interpolated RK (``_snapshot_band``): a step that
    # reaches a snapshot to within it ends exactly ON it (its length is the
    # distance to the snapshot and the clock is set to the snapshot, below),
    # and a query that close below a snapshot starts on it
    # (``_resolve_time_bracket``), so the clock's roundoff never accumulates
    # past a snapshot (_check_step_grid puts every snapshot on the step
    # grid).  Euler and discrete mode keep the 5e-10 dt band of before: a
    # step that passes the snapshot by no more takes vel_next, with its own
    # length and clock.
    _rk_snap = use_tinterp and _is_multistage
    _snap = (_snapshot_band(dt) if _rk_snap
             else 5e-10 * max(float(dt), 1.0))

    # Last fully-executed (global step, file_idx) for the final checkpoint;
    # stays None if the loop breaks before any step runs (see end of loop).
    last_global_step_i = None
    last_file_idx = start_time_idx
    # the last step a statistics checkpoint paired with a generation
    stats_paired_step = None
    # In-run statistics that sample the forcing (StatisticsSet.sample_needs):
    # the forcing brackets of the step's start and end go to stats.update.
    # A set that samples nothing (every section of store format 1) gets
    # none of it: its steps are the steps of the run without samples.
    stat_samples = stats is not None and bool(stats.sample_needs)
    if stat_samples:
        from .statistics.base import Bracket as _StatBracket
        from .statistics.base import StepFields as _StatStepFields

    def _stat_get(i):
        # one record for the statistics, for the elevation at the step end and for the
        # check of the step length: the run's own reads (prefetch, shared cache); never an eviction
        return vel_cache.get(i, reader, ds, mesh, mode, diffusion=diff_cfg,
                             sample_vars=sample_vars)

    if vel_cache._background and on_exhausted != "cycle":
        # Bound speculative reads by the projected end of this call. The
        # actual step clock still controls demand reads.
        if use_tinterp:
            end = sim_time + direction * dt * n_steps
            if direction > 0:
                edge = int(np.searchsorted(file_times, end - _snap, side="left"))
            else:
                edge = int(np.searchsorted(file_times, end + _snap, side="right")) - 1
            flank = int((recon_enabled and _is_multistage) or bool(output_sample_vars))
            vel_cache._ahead_limit = edge + direction * flank
        else:
            vel_cache._ahead_limit = start_time_idx + direction * n_steps

    # resume mode: the last step a checkpoint was written for, the budget
    # stop, and the record count rule of the restart
    resume_ckpt_step = None
    stopped_by_budget = False
    stop_cause: Optional[str] = None
    forcing_used_up = False
    _rec_every = max(int(output_freq), 1)
    _ckpt_kw = None
    if run_record is not None:
        def _ckpt_kw(step, fidx):
            n_rec = (0 if (no_records or writer is None or step < 0)
                     else (int(step) + 1) // _rec_every)
            return dict(writer=writer, stats=stats, restart_path=restart_path,
                        state=_restart_view(state, restart_free), step_i=int(step),
                        file_idx=int(fidx),
                        rotation_angles=getattr(mesh, "rotation_angles", None),
                        particle_offset=particle_offset, uv_vertical=uv_vertical_option,
                        max_age_steps=max_age_steps, run_record=run_record,
                        n_records=n_rec, sim_time=(float(sim_time) if use_tinterp else None),
                        t_g0=float(t_g0), summary_specs=summary_specs, traj_sel=traj_sel)

    def _step_start():
        """The time of the start of the current step: ``sim_time`` (time-
        interpolated), else the record clock ``T_g0 + (g·direction)·dt``."""
        if use_tinterp:
            return float(sim_time)
        return t_g0 + (global_step_i * direction) * dt

    for step_i in range(n_steps):
        if step_i == n_steps - 1:
            vel_cache._background = False
        _t_step_start = _time.perf_counter() if verbose else 0
        _t_budget0 = _time.perf_counter() if budget is not None else 0.0
        _t_ckpt_step = 0.0
        # Global step index — drives the diffusion RNG and checkpoint
        # bookkeeping so a checkpoint→resume run reproduces the
        # continuous run bit-for-bit (the counter-RNG keying rule).
        global_step_i = start_step_i + step_i
        # The baseline of the post_resolve kernels: the resolved pair of the
        # previous step (a resumed run's first step: the checkpointed pair), taken
        # before the release and the expiry of either branch (references: both
        # return new arrays)
        if resolve_step is not None:
            status_base = state.status
            reason_base = state.failure_reason

        # -- Delayed release (TODO 2.5): activate particles whose release step
        #    has arrived (NOT_RELEASED -> ALIVE) BEFORE the step, so they advect
        #    starting this step.  No-op / same object when release_step is None,
        #    so the default path is byte-identical.  Resume mode activates
        #    after the forcing check below: a step without forcing does not
        #    run, so its release must not reach the final restart, or a run
        #    cut right before that step would end with another state.
        if run_record is None:
            state = _activate_and_init(state, global_step_i, init_step, _step_start(),
                                       dt, direction, realization_id, particle_offset,
                                       place_released)

        # Defaults: time-aware extras passed to integrator kwargs.  None
        # means steady mode (integrator ignores).
        vel_next = None
        dt_to_next = None
        recon = None  # PCHIP 4-snapshot bundle (None => linear stage build)

        if use_tinterp:
            # --- Temporal interpolation path ---
            # direction makes the payload hand RK stages the snapshot the
            # step is moving TOWARD (backward: the previous one), and an
            # on-snapshot backward query bracket downward.
            bracket = _resolve_time_bracket(
                sim_time, file_times, n_time_total, on_exhausted,
                direction=direction, cycle=cyc, snap=_snap,
            )
            if bracket is None:
                if verbose:
                    print(f"  sim_time={sim_time:.1f}s out of file range, stopping.")
                forcing_used_up = True
                break
            # PCHIP 4-snapshot reconstruction (multistage integrators only —
            # Euler ignores ``recon`` and would just waste the reads).  Resolve
            # the stencil FIRST (pure index math) so the payload keeps its
            # flanking snapshots cached — a sliding window of one read per step
            # instead of evicting + re-reading the two flanks every step.
            stencil = (_resolve_recon_stencil(bracket, n_time_total)
                       if (recon_enabled and _is_multistage) else None)
            vel, vel_next, dt_to_next, file_idx = _build_vel_payload(
                bracket, vel_cache, reader, ds, mesh, mode,
                diffusion=diff_cfg, sample_vars=sample_vars,
                direction=direction,
                keep_extra=(set(stencil[0]) if stencil is not None else None),
            )
            if stencil is not None:
                idxs4, q_time = stencil
                snaps4 = [vel_cache.get(i, reader, ds, mesh, mode,
                                        diffusion=diff_cfg,
                                        sample_vars=sample_vars)
                          for i in idxs4]
                times4 = [float(file_times[i]) for i in idxs4]
                recon = (snaps4, times4, q_time, direction)
            elif recon_enabled and _is_multistage and not _recon_edge_warned:
                warnings.warn(
                    "temporal_reconstruction='pchip': fewer than 4 "
                    "snapshots at the range edge; this step uses linear "
                    "time interpolation. Further occurrences in this "
                    "realization suppressed.",
                    RuntimeWarning, stacklevel=2,
                )
                _recon_edge_warned = True
        else:
            # --- Discrete path ---
            file_idx = start_time_idx + step_i * direction
            # the checkpoint keeps the UNWRAPPED index: a cycle-mode resume
            # from ``file_idx + 1`` then labels like the uncut run (the
            # wrapped one shifted the record clock by whole forcing periods;
            # review 2026-10-13)
            ckpt_file_idx = file_idx

            if on_exhausted == "cycle":
                file_idx = file_idx % n_time_total
            else:  # "stop"
                if file_idx < 0 or file_idx >= n_time_total:
                    if verbose:
                        print(f"  Time index {file_idx} out of range "
                              f"[0, {n_time_total}), stopping.")
                    forcing_used_up = True
                    break

            # Time-aware for discrete path: velocity samples at adjacent
            # snapshots; RK stages interpolate in time across dt.
            # Requires file_times to know inter-snapshot spacing.
            next_idx_raw = file_idx + direction
            have_next = False
            if file_times is not None:
                if on_exhausted == "cycle" and n_time_total > 1:
                    # (one cycled record is steady: no next snapshot, so no
                    # "dt exceeds dt_to_next" downgrade warning every run)
                    next_idx = next_idx_raw % n_time_total
                    have_next = True
                elif 0 <= next_idx_raw < n_time_total:
                    next_idx = next_idx_raw
                    have_next = True

            if have_next:
                vel = vel_cache.get(file_idx, reader, ds, mesh, mode,
                                    diffusion=diff_cfg, sample_vars=sample_vars)
                # vel_next is read with sample_vars too: the cache stores one
                # field per index, and this entry is reused as ``vel`` on the
                # next step (where its scalars ARE sampled), so it must carry
                # them now or the next record would see a scalar-less field.
                vel_next = vel_cache.get(next_idx, reader, ds, mesh, mode,
                                         diffusion=diff_cfg,
                                         sample_vars=sample_vars)
                vel_cache.evict_except({file_idx, next_idx})
                # dt_to_next in seconds between file[file_idx] → file[next_idx]
                ta = file_times[file_idx]
                tb = file_times[next_idx]
                if on_exhausted == "cycle" and direction > 0 and tb <= ta:
                    # Forward wrap (last → 0): use the trailing interval
                    last_dt = (file_times[-1] - file_times[-2]
                               if n_time_total > 1 else 1.0)
                    tb = ta + last_dt
                elif direction < 0 and tb >= ta:
                    # Backward step: dt_to_next is the gap back to the
                    # previous snapshot.  For irregular spacing this is
                    # the trailing interval (consistent with forward-cycle
                    # wrap above), not the leading one.
                    last_dt = (file_times[-1] - file_times[-2]
                               if n_time_total > 1 else 1.0)
                    tb = ta - last_dt
                dt_to_next = abs(tb - ta)
            else:
                # No next snapshot — use steady mode for this step
                vel = vel_cache.get(file_idx, reader, ds, mesh, mode,
                                    diffusion=diff_cfg, sample_vars=sample_vars)
                vel_cache.evict_except({file_idx})

        if run_record is not None:
            state = _activate_and_init(state, global_step_i, init_step, _step_start(),
                                       dt, direction, realization_id, particle_offset,
                                       place_released)

        # In-run statistics: the forcing at the step start (the step's own
        # bracket; discrete mode: the step's record)
        if stat_samples:
            stat_start = (_statistics_bracket(bracket, _stat_get) if use_tinterp
                          else _StatBracket(vel, vel, 0.0))

        if stats_only:
            # Statistics interpolate at particles from the cached snapshots.
            # The step's other consumers can skip whole-field scalar blends.
            vel = _without_scalars(vel, stats_only)
            vel_next = _without_scalars(vel_next, stats_only)
            if recon is not None:
                snaps, times, query, travel = recon
                recon = ([_without_scalars(s, stats_only) for s in snaps],
                         times, query, travel)

        # uv_interp x uv_layout backstop (both tinterp & discrete paths have
        # set `vel` by now).  Two cases reach this step-0 guard instead of
        # run_tracking's pre-writer probe: (1) readers that don't implement
        # probe_uv_layout, and (2) direct run_single_realization callers that
        # never pass through run_tracking at all (cheap: one comparison).
        if step_i == 0:
            _validate_uv_compat(getattr(vel, "uv_layout", "element"),
                                uv_interp_resolved,
                                uv_vertical_option=uv_vertical_option,
                                mesh=mesh)
        if global_step_i == 0 and realization_id == 0 and mesh.sides is not None:
            # the record is one of those just read
            text = long_step_text(mesh, _stat_get(start_time_idx % n_time_total), dt, use_tinterp)
            if text is not None:
                warnings.warn(text, UserWarning, stacklevel=2)

        # A time-interpolated step that reaches the snapshot ahead to within
        # ``_snap`` ends exactly ON it (_step_clock: the rule, shared with the
        # planned walk of the auxiliary streams)
        step_len, sim_time_end, dt_to_next = _step_clock(
            (sim_time if use_tinterp else None), (bracket if _rk_snap else None),
            dt_to_next, dt, direction, rk_snap=_rk_snap, snap=_snap,
            file_times=file_times, n_time_total=n_time_total,
            on_exhausted=on_exhausted, cycle=cyc)
        ice_crosses = False
        # The auxiliary streams: the records of this step's sample times (the
        # stage clock of the step start and step_len just fixed), held for the
        # step's samplers; the next steps' records queued on the background
        # reader after the primary's request
        stream_step_records = None
        if stream_caches:
            stream_step_records = _stream_step(
                stream_caches, _step_start(), step_len, direction, _stream_c, dt=dt,
                ahead=min(_streams_ahead, n_steps - 1 - step_i))
        # Downgrade to steady if tracking dt exceeds the bracket
        # (start-between-snapshots, end-of-range, irregular spacing; refused
        # for RK2/RK4/RK45 by _check_step_grid wherever records are reached).
        # RK stages lose their intra-step time order here — warn once.
        # (a pure-ice run in discrete mode keeps the pair: its stages read the
        # end-of-step record, and the post-step evaluation reads it too)
        if (dt_to_next is not None and step_len > dt_to_next
                and not (ice_args is not None and not use_tinterp)):
            if _downgrade_count == 0 and _is_multistage:
                warnings.warn(
                    f"step {step_i}: dt={dt:.3g}s exceeds dt_to_next="
                    f"{dt_to_next:.3g}s; RK stages fall back to steady "
                    "velocity for this step. Further occurrences in this "
                    "realization suppressed; see summary at end.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            _downgrade_count += 1
            vel_next = None
            dt_to_next = None
            recon = None  # dt exceeds the bracket → PCHIP stencil invalid too
            # a pure-ice step that crosses a record (Euler; the step grid
            # keeps RK on the records): its post-step evaluation reads the
            # bracket of the step END, not the steady start field
            ice_crosses = ice_args is not None

        # Sigma meshes integrate s = z / H and place the particle at z = s H:
        # every step gets the surface at its start and at its end from ONE
        # function of time (PCHIP where a stencil exists and PCHIP is on,
        # else the linear payload blend), so the end of a step and the start
        # of the next are bit-identical — s is continuous across steps even
        # where consecutive steps interpolate differently (a steady-fallback
        # step between PCHIP steps), and a resumed run reproduces the
        # continuous one (review of PR #102 / fix/sigma-step).
        sigma_eta_start = sigma_eta_end = None
        if _sigma3d:
            if use_tinterp:
                _pch = recon_enabled and _is_multistage
                _ea = (on_exhausted, direction, vel_cache, reader, ds, mesh,
                       mode, diff_cfg, sample_vars)
                sigma_eta_start = _eta_at_time(
                    sim_time, file_times, n_time_total, *_ea, pchip=_pch,
                    cycle=cyc, snap=_snap)
                sigma_eta_end = _eta_at_time(
                    (sim_time_end if sim_time_end is not None
                     else sim_time + dt * direction),
                    file_times, n_time_total, *_ea,
                    pchip=_pch, cycle=cyc, snap=_snap)
            else:
                # discrete mode: the step starts at this record and ends at
                # the next one
                nxt = file_idx + direction
                if on_exhausted == "cycle":
                    nxt %= n_time_total
                if 0 <= nxt < n_time_total:
                    sigma_eta_end = vel_cache.get(
                        nxt, reader, ds, mesh, mode, diffusion=diff_cfg,
                        sample_vars=sample_vars).eta

        # Moving layers: their stretch at the start is that of ``vel``; at the end it comes
        # from the function of time the next step starts with, so both are the same bits, also
        # after a resume.  No record there (the end of the data): that of the start.
        stretch_end = getattr(vel, "stretch", None)
        if stretch_end is not None:
            _end = None
            if use_tinterp:
                _end = _eta_at_time(
                    (sim_time_end if sim_time_end is not None
                     else sim_time + dt * direction),
                    file_times, n_time_total, on_exhausted, direction, vel_cache, reader, ds,
                    mesh, mode, diff_cfg, sample_vars, cycle=cyc, snap=_snap, field="stretch")
            else:
                nxt = file_idx + direction
                if on_exhausted == "cycle":
                    nxt %= n_time_total
                if 0 <= nxt < n_time_total:
                    _end = vel_cache.get(nxt, reader, ds, mesh, mode, diffusion=diff_cfg,
                                         sample_vars=sample_vars).stretch
            if _end is not None:
                stretch_end = _end

        # Diffusion args for this step (None when disabled).
        diff_args = None
        if diff_cfg.enabled:
            diff_args = DiffusionStepArgs(
                scheme=diff_cfg.scheme,
                kh_x=diff_cfg.kh_zonal,
                kh_y=diff_cfg.kh_meridional,
                seed=diff_cfg.seed,
                real_id=realization_id,
                step_i=global_step_i,
                composition=composition_resolved,
                dres_m=dres_m_resolved,
                kh_eval_position=diff_cfg.kh_eval_position,
                az_enabled=getattr(diff_cfg, "az_enabled", False),
                az_const=getattr(diff_cfg, "az_const", 0.0),
                az_requires_field=bool(getattr(diff_cfg, "var_az", None)),
                pid_offset=int(particle_offset),
                az_n_sub=az_n_sub,
                var_kh=kh_field(diff_cfg),
                kh_columns=kh_wet,
            )

        # Snapshot of pre-step status for the on_failure remap (the
        # integrator returns a NEW state via .replace, so no copy needed:
        # ``prev_status`` keeps referencing the old array).
        prev_status = state.status
        if stats is not None:
            prev_state = state              # the in-run statistics' pre-step state
        # Maximum particle age: a particle whose N steps of motion are done
        # (global step - max(release_step, 0) >= N) becomes EXPIRED here, at
        # the start of the step, before the integrator call; the integrators
        # and the beaching hook leave it where it is.  Same object when
        # nothing expires; nothing at all without the key.
        if max_age_steps is not None:
            state = expire_aged(state, global_step_i, max_age_steps,
                                include_beached=expire_beached,
                                include_settled=expire_settled)
        # no step leaves anybody on land (its end is looked at below): only the seeds are asked, in
        # the step of their release, and everybody in the first step of a call
        if coast_rule and (last_global_step_i is None
                           or (state.release_step is not None
                               and (state.release_step == global_step_i).any())):
            state, _n = _end_on_land(state, state, mesh)
            on_land[1] += _n
        # Each particle's status at the start of the step, after release
        # and expiry: the base the status resolver compares with (a
        # reference: the integrators and the beaching hook return new
        # arrays, as ``prev_status`` above relies on).
        status_after_activation = state.status
        # ... and its reason, read by the post_step and post_resolve kernels (a
        # reference, as the status: every later stage returns a new reason array)
        if (post_step is not None or resolve_step is not None or lock_step is not None
                or field_lock is not None or hold):
            reason_after_activation = state.failure_reason
        if reset_specs:
            # after the forcing check, the release and the expiry: a run that stops early
            # keeps the values of its last step
            state = state.with_extras(**reset_values(reset_specs, state.n_particles))
        # under an ice shelf there is no wind, no waves and no light
        covered = ice_base.under_ice(state, mesh, ceiling) if reads_cover else None
        # Stage 2: the passive samples of the step start (of the auxiliary
        # streams and of the run's own scalars; held over the step,
        # read by update_state, every column sub-step and post_step), then the
        # update_state kernels in module order; nothing runs without them
        step_samples = None
        update_stored = None
        if stage2_plans or primary_fields or column_fields:
            from .engine.velocity_terms import passive_mask
            step_samples = {}
        if stage2_plans:
            from .engine.streams import stream_band
            from .engine.velocity_terms import sample_passive
            _vargs = None
            if _sigma3d:
                _eta0 = (sigma_eta_start if sigma_eta_start is not None
                         else getattr(vel, "eta", None))
                _vargs = {"eta_a": _eta0, "eta_b": _eta0, "Dmin": numerics.Dmin}
            for _plan in stage2_plans:
                step_samples.update(sample_passive(
                    _plan, stream_step_records[_plan.axis.name], mesh, state,
                    _step_start(), stream_band(dt), sample_interp=sample_interp,
                    vertical_args=_vargs, covered=covered))
        if primary_fields:
            # ``vel`` is the step-start field: its records, its time weight
            from .numerics.stream_sampling import sample_primary
            step_samples.update(sample_primary(
                primary_fields, vel, mesh, state, sample_interp=sample_interp,
                Dmin=numerics.Dmin, three_d=bool(mode.Fdrift3D),
                **({"depths": {name: state.extras[name] for name in primary_depths}}
                   if primary_depths else {})))
        if column_fields:
            from .engine.velocity_terms import sample_columns
            step_samples.update(sample_columns(
                column_fields, vel, mesh, state, tables=column_tables,
                constants=module_plan.constants, sample_interp=sample_interp))
        if step_samples is not None:
            _sampled_rows = passive_mask(state.status)
            for _key, (_f, _ok) in step_samples.items():
                _tally = stage2_missing.setdefault(_key, [0, 0])
                _tally[0] += int(np.count_nonzero(_ok[_sampled_rows] == 0))
                _tally[1] += int(np.count_nonzero(_sampled_rows))
        if update_step is not None:
            state, update_stored = update_step.run(
                state, t=_step_start(), g=global_step_i, dt_abs=dt,
                time_dir=direction, samples=step_samples, real_id=realization_id,
                pid_offset=particle_offset, stretch=getattr(vel, "stretch", None),
                eta=(None if not _sigma3d else sigma_eta_start
                     if sigma_eta_start is not None else vel.eta), under_ice=covered)
        # Rotated frame: the start position, where the integrators evaluate
        # the recorded u/v — the base point for their un-rotation at record
        # time (copies: cheap, and immune to any in-place update further
        # down the step).  rk45 evaluates them at the END of the step,
        # before a diffusion kick: it reports that point in ``rk45_diag``.
        vel_base = None
        rk45_diag = None
        if getattr(mesh, "rotation_angles", None) is not None:
            if numerics.integrator == "rk45":
                rk45_diag = {}
            else:
                vel_base = (state.lon.copy(), state.lat.copy())

        # Phase timing (6.6, verbose only): everything before this point
        # is payload build / prep ("io"); kernel-internal nn/interp/move
        # phases are not separable for the fused kernels, so the
        # breakdown is at the orchestration level.
        _t_io_end = _time.perf_counter() if verbose else 0.0

        # Resume mode: a restart holds no velocity diagnostics, while the
        # uncut run carries them from its first step with a living particle
        # on (a step without one zeroes them; the record masks them and, in
        # a backward run, negates them).  A particle past NOT_RELEASED has
        # lived through a step, so the uncut run has them here: they are
        # rebuilt as zeros (u and v; w on a 3-D field), which a step with a
        # living particle replaces.
        if (run_record is not None and step_i == 0 and start_step_i > 0
                and state.u is None
                and np.any(state.status != ParticleStatus.NOT_RELEASED)):
            state = _zero_velocity_diagnostics(state, vel)

        # Step particles (the step-start state is kept only for a running
        # column step or the rules of the coast and the ice, and dropped after
        # them: a dormant run holds no extra reference to it)
        state_pre = (state if column_step is not None or coast_rule or coast_line is not None
                     or ceiling is not None else None)
        state_before = state if hold else None      # what an iceberg at a coast goes back to
        if open_edges is not None:
            state = state.replace(tried=tuple(
                x.copy() for x in (state.lon, state.lat, state.lon, state.lat)))
        _sig_kw = {}
        if sigma_eta_start is not None:
            _sig_kw["sigma_eta_start"] = sigma_eta_start
        if sigma_eta_end is not None:
            _sig_kw["sigma_eta_end"] = sigma_eta_end
        if stretch_end is not None:
            _sig_kw["stretch_end"] = stretch_end
        # SURFACED particles drift with the flow at z = 0 (_step_mobile); the
        # step function is wrapped only when the modules declare SURFACED
        if ice_args is not None:
            # the pure-ice step (numerics.ice_drift), scratch zeroed every step
            _sig_kw["ice"] = ice_args
        lock_terms = None
        if lock_step is not None:
            # the velocity lock of this step: from the real step-start pair (after
            # activation, expiry and Stage 2), on the ice stream's records of the step
            from .engine.primary_ice import ice_stream_records
            from .engine.streams import stream_band
            from .numerics.ice_drift import LockTerms
            _lk_alpha, _lk_kh = lock_step.run(
                state, status_after_activation, reason_after_activation, t=_step_start(),
                g=global_step_i, dt=dt, time_dir=direction, real_id=realization_id,
                particle_offset=particle_offset)
            _lsrc, _lplan = ice_stream
            lock_terms = LockTerms(
                alpha=_lk_alpha, kh_scale=_lk_kh,
                records=ice_stream_records(
                    stream_step_records[_lplan.axis.name], _lplan.axis.seconds, _lsrc,
                    _lplan.ice.scale, stream_band(dt)),
                all_masked=np.zeros(state.n_particles, dtype=np.uint8), hint=state.elem,
                time_dir=float(time_dir))
        elif field_lock is not None:
            # a lock of kind "field": its inputs of this step (the real step-start pair,
            # the properties after Stage 2, the ice stream's records); alpha is formed at
            # every stage, so the step-start alpha is 0 and not read
            from .engine.primary_ice import ice_stream_records
            from .engine.streams import stream_band
            from .numerics.ice_drift import LockTerms
            _lsrc, _lplan = ice_stream
            _lrecs = ice_stream_records(
                stream_step_records[_lplan.axis.name], _lplan.axis.seconds, _lsrc,
                _lplan.ice.scale, stream_band(dt))
            lock_terms = LockTerms(
                alpha=np.zeros(state.n_particles), kh_scale=None, records=_lrecs,
                all_masked=np.zeros(state.n_particles, dtype=np.uint8), hint=state.elem,
                time_dir=float(time_dir),
                field=field_lock.terms(
                    state, status_after_activation, reason_after_activation, mesh=mesh,
                    records=_lrecs, t_start=_step_start(), c=terms_setup["c"],
                    g=global_step_i, real_id=realization_id, particle_offset=particle_offset))
        columns = None
        if active_columns:
            # the run's own velocity for the means over a depth at every stage
            from .engine.velocity_terms import (ColumnSource, column_payload, column_stretch,
                                                column_table_of)
            _arrays, _alpha0, _dtn = column_payload(vel, vel_next, dt_to_next)
            columns = ColumnSource(
                mesh=mesh, layout=vel.uv_layout,
                table=column_table_of(column_tables, mesh, vel.uv_layout, _arrays[0].shape[0]),
                arrays=_arrays, alpha0=_alpha0, dt_to_next=_dtn, fields=terms_setup["columns"],
                stretch=column_stretch(vel, vel_next))
        if terms_setup is not None:
            # the velocity terms of this step: the stage clock of the step start and
            # step_len, the step's stream records, the held Stage-2 samples, the
            # properties after Stage 2, the step-start ages and the real statuses
            _sig_kw["terms"] = _step_velocity_terms(
                terms_setup, state, t_start=_step_start(), g=global_step_i, dt=dt,
                records=stream_step_records, samples=step_samples, mesh=mesh,
                sample_interp=sample_interp,
                on_family=family_log.at(global_step_i), lock=lock_terms, columns=columns,
                covered=covered, below_ice=below_ice)
        _step_call = _step_mobile if wrap_mobile else _step_direct
        state = _step_call(
            step_fn, state, vel, mesh, step_len, time_dir, layer=0, **_sig_kw,
            Dmin=numerics.Dmin, z0b_min=numerics.z0b_min,
            w_interp=numerics.w_interp,
            uv_interp=uv_interp_resolved,
            edge_leastsq_bc=edge_lsq_bc_resolved,
            vel_next=vel_next, dt_to_next=dt_to_next,
            recon=recon,
            diffusion=(None if kick_beside_ice is not None or kick_after is not None
                       else diff_args if column_hand_over is None
                       else column_hand_over(diff_args)),
            rk45_tol_m=getattr(numerics, "rk45_tol_m", 1.0),
            rk45_h_min=getattr(numerics, "rk45_h_min", None),
            **({"rk45_diag": rk45_diag} if rk45_diag is not None else {}),
        )
        if rk45_diag:
            vel_base = (rk45_diag["lon_end"], rk45_diag["lat_end"])
        # the current, the push and the kick are all in the line from the start of the step
        crossed = (None if coast_line is None
                   else coast.crossed_land(state_pre, state, mesh, **coast_line))
        met = None                      # what a step that left the mesh met first
        if open_edges is not None:
            met = coast.left_the_mesh(state_pre, state, mesh, **open_edges)
            if crossed is not None:
                met[crossed == coast.OPEN] = coast.OPEN
            if kick_after is None:
                state = state.replace(tried=None)
        held = slid = None
        if hold:
            # an iceberg that ran into a coast or an ice shelf slides along it, or stays where
            # the step began
            from .engine.column import _release_g
            state, held, slid = hold_at_coast(
                state_before, state, status_after_activation, reason_after_activation, mesh,
                shelf=shelf, first=_release_g(state) == global_step_i, seconds=step_len,
                neighbors=neighbors, crossed=crossed)
            state_before = crossed = None
        if coast_rule or crossed is not None:
            _stepped = state.status
            state, _n = _end_on_land(state_pre, state, mesh, crossed=crossed,
                                     strand=beach_enabled and mesh.sides is not None)
            # the other meshes do not tell how many of those outside came to land
            if mesh.sides is not None and not beach_enabled:
                # and those whose step led over the last land before the end of the mesh
                on_land[0] += _n + int(np.count_nonzero(
                    (met == coast.COAST) & (state.status == ParticleStatus.OUTSIDE)))
            if ice_args is not None:
                # the step left the water, as one that leaves the mesh does
                ice_args.outside[state.status != _stepped] = 1
        # the kicks after the outcome of the flow (without A_z where the rule of the ice or the
        # column step makes that one)
        if kick_after is not None and ceiling is None:
            _flown = state
            state = _step_call(
                kick_after, state, state_pre, mesh, step_len, vel, time_dir=time_dir,
                diffusion=diff_args if column_hand_over is None else column_hand_over(diff_args),
                terms=_sig_kw.get("terms"), stretch_end=stretch_end)
            if open_edges is not None:      # a uniform kick can lead over an open edge
                _left = coast.left_the_mesh(_flown, state, mesh, **open_edges)
                met = np.where(_left != coast.FREE, _left, met)
                state = state.replace(tried=None)
        if ceiling is not None:
            state, _tops, _what = ice_base.keep_below(state_pre, state, mesh, ceiling)
            _hits = [_what == ice_base.WALL, _what == ice_base.BASE]
            if kick_beside_ice is not None:
                _flown = state
                state, _tops, _refused = ice_base.refuse_kicks(
                    _flown, _step_call(kick_beside_ice, _flown, state_pre, vel, step_len,
                                       diffusion=diff_args, terms=_sig_kw.get("terms")),
                    mesh, ceiling, _tops)
                _hits[0] |= _refused
                # a kick over land ends as such a step does
                state, _n = _end_on_land(state_pre, state, mesh, crossed=coast.crossed_land(
                    _flown, state, mesh, **coast_line))
            if kick_after is not None:
                state, _tops, _refused = ice_base.refuse_kicks(
                    state, _step_call(
                        kick_after, state, state_pre, mesh, step_len, vel, time_dir=time_dir,
                        diffusion=diff_args._replace(az_enabled=False),
                        terms=_sig_kw.get("terms")),
                    mesh, ceiling, _tops)
                _hits[0] |= _refused
            for _k, _hit in enumerate(_hits):
                in_ice[1 + _k] += int(np.count_nonzero(_hit))
                ever[_k] |= _hit
            if kick_below_ice is not None:
                state = kick_below_ice(state_pre, state, mesh, step_len, diff_args, vel,
                                       time_dir=time_dir, tops=_tops)

        # The vertical column step of the physics modules: after the step
        # function, before the periodic fold; its outcomes are the
        # resolver's proposal.  None without a running column step.
        module_proposals = ()
        if column_step is not None:
            state, _proposal = column_step.step(
                state_pre, state, vel=vel, vel_next=vel_next, dt_to_next=dt_to_next,
                recon=recon, step_len=step_len, sigma_eta_start=sigma_eta_start,
                sigma_eta_end=sigma_eta_end, diff_args=diff_args, t_n=_step_start(),
                g=global_step_i, time_dir=direction, real_id=realization_id,
                particle_offset=particle_offset, stretch_end=stretch_end, tops=_tops,
                under_ice=covered,
                **({"samples": step_samples} if step_samples is not None else {}))
            module_proposals = (_proposal,)
        state_pre = None

        # Periodic fold BEFORE beaching/record: those consumers must see
        # in-window positions.  No-op (same object) when off.
        state = _apply_periodic_wrap(state, mesh, periodic_lon,
                                     periodic_lat)
        _t_step_end = _time.perf_counter() if verbose else 0.0

        # -- Beaching post-step hook (TODO 2.2) --
        # Runs after the integrator step, BEFORE sim_time advance / record.
        # Dormant unless beaching is enabled.
        if beach_enabled:
            if stretch_end is not None:
                state = _rest_in_layer(state, prev_status, mesh, vel.stretch, stretch_end)
            # the streak rides in state.extras; the hook returns a new array
            # (evaluate_beaching copies its input), stored with with_extras
            state, wet_streak = _apply_beaching_hook(
                state, prev_status, mesh, vel, beach_run_cfg,
                state.extras["wet_streak"], realization_id, global_step_i, dt,
                **({} if met is None else {"met": met}),
                **({"prev_reason": reason_after_activation} if hold else {}),
            )
            state = state.with_extras(wet_streak=wet_streak)
        ice_in = None
        # The post_step kernels of the modules: one proposal each, for the
        # particles the resolver does not ignore, at the folded position
        # (and the properties they write, put into the state before the resolver)
        if post_step is not None or resolve_step is not None:
            # a pure-ice run: the concentration, the ice speed and the coastal
            # flag at the post-hook position and the step end, with the step's
            # scratch (the pure-ice inputs of the post_step and post_resolve
            # kernels; zero with the validity 0 where the evaluation did not run)
            if ice_args is not None:
                from .engine.primary_ice import ice_inputs, post_eval
                end_fields = (vel, vel_next, dt_to_next)
                if ice_crosses:
                    # the step crossed a record: the field at the step-end
                    # time, resolved as the record sampler resolves it (the
                    # step's field when the end has no bracket)
                    end_bracket = _resolve_time_bracket(
                        sim_time + dt * direction, file_times, n_time_total,
                        on_exhausted, direction=direction, cycle=cyc, snap=_snap)
                    if end_bracket is not None:
                        end_vel = _build_vel_payload(
                            end_bracket, vel_cache, reader, ds, mesh, mode,
                            diffusion=diff_cfg, sample_vars=sample_vars,
                            direction=direction)[0]
                        end_fields = (end_vel, None, None)
                ice_in = ice_inputs(post_eval(
                    state, mesh, *end_fields, step_len, time_dir, ice_args,
                    ~np.isin(state.status, _IGNORE_PROPOSALS)), ice_args)
                # the eight pure-ice inputs always; the end flag and the thickness
                # only where a kernel reads them
                _read = set(post_step.ice_names if post_step is not None else ())
                _read |= set(resolve_step.ice_names if resolve_step is not None else ())
                ice_in = {k: v for k, v in ice_in.items() if k in _PURE_ICE_INPUTS or k in _read}
            elif ice_stream is not None:
                # the ice on a stream: its records of this step at the step end
                from .engine.primary_ice import ice_stream_records, stream_ice_inputs
                from .engine.streams import stream_band
                _src, _iplan = ice_stream
                if lock_terms is not None:
                    _recs = lock_terms.records
                else:
                    _recs = ice_stream_records(
                        stream_step_records[_iplan.axis.name], _iplan.axis.seconds, _src,
                        _iplan.ice.scale, stream_band(dt))
                # the all-masked flag of the step's lock (zeros without a lock)
                ice_in = stream_ice_inputs(
                    state, mesh, _recs, _step_start() + direction * step_len, time_dir,
                    ~np.isin(state.status, _IGNORE_PROPOSALS),
                    all_masked=None if lock_terms is None else lock_terms.all_masked)
        if post_step is not None:
            # the inputs of the step itself, only those a kernel reads
            _names = post_step.step_names
            step_inputs = {}
            for _name, _value in (("u_start", state.u), ("v_start", state.v), ("held", held),
                                  ("slid", slid)):
                if _name in _names:
                    step_inputs[_name] = (np.zeros(state.n_particles) if _value is None
                                          else _value)
            if "eta_nn" in _names and stretch_end is not None:
                # moving layers: the elevation their thickness holds, at the step end
                from .engine.column import cell_elevation
                step_inputs["eta_nn"] = cell_elevation(
                    mesh, state, ~np.isin(state.status, _IGNORE_PROPOSALS), stretch_end)
            elif "eta_nn" in _names:
                # the elevation at the step end: the bracket of the clock after the step (none
                # at the end of the records: the step's own); discrete mode the next record,
                # else the step's
                if use_tinterp:
                    _end = _resolve_time_bracket(
                        (sim_time_end if sim_time_end is not None
                         else sim_time + dt * direction),
                        file_times, n_time_total, on_exhausted, direction=direction, cycle=cyc,
                        snap=_snap)
                    _pair = _snapshot_pair(bracket if _end is None else _end, _stat_get)
                else:
                    _nxt = file_idx + direction
                    if on_exhausted == "cycle":
                        _nxt %= n_time_total
                    _rec = _stat_get(_nxt) if 0 <= _nxt < n_time_total else vel
                    _pair = (_rec, _rec, 0.0)
                step_inputs["eta_nn"] = _eta_at_nodes(
                    _pair, state.nearest_node, ~np.isin(state.status, _IGNORE_PROPOSALS))
            post_proposals, post_writes = post_step.step(
                state, status_after_activation, reason_after_activation, vel=vel,
                vel_next=vel_next, dt_to_next=dt_to_next, recon=recon, step_len=step_len,
                sigma_eta_start=sigma_eta_start, sigma_eta_end=sigma_eta_end,
                t_n=_step_start(), g=global_step_i, time_dir=direction,
                real_id=realization_id, particle_offset=particle_offset, ice=ice_in,
                stretch_end=stretch_end, tops=_tops,
                **({"samples": step_samples} if step_samples is not None else {}),
                **({"step_inputs": step_inputs} if step_inputs else {}))
            module_proposals = module_proposals + post_proposals
            if post_writes:
                state = state.with_extras(**post_writes)
        # the observers of the leg: the properties with what this step wrote, the statuses
        # before the resolver
        for _module, _monitor in leg_monitors:
            _monitor.update({**_module_arrays(_module, state), "status0": status_after_activation,
                             **(ice_in or {})})
        # Every status change after the start of the step is settled here;
        # the beaching outcome is the base, and the column step's outcomes
        # and the post_step kernels' are the proposals (none without them:
        # the same state comes back).
        state = resolve_state(state, status_after_activation, module_proposals)
        # Stage 7b: the post_resolve kernels book the step from the baseline, the
        # step-start pair and the resolved pair; their writes go into the state
        # before the clock advance, the statistics and the record
        if resolve_step is not None:
            resolve_writes = resolve_step.run(
                state, status_base, reason_base, status_after_activation,
                reason_after_activation, t_end=_step_start() + direction * step_len,
                g=global_step_i, dt=dt, time_dir=direction, real_id=realization_id,
                particle_offset=particle_offset, ice=ice_in)
            if resolve_writes:
                state = state.with_extras(**resolve_writes)
        _t_beach_end = _time.perf_counter() if verbose else 0.0

        # Advance simulation time (temporal interp path)
        if use_tinterp:
            if sim_time_end is not None:
                sim_time = sim_time_end
            else:
                sim_time += dt * direction

        # In-run statistics: the step from prev_state to the post-hook state
        if stats is not None:
            if stat_samples:
                # the forcing at the step end, resolved as the record sampling
                # resolves it: temporal mode the bracket of the advanced clock
                # (none on the last step of a stop run: the step's own);
                # discrete mode the next record, else the step's record
                if use_tinterp:
                    end_bracket = _resolve_time_bracket(
                        sim_time, file_times, n_time_total, on_exhausted,
                        direction=direction, cycle=cyc, snap=_snap)
                    stat_end = (stat_start if end_bracket is None
                                else _statistics_bracket(end_bracket, _stat_get))
                else:
                    nxt = file_idx + direction
                    if on_exhausted == "cycle":
                        nxt %= n_time_total
                    if 0 <= nxt < n_time_total:
                        snap_end = _stat_get(nxt)
                        stat_end = _StatBracket(snap_end, snap_end, 0.0)
                    else:
                        stat_end = stat_start
                stats.update(prev_state, state, global_step_i,
                             fields=_StatStepFields(stat_start, stat_end, mesh, numerics))
                stat_start = stat_end = None    # dropped after the call
            else:
                stats.update(prev_state, state, global_step_i)
            prev_state = None               # no longer than a run without statistics
            _t_stat_end = _time.perf_counter() if verbose else 0.0

        # Output check — on the GLOBAL step count, so a run resumed in
        # chunks (start_step_i > 0) records exactly the steps the
        # uninterrupted run records.  A per-call counter restarted the phase
        # at every chunk: 91-step chunks with output_freq=5 wrote a 6-step
        # gap at each boundary (review 2026-09-22, F04).  statistics.
        # trajectories: none skips the whole block (no sampling, no record).
        if (not no_records
                and (global_step_i + 1) % max(int(output_freq), 1) == 0):
            # output format 2: the same label in both modes (seconds on
            # the forcing axis at the end of the recorded step)
            time_val = t_g0 + (global_step_i + 1) * dt * direction

            # Scalar sampling at the record point (TODO 2.4).  Only run when
            # trajectory output keeps at least one sampled variable; keep
            # passing the full ``sample_vars`` into the velocity cache so
            # cached snapshots retain internal-only variables for later steps.
            sampled = None
            if output_sample_vars:
                if use_tinterp:
                    # Re-lerp scalars (and eta) to the post-step sim_time —
                    # the exact recorded timestamp.  Cache hits make this
                    # cheap.  At end-of-range the bracket may not resolve;
                    # fall back to the in-hand (start-of-step) field.
                    # direction only matters here for WHICH snapshots the
                    # cache ends up holding (vel_next is discarded): the
                    # re-lerped field value at sim_time is direction-free.
                    rec_bracket = _resolve_time_bracket(
                        sim_time, file_times, n_time_total, on_exhausted,
                        direction=direction, cycle=cyc, snap=_snap,
                    )
                    if rec_bracket is not None:
                        # keep the PCHIP stencil of this bracket — the next
                        # step's bracket — or its flanks are evicted and
                        # read again next step (the step's own stencil
                        # still misses one read at the range edges)
                        rec_stencil = (
                            _resolve_recon_stencil(rec_bracket, n_time_total)
                            if (recon_enabled and _is_multistage) else None)
                        rec_vel, _vn, _dtn, _fi = _build_vel_payload(
                            rec_bracket, vel_cache, reader, ds, mesh, mode,
                            diffusion=diff_cfg, sample_vars=sample_vars,
                            direction=direction,
                            keep_extra=(set(rec_stencil[0])
                                        if rec_stencil is not None else None),
                        )
                    else:
                        rec_vel = vel
                    if stats_only:
                        rec_vel = _without_scalars(rec_vel, stats_only)
                    sampled = _sample_record_fields(
                        state, mesh, rec_vel, sample_interp,
                        Dmin=numerics.Dmin, names=output_sample_vars)
                else:
                    # Discrete mode: the field at the record's instant is the
                    # NEXT forcing record (the end of the step; normally a
                    # cache hit, it is the next step's start field); without
                    # one (last step of a stop run) the start-of-step field.
                    rec_vel = vel
                    nxt = file_idx + direction
                    if on_exhausted == "cycle":
                        nxt %= n_time_total
                    if 0 <= nxt < n_time_total:
                        rec_vel = vel_cache.get(nxt, reader, ds, mesh, mode,
                                                diffusion=diff_cfg,
                                                sample_vars=sample_vars)
                    sampled = _sample_record_fields(
                        state, mesh, rec_vel, sample_interp,
                        Dmin=numerics.Dmin, names=output_sample_vars)

            # Drop internal-only sampled vars (e.g. the beaching dry_mask_var
            # read for the hook but not user-requested) before output.
            if sampled and output_sample_vars is not None:
                _keep = set(output_sample_vars)
                sampled = {k: v for k, v in sampled.items() if k in _keep}
                if not sampled:
                    sampled = None
            # The written module properties join the record values here, on a
            # new dict (the sampled one is left as it is): the dormant mask
            # below gives them the NaN rule of the positions, and thinning
            # subsets them with the sampled fields.
            if written:
                sampled = dict(sampled) if sampled else {}
                for spec in written:
                    sampled[spec.name] = _record_property(
                        spec, state.extras[spec.name], restart_free, update_stored)

            # Rotated-frame OUTPUT: positions and vel_u/vel_v diagnostics
            # un-rotated to geographic on a COPY (the internal state stays
            # rotated).  No-op / same object on a geographic mesh, so the
            # default path is byte-identical.  The sampled dict is left as
            # computed from the ROTATED state — scalars are frame-invariant
            # and sampling lives on the rotated mesh.
            rec_state = _geo_view_for_record(state, mesh, vel_base)
            # Delayed release: frozen particles are written as NaN positions
            # (+ vel/sampled) so the output trajectory "starts" at release; the
            # status column still records NOT_RELEASED.  Same object when none
            # are dormant (byte-identical default path).
            # Maximum particle age: the first record after the retirement
            # step keeps the final position, later records of an EXPIRED
            # particle are NaN like a dormant one's (None without the key).
            rec_state, sampled = mask_dormant_for_record(
                rec_state, sampled,
                hidden=expired_hidden(rec_state, global_step_i,
                                      max_age_steps, output_freq),
                **({"fills": record_fills} if record_fills else {}))
            # A velocity is defined only where the particle moved with it
            # through the whole step (output format 2): u and v where it was
            # in the mobile set (ALIVE or SURFACED) before and after the step,
            # w where it was ALIVE before and after.  NaN in the record of a
            # death or stranding, after it, and for a particle resuspended
            # this step; w also NaN for a SURFACED particle.
            rec_state = mask_inactive_velocity(rec_state, prev_status)
            # The integrators carry time_dir·velocity (the tracking
            # velocity); the output holds the FLOW velocity in both
            # directions (output format 2): flip it back in a backward run.
            if direction < 0 and (rec_state.u is not None
                                  or rec_state.w is not None):
                rec_state = rec_state.replace(
                    u=None if rec_state.u is None else -rec_state.u,
                    v=None if rec_state.v is None else -rec_state.v,
                    w=None if rec_state.w is None else -rec_state.w)
            if traj_sel is not None:
                # thinned selection (every_nth / sample): the selected rows, the sampled values alike
                rec_state = rec_state.subset(traj_sel)
                if sampled:
                    sampled = {k: np.asarray(v)[traj_sel] for k, v in sampled.items()}
            if writer is not None:
                if _writes_netcdf:
                    vel_cache.settle()
                writer.append(rec_state, float(time_val), sampled=sampled)
            else:
                record.append(rec_state, time_val, sampled=sampled)

        # Checkpoint — store the GLOBAL step index so that resuming
        # callers can pass ``step_i + 1`` as the next ``start_step_i``.
        # Not in a thinned file (every_nth / sample): it holds only the selected
        # particles; the standalone statistics restart holds every particle.
        if (_settle_writes and checkpoint_freq > 0
                and (global_step_i + 1) % checkpoint_freq == 0):
            # the checkpoints below write NetCDF files: no helper read beside them
            vel_cache.settle()
        if (run_record is not None and checkpoint_freq > 0
                and (global_step_i + 1) % checkpoint_freq == 0):
            # resume mode: the one standalone restart, in the order of
            # _resume_checkpoint; no writer checkpoint block
            _t_ckpt_step = _resume_checkpoint(**_ckpt_kw(
                global_step_i, file_idx if use_tinterp else ckpt_file_idx))
            if budget is not None:
                budget.note_checkpoint(_t_ckpt_step)
            resume_ckpt_step = global_step_i
        if (run_record is None and checkpoint_freq > 0 and writer is not None
                and traj_sel is None
                and (global_step_i + 1) % checkpoint_freq == 0):
            writer.write_checkpoint(
                _restart_view(state, restart_free), global_step_i,
                file_idx if use_tinterp else ckpt_file_idx,
                rotation_angles=getattr(mesh, "rotation_angles", None),
                release_step=state.release_step)
            _write_summaries(writer, state, summary_specs, traj_sel)
        # In-run statistics checkpoint (with or without a writer): generation
        # N complete, then the standalone restart naming N, then N-1 retired
        if (run_record is None and stats is not None and checkpoint_freq > 0
                and (global_step_i + 1) % checkpoint_freq == 0):
            _statistics_checkpoint(
                stats, restart_path, _restart_view(state, restart_free), global_step_i,
                file_idx if use_tinterp else ckpt_file_idx,
                rotation_angles=getattr(mesh, "rotation_angles", None),
                particle_offset=particle_offset, uv_vertical=uv_vertical_option,
                max_age_steps=max_age_steps)
            stats_paired_step = global_step_i

        if verbose:
            _t_now = _time.perf_counter()
            step_dt = _t_now - _t_step_start
            _step_times.append(step_dt)
            # Orchestration-level phase breakdown (TODO 6.6): io = payload
            # build + prep, step = the integrator kernel(s), beach = the
            # beaching hook (0 when dormant), rec = sampling + record /
            # writer append (incl. checkpoint when it fires this step).
            _ph_io = _t_io_end - _t_step_start
            _ph_step = _t_step_end - _t_io_end
            _ph_beach = _t_beach_end - _t_step_end
            _ph_rec = _t_now - (_t_stat_end if stats is not None else _t_beach_end)
            _ph_stat = (_t_stat_end - _t_beach_end) if stats is not None else 0.0
            _phase_times.append((_ph_io, _ph_step, _ph_beach, _ph_rec, _ph_stat))
            counts = count_by_status(state.status)
            # Build time label: step number + current datetime or file index
            step_label = f"{step_i + 1:4d}/{n_steps}"
            if use_tinterp and _t0_epoch is not None:
                cur_dt = _t0_epoch + np.timedelta64(int(sim_time), "s")
                time_label = str(cur_dt)[:16]  # "2018-04-25T03:00"
            elif _ds_times is not None and 0 <= file_idx < len(_ds_times):
                time_label = str(_ds_times[file_idx])[:16]
            else:
                time_label = f"file_idx={file_idx}"
            # Beaching count only when enabled (keeps the dormant line
            # byte-identical to the no-beaching path).
            beach_label = f"  beached={counts['beached']}" if beach_enabled else ""
            nr_label = (f"  not_released={counts['not_released']}"
                        if "not_released" in counts else "")
            if "expired" in counts:
                nr_label += f"  expired={counts['expired']}"
            for _name in ("surfaced", "settled", "retired"):
                if _name in counts:
                    nr_label += f"  {_name}={counts[_name]}"
            bt = f" beach={_ph_beach*1e3:.1f}" if beach_enabled else ""
            st = (f" stat={_ph_stat*1e3:.1f}"
                  if stats is not None else "")
            phase_label = (f"  (io={_ph_io*1e3:.1f} step={_ph_step*1e3:.1f}"
                           f"{bt}{st} rec={_ph_rec*1e3:.1f})")
            print(f"  step {step_label}  {time_label}  alive={counts['alive']}/{counts['total']}{beach_label}{nr_label}  {step_dt*1000:.1f}ms{phase_label}")

        # Track the last FULLY-EXECUTED step for the final checkpoint.  An early
        # break (exhausted forcing) exits BEFORE the step runs, so the formula
        # ``start_step_i + n_steps - 1`` would over-stamp the step and a resume
        # would jump past pending steps — wrong global step for delayed-release
        # activation, the diffusion RNG, and wet_streak.
        last_global_step_i = global_step_i
        last_file_idx = file_idx if use_tinterp else ckpt_file_idx
        if global_step_i == 0:
            _warn_nothing_moves(init_state, state,
                                _statuses_that_return(modules, resuspends=expire_beached))

        # Step-boundary stop checks: never after the last step of the call
        # (it completes the run).  SIGTERM stops immediately; stop_every stops
        # at the first global step g > start_step_i with g % stop_every == 0;
        # the wall budget stays an emergency guard with its unchanged 1-step margin.
        if budget is not None:
            budget.note_step(_time.perf_counter() - _t_budget0 - _t_ckpt_step)
        if step_i < n_steps - 1:
            _sigterm_now = (
                (budget is not None and budget.stop_requested)
                or (stop_flag is not None and stop_flag.stop_requested)
            )
            if _sigterm_now:
                if budget is not None:
                    budget.should_stop(global_step_i)
                    budget.request_stop()
                stopped_by_budget = True
                stop_cause = "sigterm"
                break
            if (stop_every is not None
                    and global_step_i > start_step_i
                    and global_step_i % stop_every == 0):
                # If forcing is already exhausted for the next step under
                # on_exhausted == "stop", let the next iteration exit naturally
                # (complete, exit 0) instead of asking for an empty extra leg.
                _next_exhausted = False
                if on_exhausted == "stop":
                    if use_tinterp:
                        _next_exhausted = (
                            _resolve_time_bracket(
                                sim_time, file_times, n_time_total, on_exhausted,
                                direction=direction, cycle=cyc, snap=_snap,
                            ) is None
                        )
                    else:
                        _next_idx = start_time_idx + (step_i + 1) * direction
                        _next_exhausted = (_next_idx < 0 or _next_idx >= n_time_total)
                if not _next_exhausted:
                    if budget is not None:
                        budget.request_stop()
                    stopped_by_budget = True
                    stop_cause = "stop_every"
                    break
            if budget is not None and budget.should_stop(global_step_i):
                budget.request_stop()
                stopped_by_budget = True
                stop_cause = "budget"
                break

    # the helper's record read still in flight (prefetch_background) ends here
    vel_cache.close()
    for _sc in stream_caches:
        _sc.close()
    # the integrator families of this leg's steps with velocity terms
    if family_log.summary() is not None:
        print(family_log.summary())
    # the Stage-2 samples of this leg: per field, the sampled particle steps
    # without a value (ok = 0)
    if stage2_missing:
        _names = {m.module_id: m.name for m in modules.modules}
        for (_stream, _mid, _role), (_miss, _total) in stage2_missing.items():
            print(f"  {'Stage-2 samples:':<19}{_stream}.{_role} "
                  f"({_names.get(int(_mid), _mid)}): {_miss} of {_total} "
                  "particle steps without a value")
    if terms_setup is not None:
        for _line in _stream_stop_lines(terms_setup["stops"], aux_streams, state.status):
            print(_line)
    # the leg's line of each module with a leg_summary method, from the live
    # arrays of its properties (every particle, whatever the records keep)
    if modules is not None:
        for _m in modules.modules:
            _leg_summary = getattr(_m.module, "leg_summary", None)
            if _leg_summary is None:
                continue
            _text = _leg_summary(_module_arrays(_m, state))
            if _text is not None:
                print(_text)
        for _m, _monitor in leg_monitors:
            _text = _monitor.summary()
            if _text is not None:
                print(_text)
    # where the particles are at the end of this call.  With velocities on the
    # cell sides no flow crosses a coast: outside is the open edge there, but for
    # the particles that _end_on_land ended
    _done = int(start_step_i) if last_global_step_i is None else last_global_step_i + 1
    _planned = int(start_step_i) + int(n_steps)
    _forcing_end = forcing_end_text(ds, file_times, direction) if forcing_used_up else None
    for _line in _end_lines(
            state, _done, _planned, coast=not beach_enabled and mesh.sides is None,
            on_land=on_land, forcing_end=_forcing_end,
            # _end_on_land has ended those on land; a module that moves particles in the vertical
            # has brought those below the floor back
            at_rest=(seedcheck.count_at_rest(mesh, state, three_d=bool(mode.Fdrift3D),
                                             stretch=stretch_end)
                     if mesh.sides is not None else 0)):
        print(_line)
    if ceiling is not None and any(in_ice):
        print(_ice_shelf_end_line(*in_ice, *ever.sum(axis=1), part=start_step_i > 0))
    if not no_records and _done < _rec_every:
        _due = f"the first record is due after step {_rec_every} (numerics.output_freq)"
        if forcing_used_up:
            warnings.warn(
                f"the run wrote no record: {_forcing_end}, after {_done} of {_planned} steps, and "
                f"{_due}; start where more of the forcing lies ahead, or set time.on_exhausted: "
                "cycle, which repeats the records (a single one is a steady flow)",
                RuntimeWarning, stacklevel=2)
        elif writer is not None and _done == _planned:
            warnings.warn(f"the run wrote no record: it has {_planned} steps, and {_due}",
                          RuntimeWarning, stacklevel=2)

    # Time-aware downgrade summary
    if _downgrade_count > 0 and verbose and _is_multistage:
        print(f"  [time-aware] {_downgrade_count}/{n_steps} step(s) "
              f"fell back to steady RK (dt > dt_to_next)")

    # Timing summary
    if verbose and _step_times:
        arr = np.array(_step_times) * 1000  # ms
        n = len(arr)
        q1 = arr[:n // 4].mean() if n >= 4 else arr[0]
        q4 = arr[-n // 4:].mean() if n >= 4 else arr[-1]
        print(f"\n  Timing: mean={arr.mean():.1f}ms  min={arr.min():.1f}ms  max={arr.max():.1f}ms  "
              f"first25%={q1:.1f}ms  last25%={q4:.1f}ms  total={arr.sum() / 1000:.1f}s")
        if _phase_times:
            ph = np.array(_phase_times) * 1000
            st = f"  stat={ph[:, 4].mean():.1f}" if stats is not None else ""
            print(f"  Phases (mean ms): io={ph[:, 0].mean():.1f}  "
                  f"step={ph[:, 1].mean():.1f}  beach={ph[:, 2].mean():.1f}{st}  "
                  f"rec={ph[:, 3].mean():.1f}")

    # Final checkpoint — stamped with the LAST FULLY-EXECUTED step (not the
    # nominal end), so a resume after an early break (exhausted forcing) picks
    # up at the right global step.  Skipped if no step ran, and in a thinned
    # file (every_nth / sample).
    if run_record is not None:
        _resume_end(record=record, stats=stats, budget=budget,
                    restart_path=restart_path, ckpt_kw=_ckpt_kw,
                    last_global_step_i=last_global_step_i, last_file_idx=last_file_idx,
                    resume_ckpt_step=resume_ckpt_step, stopped_by_budget=stopped_by_budget,
                    start_step_i=start_step_i, n_steps=n_steps,
                    stop_every=stop_every, stop_cause=stop_cause)
        return record

    if (writer is not None and checkpoint_freq > 0 and traj_sel is None
            and last_global_step_i is not None):
        writer.write_checkpoint(
            _restart_view(state, restart_free), last_global_step_i, last_file_idx,
            rotation_angles=getattr(mesh, "rotation_angles", None),
            release_step=state.release_step)
    # the per-trajectory properties at the end of a loop that ended without an
    # exception, whatever checkpoint_freq and the trajectory selection are
    _write_summaries(writer, state, summary_specs, traj_sel)

    # In-run statistics: the final generation of the store, after a loop that
    # ended normally — also without checkpoints and when no step ran (an
    # exception leaves the loop without one: a killed run has no final
    # generation).  With checkpoints the last executed step is published with
    # its restart, unless its checkpoint did so already; no step: an empty
    # generation and no restart.
    if stats is not None:
        if checkpoint_freq > 0 and last_global_step_i is not None:
            if stats_paired_step != last_global_step_i:
                _statistics_checkpoint(
                    stats, restart_path, _restart_view(state, restart_free),
                    last_global_step_i, last_file_idx,
                    rotation_angles=getattr(mesh, "rotation_angles", None),
                    particle_offset=particle_offset, uv_vertical=uv_vertical_option,
                    max_age_steps=max_age_steps)
        else:
            stats.commit(last_global_step_i)
            for line in stats.generation_lines():
                print(line)
            stats.retire_previous()

    return record


def _restart_view(state, restart_free):
    """``state`` without the ``restart=False`` properties ``restart_free`` (names): what
    every checkpoint and restart of the run is given (the same object without them)."""
    if not restart_free or not any(k in restart_free for k in state.extras):
        return state
    return state.replace(extras=Extras({k: v for k, v in state.extras.items()
                                        if k not in restart_free}))


def _record_property(spec, values, restart_free, stored):
    """The record value of the written property ``spec``: a float property as float64, an
    integer one in its own dtype (a copy); a ``restart=False`` property (``restart_free``)
    holds its fill (NaN for a float) where Stage 2 did not store it in this step (``stored``:
    the update step's flags, None when no update ran)."""
    dt = np.dtype(spec.dtype)
    integer = dt.name in NC_FILL
    out = np.array(values, dtype=dt, copy=True) if integer else np.asarray(values,
                                                                           dtype=np.float64)
    if spec.name in restart_free:
        flag = None if stored is None else stored.get(spec.name)
        fill = NC_FILL[dt.name] if integer else np.nan
        if flag is None:
            out = np.full(out.shape, fill, dtype=out.dtype)
        else:
            out = np.where(np.asarray(flag) != 0, out, fill).astype(out.dtype, copy=False)
    return out


def _start_extras(init_state, properties, start_wet_streak, *, beach_enabled, resumed,
                  seed_weights: Optional[np.ndarray] = None,
                  particle_offset: int = 0,
                  property_owners: Optional[Mapping[str, str]] = None) -> Dict[str, np.ndarray]:
    """The ``state.extras`` a call starts with (fresh arrays; the caller's
    state is not changed).

    Module properties: ``check_property_specs(properties)`` (a spec named
    ``wet_streak`` is refused there), then ``build_extras`` from
    ``init_state.extras`` without ``wet_streak`` (an undeclared key is
    refused; in a resumed call a declared property missing from the state
    too).  A property with ``initial_from="seed_weight"`` that the state does
    not carry starts at ``seed_weights`` when given.  A value of an ``int64``
    property beyond ``2**53`` (from the caller or a restart) is refused, naming
    the smallest such particle (``particle_offset`` + its index) and the module
    that declares the property (``property_owners``: property -> module, ``?``
    without it): a kernel reads the property as float64.  The core property
    ``wet_streak``, exactly when beaching is on: ``start_wet_streak``, else
    ``init_state.extras["wet_streak"]``, else zeros, as int32; with beaching
    off a given streak is dropped (1.3.0 writes no ``restart_wet_streak``
    then).
    """
    specs = check_property_specs(properties)
    given = {k: v for k, v in init_state.extras.items() if k != WET_STREAK.name}
    initial_values = (None if seed_weights is None else
                      {p.name: seed_weights for p in specs if p.initial_from is not None})
    extras = build_extras(specs, init_state.n_particles, given=given, resumed=resumed,
                          initial_values=initial_values)
    for spec in specs:
        if spec.dtype != "int64" or spec.name not in given:
            continue
        values = extras[spec.name]
        # two comparisons: the magnitude of the most negative int64 overflows
        beyond = np.flatnonzero((values > INT64_EXACT) | (values < -INT64_EXACT))
        if beyond.size:
            slot = int(beyond[0])
            raise ValueError(
                f"init_state.extras[{spec.name!r}]: particle {int(particle_offset) + slot} holds "
                f"{int(values[slot])}, beyond 2**53 for the int64 property of the module "
                f"{(property_owners or {}).get(spec.name, '?')}; valid: |value| <= 2**53")
    if beach_enabled:
        if start_wet_streak is not None:
            src = start_wet_streak
        else:
            src = init_state.extras.get(WET_STREAK.name)
        extras[WET_STREAK.name] = (
            np.asarray(src, dtype=np.int32).copy() if src is not None
            else np.zeros(init_state.n_particles, dtype=np.int32))
    return extras


@functools.wraps(_run_single_realization)
def run_single_realization(*args, **kwargs) -> TrajectoryRecord:
    # Join the reader before the caller can close a writer or dataset.
    with ExitStack() as resources:
        return _run_single_realization(*args, _resources=resources, **kwargs)


def _statuses_that_return(modules, *, resuspends: bool) -> Tuple[int, ...]:
    """The immobile statuses a particle of the run may leave again: ``BEACHED`` with
    resuspension (``resuspends``), and ``BEACHED`` and ``SETTLED`` where a module proposes a
    status that moves (landfast ice that breaks up; from which status the kernel takes the
    particle is not declared).  ``SURFACED``, the particles in drifting ice among them, moves
    by itself; ``OUTSIDE``, ``EXPIRED`` and ``RETIRED`` are final."""
    for m in getattr(modules, "modules", ()):
        if any(status in MOBILE_STATUSES for status, _reason in m.optional.get("proposals", ())):
            return IMMOBILE_STATUSES
    return (int(ParticleStatus.BEACHED),) if resuspends else ()


def _warn_nothing_moves(before, after, returning: Tuple[int, ...] = ()) -> None:
    """Warn when the first step of a run left none of its particles moving and none waits
    for its release or can move again (``before``: the initial state, ``after``: the state
    after the step, ``returning``: :func:`_statuses_that_return`)."""
    waiting = MOBILE_STATUSES + (int(ParticleStatus.NOT_RELEASED),)
    if (np.any(in_set(before.status, waiting))
            and not np.any(in_set(after.status, waiting + tuple(returning)))):
        warnings.warn(
            "no particle is left moving after the first step "
            f"({describe_statuses(after.status, after.failure_reason)}); check the release "
            "positions, the depths and the start date", RuntimeWarning, stacklevel=2)


def _end_lines(state, done: int, planned: int, *, coast: bool,
               on_land: Sequence[int] = (0, 0), forcing_end: Optional[str] = None,
               at_rest: int = 0) -> List[str]:
    """The lines that say where the particles are at the end of a call: how many in each
    status, with the reason where the run tracks it; and, when particles left the mesh in a
    run where the coast cannot be told from an open boundary (``coast``), what ``outside``
    holds; ``on_land``: the counts of :func:`_end_on_land` over the call, named when there
    are any; ``at_rest``: the ``ALIVE`` particles of :func:`kelp.seedcheck.count_at_rest`,
    likewise; ``forcing_end``: :func:`kelp.readers.forcing_end_text` when the run stopped
    because the records are used up."""
    line = f"  {'Particles at end:':<19}{describe_statuses(state.status, state.failure_reason)}"
    if done < planned:
        line += f" (after step {done} of {planned})"
    lines = [line]
    left = np.asarray(state.status) == ParticleStatus.OUTSIDE
    if state.release_lon is not None:       # not the seeds that lay outside the mesh
        left &= (state.lon != state.release_lon) | (state.lat != state.release_lat)
    if coast and left.any():
        lines.append("    outside also holds the particles that reached the coast; "
                     "numerics.beaching (enabled: true) tells the two apart by its criteria: "
                     "coastal_element and on_failure strand at every edge of the mesh, depth in "
                     "shallow water")
    said = [f"{n} {what}" for n, what in zip(on_land, (
        "left the water at the coast in this call (pushed onto or across land)",
        "started in a land cell of the mesh")) if n]
    if said:
        lines.append("    outside: " + ", ".join(said))
    if at_rest:
        lines.append(f"    alive: {at_rest} are below the floor of their cell, "
                     "where the velocity is zero")
    if forcing_end:
        lines.append(f"  {'Ended early:':<19}{forcing_end}; {done} of {planned} steps made "
                     "(time.on_exhausted: stop; cycle repeats the records)")
    return lines


def _ice_shelf_end_line(seeds: int, held: int, based: int, n_held: int, n_based: int, *,
                        part: bool) -> str:
    """What :mod:`kelp.engine.ceiling` did in a call, of which at least one count is not 0: the
    seeds put on the base of the ice, the steps (and the particles) that ended at its face and
    on its base; ``part``: the call goes on from a restart."""
    said = []
    if seeds:
        said.append(f"{seeds} seeds inside the ice were put on its base")
    came = []
    if held:
        came.append(f"{n_held} particles stopped at its face ({held} steps)")
    if based:
        came.append(f"{n_based} {'' if held else 'particles '}came onto its base ({based} steps)")
    if came:
        said.append(", ".join(came))
    return f"    ice shelf: {'; '.join(said)}" + (" in this call" if part else "")


def _write_summaries(writer, state, specs, traj_sel) -> None:
    """Write the per-trajectory properties ``specs`` (scope ``"trajectory"``)
    of ``state`` to ``writer``: ``state.extras[name]``, the rows ``traj_sel``
    of a thinned file (``None``: every particle).  No-op without a writer or
    without such specs."""
    if writer is None or not specs:
        return
    values = {}
    for spec in specs:
        arr = np.asarray(state.extras[spec.name])
        values[spec.name] = arr if traj_sel is None else arr[traj_sel]
    writer.write_summaries(values)


def _statistics_checkpoint(stats, restart_path, state, step_i, file_idx, *,
                           rotation_angles, particle_offset, uv_vertical,
                           max_age_steps=None):
    """One statistics checkpoint: ``stats.commit(step_i)`` (generation N
    complete), the standalone restart naming N at ``restart_path`` (temporary
    file + ``os.replace``), then ``stats.retire_previous()`` (N-1 removed only
    now).  ``file_idx`` is the index the writer's checkpoint at the same site
    stores; ``max_age_steps`` goes to the restart file (attribute
    ``restart_max_age_steps``, none without the key).  The beaching streak
    and the module properties come from ``state.extras``."""
    from .writers import write_restart_file
    payload = stats.commit(step_i)
    for line in stats.generation_lines():
        print(line)
    write_restart_file(restart_path, state, step_i, file_idx,
                       rotation_angles=rotation_angles, release_step=state.release_step,
                       particle_offset=particle_offset, uv_vertical=uv_vertical,
                       statistics=payload, max_age_steps=max_age_steps)
    stats.retire_previous()


def _resume_checkpoint(*, writer, stats, restart_path, state, step_i, file_idx,
                       rotation_angles, particle_offset, uv_vertical, max_age_steps,
                       run_record, n_records, sim_time, t_g0, summary_specs=(),
                       traj_sel=None) -> float:
    """One checkpoint of a run in resume mode, in this order:

    0. the per-trajectory properties ``summary_specs`` of ``state`` written
       to the store (:func:`_write_summaries`, the rows ``traj_sel``);
    1. ``writer.flush()``: every record through ``step_i`` is in the store;
    2. ``stats.commit(step_i)``: the statistics generation complete;
    3. ``write_restart_file(restart_path, ...)`` with the statistics payload
       and the resume attributes (``run_record``, ``n_records``,
       ``sim_time``, ``t_g0``): a temporary sibling, fsynced, renamed into
       place, the commit point of the checkpoint;
    4. ``stats.retire_previous()`` (never the base generation of a continued
       set).

    ``step_i = -1`` is the checkpoint of a fresh call in which no step ran
    (the statistics commit covers no step).  ``writer`` and ``stats`` may be
    ``None``.  The beaching streak and the module properties come from
    ``state.extras``.  Returns the seconds it took.
    """
    from .writers import write_restart_file
    t0 = _time.perf_counter()
    if writer is not None:
        _write_summaries(writer, state, summary_specs, traj_sel)
        writer.flush()
    payload = None
    if stats is not None:
        payload = stats.commit(int(step_i) if step_i >= 0 else None)
        for line in stats.generation_lines():
            print(line)
    write_restart_file(restart_path, state, int(step_i), int(file_idx),
                       rotation_angles=rotation_angles, release_step=state.release_step,
                       particle_offset=particle_offset, uv_vertical=uv_vertical,
                       statistics=payload, max_age_steps=max_age_steps,
                       run_record=run_record, n_records=int(n_records),
                       sim_time=sim_time, t_g0=t_g0)
    if stats is not None:
        stats.retire_previous()
    return _time.perf_counter() - t0


def _resume_end(*, record, stats, budget, restart_path, ckpt_kw, last_global_step_i,
                last_file_idx, resume_ckpt_step, stopped_by_budget, start_step_i,
                n_steps, stop_every=None, stop_cause=None) -> None:
    """The end of a call in resume mode.

    The checkpoint of the last executed step, unless the periodic one wrote
    it (a fresh call in which no step ran: the checkpoint of step -1; a
    resumed call in which no step ran keeps the restart it started from),
    then the base generation of a continued statistics set removed (the
    restart names a later one).  A budget or ``stop_every`` stop prints its
    line and sets ``record.stopped_by_budget``; any other end marks the
    restart complete, last, so a kill before the mark leaves a checkpoint
    the next call marks.
    """
    from . import writers as _writers
    if last_global_step_i is not None:
        if resume_ckpt_step != last_global_step_i:
            secs = _resume_checkpoint(**ckpt_kw(last_global_step_i, last_file_idx))
            if budget is not None:
                budget.note_checkpoint(secs)
    elif int(start_step_i) == 0:
        _resume_checkpoint(**ckpt_kw(-1, last_file_idx))
    if stats is not None:
        stats.retire_base()
    if stopped_by_budget:
        c = int(last_global_step_i)
        k = c + 1 - int(start_step_i)
        total = int(start_step_i) + int(n_steps)
        if stop_cause == "stop_every":
            line = (f"resume: stop-every {stop_every} reached after global step {c} "
                    f"(steps done {c + 1} of {total}, {k} this job); checkpoint "
                    f"{restart_path}; run again to continue (exit 75)")
        elif stop_cause == "sigterm" and budget is None:
            line = (f"resume: SIGTERM received after global step {c} "
                    f"(steps done {c + 1} of {total}, {k} this job); checkpoint "
                    f"{restart_path}; run again to continue (exit 75)")
            if stop_every is not None and c % stop_every != 0:
                next_mult = ((c + 1) // stop_every + 1) * stop_every
                line += (f"; warning: leg ended off the stop-every {stop_every} grid "
                         f"(shards of this run may be out of step until global step "
                         f"{next_mult}, where the next job realigns)")
        else:
            line = (f"resume: wall budget reached after global step {c} (steps done {c + 1} "
                    f"of {total}, {k} this job); checkpoint "
                    f"{restart_path}; run again to continue (exit 75)")
            if k < 10:
                line += (f"; warning: {k} step(s) in this job, the wall budget is too small "
                         "for this run")
            if stop_every is not None and c % stop_every != 0:
                next_mult = ((c + 1) // stop_every + 1) * stop_every
                line += (f"; warning: leg ended off the stop-every {stop_every} grid "
                         f"(shards of this run may be out of step until global step "
                         f"{next_mult}, where the next job realigns)")
        print(line)
        record.stopped_by_budget = True
    else:
        _writers.mark_restart_complete(restart_path)


def _wrap_sim_time(sim_time, file_times, n_time_total, on_exhausted, cycle):
    """``sim_time`` on the record axis: under ``cycle`` folded into one pass
    (:func:`_cycle_period`), else unchanged.  The fold
    :func:`_resolve_time_bracket` uses."""
    if on_exhausted != "cycle":
        return sim_time
    t_start = file_times[0]
    return t_start + ((sim_time - t_start)
                      % _cycle_period(file_times, n_time_total, cycle))


def _step_end_on_record(sim_time, pos, dt_to_next, direction, file_times,
                        n_time_total, on_exhausted, cycle):
    """The clock after a step that ends ON the record ahead: ``pos`` is the
    step's start in the bracket's frame (a query just below a record was
    moved onto it), ``pos + direction * dt_to_next`` the record.  Under
    ``cycle`` the bracket can sit a period away from the folded clock (the
    seam interval at the top of the pass when a backward step starts on
    record 0; record 0 of the next pass for a clock just below the period
    end), so the start offset is taken modulo the period."""
    delta = pos - _wrap_sim_time(sim_time, file_times, n_time_total,
                                 on_exhausted, cycle)
    if on_exhausted == "cycle":
        period = _cycle_period(file_times, n_time_total, cycle)
        delta -= period * np.round(delta / period)
    return sim_time + delta + dt_to_next * direction


def _resolve_time_bracket(
    sim_time: float,
    file_times: np.ndarray,
    n_time_total: int,
    on_exhausted: str,
    direction: int = 1,
    *,
    cycle: Optional[Tuple[float, float]],
    snap: float = 0.0,
):
    """Resolve (idx_a, idx_b, ta, tb, wrapped_time) for sim_time.

    Returns None if sim_time is out of range in stop mode.
    Pure index math — no I/O, no caching, no field allocation.

    ``cycle`` (keyword, required) is read only for ``on_exhausted ==
    "cycle"``: None keeps the legacy rule — the forcing repeats after the
    span of the records plus the trailing interval, and the bracket from
    the last record to the first record of the next pass is the trailing
    interval long; a ``(period, seam)`` tuple of
    :func:`~kelp.readers.exact_cycle` (records that are means over windows
    of unequal length) wraps with ``period`` (the sum of the windows) and
    makes that bracket ``seam`` long.

    ``direction`` only matters when ``sim_time`` sits exactly ON a snapshot:
    a forward step moves into ``[t_k, t_{k+1}]`` (today's behaviour, the
    default), a backward step moves into ``[t_{k-1}, t_k]`` — so for
    ``direction < 0`` the bracket shifts down one interval and the position
    lands on its TOP (alpha = 1, the field at the snapshot either way).
    At the last snapshot in stop mode this un-collapses the bracket that a
    forward query degenerates to; at the first snapshot it degenerates
    instead (nothing earlier), mirroring forward behaviour at the end.
    Strictly inside a bracket the tuple is direction-independent (the
    direction-dependent ``vel_next``/``dt_to_next`` live in
    ``_build_vel_payload``).

    ``snap`` (seconds, default 0) widens "exactly on a snapshot" to the
    roundoff of the run clock: a query at most ``snap`` before the next
    snapshot along the motion counts as on it — forward it starts the
    interval above that snapshot, backward the band of the downward shift
    is ``max(1e-6, snap)``.  The run loop passes ``_snapshot_band(dt)``: a
    dt that is not a whole number of seconds, or a decoded stamp, leaves a
    step's start off the snapshot by roundoff.
    """
    sim_time_wrapped = _wrap_sim_time(sim_time, file_times, n_time_total,
                                      on_exhausted, cycle)
    if on_exhausted != "cycle":
        if off_the_records(sim_time_wrapped, file_times):
            return None

    idx_b = int(np.searchsorted(file_times, sim_time_wrapped, side="right"))
    idx_a = idx_b - 1

    if on_exhausted == "cycle":
        idx_a_mod = idx_a % n_time_total
        idx_b_mod = idx_b % n_time_total
    else:
        idx_a_mod = max(0, min(idx_a, n_time_total - 1))
        idx_b_mod = max(0, min(idx_b, n_time_total - 1))

    ta = file_times[idx_a_mod]
    tb = file_times[idx_b_mod]
    if on_exhausted == "cycle" and tb <= ta:
        if cycle is not None:
            # the seam: from the last record to the first of the next pass
            tb = ta + cycle[1]
        else:
            last_dt = (file_times[-1] - file_times[-2]
                       if n_time_total > 1 else 1.0)
            tb = ta + last_dt

    # Forward on-snapshot shift: a query within ``snap`` below the next
    # snapshot resolves as the query exactly on it does — the interval that
    # starts there, the position at its bottom (alpha = 0).
    if (direction > 0 and snap > 0.0 and idx_a_mod != idx_b_mod
            and tb - sim_time_wrapped <= snap):
        s = idx_b_mod
        if on_exhausted == "cycle":
            s_next = (s + 1) % n_time_total
        else:
            s_next = min(s + 1, n_time_total - 1)
        ta_new = file_times[s]
        tb_new = file_times[s_next]
        if on_exhausted == "cycle" and tb_new <= ta_new:
            if cycle is not None:
                tb_new = ta_new + cycle[1]
            else:
                last_dt = (file_times[-1] - file_times[-2]
                           if n_time_total > 1 else 1.0)
                tb_new = ta_new + last_dt
        return s, s_next, ta_new, tb_new, ta_new

    # Backward on-snapshot shift (tolerance matches the range check above,
    # or ``snap`` when wider).
    # Covers both shapes the forward resolution produces at a snapshot:
    # ta == sim_time (mid-range / clamped top in stop mode, alpha = 0) and
    # the fully collapsed stop-mode top (idx_a == idx_b == n-1).
    if direction < 0 and sim_time_wrapped <= ta + max(1e-6, snap):
        idx_b_new = idx_a_mod
        if on_exhausted == "cycle":
            idx_a_new = (idx_a_mod - 1) % n_time_total
        else:
            idx_a_new = idx_a_mod - 1
        if idx_a_new < 0 or idx_a_new == idx_b_new:
            # Nothing before the first snapshot (stop) / single-snapshot
            # cycle: degenerate bracket → steady fallback in the payload.
            return idx_b_new, idx_b_new, ta, ta, sim_time_wrapped
        ta_new = file_times[idx_a_new]
        tb_new = file_times[idx_b_new]
        if tb_new <= ta_new:
            # Cycle wrap (standing on file_times[0]): the bracket is the
            # trailing interval (the seam for an exact cycle), the position
            # its top end — express the wrapped time in that bracket's
            # coordinate so alpha = 1.
            if on_exhausted == "cycle" and cycle is not None:
                tb_new = ta_new + cycle[1]
            else:
                last_dt = (file_times[-1] - file_times[-2]
                           if n_time_total > 1 else 1.0)
                tb_new = ta_new + last_dt
        return idx_a_new, idx_b_new, ta_new, tb_new, tb_new

    return idx_a_mod, idx_b_mod, ta, tb, sim_time_wrapped


def _resolve_recon_stencil(bracket, n_time_total: int):
    """4-snapshot PCHIP stencil from a 2-snapshot bracket, or None at edges.

    Given a bracket ``(idx_a, idx_b, ta, tb, q)`` whose central interval
    ``[ta, tb]`` brackets the query ``q``, return
    ``((idx_a-1, idx_a, idx_b, idx_b+1), q)`` when all four indices are valid,
    strictly consecutive (no cycle wrap), and interior to the file range —
    i.e. ``file_times`` is monotone increasing across the stencil and
    ``ta <= q <= tb`` is the central interval (``times[1] <= q <= times[2]`` in
    :func:`reconstruct_pchip` terms).  Returns ``None`` (→ linear fallback) at
    the first/last interval of the range, on an exact snapshot (degenerate
    bracket), or across a cycle seam.
    """
    idx_a, idx_b, _ta, _tb, q = bracket
    if idx_b != idx_a + 1:          # degenerate snapshot or cycle-wrapped seam
        return None
    i0, i3 = idx_a - 1, idx_b + 1
    if i0 < 0 or i3 >= n_time_total:  # not enough snapshots on one side
        return None
    return (i0, idx_a, idx_b, i3), q


def _eta_at_time(t, file_times, n_time_total, on_exhausted, direction,
                 vel_cache, reader, ds, mesh, mode, diffusion, sample_vars,
                 pchip=False, *, cycle, snap=0.0, field="eta"):
    """Surface elevation (or the array ``field`` of the records: ``stretch`` of
    moving layers) at time ``t`` as a step starting there would see it
    — the PCHIP stage at c = 0 where ``pchip`` and a 4-snapshot stencil
    exist (bit-identical to ``reconstruct_pchip``), else the linear payload
    blend (``_build_vel_payload``) — or None outside the data.  ``cycle``
    and ``snap`` are the run's cycle rule and snapshot band, as for
    :func:`_resolve_time_bracket`."""
    bracket = _resolve_time_bracket(t, file_times, n_time_total, on_exhausted,
                                    direction=direction, cycle=cycle,
                                    snap=snap)
    if bracket is None:
        return None
    idx_a, idx_b, ta, tb, tw = bracket

    def get(i):
        return getattr(vel_cache.get(i, reader, ds, mesh, mode, diffusion=diffusion,
                                     sample_vars=sample_vars), field)
    interval = tb - ta
    alpha = (tw - ta) / interval if interval > 0 else 0.0
    if idx_a == idx_b or abs(alpha) < 1e-12:
        # on a snapshot: the snapshot itself (PCHIP at s = 0 and the linear
        # blend both return it exactly) — without loading the next one early
        return get(idx_a)
    if abs(alpha - 1.0) < 1e-12:
        return get(idx_b)
    if pchip:
        stencil = _resolve_recon_stencil(bracket, n_time_total)
        if stencil is not None:
            from .numerics.temporal_reconstruct import _pchip_blend4
            idxs4, q = stencil
            e = [get(i) for i in idxs4]
            t4 = [float(file_times[i]) for i in idxs4]
            return _pchip_blend4(e[0], e[1], e[2], e[3], *t4, q)
    ea = get(idx_a)
    eb = get(idx_b)
    from .core.io import _blend
    return _blend(ea, eb, alpha)


def _snapshot_pair(bracket, get):
    """``(snap_a, snap_b, alpha)`` at the instant of ``bracket``.

    ``bracket`` is a tuple of :func:`_resolve_time_bracket`; ``get(i)``
    returns the run's raw snapshot of record ``i`` (the velocity cache).
    ``alpha`` is the weight :func:`_build_vel_payload` computes, and it is
    tested before anything is read, so only the snapshots the instant uses
    are loaded (the rule of :func:`_eta_at_time`): on a record (``alpha``
    within 1e-12 of 0 or 1, or a degenerate bracket) that record alone, as
    ``(s, s, 0.0)``; else both, with ``alpha``.  The instant at the
    end of a run's last step on a record therefore never reads the record
    beyond it.
    """
    idx_a, idx_b, ta, tb, tw = bracket
    interval = tb - ta
    alpha = (tw - ta) / interval if interval > 0 else 0.0
    if idx_a == idx_b or abs(alpha) < 1e-12:
        snap = get(idx_a)
        return snap, snap, 0.0
    if abs(alpha - 1.0) < 1e-12:
        snap = get(idx_b)
        return snap, snap, 0.0
    return get(idx_a), get(idx_b), float(alpha)


def _statistics_bracket(bracket, get):
    """The forcing of the in-run statistics at the instant of ``bracket``:
    :func:`_snapshot_pair` as a ``kelp.statistics.base.Bracket``."""
    from .statistics.base import Bracket
    return Bracket(*_snapshot_pair(bracket, get))


def _eta_at_nodes(pair, nodes, mask) -> np.ndarray:
    """The surface elevation (m) at the nodes ``nodes`` of the particles of ``mask`` at the
    instant of ``pair`` (:func:`_snapshot_pair`): ``(1 - alpha) eta_a[n] + alpha eta_b[n]``,
    float64; 0 for the others, where ``nodes`` is -1 and where the elevation is missing (a
    model writes none under an ice shelf).  No whole field is blended."""
    snap_a, snap_b, alpha = pair
    nodes = np.asarray(nodes)
    out = np.zeros(nodes.shape[0], dtype=np.float64)
    on = np.flatnonzero(mask & (nodes >= 0))
    n = nodes[on]
    a = np.nan_to_num(np.asarray(snap_a.eta)[n].astype(np.float64))
    out[on] = a if snap_b is snap_a else (
        (1.0 - alpha) * a + alpha * np.nan_to_num(np.asarray(snap_b.eta)[n].astype(np.float64)))
    return out


def _build_vel_payload(
    bracket,
    vel_cache: _VelCache,
    reader, ds, mesh, mode,
    diffusion=None,
    sample_vars=None,
    direction: int = 1,
    keep_extra=None,
):
    """Build time-aware velocity payload from a bracket tuple.

    Returns (vel_step, vel_next, dt_to_next, file_idx) where:
        vel_step   — velocity at sim_time (lerped from snapshots);
                     direction-free (the field at one instant)
        vel_next   — raw snapshot the step is moving TOWARD: at t=tb for
                     forward, at t=ta for backward (None if degenerate)
        dt_to_next — positive seconds from sim_time to that snapshot:
                     tb - sim_time (forward) / sim_time - ta (backward)
        file_idx   — idx_a (used for checkpointing / verbose)

    When on exact snapshot (idx_a == idx_b): vel_next=None, dt_to_next=None.
    Caller can pass these to integrator kwargs directly — RK stages blend
    vel → vel_next at c·dt/dt_to_next, which samples t + c·dt forward and
    t - c·dt backward (resolve the bracket with the SAME ``direction`` so
    an on-snapshot backward query brackets downward instead of degrading).
    """
    idx_a, idx_b, ta, tb, sim_time_wrapped = bracket
    # ``keep_extra`` (the PCHIP 4-snapshot stencil indices) is retained in the
    # cache so the recon block does not re-read the flanking snapshots each
    # step — keeping a sliding window of one new read per step.
    extra = set(keep_extra) if keep_extra else set()

    vel_a = vel_cache.get(idx_a, reader, ds, mesh, mode, diffusion=diffusion,
                          sample_vars=sample_vars)
    if idx_a == idx_b:
        vel_cache.evict_except({idx_a} | extra)
        return vel_a, None, None, idx_a

    vel_b = vel_cache.get(idx_b, reader, ds, mesh, mode, diffusion=diffusion,
                          sample_vars=sample_vars)
    vel_cache.evict_except({idx_a, idx_b} | extra)

    interval = tb - ta
    alpha = (sim_time_wrapped - ta) / interval if interval > 0 else 0.0

    if abs(alpha) < 1e-12:
        vel_step = vel_a
    elif abs(alpha - 1.0) < 1e-12:
        vel_step = vel_b
    else:
        # Lazy view: nothing is blended until a consumer actually reads
        # a field.  The fused 2D tinterp dispatch reads the RAW pair and
        # never materializes u/v; beaching/sampling/unfused paths blend
        # only the fields they touch (same _blend -> bit-identical).
        vel_step = LazyLerpField(vel_a, vel_b, alpha)

    dt_to_next = _bracket_dt_to_next(bracket, direction)
    if direction >= 0:
        return vel_step, vel_b, dt_to_next, idx_a
    # Backward: the next snapshot along the motion is the one at ta (None:
    # no usable room behind it, see _bracket_dt_to_next).
    if dt_to_next is None:
        return vel_step, None, None, idx_a
    return vel_step, vel_a, dt_to_next, idx_a


def _bracket_dt_to_next(bracket, direction: int):
    """The seconds from a bracket's query time to the record the step moves
    toward: ``tb - t`` forward, ``t - ta`` backward (the ``dt_to_next`` of
    :func:`_build_vel_payload`, which calls this; no field is read).

    Returns None on an exact record (``idx_a == idx_b``) and, backward, when
    ``t - ta <= 1e-6`` — an unshifted bracket whose position sits on (or
    within the 1e-6 s snap band above) its lower snapshot has no usable room
    behind it, so the step degrades to steady rather than taking a
    non-positive or sub-microsecond ``dt_to_next``.  Unreachable from the run
    loop (it resolves brackets with the same ``direction``, which shifts
    these down); guards direct payload callers.
    """
    idx_a, idx_b, ta, tb, sim_time_wrapped = bracket
    if idx_a == idx_b:
        return None
    if direction >= 0:
        return tb - sim_time_wrapped
    dt_to_prev = sim_time_wrapped - ta
    if dt_to_prev <= 1e-6:
        return None
    return dt_to_prev


def _step_clock(sim_time, bracket, dt_to_next, dt, direction, *, rk_snap, snap,
                file_times, n_time_total, on_exhausted, cycle):
    """The length of one step and the clock after it (the loop's snapping rule).

    A time-interpolated step that reaches the snapshot ahead to within
    ``snap`` (the clock's roundoff, or decoded stamps) ends exactly ON it:
    its length is the distance to the snapshot, so the last stage takes
    vel_next (and PCHIP's last stage time is the snapshot), and the clock is
    set to the snapshot after the step.  Before 2026-11-18 the tolerance was
    an absolute 1 ns, below the clock's resolution, and such a step fell back
    about half the time; then a relative band without the clock reset, which
    the clock's roundoff outgrew on long runs with a dt that is not a whole
    number of seconds.  Otherwise a step that passes the snapshot by no more
    than ``snap`` takes ``dt_to_next = dt``.

    Called by the run loop and by the planned walk of the auxiliary streams
    (:func:`kelp.engine.streams.planned_steps`), so both form the same
    ``(t_start, step_len)`` sequence.

    Returns
    -------
    (step_len, sim_time_end, dt_to_next)
        ``sim_time_end`` is None unless the step ends on a snapshot.
    """
    step_len = dt
    sim_time_end = None
    if (rk_snap and dt_to_next is not None
            and abs(dt - dt_to_next) <= snap):
        step_len = dt_to_next
        sim_time_end = _step_end_on_record(
            sim_time, bracket[4], dt_to_next, direction, file_times,
            n_time_total, on_exhausted, cycle)
    elif dt_to_next is not None and dt_to_next < dt <= dt_to_next + snap:
        dt_to_next = dt
    return step_len, sim_time_end, dt_to_next


def _interp_velocity_at_time(
    sim_time: float,
    file_times: np.ndarray,
    n_time_total: int,
    on_exhausted: str,
    direction: int,
    vel_cache: _VelCache,
    reader, ds, mesh, mode,
):
    """Legacy 2-tuple API: returns (vel_step, file_idx) or (None, -1).

    New code should use _resolve_time_bracket + _build_vel_payload to get
    vel_next and dt_to_next as well.  ``direction`` is forwarded so an
    on-snapshot backward query brackets downward like the main loop
    (review follow-up: the accepted-but-ignored parameter was an API trap).
    Under ``on_exhausted == "cycle"`` the cycle rule is read from ``ds``
    (:func:`~kelp.readers.exact_cycle`; ``ds`` may be None: the legacy
    rule).
    """
    bracket = _resolve_time_bracket(
        sim_time, file_times, n_time_total, on_exhausted,
        direction=direction,
        cycle=(exact_cycle(ds, file_times, n_time_total)
               if on_exhausted == "cycle" else None))
    if bracket is None:
        return None, -1
    vel_step, _vel_next, _dt_to_next, file_idx = _build_vel_payload(
        bracket, vel_cache, reader, ds, mesh, mode, direction=direction,
    )
    return vel_step, file_idx


# ---------------------------------------------------------------------------
# Full tracking with multiple realizations
# ---------------------------------------------------------------------------

def _activate_and_init(state, global_step_i, init_step, t, dt, direction, real_id,
                       particle_offset, place_released=None):
    """``activate_released`` of the step, then the init pass of the physics
    modules on the particles it released (``NOT_RELEASED`` before, ``ALIVE``
    after); the same object when nothing is released.  ``place_released(state,
    mask)``: on a mesh with ice-shelf cavities, before the init pass; it returns the tops of
    the water too."""
    before = state.status
    state = activate_released(state, global_step_i)
    if (init_step is not None or place_released is not None) and state.status is not before:
        newly = (before == ParticleStatus.NOT_RELEASED) & (state.status == ParticleStatus.ALIVE)
        if newly.any():
            tops = None
            if place_released is not None:
                state, tops = place_released(state, newly)
            if init_step is not None:
                state = init_step.run(state, newly, g=global_step_i, t=t, dt=dt,
                                      time_dir=direction, real_id=real_id,
                                      particle_offset=particle_offset, tops=tops)
    return state


def _az_sub_steps_of(config, run_modules, dt) -> int:
    """The sub-steps of the ``A_z`` kick in the step function of a configured run
    (:func:`kelp.numerics.az_substeps.az_sub_steps`): 0 without the kick, in 2-D, and when the
    column step of the run's modules takes the kick over."""
    d = config.numerics.diffusion
    if not config.mode.Fdrift3D or not az_kick_runs(d):
        return 0
    if run_modules is not None:
        from .engine.registry import column_active
        if column_active(run_modules):
            return 0
    from .numerics.az_substeps import az_sub_steps
    return az_sub_steps(dt, d.az_dt_sub_max, d.var_az)


def _drawing_modules(modules, *, column_runs: bool = False) -> list:
    """The resolved modules (``modules.modules``, run order) that draw random
    numbers in this run: random streams and an ``init_particles``, a
    ``post_step``, a ``post_resolve`` or an ``update_state`` kernel (the last
    not of a module frozen in this backward run), or a ``vertical_velocity``
    kernel when the column step runs (``column_runs``); empty without
    modules."""
    if modules is None:
        return []
    frozen = set(getattr(modules, "frozen_backward", ()) or ())
    return [m for m in modules.modules
            if m.rng_streams and any(spec.hook in ("init_particles", "post_step",
                                                   "post_resolve")
                                     or (spec.hook == "update_state" and m.name not in frozen)
                                     or (column_runs and spec.hook == "vertical_velocity")
                                     for spec in m.kernels)]


def _module_metadata(plan_modules, run_modules, *, default_seed: int,
                     realization_id: int) -> dict:
    """The module attributes of a trajectory store that the sharding concat
    compares: ``modules_record`` (the canonical JSON of
    ``ResolvedModules.record``: each module's canonical config, id and
    version; a config's ``seed`` is left out, so that independent shards may
    differ in it), and only when a module draws random numbers ``modules_seeds``
    (``"name:seed ..."`` of those modules, the seed each keys its draws by:
    its own ``seed``, else ``numerics.diffusion.seed``) and
    ``modules_realization_id`` (the realization the draws are keyed by).
    ``plan_modules`` is the preflighted realization (its plan says whether
    the column step runs)."""
    from .engine.column import _module_seed
    from .resume import _canonical_json
    record = {name: {**entry, "config": {k: v for k, v in entry["config"].items()
                                         if k != "seed"}}
              if isinstance(entry.get("config"), dict) else entry
              for name, entry in run_modules.record.items()}
    meta = {"modules_record": _canonical_json(record)}
    plan = getattr(plan_modules, "plan", None)
    drawing = _drawing_modules(
        plan_modules, column_runs=plan is not None and plan.column is not None)
    if drawing:
        meta["modules_seeds"] = " ".join(
            f"{m.name}:{_module_seed(m, default_seed)}" for m in drawing)
        meta["modules_realization_id"] = int(realization_id)
    return meta


def _draws_random_numbers(numerics, modules=None, *, column_runs: bool = False) -> bool:
    """True when a run keys random draws by the particle index: diffusion
    (horizontal or vertical), stochastic stranding / resuspension, or a
    physics module with random streams (``modules``, the resolved modules)
    and a kernel that runs in this run: an ``init_particles`` kernel, a
    ``post_step`` or ``post_resolve`` kernel (they run in every step of the
    runs they are allowed in), an ``update_state`` kernel of a module not
    frozen in this backward run, or a ``vertical_velocity`` kernel when the
    column step runs (``column_runs``).  A module that only declares streams
    draws nothing."""
    if _drawing_modules(modules, column_runs=column_runs):
        return True
    diff = getattr(numerics, "diffusion", None)
    if diff is not None and getattr(diff, "enabled", False):
        return True
    beach = getattr(numerics, "beaching", None)
    if beach is not None and getattr(beach, "enabled", False):
        if "stochastic" in (getattr(beach, "criteria", None) or ()):
            return True
        if getattr(beach, "resuspension", "never") in ("stochastic",
                                                      "auto_or_stochastic"):
            return True
    return False


def _starting_positions(state, mesh):
    """The geographic ``(lon, lat)`` of the particles that drift or are still to be released."""
    rows = in_set(state.status, MOBILE_STATUSES + (int(ParticleStatus.NOT_RELEASED),))
    lon, lat = (np.asarray(a, dtype=np.float64)[rows] for a in (state.lon, state.lat))
    if getattr(mesh, "rotation_angles", None) is not None:
        from .core.rotation import euler_matrix, unrotate_lonlat
        lon, lat = unrotate_lonlat(lon, lat, euler_matrix(*mesh.rotation_angles))
    return lon, lat


def _preflight_run_modules(config, mesh, reader, ds, run_modules, *, init_state,
                           particle_offset, temporal_interp, starts, file_times,
                           n_time_total, on_exhausted, cyc, n_steps, dt,
                           primary_units=None, release_z=None):
    """The preflight of the run's physics modules for every realization
    (``preflight_realizations``): the preflighted modules of each
    realization, in order, and the seed columns their init kernels read.

    ``starts`` is the list of ``_realization_starts``: each realization's
    context is formed on the clock of ``preflight_clock`` at its own start.
    ``release_z`` is the release depth of each particle (the context's
    ``release_z``; None: ``build_context`` reads the seed file).
    Pure: nothing is written.  The lines (sub-steps, guards, attributes) are
    printed (``realization_lines``).  A first record is read only when a
    guard needs it.  The auxiliary streams are resolved first
    (``engine.streams.resolve_streams``; the third value returned, ``{}``
    without streams), so every module's context carries their roles.
    ``primary_units`` (``engine.preflight.primary_units``) are the units of the
    scalars of the run's own output the modules read; the record interval of
    those with a limit is checked before the modules' preflight
    (``engine.primary_cadence``).
    """
    from .engine.preflight import (build_context, preflight_clock, preflight_realizations,
                                   primary_depths, realization_lines)
    direction = 1 if config.mode.time_dir >= 0 else -1
    epoch = time_axis_epoch(ds)
    time_units, calendar = (epoch if epoch is not None else ("seconds", None))
    # the auxiliary streams (only with data.aux_streams): opened, placed on the
    # run clock and checked for every realization, before the modules'
    # preflight so a module preflight sees them (context.stream_fields)
    # (a run without streams never imports engine.streams)
    stream_plans, stream_fields = {}, {}
    if getattr(config.data, "aux_streams", None):
        from .engine.streams import StreamClock, resolve_streams, stream_field_infos
        from .engine.streams import info_lines as stream_info_lines
        stream_plans = resolve_streams(
            config, mesh, run_modules, ds, starts=starts,
            clock=StreamClock(temporal_interp=bool(temporal_interp),
                              integrator=config.numerics.integrator, file_times=file_times,
                              n_time_total=n_time_total, on_exhausted=on_exhausted,
                              cycle=cyc, dt=float(dt), direction=direction,
                              n_steps=int(n_steps)),
            particles=_starting_positions(init_state, mesh))
        stream_fields = stream_field_infos(stream_plans)
        for line in stream_info_lines(stream_plans, config.mode, with_warnings=False):
            print(line)
    # the velocity terms (only with a velocity_add kernel)
    from .engine.registry import velocity_terms_line
    terms_line = velocity_terms_line(run_modules)
    if terms_line is not None:
        print(terms_line)
    # a pure-ice run (a masked primary field): the data decisions of each
    # realization's own window (engine.primary_ice.preflight_ice), made once
    # per start, after the modules' preflight below (or earlier, when a guard
    # reads the first record: its read is the pure-ice read on HEALPix)
    ice_decisions = {}
    scalar_depths = primary_depths(run_modules, ds, config.mesh.type, mesh.sides is not None)

    def decision_of(start, k):
        if start not in ice_decisions:
            from .engine.primary_ice import preflight_ice
            ice_decisions[start] = preflight_ice(
                config, mesh, reader, ds, run_modules, start_idx=start[0],
                sim_time_start=start[1], file_times=file_times, n_steps=n_steps, dt=dt,
                time_dir=direction, temporal_interp=bool(temporal_interp), realization=k)
        return ice_decisions[start]

    def context_of(start):
        start_idx, sim_time_start = start
        idx0, t_first, t_last = preflight_clock(
            temporal_interp=bool(temporal_interp), sim_time_start=sim_time_start,
            start_idx=start_idx, file_times=file_times, n_time_total=n_time_total,
            n_steps=n_steps, dt=dt, time_dir=direction, on_exhausted=on_exhausted,
            cycle=cyc)

        def first_record():
            kw = {}
            if run_modules.primary_mask is not None and config.mesh.type == "healpix":
                from .readers.healpix import IceReadArgs
                d = decision_of(start, starts.index(start))
                kw["ice"] = IceReadArgs(conc_var=d.conc_var, floor=d.floor, scale=d.scale,
                                        thick_var=_primary_thick(run_modules))
            elif run_modules.primary_mask is not None and mesh.sides is not None:
                kw["keep_gaps"] = True
            return reader.read_velocities(ds, idx0, mesh, config.mode,
                                          diffusion=config.numerics.diffusion, **kw)

        return build_context(
            config, mesh, dt=float(dt), time_dir=float(direction),
            integrator=config.numerics.integrator, time_units=time_units, calendar=calendar,
            t_first=t_first, t_last=t_last, n_particles=init_state.n_particles,
            particle_offset=int(particle_offset), release_step=init_state.release_step,
            seed_path=config.data.inicloud, first_record=first_record,
            stream_fields=stream_fields, primary_units=primary_units, release_z=release_z,
            primary_depths=scalar_depths)

    if run_modules.primary_cadence:
        from .engine.primary_cadence import check_primary_cadence
        for text in check_primary_cadence(
                config, config.mesh.type, ds, run_modules, starts=starts,
                file_times=file_times, n_time_total=n_time_total, n_steps=n_steps, dt=dt,
                time_dir=direction, temporal_interp=bool(temporal_interp),
                on_exhausted=on_exhausted, cyc=cyc):
            warnings.warn(text, RuntimeWarning, stacklevel=2)
    plans = preflight_realizations(
        run_modules, starts, context_of, diffusion=config.numerics.diffusion,
        fits=lambda limit: fitting_dt(
            limit, temporal_interp=bool(temporal_interp), file_times=file_times,
            n_time_total=n_time_total, on_exhausted=on_exhausted, cycle=cyc, dt=dt,
            starts=starts, n_steps=n_steps, direction=direction))
    if run_modules.primary_mask is not None:
        # every realization's pure-ice decisions, before any output
        plans = tuple(_dc_replace(p, primary_ice=decision_of(start, k))
                      for k, (p, start) in enumerate(zip(plans, starts)))
    for line in realization_lines(plans, with_warnings=False):
        print(line)
    columns = None
    plan = plans[0].plan
    if plan is not None and plan.init is not None:
        prefix = "seed_column_"
        ks = sorted({int(name[len(prefix):]) for name in plan.init[2].particle
                     if name.startswith(prefix)})
        if ks:
            # the seed file does not depend on the clock: realization 0's context
            context = context_of(starts[0])
            columns = {k: np.ascontiguousarray(context.seed_column(k), dtype=np.float64)
                       for k in ks}
    return plans, columns, stream_plans


def _initial_from_weights(config, run_modules) -> Optional[np.ndarray]:
    """The seed file's weight column, one value per particle (a pulsed release
    repeats it in the order of ``build_release_state``), when a property of
    the run's modules declares ``initial_from``.  None without such a property
    (the file is not read), without a seed file and without the column."""
    if run_modules is None or all(p.initial_from is None for p in run_modules.properties):
        return None
    if not config.data.inicloud:
        return None
    from .core.release import read_seed_weights_optional
    weights = read_seed_weights_optional(config.data.inicloud)
    return None if weights is None else np.tile(weights, int(config.time.n_pulses))


def _check_weight_start_values(config, run_modules, init_state, resume_from,
                               seed_weights) -> None:
    """Refuse start values that a dynamic statistics weight cannot hold.

    The property ``statistics.weights.property`` of a fresh run starts at the
    seed file's weight column (``seed_weights``, tiled over the pulses) when
    the property itself declares ``initial_from="seed_weight"`` and the file
    has the column, else at its ``initial``; a resumed run continues the
    values of the restart.  Each must be finite and within
    ``statistics.weights.max`` (``check_start_values``; before any output).
    No-op without ``statistics.weights.property``.  ``init_state`` is not read:
    its properties are filled later, at the start of each realization."""
    spec = None if config.statistics is None else config.statistics.weights
    if spec is None or spec.property is None:
        return
    from .statistics.weights import check_start_values
    prop = next(p for p in run_modules.properties if p.name == spec.property)
    if resume_from is not None:
        values = resume_from["restart"]["state"].extras[prop.name]
    elif prop.initial_from == "seed_weight" and seed_weights is not None:
        values = seed_weights
    else:
        values = np.float64(prop.initial)
    check_start_values(spec, values, particle_offset=_resolve_particle_offset(config),
                       where="at the start of the run")


def _resolve_particle_offset(config) -> int:
    """The run's ``particle_offset``: ``data.particle_offset`` or the
    ``# kelp particle_offset N`` header that ``utils/split_seeds.py`` writes
    into each shard file (they must agree when both are given), else 0.

    A pulsed release (``time.n_pulses > 1``, or ``time.release_dates`` with
    more than one date) replicates the seed SET, so a shard of it is not a
    block of the full release: refused whenever a shard header or
    ``data.particle_offset`` is present, offset 0 included
    (``core.release.resolve_particle_offset``).
    """
    from .core.release import resolve_particle_offset
    return resolve_particle_offset(config.data.inicloud,
                                   config.data.particle_offset,
                                   n_pulses=int(config.time.n_pulses))


def _realization_output_path(output_path: Optional[str], ire: int,
                             num_runs: int) -> Optional[str]:
    """The trajectory file of realization ``ire``: ``output_path``, with
    ``_r<ire>`` added to its stem when the run has more than one
    realization (``None`` without an output path)."""
    from .resume import realization_path
    return None if output_path is None else realization_path(output_path, ire, num_runs)


def _build_run_statistics(config, mesh, ds, *, output_path, checkpoint_freq, init_state,
                          particle_offset, n_steps, starts, file_times, n_time_total,
                          on_exhausted, temporal_interp, dt, particle_weights=None,
                          particle_pairs=None, variable_bytes=None, resident_records=2,
                          resume_from: Optional[dict] = None, shared_cache=None,
                          seed_columns=None, random_draws: bool = False):
    """The statistics sets of every realization of a configured run.

    Before the first writer of any realization exists: the destinations of
    every realization checked together (the trajectory path as the loop
    forms it, ``_r<N>`` included), the particle weights resolved once
    (``statistics.weights``: ``particle_weights``, one float per particle of
    the run, become one read-only ``ParticleWeights`` that every
    realization's set shares), the refusals of the configuration alone
    (``collection._config_refusals``, before any statistics input file is
    opened), the decoded inputs estimated from their
    metadata against ``statistics.max_memory_gb`` (stage 1), the inputs
    decoded once for all realizations, then for every realization its set,
    built and preflighted with that realization's own start (a refusal names
    the realization), and the peak across realizations — the inputs once,
    the largest working set, the plans of every realization — against the
    cap.  Prints the summary of the first set.  ``variable_bytes`` (the
    bytes of one snapshot of each scalar ``statistics.variables`` adds to
    the read set, from the startup probe) goes to every set.  ``shared_cache``
    (``numerics.shared_fields_dir``): the inputs are decoded once per node
    and mapped read-only by every process (``collection.resolve_inputs``).
    ``seed_columns`` (the seed columns the modules' init kernels read) and
    ``random_draws`` (``_draws_random_numbers`` of the run) go to every set:
    the first enters the release fingerprint, the second checks the
    realization of a groups file (nothing of it enters the store).

    The destinations are checked with a standalone restart when
    ``checkpoint_freq > 0`` or the run is in resume mode
    (``kelp.resume.resume_mode``).  ``resume_from`` (resume mode, one
    realization) continues the store a restart names: ``{"restart":
    load_restart(path), "start_step_i": S, "start": (start_time_idx,
    sim_time_start), "t_g0": float}`` builds the set with the restart's
    statistics state and ``continue_store=True`` and preflights it for the
    steps ``S .. n_steps - 1`` from the restart's particle state, with that
    start and the stored record clock origin.

    Returns
    -------
    (list of StatisticsSet, list of Destinations)
    """
    from .statistics import collection as _stats_collection
    from .statistics import config as _stats_config
    from .statistics import pairs as _stats_pairs
    from .statistics import weights as _stats_weights

    stats = config.statistics
    # the weights of the run's particles, resolved once (every refusal of the
    # resolver before any output); the one read-only q_p serves every
    # realization.  Weights without the key, or the key without weights, are
    # refused by build_statistics_set.  A dynamic weight (weights.property) has
    # no array here: the set takes it from the particle state every step.
    weights = particle_weights
    if (stats.weights is not None and stats.weights.property is None
            and particle_weights is not None):
        weights = _stats_weights.resolve_weights(stats.weights, particle_weights,
                                                 n_particles=init_state.n_particles)
    pairs = particle_pairs
    if stats.pairs is not None and particle_pairs is not None:
        _stats_collection._shard_keeps_pairs(config, particle_offset, init_state.n_particles)
        if not isinstance(particle_pairs, _stats_pairs.ParticlePairs):
            pairs = _stats_pairs.resolve_pairs(
                stats.pairs, particle_pairs, n_particles=init_state.n_particles,
                n_pulses=int(config.time.n_pulses), particle_offset=int(particle_offset))
    num_runs = int(config.time.num_runs)
    paths = [_realization_output_path(output_path, ire, num_runs) for ire in range(num_runs)]
    from .resume import resume_mode
    dests = _stats_config.check_destinations(
        stats, paths, checkpointing=((bool(checkpoint_freq) and checkpoint_freq > 0)
                                     or resume_mode(config.numerics)))
    # a resumed call (resume mode): the set continues the store its restart
    # names, preflighted for the remaining steps from the restart's state
    start_step = 0
    restart_stats = None
    rec_t_g0 = None
    pre_state = init_state
    if resume_from is not None:
        start_step = int(resume_from["start_step_i"])
        restart_stats = resume_from["restart"]["statistics"]
        rec_t_g0 = float(resume_from["t_g0"])
        pre_state = resume_from["restart"]["state"]
        starts = [tuple(resume_from["start"])]
    if stats.trajectories.thinned:
        # a selection without a particle: a Zarr store of zero trajectories
        # is written, a NetCDF file cannot hold one
        from .writers import _detect_format
        n_sel = _stats_collection.select_trajectories(
            stats.trajectories, particle_offset, init_state.n_particles,
            job=stats.job).size
        netcdf = [p for p in paths if p is not None and _detect_format(p) != "zarr"]
        if n_sel == 0 and netcdf:
            lo = int(particle_offset)
            hi = lo + init_state.n_particles - 1
            if stats.trajectories.kind == "every_nth":
                n = int(stats.trajectories.n)
                raise ValueError(
                    f"statistics.trajectories: every_nth: {n} selects no particle of this run "
                    f"(global indices {lo} to {hi} hold no multiple of "
                    f"{n}), and the NetCDF trajectory file {netcdf[0]} cannot hold zero "
                    "trajectories; valid: a .zarr output path (a store of zero trajectories), "
                    "a smaller every_nth, or trajectories: none")
            p = float(stats.trajectories.p)
            raise ValueError(
                f"statistics.trajectories: sample: {p!r} selects no particle of this run "
                f"(global indices {lo} to {hi}), and the NetCDF trajectory file "
                f"{netcdf[0]} cannot hold zero trajectories; valid: a .zarr output path "
                "(a store of zero trajectories), a larger sample, or trajectories: none")
    # the refusals of the configuration alone come before any input file is
    # opened, so a reference bound to depth bins in a 2-D run (or not bound in
    # a 3-D one) gets the configuration's message, not a dims message of its file;
    # the statuses the run's modules declare are checked first (inside)
    _stats_collection._config_refusals(
        stats, config.mode, config.numerics, ds, mesh=mesh,
        declared=_stats_config.declared_of(config),
        expiry=getattr(config.time, "max_age_days", None) is not None,
        primary_mask=_stats_config.primary_mask_of(config),
        velocity_writers=_stats_config.velocity_writers_of(config),
        lock_writer=_stats_config.lock_writer_of(config),
        properties=_stats_config.properties_of(config),
        property_modules=_stats_config.property_modules_of(config))
    cap = float(stats.max_memory_gb) * 2 ** 30
    stage1 = _stats_config.inputs_estimate(stats)
    need = sum(v for _, v in stage1)
    if need > cap:
        raise ValueError(
            f"statistics.max_memory_gb: the decoded statistics inputs need {need} B "
            f"({_stats_config.format_bytes(need)}, from their metadata: "
            f"{'; '.join(f'{k} {v} B' for k, v in stage1)}), above the cap of "
            f"{stats.max_memory_gb:g} GiB ({int(cap)} B); valid: a larger "
            "statistics.max_memory_gb, or smaller inputs")
    if shared_cache is None:
        inputs = _stats_collection.resolve_inputs(stats)
    else:
        inputs = _stats_collection.resolve_inputs(stats, shared=shared_cache)
    particle_groups = None
    direction = 1 if config.mode.time_dir >= 0 else -1
    sets = []
    for ire in range(num_runs):
        try:
            s = _stats_collection.build_statistics_set(
                config, mesh, ds, n_particles=init_state.n_particles,
                particle_offset=particle_offset, planned_steps=n_steps,
                output_path=dests[ire].store, trajectory_path=dests[ire].trajectory,
                realization_id=ire, num_runs=num_runs, temporal_interp=temporal_interp,
                inputs=inputs, particle_weights=weights, particle_pairs=pairs,
                particle_groups=particle_groups, variable_bytes=variable_bytes,
                resident_records=resident_records,
                seed_columns=seed_columns, random_draws=random_draws,
                **({"start_step_i": start_step, "restart": restart_stats,
                    "continue_store": True} if resume_from is not None else {}))
            if particle_groups is None and s.groups is not None:
                particle_groups = s.groups
            s.preflight(
                state=pre_state, mesh=mesh, mode=config.mode, numerics=config.numerics,
                ds=ds, sim_time_start=starts[ire][1], start_time_idx=starts[ire][0],
                file_times=file_times, n_time_total=n_time_total, on_exhausted=on_exhausted,
                temporal_interp=temporal_interp, dt=dt, direction=direction,
                start_step_i=start_step, n_steps=n_steps - start_step,
                particle_offset=particle_offset, realization_id=ire,
                **({"record_t_g0": rec_t_g0} if rec_t_g0 is not None else {}))
        except ValueError as exc:
            if num_runs > 1:
                raise ValueError(f"realization {ire} of time.num_runs = {num_runs}: "
                                 f"{exc}") from exc
            raise
        sets.append(s)
    working = max(s.plan.nbytes_working for s in sets)
    plans = sum(s.plan.nbytes_plan for s in sets)
    peak = int(inputs.nbytes) + working + plans
    if peak > cap:
        raise ValueError(
            f"statistics.max_memory_gb: the statistics of the run need {peak} B at their "
            f"peak ({_stats_config.format_bytes(peak)}: the inputs {inputs.nbytes} B, once, + "
            f"the largest working set of one realization {working} B + the plans of the "
            f"{num_runs} realization(s) {plans} B), above the cap of "
            f"{stats.max_memory_gb:g} GiB ({int(cap)} B); valid: a larger "
            "statistics.max_memory_gb, or fewer bins")
    for line in sets[0].summary_lines(peak=peak, checkpoint_freq=checkpoint_freq or 0):
        print(line)
    return sets, dests


def _short(value, n: int = 160) -> str:
    """``repr(value)``, cut to ``n`` characters."""
    text = repr(value)
    return text if len(text) <= n else text[:n - 3] + "..."


def _props(dtypes: Mapping[str, str]) -> str:
    """``"none"`` or ``"name dtype, ..."`` sorted by name."""
    return ", ".join(f"{k} {dtypes[k]}" for k in sorted(dtypes)) or "none"


def _resume_prepare(config, mesh, *, dests, output_path, temporal_interp, time_avg,
                    configured_dt, init_state, particle_offset, max_age_steps, n_steps,
                    starts, dt, properties=()):
    """The run record of a run in resume mode and the checkpoint it continues.

    Returns ``(run_record, resume_from)``: ``resume_from`` is ``None`` for a
    fresh start (no checkpoint, or ``numerics.resume: never``), ``"done"``
    when the run is complete (a checkpoint marked complete, or one at the
    last step, which is marked here: the statistics store is first reduced
    to the generation it names), else the dict
    :func:`_build_run_statistics` and the realization take: ``{"restart":
    load_restart(path), "start_step_i": S, "start": (start_time_idx,
    sim_time_start), "t_g0": float}``.

    Every refusal comes before any output: an incomplete restart, stores
    that do not agree with it (``kelp.resume.verify_checkpoint``), the first
    key where the run records differ, the frame, ``uv_vertical``, the
    maximum age, the particle count, ``particle_offset``, the module
    properties the checkpoint carries against ``properties`` (the run's
    declared ``PropertySpec`` list, names and dtypes), an interpolated
    resume without the stored ``sim_time``, a discrete start index that is
    not the one after the restart's, and a record clock origin that differs
    from the statistics clock of the restart.
    """
    from . import resume as _resume
    from .writers import load_restart

    composition = (_resolve_composition(config.numerics.diffusion, config.numerics.integrator)
                   if config.numerics.diffusion.enabled else None)
    outputs = _resume.outputs_section(config, output_path=output_path,
                                      particle_offset=particle_offset,
                                      temporal_interp=bool(temporal_interp))
    record = _resume.run_record(
        config, mesh, temporal_interp=bool(temporal_interp), composition=composition,
        time_averaging=None if time_avg is None else str(time_avg),
        selection={"n_particles": int(init_state.n_particles)}, outputs=outputs,
        configured_dt=configured_dt)
    if config.numerics.resume != "auto":
        return record, None
    ref = _resume.find_checkpoint([dests.restart])
    if ref is None:
        return record, None
    path = ref.path
    tail = f"; valid: the run that wrote it, or remove {path} and the stores to start fresh"
    _resume.verify_checkpoint(ref, dests)
    r = load_restart(path)
    diff = _resume.first_difference(r["run_record"], record)
    if diff is not None:
        raise ValueError(
            f"resume: this run differs from the checkpoint {path} at {diff[0]}: "
            f"{_short(diff[1])} in the checkpoint, {_short(diff[2])} now{tail}")
    _validate_restart_frame(r["rotation_angles"], mesh)
    _validate_restart_uv_vertical(r["uv_vertical"], config.mode)
    _validate_restart_max_age(r["max_age_steps"], max_age_steps)
    n_r = int(r["state"].n_particles)
    if n_r != int(init_state.n_particles):
        raise ValueError(f"resume: the checkpoint {path} holds {n_r} particles, the run "
                         f"{init_state.n_particles}{tail}")
    off_r = 0 if r["particle_offset"] is None else int(r["particle_offset"])
    if off_r != int(particle_offset):
        raise ValueError(f"resume: the checkpoint {path} was written with particle_offset "
                         f"{off_r}, the run has {particle_offset}{tail}")
    # the module properties: checked here, before the trajectory store is
    # reopened (the realization would refuse them only after it)
    have = {k: np.asarray(v).dtype.name for k, v in r["state"].extras.items()
            if k != WET_STREAK.name}
    # a restart=False property is in no checkpoint (it starts at its initial value)
    want = {s.name: s.dtype for s in properties if s.restart}
    if have != want:
        raise ValueError(f"resume: the checkpoint {path} carries the properties {_props(have)}, "
                         f"the run declares {_props(want)}{tail}")
    step = int(r["step_i"])
    if r["run_complete"]:
        # a copy left by a job killed inside its completion mark goes
        _resume.remove_partial_files(path)
        print(f"resume: the run is complete (checkpoint {path}, last step {step}); "
              "nothing to do")
        return record, "done"
    S = step + 1
    if S >= int(n_steps):
        # the final checkpoint of a job killed before or inside its mark: the
        # statistics store keeps only the generation it names, the partly
        # written restarts go, then the mark
        if dests.statistics is not None:
            from .statistics.store import StatisticsStore
            StatisticsStore.reopen(dests.statistics, store_uuid=ref.store_uuid,
                                   generation=int(ref.generation))
        _resume.remove_partial_files(path)
        from . import writers as _writers
        _writers.mark_restart_complete(path)
        print(f"resume: the run is complete (checkpoint {path}, last step {step}, now "
              "marked complete); nothing to do")
        return record, "done"
    direction = 1 if config.mode.time_dir >= 0 else -1
    start0 = int(starts[0][0])
    if temporal_interp:
        if r["sim_time"] is None:
            raise ValueError(f"resume: the checkpoint {path} holds no restart_sim_time, the "
                             f"exact clock of an interpolated run{tail}")
        start = (start0, float(r["sim_time"]))
    else:
        si = start0 + S * direction
        if si != int(r["file_idx"]) + direction:
            raise ValueError(
                f"resume: the checkpoint {path} ends on record {r['file_idx']}, but step {S} "
                f"of this run starts on record {si}{tail}")
        start = (si, None)
    t_g0 = float(r["t_g0"])
    st = r.get("statistics")
    if st is not None:
        c = ((st.get("meta") or {}).get("clock") or {})
        if "t_g0_hex" in c and float.hex(t_g0) != float.hex(float.fromhex(str(c["t_g0_hex"]))):
            raise ValueError(
                f"resume: the checkpoint {path} stores the record clock origin "
                f"{float.hex(t_g0)} and its statistics the origin {c['t_g0_hex']}{tail}")
    return record, {"restart": r, "start_step_i": S, "start": start, "t_g0": t_g0}


def run_tracking(
    config: AppConfig,
    verbose: bool = False,
    output_path: Optional[str] = None,
    checkpoint_freq: Optional[int] = None,
    temporal_interp: Optional[bool] = None,
    budget=None,
    stop_flag=None,
) -> List[TrajectoryRecord]:
    """Run the full tracking simulation from an AppConfig.

    Parameters
    ----------
    config : AppConfig
        Complete configuration.
    verbose : bool
        Print progress.
    output_path : str or None
        If given, stream trajectories to this NetCDF file.
        Overrides ``config.data.output_path``.
        A suffix ``_rN`` is added for multi-realization runs.  With a
        ``statistics:`` section the file holds the particles of
        ``statistics.trajectories``: every particle (``all``), the selected
        ones with the attributes ``statistics_trajectories`` and
        ``n_particles_run`` (``every_nth`` or ``sample``; none selected: a Zarr store of
        zero trajectories, a NetCDF path is refused before any output), or
        no file at all (``none``: the path still names the default
        statistics store).
    checkpoint_freq : int or None
        If > 0 and output is enabled, write restart checkpoints
        every this many steps.  Overrides ``config.numerics.checkpoint_freq``.
    temporal_interp : bool or None
        If True, linearly interpolate velocity fields between adjacent
        file time steps.  Overrides ``config.numerics.temporal_interp``.
    budget : kelp.resume.WallBudget or None
        The wall budget of the job (resume mode only).  ``None`` with
        ``numerics.max_wall_minutes`` set: a budget of that many minutes,
        counted from this call's entry.

    Returns
    -------
    list of TrajectoryRecord
        One record per realization; ``[]`` in resume mode when the run is
        already complete.

    Notes
    -----
    **Resume mode** (``numerics.resume: auto`` or
    ``numerics.max_wall_minutes`` set, ``kelp.resume.resume_mode``) runs one
    realization (``time.num_runs > 1`` and a run without any destination are
    refused first) and writes one standalone restart file as its checkpoint
    (``kelp.resume.run_destinations``), written last at each checkpoint
    (:func:`_resume_checkpoint`).  The trajectory store carries the run
    record (``kelp_run_record``) and no restart block.  With
    ``resume: auto``:

    - a complete checkpoint marked ``run complete`` whose ``run``,
      ``data_stat``, ``outputs`` and ``modules`` sections equal this run's is found before
      the mesh is read: one line, ``[]``, the stores untouched (only
      partly written ``<restart>.tmp*`` files are removed);
    - after the setup, the latest complete checkpoint
      (``kelp.resume.find_checkpoint``; a file that is not complete is
      refused) is checked against the stores
      (``kelp.resume.verify_checkpoint``) and the run record (any differing
      key refused), the frame, ``uv_vertical``, the maximum age, the
      particle count and ``particle_offset``; a checkpoint at the last step
      is marked complete without running (partly written restarts removed
      first); else the call continues at global
      step ``S = step_i + 1`` with the restart's state, the stored
      ``sim_time`` (interpolated) or the start index ``start + S*direction``
      (discrete), the stored record clock origin, the statistics store
      continued (``continue_store``) and the trajectory store reopened at
      the restart's record count (``TrajectoryWriter.reopen``).

    No checkpoint (or ``resume: never``): partly written ``<restart>.tmp*``
    files and an old restart are removed after the statistics preflight,
    right before the stores are created, and the run starts at step 0.
    Every refusal comes before any byte of output changes.
    """
    with ExitStack() as resources:
        return _run_tracking(config, verbose, output_path, checkpoint_freq,
                             temporal_interp, budget, stop_flag, resources)


def _run_tracking(config, verbose, output_path, checkpoint_freq, temporal_interp,
                  budget, stop_flag, resources: ExitStack) -> List[TrajectoryRecord]:
    # Resolve parameters: kwargs override config values
    if output_path is None and config.data.output_path:
        output_path = config.data.output_path
    if checkpoint_freq is None:
        checkpoint_freq = config.numerics.checkpoint_freq
    if temporal_interp is None:
        temporal_interp = config.numerics.temporal_interp

    # auxiliary streams with no module to read them: refused before any output
    refuse_unread_streams(config)
    # physics modules: validated before any output (also for a config built in Python or
    # changed after loading); None = no module
    run_modules = None
    if config.modules:
        from .engine.registry import resolve_config
        run_modules = resolve_config(config)
    if getattr(config, "statistics", None) is not None:
        # the statistics check of the statuses the run can hold, before the mesh,
        # the dataset, the seeds or any statistics input is read (load_config makes
        # it for a YAML file; this covers a config built or changed in Python, with
        # or without modules; the check imports nothing from kelp.engine)
        from .statistics.config import check_statuses
        check_statuses(config.statistics,
                       declared=(run_modules.declared if run_modules is not None else None),
                       expiry=getattr(config.time, "max_age_days", None) is not None,
                       primary_mask=(run_modules.primary_mask if run_modules is not None
                                     else None),
                       velocity_writers=(run_modules.velocity_writers if run_modules is not None
                                         else ()),
                       lock_writer=(run_modules.lock_writer if run_modules is not None
                                    else None),
                       properties=(run_modules.properties if run_modules is not None else None),
                       property_modules=(run_modules.property_modules
                                         if run_modules is not None else None))

    # -- Resume mode (kelp.resume): one realization, a destination, the
    # budget clock from here, and a complete run found before the mesh --
    from . import resume as _resume
    resume_on = _resume.resume_mode(config.numerics)
    resume_dests = None
    continued = False            # a checkpoint of the run exists: its seeds are placed already
    # the CONFIGURED dt (None when unset): the run record keeps it, the
    # resolved value goes to its "resolved" section
    configured_dt = config.numerics.dt
    if budget is not None and not resume_on:
        raise ValueError(
            "a wall budget needs resume mode: valid: numerics.max_wall_minutes (or "
            "kelp run --max-wall), or no budget")
    if stop_flag is not None and not resume_on:
        raise ValueError(
            "stop_flag needs resume mode: valid: numerics.resume: auto, "
            "numerics.max_wall_minutes, numerics.stop_every, or stop_flag=None")
    if resume_on:
        if int(config.time.num_runs) > 1:
            label = ("numerics.resume / numerics.max_wall_minutes / numerics.stop_every"
                     if config.numerics.stop_every is not None
                     else "numerics.resume / numerics.max_wall_minutes")
            raise ValueError(
                f"resume mode ({label}) runs one "
                f"realization per command, time.num_runs is {config.time.num_runs}; "
                "valid: time.num_runs: 1")
        writes_traj = (config.statistics is None
                       or config.statistics.trajectories.kind != "none")
        resume_dests = _resume.run_destinations(config, output_path,
                                                trajectories=writes_traj)
        if budget is None and config.numerics.max_wall_minutes is not None:
            budget = _resume.WallBudget(config.numerics.max_wall_minutes)
        if config.numerics.resume == "auto":
            ref0 = _resume.find_checkpoint([resume_dests.restart])
            continued = ref0 is not None
            if ref0 is not None and ref0.run_complete:
                try:
                    _resume.verify_checkpoint(ref0, resume_dests)
                    quick = _resume.run_record(
                        config, None, selection={}, configured_dt=configured_dt,
                        outputs=_resume.outputs_section(
                            config, output_path=output_path,
                            particle_offset=_resolve_particle_offset(config),
                            temporal_interp=bool(temporal_interp)))
                    same = _resume.first_difference(
                        ref0.run_record, quick,
                        sections=("run", "data_stat", "outputs", "modules")) is None
                except ValueError:
                    same = False        # refused below, with the full record
                if same:
                    # the stores stay as they are; a copy left by a job killed
                    # inside its completion mark goes
                    _resume.remove_partial_files(ref0.path)
                    print(f"resume: the run is complete (checkpoint {ref0.path}, last step "
                          f"{ref0.step_i}); nothing to do")
                    return []

    # PCHIP temporal reconstruction is inert without temporal interpolation
    # (it selects HOW snapshots are blended in time); warn rather than error.
    if config.numerics.temporal_reconstruction == "pchip" and not temporal_interp:
        warnings.warn(
            "numerics.temporal_reconstruction='pchip' has no effect when "
            "temporal_interp is off (discrete mode reads one snapshot per "
            "step); set temporal_interp: true to use it.",
            RuntimeWarning, stacklevel=2,
        )

    reader = get_reader(config.mesh.type)
    refuse_stream_only(reader, config.mesh.type)
    # the stamp options and their rules (data.time_averaging next to them,
    # the cycle refusal of snapshots on calendar month and year windows,
    # for every reader), refused before
    # anything is read; _open_run_dataset passes them to a reader that
    # resolves its record times and applies them to the opened dataset of
    # any other
    _time_option_kwargs(config)

    # Load mesh
    if verbose:
        print(f"Loading mesh ({config.mesh.type}) from {config.mesh.meshpath}")
    mesh = load_run_mesh(reader, config)
    refuse_run(config, reader, mesh)
    from .readers._declare import declaration
    from .readers._velocities import exchanged_uv_text, velocity_line
    from .readers._w_source import w_source_line
    if (w_line := w_source_line(config.mode)) is not None:
        print(f"  {w_line}")
    layout = reader.mesh_layout(mesh) if hasattr(reader, "mesh_layout") else None
    if layout is not None:
        print(f"  mesh layout: {layout}")
    if (ice_line := ice_shelf_line(config, mesh)) is not None:
        print(ice_line)
    if (text := unread_sampling_text(config)) is not None:
        warnings.warn(text, RuntimeWarning, stacklevel=2)
    if config.data.eddy_velocity is not None:
        from .readers._eddy import eddy_velocity_warnings
        for text in eddy_velocity_warnings(config):
            warnings.warn(text, RuntimeWarning, stacklevel=2)

    # mode.uv_vertical: refuse what the mesh and the reader rule out before
    # anything is opened (the layout is checked at the pre-writer probe)
    _check_uv_vertical_option(
        _uv_vertical_option(config.mode),
        fdrift3d=bool(getattr(config.mode, "Fdrift3D", False)), mesh=mesh,
        uv_interp=config.numerics.uv_interp, reader=reader)

    # Exact nearest-node anchor guard: ALWAYS set from the config (False clears
    # a stale flag on a reused mesh object) — BEFORE the cell rule, whose mode
    # depends on it.
    from .core.mesh import (set_exact_nearest, set_grid_hash_cell,
                            apply_grid_hash_cell_rule, describe_grid_hash)
    set_exact_nearest(mesh, bool(getattr(config.mesh, "exact_nearest", False)))
    if verbose and config.mesh.exact_nearest:
        print("    nearest node: exact anchor guard ON")
    # The grid-hash cell (reader-agnostic, one site): an explicit
    # grid_hash_cell_size is pinned in mesh.metadata so ANY later rebuild
    # keeps it; otherwise mesh.grid_hash_cell_rule ("occupancy": measure and
    # choose, "legacy": keep the reader's auto cell) — the resolved cell and
    # the rule go into the output metadata.
    if getattr(config.mesh, "grid_hash_cell_size", None) is not None:
        set_grid_hash_cell(mesh, config.mesh.grid_hash_cell_size)
        cell_rule_used = "explicit"
        if verbose:
            print(f"    grid hash: explicit cell "
                  f"{config.mesh.grid_hash_cell_size:g} deg")
    else:
        cell_rule_used = apply_grid_hash_cell_rule(
            mesh, getattr(config.mesh, "grid_hash_cell_rule", "occupancy"))["rule"]
        if verbose:
            print("    " + describe_grid_hash(mesh))

    # Cut mesh.sigma to mode.max_levels (interfaces kept from the surface)
    # and open the velocity dataset with the keywords that are set — one
    # helper with `kelp info`, so both see the same levels and dataset
    if verbose:
        print(f"Opening velocity dataset: {config.data.ncinput}")
    # a pure-ice run (a masked primary field) reads its concentration as one
    # of its own scalars: opened with the dataset, probed with the open-water
    # rule on HEALPix, kept in every step's payload
    primary_mask = run_modules.primary_mask if run_modules is not None else None
    conc_vars = (str(primary_mask[1]),) if primary_mask is not None else ()
    # the thickness or volume of a conc_at requirement joins the concentration
    primary_thick = _primary_thick(run_modules)
    if primary_mask is not None and primary_thick is not None:
        conc_vars += (str(primary_thick),)
    open_water = open_water_kwargs(config.mesh.type, primary_mask, thick=primary_thick)
    # the scalars of the run's own output its modules read once per step: opened,
    # read and prefetched as the names of statistics.variables are
    primary_scalars = run_modules.primary_scalars if run_modules is not None else ()
    ds = _open_run_dataset(reader, mesh, config, verbose, extra_vars=conc_vars,
                           **({"passive_vars": primary_scalars} if primary_scalars else {}))
    resources.callback(ds.close)
    # the reader's optional mesh-relative dataset hook, before anything
    # below reads the dataset on the mesh (the sampling and dry-mask probes)
    # and before the writer exists, so its refusals leave no output file;
    # run_single_realization runs it again at each realization's entry
    _prepare_dataset(reader, mesh, ds, config.mode, ice=primary_mask is not None)
    if (v_line := velocity_line(reader, ds, config)) is not None:
        print(v_line)
    if config.data.eddy_velocity is not None:
        from .readers._eddy import eddy_velocity_line
        print(eddy_velocity_line(ds, mesh, config.mode))
    if (text := exchanged_uv_text(reader, ds, config)) is not None:
        warnings.warn(text, RuntimeWarning, stacklevel=2)
    # the source of the vertical kick, before any preflight (one function with
    # `kelp info`); the start of a run depends on how it reads the time axis
    az_config = config
    if bool(temporal_interp) != bool(config.numerics.temporal_interp):
        az_config = copy.copy(config)
        az_config.numerics = copy.copy(config.numerics)
        az_config.numerics.temporal_interp = bool(temporal_interp)
    check_az_source(az_config, reader, mesh, ds)
    kh_max = check_kh_source(az_config, reader, mesh, ds)

    # The start values of a property with initial_from: the weight column, read
    # before the positions (a file with the column on some rows only is refused
    # with its lines named) and on a resumed run too (the release fingerprint
    # of the statistics covers it; the property continues from the restart).
    start_weights = _initial_from_weights(config, run_modules)

    # Load initial particle seeds (delayed-release aware: an optional 4th
    # column is the release offset in seconds).  The release STATE is built
    # below, once dt is resolved (release_step = round(release_sec / dt)), and
    # rotated into the mesh frame there — see "Build the initial particle
    # state".
    from .core.release import read_seeds_with_release
    _seed_lon, _seed_lat, _seed_z, _seed_release_sec = read_seeds_with_release(
        config.data.inicloud)
    particle_offset = _resolve_particle_offset(config)
    if verbose:
        print(f"Loaded {_seed_lon.shape[0]} seed location(s) "
              f"from {config.data.inicloud}")
    three_d = bool(getattr(config.mode, "Fdrift3D", False))
    if three_d:
        _check_release_depths(_seed_z, "data.inicloud", continued=continued)

    n_time_total = ds.sizes["time"]

    # -- Time info: auto-detect dt and file_dt, validate --
    file_times, file_dt_detected = extract_time_info(ds)

    # -- time_averaging: warn if not set, apply midpoint shift --
    # A reader that resolves its record times (fesom14), or the stamp
    # options applied at the open (any other reader), already placed each
    # record at the time it represents: no warning, no shift (a set
    # data.time_averaging was refused by _time_option_kwargs).
    # one rule with `kelp info` (readers.resolved_time_averaging,
    # run_record_axis, run_auto_dt), so both resolve the same dt
    time_avg, _assumed = resolved_time_averaging(config)
    if _record_time_mode(config) is not None:
        record_times = _describe_record_times(ds, config.data)
        if record_times is not None:
            print(f"  Record times:      {record_times}")
    for text, category in averaging_warnings(config, ds):
        warnings.warn(text, category, stacklevel=2)

    # the midpoint shift under 'mean'; file_dt: config overrides the
    # auto-detected value (and spaces the records when the axis could not be
    # decoded)
    raw_times = file_times
    file_times, file_dt = run_record_axis(raw_times, file_dt_detected, n_time_total,
                                          time_averaging=time_avg,
                                          file_dt=config.numerics.file_dt,
                                          window=declared_window(ds))
    if (time_avg == "mean" and raw_times is not None
            and (len(raw_times) > 1 or declared_window(ds) is not None)):
        shift_s = float(raw_times[-1] - file_times[-1])
        if verbose:
            print(f"  Time averaging:    mean → shifted to window midpoints "
                  f"(~{shift_s / 86400:.1f} d back)")
    elif verbose and time_avg == "instant":
        print(f"  Time averaging:    instant (no shift)")
    if config.numerics.file_dt is not None and verbose:
        print(f"Using configured file_dt = {file_dt:.1f} s")
    if temporal_interp and file_times is None:
        # fail before any output exists (run_single_realization backstops)
        raise ValueError(
            "temporal_interp: true needs a physical time axis, but the "
            "dataset's 'time' coordinate could not be decoded (missing, an "
            "index 0..N-1 without units, or unparseable); set "
            "numerics.file_dt to declare the snapshot interval, or set "
            "temporal_interp: false")

    # dt: auto-detect from file_dt if not set
    if config.numerics.dt is None:
        auto_dt = run_auto_dt(file_dt, file_times)
        if auto_dt is not None:
            config.numerics.dt = auto_dt
            if verbose:
                print(f"Auto-detected dt = {auto_dt:.1f} s from file time coordinate")
        else:
            raise ValueError(
                "Cannot auto-detect dt from file time coordinate. "
                "Please set numerics.dt (and optionally numerics.file_dt) in the config."
            )

    # -- Summary --
    dt = config.numerics.dt

    # The cycle rule of the run, once: the exact period and seam when the
    # dataset carries averaging windows of unequal length (the stamp
    # options, the FESOM 1.4 reader), else None (the legacy rule; always
    # None under stop).  Discrete mode cannot follow such a seam: refused
    # before any output exists (run_single_realization repeats it).
    cyc = (exact_cycle(ds, file_times, n_time_total)
           if config.time.on_exhausted == "cycle" else None)
    if not temporal_interp:
        _refuse_discrete_exact_cycle(cyc)

    # Discrete mode reads one record per step while the particles move by
    # dt: refuse a dt unlike the record spacing before any output exists
    # (run_single_realization repeats the check for direct callers).  A
    # pure-ice run checks the records each realization reads, cumulatively,
    # in its preflight instead (engine.primary_ice.check_discrete_clock).
    if primary_mask is None:
        _check_discrete_dt(dt, temporal_interp, file_dt, file_times,
                           n_records=n_time_total)

    # A cycle on irregularly spaced records without known averaging windows
    # keeps the legacy period (the span of the records plus the last
    # interval), which is exact only for equally spaced records: warn once.
    if (config.time.on_exhausted == "cycle" and temporal_interp
            and cyc is None and file_times is not None
            and n_time_total >= 3):
        ft = np.asarray(file_times, dtype=np.float64)
        d = np.diff(ft[:n_time_total])
        if not np.allclose(d, d[0], rtol=1e-3, atol=0.0):
            dmin, dmax = d.min(), d.max()
            period = ft[n_time_total - 1] - ft[0] + d[-1]
            warnings.warn(
                "time.on_exhausted: cycle on irregularly spaced records "
                f"({dmin / 86400.0:g}..{dmax / 86400.0:g} d between "
                "records): the forcing period is taken as the span of the "
                f"records plus the last interval ({period / 86400.0:g} d), "
                "which is exact only for equally spaced records. For means "
                "over calendar months or years set data.time_stamp and "
                "data.time_window, so that the period is the sum of the "
                "averaging windows (the FESOM 1.4 reader resolves its "
                "windows from the files)",
                UserWarning,
                stacklevel=2,
            )

    def _fmt_dt(s):
        if s >= 86400 and s % 86400 == 0:
            return f"{s:.0f} s ({s / 86400:.0f} d)"
        if s >= 3600:
            return f"{s:.0f} s ({s / 3600:.1f} h)"
        if s >= 60:
            return f"{s:.0f} s ({s / 60:.0f} min)"
        return f"{s:.0f} s"

    # Compute display file_dt: use detected value, or median from file_times
    display_file_dt = file_dt
    irregular_time = False
    if display_file_dt is None and file_times is not None and len(file_times) > 1:
        diffs = np.diff(file_times)
        display_file_dt = float(np.median(diffs))
        irregular_time = not np.allclose(diffs, diffs[0], rtol=1e-3)

    if display_file_dt:
        label = f"  File time step:    {_fmt_dt(display_file_dt)}"
        if irregular_time:
            label += " (irregular, median)"
        print(label)
    if file_times is not None:
        total_span = file_times[-1] - file_times[0]
        print(f"  File time span:    {_fmt_dt(total_span)}, {n_time_total} steps")
    if temporal_interp:
        print(f"  Tracking dt:       {_fmt_dt(dt)} (temporal interpolation between file steps)")
    else:
        if irregular_time and display_file_dt and abs(dt - display_file_dt) > 0.1:
            print(f"  Tracking dt:       {_fmt_dt(dt)}  NOTE: the file step is irregular; "
                  f"each step reads the next record and moves the particles by dt")
        else:
            print(f"  Tracking dt:       {_fmt_dt(dt)}")

    # -- Resolve start_date if provided --
    sim_time_start = None
    if config.time.start_date is not None:
        start_idx, sim_time_start = _resolve_start_date(
            ds, config.time.start_date, file_times, temporal_interp,
        )
        # duration_days → n_steps (else n_steps / end_time_idx must still be set)
        n_steps = resolve_n_steps(config.time, dt)

        # Print start_date info
        is_exact = (sim_time_start == file_times[start_idx])
        if is_exact:
            msg = f"  start_date:        {config.time.start_date} (exact match, file_idx={start_idx})"
        else:
            # Show bracketing snapshots
            t_before = ds["time"].values[start_idx]
            t_after = ds["time"].values[start_idx + 1] if start_idx + 1 < len(file_times) else "end"
            msg = (f"  start_date:        {config.time.start_date} "
                   f"(between [{start_idx}] {t_before} and [{start_idx+1}] {t_after})")
        print(msg)
        if config.time.duration_days is not None:
            print(f"  duration_days:     {config.time.duration_days} → {n_steps} steps")
    else:
        start_idx, n_steps = resolve_time_params(config.time)

    on_exhausted = config.time.on_exhausted

    if resume_on and int(n_steps) < 1:
        raise ValueError(
            f"resume mode: the run makes {n_steps} step(s) (time.n_steps, or "
            "time.duration_days / numerics.dt); valid: a run of at least one step")

    # Legacy backward compat: if using end_time_idx with backward tracking,
    # start from end_time_idx (old behavior started the loop there)
    if (config.time.start_date is None
            and config.time.n_steps is None and config.time.end_time_idx is not None
            and config.mode.time_dir < 0):
        start_idx = config.time.end_time_idx

    # every realization's start on the records (stop) and on the step grid
    # of a time-interpolated RK run (one function with
    # kelp.statistics.sample_velocity)
    _refuse_run_starts(config, start_idx=start_idx, sim_time_start=sim_time_start,
                       file_times=file_times, n_time_total=n_time_total,
                       on_exhausted=on_exhausted, temporal_interp=temporal_interp,
                       dt=dt, cyc=cyc, n_steps=n_steps)
    if config.data.eddy_velocity is not None:
        from .readers._eddy import refuse_outside_eddy_records
        refuse_outside_eddy_records(config, ds, start_idx=start_idx,
                                    sim_time_start=sim_time_start, file_times=file_times,
                                    n_time_total=n_time_total, temporal_interp=temporal_interp,
                                    dt=dt, cyc=cyc, n_steps=n_steps)

    direction_str = "forward" if config.mode.time_dir >= 0 else "backward"
    print(f"  Tracking steps:    {n_steps} ({direction_str}), start_idx={start_idx}")
    for line in run_lines(config, ds, file_times=file_times, n_time_total=n_time_total,
                          start_idx=start_idx, sim_time_start=sim_time_start, n_steps=n_steps,
                          dt=dt, temporal_interp=temporal_interp, cyc=cyc):
        print(line)
    print(f"  Integrator:        {config.numerics.integrator}")
    if temporal_interp:
        print(f"  Temporal interp:   on")

    # -- Build the initial particle state (delayed/staggered release, TODO 2.5).
    # n_pulses=1 + no release column => trivial schedule => plain seed load
    # (release_step=None), byte-identical to the no-feature path.  Rotation into
    # the mesh frame happens here, on the (possibly replicated) state — one of
    # exactly two user/geographic entry points (run_single_realization treats
    # its init_state as already in-frame).
    from .core.release import (build_release_state, release_clock_origin,
                               release_date_offsets, release_schedule_rows,
                               resolve_max_age_steps)
    # Maximum particle age (time.max_age_days): a whole number of steps of
    # dt, resolved once, refused off the step grid before any output.
    max_age_steps = resolve_max_age_steps(config.time.max_age_days, dt)
    # Release dates (time.release_dates): one pulse per date, each a whole
    # number of steps from the start of global step 0 on the forcing
    # calendar (the record clock origin of realization 0; num_runs > 1 is
    # refused by the configuration), refused before any output.
    release_dates = config.time.release_dates
    release_offsets = _release_date_offsets(
        config, ds, temporal_interp=temporal_interp, sim_time_start=sim_time_start,
        start_idx=start_idx, file_times=file_times, n_time_total=n_time_total,
        dt=dt, n_steps=n_steps)
    init_state = build_release_state(
        _seed_lon, _seed_lat, _seed_z, _seed_release_sec,
        n_pulses=config.time.n_pulses,
        pulse_interval=(0.0 if release_offsets is not None
                        else config.time.pulse_interval),
        dt=dt, start_step_i=0,
        **({"release_offsets": release_offsets}
           if release_offsets is not None else {}))
    # the release depths the modules' preflight sees (context.release_z): of the
    # seeds, on a resumed leg too (the checkpoint holds current depths)
    release_z = (None if run_modules is None
                 else np.array(init_state.z, dtype=np.float64, copy=True))
    if max_age_steps is not None:
        print(f"  Max age:           {float(config.time.max_age_days):g} d = "
              f"{max_age_steps} steps")
    if release_offsets is not None:
        rows = release_schedule_rows(
            n_pulses=len(release_dates), pulse_interval=0.0,
            release_offsets=release_offsets, dt=dt, max_age_steps=max_age_steps)
        print("  Release dates:     " + ", ".join(
            f"{d} (step {row[2]})" for d, row in zip(release_dates, rows)))
    init_state = _maybe_rotate_seeds(init_state, mesh)
    # the seeds against the mesh: one line, and a warning for seeds that cannot
    # start where the file puts them.  A continued run placed them at its first start.
    start_nodes = None
    n_pulses = int(config.time.n_pulses)
    if continued:
        print(seedcheck.unchecked_seeds_line(
            _seed_lon.size, "the run goes on from its checkpoint", n_pulses))
    else:
        windows = (config.numerics.periodic_lon, config.numerics.periodic_lat)
        seeds = seedcheck.check_seeds(
            mesh, _seed_lon, _seed_lat, _seed_z, three_d=three_d, dmin=config.numerics.Dmin,
            periodic_lon=windows[0], periodic_lat=windows[1],
            ceiling=particle_ceiling(config.mode, config.modules, mesh),
            stretch=seedcheck.first_stretch(config, reader, mesh, ds))
        print(seedcheck.seeds_line(seeds, n_pulses))
        for text in seedcheck.seed_warnings(seeds, _seed_lon, _seed_lat, _seed_z):
            warnings.warn(text, UserWarning, stacklevel=2)
        if windows == (None, None):
            start_nodes = np.tile(seeds.nearest, n_pulses)     # the run needs the same search
    # failure_reason: under mode.track_failure_reason, or when the run's modules need reasons
    # (allocate the int8 array on the seed state — every integrator path stamps it,
    # the writer lazily creates the output variable, checkpoints carry it)
    if _resume.effective_track_failure_reason(config, run_modules):
        init_state = init_state.replace(
            failure_reason=np.zeros(init_state.n_particles, dtype=np.int8))
    if init_state.release_step is not None:
        n_total = init_state.n_particles
        n_frozen = int(np.sum(init_state.status == ParticleStatus.NOT_RELEASED))
        print(f"  Delayed release:   {n_total} particles, "
              f"{config.time.n_pulses} pulse(s), {n_frozen} frozen at start")
        if int(init_state.release_step.max()) >= n_steps:
            n_never = int(np.sum(init_state.release_step >= n_steps))
            warnings.warn(
                f"delayed release: {n_never} particle(s) have a release step "
                f">= n_steps ({n_steps}); they never activate in this run "
                f"(all-NaN output).", RuntimeWarning, stacklevel=2)

    # Review finding #5: surface the diffusion configuration in
    # the run summary so users can sanity-check it without parsing the
    # output NetCDF metadata.
    if config.numerics.diffusion.enabled:
        d = config.numerics.diffusion
        composition_resolved = _resolve_composition(
            d, config.numerics.integrator,
        )
        line = (f"  Diffusion:         scheme={d.scheme}, "
                f"composition={composition_resolved}, seed={d.seed}")
        if d.scheme == "uniform":
            line += f", Kh=({d.kh_zonal}, {d.kh_meridional}) m^2/s"
        elif d.scheme == "hastings1970":
            line += f", Kh=var {d.var_kh!r}" if d.var_kh else f", Kh={d.kh_zonal} m^2/s"
        else:
            dres_str = (f"{d.dres_m:.0f} m" if d.dres_m is not None
                        else "auto (mesh-derived)")
            line += f", dres_m={dres_str}"
            if composition_resolved == "split_rk":
                line += f", kh_eval_position={d.kh_eval_position}"
        if (getattr(d, "az_enabled", False)
                and (bool(getattr(d, "var_az", None))
                     or getattr(d, "az_const", 0.0) > 0.0)):
            az_src = (f"var {d.var_az!r}" if getattr(d, "var_az", None)
                      else f"const {d.az_const} m^2/s")
            line += f", Az={az_src}"
            az_n = _az_sub_steps_of(config, run_modules, dt)
            if az_n > 1 or (az_n and d.var_az):
                from .numerics.az_substeps import sub_steps_text
                line += f" in {sub_steps_text(dt, az_n)}"
        print(line)
        if kh_max:
            line, text = kick_size_line(mesh, kh_max, dt)
            print(line)
            if text is not None:
                warnings.warn(text, RuntimeWarning, stacklevel=2)

    # -- Physics modules: the preflight (pure: no file), before any output;
    # its lines go where the diffusion summary went --
    # The start of every realization, once (the shift between realizations
    # applied operation for operation); the module and statistics
    # preflights and the loop read the same list.
    starts = _realization_starts(
        start_idx, sim_time_start, num_runs=config.time.num_runs,
        run_interval=config.time.run_interval, file_times=file_times,
        n_time_total=n_time_total, on_exhausted=on_exhausted, dt=dt, cyc=cyc)
    # every realization preflighted at its own start (its context, constants,
    # guards and attributes), all before any output
    module_seed_columns = None
    module_plans = None
    stream_plans = {}
    bed_map = None
    if run_modules is not None:
        if getattr(run_modules, "bed_map", None) is not None:
            # the map of the bed (only with data.maps), read once for all realizations
            from .engine.maps import info_lines as map_info_lines, load_run_map
            bed_map = load_run_map(config, mesh, run_modules)
            for line in map_info_lines(bed_map, _starting_positions(init_state, mesh),
                                       warn=True):
                print(line)
        # present, with their units, and readable at the start record, before a
        # module's preflight asks for the units
        scalar_units = {}
        if primary_scalars:
            from .engine.preflight import primary_units
            scalar_units = primary_units(run_modules, ds)
            _probe_scalars(reader, ds, mesh, _open_mode(config, extra=primary_scalars),
                           start_idx, n_time_total, list(primary_scalars), **open_water)
        module_plans, module_seed_columns, stream_plans = _preflight_run_modules(
            config, mesh, reader, ds, run_modules, init_state=init_state,
            particle_offset=particle_offset, temporal_interp=temporal_interp,
            starts=starts, file_times=file_times, n_time_total=n_time_total,
            on_exhausted=on_exhausted, cyc=cyc, n_steps=n_steps, dt=dt,
            primary_units=scalar_units, release_z=release_z)

    # -- Scalar sampling setup (TODO 2.4) --
    # Fail fast BEFORE the realization loop: probe-read the requested
    # variables at the resolved start index so a missing or element-based
    # variable surfaces here, not deep inside the first step.  Also build
    # the {name: {units, long_name}} attrs map from the dataset variable
    # attributes (only keys that are present), wired into the writer.
    # ``user_sample_vars`` is what the user asked to WRITE; ``read_vars`` is
    # what we actually READ each step (adds the beaching dry_mask_var when
    # set, which must not leak to output — see below).
    user_sample_vars = list(config.mode.sample_vars or [])
    sample_interp = config.numerics.sample_interp
    sample_var_attrs = {}
    if user_sample_vars:
        # Probe at the start index (clamped into range for cycle/legacy).
        _probe_scalars(reader, ds, mesh, config.mode, start_idx, n_time_total,
                       user_sample_vars, **open_water)
        for name in user_sample_vars:
            attrs = {}
            if name in ds.variables:
                src = ds[name].attrs
                for key in ("units", "long_name"):
                    if key in src:
                        attrs[key] = str(src[key])
            if attrs:
                sample_var_attrs[name] = attrs
        print(f"  Sampling:          {', '.join(user_sample_vars)} "
              f"(method={sample_rule(config)})")

    # the option, layout, periodic-window and rk45 refusals, before any
    # output exists (one function with kelp.statistics.sample_velocity)
    _refuse_run_options(config, reader, mesh, ds, run_modules)
    if config.numerics.uv_interp != "leastsq":
        print(f"  uv_interp:         {config.numerics.uv_interp}")
    if config.numerics.uv_interp == "edge_leastsq":
        # Pre-warm the lazy edge-adjacency table so step 0 doesn't pay
        # the one-time build inside the tracking loop.
        from .core.mesh import build_elem_neighbors
        build_elem_neighbors(mesh)
        print(f"  edge_leastsq_bc:   {config.numerics.edge_leastsq_bc}")

    if config.numerics.elem_search != "local":
        print(f"  elem_search:       {config.numerics.elem_search}")
        # Pre-warm the edge-adjacency table the walk crosses on (lazy,
        # idempotent — a no-op when edge_leastsq already built it) and its tie band.
        from .core.mesh import build_elem_neighbors, build_walk_tie
        build_elem_neighbors(mesh)
        build_walk_tie(mesh)
        # Honest scope note: the walk lives in the unfused paths; the
        # fused leastsq kernels (2D euler/rk2/rk4, 3D euler) keep their
        # grid-hash search and neither consume nor update the carried
        # elements.
        if config.numerics.uv_interp == "leastsq":
            warnings.warn(
                "numerics.elem_search='walk' accelerates only the UNFUSED "
                "integrator paths; with uv_interp='leastsq' the fused "
                "Numba kernels keep the grid-hash search and the carried "
                "elements are neither used nor updated there (they still "
                "serve the unfused 3D RK stages and domain checks; on a "
                "fully-fused run the checkpointed restart_elem stays at "
                "its seed-time value).  Use uv_interp: barycentric or "
                "edge_leastsq to benefit fully.",
                RuntimeWarning, stacklevel=2)

    # -- Beaching setup (TODO 2.2) --
    # Fail fast at startup (spec): use_eta with no ssh/eta variable would
    # silently substitute zeros (FESOM2 reader) and hide all drying; a
    # missing dry_mask_var surfaces here, not deep in the first step.  The
    # dry-mask field is read internally but excluded from output unless the
    # user also lists it in mode.sample_vars.
    read_vars = list(user_sample_vars)
    beach_cfg = config.numerics.beaching
    if beach_cfg is not None and beach_cfg.enabled:
        _refuse_beaching_inputs(config, ds)
        if beach_cfg.dry_mask_var:
            _probe_scalars(reader, ds, mesh, config.mode, start_idx,
                           n_time_total, [beach_cfg.dry_mask_var], **open_water)
            if beach_cfg.dry_mask_var not in read_vars:
                read_vars.append(beach_cfg.dry_mask_var)
        crit_csv = ",".join(beach_cfg.criteria)
        print(f"  Beaching:          criteria=[{crit_csv}], "
              f"depth_min={beach_cfg.depth_min}, use_eta={beach_cfg.use_eta}, "
              f"resuspension={beach_cfg.resuspension}")

    # -- statistics.variables: scalars the statistics read and the run does
    # not read yet.  Probed one by one at the start index before any writer
    # opens, read with every snapshot (read_vars), never written to the
    # trajectories (not in user_sample_vars).  The bytes of one snapshot of
    # each go to the statistics' memory estimate (the run holds two).
    stats_added = _added_read_vars(config)
    shared_cache = _open_shared_cache(
        config, primary_mask,
        **({"ice_thick": primary_thick} if primary_thick is not None else {}),
        **({"primary_scalars": primary_scalars} if primary_scalars else {}))
    if shared_cache is not None:
        resources.callback(shared_cache.close)
    variable_bytes = {}
    if stats_added:
        probe_idx = max(0, min(int(start_idx), n_time_total - 1))
        variable_bytes = _statistics_variable_bytes(
            reader, ds, mesh, config.mode, probe_idx, stats_added, shared_cache,
            open_water=open_water)
        read_vars.extend(stats_added)
    # the scalars the modules read once per step (never written unless
    # mode.sample_vars lists them)
    read_vars.extend(n for n in primary_scalars if n not in read_vars)
    # the concentration of a pure-ice run joins the per-step reads (as the
    # dry mask does); never written unless mode.sample_vars lists it
    # so does the field of the horizontal diffusivity
    kh_vars = () if kh_field(config.numerics.diffusion) is None else (config.numerics.diffusion.var_kh,)
    for name in (*conc_vars, *kh_vars):
        if name not in read_vars:
            read_vars.append(name)

    # -- Resume mode: the run record, then the checkpoint (resume: auto),
    # checked before any output --
    run_rec = None
    resume_from = None
    if resume_on:
        run_rec, resume_from = _resume_prepare(
            config, mesh, dests=resume_dests, output_path=output_path,
            temporal_interp=bool(temporal_interp), time_avg=time_avg,
            configured_dt=configured_dt, init_state=init_state,
            particle_offset=particle_offset, max_age_steps=max_age_steps,
            n_steps=n_steps, starts=starts, dt=dt,
            properties=(run_modules.properties if run_modules is not None else ()))
        if resume_from == "done":
            return []

    # -- In-run statistics (the statistics: section): the set of every
    # realization built and preflighted before the first writer of any
    # realization exists, so a refusal leaves no output.
    stat_sets = stat_dests = None
    if config.statistics is not None:
        # statistics.weights: the fifth seed column, one weight per seed row;
        # a pulsed release repeats the seed set, so its weights are tiled in
        # the order of build_release_state.  Read only when the key is set, and
        # not for a dynamic weight (weights.property), which is the value of a
        # particle property: its start values are checked instead.
        _check_weight_start_values(config, run_modules, init_state, resume_from, start_weights)
        seed_weights = None
        if config.statistics.weights is not None and config.statistics.weights.property is None:
            from .core.release import read_seed_weights
            seed_weights = np.tile(read_seed_weights(config.data.inicloud),
                                   int(config.time.n_pulses))
        seed_pairs = None
        if config.statistics.pairs is not None:
            from .core.release import read_seed_pairs
            seed_pairs = np.tile(read_seed_pairs(config.data.inicloud),
                                 int(config.time.n_pulses))
        ahead = _background_depth(config.numerics)
        resident_records = 2
        if variable_bytes and n_steps > 1 and ahead and _background_reads_safe():
            window = (1 if shared_cache is not None or on_exhausted == "cycle"
                      else config.numerics.prefetch_size)
            resident_records += ahead * window
        stat_sets, stat_dests = _build_run_statistics(
            config, mesh, ds, output_path=output_path, checkpoint_freq=checkpoint_freq,
            init_state=init_state, particle_offset=particle_offset, n_steps=n_steps,
            starts=starts, file_times=file_times, n_time_total=n_time_total,
            on_exhausted=on_exhausted, temporal_interp=temporal_interp, dt=dt,
            particle_weights=seed_weights, particle_pairs=seed_pairs,
            variable_bytes=variable_bytes, resume_from=resume_from,
            shared_cache=shared_cache, resident_records=resident_records,
            seed_columns=(module_seed_columns if start_weights is None else
                          {**(module_seed_columns or {}), 5: start_weights}),
            random_draws=_draws_random_numbers(
                config.numerics, module_plans[0] if module_plans else None,
                column_runs=bool(module_plans) and module_plans[0].plan is not None
                and module_plans[0].plan.column is not None))

    # -- The generated drivers of the physics modules: written after every
    # refusal and the resume check (a refused run and a completed --resume
    # write none), before the resume block removes an old restart --
    generated_folder = None
    if run_modules is not None:
        from .engine.column import build_drivers
        from .engine.preflight import run_folder_of
        # the drivers do not depend on the clock: every realization's plan
        # has realization 0's (checked in preflight_realizations), built once
        generated_folder = build_drivers(
            module_plans[0], run_folder_of(output_path, config.statistics))

    if resume_from is None:
        for path in _resume.replaced_stores(config, output_path):
            print(f"Output: replaces the existing {path}")
    if resume_on:
        if resume_from is None:
            # a fresh start: the partly written restarts and an old restart
            # go now, after every refusal and right before the stores exist
            import os as _os
            _resume.remove_partial_files(resume_dests.restart)
            if _os.path.lexists(resume_dests.restart):
                _os.remove(resume_dests.restart)
                print(f"resume: numerics.resume {config.numerics.resume}; the old "
                      f"checkpoint {resume_dests.restart} was removed; starting at step 0")
            else:
                print(f"resume: no checkpoint at {resume_dests.restart}; starting at step 0")
        else:
            print(f"resume: continuing from {resume_dests.restart} at step "
                  f"{resume_from['start_step_i']} (steps done "
                  f"{resume_from['start_step_i']} of {n_steps})")
        if config.numerics.stop_every is not None:
            se = config.numerics.stop_every
            unit = "step" if se == 1 else "steps"
            b_line = f"resume: stop every {se} {unit}"
            if budget is not None:
                mw = budget.budget_s / 60.0
                b_line += f", wall budget {mw:g} min"
            print(b_line)

    records = []

    for ire in range(config.time.num_runs):
        start_idx, sim_time_start = starts[ire]
        if verbose or config.time.num_runs > 1:
            print(f"Realization {ire + 1}/{config.time.num_runs}")

        # Open writer if output_path given.  statistics.trajectories: the
        # number of trajectories the file holds (None = none: no file; the
        # output path still names the default statistics store)
        writer = None
        n_traj = init_state.n_particles
        if stat_sets is not None:
            n_traj = stat_sets[ire].n_trajectories(particle_offset, init_state.n_particles)
        if output_path is not None and n_traj is not None:
            from .writers import TrajectoryWriter
            out_file = _realization_output_path(output_path, ire,
                                                config.time.num_runs)
            meta = {
                "integrator": config.numerics.integrator,
                "dt": config.numerics.dt,
                "mesh_type": config.mesh.type,
                "time_dir": config.mode.time_dir,
                "start_time_idx": start_idx,
                "n_steps": n_steps,
                # dimensionality stamp: the sharding concat tool needs it
                # to pick the writer-parity backfill for vel_w on an
                # all-dormant shard (2-D: w=None -> writer zeros; 3-D:
                # dormant w is NaN-masked)
                "mode_3d": int(bool(getattr(config.mode, "Fdrift3D",
                                            False))),
                # trajectory-defining settings, ALWAYS stamped so that the
                # sharding concat refuses shards that differ in them
                # (review 2026-09-22, F07) and an output names its engine
                "temporal_interp": int(bool(temporal_interp)),
                "temporal_reconstruction": str(
                    config.numerics.temporal_reconstruction),
                # time_averaging, plus each stamp option that is set (a
                # run without them writes what it wrote before)
                **_time_metadata(config, str(time_avg)),
                "kelp_version": _kelp_version(),
            }
            if layout is not None:
                meta["mesh_layout"] = layout
            metres = getattr(getattr(mesh.sides, "vertical", None), "cell_metres", None)
            if config.mode.Fdrift3D and metres is not None:
                # what a metre means in a partial bottom cell
                meta["partial_cells"] = metres
            if getattr(config.mode, "Fdrift3D", False) and config.numerics.uv_interp != "side":
                meta["w_interp"] = str(config.numerics.w_interp)
                # the file-side W convention and the 2026-09-23 reader
                # contract (readers convert producer W to the internal
                # positive-down depth rate); an output without it was
                # written by an engine that used FESOM/HEALPix W unconverted
                meta["w_positive"] = str(config.mode.w_positive)
                meta["w_contract"] = "reader-converted-2026-09-23"
            elif (config.mode.Fdrift3D and config.mode.w_source != "zero"
                  and not declaration(config.mesh.type).computes_w(config.mesh.options)):
                meta["w_positive"] = str(config.mode.w_positive)    # speeds on the sides, w of the files
            if config.mode.w_source is not None:
                meta["w_source"] = config.mode.w_source
            if config.time.n_pulses > 1:
                # pulsed release replicates the SEED SET — stamped so the
                # sharding concat tool can refuse such stores (per-shard
                # replication reorders particles; 2026-08 review).
                meta["n_pulses"] = int(config.time.n_pulses)
            # the physics modules in run order, ONLY with a modules: section
            # (runs without one carry no new attribute)
            if run_modules is not None:
                meta["modules"] = run_modules.attribute
                # what the sharding concat compares: the canonical settings,
                # and the seeds and realization of the modules' random draws
                meta.update(_module_metadata(
                    module_plans[ire], run_modules,
                    default_seed=int(config.numerics.diffusion.seed),
                    realization_id=ire))
                # the column step's and the modules' own attributes of this
                # realization (their names never collide with the core's:
                # refused in preflight)
                if module_plans[ire].plan is not None:
                    meta.update(module_plans[ire].plan.attributes)
                # a pure-ice run: the core's record of this realization's data
                # decisions (units, frame, clock, wet mask) and of the ice end
                ice_decision = getattr(module_plans[ire], "primary_ice", None)
                if ice_decision is not None:
                    from .engine.primary_ice import ice_attributes
                    ice_module = next((m.module for m in run_modules.modules
                                       if m.name == ice_decision.module), None)
                    meta.update(ice_attributes(ice_decision, config, ice_module,
                                               config.mode.time_dir))
                # the modules whose update_state kernel this backward run skips
                if getattr(run_modules, "frozen_backward", ()):
                    meta["backward_frozen_modules"] = " ".join(run_modules.frozen_backward)
                # the modules whose velocity_add kernels add to the flow, in module order
                # (the integrator family is chosen per step and never persisted)
                _adders = tuple(m.name for m in run_modules.modules
                                if any(k.hook == "velocity_add" for k in m.kernels))
                if _adders:
                    meta["velocity_add_modules"] = " ".join(_adders)
            # the auxiliary streams: each stream's canonical settings (file names, not
            # folders) and its clock (only with data.aux_streams; invariant over the run)
            if stream_plans:
                from .engine.streams import stream_attributes
                meta.update(stream_attributes(stream_plans))
            if config.data.eddy_velocity is not None:
                from .readers._eddy import eddy_velocity_attributes
                meta.update(eddy_velocity_attributes(ds))

            # the maximum age and the release dates ONLY when set (runs
            # without them carry no new attributes); max_age_steps is set by
            # run_single_realization with the expired status flag
            if config.time.max_age_days is not None:
                meta["max_age_days"] = float(config.time.max_age_days)
            if release_dates is not None:
                meta["release_dates"] = ",".join(release_dates)
            if config.numerics.diffusion.enabled:
                d = config.numerics.diffusion
                # Record the *resolved* composition so metadata reflects
                # what actually ran (review finding #6).  E.g. em+Euler
                # with the user leaving composition at its "split"
                # default still runs as "combined".
                composition_meta = _resolve_composition(
                    d, config.numerics.integrator,
                )
                meta.update({
                    "diffusion_enabled": 1,
                    "diffusion_scheme": d.scheme,
                    "diffusion_kh_zonal": d.kh_zonal,
                    "diffusion_kh_meridional": d.kh_meridional,
                    "diffusion_seed": d.seed,
                    "diffusion_realization_id": ire,
                    "diffusion_composition": composition_meta,
                })
                if d.var_kh:
                    meta["diffusion_var_kh"] = d.var_kh
                # Az attrs ONLY when the vertical kick has an actual
                # source (dormant / zero-source files carry no new
                # attrs — byte-identity guarantee).
                if (getattr(d, "az_enabled", False)
                        and (bool(getattr(d, "var_az", None))
                             or getattr(d, "az_const", 0.0) > 0.0)):
                    meta["diffusion_az_enabled"] = 1
                    meta["diffusion_az_const"] = d.az_const
                    if getattr(d, "var_az", None):
                        meta["diffusion_var_az"] = d.var_az
                    # only sub-steps of a run without the column step (which
                    # writes column_n_sub)
                    if _az_sub_steps_of(config, run_modules, dt) > 1:
                        meta["diffusion_az_n_sub"] = _az_sub_steps_of(config, run_modules, dt)
            # Beaching metadata ONLY when enabled (dormant files carry no
            # new attrs — the byte-identity test compares global attrs too).
            if beach_cfg is not None and beach_cfg.enabled:
                b = beach_cfg
                meta.update({
                    "beaching_enabled": 1,
                    "beaching_criteria": ",".join(b.criteria),
                    "beaching_depth_min": b.depth_min,
                    "beaching_use_eta": int(b.use_eta),
                    "beaching_resuspension": b.resuspension,
                    "beaching_seed": (b.seed if b.seed is not None
                                      else config.numerics.diffusion.seed),
                    "beaching_realization_id": ire,
                })
            if config.numerics.integrator == "rk45":
                meta["rk45_tol_m"] = float(
                    getattr(config.numerics, "rk45_tol_m", 1.0))
                if getattr(config.numerics, "rk45_h_min", None) is not None:
                    meta["rk45_h_min"] = float(config.numerics.rk45_h_min)
            # Periodic windows ONLY when set (dormant files carry no new
            # attrs — byte-identity).
            for _pn in ("periodic_lon", "periodic_lat"):
                _pw = getattr(config.numerics, _pn, None)
                if _pw is not None:
                    meta[_pn] = [float(_pw[0]), float(_pw[1])]
            if user_sample_vars and (rule := sample_rule(config)) != "cell value":
                meta["sample_interp"] = rule
            if config.numerics.uv_interp != "leastsq":
                meta["uv_interp"] = config.numerics.uv_interp
            # depth-linear layer u/v ONLY when on (option-off files carry no
            # new attr — byte-identity)
            if _uv_vertical_option(config.mode) == "linear":
                meta["uv_vertical"] = "linear"
            # always stamped (0/1) since the default flipped: an absent attribute
            # means a file written before the guard existed
            meta["exact_nearest"] = 1 if getattr(config.mesh, "exact_nearest", False) else 0
            # the resolved grid-hash cell (degrees) and how it was chosen
            # (occupancy / legacy / explicit): pin grid_hash_cell_size to it
            # to repeat this run exactly
            meta["grid_hash_cell"] = float(mesh._gh_cell_size)
            meta["grid_hash_cell_rule"] = cell_rule_used
            if config.numerics.uv_interp == "edge_leastsq":
                meta["edge_leastsq_bc"] = config.numerics.edge_leastsq_bc
            if config.numerics.elem_search != "local":
                meta["elem_search"] = config.numerics.elem_search
            if getattr(config.numerics, "velocity_float32", False):
                meta["velocity_float32"] = "true"
            if getattr(config.numerics, "prefetch_size", 1) > 1:
                meta["prefetch_size"] = int(config.numerics.prefetch_size)
            # Rotated-frame provenance: output positions are geographic
            # regardless — this attribute documents the run's frame, only
            # present when rotation is on (geographic runs stay byte-
            # identical, the byte-identity test compares global attrs too).
            angles = getattr(mesh, "rotation_angles", None)
            if angles is not None:
                meta["rotation_angles"] = list(angles)
            if stat_sets is not None:
                # thinned selections (every_nth / sample) only: statistics_trajectories and n_particles_run
                meta.update(stat_sets[ire].trajectory_attrs(particle_offset,
                                                            init_state.n_particles))
            if run_rec is not None:
                # resume mode: the run the store belongs to (a resumed job
                # reopens only a store of the same run)
                meta["kelp_run_record"] = run_rec
            writer = TrajectoryWriter(
                out_file, n_traj, metadata=meta,
                sample_var_attrs=sample_var_attrs,
                flush_every=getattr(config.numerics, "output_flush_every", 0),
                # record precision of the store (the writer stamps
                # output_float32); the run itself stays float64
                float32=bool(getattr(config.numerics, "output_float32", False)),
            )
            if resume_from is not None:
                # continue the store at the checkpoint's record count; the
                # last record's label is checked bit for bit (the loop's
                # expression: T_g0 + (n*output_freq)*dt*direction)
                n_rec = int(resume_from["restart"]["n_records"] or 0)
                last_time = None
                if n_rec > 0:
                    last_time = (resume_from["t_g0"]
                                 + (n_rec * max(int(config.numerics.output_freq), 1))
                                 * dt * (1 if config.mode.time_dir >= 0 else -1))
                # a store with records that lacks a written module property
                # is refused here, before reopen truncates or changes it
                writer.reopen(n_rec, run_record=run_rec, last_time=last_time,
                              properties=[spec.name for spec in written_properties(
                                  module_plans[ire].properties
                                  if module_plans is not None else ())])
            else:
                writer.open()
        if resume_from is not None:
            # every check passed: partly written restarts are dropped
            _resume.remove_partial_files(resume_dests.restart)

        call_state, call_start, call_steps, call_g0 = init_state, start_idx, n_steps, 0
        call_wet = None
        if resume_from is not None:
            call_state = resume_from["restart"]["state"]
            call_start, sim_time_start = resume_from["start"]
            call_g0 = int(resume_from["start_step_i"])
            call_steps = n_steps - call_g0
            call_wet = resume_from["restart"]["wet_streak"]
        try:
            rec = run_single_realization(
                mesh=mesh,
                ds=ds,
                reader=reader,
                init_state=call_state,
                mode=config.mode,
                numerics=config.numerics,
                start_time_idx=call_start,
                n_steps=call_steps,
                n_time_total=n_time_total,
                on_exhausted=on_exhausted,
                verbose=verbose,
                shared_cache=shared_cache,
                writer=writer,
                checkpoint_freq=checkpoint_freq,
                temporal_interp=temporal_interp,
                file_times=file_times,
                file_dt=file_dt,
                sim_time_start=sim_time_start,
                realization_id=ire,
                sample_vars=read_vars,
                sample_interp=sample_interp,
                output_sample_vars=user_sample_vars,
                particle_offset=particle_offset,
                stats=(stat_sets[ire] if stat_sets is not None else None),
                restart_path=(resume_dests.restart if resume_on else
                              stat_dests[ire].restart if stat_dests is not None else None),
                max_age_steps=max_age_steps,
                modules=(module_plans[ire] if module_plans is not None else None),
                generated_folder=generated_folder,
                module_seed_columns=module_seed_columns,
                seed_weights=(start_weights if resume_from is None else None),
                start_nodes=(start_nodes if resume_from is None else None),
                **({"aux_streams": stream_plans} if stream_plans else {}),
                **({"bed_map": bed_map} if bed_map is not None else {}),
                **({"start_step_i": call_g0, "start_wet_streak": call_wet,
                    "record_t_g0": resume_from["t_g0"]} if resume_from is not None else {}),
                **({"run_record": run_rec, "budget": budget,
                    "stop_every": config.numerics.stop_every,
                    "stop_flag": stop_flag} if resume_on else {}),
            )
        finally:
            if writer is not None:
                writer.close()

        records.append(rec)
        if stat_sets is not None:
            stat_sets[ire] = None       # a finished set is released before the next one runs

    return records


# ---------------------------------------------------------------------------
# Functional interface (no AppConfig needed)
# ---------------------------------------------------------------------------

def track_particles(
    mesh: Mesh,
    ds,
    reader,
    lon0: np.ndarray,
    lat0: np.ndarray,
    z0: Optional[np.ndarray] = None,
    start_time_idx: int = 0,
    n_steps: Optional[int] = None,
    on_exhausted: str = "stop",
    dt: Optional[float] = 900.0,
    time_dir: float = 1.0,
    integrator: str = "euler",
    output_freq: int = 1,
    mode: Optional[ModeConfig] = None,
    *,
    end_time_idx: Optional[int] = None,
    writer=None,
    checkpoint_freq: int = 0,
    temporal_interp: bool = False,
    file_times: Optional[np.ndarray] = None,
    file_dt: Optional[float] = None,
    w_interp: str = "leastsq",
    uv_interp: str = "leastsq",
    edge_leastsq_bc: str = "freeslip",
    elem_search: Optional[str] = None,
    Dmin: float = 0.5,
    z0b_min: float = 0.1,
    rk45_tol_m: float = 1.0,
    rk45_h_min: Optional[float] = None,
    periodic_lon: Optional[Tuple[float, float]] = None,
    periodic_lat: Optional[Tuple[float, float]] = None,
    diffusion: Optional[DiffusionConfig] = None,
    realization_id: int = 0,
    start_step_i: int = 0,
    exact_nearest: bool = True,
    grid_hash_cell_rule: str = "occupancy",
    sample_vars: Optional[List[str]] = None,
    sample_interp: str = "leastsq",
    particle_offset: int = 0,
    max_age_days: Optional[float] = None,
) -> TrajectoryRecord:
    """Simple functional interface for tracking.

    ``exact_nearest`` (default ``True``, the same default as the config)
    sets the mesh's exact nearest-node anchor guard
    (``core.mesh.set_exact_nearest``) before the run — a mesh from
    ``load_mesh`` carries no flag by itself; pass ``False`` together with
    ``grid_hash_cell_rule="legacy"`` for the pre-guard anchors bit for bit.
    ``grid_hash_cell_rule`` (``"occupancy"``, the config default, or
    ``"legacy"``) is applied right after it through
    ``core.mesh.apply_grid_hash_cell_rule``: an explicitly pinned mesh
    (``set_grid_hash_cell``) is left alone, the same rule and mode on a
    reused mesh reuse the earlier decision, a different one decides afresh.

    Parameters
    ----------
    mesh : Mesh
    ds : xr.Dataset
        Open velocity dataset.  One opened with ``reader.open_dataset``
        carries the raw time stamps: with the stamp options
        (``data.time_stamp`` / ``data.time_window``) of a reader that does
        not resolve its record times, call
        ``readers.apply_time_options(ds, config.data, config.mesh.type)``
        once before (a second call shifts again).  A dataset resolved by
        ``apply_time_options`` or by the FESOM 1.4 reader carries the
        averaging windows (the coordinate ``readers.TIME_WINDOWS``); with
        ``on_exhausted="cycle"`` the forcing period is read from it (the
        sum of the windows when they differ in length, and discrete mode is
        then refused); a dataset without it keeps the legacy period, the
        span of the records plus the last interval, and so does the axis
        synthesised from ``file_dt`` when ``file_times`` is not given.
    reader : reader class
    lon0, lat0 : np.ndarray
        Initial particle positions.
    z0 : np.ndarray or None
    start_time_idx : int
        First file time index.
    n_steps : int or None
        Number of tracking steps.  If None and ``end_time_idx`` is given,
        computes ``n_steps = end_time_idx - start_time_idx``.
        If both are None, defaults to 10.
    on_exhausted : str
        ``"stop"`` or ``"cycle"``.
    dt : float
        Time step (seconds).
    time_dir : float
        Forward (+1) or backward (-1).
    integrator : str
        "euler", "rk2", "rk4", or "rk45" (adaptive; tune with
        ``rk45_tol_m`` / ``rk45_h_min``).
    output_freq : int
        Output every output_freq steps.
    mode : ModeConfig or None
        Defaults to 2D forward.  Carries ``mode.uv_vertical`` and
        ``mode.max_levels`` to ``run_single_realization``.
    end_time_idx : int or None
        Legacy parameter.
    writer : TrajectoryWriter or None
        Optional streaming writer.
    checkpoint_freq : int
        Checkpoint interval (steps).
    temporal_interp : bool
        Enable temporal velocity interpolation.
    file_times : np.ndarray or None
        File time coordinate in seconds (for temporal_interp).
    file_dt : float or None
        File time step in seconds (for temporal_interp).
    w_interp : str
        Horizontal interpolation method for the vertical velocity W
        (``"nearest" | "leastsq" | "barycentric" | "idw"``); 3D only.
    uv_interp : str
        Horizontal u/v interpolation method: ``"leastsq"`` (element-centre
        least-squares, the Fortran-parity default), ``"barycentric"``
        (vertex blend) or ``"edge_leastsq"`` (containing element + its
        edge-sharing neighbors, FESOM-style).  Node-based velocity fields
        require ``"barycentric"``.
    edge_leastsq_bc : str
        Boundary ghost value for ``"edge_leastsq"``: ``"freeslip"``
        (default) or ``"noslip"``.  Ignored by the other methods.
    elem_search : str or None
        Containing-element search strategy: ``"local"`` (per-step
        nearest-node scan) or ``"walk"`` (search once at release,
        then cross edges incrementally; identical results, unfused paths
        only).  None: ``"walk"`` on a mesh with velocities on the cell
        sides, else ``"local"``.
    Dmin : float
        Minimum water depth placeholder for vertical-coordinate backends.
    z0b_min : float
        Bottom roughness length placeholder for vertical-coordinate backends.
    periodic_lon, periodic_lat : (lo, hi) or None
        Periodic fold windows for idealized channel domains (see
        ``numerics.periodic_lon`` in docs/configuration.md — the
        ghost-band mesh contract applies).
    sample_vars : list of str or None
        Node-based dataset variable names to sample at record points
        (forwarded to ``run_single_realization``).  ``None``/empty →
        dormant (no sampling).
    sample_interp : str
        Horizontal interpolation method for scalar sampling.
    max_age_days : float or None
        Maximum particle age (``time.max_age_days``), resolved with ``dt``
        to a whole number of steps (refused otherwise) and passed on as
        ``max_age_steps``.  ``None`` (default): no maximum age.

    Notes
    -----
    Beaching rides on ``NumericsConfig.beaching`` and is resolved inside
    ``run_single_realization``.  The two startup guards still apply here:
    ``use_eta=true`` without an ssh/eta/zos variable, and ``dry_mask_var``
    set without the variable in ``sample_vars``, both raise ``ValueError``
    (safe-by-raise — not silently ignored).  ``dry_mask_var`` in particular
    needs the ``run_tracking`` wiring to build the internal read list, so
    drive a dry-mask run through ``run_tracking`` rather than this
    functional shortcut.

    Returns
    -------
    TrajectoryRecord
    """
    # Resolve n_steps
    _legacy_end = False
    if n_steps is None:
        if end_time_idx is not None:
            # end - start, as config.resolve_time_params (was + 1 here)
            n_steps = end_time_idx - start_time_idx
            _legacy_end = True
        else:
            n_steps = 10

    if hasattr(mesh, "metadata"):          # a stub mesh in unit tests carries none
        from .core.mesh import set_exact_nearest, apply_grid_hash_cell_rule
        set_exact_nearest(mesh, bool(exact_nearest))
        if getattr(mesh, "_gh_offsets", None) is not None:
            apply_grid_hash_cell_rule(mesh, grid_hash_cell_rule)

    if mode is not None and mode.Fdrift3D and z0 is not None:
        _check_release_depths(z0, "z0")
    init_state = make_state(lon0, lat0, z0)
    # USER/geographic seeds enter the rotated frame here (no-op on a
    # geographic mesh) — the second of the two user/geographic entry
    # points (see _maybe_rotate_seeds).
    init_state = _maybe_rotate_seeds(init_state, mesh)
    if mode is None:
        mode = ModeConfig(Fdrift2D=True, Fdrift3D=False, time_dir=time_dir)

    # Legacy: backward tracking started from end_time_idx
    actual_start = start_time_idx
    if _legacy_end and mode.time_dir < 0:
        actual_start = end_time_idx

    numerics_kwargs = dict(
        dt=dt, integrator=integrator, output_freq=output_freq,
        w_interp=w_interp, uv_interp=uv_interp,
        edge_leastsq_bc=edge_leastsq_bc, elem_search=elem_search,
        Dmin=Dmin, z0b_min=z0b_min,
        rk45_tol_m=rk45_tol_m, rk45_h_min=rk45_h_min,
        periodic_lon=periodic_lon, periodic_lat=periodic_lat,
    )
    if diffusion is not None:
        numerics_kwargs["diffusion"] = diffusion
    numerics = NumericsConfig(**numerics_kwargs)
    from .core.release import resolve_max_age_steps
    max_age_steps = resolve_max_age_steps(max_age_days, dt)
    return run_single_realization(
        mesh, ds, reader, init_state, mode, numerics,
        start_time_idx=actual_start,
        n_steps=n_steps,
        on_exhausted=on_exhausted,
        writer=writer,
        checkpoint_freq=checkpoint_freq,
        temporal_interp=temporal_interp,
        file_times=file_times,
        file_dt=file_dt,
        realization_id=realization_id,
        start_step_i=start_step_i,
        sample_vars=sample_vars,
        sample_interp=sample_interp,
        particle_offset=particle_offset,
        max_age_steps=max_age_steps,
    )


__all__ = [
    "TrajectoryRecord",
    "run_single_realization",
    "run_tracking",
    "track_particles",
]
