"""The statistics set of one realization: build, preflight, begin, update.

``build_statistics_set`` turns the ``statistics:`` section into a
:class:`StatisticsSet`: the resolved inputs (shared by every realization of a
run), one item per configured item, and the configuration refusals.
``StatisticsSet.preflight`` makes every statistics check of a call before
anything is written and keeps a light :class:`~kelp.statistics.base.RunPlan`;
``begin`` (called by the step loop) builds the working context from the plan,
starts the items and creates the statistics store; ``update`` (once per
executed step) hands every item one :class:`~kelp.statistics.base.StepView`
and moves the item's event rows to the store; ``commit`` writes a generation
of the store and ``retire_previous`` removes the generation before it.

Nothing here is imported by a run without a ``statistics:`` section.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from . import clock as _clock
from .base import (ITEM_TYPES, Accumulator, DenseArray, ResolvedInputs, RunContext, RunPlan,
                   StateArray, Statistic, StepView, check_headroom)
from .clock import AgeBins, StatsClock
from .config import StatisticsConfig, TrajectorySelection, resolve_destination
from .grids import DepthBins, build_grid, input_sha256, label_layer, load_labels
from .lines import build_line_set, load_lines
from .store import STORE_FORMAT, EventStream, StatisticsStore

__all__ = ["resolve_inputs", "StatisticsSet", "build_statistics_set"]

#: Rough size of a plan's scalars and containers, added to its arrays.
_PLAN_OVERHEAD_BYTES = 1024
#: The row columns that can order the rows of one particle before the step
#: (an item's ``row_subkey`` attribute wins), in this order of preference.
_SUBKEY_COLUMNS = ("line", "field", "region")


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def _json_sha256(obj: Any) -> str:
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=list)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _array_bytes(obj: Any) -> int:
    """Bytes of the numpy arrays among an object's attributes (one level, plus
    the fields of a named tuple attribute)."""
    total = 0
    attrs = getattr(obj, "__dict__", {})
    for v in attrs.values():
        if isinstance(v, np.ndarray):
            total += v.nbytes
        elif isinstance(v, tuple) and hasattr(v, "_fields"):
            total += sum(x.nbytes for x in v if isinstance(x, np.ndarray))
    return total


def resolve_inputs(stats: StatisticsConfig) -> ResolvedInputs:
    """Decode the inputs of a statistics section once.

    Grids, labels (read from their files or rasterised from boxes and
    polygons), depth bins, age bins, the window definitions, the line set of
    every ``crossings`` item, and the provenance (SHA-256) of each input.

    Parameters
    ----------
    stats : StatisticsConfig

    Returns
    -------
    ResolvedInputs
        Immutable; meant to be shared by the sets of all realizations.
    """
    grids = {n: build_grid(s) for n, s in stats.grids.items()}
    labels = {n: load_labels(s, grids[s.grid]) for n, s in stats.labels.items()}
    depth_bins = {n: DepthBins(n, e) for n, e in stats.depth_bins.items()}
    age_bins = {n: AgeBins.from_spec(s) for n, s in stats.age_bins.items()}
    line_sets = {}
    provenance: Dict[str, dict] = {}
    for n, s in stats.grids.items():
        if s.file is not None:
            provenance[f"grids.{n}"] = {"sha256": input_sha256(s.file), "grid": n, "path": s.file}
    for n, s in stats.labels.items():
        path = s.file if s.file is not None else s.polygons
        sha = (input_sha256(path) if path is not None
               else _json_sha256([[name, list(box)] for name, box in s.boxes]))
        provenance[f"labels.{n}"] = {"sha256": sha, "grid": s.grid, "path": path}
    for it in stats.items:
        if it.type != "crossings":
            continue
        spec = it.options["lines"]
        line_sets[it.name] = build_line_set(load_lines(spec),
                                            max_piece_km=float(it.options["max_piece_km"]))
        path = spec.get("file")
        sha = input_sha256(path) if path is not None else _json_sha256(spec["inline"])
        provenance[f"lines.{it.name}"] = {"sha256": sha, "grid": None, "path": path}
    nbytes = (sum(_array_bytes(g) for g in grids.values())
              + sum(lab._ext.nbytes for lab in labels.values())
              + sum(d.edges.nbytes for d in depth_bins.values())
              + sum(_array_bytes(ls) for ls in line_sets.values()))
    return ResolvedInputs(grids=grids, labels=labels, depth_bins=depth_bins, age_bins=age_bins,
                          window_specs=dict(stats.windows), line_sets=line_sets,
                          provenance=provenance, nbytes=nbytes)


# ---------------------------------------------------------------------------
# Per-particle keys
# ---------------------------------------------------------------------------

def _release_positions(state, mesh, numerics) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Geographic release positions of a state before its run.

    The state's ``release_lon/lat/z`` when set; else its positions after the
    run's own initial periodic fold (``tracking._apply_periodic_wrap`` with
    ``include_dormant=True``).  Rotated meshes: un-rotated with
    ``core.rotation.unrotate_lonlat``.
    """
    if state.release_lon is not None:
        lon, lat = state.release_lon, state.release_lat
        z = state.release_z if state.release_z is not None else state.z
    else:
        from ..tracking import _apply_periodic_wrap
        folded = _apply_periodic_wrap(state, mesh, getattr(numerics, "periodic_lon", None),
                                      getattr(numerics, "periodic_lat", None),
                                      include_dormant=True)
        lon, lat, z = folded.lon, folded.lat, folded.z
    angles = getattr(mesh, "rotation_angles", None)
    if angles is not None:
        from ..core.rotation import euler_matrix, unrotate_lonlat
        lon, lat = unrotate_lonlat(lon, lat, euler_matrix(*angles))
    return np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64), \
        np.asarray(z, dtype=np.float64)


def _particle_keys(state, mesh, cfg: StatisticsConfig, inputs: ResolvedInputs,
                   clock: StatsClock, *, numerics=None
                   ) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[Dict[str, np.ndarray]]]:
    """``(release_step, cohort, cohort_table)`` of a state before its run.

    ``release_step`` is int64 ``max(r, 0)`` (0 without release steps); the
    cohort index (int32, -1: none) and the table follow
    ``clock.cohort_table`` from the release step, the release depth and the
    release label (``Labels.at(grid.cell_of(lon, lat))[layer]`` of the
    geographic release position, see :func:`_release_positions`).  Without
    ``statistics.cohorts`` both are None.  ``numerics`` gives the periodic
    windows of the initial fold.
    """
    n = state.n_particles
    if state.release_step is None:
        release_step = np.zeros(n, dtype=np.int64)
    else:
        release_step = np.maximum(np.asarray(state.release_step, dtype=np.int64), 0)
    spec = cfg.cohorts
    if spec is None:
        return release_step, None, None
    by = set(spec.by)
    release_z = release_label = None
    if "release_depth" in by or "release_label" in by:
        lon, lat, z = _release_positions(state, mesh, numerics)
        if "release_depth" in by:
            release_z = z
        if "release_label" in by:
            rl = spec.release_label
            labels = inputs.labels[rl.labels]
            layer = label_layer(labels.n_layers, rl.layer, "statistics.cohorts.release_label.layer")
            cell = inputs.grids[labels.grid].cell_of(lon, lat)
            release_label = labels.at(cell)[layer]
    index, table = _clock.cohort_table(release_step, release_z, release_label, spec, clock)
    return release_step, index, table


def _row_subkey(item: Statistic, columns: Dict[str, np.dtype]) -> str:
    """The column that orders an item's rows of one particle before the step:
    the item's ``row_subkey`` attribute, else the first of ``line``, ``field``,
    ``region`` among its columns."""
    key = getattr(item, "row_subkey", None)
    if key is None:
        key = next((c for c in _SUBKEY_COLUMNS if c in columns), None)
    if key is None:
        raise ValueError(f"statistics item {item.name!r}: its rows have no subkey column "
                         f"(one of {', '.join(_SUBKEY_COLUMNS)}); columns: "
                         f"{', '.join(columns)}")
    return str(key)


def _window_definition(w) -> Dict[str, Any]:
    """What rebuilds the windows of a snapshot's ``window`` coordinate: the
    definition's name, its kind and, for fixed windows, the origin (seconds on
    the clock axis) and the width in days."""
    return {"name": w.name, "kind": w.kind,
            "origin": None if w.origin is None else float(w.origin),
            "every_days": None if w.every_days is None else float(w.every_days)}


def _tables_equal(a: Optional[Dict[str, np.ndarray]], b: Optional[Dict[str, np.ndarray]]) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if list(a) != list(b):
        return False
    return all(np.asarray(a[k]).dtype == np.asarray(b[k]).dtype
               and np.array_equal(a[k], b[k]) for k in a)


# ---------------------------------------------------------------------------
# The set
# ---------------------------------------------------------------------------

class StatisticsSet:
    """The statistics items of one realization and their per-call state.

    Attributes
    ----------
    cfg : StatisticsConfig
    inputs : ResolvedInputs
    store_path : str or None
        The statistics store of this realization.
    trajectories : TrajectorySelection
    plan : RunPlan or None
        Set by :meth:`preflight` (light: no per-particle array).
    ctx : RunContext or None
        Set by :meth:`begin`: the working set of the running call.
    restart : dict or None
        The statistics restart state of a resumed run, as given.
    store : StatisticsStore or None
        Created by :meth:`begin` at :attr:`store_path` (None without a path:
        nothing is written, and the items keep their event rows).
    generation : int
        The last generation :meth:`commit` wrote (0: none yet).
    """

    def __init__(self, cfg: StatisticsConfig, inputs: ResolvedInputs,
                 items: Dict[str, Statistic], *, store_path: Optional[str], n_particles: int,
                 particle_offset: int, planned_steps: int, start_step_i: int,
                 realization_id: int, temporal_interp: Optional[bool],
                 restart: Optional[dict]) -> None:
        self.cfg = cfg
        self.inputs = inputs
        self.store_path = store_path
        self.trajectories: TrajectorySelection = cfg.trajectories
        self.plan: Optional[RunPlan] = None
        self.ctx: Optional[RunContext] = None
        self.restart = restart
        self.n_particles = int(n_particles)
        self.particle_offset = int(particle_offset)
        self.planned_steps = int(planned_steps)
        self.start_step_i = int(start_step_i)
        self.realization_id = int(realization_id)
        self.temporal_interp = temporal_interp
        self._items = items
        self._R: Optional[np.ndarray] = None
        self.store: Optional[StatisticsStore] = None
        self._streams: Dict[str, EventStream] = {}
        self.generation = 0
        self._to_retire: Optional[int] = None

    def item(self, name: str) -> Statistic:
        """The item called ``name``."""
        try:
            return self._items[name]
        except KeyError:
            raise KeyError(f"no statistics item {name!r}; items: "
                           f"{', '.join(self._items)}") from None

    # -- preflight ---------------------------------------------------------

    def _check_call(self, state, particle_offset: int, realization_id: int) -> None:
        if self.trajectories.kind != "all":
            raise NotImplementedError(
                f"statistics.trajectories: {self.trajectories.kind} is not available yet; "
                "valid: all")
        if state.n_particles != self.n_particles:
            raise ValueError(f"statistics: the call has {state.n_particles} particles, the "
                             f"statistics set was built for {self.n_particles}")
        if int(particle_offset) != self.particle_offset:
            raise ValueError(f"statistics: the call's particle_offset {int(particle_offset)} "
                             f"differs from the set's {self.particle_offset}")
        if int(realization_id) != self.realization_id:
            raise ValueError(f"statistics: the call's realization {int(realization_id)} "
                             f"differs from the set's {self.realization_id}")

    @staticmethod
    def _call_origin(*, ds, sim_time_start, start_time_idx, file_times, n_time_total,
                     on_exhausted, temporal_interp, dt, direction, start_step_i
                     ) -> Tuple[float, Optional[Tuple[str, str]]]:
        """The origin ``t_g0`` and the epoch of a fresh call, by the rules of
        ``run_single_realization`` (record times, initial ``sim_time``,
        ``tracking._record_clock_origin``)."""
        from .. import tracking as _tr
        from ..readers import exact_cycle, extract_time_info, time_axis_epoch

        n_time_total = int(n_time_total)
        ft = file_times
        if temporal_interp and ft is None:
            ft, _ = extract_time_info(ds)
        if ft is not None and len(ft) > n_time_total:
            ft = np.asarray(ft)[:n_time_total]
        chk = ft
        if not temporal_interp and ft is None:
            ax, _ = extract_time_info(ds)
            if ax is not None:
                chk = ax
        use_tinterp = bool(temporal_interp) and ft is not None
        sim_time = None
        if use_tinterp:
            if sim_time_start is not None:
                sim_time = sim_time_start
            elif 0 <= start_time_idx < n_time_total:
                sim_time = ft[start_time_idx]
            elif on_exhausted == "cycle":
                cyc = exact_cycle(ds, chk, n_time_total)
                sim_time = _tr._index_to_sim_time(start_time_idx, ft, n_time_total,
                                                  on_exhausted, dt=dt, cycle=cyc)
            else:
                raise ValueError(
                    f"start_time_idx {start_time_idx} is outside the records "
                    f"[0, {n_time_total}) of the forcing (on_exhausted: stop); "
                    "start on a record, or set on_exhausted: cycle")
        axis = ft if ft is not None else chk
        if axis is not None and len(axis) > n_time_total:
            axis = axis[:n_time_total]
        t_g0, on_axis = _tr._record_clock_origin(
            use_tinterp=use_tinterp, sim_time=sim_time, start_time_idx=int(start_time_idx),
            axis=axis, n_time_total=n_time_total, on_exhausted=on_exhausted, dt=dt,
            direction=direction, start_step_i=start_step_i)
        return float(t_g0), (time_axis_epoch(ds) if on_axis else None)

    def _make_plan(self, *, clock: StatsClock, state, mesh, mode, numerics, start_step_i: int,
                   n_steps: int) -> RunPlan:
        """Steps 2-6 of :meth:`preflight` on a resolved clock."""
        start_step_i, n_steps = int(start_step_i), int(n_steps)
        if start_step_i > 0 and self.restart is None:
            raise ValueError(
                f"statistics: the call resumes at global step {start_step_i} but no "
                "statistics restart state was given (restart); the counts of the steps "
                "before it would be lost; valid: resume with the statistics restart file "
                "of the interrupted run, or start at step 0")
        if self.restart is not None:
            raise NotImplementedError("statistics: resuming from a statistics restart is "
                                      "not available yet")
        cfg, inputs = self.cfg, self.inputs
        three_d = bool(getattr(mode, "Fdrift3D", False))
        track_reason = getattr(state, "failure_reason", None) is not None
        # 2. the leg's windows
        g_first, g_last = start_step_i, start_step_i + n_steps - 1
        windows = {name: _clock.resolve_windows(spec, clock, g_first, g_last)
                   for name, spec in inputs.window_specs.items()}
        # 3. the sampling phases
        phases: Dict[str, int] = {}
        for i, (name, item) in enumerate(self._items.items()):
            ss = item.sample_spec()
            if ss is None or int(ss[0]) <= 1:
                continue
            every, origin = int(ss[0]), ss[1]
            path = f"statistics.items[{i}]"
            if origin is None:
                origin_s = 0.0
            elif isinstance(origin, str):
                origin_s = _clock._origin_seconds(origin, clock, f"{path}.every_steps_origin")
            else:
                origin_s = float(origin)
            try:
                phases[name] = _clock.sample_phase(clock, every, origin_s)
            except ValueError as exc:
                raise ValueError(f"{path}.{exc}") from None
        # labels referenced with a layer: the layer exists
        for i, spec in enumerate(cfg.items):
            area = spec.options.get("area") if spec.type == "horizon_crossings" else None
            if area and area.get("labels") is not None:
                label_layer(inputs.labels[area["labels"]].n_layers, area.get("layer"),
                            f"statistics.items[{i}].area.layer")
        # 4. the cohort table
        release_step, cohort, table = _particle_keys(state, mesh, cfg, inputs, clock,
                                                     numerics=numerics)
        del release_step, cohort                        # the plan keeps the table only
        if table is not None:                           # columns that own their data
            table = {k: (v if v.base is None else v.copy()) for k, v in table.items()}
        # 5. shapes and bytes
        shapes = {name: item.shapes(windows=windows, cohort_table=table, three_d=three_d,
                                    track_reason=track_reason)
                  for name, item in self._items.items()}
        p = self.n_particles
        dense = sum(math.prod(int(x) for x in shape) * 8        # Python ints: no wrap
                    for item_shapes in shapes.values() for _dims, shape in item_shapes.values())
        nbytes_working = (dense + sum(item.state_bytes(p) for item in self._items.values())
                          + 8 * p + (4 * p if cfg.cohorts is not None else 0)
                          + (48 * p if getattr(mesh, "rotation_angles", None) is not None
                             else 0))
        nbytes_plan = (_PLAN_OVERHEAD_BYTES
                       + sum(w.keys.nbytes + w.start.nbytes + w.end.nbytes
                             for w in windows.values())
                       + (sum(np.asarray(v).nbytes for v in table.values()) if table else 0))
        # 6. headroom
        accs: List[Tuple[str, Accumulator]] = [(name, acc) for name, item in self._items.items()
                                               for acc in item.accumulators()]
        scope = cfg.headroom or {"particles": self.n_particles, "steps": self.planned_steps}
        check_headroom(accs, run_particles=self.n_particles, run_steps=self.planned_steps,
                       scope_particles=scope["particles"], scope_steps=scope["steps"])
        return RunPlan(clock=clock, start_step=start_step_i, n_steps=n_steps,
                       planned_steps=self.planned_steps, three_d=three_d,
                       track_reason=track_reason, windows=windows, phases=phases,
                       cohort_table=table, shapes=shapes, nbytes_working=int(nbytes_working),
                       nbytes_plan=int(nbytes_plan))

    def preflight(self, *, state, mesh, mode, numerics, ds, sim_time_start: Optional[float],
                  start_time_idx: int, file_times, n_time_total: int, on_exhausted: str,
                  temporal_interp: bool, dt: float, direction: int, start_step_i: int,
                  n_steps: int, particle_offset: int, realization_id: int) -> None:
        """Make every statistics check of a call before anything is written.

        In this order: the clock (the origin and epoch the step loop will use
        for the call), the leg's windows (calendar windows need a calendar
        axis), the sampling phase of every item that samples every N > 1
        steps, the cohort table (from the state before the run), the item
        shapes and byte counts, and the int64 headroom.  The result is kept
        in :attr:`plan`; no array of particle length is retained.  The checks
        of the run that are not statistics checks stay in the run.

        Raises
        ------
        ValueError
            A refused call (the message names the key).
        NotImplementedError
            ``trajectories`` other than ``all``; a resume from a statistics
            restart (both not available yet).
        """
        self.plan = None
        self._check_call(state, particle_offset, realization_id)
        t_g0, epoch = self._call_origin(
            ds=ds, sim_time_start=sim_time_start, start_time_idx=start_time_idx,
            file_times=file_times, n_time_total=n_time_total, on_exhausted=on_exhausted,
            temporal_interp=temporal_interp, dt=float(dt), direction=int(direction),
            start_step_i=int(start_step_i))
        clock = StatsClock(t_g0=t_g0, dt=float(dt), direction=int(direction),
                           units=None if epoch is None else epoch[0],
                           calendar=None if epoch is None else epoch[1])
        self.plan = self._make_plan(clock=clock, state=state, mesh=mesh, mode=mode,
                                    numerics=numerics, start_step_i=start_step_i,
                                    n_steps=n_steps)

    # -- begin -------------------------------------------------------------

    def begin(self, *, mesh, state, mode, numerics, t_g0: float, on_axis: bool,
              epoch: Optional[Tuple[str, str]], dt: float, direction: int, start_step_i: int,
              n_steps: int, particle_offset: int, realization_id: int) -> None:
        """Build the working context of the call from the plan and start the items.

        Called by ``run_single_realization`` once its record clock origin is
        known.  Without a :meth:`preflight` for this set the plan is made
        here first, from the loop's own origin and epoch.  Then it asserts
        that the loop's origin is bit-identical to the plan's and that the
        cohort table of the state equals the plan's (``RuntimeError``
        otherwise: preflight was made for another call), builds the
        :class:`~kelp.statistics.base.RunContext`, calls every item's
        ``start`` and creates the store at :attr:`store_path` (an existing
        tree there is replaced; no store without a path), with one row
        stream per item that logs rows.  It makes no refusal of its own.
        """
        t_g0 = float(t_g0)
        if self.plan is None:
            self._check_call(state, particle_offset, realization_id)
            ep = epoch if on_axis else None
            clock = StatsClock(t_g0=t_g0, dt=float(dt), direction=int(direction),
                               units=None if ep is None else ep[0],
                               calendar=None if ep is None else ep[1])
            self.plan = self._make_plan(clock=clock, state=state, mesh=mesh, mode=mode,
                                        numerics=numerics, start_step_i=start_step_i,
                                        n_steps=n_steps)
        plan = self.plan
        clock = plan.clock
        if float.hex(t_g0) != float.hex(clock.t_g0):           # bit for bit (-0.0 too)
            raise RuntimeError(
                f"statistics: the step loop's record clock origin t_g0 = {float.hex(t_g0)} "
                f"differs from the one preflight computed for this call, "
                f"{float.hex(clock.t_g0)}; preflight was made for another call")
        plan_epoch = (clock.units, clock.calendar) if clock.has_calendar else None
        call_epoch = tuple(epoch) if (on_axis and epoch is not None) else None
        mismatch = [what for what, a, b in (
            ("dt", float(dt), clock.dt), ("direction", int(direction), clock.direction),
            ("start_step_i", int(start_step_i), plan.start_step),
            ("n_steps", int(n_steps), plan.n_steps), ("epoch", call_epoch, plan_epoch),
            ("n_particles", state.n_particles, self.n_particles),
            ("particle_offset", int(particle_offset), self.particle_offset),
            ("realization_id", int(realization_id), self.realization_id),
            ("three_d", bool(getattr(mode, "Fdrift3D", False)), plan.three_d),
            ("track_reason", getattr(state, "failure_reason", None) is not None,
             plan.track_reason)) if a != b]
        if mismatch:
            raise RuntimeError(f"statistics: the call differs from the one preflight was made "
                               f"for in {', '.join(mismatch)}")
        release_step, cohort, table = _particle_keys(state, mesh, self.cfg, self.inputs, clock,
                                                     numerics=numerics)
        if not _tables_equal(table, plan.cohort_table):
            raise RuntimeError(
                "statistics: the cohort table of the call's particles differs from the cohort "
                "table preflight computed for it; preflight was made for another state")
        angles = getattr(mesh, "rotation_angles", None)
        if angles is not None:
            from ..core.rotation import euler_matrix
            self._R = euler_matrix(*angles)
        else:
            self._R = None
        self.ctx = RunContext(
            clock=clock, n_particles=self.n_particles, particle_offset=self.particle_offset,
            start_step=plan.start_step, n_steps=plan.n_steps, planned_steps=plan.planned_steps,
            three_d=plan.three_d, track_reason=plan.track_reason, release_step=release_step,
            cohort=cohort, cohort_table=plan.cohort_table, windows=plan.windows,
            inputs=self.inputs)
        for item in self._items.values():
            item.start(self.ctx, None)
        self.generation = 0
        self._to_retire = None
        self._streams = {}
        self.store = None
        if self.store_path is not None:
            self.store = StatisticsStore.create(self.store_path, self._root_attrs())
            for name, item in self._items.items():
                cols = item.stream_columns()
                if cols is not None:
                    self._streams[name] = self.store.stream(name, cols,
                                                            _row_subkey(item, cols))

    def _root_attrs(self) -> Dict[str, Any]:
        """The root attributes of the store (``kelp_statistics_format`` and
        ``store_uuid`` are added by the store)."""
        from .. import __version__

        ctx, cfg = self.ctx, self.cfg
        scope = cfg.headroom or {"particles": self.n_particles, "steps": self.planned_steps}
        attrs: Dict[str, Any] = {
            "statistics_config": cfg.text,
            "input_provenance": json.dumps(dict(self.inputs.provenance), sort_keys=True,
                                           separators=(",", ":")),
        }
        attrs.update(ctx.clock.to_attrs())
        attrs.update({
            "job": int(cfg.job),
            "realization": self.realization_id,
            "particle_offset": self.particle_offset,
            "n_particles": self.n_particles,
            "particle_range": [self.particle_offset, self.particle_offset + self.n_particles],
            "leg_first_step": int(ctx.start_step),
            "planned_steps": self.planned_steps,
            "headroom_scope": [int(scope["particles"]), int(scope["steps"])],
            "kelp_version": __version__,
        })
        return attrs

    # -- update ------------------------------------------------------------

    def update(self, prev_state, state, g: int) -> None:
        """Hand every item the view of global step ``g``.

        ``prev_state`` is the state before the step (after its release
        activation), ``state`` the state after the step, the periodic fold
        and the beaching hook.  Rotated meshes: both positions are converted
        to geographic with ``core.rotation.unrotate_lonlat``.  Nothing is
        written into either state.  With a store, the event rows of the
        step are taken from the items and appended to their streams.
        """
        if self._R is not None:
            from ..core.rotation import unrotate_lonlat
            lon0, lat0 = unrotate_lonlat(prev_state.lon, prev_state.lat, self._R)
            lon1, lat1 = unrotate_lonlat(state.lon, state.lat, self._R)
        else:
            lon0, lat0, lon1, lat1 = prev_state.lon, prev_state.lat, state.lon, state.lat
        view = StepView(g, self.ctx, prev_state, state, lon0, lat0, lon1, lat1)
        for item in self._items.values():
            item.update(view)
        self._take_rows()

    def _take_rows(self) -> None:
        """Move the items' event rows to their streams (with a store only)."""
        for name, stream in self._streams.items():
            rows = self._items[name].take_rows()
            if rows is not None:
                stream.append(rows)

    # -- commit ------------------------------------------------------------

    def _coverage(self, name: str, item: Statistic, g_first: int, g_last: int) -> _clock.Coverage:
        ss = item.sample_spec()
        every = int(ss[0]) if ss is not None else 1
        phase = int(self.plan.phases.get(name, 0)) if every > 1 else 0
        last = item.attrs().get("last_counted_g")
        return _clock.Coverage(g_first=g_first, g_last=g_last, every_steps=every, phase=phase,
                               last_counted_g=None if last is None else int(last))

    def _kept_windows(self, item: Statistic, cov: _clock.Coverage) -> np.ndarray:
        """bool ``(W,)`` over the leg's windows of ``item``: the windows this
        store has covered so far.

        ``window_rule == "step_end"``: the windows holding at least one covered
        step end the item counts (sampled, not after the follow-up cutoff);
        ``"event"``: the windows that meet the closed time range from the start
        of the first covered step to the end of the last one.
        """
        ctx = self.ctx
        wname = item.spec.window
        windows = ctx.windows[wname]
        rule = item.window_rule
        if rule == "step_end":
            return _clock.steps_in_window([cov], ctx.clock, windows) > 0
        if rule == "event":
            met = _clock.resolve_windows(self.inputs.window_specs[wname], ctx.clock,
                                         cov.g_first, cov.g_last)
            return np.isin(windows.keys, met.keys)
        raise ValueError(f"statistics item {item.name!r}: window_rule {rule!r}; "
                         "valid: step_end, event")

    def commit(self, g_last: Optional[int]) -> dict:
        """Write the next generation of the store; return the restart payload.

        The generation covers the call's steps from its first step through
        ``g_last`` (``None``: no step ran, ``covered_steps = [s, s - 1]``):
        the event rows taken so far, the dense snapshot of every item (its
        ``window`` dim and coordinates trimmed to the windows this store has
        covered, see :meth:`_kept_windows`), the end-of-store tables (``_set``:
        the global particle indices and, with cohorts, the cohort of every
        particle and the cohort table) and the record.  Without a store
        nothing is written.

        Returns
        -------
        dict
            ``{"meta": {...}}``: ``format``, ``store_uuid`` (None without a
            store), ``generation``, ``step`` (the last covered global step),
            ``job``, ``realization``, ``particle_range``, ``planned_steps``
            and ``clock`` (``dt``, ``direction``, ``units``, ``calendar``,
            ``t_g0_hex``).
        """
        ctx = self.ctx
        if ctx is None:
            raise RuntimeError("statistics: commit() before begin()")
        g_first = int(ctx.start_step)
        g_end = g_first - 1 if g_last is None else int(g_last)
        if g_end < g_first - 1:
            raise ValueError(f"statistics: commit({g_last}) before the call's first step "
                             f"{g_first}")
        n = self.generation + 1
        if self.store is not None:
            self._take_rows()
            dense: Dict[str, Dict[str, DenseArray]] = {}
            coords: Dict[str, Dict[str, np.ndarray]] = {}
            coord_dims: Dict[str, Dict[str, str]] = {}
            item_attrs: Dict[str, Dict[str, object]] = {}
            coverage: Dict[str, dict] = {}
            for name, item in self._items.items():
                cov = self._coverage(name, item, g_first, g_end)
                coverage[name] = dataclasses.asdict(cov)
                d = item.commit()
                c = item.coords()
                cd_fn = getattr(item, "coord_dims", None)
                cd = dict(cd_fn()) if cd_fn is not None else {k: k for k in c}
                attrs = dict(item.attrs())
                if "window" in item.spec.by and item.spec.window is not None:
                    keep = self._kept_windows(item, cov)
                    d = {k: (DenseArray(np.compress(keep, v.data, axis=v.dims.index("window")),
                                        v.dims) if "window" in v.dims else v)
                         for k, v in d.items()}
                    c = {k: (np.compress(keep, v, axis=0) if cd.get(k) == "window" else v)
                         for k, v in c.items()}
                    attrs["window_definition"] = _window_definition(ctx.windows[item.spec.window])
                dense[name], coords[name], coord_dims[name] = d, c, cd
                item_attrs[name] = attrs
            tables: Dict[str, Dict[str, StateArray]] = {"_set": self._set_table()}
            for name, item in self._items.items():
                t = item.write_open_state()
                if t:
                    tables[name] = t
            self.store.commit_generation(n, covered=(g_first, g_end), dense=dense,
                                         coords=coords, item_attrs=item_attrs, tables=tables,
                                         coverage=coverage, coord_dims=coord_dims)
        if self.generation > 0:
            self._to_retire = self.generation
        self.generation = n
        clock = ctx.clock
        meta = {
            "format": STORE_FORMAT,
            "store_uuid": None if self.store is None else self.store.uuid,
            "generation": n,
            "step": g_end,
            "job": int(self.cfg.job),
            "realization": self.realization_id,
            "particle_range": [self.particle_offset, self.particle_offset + self.n_particles],
            "planned_steps": self.planned_steps,
            "clock": {"dt": clock.dt, "direction": clock.direction, "units": clock.units,
                      "calendar": clock.calendar, "t_g0_hex": float.hex(clock.t_g0)},
        }
        return {"meta": meta}

    def _set_table(self) -> Dict[str, StateArray]:
        """``tables/_set``: ``particle`` (int64 global indices) and, with
        cohorts, ``cohort`` (int32 per particle) and the cohort table columns
        (dim ``cohort``)."""
        ctx = self.ctx
        out = {"particle": StateArray(
            self.particle_offset + np.arange(self.n_particles, dtype=np.int64), ("particle",))}
        if ctx.cohort is not None:
            out["cohort"] = StateArray(np.asarray(ctx.cohort, dtype=np.int32).copy(),
                                       ("particle",))
            for col, v in (ctx.cohort_table or {}).items():
                out[col] = StateArray(np.asarray(v).copy(), ("cohort",))
        return out

    def retire_previous(self) -> None:
        """Remove the generation before the last committed one (nothing when
        there is none, or it was removed already)."""
        n = self._to_retire
        if n is not None and self.store is not None:
            self.store.retire_generation(n)
        self._to_retire = None


# ---------------------------------------------------------------------------
# The builder
# ---------------------------------------------------------------------------

def _config_refusals(stats: StatisticsConfig, mode, numerics, ds) -> None:
    """The refusals that need the configuration alone (no input is read)."""
    from ..readers import time_axis_epoch

    three_d = bool(getattr(mode, "Fdrift3D", False))
    periodic = [k for k in ("periodic_lon", "periodic_lat")
                if getattr(numerics, k, None) is not None]
    for i, it in enumerate(stats.items):
        p = f"statistics.items[{i}]"
        if not three_d and "depth" in it.by:
            raise ValueError(f"{p}.by: depth needs a 3-D run (mode.Fdrift3D: true); this run "
                             "is 2-D; valid: the by keys without depth")
        if not three_d and it.type == "horizon_crossings":
            raise ValueError(f"{p}.type: horizon_crossings needs a 3-D run (mode.Fdrift3D: "
                             "true); this run is 2-D; valid: counts, failures, crossings")
        if it.type in ("crossings", "horizon_crossings") and periodic:
            raise ValueError(
                f"{p}: a {it.type} item cannot run with numerics.{periodic[0]}: the periodic "
                "fold moves a particle across the window without a path between the two "
                "positions, so a crossing would be lost or invented; valid: no periodic "
                "window, or counts and failures items only")
    calendar = [n for n, w in stats.windows.items() if w.every is not None]
    if calendar and time_axis_epoch(ds) is None:
        n = calendar[0]
        raise ValueError(
            f"statistics.windows.{n}: every: {stats.windows[n].every} needs a calendar axis; "
            "the dataset's time axis has no calendar epoch (no 'seconds since' units with a "
            "calendar, or datetime stamps); valid: every_days: N")


def build_statistics_set(config, mesh, ds, *, n_particles: int, particle_offset: int,
                         planned_steps: int, start_step_i: int = 0,
                         output_path: Optional[str] = None,
                         trajectory_path: Optional[str] = None, realization_id: int = 0,
                         num_runs: int = 1, temporal_interp: Optional[bool] = None,
                         restart: Optional[dict] = None,
                         inputs: Optional[ResolvedInputs] = None) -> StatisticsSet:
    """The statistics set of one realization.

    Parameters
    ----------
    config : AppConfig
        With ``config.statistics`` set.
    mesh, ds
        The run's mesh and opened dataset (``ds`` decides whether calendar
        windows are possible).
    n_particles, particle_offset, planned_steps : int
        The realization's particles, its place in the full release, and the
        steps of the whole configured run.
    start_step_i : int
        The global step the realization starts at (> 0: a resume).
    output_path, trajectory_path : str, optional
        The store path, or the trajectory path it is derived from.
    realization_id, num_runs : int
    temporal_interp : bool, optional
    restart : dict, optional
        Kept as given; every check of a resume is made by ``preflight``.
    inputs : ResolvedInputs, optional
        Shared inputs of the run (default: :func:`resolve_inputs`).

    Raises
    ------
    ValueError
        ``depth`` in ``by``, a horizon item or a line depth range in a 2-D
        run; a crossings or horizon item with a periodic window; a calendar
        window on a dataset without calendar epoch; an unknown item type.
    """
    stats: StatisticsConfig = config.statistics
    if stats is None:
        raise ValueError("build_statistics_set: the config has no statistics section")
    mode, numerics = config.mode, config.numerics
    _config_refusals(stats, mode, numerics, ds)
    if inputs is None:
        inputs = resolve_inputs(stats)
    if not getattr(mode, "Fdrift3D", False):
        for i, it in enumerate(stats.items):
            ls = inputs.line_sets.get(it.name) if it.type == "crossings" else None
            if ls is None:
                continue
            ranged = [ls.names[k] for k in range(ls.n_lines)
                      if math.isfinite(ls.depth_lo[k]) or math.isfinite(ls.depth_hi[k])]
            if ranged:
                raise ValueError(
                    f"statistics.items[{i}].lines: line {ranged[0]!r} has a depth_range, "
                    "which needs a 3-D run (mode.Fdrift3D: true); this run is 2-D; valid: "
                    "lines without depth_range")
    items: Dict[str, Statistic] = {}
    for i, it in enumerate(stats.items):
        cls = ITEM_TYPES.get(it.type)
        if cls is None:
            raise ValueError(f"statistics.items[{i}].type: unknown item type {it.type!r}; "
                             f"valid: {', '.join(sorted(ITEM_TYPES)) or '(none registered)'}")
        items[it.name] = cls(it, inputs)
    store_path = output_path
    if store_path is None and (stats.output_path or trajectory_path):
        store_path = resolve_destination(stats, trajectory_path, realization_id, num_runs)
    return StatisticsSet(stats, inputs, items, store_path=store_path, n_particles=n_particles,
                         particle_offset=particle_offset, planned_steps=planned_steps,
                         start_step_i=start_step_i, realization_id=realization_id,
                         temporal_interp=temporal_interp, restart=restart)


# The concrete item types register themselves on import; a configured run reaches them through this module.
from . import items as _items  # noqa: E402,F401
