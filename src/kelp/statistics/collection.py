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
of the store and returns the restart payload (the set's and the items'
per-particle state for the standalone restart), and ``retire_previous``
removes the generation before it.  A resumed call (``start_step_i > 0``) takes
its clock origin, its cohorts and every item's state from the restart's
statistics state; ``preflight`` checks that the restart belongs to the run.
A resumed call of a set built with ``continue_store=True`` reopens the store
its restart names instead of creating one, folds the restart's generation
into every commit and removes it with ``retire_base`` after its last restart.

Nothing here is imported by a run without a ``statistics:`` section.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import warnings
from collections import Counter
from types import MappingProxyType
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Tuple, Union

import numpy as np

from ..core.config import _VALID_TS_CONVENTIONS, ts_convention_refusal
from . import clock as _clock
from .base import (ITEM_TYPES, LOCAL_QUANTITIES, Accumulator, DenseArray, ResolvedInputs,
                   RunContext, RunPlan, StateArray, Statistic, StepFields, StepView,
                   check_headroom)
from .clock import AgeBins, StatsClock
from .config import (ItemSpec, StatisticsConfig, TrajectorySelection,
                     _check_along_path_extrema_names, _pair_item_body, added_read_vars,
                     alive_only_lines, band_label_definition, check_statuses, declared_of,
                     derived_label_lines, derived_line, format_bytes, item_bins, lock_writer_of,
                     memory_estimate, module_statuses,
                     primary_mask_of, primary_scalars_of, properties_of,
                     property_modules_of, resolve_destination, run_reasons,
                     store_format, velocity_writers_of)
from .fields import _check_int32, load_field, load_reference
from .grids import (DepthBins, DerivedLabels, build_grid, geographic_positions, input_sha256,
                    label_layer, load_labels)
from .lines import build_line_set, load_lines, short_way_text
from .quantities import DERIVED_UNITS, resolve_quantities
from .records import SetRecords, release_columns
from .store import EVENT_FLUSH_ROWS, EventStream, StatisticsStore
from .pairs import ParticlePairs, check_members, resolve_pairs
from .weights import (DynamicWeights, ParticleWeights, failing_value, record_section,
                      resolve_weights)

__all__ = ["resolve_inputs", "StatisticsSet", "build_statistics_set", "compat_record"]

#: Rough size of a plan's scalars and containers, added to its arrays.
_PLAN_OVERHEAD_BYTES = 1024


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


def _shared_input_key(kind: str, spec: Any, grid_spec: Any, extra: Any = None) -> str:
    """Key of a decoded statistics input in the node-shared snapshot cache.

    ``s`` + a hash of what the decoded arrays depend on: the input's kind, its
    spec and its grid's spec (names left out: equal inputs under two names
    share one copy), ``extra`` (e.g. the quanta of a reference) and the stat
    identity (size, modification time) of the files it reads, so an input
    rewritten in place gets a new key.  The cache's namespace adds the run
    generation and the engine version.
    """
    from ..resume import path_fingerprint

    def plain(s):
        d = dataclasses.asdict(s)
        d.pop("name", None)
        if d.get("derived") is None:
            d.pop("derived", None)
        return d

    files = [p for p in (getattr(spec, "file", None), getattr(spec, "polygons", None),
                         getattr(grid_spec, "file", None)) if p]
    ident = {"kind": kind, "spec": plain(spec), "grid": plain(grid_spec), "extra": extra,
             "files": [path_fingerprint(p) for p in files]}
    text = json.dumps(ident, sort_keys=True, default=repr)
    return "s" + hashlib.sha1(text.encode("utf-8")).hexdigest()[:24]


class _SharedInputs:
    """Decoded statistics inputs through the node-shared snapshot cache
    (``numerics.shared_fields_dir``, :class:`kelp.core.shared_fields.SharedFieldCache`).

    The first process of a node decodes an input and publishes its arrays; the
    others map the published files read-only, so a node holds one copy.  The
    arrays are the decoded ones, byte for byte.  A refusal of the input itself
    is raised as without the cache; any error of the shared layer falls back
    to local decoding for the rest of the run, with one warning.
    """

    def __init__(self, cache: Any) -> None:
        self.cache = cache

    def get(self, kind, spec, grid_spec, build, flatten, assemble, sha256, *, extra=None):
        if self.cache is None:
            return build(), sha256()
        failed = []

        def builder():
            try:
                obj = build()
                sha = sha256()
            except Exception as exc:
                failed.append(exc)
                raise
            arrays, meta = flatten(obj)
            return arrays, dict(meta, sha256=sha)

        try:
            key = _shared_input_key(kind, spec, grid_spec, extra)
            (arrays, meta), _ = self.cache.get_or_publish(key, builder)
            return assemble(arrays, meta), meta["sha256"]
        except Exception as exc:
            if failed and exc is failed[0]:
                raise
            warnings.warn(f"shared_fields: the statistics inputs are decoded in this process: "
                          f"{exc!r}", RuntimeWarning)
            self.cache = None
            return build(), sha256()


def _labels_flat(lab: Any) -> Tuple[Dict[str, np.ndarray], dict]:
    return {"ext": lab._ext_pm}, {"names": lab.names, "n_labels": int(lab.n_labels)}


def _field_flat(f: Any) -> Tuple[Dict[str, np.ndarray], dict]:
    if f._pm is not None:
        return {"pm": f._pm}, {"point_major": True}
    return {"data": f.data}, {"point_major": False}


def _label_endpoints(item: ItemSpec) -> List[Tuple[str, str]]:
    """Names of labels read by an item and the endpoints where it reads them."""
    labels = [] if item.labels is None else [("end", item.labels)]
    if item.type == "regions":
        labels.extend([("start", item.labels), ("start", item.options["source_labels"]["labels"])])
    if item.type == "along_path" and item.options.get("exposure") is not None:
        labels.append(("end", item.options["exposure"]["labels"]))
    return labels


def resolve_inputs(stats: StatisticsConfig, shared: Any = None) -> ResolvedInputs:
    """Decode the inputs of a statistics section once.

    Grids, labels (read from their files or rasterised from boxes and
    polygons), depth bins, age bins, the window definitions, the line set of
    every ``crossings`` item, the fields and the references (decoded with the
    quanta and bounds of ``u`` and ``v``, which depend on the section alone),
    and the provenance (SHA-256) of each input.

    Parameters
    ----------
    stats : StatisticsConfig
    shared : SharedFieldCache, optional
        The node-shared snapshot cache (``numerics.shared_fields_dir``): the
        labels, fields and references are decoded by one process of the node
        and mapped read-only by the others (:class:`_SharedInputs`).  The
        same arrays, byte for byte.

    Returns
    -------
    ResolvedInputs
        Immutable; meant to be shared by the sets of all realizations.
    """
    from .fields import FieldInput, ReferenceInput
    from .grids import Labels

    node = _SharedInputs(shared)
    grids = {n: build_grid(s) for n, s in stats.grids.items()}
    provenance: Dict[str, dict] = {}
    for n, s in stats.grids.items():
        if s.file is not None:
            provenance[f"grids.{n}"] = {"sha256": input_sha256(s.file), "grid": n, "path": s.file}
    labels = {}
    for n, s in stats.labels.items():
        if s.derived is not None:
            continue
        grid = grids[s.grid]
        path = s.file if s.file is not None else s.polygons
        labels[n], sha = node.get(
            "labels", s, stats.grids[s.grid],
            lambda: load_labels(s, grid), _labels_flat,
            lambda a, m: Labels.from_point_major(
                s.name, grid.name, a["ext"], m["names"], m["n_labels"]),
            lambda: (input_sha256(path) if path is not None
                     else _json_sha256([[name, list(box)] for name, box in s.boxes])))
        provenance[f"labels.{n}"] = {"sha256": sha, "grid": s.grid, "path": path}
    depth_bins = {n: DepthBins(n, e) for n, e in stats.depth_bins.items()}
    age_bins = {n: AgeBins.from_spec(s) for n, s in stats.age_bins.items()}
    line_sets, lines_of = {}, {}
    for it in stats.items:
        if it.type != "crossings":
            continue
        spec = it.options["lines"]
        lines_of[it.name] = load_lines(spec)
        line_sets[it.name] = build_line_set(lines_of[it.name],
                                            max_piece_km=float(it.options["max_piece_km"]))
        path = spec.get("file")
        sha = input_sha256(path) if path is not None else _json_sha256(spec["inline"])
        provenance[f"lines.{it.name}"] = {"sha256": sha, "grid": None, "path": path}
    if (text := short_way_text(lines_of)) is not None:
        warnings.warn(f"statistics: {text}", UserWarning, stacklevel=2)
    fields = {}
    for n, s in stats.fields.items():
        grid = grids[s.grid]
        fields[n], sha = node.get(
            "field", s, stats.grids[s.grid],
            lambda: load_field(s, grid), _field_flat,
            lambda a, m: FieldInput(
                s.name, grid, a["pm"] if m["point_major"] else a["data"],
                point_major=m["point_major"]),
            lambda: input_sha256(s.file))
        provenance[f"fields.{n}"] = {"sha256": sha, "grid": s.grid, "path": s.file}
    for n, s in stats.labels.items():
        band = s.derived
        if band is not None:
            labels[n] = DerivedLabels(s, fields[band.field], labels.get(band.entry_labels))
            definition = band_label_definition(band)
            source = (None if band.entry_labels is None
                      else provenance[f"labels.{band.entry_labels}"]["sha256"])
            sha = _json_sha256({"grid": s.grid, "derived": definition, "entry_labels_sha256": source,
                                "field_sha256": provenance[f"fields.{band.field}"]["sha256"]})
            provenance[f"labels.{n}"] = {"sha256": sha, "grid": s.grid, "derived": definition}
    references = {}
    if stats.references:
        q = resolve_quantities(stats, scope_steps=1, three_d=False)
        for n, s in stats.references.items():
            bins = None if s.depth_bins is None else depth_bins[s.depth_bins]
            grid = grids[s.grid]
            references[n], sha = node.get(
                "reference", s, stats.grids[s.grid],
                lambda: load_reference(s, grid, bins, q["u"], q["v"]),
                lambda r: ({"iu": r.iu, "iv": r.iv}, {}),
                lambda a, m: ReferenceInput(s.name, grid.name, s.depth_bins, a["iu"], a["iv"]),
                lambda: input_sha256(s.file),
                extra=[None if bins is None else bins.edges.tolist(), repr(q["u"]), repr(q["v"])])
            provenance[f"references.{n}"] = {"sha256": sha, "grid": s.grid, "path": s.file}
    groups_info: Dict[str, Any] = {}
    if stats.groups is not None:
        from . import groups as _groups
        groups_info = _groups.read_group_values(stats.groups)
        provenance["groups"] = {"sha256": input_sha256(stats.groups.file), "grid": None,
                                "path": stats.groups.file}
    nbytes = (sum(_array_bytes(g) for g in grids.values())
              + sum(lab.nbytes for lab in labels.values())
              + sum(d.edges.nbytes for d in depth_bins.values())
              + sum(_array_bytes(ls) for ls in line_sets.values())
              + sum(f.nbytes for f in fields.values())
              + sum(r.nbytes for r in references.values()))
    n_classes = 0 if stats.classes is None else int(stats.classes.count)
    return ResolvedInputs(grids=grids, labels=labels, depth_bins=depth_bins, age_bins=age_bins,
                          window_specs=dict(stats.windows), line_sets=line_sets,
                          provenance=provenance, nbytes=nbytes, fields=fields,
                          references=references, groups=groups_info, n_classes=n_classes)


# ---------------------------------------------------------------------------
# Per-particle keys
# ---------------------------------------------------------------------------

def _release_positions(state, mesh, numerics) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Geographic release positions of a state before its run.

    The state's ``release_lon/lat/z`` when set; else its positions after the
    run's own initial periodic fold (``tracking._apply_periodic_wrap`` with
    ``include_dormant=True``).  Rotated meshes: converted to geographic
    positions with :func:`~kelp.statistics.grids.geographic_positions`
    (particle by particle, so a shard sees the positions of the whole run).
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
        from ..core.rotation import euler_matrix
        lon, lat = geographic_positions(lon, lat, euler_matrix(*angles))
    return np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64), \
        np.asarray(z, dtype=np.float64)


def _release_steps(state) -> np.ndarray:
    """int64 ``max(r, 0)`` of every particle's release step (0 without release steps)."""
    if state.release_step is None:
        return np.zeros(state.n_particles, dtype=np.int64)
    return np.maximum(np.asarray(state.release_step, dtype=np.int64), 0)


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
    release_step = _release_steps(state)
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


#: The sections of the compatibility record, in the order a resume compares them
#: (``weights``, ``pairs`` and ``modules`` only when configured; a section missing on both
#: sides is equal).
_COMPAT_SECTIONS = ("run", "resolved", "data_stat", "statistics", "provenance", "weights",
                    "pairs", "modules")
#: Prefix of the cohort table columns among the set's restart arrays.
_COHORT_TABLE = "cohort_table__"
#: Largest difference (seconds) between a resumed call's own clock origin and
#: the one stored in its restart.
_ORIGIN_TOLERANCE_S = 1e-6
_MISSING = object()


def _short(value: Any) -> str:
    text = "(missing)" if value is _MISSING else repr(value)
    return text if len(text) <= 200 else text[:197] + "..."


def _first_difference(a: Any, b: Any, path: str) -> Tuple[str, Any, Any]:
    """The dotted path of the first differing key of two JSON values (keys
    in sorted order; a list is compared as a whole) and both values there."""
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            sub = f"{path}.{k}"
            if k not in a or k not in b:
                return sub, a.get(k, _MISSING), b.get(k, _MISSING)
            if _canonical_json(a[k]) != _canonical_json(b[k]):
                return _first_difference(a[k], b[k], sub)
    return path, a, b


def _not_this_run(path: str, restart_value: Any, own_value: Any) -> ValueError:
    return ValueError(
        f"statistics: the restart does not belong to this run: {path} differs (restart: "
        f"{_short(restart_value)}, this run: {_short(own_value)}); valid: resume with the "
        "configuration, the inputs, the job, the realization, the particles and the planned "
        "steps of the interrupted run")


# ---------------------------------------------------------------------------
# The trajectory selection
# ---------------------------------------------------------------------------

def select_trajectories(trajectories: TrajectorySelection, particle_offset: int,
                        n_particles: int, job: int = 0) -> Optional[np.ndarray]:
    """The particles whose trajectories a run writes, as local indices.

    Parameters
    ----------
    trajectories : TrajectorySelection
        ``statistics.trajectories``.
    particle_offset : int
        The global index of the call's first particle.
    n_particles : int
        The call's particles.
    job : int, default 0
        Job key (``statistics.job``), mixed into the hash for ``sample``.

    Returns
    -------
    numpy.ndarray or None
        ``None`` for ``all``; for ``every_nth: N`` the local indices ``i``
        with ``(particle_offset + i) % N == 0`` (int64, ascending); for
        ``sample: p`` the local indices selected by the particle hash below
        the exact threshold for ``p`` (all indices without hashing when
        ``p == 1.0``), so the selection of a shard is the selection of the
        whole run; an empty array for ``none``.
    """
    kind = trajectories.kind
    if kind == "all":
        return None
    if kind == "none":
        return np.empty(0, dtype=np.int64)
    if kind == "sample":
        p = float(trajectories.p)
        if p == 1.0:
            return np.arange(int(n_particles), dtype=np.int64)
        from .hashing import PURPOSE_TRAJECTORIES, hash_sampled
        ids = int(particle_offset) + np.arange(int(n_particles), dtype=np.int64)
        mask = hash_sampled(PURPOSE_TRAJECTORIES, trajectories.seed, int(job), ids, p)
        return np.flatnonzero(mask).astype(np.int64, copy=False)
    n = int(trajectories.n)
    first = (-int(particle_offset)) % n
    return np.arange(first, int(n_particles), n, dtype=np.int64)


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
        The statistics state of the restart a resumed call starts from
        (``load_restart(...)["statistics"]``), as given.
    store : StatisticsStore or None
        Created by :meth:`begin` at :attr:`store_path` (None without a path:
        nothing is written, and the items keep their event rows).
    generation : int
        The last generation :meth:`commit` wrote (0: none yet).
    weights : ParticleWeights, DynamicWeights or None
        The integer weights ``q_p`` of the set's particles (``statistics.weights``;
        resolved once by :func:`build_statistics_set`), handed to the items
        through ``RunContext.weight_q``; None without weights.  For a
        dynamic weight (``statistics.weights.property``) only the declared
        facts: :meth:`begin` allocates ``q_p`` and :meth:`update` refreshes it
        from the particle state before any item.
    variable_units : mapping
        Scalar of ``statistics.variables`` -> the ``units`` attribute of its
        variable in the run's dataset (read by :func:`build_statistics_set`;
        only the scalars that have one), for the quantities of the plan.
    variable_bytes : mapping
        Scalar ``statistics.variables`` adds to the run's read set -> the
        bytes of one snapshot of it (the startup probe of ``run_tracking``;
        empty when not given).
    derived : mapping
        Derived scalar of ``statistics.derived`` -> ``(theta, salinity,
        theta_offset)``, the offset resolved from the theta variable's units
        by :func:`build_statistics_set` (``RunContext.derived``).
    ts_convention : str
        ``data.ts_convention`` of the run (``"eos80"`` or ``"teos10"``; given
        by :func:`build_statistics_set`, default ``"eos80"``): which formula
        the derived densities run (``RunContext.ts_convention``).
    resident_records : int
        Number of decoded snapshots per scalar included in the memory estimate.
    sample_dump : list or None
        When given, the endpoint sampler appends one record per computed
        quantity (:class:`~kelp.statistics.sampler.EndpointSampler`).
    expiry : bool
        True when the set was built for a run with ``time.max_age_days``
        (every item's ``expiry`` flag and the end record's codes follow it);
        :meth:`begin` refuses a call whose ``max_age_steps`` disagrees.
    declared : tuple of int
        The module status codes (6-8) the run's modules declare, sorted
        (:func:`~kelp.statistics.config.module_statuses`; ``()`` without
        them): the end record's codes follow it, and ``run_single_realization``
        refuses a call whose modules declare others.
    continue_store : bool
        True for a resumed call that continues the store its restart names
        (:meth:`begin` reopens it from the restart's generation G, every
        :meth:`commit` folds G with the call's own counts, :meth:`retire_base`
        removes G after the call's last restart); False (the default) for a
        set that creates its store.
    seed_columns : mapping of int to float64 array, optional
        The seed-file columns the run's physics modules read at release (one
        value per particle of the set, tiled for pulses): they enter the
        release fingerprint of a whole job (store format 2).  None or empty:
        the fingerprint of the release record alone.
    """

    def __init__(self, cfg: StatisticsConfig, inputs: ResolvedInputs,
                 items: Dict[str, Statistic], *, store_path: Optional[str], n_particles: int,
                 particle_offset: int, planned_steps: int, start_step_i: int,
                 realization_id: int, temporal_interp: Optional[bool],
                 restart: Optional[dict], compat: Optional[dict] = None,
                 expected_particles: Optional[Tuple[int, int]] = None,
                 weights: Union[ParticleWeights, DynamicWeights, None] = None,
                 pairs: Optional[ParticlePairs] = None,
                 particle_groups: Optional[Any] = None,
                 variable_units: Optional[Mapping[str, str]] = None,
                 read_vars: Optional[List[str]] = None,
                 variable_bytes: Optional[Mapping[str, int]] = None,
                 resident_records: int = 2,
                 sample_dump: Optional[list] = None, expiry: bool = False,
                 declared: Tuple[int, ...] = (),
                 continue_store: bool = False,
                 derived: Optional[Mapping[str, Tuple[str, str, float]]] = None,
                 ts_convention: str = "eos80",
                 seed_columns: Optional[Mapping[int, np.ndarray]] = None) -> None:
        self.seed_columns: Mapping[int, np.ndarray] = MappingProxyType(
            {int(k): v for k, v in (seed_columns or {}).items()})
        if ts_convention not in _VALID_TS_CONVENTIONS:
            raise ValueError(ts_convention_refusal(ts_convention))
        self.ts_convention = str(ts_convention)
        self.cfg = cfg
        self.derived: Mapping[str, Tuple[str, str, float]] = MappingProxyType(
            {str(k): (str(v[0]), str(v[1]), float(v[2])) for k, v in (derived or {}).items()})
        self.continue_store = bool(continue_store)
        #: The generation of the reopened store a continued call started from
        #: (set by ``begin``; None for a created store, or once retired).
        self._base_generation: Optional[int] = None
        self.expiry = bool(expiry)
        self.declared: Tuple[int, ...] = tuple(sorted({int(c) for c in declared}))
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
        self._band_endpoints = {
            item.name: tuple((end, name) for end, name in _label_endpoints(item)
                             if isinstance(inputs.labels[name], DerivedLabels))
            for item in cfg.items
        }
        self._band_fields = frozenset(
            inputs.labels[name].field.name for endpoints in self._band_endpoints.values()
            for end, name in endpoints if end == "end"
        )
        picks = Counter(
            item.options[key] for item in cfg.items if item.type == "age_moments"
            for key in ("across", "along") if key in item.options)
        self._shared_picks = tuple(name for name, count in picks.items() if count > 1)
        self._records: Optional[SetRecords] = (
            SetRecords(expiry=self.expiry, declared=self.declared) if cfg.end_record else None)
        self._R: Optional[np.ndarray] = None
        self.store: Optional[StatisticsStore] = None
        self._streams: Dict[Tuple[str, Optional[str]], EventStream] = {}
        self.generation = 0
        self._to_retire: Optional[int] = None
        #: The clock origin the step loop computes for the call (set by
        #: preflight; a resumed call's statistics clock is the restart's).
        self._call_t_g0: Optional[float] = None
        self.compat = compat
        self.expected_particles = (None if expected_particles is None
                                   else (int(expected_particles[0]), int(expected_particles[1])))
        #: The memory estimate of the call (``config.memory_estimate``), set by preflight.
        self.memory: Optional[List[Tuple[str, int]]] = None
        self._memory_kw: Optional[Dict[str, Any]] = None
        self.weights = weights
        # a dynamic weight: (q_p, per-slot flags), refreshed in place every step
        self._dynamic_q: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self.pairs = pairs
        self.groups = particle_groups
        self.variable_units: Mapping[str, str] = MappingProxyType(
            {str(k): str(v) for k, v in (variable_units or {}).items()})
        self._read_vars: Tuple[str, ...] = tuple(str(n) for n in (read_vars or ()))
        self.variable_bytes: Mapping[str, int] = MappingProxyType(
            {str(k): int(v) for k, v in (variable_bytes or {}).items()})
        self._resident_records = resident_records
        self.sample_dump = sample_dump
        #: The endpoint sampler of the running call (``begin``; None when the
        #: items sample no forcing quantity).
        self._sampler = None

    @property
    def sample_needs(self) -> FrozenSet[str]:
        """The forcing quantities the items sample (``u``, ``v``, ``w``,
        scalars of ``statistics.variables``, derived scalars of
        ``statistics.derived``, which ``StepView.sample`` computes from the
        samples of their inputs): the union of every item's
        :meth:`~kelp.statistics.base.Statistic.sample_needs`, without ``z``
        and ``age`` (answered from the states).  Empty for every section of
        store format 1: the step loop then builds no forcing record for the
        set and calls ``update`` as it always did."""
        out = set()
        for item in self._items.values():
            out.update(str(q) for q in item.sample_needs()[0])
        return frozenset(out - LOCAL_QUANTITIES)

    @property
    def needs_start(self) -> bool:
        """True when an item samples a forcing quantity at the step start."""
        for item in self._items.values():
            qs, start = item.sample_needs()
            if start and (set(qs) - LOCAL_QUANTITIES):
                return True
        return False

    def read_vars(self) -> List[str]:
        """The scalars of ``statistics.variables`` the run does not read
        already (``config.added_read_vars`` of the set's configuration), in
        their listed order: a caller of ``run_single_realization`` appends
        them to its ``sample_vars`` (never to ``output_sample_vars``), and
        opens the dataset with them (``readers._open_run_dataset``).

        Returns
        -------
        list of str
        """
        return list(self._read_vars)

    def _scope(self) -> Dict[str, int]:
        """The headroom scope: ``statistics.headroom``, else the expected full
        particle range when known (else this run's particles) and the planned
        steps of the whole run."""
        if self.cfg.headroom:
            return dict(self.cfg.headroom)
        ep = self.expected_particles
        particles = (ep[1] - ep[0]) if ep is not None else self.n_particles
        return {"particles": int(particles), "steps": self.planned_steps}

    def item(self, name: str) -> Statistic:
        """The item called ``name``."""
        try:
            return self._items[name]
        except KeyError:
            raise KeyError(f"no statistics item {name!r}; items: "
                           f"{', '.join(self._items)}") from None

    # -- preflight ---------------------------------------------------------

    def _check_call(self, state, particle_offset: int, realization_id: int) -> None:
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
                     on_exhausted, temporal_interp, dt, direction, start_step_i,
                     record_t_g0: Optional[float] = None
                     ) -> Tuple[float, Optional[Tuple[str, str]]]:
        """The origin ``t_g0`` and the epoch of a fresh call, by the rules of
        ``run_single_realization`` (record times, initial ``sim_time``,
        ``tracking._record_clock_origin``).  ``record_t_g0`` (the exact origin
        a restart stores) is the origin when given; the epoch is decided as
        without it."""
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
        if record_t_g0 is not None:
            t_g0 = record_t_g0
        return float(t_g0), (time_axis_epoch(ds) if on_axis else None)

    @staticmethod
    def _refuse_resume_without_state(start_step_i: int) -> None:
        raise ValueError(
            f"statistics: the call resumes at global step {int(start_step_i)} but the restart "
            "was written without statistics (no statistics restart state was given); the "
            "counts of the steps before it would be lost; valid: resume from the standalone "
            "statistics restart of the interrupted run (load_restart(path)['statistics']), "
            "or start at step 0")

    def _resume_clock(self, call: StatsClock, start_step_i: int) -> StatsClock:
        """The checks of a resumed call against its restart; the statistics clock.

        In this order: the restart has statistics; every section of the
        compatibility record (``run``, ``resolved``, ``data_stat``,
        ``statistics``, ``provenance``, with weights ``weights``: the
        quantum, the units, the particles, the exact sum and the digest of
        the ``q_p`` bytes, and with ``statistics.pairs`` ``pairs``:
        ``max_cluster``, the pair count and the digest of the cluster ids),
        then ``job``, ``realization``,
        ``particle_range`` and ``planned_steps`` equal this set's; the call
        starts at the step after the restart's; the clock's ``dt``,
        ``direction``, ``units`` and ``calendar`` equal the call's, and the
        call's own origin ``call.t_g0`` lies within 1e-6 s of the stored one.
        Returns the call's clock with the stored origin.
        """
        S = int(start_step_i)
        R = self.restart
        if R is None:
            self._refuse_resume_without_state(S)
        meta = R.get("meta") or {}
        theirs, mine = meta.get("compat") or {}, self.compat or {}
        for sec in _COMPAT_SECTIONS:
            a = (theirs.get(sec) or {}).get("text")
            b = (mine.get(sec) or {}).get("text")
            if a != b:
                path, va, vb = _first_difference(None if a is None else json.loads(a),
                                                 None if b is None else json.loads(b), sec)
                raise _not_this_run(path, va, vb)
        beside = (("job", int(self.cfg.job)), ("realization", self.realization_id),
                  ("particle_range", [self.particle_offset,
                                      self.particle_offset + self.n_particles]),
                  ("planned_steps", self.planned_steps))
        for key, own in beside:
            if meta.get(key, _MISSING) != own:
                raise _not_this_run(key, meta.get(key, _MISSING), own)
        step = meta.get("step")
        if step is None or S != int(step) + 1:
            raise ValueError(
                f"statistics: the call starts at global step {S}, but the restart's statistics "
                f"(generation {meta.get('generation')}) cover the steps through {step}; the next "
                f"step is {None if step is None else int(step) + 1}; valid: start_step_i = "
                "load_restart(path)['step_i'] + 1")
        c = meta.get("clock") or {}
        for key, own in (("dt", call.dt), ("direction", call.direction),
                         ("units", call.units), ("calendar", call.calendar)):
            if c.get(key, _MISSING) != own:
                raise ValueError(
                    f"statistics: the restart's clock {key} {_short(c.get(key, _MISSING))} "
                    f"differs from this call's {_short(own)}; valid: resume with the time "
                    "step, the direction and the forcing time axis of the interrupted run")
        stored = float.fromhex(c["t_g0_hex"])
        if not abs(stored - call.t_g0) <= _ORIGIN_TOLERANCE_S:
            raise ValueError(
                f"statistics: this call's record clock origin t_g0 = {call.t_g0!r} s "
                f"({float.hex(call.t_g0)}) is {abs(stored - call.t_g0)!r} s from the stored "
                f"origin of the restart, {stored!r} s ({c['t_g0_hex']}); the restart belongs to "
                "a run with another start; valid: resume with the start of the interrupted run "
                "(sim_time_start = its first time + start_step_i * dt * direction, or its "
                "start record)")
        return StatsClock(t_g0=stored, dt=call.dt, direction=call.direction,
                          units=call.units, calendar=call.calendar)

    def _restart_cohorts(self) -> Tuple[Optional[np.ndarray], Optional[Dict[str, np.ndarray]]]:
        """``(cohort, cohort table)`` of the particles from the restart (both
        None without ``statistics.cohorts``)."""
        if self.cfg.cohorts is None:
            return None, None
        own = ((self.restart or {}).get("arrays") or {}).get("_set") or {}
        if "cohort" not in own:
            raise ValueError(
                "statistics: the restart holds no cohort of its particles (_set.cohort) but "
                "statistics.cohorts is set; valid: the statistics restart of the interrupted run")
        cohort = np.asarray(own["cohort"])
        if cohort.shape != (self.n_particles,):
            raise ValueError(f"statistics: the restart's cohorts have the shape {cohort.shape}; "
                             f"valid: ({self.n_particles},) (the call's particles)")
        table = {k[len(_COHORT_TABLE):]: np.array(v, copy=True) for k, v in own.items()
                 if k.startswith(_COHORT_TABLE)}
        return cohort, table

    def _weight_term(self) -> int:
        """The headroom term of the weight twins, ``max(1, max |q_p|)`` (1 without
        weights; ``max(1, rint(max / quantum))`` of a dynamic weight, from the
        configuration and never from the values); a set with a weighted item and
        no weights of its particles is refused."""
        weighted = [i for i, item in enumerate(self._items.values())
                    if item.spec.options.get("weighted", False)]
        pw = self.weights
        if weighted and (pw is None or pw.n != self.n_particles):
            got = "no particle weights" if pw is None else f"the weights of {pw.n} particles"
            raise ValueError(
                f"statistics.items[{weighted[0]}].weighted: the set has {got} for its "
                f"{self.n_particles} particles; valid: build the set with particle_weights "
                "(one weight per particle of the call, in its order)")
        return 1 if pw is None else int(pw.max_term)

    def _make_plan(self, *, clock: StatsClock, state, mesh, mode, numerics, start_step_i: int,
                   n_steps: int) -> RunPlan:
        """Steps 2-6 of :meth:`preflight` on a resolved clock."""
        start_step_i, n_steps = int(start_step_i), int(n_steps)
        if start_step_i > 0 and self.restart is None:
            self._refuse_resume_without_state(start_step_i)
        weight_term = self._weight_term()
        cfg, inputs = self.cfg, self.inputs
        three_d = bool(getattr(mode, "Fdrift3D", False))
        track_reason = getattr(state, "failure_reason", None) is not None
        # 2. the leg's windows (with the largest look-back of the items using each definition;
        # an empty leg keeps no window)
        g_first, g_last = start_step_i, start_step_i + n_steps - 1
        lookback: Dict[str, int] = {}
        for item in self._items.values():
            wname = item.spec.window
            if wname is not None:
                lb = int(item.window_lookback_steps(clock))
                if lb > lookback.get(wname, 0):
                    lookback[wname] = lb
        windows = {}
        for name, spec in inputs.window_specs.items():
            wf = g_first if g_last < g_first else max(0, g_first - lookback.get(name, 0))
            windows[name] = _clock.resolve_windows(spec, clock, wf, g_last)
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
        # the item refusals that need the resolved clock (snapshots: whole-step ages)
        for i, item in enumerate(self._items.values()):
            item.check_plan(clock, f"statistics.items[{i}]")
        # groups file: check clock origin (t_g0_hex) and release fingerprint against this job
        rfp: Optional[str] = None
        if store_format(cfg) == 2:
            full_job = (self.particle_offset == 0 and (
                self.expected_particles is None
                or self.expected_particles == (0, self.n_particles)))
            if full_job:
                from . import groups as _groups
                rlon, rlat, rz = _release_positions(state, mesh, numerics)
                rtime = clock.time(_release_steps(state), 0.0)
                rfp = _groups.release_fingerprint(rlon, rlat, rz, rtime,
                                                  seed_columns=self.seed_columns)
        if cfg.groups is not None and inputs.groups.get("trajectory_key") is not None:
            jobs_map = inputs.groups.get("jobs") or {}
            job_id = int(cfg.job)
            entry = jobs_map.get(job_id)
            if entry is not None:
                want_hex = str(entry["t_g0_hex"])
                got_hex = float.hex(clock.t_g0)
                if got_hex != want_hex:
                    raise ValueError(
                        f"statistics.groups: the clock origin of job {job_id} differs from the "
                        f"groups file (file: {want_hex}, this run: {got_hex}); valid: the "
                        "groups file of a first pass with the same start time")
                want_rfp = entry.get("release_fingerprint")
                if want_rfp is not None and rfp is not None and str(want_rfp) != rfp:
                    cols = ", ".join(str(k) for k in sorted(self.seed_columns))
                    if cols:
                        what = (f"release positions and times and the same seed "
                                f"column{'s' if len(self.seed_columns) > 1 else ''} {cols} "
                                "the modules read")
                        covers = (f"; it covers the release positions and times and the "
                                  f"seed column{'s' if len(self.seed_columns) > 1 else ''} "
                                  f"{cols} the modules read")
                    else:
                        what, covers = "release positions and times", ""
                    raise ValueError(
                        f"statistics.groups: the release fingerprint of job {job_id} differs "
                        f"from the groups file (file: {want_rfp}, this run: {rfp}){covers}; "
                        f"valid: the groups file of a first pass with the same {what}")
        # 4. the cohort table (a resumed call: the restart's)
        if self.restart is not None:
            _cohort, table = self._restart_cohorts()
            del _cohort
        else:
            release_step, cohort, table = _particle_keys(state, mesh, cfg, inputs, clock,
                                                         numerics=numerics)
            if self.pairs is not None:
                check_members(self.pairs, release_step=release_step, cohort=cohort,
                              group=None if self.groups is None else self.groups.index,
                              particle_offset=self.particle_offset)
            del release_step, cohort                    # the plan keeps the table only
        if table is not None:                           # columns that own their data
            table = {k: (v if v.base is None else v.copy()) for k, v in table.items()}
        # 5. shapes and bytes
        shapes = {name: item.shapes(windows=windows, cohort_table=table, three_d=three_d,
                                    track_reason=track_reason)
                  for name, item in self._items.items()}
        p = self.n_particles
        row_bytes = {}
        for name, item in self._items.items():
            specs = item.streams()
            if specs:
                row_bytes[name] = sum(np.dtype(dt).itemsize for spec in specs.values()
                                      for dt in spec.columns.values())
        sampled = set(self.sample_needs)
        for name in self.sample_needs:            # a derived name samples its inputs too
            if name in self.derived:
                sampled.update(self.derived[name][:2])
        sampler_bytes = 16 * (len(sampled) + len(self._shared_picks)) * p
        band_fields: Dict[Tuple[str, str], int] = {}
        band_labels: Dict[Tuple[str, str], int] = {}
        for item, endpoints in self._band_endpoints.items():
            for end, name in endpoints:
                band = inputs.labels[name]
                band_fields[end, band.field.name] = 8 * band.n_layers + int(end == "end")
                if self._items[item].type not in ("counts", "failures"):
                    band_labels[end, name] = 4 * band.n_layers
                source = band.definition.entry_labels
                if source is not None:
                    band_labels[end, source] = 4 * band.n_layers
        sampler_bytes += p * (sum(band_fields.values()) + sum(band_labels.values()))
        var_bytes = self._resident_records * sum(self.variable_bytes.values())
        state_bytes = {name: int(item.state_bytes_for(p, three_d=three_d))
                       for name, item in self._items.items()}
        set_state_bytes = (int(self._records.state_bytes(p, track_reason))
                           if self._records is not None else 0)
        class_bytes = p if cfg.classes is not None else 0
        self._memory_kw = dict(
            n_particles=p, shapes=shapes, inputs_bytes=int(inputs.nbytes),
            state_bytes=state_bytes,
            row_bytes=row_bytes, rotated=getattr(mesh, "rotation_angles", None) is not None,
            flush_rows=EVENT_FLUSH_ROWS,
            scratch_bytes={name: int(item.scratch_bytes(p)) for name, item in self._items.items()},
            sampler_bytes=sampler_bytes,
            variable_bytes=var_bytes,
            set_state_bytes=set_state_bytes,
            class_bytes=class_bytes,
            pair_bytes=16 * int(self.pairs.n) if self.pairs is not None else 0)
        self.memory = memory_estimate(cfg, n_generations=1, **self._memory_kw)
        mem = dict(self.memory)
        nbytes_working = mem["total"] - mem["inputs"]           # Python ints: no wrap
        nbytes_plan = (_PLAN_OVERHEAD_BYTES
                       + sum(w.keys.nbytes + w.start.nbytes + w.end.nbytes
                             for w in windows.values())
                       + (sum(np.asarray(v).nbytes for v in table.values()) if table else 0))
        # 6. the quantities (resolved once, only for a section of store format 2:
        # a section of format 1 samples nothing), then the headroom (the weight
        # twins with the term max(1, max |q_p|); step bounds and quantities from
        # the items' accumulators_for)
        scope = self._scope()
        quantities = MappingProxyType(
            resolve_quantities(cfg, scope_steps=scope["steps"], three_d=three_d,
                               var_units=self.variable_units)
            if store_format(cfg) == 2 else {})
        accs: List[Tuple[str, Accumulator]] = [
            (name, acc) for name, item in self._items.items()
            for acc in item.accumulators_for(weight_term, clock, scope["steps"], quantities)]
        check_headroom(accs, run_particles=self.n_particles, run_steps=self.planned_steps,
                       scope_particles=scope["particles"], scope_steps=scope["steps"],
                       quantities=quantities)
        return RunPlan(clock=clock, start_step=start_step_i, n_steps=n_steps,
                       planned_steps=self.planned_steps, three_d=three_d,
                       track_reason=track_reason, windows=windows, phases=phases,
                       cohort_table=table, shapes=shapes, nbytes_working=int(nbytes_working),
                       nbytes_plan=int(nbytes_plan), quantities=quantities,
                       beyond_max=cfg.beyond_max or "refuse",
                       variable_units=self.variable_units,
                       release_fingerprint=rfp)

    def preflight(self, *, state, mesh, mode, numerics, ds, sim_time_start: Optional[float],
                  start_time_idx: int, file_times, n_time_total: int, on_exhausted: str,
                  temporal_interp: bool, dt: float, direction: int, start_step_i: int,
                  n_steps: int, particle_offset: int, realization_id: int,
                  record_t_g0: Optional[float] = None) -> None:
        """Make every statistics check of a call before anything is written.

        In this order: the clock (the origin and epoch the step loop will use
        for the call), for a resumed call (``start_step_i > 0`` or a
        restart given) the checks against the restart (see below), the leg's
        windows (calendar windows need a calendar axis), the sampling phase
        of every item that samples every N > 1 steps, the item checks that
        need the resolved clock (``Statistic.check_plan``: the whole-step
        ages of a ``snapshots`` item), the cohort table (from
        the state before the run; a resumed call: the restart's), the item
        shapes and byte counts, the quantities of the call (a section of store
        format 2 only: ``quantities.resolve_quantities`` on the headroom
        scope's steps, with its refusals; kept as ``RunPlan.quantities``) and
        the int64 headroom of every item's ``accumulators_for`` (the weight
        twins of a weighted item with the term ``max(1, max |q_p|)``; a set
        with a weighted item and no weights of its particles is refused
        first).  The result is kept
        in :attr:`plan`; no array of particle length is retained.  The checks
        of the run that are not statistics checks stay in the run.

        A resumed call is refused when the restart has no statistics state,
        when a section of the compatibility record (``run``, ``resolved``,
        ``data_stat``, ``statistics``, ``provenance`` and, with weights,
        ``weights``) or ``job``,
        ``realization``, ``particle_range`` or ``planned_steps`` differs from
        this set's (the message names the first differing key by its dotted
        path, with both values), when ``start_step_i`` is not the step after
        the restart's, when the clock's ``dt``, ``direction``, ``units`` or
        ``calendar`` differ, and when the call's own clock origin lies more
        than 1e-6 s from the stored one.  The statistics clock of a resumed
        call is the stored one (``t_g0_hex``), not the call's recomputed
        origin; the arguments of the leg itself (``start_time_idx``,
        ``sim_time_start``, ``n_steps``) may differ from the first leg's.

        ``record_t_g0`` is the exact record clock origin a restart stores: the
        call's origin is then that value (the step loop of the call uses it
        too), not the one recomputed from the call's start.

        A continued set (``continue_store``) adds the part ``base
        generation`` to the memory estimate and to the working set: what each
        commit holds beyond a fresh call's commit, read from the store's array
        metadata of the generation its restart names.  A commit reads that
        generation and adds the call's counts into its arrays in place
        (``merge.fold_legs(consume_base=True)``), so the part is the bytes of
        its dense arrays once; an array with a ``window`` dim grows by the
        call's windows into a new array, so with such arrays the part adds
        their bytes in the base generation and in the call (an upper bound of
        the merged arrays).  The base generation's table arrays are read and
        hashed one at a time and only its cohort table is kept, so the part
        adds the larger of the largest table array and that window growth.
        A generation whose metadata cannot be read is refused.

        Raises
        ------
        ValueError
            A refused call (the message names the key), among them a call
            whose inputs, working set and plan together exceed
            ``statistics.max_memory_gb`` (the message lists the parts).
        """
        self.plan = None
        self._call_t_g0 = None
        self._check_call(state, particle_offset, realization_id)
        t_g0, epoch = self._call_origin(
            ds=ds, sim_time_start=sim_time_start, start_time_idx=start_time_idx,
            file_times=file_times, n_time_total=n_time_total, on_exhausted=on_exhausted,
            temporal_interp=temporal_interp, dt=float(dt), direction=int(direction),
            start_step_i=int(start_step_i), record_t_g0=record_t_g0)
        clock = StatsClock(t_g0=t_g0, dt=float(dt), direction=int(direction),
                           units=None if epoch is None else epoch[0],
                           calendar=None if epoch is None else epoch[1])
        if int(start_step_i) > 0 or self.restart is not None:
            clock = self._resume_clock(clock, int(start_step_i))
        plan = self._make_plan(clock=clock, state=state, mesh=mesh, mode=mode,
                               numerics=numerics, start_step_i=start_step_i, n_steps=n_steps)
        if self.continue_store:
            base_all, base_windowed, table_max = self._base_generation_bytes()
            call_windowed = sum(math.prod(int(n) for n in shape) * 8
                                for arrays in plan.shapes.values()
                                for dims, shape in arrays.values() if "window" in dims)
            # the base's dense arrays, held through the commit, plus the larger
            # of: one table array while the tables are read and hashed, or the
            # merged arrays of windows that grow in the fold
            base = base_all + max(table_max, base_windowed + call_windowed)
            mem = list(self.memory)
            at = next((i for i, (k, _v) in enumerate(mem) if k == "total"), len(mem))
            mem.insert(at, ("base generation", base))
            self.memory = [(k, v + base) if k == "total" else (k, v) for k, v in mem]
            plan = dataclasses.replace(plan, nbytes_working=int(plan.nbytes_working) + base)
        # the memory cap, stage 2: the call's working set once the inputs are decoded
        need = int(self.inputs.nbytes) + plan.nbytes_working + plan.nbytes_plan
        cap = float(self.cfg.max_memory_gb) * 2 ** 30
        if need > cap:
            part_lines = []
            for k, v in self.memory:
                if k in ("total", "write volume"):
                    continue
                if k == "resident snapshots":
                    vnames = ", ".join(self.variable_bytes)
                    tag = f" ({vnames})" if vnames else ""
                    part_lines.append(f"resident snapshots {v} B{tag} of statistics.variables")
                elif k == "particle state" and self._memory_kw:
                    sb = {n: int(b) for n, b in (self._memory_kw.get("state_bytes") or {}).items()
                          if int(b) > 0}
                    if int(self._memory_kw.get("set_state_bytes") or 0) > 0:
                        sb["end record"] = int(self._memory_kw["set_state_bytes"])
                    tag = f" ({', '.join(f'{n} {b} B' for n, b in sb.items())})" if sb else ""
                    part_lines.append(f"particle state {v} B{tag}")
                else:
                    part_lines.append(f"{k} {v} B")
            lines = "; ".join(part_lines)
            raise ValueError(
                f"statistics.max_memory_gb: the statistics of this run need {need} B "
                f"({format_bytes(need)}: the inputs, the working set and the plan), above the "
                f"cap of {self.cfg.max_memory_gb:g} GiB ({int(cap)} B); the parts: {lines}; "
                "valid: a larger statistics.max_memory_gb, or fewer bins")
        self._call_t_g0 = float(t_g0)
        self.plan = plan

    def _base_generation_bytes(self) -> Tuple[int, int, int]:
        """The bytes of the generation the restart of a continued set names,
        from the array metadata of the store at :attr:`store_path`:
        ``(dense arrays (coordinates left out), those with a window dim, the
        largest table array)``."""
        import zarr

        from .store import _dim_names, _gen_name

        meta = (self.restart or {}).get("meta") or {}
        gen = meta.get("generation")

        def nbytes(arr) -> int:
            return math.prod(int(n) for n in arr.shape) * int(arr.dtype.itemsize)

        try:
            gen_grp = zarr.open_group(str(self.store_path), mode="r")[_gen_name(int(gen))]
            total = windowed = table_max = 0
            for _item, g in gen_grp["dense"].groups():
                for _name, arr in g.arrays():
                    if arr.attrs.get("kelp_role") != "coordinate":
                        b = nbytes(arr)
                        total += b
                        if "window" in _dim_names(arr):
                            windowed += b
            if "tables" in gen_grp:
                for _item, g in gen_grp["tables"].groups():
                    for _name, arr in g.arrays():
                        table_max = max(table_max, nbytes(arr))
        except Exception as exc:  # no store, no such generation, unreadable metadata
            raise ValueError(
                f"statistics: the base generation {gen} of the store {self.store_path} cannot "
                f"be read ({type(exc).__name__}: {exc}); the continued call sums it with its "
                "counts; valid: the store and the restart of the interrupted run") from None
        return int(total), int(windowed), int(table_max)

    # -- summary -----------------------------------------------------------

    def summary_lines(self, *, peak: Optional[int] = None,
                      checkpoint_freq: int = 0) -> List[str]:
        """The printed summary of the statistics of a run (after :meth:`preflight`).

        The first line starts with ``"  Statistics:"`` and names the item
        count, the store path, the trajectory selection, the peak estimate
        (``peak``: the run's peak across realizations; default this call's
        inputs + working set + plan) and the cap; then one line per item
        (name, type, ``by``, number of bins, bytes), one line for the shared
        parts (the inputs, counted once for every realization, and the
        working parts of the call) and one ``write volume`` line (the dense
        snapshot times the generations: one per checkpoint of the call and
        the final one).  With particle weights a ``weights:`` line follows the
        item lines: the quantum and the units, ``max |q_p|`` and the largest
        relative rounding error.  A ``pair_separation`` item's line names its
        ages, separation bins, moments, scales and exit-time bins, the bins and
        bytes, its state of 28 B per pair with the total, its rows of 39 B and
        the quantum of ``separation``; with ``statistics.pairs`` a ``pairs:``
        line follows the ``weights:`` line, and the shared parts name the pair
        index (16 B per pair) when there is a pair.  Each derived scalar of
        ``statistics.derived`` gets one ``derived:`` line after the item
        lines (:func:`~kelp.statistics.config.derived_line`: the formula, its
        inputs and the run's ``data.ts_convention``); without
        ``statistics.derived`` there is none.
        """
        plan = self.plan
        if plan is None or self._memory_kw is None:
            raise RuntimeError("statistics: summary_lines() before preflight()")
        n = int(plan.n_steps)
        cf = int(checkpoint_freq or 0)
        n_gen = (n // cf + (1 if n % cf else 0)) if cf > 0 and n > 0 else 1
        mem = dict(memory_estimate(self.cfg, n_generations=n_gen, **self._memory_kw))
        if peak is None:
            peak = int(self.inputs.nbytes) + plan.nbytes_working + plan.nbytes_plan
        cap = float(self.cfg.max_memory_gb) * 2 ** 30
        k = len(self._items)
        out = [f"  Statistics:        {k} item{'s' if k != 1 else ''}, store "
               f"{self.store_path if self.store_path is not None else '(none)'}, "
               f"trajectories={self.trajectories.kind}, peak {format_bytes(peak)} "
               f"({int(peak)} B), cap {self.cfg.max_memory_gb:g} GiB ({int(cap)} B)"]
        for name, item in self._items.items():
            primary = getattr(item, "primary_array", "count")
            if primary is None:
                per_p = int(item.state_bytes_for(1, three_d=plan.three_d))
                total = int(item.state_bytes_for(self.n_particles, three_d=plan.three_d))
                out.append(f"    {name} ({item.type}): table, {per_p} B per particle "
                           f"({format_bytes(total)})")
                continue
            shapes = plan.shapes[name]
            nbytes = sum(mem[f"{name}.{arr}"] for arr in shapes)
            bins, bin_parts = item_bins(primary, shapes)
            if item.type == "pair_separation":
                q = plan.quantities.get("separation")
                body = _pair_item_body(
                    item.spec.options, bins=f"{bins} bins ({format_bytes(nbytes)})",
                    n_pairs=int(self.pairs.n) if self.pairs is not None else 0,
                    quantum=None if q is None else q.quantum,
                    units=None if q is None else q.units)
                out.append(f"    {name} ({item.type}, by [{', '.join(item.spec.by)}]): {body}")
                continue
            suffix = ""
            if item.type == "snapshots" and item.spec.options.get("per_particle", False):
                bp = 25 if plan.three_d else 17
                suffix = f"; positions table {bp} B per particle and age"
            if item.type == "crossings" and item.spec.options.get("first_of_set", False):
                suffix = "; first line reached: 21 B per particle"
            out.append(f"    {name} ({item.type}, by [{', '.join(item.spec.by)}]): "
                       f"{bins} bins{bin_parts}, {format_bytes(nbytes)}{suffix}")
        for dname, (theta, salinity, _offset) in self.derived.items():
            out.append("    " + derived_line(dname, theta, salinity,
                                             self.variable_units.get(theta),
                                             self.ts_convention))
        out.extend("    " + line for line in derived_label_lines(self.cfg))
        out.extend(alive_only_lines(self.cfg, self.declared))
        if self.weights is not None:
            out.append("    " + self.weights.summary_line())
        if self.pairs is not None:
            out.append("    " + self.pairs.summary_line())
        if self.groups is not None and self.cfg.groups is not None:
            ng = int(self.groups.values.size)
            out.append(f"    groups: {self.cfg.groups.file}, "
                       f"{ng} group{'s' if ng != 1 else ''}")
        if self.cfg.classes is not None:
            out.append(f"    classes: {int(self.cfg.classes.count)} "
                       f"(seed {int(self.cfg.classes.seed)})")
        if self._records is not None:
            out.append(f"    end record: {38 if plan.track_reason else 37} B per particle")
        if self.cfg.seed_grid is not None:
            shape_str = " x ".join(str(d) for d in self.cfg.seed_grid)
            out.append(f"    seed lattice: {shape_str} per pulse")
        shared_parts = [
            f"inputs {format_bytes(mem['inputs'])} ({mem['inputs']} B, once for every realization)",
            f"scratch {format_bytes(mem['scratch'])}",
            f"prev_state {format_bytes(mem['prev_state'])}",
            f"event buffers {format_bytes(mem['event buffers'])}",
            f"particle state {format_bytes(mem['particle state'])}",
            f"checkpoint copies {format_bytes(mem['checkpoint copies'])}",
        ]
        if "sampler scratch" in mem:
            shared_parts.append(f"sampler scratch {format_bytes(mem['sampler scratch'])}")
        if "resident snapshots" in mem:
            shared_parts.append(f"resident snapshots {format_bytes(mem['resident snapshots'])}")
        if "pair index" in mem:
            shared_parts.append(f"pair index {format_bytes(mem['pair index'])}")
        if "parallel partials" in mem:
            shared_parts.append(f"parallel partials {format_bytes(mem['parallel partials'])}")
        base_mem = dict(self.memory).get("base generation")
        if base_mem is not None:
            shared_parts.append(f"base generation {format_bytes(base_mem)}")
        out.append("    shared: " + ", ".join(shared_parts))
        out.append(f"    write volume: {format_bytes(mem['write volume'])} "
                   f"({n_gen} generation{'s' if n_gen != 1 else ''})")
        return out

    # -- the dynamic weight --------------------------------------------------

    def _refresh_weights(self, state, where: str) -> None:
        """``q_p = rint(value / quantum)`` of the weights property of ``state``,
        in place; ``ValueError`` when a value is not finite or beyond ``max``
        (the message names the first such particle and ``where``)."""
        from .weights_kernel import quantise_dynamic
        w = self.weights
        q, flags = self._dynamic_q
        values = state.extras[w.property]
        if quantise_dynamic(values, w.quantum, w.max, q, flags):
            raise failing_value(w.property, w.max, values, np.flatnonzero(flags),
                                particle_offset=self.particle_offset, where=where)

    def _start_dynamic_weights(self, state) -> np.ndarray:
        """Allocate and fill ``q_p`` from the state the call starts with; the items'
        read-only view of the buffer :meth:`_refresh_weights` writes."""
        w, n = self.weights, self.n_particles
        values = state.extras.get(w.property)
        if (not isinstance(values, np.ndarray) or values.dtype != np.float64
                or values.shape != (n,)):
            raise ValueError(
                f"statistics.weights.property: the state has no float64 property {w.property!r} "
                f"of {n} particles; valid: a state from the run's modules "
                "(run_single_realization builds it)")
        self._dynamic_q = (np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.uint8))
        self._refresh_weights(state, "at the start of the run")
        view = self._dynamic_q[0].view()
        view.flags.writeable = False
        return view

    # -- begin -------------------------------------------------------------

    def begin(self, *, mesh, state, mode, numerics, t_g0: float, on_axis: bool,
              epoch: Optional[Tuple[str, str]], dt: float, direction: int, start_step_i: int,
              n_steps: int, particle_offset: int, realization_id: int,
              restart_path: Optional[str] = None,
              max_age_steps: Optional[int] = None) -> None:
        """Build the working context of the call from the plan and start the items.

        Called by ``run_single_realization`` once its record clock origin is
        known.  Without a :meth:`preflight` for this set the plan is made
        here first, from the loop's own origin and epoch (a resumed call
        needs its preflight: ``RuntimeError``).  Then it asserts that the
        loop's origin is bit-identical to the one preflight computed for the
        call and that the cohort table of the state equals the plan's
        (``RuntimeError`` otherwise: preflight was made for another call),
        builds the :class:`~kelp.statistics.base.RunContext` (and, when
        :attr:`sample_needs` is not empty, the endpoint sampler of
        :mod:`kelp.statistics.sampler`), calls every
        item's ``start`` and creates the store at :attr:`store_path` (an
        existing tree there is replaced; no store without a path), with one
        row stream per item that logs rows.  It makes no refusal of its own.

        ``restart_path`` is the call's standalone statistics restart file.  A
        fresh call (no restart) that creates a store removes a file left
        there by an earlier run just before the store is replaced: that
        restart names a generation of the store being deleted, and a kill
        before this call's first checkpoint would leave it loadable.

        A resumed call runs on the restart's clock (the plan's), takes the
        per-particle cohorts and the cohort table from the restart and hands
        every item its restart state (``start(ctx, state_in)``); its store
        records ``resumed_from = {"store_uuid", "generation", "step"}`` of
        the restart.  A continued set (``continue_store``) creates no store:
        it reopens the store at :attr:`store_path` from the generation G its
        restart names (``StatisticsStore.reopen``, refused when the store's
        ``store_uuid`` differs or G is not complete; the other generations
        and the row parts G does not list are removed, the streams continue
        from G's parts), writes no root attribute and leaves the restart file
        in place; :attr:`generation` starts at G.

        With a dynamic weight (``statistics.weights.property``) the state must
        hold the property (float64, one value per particle) with every value
        finite and within ``statistics.weights.max`` (``ValueError``, before
        the store is created or replaced); its integers are the first
        ``RunContext.weight_q``.

        ``max_age_steps`` is the run's resolved maximum particle age in steps
        (None without ``time.max_age_days``).  Before any other work a call
        whose ``max_age_steps`` is set while the set was built without the
        key, or the reverse, is refused (``RuntimeError``): the item shapes
        follow the set's flag.
        """
        if (max_age_steps is not None) != self.expiry:
            raise RuntimeError(
                "statistics: the set was built for time.max_age_days "
                f"{'set' if self.expiry else 'not set'} but the call runs with "
                f"max_age_steps={max_age_steps}")
        t_g0 = float(t_g0)
        if self.plan is None:
            if self.restart is not None:
                raise RuntimeError(
                    "statistics: a call resumed from a statistics restart needs preflight "
                    "(which checks the restart) before begin")
            self._call_t_g0 = t_g0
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
        call_t_g0 = clock.t_g0 if self._call_t_g0 is None else self._call_t_g0
        if float.hex(t_g0) != float.hex(call_t_g0):            # bit for bit (-0.0 too)
            raise RuntimeError(
                f"statistics: the step loop's record clock origin t_g0 = {float.hex(t_g0)} "
                f"differs from the one preflight computed for this call, "
                f"{float.hex(call_t_g0)}; preflight was made for another call")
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
        resumed = self.restart is not None
        if resumed:                                     # cohorts carried by the restart
            release_step = _release_steps(state)
            cohort, _table = self._restart_cohorts()
            if cohort is not None:
                cohort = np.array(cohort, dtype=np.int32, copy=True)
        else:
            release_step, cohort, table = _particle_keys(state, mesh, self.cfg, self.inputs,
                                                         clock, numerics=numerics)
            if not _tables_equal(table, plan.cohort_table):
                raise RuntimeError(
                    "statistics: the cohort table of the call's particles differs from the "
                    "cohort table preflight computed for it; preflight was made for another "
                    "state")
        angles = getattr(mesh, "rotation_angles", None)
        if angles is not None:
            from ..core.rotation import euler_matrix
            self._R = euler_matrix(*angles)
        else:
            self._R = None
        self._sampler = None
        if self.sample_needs:
            from .sampler import EndpointSampler
            self._sampler = EndpointSampler(mesh=mesh, mode=mode, numerics=numerics,
                                            three_d=plan.three_d, R=self._R,
                                            dump=self.sample_dump,
                                            variables=self.cfg.variables)
        if (any(getattr(item, "needs_release_positions", False)
                for item in self._items.values())
                or self._writes_release_columns()):
            rlon, rlat, rz = _release_positions(state, mesh, numerics)
            rlon = np.array(rlon, dtype=np.float64, copy=True)
            rlat = np.array(rlat, dtype=np.float64, copy=True)
            rz = np.array(rz, dtype=np.float64, copy=True)
            for arr in (rlon, rlat, rz):
                arr.flags.writeable = False
        else:
            rlon = rlat = rz = None
        if self.cfg.classes is not None:
            from .hashing import hash_classes
            gids = np.int64(self.particle_offset) + np.arange(self.n_particles, dtype=np.int64)
            hcls = hash_classes(self.cfg.classes.seed, int(self.cfg.job), gids,
                                self.cfg.classes.count)
            hcls.flags.writeable = False
        else:
            hcls = None
        if isinstance(self.weights, DynamicWeights):
            weight_q = self._start_dynamic_weights(state)
        else:
            weight_q = None if self.weights is None else self.weights.q
        self.ctx = RunContext(
            clock=clock, n_particles=self.n_particles, particle_offset=self.particle_offset,
            start_step=plan.start_step, n_steps=plan.n_steps, planned_steps=plan.planned_steps,
            three_d=plan.three_d, track_reason=plan.track_reason, release_step=release_step,
            cohort=cohort, cohort_table=plan.cohort_table, windows=plan.windows,
            inputs=self.inputs, weight_q=weight_q,
            quantities=plan.quantities, beyond_max=plan.beyond_max,
            variable_units=plan.variable_units, job=int(self.cfg.job),
            release_lon=rlon, release_lat=rlat, release_z=rz,
            group=None if self.groups is None else self.groups.index,
            hash_class=hcls, derived=self.derived, ts_convention=self.ts_convention)
        restart_arrays = ((self.restart or {}).get("arrays") or {}) if resumed else {}
        if self._records is not None:
            self._records.start(self.ctx, (restart_arrays.get("_set") or {}) if resumed else None)
        for name, item in self._items.items():
            item.start(self.ctx, restart_arrays.get(name, {}) if resumed else None)
        self.generation = 0
        self._to_retire = None
        self._base_generation = None
        self._streams = {}
        self.store = None
        if self.store_path is not None:
            if self.continue_store:
                meta = (self.restart or {}).get("meta") or {}
                base = int(meta["generation"])
                self.store = StatisticsStore.reopen(self.store_path,
                                                    store_uuid=meta.get("store_uuid"),
                                                    generation=base)
                self.generation = base
                self._base_generation = base
            else:
                if not resumed and restart_path is not None and os.path.lexists(restart_path):
                    os.remove(restart_path)
                self.store = StatisticsStore.create(self.store_path, self._root_attrs(),
                                                    fmt=store_format(self.cfg))
            for name, item in self._items.items():
                for sname, spec in item.streams().items():
                    subkey = spec.subkey if isinstance(spec.subkey, str) else list(spec.subkey)
                    self._streams[(name, sname)] = self.store.stream(
                        name, spec.columns, subkey, name=sname, step_columns=spec.step_columns)

    def _root_attrs(self) -> Dict[str, Any]:
        """The root attributes of the store (``kelp_statistics_format`` and
        ``store_uuid`` are added by the store)."""
        from .. import __version__

        ctx, cfg = self.ctx, self.cfg
        scope = self._scope()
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
        if self.expected_particles is not None:
            attrs["expected_particles"] = list(self.expected_particles)
        if (store_format(cfg) == 2 and self.plan is not None
                and self.plan.release_fingerprint is not None):
            attrs["release_fingerprint"] = self.plan.release_fingerprint
        if self._records is not None:
            attrs["end_status_codes"] = list(self._records.end_status_codes)
        if cfg.seed_grid is not None:
            attrs["seed_grid"] = [int(d) for d in cfg.seed_grid]
        if self.compat is not None:
            attrs["compat"] = self.compat
        if self.restart is not None:
            meta = self.restart.get("meta") or {}
            attrs["resumed_from"] = {"store_uuid": meta.get("store_uuid"),
                                     "generation": meta.get("generation"),
                                     "step": meta.get("step")}
        return attrs

    # -- update ------------------------------------------------------------

    def update(self, prev_state, state, g: int, fields: Optional[StepFields] = None) -> None:
        """Hand every item the view of global step ``g``.

        ``prev_state`` is the state before the step (after its release
        activation), ``state`` the state after the step, the periodic fold
        and the beaching hook.  Rotated meshes: both positions are converted
        to geographic with :func:`~kelp.statistics.grids.geographic_positions`
        (all threads; equal to the trajectory file's positions to rounding,
        not bit for bit).  Nothing is written into either state.  With a
        store, the event rows of the step are taken from the items and
        appended to their streams.

        ``fields`` is the forcing of the step (the step loop passes it only
        when :attr:`sample_needs` is not empty): the set's sampler is bound
        to it for the call, so the items' ``StepView.sample`` reads it, and
        every reference to it is dropped before the call returns.

        A dynamic weight is taken from ``state`` first, before any item, so
        every item adds the weight of the end of this step; a value that is
        not finite or beyond ``statistics.weights.max`` raises ``ValueError``
        with nothing counted for the step.
        """
        if self._dynamic_q is not None:
            self._refresh_weights(state, f"at the end of step {int(g)}")
        if self._R is not None:
            lon0, lat0 = geographic_positions(prev_state.lon, prev_state.lat, self._R)
            lon1, lat1 = geographic_positions(state.lon, state.lat, self._R)
        else:
            lon0, lat0, lon1, lat1 = prev_state.lon, prev_state.lat, state.lon, state.lat
        sampler = self._sampler if fields is not None else None
        if sampler is not None:
            sampler.bind(g, prev_state, state, fields)
        try:
            view = StepView(g, self.ctx, prev_state, state, lon0, lat0, lon1, lat1,
                            sampler=sampler, shared_picks=self._shared_picks,
                            band_fields=self._band_fields)
            for item in self._items.values():
                item.update(view)
            if self._records is not None:
                self._records.update(view)
        finally:
            if sampler is not None:
                sampler.unbind()
        self._take_rows()

    def _take_rows(self) -> None:
        """Move the items' event rows to their streams (with a store only)."""
        names = {name for name, _s in self._streams}
        for name in [n for n in self._items if n in names]:
            for sname, rows in self._items[name].take_stream_rows().items():
                if rows is None:
                    continue
                stream = self._streams.get((name, sname))
                if stream is None:
                    raise ValueError(f"statistics item {name!r}: rows of stream {sname!r}, "
                                     "which the item does not declare in streams()")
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
            if cov.g_last < cov.g_first:
                return np.zeros(windows.keys.size, dtype=bool)
            lb = int(item.window_lookback_steps(ctx.clock))
            met = _clock.resolve_windows(self.inputs.window_specs[wname], ctx.clock,
                                         max(0, cov.g_first - lb), cov.g_last)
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

        A continued set (``continue_store``) folds the generation G it
        started from with the call's own contents: the dense snapshot,
        coordinates and item attributes are ``merge.fold_legs`` of G (read
        again at every commit, checksums verified) and of the call's snapshot
        (its windows trimmed by the call's own coverage); the rows are G's
        parts and the call's; the tables are the call's; the covered steps
        and every item's coverage start at the store's first step
        (``StatisticsStore.first_step``), so the record equals the record of
        the uncut run.

        Returns
        -------
        dict
            The restart payload ``{"meta": {...}, "arrays": {...}}``.
            ``meta``: ``format``, ``store_uuid`` (None without a store),
            ``generation``, ``step`` (the last covered global step),
            ``compat`` (the compatibility record, or None), ``job``,
            ``realization``, ``particle_range``, ``planned_steps`` and
            ``clock`` (``dt``, ``direction``, ``units``, ``calendar``,
            ``t_g0_hex``).  ``arrays``: item name -> array name ->
            :class:`~kelp.statistics.base.StateArray` (copies): under
            ``_set`` with cohorts the per-particle ``cohort`` (int32, dims
            ``("particle",)``) and the cohort table columns
            ``cohort_table__<column>`` (dims ``("cohort",)``), and with
            ``statistics.end_record`` the end-record state; under each item
            with checkpoint state its ``state_out()``.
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
        continued = self._base_generation is not None
        if self.store is not None:
            g_store = self.store.first_step if continued else g_first
            self._take_rows()
            dense: Dict[str, Dict[str, DenseArray]] = {}
            coords: Dict[str, Dict[str, np.ndarray]] = {}
            coord_dims: Dict[str, Dict[str, str]] = {}
            item_attrs: Dict[str, Dict[str, object]] = {}
            coverage: Dict[str, dict] = {}
            for name, item in self._items.items():
                cov = self._coverage(name, item, g_first, g_end)
                coverage[name] = dataclasses.asdict(
                    self._coverage(name, item, g_store, g_end) if continued else cov)
                d = item.commit()
                c = item.coords()
                cd_fn = getattr(item, "coord_dims", None)
                cd = dict(cd_fn()) if cd_fn is not None else {k: k for k in c}
                attrs = dict(item.attrs())
                bands = {label: self.inputs.provenance[f"labels.{label}"]["sha256"]
                         for _, label in self._band_endpoints[name]}
                if bands:
                    attrs["derived_label_sha256"] = bands
                if item.spec.options.get("weighted", False) and self.weights is not None:
                    attrs["weight_quantum"] = float(self.weights.quantum)
                    if self.weights.units is not None:
                        attrs["weight_units"] = str(self.weights.units)
                    if isinstance(self.weights, DynamicWeights):
                        attrs["weight_property"] = str(self.weights.property)
                        attrs["weight_max"] = float(self.weights.max)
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
            if continued:
                dense, coords, coord_dims, item_attrs = self._fold_base(
                    dense, coords, coord_dims, item_attrs, tables)
            self.store.commit_generation(n, covered=(g_store, g_end), dense=dense,
                                         coords=coords, item_attrs=item_attrs, tables=tables,
                                         coverage=coverage, coord_dims=coord_dims)
            del dense, tables                   # one copy of the state at a time
        arrays: Dict[str, Dict[str, StateArray]] = {}
        own: Dict[str, StateArray] = {}
        if ctx.cohort is not None:
            own["cohort"] = StateArray(np.asarray(ctx.cohort, dtype=np.int32).copy(),
                                       ("particle",))
            for col, v in (ctx.cohort_table or {}).items():
                own[f"{_COHORT_TABLE}{col}"] = StateArray(np.asarray(v).copy(), ("cohort",))
        if self._records is not None:
            own.update(self._records.arrays())
        if own:
            arrays["_set"] = own
        for name, item in self._items.items():
            out = item.state_out()
            if out:
                arrays[name] = dict(out)
        if self.generation > 0 and self.generation != self._base_generation:
            self._to_retire = self.generation
        self.generation = n
        clock = ctx.clock
        meta = {
            "format": store_format(self.cfg),
            "store_uuid": None if self.store is None else self.store.uuid,
            "generation": n,
            "step": g_end,
            "compat": self.compat,
            "job": int(self.cfg.job),
            "realization": self.realization_id,
            "particle_range": [self.particle_offset, self.particle_offset + self.n_particles],
            "planned_steps": self.planned_steps,
            "clock": {"dt": clock.dt, "direction": clock.direction, "units": clock.units,
                      "calendar": clock.calendar, "t_g0_hex": float.hex(clock.t_g0)},
        }
        return {"meta": meta, "arrays": arrays}

    def _fold_base(self, dense, coords, coord_dims, item_attrs, tables):
        """The call's dense snapshot folded with the base generation by the
        legs rule (``merge.fold_legs``); returns ``(dense, coords, coord_dims,
        item_attrs)`` in the form :meth:`StatisticsStore.commit_generation`
        takes."""
        from .merge import fold_legs
        from .store import read_generation

        # every table array is read and hashed, only the cohort table is kept
        base = read_generation(self.store.path, self._base_generation, verify=True,
                               keep_table=lambda item, _name, dims: (
                                   item == "_set" and tuple(dims) == ("cohort",)))
        leg = {
            "dense": {item: {name: (np.asarray(da.data), tuple(da.dims))
                             for name, da in arrays.items()} for item, arrays in dense.items()},
            "coords": {item: {name: (np.asarray(c),
                                     (str(coord_dims.get(item, {}).get(name, name)),))
                              for name, c in cs.items()} for item, cs in coords.items()},
            "item_attrs": item_attrs,
            "tables": {"_set": {name: (np.asarray(sa.data), tuple(sa.dims))
                                for name, sa in tables["_set"].items()}},
        }
        folded = fold_legs(base, leg, self.ctx.clock, consume_base=True)
        del base, leg
        out_dense = {item: {name: DenseArray(a, dims) for name, (a, dims) in arrays.items()}
                     for item, arrays in folded["dense"].items()}
        out_coords = {item: {name: a for name, (a, _dims) in cs.items()}
                      for item, cs in folded["coords"].items()}
        return out_dense, out_coords, folded["coord_dims"], folded["item_attrs"]

    def _writes_release_columns(self) -> bool:
        """True when any ``snapshots`` item sets ``per_particle: true``."""
        return any(it.type == "snapshots" and bool(it.options.get("per_particle", False))
                   for it in self.cfg.items)

    def _set_table(self) -> Dict[str, StateArray]:
        """``tables/_set``: ``particle`` (int64 global indices); with
        cohorts, ``cohort`` (int32 per particle) and the cohort table columns
        (dim ``cohort``); with ``statistics.end_record`` the end-record
        columns (``end_n``, ``end_status``, ``end_reason``, ``end_lon``,
        ``end_lat``, ``end_z``, ``resuspensions``); when a ``snapshots`` item
        sets ``per_particle: true``, the per-particle release columns."""
        ctx = self.ctx
        out = {"particle": StateArray(
            self.particle_offset + np.arange(self.n_particles, dtype=np.int64), ("particle",))}
        if ctx.cohort is not None:
            out["cohort"] = StateArray(np.asarray(ctx.cohort, dtype=np.int32).copy(),
                                       ("particle",))
            for col, v in (ctx.cohort_table or {}).items():
                out[col] = StateArray(np.asarray(v).copy(), ("cohort",))
        if self._records is not None:
            out.update(self._records.arrays())
        if self._writes_release_columns():
            out.update(release_columns(ctx))
        return out

    def retire_previous(self) -> None:
        """Remove the generation before the last committed one (nothing when
        there is none, or it was removed already).  The base generation of a
        continued set is never removed here (every commit of the call reads
        it): :meth:`retire_base` removes it."""
        n = self._to_retire
        if n is not None and self.store is not None:
            self.store.retire_generation(n)
        self._to_retire = None

    def retire_base(self) -> None:
        """Remove the base generation of a continued set after the call's
        last restart (when a later generation was committed), then forget it;
        nothing for a set that created its store or committed nothing."""
        n = self._base_generation
        if n is not None and self.store is not None and self.generation > n:
            self.store.retire_generation(n)
            self._base_generation = None

    def generation_lines(self) -> List[str]:
        """Status lines to print after a generation commit (e.g. pending buffer
        occupancy and high-water mark for ``field_events`` items with holds)."""
        out: List[str] = []
        for item in self._items.values():
            line = item.generation_line()
            if line is not None:
                out.append(line)
        return out

    # -- trajectory selection (pure functions of statistics.trajectories) ---

    def selection(self, particle_offset: int, n_particles: int) -> Optional[np.ndarray]:
        """The particles whose trajectories the run writes, as local indices.

        Parameters
        ----------
        particle_offset : int
            The global index of the call's first particle.
        n_particles : int
            The call's particles.

        Returns
        -------
        numpy.ndarray or None
            ``None`` for ``all``; for ``every_nth: N`` and ``sample: p`` the
            selected local indices (int64, ascending), so the selection of a
            shard is the selection of the whole run; an empty array for
            ``none``.
        """
        return select_trajectories(self.trajectories, particle_offset, n_particles,
                                   job=self.cfg.job)

    def n_trajectories(self, particle_offset: int, n_particles: int) -> Optional[int]:
        """The number of trajectories the run writes: ``n_particles`` for
        ``all``, the size of :meth:`selection` for ``every_nth`` and
        ``sample``, ``None`` for ``none`` (no trajectory file)."""
        kind = self.trajectories.kind
        if kind == "all":
            return int(n_particles)
        if kind == "none":
            return None
        return int(self.selection(particle_offset, n_particles).size)

    def trajectory_attrs(self, particle_offset: int, n_particles: int) -> Dict[str, object]:
        """The attributes a thinned trajectory file carries: ``{}`` for
        ``all`` and ``none``; for ``every_nth: N``
        ``{"statistics_trajectories": "every_nth:<N>", "n_particles_run":
        n_particles}``; for ``sample: p``
        ``{"statistics_trajectories": "sample:<p>:<seed>" (or "sample:1.0"),
        "n_particles_run": n_particles}`` (``particle_offset`` is not used:
        the selection's ids are global)."""
        del particle_offset
        kind = self.trajectories.kind
        if kind == "every_nth":
            return {"statistics_trajectories": f"every_nth:{int(self.trajectories.n)}",
                    "n_particles_run": int(n_particles)}
        if kind == "sample":
            p = float(self.trajectories.p)
            seed = self.trajectories.seed
            tag = f"sample:{p!r}" if seed is None else f"sample:{p!r}:{int(seed)}"
            return {"statistics_trajectories": tag,
                    "n_particles_run": int(n_particles)}
        return {}


# ---------------------------------------------------------------------------
# The compatibility record and the expected particle range
# ---------------------------------------------------------------------------

#: Keys of the run sections a store's compatibility record leaves out: the
#: destinations, the seed file and its place in the release, the output
#: and I/O settings that change no trajectory, and ``data.ts_convention``
#: (recorded only as ``teos10``: in the ``statistics`` section inside each
#: ``derived`` entry, and in ``run.data`` by ``resume.run_sections`` when a
#: module of the run reads it).
_COMPAT_SKIP = {
    "data": ("output_path", "inicloud", "particle_offset", "ts_convention", "fill_gaps"),
    "numerics": ("output_freq", "output_flush_every", "checkpoint_freq", "prefetch_size",
                 "prefetch_background",
                 "shared_fields_dir", "shared_fields_generation", "resume",
                 "max_wall_minutes", "stop_every", "output_float32"),
}
#: Keys dropped from the compatibility record while at their ``None`` default
#: so stores written without them stay byte-identical.
_COMPAT_DROP_IF_NONE = {"mode": ("w_source",),
                        "time": ("max_age_days", "release_dates"),
                        "mesh": ("wet_mask_vars",),
                        "data": ("aux_streams", "maps", "eddy_velocity")}


def _canonical_json(obj: Any) -> str:
    """Canonical JSON text: mapping keys sorted, lists in their order."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def _section(obj: Any) -> Dict[str, str]:
    text = _canonical_json(obj)
    return {"text": text, "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}


def compat_record(config, mesh, *, temporal_interp: bool, composition: Optional[str],
                  time_averaging: Optional[str], inputs: ResolvedInputs,
                  weights: Union[ParticleWeights, DynamicWeights, None] = None,
                  pairs: Optional[ParticlePairs] = None) -> Dict[str, dict]:
    """The compatibility record of a statistics store.

    Five sections, a sixth with ``weights``, a seventh with ``pairs`` and an
    eighth with a configured physics module,
    each kept as its canonical JSON text (mapping keys sorted, every list in its order) with the
    SHA-256 of that text:

    - ``run``: ``mode``, ``numerics``, ``mesh``, ``data`` and ``time`` of the
      configuration (``dataclasses.asdict``) without ``data.output_path``,
      ``data.inicloud``, ``data.particle_offset``, ``data.ts_convention``,
      ``numerics.output_freq``,
      ``output_flush_every``, ``checkpoint_freq``, ``prefetch_size``,
      ``prefetch_background``, ``shared_fields_dir``, ``shared_fields_generation``,
      ``resume``, ``max_wall_minutes``, ``stop_every`` and ``output_float32``
      (``data.aux_streams``, ``data.maps`` and ``data.eddy_velocity`` only when set, in
      their canonical form;
      ``data.ts_convention`` is there as ``teos10`` when a module reads it);
    - ``resolved``: what the run resolved — ``dt``, ``integrator``,
      ``temporal_interp``, the diffusion composition, the time averaging,
      ``uv_interp``, ``w_interp``, ``sample_interp``,
      ``temporal_reconstruction``, the rotation angles, the grid-hash cell,
      ``exact_nearest``, ``track_failure_reason`` and the kelp version,
      ``moving_layers`` (where the thickness of the cell sides comes from) only
      when the layers move, ``moving_layers_from`` only when their motion is read from
      ``data.ncinput_scalars``, and ``primary_scalars`` (the variables of the
      run's own output the modules read once per step) only when there are any;
    - ``data_stat``: ``(name, size, mtime)`` of the mesh path, of every
      set ``data.ncinput*`` path and of every path of each auxiliary stream
      (``aux_streams.<name>``) and map (``maps.<name>``), and of the files of the
      eddy-induced velocity (``eddy_velocity``) (``resume.path_fingerprint``);
    - ``statistics``: ``StatisticsConfig.compat_dict(ts_convention=
      config.data.ts_convention)`` (the convention enters each ``derived``
      entry, and only as ``teos10``);
    - ``provenance``: the SHA-256 of every statistics input;
    - ``weights`` (only with ``weights``): ``record_section(weights.record())``
      — the quantum, the units, the particles, ``sum_q`` (an exact JSON
      integer) and the SHA-256 of the ``q_p`` bytes; for a dynamic weight
      the property, the quantum, ``max``, the units and the particles;
    - ``pairs`` (only with ``pairs``): ``record_section(pairs.record())`` —
      ``max_cluster``, the pair count ``pairs`` and the SHA-256 of the
      int64 cluster ids of the run's particles (tiled by ``time.n_pulses``);
    - ``modules`` (only when ``config.modules`` is not empty):
      ``resume.modules_section(config)`` — per module its canonical config,
      its id and its version.

    Parameters
    ----------
    config : AppConfig
    mesh : Mesh
        The run's mesh (its rotation angles and grid-hash cell).
    temporal_interp : bool
    composition : str or None
        The resolved diffusion composition (None without diffusion).
    time_averaging : str or None
        The resolved time averaging of the run.
    inputs : ResolvedInputs
    weights : ParticleWeights or DynamicWeights, optional
        The weights of the set's particles (``statistics.weights``).
    pairs : ParticlePairs, optional
        The resolved pairs of the set's particles (``statistics.pairs``).

    Returns
    -------
    dict
        ``{section: {"text": str, "sha256": str}}``.
    """
    from ..resume import modules_section, run_sections

    # a run without a mesh object resolves no rotation and no cell (None)
    sections = run_sections(config, mesh if mesh is not None else object(),
                            temporal_interp=temporal_interp,
                            composition=composition, time_averaging=time_averaging,
                            skip=_COMPAT_SKIP, drop_if_none=_COMPAT_DROP_IF_NONE)
    run, resolved, data_stat = sections["run"], sections["resolved"], sections["data_stat"]
    primary = primary_scalars_of(config)
    if primary:
        resolved["primary_scalars"] = list(primary)
    if getattr(getattr(getattr(mesh, "sides", None), "moving", None), "in_scalar_files", False):
        resolved["moving_layers_from"] = "data.ncinput_scalars"
    provenance = {name: v.get("sha256") for name, v in inputs.provenance.items()}
    record = {"run": _section(run), "resolved": _section(resolved),
              "data_stat": _section(data_stat),
              "statistics": _section(config.statistics.compat_dict(
                  ts_convention=config.data.ts_convention)),
              "provenance": _section(provenance)}
    if weights is not None:
        record["weights"] = record_section(weights.record())
    if pairs is not None:
        record["pairs"] = record_section(pairs.record())
    mods = modules_section(config)
    if mods is not None:
        record["modules"] = _section(mods)
    return record


def _expected_particles(config, particle_offset: int,
                        n_particles: int) -> Optional[Tuple[int, int]]:
    """The full particle range the run belongs to.

    ``(0, P)`` for a run without a shard header in its seed file, without
    ``data.particle_offset`` and with offset 0; for a shard, ``(first,
    first + n_total)`` from ``shards_meta.npz`` beside the seed file when its
    ``offsets`` and ``counts`` hold this shard's ``(particle_offset, P)``;
    otherwise None.
    """
    import os

    from ..core.release import read_particle_offset

    seeds = getattr(config.data, "inicloud", "") or ""
    header = read_particle_offset(seeds) if seeds and os.path.isfile(seeds) else None
    if header is None and config.data.particle_offset is None and int(particle_offset) == 0:
        return (0, int(n_particles))
    if not seeds:
        return None
    manifest = os.path.join(os.path.dirname(os.path.abspath(seeds)), "shards_meta.npz")
    if not os.path.isfile(manifest):
        return None
    with np.load(manifest) as m:
        offsets = np.asarray(m["offsets"], dtype=np.int64)
        counts = np.asarray(m["counts"], dtype=np.int64)
        first, n_total = int(m["first_offset"]), int(m["n_total"])
    if not np.any((offsets == int(particle_offset)) & (counts == int(n_particles))):
        return None
    return (first, first + n_total)


def _shard_keeps_pairs(config, particle_offset: int, n_particles: int) -> None:
    """Refuse a shard with ``statistics.pairs`` unless ``shards_meta.npz``
    beside its seed file lists it and was written with ``--keep-pairs``."""
    from ..core.release import read_particle_offset

    seeds = getattr(config.data, "inicloud", "") or ""
    header = read_particle_offset(seeds) if seeds and os.path.isfile(seeds) else None
    off = int(particle_offset)
    if header is None and config.data.particle_offset is None and off == 0:
        return

    def _refuse(reason: str) -> None:
        raise ValueError(
            f"statistics.pairs: this run is a shard (particle_offset {off}) and "
            f"shards_meta.npz beside its seed file {reason}; valid: shards written by "
            "utils/split_seeds.py --keep-pairs"
        )

    if not seeds:
        _refuse("was not found")
    manifest = os.path.join(os.path.dirname(os.path.abspath(seeds)), "shards_meta.npz")
    if not os.path.isfile(manifest):
        _refuse("was not found")
    with np.load(manifest) as m:
        offsets = np.asarray(m["offsets"], dtype=np.int64)
        counts = np.asarray(m["counts"], dtype=np.int64)
        if not np.any((offsets == off) & (counts == int(n_particles))):
            _refuse("does not list this shard")
        if "keep_pairs" not in m.files or not bool(np.asarray(m["keep_pairs"]).item()):
            _refuse("was written without --keep-pairs")


def _check_seed_grid(seed_grid: Optional[Tuple[int, ...]],
                     expected: Optional[Tuple[int, int]],
                     n_pulses: int) -> None:
    """Refuse ``statistics.seed_grid`` when the full particle range of the run
    is unknown or does not equal ``prod(shape) * n_pulses``."""
    if seed_grid is None:
        return
    pulses = int(n_pulses)
    if expected is None:
        raise ValueError(
            "statistics.seed_grid: the full particle range of the run is not known "
            "(a shard without shards_meta.npz beside its seed file); valid: keep "
            "shards_meta.npz beside the shard seed file, or remove statistics.seed_grid")
    full_n = int(expected[1]) - int(expected[0])
    per_pulse = 1
    for d in seed_grid:
        per_pulse *= int(d)
    want = per_pulse * pulses
    if full_n != want:
        shape_str = " x ".join(str(d) for d in seed_grid)
        raise ValueError(
            f"statistics.seed_grid: shape {list(seed_grid)!r} ({shape_str} = {per_pulse}) "
            f"x time.n_pulses ({pulses}) = {want} particles, but the full run has "
            f"{full_n} particles; valid: a seed_grid whose product times time.n_pulses "
            f"equals {full_n}")


# ---------------------------------------------------------------------------
# The builder
# ---------------------------------------------------------------------------

def _config_refusals(stats: StatisticsConfig, mode, numerics, ds, *, mesh=None,
                     mesh_type=None, declared=None, expiry: bool = False,
                     primary_mask=None, velocity_writers=(), lock_writer=None,
                     properties=None, property_modules=None) -> None:
    """The refusals that need the configuration alone (no input is read).

    ``mesh`` (the run) or ``mesh_type`` (``kelp info``, which has no mesh)
    decide whether the mesh has sigma coordinates: ``mesh.vertical_coord ==
    "sigma"``, else what the reader of ``mesh.type`` declares; with neither the sigma check is skipped.  ``declared`` (the
    ``DeclaredCodes`` of the run's modules, None without modules) and
    ``expiry`` (``time.max_age_days`` set) go to
    :func:`~kelp.statistics.config.check_statuses`, which runs first, with
    ``primary_mask`` (``ResolvedModules.primary_mask`` of the run, None
    without a masked primary velocity): its statistics that read the
    unmasked primary velocity are refused there
    (:func:`~kelp.statistics.config.check_pure_ice`), and with
    ``velocity_writers`` (``ResolvedModules.velocity_writers``, empty without
    velocity terms) every consumer of the horizontal velocity sample
    (:func:`~kelp.statistics.config.horizontal_velocity_uses`), with the text
    of a velocity lock when ``lock_writer`` (``ResolvedModules.lock_writer``)
    is set; ``properties`` and ``property_modules`` (of ``ResolvedModules``, None
    without modules) decide whether ``statistics.weights.property`` names a
    property of the run (:func:`~kelp.statistics.config.check_weights_property`).
    """
    from ..readers import time_axis_epoch
    from ..readers._declare import declaration

    check_statuses(stats, declared=declared, expiry=expiry, primary_mask=primary_mask,
                   velocity_writers=velocity_writers, lock_writer=lock_writer,
                   properties=properties, property_modules=property_modules)

    three_d = bool(getattr(mode, "Fdrift3D", False))
    if mesh is not None:
        sigma = getattr(mesh, "vertical_coord", "zlevel") == "sigma"
    elif mesh_type is not None:
        sigma = declaration(str(mesh_type).lower()).vertical({}) == "sigma"
    else:
        sigma = False
    moving = getattr(getattr(mesh, "sides", None), "moving", None) is not None
    periodic = [k for k in ("periodic_lon", "periodic_lat")
                if getattr(numerics, k, None) is not None]
    if not three_d and stats.cohorts is not None and "release_depth" in stats.cohorts.by:
        # the seed loader's 0.0 of a two-column seed file is no release depth
        raise ValueError(
            "statistics.cohorts.by: release_depth needs a 3-D run (mode.Fdrift3D: true); this "
            "run is 2-D, where a particle has no release depth; valid: the cohort keys "
            "without release_depth (release_time, release_label)")
    for i, it in enumerate(stats.items):
        p = f"statistics.items[{i}]"
        if not three_d and "depth" in it.by:
            raise ValueError(f"{p}.by: depth needs a 3-D run (mode.Fdrift3D: true); this run "
                             "is 2-D; valid: the by keys without depth")
        if not three_d and it.type == "horizon_crossings":
            raise ValueError(f"{p}.type: horizon_crossings needs a 3-D run (mode.Fdrift3D: "
                             "true); this run is 2-D; valid: counts, failures, crossings, "
                             "snapshots, sums, field_events, regions, age_moments, budget, "
                             "along_path, pair_separation, face_transports, "
                             "field_excursions")
        if not three_d and it.type == "face_transports":
            vertical = it.options.get("vertical") or {}
            if "down" in it.options.get("faces", ()):
                raise ValueError(
                    f"{p}.faces: down needs a 3-D run (mode.Fdrift3D: true); this run is 2-D, "
                    "where no particle crosses a depth edge; valid: faces without down and no "
                    "vertical.depth_bins, or a 3-D run")
            if "depth_bins" in vertical:
                raise ValueError(
                    f"{p}.vertical: depth_bins needs a 3-D run (mode.Fdrift3D: true); this run "
                    "is 2-D, where a particle has no depth; valid: no vertical key, or "
                    "vertical: {variable: name, edges: [...]}")
        if it.type in ("crossings", "horizon_crossings", "field_events", "regions",
                       "age_moments", "along_path", "pair_separation",
                       "face_transports", "field_excursions") and periodic:
            raise ValueError(
                f"{p}: a {it.type} item cannot run with numerics.{periodic[0]}: the periodic "
                "fold moves a particle across the window without a path between the two "
                "positions, so a crossing would be lost or invented; valid: no periodic "
                "window, or counts, failures, snapshots and budget items only")
        if not three_d and it.type == "along_path" and it.options.get("surface_contact") is not None:
            raise ValueError(
                f"{p}.surface_contact: surface_contact needs a 3-D run (mode.Fdrift3D: true); "
                "this run is 2-D; valid: remove surface_contact or run in 3-D")
        change_sums = it.options.get("change_sums") if it.type == "field_events" else None
        if not three_d and change_sums:
            if not it.options.get("log_properties"):
                raise ValueError(
                    f"{p}.change_sums: change_sums needs at least one property: a 2-D run has "
                    "no z, and the item lists no log_properties; valid: log_properties with "
                    "the quantities to sum, or a 3-D run")
            if any("z" in pair for pair in change_sums.get("products") or ()):
                raise ValueError(
                    f"{p}.change_sums.products: z is not a property of a 2-D run; valid: "
                    "pairs of log_properties only, or a 3-D run")
        if not three_d and it.type == "sums" and "delta_z" in it.options["quantities"]:
            raise ValueError(
                f"{p}.quantities: delta_z needs a 3-D run (mode.Fdrift3D: true); this run is "
                "2-D, where a particle has no depth; valid: the quantities without delta_z")
        sampled = []
        if it.type == "sums":
            sampled.append(("quantities", it.options["quantities"]))
        if it.type == "along_path" and it.options.get("extrema"):
            _check_along_path_extrema_names(it.options["extrema"], f"{p}.extrema", stats.fields)
            sampled.append(("extrema", it.options["extrema"]))
        if "log_properties" in it.options:
            sampled.append(("log_properties", it.options["log_properties"]))
        for key, names in sampled:
            vertical = [n for n in names if n in ("w", "z")]
            if not three_d and vertical:
                raise ValueError(f"{p}.{key}: {vertical[0]} needs a 3-D run (mode.Fdrift3D: "
                                 "true); this run is 2-D; valid: the names without w and z")
            if sigma and "w" in names:
                raise ValueError(
                    f"{p}.{key}: w is refused on a sigma mesh: the vertical velocity there is "
                    "the flux through the sigma surfaces, not the velocity of the trajectory "
                    "output; valid: the names without w")
            if moving and "w" in names:
                raise ValueError(
                    f"{p}.{key}: w is refused where the layers move with the sea surface: the "
                    "vertical velocity there is the flux through the moving layers, not that of "
                    "a particle; valid: the names without w" + (
                        "" if mesh.vertical_coord == "terrain"      # they always move there
                        else ", or mesh.moving_layers: off"))
    # a reference is stored as int32: the bounds of u and v need i_max < 2**31 - 1;
    # age_moments release velocities are int32 with two reserved values (same limit)
    need_q_uv = bool(stats.references) or any(
        it.type == "age_moments" and it.options.get("velocity", False) for it in stats.items
    )
    q_uv = resolve_quantities(stats, scope_steps=1, three_d=False) if need_q_uv else None
    for name, ref in sorted(stats.references.items()):
        rp = f"statistics.references.{name}.depth_bins"
        if three_d and ref.depth_bins is None:
            raise ValueError(
                f"{rp}: missing: a reference of a 3-D run is bound to depth layers; valid: "
                + (", ".join(sorted(stats.depth_bins))
                   or "(none defined under statistics.depth_bins)"))
        if not three_d and ref.depth_bins is not None:
            raise ValueError(f"{rp}: depth_bins {ref.depth_bins!r} given, but this run is 2-D "
                             "and has no depth layers; valid: a reference without depth_bins")
        _check_int32(name, "u", q_uv["u"])
        _check_int32(name, "v", q_uv["v"])
    for it in stats.items:
        if it.type == "age_moments" and it.options.get("velocity", False):
            qpair = (("u_eddy", "v_eddy") if it.options.get("reference") is not None
                     else ("u", "v"))
            for qn in qpair:
                qq = q_uv[qn]
                if int(qq.i_max) >= 2 ** 31 - 1:
                    raise ValueError(
                        f"statistics.quantities.{qn}: max / quantum = {qq.max!r} / "
                        f"{qq.quantum!r} gives i_max {qq.i_max} >= 2**31 - 1; the release "
                        "velocity is kept as int32 with two reserved values; valid: a larger "
                        "quantum or a smaller max")
    calendar = [n for n, w in stats.windows.items() if w.every is not None]
    if calendar and time_axis_epoch(ds) is None:
        n = calendar[0]
        raise ValueError(
            f"statistics.windows.{n}: every: {stats.windows[n].every} needs a calendar axis; "
            "the dataset's time axis has no calendar epoch (no 'seconds since' units with a "
            "calendar, or datetime stamps); valid: every_days: N")
    if stats.derived and ds is not None:
        _resolve_derived(stats, ds)


#: The ``units`` spellings of a potential temperature in kelvin (the value
#: minus 273.15 is the temperature in degrees Celsius) ...
THETA_KELVIN: Tuple[str, ...] = ("K", "kelvin", "Kelvin")
#: ... and in degrees Celsius (taken as is).
THETA_CELSIUS: Tuple[str, ...] = ("degC", "deg_C", "degree_C", "degrees_C", "degree_Celsius",
                                  "degrees_Celsius", "celsius", "Celsius", "C", "grad C",
                                  "°C")
#: The offset subtracted from a theta of each accepted ``units`` spelling.
_THETA_OFFSETS: Dict[str, float] = {**{u: 273.15 for u in THETA_KELVIN},
                                    **{u: 0.0 for u in THETA_CELSIUS}}


def _resolve_derived(stats: StatisticsConfig, ds) -> Dict[str, Tuple[str, str, float]]:
    """``statistics.derived`` resolved against the dataset: name ->
    ``(theta, salinity, theta_offset)``.

    ``theta_offset`` is 273.15 when the theta variable's ``units`` attribute
    is one of :data:`THETA_KELVIN` and 0.0 when it is one of
    :data:`THETA_CELSIUS`; any other spelling, or no attribute, is refused.
    A salinity in kg/kg is refused (:func:`kelp.api.seawater.check_salinity`);
    any other units are taken as practical salinity.

    Raises
    ------
    ValueError
        ``statistics.derived.<name>.theta: variable <v> has units '<u>'``
        (or ``has no units attribute``), with the valid spellings.
    """
    from ..api.seawater import check_salinity
    out: Dict[str, Tuple[str, str, float]] = {}
    for name, spec in stats.derived.items():
        theta = str(spec["theta"])
        units: Optional[str] = None
        if ds is not None:
            try:
                attrs = getattr(ds[theta], "attrs", None) or {}
            except (KeyError, TypeError, ValueError):
                attrs = {}
            if "units" in attrs:
                units = str(attrs["units"])
        offset = _THETA_OFFSETS.get(units) if units is not None else None
        if offset is None:
            found = "has no units attribute" if units is None else f"has units {units!r}"
            raise ValueError(
                f"statistics.derived.{name}.theta: variable {theta} {found}; valid: "
                f"{', '.join(THETA_KELVIN + THETA_CELSIUS)} (a temperature in kelvin or in "
                "degrees Celsius: potential temperature, or Conservative Temperature with "
                "data.ts_convention: teos10)")
        salinity = str(spec["salinity"])
        if ds is not None and salinity in ds:
            try:
                check_salinity((getattr(ds[salinity], "attrs", None) or {}).get("units"), salinity)
            except ValueError as exc:
                raise ValueError(f"statistics.derived.{name}.salinity: {exc}") from None
        out[str(name)] = (theta, str(spec["salinity"]), float(offset))
    return out


def _particle_weights(stats: StatisticsConfig,
                      particle_weights: Union[np.ndarray, ParticleWeights, None],
                      n_particles: int
                      ) -> Union[ParticleWeights, DynamicWeights, None]:
    """The weights of a set's particles (see :func:`build_statistics_set`)."""
    spec = stats.weights
    n = int(n_particles)
    if spec is None:
        if particle_weights is not None:
            raise ValueError(
                "build_statistics_set: particle_weights given, but the configuration has no "
                "statistics.weights, so no item would add them; valid: statistics.weights: "
                "{quantum: q} with weighted: true on an item, or no particle_weights")
        return None
    if spec.property is not None:
        if particle_weights is not None:
            raise ValueError(
                "build_statistics_set: particle_weights given, but statistics.weights.property "
                "takes the weight from the particle property; valid: no particle_weights")
        return DynamicWeights.from_spec(spec, n)
    if particle_weights is None:
        raise ValueError(
            f"statistics.weights: the set of {n} particles has weighted items but no "
            "particle_weights; valid: build_statistics_set(..., particle_weights=<one weight "
            "per particle of the run, in its order: the fifth seed column, tiled by "
            "time.n_pulses>)")
    if isinstance(particle_weights, ParticleWeights):
        pw = particle_weights
        if pw.n != n:
            raise ValueError(
                f"statistics.weights: particle_weights holds the weights of {pw.n} particles, "
                f"the set is built for {n} particles; valid: one weight per particle of the run")
        if float(pw.quantum) != float(spec.quantum) or pw.units != spec.units:
            raise ValueError(
                f"statistics.weights: particle_weights were resolved with quantum "
                f"{pw.quantum!r} and units {pw.units!r}, the configuration sets quantum "
                f"{spec.quantum!r} and units {spec.units!r}; valid: weights resolved with "
                "statistics.weights of this configuration")
        return pw
    return resolve_weights(spec, particle_weights, n_particles=n)


def _particle_pairs(stats: StatisticsConfig,
                    particle_pairs: Union[np.ndarray, ParticlePairs, None],
                    n_particles: int, n_pulses: int,
                    particle_offset: int) -> Optional[ParticlePairs]:
    """The resolved particle pairs of a set (see :func:`build_statistics_set`)."""
    spec = stats.pairs
    n = int(n_particles)
    if spec is None:
        if particle_pairs is not None:
            raise ValueError(
                "build_statistics_set: particle_pairs given, but the configuration has no "
                "statistics.pairs; valid: statistics.pairs: {max_cluster: m}, or no "
                "particle_pairs"
            )
        return None
    if particle_pairs is None:
        raise ValueError(
            f"statistics.pairs: the set of {n} particles has statistics.pairs but no "
            "particle_pairs; valid: build_statistics_set(..., particle_pairs=<the sixth "
            "seed column, tiled by time.n_pulses>)"
        )
    if isinstance(particle_pairs, ParticlePairs):
        pp = particle_pairs
        if pp.n_particles != n:
            raise ValueError(
                f"statistics.pairs: particle_pairs holds {pp.n_particles} particles, "
                f"the set is built for {n} particles; valid: pairs resolved for the "
                "particles of the run"
            )
        if int(pp.max_cluster) != int(spec.max_cluster):
            raise ValueError(
                f"statistics.pairs: particle_pairs were resolved with max_cluster "
                f"{pp.max_cluster}, the configuration sets max_cluster {spec.max_cluster}; "
                "valid: pairs resolved with statistics.pairs of this configuration"
            )
        return pp
    return resolve_pairs(spec, particle_pairs, n_particles=n, n_pulses=int(n_pulses),
                         particle_offset=int(particle_offset))


def _variable_units(stats: StatisticsConfig, ds) -> Dict[str, str]:
    """Scalar of ``statistics.variables`` -> ``str(ds[name].attrs["units"])``
    for every scalar the dataset holds with a ``units`` attribute, and every
    derived scalar of ``statistics.derived`` -> the units of its formula
    (``kg m-3`` for ``sigma2_teos10``)."""
    out: Dict[str, str] = {}
    if ds is None:
        return out
    for name in stats.variables:
        try:
            var = ds[name]
        except (KeyError, TypeError, ValueError):
            continue
        attrs = getattr(var, "attrs", None) or {}
        if "units" in attrs:
            out[name] = str(attrs["units"])
    for name, spec in stats.derived.items():
        unit = DERIVED_UNITS.get(str(spec.get("formula")))
        if unit is not None:
            out[str(name)] = unit
    return out


def _particle_groups(stats: StatisticsConfig, inputs: ResolvedInputs, compat: dict,
                     expected: Optional[Tuple[int, int]], particle_groups: Optional[Any], *,
                     particle_offset: int, n_particles: int,
                     realization_id: int, random_draws: bool = False) -> Optional[Any]:
    """Validate and load per-particle groups for ``build_statistics_set``.

    ``random_draws``: the run draws random numbers keyed by the realization;
    a groups file whose recorded ``realization`` (``write_groups`` records it
    for every first pass) differs from ``realization_id`` is then refused (a
    file without the record is accepted with one warning).  A run without
    random draws does not check the realization."""
    spec = stats.groups
    if spec is None:
        if particle_groups is not None:
            raise ValueError(
                "build_statistics_set: particle_groups given, but the configuration has no "
                "statistics.groups; valid: statistics.groups: {file: path, var: name}, "
                "or no particle_groups")
        return None
    from .. import __version__
    from . import groups as _groups

    ginfo = inputs.groups
    tkey = ginfo.get("trajectory_key")
    job_id = int(stats.job)
    if tkey is not None:
        own_key = _groups.trajectory_key(compat)
        if str(tkey) != own_key:
            raise ValueError(
                "statistics.groups: the file was written for another flow setup (the mesh, "
                "the velocity stores, the step, the integrator, diffusion, beaching, the "
                "rotation or the modules section differ); valid: the groups file of a first "
                "pass with this flow setup")
        jobs_map = ginfo.get("jobs")
        if jobs_map is None or job_id not in jobs_map:
            have = sorted(jobs_map) if jobs_map else []
            raise ValueError(
                f"statistics.groups: job {job_id} has no entry in {spec.file} "
                f"(file has jobs: {have}); valid: a groups file that includes job {job_id}")
        entry = jobs_map[job_id]
        if expected is not None:
            exp_n = int(expected[1] - expected[0])
            entry_n = int(entry["n_particles"])
            if exp_n != entry_n:
                raise ValueError(
                    f"statistics.groups: job {job_id} has {entry_n} particles in {spec.file}, "
                    f"this run expects {exp_n} particles; valid: a groups file written for "
                    "the same particle release")
        file_real = ginfo.get("realization")
        if random_draws and file_real is not None and int(file_real) != int(realization_id):
            raise ValueError(
                f"statistics.groups: realization {int(realization_id)} of this run draws other "
                "random numbers (diffusion, stochastic beaching or a module's random draws) "
                f"than realization {int(file_real)} of the first pass the groups file "
                f"{spec.file} was written from, so its particles have other fates; valid: one "
                "realization in both passes (time.num_runs: 1; every realization of a run "
                "reads the one groups file), or an ensemble as separate runs with their own "
                "seeds (numerics.diffusion.seed, a module's seed), each second pass with the "
                "groups file of its own first pass")
        if random_draws and file_real is None and realization_id == 0:
            warnings.warn(
                f"statistics.groups: {spec.file} does not record the realization of its first "
                "pass (written by an older KELP); this "
                "run draws random numbers per realization, and the realization is not checked",
                RuntimeWarning, stacklevel=3,
            )
        file_ver = ginfo.get("kelp_version")
        if file_ver is not None and str(file_ver) != str(__version__) and realization_id == 0:
            warnings.warn(
                f"statistics.groups: the file was written by KELP {file_ver}, "
                f"this is KELP {__version__}; the particles are assumed to follow the same "
                "trajectories",
                RuntimeWarning, stacklevel=3,
            )
    elif realization_id == 0:
        warnings.warn(
            f"statistics.groups: {spec.file} has no trajectory_key: the particles are not "
            "checked against the first pass",
            RuntimeWarning, stacklevel=3,
        )

    vals = ginfo["values"]
    if particle_groups is None:
        return _groups.load_groups(spec, vals, job=job_id, particle_offset=int(particle_offset),
                                   n_particles=int(n_particles))
    if not isinstance(particle_groups, _groups.ParticleGroups):
        raise ValueError(
            "build_statistics_set: particle_groups must be a ParticleGroups instance")
    if particle_groups.index.shape != (int(n_particles),):
        raise ValueError(
            f"statistics.groups: particle_groups holds {particle_groups.index.shape[0]} "
            f"particles, the set is built for {int(n_particles)} particles; valid: one group "
            "index per particle of the run")
    if not np.array_equal(particle_groups.values, vals):
        raise ValueError(
            "statistics.groups: particle_groups values do not match the resolved groups file; "
            "valid: groups loaded from statistics.groups of this configuration")
    return particle_groups


def build_statistics_set(config, mesh, ds, *, n_particles: int, particle_offset: int,
                         planned_steps: int, start_step_i: int = 0,
                         output_path: Optional[str] = None,
                         trajectory_path: Optional[str] = None, realization_id: int = 0,
                         num_runs: int = 1, temporal_interp: Optional[bool] = None,
                         restart: Optional[dict] = None,
                         inputs: Optional[ResolvedInputs] = None,
                         particle_weights: Union[np.ndarray, ParticleWeights, None] = None,
                         particle_pairs: Union[np.ndarray, ParticlePairs, None] = None,
                         particle_groups: Optional[Any] = None,
                         variable_bytes: Optional[Mapping[str, int]] = None,
                         resident_records: int = 2,
                         sample_dump: Optional[list] = None,
                         continue_store: bool = False,
                         seed_columns: Optional[Mapping[int, np.ndarray]] = None,
                         random_draws: bool = False
                         ) -> StatisticsSet:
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
        The statistics state of the restart a resumed call starts from
        (``load_restart(path)["statistics"]``); kept as given, every check
        of a resume is made by ``preflight``.
    inputs : ResolvedInputs, optional
        Shared inputs of the run (default: :func:`resolve_inputs`).
    particle_weights : array_like or ParticleWeights, optional
        With ``statistics.weights`` (required then; refused with
        ``statistics.weights.property``, which takes the weight from the
        particle state): one float weight per
        particle of the run, in its order (the fifth seed column, tiled by
        ``time.n_pulses``), resolved here once to ``q_p``
        (:func:`~kelp.statistics.weights.resolve_weights`, with its
        refusals), or an already resolved
        :class:`~kelp.statistics.weights.ParticleWeights` of the run's
        particles with the section's quantum and units (one object can serve
        every realization: its ``q`` is read-only).
    particle_pairs : array_like or ParticlePairs, optional
        With ``statistics.pairs`` (required then): one cluster id per
        particle of the run, in its order (the sixth seed column, tiled by
        ``time.n_pulses``), resolved here once to the pair list
        (:func:`~kelp.statistics.pairs.resolve_pairs`, with its refusals), or
        an already resolved :class:`~kelp.statistics.pairs.ParticlePairs` of
        the run's particles with the section's ``max_cluster``. The pair list
        is formed at every start and never checkpointed; a shard needs
        ``shards_meta.npz`` written by ``utils/split_seeds.py --keep-pairs``.
    particle_groups : ParticleGroups, optional
        With ``statistics.groups``: the groups already loaded for the run's
        particles (default: loaded here from the groups file); refused
        without ``statistics.groups``.
    variable_bytes : mapping, optional
        Scalar ``statistics.variables`` adds to the run's read set -> the
        bytes of one snapshot of it (``run_tracking`` passes what its startup
        probe read); kept as ``StatisticsSet.variable_bytes``.
    resident_records : int
        Number of decoded snapshots per scalar included in the memory estimate.
    sample_dump : list, optional
        A list the endpoint sampler appends one record to per computed
        quantity (``StatisticsSet.sample_dump``; see
        :class:`~kelp.statistics.sampler.EndpointSampler`), for checks of
        the samples.
    continue_store : bool
        Continue the store the restart names (``StatisticsSet.continue_store``:
        reopened by ``begin``, every commit folds its base generation with the
        call's counts) instead of creating a store; needs ``restart`` and a
        store path.  Default False: a fresh set creates its store, a resumed
        one writes a new store (a leg) with ``resumed_from``.
    seed_columns : mapping of int to float64 array, optional
        The seed-file columns the run's physics modules read at release
        (``run_tracking`` passes the ones its module preflight read): their
        values enter the release fingerprint (``StatisticsSet.seed_columns``).
    random_draws : bool
        The run draws random numbers keyed by the realization
        (``run_tracking`` passes ``tracking._draws_random_numbers`` of the
        run): a groups file that records another realization is refused.
        Nothing of it is written to the store.  Default False.

    The set carries the store's compatibility record (:func:`compat_record`,
    with the resolved diffusion composition and time averaging of the run,
    the ``weights`` section of the resolved weights and the ``pairs`` section
    of the resolved pairs), the expected
    full particle range (``shards_meta.npz`` beside a shard's seed file),
    which is also the default headroom scope, and the ``units`` attribute of
    every scalar of ``statistics.variables`` that ``ds`` holds with one
    (``StatisticsSet.variable_units``, for the quantities of the plan), and
    the scalars the statistics add to the run's read set
    (:meth:`StatisticsSet.read_vars`).  With ``time.max_age_days`` set, the
    set and every item get the flag ``expiry`` (the expired status as an end
    state of its own; ``StatisticsSet.begin`` then needs ``max_age_steps``).

    Raises
    ------
    ValueError
        ``depth`` in ``by``, a horizon item, a line depth range, the cohort
        key ``release_depth``, ``w`` or ``z`` as a sampled quantity, ``w`` as
        a row property or a reference with ``depth_bins`` in a 2-D run;
        ``w`` sampled on a sigma mesh; a reference without ``depth_bins`` in
        a 3-D run; a reference when the ``i_max`` of ``u`` or ``v`` is
        ``2**31 - 1`` or more (its int32 store); a crossings, horizon,
        field_events, regions, age_moments, along_path, pair_separation,
        face_transports or field_excursions item with a periodic window;
        ``change_sums`` without ``log_properties``, ``z`` in
        ``change_sums.products`` or ``delta_z`` in a 2-D run; a calendar
        window on a dataset without calendar epoch; a derived scalar whose
        theta variable has no ``units`` attribute or one that is neither
        kelvin nor degrees Celsius (:data:`THETA_KELVIN`,
        :data:`THETA_CELSIUS`); an unknown item type; ``statistics.weights``
        without ``particle_weights``, ``particle_weights`` without
        ``statistics.weights``, weights of another number of particles, a
        ``ParticleWeights`` of another quantum or units, and the refusals of
        ``resolve_weights``; ``statistics.pairs`` without ``particle_pairs``,
        ``particle_pairs`` without ``statistics.pairs``, a
        ``ParticlePairs`` of another particle count or ``max_cluster``, a
        shard whose ``shards_meta.npz`` is missing, does not list it or was
        written without ``--keep-pairs``, and the refusals of
        ``resolve_pairs`` and of the member check (single-member or
        oversized clusters, members with different release steps, cohorts or
        groups); an item type that does not handle the module statuses (6-8)
        the run's modules declare, and a status set naming a status the run
        cannot hold (:func:`~kelp.statistics.config.check_statuses`).
    """
    stats: StatisticsConfig = config.statistics
    if stats is None:
        raise ValueError("build_statistics_set: the config has no statistics section")
    if continue_store and restart is None:
        raise ValueError(
            "build_statistics_set: continue_store needs the statistics state of the restart "
            "it continues from (restart=load_restart(path)['statistics']); a fresh set "
            "creates its store")
    mode, numerics = config.mode, config.numerics
    run_declared = declared_of(config)
    expiry = getattr(config.time, "max_age_days", None) is not None
    _config_refusals(stats, mode, numerics, ds, mesh=mesh, declared=run_declared,
                     expiry=expiry, primary_mask=primary_mask_of(config),
                     velocity_writers=velocity_writers_of(config),
                     lock_writer=lock_writer_of(config), properties=properties_of(config),
                     property_modules=property_modules_of(config))
    derived = _resolve_derived(stats, ds) if stats.derived else {}
    expected = _expected_particles(config, particle_offset, n_particles)
    _check_seed_grid(stats.seed_grid, expected, int(config.time.n_pulses))
    weights = _particle_weights(stats, particle_weights, n_particles)
    if stats.pairs is not None and particle_pairs is not None:
        _shard_keeps_pairs(config, particle_offset, n_particles)
    pairs = _particle_pairs(stats, particle_pairs, n_particles,
                            int(config.time.n_pulses), particle_offset)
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
    declared = module_statuses(run_declared)
    reasons = run_reasons(run_declared)
    items: Dict[str, Statistic] = {}
    for i, it in enumerate(stats.items):
        cls = ITEM_TYPES.get(it.type)
        if cls is None:
            raise ValueError(f"statistics.items[{i}].type: unknown item type {it.type!r}; "
                             f"valid: {', '.join(sorted(ITEM_TYPES)) or '(none registered)'}")
        item = cls(it, inputs)
        item.expiry = expiry
        item.declared = declared
        item.reasons = reasons
        item.releases_settled = run_declared is not None and run_declared.releases_settled
        if getattr(item, "needs_pairs", False):
            item.bind_pairs(pairs)
        items[it.name] = item
    store_path = output_path
    if store_path is None and (stats.output_path or trajectory_path):
        store_path = resolve_destination(stats, trajectory_path, realization_id, num_runs)
    if continue_store and store_path is None:
        raise ValueError(
            "build_statistics_set: continue_store needs the statistics store it continues "
            "(output_path, statistics.output_path or a trajectory path)")
    tinterp = bool(numerics.temporal_interp if temporal_interp is None else temporal_interp)
    composition = None
    if numerics.diffusion.enabled:
        from ..tracking import _resolve_composition
        composition = _resolve_composition(numerics.diffusion, numerics.integrator)
    from ..readers import resolved_time_averaging
    compat = compat_record(config, mesh, temporal_interp=tinterp, composition=composition,
                           time_averaging=resolved_time_averaging(config)[0], inputs=inputs,
                           weights=weights, pairs=pairs)
    pg = _particle_groups(stats, inputs, compat, expected, particle_groups,
                          particle_offset=particle_offset, n_particles=n_particles,
                          realization_id=realization_id, random_draws=random_draws)
    return StatisticsSet(stats, inputs, items, store_path=store_path, n_particles=n_particles,
                         particle_offset=particle_offset, planned_steps=planned_steps,
                         start_step_i=start_step_i, realization_id=realization_id,
                         temporal_interp=temporal_interp, restart=restart, compat=compat,
                         expected_particles=expected, weights=weights, pairs=pairs,
                         particle_groups=pg,
                         variable_units=_variable_units(stats, ds),
                         read_vars=added_read_vars(config), variable_bytes=variable_bytes,
                         resident_records=resident_records,
                         sample_dump=sample_dump, expiry=expiry, declared=declared,
                         continue_store=continue_store, derived=derived,
                         ts_convention=getattr(config.data, "ts_convention", "eos80"),
                         seed_columns=seed_columns)


# The concrete item types register themselves on import; a configured run reaches them through this module.
from . import item_types as _registered_item_types  # noqa: E402,F401
