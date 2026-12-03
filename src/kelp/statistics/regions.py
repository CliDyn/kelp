"""Labelled-region entry and exit statistics (``regions``).

Regions are ``(layer, label)`` pairs of a configured label definition, indexed
as ``region = layer * n_labels + label``.  Occupancy is decided at step ends:
a particle is inside region ``L`` when its status is ``ALIVE`` and its label
on that layer is ``L >= 0``; ``BEACHED`` and ``OUTSIDE`` particles are in no
region, and a step that skips across a region with both ends outside emits no
event.

For each particle and layer in global step ``g``:

1. **Entry by release** at ``(g, 0.0)`` when ``g == release_step`` and the
   pre-step state is ``ALIVE`` inside ``L0 >= 0`` (source ``released_inside``).
2. **Exit** at ``(g, 1.0)`` when ``L0 >= 0`` and ``L1 != L0`` (cause ``left``
   for ``ALIVE``, ``beached`` for ``BEACHED``, ``outside`` for ``OUTSIDE``).
3. **Step-end entry** at ``(g, 1.0)`` when ``L1 >= 0`` and ``L1 != L0``
   (source ``resuspended`` when pre-step status is ``BEACHED``, else the
   pre-step label on ``source_labels`` or ``none`` when ``-1``).

Events are decided from the step pair alone (:func:`step_events`) and ordered
per particle by ``(layer, frac, exit before entry)``.  Entry, exit, first and
last follow the run's order of steps; in a backward run an entry is water
leaving the region in physical time.

The module imports neither :mod:`kelp.tracking` nor
:mod:`kelp.statistics.sampler`.
"""
from __future__ import annotations

from typing import ClassVar, Dict, FrozenSet, List, Mapping, Optional, Tuple

import numpy as np

from ..core.particles import ParticleStatus
from . import clock as _clock
from .base import (Accumulator, DenseArray, ResolvedInputs, RunContext, Statistic, StepView,
                   StreamSpec, register_item, scatter_add)
from .clock import StatsClock, Windows
from .config import ItemSpec
from .grids import label_layer
from .items import (FIRST_LAST_ORDER, _coord_dims, _log_property_attrs, _n_cohorts,
                    _rank_within_particle, _require_weight_q, _row_columns_with_props,
                    _strides, _weighted)
from .quantities import Quantity

__all__ = [
    "CAUSES", "SPECIAL_SOURCES", "CAUSE_LEFT", "CAUSE_BEACHED", "CAUSE_OUTSIDE",
    "KIND_ENTRY", "KIND_EXIT", "ENTRY_SENSE", "ROW_COLUMNS", "step_events", "Regions",
]

_ALIVE = int(ParticleStatus.ALIVE)
_BEACHED = int(ParticleStatus.BEACHED)

#: Exit cause codes (0, 1, 2) and coordinate values on the ``cause`` dim.
CAUSES: Tuple[str, ...] = ("left", "beached", "outside")
CAUSE_LEFT = 0
CAUSE_BEACHED = 1
CAUSE_OUTSIDE = 2

#: Special source names appended after ``0 ... n_src - 1`` on the ``source`` dim.
SPECIAL_SOURCES: Tuple[str, ...] = ("none", "released_inside", "resuspended")
_SPECIAL_SOURCE_LABELS: Tuple[int, ...] = (-1, -2, -3)

#: Event kind codes in region rows.
KIND_ENTRY = 0
KIND_EXIT = 1

#: Attribute explaining entry/exit sense in forward and backward runs.
ENTRY_SENSE = (
    "in the run's order of steps; in a forward run an entry is water entering the "
    "region in physical time, whereas in a backward run an entry is water leaving "
    "the region in physical time (and an exit is water entering it)"
)

#: Fixed columns of region event rows (63 B before any ``prop_*`` columns).
ROW_COLUMNS: Tuple[Tuple[str, type], ...] = (
    ("particle", np.int64), ("layer", np.int16), ("region", np.int32),
    ("g", np.int64), ("frac", np.float64), ("ordinal", np.int32),
    ("kind", np.int8), ("code", np.int32),
    ("lon", np.float64), ("lat", np.float64), ("z", np.float64),
)

_COORD_DIM: Dict[str, str] = {
    "region_layer": "region",
    "region_label": "region",
    "region_name": "region",
    "source_label": "source",
    "source_name": "source",
    "cause": "cause",
    "window": "window",
    "window_start": "window",
    "window_end": "window",
    "age_lo_days": "age",
    "age_hi_days": "age",
}


def step_events(status0: np.ndarray, status1: np.ndarray, lab0: np.ndarray, lab1: np.ndarray,
                src0: np.ndarray, is_release: np.ndarray, n_labels: int,
                n_src: int) -> Dict[str, np.ndarray]:
    """Region entries and exits of one step from the step pair alone.

    Parameters
    ----------
    status0, status1 : array_like of int, shape (P,)
        Pre-step (after release activation) and post-hook particle statuses.
    lab0, lab1 : array_like of int, shape (L, P)
        Pre-step and post-hook region labels per layer (``-1`` outside).
    src0 : array_like of int, shape (P,)
        Pre-step source label on ``source_labels`` (``-1`` outside).
    is_release : array_like of bool, shape (P,)
        Whether this step is each particle's release step.
    n_labels : int
        Length of the label axis per layer (``region = layer * n_labels + label``).
    n_src : int
        Number of labels in ``source_labels`` (special source codes are
        ``n_src`` for ``none``, ``n_src + 1`` for ``released_inside``,
        ``n_src + 2`` for ``resuspended``).

    Returns
    -------
    dict of str -> numpy.ndarray
        Arrays ``particle`` (int64, local), ``layer`` (int16), ``region``
        (int32), ``frac`` (float64), ``kind`` (int8: 0 entry, 1 exit),
        ``code`` (int32: source or cause) and ``ordinal`` (int32), ordered
        by ``(particle, layer, frac, exit before entry)``.
    """
    s0 = np.asarray(status0)
    s1 = np.asarray(status1)
    a0 = np.asarray(lab0, dtype=np.int32)
    a1 = np.asarray(lab1, dtype=np.int32)
    if a0.ndim == 1:
        a0 = a0[None, :]
    if a1.ndim == 1:
        a1 = a1[None, :]
    sr0 = np.asarray(src0, dtype=np.int32)
    rel = np.asarray(is_release, dtype=bool)
    nl = int(n_labels)
    ns = int(n_src)

    if s0.size == 0 or a0.shape[0] == 0:
        return _empty_events()

    alive0 = s0 == _ALIVE
    alive1 = s1 == _ALIVE
    L0 = np.where(alive0[None, :], a0, -1)
    L1 = np.where(alive1[None, :], a1, -1)

    m_rel = rel[None, :] & (L0 >= 0)
    m_exit = (L0 >= 0) & (L1 != L0)
    m_ent = (L1 >= 0) & (L1 != L0)

    any_p = np.any(m_rel | m_exit | m_ent, axis=0)
    if not any_p.any():
        return _empty_events()

    ps = np.flatnonzero(any_p)
    # Shape (A, L, 3): C-order nonzero enumerates (particle, layer, slot) with
    # slot 0 = release entry (frac 0), slot 1 = exit (frac 1), slot 2 = entry (frac 1).
    mask = np.stack([m_rel[:, ps].T, m_exit[:, ps].T, m_ent[:, ps].T], axis=2)
    ai, li, si = np.nonzero(mask)

    particle = ps[ai].astype(np.int64)
    layer = li.astype(np.int16)

    lab_ev = np.where(si == 2, L1[li, particle], L0[li, particle]).astype(np.int32)
    region = (li.astype(np.int32) * np.int32(nl) + lab_ev).astype(np.int32)
    frac = np.where(si == 0, 0.0, 1.0).astype(np.float64)
    kind = np.where(si == 1, KIND_EXIT, KIND_ENTRY).astype(np.int8)

    s0_ev = s0[particle]
    s1_ev = s1[particle]
    src_ev = sr0[particle]
    exit_code = np.where(s1_ev == _ALIVE, CAUSE_LEFT,
                         np.where(s1_ev == _BEACHED, CAUSE_BEACHED, CAUSE_OUTSIDE))
    ent_code = np.where(s0_ev == _BEACHED, ns + 2,
                        np.where(src_ev >= 0, src_ev, ns))
    code = np.where(si == 0, ns + 1, np.where(si == 1, exit_code, ent_code)).astype(np.int32)
    ordinal = _rank_within_particle(particle)

    return {
        "particle": particle,
        "layer": layer,
        "region": region,
        "frac": frac,
        "kind": kind,
        "code": code,
        "ordinal": ordinal,
    }


def _empty_events() -> Dict[str, np.ndarray]:
    return {
        "particle": np.empty(0, dtype=np.int64),
        "layer": np.empty(0, dtype=np.int16),
        "region": np.empty(0, dtype=np.int32),
        "frac": np.empty(0, dtype=np.float64),
        "kind": np.empty(0, dtype=np.int8),
        "code": np.empty(0, dtype=np.int32),
        "ordinal": np.empty(0, dtype=np.int32),
    }


@register_item("regions")
class Regions(Statistic):
    """Entries and exits of labelled regions, with optional event rows.

    Every event is decided from the pre-step and post-hook positions of the
    step (:func:`step_events`) and binned at its instant ``(g, frac)`` into
    ``entries (region, source, <by>)`` and ``exits (region, cause, <by>)``
    (or ``entries_outside (region)`` / ``exits_outside (region)`` when a ``by``
    key is ``-1``).  With ``weighted: true`` the corresponding ``*_weight``
    twins accumulate the integer particle weight ``q_p``.
    """

    window_rule: ClassVar[str] = "event"
    primary_array: ClassVar[str] = "entries"

    def __init__(self, spec: ItemSpec, inputs: ResolvedInputs) -> None:
        super().__init__(spec, inputs)
        opts = spec.options
        self._labels_name: str = str(spec.labels)
        self._labels = inputs.labels[self._labels_name]
        self._n_layers: int = int(self._labels.n_layers)
        self._n_labels: int = int(self._labels.n_labels)
        self._n_regions: int = self._n_layers * self._n_labels

        src_opt = opts["source_labels"]
        self._source_labels_name: str = str(src_opt["labels"])
        self._source_layer_opt: Optional[int] = src_opt.get("layer")
        self._source_labels = inputs.labels[self._source_labels_name]
        self._n_src: int = int(self._source_labels.n_labels)
        self._n_sources: int = self._n_src + len(SPECIAL_SOURCES)
        self._source_layer: int = 0

        self._duration_bins: Optional[str] = opts.get("duration_bins")
        self._first_entries: bool = bool(opts.get("first_entries", True))
        self._first_entry_ages_days = opts.get("first_entry_ages_days")
        self._per_particle: bool = bool(opts.get("per_particle", False))
        self._log: bool = bool(opts.get("log", False))
        self._has_log_properties: bool = "log_properties" in opts
        self._log_properties: Tuple[str, ...] = tuple(opts.get("log_properties", ()))
        self._weighted: bool = _weighted(spec)

        self._ctx: Optional[RunContext] = None
        self._dims: Dict[str, Tuple[str, ...]] = {}
        self._entries: Optional[np.ndarray] = None
        self._exits: Optional[np.ndarray] = None
        self._entries_outside: Optional[np.ndarray] = None
        self._exits_outside: Optional[np.ndarray] = None
        self._entries_weight: Optional[np.ndarray] = None
        self._exits_weight: Optional[np.ndarray] = None
        self._entries_outside_weight: Optional[np.ndarray] = None
        self._exits_outside_weight: Optional[np.ndarray] = None
        self._ent_stride: Dict[str, int] = {}
        self._ext_stride: Dict[str, int] = {}
        self._rows: List[Dict[str, np.ndarray]] = []

    # -- sampling & preflight ----------------------------------------------

    def sample_needs(self) -> Tuple[FrozenSet[str], bool]:
        """The configured ``log_properties`` (start and end) when rows carry
        properties, else none."""
        if self._log and self._log_properties:
            return frozenset(self._log_properties), True
        return frozenset(), False

    def check_plan(self, clock: StatsClock, path: str) -> None:
        """Resolve and validate ``source_labels.layer`` before any output."""
        del clock
        self._source_layer = label_layer(
            self._source_labels.n_layers, self._source_layer_opt,
            f"{path}.source_labels.layer")

    # -- shapes & headroom -------------------------------------------------

    def _by_dims_shape(self, *, windows: Mapping[str, Windows],
                       cohort_table: Optional[Dict[str, np.ndarray]]
                       ) -> Tuple[Tuple[str, ...], Tuple[int, ...]]:
        sp, inp = self.spec, self.inputs
        dims: List[str] = []
        shape: List[int] = []
        for key in sp.by:
            if key == "window":
                dims.append("window")
                shape.append(int(windows[sp.window].keys.size))
            elif key == "cohort":
                dims.append("cohort")
                shape.append(_n_cohorts(cohort_table, self.name))
            elif key == "age":
                dims.append("age")
                shape.append(int(inp.age_bins[sp.age_bins].n))
            else:
                raise ValueError(f"statistics item {self.name!r}: by key {key!r} is not "
                                 f"available for a {self.type} item")
        return tuple(dims), tuple(shape)

    def shapes(self, *, windows: Mapping[str, Windows],
               cohort_table: Optional[Dict[str, np.ndarray]], three_d: bool,
               track_reason: bool) -> Dict[str, Tuple[Tuple[str, ...], Tuple[int, ...]]]:
        """Dense array shapes: ``entries``, ``exits``, ``entries_outside``,
        ``exits_outside`` and, when weighted, their ``*_weight`` twins."""
        del three_d, track_reason
        by_dims, by_shape = self._by_dims_shape(windows=windows, cohort_table=cohort_table)
        r = self._n_regions
        out: Dict[str, Tuple[Tuple[str, ...], Tuple[int, ...]]] = {
            "entries": (("region", "source") + by_dims, (r, self._n_sources) + by_shape),
            "exits": (("region", "cause") + by_dims, (r, len(CAUSES)) + by_shape),
            "entries_outside": (("region",), (r,)),
            "exits_outside": (("region",), (r,)),
        }
        if self._weighted:
            for base in ("entries", "exits", "entries_outside", "exits_outside"):
                out[f"{base}_weight"] = out[base]
        return out

    def accumulators(self, weight_term: int = 1) -> List[Accumulator]:
        """Count accumulators without clock bounds (preflight uses
        :meth:`accumulators_for`)."""
        accs = [
            Accumulator("entries", 1, 1),
            Accumulator("exits", 1, 1),
            Accumulator("entries_outside", 1, 1),
            Accumulator("exits_outside", 1, 1),
        ]
        if self._weighted:
            wt = int(weight_term)
            accs += [
                Accumulator("entries_weight", 1, wt),
                Accumulator("exits_weight", 1, wt),
                Accumulator("entries_outside_weight", 1, wt),
                Accumulator("exits_outside_weight", 1, wt),
            ]
        return accs

    def accumulators_for(self, weight_term: int, clock: StatsClock, scope_steps: int,
                         quantities: Mapping[str, Quantity]) -> List[Accumulator]:
        """Int64 headroom accumulators with the smallest of the window and age
        step bounds on ``entries`` and ``exits`` (``_outside`` arrays stay
        unbounded)."""
        del scope_steps, quantities
        sp = self.spec
        bounds: List[int] = []
        if "window" in sp.by and sp.window is not None:
            bounds.append(_clock.window_step_bound(self.inputs.window_specs[sp.window], clock))
        if "age" in sp.by and sp.age_bins is not None:
            bounds.append(_clock.age_step_bound(self.inputs.age_bins[sp.age_bins], clock.dt))
        sb: Optional[int] = min(bounds) if bounds else None
        accs = [
            Accumulator("entries", 1, 1, step_bound=sb),
            Accumulator("exits", 1, 1, step_bound=sb),
            Accumulator("entries_outside", 1, 1),
            Accumulator("exits_outside", 1, 1),
        ]
        if self._weighted:
            wt = int(weight_term)
            accs += [
                Accumulator("entries_weight", 1, wt, step_bound=sb),
                Accumulator("exits_weight", 1, wt, step_bound=sb),
                Accumulator("entries_outside_weight", 1, wt),
                Accumulator("exits_outside_weight", 1, wt),
            ]
        return accs

    # -- run ---------------------------------------------------------------

    def start(self, ctx: RunContext, state_in: Optional[Dict[str, np.ndarray]]) -> None:
        """Allocate the leg's dense arrays and resolve ``source_labels.layer``."""
        del state_in
        self._source_layer = label_layer(
            self._source_labels.n_layers, self._source_layer_opt,
            f"statistics item {self.name!r}: source_labels.layer")
        for opt_name, active in (
            ("first_entries", self._first_entries),
            ("duration_bins", self._duration_bins is not None),
            ("first_entry_ages_days", self._first_entry_ages_days is not None),
            ("per_particle", self._per_particle),
        ):
            if active:
                raise NotImplementedError(
                    f"statistics item {self.name!r}: regions option {opt_name!r} is not "
                    "implemented yet")
        sh = self.shapes(windows=ctx.windows, cohort_table=ctx.cohort_table,
                         three_d=ctx.three_d, track_reason=ctx.track_reason)
        self._ctx = ctx
        self._dims = {name: dims for name, (dims, _shape) in sh.items()}
        ent_dims, ent_shape = sh["entries"]
        ext_dims, ext_shape = sh["exits"]
        out_shape = sh["entries_outside"][1]
        self._entries = np.zeros(ent_shape, dtype=np.int64)
        self._exits = np.zeros(ext_shape, dtype=np.int64)
        self._entries_outside = np.zeros(out_shape, dtype=np.int64)
        self._exits_outside = np.zeros(out_shape, dtype=np.int64)
        self._ent_stride = dict(zip(ent_dims, _strides(ent_shape)))
        self._ext_stride = dict(zip(ext_dims, _strides(ext_shape)))
        if self._weighted:
            _require_weight_q(self.name, ctx)
            self._entries_weight = np.zeros(ent_shape, dtype=np.int64)
            self._exits_weight = np.zeros(ext_shape, dtype=np.int64)
            self._entries_outside_weight = np.zeros(out_shape, dtype=np.int64)
            self._exits_outside_weight = np.zeros(out_shape, dtype=np.int64)
        else:
            self._entries_weight = None
            self._exits_weight = None
            self._entries_outside_weight = None
            self._exits_outside_weight = None
        self._rows = []

    def _require(self) -> RunContext:
        if self._ctx is None:
            raise RuntimeError(f"statistics item {self.name!r}: start() was not called")
        return self._ctx

    def _bin_events(self, g: int, particle: np.ndarray, region: np.ndarray,
                    code: np.ndarray, frac: np.ndarray, *, second_dim: str,
                    stride: Mapping[str, int], acc: np.ndarray, out_acc: np.ndarray,
                    w_acc: Optional[np.ndarray], w_out_acc: Optional[np.ndarray]) -> None:
        ctx, sp, inp = self._ctx, self.spec, self.inputs
        reg64 = region.astype(np.int64)
        flat = reg64 * stride["region"] + code.astype(np.int64) * stride[second_dim]
        bad = np.zeros(particle.size, dtype=bool)
        for key in sp.by:
            if key == "window":
                idx = ctx.windows[sp.window].index(ctx.clock.time(g, frac))
            elif key == "cohort":
                idx = ctx.cohort[particle]
            else:  # age
                idx = inp.age_bins[sp.age_bins].index(
                    _clock.age_seconds(g, frac, ctx.release_step[particle], ctx.clock.dt))
            idx64 = np.asarray(idx).astype(np.int64, copy=False)
            flat += idx64 * stride[key]
            bad |= idx64 < 0
        cidx = np.where(bad, -1, flat)
        oidx = np.where(bad, reg64, -1)
        scatter_add(acc, cidx)
        scatter_add(out_acc, oidx)
        if self._weighted:
            q = ctx.weight_q[particle]
            scatter_add(w_acc, cidx, q)
            scatter_add(w_out_acc, oidx, q)

    def update(self, view: StepView) -> None:
        """Account the region entries and exits of one executed step."""
        ctx = self._ctx
        lab0 = view.label0(self._labels_name)
        lab1 = view.label(self._labels_name)
        src0 = view.label0(self._source_labels_name)[self._source_layer]
        g = view.g
        is_release = g == ctx.release_step
        ev = step_events(view.status0, view.status1, lab0, lab1, src0, is_release,
                         self._n_labels, self._n_src)
        p = ev["particle"]
        n = int(p.size)
        if n == 0:
            return

        region = ev["region"]
        frac = ev["frac"]
        kind = ev["kind"]
        code = ev["code"]

        is_entry = kind == KIND_ENTRY
        if is_entry.any():
            self._bin_events(
                g, p[is_entry], region[is_entry], code[is_entry], frac[is_entry],
                second_dim="source", stride=self._ent_stride,
                acc=self._entries, out_acc=self._entries_outside,
                w_acc=self._entries_weight, w_out_acc=self._entries_outside_weight)
        is_exit = ~is_entry
        if is_exit.any():
            self._bin_events(
                g, p[is_exit], region[is_exit], code[is_exit], frac[is_exit],
                second_dim="cause", stride=self._ext_stride,
                acc=self._exits, out_acc=self._exits_outside,
                w_acc=self._exits_weight, w_out_acc=self._exits_outside_weight)

        if self._log:
            at_start = frac == 0.0
            lon = np.where(at_start, view.lon0[p], view.lon1[p]).astype(np.float64)
            lat = np.where(at_start, view.lat0[p], view.lat1[p]).astype(np.float64)
            z = np.where(at_start, view.z0[p], view.z1[p]).astype(np.float64)
            row: Dict[str, np.ndarray] = {
                "particle": p + np.int64(ctx.particle_offset),
                "layer": ev["layer"],
                "region": region,
                "g": np.full(n, g, dtype=np.int64),
                "frac": frac,
                "ordinal": ev["ordinal"],
                "kind": kind,
                "code": code,
                "lon": lon,
                "lat": lat,
                "z": z,
            }
            if self._log_properties:
                n_particles = view.status0.shape[0]
                need_start = np.zeros(n_particles, dtype=bool)
                need_end = np.zeros(n_particles, dtype=bool)
                if at_start.any():
                    need_start[p[at_start]] = True
                at_end = ~at_start
                if at_end.any():
                    need_end[p[at_end]] = True
                has_start = bool(need_start.any())
                has_end = bool(need_end.any())
                empty_nan = np.full(n_particles, np.nan, dtype=np.float64)
                for prop_name in self._log_properties:
                    x0 = view.sample(prop_name, "start", need_start) if has_start else empty_nan
                    x1 = view.sample(prop_name, "end", need_end) if has_end else empty_nan
                    row[f"prop_{prop_name}"] = np.where(at_start, x0[p], x1[p])
            self._rows.append(row)

    # -- commit, coords, attrs, stream -------------------------------------

    def commit(self) -> Dict[str, DenseArray]:
        """Copies of the dense int64 arrays accumulated in this leg."""
        self._require()
        out: Dict[str, DenseArray] = {
            "entries": DenseArray(self._entries.copy(), self._dims["entries"]),
            "exits": DenseArray(self._exits.copy(), self._dims["exits"]),
            "entries_outside": DenseArray(self._entries_outside.copy(),
                                          self._dims["entries_outside"]),
            "exits_outside": DenseArray(self._exits_outside.copy(),
                                        self._dims["exits_outside"]),
        }
        if self._weighted:
            out["entries_weight"] = DenseArray(self._entries_weight.copy(),
                                               self._dims["entries_weight"])
            out["exits_weight"] = DenseArray(self._exits_weight.copy(),
                                             self._dims["exits_weight"])
            out["entries_outside_weight"] = DenseArray(self._entries_outside_weight.copy(),
                                                       self._dims["entries_outside_weight"])
            out["exits_outside_weight"] = DenseArray(self._exits_outside_weight.copy(),
                                                     self._dims["exits_outside_weight"])
        return out

    def coords(self) -> Dict[str, np.ndarray]:
        """Coordinates for ``region``, ``source``, ``cause`` and the ``by`` dims."""
        ctx = self._require()
        sp, inp = self.spec, self.inputs
        n_layers, n_labels = self._n_layers, self._n_labels
        base_rnames = (
            [str(name) for name in self._labels.names]
            if self._labels.names is not None
            else [str(j) for j in range(n_labels)]
        )
        base_snames = (
            [str(name) for name in self._source_labels.names]
            if self._source_labels.names is not None
            else [str(j) for j in range(self._n_src)]
        )
        out: Dict[str, np.ndarray] = {
            "region_layer": np.repeat(np.arange(n_layers, dtype=np.int32), n_labels),
            "region_label": np.tile(np.arange(n_labels, dtype=np.int32), n_layers),
            "region_name": np.array(base_rnames * n_layers, dtype=str),
            "source_label": np.concatenate([
                np.arange(self._n_src, dtype=np.int32),
                np.array(_SPECIAL_SOURCE_LABELS, dtype=np.int32),
            ]),
            "source_name": np.array(base_snames + list(SPECIAL_SOURCES), dtype=str),
            "cause": np.array(CAUSES, dtype=str),
        }
        for key in sp.by:
            if key == "window":
                w = ctx.windows[sp.window]
                out["window"] = w.keys.copy()
                out["window_start"] = w.start.copy()
                out["window_end"] = w.end.copy()
            elif key == "cohort":
                for col, v in ctx.cohort_table.items():
                    out[col] = np.asarray(v).copy()
            elif key == "age":
                e = inp.age_bins[sp.age_bins].edges_days
                out["age_lo_days"], out["age_hi_days"] = e[:-1].copy(), e[1:].copy()
        return out

    def coord_dims(self) -> Dict[str, str]:
        """Dimension of each coordinate returned by :meth:`coords`."""
        return _coord_dims(self.coords(), self._ctx.cohort_table, self.spec.by, _COORD_DIM)

    def attrs(self) -> Dict[str, object]:
        """Item attributes: ``measure``, ``first_last_order``, ``entry_sense``,
        ``source_labels`` and ``log_properties`` when configured."""
        ctx = self._require()
        out: Dict[str, object] = {
            "measure": "region events at step ends",
            "first_last_order": FIRST_LAST_ORDER,
            "entry_sense": ENTRY_SENSE,
            "source_labels": {
                "labels": self._source_labels_name,
                "layer": int(self._source_layer),
            },
        }
        if self._has_log_properties:
            out["log_properties"] = _log_property_attrs(self._log_properties, ctx)
        return out

    def stream_columns(self) -> Optional[Dict[str, np.dtype]]:
        """Row columns with ``log: true``, else ``None``."""
        if not self._log:
            return None
        return _row_columns_with_props(ROW_COLUMNS, self._log_properties)

    def streams(self) -> Dict[Optional[str], StreamSpec]:
        """The unnamed stream with subkey ``("layer", "region")`` when
        ``log: true``, else none."""
        cols = self.stream_columns()
        if cols is None:
            return {}
        return {None: StreamSpec(cols, ("layer", "region"), ("g",))}

    def take_rows(self) -> Optional[Dict[str, np.ndarray]]:
        """Rows accumulated since the last call (empty columns when none), or
        ``None`` without ``log``."""
        cols = self.stream_columns()
        if cols is None:
            return None
        rows, self._rows = self._rows, []
        if not rows:
            return {col: np.zeros(0, dtype=dt) for col, dt in cols.items()}
        return {col: np.concatenate([r[col] for r in rows]).astype(dt, copy=False)
                for col, dt in cols.items()}
