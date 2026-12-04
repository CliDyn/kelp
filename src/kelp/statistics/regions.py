"""Labelled-region entry, exit, stay and per-particle statistics (``regions``).

Regions are ``(layer, label)`` pairs of a configured label definition, indexed
as ``region = layer * n_labels + label``.  Occupancy is decided at step ends:
a particle is inside region ``L`` when its status is ``ALIVE`` and its label
on that layer is ``L >= 0``; ``BEACHED`` and ``OUTSIDE`` particles are in no
region, and a step that skips across a region with both ends outside emits no
event.

For each particle and layer in global step ``g``:

1. **Entry by release** at ``(g, 0.0)`` (step end ``n = g``) when
   ``g == release_step`` and the pre-step state is ``ALIVE`` inside
   ``L0 >= 0`` (source ``released_inside``).
2. **Exit** at ``(g, 1.0)`` (step end ``n = g + 1``) when ``L0 >= 0`` and
   ``L1 != L0`` (cause ``left`` for ``ALIVE``, ``beached`` for ``BEACHED``,
   ``outside`` for ``OUTSIDE``; with ``time.max_age_days``, ``expired`` for
   ``EXPIRED``, an end cause of its own).
3. **Step-end entry** at ``(g, 1.0)`` (step end ``n = g + 1``) when
   ``L1 >= 0`` and ``L1 != L0`` (source ``resuspended`` when pre-step status
   is ``BEACHED``, else the pre-step label on ``source_labels`` or ``none``
   when ``-1``).

Events are decided from the step pair alone (:func:`step_events`) and ordered
per particle by ``(layer, frac, exit before entry)``.  State and table updates
run in three passes in that order (release entries, exits, step-end entries),
followed by incrementing ``steps_inside`` at every inside step end.  Because
the release instant is not a step end, a stay that began by release has
``steps_inside`` one less than its duration in steps ``n_exit - n_entry``.
Entry, exit, first and last follow the run's order of steps; in a backward run
an entry is water leaving the region in physical time.

The module imports neither :mod:`kelp.tracking` nor
:mod:`kelp.statistics.sampler`.
"""
from __future__ import annotations

from typing import ClassVar, Dict, FrozenSet, List, Mapping, Optional, Tuple

import numpy as np

from ..core.particles import ParticleStatus
from . import clock as _clock
from .base import (Accumulator, DenseArray, ResolvedInputs, RunContext, StateArray, Statistic,
                   StepView, StreamSpec, register_item, scatter_add)
from .clock import StatsClock, Windows
from .config import ItemSpec
from .grids import label_layer
from .items import (FIRST_LAST_ORDER, _class_values, _coord_dims, _group_values,
                    _log_property_attrs, _n_classes, _n_cohorts, _n_groups,
                    _rank_within_particle, _require_group, _require_hash_class,
                    _require_weight_q, _row_columns_with_props, _strides, _weighted)
from .quantities import Quantity

try:
    from numba import get_num_threads, njit, prange
    _HAVE_NUMBA = True
except ImportError:  # pragma: no cover
    _HAVE_NUMBA = False
    prange = range

    def get_num_threads() -> int:
        return 1

__all__ = [
    "CAUSES", "CAUSES_EXPIRY", "SPECIAL_SOURCES", "CAUSE_LEFT", "CAUSE_BEACHED",
    "CAUSE_OUTSIDE", "CAUSE_EXPIRED",
    "KIND_ENTRY", "KIND_EXIT", "ENTRY_SENSE", "ROW_COLUMNS", "OPEN_STAY_COLUMNS",
    "TABLE_COLUMNS", "step_events", "Regions",
]

_ALIVE = int(ParticleStatus.ALIVE)
_BEACHED = int(ParticleStatus.BEACHED)
_EXPIRED = int(ParticleStatus.EXPIRED)
_SECONDS_PER_DAY = 86400.0

#: Exit cause codes (0, 1, 2) and coordinate values on the ``cause`` dim.
CAUSES: Tuple[str, ...] = ("left", "beached", "outside")
CAUSE_LEFT = 0
CAUSE_BEACHED = 1
CAUSE_OUTSIDE = 2
#: Exit cause code 3 of an item with the flag ``expiry`` (``time.max_age_days``):
#: the post-step status is EXPIRED.
CAUSE_EXPIRED = 3
#: :data:`CAUSES` of an item with the flag ``expiry``.
CAUSES_EXPIRY: Tuple[str, ...] = CAUSES + ("expired",)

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

#: Open-stay state and end-of-store table columns, dims ``(particle, layer)``
#: (16 B per particle and layer; ``-1`` when no stay is open).
OPEN_STAY_COLUMNS: Tuple[Tuple[str, type, int], ...] = (
    ("open_region", np.int32, -1),
    ("open_entry_n", np.int64, -1),
    ("open_source", np.int32, -1),
)

#: Per-particle table columns with ``per_particle: true``, dims
#: ``(particle, region)`` (50 B per particle and region; ``-1`` means none for
#: step/source/cause columns; an entry is missing exactly when ``entries == 0``).
TABLE_COLUMNS: Tuple[Tuple[str, type, int], ...] = (
    ("first_entry_n", np.int64, -1),
    ("first_source", np.int32, -1),
    ("first_exit_n", np.int64, -1),
    ("first_cause", np.int8, -1),
    ("last_entry_n", np.int64, -1),
    ("last_exit_n", np.int64, -1),
    ("steps_inside", np.int64, 0),
    ("entries", np.int32, 0),
    ("inside", np.int8, 0),
)

_COORD_DIM: Dict[str, str] = {
    "region_layer": "region",
    "region_label": "region",
    "region_name": "region",
    "source_label": "source",
    "source_name": "source",
    "cause": "cause",
    "duration_lo_days": "duration",
    "duration_hi_days": "duration",
    "window": "window",
    "window_start": "window",
    "window_end": "window",
    "age_lo_days": "age",
    "age_hi_days": "age",
    "group": "group",
    "class": "class",
}


if _HAVE_NUMBA:
    @njit(parallel=True, cache=True)
    def _regions_count_kernel(
        s0, s1, a0, a1,
        use_rel_step, g, release_step, is_release,
        do_steps_inside, steps_in, nl,
        chunk_bounds, chunk_counts,
    ):  # pragma: no cover - compiled
        n_layers = a0.shape[0]
        n_chunks = chunk_bounds.shape[0] - 1
        for c in prange(n_chunks):
            p0 = chunk_bounds[c]
            p1 = chunk_bounds[c + 1]
            cnt = np.int64(0)
            for i in range(p0, p1):
                al0 = s0[i] == _ALIVE
                al1 = s1[i] == _ALIVE
                rel_i = (release_step[i] == g) if use_rel_step else is_release[i]
                for lay in range(n_layers):
                    l0 = int(a0[lay, i]) if al0 else -1
                    l1 = int(a1[lay, i]) if al1 else -1
                    if do_steps_inside and l1 >= 0:
                        steps_in[i, lay * nl + l1] += 1
                    if rel_i and l0 >= 0:
                        cnt += 1
                    if l0 >= 0 and l1 != l0:
                        cnt += 1
                    if l1 >= 0 and l1 != l0:
                        cnt += 1
            chunk_counts[c] = cnt

    @njit(parallel=True, cache=True)
    def _regions_fill_kernel(
        s0, s1, a0, a1, sr0,
        use_rel_step, g, release_step, is_release,
        nl, ns,
        chunk_bounds, offsets,
        out_part, out_layer, out_region, out_frac, out_kind, out_code, out_ord,
    ):  # pragma: no cover - compiled
        n_layers = a0.shape[0]
        n_chunks = chunk_bounds.shape[0] - 1
        for c in prange(n_chunks):
            p0 = chunk_bounds[c]
            p1 = chunk_bounds[c + 1]
            pos = offsets[c]
            for i in range(p0, p1):
                s0i = s0[i]
                s1i = s1[i]
                al0 = s0i == _ALIVE
                al1 = s1i == _ALIVE
                rel_i = (release_step[i] == g) if use_rel_step else is_release[i]
                if s1i == _ALIVE:
                    exit_c = np.int32(CAUSE_LEFT)
                elif s1i == _BEACHED:
                    exit_c = np.int32(CAUSE_BEACHED)
                elif s1i == _EXPIRED:
                    exit_c = np.int32(CAUSE_EXPIRED)
                else:
                    exit_c = np.int32(CAUSE_OUTSIDE)
                if s0i == _BEACHED:
                    ent_c = np.int32(ns + 2)
                else:
                    sv = int(sr0[i])
                    ent_c = np.int32(sv if sv >= 0 else ns)
                ord_i = np.int32(0)
                for lay in range(n_layers):
                    l0 = int(a0[lay, i]) if al0 else -1
                    l1 = int(a1[lay, i]) if al1 else -1
                    if rel_i and l0 >= 0:
                        out_part[pos] = i
                        out_layer[pos] = np.int16(lay)
                        out_region[pos] = np.int32(lay * nl + l0)
                        out_frac[pos] = 0.0
                        out_kind[pos] = np.int8(KIND_ENTRY)
                        out_code[pos] = np.int32(ns + 1)
                        out_ord[pos] = ord_i
                        pos += 1
                        ord_i += np.int32(1)
                    if l0 >= 0 and l1 != l0:
                        out_part[pos] = i
                        out_layer[pos] = np.int16(lay)
                        out_region[pos] = np.int32(lay * nl + l0)
                        out_frac[pos] = 1.0
                        out_kind[pos] = np.int8(KIND_EXIT)
                        out_code[pos] = exit_c
                        out_ord[pos] = ord_i
                        pos += 1
                        ord_i += np.int32(1)
                    if l1 >= 0 and l1 != l0:
                        out_part[pos] = i
                        out_layer[pos] = np.int16(lay)
                        out_region[pos] = np.int32(lay * nl + l1)
                        out_frac[pos] = 1.0
                        out_kind[pos] = np.int8(KIND_ENTRY)
                        out_code[pos] = ent_c
                        out_ord[pos] = ord_i
                        pos += 1
                        ord_i += np.int32(1)


_DUMMY_I64 = np.zeros(1, dtype=np.int64)
_DUMMY_I64_2D = np.zeros((1, 1), dtype=np.int64)
_DUMMY_BOOL = np.zeros(1, dtype=np.bool_)


def _step_events_parallel(
    s0: np.ndarray, s1: np.ndarray, a0: np.ndarray, a1: np.ndarray,
    sr0: np.ndarray, *, use_rel_step: bool, g: int,
    release_step: np.ndarray, is_release: np.ndarray,
    n_labels: int, n_src: int,
    steps_inside: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Parallel transition scan (and optional fused ``steps_inside`` increment)."""
    n_p = int(s0.shape[0])
    n_threads = max(1, int(get_num_threads()))
    n_chunks = min(n_threads * 4, n_p) if n_p >= 256 else 1
    chunk_bounds = np.linspace(0, n_p, n_chunks + 1, dtype=np.int64)
    chunk_counts = np.empty(n_chunks, dtype=np.int64)
    do_steps = steps_inside is not None
    steps_arr = steps_inside if do_steps else _DUMMY_I64_2D
    _regions_count_kernel(
        s0, s1, a0, a1,
        use_rel_step, int(g), release_step, is_release,
        do_steps, steps_arr, int(n_labels),
        chunk_bounds, chunk_counts,
    )
    offsets = np.zeros(n_chunks + 1, dtype=np.int64)
    np.cumsum(chunk_counts, out=offsets[1:])
    total = int(offsets[-1])
    if total == 0:
        return _empty_events()
    out_part = np.empty(total, dtype=np.int64)
    out_layer = np.empty(total, dtype=np.int16)
    out_region = np.empty(total, dtype=np.int32)
    out_frac = np.empty(total, dtype=np.float64)
    out_kind = np.empty(total, dtype=np.int8)
    out_code = np.empty(total, dtype=np.int32)
    out_ord = np.empty(total, dtype=np.int32)
    _regions_fill_kernel(
        s0, s1, a0, a1, sr0,
        use_rel_step, int(g), release_step, is_release,
        int(n_labels), int(n_src),
        chunk_bounds, offsets,
        out_part, out_layer, out_region, out_frac, out_kind, out_code, out_ord,
    )
    return {
        "particle": out_part,
        "layer": out_layer,
        "region": out_region,
        "frac": out_frac,
        "kind": out_kind,
        "code": out_code,
        "ordinal": out_ord,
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
    s0 = np.ascontiguousarray(status0, dtype=np.int8)
    s1 = np.ascontiguousarray(status1, dtype=np.int8)
    a0 = np.ascontiguousarray(lab0, dtype=np.int32)
    a1 = np.ascontiguousarray(lab1, dtype=np.int32)
    if a0.ndim == 1:
        a0 = a0[None, :]
    if a1.ndim == 1:
        a1 = a1[None, :]
    sr0 = np.ascontiguousarray(src0, dtype=np.int32)
    rel = np.ascontiguousarray(is_release, dtype=np.bool_)
    nl = int(n_labels)
    ns = int(n_src)

    if s0.size == 0 or a0.shape[0] == 0:
        return _empty_events()

    if _HAVE_NUMBA:
        return _step_events_parallel(
            s0, s1, a0, a1, sr0,
            use_rel_step=False, g=0, release_step=_DUMMY_I64, is_release=rel,
            n_labels=nl, n_src=ns, steps_inside=None,
        )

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
                         np.where(s1_ev == _BEACHED, CAUSE_BEACHED,
                                  np.where(s1_ev == _EXPIRED, CAUSE_EXPIRED, CAUSE_OUTSIDE)))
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
    """Entries, first entries, exits, stays and per-particle summaries of
    labelled regions, with optional event rows.

    Every event is decided from the pre-step and post-hook positions of the
    step (:func:`step_events`) and binned at its instant ``(g, frac)`` into
    ``entries (region, source, <by>)``, ``first_entries (region, source, <by>)``
    (with ``first_entries: true``), ``exits (region, cause, <by>)`` and
    ``stays (region, cause, duration, <by>)`` (with ``duration_bins``), plus
    one ``*_outside (region)`` array per dense array for events whose window,
    age, cohort or duration bin is ``-1``.  With ``weighted: true`` the
    corresponding ``*_weight`` twins accumulate the integer particle weight
    ``q_p``.

    Open stays per ``(particle, layer)`` are kept in state (always) and written
    to the end-of-store table together with the per-particle table
    (:data:`TABLE_COLUMNS`, dims ``(particle, region)``) when
    ``per_particle: true``.  Because the release instant is not a step end, a
    stay that began by release has ``steps_inside`` one less than its duration
    in steps ``n_exit - n_entry``.
    """

    window_rule: ClassVar[str] = "event"
    primary_array: ClassVar[str] = "entries"
    table_step_rules: ClassVar[Optional[Dict[str, str]]] = {
        "open_entry_n": "nonneg",
        "first_entry_n": "nonneg",
        "first_exit_n": "nonneg",
        "last_entry_n": "nonneg",
        "last_exit_n": "nonneg",
    }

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
        self._first_entry_ages_days: Optional[Tuple[float, float]] = opts.get(
            "first_entry_ages_days")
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
        self._first_entries_arr: Optional[np.ndarray] = None
        self._first_entries_outside: Optional[np.ndarray] = None
        self._stays: Optional[np.ndarray] = None
        self._stays_outside: Optional[np.ndarray] = None
        self._entries_weight: Optional[np.ndarray] = None
        self._exits_weight: Optional[np.ndarray] = None
        self._entries_outside_weight: Optional[np.ndarray] = None
        self._exits_outside_weight: Optional[np.ndarray] = None
        self._first_entries_weight: Optional[np.ndarray] = None
        self._first_entries_outside_weight: Optional[np.ndarray] = None
        self._stays_weight: Optional[np.ndarray] = None
        self._stays_outside_weight: Optional[np.ndarray] = None
        self._ent_stride: Dict[str, int] = {}
        self._ext_stride: Dict[str, int] = {}
        self._stay_stride: Dict[str, int] = {}
        self._open_region: Optional[np.ndarray] = None
        self._open_entry_n: Optional[np.ndarray] = None
        self._open_source: Optional[np.ndarray] = None
        self._visited: Optional[np.ndarray] = None
        self._table: Optional[Dict[str, np.ndarray]] = None
        self._rows: List[Dict[str, np.ndarray]] = []

    # -- sampling, preflight & memory --------------------------------------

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

    def state_bytes(self, n_particles: int) -> int:
        """Bytes of per-particle state: ``16 * P * L`` for open stays, plus
        ``P * ceil(R / 8)`` with ``first_entries``, plus ``50 * P * R`` with
        ``per_particle``."""
        p = int(n_particles)
        total = 16 * p * self._n_layers
        if self._first_entries:
            total += p * ((self._n_regions + 7) // 8)
        if self._per_particle:
            total += 50 * p * self._n_regions
        return total

    def scratch_bytes(self, n_particles: int) -> int:
        """Bytes of per-step transient scratch: ``4 * P * (L + L_source + 2)``
        for the pre-step cells and labels."""
        return 4 * int(n_particles) * (self._n_layers + int(self._source_labels.n_layers) + 2)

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
            elif key == "group":
                dims.append("group")
                shape.append(_n_groups(inp, self.name))
            elif key == "class":
                dims.append("class")
                shape.append(_n_classes(inp, self.name))
            else:
                raise ValueError(f"statistics item {self.name!r}: by key {key!r} is not "
                                 f"available for a {self.type} item")
        return tuple(dims), tuple(shape)

    def _causes(self) -> Tuple[str, ...]:
        """The ``cause`` coordinate: :data:`CAUSES_EXPIRY` with the flag ``expiry``."""
        return CAUSES_EXPIRY if self.expiry else CAUSES

    def shapes(self, *, windows: Mapping[str, Windows],
               cohort_table: Optional[Dict[str, np.ndarray]], three_d: bool,
               track_reason: bool) -> Dict[str, Tuple[Tuple[str, ...], Tuple[int, ...]]]:
        """Dense array shapes: ``entries``, ``exits``, optional
        ``first_entries`` and ``stays``, their ``*_outside`` arrays and, when
        weighted, their ``*_weight`` twins."""
        del three_d, track_reason
        by_dims, by_shape = self._by_dims_shape(windows=windows, cohort_table=cohort_table)
        r = self._n_regions
        out: Dict[str, Tuple[Tuple[str, ...], Tuple[int, ...]]] = {
            "entries": (("region", "source") + by_dims, (r, self._n_sources) + by_shape),
            "exits": (("region", "cause") + by_dims, (r, len(self._causes())) + by_shape),
            "entries_outside": (("region",), (r,)),
            "exits_outside": (("region",), (r,)),
        }
        if self._first_entries:
            out["first_entries"] = (("region", "source") + by_dims,
                                    (r, self._n_sources) + by_shape)
            out["first_entries_outside"] = (("region",), (r,))
        if self._duration_bins is not None:
            n_dur = int(self.inputs.age_bins[self._duration_bins].n)
            out["stays"] = (("region", "cause", "duration") + by_dims,
                            (r, len(self._causes()), n_dur) + by_shape)
            out["stays_outside"] = (("region",), (r,))
        if self._weighted:
            for base in list(out):
                out[f"{base}_weight"] = out[base]
        return out

    def accumulators(self, weight_term: int = 1) -> List[Accumulator]:
        """Count accumulators without clock bounds (preflight uses
        :meth:`accumulators_for`)."""
        base = [
            Accumulator("entries", 1, 1),
            Accumulator("exits", 1, 1),
            Accumulator("entries_outside", 1, 1),
            Accumulator("exits_outside", 1, 1),
        ]
        if self._first_entries:
            base += [
                Accumulator("first_entries", 1, 1, step_bound=1),
                Accumulator("first_entries_outside", 1, 1, step_bound=1),
            ]
        if self._duration_bins is not None:
            base += [
                Accumulator("stays", 1, 1),
                Accumulator("stays_outside", 1, 1),
            ]
        if self._weighted:
            wt = int(weight_term)
            base += [Accumulator(f"{a.name}_weight", a.multiplicity, wt, step_bound=a.step_bound)
                     for a in list(base)]
        return base

    def accumulators_for(self, weight_term: int, clock: StatsClock, scope_steps: int,
                         quantities: Mapping[str, Quantity]) -> List[Accumulator]:
        """Int64 headroom accumulators: window/age step bound on ``entries``,
        ``exits`` and ``stays``, ``step_bound = 1`` on ``first_entries`` and
        ``first_entries_outside``, unbounded on the other ``_outside`` arrays."""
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
        if self._first_entries:
            accs += [
                Accumulator("first_entries", 1, 1, step_bound=1),
                Accumulator("first_entries_outside", 1, 1, step_bound=1),
            ]
        if self._duration_bins is not None:
            accs += [
                Accumulator("stays", 1, 1, step_bound=sb),
                Accumulator("stays_outside", 1, 1),
            ]
        if self._weighted:
            wt = int(weight_term)
            accs += [Accumulator(f"{a.name}_weight", a.multiplicity, wt, step_bound=a.step_bound)
                     for a in list(accs)]
        return accs

    # -- run ---------------------------------------------------------------

    def start(self, ctx: RunContext, state_in: Optional[Dict[str, np.ndarray]]) -> None:
        """Allocate the leg's dense arrays and initialise or restore per-particle
        state (open stays, optional visited bits and per-particle table)."""
        self._source_layer = label_layer(
            self._source_labels.n_layers, self._source_layer_opt,
            f"statistics item {self.name!r}: source_labels.layer")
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

        if self._first_entries:
            self._first_entries_arr = np.zeros(ent_shape, dtype=np.int64)
            self._first_entries_outside = np.zeros(out_shape, dtype=np.int64)
        else:
            self._first_entries_arr = None
            self._first_entries_outside = None

        if self._duration_bins is not None:
            stay_dims, stay_shape = sh["stays"]
            self._stays = np.zeros(stay_shape, dtype=np.int64)
            self._stays_outside = np.zeros(out_shape, dtype=np.int64)
            self._stay_stride = dict(zip(stay_dims, _strides(stay_shape)))
        else:
            self._stays = None
            self._stays_outside = None
            self._stay_stride = {}

        if "group" in self.spec.by:
            _require_group(self.name, ctx)
        if "class" in self.spec.by:
            _require_hash_class(self.name, ctx)
        if self._weighted:
            _require_weight_q(self.name, ctx)
            self._entries_weight = np.zeros(ent_shape, dtype=np.int64)
            self._exits_weight = np.zeros(ext_shape, dtype=np.int64)
            self._entries_outside_weight = np.zeros(out_shape, dtype=np.int64)
            self._exits_outside_weight = np.zeros(out_shape, dtype=np.int64)
            if self._first_entries:
                self._first_entries_weight = np.zeros(ent_shape, dtype=np.int64)
                self._first_entries_outside_weight = np.zeros(out_shape, dtype=np.int64)
            else:
                self._first_entries_weight = None
                self._first_entries_outside_weight = None
            if self._duration_bins is not None:
                self._stays_weight = np.zeros(sh["stays"][1], dtype=np.int64)
                self._stays_outside_weight = np.zeros(out_shape, dtype=np.int64)
            else:
                self._stays_weight = None
                self._stays_outside_weight = None
        else:
            self._entries_weight = None
            self._exits_weight = None
            self._entries_outside_weight = None
            self._exits_outside_weight = None
            self._first_entries_weight = None
            self._first_entries_outside_weight = None
            self._stays_weight = None
            self._stays_outside_weight = None

        n_p = int(ctx.n_particles)
        open_shape = (n_p, self._n_layers)
        vis_shape = (n_p, (self._n_regions + 7) // 8)
        tab_shape = (n_p, self._n_regions)
        specs: List[Tuple[str, type, int, Tuple[int, int], str]] = [
            (col, dtype, fill, open_shape, "particles, layers")
            for col, dtype, fill in OPEN_STAY_COLUMNS
        ]
        if self._first_entries:
            specs.append(("visited", np.uint8, 0, vis_shape, "particles, region_bytes"))
        if self._per_particle:
            specs.extend(
                (col, dtype, fill, tab_shape, "particles, regions")
                for col, dtype, fill in TABLE_COLUMNS
            )
        expected_names = [col for col, _, _, _, _ in specs]
        loaded: Dict[str, np.ndarray] = {}
        for col, dtype, fill, shape, label in specs:
            if state_in is None:
                loaded[col] = np.full(shape, fill, dtype=dtype)
                continue
            if col not in state_in:
                raise ValueError(
                    f"statistics item {self.name!r}: the restart state has no {col!r}; "
                    f"valid: {', '.join(expected_names)}")
            a = np.asarray(state_in[col])
            if a.shape != shape:
                raise ValueError(
                    f"statistics item {self.name!r}: the restart state's {col!r} has the "
                    f"shape {a.shape}; valid: {shape} ({label})")
            loaded[col] = np.array(a, dtype=dtype, order="C")

        self._open_region = loaded["open_region"]
        self._open_entry_n = loaded["open_entry_n"]
        self._open_source = loaded["open_source"]
        self._visited = loaded["visited"] if self._first_entries else None
        self._table = (
            {col: loaded[col] for col, _, _ in TABLE_COLUMNS}
            if self._per_particle else None
        )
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
            elif key == "group":
                idx = ctx.group[particle]
            elif key == "class":
                idx = ctx.hash_class[particle]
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

    def _bin_stays(self, g: int, particle: np.ndarray, region: np.ndarray,
                   cause: np.ndarray, dur_bin: np.ndarray) -> None:
        ctx, sp, inp = self._ctx, self.spec, self.inputs
        stride = self._stay_stride
        reg64 = region.astype(np.int64)
        dur64 = np.asarray(dur_bin, dtype=np.int64)
        flat = (reg64 * stride["region"]
                + cause.astype(np.int64) * stride["cause"]
                + dur64 * stride["duration"])
        bad = dur64 < 0
        frac = np.ones(particle.size, dtype=np.float64)
        for key in sp.by:
            if key == "window":
                idx = ctx.windows[sp.window].index(ctx.clock.time(g, frac))
            elif key == "cohort":
                idx = ctx.cohort[particle]
            elif key == "group":
                idx = ctx.group[particle]
            elif key == "class":
                idx = ctx.hash_class[particle]
            else:  # age
                idx = inp.age_bins[sp.age_bins].index(
                    _clock.age_seconds(g, frac, ctx.release_step[particle], ctx.clock.dt))
            idx64 = np.asarray(idx).astype(np.int64, copy=False)
            flat += idx64 * stride[key]
            bad |= idx64 < 0
        cidx = np.where(bad, -1, flat)
        oidx = np.where(bad, reg64, -1)
        scatter_add(self._stays, cidx)
        scatter_add(self._stays_outside, oidx)
        if self._weighted:
            q = ctx.weight_q[particle]
            scatter_add(self._stays_weight, cidx, q)
            scatter_add(self._stays_outside_weight, oidx, q)

    def _apply_entries(self, g: int, particle: np.ndarray, layer: np.ndarray,
                       region: np.ndarray, source: np.ndarray, frac_val: float) -> None:
        """Apply one pass of entries (all at ``frac_val``: ``0.0`` or ``1.0``).

        Within a pass every ``(particle, layer)`` and ``(particle, region)`` is
        distinct; two layers of one particle may still share a byte of
        ``visited``, so bits are set with ``np.bitwise_or.at``.
        """
        ctx = self._ctx
        n = int(particle.size)
        frac = np.full(n, frac_val, dtype=np.float64)
        step_end_n = np.int64(g + (0 if frac_val == 0.0 else 1))

        self._bin_events(
            g, particle, region, source, frac,
            second_dim="source", stride=self._ent_stride,
            acc=self._entries, out_acc=self._entries_outside,
            w_acc=self._entries_weight, w_out_acc=self._entries_outside_weight)

        if self._first_entries:
            if self._first_entry_ages_days is not None:
                lo_s = self._first_entry_ages_days[0] * _SECONDS_PER_DAY
                hi_s = self._first_entry_ages_days[1] * _SECONDS_PER_DAY
                ages = _clock.age_seconds(g, frac, ctx.release_step[particle], ctx.clock.dt)
                keep = (ages >= lo_s) & (ages < hi_s)
                p_c, reg_c, src_c, frac_c = particle[keep], region[keep], source[keep], frac[keep]
            else:
                p_c, reg_c, src_c, frac_c = particle, region, source, frac
            if p_c.size > 0:
                byte_idx = reg_c >> 3
                bit_mask = (np.uint8(1) << (reg_c & 7).astype(np.uint8))
                is_new = (self._visited[p_c, byte_idx] & bit_mask) == 0
                if is_new.any():
                    p_n = p_c[is_new]
                    reg_n = reg_c[is_new]
                    src_n = src_c[is_new]
                    frac_n = frac_c[is_new]
                    np.bitwise_or.at(self._visited, (p_n, byte_idx[is_new]), bit_mask[is_new])
                    self._bin_events(
                        g, p_n, reg_n, src_n, frac_n,
                        second_dim="source", stride=self._ent_stride,
                        acc=self._first_entries_arr, out_acc=self._first_entries_outside,
                        w_acc=self._first_entries_weight,
                        w_out_acc=self._first_entries_outside_weight)

        if self._per_particle:
            t = self._table
            is_first = t["entries"][particle, region] == 0
            if is_first.any():
                pf, rf, sf = particle[is_first], region[is_first], source[is_first]
                t["first_entry_n"][pf, rf] = step_end_n
                t["first_source"][pf, rf] = sf
            t["last_entry_n"][particle, region] = step_end_n
            t["entries"][particle, region] += 1
            t["inside"][particle, region] = 1

        lab = (region - layer.astype(np.int32) * np.int32(self._n_labels)).astype(np.int32)
        self._open_region[particle, layer] = lab
        self._open_entry_n[particle, layer] = step_end_n
        self._open_source[particle, layer] = source

    def _apply_exits(self, g: int, particle: np.ndarray, layer: np.ndarray,
                     region: np.ndarray, cause: np.ndarray) -> None:
        """Apply the pass of exits at step end ``n = g + 1``."""
        ctx = self._ctx
        step_end_n = np.int64(g + 1)
        frac = np.ones(particle.size, dtype=np.float64)

        self._bin_events(
            g, particle, region, cause, frac,
            second_dim="cause", stride=self._ext_stride,
            acc=self._exits, out_acc=self._exits_outside,
            w_acc=self._exits_weight, w_out_acc=self._exits_outside_weight)

        if self._duration_bins is not None:
            entry_n = self._open_entry_n[particle, layer]
            dur_s = (step_end_n - entry_n).astype(np.float64) * ctx.clock.dt
            dur_bin = self.inputs.age_bins[self._duration_bins].index(dur_s)
            self._bin_stays(g, particle, region, cause, dur_bin)

        if self._per_particle:
            t = self._table
            is_first_exit = ((t["entries"][particle, region] == 1)
                             & (t["first_exit_n"][particle, region] == -1))
            if is_first_exit.any():
                pf, rf, cf = particle[is_first_exit], region[is_first_exit], cause[is_first_exit]
                t["first_exit_n"][pf, rf] = step_end_n
                t["first_cause"][pf, rf] = cf.astype(np.int8)
            t["last_exit_n"][particle, region] = step_end_n
            t["inside"][particle, region] = 0

        self._open_region[particle, layer] = -1
        self._open_entry_n[particle, layer] = -1
        self._open_source[particle, layer] = -1

    def update(self, view: StepView) -> None:
        """Account the region events, stays and inside-step counts of one step."""
        ctx = self._ctx
        lab0 = view.label0(self._labels_name)
        lab1 = view.label(self._labels_name)
        src0 = view.label0(self._source_labels_name)[self._source_layer]
        g = view.g
        if _HAVE_NUMBA and view.status0.size > 0 and lab0.shape[0] > 0:
            s0 = np.ascontiguousarray(view.status0, dtype=np.int8)
            s1 = np.ascontiguousarray(view.status1, dtype=np.int8)
            a0 = np.ascontiguousarray(lab0, dtype=np.int32)
            a1 = np.ascontiguousarray(lab1, dtype=np.int32)
            sr0 = np.ascontiguousarray(src0, dtype=np.int32)
            steps_in = self._table["steps_inside"] if self._per_particle else None
            ev = _step_events_parallel(
                s0, s1, a0, a1, sr0,
                use_rel_step=True, g=int(g),
                release_step=ctx.release_step, is_release=_DUMMY_BOOL,
                n_labels=self._n_labels, n_src=self._n_src,
                steps_inside=steps_in,
            )
            steps_done = True
        else:
            is_release = g == ctx.release_step
            ev = step_events(view.status0, view.status1, lab0, lab1, src0, is_release,
                             self._n_labels, self._n_src)
            steps_done = False
        p = ev["particle"]
        n = int(p.size)
        if n > 0:
            layer = ev["layer"]
            region = ev["region"]
            frac = ev["frac"]
            kind = ev["kind"]
            code = ev["code"]

            is_entry = kind == KIND_ENTRY
            is_rel_entry = is_entry & (frac == 0.0)
            is_exit = kind == KIND_EXIT
            is_end_entry = is_entry & (frac == 1.0)

            # Three ordered passes: release entries -> exits -> step-end entries
            if is_rel_entry.any():
                self._apply_entries(
                    g, p[is_rel_entry], layer[is_rel_entry],
                    region[is_rel_entry], code[is_rel_entry], 0.0)
            if is_exit.any():
                self._apply_exits(
                    g, p[is_exit], layer[is_exit], region[is_exit], code[is_exit])
            if is_end_entry.any():
                self._apply_entries(
                    g, p[is_end_entry], layer[is_end_entry],
                    region[is_end_entry], code[is_end_entry], 1.0)

            if self._log:
                at_start = frac == 0.0
                lon = np.where(at_start, view.lon0[p], view.lon1[p]).astype(np.float64)
                lat = np.where(at_start, view.lat0[p], view.lat1[p]).astype(np.float64)
                z = np.where(at_start, view.z0[p], view.z1[p]).astype(np.float64)
                row: Dict[str, np.ndarray] = {
                    "particle": p + np.int64(ctx.particle_offset),
                    "layer": layer,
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

        if self._per_particle and not steps_done:
            alive1 = view.status1 == _ALIVE
            if alive1.any():
                steps_in = self._table["steps_inside"]
                nl = np.int32(self._n_labels)
                for lay in range(self._n_layers):
                    l1 = lab1[lay]
                    in_reg = alive1 & (l1 >= 0)
                    if in_reg.any():
                        ps = np.flatnonzero(in_reg)
                        reg = np.int32(lay) * nl + l1[ps]
                        steps_in[ps, reg] += 1

    # -- commit, state, tables, coords, attrs, stream ----------------------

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
        if self._first_entries:
            out["first_entries"] = DenseArray(self._first_entries_arr.copy(),
                                              self._dims["first_entries"])
            out["first_entries_outside"] = DenseArray(self._first_entries_outside.copy(),
                                                      self._dims["first_entries_outside"])
        if self._duration_bins is not None:
            out["stays"] = DenseArray(self._stays.copy(), self._dims["stays"])
            out["stays_outside"] = DenseArray(self._stays_outside.copy(),
                                              self._dims["stays_outside"])
        if self._weighted:
            out["entries_weight"] = DenseArray(self._entries_weight.copy(),
                                               self._dims["entries_weight"])
            out["exits_weight"] = DenseArray(self._exits_weight.copy(),
                                             self._dims["exits_weight"])
            out["entries_outside_weight"] = DenseArray(self._entries_outside_weight.copy(),
                                                       self._dims["entries_outside_weight"])
            out["exits_outside_weight"] = DenseArray(self._exits_outside_weight.copy(),
                                                     self._dims["exits_outside_weight"])
            if self._first_entries:
                out["first_entries_weight"] = DenseArray(
                    self._first_entries_weight.copy(), self._dims["first_entries_weight"])
                out["first_entries_outside_weight"] = DenseArray(
                    self._first_entries_outside_weight.copy(),
                    self._dims["first_entries_outside_weight"])
            if self._duration_bins is not None:
                out["stays_weight"] = DenseArray(self._stays_weight.copy(),
                                                 self._dims["stays_weight"])
                out["stays_outside_weight"] = DenseArray(
                    self._stays_outside_weight.copy(), self._dims["stays_outside_weight"])
        return out

    def state_out(self) -> Dict[str, StateArray]:
        """Checkpoint state: open stays ``(particle, layer)``, optional
        packed visited bits ``(particle, region_byte)`` and optional
        per-particle table ``(particle, region)``."""
        self._require()
        out: Dict[str, StateArray] = {
            "open_region": StateArray(self._open_region.copy(), ("particle", "layer")),
            "open_entry_n": StateArray(self._open_entry_n.copy(), ("particle", "layer")),
            "open_source": StateArray(self._open_source.copy(), ("particle", "layer")),
        }
        if self._visited is not None:
            out["visited"] = StateArray(self._visited.copy(), ("particle", "region_byte"))
        if self._table is not None:
            for col, _, _ in TABLE_COLUMNS:
                out[col] = StateArray(self._table[col].copy(), ("particle", "region"))
        return out

    def write_open_state(self) -> Dict[str, StateArray]:
        """End-of-store tables: open stays ``(particle, layer)`` always, and
        the per-particle table ``(particle, region)`` with ``per_particle``."""
        self._require()
        out: Dict[str, StateArray] = {
            "open_region": StateArray(self._open_region.copy(), ("particle", "layer")),
            "open_entry_n": StateArray(self._open_entry_n.copy(), ("particle", "layer")),
            "open_source": StateArray(self._open_source.copy(), ("particle", "layer")),
        }
        if self._table is not None:
            for col, _, _ in TABLE_COLUMNS:
                out[col] = StateArray(self._table[col].copy(), ("particle", "region"))
        return out

    def coords(self) -> Dict[str, np.ndarray]:
        """Coordinates for ``region``, ``source``, ``cause``, optional
        ``duration``, and the ``by`` dims."""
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
            "cause": np.array(self._causes(), dtype=str),
        }
        if self._duration_bins is not None:
            de = inp.age_bins[self._duration_bins].edges_days
            out["duration_lo_days"], out["duration_hi_days"] = de[:-1].copy(), de[1:].copy()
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
            elif key == "group":
                out["group"] = _group_values(inp, self.name)
            elif key == "class":
                out["class"] = _class_values(inp, self.name)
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
