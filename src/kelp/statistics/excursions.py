"""Intervals on one side of a level, by duration and largest offset passed: ``field_excursions``.

A ``field_excursions`` item follows a static field on a lon-lat grid
(:class:`~kelp.statistics.fields.FieldInput`) across its configured levels,
like ``field_events``, and counts every **interval** -- the time a particle
spends on one side of a level -- in a dense histogram of its duration and of
the largest configured offset it passed, by how the interval began and ended.

**Intervals.**  For each particle, field entry ``e`` and level ``k`` the item
applies, inside step ``g``, the rules of the ``field_events`` streams and of
:func:`kelp.statistics.analysis.excursions` in this order:

1. **release** (``g`` the release step, pre-step ALIVE): with a finite value
   at the pre-step position an interval begins at ``(g, 0.0)``, begin kind
   ``start``;
2. **gap** (a crossing-eligible step from a finite to a non-finite value):
   the open interval ends at ``(g, 0.0)``, end ``gap``;
3. **crossings** of the step in travel order: a crossing of level ``k`` ends
   the open interval at ``(g, frac)``, end ``crossing``, and begins a new one
   there, begin kind ``crossing``; a crossing of ``level_k + s * D_j`` moving
   away from the level (``s = +1`` rising, ``s = -1`` falling, in step
   order) while an interval of level ``k`` is open raises its largest offset
   passed to ``j`` (1-based);
4. **beached / outside / expired** (pre-step ALIVE, post-step BEACHED,
   OUTSIDE or EXPIRED): the open interval ends at ``(g, 1.0)`` with that end;
5. otherwise **after_gap** (crossing-eligible, non-finite to finite) or
   **resuspended** (pre-step BEACHED, post-step ALIVE, finite value): an
   interval begins at ``(g, 1.0)``, begin kind ``start``.

The side of an interval is the side of the band of the last step end
(``above`` when ``F >= level``); the band is read and written in the order of
the rules, so an end of rule 4 reads the side of the open interval.

**Duration and bins.**  ``duration_s = elapsed(begin, end) * dt`` with the
end instant ``(g, frac)`` of a crossing or a gap and ``(g + 1, 0.0)`` for the
ends of rule 4 (an interval closed by the end state includes the closing
step); its bin is ``searchsorted(edges_s, duration_s, "right") - 1`` with
``edges_s = duration_edges_days * 86400``.  The offset bin is the largest
offset index passed (0: none).  An ended interval with a key outside its bins
adds to ``intervals_outside``.  Intervals still open when the store closes
are not counted; their number is the item's generation line.

**Binning keys.**  ``field``, ``level``, ``side`` of the interval,
``release_side`` (the side at the release position), ``label`` at the
begin, ``depth`` of the end position, ``window`` and ``age`` of the end
instant (an end of rule 4 at ``(g, 1.0)``), ``cohort``, ``class`` and
``group`` of the particle; then the fixed dims ``begin``, ``end``,
``duration`` and ``offset``.

**Kernel.**  One entry at a time: the particles that can begin or end an
interval in the step (a band change of an eligible particle, a release, an
end state, a resuspension) are selected, a first pass counts their ends, a
second pass applies the rules and writes the ends into buffers of exactly
that size, and the ends are binned.  A compiled path (Numba, ``P >=``
:data:`FAST_MIN_PARTICLES`) and a NumPy / Python path compute the same.

The module imports ``field_events``, ``fields``, ``lines``, ``base``,
``clock`` and ``config`` only -- never the sampler or ``kelp.tracking``.
"""
from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np

from . import clock as _clock
from .base import (Accumulator, DenseArray, ResolvedInputs, RunContext, StateArray, Statistic,
                   StepView, register_item, scatter_add)
from .clock import StatsClock, Windows, age_seconds
from .config import ItemSpec, check_label_per_entry
from .field_events import (_ALIVE, _BEACHED, _EXPIRED, _OUTSIDE, LevelSets, _class_values,
                           _crossing_eligible, _group_values, _n_classes, _n_cohorts,
                           _n_groups, _require_group, _require_hash_class, _require_weight_q,
                           _strides, band_of, build_level_sets, step_events)
from .fields import FieldInput
from .lines import segment_points
from .quantities import Quantity

try:
    from numba import njit, prange
    HAS_NUMBA = True
except ImportError:  # pragma: no cover
    HAS_NUMBA = False

    def njit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator

    prange = range

__all__ = [
    "BEGIN_KINDS", "END_CAUSES", "END_CAUSES_EXPIRY", "SIDES", "SIDE_CONVENTION",
    "FAST_MIN_PARTICLES", "FieldExcursions",
]

#: The ``begin`` coordinate: an interval begun at a level crossing or at a start
#: (release, after a gap, resuspension).
BEGIN_KINDS: Tuple[str, ...] = ("crossing", "start")
#: The ``end`` coordinate of a run without ``time.max_age_days``.
END_CAUSES: Tuple[str, ...] = ("crossing", "gap", "beached", "outside")
#: The ``end`` coordinate of an item with the flag ``expiry``.
END_CAUSES_EXPIRY: Tuple[str, ...] = END_CAUSES + ("expired",)
#: The ``side`` and ``release_side`` coordinates (0 = below, 1 = at or above).
SIDES: Tuple[str, ...] = ("below", "above")
#: The ``side_convention`` attribute.
SIDE_CONVENTION = "0 = below the level, 1 = at or above"
#: The smallest particle count of the compiled path (with Numba).
FAST_MIN_PARTICLES = 2048

#: Codes of the begin kinds and end causes (the coordinate order).
_BEGIN_CROSSING = 0
_BEGIN_START = 1
_END_CROSSING = 0
_END_GAP = 1
_END_BEACHED = 2
_END_OUTSIDE = 3
_END_EXPIRED = 4

#: Bytes of one end record of the kernel's buffers.
END_RECORD_BYTES = 52

_COORD_DIM: Dict[str, str] = {
    "field": "field",
    "level": "level",
    "level_value": "level",
    "side": "side",
    "release_side": "release_side",
    "begin": "begin",
    "end": "end",
    "duration_lo_days": "duration",
    "duration_hi_days": "duration",
    "offset_lo": "offset",
    "offset_hi": "offset",
    "depth_lo": "depth",
    "depth_hi": "depth",
    "label": "label",
    "label_name": "label",
    "window": "window",
    "window_start": "window",
    "window_end": "window",
    "age_lo_days": "age",
    "age_hi_days": "age",
    "group": "group",
    "class": "class",
}


# ---------------------------------------------------------------------------
# Kernels (one source: compiled with Numba, run as Python on the other path)
# ---------------------------------------------------------------------------

def _candidates_kernel(vals, f1row, eligible, need_f1, band_e, is_release, end_code,
                       is_resusp, b1_out, cand_out):  # pragma: no cover - compiled
    """``b1`` of every particle with a post value (``-1`` else) and the particles
    that can begin or end an interval of the entry in the step."""
    n = band_e.shape[0]
    nv = vals.shape[0]
    for i in prange(n):
        b1 = np.int16(-1)
        if need_f1[i]:
            x = f1row[i]
            if np.isfinite(x):
                lo = 0
                hi = nv
                while lo < hi:
                    mid = (lo + hi) >> 1
                    if vals[mid] <= x:
                        lo = mid + 1
                    else:
                        hi = mid
                b1 = np.int16(lo)
        b1_out[i] = b1
        cand_out[i] = (is_release[i] or end_code[i] != 0 or is_resusp[i]
                       or (eligible[i] and band_e[i] != b1))


def _count_ends_kernel(cand, e, is_rel, elig, b0, b1, endc, level_value, begin_kind,
                       counts):  # pragma: no cover - compiled
    """Pass 1: the number of intervals each candidate ends in the step."""
    n = cand.shape[0]
    n_k = level_value.shape[0]
    for c in prange(n):
        i = cand[c]
        a = np.int64(b0[c])
        b = np.int64(b1[c])
        gap = elig[c] and a >= 0 and b < 0
        cross = elig[c] and a >= 0 and b >= 0 and a != b
        lo = a if a < b else b
        hi = b if a < b else a
        cnt = np.int64(0)
        for k in range(n_k):
            if is_rel[c]:
                open0 = a >= 0
            else:
                open0 = begin_kind[i, e, k] >= 0
            if gap:
                if open0:
                    cnt += 1
                continue
            lv = np.int64(level_value[k])
            crossed = cross and lo <= lv and lv < hi
            if crossed and open0:
                cnt += 1
            if endc[c] != 0 and (open0 or crossed):
                cnt += 1
        counts[c] = cnt


def _excursion_step(cand, e, g, is_rel, elig, b0, b1, endc, resusp, ev_ptr, ev_value,
                    ev_frac, ev_rising, ev_label, lab0, lab1, labelled,
                    val_pair_ptr, pair_level, pair_sign, pair_offidx, level_value,
                    band, begin_g, begin_frac, begin_kind, max_pass, begin_label,
                    offsets, o_part, o_level, o_bkind, o_cause, o_side, o_bg, o_bf, o_ef,
                    o_mp, o_lab, o_ev):  # pragma: no cover - compiled
    """Pass 2: apply the five rules of one entry to the candidates, in phase
    order, and write each ended interval at the candidate's ``offsets``."""
    n = cand.shape[0]
    n_k = level_value.shape[0]
    for c in prange(n):
        i = cand[c]
        pos = offsets[c]
        a = b0[c]
        b = b1[c]
        # 1. release at (g, 0.0)
        if is_rel[c]:
            for k in range(n_k):
                if a >= 0:
                    begin_g[i, e, k] = g
                    begin_frac[i, e, k] = 0.0
                    begin_kind[i, e, k] = _BEGIN_START
                    max_pass[i, e, k] = 0
                    if labelled:
                        begin_label[i, e, k] = lab0[c]
                else:
                    begin_kind[i, e, k] = -1
            band[i, e] = a
        if elig[c] and a >= 0 and b < 0:
            # 2. gap at (g, 0.0)
            for k in range(n_k):
                if begin_kind[i, e, k] >= 0:
                    o_part[pos] = i
                    o_level[pos] = k
                    o_bkind[pos] = begin_kind[i, e, k]
                    o_cause[pos] = _END_GAP
                    o_side[pos] = 1 if band[i, e] > level_value[k] else 0
                    o_bg[pos] = begin_g[i, e, k]
                    o_bf[pos] = begin_frac[i, e, k]
                    o_ef[pos] = 0.0
                    o_mp[pos] = max_pass[i, e, k]
                    o_lab[pos] = begin_label[i, e, k] if labelled else -1
                    o_ev[pos] = -1
                    pos += 1
                    begin_kind[i, e, k] = -1
            band[i, e] = -1
        elif elig[c] and a >= 0 and b >= 0 and a != b:
            # 3. crossings in travel order; the band takes F1 after them
            for j in range(ev_ptr[c], ev_ptr[c + 1]):
                vi = ev_value[j]
                fr = ev_frac[j]
                rising = ev_rising[j]
                for p in range(val_pair_ptr[vi], val_pair_ptr[vi + 1]):
                    k = pair_level[p]
                    s = pair_sign[p]
                    if s == 0:
                        if begin_kind[i, e, k] >= 0:
                            o_part[pos] = i
                            o_level[pos] = k
                            o_bkind[pos] = begin_kind[i, e, k]
                            o_cause[pos] = _END_CROSSING
                            o_side[pos] = 0 if rising else 1
                            o_bg[pos] = begin_g[i, e, k]
                            o_bf[pos] = begin_frac[i, e, k]
                            o_ef[pos] = fr
                            o_mp[pos] = max_pass[i, e, k]
                            o_lab[pos] = begin_label[i, e, k] if labelled else -1
                            o_ev[pos] = j
                            pos += 1
                        begin_g[i, e, k] = g
                        begin_frac[i, e, k] = fr
                        begin_kind[i, e, k] = _BEGIN_CROSSING
                        max_pass[i, e, k] = 0
                        if labelled:
                            begin_label[i, e, k] = ev_label[j]
                    elif begin_kind[i, e, k] >= 0:
                        away = (s > 0 and rising) or (s < 0 and not rising)
                        if away and pair_offidx[p] > max_pass[i, e, k]:
                            max_pass[i, e, k] = pair_offidx[p]
            band[i, e] = b
        if endc[c] != 0:
            # 4. beached / outside / expired at (g, 1.0): read the band, then clear it
            cause = _END_BEACHED
            if endc[c] == 2:
                cause = _END_OUTSIDE
            elif endc[c] == 3:
                cause = _END_EXPIRED
            for k in range(n_k):
                if begin_kind[i, e, k] >= 0:
                    o_part[pos] = i
                    o_level[pos] = k
                    o_bkind[pos] = begin_kind[i, e, k]
                    o_cause[pos] = cause
                    o_side[pos] = 1 if band[i, e] > level_value[k] else 0
                    o_bg[pos] = begin_g[i, e, k]
                    o_bf[pos] = begin_frac[i, e, k]
                    o_ef[pos] = 1.0
                    o_mp[pos] = max_pass[i, e, k]
                    o_lab[pos] = begin_label[i, e, k] if labelled else -1
                    o_ev[pos] = -1
                    pos += 1
                    begin_kind[i, e, k] = -1
            band[i, e] = -1
        elif b >= 0 and ((elig[c] and a < 0) or resusp[c]):
            # 5. after_gap / resuspended at (g, 1.0)
            for k in range(n_k):
                begin_g[i, e, k] = g
                begin_frac[i, e, k] = 1.0
                begin_kind[i, e, k] = _BEGIN_START
                max_pass[i, e, k] = 0
                if labelled:
                    begin_label[i, e, k] = lab1[c]
            band[i, e] = b
        elif resusp[c]:
            band[i, e] = -1


if HAS_NUMBA:
    _candidates_jit = njit(parallel=True, cache=True)(_candidates_kernel)
    _count_ends_jit = njit(parallel=True, cache=True)(_count_ends_kernel)
    _excursion_step_jit = njit(parallel=True, cache=True)(_excursion_step)
else:  # pragma: no cover
    _candidates_jit = _candidates_kernel
    _count_ends_jit = _count_ends_kernel
    _excursion_step_jit = _excursion_step


class _EndBuffers:
    """The end records of one entry's step (:data:`END_RECORD_BYTES` each)."""

    __slots__ = ("part", "level", "bkind", "cause", "side", "bg", "bf", "ef", "mp", "lab", "ev")

    def __init__(self, n: int) -> None:
        self.part = np.empty(n, dtype=np.int64)
        self.level = np.empty(n, dtype=np.int16)
        self.bkind = np.empty(n, dtype=np.int8)
        self.cause = np.empty(n, dtype=np.int8)
        self.side = np.empty(n, dtype=np.int8)
        self.bg = np.empty(n, dtype=np.int64)
        self.bf = np.empty(n, dtype=np.float64)
        self.ef = np.empty(n, dtype=np.float64)
        self.mp = np.empty(n, dtype=np.int8)
        self.lab = np.empty(n, dtype=np.int32)
        self.ev = np.empty(n, dtype=np.int64)


def _alloc_end_buffers(n: int) -> _EndBuffers:
    """End-record buffers for ``n`` ends (the count of the first pass)."""
    return _EndBuffers(int(n))


# ---------------------------------------------------------------------------
# The item
# ---------------------------------------------------------------------------

@register_item("field_excursions")
class FieldExcursions(Statistic):
    """Intervals on one side of the levels of a static lon-lat field, by
    duration and largest offset passed, begin kind and end cause."""

    window_rule = "event"
    primary_array = "intervals"

    def __init__(self, spec: ItemSpec, inputs: ResolvedInputs) -> None:
        super().__init__(spec, inputs)
        opts = spec.options
        self._field_name: str = str(opts["field"])
        self._field: FieldInput = inputs.fields[self._field_name]
        self._levels: Tuple[float, ...] = tuple(float(x) for x in opts["levels"])
        self._offsets: Tuple[float, ...] = tuple(float(x) for x in opts["offsets"])
        self._edges_days: Tuple[float, ...] = tuple(float(x) for x in opts["duration_edges_days"])
        self._edges_s = np.array(self._edges_days, dtype=np.float64) * 86400.0
        self._label_per_entry: bool = bool(opts.get("label_per_entry", False))
        self._weighted: bool = bool(opts.get("weighted", False))
        self._labelled: bool = "label" in spec.by
        self.needs_release_positions = "release_side" in spec.by
        if self._labelled and not self._label_per_entry:
            n_layers = getattr(inputs.labels[spec.labels], "n_layers", None)
            if n_layers is not None and int(n_layers) > 1:
                raise ValueError(
                    f"statistics item {self.name!r}: field_excursions: label set "
                    f"{spec.labels} has {int(n_layers)} layers; set label_per_entry: true or "
                    "use a one-layer set")

        self._ls: LevelSets = build_level_sets(self._levels, self._offsets,
                                               path=f"statistics item {self.name!r}")
        n_vals = int(self._ls.values.size)
        v_counts = np.bincount(self._ls.pair_value.astype(np.int64), minlength=n_vals)
        self._val_pair_ptr = np.zeros(n_vals + 1, dtype=np.int64)
        np.cumsum(v_counts, out=self._val_pair_ptr[1:])
        off_index = {d: j + 1 for j, d in enumerate(self._offsets)}
        self._pair_offidx = np.array(
            [0 if int(s) == 0 else off_index[float(d)]
             for s, d in zip(self._ls.pair_sign, self._ls.pair_offset)], dtype=np.int8)
        self._pair_level = np.ascontiguousarray(self._ls.pair_level, dtype=np.int16)
        self._pair_sign = np.ascontiguousarray(self._ls.pair_sign, dtype=np.int8)
        self._level_value = np.ascontiguousarray(self._ls.level_value, dtype=np.int16)
        self._is_level_value = np.zeros(n_vals, dtype=bool)
        self._is_level_value[self._level_value.astype(np.int64)] = True

        self._ctx: Optional[RunContext] = None
        self._dims: Dict[str, Tuple[str, ...]] = {}
        self._stride: Dict[str, int] = {}
        self._arrays: Dict[str, np.ndarray] = {}
        self._band: Optional[np.ndarray] = None
        self._begin_g: Optional[np.ndarray] = None
        self._begin_frac: Optional[np.ndarray] = None
        self._begin_kind: Optional[np.ndarray] = None
        self._max_pass: Optional[np.ndarray] = None
        self._begin_label: Optional[np.ndarray] = None
        self._rel_side: Optional[np.ndarray] = None

    # -- contract metadata -------------------------------------------------

    def _end_causes(self) -> Tuple[str, ...]:
        """The ``end`` coordinate: :data:`END_CAUSES_EXPIRY` with the flag ``expiry``."""
        return END_CAUSES_EXPIRY if self.expiry else END_CAUSES

    def _n_entries(self) -> int:
        return int(self._field.n_entries)

    def state_bytes(self, n_particles: int) -> int:
        """``2 E + 18 E K`` (``+ 4 E K`` with ``label`` in ``by``) bytes per particle."""
        p = int(n_particles)
        e = self._n_entries()
        k = len(self._levels)
        per = 2 * e + 18 * e * k + (4 * e * k if self._labelled else 0)
        return per * p

    def scratch_bytes(self, n_particles: int) -> int:
        """``8 E P`` for the post-step field values, ``E K P`` for the release
        sides (with ``release_side`` in ``by``) and the bound of one entry's
        end buffers, :data:`END_RECORD_BYTES` ``x 2 K x P``."""
        p = int(n_particles)
        e = self._n_entries()
        k = len(self._levels)
        out = 8 * e * p + END_RECORD_BYTES * 2 * k * p
        if self.needs_release_positions:
            out += e * k * p
        return out

    def generation_line(self) -> Optional[str]:
        """The number of intervals open now (not counted until they end)."""
        if self._ctx is None or self._begin_kind is None:
            return None
        n_open = int(np.count_nonzero(self._begin_kind >= 0))
        return f"    {self.name}: open intervals {n_open}"

    def check_plan(self, clock: StatsClock, path: str) -> None:
        del clock
        if self._label_per_entry:
            lab = self.inputs.labels[self.spec.labels]
            check_label_per_entry(lab.n_layers, self._n_entries(), self.spec.labels,
                                  self._field_name, path)

    def shapes(self, *, windows: Mapping[str, Windows],
               cohort_table: Optional[Dict[str, np.ndarray]], three_d: bool,
               track_reason: bool) -> Dict[str, Tuple[Tuple[str, ...], Tuple[int, ...]]]:
        del three_d, track_reason
        sp, inp = self.spec, self.inputs
        dims: List[str] = []
        shape: List[int] = []
        for key in sp.by:
            if key == "field":
                dims.append("field")
                shape.append(self._n_entries())
            elif key == "level":
                dims.append("level")
                shape.append(len(self._levels))
            elif key in ("side", "release_side"):
                dims.append(key)
                shape.append(2)
            elif key == "label":
                dims.append("label")
                shape.append(int(inp.labels[sp.labels].n_labels))
            elif key == "depth":
                dims.append("depth")
                shape.append(int(inp.depth_bins[sp.depth_bins].n))
            elif key == "window":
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
        dims += ["begin", "end", "duration", "offset"]
        shape += [len(BEGIN_KINDS), len(self._end_causes()), len(self._edges_days) - 1,
                  len(self._offsets) + 1]
        out: Dict[str, Tuple[Tuple[str, ...], Tuple[int, ...]]] = {
            "intervals": (tuple(dims), tuple(shape)),
            "intervals_outside": ((), ()),
        }
        if self._weighted:
            out["intervals_weight"] = out["intervals"]
            out["intervals_outside_weight"] = out["intervals_outside"]
        return out

    def _multiplicities(self) -> Tuple[int, int]:
        """Ends one particle can add to one bin in one step, and to the outside count."""
        by = set(self.spec.by)
        e = self._n_entries()
        k = len(self._levels)
        mult = 2
        if "field" not in by:
            mult *= e
        if "level" not in by:
            mult *= k
        return mult, 2 * e * k

    def _build_accumulators(self, weight_term: int, sb: Optional[int]) -> List[Accumulator]:
        mult, omult = self._multiplicities()
        accs = [Accumulator("intervals", mult, 1, step_bound=sb),
                Accumulator("intervals_outside", omult, 1)]
        if self._weighted:
            wt = int(weight_term)
            accs.append(Accumulator("intervals_weight", mult, wt, step_bound=sb))
            accs.append(Accumulator("intervals_outside_weight", omult, wt))
        return accs

    def accumulators(self, weight_term: int = 1) -> List[Accumulator]:
        return self._build_accumulators(weight_term, None)

    def accumulators_for(self, weight_term: int, clock: StatsClock, scope_steps: int,
                         quantities: Mapping[str, Quantity]) -> List[Accumulator]:
        del scope_steps, quantities
        sp = self.spec
        bounds: List[int] = []
        if "window" in sp.by and sp.window is not None:
            bounds.append(_clock.window_step_bound(self.inputs.window_specs[sp.window], clock))
        if "age" in sp.by and sp.age_bins is not None:
            bounds.append(_clock.age_step_bound(self.inputs.age_bins[sp.age_bins], clock.dt))
        sb: Optional[int] = min(bounds) if bounds else None
        return self._build_accumulators(weight_term, sb)

    # -- lifecycle ---------------------------------------------------------

    def _state_specs(self) -> List[Tuple[str, str, type]]:
        """``(state key, attribute, dtype)`` of every state array."""
        out = [("band", "_band", np.int16), ("begin_g", "_begin_g", np.int64),
               ("begin_frac", "_begin_frac", np.float64),
               ("begin_kind", "_begin_kind", np.int8), ("max_pass", "_max_pass", np.int8)]
        if self._labelled:
            out.append(("begin_label", "_begin_label", np.int32))
        return out

    def start(self, ctx: RunContext, state_in: Optional[Dict[str, np.ndarray]]) -> None:
        if self._label_per_entry:
            lab = self.inputs.labels[self.spec.labels]
            check_label_per_entry(lab.n_layers, self._n_entries(), self.spec.labels,
                                  self._field_name, f"statistics item {self.name!r}")
        sh = self.shapes(windows=ctx.windows, cohort_table=ctx.cohort_table,
                         three_d=ctx.three_d, track_reason=ctx.track_reason)
        if "group" in self.spec.by:
            _require_group(self.name, ctx)
        if "class" in self.spec.by:
            _require_hash_class(self.name, ctx)
        if self._weighted:
            _require_weight_q(self.name, ctx)
        self._ctx = ctx
        self._dims = {name: dims for name, (dims, _shape) in sh.items()}
        self._stride = dict(zip(sh["intervals"][0], _strides(sh["intervals"][1])))
        self._arrays = {name: np.zeros(shape, dtype=np.int64)
                        for name, (_dims, shape) in sh.items()}
        n_p = int(ctx.n_particles)
        e = self._n_entries()
        k = len(self._levels)
        self._band = np.full((n_p, e), -1, dtype=np.int16)
        self._begin_g = np.zeros((n_p, e, k), dtype=np.int64)
        self._begin_frac = np.zeros((n_p, e, k), dtype=np.float64)
        self._begin_kind = np.full((n_p, e, k), -1, dtype=np.int8)
        self._max_pass = np.zeros((n_p, e, k), dtype=np.int8)
        self._begin_label = (np.full((n_p, e, k), -1, dtype=np.int32) if self._labelled
                             else np.full((1, 1, 1), -1, dtype=np.int32))
        self._rel_side = self._release_sides(ctx) if self.needs_release_positions else None
        if state_in is not None:
            self._load_state_in(n_p, state_in)

    def _release_sides(self, ctx: RunContext) -> np.ndarray:
        """int8 ``(P, E, K)``: the side of each level at the release position
        (-1 where the value there is not finite)."""
        n_p = int(ctx.n_particles)
        if (ctx.release_lon is None or ctx.release_lat is None
                or np.shape(ctx.release_lon) != (n_p,) or np.shape(ctx.release_lat) != (n_p,)):
            raise ValueError(
                f"statistics item {self.name!r}: by: release_side needs the release positions "
                f"of the call's {n_p} particles (RunContext.release_lon/release_lat)")
        e_n = self._n_entries()
        out = np.empty((n_p, e_n, len(self._levels)), dtype=np.int8)
        lv = self._level_value.astype(np.int16)
        for e in range(e_n):
            b = band_of(self._ls.values, self._field.at(e, ctx.release_lon, ctx.release_lat))
            side = (b[:, None] > lv[None, :]).astype(np.int8)
            out[:, e, :] = np.where(b[:, None] < 0, np.int8(-1), side)
        return out

    def _load_state_in(self, n_p: int, state_in: Dict[str, np.ndarray]) -> None:
        e = self._n_entries()
        k = len(self._levels)
        specs = self._state_specs()
        keys = [key for key, _attr, _dt in specs]
        for key, attr, dt in specs:
            if key not in state_in:
                raise ValueError(
                    f"statistics item {self.name!r}: the restart state has no {key!r}; "
                    f"valid: {', '.join(keys)}")
            a = np.asarray(state_in[key])
            want = (n_p, e) if key == "band" else (n_p, e, k)
            if a.shape != want:
                what = "(particles, entries)" if key == "band" else "(particles, entries, levels)"
                raise ValueError(
                    f"statistics item {self.name!r}: the restart state's {key!r} has the shape "
                    f"{a.shape}; valid: {want} {what}")
            setattr(self, attr, np.array(a, dtype=dt, order="C"))

    def _require(self) -> RunContext:
        if self._ctx is None:
            raise RuntimeError(f"statistics item {self.name!r}: start() was not called")
        return self._ctx

    # -- step update -------------------------------------------------------

    def update(self, view: StepView) -> None:
        ctx = self._require()
        g = int(view.g)
        n_p = int(ctx.n_particles)
        s0, s1 = view.status0, view.status1
        is_release = (g == ctx.release_step) & (s0 == _ALIVE)
        eligible = _crossing_eligible(view)
        is_resusp = (s0 == _BEACHED) & (s1 == _ALIVE)
        end_code = np.zeros(n_p, dtype=np.int8)
        pre_alive = s0 == _ALIVE
        end_code[pre_alive & (s1 == _BEACHED)] = 1
        end_code[pre_alive & (s1 == _OUTSIDE)] = 2
        if self.expiry:
            end_code[pre_alive & (s1 == _EXPIRED)] = 3
        need_f1 = eligible | is_resusp
        has_f1 = bool(need_f1.any())
        if not (has_f1 or is_release.any() or end_code.any()):
            return
        fast = HAS_NUMBA and n_p >= FAST_MIN_PARTICLES
        f1_all = view.field_end_all(self._field, need_f1) if has_f1 else None
        nan_row = None if has_f1 else np.full(n_p, np.nan, dtype=np.float64)
        for e in range(self._n_entries()):
            f1row = f1_all[e] if has_f1 else nan_row
            self._update_entry(view, e, g, fast, f1row, eligible, need_f1, is_release,
                               end_code, is_resusp)

    def _update_entry(self, view: StepView, e: int, g: int, fast: bool, f1row: np.ndarray,
                      eligible: np.ndarray, need_f1: np.ndarray, is_release: np.ndarray,
                      end_code: np.ndarray, is_resusp: np.ndarray) -> None:
        vals = self._ls.values
        n_p = int(eligible.shape[0])
        band_e = np.ascontiguousarray(self._band[:, e])
        if fast:
            b1_all = np.empty(n_p, dtype=np.int16)
            cand_m = np.empty(n_p, dtype=np.bool_)
            _candidates_jit(vals, np.ascontiguousarray(f1row), eligible, need_f1, band_e,
                            is_release, end_code, is_resusp, b1_all, cand_m)
        else:
            b1_all = np.full(n_p, -1, dtype=np.int16)
            if need_f1.any():
                b1_all[need_f1] = band_of(vals, f1row[need_f1])
            cand_m = (is_release | (end_code != 0) | is_resusp
                      | (eligible & (band_e != b1_all)))
        cand = np.flatnonzero(cand_m).astype(np.int64)
        n = int(cand.size)
        if n == 0:
            return
        c_rel = is_release[cand]
        c_elig = eligible[cand]
        c_b1 = b1_all[cand]
        c_endc = end_code[cand]
        c_resusp = is_resusp[cand]
        # the pre-step band: band of F0 where F0 is evaluated (a release, or an
        # eligible particle whose band changed), else the band of the last step end
        c_b0 = band_e[cand].copy()
        need_f0 = c_rel | (c_elig & (c_b0 != c_b1))
        c_f0 = np.full(n, np.nan, dtype=np.float64)
        if need_f0.any():
            sel = cand[need_f0]
            c_f0[need_f0] = self._field.at(e, view.lon0[sel], view.lat0[sel])
            c_b0[need_f0] = band_of(vals, c_f0[need_f0])
        c_f1 = np.where(c_b1 >= 0, f1row[cand], np.nan)
        cross = c_elig & (c_b0 >= 0) & (c_b1 >= 0) & (c_b0 != c_b1)
        ev = step_events(vals, c_f0, c_f1, cross, b0=c_b0, b1=c_b1)
        counts_ev = np.bincount(ev.particle, minlength=n) if ev.particle.size else np.zeros(n, np.int64)
        ev_ptr = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(counts_ev, out=ev_ptr[1:])

        labelled = self._labelled
        need_pos = labelled or "depth" in self.spec.by
        ev_lab = np.full(int(ev.particle.size), -1, dtype=np.int32)
        ev_z = np.full(int(ev.particle.size), np.nan, dtype=np.float64)
        lab0 = np.full(n, -1, dtype=np.int32)
        lab1 = np.full(n, -1, dtype=np.int32)
        if need_pos and ev.particle.size:
            lvl = np.flatnonzero(self._is_level_value[ev.value.astype(np.int64)])
            if lvl.size:
                plon, plat, pz = segment_points(
                    view.lon0, view.lat0, view.z0, view.lon1, view.lat1, view.z1,
                    cand[ev.particle[lvl]], ev.frac[lvl])
                ev_z[lvl] = pz
                if labelled:
                    ev_lab[lvl] = self._labels_at(e, plon, plat)
        if labelled:
            m0 = c_rel & (c_b0 >= 0)
            if m0.any():
                sel = cand[m0]
                lab0[m0] = self._labels_at(e, view.lon0[sel], view.lat0[sel])
            m1 = (c_endc == 0) & (c_b1 >= 0) & ((c_elig & (c_b0 < 0)) | c_resusp)
            if m1.any():
                sel = cand[m1]
                lab1[m1] = self._labels_at(e, view.lon1[sel], view.lat1[sel])

        count_fn = _count_ends_jit if fast else _count_ends_kernel
        step_fn = _excursion_step_jit if fast else _excursion_step
        counts = np.empty(n, dtype=np.int64)
        count_fn(cand, e, c_rel, c_elig, c_b0, c_b1, c_endc, self._level_value,
                 self._begin_kind, counts)
        offsets = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(counts, out=offsets[1:])
        n_end = int(offsets[-1])
        buf = _alloc_end_buffers(n_end)
        step_fn(cand, e, g, c_rel, c_elig, c_b0, c_b1, c_endc, c_resusp, ev_ptr,
                ev.value, ev.frac, ev.rising, ev_lab, lab0, lab1, labelled,
                self._val_pair_ptr, self._pair_level, self._pair_sign, self._pair_offidx,
                self._level_value, self._band, self._begin_g, self._begin_frac,
                self._begin_kind, self._max_pass, self._begin_label, offsets,
                buf.part, buf.level, buf.bkind, buf.cause, buf.side, buf.bg, buf.bf, buf.ef,
                buf.mp, buf.lab, buf.ev)
        if n_end:
            self._bin_ends(view, e, g, buf, ev_z)

    def _labels_at(self, e: int, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
        """int32 labels of the item's layer for entry ``e`` at positions."""
        lab_def = self.inputs.labels[self.spec.labels]
        cell = self.inputs.grids[lab_def.grid].cell_of(lon, lat)
        layer = e if self._label_per_entry else 0
        return np.asarray(lab_def.at(cell)[layer], dtype=np.int32)

    def _bin_ends(self, view: StepView, e: int, g: int, buf: _EndBuffers,
                  ev_z: np.ndarray) -> None:
        ctx, sp, inp = self._ctx, self.spec, self.inputs
        part = buf.part
        n = int(part.size)
        cause = buf.cause.astype(np.int64)
        closed = cause >= _END_BEACHED
        # the end instant: (g, frac) of a crossing or a gap, (g + 1, 0.0) for an end state
        eg = np.where(closed, np.int64(g + 1), np.int64(g))
        ef_eval = np.where(closed, 0.0, buf.ef)
        duration_s = ((eg - buf.bg).astype(np.float64) + (ef_eval - buf.bf)) * float(ctx.clock.dt)
        n_dur = len(self._edges_days) - 1
        jd = np.searchsorted(self._edges_s, duration_s, side="right").astype(np.int64) - 1
        bad = (jd < 0) | (jd >= n_dur)
        st = self._stride
        flat = np.zeros(n, dtype=np.int64)
        gfull = np.full(n, g, dtype=np.int64)
        for key in sp.by:
            if key == "field":
                idx = np.full(n, e, dtype=np.int64)
            elif key == "level":
                idx = buf.level.astype(np.int64)
            elif key == "side":
                idx = buf.side.astype(np.int64)
            elif key == "release_side":
                idx = self._rel_side[part, e, buf.level.astype(np.int64)].astype(np.int64)
            elif key == "label":
                idx = buf.lab.astype(np.int64)
            elif key == "depth":
                z_end = np.where(cause == _END_GAP, view.z0[part], view.z1[part])
                at_cross = cause == _END_CROSSING
                if at_cross.any():
                    z_end[at_cross] = ev_z[buf.ev[at_cross]]
                idx = inp.depth_bins[sp.depth_bins].index(z_end).astype(np.int64, copy=False)
            elif key == "window":
                idx = ctx.windows[sp.window].index(
                    ctx.clock.time(gfull, buf.ef)).astype(np.int64, copy=False)
            elif key == "age":
                idx = inp.age_bins[sp.age_bins].index(
                    age_seconds(gfull, buf.ef, ctx.release_step[part], ctx.clock.dt)
                ).astype(np.int64, copy=False)
            elif key == "cohort":
                idx = ctx.cohort[part].astype(np.int64, copy=False)
            elif key == "group":
                idx = ctx.group[part].astype(np.int64, copy=False)
            elif key == "class":
                idx = ctx.hash_class[part].astype(np.int64, copy=False)
            else:  # pragma: no cover
                raise ValueError(f"statistics item {self.name!r}: unexpected by key {key!r}")
            flat += idx * st[key]
            bad |= idx < 0
        flat += buf.bkind.astype(np.int64) * st["begin"]
        flat += cause * st["end"]
        flat += jd * st["duration"]
        flat += buf.mp.astype(np.int64) * st["offset"]
        cidx = np.where(bad, -1, flat)
        oidx = np.where(bad, 0, -1).astype(np.int64)
        scatter_add(self._arrays["intervals"], cidx)
        scatter_add(self._arrays["intervals_outside"], oidx)
        if self._weighted:
            q = ctx.weight_q[part]
            scatter_add(self._arrays["intervals_weight"], cidx, q)
            scatter_add(self._arrays["intervals_outside_weight"], oidx, q)

    # -- snapshots, state, coords, attrs -----------------------------------

    def state_out(self) -> Dict[str, StateArray]:
        self._require()
        out: Dict[str, StateArray] = {}
        for key, attr, _dt in self._state_specs():
            dims = ("particle", "entry") if key == "band" else ("particle", "entry", "level")
            out[key] = StateArray(getattr(self, attr).copy(), dims)
        return out

    def commit(self) -> Dict[str, DenseArray]:
        self._require()
        return {name: DenseArray(arr.copy(), self._dims[name])
                for name, arr in self._arrays.items()}

    def coords(self) -> Dict[str, np.ndarray]:
        ctx = self._require()
        offs = np.array(self._offsets, dtype=np.float64)
        edges = np.array(self._edges_days, dtype=np.float64)
        out: Dict[str, np.ndarray] = {
            "field": np.arange(self._n_entries(), dtype=np.int16),
            "level": np.array(self._levels, dtype=np.float64),
            "level_value": self._ls.level_value.copy(),
            "begin": np.array(BEGIN_KINDS, dtype=str),
            "end": np.array(self._end_causes(), dtype=str),
            "duration_lo_days": edges[:-1].copy(),
            "duration_hi_days": edges[1:].copy(),
            "offset_lo": np.concatenate([[0.0], offs]),
            "offset_hi": np.concatenate([offs, [np.inf]]),
        }
        sp, inp = self.spec, self.inputs
        for key in sp.by:
            if key in ("side", "release_side"):
                out[key] = np.array(SIDES, dtype=str)
            elif key == "depth":
                d = inp.depth_bins[sp.depth_bins].edges
                out["depth_lo"], out["depth_hi"] = d[:-1].copy(), d[1:].copy()
            elif key == "label":
                lab = inp.labels[sp.labels]
                out["label"] = np.arange(lab.n_labels, dtype=np.int32)
                if lab.names is not None:
                    out["label_name"] = np.array(lab.names, dtype=str)
            elif key == "window":
                w = ctx.windows[sp.window]
                out["window"] = w.keys.copy()
                out["window_start"] = w.start.copy()
                out["window_end"] = w.end.copy()
            elif key == "cohort":
                for col, v in ctx.cohort_table.items():
                    out[col] = np.asarray(v).copy()
            elif key == "age":
                a = inp.age_bins[sp.age_bins].edges_days
                out["age_lo_days"], out["age_hi_days"] = a[:-1].copy(), a[1:].copy()
            elif key == "group":
                out["group"] = _group_values(inp, self.name)
            elif key == "class":
                out["class"] = _class_values(inp, self.name)
        return out

    def coord_dims(self) -> Dict[str, str]:
        ctx = self._require()
        cohort_cols = set(ctx.cohort_table or ()) if "cohort" in self.spec.by else set()
        return {name: ("cohort" if name in cohort_cols else _COORD_DIM[name])
                for name in self.coords()}

    def attrs(self) -> Dict[str, object]:
        self._require()
        return {
            "measure": "intervals by duration and largest offset passed",
            "offsets": list(self._offsets),
            "duration_edges_days": list(self._edges_days),
            "side_convention": SIDE_CONVENTION,
        }
