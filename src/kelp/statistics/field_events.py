"""Level-set crossings, starts and ends, and exploratory row streams of ``field_events``.

A ``field_events`` item follows a static field on a lon-lat grid
(:class:`~kelp.statistics.fields.FieldInput`) across one or more configured
levels and optional offsets.

**Level sets and bands.**  The distinct threshold values ``c_0 < ... < c_{V-1}``
are formed in exact decimal arithmetic from the configured ``levels`` and
positive ``offsets`` (``float(Decimal(repr(level)) + s * Decimal(repr(D)))``,
keeping every level's own float) so evenly spaced contours share thresholds
(:func:`build_level_sets`).  The band of a finite field value ``F`` is
``searchsorted(values, F, side="right")`` (``-1`` for NaN or non-finite), so
``F == c`` lies on the upper side of ``c`` (:func:`band_of`).

**Crossings of a step.**  For particles with finite ``F0`` and ``F1`` in
different bands, :func:`step_events` emits the crossed values in travel order:
``b0 ... b1 - 1`` ascending when rising, ``b0 - 1 ... b1`` descending when
falling, with ``frac = (c - F0) / (F1 - F0)`` (no negative zero) and the
``rising`` flag.  Physical ``direction`` is 0 when the field rises in physical
time (flipped in a backward run).

**Exploratory stream.**  With ``stream`` enabled, :class:`FieldEvents` writes
two named row streams for the hash-sampled particles
(:func:`~kelp.statistics.hashing.hash_sampled`):

- ``values`` (subkey ``("field",)``): one row per crossing of a distinct value;
  ``ordinal`` ranks a particle's value rows of the step by ``(field, travel
  order)``;
- ``status`` (subkey ``("field",)``): starts and ends of the particle's record
  (``release`` and ``gap`` at ``(g, 0.0)``; ``after_gap``, ``resuspended``,
  ``beached`` and ``outside`` at ``(g, 1.0)``); ``ordinal`` ranks a particle's
  status rows of the step by ``(field, frac, kind)``.

The module imports ``fields``, ``hashing``, ``lines`` and ``base`` (plus
``config`` and ``core.particles``) only — never the sampler or
``kelp.tracking``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal
from typing import Dict, FrozenSet, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np
from numpy.typing import ArrayLike

from ..core.particles import ParticleStatus
from .base import (Accumulator, DenseArray, ResolvedInputs, RunContext, Statistic, StepView,
                   StreamSpec, register_item)
from .clock import StatsClock, Windows
from .config import ItemSpec, check_label_per_entry
from .fields import FieldInput
from .hashing import PURPOSE_STREAM, hash_sampled
from .lines import segment_points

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

__all__ = ["MAX_LEVEL_SET_VALUES", "STATUS_RELEASE", "STATUS_GAP", "STATUS_AFTER_GAP",
           "STATUS_RESUSPENDED", "STATUS_BEACHED", "STATUS_OUTSIDE", "STATUS_KINDS",
           "FIELD_DIRECTION_CONVENTION", "VALUE_COLUMNS", "STATUS_COLUMNS",
           "LevelSets", "StepCrossings", "build_level_sets", "band_of", "step_events",
           "FieldEvents"]

#: Largest number of distinct level-set values (int16 index).
MAX_LEVEL_SET_VALUES = 32766

_ALIVE = int(ParticleStatus.ALIVE)
_BEACHED = int(ParticleStatus.BEACHED)
_OUTSIDE = int(ParticleStatus.OUTSIDE)

#: Status row kind codes (0..5), in canonical kind order.
STATUS_RELEASE = 0
STATUS_GAP = 1
STATUS_AFTER_GAP = 2
STATUS_RESUSPENDED = 3
STATUS_BEACHED = 4
STATUS_OUTSIDE = 5
STATUS_KINDS: Tuple[str, ...] = (
    "release", "gap", "after_gap", "resuspended", "beached", "outside",
)

#: Direction attribute on ``field_events`` items.
FIELD_DIRECTION_CONVENTION = (
    "0 = field rises in physical time (from below c to at-or-above c), "
    "1 = field falls in physical time"
)

#: Fixed columns of the ``values`` stream (before any ``prop_*`` columns).
VALUE_COLUMNS: Tuple[Tuple[str, type], ...] = (
    ("particle", np.int64), ("field", np.int16), ("value", np.int16), ("g", np.int64),
    ("frac", np.float64), ("ordinal", np.int32), ("direction", np.int8),
    ("lon", np.float64), ("lat", np.float64), ("z", np.float64),
)

#: Fixed columns of the ``status`` stream (before any ``prop_*`` columns).
STATUS_COLUMNS: Tuple[Tuple[str, type], ...] = (
    ("particle", np.int64), ("field", np.int16), ("g", np.int64), ("frac", np.float64),
    ("ordinal", np.int32), ("kind", np.int8), ("reason", np.int8), ("value", np.float64),
    ("lon", np.float64), ("lat", np.float64), ("z", np.float64),
)

_COORD_DIM: Dict[str, str] = {
    "value": "value",
    "level": "level",
    "level_value": "level",
    "field": "field",
    "pair_value": "pair",
    "pair_level": "pair",
    "pair_sign": "pair",
    "pair_offset": "pair",
}

_VEL_UNITS = {"u": "m s-1", "v": "m s-1", "w": "m s-1"}


def _readonly(a: np.ndarray) -> np.ndarray:
    a.flags.writeable = False
    return a


# ---------------------------------------------------------------------------
# Level sets and bands
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LevelSets:
    """Sorted distinct level-set values and their mapping to ``(level, sign, offset)``.

    Attributes
    ----------
    values : ndarray of float64, shape (V,)
        Sorted distinct threshold values.
    pair_value : ndarray of int16, shape (N,)
        Value index of each pair.
    pair_level : ndarray of int16, shape (N,)
        Level index of each pair.
    pair_sign : ndarray of int8, shape (N,)
        ``-1``, ``0`` (the level itself) or ``+1``.
    pair_offset : ndarray of float64, shape (N,)
        Unsigned offset ``D`` (``0.0`` for the level itself).
    level_value : ndarray of int16, shape (K,)
        Index in :attr:`values` of each configured level.
    """
    values: np.ndarray
    pair_value: np.ndarray
    pair_level: np.ndarray
    pair_sign: np.ndarray
    pair_offset: np.ndarray
    level_value: np.ndarray


def build_level_sets(levels: Sequence[float], offsets: Sequence[float]) -> LevelSets:
    """Build the sorted distinct level-set values and pair table in exact decimal arithmetic.

    Each threshold is ``float(Decimal(repr(level)) + s * Decimal(repr(D)))``
    for ``s in (-1, +1)`` and each distinct offset ``D > 0``, plus each level
    itself (``s = 0``, ``D = 0.0``).  Every level keeps its own float.

    Parameters
    ----------
    levels : sequence of float
        1 or more strictly increasing finite levels.
    offsets : sequence of float
        Finite non-negative offsets; distinct offsets ``> 0`` generate
        ``level +- D`` thresholds (``0.0`` is ignored).

    Returns
    -------
    LevelSets

    Raises
    ------
    ValueError
        Invalid levels or offsets, or more than :data:`MAX_LEVEL_SET_VALUES`
        (32766) distinct values.
    """
    lv_list = [float(x) for x in levels]
    if not lv_list or not all(math.isfinite(x) for x in lv_list):
        raise ValueError("build_level_sets: levels must be a non-empty sequence of finite numbers")
    if any(lv_list[k] >= lv_list[k + 1] for k in range(len(lv_list) - 1)):
        raise ValueError("build_level_sets: levels must be strictly increasing")
    pos_offsets: List[float] = []
    seen_off = set()
    for d in offsets:
        df = float(d)
        if not math.isfinite(df) or df < 0.0:
            raise ValueError(f"build_level_sets: offsets must be finite numbers >= 0, got {d!r}")
        if df > 0.0 and df not in seen_off:
            seen_off.add(df)
            pos_offsets.append(df)
    pos_offsets.sort()
    dec_offsets = [(d, Decimal(repr(d))) for d in pos_offsets]

    # Collect (value_float, level_idx, sign, unsigned_offset)
    raw_pairs: List[Tuple[float, int, int, float]] = []
    distinct_vals = set()
    for k, lv in enumerate(lv_list):
        dlv = Decimal(repr(lv))
        distinct_vals.add(lv)
        raw_pairs.append((lv, k, 0, 0.0))
        for d, dd in dec_offsets:
            vm = float(dlv - dd)
            vp = float(dlv + dd)
            distinct_vals.add(vm)
            distinct_vals.add(vp)
            raw_pairs.append((vm, k, -1, d))
            raw_pairs.append((vp, k, 1, d))

    sorted_vals = sorted(distinct_vals)
    if len(sorted_vals) > MAX_LEVEL_SET_VALUES:
        raise ValueError(
            f"field_events: {len(sorted_vals)} distinct level-set values exceed the int16 limit "
            f"of {MAX_LEVEL_SET_VALUES}; valid: fewer levels or offsets")

    val_to_idx = {v: i for i, v in enumerate(sorted_vals)}
    level_value = np.array([val_to_idx[lv] for lv in lv_list], dtype=np.int16)

    # Sort pairs by (value_idx, level_idx, sign, offset)
    indexed = sorted((val_to_idx[v], k, s, d) for v, k, s, d in raw_pairs)
    n_pairs = len(indexed)
    pair_value = np.empty(n_pairs, dtype=np.int16)
    pair_level = np.empty(n_pairs, dtype=np.int16)
    pair_sign = np.empty(n_pairs, dtype=np.int8)
    pair_offset = np.empty(n_pairs, dtype=np.float64)
    for idx_p, (vi, k, s, d) in enumerate(indexed):
        pair_value[idx_p] = vi
        pair_level[idx_p] = k
        pair_sign[idx_p] = s
        pair_offset[idx_p] = d

    return LevelSets(
        values=_readonly(np.array(sorted_vals, dtype=np.float64)),
        pair_value=_readonly(pair_value),
        pair_level=_readonly(pair_level),
        pair_sign=_readonly(pair_sign),
        pair_offset=_readonly(pair_offset),
        level_value=_readonly(level_value),
    )


def band_of(values: ArrayLike, F: ArrayLike) -> np.ndarray:
    """Band index of each field value ``F`` among sorted ``values``.

    The band is ``searchsorted(values, F, side="right")`` in ``[0, V]`` for
    every finite ``F`` (so ``F == c`` counts as at-or-above ``c``), and ``-1``
    for NaN or non-finite values.

    Parameters
    ----------
    values : array_like of float, shape (V,)
        Sorted distinct threshold values.
    F : array_like of float, shape (P,)
        Field values.

    Returns
    -------
    ndarray of int16, shape (P,)
    """
    vals = np.ascontiguousarray(values, dtype=np.float64).reshape(-1)
    arr = np.asarray(F, dtype=np.float64).reshape(-1)
    fin = np.isfinite(arr)
    out = np.full(arr.shape[0], -1, dtype=np.int16)
    if fin.any():
        out[fin] = np.searchsorted(vals, arr[fin], side="right").astype(np.int16)
    return out


# ---------------------------------------------------------------------------
# Crossings of one step
# ---------------------------------------------------------------------------

class StepCrossings(NamedTuple):
    """Level-set crossings of one step in ``(particle, travel order)``."""
    particle: np.ndarray      # int64 (M,), local index
    value: np.ndarray         # int16 (M,), index into values
    frac: np.ndarray          # float64 (M,), in [0, 1]
    rising: np.ndarray        # bool (M,), True when field rises in step order
    ordinal: np.ndarray       # int32 (M,), rank within particle (0..count-1)


@njit(parallel=True, cache=True)
def _fill_step_events(values, f0, f1, b0, b1, offsets,
                      o_particle, o_value, o_frac, o_rising, o_ordinal):  # pragma: no cover
    n = f0.shape[0]
    for i in prange(n):
        base = offsets[i]
        c = offsets[i + 1] - base
        if c == 0:
            continue
        a = f0[i]
        b = f1[i]
        denom = b - a
        j0 = int(b0[i])
        j1 = int(b1[i])
        if j1 > j0:
            for r in range(c):
                vi = j0 + r
                frac = (values[vi] - a) / denom
                if frac == 0.0:
                    frac = 0.0
                elif frac < 0.0:
                    frac = 0.0
                elif frac > 1.0:
                    frac = 1.0
                o_particle[base + r] = i
                o_value[base + r] = vi
                o_frac[base + r] = frac
                o_rising[base + r] = True
                o_ordinal[base + r] = r
        else:
            for r in range(c):
                vi = j0 - 1 - r
                frac = (values[vi] - a) / denom
                if frac == 0.0:
                    frac = 0.0
                elif frac < 0.0:
                    frac = 0.0
                elif frac > 1.0:
                    frac = 1.0
                o_particle[base + r] = i
                o_value[base + r] = vi
                o_frac[base + r] = frac
                o_rising[base + r] = False
                o_ordinal[base + r] = r


def step_events(values: ArrayLike, f0: ArrayLike, f1: ArrayLike,
                eligible: Optional[ArrayLike] = None, *,
                b0: Optional[np.ndarray] = None,
                b1: Optional[np.ndarray] = None) -> StepCrossings:
    """Crossings of ``values`` between ``f0`` and ``f1`` in travel order.

    For each eligible particle whose two values are finite with different
    bands, emits value indices ``b0 ... b1 - 1`` ascending when rising and
    ``b0 - 1 ... b1`` descending when falling, with
    ``frac = (c - f0) / (f1 - f0)`` (no negative zero) and ``rising = b1 > b0``.

    Parameters
    ----------
    values : array_like of float, shape (V,)
        Sorted distinct threshold values.
    f0, f1 : array_like of float, shape (P,)
        Field values at the start and end of the step.
    eligible : array_like of bool, shape (P,), optional
        Particles eligible for crossings (default: all).
    b0, b1 : ndarray of int16, optional
        Pre-computed bands of ``f0`` and ``f1`` (:func:`band_of`).

    Returns
    -------
    StepCrossings
    """
    vals = np.ascontiguousarray(values, dtype=np.float64).reshape(-1)
    a0 = np.ascontiguousarray(f0, dtype=np.float64).reshape(-1)
    a1 = np.ascontiguousarray(f1, dtype=np.float64).reshape(-1)
    n = int(a0.shape[0])
    if a1.shape != (n,):
        raise ValueError(f"step_events: f0 has shape {a0.shape}, f1 {a1.shape}; "
                         "valid: 1-D arrays of one length")
    bb0 = band_of(vals, a0) if b0 is None else np.ascontiguousarray(b0, dtype=np.int16).reshape(-1)
    bb1 = band_of(vals, a1) if b1 is None else np.ascontiguousarray(b1, dtype=np.int16).reshape(-1)
    ok = (bb0 >= 0) & (bb1 >= 0) & (bb0 != bb1)
    if eligible is not None:
        elig = np.asarray(eligible, dtype=np.bool_).reshape(-1)
        if elig.shape != (n,):
            raise ValueError(f"step_events: eligible has shape {elig.shape}, expected {(n,)}")
        ok &= elig
    counts = np.where(ok, np.abs(bb1.astype(np.int64) - bb0.astype(np.int64)), 0)
    offsets = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    total = int(offsets[-1])
    out = StepCrossings(
        particle=np.empty(total, dtype=np.int64),
        value=np.empty(total, dtype=np.int16),
        frac=np.empty(total, dtype=np.float64),
        rising=np.empty(total, dtype=np.bool_),
        ordinal=np.empty(total, dtype=np.int32),
    )
    if total:
        _fill_step_events(vals, a0, a1, bb0, bb1, offsets,
                          out.particle, out.value, out.frac, out.rising, out.ordinal)
    return out


# ---------------------------------------------------------------------------
# Helpers for FieldEvents
# ---------------------------------------------------------------------------

def _crossing_eligible(view: StepView) -> np.ndarray:
    """bool ``(P,)``: pre-step ALIVE, post-hook ALIVE or BEACHED, and moved."""
    s1 = view.status1
    ok = (view.status0 == _ALIVE) & ((s1 == _ALIVE) | (s1 == _BEACHED))
    if ok.any():
        ok &= view.moved
    return ok


def _rank_within_particle(particle: np.ndarray) -> np.ndarray:
    """int32 rank of each entry among the entries of its particle (``particle`` grouped)."""
    n = int(particle.size)
    if n == 0:
        return np.empty(0, dtype=np.int32)
    idx = np.arange(n, dtype=np.int64)
    head = np.ones(n, dtype=bool)
    head[1:] = particle[1:] != particle[:-1]
    return (idx - np.maximum.accumulate(np.where(head, idx, 0))).astype(np.int32)


def _event_property(x0: np.ndarray, x1: np.ndarray, frac: np.ndarray) -> np.ndarray:
    """Interpolate a row property at ``(g, frac)``: exact ends at 0 and 1."""
    x0 = np.asarray(x0, dtype=np.float64)
    x1 = np.asarray(x1, dtype=np.float64)
    frac = np.asarray(frac, dtype=np.float64)
    out = np.empty_like(frac, dtype=np.float64)
    at0 = frac == 0.0
    at1 = frac == 1.0
    mid = ~(at0 | at1)
    out[at0] = x0[at0]
    out[at1] = x1[at1]
    if mid.any():
        out[mid] = x0[mid] + frac[mid] * (x1[mid] - x0[mid])
    return out


def _prop_units(name: str, ctx: RunContext) -> Optional[str]:
    if name in _VEL_UNITS:
        return _VEL_UNITS[name]
    return ctx.variable_units.get(name)


def _concat_rows(chunks: List[Dict[str, np.ndarray]],
                 cols: Mapping[str, np.dtype]) -> Dict[str, np.ndarray]:
    if not chunks:
        return {c: np.zeros(0, dtype=dt) for c, dt in cols.items()}
    if len(chunks) == 1:
        return {c: chunks[0][c].astype(dt, copy=False) for c, dt in cols.items()}
    return {c: np.concatenate([r[c] for r in chunks]).astype(dt, copy=False)
            for c, dt in cols.items()}


# ---------------------------------------------------------------------------
# The item
# ---------------------------------------------------------------------------

@register_item("field_events")
class FieldEvents(Statistic):
    """Level-set crossings and status records of a static lon-lat field.

    With ``stream`` configured (and no ``holds``), writes the ``values`` and
    ``status`` row streams for the hash-sampled particles, with coordinates
    ``value``, ``level``, ``level_value``, ``field`` and the pair table on
    dim ``pair``.
    """

    window_rule = "event"
    table_row_dim = "pending"
    table_sort_key = ("particle", "field", "level", "hold")
    table_step_rules = {"g": "nonneg"}

    def __init__(self, spec: ItemSpec, inputs: ResolvedInputs) -> None:
        super().__init__(spec, inputs)
        opts = spec.options
        self._field_name: str = str(opts["field"])
        self._field: FieldInput = inputs.fields[self._field_name]
        self._levels: Tuple[float, ...] = tuple(float(x) for x in opts["levels"])
        self._holds: Tuple[dict, ...] = tuple(opts.get("holds", ()))
        self._stream = opts.get("stream", False)
        self._log: bool = bool(opts.get("log", False))
        self._log_properties: Tuple[str, ...] = tuple(opts.get("log_properties", ()))
        self._label_per_entry: bool = bool(opts.get("label_per_entry", False))

        offsets: List[float] = []
        for h in self._holds:
            d = float(h["offset"])
            if d > 0.0:
                offsets.append(d)
        if self._stream:
            for d in self._stream["offsets"]:
                df = float(d)
                if df > 0.0:
                    offsets.append(df)
        self._ls: LevelSets = build_level_sets(self._levels, offsets)

        self._ctx: Optional[RunContext] = None
        self._sampled: Optional[np.ndarray] = None
        self._val_rows: List[Dict[str, np.ndarray]] = []
        self._stat_rows: List[Dict[str, np.ndarray]] = []

    def _require_no_holds(self) -> None:
        if self._holds:
            raise NotImplementedError(
                f"statistics item {self.name!r}: field_events with holds is not implemented yet")

    def sample_needs(self) -> Tuple[FrozenSet[str], bool]:
        """The row properties when rows are written with ``log_properties``."""
        if self._log_properties and (self._stream is not False or self._log):
            return frozenset(self._log_properties), True
        return frozenset(), False

    def check_plan(self, clock: StatsClock, path: str) -> None:
        del clock
        if self._label_per_entry:
            lab = self.inputs.labels[self.spec.labels]
            check_label_per_entry(lab.n_layers, self._field.n_entries,
                                  self.spec.labels, self._field_name, path)
        self._require_no_holds()

    def shapes(self, *, windows: Mapping[str, Windows],
               cohort_table: Optional[Dict[str, np.ndarray]], three_d: bool,
               track_reason: bool) -> Dict[str, Tuple[Tuple[str, ...], Tuple[int, ...]]]:
        del windows, cohort_table, three_d, track_reason
        self._require_no_holds()
        return {}

    def accumulators(self, weight_term: int = 1) -> List[Accumulator]:
        del weight_term
        self._require_no_holds()
        return []

    def start(self, ctx: RunContext, state_in: Optional[Dict[str, np.ndarray]]) -> None:
        del state_in
        if self._label_per_entry:
            lab = self.inputs.labels[self.spec.labels]
            check_label_per_entry(lab.n_layers, self._field.n_entries,
                                  self.spec.labels, self._field_name,
                                  f"statistics item {self.name!r}")
        self._require_no_holds()
        self._ctx = ctx
        self._val_rows = []
        self._stat_rows = []
        if self._stream is not False:
            gids = np.int64(ctx.particle_offset) + np.arange(int(ctx.n_particles), dtype=np.int64)
            self._sampled = hash_sampled(
                PURPOSE_STREAM, self._stream["seed"], int(ctx.job), gids,
                float(self._stream["sample"]))
        else:
            self._sampled = np.zeros(int(ctx.n_particles), dtype=np.bool_)

    def _require(self) -> RunContext:
        if self._ctx is None:
            raise RuntimeError(f"statistics item {self.name!r}: start() was not called")
        return self._ctx

    def _value_columns(self) -> Dict[str, np.dtype]:
        cols = {c: np.dtype(dt) for c, dt in VALUE_COLUMNS}
        for name in self._log_properties:
            cols[f"prop_{name}"] = np.dtype(np.float64)
        return cols

    def _status_columns(self) -> Dict[str, np.dtype]:
        cols = {c: np.dtype(dt) for c, dt in STATUS_COLUMNS}
        for name in self._log_properties:
            cols[f"prop_{name}"] = np.dtype(np.float64)
        return cols

    def streams(self) -> Dict[Optional[str], StreamSpec]:
        if self._stream is False:
            return {}
        return {
            "values": StreamSpec(self._value_columns(), ("field",), ("g",)),
            "status": StreamSpec(self._status_columns(), ("field",), ("g",)),
        }

    def take_stream_rows(self) -> Dict[Optional[str], Optional[Dict[str, np.ndarray]]]:
        if self._stream is False:
            return {}
        vchunks, self._val_rows = self._val_rows, []
        schunks, self._stat_rows = self._stat_rows, []
        return {
            "values": _concat_rows(vchunks, self._value_columns()),
            "status": _concat_rows(schunks, self._status_columns()),
        }

    def update(self, view: StepView) -> None:
        ctx = self._require()
        if self._stream is False:
            return
        sampled = self._sampled
        if not sampled.any():
            return

        g = int(view.g)
        s0, s1 = view.status0, view.status1
        is_release = sampled & (g == ctx.release_step) & (s0 == _ALIVE)
        eligible = sampled & _crossing_eligible(view)
        is_resusp = sampled & (s0 == _BEACHED) & (s1 == _ALIVE)
        is_beached = sampled & (s0 == _ALIVE) & (s1 == _BEACHED)
        is_outside = sampled & (s0 == _ALIVE) & (s1 == _OUTSIDE)

        need_f0 = is_release | eligible
        need_f1 = eligible | is_resusp | is_beached | is_outside
        if not (need_f0.any() or need_f1.any()):
            return

        n_entries = self._field.n_entries
        n_particles = int(ctx.n_particles)
        vals = self._ls.values
        has_f0 = bool(need_f0.any())
        has_f1 = bool(need_f1.any())
        has_elig = bool(eligible.any())
        reason_arr = view.reason1

        v_parts: List[np.ndarray] = []
        v_fields: List[np.ndarray] = []
        v_vals: List[np.ndarray] = []
        v_fracs: List[np.ndarray] = []
        v_dirs: List[np.ndarray] = []
        v_ords: List[np.ndarray] = []

        s_parts: List[np.ndarray] = []
        s_fields: List[np.ndarray] = []
        s_fracs: List[np.ndarray] = []
        s_kinds: List[np.ndarray] = []
        s_reasons: List[np.ndarray] = []
        s_fvals: List[np.ndarray] = []

        fwd = ctx.clock.direction > 0

        for e in range(n_entries):
            f0 = (self._field.at(e, view.lon0, view.lat0, need_f0) if has_f0
                  else np.full(n_particles, np.nan, dtype=np.float64))
            f1 = (self._field.at(e, view.lon1, view.lat1, need_f1) if has_f1
                  else np.full(n_particles, np.nan, dtype=np.float64))
            fin0 = np.isfinite(f0)
            fin1 = np.isfinite(f1)

            if has_elig:
                ev = step_events(vals, f0, f1, eligible)
                if ev.particle.size:
                    m = ev.particle.size
                    step_dir = np.where(ev.rising, 0, 1).astype(np.int8)
                    phys_dir = step_dir if fwd else (1 - step_dir).astype(np.int8)
                    v_parts.append(ev.particle)
                    v_fields.append(np.full(m, e, dtype=np.int16))
                    v_vals.append(ev.value)
                    v_fracs.append(ev.frac)
                    v_dirs.append(phys_dir)
                    v_ords.append(ev.ordinal)

            # Status events in (frac, kind) order == kind order 0..5:
            # 0 release (0.0), 1 gap (0.0), 2 after_gap (1.0),
            # 3 resuspended (1.0), 4 beached (1.0), 5 outside (1.0)
            is_gap = (is_release & ~fin0) | (eligible & fin0 & ~fin1)
            is_after_gap = eligible & ~fin0 & fin1
            status_specs = (
                (is_release, 0.0, STATUS_RELEASE, f0, False),
                (is_gap, 0.0, STATUS_GAP, f0, False),
                (is_after_gap, 1.0, STATUS_AFTER_GAP, f1, False),
                (is_resusp, 1.0, STATUS_RESUSPENDED, f1, False),
                (is_beached, 1.0, STATUS_BEACHED, f1, False),
                (is_outside, 1.0, STATUS_OUTSIDE, f1, True),
            )
            for mask, frac_val, kind_code, src_f, with_reason in status_specs:
                if not mask.any():
                    continue
                idx = np.flatnonzero(mask).astype(np.int64)
                m = int(idx.size)
                s_parts.append(idx)
                s_fields.append(np.full(m, e, dtype=np.int16))
                s_fracs.append(np.full(m, frac_val, dtype=np.float64))
                s_kinds.append(np.full(m, kind_code, dtype=np.int8))
                if with_reason and reason_arr is not None:
                    s_reasons.append(reason_arr[idx].astype(np.int8))
                else:
                    s_reasons.append(np.zeros(m, dtype=np.int8))
                s_fvals.append(src_f[idx])

        has_v = bool(v_parts)
        has_s = bool(s_parts)
        if not (has_v or has_s):
            return

        # Assemble value rows ordered by (particle, field, travel order)
        if has_v:
            vp = np.concatenate(v_parts) if len(v_parts) > 1 else v_parts[0]
            vf = np.concatenate(v_fields) if len(v_fields) > 1 else v_fields[0]
            vv = np.concatenate(v_vals) if len(v_vals) > 1 else v_vals[0]
            vfr = np.concatenate(v_fracs) if len(v_fracs) > 1 else v_fracs[0]
            vd = np.concatenate(v_dirs) if len(v_dirs) > 1 else v_dirs[0]
            if n_entries > 1 and len(v_parts) > 1:
                order = np.argsort(vp, kind="stable")
                vp, vf, vv, vfr, vd = vp[order], vf[order], vv[order], vfr[order], vd[order]
                vo = _rank_within_particle(vp)
            else:
                vo = v_ords[0]
            vlon, vlat, vz = segment_points(
                view.lon0, view.lat0, view.z0, view.lon1, view.lat1, view.z1, vp, vfr)
        else:
            vp = vfr = None

        # Assemble status rows ordered by (particle, field, frac, kind)
        if has_s:
            sp = np.concatenate(s_parts) if len(s_parts) > 1 else s_parts[0]
            sf = np.concatenate(s_fields) if len(s_fields) > 1 else s_fields[0]
            sfr = np.concatenate(s_fracs) if len(s_fracs) > 1 else s_fracs[0]
            sk = np.concatenate(s_kinds) if len(s_kinds) > 1 else s_kinds[0]
            sr = np.concatenate(s_reasons) if len(s_reasons) > 1 else s_reasons[0]
            sv = np.concatenate(s_fvals) if len(s_fvals) > 1 else s_fvals[0]
            if len(s_parts) > 1:
                order = np.argsort(sp, kind="stable")
                sp, sf, sfr, sk, sr, sv = (
                    sp[order], sf[order], sfr[order], sk[order], sr[order], sv[order])
            so = _rank_within_particle(sp)
            slon, slat, sz = segment_points(
                view.lon0, view.lat0, view.z0, view.lon1, view.lat1, view.z1, sp, sfr)
        else:
            sp = sfr = None

        # Sample row properties only for particles with a row in this step
        v_props: Dict[str, np.ndarray] = {}
        s_props: Dict[str, np.ndarray] = {}
        if self._log_properties:
            need_start = np.zeros(n_particles, dtype=bool)
            need_end = np.zeros(n_particles, dtype=bool)
            if has_v:
                need_start[vp[vfr < 1.0]] = True
                need_end[vp[vfr > 0.0]] = True
            if has_s:
                need_start[sp[sfr == 0.0]] = True
                need_end[sp[sfr == 1.0]] = True
            has_ns = bool(need_start.any())
            has_ne = bool(need_end.any())
            empty_nan = np.full(n_particles, np.nan, dtype=np.float64)
            for name in self._log_properties:
                x0 = view.sample(name, "start", need_start) if has_ns else empty_nan
                x1 = view.sample(name, "end", need_end) if has_ne else empty_nan
                col = f"prop_{name}"
                if has_v:
                    v_props[col] = _event_property(x0[vp], x1[vp], vfr)
                if has_s:
                    s_props[col] = np.where(sfr == 0.0, x0[sp], x1[sp])

        offset = np.int64(ctx.particle_offset)
        if has_v:
            nv = int(vp.size)
            row_v: Dict[str, np.ndarray] = {
                "particle": vp + offset,
                "field": vf,
                "value": vv,
                "g": np.full(nv, g, dtype=np.int64),
                "frac": vfr,
                "ordinal": vo,
                "direction": vd,
                "lon": vlon,
                "lat": vlat,
                "z": vz,
            }
            row_v.update(v_props)
            self._val_rows.append(row_v)

        if has_s:
            ns = int(sp.size)
            row_s: Dict[str, np.ndarray] = {
                "particle": sp + offset,
                "field": sf,
                "g": np.full(ns, g, dtype=np.int64),
                "frac": sfr,
                "ordinal": so,
                "kind": sk,
                "reason": sr,
                "value": sv,
                "lon": slon,
                "lat": slat,
                "z": sz,
            }
            row_s.update(s_props)
            self._stat_rows.append(row_s)

    def commit(self) -> Dict[str, DenseArray]:
        self._require()
        return {}

    def coords(self) -> Dict[str, np.ndarray]:
        self._require()
        return {
            "value": self._ls.values.copy(),
            "level": np.array(self._levels, dtype=np.float64),
            "level_value": self._ls.level_value.copy(),
            "field": np.arange(self._field.n_entries, dtype=np.int16),
            "pair_value": self._ls.pair_value.copy(),
            "pair_level": self._ls.pair_level.copy(),
            "pair_sign": self._ls.pair_sign.copy(),
            "pair_offset": self._ls.pair_offset.copy(),
        }

    def coord_dims(self) -> Dict[str, str]:
        return dict(_COORD_DIM)

    def attrs(self) -> Dict[str, object]:
        ctx = self._require()
        out: Dict[str, object] = {
            "status_kinds": list(STATUS_KINDS),
            "direction_convention": FIELD_DIRECTION_CONVENTION,
            "measure": ("hold events at the pass" if self._holds
                        else "level-set crossings stream"),
        }
        if self._log_properties:
            out["log_properties"] = [[name, _prop_units(name, ctx)]
                                     for name in self._log_properties]
        return out
