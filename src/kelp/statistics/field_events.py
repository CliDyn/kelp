"""Level-set crossings, holds decided in the run, pending buffer, and row streams of ``field_events``.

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

**Holds decided in the run.**  With ``holds`` configured, each hold
``(offset, days, hold, candidate, log)`` is tracked per particle, field entry
and level using compact band state (``band``, ``band_lo``, ``band_hi``,
``done`` bitmask) and a fixed-capacity slot pool of pending passes
(``C = ceil(pending_capacity * P)``, or ``0`` when every hold has ``days == 0``).
Elapsed time between two instants is ``float(g - g_p) + (f - f_p)``, with a
step end written as ``(g + 1, 0.0)`` (:func:`elapsed`).  Pending passes are
scanned at every step regardless of particle movement, decided and binned at
their pass instant and position into ``count``, ``failed``, ``unresolved``
(trailing dim ``cause``), ``from_start`` and their ``*_outside`` counterparts
(plus weight twins when ``weighted: true``).  With ``time.max_age_days``
(item flag ``expiry``) a particle that is ALIVE -> EXPIRED in a step closes
its pending passes like a stranding, as unresolved with cause ``expired``
(:data:`UNRESOLVED_CAUSES_EXPIRY`, hold row kind :data:`HOLD_KIND_EXPIRED`),
the step writes status rows ``expired`` (:data:`STATUS_KINDS_EXPIRY`), and a
step whose post status is EXPIRED is crossing-eligible like one that ends
BEACHED.  With ``label_per_entry: true``,
an event of field entry ``k`` reads its label from layer ``k`` alone and the
dense arrays carry no ``layer`` dim.

**Row streams.**
- ``holds`` (when ``log: true`` and at least one hold has ``log: true``;
  subkey ``("field", "level", "hold")``, step columns ``("g", "at_g")``):
  one row per confirmed or unresolved pass of a logged hold.  With
  ``log_instants`` the rows also carry :data:`HOLD_INSTANT_COLUMNS` and
  ``x_prop_<p>``, ``at_prop_<p>`` (step columns ``("g", "at_g", "x_g")``).

**Interval state** (``log_instants`` or ``change_sums``).  Per (particle,
entry, level): the step, frac, position and properties of the level crossing
that began the current interval (``x_*``) and the running largest
``|F - level|`` since it (``x_ext``).  The crossing kernel sets ``x_g``,
``x_frac`` and ``x_ext = 0`` at a level crossing, after the decisions of the
old interval took their values; positions and properties are filled after the
step's sampling.  ``x_ext`` is raised by every step-end value of a
crossing-eligible particle after the entry's crossings, whether or not a band
changed.  Every start (release, after_gap, resuspension) and end (gap,
stranding, exit, expiry) resets the state.

**Change sums** (``change_sums``).  Every confirmed event that adds to
``count`` also adds the change of each property (the ``log_properties``,
then ``z`` in a 3-D run) from the level crossing of its interval to its
decision: ``dI = rint(at / q) - rint(x / q)`` with the quantum ``q`` of the
property, so the change is exact and telescopes.  Validity is matched across
the properties (an endpoint not finite: ``change_invalid``, whatever else;
else a change above the bound of ``change_<p>`` or an endpoint with
``|rint(x / q)| >= 2**53``: refused under ``beyond_max: refuse``, else
``change_beyond``; else ``change_n``, ``change_sum_<p>`` and the int64
products ``change_sum_<a>__<b>``), binned at the pass by
``change_sums.by`` (``change_outside`` for a key outside its bins), weight
twins with ``weighted: true``.  The decision samples are taken for every
confirmed event of every hold, logged or not.

**The home rule** (``hold: home``).  A home hold runs as ``hold: side`` in
the crossing kernel; its confirmed decisions then pass a serial filter
(:func:`_home_filter`) against ``home`` (int8 per particle, entry, level and
home hold: -1 unknown, 0 below, 1 above).  ``home`` is set at the first start
with a finite field value (release, after_gap, resuspension; a start with a
value not finite leaves it unknown) from the side of that value, and never
reset.  A decision whose interval lies on the side other than ``home`` is
kept (it adds to ``count`` and the change sums, and sets ``home`` to its
side); one on the home side is returned (``returned``, ``returned_outside``,
weight twins).  The filter runs phase by phase in the order of the step: gap
closures, the crossing phase, the step-end scan, the post-scan closures.
Rows of an item with a home hold carry ``home_change`` (int8, last): 1 for a
kept event, 0 for a returned or unresolved one of a home hold, -1 for rows of
other holds.
- ``values`` and ``status`` (when ``stream`` is enabled; subkey ``("field",)``):
  exploratory crossing and status rows for the hash-sampled particles
  (:func:`~kelp.statistics.hashing.hash_sampled`).

The module imports ``fields``, ``hashing``, ``lines`` and ``base`` (plus
``clock``, ``config`` and ``core.particles``) only — never the sampler or
``kelp.tracking``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Dict, FrozenSet, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np
from numpy.typing import ArrayLike

from ..core.particles import ParticleStatus
from . import clock as _clock
from .base import (Accumulator, DenseArray, ResolvedInputs, RunContext, StateArray, Statistic,
                   StepView, StreamSpec, register_item, scatter_add)
from .clock import StatsClock, Windows, age_seconds
from .config import ItemSpec, check_label_per_entry
from .fields import FieldInput
from .hashing import PURPOSE_STREAM, hash_sampled
from .lines import segment_points
from .quantities import Quantity

try:
    from numba import get_num_threads, njit, prange
    HAS_NUMBA = True
except ImportError:  # pragma: no cover
    HAS_NUMBA = False

    def njit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator

    prange = range

    def get_num_threads() -> int:
        return 1

__all__ = [
    "MAX_LEVEL_SET_VALUES",
    "STATUS_RELEASE", "STATUS_GAP", "STATUS_AFTER_GAP",
    "STATUS_RESUSPENDED", "STATUS_BEACHED", "STATUS_OUTSIDE", "STATUS_EXPIRED",
    "STATUS_KINDS", "STATUS_KINDS_EXPIRY",
    "CAUSE_GAP", "CAUSE_BEACHED", "CAUSE_OUTSIDE", "CAUSE_EXPIRED", "UNRESOLVED_CAUSES",
    "UNRESOLVED_CAUSES_EXPIRY",
    "HOLD_KIND_CONFIRMED", "HOLD_KIND_GAP", "HOLD_KIND_BEACHED", "HOLD_KIND_OUTSIDE",
    "HOLD_KIND_EXPIRED",
    "FIELD_DIRECTION_CONVENTION",
    "VALUE_COLUMNS", "STATUS_COLUMNS", "HOLD_COLUMNS", "HOLD_INSTANT_COLUMNS", "PENDING_COLUMNS",
    "LevelSets", "StepCrossings", "build_level_sets", "band_of", "step_events", "elapsed",
    "FieldEvents",
]

#: Largest number of distinct level-set values (int16 index).
MAX_LEVEL_SET_VALUES = 32766

_ALIVE = int(ParticleStatus.ALIVE)
_BEACHED = int(ParticleStatus.BEACHED)
_OUTSIDE = int(ParticleStatus.OUTSIDE)
_EXPIRED = int(ParticleStatus.EXPIRED)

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
#: Status row kind 6 of an item with the flag ``expiry`` (``time.max_age_days``):
#: a pre-step ALIVE or BEACHED particle whose post-step status is EXPIRED, at
#: ``(g, 1.0)`` with the field value at the post position.
STATUS_EXPIRED = 6
#: :data:`STATUS_KINDS` of an item with the flag ``expiry``.
STATUS_KINDS_EXPIRY: Tuple[str, ...] = STATUS_KINDS + ("expired",)

#: Unresolved cause codes (0..2), matching the ``cause`` coordinate order.
CAUSE_GAP = 0
CAUSE_BEACHED = 1
CAUSE_OUTSIDE = 2
UNRESOLVED_CAUSES: Tuple[str, ...] = ("gap", "beached", "outside")
#: Unresolved cause code 3 of an item with the flag ``expiry``: a pending pass
#: of a particle that is ALIVE -> EXPIRED in the step closes with it.
CAUSE_EXPIRED = 3
#: :data:`UNRESOLVED_CAUSES` of an item with the flag ``expiry``.
UNRESOLVED_CAUSES_EXPIRY: Tuple[str, ...] = UNRESOLVED_CAUSES + ("expired",)

#: ``kind`` codes of the ``holds`` row stream.
HOLD_KIND_CONFIRMED = 0
HOLD_KIND_GAP = 1
HOLD_KIND_BEACHED = 2
HOLD_KIND_OUTSIDE = 3
#: ``kind`` of a pass unresolved by expiry (``CAUSE_EXPIRED + 1``, the mapping
#: of the other unresolved causes).
HOLD_KIND_EXPIRED = 4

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

#: Fixed columns of the ``holds`` stream (75 bytes, before any ``prop_*`` columns).
HOLD_COLUMNS: Tuple[Tuple[str, type], ...] = (
    ("particle", np.int64), ("field", np.int16), ("level", np.int16), ("hold", np.int8),
    ("g", np.int64), ("frac", np.float64), ("ordinal", np.int32), ("direction", np.int8),
    ("kind", np.int8), ("at_g", np.int64), ("at_frac", np.float64),
    ("lon", np.float64), ("lat", np.float64), ("z", np.float64),
)

#: Fixed columns of the end-of-store pending table (58 bytes, before any ``prop_*`` columns).
PENDING_COLUMNS: Tuple[Tuple[str, type], ...] = (
    ("particle", np.int64), ("field", np.int16), ("level", np.int16), ("hold", np.int8),
    ("direction", np.int8), ("g", np.int64), ("frac", np.float64), ("ordinal", np.int32),
    ("lon", np.float64), ("lat", np.float64), ("z", np.float64),
)

#: Columns of the ``holds`` stream of an item with ``log_instants``, after
#: :data:`HOLD_COLUMNS` and the ``prop_<p>`` columns; ``x_prop_<p>`` and then
#: ``at_prop_<p>`` of each ``log_properties`` name follow.  ``x_*``: the level
#: crossing that began the interval of the row's (particle, field, level);
#: ``at_*``: the position at the decision instant ``(at_g, at_frac)``;
#: ``max_offset``: the largest ``|F - level|`` from the crossing to the decision.
HOLD_INSTANT_COLUMNS: Tuple[Tuple[str, str], ...] = (
    ("x_g", "i8"), ("x_frac", "f8"), ("x_lon", "f8"), ("x_lat", "f8"), ("x_z", "f8"),
    ("at_lon", "f8"), ("at_lat", "f8"), ("at_z", "f8"), ("max_offset", "f8"),
)

#: Fixed bytes per pending record without row properties.
_PENDING_BASE_BYTES = sum(np.dtype(dt).itemsize for _, dt in PENDING_COLUMNS)

#: ``|rint(x / quantum)|`` at or above this is not exact in float64: such an
#: endpoint of a change makes the event beyond its bound.
_EXACT_LIMIT = 2.0 ** 53


class ChangePlan(NamedTuple):
    """The resolved ``change_sums`` of a ``field_events`` item.

    Attributes
    ----------
    props : tuple of str
        The properties in order: the item's ``log_properties``, then ``z`` in
        a 3-D run.
    quanta : ndarray of float64, shape (n_props,)
        The quantum of each property (that of the quantity ``p``).
    i_max : ndarray of float64, shape (n_props,)
        The integer bound of the change of each property (``change_<p>``).
    by : tuple of str
        The keys the changes are binned by (a subset of the item's ``by``).
    products : tuple of (str, str)
        The pairs whose products of changes are summed.
    prod_a, prod_b : ndarray of intp
        The index in ``props`` of the two names of each product.
    """
    props: Tuple[str, ...]
    quanta: np.ndarray
    i_max: np.ndarray
    by: Tuple[str, ...]
    products: Tuple[Tuple[str, str], ...]
    prod_a: np.ndarray
    prod_b: np.ndarray

_COORD_DIM: Dict[str, str] = {
    "value": "value",
    "level": "level",
    "level_value": "level",
    "field": "field",
    "pair_value": "pair",
    "pair_level": "pair",
    "pair_sign": "pair",
    "pair_offset": "pair",
    "hold": "hold",
    "hold_offset": "hold",
    "hold_days": "hold",
    "hold_kind": "hold",
    "hold_candidate": "hold",
    "hold_log": "hold",
    "cause": "cause",
    "direction": "direction",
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

_VEL_UNITS = {"u": "m s-1", "v": "m s-1", "w": "m s-1"}

#: Mapping from count array name to its weight twin.
_HOLD_TWINS: Tuple[Tuple[str, str], ...] = (
    ("count", "weight"),
    ("failed", "failed_weight"),
    ("unresolved", "unresolved_weight"),
    ("from_start", "from_start_weight"),
    ("count_outside", "count_outside_weight"),
    ("failed_outside", "failed_outside_weight"),
    ("unresolved_outside", "unresolved_outside_weight"),
    ("from_start_outside", "from_start_outside_weight"),
)


def _readonly(a: np.ndarray) -> np.ndarray:
    a.flags.writeable = False
    return a


def _strides(shape: Sequence[int]) -> List[int]:
    """C-order element strides of ``shape`` (Python integers)."""
    out, acc = [], 1
    for n in reversed(shape):
        out.append(acc)
        acc *= int(n)
    return out[::-1]


def _n_cohorts(table: Optional[Dict[str, np.ndarray]], name: str) -> int:
    if not table:
        raise ValueError(f"statistics item {name!r}: by: cohort needs statistics.cohorts "
                         "(no cohort table)")
    return int(np.asarray(next(iter(table.values()))).shape[0])


def _n_groups(inputs: ResolvedInputs, name: str) -> int:
    vals = (getattr(inputs, "groups", None) or {}).get("values")
    if vals is None:
        raise ValueError(f"statistics item {name!r}: by: group needs statistics.groups "
                         "(no group values)")
    return int(np.asarray(vals).shape[0])


def _group_values(inputs: ResolvedInputs, name: str) -> np.ndarray:
    vals = (getattr(inputs, "groups", None) or {}).get("values")
    if vals is None:
        raise ValueError(f"statistics item {name!r}: by: group needs statistics.groups "
                         "(no group values)")
    return np.array(vals, dtype=np.int32, copy=True)


def _require_group(name: str, ctx: RunContext) -> np.ndarray:
    g = ctx.group
    if g is None or np.shape(g) != (int(ctx.n_particles),):
        got = "none" if g is None else f"the shape {np.shape(g)}"
        raise ValueError(f"statistics item {name!r}: by: group needs the group index of the "
                         f"call's {int(ctx.n_particles)} particles in the run context "
                         f"(RunContext.group), got {got}; valid: build the set with "
                         "statistics.groups")
    return g


def _n_classes(inputs: ResolvedInputs, name: str) -> int:
    k = int(getattr(inputs, "n_classes", 0) or 0)
    if k < 2:
        raise ValueError(f"statistics item {name!r}: by: class needs statistics.classes "
                         "(no class count)")
    return k


def _class_values(inputs: ResolvedInputs, name: str) -> np.ndarray:
    return np.arange(_n_classes(inputs, name), dtype=np.int32)


def _require_hash_class(name: str, ctx: RunContext) -> np.ndarray:
    c = ctx.hash_class
    if c is None or np.shape(c) != (int(ctx.n_particles),):
        got = "none" if c is None else f"the shape {np.shape(c)}"
        raise ValueError(f"statistics item {name!r}: by: class needs the hash class of the "
                         f"call's {int(ctx.n_particles)} particles in the run context "
                         f"(RunContext.hash_class), got {got}; valid: build the set with "
                         "statistics.classes")
    return c


def _require_weight_q(name: str, ctx: RunContext) -> np.ndarray:
    q = ctx.weight_q
    if q is None or np.shape(q) != (int(ctx.n_particles),):
        got = "none" if q is None else f"the shape {np.shape(q)}"
        raise ValueError(f"statistics item {name!r}: weighted: true needs the integer weights "
                         f"of the call's {int(ctx.n_particles)} particles in the run context "
                         f"(RunContext.weight_q), got {got}; valid: build the set with "
                         "particle_weights")
    return q


def _scatter_weights(acc: np.ndarray, idx: np.ndarray, q: np.ndarray) -> None:
    idx = idx.astype(np.int64, copy=False)
    if idx.ndim == 1:
        scatter_add(acc, idx, q)
        return
    for row in idx:
        scatter_add(acc, row, q)


# ---------------------------------------------------------------------------
# Elapsed time, level sets and bands
# ---------------------------------------------------------------------------

def elapsed(g_p: int, f_p: float, g: int, f: float) -> float:
    """Elapsed steps between pass ``(g_p, f_p)`` and instant ``(g, f)``.

    A step end is written as ``(g + 1, 0.0)`` so step-end scans, closures and
    a ``gap`` at ``(g + 1, 0.0)`` use identical float64 arithmetic.
    """
    return float(int(g) - int(g_p)) + (float(f) - float(f_p))


@njit(cache=True)
def _elapsed_jit(g_p, f_p, g, f):  # pragma: no cover
    return float(g - g_p) + (f - f_p)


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


def build_level_sets(levels: Sequence[float], offsets: Sequence[float], *,
                     path: str = "field_events") -> LevelSets:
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
    path : str, optional
        Prefix for the int16-limit refusal message (default ``"field_events"``).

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
            f"{path}: {len(sorted_vals)} distinct level-set values exceed the int16 limit "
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


def _item_offsets(options: Mapping[str, Any]) -> List[float]:
    """Positive offsets configured on ``holds`` and ``stream`` of a ``field_events`` item."""
    offsets: List[float] = []
    for h in options.get("holds", ()):
        d = float(h["offset"])
        if d > 0.0:
            offsets.append(d)
    stream = options.get("stream", False)
    if stream:
        for d in stream["offsets"]:
            df = float(d)
            if df > 0.0:
                offsets.append(df)
    return offsets


@njit(parallel=True, cache=True)
def _band_of_kernel(values, arr, out):  # pragma: no cover
    n = arr.shape[0]
    nv = values.shape[0]
    for i in prange(n):
        x = arr[i]
        if not math.isfinite(x):
            out[i] = np.int16(-1)
            continue
        lo = 0
        hi = nv
        while lo < hi:
            mid = (lo + hi) >> 1
            if values[mid] <= x:
                lo = mid + 1
            else:
                hi = mid
        out[i] = np.int16(lo)


@njit(parallel=True, cache=True)
def _classify_changed_bands_kernel(
    values, changed, need_f0_extra, f0_extra, f0, b1,
    b0_out, is_after_gap, is_gap_elig, has_cross, flags,
):  # pragma: no cover
    n = f0.shape[0]
    nv = values.shape[0]
    n_threads = flags.shape[0]
    chunk = (n + n_threads - 1) // n_threads
    for t in prange(n_threads):
        lo_i = t * chunk
        hi_i = lo_i + chunk
        if hi_i > n:
            hi_i = n
        any_ag = 0
        any_gap = 0
        any_cross = 0
        for i in range(lo_i, hi_i):
            if not changed[i]:
                b0_out[i] = np.int16(-1)
                is_after_gap[i] = False
                is_gap_elig[i] = False
                has_cross[i] = False
                continue
            if need_f0_extra[i]:
                x = f0_extra[i]
                f0[i] = x
            else:
                x = f0[i]
            if not math.isfinite(x):
                b0i = np.int16(-1)
            else:
                lo = 0
                hi = nv
                while lo < hi:
                    mid = (lo + hi) >> 1
                    if values[mid] <= x:
                        lo = mid + 1
                    else:
                        hi = mid
                b0i = np.int16(lo)
            b0_out[i] = b0i
            b1i = b1[i]
            ag = (b0i < 0) and (b1i >= 0)
            gp = (b0i >= 0) and (b1i < 0)
            cr = (b0i >= 0) and (b1i >= 0) and (b0i != b1i)
            is_after_gap[i] = ag
            is_gap_elig[i] = gp
            has_cross[i] = cr
            if ag:
                any_ag = 1
            if gp:
                any_gap = 1
            if cr:
                any_cross = 1
        flags[t, 0] = any_ag
        flags[t, 1] = any_gap
        flags[t, 2] = any_cross


@njit(parallel=True, cache=True)
def _count_step_events_kernel(b0, b1, has_elig, elig, counts):  # pragma: no cover
    n = b0.shape[0]
    for i in prange(n):
        if has_elig and not elig[i]:
            counts[i] = 0
            continue
        j0 = int(b0[i])
        j1 = int(b1[i])
        if j0 >= 0 and j1 >= 0 and j0 != j1:
            d = j1 - j0
            counts[i] = d if d > 0 else -d
        else:
            counts[i] = 0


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
    arr = np.ascontiguousarray(F, dtype=np.float64).reshape(-1)
    if HAS_NUMBA:
        out = np.empty(arr.shape[0], dtype=np.int16)
        if arr.shape[0] > 0:
            _band_of_kernel(vals, arr, out)
        return out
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
    if eligible is not None:
        elig = np.ascontiguousarray(eligible, dtype=np.bool_).reshape(-1)
        if elig.shape != (n,):
            raise ValueError(f"step_events: eligible has shape {elig.shape}, expected {(n,)}")
    else:
        elig = None
    if HAS_NUMBA and n >= 2048:
        counts = np.empty(n, dtype=np.int64)
        elig_arr = elig if elig is not None else np.empty(1, dtype=np.bool_)
        _count_step_events_kernel(bb0, bb1, elig is not None, elig_arr, counts)
    else:
        ok = (bb0 >= 0) & (bb1 >= 0) & (bb0 != bb1)
        if elig is not None:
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
# Hold state-machine kernels (serial over particles with events / live slots)
# ---------------------------------------------------------------------------

@njit(cache=True)
def _process_entry_crossings(
    ev_part, ev_val, ev_frac, ev_rising,
    entry, g, fwd,
    val_pair_ptr, pair_level, pair_sign, pair_hold_ptr, pair_hold_idx,
    level_value, hold_T_steps, hold_is_offset, hold_cand_any,
    bit_on, bit_off,
    band_lo, band_hi, done, cand_ord,
    p_particle, p_field, p_level, p_hold, p_direction, p_g, p_frac, p_ordinal,
    p_lon, p_lat, p_z, p_props,
    head, nxt, free_stack, pool_meta,
    # Decided old pending passes (confirmed or failed)
    dec_part, dec_field, dec_level, dec_hold, dec_dir, dec_g, dec_frac, dec_ord,
    dec_lon, dec_lat, dec_z, dec_props, dec_at_frac, dec_confirmed,
    # Immediate T == 0 confirmed passes (step g)
    imm_part, imm_level, imm_hold, imm_dir, imm_frac, imm_ord,
    # Immediate from_start passes (step g)
    fs_part, fs_level, fs_hold, fs_dir, fs_frac,
    # Newly allocated pending slots (step g)
    new_slots,
    # Interval state of entry ``entry`` (``log_instants`` / ``change_sums``;
    # zero-length and untouched when ``track_x`` is false)
    track_x, hold_offset, x_g_e, x_frac_e, x_ext_e,
    dec_xg, dec_xfrac, dec_xext, imm_xext, xc_part, xc_level, xc_frac,
):  # pragma: no cover
    n_ev = ev_part.shape[0]
    cap = p_particle.shape[0]
    n_props = p_props.shape[1]
    free_top = int(pool_meta[0])
    high_water = int(pool_meta[1])

    n_dec = 0
    n_imm = 0
    n_fs = 0
    n_new = 0
    n_xc = 0
    overflow = 0

    for m in range(n_ev):
        i = int(ev_part[m])
        vi = int(ev_val[m])
        fr = float(ev_frac[m])
        rising = bool(ev_rising[m])
        new_b = np.int16(vi + 1) if rising else np.int16(vi)
        if fwd:
            pdir = np.int8(0) if rising else np.int8(1)
        else:
            pdir = np.int8(1) if rising else np.int8(0)

        p0 = int(val_pair_ptr[vi])
        p1 = int(val_pair_ptr[vi + 1])
        for pidx in range(p0, p1):
            k = int(pair_level[pidx])
            sg = int(pair_sign[pidx])
            h0 = int(pair_hold_ptr[pidx])
            h1 = int(pair_hold_ptr[pidx + 1])

            if sg == 0:
                # 1. Decide every pending record of (i, entry, k)
                prev = -1
                cur = int(head[i])
                while cur != -1:
                    nx = int(nxt[cur])
                    if int(p_field[cur]) == entry and int(p_level[cur]) == k:
                        hh = int(p_hold[cur])
                        el = _elapsed_jit(p_g[cur], p_frac[cur], g, fr)
                        dec_part[n_dec] = i
                        dec_field[n_dec] = entry
                        dec_level[n_dec] = k
                        dec_hold[n_dec] = hh
                        dec_dir[n_dec] = p_direction[cur]
                        dec_g[n_dec] = p_g[cur]
                        dec_frac[n_dec] = p_frac[cur]
                        dec_ord[n_dec] = p_ordinal[cur]
                        dec_lon[n_dec] = p_lon[cur]
                        dec_lat[n_dec] = p_lat[cur]
                        dec_z[n_dec] = p_z[cur]
                        for ip in range(n_props):
                            dec_props[n_dec, ip] = p_props[cur, ip]
                        dec_at_frac[n_dec] = fr
                        dec_confirmed[n_dec] = el >= hold_T_steps[hh]
                        if track_x:
                            dec_xg[n_dec] = x_g_e[i, k]
                            dec_xfrac[n_dec] = x_frac_e[i, k]
                            dec_xext[n_dec] = x_ext_e[i, k]
                        n_dec += 1

                        if prev == -1:
                            head[i] = nx
                        else:
                            nxt[prev] = nx
                        nxt[cur] = -1
                        p_particle[cur] = -1
                        free_stack[free_top] = cur
                        free_top += 1
                    else:
                        prev = cur
                    cur = nx

                # The crossing begins a new interval of (i, entry, k)
                if track_x:
                    x_g_e[i, k] = g
                    x_frac_e[i, k] = fr
                    x_ext_e[i, k] = 0.0
                    xc_part[n_xc] = i
                    xc_level[n_xc] = k
                    xc_frac[n_xc] = fr
                    n_xc += 1

                # 2. Clear done bits of level k and widen lo, hi with this crossing
                done[i, entry, k] = 0
                if new_b < band_lo[i, entry]:
                    band_lo[i, entry] = new_b
                if new_b > band_hi[i, entry]:
                    band_hi[i, entry] = new_b

                # 3. Treat the crossing as pass of holds with offset 0
                for hi_p in range(h0, h1):
                    hh = int(pair_hold_idx[hi_p])
                    done[i, entry, k] = done[i, entry, k] | bit_on[hh]
                    ov = int(cand_ord[i])
                    cand_ord[i] = ov + 1
                    if hold_T_steps[hh] == 0.0:
                        imm_part[n_imm] = i
                        imm_level[n_imm] = k
                        imm_hold[n_imm] = hh
                        imm_dir[n_imm] = pdir
                        imm_frac[n_imm] = fr
                        imm_ord[n_imm] = ov
                        if track_x:
                            imm_xext[n_imm] = max(x_ext_e[i, k], hold_offset[hh])
                        n_imm += 1
                    else:
                        if free_top == 0:
                            overflow += 1
                        else:
                            free_top -= 1
                            s = int(free_stack[free_top])
                            live = cap - free_top
                            if live > high_water:
                                high_water = live
                            p_particle[s] = i
                            p_field[s] = entry
                            p_level[s] = k
                            p_hold[s] = hh
                            p_direction[s] = pdir
                            p_g[s] = g
                            p_frac[s] = fr
                            p_ordinal[s] = ov
                            nxt[s] = head[i]
                            head[i] = s
                            new_slots[n_new] = s
                            n_new += 1

            elif (sg > 0 and rising) or (sg < 0 and not rising):
                # Moving away: pass of offset D
                jl = int(level_value[k])
                lo = int(band_lo[i, entry])
                hi = int(band_hi[i, entry])
                is_fs = not (lo <= jl < hi)
                for hi_p in range(h0, h1):
                    hh = int(pair_hold_idx[hi_p])
                    if (done[i, entry, k] & bit_on[hh]) != 0:
                        continue
                    done[i, entry, k] = done[i, entry, k] | bit_on[hh]
                    if is_fs:
                        fs_part[n_fs] = i
                        fs_level[n_fs] = k
                        fs_hold[n_fs] = hh
                        fs_dir[n_fs] = pdir
                        fs_frac[n_fs] = fr
                        n_fs += 1
                    else:
                        ov = int(cand_ord[i])
                        cand_ord[i] = ov + 1
                        if hold_T_steps[hh] == 0.0:
                            imm_part[n_imm] = i
                            imm_level[n_imm] = k
                            imm_hold[n_imm] = hh
                            imm_dir[n_imm] = pdir
                            imm_frac[n_imm] = fr
                            imm_ord[n_imm] = ov
                            if track_x:
                                imm_xext[n_imm] = max(x_ext_e[i, k], hold_offset[hh])
                            n_imm += 1
                        else:
                            if free_top == 0:
                                overflow += 1
                            else:
                                free_top -= 1
                                s = int(free_stack[free_top])
                                live = cap - free_top
                                if live > high_water:
                                    high_water = live
                                p_particle[s] = i
                                p_field[s] = entry
                                p_level[s] = k
                                p_hold[s] = hh
                                p_direction[s] = pdir
                                p_g[s] = g
                                p_frac[s] = fr
                                p_ordinal[s] = ov
                                nxt[s] = head[i]
                                head[i] = s
                                new_slots[n_new] = s
                                n_new += 1

            else:
                # Moving toward: return of offset D (hold: offset only)
                for hi_p in range(h0, h1):
                    hh = int(pair_hold_idx[hi_p])
                    if not hold_is_offset[hh]:
                        continue
                    prev = -1
                    cur = int(head[i])
                    while cur != -1:
                        nx = int(nxt[cur])
                        if (int(p_field[cur]) == entry
                                and int(p_level[cur]) == k
                                and int(p_hold[cur]) == hh):
                            el = _elapsed_jit(p_g[cur], p_frac[cur], g, fr)
                            ok = el >= hold_T_steps[hh]
                            dec_part[n_dec] = i
                            dec_field[n_dec] = entry
                            dec_level[n_dec] = k
                            dec_hold[n_dec] = hh
                            dec_dir[n_dec] = p_direction[cur]
                            dec_g[n_dec] = p_g[cur]
                            dec_frac[n_dec] = p_frac[cur]
                            dec_ord[n_dec] = p_ordinal[cur]
                            dec_lon[n_dec] = p_lon[cur]
                            dec_lat[n_dec] = p_lat[cur]
                            dec_z[n_dec] = p_z[cur]
                            for ip in range(n_props):
                                dec_props[n_dec, ip] = p_props[cur, ip]
                            dec_at_frac[n_dec] = fr
                            dec_confirmed[n_dec] = ok
                            if track_x:
                                dec_xg[n_dec] = x_g_e[i, k]
                                dec_xfrac[n_dec] = x_frac_e[i, k]
                                dec_xext[n_dec] = x_ext_e[i, k]
                            n_dec += 1

                            if (not ok) and hold_cand_any[hh]:
                                done[i, entry, k] = done[i, entry, k] & bit_off[hh]

                            if prev == -1:
                                head[i] = nx
                            else:
                                nxt[prev] = nx
                            nxt[cur] = -1
                            p_particle[cur] = -1
                            free_stack[free_top] = cur
                            free_top += 1
                            break
                        prev = cur
                        cur = nx

        # Widen lo, hi after processing all pairs of value vi
        if new_b < band_lo[i, entry]:
            band_lo[i, entry] = new_b
        if new_b > band_hi[i, entry]:
            band_hi[i, entry] = new_b

    pool_meta[0] = free_top
    pool_meta[1] = high_water
    return n_dec, n_imm, n_fs, n_new, overflow, n_xc


@njit(cache=True)
def _close_pending_particles(
    close_idx, close_cause, entry_filter, eval_g, eval_f, hold_T_steps,
    p_particle, p_field, p_level, p_hold, p_direction, p_g, p_frac, p_ordinal,
    p_lon, p_lat, p_z, p_props,
    head, nxt, free_stack, pool_meta,
    out_part, out_field, out_level, out_hold, out_dir, out_g, out_frac, out_ord,
    out_lon, out_lat, out_z, out_props, out_confirmed, out_cause,
):  # pragma: no cover
    free_top = int(pool_meta[0])
    n_props = p_props.shape[1]
    n_out = 0
    for idx_k in range(close_idx.shape[0]):
        i = int(close_idx[idx_k])
        cc = close_cause[idx_k]
        prev = -1
        cur = int(head[i])
        while cur != -1:
            nx = int(nxt[cur])
            if entry_filter < 0 or int(p_field[cur]) == entry_filter:
                hh = int(p_hold[cur])
                el = _elapsed_jit(p_g[cur], p_frac[cur], eval_g, eval_f)
                out_part[n_out] = i
                out_field[n_out] = p_field[cur]
                out_level[n_out] = p_level[cur]
                out_hold[n_out] = hh
                out_dir[n_out] = p_direction[cur]
                out_g[n_out] = p_g[cur]
                out_frac[n_out] = p_frac[cur]
                out_ord[n_out] = p_ordinal[cur]
                out_lon[n_out] = p_lon[cur]
                out_lat[n_out] = p_lat[cur]
                out_z[n_out] = p_z[cur]
                for ip in range(n_props):
                    out_props[n_out, ip] = p_props[cur, ip]
                out_confirmed[n_out] = el >= hold_T_steps[hh]
                out_cause[n_out] = cc
                n_out += 1

                if prev == -1:
                    head[i] = nx
                else:
                    nxt[prev] = nx
                nxt[cur] = -1
                p_particle[cur] = -1
                free_stack[free_top] = cur
                free_top += 1
            else:
                prev = cur
            cur = nx
    pool_meta[0] = free_top
    return n_out


@njit(cache=True)
def _scan_pending_end(
    scan_limit, g_end, hold_T_steps,
    p_particle, p_field, p_level, p_hold, p_direction, p_g, p_frac, p_ordinal,
    p_lon, p_lat, p_z, p_props,
    head, nxt, free_stack, pool_meta,
    out_part, out_field, out_level, out_hold, out_dir, out_g, out_frac, out_ord,
    out_lon, out_lat, out_z, out_props,
):  # pragma: no cover
    free_top = int(pool_meta[0])
    n_props = p_props.shape[1]
    n_out = 0
    for s in range(scan_limit):
        i = int(p_particle[s])
        if i < 0:
            continue
        hh = int(p_hold[s])
        if _elapsed_jit(p_g[s], p_frac[s], g_end, 0.0) >= hold_T_steps[hh]:
            out_part[n_out] = i
            out_field[n_out] = p_field[s]
            out_level[n_out] = p_level[s]
            out_hold[n_out] = hh
            out_dir[n_out] = p_direction[s]
            out_g[n_out] = p_g[s]
            out_frac[n_out] = p_frac[s]
            out_ord[n_out] = p_ordinal[s]
            out_lon[n_out] = p_lon[s]
            out_lat[n_out] = p_lat[s]
            out_z[n_out] = p_z[s]
            for ip in range(n_props):
                out_props[n_out, ip] = p_props[s, ip]
            n_out += 1

            # Unlink slot s from particle i's list
            prev = -1
            cur = int(head[i])
            while cur != -1:
                if cur == s:
                    if prev == -1:
                        head[i] = nxt[cur]
                    else:
                        nxt[prev] = nxt[cur]
                    nxt[cur] = -1
                    break
                prev = cur
                cur = int(nxt[cur])
            p_particle[s] = -1
            free_stack[free_top] = s
            free_top += 1
    pool_meta[0] = free_top
    return n_out


@njit(parallel=True, cache=True)
def _scan_pending_count_kernel(
    scan_limit, g_end, hold_T_steps,
    p_particle, p_hold, p_g, p_frac, chunk_counts,
):  # pragma: no cover
    n_threads = chunk_counts.shape[0]
    chunk = (scan_limit + n_threads - 1) // n_threads
    for t in prange(n_threads):
        lo = t * chunk
        hi = lo + chunk
        if hi > scan_limit:
            hi = scan_limit
        cnt = np.int64(0)
        for s in range(lo, hi):
            if p_particle[s] >= 0:
                hh = int(p_hold[s])
                if _elapsed_jit(p_g[s], p_frac[s], g_end, 0.0) >= hold_T_steps[hh]:
                    cnt += 1
        chunk_counts[t] = cnt


@njit(parallel=True, cache=True)
def _scan_pending_collect_kernel(
    scan_limit, g_end, hold_T_steps,
    p_particle, p_hold, p_g, p_frac, offsets, out_slots,
):  # pragma: no cover
    n_threads = offsets.shape[0] - 1
    chunk = (scan_limit + n_threads - 1) // n_threads
    for t in prange(n_threads):
        lo = t * chunk
        hi = lo + chunk
        if hi > scan_limit:
            hi = scan_limit
        pos = offsets[t]
        end = offsets[t + 1]
        if pos == end:
            continue
        for s in range(lo, hi):
            if p_particle[s] >= 0:
                hh = int(p_hold[s])
                if _elapsed_jit(p_g[s], p_frac[s], g_end, 0.0) >= hold_T_steps[hh]:
                    out_slots[pos] = np.int32(s)
                    pos += 1


@njit(cache=True)
def _unlink_pending_slots(
    exp_slots,
    p_particle, p_field, p_level, p_hold, p_direction, p_g, p_frac, p_ordinal,
    p_lon, p_lat, p_z, p_props,
    head, nxt, free_stack, pool_meta,
    out_part, out_field, out_level, out_hold, out_dir, out_g, out_frac, out_ord,
    out_lon, out_lat, out_z, out_props,
):  # pragma: no cover
    free_top = int(pool_meta[0])
    n_props = p_props.shape[1]
    for n_out in range(exp_slots.shape[0]):
        s = int(exp_slots[n_out])
        i = int(p_particle[s])
        out_part[n_out] = i
        out_field[n_out] = p_field[s]
        out_level[n_out] = p_level[s]
        out_hold[n_out] = p_hold[s]
        out_dir[n_out] = p_direction[s]
        out_g[n_out] = p_g[s]
        out_frac[n_out] = p_frac[s]
        out_ord[n_out] = p_ordinal[s]
        out_lon[n_out] = p_lon[s]
        out_lat[n_out] = p_lat[s]
        out_z[n_out] = p_z[s]
        for ip in range(n_props):
            out_props[n_out, ip] = p_props[s, ip]
        prev = -1
        cur = int(head[i])
        while cur != -1:
            if cur == s:
                if prev == -1:
                    head[i] = nxt[cur]
                else:
                    nxt[prev] = nxt[cur]
                nxt[cur] = -1
                break
            prev = cur
            cur = int(nxt[cur])
        p_particle[s] = -1
        free_stack[free_top] = s
        free_top += 1
    pool_meta[0] = free_top


@njit(parallel=True, cache=True)
def _fe_scan_all_entries_count(vals, vals_all, eligible, band_2d, t_counts):  # pragma: no cover
    """Tiled single-pass scan across all entries counting eligible band changes."""
    n = eligible.shape[0]
    n_e = vals_all.shape[0]
    nv = vals.shape[0]
    n_threads = t_counts.shape[0]
    chunk = (n + n_threads - 1) // n_threads
    for t in prange(n_threads):
        lo = t * chunk
        hi = lo + chunk
        if hi > n:
            hi = n
        for e in range(n_e):
            t_counts[t, e] = 0
        for i0 in range(lo, hi, 256):
            i1 = i0 + 256
            if i1 > hi:
                i1 = hi
            for e in range(n_e):
                cnt = np.int64(0)
                for i in range(i0, i1):
                    if not eligible[i]:
                        continue
                    x = vals_all[e, i]
                    if not math.isfinite(x):
                        b1 = np.int16(-1)
                    else:
                        l_i = 0
                        h_i = nv
                        while l_i < h_i:
                            mid = (l_i + h_i) >> 1
                            if vals[mid] <= x:
                                l_i = mid + 1
                            else:
                                h_i = mid
                        b1 = np.int16(l_i)
                    if band_2d[i, e] != b1:
                        cnt += 1
                t_counts[t, e] += cnt


@njit(parallel=True, cache=True)
def _fe_collect_entry_changed(
    vals, vals_row, eligible, band_2d, e, offsets, out_idx, out_f1, out_b1,
):  # pragma: no cover
    """Collect compact particle indices, F1 and B1 where entry ``e`` changed band."""
    n = eligible.shape[0]
    nv = vals.shape[0]
    n_threads = offsets.shape[0] - 1
    chunk = (n + n_threads - 1) // n_threads
    for t in prange(n_threads):
        lo = t * chunk
        hi = lo + chunk
        if hi > n:
            hi = n
        pos = offsets[t]
        if pos == offsets[t + 1]:
            continue
        for i in range(lo, hi):
            if not eligible[i]:
                continue
            x = vals_row[i]
            if not math.isfinite(x):
                b1 = np.int16(-1)
            else:
                l_i = 0
                h_i = nv
                while l_i < h_i:
                    mid = (l_i + h_i) >> 1
                    if vals[mid] <= x:
                        l_i = mid + 1
                    else:
                        h_i = mid
                b1 = np.int16(l_i)
            if band_2d[i, e] != b1:
                out_idx[pos] = np.int64(i)
                out_f1[pos] = x
                out_b1[pos] = b1
                pos += 1


@njit(parallel=True, cache=True)
def _event_property_kernel(x0, x1, frac, out):  # pragma: no cover
    n = frac.shape[0]
    for i in prange(n):
        f = frac[i]
        if f == 0.0:
            out[i] = x0[i]
        elif f == 1.0:
            out[i] = x1[i]
        else:
            out[i] = x0[i] + f * (x1[i] - x0[i])


@njit(parallel=True, cache=True)
def _x_ext_update_kernel(f1_rows, entries, eligible, level_vals, x_ext):  # pragma: no cover
    """``x_ext[i, entries[r], k] = max(x_ext, |f1_rows[r, i] - level_vals[k]|)`` for
    eligible ``i`` with finite ``f1_rows[r, i]``."""
    n = eligible.shape[0]
    n_r = f1_rows.shape[0]
    n_k = level_vals.shape[0]
    for i in prange(n):
        if not eligible[i]:
            continue
        for r in range(n_r):
            x = f1_rows[r, i]
            if not math.isfinite(x):
                continue
            e = entries[r]
            for k in range(n_k):
                d = abs(x - level_vals[k])
                if d > x_ext[i, e, k]:
                    x_ext[i, e, k] = d


def _x_ext_update(f1_rows: np.ndarray, entries: np.ndarray, eligible: np.ndarray,
                  level_vals: np.ndarray, x_ext: np.ndarray) -> None:
    """Raise the running largest offset ``x_ext`` (P, E, K) by the step-end values.

    For each row ``r`` of ``f1_rows`` (entry ``entries[r]``) and every
    eligible particle with a finite value: ``x_ext[i, e, k] = max(x_ext[i, e,
    k], |F1 - level_k|)``.  Exact in both code paths (a maximum of absolute
    differences).
    """
    if HAS_NUMBA:
        _x_ext_update_kernel(np.ascontiguousarray(f1_rows, dtype=np.float64),
                             np.ascontiguousarray(entries, dtype=np.int64),
                             np.ascontiguousarray(eligible, dtype=np.bool_),
                             level_vals, x_ext)
        return
    for r in range(f1_rows.shape[0]):
        f1 = f1_rows[r]
        idx = np.flatnonzero(eligible & np.isfinite(f1))
        if idx.size == 0:
            continue
        e = int(entries[r])
        d = np.abs(f1[idx][:, None] - level_vals[None, :])
        x_ext[idx, e, :] = np.maximum(x_ext[idx, e, :], d)


@njit(cache=True)
def _home_filter_kernel(home, home_index, part, entry, level, hold, direction, fwd,
                        keep):  # pragma: no cover
    """Serial home filter over events in their order (see :func:`_home_filter`);
    a home of -1 keeps the event and sets it."""
    for i in range(part.shape[0]):
        hi = home_index[hold[i]]
        if hi < 0:
            keep[i] = True
            continue
        side = 1 if (direction[i] == 0) == fwd else 0
        p = part[i]
        e = entry[i]
        k = level[i]
        if home[p, e, k, hi] == side:
            keep[i] = False
        else:
            keep[i] = True
            home[p, e, k, hi] = side


def _home_filter(home: np.ndarray, home_index: np.ndarray, part: np.ndarray,
                 entry: np.ndarray, level: np.ndarray, hold: np.ndarray,
                 direction: np.ndarray, fwd: bool) -> np.ndarray:
    """Keep mask of confirmed events under the home rule, updating ``home``.

    Events are processed in the given order.  The side of an event's interval
    is above (1) exactly when ``(direction == 0) == fwd``, else below (0).  An
    event of a home hold (``home_index[hold] >= 0``) is kept when that side
    differs from ``home[part, entry, level, home_index[hold]]``, and a kept
    event sets ``home`` to its side; events of other holds are kept.

    Parameters
    ----------
    home : ndarray of int8, shape (P, E, K, H_home)
        -1 unknown, 0 below, 1 above; updated in place.
    home_index : ndarray of int64, shape (H,)
        The position of each hold among the home holds, -1 for other holds.
    part, entry, level, hold, direction : ndarray
        The events (local particle, field entry, level, hold, physical direction).
    fwd : bool
        True in a forward run.

    Returns
    -------
    ndarray of bool
        True for a kept event.
    """
    n = int(part.size)
    keep = np.empty(n, dtype=np.bool_)
    if n == 0:
        return keep
    part = np.ascontiguousarray(part, dtype=np.int64)
    entry = np.ascontiguousarray(entry, dtype=np.int64)
    level = np.ascontiguousarray(level, dtype=np.int64)
    hold = np.ascontiguousarray(hold, dtype=np.int64)
    direction = np.ascontiguousarray(direction, dtype=np.int64)
    if HAS_NUMBA:
        _home_filter_kernel(home, home_index, part, entry, level, hold, direction,
                            bool(fwd), keep)
        return keep
    for i in range(n):
        hi = int(home_index[hold[i]])
        if hi < 0:
            keep[i] = True
            continue
        side = 1 if (int(direction[i]) == 0) == bool(fwd) else 0
        key = (int(part[i]), int(entry[i]), int(level[i]), hi)
        # a confirmed decision follows a start with a finite value, which set home
        assert home[key] >= 0, "a confirmed decision of a home hold with an unknown home"
        if int(home[key]) == side:
            keep[i] = False
        else:
            keep[i] = True
            home[key] = side
    return keep


@njit(parallel=True, cache=True)
def _classify_step_masks_kernel(
    g, release_step, s0, s1, lon0, lat0, z0, lon1, lat1, z1,
    has_sampled, sampled,
    is_release, eligible, is_resusp, is_beached, is_outside, need_f1,
    t_flags,
):  # pragma: no cover
    n = s0.shape[0]
    n_threads = t_flags.shape[0]
    chunk = (n + n_threads - 1) // n_threads
    for t in prange(n_threads):
        lo = t * chunk
        hi = lo + chunk
        if hi > n:
            hi = n
        f_rel = 0
        f_elig = 0
        f_res = 0
        f_nf1 = 0
        f_end = 0
        for i in range(lo, hi):
            a0 = s0[i]
            a1 = s1[i]
            rel = (release_step[i] == g) and (a0 == _ALIVE)
            res = (a0 == _BEACHED) and (a1 == _ALIVE)
            bea = (a0 == _ALIVE) and (a1 == _BEACHED)
            out = (a0 == _ALIVE) and (a1 == _OUTSIDE)
            el = False
            if a0 == _ALIVE and (a1 == _ALIVE or a1 == _BEACHED or a1 == _EXPIRED):
                el = (lon0[i] != lon1[i]) or (lat0[i] != lat1[i]) or (z0[i] != z1[i])
            nf1 = el or res or (has_sampled and sampled[i] and (bea or out))
            is_release[i] = rel
            eligible[i] = el
            is_resusp[i] = res
            is_beached[i] = bea
            is_outside[i] = out
            need_f1[i] = nf1
            if rel:
                f_rel = 1
            if el:
                f_elig = 1
            if res:
                f_res = 1
            if nf1:
                f_nf1 = 1
            if bea or out:
                f_end = 1
        t_flags[t, 0] = f_rel
        t_flags[t, 1] = f_elig
        t_flags[t, 2] = f_res
        t_flags[t, 3] = f_nf1
        if t_flags.shape[1] > 4:
            t_flags[t, 4] = f_end


@njit(parallel=True, cache=True)
def _changed_mask_kernel(
    eligible, band_col, b1, is_release, changed, need_f0_extra, t_flags,
):  # pragma: no cover
    n = eligible.shape[0]
    n_threads = t_flags.shape[0]
    chunk = (n + n_threads - 1) // n_threads
    for t in prange(n_threads):
        lo = t * chunk
        hi = lo + chunk
        if hi > n:
            hi = n
        any_chg = 0
        any_ext = 0
        for i in range(lo, hi):
            ch = eligible[i] and (band_col[i] != b1[i])
            ext = ch and (not is_release[i])
            changed[i] = ch
            need_f0_extra[i] = ext
            if ch:
                any_chg = 1
            if ext:
                any_ext = 1
        t_flags[t, 0] = any_chg
        t_flags[t, 1] = any_ext


# ---------------------------------------------------------------------------
# Helpers for FieldEvents
# ---------------------------------------------------------------------------

def _crossing_eligible(view: StepView) -> np.ndarray:
    """bool ``(P,)``: pre-step ALIVE, post-hook ALIVE, BEACHED or EXPIRED, and moved."""
    s1 = view.status1
    ok = (view.status0 == _ALIVE) & ((s1 == _ALIVE) | (s1 == _BEACHED) | (s1 == _EXPIRED))
    if ok.any():
        ok &= view.moved
    return ok


def _sel(mask: Optional[np.ndarray]):
    """An index selecting every element (``slice(None)``) when ``mask`` is
    None, else ``mask``."""
    return slice(None) if mask is None else mask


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
    x0 = np.ascontiguousarray(x0, dtype=np.float64)
    x1 = np.ascontiguousarray(x1, dtype=np.float64)
    frac = np.ascontiguousarray(frac, dtype=np.float64)
    if HAS_NUMBA and frac.size >= 1024:
        out = np.empty_like(frac, dtype=np.float64)
        _event_property_kernel(x0, x1, frac, out)
        return out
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


def _capacity_error(name: str, cap: int, pending_capacity: float, n_particles: int,
                    where: str, needed: int) -> ValueError:
    """Exact capacity refusal message for update() and restart resume."""
    req_hundredths = (int(needed) * 100 + int(n_particles) - 1) // max(int(n_particles), 1)
    req_cap = req_hundredths / 100.0
    return ValueError(
        f"statistics item {name!r}: the buffer of pending passes holds {int(cap)} records "
        f"(pending_capacity {float(pending_capacity):g} x {int(n_particles)} particles) and "
        f"{where} needs {int(needed)}; valid: resume from the last restart with "
        f"pending_capacity >= {req_cap:.2f} in this item")


# ---------------------------------------------------------------------------
# The item
# ---------------------------------------------------------------------------

@register_item("field_events")
class FieldEvents(Statistic):
    """Level-set crossings, holds decided in the run, and exploratory streams
    of a static lon-lat field.
    """

    window_rule = "event"
    table_row_dim = "pending"
    table_sort_key = ("particle", "field", "level", "hold")
    #: Read from the registered class by a merge (never from an instance); a
    #: table without ``log_instants`` has no ``x_g`` column.
    table_step_rules = {"g": "nonneg", "x_g": "nonneg"}

    def __init__(self, spec: ItemSpec, inputs: ResolvedInputs) -> None:
        super().__init__(spec, inputs)
        opts = spec.options
        self._field_name: str = str(opts["field"])
        self._field: FieldInput = inputs.fields[self._field_name]
        self._levels: Tuple[float, ...] = tuple(float(x) for x in opts["levels"])
        self._holds: Tuple[dict, ...] = tuple(opts.get("holds", ()))
        self._has_holds: bool = bool(self._holds)
        self._stream = opts.get("stream", False)
        self._log: bool = bool(opts.get("log", False))
        self._log_properties: Tuple[str, ...] = tuple(opts.get("log_properties", ()))
        self._pending_capacity: float = float(opts.get("pending_capacity", 1.0))
        self._label_per_entry: bool = bool(opts.get("label_per_entry", False))
        self._weighted: bool = bool(opts.get("weighted", False))
        self._labelled: bool = "label" in spec.by
        self._n_layers: int = (int(inputs.labels[spec.labels].n_layers)
                               if self._labelled else 1)

        self._has_logged_hold: bool = self._log and any(bool(h["log"]) for h in self._holds)
        self._has_pending_holds: bool = any(float(h["days"]) > 0.0 for h in self._holds)
        self._hold_props: Tuple[str, ...] = (
            self._log_properties if self._has_logged_hold else ())
        # The interval state (level crossing, running largest offset) of
        # ``log_instants`` and ``change_sums``
        self._log_instants: bool = bool(opts.get("log_instants", False))
        self._change_sums = opts.get("change_sums", False)
        self._track_x: bool = self._has_holds and (self._log_instants
                                                   or self._change_sums is not False)
        self._x_props: Tuple[str, ...] = self._log_properties if self._track_x else ()
        # ``change_sums``: the keys are known here; the properties and products
        # depend on the run's mode and are resolved in shapes(), accumulators_for()
        # and start()
        self._has_change: bool = self._has_holds and self._change_sums is not False
        self._change_by: Tuple[str, ...] = (tuple(self._change_sums["by"])
                                            if self._has_change else ())
        self._change: Optional[ChangePlan] = None
        self._change_stride: Dict[str, int] = {}
        # the properties sampled at the decisions: those of the rows of logged
        # holds (``log_instants``), every property with ``change_sums``
        self._dec_props: Tuple[str, ...] = (self._x_props if self._has_change
                                            else self._hold_props)

        self._ls: LevelSets = build_level_sets(self._levels, _item_offsets(opts))

        # Precompute value -> pair CSR and pair -> hold CSR
        n_vals = int(self._ls.values.size)
        n_pairs = int(self._ls.pair_value.size)
        v_counts = np.bincount(self._ls.pair_value.astype(np.int64), minlength=n_vals)
        self._val_pair_ptr = np.zeros(n_vals + 1, dtype=np.int32)
        np.cumsum(v_counts, out=self._val_pair_ptr[1:])

        n_holds = len(self._holds)
        self._hold_offset = np.array([float(h["offset"]) for h in self._holds], dtype=np.float64)
        self._hold_days = np.array([float(h["days"]) for h in self._holds], dtype=np.float64)
        self._hold_kind = tuple(str(h["hold"]) for h in self._holds)
        self._hold_candidate = tuple(str(h["candidate"]) for h in self._holds)
        self._hold_is_offset = np.array([k == "offset" for k in self._hold_kind], dtype=np.bool_)
        self._hold_cand_any = np.array([c == "any" for c in self._hold_candidate], dtype=np.bool_)
        self._hold_log = np.array([bool(h["log"]) for h in self._holds], dtype=np.bool_)
        # Home holds: run as side holds in the kernel, their confirmed decisions
        # filtered against the state ``home`` (P, E, K, H_home)
        self._hold_is_home = np.array([k == "home" for k in self._hold_kind], dtype=np.bool_)
        self._home_holds = np.flatnonzero(self._hold_is_home).astype(np.intp)
        self._home_index = np.full(n_holds, -1, dtype=np.int64)
        self._home_index[self._home_holds] = np.arange(self._home_holds.size, dtype=np.int64)
        self._has_home: bool = bool(self._home_holds.size)
        self._home: Optional[np.ndarray] = None
        self._done_dtype = np.uint8 if n_holds <= 8 else np.uint16
        self._bit_on = np.array([1 << h for h in range(n_holds)], dtype=self._done_dtype)
        all_ones = (1 << (8 if n_holds <= 8 else 16)) - 1
        self._bit_off = np.array([all_ones ^ (1 << h) for h in range(n_holds)],
                                 dtype=self._done_dtype)

        ph_ptr = np.zeros(n_pairs + 1, dtype=np.int32)
        ph_list: List[int] = []
        for pidx in range(n_pairs):
            d_p = float(self._ls.pair_offset[pidx])
            for h_idx in range(n_holds):
                if self._hold_offset[h_idx] == d_p:
                    ph_list.append(h_idx)
            ph_ptr[pidx + 1] = len(ph_list)
        self._pair_hold_ptr = ph_ptr
        self._pair_hold_idx = np.array(ph_list, dtype=np.int8)
        # Per-value upper bound on candidate/from_start passes in a single crossing
        val_hc = np.zeros(n_vals, dtype=np.int32)
        for vi in range(n_vals):
            total_h = 0
            for pidx in range(int(self._val_pair_ptr[vi]), int(self._val_pair_ptr[vi + 1])):
                total_h += int(ph_ptr[pidx + 1] - ph_ptr[pidx])
            val_hc[vi] = total_h
        self._val_hold_count = val_hc

        # Runtime state (allocated in start())
        self._ctx: Optional[RunContext] = None
        self._sampled: Optional[np.ndarray] = None
        self._val_rows: List[Dict[str, np.ndarray]] = []
        self._stat_rows: List[Dict[str, np.ndarray]] = []
        self._hold_rows: List[Dict[str, np.ndarray]] = []

        self._dims: Dict[str, Tuple[str, ...]] = {}
        self._stride: Dict[str, int] = {}
        self._unres_stride: Dict[str, int] = {}
        self._arrays: Dict[str, np.ndarray] = {}
        self._hold_T_steps: Optional[np.ndarray] = None

        self._band: Optional[np.ndarray] = None
        self._band_lo: Optional[np.ndarray] = None
        self._band_hi: Optional[np.ndarray] = None
        self._done: Optional[np.ndarray] = None
        self._pending_cap: int = 0
        self._p_particle: Optional[np.ndarray] = None
        self._p_field: Optional[np.ndarray] = None
        self._p_level: Optional[np.ndarray] = None
        self._p_hold: Optional[np.ndarray] = None
        self._p_direction: Optional[np.ndarray] = None
        self._p_g: Optional[np.ndarray] = None
        self._p_frac: Optional[np.ndarray] = None
        self._p_ordinal: Optional[np.ndarray] = None
        self._p_lon: Optional[np.ndarray] = None
        self._p_lat: Optional[np.ndarray] = None
        self._p_z: Optional[np.ndarray] = None
        self._p_props: Optional[np.ndarray] = None
        self._head: Optional[np.ndarray] = None
        self._nxt: Optional[np.ndarray] = None
        self._free_stack: Optional[np.ndarray] = None
        self._pool_meta: Optional[np.ndarray] = None

        # Interval state (P, E, K), allocated in start() only with ``_track_x``
        self._x_g: Optional[np.ndarray] = None
        self._x_frac: Optional[np.ndarray] = None
        self._x_lon: Optional[np.ndarray] = None
        self._x_lat: Optional[np.ndarray] = None
        self._x_z: Optional[np.ndarray] = None
        self._x_ext: Optional[np.ndarray] = None
        self._x_prop: Optional[np.ndarray] = None          # (n_props, P, E, K)
        self._level_vals: np.ndarray = self._ls.values[self._ls.level_value.astype(np.int64)]

    # -- contract metadata -------------------------------------------------

    def sample_needs(self) -> Tuple[FrozenSet[str], bool]:
        """The row properties when any stream carries ``log_properties``, and
        with the interval state (``log_instants`` or ``change_sums``)."""
        if self._log_properties and (self._stream is not False or self._has_logged_hold
                                     or self._track_x):
            return frozenset(self._log_properties), True
        return frozenset(), False

    def window_lookback_steps(self, clock: StatsClock) -> int:
        """``ceil(max(hold.days) * 86400 / clock.dt)``, or 0 without positive holds."""
        if not self._has_pending_holds:
            return 0
        max_days = float(self._hold_days.max())
        return int(math.ceil(max_days * 86400.0 / float(clock.dt)))

    def _capacity_for(self, n_particles: int) -> int:
        if not self._has_pending_holds:
            return 0
        return int(math.ceil(self._pending_capacity * int(n_particles)))

    def interval_state_bytes_per_particle(self) -> int:
        """Bytes per particle of the interval state of ``log_instants`` and
        ``change_sums``: ``(48 + 8 * n_props) * E * K`` (``x_g``, ``x_frac``,
        ``x_lon``, ``x_lat``, ``x_z``, ``x_ext`` and one ``x_prop_<p>`` per
        ``log_properties`` name); 0 without either key."""
        if not self._track_x:
            return 0
        e = int(self._field.n_entries)
        k = len(self._levels)
        return (48 + 8 * len(self._x_props)) * e * k

    def home_state_bytes_per_particle(self) -> int:
        """Bytes per particle of the state ``home`` (int8, one per entry,
        level and home hold); 0 without a home hold."""
        if not self._has_home:
            return 0
        e = int(self._field.n_entries)
        k = len(self._levels)
        return e * k * int(self._home_holds.size)

    def state_bytes(self, n_particles: int) -> int:
        """Per-particle bands, done bits, pending buffer at capacity, the
        interval state (``log_instants``, ``change_sums``) and the state
        ``home`` (home holds); 0 without holds."""
        if not self._has_holds:
            return 0
        p = int(n_particles)
        e = int(self._field.n_entries)
        k = len(self._levels)
        bands = 6 * e * p
        done_b = int(np.dtype(self._done_dtype).itemsize) * e * k * p
        cap = self._capacity_for(p)
        rec_b = _PENDING_BASE_BYTES + 8 * len(self._hold_props)
        extra = (self.interval_state_bytes_per_particle()
                 + self.home_state_bytes_per_particle()) * p
        return bands + done_b + cap * rec_b + extra

    def state_bytes_per_particle(self) -> float:
        """Per-particle state rate in bytes (bands, done bits, pending buffer at
        configured capacity, the interval state and the state ``home``; 0
        without holds)."""
        if not self._has_holds:
            return 0.0
        e = int(self._field.n_entries)
        k = len(self._levels)
        bands = 6 * e
        done_b = int(np.dtype(self._done_dtype).itemsize) * e * k
        pend = (self._pending_capacity * (_PENDING_BASE_BYTES + 8 * len(self._hold_props))
                if self._has_pending_holds else 0.0)
        extra = self.interval_state_bytes_per_particle() + self.home_state_bytes_per_particle()
        return float(bands + done_b + extra) + float(pend)

    def scratch_bytes(self, n_particles: int) -> int:
        """Per-step ``F1`` scratch (``8 * E * P``) and, with holds, the pending
        buffer lookup (``4 * P + 8 * C``); with the interval state, the
        decision buffers' instant columns, ``(72 + 16 * n_props) * C``
        (``C`` the pending capacity)."""
        p = int(n_particles)
        e = int(self._field.n_entries)
        out = 8 * e * p
        if self._has_holds:
            out += 4 * p + 8 * self._capacity_for(p)
        if self._track_x:
            out += (72 + 16 * len(self._x_props)) * self._capacity_for(p)
        return out

    def generation_line(self) -> Optional[str]:
        """Pending-buffer status line printed after a generation commit."""
        if not self._has_holds or self._ctx is None or self._pool_meta is None:
            return None
        now = self._pending_cap - int(self._pool_meta[0])
        hw = int(self._pool_meta[1])
        return (f"    {self.name}: pending passes {now}, "
                f"high-water {hw} of {self._pending_cap}")

    def check_plan(self, clock: StatsClock, path: str) -> None:
        del clock
        if self._label_per_entry:
            lab = self.inputs.labels[self.spec.labels]
            check_label_per_entry(lab.n_layers, self._field.n_entries,
                                  self.spec.labels, self._field_name, path)

    def shapes(self, *, windows: Mapping[str, Windows],
               cohort_table: Optional[Dict[str, np.ndarray]], three_d: bool,
               track_reason: bool) -> Dict[str, Tuple[Tuple[str, ...], Tuple[int, ...]]]:
        del track_reason
        if not self._has_holds:
            return {}
        sp = self.spec
        base_ds = self._by_dims(sp.by, windows, cohort_table)
        dims, shape = base_ds
        unres_ds = (tuple(dims) + ("cause",), tuple(shape) + (len(self._unresolved_causes()),))
        if self._labelled and not self._label_per_entry:
            out_ds: Tuple[Tuple[str, ...], Tuple[int, ...]] = (("layer",), (self._n_layers,))
        else:
            out_ds = ((), ())
        out: Dict[str, Tuple[Tuple[str, ...], Tuple[int, ...]]] = {
            "count": base_ds,
            "failed": base_ds,
            "unresolved": unres_ds,
            "from_start": base_ds,
            "count_outside": out_ds,
            "failed_outside": out_ds,
            "unresolved_outside": out_ds,
            "from_start_outside": out_ds,
        }
        if self._weighted:
            for src, twin in _HOLD_TWINS:
                out[twin] = out[src]
        if self._has_home:
            # the returned decisions of home holds (0 for other holds)
            out["returned"] = base_ds
            out["returned_outside"] = out_ds
            if self._weighted:
                out["returned_weight"] = base_ds
                out["returned_outside_weight"] = out_ds
        if self._has_change:
            out.update(self._change_shapes(windows, cohort_table, three_d))
        return out

    def _by_dims(self, keys: Sequence[str], windows: Mapping[str, Windows],
                 cohort_table: Optional[Dict[str, np.ndarray]]
                 ) -> Tuple[Tuple[str, ...], Tuple[int, ...]]:
        """The dims and shape of an array binned by ``keys`` (a ``layer`` dim
        before ``label`` when ``label_per_entry`` is not set)."""
        sp, inp = self.spec, self.inputs
        dims: List[str] = []
        shape: List[int] = []
        for key in keys:
            if key == "hold":
                dims.append("hold")
                shape.append(len(self._holds))
            elif key == "field":
                dims.append("field")
                shape.append(int(self._field.n_entries))
            elif key == "level":
                dims.append("level")
                shape.append(len(self._levels))
            elif key == "direction":
                dims.append("direction")
                shape.append(2)
            elif key == "depth":
                dims.append("depth")
                shape.append(int(inp.depth_bins[sp.depth_bins].n))
            elif key == "label":
                lab = inp.labels[sp.labels]
                if self._label_per_entry:
                    dims.append("label")
                    shape.append(int(lab.n_labels))
                else:
                    dims += ["layer", "label"]
                    shape += [int(lab.n_layers), int(lab.n_labels)]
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
        return tuple(dims), tuple(shape)

    def _change_props_and_products(self, three_d: bool
                                   ) -> Tuple[Tuple[str, ...], Tuple[Tuple[str, str], ...]]:
        """The properties of ``change_sums`` (``log_properties``, then ``z`` in a
        3-D run) and its products (the configured pairs, or the square of every
        property)."""
        props = self._log_properties + (("z",) if three_d else ())
        given = self._change_sums.get("products")
        if given is None:
            products = tuple((p, p) for p in props)
        else:
            products = tuple((str(a), str(b)) for a, b in given)
        return props, products

    def _change_shapes(self, windows: Mapping[str, Windows],
                       cohort_table: Optional[Dict[str, np.ndarray]], three_d: bool
                       ) -> Dict[str, Tuple[Tuple[str, ...], Tuple[int, ...]]]:
        """The ``change_*`` arrays: the dims ``count`` would have for a ``by``
        equal to ``change_sums.by``; ``change_outside`` with a ``layer`` dim
        when that ``by`` holds ``label`` without ``label_per_entry``."""
        props, products = self._change_props_and_products(three_d)
        cds = self._by_dims(self._change_by, windows, cohort_table)
        if "label" in self._change_by and not self._label_per_entry:
            ods: Tuple[Tuple[str, ...], Tuple[int, ...]] = (("layer",), (self._n_layers,))
        else:
            ods = ((), ())
        out: Dict[str, Tuple[Tuple[str, ...], Tuple[int, ...]]] = {
            "change_n": cds, "change_invalid": cds, "change_beyond": cds}
        for p in props:
            out[f"change_sum_{p}"] = cds
        for a, b in products:
            out[f"change_sum_{a}__{b}"] = cds
        out["change_outside"] = ods
        if self._weighted:
            for name in ("change_n", "change_invalid", "change_beyond"):
                out[f"{name}_weight"] = cds
            out["change_outside_weight"] = ods
            for p in props:
                out[f"change_wsum_{p}"] = cds
            for a, b in products:
                out[f"change_wsum_{a}__{b}"] = cds
        return out

    def _hold_multiplicities(self) -> Tuple[int, int]:
        by = set(self.spec.by)
        mult = 1
        if "hold" not in by:
            mult *= len(self._holds)
        if "field" not in by:
            mult *= int(self._field.n_entries)
        if "level" not in by:
            mult *= len(self._levels)
        if "direction" not in by:
            mult *= 2
        if self._labelled and not self._label_per_entry:
            mult *= self._n_layers
        outside_mult = 2 * len(self._holds) * int(self._field.n_entries) * len(self._levels)
        return mult, outside_mult

    def _build_accumulators(self, weight_term: int, sb: Optional[int]) -> List[Accumulator]:
        if not self._has_holds:
            return []
        mult, omult = self._hold_multiplicities()
        accs: List[Accumulator] = [
            Accumulator("count", mult, 1, step_bound=sb),
            Accumulator("failed", mult, 1, step_bound=sb),
            Accumulator("unresolved", mult, 1, step_bound=sb),
            Accumulator("from_start", mult, 1, step_bound=sb),
            Accumulator("count_outside", omult, 1),
            Accumulator("failed_outside", omult, 1),
            Accumulator("unresolved_outside", omult, 1),
            Accumulator("from_start_outside", omult, 1),
        ]
        if self._weighted:
            wt = int(weight_term)
            for src, twin in _HOLD_TWINS:
                is_out = src.endswith("_outside")
                accs.append(Accumulator(twin, omult if is_out else mult, wt,
                                        step_bound=None if is_out else sb))
        if self._has_home:
            accs += [Accumulator("returned", mult, 1, step_bound=sb),
                     Accumulator("returned_outside", omult, 1)]
            if self._weighted:
                wt = int(weight_term)
                accs += [Accumulator("returned_weight", mult, wt, step_bound=sb),
                         Accumulator("returned_outside_weight", omult, wt)]
        return accs

    def _change_accumulators(self, weight_term: int, sb: Optional[int],
                             quantities: Optional[Mapping[str, Quantity]]) -> List[Accumulator]:
        """The accumulators of the ``change_*`` arrays: the counts always, the
        sums and products with the run's quantities (3-D iff ``z`` is one of
        them).  Multiplicity as for ``count`` over ``change_sums.by``;
        ``change_outside`` ``2 H E K`` over the scope's steps."""
        by = set(self._change_by)
        mult = 1
        if "hold" not in by:
            mult *= len(self._holds)
        if "field" not in by:
            mult *= int(self._field.n_entries)
        if "level" not in by:
            mult *= len(self._levels)
        if "direction" not in by:
            mult *= 2
        if "label" in by and not self._label_per_entry:
            mult *= self._n_layers
        omult = 2 * len(self._holds) * int(self._field.n_entries) * len(self._levels)
        wt = int(weight_term)
        accs: List[Accumulator] = [
            Accumulator("change_n", mult, 1, step_bound=sb),
            Accumulator("change_invalid", mult, 1, step_bound=sb),
            Accumulator("change_beyond", mult, 1, step_bound=sb),
            Accumulator("change_outside", omult, 1),
        ]
        if self._weighted:
            accs += [Accumulator("change_n_weight", mult, wt, step_bound=sb),
                     Accumulator("change_invalid_weight", mult, wt, step_bound=sb),
                     Accumulator("change_beyond_weight", mult, wt, step_bound=sb),
                     Accumulator("change_outside_weight", omult, wt)]
        if quantities is None:
            return accs
        props, products = self._change_props_and_products("z" in quantities)
        terms = [(f"sum_{p}", int(quantities[f"change_{p}"].i_max), (f"change_{p}",))
                 for p in props]
        terms += [(f"sum_{a}__{b}",
                   int(quantities[f"change_{a}"].i_max) * int(quantities[f"change_{b}"].i_max),
                   (f"change_{a}", f"change_{b}")) for a, b in products]
        for name, term, qs in terms:
            accs.append(Accumulator(f"change_{name}", mult, term, step_bound=sb, quantities=qs))
        if self._weighted:
            for name, term, qs in terms:
                accs.append(Accumulator(f"change_w{name}", mult, term * wt, step_bound=sb,
                                        quantities=qs))
        return accs

    def _step_bound(self, keys: Sequence[str], clock: StatsClock) -> Optional[int]:
        """The smallest step bound of the ``window`` and ``age`` keys among ``keys``."""
        sp = self.spec
        bounds: List[int] = []
        if "window" in keys and sp.window is not None:
            bounds.append(_clock.window_step_bound(self.inputs.window_specs[sp.window], clock))
        if "age" in keys and sp.age_bins is not None:
            bounds.append(_clock.age_step_bound(self.inputs.age_bins[sp.age_bins], clock.dt))
        return min(bounds) if bounds else None

    def accumulators(self, weight_term: int = 1) -> List[Accumulator]:
        accs = self._build_accumulators(weight_term, None)
        if self._has_change:
            accs += self._change_accumulators(weight_term, None, None)
        return accs

    def accumulators_for(self, weight_term: int, clock: StatsClock, scope_steps: int,
                         quantities: Mapping[str, Quantity]) -> List[Accumulator]:
        del scope_steps
        if not self._has_holds:
            return []
        sb = self._step_bound(self.spec.by, clock)
        accs = self._build_accumulators(weight_term, sb)
        if self._has_change:
            accs += self._change_accumulators(
                weight_term, self._step_bound(self._change_by, clock), quantities)
        return accs

    # -- lifecycle ---------------------------------------------------------

    def _expected_state_keys(self) -> List[str]:
        keys = ["band", "band_lo", "band_hi", "done"]
        keys += [f"pending_{col}" for col, _dt in PENDING_COLUMNS]
        keys += [f"pending_prop_{name}" for name in self._hold_props]
        keys += self._x_state_names()
        if self._has_home:
            keys.append("home")
        return keys

    def _x_state_names(self) -> List[str]:
        """The restart names of the interval state (empty without it)."""
        if not self._track_x:
            return []
        return (["x_g", "x_frac", "x_lon", "x_lat", "x_z", "x_ext"]
                + [f"x_prop_{name}" for name in self._x_props])

    def start(self, ctx: RunContext, state_in: Optional[Dict[str, np.ndarray]]) -> None:
        if self._label_per_entry:
            lab = self.inputs.labels[self.spec.labels]
            check_label_per_entry(lab.n_layers, self._field.n_entries,
                                  self.spec.labels, self._field_name,
                                  f"statistics item {self.name!r}")
        self._ctx = ctx
        self._val_rows = []
        self._stat_rows = []
        self._hold_rows = []
        n_p = int(ctx.n_particles)
        if self._stream is not False:
            gids = np.int64(ctx.particle_offset) + np.arange(n_p, dtype=np.int64)
            self._sampled = hash_sampled(
                PURPOSE_STREAM, self._stream["seed"], int(ctx.job), gids,
                float(self._stream["sample"]))
        else:
            self._sampled = np.zeros(n_p, dtype=np.bool_)

        if not self._has_holds:
            self._dims = {}
            self._arrays = {}
            return

        sh = self.shapes(windows=ctx.windows, cohort_table=ctx.cohort_table,
                         three_d=ctx.three_d, track_reason=ctx.track_reason)
        self._dims = {name: dims for name, (dims, _shape) in sh.items()}
        self._stride = dict(zip(sh["count"][0], _strides(sh["count"][1])))
        self._unres_stride = dict(zip(sh["unresolved"][0], _strides(sh["unresolved"][1])))
        if "group" in self.spec.by:
            _require_group(self.name, ctx)
        if "class" in self.spec.by:
            _require_hash_class(self.name, ctx)
        if self._weighted:
            _require_weight_q(self.name, ctx)
        self._arrays = {name: np.zeros(shape, dtype=np.int64)
                        for name, (_dims, shape) in sh.items()}
        self._hold_T_steps = self._hold_days * 86400.0 / float(ctx.clock.dt)
        if self._has_change:
            self._change = self._change_plan(ctx)
            self._change_stride = dict(zip(sh["change_n"][0], _strides(sh["change_n"][1])))

        e = int(self._field.n_entries)
        k = len(self._levels)
        cap = self._capacity_for(n_p)
        n_hp = len(self._hold_props)
        self._pending_cap = cap

        self._band = np.full((n_p, e), -1, dtype=np.int16)
        self._band_lo = np.full((n_p, e), -1, dtype=np.int16)
        self._band_hi = np.full((n_p, e), -1, dtype=np.int16)
        self._done = np.zeros((n_p, e, k), dtype=self._done_dtype)

        self._p_particle = np.full(cap, -1, dtype=np.int64)
        self._p_field = np.zeros(cap, dtype=np.int16)
        self._p_level = np.zeros(cap, dtype=np.int16)
        self._p_hold = np.zeros(cap, dtype=np.int8)
        self._p_direction = np.zeros(cap, dtype=np.int8)
        self._p_g = np.zeros(cap, dtype=np.int64)
        self._p_frac = np.zeros(cap, dtype=np.float64)
        self._p_ordinal = np.zeros(cap, dtype=np.int32)
        self._p_lon = np.zeros(cap, dtype=np.float64)
        self._p_lat = np.zeros(cap, dtype=np.float64)
        self._p_z = np.zeros(cap, dtype=np.float64)
        self._p_props = np.zeros((cap, n_hp), dtype=np.float64)

        self._head = np.full(n_p, -1, dtype=np.int32)
        self._nxt = np.full(cap, -1, dtype=np.int32)
        self._free_stack = np.arange(cap - 1, -1, -1, dtype=np.int32)
        self._pool_meta = np.array([cap, 0], dtype=np.int32)
        self._cand_ord: Optional[np.ndarray] = None

        if self._track_x:
            self._x_g = np.full((n_p, e, k), -1, dtype=np.int64)
            self._x_frac = np.full((n_p, e, k), np.nan, dtype=np.float64)
            self._x_lon = np.full((n_p, e, k), np.nan, dtype=np.float64)
            self._x_lat = np.full((n_p, e, k), np.nan, dtype=np.float64)
            self._x_z = np.full((n_p, e, k), np.nan, dtype=np.float64)
            self._x_ext = np.zeros((n_p, e, k), dtype=np.float64)
            self._x_prop = np.full((len(self._x_props), n_p, e, k), np.nan, dtype=np.float64)
        if self._has_home:
            self._home = np.full((n_p, e, k, int(self._home_holds.size)), -1, dtype=np.int8)

        if state_in is not None:
            self._load_state_in(ctx, state_in)

    def _load_state_in(self, ctx: RunContext, state_in: Dict[str, np.ndarray]) -> None:
        n_p = int(ctx.n_particles)
        e = int(self._field.n_entries)
        k = len(self._levels)
        h = len(self._holds)
        expected = self._expected_state_keys()
        for key in expected:
            if key not in state_in:
                raise ValueError(
                    f"statistics item {self.name!r}: the restart state has no {key!r}; "
                    f"valid: {', '.join(expected)}")
        for key, attr in (("band", "_band"), ("band_lo", "_band_lo"), ("band_hi", "_band_hi")):
            a = np.asarray(state_in[key])
            if a.shape != (n_p, e):
                raise ValueError(
                    f"statistics item {self.name!r}: the restart state's {key!r} has the shape "
                    f"{a.shape}; valid: {(n_p, e)} (particles, entries)")
            setattr(self, attr, np.array(a, dtype=np.int16, order="C"))
        d = np.asarray(state_in["done"])
        if d.shape != (n_p, e, k):
            raise ValueError(
                f"statistics item {self.name!r}: the restart state's 'done' has the shape "
                f"{d.shape}; valid: {(n_p, e, k)} (particles, entries, levels)")
        self._done = np.array(d, dtype=self._done_dtype, order="C")
        if self._track_x:
            self._load_x_state(state_in, (n_p, e, k))
        if self._has_home:
            hm = np.asarray(state_in["home"])
            want = (n_p, e, k, int(self._home_holds.size))
            if hm.shape != want:
                raise ValueError(
                    f"statistics item {self.name!r}: the restart state's 'home' has the shape "
                    f"{hm.shape}; valid: {want} (particles, entries, levels, home holds)")
            self._home = np.array(hm, dtype=np.int8, order="C")

        pend_keys = [f"pending_{col}" for col, _dt in PENDING_COLUMNS] + [
            f"pending_prop_{name}" for name in self._hold_props]
        lengths = {}
        for pk in pend_keys:
            pa = np.asarray(state_in[pk])
            if pa.ndim != 1:
                raise ValueError(
                    f"statistics item {self.name!r}: the restart state's {pk!r} has "
                    f"{pa.ndim} dims; valid: a 1-D pending array")
            lengths[pk] = int(pa.shape[0])
        if len(set(lengths.values())) != 1:
            raise ValueError(
                f"statistics item {self.name!r}: the restart's pending arrays have differing "
                f"lengths {lengths}; valid: one length for every pending array")
        n_pending = lengths["pending_particle"]
        if n_pending > self._pending_cap:
            raise _capacity_error(
                self.name, self._pending_cap, self._pending_capacity, n_p,
                "the restart", n_pending)
        if n_pending == 0:
            return

        gp = np.asarray(state_in["pending_particle"], dtype=np.int64)
        local_p = gp - np.int64(ctx.particle_offset)
        if np.any((local_p < 0) | (local_p >= n_p)):
            raise ValueError(
                f"statistics item {self.name!r}: the restart's pending passes belong to other "
                f"particles (expected global ids in "
                f"[{ctx.particle_offset}, {ctx.particle_offset + n_p}))")
        pf = np.asarray(state_in["pending_field"], dtype=np.int16)
        pl = np.asarray(state_in["pending_level"], dtype=np.int16)
        ph = np.asarray(state_in["pending_hold"], dtype=np.int8)
        if np.any((pf < 0) | (pf >= e)) or np.any((pl < 0) | (pl >= k)) or np.any((ph < 0) | (ph >= h)):
            raise ValueError(
                f"statistics item {self.name!r}: the restart's pending passes hold out-of-range "
                "field, level or hold indices")

        self._p_particle[:n_pending] = local_p
        self._p_field[:n_pending] = pf
        self._p_level[:n_pending] = pl
        self._p_hold[:n_pending] = ph
        self._p_direction[:n_pending] = np.asarray(state_in["pending_direction"], dtype=np.int8)
        self._p_g[:n_pending] = np.asarray(state_in["pending_g"], dtype=np.int64)
        self._p_frac[:n_pending] = np.asarray(state_in["pending_frac"], dtype=np.float64)
        self._p_ordinal[:n_pending] = np.asarray(state_in["pending_ordinal"], dtype=np.int32)
        self._p_lon[:n_pending] = np.asarray(state_in["pending_lon"], dtype=np.float64)
        self._p_lat[:n_pending] = np.asarray(state_in["pending_lat"], dtype=np.float64)
        self._p_z[:n_pending] = np.asarray(state_in["pending_z"], dtype=np.float64)
        for ip, name in enumerate(self._hold_props):
            self._p_props[:n_pending, ip] = np.asarray(
                state_in[f"pending_prop_{name}"], dtype=np.float64)

        # Rebuild lookup structures and free stack
        for s in range(n_pending):
            i = int(local_p[s])
            self._nxt[s] = self._head[i]
            self._head[i] = s
        free_top = self._pending_cap - n_pending
        if free_top > 0:
            self._free_stack[:free_top] = np.arange(
                self._pending_cap - 1, n_pending - 1, -1, dtype=np.int32)
        self._pool_meta[0] = free_top
        self._pool_meta[1] = n_pending

    def _load_x_state(self, state_in: Dict[str, np.ndarray],
                      shape: Tuple[int, int, int]) -> None:
        """The interval state from a restart, each array of the shape
        ``(particles, entries, levels)``."""
        def checked(key: str) -> np.ndarray:
            a = np.asarray(state_in[key])
            if a.shape != shape:
                raise ValueError(
                    f"statistics item {self.name!r}: the restart state's {key!r} has the shape "
                    f"{a.shape}; valid: {shape} (particles, entries, levels)")
            return a

        self._x_g = np.array(checked("x_g"), dtype=np.int64, order="C")
        for key, attr in (("x_frac", "_x_frac"), ("x_lon", "_x_lon"), ("x_lat", "_x_lat"),
                          ("x_z", "_x_z"), ("x_ext", "_x_ext")):
            setattr(self, attr, np.array(checked(key), dtype=np.float64, order="C"))
        for ip, name in enumerate(self._x_props):
            self._x_prop[ip] = checked(f"x_prop_{name}")

    def _require(self) -> RunContext:
        if self._ctx is None:
            raise RuntimeError(f"statistics item {self.name!r}: start() was not called")
        return self._ctx

    # -- streams -----------------------------------------------------------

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

    def _hold_columns(self) -> Dict[str, np.dtype]:
        cols = {c: np.dtype(dt) for c, dt in HOLD_COLUMNS}
        for name in self._hold_props:
            cols[f"prop_{name}"] = np.dtype(np.float64)
        if self._log_instants:
            for c, dt in HOLD_INSTANT_COLUMNS:
                cols[c] = np.dtype(dt)
            for name in self._hold_props:
                cols[f"x_prop_{name}"] = np.dtype(np.float64)
            for name in self._hold_props:
                cols[f"at_prop_{name}"] = np.dtype(np.float64)
        if self._has_home:
            cols["home_change"] = np.dtype(np.int8)
        return cols

    def streams(self) -> Dict[Optional[str], StreamSpec]:
        out: Dict[Optional[str], StreamSpec] = {}
        if self._has_logged_hold:
            steps = ("g", "at_g", "x_g") if self._log_instants else ("g", "at_g")
            out["holds"] = StreamSpec(self._hold_columns(), ("field", "level", "hold"), steps)
        if self._stream is not False:
            out["values"] = StreamSpec(self._value_columns(), ("field",), ("g",))
            out["status"] = StreamSpec(self._status_columns(), ("field",), ("g",))
        return out

    def take_stream_rows(self) -> Dict[Optional[str], Optional[Dict[str, np.ndarray]]]:
        out: Dict[Optional[str], Optional[Dict[str, np.ndarray]]] = {}
        if self._has_logged_hold:
            hchunks, self._hold_rows = self._hold_rows, []
            out["holds"] = _concat_rows(hchunks, self._hold_columns())
        if self._stream is not False:
            vchunks, self._val_rows = self._val_rows, []
            schunks, self._stat_rows = self._stat_rows, []
            out["values"] = _concat_rows(vchunks, self._value_columns())
            out["status"] = _concat_rows(schunks, self._status_columns())
        return out

    # -- binning and hold-row emission -------------------------------------

    def _bin_events(self, outcome: str, particle: np.ndarray, field: np.ndarray,
                    level: np.ndarray, hold: np.ndarray, direction: np.ndarray,
                    g_p: np.ndarray, frac_p: np.ndarray,
                    lon: np.ndarray, lat: np.ndarray, z: np.ndarray,
                    cause: Optional[np.ndarray] = None) -> None:
        n = int(particle.size)
        if n == 0:
            return
        ctx, sp, inp = self._ctx, self.spec, self.inputs
        st = self._unres_stride if outcome == "unresolved" else self._stride
        flat = np.zeros(n, dtype=np.int64)
        bad = np.zeros(n, dtype=bool)
        for key in sp.by:
            if key == "hold":
                idx = hold.astype(np.int64, copy=False)
            elif key == "field":
                idx = field.astype(np.int64, copy=False)
            elif key == "level":
                idx = level.astype(np.int64, copy=False)
            elif key == "direction":
                idx = direction.astype(np.int64, copy=False)
            elif key == "depth":
                idx = inp.depth_bins[sp.depth_bins].index(z).astype(np.int64, copy=False)
            elif key == "window":
                idx = ctx.windows[sp.window].index(
                    ctx.clock.time(g_p, frac_p)).astype(np.int64, copy=False)
            elif key == "cohort":
                idx = ctx.cohort[particle].astype(np.int64, copy=False)
            elif key == "group":
                idx = ctx.group[particle].astype(np.int64, copy=False)
            elif key == "class":
                idx = ctx.hash_class[particle].astype(np.int64, copy=False)
            elif key == "age":
                idx = inp.age_bins[sp.age_bins].index(
                    age_seconds(g_p, frac_p, ctx.release_step[particle], ctx.clock.dt)
                ).astype(np.int64, copy=False)
            elif key == "label":
                continue
            else:  # pragma: no cover
                raise ValueError(f"statistics item {self.name!r}: unexpected by key {key!r}")
            flat += idx * st[key]
            bad |= idx < 0
        if outcome == "unresolved":
            flat += cause.astype(np.int64, copy=False) * st["cause"]

        arr = self._arrays[outcome]
        out_name = f"{outcome}_outside"
        out_arr = self._arrays[out_name]
        w_name = "weight" if outcome == "count" else f"{outcome}_weight"
        w_out_name = f"{out_name}_weight"

        if not self._labelled:
            cidx = np.where(bad, -1, flat)
            oidx = np.where(bad, 0, -1).astype(np.int64)
            scatter_add(arr, cidx)
            scatter_add(out_arr, oidx)
            if self._weighted:
                q = ctx.weight_q[particle]
                scatter_add(self._arrays[w_name], cidx, q)
                scatter_add(self._arrays[w_out_name], oidx, q)
            return

        lab_def = inp.labels[sp.labels]
        cell = inp.grids[lab_def.grid].cell_of(lon, lat)
        all_labs = lab_def.at(cell)                                # int32 (L, n)
        if self._label_per_entry:
            ev_lab = all_labs[field.astype(np.intp), np.arange(n, dtype=np.intp)].astype(np.int64)
            bad_e = bad | (ev_lab < 0)
            cidx = np.where(bad_e, -1, flat + ev_lab * st["label"])
            oidx = np.where(bad_e, 0, -1).astype(np.int64)
            scatter_add(arr, cidx)
            scatter_add(out_arr, oidx)
            if self._weighted:
                q = ctx.weight_q[particle]
                scatter_add(self._arrays[w_name], cidx, q)
                scatter_add(self._arrays[w_out_name], oidx, q)
            return

        labs64 = all_labs.astype(np.int64)
        layer = np.arange(labs64.shape[0], dtype=np.int64)[:, None]
        bad_l = bad[None, :] | (labs64 < 0)
        cidx_l = np.where(bad_l, -1, flat[None, :] + layer * st["layer"] + labs64 * st["label"])
        oidx_l = np.where(bad_l, layer, -1)
        scatter_add(arr, cidx_l.reshape(-1))
        scatter_add(out_arr, oidx_l.reshape(-1))
        if self._weighted:
            q = ctx.weight_q[particle]
            _scatter_weights(self._arrays[w_name], cidx_l, q)
            _scatter_weights(self._arrays[w_out_name], oidx_l, q)

    def _emit_hold_rows(self, particle: np.ndarray, field: np.ndarray, level: np.ndarray,
                        hold: np.ndarray, g_p: np.ndarray, frac_p: np.ndarray,
                        ordinal: np.ndarray, direction: np.ndarray, kind: np.ndarray,
                        at_g: np.ndarray, at_frac: np.ndarray,
                        lon: np.ndarray, lat: np.ndarray, z: np.ndarray,
                        props: Optional[np.ndarray],
                        instants: Optional[Dict[str, np.ndarray]] = None,
                        kept: Optional[np.ndarray] = None) -> None:
        """Rows of the logged holds among the events; ``kept`` (with a home
        hold): True for a confirmed event the home rule kept (None: none)."""
        if not self._has_logged_hold or particle.size == 0:
            return
        keep = self._hold_log[hold]
        if not keep.any():
            return
        home_change = None
        if self._has_home:
            k1 = (np.zeros(particle.size, dtype=np.int8) if kept is None
                  else kept.astype(np.int8))
            home_change = np.where(self._hold_is_home[hold], k1, np.int8(-1)).astype(np.int8)
        if not keep.all():
            if instants is not None:
                instants = {c: a[keep] for c, a in instants.items()}
            if home_change is not None:
                home_change = home_change[keep]
            particle = particle[keep]
            field = field[keep]
            level = level[keep]
            hold = hold[keep]
            g_p = g_p[keep]
            frac_p = frac_p[keep]
            ordinal = ordinal[keep]
            direction = direction[keep]
            kind = kind[keep]
            at_g = at_g[keep]
            at_frac = at_frac[keep]
            lon = lon[keep]
            lat = lat[keep]
            z = z[keep]
            if props is not None:
                props = props[keep]
        offset = np.int64(self._ctx.particle_offset)
        row: Dict[str, np.ndarray] = {
            "particle": particle + offset,
            "field": field.astype(np.int16, copy=False),
            "level": level.astype(np.int16, copy=False),
            "hold": hold.astype(np.int8, copy=False),
            "g": g_p.astype(np.int64, copy=False),
            "frac": frac_p.astype(np.float64, copy=False),
            "ordinal": ordinal.astype(np.int32, copy=False),
            "direction": direction.astype(np.int8, copy=False),
            "kind": kind.astype(np.int8, copy=False),
            "at_g": at_g.astype(np.int64, copy=False),
            "at_frac": at_frac.astype(np.float64, copy=False),
            "lon": lon.astype(np.float64, copy=False),
            "lat": lat.astype(np.float64, copy=False),
            "z": z.astype(np.float64, copy=False),
        }
        for ip, name in enumerate(self._hold_props):
            row[f"prop_{name}"] = props[:, ip].astype(np.float64, copy=False)
        if instants is not None:
            row.update(instants)
        if home_change is not None:
            row["home_change"] = home_change
        self._hold_rows.append(row)

    # -- change sums ---------------------------------------------------------

    def _change_plan(self, ctx: RunContext) -> ChangePlan:
        """The properties, quanta, bounds and products of ``change_sums`` for the
        run of ``ctx`` (its mode and its resolved quantities)."""
        props, products = self._change_props_and_products(bool(ctx.three_d))
        Q = ctx.quantities
        missing = [n for p in props for n in (p, f"change_{p}") if n not in Q]
        if missing:
            raise ValueError(f"statistics item {self.name!r}: RunContext.quantities lacks "
                             f"{', '.join(missing)}")
        index = {p: j for j, p in enumerate(props)}
        return ChangePlan(
            props=props,
            quanta=np.array([float(Q[p].quantum) for p in props], dtype=np.float64),
            i_max=np.array([float(Q[f"change_{p}"].i_max) for p in props], dtype=np.float64),
            by=self._change_by,
            products=products,
            prod_a=np.array([index[a] for a, _ in products], dtype=np.intp),
            prod_b=np.array([index[b] for _, b in products], dtype=np.intp),
        )

    def _change_x(self, particle: np.ndarray, field: np.ndarray,
                  level: np.ndarray) -> np.ndarray:
        """``(n, n_props)``: each property at the level crossing of the interval
        of each (particle, field, level), from the interval state (``x_z`` for
        ``z``, ``x_prop_<p>`` else)."""
        plan = self._change
        p = particle.astype(np.intp, copy=False)
        f = field.astype(np.intp, copy=False)
        lv = level.astype(np.intp, copy=False)
        out = np.empty((particle.size, len(plan.props)), dtype=np.float64)
        for j, name in enumerate(plan.props):
            if name == "z":
                out[:, j] = self._x_z[p, f, lv]
            else:
                out[:, j] = self._x_prop[self._x_props.index(name), p, f, lv]
        return out

    def _change_at(self, particle: np.ndarray, at_frac: np.ndarray, at_z: np.ndarray,
                   x0: Optional[Dict[str, np.ndarray]],
                   x1: Optional[Dict[str, np.ndarray]]) -> np.ndarray:
        """``(n, n_props)``: each property at the decision ``(g, at_frac)``:
        :func:`_event_property` of the step's samples ``x0`` / ``x1`` (NaN
        without samples), ``at_z`` for ``z``."""
        plan = self._change
        out = np.empty((particle.size, len(plan.props)), dtype=np.float64)
        for j, name in enumerate(plan.props):
            if name == "z":
                out[:, j] = at_z
            elif x0 is None:
                out[:, j] = np.nan
            else:
                out[:, j] = _event_property(x0[name][particle], x1[name][particle], at_frac)
        return out

    def _change_index(self, particle: np.ndarray, field: np.ndarray, level: np.ndarray,
                      hold: np.ndarray, direction: np.ndarray, g_p: np.ndarray,
                      frac_p: np.ndarray, z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """The flat index of each event in the ``change_*`` arrays over the
        keys of ``change_sums.by`` other than ``label``, and whether a key is
        outside its bins (the keys of ``count`` at the pass)."""
        ctx, sp, inp = self._ctx, self.spec, self.inputs
        st = self._change_stride
        n = int(particle.size)
        flat = np.zeros(n, dtype=np.int64)
        bad = np.zeros(n, dtype=bool)
        for key in self._change_by:
            if key == "hold":
                idx = hold.astype(np.int64, copy=False)
            elif key == "field":
                idx = field.astype(np.int64, copy=False)
            elif key == "level":
                idx = level.astype(np.int64, copy=False)
            elif key == "direction":
                idx = direction.astype(np.int64, copy=False)
            elif key == "depth":
                idx = inp.depth_bins[sp.depth_bins].index(z).astype(np.int64, copy=False)
            elif key == "window":
                idx = ctx.windows[sp.window].index(
                    ctx.clock.time(g_p, frac_p)).astype(np.int64, copy=False)
            elif key == "cohort":
                idx = ctx.cohort[particle].astype(np.int64, copy=False)
            elif key == "group":
                idx = ctx.group[particle].astype(np.int64, copy=False)
            elif key == "class":
                idx = ctx.hash_class[particle].astype(np.int64, copy=False)
            elif key == "age":
                idx = inp.age_bins[sp.age_bins].index(
                    age_seconds(g_p, frac_p, ctx.release_step[particle], ctx.clock.dt)
                ).astype(np.int64, copy=False)
            elif key == "label":
                continue
            else:  # pragma: no cover
                raise ValueError(f"statistics item {self.name!r}: unexpected by key {key!r}")
            flat += idx * st[key]
            bad |= idx < 0
        return flat, bad

    def _bin_changes(self, g: int, particle: np.ndarray, field: np.ndarray,
                     level: np.ndarray, hold: np.ndarray, direction: np.ndarray,
                     g_p: np.ndarray, frac_p: np.ndarray,
                     lon: np.ndarray, lat: np.ndarray, z: np.ndarray,
                     x_vals: np.ndarray, at_vals: np.ndarray) -> None:
        """Add confirmed events to the ``change_*`` arrays.

        Per property ``p`` (columns of ``x_vals`` at the level crossing and
        ``at_vals`` at the decision): ``dI = rint(at / q) - rint(x / q)`` in
        float64.  Validity is matched across the properties: an endpoint not
        finite makes the event invalid (whatever else); else a change above
        its bound, or an endpoint with ``|rint(x / q)| >= 2**53``, makes it
        beyond (under ``beyond_max: refuse`` the run stops at step ``g``);
        else it adds 1 to ``change_n``, ``dI`` to each sum and ``dI_a * dI_b``
        (int64) to each product.  Binned at the pass by ``change_sums.by``; an
        event with a key outside its bins adds to ``change_outside``.
        """
        n = int(particle.size)
        plan = self._change
        if n == 0 or plan is None:
            return
        ctx = self._ctx
        q = plan.quanta[None, :]
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            i0 = np.rint(x_vals / q)
            i1 = np.rint(at_vals / q)
            bad_p = ~(np.isfinite(x_vals) & np.isfinite(at_vals))
            big_p = ~bad_p & ((np.abs(i0) >= _EXACT_LIMIT) | (np.abs(i1) >= _EXACT_LIMIT)
                              | (np.abs(i1 - i0) > plan.i_max[None, :]))
            # invalid wins over beyond for the whole event
            bad = bad_p.any(axis=1)
            big = ~bad & big_p.any(axis=1)
            ok = ~bad & ~big
            d = np.where(ok[:, None], i1 - i0, 0.0).astype(np.int64)
        if big.any() and ctx.beyond_max == "refuse":
            k = int(np.flatnonzero(big)[0])
            j = int(np.flatnonzero(big_p[k])[0])
            name = f"change_{plan.props[j]}"
            qq = ctx.quantities[name]
            pid = int(ctx.particle_offset) + int(particle[k])
            val = float(at_vals[k, j] - x_vals[k, j])
            raise ValueError(
                f"statistics item {self.name!r}: quantity {name!r} = {val!r} at step {g} "
                f"(particle {pid}) is beyond its bound max = {qq.max!r} (i_max {qq.i_max}); "
                f"valid: a larger statistics.quantities.{name}.max, or "
                "statistics.beyond_max: count")

        flat, bad_k = self._change_index(particle, field, level, hold, direction,
                                         g_p, frac_p, z)
        arrs = self._arrays
        layered = "label" in plan.by and not self._label_per_entry
        if "label" in plan.by:
            lab_def = self.inputs.labels[self.spec.labels]
            cell = self.inputs.grids[lab_def.grid].cell_of(lon, lat)
            all_labs = lab_def.at(cell)                            # int32 (L, n)
        if layered:
            labs64 = all_labs.astype(np.int64)
            layer = np.arange(labs64.shape[0], dtype=np.int64)[:, None]
            out_l = bad_k[None, :] | (labs64 < 0)
            cidx = np.where(out_l, -1, flat[None, :] + layer * self._change_stride["layer"]
                            + labs64 * self._change_stride["label"])
            oidx = np.where(out_l, layer, -1)
        else:
            if "label" in plan.by:
                ev_lab = all_labs[field.astype(np.intp),
                                  np.arange(n, dtype=np.intp)].astype(np.int64)
                out_e = bad_k | (ev_lab < 0)
                cidx = np.where(out_e, -1, flat + ev_lab * self._change_stride["label"])
            else:
                out_e = bad_k
                cidx = np.where(out_e, -1, flat)
            oidx = np.where(out_e, 0, -1).astype(np.int64)

        def put(name: str, sel: Optional[np.ndarray], w: Optional[np.ndarray] = None) -> None:
            idx = cidx if sel is None else np.where(sel, cidx, -1)
            if w is not None:
                w = np.ascontiguousarray(w, dtype=np.int64)
            if layered:
                if w is None:
                    scatter_add(arrs[name], np.ascontiguousarray(idx.reshape(-1)))
                else:
                    _scatter_weights(arrs[name], idx, w)
            else:
                scatter_add(arrs[name], idx, w)

        put("change_n", ok)
        put("change_invalid", bad)
        put("change_beyond", big)
        for j, p in enumerate(plan.props):
            put(f"change_sum_{p}", ok, d[:, j])
        prods = d[:, plan.prod_a] * d[:, plan.prod_b]              # int64, within headroom
        for m, (a, b) in enumerate(plan.products):
            put(f"change_sum_{a}__{b}", ok, prods[:, m])
        if layered:
            scatter_add(arrs["change_outside"], np.ascontiguousarray(oidx.reshape(-1)))
        else:
            scatter_add(arrs["change_outside"], oidx)
        if self._weighted:
            wq = np.ascontiguousarray(ctx.weight_q[particle], dtype=np.int64)
            put("change_n_weight", ok, wq)
            put("change_invalid_weight", bad, wq)
            put("change_beyond_weight", big, wq)
            for j, p in enumerate(plan.props):
                put(f"change_wsum_{p}", ok, wq * d[:, j])
            for m, (a, b) in enumerate(plan.products):
                put(f"change_wsum_{a}__{b}", ok, wq * prods[:, m])
            if layered:
                _scatter_weights(arrs["change_outside_weight"], oidx, wq)
            else:
                scatter_add(arrs["change_outside_weight"], oidx, wq)

    # -- the home rule (hold: home) ------------------------------------------

    def _home_keep(self, particle: np.ndarray, field: np.ndarray, level: np.ndarray,
                   hold: np.ndarray, direction: np.ndarray) -> Optional[np.ndarray]:
        """The home rule over confirmed events in their order (see
        :func:`_home_filter`): True for a kept event; None without a home hold."""
        if not self._has_home:
            return None
        return _home_filter(self._home, self._home_index, particle, field, level, hold,
                            direction, self._ctx.clock.direction > 0)

    def _home_start(self, idx: np.ndarray, entry: int, band: np.ndarray) -> None:
        """At a start of particles ``idx`` with field band ``band`` on entry
        ``entry``: an unknown home takes the side of a finite value (band >= 0)
        at each level; a band of -1 leaves it unknown, a known home stays."""
        if not self._has_home or idx.size == 0:
            return
        band = np.asarray(band, dtype=np.int64)
        fin = band >= 0
        if not fin.any():
            return
        idx = np.asarray(idx, dtype=np.intp)[fin]
        side = (band[fin][:, None] > self._ls.level_value[None, :].astype(np.int64)
                ).astype(np.int8)                                     # (n, K)
        cur = self._home[idx, int(entry)]                             # (n, K, H_home)
        self._home[idx, int(entry)] = np.where(cur < 0, side[:, :, None], cur)

    # -- interval state (log_instants, change_sums) --------------------------

    def _x_reset(self, idx: np.ndarray, entry: Optional[int] = None) -> None:
        """Reset the interval state of particles ``idx`` (every entry when
        ``entry`` is None) at a start or an end."""
        if not self._track_x or idx.size == 0:
            return
        sel = (idx, slice(None)) if entry is None else (idx, int(entry))
        self._x_g[sel] = -1
        self._x_frac[sel] = np.nan
        self._x_lon[sel] = np.nan
        self._x_lat[sel] = np.nan
        self._x_z[sel] = np.nan
        self._x_ext[sel] = 0.0
        self._x_prop[(slice(None),) + sel] = np.nan

    def _x_gather(self, particle: np.ndarray, field: np.ndarray,
                  level: np.ndarray) -> Dict[str, np.ndarray]:
        """The crossing of the interval of each (particle, field, level) from
        the state: ``x_g``, ``x_frac``, ``x_lon``, ``x_lat``, ``x_z``,
        ``max_offset`` (the running ``x_ext``) and ``x_prop_<p>``."""
        p = particle.astype(np.intp, copy=False)
        f = field.astype(np.intp, copy=False)
        lv = level.astype(np.intp, copy=False)
        out: Dict[str, np.ndarray] = {
            "x_g": self._x_g[p, f, lv],
            "x_frac": self._x_frac[p, f, lv],
            "x_lon": self._x_lon[p, f, lv],
            "x_lat": self._x_lat[p, f, lv],
            "x_z": self._x_z[p, f, lv],
            "max_offset": self._x_ext[p, f, lv],
        }
        for ip, name in enumerate(self._x_props):
            out[f"x_prop_{name}"] = self._x_prop[ip, p, f, lv]
        return out

    def _x_fill(self, view: StepView, particle: np.ndarray, field: np.ndarray,
                level: np.ndarray, frac: np.ndarray,
                x0: Optional[Dict[str, np.ndarray]],
                x1: Optional[Dict[str, np.ndarray]]) -> None:
        """Fill positions and properties of the level crossings of the step
        (``x_g``, ``x_frac`` and ``x_ext`` are set by the crossing kernel)."""
        if particle.size == 0:
            return
        lon, lat, z = segment_points(
            view.lon0, view.lat0, view.z0, view.lon1, view.lat1, view.z1, particle, frac)
        p = particle.astype(np.intp, copy=False)
        f = field.astype(np.intp, copy=False)
        lv = level.astype(np.intp, copy=False)
        self._x_lon[p, f, lv] = lon
        self._x_lat[p, f, lv] = lat
        self._x_z[p, f, lv] = z
        for ip, name in enumerate(self._x_props):
            if x0 is None:
                self._x_prop[ip, p, f, lv] = np.nan
            else:
                self._x_prop[ip, p, f, lv] = _event_property(
                    x0[name][particle], x1[name][particle], frac)

    def _decision_instants(self, view: StepView, particle: np.ndarray, at_frac: np.ndarray,
                           x0: Optional[Dict[str, np.ndarray]],
                           x1: Optional[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
        """``at_lon``, ``at_lat``, ``at_z`` and ``at_prop_<p>`` at ``(g, at_frac)``
        of step ``g``: :func:`segment_points` and :func:`_event_property` of
        the step's start and end samples ``x0`` / ``x1`` (``(P,)`` per name)."""
        lon, lat, z = segment_points(
            view.lon0, view.lat0, view.z0, view.lon1, view.lat1, view.z1, particle, at_frac)
        out: Dict[str, np.ndarray] = {"at_lon": lon, "at_lat": lat, "at_z": z}
        for name in self._hold_props:
            if x0 is None:
                out[f"at_prop_{name}"] = np.full(particle.size, np.nan, dtype=np.float64)
            else:
                out[f"at_prop_{name}"] = _event_property(
                    x0[name][particle], x1[name][particle], at_frac)
        return out

    def _sample_decisions(self, view: StepView, particle: np.ndarray, hold: np.ndarray,
                          where: str, confirmed: Optional[np.ndarray] = None
                          ) -> Optional[Dict[str, np.ndarray]]:
        """Samples ``(P,)`` of the decision properties at ``where``: for the
        rows of logged holds among ``particle`` (``log_instants``) and, with
        ``change_sums``, for every confirmed event of every hold (``confirmed``,
        a mask over ``particle``; None: all of them).  None when there is
        nothing to sample."""
        if not self._dec_props:
            return None
        keep = (self._hold_log[hold] if self._log_instants
                else np.zeros(particle.size, dtype=bool))
        if self._has_change:
            keep = keep | (np.ones(particle.size, dtype=bool) if confirmed is None
                           else confirmed)
        if not keep.any():
            return None
        mask = np.zeros(int(self._ctx.n_particles), dtype=bool)
        mask[particle[keep]] = True
        return {name: view.sample(name, where, mask) for name in self._dec_props}

    # -- step update -------------------------------------------------------

    def _update_stream_only(self, view: StepView) -> None:
        ctx = self._ctx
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
        is_expired = (sampled & ((s0 == _ALIVE) | (s0 == _BEACHED)) & (s1 == _EXPIRED)
                      if self.expiry else None)

        need_f0 = is_release | eligible
        need_f1 = eligible | is_resusp | is_beached | is_outside
        if is_expired is not None:
            need_f1 = need_f1 | is_expired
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
            f1 = (view.field_end(self._field, e, need_f1) if has_f1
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
            if is_expired is not None:
                status_specs = status_specs + ((is_expired, 1.0, STATUS_EXPIRED, f1, False),)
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

        self._flush_stream_batches(
            view, g, v_parts, v_fields, v_vals, v_fracs, v_dirs, v_ords,
            s_parts, s_fields, s_fracs, s_kinds, s_reasons, s_fvals, None, None)

    def _flush_stream_batches(
        self, view: StepView, g: int,
        v_parts, v_fields, v_vals, v_fracs, v_dirs, v_ords,
        s_parts, s_fields, s_fracs, s_kinds, s_reasons, s_fvals,
        shared_x0: Optional[Dict[str, np.ndarray]],
        shared_x1: Optional[Dict[str, np.ndarray]],
    ) -> None:
        has_v = bool(v_parts)
        has_s = bool(s_parts)
        if not (has_v or has_s):
            return
        ctx = self._ctx
        n_particles = int(ctx.n_particles)
        n_entries = self._field.n_entries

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

        v_props: Dict[str, np.ndarray] = {}
        s_props: Dict[str, np.ndarray] = {}
        if self._log_properties:
            if shared_x0 is None:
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
                empty_nan = (None if (has_ns and has_ne)
                             else np.full(n_particles, np.nan, dtype=np.float64))
                for name in self._log_properties:
                    x0 = view.sample(name, "start", need_start) if has_ns else empty_nan
                    x1 = view.sample(name, "end", need_end) if has_ne else empty_nan
                    col = f"prop_{name}"
                    if has_v:
                        v_props[col] = _event_property(x0[vp], x1[vp], vfr)
                    if has_s:
                        s_props[col] = np.where(sfr == 0.0, x0[sp], x1[sp])
            else:
                for name in self._log_properties:
                    x0 = shared_x0[name]
                    x1 = shared_x1[name]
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

    def _close_slots(self, close_idx: np.ndarray, close_cause: np.ndarray,
                     entry_filter: int, eval_g: int, eval_f: float,
                     row_g: int, row_f: float, view: Optional[StepView] = None) -> None:
        if close_idx.size == 0 or self._pending_cap == 0:
            return
        n_live = self._pending_cap - int(self._pool_meta[0])
        if n_live <= 0:
            return
        cap_out = min(n_live, int(close_idx.size) * int(self._field.n_entries)
                      * len(self._levels) * len(self._holds))
        n_hp = len(self._hold_props)
        out_part = np.empty(cap_out, dtype=np.int64)
        out_field = np.empty(cap_out, dtype=np.int16)
        out_level = np.empty(cap_out, dtype=np.int16)
        out_hold = np.empty(cap_out, dtype=np.int8)
        out_dir = np.empty(cap_out, dtype=np.int8)
        out_g = np.empty(cap_out, dtype=np.int64)
        out_frac = np.empty(cap_out, dtype=np.float64)
        out_ord = np.empty(cap_out, dtype=np.int32)
        out_lon = np.empty(cap_out, dtype=np.float64)
        out_lat = np.empty(cap_out, dtype=np.float64)
        out_z = np.empty(cap_out, dtype=np.float64)
        out_props = np.empty((cap_out, n_hp), dtype=np.float64)
        out_conf = np.empty(cap_out, dtype=np.bool_)
        out_cause = np.empty(cap_out, dtype=np.int8)

        n_out = int(_close_pending_particles(
            close_idx, close_cause, entry_filter, int(eval_g), float(eval_f),
            self._hold_T_steps,
            self._p_particle, self._p_field, self._p_level, self._p_hold,
            self._p_direction, self._p_g, self._p_frac, self._p_ordinal,
            self._p_lon, self._p_lat, self._p_z, self._p_props,
            self._head, self._nxt, self._free_stack, self._pool_meta,
            out_part, out_field, out_level, out_hold, out_dir, out_g, out_frac, out_ord,
            out_lon, out_lat, out_z, out_props, out_conf, out_cause,
        ))
        if n_out == 0:
            return
        op = out_part[:n_out]
        of = out_field[:n_out]
        ol = out_level[:n_out]
        oh = out_hold[:n_out]
        od = out_dir[:n_out]
        og = out_g[:n_out]
        ofr = out_frac[:n_out]
        oo = out_ord[:n_out]
        olon = out_lon[:n_out]
        olat = out_lat[:n_out]
        oz = out_z[:n_out]
        opr = out_props[:n_out] if n_hp else None
        oc = out_conf[:n_out]
        oca = out_cause[:n_out]

        # the decision instant: (g, 0.0) at a gap (start samples), (g, 1.0) at a
        # stranding, an exit or an expiry (end samples)
        where = "start" if row_f == 0.0 else "end"
        # the home rule over the confirmed decisions: ``ok`` adds to count
        ok = oc
        if self._has_home and oc.any():
            ok = oc.copy()
            ok[oc] = self._home_keep(op[oc], of[oc], ol[oc], oh[oc], od[oc])
            ret = oc & ~ok
            if ret.any():
                self._bin_events("returned", op[ret], of[ret], ol[ret], oh[ret], od[ret],
                                 og[ret], ofr[ret], olon[ret], olat[ret], oz[ret])
        smp = None
        if (self._log_instants and self._has_logged_hold) or (self._has_change and ok.any()):
            smp = self._sample_decisions(view, op, oh, where, confirmed=ok)
        if ok.any():
            self._bin_events("count", op[ok], of[ok], ol[ok], oh[ok], od[ok],
                             og[ok], ofr[ok], olon[ok], olat[ok], oz[ok])
            if self._has_change:
                cp = op[ok]
                c_at = np.full(cp.size, row_f, dtype=np.float64)
                _, _, c_z = segment_points(
                    view.lon0, view.lat0, view.z0, view.lon1, view.lat1, view.z1, cp, c_at)
                self._bin_changes(
                    row_g, cp, of[ok], ol[ok], oh[ok], od[ok], og[ok], ofr[ok],
                    olon[ok], olat[ok], oz[ok], self._change_x(cp, of[ok], ol[ok]),
                    self._change_at(cp, c_at, c_z, smp, smp))
        un = ~oc
        if un.any():
            self._bin_events("unresolved", op[un], of[un], ol[un], oh[un], od[un],
                             og[un], ofr[un], olon[un], olat[un], oz[un], cause=oca[un])
        if self._has_logged_hold:
            kind = np.where(oc, HOLD_KIND_CONFIRMED, oca + 1).astype(np.int8)
            at_g_a = np.full(n_out, row_g, dtype=np.int64)
            at_f_a = np.full(n_out, row_f, dtype=np.float64)
            inst = None
            if self._log_instants:
                inst = self._x_gather(op, of, ol)
                inst.update(self._decision_instants(view, op, at_f_a, smp, smp))
            self._emit_hold_rows(op, of, ol, oh, og, ofr, oo, od, kind, at_g_a, at_f_a,
                                 olon, olat, oz, opr, inst, kept=ok)

    def _x_kernel_buffers(self, e: int, max_dec: int, max_pass: int,
                          n_ev: int) -> Tuple[np.ndarray, ...]:
        """The interval-state arguments of :func:`_process_entry_crossings`:
        ``x_g_e, x_frac_e, x_ext_e`` (views of entry ``e``), the decision buffers
        ``dec_xg, dec_xfrac, dec_xext``, ``imm_xext`` and the crossing buffers
        ``xc_part, xc_level, xc_frac``; all zero-length without the state."""
        if not self._track_x:
            z2i = np.empty((0, 0), dtype=np.int64)
            z2f = np.empty((0, 0), dtype=np.float64)
            zf = np.empty(0, dtype=np.float64)
            return (z2i, z2f, z2f, np.empty(0, dtype=np.int64), zf, zf, zf,
                    np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int16), zf)
        return (self._x_g[:, e, :], self._x_frac[:, e, :], self._x_ext[:, e, :],
                np.empty(max_dec, dtype=np.int64), np.empty(max_dec, dtype=np.float64),
                np.empty(max_dec, dtype=np.float64), np.empty(max_pass, dtype=np.float64),
                np.empty(n_ev, dtype=np.int64), np.empty(n_ev, dtype=np.int16),
                np.empty(n_ev, dtype=np.float64))

    def update(self, view: StepView) -> None:
        self._require()
        if not self._has_holds:
            self._update_stream_only(view)
            return

        ctx = self._ctx
        g = int(view.g)
        n_particles = int(ctx.n_particles)
        n_entries = int(self._field.n_entries)
        vals = self._ls.values
        fwd = ctx.clock.direction > 0
        s0, s1 = view.status0, view.status1

        has_stream = self._stream is not False
        sampled = self._sampled
        has_sampled = has_stream and bool(sampled.any())
        reason_arr = view.reason1

        if HAS_NUMBA and n_particles >= 2048:
            n_threads = max(1, int(get_num_threads()))
            is_release = np.empty(n_particles, dtype=np.bool_)
            eligible = np.empty(n_particles, dtype=np.bool_)
            is_resusp = np.empty(n_particles, dtype=np.bool_)
            is_beached = np.empty(n_particles, dtype=np.bool_)
            is_outside = np.empty(n_particles, dtype=np.bool_)
            need_f1 = np.empty(n_particles, dtype=np.bool_)
            t_step_flags = np.empty((n_threads, 5), dtype=np.int8)
            _classify_step_masks_kernel(
                g, ctx.release_step, s0, s1,
                view._prev.lon, view._prev.lat, view._prev.z,
                view._state.lon, view._state.lat, view._state.z,
                has_sampled, sampled,
                is_release, eligible, is_resusp, is_beached, is_outside, need_f1,
                t_step_flags,
            )
            has_rel = bool(t_step_flags[:, 0].any())
            has_elig = bool(t_step_flags[:, 1].any())
            has_resusp = bool(t_step_flags[:, 2].any())
            has_f1 = bool(t_step_flags[:, 3].any())
            has_ended = bool(t_step_flags[:, 4].any())
        else:
            is_release = (g == ctx.release_step) & (s0 == _ALIVE)
            eligible = _crossing_eligible(view)
            is_resusp = (s0 == _BEACHED) & (s1 == _ALIVE)
            is_beached = (s0 == _ALIVE) & (s1 == _BEACHED)
            is_outside = (s0 == _ALIVE) & (s1 == _OUTSIDE)
            has_rel = bool(is_release.any())
            has_elig = bool(eligible.any())
            has_resusp = bool(is_resusp.any())
            need_f1 = eligible | is_resusp
            if has_sampled:
                need_f1 = need_f1 | (sampled & (is_beached | is_outside))
            has_f1 = bool(need_f1.any())
            has_ended = bool(is_beached.any() or is_outside.any())
        # Expiry (time.max_age_days only): pre ALIVE or BEACHED, post EXPIRED.  The
        # closure of step 10 uses every such particle; the status rows the sampled ones.
        is_expired: Optional[np.ndarray] = None
        s_exp: Optional[np.ndarray] = None
        if self.expiry:
            is_expired = ((s0 == _ALIVE) | (s0 == _BEACHED)) & (s1 == _EXPIRED)
            if has_sampled:
                s_exp = is_expired & sampled
                if s_exp.any():
                    need_f1 = need_f1 | s_exp
                    has_f1 = True
        resusp_idx = np.flatnonzero(is_resusp).astype(np.int64) if has_resusp else None
        resusp_b1: List[np.ndarray] = []

        # Per-particle candidate pass ordinal across entries of step g (reused, zeroed sparsely)
        if self._cand_ord is None or self._cand_ord.shape[0] != n_particles:
            self._cand_ord = np.zeros(n_particles, dtype=np.int32)
        cand_ord = self._cand_ord
        touched_cand: List[np.ndarray] = []
        n_hp = len(self._hold_props)

        # Accumulators across entries for batch segment_points / property sampling
        new_slots_list: List[np.ndarray] = []
        imm_chunks: List[Tuple[np.ndarray, ...]] = []
        fs_chunks: List[Tuple[np.ndarray, ...]] = []
        dec_chunks: List[Tuple[np.ndarray, ...]] = []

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

        total_overflow = 0
        track_x = self._track_x
        # Level crossings reported by the kernel: (particle, entry, level, frac)
        xc_chunks: List[Tuple[np.ndarray, ...]] = []

        if HAS_NUMBA and n_particles >= 2048 and not has_rel and not has_sampled:
            if has_f1:
                vals_all = view.field_end_all(self._field, need_f1)
                if has_resusp:
                    for e in range(n_entries):
                        resusp_b1.append(band_of(vals, vals_all[e, resusp_idx]))
                if has_elig:
                    n_threads = max(1, int(get_num_threads()))
                    t_counts = np.empty((n_threads, n_entries), dtype=np.int64)
                    _fe_scan_all_entries_count(vals, vals_all, eligible, self._band, t_counts)
                    offsets = np.empty(n_threads + 1, dtype=np.int64)
                    offsets[0] = 0
                    for e in range(n_entries):
                        np.cumsum(t_counts[:, e], out=offsets[1:])
                        n_chg = int(offsets[n_threads])
                        if n_chg == 0:
                            continue
                        chg_idx = np.empty(n_chg, dtype=np.int64)
                        chg_f1 = np.empty(n_chg, dtype=np.float64)
                        chg_b1 = np.empty(n_chg, dtype=np.int16)
                        _fe_collect_entry_changed(
                            vals, vals_all[e], eligible, self._band, e,
                            offsets, chg_idx, chg_f1, chg_b1,
                        )
                        chg_f0 = self._field.at(e, view.lon0[chg_idx], view.lat0[chg_idx])
                        chg_b0 = band_of(vals, chg_f0)
                        ag_m = (chg_b0 < 0) & (chg_b1 >= 0)
                        gap_m = (chg_b0 >= 0) & (chg_b1 < 0)
                        cr_m = (chg_b0 >= 0) & (chg_b1 >= 0) & (chg_b0 != chg_b1)

                        # 4. after_gap
                        if ag_m.any():
                            ag_idx = chg_idx[ag_m]
                            ag_b1 = chg_b1[ag_m]
                            self._band[ag_idx, e] = ag_b1
                            self._band_lo[ag_idx, e] = ag_b1
                            self._band_hi[ag_idx, e] = ag_b1
                            self._done[ag_idx, e, :] = 0
                            self._x_reset(ag_idx, e)
                            self._home_start(ag_idx, e, ag_b1)

                        # 5. gap at (g, 0.0)
                        if gap_m.any():
                            g_idx = chg_idx[gap_m]
                            self._close_slots(
                                g_idx, np.full(g_idx.size, CAUSE_GAP, dtype=np.int8),
                                e, g, 0.0, g, 0.0, view)
                            self._band[g_idx, e] = -1
                            self._band_lo[g_idx, e] = -1
                            self._band_hi[g_idx, e] = -1
                            self._done[g_idx, e, :] = 0
                            self._x_reset(g_idx, e)

                        # 6. Crossings (compact recomputed F0 and F1)
                        if cr_m.any():
                            ev = step_events(vals, chg_f0, chg_f1, cr_m, b0=chg_b0, b1=chg_b1)
                            if ev.particle.size:
                                ev_part = chg_idx[ev.particle]
                                touched_cand.append(ev_part)
                                n_live = self._pending_cap - int(self._pool_meta[0])
                                max_pass = int(self._val_hold_count[ev.value].sum())
                                max_dec = max(n_live, 0)

                                dec_part = np.empty(max_dec, dtype=np.int64)
                                dec_field = np.empty(max_dec, dtype=np.int16)
                                dec_level = np.empty(max_dec, dtype=np.int16)
                                dec_hold = np.empty(max_dec, dtype=np.int8)
                                dec_dir = np.empty(max_dec, dtype=np.int8)
                                dec_g = np.empty(max_dec, dtype=np.int64)
                                dec_frac = np.empty(max_dec, dtype=np.float64)
                                dec_ord = np.empty(max_dec, dtype=np.int32)
                                dec_lon = np.empty(max_dec, dtype=np.float64)
                                dec_lat = np.empty(max_dec, dtype=np.float64)
                                dec_z = np.empty(max_dec, dtype=np.float64)
                                dec_props = np.empty((max_dec, n_hp), dtype=np.float64)
                                dec_at_frac = np.empty(max_dec, dtype=np.float64)
                                dec_conf = np.empty(max_dec, dtype=np.bool_)

                                imm_part = np.empty(max_pass, dtype=np.int64)
                                imm_level = np.empty(max_pass, dtype=np.int16)
                                imm_hold = np.empty(max_pass, dtype=np.int8)
                                imm_dir = np.empty(max_pass, dtype=np.int8)
                                imm_frac = np.empty(max_pass, dtype=np.float64)
                                imm_ord = np.empty(max_pass, dtype=np.int32)

                                fs_part = np.empty(max_pass, dtype=np.int64)
                                fs_level = np.empty(max_pass, dtype=np.int16)
                                fs_hold = np.empty(max_pass, dtype=np.int8)
                                fs_dir = np.empty(max_pass, dtype=np.int8)
                                fs_frac = np.empty(max_pass, dtype=np.float64)

                                new_sl = np.empty(max_pass, dtype=np.int32)
                                xk = self._x_kernel_buffers(e, max_dec, max_pass, int(ev.particle.size))

                                n_dec, n_imm, n_fs, n_new, ovf, n_xc = _process_entry_crossings(
                                    ev_part, ev.value, ev.frac, ev.rising,
                                    e, g, fwd,
                                    self._val_pair_ptr, self._ls.pair_level, self._ls.pair_sign,
                                    self._pair_hold_ptr, self._pair_hold_idx,
                                    self._ls.level_value, self._hold_T_steps,
                                    self._hold_is_offset, self._hold_cand_any,
                                    self._bit_on, self._bit_off,
                                    self._band_lo, self._band_hi, self._done, cand_ord,
                                    self._p_particle, self._p_field, self._p_level, self._p_hold,
                                    self._p_direction, self._p_g, self._p_frac, self._p_ordinal,
                                    self._p_lon, self._p_lat, self._p_z, self._p_props,
                                    self._head, self._nxt, self._free_stack, self._pool_meta,
                                    dec_part, dec_field, dec_level, dec_hold, dec_dir, dec_g, dec_frac,
                                    dec_ord, dec_lon, dec_lat, dec_z, dec_props, dec_at_frac, dec_conf,
                                    imm_part, imm_level, imm_hold, imm_dir, imm_frac, imm_ord,
                                    fs_part, fs_level, fs_hold, fs_dir, fs_frac,
                                    new_sl,
                                    track_x, self._hold_offset, *xk,
                                )
                                total_overflow += int(ovf)
                                if n_dec:
                                    dec_chunks.append((
                                        dec_part[:n_dec], dec_field[:n_dec], dec_level[:n_dec],
                                        dec_hold[:n_dec], dec_dir[:n_dec], dec_g[:n_dec], dec_frac[:n_dec],
                                        dec_ord[:n_dec], dec_lon[:n_dec], dec_lat[:n_dec], dec_z[:n_dec],
                                        dec_props[:n_dec], dec_at_frac[:n_dec], dec_conf[:n_dec],
                                        xk[3][:n_dec], xk[4][:n_dec], xk[5][:n_dec],
                                    ))
                                if n_imm:
                                    imm_chunks.append((
                                        imm_part[:n_imm], np.full(n_imm, e, dtype=np.int16),
                                        imm_level[:n_imm], imm_hold[:n_imm], imm_dir[:n_imm],
                                        imm_frac[:n_imm], imm_ord[:n_imm], xk[6][:n_imm],
                                    ))
                                if n_xc:
                                    xc_chunks.append((
                                        xk[7][:n_xc], np.full(n_xc, e, dtype=np.int16), xk[8][:n_xc], xk[9][:n_xc],
                                    ))
                                if n_fs:
                                    fs_chunks.append((
                                        fs_part[:n_fs], np.full(n_fs, e, dtype=np.int16),
                                        fs_level[:n_fs], fs_hold[:n_fs], fs_dir[:n_fs], fs_frac[:n_fs],
                                    ))
                                if n_new:
                                    new_slots_list.append(new_sl[:n_new])
                            cr_idx = chg_idx[cr_m]
                            self._band[cr_idx, e] = chg_b1[cr_m]
                    # Running largest offset: every eligible particle with a finite F1,
                    # whether or not its band changed (after every entry's crossings)
                    if track_x:
                        _x_ext_update(vals_all, np.arange(n_entries, dtype=np.int64),
                                      eligible, self._level_vals, self._x_ext)
        else:
            for e in range(n_entries):
                # 1. Release initialization at (r, 0)
                if has_rel:
                    f0 = self._field.at(e, view.lon0, view.lat0, is_release)
                    b0_rel = band_of(vals, f0)
                    self._band[is_release, e] = b0_rel[is_release]
                    self._band_lo[is_release, e] = b0_rel[is_release]
                    self._band_hi[is_release, e] = b0_rel[is_release]
                    self._done[is_release, e, :] = 0
                    if track_x:
                        self._x_reset(np.flatnonzero(is_release), e)
                    if self._has_home:
                        self._home_start(np.flatnonzero(is_release), e, b0_rel[is_release])
                else:
                    f0 = np.full(n_particles, np.nan, dtype=np.float64)

                # 2. Evaluate F1 once for eligible / resuspended (and streamed beached/outside)
                if has_f1:
                    f1 = view.field_end(self._field, e, need_f1)
                    b1 = band_of(vals, f1)
                else:
                    f1 = np.full(n_particles, np.nan, dtype=np.float64)
                    b1 = np.full(n_particles, -1, dtype=np.int16)

                if has_resusp:
                    resusp_b1.append(b1[resusp_idx].copy())

                # 3. Recompute F0 only where band changed among eligible particles
                if HAS_NUMBA and has_elig and n_particles >= 2048:
                    n_threads = max(1, int(get_num_threads()))
                    changed = np.empty(n_particles, dtype=np.bool_)
                    need_f0_extra = np.empty(n_particles, dtype=np.bool_)
                    chg_flags = np.empty((n_threads, 2), dtype=np.int8)
                    _changed_mask_kernel(
                        eligible, self._band[:, e], b1, is_release,
                        changed, need_f0_extra, chg_flags,
                    )
                    has_chg = bool(chg_flags[:, 0].any())
                    has_ext = bool(chg_flags[:, 1].any())
                    if has_chg:
                        f0_extra = (self._field.at(e, view.lon0, view.lat0, need_f0_extra)
                                    if has_ext else f0)
                        b0 = np.empty(n_particles, dtype=np.int16)
                        is_after_gap = np.empty(n_particles, dtype=np.bool_)
                        is_gap_elig = np.empty(n_particles, dtype=np.bool_)
                        has_cross = np.empty(n_particles, dtype=np.bool_)
                        c_flags = np.empty((n_threads, 3), dtype=np.int8)
                        _classify_changed_bands_kernel(
                            vals, changed, need_f0_extra, f0_extra, f0, b1,
                            b0, is_after_gap, is_gap_elig, has_cross, c_flags,
                        )
                        has_ag = bool(c_flags[:, 0].any())
                        has_gap_e = bool(c_flags[:, 1].any())
                        has_cr = bool(c_flags[:, 2].any())
                    else:
                        b0 = None
                        is_after_gap = np.zeros(n_particles, dtype=bool)
                        is_gap_elig = np.zeros(n_particles, dtype=bool)
                        has_cross = np.zeros(n_particles, dtype=bool)
                        has_ag = has_gap_e = has_cr = False
                else:
                    changed = eligible & (self._band[:, e] != b1) if has_elig else np.zeros(n_particles, dtype=bool)
                    has_chg = bool(changed.any())
                    if has_chg:
                        need_f0_extra = changed & ~is_release
                        if need_f0_extra.any():
                            f0_extra = self._field.at(e, view.lon0, view.lat0, need_f0_extra)
                            f0 = np.where(need_f0_extra, f0_extra, f0)
                        b0 = band_of(vals, f0)
                        is_after_gap = changed & (b0 < 0) & (b1 >= 0)
                        is_gap_elig = changed & (b0 >= 0) & (b1 < 0)
                        has_cross = changed & (b0 >= 0) & (b1 >= 0) & (b0 != b1)
                        has_ag = bool(is_after_gap.any())
                        has_gap_e = bool(is_gap_elig.any())
                        has_cr = bool(has_cross.any())
                    else:
                        b0 = None
                        is_after_gap = np.zeros(n_particles, dtype=bool)
                        is_gap_elig = np.zeros(n_particles, dtype=bool)
                        has_cross = np.zeros(n_particles, dtype=bool)
                        has_ag = has_gap_e = has_cr = False

                # 4. after_gap
                if has_ag:
                    self._band[is_after_gap, e] = b1[is_after_gap]
                    self._band_lo[is_after_gap, e] = b1[is_after_gap]
                    self._band_hi[is_after_gap, e] = b1[is_after_gap]
                    self._done[is_after_gap, e, :] = 0
                    if track_x:
                        self._x_reset(np.flatnonzero(is_after_gap), e)
                    if self._has_home:
                        self._home_start(np.flatnonzero(is_after_gap), e, b1[is_after_gap])

                # 5. gap at (g, 0.0)
                if has_gap_e:
                    g_idx = np.flatnonzero(is_gap_elig).astype(np.int64)
                    self._close_slots(g_idx, np.full(g_idx.size, CAUSE_GAP, dtype=np.int8),
                                      e, g, 0.0, g, 0.0, view)
                    self._band[is_gap_elig, e] = -1
                    self._band_lo[is_gap_elig, e] = -1
                    self._band_hi[is_gap_elig, e] = -1
                    self._done[is_gap_elig, e, :] = 0
                    self._x_reset(g_idx, e)

                # 6. Crossings (recomputed F0 and F1)
                if has_cr:
                    ev = step_events(vals, f0, f1, has_cross, b0=b0, b1=b1)
                    if ev.particle.size:
                        touched_cand.append(ev.particle)
                        n_live = self._pending_cap - int(self._pool_meta[0])
                        max_pass = int(self._val_hold_count[ev.value].sum())
                        max_dec = max(n_live, 0)

                        dec_part = np.empty(max_dec, dtype=np.int64)
                        dec_field = np.empty(max_dec, dtype=np.int16)
                        dec_level = np.empty(max_dec, dtype=np.int16)
                        dec_hold = np.empty(max_dec, dtype=np.int8)
                        dec_dir = np.empty(max_dec, dtype=np.int8)
                        dec_g = np.empty(max_dec, dtype=np.int64)
                        dec_frac = np.empty(max_dec, dtype=np.float64)
                        dec_ord = np.empty(max_dec, dtype=np.int32)
                        dec_lon = np.empty(max_dec, dtype=np.float64)
                        dec_lat = np.empty(max_dec, dtype=np.float64)
                        dec_z = np.empty(max_dec, dtype=np.float64)
                        dec_props = np.empty((max_dec, n_hp), dtype=np.float64)
                        dec_at_frac = np.empty(max_dec, dtype=np.float64)
                        dec_conf = np.empty(max_dec, dtype=np.bool_)

                        imm_part = np.empty(max_pass, dtype=np.int64)
                        imm_level = np.empty(max_pass, dtype=np.int16)
                        imm_hold = np.empty(max_pass, dtype=np.int8)
                        imm_dir = np.empty(max_pass, dtype=np.int8)
                        imm_frac = np.empty(max_pass, dtype=np.float64)
                        imm_ord = np.empty(max_pass, dtype=np.int32)

                        fs_part = np.empty(max_pass, dtype=np.int64)
                        fs_level = np.empty(max_pass, dtype=np.int16)
                        fs_hold = np.empty(max_pass, dtype=np.int8)
                        fs_dir = np.empty(max_pass, dtype=np.int8)
                        fs_frac = np.empty(max_pass, dtype=np.float64)

                        new_sl = np.empty(max_pass, dtype=np.int32)
                        xk = self._x_kernel_buffers(e, max_dec, max_pass, int(ev.particle.size))

                        n_dec, n_imm, n_fs, n_new, ovf, n_xc = _process_entry_crossings(
                            ev.particle, ev.value, ev.frac, ev.rising,
                            e, g, fwd,
                            self._val_pair_ptr, self._ls.pair_level, self._ls.pair_sign,
                            self._pair_hold_ptr, self._pair_hold_idx,
                            self._ls.level_value, self._hold_T_steps,
                            self._hold_is_offset, self._hold_cand_any,
                            self._bit_on, self._bit_off,
                            self._band_lo, self._band_hi, self._done, cand_ord,
                            self._p_particle, self._p_field, self._p_level, self._p_hold,
                            self._p_direction, self._p_g, self._p_frac, self._p_ordinal,
                            self._p_lon, self._p_lat, self._p_z, self._p_props,
                            self._head, self._nxt, self._free_stack, self._pool_meta,
                            dec_part, dec_field, dec_level, dec_hold, dec_dir, dec_g, dec_frac,
                            dec_ord, dec_lon, dec_lat, dec_z, dec_props, dec_at_frac, dec_conf,
                            imm_part, imm_level, imm_hold, imm_dir, imm_frac, imm_ord,
                            fs_part, fs_level, fs_hold, fs_dir, fs_frac,
                            new_sl,
                            track_x, self._hold_offset, *xk,
                        )
                        total_overflow += int(ovf)
                        if n_dec:
                            dec_chunks.append((
                                dec_part[:n_dec], dec_field[:n_dec], dec_level[:n_dec],
                                dec_hold[:n_dec], dec_dir[:n_dec], dec_g[:n_dec], dec_frac[:n_dec],
                                dec_ord[:n_dec], dec_lon[:n_dec], dec_lat[:n_dec], dec_z[:n_dec],
                                dec_props[:n_dec], dec_at_frac[:n_dec], dec_conf[:n_dec],
                                xk[3][:n_dec], xk[4][:n_dec], xk[5][:n_dec],
                            ))
                        if n_imm:
                            imm_chunks.append((
                                imm_part[:n_imm], np.full(n_imm, e, dtype=np.int16),
                                imm_level[:n_imm], imm_hold[:n_imm], imm_dir[:n_imm],
                                imm_frac[:n_imm], imm_ord[:n_imm], xk[6][:n_imm],
                            ))
                        if n_xc:
                            xc_chunks.append((
                                xk[7][:n_xc], np.full(n_xc, e, dtype=np.int16), xk[8][:n_xc], xk[9][:n_xc],
                            ))
                        if n_fs:
                            fs_chunks.append((
                                fs_part[:n_fs], np.full(n_fs, e, dtype=np.int16),
                                fs_level[:n_fs], fs_hold[:n_fs], fs_dir[:n_fs], fs_frac[:n_fs],
                            ))
                        if n_new:
                            new_slots_list.append(new_sl[:n_new])

                        # Exploratory values stream (sampled particles only)
                        if has_sampled:
                            sm = sampled[ev.particle]
                            if sm.any():
                                sp_p = ev.particle[sm]
                                sp_v = ev.value[sm]
                                sp_fr = ev.frac[sm]
                                sp_r = ev.rising[sm]
                                step_dir = np.where(sp_r, 0, 1).astype(np.int8)
                                phys_dir = step_dir if fwd else (1 - step_dir).astype(np.int8)
                                v_parts.append(sp_p)
                                v_fields.append(np.full(sp_p.size, e, dtype=np.int16))
                                v_vals.append(sp_v)
                                v_fracs.append(sp_fr)
                                v_dirs.append(phys_dir)
                                v_ords.append(ev.ordinal[sm])

                    self._band[has_cross, e] = b1[has_cross]

                # Running largest offset after the entry's crossings: every eligible
                # particle with a finite F1, whether or not its band changed
                if track_x and has_elig:
                    _x_ext_update(f1[None, :], np.array([e], dtype=np.int64), eligible,
                                  self._level_vals, self._x_ext)

                # 7. Exploratory status rows for entry e (sampled particles only)
                if has_sampled:
                    s_rel = is_release & sampled
                    s_gap = ((is_release & ~np.isfinite(f0)) | is_gap_elig) & sampled
                    s_ag = is_after_gap & sampled
                    s_res = is_resusp & sampled
                    s_bea = is_beached & sampled
                    s_out = is_outside & sampled
                    status_specs = (
                        (s_rel, 0.0, STATUS_RELEASE, f0, False),
                        (s_gap, 0.0, STATUS_GAP, f0, False),
                        (s_ag, 1.0, STATUS_AFTER_GAP, f1, False),
                        (s_res, 1.0, STATUS_RESUSPENDED, f1, False),
                        (s_bea, 1.0, STATUS_BEACHED, f1, False),
                        (s_out, 1.0, STATUS_OUTSIDE, f1, True),
                    )
                    if s_exp is not None:
                        status_specs = status_specs + ((s_exp, 1.0, STATUS_EXPIRED, f1, False),)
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

        for p_arr in touched_cand:
            cand_ord[p_arr] = 0

        if total_overflow > 0:
            raise _capacity_error(
                self.name, self._pending_cap, self._pending_capacity, n_particles,
                f"step {g}", self._pending_cap + total_overflow)

        # 8. Compute (lon, lat, z) and sample properties once for all step-g passes/rows
        new_slots = (np.concatenate(new_slots_list) if len(new_slots_list) > 1
                     else (new_slots_list[0] if new_slots_list else np.empty(0, dtype=np.int32)))
        if new_slots.size:
            ns_p = self._p_particle[new_slots]
            ns_fr = self._p_frac[new_slots]
            nlon, nlat, nz = segment_points(
                view.lon0, view.lat0, view.z0, view.lon1, view.lat1, view.z1, ns_p, ns_fr)
            self._p_lon[new_slots] = nlon
            self._p_lat[new_slots] = nlat
            self._p_z[new_slots] = nz

        if imm_chunks:
            im_p = np.concatenate([c[0] for c in imm_chunks])
            im_f = np.concatenate([c[1] for c in imm_chunks])
            im_l = np.concatenate([c[2] for c in imm_chunks])
            im_h = np.concatenate([c[3] for c in imm_chunks])
            im_d = np.concatenate([c[4] for c in imm_chunks])
            im_fr = np.concatenate([c[5] for c in imm_chunks])
            im_o = np.concatenate([c[6] for c in imm_chunks])
            im_xext = np.concatenate([c[7] for c in imm_chunks]) if track_x else None
            im_lon, im_lat, im_z = segment_points(
                view.lon0, view.lat0, view.z0, view.lon1, view.lat1, view.z1, im_p, im_fr)
        else:
            im_p = None

        if fs_chunks:
            fs_p = np.concatenate([c[0] for c in fs_chunks])
            fs_f = np.concatenate([c[1] for c in fs_chunks])
            fs_l = np.concatenate([c[2] for c in fs_chunks])
            fs_h = np.concatenate([c[3] for c in fs_chunks])
            fs_d = np.concatenate([c[4] for c in fs_chunks])
            fs_fr = np.concatenate([c[5] for c in fs_chunks])
            fs_lon, fs_lat, fs_z = segment_points(
                view.lon0, view.lat0, view.z0, view.lon1, view.lat1, view.z1, fs_p, fs_fr)
        else:
            fs_p = None

        if dec_chunks:
            dp = np.concatenate([c[0] for c in dec_chunks])
            df = np.concatenate([c[1] for c in dec_chunks])
            dl = np.concatenate([c[2] for c in dec_chunks])
            dh = np.concatenate([c[3] for c in dec_chunks])
            dd = np.concatenate([c[4] for c in dec_chunks])
            dg = np.concatenate([c[5] for c in dec_chunks])
            dfr = np.concatenate([c[6] for c in dec_chunks])
            do = np.concatenate([c[7] for c in dec_chunks])
            dlon = np.concatenate([c[8] for c in dec_chunks])
            dlat = np.concatenate([c[9] for c in dec_chunks])
            dz = np.concatenate([c[10] for c in dec_chunks])
            dprops = np.concatenate([c[11] for c in dec_chunks], axis=0) if n_hp else None
            dat_fr = np.concatenate([c[12] for c in dec_chunks])
            dconf = np.concatenate([c[13] for c in dec_chunks])
        # Decisions whose rows carry the instants: confirmed ones of logged holds
        dec_inst = (self._log_instants and bool(dec_chunks)
                    and bool((dconf & self._hold_log[dh]).any()))
        if xc_chunks:
            xc_p = np.concatenate([c[0] for c in xc_chunks])
            xc_f = np.concatenate([c[1] for c in xc_chunks])
            xc_l = np.concatenate([c[2] for c in xc_chunks])
            xc_fr = np.concatenate([c[3] for c in xc_chunks])
        else:
            xc_p = None

        # Sample row properties (shared across new pending slots, logged T==0 passes, stream
        # rows, the level crossings of the interval state and the decisions at crossings)
        shared_x0: Optional[Dict[str, np.ndarray]] = None
        shared_x1: Optional[Dict[str, np.ndarray]] = None
        need_prop_names = (self._log_properties
                           if (self._has_logged_hold or (has_sampled and (v_parts or s_parts))
                               or track_x)
                           else ())
        if need_prop_names:
            need_start = np.zeros(n_particles, dtype=bool)
            need_end = np.zeros(n_particles, dtype=bool)
            if self._has_logged_hold:
                if new_slots.size:
                    ns_p = self._p_particle[new_slots]
                    ns_fr = self._p_frac[new_slots]
                    need_start[ns_p[ns_fr < 1.0]] = True
                    need_end[ns_p[ns_fr > 0.0]] = True
                if im_p is not None:
                    logged_im = self._hold_log[im_h]
                    if logged_im.any():
                        lp = im_p[logged_im]
                        lfr = im_fr[logged_im]
                        need_start[lp[lfr < 1.0]] = True
                        need_end[lp[lfr > 0.0]] = True
            if has_sampled:
                for vp_c, vfr_c in zip(v_parts, v_fracs):
                    need_start[vp_c[vfr_c < 1.0]] = True
                    need_end[vp_c[vfr_c > 0.0]] = True
                for sp_c, sfr_c in zip(s_parts, s_fracs):
                    need_start[sp_c[sfr_c == 0.0]] = True
                    need_end[sp_c[sfr_c == 1.0]] = True
            if xc_p is not None:
                need_start[xc_p[xc_fr < 1.0]] = True
                need_end[xc_p[xc_fr > 0.0]] = True
            if self._has_change:
                # every confirmed event of every hold: the immediate passes and
                # the decisions at crossings
                if im_p is not None:
                    need_start[im_p[im_fr < 1.0]] = True
                    need_end[im_p[im_fr > 0.0]] = True
                if dec_chunks:
                    need_start[dp[dconf & (dat_fr < 1.0)]] = True
                    need_end[dp[dconf & (dat_fr > 0.0)]] = True
            if dec_inst:
                dsel = dconf & self._hold_log[dh]
                need_start[dp[dsel & (dat_fr < 1.0)]] = True
                need_end[dp[dsel & (dat_fr > 0.0)]] = True
            has_ns = bool(need_start.any())
            has_ne = bool(need_end.any())
            if has_ns or has_ne:
                empty_nan = (None if (has_ns and has_ne)
                             else np.full(n_particles, np.nan, dtype=np.float64))
                shared_x0 = {}
                shared_x1 = {}
                for name in need_prop_names:
                    shared_x0[name] = view.sample(name, "start", need_start) if has_ns else empty_nan
                    shared_x1[name] = view.sample(name, "end", need_end) if has_ne else empty_nan
                if self._has_logged_hold and new_slots.size:
                    ns_p = self._p_particle[new_slots]
                    ns_fr = self._p_frac[new_slots]
                    for ip, name in enumerate(self._hold_props):
                        self._p_props[new_slots, ip] = _event_property(
                            shared_x0[name][ns_p], shared_x1[name][ns_p], ns_fr)

        # Interval state, in this order: (a) the crossings of the decisions at crossings
        # and returns (the old interval: positions and properties not yet overwritten),
        # (b) the positions and properties of this step's level crossings, (c) the
        # crossings of the immediate passes (the interval they belong to, filled by (b)
        # when it began in this step)
        dec_x: Optional[Dict[str, np.ndarray]] = None
        im_x: Optional[Dict[str, np.ndarray]] = None
        if dec_inst:
            dec_x = self._x_gather(dp, df, dl)
            dec_x["x_g"] = np.concatenate([c[14] for c in dec_chunks])
            dec_x["x_frac"] = np.concatenate([c[15] for c in dec_chunks])
            dec_x["max_offset"] = np.concatenate([c[16] for c in dec_chunks])
        dec_cx: Optional[np.ndarray] = None
        if self._has_change and dec_chunks and dconf.any():
            dec_cx = self._change_x(dp[dconf], df[dconf], dl[dconf])
        if xc_p is not None:
            self._x_fill(view, xc_p, xc_f, xc_l, xc_fr, shared_x0, shared_x1)
        im_cx: Optional[np.ndarray] = None
        if self._has_change and im_p is not None:
            im_cx = self._change_x(im_p, im_f, im_l)
        if self._log_instants and im_p is not None:
            im_x = self._x_gather(im_p, im_f, im_l)
            im_x["max_offset"] = im_xext

        # Flush exploratory stream batches if any
        if has_sampled and (v_parts or s_parts):
            self._flush_stream_batches(
                view, g, v_parts, v_fields, v_vals, v_fracs, v_dirs, v_ords,
                s_parts, s_fields, s_fracs, s_kinds, s_reasons, s_fvals,
                shared_x0, shared_x1)

        # Bin immediate T == 0 confirmed passes and emit their rows
        if im_p is not None:
            im_g = np.full(im_p.size, g, dtype=np.int64)
            # the home rule (crossing phase): kept events add to count
            im_keep = self._home_keep(im_p, im_f, im_l, im_h, im_d)
            if im_keep is not None and not im_keep.all():
                r = ~im_keep
                self._bin_events("returned", im_p[r], im_f[r], im_l[r], im_h[r], im_d[r],
                                 im_g[r], im_fr[r], im_lon[r], im_lat[r], im_z[r])
            k = _sel(im_keep)
            self._bin_events("count", im_p[k], im_f[k], im_l[k], im_h[k], im_d[k], im_g[k],
                             im_fr[k], im_lon[k], im_lat[k], im_z[k])
            if im_cx is not None:
                # the decision is the pass: its own position and properties
                self._bin_changes(g, im_p[k], im_f[k], im_l[k], im_h[k], im_d[k], im_g[k],
                                  im_fr[k], im_lon[k], im_lat[k], im_z[k], im_cx[k],
                                  self._change_at(im_p[k], im_fr[k], im_z[k],
                                                  shared_x0, shared_x1))
            if self._has_logged_hold:
                im_props = None
                if n_hp:
                    im_props = np.empty((im_p.size, n_hp), dtype=np.float64)
                    if shared_x0 is not None:
                        for ip, name in enumerate(self._hold_props):
                            im_props[:, ip] = _event_property(
                                shared_x0[name][im_p], shared_x1[name][im_p], im_fr)
                    else:
                        im_props.fill(np.nan)
                if im_x is not None:
                    # the decision is the pass: its position and properties
                    im_x["at_lon"], im_x["at_lat"], im_x["at_z"] = im_lon, im_lat, im_z
                    for ip, name in enumerate(self._hold_props):
                        im_x[f"at_prop_{name}"] = im_props[:, ip]
                self._emit_hold_rows(
                    im_p, im_f, im_l, im_h, im_g, im_fr, im_o, im_d,
                    np.full(im_p.size, HOLD_KIND_CONFIRMED, dtype=np.int8),
                    im_g, im_fr, im_lon, im_lat, im_z, im_props, im_x, kept=im_keep)

        # Bin immediate from_start passes (no rows)
        if fs_p is not None:
            fs_g = np.full(fs_p.size, g, dtype=np.int64)
            self._bin_events("from_start", fs_p, fs_f, fs_l, fs_h, fs_d, fs_g, fs_fr,
                             fs_lon, fs_lat, fs_z)

        # Bin old pending passes decided during crossings
        if dec_chunks:
            if dconf.any():
                # the home rule (crossing phase; never a hold of the immediate passes)
                d_keep = self._home_keep(dp[dconf], df[dconf], dl[dconf], dh[dconf], dd[dconf])
                dok = dconf
                if d_keep is not None:
                    dok = dconf.copy()
                    dok[dconf] = d_keep
                    dret = dconf & ~dok
                    if dret.any():
                        self._bin_events("returned", dp[dret], df[dret], dl[dret], dh[dret],
                                         dd[dret], dg[dret], dfr[dret], dlon[dret],
                                         dlat[dret], dz[dret])
                self._bin_events("count", dp[dok], df[dok], dl[dok], dh[dok],
                                 dd[dok], dg[dok], dfr[dok], dlon[dok],
                                 dlat[dok], dz[dok])
                if dec_cx is not None:
                    kk = _sel(d_keep)
                    c_p, c_at = dp[dok], dat_fr[dok]
                    _, _, c_z = segment_points(
                        view.lon0, view.lat0, view.z0, view.lon1, view.lat1, view.z1, c_p, c_at)
                    self._bin_changes(g, c_p, df[dok], dl[dok], dh[dok], dd[dok],
                                      dg[dok], dfr[dok], dlon[dok], dlat[dok],
                                      dz[dok], dec_cx[kk],
                                      self._change_at(c_p, c_at, c_z, shared_x0, shared_x1))
                if self._has_logged_hold:
                    n_c = int(dconf.sum())
                    d_inst = None
                    if dec_x is not None:
                        d_inst = {c: a[dconf] for c, a in dec_x.items()}
                        d_inst.update(self._decision_instants(
                            view, dp[dconf], dat_fr[dconf], shared_x0, shared_x1))
                    self._emit_hold_rows(
                        dp[dconf], df[dconf], dl[dconf], dh[dconf], dg[dconf], dfr[dconf],
                        do[dconf], dd[dconf],
                        np.full(n_c, HOLD_KIND_CONFIRMED, dtype=np.int8),
                        np.full(n_c, g, dtype=np.int64), dat_fr[dconf],
                        dlon[dconf], dlat[dconf], dz[dconf],
                        dprops[dconf] if dprops is not None else None, d_inst,
                        kept=d_keep)
            dfail = ~dconf
            if dfail.any():
                self._bin_events("failed", dp[dfail], df[dfail], dl[dfail], dh[dfail],
                                 dd[dfail], dg[dfail], dfr[dfail], dlon[dfail],
                                 dlat[dfail], dz[dfail])

        # 9. Step-end scan over EVERY live pending record (regardless of movement or status)
        if self._pending_cap > 0:
            n_live = self._pending_cap - int(self._pool_meta[0])
            if n_live > 0:
                scan_limit = min(self._pending_cap, int(self._pool_meta[1]))
                if HAS_NUMBA and scan_limit >= 2048:
                    n_threads = max(1, int(get_num_threads()))
                    chunk_counts = np.empty(n_threads, dtype=np.int64)
                    _scan_pending_count_kernel(
                        scan_limit, g + 1, self._hold_T_steps,
                        self._p_particle, self._p_hold, self._p_g, self._p_frac,
                        chunk_counts,
                    )
                    offsets = np.empty(n_threads + 1, dtype=np.int64)
                    offsets[0] = 0
                    np.cumsum(chunk_counts, out=offsets[1:])
                    n_sc = int(offsets[n_threads])
                    if n_sc > 0:
                        exp_slots = np.empty(n_sc, dtype=np.int32)
                        _scan_pending_collect_kernel(
                            scan_limit, g + 1, self._hold_T_steps,
                            self._p_particle, self._p_hold, self._p_g, self._p_frac,
                            offsets, exp_slots,
                        )
                        sp_p = np.empty(n_sc, dtype=np.int64)
                        sp_f = np.empty(n_sc, dtype=np.int16)
                        sp_l = np.empty(n_sc, dtype=np.int16)
                        sp_h = np.empty(n_sc, dtype=np.int8)
                        sp_d = np.empty(n_sc, dtype=np.int8)
                        sp_g = np.empty(n_sc, dtype=np.int64)
                        sp_fr = np.empty(n_sc, dtype=np.float64)
                        sp_o = np.empty(n_sc, dtype=np.int32)
                        sp_lon = np.empty(n_sc, dtype=np.float64)
                        sp_lat = np.empty(n_sc, dtype=np.float64)
                        sp_z = np.empty(n_sc, dtype=np.float64)
                        sp_props = np.empty((n_sc, n_hp), dtype=np.float64)
                        _unlink_pending_slots(
                            exp_slots,
                            self._p_particle, self._p_field, self._p_level, self._p_hold,
                            self._p_direction, self._p_g, self._p_frac, self._p_ordinal,
                            self._p_lon, self._p_lat, self._p_z, self._p_props,
                            self._head, self._nxt, self._free_stack, self._pool_meta,
                            sp_p, sp_f, sp_l, sp_h, sp_d, sp_g, sp_fr, sp_o,
                            sp_lon, sp_lat, sp_z, sp_props,
                        )
                else:
                    sp_p = np.empty(n_live, dtype=np.int64)
                    sp_f = np.empty(n_live, dtype=np.int16)
                    sp_l = np.empty(n_live, dtype=np.int16)
                    sp_h = np.empty(n_live, dtype=np.int8)
                    sp_d = np.empty(n_live, dtype=np.int8)
                    sp_g = np.empty(n_live, dtype=np.int64)
                    sp_fr = np.empty(n_live, dtype=np.float64)
                    sp_o = np.empty(n_live, dtype=np.int32)
                    sp_lon = np.empty(n_live, dtype=np.float64)
                    sp_lat = np.empty(n_live, dtype=np.float64)
                    sp_z = np.empty(n_live, dtype=np.float64)
                    sp_props = np.empty((n_live, n_hp), dtype=np.float64)
                    n_sc = int(_scan_pending_end(
                        scan_limit, g + 1, self._hold_T_steps,
                        self._p_particle, self._p_field, self._p_level, self._p_hold,
                        self._p_direction, self._p_g, self._p_frac, self._p_ordinal,
                        self._p_lon, self._p_lat, self._p_z, self._p_props,
                        self._head, self._nxt, self._free_stack, self._pool_meta,
                        sp_p, sp_f, sp_l, sp_h, sp_d, sp_g, sp_fr, sp_o,
                        sp_lon, sp_lat, sp_z, sp_props,
                    ))
                if n_sc > 0:
                    # the home rule (step-end scan, after the crossing phase)
                    sc_keep = self._home_keep(sp_p[:n_sc], sp_f[:n_sc], sp_l[:n_sc],
                                              sp_h[:n_sc], sp_d[:n_sc])
                    if sc_keep is not None and not sc_keep.all():
                        r = np.flatnonzero(~sc_keep)
                        self._bin_events("returned", sp_p[r], sp_f[r], sp_l[r], sp_h[r],
                                         sp_d[r], sp_g[r], sp_fr[r], sp_lon[r], sp_lat[r],
                                         sp_z[r])
                    k = (np.arange(n_sc) if sc_keep is None
                         else np.flatnonzero(sc_keep))
                    self._bin_events("count", sp_p[k], sp_f[k], sp_l[k],
                                     sp_h[k], sp_d[k], sp_g[k], sp_fr[k],
                                     sp_lon[k], sp_lat[k], sp_z[k])
                    sc_at = np.full(n_sc, 1.0, dtype=np.float64)
                    smp = None
                    if (self._log_instants and self._has_logged_hold) or self._has_change:
                        # decided at the step end (g, 1.0): end samples
                        smp = self._sample_decisions(view, sp_p[:n_sc], sp_h[:n_sc], "end",
                                                     confirmed=sc_keep)
                    if self._has_change and k.size:
                        _, _, c_z = segment_points(
                            view.lon0, view.lat0, view.z0, view.lon1, view.lat1, view.z1,
                            sp_p[k], sc_at[k])
                        self._bin_changes(
                            g, sp_p[k], sp_f[k], sp_l[k], sp_h[k],
                            sp_d[k], sp_g[k], sp_fr[k], sp_lon[k],
                            sp_lat[k], sp_z[k],
                            self._change_x(sp_p[k], sp_f[k], sp_l[k]),
                            self._change_at(sp_p[k], sc_at[k], c_z, smp, smp))
                    if self._has_logged_hold:
                        sc_inst = None
                        if self._log_instants:
                            sc_inst = self._x_gather(sp_p[:n_sc], sp_f[:n_sc], sp_l[:n_sc])
                            sc_inst.update(self._decision_instants(
                                view, sp_p[:n_sc], sc_at, smp, smp))
                        self._emit_hold_rows(
                            sp_p[:n_sc], sp_f[:n_sc], sp_l[:n_sc], sp_h[:n_sc],
                            sp_g[:n_sc], sp_fr[:n_sc], sp_o[:n_sc], sp_d[:n_sc],
                            np.full(n_sc, HOLD_KIND_CONFIRMED, dtype=np.int8),
                            np.full(n_sc, g, dtype=np.int64), sc_at,
                            sp_lon[:n_sc], sp_lat[:n_sc], sp_z[:n_sc],
                            sp_props[:n_sc] if n_hp else None, sc_inst, kept=sc_keep)

        # 10. Post-scan closures: pre ALIVE, post BEACHED, OUTSIDE or EXPIRED (a
        # BEACHED particle's passes closed when it stranded)
        if has_ended or is_expired is not None:
            ended = is_beached | is_outside
            is_expired_alive: Optional[np.ndarray] = None
            if is_expired is not None:
                is_expired_alive = is_expired & (s0 == _ALIVE)
                ended = ended | is_expired_alive
            if ended.any():
                end_idx = np.flatnonzero(ended).astype(np.int64)
                end_cause = np.where(is_beached[end_idx], CAUSE_BEACHED, CAUSE_OUTSIDE).astype(np.int8)
                if is_expired_alive is not None:
                    end_cause[is_expired_alive[end_idx]] = CAUSE_EXPIRED
                self._close_slots(end_idx, end_cause, -1, g + 1, 0.0, g, 1.0, view)
                self._band[ended, :] = -1
                self._band_lo[ended, :] = -1
                self._band_hi[ended, :] = -1
                self._done[ended, :, :] = 0
                self._x_reset(end_idx)

        # 11. Resuspended: pre BEACHED, post ALIVE
        if has_resusp:
            for e in range(n_entries):
                rb = resusp_b1[e]
                self._band[resusp_idx, e] = rb
                self._band_lo[resusp_idx, e] = rb
                self._band_hi[resusp_idx, e] = rb
                self._done[resusp_idx, e, :] = 0
                self._home_start(resusp_idx, e, rb)
            self._x_reset(resusp_idx)

    # -- snapshots, state, tables, coords, attrs ---------------------------

    def _sorted_pending_arrays(self, include_instants: bool = False) -> Dict[str, np.ndarray]:
        """The live pending passes, sorted by (particle, field, level, hold).

        ``include_instants``: add, per record, the crossing of the interval it
        belongs to (``x_g``, ``x_frac``, ``x_lon``, ``x_lat``, ``x_z``,
        ``max_offset``, ``x_prop_<p>``) from the state of its (particle,
        field, level).  The store's table carries them with
        ``log_instants``; a restart carries the dense state instead.
        """
        ctx = self._require()
        if self._pending_cap > 0:
            scan_limit = min(self._pending_cap, int(self._pool_meta[1]))
            live = np.flatnonzero(self._p_particle[:scan_limit] >= 0)
        else:
            live = np.empty(0, dtype=np.int64)
        gp = self._p_particle[live] + np.int64(ctx.particle_offset)
        if live.size > 1:
            order = np.lexsort((self._p_hold[live], self._p_level[live],
                                self._p_field[live], gp))
            live = live[order]
            gp = gp[order]
        out: Dict[str, np.ndarray] = {
            "particle": gp.astype(np.int64, copy=True),
            "field": self._p_field[live].copy(),
            "level": self._p_level[live].copy(),
            "hold": self._p_hold[live].copy(),
            "direction": self._p_direction[live].copy(),
            "g": self._p_g[live].copy(),
            "frac": self._p_frac[live].copy(),
            "ordinal": self._p_ordinal[live].copy(),
            "lon": self._p_lon[live].copy(),
            "lat": self._p_lat[live].copy(),
            "z": self._p_z[live].copy(),
        }
        for ip, name in enumerate(self._hold_props):
            out[f"prop_{name}"] = self._p_props[live, ip].copy()
        if include_instants:
            for col, arr in self._x_gather(self._p_particle[live], self._p_field[live],
                                           self._p_level[live]).items():
                out[col] = np.array(arr, copy=True)
        return out

    def state_out(self) -> Dict[str, StateArray]:
        self._require()
        if not self._has_holds:
            return {}
        out: Dict[str, StateArray] = {
            "band": StateArray(self._band.copy(), ("particle", "entry")),
            "band_lo": StateArray(self._band_lo.copy(), ("particle", "entry")),
            "band_hi": StateArray(self._band_hi.copy(), ("particle", "entry")),
            "done": StateArray(self._done.copy(), ("particle", "entry", "level")),
        }
        for col, arr in self._sorted_pending_arrays().items():
            out[f"pending_{col}"] = StateArray(arr, ("pending",))
        if self._track_x:
            dims = ("particle", "entry", "level")
            for key, arr in (("x_g", self._x_g), ("x_frac", self._x_frac),
                             ("x_lon", self._x_lon), ("x_lat", self._x_lat),
                             ("x_z", self._x_z), ("x_ext", self._x_ext)):
                out[key] = StateArray(arr.copy(), dims)
            for ip, name in enumerate(self._x_props):
                out[f"x_prop_{name}"] = StateArray(self._x_prop[ip].copy(), dims)
        if self._has_home:
            out["home"] = StateArray(self._home.copy(),
                                     ("particle", "entry", "level", "home_hold"))
        return out

    def write_open_state(self) -> Dict[str, StateArray]:
        self._require()
        if not self._has_holds:
            return {}
        return {col: StateArray(arr, ("pending",))
                for col, arr in self._sorted_pending_arrays(
                    include_instants=self._log_instants).items()}

    def commit(self) -> Dict[str, DenseArray]:
        self._require()
        if not self._has_holds:
            return {}
        return {name: DenseArray(arr.copy(), self._dims[name])
                for name, arr in self._arrays.items()}

    def _unresolved_causes(self) -> Tuple[str, ...]:
        """The ``cause`` coordinate: :data:`UNRESOLVED_CAUSES_EXPIRY` with the flag ``expiry``."""
        return UNRESOLVED_CAUSES_EXPIRY if self.expiry else UNRESOLVED_CAUSES

    def coords(self) -> Dict[str, np.ndarray]:
        ctx = self._require()
        out: Dict[str, np.ndarray] = {
            "value": self._ls.values.copy(),
            "level": np.array(self._levels, dtype=np.float64),
            "level_value": self._ls.level_value.copy(),
            "field": np.arange(self._field.n_entries, dtype=np.int16),
            "pair_value": self._ls.pair_value.copy(),
            "pair_level": self._ls.pair_level.copy(),
            "pair_sign": self._ls.pair_sign.copy(),
            "pair_offset": self._ls.pair_offset.copy(),
        }
        if self._has_holds:
            out["hold"] = np.arange(len(self._holds), dtype=np.int8)
            out["hold_offset"] = self._hold_offset.copy()
            out["hold_days"] = self._hold_days.copy()
            out["hold_kind"] = np.array(self._hold_kind, dtype=str)
            out["hold_candidate"] = np.array(self._hold_candidate, dtype=str)
            out["hold_log"] = self._hold_log.copy()
            out["cause"] = np.array(self._unresolved_causes(), dtype=str)
            sp, inp = self.spec, self.inputs
            for key in sp.by:
                if key == "direction":
                    out["direction"] = np.array([0, 1], dtype=np.int8)
                elif key == "depth":
                    e = inp.depth_bins[sp.depth_bins].edges
                    out["depth_lo"], out["depth_hi"] = e[:-1].copy(), e[1:].copy()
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
                    e = inp.age_bins[sp.age_bins].edges_days
                    out["age_lo_days"], out["age_hi_days"] = e[:-1].copy(), e[1:].copy()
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
        ctx = self._require()
        out: Dict[str, object] = {
            "status_kinds": list(STATUS_KINDS_EXPIRY if self.expiry else STATUS_KINDS),
            "direction_convention": FIELD_DIRECTION_CONVENTION,
            "measure": ("hold events at the pass" if self._has_holds
                        else "level-set crossings stream"),
        }
        if self._log_properties:
            out["log_properties"] = [[name, _prop_units(name, ctx)]
                                     for name in self._log_properties]
        if self._has_holds:
            now = self._pending_cap - int(self._pool_meta[0])
            out["pending_capacity_records"] = int(self._pending_cap)
            out["pending_high_water"] = int(self._pool_meta[1])
            out["pending_now"] = int(now)
        if self._change is not None:
            # per property: the quantum of p and the bound of its change
            Q = ctx.quantities
            out["change_quantities"] = {
                p: {"quantum": float(Q[p].quantum), "max": float(Q[f"change_{p}"].max),
                    "units": Q[p].units}
                for p in self._change.props}
            out["change_products"] = [[a, b] for a, b in self._change.products]
        return out
