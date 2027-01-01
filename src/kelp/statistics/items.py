"""The counting statistics items that keep dense int64 accumulators.

``counts`` (particle-steps, or particle-samples with ``every_steps > 1``),
``failures`` (observable status transitions) and ``snapshots`` (particles
at given ages, below) bin every contribution of a
particle in one step by the item's ``by`` keys, in the listed order:

========== ================== ==================================================
``by`` key dims               index of a contribution
========== ================== ==================================================
``cell``   ``cell``           the grid cell of the post-step position
``label``  ``layer, label``   one contribution per label layer: the label of
                              the post-step position on that layer
``depth``  ``depth``          the depth bin of the post-step depth
``window`` ``window``         the window that holds the step end
``cohort`` ``cohort``         the particle's cohort (fixed at release)
``age``    ``age``            the age bin at the step end
========== ================== ==================================================

``failures`` appends the dim ``transition`` (and ``reason`` when the run
tracks failure reasons).  A contribution with any key ``-1`` (outside every
bin) adds 1 to ``outside`` instead, per layer for a label item. An unavailable
derived label skips that entry. Multi-layer counts accumulate directly into
disjoint layers. All accumulation uses exact integers.

``snapshots`` (where the particles are at given ages) bins by the same keys
(not ``age``) plus its own dim ``snapshot_age``: each particle is counted
once per age, at the end of the step its age reaches it, and the particles
not in a ``count`` bin go to the row-sum arrays ``outside``, ``ended`` and
``no_cohort`` (see :class:`Snapshots`).

``crossings`` (section lines) and ``horizon_crossings`` (a depth horizon)
count events instead: each crossing of a step adds 1 to the bin of its own
keys, taken at the crossing (see :class:`Crossings`).

An item with ``weighted: true`` keeps, beside each of its count arrays, an
int64 twin with the same dims (:data:`WEIGHT_TWINS`: ``weight`` beside
``count``, ``outside_weight``, ``ended_weight``, ``no_cohort_weight``) that
adds the contributing particle's integer weight ``q_p``
(``RunContext.weight_q``) exactly where the count adds 1: once per label
layer like the count, once per event for the crossing items.  The
per-particle summary and the event rows carry no weight.
"""
from __future__ import annotations

import math
from typing import Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from ..core.particles import (MOBILE_STATUSES, ParticleStatus, StatusReason, in_set,
                              status_to_string)
from ..engine.status import declared_codes
from . import clock as _clock
from .base import (Accumulator, DenseArray, ResolvedInputs, RunContext, StateArray, Statistic,
                   StepView, StreamSpec, njit, prange, register_item, scatter_add)
from .clock import StatsClock, Windows
from .config import ItemSpec, snapshot_steps, status_codes
from .grids import DerivedLabels, band_label, boxes_label, label_layer
from .lines import find_crossings, find_horizon_crossings

__all__ = ["Counts", "Failures", "TRANSITIONS", "TRANSITIONS_EXPIRY", "REASON_CODES", "reason_lut",
           "Snapshots", "END_STATES", "END_STATES_EXPIRY", "POSITION_STATES",
           "POSITION_STATES_EXPIRY", "Crossings", "HorizonCrossings", "WEIGHT_TWINS",
           "failure_transitions", "snapshot_end_states", "snapshot_position_states"]

_ALIVE = int(ParticleStatus.ALIVE)
_BEACHED = int(ParticleStatus.BEACHED)
_OUTSIDE = int(ParticleStatus.OUTSIDE)
_EXPIRED = int(ParticleStatus.EXPIRED)
_SURFACED = int(ParticleStatus.SURFACED)
_SETTLED = int(ParticleStatus.SETTLED)
_RETIRED = int(ParticleStatus.RETIRED)
_ICE_ABSENT = int(StatusReason.ICE_ABSENT)
_LANDFAST = int(StatusReason.LANDFAST)
_FROZEN_IN = int(StatusReason.FROZEN_IN)
_GROUNDED = int(StatusReason.GROUNDED)
_NO_SEGMENT_LABELS = np.empty((0, 0), dtype=np.int32)

#: The observable transitions a ``failures`` item counts, in the order of its
#: ``transition`` dim: ``(name, status before the step, status after it)``.
TRANSITIONS: Tuple[Tuple[str, int, int], ...] = (
    ("alive_to_beached", _ALIVE, _BEACHED),
    ("alive_to_outside", _ALIVE, _OUTSIDE),
    ("beached_to_alive", _BEACHED, _ALIVE),
)
#: The transitions of a ``failures`` item in a run with ``time.max_age_days``
#: (item flag ``expiry``): :data:`TRANSITIONS` plus the two into the expired status.
TRANSITIONS_EXPIRY: Tuple[Tuple[str, int, int], ...] = TRANSITIONS + (
    ("alive_to_expired", _ALIVE, _EXPIRED),
    ("beached_to_expired", _BEACHED, _EXPIRED),
)


def failure_transitions(expiry: bool, declared: Tuple[int, ...],
                        reasons: Tuple[int, ...] = (),
                        releases_settled: bool = False) -> Tuple[Tuple[str, int, int], ...]:
    """The transitions of a ``failures`` item, in the order of its ``transition`` dim.

    :data:`TRANSITIONS` (with ``expiry``: :data:`TRANSITIONS_EXPIRY`), then,
    for each declared module status in code order: SURFACED (6)
    ``alive_to_surfaced``, ``surfaced_to_alive``, ``surfaced_to_beached``,
    ``surfaced_to_outside`` and, with ``expiry``, ``surfaced_to_expired``;
    SETTLED (7) ``alive_to_settled`` and, when SURFACED is declared too,
    ``surfaced_to_settled``; RETIRED (8) ``alive_to_retired`` and, when
    SURFACED is declared too, ``surfaced_to_retired``; last, after every
    other transition, ``beached_to_retired`` when RETIRED is declared and
    ``ICE_ABSENT`` (5) is among ``reasons`` (ice melting under a beached or
    landfast particle; a run whose RETIRED comes from a boundary outcome
    keeps the list without it); after it ``beached_to_surfaced`` when
    SURFACED is declared and both ``LANDFAST`` (9) and ``FROZEN_IN`` (11)
    are among ``reasons`` (a landfast particle that breaks out back into
    the drifting ice).  When SETTLED is declared and ``GROUNDED`` (10) is
    among ``reasons`` (an iceberg aground may float, melt or expire), the
    list ends with ``settled_to_surfaced`` and ``settled_to_retired``, each
    when that status is declared, and, with ``expiry``,
    ``settled_to_expired``.  With ``releases_settled`` it ends with
    ``settled_to_alive`` and, with ``expiry``, ``settled_to_expired``.

    Parameters
    ----------
    expiry : bool
        The run sets ``time.max_age_days``.
    declared : tuple of int
        The module statuses (6-8) the run's modules declare.
    reasons : tuple of int
        The run's declared reason codes (``config.run_reasons``); ``()``
        gives the list of a run without ``ICE_ABSENT``.
    releases_settled : bool
        A module of the run lets a SETTLED particle move again
        (``DeclaredCodes.releases_settled``).

    Returns
    -------
    tuple of (str, int, int)
        ``(name, status before the step, status after it)`` per transition.
    """
    out = list(TRANSITIONS_EXPIRY if expiry else TRANSITIONS)
    codes = sorted({int(c) for c in declared})
    surfaced = _SURFACED in codes
    for c in codes:
        name = status_to_string(c)
        if c == _SURFACED:
            out.append(("alive_to_surfaced", _ALIVE, _SURFACED))
            after = (_ALIVE, _BEACHED, _OUTSIDE) + ((_EXPIRED,) if expiry else ())
            out += [(f"surfaced_to_{status_to_string(a)}", _SURFACED, a) for a in after]
        elif c in (_SETTLED, _RETIRED):
            out.append((f"alive_to_{name}", _ALIVE, c))
            if surfaced:
                out.append((f"surfaced_to_{name}", _SURFACED, c))
        else:
            raise ValueError(f"failure_transitions: {c} is not a module status; valid: "
                             f"{_SURFACED}, {_SETTLED}, {_RETIRED}")
    held = {int(r) for r in reasons}
    if _RETIRED in codes and _ICE_ABSENT in held:
        out.append(("beached_to_retired", _BEACHED, _RETIRED))
    if surfaced and _LANDFAST in held and _FROZEN_IN in held:
        out.append(("beached_to_surfaced", _BEACHED, _SURFACED))
    if _SETTLED in codes and _GROUNDED in held:
        after = [c for c in (_SURFACED, _RETIRED) if c in codes] + ([_EXPIRED] if expiry else [])
        out += [(f"settled_to_{status_to_string(a)}", _SETTLED, a) for a in after]
    if releases_settled:
        after = (_ALIVE,) + ((_EXPIRED,) if expiry else ())
        out += [(f"settled_to_{status_to_string(a)}", _SETTLED, a) for a in after]
    return tuple(out)


#: One more than the largest status code: the size of a status lookup table.
_N_STATUS_CODES = max(int(s) for s in ParticleStatus) + 1


def _status_lut(names: Sequence[str], first: int = 0, fill: int = -1) -> np.ndarray:
    """int64 ``(_N_STATUS_CODES,)``: the code of each status name of ``names``
    maps to its position in ``names`` plus ``first``; every other code to ``fill``."""
    lut = np.full(_N_STATUS_CODES, fill, dtype=np.int64)
    for i, name in enumerate(names):
        lut[int(ParticleStatus[name.upper()])] = first + i
    return lut


def _lookup(lut: np.ndarray, status: np.ndarray, fill: int) -> np.ndarray:
    """int64: ``lut[status]``, ``fill`` for a code outside the table."""
    s = np.asarray(status).astype(np.int64)
    out = np.full(s.shape, fill, dtype=np.int64)
    ok = (s >= 0) & (s < lut.size)
    out[ok] = lut[s[ok]]
    return out


def _status_attr(status: Union[str, Tuple[str, ...]]) -> Union[str, List[str]]:
    """The item attribute ``status``: the string of the two sets of earlier
    versions (``alive``, ``alive_and_beached``), else the list of names."""
    return status if isinstance(status, str) else [str(n) for n in status]


#: The reason codes of a run whose modules declare none beyond 0 ... 4: the
#: coordinate of the ``reason`` dim of such a run.  A run that declares more
#: (``config.run_reasons``) has its own codes in code order, and items map a
#: code to its index through :func:`reason_lut`.
REASON_CODES: np.ndarray = np.array(declared_codes(max_age=False).reasons, dtype=np.int32)
if REASON_CODES.tolist() != list(range(REASON_CODES.size)):  # pragma: no cover - code contract
    raise RuntimeError("statistics: the declared reason codes must be 0 ... n-1, got "
                       f"{REASON_CODES.tolist()}")


def reason_lut(codes: Sequence[int]) -> np.ndarray:
    """int64 ``(max(codes) + 1,)``: the index of each code of ``codes`` (sorted,
    unique) in that sequence, -1 for every other code; ``REASON_CODES`` gives
    the identity ``0 ... 4``."""
    codes = [int(c) for c in codes]
    lut = np.full(max(codes) + 1, -1, dtype=np.int64)
    lut[np.asarray(codes, dtype=np.int64)] = np.arange(len(codes), dtype=np.int64)
    return lut

#: The dim each coordinate of a binned item belongs to (cohort table columns: ``cohort``).
_COORD_DIM = {"cell_lon": "cell", "cell_lat": "cell", "pixel": "cell",
              "label": "label", "label_name": "label",
              "depth_lo": "depth", "depth_hi": "depth",
              "window": "window", "window_start": "window", "window_end": "window",
              "age_lo_days": "age", "age_hi_days": "age",
              "group": "group", "class": "class",
              "transition": "transition", "reason": "reason",
              "ages_days": "snapshot_age", "end_state": "end_state"}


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


def _n_cohorts(table: Optional[Dict[str, np.ndarray]], name: str) -> int:
    if not table:
        raise ValueError(f"statistics item {name!r}: by: cohort needs statistics.cohorts "
                         "(no cohort table)")
    return int(np.asarray(next(iter(table.values()))).shape[0])


def _coord_dims(names: Iterable[str], cohort_table: Optional[Dict[str, np.ndarray]],
                by: Sequence[str], dim_of: Mapping[str, str]) -> Dict[str, str]:
    """The dim of each coordinate name: ``cohort`` for a cohort table column
    (with ``cohort`` in ``by``), else ``dim_of[name]``; a name ``dim_of`` does
    not list raises ``KeyError``."""
    cohort_cols = set(cohort_table or ()) if "cohort" in by else set()
    return {name: "cohort" if name in cohort_cols else dim_of[name] for name in names}


def _strides(shape: Sequence[int]) -> List[int]:
    """C-order element strides of ``shape`` (Python integers)."""
    out, acc = [], 1
    for n in reversed(shape):
        out.append(acc)
        acc *= int(n)
    return out[::-1]


#: The weight twin of each count array of an item with ``weighted: true``, in
#: this order: same dims and shape, int64, ``q_p`` where the count adds 1.
WEIGHT_TWINS: Tuple[Tuple[str, str], ...] = (
    ("count", "weight"), ("outside", "outside_weight"), ("ended", "ended_weight"),
    ("no_cohort", "no_cohort_weight"),
)
_TWIN_OF = dict(WEIGHT_TWINS)
_TWIN_NAMES = frozenset(_TWIN_OF.values())


def _weighted(spec: ItemSpec) -> bool:
    """The item's ``weighted`` option (``False`` when the spec has no such key)."""
    return bool(spec.options.get("weighted", False))


def _with_weight_twins(shapes: Dict[str, Tuple[Tuple[str, ...], Tuple[int, ...]]],
                       weighted: bool) -> Dict[str, Tuple[Tuple[str, ...], Tuple[int, ...]]]:
    """``shapes`` with, for a weighted item, the twin of each count array after
    the count arrays (a twin already present is placed anew from its count)."""
    if not weighted:
        return shapes
    out = {k: v for k, v in shapes.items() if k not in _TWIN_NAMES}
    for name, twin in WEIGHT_TWINS:
        if name in out:
            out[twin] = out[name]
    return out


def _with_weight_accumulators(accs: List[Accumulator], weighted: bool,
                              weight_term: int) -> List[Accumulator]:
    """``accs`` and, for a weighted item, the twin of each with the same
    multiplicity and ``max_term = weight_term``."""
    if not weighted:
        return accs
    return accs + [Accumulator(_TWIN_OF[a.name], a.multiplicity, int(weight_term))
                   for a in accs]


def _require_weight_q(name: str, ctx: RunContext) -> np.ndarray:
    """The run's ``q_p`` for a weighted item; refused when the context has none
    of the call's particles."""
    q = ctx.weight_q
    if q is None or np.shape(q) != (int(ctx.n_particles),):
        got = "none" if q is None else f"the shape {np.shape(q)}"
        raise ValueError(f"statistics item {name!r}: weighted: true needs the integer weights "
                         f"of the call's {int(ctx.n_particles)} particles in the run context "
                         f"(RunContext.weight_q), got {got}; valid: build the set with "
                         "particle_weights")
    return q


def _scatter_weights(acc: np.ndarray, idx: np.ndarray, q: np.ndarray) -> None:
    """Add ``q[j]`` at ``idx[..., j]``: ``idx`` is ``(n,)`` or, for a label
    item, ``(L, n)`` (one row per layer, layer-major), where every particle
    adds its ``q`` once per layer, row by row (no ``(L, n)`` weight array)."""
    idx = idx.astype(np.int64, copy=False)
    if idx.ndim == 1:
        scatter_add(acc, idx, q)
        return
    for row in idx:
        scatter_add(acc, row, q)


@njit(parallel=True, cache=True, nogil=True)
def _add_label_layers(count, outside, weight, outside_weight, sel, labels, flat,
                      stride_layer, stride_label, q, values, width, combine, skip_beyond):
    """Each worker owns disjoint layers of the destination arrays.

    ``skip_beyond``: a particle beyond a derived band is no contribution at all (else it goes to ``outside``).
    """
    has_seg = labels.size > 0
    s_lay = np.int64(stride_layer)
    s_lab = np.int64(stride_label)
    for layer in prange(outside.size):
        lay = np.int64(layer)
        offset = lay * s_lay
        missed = np.int64(0)
        missed_weight = np.int64(0)
        for i in range(sel.size):
            p = sel[i]
            if values is None:
                label = np.int64(labels[lay, p])
            else:
                segment = np.int64(labels[lay, p]) if has_seg else lay
                label = band_label(values[lay, p], width, segment, combine)
                if label < 0 and skip_beyond:
                    continue
            if label >= 0:
                base = flat[i]
                if base >= 0:
                    k = base + offset + label * s_lab
                    count[k] += 1
                    if q is not None:
                        weight[k] += q[i]
                    continue
            missed += 1
            if q is not None:
                missed_weight += q[i]
        outside[lay] += missed
        if q is not None:
            outside_weight[lay] += missed_weight


class _Binned(Statistic):
    """Dense int64 counts binned by the ``by`` keys at the post-step position.

    Subclasses choose the contributing particles of a step and the dims they
    append after the ``by`` dims (:meth:`_extra_dims`).
    """

    _skip_derived_outside: bool = False

    def __init__(self, spec: ItemSpec, inputs: ResolvedInputs) -> None:
        super().__init__(spec, inputs)
        self._labelled = "label" in spec.by
        labels = inputs.labels[spec.labels] if self._labelled else None
        self._n_layers = labels.n_layers if labels is not None else 1
        self._band = labels if isinstance(labels, DerivedLabels) else None
        self._weighted = _weighted(spec)
        self._ctx: Optional[RunContext] = None
        self._count: Optional[np.ndarray] = None
        self._outside: Optional[np.ndarray] = None
        self._weight: Optional[np.ndarray] = None
        self._outside_weight: Optional[np.ndarray] = None
        self._stride: Dict[str, int] = {}
        self._dims: Dict[str, Tuple[str, ...]] = {}

    # -- shapes ------------------------------------------------------------

    def _extra_dims(self, track_reason: bool) -> List[Tuple[str, int]]:
        """``(dim, length)`` appended after the ``by`` dims."""
        return []

    def shapes(self, *, windows: Mapping[str, Windows],
               cohort_table: Optional[Dict[str, np.ndarray]], three_d: bool,
               track_reason: bool) -> Dict[str, Tuple[Tuple[str, ...], Tuple[int, ...]]]:
        """``count``: the ``by`` dims (``label`` as ``layer, label``) plus the
        item's own dims; ``outside``: ``(layer,)`` for a label item, else ``()``;
        a weighted item adds their twins ``weight`` and ``outside_weight``."""
        sp, inp = self.spec, self.inputs
        dims: List[str] = []
        shape: List[int] = []
        for key in sp.by:
            if key == "cell":
                dims.append("cell")
                shape.append(int(inp.grids[sp.grid].n_cells))
            elif key == "label":
                lab = inp.labels[sp.labels]
                dims += ["layer", "label"]
                shape += [int(lab.n_layers), int(lab.n_labels)]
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
        for d, n in self._extra_dims(track_reason):
            dims.append(d)
            shape.append(int(n))
        odims: Tuple[str, ...] = ("layer",) if self._labelled else ()
        oshape: Tuple[int, ...] = (self._n_layers,) if self._labelled else ()
        return _with_weight_twins({"count": (tuple(dims), tuple(shape)),
                                   "outside": (odims, oshape)}, self._weighted)

    def accumulators(self, weight_term: int = 1) -> List[Accumulator]:
        """One contribution per label layer and step: multiplicity ``L``, term 1
        (the weight twins: term ``weight_term``)."""
        return _with_weight_accumulators([Accumulator("count", self._n_layers, 1),
                                          Accumulator("outside", self._n_layers, 1)],
                                         self._weighted, weight_term)

    # -- run ---------------------------------------------------------------

    def start(self, ctx: RunContext, state_in: Optional[Dict[str, np.ndarray]]) -> None:
        """Allocate the dense arrays of this leg (the item keeps no per-particle state)."""
        sh = self.shapes(windows=ctx.windows, cohort_table=ctx.cohort_table,
                         three_d=ctx.three_d, track_reason=ctx.track_reason)
        self._ctx = ctx
        self._dims = {name: dims for name, (dims, _shape) in sh.items()}
        cdims, cshape = sh["count"]
        self._count = np.zeros(cshape, dtype=np.int64)
        self._outside = np.zeros(sh["outside"][1], dtype=np.int64)
        self._stride = dict(zip(cdims, _strides(cshape)))
        if "group" in self.spec.by:
            _require_group(self.name, ctx)
        if "class" in self.spec.by:
            _require_hash_class(self.name, ctx)
        if self._weighted:
            _require_weight_q(self.name, ctx)
            self._weight = np.zeros(cshape, dtype=np.int64)
            self._outside_weight = np.zeros(sh["outside"][1], dtype=np.int64)

    def _require(self) -> RunContext:
        if self._ctx is None:
            raise RuntimeError(f"statistics item {self.name!r}: start() was not called")
        return self._ctx

    def _add(self, view: StepView, sel: np.ndarray,
             extra: Sequence[Tuple[str, np.ndarray]] = ()) -> None:
        """Add 1 per contribution of the particles ``sel`` (and per label layer)
        to its bin, or to ``outside`` when a key is -1.

        ``extra`` gives the int64 index of each particle of ``sel`` on the
        item's own dims (e.g. ``transition``).  A weighted item adds the
        particle's ``q_p`` to the twins at the same places.
        """
        if int(sel.size) == 0:
            return
        if self._n_layers > 1 or self._band is not None:
            flat, bad = self._base_index(view, sel, extra)
            flat[bad] = -1
            q = self._ctx.weight_q[sel] if self._weighted else None
            if self._band is None:
                labels = view.label(self.spec.labels)
                values, width, combine = None, 0.0, 0
            else:
                values, labels = view.band_end(self._band, sel)
                width, combine = self._band.definition.band_km, self._band.combine
            _add_label_layers(
                self._count.reshape(-1), self._outside,
                self._weight.reshape(-1) if self._weighted else None, self._outside_weight,
                sel, _NO_SEGMENT_LABELS if labels is None else labels, flat,
                self._stride["layer"], self._stride["label"], q,
                values, width, combine, self._skip_derived_outside,
            )
            return
        cidx, bad = self._index(view, sel, extra)
        if self._labelled:
            layer = np.arange(bad.shape[0], dtype=np.int64)[:, None]
            oidx = np.where(bad, layer, -1)
        else:
            oidx = np.where(bad, 0, -1)
        scatter_add(self._count, cidx.astype(np.int64, copy=False).reshape(-1))
        scatter_add(self._outside, oidx.astype(np.int64, copy=False).reshape(-1))
        if self._weighted:
            q = self._ctx.weight_q[sel]
            _scatter_weights(self._weight, cidx, q)
            _scatter_weights(self._outside_weight, oidx, q)

    def _index(self, view: StepView, sel: np.ndarray,
               extra: Sequence[Tuple[str, np.ndarray]] = ()) -> Tuple[np.ndarray, np.ndarray]:
        """``(cidx, bad)`` of the contributions of the particles ``sel``.

        ``cidx`` is the int64 flat index into ``count`` of each contribution,
        -1 outside every bin. The mask marks contributions to ``outside``.
        Both have the shape
        ``(L, n)`` for a label item (one row per label layer), else ``(n,)``.
        ``extra`` as for :meth:`_add`.
        """
        flat, bad = self._base_index(view, sel, extra)
        if self._labelled:
            lab = view.label(self.spec.labels)[:, sel].astype(np.int64)
            layer = np.arange(lab.shape[0], dtype=np.int64)[:, None]
            bad_l = bad[None, :] | (lab < 0)
            cidx = np.where(bad_l, -1, flat[None, :] + layer * self._stride["layer"]
                            + lab * self._stride["label"])
            return cidx, (bad_l & (lab >= 0)) if (self._band is not None and self._skip_derived_outside) else bad_l
        return np.where(bad, -1, flat), bad

    def _base_index(self, view: StepView, sel: np.ndarray,
                    extra: Sequence[Tuple[str, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray]:
        """Flat offsets and outside flags for the keys shared by all label layers."""
        n = int(sel.size)
        sp, st, ctx = self.spec, self._stride, self._ctx
        flat = np.zeros(n, dtype=np.int64)
        bad = np.zeros(n, dtype=bool)
        for key in sp.by:
            if key == "window":
                w = view.window_end(sp.window)
                if w < 0:
                    bad[:] = True
                else:
                    flat += w * st["window"]
                continue
            if key == "label":                      # per layer, below
                continue
            if key == "cell":
                idx = view.cell(sp.grid)[sel]
            elif key == "depth":
                idx = view.depth_bin(sp.depth_bins)[sel]
            elif key == "cohort":
                idx = ctx.cohort[sel]
            elif key == "group":
                idx = ctx.group[sel]
            elif key == "class":
                idx = ctx.hash_class[sel]
            else:                                   # age
                idx = view.age_bin_end(sp.age_bins)[sel]
            flat += idx.astype(np.int64) * st[key]
            bad |= idx < 0
        for dim, idx in extra:
            flat += idx * st[dim]
            bad |= idx < 0
        return flat, bad

    def commit(self) -> Dict[str, DenseArray]:
        """Copies of ``count`` and ``outside`` and, weighted, of their twins (this leg)."""
        self._require()
        out = {"count": DenseArray(self._count.copy(), self._dims["count"]),
               "outside": DenseArray(self._outside.copy(), self._dims["outside"])}
        if self._weighted:
            out["weight"] = DenseArray(self._weight.copy(), self._dims["weight"])
            out["outside_weight"] = DenseArray(self._outside_weight.copy(),
                                               self._dims["outside_weight"])
        return out

    def _extra_coords(self) -> Dict[str, np.ndarray]:
        return {}

    def coords(self) -> Dict[str, np.ndarray]:
        """The coordinates of the dense dims (see :meth:`coord_dims`)."""
        ctx = self._require()
        sp, inp = self.spec, self.inputs
        out: Dict[str, np.ndarray] = {}
        for key in sp.by:
            if key == "cell":
                out.update({k: np.asarray(v).copy()
                            for k, v in inp.grids[sp.grid].coords().items()})
            elif key == "label":
                lab = inp.labels[sp.labels]
                out["label"] = np.arange(lab.n_labels, dtype=np.int32)
                if lab.names is not None:
                    out["label_name"] = np.array(lab.names, dtype=str)
            elif key == "depth":
                e = inp.depth_bins[sp.depth_bins].edges
                out["depth_lo"], out["depth_hi"] = e[:-1].copy(), e[1:].copy()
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
        out.update(self._extra_coords())
        return out

    def coord_dims(self) -> Dict[str, str]:
        """The dim of each coordinate of :meth:`coords` (cohort table columns:
        ``cohort``; a coordinate without a listed dim raises ``KeyError``)."""
        return _coord_dims(self.coords(), self._ctx.cohort_table, self.spec.by, _COORD_DIM)


@register_item("counts")
class Counts(_Binned):
    """Particle-steps per bin.

    At every step that is sampled (``every_steps``; always for 1) and leaves
    ``min_follow_up_days`` of follow-up to the planned end of the run, every
    particle whose post-step status is in the item's status set adds 1 to
    the bin of its post-step position at the step end: ALIVE for ``status:
    alive`` (the default), ALIVE or BEACHED for ``alive_and_beached``, the
    named statuses for a list (``beached``, ``expired`` and the module
    statuses ``surfaced``, ``settled``, ``retired`` a run declares).
    """

    _skip_derived_outside: bool = True

    def __init__(self, spec: ItemSpec, inputs: ResolvedInputs) -> None:
        super().__init__(spec, inputs)
        opts = spec.options
        # the stored option: "alive", "alive_and_beached" or a tuple of names
        self._status: Union[str, Tuple[str, ...]] = opts.get("status", "alive")
        self._codes: Tuple[int, ...] = status_codes(self._status)
        self._every = int(opts.get("every_steps", 1))
        self._origin = opts.get("every_steps_origin")
        mfu = opts.get("min_follow_up_days")
        self._min_days: Optional[float] = None if mfu is None else float(mfu)
        self._phase = 0
        self._last_counted_g: Optional[int] = None

    def sample_spec(self) -> Optional[Tuple[int, Optional[Union[float, str]]]]:
        """``(every_steps, every_steps_origin)``; the origin is ``None`` or the
        configured ISO date; preflight checks the grid for N > 1 only."""
        return (self._every, self._origin)

    def _origin_seconds(self, ctx: RunContext) -> float:
        """The sampling origin on the clock axis, by the rule of preflight
        (``None``: 0.0; an ISO date on the calendar axis)."""
        if self._every <= 1 or self._origin is None:
            return 0.0
        if isinstance(self._origin, str):
            return _clock._origin_seconds(self._origin, ctx.clock,
                                          f"statistics item {self.name!r}: every_steps_origin")
        return float(self._origin)

    def start(self, ctx: RunContext, state_in: Optional[Dict[str, np.ndarray]]) -> None:
        super().start(ctx, state_in)
        # the phase preflight checked for N > 1 (0 for every_steps 1, wherever the run starts)
        self._phase = _clock.sample_phase(ctx.clock, self._every, self._origin_seconds(ctx))
        self._last_counted_g = (None if self._min_days is None else
                                _last_counted_g(ctx.planned_steps, ctx.clock.dt, self._min_days))

    def update(self, view: StepView) -> None:
        ctx = self._ctx
        g = view.g
        if self._every > 1 and not _clock.sampled(g, self._every, self._phase,
                                                  ctx.clock.direction):
            return
        if self._min_days is not None and not _clock.follow_up_ok(
                g, ctx.planned_steps, ctx.clock.dt, self._min_days):
            return
        keep = in_set(view.status1, self._codes)
        self._add(view, np.flatnonzero(keep))

    def attrs(self) -> Dict[str, object]:
        """``status`` (``alive`` or ``alive_and_beached``, else the list of
        names), ``every_steps``, ``sample_phase`` (N > 1 only),
        ``min_follow_up_days`` and ``last_counted_g`` (``None`` without a
        cutoff; -1 when no step qualifies), ``measure``."""
        self._require()
        out: Dict[str, object] = {"status": _status_attr(self._status),
                                  "every_steps": self._every}
        if self._every > 1:
            out["sample_phase"] = int(self._phase)
        out["min_follow_up_days"] = self._min_days
        out["last_counted_g"] = self._last_counted_g
        out["measure"] = "particle-samples" if self._every > 1 else "particle-steps"
        return out


def _last_counted_g(planned_steps: int, dt: float, min_days: float) -> int:
    """The last step ``g`` with ``follow_up_ok`` (-1: none); the predicate is
    non-increasing in ``g``, so the estimate is corrected by the predicate itself."""
    last = int(planned_steps) - 1
    g = last - int(math.ceil(min_days * 86400.0 / dt))
    g = min(max(g, -1), last)
    while g + 1 <= last and _clock.follow_up_ok(g + 1, planned_steps, dt, min_days):
        g += 1
    while g >= 0 and not _clock.follow_up_ok(g, planned_steps, dt, min_days):
        g -= 1
    return g


@register_item("failures")
class Failures(_Binned):
    """Observable status transitions per bin.

    One count per transition ALIVE→BEACHED, ALIVE→OUTSIDE or BEACHED→ALIVE
    (with ``time.max_age_days`` also ALIVE→EXPIRED and BEACHED→EXPIRED,
    :data:`TRANSITIONS_EXPIRY`; next to module statuses also the transitions
    of each declared one, :func:`failure_transitions`) between the pre-step
    and the post-hook status, binned at the post-hook
    position at the step end; the ``reason`` index is the index of the
    post-step reason code in the run's declared reasons (``reasons``; a code
    the run does not declare is not binned) when the run tracks them (an
    expiring SURFACED or LANDFAST particle carries reason 0).  A failure that the
    beaching hook remaps and resuspends within one call is not observable and
    not counted.
    """

    def _transitions(self) -> Tuple[Tuple[str, int, int], ...]:
        return failure_transitions(self.expiry, self.declared, self.reasons,
                                   self.releases_settled)

    def _extra_dims(self, track_reason: bool) -> List[Tuple[str, int]]:
        out = [("transition", len(self._transitions()))]
        if track_reason:
            out.append(("reason", len(self.reasons)))
        return out

    def start(self, ctx: RunContext, state_in: Optional[Dict[str, np.ndarray]]) -> None:
        """As every binned item; the code -> index table of the run's reasons is built once."""
        super().start(ctx, state_in)
        self._reason_lut = reason_lut(self.reasons)

    def update(self, view: StepView) -> None:
        s0, s1 = view.status0, view.status1
        changed = np.flatnonzero(s0 != s1)         # only these can make a transition
        if changed.size == 0:
            return
        a, b = s0[changed], s1[changed]
        t = np.full(changed.size, -1, dtype=np.int64)
        for k, (_name, before, after) in enumerate(self._transitions()):
            t[(a == before) & (b == after)] = k
        hit = t >= 0
        sel = changed[hit]
        if sel.size == 0:
            return
        extra = [("transition", t[hit])]
        if self._ctx.track_reason:
            r = view.reason1[sel].astype(np.int64)
            lut = self._reason_lut
            ok = (r >= 0) & (r < lut.size)
            extra.append(("reason", np.where(ok, lut[np.where(ok, r, 0)], -1)))
        self._add(view, sel, extra)

    def _extra_coords(self) -> Dict[str, np.ndarray]:
        out = {"transition": np.array([name for name, _, _ in self._transitions()],
                                      dtype=str)}
        if self._ctx.track_reason:
            out["reason"] = np.array(self.reasons, dtype=np.int32)
        return out

    def attrs(self) -> Dict[str, object]:
        """``measure = "transitions"``."""
        self._require()
        return {"measure": "transitions"}


#: The coordinate of the ``end_state`` dim of a ``snapshots`` item, in this order.
END_STATES: Tuple[str, ...] = ("beached", "outside")
#: The codes 0, 1, 2, 3 of the ``state`` column in a ``snapshots`` positions table.
POSITION_STATES: Tuple[str, ...] = ("not_reached", "alive", "beached", "outside")
#: :data:`END_STATES` of an item with the flag ``expiry`` (``time.max_age_days``):
#: ``ended`` index 2 is the expired status.
END_STATES_EXPIRY: Tuple[str, ...] = END_STATES + ("expired",)
#: :data:`POSITION_STATES` of an item with the flag ``expiry``: code 4 is expired.
POSITION_STATES_EXPIRY: Tuple[str, ...] = POSITION_STATES + ("expired",)


def snapshot_end_states(expiry: bool, declared: Tuple[int, ...],
                        counted: Tuple[int, ...]) -> Tuple[str, ...]:
    """The ``end_state`` coordinate of a ``snapshots`` item.

    :data:`END_STATES` (with ``expiry``: :data:`END_STATES_EXPIRY`), then the
    name of every declared module status not in ``counted``, in code order.

    Parameters
    ----------
    expiry : bool
        The run sets ``time.max_age_days``.
    declared : tuple of int
        The module statuses (6-8) the run's modules declare.
    counted : tuple of int
        The status codes of the item's status set.

    Returns
    -------
    tuple of str
    """
    base = END_STATES_EXPIRY if expiry else END_STATES
    counted_set = {int(c) for c in counted}
    return base + tuple(status_to_string(c) for c in sorted({int(c) for c in declared})
                        if c not in counted_set)


def snapshot_position_states(expiry: bool, declared: Tuple[int, ...]) -> Tuple[str, ...]:
    """The names of the codes of a ``snapshots`` positions table (``state``).

    :data:`POSITION_STATES` (with ``expiry``: :data:`POSITION_STATES_EXPIRY`),
    then every declared module status in code order; the code of a status is
    its position in the list (0 ``not_reached``).

    Parameters
    ----------
    expiry : bool
        The run sets ``time.max_age_days``.
    declared : tuple of int
        The module statuses (6-8) the run's modules declare.

    Returns
    -------
    tuple of str
    """
    base = POSITION_STATES_EXPIRY if expiry else POSITION_STATES
    return base + tuple(status_to_string(c) for c in sorted({int(c) for c in declared}))


@register_item("snapshots")
class Snapshots(_Binned):
    """Where the particles are at given ages (``ages_days``).

    Age ``k`` lies ``n_k = ages_days[k] * 86400 / dt`` whole steps after the
    release (:func:`~kelp.statistics.config.snapshot_steps`).  At the end of
    global step ``g`` every particle with ``g - r + 1 = n_k``, ``r =
    max(release_step, 0)``, is counted once for age ``k``, by its post-hook
    status:

    - with ``cohort`` in ``by``, a particle without a cohort (-1) adds 1 to
      ``no_cohort[k]``, whatever its status;
    - else a particle whose status is in the item's status set (ALIVE; with
      ``status: alive_and_beached`` also BEACHED; a list names the statuses,
      always with ``alive``) adds 1 to
      ``count`` at the post-hook position by the ``by`` keys (label items:
      once per layer; ``window``: the window of the step end), or to
      ``outside[k(, cohort)(, group)(, class)(, layer)]`` when a key is -1;
    - else BEACHED adds 1 to ``ended[k(, cohort)(, group)(, class), 0]`` and
      OUTSIDE to ``ended[k(, cohort)(, group)(, class), 1]`` (:data:`END_STATES`);
      with ``time.max_age_days`` (flag ``expiry``) EXPIRED adds 1 to index 2
      (:data:`END_STATES_EXPIRY`); every module status the run declares and
      the set does not name has a column of its own after these
      (:func:`snapshot_end_states`).  A named BEACHED (or EXPIRED) keeps its
      column, always 0.  A particle whose maximum age is ``N``
      steps is ALIVE at the end of its last step of motion (age ``N``) and
      counted there at its position; it is EXPIRED from age ``N + 1``.

    With ``per_particle`` the positions table code of a particle is the
    position of its post-hook status in ``position_states``
    (:func:`snapshot_position_states`).

    Each particle meets each age at most once in a run, so the item keeps no
    per-particle state and legs, shards and jobs add exactly.  Row sum: for
    every age and cohort (per layer for a label item), ``count`` summed over
    its other dims plus ``outside`` plus ``ended`` summed over ``end_state``
    is the number of particles of the cohort that reached the age within the
    run; with ``no_cohort`` over all cohorts, every particle that reached it.
    With ``weighted: true`` the twins ``weight``, ``outside_weight``,
    ``ended_weight`` and ``no_cohort_weight`` add the particle's ``q_p`` at
    the same places.
    """

    def __init__(self, spec: ItemSpec, inputs: ResolvedInputs) -> None:
        super().__init__(spec, inputs)
        opts = spec.options
        # the stored option: "alive", "alive_and_beached" or a tuple of names
        self._status: Union[str, Tuple[str, ...]] = opts.get("status", "alive")
        self._codes: Tuple[int, ...] = status_codes(self._status)
        # status -> ended index / positions code; formed in start (the flags
        # expiry and declared are set after construction)
        self._end_lut: Optional[np.ndarray] = None
        self._pos_lut: Optional[np.ndarray] = None
        self._ages = tuple(float(a) for a in opts["ages_days"])
        self._per_particle: bool = bool(opts.get("per_particle", False))
        self._by_cohort = "cohort" in spec.by
        self._by_group = "group" in spec.by
        self._by_class = "class" in spec.by
        self._steps: Optional[np.ndarray] = None
        self._ended: Optional[np.ndarray] = None
        self._no_cohort: Optional[np.ndarray] = None
        self._ended_weight: Optional[np.ndarray] = None
        self._no_cohort_weight: Optional[np.ndarray] = None
        self._ostride: Dict[str, int] = {}
        self._estride: Dict[str, int] = {}
        self._pos_lon: Optional[np.ndarray] = None
        self._pos_lat: Optional[np.ndarray] = None
        self._pos_z: Optional[np.ndarray] = None
        self._pos_state: Optional[np.ndarray] = None

    def state_bytes_for(self, n_particles: int, *, three_d: bool) -> int:
        """Bytes of per-particle positions state: ``P * n_ages * (25 in 3-D,
        17 in 2-D)`` with ``per_particle``, else 0."""
        if not self._per_particle:
            return 0
        return int(n_particles) * len(self._ages) * (25 if three_d else 17)

    def state_bytes(self, n_particles: int) -> int:
        """Per-particle positions state bytes (3-D bound; see :meth:`state_bytes_for`)."""
        return self.state_bytes_for(n_particles, three_d=True)

    def check_plan(self, clock: StatsClock, path: str) -> None:
        """Refuse ages that are not whole, distinct steps of ``clock.dt``."""
        snapshot_steps(self._ages, clock.dt, path)

    def _extra_dims(self, track_reason: bool) -> List[Tuple[str, int]]:
        return [("snapshot_age", len(self._ages))]

    def _end_states(self) -> Tuple[str, ...]:
        return snapshot_end_states(self.expiry, self.declared, self._codes)

    def _position_states(self) -> Tuple[str, ...]:
        return snapshot_position_states(self.expiry, self.declared)

    def shapes(self, *, windows: Mapping[str, Windows],
               cohort_table: Optional[Dict[str, np.ndarray]], three_d: bool,
               track_reason: bool) -> Dict[str, Tuple[Tuple[str, ...], Tuple[int, ...]]]:
        """``count``: the ``by`` dims (``label`` as ``layer, label``) and
        ``snapshot_age`` last; ``outside``: ``(snapshot_age[, cohort][,
        group][, class][, layer])``; ``ended``: ``(snapshot_age[, cohort][,
        group][, class], end_state)``;
        ``no_cohort``: ``(snapshot_age,)``, with ``cohort`` in ``by`` only;
        a weighted item adds the twin of each after them."""
        out = super().shapes(windows=windows, cohort_table=cohort_table, three_d=three_d,
                             track_reason=track_reason)
        k = len(self._ages)
        lead_d: Tuple[str, ...] = ("snapshot_age",)
        lead_s: Tuple[int, ...] = (k,)
        if self._by_cohort:
            lead_d += ("cohort",)
            lead_s += (_n_cohorts(cohort_table, self.name),)
        if self._by_group:
            lead_d += ("group",)
            lead_s += (_n_groups(self.inputs, self.name),)
        if self._by_class:
            lead_d += ("class",)
            lead_s += (_n_classes(self.inputs, self.name),)
        odims, oshape = lead_d, lead_s
        if self._labelled:
            odims, oshape = odims + ("layer",), oshape + (self._n_layers,)
        out["outside"] = (odims, oshape)
        out["ended"] = (lead_d + ("end_state",), lead_s + (len(self._end_states()),))
        if self._by_cohort:
            out["no_cohort"] = (("snapshot_age",), (k,))
        return _with_weight_twins(out, self._weighted)

    def accumulators(self, weight_term: int = 1) -> List[Accumulator]:
        """``count`` and ``outside`` with one contribution per label layer
        (multiplicity ``L``), ``ended`` and ``no_cohort`` with one; term 1
        (the weight twins: term ``weight_term``)."""
        out = [Accumulator("count", self._n_layers, 1),
               Accumulator("outside", self._n_layers, 1),
               Accumulator("ended", 1, 1)]
        if self._by_cohort:
            out.append(Accumulator("no_cohort", 1, 1))
        return _with_weight_accumulators(out, self._weighted, weight_term)

    def start(self, ctx: RunContext, state_in: Optional[Dict[str, np.ndarray]]) -> None:
        """Allocate the leg's arrays, resolve ``n_k`` from ``ctx.clock.dt``
        and, with ``per_particle``, allocate or restore the positions table."""
        super().start(ctx, state_in)
        self._end_lut = _status_lut(self._end_states())
        self._pos_lut = _status_lut(self._position_states()[1:], first=1, fill=0)
        self._steps = np.asarray(snapshot_steps(self._ages, ctx.clock.dt,
                                                f"statistics item {self.name!r}"),
                                 dtype=np.int64)
        sh = self.shapes(windows=ctx.windows, cohort_table=ctx.cohort_table,
                         three_d=ctx.three_d, track_reason=ctx.track_reason)
        self._ostride = dict(zip(sh["outside"][0], _strides(sh["outside"][1])))
        self._ended = np.zeros(sh["ended"][1], dtype=np.int64)
        self._estride = dict(zip(sh["ended"][0], _strides(sh["ended"][1])))
        self._no_cohort = (np.zeros(sh["no_cohort"][1], dtype=np.int64)
                           if "no_cohort" in sh else None)
        if self._weighted:
            self._ended_weight = np.zeros(sh["ended"][1], dtype=np.int64)
            self._no_cohort_weight = (np.zeros(sh["no_cohort"][1], dtype=np.int64)
                                      if "no_cohort" in sh else None)
        self._pos_lon = self._pos_lat = self._pos_z = self._pos_state = None
        if not self._per_particle:
            return
        shape = (int(ctx.n_particles), len(self._ages))
        pos_cols: List[Tuple[str, type, float]] = [
            ("pos_lon", np.float64, np.nan),
            ("pos_lat", np.float64, np.nan),
        ]
        if ctx.three_d:
            pos_cols.append(("pos_z", np.float64, np.nan))
        pos_cols.append(("pos_state", np.int8, 0))
        cols: Dict[str, np.ndarray] = {}
        for col, dtype, fill in pos_cols:
            if state_in is None:
                cols[col] = np.full(shape, fill, dtype=dtype)
                continue
            if col not in state_in:
                raise ValueError(
                    f"statistics item {self.name!r}: the restart has no array "
                    f"'{self.name}/{col}', which snapshots per_particle needs; valid: "
                    f"{', '.join(c for c, _, _ in pos_cols)}")
            a = np.asarray(state_in[col])
            if a.shape != shape:
                raise ValueError(
                    f"statistics item {self.name!r}: the restart array "
                    f"'{self.name}/{col}' has the shape {a.shape}; valid: {shape} "
                    "(particles, snapshot_age)")
            cols[col] = np.array(a, dtype=dtype, order="C", copy=True)
        self._pos_lon = cols["pos_lon"]
        self._pos_lat = cols["pos_lat"]
        self._pos_z = cols.get("pos_z")
        self._pos_state = cols["pos_state"]

    def update(self, view: StepView) -> None:
        ctx = self._ctx
        steps = self._steps
        n = (view.g + 1) - ctx.release_step                       # int64 (P,): age in steps
        k = np.searchsorted(steps, n)                             # the steps n_k increase
        np.minimum(k, steps.size - 1, out=k)
        sel = np.flatnonzero(steps[k] == n)
        if sel.size == 0:
            return
        k = k[sel].astype(np.int64)
        if self._per_particle:
            code = _lookup(self._pos_lut, view.status1[sel], 0).astype(np.int8)
            self._pos_lon[sel, k] = view.lon1[sel]
            self._pos_lat[sel, k] = view.lat1[sel]
            if self._pos_z is not None:
                self._pos_z[sel, k] = view.z1[sel]
            self._pos_state[sel, k] = code
        q = ctx.weight_q[sel] if self._weighted else None      # q_p of the matched particles
        coh = None
        if self._by_cohort:
            coh = ctx.cohort[sel].astype(np.int64)
            none = coh < 0
            if none.any():
                scatter_add(self._no_cohort, k[none])
                if q is not None:
                    scatter_add(self._no_cohort_weight, k[none], q[none])
                keep = ~none
                sel, k, coh = sel[keep], k[keep], coh[keep]
                if q is not None:
                    q = q[keep]
                if sel.size == 0:
                    return
        grp = ctx.group[sel].astype(np.int64) if self._by_group else None
        cls = ctx.hash_class[sel].astype(np.int64) if self._by_class else None
        s1 = view.status1[sel]
        counted = in_set(s1, self._codes)
        if counted.any():
            ks = k[counted]
            cidx, bad = self._index(view, sel[counted], [("snapshot_age", ks)])
            os_ = self._ostride
            obase = ks * os_["snapshot_age"]
            if coh is not None:
                obase = obase + coh[counted] * os_["cohort"]
            if grp is not None:
                obase = obase + grp[counted] * os_["group"]
            if cls is not None:
                obase = obase + cls[counted] * os_["class"]
            if self._labelled:
                layer = np.arange(bad.shape[0], dtype=np.int64)[:, None]
                oidx = np.where(bad, obase[None, :] + layer * os_["layer"], -1)
            else:
                oidx = np.where(bad, obase, -1)
            scatter_add(self._count, cidx.astype(np.int64, copy=False).reshape(-1))
            scatter_add(self._outside, oidx.astype(np.int64, copy=False).reshape(-1))
            if q is not None:
                qc = q[counted]
                _scatter_weights(self._weight, cidx, qc)
                _scatter_weights(self._outside_weight, oidx, qc)
        # the column of the status of each particle not counted (-1: none)
        end = np.full(sel.size, -1, dtype=np.int64)
        rest = ~counted
        end[rest] = _lookup(self._end_lut, s1[rest], -1)
        hit = end >= 0
        if hit.any():
            es = self._estride
            eidx = k[hit] * es["snapshot_age"] + end[hit] * es["end_state"]
            if coh is not None:
                eidx = eidx + coh[hit] * es["cohort"]
            if grp is not None:
                eidx = eidx + grp[hit] * es["group"]
            if cls is not None:
                eidx = eidx + cls[hit] * es["class"]
            scatter_add(self._ended, eidx)
            if q is not None:
                scatter_add(self._ended_weight, eidx, q[hit])

    def commit(self) -> Dict[str, DenseArray]:
        """Copies of ``count``, ``outside``, ``ended`` and ``no_cohort`` and,
        weighted, of their twins (this leg), in the order of :meth:`shapes`."""
        out = super().commit()
        out["ended"] = DenseArray(self._ended.copy(), self._dims["ended"])
        if self._no_cohort is not None:
            out["no_cohort"] = DenseArray(self._no_cohort.copy(), self._dims["no_cohort"])
        if self._weighted:
            out["ended_weight"] = DenseArray(self._ended_weight.copy(),
                                             self._dims["ended_weight"])
            if self._no_cohort_weight is not None:
                out["no_cohort_weight"] = DenseArray(self._no_cohort_weight.copy(),
                                                     self._dims["no_cohort_weight"])
        return {name: out[name] for name in self._dims}

    def state_out(self) -> Dict[str, StateArray]:
        """Per-particle positions state (``pos_lon``, ``pos_lat``, ``pos_z``
        in 3-D, ``pos_state``); empty without ``per_particle``."""
        self._require()
        if not self._per_particle:
            return {}
        dims = ("particle", "snapshot_age")
        out: Dict[str, StateArray] = {
            "pos_lon": StateArray(self._pos_lon.copy(), dims),
            "pos_lat": StateArray(self._pos_lat.copy(), dims),
        }
        if self._pos_z is not None:
            out["pos_z"] = StateArray(self._pos_z.copy(), dims)
        out["pos_state"] = StateArray(self._pos_state.copy(), dims)
        return out

    def write_open_state(self) -> Dict[str, StateArray]:
        """End-of-store positions table ``(particle, snapshot_age)`` plus the
        ``ages_days`` coordinate; empty without ``per_particle``."""
        self._require()
        if not self._per_particle:
            return {}
        dims = ("particle", "snapshot_age")
        out: Dict[str, StateArray] = {
            "lon": StateArray(self._pos_lon.copy(), dims),
            "lat": StateArray(self._pos_lat.copy(), dims),
        }
        if self._pos_z is not None:
            out["z"] = StateArray(self._pos_z.copy(), dims)
        out["state"] = StateArray(self._pos_state.copy(), dims)
        out["ages_days"] = StateArray(np.array(self._ages, dtype=np.float64), ("snapshot_age",))
        return out

    def _extra_coords(self) -> Dict[str, np.ndarray]:
        return {"ages_days": np.array(self._ages, dtype=np.float64),
                "end_state": np.array(self._end_states(), dtype=str)}

    def attrs(self) -> Dict[str, object]:
        """``measure = "particles at age"``, ``status`` (``alive`` or
        ``alive_and_beached``, else the list of names), ``snapshot_steps``
        (the resolved ``n_k``) and, with ``per_particle``,
        ``position_states`` (:func:`snapshot_position_states`)."""
        self._require()
        out: Dict[str, object] = {
            "measure": "particles at age",
            "status": _status_attr(self._status),
            "snapshot_steps": [int(s) for s in self._steps],
        }
        if self._per_particle:
            out["position_states"] = list(self._position_states())
        return out


# ===========================================================================
# Crossing items: ``crossings`` (section lines) and ``horizon_crossings``
# ===========================================================================

#: ``direction`` of a section-line crossing (item attribute ``direction_convention``).
LINES_DIRECTION_CONVENTION = (
    "0: from the - side to the + side (the + side is on the left of the line's vertex "
    "order); 1: the reverse; in physical time, also in a backward run")
#: ``direction`` of a horizon crossing.
HORIZON_DIRECTION_CONVENTION = (
    "0: downward (z increasing through the horizon); 1: upward; in physical time, also in "
    "a backward run")
#: Which crossing of a particle is its first and its last (attribute ``first_last_order``).
FIRST_LAST_ORDER = "the run's order of steps"

#: The dim of each coordinate of a crossing item (cohort table columns: ``cohort``).
_EVENT_COORD_DIM = dict(_COORD_DIM, line="line", line_segment="line_segment",
                        direction="direction")

#: The per-particle summary of a ``crossings`` item with ``per_particle: true``, dims
#: ``(particle, line)``: ``(name, dtype, value of a missing entry)``.  An entry is
#: missing exactly when its ``count`` is 0; ``g`` has no sentinel value.  ``net`` is
#: the number of crossings in direction 0 minus that in direction 1 (physical time).
SUMMARY_COLUMNS: Tuple[Tuple[str, type, float], ...] = (
    ("count", np.int64, 0), ("net", np.int64, 0),
    ("first_g", np.int64, 0), ("first_frac", np.float64, np.nan),
    ("first_direction", np.int8, 0), ("first_segment", np.int32, 0),
    ("last_g", np.int64, 0), ("last_frac", np.float64, np.nan),
    ("last_direction", np.int8, 0), ("last_segment", np.int32, 0),
)

#: The first line reached of a ``crossings`` item with ``first_of_set: true``, dims
#: ``(particle,)``: ``(name, dtype, value while the particle has no hit)``.
#: ``first_hit_line`` indexes the item's ``line`` coordinate; ``first_hit_direction``
#: is in physical time, as the rows (21 bytes per particle).
FIRST_HIT_COLUMNS: Tuple[Tuple[str, type, float], ...] = (
    ("first_hit_line", np.int32, -1), ("first_hit_g", np.int64, -1),
    ("first_hit_frac", np.float64, np.nan), ("first_hit_direction", np.int8, -1),
)
#: Which crossing of a particle is its first line reached (attribute ``first_hit_order``).
FIRST_HIT_ORDER = "the run's order of steps; within a step by frac, then piece"

#: The event rows of a ``crossings`` item with ``log: true``.
ROW_COLUMNS: Tuple[Tuple[str, type], ...] = (
    ("particle", np.int64), ("line", np.int32), ("segment", np.int32), ("piece", np.int32),
    ("g", np.int64), ("frac", np.float64), ("ordinal", np.int32), ("direction", np.int8),
    ("lon", np.float64), ("lat", np.float64), ("z", np.float64),
)

#: The event rows of a ``horizon_crossings`` item with ``log: true``.
HORIZON_ROW_COLUMNS: Tuple[Tuple[str, type], ...] = (
    ("particle", np.int64),
    ("g", np.int64), ("frac", np.float64), ("ordinal", np.int32), ("direction", np.int8),
    ("lon", np.float64), ("lat", np.float64), ("z", np.float64),
)

#: Units of the velocity components in ``log_properties``.
_VELOCITY_UNITS: Mapping[str, str] = {"u": "m s-1", "v": "m s-1", "w": "m s-1"}

__all__ += ["LINES_DIRECTION_CONVENTION", "HORIZON_DIRECTION_CONVENTION", "FIRST_LAST_ORDER",
            "SUMMARY_COLUMNS", "FIRST_HIT_COLUMNS", "FIRST_HIT_ORDER", "ROW_COLUMNS",
            "HORIZON_ROW_COLUMNS", "event_property"]


def event_property(x0: np.ndarray, x1: np.ndarray, frac: np.ndarray) -> np.ndarray:
    """Interpolate a sampled property linearly to an event's step fraction.

    Returns ``x0`` where ``frac == 0.0``, ``x1`` where ``frac == 1.0``, and
    ``x0 + frac * (x1 - x0)`` elsewhere (a NaN at either end yields NaN).

    Parameters
    ----------
    x0, x1, frac : array_like
        Step-start sample, step-end sample and event fraction in ``[0, 1]``.

    Returns
    -------
    numpy.ndarray
        float64 array of interpolated property values.
    """
    a = np.asarray(x0, dtype=np.float64)
    b = np.asarray(x1, dtype=np.float64)
    f = np.asarray(frac, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        mid = a + f * (b - a)
    return np.where(f == 0.0, a, np.where(f == 1.0, b, mid))


def _row_columns_with_props(base_columns: Sequence[Tuple[str, type]],
                            properties: Sequence[str]) -> Dict[str, np.dtype]:
    """``base_columns`` followed by ``prop_<name>`` (float64) for each property."""
    cols = {col: np.dtype(dtype) for col, dtype in base_columns}
    for name in properties:
        cols[f"prop_{name}"] = np.dtype(np.float64)
    return cols


def _add_row_properties(row: Dict[str, np.ndarray], view: StepView, particle: np.ndarray,
                        frac: np.ndarray, properties: Sequence[str]) -> None:
    """Sample ``properties`` at step start and end for ``particle`` alone and
    attach ``prop_<name>`` to ``row``."""
    mask = np.zeros(view.status0.shape[0], dtype=bool)
    mask[particle] = True
    for name in properties:
        x0 = view.sample(name, "start", mask)
        x1 = view.sample(name, "end", mask)
        row[f"prop_{name}"] = event_property(x0[particle], x1[particle], frac)


def _log_property_attrs(properties: Sequence[str],
                        ctx: RunContext) -> List[List[Optional[str]]]:
    """``[[name, units or None], ...]`` for the ``log_properties`` item attribute."""
    out: List[List[Optional[str]]] = []
    for name in properties:
        units = _VELOCITY_UNITS.get(name)
        if units is None:
            units = ctx.variable_units.get(name) or None
        out.append([str(name), units])
    return out


#: The post-hook statuses of an eligible crossing step: every status but
#: OUTSIDE (a failed step reverts the position) and NOT_RELEASED.
_CROSSING_POST: Tuple[int, ...] = (_ALIVE, _BEACHED, _EXPIRED, _SURFACED, _SETTLED, _RETIRED)


def _crossing_eligible(view: StepView, releases_settled: bool) -> np.ndarray:
    """bool ``(P,)``: pre-step status mobile (ALIVE or SURFACED,
    ``MOBILE_STATUSES``), with ``releases_settled`` also SETTLED, post-hook
    status ALIVE, BEACHED, EXPIRED, SURFACED, SETTLED or RETIRED (not
    OUTSIDE), and moved.

    ``releases_settled`` (``DeclaredCodes.releases_settled``): a module of the
    run lets settled particles move again.  Such a particle moves where it is
    lifted off the bed or where the bed under it changes its depth (sigma or
    moving layers); both are vertical, and without them the way up of a grain
    would be missing beside its fall.  In any other run a step begun at rest
    is no crossing.

    A particle released in the step is ALIVE in the pre-step state, at its
    release position.  A particle that expires keeps its position in that
    step, so ``moved`` excludes it in a run.  ``moved`` is the cheap last
    filter: an unmoved particle cannot change a side.  The statuses 6-8
    exist only in a run whose modules declare them.
    """
    before = MOBILE_STATUSES + ((_SETTLED,) if releases_settled else ())
    ok = in_set(view.status0, before) & in_set(view.status1, _CROSSING_POST)
    if ok.any():
        ok &= view.moved
    return ok


def _physical_direction(step_direction: np.ndarray, run_direction: int) -> np.ndarray:
    """int8: the direction in physical time (the step direction flipped in a backward run)."""
    d = np.asarray(step_direction, dtype=np.int8)
    return d.copy() if run_direction > 0 else (1 - d).astype(np.int8)


def _rank_within_particle(particle: np.ndarray) -> np.ndarray:
    """int32 rank of each entry among the entries of its particle (``particle`` grouped)."""
    n = particle.size
    idx = np.arange(n, dtype=np.int64)
    head = np.ones(n, dtype=bool)
    head[1:] = particle[1:] != particle[:-1]
    return (idx - np.maximum.accumulate(np.where(head, idx, 0))).astype(np.int32)


class _EventItem(Statistic):
    """Dense int64 counts of crossing events, binned by the ``by`` keys at the event.

    ``window`` is the window of the event time ``clock.time(g, frac)``,
    ``age`` the age bin of ``age_seconds(g, frac, r, dt)``, ``cohort`` the
    particle's cohort; the subclasses give their own keys.  An event with any
    key ``-1`` (or outside the item's area) adds 1 to ``outside``.  With
    ``weighted: true`` the twins ``weight`` and ``outside_weight`` add the
    crossing particle's ``q_p`` per event at the same places.
    """

    window_rule = "event"

    def __init__(self, spec: ItemSpec, inputs: ResolvedInputs) -> None:
        super().__init__(spec, inputs)
        self._weighted = _weighted(spec)
        self._ctx: Optional[RunContext] = None
        self._count: Optional[np.ndarray] = None
        self._outside: Optional[np.ndarray] = None
        self._weight: Optional[np.ndarray] = None
        self._outside_weight: Optional[np.ndarray] = None
        self._stride: Dict[str, int] = {}
        self._dims: Dict[str, Tuple[str, ...]] = {}

    def _own_key_size(self, key: str) -> int:
        """Length of a ``by`` dim that only this item type has."""
        raise ValueError(f"statistics item {self.name!r}: by key {key!r} is not available "
                         f"for a {self.type} item")

    def _multiplicity(self) -> int:
        """Events one particle can make in one step."""
        return 1

    def shapes(self, *, windows: Mapping[str, Windows],
               cohort_table: Optional[Dict[str, np.ndarray]], three_d: bool,
               track_reason: bool) -> Dict[str, Tuple[Tuple[str, ...], Tuple[int, ...]]]:
        """``count``: one dim per ``by`` key, in the listed order; ``outside``: ``()``;
        a weighted item adds their twins ``weight`` and ``outside_weight``."""
        sp, inp = self.spec, self.inputs
        dims: List[str] = []
        shape: List[int] = []
        for key in sp.by:
            if key == "direction":
                n = 2
            elif key == "depth":
                n = inp.depth_bins[sp.depth_bins].n
            elif key == "window":
                n = windows[sp.window].keys.size
            elif key == "cohort":
                n = _n_cohorts(cohort_table, self.name)
            elif key == "age":
                n = inp.age_bins[sp.age_bins].n
            elif key == "group":
                n = _n_groups(inp, self.name)
            elif key == "class":
                n = _n_classes(inp, self.name)
            else:
                n = self._own_key_size(key)
            dims.append(key)
            shape.append(int(n))
        return _with_weight_twins({"count": (tuple(dims), tuple(shape)), "outside": ((), ())},
                                  self._weighted)

    def accumulators(self, weight_term: int = 1) -> List[Accumulator]:
        """``count`` and ``outside``, each with the item's events per particle and
        step, term 1 (the weight twins: term ``weight_term``)."""
        m = self._multiplicity()
        return _with_weight_accumulators([Accumulator("count", m, 1),
                                          Accumulator("outside", m, 1)],
                                         self._weighted, weight_term)

    def start(self, ctx: RunContext, state_in: Optional[Dict[str, np.ndarray]]) -> None:
        """Allocate the dense arrays of this leg."""
        sh = self.shapes(windows=ctx.windows, cohort_table=ctx.cohort_table,
                         three_d=ctx.three_d, track_reason=ctx.track_reason)
        self._ctx = ctx
        self._dims = {name: dims for name, (dims, _shape) in sh.items()}
        cdims, cshape = sh["count"]
        self._count = np.zeros(cshape, dtype=np.int64)
        self._outside = np.zeros((), dtype=np.int64)
        self._stride = dict(zip(cdims, _strides(cshape)))
        if "group" in self.spec.by:
            _require_group(self.name, ctx)
        if "class" in self.spec.by:
            _require_hash_class(self.name, ctx)
        if self._weighted:
            _require_weight_q(self.name, ctx)
            self._weight = np.zeros(cshape, dtype=np.int64)
            self._outside_weight = np.zeros((), dtype=np.int64)

    def _require(self) -> RunContext:
        if self._ctx is None:
            raise RuntimeError(f"statistics item {self.name!r}: start() was not called")
        return self._ctx

    def _bin(self, g: int, particle: np.ndarray, frac: np.ndarray,
             keys: Mapping[str, np.ndarray], bad: Optional[np.ndarray] = None) -> None:
        """Add 1 per event to its bin, or to ``outside`` when a key is -1 or ``bad``
        (a weighted item: the particle's ``q_p`` to the twins as well).

        ``keys`` holds the int index of every event on the item's own dims;
        ``window``, ``cohort`` and ``age`` are computed here.
        """
        ctx = self._ctx
        flat, bad = self._by_flat(g, particle, frac, keys, bad)
        cidx = np.where(bad, -1, flat).astype(np.int64, copy=False)
        oidx = np.where(bad, 0, -1).astype(np.int64)
        scatter_add(self._count, cidx)
        scatter_add(self._outside, oidx)
        if self._weighted:
            q = ctx.weight_q[particle]                     # one q_p per event
            scatter_add(self._weight, cidx, q)
            scatter_add(self._outside_weight, oidx, q)

    def _by_flat(self, g: int, particle: np.ndarray, frac: np.ndarray,
                 keys: Mapping[str, np.ndarray],
                 bad: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        """The flat index of every event over the ``by`` dims, and its "bad" mask.

        Parameters
        ----------
        g : int
            Global step of the events.
        particle : numpy.ndarray
            Local particle index of every event.
        frac : numpy.ndarray
            Step fraction of every event.
        keys : mapping
            The int index of every event on the item's own ``by`` dims;
            ``window`` (of ``clock.time(g, frac)``), ``cohort``, ``group``,
            ``class`` and ``age`` (at ``(g, frac)``) are computed here.
        bad : numpy.ndarray, optional
            bool per event, already outside (or-ed with the keys' ``-1``).

        Returns
        -------
        (numpy.ndarray, numpy.ndarray)
            int64 ``sum(index * stride)`` over the ``by`` keys with the
            strides of ``self._stride`` (0 without ``by`` keys; meaningless
            where bad), and bool: a key of ``-1`` or ``bad``.
        """
        ctx, sp, inp, st = self._ctx, self.spec, self.inputs, self._stride
        n = int(particle.size)
        flat = np.zeros(n, dtype=np.int64)
        bad = np.zeros(n, dtype=bool) if bad is None else np.array(bad, dtype=bool)
        for key in sp.by:
            if key == "window":
                idx = ctx.windows[sp.window].index(ctx.clock.time(g, frac))
            elif key == "cohort":
                idx = ctx.cohort[particle]
            elif key == "group":
                idx = ctx.group[particle]
            elif key == "class":
                idx = ctx.hash_class[particle]
            elif key == "age":
                idx = inp.age_bins[sp.age_bins].index(
                    _clock.age_seconds(g, frac, ctx.release_step[particle], ctx.clock.dt))
            else:
                idx = keys[key]
            idx = np.asarray(idx).astype(np.int64, copy=False)
            flat += idx * st[key]
            bad |= idx < 0
        return flat, bad

    def commit(self) -> Dict[str, DenseArray]:
        """Copies of ``count`` and ``outside`` and, weighted, of their twins (this leg)."""
        self._require()
        out = {"count": DenseArray(self._count.copy(), self._dims["count"]),
               "outside": DenseArray(self._outside.copy(), self._dims["outside"])}
        if self._weighted:
            out["weight"] = DenseArray(self._weight.copy(), self._dims["weight"])
            out["outside_weight"] = DenseArray(self._outside_weight.copy(),
                                               self._dims["outside_weight"])
        return out

    def _own_coords(self) -> Dict[str, np.ndarray]:
        return {}

    def coords(self) -> Dict[str, np.ndarray]:
        """The coordinates of the dense dims (see :meth:`coord_dims`)."""
        ctx = self._require()
        sp, inp = self.spec, self.inputs
        out: Dict[str, np.ndarray] = self._own_coords()
        for key in sp.by:
            if key == "direction":
                out["direction"] = np.array([0, 1], dtype=np.int8)
            elif key == "depth":
                e = inp.depth_bins[sp.depth_bins].edges
                out["depth_lo"], out["depth_hi"] = e[:-1].copy(), e[1:].copy()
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
        """The dim of each coordinate of :meth:`coords` (cohort table columns:
        ``cohort``; a coordinate without a listed dim raises ``KeyError``)."""
        return _coord_dims(self.coords(), self._ctx.cohort_table, self.spec.by,
                           _EVENT_COORD_DIM)


@register_item("crossings")
class Crossings(_EventItem):
    """Crossings of section lines.

    In every step, each eligible particle (pre-step status ALIVE or SURFACED,
    post-hook status ALIVE, BEACHED, EXPIRED, SURFACED, SETTLED or RETIRED,
    moved) is tested against the item's line pieces
    (:func:`~kelp.statistics.lines.find_crossings`, from the pre-step to the
    post-hook geographic position).  A crossing whose interpolated depth lies
    outside its line's ``[depth_lo, depth_hi)`` is not a crossing of that
    line.  Each crossing adds 1 to the bin of its keys: ``line`` and
    ``line_segment`` of its piece, ``direction`` in physical time (the step
    direction flipped in a backward run), ``depth`` of the interpolated
    depth, ``window`` of its time ``clock.time(g, frac)``, the particle's
    ``cohort`` and the ``age`` bin at ``(g, frac)``.

    ``per_particle: true`` keeps, per particle and line, the count, the net
    count (+1 for a crossing in direction 0, -1 for one in direction 1) and
    the first and last crossing (step, fraction, direction, segment) in the
    run's order of steps; an entry is missing exactly when its count is 0.
    ``log: true`` keeps one row per crossing.  Both take every crossing within
    the line's depth range, whatever its bins.  The ``ordinal`` of a row is
    its rank among the particle's crossings of the item in the step (by
    ``frac``, then piece).

    ``first_of_set: true`` keeps, per particle, the first line reached: the
    first crossing the item keeps (inside its line's depth range, whatever
    its bins), in the run's order of steps and, within a step, the event
    with ordinal 0 (:data:`FIRST_HIT_COLUMNS`, ``-1`` / NaN while there is
    none).  It is counted once, with the keys of that crossing, in the dense
    array ``first_hit`` (the dims of ``count``), or in ``first_hit_outside``
    when a key is -1; a weighted item adds the particle's ``q_p`` to the
    twins ``first_hit_weight`` and ``first_hit_outside_weight``.  So
    ``first_hit.sum() + first_hit_outside`` is the number of particles with a
    hit.  The state goes through restarts; a later crossing never changes it.
    A jobs merge rebases ``first_hit_g`` where it is ``>= 0``.
    """

    step_columns = ("first_g", "last_g", "g")
    table_step_rules = {"first_g": "count", "last_g": "count", "first_hit_g": "nonneg"}

    def __init__(self, spec: ItemSpec, inputs: ResolvedInputs) -> None:
        super().__init__(spec, inputs)
        self._ls = inputs.line_sets[spec.name]
        self._per_particle = bool(spec.options.get("per_particle", False))
        self._first = bool(spec.options.get("first_of_set", False))
        self._hit: Optional[Dict[str, np.ndarray]] = None
        self._first_hit: Optional[np.ndarray] = None
        self._first_hit_outside: Optional[np.ndarray] = None
        self._first_hit_weight: Optional[np.ndarray] = None
        self._first_hit_outside_weight: Optional[np.ndarray] = None
        self._log = bool(spec.options.get("log", False))
        self._has_log_properties = "log_properties" in spec.options
        self._log_properties: Tuple[str, ...] = tuple(spec.options.get("log_properties", ()))
        self._table: Optional[Dict[str, np.ndarray]] = None
        self._rows: List[Dict[str, np.ndarray]] = []

    def sample_needs(self) -> Tuple[FrozenSet[str], bool]:
        """The configured ``log_properties`` (start and end) when rows are
        logged with properties, else none."""
        if self._log and self._log_properties:
            return frozenset(self._log_properties), True
        return frozenset(), False

    def _own_key_size(self, key: str) -> int:
        if key == "line":
            return self._ls.n_lines
        if key == "line_segment":
            return self._ls.n_segments
        return super()._own_key_size(key)

    def _multiplicity(self) -> int:
        """The number of pieces of the item's lines (a bound known at start)."""
        return int(self._ls.n_pieces)

    def shapes(self, *, windows: Mapping[str, Windows],
               cohort_table: Optional[Dict[str, np.ndarray]], three_d: bool,
               track_reason: bool) -> Dict[str, Tuple[Tuple[str, ...], Tuple[int, ...]]]:
        """The arrays of :meth:`_EventItem.shapes`; with ``first_of_set`` also
        ``first_hit`` (the dims of ``count``) and ``first_hit_outside`` ``()``,
        and for a weighted item their twins ``first_hit_weight`` and
        ``first_hit_outside_weight``."""
        out = super().shapes(windows=windows, cohort_table=cohort_table, three_d=three_d,
                             track_reason=track_reason)
        if not self._first:
            return out
        out["first_hit"] = out["count"]
        out["first_hit_outside"] = ((), ())
        if self._weighted:
            out["first_hit_weight"] = out["count"]
            out["first_hit_outside_weight"] = ((), ())
        return out

    def accumulators(self, weight_term: int = 1) -> List[Accumulator]:
        """The accumulators of :meth:`_EventItem.accumulators`; with
        ``first_of_set`` also ``first_hit`` and ``first_hit_outside`` (and the
        twins with ``max_term = weight_term``), multiplicity 1 and
        ``step_bound = 1``: a particle adds to them once in its life."""
        out = super().accumulators(weight_term)
        if not self._first:
            return out
        out += [Accumulator("first_hit", 1, 1, step_bound=1),
                Accumulator("first_hit_outside", 1, 1, step_bound=1)]
        if self._weighted:
            out += [Accumulator("first_hit_weight", 1, int(weight_term), step_bound=1),
                    Accumulator("first_hit_outside_weight", 1, int(weight_term), step_bound=1)]
        return out

    def state_bytes(self, n_particles: int) -> int:
        """``58 * P * n_lines`` bytes of summary with ``per_particle``, plus
        ``21 * P`` with ``first_of_set``."""
        n = int(n_particles)
        out = 58 * n * int(self._ls.n_lines) if self._per_particle else 0
        if self._first:
            out += 21 * n
        return out

    def start(self, ctx: RunContext, state_in: Optional[Dict[str, np.ndarray]]) -> None:
        """Allocate the leg's arrays; the per-particle summary and the first
        line reached start empty, or from ``state_in`` (the item's restart
        state: one ``(P, n_lines)`` array per summary column, one ``(P,)``
        array per first-hit column, copied)."""
        super().start(ctx, state_in)
        self._rows = []
        self._table = None
        self._hit = None
        if self._first:
            self._start_first(ctx, state_in)
        if not self._per_particle:
            return
        shape = (int(ctx.n_particles), int(self._ls.n_lines))
        table: Dict[str, np.ndarray] = {}
        for col, dtype, fill in SUMMARY_COLUMNS:
            if state_in is None:
                table[col] = np.full(shape, fill, dtype=dtype)
                continue
            if col not in state_in:
                raise ValueError(f"statistics item {self.name!r}: the restart state has no "
                                 f"{col!r}; valid: the columns "
                                 f"{', '.join(c for c, _, _ in SUMMARY_COLUMNS)}")
            a = np.asarray(state_in[col])
            if a.shape != shape:
                raise ValueError(f"statistics item {self.name!r}: the restart state's {col!r} "
                                 f"has the shape {a.shape}; valid: {shape} (particles, lines)")
            table[col] = np.array(a, dtype=dtype, order="C")
        self._table = table

    def _start_first(self, ctx: RunContext, state_in: Optional[Dict[str, np.ndarray]]) -> None:
        """Allocate the first-hit arrays of the leg and the per-particle state
        (from ``state_in`` when resumed; a missing or misshaped column is refused)."""
        cshape = tuple(self._count.shape)
        self._first_hit = np.zeros(cshape, dtype=np.int64)
        self._first_hit_outside = np.zeros((), dtype=np.int64)
        if self._weighted:
            self._first_hit_weight = np.zeros(cshape, dtype=np.int64)
            self._first_hit_outside_weight = np.zeros((), dtype=np.int64)
        shape = (int(ctx.n_particles),)
        hit: Dict[str, np.ndarray] = {}
        for col, dtype, fill in FIRST_HIT_COLUMNS:
            if state_in is None:
                hit[col] = np.full(shape, fill, dtype=dtype)
                continue
            if col not in state_in:
                raise ValueError(f"statistics item {self.name!r}: the restart state has no "
                                 f"{col!r}; valid: the columns "
                                 f"{', '.join(c for c, _, _ in FIRST_HIT_COLUMNS)}")
            a = np.asarray(state_in[col])
            if a.shape != shape:
                raise ValueError(f"statistics item {self.name!r}: the restart state's {col!r} "
                                 f"has the shape {a.shape}; valid: {shape} (particles)")
            hit[col] = np.array(a, dtype=dtype, order="C")
        self._hit = hit

    def _first_hits(self, g: int, particle: np.ndarray, line: np.ndarray, frac: np.ndarray,
                    direction: np.ndarray, ordinal: np.ndarray,
                    keys: Mapping[str, np.ndarray]) -> None:
        """Record and bin the first line reached of the particles whose first
        kept crossing is in this step: the event with ordinal 0 (the kept
        events re-ranked) of a particle without a hit yet."""
        hit = self._hit
        new = (ordinal == 0) & (hit["first_hit_g"][particle] < 0)
        if not new.any():
            return
        p = particle[new]
        hit["first_hit_line"][p] = line[new]
        hit["first_hit_g"][p] = g
        hit["first_hit_frac"][p] = frac[new]
        hit["first_hit_direction"][p] = direction[new]
        flat, bad = self._by_flat(g, p, frac[new], {k: v[new] for k, v in keys.items()})
        cidx = np.where(bad, -1, flat).astype(np.int64, copy=False)
        oidx = np.where(bad, 0, -1).astype(np.int64)
        scatter_add(self._first_hit, cidx)
        scatter_add(self._first_hit_outside, oidx)
        if self._weighted:
            q = self._ctx.weight_q[p]
            scatter_add(self._first_hit_weight, cidx, q)
            scatter_add(self._first_hit_outside_weight, oidx, q)

    def update(self, view: StepView) -> None:
        ctx = self._ctx
        ok = _crossing_eligible(view, self.releases_settled)
        if not ok.any():
            return
        ls = self._ls
        ev = find_crossings(ls, view.lon0, view.lat0, view.z0, view.lon1, view.lat1, view.z1,
                            ok)
        if ev.particle.size == 0:
            return
        line = ls.piece_line[ev.piece]
        keep = (ev.z >= ls.depth_lo[line]) & (ev.z < ls.depth_hi[line])
        particle, piece, frac, z = ev.particle, ev.piece, ev.frac, ev.z
        sdir, lon, lat, ordinal = ev.step_direction, ev.lon, ev.lat, ev.ordinal
        if not keep.all():
            if not keep.any():
                return
            particle, piece, frac, z = particle[keep], piece[keep], frac[keep], z[keep]
            sdir, lon, lat, line = sdir[keep], lon[keep], lat[keep], line[keep]
            ordinal = _rank_within_particle(particle)
        segment = ls.piece_segment[piece]
        direction = _physical_direction(sdir, ctx.clock.direction)
        sp = self.spec
        keys: Dict[str, np.ndarray] = {}
        for key in sp.by:
            if key == "line":
                keys[key] = line
            elif key == "line_segment":
                keys[key] = segment
            elif key == "direction":
                keys[key] = direction
            elif key == "depth":
                keys[key] = self.inputs.depth_bins[sp.depth_bins].index(z)
        g = view.g
        self._bin(g, particle, frac, keys)
        if self._first:
            self._first_hits(g, particle, line, frac, direction, ordinal, keys)
        if self._per_particle:
            self._summarise(g, particle, line, frac, direction, segment)
        if self._log:
            n = int(particle.size)
            row: Dict[str, np.ndarray] = {
                "particle": particle.astype(np.int64) + np.int64(ctx.particle_offset),
                "line": line.astype(np.int32), "segment": segment.astype(np.int32),
                "piece": piece.astype(np.int32), "g": np.full(n, g, dtype=np.int64),
                "frac": frac.astype(np.float64), "ordinal": ordinal.astype(np.int32),
                "direction": direction, "lon": lon.astype(np.float64),
                "lat": lat.astype(np.float64), "z": z.astype(np.float64)}
            if self._log_properties:
                _add_row_properties(row, view, particle, frac, self._log_properties)
            self._rows.append(row)

    def _summarise(self, g: int, particle: np.ndarray, line: np.ndarray, frac: np.ndarray,
                   direction: np.ndarray, segment: np.ndarray) -> None:
        """Apply the step's events, in (particle, ordinal) order, to the summary:
        ``first_*`` where ``count`` was 0, ``last_*``, ``count`` and ``net``
        (``+1`` for direction 0, ``-1`` for direction 1) always."""
        t = self._table
        key = particle.astype(np.int64) * np.int64(self._ls.n_lines) + line.astype(np.int64)
        order = np.argsort(key, kind="stable")            # keeps the event order per entry
        k = key[order]
        n = k.size
        head = np.ones(n, dtype=bool)
        head[1:] = k[1:] != k[:-1]
        starts = np.flatnonzero(head)
        ends = np.append(starts[1:], n) - 1
        entry = k[starts]
        first_ev, last_ev = order[starts], order[ends]
        count = t["count"].reshape(-1)
        fresh = count[entry] == 0
        fe, fk = first_ev[fresh], entry[fresh]
        t["first_g"].reshape(-1)[fk] = g
        t["first_frac"].reshape(-1)[fk] = frac[fe]
        t["first_direction"].reshape(-1)[fk] = direction[fe]
        t["first_segment"].reshape(-1)[fk] = segment[fe]
        t["last_g"].reshape(-1)[entry] = g
        t["last_frac"].reshape(-1)[entry] = frac[last_ev]
        t["last_direction"].reshape(-1)[entry] = direction[last_ev]
        t["last_segment"].reshape(-1)[entry] = segment[last_ev]
        count[entry] += (ends - starts + 1)
        sign = 1 - 2 * direction.astype(np.int64)            # +1 for direction 0, -1 for 1
        t["net"].reshape(-1)[entry] += np.add.reduceat(sign[order], starts)

    def commit(self) -> Dict[str, DenseArray]:
        """The arrays of :meth:`_EventItem.commit`; with ``first_of_set`` also
        copies of ``first_hit``, ``first_hit_outside`` and their twins."""
        out = super().commit()
        if not self._first:
            return out
        out["first_hit"] = DenseArray(self._first_hit.copy(), self._dims["first_hit"])
        out["first_hit_outside"] = DenseArray(self._first_hit_outside.copy(),
                                              self._dims["first_hit_outside"])
        if self._weighted:
            out["first_hit_weight"] = DenseArray(self._first_hit_weight.copy(),
                                                 self._dims["first_hit_weight"])
            out["first_hit_outside_weight"] = DenseArray(
                self._first_hit_outside_weight.copy(), self._dims["first_hit_outside_weight"])
        return out

    def _own_coords(self) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {}
        # the summary's dim, and the names first_hit_line indexes
        if "line" in self.spec.by or self._per_particle or self._first:
            out["line"] = np.array(self._ls.names, dtype=str)
        if "line_segment" in self.spec.by:
            out["line_segment"] = np.arange(self._ls.n_segments, dtype=np.int32)
        return out

    def attrs(self) -> Dict[str, object]:
        """``direction_convention``, ``first_last_order``, ``log_properties``
        when the key is set on the item, and ``first_hit_order`` with
        ``first_of_set``."""
        self._require()
        out: Dict[str, object] = {
            "direction_convention": LINES_DIRECTION_CONVENTION,
            "first_last_order": FIRST_LAST_ORDER,
        }
        if self._has_log_properties:
            out["log_properties"] = _log_property_attrs(self._log_properties, self._ctx)
        if self._first:
            out["first_hit_order"] = FIRST_HIT_ORDER
        return out

    def state_out(self) -> Dict[str, StateArray]:
        """The per-particle summary (copies, dims ``(particle, line)``) with
        ``per_particle``, then the first line reached (copies, dims
        ``(particle,)``) with ``first_of_set``; empty without either."""
        self._require()
        out: Dict[str, StateArray] = {}
        if self._table is not None:
            out.update({col: StateArray(self._table[col].copy(), ("particle", "line"))
                        for col, _, _ in SUMMARY_COLUMNS})
        if self._hit is not None:
            out.update({col: StateArray(self._hit[col].copy(), ("particle",))
                        for col, _, _ in FIRST_HIT_COLUMNS})
        return out

    def write_open_state(self) -> Dict[str, StateArray]:
        """The end-of-store table: the per-particle summary and the first line
        reached at the last covered step (:meth:`state_out`)."""
        return self.state_out()

    def stream_columns(self) -> Optional[Dict[str, np.dtype]]:
        """The row columns with ``log``, else None."""
        if not self._log:
            return None
        return _row_columns_with_props(ROW_COLUMNS, self._log_properties)

    def take_rows(self) -> Optional[Dict[str, np.ndarray]]:
        """The rows since the last call, by step, then particle, then ordinal
        (empty columns when there are none); None without ``log``."""
        cols = self.stream_columns()
        if cols is None:
            return None
        rows, self._rows = self._rows, []
        if not rows:
            return {col: np.zeros(0, dtype=dt) for col, dt in cols.items()}
        return {col: np.concatenate([r[col] for r in rows]).astype(dt, copy=False)
                for col, dt in cols.items()}


@register_item("horizon_crossings")
class HorizonCrossings(_EventItem):
    """Crossings of the depth horizon ``depth`` (3-D runs).

    Eligible particles as for :class:`Crossings`; a crossing when the sides
    of the pre-step and the post-hook depth differ (``side(z) = +1`` for ``z
    >= depth``), at ``frac = (depth - z0) / (z1 - z0)``
    (:func:`~kelp.statistics.lines.find_horizon_crossings`).  A configured
    ``area`` always restricts the item: its label is taken at the crossing
    point (``Labels.at(grid.cell_of(lon, lat))[layer]``, or the first box that
    holds it), a crossing outside the area adds 1 to ``outside``, and with
    ``label`` in ``by`` the label is also a bin key.  Without ``area`` every
    crossing counts.  ``direction`` 0 is downward in physical time.
    """

    def __init__(self, spec: ItemSpec, inputs: ResolvedInputs) -> None:
        super().__init__(spec, inputs)
        self._depth = float(spec.options["depth"])
        self._area = spec.options.get("area")
        self._log = bool(spec.options.get("log", False))
        self._has_log_properties = "log_properties" in spec.options
        self._log_properties: Tuple[str, ...] = tuple(spec.options.get("log_properties", ()))
        self._rows: List[Dict[str, np.ndarray]] = []
        self._boxes: Optional[List[Tuple[float, float, float, float]]] = None
        self._labels = None
        self._layer: Optional[int] = None
        self._names: Optional[List[str]] = None
        self._n_labels = 0
        if self._area is not None and self._area.get("boxes") is not None:
            self._boxes = [tuple(box) for _name, box in self._area["boxes"]]
            self._names = [name for name, _box in self._area["boxes"]]
            self._n_labels = len(self._boxes)
        elif self._area is not None:
            self._labels = inputs.labels[self._area["labels"]]
            self._names = self._labels.names
            self._n_labels = int(self._labels.n_labels)

    def sample_needs(self) -> Tuple[FrozenSet[str], bool]:
        """The configured ``log_properties`` (start and end) when rows are
        logged with properties, else none."""
        if self._log and self._log_properties:
            return frozenset(self._log_properties), True
        return frozenset(), False

    def _own_key_size(self, key: str) -> int:
        if key == "label" and self._area is not None:
            return self._n_labels
        return super()._own_key_size(key)

    def start(self, ctx: RunContext, state_in: Optional[Dict[str, np.ndarray]]) -> None:
        """Allocate the leg's arrays (the item keeps no per-particle state)."""
        super().start(ctx, state_in)
        self._rows = []
        if self._labels is not None:
            self._layer = label_layer(self._labels.n_layers, self._area.get("layer"),
                                      f"statistics item {self.name!r}: area.layer")

    def _area_label(self, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
        """int64 area label of each point (-1: outside the area)."""
        if self._boxes is not None:
            lab = boxes_label(lon, lat, self._boxes)
        else:
            cell = self.inputs.grids[self._labels.grid].cell_of(lon, lat)
            lab = self._labels.at(cell)[self._layer]
        return np.asarray(lab).astype(np.int64)

    def update(self, view: StepView) -> None:
        ctx = self._ctx
        ok = _crossing_eligible(view, self.releases_settled)
        if not ok.any():
            return
        ev = find_horizon_crossings(self._depth, view.lon0, view.lat0, view.z0, view.lon1,
                                    view.lat1, view.z1, ok)
        if ev.particle.size == 0:
            return
        direction = _physical_direction(ev.step_direction, ctx.clock.direction)
        keys: Dict[str, np.ndarray] = {"direction": direction}
        bad = None
        if self._area is not None:
            lab = self._area_label(ev.lon, ev.lat)
            bad = lab < 0
            keys["label"] = lab
        self._bin(view.g, ev.particle, ev.frac, keys, bad)
        if self._log:
            n = int(ev.particle.size)
            row: Dict[str, np.ndarray] = {
                "particle": ev.particle.astype(np.int64) + np.int64(ctx.particle_offset),
                "g": np.full(n, view.g, dtype=np.int64),
                "frac": ev.frac.astype(np.float64),
                "ordinal": np.zeros(n, dtype=np.int32),
                "direction": direction,
                "lon": ev.lon.astype(np.float64),
                "lat": ev.lat.astype(np.float64),
                "z": ev.z.astype(np.float64),
            }
            if self._log_properties:
                _add_row_properties(row, view, ev.particle, ev.frac, self._log_properties)
            self._rows.append(row)

    def _own_coords(self) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {}
        if "label" in self.spec.by:
            out["label"] = np.arange(self._n_labels, dtype=np.int32)
            if self._names is not None:
                out["label_name"] = np.array(self._names, dtype=str)
        return out

    def attrs(self) -> Dict[str, object]:
        """``direction_convention``, ``first_last_order``, and ``log_properties``
        when the key is set on the item."""
        self._require()
        out: Dict[str, object] = {
            "direction_convention": HORIZON_DIRECTION_CONVENTION,
            "first_last_order": FIRST_LAST_ORDER,
        }
        if self._has_log_properties:
            out["log_properties"] = _log_property_attrs(self._log_properties, self._ctx)
        return out

    def stream_columns(self) -> Optional[Dict[str, np.dtype]]:
        """The row columns with ``log``, else None."""
        if not self._log:
            return None
        return _row_columns_with_props(HORIZON_ROW_COLUMNS, self._log_properties)

    def streams(self) -> Dict[Optional[str], StreamSpec]:
        """The unnamed stream (empty subkey) with ``log``, else none."""
        cols = self.stream_columns()
        if cols is None:
            return {}
        return {None: StreamSpec(cols, (), ("g",))}

    def take_rows(self) -> Optional[Dict[str, np.ndarray]]:
        """The rows since the last call, by step, then particle (empty columns
        when there are none); None without ``log``."""
        cols = self.stream_columns()
        if cols is None:
            return None
        rows, self._rows = self._rows, []
        if not rows:
            return {col: np.zeros(0, dtype=dt) for col, dt in cols.items()}
        return {col: np.concatenate([r[col] for r in rows]).astype(dt, copy=False)
                for col, dt in cols.items()}
