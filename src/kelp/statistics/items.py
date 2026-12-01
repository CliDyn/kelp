"""The statistics items of phase 1 that keep dense int64 accumulators.

``counts`` (particle-steps, or particle-samples with ``every_steps > 1``) and
``failures`` (observable status transitions) bin every contribution of a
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
bin) adds 1 to ``outside`` instead, per layer for a label item, so nothing is
dropped.  Each step builds one flat int64 bin index per contribution with
NumPy and adds them serially (:func:`~kelp.statistics.base.scatter_add`), so
the result does not depend on the thread count.
"""
from __future__ import annotations

import math
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..core.particles import FailureReason, ParticleStatus
from . import clock as _clock
from .base import (Accumulator, DenseArray, ResolvedInputs, RunContext, Statistic, StepView,
                   register_item, scatter_add)
from .clock import Windows
from .config import ItemSpec

__all__ = ["Counts", "Failures", "TRANSITIONS", "REASON_CODES"]

_ALIVE = int(ParticleStatus.ALIVE)
_BEACHED = int(ParticleStatus.BEACHED)
_OUTSIDE = int(ParticleStatus.OUTSIDE)

#: The observable transitions a ``failures`` item counts, in the order of its
#: ``transition`` dim: ``(name, status before the step, status after it)``.
TRANSITIONS: Tuple[Tuple[str, int, int], ...] = (
    ("alive_to_beached", _ALIVE, _BEACHED),
    ("alive_to_outside", _ALIVE, _OUTSIDE),
    ("beached_to_alive", _BEACHED, _ALIVE),
)

#: The ``FailureReason`` codes, the coordinate of the ``reason`` dim (0 ... 4).
REASON_CODES: np.ndarray = np.array(sorted(int(r) for r in FailureReason), dtype=np.int32)
if REASON_CODES.tolist() != list(range(REASON_CODES.size)):  # pragma: no cover - enum contract
    raise RuntimeError("statistics: the FailureReason codes must be 0 ... n-1, got "
                       f"{REASON_CODES.tolist()}")

#: The dim each coordinate of a binned item belongs to (cohort table columns: ``cohort``).
_COORD_DIM = {"cell_lon": "cell", "cell_lat": "cell", "pixel": "cell",
              "label": "label", "label_name": "label",
              "depth_lo": "depth", "depth_hi": "depth",
              "window": "window", "window_start": "window", "window_end": "window",
              "age_lo_days": "age", "age_hi_days": "age",
              "transition": "transition", "reason": "reason"}


def _n_cohorts(table: Optional[Dict[str, np.ndarray]], name: str) -> int:
    if not table:
        raise ValueError(f"statistics item {name!r}: by: cohort needs statistics.cohorts "
                         "(no cohort table)")
    return int(np.asarray(next(iter(table.values()))).shape[0])


def _strides(shape: Sequence[int]) -> List[int]:
    """C-order element strides of ``shape`` (Python integers)."""
    out, acc = [], 1
    for n in reversed(shape):
        out.append(acc)
        acc *= int(n)
    return out[::-1]


class _Binned(Statistic):
    """Dense int64 counts binned by the ``by`` keys at the post-step position.

    Subclasses choose the contributing particles of a step and the dims they
    append after the ``by`` dims (:meth:`_extra_dims`).
    """

    def __init__(self, spec: ItemSpec, inputs: ResolvedInputs) -> None:
        super().__init__(spec, inputs)
        self._labelled = "label" in spec.by
        self._n_layers = inputs.labels[spec.labels].n_layers if self._labelled else 1
        self._ctx: Optional[RunContext] = None
        self._count: Optional[np.ndarray] = None
        self._outside: Optional[np.ndarray] = None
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
        item's own dims; ``outside``: ``(layer,)`` for a label item, else ``()``."""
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
            else:
                raise ValueError(f"statistics item {self.name!r}: by key {key!r} is not "
                                 f"available for a {self.type} item")
        for d, n in self._extra_dims(track_reason):
            dims.append(d)
            shape.append(int(n))
        odims: Tuple[str, ...] = ("layer",) if self._labelled else ()
        oshape: Tuple[int, ...] = (self._n_layers,) if self._labelled else ()
        return {"count": (tuple(dims), tuple(shape)), "outside": (odims, oshape)}

    def accumulators(self) -> List[Accumulator]:
        """One contribution per label layer and step: multiplicity ``L``, term 1."""
        return [Accumulator("count", self._n_layers, 1),
                Accumulator("outside", self._n_layers, 1)]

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

    def _require(self) -> RunContext:
        if self._ctx is None:
            raise RuntimeError(f"statistics item {self.name!r}: start() was not called")
        return self._ctx

    def _add(self, view: StepView, sel: np.ndarray,
             extra: Sequence[Tuple[str, np.ndarray]] = ()) -> None:
        """Add 1 per contribution of the particles ``sel`` (and per label layer)
        to its bin, or to ``outside`` when a key is -1.

        ``extra`` gives the int64 index of each particle of ``sel`` on the
        item's own dims (e.g. ``transition``).
        """
        n = int(sel.size)
        if n == 0:
            return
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
            else:                                   # age
                idx = view.age_bin_end(sp.age_bins)[sel]
            flat += idx.astype(np.int64) * st[key]
            bad |= idx < 0
        for dim, idx in extra:
            flat += idx * st[dim]
            bad |= idx < 0
        if self._labelled:
            lab = view.label(sp.labels)[:, sel].astype(np.int64)          # (L, n)
            layer = np.arange(lab.shape[0], dtype=np.int64)[:, None]
            bad_l = bad[None, :] | (lab < 0)
            cidx = np.where(bad_l, -1, flat[None, :] + layer * st["layer"] + lab * st["label"])
            oidx = np.where(bad_l, layer, -1)
        else:
            cidx = np.where(bad, -1, flat)
            oidx = np.where(bad, 0, -1)
        scatter_add(self._count, cidx.astype(np.int64, copy=False).reshape(-1))
        scatter_add(self._outside, oidx.astype(np.int64, copy=False).reshape(-1))

    def commit(self) -> Dict[str, DenseArray]:
        """Copies of ``count`` and ``outside`` (this leg)."""
        self._require()
        return {"count": DenseArray(self._count.copy(), self._dims["count"]),
                "outside": DenseArray(self._outside.copy(), self._dims["outside"])}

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
        out.update(self._extra_coords())
        return out

    def coord_dims(self) -> Dict[str, str]:
        """The dim of each coordinate of :meth:`coords` (cohort table columns:
        ``cohort``)."""
        return {name: _COORD_DIM.get(name, "cohort") for name in self.coords()}


@register_item("counts")
class Counts(_Binned):
    """Particle-steps per bin.

    At every step that is sampled (``every_steps``; always for 1) and leaves
    ``min_follow_up_days`` of follow-up to the planned end of the run, every
    particle whose post-step status is ALIVE (or ALIVE or BEACHED with
    ``status: alive_and_beached``) adds 1 to the bin of its post-step
    position at the step end.
    """

    def __init__(self, spec: ItemSpec, inputs: ResolvedInputs) -> None:
        super().__init__(spec, inputs)
        opts = spec.options
        self._status = str(opts.get("status", "alive"))
        self._every = int(opts.get("every_steps", 1))
        self._origin = opts.get("every_steps_origin")
        mfu = opts.get("min_follow_up_days")
        self._min_days: Optional[float] = None if mfu is None else float(mfu)
        self._phase = 0
        self._last_counted_g: Optional[int] = None

    def sample_spec(self) -> Optional[Tuple[int, Optional[float]]]:
        """``(every_steps, every_steps_origin)``; preflight checks the grid for N > 1 only."""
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
        s1 = view.status1
        keep = s1 == _ALIVE
        if self._status == "alive_and_beached":
            keep |= s1 == _BEACHED
        self._add(view, np.flatnonzero(keep))

    def attrs(self) -> Dict[str, object]:
        """``status``, ``every_steps``, ``sample_phase`` (N > 1 only),
        ``min_follow_up_days`` and ``last_counted_g`` (``None`` without a
        cutoff; -1 when no step qualifies), ``measure``."""
        self._require()
        out: Dict[str, object] = {"status": self._status, "every_steps": self._every}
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
    between the pre-step and the post-hook status, binned at the post-hook
    position at the step end; the ``reason`` index is the post-step
    ``FailureReason`` code when the run tracks it.  A failure that the
    beaching hook remaps and resuspends within one call is not observable and
    not counted.
    """

    def _extra_dims(self, track_reason: bool) -> List[Tuple[str, int]]:
        out = [("transition", len(TRANSITIONS))]
        if track_reason:
            out.append(("reason", int(REASON_CODES.size)))
        return out

    def update(self, view: StepView) -> None:
        s0, s1 = view.status0, view.status1
        t = np.full(s0.shape, -1, dtype=np.int64)
        for k, (_name, before, after) in enumerate(TRANSITIONS):
            t[(s0 == before) & (s1 == after)] = k
        sel = np.flatnonzero(t >= 0)
        if sel.size == 0:
            return
        extra = [("transition", t[sel])]
        if self._ctx.track_reason:
            r = view.reason1[sel].astype(np.int64)
            extra.append(("reason", np.where((r >= 0) & (r < REASON_CODES.size), r, -1)))
        self._add(view, sel, extra)

    def _extra_coords(self) -> Dict[str, np.ndarray]:
        out = {"transition": np.array([name for name, _, _ in TRANSITIONS], dtype=str)}
        if self._ctx.track_reason:
            out["reason"] = REASON_CODES.copy()
        return out

    def attrs(self) -> Dict[str, object]:
        """``measure = "transitions"``."""
        self._require()
        return {"measure": "transitions"}
