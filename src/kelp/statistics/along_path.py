"""The table-only ``along_path`` statistics item: per-particle path length and extrema.

An ``along_path`` item has no dense arrays (``primary_array = None``,
``shapes() = {}``, ``commit() = {}``) and writes one end-of-store table with a
row per particle.  Each column is updated in its particle's own step order by
a compiled per-particle kernel (with a matching scalar Python fallback), so
float64 columns are reproducible across thread counts, batch sizes, shard
layouts and leg cuts.

- ``path_length: true`` accumulates ``path_m`` (tangent-plane segment length
  at the segment's mean latitude, using :func:`~kelp.statistics.grids.wrap180`
  and :data:`~kelp.core.geometry.METERS_PER_DEG_LAT`) and, in 3-D runs only,
  ``path_vertical_m`` (``|z1 - z0|``), over steps whose pre-step status is
  ALIVE and whose position changed.
- ``extrema: [<names>]`` maintains ``min_<q>``, ``max_<q>`` (float64, NaN
  without a finite sample) and ``min_n_<q>``, ``max_n_<q>`` (int64, -1
  without a finite sample) for each name in ``z``, ``u``, ``v``, ``w``,
  ``statistics.variables`` and single-entry ``statistics.fields``.  Samples
  are taken at the release instant (``g == r`` and pre-step ALIVE, instant
  ``n = r``) first, then at the step end (post-hook ALIVE, instant
  ``n = g + 1``); ties keep the first occurrence and NaN samples are skipped.

This module imports neither the endpoint sampler nor ``kelp.tracking``.
"""
from __future__ import annotations

import math
from typing import ClassVar, Dict, FrozenSet, List, Mapping, Optional, Tuple

import numpy as np

from ..core.geometry import METERS_PER_DEG_LAT
from ..core.particles import ParticleStatus
from .base import (Accumulator, DenseArray, ResolvedInputs, RunContext, StateArray, Statistic,
                   StepView, register_item)
from .clock import Windows
from .config import ALONG_PATH_EXTREMA_BUILTINS, ItemSpec
from .grids import wrap180
from .items import FIRST_LAST_ORDER

try:
    from numba import njit, prange
    _HAVE_NUMBA = True
except ImportError:  # pragma: no cover - the environment ships numba
    _HAVE_NUMBA = False

    def njit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator

    prange = range

__all__ = ["AlongPath"]

_ALIVE = int(ParticleStatus.ALIVE)
_BUILTINS = frozenset(ALONG_PATH_EXTREMA_BUILTINS)
_VELOCITY_UNITS: Dict[str, str] = {"u": "m s-1", "v": "m s-1", "w": "m s-1"}
_EMPTY_F64 = np.empty(0, dtype=np.float64)


# ---------------------------------------------------------------------------
# Per-particle compiled kernels (and scalar Python fallback)
# ---------------------------------------------------------------------------

@njit(parallel=True, cache=True)
def _path_kernel(lon0: np.ndarray, lat0: np.ndarray, z0: np.ndarray,
                 lon1: np.ndarray, lat1: np.ndarray, z1: np.ndarray,
                 active: np.ndarray, path_m: np.ndarray,
                 path_vertical_m: np.ndarray, three_d: bool) -> None:
    """Add tangent-plane horizontal length (and vertical ``|z1 - z0|`` in 3-D)
    per active particle, one particle at a time."""
    n = lon0.shape[0]
    for i in prange(n):
        if active[i]:
            c = math.cos(math.radians(0.5 * (lat0[i] + lat1[i])))
            dx = wrap180(lon1[i] - lon0[i]) * c * METERS_PER_DEG_LAT
            dy = (lat1[i] - lat0[i]) * METERS_PER_DEG_LAT
            path_m[i] = path_m[i] + math.sqrt(dx * dx + dy * dy)
            if three_d:
                path_vertical_m[i] = path_vertical_m[i] + abs(z1[i] - z0[i])


@njit(parallel=True, cache=True)
def _extremum_kernel(val: np.ndarray, mask: np.ndarray, step_n: int,
                     min_val: np.ndarray, max_val: np.ndarray,
                     min_n: np.ndarray, max_n: np.ndarray) -> None:
    """Update running min/max and their first-occurrence step indices per
    masked particle, skipping NaN samples."""
    n = val.shape[0]
    for i in prange(n):
        if mask[i]:
            x = val[i]
            if not math.isnan(x):
                mn = min_val[i]
                if math.isnan(mn) or x < mn:
                    min_val[i] = x
                    min_n[i] = step_n
                mx = max_val[i]
                if math.isnan(mx) or x > mx:
                    max_val[i] = x
                    max_n[i] = step_n


# ---------------------------------------------------------------------------
# The item
# ---------------------------------------------------------------------------

@register_item("along_path")
class AlongPath(Statistic):
    """Per-particle path-length and extremum accumulators (table-only item).

    No dense arrays are allocated or written (``primary_array = None``,
    ``shapes() = {}``, ``commit() = {}``).  The per-particle state arrays form
    both the checkpoint payload (:meth:`state_out`) and the end-of-store table
    (:meth:`write_open_state`).
    """

    primary_array: ClassVar[Optional[str]] = None

    @classmethod
    def table_step_rule(cls, column: str) -> Optional[str]:
        """Step rebase rule for jobs merges: ``"nonneg"`` for ``min_n_*`` and
        ``max_n_*``, else ``None``."""
        if column.startswith("min_n_") or column.startswith("max_n_"):
            return "nonneg"
        return None

    def __init__(self, spec: ItemSpec, inputs: ResolvedInputs) -> None:
        super().__init__(spec, inputs)
        opts = spec.options
        self._path_length: bool = bool(opts.get("path_length", False))
        self._extrema: Tuple[str, ...] = tuple(opts.get("extrema") or ())
        self._field_extrema: FrozenSet[str] = frozenset(
            q for q in self._extrema if q not in _BUILTINS and q in inputs.fields
        )
        for fname in self._extrema:
            if fname in self._field_extrema:
                n_e = int(inputs.fields[fname].n_entries)
                if n_e != 1:
                    raise ValueError(
                        f"statistics item {self.name!r}: extrema field {fname!r} has {n_e} "
                        "entries; valid: a field without a field dim"
                    )
        self._sampled_extrema: FrozenSet[str] = frozenset(
            q for q in self._extrema if q != "z" and q not in self._field_extrema
        )
        self._ctx: Optional[RunContext] = None
        self._three_d: bool = False
        self._path_m: Optional[np.ndarray] = None
        self._path_vertical_m: Optional[np.ndarray] = None
        self._min: Dict[str, np.ndarray] = {}
        self._max: Dict[str, np.ndarray] = {}
        self._min_n: Dict[str, np.ndarray] = {}
        self._max_n: Dict[str, np.ndarray] = {}

    def sample_needs(self) -> Tuple[FrozenSet[str], bool]:
        """The forcing quantities sampled for ``extrema`` (``u``, ``v``, ``w``
        and ``statistics.variables``), at both step ends; empty when ``extrema``
        has only ``z`` and static fields."""
        if self._sampled_extrema:
            return self._sampled_extrema, True
        return frozenset(), False

    def shapes(self, *, windows: Mapping[str, Windows],
               cohort_table: Optional[Dict[str, np.ndarray]], three_d: bool,
               track_reason: bool) -> Dict[str, Tuple[Tuple[str, ...], Tuple[int, ...]]]:
        """Table-only item: no dense arrays."""
        del windows, cohort_table, three_d, track_reason
        return {}

    def accumulators(self, weight_term: int = 1) -> List[Accumulator]:
        """Table-only item: no integer dense accumulators."""
        del weight_term
        return []

    def state_bytes_for(self, n_particles: int, *, three_d: bool) -> int:
        """Bytes of per-particle state: 16 B (3-D) or 8 B (2-D) for path
        length plus 32 B per extremum."""
        per_p = ((16 if three_d else 8) if self._path_length else 0) + 32 * len(self._extrema)
        return int(n_particles) * per_p

    def state_bytes(self, n_particles: int) -> int:
        """Per-particle state bytes assuming a 3-D run."""
        return self.state_bytes_for(n_particles, three_d=True)

    def _state_specs(self, three_d: bool) -> List[Tuple[str, object, object]]:
        """Ordered ``(column_name, dtype, fill_value)`` of numeric per-particle state."""
        specs: List[Tuple[str, object, object]] = []
        if self._path_length:
            specs.append(("path_m", np.float64, 0.0))
            if three_d:
                specs.append(("path_vertical_m", np.float64, 0.0))
        for q in self._extrema:
            specs.append((f"min_{q}", np.float64, np.nan))
            specs.append((f"max_{q}", np.float64, np.nan))
            specs.append((f"min_n_{q}", np.int64, -1))
            specs.append((f"max_n_{q}", np.int64, -1))
        return specs

    def _require(self) -> RunContext:
        if self._ctx is None:
            raise RuntimeError(f"statistics item {self.name!r}: used before start()")
        return self._ctx

    def start(self, ctx: RunContext, state_in: Optional[Dict[str, np.ndarray]]) -> None:
        """Allocate fresh per-particle arrays or restore them from ``state_in``.

        Raises
        ------
        ValueError
            A resumed call whose ``state_in`` lacks an expected column or has
            an array of the wrong shape.
        """
        n = int(ctx.n_particles)
        three_d = bool(ctx.three_d)
        specs = self._state_specs(three_d)
        expected_names = [col for col, _, _ in specs]
        loaded: Dict[str, np.ndarray] = {}
        for col, dtype, fill in specs:
            if state_in is None:
                loaded[col] = np.full(n, fill, dtype=dtype)
                continue
            if col not in state_in:
                raise ValueError(
                    f"statistics item {self.name!r}: the restart state has no {col!r}; "
                    f"valid: {', '.join(expected_names)}"
                )
            arr = np.asarray(state_in[col])
            if arr.shape != (n,):
                raise ValueError(
                    f"statistics item {self.name!r}: the restart state's {col!r} has the "
                    f"shape {arr.shape}; valid: ({n},) (the call's particles)"
                )
            loaded[col] = np.array(arr, dtype=dtype, order="C", copy=True)

        self._ctx = ctx
        self._three_d = three_d
        self._path_m = loaded["path_m"] if self._path_length else None
        self._path_vertical_m = loaded["path_vertical_m"] if (self._path_length and three_d) else None
        self._min = {q: loaded[f"min_{q}"] for q in self._extrema}
        self._max = {q: loaded[f"max_{q}"] for q in self._extrema}
        self._min_n = {q: loaded[f"min_n_{q}"] for q in self._extrema}
        self._max_n = {q: loaded[f"max_n_{q}"] for q in self._extrema}

    def update(self, view: StepView) -> None:
        """Update path length and extrema for one executed step."""
        self._require()
        g = int(view.g)
        r = view.ctx.release_step
        s0, s1 = view.status0, view.status1

        if self._path_length:
            active = (s0 == _ALIVE) & view.moved
            if active.any():
                pv = self._path_vertical_m if self._three_d else _EMPTY_F64
                _path_kernel(
                    view.lon0, view.lat0, view.z0,
                    view.lon1, view.lat1, view.z1,
                    active, self._path_m, pv, self._three_d,
                )

        if self._extrema:
            released = (g == r) & (s0 == _ALIVE)
            post = s1 == _ALIVE
            has_rel = bool(released.any())
            has_post = bool(post.any())
            if has_rel or has_post:
                fields = self.inputs.fields
                for q in self._extrema:
                    mn, mx = self._min[q], self._max[q]
                    mn_n, mx_n = self._min_n[q], self._max_n[q]
                    if has_rel:
                        if q == "z":
                            x0 = view.z0
                        elif q in self._field_extrema:
                            x0 = fields[q].at(0, view.lon0, view.lat0, released)
                        else:
                            x0 = view.sample(q, "start", released)
                        _extremum_kernel(x0, released, g, mn, mx, mn_n, mx_n)
                    if has_post:
                        if q == "z":
                            x1 = view.z1
                        elif q in self._field_extrema:
                            x1 = fields[q].at(0, view.lon1, view.lat1, post)
                        else:
                            x1 = view.sample(q, "end", post)
                        _extremum_kernel(x1, post, g + 1, mn, mx, mn_n, mx_n)

    def commit(self) -> Dict[str, DenseArray]:
        """Table-only item: no dense arrays."""
        self._require()
        return {}

    def state_out(self) -> Dict[str, StateArray]:
        """Copies of the numeric per-particle state arrays for checkpoints."""
        self._require()
        out: Dict[str, StateArray] = {}
        if self._path_length:
            out["path_m"] = StateArray(self._path_m.copy(), ("particle",))
            if self._three_d:
                out["path_vertical_m"] = StateArray(self._path_vertical_m.copy(), ("particle",))
        for q in self._extrema:
            out[f"min_{q}"] = StateArray(self._min[q].copy(), ("particle",))
            out[f"max_{q}"] = StateArray(self._max[q].copy(), ("particle",))
            out[f"min_n_{q}"] = StateArray(self._min_n[q].copy(), ("particle",))
            out[f"max_n_{q}"] = StateArray(self._max_n[q].copy(), ("particle",))
        return out

    def write_open_state(self) -> Dict[str, StateArray]:
        """End-of-store table (the numeric per-particle state arrays)."""
        return self.state_out()

    def attrs(self) -> Dict[str, object]:
        """Item attributes: ``measure``, ``first_last_order``, configured keys
        and the units of each extremum."""
        ctx = self._require()
        out: Dict[str, object] = {
            "measure": "per-particle accumulators",
            "first_last_order": FIRST_LAST_ORDER,
            "path_length": bool(self._path_length),
        }
        if self._extrema:
            out["extrema"] = list(self._extrema)
            units: Dict[str, Optional[str]] = {}
            for q in self._extrema:
                if q == "z":
                    units[q] = "m"
                elif q in _VELOCITY_UNITS:
                    units[q] = _VELOCITY_UNITS[q]
                elif q in self._field_extrema:
                    units[q] = None
                else:
                    units[q] = ctx.variable_units.get(q) or None
            out["extrema_units"] = units
        return out
