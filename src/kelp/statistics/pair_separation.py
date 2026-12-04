"""In-run particle pair separation statistics (``pair_separation``).

Pairs are formed from positive cluster identifiers in the sixth seed column
(:mod:`kelp.statistics.pairs`).  On each step, every started open pair is
checked for activity: both members must be ``ALIVE`` before and after the step.
When either member stops being ``ALIVE``, the pair closes permanently at that
step end (cause ``"outside"`` if either member's deciding status is
``OUTSIDE``, else ``"beached"``).

Great-circle separation ``d`` and mean-latitude displacement components
``(dx, dy)`` are computed per pair in float64 scalar expressions on the sphere
where one degree of arc equals :data:`kelp.core.geometry.METERS_PER_DEG_LAT`
(radius :data:`R_ARC`).  At each listed age in ``ages_days``, open pairs
contribute to the separation histogram (half-open ``[lo, hi)`` bins) and/or
fixed-point moments (``n``, ``sum_d``, ``sum_d__d``, ``sum_dx__dx``,
``sum_dy__dy``, ``sum_dx__dy``); closed pairs count under ``closed`` by cause.

The module imports neither :mod:`kelp.tracking` nor
:mod:`kelp.statistics.sampler`.
"""
from __future__ import annotations

import math
from typing import ClassVar, Dict, List, Mapping, Optional, Tuple

import numpy as np

from ..core.geometry import METERS_PER_DEG_LAT
from ..core.particles import ParticleStatus
from .base import (Accumulator, DenseArray, ResolvedInputs, RunContext, StateArray, Statistic,
                   StepView, register_item, scatter_add)
from .clock import StatsClock, Windows
from .config import ItemSpec, snapshot_steps
from .items import (_coord_dims, _group_values, _n_cohorts, _n_groups, _require_group,
                    _strides)
from .pairs import ParticlePairs
from .quantities import Quantity, integer_samples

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

__all__ = [
    "R_ARC",
    "CLOSE_CAUSES",
    "STATE_COLUMNS",
    "ROW_COLUMNS",
    "separation",
    "components",
    "PairSeparation",
]

_ALIVE = int(ParticleStatus.ALIVE)
_OUTSIDE = int(ParticleStatus.OUTSIDE)

_DEG2RAD: float = math.pi / 180.0
_M_PER_DEG: float = float(METERS_PER_DEG_LAT)

#: Radius in metres of the sphere with ``METERS_PER_DEG_LAT`` metres per degree of arc.
R_ARC: float = _M_PER_DEG * 180.0 / math.pi

#: Closure causes along the ``cause`` dim (0: beached, 1: outside).
CLOSE_CAUSES: Tuple[str, ...] = ("beached", "outside")

#: Checkpointed per-pair state columns and their dtypes (28 bytes per pair).
STATE_COLUMNS: Dict[str, np.dtype] = {
    "k": np.dtype(np.int16),
    "last_g": np.dtype(np.int64),
    "last_frac": np.dtype(np.float64),
    "started": np.dtype(np.uint8),
    "closed_n": np.dtype(np.int64),
    "cause": np.dtype(np.int8),
}

#: Passage event row columns and their dtypes (39 bytes per row).
ROW_COLUMNS: Dict[str, np.dtype] = {
    "particle": np.dtype(np.int64),
    "partner": np.dtype(np.int64),
    "scale": np.dtype(np.int16),
    "g": np.dtype(np.int64),
    "frac": np.dtype(np.float64),
    "ordinal": np.dtype(np.int32),
    "tau_valid": np.dtype(np.int8),
}

_DISTANCE_ATTR = "great-circle distance in metres on the sphere of 111120 m per degree of arc"
_TIME_ORDER_ATTR = "the run's order of steps; a backward run gives backward dispersion"
_COMPONENTS_ATTR = (
    "dx east, dy north of the member with the larger particle index against the other, "
    "in metres at the mean latitude"
)

#: Coordinate -> dim map for ``pair_separation`` (cohort table columns map to ``cohort``).
_COORD_DIM: Mapping[str, str] = {
    "ages_days": "pair_age",
    "separation_lo_km": "separation",
    "separation_hi_km": "separation",
    "scale_km": "scale",
    "tau_lo_days": "tau_bin",
    "tau_hi_days": "tau_bin",
    "cause": "cause",
    "group": "group",
}

_MOMENT_SUMS: Tuple[str, ...] = (
    "sum_d", "sum_d__d", "sum_dx__dx", "sum_dy__dy", "sum_dx__dy",
)


# ---------------------------------------------------------------------------
# Scalar geometry and per-pair kernels
# ---------------------------------------------------------------------------

@njit(cache=True)
def separation(lon_a: float, lat_a: float, lon_b: float, lat_b: float) -> float:
    """Great-circle distance in metres between two geographic positions.

    Uses the haversine expression on the sphere of radius :data:`R_ARC`
    (111 120 m per degree of arc), symmetric in the two positions.
    """
    w = lon_b - lon_a
    if w >= 180.0:
        w -= 360.0
    elif w < -180.0:
        w += 360.0
    pa = lat_a * _DEG2RAD
    pb = lat_b * _DEG2RAD
    sp = math.sin(0.5 * (pb - pa))
    sl = math.sin(0.5 * (w * _DEG2RAD))
    h = sp * sp + math.cos(pa) * math.cos(pb) * (sl * sl)
    if h > 1.0:
        h = 1.0
    return 2.0 * R_ARC * math.asin(math.sqrt(h))


@njit(cache=True)
def components(lon_a: float, lat_a: float, lon_b: float, lat_b: float) -> Tuple[float, float]:
    """Eastward and northward separation components ``(dx, dy)`` in metres.

    Evaluated from member ``a`` to member ``b`` at their mean latitude with
    antimeridian-wrapped longitude difference.
    """
    w = lon_b - lon_a
    if w >= 180.0:
        w -= 360.0
    elif w < -180.0:
        w += 360.0
    dx = w * math.cos((0.5 * (lat_a + lat_b)) * _DEG2RAD) * _M_PER_DEG
    dy = (lat_b - lat_a) * _M_PER_DEG
    return dx, dy


@njit(parallel=True, cache=True)
def _step_pairs_kernel(
    a: np.ndarray,
    b: np.ndarray,
    release_step: np.ndarray,
    g: int,
    s0: np.ndarray,
    s1: np.ndarray,
    lon0: np.ndarray,
    lat0: np.ndarray,
    lon1: np.ndarray,
    lat1: np.ndarray,
    started: np.ndarray,
    closed_n: np.ndarray,
    cause: np.ndarray,
    d0_out: np.ndarray,
    d1_out: np.ndarray,
    code_out: np.ndarray,
) -> None:
    """Update per-pair release/closure state and compute ``d0``, ``d1`` for active pairs."""
    n = a.shape[0]
    for p in prange(n):
        r = release_step[p]
        if g < r:
            code_out[p] = 0
            continue
        ia = a[p]
        ib = b[p]
        sa0 = s0[ia]
        sb0 = s0[ib]
        if started[p] == 0:
            if g == r:
                started[p] = 1
                if not (sa0 == _ALIVE and sb0 == _ALIVE):
                    closed_n[p] = r
                    cause[p] = 1 if (sa0 == _OUTSIDE or sb0 == _OUTSIDE) else 0
                    code_out[p] = 0
                    continue
            else:
                code_out[p] = 0
                continue
        if closed_n[p] >= 0:
            code_out[p] = 0
            continue
        sa1 = s1[ia]
        sb1 = s1[ib]
        if sa0 == _ALIVE and sb0 == _ALIVE and sa1 == _ALIVE and sb1 == _ALIVE:
            d0_out[p] = separation(lon0[ia], lat0[ia], lon0[ib], lat0[ib])
            d1_out[p] = separation(lon1[ia], lat1[ia], lon1[ib], lat1[ib])
            code_out[p] = 1
        else:
            closed_n[p] = g + 1
            cause[p] = 1 if (sa1 == _OUTSIDE or sb1 == _OUTSIDE) else 0
            code_out[p] = 0


@njit(parallel=True, cache=True)
def _components_pairs_kernel(
    sel: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    lon1: np.ndarray,
    lat1: np.ndarray,
    dx_out: np.ndarray,
    dy_out: np.ndarray,
) -> None:
    """Compute post-hook ``(dx, dy)`` one pair at a time for matched open pairs."""
    m = sel.shape[0]
    for i in prange(m):
        p = sel[i]
        ia = a[p]
        ib = b[p]
        dx, dy = components(lon1[ia], lat1[ia], lon1[ib], lat1[ib])
        dx_out[i] = dx
        dy_out[i] = dy


# ---------------------------------------------------------------------------
# Item class
# ---------------------------------------------------------------------------

@register_item("pair_separation")
class PairSeparation(Statistic):
    """Pair separation histograms and fixed-point moments at listed ages."""

    needs_pairs: ClassVar[bool] = True
    table_row_dim: ClassVar[str] = "pair"
    table_sort_key: ClassVar[Tuple[str, ...]] = ("a", "b")
    table_step_rules: ClassVar[Dict[str, str]] = {"last_g": "nonneg", "closed_n": "nonneg"}

    def __init__(self, spec: ItemSpec, inputs: ResolvedInputs) -> None:
        super().__init__(spec, inputs)
        opts = spec.options
        self._ages: Tuple[float, ...] = tuple(float(x) for x in (opts.get("ages_days") or ()))
        sep_km = opts.get("separation_bins_km")
        self._sep_edges_km: Optional[Tuple[float, ...]] = (
            None if sep_km is None else tuple(float(x) for x in sep_km)
        )
        self._moments: bool = bool(opts.get("moments", False))
        scales_km = opts.get("scales_km")
        self._scales_km: Optional[Tuple[float, ...]] = (
            None if scales_km is None else tuple(float(x) for x in scales_km)
        )
        tau_km = opts.get("tau_bins_days")
        self._tau_edges_days: Optional[Tuple[float, ...]] = (
            None if tau_km is None else tuple(float(x) for x in tau_km)
        )
        self._log: bool = bool(opts.get("log", False))
        self._by_cohort: bool = "cohort" in spec.by
        self._by_group: bool = "group" in spec.by

        if self._sep_edges_km is not None:
            self.primary_array: str = "hist"
        elif self._moments:
            self.primary_array = "n"
        else:
            self.primary_array = "reached"

        if self._scales_km is not None:
            raise NotImplementedError(
                f"statistics item {self.name!r}: scales_km is not implemented yet"
            )

        self._pairs: Optional[ParticlePairs] = None
        self._ctx: Optional[RunContext] = None
        self._steps: Optional[np.ndarray] = None
        self._sep_edges_m: Optional[np.ndarray] = (
            None if self._sep_edges_km is None
            else np.array(self._sep_edges_km, dtype=np.float64) * 1000.0
        )
        self._dims: Dict[str, Tuple[str, ...]] = {}
        self._bstride: Dict[str, int] = {}
        self._hstride: Dict[str, int] = {}
        self._cstride: Dict[str, int] = {}
        self._arrays: Dict[str, np.ndarray] = {}

        # Per-pair checkpointed state
        self._k: Optional[np.ndarray] = None
        self._last_g: Optional[np.ndarray] = None
        self._last_frac: Optional[np.ndarray] = None
        self._started: Optional[np.ndarray] = None
        self._closed_n: Optional[np.ndarray] = None
        self._cause: Optional[np.ndarray] = None

        # Per-pair scratch and cached release step
        self._pair_release: Optional[np.ndarray] = None
        self._d0: Optional[np.ndarray] = None
        self._d1: Optional[np.ndarray] = None
        self._code: Optional[np.ndarray] = None

    def bind_pairs(self, pairs: ParticlePairs) -> None:
        """Bind the resolved particle pairs to this item."""
        self._pairs = pairs

    def _require_pairs(self) -> ParticlePairs:
        if self._pairs is None:
            raise RuntimeError(
                f"statistics item {self.name!r}: bind_pairs() has not been called"
            )
        return self._pairs

    def _require(self) -> RunContext:
        if self._ctx is None:
            raise RuntimeError(f"statistics item {self.name!r}: start() has not been called")
        return self._ctx

    def _multiplicity(self) -> int:
        # Up to (max_cluster - 1) / 2 pairs per particle -> ceil((m - 1) / 2) = m // 2 for m >= 2.
        m = int(self._require_pairs().max_cluster)
        return max(1, (m - 1 + 1) // 2)

    # -- preflight, shapes, memory, headroom -------------------------------

    def check_plan(self, clock: StatsClock, path: str) -> None:
        """Refuse ages that are not whole, distinct steps of ``clock.dt``."""
        if self._ages:
            snapshot_steps(self._ages, clock.dt, path)

    def state_bytes(self, n_particles: int) -> int:
        """28 bytes per pair for the six checkpointed state arrays."""
        del n_particles
        return 28 * int(self._require_pairs().n)

    def scratch_bytes(self, n_particles: int) -> int:
        """17 bytes per pair for per-step ``d0``, ``d1`` and active-code buffers."""
        del n_particles
        return 17 * int(self._require_pairs().n)

    def shapes(self, *, windows: Mapping[str, Windows],
               cohort_table: Optional[Dict[str, np.ndarray]], three_d: bool,
               track_reason: bool) -> Dict[str, Tuple[Tuple[str, ...], Tuple[int, ...]]]:
        """Dense array shapes of all enabled age blocks."""
        del windows, three_d, track_reason
        by_dims: List[str] = []
        by_shape: List[int] = []
        for key in self.spec.by:
            if key == "cohort":
                by_dims.append("cohort")
                by_shape.append(_n_cohorts(cohort_table, self.name))
            elif key == "group":
                by_dims.append("group")
                by_shape.append(_n_groups(self.inputs, self.name))
            else:
                raise ValueError(
                    f"statistics item {self.name!r}: by key {key!r} is not available for a "
                    f"{self.type} item"
                )

        out: Dict[str, Tuple[Tuple[str, ...], Tuple[int, ...]]] = {}
        if self._ages:
            k_ages = len(self._ages)
            bdims = ("pair_age",) + tuple(by_dims)
            bshape = (k_ages,) + tuple(by_shape)
            bds = (bdims, bshape)
            if self._sep_edges_km is not None:
                n_sep = len(self._sep_edges_km) - 1
                out["hist"] = (("pair_age", "separation") + tuple(by_dims),
                               (k_ages, n_sep) + tuple(by_shape))
                out["hist_outside"] = bds
            if self._moments:
                for name in ("n", "beyond") + _MOMENT_SUMS:
                    out[name] = bds
            out["invalid"] = bds
            out["closed"] = (("pair_age", "cause") + tuple(by_dims),
                             (k_ages, len(CLOSE_CAUSES)) + tuple(by_shape))
            if self._by_cohort:
                out["no_cohort"] = (("pair_age",), (k_ages,))
        return out

    def accumulators(self, weight_term: int = 1) -> List[Accumulator]:
        """Count accumulators with ``step_bound = 1`` and cluster multiplicity."""
        del weight_term
        mult = self._multiplicity()
        counts: List[str] = []
        if self._ages:
            if self._sep_edges_km is not None:
                counts += ["hist", "hist_outside"]
            if self._moments:
                counts += ["n", "beyond"]
            counts += ["invalid", "closed"]
            if self._by_cohort:
                counts.append("no_cohort")
        return [Accumulator(c, mult, 1, step_bound=1) for c in counts]

    def accumulators_for(self, weight_term: int, clock: StatsClock, scope_steps: int,
                         quantities: Mapping[str, Quantity]) -> List[Accumulator]:
        """Int64 headroom accumulators for every dense array (``step_bound = 1``)."""
        del weight_term, clock, scope_steps
        mult = self._multiplicity()
        accs = self.accumulators()
        if self._moments:
            i_max = int(quantities["separation"].i_max)
            accs.append(
                Accumulator("sum_d", mult, i_max, step_bound=1, quantities=("separation",))
            )
            sq = i_max * i_max
            for name in ("sum_d__d", "sum_dx__dx", "sum_dy__dy", "sum_dx__dy"):
                accs.append(
                    Accumulator(name, mult, sq, step_bound=1,
                                quantities=("separation", "separation"))
                )
        return accs

    # -- run ---------------------------------------------------------------

    def start(self, ctx: RunContext, state_in: Optional[Dict[str, np.ndarray]]) -> None:
        """Allocate dense accumulators, per-pair scratch and checkpoint state."""
        pairs = self._require_pairs()
        n_pairs = pairs.n
        if self._moments and "separation" not in ctx.quantities:
            raise ValueError(
                f"statistics item {self.name!r}: RunContext.quantities lacks 'separation'"
            )
        if self._ages:
            self._steps = np.asarray(
                snapshot_steps(self._ages, ctx.clock.dt, f"statistics item {self.name!r}"),
                dtype=np.int64,
            )
        else:
            self._steps = None

        sh = self.shapes(windows=ctx.windows, cohort_table=ctx.cohort_table,
                         three_d=ctx.three_d, track_reason=ctx.track_reason)
        self._ctx = ctx
        self._dims = {name: dims for name, (dims, _shape) in sh.items()}
        self._arrays = {name: np.zeros(shape, dtype=np.int64)
                        for name, (_dims, shape) in sh.items()}
        if self._ages:
            bdims, bshape = sh["invalid"]
            self._bstride = dict(zip(bdims, _strides(bshape)))
            cdims, cshape = sh["closed"]
            self._cstride = dict(zip(cdims, _strides(cshape)))
            if self._sep_edges_km is not None:
                hdims, hshape = sh["hist"]
                self._hstride = dict(zip(hdims, _strides(hshape)))
            else:
                self._hstride = {}
        else:
            self._bstride = {}
            self._cstride = {}
            self._hstride = {}

        if self._by_group:
            _require_group(self.name, ctx)

        if state_in is None:
            self._k = np.zeros(n_pairs, dtype=np.int16)
            self._last_g = np.full(n_pairs, -1, dtype=np.int64)
            self._last_frac = np.zeros(n_pairs, dtype=np.float64)
            self._started = np.zeros(n_pairs, dtype=np.uint8)
            self._closed_n = np.full(n_pairs, -1, dtype=np.int64)
            self._cause = np.full(n_pairs, -1, dtype=np.int8)
        else:
            loaded: Dict[str, np.ndarray] = {}
            valid_cols = ", ".join(STATE_COLUMNS)
            for col, dtype in STATE_COLUMNS.items():
                if col not in state_in:
                    raise ValueError(
                        f"statistics item {self.name!r}: the restart state has no {col!r}; "
                        f"valid: {valid_cols}"
                    )
                arr = np.asarray(state_in[col])
                if arr.ndim != 1 or arr.shape[0] != n_pairs:
                    got = int(arr.shape[0]) if arr.ndim == 1 else arr.shape
                    raise ValueError(
                        f"statistics item {self.name!r}: the restart holds the state of "
                        f"{got} pairs, the cluster column gives {n_pairs}"
                    )
                loaded[col] = np.array(arr, dtype=dtype, order="C")
            self._k = loaded["k"]
            self._last_g = loaded["last_g"]
            self._last_frac = loaded["last_frac"]
            self._started = loaded["started"]
            self._closed_n = loaded["closed_n"]
            self._cause = loaded["cause"]

        self._pair_release = (
            np.ascontiguousarray(ctx.release_step[pairs.a], dtype=np.int64)
            if n_pairs > 0 else np.empty(0, dtype=np.int64)
        )
        self._d0 = np.empty(n_pairs, dtype=np.float64)
        self._d1 = np.empty(n_pairs, dtype=np.float64)
        self._code = np.empty(n_pairs, dtype=np.int8)

    def _refuse_beyond(self, raw: np.ndarray, bey: np.ndarray,
                       sel: np.ndarray, g: int) -> None:
        j = int(np.flatnonzero(bey)[0])
        p = int(sel[j])
        off = int(self._ctx.particle_offset)
        ga = off + int(self._pairs.a[p])
        gb = off + int(self._pairs.b[p])
        val = float(raw[j])
        qq = self._ctx.quantities["separation"]
        raise ValueError(
            f"statistics item {self.name!r}: quantity 'separation' = {val!r} at step {g} "
            f"(particles {ga} and {gb}) is beyond its bound max = {qq.max!r} "
            f"(i_max {qq.i_max}); valid: a larger statistics.quantities.separation.max, "
            "or statistics.beyond_max: count"
        )

    def update(self, view: StepView) -> None:
        """Update per-pair activity/closure state and accumulate age statistics."""
        pairs = self._pairs
        if pairs is None or pairs.n == 0:
            return
        ctx = self._ctx
        arrs = self._arrays
        g = int(view.g)

        _step_pairs_kernel(
            pairs.a, pairs.b, self._pair_release, g,
            view.status0, view.status1,
            view.lon0, view.lat0, view.lon1, view.lat1,
            self._started, self._closed_n, self._cause,
            self._d0, self._d1, self._code,
        )

        # Age block: match pairs with (g + 1) - r == n_j
        steps = self._steps
        if steps is None or steps.size == 0:
            return
        age = (g + 1) - self._pair_release
        j_idx = np.searchsorted(steps, age)
        np.minimum(j_idx, steps.size - 1, out=j_idx)
        sel = np.flatnonzero(steps[j_idx] == age)
        if sel.size == 0:
            return
        j_age = j_idx[sel].astype(np.int64)
        pa_sel = pairs.a[sel]

        # 1. Missing cohort (when cohort is in by)
        coh: Optional[np.ndarray] = None
        if self._by_cohort:
            coh = ctx.cohort[pa_sel].astype(np.int64)
            none_c = coh < 0
            if none_c.any():
                scatter_add(arrs["no_cohort"], j_age[none_c])
                keep = ~none_c
                sel, j_age, pa_sel, coh = sel[keep], j_age[keep], pa_sel[keep], coh[keep]
                if sel.size == 0:
                    return

        grp: Optional[np.ndarray] = (
            ctx.group[pa_sel].astype(np.int64) if self._by_group else None
        )

        # 2. Closed pairs
        closed_mask = self._closed_n[sel] >= 0
        if closed_mask.any():
            cs = self._cstride
            cause_c = self._cause[sel[closed_mask]].astype(np.int64)
            cidx = j_age[closed_mask] * cs["pair_age"] + cause_c * cs["cause"]
            if coh is not None:
                cidx = cidx + coh[closed_mask] * cs["cohort"]
            if grp is not None:
                cidx = cidx + grp[closed_mask] * cs["group"]
            scatter_add(arrs["closed"], cidx)
            keep = ~closed_mask
            sel, j_age = sel[keep], j_age[keep]
            if coh is not None:
                coh = coh[keep]
            if grp is not None:
                grp = grp[keep]
            if sel.size == 0:
                return

        # 3. Open (active) pairs: evaluate d1 and (when moments on) dx, dy
        d_sel = self._d1[sel]
        fin = np.isfinite(d_sel)
        sel_fin = sel[fin]
        d_fin = d_sel[fin]

        mom_data = None
        if self._moments and sel_fin.size > 0:
            dx_fin = np.empty(sel_fin.size, dtype=np.float64)
            dy_fin = np.empty(sel_fin.size, dtype=np.float64)
            _components_pairs_kernel(
                sel_fin, pairs.a, pairs.b, view.lon1, view.lat1, dx_fin, dy_fin,
            )
            q_sep = ctx.quantities["separation"]
            id_, fin_d, bey_d = integer_samples(d_fin, q_sep)
            idx, fin_x, bey_x = integer_samples(dx_fin, q_sep)
            idy, fin_y, bey_y = integer_samples(dy_fin, q_sep)
            if ctx.beyond_max == "refuse":
                if bey_d.any():
                    self._refuse_beyond(d_fin, bey_d, sel_fin, g)
                if bey_x.any():
                    self._refuse_beyond(dx_fin, bey_x, sel_fin, g)
                if bey_y.any():
                    self._refuse_beyond(dy_fin, bey_y, sel_fin, g)
            all_fin_m = fin_d & fin_x & fin_y
            if not all_fin_m.all():
                fin_idx = np.flatnonzero(fin)
                fin[fin_idx[~all_fin_m]] = False
                d_fin = d_fin[all_fin_m]
                id_ = id_[all_fin_m]
                idx = idx[all_fin_m]
                idy = idy[all_fin_m]
                bey_d = bey_d[all_fin_m]
                bey_x = bey_x[all_fin_m]
                bey_y = bey_y[all_fin_m]
            mom_data = (id_, idx, idy, bey_d | bey_x | bey_y)

        bs = self._bstride
        bidx = j_age * bs["pair_age"]
        if coh is not None:
            bidx = bidx + coh * bs["cohort"]
        if grp is not None:
            bidx = bidx + grp * bs["group"]

        if not fin.all():
            scatter_add(arrs["invalid"], bidx[~fin])

        if not fin.any():
            return

        bidx_f = bidx[fin]
        j_f = j_age[fin]
        coh_f = None if coh is None else coh[fin]
        grp_f = None if grp is None else grp[fin]

        if self._sep_edges_m is not None:
            n_bins = self._sep_edges_m.size - 1
            s_bin = np.searchsorted(self._sep_edges_m, d_fin, side="right") - 1
            in_bins = (s_bin >= 0) & (s_bin < n_bins)
            if in_bins.any():
                hs = self._hstride
                hidx = j_f[in_bins] * hs["pair_age"] + s_bin[in_bins].astype(np.int64) * hs["separation"]
                if coh_f is not None:
                    hidx = hidx + coh_f[in_bins] * hs["cohort"]
                if grp_f is not None:
                    hidx = hidx + grp_f[in_bins] * hs["group"]
                scatter_add(arrs["hist"], hidx)
            if not in_bins.all():
                scatter_add(arrs["hist_outside"], bidx_f[~in_bins])

        if mom_data is not None:
            id_, idx, idy, any_bey = mom_data
            if any_bey.any():
                scatter_add(arrs["beyond"], bidx_f[any_bey])
            ok = ~any_bey
            if ok.any():
                bv = bidx_f[ok]
                vd = id_[ok]
                vx = idx[ok]
                vy = idy[ok]
                scatter_add(arrs["n"], bv)
                scatter_add(arrs["sum_d"], bv, vd)
                scatter_add(arrs["sum_d__d"], bv, vd * vd)
                scatter_add(arrs["sum_dx__dx"], bv, vx * vx)
                scatter_add(arrs["sum_dy__dy"], bv, vy * vy)
                scatter_add(arrs["sum_dx__dy"], bv, vx * vy)

    def state_out(self) -> Dict[str, StateArray]:
        """The six checkpointed per-pair state arrays (dims ``("pair",)``)."""
        self._require()
        return {
            "k": StateArray(self._k.copy(), ("pair",)),
            "last_g": StateArray(self._last_g.copy(), ("pair",)),
            "last_frac": StateArray(self._last_frac.copy(), ("pair",)),
            "started": StateArray(self._started.copy(), ("pair",)),
            "closed_n": StateArray(self._closed_n.copy(), ("pair",)),
            "cause": StateArray(self._cause.copy(), ("pair",)),
        }

    def write_open_state(self) -> Dict[str, StateArray]:
        """End-of-store pair table: global ``a``, ``b`` and the six state columns."""
        ctx = self._require()
        pairs = self._require_pairs()
        off = np.int64(ctx.particle_offset)
        return {
            "a": StateArray((pairs.a + off).astype(np.int64, copy=False), ("pair",)),
            "b": StateArray((pairs.b + off).astype(np.int64, copy=False), ("pair",)),
            "k": StateArray(self._k.copy(), ("pair",)),
            "last_g": StateArray(self._last_g.copy(), ("pair",)),
            "last_frac": StateArray(self._last_frac.copy(), ("pair",)),
            "started": StateArray(self._started.copy(), ("pair",)),
            "closed_n": StateArray(self._closed_n.copy(), ("pair",)),
            "cause": StateArray(self._cause.copy(), ("pair",)),
        }

    def commit(self) -> Dict[str, DenseArray]:
        """Copies of all dense int64 arrays of this leg, in the order of :meth:`shapes`."""
        self._require()
        return {name: DenseArray(self._arrays[name].copy(), self._dims[name])
                for name in self._dims}

    def coords(self) -> Dict[str, np.ndarray]:
        """Coordinates of the dense dims."""
        ctx = self._require()
        out: Dict[str, np.ndarray] = {}
        if self._ages:
            out["ages_days"] = np.array(self._ages, dtype=np.float64)
            out["cause"] = np.array(CLOSE_CAUSES, dtype=str)
        if self._sep_edges_km is not None:
            edges = np.array(self._sep_edges_km, dtype=np.float64)
            out["separation_lo_km"] = edges[:-1].copy()
            out["separation_hi_km"] = edges[1:].copy()
        if self._by_cohort:
            for col, v in ctx.cohort_table.items():
                out[col] = np.asarray(v).copy()
        if self._by_group:
            out["group"] = _group_values(self.inputs, self.name)
        return out

    def coord_dims(self) -> Dict[str, str]:
        """The dim of each coordinate of :meth:`coords`."""
        return _coord_dims(self.coords(), self._ctx.cohort_table, self.spec.by, _COORD_DIM)

    def attrs(self) -> Dict[str, object]:
        """Configuration-only metadata of the item's store group."""
        ctx = self._require()
        pairs = self._require_pairs()
        out: Dict[str, object] = {
            "measure": "pairs",
            "distance": _DISTANCE_ATTR,
            "time_order": _TIME_ORDER_ATTR,
            "max_cluster": int(pairs.max_cluster),
        }
        if self._ages:
            out["pair_steps"] = [int(s) for s in self._steps]
        if self._moments:
            q = ctx.quantities["separation"]
            out["components"] = _COMPONENTS_ATTR
            out["quantities"] = {
                "separation": {
                    "quantum": float(q.quantum),
                    "max": float(q.max),
                    "units": q.units,
                }
            }
            out["rounding_term"] = float(q.quantum) ** 2 / 12.0
            out["beyond_max"] = str(ctx.beyond_max)
        return out
