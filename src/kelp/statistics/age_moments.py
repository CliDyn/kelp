"""In-run fixed-point moments at listed particle ages (``age_moments``).

Each particle contributes at most once per listed age ``tau_k``, at the end of
the global step ``g`` whose age in steps ``(g + 1) - max(release_step, 0)``
equals the whole-step count ``n_k = tau_k * 86400 / dt``.  Eligibility at a
matched age is decided in strict order:

1. With ``cohort`` in ``by``, a particle without a cohort (-1) adds 1 to
   ``no_cohort[k]``.
2. With ``field_index`` in ``by``, a particle without a finite field entry at
   release (``k0 == -1``) adds 1 to ``no_field[k]``.
3. A particle whose post-hook status is not ``ALIVE`` adds 1 to
   ``ended[k, end_state, <by>]`` (0: ``beached``, 1: ``outside``).
4. Otherwise each enabled block (``displacement``, ``across`` / ``along``,
   ``velocity``, ``davis``) is evaluated with matched validity across all
   values of the block: every value finite and within its bound adds to the
   block's count and every sum of the block; any non-finite value adds to
   ``invalid_<block>``; all finite with any value beyond its bound adds to
   ``beyond_<block>`` (under ``beyond_max: count``) or stops the run (under
   ``beyond_max: refuse``).

Zonal displacement uses an integer turn counter ``turns`` (int16 per particle,
checkpointed) so displacements remain continuous across the antimeridian:
``dx = ((lon + 360 * turns) - lon_r) * cos(lat_r * DEG2RAD) * METERS_PER_DEG_LAT``
and ``dy = (lat - lat_r) * METERS_PER_DEG_LAT``.  ``turns`` changes only in a
step with pre-step status ``ALIVE``, post-hook status ``ALIVE`` or ``BEACHED``,
and both longitudes finite: ``+1`` when ``lon1 - lon0 < -180.0``, ``-1`` when
``lon1 - lon0 > 180.0``.

When ``velocity`` is enabled, each particle's release velocity ``u_release``,
``v_release`` (int32 per particle, checkpointed) is sampled at the start of its
release step ``g == release_step`` (pre-step status ``ALIVE``) and stored as an
integer sample (plain ``u`` / ``v`` or integer-difference eddy velocity
``I(u) - I(u_ref)`` / ``I(v) - I(v_ref)`` against ``reference``), with
:data:`RELEASE_INVALID` for non-finite samples and :data:`RELEASE_BEYOND` for
samples beyond the velocity bound under ``beyond_max: count`` (refused at the
release step under ``beyond_max: refuse``).  Because the release velocity is
kept as int32 with two reserved values, a velocity bound ``i_max >= 2**31 - 1``
is refused in :meth:`AgeMoments.accumulators_for` (preflight, before any
output).

The release field index ``k0`` and release field values ``c_r = F_k0(x_r)`` and
``a_r = A_k0(x_r)`` are recomputed from the geographic release positions at
every start and are never checkpointed.

The module imports neither :mod:`kelp.tracking` nor
:mod:`kelp.statistics.sampler`.
"""
from __future__ import annotations

from typing import ClassVar, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..core.geometry import DEG2RAD, METERS_PER_DEG_LAT
from ..core.particles import ParticleStatus
from .base import (Accumulator, DenseArray, ResolvedInputs, RunContext, StateArray, Statistic,
                   StepView, register_item, scatter_add)
from .clock import StatsClock, Windows
from .config import ItemSpec, snapshot_steps
from .items import (END_STATES, _coord_dims, _group_values, _n_cohorts, _n_groups,
                    _require_group, _require_weight_q, _strides)
from .quantities import Quantity, integer_samples, rounded

__all__ = ["AgeMoments", "RELEASE_INVALID", "RELEASE_BEYOND", "DISPLACEMENT_CONVENTION",
           "release_field_index"]

_ALIVE = int(ParticleStatus.ALIVE)
_BEACHED = int(ParticleStatus.BEACHED)
_OUTSIDE = int(ParticleStatus.OUTSIDE)

#: Reserved int32 value for a release velocity sample that is not finite.
RELEASE_INVALID = -2 ** 31
#: Reserved int32 value for a release velocity sample beyond its bound (``beyond_max: count``).
RELEASE_BEYOND = -2 ** 31 + 1
#: Exclusive upper limit on ``i_max`` for int32 release velocities with two reserved values.
_INT32_LIMIT = 2 ** 31 - 1

#: Convention stored in the ``displacement_convention`` item attribute.
DISPLACEMENT_CONVENTION = (
    "dx east, dy north in metres from the release position; physical, also in a backward run"
)

#: Coordinate -> dim map for ``age_moments`` (cohort table columns map to ``cohort``).
_COORD_DIM: Mapping[str, str] = {
    "ages_days": "moment_age",
    "end_state": "end_state",
    "field_index": "field_index",
    "group": "group",
}

_DISP_SUMS: Tuple[str, ...] = ("sum_dx", "sum_dy", "sum_dx__dx", "sum_dy__dy", "sum_dx__dy")
_VEL_SUMS: Tuple[str, ...] = (
    "sum_ur", "sum_ut", "sum_ur__ur", "sum_ut__ut", "sum_ur__ut",
    "sum_vr", "sum_vt", "sum_vr__vr", "sum_vt__vt", "sum_vr__vt",
    "sum_ur__vt", "sum_vr__ut",
)
_DAVIS_SUMS: Tuple[str, ...] = (
    "sum_ut__dx", "sum_ut__dy", "sum_vt__dx", "sum_vt__dy",
    "sum_ur__dx", "sum_ur__dy", "sum_vr__dx", "sum_vr__dy",
    "sum_davis_ut", "sum_davis_vt", "sum_davis_ur", "sum_davis_vr",
    "sum_davis_dx", "sum_davis_dy",
)


def release_field_index(F: np.ndarray) -> np.ndarray:
    """Index of the entry with smallest ``|F_k|`` at release, per particle.

    Parameters
    ----------
    F : numpy.ndarray
        2-D array of shape ``(K, P)`` holding the field values of the ``K``
        entries at the release positions of ``P`` particles.

    Returns
    -------
    numpy.ndarray
        int32 array of shape ``(P,)``: for each particle, the entry ``k`` in
        ``0 ... K - 1`` minimizing ``|F[k, p]|`` among finite entries (the
        smallest ``k`` wins a tie), or ``-1`` when no entry is finite.
    """
    arr = np.asarray(F, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"release_field_index: expected a 2-D (K, P) array, got shape {arr.shape}")
    k, p = arr.shape
    if p == 0:
        return np.empty(0, dtype=np.int32)
    if k == 0:
        return np.full(p, -1, dtype=np.int32)
    fin = np.isfinite(arr)
    any_fin = fin.any(axis=0)
    abs_v = np.where(fin, np.abs(arr), np.inf)
    best = np.argmin(abs_v, axis=0).astype(np.int32)
    return np.where(any_fin, best, np.int32(-1)).astype(np.int32)


@register_item("age_moments")
class AgeMoments(Statistic):
    """Fixed-point displacement and cross-field moments at listed particle ages."""

    needs_release_positions: ClassVar[bool] = True

    def __init__(self, spec: ItemSpec, inputs: ResolvedInputs) -> None:
        super().__init__(spec, inputs)
        opts = spec.options
        self._ages: Tuple[float, ...] = tuple(float(a) for a in opts["ages_days"])
        self._displacement: bool = bool(opts.get("displacement", False))
        across_name = opts.get("across")
        along_name = opts.get("along")
        self._across_name: Optional[str] = None if across_name is None else str(across_name)
        self._along_name: Optional[str] = None if along_name is None else str(along_name)
        self._velocity: bool = bool(opts.get("velocity", False))
        ref_name = opts.get("reference")
        self._ref_name: Optional[str] = None if ref_name is None else str(ref_name)
        self._davis: bool = bool(opts.get("davis", False))
        self._weighted: bool = bool(opts.get("weighted", False))
        self._by_cohort: bool = "cohort" in spec.by
        self._by_field_index: bool = "field_index" in spec.by
        self._by_group: bool = "group" in spec.by

        self._across = (inputs.fields[self._across_name]
                        if self._across_name is not None else None)
        self._along = (inputs.fields[self._along_name]
                       if self._along_name is not None else None)
        self._reference = (inputs.references[self._ref_name]
                           if self._ref_name is not None else None)
        self._u_qname: str = "u_eddy" if self._ref_name is not None else "u"
        self._v_qname: str = "v_eddy" if self._ref_name is not None else "v"
        if self._along is not None:
            m = int(self._along.n_entries)
            n = int(self._across.n_entries)
            if m != n:
                raise ValueError(
                    f"statistics item {self.name!r}: along: the field {self._along_name!r} has "
                    f"{m} entries, the across field {self._across_name!r} has {n} entries; "
                    "valid: two fields with the same field dim")

        if self._displacement:
            self.primary_array = "n_disp"
        elif self._across is not None:
            self.primary_array = "n_field"
        else:
            self.primary_array = "n_vel"

        self._ctx: Optional[RunContext] = None
        self._steps: Optional[np.ndarray] = None
        self._dims: Dict[str, Tuple[str, ...]] = {}
        self._stride: Dict[str, int] = {}
        self._estride: Dict[str, int] = {}
        self._arrays: Dict[str, np.ndarray] = {}
        self._turns: Optional[np.ndarray] = None
        self._u_release: Optional[np.ndarray] = None
        self._v_release: Optional[np.ndarray] = None
        self._coslat: Optional[np.ndarray] = None
        self._k0: Optional[np.ndarray] = None
        self._c_r: Optional[np.ndarray] = None
        self._a_r: Optional[np.ndarray] = None

    # -- sampling needs ----------------------------------------------------

    def sample_needs(self) -> Tuple[FrozenSet[str], bool]:
        """``({"u", "v"}, True)`` when ``velocity`` is on (start + end), else empty."""
        if self._velocity:
            return frozenset({"u", "v"}), True
        return frozenset(), False

    # -- helpers -----------------------------------------------------------

    def _field_sums(self) -> Tuple[str, ...]:
        if self._across is None:
            return ()
        if self._along is not None:
            return ("sum_c", "sum_c__c", "sum_a", "sum_a__a", "sum_a__c")
        return ("sum_c", "sum_c__c")

    def _require(self) -> RunContext:
        if self._ctx is None:
            raise RuntimeError(f"statistics item {self.name!r}: start() has not been called")
        return self._ctx

    # -- preflight, shapes, memory, headroom -------------------------------

    def check_plan(self, clock: StatsClock, path: str) -> None:
        """Refuse ages that are not whole, distinct steps of ``clock.dt``."""
        snapshot_steps(self._ages, clock.dt, path)

    def state_bytes(self, n_particles: int) -> int:
        """``2 * P`` bytes for ``turns`` (``displacement``) plus ``8 * P`` bytes for
        ``u_release`` and ``v_release`` (``velocity``)."""
        n = int(n_particles)
        return (2 * n if self._displacement else 0) + (8 * n if self._velocity else 0)

    def scratch_bytes(self, n_particles: int) -> int:
        """``20 * P`` bytes for ``k0``, ``c_r`` and ``a_r`` when ``across`` is on, else 0."""
        return 20 * int(n_particles) if self._across is not None else 0

    def shapes(self, *, windows: Mapping[str, Windows],
               cohort_table: Optional[Dict[str, np.ndarray]], three_d: bool,
               track_reason: bool) -> Dict[str, Tuple[Tuple[str, ...], Tuple[int, ...]]]:
        """Dense array shapes of all enabled blocks and side arrays."""
        del windows, three_d, track_reason
        k_ages = len(self._ages)
        by_dims: List[str] = []
        by_shape: List[int] = []
        for key in self.spec.by:
            if key == "cohort":
                by_dims.append("cohort")
                by_shape.append(_n_cohorts(cohort_table, self.name))
            elif key == "field_index":
                by_dims.append("field_index")
                by_shape.append(int(self._across.n_entries))
            elif key == "group":
                by_dims.append("group")
                by_shape.append(_n_groups(self.inputs, self.name))
            else:
                raise ValueError(f"statistics item {self.name!r}: by key {key!r} is not "
                                 f"available for a {self.type} item")

        bdims = ("moment_age",) + tuple(by_dims)
        bshape = (k_ages,) + tuple(by_shape)
        bds = (bdims, bshape)
        edims = ("moment_age", "end_state") + tuple(by_dims)
        eshape = (k_ages, len(END_STATES)) + tuple(by_shape)

        counts: List[str] = []
        sums: List[str] = []
        out: Dict[str, Tuple[Tuple[str, ...], Tuple[int, ...]]] = {}

        if self._displacement:
            for c in ("n_disp", "invalid_disp", "beyond_disp"):
                out[c] = bds
                counts.append(c)
            for s in _DISP_SUMS:
                out[s] = bds
                sums.append(s)

        if self._across is not None:
            for c in ("n_field", "invalid_field", "beyond_field"):
                out[c] = bds
                counts.append(c)
            for s in self._field_sums():
                out[s] = bds
                sums.append(s)

        if self._velocity:
            for c in ("n_vel", "invalid_vel", "beyond_vel"):
                out[c] = bds
                counts.append(c)
            for s in _VEL_SUMS:
                out[s] = bds
                sums.append(s)

        if self._davis:
            for c in ("n_davis", "invalid_davis", "beyond_davis"):
                out[c] = bds
                counts.append(c)
            for s in _DAVIS_SUMS:
                out[s] = bds
                sums.append(s)

        out["ended"] = (edims, eshape)
        counts.append("ended")
        if self._by_cohort:
            out["no_cohort"] = (("moment_age",), (k_ages,))
            counts.append("no_cohort")
        if self._by_field_index:
            out["no_field"] = (("moment_age",), (k_ages,))
            counts.append("no_field")

        if self._weighted:
            for c in counts:
                out[f"{c}_weight"] = out[c]
            for s in sums:
                out[f"w{s}"] = out[s]

        return out

    def accumulators(self, weight_term: int = 1) -> List[Accumulator]:
        """Count accumulators with ``step_bound = 1`` (preflight uses :meth:`accumulators_for`)."""
        counts: List[str] = []
        if self._displacement:
            counts += ["n_disp", "invalid_disp", "beyond_disp"]
        if self._across is not None:
            counts += ["n_field", "invalid_field", "beyond_field"]
        if self._velocity:
            counts += ["n_vel", "invalid_vel", "beyond_vel"]
        if self._davis:
            counts += ["n_davis", "invalid_davis", "beyond_davis"]
        counts.append("ended")
        if self._by_cohort:
            counts.append("no_cohort")
        if self._by_field_index:
            counts.append("no_field")
        out = [Accumulator(c, 1, 1, step_bound=1) for c in counts]
        if self._weighted:
            wt = int(weight_term)
            out += [Accumulator(f"{c}_weight", 1, wt, step_bound=1) for c in counts]
        return out

    def accumulators_for(self, weight_term: int, clock: StatsClock, scope_steps: int,
                         quantities: Mapping[str, Quantity]) -> List[Accumulator]:
        """Int64 headroom accumulators for every array (``multiplicity = 1``,
        ``step_bound = 1``)."""
        del clock, scope_steps
        wt = int(weight_term) if self._weighted else 1
        accs = self.accumulators(wt)

        sum_specs: List[Tuple[str, Tuple[str, ...]]] = []
        if self._displacement:
            sum_specs += [
                ("sum_dx", ("dx",)),
                ("sum_dy", ("dy",)),
                ("sum_dx__dx", ("dx", "dx")),
                ("sum_dy__dy", ("dy", "dy")),
                ("sum_dx__dy", ("dx", "dy")),
            ]
        if self._across is not None:
            an = self._across_name
            sum_specs += [
                ("sum_c", (an,)),
                ("sum_c__c", (an, an)),
            ]
            if self._along is not None:
                al = self._along_name
                sum_specs += [
                    ("sum_a", (al,)),
                    ("sum_a__a", (al, al)),
                    ("sum_a__c", (al, an)),
                ]
        if self._velocity:
            uq, vq = self._u_qname, self._v_qname
            for qn in (uq, vq):
                qq = quantities[qn]
                if int(qq.i_max) >= _INT32_LIMIT:
                    raise ValueError(
                        f"statistics.quantities.{qn}: max / quantum = {qq.max!r} / "
                        f"{qq.quantum!r} gives i_max {qq.i_max} >= 2**31 - 1; the release "
                        "velocity is kept as int32 with two reserved values; valid: a larger "
                        "quantum or a smaller max")
            sum_specs += [
                ("sum_ur", (uq,)),
                ("sum_ut", (uq,)),
                ("sum_ur__ur", (uq, uq)),
                ("sum_ut__ut", (uq, uq)),
                ("sum_ur__ut", (uq, uq)),
                ("sum_vr", (vq,)),
                ("sum_vt", (vq,)),
                ("sum_vr__vr", (vq, vq)),
                ("sum_vt__vt", (vq, vq)),
                ("sum_vr__vt", (vq, vq)),
                ("sum_ur__vt", (uq, vq)),
                ("sum_vr__ut", (vq, uq)),
            ]
        if self._davis:
            uq, vq = self._u_qname, self._v_qname
            sum_specs += [
                ("sum_ut__dx", (uq, "dx")),
                ("sum_ut__dy", (uq, "dy")),
                ("sum_vt__dx", (vq, "dx")),
                ("sum_vt__dy", (vq, "dy")),
                ("sum_ur__dx", (uq, "dx")),
                ("sum_ur__dy", (uq, "dy")),
                ("sum_vr__dx", (vq, "dx")),
                ("sum_vr__dy", (vq, "dy")),
                ("sum_davis_ut", (uq,)),
                ("sum_davis_vt", (vq,)),
                ("sum_davis_ur", (uq,)),
                ("sum_davis_vr", (vq,)),
                ("sum_davis_dx", ("dx",)),
                ("sum_davis_dy", ("dy",)),
            ]

        for name, qnames in sum_specs:
            term = 1
            for q in qnames:
                term *= int(quantities[q].i_max)
            accs.append(Accumulator(name, 1, term, step_bound=1, quantities=qnames))
            if self._weighted:
                accs.append(Accumulator(f"w{name}", 1, term * wt, step_bound=1, quantities=qnames))

        return accs

    # -- run ---------------------------------------------------------------

    def start(self, ctx: RunContext, state_in: Optional[Dict[str, np.ndarray]]) -> None:
        """Allocate leg accumulators, restore per-particle state on resume, and
        precompute release quantities (``cos(lat_r)``, ``k0``, ``c_r``, ``a_r``)."""
        needed: List[str] = []
        if self._displacement:
            needed += ["dx", "dy"]
        if self._across_name is not None:
            needed.append(self._across_name)
        if self._along_name is not None:
            needed.append(self._along_name)
        if self._velocity:
            needed += ["u", "v"]
            if self._reference is not None:
                needed += ["u_eddy", "v_eddy"]
        missing = [q for q in needed if q not in ctx.quantities]
        if missing:
            raise ValueError(f"statistics item {self.name!r}: RunContext.quantities lacks "
                             f"{', '.join(sorted(set(missing)))}")

        n_p = int(ctx.n_particles)
        if (ctx.release_lon is None or ctx.release_lat is None
                or np.shape(ctx.release_lon) != (n_p,) or np.shape(ctx.release_lat) != (n_p,)):
            raise ValueError(
                f"statistics item {self.name!r}: RunContext.release_lon/release_lat of shape "
                f"({n_p},) are required")

        self._steps = np.asarray(
            snapshot_steps(self._ages, ctx.clock.dt, f"statistics item {self.name!r}"),
            dtype=np.int64,
        )
        sh = self.shapes(windows=ctx.windows, cohort_table=ctx.cohort_table,
                         three_d=ctx.three_d, track_reason=ctx.track_reason)
        self._ctx = ctx
        self._dims = {name: dims for name, (dims, _shape) in sh.items()}
        bdims, bshape = sh[self.primary_array]
        self._stride = dict(zip(bdims, _strides(bshape)))
        edims, eshape = sh["ended"]
        self._estride = dict(zip(edims, _strides(eshape)))
        self._arrays = {name: np.zeros(shape, dtype=np.int64)
                        for name, (_dims, shape) in sh.items()}
        if self._by_group:
            _require_group(self.name, ctx)
        if self._weighted:
            _require_weight_q(self.name, ctx)

        if self._displacement:
            self._coslat = np.cos(np.asarray(ctx.release_lat, dtype=np.float64) * DEG2RAD)
            if state_in is None:
                self._turns = np.zeros(n_p, dtype=np.int16)
            else:
                if "turns" not in state_in:
                    raise ValueError(
                        f"statistics item {self.name!r}: the restart state has no 'turns'; "
                        "valid: turns")
                a = np.asarray(state_in["turns"])
                if a.shape != (n_p,):
                    raise ValueError(
                        f"statistics item {self.name!r}: the restart state's 'turns' has the "
                        f"shape {a.shape}; valid: {(n_p,)} (particles)")
                self._turns = np.array(a, dtype=np.int16, order="C")
        else:
            self._coslat = None
            self._turns = None

        if self._velocity:
            if state_in is None:
                self._u_release = np.full(n_p, RELEASE_INVALID, dtype=np.int32)
                self._v_release = np.full(n_p, RELEASE_INVALID, dtype=np.int32)
            else:
                valid_names = ("turns, u_release, v_release"
                               if self._displacement else "u_release, v_release")
                for sname, attr in (("u_release", "_u_release"), ("v_release", "_v_release")):
                    if sname not in state_in:
                        raise ValueError(
                            f"statistics item {self.name!r}: the restart state has no {sname!r}; "
                            f"valid: {valid_names}")
                    a = np.asarray(state_in[sname])
                    if a.shape != (n_p,):
                        raise ValueError(
                            f"statistics item {self.name!r}: the restart state's {sname!r} has "
                            f"the shape {a.shape}; valid: {(n_p,)} (particles)")
                    setattr(self, attr, np.array(a, dtype=np.int32, order="C"))
        else:
            self._u_release = None
            self._v_release = None

        if self._across is not None:
            n_entries = int(self._across.n_entries)
            best_abs = np.full(n_p, np.inf, dtype=np.float64)
            k0 = np.full(n_p, -1, dtype=np.int32)
            c_r = np.full(n_p, np.nan, dtype=np.float64)
            for e in range(n_entries):
                vals = self._across.at(e, ctx.release_lon, ctx.release_lat)
                with np.errstate(invalid="ignore"):
                    av = np.abs(vals)
                    better = np.isfinite(vals) & (av < best_abs)
                if better.any():
                    best_abs[better] = av[better]
                    k0[better] = np.int32(e)
                    c_r[better] = vals[better]
            self._k0 = k0
            self._c_r = c_r
            if self._along is not None:
                a_r = np.full(n_p, np.nan, dtype=np.float64)
                for e in range(n_entries):
                    m = k0 == e
                    if m.any():
                        a_r[m] = self._along.at(e, ctx.release_lon, ctx.release_lat, m)[m]
                self._a_r = a_r
            else:
                self._a_r = None
        else:
            self._k0 = None
            self._c_r = None
            self._a_r = None

    def _refuse_beyond(self, qname: str, raw: np.ndarray, bey: np.ndarray,
                       sel: np.ndarray, g: int) -> None:
        j = int(np.flatnonzero(bey)[0])
        pid = int(self._ctx.particle_offset) + int(sel[j])
        val = float(raw[j])
        qq = self._ctx.quantities[qname]
        raise ValueError(
            f"statistics item {self.name!r}: quantity {qname!r} = {val!r} at step {g} "
            f"(particle {pid}) is beyond its bound max = {qq.max!r} "
            f"(i_max {qq.i_max}); valid: a larger statistics.quantities.{qname}.max, "
            "or statistics.beyond_max: count")

    def _vel_integers(
        self, xu: np.ndarray, xv: np.ndarray, view: StepView, sel: np.ndarray,
        *, at_start: bool,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray,
               np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Convert float64 velocity samples on ``sel`` to integer samples,
        finiteness flags, beyond-bound flags and raw values (plain or eddy)."""
        ctx = self._ctx
        Q = ctx.quantities
        if self._reference is None:
            iu, fin_u, bey_u = integer_samples(xu, Q["u"])
            iv, fin_v, bey_v = integer_samples(xv, Q["v"])
            return iu, fin_u, bey_u, xu, iv, fin_v, bey_v, xv

        ref = self._reference
        cell = view.cell0(ref.grid)[sel] if at_start else view.cell(ref.grid)[sel]
        if ref.depth_bins is not None:
            layer = (ctx.inputs.depth_bins[ref.depth_bins].index(view.z0[sel])
                     if at_start else view.depth_bin(ref.depth_bins)[sel])
        else:
            layer = np.zeros(sel.size, dtype=np.int64)
        ref_u, ref_v, ref_ok = ref.at(cell, layer)

        qu, que = Q["u"], Q["u_eddy"]
        ru = rounded(xu, qu)
        with np.errstate(invalid="ignore"):
            reu = ru - ref_u.astype(np.float64)
        fin_u = np.isfinite(xu) & ref_ok
        with np.errstate(invalid="ignore"):
            bey_u = fin_u & ~(np.abs(reu) <= que.i_max)
        iu = np.where(fin_u & ~bey_u, reu, 0.0).astype(np.int64)
        raw_u = xu - ref_u.astype(np.float64) * qu.quantum

        qv, qve = Q["v"], Q["v_eddy"]
        rv = rounded(xv, qv)
        with np.errstate(invalid="ignore"):
            rev = rv - ref_v.astype(np.float64)
        fin_v = np.isfinite(xv) & ref_ok
        with np.errstate(invalid="ignore"):
            bey_v = fin_v & ~(np.abs(rev) <= qve.i_max)
        iv = np.where(fin_v & ~bey_v, rev, 0.0).astype(np.int64)
        raw_v = xv - ref_v.astype(np.float64) * qv.quantum

        return iu, fin_u, bey_u, raw_u, iv, fin_v, bey_v, raw_v

    def update(self, view: StepView) -> None:
        """Update per-step state (``turns``, release velocities) and accumulate
        moments for particles reaching a listed age."""
        ctx = self._ctx
        arrs = self._arrays

        # 1. Integer turn counter on every step (displacement enabled).
        if self._displacement:
            s0 = view.status0
            s1 = view.status1
            elig_t = (s0 == _ALIVE) & ((s1 == _ALIVE) | (s1 == _BEACHED))
            if elig_t.any():
                lon0 = view.lon0
                lon1 = view.lon1
                fin_t = elig_t & np.isfinite(lon0) & np.isfinite(lon1)
                if fin_t.any():
                    with np.errstate(invalid="ignore"):
                        dlon = lon1 - lon0
                        pos = fin_t & (dlon < -180.0)
                        neg = fin_t & (dlon > 180.0)
                    if pos.any():
                        self._turns[pos] += np.int16(1)
                    if neg.any():
                        self._turns[neg] -= np.int16(1)

        # 1b. Release velocity at the start of each particle's release step.
        if self._velocity:
            rel_mask = (view.g == ctx.release_step) & (view.status0 == _ALIVE)
            if rel_mask.any():
                rel_sel = np.flatnonzero(rel_mask)
                xu0 = view.sample("u", "start", rel_mask)[rel_sel]
                xv0 = view.sample("v", "start", rel_mask)[rel_sel]
                (iu0, fin_u0, bey_u0, raw_u0,
                 iv0, fin_v0, bey_v0, raw_v0) = self._vel_integers(
                    xu0, xv0, view, rel_sel, at_start=True)
                if ctx.beyond_max == "refuse":
                    if bey_u0.any():
                        self._refuse_beyond(self._u_qname, raw_u0, bey_u0, rel_sel, view.g)
                    if bey_v0.any():
                        self._refuse_beyond(self._v_qname, raw_v0, bey_v0, rel_sel, view.g)
                self._u_release[rel_sel] = np.where(
                    ~fin_u0, np.int32(RELEASE_INVALID),
                    np.where(bey_u0, np.int32(RELEASE_BEYOND), iu0.astype(np.int32)),
                )
                self._v_release[rel_sel] = np.where(
                    ~fin_v0, np.int32(RELEASE_INVALID),
                    np.where(bey_v0, np.int32(RELEASE_BEYOND), iv0.astype(np.int32)),
                )

        # 2. Match particles reaching one of the listed ages at this step end.
        steps = self._steps
        n = (view.g + 1) - ctx.release_step
        k = np.searchsorted(steps, n)
        np.minimum(k, steps.size - 1, out=k)
        sel = np.flatnonzero(steps[k] == n)
        if sel.size == 0:
            return
        k = k[sel].astype(np.int64)
        q = ctx.weight_q[sel] if self._weighted else None

        # 3. Eligibility in strict order: no_cohort -> no_field -> ended -> blocks.
        coh: Optional[np.ndarray] = None
        if self._by_cohort:
            coh = ctx.cohort[sel].astype(np.int64)
            none_c = coh < 0
            if none_c.any():
                scatter_add(arrs["no_cohort"], k[none_c])
                if q is not None:
                    scatter_add(arrs["no_cohort_weight"], k[none_c], q[none_c])
                keep = ~none_c
                sel, k, coh = sel[keep], k[keep], coh[keep]
                if q is not None:
                    q = q[keep]
                if sel.size == 0:
                    return

        fi: Optional[np.ndarray] = None
        if self._by_field_index:
            fi = self._k0[sel].astype(np.int64)
            none_f = fi < 0
            if none_f.any():
                scatter_add(arrs["no_field"], k[none_f])
                if q is not None:
                    scatter_add(arrs["no_field_weight"], k[none_f], q[none_f])
                keep = ~none_f
                sel, k, fi = sel[keep], k[keep], fi[keep]
                if coh is not None:
                    coh = coh[keep]
                if q is not None:
                    q = q[keep]
                if sel.size == 0:
                    return

        grp: Optional[np.ndarray] = (ctx.group[sel].astype(np.int64)
                                     if self._by_group else None)
        s1 = view.status1[sel]
        alive = s1 == _ALIVE
        if not alive.all():
            not_alive = ~alive
            end = np.full(sel.size, -1, dtype=np.int64)
            end[not_alive & (s1 == _BEACHED)] = 0
            end[not_alive & (s1 == _OUTSIDE)] = 1
            hit = end >= 0
            if hit.any():
                es = self._estride
                eidx = k[hit] * es["moment_age"] + end[hit] * es["end_state"]
                if coh is not None:
                    eidx = eidx + coh[hit] * es["cohort"]
                if fi is not None:
                    eidx = eidx + fi[hit] * es["field_index"]
                if grp is not None:
                    eidx = eidx + grp[hit] * es["group"]
                scatter_add(arrs["ended"], eidx)
                if q is not None:
                    scatter_add(arrs["ended_weight"], eidx, q[hit])
            sel = sel[alive]
            k = k[alive]
            if coh is not None:
                coh = coh[alive]
            if fi is not None:
                fi = fi[alive]
            if grp is not None:
                grp = grp[alive]
            if q is not None:
                q = q[alive]
            if sel.size == 0:
                return

        bs = self._stride
        bidx = k * bs["moment_age"]
        if coh is not None:
            bidx = bidx + coh * bs["cohort"]
        if fi is not None:
            bidx = bidx + fi * bs["field_index"]
        if grp is not None:
            bidx = bidx + grp * bs["group"]

        Q = ctx.quantities
        lon1 = view.lon1[sel]
        lat1 = view.lat1[sel]

        # 4. Evaluate blocks and check beyond_max: refuse before mutating accumulators.
        disp_data = None
        if self._displacement:
            lon_r = ctx.release_lon[sel]
            lat_r = ctx.release_lat[sel]
            turns_f = self._turns[sel].astype(np.float64)
            dx = ((lon1 + 360.0 * turns_f) - lon_r) * self._coslat[sel] * METERS_PER_DEG_LAT
            dy = (lat1 - lat_r) * METERS_PER_DEG_LAT
            ix, fin_x, bey_x = integer_samples(dx, Q["dx"])
            iy, fin_y, bey_y = integer_samples(dy, Q["dy"])
            if ctx.beyond_max == "refuse":
                if bey_x.any():
                    self._refuse_beyond("dx", dx, bey_x, sel, view.g)
                if bey_y.any():
                    self._refuse_beyond("dy", dy, bey_y, sel, view.g)
            disp_data = (ix, iy, fin_x & fin_y, bey_x | bey_y)

        field_data = None
        if self._across is not None:
            k0_s = self._k0[sel]
            c = np.full(sel.size, np.nan, dtype=np.float64)
            uniq_e = [int(e) for e in np.unique(k0_s) if e >= 0]
            for e in uniq_e:
                m = k0_s == e
                c[m] = self._across.at(e, lon1[m], lat1[m]) - self._c_r[sel[m]]
            ic, fin_c, bey_c = integer_samples(c, Q[self._across_name])
            if ctx.beyond_max == "refuse" and bey_c.any():
                self._refuse_beyond(self._across_name, c, bey_c, sel, view.g)
            if self._along is not None:
                a = np.full(sel.size, np.nan, dtype=np.float64)
                for e in uniq_e:
                    m = k0_s == e
                    a[m] = self._along.at(e, lon1[m], lat1[m]) - self._a_r[sel[m]]
                ia, fin_a, bey_a = integer_samples(a, Q[self._along_name])
                if ctx.beyond_max == "refuse" and bey_a.any():
                    self._refuse_beyond(self._along_name, a, bey_a, sel, view.g)
                field_data = (ic, ia, fin_c & fin_a, bey_c | bey_a)
            else:
                field_data = (ic, None, fin_c, bey_c)

        vel_data = None
        if self._velocity:
            end_mask = np.zeros(ctx.n_particles, dtype=bool)
            end_mask[sel] = True
            xut = view.sample("u", "end", end_mask)[sel]
            xvt = view.sample("v", "end", end_mask)[sel]
            (i_ut, fin_ut, bey_ut, raw_ut,
             i_vt, fin_vt, bey_vt, raw_vt) = self._vel_integers(
                xut, xvt, view, sel, at_start=False)
            if ctx.beyond_max == "refuse":
                if bey_ut.any():
                    self._refuse_beyond(self._u_qname, raw_ut, bey_ut, sel, view.g)
                if bey_vt.any():
                    self._refuse_beyond(self._v_qname, raw_vt, bey_vt, sel, view.g)
            ur_raw = self._u_release[sel]
            vr_raw = self._v_release[sel]
            fin_ur = ur_raw != RELEASE_INVALID
            fin_vr = vr_raw != RELEASE_INVALID
            bey_ur = ur_raw == RELEASE_BEYOND
            bey_vr = vr_raw == RELEASE_BEYOND
            i_ur = np.where(fin_ur & ~bey_ur, ur_raw, 0).astype(np.int64)
            i_vr = np.where(fin_vr & ~bey_vr, vr_raw, 0).astype(np.int64)
            vel_data = (i_ur, i_ut, i_vr, i_vt,
                        fin_ur & fin_vr & fin_ut & fin_vt,
                        bey_ur | bey_vr | bey_ut | bey_vt)

        # 5. Scatter-add each block.
        if disp_data is not None:
            ix, iy, all_fin, any_bey = disp_data
            valid = all_fin & ~any_bey
            invalid = ~all_fin
            beyond = all_fin & any_bey
            if valid.any():
                bv = bidx[valid]
                vx, vy = ix[valid], iy[valid]
                vx2, vy2, vxy = vx * vx, vy * vy, vx * vy
                scatter_add(arrs["n_disp"], bv)
                scatter_add(arrs["sum_dx"], bv, vx)
                scatter_add(arrs["sum_dy"], bv, vy)
                scatter_add(arrs["sum_dx__dx"], bv, vx2)
                scatter_add(arrs["sum_dy__dy"], bv, vy2)
                scatter_add(arrs["sum_dx__dy"], bv, vxy)
                if q is not None:
                    qv = q[valid]
                    scatter_add(arrs["n_disp_weight"], bv, qv)
                    scatter_add(arrs["wsum_dx"], bv, qv * vx)
                    scatter_add(arrs["wsum_dy"], bv, qv * vy)
                    scatter_add(arrs["wsum_dx__dx"], bv, qv * vx2)
                    scatter_add(arrs["wsum_dy__dy"], bv, qv * vy2)
                    scatter_add(arrs["wsum_dx__dy"], bv, qv * vxy)
            if invalid.any():
                bi = bidx[invalid]
                scatter_add(arrs["invalid_disp"], bi)
                if q is not None:
                    scatter_add(arrs["invalid_disp_weight"], bi, q[invalid])
            if beyond.any():
                bb = bidx[beyond]
                scatter_add(arrs["beyond_disp"], bb)
                if q is not None:
                    scatter_add(arrs["beyond_disp_weight"], bb, q[beyond])

        if field_data is not None:
            ic, ia, all_fin, any_bey = field_data
            valid = all_fin & ~any_bey
            invalid = ~all_fin
            beyond = all_fin & any_bey
            if valid.any():
                bv = bidx[valid]
                vc = ic[valid]
                vc2 = vc * vc
                scatter_add(arrs["n_field"], bv)
                scatter_add(arrs["sum_c"], bv, vc)
                scatter_add(arrs["sum_c__c"], bv, vc2)
                if ia is not None:
                    va = ia[valid]
                    va2, vac = va * va, va * vc
                    scatter_add(arrs["sum_a"], bv, va)
                    scatter_add(arrs["sum_a__a"], bv, va2)
                    scatter_add(arrs["sum_a__c"], bv, vac)
                if q is not None:
                    qv = q[valid]
                    scatter_add(arrs["n_field_weight"], bv, qv)
                    scatter_add(arrs["wsum_c"], bv, qv * vc)
                    scatter_add(arrs["wsum_c__c"], bv, qv * vc2)
                    if ia is not None:
                        scatter_add(arrs["wsum_a"], bv, qv * va)
                        scatter_add(arrs["wsum_a__a"], bv, qv * va2)
                        scatter_add(arrs["wsum_a__c"], bv, qv * vac)
            if invalid.any():
                bi = bidx[invalid]
                scatter_add(arrs["invalid_field"], bi)
                if q is not None:
                    scatter_add(arrs["invalid_field_weight"], bi, q[invalid])
            if beyond.any():
                bb = bidx[beyond]
                scatter_add(arrs["beyond_field"], bb)
                if q is not None:
                    scatter_add(arrs["beyond_field_weight"], bb, q[beyond])

        if vel_data is not None:
            i_ur, i_ut, i_vr, i_vt, v_fin, v_bey = vel_data
            valid = v_fin & ~v_bey
            invalid = ~v_fin
            beyond = v_fin & v_bey
            if valid.any():
                bv = bidx[valid]
                vur, vut = i_ur[valid], i_ut[valid]
                vvr, vvt = i_vr[valid], i_vt[valid]
                vel_terms = (
                    ("sum_ur", vur),
                    ("sum_ut", vut),
                    ("sum_ur__ur", vur * vur),
                    ("sum_ut__ut", vut * vut),
                    ("sum_ur__ut", vur * vut),
                    ("sum_vr", vvr),
                    ("sum_vt", vvt),
                    ("sum_vr__vr", vvr * vvr),
                    ("sum_vt__vt", vvt * vvt),
                    ("sum_vr__vt", vvr * vvt),
                    ("sum_ur__vt", vur * vvt),
                    ("sum_vr__ut", vvr * vut),
                )
                scatter_add(arrs["n_vel"], bv)
                for sname, sval in vel_terms:
                    scatter_add(arrs[sname], bv, sval)
                if q is not None:
                    qv = q[valid]
                    scatter_add(arrs["n_vel_weight"], bv, qv)
                    for sname, sval in vel_terms:
                        scatter_add(arrs[f"w{sname}"], bv, qv * sval)
            if invalid.any():
                bi = bidx[invalid]
                scatter_add(arrs["invalid_vel"], bi)
                if q is not None:
                    scatter_add(arrs["invalid_vel_weight"], bi, q[invalid])
            if beyond.any():
                bb = bidx[beyond]
                scatter_add(arrs["beyond_vel"], bb)
                if q is not None:
                    scatter_add(arrs["beyond_vel_weight"], bb, q[beyond])

        if self._davis:
            ix, iy, d_fin, d_bey = disp_data
            i_ur, i_ut, i_vr, i_vt, v_fin, v_bey = vel_data
            all_fin = d_fin & v_fin
            any_bey = d_bey | v_bey
            valid = all_fin & ~any_bey
            invalid = ~all_fin
            beyond = all_fin & any_bey
            if valid.any():
                bv = bidx[valid]
                vx, vy = ix[valid], iy[valid]
                vur, vut = i_ur[valid], i_ut[valid]
                vvr, vvt = i_vr[valid], i_vt[valid]
                davis_terms = (
                    ("sum_ut__dx", vut * vx),
                    ("sum_ut__dy", vut * vy),
                    ("sum_vt__dx", vvt * vx),
                    ("sum_vt__dy", vvt * vy),
                    ("sum_ur__dx", vur * vx),
                    ("sum_ur__dy", vur * vy),
                    ("sum_vr__dx", vvr * vx),
                    ("sum_vr__dy", vvr * vy),
                    ("sum_davis_ut", vut),
                    ("sum_davis_vt", vvt),
                    ("sum_davis_ur", vur),
                    ("sum_davis_vr", vvr),
                    ("sum_davis_dx", vx),
                    ("sum_davis_dy", vy),
                )
                scatter_add(arrs["n_davis"], bv)
                for sname, sval in davis_terms:
                    scatter_add(arrs[sname], bv, sval)
                if q is not None:
                    qv = q[valid]
                    scatter_add(arrs["n_davis_weight"], bv, qv)
                    for sname, sval in davis_terms:
                        scatter_add(arrs[f"w{sname}"], bv, qv * sval)
            if invalid.any():
                bi = bidx[invalid]
                scatter_add(arrs["invalid_davis"], bi)
                if q is not None:
                    scatter_add(arrs["invalid_davis_weight"], bi, q[invalid])
            if beyond.any():
                bb = bidx[beyond]
                scatter_add(arrs["beyond_davis"], bb)
                if q is not None:
                    scatter_add(arrs["beyond_davis_weight"], bb, q[beyond])

    def state_out(self) -> Dict[str, StateArray]:
        """Checkpoint state: ``turns`` (int16 ``(particle,)``) with ``displacement``
        and ``u_release`` / ``v_release`` (int32 ``(particle,)``) with ``velocity``."""
        self._require()
        out: Dict[str, StateArray] = {}
        if self._displacement:
            out["turns"] = StateArray(self._turns.copy(), ("particle",))
        if self._velocity:
            out["u_release"] = StateArray(self._u_release.copy(), ("particle",))
            out["v_release"] = StateArray(self._v_release.copy(), ("particle",))
        return out

    def commit(self) -> Dict[str, DenseArray]:
        """Copies of all dense int64 arrays of this leg, in the order of :meth:`shapes`."""
        self._require()
        return {name: DenseArray(self._arrays[name].copy(), self._dims[name])
                for name in self._dims}

    def coords(self) -> Dict[str, np.ndarray]:
        """Coordinates of ``moment_age``, ``end_state``, ``cohort`` and ``field_index``."""
        ctx = self._require()
        out: Dict[str, np.ndarray] = {
            "ages_days": np.array(self._ages, dtype=np.float64),
            "end_state": np.array(END_STATES, dtype=str),
        }
        if self._by_cohort:
            for col, v in ctx.cohort_table.items():
                out[col] = np.asarray(v).copy()
        if self._by_field_index:
            out["field_index"] = np.arange(int(self._across.n_entries), dtype=np.int32)
        if self._by_group:
            out["group"] = _group_values(self.inputs, self.name)
        return out

    def coord_dims(self) -> Dict[str, str]:
        """The dim of each coordinate of :meth:`coords`."""
        return _coord_dims(self.coords(), self._ctx.cohort_table, self.spec.by, _COORD_DIM)

    def attrs(self) -> Dict[str, object]:
        """Metadata of the item's store group."""
        ctx = self._require()
        Q = ctx.quantities
        blocks: Dict[str, Dict[str, object]] = {}
        symbols: Dict[str, str] = {}
        qorder: List[str] = []

        if self._displacement:
            blocks["displacement"] = {"count": "n_disp", "sums": list(_DISP_SUMS)}
            symbols["dx"] = "dx"
            symbols["dy"] = "dy"
            qorder += ["dx", "dy"]

        if self._across is not None:
            blocks["field"] = {"count": "n_field", "sums": list(self._field_sums())}
            symbols["c"] = self._across_name
            qorder.append(self._across_name)
            if self._along is not None:
                symbols["a"] = self._along_name
                if self._along_name not in qorder:
                    qorder.append(self._along_name)

        if self._velocity:
            uq, vq = self._u_qname, self._v_qname
            blocks["velocity"] = {"count": "n_vel", "sums": list(_VEL_SUMS)}
            symbols["ur"] = uq
            symbols["ut"] = uq
            symbols["vr"] = vq
            symbols["vt"] = vq
            for qn in (uq, vq):
                if qn not in qorder:
                    qorder.append(qn)

        if self._davis:
            uq, vq = self._u_qname, self._v_qname
            blocks["davis"] = {"count": "n_davis", "sums": list(_DAVIS_SUMS)}
            symbols["davis_ut"] = uq
            symbols["davis_vt"] = vq
            symbols["davis_ur"] = uq
            symbols["davis_vr"] = vq
            symbols["davis_dx"] = "dx"
            symbols["davis_dy"] = "dy"

        quantities_meta = {
            qn: {"quantum": float(Q[qn].quantum), "max": float(Q[qn].max), "units": Q[qn].units}
            for qn in qorder
        }
        rounding_term = {qn: float(Q[qn].quantum) ** 2 / 12.0 for qn in qorder}

        out: Dict[str, object] = {
            "measure": "particles at age",
            "moment_steps": [int(s) for s in self._steps],
            "blocks": blocks,
            "symbols": symbols,
            "quantities": quantities_meta,
            "rounding_term": rounding_term,
            "beyond_max": str(ctx.beyond_max),
            "displacement_convention": DISPLACEMENT_CONVENTION,
        }
        if self._velocity:
            out["velocity"] = "eddy" if self._reference is not None else "plain"
            out["reference"] = self._ref_name
        return out
