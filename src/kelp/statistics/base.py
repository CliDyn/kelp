"""The contract between the step loop and the statistics items.

An item (:class:`Statistic`) is registered under its ``type`` name
(:func:`register_item`) and sees one :class:`StepView` per executed step:
the particle states before the step (after the release activation of that
step) and after it (after the periodic fold and the beaching hook), in
geographic coordinates.  The arrays of a view are read-only views of the
state's arrays (rotated meshes: of their geographic conversion); an item
never writes into them and never keeps them past the call.

The light result of the statistics checks of a call is a :class:`RunPlan`
(``StatisticsSet.preflight``); the working set of the running call is a
:class:`RunContext` (``StatisticsSet.begin``).  :func:`check_headroom` is the
int64 bound of every integer accumulator over the run's declared scope, with
the optional step bound of an array (the most step ends at which one particle
can add to one bin of it).
"""
from __future__ import annotations

import abc
import math
from dataclasses import dataclass, field, fields
from types import MappingProxyType
from typing import (TYPE_CHECKING, Any, ClassVar, Dict, FrozenSet, Iterable, List, Mapping, Optional,
                    Sequence, Tuple, Type, Union)

import numpy as np

from .clock import (AgeBins, StatsClock, Windows, age_seconds, age_step_bound,
                    window_step_bound)
from .config import ItemSpec, WindowSpec
from .quantities import Quantity, quantum_parent

if TYPE_CHECKING:  # annotations only: the set imports the kernels' modules itself
    from .fields import FieldInput, ReferenceInput
    from .grids import DepthBins, DerivedLabels, Labels
    from .lines import LineSet

try:
    from numba import get_num_threads, njit, prange
    _HAVE_NUMBA = True
except ImportError:  # pragma: no cover - the environment ships numba
    _HAVE_NUMBA = False
    prange = range

    def get_num_threads() -> int:
        return 1

    def njit(**kwargs):
        return lambda func: func

__all__ = ["DenseArray", "StateArray", "StreamSpec", "Accumulator", "ResolvedInputs", "RunPlan",
           "RunContext", "Bracket", "StepFields", "StepView", "Statistic", "ITEM_TYPES",
           "register_item", "SET_TABLE", "TABLE_STEP_RULES", "table_class", "table_step_rules",
           "SCATTER_PARTIAL_MAX_BINS", "PARTIAL_MAX_TOTAL_BYTES", "scatter_add",
           "check_headroom", "LOCAL_QUANTITIES"]

#: Every integer accumulator must stay below this bound over the declared scope.
INT64_BOUND = 2 ** 63
#: The row columns that can order the rows of one particle before the step in
#: an item's unnamed stream (an item's ``row_subkey`` attribute wins), in this
#: order of preference.
_SUBKEY_COLUMNS = ("line", "field", "region")
#: The quantities a step view answers from the particle states alone (the
#: depth and the age in steps): they need no forcing snapshot.
LOCAL_QUANTITIES = frozenset({"z", "age"})
#: The ends of a step a sample can be taken at.
SAMPLE_ENDS = ("start", "end")


# ---------------------------------------------------------------------------
# Value types
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DenseArray:
    """A dense snapshot array of an item: int64 data and its dims."""
    data: np.ndarray
    dims: Tuple[str, ...]


@dataclass(frozen=True)
class StreamSpec:
    """One row stream of an item (:meth:`Statistic.streams`).

    Attributes
    ----------
    columns : dict
        Column name -> dtype, in the order the columns are written; holds
        ``particle``, ``g``, ``ordinal``, the subkey columns and the step
        columns.
    subkey : tuple of str, or str
        The columns that order the rows of one particle before ``g``, most
        significant first (``()`` for none); recorded as a list.  A single
        column given as text is recorded as text, the record entry of the
        stores of format 1.
    step_columns : tuple of str
        The columns that hold global steps; a jobs merge adds its rebase to
        each where the value is >= 0.  Holds ``g``.
    """
    columns: Mapping[str, np.dtype]
    subkey: Union[str, Tuple[str, ...]]
    step_columns: Tuple[str, ...] = ("g",)


@dataclass(frozen=True)
class StateArray:
    """Per-particle (or table) state of an item for a checkpoint; the leading
    dim is ``"particle"`` (local order) unless ``dims`` says otherwise."""
    data: np.ndarray
    dims: Tuple[str, ...]


@dataclass(frozen=True)
class Accumulator:
    """An integer accumulator of an item, for the headroom bound.

    Attributes
    ----------
    name : str
        The dense array it accumulates into.
    multiplicity : int
        Contributions one particle can make to it in one step (>= 1).
    max_term : int
        Largest absolute integer term of one contribution (>= 1).  For an
        array of fixed-point sums it is the product of the ``i_max`` of
        :attr:`quantities` (times the weight term of a weighted sum).
    step_bound : int or None
        The most step ends at which one particle can add to one bin of the
        array (an axis that bounds the steps per bin: a window, an age bin,
        ``every_steps``); ``None``: the scope's steps.  The bound uses the
        smaller of the two.
    quantities : tuple of str
        The quantities whose integer samples form the terms (a square lists
        one name twice); ``()`` for counts.
    """
    name: str
    multiplicity: int
    max_term: int
    step_bound: Optional[int] = None
    quantities: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for key in ("multiplicity", "max_term"):
            v = getattr(self, key)
            if isinstance(v, bool) or int(v) != v or int(v) < 1:
                raise ValueError(f"Accumulator {self.name!r}: {key} must be an integer >= 1, "
                                 f"got {v!r}")
            object.__setattr__(self, key, int(v))
        sb = self.step_bound
        if sb is not None:
            if isinstance(sb, bool) or int(sb) != sb or int(sb) < 1:
                raise ValueError(f"Accumulator {self.name!r}: step_bound must be None or an "
                                 f"integer >= 1, got {sb!r}")
            object.__setattr__(self, "step_bound", int(sb))
        qs = self.quantities
        if isinstance(qs, str) or not all(isinstance(q, str) for q in qs):
            raise ValueError(f"Accumulator {self.name!r}: quantities must be a sequence of "
                             f"quantity names, got {qs!r}")
        object.__setattr__(self, "quantities", tuple(qs))


def _frozen_mapping(d: Optional[Mapping[str, Any]]) -> Mapping[str, Any]:
    return MappingProxyType(dict(d or {}))


def _empty_mapping() -> Mapping[str, Any]:
    return MappingProxyType({})


@dataclass(frozen=True)
class ResolvedInputs:
    """The decoded inputs of a statistics section (immutable).

    Built once per ``run_tracking`` call and shared by the sets of all its
    realizations.  The mappings are read-only.

    Attributes
    ----------
    grids, labels, depth_bins, age_bins, window_specs : mapping
        By definition name.
    line_sets : mapping
        Crossings item name -> its :class:`~kelp.statistics.lines.LineSet`.
    provenance : mapping
        Input name (``"grids.<n>"``, ``"labels.<n>"``, ``"lines.<item>"``,
        ``"fields.<n>"``, ``"references.<n>"``) -> ``{"sha256", "grid", "path"}``.
    nbytes : int
        Decoded size of the arrays above and below.
    fields : mapping
        Field name -> its :class:`~kelp.statistics.fields.FieldInput` (empty
        without ``statistics.fields``).
    references : mapping
        Reference name -> its :class:`~kelp.statistics.fields.ReferenceInput`
        (empty without ``statistics.references``).
    groups : mapping
        Resolved metadata of ``statistics.groups`` (empty without the key):
        ``values`` (sorted distinct int32 array), ``var``, ``path``,
        ``n_rows``, ``trajectory_key``, ``kelp_version``, ``jobs`` and
        ``realization`` (None unless the file records it).
    n_classes : int
        Number of hash classes (``statistics.classes.count``), or ``0``
        without ``statistics.classes``.
    """
    grids: Mapping[str, object]
    labels: Mapping[str, Union[Labels, DerivedLabels]]
    depth_bins: Mapping[str, DepthBins]
    age_bins: Mapping[str, AgeBins]
    window_specs: Mapping[str, WindowSpec]
    line_sets: Mapping[str, LineSet]
    provenance: Mapping[str, dict]
    nbytes: int
    fields: Mapping[str, FieldInput] = field(default_factory=_empty_mapping)
    references: Mapping[str, ReferenceInput] = field(default_factory=_empty_mapping)
    groups: Mapping[str, Any] = field(default_factory=_empty_mapping)
    n_classes: int = 0

    def __post_init__(self) -> None:
        for f in fields(self):
            if f.name not in ("nbytes", "n_classes"):
                object.__setattr__(self, f.name, _frozen_mapping(getattr(self, f.name)))
        object.__setattr__(self, "nbytes", int(self.nbytes))
        object.__setattr__(self, "n_classes", int(self.n_classes))


@dataclass(frozen=True)
class RunPlan:
    """The light result of ``StatisticsSet.preflight`` for one call.

    No array of particle length: the clock, the leg's windows, the sampling
    phases, the cohort table, the item shapes and the byte counts.

    Attributes
    ----------
    clock : StatsClock
        The record clock of the call (fresh call: its origin ``t_g0`` is the
        origin the step loop computes for the call).
    start_step, n_steps : int
        First global step of the call and its number of steps.
    planned_steps : int
        Steps of the whole configured run.
    three_d, track_reason : bool
    windows : mapping
        Window name -> :class:`~kelp.statistics.clock.Windows` of this leg.
    phases : mapping
        Item name -> sampling phase (items with ``every_steps > 1``).
    cohort_table : dict or None
        The cohort table columns (no per-particle index).
    shapes : mapping
        Item name -> dense array name -> ``(dims, shape)``.
    nbytes_working : int
        What ``begin`` and the items allocate for the call.
    nbytes_plan : int
        The size of this plan.
    quantities : mapping
        Name -> :class:`~kelp.statistics.quantities.Quantity`, resolved once
        for the call (empty for a section of store format 1, which samples
        nothing).
    beyond_max : str
        ``statistics.beyond_max`` (``"refuse"`` when not set).
    variable_units : mapping
        Scalar of ``statistics.variables`` -> the ``units`` attribute of its
        dataset variable (only the scalars that have one).
    """
    clock: StatsClock
    start_step: int
    n_steps: int
    planned_steps: int
    three_d: bool
    track_reason: bool
    windows: Mapping[str, Windows]
    phases: Mapping[str, int]
    cohort_table: Optional[Dict[str, np.ndarray]]
    shapes: Mapping[str, Dict[str, Tuple[Tuple[str, ...], Tuple[int, ...]]]]
    nbytes_working: int
    nbytes_plan: int
    quantities: Mapping[str, Quantity] = field(default_factory=_empty_mapping)
    beyond_max: str = "refuse"
    variable_units: Mapping[str, str] = field(default_factory=_empty_mapping)
    release_fingerprint: Optional[str] = None


@dataclass
class RunContext:
    """The working set of one ``run_single_realization`` call, built by
    ``StatisticsSet.begin`` from the plan.

    Attributes
    ----------
    release_step : numpy.ndarray
        int64 ``(P,)``: ``max(r, 0)`` of every particle's release step.
    cohort : numpy.ndarray or None
        int32 ``(P,)``: the cohort row of every particle (-1: none).
    weight_q : numpy.ndarray or None
        int64 ``(P,)``, read-only: the integer weight ``q_p`` of every
        particle (``ParticleWeights.q``, shared, not copied); None without
        ``statistics.weights``.  With ``statistics.weights.property`` a view
        of a buffer the set refreshes before the items of every step: the
        weight at the end of that step, to be read in ``update`` only.
    quantities, beyond_max, variable_units
        The plan's (:class:`RunPlan`).
    job : int
        The run's job key (``statistics.job``, default 0).
    release_lon, release_lat, release_z : numpy.ndarray or None
        float64 ``(P,)``, geographic, read-only: per-particle release
        positions, filled by ``StatisticsSet.begin`` when an item sets
        :attr:`Statistic.needs_release_positions`, else None.
    group : numpy.ndarray or None
        int32 ``(P,)``, read-only: per-particle index on the ``group``
        coordinate when ``statistics.groups`` is set, else None.
    hash_class : numpy.ndarray or None
        uint8 ``(P,)``, read-only: hash-assigned particle class in
        ``0 .. n_classes - 1`` when ``statistics.classes`` is set, else None.
    derived : mapping
        Derived scalar of ``statistics.derived`` -> ``(theta, salinity,
        theta_offset)``: :meth:`StepView.sample` answers the name with
        ``sigma2_teos10(theta - theta_offset, salinity)`` of the samples of
        its two inputs (``theta_offset`` 273.15 for theta in kelvin, 0.0 in
        degrees Celsius); empty without ``statistics.derived``.
    ts_convention : str
        ``data.ts_convention`` of the run: ``"eos80"`` (the derived densities
        take potential temperature and practical salinity,
        ``sigma2_teos10``) or ``"teos10"`` (Conservative Temperature and
        Absolute Salinity as given, ``sigma2_teos10_ct_sa``).
    """
    clock: StatsClock
    n_particles: int
    particle_offset: int
    start_step: int
    n_steps: int
    planned_steps: int
    three_d: bool
    track_reason: bool
    release_step: np.ndarray
    cohort: Optional[np.ndarray]
    cohort_table: Optional[Dict[str, np.ndarray]]
    windows: Mapping[str, Windows]
    inputs: ResolvedInputs
    weight_q: Optional[np.ndarray] = None
    quantities: Mapping[str, Quantity] = field(default_factory=_empty_mapping)
    beyond_max: str = "refuse"
    variable_units: Mapping[str, str] = field(default_factory=_empty_mapping)
    job: int = 0
    release_lon: Optional[np.ndarray] = None
    release_lat: Optional[np.ndarray] = None
    release_z: Optional[np.ndarray] = None
    group: Optional[np.ndarray] = None
    hash_class: Optional[np.ndarray] = None
    derived: Mapping[str, Tuple[str, str, float]] = field(default_factory=_empty_mapping)
    ts_convention: str = "eos80"


# ---------------------------------------------------------------------------
# The forcing of a step (the hook's ``fields``)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Bracket:
    """The forcing at one instant: two raw snapshots and the weight of ``b``.

    The value at the instant is ``(1 - alpha) * x(a) + alpha * x(b)`` per
    particle.  At an instant on a record (``alpha`` within 1e-12 of 0 or 1)
    the bracket holds that record's snapshot alone: ``a is b`` and ``alpha
    == 0.0``.  The snapshots are the step loop's own objects (read-only for
    the statistics).
    """
    a: Any
    b: Any
    alpha: float


@dataclass(frozen=True)
class StepFields:
    """What the step loop hands ``StatisticsSet.update`` for one step of a
    set that samples (``StatisticsSet.sample_needs`` not empty).

    Attributes
    ----------
    start, end : Bracket
        The forcing at the step-start and at the step-end instant on the
        forcing clock (temporal mode: the brackets of the two instants;
        discrete mode: the step's record, and the next record, or the
        step's record when there is none).
    mesh, numerics
        The run's mesh and ``numerics`` section, for the interpolators.
    """
    start: Bracket
    end: Bracket
    mesh: Any
    numerics: Any


# ---------------------------------------------------------------------------
# The step view
# ---------------------------------------------------------------------------

def _readonly_view(a: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """A read-only view of ``a`` (never a copy; ``a`` itself is untouched)."""
    if a is None:
        return None
    v = np.asarray(a).view()
    v.flags.writeable = False
    return v


class StepView:
    """What the items see of global step ``g``.

    ``status0`` and ``lon0/lat0/z0`` are the state before the step, after the
    release activation of the step; ``status1``, ``reason1`` and
    ``lon1/lat1/z1`` the state after the step, the periodic fold and the
    beaching hook.  Positions are geographic.  Every array is a read-only
    view; the lookups (:meth:`cell`, :meth:`label`, ...) are computed once
    per step and shared by the items.

    Parameters
    ----------
    g : int
        Global step.
    ctx : RunContext
    prev, state : ParticleState
        The states before and after the step.
    lon0, lat0, lon1, lat1 : numpy.ndarray
        Geographic positions of ``prev`` and ``state`` (the state's own
        arrays on a geographic mesh).
    sampler : EndpointSampler, optional
        The set's endpoint sampler, bound to this step
        (:mod:`kelp.statistics.sampler`); None when the step loop gave no
        forcing (then :meth:`sample` answers ``z`` and ``age`` only).
    shared_picks : iterable of str, optional
        Names of fields whose picked values can be reused by several consumers.
    band_fields : iterable of str, optional
        Names of fields shared with post-step band labels.
    """

    __slots__ = ("g", "ctx", "status0", "status1", "reason1", "lon0", "lat0", "z0",
                 "lon1", "lat1", "z1", "_prev", "_state", "_moved", "_cells", "_labels",
                 "_cells0", "_labels0", "_depth", "_windows", "_ages", "_sampler", "_samples",
                 "_fields_end", "_fields_start", "_picks_end", "_band_fields")

    def __init__(self, g: int, ctx: RunContext, prev: Any, state: Any, lon0: np.ndarray,
                 lat0: np.ndarray, lon1: np.ndarray, lat1: np.ndarray, *,
                 sampler: Any = None, shared_picks: Iterable[str] = (),
                 band_fields: FrozenSet[str] = frozenset()) -> None:
        self.g = int(g)
        self.ctx = ctx
        self.status0 = _readonly_view(prev.status)
        self.status1 = _readonly_view(state.status)
        self.reason1 = _readonly_view(getattr(state, "failure_reason", None))
        self.lon0 = _readonly_view(lon0)
        self.lat0 = _readonly_view(lat0)
        self.z0 = _readonly_view(prev.z)
        self.lon1 = _readonly_view(lon1)
        self.lat1 = _readonly_view(lat1)
        self.z1 = _readonly_view(state.z)
        self._prev = prev
        self._state = state
        self._moved: Optional[np.ndarray] = None
        self._cells: Dict[str, np.ndarray] = {}
        self._labels: Dict[str, np.ndarray] = {}
        self._cells0: Dict[str, np.ndarray] = {}
        self._labels0: Dict[str, np.ndarray] = {}
        self._depth: Dict[str, np.ndarray] = {}
        self._windows: Dict[str, int] = {}
        self._ages: Dict[str, np.ndarray] = {}
        self._sampler = sampler
        # (quantity, end) -> [covered (P,), values (P,) ...]: the samples taken so
        # far (u and v share one entry: [covered, u, v])
        self._samples: Dict[Tuple[str, str], List[np.ndarray]] = {}
        # field name -> [covered (P,), values (n_entries, P)]: the values of a
        # statistics.fields input at the post-step positions taken so far
        self._fields_end: Dict[str, List[np.ndarray]] = {}
        self._fields_start: Dict[str, np.ndarray] = {}
        self._band_fields = band_fields
        # A field picked by multiple consumers may retain one entry and
        # value per particle for this step.
        self._picks_end = dict.fromkeys(shared_picks)

    def field_end(self, field: Any, entry: int, mask: np.ndarray) -> np.ndarray:
        """Entry ``entry`` of a ``statistics.fields`` input at the post-step positions.

        The values equal ``field.at(entry, lon1, lat1, mask)`` bit for bit.
        They are kept for the step: a call evaluates every entry of the field
        at once, for the particles of ``mask`` not taken yet, so the items of
        a set that name the same field (and one item's loop over the entries)
        share one evaluation per particle and step.

        Parameters
        ----------
        field : FieldInput
        entry : int
        mask : numpy.ndarray
            bool ``(P,)``: the particles to evaluate.

        Returns
        -------
        numpy.ndarray
            float64 ``(P,)``, a new array; NaN outside ``mask``.
        """
        e = int(entry)
        if not 0 <= e < field.n_entries:
            raise IndexError(f"statistics.fields.{field.name}: entry {e} does not exist; "
                             f"valid: 0 ... {field.n_entries - 1}")
        covered, vals = self._field_end_values(field, mask)
        return np.where(mask, vals[e], np.nan)

    def field_end_all(self, field: Any, mask: Optional[np.ndarray]) -> np.ndarray:
        """Cached ``(n_entries, P)`` field values with every particle of ``mask`` evaluated.

        The returned array is shared for this step and valid at every particle
        of ``mask`` (callers must not mutate it or read outside ``mask``).
        """
        return self._field_end_values(field, mask)[1]

    def _field_end_values(self, field: Any, mask: Optional[np.ndarray]) -> List[np.ndarray]:
        """``[covered, values]`` of a field with every particle of ``mask`` taken."""
        n = self.status0.shape[0]
        held = self._fields_end.get(field.name)
        if held is None:
            held = [np.zeros(n, dtype=bool), np.empty((field.n_entries, n), dtype=np.float64)]
            self._fields_end[field.name] = held
        covered, vals = held
        need = ~covered
        if mask is not None:
            need &= np.asarray(mask, dtype=bool)
        idx = np.flatnonzero(need)
        if idx.size:
            field.entries_at(self.lon1, self.lat1, idx, vals)
            covered[idx] = True
        return held

    def band_end(self, spec: DerivedLabels, sel: np.ndarray
                 ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Cached field values at ``sel`` and any gridded segment labels."""
        values = self._field_end_selected(spec.field, sel)
        source = spec.definition.entry_labels
        return values, None if source is None else self.label(source)

    def _field_end_selected(self, field: Any, sel: np.ndarray) -> np.ndarray:
        n = self.status1.size
        held = self._fields_end.get(field.name)
        if held is None:
            held = [np.zeros(n, dtype=bool), np.empty((field.n_entries, n), dtype=np.float64)]
            self._fields_end[field.name] = held
        covered, vals = held
        miss = sel[~covered[sel]]
        if miss.size:
            field.entries_at(self.lon1, self.lat1, miss, vals)
            covered[miss] = True
        return vals

    def field_end_pick(self, field: Any, sel: np.ndarray, entry: np.ndarray) -> np.ndarray:
        """Entry ``entry[t]`` of a field at the post-step position of particle ``sel[t]``.

        Equal to ``field.at(entry[t], lon1, lat1)[sel[t]]`` bit for bit, NaN
        where ``entry[t] < 0``.  Takes the values :meth:`field_end` holds for
        the step where it holds them. If multiple items pick from the same
        field, a second pick of the same entry and particle uses the retained
        value.

        Returns
        -------
        numpy.ndarray
            float64 ``(len(sel),)``.
        """
        sel = np.asarray(sel, dtype=np.int64).reshape(-1)
        ent = np.asarray(entry, dtype=np.int64).reshape(-1)
        if field.name in self._band_fields:
            out = np.full(sel.size, np.nan, dtype=np.float64)
            ok = ent >= 0
            if ok.any():
                s = sel[ok]
                vals = self._field_end_selected(field, s)
                out[ok] = vals[ent[ok], s]
            return out
        held = self._fields_end.get(field.name)
        share = field.name in self._picks_end
        if held is None and not share:
            return field.pick_at(self.lon1[sel], self.lat1[sel], ent)
        out = np.full(sel.size, np.nan, dtype=np.float64)
        ok = ent >= 0
        rest = ok
        if held is not None:
            covered, vals = held
            have = ok & covered[sel]
            if have.any():
                out[have] = vals[ent[have], sel[have]]
            rest = ok & ~have
        if not rest.any():
            return out
        if not share:
            s = sel[rest]
            out[rest] = field.pick_at(self.lon1[s], self.lat1[s], ent[rest])
        else:
            n = self.status0.shape[0]
            picks = self._picks_end[field.name]
            if picks is None:
                picks = (np.full(n, -1, dtype=np.int64), np.empty(n, dtype=np.float64))
                self._picks_end[field.name] = picks
            p_ent, p_val = picks
            again = rest & (p_ent[sel] == ent)
            if again.any():
                out[again] = p_val[sel[again]]
            new = rest & ~again
            if new.any():
                s = sel[new]
                v = field.pick_at(self.lon1[s], self.lat1[s], ent[new])
                out[new] = v
                p_ent[s] = ent[new]
                p_val[s] = v
        return out

    def sample(self, quantity: str, where: str, mask: np.ndarray) -> np.ndarray:
        """A quantity at the start or the end of the step, per particle of ``mask``.

        ``z`` is the state's depth (``z0`` / ``z1``) and ``age`` the whole
        steps since release (``g - r`` at the start, ``g + 1 - r`` at the
        end, with ``r = max(release step, 0)``), both as float64.  Every
        other quantity (``u``, ``v``, ``w``, a scalar of the snapshots) is
        the endpoint sample of the set's sampler at the state's position
        and the end's instant
        (:meth:`kelp.statistics.sampler.EndpointSampler.sample`).  The
        samples are kept for the step: a later call computes only the
        particles of its ``mask`` not taken yet (``u`` and ``v`` are always
        taken together), so the items of a set share one sample per
        particle and quantity.  A derived scalar of ``RunContext.derived``
        is computed from the samples of its two inputs (taken and kept
        through this method) for the particles not taken yet, and kept like
        any quantity.

        Parameters
        ----------
        quantity : str
        where : str
            ``"start"`` or ``"end"``.
        mask : numpy.ndarray
            bool ``(P,)``: the particles to sample.

        Returns
        -------
        numpy.ndarray
            float64 ``(P,)``, a new array; NaN outside ``mask`` and where the
            sample is undefined (a point outside the mesh, a NaN value).

        Raises
        ------
        ValueError
            ``where`` not ``start`` or ``end``, or a mask of another shape.
        RuntimeError
            A forcing quantity on a step without forcing (the step loop
            gives forcing only to a set whose items declare
            :meth:`Statistic.sample_needs`).
        """
        if where not in SAMPLE_ENDS:
            raise ValueError(f"StepView.sample: where={where!r}; valid: start, end")
        mask = np.asarray(mask, dtype=bool)
        n = self.status0.shape[0]
        if mask.shape != (n,):
            raise ValueError(f"StepView.sample: a mask of the shape {mask.shape} for {n} "
                             "particles; valid: one bool per particle")
        start = where == "start"
        if quantity == "z":
            return np.where(mask, np.asarray(self.z0 if start else self.z1, dtype=np.float64),
                            np.nan)
        if quantity == "age":
            age = self.g - self.ctx.release_step + (0 if start else 1)
            return np.where(mask, age.astype(np.float64), np.nan)
        spec = (getattr(self.ctx, "derived", None) or {}).get(quantity)
        if spec is not None:
            return self._sample_derived(quantity, spec, where, mask)
        sampler = self._sampler
        if sampler is None:
            raise RuntimeError(
                f"statistics: step {self.g} has no forcing to sample {quantity!r} from; the "
                "step loop hands it only to a set whose items declare the quantity in "
                "sample_needs()")
        names = ("u", "v") if quantity in ("u", "v") else (quantity,)
        held = self._samples.get((names[0], where))
        if held is None:
            held = [np.zeros(n, dtype=bool)] + [np.full(n, np.nan) for _ in names]
            for name in names:
                self._samples[(name, where)] = held
        covered = held[0]
        need = mask & ~covered
        if need.any():
            if len(names) == 2:
                got = sampler.sample_uv(where, need)
            else:
                got = (sampler.sample(quantity, where, need),)
            for k, x in enumerate(got):
                held[1 + k][need] = x[need]
            covered |= need
        return np.where(mask, held[1 + names.index(quantity)], np.nan)

    def _sample_derived(self, quantity: str, spec: Tuple[str, str, float], where: str,
                        mask: np.ndarray) -> np.ndarray:
        """A derived scalar at ``where`` for ``mask``: sigma2 (TEOS-10) of the
        samples of its inputs, computed once per particle and end; the
        formula follows the run's ``data.ts_convention``
        (:attr:`RunContext.ts_convention`): ``sigma2_teos10`` of potential
        temperature and practical salinity, or ``sigma2_teos10_ct_sa`` of
        Conservative Temperature and Absolute Salinity.  The kelvin offset
        of theta is taken off either temperature."""
        from .eos import sigma2_teos10, sigma2_teos10_ct_sa

        n = self.status0.shape[0]
        held = self._samples.get((quantity, where))
        if held is None:
            held = [np.zeros(n, dtype=bool), np.full(n, np.nan)]
            self._samples[(quantity, where)] = held
        covered = held[0]
        need = mask & ~covered
        if need.any():
            theta, salinity, offset = spec
            t = self.sample(theta, where, need)
            s = self.sample(salinity, where, need)
            idx = np.flatnonzero(need)
            fn = (sigma2_teos10_ct_sa
                  if getattr(self.ctx, "ts_convention", "eos80") == "teos10"
                  else sigma2_teos10)
            held[1][idx] = fn(t[idx] - float(offset), s[idx])
            covered |= need
        return np.where(mask, held[1], np.nan)

    def sample_many(self, quantities: Sequence[str], where: str,
                    mask: np.ndarray) -> Dict[str, np.ndarray]:
        """Sample multiple quantities at ``where`` for ``mask``, batching scalars.

        Bit-identical to calling :meth:`sample` for each quantity, but evaluates
        any uncached forcing scalars sharing the same needed particle mask in
        one fused :meth:`EndpointSampler.sample_scalars` call.  A derived
        scalar leaves the batch and its two inputs join it; it is then
        computed by :meth:`sample` from their kept samples.
        """
        if where not in SAMPLE_ENDS:
            raise ValueError(f"StepView.sample: where={where!r}; valid: start, end")
        mask = np.asarray(mask, dtype=bool)
        n = self.status0.shape[0]
        if mask.shape != (n,):
            raise ValueError(f"StepView.sample: a mask of the shape {mask.shape} for {n} "
                             "particles; valid: one bool per particle")
        unique = list(dict.fromkeys(quantities))
        sampler = self._sampler
        # Group uncached forcing scalars that can share one sample_scalars call
        if sampler is not None and hasattr(sampler, "sample_scalars"):
            derived = getattr(self.ctx, "derived", None) or {}
            scalar_names = []
            for q in unique:
                if q in ("z", "age", "u", "v", "w"):
                    continue
                spec = derived.get(q)
                scalar_names.extend((q,) if spec is None else spec[:2])
            scalar_names = list(dict.fromkeys(scalar_names))
            if len(scalar_names) > 1:
                by_need: Dict[bytes, Tuple[np.ndarray, List[str]]] = {}
                for q in scalar_names:
                    held = self._samples.get((q, where))
                    if held is None:
                        held = [np.zeros(n, dtype=bool), np.full(n, np.nan)]
                        self._samples[(q, where)] = held
                    need = mask & ~held[0]
                    if need.any():
                        key = held[0].tobytes()
                        grp = by_need.get(key)
                        if grp is None:
                            by_need[key] = (need, [q])
                        else:
                            grp[1].append(q)
                for need, grp_names in by_need.values():
                    if len(grp_names) > 1:
                        got_list = sampler.sample_scalars(grp_names, where, need)
                        for q, x in zip(grp_names, got_list):
                            held = self._samples[(q, where)]
                            held[1][need] = x[need]
                            held[0] |= need
        return {q: self.sample(q, where, mask) for q in unique}

    @property
    def moved(self) -> np.ndarray:
        """bool ``(P,)``: any of the three state coordinates changed in the step."""
        if self._moved is None:
            p, s = self._prev, self._state
            m = (p.lon != s.lon) | (p.lat != s.lat) | (p.z != s.z)
            m.flags.writeable = False
            self._moved = m
        return self._moved

    def cell(self, grid: str) -> np.ndarray:
        """int32 ``(P,)``: the cell of ``grid`` holding the post-step position (-1: none)."""
        c = self._cells.get(grid)
        if c is None:
            c = np.asarray(self.ctx.inputs.grids[grid].cell_of(self.lon1, self.lat1),
                           dtype=np.int32)
            c.flags.writeable = False
            self._cells[grid] = c
        return c

    def label(self, labels: str) -> np.ndarray:
        """int32 ``(L, P)``: the labels of the post-step position, one row per layer."""
        lab = self._labels.get(labels)
        if lab is None:
            from .grids import DerivedLabels

            spec = self.ctx.inputs.labels[labels]
            if isinstance(spec, DerivedLabels):
                values = self._field_end_values(spec.field, None)[1]
                source = spec.definition.entry_labels
                lab = spec.from_values(values, None if source is None else self.label(source))
            else:
                lab = np.ascontiguousarray(spec.at(self.cell(spec.grid)))
            lab.flags.writeable = False
            self._labels[labels] = lab
        return lab

    def cell0(self, grid: str) -> np.ndarray:
        """int32 ``(P,)``: the cell of ``grid`` holding the pre-step position (-1: none)."""
        c = self._cells0.get(grid)
        if c is None:
            c = np.asarray(self.ctx.inputs.grids[grid].cell_of(self.lon0, self.lat0),
                           dtype=np.int32)
            c.flags.writeable = False
            self._cells0[grid] = c
        return c

    def label0(self, labels: str) -> np.ndarray:
        """int32 ``(L, P)``: the labels of the pre-step position, one row per layer."""
        lab = self._labels0.get(labels)
        if lab is None:
            from .grids import DerivedLabels

            spec = self.ctx.inputs.labels[labels]
            if isinstance(spec, DerivedLabels):
                field = spec.field
                values = self._fields_start.get(field.name)
                if values is None:
                    values = np.empty((field.n_entries, self.status0.size), dtype=np.float64)
                    field.entries_at(self.lon0, self.lat0, np.arange(self.status0.size), values)
                    self._fields_start[field.name] = values
                source = spec.definition.entry_labels
                lab = spec.from_values(values, None if source is None else self.label0(source))
            else:
                lab = np.ascontiguousarray(spec.at(self.cell0(spec.grid)))
            lab.flags.writeable = False
            self._labels0[labels] = lab
        return lab

    def depth_bin(self, name: str) -> np.ndarray:
        """int32 ``(P,)``: the depth bin of the post-step depth (-1: none)."""
        d = self._depth.get(name)
        if d is None:
            d = self.ctx.inputs.depth_bins[name].index(self.z1)
            d.flags.writeable = False
            self._depth[name] = d
        return d

    def window_end(self, name: str) -> int:
        """Index of the window of ``name`` that holds the step end; -1 outside."""
        w = self._windows.get(name)
        if w is None:
            ctx = self.ctx
            w = int(ctx.windows[name].index(ctx.clock.step_end(self.g)))
            self._windows[name] = w
        return w

    def age_bin_end(self, name: str) -> np.ndarray:
        """int32 ``(P,)``: the age bin of every particle at the step end (-1: none)."""
        a = self._ages.get(name)
        if a is None:
            ctx = self.ctx
            a = ctx.inputs.age_bins[name].index(
                age_seconds(self.g, 1.0, ctx.release_step, ctx.clock.dt))
            a.flags.writeable = False
            self._ages[name] = a
        return a


# ---------------------------------------------------------------------------
# The item contract and the registry
# ---------------------------------------------------------------------------

class Statistic(abc.ABC):
    """One statistics item.

    Life cycle per call: ``check_plan``, ``shapes`` and ``accumulators_for``
    (preflight, before any allocation), ``start`` (allocation; ``state_in``
    from a restart),
    ``update`` once per executed step, then ``commit`` / ``state_out`` /
    ``take_stream_rows`` whenever the set writes.

    Class attributes
    ----------------
    type : str
        The registered type name (set by :func:`register_item`).
    table_rule : dict
        How each table of the item merges across ``shards``, ``legs`` and
        ``jobs``.
    window_rule : str
        ``"step_end"`` or ``"event"``: which windows a store keeps.
    step_columns : tuple of str
        Table columns that hold global steps (rebased in a jobs merge where
        the table's ``count`` is > 0, unless :attr:`table_step_rules` says
        otherwise).
    table_row_dim : str
        The dim along which the item's end-of-store table has its rows
        (``"particle"``: one row per particle; ``"pending"``, ``"pair"``,
        ...).  Under the rule ``concat`` every array of the table with this
        dim is concatenated along it, in the order of the merge's inputs
        (shards by particle range, jobs by job key); a jobs merge adds
        ``job`` and ``last_covered_step`` along it.  The other arrays are
        taken from the last input.
    table_sort_key : tuple of str
        The key columns by which a table whose rows are not one per particle
        is written sorted; such a table holds global particle indices in its
        key columns, so the concatenation of shards in particle-range order is
        the table of the uncut run.  ``()``: rows one per particle, in
        particle order.
    table_step_rules : dict or None
        Table column -> where a jobs merge adds its rebase: ``"count"``
        (where the table's ``count`` is > 0) or ``"nonneg"`` (where the value
        is >= 0, element by element; -1 means "none").  None: every column of
        :attr:`step_columns` by ``"count"``.
    needs_release_positions : bool
        When True, ``StatisticsSet.begin`` fills
        ``RunContext.release_lon``/``release_lat``/``release_z`` (geographic,
        read-only) before ``start``.
    needs_pairs : bool
        When True, ``build_statistics_set`` and ``info_lines`` bind the run's
        :class:`~kelp.statistics.pairs.ParticlePairs` via ``bind_pairs(pairs)``
        right after constructing the item.
    primary_array : str or None
        Name of the dense array whose size gives the item's bin count in
        run summaries and ``kelp info`` (default ``"count"``; ``None`` for a
        table-only item without dense arrays).

    Instance attributes
    -------------------
    expiry : bool
        True when the run sets ``time.max_age_days``: the item's shapes,
        coordinates and attributes then carry the expired status (status 5)
        as an end state of its own.  Set per instance by
        ``build_statistics_set`` and ``info_lines`` right after the item is
        built (default False: the shapes of a run without the key).
    declared : tuple of int
        The module status codes (6-8: SURFACED, SETTLED, RETIRED) the run's
        modules declare, sorted.  Set per instance next to ``expiry`` by
        ``build_statistics_set`` and ``info_lines`` (default ``()``: a run
        whose modules declare none of them, or a run without modules).
    reasons : tuple of int
        The run's declared reason codes in code order
        (``config.run_reasons``): the ``reason`` coordinate of a ``failures``
        item, whose ``beached_to_retired`` transition needs ``ICE_ABSENT`` (5)
        among them.  Set per instance next to ``declared`` (default
        ``(0, 1, 2, 3, 4)``: a run whose modules declare no other reason, or a
        run without modules).
    releases_settled : bool
        A module of the run lets a SETTLED particle move again
        (``DeclaredCodes.releases_settled``): the ``failures`` item then has
        the transition ``settled_to_alive``.  Set per instance next to
        ``declared`` (default False).
    """
    type: ClassVar[str] = ""
    table_rule: ClassVar[Dict[str, str]] = {"shards": "concat", "legs": "last", "jobs": "concat"}
    window_rule: ClassVar[str] = "step_end"
    step_columns: ClassVar[Tuple[str, ...]] = ()
    table_row_dim: ClassVar[str] = "particle"
    table_sort_key: ClassVar[Tuple[str, ...]] = ()
    table_step_rules: ClassVar[Optional[Dict[str, str]]] = None
    needs_release_positions: ClassVar[bool] = False
    needs_pairs: ClassVar[bool] = False
    primary_array: ClassVar[Optional[str]] = "count"
    expiry: bool = False
    declared: Tuple[int, ...] = ()
    reasons: Tuple[int, ...] = (0, 1, 2, 3, 4)
    releases_settled: bool = False

    @classmethod
    def table_step_rule(cls, column: str) -> Optional[str]:
        """Step rebase rule for table column ``column``: ``"count"``,
        ``"nonneg"``, or ``None``.

        Returns ``table_step_rules[column]`` when :attr:`table_step_rules`
        is set and holds ``column``, else ``"count"`` for a column of
        :attr:`step_columns`, else ``None``.  Subclasses whose step column
        names depend on configuration override this method.
        """
        rules = cls.table_step_rules
        if rules is not None and column in rules:
            rule = rules[column]
            return None if rule is None else str(rule)
        if column in cls.step_columns:
            return "count"
        return None

    def __init__(self, spec: ItemSpec, inputs: ResolvedInputs) -> None:
        self.spec = spec
        self.inputs = inputs
        self.name = spec.name
        self._ctx: Optional[RunContext] = None
        #: The rows of the unnamed stream not yet taken (:meth:`take_rows`).
        self._rows: List[Dict[str, np.ndarray]] = []

    def sample_needs(self) -> Tuple[FrozenSet[str], bool]:
        """The quantities the item samples through :meth:`StepView.sample`,
        and whether it samples at the step start.

        Default: ``(frozenset(), False)``, an item that samples nothing.
        ``z`` and ``age`` may be listed: the view answers them from the
        states, so a set whose items list nothing else gets no forcing from
        the step loop.

        Returns
        -------
        (frozenset of str, bool)
        """
        return frozenset(), False

    def sample_spec(self) -> Optional[Tuple[int, Optional[Union[float, str]]]]:
        """``(every_steps, origin)`` of an item that samples every N steps, else None.

        ``origin`` is seconds on the clock axis, ``None`` (0.0 on the clock
        axis) or an ISO date (converted on the clock's calendar axis).
        """
        return None

    @abc.abstractmethod
    def shapes(self, *, windows: Mapping[str, Windows],
               cohort_table: Optional[Dict[str, np.ndarray]], three_d: bool,
               track_reason: bool) -> Dict[str, Tuple[Tuple[str, ...], Tuple[int, ...]]]:
        """The dense arrays of the item: name -> ``(dims, shape)``."""

    @abc.abstractmethod
    def accumulators(self, weight_term: int = 1) -> List[Accumulator]:
        """The integer accumulators, from the item's spec and inputs alone.

        Parameters
        ----------
        weight_term : int
            The headroom term of a weighted sum, ``max(1, max |q_p|)``
            (``ParticleWeights.max_term``).  A weighted item (``weighted:
            true``) adds, for each count accumulator, its weight twin with the
            same multiplicity and ``max_term = weight_term``; other items
            ignore it.
        """

    def accumulators_for(self, weight_term: int, clock: StatsClock, scope_steps: int,
                         quantities: Mapping[str, Quantity]) -> List[Accumulator]:
        """The integer accumulators of the call, for the headroom bound.

        The set's plan calls this (not :meth:`accumulators`) once per call,
        after the shapes and before ``start``; an item whose accumulators
        depend on the clock (step bounds of windows and age bins), on the
        scope or on the quantities overrides it.

        Parameters
        ----------
        weight_term : int
            ``max(1, max |q_p|)`` (see :meth:`accumulators`).
        clock : StatsClock
            The record clock of the call.
        scope_steps : int
            The steps of the headroom scope.
        quantities : mapping
            Name -> :class:`~kelp.statistics.quantities.Quantity` of the
            call (empty for a section of store format 1).

        Returns
        -------
        list of Accumulator
            Default: ``accumulators(weight_term)`` for an item with
            ``weighted: true``, else ``accumulators()``.
        """
        if self.spec.options.get("weighted", False):
            return self.accumulators(weight_term)
        return self.accumulators()

    def check_plan(self, clock: StatsClock, path: str) -> None:
        """Refuse what needs the resolved clock of the call (default: nothing).

        Called by the set's plan (preflight, or a ``begin`` without one) for
        every item, after the sampling phases and before the cohort table,
        so before anything is written.

        Parameters
        ----------
        clock : StatsClock
            The record clock of the call (its ``dt`` and direction resolved).
        path : str
            The item's dotted config path for the messages
            (``statistics.items[i]``).

        Raises
        ------
        ValueError
            The item cannot run on this clock (the message starts with ``path``).
        """
        return None

    def state_bytes(self, n_particles: int) -> int:
        """Bytes of per-particle state the item keeps for ``n_particles``."""
        return 0

    def state_bytes_for(self, n_particles: int, *, three_d: bool) -> int:
        """Bytes of per-particle state for ``n_particles``, knowing whether
        the run is 3-D.  Default: :meth:`state_bytes`."""
        del three_d
        return self.state_bytes(n_particles)

    def scratch_bytes(self, n_particles: int) -> int:
        """Bytes of transient per-step or lookup scratch for ``n_particles``
        (not checkpointed)."""
        del n_particles
        return 0

    def window_lookback_steps(self, clock: StatsClock) -> int:
        """Steps before a leg's first step whose windows the item may still
        count into (0 for items without cross-leg pending events)."""
        del clock
        return 0

    def generation_line(self) -> Optional[str]:
        """Optional status line printed after a generation commit (None by default)."""
        return None

    @abc.abstractmethod
    def start(self, ctx: RunContext, state_in: Optional[Dict[str, np.ndarray]]) -> None:
        """Allocate for the call; ``state_in`` is the item's restart state."""

    @abc.abstractmethod
    def update(self, view: StepView) -> None:
        """Account one executed step."""

    def state_out(self) -> Dict[str, StateArray]:
        """The item's checkpoint state."""
        return {}

    @abc.abstractmethod
    def commit(self) -> Dict[str, DenseArray]:
        """The dense snapshot so far (this leg)."""

    def coords(self) -> Dict[str, np.ndarray]:
        """Coordinates of the dense dims."""
        return {}

    def attrs(self) -> Dict[str, object]:
        """Attributes of the item's group (conventions, sampling, ...)."""
        return {}

    def write_open_state(self) -> Dict[str, StateArray]:
        """End-of-store tables (e.g. what is open when the store closes).

        ``{}``: the item has no table.  An item with a table returns its
        arrays in every store, as zero-length arrays when the table is empty
        (never ``{}``): a merge refuses inputs whose tables differ, and a
        table merged by ``concat`` needs every shard's and job's arrays.
        """
        return {}

    def stream_columns(self) -> Optional[Dict[str, np.dtype]]:
        """Columns of the item's event rows, or None for an item without rows."""
        return None

    def take_rows(self) -> Optional[Dict[str, np.ndarray]]:
        """The event rows since the last call, in the order they came (empty
        columns when there are none); None without :meth:`stream_columns`."""
        cols = self.stream_columns()
        if cols is None:
            return None
        rows, self._rows = self._rows, []
        return _concat_rows(rows, cols)

    def streams(self) -> Dict[Optional[str], StreamSpec]:
        """The item's row streams: stream name (None: the unnamed stream) -> spec.

        Default: none for an item without :meth:`stream_columns`; else the
        unnamed stream of those columns, its subkey the one column of
        :func:`_row_subkey` given as text (so its record entry is that of
        the stores of format 1), step column ``g``.
        """
        cols = self.stream_columns()
        if cols is None:
            return {}
        return {None: StreamSpec(dict(cols), _row_subkey(self, cols), ("g",))}

    def take_stream_rows(self) -> Dict[Optional[str], Optional[Dict[str, np.ndarray]]]:
        """The rows of each stream since the last call: stream name -> rows
        (None or a missing name: no rows).  Default: :meth:`take_rows` as
        the unnamed stream's rows."""
        return {None: self.take_rows()}

    # -- the ``by`` keys every item type reads the same way ----------------

    def _require(self) -> RunContext:
        """The context of the call, refused before :meth:`start`."""
        if self._ctx is None:
            raise RuntimeError(f"statistics item {self.name!r}: start() was not called")
        return self._ctx

    def _require_run_columns(self, ctx: RunContext, weighted: bool) -> None:
        """Refuse a context without the per-particle columns the item reads:
        the group and the class with those ``by`` keys, ``q_p`` with ``weighted``."""
        if "group" in self.spec.by:
            _require_group(self.name, ctx)
        if "class" in self.spec.by:
            _require_hash_class(self.name, ctx)
        if weighted:
            _require_weight_q(self.name, ctx)

    def _by_key_size(self, key: str, windows: Mapping[str, Windows],
                     cohort_table: Optional[Dict[str, np.ndarray]]) -> int:
        """Length of the dim of a ``by`` key that several item types have:
        ``depth``, ``window``, ``cohort``, ``age``, ``group``, ``class``; any
        other key is refused (an item asks for its own keys first)."""
        sp, inp = self.spec, self.inputs
        if key == "depth":
            return int(inp.depth_bins[sp.depth_bins].n)
        if key == "window":
            return int(windows[sp.window].keys.size)
        if key == "cohort":
            return _n_cohorts(cohort_table, self.name)
        if key == "age":
            return int(inp.age_bins[sp.age_bins].n)
        if key == "group":
            return _n_groups(inp, self.name)
        if key == "class":
            return _n_classes(inp, self.name)
        raise ValueError(f"statistics item {self.name!r}: by key {key!r} is not available "
                         f"for a {self.type} item")

    def _by_key_index(self, key: str, g: Union[int, np.ndarray], frac: np.ndarray,
                      particle: np.ndarray) -> np.ndarray:
        """int64 bin (-1: none) on the key ``window``, ``cohort``, ``age``,
        ``group`` or ``class`` of events of the local particles ``particle``
        at step ``g`` and step fraction ``frac``."""
        ctx, sp = self._ctx, self.spec
        if key == "window":
            idx = ctx.windows[sp.window].index(ctx.clock.time(g, frac))
        elif key == "cohort":
            idx = ctx.cohort[particle]
        elif key == "age":
            idx = self.inputs.age_bins[sp.age_bins].index(
                age_seconds(g, frac, ctx.release_step[particle], ctx.clock.dt))
        elif key == "group":
            idx = ctx.group[particle]
        elif key == "class":
            idx = ctx.hash_class[particle]
        else:
            raise ValueError(f"statistics item {self.name!r}: by key {key!r} is not available "
                             f"for a {self.type} item")
        return np.asarray(idx).astype(np.int64, copy=False)

    def _by_key_coords(self, key: str) -> Dict[str, np.ndarray]:
        """The coordinates of the dim of one ``by`` key that several item types
        have (copies); ``{}`` for a key of the item's own."""
        ctx, sp, inp = self._ctx, self.spec, self.inputs
        if key == "label":
            lab = inp.labels[sp.labels]
            out = {"label": np.arange(lab.n_labels, dtype=np.int32)}
            if lab.names is not None:
                out["label_name"] = np.array(lab.names, dtype=str)
            return out
        if key == "depth":
            e = inp.depth_bins[sp.depth_bins].edges
            return {"depth_lo": e[:-1].copy(), "depth_hi": e[1:].copy()}
        if key == "window":
            w = ctx.windows[sp.window]
            return {"window": w.keys.copy(), "window_start": w.start.copy(),
                    "window_end": w.end.copy()}
        if key == "cohort":
            return {col: np.asarray(v).copy() for col, v in ctx.cohort_table.items()}
        if key == "age":
            e = inp.age_bins[sp.age_bins].edges_days
            return {"age_lo_days": e[:-1].copy(), "age_hi_days": e[1:].copy()}
        if key == "group":
            return {"group": _group_values(inp, self.name)}
        if key == "class":
            return {"class": _class_values(inp, self.name)}
        return {}

    def _step_bound(self, keys: Sequence[str], clock: StatsClock,
                    also: Sequence[int] = ()) -> Optional[int]:
        """The most steps that can add to one bin: the smallest bound of the
        ``window`` and ``age`` keys among ``keys`` and of ``also``; None without any."""
        sp = self.spec
        bounds: List[int] = list(also)
        if "window" in keys and sp.window is not None:
            bounds.append(window_step_bound(self.inputs.window_specs[sp.window], clock))
        if "age" in keys and sp.age_bins is not None:
            bounds.append(age_step_bound(self.inputs.age_bins[sp.age_bins], clock.dt))
        return min(bounds) if bounds else None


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


def _weighted(spec: ItemSpec) -> bool:
    """The item's ``weighted`` option (``False`` when the spec has no such key)."""
    return bool(spec.options.get("weighted", False))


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


def _concat_rows(chunks: List[Dict[str, np.ndarray]],
                 cols: Mapping[str, np.dtype]) -> Dict[str, np.ndarray]:
    if not chunks:
        return {c: np.zeros(0, dtype=dt) for c, dt in cols.items()}
    if len(chunks) == 1:
        return {c: chunks[0][c].astype(dt, copy=False) for c, dt in cols.items()}
    return {c: np.concatenate([r[c] for r in chunks]).astype(dt, copy=False)
            for c, dt in cols.items()}


def _beyond_bound(name: str, quantity: str, value: float, g: int, who: str,
                  q: Quantity) -> ValueError:
    """The refusal (``beyond_max: refuse``) of a value of ``quantity`` of ``who``
    beyond its bound at step ``g``."""
    fix = ("a larger statistics.headroom.steps" if quantity == "age"
           else f"a larger statistics.quantities.{quantity}.max")
    return ValueError(
        f"statistics item {name!r}: quantity {quantity!r} = {value!r} at step {g} "
        f"({who}) is beyond its bound max = {q.max!r} (i_max {q.i_max}); valid: {fix}, "
        "or statistics.beyond_max: count")


def _row_subkey(item: Statistic, columns: Mapping[str, np.dtype]) -> str:
    """The column that orders an item's rows of one particle before the step
    in its unnamed stream: the item's ``row_subkey`` attribute, else the first
    of ``line``, ``field``, ``region`` among its columns."""
    key = getattr(item, "row_subkey", None)
    if key is None:
        key = next((c for c in _SUBKEY_COLUMNS if c in columns), None)
    if key is None:
        raise ValueError(f"statistics item {item.name!r}: its rows have no subkey column "
                         f"(one of {', '.join(_SUBKEY_COLUMNS)}); columns: "
                         f"{', '.join(columns)}")
    return str(key)


#: Registered item classes by type name.
ITEM_TYPES: Dict[str, Type[Statistic]] = {}


def register_item(type_name: str):
    """Class decorator: register a :class:`Statistic` subclass as ``type_name``.

    A second class under the same name is refused, unless it is the same
    class definition again (same module and qualified name: a reload).
    """
    def deco(cls: Type[Statistic]) -> Type[Statistic]:
        if not (isinstance(cls, type) and issubclass(cls, Statistic)):
            raise TypeError(f"register_item({type_name!r}): {cls!r} is not a Statistic subclass")
        old = ITEM_TYPES.get(type_name)
        if old is not None and old is not cls and (
                old.__module__, old.__qualname__) != (cls.__module__, cls.__qualname__):
            raise ValueError(f"register_item: item type {type_name!r} is already registered "
                             f"by {old.__module__}.{old.__qualname__}")
        cls.type = type_name
        ITEM_TYPES[type_name] = cls
        return cls
    return deco


#: The table group of the set's own per-particle table (particles, cohorts).
SET_TABLE = "_set"
#: The rules of :attr:`Statistic.table_step_rules`.
TABLE_STEP_RULES = ("count", "nonneg")


def table_class(group: str, item_type: Optional[str], *, context: str) -> Type[Statistic]:
    """The class that declares how the end-of-store table ``group`` merges
    and reads: :class:`Statistic` for the set's table ``_set``, else the
    registered class of ``item_type``.

    Parameters
    ----------
    group : str
        The table group (an item name, or ``"_set"``).
    item_type : str or None
        The item's type in the store's configuration.
    context : str
        The start of the message (``"statistics merge"``, ``"statistics
        store <path>"``).

    Raises
    ------
    ValueError
        ``item_type`` is not a registered item type.
    """
    if group == SET_TABLE:
        return Statistic
    cls = ITEM_TYPES.get(item_type) if isinstance(item_type, str) else None
    if cls is None:
        raise ValueError(f"{context}: the table group {group!r} belongs to no known item type "
                         f"(type {item_type!r}); known: {', '.join(sorted(ITEM_TYPES))}")
    return cls


def table_step_rules(cls: Type[Statistic], group: str, *, context: str) -> Dict[str, str]:
    """Table column -> step rule of ``cls`` (:attr:`Statistic.table_step_rules`,
    or every :attr:`Statistic.step_columns` by ``"count"``).

    Raises
    ------
    ValueError
        A rule that is not one of :data:`TABLE_STEP_RULES`.
    """
    rules = cls.table_step_rules
    if rules is None:
        return {str(c): "count" for c in cls.step_columns}
    out = {}
    for col, rule in rules.items():
        if rule not in TABLE_STEP_RULES:
            raise ValueError(f"{context}: the step column {col!r} of the table {group!r} has "
                             f"the rule {rule!r}; valid: {', '.join(TABLE_STEP_RULES)}")
        out[str(col)] = str(rule)
    return out


# ---------------------------------------------------------------------------
# Accumulation and the int64 bound
# ---------------------------------------------------------------------------

#: Target size threshold for :func:`scatter_add`: targets with at most this
#: many bins accumulate into per-thread partial arrays and reduce while the
#: total across threads stays within :data:`PARTIAL_MAX_TOTAL_BYTES`; larger
#: targets partition bins into disjoint stripes across threads.
SCATTER_PARTIAL_MAX_BINS = 65536
#: Hard byte ceiling across all threads for per-thread int64 partial buffers
#: (shared by :func:`scatter_add`, ``sums`` and ``age_moments``).  Targets
#: whose per-thread partials would exceed this total switch to disjoint bin
#: stripes instead.
PARTIAL_MAX_TOTAL_BYTES = 32 * 2 ** 20
#: Minimum number of indices before :func:`scatter_add` launches parallel work.
_SCATTER_PARALLEL_MIN_N = 2048


def _use_partials(n_bins: int, n_slots: int, n_threads: int,
                  max_per_thread_elems: int = SCATTER_PARTIAL_MAX_BINS) -> bool:
    """Return True when per-thread int64 partials fit within both
    ``max_per_thread_elems`` per thread and :data:`PARTIAL_MAX_TOTAL_BYTES`
    across all threads."""
    elems = int(n_bins) * int(n_slots)
    return (elems > 0
            and elems <= int(max_per_thread_elems)
            and int(n_threads) * elems * 8 <= PARTIAL_MAX_TOTAL_BYTES)


if _HAVE_NUMBA:
    @njit(cache=True, nogil=True)
    def _scatter_add_kernel(flat, idx):  # pragma: no cover - compiled
        n = flat.size
        for k in range(idx.size):
            i = idx[k]
            if i >= n:
                return k
            if i >= 0:
                flat[i] += 1
        return -1

    @njit(cache=True, nogil=True)
    def _scatter_add_weighted_kernel(flat, idx, w):  # pragma: no cover - compiled
        n = flat.size
        for k in range(idx.size):
            i = idx[k]
            if i >= n:
                return k
            if i >= 0:
                flat[i] += w[k]
        return -1

    @njit(parallel=True, cache=True, nogil=True)
    def _scatter_add_partials_kernel(idx, partials, bad_flags):  # pragma: no cover - compiled
        n_items = idx.size
        n_threads = partials.shape[0]
        n_bins = partials.shape[1]
        chunk = (n_items + n_threads - 1) // n_threads
        for t in prange(n_threads):
            lo = t * chunk
            hi = lo + chunk
            if hi > n_items:
                hi = n_items
            bad = -1
            for k in range(lo, hi):
                i = idx[k]
                if i >= n_bins:
                    bad = k
                    break
                if i >= 0:
                    partials[t, i] += 1
            bad_flags[t] = bad

    @njit(parallel=True, cache=True, nogil=True)
    def _scatter_add_weighted_partials_kernel(idx, w, partials, bad_flags):  # pragma: no cover
        n_items = idx.size
        n_threads = partials.shape[0]
        n_bins = partials.shape[1]
        chunk = (n_items + n_threads - 1) // n_threads
        for t in prange(n_threads):
            lo = t * chunk
            hi = lo + chunk
            if hi > n_items:
                hi = n_items
            bad = -1
            for k in range(lo, hi):
                i = idx[k]
                if i >= n_bins:
                    bad = k
                    break
                if i >= 0:
                    partials[t, i] += w[k]
            bad_flags[t] = bad

    @njit(parallel=True, cache=True, nogil=True)
    def _reduce_partials_kernel(flat, partials):  # pragma: no cover - compiled
        n_threads = partials.shape[0]
        n_bins = flat.size
        for b in prange(n_bins):
            acc_val = np.int64(0)
            for t in range(n_threads):
                acc_val += partials[t, b]
            flat[b] += acc_val

    @njit(parallel=True, cache=True, nogil=True)
    def _scatter_count_buckets_kernel(idx, n_bins, n_stripes, counts, bad_flags):  # pragma: no cover
        n_items = idx.size
        n_threads = counts.shape[0]
        chunk = (n_items + n_threads - 1) // n_threads
        for t in prange(n_threads):
            lo = t * chunk
            hi = lo + chunk
            if hi > n_items:
                hi = n_items
            for s in range(n_stripes):
                counts[t, s] = 0
            bad = -1
            for k in range(lo, hi):
                i = idx[k]
                if i >= n_bins:
                    bad = k
                    break
                if i >= 0:
                    s = (i * n_stripes) // n_bins
                    counts[t, s] += 1
            bad_flags[t] = bad

    @njit(parallel=True, cache=True, nogil=True)
    def _scatter_partition_kernel(idx, n_bins, n_stripes, offsets, p_idx):  # pragma: no cover
        n_items = idx.size
        n_threads = offsets.shape[0]
        chunk = (n_items + n_threads - 1) // n_threads
        for t in prange(n_threads):
            lo = t * chunk
            hi = lo + chunk
            if hi > n_items:
                hi = n_items
            for k in range(lo, hi):
                i = idx[k]
                if i >= 0:
                    s = (i * n_stripes) // n_bins
                    pos = offsets[t, s]
                    p_idx[pos] = i
                    offsets[t, s] = pos + 1

    @njit(parallel=True, cache=True, nogil=True)
    def _scatter_partition_weighted_kernel(idx, w, n_bins, n_stripes, offsets,
                                           p_idx, p_w):  # pragma: no cover
        n_items = idx.size
        n_threads = offsets.shape[0]
        chunk = (n_items + n_threads - 1) // n_threads
        for t in prange(n_threads):
            lo = t * chunk
            hi = lo + chunk
            if hi > n_items:
                hi = n_items
            for k in range(lo, hi):
                i = idx[k]
                if i >= 0:
                    s = (i * n_stripes) // n_bins
                    pos = offsets[t, s]
                    p_idx[pos] = i
                    p_w[pos] = w[k]
                    offsets[t, s] = pos + 1

    @njit(parallel=True, cache=True, nogil=True)
    def _scatter_buckets_kernel(flat, p_idx, bucket_bounds):  # pragma: no cover
        n_stripes = bucket_bounds.shape[0] - 1
        for s in prange(n_stripes):
            lo = bucket_bounds[s]
            hi = bucket_bounds[s + 1]
            for j in range(lo, hi):
                flat[p_idx[j]] += 1

    @njit(parallel=True, cache=True, nogil=True)
    def _scatter_buckets_weighted_kernel(flat, p_idx, p_w, bucket_bounds):  # pragma: no cover
        n_stripes = bucket_bounds.shape[0] - 1
        for s in prange(n_stripes):
            lo = bucket_bounds[s]
            hi = bucket_bounds[s + 1]
            for j in range(lo, hi):
                flat[p_idx[j]] += p_w[j]
else:  # pragma: no cover
    def _scatter_add_kernel(flat, idx):
        bad = np.flatnonzero(idx >= flat.size)
        first = int(bad[0]) if bad.size else idx.size
        ok = idx[:first]
        np.add.at(flat, ok[ok >= 0], 1)
        return first if bad.size else -1

    def _scatter_add_weighted_kernel(flat, idx, w):
        bad = np.flatnonzero(idx >= flat.size)
        first = int(bad[0]) if bad.size else idx.size
        ok, wk = idx[:first], w[:first]
        keep = ok >= 0
        np.add.at(flat, ok[keep], wk[keep])
        return first if bad.size else -1


def _stripe_bounds(counts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Where the entries of each stripe stand once partitioned.

    ``counts`` ``(threads, stripes)``: the entries each thread found per
    stripe.  Returns ``bucket_bounds`` ``(stripes + 1,)``, the range of each
    stripe, and ``offsets`` ``(threads, stripes)``, the first place of each
    thread in it."""
    n_threads, n_stripes = counts.shape
    bucket_bounds = np.empty(n_stripes + 1, dtype=np.int64)
    bucket_bounds[0] = 0
    np.cumsum(counts.sum(axis=0), out=bucket_bounds[1:])
    offsets = np.empty((n_threads, n_stripes), dtype=np.int64)
    offsets[0] = bucket_bounds[:-1]
    if n_threads > 1:
        np.cumsum(counts[:-1], axis=0, out=offsets[1:])
        offsets[1:] += bucket_bounds[:-1]
    return bucket_bounds, offsets


def _scatter_add_striped_kernel(
    flat: np.ndarray, idx_1d: np.ndarray, n_threads: int, bad_flags: np.ndarray
) -> bool:
    """Partition indices into ``min(n_threads, n_bins)`` disjoint bin stripes and scatter."""
    n_bins = int(flat.size)
    n_stripes = min(n_threads, n_bins)
    counts = np.empty((n_threads, n_stripes), dtype=np.int64)
    _scatter_count_buckets_kernel(idx_1d, n_bins, n_stripes, counts, bad_flags)
    if np.any(bad_flags >= 0):
        return False
    bucket_bounds, offsets = _stripe_bounds(counts)
    total_valid = int(bucket_bounds[n_stripes])
    if total_valid == 0:
        return True
    p_idx = np.empty(total_valid, dtype=np.int64)
    _scatter_partition_kernel(idx_1d, n_bins, n_stripes, offsets, p_idx)
    _scatter_buckets_kernel(flat, p_idx, bucket_bounds)
    return True


def _scatter_add_weighted_striped_kernel(
    flat: np.ndarray, idx_1d: np.ndarray, w_1d: np.ndarray,
    n_threads: int, bad_flags: np.ndarray,
) -> bool:
    """Partition weighted indices into ``min(n_threads, n_bins)`` disjoint bin stripes and scatter."""
    n_bins = int(flat.size)
    n_stripes = min(n_threads, n_bins)
    counts = np.empty((n_threads, n_stripes), dtype=np.int64)
    _scatter_count_buckets_kernel(idx_1d, n_bins, n_stripes, counts, bad_flags)
    if np.any(bad_flags >= 0):
        return False
    bucket_bounds, offsets = _stripe_bounds(counts)
    total_valid = int(bucket_bounds[n_stripes])
    if total_valid == 0:
        return True
    p_idx = np.empty(total_valid, dtype=np.int64)
    p_w = np.empty(total_valid, dtype=np.int64)
    _scatter_partition_weighted_kernel(idx_1d, w_1d, n_bins, n_stripes, offsets, p_idx, p_w)
    _scatter_buckets_weighted_kernel(flat, p_idx, p_w, bucket_bounds)
    return True


def scatter_add(acc: np.ndarray, flat_index: np.ndarray,
                weights: Optional[np.ndarray] = None) -> None:
    """``acc.reshape(-1)[i] += 1`` (or ``+= w``) for every ``i >= 0`` of
    ``flat_index``, with exact integer parallel accumulation.

    Small targets (``acc.size <= SCATTER_PARTIAL_MAX_BINS`` and total partial
    bytes across threads ``<= PARTIAL_MAX_TOTAL_BYTES``) accumulate into
    per-thread partial arrays and reduce; larger targets partition bins into
    disjoint stripes owned by separate threads.

    Parameters
    ----------
    acc : numpy.ndarray
        C-contiguous int64 accumulator, updated in place.
    flat_index : numpy.ndarray
        int64 flat indices into ``acc``; negative entries are skipped.
    weights : numpy.ndarray, optional
        int64, the shape of ``flat_index``: entry ``k`` adds ``weights[k]``
        instead of 1 (the integer weights ``q_p`` of a weighted item).

    Raises
    ------
    TypeError
        ``acc`` is not a C-contiguous int64 array, ``flat_index`` not int64,
        or ``weights`` not int64.
    ValueError
        ``weights`` of another shape than ``flat_index``.
    IndexError
        An index ``>= acc.size`` (the entries before it are counted).
    """
    if not (isinstance(acc, np.ndarray) and acc.dtype == np.int64 and acc.flags.c_contiguous
            and acc.flags.writeable):
        raise TypeError("scatter_add: acc must be a writeable C-contiguous int64 array")
    idx = np.ascontiguousarray(flat_index)
    if idx.dtype != np.int64:
        raise TypeError(f"scatter_add: flat_index must be int64, got {idx.dtype}")
    flat = acc.reshape(-1)
    idx_1d = idx.reshape(-1)
    w_1d: Optional[np.ndarray] = None
    if weights is not None:
        w = np.ascontiguousarray(weights)
        if w.dtype != np.int64:
            raise TypeError(f"scatter_add: weights must be int64, got {w.dtype}")
        if w.shape != idx.shape:
            raise ValueError(f"scatter_add: weights of the shape {w.shape} for flat indices "
                             f"of the shape {idx.shape}; valid: one weight per index")
        w_1d = w.reshape(-1)

    n_bins = int(flat.size)
    n_items = int(idx_1d.size)
    if n_items == 0:
        return

    n_threads = int(get_num_threads()) if _HAVE_NUMBA else 1
    if _HAVE_NUMBA and n_threads > 1 and n_bins > 0 and n_items >= _SCATTER_PARALLEL_MIN_N:
        bad_flags = np.empty(n_threads, dtype=np.int64)
        if _use_partials(n_bins, 1, n_threads):
            partials = np.zeros((n_threads, n_bins), dtype=np.int64)
            if w_1d is None:
                _scatter_add_partials_kernel(idx_1d, partials, bad_flags)
            else:
                _scatter_add_weighted_partials_kernel(idx_1d, w_1d, partials, bad_flags)
            if not np.any(bad_flags >= 0):
                _reduce_partials_kernel(flat, partials)
                return
        else:
            ok = (_scatter_add_striped_kernel(flat, idx_1d, n_threads, bad_flags)
                  if w_1d is None else
                  _scatter_add_weighted_striped_kernel(flat, idx_1d, w_1d, n_threads, bad_flags))
            if ok:
                return

    if w_1d is None:
        bad = int(_scatter_add_kernel(flat, idx_1d))
    else:
        bad = int(_scatter_add_weighted_kernel(flat, idx_1d, w_1d))
    if bad >= 0:
        raise IndexError(f"scatter_add: index {int(idx_1d[bad])} at position {bad} "
                         f"is out of range for an accumulator of {acc.size} entries")


#: The axes that bound the steps per bin and the scope, the last choices of
#: every refusal of an accumulator with a step bound or quantities.
_AXIS_ADVICE = ("an axis that bounds the steps per bin (window, age, every_steps), or a "
                "smaller statistics.headroom scope")


def _first_true(pred, lo: int, hi: int) -> int:
    """The smallest ``k`` in ``[lo, hi]`` with ``pred(k)``, for a ``pred`` that
    is false and then true; ``pred(hi)`` must be true."""
    while lo < hi:
        mid = (lo + hi) // 2
        if pred(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo


def _quantum_advice(acc: Accumulator, factor: int,
                    quantities: Optional[Mapping[str, Quantity]]) -> Optional[str]:
    """``statistics.quantities.<key>.quantum >= <value>``: the smallest quantum
    ``quantum x k`` (``k`` an integer) of the first quantity of ``acc`` other
    than ``age`` with which ``factor x max_term < 2**63``, or None.

    ``<key>`` is the key that sets the quantity's quantum
    (:func:`~kelp.statistics.quantities.quantum_parent`): its own name, ``u``
    for ``u_eddy`` and ``v`` for ``v_eddy`` (their quantum is that of the
    component), ``<p>`` for ``change_<p>`` and ``<n>`` for ``delta_<n>``.  Every quantity of
    ``acc`` whose quantum is set by ``<key>`` enters with its new bound
    ``rint(max / (quantum x k))``; the rest of ``max_term`` (the other
    quantities, a weight term) stays.  The quantum keeps the bound of every
    quantity of ``quantities`` that ``<key>`` sets at 1 or more (``u`` and
    ``u_eddy`` alike), so the run accepts it.  None when ``quantities``
    lacks a needed quantity, when ``max_term`` is not a multiple of the
    bounds of those quantities, or when no such quantum passes.
    """
    names = [n for n in acc.quantities if n != "age"]
    if not quantities or not names:
        return None
    key = quantum_parent(names[0])
    follow = [n for n in acc.quantities if quantum_parent(n) == key]
    if key not in quantities or any(n not in quantities for n in follow):
        return None
    q0 = float(quantities[key].quantum)
    old = math.prod(int(quantities[n].i_max) for n in follow)
    if old < 1 or acc.max_term % old:
        return None
    rest = acc.max_term // old

    def bounds(k: int) -> List[int]:
        qk = q0 * k
        return [int(np.rint(float(quantities[n].max) / qk)) for n in follow]

    def passes(k: int) -> bool:
        return factor * rest * math.prod(bounds(k)) < INT64_BOUND

    # every quantity whose quantum <key> sets, also one that acc does not use
    governed = [n for n in quantities if quantum_parent(n) == key]

    def least(k: int) -> int:
        qk = q0 * k
        return min(int(np.rint(float(quantities[n].max) / qk)) for n in governed)

    # the largest k at which every bound stays >= 1 (a bound of 0 is refused)
    hi = 1
    while least(hi * 2) >= 1:
        hi *= 2
    hi = _first_true(lambda k: least(k + 1) < 1, hi, 2 * hi)
    if not passes(hi):
        return None
    k = _first_true(passes, 1, hi)
    return f"statistics.quantities.{key}.quantum >= {q0 * k!r}"


def _weight_factor(acc: Accumulator, quantities: Optional[Mapping[str, Quantity]]) -> int:
    """The part of ``acc.max_term`` that the quantities of ``acc`` do not
    explain (a weight term): ``max_term`` without quantities, else
    ``max_term`` over the product of their bounds; 1 when that is unknown
    (a quantity missing from ``quantities``, or not a divisor)."""
    if not acc.quantities:
        return int(acc.max_term)
    if not quantities or any(n not in quantities for n in acc.quantities):
        return 1
    bounds = math.prod(int(quantities[n].i_max) for n in acc.quantities)
    if bounds < 1 or int(acc.max_term) % bounds:
        return 1
    return int(acc.max_term) // bounds


def check_headroom(accumulators: Sequence[Tuple[str, Accumulator]], *, run_particles: int,
                   run_steps: int, scope_particles: int, scope_steps: int,
                   quantities: Optional[Mapping[str, Quantity]] = None) -> None:
    """Refuse a run whose integer accumulators could overflow int64.

    The scope is ``(scope_particles, scope_steps)``: the particles and steps
    every store that may be merged with this one covers together.  The run
    must fit the scope on each axis, and every accumulator must stay below
    ``2**63`` over the whole scope:
    ``scope_particles * steps * multiplicity * max_term < 2**63`` (Python
    integers), where ``steps`` is ``scope_steps``, or the smaller of the
    accumulator's ``step_bound`` and ``scope_steps``.

    Parameters
    ----------
    accumulators : sequence of (item name, Accumulator)
    run_particles, run_steps : int
        This run's particles and planned steps.
    scope_particles, scope_steps : int
        The declared scope (``statistics.headroom``) or the default one.
    quantities : mapping, optional
        Name -> :class:`~kelp.statistics.quantities.Quantity` of the run:
        the refusal of an accumulator with quantities names a quantum that
        passes.

    Raises
    ------
    ValueError
        The run exceeds the scope on an axis (the message names
        ``statistics.headroom.particles`` or ``.steps`` and both numbers),
        or an accumulator could reach ``2**63`` (the message names the item,
        the accumulator and the factors).  For an accumulator without a step
        bound and without quantities the choices are a smaller scope and,
        when its max term is > 1, a larger weights quantum; for the others,
        in this order: a quantum of its first quantity other than ``age``
        with which it passes (``statistics.quantities.<key>.quantum >=
        <value>``, the key ``u`` / ``v`` for an eddy velocity), an axis that
        bounds the steps per bin, a smaller scope, and a larger weights
        quantum when a weight term (a factor of the max term beyond the
        bounds of its quantities) is > 1.
    """
    rp, rs = int(run_particles), int(run_steps)
    sp, ss = int(scope_particles), int(scope_steps)
    if rp > sp:
        raise ValueError(
            f"statistics.headroom.particles: the run has {rp} particles, more than the "
            f"scope of {sp} particles; valid: headroom.particles >= {rp}")
    if rs > ss:
        raise ValueError(
            f"statistics.headroom.steps: the run plans {rs} steps, more than the scope of "
            f"{ss} steps; valid: headroom.steps >= {rs}")
    for item, acc in accumulators:
        if acc.step_bound is None and not acc.quantities:
            worst = sp * ss * int(acc.multiplicity) * int(acc.max_term)
            if worst >= INT64_BOUND:
                raise ValueError(
                    f"statistics item {item!r}: the accumulator {acc.name!r} could reach "
                    f"{sp} particles x {ss} steps x {acc.multiplicity} (multiplicity) x "
                    f"{acc.max_term} (max term) = {worst} >= 2**63, the int64 limit; valid: a "
                    "smaller statistics.headroom scope (particles x steps)"
                    + (", or a larger statistics.weights.quantum" if int(acc.max_term) > 1
                       else ""))
            continue
        steps = ss if acc.step_bound is None else min(int(acc.step_bound), ss)
        factor = sp * steps * int(acc.multiplicity)
        worst = factor * int(acc.max_term)
        if worst >= INT64_BOUND:
            steps_text = (f"{steps} steps" if acc.step_bound is None else
                          f"{steps} steps (step bound {acc.step_bound}, scope {ss} steps)")
            advice = _quantum_advice(acc, factor, quantities)
            choices = (advice + ", " if advice else "") + _AXIS_ADVICE
            if _weight_factor(acc, quantities) > 1:
                choices += ", or a larger statistics.weights.quantum"
            raise ValueError(
                f"statistics item {item!r}: the accumulator {acc.name!r} could reach "
                f"{sp} particles x {steps_text} x {acc.multiplicity} (multiplicity) x "
                f"{acc.max_term} (max term) = {worst} >= 2**63, the int64 limit; valid: "
                + choices)
