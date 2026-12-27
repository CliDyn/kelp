"""What a physics module states before a run: the outcomes at the sea surface
and the bed, and what it needs once the mesh, the data and the seeds are known.

A module returns a :class:`Boundaries` from its optional ``boundaries()``
method: for each of the two boundaries an :class:`Outcome`, the status a
particle takes when the module's motion carries it there.  Both default to
:attr:`Outcome.CLAMP_ALIVE`, the behaviour of a run without modules.

Its optional ``preflight(context)`` method reads a :class:`PreflightContext`
(the facts of the run, the mesh's vertical axis and bed, the time axis, the
seeds) and returns a :class:`Preflight`: the module's own number of
sub-steps of the vertical column step, its :class:`SubstepGuard` and
:class:`OuterGuard` bounds, and the run constants its kernels read as
``const.<name>`` (``const_int.<name>``: as an integer).  Its optional
``attributes(preflight, run)`` method gets
its own :class:`Preflight` and the run's resolved :class:`RunSubsteps`.

This module imports only the standard library and NumPy.
"""
from __future__ import annotations

import enum
import numbers
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Callable, FrozenSet, Mapping, Optional, Tuple, Union

import numpy as np

__all__ = ["Boundaries", "OuterGuard", "Outcome", "Preflight", "PreflightContext", "RunSubsteps",
           "StreamFieldInfo", "SubstepGuard"]

#: the actions of a sub-step guard
SUBSTEP_ACTIONS = ("set", "warn")


def _bounds(where: str, value) -> Optional[np.ndarray]:
    """``value`` as a read-only one-dimensional float64 copy (None stays None)."""
    if value is None:
        return None
    array = np.array(value, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{where}: particle_bounds of shape {array.shape}; valid: one bound per "
                         "particle (a one-dimensional array), or None")
    array.flags.writeable = False
    return array


class Outcome(enum.IntEnum):
    """What the core does with a particle that reaches the sea surface or the bed by a module's motion.

    * ``CLAMP_ALIVE`` (0) — the particle is held at the boundary and stays ``ALIVE``.
    * ``TO_SURFACED`` (1) — at the surface: the particle becomes ``SURFACED``.
    * ``TO_SETTLED`` (2) — at the bed: the particle becomes ``SETTLED``.
    * ``TO_RETIRED`` (3) — at either boundary: the particle becomes ``RETIRED``.
    """
    CLAMP_ALIVE = 0
    TO_SURFACED = 1
    TO_SETTLED = 2
    TO_RETIRED = 3


@dataclass(frozen=True)
class Boundaries:
    """A module's outcome at the sea surface and at the bed (both CLAMP_ALIVE by default)."""
    surface: Outcome = Outcome.CLAMP_ALIVE
    bottom: Outcome = Outcome.CLAMP_ALIVE


@dataclass(frozen=True)
class RunSubsteps:
    """The run's resolved sub-steps of the vertical column step.

    Attributes
    ----------
    n_sub : int
        The run's number of sub-steps, after every module's guards.
    dt_sub : float
        The nominal sub-step length ``|dt| / n_sub``, s.
    """
    n_sub: int
    dt_sub: float


@dataclass(frozen=True)
class SubstepGuard:
    """A bound on the sub-step length of the vertical column step.

    Attributes
    ----------
    name : str
        What the bound guards (e.g. ``"layer_crossing"``).
    dt_sub_max : float
        The largest sub-step length, s.
    action : str
        ``"set"``: the run takes at least ``ceil(|dt| / dt_sub_max)``
        sub-steps; ``"warn"``: a warning when the sub-step is longer.
        Anything else is refused (``ValueError``).
    detail : str
        The numbers behind the bound, printed with the warning.
    particle_bounds : ndarray or None
        Optional: each particle's own bound, s (``inf`` where the particle
        sets none), when the bound is the smallest of them.  With it, the
        warning also gives the number and the share of the particles whose
        own bound the run's sub-step exceeds.  Stored as a read-only float64
        copy; not compared.
    """
    name: str
    dt_sub_max: float
    action: str
    detail: str = ""
    particle_bounds: Optional[np.ndarray] = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        if self.action not in SUBSTEP_ACTIONS:
            raise ValueError(f"SubstepGuard {self.name!r}: action {self.action!r}; valid: "
                             f"{', '.join(SUBSTEP_ACTIONS)}")
        object.__setattr__(self, "particle_bounds",
                           _bounds(f"SubstepGuard {self.name!r}", self.particle_bounds))


#: why a guard bounds the layers a particle crosses in one outer step; the end of its ``detail``
START_DEPTH_TEXT = ("the depth stays right in a longer step, but the current of the whole step is "
                    "taken near the depth where it starts, so a particle that crosses several "
                    "layers misses the change of the current over them")

#: the same where the vertical speed follows from the water sampled at the start of the step
START_SAMPLE_TEXT = ("the current and the water of the whole step are taken near the depth where "
                     "it starts, so a particle that crosses several layers misses their change "
                     "over them, in its way and in its vertical speed")


@dataclass(frozen=True)
class OuterGuard:
    """A bound on the outer time step: a warning when ``|dt| > dt_max`` (s).

    ``detail`` and the optional ``particle_bounds`` as for
    :class:`SubstepGuard`, with the run's outer step in place of the
    sub-step.
    """
    name: str
    dt_max: float
    detail: str = ""
    particle_bounds: Optional[np.ndarray] = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "particle_bounds",
                           _bounds(f"OuterGuard {self.name!r}", self.particle_bounds))


def _count(value) -> int:
    """``value`` as an int when it is an integer >= 1 (NumPy's included, a bool refused)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral):
        raise TypeError(f"Preflight.n_sub: {value!r} is a {type(value).__name__}; valid: an "
                        "integer >= 1")
    if value < 1:
        raise ValueError(f"Preflight.n_sub: {value!r}; valid: an integer >= 1")
    return int(value)


def _items(name: str, value, kind: type) -> tuple:
    items = tuple(value)
    for item in items:
        if not isinstance(item, kind):
            raise TypeError(f"Preflight.{name}: {item!r} is a {type(item).__name__}; valid: "
                            f"{kind.__name__} items")
    return items


@dataclass(frozen=True)
class Preflight:
    """What a module needs in a run, from its ``preflight(context)``.

    Attributes
    ----------
    n_sub : int
        The module's own number of sub-steps of the vertical column step
        (an integer >= 1, NumPy's included, stored as an ``int``; a ``bool``
        is refused).  The run takes the largest of every module's and every
        guard's.
    substep_guards : tuple of SubstepGuard
    outer_guards : tuple of OuterGuard
    constants : mapping of str to float
        The run constants the module's kernels read as ``const.<name>``;
        stored as a read-only copy.
    notes : tuple of str
        Lines the module prints in the run summary and ``kelp info``, each as
        ``  modules.<name>:  <note>`` after the module's guard lines.
    metadata : mapping of str to str, int or float
        Facts of the preflight the module reads back in its
        ``attributes(preflight, run)`` (a read-only copy; never a kernel
        constant, never in a run record).
    """
    n_sub: int = 1
    substep_guards: Tuple[SubstepGuard, ...] = ()
    outer_guards: Tuple[OuterGuard, ...] = ()
    constants: Mapping[str, float] = field(default_factory=dict)
    notes: Tuple[str, ...] = ()
    metadata: Mapping[str, Union[str, int, float]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "n_sub", _count(self.n_sub))
        object.__setattr__(self, "substep_guards",
                           _items("substep_guards", self.substep_guards, SubstepGuard))
        object.__setattr__(self, "outer_guards", _items("outer_guards", self.outer_guards, OuterGuard))
        if not isinstance(self.constants, Mapping):
            raise TypeError(f"Preflight.constants: {type(self.constants).__name__}; valid: a "
                            "mapping of name to number")
        object.__setattr__(self, "constants", MappingProxyType(dict(self.constants)))
        notes = self.notes
        if isinstance(notes, str) or not all(isinstance(n, str) for n in tuple(notes)):
            raise TypeError(f"Preflight.notes: {notes!r}; valid: a tuple of str")
        object.__setattr__(self, "notes", tuple(notes))
        if not isinstance(self.metadata, Mapping):
            raise TypeError(f"Preflight.metadata: {type(self.metadata).__name__}; valid: a "
                            "mapping of name to str, int or float")
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))


@dataclass(frozen=True)
class StreamFieldInfo:
    """One role of an auxiliary stream a module reads, as resolved before the
    modules' preflight (``PreflightContext.stream_fields``).

    Attributes
    ----------
    stream : str
        The stream (``data.aux_streams.<stream>``).
    role : str
        The role in that stream.
    source_names : tuple of str
        The file variables of the role, list members in order (summed at load).
    units : str or None
        The units in effect: the role's ``units:`` entry, else the variables'
        common ``units`` attribute; None when neither exists.
    has_depth : bool
        The source variable has a vertical dimension.
    ice_units : str or None
        The concentration role of a ``masked_uv`` requirement: ``"fraction"`` or
        ``"percent"``, decided from the values; None for every other role.
    """
    stream: str
    role: str
    source_names: Tuple[str, ...]
    units: Optional[str]
    has_depth: bool
    ice_units: Optional[str] = None


def _read_only(array):
    if array is None:
        return None
    view = np.asarray(array).view()
    view.flags.writeable = False
    return view


def _unbound_field_units(stream: str, role: str) -> Optional[str]:
    raise ValueError("field_units: no module bound")


def _unbound_field_has_depth(stream: str, role: str) -> bool:
    raise ValueError("field_has_depth: no module bound")


def _unbound_mesh_share() -> float:
    raise ValueError("mesh_share: the context was built without a mesh")


def _no_seed_weights() -> Optional[np.ndarray]:
    """The weight column of a context built without one."""
    return None


@dataclass(frozen=True, eq=False)
class PreflightContext:
    """The facts of a run a module's ``preflight(context)`` reads (read-only).

    Attributes
    ----------
    mesh_type : str
        ``mesh.type``.
    backend, vertical, integrator : str
        As in the engine's run facts (``vertical``: ``"2d"``, ``"z_level"``,
        ``"sigma"`` or ``"terrain"``).
    z_levels : ndarray or None
        The interface depths on z-level and HEALPix meshes; None on sigma
        meshes and where the layers follow the bottom.
    sigma : ndarray or None
        The sigma interfaces the run reads, 1 at the surface and 0 at the bed (above 0 at the
        last one where ``mode.max_levels`` cuts the lowest layers off); None on other meshes.
        Where the levels differ from node to node equal layers, to be read for their number and the
        ends only: :meth:`dz_min` and ``bed_layer`` know the true ones.
    w_interp : str
        ``numerics.w_interp``: on a sigma mesh also the way the depth of the water at a particle is
        taken from the nodes.
    depth : ndarray
        The bed depth per node; with velocities on the cell sides, where the mesh has levels,
        the floors of the wet cells.
    Dmin, z0b_min : float
        The run's minimum water depth and minimum bed roughness length, m.
    dt, time_dir : float
        The outer step, s, and the direction.
    time_units : str
    calendar : str or None
        None when the time axis has no calendar epoch.
    t_first, t_last : float
        The span of the run clock, s.
    az_enabled : bool
        The vertical diffusion kick runs in this run.
    az_const : float
    var_az : str or None
    n_particles, particle_offset : int
        ``n_particles`` is 0 without a seed file.
    release_step : ndarray
        The release step of each particle (int64; a consumer applies
        ``max(r, 0)``).
    modules : mapping
        Every module's canonical config.
    diffusion_seed : int
        ``numerics.diffusion.seed``: the seed of a module without its own.
    stream_fields : mapping
        ``{(stream, role): StreamFieldInfo}`` of every auxiliary stream role
        the run's modules read (empty without ``data.aux_streams``).
    ts_convention : str
        ``data.ts_convention``: ``"eos80"`` (the default: the run's
        temperature and salinity are potential temperature and practical
        salinity) or ``"teos10"`` (Conservative Temperature and Absolute
        Salinity).  A module whose result depends on it says so with
        ``reads_ts_convention()``.
    release_z : ndarray
        The release depth of each particle, m (float64): column 3 of the seed
        file (0 without one), in 2-D runs too, repeated as the release repeats
        the seeds; the same on a resumed leg.  Empty without a seed file.
    statuses : frozenset of str
        The names (:class:`kelp.core.particles.ParticleStatus`) of the statuses the
        run declares: ``SURFACED``, ``SETTLED`` and ``RETIRED`` only where a module
        of the run gives them.
    resuspension : str
        ``numerics.beaching.resuspension``; ``"never"`` without beaching.
    mesh_cut : str or None
        What cut the mesh out of a larger one, as the reader saw it (a
        regional extract, ``mesh.crop_bbox``); None where the reader saw no cut.
    beaching_enabled : bool
        ``numerics.beaching.enabled``.
    z_levels_full : ndarray or None
        The interface depths before ``mode.max_levels`` cut them
        (``z_levels`` itself in a run that cuts nothing); None where ``z_levels`` is.
    bed_stepped : bool
        The bed depths are interface depths of the level table (the deepest
        level with data), because the mesh source holds no depth variable.
    open_edges_known : bool
        The mesh tells its open edges from its coast (velocities on the cell sides).
    maps : mapping of str to str
        ``"<file name>, <variable>"`` of every map of ``data.maps`` (empty without).
    under_ice : bool
        Particles of the run may be below the base of an ice shelf: the column there begins at that
        base, and no wind, waves or light come to it.
    depth_is_water : bool
        The depths of the run are metres of water.  False where a partial bottom cell is counted on
        the full thickness of its layer (``cell_metres = "porous"``): there ``depth``, ``z_bot`` and
        the ``z`` of a particle in that cell are deeper than the water.
    bed_layer : ndarray or None
        The thickness of the lowest layer at rest, m, of the cells of ``depth``, with velocities on
        the cell sides and levels; of the wet nodes on a sigma mesh whose levels differ from node to
        node; None on other meshes.

    :meth:`statistics_weights` gives the settings of ``statistics.weights``.
    Seven methods call what the engine supplied: :meth:`seed_column`
    (column ``k`` of the seed file, tiled to the particles), :meth:`seed_weights`
    (its weight column, or None), :meth:`first_record`
    (the payload of the run's global step 0, read on the first call),
    :meth:`dz_min` (the smallest full layer thickness in a depth range),
    :meth:`field_units` (the units of a field the module requests),
    :meth:`field_has_depth` (whether that field is sampled at the particle's
    depth) and :meth:`mesh_share` (the share of the sphere the mesh covers).
    """
    mesh_type: str
    backend: str
    vertical: str
    z_levels: Optional[np.ndarray]
    depth: np.ndarray
    Dmin: float
    z0b_min: float
    dt: float
    time_dir: float
    integrator: str
    time_units: str
    calendar: Optional[str]
    t_first: float
    t_last: float
    az_enabled: bool
    az_const: float
    var_az: Optional[str]
    n_particles: int
    particle_offset: int
    release_step: np.ndarray
    modules: Mapping[str, Mapping[str, Any]]
    diffusion_seed: int
    _seed_column: Callable[[int], np.ndarray] = field(repr=False)
    _first_record: Callable[[], Any] = field(repr=False)
    _dz_min: Callable[[float, float], float] = field(repr=False)
    stream_fields: Mapping[Tuple[str, str], StreamFieldInfo] = field(
        default_factory=lambda: MappingProxyType({}))
    _seed_weights: Callable[[], Optional[np.ndarray]] = field(default=_no_seed_weights,
                                                              repr=False)
    _field_units: Callable[[str, str], Optional[str]] = field(default=_unbound_field_units,
                                                              repr=False)
    _primary_units: Mapping[str, Optional[str]] = field(
        default_factory=lambda: MappingProxyType({}), repr=False)
    ts_convention: str = "eos80"
    release_z: np.ndarray = field(default_factory=lambda: np.zeros(0))
    _statistics_weights: Optional[Mapping[str, Any]] = field(default=None, repr=False)
    _field_has_depth: Callable[[str, str], bool] = field(default=_unbound_field_has_depth,
                                                         repr=False)
    _primary_depths: Mapping[str, bool] = field(default_factory=dict, repr=False)
    statuses: FrozenSet[str] = frozenset()
    resuspension: str = "never"
    mesh_cut: Optional[str] = None
    beaching_enabled: bool = False
    z_levels_full: Optional[np.ndarray] = None
    bed_stepped: bool = False
    open_edges_known: bool = False
    _mesh_share: Callable[[], float] = field(default=_unbound_mesh_share, repr=False)
    maps: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    _least_stretch: Optional[float] = field(default=None, repr=False)
    sigma: Optional[np.ndarray] = None
    w_interp: str = "leastsq"
    under_ice: bool = False
    depth_is_water: bool = True
    bed_layer: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        for name in ("z_levels", "depth", "release_step", "release_z", "z_levels_full",
                     "sigma", "bed_layer"):
            object.__setattr__(self, name, _read_only(getattr(self, name)))
        object.__setattr__(self, "modules", MappingProxyType(dict(self.modules)))
        object.__setattr__(self, "stream_fields", MappingProxyType(dict(self.stream_fields)))
        object.__setattr__(self, "_primary_units", MappingProxyType(dict(self._primary_units)))

    @property
    def z_top(self) -> float:
        """The depth of the sea surface, m: the first of ``z_levels``, 0 without them."""
        return 0.0 if self.z_levels is None else float(self.z_levels[0])

    def stream_field(self, stream: str, role: str) -> Optional[StreamFieldInfo]:
        """The role ``role`` of the stream ``stream`` as resolved for this run,
        or None when the run reads no such role."""
        return self.stream_fields.get((stream, role))

    def statistics_weights(self) -> Optional[Mapping[str, Any]]:
        """The settings of ``statistics.weights``, read-only: ``property``, ``quantum``,
        ``max`` and ``units`` (None where not set); None in a run without weights."""
        return self._statistics_weights

    def seed_column(self, k: int) -> np.ndarray:
        """Column ``k`` (1-based) of the seed file, one value per particle."""
        return self._seed_column(k)

    def seed_weights(self) -> Optional[np.ndarray]:
        """The weight column (the fifth) of the seed file, one value per particle
        (read-only), read on the first call: what a property with
        ``initial_from="seed_weight"`` starts from in a fresh run.  None without
        a seed file or without the column; a file with the column on some rows
        only is refused."""
        return self._seed_weights()

    def first_record(self) -> Any:
        """The payload of the record the run's global step 0 starts in."""
        return self._first_record()

    def dz_min(self, z_lo: float, z_hi: float) -> float:
        """The smallest full layer thickness between the depths ``z_lo`` and ``z_hi``, m; where the
        layers move, that of the thinnest columns in the records that were looked at."""
        return self._dz_min(z_lo, z_hi)

    def field_units(self, stream: str, role: str) -> Optional[str]:
        """The units text of the field ``role`` the module requests on ``stream``, or None
        without one: for ``"primary"`` the ``units`` attribute of the requirement's
        ``source_var`` in the run's dataset, for an auxiliary stream the units in effect
        (``StreamFieldInfo.units``).  ValueError for a field the module does not request."""
        return self._field_units(stream, role)

    def field_has_depth(self, stream: str, role: str) -> bool:
        """Whether the field ``role`` the module requests on ``stream`` has a vertical
        dimension and is sampled at the particle's depth: for ``"primary"`` the dimensions of
        the requirement's ``source_var`` in the run's dataset, for an auxiliary stream
        ``StreamFieldInfo.has_depth`` of a role not read with ``level: top``.  ValueError for
        a field the module does not request."""
        return self._field_has_depth(stream, role)

    @property
    def layers_move(self) -> bool:
        """Whether the layers of the mesh move with the sea surface in this run."""
        return self._least_stretch is not None

    def mesh_share(self) -> float:
        """The area of the mesh elements over the area of the sphere (the world ocean covers
        about 0.71), computed on the first call and kept."""
        return self._mesh_share()
