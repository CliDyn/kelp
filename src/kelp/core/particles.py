"""Particle state container and status management.

Pure NumPy, no JAX dependency.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Mapping, Optional, Tuple

import numpy as np

from .properties import Extras


# ---------------------------------------------------------------------------
# Status codes
# ---------------------------------------------------------------------------

class ParticleStatus(IntEnum):
    """Coarse particle status codes.

    Eight codes: 1-5 are the core statuses (``BEACHED`` is reversible via
    resuspension; ``NOT_RELEASED`` flips to ``ALIVE`` at release; ``EXPIRED``
    is irreversible and only occurs when ``time.max_age_days`` is set), and
    6-8 are module statuses.  When a particle dies in the integrator, its
    ``status`` is set to ``OUTSIDE``; for finer-grained reasons
    (interpolation failure vs. domain exit vs. surface/bottom hit) see
    ``StatusReason`` (also named ``FailureReason``) and the optional
    ``ParticleState.failure_reason`` array.

    ``SURFACED`` (6), ``SETTLED`` (7) and ``RETIRED`` (8) are declared (in
    the status flags of the trajectory store) only when the run's physics
    modules state a boundary outcome or a status proposal that produces them;
    they are emitted by the absorbing boundary outcomes of the vertical
    column step and by ``post_step`` status proposals (``SURFACED`` may also
    return to ``ALIVE`` via a ``post_step`` proposal such as buoyancy
    re-entrainment), and the count helpers mention them only when they occur.
    """
    ALIVE = 1         # actively being tracked
    BEACHED = 2       # stuck on coast / shallow water
    OUTSIDE = 3       # left the domain
    NOT_RELEASED = 4  # delayed release: frozen until its release step (TODO 2.5)
    EXPIRED = 5       # reached maximum age (time.max_age_days); irreversible
    SURFACED = 6      # module status: at sea surface, drifts horizontally
    SETTLED = 7       # module status: immobile on seafloor
    RETIRED = 8       # module status: terminal at boundary


class StatusReason(IntEnum):
    """Per-particle reason of a status (TODO 2.6), also named ``FailureReason``.

    Set by the integrator alongside ``ParticleStatus.OUTSIDE`` to
    explain *why* a particle died, and by physics modules (absorbing
    column-step boundary outcomes and ``post_step`` status proposals).
    All values fit in ``int8``.

    Sticky semantics in the integrators: once a particle's reason is set on
    ``OUTSIDE``, the integrator leaves it alone on subsequent steps.  The
    beaching hook clears it to ``NONE`` on ``on_failure`` remap, when a
    ``SURFACED`` particle beaches, and on resuspension; ``expire_aged``
    clears it when a ``SURFACED`` particle expires; and
    ``kelp.engine.status.resolve`` replaces it on any winning status change
    (or raises it via ``max`` on a same-status winning proposal).

    * ``NONE`` (0) — particle has no active failure or boundary reason, or
      reasons are not tracked.  Default for ALIVE particles.
    * ``INTERPOLATION_FAILED`` (1) — velocity LSQ stencil was singular
      or under-determined at the particle position.  Particle reverted
      to its pre-step location and marked OUTSIDE.
    * ``OUT_OF_BOUNDS`` (2) — post-displacement position failed the
      containing-element check.  Particle reverted and marked OUTSIDE.
    * ``SURFACE_HIT`` (3), ``BOTTOM_HIT`` (4) — emitted by absorbing
      sea-surface and bed boundary outcomes of the vertical column step
      (e.g. ``to_surfaced``, ``to_settled``, ``to_retired``).  Passive 3D
      vertical clamps (``clamp_alive``) do not set them.
    * ``ICE_ABSENT`` (5), ``MELTED`` (6), ``MORTALITY`` (7),
      ``TRAPPED`` (8), ``LANDFAST`` (9), ``GROUNDED`` (10) — set only by
      the ``post_step`` status proposals of physics modules: a run declares
      one exactly when a module of the run proposes it, and the count
      helpers mention them only when they occur.
    * ``FROZEN_IN`` (11) — a particle frozen into the sea ice (``SURFACED``
      with this reason): set by a module's proposal or initial state, and
      declared, like 5-10, only by a run whose modules give it.
    * ``ICEBERG`` (12) — a drifting iceberg (``SURFACED`` with this reason),
      set and declared like 11.  It never beaches; a step that fails at a
      coast leaves it where it was (``kelp.engine.coast.hold_at_coast``).

    A ``post_step`` status proposal may carry any of the codes 0-12.

    ``FailureReason`` is the same class under its earlier name, so
    ``FailureReason.OUT_OF_BOUNDS is StatusReason.OUT_OF_BOUNDS``.

    Backward-compatibility: ``ParticleState.failure_reason`` is
    optional (``None`` = not tracked).  Existing code that ignores it
    keeps working unchanged.

    Coverage: ALL integrator paths populate the field since
    2026-08-16 — the unfused / Python-side paths via
    ``_update_failure_reason`` and every fused Numba kernel (2D
    Euler/RK2/RK4 incl. the tinterp and PCHIP twins, and 3D Euler)
    via a parallel int8 ``fr_out`` output merged sticky by
    ``_merge_fused_failure``.  Opt-in as always: ``None`` stays
    ``None`` on every path.
    """
    NONE = 0
    INTERPOLATION_FAILED = 1
    OUT_OF_BOUNDS = 2
    SURFACE_HIT = 3   # absorbing sea-surface outcome / post_step proposal
    BOTTOM_HIT = 4    # absorbing bed outcome / post_step proposal
    ICE_ABSENT = 5    # set only by module proposals
    MELTED = 6        # set only by module proposals
    MORTALITY = 7     # set only by module proposals
    TRAPPED = 8       # set only by module proposals
    LANDFAST = 9      # set only by module proposals
    GROUNDED = 10     # set only by module proposals
    FROZEN_IN = 11    # set only by module proposals and initial states
    ICEBERG = 12      # set only by module proposals and initial states


#: The earlier name of :class:`StatusReason`: the same class.
FailureReason = StatusReason


def status_to_string(code: int) -> str:
    """Convert a status code to a human-readable string."""
    _map = {
        ParticleStatus.ALIVE: "alive",
        ParticleStatus.BEACHED: "beached",
        ParticleStatus.OUTSIDE: "outside",
        ParticleStatus.NOT_RELEASED: "not_released",
        ParticleStatus.EXPIRED: "expired",
        ParticleStatus.SURFACED: "surfaced",
        ParticleStatus.SETTLED: "settled",
        ParticleStatus.RETIRED: "retired",
    }
    return _map.get(code, f"unknown({code})")


def failure_reason_to_string(code: int) -> str:
    """Convert a ``StatusReason`` (``FailureReason``) code to a human-readable string."""
    _map = {
        StatusReason.NONE: "none",
        StatusReason.INTERPOLATION_FAILED: "interpolation_failed",
        StatusReason.OUT_OF_BOUNDS: "out_of_bounds",
        StatusReason.SURFACE_HIT: "surface_hit",
        StatusReason.BOTTOM_HIT: "bottom_hit",
        StatusReason.ICE_ABSENT: "ice_absent",
        StatusReason.MELTED: "melted",
        StatusReason.MORTALITY: "mortality",
        StatusReason.TRAPPED: "trapped",
        StatusReason.LANDFAST: "landfast",
        StatusReason.GROUNDED: "grounded",
        StatusReason.FROZEN_IN: "frozen_in",
        StatusReason.ICEBERG: "iceberg",
    }
    return _map.get(code, f"unknown({code})")


#: Sets of status codes (int): which particles a part of the step treats.
#: Mobile: drift with the flow (u, v of the record kept).
MOBILE_STATUSES: Tuple[int, ...] = (int(ParticleStatus.ALIVE), int(ParticleStatus.SURFACED))
#: Column: move in the vertical (w of the record kept).
COLUMN_STATUSES: Tuple[int, ...] = (int(ParticleStatus.ALIVE),)
#: Coastal: may beach (the same codes as mobile, a set of its own).
COASTAL_STATUSES: Tuple[int, ...] = (int(ParticleStatus.ALIVE), int(ParticleStatus.SURFACED))
#: Immobile: stay where they are, may become mobile again.
IMMOBILE_STATUSES: Tuple[int, ...] = (int(ParticleStatus.BEACHED), int(ParticleStatus.SETTLED))
#: Terminal: never move again.
TERMINAL_STATUSES: Tuple[int, ...] = (int(ParticleStatus.OUTSIDE), int(ParticleStatus.EXPIRED),
                                      int(ParticleStatus.RETIRED))
#: The codes only a run with modules declares.
MODULE_STATUSES: Tuple[int, ...] = (int(ParticleStatus.SURFACED), int(ParticleStatus.SETTLED),
                                    int(ParticleStatus.RETIRED))


def in_set(status, codes) -> np.ndarray:
    """Boolean array: ``status`` equals one of ``codes``.

    Parameters
    ----------
    status : array_like of int
        Status codes, any shape.
    codes : sequence of int
        A non-empty set of codes, e.g. :data:`MOBILE_STATUSES`.

    Returns
    -------
    np.ndarray of bool
        A fresh array of the shape of ``status`` (never a view); for a set
        with ``ALIVE`` it equals ``status == ALIVE`` wherever no particle
        holds one of the set's other codes.
    """
    status = np.asarray(status)
    codes = tuple(codes)
    if not codes:
        raise ValueError("in_set: codes must hold at least one status code")
    out = status == codes[0]
    for c in codes[1:]:
        out |= status == c
    return out


def count_by_status(status: np.ndarray) -> dict:
    """Count particles in each status category.

    Parameters
    ----------
    status : np.ndarray
        Array of ParticleStatus codes.

    Returns
    -------
    dict
        Counts keyed by status name.
    """
    counts = {
        "alive": int(np.sum(status == ParticleStatus.ALIVE)),
        "beached": int(np.sum(status == ParticleStatus.BEACHED)),
        "outside": int(np.sum(status == ParticleStatus.OUTSIDE)),
        "total": int(status.size),
    }
    # Only surface delayed-release and expired categories when present, so
    # the dict is byte-identical for runs that never use them.
    n_dormant = int(np.sum(status == ParticleStatus.NOT_RELEASED))
    if n_dormant:
        counts["not_released"] = n_dormant
    n_expired = int(np.sum(status == ParticleStatus.EXPIRED))
    if n_expired:
        counts["expired"] = n_expired
    # The reserved codes, likewise only when present.
    for code in (ParticleStatus.SURFACED, ParticleStatus.SETTLED, ParticleStatus.RETIRED):
        n = int(np.sum(status == code))
        if n:
            counts[status_to_string(code)] = n
    return counts


def count_failure_reasons(failure_reason: Optional[np.ndarray]) -> dict:
    """Count particles by failure-reason category.

    Returns an empty dict when ``failure_reason`` is ``None`` (i.e. the
    integrator was not asked to track per-failure diagnostics).  The
    codes 5-12 (set only by module proposals) add their keys after
    ``"total"``, each only when its count is above zero.
    """
    if failure_reason is None:
        return {}
    counts = {
        "none": int(np.sum(failure_reason == FailureReason.NONE)),
        "interpolation_failed": int(
            np.sum(failure_reason == FailureReason.INTERPOLATION_FAILED)
        ),
        "out_of_bounds": int(
            np.sum(failure_reason == FailureReason.OUT_OF_BOUNDS)
        ),
        "surface_hit": int(np.sum(failure_reason == FailureReason.SURFACE_HIT)),
        "bottom_hit": int(np.sum(failure_reason == FailureReason.BOTTOM_HIT)),
        "total": int(failure_reason.size),
    }
    for code in (StatusReason.ICE_ABSENT, StatusReason.MELTED, StatusReason.MORTALITY,
                 StatusReason.TRAPPED, StatusReason.LANDFAST, StatusReason.GROUNDED,
                 StatusReason.FROZEN_IN, StatusReason.ICEBERG):
        n = int(np.sum(failure_reason == code))
        if n:
            counts[failure_reason_to_string(code)] = n
    return counts


#: The reason a status always has: not named beside it.
_PLAIN_REASON = {int(ParticleStatus.SURFACED): int(StatusReason.SURFACE_HIT),
                 int(ParticleStatus.SETTLED): int(StatusReason.BOTTOM_HIT)}


#: A reason in words where its name reads like a fault: no velocity where the step needed one.
_IN_WORDS = {int(StatusReason.INTERPOLATION_FAILED): "beyond the grid or no data there"}


def describe_statuses(status: np.ndarray, failure_reason: Optional[np.ndarray] = None) -> str:
    """The particles in each status, in words: ``alive 812, settled 96, retired (ice_absent) 32``.

    ``alive`` always, the other statuses in code order when they occur.  With
    ``failure_reason`` every reason of a status has its own count; the reason a
    status always has (``surface_hit`` of ``surfaced``, ``bottom_hit`` of
    ``settled``) is not named, and ``interpolation_failed`` stands as
    ``beyond the grid or no data there``.
    """
    status = np.asarray(status)
    n_alive = int(np.count_nonzero(status == ParticleStatus.ALIVE))
    if failure_reason is None:
        pairs = [(int(s), 0, int(n)) for s, n in zip(*np.unique(status, return_counts=True))]
    else:
        reason = np.array(failure_reason, dtype=np.int64)
        for code, plain in _PLAIN_REASON.items():
            reason[(status == code) & (reason == plain)] = 0
        keys, counts = np.unique(status.astype(np.int64) * 256 + reason, return_counts=True)
        pairs = [(int(k) // 256, int(k) % 256, int(n)) for k, n in zip(keys, counts)]
    parts = [] if n_alive else ["alive 0"]
    for code, why, n in pairs:
        parts.append(status_to_string(code)
                     + (f" ({_IN_WORDS.get(why) or failure_reason_to_string(why)})" if why else "") + f" {n}")
    return ", ".join(parts)


# ---------------------------------------------------------------------------
# Particle state
# ---------------------------------------------------------------------------

@dataclass
class ParticleState:
    """State of all particles at a single point in time.

    Attributes
    ----------
    lon : np.ndarray, shape (P,)
        Longitude in degrees.
    lat : np.ndarray, shape (P,)
        Latitude in degrees.
    z : np.ndarray, shape (P,)
        Depth in meters (positive down).  Zero for 2D tracking.
    status : np.ndarray, shape (P,)
        ParticleStatus codes (int32).
    nearest_node : np.ndarray, shape (P,)
        Cached nearest mesh node index.  -1 if unknown.
    u : np.ndarray or None, shape (P,)
        Interpolated u-velocity (m/s) at particle position.  None if not tracked.
    v : np.ndarray or None, shape (P,)
        Interpolated v-velocity (m/s) at particle position.  None if not tracked.
    w : np.ndarray or None, shape (P,)
        Interpolated w-velocity (m/s) at particle position.  None if not tracked.
    failure_reason : np.ndarray or None, shape (P,)
        Per-particle ``FailureReason`` code (int8).  ``None`` (default)
        means the integrator is not asked to track failure reasons —
        existing behaviour.  When set to a zero-array on input, EVERY
        integrator path (unfused and fused) populates it with the
        specific reason for any ``status = OUTSIDE`` transition.
        ``SURFACE_HIT`` / ``BOTTOM_HIT`` remain RESERVED codes — 3-D
        clamps are transient and deliberately not recorded.  A beaching
        remap / resuspension clears the code (reversible, not a death).
    release_step : np.ndarray or None, shape (P,)
        Delayed release (TODO 2.5): the global step index at which each
        particle activates (``NOT_RELEASED → ALIVE``).  ``None`` (default)
        means immediate release for all — byte-identical to no feature.
        Frozen particles (``status == NOT_RELEASED``) are excluded from
        ``alive_mask`` (not advected) until ``global_step_i >= release_step``.
    elem : np.ndarray or None, shape (P,)
        Carried containing-element index (int32) for edge-walk element
        tracking (``numerics.elem_search: walk``): the element each
        particle was last validated inside, -1 if unknown/outside.
        ``None`` (default) = tracking disabled — byte-identical to no
        feature.  Rides through ``replace``/``snapshot`` and is
        checkpointed as ``restart_elem``.
    release_lon, release_lat, release_z : np.ndarray or None, shape (P,)
        Release position of each particle in the mesh frame (like ``lon``/
        ``lat``), set by ``run_single_realization`` when a run starts at
        global step 0.  Ride through ``replace``/``snapshot``/``subset``
        and are checkpointed as ``restart_release_*``, so every segment of a
        resumed chain writes the same ``release_*`` output variables
        (output format 2).  ``None`` = not known (a restart written before
        format 2).
    extras : Mapping[str, np.ndarray]
        The run's per-particle properties (``kelp.core.properties``): a
        read-only :class:`~kelp.core.properties.Extras` of name to ``(P,)``
        array, keys sorted; empty (default) for a run that declares none.
        A plain mapping given here is converted.  Rides through
        ``replace`` (the same arrays), ``subset`` (sliced copies) and
        ``snapshot`` (copies, under ``"extras"``, only when not empty);
        updated only through :meth:`with_extras`, which returns a new state.
    tried : tuple of four np.ndarray or None
        Scratch of one step, set and taken off again by the step loop on a mesh with open
        edges: the step functions put the longitude and latitude in it that a failed step
        tried to reach, and those where its last part began (the start of the step, or of the
        diffusion kick), which the state itself does not keep.  Not in ``snapshot`` and
        ``subset``, never written.
    """
    lon: np.ndarray
    lat: np.ndarray
    z: np.ndarray
    status: np.ndarray
    nearest_node: np.ndarray
    u: Optional[np.ndarray] = None
    v: Optional[np.ndarray] = None
    w: Optional[np.ndarray] = None
    failure_reason: Optional[np.ndarray] = None
    release_step: Optional[np.ndarray] = None
    elem: Optional[np.ndarray] = None
    release_lon: Optional[np.ndarray] = None
    release_lat: Optional[np.ndarray] = None
    release_z: Optional[np.ndarray] = None
    extras: Mapping[str, np.ndarray] = field(default_factory=Extras)
    tried: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None

    #: every optional per-particle array (``replace``/``snapshot``/``subset``)
    _OPTIONAL_ARRAYS = ("u", "v", "w", "failure_reason", "release_step",
                        "elem", "release_lon", "release_lat", "release_z")

    def __post_init__(self) -> None:
        if type(self.extras) is not Extras:
            self.extras = Extras(self.extras)
        if self.extras:
            n = np.shape(self.lon)[0]
            for name, a in self.extras.items():
                if np.ndim(a) != 1 or np.shape(a)[0] != n:
                    raise ValueError(
                        f"ParticleState: property {name!r} has the shape "
                        f"{np.shape(a)}; it must be 1-D with one value per "
                        f"particle (length {n})")

    def with_extras(self, **arrays: np.ndarray) -> "ParticleState":
        """A new state whose properties ``arrays`` (existing names only) are
        replaced; every other field and property is the same object.  Each
        array must have the dtype and shape of the one it replaces and is
        taken as given (not copied); this state is left unchanged.

        Raises
        ------
        ValueError
            A name the state does not carry, or another dtype or shape.
        """
        if not arrays:
            return self
        merged = dict(self.extras)
        for name, a in arrays.items():
            if name not in merged:
                raise ValueError(
                    f"with_extras: property {name!r} is not carried by the state "
                    f"(carried: {sorted(merged)}); properties are fixed when "
                    "the run starts")
            old = merged[name]
            if not isinstance(a, np.ndarray) or a.dtype != old.dtype:
                raise ValueError(
                    f"with_extras: property {name!r} is given with the dtype "
                    f"{getattr(a, 'dtype', type(a).__name__)}, carried as {old.dtype}")
            if a.shape != old.shape:
                raise ValueError(
                    f"with_extras: property {name!r} is given with the shape "
                    f"{a.shape}, carried as {old.shape}")
            merged[name] = a
        return self.replace(extras=Extras(merged))

    @property
    def n_particles(self) -> int:
        return self.lon.shape[0]

    @property
    def alive_mask(self) -> np.ndarray:
        """Boolean mask: True for active particles."""
        return self.status == ParticleStatus.ALIVE

    def snapshot(self) -> dict:
        """Return a copy of the current state as a dictionary of arrays."""
        d = {
            "lon": self.lon.copy(),
            "lat": self.lat.copy(),
            "z": self.z.copy(),
            "status": self.status.copy(),
        }
        for name in self._OPTIONAL_ARRAYS:
            a = getattr(self, name)
            if a is not None:
                d[name] = a.copy()
        if self.extras:
            d["extras"] = {name: np.array(a, copy=True)
                           for name, a in self.extras.items()}
        return d

    def subset(self, index) -> "ParticleState":
        """A new state holding only the particles ``index`` selects (an index
        array, a boolean mask or a slice), every per-particle array sliced
        the same way — required and optional, ``None`` staying ``None``,
        and every property of ``extras``.
        Use it instead of slicing fields one by one: a hand-written field
        list silently misses fields added later (the release arrays of
        output format 2, review 2026-10-13)."""
        kw = {name: np.asarray(getattr(self, name))[index].copy()
              for name in ("lon", "lat", "z", "status", "nearest_node")}
        for name in self._OPTIONAL_ARRAYS:
            a = getattr(self, name)
            kw[name] = None if a is None else np.asarray(a)[index].copy()
        kw["extras"] = Extras({name: np.asarray(a)[index].copy()
                               for name, a in self.extras.items()})
        return ParticleState(**kw)

    def save(self, path: str) -> None:
        """Save particle positions to a whitespace-separated file.

        Format matches ``load`` / ``load_particles``: ``lon lat [depth]``.
        Depth column is written only when any depth is non-zero.

        Parameters
        ----------
        path : str
            Output file path.
        """
        has_depth = np.any(self.z != 0.0)
        with open(path, "w") as f:
            f.write("# lon lat" + (" depth\n" if has_depth else "\n"))
            for i in range(self.n_particles):
                line = f"{self.lon[i]:.10g} {self.lat[i]:.10g}"
                if has_depth:
                    line += f" {self.z[i]:.10g}"
                f.write(line + "\n")

    @classmethod
    def load(cls, path: str) -> ParticleState:
        """Load particle initial positions from a whitespace-separated file.

        Expected format: each row is ``lon lat [depth]``.
        Lines starting with ``#`` are ignored.

        Parameters
        ----------
        path : str
            Path to the initial positions file.

        Returns
        -------
        ParticleState
        """
        data = np.loadtxt(path, comments="#", dtype=np.float64)
        if data.ndim == 1:
            data = data.reshape(1, -1)
        lon = data[:, 0]
        lat = data[:, 1]
        z = data[:, 2] if data.shape[1] >= 3 else None
        return make_state(lon, lat, z)

    @classmethod
    def from_grid(cls, mesh, nx: int = 5, ny: int = 5,
                  margin: float = 0.0) -> ParticleState:
        """Generate particles on a regular lon/lat grid, keeping only in-mesh points.

        Parameters
        ----------
        mesh : Mesh
            The mesh to seed particles in.
        nx, ny : int
            Number of grid points in longitude and latitude directions.
        margin : float
            Fraction of the mesh extent to shrink inward (0.0 = full extent,
            0.05 = 5% margin on each side).

        Returns
        -------
        ParticleState
            Only particles that lie inside a mesh element.
        """
        from .particles_gen import generate_grid
        return generate_grid(mesh, nx=nx, ny=ny, margin=margin)

    @classmethod
    def from_around_point(cls, mesh, lon0: float, lat0: float,
                          n: int = 20, radius_km: float = 5.0,
                          seed: Optional[int] = None) -> ParticleState:
        """Generate random particles around a point, keeping only in-mesh points.

        Parameters
        ----------
        mesh : Mesh
            The mesh to seed particles in.
        lon0, lat0 : float
            Centre point in degrees.
        n : int
            Number of candidate particles to generate.
        radius_km : float
            Radius of the circle in kilometres.
        seed : int or None
            Random seed for reproducibility.

        Returns
        -------
        ParticleState
            Only particles that lie inside a mesh element.
        """
        from .particles_gen import generate_around_point
        return generate_around_point(mesh, lon0, lat0, n=n,
                                     radius_km=radius_km, seed=seed)

    def replace(self, **kwargs) -> ParticleState:
        """Return a new ParticleState with specified fields replaced.

        Parameters
        ----------
        **kwargs
            Fields to replace.  Any field not specified is copied from self.
        """
        fields = {
            "lon": self.lon,
            "lat": self.lat,
            "z": self.z,
            "status": self.status,
            "nearest_node": self.nearest_node,
            "u": self.u,
            "v": self.v,
            "w": self.w,
            "failure_reason": self.failure_reason,
            "release_step": self.release_step,
            "elem": self.elem,
            "release_lon": self.release_lon,
            "release_lat": self.release_lat,
            "release_z": self.release_z,
            "extras": self.extras,
            "tried": self.tried,
        }
        fields.update(kwargs)
        return ParticleState(**fields)


def make_state(lon: np.ndarray, lat: np.ndarray,
               z: Optional[np.ndarray] = None) -> ParticleState:
    """Create a ParticleState from coordinate arrays.

    Parameters
    ----------
    lon, lat : array_like
        Particle positions in degrees.
    z : array_like or None
        Depths in meters.  If None, set to zero (2D).

    Returns
    -------
    ParticleState
    """
    lon = np.asarray(lon, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    P = lon.shape[0]
    if z is None:
        z = np.zeros(P, dtype=np.float64)
    else:
        z = np.asarray(z, dtype=np.float64)
    status = np.full(P, ParticleStatus.ALIVE, dtype=np.int32)
    nearest_node = np.full(P, -1, dtype=np.int32)
    return ParticleState(lon=lon, lat=lat, z=z,
                         status=status, nearest_node=nearest_node)


def load_particles(path: str) -> ParticleState:
    """Load particle initial positions from a whitespace-separated file.

    Thin wrapper around ``ParticleState.load`` kept for backward compatibility.

    Parameters
    ----------
    path : str
        Path to the initial positions file.

    Returns
    -------
    ParticleState
    """
    return ParticleState.load(path)


__all__ = [
    "ParticleStatus",
    "StatusReason",
    "FailureReason",
    "status_to_string",
    "failure_reason_to_string",
    "count_by_status",
    "count_failure_reasons",
    "describe_statuses",
    "MOBILE_STATUSES",
    "COLUMN_STATUSES",
    "COASTAL_STATUSES",
    "IMMOBILE_STATUSES",
    "TERMINAL_STATUSES",
    "MODULE_STATUSES",
    "in_set",
    "ParticleState",
    "make_state",
    "load_particles",
]
