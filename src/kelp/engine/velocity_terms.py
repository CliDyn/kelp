"""The velocity terms of a step: the inputs of the ``velocity_add`` kernels at
every integrator stage, and the stage function that adds their sum to the
ocean velocity.

:class:`VelocityTerms` carries what the generic RK driver
(:mod:`kelp.backends.numba.rk_driver`) needs to evaluate the terms of one
step: the generated ``velocity_add`` drivers in module order (each an
``AddDriver`` of :mod:`kelp.backends.numba.hook_drivers`, built by
:func:`kelp.engine.column.make_add_drivers`), their run constants, the active
stream sources (:class:`ActiveSource`), the held passive samples, the
properties the kernels read, the stage clock (``t_start``, ``c``), the
step-start ages and the real statuses.  The driver reads it by attribute and
calls :meth:`VelocityTerms.stage` (:func:`stage_terms`) once per stage, on
whole arrays (the unfused twin's ``stage_hook``) or on a block of particle
slots (the fused twins).

At stage ``k`` of a step of length ``step_len`` (positive) in direction
``time_dir``, for the particles of ``mask & ok`` (the stage's mask and the
ocean's verdict) and for no other particle:

1. **aux**: every active source samples its fields at the stage position
   (tracking frame; the stage depth for 3-D mesh fields) and the stage time
   ``t_k = t_start + (time_dir·c_k)·step_len``
   (:func:`kelp.engine.streams.stage_times`), on one record or two
   (:func:`kelp.engine.streams.stream_records` with the source's band);
   a vector on a grid of its own (latitude-longitude, HEALPix) is rotated into
   the tracking frame at the sample position, a mesh-stream vector was rotated
   at load.  Where a
   sample is not finite the field is 0 and its ``field_ok`` 0 (for a vector
   both components carry one ``ok``).  A field the module also reads as a
   passive field is read from the stage sample.  The means of the run's own
   velocity over a depth (:class:`ColumnSource`) are formed here too, at the
   stage position, with the time weights of the ocean velocity of the stage;
2. **term**: each driver in module order gets the stage time, the stage age
   ``age0 + c_k·step_len``, ``dt = step_len``, the stage position, the
   geographic stage position (``needs_geo_pos``), the PHYSICAL ocean velocity
   ``u_base = time_dir·U`` and the status, and returns ``(du, dv, fail)``:
   ``S = du_1``, then ``S = S + du_m``; ``fail`` or-ed;
3. **guard**: ``U_eff = select(S == 0, U, U + S)`` (``V`` likewise; ``S ==
   0`` holds for +0.0 and −0.0, so a zero term never touches ``U``) and
   ``ok_eff = ok`` cleared where ``fail != 0``.

No term (``adds`` empty): ``S = 0`` and the stage is returned unchanged.

**A velocity lock of kind** ``field`` (``terms.lock.field``) is part of the
stage function, after the guard, for the particles of the stage's mask whose
step-start status is one of the kernel's (whatever the ocean's verdict):
:func:`stage_field_lock` samples the ice velocity and concentration at the
stage position and time and calls the lock kernel; the stage is then
``U_eff`` as above where ``alpha == 0`` (bit for bit), the ice velocity with
its own verdict where ``alpha == 1`` (neither the ocean's verdict nor a failed
term counts), and ``(1 - alpha)·U_eff + alpha·U_ice`` with both verdicts in
between.
"""
from __future__ import annotations

import functools
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from kelp.core.particles import ParticleStatus
from kelp.core.rotation import euler_matrix
from kelp.engine.streams import stage_times, stream_records

__all__ = ["PASSIVE_STATUSES", "ActiveSource", "ColumnSource", "VelocityTerms", "StreamStops",
           "column_payload", "column_stretch", "column_table_of", "outside_grid",
           "passive_mask", "sample_columns",
           "sample_passive", "stage_field_lock", "stage_terms"]

_EMPTY: Mapping = MappingProxyType({})


@dataclass(frozen=True, eq=False)
class ActiveSource:
    """One stream's ``active_stage`` fields of a step.

    Attributes
    ----------
    stream : str
        The stream name.
    grid
        The stream's grid: a latitude-longitude grid (``lon``, ``lat``,
        ``periodic``), a HEALPix grid (``nside``, ``order``, ``index``) or a
        mesh grid of the run's mesh (``grid.mesh``).
    times : np.ndarray
        The placed times (s, the run's clock) of ``records``, increasing.
    records : tuple of mapping
        One ``{role: array}`` per time, as the reader returns it; on a mesh
        grid the vector roles already rotated into the tracking frame
        (:func:`kelp.numerics.stream_sampling.rotate_record_vectors`), on a
        latitude-longitude or HEALPix grid geographic.
    band : float
        The band of "on a record" (:func:`kelp.engine.streams.stream_band`).
    fields : tuple of (module_id, role, north)
        The fields the source feeds: ``north`` the north role of a vector,
        None for a scalar.
    method : str
        The horizontal method of the run's scalar sampler on a mesh grid
        (``numerics.sample_interp``).
    """
    stream: str
    grid: Any
    times: np.ndarray
    records: Tuple[Mapping[str, np.ndarray], ...]
    band: float
    fields: Tuple[Tuple[int, str, Optional[str]], ...]
    method: str = "leastsq"


@dataclass(frozen=True, eq=False)
class ColumnSource:
    """The run's own ``u, v`` of a step, for the ``column_anomaly`` fields: the mean over
    ``[0, D]`` minus the top layer (:func:`kelp.numerics.column_mean.column_uv`), at every
    stage.

    Attributes
    ----------
    mesh : Mesh
    layout : str
        ``"node"``, ``"element"`` or ``"side"``, where ``u, v`` live; on the sides ``v`` is
        empty and the columns are those of the cells.
    table : kelp.numerics.column_mean.ColumnTable
        The columns of that layout (:func:`column_table_of`).
    arrays : tuple of six arrays
        ``u_a, v_a, u_b, v_b, u_t, v_t`` of :func:`column_payload`.
    alpha0 : float
        The weight of ``b`` at the step start.
    dt_to_next : float or None
        The seconds from the step start to the record ``t``; None: the velocity of the step
        start at every stage.
    fields : tuple of (module_id, role, north, depth_property)
        The fields; ``D`` is the property ``depth_property`` of ``VelocityTerms.properties``.
    stretch : tuple of three arrays or None
        Moving layers: ``J`` of the records ``a``, ``b``, ``t``; sigma layers: their surface
        heights (:func:`column_stretch`).
    """
    mesh: Any
    layout: str
    table: Any
    arrays: Tuple[np.ndarray, ...]
    alpha0: float
    dt_to_next: Optional[float]
    fields: Tuple[Tuple[int, str, str, str], ...]
    stretch: Optional[Tuple[np.ndarray, ...]] = None


def _own_grid(grid):
    """``(locate, sample scalar, sample vector, grid arguments)`` of a stream on a grid of its
    own: the compiled kernels and what they take for the grid."""
    if hasattr(grid, "nside"):
        from kelp.numerics import healpix_sampling as kernels
        index = np.empty(0) if grid.index is None else grid.index
        return (kernels.healpix_locate, kernels.sample_healpix_stage,
                kernels.sample_healpix_vector_stage,
                (int(grid.nside), grid.order == "nest",
                 np.ascontiguousarray(index, dtype=np.int64)))
    from kelp.numerics import stream_sampling as kernels
    return (kernels.latlon_locate, kernels.sample_latlon_stage,
            kernels.sample_latlon_vector_stage,
            (_float(grid.lon), _float(grid.lat), bool(grid.periodic)))


def outside_grid(grid, lon, lat) -> np.ndarray:
    """Which geographic points lie outside the area of a stream's grid (bool); a grid of the
    run's mesh has no outside."""
    if getattr(grid, "mesh", None) is not None:
        return np.zeros(len(lon), dtype=bool)
    locate, _scalar, _vector, where = _own_grid(grid)
    return np.asarray(locate(_float(lon), _float(lat), *where)[-1]) == 0


class StreamStops:
    """The particles a velocity term stopped in this leg because a stream gave no value where
    they were: outside the area of its grid, or at a missing value inside it.  In memory only."""
    OUTSIDE, MISSING = 1, 2

    def __init__(self, n: int) -> None:
        self.n = int(n)
        #: stream name -> per particle 0, OUTSIDE or MISSING
        self.why: Dict[str, np.ndarray] = {}

    def note(self, terms: "VelocityTerms", module_id: int, fail, fields, lon, lat,
             sl: Optional[slice]) -> None:
        """Book the failures ``fail`` of the term of module ``module_id`` at one stage
        (``fields`` its samples, ``lon`` and ``lat`` its tracking-frame positions) on the
        streams this module reads."""
        idx = np.flatnonzero(fail)
        for src in terms.active:
            read = [f"field_ok:{mid}:{role}" for mid, role, _north in src.fields
                    if mid == module_id]
            if not read:
                continue
            gone = idx[np.any([fields[key][idx] == 0 for key in read], axis=0)]
            if not gone.size:
                continue
            x, y = lon[gone], lat[gone]
            if terms.angles is not None:
                x, y = _geographic(x, y, terms.angles)
            why = self.why.setdefault(src.stream, np.zeros(self.n, dtype=np.uint8))
            why[gone + (0 if sl is None else int(sl.start))] = np.where(
                outside_grid(src.grid, x, y), self.OUTSIDE, self.MISSING)


@dataclass(frozen=True, eq=False)
class VelocityTerms:
    """The velocity terms of one step (see the module docstring).

    Attributes
    ----------
    adds : tuple of AddDriver
        The ``velocity_add`` drivers in module order; may be empty (``S = 0``).
    active : tuple of ActiveSource
        The active stream sources; also a source that samples itself
        (:class:`kelp.engine.harmonics.HarmonicSource`), whose module never fails a particle.
    passive : mapping
        ``(stream, module_id, role) -> (field, ok)``: the held Stage-2 samples
        (float64 arrays of length ``P``, ``field = 0`` where ``ok = 0``).
    properties : mapping of str to float64 array of length ``P``
        The properties the drivers read.
    constants : tuple of float64 arrays
        The run constants of each driver (one array per entry of ``adds``,
        in its layout's order; :func:`kelp.engine.column.run_constants`).
    t_start : float
        The step's start time on the run's clock (s).
    age0 : float64 array of length ``P`` or None
        The step-start age of each particle (s); None: 0.
    c : tuple of float
        The stage fractions of the integrator: ``(0,)`` Euler, ``(0, 0.5)``
        RK2, ``(0, 0.5, 0.5, 1)`` RK4.
    status : array of length ``P`` or None
        The real status of each particle (``SURFACED`` included); None:
        ``ALIVE`` (1) everywhere.
    needs_geo_pos : bool
        A driver reads ``lon_geo`` / ``lat_geo``.
    angles : tuple of three floats or None
        The mesh's Euler angles (``mesh.rotation_angles``): the geographic
        position and the rotation of the vectors of streams on a grid of their own.
    on_family : callable or None
        Called with the family name of the step (``"euler_2d_ls"``, ...,
        ``"unfused"``) when a step function hands the step to the generic
        driver (the run's family log); None: not told.
    lock : LockTerms or None
        The velocity lock of the step (:class:`kelp.numerics.ice_drift.LockTerms`):
        the generic RK driver applies it after the terms and their guard at
        every stage; a lock of kind ``field`` (``lock.field``) is applied by
        :meth:`stage` itself; None: no lock.
    stops : StreamStops or None
        Books the particles a term fails for want of a stream's value; None: not
        booked.
    columns : ColumnSource or None
        The means of the run's own velocity over a depth; None: no driver reads one.
    covered : bool array of length ``P`` or None
        The particles below the base of an ice shelf at the start of the step: no term of a stream moves
        them and none fails them (a source that samples itself does move them); None: a run without ice
        shelves.
    below_ice : callable or None
        ``below_ice(lon, lat)``: which points lie below the base of an ice shelf.  Asked where a
        term failed: a stage below the ice, of a step that began in the open sea, takes no push
        from a stream that has no value there; None: a run without ice shelves.
    """
    adds: Tuple[Any, ...] = ()
    active: Tuple[ActiveSource, ...] = ()
    passive: Mapping[Tuple[str, int, str], Tuple[np.ndarray, np.ndarray]] = field(
        default_factory=lambda: _EMPTY)
    properties: Mapping[str, np.ndarray] = field(default_factory=lambda: _EMPTY)
    constants: Tuple[Optional[np.ndarray], ...] = ()
    t_start: float = 0.0
    age0: Optional[np.ndarray] = None
    c: Tuple[float, ...] = (0.0,)
    status: Optional[np.ndarray] = None
    needs_geo_pos: bool = False
    angles: Optional[Tuple[float, float, float]] = None
    on_family: Optional[Callable[[str], None]] = None
    lock: Optional[Any] = None
    stops: Optional[StreamStops] = None
    columns: Optional[ColumnSource] = None
    covered: Optional[np.ndarray] = None
    below_ice: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None

    def __post_init__(self):
        object.__setattr__(self, "adds", tuple(self.adds))
        object.__setattr__(self, "active", tuple(self.active))
        consts = self.constants
        if isinstance(consts, np.ndarray):
            consts = (consts,)
        consts = tuple(consts)
        if not consts:
            consts = (None,) * len(self.adds)
        if len(consts) != len(self.adds):
            raise ValueError(f"VelocityTerms: {len(consts)} constant arrays for "
                             f"{len(self.adds)} drivers; one per driver")
        object.__setattr__(self, "constants", consts)
        object.__setattr__(self, "c", tuple(float(x) for x in self.c))

    def stage(self, k, lon, lat, z, U, V, ok, mask, step_len, time_dir, *, sl=None):
        """:func:`stage_terms` of this object, then its lock of kind ``field`` if it has one
        (the driver's stage hook)."""
        U, V, ok = stage_terms(self, k, lon, lat, z, U, V, ok, mask, step_len, time_dir, sl=sl)
        field_lock = getattr(self.lock, "field", None)
        if field_lock is None:
            return U, V, ok
        from kelp.numerics.ice_drift import _field_lock_select
        locked = stage_field_lock(field_lock, k, lon, lat, z, mask, step_len, time_dir, sl=sl,
                                  hint=self.lock.hint)
        return _field_lock_select(*locked, _float(U), _float(V), np.ascontiguousarray(ok))


def _part(a, sl):
    return a if sl is None else a[sl]


def _float(a) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float64)


def _euler(angles) -> np.ndarray:
    """The Euler matrix of ``angles`` as a contiguous float64 array (formed once per
    angle triple; the stage samplers only read it)."""
    return _euler_of(tuple(float(a) for a in angles))


@functools.lru_cache(maxsize=16)
def _euler_of(angles: Tuple[float, float, float]) -> np.ndarray:
    return np.ascontiguousarray(euler_matrix(*angles), dtype=np.float64)


def _geographic(lon, lat, angles):
    """The geographic positions of tracking-frame ``lon``, ``lat`` under the Euler
    ``angles``: ``core/rotation.py:unrotate_lonlat`` bit for bit, in a parallel loop
    (:func:`kelp.numerics.stream_sampling.unrotate_points`)."""
    from kelp.numerics.stream_sampling import unrotate_points
    return unrotate_points(_float(lon), _float(lat), _euler(angles))


def _sample_source(src: ActiveSource, t_k: float, lon, lat, z, sel, n,
                   angles, vertical_args: Optional[Mapping[str, Any]] = None
                   ) -> Dict[Tuple[str, Optional[str]], Tuple[np.ndarray, ...]]:
    """``(role, north) -> (values..., ok)`` of every field of ``src`` at the
    slots of the bool mask ``sel`` (length-``n`` float64 arrays, 0 elsewhere).
    ``vertical_args`` (the mesh path only) are further keywords of the mesh
    sampler (``eta_a``, ``eta_b``, ``Dmin`` of a sigma mesh; ``hold_bed``).

    A latitude-longitude field is one compiled pass over the ``n`` slots
    (:func:`kelp.numerics.stream_sampling.sample_latlon_stage`,
    :func:`~kelp.numerics.stream_sampling.sample_latlon_vector_stage`): the
    values of ``sample_latlon`` / ``sample_latlon_vector`` at the selected
    slots, bit for bit, without a gather or a scatter.  A HEALPix field goes
    through the twins of :mod:`kelp.numerics.healpix_sampling`."""
    ia, ib, alpha = stream_records(t_k, src.times, src.band)
    rec_a = src.records[ia]
    rec_b = None if ib == ia else src.records[ib]
    pairs = list(dict.fromkeys((role, north) for _mid, role, north in src.fields))
    out: Dict[Tuple[str, Optional[str]], Tuple[np.ndarray, ...]] = {}
    mesh = getattr(src.grid, "mesh", None)
    if mesh is not None:
        idx = np.nonzero(sel)[0]
        if idx.size == 0:
            for role, north in pairs:
                zeros = [np.zeros(n) for _ in range(1 if north is None else 2)]
                out[(role, north)] = (*zeros, np.zeros(n))
            return out
        from kelp.numerics.sampling import sample_scalars_bracketed_compact
        keys = [k for role, north in pairs for k in ((role,) if north is None else (role, north))]
        fa = [rec_a[k] for k in keys]
        fb = None if rec_b is None else [rec_b[k] for k in keys]
        zs = _float(z) if any(np.ndim(a) == 2 for a in fa) else None
        vals = sample_scalars_bracketed_compact(fa, fb, float(alpha), mesh, _float(lon),
                                                _float(lat), idx, zs, method=src.method,
                                                alpha_snap=0.0, **dict(vertical_args or {}))
        got = dict(zip(keys, vals))
        for role, north in pairs:
            comps = [got[role]] if north is None else [got[role], got[north]]
            good = np.ones(idx.size, dtype=bool)
            for c in comps:
                good &= np.isfinite(c)
            full = []
            for c in comps:
                f = np.zeros(n)
                f[idx] = np.where(good, c, 0.0)
                full.append(f)
            okf = np.zeros(n)
            okf[idx] = good.astype(np.float64)
            out[(role, north)] = (*full, okf)
        return out
    _locate, sample_scalar, sample_vector, where = _own_grid(src.grid)
    lon = _float(lon)
    lat = _float(lat)
    sel = np.ascontiguousarray(sel, dtype=bool)
    rotated = angles is not None
    R = _euler(angles) if rotated else _NO_R
    two = rec_b is not None
    alpha = float(alpha)

    def field(rec, role):
        return np.ascontiguousarray(rec[role], dtype=np.float64)

    for role, north in pairs:
        fa = field(rec_a, role)
        fb = field(rec_b, role) if two else fa
        if north is None:
            out[(role, north)] = sample_scalar(fa, fb, two, alpha, *where, lon, lat, sel, R,
                                               rotated)
        else:
            na = field(rec_a, north)
            nb = field(rec_b, north) if two else na
            out[(role, north)] = sample_vector(fa, na, fb, nb, two, alpha, *where, lon, lat, sel,
                                               R, rotated)
    return out


#: the Euler matrix argument of the stage samplers without a rotation (not read)
_NO_R = np.zeros((3, 3), dtype=np.float64)


#: the statuses whose particles are sampled at Stage 2 (the others get ``ok = 0``, field 0)
PASSIVE_STATUSES = tuple(int(s) for s in (ParticleStatus.ALIVE, ParticleStatus.SURFACED,
                                           ParticleStatus.SETTLED, ParticleStatus.BEACHED))


def passive_mask(status) -> np.ndarray:
    """The particles Stage 2 samples: status ``ALIVE``, ``SURFACED``, ``SETTLED`` or
    ``BEACHED``."""
    return np.isin(np.asarray(status), PASSIVE_STATUSES)


class _CacheRecords:
    """``records[i]`` of a stream cache (``cache.get(i)``)."""

    def __init__(self, cache):
        self._cache = cache

    def __getitem__(self, index):
        return self._cache.get(int(index))


def sample_passive(plan, cache, mesh, state, t_start: float, band: float, *,
                   sample_interp: str = "leastsq",
                   vertical_args: Optional[Mapping[str, Any]] = None,
                   covered: Optional[np.ndarray] = None
                   ) -> Dict[Tuple[str, int, str], Tuple[np.ndarray, np.ndarray]]:
    """The Stage-2 samples of the ``passive_step`` fields of one stream at the step start.

    Every ``passive_step`` field of ``plan`` (a :class:`kelp.engine.streams.StreamPlan`)
    without an evaluator is sampled at ``t_start`` (the step start on the run's clock) for
    the particles of :func:`passive_mask` at the step-start position of ``state``
    (the tracking frame; the step-start depth for 3-D mesh fields), on one record or two
    (:func:`kelp.engine.streams.stream_records` with ``band``), exactly as an active source
    samples a stage: a mesh stream through ``sample_scalars_bracketed_compact`` with
    ``method=sample_interp`` and ``alpha_snap=0`` (``vertical_args`` passed on; near the bed
    with the rule of the primary module scalars, ``hold_bed``), a
    latitude-longitude or HEALPix stream at the geographic position (a vector rotated into
    the tracking frame there).  Where a sample is not finite, and for every other particle,
    the field is 0 and its ``ok`` 0; both components of a vector share one ``ok``.

    Parameters
    ----------
    plan : StreamPlan
    cache : mapping or stream cache
        ``cache[i]`` (a mapping) or ``cache.get(i)`` gives record ``i`` as
        ``{role: array}``.
    mesh : Mesh
        The run's mesh (its ``rotation_angles`` rotate the vectors of streams on a grid
        of their own).
    state : ParticleState
        The step-start state.
    covered : bool array of length ``P``, optional
        The particles below the base of an ice shelf.  What the file has at the surface of the sea
        does not reach them: a field without a depth is 0 there with its ``ok`` 1, also where the
        file has no value.  A field on the mesh with a depth is theirs as it is.

    Returns
    -------
    dict
        ``(stream, module_id, role) -> (field, ok)`` (float64 arrays of length ``P``);
        a vector gives one entry per component (the east role and the north role),
        sharing ``ok``.  Empty when the stream has no such field.
    """
    fields = tuple((int(f.module_id), f.role, f.north) for f in plan.fields
                   if f.kind == "passive_step" and getattr(f, "evaluator", None) is None)
    if not fields:
        return {}
    records = cache if isinstance(cache, Mapping) else _CacheRecords(cache)
    src = ActiveSource(stream=plan.axis.name, grid=plan.grid,
                       times=np.asarray(plan.axis.seconds, dtype=np.float64),
                       records=records, band=float(band), fields=fields,
                       method=str(sample_interp))
    n = int(state.n_particles)
    got = _sample_source(src, float(t_start), state.lon, state.lat, state.z,
                         passive_mask(state.status), n,
                         getattr(mesh, "rotation_angles", None),
                         {**(vertical_args or {}), "hold_bed": True})
    if covered is not None:
        own_grid = getattr(plan.grid, "mesh", None) is None
        first = None if own_grid else records[stream_records(float(t_start), src.times,
                                                             src.band)[0]]
        for (role, _north), arrays in got.items():
            if own_grid or np.ndim(first[role]) == 1:
                for a in arrays[:-1]:
                    a[covered] = 0.0
                arrays[-1][covered] = 1.0
    out: Dict[Tuple[str, int, str], Tuple[np.ndarray, np.ndarray]] = {}
    for mid, role, north in fields:
        vals = got[(role, north)]
        out[(src.stream, mid, role)] = (vals[0], vals[-1])
        if north is not None:
            out[(src.stream, mid, north)] = (vals[1], vals[-1])
    return out


def _column_records(vel, vel_next):
    """``(a, b, t, alpha0)``: the records of the step for :func:`column_payload`."""
    from kelp.core.io import LazyLerpField
    a = b = vel
    alpha0 = 0.0
    if isinstance(vel, LazyLerpField):
        a, b, alpha0 = vel.vel_a, vel.vel_b, float(vel.alpha)
    return a, b, b if vel_next is None else vel_next, alpha0


def column_payload(vel, vel_next, dt_to_next):
    """``(arrays, alpha0, dt_to_next)`` of the step's velocity for :class:`ColumnSource`.

    ``arrays = (u_a, v_a, u_b, v_b, u_t, v_t)``: ``a`` and ``b`` are the two records of a
    :class:`~kelp.core.io.LazyLerpField` with its weight ``alpha0``, else the field itself
    twice with 0; ``t`` is ``vel_next``, the record the step moves to, else ``b``
    (``dt_to_next`` is then None).  Nothing is blended here."""
    a, b, t, alpha0 = _column_records(vel, vel_next)
    return ((a.u, a.v, b.u, b.v, t.u, t.v), alpha0, None if vel_next is None else dt_to_next)


def column_stretch(vel, vel_next, mesh):
    """What the thickness of the layers follows in the records ``a``, ``b`` and ``t`` of
    :func:`column_payload`: the ``J`` of moving layers (``VelocityField.stretch``), on sigma layers the
    elevation; None for layers at rest."""
    of = "eta" if mesh.vertical_coord == "sigma" else "stretch"
    stretch = tuple(getattr(r, of, None) for r in _column_records(vel, vel_next)[:3])
    return None if any(j is None for j in stretch) else stretch


def column_table_of(tables: Dict[Tuple[str, int, bool, str], Any], mesh, layout: str, n_layers: int,
                    *, depths: bool = True, placement: str = "layer"):
    """The :func:`~kelp.numerics.column_mean.column_table` of a layout, a number of layers (levels),
    ``depths`` and ``placement`` (``VelocityField.uv_vertical``), built at its first use and kept in ``tables`` (one mapping per mesh)."""
    from kelp.numerics.column_mean import column_table
    key = (layout, int(n_layers), depths, placement)
    if key not in tables:
        tables[key] = column_table(mesh, layout, int(n_layers), depths=depths, placement=placement)
    return tables[key]


def sample_columns(fields, vel, mesh, state, *, tables,
                   constants: Mapping[str, Mapping[str, float]], sample_interp: str
                   ) -> Dict[Tuple[str, int, str], Tuple[np.ndarray, np.ndarray]]:
    """The Stage-2 samples of the ``column_mean``, ``column_at``, ``column_bottom`` and
    ``column_top`` fields at the step start.

    They are taken for the particles of :func:`passive_mask` at the position of ``state``,
    with the records and the weight of the step-start velocity ``vel``.  The mean of the
    velocity is the top layer plus the anomaly of
    :func:`kelp.numerics.column_mean.column_uv`, and so is the velocity at a depth and,
    at an infinite one, of the lowest wet layer; the mean of a scalar is
    :func:`~kelp.numerics.column_mean.column_scalar_mean`.  Fields with the same
    depth and evaluator share one pass over the velocity.

    Parameters
    ----------
    fields : sequence of kelp.engine.registry.ColumnField
        The ``passive_step`` ones.
    vel : VelocityField or LazyLerpField
        The step-start velocity, with every ``source_var`` in its ``scalars``.
    mesh : Mesh
    state : ParticleState
        The step-start state with the depth properties in its ``extras``.
    tables : dict
        The column tables of the run (:func:`column_table_of`).
    constants : mapping
        ``{module: {name: value}}`` of the preflight, for ``offset_const``.
    sample_interp : str
        ``numerics.sample_interp``, ``"barycentric"`` or ``"nearest"`` where a scalar is
        averaged; not looked at with velocities on the cell sides, where the containing cell
        has the value.

    Returns
    -------
    dict
        ``("primary", module_id, role) -> (field, ok)`` as :func:`sample_passive` gives them.

    Raises
    ------
    ValueError
        A scalar to average that is not on the layers of the mesh.
    """
    from kelp.numerics.column_mean import column_scalar_mean, column_top_uv, column_uv
    lon, lat = _float(state.lon), _float(state.lat)
    sel = np.ascontiguousarray(passive_mask(state.status))
    arrays, alpha0, _ = column_payload(vel, None, None)
    stretch = column_stretch(vel, None, mesh)
    layout = vel.uv_layout
    passes: Dict[Optional[Tuple[Optional[str], bool]], Tuple[np.ndarray, ...]] = {}
    out: Dict[Tuple[str, int, str], Tuple[np.ndarray, np.ndarray]] = {}
    # the passes over a depth first: they give the top layer too
    for f in sorted((f for f in fields if f.source_var is None),
                    key=lambda f: f.evaluator == "column_top"):
        key = (None if f.evaluator == "column_top"
               else (f.depth_from, f.evaluator != "column_mean"))
        if key not in passes and key is None:
            passes[None] = column_top_uv(mesh, layout, arrays, alpha0, 0.0, lon, lat, sel,
                                         stretch=stretch)
        elif key not in passes:
            depth = (np.full(lon.shape[0], np.inf) if f.depth_from is None
                     else _float(state.extras[f.depth_from]))
            passes[key] = u, v, _, _, ok = column_uv(
                mesh, column_table_of(tables, mesh, layout, arrays[0].shape[0],
                                      depths=f.depth_from is not None, placement=vel.uv_vertical),
                layout, arrays, alpha0, 0.0, lon, lat, depth, sel, at_depth=key[1],
                stretch=stretch)
            passes[None] = u, v, ok
        u, v, *anomaly, ok = passes[key]
        if anomaly:
            u, v = u + anomaly[0], v + anomaly[1]
        for role, value in ((f.role, u), (f.north, v)):
            out[("primary", int(f.module_id), role)] = (value, ok)
    snap_a, snap_b = getattr(vel, "vel_a", vel), getattr(vel, "vel_b", vel)
    for f in (f for f in fields if f.source_var is not None):
        x_a, x_b = snap_a.scalars[f.source_var], snap_b.scalars[f.source_var]
        # the scalars of a run with its currents on the levels lie on the levels too
        on_levels = vel.uv_vertical == "level"
        n_layers = mesh.sigma.size - (0 if on_levels else 1)
        if x_a.ndim != 2 or x_a.shape[0] != n_layers:
            raise ValueError(f"modules.{f.module}: the mean of '{f.source_var}' over a depth needs "
                             f"a field on the {n_layers} {'levels' if on_levels else 'layers'} of the "
                             f"mesh (its shape is "
                             f"{x_a.shape})")
        out[("primary", int(f.module_id), f.role)] = column_scalar_mean(
            mesh, column_table_of(tables, mesh, "node", n_layers,
                                  placement="level" if on_levels else "layer"),
            x_a, x_b, alpha0, lon, lat,
            _float(state.extras[f.depth_from]), sel, method=sample_interp, params=f.params,
            offset=(0.0 if f.offset_const is None
                    else float(constants[f.module][f.offset_const])),
            stretch=None if stretch is None else stretch[:2])
    return out


def _stage_columns(terms: VelocityTerms, k: int, step_len: float, lon, lat, sel, sl
                   ) -> Dict[Tuple[int, str], Tuple[np.ndarray, np.ndarray]]:
    """``(module_id, role) -> (anomaly, ok)`` of the fields of ``terms.columns`` at stage ``k``,
    one pass per depth property."""
    from kelp.numerics.column_mean import column_uv
    src = terms.columns
    # the time weight of the ocean velocity of the stage (rk_driver._inputs_2d)
    alpha = (0.0 if src.dt_to_next is None
             else float(terms.c[k]) * float(step_len) / src.dt_to_next)
    passes: Dict[str, Tuple[np.ndarray, ...]] = {}
    out = {}
    for mid, role, north, name in src.fields:
        if name not in passes:
            passes[name] = column_uv(src.mesh, src.table, src.layout, src.arrays, src.alpha0,
                                     alpha, lon, lat, _float(_part(terms.properties[name], sl)),
                                     np.ascontiguousarray(sel, dtype=bool),
                                     stretch=src.stretch)[2:]
        u, v, ok = passes[name]
        out[(mid, role)], out[(mid, north)] = (u, ok), (v, ok)
    return out


def _field_arrays(terms: VelocityTerms, k: int, t_k: float, lon, lat, z, sel, open_sea, n, sl,
                  step_len: float) -> Dict[str, np.ndarray]:
    """The ``field_key`` / ``field_ok_key`` arrays of the stage (active samples and the means
    over a depth first, then the held passive samples of the roles none of them feeds).  A source that
    samples itself is asked at ``sel``, a stream at ``open_sea``, the part not below an ice shelf."""
    from_key = {}
    for (_stream, mid, role), (f, okf) in terms.passive.items():
        from_key[(int(mid), role)] = (_float(_part(f, sl)), _float(_part(okf, sl)))
    if terms.active:
        for src in terms.active:
            samples = (src.sample(t_k, lon, lat, sel, terms.angles) if hasattr(src, "sample")
                       else _sample_source(src, t_k, lon, lat, z, open_sea, n, terms.angles))
            for mid, role, north in src.fields:
                got = samples[(role, north)]
                from_key[(int(mid), role)] = (got[0], got[-1])
                if north is not None:
                    from_key[(int(mid), north)] = (got[1], got[-1])
    if terms.columns is not None:
        from_key.update(_stage_columns(terms, k, step_len, lon, lat, open_sea, sl))
    out = {}
    for (mid, role), (f, okf) in from_key.items():
        out[f"field:{mid}:{role}"] = f
        out[f"field_ok:{mid}:{role}"] = okf
    return out


def stage_terms(terms: VelocityTerms, k: int, lon, lat, z, U, V, ok, mask, step_len: float,
                time_dir: float, *, sl: Optional[slice] = None):
    """The aux, term and guard steps of stage ``k`` (see the module docstring).

    Parameters
    ----------
    terms : VelocityTerms
    k : int
        The stage (0-based).
    lon, lat, z : float64 arrays of length ``n``
        The stage position (tracking frame) and depth (the state's depth in 2-D).
    U, V : float64 arrays of length ``n``
        The ocean velocity of the stage as the interpolation returns it
        (``time_dir·u``).
    ok : bool or uint8 array of length ``n``
        The ocean's verdict of the stage.
    mask : bool or uint8 array of length ``n``
        The stage's mask (the particles the integrator moves at this stage).
    step_len : float
        The length of the step (> 0, the step function's ``dt``).
    time_dir : float
        +1 or -1.
    sl : slice or None
        The particle slots of the arrays (a block of the fused twins): the
        per-particle arrays of ``terms`` (``age0``, ``status``, ``passive``,
        ``properties``) are read at ``sl``; None: the whole arrays.

    Returns
    -------
    (U_eff, V_eff, ok_eff)
        ``U``, ``V``, ``ok`` themselves when ``adds`` is empty; else new
        arrays of the same dtypes.
    """
    if not terms.adds:
        return U, V, ok
    c = terms.c
    if not 0 <= int(k) < len(c):
        raise ValueError(f"stage {k} of an integrator with {len(c)} stages (c = {c})")
    from kelp.numerics.stream_sampling import stage_guard, stage_inputs
    n = len(lon)
    t_k = float(stage_times(float(terms.t_start), float(step_len), float(time_dir), c)[k])
    c_k = c[k]
    U = np.ascontiguousarray(U, dtype=np.float64)
    V = np.ascontiguousarray(V, dtype=np.float64)
    ok = np.ascontiguousarray(ok)
    has_age0 = terms.age0 is not None
    age0 = _float(_part(terms.age0, sl)) if has_age0 else U
    # sel = mask & ok, age = age0 + c_k·step_len, u_base = time_dir·U (one pass)
    sel, age, u_base, v_base = stage_inputs(np.ascontiguousarray(mask), ok, age0, has_age0,
                                            c_k * float(step_len), U, V, float(time_dir))
    open_sea, own = sel, ()
    if terms.covered is not None:
        open_sea = sel & ~_part(terms.covered, sl)  # no wind and no waves below an ice shelf, but a tide
        own = {int(mid) for src in terms.active if hasattr(src, "sample") for mid, _r, _n in src.fields}
    if terms.status is None:
        status = np.ones(n, dtype=np.float64)
    else:
        status = _float(_part(terms.status, sl))
    lon = _float(lon)
    lat = _float(lat)
    z = _float(z)
    lon_geo, lat_geo = lon, lat
    if terms.needs_geo_pos and terms.angles is not None:
        lon_geo, lat_geo = _geographic(lon, lat, terms.angles)
    fields = _field_arrays(terms, k, t_k, lon, lat, z, sel, open_sea, n, sl, step_len)
    properties = {name: _float(_part(a, sl)) for name, a in terms.properties.items()}
    S_u = S_v = fail = None
    for driver, consts in zip(terms.adds, terms.constants):
        on = sel if terms.covered is None or driver.module_id in own else open_sea
        du, dv, f = driver(on, t=t_k, age=age, dt=float(step_len), time_dir=float(time_dir),
                           stage=int(k), c_stage=c_k, lon=lon, lat=lat, z=z, lon_geo=lon_geo,
                           lat_geo=lat_geo, u_base=u_base, v_base=v_base, status=status,
                           fields=fields, properties=properties, consts=consts)
        if terms.below_ice is not None and f.any():
            i = np.flatnonzero(f)
            i = i[terms.below_ice(lon[i], lat[i])]
            du[i] = dv[i] = 0.0
            f[i] = 0
        if terms.stops is not None and f.any():
            terms.stops.note(terms, driver.module_id, f, fields, lon, lat, sl)
        if S_u is None:
            S_u, S_v, fail = du, dv, f
        else:
            S_u = S_u + du
            S_v = S_v + dv
            fail = fail | f
    # U_eff = select(S == 0, U, U + S), ok_eff = ok cleared where fail != 0 (one pass)
    return stage_guard(U, V, ok, S_u, S_v, np.ascontiguousarray(fail),
                       np.zeros(1, dtype=ok.dtype)[0])


def stage_field_lock(terms, k: int, lon, lat, z, mask, step_len: float, time_dir: float, *,
                     sl: Optional[slice] = None, hint: Optional[np.ndarray] = None):
    """The lock of kind ``field`` at stage ``k``: the ice of the stage (with the thickness
    where the stream's records hold one) and the kernel's ``alpha``.

    Runs for the particles of ``mask`` whose step-start status is one of the kernel's
    (``terms.in_statuses``), whatever the ocean's verdict of the stage.

    Parameters
    ----------
    terms : FieldLockTerms
        The lock of the step (:class:`kelp.numerics.ice_drift.FieldLockTerms`).
    k : int
        The stage (0-based).
    lon, lat, z : float64 arrays of length ``n``
        The stage position (tracking frame) and depth.
    mask : bool or uint8 array of length ``n``
        The stage's mask.
    step_len : float
        The length of the step (> 0).
    time_dir : float
        +1 or -1.
    sl : slice or None
        The particle slots of the arrays (a block of the fused twins): the
        per-particle arrays of ``terms`` are read at ``sl`` and the particle
        ids start at ``pid_offset + sl.start``; None: the whole arrays.
    hint : int array or None
        ``LockTerms.hint``, read on a mesh with velocities on the cell sides.

    Returns
    -------
    (alpha, U_lk, V_lk, ok_lock)
        ``alpha`` in ``[0, 1]`` (0 where no lock velocity exists), the ice
        velocity ``time_dir·masked_uv`` and its verdict (uint8, a containing
        element was found); all 0 for the other particles.
    """
    from kelp.numerics import ice_drift as _ice
    c = terms.c
    if not 0 <= int(k) < len(c):
        raise ValueError(f"stage {k} of an integrator with {len(c)} stages (c = {c})")
    t_k = float(stage_times(float(terms.t_start), float(step_len), float(time_dir), c)[k])
    lon = _float(lon)
    lat = _float(lat)
    mesh, rec = terms.mesh, terms.records
    has_thick = rec.thick is not None
    in_statuses = np.ascontiguousarray(_part(terms.in_statuses, sl))
    if mesh.sides is not None:
        from kelp.numerics.side_ice import side_ice
        sel = np.asarray(mask, dtype=bool) & (in_statuses != 0)
        ice = side_ice(mesh, rec, t_k, float(time_dir), lon, lat, sel, hint=hint)
        U_lk, V_lk, ok_lock = ice.u, ice.v, ice.found.astype(np.uint8)
        conc, conc_ok, uv_ok, thick, thick_ok = (
            _float(x) for x in (ice.conc, ice.conc_ok, ice.uv_ok, ice.thick, ice.thick_ok))
    else:
        (sel, U_lk, V_lk, ok_lock, conc, conc_ok, uv_ok, thick,
         thick_ok) = _ice._stream_masked_stage(
            np.ascontiguousarray(mask), in_statuses,
            lon, lat, t_k, float(time_dir), *_ice._mesh_gh_args(mesh),
            mesh.node_to_elems_count, mesh.node_to_elems,
            mesh.elem_nodes, mesh.nodes_lon, mesh.nodes_lat,
            _ice._require_node_xyz(mesh), _ice._anchor_exact(mesh),
            rec.times, rec.u, rec.v, rec.conc, rec.thick if has_thick else rec.conc, has_thick,
            bool(rec.thick_is_volume), float(rec.scale), float(rec.floor),
            float(rec.band), float(mesh.r_earth))
    alpha = terms.lock.stage(
        sel, int(k), t_k, float(c[k]), dt=float(step_len), time_dir=float(time_dir),
        g=int(terms.g), status=_float(_part(terms.status, sl)),
        reason=_float(_part(terms.reason, sl)), lon=lon, lat=lat, z=_float(z),
        lock_conc=conc, lock_conc_ok=conc_ok, lock_uv_ok=uv_ok,
        pid_offset=int(terms.pid_offset) + (0 if sl is None else int(sl.start)),
        release_g=np.ascontiguousarray(_part(terms.release_g, sl)), real_id=int(terms.real_id),
        properties=tuple(_float(_part(a, sl)) for a in terms.properties),
        lock_thick=thick if has_thick else None, lock_thick_ok=thick_ok if has_thick else None)
    return alpha, U_lk, V_lk, ok_lock
