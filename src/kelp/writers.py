"""Trajectory output writers with streaming and restart support.

Supports two backends (auto-detected from file extension):

* ``.nc``   → NetCDF4  (single file, zlib compression)
* ``.zarr`` → Zarr v3  (directory store, chunked arrays)

Both backends write the same schema — trajectory output **format 2**
(release 1.0; described in ``docs/io_and_time/output.md`` §5) — through the same
public API, with identical attributes.

Format 2 schema::

    Global attributes: Conventions = "CF-1.8", featureType = "trajectory",
        kelp_output_format = 2 (int32), history, plus the run metadata.

    Dimensions:   trajectory (P, fixed), time (records; NetCDF unlimited,
                  Zarr resizable)

    Coordinate variables:
        trajectory(trajectory)   int32    particle ID, cf_role = "trajectory_id"
                                          (global IDs: particle_offset + i)
        time(time)               float64  time at the end of the recorded step,
                                          seconds; units "seconds since <epoch>"
                                          + calendar (standard_name/axis set)
                                          when the forcing has an epoch, else
                                          units "seconds" + time_origin

    Per record, dims (trajectory, time):
        lon     float64  degrees_east,  standard_name longitude, fill NaN
        lat     float64  degrees_north, standard_name latitude,  fill NaN
        z       float64  m, standard_name depth, positive down,   fill NaN
        status  int32    ParticleStatus flags, coordinates "lat lon z"
      lazily created on first use, then written at EVERY record (the fill
      when a record does not carry it):
        vel_u, vel_v  float64  m s-1, fill NaN (created when a record has u,
                               or up front by ``declare_velocity`` — every
                               run_single_realization output has them)
        vel_w         float64  m s-1, depth rate positive down, fill NaN
                               (created when a record has w, or by
                               ``declare_velocity(w=True)`` in a 3-D run:
                               no vel_w in 2-D)
        failure_reason int8    FailureReason flags, 0 (none) when absent,
                               coordinates "lat lon z"
        <sampled>     float64  fill NaN, coordinates "lat lon z", comment
      created up front by ``declare_properties`` (before the first record),
      then written at EVERY record like a sampled field:
        <property>    float64  a module property: units, standard_name,
                               long_name of its spec, comment "per-particle
                               module property", coordinates "lat lon z",
                               fill NaN

    Per particle, dims (trajectory,), written by ``write_release``:
        release_lon, release_lat  float64  geographic release position
        release_z                 float64  release depth [m, positive down]
        release_time              float64  instant the particle starts moving
                                           (units/calendar of ``time``)

    Restart block (created by the FIRST checkpoint, overwritten by later
    ones; a file without checkpoints has no ``restart_*`` variables):
        restart_valid                int32 scalar (0 = none/interrupted,
                                     1 = valid; created and written 0 FIRST)
        restart_lon/lat/z(trajectory)          float64
        restart_status(trajectory)             int32
        restart_nearest_node(trajectory)       int32
        restart_step_i, restart_file_idx       int32 scalars
      optional, when the state carries them:
        restart_failure_reason, restart_release_step, restart_elem,
        restart_release_lon/lat/z, restart_wet_streak
      then one restart_extra_<name>(trajectory) per module property of
      ``state.extras`` (``kelp.core.properties``), in its own dtype and in
      name order; ``restart_optional`` lists every optional array present

Record precision: ``TrajectoryWriter(..., float32=True)`` (config
``numerics.output_float32``) writes the per-record float variables (``lon``,
``lat``, ``z``, ``vel_u``, ``vel_v``, ``vel_w``, every sampled field and every
module property) as float32 — each value is ``numpy.float32`` of the float64
value the run computed — and adds the global attribute ``output_float32 = 1``.  ``time``,
the ``release_*`` variables and the restart block stay float64, chunk shapes
are the float64 ones.  Without the flag every store is float64 as listed
above.

A store is continued after a checkpoint with ``TrajectoryWriter.reopen``
(records past the checkpoint dropped, the writer state restored) and put on
disk mid-run with ``TrajectoryWriter.flush``.  The standalone restart of
:func:`write_restart_file` may carry the resume attributes
``restart_run_record``, ``restart_n_records``, ``restart_sim_time``,
``restart_t_g0`` and, set by :func:`mark_restart_complete`,
``restart_run_complete``.

Known CF deviation: CF wants an unlimited dimension outermost; ``time`` is
the inner dimension so each track is contiguous per particle.  Files without
``kelp_output_format`` are format 1 (record dimension ``obs``, no epoch);
:func:`load_trajectories` and :func:`load_restart` read both.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numbers
import os

import numpy as np

from .core.particles import (MODULE_STATUSES, ParticleState, ParticleStatus, StatusReason,
                             failure_reason_to_string, status_to_string)
from .core.properties import (CORE_RESTART_NAMES, NC_FILL, PROPERTY_DTYPES,
                              RESTART_EXTRA_PREFIX, Extras, PropertySpec,
                              restart_variable)


#: Trajectory output format written by this module (global attribute
#: ``kelp_output_format``).  Files without the attribute are format 1.
OUTPUT_FORMAT = 2

# Variable names that the trajectory schema owns; sampled fields may not
# reuse them (nor the ``restart_`` checkpoint prefix).  Guarded in
# ``_ensure_sampled_vars`` so a colliding dataset variable fails loudly
# rather than silently clobbering schema data.
_RESERVED_VAR_NAMES = frozenset({
    "lon", "lat", "z", "time", "status", "trajectory", "obs",
    "_scalar",  # zarr restart-scalar dim name (defensive)
    "vel_u", "vel_v", "vel_w", "failure_reason",
    "release_lon", "release_lat", "release_z", "release_time",
})

#: the per-record float variables written as float32 under
#: ``TrajectoryWriter(..., float32=True)`` (plus every sampled field and
#: every module property)
_FLOAT32_RECORD_VARS = ("lon", "lat", "z", "vel_u", "vel_v", "vel_w")

#: per-particle release variables (format 2), dims ``(trajectory,)``
_RELEASE_NAMES = ("release_lon", "release_lat", "release_z", "release_time")

# ---------------------------------------------------------------------------
# Format-2 attribute tables (spec §4, §6, §8) — shared by both backends
# ---------------------------------------------------------------------------

_POS_ATTRS = {
    "lon": {"standard_name": "longitude", "long_name": "longitude",
            "units": "degrees_east"},
    "lat": {"standard_name": "latitude", "long_name": "latitude",
            "units": "degrees_north"},
    "z": {"standard_name": "depth", "long_name": "depth below the surface",
          "units": "m", "positive": "down"},
}
_VEL_COMMENT = ("flow velocity (the same sign in forward and backward runs) "
                "that the integrator evaluated for the step ending at this "
                "record, at the step's start position and time (rk45: at its "
                "end); NaN unless the particle was ALIVE through the step")


def _mobile_comment(comment: str) -> str:
    """The comment of ``vel_u`` and ``vel_v`` in a run that declares SURFACED (a
    surfaced particle drifts with the flow; ``vel_w`` keeps the ALIVE text)."""
    return comment.replace("was ALIVE through the step", "was ALIVE or SURFACED through the step")


_VEL_COMMENT_MOBILE = _mobile_comment(_VEL_COMMENT)
_VEL_ATTRS = {
    "vel_u": {"long_name": "eastward flow velocity at the particle "
                           "(geographic)",
              "units": "m s-1", "comment": _VEL_COMMENT},
    "vel_v": {"long_name": "northward flow velocity at the particle "
                           "(geographic)",
              "units": "m s-1", "comment": _VEL_COMMENT},
    "vel_w": {"long_name": "vertical flow velocity at the particle, positive "
                           "down (sigma meshes: the dia-sigma flux)",
              "units": "m s-1", "comment": _VEL_COMMENT},
}


def _vel_attrs(long_names):
    """:data:`_VEL_ATTRS` with the ``long_names`` of a run whose modules change what a
    velocity holds; the comment of ``vel_u`` / ``vel_v`` then no longer says "flow"."""
    out = {name: dict(attrs) for name, attrs in _VEL_ATTRS.items()}
    for name, text in (long_names or {}).items():
        out[name]["long_name"] = text
        if name != "vel_w":
            out[name]["comment"] = _VEL_COMMENT.replace("flow velocity", "velocity", 1)
    return out


_REL_ATTRS = {
    "release_lon": {"long_name": "release longitude", "units": "degrees_east"},
    "release_lat": {"long_name": "release latitude", "units": "degrees_north"},
    "release_z": {"long_name": "release depth, positive down", "units": "m"},
    "release_time": {"long_name": "instant the particle starts moving"},
}
_COORDS = "lat lon z"
_SAMPLED_COMMENT = ("forcing field at the particle position and record time "
                    "(discrete mode: the forcing record at the end of the "
                    "step; interpolated mode: blended to the record time; "
                    "at the end of the forcing, both modes: the "
                    "start-of-step field)")
_STATUS_ATTRS = {
    "long_name": "particle status",
    "flag_meanings": "alive beached outside not_released",
    "coordinates": _COORDS,
}
_STATUS_FLAGS = (int(ParticleStatus.ALIVE), int(ParticleStatus.BEACHED),
                 int(ParticleStatus.OUTSIDE), int(ParticleStatus.NOT_RELEASED))
_STATUS_FLAGS_EXPIRY = _STATUS_FLAGS + (
    int(ParticleStatus.EXPIRED),
)
_STATUS_MEANINGS_EXPIRY = "alive beached outside not_released expired"


def _checked_status_codes(codes) -> Tuple[int, ...]:
    """The status codes of a store's flags: a sorted tuple of unique ParticleStatus codes holding 1-4.
    Refused (ValueError): a bool or numpy.bool_, a value that is not an integer, a code that is not a
    ParticleStatus value, codes without one of 1-4."""
    members = sorted(int(m) for m in ParticleStatus)
    out = set()
    for v in codes:     # read once: a generator is fine
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, numbers.Integral):
            raise ValueError(
                f"declare_statuses: the status codes must be integers, got {v!r} "
                f"(allowed: {members})")
        k = int(v)
        if k not in members:
            raise ValueError(
                f"declare_statuses: {k} is not a ParticleStatus code (allowed: {members})")
        out.add(k)
    missing = [k for k in _STATUS_FLAGS if k not in out]
    if missing:
        raise ValueError(
            "declare_statuses: the status codes must hold "
            + ", ".join(f"{status_to_string(k)} ({k})" for k in _STATUS_FLAGS)
            + "; missing: " + ", ".join(str(k) for k in missing))
    return tuple(sorted(out))


def _failure_flag_values():
    from .core.particles import FailureReason
    return (int(FailureReason.NONE), int(FailureReason.INTERPOLATION_FAILED),
            int(FailureReason.OUT_OF_BOUNDS), int(FailureReason.SURFACE_HIT),
            int(FailureReason.BOTTOM_HIT))


_FAILURE_ATTRS = {
    "long_name": "particle failure reason",
    "flag_meanings": ("none interpolation_failed out_of_bounds "
                      "surface_hit bottom_hit"),
    "coordinates": _COORDS,
}


#: ``long_name`` of ``failure_reason`` in a run whose modules declare a status 6-8: a
#: particle that settled or surfaced has a reason and no failure.
_STATUS_REASON_LONG_NAME = "reason of the particle's status"


def _reason_long_name(status_codes) -> str:
    """The ``long_name`` of ``failure_reason`` for the declared status codes."""
    module = any(int(k) in MODULE_STATUSES for k in status_codes or ())
    return _STATUS_REASON_LONG_NAME if module else _FAILURE_ATTRS["long_name"]


def _checked_reason_codes(codes) -> Tuple[int, ...]:
    """The reason codes of a store's ``failure_reason`` flags: a sorted tuple of
    unique StatusReason codes holding 0-4.  Refused (ValueError): a bool or
    numpy.bool_, a value that is not an integer, a code that is not a
    StatusReason value, codes without one of 0-4."""
    members = sorted(int(m) for m in StatusReason)
    out = set()
    for v in codes:     # read once: a generator is fine
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, numbers.Integral):
            raise ValueError(
                f"declare_reasons: the reason codes must be integers, got {v!r} "
                f"(allowed: {members})")
        k = int(v)
        if k not in members:
            raise ValueError(
                f"declare_reasons: {k} is not a StatusReason code (allowed: {members})")
        out.add(k)
    base = _failure_flag_values()
    missing = [k for k in base if k not in out]
    if missing:
        raise ValueError(
            "declare_reasons: the reason codes must hold "
            + ", ".join(f"{failure_reason_to_string(k)} ({k})" for k in base)
            + "; missing: " + ", ".join(str(k) for k in missing))
    return tuple(sorted(out))


def _reason_flags(codes):
    """``(flag_values, flag_meanings)`` of ``failure_reason``: the declared
    codes (None: 0-4 with the meanings of earlier versions)."""
    if codes is None:
        return _failure_flag_values(), _FAILURE_ATTRS["flag_meanings"]
    return tuple(codes), " ".join(failure_reason_to_string(k) for k in codes)


def _time_attrs(units, calendar=None, origin_note=None, cycle_period=None):
    """Attributes of ``time`` (spec §4); CF time attributes only with an epoch."""
    a = {"long_name": "time at the end of the recorded step", "units": units}
    if " since " in units:
        a.update(standard_name="time", axis="T")
        if calendar:
            a["calendar"] = calendar
    if origin_note:
        a["time_origin"] = origin_note
    if cycle_period is not None:
        a["forcing_cycle_period"] = float(cycle_period)
        a["comment"] = ("on_exhausted=cycle: time is the run clock; the "
                        "forcing repeats with forcing_cycle_period seconds")
    return a


def _release_time_attrs(units, calendar=None, origin_note=None):
    """Attributes of ``release_time``: the units, calendar and (no epoch)
    origin note of ``time``."""
    a = dict(_REL_ATTRS["release_time"])
    a["units"] = units
    if calendar and " since " in units:
        a["calendar"] = calendar
    if origin_note:
        a["time_origin"] = origin_note
    return a


_PROPERTY_COMMENT = "per-particle module property"


def _property_attrs(spec) -> dict:
    """Attributes of a module-property variable: ``units``,
    ``standard_name`` and ``long_name`` of the spec when set (in that
    order), then ``comment`` and ``coordinates``, then, for a spec with
    ``flags`` (an integer property), ``flag_values`` (a list of int, JSON-safe;
    the NetCDF backend stores it in the variable's dtype) and
    ``flag_meanings`` (space-joined)."""
    a = {}
    for k in ("units", "standard_name", "long_name"):
        v = getattr(spec, k)
        if v is not None:
            a[k] = v
    a["comment"] = _PROPERTY_COMMENT
    a["coordinates"] = _COORDS
    if getattr(spec, "flags", None) is not None:
        a["flag_values"] = [int(v) for v, _m in spec.flags]
        a["flag_meanings"] = " ".join(m for _v, m in spec.flags)
    return a


#: the dtypes of a module property written per record: the two floats (NaN where a record has
#: no value) and the integers of NC_FILL (their fill there)
_RECORD_PROPERTY_DTYPES = ("float64", "float32") + tuple(NC_FILL)



def _checked_property_specs(specs) -> tuple:
    """The specs of :meth:`TrajectoryWriter.declare_properties`, checked:
    each a :class:`PropertySpec` (``TypeError``) of dtype float64, float32,
    int8, uint8, int32 or int64, named outside the schema and the
    ``restart_`` prefix (``ValueError``)."""
    out = tuple(specs)
    for spec in out:
        if not isinstance(spec, PropertySpec):
            raise TypeError(
                f"declare_properties: {spec!r} is not a PropertySpec")
        if np.dtype(spec.dtype).name not in _RECORD_PROPERTY_DTYPES:
            raise ValueError(
                f"declare_properties: property '{spec.name}' has the dtype "
                f"{spec.dtype}; valid: {', '.join(_RECORD_PROPERTY_DTYPES)}")
        name = spec.name
        if name in _RESERVED_VAR_NAMES or name.startswith("restart_"):
            raise ValueError(
                f"sampled variable name '{name}' is reserved in "
                "trajectory output — rename the dataset variable")
    return out


def _summary_attrs(spec) -> dict:
    """Attributes of a per-trajectory (1-D) module-property variable:
    ``units``, ``standard_name`` and ``long_name`` of the spec when set (in
    that order), ``comment`` (the spec's, else the default property
    comment), then ``flag_values`` (an array of the property's dtype) and
    ``flag_meanings`` when the spec has ``flags``.  No ``coordinates``: the
    variable has no record dimension."""
    a = {}
    for k in ("units", "standard_name", "long_name"):
        v = getattr(spec, k)
        if v is not None:
            a[k] = v
    a["comment"] = spec.comment if spec.comment is not None else _PROPERTY_COMMENT
    if spec.flags is not None:
        a["flag_values"] = np.array([int(v) for v, _m in spec.flags],
                                    dtype=np.dtype(spec.dtype))
        a["flag_meanings"] = " ".join(m for _v, m in spec.flags)
    return a


def _checked_summary_specs(specs) -> tuple:
    """The specs of :meth:`TrajectoryWriter.declare_summaries`, checked:
    each a :class:`PropertySpec` (``TypeError``) of scope ``"trajectory"``
    and a dtype of ``PROPERTY_DTYPES``, named outside the schema and the
    ``restart_`` prefix (``ValueError``)."""
    out = tuple(specs)
    for spec in out:
        if not isinstance(spec, PropertySpec):
            raise TypeError(
                f"declare_summaries: {spec!r} is not a PropertySpec")
        if spec.scope != "trajectory":
            raise ValueError(
                f"declare_summaries: property '{spec.name}' has the scope "
                f"{spec.scope!r}; only properties of scope 'trajectory' are "
                "written as one value per trajectory")
        if spec.dtype not in PROPERTY_DTYPES:
            raise ValueError(
                f"declare_summaries: property '{spec.name}' has the dtype "
                f"{spec.dtype}; valid: {', '.join(PROPERTY_DTYPES)}")
        name = spec.name
        if name in _RESERVED_VAR_NAMES or name.startswith("restart_"):
            raise ValueError(
                f"declare_summaries: the name '{name}' is reserved in the "
                "trajectory output")
    return out


def _checked_summary_values(values, declared, n) -> dict:
    """The arrays of :meth:`TrajectoryWriter.write_summaries`: each name
    declared (``declared``: name -> dtype), each array ``(n,)`` of that
    dtype; ``ValueError`` before anything is written."""
    out = {}
    for name, arr in values.items():
        if name not in declared:
            raise ValueError(
                f"write_summaries: {name!r} is not a declared summary; "
                "declare it with declare_summaries first")
        a = np.asarray(arr)
        if a.shape != (int(n),):
            raise ValueError(
                f"write_summaries: {name} has the shape {a.shape}; the store "
                f"holds {int(n)} trajectories")
        if a.dtype != np.dtype(declared[name]):
            raise ValueError(
                f"write_summaries: {name} is given as {a.dtype}, declared "
                f"{np.dtype(declared[name])}")
        out[name] = a
    return out


def _missing_property_refusal(path, n, name) -> ValueError:
    """A store that holds records and lacks a declared property."""
    return ValueError(
        f"cannot continue {path}: the store holds {n} records and no "
        f"variable '{name}'; it was written by a run that did not write "
        "this property (another version of KELP, or the property not "
        "written); valid: start the run again in a new output folder")


def _sampled_attrs(user_attrs):
    """Attributes of a sampled-field variable: the caller's (``units``,
    ``long_name``, …; a caller's own ``comment`` wins) plus ``coordinates``."""
    a = {k: v for k, v in (user_attrs or {}).items() if v is not None}
    a.setdefault("comment", _SAMPLED_COMMENT)
    a["coordinates"] = _COORDS
    return a


def _check_length(name, arr, n):
    """``ValueError`` (message names ``length``) unless ``arr`` is ``(n,)``."""
    a = np.asarray(arr)
    if a.ndim != 1 or a.shape[0] != n:
        got = a.shape[0] if a.ndim == 1 else f"shape {a.shape}"
        raise ValueError(
            f"{name}: length {got} differs from the particle count {n} — "
            "slice a state with ParticleState.subset, never field by field")
    return a


def _check_record(state, sampled, n):
    """Every per-particle array of a record is ``(n,)`` — checked BEFORE any
    buffering or writing (zarr truncates a longer assignment silently; review
    2026-10-13)."""
    for name in ("lon", "lat", "z", "status"):
        _check_length(f"append: {name}", getattr(state, name), n)
    for name in ("u", "v", "w", "failure_reason"):
        a = getattr(state, name, None)
        if a is not None:
            _check_length(f"append: {name}", a, n)
    for name, vals in (sampled or {}).items():
        _check_length(f"append: sampled {name}", vals, n)


def _check_checkpoint(state, wet_streak, release_step, n):
    """Every per-particle array of a checkpoint is ``(n,)`` — checked BEFORE
    the validity flag is cleared, so a bad call leaves the previous
    checkpoint valid (review 2026-10-13)."""
    for name in ("lon", "lat", "z", "status", "nearest_node"):
        _check_length(f"write_checkpoint: {name}", getattr(state, name), n)
    _check_release_triplet(state, "write_checkpoint")
    for name in ("failure_reason", "elem", "release_lon", "release_lat",
                 "release_z"):
        a = getattr(state, name, None)
        if a is not None:
            _check_length(f"write_checkpoint: {name}", a, n)
    for name, a in (("release_step", release_step),
                    ("wet_streak", wet_streak)):
        if a is not None:
            _check_length(f"write_checkpoint: {name}", a, n)
    for name, a in state.extras.items():
        _check_length(f"write_checkpoint: property {name!r}", a, n)
    _check_extra_kinds(state, "write_checkpoint")


def _check_extra_kinds(state, where):
    """Refuse a module property whose dtype is not one of
    ``PROPERTY_DTYPES`` (reachable only by assigning ``extras`` after the
    state was built), before anything is written."""
    for name, a in _module_extras(state):
        if a.dtype.name not in PROPERTY_DTYPES:
            raise ValueError(
                f"{where}: property {name!r} has the dtype {a.dtype}; a "
                f"property is one of {', '.join(PROPERTY_DTYPES)}")


def _check_release_triplet(state, where):
    """``release_lon/lat/z`` are set together or not at all — a checkpoint
    stores and lists them as one unit (round 2 review)."""
    have = [getattr(state, k, None) is not None
            for k in ("release_lon", "release_lat", "release_z")]
    if any(have) and not all(have):
        raise ValueError(
            f"{where}: release_lon, release_lat and release_z must be set "
            "together (or all be None)")


_INT32 = np.iinfo(np.int32)


def _check_trajectory_ids(ids):
    """Integral values inside int32 (the ``trajectory`` variable's type)."""
    a = np.asarray(ids)
    if a.size and not np.issubdtype(a.dtype, np.integer):
        if not np.all(np.isfinite(a)) or np.any(np.mod(a, 1) != 0):
            raise ValueError("trajectory IDs must be integers")
    if a.size and (a.min() < _INT32.min or a.max() > _INT32.max):
        raise ValueError(
            f"trajectory IDs {a.min()}..{a.max()} exceed int32 (the type of "
            "the trajectory variable): particle_offset + particle count must "
            f"stay <= {_INT32.max}")
    return a.astype(np.int32)


#: optional per-particle restart arrays; a checkpoint lists the ones it wrote
#: in the ``restart_optional`` attribute so a rewrite never leaves a stale one
_RESTART_OPTIONAL = ("restart_failure_reason", "restart_release_step",
                     "restart_elem", "restart_release_lon",
                     "restart_release_lat", "restart_release_z",
                     "restart_wet_streak")
_RESTART_ROTATION = ("restart_rotation_alpha", "restart_rotation_beta",
                     "restart_rotation_gamma")


#: the ``(trajectory, time)`` variables of the schema; any other such
#: variable (outside the ``restart_`` prefix) is a sampled field or a module
#: property
_REC_SCHEMA = frozenset({"lon", "lat", "z", "status", "vel_u", "vel_v",
                         "vel_w", "failure_reason"})

#: particle block of the NetCDF truncated copy
_COPY_BLOCK = 65_536


def _fsync_file(path: str) -> None:
    """Flush a closed file's data to the storage device."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _remove_quietly(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


def _copy(a):
    """A copy of a record array in its own dtype (the float64 path)."""
    return a.copy()


def _copy_f4(a):
    """A float32 copy of a record array: NumPy's round to nearest of each
    float64 value, NaN kept."""
    return np.asarray(a).astype(np.float32)


def _as_f4(a):
    """``a`` as float32 (cast once; a float32 array is returned as is)."""
    return np.asarray(a).astype(np.float32, copy=False)


def _check_reopen(path, info, n, run_record, last_time, n_particles, *,
                  rec_dtype="f8", properties=()):
    """Refusals of :meth:`TrajectoryWriter.reopen`, checked before any byte
    of the store is written.

    ``info`` describes the store: ``format`` (``kelp_output_format`` or
    ``None``), ``run_record`` (``kelp_run_record`` or ``None``), ``n_traj``
    (the ``trajectory`` size), ``lengths`` (``[(name, records)]`` of ``time``
    and every ``(trajectory, time)`` variable), ``time_at`` (index -> the
    stored ``time`` value), ``chunks`` (a chunk-shape mismatch message or
    ``None``) and ``lon_dtype`` (the dtype of the stored ``lon``).
    ``rec_dtype`` is the writer's record dtype (``"f8"`` / ``"f4"``): a store
    whose ``lon`` has another dtype is refused.  ``properties`` are the names
    of the module properties the run writes: a store continued with records
    (``n > 0``) whose ``(trajectory, time)`` variables (``info["rec_names"]``)
    lack one is refused here, before the truncation to ``n`` records.
    """
    where = f"cannot reopen {path}:"
    fmt = info["format"]
    if fmt is None or int(fmt) != OUTPUT_FORMAT:
        raise ValueError(
            f"{where} kelp_output_format is {fmt!r}; a store is reopened only "
            f"in output format {OUTPUT_FORMAT}")
    found = info["run_record"]
    if found is None:
        raise ValueError(
            f"{where} the global attribute kelp_run_record is absent — a "
            "store written outside resume mode, by another run")
    if str(found) != str(run_record):
        raise ValueError(
            f"{where} kelp_run_record differs from this run's — written by "
            "another run")
    if int(info["n_traj"]) != int(n_particles):
        raise ValueError(
            f"{where} the trajectory dimension holds {info['n_traj']} "
            f"particles, the run {n_particles}")
    stored, want = np.dtype(info["lon_dtype"]), np.dtype(rec_dtype)
    if stored != want:
        raise ValueError(
            f"{where} lon is stored as {stored.name}, this writer writes "
            f"{want.name} (numerics.output_float32); a store is continued "
            "only with the precision it was written with")
    if info["chunks"] is not None:
        raise ValueError(f"{where} {info['chunks']}")
    name, m = min(info["lengths"], key=lambda x: x[1])
    if m < n:
        raise ValueError(
            f"{where} {name} holds {m} records, the checkpoint needs {n}")
    if n > 0:
        t = np.float64(info["time_at"](n - 1))
        if last_time is None:
            raise ValueError(
                f"{where} time[{n - 1}] = {float(t)!r} and the checkpoint "
                "gives no last record time — the record clock differs")
        lt = np.float64(last_time)
        if t.tobytes() != lt.tobytes():
            raise ValueError(
                f"{where} time[{n - 1}] = {float(t)!r}, the checkpoint's "
                f"last record time {float(lt)!r} — the record clock differs")
        missing = [p for p in properties if p not in info["rec_names"]]
        if missing:
            raise _missing_property_refusal(path, dict(info["lengths"])["time"],
                                            missing[0])


def _time_units_of(attrs) -> tuple:
    """``(units, calendar, origin note)`` from the attributes of ``time``."""
    return (str(attrs.get("units", "seconds")), attrs.get("calendar"),
            attrs.get("time_origin"))


def _restart_optional_present(state, release_step, wet_streak):
    """Names of the optional restart arrays this checkpoint writes."""
    names = []
    if state.failure_reason is not None:
        names.append("restart_failure_reason")
    if release_step is not None:
        names.append("restart_release_step")
    if state.elem is not None:
        names.append("restart_elem")
    if getattr(state, "release_lon", None) is not None:
        names += ["restart_release_lon", "restart_release_lat",
                  "restart_release_z"]
    if wet_streak is not None:
        names.append("restart_wet_streak")
    names += [restart_variable(name) for name, _ in _module_extras(state)]
    return names


def _module_extras(state):
    """``(name, array)`` of every module property of ``state.extras`` (the
    core properties, e.g. ``wet_streak``, excluded), in name order; written
    as ``restart_extra_<name>`` after every 1.3.0 restart array."""
    return [(name, np.asarray(a)) for name, a in sorted(state.extras.items())
            if name not in CORE_RESTART_NAMES]


def _resolve_wet_streak(state, wet_streak):
    """The beaching streak a checkpoint writes: the ``wet_streak`` keyword
    when given (it wins, the rule of ``release_step``), else
    ``state.extras["wet_streak"]``, else ``None``."""
    return wet_streak if wet_streak is not None else state.extras.get("wet_streak")


def _check_extra_dtypes(state, existing_dtype):
    """Refuse a module property whose restart variable already exists with
    another dtype (``existing_dtype(name)`` gives the stored dtype or
    ``None``) — before the validity flag is cleared, never a silent cast."""
    for name, a in _module_extras(state):
        old = existing_dtype(restart_variable(name))
        if old is not None and np.dtype(old) != a.dtype:
            raise ValueError(
                f"write_checkpoint: property {name!r} is given as {a.dtype}, "
                f"the store holds {restart_variable(name)} as {np.dtype(old)}; "
                "a property keeps its dtype for the whole run")


# ---------------------------------------------------------------------------
# Backend: NetCDF4
# ---------------------------------------------------------------------------

class _NetCDF4Backend:
    """NetCDF4 streaming backend."""

    def __init__(self, path: str, n_particles: int, metadata: Optional[dict],
                 sample_var_attrs: Optional[dict] = None,
                 flush_every: int = 0, float32: bool = False):
        self._path = path
        self._np = n_particles
        self._meta = metadata
        # dtype of the per-record float variables (_FLOAT32_RECORD_VARS and
        # the sampled fields); time, release and restart stay "f8"
        self._f32 = bool(float32)
        self._rec_dtype = "f4" if self._f32 else "f8"
        self._ds = None
        self._is_open = False      # guards append/checkpoint against misuse
        self._obs_idx = 0
        self._has_uv = False   # vel_u/vel_v created?
        self._has_w = False    # vel_w created? (independent: none in 2-D)
        self._vel_attrs = _VEL_ATTRS
        self._surfaced_declared = False   # SURFACED among the status flags?
        self._reason_codes = None         # failure_reason flags (None: 0-4)
        self._status_codes = None         # declared status codes (None: no module status)
        self._sample_attrs = dict(sample_var_attrs or {})
        self._sampled_names = []  # sampled-field variables created so far
        self._int_fill = {}       # integer record properties -> their fill
        # (units, calendar, origin note) of `time`
        self._time_units = ("seconds", None, None)
        # Buffered/close-reopen mode (>0): accumulate this many record points
        # in RAM, then open the file in append mode, write the batch, and
        # close it again — so the on-disk file holds no HDF5 lock between
        # flushes and another process can read it mid-run.  0 = the original
        # behaviour: keep the file open and ``sync()`` after every append
        # (byte-identical output either way).
        self._flush_every = int(flush_every or 0)
        self._buf = []  # list of buffered record tuples (see append())
        self._opened_here = False  # did _begin_write open the ds itself?
        self._summaries = {}  # per-trajectory variables declared: name -> dtype

    def open(self):
        import netCDF4 as nc4
        ds = nc4.Dataset(self._path, "w", format="NETCDF4")

        ds.createDimension("trajectory", self._np)
        ds.createDimension("time", None)

        traj_var = ds.createVariable("trajectory", "i4", ("trajectory",))
        traj_var.cf_role = "trajectory_id"
        traj_var.long_name = "particle ID"
        traj_var[:] = np.arange(self._np, dtype=np.int32)

        time_var = ds.createVariable("time", "f8", ("time",))
        for k, val in _time_attrs("seconds").items():
            time_var.setncattr(k, val)

        for name in ("lon", "lat", "z"):
            v = ds.createVariable(name, self._rec_dtype, ("trajectory", "time"),
                                  zlib=True, complevel=4, fill_value=np.nan)
            for k, val in _POS_ATTRS[name].items():
                v.setncattr(k, val)

        sv = ds.createVariable("status", "i4", ("trajectory", "time"),
                               zlib=True, complevel=4)
        sv.long_name = _STATUS_ATTRS["long_name"]
        sv.flag_values = np.array(_STATUS_FLAGS, dtype=np.int32)
        sv.flag_meanings = _STATUS_ATTRS["flag_meanings"]
        sv.coordinates = _STATUS_ATTRS["coordinates"]

        ds.Conventions = "CF-1.8"
        ds.featureType = "trajectory"
        ds.setncattr("kelp_output_format", np.int32(OUTPUT_FORMAT))
        ds.history = "Created by kelp TrajectoryWriter"
        if self._f32:
            ds.setncattr("output_float32", np.int32(1))
        if self._meta:
            for k, v in self._meta.items():
                ds.setncattr(str(k), v)

        ds.sync()
        # Reset per-file mutable state so a writer reused across open()s starts
        # the new file cleanly (fresh lazy-var / buffer state).
        self._obs_idx = 0
        self._has_uv = False
        self._has_w = False
        self._surfaced_declared = False
        self._reason_codes = None
        self._status_codes = None         # declared status codes (None: no module status)
        self._sampled_names = []
        self._int_fill = {}
        self._time_units = ("seconds", None, None)
        self._buf = []
        self._opened_here = False
        self._summaries = {}
        self._is_open = True
        if self._flush_every > 0:
            # Buffered mode: the schema now exists on disk; release the file
            # so it is readable until the first batch flush.
            ds.close()
            self._ds = None
        else:
            self._ds = ds

    def reopen(self, n, run_record, last_time, properties=()):
        """Reopen an existing file at ``n`` records (see
        :meth:`TrajectoryWriter.reopen`)."""
        import netCDF4 as nc4
        if not os.path.exists(self._path):
            raise ValueError(f"cannot reopen {self._path}: the path is missing")
        with nc4.Dataset(self._path, "r") as ds:
            names = ds.ncattrs()
            tvar = ds.variables["time"]
            tvar.set_auto_maskandscale(False)
            m = len(ds.dimensions["time"])
            info = {
                "format": (ds.getncattr("kelp_output_format")
                           if "kelp_output_format" in names else None),
                "run_record": (ds.getncattr("kelp_run_record")
                               if "kelp_run_record" in names else None),
                "n_traj": len(ds.dimensions["trajectory"]),
                "lengths": [("time", m)],
                "time_at": lambda i: tvar[i],
                "chunks": None,
                "lon_dtype": ds.variables["lon"].dtype,
            }
            rec = [k for k, v in ds.variables.items()
                   if v.dimensions == ("trajectory", "time")]
            info["rec_names"] = rec
            int_fill = {k: ds.variables[k].getncattr("_FillValue").item()
                        for k in rec if k not in _REC_SCHEMA
                        and not k.startswith("restart_")
                        and ds.variables[k].dtype.kind in "iu"
                        and "_FillValue" in ds.variables[k].ncattrs()}
            _check_reopen(self._path, info, n, run_record, last_time, self._np,
                          rec_dtype=self._rec_dtype, properties=properties)
            tattrs = {k: tvar.getncattr(k) for k in tvar.ncattrs()}
        # every check passed: from here on the file may change
        base = os.path.basename(self._path) + ".trunc"
        folder = os.path.dirname(os.path.abspath(self._path))
        for f in os.listdir(folder):
            if f.startswith(base):
                _remove_quietly(os.path.join(folder, f))
        if m > n:
            self._copy_truncate(n)
        self._obs_idx = n
        self._buf = []
        self._opened_here = False
        self._has_uv = "vel_u" in rec
        self._has_w = "vel_w" in rec
        self._surfaced_declared = False
        self._reason_codes = None
        self._status_codes = None         # declared status codes (None: no module status)
        self._sampled_names = [k for k in rec if k not in _REC_SCHEMA
                               and not k.startswith("restart_")]
        self._int_fill = int_fill
        self._time_units = _time_units_of(tattrs)
        self._summaries = {}
        self._ds = None if self._flush_every > 0 else nc4.Dataset(
            self._path, "a")
        self._is_open = True

    def _copy_truncate(self, n):
        """Replace the file by a copy holding its first ``n`` records.

        NetCDF-4 cannot shrink an unlimited dimension.  The copy keeps every
        dimension, variable (dtype, filters, chunking, fill value),
        attribute and global attribute; it is written to the sibling
        ``<path>.trunc<pid>``, closed, fsynced and renamed into place.  An
        interrupted copy leaves the original untouched.
        """
        import netCDF4 as nc4
        tmp = f"{self._path}.trunc{os.getpid()}"
        ok = False
        try:
            with nc4.Dataset(self._path, "r") as src, \
                    nc4.Dataset(tmp, "w", format=src.data_model) as dst:
                unlim = {k for k, d in src.dimensions.items()
                         if d.isunlimited()}
                for k, d in src.dimensions.items():
                    dst.createDimension(k, None if k in unlim else len(d))
                dst.setncatts({k: src.getncattr(k) for k in src.ncattrs()})
                for name, var in src.variables.items():
                    f = var.filters() or {}
                    kw = {"zlib": bool(f.get("zlib", False)),
                          "complevel": int(f.get("complevel", 0) or 0),
                          "shuffle": bool(f.get("shuffle", False)),
                          "fletcher32": bool(f.get("fletcher32", False))}
                    chunks = var.chunking()
                    if chunks != "contiguous":
                        kw["chunksizes"] = chunks
                    va = var.ncattrs()
                    fill = (var.getncattr("_FillValue") if "_FillValue" in va
                            else None)
                    out = dst.createVariable(name, var.dtype, var.dimensions,
                                             fill_value=fill, **kw)
                    out.setncatts({k: var.getncattr(k) for k in va
                                   if k != "_FillValue"})
                    var.set_auto_maskandscale(False)
                    out.set_auto_maskandscale(False)
                    dims = var.dimensions
                    if not dims:
                        out.assignValue(var.getValue())
                        continue
                    if n == 0 and any(d in unlim for d in dims):
                        continue
                    sl = [slice(0, n) if d in unlim else slice(None)
                          for d in dims]
                    if dims[0] in unlim:
                        out[tuple(sl)] = var[tuple(sl)]
                        continue
                    rows = len(src.dimensions[dims[0]])
                    for i0 in range(0, rows, _COPY_BLOCK):
                        blk = tuple([slice(i0, min(i0 + _COPY_BLOCK, rows))]
                                    + sl[1:])
                        out[blk] = var[blk]
            _fsync_file(tmp)
            os.replace(tmp, self._path)
            ok = True
        finally:
            if not ok:
                _remove_quietly(tmp)

    def flush(self):
        """Put every buffered record on disk (buffered mode: write the
        batch; streaming mode: ``sync``)."""
        if not self._is_open:
            raise RuntimeError(
                "TrajectoryWriter is not open — call open() or reopen() "
                "before flush().")
        if self._flush_every > 0:
            self._flush()
        elif self._ds is not None:
            self._ds.sync()

    def _create_vel_var(self, name):
        """One lazy velocity variable, NaN-filled: records written before it
        existed read NaN (HDF5 returns the fill for unwritten columns)."""
        v = self._ds.createVariable(name, self._rec_dtype,
                                    ("trajectory", "time"),
                                    zlib=True, complevel=4, fill_value=np.nan)
        for k, val in self._vel_attrs[name].items():
            v.setncattr(k, val)

    def _ensure_uv_vars(self):
        """Create ``vel_u``/``vel_v`` on first use."""
        if self._has_uv:
            return
        for name in ("vel_u", "vel_v"):
            if name not in self._ds.variables:
                self._create_vel_var(name)
                if self._surfaced_declared:
                    v = self._ds.variables[name]
                    v.setncattr("comment", _mobile_comment(v.getncattr("comment")))
        self._has_uv = True

    def _ensure_w_var(self):
        """Create ``vel_w`` on first use — only when a record carries ``w``
        (no ``vel_w`` in 2-D)."""
        if self._has_w:
            return
        if "vel_w" not in self._ds.variables:
            self._create_vel_var("vel_w")
        self._has_w = True

    def _ensure_failure_reason_var(self):
        """Create the optional ``failure_reason`` variable on first use.

        Lazy creation: only allocated if the user runs the integrator
        with ``state.failure_reason`` set.  TODO 2.6.  No ``_FillValue``
        attribute: a fill of 0 would mask every NONE code in xarray.
        """
        if "failure_reason" in self._ds.variables:
            return
        v = self._ds.createVariable(
            "failure_reason", "i1", ("trajectory", "time"),
            zlib=True, complevel=4,
        )
        values, meanings = _reason_flags(self._reason_codes)
        v.long_name = _reason_long_name(self._status_codes)
        v.flag_values = np.array(values, dtype=np.int8)
        v.flag_meanings = meanings
        v.coordinates = _FAILURE_ATTRS["coordinates"]
        # created after records exist (a direct writer user; tracking
        # allocates it at the start): the earlier records are NONE (0), not
        # the NetCDF byte fill (review 2026-10-13)
        zero = np.zeros(self._np, dtype=np.int8)
        for k in range(self._obs_idx):
            v[:, k] = zero

    def _ensure_sampled_vars(self, names):
        """Create sampled-field variables on first use (lazy, after the
        fixed schema — keeps no-sampling files byte-identical)."""
        for name in names:
            if name in self._sampled_names:
                continue
            if name in _RESERVED_VAR_NAMES or name.startswith("restart_"):
                raise ValueError(
                    f"sampled variable name '{name}' is reserved in "
                    "trajectory output — rename the dataset variable")
            v = self._ds.createVariable(
                name, self._rec_dtype, ("trajectory", "time"),
                zlib=True, complevel=4, fill_value=np.nan)
            for attr, val in _sampled_attrs(
                    self._sample_attrs.get(name)).items():
                v.setncattr(attr, val)
            self._sampled_names.append(name)

    def _write_obs(self, time_value, lon, lat, z, status,
                   u, v, w, failure_reason, sampled):
        """Write one record at ``self._obs_idx`` to the open ``self._ds`` and
        advance the record counter.  Shared by the streaming and buffered
        paths; assumes the file is open for writing (caller syncs).

        Every lazy variable that exists is written at EVERY record — the
        record's value, else its fill (NaN; ``failure_reason`` 0) — so no
        record is left to the HDF5 default fill.  Under ``float32`` the
        record float arrays are cast here once (buffered records arrive
        already cast: a no-op then)."""
        if self._f32:
            lon, lat, z, u, v, w = (None if a is None else _as_f4(a)
                                    for a in (lon, lat, z, u, v, w))
            if sampled:
                # an integer record property keeps its dtype
                sampled = {k: (a if k in self._int_fill else _as_f4(a))
                           for k, a in sampled.items()}
        i = self._obs_idx
        ds = self._ds
        ds.variables["time"][i] = time_value
        ds.variables["lon"][:, i] = lon
        ds.variables["lat"][:, i] = lat
        ds.variables["z"][:, i] = z
        ds.variables["status"][:, i] = status

        if u is not None or v is not None:
            self._ensure_uv_vars()
        if w is not None:
            self._ensure_w_var()
        if failure_reason is not None:
            self._ensure_failure_reason_var()
        if sampled:
            self._ensure_sampled_vars(sampled.keys())

        nan = None
        if self._has_uv or self._has_w or self._sampled_names:
            nan = np.full(self._np, np.nan, dtype=self._rec_dtype)
        if self._has_uv:
            ds.variables["vel_u"][:, i] = nan if u is None else u
            ds.variables["vel_v"][:, i] = nan if v is None else v
        if self._has_w:
            ds.variables["vel_w"][:, i] = nan if w is None else w
        if "failure_reason" in ds.variables:
            ds.variables["failure_reason"][:, i] = (
                np.zeros(self._np, dtype=np.int8) if failure_reason is None
                else failure_reason)
        for name in self._sampled_names:
            vals = sampled.get(name) if sampled else None
            if vals is None and name in self._int_fill:
                vals = np.full(self._np, self._int_fill[name],
                               dtype=ds.variables[name].dtype)
            ds.variables[name][:, i] = nan if vals is None else vals

        self._obs_idx += 1

    def _begin_write(self):
        """Ensure the file is open for a write op.  In buffered mode it is
        normally closed, so open it in append mode and remember to close it
        again in :meth:`_end_write`; in streaming mode the ds is already open
        and left open."""
        if self._ds is None:
            import netCDF4 as nc4
            self._ds = nc4.Dataset(self._path, "a")
            self._opened_here = True
        else:
            self._opened_here = False

    def _end_write(self):
        """Flush, and close only if :meth:`_begin_write` opened the ds."""
        self._ds.sync()
        if self._opened_here:
            self._ds.close()
            self._ds = None
            self._opened_here = False

    def _flush(self):
        """Write all buffered records in one open/append/close cycle."""
        if not self._buf:
            return
        self._begin_write()
        try:
            for (tv, lon, lat, z, status, u, v, w, fr, samp) in self._buf:
                self._write_obs(tv, lon, lat, z, status, u, v, w, fr, samp)
        finally:
            # Always release the file (and reset _opened_here) even if a write
            # raises, so the writer can never get stuck holding the lock with a
            # stale "streaming" view of self._ds on the next _begin_write.
            self._end_write()
        self._buf.clear()

    def append(self, state: ParticleState, time_value: float,
               sampled: Optional[dict] = None):
        if not self._is_open:
            # In buffered mode append() no longer touches the file on each call,
            # so an append before open() / after close() would silently buffer
            # then be dropped — fail loudly instead.
            raise RuntimeError(
                "TrajectoryWriter is not open — call open() or use the "
                "context manager before append().")
        if self._flush_every > 0:
            # Buffer COPIES — the integrator reuses/rebinds state arrays each
            # step, so references would be unsafe across the flush window.
            # Under float32 the copy is the cast (half the buffered bytes).
            cp = _copy_f4 if self._f32 else _copy
            self._buf.append((
                float(time_value),
                cp(state.lon), cp(state.lat), cp(state.z),
                state.status.copy(),
                None if state.u is None else cp(state.u),
                None if state.v is None else cp(state.v),
                None if state.w is None else cp(state.w),
                None if state.failure_reason is None
                else state.failure_reason.copy(),
                None if not sampled
                else {k: (_copy(np.asarray(v)) if k in self._int_fill
                          else cp(np.asarray(v))) for k, v in sampled.items()},
            ))
            if len(self._buf) >= self._flush_every:
                self._flush()
            return

        # Streaming mode (file held open, sync per append) — unchanged.
        self._write_obs(time_value, state.lon, state.lat, state.z,
                        state.status, state.u, state.v, state.w,
                        state.failure_reason, sampled)
        self._ds.sync()

    def write_checkpoint(self, state: ParticleState, step_i: int, file_idx: int,
                         wet_streak=None, rotation_angles=None, release_step=None):
        # Buffered mode: persist any buffered observations first so the restart
        # obs index is consistent with the trajectory data on disk, then open
        # the file for the checkpoint write.
        if self._flush_every > 0:
            self._flush()
        self._begin_write()
        try:
            self._write_checkpoint_payload(state, step_i, file_idx, wet_streak,
                                           rotation_angles, release_step)
        finally:
            self._end_write()

    _RESTART_F8 = ("restart_lon", "restart_lat", "restart_z")
    _RESTART_I4 = ("restart_status", "restart_nearest_node")

    def _ensure_restart_block(self):
        """Create the restart block at the first checkpoint: the validity
        flag FIRST, written 0 and synced, so an interrupted first
        checkpoint can never read as valid (spec §7)."""
        ds = self._ds
        if "restart_valid" in ds.variables:
            return
        ds.createVariable("restart_valid", "i4")
        ds.variables["restart_valid"][...] = 0
        ds.sync()
        for name in self._RESTART_F8:
            ds.createVariable(name, "f8", ("trajectory",))
        for name in self._RESTART_I4:
            ds.createVariable(name, "i4", ("trajectory",))
        ds.createVariable("restart_step_i", "i4")
        ds.createVariable("restart_file_idx", "i4")

    def _write_checkpoint_payload(self, state, step_i, file_idx, wet_streak,
                                  rotation_angles, release_step):
        self._ensure_restart_block()
        _check_extra_dtypes(state, lambda v: (
            self._ds.variables[v].dtype if v in self._ds.variables else None))
        # Invalidate FIRST and validate LAST: an interrupted rewrite (an
        # exception, a killed process) must leave restart_valid = 0, never
        # a mixture of two steps under a valid flag (review 2026-09-22).
        self._ds.variables["restart_valid"][...] = 0
        self._ds.sync()
        self._ds.variables["restart_lon"][:] = state.lon
        self._ds.variables["restart_lat"][:] = state.lat
        self._ds.variables["restart_z"][:] = state.z
        self._ds.variables["restart_status"][:] = state.status
        self._ds.variables["restart_nearest_node"][:] = state.nearest_node
        self._ds.variables["restart_step_i"][...] = step_i
        self._ds.variables["restart_file_idx"][...] = file_idx
        if state.failure_reason is not None:
            if "restart_failure_reason" not in self._ds.variables:
                self._ds.createVariable(
                    "restart_failure_reason", "i1", ("trajectory",),
                )
            self._ds.variables["restart_failure_reason"][:] = state.failure_reason
        if release_step is not None:
            if "restart_release_step" not in self._ds.variables:
                self._ds.createVariable(
                    "restart_release_step", "i4", ("trajectory",),
                )
            self._ds.variables["restart_release_step"][:] = release_step
        if state.elem is not None:
            if "restart_elem" not in self._ds.variables:
                self._ds.createVariable(
                    "restart_elem", "i4", ("trajectory",),
                )
            self._ds.variables["restart_elem"][:] = state.elem
        if getattr(state, "release_lon", None) is not None:
            for name, arr in (("restart_release_lon", state.release_lon),
                              ("restart_release_lat", state.release_lat),
                              ("restart_release_z", state.release_z)):
                if name not in self._ds.variables:
                    self._ds.createVariable(name, "f8", ("trajectory",))
                self._ds.variables[name][:] = arr
        if wet_streak is not None:
            if "restart_wet_streak" not in self._ds.variables:
                self._ds.createVariable(
                    "restart_wet_streak", "i4", ("trajectory",),
                )
            self._ds.variables["restart_wet_streak"][:] = wet_streak
        # module properties, each in its own dtype, created without
        # pre-filling (fill_value=False, as the statistics arrays of a
        # standalone restart)
        for name, arr in _module_extras(state):
            var = restart_variable(name)
            if var not in self._ds.variables:
                self._ds.createVariable(var, arr.dtype, ("trajectory",),
                                        fill_value=False)
            self._ds.variables[var][:] = arr
        # Rotated-frame: store the mesh angles the (rotated) state lives in
        # as scalar global attrs, mirroring how _meta is written at open();
        # a geographic checkpoint removes angles a previous one left.
        if rotation_angles is not None:
            a, b, g = (float(x) for x in rotation_angles)
            self._ds.setncattr("restart_rotation_alpha", a)
            self._ds.setncattr("restart_rotation_beta", b)
            self._ds.setncattr("restart_rotation_gamma", g)
        else:
            for k in _RESTART_ROTATION:
                if k in self._ds.ncattrs():
                    self._ds.delncattr(k)
        self._ds.setncattr("restart_optional", " ".join(
            _restart_optional_present(state, release_step, wet_streak)))
        self._ds.variables["restart_valid"][...] = 1
        self._ds.sync()

    def set_global_attr(self, name: str, value) -> None:
        """Write a single global attribute (mirrors the open()-time meta loop)."""
        # Buffered mode: persist any pending obs first so the on-disk file is
        # consistent with n_obs, matching write_checkpoint's flush-first
        # contract (a no-op when nothing is buffered / in streaming mode).
        if self._flush_every > 0:
            self._flush()
        self._begin_write()
        self._ds.setncattr(str(name), value)
        self._end_write()

    def set_depth_comment(self, text: str) -> None:
        """Write the ``comment`` of ``z``."""
        if self._flush_every > 0:
            self._flush()
        self._begin_write()
        try:
            self._ds.variables["z"].setncattr("comment", text)
        finally:
            self._end_write()

    @staticmethod
    def _replace_attrs(var, attrs):
        """Replace every attribute of ``var`` (``_FillValue`` kept) by ``attrs``."""
        for k in list(var.ncattrs()):
            if k != "_FillValue":
                var.delncattr(k)
        for k, val in attrs.items():
            var.setncattr(k, val)

    def set_time_units(self, units, calendar=None, origin_note=None,
                       cycle_period=None):
        """(Re)write the attributes of ``time`` (and of ``release_time``
        when it exists, so the two always share units and calendar)."""
        if self._flush_every > 0:
            self._flush()
        self._begin_write()
        try:
            self._replace_attrs(self._ds.variables["time"],
                                _time_attrs(units, calendar, origin_note,
                                            cycle_period))
            if "release_time" in self._ds.variables:
                self._replace_attrs(
                    self._ds.variables["release_time"],
                    _release_time_attrs(units, calendar, origin_note))
        finally:
            self._end_write()
        self._time_units = (units, calendar, origin_note)

    def write_release(self, lon, lat, z, time):
        """Write the per-particle ``release_*`` variables (created once)."""
        if self._flush_every > 0:
            self._flush()
        self._begin_write()
        try:
            for name, arr in (("release_lon", lon), ("release_lat", lat),
                              ("release_z", z), ("release_time", time)):
                if name not in self._ds.variables:
                    var = self._ds.createVariable(name, "f8", ("trajectory",),
                                                  fill_value=np.nan)
                    for k, val in _REL_ATTRS[name].items():
                        var.setncattr(k, val)
                self._ds.variables[name][:] = np.asarray(arr, dtype=np.float64)
            self._replace_attrs(self._ds.variables["release_time"],
                                _release_time_attrs(*self._time_units))
        finally:
            self._end_write()

    def set_trajectory_ids(self, ids):
        """Overwrite the ``trajectory`` coordinate values."""
        if self._flush_every > 0:
            self._flush()
        self._begin_write()
        try:
            self._ds.variables["trajectory"][:] = np.asarray(ids, dtype=np.int32)
        finally:
            self._end_write()

    def declare_velocity(self, w, long_names=None):
        """Create ``vel_u``/``vel_v`` (and ``vel_w`` when ``w``) now."""
        self._vel_attrs = _vel_attrs(long_names)
        if self._flush_every > 0:
            self._flush()
        self._begin_write()
        try:
            self._ensure_uv_vars()
            if w:
                self._ensure_w_var()
        finally:
            self._end_write()

    def declare_properties(self, specs):
        """Create the module-property variables now (see
        :meth:`TrajectoryWriter.declare_properties`); ``specs`` checked."""
        if not self._is_open:
            raise RuntimeError(
                "TrajectoryWriter is not open — call open() or use the "
                "context manager before declare_properties().")
        new = [s for s in specs if s.name not in self._sampled_names]
        if not new:
            return
        if self.n_obs > 0:
            raise _missing_property_refusal(self._path, self.n_obs,
                                            new[0].name)
        self._begin_write()
        try:
            for spec in new:
                if spec.name in self._sampled_names:
                    continue
                dt = np.dtype(spec.dtype)
                integer = dt.kind in "iu"
                v = self._ds.createVariable(
                    spec.name, dt if integer else self._rec_dtype,
                    ("trajectory", "time"), zlib=True, complevel=4,
                    fill_value=NC_FILL[dt.name] if integer else np.nan)
                for attr, val in _property_attrs(spec).items():
                    if attr == "flag_values":
                        val = np.array(val, dtype=dt)
                    v.setncattr(attr, val)
                self._sampled_names.append(spec.name)
                if integer:
                    self._int_fill[spec.name] = NC_FILL[dt.name]
        finally:
            self._end_write()

    def declare_summaries(self, specs):
        """Create the per-trajectory variables now (see
        :meth:`TrajectoryWriter.declare_summaries`); ``specs`` checked."""
        if not self._is_open:
            raise RuntimeError(
                "TrajectoryWriter is not open — call open() or use the "
                "context manager before declare_summaries().")
        if not specs:
            return
        self._begin_write()
        try:
            for spec in specs:
                dt = np.dtype(spec.dtype)
                if spec.name in self._ds.variables:
                    # a reopened store: the variable and its values are kept
                    var = self._ds.variables[spec.name]
                    if var.dimensions != ("trajectory",) or var.dtype != dt:
                        raise ValueError(
                            f"declare_summaries: {self._path} holds a variable "
                            f"'{spec.name}' {var.dimensions} {var.dtype}, the "
                            f"run writes ('trajectory',) {dt}")
                else:
                    var = self._ds.createVariable(spec.name, dt, ("trajectory",),
                                                  fill_value=False)
                    for attr, val in _summary_attrs(spec).items():
                        var.setncattr(attr, val)
                    var[:] = np.full(self._np, spec.initial, dtype=dt)
                self._summaries[spec.name] = dt
        finally:
            self._end_write()

    def write_summaries(self, values):
        """Write whole per-trajectory arrays (checked by the caller)."""
        if not self._is_open:
            raise RuntimeError(
                "TrajectoryWriter is not open — call open() or use the "
                "context manager before write_summaries().")
        if not values:
            return
        self._begin_write()
        try:
            for name, arr in values.items():
                self._ds.variables[name][:] = arr
        finally:
            self._end_write()

    def declare_expired_status(self):
        """Extend the ``status`` flag attributes with the expired status code."""
        if not self._is_open:
            raise RuntimeError(
                "TrajectoryWriter is not open — call open() or use the "
                "context manager before declare_expired_status().")
        if self._flush_every > 0:
            self._flush()
        self._begin_write()
        try:
            sv = self._ds.variables["status"]
            sv.flag_values = np.array(_STATUS_FLAGS_EXPIRY, dtype=np.int32)
            sv.flag_meanings = _STATUS_MEANINGS_EXPIRY
        finally:
            self._end_write()

    def declare_statuses(self, codes, *, surfaced_moves=True):
        """Set the ``status`` flag attributes to exactly ``codes`` (see
        :func:`_checked_status_codes`); ``surfaced_moves`` as for
        :meth:`TrajectoryWriter.declare_statuses`."""
        c = _checked_status_codes(codes)
        if not self._is_open:
            raise RuntimeError(
                "TrajectoryWriter is not open — call open() or use the "
                "context manager before declare_statuses().")
        if self._flush_every > 0:
            self._flush()
        self._begin_write()
        try:
            sv = self._ds.variables["status"]
            sv.flag_values = np.array(c, dtype=np.int32)
            sv.flag_meanings = " ".join(status_to_string(k) for k in c)
            self._status_codes = c
            if "failure_reason" in self._ds.variables:
                self._ds.variables["failure_reason"].long_name = _reason_long_name(c)
            # SURFACED that a particle can reach: u and v are kept over the
            # mobile set; the variables created later take the comment from
            # _ensure_uv_vars
            self._surfaced_declared = bool(surfaced_moves) and int(ParticleStatus.SURFACED) in c
            if self._surfaced_declared:
                for name in ("vel_u", "vel_v"):
                    if name in self._ds.variables:
                        v = self._ds.variables[name]
                        v.setncattr("comment", _mobile_comment(v.getncattr("comment")))
        finally:
            self._end_write()

    def declare_reasons(self, codes):
        """Set the ``failure_reason`` flag attributes to exactly ``codes``
        (checked by the caller), now when the variable exists, else at its
        creation."""
        if not self._is_open:
            raise RuntimeError(
                "TrajectoryWriter is not open — call open() or use the "
                "context manager before declare_reasons().")
        self._reason_codes = tuple(codes)
        if "failure_reason" not in self._ds.variables:
            return
        if self._flush_every > 0:
            self._flush()
        self._begin_write()
        try:
            values, meanings = _reason_flags(self._reason_codes)
            v = self._ds.variables["failure_reason"]
            v.flag_values = np.array(values, dtype=np.int8)
            v.flag_meanings = meanings
        finally:
            self._end_write()

    def close(self):
        self._is_open = False
        if self._flush_every > 0:
            # Flush the tail batch; _end_write closes the file.  Nothing stays
            # open between flushes in buffered mode.
            self._flush()
            return
        if self._ds is not None:
            self._ds.close()
            self._ds = None

    @property
    def n_obs(self) -> int:
        # Buffered records not yet flushed still count as written observations.
        return self._obs_idx + len(self._buf)


# ---------------------------------------------------------------------------
# Backend: Zarr v3
# ---------------------------------------------------------------------------

class _ZarrBackend:
    """Zarr v3 streaming backend.

    Writes are **block-buffered**: obs columns accumulate in RAM and are
    flushed one whole obs-chunk at a time (``arr[:, start:end] = block``), so
    each chunk is compressed and written exactly ONCE.  The previous
    per-step ``arr[:, i] = ...`` rewrote (read-modify-recompress) the entire
    ``(n_particles, OBS_CHUNK)`` chunk on every single timestep — with many
    particles that chunk is hundreds of MB, so a per-step run recompressed it
    OBS_CHUNK times per chunk and was several times slower than NetCDF (whose
    HDF5 chunk cache absorbs the repeated same-chunk writes).  The obs-chunk
    width is also chosen adaptively from the trajectory-BLOCK size (== the
    particle count while the axis is a single block; TODO 5.4 splits it
    into 500k blocks above ``TRAJ_CHUNK_MAX``) to keep each chunk near
    ``TARGET_CHUNK_BYTES`` instead of a fixed 256 (260 MB at 127k nodes).
    """

    OBS_CHUNK_MAX = 256          # upper bound on the obs-chunk width
    TARGET_CHUNK_BYTES = 4_000_000  # aim for ~4 MB per chunk
    #: TODO 5.4 — above this particle count the trajectory axis is split
    #: into blocks of this size.  Below it the axis stays a single block
    #: (the historical layout, byte-identical).  Rationale: at large N
    #: the obs width bottoms out at 1 and a chunk is the WHOLE particle
    #: column (~63 MB at 7.9M particles) — reading a particle subset
    #: then costs the same as reading everything; with blocks, a subset
    #: touches only its blocks and each chunk stays near the target.
    TRAJ_CHUNK_MAX = 500_000

    def __init__(self, path: str, n_particles: int, metadata: Optional[dict],
                 sample_var_attrs: Optional[dict] = None,
                 float32: bool = False):
        self._path = path
        self._np = n_particles
        self._meta = metadata
        # dtype of the per-record float arrays (_FLOAT32_RECORD_VARS and the
        # sampled fields); time, release and restart stay "f8"
        self._f32 = bool(float32)
        self._rec_dtype = "f4" if self._f32 else "f8"
        self._store = None
        self._is_open = False      # guards append/checkpoint against misuse
        self._obs_idx = 0          # total appended (flushed + buffered)
        self._has_uv = False       # vel_u/vel_v created?
        self._has_w = False        # vel_w created? (independent: none in 2-D)
        self._vel_attrs = _VEL_ATTRS
        self._surfaced_declared = False   # SURFACED among the status flags?
        self._reason_codes = None         # failure_reason flags (None: 0-4)
        self._status_codes = None         # declared status codes (None: no module status)
        # (units, calendar, origin note) of `time`
        self._time_units = ("seconds", None, None)
        self._sample_attrs = dict(sample_var_attrs or {})
        self._sampled_names = []  # sampled-field arrays created so far
        self._int_fill = {}       # integer record properties -> their fill
        # Trajectory-axis blocks (TODO 5.4): single block up to
        # TRAJ_CHUNK_MAX (historical layout), fixed-size blocks above.  A
        # store of zero trajectories (a thinned shard that selects no
        # particle) still needs a chunk edge >= 1.
        self._traj_chunk = max(1, self._np if self._np <= self.TRAJ_CHUNK_MAX
                               else self.TRAJ_CHUNK_MAX)
        # Adaptive obs-chunk: keep each (traj_chunk x obs_chunk) f8 chunk
        # near TARGET_CHUNK_BYTES (4 MB), clamped to [1, OBS_CHUNK_MAX].
        # Derived from the BLOCK size, not the full particle count — for
        # an unsplit axis the two are the same (byte-identical layout).
        # A float32 store keeps the float64 chunk shapes (~2 MB chunks):
        # reopen and utils/concat_trajectories.py use this same formula.
        per_col = max(1, self._traj_chunk * 8)
        self._obs_chunk = int(max(1, min(self.OBS_CHUNK_MAX,
                                         self.TARGET_CHUNK_BYTES // per_col)))
        self._obs_buf = []   # buffered records (copies), flushed a chunk at a time
        self._flushed = 0    # obs already written to disk
        self._summaries = {}  # per-trajectory arrays declared: name -> dtype

    def open(self):
        import zarr

        store = zarr.open_group(self._path, mode="w")

        traj_arr = store.create_array("trajectory", shape=(self._np,), dtype="i4",
                                      dimension_names=("trajectory",))
        traj_arr.attrs.update({"cf_role": "trajectory_id",
                               "long_name": "particle ID"})
        traj_arr[:] = np.arange(self._np, dtype=np.int32)

        # Later resizes go through fresh ``store["time"]`` handles, which
        # re-read the metadata, so ``set_time_units`` attrs survive flushes.
        tarr = store.create_array("time", shape=(0,), chunks=(self._obs_chunk,),
                                  dtype="f8", dimension_names=("time",))
        tarr.attrs.update(_time_attrs("seconds"))

        for name in ("lon", "lat", "z"):
            arr = store.create_array(
                name, shape=(self._np, 0),
                chunks=(self._traj_chunk, self._obs_chunk),
                dtype=self._rec_dtype,
                dimension_names=("trajectory", "time"), fill_value=np.nan)
            arr.attrs.update(_POS_ATTRS[name])

        sv = store.create_array("status", shape=(self._np, 0),
                                chunks=(self._traj_chunk, self._obs_chunk),
                                dtype="i4", dimension_names=("trajectory", "time"))
        # the NetCDF backend's CF flags (set on the live handle)
        sv.attrs.update({"long_name": _STATUS_ATTRS["long_name"],
                         "flag_values": list(_STATUS_FLAGS),
                         "flag_meanings": _STATUS_ATTRS["flag_meanings"],
                         "coordinates": _STATUS_ATTRS["coordinates"]})

        # Metadata as attrs (the restart block is created by the first
        # checkpoint, see _ensure_restart_block)
        store.attrs["Conventions"] = "CF-1.8"
        store.attrs["featureType"] = "trajectory"
        store.attrs["kelp_output_format"] = int(OUTPUT_FORMAT)
        store.attrs["history"] = "Created by kelp TrajectoryWriter"
        if self._f32:
            store.attrs["output_float32"] = 1
        if self._meta:
            for k, v in self._meta.items():
                store.attrs[str(k)] = v

        self._store = store
        # Reset ALL per-file mutable state so a writer reused across open()s
        # starts a fresh file cleanly (not at stale columns / with stale lazy
        # vars).
        self._obs_idx = 0
        self._flushed = 0
        self._obs_buf = []
        self._has_uv = False
        self._has_w = False
        self._surfaced_declared = False
        self._reason_codes = None
        self._status_codes = None         # declared status codes (None: no module status)
        self._time_units = ("seconds", None, None)
        self._sampled_names = []
        self._int_fill = {}
        self._summaries = {}
        self._is_open = True

    def reopen(self, n, run_record, last_time, properties=()):
        """Reopen an existing store at ``n`` records (see
        :meth:`TrajectoryWriter.reopen`).

        Arrays longer than ``n`` are truncated: the fill value is written
        into ``[n, min(M, end of n's chunk))`` first, then the array is
        resized to ``n``.  A shrink keeps the boundary chunk, and without
        the fill its stale records would reappear after the array grows
        again.  An interrupted truncation leaves arrays of unequal lengths,
        all ``>= n``; the next reopen repeats it.
        """
        import zarr
        if not os.path.exists(self._path):
            raise ValueError(f"cannot reopen {self._path}: the path is missing")
        g = zarr.open_group(self._path, mode="r")
        rec = [k for k in g.array_keys()
               if tuple(getattr(g[k].metadata, "dimension_names", None)
                        or ()) == ("trajectory", "time")]
        tarr = g["time"]
        lengths = [("time", int(tarr.shape[0]))] + [
            (k, int(g[k].shape[1])) for k in rec]
        chunks = None
        want = (self._traj_chunk, self._obs_chunk)
        if tuple(tarr.chunks) != (self._obs_chunk,):
            chunks = (f"time has chunks {tuple(tarr.chunks)}, the writer "
                      f"{(self._obs_chunk,)}")
        for k in rec:
            if chunks is None and tuple(g[k].chunks) != want:
                chunks = (f"{k} has chunks {tuple(g[k].chunks)}, the writer "
                          f"{want}")
        attrs = dict(g.attrs)
        info = {
            "format": attrs.get("kelp_output_format"),
            "run_record": attrs.get("kelp_run_record"),
            "n_traj": int(g["trajectory"].shape[0]),
            "lengths": lengths,
            "time_at": lambda i: tarr[i],
            "chunks": chunks,
            "lon_dtype": g["lon"].dtype,
            "rec_names": rec,
        }
        _check_reopen(self._path, info, n, run_record, last_time, self._np,
                      rec_dtype=self._rec_dtype, properties=properties)
        # an integer record property: its CF _FillValue attribute is its fill
        for k in rec:
            if k in _REC_SCHEMA or np.dtype(g[k].dtype).kind not in "iu":
                continue
            fill = np.asarray(g[k].fill_value).item()
            cf = g[k].attrs.get("_FillValue")
            if cf != fill:
                raise ValueError(
                    f"cannot reopen {self._path}: the variable {k!r} has the "
                    f"_FillValue attribute {cf!r}, not its fill value {fill!r} "
                    "— the store was not written by this version for this run; "
                    "start the run in a new output folder")
        tattrs = dict(tarr.attrs)
        # every check passed: from here on the store may change.  Fresh
        # store[name] handles carry the attributes through the resize.
        store = zarr.open_group(self._path, mode="r+")
        for k in rec + ["time"]:
            arr = store[k]
            m = int(arr.shape[-1])
            if m <= n:
                continue
            c = self._obs_chunk
            end = min(m, -(-n // c) * c)
            lead = arr.shape[:-1]
            if end > n:
                arr[..., n:end] = np.full(lead + (end - n,), arr.fill_value,
                                          dtype=arr.dtype)
            arr.resize(lead + (n,))
        self._store = store
        self._obs_idx = n
        self._flushed = n
        self._obs_buf = []
        self._has_uv = "vel_u" in rec
        self._has_w = "vel_w" in rec
        self._surfaced_declared = False
        self._reason_codes = None
        self._status_codes = None         # declared status codes (None: no module status)
        self._sampled_names = [k for k in rec if k not in _REC_SCHEMA
                               and not k.startswith("restart_")]
        self._int_fill = {k: self._store[k].fill_value.item()
                          for k in self._sampled_names
                          if np.dtype(self._store[k].dtype).kind in "iu"}
        self._time_units = _time_units_of(tattrs)
        self._summaries = {}
        self._is_open = True

    def flush(self):
        """Put every buffered record on disk and pad the lazy arrays to the
        record count."""
        if not self._is_open:
            raise RuntimeError(
                "TrajectoryWriter is not open — call open() or reopen() "
                "before flush().")
        self._flush_block()
        self._pad_lazy_vars()

    def _create_rec_array(self, name, dtype, fill_value, attrs):
        """A lazily created ``(trajectory, time)`` array, attrs on the live
        handle; resized to the on-disk record count so the records written
        before it existed read its fill value."""
        kw = {} if fill_value is None else {"fill_value": fill_value}
        arr = self._store.create_array(
            name, shape=(self._np, 0),
            chunks=(self._traj_chunk, self._obs_chunk), dtype=dtype,
            dimension_names=("trajectory", "time"), **kw)
        arr.attrs.update(attrs)
        if self._flushed > 0:
            arr.resize((self._np, self._flushed))
        return arr

    def _ensure_uv_vars(self):
        """Create ``vel_u``/``vel_v`` on first use (NaN fill)."""
        if self._has_uv:
            return
        for name in ("vel_u", "vel_v"):
            if name not in self._store:
                attrs = dict(self._vel_attrs[name])
                if self._surfaced_declared:
                    attrs["comment"] = _mobile_comment(attrs["comment"])
                self._create_rec_array(name, self._rec_dtype, np.nan, attrs)
        self._has_uv = True

    def _ensure_w_var(self):
        """Create ``vel_w`` on first use — only when a record carries ``w``
        (no ``vel_w`` in 2-D)."""
        if self._has_w:
            return
        if "vel_w" not in self._store:
            self._create_rec_array("vel_w", self._rec_dtype, np.nan,
                                   self._vel_attrs["vel_w"])
        self._has_w = True

    def _ensure_failure_reason_var(self):
        """Lazily create ``failure_reason`` array (TODO 2.6 + review #2);
        the int8 default fill 0 = NONE."""
        if "failure_reason" in self._store:
            return
        values, meanings = _reason_flags(self._reason_codes)
        attrs = {**_FAILURE_ATTRS, "long_name": _reason_long_name(self._status_codes)}
        attrs["flag_meanings"] = meanings
        attrs["flag_values"] = list(values)
        self._create_rec_array("failure_reason", "i1", None, attrs)

    def _ensure_sampled_vars(self, names):
        """Create sampled-field arrays on first use (lazy, after the fixed
        schema).  A var created late (first sampled at ``obs_idx > 0``) is
        resized to the current obs length so the already-written columns
        back-fill with the array ``fill_value`` (NaN) — keeping it
        obs-aligned with ``lon``/``lat``/etc."""
        for name in names:
            if name in self._sampled_names:
                continue
            if name in _RESERVED_VAR_NAMES or name.startswith("restart_"):
                raise ValueError(
                    f"sampled variable name '{name}' is reserved in "
                    "trajectory output — rename the dataset variable")
            # Attrs must go on the live create_array handle: a later resize()
            # on that handle rewrites zarr.json from its metadata, dropping
            # attrs set via transient store[name] handles.  The resize to
            # _flushed back-fills the already-on-disk columns with NaN.
            self._create_rec_array(name, self._rec_dtype, np.nan,
                                   _sampled_attrs(
                                       self._sample_attrs.get(name)))
            self._sampled_names.append(name)

    def append(self, state: ParticleState, time_value: float,
               sampled: Optional[dict] = None):
        if not self._is_open:
            # Buffered writes no longer touch the store on each append, so an
            # append before open() / after close() would silently buffer then
            # be dropped — fail loudly instead (mirrors the old per-column
            # writer, which raised on the closed store).
            raise RuntimeError(
                "TrajectoryWriter is not open — call open() or use the "
                "context manager before append().")
        # Buffer COPIES — the integrator reuses/rebinds state arrays each step.
        # Records flush a whole obs-chunk at a time (see _flush_block), so each
        # chunk is compressed exactly once.  Under float32 the copy is the
        # cast (the one cast of a record; half the buffered bytes).
        cp = _copy_f4 if self._f32 else _copy
        self._obs_buf.append((
            float(time_value),
            cp(state.lon), cp(state.lat), cp(state.z),
            state.status.copy(),
            None if state.u is None else cp(state.u),
            None if state.v is None else cp(state.v),
            None if state.w is None else cp(state.w),
            None if state.failure_reason is None else state.failure_reason.copy(),
            None if not sampled
            else {k: (_copy(np.asarray(v)) if k in self._int_fill
                      else cp(np.asarray(v))) for k, v in sampled.items()},
        ))
        self._obs_idx += 1
        if len(self._obs_buf) >= self._obs_chunk:
            self._flush_block()

    def _flush_block(self):
        """Write all buffered records as one contiguous obs-block per variable.

        Each variable is grown once and assigned ``[:, start:end]`` in a single
        call, so the underlying chunk(s) are compressed once instead of being
        re-read/recompressed per timestep.
        """
        buf = self._obs_buf
        if not buf:
            return
        n = len(buf)
        start = self._flushed
        end = start + n

        tarr = self._store["time"]
        tarr.resize((end,))
        tarr[start:end] = np.array([r[0] for r in buf], dtype="f8")

        for col, name in ((1, "lon"), (2, "lat"), (3, "z"), (4, "status")):
            arr = self._store[name]
            arr.resize((self._np, end))
            arr[:, start:end] = np.stack([r[col] for r in buf], axis=1)

        # Lazy variables: created when ANY record in the block carries them
        # (vel_u/vel_v with u, vel_w only with w — none in 2-D), then written
        # in EVERY block; records lacking a value contribute the fill (NaN;
        # failure_reason 0).
        if any(r[5] is not None or r[6] is not None for r in buf):
            self._ensure_uv_vars()
        if any(r[7] is not None for r in buf):
            self._ensure_w_var()
        if any(r[8] is not None for r in buf):
            self._ensure_failure_reason_var()
        keys = []
        for r in buf:
            if r[9]:
                keys.extend(k for k in r[9] if k not in keys)
        if keys:
            self._ensure_sampled_vars(keys)

        nanfill = np.full(self._np, np.nan, dtype=self._rec_dtype)

        def _put(name, column):
            arr = self._store[name]
            arr.resize((self._np, end))
            arr[:, start:end] = np.stack(column, axis=1)

        vel_cols = []
        if self._has_uv:
            vel_cols += [(5, "vel_u"), (6, "vel_v")]
        if self._has_w:
            vel_cols.append((7, "vel_w"))
        for col, name in vel_cols:
            _put(name, [(r[col] if r[col] is not None else nanfill)
                        for r in buf])

        if "failure_reason" in self._store:
            z8 = np.zeros(self._np, dtype=np.int8)
            _put("failure_reason",
                 [(r[8] if r[8] is not None else z8) for r in buf])

        for k in self._sampled_names:
            fill = nanfill
            if k in self._int_fill:
                fill = np.full(self._np, self._int_fill[k],
                               dtype=self._store[k].dtype)
            _put(k, [(r[9][k] if (r[9] and k in r[9]) else fill)
                     for r in buf])

        self._flushed = end
        self._obs_buf = []

    def write_checkpoint(self, state: ParticleState, step_i: int, file_idx: int,
                         wet_streak=None, rotation_angles=None, release_step=None):
        # Persist buffered observations first so the restart obs index is
        # consistent with the trajectory data on disk.
        self._flush_block()
        self._ensure_restart_block()
        _check_extra_dtypes(state, lambda v: (
            self._store[v].dtype if v in self._store else None))
        # Invalidate FIRST and validate LAST (see the NetCDF writer).
        self._store["restart_valid"][0] = 0
        self._store["restart_lon"][:] = state.lon
        self._store["restart_lat"][:] = state.lat
        self._store["restart_z"][:] = state.z
        self._store["restart_status"][:] = state.status
        self._store["restart_nearest_node"][:] = state.nearest_node
        self._store["restart_step_i"][0] = step_i
        self._store["restart_file_idx"][0] = file_idx
        if state.failure_reason is not None:
            if "restart_failure_reason" not in self._store:
                self._store.create_array(
                    "restart_failure_reason", shape=(self._np,),
                    dtype="i1", dimension_names=("trajectory",),
                )
            self._store["restart_failure_reason"][:] = state.failure_reason
        if release_step is not None:
            if "restart_release_step" not in self._store:
                self._store.create_array(
                    "restart_release_step", shape=(self._np,),
                    dtype="i4", dimension_names=("trajectory",),
                )
            self._store["restart_release_step"][:] = release_step
        if state.elem is not None:
            if "restart_elem" not in self._store:
                self._store.create_array(
                    "restart_elem", shape=(self._np,),
                    dtype="i4", dimension_names=("trajectory",),
                )
            self._store["restart_elem"][:] = state.elem
        if getattr(state, "release_lon", None) is not None:
            for name, arr in (("restart_release_lon", state.release_lon),
                              ("restart_release_lat", state.release_lat),
                              ("restart_release_z", state.release_z)):
                if name not in self._store:
                    self._store.create_array(
                        name, shape=(self._np,), dtype="f8",
                        dimension_names=("trajectory",))
                self._store[name][:] = arr
        if wet_streak is not None:
            if "restart_wet_streak" not in self._store:
                self._store.create_array(
                    "restart_wet_streak", shape=(self._np,),
                    dtype="i4", dimension_names=("trajectory",),
                )
            self._store["restart_wet_streak"][:] = wet_streak
        # module properties, each in its own dtype
        for name, arr in _module_extras(state):
            var = restart_variable(name)
            if var not in self._store:
                self._store.create_array(
                    var, shape=(self._np,), dtype=arr.dtype,
                    dimension_names=("trajectory",))
            self._store[var][:] = arr
        # Rotated-frame: store the mesh angles the (rotated) state lives in
        # as group attrs, mirroring how _meta is written at open(); a
        # geographic checkpoint removes angles a previous one left.
        if rotation_angles is not None:
            a, b, g = (float(x) for x in rotation_angles)
            self._store.attrs["restart_rotation_alpha"] = a
            self._store.attrs["restart_rotation_beta"] = b
            self._store.attrs["restart_rotation_gamma"] = g
        else:
            for k in _RESTART_ROTATION:
                if k in self._store.attrs:
                    del self._store.attrs[k]
        self._store.attrs["restart_optional"] = " ".join(
            _restart_optional_present(state, release_step, wet_streak))
        self._store["restart_valid"][0] = 1

    def set_global_attr(self, name: str, value) -> None:
        """Write a single group attribute (mirrors the open()-time meta loop)."""
        # Flush pending obs first so the on-disk file is consistent with n_obs
        # (mirrors write_checkpoint's flush-first contract).
        self._flush_block()
        self._store.attrs[str(name)] = value

    def set_depth_comment(self, text: str) -> None:
        """Write the ``comment`` of ``z``."""
        self._store["z"].attrs["comment"] = text

    def _ensure_restart_block(self):
        """Create the restart block at the first checkpoint, the validity
        flag FIRST and written 0 (spec §7; zarr writes are immediate)."""
        s = self._store
        if "restart_valid" in s:
            return
        flag = s.create_array("restart_valid", shape=(1,), dtype="i4",
                              dimension_names=("_scalar",))
        flag[0] = 0
        for name in ("restart_lon", "restart_lat", "restart_z"):
            s.create_array(name, shape=(self._np,), dtype="f8",
                           dimension_names=("trajectory",))
        for name in ("restart_status", "restart_nearest_node"):
            s.create_array(name, shape=(self._np,), dtype="i4",
                           dimension_names=("trajectory",))
        for name in ("restart_step_i", "restart_file_idx"):
            s.create_array(name, shape=(1,), dtype="i4",
                           dimension_names=("_scalar",))

    def set_time_units(self, units, calendar=None, origin_note=None,
                       cycle_period=None):
        """(Re)write the attributes of ``time`` (and of ``release_time`` when
        it exists).  Fresh handles: every later ``_flush_block`` resize
        re-reads the metadata, so the attributes survive (pinned)."""
        self._flush_block()
        self._store["time"].attrs.put(
            _time_attrs(units, calendar, origin_note, cycle_period))
        if "release_time" in self._store:
            self._store["release_time"].attrs.put(
                _release_time_attrs(units, calendar, origin_note))
        self._time_units = (units, calendar, origin_note)

    def write_release(self, lon, lat, z, time):
        """Write the per-particle ``release_*`` arrays (created once)."""
        for name, vals in (("release_lon", lon), ("release_lat", lat),
                           ("release_z", z), ("release_time", time)):
            if name in self._store:
                arr = self._store[name]
            else:
                arr = self._store.create_array(
                    name, shape=(self._np,), dtype="f8", fill_value=np.nan,
                    dimension_names=("trajectory",))
                arr.attrs.update(_REL_ATTRS[name])
            arr[:] = np.asarray(vals, dtype=np.float64)
        self._store["release_time"].attrs.put(
            _release_time_attrs(*self._time_units))

    def set_trajectory_ids(self, ids):
        """Overwrite the ``trajectory`` coordinate values."""
        self._store["trajectory"][:] = np.asarray(ids, dtype=np.int32)

    def declare_velocity(self, w, long_names=None):
        """Create ``vel_u``/``vel_v`` (and ``vel_w`` when ``w``) now."""
        self._vel_attrs = _vel_attrs(long_names)
        self._ensure_uv_vars()
        if w:
            self._ensure_w_var()

    def declare_properties(self, specs):
        """Create the module-property arrays now (see
        :meth:`TrajectoryWriter.declare_properties`); ``specs`` checked."""
        if not self._is_open:
            raise RuntimeError(
                "TrajectoryWriter is not open — call open() or use the "
                "context manager before declare_properties().")
        new = [s for s in specs if s.name not in self._sampled_names]
        if not new:
            return
        if self.n_obs > 0:
            raise _missing_property_refusal(self._path, self.n_obs,
                                            new[0].name)
        for spec in new:
            if spec.name in self._sampled_names:
                continue
            dt = np.dtype(spec.dtype)
            if dt.kind in "iu":
                # the fill as the array's fill value and as the CF _FillValue
                # attribute, so CF decoding masks the records without a value
                attrs = {**_property_attrs(spec), "_FillValue": int(NC_FILL[dt.name])}
                self._create_rec_array(spec.name, dt.name, NC_FILL[dt.name], attrs)
                self._int_fill[spec.name] = NC_FILL[dt.name]
            else:
                self._create_rec_array(spec.name, self._rec_dtype, np.nan,
                                       _property_attrs(spec))
            self._sampled_names.append(spec.name)

    def declare_summaries(self, specs):
        """Create the per-trajectory arrays now (see
        :meth:`TrajectoryWriter.declare_summaries`); ``specs`` checked."""
        if not self._is_open:
            raise RuntimeError(
                "TrajectoryWriter is not open — call open() or use the "
                "context manager before declare_summaries().")
        for spec in specs:
            dt = np.dtype(spec.dtype)
            if spec.name in self._store:
                # a reopened store: the array and its values are kept
                arr = self._store[spec.name]
                dims = tuple(getattr(arr.metadata, "dimension_names", None) or ())
                if dims != ("trajectory",) or arr.dtype != dt:
                    raise ValueError(
                        f"declare_summaries: {self._path} holds an array "
                        f"'{spec.name}' {dims} {arr.dtype}, the run writes "
                        f"('trajectory',) {dt}")
            else:
                # the fill value is the initial value: every element is
                # defined before the first write
                arr = self._store.create_array(
                    spec.name, shape=(self._np,), dtype=dt,
                    fill_value=dt.type(spec.initial),
                    dimension_names=("trajectory",))
                attrs = _summary_attrs(spec)
                if "flag_values" in attrs:
                    attrs["flag_values"] = [int(v) for v in attrs["flag_values"]]
                arr.attrs.update(attrs)
            self._summaries[spec.name] = dt

    def write_summaries(self, values):
        """Write whole per-trajectory arrays (checked by the caller)."""
        if not self._is_open:
            raise RuntimeError(
                "TrajectoryWriter is not open — call open() or use the "
                "context manager before write_summaries().")
        for name, arr in values.items():
            self._store[name][:] = arr

    def declare_expired_status(self):
        """Extend the ``status`` flag attributes with the expired status code."""
        if not self._is_open:
            raise RuntimeError(
                "TrajectoryWriter is not open — call open() or use the "
                "context manager before declare_expired_status().")
        self._flush_block()
        self._store["status"].attrs.update({
            "flag_values": list(_STATUS_FLAGS_EXPIRY),
            "flag_meanings": _STATUS_MEANINGS_EXPIRY,
        })

    def declare_statuses(self, codes, *, surfaced_moves=True):
        """Set the ``status`` flag attributes to exactly ``codes`` (see
        :func:`_checked_status_codes`); ``surfaced_moves`` as for
        :meth:`TrajectoryWriter.declare_statuses`."""
        c = _checked_status_codes(codes)
        if not self._is_open:
            raise RuntimeError(
                "TrajectoryWriter is not open — call open() or use the "
                "context manager before declare_statuses().")
        self._flush_block()
        self._store["status"].attrs.update({
            "flag_values": list(c),
            "flag_meanings": " ".join(status_to_string(k) for k in c),
        })
        self._status_codes = c
        if "failure_reason" in self._store:
            self._store["failure_reason"].attrs.update({"long_name": _reason_long_name(c)})
        # SURFACED that a particle can reach: u and v are kept over the
        # mobile set; the arrays created later take the comment from
        # _ensure_uv_vars
        self._surfaced_declared = bool(surfaced_moves) and int(ParticleStatus.SURFACED) in c
        if self._surfaced_declared:
            for name in ("vel_u", "vel_v"):
                if name in self._store:
                    attrs = self._store[name].attrs
                    attrs["comment"] = _mobile_comment(attrs["comment"])

    def declare_reasons(self, codes):
        """Set the ``failure_reason`` flag attributes to exactly ``codes``
        (checked by the caller), now when the array exists, else at its
        creation."""
        if not self._is_open:
            raise RuntimeError(
                "TrajectoryWriter is not open — call open() or use the "
                "context manager before declare_reasons().")
        self._reason_codes = tuple(codes)
        if "failure_reason" not in self._store:
            return
        self._flush_block()
        values, meanings = _reason_flags(self._reason_codes)
        self._store["failure_reason"].attrs.update({
            "flag_values": list(values),
            "flag_meanings": meanings,
        })

    def _pad_lazy_vars(self):
        """Pad any lazily-created (trajectory, time) array that is shorter
        than the record count, so every record variable shares one width.

        Zarr arrays have independent shapes (unlike NetCDF's shared unlimited
        ``time`` dim).  ``_flush_block`` writes every existing lazy variable
        in every block, so this is a safety net: the resize back-fills with
        the array's fill value (NaN for velocities and sampled fields, 0 for
        failure_reason)."""
        n = self._flushed
        names = []
        if self._has_uv:
            names += ["vel_u", "vel_v"]
        if self._has_w:
            names.append("vel_w")
        if "failure_reason" in self._store:
            names.append("failure_reason")
        names += list(self._sampled_names)
        for nm in names:
            arr = self._store[nm]
            if arr.shape[1] < n:
                arr.resize((self._np, n))

    def close(self):
        # Flush the final (possibly partial) obs-block, pad ragged lazy vars,
        # then release.
        if self._store is not None:
            self._flush_block()
            self._pad_lazy_vars()
        self._store = None
        self._is_open = False

    @property
    def n_obs(self) -> int:
        # _obs_idx counts appended records (flushed + still buffered).
        return self._obs_idx


# ---------------------------------------------------------------------------
# Public API: TrajectoryWriter
# ---------------------------------------------------------------------------

class TrajectoryWriter:
    """Streaming trajectory writer with restart checkpoints.

    Backend is auto-detected from the file extension:
    ``.nc`` → NetCDF4, ``.zarr`` → Zarr.

    Parameters
    ----------
    path : str
        Output file path (``.nc`` or ``.zarr``).
    n_particles : int
        Number of particles (fixed for the run).
    metadata : dict or None
        Optional key-value pairs stored as global attributes.
    sample_var_attrs : dict or None
        Optional ``{var_name: {attr: value, ...}}`` map of CF attributes
        (e.g. ``units``, ``long_name``) applied to lazily-created
        sampled-field variables when they first appear via
        ``append(..., sampled=...)``.
    flush_every : int
        NetCDF backend only.  ``0`` (default) keeps the file open for the
        whole run and ``sync()``\\s after every append (original behaviour).
        ``N > 0`` buffers ``N`` record points in memory, then opens the file
        in append mode, writes the batch, and closes it — so the file holds
        no HDF5 write lock between flushes and another process can open it
        read-only mid-run.  Output is byte-identical to streaming mode; only
        the on-disk flush cadence differs.  Ignored by the Zarr backend
        (already lock-free).
    float32 : bool
        Keyword only.  ``True`` writes the per-record float variables
        (``lon``, ``lat``, ``z``, ``vel_u``, ``vel_v``, ``vel_w``, every
        sampled field and every module property) as float32 —
        ``numpy.float32`` of each float64 value — and the global attribute
        ``output_float32 = 1``; ``time``, the ``release_*`` variables and
        the restart block stay float64.
        ``False`` (default): every float variable float64, the store
        byte-identical to a writer built without the keyword.  The value is
        kept as the read-only attribute :attr:`float32`; :meth:`reopen`
        refuses a store written with the other precision.

    Examples
    --------
    >>> with TrajectoryWriter("out.zarr", n_particles=100) as w:
    ...     for step in range(n_steps):
    ...         state = step_fn(state, vel, mesh, dt, time_dir)
    ...         w.append(state, time_value=step * dt)
    ...         if step % 50 == 0:
    ...             w.write_checkpoint(state, step, file_idx)
    """

    def __init__(self, path: str, n_particles: int,
                 metadata: Optional[Dict[str, object]] = None,
                 sample_var_attrs: Optional[Dict[str, dict]] = None,
                 flush_every: int = 0, *, float32: bool = False):
        self.path = path
        self.n_particles = n_particles
        self.metadata = metadata
        self._float32 = bool(float32)
        ext = Path(path).suffix.lower()
        if ext == ".zarr" or path.endswith(".zarr"):
            # Zarr is already lock-free and readable mid-run (chunks are
            # separate files), so ``flush_every`` is a NetCDF-only concern and
            # is intentionally ignored here.
            self._backend = _ZarrBackend(path, n_particles, metadata,
                                         sample_var_attrs,
                                         float32=self._float32)
        else:
            self._backend = _NetCDF4Backend(path, n_particles, metadata,
                                            sample_var_attrs,
                                            flush_every=flush_every,
                                            float32=self._float32)

    @property
    def float32(self) -> bool:
        """``True`` when the record float variables are written as float32
        (the constructor's ``float32``)."""
        return self._float32

    def open(self) -> TrajectoryWriter:
        """Create the file and define arrays/variables.

        Returns self for chaining.
        """
        self._backend.open()
        return self

    def reopen(self, n_records: int, *, run_record: str,
               last_time: Optional[float],
               properties: Sequence[str] = ()) -> TrajectoryWriter:
        """Open an existing format-2 store to continue it after a checkpoint
        that holds ``n_records`` records — instead of :meth:`open`.

        Refused with ``ValueError`` (naming the path and the field) when the
        path is missing, the store is not output format 2, its global
        attribute ``kelp_run_record`` is absent or differs from
        ``run_record`` ("written by another run"), its ``trajectory`` size
        differs from ``n_particles``, its ``lon`` dtype differs from this
        writer's record dtype (``float32``: a store is continued only with
        the precision it was written with), ``time`` or a ``(trajectory,
        time)`` variable holds fewer than ``n_records`` records, a Zarr chunk
        shape differs from this writer's, or (``n_records > 0``)
        ``time[n_records - 1]`` differs from ``last_time`` bit for bit ("the
        record clock differs"), or (``n_records > 0``) the store lacks the
        record variable of a name in ``properties`` (the module properties the
        run writes, :meth:`declare_properties`; the message names the records
        the store holds).  Nothing is written before every check has passed.

        Records past ``n_records`` (written after the checkpoint by a job
        that was killed) are dropped: Zarr arrays are truncated in place;
        a NetCDF file is rewritten once as a truncated copy in the same
        directory, and ``<path>.trunc*`` leftovers are removed.  The writer
        then continues at record ``n_records``; the setup calls of a run
        (:meth:`set_global_attr`, :meth:`set_time_units`,
        :meth:`set_trajectory_ids`, :meth:`write_release`,
        :meth:`declare_velocity`, :meth:`declare_expired_status`,
        :meth:`declare_statuses`) may be repeated with the same values.  Returns self.
        """
        n = int(n_records)
        if n < 0:
            raise ValueError(f"reopen: n_records must be >= 0, got {n}")
        self._backend.reopen(n, str(run_record), last_time,
                             tuple(str(p) for p in properties))
        return self

    def flush(self) -> None:
        """Put every record appended so far on disk, keeping the writer open.

        Zarr: the buffered records are written and the lazy arrays padded
        to the record count; NetCDF: the buffered batch is written
        (``flush_every > 0``) or the open file synced.  The data written
        are the same as without the call.
        """
        self._backend.flush()

    def append(self, state: ParticleState, time_value: float,
               sampled: Optional[Dict[str, np.ndarray]] = None) -> None:
        """Write one observation (snapshot) for all particles.

        Parameters
        ----------
        state : ParticleState
            Current particle state.  ``u``/``v`` and ``w`` create the
            ``vel_u/vel_v`` and ``vel_w`` variables independently on first
            use (no ``vel_w`` without ``w``); a record without them writes
            NaN once they exist.
        time_value : float
            Seconds, in the units set by :meth:`set_time_units` (default
            ``"seconds"`` without an epoch).
        sampled : dict or None
            Optional ``{var_name: (P,) array}`` of sampled scalar values.
            Variables are created lazily on first use (after the fixed
            schema), so a run without sampling produces a byte-identical
            file; a record that lacks an existing one writes NaN.  Reserved
            names (schema vars, ``release_*``, ``restart_`` prefix) raise
            ``ValueError``.  Every per-particle array must be
            ``(n_particles,)`` (``ValueError`` before anything is written).
        """
        _check_record(state, sampled, self.n_particles)
        if not np.isfinite(float(time_value)):
            raise ValueError(
                f"append: time_value must be finite, got {time_value!r} — "
                "under CF time units a NaN decodes to the epoch")
        self._backend.append(state, time_value, sampled)

    def set_time_units(self, units: str, calendar: Optional[str] = None,
                       origin_note: Optional[str] = None,
                       cycle_period: Optional[float] = None) -> None:
        """Set the attributes of the ``time`` coordinate (spec §4).

        ``units`` ``"seconds since YYYY-MM-DD hh:mm:ss"`` (with ``calendar``)
        adds ``standard_name = "time"`` and ``axis = "T"``; bare
        ``"seconds"`` (a forcing without a calendar epoch) carries
        ``origin_note`` as ``time_origin`` instead.  ``cycle_period``
        (seconds, ``on_exhausted: cycle``) adds ``forcing_cycle_period`` and a
        ``comment``.  ``release_time``, when written, gets the same units
        and calendar.  Call before the first :meth:`append`; a writer used
        without it writes ``units = "seconds"``.
        """
        self._backend.set_time_units(str(units), calendar, origin_note,
                                     cycle_period)

    def set_depth_comment(self, text: str) -> None:
        """Set the ``comment`` of ``z``: what its metres are counted from, in a
        run whose layers move (other runs write none)."""
        self._backend.set_depth_comment(str(text))

    def write_release(self, lon, lat, z, time) -> None:
        """Write the per-particle release variables (spec §5).

        ``lon``/``lat`` geographic degrees, ``z`` metres positive down,
        ``time`` seconds in the units of ``time`` (the instant the particle
        starts moving); each a ``(n_particles,)`` array, else ``ValueError``.
        Rewriting overwrites the values.
        """
        arrs = [_check_length(f"write_release: {name}", a, self.n_particles)
                for name, a in zip(_RELEASE_NAMES, (lon, lat, z, time))]
        if not np.all(np.isfinite(np.asarray(arrs[3], dtype=np.float64))):
            raise ValueError(
                "write_release: release_time must be finite — under CF time "
                "units a NaN decodes to the epoch, not to a missing value")
        self._backend.write_release(*arrs)

    def declare_velocity(self, w: bool = False,
                         long_names: Optional[Mapping[str, str]] = None) -> None:
        """Create ``vel_u``/``vel_v`` (and ``vel_w`` when ``w``) now,
        NaN-filled, instead of at the first record that carries a velocity.

        ``run_single_realization`` calls it (``w`` = a 3-D run), so every
        file of a run — each chain segment, each shard — has the same
        variable set: a segment resumed when every particle is already dead
        records no velocity and, created lazily, would lack the variables.
        Records without a velocity read NaN either way.  ``long_names``
        (variable -> text) replaces the ``long_name`` where the modules of the
        run change what a velocity holds
        (:func:`kelp.engine.registry.velocity_long_names`); without it every
        attribute is that of a run without modules.
        """
        self._backend.declare_velocity(bool(w), long_names)

    def declare_properties(self, specs: Sequence[PropertySpec]) -> None:
        """Create one ``(trajectory, time)`` variable per module property
        now, NaN-filled, before the first record.

        Each spec gives a variable named after the property, a float one in
        the record dtype (float32 under ``float32``), an integer one (int8,
        uint8, int32, int64) in its own dtype with ``_FillValue`` the netCDF
        default fill of that dtype (``NC_FILL``; also under ``float32``), with
        the attributes ``units``, ``standard_name`` and ``long_name`` of the
        spec when set, the ``comment`` "per-particle module property",
        ``coordinates = "lat lon z"`` and, with ``flags``, ``flag_values`` and
        ``flag_meanings``.  The record code then writes each property at every
        record: the value given under its name in ``append(...,
        sampled=...)``, NaN (an integer property: its fill) when a record
        lacks it.  ``run_single_realization``
        calls it with the written properties of its modules, right after
        :meth:`declare_velocity`, so every file of a run (each realization,
        each shard, each resumed leg, a leg that writes no record) holds the
        variables.

        A property whose variable the store already holds (found by
        :meth:`reopen`) is left as it is, so the call may be repeated.
        Refused before anything is created: a spec that is not a
        :class:`~kelp.core.properties.PropertySpec` (``TypeError``), a dtype
        other than float64, float32, int8, uint8, int32 or int64, a name of
        the trajectory schema or
        starting with ``restart_`` (``ValueError``), a writer that is not
        open (``RuntimeError``), and a property without a variable in a
        store that already holds records (``ValueError``: "cannot continue
        <path>: the store holds <n> records and no variable '<name>'"), so
        no store mixes records with and without a property.
        """
        self._backend.declare_properties(_checked_property_specs(specs))

    def declare_summaries(self, specs: Sequence[PropertySpec]) -> None:
        """Create one ``(trajectory,)`` variable per module property of scope
        ``"trajectory"`` now, holding the spec's initial value.

        Each variable is named after the property and has the property's own
        dtype (any of ``PROPERTY_DTYPES``; a float64 property stays float64
        under ``float32``, as the ``release_*`` variables do), the
        attributes ``units``, ``standard_name`` and ``long_name`` of the spec
        when set, ``comment`` (the spec's, else "per-particle module
        property"), ``flag_values`` / ``flag_meanings`` from the spec's
        ``flags``, and neither ``coordinates`` nor ``_FillValue``: every value
        is defined (Zarr: the fill value is the initial value).  A variable
        the store already holds (a reopened store) is kept with its values,
        so the call may be repeated; one of another shape or dtype is refused
        (``ValueError``).  ``run_single_realization`` calls it right after
        :meth:`declare_properties`, for a fresh and a reopened writer alike.
        Refused before anything is created: a spec that is not a
        :class:`~kelp.core.properties.PropertySpec` (``TypeError``), a scope
        other than ``"trajectory"``, a name of the trajectory schema or
        starting with ``restart_`` (``ValueError``), a writer that is not
        open (``RuntimeError``).
        """
        self._backend.declare_summaries(_checked_summary_specs(specs))

    def write_summaries(self, values: Dict[str, np.ndarray]) -> None:
        """Write the per-trajectory variables: ``values`` maps a declared
        name (:meth:`declare_summaries`) to its ``(n_particles,)`` array of
        the declared dtype (the particles the file holds, already selected).

        The whole variable is overwritten: NetCDF synced (as a checkpoint
        is), Zarr written at once (lock-free, readable mid-run).  Refused
        with ``ValueError`` before anything is written: a name not declared,
        an array of another shape or dtype.
        """
        self._backend.write_summaries(_checked_summary_values(
            values, self._backend._summaries, self.n_particles))

    def declare_expired_status(self) -> None:
        """Replace the ``status`` variable's ``flag_values`` and
        ``flag_meanings`` attributes to include the expired status code.

        Leaves ``long_name`` and ``coordinates`` unchanged.  Writers that
        never call this method keep the four-code attributes written at
        :meth:`open`.
        """
        self._backend.declare_expired_status()

    def declare_statuses(self, codes, *, surfaced_moves: bool = True) -> None:
        """Replace the ``status`` variable's ``flag_values`` and
        ``flag_meanings`` attributes with exactly the status codes ``codes``.

        ``codes`` is an iterable of integer :class:`ParticleStatus` codes
        (``int``, ``numpy.integer`` or enum members; read once) that holds
        1-4; it is sorted and made unique, and both attributes are formed
        from that one tuple, so they always align (``flag_meanings`` by
        :func:`~kelp.core.particles.status_to_string`).  Refused with
        ``ValueError`` before any attribute is written: a ``bool`` or
        ``numpy.bool_``, a value that is not an integer, a code that is not a
        ``ParticleStatus`` value, codes without one of 1-4.  Leaves
        ``long_name`` and ``coordinates`` of ``status`` unchanged; with a
        status 6-8 the ``long_name`` of ``failure_reason`` is "reason of the
        particle's status", since such a particle has a reason and no failure.  ``(1, 2, 3, 4, 5)``
        writes what :meth:`declare_expired_status` writes.
        ``run_single_realization`` calls it, after
        :meth:`declare_expired_status`, only when the run's modules declare
        a status 6-8.  With SURFACED (6) among ``codes``, the ``comment`` of
        ``vel_u`` and ``vel_v`` says they are kept while the particle was
        ALIVE or SURFACED through the step (a surfaced particle drifts with
        the flow), in either call order: the variables that exist get it
        now, the ones created later (:meth:`declare_velocity` or the first
        record) at their creation; ``vel_w`` keeps the ALIVE text.
        ``surfaced_moves=False`` (no particle can become SURFACED: the run's
        vertical column step does not run and no ``post_step`` kernel may
        propose SURFACED) keeps the ALIVE text on all three while the flags
        still list SURFACED.
        """
        self._backend.declare_statuses(_checked_status_codes(codes),
                                       surfaced_moves=bool(surfaced_moves))

    def declare_reasons(self, codes) -> None:
        """Set the ``failure_reason`` variable's ``flag_values`` and
        ``flag_meanings`` attributes to exactly the reason codes ``codes``.

        ``codes`` is an iterable of integer :class:`StatusReason` codes
        (``int``, ``numpy.integer`` or enum members; read once) that holds
        0-4; it is sorted and made unique, and both attributes are formed from
        that one tuple (``flag_meanings`` by
        :func:`~kelp.core.particles.failure_reason_to_string`).  The variable
        is created at the first record that carries reasons: the attributes
        are set now when it exists, else at its creation; calling it again
        (a reopened store) writes the same values.  Refused with
        ``ValueError`` before any attribute is written: a ``bool`` or
        ``numpy.bool_``, a value that is not an integer, a code that is not a
        ``StatusReason`` value, codes without one of 0-4.  Leaves
        ``long_name`` and ``coordinates`` unchanged.
        ``run_single_realization`` calls it only when the run's modules
        declare a reason beyond 0-4 (e.g. ``ICE_ABSENT``, ``LANDFAST``); a
        writer that never calls it writes the flags 0-4 of earlier versions.
        """
        self._backend.declare_reasons(_checked_reason_codes(codes))

    def set_trajectory_ids(self, ids) -> None:
        """Overwrite the ``trajectory`` coordinate (default ``0..P-1``), e.g.
        with the global IDs ``particle_offset + arange(P)`` of a shard.
        ``ids`` must be ``(n_particles,)``, else ``ValueError``."""
        ids = _check_length("set_trajectory_ids: ids", ids, self.n_particles)
        self._backend.set_trajectory_ids(_check_trajectory_ids(ids))

    def write_checkpoint(self, state: ParticleState, step_i: int,
                         file_idx: int, wet_streak=None,
                         rotation_angles=None, release_step=None) -> None:
        """Save restart checkpoint (overwrites previous).

        ``wet_streak`` (optional, int32 ``(P,)``) is the beaching
        consecutive-wet-step counter; persisted lazily as
        ``restart_wet_streak`` only when supplied (mirrors
        ``restart_failure_reason``).  ``None`` → ``state.extras["wet_streak"]``
        when the state carries it, else no beaching array written; a given
        keyword wins over the state.

        Every other property of ``state.extras`` (``kelp.core.properties``)
        is stored as ``restart_extra_<name>`` in its own dtype, in name order
        after every other restart array, and listed in ``restart_optional``;
        a property whose variable already exists with another dtype is
        refused (``ValueError``) before the previous checkpoint is touched.

        ``release_step`` (optional, int32 ``(P,)``) is the delayed-release
        per-particle activation step (TODO 2.5); persisted lazily as
        ``restart_release_step`` only when supplied, so resuming a staggered
        run restores the schedule (and the ``NOT_RELEASED`` statuses ride in
        ``restart_status``).  ``None`` → no array written.

        ``rotation_angles`` (optional, ``(alpha, beta, gamma)`` degrees) is
        the mesh coordinate frame the checkpointed (rotated) state lives
        in; stored as the scalar attributes ``restart_rotation_alpha/beta/
        gamma`` only when supplied.  ``None`` → no attribute written
        (geographic run; ``load_restart`` returns ``rotation_angles=None``).
        Resume validation: :func:`kelp.tracking._validate_restart_frame`.

        The restart block is created by the first call (the validity flag
        first, written 0); ``state.release_lon/lat/z`` (mesh frame), when
        set, are stored as ``restart_release_lon/lat/z`` like ``elem``.
        """
        # Auto-persist the delayed-release schedule from the state (mirrors how
        # failure_reason is read from the state in the backend): a checkpoint
        # must never reload NOT_RELEASED particles with release_step=None, or
        # they would never activate.  An explicit kwarg overrides.
        if release_step is None:
            release_step = state.release_step
        # the beaching streak: the keyword wins over state.extras
        wet = _resolve_wet_streak(state, wet_streak)
        # lengths checked before the validity flag is cleared: a bad call
        # leaves the previous checkpoint valid
        _check_checkpoint(state, wet, release_step, self.n_particles)
        self._backend.write_checkpoint(
            state, step_i, file_idx, wet, rotation_angles, release_step)

    def set_global_attr(self, name: str, value) -> None:
        """Write a single global attribute on the open file.

        Mirrors how ``metadata`` is written at :meth:`open`; usable after
        ``open()`` for provenance a caller could not supply at construction
        (e.g. ``rotation_angles`` for a direct ``run_single_realization`` /
        ``track_particles`` caller).  Setting an existing key overwrites it.
        """
        self._backend.set_global_attr(name, value)

    def close(self) -> None:
        """Flush and close."""
        self._backend.close()

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *exc):
        self.close()

    @property
    def n_obs(self) -> int:
        """Number of observations written so far."""
        return self._backend.n_obs


# ---------------------------------------------------------------------------
# Readers
# ---------------------------------------------------------------------------

def _detect_format(path: str) -> str:
    """Return 'zarr' or 'netcdf4' based on path."""
    if Path(path).suffix.lower() == ".zarr" or path.endswith(".zarr"):
        return "zarr"
    return "netcdf4"


#: The in-run statistics state of a standalone restart: one variable per
#: array, its non-particle dims namespaced by item, the JSON description in
#: one global attribute.
_STATS_VAR = "restart_stats__{item}__{name}"
_STATS_DIM = "restart_stats_dim__{item}__{dim}"
_STATS_ATTR = "restart_statistics"


def _json_default(obj):
    """numpy scalars and arrays as plain values for ``json.dumps``."""
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"{type(obj).__name__} is not JSON serialisable")


def _put_restart_statistics(ds, payload: dict, n_particles: int) -> None:
    """Write a statistics restart payload into an open standalone restart.

    One variable ``restart_stats__<item>__<name>`` per array of
    ``payload["arrays"]``: a leading logical dim ``particle`` is the file's
    ``trajectory`` dim, every other logical dim ``<d>`` of an array of
    ``<item>`` the file dim ``restart_stats_dim__<item>__<d>``.  Boolean
    arrays are stored as ``i1``.  The global attribute ``restart_statistics``
    holds the JSON of ``payload["meta"]`` with ``"arrays": {item: {name:
    {"dims": [logical dims], "dtype": numpy dtype string}}}``.  An array
    given as a plain numpy array (the form :func:`load_restart` returns)
    takes its logical dims from ``payload["meta"]["arrays"]``, so a loaded
    statistics state is written again unchanged.
    """
    import json
    spec: Dict[str, Dict[str, dict]] = {}
    described = (payload.get("meta") or {}).get("arrays") or {}
    for item, arrays in (payload.get("arrays") or {}).items():
        spec[str(item)] = {}
        for name, arr in arrays.items():
            where = f"write_restart_file: statistics array {item}.{name}"
            if hasattr(arr, "dims"):
                data = np.asarray(arr.data)
                dims = tuple(str(d) for d in arr.dims)
            else:                     # loaded: the dims are in meta["arrays"]
                info = (described.get(item) or {}).get(name)
                if info is None:
                    raise ValueError(f"{where} is a plain array and meta['arrays'] gives "
                                     "no dims for it; valid: a StateArray, or the "
                                     "statistics of load_restart(path) as returned")
                data = np.asarray(arr)
                dims = tuple(str(d) for d in info["dims"])
            if data.ndim != len(dims):
                raise ValueError(f"{where} has {data.ndim} dims, {len(dims)} dim names "
                                 f"({dims})")
            if data.dtype.kind not in "biuf":
                raise ValueError(f"{where} has the dtype {data.dtype}; valid: boolean, "
                                 "integer or floating point")
            if "particle" in dims[1:]:
                raise ValueError(f"{where}: the dim 'particle' must be the leading dim "
                                 f"({dims})")
            file_dims = []
            for k, d in enumerate(dims):
                if k == 0 and d == "particle":
                    if data.shape[0] != n_particles:
                        raise ValueError(f"{where} holds {data.shape[0]} particles, the "
                                         f"restart {n_particles}")
                    file_dims.append("trajectory")
                    continue
                fd = _STATS_DIM.format(item=item, dim=d)
                if fd in ds.dimensions:
                    if len(ds.dimensions[fd]) != data.shape[k]:
                        raise ValueError(f"{where}: dim {d!r} has length {data.shape[k]}, "
                                         f"another array of item {item!r} gives it "
                                         f"{len(ds.dimensions[fd])}")
                else:
                    ds.createDimension(fd, data.shape[k])
                file_dims.append(fd)
            stored = data.astype("i1") if data.dtype.kind == "b" else data
            var = ds.createVariable(_STATS_VAR.format(item=item, name=name), stored.dtype,
                                    tuple(file_dims), fill_value=False)
            if data.ndim == 0:
                var.assignValue(stored)
            elif data.size:
                var[...] = stored
            spec[str(item)][str(name)] = {"dims": list(dims), "dtype": data.dtype.str}
    meta = dict(payload["meta"])
    meta["arrays"] = spec
    ds.setncattr(_STATS_ATTR, json.dumps(meta, allow_nan=False, default=_json_default))


def _load_restart_statistics(ds) -> Optional[dict]:
    """The statistics state of an open standalone restart, or None without one."""
    import json
    if _STATS_ATTR not in ds.ncattrs():
        return None
    meta = json.loads(ds.getncattr(_STATS_ATTR))
    arrays: Dict[str, Dict[str, np.ndarray]] = {}
    for item, names in (meta.get("arrays") or {}).items():
        arrays[item] = {}
        for name, info in names.items():
            var = ds.variables[_STATS_VAR.format(item=item, name=name)]
            var.set_auto_maskandscale(False)
            arrays[item][name] = np.array(var[...]).astype(np.dtype(info["dtype"]),
                                                           copy=False)
    return {"meta": meta, "arrays": arrays}


def write_restart_file(path: str, state, step_i: int, file_idx: int, *,
                       wet_streak=None, rotation_angles=None,
                       release_step=None, particle_offset=None,
                       uv_vertical=None, statistics: Optional[dict] = None,
                       max_age_steps: Optional[int] = None,
                       run_record: Optional[str] = None,
                       n_records: Optional[int] = None,
                       sim_time: Optional[float] = None,
                       t_g0: Optional[float] = None) -> None:
    """Write a STANDALONE restart checkpoint (NetCDF) — readable by
    :func:`load_restart`.

    Unlike ``TrajectoryWriter.write_checkpoint`` (which embeds the ``restart_*``
    variables inside a trajectory output and overwrites them each call), this
    writes a self-contained file holding the full state for a bit-identical
    resume.  Use it to drop one numbered restart file per checkpoint into a
    dedicated restart directory (kept, never overwritten).

    Parameters mirror ``write_checkpoint``: ``state`` (ParticleState), the
    global ``step_i`` and ``file_idx`` bookkeeping, plus the optional beaching
    ``wet_streak`` (falls back to ``state.extras["wet_streak"]``), the
    rotated-frame ``rotation_angles`` (alpha, beta, gamma), and the
    delayed-release ``release_step`` (falls back to ``state.release_step``).
    Every other property of ``state.extras`` is stored as
    ``restart_extra_<name>`` in its own dtype (created with
    ``fill_value=False``), in name order after every other per-particle
    array, and listed in ``restart_optional``.
    ``particle_offset`` (a shard's first global particle index, the key of its
    random draws) is stored as the attribute ``restart_particle_offset``.
    ``uv_vertical`` (the run's ``mode.uv_vertical``) is stored as the
    attribute ``restart_uv_vertical`` when it is ``"linear"``; ``None`` and
    ``"layer"`` store nothing (a file without it means ``"layer"``).
    ``max_age_steps`` (the resolved maximum particle age in steps) is stored
    as the attribute ``restart_max_age_steps`` when not ``None``; ``None``
    writes no attribute.
    The resume attributes, each written only when given: ``run_record``
    (the canonical JSON that identifies the run) as ``restart_run_record``,
    ``n_records`` (the records in the trajectory store at this checkpoint)
    as the int64 ``restart_n_records``, ``sim_time`` (the exact simulation
    time after the step) as the float64 ``restart_sim_time`` and ``t_g0``
    (the exact record clock origin) as the float64 ``restart_t_g0``.
    ``state.release_lon/lat/z``, when set, are stored as
    ``restart_release_lon/lat/z`` (read from the state like ``elem``).

    ``statistics`` (the payload ``StatisticsSet.commit`` returns: ``{"meta":
    {...}, "arrays": {item: {name: StateArray}}}``, or the ``statistics``
    of :func:`load_restart` as returned) adds the in-run statistics state:
    one variable ``restart_stats__<item>__<name>`` per array (a leading
    logical dim ``particle`` is the ``trajectory`` dim, any
    other logical dim ``<d>`` the dim ``restart_stats_dim__<item>__<d>``) and
    the attribute ``restart_statistics`` (the JSON of ``meta`` with the
    logical dims and dtype of every array under ``"arrays"``).  With it the
    statistics store's ``_fault("restart")`` kill point is called once, after
    everything is written and before the rename.  Without it the file holds
    exactly what it held before the statistics existed.

    The file is written to ``<path>.tmp<pid>``, closed, fsynced and then
    renamed into place, so an interrupted write never replaces the previous
    restart and the renamed file is on the storage device.

    Raises
    ------
    ValueError
        When a per-particle array's length differs from ``len(state.lon)``
        (e.g. a state sliced field by field — use ``ParticleState.subset``);
        nothing is written and an existing ``path`` is kept.
    """
    import netCDF4
    P = int(np.asarray(state.lon).shape[0])
    _check_release_triplet(state, "write_restart_file")
    _check_extra_kinds(state, "write_restart_file")
    # Written to a temporary sibling and renamed into place only after a
    # clean close: an interrupted write never replaces (or destroys) the
    # previous restart at ``path`` (review 2026-09-22).
    tmp = f"{path}.tmp{os.getpid()}"
    ds = netCDF4.Dataset(tmp, "w")
    ok = False

    def _put(name, dtype, val, fill=None):
        arr = _check_length(f"write_restart_file: {name}", val, P)
        ds.createVariable(name, dtype, ("trajectory",), fill_value=fill)[:] = arr

    wet_streak = _resolve_wet_streak(state, wet_streak)

    try:
        ds.createDimension("trajectory", P)
        for name, dtype, val in (
            ("restart_lon", "f8", state.lon),
            ("restart_lat", "f8", state.lat),
            ("restart_z", "f8", state.z),
            ("restart_status", "i4", state.status),
            ("restart_nearest_node", "i4", state.nearest_node),
        ):
            _put(name, dtype, val)
        for name in ("restart_step_i", "restart_file_idx", "restart_valid"):
            ds.createVariable(name, "i4")
        ds.variables["restart_step_i"][...] = int(step_i)
        ds.variables["restart_file_idx"][...] = int(file_idx)
        ds.variables["restart_valid"][...] = 0
        if state.failure_reason is not None:
            _put("restart_failure_reason", "i1", state.failure_reason)
        rs = release_step if release_step is not None else getattr(
            state, "release_step", None)
        if rs is not None:
            _put("restart_release_step", "i4", rs)
        el = getattr(state, "elem", None)
        if el is not None:
            _put("restart_elem", "i4", el)
        for name, attr in (("restart_release_lon", "release_lon"),
                           ("restart_release_lat", "release_lat"),
                           ("restart_release_z", "release_z")):
            arr = getattr(state, attr, None)
            if arr is not None:
                _put(name, "f8", arr)
        if wet_streak is not None:
            _put("restart_wet_streak", "i4", wet_streak)
        for name, arr in _module_extras(state):
            _put(restart_variable(name), arr.dtype, arr, fill=False)
        if rotation_angles is not None:
            a, b, g = (float(x) for x in rotation_angles)
            ds.setncattr("restart_rotation_alpha", a)
            ds.setncattr("restart_rotation_beta", b)
            ds.setncattr("restart_rotation_gamma", g)
        if particle_offset is not None:
            ds.setncattr("restart_particle_offset", int(particle_offset))
        if uv_vertical is not None and str(uv_vertical) != "layer":
            ds.setncattr("restart_uv_vertical", str(uv_vertical))
        if max_age_steps is not None:
            ds.setncattr("restart_max_age_steps", int(max_age_steps))
        if run_record is not None:
            ds.setncattr("restart_run_record", str(run_record))
        if n_records is not None:
            ds.setncattr("restart_n_records", np.int64(n_records))
        if sim_time is not None:
            ds.setncattr("restart_sim_time", np.float64(sim_time))
        if t_g0 is not None:
            ds.setncattr("restart_t_g0", np.float64(t_g0))
        ds.setncattr("restart_optional", " ".join(
            _restart_optional_present(state, rs, wet_streak)))
        if statistics is not None:
            _put_restart_statistics(ds, statistics, P)
        ds.variables["restart_valid"][...] = 1
        if statistics is not None:
            from .statistics import store as _stats_store
            _stats_store._fault("restart")
        ok = True
    finally:
        try:
            ds.close()
        except Exception:
            ok = False
            raise
        finally:
            if ok:
                try:
                    _fsync_file(tmp)
                    os.replace(tmp, path)
                except BaseException:
                    _remove_quietly(tmp)
                    raise
            else:
                _remove_quietly(tmp)


def mark_restart_complete(path: str) -> None:
    """Mark a standalone restart as the end of a complete run.

    Copies ``path`` to ``<path>.tmp<pid>``, sets the attribute
    ``restart_run_complete = 1`` on the copy, closes and fsyncs it, and
    renames it into place; everything else in the file stays as it was.
    An interruption leaves the original file unchanged.

    Raises
    ------
    ValueError
        When ``path`` is missing or holds no valid checkpoint
        (``restart_valid`` is not 1).
    """
    import shutil
    import netCDF4 as nc4
    if not os.path.exists(path):
        raise ValueError(f"cannot mark {path} complete: the path is missing")
    with nc4.Dataset(path, "r") as ds:
        flag = (np.ma.filled(ds.variables["restart_valid"][:], 0).ravel()
                if "restart_valid" in ds.variables else np.zeros(0))
    if flag.size < 1 or int(flag[0]) != 1:
        raise ValueError(
            f"cannot mark {path} complete: restart_valid is not 1 (no valid "
            "checkpoint)")
    tmp = f"{path}.tmp{os.getpid()}"
    try:
        shutil.copyfile(path, tmp)
        with nc4.Dataset(tmp, "a") as ds:
            ds.setncattr("restart_run_complete", np.int32(1))
        _fsync_file(tmp)
        os.replace(tmp, path)
    except BaseException:
        _remove_quietly(tmp)
        raise


#: the resume attributes of a standalone restart
_RESUME_ATTRS = ("restart_run_record", "restart_n_records", "restart_sim_time",
                 "restart_t_g0", "restart_run_complete")


def _resume_attrs(attrs) -> dict:
    """The resume keys of :func:`load_restart` from a restart's attributes
    (absent: ``None``; ``run_complete``: ``False``)."""
    def _get(name, cast):
        return cast(attrs[name]) if name in attrs else None
    return {"run_record": _get("restart_run_record", str),
            "n_records": _get("restart_n_records", int),
            "sim_time": _get("restart_sim_time", float),
            "t_g0": _get("restart_t_g0", float),
            "run_complete": bool(int(attrs.get("restart_run_complete", 0))
                                 == 1)}


def load_restart(path: str) -> dict:
    """Load restart state from a trajectory file (NetCDF or Zarr).

    Parameters
    ----------
    path : str
        Path to the trajectory file.

    Returns
    -------
    dict
        Keys: ``state`` (ParticleState), ``step_i`` (int), ``file_idx`` (int),
        ``wet_streak`` (int32 ``(P,)`` or ``None`` when not stored — the
        beaching consecutive-wet-step counter), ``rotation_angles``
        (``(alpha, beta, gamma)`` degrees or ``None`` — the coordinate
        frame the checkpointed state lives in; validate on resume with
        :func:`kelp.tracking._validate_restart_frame`), ``release_step``
        (int32 ``(P,)`` or ``None`` — the delayed-release activation steps;
        also attached to ``state.release_step`` so a resumed run continues
        the staggered schedule), ``particle_offset`` (int or ``None`` — the
        shard offset the random draws were keyed with: the standalone file's
        ``restart_particle_offset`` or the trajectory file's
        ``particle_offset`` attribute; ``None`` when neither is stored; pass it
        on as ``particle_offset=``, where ``None`` means 0), ``uv_vertical``
        (str or ``None`` — the ``mode.uv_vertical`` the checkpoint was written
        with: the standalone file's ``restart_uv_vertical`` or the trajectory
        file's ``uv_vertical`` attribute; ``None`` when neither is stored,
        which means ``"layer"``; validate on resume with
        :func:`kelp.tracking._validate_restart_uv_vertical`),
        ``max_age_steps`` (int or ``None`` — the resolved maximum particle age
        in steps: the standalone file's ``restart_max_age_steps`` or the
        trajectory file's ``max_age_steps`` attribute; ``None`` when neither is
        stored),
        ``run_record`` (str), ``n_records`` (int), ``sim_time`` and
        ``t_g0`` (float) — the resume attributes of
        :func:`write_restart_file`, ``None`` when not stored —
        ``run_complete`` (bool, set by :func:`mark_restart_complete`;
        ``False`` when not stored),
        ``statistics`` (the in-run statistics state of a standalone restart
        written with ``write_restart_file(..., statistics=...)``:
        ``{"meta": dict, "arrays": {item: {name: numpy.ndarray}}}``, the
        logical dims and dtype of every array in ``meta["arrays"]``; ``None``
        for a file without it, and always for a trajectory file's embedded
        block).
        The carried containing element (``restart_elem``, edge-walk
        tracking) is attached to ``state.elem`` when stored, and the release
        positions (``restart_release_lon/lat/z``, mesh frame) to
        ``state.release_lon/lat/z`` (``None`` for a restart written before
        output format 2).  The module properties (every
        ``restart_extra_<name>`` named in ``restart_optional``; none for a
        file without the attribute) are attached to ``state.extras``, each in
        its stored dtype; the beaching streak is returned only under
        ``wet_streak``, never in ``state.extras``.

    Raises
    ------
    ValueError
        If no valid checkpoint exists in the file: no ``restart_valid``
        variable (a format-2 file without checkpoints), or a flag that is
        not 1 — 0 (an interrupted checkpoint) or never written (masked).
    """
    fmt = _detect_format(path)

    failure_reason = None
    wet_streak = None
    rotation_angles = None
    release_step = None
    elem = None
    particle_offset = None
    uv_vertical = None
    max_age_steps = None
    statistics = None
    resume = None
    release = {}
    extras = {}
    if fmt == "zarr":
        import zarr
        store = zarr.open_group(path, mode="r")
        # an unwritten zarr i4 reads its fill value 0 (= invalid)
        if "restart_valid" not in store or store["restart_valid"][0] != 1:
            raise ValueError(f"No valid restart checkpoint in {path}")
        words = (str(store.attrs["restart_optional"]).split()
                 if "restart_optional" in store.attrs else None)
        listed = None if words is None else set(words)

        def _has(name):
            return name in store and (listed is None or name in listed)
        lon = np.array(store["restart_lon"][:], dtype=np.float64)
        lat = np.array(store["restart_lat"][:], dtype=np.float64)
        z = np.array(store["restart_z"][:], dtype=np.float64)
        status = np.array(store["restart_status"][:], dtype=np.int32)
        nearest_node = np.array(store["restart_nearest_node"][:], dtype=np.int32)
        step_i = int(store["restart_step_i"][0])
        file_idx = int(store["restart_file_idx"][0])
        if _has("restart_failure_reason"):
            failure_reason = np.array(
                store["restart_failure_reason"][:], dtype=np.int8,
            )
        if _has("restart_wet_streak"):
            wet_streak = np.array(
                store["restart_wet_streak"][:], dtype=np.int32,
            )
        if _has("restart_release_step"):
            release_step = np.array(
                store["restart_release_step"][:], dtype=np.int32,
            )
        if _has("restart_elem"):
            elem = np.array(store["restart_elem"][:], dtype=np.int32)
        for k in ("lon", "lat", "z"):
            if _has(f"restart_release_{k}"):
                release[k] = np.array(store[f"restart_release_{k}"][:],
                                      dtype=np.float64)
        for word in words or ():
            if word.startswith(RESTART_EXTRA_PREFIX):
                extras[word[len(RESTART_EXTRA_PREFIX):]] = np.asarray(
                    store[word][:])
        if "restart_rotation_alpha" in store.attrs:
            rotation_angles = (
                float(store.attrs["restart_rotation_alpha"]),
                float(store.attrs["restart_rotation_beta"]),
                float(store.attrs["restart_rotation_gamma"]),
            )
        for key in ("restart_particle_offset", "particle_offset"):
            if key in store.attrs:
                particle_offset = int(store.attrs[key])
                break
        for key in ("restart_uv_vertical", "uv_vertical"):
            if key in store.attrs:
                uv_vertical = str(store.attrs[key])
                break
        for key in ("restart_max_age_steps", "max_age_steps"):
            if key in store.attrs:
                max_age_steps = int(store.attrs[key])
                break
        resume = _resume_attrs(dict(store.attrs))
    else:
        import netCDF4 as nc4
        with nc4.Dataset(path, "r") as ds:
            # A created-but-never-written flag reads MASKED, and
            # ``masked != 1`` is masked (falsy) — fill it with 0 first.
            flag = (np.ma.filled(ds.variables["restart_valid"][:], 0).ravel()
                    if "restart_valid" in ds.variables else np.zeros(1))
            if flag.size < 1 or int(flag[0]) != 1:
                raise ValueError(f"No valid restart checkpoint in {path}")
            words = (str(ds.getncattr("restart_optional")).split()
                     if "restart_optional" in ds.ncattrs() else None)
            listed = None if words is None else set(words)

            def _has(name):
                return (name in ds.variables
                        and (listed is None or name in listed))
            lon = np.array(ds.variables["restart_lon"][:], dtype=np.float64)
            lat = np.array(ds.variables["restart_lat"][:], dtype=np.float64)
            z = np.array(ds.variables["restart_z"][:], dtype=np.float64)
            status = np.array(ds.variables["restart_status"][:], dtype=np.int32)
            nearest_node = np.array(ds.variables["restart_nearest_node"][:], dtype=np.int32)
            step_i = int(ds.variables["restart_step_i"][0])
            file_idx = int(ds.variables["restart_file_idx"][0])
            if _has("restart_failure_reason"):
                failure_reason = np.array(
                    ds.variables["restart_failure_reason"][:], dtype=np.int8,
                )
            if _has("restart_wet_streak"):
                wet_streak = np.array(
                    ds.variables["restart_wet_streak"][:], dtype=np.int32,
                )
            if _has("restart_release_step"):
                release_step = np.array(
                    ds.variables["restart_release_step"][:], dtype=np.int32,
                )
            if _has("restart_elem"):
                elem = np.array(
                    ds.variables["restart_elem"][:], dtype=np.int32,
                )
            for k in ("lon", "lat", "z"):
                if _has(f"restart_release_{k}"):
                    release[k] = np.array(
                        ds.variables[f"restart_release_{k}"][:],
                        dtype=np.float64)
            for word in words or ():
                if word.startswith(RESTART_EXTRA_PREFIX):
                    var = ds.variables[word]
                    var.set_auto_maskandscale(False)
                    extras[word[len(RESTART_EXTRA_PREFIX):]] = np.array(var[:])
            if "restart_rotation_alpha" in ds.ncattrs():
                rotation_angles = (
                    float(ds.getncattr("restart_rotation_alpha")),
                    float(ds.getncattr("restart_rotation_beta")),
                    float(ds.getncattr("restart_rotation_gamma")),
                )
            for key in ("restart_particle_offset", "particle_offset"):
                if key in ds.ncattrs():
                    particle_offset = int(ds.getncattr(key))
                    break
            for key in ("restart_uv_vertical", "uv_vertical"):
                if key in ds.ncattrs():
                    uv_vertical = str(ds.getncattr(key))
                    break
            for key in ("restart_max_age_steps", "max_age_steps"):
                if key in ds.ncattrs():
                    max_age_steps = int(ds.getncattr(key))
                    break
            statistics = _load_restart_statistics(ds)
            resume = _resume_attrs({k: ds.getncattr(k) for k in ds.ncattrs()
                                    if k in _RESUME_ATTRS})

    state = ParticleState(
        lon=lon, lat=lat, z=z,
        status=status, nearest_node=nearest_node,
        failure_reason=failure_reason,
        release_step=release_step,
        elem=elem,
        release_lon=release.get("lon"),
        release_lat=release.get("lat"),
        release_z=release.get("z"),
        extras=Extras(extras),
    )
    return {"state": state, "step_i": step_i, "file_idx": file_idx,
            "wet_streak": wet_streak, "rotation_angles": rotation_angles,
            "release_step": release_step, "particle_offset": particle_offset,
            "uv_vertical": uv_vertical, "statistics": statistics,
            "max_age_steps": max_age_steps, **resume}


def load_trajectories(path: str) -> dict:
    """Read a trajectory file (NetCDF or Zarr) into numpy arrays.

    Parameters
    ----------
    path : str
        Path to the trajectory file.

    Returns
    -------
    dict
        Keys: ``lon``, ``lat``, ``z``, ``status`` (shape ``(P, T)``),
        ``time`` (shape ``(T,)``, raw seconds — or, in a format-1 file,
        whatever that file stored), ``trajectory`` (shape ``(P,)``).
        Any extra ``vel_*`` / ``failure_reason`` diagnostics, any
        sampled-field and module-property record variables and the
        format-2 ``release_lon``, ``release_lat``, ``release_z``,
        ``release_time`` (shape ``(P,)``)
        present in the file are returned under their own names.  Reads both
        the format-2 layout ``(trajectory, time)`` and the format-1 layout
        ``(trajectory, obs)``; NetCDF fill values of float variables come
        back as NaN.  Float record variables come back in their stored
        dtype on both backends: float32 for a store written with
        ``float32=True``, float64 otherwise; the release variables are
        float64.  An integer module-property record variable comes back in
        its own dtype, its fill value (``_FillValue``) kept as stored.
    """
    fmt = _detect_format(path)

    vel_keys = ("vel_u", "vel_v", "vel_w")

    if fmt == "zarr":
        import zarr
        store = zarr.open_group(path, mode="r")
        n_particles = store["lon"].shape[0]
        result = {
            "lon": np.array(store["lon"][:]),
            "lat": np.array(store["lat"][:]),
            "z": np.array(store["z"][:]),
            "status": np.array(store["status"][:]),
            "time": np.array(store["time"][:]),
            "trajectory": np.array(store["trajectory"][:]),
        }
        for k in vel_keys:
            if k in store:
                result[k] = np.array(store[k][:])
        if "failure_reason" in store:
            result["failure_reason"] = np.array(store["failure_reason"][:])
        for k in _RELEASE_NAMES:
            if k in store:
                result[k] = np.array(store[k][:], dtype=np.float64)
        # Generic discovery: any remaining (trajectory, record) array
        # (sampled scalars), in either layout: match on the per-particle
        # 2-D shape; schema/restart names are already in result or skipped
        # by prefix.
        for name in store.array_keys():
            if name in result or name.startswith("restart_"):
                continue
            a = store[name]
            if a.ndim == 2 and a.shape[0] == n_particles:
                result[name] = np.array(a[:])
        return result
    else:
        import netCDF4 as nc4

        def _float(var):
            # netCDF4 returns a masked array for fill values (NaN-filled
            # variables, or unwritten cells of a format-1 file); collapse the
            # mask to plain NaN so callers see a float array.  A float32
            # variable (TrajectoryWriter(float32=True)) keeps its dtype, as
            # on the Zarr path; everything else is float64 as before.
            a = np.ma.filled(var[:], np.nan)
            if a.dtype == np.float32:
                return a
            return a.astype(np.float64)

        rec_dims = {("trajectory", "obs"), ("trajectory", "time")}
        with nc4.Dataset(path, "r") as ds:
            v = ds.variables
            result = {
                "lon": _float(v["lon"]),
                "lat": _float(v["lat"]),
                "z": _float(v["z"]),
                "status": np.array(v["status"][:]),
                "time": np.array(v["time"][:]),
                "trajectory": np.array(v["trajectory"][:]),
            }
            for k in vel_keys:
                if k in v:
                    result[k] = _float(v[k])
            if "failure_reason" in v:
                result["failure_reason"] = np.array(v["failure_reason"][:])
            for k in _RELEASE_NAMES:
                if k in v:
                    result[k] = _float(v[k])
            # Generic discovery: any remaining record variable (sampled
            # scalars), either layout.
            for name, var in v.items():
                if name in result or name.startswith("restart_"):
                    continue
                if tuple(getattr(var, "dimensions", ())) in rec_dims:
                    if var.dtype.kind in "iu":
                        # an integer module property: its own dtype, the
                        # fill kept (no mask)
                        var.set_auto_mask(False)
                        result[name] = np.array(var[:])
                    else:
                        result[name] = _float(var)
            return result


__all__ = [
    "OUTPUT_FORMAT",
    "TrajectoryWriter",
    "load_restart",
    "mark_restart_complete",
    "load_trajectories",
    "write_restart_file",
]
