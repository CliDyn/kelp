"""Per-particle properties: named ``(P,)`` arrays a run carries in
``ParticleState.extras``.

A property is declared by a :class:`PropertySpec` (name, dtype, initial
value and descriptive attributes).  The state carries the run's properties
in :class:`Extras`, a read-only mapping with sorted keys, through every step
function (``ParticleState.replace``), ``subset`` and ``snapshot``; the only
update path is ``ParticleState.with_extras``, which returns a new state.
The restart files checkpoint every property (``restart_variable`` gives the
variable name), so a resumed or sharded run continues them exactly.

The core property ``wet_streak`` (:data:`WET_STREAK`: the consecutive wet
steps of a stranded particle) is carried exactly when beaching is enabled;
its name is reserved for module specs.

This module imports only the standard library and numpy; the writers, the
statistics and the tracking layer import it, never the reverse.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Iterable, Iterator, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

#: dtypes a property may have (numpy names)
PROPERTY_DTYPES = ("float64", "float32", "int64", "int32", "int8", "uint8")
#: the largest magnitude of an ``int64`` property: every integer up to it is exact in the
#: float64 a driver passes to a kernel
INT64_EXACT = 2 ** 53
#: prefix of a module property's restart variable
RESTART_EXTRA_PREFIX = "restart_extra_"
#: the core properties and the restart variable each keeps from 1.3.0
CORE_RESTART_NAMES = {"wet_streak": "restart_wet_streak"}
#: names a property may not take: the trajectory schema (a superset of the
#: trajectory writer's reserved variable names) and the core properties
RESERVED_NAMES = frozenset({
    "lon", "lat", "z", "time", "status", "trajectory", "obs", "_scalar",
    "vel_u", "vel_v", "vel_w", "failure_reason",
    "release_lon", "release_lat", "release_z", "release_time", "release_step",
    "nearest_node", "u", "v", "w", "elem", "age",
}) | frozenset(CORE_RESTART_NAMES)

_NAME = re.compile(r"[a-z][a-z0-9_]{0,47}")
_FLAG_MEANING = re.compile(r"[a-z0-9_]+")
#: the scopes a property may have
PROPERTY_SCOPES = ("record", "trajectory")
#: the sources a property may start from instead of ``initial`` (``PropertySpec.initial_from``)
INITIAL_SOURCES = ("seed_weight",)
#: the fill value of each integer dtype in a record variable: the netCDF default fill
#: (netcdf.h NC_FILL_BYTE, NC_FILL_UBYTE, NC_FILL_INT, NC_FILL_INT64), the value of a record
#: where the property has none
NC_FILL = {"int8": -127, "uint8": 255, "int32": -2147483647, "int64": -9223372036854775806}


@dataclass(frozen=True)
class PropertySpec:
    """Declaration of one per-particle property.

    Attributes
    ----------
    name : str
        ``[a-z][a-z0-9_]{0,47}``; not in :data:`RESERVED_NAMES`, not
        starting with ``restart_``.
    dtype : str
        One of :data:`PROPERTY_DTYPES`.
    shape_tail : tuple of int
        Only ``()`` (one value per particle).
    initial : int or float
        The value every particle starts with (see :func:`check_property_specs`
        for the rule by dtype).
    units, standard_name, long_name : str or None
        Descriptive attributes.
    to_write : bool
        ``True``: written to the trajectory output; with ``scope="record"``
        at every record (float or integer dtype), with
        ``scope="trajectory"`` as one value per trajectory.
    scope : str
        ``"record"`` (default): a value per record, written as a
        ``(trajectory, time)`` variable when ``to_write``.
        ``"trajectory"``: one value per trajectory, written as a
        ``(trajectory,)`` variable in the property's own dtype (any dtype of
        :data:`PROPERTY_DTYPES`; needs ``to_write=True``).
    flags : tuple of (int, str) pairs or None
        CF ``flag_values`` and ``flag_meanings`` of an integer property of
        scope ``"trajectory"``, or of scope ``"record"`` written per record
        (no flag value equal to the dtype's fill, :data:`NC_FILL`).
    comment : str or None
        The ``comment`` attribute of a trajectory-scope variable; ``None``
        gives the default comment.
    restart : bool
        ``True`` (default): checkpointed and continued after a restart.
        ``False``: not in the embedded checkpoint or the standalone restart;
        the property starts at ``initial`` after a restart.  Needs
        ``scope="record"``; written to the output (``to_write=True``) it has
        one writer, the module's ``update_state`` kernel; not written, it is
        the value of one step that the module's ``post_step`` kernel writes
        and its ``post_resolve`` kernel reads (the module registry checks
        both patterns).
    initial_from : str or None
        ``"seed_weight"``: on a fresh run every particle, the ones not
        released yet included, starts at the weight of its seed row (the
        fifth column of the seed file, repeated for a pulsed release);
        ``initial`` holds where the file has no such column.  After a restart
        the restart's values continue.  Needs dtype ``float64``, scope
        ``"record"``, ``restart=True`` and a finite ``initial``; one property
        per run.  ``None`` (default): ``initial``.
    reset : bool
        ``True``: the value of one step, an amount that belongs to the step it
        was formed in.  Every slot is set to ``initial`` at the start of each
        step (:func:`reset_values`), so a particle no kernel writes in a step
        holds ``initial`` after it and not the amount of an earlier step.
        Needs scope ``"record"``, ``restart=True`` (the value of the last step
        is in the checkpoint) and no ``initial_from``.  ``False`` (default):
        the property is kept from step to step.
    """
    name: str
    dtype: str
    shape_tail: Tuple[int, ...] = ()
    initial: Union[int, float] = 0
    units: Optional[str] = None
    standard_name: Optional[str] = None
    long_name: Optional[str] = None
    to_write: bool = True
    scope: str = "record"
    flags: Optional[Tuple[Tuple[int, str], ...]] = None
    comment: Optional[str] = None
    restart: bool = True
    initial_from: Optional[str] = None
    reset: bool = False


#: the core property of the beaching model, carried exactly when beaching is on
WET_STREAK = PropertySpec("wet_streak", "int32", initial=0,
                          long_name="consecutive wet steps of a stranded particle",
                          to_write=False)


class Extras(Mapping):
    """Read-only mapping of property name to ``(P,)`` array, keys sorted.

    Built from a mapping or from ``(name, array)`` pairs; the arrays are
    kept as given (not copied).  No item assignment, no deletion; picklable
    and deep-copyable.  Compare two mappings key by key with
    ``numpy.array_equal``: ``==`` on two non-empty mappings compares arrays
    and raises for arrays longer than one.
    """

    __slots__ = ("_data",)

    def __init__(self, items: Union[Mapping, Iterable, None] = None) -> None:
        pairs = dict(items or ())
        for key in pairs:
            if not isinstance(key, str):
                raise TypeError(f"Extras: property name {key!r} is not a str")
        self._data = {k: pairs[k] for k in sorted(pairs)}

    def __getitem__(self, key: str) -> np.ndarray:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        inner = ", ".join(f"{k!r}: {np.asarray(v).dtype}[{np.shape(v)}]"
                          for k, v in self._data.items())
        return f"Extras({{{inner}}})"

    def __getstate__(self):
        return self._data

    def __setstate__(self, data) -> None:
        self._data = dict(data)


def _initial_refusal(spec: PropertySpec) -> Optional[str]:
    """Why ``spec.initial`` does not fit ``spec.dtype`` (None: it fits)."""
    x = spec.initial
    if isinstance(x, (bool, np.bool_)):
        return "a boolean is not a number of the property's dtype"
    if not isinstance(x, (int, float, np.integer, np.floating)):
        return f"a {type(x).__name__} is not a number"
    dt = np.dtype(spec.dtype)
    if dt.kind in "iu":
        if isinstance(x, (float, np.floating)):
            xf = float(x)
            if not np.isfinite(xf) or not xf.is_integer():
                return "an integer dtype takes a finite whole number"
            xi = int(xf)
        else:
            xi = int(x)
        info = np.iinfo(dt)
        if not info.min <= xi <= info.max:
            return f"outside [{int(info.min)}, {int(info.max)}]"
        return None
    try:
        xf = float(x)
    except OverflowError:
        return "not finite as a float"
    if np.isnan(xf) and (not spec.to_write or spec.scope == "trajectory"):
        # "none yet" of a property that is never written per record
        return None
    if np.isnan(xf):
        return ("a float dtype takes a finite number; NaN only for a property not "
                "written per record (to_write=False or scope='trajectory')")
    if not np.isfinite(xf):
        return "a float dtype takes a finite number"
    with np.errstate(over="ignore"):
        cast = dt.type(xf)
    if not np.isfinite(cast):
        return f"not finite after the cast to {spec.dtype}"
    return None


def _is_int(x) -> bool:
    return isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_))


def fill_value(spec: PropertySpec) -> Optional[int]:
    """The fill of ``spec``'s dtype in a record variable (:data:`NC_FILL`); None for a float
    dtype (whose records hold NaN where the property has none)."""
    return NC_FILL.get(str(spec.dtype))


def _record_integer(spec: PropertySpec) -> bool:
    """An integer property written per record (``to_write`` with scope ``"record"``)."""
    return (np.dtype(spec.dtype).kind in "iu" and spec.scope == "record"
            and bool(spec.to_write))


def _check_flags(spec: PropertySpec, where: str) -> None:
    """The rules of ``spec.flags`` (not None); ``ValueError`` naming the rule."""
    dt = np.dtype(spec.dtype)
    if dt.kind not in "iu" or not (spec.scope == "trajectory" or _record_integer(spec)):
        # an integer written per record takes flags too (PropertySpec.flags)
        raise ValueError(f"{where}: flags are allowed only on an integer property of scope "
                         "'trajectory', or of scope 'record' with to_write=True")
    flags = spec.flags
    pairs = isinstance(flags, tuple) and len(flags) > 0 and all(
        isinstance(f, tuple) and len(f) == 2 and _is_int(f[0]) and isinstance(f[1], str)
        for f in flags)
    if not pairs:
        raise ValueError(f"{where}: flags {flags!r}; valid: a non-empty tuple of (int value, "
                         "str meaning) pairs")
    info = np.iinfo(dt)
    seen = set()
    for value, meaning in flags:
        v = int(value)
        if v in seen:
            raise ValueError(f"{where}: flag value {v} is given twice")
        seen.add(v)
        if not info.min <= v <= info.max:
            raise ValueError(f"{where}: flag value {v} is outside [{int(info.min)}, "
                             f"{int(info.max)}] of {spec.dtype}")
        if not _FLAG_MEANING.fullmatch(meaning):
            raise ValueError(f"{where}: flag meaning {meaning!r} must match [a-z0-9_]+")
        fill = fill_value(spec)
        if _record_integer(spec) and v == fill:
            raise ValueError(f"{where}: flag value {v} equals the fill {fill} of a {spec.dtype} "
                             "record; valid: another flag value")


def _check_initial_from(spec: PropertySpec, where: str) -> None:
    """The rules of ``spec.initial_from`` (not None) on the property alone."""
    source = spec.initial_from
    if not isinstance(source, str) or source not in INITIAL_SOURCES:
        raise ValueError(f"{where}: initial_from {source!r}; valid: None or 'seed_weight'")
    if spec.dtype != "float64" or spec.scope != "record" or not spec.restart:
        raise ValueError(f"{where}: initial_from {source!r} needs dtype float64, scope 'record' "
                         "and restart=True")
    if not np.isfinite(spec.initial):
        raise ValueError(f"{where}: initial_from {source!r} needs a finite initial (the start "
                         "value without a weight column), got "
                         f"{spec.initial!r}")


def check_property_specs(specs: Iterable[PropertySpec]) -> Tuple[PropertySpec, ...]:
    """Check module property specs; return them sorted by name.

    Refused (``ValueError`` naming the property and the rule): a name that
    does not match ``[a-z][a-z0-9_]{0,47}``, a reserved name
    (:data:`RESERVED_NAMES`, ``wet_streak`` included: the core property is
    never passed here), a name starting with ``restart_``, a name declared
    twice, a dtype not in :data:`PROPERTY_DTYPES`, ``shape_tail != ()``, and
    an ``initial`` that does not fit the dtype: a boolean for any dtype; for
    an integer dtype anything but a finite whole number inside the dtype's
    range, and for ``int64`` a magnitude above ``2**53`` (:data:`INT64_EXACT`);
    for a float dtype anything not finite before and after the cast
    (``0.1`` for ``float32`` is accepted although it rounds) — NaN is accepted
    for a float property not written per record (``to_write=False`` or
    ``scope="trajectory"``), infinity never; a ``to_write`` that is not a bool
    (``int`` 0 and 1 included; ``numpy.bool_`` passes); a ``scope`` not in
    :data:`PROPERTY_SCOPES`; scope ``"trajectory"`` without ``to_write``;
    ``flags`` on anything but an integer property of scope ``"trajectory"`` or
    written per record (scope ``"record"``, ``to_write``),
    ``flags`` that are not a non-empty tuple of ``(int, str)`` pairs, a flag
    value given twice or outside the dtype's range, a flag meaning not
    matching ``[a-z0-9_]+``; a ``comment`` that is not a str or None; a
    ``restart`` that is not a bool; ``restart=False`` without scope
    ``"record"``; an ``initial_from`` that is neither ``None`` nor
    ``"seed_weight"``; ``initial_from`` without dtype ``float64``, scope
    ``"record"`` and ``restart=True``, with an ``initial`` that is not
    finite, or on two properties; a ``reset`` that is not a bool;
    ``reset=True`` without scope ``"record"`` and ``restart=True`` or with an
    ``initial_from``; on an integer property written per record,
    an ``initial`` value or a flag value equal to the dtype's fill
    (:data:`NC_FILL`).
    """
    out = []
    seen = set()
    seeded = None
    for spec in specs:
        if not isinstance(spec, PropertySpec):
            raise TypeError(f"check_property_specs: {spec!r} is not a PropertySpec")
        name = spec.name
        where = f"property {name!r}"
        if not isinstance(name, str) or not _NAME.fullmatch(name):
            raise ValueError(f"{where}: the name must match [a-z][a-z0-9_]{{0,47}}")
        if name in RESERVED_NAMES:
            raise ValueError(f"{where}: the name is reserved (a trajectory variable or "
                             "a core property)")
        if name.startswith("restart_"):
            raise ValueError(f"{where}: the name may not start with 'restart_'")
        if name in seen:
            raise ValueError(f"{where} is declared more than once")
        seen.add(name)
        if not isinstance(spec.dtype, str) or spec.dtype not in PROPERTY_DTYPES:
            raise ValueError(f"{where}: dtype {spec.dtype!r}; valid: "
                             f"{', '.join(PROPERTY_DTYPES)}")
        if tuple(spec.shape_tail) != ():
            raise ValueError(f"{where}: shape_tail {tuple(spec.shape_tail)}; valid: () "
                             "(one value per particle)")
        if not isinstance(spec.scope, str) or spec.scope not in PROPERTY_SCOPES:
            raise ValueError(f"{where}: scope {spec.scope!r}; valid: "
                             f"{', '.join(PROPERTY_SCOPES)}")
        why = _initial_refusal(spec)
        if why is not None:
            raise ValueError(f"{where}: initial {spec.initial!r} does not fit the dtype "
                             f"{spec.dtype}: {why}")
        if not isinstance(spec.to_write, (bool, np.bool_)):
            raise ValueError(f"{where}: to_write {spec.to_write!r}; valid: True or False")
        if spec.scope == "trajectory" and not spec.to_write:
            raise ValueError(f"{where}: scope 'trajectory' needs to_write=True (one value "
                             "per trajectory written to the output)")
        if not isinstance(spec.restart, (bool, np.bool_)):
            raise ValueError(f"{where}: restart {spec.restart!r}; valid: True or False")
        if not spec.restart and spec.scope != "record":
            raise ValueError(f"{where}: restart=False needs scope 'record' (a value per record or "
                             "per step, not continued after a restart)")
        if not isinstance(spec.reset, (bool, np.bool_)):
            raise ValueError(f"{where}: reset {spec.reset!r}; valid: True or False")
        if spec.reset and (spec.scope != "record" or not spec.restart
                           or spec.initial_from is not None):
            raise ValueError(f"{where}: reset=True needs scope 'record', restart=True and no "
                             "initial_from (the value of one step, set to initial at the start "
                             "of every step)")
        if _record_integer(spec) and int(spec.initial) == fill_value(spec):
            raise ValueError(f"{where}: initial equals the fill {fill_value(spec)} of a "
                             f"{spec.dtype} record (the value where a record has none); valid: "
                             "another initial value")
        if spec.dtype == "int64" and abs(int(spec.initial)) > INT64_EXACT:
            raise ValueError(f"{where}: initial {spec.initial!r} is beyond 2**53 for an int64 "
                             "property; valid: |initial| <= 2**53 (exact in the float64 the "
                             "driver passes)")
        if spec.flags is not None:
            _check_flags(spec, where)
        if spec.comment is not None and not isinstance(spec.comment, str):
            raise ValueError(f"{where}: comment {spec.comment!r}; valid: a str or None")
        if spec.initial_from is not None:
            _check_initial_from(spec, where)
            if seeded is not None:
                raise ValueError(f"properties {seeded!r} and {name!r} both declare initial_from "
                                 f"{spec.initial_from!r}; valid: one per run (the seed file has "
                                 "one weight column)")
            seeded = name
        out.append(spec)
    return tuple(sorted(out, key=lambda s: s.name))


def written_properties(specs: Iterable[PropertySpec]) -> Tuple[PropertySpec, ...]:
    """The specs of ``specs`` written at every record: ``to_write`` and scope
    ``"record"``, in the given order."""
    return tuple(spec for spec in specs if spec.to_write and spec.scope == "record")


def trajectory_properties(specs: Iterable[PropertySpec]) -> Tuple[PropertySpec, ...]:
    """The specs of ``specs`` of scope ``"trajectory"`` (one value per
    trajectory in the output), in the given order."""
    return tuple(spec for spec in specs if spec.scope == "trajectory")


def reset_values(specs: Iterable[PropertySpec], n: int) -> Dict[str, np.ndarray]:
    """One fresh ``(n,)`` array at ``initial``, in the property's dtype, per spec of ``specs``
    with ``reset=True``; empty without one."""
    return {spec.name: np.full(int(n), spec.initial, dtype=np.dtype(spec.dtype))
            for spec in specs if spec.reset}


def restart_variable(name: str) -> str:
    """The restart variable of property ``name``: the 1.3.0 name of a core
    property (``restart_wet_streak``), else ``restart_extra_<name>``."""
    return CORE_RESTART_NAMES.get(name, RESTART_EXTRA_PREFIX + name)


def build_extras(specs: Sequence[PropertySpec], n: int, *,
                 given: Mapping[str, np.ndarray], resumed: bool,
                 initial_values: Optional[Mapping[str, np.ndarray]] = None,
                 ) -> Dict[str, np.ndarray]:
    """One fresh ``(n,)`` array per spec, in the order of ``specs``.

    A property in ``given`` is copied (its dtype must be the spec's and its
    length ``n``); else it starts at ``initial_values[name]`` where present
    (one value per particle, copied as float64: the source of
    ``PropertySpec.initial_from``), else it is filled with ``spec.initial``.
    Refused (``ValueError`` naming the property): a key of ``given`` no spec
    declares; start values of another length; and, when ``resumed`` (the run
    continues from a restart), a declared property absent from ``given`` —
    except a ``restart=False`` property, which no restart holds: it starts at
    ``spec.initial``.
    """
    initial_values = initial_values or {}
    declared = {s.name for s in specs}
    for key in given:
        if key not in declared:
            raise ValueError(f"property {key!r} is in the initial state or the restart "
                             "but not declared by the run; declare it or drop it")
    out: Dict[str, np.ndarray] = {}
    for spec in specs:
        dt = np.dtype(spec.dtype)
        if spec.name in given:
            a = np.asarray(given[spec.name])
            if a.dtype != dt:
                raise ValueError(f"property {spec.name!r} is given with the dtype "
                                 f"{a.dtype}, declared {dt}")
            if a.shape != (int(n),):
                raise ValueError(f"property {spec.name!r} is given with the shape "
                                 f"{a.shape}; the length must be {int(n)} (one value "
                                 "per particle)")
            out[spec.name] = a.copy()
        elif resumed and spec.restart:
            raise ValueError(f"property {spec.name!r} is declared but missing from the "
                             "restart the run continues from")
        elif spec.name in initial_values:
            a = np.array(initial_values[spec.name], dtype=np.float64)
            if a.shape != (int(n),):
                raise ValueError(f"property {spec.name!r}: {a.size} start values for {int(n)} "
                                 "particles")
            out[spec.name] = a
        else:
            out[spec.name] = np.full(int(n), spec.initial, dtype=dt)
    return out


__all__ = ["INT64_EXACT", "PROPERTY_DTYPES", "PROPERTY_SCOPES", "RESTART_EXTRA_PREFIX",
           "RESERVED_NAMES", "CORE_RESTART_NAMES", "NC_FILL", "INITIAL_SOURCES", "PropertySpec",
           "WET_STREAK", "Extras", "check_property_specs", "fill_value", "written_properties",
           "trajectory_properties", "reset_values", "restart_variable", "build_extras"]
