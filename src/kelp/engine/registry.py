"""The registry of physics modules and the resolution of a ``modules:`` section.

A module is a class that follows ``kelp.api.Module``.  The built-in modules
are listed in :data:`BUILTIN_MODULES` (imported on first use, their ids
fixed in ``kelp.api.ids.BUILTIN_MODULE_IDS``); other modules are added at
run time with :func:`register_module`.

:func:`resolve_modules` turns the raw section into :class:`ResolvedModules`
or refuses it, before any output, with a message that names the module and
the rule: each module's config, properties, fields, kernels, random
streams, backward policy and resources; then across modules the writers and
readers of every resource, the run order, the capability matrix of the run
and the pair rules.  The result carries the run order, the properties the
run declares, the record kept in the run record and the statistics
compatibility record, the trajectory attribute, the status and reason codes
the run declares and whether the run needs failure reasons.

Methods added to the protocol after its first version are optional: the
registry looks each up on the configured instance and, when it is absent,
calls its default from :data:`OPTIONAL_METHODS`.  In this version they are
``boundaries()`` (a :class:`kelp.api.Boundaries`: the outcomes at the sea
surface and the bed, default both ``CLAMP_ALIVE``), ``proposals()`` (the
``(status, reason)`` pairs the module may propose, default none) and
``backward_proposals()`` (the pairs of ``proposals()`` the module allows in a
backward run, default none); the first two are checked against the module's
resources (``boundary.surface``, ``boundary.bottom``, ``status.proposal``) and
decide the declared codes.

This module imports only the standard library, NumPy, ``kelp.api``,
``kelp.core.properties``, ``kelp.core.particles`` and the engine's resources,
capabilities and status codes.
"""
from __future__ import annotations

import importlib
import json
import keyword
import math
import numbers
import re
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, Dict, FrozenSet, List, Mapping, Optional, Tuple

import numpy as np

from ..api import (HOOK_INPUTS, KNOWN_HOOKS, MODULE_ID_MIN, REQUIRED_ATTRIBUTES, REQUIRED_METHODS,
                   BackwardPolicy, Boundaries, FieldRequirement, KernelSpec, Outcome, Preflight,
                   Resources)
from ..api import ids as _api_ids
from ..core.particles import (MODULE_STATUSES, ParticleStatus, StatusReason,
                              failure_reason_to_string, status_to_string)
from ..core.properties import (CORE_RESTART_NAMES, PropertySpec, check_property_specs,
                               trajectory_properties, written_properties)
from . import capabilities
from . import resources
from .capabilities import CapabilityRow, RunFacts
from .primary_ice import CLOCK_REFUSAL
from .status import DeclaredCodes, declared_codes

__all__ = ["BOTTOM_OUTCOMES", "BUILTIN_MODULES", "DRIVEN_HOOKS", "ID_LIMIT", "OPTIONAL_METHODS",
           "POST_STEP_OUTPUTS", "PROPOSABLE", "REASON_INPUTS", "ResolvedModule", "ResolvedModules", "SURFACE_OUTCOMES",
           "column_active", "column_active_config", "info_lines", "known_modules", "register_module",
           "resolve_config", "resolve_modules"]

#: name -> "package.module:Class" of every built-in module, imported on first use
BUILTIN_MODULES: Mapping[str, str] = MappingProxyType({
    "buoyancy": "kelp.modules.buoyancy:Buoyancy",
    "dvm": "kelp.modules.dvm:DielMigration",
    "sea_ice": "kelp.modules.sea_ice:SeaIce",
})
#: the hooks this version of KELP drives (their inputs: kelp.api.HOOK_INPUTS)
DRIVEN_HOOKS: FrozenSet[str] = frozenset({"init_particles", "vertical_velocity", "post_step"})
#: the fixed head of the outputs of a post_step kernel: a status proposal and, optionally, its
#: depth; the writes (properties of the kernel's module and mask.<name> outputs) follow the head
POST_STEP_OUTPUTS: Tuple[Tuple[str, ...], ...] = (("status", "reason", "z"), ("status", "reason"))
#: the dtypes of a property a kernel reads (each exactly representable in float64, the type the
#: driver passes) and of a property a post_step kernel writes
_KERNEL_DTYPES: Tuple[str, ...] = ("float64", "float32", "int32", "int8", "uint8")
#: a write-mask output of a post_step kernel
_MASK_PREFIX = "mask."
_MASK = re.compile(r"mask\.[a-z][a-z0-9_]*\Z")
#: the core properties (no module writes them)
_CORE_PROPERTIES: FrozenSet[str] = frozenset(CORE_RESTART_NAMES)
#: post_step inputs that exist only in a run with a masked primary field (pure-ice mode)
_MASKED_INPUTS: Tuple[str, ...] = ("ice_conc", "ice_conc_ok", "ice_conc0", "ice_conc0_ok",
                                   "ice_speed", "ice_all_masked", "ice_outside", "coastal")
#: the inputs of a post_step kernel that bound a vertical column (3-D runs only)
_COLUMN_BOUNDS: Tuple[str, ...] = ("z_top", "z_bot")
#: the statuses whose post_step proposal must carry a depth: the column bound the particle rests at
_BOUND_STATUSES: Tuple[int, ...] = (int(ParticleStatus.SURFACED), int(ParticleStatus.SETTLED))
#: a run whose modules write one of these resources has an active vertical column step in 3-D
_COLUMN_RESOURCES: FrozenSet[str] = frozenset({"velocity.vertical", "boundary.surface",
                                              "boundary.bottom"})
#: the module name reserved for the attributes of the vertical column step (column_*)
_RESERVED_NAME = "column"
#: property names a module may not declare: the fixed inputs of every hook (a kernel input of such
#: a name is the hook's own value) and, by prefix, seed_column_<k> (the seed file's column k)
_HOOK_INPUT_NAMES: FrozenSet[str] = frozenset().union(*HOOK_INPUTS.values())
#: the inputs of the geographic position: a kernel that reads one declares needs_geo_pos=True
_GEO_INPUTS: Tuple[str, ...] = ("lon_geo", "lat_geo")
#: the hooks whose kernels may declare needs_geo_pos in this version of KELP
_GEO_HOOKS: FrozenSet[str] = frozenset({"vertical_velocity", "post_step"})
_SEED_COLUMN_PREFIX = "seed_column_"
#: name -> default(instance) of every optional protocol method
OPTIONAL_METHODS: Mapping[str, Callable[[Any], Any]] = MappingProxyType({
    "boundaries": lambda m: Boundaries(),
    "proposals": lambda m: (),
    "backward_proposals": lambda m: (),
})
#: the outcomes accepted at the sea surface and at the bed
SURFACE_OUTCOMES: Tuple[Outcome, ...] = (Outcome.CLAMP_ALIVE, Outcome.TO_SURFACED,
                                         Outcome.TO_RETIRED)
BOTTOM_OUTCOMES: Tuple[Outcome, ...] = (Outcome.CLAMP_ALIVE, Outcome.TO_SETTLED,
                                        Outcome.TO_RETIRED)
#: the statuses a module may propose (int codes); EXPIRED belongs to time.max_age_days
PROPOSABLE: Tuple[int, ...] = (int(ParticleStatus.ALIVE), int(ParticleStatus.BEACHED),
                               int(ParticleStatus.OUTSIDE), int(ParticleStatus.SURFACED),
                               int(ParticleStatus.SETTLED), int(ParticleStatus.RETIRED))
#: the reasons a proposal may carry: every StatusReason member (0-10)
_PROPOSABLE_REASONS: Tuple[int, ...] = tuple(int(r) for r in StatusReason)
#: the status each non-default outcome declares
_OUTCOME_STATUS: Mapping[Outcome, int] = MappingProxyType({
    Outcome.TO_SURFACED: int(ParticleStatus.SURFACED),
    Outcome.TO_SETTLED: int(ParticleStatus.SETTLED),
    Outcome.TO_RETIRED: int(ParticleStatus.RETIRED),
})
#: the one field requirement this version reads: the primary velocity interpolated with a
#: concentration mask (stream, role, evaluator; params exactly {"floor": f}, 0 < f < 1)
_MASKED_PRIMARY = ("primary", "active_stage", "masked_uv")
#: kernel inputs that need the failure reasons tracked
REASON_INPUTS: FrozenSet[str] = frozenset({"reason0", "reason"})
#: module ids and random-stream ids are below this limit (16 bits)
ID_LIMIT = 2 ** 16
_RUNTIME_MODULES: Dict[str, type] = {}
_NAME = re.compile(r"[a-z][a-z0-9_]*\Z")
_SEED_COLUMN = re.compile(r"seed_column_([1-9][0-9]*)\Z")     # no leading zero: one name per column
_SEED_COLUMN_MIN = 7                                           # columns 1-6 keep their core meanings
_VERSION = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]*\Z")     # no space, no colon: the attribute joins name:version


def _type_name(value) -> str:
    t = type(value)
    if t.__module__ in ("builtins", None):
        return t.__qualname__
    return f"{t.__module__}.{t.__qualname__}"


def _check_module_class(cls: type) -> None:
    """The class alone, no uniqueness: refuses (TypeError) a class without one of REQUIRED_ATTRIBUTES /
    REQUIRED_METHODS, naming it; refuses (ValueError) a name not matching _NAME, the name "column" or a
    name starting with "column_", a version not matching _VERSION, a module_id that is not
    exactly an int (bool refused), below MODULE_ID_MIN or >= ID_LIMIT."""
    label = getattr(cls, "__name__", repr(cls))
    for member in REQUIRED_ATTRIBUTES:
        if not hasattr(cls, member):
            raise TypeError(f"modules: module class {label} has no attribute {member!r}; a module "
                            f"has {', '.join(REQUIRED_ATTRIBUTES)} and the methods "
                            f"{', '.join(REQUIRED_METHODS)}")
    for member in REQUIRED_METHODS:
        if not callable(getattr(cls, member, None)):
            raise TypeError(f"modules: module class {label} has no method {member!r}; a module "
                            f"has {', '.join(REQUIRED_ATTRIBUTES)} and the methods "
                            f"{', '.join(REQUIRED_METHODS)}")
    name = cls.name
    if not isinstance(name, str) or not _NAME.match(name):
        raise ValueError(f"modules: module class {label}: name {name!r} must match "
                         "[a-z][a-z0-9_]*")
    if name == _RESERVED_NAME or name.startswith(_RESERVED_NAME + "_"):
        raise ValueError(f"modules: module class {label}: the name {name!r} is reserved for the "
                         "vertical column step's attributes (column_*); valid: a name that is not "
                         "column and does not start with column_")
    version = cls.version
    if not isinstance(version, str) or not _VERSION.match(version):
        raise ValueError(f"modules: module {name!r}: version {version!r} must match "
                         "[A-Za-z0-9][A-Za-z0-9._+-]* (no space, no colon)")
    mid = cls.module_id
    if type(mid) is not int:
        raise ValueError(f"modules: module {name!r}: module_id {mid!r} is a {_type_name(mid)}; "
                         "give a Python int")
    if not MODULE_ID_MIN <= mid < ID_LIMIT:
        raise ValueError(f"modules: module {name!r}: module_id {mid} outside "
                         f"[{MODULE_ID_MIN}, {ID_LIMIT})")


def register_module(cls: type) -> type:
    """Add a module class at run time; returns cls (usable as a decorator). _check_module_class(cls), then
    refuses (ValueError) a name in BUILTIN_MODULES or _RUNTIME_MODULES and an id in
    _api_ids.BUILTIN_MODULE_IDS.values() or among the ids of _RUNTIME_MODULES."""
    _check_module_class(cls)
    name, mid = cls.name, cls.module_id
    if name in BUILTIN_MODULES or name in _RUNTIME_MODULES:
        raise ValueError(f"modules: a module named {name!r} is already known")
    builtin_ids = {v: k for k, v in _api_ids.BUILTIN_MODULE_IDS.items()}
    if mid in builtin_ids:
        raise ValueError(f"modules: module {name!r}: module_id {mid} belongs to the built-in "
                         f"module {builtin_ids[mid]!r}")
    for other, ocls in _RUNTIME_MODULES.items():
        if ocls.module_id == mid:
            raise ValueError(f"modules: module {name!r}: module_id {mid} is taken by module "
                             f"{other!r}")
    _RUNTIME_MODULES[name] = cls
    return cls


def _load_builtin(name: str) -> type:
    """Import BUILTIN_MODULES[name] ("package.module:Class"); _check_module_class(cls); then refuses
    (ValueError): cls.name != name; name not in _api_ids.BUILTIN_MODULE_IDS; cls.module_id !=
    _api_ids.BUILTIN_MODULE_IDS[name]; a runtime module with the same name or id. Never the uniqueness
    check of register_module (the built-in's own name and id are in the tables by design)."""
    target = BUILTIN_MODULES[name]
    module_path, _, class_name = target.partition(":")
    cls = getattr(importlib.import_module(module_path), class_name)
    _check_module_class(cls)
    if cls.name != name:
        raise ValueError(f"modules: the built-in module {name!r} ({target}) is named "
                         f"{cls.name!r}")
    ids = _api_ids.BUILTIN_MODULE_IDS
    if name not in ids:
        raise ValueError(f"modules: the built-in module {name!r} has no entry in the id table "
                         "(kelp.api.ids.BUILTIN_MODULE_IDS)")
    if cls.module_id != ids[name]:
        raise ValueError(f"modules: the built-in module {name!r} has module_id {cls.module_id}; "
                         f"the id table gives {ids[name]}")
    for other, ocls in _RUNTIME_MODULES.items():
        if other == name or ocls.module_id == cls.module_id:
            raise ValueError(f"modules: the built-in module {name!r} (module_id "
                             f"{cls.module_id}) collides with the registered module {other!r}")
    return cls


def known_modules() -> Tuple[str, ...]:
    """The sorted names of the built-in and the registered modules."""
    return tuple(sorted(set(BUILTIN_MODULES) | set(_RUNTIME_MODULES)))


@dataclass(frozen=True, eq=False)
class ResolvedModule:
    """One configured module of a run."""
    name: str
    version: str
    module_id: int
    module: Any                          # the configured instance
    config: Mapping[str, Any]            # the canonical config (JSON round trip)
    properties: Tuple[PropertySpec, ...] # check_property_specs of this module's specs (sorted by name)
    writes: FrozenSet[str]               # declared plus extras.<own property>
    reads: FrozenSet[str]
    backward: BackwardPolicy
    rng_streams: Mapping[str, int]
    capability: CapabilityRow            # the allowing row
    optional: Mapping[str, Any]          # OPTIONAL_METHODS results (boundaries, proposals canonical)
    kernels: Tuple[KernelSpec, ...] = () # the module's kernels, as declared
    preflight: Optional[Preflight] = None  # the module's Preflight, set by kelp.engine.preflight


@dataclass(frozen=True, eq=False)
class ResolvedModules:
    """The configured modules of a run, checked together."""
    modules: Tuple[ResolvedModule, ...]   # run order
    properties: Tuple[PropertySpec, ...]  # check_property_specs over all modules together (never WET_STREAK)
    record: Dict[str, Any]                # {name: {"config": ..., "id": ..., "version": ...}}
    attribute: str                        # "name:version name:version", run order
    facts: RunFacts
    declared: DeclaredCodes               # codes of facts.max_age, the outcomes and the proposals
    needs_reasons: bool                   # an outcome, a proposal or a kernel input needs reasons
    plan: Optional[object] = None         # the run's preflight result, set by kelp.engine.preflight
    # (module, var, floor) of the run's one masked_uv field requirement; None without one
    primary_mask: Optional[Tuple[str, str, float]] = None
    # the masked-primary data decision of a realization, set by the preflight (never by resolution)
    primary_ice: Optional[object] = None


def _json_hint(value) -> str:
    if isinstance(value, numbers.Integral):
        return "int"
    if isinstance(value, numbers.Real):
        return "float"
    if "bool" in type(value).__name__:
        return "bool"
    return "None, bool, int, float, str, list or dict"


def _check_json(value, path: str) -> None:
    """Refuses (ValueError, naming ``path`` and the type) anything but exactly the
    JSON builtins: None, bool, int, finite float, str, list, tuple, dict with str keys."""
    t = type(value)
    if value is None or t in (bool, int, str):
        return
    if t is float:
        if not math.isfinite(value):
            raise ValueError(f"{path}: {value!r} is not a finite number")
        return
    if t in (list, tuple):
        for i, item in enumerate(value):
            _check_json(item, f"{path}[{i}]")
        return
    if t is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise ValueError(f"{path}: key {key!r} is a {_type_name(key)}, not a str")
            _check_json(item, f"{path}.{key}")
        return
    raise ValueError(f"{path}: {_type_name(value)} is not a JSON value; give a Python "
                     f"{_json_hint(value)}")


def _canonical(name: str, inst) -> Dict[str, Any]:
    cfg = inst.canonical_config()
    if not isinstance(cfg, Mapping):
        raise TypeError(f"modules.{name}: canonical_config must return a mapping, got "
                        f"{_type_name(cfg)}")
    for key, value in cfg.items():
        if type(key) is not str:
            raise ValueError(f"modules.{name}: canonical_config key {key!r} is a "
                             f"{_type_name(key)}, not a str")
        _check_json(value, f"modules.{name}.{key}")
    return json.loads(json.dumps(dict(cfg), sort_keys=True, allow_nan=False))


def _rng_streams(name: str, inst) -> Dict[str, int]:
    streams = inst.rng_streams()
    where = f"modules.{name}: rng_streams"
    if not isinstance(streams, Mapping):
        raise TypeError(f"{where} must return a mapping of stream name to stream id, got "
                        f"{_type_name(streams)}")
    seen: Dict[int, str] = {}
    out: Dict[str, int] = {}
    for sname in sorted(streams, key=repr):
        sid = streams[sname]
        if type(sname) is not str:
            raise TypeError(f"{where}: stream name {sname!r} is a {_type_name(sname)}, not a str")
        if not sname:
            raise ValueError(f"{where}: a stream name is empty")
        if type(sid) is not int:
            raise TypeError(f"{where}: stream {sname!r} has id {sid!r}, a {_type_name(sid)}; "
                            "give a Python int")
        if not 0 <= sid < ID_LIMIT:
            raise ValueError(f"{where}: stream {sname!r} has id {sid} outside [0, {ID_LIMIT})")
        if sid in seen:
            raise ValueError(f"{where}: streams {seen[sid]!r} and {sname!r} have the same id {sid}")
        seen[sid] = sname
        out[sname] = sid
    return out


def _module_class(name: str) -> type:
    if name in BUILTIN_MODULES:
        return _load_builtin(name)
    return _RUNTIME_MODULES[name]


def _check_raw(raw) -> bool:
    """None -> False; not a mapping -> ValueError; empty -> False; else True."""
    if raw is None:
        return False
    if not isinstance(raw, Mapping):
        raise ValueError("modules: the section must be a mapping of module names to their "
                         f"settings (or empty), got {_type_name(raw)} {raw!r}")
    return len(raw) > 0


def _outcome_names(outcomes) -> str:
    return ", ".join(o.name.lower() for o in outcomes)


def _check_boundaries(name: str, bounds, writes: FrozenSet[str]) -> Boundaries:
    """The boundaries of module ``name``: a Boundaries of two Outcome members (else TypeError), each
    accepted at its side (else ValueError), a non-default outcome exactly when the module writes the
    side's resource (else ValueError, both directions)."""
    if not isinstance(bounds, Boundaries):
        raise TypeError(f"modules.{name}: boundaries must return a Boundaries, got "
                        f"{_type_name(bounds)}")
    for side in ("surface", "bottom"):
        value = getattr(bounds, side)
        if not isinstance(value, Outcome):
            raise TypeError(f"modules.{name}: boundaries.{side} must be an Outcome, got "
                            f"{_type_name(value)}")
    for side, valid in (("surface", SURFACE_OUTCOMES), ("bottom", BOTTOM_OUTCOMES)):
        value = getattr(bounds, side)
        if value not in valid:
            raise ValueError(f"modules.{name}: the {side} outcome {value.name.lower()} is not "
                             f"accepted; valid at the {side}: {_outcome_names(valid)}")
    for side, valid in (("surface", SURFACE_OUTCOMES), ("bottom", BOTTOM_OUTCOMES)):
        value = getattr(bounds, side)
        resource = f"boundary.{side}"
        if value is not Outcome.CLAMP_ALIVE and resource not in writes:
            raise ValueError(f"modules.{name}: the {side} outcome {value.name.lower()} needs the "
                             f"resource {resource} in resources().writes")
        if value is Outcome.CLAMP_ALIVE and resource in writes:
            others = [o.name.lower() for o in valid if o is not Outcome.CLAMP_ALIVE]
            raise ValueError(f"modules.{name}: writes {resource} but states the {side} outcome "
                             f"{value.name.lower()}; valid: {' or '.join(others)} with that "
                             "resource, or neither")
    return bounds


def _is_code(value) -> bool:
    return (isinstance(value, numbers.Integral)
            and not isinstance(value, (bool, np.bool_)))


def _pairs(name: str, method: str, props) -> Tuple[Tuple[int, int], ...]:
    """The (status, reason) pairs ``props`` that the method ``method`` of module ``name`` returned,
    as the sorted tuple of unique int pairs.  TypeError: not a tuple or list, an item not a
    2-tuple, an element not an integer or a bool; ValueError: a status not in PROPOSABLE, a reason
    not in 0-10 (every StatusReason)."""
    if not isinstance(props, (tuple, list)):
        raise TypeError(f"modules.{name}: {method} must return a tuple of (status, reason) "
                        f"pairs, got {_type_name(props)}")
    pairs = set()
    for i, item in enumerate(props):
        if not (isinstance(item, tuple) and len(item) == 2 and all(_is_code(v) for v in item)):
            raise TypeError(f"modules.{name}: {method}[{i}] must be a (status, reason) pair of "
                            f"integers, got {item!r}")
        status, reason = int(item[0]), int(item[1])
        if status not in PROPOSABLE:
            valid = ", ".join(f"{status_to_string(c)} ({c})" for c in PROPOSABLE)
            raise ValueError(f"modules.{name}: {method}[{i}]: status {status} cannot be "
                             f"proposed by a module; valid: {valid}")
        if reason not in _PROPOSABLE_REASONS:
            raise ValueError(f"modules.{name}: {method}[{i}]: reason {reason} is not written by "
                             f"this version of KELP; valid: {_PROPOSABLE_REASONS[0]}-"
                             f"{_PROPOSABLE_REASONS[-1]}")
        pairs.add((status, reason))
    return tuple(sorted(pairs))


def _pair_names(pairs) -> str:
    return ", ".join(f"{status_to_string(s)}/{failure_reason_to_string(r)}" for s, r in pairs)


def _check_proposals(name: str, props, writes: FrozenSet[str]) -> Tuple[Tuple[int, int], ...]:
    """The proposals of module ``name`` as the sorted tuple of unique (status, reason) int pairs
    (:func:`_pairs`); ValueError also for proposals without the resource status.proposal or the
    resource without proposals."""
    pairs = _pairs(name, "proposals", props)
    if pairs and "status.proposal" not in writes:
        raise ValueError(f"modules.{name}: proposals need the resource status.proposal in "
                         "resources().writes")
    if not pairs and "status.proposal" in writes:
        raise ValueError(f"modules.{name}: writes status.proposal but proposes nothing")
    return pairs


def _check_backward_set(name: str, backward_props, props: Tuple[Tuple[int, int], ...]
                        ) -> Tuple[Tuple[int, int], ...]:
    """The pairs of ``backward_proposals()`` of module ``name`` (:func:`_pairs`), each one of the
    checked ``proposals()`` ``props``; refuses (ValueError) the first that is not, in either time
    direction."""
    pairs = _pairs(name, "backward_proposals", backward_props)
    for s, r in pairs:
        if (s, r) not in props:
            raise ValueError(f"modules.{name}: backward_proposals gives ({status_to_string(s)}, "
                             f"{failure_reason_to_string(r)}), which proposals() does not")
    return pairs


def _check_backward_outcomes(name: str, bounds: Boundaries, facts: RunFacts) -> None:
    """Refuses (ValueError) an outcome other than CLAMP_ALIVE in a backward 3-D run: a module that
    states one writes the side's resource, so the vertical column step of the run is active, and an
    absorbing outcome is not time-reversible."""
    if facts.time_dir >= 0 or facts.vertical == "2d":
        return
    for side in ("surface", "bottom"):
        value = getattr(bounds, side)
        if value is not Outcome.CLAMP_ALIVE:
            raise ValueError(f"modules.{name}: the {side} outcome {value.name.lower()} cannot run "
                             "backward (an absorbing outcome is not time-reversible); valid: "
                             "clamp_alive at both boundaries in a backward run")


def _check_backward_proposals(name: str, props: Tuple[Tuple[int, int], ...],
                              backward_props: Tuple[Tuple[int, int], ...],
                              kernels: Tuple[KernelSpec, ...], facts: RunFacts) -> None:
    """Refuses (ValueError) the status proposals of a module with a ``post_step`` kernel (the
    kernel that issues them) in a backward run, 2-D or 3-D, except those the module allows
    backward (``backward_proposals()``, default none): a proposed status change is in general not
    time-reversible.  The message names the pairs outside ``backward_props``.  A module that
    only declares proposals, without such a kernel, is not refused here (its absorbing boundary
    outcomes are refused by :func:`_check_backward_outcomes`).  ``props`` are the checked pairs of
    :func:`_check_proposals`, ``backward_props`` those of :func:`_check_backward_set`."""
    if facts.time_dir >= 0 or not props:
        return
    if not any(k.hook == "post_step" for k in kernels):
        return
    outside = [p for p in props if p not in backward_props]
    if not outside:
        return
    raise ValueError(f"modules.{name}: the status proposals {_pair_names(outside)} cannot run "
                     "backward (a proposed status change is not time-reversible); valid: a "
                     "forward run")


def _function_name(kernel: KernelSpec) -> str:
    return getattr(kernel.function, "__name__", repr(kernel.function))


def _is_hook_input(x, hook: str) -> bool:
    """A fixed input of ``hook``, ``const.<identifier>`` (not a keyword) or, for init_particles
    only, ``seed_column_<k>`` with ``k >= 7`` (no leading zero).  A property of the run is
    checked before (:func:`_property_input_refusal`)."""
    if not isinstance(x, str):
        return False
    if x in HOOK_INPUTS[hook]:
        return True
    if x.startswith("const."):
        rest = x[len("const."):]
        return rest.isidentifier() and not keyword.iskeyword(rest)
    if hook == "init_particles":
        match = _SEED_COLUMN.match(x)
        return match is not None and int(match.group(1)) >= _SEED_COLUMN_MIN
    return False


def _property_input_refusal(spec: PropertySpec) -> Optional[str]:
    """Why the property ``spec`` is not a kernel input (None: it is one): its dtype is not one of
    :data:`_KERNEL_DTYPES` (``int64`` is not exactly representable in the float64 the driver
    passes), or its initial value is NaN (the driver owns NaN: a kernel computes finite values,
    and such a property is written under a write mask)."""
    if spec.dtype not in _KERNEL_DTYPES:
        return (f"property {spec.name} ({spec.dtype}) is not a kernel input; valid dtypes: "
                f"{', '.join(_KERNEL_DTYPES)}")
    if math.isnan(float(spec.initial)):
        return (f"property {spec.name} has a NaN initial value, which no kernel reads; write it "
                "under a write mask (KernelSpec.write_when)")
    return None


def _article(hook: str) -> str:
    return "an" if hook[0] in "aeiou" else "a"


def _check_post_outputs(where: str, name: str, outputs: Tuple[str, ...],
                        own: Mapping[str, PropertySpec], owners: Mapping[str, str]
                        ) -> Tuple[int, List[str], List[str]]:
    """The outputs of a ``post_step`` kernel of module ``name``: the head ``(status, reason)`` or
    ``(status, reason, z)``, then the writes, each once: a property of the module (``own``: name
    -> spec) of a dtype of :data:`_KERNEL_DTYPES`, or ``mask.<name>``.  Returns the length of the
    head, the property outputs and the mask outputs, in order; refuses (ValueError) naming the
    output and the rule (``owners``: property name -> module, for another module's property)."""
    head = 3 if tuple(outputs[:3]) == POST_STEP_OUTPUTS[0] else 2
    writes = tuple(outputs[head:])
    if tuple(outputs[:2]) != POST_STEP_OUTPUTS[1] or any(o in POST_STEP_OUTPUTS[0]
                                                         for o in writes):
        raise ValueError(f"{where}: a post_step kernel has the outputs (status, reason[, z], "
                         f"<writes>...), got {tuple(outputs)!r}; valid: status, reason and "
                         f"optionally z, in that order, then properties of the module {name} "
                         "and mask.<name> outputs")
    valid = f"valid: a property of the module {name}, or {_MASK_PREFIX}<name>"
    props: List[str] = []
    masks: List[str] = []
    for o in writes:
        if o in props or o in masks:
            raise ValueError(f"{where}: output {o!r} is given twice; valid: each written property "
                             "and mask once")
        if isinstance(o, str) and o.startswith(_MASK_PREFIX):
            if not _MASK.match(o):
                raise ValueError(f"{where}: output {o!r}: a write mask is named "
                                 f"{_MASK_PREFIX}<name> with <name> matching [a-z][a-z0-9_]*")
            masks.append(o)
        elif isinstance(o, str) and o in own:
            dtype = own[o].dtype
            if dtype not in _KERNEL_DTYPES:
                raise ValueError(f"{where}: output {o!r} ({dtype}) is not a kernel output; valid "
                                 f"dtypes: {', '.join(_KERNEL_DTYPES)}")
            props.append(o)
        elif o in _CORE_PROPERTIES:
            raise ValueError(f"{where}: output {o!r} is a core property, which no module writes; "
                             f"{valid}")
        elif o in owners:
            raise ValueError(f"{where}: output {o!r} is a property of the module {owners[o]}; "
                             f"{valid}")
        else:
            raise ValueError(f"{where}: output {o!r} is neither a property of the module {name} "
                             f"nor a write mask; valid: a property of the module {name} "
                             f"({_listed(own)}), or {_MASK_PREFIX}<name>")
    return head, props, masks


def _check_write_when(where: str, kernel: KernelSpec, props: List[str], masks: List[str]) -> None:
    """``kernel.write_when``: a tuple (or list) of ``(property, mask)`` pairs of str, on a
    ``post_step`` kernel only (``()`` elsewhere); each entry a property output and a mask output
    of the kernel, each property in at most one entry, every mask output in at least one.
    Refuses (ValueError) naming the entry."""
    ww = kernel.write_when
    shaped = isinstance(ww, (tuple, list)) and all(
        isinstance(e, (tuple, list)) and len(e) == 2 and all(isinstance(v, str) for v in e)
        for e in ww)
    if kernel.hook != "post_step":
        if not shaped or len(ww) > 0:
            raise ValueError(f"{where}: write_when is driven for post_step kernels only; valid: "
                             f"write_when=() on {_article(kernel.hook)} {kernel.hook} kernel")
        return
    if not shaped:
        raise ValueError(f"{where}: write_when {ww!r}; valid: a tuple of (property, mask) pairs "
                         "of str")
    assigned: Dict[str, str] = {}
    for entry in ww:
        prop, mask = entry
        label = f"{where}: write_when entry {tuple(entry)!r}"
        if prop not in props:
            raise ValueError(f"{label}: {prop} is not a property output of the kernel; valid: "
                             f"{_listed(props)}")
        if mask not in masks:
            raise ValueError(f"{label}: {mask} is not a mask output of the kernel; valid: "
                             f"{_listed(masks)}")
        if prop in assigned:
            raise ValueError(f"{label}: {prop} has a mask already ({assigned[prop]}); valid: one "
                             "mask per property")
        assigned[prop] = mask
    used = set(assigned.values())
    for mask in masks:
        if mask not in used:
            raise ValueError(f"{where}: mask output {mask} is used by no write_when entry; valid: "
                             f"an entry (<property>, {mask}), or no such output")


def _check_kernels(names, parts, properties: Tuple[PropertySpec, ...],
                   primary_mask: Optional[Tuple[str, str, float]] = None) -> None:
    """The inputs and outputs of the kernels of the driven hooks (the hooks of HOOK_INPUTS), per
    module in name order, per kernel in declaration order, against the properties of the whole
    run and the run's masked primary field; refuses (ValueError) naming the module, the kernel
    and the rule."""
    by_name = {p.name: p for p in properties}
    owners = {s.name: n for n in names for s in parts[n]["specs"]}
    init_writers: Dict[str, Tuple[str, str]] = {}
    for name in names:
        own = sorted(s.name for s in parts[name]["specs"] if s.dtype == "float64")
        own_specs = {s.name: s for s in parts[name]["specs"]}
        for kernel in parts[name]["kernels"]:
            hook = kernel.hook
            if hook not in HOOK_INPUTS:
                continue
            fn = _function_name(kernel)
            where = f"modules.{name}: kernel {fn}"
            geo = kernel.needs_geo_pos
            if not isinstance(geo, (bool, np.bool_)):
                raise ValueError(f"{where}: needs_geo_pos {geo!r}; valid: True or False")
            geo = bool(geo)
            if geo and hook not in _GEO_HOOKS:
                raise ValueError(f"{where}: needs_geo_pos is driven for vertical_velocity and "
                                 "post_step kernels only in this version of KELP")
            for x in kernel.inputs:
                if isinstance(x, str) and x in by_name:
                    why = _property_input_refusal(by_name[x])
                    if why is not None:
                        raise ValueError(f"{where}: {why}")
                    continue
                if not _is_hook_input(x, hook):
                    seed = (f", seed_column_<k> with k >= {_SEED_COLUMN_MIN}"
                            if hook == "init_particles" else "")
                    raise ValueError(f"{where}: input {x!r} is not an input of the hook {hook}; "
                                     f"valid: {', '.join(HOOK_INPUTS[hook])}, a property of the "
                                     f"run, const.<name>{seed}")
                if hook == "post_step" and x in _MASKED_INPUTS and primary_mask is None:
                    raise ValueError(f"{where}: reads {x}, which needs a module with a masked_uv "
                                     "field requirement (pure-ice mode)")
            if hook in _GEO_HOOKS:
                read_geo = [x for x in _GEO_INPUTS if x in kernel.inputs]
                if read_geo and not geo:
                    raise ValueError(f"{where}: reads {read_geo[0]}, which needs "
                                     "KernelSpec(..., needs_geo_pos=True)")
                if geo and not read_geo:
                    raise ValueError(f"{where}: needs_geo_pos=True, but the kernel reads neither "
                                     f"{' nor '.join(_GEO_INPUTS)}; valid: needs_geo_pos=False, "
                                     f"or the inputs {', '.join(_GEO_INPUTS)}")
            outputs = tuple(kernel.outputs)
            if hook == "post_step":
                head, props, masks = _check_post_outputs(where, name, outputs, own_specs, owners)
                _check_write_when(where, kernel, props, masks)
                if "status.proposal" not in parts[name]["writes"]:
                    raise ValueError(f"{where}: a post_step kernel needs the resource "
                                     "status.proposal in resources().writes")
                bound = sorted({s for s, _r in parts[name]["optional"].get("proposals", ())
                                if s in _BOUND_STATUSES})
                if bound and head != 3:
                    names_ = " and ".join(status_to_string(s) for s in bound)
                    raise ValueError(f"{where}: a post_step kernel of a module that proposes "
                                     f"{names_} has the outputs (status, reason, z), got "
                                     f"{outputs!r}; valid: the depth output z, z_top for "
                                     "surfaced and z_bot for settled")
                continue
            _check_write_when(where, kernel, [], [])
            if hook == "init_particles":
                if len(outputs) != 1:
                    raise ValueError(f"{where}: an init_particles kernel has exactly one output, "
                                     f"got {len(outputs)}; valid: one float64 property of the "
                                     f"module {name}")
                out = outputs[0]
                if out not in own:
                    raise ValueError(f"{where}: output {out!r} is not a float64 property of the "
                                     f"module {name}; valid: {_listed(own)}")
                if out in init_writers:
                    other_module, other_fn = init_writers[out]
                    raise ValueError(f"{where}: output {out!r} is also written by the "
                                     f"init_particles kernel {other_fn} of the module "
                                     f"{other_module}; valid: one init_particles kernel per "
                                     "property")
                init_writers[out] = (name, fn)
            else:  # vertical_velocity
                if len(outputs) != 1:
                    raise ValueError(f"{where}: a vertical_velocity kernel has exactly one output, "
                                     f"got {len(outputs)}; valid: one output, the term in m/s "
                                     "(any name)")
                if "velocity.vertical" not in parts[name]["writes"]:
                    raise ValueError(f"{where}: a vertical_velocity kernel needs the resource "
                                     "velocity.vertical in resources().writes")


def _check_post_step_2d(names, parts, facts: RunFacts) -> None:
    """Refuses (ValueError) a post_step kernel in a 2-D run that reads ``z_top`` or ``z_bot`` or
    outputs ``z``: the bounds of a vertical column, which a 2-D run does not have."""
    if facts.vertical != "2d":
        return
    for name in names:
        for kernel in parts[name]["kernels"]:
            if kernel.hook != "post_step":
                continue
            if (any(x in _COLUMN_BOUNDS for x in kernel.inputs)
                    or tuple(kernel.outputs[:3]) == POST_STEP_OUTPUTS[0]):
                raise ValueError(f"modules.{name}: kernel {_function_name(kernel)}: a post_step "
                                 "kernel in a 2-D run cannot read z_top or z_bot or write z; "
                                 "valid: mode.Fdrift3D: true, or a kernel without them")


def _check_fields(name: str, fields) -> Optional[Tuple[str, float]]:
    """The field requirements of module ``name``: none, or exactly one masked primary field
    (``stream="primary"``, ``role="active_stage"``, ``evaluator="masked_uv"``, ``params`` exactly
    ``{"floor": f}`` with ``0 < f < 1``).  Returns ``(var, floor)`` of that requirement or None.
    Refuses (TypeError) an item that is not a FieldRequirement; (ValueError) any other requirement
    and a second one: "modules.<name>: field requirement <repr> arrives in a later version of
    KELP"."""
    found: Optional[Tuple[str, float]] = None
    for req in fields:
        if not isinstance(req, FieldRequirement):
            raise TypeError(f"modules.{name}: required_fields must give FieldRequirement items, "
                            f"got {_type_name(req)}")
        params = req.params
        accepted = (found is None
                    and (req.stream, req.role, req.evaluator) == _MASKED_PRIMARY
                    and params is not None and set(params) == {"floor"}
                    and 0.0 < params["floor"] < 1.0)
        if not accepted:
            raise ValueError(f"modules.{name}: field requirement {req!r} arrives in a later "
                             "version of KELP")
        found = (req.var, float(params["floor"]))
    return found


def _check_primary_mask_facts(primary_mask: Tuple[str, str, float], facts: RunFacts) -> None:
    """The facts a masked primary field runs with; refuses (ValueError) the first that does not
    hold, naming the module and the key to set."""
    m = primary_mask[0]
    healpix = facts.mesh == "healpix"
    if facts.uv_interp != "barycentric":
        raise ValueError(f"modules.{m}: the masked stencil is barycentric; set "
                         f"numerics.uv_interp: barycentric (got {facts.uv_interp})")
    if facts.elem_search == "walk":
        raise ValueError(f"modules.{m}: numerics.elem_search: walk is not supported with pure "
                         "ice in this version")
    if facts.pchip:
        raise ValueError(f"modules.{m}: numerics.temporal_reconstruction: pchip is not "
                         "supported with pure ice in this version")
    if facts.sigma_layer not in (None, 0):
        raise ValueError(f"modules.{m}: pure ice tracks the surface field; mode.sigma_layer "
                         f"must be null or 0 (got {facts.sigma_layer})")
    if not facts.var_uv_set:
        raise ValueError(f"modules.{m}: name the ice velocity explicitly: set mode.var_u and "
                         "mode.var_v (e.g. uice, vice)")
    if not facts.clock_declared:
        raise ValueError(f"modules.{m}: {CLOCK_REFUSAL}")
    if healpix and facts.healpix_geometry == "pixel":
        raise ValueError(f"modules.{m}: pure ice needs mesh.healpix_geometry: dual (node "
                         "scalars)")
    if facts.on_exhausted == "cycle":
        raise ValueError(f"modules.{m}: time.on_exhausted: cycle is not supported with pure ice "
                         "in this version")
    if healpix and not facts.wet_mask_vars_set:
        raise ValueError(f"modules.{m}: the wet mask must come from an ocean-velocity store: "
                         "set mesh.wet_mask_vars")


def resolve_modules(raw: Mapping[str, Any], facts: RunFacts) -> Optional[ResolvedModules]:
    """In this order: raw None -> None; raw not a Mapping -> ValueError ("modules: the section must be a
    mapping of module names to their settings (or empty), got list []"); raw empty -> None; else every
    check below, in this order, each refusal before any output.

    1. every name a ``str``, every value a mapping or None;
    2. every name known (a built-in class is imported and checked);
    3. per module, in name order: its config, the canonical config (exactly
       JSON values), its properties (a property written to the trajectory
       output at every record, ``to_write`` with scope ``"record"``, has a
       float dtype; a written property of either scope has a name not in
       ``mode.sample_vars``, ``facts.sample_vars``; a trajectory-scope property
       may have any dtype; an unwritten property passes both), its field
       requirements (none, or one masked primary field: ``stream="primary"``,
       ``role="active_stage"``, ``evaluator="masked_uv"``,
       ``params={"floor": f}`` with ``0 < f < 1``; any other "arrives in a
       later version of KELP"), its kernels (KernelSpec
       items of a known hook the version drives; stored), its random streams,
       its backward policy, its resources, the optional methods: the boundaries
       (a Boundaries of Outcome members, each accepted at its side, a
       non-default outcome exactly with the side's resource), then the
       proposals (integer (status, reason) pairs, a proposable status, a reason
       in 0-10, non-empty exactly with ``status.proposal``), then the
       backward proposals (``backward_proposals()``, default none: pairs of
       the proposals); then the backward rules of a backward run: none but
       ``clamp_alive`` at both boundaries in 3-D, no proposal outside the
       backward proposals of a module with a ``post_step`` kernel (2-D and
       3-D; a module that only declares proposals is accepted), the module's
       own backward policy;
    4. across modules: one masked primary field per run at most, the writers
       and readers of every resource, the run order, the properties together,
       then the kernels of the driven hooks: every input a name of
       ``kelp.api.HOOK_INPUTS`` for its hook, a property of the run (any
       module's) of the dtype float64, float32, int32, int8 or uint8 with a
       finite initial value (``int64`` and a NaN initial value refused naming
       the property), ``const.<identifier>`` or (init only)
       ``seed_column_<k>`` with ``k >= 7``; the ``post_step`` inputs
       ``ice_*`` and ``coastal`` only with a masked primary field; an
       ``init_particles`` kernel writes exactly one float64 property of its
       own module, no property written by two; a ``vertical_velocity`` kernel
       has exactly one output and its module writes ``velocity.vertical`` (a
       writer of that resource without such a kernel is accepted); a
       ``post_step`` kernel has the outputs ``(status, reason[, z],
       *writes)`` (the head of :data:`POST_STEP_OUTPUTS`; each write once, a
       property of its own module of a kernel dtype or ``mask.<name>``), its
       ``KernelSpec.write_when`` maps each masked property output to one mask
       output and uses every mask output (``write_when`` on another hook is
       refused), and its module writes ``status.proposal``; in a module that
       proposes ``SURFACED`` or ``SETTLED`` it has the depth output ``z``
       (the run refuses a fired ``SURFACED`` proposal not at ``z_top``, a
       ``SETTLED`` one not at ``z_bot``); ``KernelSpec.needs_geo_pos`` is a
       bool (``numpy.bool_`` accepted), true only on a ``vertical_velocity``
       or ``post_step`` kernel, and true exactly when the kernel reads
       ``lon_geo`` or ``lat_geo`` (``n_j2000`` needs no flag);
    5. the capability matrix of the run, then, with a masked primary field
       (``ResolvedModules.primary_mask``), the run facts it needs
       (``numerics.uv_interp: barycentric``, no ``elem_search: walk``, no PCHIP,
       ``mode.sigma_layer`` null or 0, ``mode.var_u`` and ``mode.var_v`` named, a
       declared clock, the HEALPix dual geometry, no ``on_exhausted: cycle``,
       ``mesh.wet_mask_vars`` on HEALPix), then in a 2-D run no ``post_step``
       kernel that reads ``z_top`` or ``z_bot`` or outputs ``z``;
    6. the pair rules.
    """
    if not _check_raw(raw):
        return None
    # 1. the shape of the section
    for name, entry in raw.items():
        if not isinstance(name, str):
            raise ValueError(f"modules: module names are strings, got {_type_name(name)} {name!r}")
        if entry is not None and not isinstance(entry, Mapping):
            raise ValueError(f"modules: the settings of {name!r} must be a mapping (or empty), "
                             f"got {_type_name(entry)}")
    names = sorted(raw)
    # 2. known modules
    known = known_modules()
    classes: Dict[str, type] = {}
    for name in names:
        if name not in known:
            listed = ", ".join(known) if known else "none in this version"
            raise ValueError(f"modules: unknown module {name!r}; known modules: {listed}")
        classes[name] = _module_class(name)
    # 3. each module on its own
    parts: Dict[str, Dict[str, Any]] = {}
    for name in names:
        cls = classes[name]
        entry = raw[name]
        try:
            inst = cls.parse_config(dict(entry or {}))
        except (ValueError, TypeError) as exc:
            raise ValueError(f"modules.{name}: {exc}") from exc
        if not isinstance(inst, cls):
            raise TypeError(f"modules.{name}: parse_config must return an instance of the module "
                            f"class, got {_type_name(inst)}")
        config = _canonical(name, inst)
        try:
            specs = check_property_specs(tuple(inst.properties()))
        except ValueError as exc:
            raise ValueError(f"modules.{name}: {exc}") from exc
        except TypeError as exc:
            raise TypeError(f"modules.{name}: {exc}") from exc
        for spec in specs:
            if spec.name in _HOOK_INPUT_NAMES or spec.name.startswith(_SEED_COLUMN_PREFIX):
                raise ValueError(f"modules.{name}: property {spec.name!r}: the name is reserved "
                                 "(an input of a hook, or seed_column_<k>)")
        record_written = written_properties(specs)
        for spec in record_written:
            if np.dtype(spec.dtype).kind in "iu":
                raise ValueError(f"modules.{name}: property {spec.name!r} ({spec.dtype}) is "
                                 "written to the trajectory output, which this version of KELP "
                                 "does for float properties only; valid: PropertySpec(..., "
                                 "to_write=False), or the dtype float64 or float32")
        # a written variable of either scope may not take the name of a sampled field
        for spec in record_written + trajectory_properties(specs):
            if spec.name in facts.sample_vars:
                raise ValueError(f"modules.{name}: property {spec.name!r} is written to the "
                                 "trajectory output, and mode.sample_vars writes a sampled field "
                                 "of the same name; valid: a property name not in "
                                 "mode.sample_vars, or PropertySpec(..., to_write=False)")
        masked = _check_fields(name, tuple(inst.required_fields()))
        kernels = tuple(inst.kernels())
        for kernel in kernels:
            if not isinstance(kernel, KernelSpec):
                raise TypeError(f"modules.{name}: kernels must give KernelSpec items, got "
                                f"{_type_name(kernel)}")
            if kernel.hook not in KNOWN_HOOKS:
                raise ValueError(f"modules.{name}: unknown hook {kernel.hook!r}; known hooks: "
                                 f"{', '.join(KNOWN_HOOKS)}")
            if kernel.hook not in DRIVEN_HOOKS:
                raise ValueError(f"modules.{name}: hook {kernel.hook!r} is not driven by this "
                                 "version of KELP")
        streams = _rng_streams(name, inst)
        backward = inst.backward_policy()
        if not isinstance(backward, BackwardPolicy):
            raise TypeError(f"modules.{name}: backward_policy must return a BackwardPolicy, got "
                            f"{_type_name(backward)}")
        declared = inst.resources()
        if not isinstance(declared, Resources):
            raise TypeError(f"modules.{name}: resources must return a Resources, got "
                            f"{_type_name(declared)}")
        writes = resources.module_writes(name, declared, [s.name for s in specs])
        optional = {}
        for method, default in OPTIONAL_METHODS.items():
            bound = getattr(inst, method, None)
            optional[method] = bound() if bound is not None else default(inst)
        bounds = optional["boundaries"] if "boundaries" in optional else Boundaries()
        props = optional["proposals"] if "proposals" in optional else ()
        bounds = _check_boundaries(name, bounds, writes)
        props = _check_proposals(name, props, writes)
        back_props = _check_backward_set(name, optional.get("backward_proposals", ()), props)
        # the backward rules: the outcome check first (its message names the side and the
        # outcome to change), then the proposals, then the module's own policy
        _check_backward_outcomes(name, bounds, facts)
        _check_backward_proposals(name, props, back_props, kernels, facts)
        if backward is BackwardPolicy.REFUSE and facts.time_dir < 0:
            raise ValueError(f"modules.{name}: backward tracking refused by the module "
                             f"(backward policy {backward.value})")
        if "boundaries" in optional:
            optional["boundaries"] = bounds
        if "proposals" in optional:
            optional["proposals"] = props
        if "backward_proposals" in optional:
            optional["backward_proposals"] = back_props
        statuses = [_OUTCOME_STATUS[o] for o in (bounds.surface, bounds.bottom)
                    if o is not Outcome.CLAMP_ALIVE]
        statuses += [s for s, _ in props]
        needs = (bounds != Boundaries() or bool(props)
                 or any(REASON_INPUTS & set(k.inputs) for k in kernels))
        parts[name] = dict(cls=cls, inst=inst, config=config, specs=specs, writes=writes,
                           reads=frozenset(declared.reads), backward=backward, streams=streams,
                           optional=optional, statuses=statuses, reasons=[r for _, r in props],
                           needs_reasons=needs, kernels=kernels, masked=masked)
    # 4. across modules
    masked_names = [n for n in names if parts[n]["masked"] is not None]
    if len(masked_names) > 1:
        raise ValueError(f"modules: one primary-field mask per run: {masked_names[0]} and "
                         f"{masked_names[1]} both request masked_uv")
    primary_mask = None
    if masked_names:
        primary_mask = (masked_names[0],) + parts[masked_names[0]]["masked"]
    all_writes = {n: parts[n]["writes"] for n in names}
    all_reads = {n: parts[n]["reads"] for n in names}
    resources.check_writers_and_reads(all_writes, all_reads)
    order = resources.order_modules(all_writes, all_reads)
    properties = check_property_specs([s for n in names for s in parts[n]["specs"]])
    _check_kernels(names, parts, properties, primary_mask)
    # 5. the capability matrix, then the post_step inputs and outputs a 2-D run cannot drive
    rows = capabilities.check_capabilities(facts, names)
    if primary_mask is not None:
        _check_primary_mask_facts(primary_mask, facts)
    _check_post_step_2d(names, parts, facts)
    # 6. the pair rules
    resources.check_pair_rules(all_writes, facts)
    # 7. the result
    resolved = []
    for name in order:
        p = parts[name]
        cls = p["cls"]
        resolved.append(ResolvedModule(
            name=name, version=cls.version, module_id=cls.module_id, module=p["inst"],
            config=p["config"], properties=p["specs"], writes=p["writes"], reads=p["reads"],
            backward=p["backward"], rng_streams=MappingProxyType(p["streams"]),
            capability=rows[name], optional=MappingProxyType(p["optional"]),
            kernels=p["kernels"]))
    record = {m.name: {"config": m.config, "id": m.module_id, "version": m.version}
              for m in sorted(resolved, key=lambda m: m.name)}
    attribute = " ".join(f"{m.name}:{m.version}" for m in resolved)
    declared_set = declared_codes(facts.max_age,
                                  [c for n in names for c in parts[n]["statuses"]],
                                  [c for n in names for c in parts[n]["reasons"]])
    needs_reasons = any(parts[n]["needs_reasons"] for n in names)
    return ResolvedModules(modules=tuple(resolved), properties=properties, record=record,
                           attribute=attribute, facts=facts, declared=declared_set,
                           needs_reasons=needs_reasons, primary_mask=primary_mask)


def resolve_config(config) -> Optional[ResolvedModules]:
    """The same three first steps on config.modules (None -> None; not a Mapping -> ValueError; empty ->
    None, run_facts is then not called), then resolve_modules(config.modules, run_facts(config))."""
    raw = config.modules
    if not _check_raw(raw):
        return None
    return resolve_modules(raw, capabilities.run_facts(config))


def column_active(resolved: Optional[ResolvedModules]) -> bool:
    """True when the run's vertical column step is active: a 3-D run (``facts.vertical != "2d"``)
    with a module that writes ``velocity.vertical``, ``boundary.surface`` or ``boundary.bottom``.
    False without modules (``None``)."""
    if resolved is None or resolved.facts.vertical == "2d":
        return False
    return any(m.writes & _COLUMN_RESOURCES for m in resolved.modules)


def column_active_config(config) -> bool:
    """:func:`column_active` from the configuration alone: False at once when ``config.modules`` is
    missing or empty (no resolution), else ``column_active(resolve_config(config))``."""
    if not getattr(config, "modules", None):
        return False
    return column_active(resolve_config(config))


def _listed(items) -> str:
    items = sorted(items)
    return ", ".join(items) if items else "none"


def info_lines(resolved: ResolvedModules) -> List[str]:
    """The ``Modules:`` block of ``kelp info``: the run order, then one block per
    module in run order (properties, then ``output:`` with the properties written
    to the trajectory output at every record when it has any, then ``per
    trajectory:`` with its properties of scope ``"trajectory"`` when it has any, writes, reads, backward policy,
    capability; then its outcomes when one is not ``clamp_alive`` and its
    proposals when it has any); at the end the declared statuses when a module status (6-8) is
    declared, and a line on the failure reasons when the modules need them."""
    lines = [f"  {'Modules:':<19}" + ", ".join(m.name for m in resolved.modules)]
    for m in resolved.modules:
        props = [f"{p.name} {p.dtype} initial {p.initial!r}" for p in m.properties]
        lines.append(f"    {m.name} {m.version} (id {m.module_id})")
        lines.append(f"      {'properties:':<15}" + (", ".join(props) if props else "none"))
        written = written_properties(m.properties)
        if written:
            lines.append(f"      {'output:':<15}" + ", ".join(p.name for p in written))
        summaries = trajectory_properties(m.properties)
        if summaries:
            lines.append(f"      {'per trajectory:':<15} " + ", ".join(p.name for p in summaries))
        lines.append(f"      {'writes:':<15}" + _listed(m.writes))
        lines.append(f"      {'reads:':<15}" + _listed(m.reads))
        lines.append(f"      {'backward:':<15}" + m.backward.value)
        lines.append(f"      {'capability:':<15}allowed (row {m.capability.row_id})")
        bounds = m.optional.get("boundaries", Boundaries())
        if bounds != Boundaries():
            lines.append(f"      {'outcomes:':<15}surface {bounds.surface.name.lower()}, "
                         f"bottom {bounds.bottom.name.lower()}")
        proposed = m.optional.get("proposals", ())
        if proposed:
            lines.append(f"      {'proposals:':<15}" + ", ".join(
                f"{status_to_string(s)}/{failure_reason_to_string(r)}" for s, r in proposed))
    if any(c in MODULE_STATUSES for c in resolved.declared.statuses):
        lines.append(f"    {'statuses:':<17}" + " ".join(
            status_to_string(c) for c in resolved.declared.statuses))
    if resolved.needs_reasons:
        lines.append(f"    {'failure reasons:':<17}tracked (the modules need them)")
    return lines
