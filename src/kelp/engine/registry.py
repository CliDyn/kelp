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
surface and the bed, default both ``CLAMP_ALIVE``) and ``proposals()`` (the
``(status, reason)`` pairs the module may propose, default none); both are
checked against the module's resources (``boundary.surface``,
``boundary.bottom``, ``status.proposal``) and decide the declared codes.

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
                   BackwardPolicy, Boundaries, KernelSpec, Outcome, Preflight, Resources)
from ..api import ids as _api_ids
from ..core.particles import (MODULE_STATUSES, ParticleStatus, failure_reason_to_string,
                              status_to_string)
from ..core.properties import PropertySpec, check_property_specs, written_properties
from . import capabilities
from . import resources
from .capabilities import CapabilityRow, RunFacts
from .status import DeclaredCodes, declared_codes

__all__ = ["BOTTOM_OUTCOMES", "BUILTIN_MODULES", "DRIVEN_HOOKS", "ID_LIMIT", "OPTIONAL_METHODS",
           "POST_STEP_OUTPUTS", "PROPOSABLE", "REASON_INPUTS", "ResolvedModule", "ResolvedModules", "SURFACE_OUTCOMES",
           "column_active", "column_active_config", "info_lines", "known_modules", "register_module",
           "resolve_config", "resolve_modules"]

#: name -> "package.module:Class" of every built-in module, imported on first use
BUILTIN_MODULES: Mapping[str, str] = MappingProxyType({
    "buoyancy": "kelp.modules.buoyancy:Buoyancy",
    "dvm": "kelp.modules.dvm:DielMigration",
})
#: the hooks this version of KELP drives (their inputs: kelp.api.HOOK_INPUTS)
DRIVEN_HOOKS: FrozenSet[str] = frozenset({"init_particles", "vertical_velocity", "post_step"})
#: the outputs a post_step kernel may have, in this order: a status proposal and, optionally, its depth
POST_STEP_OUTPUTS: Tuple[Tuple[str, ...], ...] = (("status", "reason", "z"), ("status", "reason"))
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
_GEO_HOOKS: FrozenSet[str] = frozenset({"vertical_velocity"})
_SEED_COLUMN_PREFIX = "seed_column_"
#: name -> default(instance) of every optional protocol method
OPTIONAL_METHODS: Mapping[str, Callable[[Any], Any]] = MappingProxyType({
    "boundaries": lambda m: Boundaries(),
    "proposals": lambda m: (),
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
#: the reasons a proposal may carry: those the trajectory store's flags list in this version
_PROPOSABLE_REASONS = range(0, 5)
#: the status each non-default outcome declares
_OUTCOME_STATUS: Mapping[Outcome, int] = MappingProxyType({
    Outcome.TO_SURFACED: int(ParticleStatus.SURFACED),
    Outcome.TO_SETTLED: int(ParticleStatus.SETTLED),
    Outcome.TO_RETIRED: int(ParticleStatus.RETIRED),
})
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


def _check_proposals(name: str, props, writes: FrozenSet[str]) -> Tuple[Tuple[int, int], ...]:
    """The proposals of module ``name`` as the sorted tuple of unique (status, reason) int pairs.
    TypeError: not a tuple or list, an item not a 2-tuple, an element not an integer or a bool;
    ValueError: a status not in PROPOSABLE, a reason not in 0-4, proposals without the resource
    status.proposal or the resource without proposals."""
    if not isinstance(props, (tuple, list)):
        raise TypeError(f"modules.{name}: proposals must return a tuple of (status, reason) "
                        f"pairs, got {_type_name(props)}")
    pairs = set()
    for i, item in enumerate(props):
        if not (isinstance(item, tuple) and len(item) == 2 and all(_is_code(v) for v in item)):
            raise TypeError(f"modules.{name}: proposals[{i}] must be a (status, reason) pair of "
                            f"integers, got {item!r}")
        status, reason = int(item[0]), int(item[1])
        if status not in PROPOSABLE:
            valid = ", ".join(f"{status_to_string(c)} ({c})" for c in PROPOSABLE)
            raise ValueError(f"modules.{name}: proposals[{i}]: status {status} cannot be "
                             f"proposed by a module; valid: {valid}")
        if reason not in _PROPOSABLE_REASONS:
            raise ValueError(f"modules.{name}: proposals[{i}]: reason {reason} is not written by "
                             f"this version of KELP; valid: {_PROPOSABLE_REASONS[0]}-"
                             f"{_PROPOSABLE_REASONS[-1]}")
        pairs.add((status, reason))
    if pairs and "status.proposal" not in writes:
        raise ValueError(f"modules.{name}: proposals need the resource status.proposal in "
                         "resources().writes")
    if not pairs and "status.proposal" in writes:
        raise ValueError(f"modules.{name}: writes status.proposal but proposes nothing")
    return tuple(sorted(pairs))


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
                              kernels: Tuple[KernelSpec, ...], facts: RunFacts) -> None:
    """Refuses (ValueError) the status proposals of a module with a ``post_step`` kernel (the
    kernel that issues them) in a backward run, 2-D or 3-D: a proposed status change is not
    time-reversible.  A module that only declares proposals, without such a kernel, is not
    refused here (its absorbing boundary outcomes are refused by
    :func:`_check_backward_outcomes`).  ``props`` are the checked pairs of
    :func:`_check_proposals`."""
    if facts.time_dir >= 0 or not props:
        return
    if not any(k.hook == "post_step" for k in kernels):
        return
    pairs = ", ".join(f"{status_to_string(s)}/{failure_reason_to_string(r)}" for s, r in props)
    raise ValueError(f"modules.{name}: the status proposals {pairs} cannot run backward (a "
                     "proposed status change is not time-reversible); valid: a forward run")


def _function_name(kernel: KernelSpec) -> str:
    return getattr(kernel.function, "__name__", repr(kernel.function))


def _is_hook_input(x, hook: str, float_properties: FrozenSet[str]) -> bool:
    """A fixed input of ``hook``, a float64 property of the run, ``const.<identifier>`` (not a
    keyword) or, for init_particles only, ``seed_column_<k>`` with ``k >= 7`` (no leading zero)."""
    if not isinstance(x, str):
        return False
    if x in HOOK_INPUTS[hook] or x in float_properties:
        return True
    if x.startswith("const."):
        rest = x[len("const."):]
        return rest.isidentifier() and not keyword.iskeyword(rest)
    if hook == "init_particles":
        match = _SEED_COLUMN.match(x)
        return match is not None and int(match.group(1)) >= _SEED_COLUMN_MIN
    return False


def _check_kernels(names, parts, properties: Tuple[PropertySpec, ...]) -> None:
    """The inputs and outputs of the kernels of the driven hooks (the hooks of HOOK_INPUTS), per
    module in name order, per kernel in declaration order, against the float64 properties of the
    whole run; refuses (ValueError) naming the module, the kernel and the rule."""
    float_properties = frozenset(p.name for p in properties if p.dtype == "float64")
    init_writers: Dict[str, Tuple[str, str]] = {}
    for name in names:
        own = sorted(s.name for s in parts[name]["specs"] if s.dtype == "float64")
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
                raise ValueError(f"{where}: needs_geo_pos is driven for vertical_velocity "
                                 "kernels only in this version of KELP")
            for x in kernel.inputs:
                if not _is_hook_input(x, hook, float_properties):
                    seed = (f", seed_column_<k> with k >= {_SEED_COLUMN_MIN}"
                            if hook == "init_particles" else "")
                    raise ValueError(f"{where}: input {x!r} is not an input of the hook {hook}; "
                                     f"valid: {', '.join(HOOK_INPUTS[hook])}, a float64 property "
                                     f"of the run, const.<name>{seed}")
            outputs = tuple(kernel.outputs)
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
            elif hook == "post_step":
                if outputs not in POST_STEP_OUTPUTS:
                    raise ValueError(f"{where}: a post_step kernel has the outputs (status, "
                                     f"reason, z) or (status, reason), got {outputs!r}; valid: "
                                     "the outputs status, reason and optionally z, in that order")
                if "status.proposal" not in parts[name]["writes"]:
                    raise ValueError(f"{where}: a post_step kernel needs the resource "
                                     "status.proposal in resources().writes")
                bound = sorted({s for s, _r in parts[name]["optional"].get("proposals", ())
                                if s in _BOUND_STATUSES})
                if bound and outputs != POST_STEP_OUTPUTS[0]:
                    names = " and ".join(status_to_string(s) for s in bound)
                    raise ValueError(f"{where}: a post_step kernel of a module that proposes "
                                     f"{names} has the outputs (status, reason, z), got "
                                     f"{outputs!r}; valid: the depth output z, z_top for "
                                     "surfaced and z_bot for settled")
            else:  # vertical_velocity
                read_geo = [x for x in _GEO_INPUTS if x in kernel.inputs]
                if read_geo and not geo:
                    raise ValueError(f"{where}: reads {read_geo[0]}, which needs "
                                     "KernelSpec(..., needs_geo_pos=True)")
                if geo and not read_geo:
                    raise ValueError(f"{where}: needs_geo_pos=True, but the kernel reads neither "
                                     f"{' nor '.join(_GEO_INPUTS)}; valid: needs_geo_pos=False, "
                                     f"or the inputs {', '.join(_GEO_INPUTS)}")
                if len(outputs) != 1:
                    raise ValueError(f"{where}: a vertical_velocity kernel has exactly one output, "
                                     f"got {len(outputs)}; valid: one output, the term in m/s "
                                     "(any name)")
                if "velocity.vertical" not in parts[name]["writes"]:
                    raise ValueError(f"{where}: a vertical_velocity kernel needs the resource "
                                     "velocity.vertical in resources().writes")


def _check_post_step_vertical(names, parts, facts: RunFacts) -> None:
    """Refuses (ValueError) a post_step kernel in a 2-D run: its inputs ``z_top``, ``z_bot`` are
    the bounds of a vertical column, which a 2-D run does not have."""
    if facts.vertical != "2d":
        return
    for name in names:
        for kernel in parts[name]["kernels"]:
            if kernel.hook == "post_step":
                raise ValueError(f"modules.{name}: kernel {_function_name(kernel)}: a post_step "
                                 "kernel needs a 3-D run in this version of KELP; valid: "
                                 "mode.Fdrift3D: true")


def resolve_modules(raw: Mapping[str, Any], facts: RunFacts) -> Optional[ResolvedModules]:
    """In this order: raw None -> None; raw not a Mapping -> ValueError ("modules: the section must be a
    mapping of module names to their settings (or empty), got list []"); raw empty -> None; else every
    check below, in this order, each refusal before any output.

    1. every name a ``str``, every value a mapping or None;
    2. every name known (a built-in class is imported and checked);
    3. per module, in name order: its config, the canonical config (exactly
       JSON values), its properties (a property written to the trajectory
       output, ``to_write``, has a float dtype and a name not in
       ``mode.sample_vars``, ``facts.sample_vars``; an unwritten property
       passes both), no required field, its kernels (KernelSpec
       items of a known hook the version drives; stored), its random streams,
       its backward policy, its resources, the optional methods: the boundaries
       (a Boundaries of Outcome members, each accepted at its side, a
       non-default outcome exactly with the side's resource), then the
       proposals (integer (status, reason) pairs, a proposable status, a reason
       in 0-4, non-empty exactly with ``status.proposal``); then the backward
       rules of a backward run: none but ``clamp_alive`` at both boundaries in
       3-D, no proposal of a module with a ``post_step`` kernel (2-D and 3-D;
       a module that only declares proposals is accepted), the module's own
       backward policy;
    4. across modules: the writers and readers of every resource, the run order,
       the properties together, then the kernels of the driven hooks: every
       input a name of ``kelp.api.HOOK_INPUTS`` for its hook, a float64
       property of the run (any module's), ``const.<identifier>`` or (init
       only) ``seed_column_<k>`` with ``k >= 7``; an ``init_particles`` kernel
       writes exactly one float64 property of its own module, no property
       written by two; a ``vertical_velocity`` kernel has exactly one output and
       its module writes ``velocity.vertical`` (a writer of that resource
       without such a kernel is accepted); a ``post_step`` kernel has the
       outputs of :data:`POST_STEP_OUTPUTS` and its module writes
       ``status.proposal``; in a module that proposes ``SURFACED`` or
       ``SETTLED`` it has the depth output ``z`` (the run refuses a fired
       ``SURFACED`` proposal not at ``z_top``, a ``SETTLED`` one not at
       ``z_bot``); ``KernelSpec.needs_geo_pos`` is a bool (``numpy.bool_``
       accepted), true only on a ``vertical_velocity`` kernel, and true
       exactly when the kernel reads ``lon_geo`` or ``lat_geo`` (``n_j2000``
       needs no flag);
    5. the capability matrix of the run, then no ``post_step`` kernel in a 2-D
       run;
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
        for spec in written_properties(specs):
            if np.dtype(spec.dtype).kind in "iu":
                raise ValueError(f"modules.{name}: property {spec.name!r} ({spec.dtype}) is "
                                 "written to the trajectory output, which this version of KELP "
                                 "does for float properties only; valid: PropertySpec(..., "
                                 "to_write=False), or the dtype float64 or float32")
            if spec.name in facts.sample_vars:
                raise ValueError(f"modules.{name}: property {spec.name!r} is written to the "
                                 "trajectory output, and mode.sample_vars writes a sampled field "
                                 "of the same name; valid: a property name not in "
                                 "mode.sample_vars, or PropertySpec(..., to_write=False)")
        fields = tuple(inst.required_fields())
        if fields:
            raise ValueError(f"modules.{name}: module fields are not read by this version of KELP "
                             f"(required_fields gives {len(fields)})")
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
        # the backward rules: the outcome check first (its message names the side and the
        # outcome to change), then the proposals, then the module's own policy
        _check_backward_outcomes(name, bounds, facts)
        _check_backward_proposals(name, props, kernels, facts)
        if backward is BackwardPolicy.REFUSE and facts.time_dir < 0:
            raise ValueError(f"modules.{name}: backward tracking refused by the module "
                             f"(backward policy {backward.value})")
        if "boundaries" in optional:
            optional["boundaries"] = bounds
        if "proposals" in optional:
            optional["proposals"] = props
        statuses = [_OUTCOME_STATUS[o] for o in (bounds.surface, bounds.bottom)
                    if o is not Outcome.CLAMP_ALIVE]
        statuses += [s for s, _ in props]
        needs = (bounds != Boundaries() or bool(props)
                 or any(REASON_INPUTS & set(k.inputs) for k in kernels))
        parts[name] = dict(cls=cls, inst=inst, config=config, specs=specs, writes=writes,
                           reads=frozenset(declared.reads), backward=backward, streams=streams,
                           optional=optional, statuses=statuses, reasons=[r for _, r in props],
                           needs_reasons=needs, kernels=kernels)
    # 4. across modules
    all_writes = {n: parts[n]["writes"] for n in names}
    all_reads = {n: parts[n]["reads"] for n in names}
    resources.check_writers_and_reads(all_writes, all_reads)
    order = resources.order_modules(all_writes, all_reads)
    properties = check_property_specs([s for n in names for s in parts[n]["specs"]])
    _check_kernels(names, parts, properties)
    # 5. the capability matrix, then the hooks a 2-D run cannot drive
    rows = capabilities.check_capabilities(facts, names)
    _check_post_step_vertical(names, parts, facts)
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
                           needs_reasons=needs_reasons)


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
    to the trajectory output when it has any, writes, reads, backward policy,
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
