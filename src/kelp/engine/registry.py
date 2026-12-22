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
compatibility record, and the trajectory attribute.

Methods a later version of KELP adds to the protocol are optional: the
registry looks each up on the configured instance and, when it is absent,
calls its default from :data:`OPTIONAL_METHODS` (none in this version).

This module imports only the standard library, ``kelp.api``,
``kelp.core.properties`` and the engine's resources and capabilities.
"""
from __future__ import annotations

import importlib
import json
import math
import numbers
import re
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, Dict, FrozenSet, List, Mapping, Optional, Tuple

from ..api import (KNOWN_HOOKS, MODULE_ID_MIN, REQUIRED_ATTRIBUTES, REQUIRED_METHODS,
                   BackwardPolicy, KernelSpec, Resources)
from ..api import ids as _api_ids
from ..core.properties import PropertySpec, check_property_specs
from . import capabilities
from . import resources
from .capabilities import CapabilityRow, RunFacts

__all__ = ["BUILTIN_MODULES", "DRIVEN_HOOKS", "ID_LIMIT", "OPTIONAL_METHODS", "ResolvedModule",
           "ResolvedModules", "info_lines", "known_modules", "register_module", "resolve_config",
           "resolve_modules"]

#: name -> "package.module:Class" of every built-in module, imported on first use; none yet
BUILTIN_MODULES: Mapping[str, str] = MappingProxyType({})
#: the hooks this version of KELP drives: none
DRIVEN_HOOKS: FrozenSet[str] = frozenset()
#: name -> default(instance) of every optional protocol method; none in this version
OPTIONAL_METHODS: Mapping[str, Callable[[Any], Any]] = MappingProxyType({})
#: module ids and random-stream ids are below this limit (16 bits)
ID_LIMIT = 2 ** 16
_RUNTIME_MODULES: Dict[str, type] = {}
_NAME = re.compile(r"[a-z][a-z0-9_]*\Z")
_VERSION = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]*\Z")     # no space, no colon: the attribute joins name:version


def _type_name(value) -> str:
    t = type(value)
    if t.__module__ in ("builtins", None):
        return t.__qualname__
    return f"{t.__module__}.{t.__qualname__}"


def _check_module_class(cls: type) -> None:
    """The class alone, no uniqueness: refuses (TypeError) a class without one of REQUIRED_ATTRIBUTES /
    REQUIRED_METHODS, naming it; refuses (ValueError) a name not matching _NAME, a version not matching
    _VERSION, a module_id that is not exactly an int (bool refused), below MODULE_ID_MIN or >= ID_LIMIT."""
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
    optional: Mapping[str, Any]          # OPTIONAL_METHODS results


@dataclass(frozen=True, eq=False)
class ResolvedModules:
    """The configured modules of a run, checked together."""
    modules: Tuple[ResolvedModule, ...]   # run order
    properties: Tuple[PropertySpec, ...]  # check_property_specs over all modules together (never WET_STREAK)
    record: Dict[str, Any]                # {name: {"config": ..., "id": ..., "version": ...}}
    attribute: str                        # "name:version name:version", run order
    facts: RunFacts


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


def resolve_modules(raw: Mapping[str, Any], facts: RunFacts) -> Optional[ResolvedModules]:
    """In this order: raw None -> None; raw not a Mapping -> ValueError ("modules: the section must be a
    mapping of module names to their settings (or empty), got list []"); raw empty -> None; else every
    check below, in this order, each refusal before any output.

    1. every name a ``str``, every value a mapping or None;
    2. every name known (a built-in class is imported and checked);
    3. per module, in name order: its config, the canonical config (exactly
       JSON values), its properties, no required field, its kernels (no hook is
       driven by this version), its random streams, its backward policy, its
       resources, the optional methods;
    4. across modules: the writers and readers of every resource, the run order,
       the properties together;
    5. the capability matrix of the run;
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
        fields = tuple(inst.required_fields())
        if fields:
            raise ValueError(f"modules.{name}: module fields are not read by this version of KELP "
                             f"(required_fields gives {len(fields)})")
        for kernel in tuple(inst.kernels()):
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
        if backward is BackwardPolicy.REFUSE and facts.time_dir < 0:
            raise ValueError(f"modules.{name}: backward tracking refused by the module "
                             f"(backward policy {backward.value})")
        declared = inst.resources()
        if not isinstance(declared, Resources):
            raise TypeError(f"modules.{name}: resources must return a Resources, got "
                            f"{_type_name(declared)}")
        writes = resources.module_writes(name, declared, [s.name for s in specs])
        optional = {}
        for method, default in OPTIONAL_METHODS.items():
            bound = getattr(inst, method, None)
            optional[method] = bound() if bound is not None else default(inst)
        parts[name] = dict(cls=cls, inst=inst, config=config, specs=specs, writes=writes,
                           reads=frozenset(declared.reads), backward=backward, streams=streams,
                           optional=optional)
    # 4. across modules
    all_writes = {n: parts[n]["writes"] for n in names}
    all_reads = {n: parts[n]["reads"] for n in names}
    resources.check_writers_and_reads(all_writes, all_reads)
    order = resources.order_modules(all_writes, all_reads)
    properties = check_property_specs([s for n in names for s in parts[n]["specs"]])
    # 5. the capability matrix
    rows = capabilities.check_capabilities(facts, names)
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
            capability=rows[name], optional=MappingProxyType(p["optional"])))
    record = {m.name: {"config": m.config, "id": m.module_id, "version": m.version}
              for m in sorted(resolved, key=lambda m: m.name)}
    attribute = " ".join(f"{m.name}:{m.version}" for m in resolved)
    return ResolvedModules(modules=tuple(resolved), properties=properties, record=record,
                           attribute=attribute, facts=facts)


def resolve_config(config) -> Optional[ResolvedModules]:
    """The same three first steps on config.modules (None -> None; not a Mapping -> ValueError; empty ->
    None, run_facts is then not called), then resolve_modules(config.modules, run_facts(config))."""
    raw = config.modules
    if not _check_raw(raw):
        return None
    return resolve_modules(raw, capabilities.run_facts(config))


def _listed(items) -> str:
    items = sorted(items)
    return ", ".join(items) if items else "none"


def info_lines(resolved: ResolvedModules) -> List[str]:
    """The ``Modules:`` block of ``kelp info``: the run order, then one block per
    module in run order (properties, writes, reads, backward policy, capability)."""
    lines = [f"  {'Modules:':<19}" + ", ".join(m.name for m in resolved.modules)]
    for m in resolved.modules:
        props = [f"{p.name} {p.dtype} initial {p.initial!r}" for p in m.properties]
        lines.append(f"    {m.name} {m.version} (id {m.module_id})")
        lines.append(f"      {'properties:':<15}" + (", ".join(props) if props else "none"))
        lines.append(f"      {'writes:':<15}" + _listed(m.writes))
        lines.append(f"      {'reads:':<15}" + _listed(m.reads))
        lines.append(f"      {'backward:':<15}" + m.backward.value)
        lines.append(f"      {'capability:':<15}allowed (row {m.capability.row_id})")
    return lines
