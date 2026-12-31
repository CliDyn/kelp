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
``(status, reason)`` pairs the module may propose, default none),
``backward_proposals()`` (the pairs of ``proposals()`` the module allows in a
backward run, default none), ``initial_pairs()`` (the ``(status, reason)``
pairs its ``init_particles`` kernel may give a particle at release, default
none), ``capability_name()`` (the name the capability matrix matches,
default the module's name), ``reads_ts_convention()`` (whether the module
depends on ``data.ts_convention``, default no), ``refuses_resuspension()`` (a reason to
refuse the resuspension of beached particles, default None; checked by
:func:`resolve_config`), ``backward_refusal()`` (the text of the refusal of
a backward run, default None: the registry's own texts) and ``bed_map()`` (the map of
``data.maps`` that gives the bed, default None; :class:`BedMapUse`); the boundaries, the proposals and the initial
pairs are checked against the module's resources (``boundary.surface``,
``boundary.bottom``, ``status.proposal``, ``status.initial``) and decide the
declared codes.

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
from pathlib import Path
from types import MappingProxyType
from typing import (Any, Callable, Dict, FrozenSet, List, Mapping, Optional, Sequence,
                    Tuple)

import numpy as np

from ..api import (FIELD_ROLES, HOOK_INPUTS, KNOWN_HOOKS, MODULE_ID_MIN, REQUIRED_ATTRIBUTES,
                   REQUIRED_METHODS,
                   BackwardPolicy, Boundaries, FieldRequirement, KernelSpec, Outcome, Preflight,
                   Resources, RunShape)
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

__all__ = ["BED_MAP_RULES", "BOTTOM_OUTCOMES", "BedMapUse", "BUILTIN_MODULES", "DRIVEN_HOOKS", "HARMONIC",
           "HarmonicUse", "ID_LIMIT", "IceSource",
           "LOCK_OUTPUTS", "OPTIONAL_METHODS",
           "POST_STEP_OUTPUTS", "PROPOSABLE", "REASON_INPUTS", "ResolvedModule", "ResolvedModules",
           "SURFACE_OUTCOMES", "StreamField", "VELOCITY_ADD_OUTPUTS", "VELOCITY_WRITER_HOOKS",
           "column_active", "column_active_config", "info_lines", "known_modules",
           "reads_ts_convention_config", "register_module", "resolve_config",
           "resolve_module_paths", "resolve_modules", "velocity_terms_line"]

#: name -> "package.module:Class" of every built-in module, imported on first use
BUILTIN_MODULES: Mapping[str, str] = MappingProxyType({
    "buoyancy": "kelp.modules.buoyancy:Buoyancy",
    "dvm": "kelp.modules.dvm:DielMigration",
    "sea_ice": "kelp.modules.sea_ice:SeaIce",
    "windage": "kelp.modules.windage:Windage",
    "stokes": "kelp.modules.stokes:Stokes",
    "bgc_traits": "kelp.modules.bgc_traits:BgcTraits",
    "oil": "kelp.modules.oil:Oil",
    "biofouling": "kelp.modules.biofouling:Biofouling",
    "regulated_sinking": "kelp.modules.regulated_sinking:RegulatedSinking",
    "iceberg": "kelp.modules.iceberg:Iceberg",
    "tides": "kelp.modules.tides:Tides",
})
#: the ``stream`` of a field that is summed from the harmonic constants of an atlas
HARMONIC = "harmonic constants"
#: the hooks this version of KELP drives (their inputs: kelp.api.HOOK_INPUTS)
DRIVEN_HOOKS: FrozenSet[str] = frozenset({"init_particles", "vertical_velocity", "post_step",
                                          "update_state", "velocity_add", "velocity_lock",
                                          "post_resolve"})
#: the hooks whose kernels write the particle's horizontal velocity
VELOCITY_WRITER_HOOKS: Tuple[str, ...] = ("velocity_add", "velocity_lock")
#: the outputs a velocity_lock kernel of kind "state" may have
LOCK_OUTPUTS: Tuple[Tuple[str, ...], ...] = (("alpha",), ("alpha", "kh_scale"))
#: the kinds of a velocity lock
_LOCK_KINDS: Tuple[str, ...] = ("state", "field")
#: the velocity_lock inputs of a stage: read only by a kernel of kind "field"
_FIELD_LOCK_INPUTS: Tuple[str, ...] = ("stage", "c_stage", "lon", "lat", "z", "lock_conc",
                                       "lock_conc_ok", "lock_uv_ok", "lock_thick",
                                       "lock_thick_ok")
#: the statuses a velocity_lock kernel of kind "field" may run on (the particles the
#: integrator moves)
_FIELD_LOCK_STATUSES: Tuple[str, ...] = ("ALIVE", "SURFACED")
#: the hooks a module has at most one kernel of
_ONE_PER_MODULE: Tuple[str, ...] = ("update_state", "velocity_add", "velocity_lock",
                                    "post_resolve")
#: the hooks whose kernels write properties of their module under write masks
_WRITE_HOOKS: Tuple[str, ...] = ("post_step", "update_state", "post_resolve")
#: the hooks whose kernels read the ice inputs (ice_*, coastal)
_ICE_HOOKS: Tuple[str, ...] = ("post_step", "post_resolve")
#: the statuses an init_particles kernel may give a particle (status.initial)
_INITIAL_STATUSES: Tuple[int, ...] = (int(ParticleStatus.ALIVE), int(ParticleStatus.SURFACED))
#: the outputs of an init_particles kernel that sets the initial state (then, optionally, one
#: float64 or int64 property)
_INITIAL_OUTPUTS: Tuple[str, ...] = ("status", "reason")
#: the outputs a velocity_add kernel may have
VELOCITY_ADD_OUTPUTS: Tuple[Tuple[str, ...], ...] = (("du", "dv"), ("du", "dv", "fail"))
#: the hooks whose kernels may declare KernelSpec.statuses
_STATUS_HOOKS: FrozenSet[str] = frozenset({"update_state"})
#: the statuses an update_state kernel may run on (the statuses with a live position)
_STATUS_NAMES: Tuple[str, ...] = ("ALIVE", "SURFACED", "SETTLED", "BEACHED")
#: the default of KernelSpec.statuses
_DEFAULT_STATUSES: Tuple[str, ...] = ("ALIVE",)
#: the hooks whose kernels may read field.<v> / field_ok.<v>; all but velocity_add read the
#: held step-start sample of a passive_step field only
_FIELD_HOOKS: FrozenSet[str] = frozenset({"update_state", "velocity_add", "vertical_velocity",
                                          "post_step"})
#: the kernel inputs of a field sample and of its validity
_FIELD_PREFIX = "field."
_FIELD_OK_PREFIX = "field_ok."
#: the inputs of update_state that exist only in a 3-D run
_LAYER_INPUTS: Tuple[str, ...] = ("layer", "layer_dz", "on_bed")
#: the stream evaluators of this version: requirements on a stream of the run's own mesh,
#: expanded at resolution, exempt from the reader rule, evaluated by the core (the ice lock
#: and the end-of-step evaluation)
_STREAM_EVALUATORS: Tuple[str, ...] = ("masked_uv", "conc_at")
#: the fixed head of the outputs of a post_step kernel: a status proposal and, optionally, its
#: depth; the writes (properties of the kernel's module and mask.<name> outputs) follow the head
POST_STEP_OUTPUTS: Tuple[Tuple[str, ...], ...] = (("status", "reason", "z"), ("status", "reason"))
#: the dtypes of a property a kernel reads (as float64: each is exact in it, int64 within
#: +-2**53, checked at the start) and of a property a post_step, update_state or post_resolve
#: kernel writes (int64 through the driver's guarded cast)
_KERNEL_DTYPES: Tuple[str, ...] = ("float64", "float32", "int32", "int8", "uint8", "int64")
#: the dtypes of a property an init_particles kernel writes
_INIT_DTYPES: Tuple[str, ...] = ("float64", "int64")
#: a write-mask output of a post_step kernel
_MASK_PREFIX = "mask."
_MASK = re.compile(r"mask\.[a-z][a-z0-9_]*\Z")
#: the core properties (no module writes them)
_CORE_PROPERTIES: FrozenSet[str] = frozenset(CORE_RESTART_NAMES)
#: post_step and post_resolve inputs that exist only in a run with an ice source (a masked_uv
#: field requirement; ResolvedModules.ice_source)
_MASKED_INPUTS: Tuple[str, ...] = ("ice_conc", "ice_conc_ok", "ice_conc0", "ice_conc0_ok",
                                   "ice_speed", "ice_all_masked", "ice_outside", "coastal",
                                   "ice_end_all_masked", "ice_thick", "ice_thick_ok",
                                   "ice_thick0", "ice_thick0_ok")
#: the inputs of the eight above that pure-ice mode has had from its first version
_PURE_ICE_INPUTS: Tuple[str, ...] = _MASKED_INPUTS[:8]
#: ice inputs that need the ice source on the primary stream (pure-ice mode)
_PRIMARY_ICE_INPUTS: Tuple[str, ...] = ("ice_conc0", "ice_conc0_ok", "ice_outside",
                                        "ice_thick0", "ice_thick0_ok")
#: ice inputs that need a conc_at requirement beside the masked_uv one
_THICK_INPUTS: Tuple[str, ...] = ("ice_thick", "ice_thick_ok", "ice_thick0", "ice_thick0_ok")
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
_GEO_HOOKS: FrozenSet[str] = frozenset({"vertical_velocity", "post_step", "update_state",
                                        "velocity_add", "post_resolve"})
_SEED_COLUMN_PREFIX = "seed_column_"
#: name -> default(instance) of every optional protocol method
OPTIONAL_METHODS: Mapping[str, Callable[[Any], Any]] = MappingProxyType({
    "boundaries": lambda m: Boundaries(),
    "proposals": lambda m: (),
    "backward_proposals": lambda m: (),
    "initial_pairs": lambda m: (),
    "capability_name": lambda m: type(m).name,
    "reads_ts_convention": lambda m: False,
    "releases_settled": lambda m: False,
    "refuses_resuspension": lambda m: None,
    "backward_refusal": lambda m: None,
    "bed_map": lambda m: None,
    "harmonics": lambda m: None,
})
#: how a map of the bed is read under a particle: the least depth within half of its length, or
#: the depth at its centre
BED_MAP_RULES: Tuple[str, ...] = ("footprint", "centre")
#: the post_step input that says whether depth_nn is that of the map
_MAP_OK = "depth_map_ok"
#: the outcomes accepted at the sea surface and at the bed
SURFACE_OUTCOMES: Tuple[Outcome, ...] = (Outcome.CLAMP_ALIVE, Outcome.TO_SURFACED,
                                         Outcome.TO_RETIRED)
BOTTOM_OUTCOMES: Tuple[Outcome, ...] = (Outcome.CLAMP_ALIVE, Outcome.TO_SETTLED,
                                        Outcome.TO_RETIRED)
#: the statuses a module may propose (int codes); EXPIRED belongs to time.max_age_days
PROPOSABLE: Tuple[int, ...] = (int(ParticleStatus.ALIVE), int(ParticleStatus.BEACHED),
                               int(ParticleStatus.OUTSIDE), int(ParticleStatus.SURFACED),
                               int(ParticleStatus.SETTLED), int(ParticleStatus.RETIRED))
#: the reasons a proposal may carry: every StatusReason member (0-12)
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
#: the thickness or volume beside it: (stream, role, evaluator); params exactly {"volume": 0 or 1}
_THICK_PRIMARY = ("primary", "passive_step", "conc_at")
#: a scalar of the run's own output sampled once per step: (stream, role, evaluator); its
#: source_var names the dataset's variable
_PASSIVE_PRIMARY = ("primary", "passive_step", None)
#: the evaluators of the run's own output over a depth (stream="primary")
_COLUMN_EVALUATORS: Tuple[str, ...] = ("column_anomaly", "column_mean", "column_at",
                                      "column_bottom", "column_top")
#: the refusal of a conc_at requirement whose params are not {"volume": 0 or 1}
_VOLUME_REFUSAL = 'conc_at needs params {"volume": 0 or 1}'
#: the refusal of a conc_at requirement without a masked_uv one on its source
_SAME_SOURCE_REFUSAL = "conc_at needs a masked_uv requirement on the same source"
#: kernel inputs that need the failure reasons tracked (not of an update_state kernel: without
#: them no module of the run gives a reason, and that of a particle with a live position is 0)
REASON_INPUTS: FrozenSet[str] = frozenset({"reason0", "reason", "reason_base"})
#: the one rule of the readers of a restart=False property (both patterns)
RESTART_FREE_RULE = ("a restart=False property is read only in the step that writes it; valid: "
                     "written by the module's post_step kernel without a write mask and read by "
                     "its post_resolve kernel, or (record output) written by one update_state "
                     "kernel and read by none")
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


@dataclass(frozen=True)
class StreamField:
    """One field of an auxiliary stream that a module reads, as resolved.

    ``role`` is the requirement's ``var`` (the east component of a vector
    whose north component is ``north``); ``kind`` the requirement's role
    (``"passive_step"`` or ``"active_stage"``); ``evaluator`` None, or the
    stream evaluator whose expansion gave the entry.
    """
    module: str
    module_id: int
    stream: str
    role: str
    north: Optional[str]
    level: Optional[str]
    units: Optional[str]
    kind: str
    max_interval_s: Optional[float]
    warn_interval_s: Optional[float]
    evaluator: Optional[str]
    cadence_key: Optional[str] = None    # the module's key a cadence refusal names


@dataclass(frozen=True)
class IceSource:
    """The run's ice source: its one ``masked_uv`` field requirement and the ``conc_at``
    requirement beside it.

    Attributes
    ----------
    module : str
        The module holding the ``masked_uv`` requirement.
    kind : str
        ``"primary"`` (the run's own velocity, pure-ice mode) or ``"stream"`` (an
        auxiliary stream on the run's mesh).
    stream : str
        ``"primary"``, or the name of the stream.
    conc : str
        The concentration: the variable (primary) or the stream's role.
    floor : float
        The stencil's concentration floor (``params["floor"]``).
    thick : str or None
        The thickness or volume variable (primary) or role (stream) of a ``conc_at``
        requirement on the same source; None without one.
    thick_is_volume : bool
        ``thick`` is a volume per area (``params["volume"]`` 1), not a thickness.
    """
    module: str
    kind: str
    stream: str
    conc: str
    floor: float
    thick: Optional[str] = None
    thick_is_volume: bool = False


@dataclass(frozen=True)
class PrimaryField:
    """One scalar of the run's own output a module reads once per step.

    Attributes
    ----------
    module, module_id
        The requesting module.
    role : str
        The name its kernels read (``field.<role>``, ``field_ok.<role>``).
    source_var : str
        The variable in the run's dataset.
    units : str or None
        The units class the variable must have (None: not checked).
    depth_from : str or None
        The property of the module that gives the depth of the sample, m
        (None: the particle's own depth).
    """
    module: str
    module_id: int
    role: str
    source_var: str
    units: Optional[str] = None
    depth_from: Optional[str] = None


@dataclass(frozen=True)
class ColumnField:
    """One field of the run's own output a module reads as an average over a depth, as the
    velocity at that depth or in the lowest wet layer, or as the top layer beside one (the
    evaluators ``column_*`` of
    ``FieldRequirement``).

    Attributes
    ----------
    module, module_id
        The requesting module.
    kind : str
        ``"active_stage"`` or ``"passive_step"``.
    evaluator : str
        ``"column_anomaly"``, ``"column_mean"``, ``"column_at"``, ``"column_bottom"`` or
        ``"column_top"``.
    role : str
        The name its kernels read; of a velocity the east component.
    north : str or None
        The role of the north component; None for a scalar.
    source_var : str or None
        The variable of a scalar in the run's dataset; None: the run's own velocity.
    depth_from : str or None
        The property of the module that gives the depth, m; None for ``column_top`` and
        ``column_bottom``.
    params : (float, float) or None
        ``(c1, c2)`` of the mean of ``max(c1 x + c2 x**2, 0)``; None: the plain mean.
    offset_const : str or None
        The constant of the module's preflight subtracted from a scalar first.
    units : str or None
        The units class the variable of a scalar must have (None: not checked).
    """
    module: str
    module_id: int
    kind: str
    evaluator: str
    role: str
    north: Optional[str]
    source_var: Optional[str]
    depth_from: Optional[str]
    params: Optional[Tuple[float, float]]
    offset_const: Optional[str]
    units: Optional[str] = None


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
    # every field of an auxiliary stream the modules read, in run order, one entry per
    # (module, requirement) and per entry of an expanded evaluator form
    stream_fields: Tuple[StreamField, ...] = ()
    # the modules with a kernel of VELOCITY_WRITER_HOOKS (velocity_add, velocity_lock), run order
    velocity_writers: Tuple[str, ...] = ()
    # (module, property) of every restart=False property, run order then property name
    restart_free: Tuple[Tuple[str, str], ...] = ()
    # the modules whose update_state kernel is skipped in this backward run (FREEZE_STATE)
    frozen_backward: Tuple[str, ...] = ()
    # the run's ice source (its masked_uv requirement, primary or stream); None without one
    ice_source: Optional[IceSource] = None
    # the module with the velocity_lock kernel (one writer of velocity.lock); None without one
    lock_writer: Optional[str] = None
    # the (status, reason) pairs of every initial_pairs() of the run, sorted
    initial: Tuple[Tuple[int, int], ...] = ()
    # the scalars of the run's own output the modules read once per step, in run order (never
    # among stream_fields); primary_scalars: the distinct source_var names of primary_fields,
    # then of column_fields, first appearance first
    primary_fields: Tuple[PrimaryField, ...] = ()
    primary_scalars: Tuple[str, ...] = ()
    # the velocity_lock kernel is of kind "field" (evaluated at every integrator stage)
    field_lock: bool = False
    # (module, role, source_var, max_interval_s, warn_interval_s) of every primary field with a
    # limit on its record interval, in run order (checked by engine.primary_cadence);
    # source_var None: the run's own velocity, one entry per module and limit
    primary_cadence: Tuple[Tuple[str, str, Optional[str], Optional[float], Optional[float]],
                           ...] = ()
    # FieldRequirement.cadence_key of each entry of primary_cadence
    primary_cadence_keys: Tuple[Optional[str], ...] = ()
    # the averages over a depth of the run's own output, in run order
    column_fields: Tuple[ColumnField, ...] = ()
    # the map that gives the bed under the particles; None = the bed of the mesh
    bed_map: Optional["BedMapUse"] = None
    # the fields summed from the harmonic constants of an atlas (never among stream_fields), and the
    # atlas that gives them; None = no module asks for one
    harmonic_fields: Tuple[StreamField, ...] = ()
    harmonics: Optional["HarmonicUse"] = None

    @property
    def property_modules(self) -> Dict[str, str]:
        """Property name -> the module that declares it."""
        return {p.name: m.name for m in self.modules for p in m.properties}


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


def _canonical_text(obj) -> str:
    """Canonical JSON text: mapping keys sorted, lists in their order (the expression of the
    run record's canonical JSON, ``kelp.resume``, which the engine does not import)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def _apply_for_run(name: str, cls: type, inst, config: Mapping[str, Any], facts: RunFacts):
    """The instance every later step of the resolution reads: ``inst`` itself when the class
    has no ``for_run``, else ``inst.for_run(RunShape(...))`` from the run facts.  A
    ``ValueError`` of ``for_run`` is refused with the section's prefix; a result that is not an
    instance of exactly ``type(inst)`` or whose canonical configuration differs from
    ``config`` (as canonical JSON, so ``1`` and ``1.0`` differ) is refused (``TypeError``)."""
    if getattr(cls, "for_run", None) is None:
        return inst
    shape = RunShape(vertical=facts.vertical, sigma_layer=facts.sigma_layer,
                     sigma_mean=facts.sigma_mean, uv_vertical=facts.uv_vertical)
    try:
        result = inst.for_run(shape)
    except ValueError as exc:
        raise ValueError(f"modules.{name}: {exc}") from exc
    if type(result) is not type(inst):
        raise TypeError(f"modules.{name}: for_run must return an instance of "
                        f"{type(inst).__name__}, got {_type_name(result)}")
    if _canonical_text(_canonical(name, result)) != _canonical_text(config):
        raise TypeError(f"modules.{name}: for_run must not change the configuration")
    return result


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
    not in 0-12 (every StatusReason)."""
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


def _check_initial_pairs(name: str, raw, writes: FrozenSet[str]) -> Tuple[Tuple[int, int], ...]:
    """The pairs of ``initial_pairs()`` of module ``name`` as the sorted tuple of unique int
    pairs: TypeError for the shape (as :func:`_pairs`); ValueError for a status other than
    ``ALIVE`` or ``SURFACED`` (naming the pair), a reason outside the reasons of this version,
    pairs without the resource ``status.initial`` and the resource without pairs."""
    valid = "valid: pairs of ALIVE or SURFACED with a reason"
    if not isinstance(raw, (tuple, list)):
        raise TypeError(f"modules.{name}: initial_pairs must return a tuple of (status, reason) "
                        f"pairs, got {_type_name(raw)}")
    pairs = set()
    for i, item in enumerate(raw):
        if not (isinstance(item, tuple) and len(item) == 2 and all(_is_code(v) for v in item)):
            raise TypeError(f"modules.{name}: initial_pairs[{i}] must be a (status, reason) pair "
                            f"of integers, got {item!r}")
        status, reason = int(item[0]), int(item[1])
        if status not in _INITIAL_STATUSES or reason not in _PROPOSABLE_REASONS:
            raise ValueError(f"modules.{name}: initial_pairs[{i}]: ({status_to_string(status)}, "
                             f"{failure_reason_to_string(reason)}) is not an initial state; "
                             f"{valid}")
        pairs.add((status, reason))
    if pairs and "status.initial" not in writes:
        raise ValueError(f"modules.{name}: initial_pairs need the resource status.initial in "
                         "resources().writes")
    if not pairs and "status.initial" in writes:
        raise ValueError(f"modules.{name}: status.initial needs initial_pairs(); {valid}")
    return tuple(sorted(pairs))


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
    """A fixed input of ``hook``, ``const.<identifier>`` or ``const_int.<identifier>`` (not a
    keyword) or, for init_particles only, ``seed_column_<k>`` with ``k >= 7`` (no leading
    zero).  A property of the run is checked before (:func:`_property_input_refusal`)."""
    if not isinstance(x, str):
        return False
    if x in HOOK_INPUTS[hook]:
        return True
    if x.startswith(("const.", "const_int.")):
        rest = x[x.index(".") + 1:]
        return rest.isidentifier() and not keyword.iskeyword(rest)
    if hook == "init_particles":
        match = _SEED_COLUMN.match(x)
        return match is not None and int(match.group(1)) >= _SEED_COLUMN_MIN
    return False


def _property_input_refusal(spec: PropertySpec, hook: Optional[str] = None,
                            own: bool = False) -> Optional[str]:
    """Why the property ``spec`` is not an input of a kernel of ``hook`` (None: it is one): its
    dtype is not one of :data:`_KERNEL_DTYPES` (an ``int64`` value is exact in the float64 the
    driver passes within ``2**53``, which the start of a run and every write check), its initial
    value is NaN (the driver owns NaN: a kernel computes finite values, and such a property is
    written under a write mask), or it is ``restart=False``.  A ``restart=False`` property not written to the output
    (``to_write=False``) is an input of its own module's (``own``) ``post_resolve`` kernel;
    any other reader of such a property, and a ``post_resolve`` reader of one that is written,
    is refused with :data:`RESTART_FREE_RULE`."""
    if spec.dtype not in _KERNEL_DTYPES:
        return (f"property {spec.name} ({spec.dtype}) is not a kernel input; valid dtypes: "
                f"{', '.join(_KERNEL_DTYPES)}")
    if math.isnan(float(spec.initial)):
        return (f"property {spec.name} has a NaN initial value, which no kernel reads; write it "
                "under a write mask (KernelSpec.write_when)")
    if not spec.restart:
        if hook == "post_resolve" and own and not spec.to_write:
            return None
        if hook == "post_resolve" or not spec.to_write:
            return f"reads property {spec.name} (restart=False): {RESTART_FREE_RULE}"
        return (f"property {spec.name} is restart=False; a restart=False property has no reader "
                "in this version")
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
    props, masks = _check_writes(where, name, writes, own, owners)
    return head, props, masks


def _check_writes(where: str, name: str, writes: Tuple[str, ...],
                  own: Mapping[str, PropertySpec], owners: Mapping[str, str]
                  ) -> Tuple[List[str], List[str]]:
    """The writes of a ``post_step`` or ``update_state`` kernel of module ``name``, each once: a
    property of the module (``own``: name -> spec) of a dtype of :data:`_KERNEL_DTYPES`, or
    ``mask.<name>``.  Returns the property outputs and the mask outputs, in order; refuses
    (ValueError) naming the output and the rule (``owners``: property name -> module)."""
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
    return props, masks


def _check_write_when(where: str, kernel: KernelSpec, props: List[str], masks: List[str]) -> None:
    """``kernel.write_when``: a tuple (or list) of ``(property, mask)`` pairs of str, on a
    ``post_step``, ``update_state`` or ``post_resolve`` kernel only (``()`` elsewhere); each entry a
    property output and a mask output
    of the kernel, each property in at most one entry, every mask output in at least one.
    Refuses (ValueError) naming the entry."""
    ww = kernel.write_when
    shaped = isinstance(ww, (tuple, list)) and all(
        isinstance(e, (tuple, list)) and len(e) == 2 and all(isinstance(v, str) for v in e)
        for e in ww)
    if kernel.hook not in _WRITE_HOOKS:
        if not shaped or len(ww) > 0:
            raise ValueError(f"{where}: write_when is driven for post_step, update_state and "
                             "post_resolve kernels only; valid: "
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


def _kernel_reads(req: FieldRequirement) -> bool:
    """Whether the kernels of the module read the field as ``field.<role>`` (the ice evaluators
    are read by the core)."""
    return req.evaluator is None or req.evaluator in _COLUMN_EVALUATORS


def _primary_source(req: FieldRequirement) -> Optional[str]:
    """The variable of a once-per-step scalar of the run's own output, whatever its evaluator;
    None for every other requirement."""
    return req.source_var if (req.stream, req.role) == _PASSIVE_PRIMARY[:2] else None


def _field_roles(reqs: List[FieldRequirement]) -> Dict[str, Dict[str, int]]:
    """kind -> {role: index into ``reqs``} of the requirements a kernel may read
    (:func:`_kernel_reads`); a vector gives both its roles."""
    out: Dict[str, Dict[str, int]] = {kind: {} for kind in FIELD_ROLES}
    for i, req in enumerate(reqs):
        if not _kernel_reads(req):
            continue
        for role in (req.var, req.north):
            if role is not None:
                out[req.role][role] = i
    return out


def _field_input(x) -> Optional[Tuple[str, str]]:
    """``("field", v)`` or ``("field_ok", v)`` for an input ``field.<v>`` / ``field_ok.<v>``."""
    if not isinstance(x, str):
        return None
    for prefix in (_FIELD_OK_PREFIX, _FIELD_PREFIX):
        if x.startswith(prefix) and len(x) > len(prefix):
            return prefix[:-1], x[len(prefix):]
    return None


def _check_statuses(where: str, kernel: KernelSpec) -> None:
    """``kernel.statuses``: a non-empty tuple of :data:`_STATUS_NAMES`, each once, on a kernel of
    :data:`_STATUS_HOOKS`; of :data:`_FIELD_LOCK_STATUSES` on a ``velocity_lock`` kernel of kind
    ``"field"``; the default ``("ALIVE",)`` elsewhere.  Refuses (ValueError)."""
    st = kernel.statuses
    if kernel.hook == "velocity_lock" and kernel.vel_lock_kind == "field":
        if not (isinstance(st, (tuple, list)) and len(st) > 0
                and all(entry in _FIELD_LOCK_STATUSES for entry in st)
                and len(set(st)) == len(st)):
            raise ValueError(f"{where}: statuses {st!r}; valid: a non-empty set of "
                             f"{', '.join(_FIELD_LOCK_STATUSES)} for vel_lock_kind field")
        return
    valid = ", ".join(_STATUS_NAMES)
    if kernel.hook not in _STATUS_HOOKS:
        if not (isinstance(st, (tuple, list)) and tuple(st) == _DEFAULT_STATUSES):
            raise ValueError(f"{where}: statuses are driven for update_state and field-kind "
                             "velocity_lock kernels only; valid: "
                             f"statuses={_DEFAULT_STATUSES!r} on {_article(kernel.hook)} "
                             f"{kernel.hook} kernel")
        return
    if not isinstance(st, (tuple, list)) or len(st) == 0:
        raise ValueError(f"{where}: statuses {st!r}; valid: a non-empty tuple of {valid}, each "
                         "once")
    seen = set()
    for entry in st:
        if entry not in _STATUS_NAMES:
            raise ValueError(f"{where}: statuses entry {entry!r}; valid: {valid}")
        if entry in seen:
            raise ValueError(f"{where}: statuses entry {entry!r} is given twice; valid: each "
                             "status once")
        seen.add(entry)


def _ice_input_refusal(x: str, ice_source: Optional[IceSource]) -> Optional[str]:
    """Why the ice input ``x`` (one of :data:`_MASKED_INPUTS`) is not an input of the run with
    the ice source ``ice_source`` (None: it is one)."""
    if ice_source is None:
        if x in _PURE_ICE_INPUTS or x in _PRIMARY_ICE_INPUTS:
            return (f"reads {x}, which needs a module with a masked_uv field requirement "
                    "(pure-ice mode)")
        if x not in _THICK_INPUTS:
            return f"reads {x}, which needs a module with a masked_uv field requirement"
    elif x in _PRIMARY_ICE_INPUTS and ice_source.kind != "primary":
        return (f"reads {x}, which needs the masked_uv field requirement on the primary stream "
                "(pure-ice mode)")
    if x in _THICK_INPUTS and (ice_source is None or ice_source.thick is None):
        return f"reads {x}, which needs a conc_at field requirement beside the run's masked_uv one"
    return None


def _check_lock_kernel(where: str, name: str, kernel: KernelSpec, writes: FrozenSet[str],
                       ice_source: Optional[IceSource]) -> None:
    """A ``velocity_lock`` kernel of module ``name``: its kind (:data:`_LOCK_KINDS`), its outputs
    (:data:`LOCK_OUTPUTS` of kind ``"state"``, ``(alpha)`` of kind ``"field"``), ``alpha`` exactly
    with ``velocity.lock`` and ``kh_scale`` exactly with ``diffusion.kh_scale`` in the module's
    writes, the run's ice velocity, and for ``lock_thick`` its validity and the run's ice
    thickness.  Refuses (ValueError) naming the kernel, the output and the resource."""
    kind = kernel.vel_lock_kind
    if not (isinstance(kind, str) and kind in _LOCK_KINDS):
        raise ValueError(f"{where}: vel_lock_kind: {kind!r}; valid: {', '.join(_LOCK_KINDS)}")
    outputs = tuple(kernel.outputs)
    if kind == "field":
        if "kh_scale" in outputs:
            raise ValueError(f"{where}: a velocity lock of kind field has no kh_scale output in "
                             "this version of KELP; a kh_scale that changes with position needs a "
                             "drift term (Kh times its gradient) that KELP does not have; valid: "
                             "no kh_scale output (horizontal diffusion unchanged), or "
                             "vel_lock_kind state")
        if outputs != ("alpha",):
            raise ValueError(f"{where}: a velocity_lock kernel of kind field has the output "
                             f"(alpha), got {outputs!r}")
        if "diffusion.kh_scale" in writes:
            raise ValueError(f"{where}: the module writes diffusion.kh_scale, which a velocity "
                             "lock of kind field does not give; valid: no diffusion.kh_scale in "
                             "resources().writes, or vel_lock_kind state")
    if outputs not in LOCK_OUTPUTS:
        raise ValueError(f"{where}: a velocity_lock kernel of kind state has the outputs (alpha) "
                         f"or (alpha, kh_scale), got {outputs!r}")
    for output, resource in (("alpha", "velocity.lock"), ("kh_scale", "diffusion.kh_scale")):
        if output in outputs and resource not in writes:
            raise ValueError(f"{where}: output {output} needs the resource {resource} in "
                             "resources().writes")
    if "diffusion.kh_scale" in writes and "kh_scale" not in outputs:
        raise ValueError(f"{where}: the module writes diffusion.kh_scale, so its velocity_lock "
                         "kernel has the output kh_scale; valid: the outputs (alpha, kh_scale), "
                         "or no diffusion.kh_scale in resources().writes")
    if ice_source is None:
        raise ValueError(f"modules.{name}: velocity_lock needs the ice velocity: a masked_uv "
                         "field requirement")
    if "lock_thick" in kernel.inputs and "lock_thick_ok" not in kernel.inputs:
        raise ValueError(f"{where}: reads lock_thick without lock_thick_ok; valid: both (the "
                         "kernel decides what a missing thickness means)")
    if "lock_thick_ok" in kernel.inputs and ice_source.thick is None:
        raise ValueError(f"{where}: lock_thick needs a conc_at field requirement (the ice "
                         "thickness or volume) beside masked_uv")


def _check_init_outputs(where: str, name: str, outputs: Tuple[str, ...], own: List[str],
                        writes: FrozenSet[str]) -> Tuple[str, ...]:
    """The outputs of an ``init_particles`` kernel of module ``name``: exactly one float64 or
    int64 property of the module (``own``), or, in a module that writes ``status.initial``,
    ``(status, reason)`` or ``(status, reason, <property>)`` (that exactly one kernel of the
    module does so is checked over its kernels, in :func:`_check_kernels`).  Returns the property
    outputs; refuses (ValueError) naming the kernel and the rule."""
    initial = "status.initial" in writes
    if any(o in _INITIAL_OUTPUTS for o in outputs) and not initial:
        raise ValueError(f"{where}: the outputs status and reason need the resource "
                         "status.initial in resources().writes")
    if initial and tuple(outputs[:2]) == _INITIAL_OUTPUTS:
        props = tuple(outputs[2:])
        if len(props) > 1 or (props and props[0] not in own):
            raise ValueError(f"{where}: an init_particles kernel of a module that writes "
                             "status.initial has the outputs (status, reason) or (status, "
                             f"reason, <float64 or int64 property of the module {name}>), got "
                             f"{tuple(outputs)!r}; valid: {_listed(own)}")
        return props
    if len(outputs) != 1:
        raise ValueError(f"{where}: an init_particles kernel has exactly one output, "
                         f"got {len(outputs)}; valid: one float64 or int64 property of "
                         f"the module {name}")
    if outputs[0] not in own:
        raise ValueError(f"{where}: output {outputs[0]!r} is not a float64 or int64 property "
                         f"of the module {name}; valid: {_listed(own)}")
    return tuple(outputs)


def _check_restart_free(name: str, specs, prop_writers) -> None:
    """The writers of the ``restart=False`` properties of module ``name`` (``prop_writers``:
    property -> ``[(hook, function, masked)]``): a property written to the output has one
    writer, the module's ``update_state`` kernel (the message of that pattern where no
    ``post_resolve`` kernel is involved); one not written is written without a mask by exactly
    the module's ``post_step`` and ``post_resolve`` kernels.  Refuses (ValueError)."""
    for spec in specs:
        if spec.restart:
            continue
        writers = prop_writers.get(spec.name, [])
        hooks = sorted(h for h, _f, _m in writers)
        if spec.to_write:
            if hooks == ["update_state"]:
                continue
            if "post_resolve" not in hooks:
                if not writers:
                    by = "no kernel"
                elif len(writers) == 1:
                    by = f"the {writers[0][0]} kernel {writers[0][1]}"
                else:
                    by = f"{len(writers)} kernels ({', '.join(f for _h, f, _m in writers)})"
                raise ValueError(f"modules.{name}: property {spec.name!r} (restart=False) is "
                                 f"written by {by}; valid: exactly one writer, an update_state "
                                 "kernel of the module")
        elif hooks == ["post_resolve", "post_step"] and not any(m for _h, _f, m in writers):
            continue
        raise ValueError(f"modules.{name}: property {spec.name!r} (restart=False): "
                         f"{RESTART_FREE_RULE}")


def _check_int64_writers(name: str, own_specs: Mapping[str, PropertySpec],
                         prop_writers: Mapping[str, List[Tuple[str, str, bool]]]) -> None:
    """One kernel per ``int64`` property and hook: the driver keeps one refused value per
    particle and property, so it could not tell which of two kernels returned it."""
    for prop, writers in prop_writers.items():
        if own_specs[prop].dtype != "int64":
            continue
        first: Dict[str, str] = {}
        for hook, fn, _masked in writers:
            if hook in first:
                raise ValueError(f"modules.{name}: two {hook} kernels write the int64 property "
                                 f"{prop} ({first[hook]}, {fn}); valid: one kernel per int64 "
                                 "property and hook")
            first[hook] = fn


def _check_kernels(names, parts, properties: Tuple[PropertySpec, ...],
                   ice_source: Optional[IceSource] = None,
                   facts: Optional[RunFacts] = None) -> None:
    """The inputs and outputs of the kernels of the driven hooks (the hooks of HOOK_INPUTS), per
    module in name order, per kernel in declaration order, against the properties of the whole
    run, the module's stream fields, the run's ice source and the run facts; then per module
    the hook counts, the one initial-state kernel of a module that writes ``status.initial``, the
    writers of ``velocity.add``, ``velocity.lock``,
    ``diffusion.kh_scale`` and ``status.initial``, the writers of its ``restart=False``
    properties and the readers of its field requirements.  Refuses (ValueError) naming the
    module, the kernel and the rule; a layer input in a run without 3-D z-levels is refused by
    the capability matrix instead where that refuses the run too."""
    by_name = {p.name: p for p in properties}
    owners = {s.name: n for n in names for s in parts[n]["specs"]}
    init_writers: Dict[str, Tuple[str, str]] = {}
    vertical = facts.vertical if facts is not None else "2d"
    two_d = facts is not None and facts.vertical == "2d"
    for name in names:
        own = sorted(s.name for s in parts[name]["specs"] if s.dtype in _INIT_DTYPES)
        own_specs = {s.name: s for s in parts[name]["specs"]}
        writes = parts[name]["writes"]
        reqs = list(parts[name].get("requirements", ()))
        roles = _field_roles(reqs)
        readable = sorted(set(roles["passive_step"]) | set(roles["active_stage"]))
        read: set = set()
        prop_writers: Dict[str, List[Tuple[str, str, bool]]] = {}
        n_initial = 0       # the init_particles kernels that give the initial state
        for hook in _ONE_PER_MODULE:
            mine = [k for k in parts[name]["kernels"] if k.hook == hook]
            if len(mine) > 1:
                raise ValueError(f"modules.{name}: two {hook} kernels ({_function_name(mine[0])}, "
                                 f"{_function_name(mine[1])}); valid: at most one per module")
        for kernel in parts[name]["kernels"]:
            hook = kernel.hook
            if hook not in HOOK_INPUTS:
                continue
            fn = _function_name(kernel)
            where = f"modules.{name}: kernel {fn}"
            _check_statuses(where, kernel)
            if hook != "velocity_lock" and kernel.vel_lock_kind is not None:
                raise ValueError(f"{where}: vel_lock_kind is only for velocity_lock kernels")
            geo = kernel.needs_geo_pos
            if not isinstance(geo, (bool, np.bool_)):
                raise ValueError(f"{where}: needs_geo_pos {geo!r}; valid: True or False")
            geo = bool(geo)
            if geo and hook not in _GEO_HOOKS:
                raise ValueError(f"{where}: needs_geo_pos is driven for vertical_velocity, "
                                 "post_step, update_state, velocity_add and post_resolve "
                                 "kernels only in this version of KELP")
            for x in kernel.inputs:
                if isinstance(x, str) and x in by_name:
                    why = _property_input_refusal(by_name[x], hook, owners.get(x) == name)
                    if why is not None:
                        raise ValueError(f"{where}: {why}")
                    continue
                field = _field_input(x) if hook in _FIELD_HOOKS else None
                if field is not None:
                    v = field[1]
                    if hook == "velocity_add" and v in roles["active_stage"]:
                        read.add(roles["active_stage"][v])
                    elif v in roles["passive_step"]:
                        read.add(roles["passive_step"][v])
                    elif v in roles["active_stage"]:
                        raise ValueError(f"{where}: reads {x}, an active_stage field; "
                                         f"{_article(hook)} {hook} kernel reads passive_step "
                                         "fields only")
                    else:
                        valid = ", ".join(f"{p}{r}" for r in readable
                                          for p in (_FIELD_PREFIX, _FIELD_OK_PREFIX))
                        raise ValueError(f"{where}: reads {x}, which is no field of the module "
                                         f"{name}; valid: {valid or 'none'}")
                    continue
                if not _is_hook_input(x, hook):
                    seed = (f", seed_column_<k> with k >= {_SEED_COLUMN_MIN}"
                            if hook == "init_particles" else "")
                    raise ValueError(f"{where}: input {x!r} is not an input of the hook {hook}; "
                                     f"valid: {', '.join(HOOK_INPUTS[hook])}, a property of the "
                                     f"run, const.<name>{seed}")
                if (hook == "velocity_lock" and kernel.vel_lock_kind == "state"
                        and x in _FIELD_LOCK_INPUTS):
                    valid = ", ".join(i for i in HOOK_INPUTS[hook] if i not in _FIELD_LOCK_INPUTS)
                    raise ValueError(f"{where}: input {x} is read only by a velocity lock of kind "
                                     f"field; valid: {valid}, the module's properties and "
                                     "constants")
                if hook in _ICE_HOOKS and x in _MASKED_INPUTS:
                    why = _ice_input_refusal(x, ice_source)
                    if why is not None:
                        raise ValueError(f"{where}: {why}")
                if hook == "update_state" and x in _LAYER_INPUTS and vertical == "2d":
                    if facts is not None:
                        # a run the capability matrix refuses is told so first
                        capabilities.check_capabilities(facts, names, capability_names={
                            n: parts[n].get("capability_name", n) for n in names})
                    raise ValueError(f"{where}: reads {x}; layer, layer_dz and on_bed need a 3-D run")
                wrong = {"bed_layer_dz": two_d or facts is None or facts.mesh != "side",
                         "bed_layer_share": vertical != "sigma"}
                if facts is not None and wrong.get(x):
                    capabilities.check_capabilities(facts, names, capability_names={
                        n: parts[n].get("capability_name", n) for n in names})
                    raise ValueError(f"{where}: reads {x}, which needs a 3-D run "
                                     + ("with velocities on the cell sides" if x == "bed_layer_dz"
                                        else "on sigma layers"))
            for x in kernel.inputs:
                field = _field_input(x) if hook in _FIELD_HOOKS else None
                if field is not None and field[0] == "field":
                    ok = f"{_FIELD_OK_PREFIX}{field[1]}"
                    if ok not in kernel.inputs:
                        raise ValueError(f"{where}: reads {x} without {ok}; valid: both (the "
                                         "kernel decides what a missing sample means)")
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
                masked = {p for p, _m in kernel.write_when}
                for prop in props:
                    prop_writers.setdefault(prop, []).append((hook, fn, prop in masked))
                if "status.proposal" not in parts[name]["writes"]:
                    raise ValueError(f"{where}: a post_step kernel needs the resource "
                                     "status.proposal in resources().writes")
                # SURFACED and (SETTLED, GROUNDED) need the depth output in 3-D only (a 2-D run
                # has no column: the particle stays at z 0); any other SETTLED always
                bound = sorted({s for s, r in parts[name]["optional"].get("proposals", ())
                                if s in _BOUND_STATUSES
                                and not (two_d and (s == int(ParticleStatus.SURFACED)
                                                    or r == int(StatusReason.GROUNDED)))})
                if bound and head != 3:
                    names_ = " and ".join(status_to_string(s) for s in bound)
                    raise ValueError(f"{where}: a post_step kernel of a module that proposes "
                                     f"{names_} has the outputs (status, reason, z), got "
                                     f"{outputs!r}; valid: the depth output z, z_top for "
                                     "surfaced and grounded, z_bot for other settled")
                continue
            if hook in ("update_state", "post_resolve"):
                head = [o for o in outputs if o in POST_STEP_OUTPUTS[0]]
                if hook == "post_resolve" and head:
                    raise ValueError(f"{where}: a post_resolve kernel writes properties of its "
                                     f"module and write masks only, got {outputs!r}; valid: no "
                                     "status, reason or z")
                props, masks = _check_writes(where, name, outputs, own_specs, owners)
                _check_write_when(where, kernel, props, masks)
                masked = {p for p, _m in kernel.write_when}
                for prop in props:
                    prop_writers.setdefault(prop, []).append((hook, fn, prop in masked))
                continue
            _check_write_when(where, kernel, [], [])
            if hook == "velocity_lock":
                _check_lock_kernel(where, name, kernel, writes, ice_source)
                continue
            if hook == "velocity_add":
                if outputs not in VELOCITY_ADD_OUTPUTS:
                    raise ValueError(f"{where}: a velocity_add kernel has the outputs (du, dv) or "
                                     f"(du, dv, fail), got {outputs!r}")
                if "velocity.add" not in parts[name]["writes"]:
                    raise ValueError(f"{where}: a velocity_add kernel needs the resource "
                                     "velocity.add in resources().writes")
            elif hook == "init_particles":
                init_props = _check_init_outputs(where, name, outputs, own, writes)
                if len(init_props) != len(outputs):
                    n_initial += 1
                for out in init_props:
                    if out in init_writers:
                        other_module, other_fn = init_writers[out]
                        raise ValueError(f"{where}: output {out!r} is also written by the "
                                         f"init_particles kernel {other_fn} of the module "
                                         f"{other_module}; valid: one init_particles kernel per "
                                         "property")
                    init_writers[out] = (name, fn)
                    prop_writers.setdefault(out, []).append((hook, fn, False))
            else:  # vertical_velocity
                if len(outputs) != 1:
                    raise ValueError(f"{where}: a vertical_velocity kernel has exactly one output, "
                                     f"got {len(outputs)}; valid: one output, the term in m/s "
                                     "(any name)")
                if "velocity.vertical" not in parts[name]["writes"]:
                    raise ValueError(f"{where}: a vertical_velocity kernel needs the resource "
                                     "velocity.vertical in resources().writes")
        if ("velocity.add" in parts[name]["writes"]
                and not any(k.hook == "velocity_add" for k in parts[name]["kernels"])):
            raise ValueError(f"modules.{name}: writes velocity.add but has no velocity_add kernel; "
                             "valid: a velocity_add kernel, or no velocity.add in "
                             "resources().writes")
        if "status.initial" in writes and n_initial != 1:
            raise ValueError(f"modules.{name}: a module that writes status.initial has exactly "
                             "one init_particles kernel with the outputs (status, reason[, "
                             f"property]); found {n_initial}")
        _check_int64_writers(name, own_specs, prop_writers)
        _check_restart_free(name, parts[name]["specs"], prop_writers)
        for i, req in enumerate(reqs):
            if _kernel_reads(req) and i not in read:
                raise ValueError(f"modules.{name}: field requirement {req!r} is read by no kernel "
                                 "of the module; valid: a kernel input field.<role> or "
                                 "field_ok.<role> (of a velocity_add kernel for an active_stage "
                                 "field)")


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


def _stream_table(facts: RunFacts) -> Dict[str, Tuple[str, Tuple[str, ...]]]:
    """name -> (reader, role names) of the run's auxiliary streams."""
    return {name: (reader, tuple(roles)) for name, reader, roles in facts.aux_streams}


def _expand_stream_fields(module: str, module_id: int,
                          req: FieldRequirement) -> Tuple[StreamField, ...]:
    """The stream fields of one requirement on an auxiliary stream: one entry (a scalar, or a
    vector with ``north``) without an evaluator; for ``masked_uv`` the vector ``(u, v)`` of the
    stream and the scalar ``var`` (the concentration), both at the requirement's level (the
    ice velocity and its mask are read together); for ``conc_at`` the scalar ``var``."""
    def entry(role, north, level, units):
        return StreamField(module, module_id, req.stream, role, north, level, units, req.role,
                           req.max_interval_s, req.warn_interval_s, req.evaluator,
                           req.cadence_key)
    if req.evaluator == "masked_uv":
        return (entry("u", "v", req.level, None), entry(req.var, None, req.level, req.units))
    return (entry(req.var, req.north, req.level, req.units),)


def _is_volume_params(params) -> bool:
    """``params`` is exactly ``{"volume": 0.0}`` or ``{"volume": 1.0}``."""
    return params is not None and set(params) == {"volume"} and params["volume"] in (0.0, 1.0)


def _check_primary_thick(name: str, req: FieldRequirement, found) -> Tuple[str, bool]:
    """A ``conc_at`` requirement on the primary stream (``role "passive_step"``, none of the
    stream fields set), once per module: ``(var, is_volume)``; its params exactly ``{"volume":
    0 or 1}`` (else ValueError with :data:`_VOLUME_REFUSAL`); a second one, or another shape,
    "arrives in a later version"."""
    shaped = (found is None
              and (req.stream, req.role, req.evaluator) == _THICK_PRIMARY
              and (req.north, req.level, req.units, req.max_interval_s, req.warn_interval_s,
                   req.source_var, req.depth_from, req.offset_const,
                   req.cadence_key) == (None,) * 9)
    if not shaped:
        raise ValueError(f"modules.{name}: field requirement {req!r} arrives in a later "
                         "version of KELP")
    if not _is_volume_params(req.params):
        raise ValueError(f"modules.{name}: field requirement {req!r}: {_VOLUME_REFUSAL}")
    return req.var, req.params["volume"] == 1.0


def _check_primary(name: str, req: FieldRequirement, found) -> Tuple[str, float]:
    """The one accepted ``masked_uv`` requirement on the primary stream (``role
    "active_stage"``, ``params`` exactly ``{"floor": f}`` with ``0 < f < 1``, none of the stream
    fields set), once per module; ``(var, floor)``, else ValueError "arrives in a later version"."""
    params = req.params
    accepted = (found is None
                and (req.stream, req.role, req.evaluator) == _MASKED_PRIMARY
                and params is not None and set(params) == {"floor"}
                and 0.0 < params["floor"] < 1.0
                and (req.north, req.level, req.units, req.max_interval_s,
                     req.warn_interval_s, req.source_var, req.depth_from, req.offset_const,
                     req.cadence_key) == (None,) * 9)
    if not accepted:
        raise ValueError(f"modules.{name}: field requirement {req!r} arrives in a later "
                         "version of KELP")
    return req.var, float(params["floor"])


def _check_primary_passive(name: str, module_id: int, req: FieldRequirement) -> PrimaryField:
    """A ``passive_step`` requirement on the primary stream without an evaluator: a scalar of
    the run's own output, ``source_var`` its variable, ``units`` None or a units class
    (``engine.units.UNIT_CLASSES``), ``max_interval_s`` and ``warn_interval_s`` the limits of
    its record interval (``ResolvedModules.primary_cadence``), ``depth_from`` the property with
    the depth of the sample, no other field set.
    Refuses (ValueError) another shape ("arrives in a later version"), a missing
    ``source_var`` and an unknown units class."""
    head = f"modules.{name}: field requirement {req!r}"
    if (req.params, req.north, req.level, req.offset_const) != (None,) * 4:
        raise ValueError(f"{head} arrives in a later version of KELP")
    if req.source_var is None:
        raise ValueError(f"{head} reads the run's own output and needs source_var (the variable's "
                         "name in the run's dataset)")
    _check_units_class(head, req.units)
    return PrimaryField(module=name, module_id=int(module_id), role=req.var,
                        source_var=req.source_var, units=req.units, depth_from=req.depth_from)


def _check_units_class(head: str, units: Optional[str]) -> None:
    """``units`` is None or a units class (``engine.units.UNIT_CLASSES``), else ValueError."""
    if units is None:
        return
    from .units import UNIT_CLASSES
    if units not in UNIT_CLASSES:
        raise ValueError(f"{head}: the units class {units!r} is not known; valid: "
                         f"{', '.join(UNIT_CLASSES)}")


def _check_column(name: str, module_id: int, req: FieldRequirement) -> ColumnField:
    """A requirement with an evaluator of :data:`_COLUMN_EVALUATORS` on the primary stream.
    Accepted: ``column_anomaly`` (``active_stage``) and ``column_mean`` (``passive_step``) of the
    run's velocity (``north``, no ``source_var``) with ``depth_from``; ``column_at``
    (``passive_step``) of the velocity with it, ``column_top`` and
    ``column_bottom`` without it; ``column_mean`` of a
    scalar (``source_var``, no ``north``) with ``depth_from``, ``params`` None or exactly
    ``{c1, c2}``, and optionally ``offset_const`` and ``units``.  Refuses (ValueError) another shape ("arrives in a later
    version") and an unknown units class."""
    head = f"modules.{name}: field requirement {req!r}"
    scalar = req.source_var is not None and req.north is None
    velocity = (req.source_var is None and req.north is not None
                and (req.params, req.offset_const, req.units) == (None,) * 3)
    deep = req.depth_from is not None
    if req.evaluator == "column_anomaly":
        shaped = req.role == "active_stage" and velocity and deep
    elif req.evaluator in ("column_at", "column_bottom", "column_top"):
        shaped = (req.role == "passive_step" and velocity
                  and deep == (req.evaluator == "column_at"))
    else:
        shaped = (req.role == "passive_step" and deep and (velocity or scalar)
                  and (req.params is None or set(req.params) == {"c1", "c2"}))
    if not shaped or req.level is not None:
        raise ValueError(f"{head} arrives in a later version of KELP")
    _check_units_class(head, req.units)
    return ColumnField(
        module=name, module_id=int(module_id), kind=req.role, evaluator=req.evaluator,
        role=req.var, north=req.north, source_var=req.source_var, depth_from=req.depth_from,
        params=None if req.params is None else (req.params["c1"], req.params["c2"]),
        offset_const=req.offset_const, units=req.units)


def _check_depth_property(name: str, requirements: Sequence[FieldRequirement],
                          specs: Sequence[PropertySpec]) -> None:
    """Every ``depth_from`` names a float64 record property of the module that a restart keeps
    (it is read at the start of a step); refuses (ValueError) the first that does not."""
    valid = [s.name for s in specs
             if s.dtype == "float64" and s.scope == "record" and s.restart]
    for req in requirements:
        if req.depth_from is not None and req.depth_from not in valid:
            raise ValueError(f"modules.{name}: field requirement {req!r}: depth_from "
                             f"{req.depth_from!r} is no float64 property of the module with scope "
                             f"record and restart=True; valid: {_listed(valid)}")


def _check_column_facts(primary_fields: Sequence[PrimaryField],
                        column_fields: Sequence[ColumnField], facts: RunFacts) -> None:
    """The run facts the averages over a depth and the samples at a property's depth need;
    refuses (ValueError) the first that does not hold: a 3-D run (not for ``column_top``), a
    mesh whose reader declares ``velocity_terms`` (HEALPix: the dual one), for a velocity
    ``numerics.uv_interp`` barycentric or leastsq,
    for the mean of a scalar ``numerics.sample_interp`` barycentric or nearest.  With velocities
    on the cell sides only the first: there every field is taken from the containing cell."""
    at_depth = [f for f in primary_fields if f.depth_from is not None]
    if facts.vertical == "2d":
        for f in column_fields:
            if f.evaluator != "column_top":
                does = {"column_at": "reads the layer at a depth",
                        "column_bottom": "reads the lowest layer",
                        }.get(f.evaluator, "averages over layers")
                raise ValueError(f"modules.{f.module}: {f.evaluator} {does} and "
                                 "needs a 3-D run; valid: mode.Fdrift3D: true")
        for f in at_depth:
            raise ValueError(f"modules.{f.module}: a sample of '{f.source_var}' at the depth "
                             f"{f.depth_from} needs a 3-D run; valid: mode.Fdrift3D: true")
    if facts.mesh == "side":
        return
    from ..readers._declare import velocity_term_types
    types = velocity_term_types()
    for f in (*column_fields, *at_depth):
        if (facts.mesh not in types
                or (facts.mesh == "healpix" and facts.healpix_geometry != "dual")):
            shown = facts.mesh + (f" {facts.healpix_geometry}" if facts.mesh == "healpix" else "")
            raise ValueError(f"modules.{f.module}: averages over a depth and samples at a property's "
                             f"depth do not run on this mesh in this version (mesh {shown}); valid: "
                             f"mesh.type {', '.join(types)} (healpix with mesh.healpix_geometry: dual), "
                             "or one with velocities on the cell sides")
    for f in column_fields:
        if f.source_var is None and facts.uv_interp not in ("barycentric", "leastsq"):
            what = {"column_top": "the current of the top layer",
                    "column_at": "the current at a depth",
                    "column_bottom": "the current of the lowest layer",
                    }.get(f.evaluator, "the mean of the current over a depth")
            raise ValueError(f"modules.{f.module}: {what} is taken with numerics.uv_interp "
                             f"barycentric or leastsq (got {facts.uv_interp})")
    for f in column_fields:
        if f.source_var is not None and facts.sample_interp not in ("barycentric", "nearest"):
            raise ValueError(f"modules.{f.module}: the mean of '{f.source_var}' over a depth is "
                             "taken with numerics.sample_interp barycentric or nearest (got "
                             f"{facts.sample_interp})")


def _check_primary_passive_facts(fields: Sequence, facts: RunFacts) -> None:
    """The run facts a once-per-step sample of the run's own output needs (``fields``: the
    :class:`PrimaryField` entries, then the ``passive_step`` :class:`ColumnField` entries);
    refuses (ValueError) the first that does not hold, naming the module and the variable."""
    if not fields:
        return
    var = fields[0].source_var
    head = (f"modules.{fields[0].module}: a once-per-step sample of "
            + ("the velocity" if var is None else f"'{var}'") + " from the run's own output is not")
    if facts.pchip:
        raise ValueError(f"{head} defined with temporal_reconstruction: pchip in this version; "
                         "valid: linear")
    if facts.mesh == "healpix" and facts.healpix_geometry == "pixel":
        raise ValueError(f"{head} available on the HEALPix pixel geometry in this version; valid: "
                         "mesh.healpix_geometry: dual, or the module's settings that read no field")


def _check_stream_requirement(name: str, req: FieldRequirement,
                              streams: Mapping[str, Tuple[str, Tuple[str, ...]]]) -> None:
    """A requirement on an auxiliary stream: a role of FIELD_ROLES, a configured stream, the
    evaluator forms (masked_uv / conc_at on a stream of the run's mesh), the roles it reads
    among the stream's variables.  Refuses (ValueError) naming the module, the stream, the
    role; what a configuration can cause (no such stream, a role the stream does not have, the
    ice velocity off the run's mesh) is said in words, without the requirement's repr."""
    head = f"modules.{name}: field requirement {req!r}"
    if req.role not in FIELD_ROLES:
        raise ValueError(f"{head}: role {req.role!r}; valid: {', '.join(FIELD_ROLES)}")
    if req.evaluator == "masked_uv":
        needed = ("u", "v", req.var)
    elif req.evaluator is None and req.north is not None:
        needed = (req.var, req.north)
    else:
        needed = (req.var,)
    named = f"{'role' if len(needed) == 1 else 'roles'} {', '.join(map(repr, needed))}"
    if req.stream not in streams:
        raise ValueError(f"modules.{name}: the configuration has no data.aux_streams."
                         f"{req.stream}, from which the module reads the {named}; valid: add "
                         f"that stream entry (configured: {_listed(streams)})")
    reader, roles = streams[req.stream]
    if req.evaluator is None:
        if req.params is not None:
            raise ValueError(f"{head}: params are read by an evaluator; valid: params=None "
                             "without one")
        from ..readers._declare import node_stream_types
        # any other reads the sea ice on the cells and sides of its mesh (readers._sides.SideStreams)
        if reader not in ("cf_latlon", *node_stream_types()):
            raise ValueError(f"modules.{name}: data.aux_streams.{req.stream} has the reader "
                             f"{reader}, whose streams carry the sea ice of the run's own mesh "
                             f"alone, and the module reads the {named} as a plain field; valid: "
                             "an aux stream with reader cf_latlon or healpix")
    else:
        if req.evaluator not in _STREAM_EVALUATORS:
            raise ValueError(f"{head}: evaluator {req.evaluator!r} on stream {req.stream!r} "
                             "arrives in a later version of KELP")
        if reader == "cf_latlon":
            raise ValueError(f"modules.{name}: the ice velocity ({named}) of data.aux_streams."
                             f"{req.stream} must be on the run's own mesh, and the stream has the "
                             f"reader {reader}; valid: an aux stream with the reader of the "
                             "run's mesh")
        params = req.params
        if req.evaluator == "masked_uv":
            shaped = (req.role == "active_stage" and params is not None
                      and set(params) == {"floor"} and 0.0 < params["floor"] < 1.0
                      and req.north is None)
        else:
            shaped = req.role == "passive_step" and req.north is None
        if not shaped:
            raise ValueError(f"{head} arrives in a later version of KELP")
        if req.evaluator == "conc_at" and not _is_volume_params(params):
            raise ValueError(f"{head}: {_VOLUME_REFUSAL}")
    for role in needed:
        if role not in roles:
            raise ValueError(f"modules.{name}: data.aux_streams.{req.stream} has no variable "
                             f"for the role {role!r}, which the module reads; valid: add "
                             f"{role!r} under data.aux_streams.{req.stream}.variables (it has "
                             f"{_listed(roles)})")


def _check_fields(name: str, fields, module_id: int = 0,
                  facts: Optional[RunFacts] = None):
    """The field requirements of module ``name``: at most one masked primary field
    (``stream="primary"``, ``role="active_stage"``, ``evaluator="masked_uv"``, ``params``
    exactly ``{"floor": f}`` with ``0 < f < 1``) and, beside it, at most one ``conc_at`` on the
    primary stream (``role="passive_step"``, ``params`` exactly ``{"volume": 0 or 1}``),
    scalars of the run's own output (``stream="primary"``, ``role="passive_step"``, no
    evaluator, ``source_var`` set: :func:`_check_primary_passive`), averages of the run's own
    output over a depth (:func:`_check_column`), fields of an atlas (``stream`` :data:`HARMONIC`) and
    requirements on the run's auxiliary streams (:func:`_check_stream_requirement`).  Returns
    ``(masked, requirements, stream_fields, thick, primary_fields, column_fields, harmonic_fields)``:
    ``(var, floor)`` of the masked primary field or None, the stream, primary scalar and column
    requirements in order, the expanded :class:`StreamField` entries of the stream ones,
    ``(var, is_volume)`` of the primary
    ``conc_at`` or None (the ``masked_uv`` beside it is checked across the run by
    :func:`_ice_source`), the :class:`PrimaryField` and :class:`ColumnField` entries, and the
    :class:`StreamField` entries of the atlas.
    Refuses (TypeError) an item that is not a FieldRequirement; (ValueError) any other
    requirement on the primary stream, a second masked one or a second ``conc_at``:
    "modules.<name>: field requirement <repr> arrives in a later version of KELP"; a stream
    requirement the run cannot read."""
    streams = _stream_table(facts) if facts is not None else {}
    found: Optional[Tuple[str, float]] = None
    thick: Optional[Tuple[str, bool]] = None
    requirements: List[FieldRequirement] = []
    stream_fields: List[StreamField] = []
    primary_fields: List[PrimaryField] = []
    column_fields: List[ColumnField] = []
    harmonic_fields: List[StreamField] = []
    for req in fields:
        if not isinstance(req, FieldRequirement):
            raise TypeError(f"modules.{name}: required_fields must give FieldRequirement items, "
                            f"got {_type_name(req)}")
        if req.stream == _MASKED_PRIMARY[0]:
            if req.evaluator == _THICK_PRIMARY[2]:
                thick = _check_primary_thick(name, req, thick)
                continue
            if (req.stream, req.role, req.evaluator) == _PASSIVE_PRIMARY:
                primary_fields.append(_check_primary_passive(name, module_id, req))
                requirements.append(req)
                continue
            if req.evaluator in _COLUMN_EVALUATORS:
                column_fields.append(_check_column(name, module_id, req))
                requirements.append(req)
                continue
            found = _check_primary(name, req, found)
            continue
        if req.stream == HARMONIC:
            requirements.append(req)
            harmonic_fields.extend(_expand_stream_fields(name, module_id, req))
            continue
        _check_stream_requirement(name, req, streams)
        requirements.append(req)
        stream_fields.extend(_expand_stream_fields(name, module_id, req))
    return (found, requirements, stream_fields, thick, primary_fields, column_fields,
            harmonic_fields)


def _primary_cadence(name: str, requirements: Sequence[FieldRequirement]) -> List[Tuple]:
    """``[(entry of ResolvedModules.primary_cadence, cadence_key)]`` of the module's
    requirements on the primary stream with a limit on the record interval; requirements of the
    velocity with the same limits and key share one entry (u and v have one time axis)."""
    out: List[Tuple] = []
    for r in requirements:
        if r.stream != "primary" or (r.max_interval_s, r.warn_interval_s) == (None, None):
            continue
        limits = (r.source_var, r.max_interval_s, r.warn_interval_s)
        if r.source_var is None and any(e[2:] == limits and k == r.cadence_key for e, k in out):
            continue
        out.append(((name, r.var) + limits, r.cadence_key))
    return out


def _ice_source(names, parts) -> Optional[IceSource]:
    """The run's :class:`IceSource` from the checked requirements of every module (``parts``),
    or None without a ``masked_uv`` requirement.  Refuses (ValueError) a second ``masked_uv``
    requirement in the run, a stream ``conc_at`` without a ``masked_uv`` on its stream, and a
    second ``conc_at`` ("arrives in a later version")."""
    masked: List[Tuple[str, str, str, float]] = []       # (module, stream, conc, floor)
    thick: List[Tuple[str, str, FieldRequirement]] = []  # (module, stream, requirement)
    for n in names:
        if parts[n]["masked"] is not None:
            var, floor = parts[n]["masked"]
            masked.append((n, "primary", var, floor))
        if parts[n].get("thick") is not None:
            var, volume = parts[n]["thick"]
            thick.append((n, "primary", FieldRequirement(
                "primary", var, "passive_step", evaluator="conc_at",
                params={"volume": 1.0 if volume else 0.0})))
        for req in parts[n]["requirements"]:
            if req.evaluator == "masked_uv":
                masked.append((n, req.stream, req.var, float(req.params["floor"])))
            elif req.evaluator == "conc_at":
                thick.append((n, req.stream, req))
    if len(masked) > 1:
        (m1, s1, _c1, _f1), (m2, s2, _c2, _f2) = masked[:2]
        raise ValueError(f"modules: one masked_uv field requirement per run: {m1} (stream {s1}) "
                         f"and {m2} (stream {s2}) both request masked_uv")
    for module, stream, req in thick:
        if not masked or masked[0][1] != stream:
            raise ValueError(f"modules.{module}: field requirement {req!r}: "
                             f"{_SAME_SOURCE_REFUSAL}")
    if len(thick) > 1:
        module, _stream, req = thick[1]
        raise ValueError(f"modules.{module}: field requirement {req!r} arrives in a later "
                         "version of KELP")
    if not masked:
        return None
    module, stream, conc, floor = masked[0]
    t = thick[0][2] if thick else None
    return IceSource(module=module, kind="primary" if stream == "primary" else "stream",
                     stream=stream, conc=conc, floor=float(floor),
                     thick=None if t is None else t.var,
                     thick_is_volume=t is not None and t.params["volume"] == 1.0)


def _check_stream_roles(fields: List[StreamField]) -> None:
    """Across every module: one ``(stream, role)`` in several entries only with the same
    ``north``, ``level`` and ``units``; a role used as a vector component (east or north) is not
    also a scalar, and not the east component of one vector and the north of another.  Refuses
    (ValueError) naming the module, the stream and the role."""
    seen: Dict[Tuple[str, str], StreamField] = {}
    component: Dict[Tuple[str, str], Tuple[str, str]] = {}   # (stream, role) -> (part, module)
    for f in fields:
        key = (f.stream, f.role)
        first = seen.get(key)
        if first is not None:
            for attr in ("north", "level", "units"):
                a, b = getattr(first, attr), getattr(f, attr)
                if a != b:
                    raise ValueError(f"modules.{f.module}: the requirements of "
                                     f"data.aux_streams.{f.stream} role {f.role!r} differ in "
                                     f"{attr}: {a!r} (module {first.module}) and {b!r} (module "
                                     f"{f.module}); valid: the same north, level and units in "
                                     "every requirement of one role")
        else:
            seen[key] = f
        parts = [(f.role, "east" if f.north is not None else "scalar")]
        if f.north is not None:
            parts.append((f.north, "north"))
        for role, part in parts:
            k = (f.stream, role)
            prev = component.get(k)
            if prev is None:
                component[k] = (part, f.module)
                continue
            if prev[0] == part:
                continue
            if "scalar" in (prev[0], part):
                vec_mod, sca_mod = (prev[1], f.module) if part == "scalar" else (f.module, prev[1])
                raise ValueError(f"modules.{f.module}: the role {role!r} of "
                                 f"data.aux_streams.{f.stream} is a vector component in a "
                                 f"requirement of the module {vec_mod} and a scalar in one of the "
                                 f"module {sca_mod}; valid: request it with its vector")
            raise ValueError(f"modules.{f.module}: the role {role!r} of "
                             f"data.aux_streams.{f.stream} is the east component of one vector "
                             "and the north component of another; valid: one component")


def _requirement_source(req: FieldRequirement) -> str:
    """Where a requirement's field comes from, for a message."""
    if req.stream == "primary":
        what = "the velocity" if req.source_var is None else f"variable '{req.source_var}'"
        if req.evaluator is not None:
            what += f", {req.evaluator}"
        return f"the run's dataset ({what})"
    return "the atlas" if req.stream == HARMONIC else f"data.aux_streams.{req.stream}"


def _check_module_roles(name: str, requirements: List[FieldRequirement]) -> None:
    """Within one module: two requirements of one kind that a kernel reads
    (:func:`_kernel_reads`) give a role once, so ``field.<role>`` names one sample."""
    owner: Dict[Tuple[str, str], FieldRequirement] = {}
    for req in requirements:
        if not _kernel_reads(req):
            continue
        for role in (req.var, req.north):
            if role is None:
                continue
            prev = owner.get((req.role, role))
            if prev is not None and prev != req:
                raise ValueError(f"modules.{name}: two {req.role} requirements of the module "
                                 f"give the role {role!r} ({_requirement_source(prev)} and "
                                 f"{_requirement_source(req)}), so field.{role} would name "
                                 "two samples; valid: one")
            owner[(req.role, role)] = req


def _check_stream_use(fields: List[StreamField], facts: RunFacts) -> None:
    """Every configured stream is named by a requirement (else ValueError "data.aux_streams.<s>
    is read by no module; remove it").  The roles no requirement names are told where the streams
    are opened (:func:`kelp.engine.streams.resolve_streams`), once per run."""
    named = {f.stream for f in fields}
    for stream, _reader, _roles in facts.aux_streams:
        if stream not in named:
            raise ValueError(f"data.aux_streams.{stream} is read by no module; remove it")


@dataclass(frozen=True)
class BedMapUse:
    """The map of the bed a module asks for (its ``bed_map()``): the module, the name of the map
    in ``data.maps``, one of :data:`BED_MAP_RULES`, and the module's property that holds the
    length of a particle (m), read with ``"footprint"``."""
    module: str
    map: str
    under: str
    length: str


def _check_bed_map(names: Sequence[str], parts: Mapping[str, Dict[str, Any]],
                   facts: RunFacts) -> Optional[BedMapUse]:
    """The one map of the bed the modules ask for, or None; refuses (ValueError) a map
    ``data.maps`` does not hold, a second module with one, and a map no module reads."""
    use = None
    for name in names:
        asked = parts[name]["optional"].get("bed_map")
        if asked is None:
            if any(_MAP_OK in k.inputs for k in parts[name]["kernels"]):
                raise ValueError(f"modules.{name}: a kernel reads {_MAP_OK} and bed_map() is None")
            continue
        if not (isinstance(asked, tuple) and len(asked) == 3
                and all(isinstance(a, str) for a in asked) and asked[1] in BED_MAP_RULES):
            raise TypeError(f"modules.{name}: bed_map must return None or (map, "
                            f"{' | '.join(BED_MAP_RULES)}, length property), got {asked!r}")
        if not any(s.name == asked[2] and s.dtype == "float64" for s in parts[name]["specs"]):
            raise ValueError(f"modules.{name}: bed_map: {asked[2]!r} is not a float64 property "
                             "of the module")
        if asked[0] not in facts.maps:
            raise ValueError(f"modules.{name}: bed_map: data.maps has no map {asked[0]!r}; valid: "
                             + (", ".join(facts.maps) or f"a map data.maps.{asked[0]}"))
        if use is not None:
            raise ValueError(f"modules: one map of the bed per run: {use.module} and {name} both "
                             "ask for one")
        use = BedMapUse(name, *asked)
    for name in facts.maps:
        if use is None or name != use.map:
            raise ValueError(f"data.maps.{name} is read by no module; remove it")
    return use


@dataclass(frozen=True)
class HarmonicUse:
    """The atlas of harmonic constants a module asks for (its ``harmonics()``): the module, the name of
    the atlas, its folder and the constituents (None: all of the folder)."""
    module: str
    atlas: str
    path: str
    constituents: Optional[Tuple[str, ...]]


def _check_harmonics(names: Sequence[str], parts: Mapping[str, Dict[str, Any]]
                     ) -> Optional[HarmonicUse]:
    """The one atlas the modules ask for, or None; refuses (ValueError) an atlas or a constituent
    KELP does not know, a second module with one, fields of an atlas without one, and a module that
    computes a force from the current of the run alone."""
    use = None
    for name in names:
        asked = parts[name]["optional"].get("harmonics")
        if asked is None:
            if parts[name]["harmonic_fields"]:
                raise ValueError(f"modules.{name}: a field of an atlas is read and harmonics() is None")
            continue
        if use is not None:
            raise ValueError(f"modules: one atlas per run: {use.module} and {name} both ask for one")
        use = HarmonicUse(name, *asked)
        from ..numerics.tides import CONSTITUENTS
        from ..readers.tides import ATLASES
        if use.atlas not in ATLASES:
            raise ValueError(f"modules.{name}: atlas: {use.atlas!r}; valid: {', '.join(ATLASES)}")
        for c in use.constituents or ():
            if c not in CONSTITUENTS:
                raise ValueError(f"modules.{name}: constituents: {c!r} is not known; valid: "
                                 f"{', '.join(CONSTITUENTS)}")
    if use is not None and any(parts[n]["capability_name"] == "buoyancy/resuspend" for n in names):
        raise ValueError(f"modules.{use.module}: refused with buoyancy.resuspend: the stress on the bed "
                         "is computed from the current of the run, which does not hold the tide; valid: "
                         "buoyancy without resuspend")
    return use


class _VelocityScope:
    """The facts of a resolution :func:`_check_velocity_terms` reads before the
    :class:`ResolvedModules` exists (``velocity_writers``, ``primary_mask`` and
    ``lock_writers``, the writers with a ``velocity_lock`` kernel, and ``add_writers``, the
    writers with a ``velocity_add`` kernel; both default to every velocity writer being an
    adder)."""

    def __init__(self, velocity_writers, primary_mask, lock_writers=(), add_writers=None):
        self.velocity_writers = tuple(velocity_writers)
        self.primary_mask = primary_mask
        self.lock_writers = tuple(lock_writers)
        self.add_writers = self.velocity_writers if add_writers is None else tuple(add_writers)


def _check_velocity_terms(resolved, facts: RunFacts) -> None:
    """The run facts a run with velocity terms runs with (``resolved.velocity_writers``,
    the modules with a kernel of :data:`VELOCITY_WRITER_HOOKS`; nothing to check without
    one); refuses (ValueError, naming the first writer) the first that does not hold, in
    this order: a mesh whose reader does not declare ``velocity_terms`` and that has no velocities on
    the cell sides, the HEALPix pixel geometry, the adaptive RK45 step, the PCHIP
    reconstruction in time, the combined diffusion composition, and a writer that also holds the masked primary field
    (``resolved.primary_mask``; a masked primary field in another module is the pair rule
    ``masked_primary_add`` or ``masked_primary_lock`` of
    :data:`kelp.engine.resources.PAIR_RULES`).  A ``velocity_lock`` writer is a velocity
    writer: the same facts apply to it; a lock writer that holds the masked primary field
    (``resolved.lock_writers``) and has no ``velocity_add`` kernel
    (``resolved.add_writers``) gets the lock's reason."""
    writers = tuple(getattr(resolved, "velocity_writers", ()) or ())
    if not writers:
        return
    m = writers[0]
    from ..readers._declare import velocity_term_types
    valid = velocity_term_types()
    if facts.mesh != "side" and facts.mesh not in valid:
        raise ValueError(f"modules.{m}: no velocity can be added to the current on this mesh in this "
                         f"version (mesh {facts.mesh}, vertical {facts.vertical}); valid: mesh.type "
                         f"{', '.join(valid)}, or a mesh with velocities on the cell sides")
    if facts.mesh == "healpix" and facts.healpix_geometry != "dual":
        raise ValueError(f"modules.{m}: velocity terms on a HEALPix mesh need the dual geometry "
                         f"(mesh.healpix_geometry {facts.healpix_geometry}); valid: "
                         "mesh.healpix_geometry: dual")
    if facts.integrator not in ("euler", "rk2", "rk4"):
        raise ValueError(f"modules.{m}: velocity terms are integrated by the fixed-step Euler, "
                         f"RK2 and RK4 paths (numerics.integrator {facts.integrator}); valid: "
                         "numerics.integrator euler, rk2 or rk4")
    if facts.pchip:
        raise ValueError(f"modules.{m}: the PCHIP reconstruction is not supported with velocity "
                         "terms in this version; valid: numerics.temporal_reconstruction: "
                         "linear")
    if facts.composition == "combined":
        raise ValueError(f"modules.{m}: the combined composition adds the diffusion kick inside "
                         "the Euler step, where velocity terms are not composed in this "
                         "version; valid: numerics.diffusion.composition split or split_rk, or "
                         "the uniform scheme")
    mask = getattr(resolved, "primary_mask", None)
    if mask is not None and mask[0] in writers:
        adds = tuple(getattr(resolved, "add_writers", writers) or ())
        locks = tuple(getattr(resolved, "lock_writers", ()) or ())
        reason = (resources.MASKED_PRIMARY_LOCK_REASON
                  if mask[0] in locks and mask[0] not in adds
                  else resources.MASKED_PRIMARY_ADD_REASON)
        raise ValueError(f"modules.{mask[0]}: {reason}")


def velocity_terms_line(resolved) -> Optional[str]:
    """The ``Velocity terms:`` line of ``kelp info`` and of the run's summary, or None
    without a velocity writer (``resolved.velocity_writers``; None for no modules)."""
    writers = tuple(getattr(resolved, "velocity_writers", ()) or ())
    if not writers:
        return None
    return (f"  {'Velocity terms:':<19}" + ", ".join(writers) + " through the generic RK driver "
            "(the family is chosen per step; fused families in blocks of "
            "16384, unfused paths on the whole array)")


def _check_primary_mask_facts(primary_mask: Tuple[str, str, float], facts: RunFacts) -> None:
    """The facts a masked primary field runs with; refuses (ValueError) the first that does not
    hold, naming the module and the key to set."""
    m = primary_mask[0]
    healpix = facts.mesh == "healpix"
    # with velocities on the cell sides the configuration has set uv_interp to "side"
    if facts.uv_interp != "barycentric" and facts.mesh != "side":
        raise ValueError(f"modules.{m}: the masked stencil is barycentric; set "
                         f"numerics.uv_interp: barycentric (got {facts.uv_interp})")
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
    2. every name known (a built-in class is imported and checked), and none that the run cannot
       take whatever its settings (:func:`kelp.engine.capabilities.refuse_unsupported`);
    3. per module, in name order: its config, the canonical config (exactly
       JSON values), its ``for_run`` (:func:`_apply_for_run`: the instance
       every later step reads), its properties (a property written to the trajectory
       output, at every record (``to_write`` with scope ``"record"``) or once per
       trajectory, has a name not in ``mode.sample_vars``, ``facts.sample_vars``;
       both may be float or integer; an unwritten property passes), its field
       requirements (:func:`_check_fields`: the masked primary field, the
       concentration beside it, scalars of the run's own output, its averages
       over a depth, roles of auxiliary streams; the depth of an average a
       property of the module, :func:`_check_depth_property`), its kernels (KernelSpec
       items of a known hook the version drives; stored), its random streams,
       its backward policy, its resources, the optional methods: the boundaries
       (a Boundaries of Outcome members, each accepted at its side, a
       non-default outcome exactly with the side's resource), then the
       proposals (integer (status, reason) pairs, a proposable status, a reason
       in 0-12, non-empty exactly with ``status.proposal``), then the
       backward proposals (``backward_proposals()``, default none: pairs of
       the proposals); then the backward rules of a backward run: none but
       ``clamp_alive`` at both boundaries in 3-D, no proposal outside the
       backward proposals of a module with a ``post_step`` kernel (2-D and
       3-D; a module that only declares proposals is accepted), the module's
       own backward policy;
    4. across modules: one masked primary field per run at most, one
       ``masked_uv`` requirement per run and the ``conc_at`` beside it
       (:func:`_ice_source`), the writers
       and readers of every resource, the run order, the properties together,
       then the kernels of the driven hooks: every input a name of
       ``kelp.api.HOOK_INPUTS`` for its hook, a property of the run (any
       module's) of a dtype of :data:`_KERNEL_DTYPES` with a finite initial
       value (a NaN initial value refused naming the property), ``const.<identifier>`` or (init only)
       ``seed_column_<k>`` with ``k >= 7``; the ``post_step`` inputs
       ``ice_*`` and ``coastal`` (and of ``post_resolve``) only with the ice
       source they need (:func:`_ice_input_refusal`); an
       ``init_particles`` kernel writes exactly one float64 or int64 property
       of its own module; in a module that writes ``status.initial`` exactly
       one such kernel gives ``(status, reason)`` and at most one such
       property; no property is written by two;
       a ``velocity_lock`` kernel (:func:`_check_lock_kernel`) and a
       ``post_resolve`` kernel (properties and masks only), at most one of
       each per module; the writers and readers of ``restart=False``
       properties (:data:`RESTART_FREE_RULE`); a ``vertical_velocity`` kernel
       has exactly one output and its module writes ``velocity.vertical`` (a
       writer of that resource without such a kernel is accepted); a
       ``post_step`` kernel has the outputs ``(status, reason[, z],
       *writes)`` (the head of :data:`POST_STEP_OUTPUTS`; each write once, a
       property of its own module of a kernel dtype or ``mask.<name>``), its
       ``KernelSpec.write_when`` maps each masked property output to one mask
       output and uses every mask output (``write_when`` on another hook is
       refused), and its module writes ``status.proposal``; in a module that
       proposes ``SETTLED``, or ``SURFACED`` in a 3-D run, it has the depth output ``z``
       (the run refuses a fired ``SURFACED`` proposal not at ``z_top``, a
       ``SETTLED`` one not at ``z_bot``); ``KernelSpec.needs_geo_pos`` is a
       bool (``numpy.bool_`` accepted), true only on a ``vertical_velocity``
       or ``post_step`` kernel, and true exactly when the kernel reads
       ``lon_geo`` or ``lat_geo`` (``n_j2000`` needs no flag); an ``update_state`` kernel
       reads ``layer``, ``layer_dz`` or ``on_bed`` only in a 3-D run, and where the
       capability matrix refuses such a run too, its text is the one raised;
    5. the capability matrix of the run, then, with a masked primary field
       (``ResolvedModules.primary_mask``), the run facts it needs
       (``numerics.uv_interp: barycentric``, or velocities on the cell sides, no PCHIP,
       ``mode.sigma_layer`` null or 0, ``mode.var_u`` and ``mode.var_v`` named, a
       declared clock, the HEALPix dual geometry, no ``on_exhausted: cycle``,
       ``mesh.wet_mask_vars`` on HEALPix), then the facts of averages over a
       depth (:func:`_check_column_facts`) and of once-per-step samples of the
       run's own output, then in a 2-D run no ``post_step``
       kernel that reads ``z_top`` or ``z_bot`` or outputs ``z``; then, with a
       velocity writer (a ``velocity_add`` or ``velocity_lock`` kernel), the facts of
       :func:`_check_velocity_terms`;
    6. the pair rules (``primary_mask`` passed on: the module holding the masked
       primary field is matched by ``PrimaryMaskSel``).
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
    # a registered module may give another name (capability_name), which step 5 asks for
    capabilities.refuse_unsupported(facts, [n for n in names if n in BUILTIN_MODULES])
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
        # the run shape: the instance every later step reads (config stays the parsed one)
        inst = _apply_for_run(name, cls, inst, config, facts)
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
        # a written variable of either scope may not take the name of a sampled field
        for spec in record_written + trajectory_properties(specs):
            if spec.name in facts.sample_vars:
                raise ValueError(f"modules.{name}: property {spec.name!r} is written to the "
                                 "trajectory output, and mode.sample_vars writes a sampled field "
                                 "of the same name; valid: a property name not in "
                                 "mode.sample_vars, or PropertySpec(..., to_write=False)")
        (masked, requirements, stream_fields, thick, primary_fields, column_fields,
         harmonic_fields) = _check_fields(name, tuple(inst.required_fields()), cls.module_id, facts)
        _check_depth_property(name, requirements, specs)
        _check_module_roles(name, requirements)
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
        initial = _check_initial_pairs(name, optional.get("initial_pairs", ()), writes)
        cap_name = optional.get("capability_name", name)
        if not isinstance(cap_name, str) or not cap_name:
            raise TypeError(f"modules.{name}: capability_name must return a non-empty str, got "
                            f"{cap_name!r}")
        for method in ("reads_ts_convention", "releases_settled"):
            if method in optional and type(optional[method]) is not bool:
                raise TypeError(f"modules.{name}: {method} must return a bool, got "
                                f"{_type_name(optional[method])}")
        reason = optional.get("refuses_resuspension")
        if reason is not None and not (isinstance(reason, str) and reason):
            raise TypeError(f"modules.{name}: refuses_resuspension must return None or a "
                            f"non-empty str, got {_type_name(reason)}")
        why = optional.get("backward_refusal")
        if why is not None and not (isinstance(why, str) and why):
            raise TypeError(f"modules.{name}: backward_refusal must return None or a non-empty "
                            f"str, got {_type_name(why)}")
        # the backward rules: the module's own text where its policy refuses, then the outcome
        # check (its message names the side and the outcome to change), then the proposals, then
        # the policy of a module without a text
        if why is not None and backward is BackwardPolicy.REFUSE and facts.time_dir < 0:
            raise ValueError(f"modules.{name}: {why}")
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
        if "initial_pairs" in optional:
            optional["initial_pairs"] = initial
        statuses = [_OUTCOME_STATUS[o] for o in (bounds.surface, bounds.bottom)
                    if o is not Outcome.CLAMP_ALIVE]
        statuses += [s for s, _ in props] + [s for s, _ in initial]
        needs = (bounds != Boundaries() or bool(props)
                 or any(REASON_INPUTS & set(k.inputs) for k in kernels
                        if k.hook != "update_state")
                 or any(r != 0 for _, r in initial))
        parts[name] = dict(cls=cls, inst=inst, config=config, specs=specs, writes=writes,
                           reads=frozenset(declared.reads), backward=backward, streams=streams,
                           optional=optional, statuses=statuses,
                           reasons=[r for _, r in props] + [r for _, r in initial],
                           needs_reasons=needs, kernels=kernels, masked=masked,
                           requirements=requirements, stream_fields=stream_fields,
                           thick=thick, initial=initial, capability_name=cap_name,
                           primary_fields=primary_fields, column_fields=column_fields,
                           harmonic_fields=harmonic_fields)
    # 4. across modules
    masked_names = [n for n in names if parts[n]["masked"] is not None]
    if len(masked_names) > 1:
        raise ValueError(f"modules: one primary-field mask per run: {masked_names[0]} and "
                         f"{masked_names[1]} both request masked_uv")
    primary_mask = None
    if masked_names:
        primary_mask = (masked_names[0],) + parts[masked_names[0]]["masked"]
    # the run's one masked_uv requirement (primary or stream) and the conc_at beside it
    ice_source = _ice_source(names, parts)
    all_fields = [f for n in names for f in parts[n]["stream_fields"]]
    _check_stream_roles(all_fields)
    all_writes = {n: parts[n]["writes"] for n in names}
    all_reads = {n: parts[n]["reads"] for n in names}
    resources.check_writers_and_reads(all_writes, all_reads)
    order = resources.order_modules(all_writes, all_reads)
    properties = check_property_specs([s for n in names for s in parts[n]["specs"]])
    _check_kernels(names, parts, properties, ice_source, facts)
    # 5. the capability matrix, then the post_step inputs and outputs a 2-D run cannot drive
    rows = capabilities.check_capabilities(
        facts, names, capability_names={n: parts[n]["capability_name"] for n in names})
    if primary_mask is not None:
        _check_primary_mask_facts(primary_mask, facts)
    # the once-per-step samples of the run's own output and its averages over a depth (an
    # active_stage one belongs to a velocity term: _check_velocity_terms has its other facts)
    primary_fields = tuple(f for n in order for f in parts[n]["primary_fields"])
    column_fields = tuple(f for n in order for f in parts[n]["column_fields"])
    _check_column_facts(primary_fields, column_fields, facts)
    _check_primary_passive_facts(
        primary_fields + tuple(f for f in column_fields if f.kind == "passive_step"), facts)
    _check_post_step_2d(names, parts, facts)
    # the streams of data.aux_streams the modules read (a stream read by none refused)
    _check_stream_use(all_fields, facts)
    bed_map = _check_bed_map(names, parts, facts)
    harmonics = _check_harmonics(names, parts)
    # the velocity writers in run order: the facts a run with velocity terms needs
    velocity_writers = tuple(n for n in order
                             if any(k.hook in VELOCITY_WRITER_HOOKS for k in parts[n]["kernels"]))
    lock_writers = tuple(n for n in velocity_writers
                         if any(k.hook == "velocity_lock" for k in parts[n]["kernels"]))
    add_writers = tuple(n for n in velocity_writers
                        if any(k.hook == "velocity_add" for k in parts[n]["kernels"]))
    _check_velocity_terms(_VelocityScope(velocity_writers, primary_mask, lock_writers,
                                         add_writers), facts)
    # 6. the pair rules
    resources.check_pair_rules(all_writes, facts, primary_mask=primary_mask)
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
                                  [c for n in names for c in parts[n]["reasons"]],
                                  any(parts[n]["optional"].get("releases_settled", False)
                                      for n in names))
    needs_reasons = any(parts[n]["needs_reasons"] for n in names)
    stream_fields = tuple(f for n in order for f in parts[n]["stream_fields"])
    restart_free = tuple((n, s.name) for n in order for s in parts[n]["specs"] if not s.restart)
    frozen_backward = tuple(
        n for n in order
        if facts.time_dir < 0 and parts[n]["backward"] is BackwardPolicy.FREEZE_STATE
        and any(k.hook == "update_state" for k in parts[n]["kernels"]))
    lock_writer = next((n for n in order
                        if any(k.hook == "velocity_lock" for k in parts[n]["kernels"])), None)
    field_lock = any(k.hook == "velocity_lock" and k.vel_lock_kind == "field"
                     for n in names for k in parts[n]["kernels"])
    initial = tuple(sorted({p for n in names for p in parts[n]["initial"]}))
    cadence = [e for n in order for e in _primary_cadence(n, parts[n]["requirements"])]
    return ResolvedModules(modules=tuple(resolved), properties=properties, record=record,
                           attribute=attribute, facts=facts, declared=declared_set,
                           needs_reasons=needs_reasons, primary_mask=primary_mask,
                           stream_fields=stream_fields, velocity_writers=velocity_writers,
                           restart_free=restart_free, frozen_backward=frozen_backward,
                           ice_source=ice_source, lock_writer=lock_writer, initial=initial,
                           primary_fields=primary_fields,
                           primary_scalars=tuple(dict.fromkeys(
                               f.source_var for f in primary_fields + column_fields
                               if f.source_var is not None)),
                           field_lock=field_lock,
                           primary_cadence=tuple(entry for entry, _key in cadence),
                           primary_cadence_keys=tuple(key for _entry, key in cadence),
                           column_fields=column_fields, bed_map=bed_map,
                           harmonic_fields=tuple(f for n in order
                                                 for f in parts[n]["harmonic_fields"]),
                           harmonics=harmonics)


def resolve_config(config) -> Optional[ResolvedModules]:
    """The same three first steps on config.modules (None -> None; not a Mapping -> ValueError; empty ->
    None, run_facts is then not called), then resolve_modules(config.modules, run_facts(config)).
    First of all, auxiliary streams in a run without modules are refused
    (``core.config.refuse_unread_streams``); last, beaching with resuspension when a module
    refuses it (``refuses_resuspension()``)."""
    from ..core.config import refuse_unread_streams
    refuse_unread_streams(config)
    raw = config.modules
    if not _check_raw(raw):
        return None
    resolved = resolve_modules(raw, capabilities.run_facts(config))
    _check_resuspension(resolved, getattr(config.numerics, "beaching", None))
    return resolved


def _check_resuspension(resolved: ResolvedModules, beaching) -> None:
    """Refuse (ValueError) beaching with resuspension in a run with a module whose
    ``refuses_resuspension()`` gives a reason; a disabled beaching section is dormant."""
    value = getattr(beaching, "resuspension", "never")
    if not getattr(beaching, "enabled", False) or value == "never":
        return
    for m in resolved.modules:
        reason = m.optional.get("refuses_resuspension")
        if reason is not None:
            raise ValueError(f"modules.{m.name}: numerics.beaching.resuspension: {value} is "
                             f"refused with this module: {reason}; valid: never")


def resolve_module_paths(raw, config_dir: Path) -> None:
    """Resolve the path settings of the modules in place: in ``raw`` (``config.modules``),
    each key a module's class lists in ``PATH_KEYS`` with a non-empty text gets ``~``
    expanded and, when relative, is taken from ``config_dir``.

    Everything else stays as it is for :func:`resolve_modules` or the module to refuse: a
    ``raw`` that is not a mapping, an unknown module, settings that are not a mapping, a
    value that is not a text."""
    if not isinstance(raw, Mapping):
        return
    known = known_modules()
    for name in list(raw):
        section = raw[name]
        if name not in known or not isinstance(section, Mapping):
            continue
        for key in getattr(_module_class(name), "PATH_KEYS", ()):
            value = section.get(key)
            if not isinstance(value, str) or not value:
                continue
            path = Path(value).expanduser()
            if not path.is_absolute():
                path = (Path(config_dir) / path).resolve()
            raw[name] = {**raw[name], key: str(path)}


#: what the ``velocity_add`` kernels of a built-in module add to the current
_ADDED_VELOCITY = {"windage": "windage", "stokes": "Stokes drift", "oil": "wind drift",
                   "iceberg": "the draft mean and the wind drift of an iceberg",
                   "tides": "tidal current"}


def velocity_long_names(resolved: Optional[ResolvedModules]) -> Dict[str, str]:
    """The ``long_name`` of ``vel_u``, ``vel_v`` and ``vel_w`` in a run whose modules change
    what they hold; empty for a module set that leaves them the velocity of the water.

    ``vel_u`` and ``vel_v`` are the velocity that moved the particle: the current plus the
    ``velocity_add`` terms, the ice velocity under a ``velocity_lock`` or in a pure-ice run.
    ``vel_w`` stays the velocity of the water: the ``vertical_velocity`` terms (sinking,
    rising, swimming) act beside it."""
    if resolved is None:
        return {}
    out: Dict[str, str] = {}
    hooks = {m.name: {k.hook for k in m.kernels} for m in resolved.modules}
    added = [_ADDED_VELOCITY.get(m, f"the velocity of modules.{m}")
             for m, hs in hooks.items() if "velocity_add" in hs]
    text = None
    if resolved.primary_mask is not None:
        text = "sea-ice velocity at the particle (geographic)"
    elif added or resolved.lock_writer is not None:
        text = ("velocity of the particle (geographic): "
                + " plus ".join(["ocean current"] + added))
        if resolved.lock_writer is not None:
            text += ("; in sea ice " + ("blended with " if resolved.field_lock else "")
                     + "the ice velocity" + ("" if resolved.field_lock else " in its place"))
    if text is not None:
        out["vel_u"], out["vel_v"] = "eastward " + text, "northward " + text
    if any("vertical_velocity" in hs for hs in hooks.values()):
        written = {p.name for p in resolved.properties if p.to_write and p.scope == "record"}
        own = [name for m in resolved.modules for k in m.kernels if k.hook == "vertical_velocity"
               for name in ([x for x in k.inputs if x in written] or [f"modules.{m.name}"])]
        out["vel_w"] = ("vertical velocity of the water at the particle, positive down (sigma "
                        "meshes: the dia-sigma flux), without the particle's own speed ("
                        + ", ".join(dict.fromkeys(own)) + ")")
    return out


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


def reads_ts_convention_config(config) -> bool:
    """Whether a module of the configuration depends on ``data.ts_convention``: False at once when
    ``config.modules`` is missing or empty (no resolution), else whether
    ``reads_ts_convention()`` of any resolved module is true."""
    if not getattr(config, "modules", None):
        return False
    return any(m.optional.get("reads_ts_convention", False)
               for m in resolve_config(config).modules)


def _listed(items) -> str:
    items = sorted(items)
    return ", ".join(items) if items else "none"


def _field_text(f: StreamField) -> str:
    """``atmos u10/v10 active_stage [m s-1]``: stream, role (``/north``), kind, units class,
    level and evaluator where set."""
    text = f"{f.stream} {f.role}" + (f"/{f.north}" if f.north else "") + f" {f.kind}"
    if f.units:
        text += f" [{f.units}]"
    if f.level:
        text += f" level {f.level}"
    if f.evaluator:
        text += f" ({f.evaluator})"
    return text


def _own_field_text(f) -> str:
    """``primary t_mean (temp, mean over berg_draft)``: a field of the run's own output that is
    an average over a depth, or belongs to one (:class:`ColumnField`, or a
    :class:`PrimaryField` with ``depth_from``)."""
    north = getattr(f, "north", None)
    what = {None: f"at the depth {f.depth_from}", "column_top": "top layer",
            "column_bottom": "lowest wet layer",
            "column_mean": f"mean over {f.depth_from}", "column_at": f"layer at {f.depth_from}",
            "column_anomaly": f"mean over {f.depth_from} minus top layer",
            }[getattr(f, "evaluator", None)]
    return (f"primary {f.role}" + (f"/{north}" if north else "")
            + f" ({f.source_var or 'velocity'}, {what})")


def info_lines(resolved: ResolvedModules) -> List[str]:
    """The ``Modules:`` block of ``kelp info``: the run order, then one block per
    module in run order (properties, then ``output:`` with the properties written
    to the trajectory output at every record when it has any, then ``per
    trajectory:`` with its properties of scope ``"trajectory"`` when it has any, ``fields:``
    with the fields of auxiliary streams and the averages of the run's own output over a depth
    it reads when it has any, writes, reads, backward policy, capability; then its outcomes when
    one is not ``clamp_alive`` and its proposals when it has any); at the end the declared statuses when a module status (6-8) is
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
        fields = [_field_text(f) for f in (*resolved.stream_fields, *resolved.harmonic_fields)
                  if f.module == m.name]
        fields += [_own_field_text(f) for f in (
            *(f for f in resolved.primary_fields if f.depth_from is not None),
            *resolved.column_fields) if f.module == m.name]
        if fields:
            lines.append(f"      {'fields:':<15}" + ", ".join(fields))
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
