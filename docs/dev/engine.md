# Developer notes — engine and module API (`engine/`, `api/`)

> **Covers:** `engine/status.py` (declared status and reason codes and per-step status resolver), `api/` (`__init__.py`, `ids.py`, `specs.py`, `preflight.py`, `module.py` — the public protocol and data types a physics module is written against), `engine/registry.py` (module registration, config resolution, record and `kelp info` formatting), `engine/resources.py` (resource vocabulary, writer checks, topological run order, pair rules), `engine/capabilities.py` (`RunFacts`, capability matrix, Markdown rendering), and the package import boundaries.
> **Does not cover:** the `ParticleStatus` and `StatusReason` (`FailureReason`) enum definitions, status sets (`MOBILE_STATUSES`, ..., `in_set`), and count helpers ([core.md](core.md)); per-particle `PropertySpec` / `Extras` internals ([core.md](core.md)); the `modules:` YAML section and `resolve_composition` ([config.md](config.md), [../configuration.md](../configuration.md) §8); the beaching decisions ([numerics.md](numerics.md), [../beaching.md](../beaching.md)); the surrounding step loop and run setup ([tracking.md](tracking.md), [../architecture.md](../architecture.md)).
> **Code:** `src/kelp/engine/status.py:resolve`, `src/kelp/engine/status.py:declared_codes`, `src/kelp/engine/registry.py:resolve_modules`, `src/kelp/engine/resources.py:order_modules`, `src/kelp/engine/capabilities.py:render_markdown`, `src/kelp/api/module.py:Module`, `src/kelp/api/preflight.py:Boundaries` (authoritative implementation).
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

Developer notes, level 2 — index: [README.md](README.md).

## Package import boundary

- `engine/__init__.py` contains only a docstring and imports nothing at its top level; callers import submodules (`kelp.engine.status`, `kelp.engine.registry`, `kelp.engine.resources`, `kelp.engine.capabilities`) directly.
- `kelp.engine` imports only the standard library, NumPy (`status.py`, `registry.py`), `kelp.api` (`registry.py`), and `kelp.core` (`core/particles.py` in `status.py` and `registry.py`, `core/properties.py` in `registry.py`, `core/config.py` in `capabilities.py`; `resources.py` imports only the standard library). It never imports `kelp.tracking`, `kelp.statistics`, `kelp.writers`, or `kelp.modules`.
- `kelp.api` imports only the standard library, NumPy, itself, `kelp.core.properties`, `kelp.core.particles`, and `kelp.numerics.rng` (which loads Numba when installed; `api/ids.py`, `api/specs.py`, and `api/preflight.py` import only the standard library). It never imports `kelp.engine`, `kelp.tracking`, `kelp.writers`, `kelp.statistics`, or `kelp.readers`.
- These directional rules (together with `kelp.core` below everything outside four scoped exceptions in `core/config.py`, `kelp.numerics` never importing `statistics`/`writers`/`modules`, and `kelp.modules` importing only `kelp.api`, itself, and NumPy) are enforced across the entire `src/kelp/` tree by `tests/test_import_boundaries.py`, which parses every source file with an AST visitor covering module-level, function-level, class-body, and `if TYPE_CHECKING:` imports.

## Declared status and reason codes

- `DeclaredCodes` (frozen dataclass): holds sorted, unique `int` tuples `statuses` and `reasons` representing the codes a run can produce and write.
- `declared_codes(max_age, extra_statuses=(), extra_reasons=()) -> DeclaredCodes`:
  - Base statuses: `(1, 2, 3, 4)` (`ALIVE`, `BEACHED`, `OUTSIDE`, `NOT_RELEASED`), plus `5` (`EXPIRED`) when `max_age` is true (`time.max_age_days`).
  - Base reasons: `(0, 1, 2, 3, 4)` (`NONE`, `INTERPOLATION_FAILED`, `OUT_OF_BOUNDS`, `SURFACE_HIT`, `BOTTOM_HIT`).
  - Optional `extra_statuses` and `extra_reasons` are validated and merged into the sorted, unique tuples. Each extra must be an integer (`numbers.Integral`, with `bool` and `np.bool_` explicitly refused rather than converted) and a valid member of `ParticleStatus` or `StatusReason`; otherwise `ValueError` is raised naming the argument (`extra_statuses` or `extra_reasons`) and the offending value.
- In a run with modules, `engine/registry.py:resolve_modules` calls `declared_codes` with the statuses from non-default boundary outcomes and proposals and the reasons from proposals (`ResolvedModules.declared`). Without modules (or when modules state no non-default boundary outcome and no proposals), only 1–4 (plus 5 with `max_age`) and 0–4 are declared. Because proposals accept only reasons 0–4 in this version, `StatusReason` 5–10 are never declared. The declared sets drive the trajectory writer's status flags (`writers.py:_STATUS_FLAGS`, `_STATUS_FLAGS_EXPIRY`, and `declare_statuses` when 6–8 are declared), and `statistics/items.py:REASON_CODES` takes its `reason` coordinate from `declared_codes(max_age=False).reasons` (`0 ... 4`).

## Status resolver

Vectorised NumPy (no Numba); input arrays are never modified.

- **Constants:**
  - `NO_CHANGE = 0` — sentinel in a proposal's `status` array meaning no request for that particle.
  - `RANK` — precedence map for proposable statuses: `OUTSIDE` (7) > `EXPIRED` (6) > `RETIRED` (5) > `BEACHED` (4) > `SETTLED` (3) > `SURFACED` (2) > `ALIVE` (1). `NOT_RELEASED` cannot be proposed: a slot activates only through its release.
  - `IGNORE_PROPOSALS = frozenset({OUTSIDE, EXPIRED, RETIRED, NOT_RELEASED})` — terminal and dormant statuses that ignore every proposal.
- **`StatusProposal`** (frozen dataclass, `eq=False` because arrays have no scalar truth value):
  - `status`: `(P,)` integer array (`NO_CHANGE` or a key of `RANK`).
  - `reason`: `(P,)` integer array (`StatusReason` code 0–10).
  - `z_override`: optional `(P,)` floating-point array of new depths in metres (positive down); finite values or `NaN` (meaning no override), or `None` for the whole proposal.
- **`resolve(status_after_activation, status_now, reason_now, z_now, proposals) -> (status, reason, z)`**:
  - **Identity shortcut:** when `proposals` is empty, or when no particle has an eligible winning request, returns the three input objects themselves `(status_now, reason_now, z_now)`.
  - **Validation:** when `proposals` is non-empty, every proposal is validated before resolution; `ValueError` (naming the proposal index and field) is raised if `status`, `reason`, or `z_override` does not have exact shape `(P,)` (a `(P, 1)` array is refused), if `status` or `reason` does not have an integer dtype kind (`'i'` or `'u'`; `bool` and float are refused), if `z_override` does not have a floating-point dtype kind (`'f'`) or contains `+inf` or `-inf`, if `status` holds any value outside `{NO_CHANGE} | set(RANK)` (so `NOT_RELEASED` is refused), or if `reason` holds any value outside `StatusReason` (0–10).
  - **Terminal and dormant guard:** a particle whose `status_now` (post-hook status) is in `IGNORE_PROPOSALS` ignores all proposals and keeps its status, reason, and depth.
  - **Minimum residence:** a particle whose status changed during the step (`status_now != status_after_activation`) cannot leave its new status in the same step for a lower-ranked one; any proposal with `RANK[status] < RANK[status_now]` is dropped, while proposals of equal or higher rank remain eligible.
  - **Precedence and order independence:** among eligible non-`NO_CHANGE` proposals, the winner has the largest key `RANK[status] * 256 + reason` (highest rank, breaking ties by the larger reason). Because the key is symmetric across proposals, the order of `proposals` does not change the result.
  - **Reason update:** a winning status different from `status_now` replaces the reason with the winner's reason; a winning status equal to `status_now` can only raise the reason (`max(reason_now, winning reason)`), so a same-status proposal with a smaller reason never erases a more specific current reason (such as `LANDFAST`). When `reason_now` is `None` (the run does not track reasons), statuses are still resolved using the proposals' reasons for ties, and `None` is returned for the reason.
  - **Depth override:** for a winning particle, the candidate depth is the largest finite `z_override` among proposals matching the winning `(status, reason)` key (`NaN` means none). It is applied unless the winning status equals `status_now` and the tracked `reason_now` is strictly greater than the winner's reason; otherwise `z_now` is kept.
  - A winning zero override is written as `+0.0` (`fmax` keeps its first operand of two zeros, so without this the sign of a zero depth would depend on the order of the proposals).
  - Output arrays preserve the dtypes of `status_now`, `reason_now`, and `z_now`.
- **`resolve_state(state, status_after_activation, proposals=()) -> ParticleState`**:
  - Runs `resolve` on `state.status`, `state.failure_reason`, and `state.z`. Returns `state` itself when `proposals` is empty or nothing wins (a winning request that changes no value still gives a new state); otherwise returns `state.replace(status=..., failure_reason=..., z=...)`, carrying `extras` and every other field without mutating `state`.

## Call in the step loop

- In `src/kelp/tracking.py:_run_single_realization`, `status_after_activation = state.status` is captured at the start of the step right after `activate_released` and `expire_aged` (and before the integrator). This reference is distinct from `prev_status`, which is taken before `expire_aged` for the beaching `on_failure` remap.
- Immediately after `_apply_beaching_hook` (and `state.with_extras(wet_streak=wet_streak)`) and before the clock advance and `stats.update`, the loop executes `state = resolve_state(state, status_after_activation, ())`.
- The beaching hook's outcome is the base of the resolution; the resolver's rank and minimum-residence rules do not govern the hook's own transitions (so the same-step flicker described in [../beaching.md](../beaching.md) §5 stays unchanged). No source proposes a status in this version, so the call returns the same state object unchanged.

## Module protocol (`kelp.api`)

`kelp.api` is the public surface a physics module is written against. `api/__init__.py` re-exports `BUILTIN_MODULE_IDS`, `BackwardPolicy`, `Boundaries`, `COASTAL_STATUSES`, `COLUMN_STATUSES`, `FIELD_ROLES`, `FailureReason`, `FieldRequirement`, `IMMOBILE_STATUSES`, `KNOWN_HOOKS`, `KernelSpec`, `MOBILE_STATUSES`, `MODULE_ID_MIN`, `Module`, `Observer`, `Outcome`, `ParticleStatus`, `PropertySpec`, `REQUIRED_ATTRIBUTES`, `REQUIRED_METHODS`, `Resources`, `StatusReason`, `TERMINAL_STATUSES`, `comp_code`, and `in_set` (`MODULE_STATUSES` is engine-facing and not re-exported).

- **Structural protocol (`api/module.py`):**
  - `Module(Protocol)` requires no KELP base class. Every module class must provide `REQUIRED_ATTRIBUTES = ("name", "version", "module_id")` as class attributes and `REQUIRED_METHODS = ("parse_config", "canonical_config", "properties", "required_fields", "resources", "backward_policy", "rng_streams", "kernels")` as callable methods.
  - `parse_config(cls, raw)` is a classmethod that parses the module's raw settings dictionary and returns a configured instance of `cls`. Every other protocol method is an instance method evaluated on that configured instance; the registry never calls them on an unparsed class.
  - Methods added after the initial protocol are optional: the registry looks each method name up on the configured instance with `getattr(inst, name, None)` and, when absent, calls its default from `engine/registry.py:OPTIONAL_METHODS` (a read-only `MappingProxyType`: `"boundaries": lambda m: Boundaries()`, `"proposals": lambda m: ()`), storing the canonicalised result in `ResolvedModule.optional[name]`.
  - `Observer(Protocol)` (`update`, `checkpoint`, `restore`, `merge`) documents the shape intended for observers; no code in this version calls it, and neither the trajectory writer (`TrajectoryWriter`) nor the in-run statistics (`StatisticsSet`: `begin`, `update`, `commit`) implements it yet.
  - `version` names the module's code: a module changes it whenever its declarations (properties and their initial values, resources, hooks) or its behaviour change. Runs record and compare the version and the canonical settings, never the code, so a module edited without a new version is not detected: a completed run still reports nothing to do, and an interrupted one is refused only when the carried property names or dtypes no longer match.
- **Boundary outcomes (`api/preflight.py`, standard library only):**
  - `Outcome(enum.IntEnum)` (`src/kelp/api/preflight.py:Outcome`): what the core does when a module's motion carries a particle to the sea surface or the bed: `CLAMP_ALIVE = 0` (held at the boundary and stays `ALIVE`), `TO_SURFACED = 1` (at the surface: becomes `SURFACED`), `TO_SETTLED = 2` (at the bed: becomes `SETTLED`), `TO_RETIRED = 3` (at either boundary: becomes `RETIRED`).
  - `Boundaries(surface=Outcome.CLAMP_ALIVE, bottom=Outcome.CLAMP_ALIVE)` (`src/kelp/api/preflight.py:Boundaries`, frozen dataclass): returned by a module's optional `boundaries()` method; both sides default to `CLAMP_ALIVE`.
- **Data types (`api/specs.py`, standard library only):**
  - `KNOWN_HOOKS = ("init_particles", "update_state", "velocity_add", "velocity_lock", "base_velocity", "vertical_velocity", "post_step", "post_resolve")`. `engine/registry.py:DRIVEN_HOOKS` is `frozenset()`, so this version of KELP drives no hook.
  - `FIELD_ROLES = ("active_stage", "passive_step")` and `FieldRequirement(stream, var, role, evaluator=None)` (frozen dataclass). No module fields are read by this version, so `required_fields()` must return an empty sequence.
  - `KernelSpec(hook, function, inputs=(), outputs=())` (frozen dataclass, data only; no per-hook flags in this version).
  - `BackwardPolicy(enum.Enum)` has members `ALLOW = "allow"`, `FREEZE_STATE = "freeze_state"`, and `REFUSE = "refuse"`. Evaluated from the configured instance via `backward_policy()`: `REFUSE` with `mode.time_dir < 0` is refused before any output, `ALLOW` and `FREEZE_STATE` are accepted, and a non-`BackwardPolicy` return value raises `TypeError`.
  - `Resources(writes=frozenset(), reads=frozenset())` (frozen dataclass): `__post_init__` converts iterables of `str` into `frozenset`s and refuses `str`, `bytes`, or any non-`str` element with `TypeError`.
- **Module ids (`api/ids.py`):**
  - `BUILTIN_MODULE_IDS` is a read-only `MappingProxyType` mapping built-in module name to id (empty in this version). Each id occupies the low 16 bits of `kelp.numerics.rng.comp_code` and is permanent once assigned (never reassigned or reused).
  - Registration and built-in loading refuse any `module_id` that is not an exact Python `int` (`type(mid) is int`; `bool`, `float`, and NumPy integers are refused, not converted), any id outside `[MODULE_ID_MIN, ID_LIMIT)` (`[32, 65536)`), any id or name colliding with another built-in or runtime module, and (for built-ins) a missing entry in `BUILTIN_MODULE_IDS` or an id differing from `BUILTIN_MODULE_IDS[name]`.

## Module registry (`engine/registry.py`)

- **Built-in table and runtime registration:**
  - `BUILTIN_MODULES: Mapping[str, str] = MappingProxyType({})` maps built-in module names to `"package.module:Class"` strings imported lazily on first use by `_load_builtin(name)`. `_load_builtin` validates the class with `_check_module_class`, verifies `cls.name == name` and `cls.module_id == _api_ids.BUILTIN_MODULE_IDS[name]` (reading `kelp.api.ids.BUILTIN_MODULE_IDS` at call time), and checks for name or id collisions with `_RUNTIME_MODULES`.
  - `register_module(cls)` validates `cls` via `_check_module_class` (missing attribute or method → `TypeError`; `name` must match `[a-z][a-z0-9_]*`, `version` must match `[A-Za-z0-9][A-Za-z0-9._+-]*` with no spaces or colons, `module_id` must be an exact Python `int` in `[32, 65536)` → `ValueError`), refuses duplicate names or ids across built-in and runtime tables, stores `cls` in `_RUNTIME_MODULES`, and returns `cls` (usable as a decorator). `known_modules()` returns the sorted names of both tables.
- **`resolve_modules(raw, facts) -> Optional[ResolvedModules]`:**
  - Handles the top-level value in strict order: `raw is None` → `None`; `raw` not a `Mapping` → `ValueError`; `raw` empty → `None`.
  - Otherwise runs every check below in order, refusing before any output with messages prefixed `modules:` or `modules.<name>:`:
    1. *Section shape:* every module key must be a `str`, and each value a `Mapping` or `None`.
    2. *Known modules* (sorted by name): an unknown name raises `ValueError` listing known modules (or `"none in this version"`); built-in classes are imported and verified via `_load_builtin`.
    3. *Per module* (sorted by name):
       - `inst = cls.parse_config(dict(entry or {}))` (a `ValueError` or `TypeError` from the module is re-raised as `ValueError("modules.<name>: ...")`; returning something that is not an instance of `cls` raises `TypeError`).
       - `canonical_config()` must return a `Mapping` (`TypeError`) with `str` keys (`ValueError`). Every nested value is checked strictly by exact type (`type(v)` in `{NoneType, bool, int, float, str, list, tuple, dict}`, finite floats, `str` dict keys): NumPy scalars (`numpy.float64`, `numpy.float32`, `numpy.int64`, `numpy.bool_`), arrays, `NaN`, and infinities are refused with `ValueError` naming `modules.<name>.<key path>` and the offending type, never converted. The validated mapping is round-tripped through `json.loads(json.dumps(dict(cfg), sort_keys=True, allow_nan=False))` so tuples become lists.
       - `properties()` is checked with `check_property_specs` (`ValueError`/`TypeError` prefixed with `modules.<name>:`).
       - `required_fields()` must be empty (`ValueError` otherwise: module fields are not read by this version of KELP).
       - `kernels()`: each item must be a `KernelSpec` (`TypeError` otherwise); unknown hook names raise `ValueError` listing `KNOWN_HOOKS`, and known hooks not in `DRIVEN_HOOKS` raise `ValueError` ("not driven by this version of KELP").
       - `rng_streams()` must return a `Mapping` (`TypeError`) of non-empty `str` stream names (`TypeError` for non-`str`, `ValueError` for empty) to unique exact Python `int` ids (`TypeError` for non-`int`, including `bool`) in `[0, 65536)` (`ValueError` for out-of-range or duplicate ids).
       - `backward_policy()` must return a `BackwardPolicy` member (`TypeError`), and `BackwardPolicy.REFUSE` with `facts.time_dir < 0` raises `ValueError`.
       - `resources()` must return a `Resources` instance (`TypeError`), and `resources.module_writes` validates writes and adds `extras.<p>` for every declared property.
       - Optional methods in `OPTIONAL_METHODS` are evaluated via `getattr` with defaults (`boundaries` → `Boundaries()`, `proposals` → `()`), then validated in this order (reading defaults if a key is absent from `optional`, writing canonicalised values back only for keys present in `optional`):
         1. `boundaries()` (`_check_boundaries`): must return a `Boundaries` (`TypeError`) whose `surface` and `bottom` fields are `Outcome` members (`TypeError`); `surface` must be in `SURFACE_OUTCOMES = (CLAMP_ALIVE, TO_SURFACED, TO_RETIRED)` and `bottom` in `BOTTOM_OUTCOMES = (CLAMP_ALIVE, TO_SETTLED, TO_RETIRED)` (`ValueError` listing the valid lower-case names); **bidirectional resource coupling** (`ValueError`): a non-default (`!= CLAMP_ALIVE`) `surface` outcome requires `"boundary.surface"` in `resources().writes`, and writing `"boundary.surface"` requires a non-default `surface` outcome; likewise for `bottom` and `"boundary.bottom"`.
         2. `proposals()` (`_check_proposals`): must return a `tuple` or `list` (`TypeError`) of 2-tuples `(status, reason)` of integers (`numbers.Integral`, refusing `bool`/`np.bool_`, accepting `IntEnum` members; `TypeError` for wrong item shape or element type); each status must be in `PROPOSABLE = (ALIVE=1, BEACHED=2, OUTSIDE=3, SURFACED=6, SETTLED=7, RETIRED=8)` (`EXPIRED` belongs to `time.max_age_days`; `NOT_RELEASED` and `NO_CHANGE` cannot be proposed; `ValueError`) and each reason in `0–4` (`_PROPOSABLE_REASONS`, the reasons written by this version; `ValueError`); **bidirectional resource coupling** (`ValueError`): non-empty proposals require `"status.proposal"` in `resources().writes`, and writing `"status.proposal"` requires non-empty proposals. Canonicalised to the sorted tuple of unique `(int, int)` pairs.
    4. *Across modules:* `resources.check_writers_and_reads`, `resources.order_modules`, and `check_property_specs` over the combined properties.
    5. *Capabilities:* `capabilities.check_capabilities(facts, names)`.
    6. *Pair rules:* `resources.check_pair_rules(all_writes, facts)`.
    7. *Result:* `ResolvedModules(modules, properties, record, attribute, facts, declared, needs_reasons)` where `modules` is a tuple of `ResolvedModule` in run order (with read-only `MappingProxyType` views for `rng_streams` and `optional`), `properties` is the sorted combined `PropertySpec` tuple (never containing `wet_streak`), `record` is `{name: {"config": ..., "id": ..., "version": ...}}` keyed in sorted name order, `attribute` is `"<name>:<version> ..."` joined by spaces in run order, `declared` is `declared_codes(facts.max_age, extra_statuses, extra_reasons)` (collecting the status of every non-default boundary outcome and every proposal, and every proposed reason across all modules), and `needs_reasons: bool` is `True` when any module states a non-default boundary outcome, has non-empty proposals, or declares a kernel whose `inputs` intersect `REASON_INPUTS = frozenset({"reason0", "reason"})`.
- **`resolve_config(config) -> Optional[ResolvedModules]`:** applies the same `None` → `Mapping` → empty check on `config.modules` (so an empty section returns `None` without calling `run_facts`) and delegates to `resolve_modules(raw, capabilities.run_facts(config))`.
- **`info_lines(resolved) -> List[str]`:** formats the `Modules:` block for `kelp info`, showing the run order on the first line followed by one block per module in run order (`<name> <version> (id <id>)`, `properties`, `writes`, `reads`, `backward`, `capability: allowed (row <row_id>)`, plus `outcomes: surface <name>, bottom <name>` only when `boundaries != Boundaries()`, and `proposals: <status>/<reason>, ...` using `status_to_string`/`failure_reason_to_string` only when non-empty), with sorted lists and `"none"` when empty. At the end of the block, appends `statuses: <space-separated names>` only when `resolved.declared.statuses` contains a module status (6–8), and `failure reasons: tracked (the modules need them)` only when `resolved.needs_reasons` is true.

## Resources (`engine/resources.py`)

Imports only the standard library.

- **Vocabulary (`RESOURCE_DOCS` maps every named resource to its description):**
  - `SINGLE_WRITER` (at most one writer per run): `velocity.base`, `velocity.lock`, `boundary.surface`, `boundary.bottom`, `status.initial` (the initial status and reason of a particle), `diffusion.kh_scale`.
  - `MULTI_WRITER` (any number of writers; combined by the core): `velocity.add`, `velocity.vertical`, `status.proposal`. Multiple writers of `velocity.vertical` are accepted in this version.
  - Property resources (`PROPERTY_PREFIX = "extras."`): each declared property `p` defines a single-writer resource `extras.<p>`. `CORE_PROPERTIES = frozenset({"wet_streak"})` is readable as `extras.wet_streak` and never writable by a module.
- **Writer and reader checks:**
  - `module_writes(name, resources, property_names)` refuses unknown resource names (listing the vocabulary), writes to core properties, and writes to `extras.<p>` that the module does not declare; it implicitly adds `extras.<p>` for every property declared by the module (explicitly listing own properties in `writes` is allowed).
  - `check_writers_and_reads(writes, reads)` refuses a second writer of any single-writer resource or property (naming the conflicting modules sorted by name), an unknown resource in `reads`, or a read of `extras.<p>` that is neither a core property nor declared by an active module.
- **Run order and cycle refusal (`order_modules`):**
  - Adds directed edges `writer -> reader` for single-writer resources (properties included) where `writer != reader`. Multi-writer resources and self-reads add no edge. Distinct `(writer, reader)` pairs are collected in a set before computing in-degrees so a module reading multiple resources from one writer creates only one edge.
  - Orders modules with Kahn's algorithm backed by a min-heap on module names, so ties break deterministically by name and never by YAML order.
  - If a cycle prevents ordering every module, iterative Tarjan's algorithm finds every strongly connected component with more than one module and `ValueError` names only the sorted cycle members (never downstream modules outside a cycle).
- **Pair rules (`PAIR_RULES`, `matching_pair_rules`, `check_pair_rules`):**
  - A `PairRule(rule_id, first, second, reason)` pairs two selectors from `ModuleSel(name)` (active module), `WriterSel(resource)` (active module writing that resource), and `FactSel(fact, values)` (`getattr(facts, fact) in values`).
  - Allowed pairings are module-or-writer with module-or-writer (must match two *different* active modules) and module-or-writer with a `FactSel` (in either position; two `FactSel` selectors are refused as a capability row).
  - `PAIR_RULES` is read at call time. `check_pair_rules` raises `ValueError` for the first matching rule in table order. The initial rule is `lock_combined` (`WriterSel("velocity.lock")` with `FactSel("composition", ("combined",))`).

## Capabilities (`engine/capabilities.py`)

Imports only the standard library and `kelp.core.config.resolve_composition`.

- **`RunFacts` and `run_facts(config)`:** `RunFacts(backend, mesh, vertical, integrator, diffusion, composition, time_dir, max_age=False)` records the run parameters checked by capability and pair rules, with `describe()` formatting the first five fields for error messages (`max_age` is omitted from `describe()`). `run_facts` reads `config` by duck-typing:
  - `backend = "numba"`;
  - `mesh = config.mesh.type`, splitting `"nemo"` into `"nemo_cgrid"` (`nemo_grid == "cgrid"`) and `"nemo_tpoint"`;
  - `vertical = "2d"` when `not config.mode.Fdrift3D`, `"sigma"` for `fesomc` in 3-D, and `"z_level"` otherwise;
  - `integrator = config.numerics.integrator`;
  - `diffusion = "off"` (`composition = None`) when diffusion is disabled, otherwise `diff_cfg.scheme` with `composition = resolve_composition(diff_cfg, integrator)` — catching `NotImplementedError` and mapping it to `composition = None` so a capability row (such as `rk45`) can decide first with `ValueError`, while the run's own `NotImplementedError` still runs before any output for unsupported combinations;
  - `time_dir = float(config.mode.time_dir)`;
  - `max_age = getattr(getattr(config, "time", None), "max_age_days", None) is not None` (defaults to `False` when `config` has no `time` attribute or `max_age_days` is `None`).
- **Matrix rows (`ROWS`) and verdicts:** each `CapabilityRow(row_id, backend, mesh, vertical, integrator, diffusion, module, allowed, reason)` treats `"*"` as matching any value, and **the first matching row decides** (`verdict`, raising `ValueError` if a custom table has no match). In this version every row has `module="*"`:
  1. `rk45` — `numba`, `rk45` → disallowed;
  2. `nemo_cgrid_3d` — `numba`, `nemo_cgrid`, `z_level` → disallowed;
  3. `fesomc_sigma` — `numba`, `fesomc`, `sigma` → disallowed;
  4. `default` — any → allowed.
  No row refuses HEALPix. `check_capabilities(facts, module_names, rows=None)` evaluates modules in sorted name order, raising `ValueError` for the first disallowed module (naming the module, `facts.describe()`, the row id, and the reason) and returning `{name: row}` otherwise.
- **Generated documentation table (`render_markdown`):** renders `ROWS` as the Markdown table embedded between markers in [../architecture.md](../architecture.md), pinned against the code by `tests/test_engine_capabilities.py::test_docs_table_is_rendered`.
