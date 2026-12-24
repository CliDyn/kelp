# Developer notes — index

Level 1 of the developer guide. `CLAUDE.md` (level 0) is read in every session;
this index and the notes files (level 2) are read on demand:

- **before changing code or tests of a module** — read its entry below, then every
  notes file the entry names, then search for every other mention (the `grep`
  below);
- **during a run**, when a fine detail of a module matters (a default, a fail-fast,
  a metadata attribute, a known trap).

The notes files are the module notes of `CLAUDE.md` as of v1.0.0, moved verbatim.
They refer to each other: a module's contract is sometimes written down under
another module's heading. Each entry below names the module's own notes file and
the main other places. To find every mention of a module or a function, search
the notes: `grep -n '<module or function name>' docs/dev/*.md`.
The topic documentation for users is one level up, in `docs/` (entry point
[../architecture.md](../architecture.md)).

## Notes files

| file | modules |
|---|---|
| [config.md](config.md) | `core/config.py`; also the grid-hash cell rule and the exact nearest-node guard (internals of `core/mesh.py` and the fused kernels) and `core/shared_fields.py` |
| [mesh.md](mesh.md) | `core/geometry.py`, `core/mesh.py` |
| [core.md](core.md) | `core/particles.py`, `core/properties.py`, `core/release.py`, `core/particles_gen.py`, `core/io.py`, `core/rotation.py`, `core/side_grid.py` |
| [engine.md](engine.md) | `engine/status.py`, `engine/coast.py`, `engine/registry.py`, `engine/resources.py`, `engine/capabilities.py`, `engine/solar_time.py`, `engine/preflight.py`, `engine/column.py`, `engine/streams.py`, `engine/units.py`, `engine/velocity_terms.py`, `engine/primary_cadence.py`, `engine/primary_ice.py`, `api/` (`__init__.py`, `ids.py`, `specs.py`, `preflight.py`, `module.py`, `seawater.py`), `modules/buoyancy.py`, `modules/dvm.py`, `modules/sea_ice.py`, `modules/windage.py`, `modules/stokes.py`, `modules/oil.py`, `modules/bgc_traits.py`, `modules/biofouling.py`, `modules/regulated_sinking.py`, `modules/iceberg.py` |
| [backends.md](backends.md) | `api/ops.py`, `backends/numba/ops_numba.py`, `backends/numba/fingerprint.py`, `backends/numba/driver_gen.py`, `backends/numba/hook_drivers.py`, `backends/numba/rk_driver.py` |
| [writers.md](writers.md) | `writers.py` |
| [numerics.md](numerics.md) | `numerics/interpolate.py`, `numerics/column_mean.py`, `numerics/vertical_uv.py`, `numerics/vertical.py`, `numerics/vertical_sigma.py`, `numerics/rng.py`, `numerics/diffusion.py`, `numerics/az_substeps.py`, `numerics/beaching.py`, `numerics/sampling.py`, `numerics/stream_sampling.py`, `numerics/side_velocity.py`, `numerics/ice_drift.py` (masked interpolation, end-of-step evaluation), `w_reconstruct.py`, `w_reconstruct_healpix.py` |
| [integrators.md](integrators.md) | `numerics/integrators.py`, `numerics/temporal_reconstruct.py`, `backends/numba/rk_driver.py`; the 3-D step of `numerics/side_velocity.py`; the ice step of `numerics/ice_drift.py` |
| [tracking.md](tracking.md) | `tracking.py`, `side_checks.py`, `resume.py`, `cli/main.py` |
| [readers.md](readers.md) | `readers/` |
| [visualization.md](visualization.md) | `visualization/` |
| [statistics.md](statistics.md) | `statistics/` (in-run statistics) |

## Modules

Paths are below `src/kelp/`.

### api/

- **`api/__init__.py`** — public surface a physics module is written against:
  re-exports `Module`, `Observer`, `REQUIRED_ATTRIBUTES`, `REQUIRED_METHODS`,
  `BUILTIN_MODULE_IDS`, `KNOWN_HOOKS`, `HOOK_INPUTS`, `FIELD_ROLES`,
  `FieldRequirement`, `KernelSpec`, `BackwardPolicy`, `Resources`, `RunShape`,
  `Boundaries`, `Outcome`, `RunSubsteps`, `SubstepGuard`, `OuterGuard`,
  `Preflight`, `PreflightContext`, `PropertySpec`, `ParticleStatus`,
  `StatusReason`, `FailureReason`, the five public status sets
  (`MOBILE_STATUSES`, `COLUMN_STATUSES`, `COASTAL_STATUSES`,
  `IMMOBILE_STATUSES`, `TERMINAL_STATUSES`), `in_set`, `MODULE_ID_MIN`, and
  `comp_code` (`ops` is a submodule, not re-exported). Imports only the
  standard library, NumPy, and those core/rng sources (`numerics.rng` loads
  Numba when installed). Notes: [engine.md](engine.md).
- **`api/ids.py`** — read-only `BUILTIN_MODULE_IDS` mapping built-in module
  names to permanent 16-bit module ids (`{"buoyancy": 32, "dvm": 33, "sea_ice": 34, "windage": 35, "stokes": 36, "oil": 37, "bgc_traits": 38, "biofouling": 39, "regulated_sinking": 40, "iceberg": 41}`);
  standard library only. Notes: [engine.md](engine.md).
- **`api/specs.py`** — plain frozen data types (`FieldRequirement` incl. `depth_from`, `offset_const`, `cadence_key`, and primary evaluators `column_anomaly`, `column_mean`, `column_at`, `column_top`,
  `KernelSpec` with `needs_geo_pos: bool = False`, `write_when: Tuple[Tuple[str, str], ...] = ()`, `statuses=("ALIVE",)`, and `vel_lock_kind=None`, `Resources`, `RunShape(vertical, sigma_layer=None, sigma_mean=False, uv_vertical="layer")`),
  `BackwardPolicy` enum (`allow`, `freeze_state`, `refuse`), and vocabularies
  `KNOWN_HOOKS`, `HOOK_INPUTS` (with `lon_geo`, `lat_geo`, and `n_j2000` on
  `vertical_velocity`, `lon_geo`, `lat_geo`, `ice_*`, `coastal`, `depth_nn`,
  `cal_*`, `u_start`, `v_start`, `eta_nn`, `held`, and `slid` on `post_step`, and the
  ten stage/field inputs incl. `lock_thick`, `lock_thick_ok` on
  `velocity_lock`), and `FIELD_ROLES`; standard library only. Notes:
  [engine.md](engine.md).
- **`api/preflight.py`** — `Outcome` (`CLAMP_ALIVE`, `TO_SURFACED`,
  `TO_SETTLED`, `TO_RETIRED`), frozen `Boundaries(surface, bottom)`, and
  preflight types (`RunSubsteps`, `SubstepGuard`, `OuterGuard`, `Preflight`,
  `PreflightContext` incl. `ts_convention`, `release_z`,
  `statistics_weights()`, `field_units`, `field_has_depth`, `mesh_cut`,
  `beaching_enabled`, `z_levels_full`, `bed_stepped`, and `mesh_share()`);
  imports only the standard library and NumPy. Notes:
  [engine.md](engine.md).
- **`api/module.py`** — `Module` (incl. optional `for_run(shape)`, `preflight`,
  `attributes`, `reads_ts_convention`, `refuses_resuspension`,
  `backward_refusal`, `leg_summary`, and `PATH_KEYS`) and `Observer` structural
  protocols, plus `REQUIRED_ATTRIBUTES` and `REQUIRED_METHODS`. Notes:
  [engine.md](engine.md).
- **`api/ops.py`** — scalar math and counter-based RNG operations a module
  kernel is written with (`MATH_NAMES`, `RNG_NAMES`, `KERNEL_NAMES`); Python
  reference bodies, standard library only; never imports `kelp.backends` and is
  not re-exported from `kelp.api`. Notes: [backends.md](backends.md).
- **`api/seawater.py`** — shared seawater kernel library (TEOS-10 75-term
  specific-volume and potential-enthalpy polynomials shared with
  `statistics/eos.py`, Sharqawy viscosity, `state`, `ts_valid`, `excess_density`,
  `d_equi`, `csf`, nine published settling laws `w_<law>`, `KERNEL_NAMES`,
  `KERNEL_CONSTANTS`, and host-only `temp_offset` / `TEMP_KELVIN` /
  `TEMP_CELSIUS`); imports only `kelp.api.ops` and is enrolled in
  `tests/test_physics_ast.py`. Trap: editing the polynomials requires wiping
  `src/**/__pycache__` and `NUMBA_CACHE_DIR` because `statistics/eos.py`'s
  cached kernels inline them. Notes: [engine.md](engine.md).

### backends/

- **`backends/numba/ops_numba.py`** — Numba implementations of `kelp.api.ops`
  (`OVERLOADED`, `UNFUSED`, unfused `noinline` `optnone` C-library wrappers for
  `sin`/`cos`/`pow`, `cbrt` intrinsic, counter-based draws matching the core
  diffusion/beaching kernels, `register_physics_modules`,
  `forget_compiled_physics`, `fingerprint_roots`, and `fingerprint_code_roots`);
  imported only when a driver of module kernels is rendered or built. Notes:
  [backends.md](backends.md).
- **`backends/numba/fingerprint.py`** — in-memory code walk and fingerprinting
  (`STOP_PACKAGES`, `CodeWalk`, `walk`, `walk_for_driver`,
  `fingerprint_from_walk`, `fingerprint`): hashes code objects, globals,
  attributes, closures, fixed `ops_numba` roots, template roots, and library
  versions from memory without reading `.py` files; refuses unsupported values
  (incl. structured/void/object dtypes), foreign Numba registrations, and
  non-`kelp.` Numba dispatchers. Notes: [backends.md](backends.md).
- **`backends/numba/driver_gen.py`** — generated compiled drivers for module
  kernels (`bind_kernel`, `render_sum_driver`, `render_call`, `kernel_closure`,
  `fingerprint`, `resolve_generated_dir`, `generated_dir`, `build`,
  `clean_generated`, `before_compile`, `SumDriver`, `SumLayout`, `BoundKernel`,
  `Generated`, `RUN_FOLDER_NAME`); beside-the-run folder chain (never the home
  folder), atomic create-if-absent, separate `.used` stamp, pre-compile
  re-walk/reset, explicit cleanup only. Notes: [backends.md](backends.md).
- **`backends/numba/hook_drivers.py`** — generated drivers for the seven driven
  hooks (`INT64_GUARD`, `TEMPLATE_ROOTS`, `HookLayout`, `check_int64_flags`,
  `int64_refused`, `constant_key`, `field_key`,
  `field_ok_key`, `layout_of`, `render_init_driver`, `render_column_driver`,
  `render_post_driver`, `render_update_driver`, `render_add_driver`,
  `render_lock_driver`, `render_field_lock_driver`, `render_resolve_driver`,
  `InitDriver`, `ColumnDriver`, `PostDriver`, `UpdateDriver`, `AddDriver`,
  `LockDriver`, `FieldLockDriver`, `ResolveDriver`):
  per-particle `init_particles` passes (with conditional `status_kernel` for
  `status.initial`), Stage-2 `update_state` passes (with
  `statuses` masks, `write_when` masks, and per-step `stored` flags for
  `restart=False` properties), the sub-stepped vertical column step (`A_z` kick
  + `vertical_velocity` terms + strict boundary outcomes, with conditional
  `n_j` solar time and `lon_geo`/`lat_geo` geographic arrays rendered only when
  read), `post_step` status proposals with property writes (cast to the
  property dtype, under a `mask.<name>` output when `write_when` gives one;
  calendar scalars and write arrays rendered only when used, so the older
  drivers keep their text), `velocity_add` drivers, the `velocity_lock` driver
  (returning `(alpha, kh_scale)` per particle), and the `post_resolve` driver
  (post-resolution property writes with pre-activation baseline inputs).
  Notes: [backends.md](backends.md).
- **`backends/numba/rk_driver.py`** — the generic RK driver (`generic_step`,
  `DEFAULT_BLOCK`, `FAMILIES`): one integrator step with `velocity_add` terms
  and/or `velocity_lock` (`LockTerms`) on a `VelocityTerms` object (read by
  attribute, `kelp.engine` never imported): the fused twin of each family of
  `FUSED_TWIN_FAMILIES` in blocks of particle slots (ocean, terms, optional
  lock pass and 3-D `W` zeroing, combine, final, and optional `_hold_block`
  passes repeating the reference kernel's expressions, bit for bit with zero
  terms and unlocked particles), the unfused function with the terms (and
  `_LockHooks` when locked) as hooks, refusals for the other families.
  Imported only by `numerics/integrators.py:_run_generic`. Notes:
  [integrators.md](integrators.md), [backends.md](backends.md).

### core/

- **`core/config.py`** — YAML → `AppConfig` (sections `mode`, `numerics`, `mesh`,
  `data`, `time`, plus optional `statistics` and `modules`), validated at load;
  unknown keys at the top level and in the five required sections have no effect and are
  listed in one warning (`unknown_keys`), while
  `statistics` is strict and `modules` is validated by `engine/registry.py`
  (imported lazily only when non-empty). Also defines `resolve_composition`
  (moved verbatim from `tracking.py`, where `_resolve_composition` delegates to
  it). Several keys reach far beyond parsing: the grid-hash cell rule and the
  exact nearest-node guard are applied by `run_tracking`, so a driver that calls
  `load_mesh` directly applies them itself. Notes: [config.md](config.md).
- **`core/geometry.py`** — constants and spherical helpers. `METERS_PER_DEG_LAT =
  111120.0` (Parcels' convention, deliberately not Fortran's 111 300);
  `great_circle_distance` is the spherical law of cosines, not Vincenty. Notes:
  [mesh.md](mesh.md).
- **`core/mesh.py`** — the `Mesh` dataclass (`elem_nodes` 0-based and −1-padded,
  `depth` positive down), the grid-hash nearest-node search (KD-tree built lazily),
  containment and vertex weights, lazy caches (areas, coastal flags, neighbours),
  the edge walk. Traps: `build_node_to_elems(n_nodes, elem_nodes)` takes `n_nodes`
  first; `_grid_hash_nearest_exact` is inlined into the fused kernels of
  `integrators.py`, and Numba invalidates only on the caller's file — wipe
  `src/**/__pycache__` after editing `mesh.py`. Notes: [mesh.md](mesh.md); the cell
  rule and the exact guard in [config.md](config.md) (`MeshConfig.grid_hash_cell_rule`,
  `MeshConfig.exact_nearest`); the in-kernel exact search as the fused kernels use it
  in [integrators.md](integrators.md); the local projection, the vertex weights and
  the seam-safe projection origin as the interpolators use them in
  [numerics.md](numerics.md).
- **`core/particles.py`** — `ParticleState` (immutable: `.replace()` and
  `.with_extras()` return a new state), `ParticleStatus` (ALIVE, BEACHED,
  OUTSIDE, NOT_RELEASED, EXPIRED from `time.max_age_days`, plus SURFACED=6,
  SETTLED=7, RETIRED=8 declared only in a run whose modules state an outcome or
  a proposal that produces them, emitted by the vertical column step when
  absorbing outcomes fire), status sets (`MOBILE_STATUSES`, `COLUMN_STATUSES`,
  `COASTAL_STATUSES`, `IMMOBILE_STATUSES`, `TERMINAL_STATUSES`,
  `MODULE_STATUSES`) and `in_set`,
  `StatusReason` (0–4 plus codes 5–12 declared when proposed or initialised by a
  run's modules, such as `ICE_ABSENT` = 5, `MELTED` = 6, `LANDFAST` = 9,
  `GROUNDED` = 10, `FROZEN_IN` = 11, and `ICEBERG` = 12; `FailureReason` kept as an alias for the same class). A new optional per-particle array goes into
  `_OPTIONAL_ARRAYS`; per-particle properties live in `extras` (`Extras`
  mapping, carried by `replace`/`subset`/`snapshot`); split a state with
  `.subset()`, never field by field. Notes: [core.md](core.md); declared codes
  and the status resolver in [engine.md](engine.md).
- **`core/properties.py`** — per-particle properties: `PropertySpec` (with
  `to_write: bool = True`, `scope: str = "record"`, `flags`, `comment`,
  `restart`, `initial_from`, and `reset: bool = False`), `Extras`
  (read-only sorted mapping of property name to `(P,)` array), `WET_STREAK`
  (`to_write=False`), `check_property_specs`, `written_properties`,
  `trajectory_properties`, `build_extras`, `reset_values`, `restart_variable`. Imports only the
  standard library and NumPy; vector properties (`shape_tail != ()`) are not
  supported yet. Notes: [core.md](core.md); trajectory output and restart
  persistence in [writers.md](writers.md); `run_single_realization(...,
  properties=..., modules=...)` and `wet_streak` carry in
  [tracking.md](tracking.md).
- **`core/particles_gen.py`** — seeding: a regular grid over the mesh, or a
  metric-scaled circle around a point; raises when no candidate lies inside the
  mesh. Notes: [core.md](core.md); the grid-hash cell pin that survives search
  rebuilds: [mesh.md](mesh.md) (the filter builds the search only when the mesh has
  none, and keeps an existing one).
- **`core/release.py`** — delayed and staggered release: particles are allocated
  up front as `NOT_RELEASED` and frozen until their release step; output masking
  of dormant particles and inactive velocities. The trivial schedule returns a
  plain state (byte-identical runs). Also the pure rules of the maximum age
  (`resolve_max_age_steps`, `expire_aged` at the start of a step, the record mask
  `expired_hidden`) and of the release dates (`release_clock_origin`,
  `release_date_offsets`, `release_schedule_rows`), `read_seed_column` (1-based
  extra float64 columns for module `seed_column_<k>` inputs), and the
  shard-offset rule `resolve_particle_offset` (a pulsed release with any shard
  header or offset is refused). Trap: code 5 must never occur without the key — every statistics
  branch tests it unconditionally. Notes: [core.md](core.md); the pulse, date and
  age keys in [config.md](config.md) (`TimeConfig`); the call sites in
  [tracking.md](tracking.md); the seed-file header `# kelp particle_offset N`
  and its checks in [numerics.md](numerics.md) (diffusion, "Shards").
- **`core/io.py`** — `VelocityField` (u/v on elements or nodes, `w` positive down
  at interfaces, optional Kh, Az and sampled scalars; `uv_vertical`, the vertical
  placement of u/v, checked against the shapes) and `LazyLerpField`, which
  blends a field between two snapshots only when it is first read. Notes:
  [core.md](core.md); the cost of the eager blend it replaced: [tracking.md](tracking.md)
  (temporal-interp mode).
- **`core/rotation.py`** — Euler rotated-frame primitives (`v_rot = R @ v_geo`;
  `"fesom2"` = (50, 15, −90)); plain numpy, run once per mesh load or snapshot,
  never in particle loops. Notes: [core.md](core.md); how tracking uses the frame:
  [tracking.md](tracking.md).
- **`core/shared_fields.py`** — node-shared snapshot cache: one process reads and
  publishes each snapshot, sibling shard processes map the same bytes read-only;
  any error falls back to local reads. Notes: only in [config.md](config.md),
  bullet `NumericsConfig.shared_fields_dir`.
- **`core/side_grid.py`** — quadrilateral cells with normal velocities on their
  sides (Arakawa C-grid): `SideGrid` (hung on `Mesh.sides`), `ZLevelSides`,
  side slot constants `W, E, S, N`, and `check_side_grid` (validates corner
  matching, opposite outward signs, dry-side rules and vertical thicknesses at
  load). Notes: [core.md](core.md); reader guide [../writing_a_cgrid_reader.md](../writing_a_cgrid_reader.md).

### engine/

- **`engine/status.py`** — the declared status and reason codes of a run
  (`DeclaredCodes`, `declared_codes`: statuses 1–4 plus 5 with
  `time.max_age_days`, reasons 0–4, plus extras from a run's modules) and the
  per-step status resolver (`NO_CHANGE`, `RANK`, `IGNORE_PROPOSALS`,
  `StatusProposal`, `resolve`, `resolve_state`), called once per step after the
  beaching hook with the hook's outcome as its base and the proposals of the
  vertical column step and any `post_step` kernels. Imports only the standard
  library, NumPy, and `core/particles.py`; `engine/__init__.py` imports
  nothing. Notes: [engine.md](engine.md); loop call in
  [tracking.md](tracking.md); `failures` reason coordinate in
  [statistics.md](statistics.md).
- **`engine/coast.py`** — icebergs at a coast or an ice shelf
  (`shelf_elements`, `slide_along_edge`, `hold_at_coast`): detects elements under
  an ice shelf (`elem_ulevels > 1` or vertex `node_first_layer > 0`) and lets
  drifting icebergs (`SURFACED` / `ICEBERG`) whose step failed at a coast or
  arrived under a shelf slide along the edge from their step-start position
  (`slid = 1`), or holds them there where no motion is left (`held = 1`; while
  turning icebergs released under a shelf `OUTSIDE` / `OUT_OF_BOUNDS` in their
  first step). Called in `tracking.py` directly after `_step_mobile` only when
  `ICEBERG` is declared. Notes: [engine.md](engine.md), [tracking.md](tracking.md).
- **`engine/resources.py`** — module resource vocabulary (`SINGLE_WRITER`,
  `MULTI_WRITER`, `RESOURCE_DOCS`, `CORE_PROPERTIES`, `extras.<property>`),
  writer/reader checks (`module_writes`, `check_writers_and_reads`),
  topological run order (`order_modules`, ties by name, Tarjan cycle members),
  and data-driven pair rules (`PairRule`, `ModuleSel`, `WriterSel`, `FactSel`,
  `PAIR_RULES`, `check_pair_rules`). Standard library only. Notes:
  [engine.md](engine.md).
- **`engine/capabilities.py`** — capability matrix of physics modules:
  `RunFacts` (incl. `max_age`, `sample_vars`, `aux_streams`, `sigma_mean`, and `sample_interp`), `run_facts` (maps unsupported diffusion
  compositions to `None`), `CapabilityRow`, `ROWS` (first match decides),
  `verdict`, `check_capabilities`, and `render_markdown` (generates the table in
  [../architecture.md](../architecture.md)). Imports only the standard library
  and `core/config.py:resolve_composition`. Notes: [engine.md](engine.md).
- **`engine/registry.py`** — built-in module table (`BUILTIN_MODULES`:
  `buoyancy`, `dvm`, `sea_ice`, `windage`, `stokes`, `bgc_traits`, `oil`, `biofouling`, `regulated_sinking`, `iceberg`, lazy import via `_load_builtin`), runtime registration
  (`register_module`, `known_modules`; reserves `"column"` and `"column_*"`),
  `resolve_module_paths` (resolves `PATH_KEYS` in `load_config`),
  per-run shape application (`_apply_for_run`, `_canonical_text`: calls optional
  `for_run(RunShape)` right after parsing and canonical config, requiring the
  exact class and unchanged canonical JSON),
  driven hooks (`DRIVEN_HOOKS = {"init_particles", "update_state",
  "velocity_add", "velocity_lock", "vertical_velocity", "post_step",
  "post_resolve"}`), `VELOCITY_WRITER_HOOKS`,
  `POST_STEP_OUTPUTS`, `column_active` / `column_active_config`,
  full section resolution (`resolve_modules`, `resolve_config` incl. `_check_resuspension` →
  `ResolvedModules` with run order, kernels, properties, canonical JSON record,
  trajectory attribute, `declared` codes, `needs_reasons`, `primary_mask`,
  `ice_source`, `stream_fields`, `velocity_writers`, `lock_writer`, `field_lock`, `initial`,
  `frozen_backward`, `primary_cadence`, `primary_cadence_keys`, `column_fields`),
  written-property rules (record-scope float or integer dtypes with netCDF
  fills, trajectory-scope summaries in any property dtype, `restart=False`
  diagnostic rules — pattern 1 via `update_state` and pattern 2 via `post_resolve` —
  no clash with `mode.sample_vars`), kernel
  input/output (incl. `const_int.<name>`), `int64` inputs/outputs (`_check_int64_writers`), amended `status.initial` init rule, `field.<v>`/`field_ok.<v>`, `statuses`, `vel_lock_kind` (`"state"` and `"field"`), and `needs_geo_pos` checks (property inputs of the kernel dtypes, `post_step` and `post_resolve` writes
  under `KernelSpec.write_when` masks, the sea-ice inputs), backward absorbing-outcome and
  status-proposal refusals (`backward_refusal()` first when set, `backward_proposals()` exempts pairs), the 2-D `post_step` rule (no
  `z_top`, `z_bot`, `z`; `SURFACED` proposals allowed when `status.initial` or `velocity.lock` is held, and `SETTLED` needs no depth in 2-D when every `SETTLED` proposal is `GROUNDED`), reasons 0-12 on proposals and `status.initial`, `_check_coast_hold` (`elem_search: walk` refused with `ICEBERG`), optional method defaults (`OPTIONAL_METHODS`:
  `boundaries`, `proposals`, `backward_proposals`, `initial_pairs`, `capability_name`, `reads_ts_convention`, `refuses_resuspension`, `backward_refusal`) with validation and resource coupling, and
  `info_lines` for `kelp info` (including `output:` for written record properties
  and `per trajectory:` for trajectory-scope summaries). Imports only the standard library, NumPy,
  `api/`, `core/properties.py`, `core/particles.py`, `engine/resources.py`,
  `engine/capabilities.py`, and `engine/status.py`. Notes: [engine.md](engine.md);
  run setup in [tracking.md](tracking.md).
- **`engine/solar_time.py`** — host solar time argument
  `n = JD(UT) - 2451545.0` (`CALENDAR_MAPPINGS`, `calendar_mapping`,
  `days_since_j2000`; and `calendar_md`, the in-calendar date of the `post_step`
  inputs `cal_md0`, `cal_md`, `cal_dyear`): maps run-clock seconds since a `"seconds since ..."`
  epoch on supported CF calendars (`standard`/`gregorian`/`proleptic_gregorian`,
  `noleap`/`365_day`, `360_day`/`all_leap`/`366_day`) to Gregorian UT instants
  with exact second-count division; refuses unsupported calendars and
  non-second units. Imports NumPy and the standard library at top level and
  `cftime` lazily inside functions; imports nothing from `kelp`. Notes:
  [engine.md](engine.md).
- **`engine/preflight.py`** — data-aware preflight of resolved physics modules
  (`ColumnPlan`, `CORE_ATTRIBUTES`, `run_folder_of`,
  `resolve_generated_dir`, `dz_min`, `preflight_clock`,
  `primary_depths`, `build_context`, `preflight_modules`, `preflight_realizations`, `preflight_lines`,
  `realization_lines`, `check_preflighted`):
  computes `N_sub`, evaluates guards and the first-record `A_z` curvature bound,
  enforces the core calendar/epoch check (and `Solar time:` line) for running
  `vertical_velocity` terms reading `n_j2000` and for `post_step` kernels reading
  the calendar inputs,
  validates module constants (incl. integral `const_int.<name>` within `2**53`) and global attributes, binds `field_units` and `field_has_depth`, renders and walks drivers
  without writing files, and refuses unpreflighted direct-API modules. Imports
  `kelp.backends` lazily inside functions only. Notes: [engine.md](engine.md);
  run and `kelp info` integration in [tracking.md](tracking.md).
- **`engine/column.py`** — runtime execution of the `init_particles` passes
  (including `status.initial` and host `int64` checks/casts), Stage 2 (`UpdateStep`, `make_update_step`),
  Stage 3 velocity lock (`LockStep`, `make_lock_step`, `FieldLock`, `make_field_lock`), the vertical column
  step, `post_step` (`PostStep`, `make_post_step`), and `post_resolve`
  (`ResolveStep`, `make_resolve_step`): `build_drivers`, `InitStep`,
  `UpdateStep`, `LockStep`, `FieldLock`, `ColumnStep`, `PostStep`, `ResolveStep`,
  `hand_over_kick`, `make_steps`, `make_update_step`, `make_lock_step`,
  `make_field_lock`, `make_post_step`, `make_resolve_step`, `make_add_drivers`, `run_constants`,
  `kernel_seeds`, `run_outcomes`: writes driver files after all refusals, hands
  the `A_z` kick out of the integrator step functions when active, passes held
  passive stream samples into Stage-2 `update_state`, `vertical_velocity`, and
  `post_step`, evaluates `velocity_lock` (`alpha`, `kh_scale`) before Stage 3,
  forms per-sub-step `n_j2000` (from `epoch`) and un-rotated `lon_geo`/`lat_geo`
  only when a term reads them, updates `ALIVE` depths (and `SETTLED` depths on
  sigma meshes) with boundary outcomes, monitors reached `A_z` records against
  the curvature bound, runs `post_step` kernels after the periodic fold and
  beaching hook in 2-D and 3-D, and runs `post_resolve` kernels after
  `resolve_state` with pre-activation baseline inputs and end-of-step ice
  samples. Imports `kelp.backends` and `kelp.numerics.integrators` lazily
  inside functions/classes. Notes: [engine.md](engine.md),
  [integrators.md](integrators.md), [tracking.md](tracking.md).
- **`engine/streams.py`** — auxiliary streams on the run clock (`PlacedAxis`,
  `StreamClock`, `StreamPlan`, `STAGE_C`, `calendar_class`, `place_stream`,
  `stream_records`, `stage_times`, `stage_ages`, `planned_steps`,
  `planned_sample_times`, `check_coverage`, `check_mean_stamps`,
  `check_cadence`, `records_bound`, `resolve_streams`, `stream_field_infos`,
  `stream_attributes`, `info_lines`): places every configured stream's decoded
  instants on the primary clock, enforces CF calendar classes, closed-span
  coverage, mean regularity, and cadence limits on unshifted source stamps,
  plans resident records and read-ahead bounds, and builds `kelp info` lines
  and `aux_stream_*` trajectory attributes. Trap: `planned_steps` imports
  `kelp.tracking` lazily (one `EXCEPTIONS` entry of
  `tests/test_import_boundaries.py`), so runs without streams never import
  `engine/streams.py`. Notes: [engine.md](engine.md); user guide
  [../aux_streams.md](../aux_streams.md).
- **`engine/units.py`** — auxiliary-stream units table and check
  (`UNIT_CLASSES` for `W m-2`, `umol m-2 s-1`, `mg m-3`, `m s-1`, `m`, `s`;
  `ACCUMULATED_SPELLINGS`, `units_class`, `check_units`): enforces matching
  units across summed list roles, handles `units:` overrides with warnings,
  refuses accumulated energies (`J m-2` etc.) and unit mismatches (no unit
  conversions). Standard library only. Notes: [engine.md](engine.md); user
  guide [../aux_streams.md](../aux_streams.md) §5.
- **`engine/velocity_terms.py`** — passive Stage-2 stream and column sampling, the
  velocity terms of a step, and field-kind velocity lock stage evaluation
  (`PASSIVE_STATUSES`, `passive_mask`, `sample_passive`, `sample_columns`,
  `column_payload`, `column_table_of`, `ColumnSource`, `ActiveSource`,
  `VelocityTerms`, `stage_terms`, `stage_field_lock`): samples passive roles
  once at `t_start`, evaluates `column_anomaly` over `depth_from` via
  `ColumnSource` and active stream samples at the stage position and time
  (rotated into the tracking frame), held passive samples, `AddDriver`s in
  module order with physical `u_base`, the guard `select(S == 0, U, U + S)` and
  failure rule, and any field-kind velocity lock (`FieldLockTerms`,
  `_stream_masked_stage` incl. `lock_thick`/`lock_thick_ok`, `_field_lock_select`). Notes:
  [engine.md](engine.md).
- **`engine/primary_cadence.py`** — the limit a module sets on the record
  interval of a scalar of the run's own output (`PrimaryAxis`,
  `primary_axis`, `check_primary_cadence`): checked on the source stamps
  over the records each realization reads, the seam of `on_exhausted: cycle`
  included; imported only when a module sets a limit. Notes:
  [engine.md](engine.md).
- **`engine/primary_ice.py`** — the clock and units of sea-ice runs, decided
  from the data before any output (`clock_text`, `SourceAxis`, `source_axis`,
  `records_read`, `cadence_decision`, `bounds_check`, `check_discrete_clock`):
  the cadence is measured on the decoded source stamps (before the midpoint
  shift or the stamp options) in the axis' own calendar, over the records the
  run reads; the discrete clock is checked cumulatively over the records the
  run reads only. The concentration units from the values (`units_scan`,
  `units_recheck`, `conc_segments`, `decide_units`, `stream_units`): pure mode
  scans every source file the run reads from the run's first record there to the
  end of the file; stream mode (`stream_units`) scans the first source file the
  run reads (which must hold some ice) and re-checks later files on read; the
  `units` attribute only warns. `preflight_ice` makes every decision of one
  realization (`IceDecision`, attached as `ResolvedModules.primary_ice`;
  probing pure-mode `thickness_var`/`volume_var` on record 0; `check_preflighted`
  refuses a masked primary field without it), `speed_warning` warns on the start
  record, `post_eval` / `ice_inputs` (pure mode) and `ice_stream_records` /
  `stream_ice_inputs` (stream mode) form the end-of-step ice arrays for
  `post_step` and `post_resolve` kernels; `info_block` and `ice_attributes` give
  the `kelp info` block (including the `diagnostics:` row when pure-mode
  `diagnostics: true`) and the `ice_*` global attributes of a decision. Main
  trap: the midpoint-shifted axis hides a missing source record, so never
  measure the cadence on the resolved axis. Imports `kelp.readers` and `cftime`
  lazily. Notes: [engine.md](engine.md).

### modules/

- **`modules/__init__.py`** — package docstring for built-in physics modules;
  imports nothing. Notes: [engine.md](engine.md).
- **`modules/buoyancy.py`** — built-in physics module (`Buoyancy`,
  id `32`, version `"1"`): assigns a per-particle settling or rise speed
  `w_sink` (m/s, positive down, written to trajectory output) either once at
  release (`w_sink`: `constant`, `seed_column` column `>= 7`, `uniform`,
  `normal`, or `lognormal`, with optional `reentrain: {tau, depth: [d1, d2]}`
  in `post_step` on 3-D z-level and FESOM-C sigma meshes) or once per step for
  `ALIVE` particles from one of nine published drag laws (`law`, `particle`,
  and primary `temp_var`/`salt_var` or `fixed_water` via `kelp.api.seawater`
  and `data.ts_convention`, with 1-D trajectory counters
  `buoyancy_invalid_ts_steps` and `buoyancy_layer_cross_steps` on 3-D z-level
  meshes), applying `w_sink * time_dir` plus surface (`clamp_alive` /
  `to_surfaced`) and bed (`clamp_alive` / `to_settled` / `to_retired`) outcomes
  inside the vertical column step; imports only `kelp.api`, NumPy, and the
  standard library; kernels enrolled in `tests/test_physics_ast.py`. Trap:
  `w_sink` is positive down in m/s (negative values rise), `to_surfaced` is
  refused when `z_levels[0] != 0`, absorbing outcomes and `reentrain` cannot
  run backward, `reentrain` requires `to_surfaced` (and `|dt| ≪ tau` to limit
  residence bias), settling laws require a 3-D z-level run (refused on FESOM-C
  sigma and with `reentrain`, and sampled water refuses PCHIP / HEALPix pixel),
  and the `|w_sink| > 0.1 m/s` notice is a Python `UserWarning` on stderr
  rather than a line of `plan.lines`. Notes: [engine.md](engine.md); user
  reference [../buoyancy.md](../buoyancy.md), [../configuration.md](../configuration.md) §8.1.
- **`modules/dvm.py`** — built-in physics module (`DielMigration`, id `33`,
  version `"1"`): moves active particles towards a target depth band using the
  capped band velocity with `GAMMA = 1 - 2^-51` inside the vertical column step
  (`solar_switch`, `isolume` with clear-sky `solar` light or auxiliary-stream
  `swr`/`par0` light and `constant` or chlorophyll `chl` attenuation, or
  `fixed_band`) on 3-D z-level and FESOM-C sigma meshes; stateless except for
  the optional `solar_switch` diagnostic `dvm_phase` (`write_phase: true`,
  `uint8`, `restart=False`, set via `update_state`), sums with `buoyancy` in
  each sub-step, imports only `kelp.api`, NumPy, and the standard library, and
  kernels are enrolled in `tests/test_physics_ast.py`. Trap: refused in 2-D and
  backward runs; solar rules refuse axes without a calendar epoch or with an
  unmapped calendar; light streams require cadence `<= 3 h` (warning `> 1 h`)
  and matching units (no conversion); `N_sub` layer-crossing `"set"` guards use
  the thinnest full wet layer across the whole column (shard-invariant, so thin
  surface layers raise `N_sub` even for deep bands; on sigma meshes the smallest
  `|Δσ|` times the median wet depth, so columns much shallower than the median
  can cross more than half a sigma layer per sub-step). Notes:
  [engine.md](engine.md); user reference [../configuration.md](../configuration.md) §8.2,
  [../aux_streams.md](../aux_streams.md).
- **`modules/sea_ice.py`** — built-in physics module (`SeaIce`, id `34`,
  version `"3"`): two modes selected by `mode: pure | two_state` (default
  `pure`). In `mode: pure`, particles ride primary sea-ice fields in a 2-D run:
  `sea_ice_post` (`post_step`) ends a particle `RETIRED` / `ICE_ABSENT` after
  `min_ice_free_steps` ice-free step ends or on an all-masked stage, anchors
  slow packed ice in a gate as `BEACHED` / `LANDFAST` and releases it when the
  ice moves (`landfast: true`), and counts `year_class` (`year_class: true`);
  `sea_ice_pure_book` (`post_resolve`) books `ice_end_*` and `landfast_*` from
  the resolved status, with `diagnostics: true` also
  `ice_time_in`, `ice_conc_min`, and optional thickness/volume summaries. In
  `mode: two_state`, particles switch between `ALIVE` (water) and `SURFACED` /
  `FROZEN_IN` (11; sea ice, moving at the `data.aux_streams` ice velocity via
  `velocity_lock` with `kh_scale = 0`, skipping 3-D vertical motion, coastal
  beaching criteria, and `windage`/`stokes`), with optional `landfast: true`,
  `counts: true`, `diagnostics: true`, `thickness_source: thickness | volume`,
  and symmetric backward runs (`backward: symmetric`). Trap: `KERNEL_FUNCTIONS`
  holds 15 functions on shared helpers so every kernel writes only its declared
  properties; every sea-ice run needs a time axis with a calendar epoch; in
  `mode: two_state`, `thickness_source: volume` divides by `max(A, 0.001)` and
  `windage`/`stokes` are allowed (discarded while locked). Notes:
  [engine.md](engine.md); user guide [../sea_ice.md](../sea_ice.md),
  [../configuration.md](../configuration.md) §8.3.
- **`modules/windage.py`** — built-in physics module (`Windage`, id `35`,
  version `"1"`): horizontal air drag `time_dir · alpha · w(d) · (U10 - u_rel)`
  added at every RK stage (`velocity_add`) from a `data.aux_streams` 10-m wind
  stream (`u10`/`v10`, `m s-1`, `active_stage`, default cadence limit `6 h`).
  Constant `alpha` in `[0, 0.1]` or per-particle `seed_column` (`column >= 7`,
  `init_wind_factor`, `to_write=False`); `depth` linear taper in `(0, 10]` m
  or `surface_only` in 3-D (`d = max(z, 0)`, `d = 0` for `SURFACED`), `w = 1`
  in 2-D; optional `relative_wind: true` subtracts the stage's physical ocean
  velocity `u_base`. Uses `for_run(RunShape)` to pick one of six branch-free
  kernels and refuse 2-D `sigma_layer != 0` or `sigma_mean: true`. Trap:
  missing wind fails only where `alpha · w(d) > 0`; `stokes_attribution` is
  required with `modules.stokes` (`source: waves`) and refused without it;
  refused with `stokes` (`source: wind_fraction`) and with `modules.sea_ice`
  in `mode: pure` (allowed with `mode: two_state`, where locked particles
  discard the term).
  Notes: [engine.md](engine.md); user guide [../surface_drift.md](../surface_drift.md),
  [../configuration.md](../configuration.md) §8.4.
- **`modules/stokes.py`** — built-in physics module (`Stokes`, id `36`,
  version `"1"`): horizontal wave-induced Stokes drift added at every RK stage
  (`velocity_add`) from a `data.aux_streams` wave stream (`source: waves`:
  `ust0`/`vst0`, plus `hs` and `<period_kind>` in 3-D with Phillips,
  exponential, or monochromatic depth profiles of the same transport `V_s`;
  2-D requests only `ust0`/`vst0`) or an explicit 2-D wind fraction
  (`source: wind_fraction`, `c_s` in `(0, 0.03]`, `u10`/`v10`, refused in 3-D).
  Uses `for_run(RunShape)` to choose among nine `velocity_add` kernels and
  refuse 2-D `sigma_layer != 0` or `sigma_mean: true`. With `source: waves`
  and `on_missing: zero`, missing `ust0`/`vst0` yields `+0.0` drift and counts
  step-start misses for `ALIVE`/`SURFACED` particles, except those frozen in
  (`SURFACED` / `FROZEN_IN`), via `update_state` (`count_missing`) into the
  1-D trajectory summary `stokes_missing_steps` (`int32`). Trap: calm sea (`|u_s0| = 0`) never fails even with missing
  `hs`/`T`, whereas finite `|u_s0| > 0` with invalid `hs`/`T` or `V_s = 0`
  fails under both `on_missing` forms; `period_kind: tm02 | tp` names the
  period role and is recorded without conversion; refused with `modules.sea_ice`
  in `mode: pure`, allowed with `mode: two_state` (discarded while locked). Notes: [engine.md](engine.md);
  user guide [../surface_drift.md](../surface_drift.md),
  [../configuration.md](../configuration.md) §8.5.
- **`modules/oil.py`** — built-in physics module (`Oil`, id `37`,
  version `"1"`, `PATH_KEYS = ("record",)`): surface oil slicks (`SURFACED` /
  `SURFACE_HIT` at `z = 0`) with Fingas or MEDSLIK evaporation, exact
  integer-quanta mass budgets (`oil_mass`, `oil_mass_evap`, `int64` `oil_q0`),
  slick wind drag (`velocity_add`), optional per-stage sea-ice drift ramp
  (`vel_lock_kind="field"`), 3-D breaking-wave entrainment (`post_step`) into
  buoyant droplets (`ALIVE`, diameter `oil_d`, Tkalich or Johansen rise in the
  vertical column step), nine trajectory-scope `int32` counters, and optional
  oil-record weathering and emulsification (`oil_y`, `oil_rho`, `oil_mu`).
  Refuses non-zero release depths, `beaching.resuspension != "never"`, backward
  runs with `vertical: true`, and incompatible partners (`buoyancy`, `dvm`,
  `windage`, `sea_ice`, `biofouling`, `regulated_sinking`, `stokes` with
  `wind_fraction`). Pairs with dynamic
  `statistics.weights: {property: oil_mass, quantum, max, units: kg}`. Notes:
  [engine.md](engine.md); user guide [../oil.md](../oil.md),
  [../configuration.md](../configuration.md) §8.7.
- **`modules/oil_record.py`** — host-side JSON reader for `adios_db`-schema oil
  records (`OilRecord`, `read_record`, `derive`, `UNIT_FACTORS`): derives
  linear density and exponential viscosity fits, 15 °C properties, interfacial
  tension, `y_max`, `f_bull`, pour point, and optional `%D` at 180 °C using
  only the standard library and NumPy (not enrolled in `PHYSICS_MODULES`).
  Notes: [engine.md](engine.md); user guide [../oil.md](../oil.md) §2.6.
- **`modules/bgc_traits.py`** — built-in physics module (`BgcTraits`, id `38`,
  version `"1"`): super-individual weight `bgc_n` (`initial_from="seed_weight"`,
  written per record) decaying exponentially on `ALIVE` particles via
  `update_state` (`N <- N * exp(-m * dt)`), with `constant` (`m0`), `drawn`
  (log-normal `bgc_m0` once at release), or `field` (`rate_var` / `rate_stream`
  with `rate_units: s-1 | d-1`) mortality, optional Q10 temperature scaling
  (`temp_var` / `temp_stream`, kelvin or Celsius `units` checked in preflight),
  per-trajectory `bgc_invalid_rate_steps` (`int32`) in sampled modes, optional
  `retire_below` proposing `(RETIRED, MORTALITY)` in `post_step` on `status0 ==
  ALIVE`, and `BackwardPolicy.FREEZE_STATE` (refused backward with
  `retire_below`). Pairs with dynamic statistics weights
  (`statistics.weights.property: bgc_n`). Notes: [engine.md](engine.md); user
  guide [../bgc_traits.md](../bgc_traits.md),
  [../configuration.md](../configuration.md) §8.6.
- **`modules/biofouling.py`** — built-in physics module (`Biofouling`, id `39`,
  version `"2"`): algal biofouling of spherical microplastics (Kooi et al.
  2017; Lobelle et al. 2021; Fischer et al. 2022) in 3-D z-level forward runs.
  Updates `bf_a` (`m-2`), `bf_r_tot` (`m`), `bf_rho_tot` (`kg m-3`), and
  `bf_w` (`m s-1`, positive down) once per step via exponential sub-steps
  (`const_int.n_ode`, `ops.fori_loop`, `phi1`, held rule at `z <= z_top` for
  rising particles, decay only in a step that starts on the bed (`on_bed`), `kelp.api.seawater`
  with `dietrich1982`/`stokes`/`cheng2009`), writes 1-D `int32` trajectory counters `bf_invalid_ts_steps`,
  `bf_invalid_bgc_steps`, `bf_layer_cross_steps` + `leg_summary`, enforces
  3-D fields (`field_has_depth`) and 5-day default BGC cadence, warns on outer
  steps above 120 / 600 / 3600 s by `r_pl`, and declares
  `reads_ts_convention() = True`. Trap: exclusive vertical writer (refused
  with `oil`, `buoyancy`, `dvm`, `regulated_sinking`), `surface_outcome` must
  be `clamp_alive`, `n_ode > 2**31` refused, backward runs refused. Notes:
  [engine.md](engine.md); user guide [../biofouling.md](../biofouling.md),
  [../configuration.md](../configuration.md) §8.8.
- **`modules/regulated_sinking.py`** — built-in physics module
  (`RegulatedSinking`, id `40`, version `"1"`): nutrient-regulated sinking of
  phytoplankton cells (`relax` and `logistic` laws; Richardson and Cullen
  1995) in 3-D z-level forward runs. Advances `rs_s` (`[0, 1]`) and `rs_w`
  (`m s-1`, positive down) once per step from 3-D DIN (`din_var` or
  `bgc_stream`, default 5-day cadence limit, `field_has_depth`), writes 1-D
  `int32` trajectory counters `rs_invalid_din_steps` and
  `rs_layer_cross_steps` + `leg_summary`, and emits layer-crossing guards from
  `max(|w_min|, |w_max|)`. Trap: exclusive vertical writer (refused with `oil`,
  `buoyancy`, `dvm`, `biofouling`), `surface_outcome` must be `clamp_alive`,
  keys of the other law refused, backward runs refused, `w_min`/`w_max` are
  configured in `m d-1` and `tau`/`tau_r` in `h`. Notes:
  [engine.md](engine.md); user guide
  [../regulated_sinking.md](../regulated_sinking.md),
  [../configuration.md](../configuration.md) §8.9.
- **`modules/iceberg.py`** — built-in physics module (`Iceberg`, id `41`,
  version `"1"`): icebergs (`berg_scale` equal bergs per particle)
  drifting at `z = 0` (`SURFACED` / `ICEBERG` = 12) under draft-mean currents
  (`column_anomaly`), Wagner et al. (2017a) wind drift, and Rackow et al.
  (2017) sea-ice lock (`lock_thick`, `lock_thick_ok`), melting in exact integer
  mass quanta (`berg_mass`, `berg_melt_basal` and its two siblings, `berg_dmelt`
  with `reset=True`), capsizing (Wagner et al., 2017b), grounding (`SETTLED` /
  `GROUNDED` = 10 at `z = 0`) and refloating against `depth_nn + eta_nn`,
  optional breakup (`england2020` Poisson draw via `post_resolve` with `rng_streams() = {"breakup": 1}`,
  or `huth2022` deterministic foot area with restart-only `berg_foot*`; booking
  `berg_calved`; 144 / 152 / 176 B per particle), and retiring (`RETIRED` /
  `MELTED` = 6). Exclusive run particle type (refused with diffusion and every
  other physics module), forward only, `fesom2` and `healpix` `dual` meshes.
  Companion tool `utils/iceberg_seeds.py` turns stores into fragment and
  meltwater seed files. Notes: [engine.md](engine.md); user guide
  [../iceberg.md](../iceberg.md) (index of the five pages), [../configuration.md](../configuration.md) §8.10.

### numerics/

- **`numerics/column_mean.py`** — per-carrier column averages over `[0, D]`
  (`ColumnTable`, `column_table`, `column_uv`, `column_top_uv`,
  `column_scalar_mean`): anomaly form for velocity (0 below bed, exact `+0.0`
  in a uniform column, partial bottom cells; `at_depth`: the layer at `D`, `barycentric` node or `leastsq`
  element interpolation) and scalar means (identity or clamped quadratic
  `max(c1 x + c2 x^2, 0)` with `offset`, holding last wet layer below bed,
  `barycentric` or `nearest`). Notes: [numerics.md](numerics.md).

- **`numerics/interpolate.py`** — u/v interpolation registry: `leastsq` (default;
  least-squares fit centred on the particle), `barycentric`, `edge_leastsq`; Numba
  kernels with a Python fallback. Node-layout u/v need `barycentric` (the fail-fast
  is in [tracking.md](tracking.md)); so does a depth-linear node field
  (`uv_vertical` `"level"`/`"layer_linear"`), while a depth-linear element field
  (`"layer_linear"`, FESOM2 or FESOM-C `u`/`v`) is read by `leastsq`,
  `edge_leastsq` and `barycentric`; a stencil member dry at the particle depth
  is a wall (on a sigma mesh every member is wet: the fields are read in the
  sigma fraction that the integrators hand them). Trap: the
  depth-linear cores copy blocks of the layer cores on purpose (no layer kernel
  changed) — change both together (the list is in [numerics.md](numerics.md)).
  Notes: [numerics.md](numerics.md); the time-blending kernel twins the fused
  integrators call: [integrators.md](integrators.md).
- **`numerics/vertical_uv.py`** — depth-linear u/v (2026-10): the data-point table
  per mesh, placement and layout (`depth_points`: the points and, per node or per
  element, the last usable point and the physical bed; the element table from the
  FESOM2 reader's declaration `mesh.metadata["uv_data_last_elem"]` / `["elem_bed"]`;
  on a sigma mesh the layer centres in the sigma fraction, every column wet to the
  bed; cached on the mesh by object identity), the bracket, read and wet test
  (`uv_bracket`, `uv_at`, `uv_wet`, njit) and the record check
  (`check_depth_linear_record`: u/v finite down to each column's last usable point;
  a run calls it once per record it stores, the interpolators and steps never).
  Trap: the cache compares by IDENTITY — replace `mesh.sigma`/`mesh.depth`/the
  declarations/`mesh.metadata["elem_bed"]`, never write them in place (an in-place
  write after the first use is not seen). Notes: [numerics.md](numerics.md) (its own section and the interpolate.py
  bullet); the entry gate and the fused twins in [integrators.md](integrators.md);
  the option and the cache marking in [tracking.md](tracking.md); the HEALPix
  declaration and the FESOM2 element bottoms in [readers.md](readers.md); `VelocityField.uv_vertical`
  in [core.md](core.md); topic doc [../vertical.md](../vertical.md) §2.1.
- **`numerics/vertical.py`** — z-level layers, depth clamping and W interpolation
  (vertical first, then `nearest`, `leastsq`, `barycentric` or `idw` across the
  neighbours, bottom-aware). Notes: [numerics.md](numerics.md); the `w_interp`
  validation against its method map: [config.md](config.md).
- **`numerics/vertical_sigma.py`** — sigma-coordinate (FESOM-C) column geometry,
  layers, and W sampled along the particle's sigma level. Notes:
  [numerics.md](numerics.md); the sigma step itself in [readers.md](readers.md)
  (the `fesomc.py` 3-D W bullet).
- **`numerics/temporal_reconstruct.py`** — 4-snapshot PCHIP (Fritsch–Carlson) blend
  in time, opt-in via `numerics.temporal_reconstruction: pchip`. Notes: inside the
  integrators section, [integrators.md](integrators.md).
- **`numerics/rng.py`** — 64-bit component codes of the counter-based random
  draws (`comp_code`, `comp_code_py`, `CORE_COMPONENTS`, `MODULE_ID_MIN = 32`):
  module id in bits 0–15, stream id in bits 16–31, sub-step in bits 32–63;
  built-in draws keep ids 0, 1, 10, 11 (stream 0, sub-step 0), and nothing in a
  run calls it yet. Notes: [numerics.md](numerics.md).
- **`numerics/diffusion.py`** — stochastic diffusion: the counter-based RNG (every
  draw fixed by seed, realization, particle, step and component — independent of
  thread order and restarts), the uniform, Euler–Maruyama and Milstein kernels, Kh
  interpolation and gradients, the vertical Az kick. Trap: the particle key is the
  original state index plus the shard offset, never the alive-compacted index.
  Notes: [numerics.md](numerics.md); `DiffusionConfig` in [config.md](config.md); how
  the Kh and Az fields are read in [readers.md](readers.md) and carried in
  [core.md](core.md) (`VelocityField`); the `--seed` override in
  [tracking.md](tracking.md) (`cli/main.py`).
- **`numerics/az_substeps.py`** — the step of the vertical Az kick: its bound from the
  curvature of `A_z`, the number of sub-steps under `az_dt_sub_max`, the warning text and
  the record monitor, shared by the column step of the physics modules and the core kick.
  Imports nothing of Numba at import. Notes: [numerics.md](numerics.md).
- **`numerics/beaching.py`** — beaching decisions (four combinable criteria,
  resuspension): criteria masks are NumPy, and the two stochastic draws
  (stranding and resuspension) run in one compiled Numba kernel
  (`_bernoulli_draws`, thread-count independent), ORed into the criteria
  decisions; a `BEACHED` particle with reason `LANDFAST` never resuspends and
  keeps a zero `wet_streak`. The status changes are applied by the hook in
  `tracking.py`. Trap: `_bernoulli_draws` compiles `diffusion._philox_uint64`
  into its Numba cache entry, so a change to `_philox_uint64` needs a cache-bust
  line in `beaching.py` as well. Notes: [numerics.md](numerics.md); the hook in
  [tracking.md](tracking.md); the options in [config.md](config.md); the dry mask in
  multi-year FESOM2 input in [readers.md](readers.md).
- **`numerics/sampling.py`** — scalar fields (temperature, salinity, …) sampled at
  particle positions for the output; direction-free (backward equals forward).
  Notes: [numerics.md](numerics.md); when samples are taken: [tracking.md](tracking.md).
- **`numerics/stream_sampling.py`** — the locator and bilinear value of a CF
  latitude-longitude auxiliary stream (`latlon_locate`, `latlon_value`,
  `sample_latlon`): search, wrap cell, closed ends, no value at a non-finite
  corner; the vector frames of streams (`sample_latlon_vector` rotates in the
  sampler, `rotate_record_vectors` rotates mesh-stream records once at load);
  and once-per-step primary passive scalar sampling (`sample_primary`) from the
  step-start velocity payload.
  Trap: a mesh-stream record must be rotated exactly once, with the factors of
  the nodes' geographic coordinates. Notes: [numerics.md](numerics.md), [engine.md](engine.md).
- **`numerics/integrators.py`** — Euler, RK2, RK4, RK45: fused Numba kernels and
  unfused paths, failure handling (`OUTSIDE` + `failure_reason`), diffusion
  composition, time-aware stages. `step(...)` returns a new state. Notes:
  [integrators.md](integrators.md); also: the sigma step (integration of the
  particle's sigma fraction) in [readers.md](readers.md) (the `fesomc.py` 3-D W
  bullet); the M1 warning, the all-dead early exit and the sigma bypass of the
  fused 3-D Euler kernel in [numerics.md](numerics.md); the exact anchor search inside
  the fused kernels in [config.md](config.md) (`MeshConfig.exact_nearest`) and
  [mesh.md](mesh.md); the stage helpers, the lazy payload and the failure-reason
  merge in [core.md](core.md) (`core/io.py`, `core/particles.py`); the edge walk in
  [tracking.md](tracking.md).
- **`numerics/ice_drift.py`** — pure sea-ice drift: the concentration-masked
  interpolation (`_masked_combine`, `_masked_bary_core`; a node counts where its
  concentration is at or above the floor, weights clamped at zero and
  renormalised), the 2-D Euler / RK2 / RK4 ice step (`ice_step_2d`, `IceStepArgs`)
  and the end-of-step evaluation (`ice_post_eval`). Trap: every stage is
  evaluated; an outside stage wins over an all-masked one, and an all-masked step
  reverts the particle without a status change. Notes: [numerics.md](numerics.md)
  (the mask), [integrators.md](integrators.md) (the step).
- **`numerics/side_velocity.py`** — the numerics of meshes with velocities on
  cell sides (`Mesh.sides`, `uv_interp: side`): the flux interpolator (Numba
  kernel `_interp_side_core`, the `side` entry of the `interpolate.py`
  registry, `interp_side_velocity`, `interp_side_velocity_3d`), the 3-D
  Euler / RK2 / RK4 step on the fractional level coordinate (`side_step_3d`,
  called from the integrators' 3-D dispatch via `_is_side_3d`), the vertical
  helpers (`level_coord`, `cell_thickness`, `cell_floor`), the physics-module
  column helpers (`BED_GAP`, `module_bed`, `module_layer`), and cell scalar
  sampling (`sample_side_cells`, with `hold_bed=True` and multi-field batching
  for `stream_sampling.sample_primary`, and dispatched by
  `sampling.sample_field`). Notes:
  [numerics.md](numerics.md) (the interpolator, column helpers, and sampling),
  [integrators.md](integrators.md) (the 3-D step); user pages
  [../nemo.md](../nemo.md), [../writing_a_cgrid_reader.md](../writing_a_cgrid_reader.md).

### readers/

- **`readers/__init__.py`** — the registry (`get_reader("fesomc" | "fesom2" | "fesom14" |
  "nemo" | "mitgcm" | "healpix")`) and shared helpers: engine detection, the time axis and its
  epoch, the sign rule for W in the file; the reader hook `prepare` (`_prepare_dataset`,
  which passes the run's mode to a hook that takes `mode_cfg`)
  and the stamp options with their rules (`_time_option_kwargs`; passed to a reader
  that resolves its record times, applied to the opened dataset of every other one by
  `apply_time_options`, with `_time_metadata` for the output attributes) and the
  beaching dry mask of a reader that opens only the
  consumed variables (`_dry_mask_kwargs`), the `max_levels` cut (`_apply_max_levels`),
  the FESOM2 geographic-vector check (`check_fesom_frame`), the HEALPix open-water
  scalar-read helper (`open_water_kwargs`), the temporal-interpolation step-grid check
  (`_snapshot_band`, `_check_step_grid`, `refuse_step_grid_starts`), and the
  dataset open of a run (`_open_run_dataset`), which `tracking.py` and `kelp info` share — they live here
  so that `kelp info` does not import the integrators. Notes:
  [readers.md](readers.md); how a run uses the hook and the options in
  [tracking.md](tracking.md); the W sign from
  `mode.w_positive` in [config.md](config.md); the time units the output takes from
  the axis in [tracking.md](tracking.md) and [writers.md](writers.md).
- **`readers/fesom2.py`** — FESOM2: NetCDF mesh diagnostics in several
  conventions, ASCII or Zarr meshes; single files, directories, multi-year
  `<var>.fesom.<year>.nc`; W is turned positive down by `resolve_w_sign` —
  negated by default, since FESOM2 writes it positive up, unless `mode.w_positive`
  or the file's CF metadata say otherwise (e.g. a reconstructed W, stamped
  `positive="down"`); the element bottoms (`nlevels` / `zbar_e_bottom`, `ulevels`)
  of a mesh diagnostic are declared in `mesh.metadata` for depth-linear element
  u/v; a missing u, v or w below the last wet layer is read as zero, one inside
  the water refused at the read; a check-only `prepare(mesh, ds, *, mode_cfg=None)` hook refuses a 3-D run
  whose W is not found before any output and in `kelp info` (and `read_velocities`
  repeats the refusal as the last guard). Notes: [readers.md](readers.md); the sign precedence and how
  `mesh.rotation` is resolved in [config.md](config.md) (`ModeConfig.w_positive`,
  `MeshConfig.rotation`).
- **`readers/fesom14/`** — FESOM 1.4 (a package: `reader.py` with `Fesom14Reader`;
  `_ascii_mesh.py`, `_polygons.py`, `_layout.py`, `_timeaxis.py`): the mesh from an
  ASCII mesh directory or recovered from the cell polygons of level-wise data;
  level-wise or 3-D-node files; u/v/w on the levels (`native_uv_vertical = "level"`,
  always linear in depth); each record's time resolved by the reader (no midpoint
  shift, `data.time_averaging` refused; `data.time_stamp` / `time_window` /
  `time_offset` when the files do not say what their stamps mean — the same keys the
  other readers take, whose axis `_timeaxis.resolve_stamps` resolves); a check-only
  `prepare` hook. Trap: every record is checked against
  the static wet mask on every level BEFORE values are changed — a missing value in a
  wet slot is refused, never zeroed. Notes: [readers.md](readers.md) (incl. what is
  validated against what); the keys `mesh.input_rotation` and `data.time_*` in
  [config.md](config.md); the time rule and the pre-writer refusals of `run_tracking`
  in [tracking.md](tracking.md); the W reconstruction's refusal in
  [numerics.md](numerics.md).
- **`readers/fesomc.py`** — FESOM-C: one NetCDF on sigma coordinates; 3-D W =
  −`Wvel` by default (the sign through `resolve_w_sign`, as for FESOM2); a
  check-only `prepare(mesh, ds, *, mode_cfg=None)` hook refuses a 3-D run without
  W or with `w_cart` before any output and in `kelp info` (repeated in
  `read_velocities`); rejects `mesh.rotation`. Notes: [readers.md](readers.md).
- **`readers/healpix.py`** — HEALPix stores (Zarr, NetCDF, kerchunk): the mesh is
  built from the data (dual or pixel geometry; the dual geometry has node-layout
  u/v and needs `uv_interp: barycentric`), regional extracts, rotation, 2-D and
  3-D; a check-only `prepare` hook (u, v and w of a 3-D run against the interface
  table, with the run's mode). Trap: every vertical axis is checked against the FULL
  interface table, before any `mode.max_levels` cut — a direct caller cuts a mesh
  with `readers._apply_max_levels`, never by slicing `mesh.sigma` by hand; extracts
  of the extractor before version 1.1 are recognised by their `tool` attribute.
  v, w and the sampled scalars may come from separate stores (`data.ncinput_v`,
  `ncinput_w`, `ncinput_scalars`; joined as bare variables after explicit checks,
  a joined variable without data at a record is refused at that read unless
  `allow_empty_vars` is set for pure-ice concentration), `mesh.wet_mask_vars`
  builds the wet mask from record 0 of `meshpath` (e.g. an ocean-velocity store
  for a pure sea-ice run), `IceReadArgs` keeps non-finite ice velocities
  unzeroed and passes `conc_var`, velocity stores are checked with
  `check_fesom_frame`, and a mesh store without v gives a wet mask from finite
  u alone.
  Notes: [readers.md](readers.md); the pixel geometry, `crop_bbox`, `levels`,
  `healpix_zoom`, `ncinput_eta` and the rotation in [config.md](config.md)
  (`MeshConfig.rotation` and the healpix-only keys bullet); topic doc
  [../healpix.md](../healpix.md).
- **`readers/streams.py`**, **`readers/cf_latlon.py`** — auxiliary streams
  (`data.aux_streams`): the stream protocol, the file combine (per-file
  `cftime` decoding, one calendar, concatenation by position, one axis per
  stream), `SourceVar`, `MeshGrid`, `LatLonGrid`; the CF latitude-longitude
  stream reader (`stream_only`: refused as `mesh.type`). Notes:
  [readers.md](readers.md).
- **`readers/_declare.py`** — light reader declarations (`MeshOption`,
  `ReaderDeclaration`, `declaration`, `declared_options`, `velocity_layout`,
  `resolve_mesh_options`, `split_mesh_section`, `record_mesh_section`) queried
  by `core/config.py`, `engine/capabilities.py`, `resume.py`, and `tracking.py`
  without importing xarray or any reader. Notes: [readers.md](readers.md),
  [config.md](config.md).
- **`readers/_sides.py`** — model-agnostic helpers for C-grid readers:
  `compact_sides`, `gather`, and `w_from_side_fluxes`. Notes:
  [readers.md](readers.md); reader guide
  [../writing_a_cgrid_reader.md](../writing_a_cgrid_reader.md).
- **`readers/structured.py`** — maps a logically rectangular grid onto a quad
  `Mesh` (a quad of four neighbouring cell centres is kept only when all four are
  wet; the nodes are the wet cell centres that belong to at least one such quad).
  Notes: [readers.md](readers.md).
- **`readers/nemo/`** — NEMO (a package: `_declare.py` with `DECLARATION`;
  `reader.py` with `NemoReader`; `_layout.py`, `_mesh.py`, `_vertical.py`).
  Default T-point path: 2-D, grids aligned with east and north only (others are
  refused), the `structured.py` mesh, node-layout u/v. Exact C-grid path
  `mesh.nemo_grid: cgrid`: raster layouts, seam and north fold and their
  detection (`_layout.py`), the F-point / T-cell `SideGrid` mesh (`_mesh.py`),
  partial-step checks and thicknesses (`_vertical.py`); any grid orientation
  incl. global ORCA, 2-D + 3-D z-levels / zps; W via `readers/_sides.py` and
  numerics in `numerics/side_velocity.py`. Notes: [readers.md](readers.md);
  user page [../nemo.md](../nemo.md).
- **`readers/mitgcm/`** — MITgcm (a package: `_declare.py` with `DECLARATION`;
  `_grid.py` with `Grid`, `ReaderData`, `load_grid`, `build_mesh`; `reader.py`
  with `MitgcmReader`; lazy `__init__.py`): single-face longitude-latitude or
  curvilinear grids with fixed z-levels and partial bottom cells at rest
  (`SideGrid`, `ZLevelSides` `"shrunk"`, W via `readers/_sides.py`), joined
  `pkg/mnc` NetCDF and `xmitgcm` NetCDF/Zarr, regional boxes and global
  periodic grids detected from `XG`/`YG`/`dxG`, optional `maskInC`, and
  `mesh.rotation`. Notes: [readers.md](readers.md); user page
  [../mitgcm.md](../mitgcm.md).

### Top level

- **`seedcheck.py`** — the seeds of a run against its mesh, one set of functions for
  `kelp run` and `kelp info`: the refusal of negative depths, the `Seeds:` line and its
  warnings; `count_at_rest`, the alive particles without velocity at the end of a run on a
  mesh with `sides`. `run_tracking` hands the nearest nodes it found to
  `run_single_realization(start_nodes=)`, so a run searches them once. Notes:
  [tracking.md](tracking.md).
- **`side_checks.py`** — pre-output checks for side-velocity runs (`refuse_run`
  allow-list + optional `reader.check_run`, `check_layout` checking agreement of
  declaration, `mesh.sides`, `probe_uv_layout`, and 3-D `mesh.sigma` vs
  `sides.vertical.zw`), shared by `run_tracking`, `kelp info`, and `FlowSampler`
  without importing `tracking` or `integrators`. Notes: [tracking.md](tracking.md).
- **`tracking.py`** — orchestration: `run_tracking` (config → mesh → reader →
  realizations → writer), `run_single_realization`, `track_particles`; the record
  clock, the lazy temporal-interp payload, the beaching, sampling, rotation and
  edge-walk hooks, fail-fast checks before the writer exists, `mode.uv_vertical`
  (every field the velocity cache stores is marked and checked,
  `_mark_depth_linear`), the `max_levels` cut (`_apply_max_levels`, defined in
  `readers/__init__.py` with `_open_run_dataset`, the one open path shared with
  `kelp info`) and the reader hook `prepare` (with the run's mode). Notes:
  [tracking.md](tracking.md); also: periodic windows (`NumericsConfig.periodic_lon`),
  the `start_date` resolution (`TimeConfig`), the shared-fields tag
  (`NumericsConfig.shared_fields_dir`) and the grid-hash / exact-guard calls of
  `run_tracking` in [config.md](config.md); the time bracket and the PCHIP stencil in
  [integrators.md](integrators.md); the lazy payload in [core.md](core.md)
  (`core/io.py`); the `comment` the sampled variables get in [writers.md](writers.md);
  the surface elevation of the sigma step and the cache's rule for an all-NaN W
  record in [readers.md](readers.md); the in-run statistics hook (`stats.begin`,
  `stats.update`, the statistics checkpoints, the trajectory selection) in
  [tracking.md](tracking.md) and [statistics.md](statistics.md).
- **`writers.py`** — trajectory output, format 2 (CF trajectory; NetCDF4 or Zarr by
  file extension), checkpoints and standalone restart files (with the in-run
  statistics' state when given: `restart_stats__<item>__<name>`). A NetCDF file is
  locked while open; `numerics.output_flush_every` makes it readable mid-run. Notes:
  [writers.md](writers.md).
- **`w_reconstruct.py`** — offline W from u, v and ssh (FESOM2 z-level only),
  positive down. Notes: [numerics.md](numerics.md).
- **`w_reconstruct_healpix.py`** — offline w from layer u, v and d(ssh)/dt on
  the full grid of HEALPix NEST pixels (not KELP's dual `Mesh`): finite-volume
  pixel geometry, layer divergence, conservative masked filter, coastal ring
  fill, `reconstruct_w_record` (one record, all interfaces, positive up); the
  driver is `utils/reconstruct_w_healpix.py` (YAML, output store, resume).
  Shares only `w_reconstruct.compute_ssh_tendency` with the FESOM2 tool. Trap:
  the Numba kernels and their pure-Python fallback must give the same numbers
  (no reductions across parallel iterations). Notes: [numerics.md](numerics.md);
  user doc [../w_reconstruction.md](../w_reconstruction.md) §6.
- **`cli/main.py`** — the `kelp run|info` console script; `--temporal-interp` and
  `--checkpoint-freq` default to None so the YAML values pass through; `info` opens the
  dataset as a run does (`readers._open_run_dataset`: the `max_levels` cut,
  `ncinput_v` / `ncinput_w` / `ncinput_eta` / `ncinput_scalars`, the `var_az`
  diffusion block, the stamp options; then the reader's `prepare`, with the run's
  mode; for HEALPix the store of each variable read, `describe_stores`) without
  importing `tracking.py`. Notes:
  [tracking.md](tracking.md); what `kelp info` applies and prints (the grid-hash
  cell) in [config.md](config.md) and [mesh.md](mesh.md).

### statistics/

In-run statistics (the optional `statistics:` section): counts, failures, section
and horizon crossings, positions at given ages, fixed-point sums and products
(`sums`), level-set crossings with holds (`field_events`), labelled-region
entries/exits/stays (`regions`), fixed-point moments at listed ages
(`age_moments`), particle groups (`groups`, `by: group`) and properties on event
rows (`log_properties`) accumulated at every step into a Zarr statistics store
(format 1 or 2), optionally with exact sums of particle weights, bounded-memory
merges, reader and post-run analysis helpers. `statistics/config.py` (strict
parser, `store_format`, `added_read_vars`, destinations, memory estimates,
`kelp info` lines; imports nothing heavy), `base.py` (item contract `Statistic`,
`StepFields`, `Bracket`, `StreamSpec`, `StepView` with `cell0`/`label0`/`sample`,
`check_headroom` with `step_bound`), `item_types.py` (registers every item type
for runs, merges, readers and `kelp info`), `clock.py`, `quantities.py`,
`fields.py` (static fields and int32 velocity references; bilinear kernel),
`hashing.py` (`splitmix64` particle hash), `grids.py`, `lines.py`, `sampler.py`
(`EndpointSampler`, loaded lazily only when items sample forcing quantities),
`items.py`, `sums.py`, `field_events.py`, `regions.py`, `age_moments.py`,
`excursions.py` (`field_excursions`: intervals on one side of a level by duration
and largest offset passed), `eos.py` (`sigma2_teos10` and `sigma2_teos10_ct_sa`,
the TEOS-10 sigma2 kernels of `statistics.derived` for `eos80` and `teos10`,
importing the polynomials and constants from `kelp.api.seawater`),
`budget.py` (particles by status at every sampled step
end), `along_path.py` (table-only: per-particle path length, extrema, exposure,
contact), `records.py` (`SetRecords`: the end record and release columns of the
`_set` table), `flags.py` (`table_flags`: `flag_values` / `flag_meanings` of the coded
table columns, written by the store and added by the reader), `groups.py`, `weights.py`, `pairs.py`, `pair_separation.py`,
`face_walk.py` (`find_face_crossings`: the lon-lat grid faces a step crosses, in
order), `face_transports.py` (`face_transports`: signed crossings of grid faces),
`velocity.py` (`sample_velocity`, `FlowSampler`: the velocity a configured run
reads; never imported by a run), `seeding.py` (seeds weighted by their share of
the transport through a section; `utils/seed_by_transport.py`), `collection.py` (`build_statistics_set`,
`StatisticsSet`), `store.py` (generations, named streams, bounded-memory row
merge), `merge.py` (`concat_statistics`; CLI `utils/concat_statistics.py`),
`read.py` (`open_statistics`), `analysis.py` (`field_intervals`, `dt_crossings`,
`excursions`, `survival`, `first_stay_survival`, `stays`, `transit_times`,
`connectivity`, `dispersion`, `diffusivity`, `davis_diffusivity`,
`velocity_autocovariance`, `eke`, `relative_dispersion`, `fsle`, `exit_times`,
`face_divergence`, `barotropic_streamfunction`, `overturning_streamfunction`,
`write_groups`, `compare_statistics`; never
imported by a run).
Trap: without the section nothing of the package may run or be imported — the
dormant baseline pins outputs bit for bit, and format-1 configurations stay
byte-identical (`tests/test_statistics_golden.py`). Notes:
[statistics.md](statistics.md); the hook sites and read set in
[tracking.md](tracking.md) and [readers.md](readers.md); the restart variables in
[writers.md](writers.md); user doc [../statistics.md](../statistics.md).

### visualization/

Matplotlib helpers, no core module depends on them. Notes (what the package
exports): [visualization.md](visualization.md). Per file (module contents, not all
of them exported):

- **`visualization/core.py`** — `TrajectoryDataset` (load and access trajectory
  files), `display_coords`. Notes: [visualization.md](visualization.md).
- **`visualization/plot_2d.py`** — `plot_mesh`, `plot_mesh_nodes`, `plot_field`,
  `plot_trajectories`, `plot_diagnostics`. Notes: [visualization.md](visualization.md).
- **`visualization/plot_3d.py`** — `plot_mesh_3d`, `plot_trajectories_3d`
  (pyvista/vtk when available, else matplotlib), `build_pyvista_mesh`. Notes: [visualization.md](visualization.md).
- **`visualization/animation.py`** — `TrajectoryAnimator`. Notes: [visualization.md](visualization.md).
- **`visualization/stats.py`** — `compute_presence_probability`,
  `compute_presence_density_mesh`, `compute_status_ratios`. Notes: [visualization.md](visualization.md).

## Dependency graph (imports)

Generated from the import statements; "lazy" = imported inside a
function. Third-party: numpy everywhere, numba optional in the kernels, xarray
in the readers, netCDF4/zarr in the writer.

```
core/config.py            ← standalone (yaml; lazy: release, readers._declare, readers.fesom14._timeaxis when a data.time_* key is set,
                            statistics.config when statistics is present, engine.registry when modules is non-empty)
core/geometry.py          ← standalone
core/io.py                ← standalone (VelocityField, LazyLerpField)
core/rotation.py          ← standalone
core/shared_fields.py     ← standalone (mmap/flock snapshot cache)
core/side_grid.py         ← standalone (SideGrid, ZLevelSides, check_side_grid)
core/properties.py        ← standalone (PropertySpec, Extras, WET_STREAK)
core/particles.py         ← properties (lazy: particles_gen)
core/mesh.py              ← geometry
core/particles_gen.py     ← geometry, mesh, particles
core/release.py           ← particles
api/ids.py                ← standalone
api/specs.py              ← standalone
api/preflight.py          ← standalone (numpy)
api/module.py             ← core.properties, api.specs
api/ops.py                ← standalone (stdlib only; not re-exported from api/__init__.py)
api/__init__.py           ← core.particles, core.properties, numerics.rng, api.{ids,module,preflight,specs}
backends/numba/ops_numba.py ← api.ops, numerics.diffusion (numpy, numba, llvmlite; imported only by backends and generated drivers)
backends/numba/fingerprint.py ← backends.numba.ops_numba (numpy, numba, llvmlite)
backends/numba/driver_gen.py ← api, backends.numba.{ops_numba,fingerprint} (numpy)
backends/numba/hook_drivers.py ← api, backends.numba.{driver_gen,fingerprint}, numerics.diffusion (numpy)
backends/numba/rk_driver.py ← numerics.{integrators,interpolate,vertical} (numpy, numba; named exceptions of the backends boundary; imported only by numerics.integrators._run_generic)
engine/status.py          ← particles
engine/coast.py           ← core.geometry, core.mesh, core.particles
engine/resources.py       ← standalone
engine/capabilities.py    ← core.config (resolve_composition; lazy: readers._declare)
engine/solar_time.py      ← standalone (numpy; lazy: cftime)
engine/registry.py        ← api, core.properties, core.particles, engine.resources, engine.capabilities, engine.status, engine.primary_ice (CLOCK_REFUSAL)
engine/preflight.py       ← api, engine.registry (lazy: engine.capabilities, engine.solar_time, core.release, numerics.side_velocity, readers.{fesom2,healpix,fesom14.reader} in primary_depths, backends.numba.{driver_gen,fingerprint,hook_drivers})
engine/column.py          ← api, core.particles, engine.preflight, engine.status (lazy: engine.solar_time, core.rotation, numerics.{integrators,side_velocity}, backends.numba.{driver_gen,hook_drivers})
engine/primary_ice.py     ← standalone (numpy; lazy: cftime, core.geometry, core.mesh, engine.preflight, numerics.ice_drift, readers, readers.fesom2, readers.healpix)
engine/primary_cadence.py ← standalone (numpy; lazy: engine.{preflight,primary_ice,streams}, readers, readers.fesom2, readers.healpix, xarray)
engine/streams.py         ← standalone (numpy; lazy: api.preflight, cftime, engine.units, readers, readers.fesom14._timeaxis, readers.streams, tracking in planned_steps)
engine/units.py           ← standalone (stdlib only)
engine/velocity_terms.py  ← core.rotation, engine.streams (lazy: numerics.{column_mean,sampling,stream_sampling})
modules/buoyancy.py       ← api (numpy; imported lazily by engine.registry when modules.buoyancy is configured)
modules/dvm.py            ← api (numpy; imported lazily by engine.registry when modules.dvm is configured)
modules/sea_ice.py        ← api (numpy; imported lazily by engine.registry when modules.sea_ice is configured)
modules/windage.py        ← api (numpy; imported lazily by engine.registry when modules.windage is configured)
modules/stokes.py         ← api (numpy; imported lazily by engine.registry when modules.stokes is configured)
modules/oil.py            ← api (ops, seawater; modules.oil_record; numpy; imported lazily by engine.registry when modules.oil is configured)
modules/bgc_traits.py     ← api (numpy; imported lazily by engine.registry when modules.bgc_traits is configured)
modules/biofouling.py     ← api (ops, seawater; numpy; imported lazily by engine.registry when modules.biofouling is configured)
modules/regulated_sinking.py ← api (ops; numpy; imported lazily by engine.registry when modules.regulated_sinking is configured)
modules/iceberg.py        ← api (ops, seawater; numpy; imported lazily by engine.registry when modules.iceberg is configured)
resume.py                 ← standalone (lazy: netCDF4, zarr, readers._declare, statistics.*, engine.registry via modules_section, effective_track_failure_reason, and column_active_config when modules is non-empty)
side_checks.py            ← core.side_grid (lazy: readers._declare)
writers.py                ← particles, properties (netCDF4 / zarr)
w_reconstruct.py          ← geometry (refuses FESOM 1.4 meshes by their metadata, no import)
w_reconstruct_healpix.py  ← geometry (lazy: readers.healpix for healpy); numba optional
numerics/temporal_reconstruct.py ← io
numerics/vertical_uv.py   ← io, mesh
numerics/column_mean.py   ← core.mesh, numerics.{ice_drift,integrators,interpolate,sampling}
numerics/interpolate.py   ← geometry, io, mesh, particles, side_velocity, temporal_reconstruct, vertical_uv
numerics/vertical.py      ← mesh, temporal_reconstruct
numerics/vertical_sigma.py ← mesh
numerics/rng.py           ← standalone (numba optional)
numerics/diffusion.py     ← geometry, mesh, interpolate
numerics/az_substeps.py   ← standalone (lazy: diffusion)
numerics/beaching.py      ← particles, diffusion
numerics/sampling.py      ← mesh, vertical, vertical_sigma (lazy: side_velocity)
numerics/stream_sampling.py ← core.rotation (numpy, numba; lazy: core.{io,mesh,particles}, numerics.{sampling,side_velocity} in sample_primary)
numerics/integrators.py   ← geometry, io, mesh, particles, diffusion, interpolate, vertical,
                            vertical_uv (lazy: temporal_reconstruct, vertical_sigma, side_velocity, backends.numba.rk_driver in _run_generic)
numerics/side_velocity.py ← geometry, mesh, particles, side_grid (lazy: integrators)
numerics/ice_drift.py     ← geometry, mesh, particles, integrators
readers/__init__.py       ← standalone (registry + shared helpers; lazy: _declare)
readers/_declare.py       ← standalone (stdlib only; lazy: readers registry)
readers/_sides.py         ← core.side_grid (numpy)
readers/streams.py        ← readers.fesom14._timeaxis (numpy, xarray)
readers/cf_latlon.py      ← readers helpers, readers.streams (numpy, xarray; lazy: fsspec for kerchunk)
readers/fesom2.py, fesomc.py ← config, io, mesh, readers helpers (fesom2 lazy: rotation, readers.streams, numerics.sampling)
readers/fesom14/          ← reader.py: io, mesh, rotation, readers helpers, fesom2 (mesh helpers), _ascii_mesh,
                            _layout, _polygons (geometry; scipy), _timeaxis (cftime)
readers/healpix.py        ← geometry, mesh, readers helpers (lazy: io, rotation, Kh name helpers,
                            vertical_uv)
readers/structured.py     ← mesh
readers/nemo/             ← _declare.py: readers._declare; reader.py: io, mesh, readers helpers, _sides, structured,
                            _declare, _layout, _mesh, _vertical (lazy: fesom2 rotation helpers, rotation);
                            _mesh: mesh, side_grid, _sides, _layout, _vertical (scipy)
readers/mitgcm/           ← _declare.py: readers._declare; _grid.py: mesh, side_grid, readers helpers, _sides (numpy,
                            xarray, scipy); reader.py: io, mesh, readers helpers, _sides, _grid (numpy, xarray;
                            lazy: fesom2 rotation helpers, rotation)
tracking.py               ← config, geometry, io, mesh, particles, properties, release, engine.status,
                            diffusion, integrators, vertical_uv, readers, side_checks (lazy: writers, shared_fields,
                            beaching, sampling, temporal_reconstruct, rotation, readers.{_declare,fesom2},
                            engine.{registry,preflight,column,primary_ice}, resume, __version__)
statistics/collection.py  ← statistics.*, resume (run_sections, modules_section → lazy engine.registry when modules is non-empty)
statistics/items.py       ← particles, engine.status, statistics.*
statistics/velocity.py    ← tracking, readers, integrators, side_checks, statistics.sampler (lazy: engine.registry when modules is non-empty)
visualization/*           ← core.geometry, core.mesh, core.particles (lazy: rotation)
cli/main.py               ← __version__ (lazy per subcommand: run → config, tracking; info → config, mesh, readers, side_checks, resume, engine.{registry,preflight,primary_cadence,primary_ice})
```

`interpolate.py` re-exports `VelocityField` from `core.io` (some tests import it
from there); the readers import it from `core.io`.
