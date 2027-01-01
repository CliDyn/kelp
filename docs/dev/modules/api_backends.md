# Developer notes — the module interface and its compiled side (`api/`, `backends/`)

> **Covers:** what each module holds, its main trap, and where its notes are.
> **Index:** [README.md](../README.md).
> **Code:** `src/kelp/api/specs.py:KernelSpec`.

## api/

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
  Numba when installed). Notes: [engine.md](../engine.md).
- **`api/ids.py`** — read-only `BUILTIN_MODULE_IDS` mapping built-in module
  names to permanent 16-bit module ids (`{"buoyancy": 32, "dvm": 33, "sea_ice": 34, "windage": 35, "stokes": 36, "oil": 37, "bgc_traits": 38, "biofouling": 39, "regulated_sinking": 40, "iceberg": 41}`);
  standard library only. Notes: [engine.md](../engine.md).
- **`api/specs.py`** — plain frozen data types (`FieldRequirement` incl. `depth_from`, `offset_const`, `cadence_key`, and primary evaluators `column_anomaly`, `column_mean`, `column_at`, `column_bottom`, `column_top`,
  `KernelSpec` with `needs_geo_pos: bool = False`, `write_when: Tuple[Tuple[str, str], ...] = ()`, `statuses=("ALIVE",)`, and `vel_lock_kind=None`, `Resources`, `RunShape(vertical, sigma_layer=None, sigma_mean=False, uv_vertical="layer")`),
  `BackwardPolicy` enum (`allow`, `freeze_state`, `refuse`), and vocabularies
  `KNOWN_HOOKS`, `HOOK_INPUTS` (with `lon_geo`, `lat_geo`, and `n_j2000` on
  `vertical_velocity`, `lon_geo`, `lat_geo`, `ice_*`, `coastal`, `depth_nn`,
  `bed_layer_dz`, `bed_layer_share`, `depth_map_ok`,
  `cal_*`, `u_start`, `v_start`, `eta_nn`, `held`, and `slid` on `post_step`, and the
  ten stage/field inputs incl. `lock_thick`, `lock_thick_ok` on
  `velocity_lock`), and `FIELD_ROLES`; standard library only. Notes:
  [engine.md](../engine.md).
- **`api/preflight.py`** — `Outcome` (`CLAMP_ALIVE`, `TO_SURFACED`,
  `TO_SETTLED`, `TO_RETIRED`), frozen `Boundaries(surface, bottom)`, and
  preflight types (`RunSubsteps`, `SubstepGuard`, `OuterGuard`, `Preflight`,
  `StreamFieldInfo`, `PreflightContext` incl. `ts_convention`, `release_z`,
  `statistics_weights()`, `field_units`, `field_has_depth`, `mesh_cut`,
  `beaching_enabled`, `z_levels_full`, `bed_stepped`, `depth_is_water`,
  `bed_layer`, and `mesh_share()`);
  imports only the standard library and NumPy. Notes:
  [engine.md](../engine.md).
- **`api/module.py`** — `Module` (incl. optional `for_run(shape)`, `preflight`,
  `attributes`, `reads_ts_convention`, `refuses_resuspension`,
  `backward_refusal`, `leg_summary`, and `PATH_KEYS`) and `Observer` structural
  protocols, plus `REQUIRED_ATTRIBUTES` and `REQUIRED_METHODS`. Notes:
  [engine.md](../engine.md).
- **`api/ops.py`** — scalar math and counter-based RNG operations a module
  kernel is written with (`MATH_NAMES`, `RNG_NAMES`, `KERNEL_NAMES`); Python
  reference bodies, standard library only; never imports `kelp.backends` and is
  not re-exported from `kelp.api`. Notes: [backends.md](../backends.md).
- **`api/seawater.py`** — shared seawater kernel library (TEOS-10 75-term
  specific-volume and potential-enthalpy polynomials shared with
  `statistics/eos.py`, Sharqawy viscosity, `state`, `ts_valid`, `excess_density`,
  `d_equi`, `csf`, nine published settling laws `w_<law>`, `KERNEL_NAMES`,
  `KERNEL_CONSTANTS`, and host-only `check_salinity` / `temp_offset` / `TEMP_KELVIN` /
  `TEMP_CELSIUS`); imports only `kelp.api.ops` and is enrolled in
  `tests/test_physics_ast.py`. Trap: editing the polynomials requires wiping
  `src/**/__pycache__` and `NUMBA_CACHE_DIR` because `statistics/eos.py`'s
  cached kernels inline them. Notes: [engine.md](../engine.md).

## backends/

- **`backends/numba/ops_numba.py`** — Numba implementations of `kelp.api.ops`
  (`OVERLOADED`, `UNFUSED`, unfused `noinline` `optnone` C-library wrappers for
  `sin`/`cos`/`pow`, `cbrt` intrinsic, counter-based draws matching the core
  diffusion/beaching kernels, `register_physics_modules`,
  `forget_compiled_physics`, `fingerprint_roots`, and `fingerprint_code_roots`);
  imported only when a driver of module kernels is rendered or built. Notes:
  [backends.md](../backends.md).
- **`backends/numba/fingerprint.py`** — in-memory code walk and fingerprinting
  (`STOP_PACKAGES`, `CodeWalk`, `walk`, `walk_for_driver`,
  `fingerprint_from_walk`, `fingerprint`): hashes code objects, globals,
  attributes, closures, fixed `ops_numba` roots, template roots, and library
  versions from memory without reading `.py` files; refuses unsupported values
  (incl. structured/void/object dtypes), foreign Numba registrations, and
  non-`kelp.` Numba dispatchers. Notes: [backends.md](../backends.md).
- **`backends/numba/driver_gen.py`** — generated compiled drivers for module
  kernels (`bind_kernel`, `render_sum_driver`, `render_call`, `kernel_closure`,
  `fingerprint`, `resolve_generated_dir`, `generated_dir`, `build`,
  `clean_generated`, `before_compile`, `SumDriver`, `SumLayout`, `BoundKernel`,
  `Generated`, `RUN_FOLDER_NAME`); beside-the-run folder chain (never the home
  folder), atomic create-if-absent, separate `.used` stamp, pre-compile
  re-walk/reset, explicit cleanup only. Notes: [backends.md](../backends.md).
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
  calendar scalars and write arrays rendered only when used, so other drivers
  keep their text), `velocity_add` drivers, the `velocity_lock` drivers
  (state-kind returning `(alpha, kh_scale)` per particle, or field-kind
  returning `alpha` per stage), and the `post_resolve` driver
  (post-resolution property writes with pre-activation baseline inputs).
  Notes: [backends.md](../backends.md).
- **`backends/numba/rk_driver.py`** — the generic RK driver (`generic_step`,
  `DEFAULT_BLOCK`, `FAMILIES`): one integrator step with `velocity_add` terms
  and/or `velocity_lock` (`LockTerms`) on a `VelocityTerms` object (read by
  attribute, `kelp.engine` never imported): the fused twin of each family of
  `FUSED_TWIN_FAMILIES` in blocks of particle slots (ocean, terms, optional
  lock pass and 3-D `W` zeroing, combine, final, and optional `_hold_block`
  passes repeating the reference kernel's expressions, bit for bit with zero
  terms and unlocked particles), the unfused function with the terms (and
  `_LockHooks` when locked) as hooks, the `"side_3d"` family via
  `numerics/side_velocity.py:side_step_3d` with `stage_hook` (both
  kinds of velocity lock), and refusals for the other families.
  Imported only by `numerics/integrators.py:_run_generic`. Notes:
  [integrators.md](../integrators.md), [backends.md](../backends.md).
