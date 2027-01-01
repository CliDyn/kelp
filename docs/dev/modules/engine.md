# Developer notes — the engine of physics modules (`engine/`)

> **Covers:** what each module holds, its main trap, and where its notes are.
> **Index:** [README.md](../README.md).
> **Code:** `src/kelp/engine/registry.py:resolve_modules`.

## engine/

- **`engine/status.py`** — the declared status and reason codes of a run
  (`DeclaredCodes`, `declared_codes`: statuses 1–4 plus 5 with
  `time.max_age_days`, reasons 0–4, plus extras from a run's modules) and the
  per-step status resolver (`NO_CHANGE`, `RANK`, `IGNORE_PROPOSALS`,
  `StatusProposal`, `resolve`, `resolve_state`), called once per step after the
  beaching hook with the hook's outcome as its base and the proposals of the
  vertical column step and any `post_step` kernels. Imports only the standard
  library, NumPy, and `core/particles.py`; `engine/__init__.py` imports
  nothing. Notes: [engine.md](../engine.md); loop call in
  [tracking.md](../tracking.md); `failures` reason coordinate in
  [statistics.md](../statistics.md).
- **`engine/coast.py`** — steps that cross land (`crossed_land`, `left_the_mesh`, `stopped_on_the_way`,
  `coast_distance`; also in runs without icebergs, where wind, waves, ice or diffusion push particles), the wall of an
  ice shelf (`along_the_ice`, called by `engine/ceiling.py`), and icebergs at a coast or an ice shelf
  (`shelf_elements`, `water_neighbors`, `slide_along_edge`, `hold_at_coast`). `hold_at_coast`
  flags elements an iceberg cannot enter (dry cells `cell_levels == 0` on
  `mesh.sides`, else elements under an ice shelf with `elem_ulevels > 1` or
  vertex `node_first_layer > 0`), builds the neighbour table distinguishing
  closed sides (`-1`) from open edges (`-2`) on side-velocity meshes, and lets
  drifting icebergs (`SURFACED` / `ICEBERG`) whose step failed at a coast or
  arrived in a closed element slide along the edge from their step-start
  position (`slid = 1`), holds them there where no motion is left (`held = 1`),
  or lets them exit through an open edge as `OUTSIDE` / `OUT_OF_BOUNDS` (while
  turning icebergs released under a shelf or in a dry cell `OUTSIDE` /
  `OUT_OF_BOUNDS` in their first step). It is called in `tracking.py` directly after
  `_step_mobile` only when `ICEBERG` is declared. Notes: [engine.md](../engine.md),
  [tracking.md](../tracking.md).
- **`engine/bed.py`** — the bed of the cell as the lower limit of the particles of a 3-D run on z-levels, a step of it as a wall
  (`BedRule`, `bed_rule_of`). Notes: [engine/bed.md](../engine/bed.md).
- **`engine/ceiling.py`** — the base of an ice shelf as the upper limit of the particles
  (`place_released`, `keep_below`, `refuse_kicks`, `under_ice`, `points_under_ice`), called in
  `tracking.py` on a 3-D mesh with cavities only. Trap: the limit is that of the
  containing element, not of the nearest node. The way along a wall of ice is
  `engine/coast.py:along_the_ice`. Notes: [engine/ice_shelves.md](../engine/ice_shelves.md).
- **`engine/resources.py`** — module resource vocabulary (`SINGLE_WRITER`,
  `MULTI_WRITER`, `RESOURCE_DOCS`, `CORE_PROPERTIES`, `extras.<property>`),
  writer/reader checks (`module_writes`, `check_writers_and_reads`),
  topological run order (`order_modules`, ties by name, Tarjan cycle members),
  and data-driven pair rules (`PairRule`, `ModuleSel`, `WriterSel`, `PrimaryMaskSel`, `FactSel`,
  `PAIR_RULES`, `check_pair_rules`). Standard library only. Notes:
  [engine.md](../engine.md).
- **`engine/capabilities.py`** — capability matrix of physics modules:
  `RunFacts` (incl. `max_age`, `sample_vars`, `aux_streams`, `maps`, `sigma_mean`, and `sample_interp`), `run_facts` (maps unsupported diffusion
  compositions to `None`), `CapabilityRow`, `ROWS` (first match decides),
  `verdict`, `refuse_unsupported` (a module that no form of can run here, before `parse_config`), `check_capabilities`, and `render_markdown` (generates the table in
  [../capabilities.md](../../capabilities.md)). Imports only the standard library,
  `core/config.py:resolve_composition` and, inside `run_facts`, `readers/_declare.py`. Notes: [engine.md](../engine.md).
- **`engine/registry.py`** — built-in module table (`BUILTIN_MODULES`:
  `buoyancy`, `dvm`, `sea_ice`, `windage`, `stokes`, `bgc_traits`, `oil`, `biofouling`, `regulated_sinking`, `iceberg`, `tides`, lazy import via `_load_builtin`), runtime registration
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
  `frozen_backward`, `primary_cadence`, `primary_cadence_keys`, `column_fields`, `bed_map`, `harmonic_fields`, `harmonics`),
  written-property rules (record-scope float or integer dtypes with netCDF
  fills, trajectory-scope summaries in any property dtype, `restart=False`
  diagnostic rules — pattern 1 via `update_state` and pattern 2 via `post_resolve` —
  no clash with `mode.sample_vars`), kernel
  input/output (incl. `const_int.<name>`), `int64` inputs/outputs (`_check_int64_writers`), amended `status.initial` init rule, `field.<v>`/`field_ok.<v>`, `statuses`, `vel_lock_kind` (`"state"` and `"field"`), and `needs_geo_pos` checks (property inputs of the kernel dtypes, `post_step` and `post_resolve` writes
  under `KernelSpec.write_when` masks, the sea-ice inputs), backward absorbing-outcome and
  status-proposal refusals (`backward_refusal()` first when set, `backward_proposals()` exempts pairs), the 2-D `post_step` rule (no
  `z_top`, `z_bot`, `z`; `SURFACED` proposals allowed when `status.initial` or `velocity.lock` is held, and `SETTLED` needs no depth in 2-D when every `SETTLED` proposal is `GROUNDED`), reasons 0-12 on proposals and `status.initial`, optional method defaults (`OPTIONAL_METHODS`:
  `boundaries`, `proposals`, `backward_proposals`, `initial_pairs`, `capability_name`, `reads_ts_convention`, `releases_settled`, `refuses_resuspension`, `backward_refusal`, `bed_map`, `harmonics`) with validation and resource coupling (`BED_MAP_RULES`, `BedMapUse`, `_check_bed_map`: refuses unknown map, second module asking for a bed map, `depth_map_ok` reader with `bed_map() is None`, or a map in `data.maps` read by no module), and
  `info_lines` for `kelp info` (including `output:` for written record properties
  and `per trajectory:` for trajectory-scope summaries). Imports only the standard library, NumPy,
  `api/`, `core/properties.py`, `core/particles.py`, `engine/resources.py`,
  `engine/capabilities.py`, and `engine/status.py`. Notes: [engine.md](../engine.md);
  run setup in [tracking.md](../tracking.md).
- **`engine/solar_time.py`** — host solar time argument
  `n = JD(UT) - 2451545.0` (`CALENDAR_MAPPINGS`, `calendar_mapping`,
  `days_since_j2000`; and `calendar_md`, the in-calendar date of the `post_step`
  inputs `cal_md0`, `cal_md`, `cal_dyear`): maps run-clock seconds since a `"seconds since ..."`
  epoch on supported CF calendars (`standard`/`gregorian`/`proleptic_gregorian`,
  `noleap`/`365_day`, `360_day`/`all_leap`/`366_day`) to Gregorian UT instants
  with exact second-count division; refuses unsupported calendars and
  non-second units. Imports NumPy and the standard library at top level and
  `cftime` lazily inside functions; imports nothing from `kelp`. Notes:
  [engine.md](../engine.md).
- **`engine/preflight.py`** — data-aware preflight of resolved physics modules
  (`ColumnPlan`, `CORE_ATTRIBUTES`, `run_folder_of`,
  `resolve_generated_dir`, `dz_min`, `preflight_clock`,
  `primary_depths`, `build_context`, `preflight_modules`, `preflight_realizations`, `preflight_lines`,
  `realization_lines`, `check_preflighted`):
  computes `N_sub`, evaluates guards,
  enforces the core calendar/epoch check (and `Solar time:` line) for running
  `vertical_velocity` terms reading `n_j2000` and for `post_step` kernels reading
  the calendar inputs,
  validates module constants (incl. integral `const_int.<name>` within `2**53`) and global attributes, binds `field_units` and `field_has_depth`, renders and walks drivers
  without writing files, and refuses unpreflighted direct-API modules. Imports
  `kelp.backends` lazily inside functions only. Notes: [engine.md](../engine.md);
  run and `kelp info` integration in [tracking.md](../tracking.md).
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
  sigma meshes) with boundary outcomes, runs `post_step` kernels after the periodic fold and
  beaching hook in 2-D and 3-D, and runs `post_resolve` kernels after
  `resolve_state` with pre-activation baseline inputs and end-of-step ice
  samples. Imports `kelp.backends` and `kelp.numerics.integrators` lazily
  inside functions/classes. Notes: [engine.md](../engine.md),
  [integrators.md](../integrators.md), [tracking.md](../tracking.md).
- **`engine/maps.py`** -- static sea-bed maps of a run (`data.maps`):
  `LEAST_DEPTH = 1.0`, `BedMap(lonlat, under, length, spacing)` with
  `depth(lon, lat, length)` (dispatches `map_centre` / `map_least`, rounds to
  float32 precision of the map, clamps finite values to `>= 1.0` m) and `cell`,
  `map_text`, `node_distance` (median mesh edge length over up to 200 000 cells),
  `load_run_map` (unrotates mesh nodes if rotated, reads via `readers/maps.py:load_bed`
  with 1-degree box and 0-degree `over` check), and `info_lines` (`Maps (data.maps):`
  block and coarse-map warning when `max(bed.cell) > bed.spacing`). Notes:
  [engine/column.md](../engine/column.md), [engine/module_iceberg.md](../engine/module_iceberg.md);
  user guide [../iceberg/bed_map.md](../../iceberg/bed_map.md) §15.
- **`engine/streams.py`** — auxiliary streams on the run clock (`PlacedAxis`,
  `StreamClock`, `StreamPlan`, `STAGE_C`, `calendar_class`, `place_stream`,
  `stream_records`, `stage_times`, `stage_ages`, `planned_steps`,
  `planned_sample_times`, `check_coverage`, `check_mean_stamps`,
  `check_cadence`, `records_bound`, `resolve_streams`, `stream_field_infos`,
  `stream_attributes`, `info_lines`): places every configured stream's decoded
  instants on the primary clock, enforces CF calendar classes, closed-span
  coverage and mean regularity, compares the record interval of the unshifted
  source stamps with the one a module sets (a warning; a refusal for `dvm`'s light),
  plans resident records and read-ahead bounds, and builds `kelp info` lines
  and `aux_stream_*` trajectory attributes. Trap: `planned_steps` imports
  `kelp.tracking` lazily (one `EXCEPTIONS` entry of
  `tests/test_import_boundaries.py`), so runs without streams never import
  `engine/streams.py`. Notes: [engine.md](../engine.md); user guide
  [../aux_streams.md](../../aux_streams.md).
- **`engine/units.py`** — auxiliary-stream units table and check
  (`UNIT_CLASSES` for `W m-2`, `umol m-2 s-1`, `mg m-3`, `m s-1`, `m`, `s`;
  `ACCUMULATED_SPELLINGS`, `units_class`, `check_units`): enforces matching
  units across summed list roles, handles `units:` overrides with warnings,
  refuses accumulated energies (`J m-2` etc.) and unit mismatches (no unit
  conversions). Standard library only. Notes: [engine.md](../engine.md); user
  guide [../aux_streams.md](../../aux_streams.md) §5.
- **`engine/velocity_terms.py`** — passive Stage-2 stream and column sampling, the
  velocity terms of a step, and field-kind velocity lock stage evaluation
  (`PASSIVE_STATUSES`, `passive_mask`, `sample_passive`, `sample_columns`,
  `column_payload`, `column_stretch`, `column_table_of`, `outside_grid`,
  `StreamStops`, `ColumnSource`, `ActiveSource`, `VelocityTerms`, `stage_terms`,
  `stage_field_lock`): samples passive roles once at `t_start`, evaluates
  `column_anomaly` over `depth_from` via `ColumnSource` and active stream
  samples at the stage position and time (rotated into the tracking frame), held
  passive samples, `AddDriver`s in module order with physical `u_base`, the
  guard `select(S == 0, U, U + S)` and failure rule, and any field-kind velocity
  lock (using `numerics/ice_drift.py:FieldLockTerms`, `_stream_masked_stage`
  incl. `lock_thick`/`lock_thick_ok`, and `_field_lock_select`). Notes:
  [engine.md](../engine.md).
- **`engine/primary_cadence.py`** — the warning on the record interval
  of a field of the run's own output that is longer than a module sets (`PrimaryAxis`,
  `primary_axis`, `check_primary_cadence`): checked on the source stamps
  over the records each realization reads, the seam of `on_exhausted: cycle`
  included (`check_seam`, shared with the streams); imported only when a module sets an
  interval or a stream repeats. Notes:
  [engine.md](../engine.md).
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
  realization (`IceDecision` with `on_sides` on C-grid meshes, attached as
  `ResolvedModules.primary_ice`;
  probing pure-mode `thickness_var`/`volume_var` on record 0; `check_preflighted`
  refuses a masked primary field without it), `speed_warning` warns on the start
  record on node/element meshes, `post_eval` / `ice_inputs` (pure mode) and `ice_stream_records` /
  `stream_ice_inputs` (stream mode) form the end-of-step ice arrays for
  `post_step` and `post_resolve` kernels; `info_block` and `ice_attributes` give
  the `kelp info` block (including the `diagnostics:` row when pure-mode
  `diagnostics: true`) and the `ice_*` global attributes of a decision. Main
  trap: the midpoint-shifted axis hides a missing source record, so never
  measure the cadence on the resolved axis. Imports `kelp.readers` and `cftime`
  lazily. Notes: [engine.md](../engine.md).
