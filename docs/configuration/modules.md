# Configuration: `modules`

> **Covers:** what holds for all physics modules: loading, checks, boundaries, which modules run together.
> **Index of the guide:** [configuration.md](../configuration.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/engine/registry.py:resolve_config`.

## 8. `modules` — physics modules

The optional `modules` section configures physics modules registered against
`kelp.api.Module`. It is a YAML mapping from module name to that module's
settings mapping (or an empty/null value to use the module's defaults):

```yaml
modules:
  example_module:
    parameter: 0.5
```

- **Optional and dormant when empty.** Omitting `modules`, writing `modules: {}`,
  or writing `modules:` (YAML null) configures no modules, imports nothing from
  the module registry, and leaves every output file, restart file, and record
  byte-identical to a run without the section. Any non-mapping value (such as
  `modules: []`, `modules: false`, or a string) is refused at load with
  `ValueError`.
- **Strict module names and per-module validation.** Every key in `modules` must
  be the name of a known (built-in or runtime-registered) module; unknown names
  are refused immediately with a list of known modules. Each module parses its
  own settings dictionary and refuses unknown keys or invalid values.
- **With `data.eddy_velocity`** (FESOM2) `iceberg` and `buoyancy` with `resuspend` are refused; `windage`, `stokes` and
  `oil` run with a warning ([eddy_velocity.md](../eddy_velocity.md) §6).
- **Checks at load and at run start.** When `modules` is non-empty, `load_config`
  resolves any file-path keys listed in a module class's `PATH_KEYS` (such as
  `modules.oil.record`, expanding a leading tilde and resolving relative paths
  against the configuration file's folder), then validates the whole section
  through `kelp.engine.registry.resolve_config`
  (stopping `kelp info` as well as `kelp run` on any invalid configuration), and
  `run_tracking` validates it again before any output is opened (covering
  configurations built or modified in Python). Validation checks:
  - each module's settings and canonical JSON representation (only plain JSON
    builtins and finite numbers are accepted; NumPy scalars, arrays, `NaN`, and
    infinities are refused);
  - declared per-particle properties (valid dtypes, unique names, no reserved
    names such as `wet_streak`, no name of a fixed hook input from
    `kelp.api.HOOK_INPUTS` such as `dt` or `z_top`, and no name starting with
    `seed_column_`; each `PropertySpec` carries `to_write: bool = True` and
    `scope: str = "record"` (`"record"` or `"trajectory"`), checked to be a
    Python `bool` or `numpy.bool_` — core `wet_streak` sets `to_write=False`
    and is never written). Every property (float or integer) of a configured
    module with `scope="record"` and `to_write=True` becomes a
    `(trajectory, time)` record variable (`io_and_time/output.md` §5.1, `io_and_time/output_details.md` §5.5); every
    property with `scope="trajectory"` (requiring `to_write=True`, any dtype
    in `PROPERTY_DTYPES`, optional CF `flags` on integer dtypes) becomes a 1-D
    `(trajectory,)` per-trajectory summary variable in its own dtype
    (unaffected by `numerics.output_float32: true`). Two rules apply at module
    resolution (and in `kelp info`) to written properties only:
    - a record-scope integer property (`int64`, `int32`, `int8`, `uint8` with
      `scope="record"` and `to_write=True`) is written in its own dtype with
      the record fill (`int8` −127, `uint8` 255, `int32` −2147483647, `int64`
      −9223372036854775806, never cast to `float32`); an `initial` or flag
      value equal to that fill is refused:
      `"modules.<m>: property '<p>': initial equals the fill <fill> of a <dtype> record (the value where a record has none); valid: another initial value"`;
    - a written property of either scope sharing a name with an entry of
      `mode.sample_vars` is refused:
      `"modules.<m>: property '<p>' is written to the trajectory output, and mode.sample_vars writes a sampled field of the same name; valid: a property name not in mode.sample_vars, or PropertySpec(..., to_write=False)"`;
    - core output names (`lon`, `lat`, `z`, `status`, `vel_u`, `vel_v`,
      `vel_w`, `failure_reason`, `release_*`, `restart_*`, …) are already
      refused for every property;
    - in `kelp info`, each module with written record-scope properties prints
      an `output:` line right after its `properties:` line listing their names,
      and each module with trajectory-scope summaries prints a
      `per trajectory:` line listing their names (either line is omitted when
      empty);
  - declared resources (no unknown names, at most one writer per single-writer
    resource or property, every read `extras.<property>` declared by an active
    module or a core property, deterministic topological run order with ties
    broken by name, and cycle refusal naming the cycle members);
  - pairwise module and run rules (such as refusing a writer of `velocity.lock`
    under `combined` diffusion composition, or refusing incompatible particle
    types such as `oil` alongside `buoyancy`, `dvm`, `windage`, or `sea_ice`)
    and module resuspension refusals (`refuses_resuspension()`: when
    `numerics.beaching.enabled: true` and `resuspension != "never"`, modules
    such as `oil` refuse the configuration at load);
  - the capability matrix for the run's backend, mesh, vertical coordinate,
    integrator, and diffusion scheme ([capabilities.md](../capabilities.md));
  - each module's backward-tracking policy when `mode.time_dir < 0` (using
    `backward_refusal()` first when a module with `BackwardPolicy.REFUSE`
    supplies custom guidance), plus the
    rules refusing absorbing boundary outcomes (any outcome other than
    `clamp_alive`) in backward 3-D runs and refusing the status proposals of
    a module with a `post_step` kernel in backward runs (2-D and 3-D, checked
    after the outcome rule and before the default backward-policy text; the
    pairs the module lists in its optional `backward_proposals()` are allowed
    backward, and a pair there that `proposals()` does not give is refused in
    either direction; a module that only declares proposals, with no
    `post_step` kernel to issue them, runs backward);
  - kernel inputs and outputs for the seven driven hooks (`init_particles`,
    `update_state`, `velocity_add`, `velocity_lock`, `vertical_velocity`,
    `post_step`, and `post_resolve`: fixed names from `kelp.api.HOOK_INPUTS`,
    run properties of the dtype `float64`, `float32`, `int32`, `int8`, `uint8`
    or `int64` (values within `2**53`) with a finite initial value and
    `restart=True` — NaN initial values are refused as inputs, and `restart=False` properties are
    accepted only in two patterns: record output written by one `update_state`
    kernel and read by none, or non-written record scope written without a mask
    by the module's `post_step` kernel and read and cleared without a mask by
    its `post_resolve` kernel in the same step — `const.<identifier>` (and
    `const_int.<identifier>` for integral run constants passed as `int64`, e.g.
    `ops.fori_loop` bounds), `field.<role>` / `field_ok.<role>` for declared
    auxiliary-stream or primary passive-scalar requirements without an
    evaluator (`docs/aux_streams.md` §10), and
    `seed_column_<k>` with `k >= 7` for `init_particles`; a module writing
    `status.initial` has exactly one `init_particles` kernel outputting
    `(status, reason)` or `(status, reason, <float64 or int64 property>)`
    restricted to `initial_pairs()`, while any other `init_particles` kernels
    each write one `float64` or `int64` property of the module (with `int64`
    outputs checked integral and `|value| <= 2^53` before casting);
    `update_state` runs at Stage 2 on particles whose step-start status is in
    `KernelSpec.statuses` (default `("ALIVE",)`); `velocity_add` runs at every
    RK stage inside the generic RK driver and returns signed `(du, dv)` and
    optional `fail`; `velocity_lock` supports two kinds — `vel_lock_kind="state"`
    runs once at step start on mobile particles and returns `("alpha",)` or
    `("alpha", "kh_scale")` in `{0, 1}` for the run's `masked_uv` ice stream
    and horizontal-diffusion restore, while `vel_lock_kind="field"` runs at
    every RK stage on step-start `KernelSpec.statuses` (`ALIVE`, `SURFACED`)
    and returns `("alpha",)` in `[0, 1]` from the stage's ice field with no
    `kh_scale` output (horizontal diffusion unchanged); the `post_step` and `post_resolve` inputs
    `ice_*` and `coastal` require an ice source (`masked_uv` primary or stream,
    with `ice_thick*` requiring a `conc_at` requirement beside it); `post_step`
    kernels have outputs `(status, reason, z)` or `(status, reason)`, then
    optionally written properties of their own module and write masks
    `mask.<name>` (`KernelSpec.write_when` pairs each masked property with one
    mask; every mask is used), and require `status.proposal` in
    `resources().writes`; `post_resolve` runs right after status resolution
    against the pre-activation step-start baseline (`status_base`,
    `reason_base`) and outputs properties of its own module and optional write
    masks only; in a 2-D run a `post_step` kernel may not read `z_top` or
    `z_bot` nor output `z`
    (`"modules.<m>: kernel <fn>: a post_step kernel in a 2-D run cannot read z_top or z_bot or write z; valid: mode.Fdrift3D: true, or a kernel without them"`);
    a proposal may carry any reason 0–12; in a 3-D run whose module's
    `proposals()` include `SURFACED` or `SETTLED` (and in any run for
    `SETTLED` with a reason other than `GROUNDED`), every `post_step` kernel has the depth output
    `(status, reason, z)` (in 2-D, `SURFACED` and `SETTLED` / `GROUNDED` need no depth output), and
    during a 3-D run a fired `SURFACED` or `SETTLED` / `GROUNDED` proposal whose depth is not the `z_top`
    the kernel was given, or any other fired `SETTLED` one not at the particle's
    `z_bot`, refuses the run; `ALIVE`, `BEACHED`, `OUTSIDE` and `RETIRED`
    proposals keep the kernel's depth); any kernel on another hook
    (`base_velocity`) is refused.
  - geographic position inputs (`lon_geo`, `lat_geo`, requiring
    `KernelSpec(..., needs_geo_pos=True)`) on `update_state`, `velocity_add`,
    `vertical_velocity`, `post_step`, and `post_resolve` kernels, and solar
    time inputs (`n_j2000`) on `update_state` and `vertical_velocity` kernels:
    - `lon_geo` and `lat_geo` give each particle's geographic position, at the
      step start for `update_state`, at the stage for `velocity_add` and at the
      end of the step for `vertical_velocity`, `post_step` and `post_resolve`
      (un-rotated from the mesh frame via
      `kelp.core.rotation.unrotate_lonlat` when `mesh.rotation` is set, or the
      mesh-frame coordinates themselves on a geographic mesh; formed only when a
      term reads them). A kernel of any of these five hooks that
      reads `lon_geo` or `lat_geo` must declare
      `KernelSpec(..., needs_geo_pos=True)`. Module resolution refuses
      (naming module and kernel):
      - `needs_geo_pos` not a Python `bool` or `numpy.bool_` (`int` `0`/`1`
        refused): `"modules.<m>: kernel <fn>: needs_geo_pos <v>; valid: True or False"`;
      - `needs_geo_pos=True` on any hook other than `vertical_velocity`,
        `post_step`, `update_state`, `velocity_add` and `post_resolve`:
        `"modules.<m>: kernel <fn>: needs_geo_pos is driven for vertical_velocity, post_step, update_state, velocity_add and post_resolve kernels only in this version of KELP"`;
      - reading `lon_geo` or `lat_geo` with `needs_geo_pos=False`:
        `"modules.<m>: kernel <fn>: reads <lon_geo|lat_geo>, which needs KernelSpec(..., needs_geo_pos=True)"`;
      - `needs_geo_pos=True` when the kernel reads neither `lon_geo` nor
        `lat_geo`:
        `"modules.<m>: kernel <fn>: needs_geo_pos=True, but the kernel reads neither lon_geo nor lat_geo; valid: needs_geo_pos=False, or the inputs lon_geo, lat_geo"`.
    - `n_j2000` gives the solar time argument of each sub-step (`n = JD(UT) -
      2451545.0`, days since `2000-01-01 12:00 UT`), formed once per step on
      the host by `kelp.engine.solar_time.days_since_j2000` at the sub-step
      run-clock instants `t_n + (k * dt_sub) * time_dir` on the forcing time
      axis's epoch and calendar (`kelp.readers.time_axis_epoch(ds)`, `units`
      starting with `"seconds since "`). An `update_state` kernel gets the value
      at the step start. It requires no `needs_geo_pos` flag.
      After the modules' own preflights, if any running `vertical_velocity`
      term or active `update_state` kernel reads `n_j2000`, core preflight refuses an axis without a calendar
      epoch (`"modules.<m>: kernel <fn>: the solar time argument n_j2000 needs a time axis with a calendar epoch (units 'seconds since …')"`)
      or a calendar outside `kelp.engine.solar_time.CALENDAR_MAPPINGS`
      (`"modules.<m>: kernel <fn>: time axis calendar <cal>: the solar time argument n_j2000 supports standard, gregorian, proleptic_gregorian, noleap, 365_day, 360_day, all_leap, 366_day"`),
      and when accepted appends
      `"  Solar time:        calendar <c>, mapping <m>"` after `"Column step:"`
      in `kelp info` and the run log.
    - All three names (`lon_geo`, `lat_geo`, `n_j2000`) are fixed inputs in
      `kelp.api.HOOK_INPUTS["vertical_velocity"]` and therefore reserved
      property names. Generated column drivers omit the `n_j` parameter and
      geographic arrays whenever no term reads them, leaving drivers that do
      not use them unchanged.
- **Kernels under an ice shelf.** In a 3-D run on a FESOM2 mesh with ice-shelf cavities
  ([vertical/ice_shelves.md](../vertical/ice_shelves.md) §6) a module needs nothing of its own:
  - `z_top` of `vertical_velocity` and `post_step` kernels is the base of the ice where the particle is below one after the
    step, so use `z_top` and not 0 for the upper end of the water. A particle that reaches it stays `ALIVE`,
    whatever the module's surface outcome.
  - Stream fields without a depth are 0 there with `field_ok` = 1, and `velocity_add` kernels do not move the particle.
  - A module that computes light from the time and the position gives the optional method `kernels_under_ice()`: the kernels
    of such a run, taken in place of `kernels()`, with the same hooks and outputs. They may read the input `under_ice`
    of `vertical_velocity` and `update_state` (1 when the particle was below the ice at the start of the step, else 0).
    `PreflightContext.under_ice` tells `preflight(context)` that the run is one of these. Example: `modules/dvm.py`.
- **Preflight, vertical column step, and `kelp info`.** Once the mesh, dataset,
  time axis, step, and seeds are known — and before any output is created —
  KELP runs `kelp.engine.preflight.preflight_modules`: it validates
  `numerics.diffusion.az_dt_sub_max` when the vertical column step is active (a
  3-D run whose modules write `velocity.vertical`, `boundary.surface`, or
  `boundary.bottom`), checks each module's optional
  `preflight(context)` and `attributes(preflight, run_substeps)` (refusing
  names outside `<module>_*`, names written by the core, `restart_*` or
  `aux_stream_*` names, or
  duplicate names across modules), refuses an `A_z` field (`var_az`) with the
  column step's kick on a reader the run refuses it on (with the run's own
  message, before the first record is read), determines the sub-step count
  `N_sub`, emits any guard warnings (an outer-step guard warns whenever `|dt|`
  exceeds its bound, also when no column step runs), and renders the compiled
  drivers without writing any file yet. With `time.num_runs > 1` each
  realization is preflighted at its own start (`start_time_idx +
  k·run_interval`): its own `t_first`, first record, constants, guards,
  warnings and attributes (each realization's store gets its own), all before
  any output, so a refusal in a later realization writes nothing; the drivers
  do not depend on the clock and are built once. The run log prints
  realization 0's lines and then, for each later realization whose lines
  differ, its lines prefixed `Realization <n>:`. Under `on_exhausted: cycle`
  the first record is the wrapped start index and `t_first` the unwrapped run
  time (whole forcing periods added), as the tracking loop reads them. `kelp
  info` runs the same preflights on the run's clock, prints the sub-step, guard,
  attribute, and driver-folder lines (creating no folder, or printing
  `preflight: needs numerics.dt` when `dt` is unknown and preflight lines would
  print); a module-resolution
  refusal (like every configuration refusal of `load_config`) prints
  `error: <message>` on stderr, and a preflight refusal prints
  `error: <message>`, with `modules: ` in front of a message that does not
  start with `modules` or `data.aux_streams`; both exit with code 1 and no
  traceback, as `kelp run` does (without the added `modules: `).
  Direct Python callers of `run_single_realization` with modules that have an
  `init_particles`, `update_state`, `velocity_add`, `velocity_lock`,
  `post_step`, or `post_resolve` kernel, a
  stream field requirement, or a running column step must
  pass preflighted modules from `kelp.engine.preflight.preflight_modules`
  (otherwise refused before any output); modules preflighted for another
  `numerics.diffusion` (the `A_z` kick on in one, off in the other) are refused
  too.
- **Run record, attributes, and resume refusal.** When modules are configured,
  KELP records every module's name, id, version, and canonical settings under
  the `modules` section of the run record (`kelp_run_record` and
  `restart_run_record`) and of the statistics compatibility record, and stamps
  the trajectory store with the global attribute `modules = "<name>:<version> ..."`
  in run order, together with the vertical column step's shard-invariant
  `column_*` attributes (when the column step runs: `column_n_sub`,
  `column_dt_sub_s`, and when the `A_z` kick runs with a longest sub-step in
  effect, `column_az_dt_sub_max_s`) and each module's `<module>_*` attributes. (The
  module name `column` and the prefix `column_` are reserved.) Any change to a
  module's settings, version, id, or presence (adding or removing the section)
  is refused before any output is touched by `kelp run --resume`, by statistics
  leg resumes and by `utils/concat_statistics.py`, and `kelp info --resume`
  reports the run as not resumable, naming the first difference; resume also
  checks that the checkpoint's carried module properties match the run's
  declared properties before reopening stores, and resuming into a trajectory
  store that already holds records but lacks a written property is refused
  before any byte of the store changes, also before the records past the
  checkpoint are truncated (`"cannot continue <path>: the store holds <n> records and no variable '<p>'; it was written by a run that did not write this property (another version of KELP, or the property not written); valid: start the run again in a new output folder"`).
  `utils/concat_trajectories.py` refuses shards whose `modules`, `column_*`, or
  `<module>_*` attributes
  differ, and shards whose module settings differ: every trajectory store of a
  run with modules carries `modules_record` (the canonical JSON of each
  module's config, id and version, the run record's `modules` section without
  the configs' `seed`), and when a module draws random numbers (an
  `init_particles`, `post_step`, or `post_resolve` kernel, an `update_state`
  kernel (not one frozen in a backward run), or a
  `vertical_velocity` kernel in a running column step, of a module with random
  streams) also `modules_seeds`
  (`"<name>:<seed> ..."`, the seed each such module draws with: its own `seed`,
  else `numerics.diffusion.seed`) and `modules_realization_id` (the
  realization). Two buoyancy shards with other `seed` values, two DVM shards
  with other bands, or realization 0 of one shard and realization 1 of the
  other are refused before the merged store is created, naming the attribute
  and both values; `--independent-shards` lets `modules_seeds` differ (and
  refuses one module seed shared over overlapping particle indices), like
  `diffusion_seed`. `utils/concat_statistics.py` refuses the same shards
  through the statistics compatibility record (its `modules` and `run`
  sections) and the stores' `realization`. Runs without modules carry none of
  these attributes. KELP compares a module's version, not its code: a module changes its
  version whenever its declared properties, their initial values or its behaviour
  change.
- **Generated drivers and `KELP_GENERATED_DIR`.** Runs with `init_particles`,
  `update_state`, `velocity_add`, `velocity_lock`, `post_step`, or
  `post_resolve` kernels, or a running vertical column step write
  generated Python driver files
  (`kelp_gen_drv_<32 hex digits>.py`, named by a hash of the in-memory code
  Numba compiles) after every refusal and after the resume check (a refused run
  or a completed `--resume` writes no driver). The driver folder is resolved in
  this order, never falling back to the home folder or the KELP source tree:
  1. `$KELP_GENERATED_DIR` (if set and non-empty);
  2. `<run_folder>/kelp_generated`, where `<run_folder>` is the parent of
     `statistics.output_path` when `statistics.trajectories: none` and that
     path is set, else the parent of `data.output_path`, else the parent of
     `statistics.output_path` (every realization, resume leg, and shard writing
     into that folder shares `kelp_generated/`);
  3. `$NUMBA_CACHE_DIR/kelp_generated` (if set and non-empty);
  4. refused with `RuntimeError` when the run writes no output and neither
     environment variable is set (set `KELP_GENERATED_DIR` to a writable
     folder).

  When `NUMBA_CACHE_DIR` is set, Numba writes the drivers' compiled
  `.nbi`/`.nbc` files under `NUMBA_CACHE_DIR`; when `NUMBA_CACHE_DIR` is unset,
  Numba writes them in `<driver_folder>/__pycache__` beside the driver. (KELP's
  own `@njit(cache=True)` kernels keep Numba's standard placement — set
  `NUMBA_CACHE_DIR` on a read-only KELP install so nothing falls back to the
  home folder.) For concurrent shards sharing one output folder, give every
  concurrent process its own `NUMBA_CACHE_DIR` (or pre-warm the cache). Cleanup
  is explicit only: `kelp.backends.numba.driver_gen.clean_generated(folder)`
  (or with `$KELP_GENERATED_DIR` set; raises `ValueError` if neither is given).
- **Built-in and runtime-registered modules.** `buoyancy` ([§8.1](module_buoyancy.md)), `dvm`
  ([§8.2](module_dvm.md)), `sea_ice` ([§8.3](module_sea_ice.md)), `windage` ([§8.4](module_surface_drift.md)), `stokes` ([§8.5](module_surface_drift.md)), `bgc_traits`
  ([§8.6](module_bgc_traits.md)), `oil` ([§8.7](module_oil.md)), `biofouling` ([§8.8](module_biofouling.md)), `regulated_sinking` ([§8.9](module_regulated_sinking.md)) and
  `iceberg` ([§8.10](module_iceberg.md)) have a page each; they are the built-in physics modules shipping in this
  version (each imported lazily when named under `modules:`). Additional custom
  modules may
  still be registered at run time with `kelp.engine.registry.register_module`
  and may declare per-particle properties (including
  `initial_from="seed_weight"`), auxiliary-stream and primary passive-scalar
  field requirements (`docs/aux_streams.md`, `docs/bgc_traits.md` §3), boundary
  outcomes, status proposals, optional run-shape specialisation
  (`for_run(shape)`), and kernels on any of the seven driven hooks
  (`init_particles`, `update_state`, `velocity_add`, `velocity_lock`,
  `vertical_velocity`, `post_step`, and `post_resolve`).
