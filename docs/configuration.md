# KELP configuration reference

> **Covers:** every option of the run-config YAML (all five sections plus the
> `diffusion`/`beaching` sub-configs, the optional `statistics` section, and
> the optional `modules` section), the input-file discovery rules, and the
> common pitfalls.
> **Does not cover:** how the options are consumed at run time (see
> `io_and_time.md`, `time_integration.md`, and the subsystem docs); writing a
> config from a task description (see the `kelp-config` agent skill); what the
> in-run statistics count and how their store is read (see `statistics.md`).
> **Code:** `src/kelp/core/config.py:load_config`,
> `src/kelp/core/config.py:AppConfig`,
> `src/kelp/statistics/config.py:parse_statistics`,
> `src/kelp/engine/registry.py:resolve_config`,
> `src/kelp/modules/buoyancy.py:Buoyancy`,
> `src/kelp/modules/dvm.py:DielMigration`,
> `src/kelp/modules/sea_ice.py:SeaIce`,
> `src/kelp/modules/windage.py:Windage`,
> `src/kelp/modules/stokes.py:Stokes`,
> `src/kelp/modules/oil.py:Oil`,
> `src/kelp/modules/oil_record.py:read_record`,
> `src/kelp/modules/bgc_traits.py:BgcTraits`,
> `src/kelp/modules/biofouling.py:Biofouling`,
> `src/kelp/modules/regulated_sinking.py:RegulatedSinking`,
> `src/kelp/modules/iceberg.py:Iceberg`,
> `src/kelp/engine/solar_time.py:days_since_j2000`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

This document describes **every option** of the YAML configuration file consumed by
`kelp run config.yaml`, `kelp info config.yaml`, and
`kelp.tracking.run_tracking(load_config(...))`. It also documents exactly
**which input files get opened** for each setting, so a config can be written to
pin files explicitly instead of relying on automatic discovery.

Source of truth: `src/kelp/core/config.py` (schema and validation),
`src/kelp/readers/fesom2.py`, `src/kelp/readers/fesomc.py`,
`src/kelp/readers/fesom14/reader.py`, `src/kelp/readers/nemo/reader.py` and
`src/kelp/readers/mitgcm/reader.py` (file discovery and variable resolution),
`src/kelp/tracking.py` (how the values are consumed). A copy-paste template lives in `config.yaml` at the repo root;
runnable examples in `examples/config*.yaml`.

---

## 1. How the config is loaded

```yaml
mode:     { ... }   # tracking mode, variable names, sampling
numerics: { ... }   # dt, integrator, interpolation, diffusion, beaching
mesh:     { ... }   # mesh type and path
data:     { ... }   # input/output files
time:     { ... }   # time window, realizations
# statistics: { ... }  # optional sixth section: in-run statistics (§7)
# modules:    { ... }  # optional: physics modules (§8)
```

Rules enforced by `load_config` (verified against the code):

1. **All five sections must be present.** A missing section raises
   `ValueError: Config missing sections: [...]`. The `statistics` (§7) and
   `modules` (§8) sections are optional.
2. **A present-but-empty section must be written `{}`.** Writing a bare
   `mode:` with nothing under it parses to `None` and crashes with
   `AttributeError` — write `mode: {}` instead.
3. **Unknown keys have no effect, and one warning lists them all** — misspelled,
   wrong-case or misplaced keys, each with its section and the likely name:
   `run.yaml: 3 unknown keys have no effect: module (did you mean modules?);
   numerics.diffusion.az_enable (did you mean az_enabled?); time.dt (it belongs
   at numerics.dt). ...`. The run goes on with the defaults, so read the warning:
   `module:` for `modules:` is a run without physics modules. `kelp run`,
   `kelp info` and `load_config` give it. **Keys of your own** — a YAML anchor to
   reuse, a note — start with `x-`, at any level, and give no warning:

   ```yaml
   x-mixing: &mixing {enabled: true, az_enabled: true, az_const: 1.0e-2}
   numerics:
     diffusion: {<<: *mixing, seed: 3}
   ```

   The `statistics` section (§7) refuses every unknown key instead, and so do
   `data.aux_streams` and the `modules` section, which refuses unknown module names
   and lets each module refuse unknown settings (§8).
4. **Relative paths are resolved relative to the config file's directory**,
   not the current working directory. `~` is expanded. Applies to
   `mesh.meshpath`, `mesh.levels` (when it is a path), `data.ncinput`,
   `data.ncinput_v`, `data.ncinput_w`, `data.ncinput_eta`,
   `data.ncinput_scalars`, `data.inicloud`, `data.output_path`. `numerics.shared_fields_dir` is NOT resolved: a
   relative value is taken from the current working directory (`~` is
   expanded, since 2026-11).
5. Validation of values (allowed enum strings, ranges) happens at load time in
   each section's `__post_init__`; invalid values raise `ValueError`
   immediately, before any data is opened. Since 2026-10-04 this also covers
   `mode.time_dir`, `numerics.integrator`, `numerics.w_interp`,
   `data.time_averaging`, `data.ts_convention`, `time.on_exhausted`, `time.duration_days` without
   `start_date`, `mode.sigma_layer` together with `mode.sigma_mean`, quoted
   strings where a list is expected, and the grid-hash cell bound. Checked
   when the run starts or when first used: `mesh.type` (the reader registry),
   `n_pulses`/`pulse_interval`, `time.max_age_days` against `numerics.dt`,
   `time.release_dates` against the time axis, and combinations that need the
   dataset (the velocity layout, the time axis, the presence of variables).
   The form of `time.max_age_days` (a number of days > 0) and of
   `time.release_dates` (a list of ISO dates, without `n_pulses > 1`,
   `pulse_interval` or `num_runs > 1` beside it) is checked at load.
   An empty section (`mode:` with nothing under it) loads with its defaults;
   a section that is not a mapping (`mode: false`) is refused.

---

## 2. `mode` — tracking mode and variable names

| Key | Default | Meaning |
|---|---|---|
| `Fdrift2D` | `true` | 2-D surface tracking (horizontal only). |
| `Fdrift3D` | `false` | 3-D tracking with vertical velocity W. Set `Fdrift2D: false` when enabling. FESOM2 = z-levels, FESOM-C = sigma coordinates (chosen automatically by mesh type); FESOM 1.4 = z-levels with u, v and w ON the levels, always read linearly in depth (docs/vertical.md §2.1); NEMO (`mesh.nemo_grid: cgrid`) and MITgcm (`mesh.type: mitgcm`) = fixed z-levels with partial bottom cells, W from side-flux continuity (`docs/nemo.md`, `docs/mitgcm.md`). |
| `time_dir` | `1.0` | `1.0` = forward in time, `-1.0` = backward. Any other value is refused at load (it would multiply every velocity while the clock advances by its sign only). |
| `Vpuls` | `false` | FESOM-C 2-D only: add pulsation velocity `u2d_puls`/`v2d_puls` to the mean flow, when those variables exist in the dataset. |
| `var_u`, `var_v` | `null` (auto) | Override the u/v velocity variable names. Auto-resolution: **FESOM2** → `u`/`v` (when `ncinput` is a single file or Zarr store, the reader first renames the aliases `ua`→`u`, `u_vel`→`u`, `va`→`v`, `v_vel`→`v`; directory mode does **not** apply these renames); **FESOM-C 2-D** → `u2d`/`v2d` if present, else `u`/`v`; **FESOM-C 3-D** → `u`/`v`. Set `var_u: unod`, `var_v: vnod` to use FESOM2 node-projected velocities (see `numerics.uv_interp` — node layout requires `barycentric`). **FESOM 1.4** → `uo`/`vo`: the files are grouped by the variable they hold, whatever their names (§5.1). **MITgcm** → `UVEL`/`U`/`uVeltave` and `VVEL`/`V`/`vVeltave` (case-insensitive; `UVELMASS`/`VVELMASS` are refused, `docs/mitgcm.md` §2). |
| `var_w` | `null` (auto) | Vertical velocity name, 3-D only. Auto: **FESOM2** tries `w`, `wo`, `wvel`; **FESOM-C** uses `w` (the model's `Wvel`: the positive-up flux through the sigma interfaces; the tracker integrates the particle's sigma fraction with it, `ds/dt = −Wvel/H` — docs/vertical.md §3). Both readers **refuse** a 3-D run whose vertical velocity is not found with `ValueError` before any output file exists and in `kelp info` (as well as at read time as the last guard): FESOM2's message (`FESOM2 3-D run without a vertical velocity: ...`) names the names tried (`mode.var_w`, or `'w', 'wo', 'wvel'`) and the fixes (set `mode.var_w`, attach W via `data.ncinput_w`, a `w*.nc` file in a directory or a `<name>.fesom.<year>.nc` family, reconstruct it with `utils/reconstruct_w.py`, or run in 2-D with `mode.Fdrift3D: false`; when an attached W was joined as `w` while `mode.var_w` names another variable, it hints to set `mode.var_w: w` or leave it unset); FESOM-C refuses `w_cart` (it lacks the dia-sigma part of the vertical velocity) and a missing W (`FESOM-C 3-D run without a vertical velocity: ...`, naming `mode.var_w` or `'w'`, `data.ncinput_w`, or `mode.Fdrift3D: false`; when the file has `w` while `mode.var_w` names another variable, it hints to set `mode.var_w: w` or leave it unset), both before any output and in `kelp info`. These checks find whether W exists, not whether it covers every record: a FESOM2 W attached for part of the records only (a `utils/reconstruct_w.py` `time_range` sub-run) is refused at the first record it lacks, after the output file was opened, as in 1.3.0. Both readers also reject a *mis-staggered* W (a layer-based variable on `nz1`/`sigmam1`, or an interface count disagreeing with the mesh vertical table) with `ValueError` — W must live on the interfaces; FESOM2 accepts spatial-first storage (`(time, nod2, nz)`) and orients it by dim name like u/v. **FESOM 1.4** → `wo` (required in 3-D; positive up unless its attributes say otherwise). **MITgcm** → refused (W comes from side fluxes; remove the key). |
| `var_eta` | `null` (auto) | Sea-surface-height name. Auto: FESOM2 tries `ssh`, `eta`, `zos`; FESOM-C uses `eta`; FESOM 1.4 `zos`. **Missing eta is not an error** — zeros are substituted (FESOM-C 3-D additionally warns once; FESOM 1.4 prints one line, and `beaching.use_eta: true` is then refused before the output exists; a `var_eta` set explicitly but in no file is refused). **MITgcm** → refused (layer thicknesses at rest; remove the key). |
| `sigma_layer` | `null` → layer 0 | 2-D mode with layered (3-D) input: which vertical layer to track in (0 = surface). For FESOM2 this is a depth-level index; for FESOM-C a sigma-layer index; for FESOM 1.4 a 0-based index of a kept level (refused when it is not one) — at a node whose bed lies above that level u/v are 0, while a sampled scalar takes the column's last value above the bed. **MITgcm**: 2-D runs always use the top level; any value other than `null` or `0` is refused. |
| `sigma_mean` | `false` | FESOM-C and FESOM 1.4, 2-D only: instead of picking one layer, use the thickness-weighted vertical mean (FESOM 1.4: from the surface to each node's bed, trapezoids between the levels). Setting both `sigma_layer` and `sigma_mean` is refused at load (the velocity and the sampled scalars resolved the pair differently). Refused for **MITgcm**. |
| `max_levels` | `null` (all) | Keep only the first N vertical *interfaces* from the surface down (N−1 layers). Saves RAM on deep meshes. Intended for 3-D runs (must be ≥ 2 there — enforced only in 3-D mode); when set it trims `mesh.sigma` and all sampled scalar fields consistently in 2-D layered runs too. On a 3-D side-velocity mesh (`numerics.uv_interp: side`, such as `mesh.nemo_grid: cgrid` or `mesh.type: mitgcm`), any value below the mesh's full interface count is refused before any output and in `kelp info` (the 3-D step uses all interfaces of the mesh). |
| `w_positive` | `auto` | Sign convention of the vertical velocity **in the file** (3-D only): `up`, `down` or `auto`. KELP integrates a positive-down depth, so a positive-up field is negated at read time. `auto` uses the variable's CF `positive` attribute when present, else its CF `standard_name` (`upward_…` / `downward_…`), else the reader's producer default: `fesom2`, `fesom14`, `healpix` and `fesomc` = `up` (FESOM2 `w`, FESOM 1.4 `wo`, the HEALPix twins' `wo` and ng5 `avg_wo` are all positive upward). `utils/reconstruct_w.py` writes positive-down W and stamps `positive = "down"`; a reconstructed file from before 2026-09-23 has no attribute and needs `w_positive: down`. `utils/reconstruct_w_healpix.py` writes positive-up w and stamps `positive = "up"` (docs/w_reconstruction.md §6). **MITgcm** refuses any value other than `auto` (W comes from side fluxes). See docs/vertical.md §3. |
| `uv_vertical` | `layer` | How the horizontal velocity of a 3-D run varies in depth: `layer` = piecewise constant per layer (every vertex or element of the stencil reads the row of the particle's layer); `linear` = linear in depth between the layer centres, the value of the first centre above it and of each column's last wet centre below (no extrapolation; a partial bottom layer is never read); a member of the interpolation stencil (a vertex, or an element) whose bed lies above the particle is a wall, left out as the coast is (`edge_leastsq`: a boundary edge with the `edge_leastsq_bc` ghost) — docs/vertical.md §2.1. `linear` needs 3-D tracking (`Fdrift3D`; refused at load otherwise), a z-level mesh (FESOM2, HEALPix) or a FESOM-C sigma mesh (`mesh.type: fesomc`: there u/v are linear in the sigma fraction `s = z / H_p` between the sigma layer centres `1 − (σ_k + σ_{k+1}) / 2`, each RK stage's `s` from its own column, and every column is wet to the bed — no walls at depth, no element bottoms needed; docs/vertical.md §2.1, *Sigma columns*), `integrator` `euler`, `rk2` or `rk4` (rk45 is 2-D only) and a `numerics.uv_interp` that evaluates the u/v layout: node-layout u/v (FESOM2 `unod`/`vnod`, the HEALPix dual geometry, FESOM-C u/v on the nodes) need `barycentric`; element-layout u/v (FESOM2 and FESOM-C `u`/`v`) take `leastsq`, `edge_leastsq` or `barycentric`; FESOM2 element u/v need each element's bottom from the mesh diagnostic — `nlevels` or `zbar_e_bottom` in the `fesom.mesh.diag.nc` (or in the subset mesh, NetCDF or Zarr, written by `utils/extract_fesom_region.py`, which keeps them; an ASCII mesh directory has neither, and a region extracted before the tool kept them must be extracted again) — and a mesh without ice-shelf cavities (`ulevels > 1` anywhere is refused for now). Each record read is checked once: a non-finite u or v above a column's last usable centre refuses the run, naming node or element, point and record (with `linear` the HEALPix reader checks the raw record before it zeroes missing values, so surface-mask drift is refused, not zeroed; it needs the mesh loaded with the run's mode config, which declares the u data prefix — `run_tracking` and the CLI do). A reader whose u/v sit on the levels (`mesh.type: fesom14`) is always linear in depth and refuses the option. Every refusal of a combination comes before the output file exists; a bad record is refused when it is read. **Proof that it was on: the output's global attribute `uv_vertical = "linear"`** (absent with `layer`, so option-off files are byte-identical) — a misspelled key is dropped silently (§1). Part of the shared-cache namespace (`mode` is). A run handed fields already marked depth-linear with the option off is refused. **The rule cannot change mid-trajectory:** a checkpoint records it (`load_restart` returns it as `uv_vertical`; resume with the same value, checked by `tracking._validate_restart_uv_vertical`). |
| `track_failure_reason` | `false` | Opt into per-particle death diagnostics: allocates the int8 `failure_reason` array on the seeds — every integrator path (fused and unfused) stamps INTERPOLATION_FAILED / OUT_OF_BOUNDS on the step that kills a particle, the writer emits the `failure_reason` output variable, and checkpoints carry it. A beaching `on_failure` remap, a `SURFACED` particle stranding, or a resuspension clears the code (reversible, not a death). Failure reasons are also tracked automatically when the run's `modules:` section needs them (any module that states a non-default boundary outcome, declares status proposals, or has a kernel reading `reason0` or `reason`). |
| `sample_vars` | `[]` | Dataset variable names (node-based, e.g. `temp`, `salt`) to sample along trajectories and write into the output file. A single string is accepted and coerced to a one-element list. Empty list = sampling fully off. The variables are probe-read at startup, so a missing or element-based variable fails immediately with `ValueError`. Interpolation method: `numerics.sample_interp`. |

## 3. `numerics` — time step, integrator, interpolation

| Key | Default | Meaning |
|---|---|---|
| `dt` | `null` (auto) | Integration time step in **seconds**. When omitted: set to `file_dt` (one step per file snapshot); if `file_dt` itself is undetectable (irregular spacing), the median interval between records is used instead. When nothing is detectable, startup fails with a clear error. With `temporal_interp: true`, `dt` may be smaller than the file step (sub-stepping); with `integrator` `rk2`, `rk4` or `rk45` **every record the run reaches must be a whole number of steps from the run's start** (the records of every pass under `cycle`, so the seam too), or the run is **refused at startup** with a message naming steps that fit (since 2026-11-18): for hourly records 1800, 1200, 900, 720 or 600 s, not 698.66 s (M2/64); for monthly means stamped at the window centres a divisor of 12 h, not 1 day. A time-interpolated RK step takes the velocity at its start and at the record ahead, so a step that crossed a record ran on the steady velocity of its start. `euler` is not checked. A step that reaches a record to within `1e-5·dt` (the clock's roundoff) ends exactly on it and the run clock is set to the record (`time_integration.md`). With `temporal_interp: false` (discrete mode) each tracking step reads the *next file index* while the particles move by `dt`, so a `dt` that differs from the file step by more than `max(0.1 s, 1e-3·file_dt)` is **refused at startup** (ValueError, since 2026-09-24; before, the run went on with the forcing at another speed than the particles). Irregular record times (calendar months, a gap) fit no single `dt` and are refused in discrete mode too — use `temporal_interp: true`. A single record is not checked. The check also runs for direct `run_single_realization` / `track_particles` callers, reading the time axis from the dataset when none is passed. |
| `file_dt` | `null` (auto) | Time between consecutive file records, in seconds. Auto-detected from the file `time` coordinate (datetime64, cftime, a numeric CF `<unit> since <epoch>` axis, or a numeric axis whose `units` is exactly one of the day/hour/minute/second/millisecond/microsecond tokens, e.g. `days`, `h`, `ms`; an unknown unit is not guessed). A plain 0,1,2,… INTEGER index without units is rejected as "not real time"; any other numeric axis without a `units` attribute is read as **seconds** — set `file_dt` or add units when it is not. Detection requires near-regular spacing (0.1 % tolerance); irregular spacing yields `file_dt = None` and the median is used only for display/`dt` auto-detection. Set explicitly when the file has no usable time coordinate — `file_times` are then reconstructed as a uniform grid `0, file_dt, 2·file_dt, …`. When the file HAS a decoded axis with increasing stamps, the discrete-mode `dt` check uses that axis (its spacing, and its irregularity), not `file_dt`. |
| `integrator` | `euler` | `euler` / `rk2` / `rk4` / `rk45` (validated at load). RK stages are time-aware: they interpolate velocity to the sub-step times when file-time information is available. `rk45` (TODO 2.3) is the adaptive Dormand–Prince 5(4): each particle substeps inside the fixed tracking `dt` under a metre error tolerance — useful in strongly inhomogeneous flows. **v1 limits (all rejected at startup, never silent):** 2-D only, `uv_interp: leastsq` + element-layout velocities only, no `temporal_reconstruction: pchip`, no `elem_search: walk`, no `em`/`m1` diffusion (uniform/split composes normally). See `time_integration.md` §7. |
| `rk45_tol_m` | `1.0` | `rk45` only: absolute per-substep position tolerance in metres (> 0). Controls the substep count — the error estimate is the embedded 4th/5th-order difference converted to metres. |
| `rk45_h_min` | `null` (auto) | `rk45` only: minimum substep in seconds; `null` → `dt · 1e-4`. When the controller hits it, the substep is force-accepted above tolerance and the run warns once. |
| `output_freq` | `1` | Record trajectory positions every N integration steps. |
| `temporal_interp` | `false` | `true` = linearly interpolate velocity between the two bracketing file snapshots at every step; allows `dt < file_dt`. `false` = discrete mode, one file snapshot per step. CLI flag `--temporal-interp` overrides. |
| `temporal_reconstruction` | `linear` | How velocity is blended in time between file snapshots. `linear` = the 2-snapshot lerp (default, byte-identical to prior behaviour). `pchip` = a 4-snapshot monotone-cubic (Fritsch–Carlson) reconstruction so RK4 separates from RK2 at coarse `file_dt` (otherwise both collapse to the O(file_dt²) linear floor). Active **only** with `temporal_interp: true` (else a one-time warning that it is inert). 2D least-squares uses fused Numba kernels (the 4-snapshot cubic is blended inline per element), and so does 3-D RK2 on node-layout `barycentric` z-level meshes (`w_interp` nearest/barycentric); the other 3D, node-layout and `barycentric` cases use the unfused RK path. Falls back to linear (one-time warning) at the first/last interval where fewer than 4 snapshots exist. No overshoot; works in 3D. |
| `velocity_float32` | `false` | Keep velocity `u`/`v`/`w` in **float32** (their native FESOM2 on-disk dtype) instead of upcasting to float64 — **halves velocity-snapshot memory and read/decode cost** on big meshes. Bit-identical to the default float64 when the store holds float32 (all per-particle arithmetic runs in float64 accumulators; a float32 value is its exact float64 upcast); a float64 store is rounded to float32 on read. TODO 5.3. (Caveats: rotated FESOM2 rounds the rotated u/v at ~float32 eps; FESOM-C 2D `sigma_mean`/`Vpuls` reduce in float64 then downcast — both negligible, default path unaffected.) |
| `output_float32` | `false` | Write the trajectory record variables in **float32**: `lon`, `lat`, `z`, `vel_u`, `vel_v`, `vel_w`, every sampled field and every written record-scope float module property, each value the float32 rounding of the float64 value the run computed. `time`, the `release_*` variables, the restart block of the trajectory file, the standalone restart file and the statistics store stay float64, integer variables and 1-D trajectory-scope module summaries (`scope="trajectory"`) stay in their declared dtype; the run itself computes in float64, so particles move exactly as without the key. The file gets the global attribute `output_float32 = 1`; Zarr chunks keep the float64 chunk shapes (half the bytes per chunk); the fill value stays NaN. Rounding bounds of a stored value: longitude at most 0.85 m beyond ±128°, latitude at most 0.42 m beyond ±64°, depth at most 0.24 mm at 4–8 km, velocities, sampled fields and module properties about 6e-8 relative — not for differences of positions below a metre. Not the same as `velocity_float32` (the velocities read from the forcing). A store is continued only with the precision it was written with: the key is recorded in the run record as `trajectory_dtype: float32`, so `kelp run --resume` (and `kelp info --resume`) refuses a job that flips it, and `--stop-every` legs and wall-clock resumes continue a float32 store exactly. `utils/concat_trajectories.py` refuses shards of different precisions and names the variable; `load_trajectories` returns float32 arrays. Accepts only `true` or `false`. `kelp info` prints `Trajectory output: float32 (...)` when a trajectory store is written. The key is outside the statistics compatibility record (`io_and_time/output.md` §5). |
| `prefetch_size` | `1` | **Batch read-ahead**: read this many consecutive velocity snapshots per disk read (one `isel(time=slice).load()`) instead of one-per-step. The main I/O lever on big meshes where reading a snapshot (~seconds) dwarfs a tracking step (~ms). `1` = per-timestep, byte-identical. The window load reads EVERY variable of the opened dataset at full depth and in the on-disk dtype for `prefetch_size` records (the level pick, `max_levels` and the float32 cast happen afterwards, per record), so peak RAM ≈ `prefetch_size` × that raw window plus the processed snapshots — size so that fits. With `temporal_reconstruction: pchip`, `>= 4` is recommended (one window covers the 4-snapshot stencil); smaller values are correct, just more reads. Disabled (per-timestep reads) under `time.on_exhausted: cycle` and under `shared_fields_dir`. TODO 5.2. |
| `prefetch_background` | `false` (`0`) | **Background read-ahead** (`false`/`0` off, `true`/`1` one record or prefetch window ahead, `2` two ahead; validated at load). Queued helper reads are **serialized** (each queued read waits for the previous one to finish so reader calls never overlap) and read velocities plus every sampled scalar, including resident `statistics.variables`, while tracking steps run; outputs are bit-identical. Each additional **record** read ahead holds one extra resident snapshot in memory, and each prefetch window contributes up to `prefetch_size` records (accounted for in the statistics preflight memory check as `+ depth × window`). At startup the run prints `prefetch_background: <depth> record(s)|window(s) read ahead` (appending `; NetCDF writes wait for input reads` unless the input dataset is recognized as HDF5-free) or `prefetch_background: off (Numba threading layer)`. Because NetCDF/HDF5 is not thread-safe, periodic NetCDF trajectory appends and checkpoints fence (`settle`) reads in flight unless the dataset is recognized as HDF5-free (`_hdf5_free`, which treats unrecognized backends and dask wrappers conservatively); final cleanup (`vel_cache.close`) joins the active helper for every backend. Stays active under `--max-wall`: the longest background read measured in the job is added to `WallBudget.margin()`, no new read is queued after a stop is requested, and any active read is joined on stop. Under Numba's `workqueue` threading layer, falls back to synchronous reads with a warning (set `NUMBA_THREADING_LAYER=omp` or `tbb`). If an active `shared_fields_dir` snapshot cache fails and disables at runtime while depth is `2`, depth drops to `1` with a warning noting that resident records are now private copies. Operational key excluded from the run record and statistics compatibility record (`performance.md`). |
| `shared_fields_dir` | `null` | **Node-shared snapshot cache** (the memory lever for SHARDED runs): when the cache opens with a valid generation (`shared_fields_generation`), one co-resident process wins an `flock` writer election, builds each processed velocity snapshot (and every resident `statistics.variables` scalar), and publishes it atomically (`<key>.tmp.<pid>` → `os.rename`); sibling processes attach the SAME bytes as read-only memory maps (`mmap_mode="r"`) — one physical copy per node instead of one per process, one store read instead of S, and no aligned read spikes at model-day boundaries. When active, it also shares the decoded static statistics inputs (labels, fields and references, via `_SharedInputs`; kept across record `gc`) and the start-up statistics variable-size probe (`probe<index>`). Point it at a directory on a node-local tmpfs (one publisher per node) or a run directory on the shared filesystem (one publisher across nodes; each node still shares mapped pages via its page cache). **tmpfs memory accounting:** files in a node-local tmpfs count against the job's cgroup memory limit, mapped pages can also appear in each process's RSS, and the cache imposes no size cap — shards of one run that drift apart (for example, each stopping on its own wall budget) map separate record windows and lose the sharing. Matching root, namespace tag and generation permit reuse across processes or jobs; set a fresh generation for a separate run or after an in-place input rewrite. The namespace tag hashes `mesh` (with `mesh.wet_mask_vars` included only when set), `mode`, the `ncinput*` paths, `velocity_float32`, diffusion field names, beaching dry-mask variable, the added `statistics.variables` read set (when non-empty), a pure-ice run's concentration variable (and `ice_no_zero` on HEALPix, where non-finite ice velocities stay unzeroed), file/entry size and mtime fingerprints, and engine version. Off by default (byte-identical); startup fallback (e.g. missing generation) and static-input fallback (`_SharedInputs.get`) fall back independently to local reads/decoding with a warning, whereas an active snapshot-cache failure during tracking falls back to local reads and drops `prefetch_background: 2` to `1`; forces `prefetch_size: 1`. Outputs are bitwise identical with the cache on or off. A snapshot carries its `uv_vertical` placement (checked in each attaching process); `mode.uv_vertical` is part of `mode`. |
| `shared_fields_generation` | `null` | Namespace generation of the shared snapshot cache (2026-09-23): shards of one run must share it, separate runs never reuse each other's snapshots. `null` = `$KELP_SHARED_FIELDS_GENERATION`, else the SLURM array id (array tasks share it) or job id, plus the srun step id when set (the tasks of one `srun` share it, two sequential steps do not) — so a chain leg or a rerun after rewriting a store never reads stale snapshots (the size/mtime fingerprint of the data paths cannot see an in-place rewrite of a nested Zarr chunk). Outside SLURM with neither set, the cache is not used (local reads, one warning naming this key). Two runs started one after the other in the same batch step without `srun` share the SLURM value — give each its own generation. Each process registers itself in the namespace; a new run removes the namespaces of earlier runs whose processes have all ended (a process killed on another node keeps its namespace — clear the directory after a campaign). |
| `checkpoint_freq` | `0` (off) | Write a restart checkpoint every N steps. Outside resume mode, it is written into the trajectory output file (overwritten each time; requires `data.output_path` or `-o`, and when `statistics:` is present a standalone restart beside the statistics store is written as well). In **resume mode** (`numerics.resume: auto`, `numerics.max_wall_minutes`, or `numerics.stop_every` set), checkpoints go **only** to the standalone restart file (`<store>_restart.nc` or `<trajectory>_restart.nc`) — the trajectory file's embedded `restart_*` block is not written — and `checkpoint_freq: 0` still writes a checkpoint on a `stop_every` / wall-budget stop and at the end of the run (`running.md`, `io_and_time/restarts.md` §6). CLI flag `--checkpoint-freq` overrides. For direct API callers outside resume mode: `writers.load_restart` → validate the frame (`tracking._validate_restart_frame`), `mode.uv_vertical` (`tracking._validate_restart_uv_vertical`: `load_restart(...)["uv_vertical"]`, `None` = `layer`) and, with `time.max_age_days`, the maximum age (`tracking._validate_restart_max_age`: `load_restart(...)["max_age_steps"]`) → `run_single_realization`. |
| `resume` | `never` | `never` or `auto` (validated at load). With `auto` (or CLI `--resume`), `kelp run` continues from the latest complete standalone checkpoint of this run, appending to the same trajectory store and continuing the same statistics store; when no checkpoint exists it starts at step 0. Setting `resume: auto`, `max_wall_minutes`, or `stop_every` turns on **resume mode**, which writes the resumable standalone-checkpoint layout, stamps `kelp_run_record` on the trajectory store, and refuses `time.num_runs > 1`, `n_steps < 1`, or a run with no destination before any output. Without all three keys every run is byte-identical to one without them. Excluded from the run record and statistics compatibility record so toggling it between jobs is allowed (`running.md`, `io_and_time/restarts.md` §6). |
| `max_wall_minutes` | `null` (off) | Wall-clock budget in **minutes** (finite float > 0; booleans refused; CLI `--max-wall` accepts `<N>m`, `<N>h` or plain minutes, e.g. `55m`, `1.5h`, `40`). The clock starts when `kelp run` begins (mesh reading and JIT are inside the budget). At every step boundary (except the last step), when `elapsed + margin > budget` (with `margin` covering the next step, 1.5× checkpoint duration, the longest background read in the job, and 10 s) or `SIGTERM` has been received, the run writes a complete standalone checkpoint, closes the stores and exits with status **75** (run again with `--resume` to continue). When paired with `stop_every`, `max_wall_minutes` acts as an emergency stop only (printing an off-grid warning if it stops before the `stop_every` multiple; the next job realigns). Setting `max_wall_minutes` alone enables resume mode (writes the resumable layout and stops on the budget), but a subsequent job continues only with `resume: auto` or `--resume`; without it a second job starts fresh from step 0. Excluded from the run record and statistics compatibility record (`running.md`, `performance.md`). |
| `stop_every` | `null` (off) | **Fixed-length leg stop** (integer ≥ 1; booleans and non-integers refused; CLI `--stop-every N`). Each job stops at the **first global step `g > start_step_i` with `g % stop_every == 0`** (writing a complete standalone checkpoint and exiting with status **75**), so every shard of a run stops at the exact same global step and subsequent legs stay aligned (preserving `shared_fields_dir` reuse instead of drifting apart and mapping disjoint windows into node-local tmpfs). Enables resume mode on its own (`time.num_runs: 1`, a destination required) and does **not** require `max_wall_minutes` or `resume: auto` (a subsequent job still needs `--resume` / `resume: auto` to continue). `SIGTERM` stops immediately even without `max_wall_minutes` (via `resume.StopFlag`, cancelling background reader / shared-cache lock waits). When paired with `max_wall_minutes`, the wall budget is an emergency stop only; if an emergency budget or `SIGTERM` stop lands off the grid (`c % N != 0`), the exit line warns and names the next multiple `((c + 1) // N + 1) * N` where the following job realigns. Does not alter `checkpoint_freq` or the natural end (if forcing is exhausted on the step that hits the grid under `on_exhausted: stop`, the run finishes naturally with exit `0`). Operational key excluded from the run record and statistics compatibility record (`running.md`). |
| `output_flush_every` | `0` (off) | **NetCDF only.** Buffer N record points in memory, then open the file in append mode, write the batch, and close it — so the file holds no HDF5 write lock between flushes and another process can open it read-only **mid-run**. `0` (default) keeps the file open the whole run with `sync()` per record (the original behaviour — on-disk but locked, unreadable until close). Output is **byte-identical** either way; only the on-disk flush cadence differs. `N=1` closes after every record; larger N amortises the open/close cost (cheaper on Lustre). The **Zarr** backend ignores this — Zarr is lock-free and readable mid-run, but it buffers records in memory and writes them a whole chunk at a time (up to 256 records), so a reader sees, and a killed run keeps, only the flushed chunks. CLI flag `--flush-every` overrides. |
| `uv_interp` | `leastsq` | Horizontal u/v interpolation: `leastsq` (least-squares fit over the elements around the nearest node — the default, fastest, fused Numba kernels), `barycentric` (containing-element vertex blend) or `edge_leastsq` (FESOM-style fit over the containing element + its edge-sharing neighbors, boundary ghosts per `edge_leastsq_bc`). **Beside a coast**: `leastsq` takes the velocity of the containing element where a coast node has too few elements for a plane; `barycentric` averages the elements of each vertex; `edge_leastsq` mirrors the element across the coast. In a channel two cells wide (100 particles, 58 days, a flow that nowhere crosses the coast) 5 particles ended at the coast with `leastsq`, 30 with `barycentric`, 18 with `edge_leastsq` `freeslip` and 11 with `noslip`; along a straight coast all of them but `noslip` carry every particle the full way. Element velocities near a coast: keep `leastsq`; take `edge_leastsq` where the flow has to turn along the coast in every coast element, `noslip` where it has to slow down there (`docs/velocity_interpolation.md` §2). **`barycentric` on node-layout velocity gets its own fused RK2/RK4 kernels** whenever a next snapshot is available (discrete and `temporal_interp` runs alike; 2-D, no `walk`, no PCHIP; with `mesh.exact_nearest: false` the mesh must also pass the grid-hash density certificate — HEALPix polar meshes then fall back with a one-time warning); 3-D RK2 on z-level meshes has a fused barycentric kernel too (`w_interp` nearest/barycentric, linear or PCHIP in time); other non-default combinations take the slower unfused path. **`leastsq` and `edge_leastsq` are element-centre math**: combining them with node-layout velocities (`unod`/`vnod`) fails at startup with `ValueError` — use `barycentric` there. Formulas: `docs/interpolation.md` §1; fused-bary details: `docs/time_integration.md` §5. `side` = velocities on cell sides of an Arakawa C-grid mesh (set automatically by `mesh.nemo_grid: cgrid` and `mesh.type: mitgcm`; the older YAML spelling `nemo_cgrid` is still accepted for `mesh.type: nemo`). |
| `edge_leastsq_bc` | `freeslip` | Boundary ghost value for `uv_interp: edge_leastsq` only (inert otherwise): a boundary edge contributes the element centroid mirrored across it, carrying `freeslip` (the mirror image of the element's velocity — tangential component kept, normal component reversed; flow along the coast stays exact, flow into it is damped) or `noslip` (−u_own — fitted velocity ~0 at the coast edge). **`noslip` caveat**: the tilted plane overshoots the ambient speed on the interior side of wall elements (~+60 %) and reverses sign near two-wall corners — see `docs/interpolation.md` §1.2. |
| `elem_search` | `local` | Containing-element search: `local` (per-step nearest-node scan, the default) or `walk` (search **once at release**, then track the element by crossing edges — FESOM-style; carried on `ParticleState.elem`, checkpoint-safe). Verdicts identical to `local` (any non-contained walk falls back to the global machinery; near-edge accepts re-verified with the exact local predicate); measured ~3.6× faster containment, ~1.3× faster rk2+barycentric steps. **Unfused paths only**: combining with `uv_interp: leastsq` warns once (the fused kernels keep the grid-hash search). **Trade-off on 2-D node-layout runs**: carried elems also disable the fused barycentric kernels (≈×9 on big meshes vs walk's ~×1.3) — there, prefer `local`; `walk` still pays off for element-layout `barycentric`/`edge_leastsq` and 3-D. Details: `docs/localization.md` §7. |
| `w_interp` | `leastsq` | 3-D only: horizontal combination of vertical velocity W: `nearest` / `leastsq` / `barycentric` / `idw` (validated at load, also in 2-D). The fast fused 3-D Euler kernel supports `nearest`/`leastsq` only; the other methods fall back to the unfused path. |
| `sample_interp` | `leastsq` | Interpolation for `mode.sample_vars` scalars: `nearest` / `leastsq` / `barycentric` / `idw`. |
| `Dmin` | `0.5` | Minimum water-column height in metres — **sigma meshes only** (column geometry, the sigma clamp, sigma sampling); the z-level clamp does not use it. |
| `z0b_min` | `0.1` | Bottom roughness length in metres — how far above the bottom particles are clamped, **sigma meshes only** (the z-level clamp stops at the nearest node's bottom depth). |
| `Dch` | `1.0` | **Currently unused** (reserved; a legacy nearest-node search radius in degrees). Setting it has no effect. |
| `periodic_lon` | `null` (off) | **Periodic boundary window** `[lo, hi]` (degrees) for idealized regional domains (channels, ridges): after each step, drifting particles (ALIVE or SURFACED) outside `[lo, hi)` are folded back in (post-step, before beaching/record; seeds in the ghost band fold before the first step). **Ghost-band contract**: the fold creates no seam connectivity — the MESH must extend beyond the window by at least one step's maximum displacement on each periodic side (build the mesh with a ghost copy of the opposite edge's columns), or the particle dies OUTSIDE in the gap before the fold can catch it. In-window particles are bitwise untouched; wrapped ones get a fresh nearest-node anchor (and a reset carried element under `elem_search: walk` — the next walk re-seeds via its fallback). Validated: two finite numbers, `hi > lo`, window STRICTLY inside `(-180, 180)` (tracking normalizes longitudes to that branch after every displacement — a window, or a ghost band, touching ±180 lets that wrap relocate crossings and teleport the fold; build the channel away from the dateline, and a mesh straddling ±180 is rejected at startup for the same reason). A mesh stored in the 0..360 branch works — express its window in `[-180, 180)` terms (e.g. nodes at 349..356° take `periodic_lon: [-10, -5]`; the startup checks unwrap the mesh around the window centre). Incompatible with `mesh.rotation` (windows act on MESH-frame coordinates — `ValueError`). Startup sanity (pre-writer in `run_tracking`, repeated with warnings at the run level): a window not overlapping the mesh extent raises; a mesh flush with a window side warns once (crossings on that side die before the fold). **Analysis caveat**: folded trajectories jump by the window span at the seam — unwrap (`np.unwrap`-style over the window) before computing displacements or speeds. In 3-D the fold moves only lon/lat; the ghost band is assumed to carry the same bathymetry (`z` is re-clamped by the next step). Writer metadata `periodic_lon` only when set. Not needed for global meshes — those wrap at ±180° natively. |
| `periodic_lat` | `null` (off) | Same fold for latitude, window STRICTLY inside `(-90, 90)` (`clamp_lat` would swallow a pole overshoot before the fold could see it) — only meaningful for idealized planar-style domains (a doubly-periodic box); real spherical geometry has no periodic latitude. |
| `diffusion` | (disabled) | Stochastic horizontal diffusion — see §3.1. |
| `beaching` | (disabled) | Beaching/resuspension model — see §3.2. |

### 3.1 `numerics.diffusion`

`enabled: false` (default) is byte-identical to no diffusion at all.

| Key | Default | Meaning |
|---|---|---|
| `enabled` | `false` | Master switch. |
| `scheme` | `uniform` | `uniform` (constant Kh from this config), `em` (Euler–Maruyama with Itô drift correction, spatial Kh from the dataset), `m1` (Milstein; on spatially varying Kh it warns once — cross-derivative terms are not implemented, `em` is safer for general 2-D Kh). |
| `kh_zonal`, `kh_meridional` | `0.0` | Diffusivities in m^2/s, **`uniform` scheme only**. Must be >= 0. On node and element meshes (and in 2-D on side-velocity meshes), a kick over a coast ends the particle: every coast is a sink (with 100 m^2/s a third of a tracer within 30 km of a coast is gone after ten days) unless `beaching` closes it with `criteria: [on_failure]`, `resuspension: auto`, `min_wet_steps: 1` (`diffusion.md` Section 3). On side-velocity meshes (`nemo` `cgrid`, `mitgcm`) in 3-D, `kh_zonal` and `kh_meridional` must be equal (unequal values are refused), a kick into a dry cell or below the end cell's bed is rejected rather than absorbing, and a warning fires when `3 sqrt(2 Kh |dt|)` exceeds the shortest geometric side of the wet cells (`nemo.md` Section 4b). |
| `var_kh_zonal`, `var_kh_meridional` | `null` (auto) | Dataset variable names for spatial Kh (`em`/`m1`). Auto-detection tries, in order: `Kh_zonal`, `kh_zonal`, `kh_x`, `Kh` (zonal) and `Kh_meridional`, `kh_meridional`, `kh_y` (meridional). An explicitly set name that is missing raises `KeyError`; with auto-detection and no match, diffusion Kh is simply absent. Node or element layout is auto-detected from dim names; both components must agree. NaN/Inf or negative values are rejected. **HEALPix carve-out**: the variables live on the FULL pixel axis of the same store and are compacted onto the wet nodes like u/v (`kh_layout` is always `node`); non-finite Kh at wet nodes is ZEROED with a one-time warning (it also perturbs the surrounding LSQ stencil — see docs/healpix.md §5b) instead of raising; negative Kh is rejected as everywhere. Under `mesh.rotation` use ISOTROPIC Kh (equal fields) — an unequal pair is applied along the ROTATED axes and warns once (docs/coordinate_frame.md §3). |
| `dres_m` | `null` (auto) | Central-difference offset in metres for Kh gradients. `null` → mesh-derived default (median element edge length, clipped to [100 m, 50 km]). |
| `seed` | `0` | Counter-based RNG seed, range `[0, 2⁶⁴)`. Fully deterministic and restart-safe. CLI `--seed` overrides. |
| `composition` | `split` | How the random kick combines with the deterministic step. **Resolved automatically — only one combination needs a manual value:** `uniform` + any integrator → `split`; `em`/`m1` + `euler` → `combined`; `em`/`m1` + `rk2`/`rk4` → you must explicitly set `composition: split_rk` (a pragmatic extension, not a rigorous SDE scheme), otherwise startup raises `NotImplementedError`. Any other override is rejected. |
| `kh_eval_position` | `end` | `split_rk` only: sample Kh at the `start` or `end` (post-RK position) of the step. |
| `az_enabled` | `false` | Vertical Az diffusion (TODO 2.2b): a split kick `Δz = ∂Az/∂z·|dt| + √(2·Az·|dt|)·ξ` with the mandatory Itô drift (kept in backward runs: the adjoint process) and **reflective** surface/bottom boundaries, applied after the deterministic step. Requires `enabled: true`, and is rejected together with `scheme: em`/`m1` — both checked at config load regardless of source (v1; for a vertical-only run leave the Kh values at 0). **3-D runs only** (2-D raises at startup when a source is set). Uses its own counter-RNG component, so results stay thread- and restart-independent. See `diffusion.md` §7. |
| `az_const` | `0.0` | Constant vertical diffusivity in m²/s (≥ 0), used when `var_az` is unset. Works with every reader and both vertical coordinate systems. `az_enabled: true` with `az_const: 0` and no `var_az` is fully dormant — byte-identical output, no guards, no extra attrs. |
| `var_az` | `null` | Dataset variable name for a 3-D `A_z` field (for example FESOM2 `Av`, or NEMO `votkeavt`, `avt`, `difvho`). Supported on **FESOM2 z-level** runs and **NEMO `cgrid` 3-D** runs; other readers (including NEMO `tpoint` and MITgcm) and sigma meshes fail before any output through `readers.check_az_source` (also in `kelp info` and `FlowSampler`), so use `az_const` there. On FESOM2, read node-based at the `nz` interfaces (same layout and `max_levels` trim as `w`; non-finite entries zeroed; `nz1` mid-layer variables rejected from metadata; multi-year exact-layout directories assemble `<var_az>.fesom.<year>.nc`). On NEMO `cgrid`, read at the W points (from `data.ncinput` or a `grid_W` file named in `data.ncinput_scalars`; non-W variables and missing values at wet interfaces above the sea floor in starting records are refused before output; linear to zero at each cell's floor, `nemo.md` Section 4b). |
| `az_dt_sub_max` | `null` | The longest sub-step in seconds of the vertical `A_z` kick: `N_sub = ceil(\|dt\| / az_dt_sub_max)` kicks per step, in every 3-D run with the kick (inside the vertical column step when physics modules move particles vertically, where a module may ask for more). `null`: one kick per step. An `A_z` field with a mixed layer needs it at the usual `dt`: with 3600 s and no sub-steps four fifths of the particles left the upper 20 m of a test column, with 30 s it stayed even. Must be a real number (not a boolean; stored as `float`) at load; a run that reads it refuses non-finite values or values `<= 0` before any output. With modules that move particles vertically and the kick off it warns `"no effect"`. Part of the run and compatibility records when set and the kick runs. See `diffusion.md` §7. |
| `az_guard_f` | `null` -> `0.01` | Factor `f` of the bound `f * min 1/|A_z''|` of the kick's step, checked on every `A_z` record (`var_az`) a run reads (including the interface above every partial bottom cell on 3-D side-velocity meshes, where thin bottom cells often produce a short bound, `nemo.md` Section 4b); a longer step draws one warning with the `az_dt_sub_max` to set. `0.01` leaves an error of about 1 % in a mixed layer, `0.1` 4 to 10 %. It changes the warning only. Must be a real number (not a boolean; stored as `float`) at load; a run that reads it refuses non-finite values or values outside `(0, 1]` before any output. Part of the run and compatibility records only when the vertical column step is active. See `diffusion.md` Section 7. |

3-D limitation: the `em` and `m1` schemes (compositions `combined` and
`split_rk`) are 2-D only; a 3-D run with either is refused before any output
and by `kelp info`. Only `uniform` (split) horizontal diffusion works in 3-D —
plus the vertical `az_*` kick above, which is 3-D-only.

### 3.2 `numerics.beaching`

`enabled: false` (default) is byte-identical to no beaching. When disabled,
the remaining keys are not even validated.

| Key | Default | Meaning |
|---|---|---|
| `enabled` | `false` | Master switch. |
| `criteria` | `[depth]` | Non-empty subset of `depth`, `coastal_element`, `on_failure`, `stochastic`; OR-combined. A single string is coerced to a list. `on_failure` strands a particle whose step left the mesh or failed beside its edge, at any depth; an open boundary of a regional mesh counts as edge (`beaching.md` §2). |
| `depth_min` | `0.3` | Metres: beach a particle when the raw (unclamped) column height `H` drops below this. Must be > 0. |
| `use_eta` | `false` | Include the per-timestep sea level in `H = depth + eta` (tidal drying). **Requires an ssh/eta/zos (or `mode.var_eta`) variable in the dataset** — otherwise startup fails with `ValueError` (the FESOM2 reader would silently substitute zeros and hide all drying; for `fesom14` the message names the `zos` files to add to `data.ncinput`). |
| `dry_mask_var` | `null` | Node variable name: value > 0.5 means dry, ORed into the depth criterion. Probe-read at startup (missing → `ValueError`). Read internally each step; appears in output only if also listed in `mode.sample_vars`. With `mesh.type: fesom14` (whose reader opens only the variables a run consumes) the mask is opened as one more of them, like a sampled variable (2-D, or 3-D like the velocities) with the records of u; a mask no file holds is refused when the data are opened, naming this key. With `mesh.type: healpix` the mask may come from a store of `data.ncinput_scalars` (healpix.md §2). |
| `zone_depth` | `null` → `2·depth_min` | Stochastic-beaching zone: water shallower than this counts as "near shore". |
| `t_beach` | `86400.0` | Seconds: stochastic criterion timescale, `P = 1 − exp(−|dt|/t_beach)` per step inside the zone. Must be > 0 when `stochastic` is enabled. |
| `resuspension` | `never` | `never` / `auto` (release when re-wetted) / `stochastic` (probabilistic release, always re-wet-gated) / `auto_or_stochastic`. |
| `rewet_hysteresis` | `0.1` | Metres above `depth_min` required to count as re-wetted (anti-flicker). |
| `min_wet_steps` | `1` | Consecutive wet steps required before auto release. Must be ≥ 1. |
| `t_resuspend` | `null` | Seconds: stochastic-release timescale. Required (> 0) for `stochastic` / `auto_or_stochastic`. |
| `seed` | `null` | RNG seed for beaching decisions; `null` → reuse `numerics.diffusion.seed`. |

## 4. `mesh` — mesh source

| Key | Default | Meaning |
|---|---|---|
| `type` | `fesomc` | Reader to use: `fesomc`, `fesom2`, `fesom14`, `nemo`, `mitgcm`, or `healpix`. Decides mesh format, variable-name conventions, vertical coordinate (`fesom2` and `fesom14` → z-levels, `fesomc` → sigma), and the input-file discovery rules of §5.1. **`fesom14`** reads FESOM 1.4 output (docs/dev/readers.md): FESOM 1.4 is a P1 model whose u, v, w, T and S share the 3-D nodes ON the z-levels, so u/v/w come back on the levels and every 3-D run is linear in depth between them (docs/vertical.md §2.1) — combined horizontally with the triangle's barycentric weights, a prism-wise approximation of FESOM 1.4's own linear interpolation on tetrahedra (the same on the levels and along each node's column). Two data forms, detected from the dimensions: level-wise `(time, <level>, <horizontal>)` files (level `depth`, `lev` or `level`; horizontal `ncells`, `nodes_2d` or `nodes_3d` — the model's level-wise writer keeps `nodes_3d` for a dimension of the surface-node length) (e.g. the published CMIP6 output) and the raw writer's vectors over the 3-D nodes `(time, nodes_3d)`, which need the ASCII mesh. The level-wise form is tested on the published CMIP6 output; the raw form and the ASCII mesh are checked against FESOM 1.4's description of its formats and by a round trip on real geometry (the published mesh and fields written in those forms give bit-identical trajectories), not against real raw output. Node-layout velocities ⇒ **`numerics.uv_interp: barycentric` required**. The reader resolves what time each record represents (§5, `data.time_stamp`); `data.time_averaging` is refused. Refused before the output exists: `em`/`m1` diffusion (the output has no Kh fields; `uniform` works), `beaching.use_eta: true` without a sea surface; `diffusion.var_az` is not supported (`az_const` works). See `examples/config_fesom14_levelwise.yaml`. **`nemo`** (docs/nemo.md) reads NEMO output: `meshpath` = `mesh_mask.nc`/`domain_cfg.nc`, `ncinput` = the `*_grid_T.nc` file(s) (grid_U/grid_V siblings derived from the names). `mesh.nemo_grid` (below) picks the exact C-grid path (`cgrid`: 2-D and 3-D, global ORCA and regional) or the T-point path (`tpoint`, the default: 2-D, grids aligned with E/N). See `examples/config_nemo.yaml`, `config_nemo_cgrid_3d.yaml`. **`mitgcm`** (`docs/mitgcm.md`) reads single-face longitude-latitude or curvilinear MITgcm output (joined `pkg/mnc` NetCDF or `xmitgcm` NetCDF/Zarr) on its Arakawa C-grid: `numerics.uv_interp: side` is set automatically, 2-D (top level) and 3-D (fixed z-levels with partial bottom cells at rest; W from side-flux continuity, `ncinput_w` refused), regional boxes and global periodic grids (detected from `XG`, `YG`, and `dxG`), optional `maskInC` open boundaries, and `mesh.rotation` for polar grids. Multi-face/tile grids (cubed sphere, llc), Cartesian grids, pressure coordinates, ice shelves, and `mesh.crop_bbox` are refused. See `examples/config_mitgcm.yaml`. **`healpix`** (docs/healpix.md; 2-D and 3-D) tracks directly on HEALPix products (nextGEMS/EERIE/DestinE): the mesh is derived FROM the data store (dual mesh: wet pixel centres = nodes, corner cells = elements; wet = finite u∧v at t=0 on the tracked level — `mode.var_u`/`var_v`/`sigma_layer` are honoured at mesh build; land must be NaN-encoded, or carry a `deptho`-like variable which refines the mask), so `meshpath` points at the store carrying the velocities. Node-layout ⇒ **`numerics.uv_interp: barycentric` required**. Store carriers: plain Zarr, NetCDF, or kerchunk `*.parq`/`*.parquet`/`*.json` reference stores (GRIB-chunked ones need `gribscan` + `dask` in the env; healpy is always required). **3-D** (`Fdrift3D`) requires `mesh.levels` (GRIB level axes are bare indices; extracts carry their own table): u/v = K−1 layer mids, `avg_wo` ON the K interfaces (verified ng5 convention; positive UP — "upward sea water velocity" — negated by the reader into the tracker's positive-down depth rate), T/S sampling via `mode.sample_vars` (ng5 `avg_thetao` is **Kelvin**). `mesh.rotation` supported since 2026-08-16 (pure runtime transform with rotated-pole guards — docs/healpix.md §3); `em`/`m1` spatial Kh is supported on pixels since 2026-08-16 (split_rk compositions — docs/healpix.md §5b). Polar caveat (geographic frame): points poleward of the first pixel ring are unreachable and cold-anchor searches degrade ≳85° — use `mesh.rotation` for polar work (moves the pathology onto land), or crop the caps out (`crop_bbox`). See `examples/config_healpix_2d.yaml` / `config_healpix_3d.yaml`. |
| `meshpath` | `""` (required) | Path to the mesh. **`fesom2`** accepts three forms, auto-detected: a `.zarr` store (as produced by `utils/extract_fesom_region.py`), a single `.nc` file (`fesom.mesh.diag.nc` — recommended for big meshes, loads ~5 s for 11.5M nodes; needs `lon`, `lat`, `elements`, `nod_in_elem2D`, `nod_in_elem2D_num`, optionally `zbar_n_bottom`, `nz`, `elem_area`, and the element levels `nlevels` / `zbar_e_bottom` / `ulevels`, from which the reader declares each element's bottom for `mode.uv_vertical: linear` on element u/v (read when present, by the `.nc` and the Zarr loader; a variable read there that is not one finite value per element, or holds levels outside `1..K`, refuses the mesh at load); the Zarr form needs only `lon`/`lat`/`elements` — adjacency and element centres are rebuilt when absent), or a directory with ASCII `nod2d.out` + `elem2d.out` (optionally `depth.out` and `aux3d.out`/`depth_levels.txt`/`nlvls.out` for depth levels). **`fesomc`** accepts a single NetCDF (or Zarr) with `lon`, `lat`, `nv` (connectivity), optionally `depth`, `lon_elem`/`lat_elem`, `sigma_lev` (or 1-D `sigma`), and optional area variables. **`fesom14`** accepts a FESOM 1.4 **ASCII mesh directory** (it holds `nod3d.out`; `nod2d.out`, `elem2d.out`, `nod3d.out` and `aux3d.out` — FESOM 1.4's `aux3d.out`, not FESOM2's — are read and cross-checked; the levels come from `nod3d.out`) or **level-wise data** — a NetCDF file, or a directory whose first `*.nc` file (name order) holding `mode.var_u` (default `uo`) is used — whose files hold the node coordinates `lon`/`lat` and the cell polygons `lon_bnds`/`lat_bnds`: the triangles are recovered exactly from the polygons, the levels come from the depth coordinate, the wet mask from the first u record, and a `deptho` variable (from the first file holding it, e.g. the published `Ofx` file in the same directory) must agree with that mask within 0.01 m — without it, data written as 0 (not as a fill value) below the bed cannot be detected. Either way `mesh.depth` is the depth of each column's last wet level, exactly. Meshes with ice-shelf cavities are refused. **`mitgcm`** accepts one NetCDF file or Zarr store holding `XG`, `YG`, `hFacC`, `hFacW`, `hFacS`, `dxG`, `dyG`, `drF`, and `rA` (or `rAc`), plus optional `maskInC` and `RF`/`Zp1` (it may be the velocity file itself; see `docs/mitgcm.md` §2 for merging split grid files). |
| `r_earth` | `null` (family default) | Earth radius in metres for mesh-derived element areas. `null` → FESOM2 and FESOM 1.4 `6 367 500`, FESOM-C `6 400 000`. Only the spherical-excess area *fallback* uses it (when the mesh file carries no area variable); set it only to match a model built with a non-default radius. Must be > 0 when set. |
| `grid_hash_cell_size` | `null` (auto) | Cell size in **degrees** of the uniform grid hash behind every nearest-node query. `null` → the run chooses the cell itself (`grid_hash_cell_rule`, next row; the reader builds the legacy cell `sqrt(domain_area / n_nodes) · 2`, floored at 0.05°, which assumes a **quasi-uniform** mesh). Set it explicitly when the mesh resolution spans orders of magnitude and the rule keeps the legacy cell, or for a release confined to a refined region: there the floor can leave 10⁴–10⁵ nodes in one cell, and the in-kernel 3×3 nearest scan degrades to a linear search (measured: ~2.7 ms per particle per step, a ~100× run-time blow-up). `build_grid_hash` detects that case and emits a `RuntimeWarning` naming this key with a suggested value. **Trade-off** with `mesh.exact_nearest: false` (under the default guard the anchor stays exact, and a cell far below the spacing costs widened scans instead): a smaller cell is faster, but where the local node spacing exceeds ~one cell the in-kernel (fused-path) anchor becomes *approximate* — it may return a near-nearest node instead of the nearest, which perturbs the interpolation stencil (positions are still evaluated exactly). Validate by running ~1 model day at both the candidate cell and a provably-exact (larger) one: statuses must be identical and the divergence confined to the coarse-spacing zones. The value is pinned in `mesh.metadata` and survives any later search rebuild. Must be in (0, 45) when set. `python utils/check_grid_hash_cell.py config.yaml` remains the tool for explicit candidates and seed positions: it reports, at the seeds and at the element centres of the whole mesh, the nodes per 3×3 window and the approximate anchors (true nearest node outside the window) for the auto cell and candidates, and recommends the smallest cell with none. A smaller cell shortens the scan (CORE2 Arctic: 100 nodes per window under the auto cell, 17 at 0.5°, 25–45 % of the tracking phase) but, with the guard off, is exact only where the local node spacing in mesh-frame degrees stays below the cell — at 0.5° the Beaufort run had 2.7 % approximate anchors domain-wide and 0.16 % of the statuses changed over 91 days. |
| `grid_hash_cell_rule` | `occupancy` | How the automatic cell is chosen when `grid_hash_cell_size` is not set (**2026-09-22**). `occupancy`: after `load_mesh`, `run_tracking` / `track_particles` / `kelp info` measure a ladder of candidate cells (the reader's auto cell divided by √2 up to 12 times) on ≤ 200 000 sampled element centres — window occupancy, empty windows, the share of anchors the exact search must widen (its own certificate), the share of anchors a plain 3×3 scan would get wrong — and pick one by the guard mode: with `exact_nearest: true` the cell with the smallest estimated scan cost (nodes evaluated + cells visited + certificate evaluations per query; an empty window only costs the widening and stays exact) among the candidates with a widening share ≤ 20 % and hash offsets ≤ 128 MB per process (the regime the estimate was validated in), with `exact_nearest: false` the smallest cell with no empty window, median occupancy ≥ 8, no more approximate anchors than the auto cell (+0.5 points) and the same memory bound. Hard limits: the far-rows budget ≤ 64 and the 50 M-cell cap. The choice is deterministic (fixed sample), pinned like an explicit cell (rebuilds keep it) and printed as one line (`grid hash: cell … by occupancy/exact (legacy …): window median …`). `legacy`: keep the reader's cell — bit-identical to runs before 2026-09-22. The RESOLVED cell and the rule are always written to the output metadata (`grid_hash_cell`, `grid_hash_cell_rule` = occupancy / legacy / explicit): to repeat an old run exactly, pin `grid_hash_cell_size` to its metadata value, or set `legacy`. The sample is the mesh, not the seeds: a release confined to a region much coarser than the rest of the mesh may still prefer an explicit cell (`utils/check_grid_hash_cell.py` probes the seed positions). In exact mode the rule leaves the legacy cell only when the estimate predicts ≥ 2.75× on the scan cost — the mid-gap between the calibrated classes: quasi-uniform meshes (HEALPix twins 2.0–2.1×, CORE2 2.2×) keep the reader's cell, because there a smaller cell buys ~1.6× on the search in isolation, nothing measurable on the step of a global release, and costs at high latitude (+17–24 % at 80–88 °N, ×3.5 for seeds inside a land cap); structure-resolving meshes act: FESOM-C `sns_multi_m8` 0.058° → 0.014° (window 207 → 13 nodes, search 1.7×), the 11.5 M-node global FESOM2 mesh 0.145° → 0.051° (window 483 → 62, search 1.7–2.6×, 92 MB of hash offsets instead of 12), a synthetic estuary (0.0005° strip / 0.05° offshore) 0.05° → 0.0016° (×26 on the strip). A release confined to a refined region of a quasi-uniform mesh (the CORE2 Arctic: −28 % per step at 0.5°) still wants the explicit cell. Calibration table: `benchmarks/grid_hash_cell_rule_table.md`. |
| `exact_nearest` | `true` | Exact nearest-node anchor guard. The 3×3 grid-hash window can be non-empty and still miss the true nearest node (any closer node lies in the spherical cap of the found node's angular distance θ: θ in latitude, asin(sin θ / cos lat) in longitude — more than one cell at high latitude or with a small explicit cell); the anchor is then only near-nearest, the interpolation stencil differs and the trajectory diverges (measured: CORE2 Beaufort at `grid_hash_cell_size: 0.5`, 2.7 % of the element centres, 0.16 % of the statuses changed over 91 days). With `true`, every batch query and every fused kernel's evaluation site whose window cannot prove its hit runs the in-kernel exact search (the searched window widens until the certificate proves the anchor; only the polar rows near a pole); the 3-D RK2 barycentric kernels run the same in-kernel search (their flag-and-heal handshake serves only the guard-off empty-window case) — results are bitwise those of the unfused (exact) path. Exact for every anchor whose nearest node is within the mesh-derived budget (the longest element edge in cells + 2, so every point inside an element); a query farther than that is outside every element and keeps the best node seen. `rk45` anchors its adaptive substeps with the same in-kernel exact search. **Default `true` since 2026-09-12** — set `false` to reproduce earlier runs bit for bit (the approximate in-window anchor) TOGETHER WITH `grid_hash_cell_rule: legacy` (or the old run's pinned cell): since 2026-09-22 the default rule may change the cell in this mode too, and a different cell means different approximate anchors; the cost when on is the widened scan of the unprovable anchors only (0.005 % of the anchors at the auto cell, 0.1 % at 0.5° on the Beaufort run): measured with `benchmarks/exact_nearest_cost.py` (400 k particles, 8 threads, one fused step): +8 % with every anchor provable (structured mid-latitude mesh, automatic cell), +4 % for a global HEALPix nside-512 release (99 % provable), +25–75 % where half the anchors need a widened window (80–88° N, automatic cell; the fused 3-D RK2 kernel there: no measurable cost), ×4.5 with a cell three times below the node spacing, ×4.1 in the polar band 89–90° N (every cap reaches the pole; 0.02 % of a global release), +10 % for seeds far outside the mesh and +6 % for seeds inside a 20° land cap (both die this step); in every case the fused path stays 1.0–1.7× faster than the unfused one under the guard. Always written to the output metadata as `exact_nearest` (1 or 0). |
| `rotation` | `null` | Coordinate-frame rotation for pole-safe tracking, **FESOM2 + HEALPix + FESOM 1.4 + NEMO with `nemo_grid: cgrid` + MITgcm** (`fesomc` and NEMO `tpoint` reject it with `ValueError`). `null` = geographic frame, byte-identical to older versions. `"fesom2"` = the standard FESOM Euler angles (50, 15, −90) — computational pole over Greenland; use this for Arctic/transpolar tracking. A 3-list `[α, β, γ]` of finite angles in degrees is also accepted. Particle seeds are given in geographic coordinates and rotated in automatically; **output is always geographic**. A warning suggests `rotation: fesom2` when the mesh reaches beyond ±88° latitude without rotation (for MITgcm, wet cells touching or spanning a pole are refused without rotation). On HEALPix (2026-08-16) it is a pure runtime transform with rotated-pole guards (a wet cell straddling a rotated pole raises, naming where the poles landed) — docs/healpix.md §3. |
| `input_rotation` | `null` | **fesom14 only** (refused at load for every other `mesh.type`). The Euler angles `[alpha, beta, gamma]` in degrees — as in the model run's namelist — of the rotated frame a FESOM 1.4 **ASCII mesh** is stored in; the reader rotates the node coordinates back to geographic on load (convention of `core.rotation.euler_matrix`, as for `rotation`). Refused for a mesh from cell polygons (the data files' coordinates are geographic). Never guessed: a rotated mesh looks like a geographic one, so the reader warns when a global ASCII mesh (> 350° of longitude) without a node north of 85° N is loaded without it (a geographic FESOM mesh reaches the Arctic; a rotated one has its poles on land). The velocities of FESOM 1.4 mean output are written geographic. Independent of `rotation` (the frame KELP tracks in). |
| `healpix_zoom` | `null` | **healpix only.** Fallback zoom level (`nside = 2**zoom`) for stores that carry no healpix `crs` attributes (`grid_mapping_name: healpix` + `healpix_nside`, and `healpix_order`: `nest` or `ring`, `nest` when absent). When the attrs are present this key is not needed. Integer ≥ 0. |
| `nemo_grid` | `"tpoint"` | **nemo only** (stored in `MeshConfig.options` when building configs in Python: `MeshConfig(type="nemo", options={"nemo_grid": "cgrid"})`). `"tpoint"` = the T-point path (quads of T-points, face→T averaging, `uv_interp: barycentric`, 2-D, grid axes within 2° of E/N). `"cgrid"` = exact Arakawa C-grid (Delandmeter & van Sebille 2019): elements are the wet T-cells with their four F-point corners, u/v stay on the cell sides, no flow crosses a land side. Needs `glamf`/`gphif` + `tmask` in `meshpath`; **`numerics.uv_interp` becomes `side` by itself** (any other interpolator is refused; the older YAML spelling `nemo_cgrid` is still accepted in files). 2-D and 3-D (`mode.Fdrift3D`, z-levels with partial bottom cells; W from continuity, `ncinput_w` refused), rotated/curvilinear grids, regional boxes and global ORCA (seam and north fold detected from the coordinates, no key; raster edges are open, a particle that leaves ends OUTSIDE). Details: `docs/nemo.md` §2–4, refusals §6. |
| `nemo_partial_cells` | `"shrunk"` | **nemo only, `nemo_grid: cgrid` 3-D** (stored in `MeshConfig.options` in Python). Metres of the fractional level inside a partial bottom cell. `"shrunk"` (NEMO <= 4.2): the cell spans `[top, top + e3t_0]`, `z = top + s*e3t_0`. `"porous"` (NEMO 5): it spans the full reference layer, `z = top + s*e3t_1d(k)`. Only depth in metres differs (seeds' z -> s, output z): fluxes, W, lon/lat and the s-trajectories are identical; written to the output of a 3-D run as the attribute `partial_cells` (a 2-D run ignores the key). 3-D diffusion is refused with `"porous"` (`nemo.md` Sections 4b and 6). |
| `healpix_geometry` | `"dual"` | **healpix only.** Mesh mapping of the pixelation: `"dual"` = nodes are pixel centres (node-layout u/v ⇒ `uv_interp: barycentric` required); `"pixel"` = elements are the pixels themselves, nodes are pixel corners (element-layout u/v ⇒ the fused `leastsq` kernels and `edge_leastsq` apply). `"pixel"` is **2-D only in v1**: `sample_vars`, spatial Kh (em/m1) and `Fdrift3D` fail fast. See docs/healpix.md §1b. |
| `wet_mask_vars` | `null` | **healpix only** (another mesh type is refused: "mesh.wet_mask_vars applies to mesh.type healpix only"). One or two variable names of the `meshpath` store, e.g. `[uo, vo]`, whose finite values at record 0 on the tracked level form the wet mask, in place of the u and v found there; the store then need not hold `mode.var_u` / `var_v` (a listed name it lacks is refused naming the store). For runs whose tracked velocity is NaN in open water (sea-ice velocities): `meshpath` points at an ocean-velocity store of the same grid, and the reader checks before any output (and in `kelp info`) that `data.ncinput` has the same nside, ordering and cell count, naming both stores when not. Required by a pure-ice HEALPix run. Unset, the mask is built as before; the key enters the run record, the statistics compatibility record and the shared-fields tag only when set. See docs/healpix.md §2. |
| `crop_bbox` | `null` | **healpix only** (refused by `mitgcm`). Regional crop applied at mesh build: a pixel-centre test against `[W, E, S, N]` (degrees; `W > E` = a window crossing the dateline). A raw span `E − W ≥ 360` (e.g. `[-180, 180, S, N]`) means **all longitudes** (a pure latitude band); `W` and `E` that name the *same* meridian after wrapping (e.g. `[180, -180]` or `[350, -10]`) are ambiguous (0°- or 360°-wide) and are rejected with a pointer to the `span ≥ 360` form. The memory lever for zoom ≥ 10 — particles die at the crop edge like at any mesh boundary. |
| `levels` | `null` | **healpix only.** Vertical interface depths for stores whose level axis is bare indices (GRIB kerchunk streams, e.g. ng5): a FESOM `aux3d.out` path (line 1 = K, then K interface depths; the node-bathymetry tail is ignored) **or** an inline list of metres. In 2-D it also provides per-cell bathymetry (deepest finite level of the u column → interface depth), which the beaching depth criteria need; without it (and without a `deptho` variable in the store) `mesh.depth` is all zeros. Values are `abs()`-ed and must be strictly increasing. They are the K **interface** depths, not the K−1 layer mid-depths: in 3-D every vertical axis of the store is checked strictly against the full table (before any `mode.max_levels` cut) — w exactly K entries; u, v and the 3-D scalars read (`sample_vars`, the beaching dry mask) K−1, or K with an empty last level — and a mismatch is refused (u, v and w before any output file exists and in `kelp info`; `healpix.md` §2). A store that carries its own `level_interfaces_m` table uses it; a `levels` that differs from it is refused. |

## 5. `data` — input and output files

| Key | Default | Meaning |
|---|---|---|
| `ncinput` | `""` (required) | Velocity input: a single NetCDF file, a Zarr store, or (FESOM2 and FESOM 1.4) a **directory** of per-variable files; FESOM 1.4, NEMO, and MITgcm also take a glob pattern (NEMO and MITgcm also a list of paths/globs) — see §5.1 for exactly what gets opened. |
| `ncinput_u` | `""` | Separate u-velocity file(s) for readers whose `open_dataset` accepts `u_path` (such as `nemo`, for grid_U files when their names lack the `grid_T` token; grid_V: `ncinput_v`; `ncinput_w` is refused for `nemo`: W is recomputed). Refused for readers that do not take a separate u file (including `mitgcm`). |
| `ncinput_v` | `""` | Separate v-velocity file, for datasets where u and v live in different files. Empty = v is in `ncinput`. FESOM 1.4: more files, a directory or a glob, whose files simply join those of `ncinput`. MITgcm: a path, glob, or list for V when V lives in files of its own (`docs/mitgcm.md` §2). HEALPix: the one store that holds v, with `ncinput` as u's store (a list is refused; the checks in §5.1 and healpix.md §2, "Separate stores"). |
| `ncinput_w` | `""` | Separate vertical-velocity file (3-D). Empty = no W or W is in `ncinput`. Refused for `nemo` and `mitgcm` (W is computed from side fluxes). FESOM 1.4: as `ncinput_v`. HEALPix: the one store that holds w, checked like `ncinput_v`, not opened in a 2-D run (one warning); for a store without w, `utils/reconstruct_w_healpix.py` writes one (docs/w_reconstruction.md §6). |
| `ncinput_eta` | `""` | **healpix only** (other readers reject it). Separate ssh store for products whose velocity store carries no sea-surface height — the ng5 recipe: u/v from the 3-D store, `avg_zos` from the 2-D store. Empty = ssh is in `ncinput`, or a `3D`→`2D` filename sibling is auto-derived; if neither exists the run proceeds with eta = 0 (one warning). Both stores must share the exact same time axis (validated). |
| `ncinput_scalars` | `""` | Separate files or stores for scalar variables (and, on NEMO `cgrid`, `diffusion.var_az`). Supported on **`healpix`**, **`nemo` with `nemo_grid: cgrid`**, and **`mitgcm`**; refused for every other mesh type (including NEMO `tpoint`) when the data are opened. On **HEALPix**, one store or a list of stores is searched for `mode.sample_vars`, `statistics.variables`, primary scalars requested by physics modules, a pure-ice run's `conc_var`, and `beaching.dry_mask_var`: each comes from the first of these stores that holds it, else from `ncinput`, else the run is refused naming every store searched; every listed store is checked like `ncinput_v` (Section 5.1), and none is opened when the run reads no scalar (one warning). On **NEMO `cgrid`** and **MITgcm**, accepts a single file, a glob, or a list of files and globs: `data.ncinput` wins when a variable is present there, remaining variables (`mode.sample_vars`, `statistics.variables`, module primary scalars, and on NEMO `cgrid` `diffusion.var_az` from a `grid_W` file) are grouped per variable from the files of `ncinput_scalars` that hold them (unrelated files are not read further), timestamps must match U record for record, and the horizontal size must match the cell centres (`nemo.md` Section 3, `mitgcm.md` Section 2). An empty entry in a list is refused. Empty (default) = read from `ncinput`. |
| `inicloud` | `""` (required) | Initial particle positions: whitespace-separated text, one particle per row, `lon lat [depth] [release_sec] [weight] [cluster] [extra ...]` in degrees (+ metres positive down; + seconds; + the particle's weight; + cluster id; + optional extra columns from column 7 onward), `#` comments allowed. Depth column is optional (0 when absent). **Depth is positive downward:** a 3-D run with a negative depth (below −1e-6 m) is refused before any output and by `kelp info`; the particles would start at the surface. A 2-D run accepts either sign, since the depth column does not choose its layer. How the seeds lie on the mesh is printed at the start (`running.md`, "What the run says about its particles"). The optional 4th column is a **delayed-release offset in seconds** from the run start (default 0 = released immediately); see `time.n_pulses` / `time.pulse_interval`. The optional 5th column is the particle's **weight**, required with static `statistics.weights` (§7.1; depth and release offset must then be written, 0 allowed), optionally read at setup on every row (or none; mixed rows refused) by a module property declaring `initial_from="seed_weight"` such as `modules.bgc_traits`'s `bgc_n` (§8.6), and ignored otherwise. The optional 6th column is the **cluster id**, read only with `statistics.pairs`. Columns 7 and beyond (1-based) carry per-particle `float64` values read by physics modules whose `init_particles` kernels take `seed_column_<k>` (such as `modules.buoyancy` with `w_sink.source: seed_column` or `particle.<p>.source: seed_column`, §8.1; columns 1–6 must be present on each row, 0 allowed for unused columns). Coordinates are geographic even for rotated-frame runs. |
| `particle_offset` | `null` | Global index of the seed file's first particle in the full release, for a run over one SHARD of it (2026-10-04). Every random draw (diffusion, the vertical Az kick, stochastic beaching and resuspension) is keyed by `particle_offset + i`, so a sharded run with ONE common seed merges into exactly the unsharded run. `null` = the `# kelp particle_offset N` header that `utils/split_seeds.py` writes into every shard file, else 0. A value that disagrees with the header is refused. A pulsed release (`time.n_pulses > 1`, or `time.release_dates` with more than one date) is refused whenever a shard header or `data.particle_offset` is present, offset 0 included: it replicates the seed set, so the particles of a shard are not a block of the full release and their random draws would not be keyed as in the unsharded run. Run a pulsed release unsharded; `utils/split_seeds.py` reads only the seed file and cannot refuse it, but `kelp run` and `kelp info` do (`kelp info` prints `error: time: …` and exits with 1). An integer in [0, 2⁶³). Any comment before the data that mentions `particle_offset` or `particle-offset` (any case) must be exactly that header with ASCII digits (a near miss such as `particle_offset: 5` is refused, never read as 0; prose like "particle offset from the coast" is not affected). Stamped as the output attribute `particle_offset`, next to `random_draws` (0/1: whether the run draws random numbers at all). |
| `output_path` | `""` (in-memory) | Trajectory output. Backend chosen **by extension**: `.zarr` → Zarr v3, anything else → NetCDF4 (use `.nc`; a wrong extension is not rejected, it just writes NetCDF). Empty = keep trajectories in memory only (returned as `TrajectoryRecord` objects). The file follows output format 2 (`kelp_output_format = 2`: dimensions `trajectory`/`time`, CF calendar time, `release_*` variables) — layout in `io_and_time/output.md` §5. With `time.num_runs > 1`, each realization gets a suffixed file: `name_r0.nc`, `name_r1.nc`, … CLI `-o/--output` overrides. **Reading output mid-run:** a NetCDF4 file is HDF5-locked and unreadable by other processes until the run closes it (and a hard-killed run leaves it un-closed) — use `.zarr` (lock-free, readable as it grows) or `numerics.output_flush_every` (buffered NetCDF) to inspect partial results during a long run. |
| `time_averaging` | `null` (warn + guess) | Whether velocity records are time-averages (`"mean"`, e.g. FESOM2 monthly means) or instantaneous snapshots (`"instant"`, typical FESOM-C). `"mean"` shifts every file timestamp from the *end* of its averaging window to the window *midpoint* before any time interpolation, so it fits only means stamped at the window end; for means stamped anywhere else (e.g. at the window start) use `time_stamp` + `time_window` instead (next rows). **Always set this explicitly** — when omitted, KELP warns and guesses (`fesom2`, `healpix`, and `mitgcm` → `mean` — for MITgcm, state files and snapshots need `instant` — otherwise `instant`). The run and `kelp info` also warn when the value contradicts the `cell_methods` attribute of U in the files (`time: mean` read as `instant`, or `time: point` read as `mean`). Any other value raises `ValueError`. It is never set together with the stamp options: when any of `time_stamp`, `time_window` or `time_offset` is set, a set `time_averaging` is refused when the run starts (the options already place every record at the time it represents, and nothing shifts the axis again), and the output records `time_averaging = "resolved_from_options"`. **`fesom14`: leave it unset** — that reader resolves what time each record represents itself (next rows), nothing shifts its time axis again, and a set value is refused when the run starts; the output then records `time_averaging = "resolved_by_reader"`. |
| `time_stamp` | `null` | Where each record's time stamp sits in its averaging window: `start`, `centre` or `end`, or `instant` for snapshots; for every mesh type. Given together with `time_window` or not at all (refused at load otherwise). Each record then represents the CENTRE of its window (a mean) or its stamp (a snapshot), exactly — calendar months of different lengths included; the window is never estimated from the spacing of the stamps, and every record the convention implies must be there (a gap — a missing record, day, month or file — refuses the run). The run summary and `kelp info` print one `Record times` line with the first and last resolved instant, and the output carries each of `time_stamp`, `time_window` and `time_offset` that is set as a string attribute. **Every mesh type except `fesom14`**: set the two in place of `time_averaging` (refused next to them) whenever the stamps are not the end of the averaging window. `mean` assumes window-end stamps, so output stamped at the window START is placed one full window early under `mean` (a day for daily means, about a month for monthly means) and half a window early under `instant`; `time_stamp: start` with the matching `time_window` places it correctly. The time axis of the opened dataset — all its files joined, the HEALPix `ncinput_eta` store included — is resolved once, when it is opened; no midpoint shift follows, and the output records `time_averaging = "resolved_from_options"`. Refused with a message that names the record and the fix: a stamp that does not fit the convention, a gap, overlapping or duplicate records, a broken snapshot cadence (`instant`), a dataset without a `time` dimension or whose time axis carries no calendar dates, and `time.on_exhausted: cycle` with snapshots (`instant`) on a `calendar_month` or `calendar_year` cadence (a snapshot carries no averaging window, so the period after which such records repeat is not known; set `on_exhausted: stop`, or use a fixed-duration or `calendar_day` cadence; refused for `fesom14` too). Means over calendar months or years can cycle: they repeat after the sum of their averaging windows (`on_exhausted`, §6). **`fesom14`**: needed only for files that do not say what their stamps mean; when set, the two decide for every file, and a file's own time bounds or `output_schedule` are overridden with a warning naming the first record where they disagree. Without them the reader takes, per variable and file, the time bounds (`time.attrs["bounds"]`, e.g. the published CMIP6 files) or the raw writer's `output_schedule` attribute (stamps at the window ends, checked against the schedule), else refuses with a message naming these keys. All variables of a run must have the same records. See `io_and_time/time_axis.md` §3. |
| `time_window` | `null` | The averaging window of each record (with `instant`: the snapshot cadence): `calendar_month`, `calendar_year`, `calendar_day`, or a fixed duration `"<number> <s\|min\|h\|d>"` (e.g. `"5 d"`); for every mesh type, together with `time_stamp`. Windows are computed exactly in the calendar of the time axis (a `datetime64` axis is read in `proleptic_gregorian`): a January mean represents 16 January 12:00, a February mean 15 February 00:00 in a common year and 15 February 12:00 in a leap year. With a calendar window, a stamp must sit on a boundary of its window (`start`, `end`, `instant`) or at its centre (`centre`); any other stamp is refused (naming the first such record; see `time_offset`). Monthly windows are of unequal length, so a run on monthly means needs `numerics.temporal_interp: true` (discrete mode refuses irregular spacing). Under `time.on_exhausted: cycle`, means over `calendar_month` or `calendar_year` windows repeat after the sum of their windows — 365 d for the twelve monthly means of a common year, not 364.5 d — while snapshots (`time_stamp: instant`) on such a cadence are refused for every mesh type, `fesom14` included (`on_exhausted`, §6). |
| `time_offset` | `null` | A fixed shift `"<±number> <s\|min\|h\|d>"` (e.g. `"+12 h"`) added to the raw stamps before anything else, for stamps that all sit early or late by the same amount. **Every mesh type except `fesom14`**: only together with `time_stamp` and `time_window` (alone it is refused: these readers have no time bounds or output schedule for an offset to act on). Example: daily means stamped 23:15, one model step before the end of their day, are refused by `time_stamp: end` with `time_window: calendar_day` (the stamps are off the day boundary); with `time_offset: "+45 min"` each record sits at 12:00 of its day. **`fesom14`**: added to the raw stamps, the bounds and the epoch of every file; allowed alone. For raw-writer output of a job that started at a time of day other than 00:00: its stamps all sit early by that time of day, which the files cannot show, so the schedule check refuses them until the offset is given (from 0 up to, not including, 24 h there). |
| `ts_convention` | `"eos80"` | What the model's temperature and salinity variables are, accepted for every mesh type: `"eos80"` (potential temperature and practical salinity: FESOM2, FESOM 1.4, FESOM-C, MITgcm with an EOS-80 equation of state, and NEMO run with `ln_eos80`) or `"teos10"` (Conservative Temperature and Absolute Salinity: NEMO run with `ln_teos10`, or MITgcm run with TEOS-10). Values are matched exactly (case-sensitive; any other value, such as `EOS80`, `TEOS10` or `null`, is refused at load with `data.ts_convention must be 'eos80' (potential temperature and practical salinity: FESOM2, FESOM 1.4, FESOM-C, every model run with EOS-80) or 'teos10' (Conservative Temperature and Absolute Salinity: a model run with TEOS-10), got <value>`). Set it from the model run's namelist or documentation rather than from file labels, because some stores call the salinity "practical salinity" with units `g/kg` either way. Read by the derived densities of `statistics.derived` (§7.1, `statistics/quantities_and_sums.md` §6.3) and by physics modules that declare `reads_ts_convention()` (such as `modules.buoyancy` with a settling `law`, §8.1 and `buoyancy.md`, and `modules.biofouling`, §8.8 and `biofouling.md`); sampled trajectory scalars (`mode.sample_vars`) are written raw without converting them. Omitting the key and setting `eos80` explicitly produce the same run, compatibility record, and run record; `teos10` enters the `statistics` compatibility record (and the resume run record's `outputs.statistics`) inside each `derived` entry (`derived.<name>.ts_convention`) when `statistics.derived` is configured, and enters `run.data.ts_convention` in both the resume run record and the statistics compatibility record (plus the module's attribute, e.g. `buoyancy_ts_convention`) when a configured module reads it — so resumes and `legs`/`shards`/`jobs` merges refuse mixing `eos80` and `teos10` whenever either consumer is active. |
| `aux_streams` | `null` | Auxiliary streams: fields that are not in the ocean output (a shortwave flux, a chlorophyll field), each read from its own files on its own clock, for the physics modules that ask for them. A mapping from a stream name to its settings; see §5.2. Without the key (or with an empty mapping) nothing changes: no record carries it. |

### 5.1 Exactly which files get opened (`ncinput` discovery rules)

This is where implicit behaviour lives — read carefully, or avoid it entirely
by pointing `ncinput`/`ncinput_v`/`ncinput_w` at explicit files.

**Zarr detection** (everywhere a path is opened): a path is treated as Zarr if
it ends in `.zarr` or is a directory containing a `.zattrs` (Zarr v2) or
`zarr.json` (Zarr v3) file; otherwise NetCDF.

**FESOM-C (`mesh.type: fesomc`)** — no directory scanning at all:

- `ncinput` must be one file (or Zarr store).
- `ncinput_v` / `ncinput_w`, when set, must exist (`FileNotFoundError`
  otherwise) and are merged (`xr.merge(compat="override")`; on duplicate
  variable names the **first** dataset — `ncinput` — wins). Each must have a
  time dimension and cover every record of `ncinput` (extra records are
  dropped; compared as instants, so another epoch or unit, or a coarser
  cadence, is refused — a merge by label would pad the unmatched records with
  NaN; since 2026-10-04).
- Variables are then resolved by name inside the merged dataset (see
  `mode.var_*` in §2).

**NEMO (`mesh.type: nemo`; user page `nemo.md`)** — no directory scanning. `ncinput`, `ncinput_u`,
`ncinput_v` each take a file, a glob or a list of files per grid;
several files of one grid are joined along time (each decoded on its own epoch;
the joined axis must be strictly increasing, else `ValueError`). Without
`ncinput_u` / `_v` the grid_U / grid_V files are the
`grid_T` -> `grid_U` ... token swap of each `ncinput` file (file by file);
files without the token need the explicit keys. The existing pairing checks
(record count, timestamps) run on the joined axes and `data.time_stamp` /
`time_window` / `time_offset` apply to the joined one. `mesh.meshpath` may be a
`mesh_mask.nc` or a `domain_cfg.nc` (C-grid path: without `tmask` the 3-D mask
comes from `top_level` / `bottom_level`).

**MITgcm (`mesh.type: mitgcm`; user page `mitgcm.md`)** — no directory scanning.
`ncinput` (and `ncinput_v` when V lives in separate files) accepts a NetCDF file
or Zarr store, a glob pattern, or a list of paths and globs (`ncinput_u`,
`ncinput_w`, `ncinput_eta`, and `ncinput_scalars` are refused). Only the
variables the run uses (U, V, and any requested cell-centre scalars) are decoded
and joined along time per variable, ordered by each file's first timestamp (each
file decoded with its own epoch and calendar; non-increasing timestamps are
refused; split files are chunked one record at a time, and one level at a time
in 2-D). Unrequested variables and unrelated files matched by a glob are
ignored. U and V resolve by `mode.var_u` / `mode.var_v` or auto-detect
`UVEL`/`U`/`uVeltave` and `VVEL`/`V`/`vVeltave` (`UVELMASS`/`VVELMASS` are
refused). All variables of a run must share U's exact time axis and vertical
levels. `mesh.meshpath` is one NetCDF file or Zarr store holding `XG`, `YG`,
`hFacC`, `hFacW`, `hFacS`, `dxG`, `dyG`, `drF`, and `rA` (or `rAc`), which may
be the velocity file itself; see `mitgcm.md` §2 for merging split grid files.

**HEALPix (`mesh.type: healpix`)** — no directory scanning; three carriers,
detected from the path:

- `*.parq` / `*.parquet` / `*.json` → a **kerchunk reference store** opened
  via fsspec (`reference::` protocol, dask-backed); a lazy `import gribscan`
  registers the GRIB codec for GRIB-chunked products (ng5), and KELP
  installs a guard that maps null reference rows (absent chunks) to
  missing-chunk semantics. Anything else follows the usual Zarr/NetCDF
  detection.
- Variables resolve by `mode.var_*` override first, then aliases
  (`avg_uoe`/`uo`/`u`, `avg_von`/`vo`/`v`, `avg_zos`/`zos`/`ssh`).
- If `ncinput` lacks an ssh variable: `ncinput_eta` is opened when set, else
  a `3D`→`2D` filename sibling is tried, else eta = 0 (one warning). The two
  stores must share the exact time axis.
- **Separate stores** (2026-11; `healpix.md` §2): `ncinput` is u's store;
  `ncinput_v` and `ncinput_w` each name the one store that holds v or w (a list
  is refused), and `ncinput_scalars` one or more stores searched for the
  sampled variables and the beaching dry mask. Each separate store must have
  `ncinput`'s exact time axis, the same HEALPix grid when both carry `crs`
  attributes, and the same cells (`healpix_index` in both and equal, or in
  neither). Its variable is joined to the dataset (replacing one of the same
  name in `ncinput`; a vertical dimension of another size is renamed, e.g. to
  `level_w`) and its level axis is checked against the interface table like
  any other. A joined variable that has no data at a record the run reaches is
  refused at that record, not zeroed. `kelp info` names the store of every
  variable the run reads. `mesh.meshpath` may be u's store without v (the wet
  mask is then finite u alone). Until 2026-11 `ncinput_v` and `ncinput_w` were
  refused for HEALPix.
- **Regional extracts** made by `utils/extract_healpix_region.py` are
  consumed transparently (the reader finds `healpix_index` inside): point
  both `meshpath` and `ncinput` at the extract; no `ncinput_eta` (ssh was
  merged at extraction); `crop_bbox` composes as a further crop. An extract
  written with an interface table carries it (`level_interfaces_m`), so a
  3-D run on it needs no `levels`. A 3-D extract cut with
  `region.max_levels` by the extractor before version 1.1 (attribute
  `tool = "extract_healpix_region v1.0"`) runs as before, with a warning
  that names the bottom layer it does not use: extract the region again
  from the whole store to use that layer (`healpix.md` §4).

**FESOM 1.4 (`mesh.type: fesom14`)** — files are grouped by what they hold,
never by their names:

- `ncinput` (and `ncinput_v` / `ncinput_w`, whose files simply join) is a
  NetCDF file, a directory (its `*.nc` files, name order; hidden files
  skipped) or a glob pattern (e.g. `path/to/<member>/Omon/*/gn/*/*.nc` for a
  CMIP6 directory tree); every file must be readable NetCDF, its header is
  read, and the files holding each variable the run consumes are taken
  together — whatever the names (`<var>_<runid>_<YYYYMMDD>.nc` of the raw
  writer, the CMIP6 names, others). Other variables and files are ignored.
- Consumed: `mode.var_u` / `var_v` (`uo` / `vo`), in 3-D `var_w` (`wo`), the
  sea-surface height `var_eta` (`zos`) when some file holds it, every
  `mode.sample_vars` entry (`thetao`, `so`, …) and, with beaching enabled,
  `beaching.dry_mask_var`. A required variable that no file holds is refused,
  listing the variables the files hold.
- Each variable's time axis is decoded file by file (each file's own epoch and
  calendar) and resolved (the `fesom14` part of the `data.time_stamp` row of
  §5); then every consumed
  variable must have exactly the records of u — the same instants and windows.
  The default raw output writes `zos` daily and the velocities monthly, which
  is refused (the message suggests leaving `zos` out of `ncinput`).
- Refused with a message: FESOM 1.4 restart files (they hold `wpot` or
  `iter`: snapshots with u/v in the rotated model frame) and the older
  branch's `<runid>.<year>.oce.mean.nc` mean output (its writer is not part of
  FESOM 1.4, so neither its frame nor its time axis can be checked); files or
  variables of different layouts, levels or node coordinates; and a variable
  named `lon` or `lat` that is not a node coordinate the reader can check —
  in a file of a consumed variable, `lon` and `lat` must be one-dimensional
  along one horizontal dimension (`ncells`, `nodes_2d` or `nodes_3d`), both
  of them and along the same one (cell bounds such as `lon_bnds` are not
  affected); write them so or remove them from the file.
- The checks against the mesh (sizes, the level axis, node coordinates, the
  wet mask of record 0 of every variable) run right after, before any output
  file exists. Node coordinates count from any file that carries them, along
  any of its horizontal dimensions: next to vectors over the 3-D nodes, the
  `lon`/`lat` over the 2-D nodes of a `zos` file, or of the velocity files
  themselves, are compared with the mesh too. The tolerance is 1e-6°, or two
  spacings of the coordinates' own floating type at their magnitude when that
  is more (float32 coordinates near 180°: 3.05e-5°, still far below the
  distance between two nodes).

**FESOM2 (`mesh.type: fesom2`), `ncinput` is a file or Zarr store:**

- The file is opened directly; aliases `ua`/`u_vel` → `u`, `va`/`v_vel` → `v`
  are renamed when the standard name is absent.
- `ncinput_v`, when set and `v` is not already present: its `v` variable (or,
  failing that, its **first data variable, whatever it is**) becomes `v`.
- `ncinput_w`, when set and `w` absent: same rule (`w` or first data variable).
- An attached `ncinput_v` / `ncinput_w` is matched to `ncinput` record by
  record, by instant (datetime64 and standard-calendar cftime compare equal;
  numeric axes compare in their units): it may hold more records than
  `ncinput` (only `ncinput`'s are used; with dates even a finer cadence, e.g. a daily W next
  to a 2-day extract, sub-sampled with a warning — next to time MEANS over a
  longer window those are single-instant values, not means). For numeric time axes without an epoch a record of it
  inside `ncinput`'s span that is not one of `ncinput`'s records means
  another origin or unit and is refused; repeated stamps match only when both
  files repeat them identically; a file without a time dimension is refused.
  `ncinput_v` must cover every record of `ncinput`; `ncinput_w` may cover a
  contiguous block of them (a `utils/reconstruct_w.py` run with
  `time_range`; a gap inside its own range is another cadence and is
  refused), and a run that needs an uncovered record is refused when it reads
  it — a step also reads the next record (PCHIP the next two), so keep a
  margin. The NaN fill of the uncovered records is lazy (no extra memory).
  In a 2-D run (mode `Fdrift3D: false`) an `ncinput_w` that does not fit is
  skipped with a warning, since W is never read.
  Before 2026-10-04 xarray attached these files by label without a check, so a
  file on other stamps — a W written by `utils/reconstruct_w.py`, which then
  carried relative seconds — came out all-NaN; such W files must be
  regenerated (the tool now writes its source's own time coordinate).

**FESOM2, missing values** — zeros and fill values (NaN) below the bed are both
fine and give the same run; a value of `u`, `v` or `w` missing inside the water
stops the run at that record, with the variable, the time and the first node or
element in the message (`io_and_time/finding_files.md` §2).

**FESOM2, `ncinput` is a directory** — automatic discovery, in this order:

1. `u*.nc` (else `u*.zarr`) and `v*.nc` (else `v*.zarr`), each list sorted
   lexicographically — **only the first file of each list is used**. Missing
   u or v files → `FileNotFoundError`. Inside the chosen file, variable `u`
   (resp. `v`) is taken if present, else the first data variable.
2. Optionally `w*` and `ssh*`, same "first sorted match, named variable or
   first variable" rule. Each is matched to the chosen `u` file record by
   record (same rules as for `ncinput_v`/`ncinput_w` above; since 2026-10-04 —
   the assembly aligns by label and used to stretch the axis with NaN
   records): `v` must cover every `u` record; `w` may cover a contiguous
   block of them, and a `w*` file that does not fit is refused in 3-D (and
   when the reader gets no `mode` to tell) and skipped with a warning in 2-D
   (the prefix glob also catches files such as `wind_stress.nc`); an `ssh*`
   file that does not fit is skipped with a warning, and one that covers only a
   contiguous block of the velocity records is attached with a warning naming the
   records it lacks (they are NaN: `beaching.use_eta` sees no surface there).
   `data.ncinput_v` / `ncinput_w` are ignored (with a warning) when
   `ncinput` is a directory.
3. **Every remaining** `*.nc`/`*.zarr` file in the directory is then opened
   and merged so that `mode.sample_vars` can reach per-variable files
   (`temp.fesom.1958.nc`, `salt…`), with two guards: files whose *name*
   contains `mesh` (case-insensitive) are skipped, and only variables whose
   dims are all within the known FESOM2 set
   `{time, nz1, nz, nod2, elem, node, sigma, depth, level}` are merged
   (anything on an alien grid is silently dropped). Unreadable files are
   skipped with a `RuntimeWarning`, and so are variables that do not cover
   every record of the `u` file (another cadence or other stamps): they
   cannot be sampled along the trajectories, and merging them would pad the
   velocities with NaN records.

Pitfalls of directory mode (all verified against the glob logic):

- The patterns are **prefix globs**: `velocity.nc` matches `v*`,
  `wind_stress.nc` matches `w*`, `uv_combined.nc` matches `u*`. A stray file
  with an unlucky name silently becomes your velocity input.
- **Prefix-glob dirs read one file per variable.** Loosely-named files such as
  `u.1958.nc`, `u.1959.nc` → only `u.1958.nc` (sorted first) is read; no
  concatenation. Concatenate beforehand if you need a longer span.
- **Exact multi-year layout DOES concatenate** (FESOM2 only). When files follow
  the model's `<var>.fesom.<YYYY>.nc` naming and the run passes its `mode_cfg`,
  the reader recognises the per-variable/per-year layout and concatenates **all**
  years lazily onto one time axis (driven by the exact
  `var_u`/`var_v`/`var_w`/`var_eta`/`sample_vars` names; needs `dask`). See
  `io_and_time/finding_files.md` §2 "Multi-year directories" for the trigger, cadence
  fail-fast, and limitations.
- The merge in step 3 means *every* readable NetCDF/Zarr in the directory can
  contribute variables. Keep run directories clean, or use explicit file
  paths.

**Recommended explicit style** — no discovery, every file pinned:

```yaml
data:
  ncinput:    path/to/u.fesom.1958.nc
  ncinput_v:  path/to/v.fesom.1958.nc
  ncinput_w:  path/to/w.fesom.1958.nc     # 3-D only
  time_averaging: mean
```

(The single remaining implicit choice is the variable *name* inside each
file — pin those too with `mode.var_u/var_v/var_w/var_eta` if non-standard.
With explicit files on FESOM2 there is no way to attach extra `sample_vars`
files; sampling variables must live in one of the three files, or use directory
mode with a clean directory. HEALPix, NEMO `cgrid`, and MITgcm take separate
scalar files from `ncinput_scalars`.)

`kelp info config.yaml` prints the mesh statistics and the time range of
whatever was actually opened -- use it to verify a config before running. It
prints the `Run:` line of the run (`running.md`) and refuses, with the message
of the run and exit status 1, a seed file that does not exist, a `start_date`
outside the records, a `dt` unlike the records in discrete mode and one that
misses them in an interpolated RK run. It
opens the data as a run does, through the same helper: `ncinput` with
`ncinput_v`/`ncinput_w`, `ncinput_eta`, `ncinput_scalars` (HEALPix, NEMO
`cgrid`, and MITgcm, with the names the run reads as scalars plus `var_az` on
NEMO `cgrid`), the diffusion block when it reads a `var_az` field (FESOM2 and
NEMO `cgrid`), the `data.time_*` stamp options (passed to the `fesom14` reader,
applied to the opened dataset for every other one) and, for `fesom14` with
beaching enabled, `beaching.dry_mask_var`; it cuts
`mode.max_levels` from the levels (the `sigma:` line shows the file's count),
runs the reader's checks against the mesh on the kept levels, and runs
`readers.check_az_source` (refusing unsupported `var_az` readers, 2-D `A_z`,
missing variables, wrong layouts, and missing wet values in starting records
even without `dt`). For `fesom14`, and for
any other mesh type with `data.time_stamp` / `time_window` set, it also prints what
resolved the record times and the first and last resolved instant. For HEALPix
with separate stores it prints a `Separate stores:` block, one line per variable
the run reads with the store it comes from, and `wet mask: finite u` when
`mesh.meshpath` holds no v (`healpix.md` Section 2). When a reader attaches
`scalar_sources` from `data.ncinput_scalars` (NEMO `cgrid` and MITgcm), it
prints a `Separate files:` block listing each variable and its files. For 3-D
side-velocity runs with horizontal diffusion (`Kh > 0`), it also checks the
kick length against the shortest wet cell side (printing a warning if exceeded,
or noting that `numerics.dt` is needed when `dt` cannot be determined). The stamp-option
rules (`time_averaging` next to the options, the offset alone, and `on_exhausted: cycle`
with snapshots on a calendar month or year cadence, the last for `fesom14` too) are
refused before the mesh is read, as in a run. The refusal of discrete mode on a cycle
over averaging windows of unequal length, and the warning for a cycle on irregularly
spaced records without known windows (§6, `on_exhausted`), come only when a run starts.

### 5.2 `data.aux_streams` — auxiliary streams

Full guide (stream readers, clocks, calendars, coverage, cadence, units, vector
frames, `kelp info`, memory, limits, and module-author contracts):
`docs/aux_streams.md`. Ready example: `examples/config_dvm_field_light.yaml`.

A stream is a second data source with its own files, grid, time axis and cadence. A physics module asks
for a field of a stream by a **role** name (`swr`, `chl`, `u10`); the stream maps each role to the
variable(s) in its files. A stream no module reads is refused (`data.aux_streams.<name> is read by no
module; remove it`), also when the `modules` section is absent or empty, by `load_config`, `kelp info`
and `kelp run` before anything is read or written.

```yaml
data:
  aux_streams:
    atmos:                          # stream name: [a-z][a-z0-9_]{0,31}, not "primary", not both x and x_time
      reader: cf_latlon
      path: forcing/ssr_2005_*.nc   # relative paths: against the config file's folder
      variables:
        swr: {name: avg_snswrf, units: W m-2}
      time_stamp: end               # hourly means stamped at the end of their hour
      time_window: 1 h
```

The parser is strict: an unknown key is refused naming the valid keys, and every refusal begins
`data.aux_streams.<name>: `.

| Key | Default | Meaning |
|---|---|---|
| `reader` | required | `cf_latlon` (a CF latitude-longitude grid), `fesom2` or `healpix` (on the run's own mesh). Another registered reader is refused as "not a stream reader in this version"; an unknown name with the reader registry's message. |
| `path` | required | A file, a directory, a glob, a Zarr store, a kerchunk reference, or a list of these; `~` is expanded and relative paths are taken against the folder of the configuration file. A GRIB file (suffix `.grib`, `.grb`, `.grib2`, `.grb2`, or a file whose first four bytes are `GRIB`) is refused: convert it to NetCDF or Zarr first. |
| `variables` | required | A mapping from a role name (`[a-z][a-z0-9_]*`) to a variable name, a list of variable names (summed elementwise at load), or `{name: <name or list>, units: <units>}`. An empty mapping, an empty list or a name that is not a string is refused. |
| `time_averaging` | – | `mean` (end-stamped means moved to the midpoints between stamps) or `instant`; refused next to any of the three keys below, and as `none`. |
| `time_stamp`, `time_window`, `time_offset` | – | As `data.time_stamp` etc. (§5): each record at the exact centre of its window. `time_stamp` and `time_window` come together; the offset needs them. |
| `vector_frame` | `geographic` | The only value in this version; `grid` is refused ("grid-relative vectors are not rotated in this version"). |
| `lon_name`, `lat_name`, `time_name` | `null` | Coordinate variable names, `cf_latlon` only (refused with another reader). |
| `healpix_zoom` | `null` | An integer ≥ 0, `healpix` only, used when the store carries no `crs` (as `mesh.healpix_zoom`). |

Exactly one clock form is required: `time_averaging`, or `time_stamp` + `time_window`. A stream with
neither is refused, naming the common cases: model means stamped at the end of their window →
`time_averaging: mean`; a product stamped at the window start (as stores written from GRIB) →
`time_stamp: start` with its `time_window`; hourly means stamped at the end of their hour →
`time_stamp: end` + `time_window: 1 h`. The run's own `data.time_*` keys do not apply to streams.

**Records and output attributes.** With streams, the run record (resume) and the compatibility record of a statistics store
carry `data.aux_streams` (each stream's settings, every key, paths after resolution) and, in
`data_stat`, `aux_streams.<name>`: the name, size and modification time of every file of the stream, so
a resumed job with changed stream settings or files is refused. Trajectory output stamps
`aux_stream_<name>` (canonical JSON with each `path` entry reduced to its basename so shards and legs
in different folders compare equal in `utils/concat_trajectories.py`) and `aux_stream_<name>_time`.
The operational keys stay free. The shared snapshot cache tag does not change, and streams are never
placed in `numerics.shared_fields_dir`.

## 6. `time` — time window and realizations

| Key | Default | Meaning |
|---|---|---|
| `start_time_idx` | `0` | First file time index to read. |
| `n_steps` | `null` | Number of integration steps (**the preferred way** to set run length). Required unless `end_time_idx` or `start_date` + `duration_days` is given. In temporal-interp mode these are `dt`-sized sub-steps, not file steps. |
| `end_time_idx` | `null` | Legacy: last file index; converted to `n_steps = end_time_idx − start_time_idx` (in every entry point since 2026-10-04; the direct API added one step before). `n_steps` wins if both are set. Quirk kept for backward compatibility: with `time_dir: -1.0` (and no `n_steps`/`start_date`), tracking *starts* at `end_time_idx`. With `start_date` and neither `n_steps` nor `duration_days` it is refused at load (`kelp run` and `kelp info`): the length would ignore the record `start_date` resolves to — set `duration_days` or `n_steps`. |
| `start_date` | `null` | ISO datetime string (e.g. `"2020-01-15T00:00"`) resolved against the file time coordinate; overrides `start_time_idx`. Requires an interpretable time coordinate. Must match a file timestamp **exactly** unless `temporal_interp: true`, in which case the run may start between snapshots; outside the file range → error. Note: the match is done against the **raw timestamps stored in the file** — with `time_averaging: mean`, give the end-of-window timestamp as written in the file, not the window midpoint. With `temporal_interp: true` the run clock starts at the requested instant itself, exact stamp or not; in discrete mode the run starts at the record (under `mean` its window centre). Under `mean` the last stamp lies past the last window centre and keeps the record start (with a warning), and `start_time_idx: k` starts at the record's window centre, half a record before `start_date: <stamp k>`. **`fesom14`, and any mesh type with `data.time_stamp` / `time_window` set**: the file time coordinate is the resolved instants — the window centres of means — so a daily mean sits at 12:00 (a daily mean stamped D 00:00 with `time_stamp: start` represents D 12:00) and a discrete-mode `start_date` at 00:00 matches no record: use `temporal_interp: true` or a 12:00 start. Monthly means are a calendar month apart (irregular), which discrete mode refuses: they need `temporal_interp: true`. `kelp info` prints the first and last resolved instant. |
| `duration_days` | `null` | With `start_date`: run length in days (a finite number > 0), converted to `n_steps = duration_days · 86400 / dt` (it then overrides `n_steps`). Without `start_date` it is refused at load — set `n_steps`. |
| `on_exhausted` | `stop` | What happens when file time indices run out before `n_steps` is reached (validated at load, case-sensitive): `stop` (halt) or `cycle` (wrap around to index 0 — periodic forcing; useful to spin long runs from a short or single-snapshot file). Under `stop` a single record allows one step only; the run prints how many steps the records allow before it starts (`running.md`). Under `cycle` the forcing repeats after the span from the first to the last record plus the last interval, which is exact for equally spaced records; a single record repeats with period `dt`. Means over calendar months or years — `data.time_stamp` `start`, `centre` or `end` with `data.time_window: calendar_month` or `calendar_year`, or, for `fesom14`, the windows the reader takes from the files' time bounds or output schedule — repeat after the sum of their averaging windows instead: 365 d for the twelve monthly means of a common year (the old rule gave 364.5 d), and the interval from the last record to the first record of the next pass (December to January) is 31 d. When the windows differ in length, such a cycle needs `numerics.temporal_interp: true`; in discrete mode it is refused when the run starts, before any output, with a message naming `numerics.temporal_interp: true` (windows of equal length, such as the months of a `360_day` calendar, cycle in discrete mode too). Refused for every mesh type, `fesom14` included: `cycle` with snapshots (`data.time_stamp: instant`) on a `calendar_month` or `calendar_year` cadence, which carry no window, so the period after which they repeat is not known — use `stop`, or a fixed-duration or `calendar_day` cadence. Records whose windows are not known (set with `data.time_averaging`) keep the old rule; when they are irregularly spaced (monthly means under `time_averaging: mean`, for example), the run warns once that the period is exact only for equally spaced records and that `data.time_stamp` with `data.time_window` gives the sum of the windows. The output attribute `forcing_cycle_period` records the period used (`io_and_time/time_axis.md` §3 and `io_and_time/output.md` §5.2). |
| `num_runs` | `1` | Number of realizations. Each gets its own output file (`_rN` suffix) and its own diffusion realization id (different random kicks, same seed). |
| `run_interval` | `0` | File-time-index shift between consecutive realizations (realization k starts at `start_time_idx + k·run_interval`). Under `on_exhausted: cycle` a start index outside the records wraps by whole forcing periods (index `n_time + 1` starts one period after record 1, index `-1` one period before the last record). Under `stop` every start must be a record: a start outside `[0, n_time)` refuses the run before the first realization, naming `num_runs`, `run_interval`, the index and the range; `kelp info` refuses it with the same message (`error: <message>`, exit 1). With `start_date` and temporal interpolation each realization starts at the date shifted by the record times between the start indices, so a date between records can start a later realization past the last record although its index is a record: refused the same way under `stop`, naming `start_date`, `num_runs`, `run_interval`, the start time and the record times. |
| `n_pulses` | `1` | **Delayed/staggered release.** Re-release the whole seed set this many times (pulses) at the *same* coordinates, `pulse_interval` seconds apart: pulse `p` is released `p·pulse_interval` after the run start. With `release_dates` it is set to the number of dates; leave it out there. Total particles = `n_pulses × (seeds in inicloud)`. `1` (default) = single release. Composes additively with the per-particle `release_sec` seed column (pulse `p` adds `p·pulse_interval` to each seed's own offset). Release time is an offset from the run start (→ step index `round(sec/dt)`), so it behaves identically forward and backward. Frozen particles are written as NaN with status `not_released` until they activate; the output's `release_time` holds each particle's rounded release instant (`io_and_time/output.md` §5.3). `1` + `pulse_interval=0` + no seed column → byte-identical to no feature. |
| `pulse_interval` | `0.0` | Seconds between release pulses (see `n_pulses`). Must be `> 0` when `n_pulses > 1`, and 0 (or absent) with `release_dates`. |
| `release_dates` | `null` | **Release at calendar dates.** A list of ISO dates or date-times (`"2001-01-31"`, `"2001-01-31T06:00"`) on the calendar of the dataset's time axis. The whole seed set is released once at each date, one pulse per date, in place of `n_pulses × pulse_interval`; `n_pulses` becomes the number of dates. Quote the dates: unquoted YAML dates are accepted too, but a quoted string is read exactly as written. Refused at load: an empty list, a value that is not an ISO date, an explicit `n_pulses > 1`, any `pulse_interval` other than 0 and `num_runs > 1`. When the run starts, before any output, each date is placed on the run's step grid: it must equal `T_g0 + k·|dt|` in the run direction, with `k` a whole number (to `1e-5·max(|dt|, 1 s)` seconds) from 0 to `n_steps − 1`. `T_g0` is the start of global step 0: the time of the start record (its window centre under `data.time_averaging: mean`, so daily means start at 12:00 and dates at 00:00 lie off the grid when `dt` is one day), or, with `temporal_interp: true` and `start_date`, the start date itself. Refused: a time axis without a calendar epoch (units and calendar), a date that the calendar does not have (29 February on `noleap`), dates that do not increase in a forward run or decrease in a backward run, two dates on the same step, a date before the run start or after its last step, and a date off the step grid (the message names the two nearest valid instants). Pulse `p` is released at step `k_p`, plus each seed's own 4th-column offset; a single date at `T_g0` releases everything at the start, as a run without the key does. The output attribute `release_dates` holds the dates joined by commas, and `release_time` (`io_and_time/output.md` §5.3) gives each particle its date. `kelp info` prints the pulse table with the release step of each date (`running.md`). |
| `max_age_days` | `null` | **Maximum particle age.** Each particle moves for this many days after its own release and then stops for good with status `expired` (code 5). A finite number of days > 0 (checked at load). When the run starts it must be a whole number `N = max_age_days · 86400 / |dt|` of steps (to `1e-5·max(|dt|, 1 s)` seconds) and at least one step; otherwise the run is refused before any output, with the two nearest valid values in days. A particle released at global step `r` (its release step, 0 without a delayed release) moves in the steps `r … r+N−1` and is EXPIRED from the start of step `r+N`, before the integrator call: an ALIVE or SURFACED particle always; a BEACHED one when `numerics.beaching.resuspension` is not `never`, or when its reason is `LANDFAST` (`modules.sea_ice`, clearing the reason to `0`; with `never` any other stranded particle stays BEACHED); a SETTLED one when its reason is `GROUNDED` (`modules.iceberg`, clearing the reason to `0`); any other `SETTLED`, `RETIRED` and `OUTSIDE` stay as they are. A stranding or an exit in its last step of motion is therefore recorded as such. The first record written after step `r+N` (with `output_freq > 1`, the first record at or after it) shows the particle at its final position with status 5 and NaN velocities and sampled fields; later records show NaN positions with status 5, as for a particle not yet released. The integrators skip an expired particle, but it keeps its row in memory and in every record (`performance.md` §3). Output attributes `max_age_days` and `max_age_steps`; the `status` flags gain `5 expired` (`io_and_time/output.md` §5.1). Restarts store `N` (`load_restart(...)["max_age_steps"]`); `kelp run --resume` checks it automatically (and direct API callers check it with `tracking._validate_restart_max_age`), refusing another `max_age_days` or `dt` and the key added or removed, and `run_single_realization` refuses a restart state holding expired particles in a run without the key (`io_and_time/restarts.md` §6). The in-run statistics treat `expired` as an end state of its own (`statistics/clock_and_status.md` §4); a particle is retired only when its step `r+N` is a step of the run, so a run of `N + 1` steps with one release at step 0 closes every pending pass, open stay and open interval of the statistics in its last step (`statistics/clock_and_status.md` §4, "Closing every open interval inside the run"). `kelp info` prints the age in days and steps. `null` (default): no maximum age, and the run is byte-identical to one without the key. |

## 7. `statistics` — in-run statistics

An optional sixth section. With it the run accumulates, at every step and for
every particle, counts, status changes, section and depth-horizon crossings,
positions at given ages, fixed-point sums and products of sampled quantities,
level-set crossings with holds (with the instants of each hold row, sums of the
property changes of the confirmed events and the home rule), intervals on one
side of a level by duration and largest offset passed, labelled-region
entries/exits/stays, fixed-point moments at listed ages, a budget of the particles by status and
the separation of particle pairs, signed transports through the faces of a lon-lat grid (optionally split by particle groups or hash classes, summing particle weights
and logging interpolated properties on event rows), keeps per-particle tables
(the end record of every particle, the path length, extremes, exposure and
surface contact of each path, the position of each particle at given ages, the first line of a `crossings` item each particle reaches),
and writes the result into a statistics store (a Zarr directory) beside the
trajectory output. What each item computes, the store, the checkpoints,
merging, reading and post-run analysis helpers are described in
`statistics.md`; this section lists the keys. A complete example is
`examples/config_statistics.yaml`.

```yaml
statistics:
  grids:
    hp64: {healpix: 64}
  depth_bins:
    layers: [0.0, 100.0, 500.0, 1000.0, 6000.0]
  windows:
    month: {every: 1M}
  items:
    - name: presence
      type: counts
      by: [cell, depth, window]
      grid: hp64
      depth_bins: layers
      window: month
```

**The section is validated strictly**, unlike the five others: an unknown or
misspelled key, a value of the wrong type, an explicit `null`, a reference to a
definition that does not exist, an item option given without the `by` key it
belongs to (and a `by` key without its option) are all refused at load, by
`kelp run` and `kelp info` alike, with a message that starts with the dotted path of
the key (`statistics.items[2].grid: ...`) and ends with `valid: ...`. In this
version, when the run's `modules:` section declares `surfaced`, `settled`, or
`retired` (through a boundary outcome other than `clamp_alive` or a status
proposal), the six item types `field_events`, `field_excursions`, `regions`,
`age_moments`, `along_path`, and `pair_separation` are refused; every other
item type runs (`statistics/clock_and_status.md` §4). Definitions
that no item uses are allowed, with two exceptions: a calendar window (`every:`),
used or not, is refused on a time axis without a calendar epoch (§7.5), and
`weights` without an item with `weighted: true` is refused at load. Without the section the run is unchanged: nothing of
the statistics is imported, read or written.

### 7.1 Top-level keys

| Key | Default | Meaning |
|---|---|---|
| `output_path` | `<trajectory stem>_stats.zarr` | The statistics store; must end in `.zarr`. By default it lies beside the trajectory file and takes its stem (`tracks.zarr` → `tracks_stats.zarr`; a realization's `tracks_r1.zarr` → `tracks_r1_stats.zarr`). A given path gets `_r<N>` in its stem when `time.num_runs > 1`. Required when the run has no trajectory path. Relative paths resolve against the config file's directory. |
| `max_memory_gb` | `8` | Cap on the memory the statistics may use (GiB). The run prints its estimate at start and is refused before any output exists when the estimate is larger (`statistics/memory_and_cost.md` §11). |
| `job` | `0` | Integer key (≥ 0) of this run among independent jobs of one experiment; a `jobs` merge needs distinct keys (`statistics/merging.md` §8). |
| `trajectories` | `all` | Which trajectories the run still writes: `all` (every particle, the file is the file of the run without statistics), `none` (no trajectory file at all), `{every_nth: N}` (the particles whose global index is a multiple of N, under their global ids), or `{sample: p, seed: s}` (a deterministic hash sample of about the fraction `p` of the particles, `0 < p <= 1`, under their global ids; `seed`, an integer ≥ 0, is required when `p < 1`; one of `every_nth` and `sample`, not both). The statistics always see every particle (`statistics/store.md` §10). |
| `grids` | — | Named grids: `{healpix: nside}` with an optional `box: [lon0, lon1, lat0, lat1]`, `{lonlat: {lon: [start, stop, step], lat: [start, stop, step]}}`, or `{lonlat: {file: path}}` (§7.2). |
| `labels` | — | Named integer label maps on a grid: `{grid, file, var}`, `{grid, boxes: {name: box}}`, `{grid, polygons: path}`, or `{derived: {field, band_km, combine, entry_labels (optional)}, grid (optional)}` (§7.2; `statistics/places.md` §5.3). |
| `depth_bins` | — | Named lists of depth edges in metres, positive down, strictly increasing (`[0.0, 100.0, 500.0]`). |
| `age_bins` | — | Named age bins `{every_days: d, max_days: m}`; `max_days` a whole multiple of `every_days` (to 1e-9 relative, so decimal widths work: `every_days: 0.1, max_days: 0.3` is three bins). Age is counted from each particle's release. |
| `windows` | — | Named time windows: `{every: 1D}` (calendar days), `{every: 1M}` (calendar months), or `{every_days: N}` with an optional `origin: ISO date` (fixed windows of N days; default origin the start of the run's first step). Calendar windows need a calendar time axis. |
| `cohorts` | — | How release cohorts are formed: `{by: [...]}` with the keys `release_time`, `release_depth`, `release_label`, and the definition of each listed key (§7.3). Needed by every item with `cohort` in its `by`. |
| `weights` | — | `{quantum: q, units: text}` (static weights from the fifth seed column) or `{property: name, quantum: q, max: M, units: text}` (dynamic weights read every step from a `float64` record-scope `restart=True` property of an active module, such as `bgc_n` of `modules.bgc_traits`), summed in units of `quantum` (§7.4 `weighted`; `statistics/weights.md` §6.2). `quantum` is a finite number > 0; `units` is optional text; `max` is required with `property` and refused without it (`max >= quantum` and `rint(max / quantum) < 2⁵³`). Refused when no item has `weighted: true`. |
| `pairs` | — | `{max_cluster: m}`: particle clusters from the sixth seed column (`lon lat depth release_sec weight cluster`; 0 = unpaired, a positive integer = a cluster), every two members of a cluster being a pair, for `pair_separation` items (`statistics/pairs.md` §6.14). `max_cluster` an integer from 2 to 8, default 2 (`pairs: {}` is 2). Accepted without a `pair_separation` item (the column is then read, checked and recorded); a `pair_separation` item without it is refused. Without the key a sixth column is ignored. |
| `variables` | `[]` | List of model scalar variable names (e.g. `[thetao, so]`) appended to the run's internal read set for `sums` and `log_properties` without adding them to trajectory output (`statistics/quantities_and_sums.md` §6.3). Names match `[A-Za-z][A-Za-z0-9_]*` without `__`; built-in quantity names (including `dx`, `dy`, `separation`) and duplicates are refused. |
| `derived` | `{}` | Derived scalars `{<name>: {formula: sigma2_teos10, theta: t, salinity: s}}`, at most 16, computed from the endpoint samples of two different names of `variables` and taken wherever a name of `variables` is (`log_properties`, `sums` quantities and `delta_<name>`, `extrema`, a `face_transports` `vertical.variable`, `quantities`, `change_sums`); never read from the dataset. `formula: sigma2_teos10` (the only formula) is the TEOS-10 potential density anomaly at 2000 dbar in `kg m-3`, whose interpretation of `theta` and `salinity` follows `data.ts_convention` (§5): under `eos80` (default) `theta` is potential temperature and `salinity` is practical salinity (converted via Reference Salinity and `gsw_ct_from_pt`); under `teos10` `theta` is Conservative Temperature and `salinity` is Absolute Salinity taken directly. The units of `theta` come from its `units` attribute: `K`, `kelvin`, `Kelvin` or `degC`, `deg_C`, `degree_C`, `degree_Celsius`, `degrees_Celsius`, `celsius`, `Celsius`, `C`; anything else, or no attribute, is refused (§7.5). The units of `salinity` are not read, and the convention is never inferred from file metadata — set `data.ts_convention` from the model run's namelist or documentation. A name may not be a built-in quantity, a name of `variables` or of `fields` (`statistics/quantities_and_sums.md` §6.3). |
| `quantities` | `{}` | Named fixed-point rules `{<name>: {quantum: q, max: m}}` for `sums`, `age_moments`, `pair_separation` and `change_sums` (`statistics/quantities_and_sums.md` §6.3, `statistics/age_moments.md` §6.7, `statistics/pairs.md` §6.14). Built-in defaults exist for `u`, `v`, `w`, `z`, `age`, `u_eddy`, `v_eddy`, `dx` (`100.0`, `5.0e+7` m), `dy` (`100.0`, `5.0e+7` m) and `separation` (`100.0`, `2.1e+7` m; the pair separation `d` and its components `dx`, `dy` in a `pair_separation` item with `moments: true`). `quantum` and `max` are **required** for any scalar of `variables` used in a `sums` item (not required for `log_properties`) and for any `fields` entry used as `across` or `along` in an `age_moments` item (in the field file's units). `u_eddy` / `v_eddy` lock their quantum to `u` / `v` (setting `quantum` on them is refused; `max` may be set). Setting an entry for `age` is refused. The bounds `change_<p>` (the change of a property `p` of `change_sums`) and `delta_<name>` (the change of `name` over one step in a `sums` item) take `max` only (default: twice the `max` of `p` or `name`); their quantum is that of `p` or `name`, which must be a quantity with `quantum` and `max`. A derived scalar is a quantity when its entry sets both. `I_max = int(rint(max / quantum))` must be `< 2⁵³` (and `< 2³¹ − 1` for velocity components used by a `reference` or by `age_moments` with `velocity: true`). |
| `beyond_max` | `refuse` | What happens when a finite sample in a `sums`, `age_moments` or `pair_separation` (`moments: true`) item exceeds its quantity's `max`: `refuse` (stop the run at that step, binned or not) or `count` (exclude the sample from every sum of that item or block and increment its `beyond` counter per bin; `statistics/quantities_and_sums.md` §6.3–§6.4, `statistics/age_moments.md` §6.7, `statistics/pairs.md` §6.14). |
| `fields` | `{}` | Named static gridded scalar fields `{<name>: {grid, file, var}}` (§7.2; `statistics/places.md` §5.6). |
| `references` | `{}` | Named static mean-velocity fields `{<name>: {grid, depth_bins, file, u, v}}` for `u_eddy` / `v_eddy` in `sums` and `age_moments` (§7.2; `statistics/places.md` §5.6). `depth_bins` is required in 3-D runs and refused in 2-D runs. |
| `groups` | — | `{file: path, var: name}`: NetCDF file assigning a non-negative integer group (fitting in int32) to each particle (`particle`, optional `job`, and `var`), enabling `by: group` on every dense item type for two-pass analyses (`statistics/groups_and_classes.md` §6.8). Written from a first-pass store by `kelp.statistics.analysis.write_groups`. Both `file` and `var` are required. |
| `classes` | — | `{count: K, seed: s}`: put every particle into one of K hash classes (`2 <= K <= 64`, `seed` an integer ≥ 0, both required), enabling `by: class` on every dense item type but `pair_separation` and the class spread after the run (`statistics/groups_and_classes.md` §6.13). The classes are recomputed at every start and never checkpointed. |
| `end_record` | — | `true`: keep the end record of every particle (`end_n`, `end_status`, `end_reason`, `end_lon`, `end_lat`, `end_z`, `resuspensions`) as columns of the `_set` table, 38 bytes per particle (`statistics/per_particle.md` §6.12). `false` is the same as leaving the key out. |
| `seed_grid` | — | `{shape: [rows, columns]}` or `{shape: [levels, rows, columns]}`: declares that the rows of the seed file form a lattice in C order (columns fastest), `rows, columns >= 2`, `levels >= 1`, for the FTLE helper (`statistics/snapshots.md` §6.11). A single integer is refused. The product of the shape times `time.n_pulses` must equal the number of particles of the whole run, checked before any output; a shard needs the `shards_meta.npz` manifest beside its seed file. A seed file sorted with `utils/sort_seeds.py` is no longer in lattice order. |
| `headroom` | the full run: its particles (for a shard with `shards_meta.npz` beside its seed file, the whole release) × its planned steps | `{particles: P, steps: S}`: the size of the largest merged store this run will become part of, used for the integer-overflow check at start, in every merge and in `kelp info` when it knows the scope (`statistics/memory_and_cost.md` §11). Both integers ≥ 1. |
| `items` | — (required) | The non-empty list of statistics items (§7.4). |

**`trajectories: {every_nth: N}` on a gridded seed file.** The selection keeps the
particles whose global index is a multiple of N, whatever their position. On a seed
file written as a regular grid row by row, a row length that shares a factor with N
keeps whole columns or bands of the grid instead of an even sample. Choose N coprime
with the row length (no common factor), sort the seeds first with
`utils/sort_seeds.py`, or use `{sample: p, seed: s}`, whose selection does not depend
on the order of the seed file. The YAML integer `sample: 1` is read as `1.0` and keeps
every particle without hashing.

Names (of grids, labels, fields, references, bins, windows, variables and items)
are letters, digits and single underscores, starting with a letter
(`[A-Za-z][A-Za-z0-9_]*`, no `__`). Dates (`origin`, `every_steps_origin`) are ISO
dates `YYYY-MM-DD` or `YYYY-MM-DDTHH:MM[:SS]`, without a time zone or fractional
seconds. A box `[lon0, lon1, lat0, lat1]` needs `lon0 < lon1 <= lon0 + 360` and
`-90 <= lat0 < lat1 <= 90`; a box over the antimeridian is written with
`lon1 > 180`, e.g. `[170, 190, -10, 10]`.

### 7.2 Grids, labels, fields and references

| Form | Meaning |
|---|---|
| `{healpix: nside}` | HEALPix NEST pixels; `nside` a power of 2 from 1 to 2**29. Above `nside` 8192 a `box` is required. |
| `{healpix: nside, box: [lon0, lon1, lat0, lat1]}` | The pixels whose centres lie in the box (only a HEALPix grid takes a `box`; a box with no pixel centre is refused at run start). |
| `{lonlat: {lon: [start, stop, step], lat: [start, stop, step]}}` | A regular lon-lat grid. The three numbers are cell **edges**: the edges are `start + k·step`, and `stop − start` must be a whole number of steps. `lon` needs `start < stop <= start + 360`, `lat` needs `-90 <= start < stop <= 90`. A point exactly on an edge belongs to the cell that starts there. |
| `{lonlat: {file: path}}` | A lon-lat grid from a file whose 1-D `lon` and `lat` coordinates are the cell **centres** (regular to 1e-9 relative); the edges lie half a step outside them. |

A lookup file with centres −85.000, −84.975, …, 1.000 (step 0.025°) is the grid
`lon: [-85.0125, 1.0125, 0.025]`, or simply `lonlat: {file: <that file>}`
(`statistics/places.md` §5.1 has the rule at the edges and at the 0/360 seam).

| Label form | Meaning |
|---|---|
| `{grid: g, file: path, var: name}` | An integer variable of the file, `(layer, lat, lon)` or `(lat, lon)` on a lon-lat grid (centres as above), `(layer, cell)` or `(cell,)` on a HEALPix grid (a `cell` or `pixel` coordinate, when present, must hold the NEST pixel ids in ascending order). Values ≥ 0 are labels, −1 means no label. |
| `{grid: g, boxes: {name: [lon0, lon1, lat0, lat1], ...}}` | One label per box, in the listed order: a cell gets the label of the **first** box that holds its centre. One layer. |
| `{grid: g, polygons: path}` | A GeoJSON `FeatureCollection` of `Polygon` features with distinct `properties.name`; a cell gets the label of the first polygon that holds its centre. One layer. Each polygon is planar in its raw longitudes (holes by the even-odd rule); a centre is inside when it is inside at `lon`, `lon − 360` or `lon + 360`, so 170 … 190 holds −175 and a box from −180 to 180 holds every longitude. An edge spanning more than 180° of longitude (other than exactly 360°), e.g. an unsplit 170 → −170, is refused with its polygon, ring and edge named: split the polygon at the antimeridian (RFC 7946 §3.1.9) or write 170 … 190. |

An item takes a `grid` (with `by: cell`) or `labels` (with `by: label`), never both.
A label item counts once per label layer (dims `layer`, `label`), except
`field_events` with `label_per_entry: true` (§7.4).

| Static input | Form | Meaning |
|---|---|---|
| `fields.<name>` | `{grid: g, file: path, var: name}` | Static scalar field on grid `g`: dims `(field, lat, lon)` or `(lat, lon)` on a lon-lat grid (at least 2 × 2 centres, matching `g`'s centres to 1e-9 relative, never reordered; evaluated bilinearly, periodic on a 360° grid, NaN outside hull or beside any NaN corner), or `(field, cell)` / `(cell,)` on a HEALPix grid (full NEST length `12·nside²`, nearest pixel; refused by `field_events` and `age_moments`). CF scale/offset/fill applied. |
| `references.<name>` | `{grid: g, depth_bins: d, file: path, u: uname, v: vname}` | Static mean geographic velocity (`u` east, `v` north, m s⁻¹) on grid `g`: dims `(layer, lat, lon)` or `(layer, cell)` in 3-D (`depth_bins` required, `layer` length = bin count), `(lat, lon)` or `(cell,)` in 2-D (`depth_bins` refused). Decoded once at start to int32 using the quanta of `u` and `v`; finite values beyond the bound of `u` or `v` are refused at start (`statistics/places.md` §5.6). |

### 7.3 Cohorts

| Key | Meaning |
|---|---|
| `cohorts.by` | The cohort keys, a non-empty list of `release_time`, `release_depth`, `release_label`. Every key defined below must be listed here. |
| `release_time` | Without a definition: one cohort per release step (cohort column `release_step`). With `{bins_days: d}` and an optional `origin: ISO date`: one cohort per release-time bin of `d` days counted from the origin (default the start of the run's first step; column `release_bin`). |
| `release_depth` | Without a definition: one cohort per distinct release depth. With `{edges_m: [e0, e1, ...]}`: the release depth binned by these edges (−1 outside them). 3-D runs only: a 2-D run has no release depth and is refused when it starts. |
| `release_label` | `{labels: name, layer: k}`: the label of the release position; `layer` may be left out only when the labels have one layer (box labels: `layer` 0). Required when `release_label` is listed. |

The cohort of each particle is computed once, when it is released, and never
changes.

### 7.4 Items

Every item has `name` (unique), `type` and `by` (the dimensions of its counts, in
the listed order; optional with default `[]` for `field_events`, `regions`,
`age_moments`, `pair_separation`, `face_transports` and `field_excursions`),
and the options of its type:

| `type` | `by` keys | Options (default) |
|---|---|---|
| `counts` | `cell`, `label`, `depth`, `window`, `cohort`, `age`, `class`, `group` | `grid`, `labels`, `depth_bins`, `window`, `age_bins`; `status` (`alive`; or `alive_and_beached`, or a status list), `every_steps` (`1`), `every_steps_origin` (none), `min_follow_up_days` (none), `weighted` (`false`) |
| `failures` | `cell`, `label`, `depth`, `window`, `cohort`, `age`, `class`, `group` | `grid`, `labels`, `depth_bins`, `window`, `age_bins`; `weighted` (`false`) |
| `crossings` | `line`, `line_segment`, `direction`, `depth`, `window`, `cohort`, `age`, `class`, `group` | `lines` (required), `depth_bins`, `window`, `age_bins`; `max_piece_km` (`5.0`), `per_particle` (`false`), `log` (`false`), `log_properties` (`[]`), `first_of_set` (`false`), `weighted` (`false`) |
| `horizon_crossings` | `label`, `direction`, `window`, `cohort`, `age`, `class`, `group` | `depth` (required, metres positive down), `area` (none), `window`, `age_bins`; `log` (`false`), `log_properties` (`[]`), `weighted` (`false`) |
| `snapshots` | `cell`, `label`, `depth`, `window`, `cohort`, `class`, `group` | `grid`, `labels`, `depth_bins`, `window`; `ages_days` (required), `status` (`alive`; or `alive_and_beached`, or a status list naming `alive`), `per_particle` (`false`), `weighted` (`false`) |
| `sums` | `cell`, `label`, `depth`, `window`, `cohort`, `age`, `class`, `group` | `grid`, `labels`, `depth_bins`, `window`, `age_bins`; `quantities` (required, 1–16 names), `products` (`[]`), `reference` (required with `u_eddy` / `v_eddy`), `every_steps` (`1`), `every_steps_origin` (none), `min_follow_up_days` (none), `weighted` (`false`) |
| `field_events` | `hold`, `field`, `level`, `direction`, `depth`, `label`, `window`, `cohort`, `age`, `class`, `group` | `field` (required), `levels` (`[0.0]`, 1–1024 strictly increasing), `holds` (none, 1–16 entries), `depth_bins`, `labels`, `window`, `age_bins`, `label_per_entry` (`false`), `log` (`false`), `log_properties` (`[]`), `pending_capacity` (`1.0`), `stream` (`false`), `weighted` (`false`), `log_instants` (`false`), `change_sums` (none); at least one of `holds` or `stream` required; with more than one hold `hold` must be in `by` (and in `change_sums.by`), else refused |
| `regions` | `cohort`, `window`, `age`, `class`, `group` | `labels` (required), `source_labels` (`{labels: <item labels>, layer: 0}`), `window`, `age_bins`, `duration_bins` (none), `first_entries` (`true`), `first_entry_ages_days` (none), `per_particle` (`false`), `log` (`false`), `log_properties` (`[]`), `weighted` (`false`) |
| `age_moments` | `cohort`, `class`, `group`, `field_index` | `ages_days` or `age_bins` (exactly one required, 1–4096 ages), `displacement` (`false`), `across` (none), `along` (none), `velocity` (`false`), `reference` (none), `davis` (`false`), `weighted` (`false`); at least one of `displacement`, `across`, `velocity` required |
| `budget` | `window` (required), `cohort`, `class`, `group` | `window` (required), `every_steps` (`1`), `every_steps_origin` (none), `weighted` (`false`) |
| `along_path` | none (`by` is refused) | `path_length` (`false`), `extrema` (none, 1–16 names), `exposure` (none), `surface_contact` (none); at least one of them required; `weighted` is refused |
| `pair_separation` | `cohort`, `group` (optional, default `[]`) | `ages_days` (none, 1–256 ages; required with `separation_bins_km` or `moments`), `separation_bins_km` (none), `moments` (`false`), `scales_km` (none), `tau_bins_days` (none), `log` (`false`); at least one of `separation_bins_km`, `moments`, `scales_km` required; needs `statistics.pairs`; `weighted` and `class` are refused |
| `face_transports` | `window`, `cohort`, `class`, `group` (optional, default `[]`) | `grid` (required, a lon-lat grid), `faces` (`[east, north]`), `vertical` (none), `window`, `weighted` (`false`) |
| `field_excursions` | `field`, `level`, `side`, `release_side`, `label`, `depth`, `window`, `cohort`, `age`, `class`, `group` (optional, default `[]`) | `field` (required), `levels` (`[0.0]`), `offsets` (required, 1–64), `duration_edges_days` (required, 2–257), `depth_bins`, `labels`, `window`, `age_bins`, `label_per_entry` (`false`), `weighted` (`false`) |

The references go with their `by` key: `cell` ↔ `grid`, `label` ↔ `labels`
(except on `regions`, where `labels` is always required and `label` is not a
`by` key), `depth` ↔ `depth_bins`, `window` ↔ `window`, `age` ↔ `age_bins`
(except on `age_moments`, where `age_bins` names the sampled ages without `age`
in `by`); `cohort` needs `statistics.cohorts`, `group` needs
`statistics.groups` (refused without it), `class` needs `statistics.classes`
(refused without it: `by: class needs statistics.classes`), and `field_index`
needs `across`. A `budget` item must list `window` in its `by` (`a budget item
is by window`). A
key without its reference, or a reference without its key, is refused; `cell`
and `label` cannot split one item. A stream-only `field_events` item (no
`holds`) must have `by: []` and may not set `weighted: true`. A `field_events`
item with more than one hold must list `hold` in its `by` (and in
`change_sums.by`): each interval can count once per hold, so without the `hold`
dim the arrays would add the counts of every hold (refused, naming the item and
the number of holds; valid: add `hold` to `by`). One hold needs no `hold` key.

- `status` (counts, snapshots): which particles count as present — either one of
  the strings `alive` (default) and `alive_and_beached`, or a non-empty list of
  distinct status names from `alive`, `beached`, `expired`, `surfaced`,
  `settled`, `retired` (for `snapshots`, the list must include `alive`). The
  parser canonicalises every list into code order (`alive`, `beached`,
  `expired`, `surfaced`, `settled`, `retired`), storing `[alive]` as `"alive"`
  and `[alive, beached]` (in either order) as `"alive_and_beached"`, and any
  other list as a tuple of names (written as a list in the item's `status`
  attribute). Refused at load: any other string (write a list instead), an empty
  list, a non-string entry, a duplicate name, `outside` or `not_released` (never
  counted), an unknown name, and for `snapshots` a list without `alive`; refused
  against the run's statuses (`check_statuses`): `expired` without
  `time.max_age_days`, and `surfaced`, `settled` or `retired` when the run's
  modules do not declare them. A `counts` item counts every particle whose
  post-step status is in the set; a `snapshots` item counts those particles in
  `count` (or `outside`) at an age and puts every other particle that reaches
  the age into `ended` (`end_state` holds `beached`, `outside`, `expired` with
  `time.max_age_days`, and every declared module status not in the set; named
  `beached` or `expired` keep their `ended` columns, always 0).
- `ages_days` (snapshots, required): 1 to 256 ages in days after each particle's
  release, strictly increasing, each a whole number of steps (`ages_days · 86400 /
  dt`, to 1e-9 relative); refused at run start otherwise, with the nearest
  whole-step ages, and when two ages resolve to the same step. A particle is counted
  once per age, at the end of the step at which its age reaches it, by its status
  then: `count` (dims of `by`, then `snapshot_age`), `outside` (a `by` key without a
  bin), `ended` (`end_state`: `beached`, `outside`, `expired` in a run with
  `time.max_age_days`, and every declared module status not in the item's
  `status` set) and, with `cohort` in `by`,
  `no_cohort` (particles without a cohort); see `statistics/snapshots.md` §6.1 for the row sum
  that is the denominator of every fraction. The keys `age`, `age_bins`,
  `every_steps` and `min_follow_up_days` are refused on a `snapshots` item.
- `per_particle` (snapshots, default `false`): also keep where every particle was
  at each of its ages, a table `(particle, snapshot_age)` with `lon`, `lat`, `z`
  (3-D runs) and `state` (0 `not_reached`, 1 `alive`, 2 `beached`, 3 `outside`,
  then `expired` in a run with `time.max_age_days`, then every declared module
  status `surfaced`, `settled`, `retired` in code order; read codes by name from
  `position_states`), 25 bytes
  per particle and age (17 bytes in 2-D), and write the release columns
  `release_lon`, `release_lat`, `release_z`, `release_n` into the `_set` table
  (`statistics/snapshots.md` §6.11).
- `every_steps: N` (counts, sums, budget): count only the step ends on a sampling grid of every N
  steps, `every_steps_origin + k·N·dt`. Without `every_steps_origin` the grid starts at
  time 0 of the run's clock axis, the epoch of its time units: the forcing's first raw
  record, or its first resolved record when `data.time_stamp` / `data.time_window` or a
  FESOM 1.4 dataset resolved the record times (12:00, not 00:00, for daily means stamped
  at the window start); it is not a calendar epoch. Jobs on different datasets, and runs
  with `data.time_averaging: mean` whose `dt` equals the record interval (their first
  step starts half an interval before the first record), set the origin. `every_steps: 1`
  counts every step wherever the run starts; `N > 1` needs a run whose steps lie
  exactly on the sampling grid (refused at start otherwise).
- `min_follow_up_days` (counts, sums): count only the step ends that leave at least that
  many days to the planned end of the run (`time.n_steps`), so every counted step has
  the same follow-up. Not a key of `budget`, which counts every particle at every
  sampled step end.
- `window` (budget, required): the window definition of the required `window` key of
  `by`. A `budget` item counts every particle of the run, released or not, at every
  sampled step end by its status after the beaching hook: `count` with the `by` dims
  and `status` last (`not_released`, `alive`, `beached`, `outside`, `expired`
  in a run with `time.max_age_days`, and each declared module status `surfaced`,
  `settled`, `retired`), the scalar
  `outside` (step ends before the origin of a fixed window) and, with `cohort` in
  `by`, `no_cohort` (`window`, `status`) (`statistics/per_particle.md` §6.9).
- `path_length`, `extrema`, `exposure`, `surface_contact` (along_path): the columns of
  the item's table, one row per particle (`statistics/per_particle.md` §6.10).
  `path_length: true` sums the step segments into `path_m` (and, in 3-D,
  `path_vertical_m`), in metres. `extrema` lists 1 to 16 distinct names from `z`,
  `u`, `v`, `w`, the names of `statistics.variables` and the names of
  `statistics.fields` entries without a field dim; each name `q` adds `min_<q>`,
  `max_<q>`, `min_n_<q>` and `max_n_<q>`. Refused: a field with several entries, a
  name that is both a variable and a field, two names whose columns would collide
  (`q` and `n_q`), `z` or `w` in a 2-D run, `w` on a sigma mesh.
  `exposure: {labels: name, layer: k, decay_per_day: [d0, ...]}` names a label
  definition, its layer (required when the definition has more than one layer)
  and 1 to 16 decay rates per day, finite, ≥ 0 and strictly increasing; it adds
  `exposure_s` with the dims `(particle, region, decay)`, in seconds.
  `surface_contact` takes exactly one of `depth: z0` (a finite number ≥ 0, metres
  positive down) and `mld: name` (a name of `statistics.variables` holding the
  mixed-layer depth); it adds `first_contact_n`, `last_contact_n`,
  `contact_entries` and `steps_in_layer` and needs a 3-D run.
- `lines` (crossings): `{file: path.geojson}` (a `FeatureCollection` of `LineString`
  features with `properties.name` and the optional `properties.depth_range` and
  `properties.segment_ids`) or `{inline: [{name, coords: [[lon, lat], ...], depth_range: [lo, hi], segment_ids: [...]}]}`.
  `depth_range` (metres, positive down, `lo < hi`, 3-D runs only) restricts the line to
  crossings at depths in `[lo, hi)`; `segment_ids` (one integer ≥ 0 per vertex) names
  the edge each vertex starts (the `line_segment` dim; default: the edge index).
- `max_piece_km` (crossings): lines are cut into pieces of at most this length at
  start; the counts do not depend on it beyond rounding.
- `per_particle` (crossings): keep per particle and line the number of crossings
  (`count`), the net count (`net`: +1 per crossing in direction 0, −1 per crossing in
  direction 1) and the first and last crossing (time, direction, segment), as a
  table in the store (58 bytes per particle and line).
- `first_of_set` (crossings, default `false`): `true` keeps, for every particle, the
  first crossing of any of the item's lines that the item keeps (inside the line's
  `depth_range`), in the run's order of steps and, within a step, by `frac` and
  then piece: the table columns `first_hit_line` (int32, an index into the item's
  `line` coordinate, −1 for none), `first_hit_g` (int64, the step, −1),
  `first_hit_frac` (float64, NaN) and `first_hit_direction` (int8, 0 or 1 in
  physical time, −1), and the dense array `first_hit` (the dims of `count`) with the
  scalar `first_hit_outside` for a hit with a `by` key of −1; with `weighted: true`
  also `first_hit_weight` and `first_hit_outside_weight`. 21 bytes per particle,
  checkpointed; a restart without the columns is refused. `false` writes nothing
  more but makes the store format 2. Combines with `per_particle` and `log`
  (`statistics/transports.md` §6.17).
- `log` (crossings, horizon_crossings, field_events, regions): write one row per
  crossing (or, on `field_events`, one row per confirmed or unresolved pass of
  every hold with `log: true` into the named stream `holds`; on `regions`, one
  row per entry and per exit into the unnamed stream with subkey `(layer,
  region)`). Refused on a stream-only `field_events` item (no `holds`).
- `log_properties` (crossings, horizon_crossings, field_events, regions): list
  of forcing quantities drawn from `u`, `v`, `w`, `statistics.variables` and
  `statistics.derived` (no duplicates). Adds float64 columns `prop_<name>` interpolated linearly in
  `frac` between the particle's step-start and step-end samples (start sample
  for `regions` entries by release, end sample for `regions` exits and step-end
  entries; `statistics/quantities_and_sums.md` §6.3, `statistics/regions.md` §6.6). Refused without `log: true` (on
  `field_events`: without `log: true`, `stream` and `change_sums`).
- `area` (horizon_crossings): `{labels: name, layer: k}` or `{boxes: {name: box}}`;
  a crossing outside the area adds to `outside`, whether or not `label` is in `by`.
  `by: label` needs an `area`.
- `quantities`, `products`, `reference` (sums): `quantities` is a non-empty list
  (1 to 16 distinct names) drawn from `u`, `v`, `w`, `z`, `age`, `u_eddy`,
  `v_eddy`, `statistics.variables` and `statistics.derived`, or of `delta_<name>`
  changes; every listed scalar from `variables` or `derived` must have an entry in
  `statistics.quantities`. `delta_<name>` (`<name>` a scalar of `variables` or
  `derived` with `quantum` and `max`, or `z` in a 3-D run) sums the change
  `rint(x1/q) − rint(x0/q)` of `<name>` over each sampled step that starts and
  ends ALIVE; its bound is `statistics.quantities.delta_<name>: {max: m}` (default
  twice the `max` of `<name>`). Delta and plain quantities in one item are refused
  (`delta and plain quantities in one sums item`), and so is `delta_z` in a 2-D
  run. `products` is a list of pairs `[a, b]`
  whose names are in `quantities` (duplicate pairs are refused). `reference` names
  a `statistics.references` entry; required when `u_eddy` or `v_eddy` is listed
  and refused otherwise. `every_steps`, `every_steps_origin` and
  `min_follow_up_days` work as on `counts`; `status` is always `alive`
  (`statistics/quantities_and_sums.md` §6.4).
- `field`, `levels` (field_events): `field` names an entry of `statistics.fields`
  on a lon-lat grid (HEALPix fields are refused). `levels` (default `[0.0]`) is a
  list of 1 to 1,024 finite numbers, strictly increasing, in the field's units;
  the distinct level-set values `levels[k]` and `levels[k] ± D` (formed in exact
  decimal arithmetic) may not exceed 32,766.
- `holds` (field_events): 1 to 16 entries `{offset: D, days: T, hold: side |
  offset, candidate: first | any, log: true | false}` (`offset >= 0`, `days >= 0`;
  defaults `hold: side`, `candidate: first`, `log: true`). Refused: two entries
  equal in `(offset, days, hold, candidate)`, `hold: offset` with `offset: 0`, or
  `candidate: any` with `hold: side` or `hold: home`. Set `log: false` on `days: 0` sensitivity
  holds to avoid writing several times more rows (`statistics/field_events.md` §6.5).
  `hold: home` decides as `hold: side` and counts a confirmed event only when it
  changes the side the particle calls home (set at its first start with a finite
  value, never reset); the others go to `returned` and `returned_outside`, and
  with the `holds` stream every row carries `home_change` (1 kept, 0 returned or
  unresolved, −1 other holds).
- `log_instants` (field_events, default `false`): `true` adds to every `holds` row
  the level crossing that began its interval (`x_g`, `x_frac`, `x_lon`, `x_lat`,
  `x_z`), the position at the decision (`at_lon`, `at_lat`, `at_z`), the largest
  offset reached (`max_offset`) and each property at both instants (`x_prop_<p>`,
  `at_prop_<p>`); the `pending` table gains the instant columns. Needs `log: true`
  and a hold with `log: true` (`statistics/field_events.md` §6.5).
- `change_sums` (field_events, default none): `true` or `{by: [...], products:
  [[a, b], ...]}`: fixed-point sums of the change of each `log_properties` name
  (and of `z` in 3-D) from the level crossing to the decision of every confirmed
  event (`change_n`, `change_invalid`, `change_beyond`, `change_sum_<p>`,
  `change_sum_<a>__<b>`, `change_outside`). `by` (default the item's `by`) is a
  subset of the item's `by`; `products` (default the square of every property)
  are pairs of the properties. Every `log_properties` name must be a quantity
  with `quantum` and `max`; the bound of a change is `change_<p>: {max: m}`.
  Refused without `holds`, and in a 2-D run without `log_properties` or with `z`
  in `products` (`statistics/field_events.md` §6.5).
- `label_per_entry` (field_events, default `false`): when `true` (requires
  `by: label` and `labels`), reads the label of each event of field entry `k`
  from layer `k` alone and omits the `layer` dim from the dense arrays. Refused
  when the label map's layer count differs from the field's entry count.
- `pending_capacity` (field_events, default `1.0`): positive finite float giving
  the slot-pool capacity in pending records per particle (`C = ceil(capacity × P)`,
  zero when every hold has `days: 0`). A particle can hold multiple pending passes
  at once across levels and offsets (for example, 17 levels × 3 offsets with a
  1-day hold needed 1.17 records per particle on the cost benchmark, which uses
  `4.0`); if exceeded, the run stops cleanly with the last checkpoint intact, and
  because `pending_capacity` is excluded from the compatibility record, a resumed
  leg may raise it (`statistics/field_events.md` §6.5).
- `stream` (field_events, default `false`): `true` or `{offsets: [...], sample: p,
  seed: s}` to write the exploratory `values` and `status` streams. `offsets`
  defaults to the positive offsets of `holds` (none without `holds`: levels only;
  each offset must be finite and `> 0`). `sample` (default `1.0`, `0 < sample <=
  1`) selects particles by a 64-bit hash of global particle id and `job`; `seed`
  (integer `>= 0`) is required when `sample < 1` and refused when `sample == 1`.
- `source_labels`, `duration_bins`, `first_entries`, `first_entry_ages_days`,
  `per_particle` (`regions`): `labels` (required) defines the regions
  `(layer, label)`. `source_labels` (`<labels name>` or `{labels: <name>, layer:
  k}`; default `{labels: <item labels>, layer: 0}`) chooses one label layer
  (which may live on another grid) evaluated at the pre-step position to record
  entry sources (`layer` may be omitted only when the label definition has one
  layer). `duration_bins` names an `age_bins` entry and enables the `stays`
  array (binned at each stay's exit). `first_entries` (default `true`) keeps
  the visited bits and the `first_entries` array. `first_entry_ages_days: [lo,
  hi]` (`0 <= lo < hi`, refused when `first_entries: false`) restricts
  `first_entries` and the visited bits to entries in `[lo, hi)` days without
  changing the per-particle table. `per_particle: true` (default `false`) adds
  the nine `(particle, region)` summary columns (50 B per particle and region)
  to the end-of-store table alongside the `(particle, layer)` open-stay arrays
  (`statistics/regions.md` §6.6).
- `ages_days`, `age_bins`, `displacement`, `across`, `along`, `velocity`,
  `reference`, `davis` (`age_moments`): takes exactly one of `ages_days` (1 to
  4,096 strictly increasing ages in days) or `age_bins` (samples at each bin's
  upper edge, 1 to 4,096 bins); every age must resolve to a distinct whole
  number of steps of `dt`. At least one of `displacement: true`, `across:
  <field>` or `velocity: true` is required. `across` and `along` must name
  `statistics.fields` entries on lon-lat grids (HEALPix fields are refused),
  not collide with built-in quantities or `statistics.variables`, and carry
  both `quantum` and `max` under `statistics.quantities`; `along` requires
  `across` and the same number of field entries; `by: field_index` requires
  `across`. `reference` names a `statistics.references` entry (requires
  `velocity: true`; forms exact integer-difference eddy velocities). `davis:
  true` requires both `displacement: true` and `velocity: true`
  (`statistics/age_moments.md` §6.7).
- `ages_days`, `separation_bins_km`, `moments`, `scales_km`, `tau_bins_days`,
  `log` (`pair_separation`): `ages_days` lists 1 to 256 ages in days after the
  common release of a pair, strictly increasing, each a whole number of steps of
  `dt` (as on `snapshots`); it is required with `separation_bins_km` or `moments`
  and refused without both. `separation_bins_km`: 2 to 4097 edges in km, ≥ 0,
  strictly increasing, of the histogram `hist` of the separation at each age
  (half-open bins; a separation outside them goes to `hist_outside`). `moments:
  true`: the fixed-point count `n` and the sums `sum_d`, `sum_d__d`, `sum_dx__dx`,
  `sum_dy__dy`, `sum_dx__dy` at each age, in the quantity `separation`, with
  `beyond` under `beyond_max: count`. `scales_km`: 2 to 64 separation scales in km,
  > 0, strictly increasing, for the first crossings (`reached`, `completed`,
  `sum_tau`) of the finite-size Lyapunov exponent. `tau_bins_days`: 2 to 4097 edges
  in days, ≥ 0, strictly increasing, of the exit-time histogram `hist_tau` (needs
  `scales_km`). `log: true`: one row per scale passage, 39 B per row (needs
  `scales_km`). At each age the closed pairs are counted in `closed` by `cause`
  (`beached`, `outside`, and `expired` in a run with `time.max_age_days`)
  (`statistics/pairs.md` §6.14).
- `grid`, `faces`, `vertical` (face_transports): `grid` names a lon-lat grid of
  `statistics.grids` (required; a HEALPix grid is refused: `face_transports needs a
  lon-lat grid`). `faces` is a non-empty list of the face families `east` (faces on
  lines of longitude), `north` (faces on lines of latitude) and `down` (the edges of
  a depth-bin definition), each at most once, stored in that order; default `[east,
  north]`. `vertical` is absent, `{depth_bins: name}` (a name of
  `statistics.depth_bins`) or `{variable: name, edges: [e0, e1, ...]}` (a name of
  `statistics.variables` with at least two finite, strictly increasing edges);
  exactly one of `depth_bins` and `variable`, and `edges` only with `variable`.
  `down` needs `vertical: {depth_bins: ...}`, whose edges are its faces. The item
  writes signed int64 arrays `east` `([vertical,] lat, lon_edge)`, `north`
  `([vertical,] lat_edge, lon)`, `down` `(depth_edge, lat, lon)` after the `by` dims,
  and the unsigned `outside` on `face`; +1 is toward larger longitude, latitude and
  depth in physical time, also in a backward run (`statistics/transports.md` §6.15, §6.16, the
  latter for the divergence and the streamfunctions after the run).
- `offsets`, `duration_edges_days`, `side`, `release_side` (field_excursions):
  `field` and `levels` as on `field_events`; `offsets` (required) is 1 to 64
  numbers > 0, strictly increasing, in field units; `duration_edges_days`
  (required) is 2 to 257 numbers ≥ 0, strictly increasing, the edges of the
  duration bins in days. The item writes `intervals` with the dims of `by`, then
  `begin` (`crossing`, `start`), `end` (`crossing`, `gap`, `beached`, `outside`,
  and `expired` with `time.max_age_days`), `duration` and `offset` (the largest
  offset passed, `n_offsets + 1` bins), and `intervals_outside`. `by: side` bins
  the side of the interval and `by: release_side` the side at the particle's
  release (`below`, `above`); `label` is read at the interval's begin, `depth`,
  `window` and `age` at its end. A label set of several layers needs
  `label_per_entry: true`; intervals still open at the store end are not counted
  (`statistics/field_excursions.md` §6.20).
- `weighted` (every type but `along_path` and `pair_separation`): also sum the particle weights. Each count array gets an
  int64 twin with the same dims (`weight` beside `count`, `outside_weight`,
  `ended_weight`, `no_cohort_weight`, `no_field_weight`, `n_weight`,
  `returned_weight`, `change_n_weight`, `intervals_weight`,
  `invalid_weight`, `beyond_weight`, `failed_weight`, `unresolved_weight`,
  `from_start_weight`, `entries_weight`, `first_entries_weight`, `exits_weight`,
  `stays_weight`, `n_disp_weight`, `n_field_weight`, `n_vel_weight`,
  `n_davis_weight`, `*_outside_weight`) that adds the particle's integer weight
  `q_p = rint(w_p / quantum)` (half to even) where the count adds 1; on `sums`
  and `age_moments` the weighted fixed-point sums are `wsum_<q>` and
  `wsum_<a>__<b>` (`q_p·I(q)` and `q_p·I(a)·I(b)`). For static weights, `w_p`
  is the fifth column of the particle's seed row (`lon lat depth release_sec
  weight`, depth and release_sec written, 0 allowed; every pulse of a pulsed
  release carries the weight of its row). For dynamic weights
  (`statistics.weights.property`), `w_p` is the property's post-step value at
  each step end (no fifth seed column required for statistics; `q_p = 0` is
  accepted; `weighted: true` is refused on the interval items `regions`,
  `field_events`, and `field_excursions`). `weighted: true` needs
  `statistics.weights` and is refused on a stream-only `field_events` item.
  Zero and negative weights are allowed.
  `open_statistics` returns the count twins as float64 `raw · quantum`, and
  keeps `wsum_*` as int64 while deriving `wmean_*` (and `wmoment_*` / `wcov_*`
  on `sums`) from the raw integers (`statistics/weights.md` §6.2, `statistics/quantities_and_sums.md` §6.4, `statistics/age_moments.md` §6.7).

**Crossing counts in diffusive runs.** With horizontal or vertical diffusion
(`numerics.diffusion`) a particle's random walk crosses a line or a horizon many
times while it is near it, so gross crossing counts — the counts of a `crossings` or
`horizon_crossings` item summed over the two directions, the per-particle `count`
and the event rows — grow as `dt` shrinks, by roughly a factor √2 per halving of
`dt`. Net counts (direction 0 minus direction 1, the per-particle `net`), the first
and last crossing and the parity are stable: report net counts from diffusive runs.

### 7.5 What is refused when the run starts

Some combinations need the run, not the config alone; they are refused by
`kelp run` before any output exists. `kelp info` already refuses those the config and
the dataset's time axis decide alone: the 2-D keys of the first bullet except a line's
`depth_range`, the periodic window, the `along_path` refusals, a `seed_grid` against
the seed file, a calendar window on a time axis without
calendar epoch, `regions` `source_labels.layer` out of range, `age_moments`
`along`/`across` entry-count mismatch and velocity `I_max >= 2³¹ − 1`, the
`snapshots`, `age_moments` and `pair_separation` ages when `numerics.dt` is set in
the configuration (a configured `dt` that is not a finite number > 0 too), and the
refusals of the weight column and of the cluster column (including the shard rule
below) when the seed file exists, and the integer headroom check when it knows the
scope and the step length (`statistics.headroom` or the seed file, `statistics/memory_and_cost.md`
§11).

- `depth` in a `by`, a `horizon_crossings` item, a line with `depth_range`,
  `release_depth` in `cohorts.by`, `w` or `z` in `sums` or `log_properties`,
  `surface_contact` or `z` or `w` in `extrema` of an `along_path` item,
  `depth_bins` on a `references` entry, or `down` or `vertical.depth_bins` on a
  `face_transports` item in a 2-D run (`mode.Fdrift3D: false`);
  likewise a `references` entry without `depth_bins` in a 3-D run;
- `w` in `sums`, `log_properties` or `extrema` on a sigma mesh (`mesh.type: fesomc`,
  where vertical velocity is a dia-sigma flux);
- in a sea-ice run (`modules.sea_ice`, pure or two-state mode), any item type
  not extended for module statuses (`field_events`, `field_excursions`,
  `regions`, `age_moments`, `along_path`, `pair_separation`), and any
  horizontal-velocity quantity (`u`, `v`, `u_eddy`, `v_eddy` and their
  `delta_`/`change_` forms in `sums`, `log_properties` or `along_path`
  `extrema`, `age_moments` with `velocity` or `davis`, `statistics.references`,
  and `statistics.quantities.change_u`/`change_v` — refused at `load_config`,
  `kelp info` and run start; in a run with a `velocity_lock` writer the
  refusal states `the run locks particles to the ice velocity, so <item> would
  report another velocity than the run's`; `sea_ice/output.md` §8, §10.6);
- `change_sums` without `log_properties` or `z` in `change_sums.products`, and
  `delta_z` in `sums`, in a 2-D run;
- a `crossings`, `horizon_crossings`, `field_events`, `regions`, `age_moments`,
  `along_path`, `pair_separation`, `face_transports` or `field_excursions` item together with `numerics.periodic_lon` or `numerics.periodic_lat`
  (the periodic fold moves a particle without a path between its two positions);
- an `along_path` `extrema` field with several entries, and an `exposure` without
  `layer` on a label definition of several layers;
- a `seed_grid` whose product times `time.n_pulses` is not the number of particles
  of the whole run, or that a shard without its `shards_meta.npz` manifest declares;
- a `field_events`, `field_excursions` or `age_moments` item whose field is bound to a HEALPix grid
  (regrid to a lon-lat grid first); a `field_excursions` item whose label set has
  several layers without `label_per_entry: true`; a `field_events` item whose distinct
  level-set values exceed 32,766 or whose `label_per_entry: true` label layer
  count does not equal the field's entry count; a `regions` item whose
  `source_labels.layer` is missing on a multi-layer definition or out of range;
  an `age_moments` item whose `along` and `across` fields have different entry
  counts;
- a variable in `statistics.variables` absent from the dataset (probed before any
  writer opens), and the `theta` variable of a `statistics.derived` entry whose
  `units` attribute is missing or not one of the accepted spellings
  (`statistics.derived.<name>.theta: variable <v> has units '<u>'`, also by
  `kelp info` with the dataset);
- a calendar window (`every: 1D` / `1M`), or any ISO `origin` / `every_steps_origin`, on
  a dataset whose time axis has no calendar epoch;
- `every_steps > 1` on a run whose steps are off the sampling grid;
- a grid, label, field, reference or groups file that does not fit (a lon-lat grid whose
  `stop − start` is not a whole number of steps, a file whose centres are not
  regular or do not match the grid, a lon-lat field smaller than 2 × 2 centres, a
  HEALPix file in RING order, a box with no pixel centre, a reference whose
  `layer` count differs from `depth_bins` or whose finite values exceed the bound
  of `u` / `v`, a velocity quantum with `I_max ≥ 2³¹ − 1` when used by a
  `reference` or an `age_moments` `velocity` block, or a `groups` file whose
  variables, integer group values `>= 0`, `group_values` attribute, per-particle
  coverage for `(job, particle_offset .. particle_offset + n_particles)`,
  `trajectory_key`, per-job `n_particles`, `t_g0_hex` or `release_fingerprint`
  (which also covers the seed columns the run's modules read) do not match the
  run, or, in a run that draws random numbers, whose `realization` (recorded by
  `write_groups` for every first pass) is not the run's realization);
- the memory estimate (including resident snapshots of `statistics.variables` and
  sampler/item scratch) above `max_memory_gb`, and any accumulator that does not
  fit `headroom` (the message names a passing quantum or axis where applicable);
- `snapshots` or `age_moments` ages (including `age_bins` upper edges on
  `age_moments`) that are not a whole number of steps of the run's `dt` (the
  nearest whole-step ages are named), and two ages that fall on the same step;
- with static `statistics.weights` (without `property`): a seed row without the
  fifth (weight) column (the first such line is named), a weight that is not a
  finite number, a weight at or beyond 2⁵³ quanta (`|w / quantum| ≥ 2⁵³`), a
  non-zero weight that rounds to 0 at the quantum (their number and the smallest
  weight are named), and a weighted item whose sums could reach 2⁶³ over the
  `headroom` scope (largest term `max(1, max|q_p|)`; a coarser quantum is the way
  out);
- with dynamic `statistics.weights` (`property` and `max` set): `max` without
  `property`, `property` without `max`, `max < quantum`, `rint(max / quantum) >=
  2⁵³` (or overflowing to `inf`), `property` not naming a `float64` record-scope
  `restart=True` property of an active module, `weighted: true` on `regions`,
  `field_events` or `field_excursions`, a start or restart value that is not
  finite or exceeds `max` (also checked in `kelp info`), a weighted item whose
  sums could reach 2⁶³ using `max(1, rint(max / quantum))` as the weight term,
  and during the run any non-finite property value or `|w| > max` (which stops
  the run naming the smallest failing global particle index and step);
- with `statistics.pairs`: a seed row without the sixth (cluster) column (the first
  such line is named), a cluster id that is not a whole number from 0 to 2⁵³ − 1, a
  cluster with one member in the run (the id, the particle and its seed row are
  named), a cluster with more than `max_cluster` members, two members of a cluster
  with different release steps, cohorts or groups, a particle count that is not a
  multiple of `time.n_pulses`, and a shard (a `# kelp particle_offset` header,
  `data.particle_offset`, or an offset other than 0) whose `shards_meta.npz` beside
  the seed file does not list it or was written without `utils/split_seeds.py
  --keep-pairs`; a pair separation beyond the bound of `separation` stops the run
  under `beyond_max: refuse`;
- a resume whose weight column differs from the one the run started with (other
  values or another order; `weights.sha256 differs`) or whose cluster column differs
  (`pairs.sha256 differs`), a resume with a changed
  `fields`, `references` or `groups` file (SHA-256 provenance), or a resume from
  a restart missing a required state array (a crossing summary without `net`, a
  `field_events` restart missing `band`, `band_lo`, `band_hi`, `done` or
  `pending_*`, or with `log_instants` or `change_sums` one of `x_g`, `x_frac`,
  `x_lon`, `x_lat`, `x_z`, `x_ext`, `x_prop_<p>`, or with a home hold `home`, a
  `field_excursions` restart missing `band`, `begin_g`, `begin_frac`,
  `begin_kind`, `max_pass` or (with `label` in `by`) `begin_label`, a `regions` restart missing `open_region`, `open_entry_n`,
  `open_source`, `visited` or any per-particle column, an `age_moments`
  restart missing `turns`, `u_release` or `v_release`, an `along_path` restart
  missing one of its columns, a `snapshots` item with `per_particle: true` missing
  `pos_lon`, `pos_lat`, `pos_z` (3-D) or `pos_state`, or an end record missing one
  of its columns in the `_set` group);
- destinations that collide: the store, its restart file and the trajectory files of
  every realization must be distinct paths as the file system resolves them (a
  symbolic link in a directory is followed), and none may lie inside another (a
  `.zarr` destination or a trajectory file such as `out.nc/stats.zarr`).

Two refusals can also stop a run **mid-run** (leaving the last checkpoint
generation and its standalone restart intact): a finite `sums` or `age_moments`
sample beyond its quantity's `max` under `beyond_max: refuse` (likewise a
`delta_<name>` change or a `change_sums` change beyond its bound), and a
`field_events` step whose active pending passes exceed `pending_capacity`
(raise `pending_capacity` and resume from the restart).

The CLI's `-o / --output` moves the default store with the trajectory file
(`kelp run c.yaml -o other.zarr` writes `other_stats.zarr`); a given
`statistics.output_path` stays where it is.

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
    integrator, and diffusion scheme (`architecture.md` §1);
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
      mesh-frame coordinates themselves on a geographic mesh; formed once per
      only when a term reads them). A kernel of any of these five hooks that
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
- **Preflight, vertical column step, and `kelp info`.** Once the mesh, dataset,
  time axis, step, and seeds are known — and before any output is created —
  KELP runs `kelp.engine.preflight.preflight_modules`: it validates
  `numerics.diffusion.az_dt_sub_max` and `az_guard_f` when the vertical column
  step is active (a 3-D run whose modules write `velocity.vertical`,
  `boundary.surface`, or `boundary.bottom`), checks each module's optional
  `preflight(context)` and `attributes(preflight, run_substeps)` (refusing
  names outside `<module>_*`, names written by the core, `restart_*` or
  `aux_stream_*` names, or
  duplicate names across modules), refuses an `A_z` field (`var_az`) with the
  column step's kick on a reader the run refuses it on (with the run's own
  message, before the first record is read), determines the sub-step count
  `N_sub`, emits any guard or first-record `A_z` curvature warnings (an outer-step
  guard warns whenever `|dt|` exceeds its bound, also when no column step
  runs), and renders the compiled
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
  info` runs the same preflights on the run's clock, prints the sub-step, guard, curvature, attribute, and driver-
  folder lines (creating no folder, or printing `preflight: needs numerics.dt`
  when `dt` is unknown and preflight lines would print); a module-resolution
  refusal (like every configuration refusal of `load_config`) prints
  `error: <message>` on stderr, and a preflight refusal prints
  `error: <message>`, with `modules: ` in front of a message that does not
  start with `modules` or `data.aux_streams`; both exit with code 1 and no
  traceback.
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
  `column_dt_sub_s`, and with the `A_z` kick `column_az_guard_f`,
  `column_az_dt_sub_max_s`, `column_az_curvature_timescale_s`,
  `column_az_dt_sub_bound_s`) and each module's `<module>_*` attributes. (The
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
- **Built-in and runtime-registered modules.** `buoyancy` (§8.1), `dvm`
  (§8.2), `sea_ice` (§8.3), `windage` (§8.4), `stokes` (§8.5), `bgc_traits`
  (§8.6), `oil` (§8.7), `biofouling` (§8.8), and `regulated_sinking` (§8.9)
  are documented below; they are the built-in physics modules shipping in this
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

### 8.1 `modules.buoyancy` — settling and rising particles

`buoyancy` (`kelp.modules.buoyancy`, built-in module id `32`) gives each
particle its own vertical settling or rise speed `w_sink` (**m/s, positive
down**; negative values rise), applies surface and bed boundary outcomes
inside the vertical column step on top of the ocean vertical velocity `w` and
any vertical `A_z` diffusion kick, and optionally re-entrains surfaced
particles back into the water column (`reentrain`). The speed `w_sink` is
either prescribed once at release (`w_sink:`) or computed at the start of
every step from the particle's size, shape, and density and the local seawater
density and viscosity using one of nine published settling laws (`law:`; full
physics and guidance in `buoyancy.md`). Runs without `law` keep their exact
behaviour, capabilities, drivers, attributes, and records.

- **Per-particle property and persistence.** `w_sink` is declared as a
  `float64` per-particle property (`units: "m s-1"`,
  `long_name: "settling velocity, positive down"`, `to_write=True` by default),
  evaluated once at release (at fresh start for initially released particles
  and on the activation step for delayed releases) and kept fixed for the
  remainder of the run. It is carried in `state.extras`, written to restarts as
  `restart_extra_w_sink` (in standalone restart files and in the trajectory
  store's restart block when checkpoints are written), and restored on resume.
  It is also written as the `(trajectory, time)` trajectory output variable
  `w_sink` (`float64`, or `float32` under `numerics.output_float32: true`;
  `units = "m s-1"`, `long_name = "settling velocity, positive down"`,
  `comment = "per-particle module property"`, `coordinates = "lat lon z"`, fill
  NaN; listed under `output:        w_sink` in `kelp info`). At each record
  `w_sink` holds the particle's value wherever the recorded position is finite
  (`ALIVE`, `SURFACED`, `SETTLED`, `RETIRED`, `BEACHED`, `OUTSIDE`, and
  `EXPIRED` at its final position record) and NaN where the position is NaN
  (`NOT_RELEASED`, and `EXPIRED` on later records; `io_and_time/output_details.md` §5.5). It
  is carried unchanged across shards merged by `utils/concat_trajectories.py`,
  trajectory thinning, multi-realization files, and resumed legs.
- **Keys, defaults, and valid values:**

| Key | Default | Valid values and meaning |
|---|---|---|
| `w_sink` | *(required unless `law`)* | Mapping with `source` and that source's parameters (all speeds in m/s, positive down). Mutually exclusive with `law`. |
| `w_sink.source` | *(required)* | One of `constant`, `seed_column`, `uniform`, `normal`, `lognormal`. |
| `w_sink.value` | *(for `constant`)* | Finite real number (m/s, positive down). Every particle gets this speed. |
| `w_sink.column` | *(for `seed_column`)* | Integer `>= 7` (1-based column of `data.inicloud`; columns 1–6 are the seed file's own; tiled across pulses when `time.n_pulses > 1`). |
| `w_sink.low`, `w_sink.high` | *(for `uniform`)* | Finite real numbers with `high >= low`. Draws `low + (high - low) · u`, `u ∈ [0, 1)`. |
| `w_sink.mean`, `w_sink.sd` | *(for `normal`)* | Finite real numbers with `sd >= 0`. Draws `mean + sd · ξ`, `ξ ~ N(0, 1)`. |
| `w_sink.median`, `w_sink.sigma_ln` | *(for `lognormal`)* | Finite real numbers with `sigma_ln >= 0`. Draws `median · exp(sigma_ln · ξ)`, keeping the sign of `median` (a negative `median` yields rising particles). |
| `surface_outcome` | *(required)* | `clamp_alive` or `to_surfaced`. |
| `bed_outcome` | *(required)* | `clamp_alive`, `to_settled`, or `to_retired`. |
| `reentrain` | `null` | Optional mapping with `tau` and `depth` (`reentrain: null` means off, equal to omitting the key). Requires `surface_outcome: to_surfaced`; refused in backward runs. |
| `reentrain.tau` | *(for `reentrain`)* | Finite real number `> 0` (s; booleans refused). Mean re-entrainment timescale `τ`. |
| `reentrain.depth` | *(for `reentrain`)* | Two-element list or tuple `[d1, d2]` of finite real numbers (m below the surface, positive down; booleans refused) with `0 <= d1 < d2`. |
| `guard.layer_fraction` | `0.5` | Finite real number `c_w` in `(0, 1]` used in the layer-crossing guards `c_w · Δz_min / max|w_sink|`. |
| `seed` | `null` | Optional integer in `[0, 2⁶⁴)` (`bool` refused). When unset, omitted from the canonical configuration and falls back to `numerics.diffusion.seed` (default `0`). |

  Draws for `uniform`, `normal`, and `lognormal` use the counter-based stream
  `init_draw` (stream `0`, module id `32`) keyed by
  `(seed, real_id, pid, max(release_g, 0))`, so sharded runs and restarts draw
  identical values per particle. With `reentrain`, each step draws its two
  uniforms from one call on the counter-based stream `entrain` (stream `1`,
  module id `32`, component code `65568`) keyed by `(seed, real_id, pid, g)`
  (global step `g`), so splitting particles into shards, cutting and resuming a
  run, and changing the number of threads reproduce the same result bit for bit;
  `reentrain` adds no preflight draws and no per-particle state.
  Preflight (the warnings, the guard lines and the refusal of draws that are not
  finite) evaluates the `w_sink` draws of realization 0, which stands for the
  run; with `time.num_runs > 1` each later realization draws its own values from
  the same distribution, and these are not checked separately.

- **Boundary outcomes, statuses, and reasons:**

| Outcome | Boundary | Particle status | `failure_reason` | Behaviour |
|---|---|---|---|---|
| `clamp_alive` | surface or bed | `ALIVE` (`1`) | `NONE` (`0`) | Held at `z_top` or `z_bot` and remains active in the water column. |
| `to_surfaced` | surface only | `SURFACED` (`6`) | `SURFACE_HIT` (`3`) | Placed at `z = 0`; drifts horizontally at the sea surface, wraps across periodic domains, samples scalars, remains eligible for coastal beaching and `time.max_age_days` expiry, and keeps `vel_u`/`vel_v` with `vel_w` masked to NaN. |
| `to_settled` | bed only | `SETTLED` (`7`) | `BOTTOM_HIT` (`4`) | Placed at `z_bot` and stays immobile (on FESOM-C sigma meshes its depth follows the end-of-step bed `max(max(H, Dmin) - z0b_min, 0)` every step). |
| `to_retired` | bed only | `RETIRED` (`8`) | `BOTTOM_HIT` (`4`) | Placed at `z_bot` and stays terminal (never moves again). |

  Boundary crossings in the column step are strict (`z_next < z_top` or
  `z_next > z_bot`), so a particle sitting on a boundary with `w_sink = 0` does
  not trigger an absorbing outcome. Whenever either outcome is not
  `clamp_alive`, failure reasons are tracked automatically (even if
  `mode.track_failure_reason` is `false`), and the trajectory store's `status`
  flag attributes include the declared module statuses.

- **Surface-slick re-entrainment (`reentrain`):**
  - Requires `surface_outcome: to_surfaced` and a forward run; `reentrain: null`
    turns re-entrainment off and produces a run identical to omitting the key.
  - Runs in the `post_step` hook, after the periodic fold and the beaching hook
    and before the status resolver, proposing `ALIVE` (`1`) with reason `NONE`
    (`0`).
  - *Positive ownership and minimum residence:* only a particle that was
    `SURFACED` (`6`) with reason `SURFACE_HIT` (`3`) at the **start** of the
    step (after release and expiry) is eligible (`SURFACED` with any other
    reason belongs to another process and is left alone). A particle that
    surfaces during the current step stays `SURFACED` for at least the rest of
    that step; a particle that beaches (`BEACHED`) in the same step stays
    `BEACHED`; and a particle that expired (`EXPIRED`) at the step start is not
    re-entrained.
  - *Probability and residence bias:* each eligible particle re-enters with
    probability `p = 1 - exp(-|dt| / tau)`. Because a newly surfaced particle
    stays at the surface for at least one step end before its first trial, the
    mean residence is `1/p ≈ tau/|dt| + 1/2` step ends per surfacing, with a
    fractional residence bias of `(1/2 + θ̄) · |dt| / tau` (where `θ̄ ∈ [0, 1]`
    is the mean fraction of the surfacing step remaining after surface contact).
    Keep `|dt|` much smaller than `tau` (`|dt| ≪ tau`) so this bias stays small;
    preflight emits no warning for large `|dt| / tau`.
  - *Re-entry depth and column clipping:* when a particle re-enters, its depth
    is drawn uniformly in `[d1', d2']` with `d1' = clip(d1, z_top, z_bot)` and
    `d2' = clip(d2, d1', z_bot)` on the column at the particle's end-of-step
    (post-wrap) position (`z_top = mesh.z_levels[0]` and
    `z_bot = max(mesh.depth[nearest_node], z_top)` on z-level meshes;
    `z_top = 0` and `z_bot = max(max(H_p, Dmin) - z0b_min, 0)` from the step's
    end surface on FESOM-C sigma meshes). In a column shallower than `d1`,
    `d1' = d2' = z_bot` and the particle re-enters at the bed.
  - *Velocity masks, statistics, and resume:* on a re-entrainment record
    (`SURFACED → ALIVE`), `vel_u` and `vel_v` are finite and `vel_w` is NaN,
    with `failure_reason = 0` (`NONE`). In `statistics:`, `failures` counts
    `surfaced_to_alive`, `budget` counts post-hook statuses, `counts` and
    `snapshots` count re-entered particles as `alive`, `end_record` leaves
    `ALIVE ↔ SURFACED` transitions alone (neither an end nor a resuspension),
    and in `sums` plain quantities count every step ending `ALIVE` (including a
    `SURFACED → ALIVE` re-entrainment step at its re-entry position, as for a
    `BEACHED → ALIVE` resuspension), `delta_<name>` quantities count only
    `ALIVE → ALIVE` steps (never the re-entrainment step), and a step ending
    `SURFACED` is never summed (`src/kelp/statistics/sums.py:Sums.update`).
    `reentrain` enters the canonical configuration and run record, so
    `kelp run --resume` refuses a resumed job whose `tau` or `depth` changed.

- **Settling-law keys (`law` mode; see `buoyancy.md` for equations, validity ranges, and worked example):**

| Key | Default | Valid values and meaning |
|---|---|---|
| `law` | `null` | One of `stokes`, `cheng1997`, `cheng2009`, `zhiyao2008`, `dietrich1982`, `francalanci2021`, `maggi2013`, `waldschlager2019_symmetric`, `waldschlager2019_original`. Mutually exclusive with `w_sink` and `reentrain`. |
| `temp_var`, `salt_var` | *(required with `law` unless `fixed_water`)* | Non-empty names of temperature and salinity variables in the run's primary dataset, sampled once per step at the step start for `ALIVE` particles. `temp_var` must carry a kelvin (`K`, `kelvin`, `Kelvin`, offset `273.15`) or Celsius (`degC`, `deg_C`, `degree_C`, `degree_Celsius`, `degrees_Celsius`, `celsius`, `Celsius`, `C`, offset `0.0`) `units` attribute; salinity units are not checked. Interpreted by `data.ts_convention` (`eos80` or `teos10`). Mutually exclusive with `fixed_water`. |
| `fixed_water` | `null` | `{temp: <°C>, salt: <number>}` with finite real `temp` and finite `salt >= 0`, evaluated with `data.ts_convention` and depth `p [dbar] = z [m]` instead of sampling primary fields. Mutually exclusive with `temp_var`/`salt_var`. |
| `particle.<p>` | *(per law, required with `law`)* | `{source: constant, value: <float>}` or `{source: seed_column, column: <int >= 7>}`. Every law requires `a`, `b`, `c` (m, `a >= b >= c > 0`; a sphere is `a = b = c`) and `rho_p` (`kg m-3`, `> 0`); `dietrich1982` adds `powers` (`0 <= powers <= 6`, with `CSF = c/sqrt(a*b) > 0.2`); `maggi2013` adds `l_p` (`0 < l_p <= (a*b*c)^(1/3)`), `delta_f` (`1 <= delta_f <= 3`), `gamma_f` (`-0.2 <= gamma_f <= 0`), and checks `1 <= delta_f * ((a*b*c)^(1/3)/l_p)^gamma_f <= 3` (with `1e-12` relative round-off allowance on the `l_p` upper bound and fractal dimension bounds); `waldschlager2019_*` adds `is_fibre` (`0` or `1`) and `powers` (`0 < powers <= 6` where `is_fibre = 0`; optional when `is_fibre` is constant `1`). `francalanci2021` warns at preflight when `CSF < 0.068`. |

  With `law` and sampled water (`temp_var`/`salt_var`), two 1-D `(trajectory,)` `int32` counters are declared (`buoyancy_invalid_ts_steps` and `buoyancy_layer_cross_steps`, persisted in restarts, continuing across resumed legs, concatenated by `utils/concat_trajectories.py`, and totalled per leg in the run log as the running total so far); neither counter is declared with `fixed_water`. No static preflight guard limits the step in settling-law mode: `buoyancy_layer_cross_steps` reports the steps where `|w_sink| * |dt| > guard.layer_fraction * layer_dz`. Seed-column parameters are stored as `float64` `buoyancy_<p>` properties (`to_write=False`, `restart=True`); on `--resume`, already-released particles take their values from the restart while seed columns are still read and checked on every leg and used for delayed particles released in that leg. Settling laws require a 3-D z-level run (refused in 2-D and on FESOM-C sigma — via the kernel-input `layer_dz` check with sampled water, or via capability rows `buoyancy_v3_2d` / `fesomc_sigma` with `fixed_water`; sampled water also refuses `temporal_reconstruction: pchip` and HEALPix pixel geometry; supported on NEMO C-grid 3-D via row `side_3d_buoyancy_v3`, `nemo.md` §5b). Changing `data.ts_convention` is refused on resume and in both trajectory and statistics merges with a settling law, whereas in prescribed-speed (`w_sink`) runs without `statistics.derived` it changes nothing. Global attributes replace `buoyancy_w_sink_source`/`_params` with `buoyancy_law`, optional `buoyancy_variant`, `buoyancy_particle_sources`, `buoyancy_temp_offset`, `buoyancy_pressure`, optional `buoyancy_fixed_water`, and optional `buoyancy_ts_convention` (`teos10` only); see `buoyancy.md` §8.

- **Parse-time refusals** (all raised as `ValueError` prefixed with
  `modules.buoyancy: ` before any output and in `kelp info`):
  - missing `w_sink` (when `law` is unset), missing `w_sink.source`, missing source parameter, or
    missing `surface_outcome` / `bed_outcome`; setting both `w_sink` and `law`, setting `reentrain` with `law`, setting `temp_var`/`salt_var`/`fixed_water`/`particle` without `law`, setting both `temp_var`/`salt_var` and `fixed_water` (or only one of `temp_var`/`salt_var`), unknown `law`, or missing/extra `particle.<p>` keys for the chosen law;
  - unknown keys at the top level (`valid: w_sink, surface_outcome, bed_outcome, guard, seed, reentrain, law, temp_var, salt_var, fixed_water, particle`), inside `w_sink` or `particle.<p>` for the chosen source, inside `fixed_water` (`valid: temp, salt`), inside `guard` (`valid: layer_fraction`), or inside `reentrain` (`"reentrain: unknown key(s) ...; valid: tau, depth"`);
  - `dt_vert` (`"the sub-step of the vertical diffusion kick is a core setting; valid: the core key numerics.diffusion.az_dt_sub_max"`) and `guard.f` (`"the diffusion guard belongs to the vertical diffusion kick; valid: the core key numerics.diffusion.az_guard_f"`);
  - `reentrain` structure and value errors (checked after `w_sink`, `surface_outcome`, and `bed_outcome` are validated, and before the coupling check requiring `surface_outcome: to_surfaced` when `reentrain` is present):
    - non-mapping `reentrain` (`"reentrain: <v>; valid: a mapping with tau and depth"`);
    - missing `tau` (`"reentrain.tau is required; valid: a finite number of seconds > 0"`) or missing `depth` (`"reentrain.depth is required; valid: [d1, d2] in m with 0 <= d1 < d2"`);
    - invalid `tau` (boolean, non-real, non-finite, or `<= 0`: `"reentrain.tau: <v>; valid: a finite number of seconds > 0"`);
    - invalid `depth` (not a 2-element list or tuple: `"reentrain.depth: <v>; valid: [d1, d2] in m with 0 <= d1 < d2"`; element boolean, non-real, or non-finite: `"reentrain.depth[<i>]: <v>; valid: a finite number"`; negative or `d1 >= d2`: `"reentrain.depth: [<d1>, <d2>]; valid: [d1, d2] in m with 0 <= d1 < d2"`);
    - `reentrain` with `surface_outcome` other than `to_surfaced` (`"reentrain: needs surface_outcome: to_surfaced; valid: surface_outcome: to_surfaced, or leave reentrain out"`);
  - `w_sink.source: per_group` (`"KELP has no release groups; valid: seed_column (one value per seed row), or constant, seed_column, uniform, normal, lognormal"`) or any unknown `w_sink.source`;
  - invalid parameter values or types: booleans, non-real or non-finite numbers, `column` not an integer or `< 7` (`"columns 1-6 are the seed file's own"`), `high < low`, `sd < 0`, `sigma_ln < 0`, `guard.layer_fraction` outside `(0, 1]`, `seed` not an integer or outside `[0, 2**64)`, or an invalid outcome name (such as `to_settled` at the surface or `to_surfaced` at the bed).

- **3-D requirement, mesh support, and backward tracking:**
  - `buoyancy` requires a 3-D run (`mode.Fdrift3D: true`); a 2-D forward run
    (with or without `reentrain`) is refused by capability row `buoyancy_2d`
    (`"buoyancy needs a 3-D run (mode.Fdrift3D: true)"`), which runs before the
    2-D `post_step` refusal. A 2-D backward run with `reentrain` meets the
    backward status-proposals refusal first
    (`"modules.buoyancy: the status proposals alive/none cannot run backward (a proposed status change is not time-reversible); valid: a forward run"`),
    and a 2-D backward run with an absorbing outcome and no `reentrain` meets
    the module's backward refusal first (`"modules.buoyancy: backward tracking
    refused by the module (backward policy refuse)"`); either way the run is
    refused before any output.
  - Supported on FESOM2, FESOM 1.4, and HEALPix 3-D z-level meshes (capability
    row `default`), on 3-D side-velocity meshes (`mesh.nemo_grid: cgrid` and
    `mesh.type: mitgcm`, capability rows `side_3d_buoyancy` and
    `side_3d_buoyancy_v3`, `nemo.md` Sections 4b and 5b, `mitgcm.md` Section 6;
    with isotropic `uniform` horizontal diffusion and vertical `A_z` mixing),
    and on FESOM-C 3-D sigma meshes (capability row `buoyancy_sigma`: `"the
    vertical column step on the end-of-step sigma column"`, with constant
    `az_const` or no `A_z`). An `A_z` field (`numerics.diffusion.var_az`) is
    supported on FESOM2 z-level and NEMO `cgrid` 3-D runs; on other readers
    (including MITgcm) it is refused before output by `readers.check_az_source`,
    so use `az_const` there. Refused with `numerics.integrator: rk45`.
  - **Backward 3-D runs (`mode.time_dir < 0`)** are allowed only when both
    `surface_outcome` and `bed_outcome` are `clamp_alive` (and therefore without
    `reentrain`). Any absorbing outcome — including `to_surfaced` when paired
    with `reentrain` — is refused at module resolution naming the side and the
    outcome
    (`"modules.buoyancy: the <surface|bottom> outcome <outcome> cannot run backward (an absorbing outcome is not time-reversible); valid: clamp_alive at both boundaries in a backward run"`).
    When allowed, the column term is `w_sink * time_dir`, so sinking particles
    rise backward in time.

- **Preflight checks, warnings, guard lines, and attributes:**
  - *Surface level check:* `surface_outcome: to_surfaced` is refused in
    preflight on any z-level mesh whose first interface is not zero
    (`"surface_outcome: to_surfaced needs the sea surface at the top interface (z_levels[0] = 0); the mesh's z_levels[0] is <z0> m; valid: clamp_alive, or a mesh whose first interface is 0"`).
  - *Non-finite draws refusal:* if a drawing source (`uniform`, `normal`,
    `lognormal`) produces a non-finite speed (for example an overflowing
    `lognormal` with a very large `sigma_ln`), preflight refuses before any
    output: `"w_sink: the <source> source gives a value that is not finite for <N> of <P> particles (the first: particle id <pid>); valid: parameters whose draws stay finite"`.
    For `seed_column`, a missing seed file, a row with fewer than `column`
    entries, or a non-finite entry is likewise refused in preflight and in
    `kelp info`.
  - *High-speed warning (`|w_sink| > 0.1 m/s`):* emitted as a Python
    `UserWarning` on stderr (not printed inside the `Modules:` stdout block of
    `kelp info`):
    `"modules.buoyancy: |w_sink| > 0.1 m/s for <N> of <P> particles (the largest <w_max> m/s); w_sink is in m/s, positive down"`,
    or — for a `constant` source when no seed file is present (e.g. `kelp info`
    with empty `data.inicloud`) —
    `"modules.buoyancy: |w_sink| > 0.1 m/s (the constant value <v> m/s); w_sink is in m/s, positive down"`.
  - *Layer-crossing guards:* whenever `max|w_sink| > 0` and the mesh-wide
    minimum full layer thickness `Δz_min` is finite (on sigma meshes, smallest
    positive `|Δσ|` times median wet depth), preflight forms the bound
    `c_w · Δz_min / max|w_sink|` (keeping `n_sub = 1`; the module never raises
    `N_sub` on its own):
    - an outer-step guard warns whenever `|dt|` exceeds the bound (naming
      `dt = <bound> s` and noting that more sub-steps do not satisfy it);
    - when the vertical `A_z` kick is active, a sub-step guard also warns
      whenever `dt_sub` exceeds the bound (naming `N_sub = ceil(|dt| / bound)`).
    - For non-constant sources (`seed_column`, `uniform`, `normal`,
      `lognormal`), each warning line appends the count and percentage of
      particles whose own bound `c_w · Δz_min / |w_i|` the step strictly
      exceeds:
      `"; the dt[_sub] of <step> s exceeds the own bound of <N> of <P> particles (<share>%)"`.
      The `dt` bound from `max|w_sink|` is a log line only and is not stored as
      an attribute (it depends on the shard's particles).
  - *Global attributes:* every trajectory store of a buoyancy run carries eight
    shard-invariant attributes (ten when `reentrain` is configured):
    `buoyancy_surface_outcome`, `buoyancy_bed_outcome`,
    `buoyancy_w_sink_source`, `buoyancy_w_sink_params` (tuple of floats in the
    source's key order; `(column,)` for `seed_column`), when `reentrain` is set
    `buoyancy_reentrain_tau_s` (float, s) and `buoyancy_reentrain_depth_m`
    (tuple of two floats, m), `buoyancy_n_sub` (the run's `N_sub`),
    `buoyancy_dt_sub_s` (the run's nominal `dt_sub`),
    `buoyancy_guard_layer_fraction`, and `buoyancy_dz_min_m` (mesh-wide
    `Δz_min`).

- **Worked example (settling microplastics with vertical mixing):**

```yaml
mode:
  Fdrift2D: false
  Fdrift3D: true
  time_dir: 1.0
  w_positive: up

numerics:
  dt: 600.0
  integrator: rk2
  uv_interp: barycentric
  w_interp: barycentric
  temporal_interp: true
  output_freq: 6
  diffusion:
    enabled: true
    scheme: uniform
    az_enabled: true
    var_az: Av
    az_dt_sub_max: 60.0       # 10 column sub-steps per 600 s outer step
    seed: 12

mesh:
  type: fesom2
  meshpath: path/to/fesom.mesh.diag.nc

data:
  ncinput: path/to/output_dir/
  inicloud: seeds.dat
  output_path: microplastics.zarr
  time_averaging: mean

time:
  start_time_idx: 0
  n_steps: 144
  on_exhausted: stop

modules:
  buoyancy:
    w_sink:
      source: normal
      mean: 5.0e-4            # m/s, positive down (negative values rise)
      sd: 1.0e-3
    surface_outcome: clamp_alive
    bed_outcome: to_settled
    guard:
      layer_fraction: 0.5
    seed: 12
```

  For rising fish eggs (no absorption at either boundary), use a negative
  `w_sink` (for instance `source: constant`, `value: -1.0e-3`, or
  `source: seed_column`, `column: 7` with negative values in column 7 of
  `seeds.dat`) with `surface_outcome: clamp_alive` (or `to_surfaced` when
  `z_levels[0] == 0` and particles should stay at the surface) and
  `bed_outcome: clamp_alive`. For buoyant oil droplets that form a surface slick
  and are re-entrained by waves, pair a negative `w_sink` with
  `surface_outcome: to_surfaced`, `bed_outcome: clamp_alive`, and
  `reentrain: {tau: 3600.0, depth: [2.0, 3.2]}` (keeping `|dt| ≪ tau`).
  `to_surfaced` without `reentrain` keeps a particle at the surface for good,
  whatever the vertical diffusion (one line of the run log says so).

- **Validation:** unit, configuration, preflight, and capability checks live in
  `tests/test_buoyancy_module.py`; default-tier configured column runs
  (forward/backward return, FESOM-C sigma column following moving surface
  elevation, reduced reference replays, status/reason/statistics checks,
  sharding and `--stop-every` resume bitwise identity, and backward refusal)
  live in `tests/test_buoyancy_runs.py`; default-tier configured re-entrainment
  runs (residence per surfacing, exact draw replay, default-mode reasons,
  reduced oil-droplet smoke case, sharding, `--stop-every` resume, thread
  invariance, statistics items and velocity masks, refused resume on changed
  `tau`, and a sigma column following the moving end-of-step bed) live in
  `tests/test_buoyancy_reentrain.py`; slow-tier statistical validation
  against analytic and finite-volume advection–diffusion solutions (well-mixed
  column with and without sub-steps, closed-column equilibrium forward and
  backward, rising fish eggs, settling microplastics, oil droplets surfacing and
  re-entering after Nordam et al. (2023), mixed-layer residence, and a sigma
  column) lives in `tests/test_buoyancy_validation.py`.

### 8.2 `modules.dvm` — diel vertical migration

`dvm` (`kelp.modules.dvm`, built-in module id `33`, version `"1"`) moves each
active particle towards a target depth band `[z_t, z_b]` (**m, positive down**)
inside the vertical column step on top of the ocean vertical velocity `w`, any
vertical `A_z` diffusion kick, and any other `vertical_velocity` module:

```text
w_swim = clip(GAMMA · (z_t - z_refl) / dt_sub, 0, w_down)
       + clip(GAMMA · (z_b - z_refl) / dt_sub, -w_up, 0)
```

evaluated at the post-reflection depth `z_refl` of each sub-step. Above the
band (`z_refl < z_t`) the particle descends at up to `w_down`; below the band
(`z_refl > z_b`) it rises at up to `w_up`; inside the band `w_swim = 0`. When
an edge is closer than one sub-step's travel, the limiter cuts the speed so the
particle stops on the edge without overshooting or teleporting, and the factor
`GAMMA = 1 - 2^-51` (one minus twice the float64 machine epsilon) keeps the
rounded step `z_refl + w_swim · dt_sub` strictly short of an edge lying on the
sea surface or the bed so swimming alone never fires a boundary outcome. Each
band is clipped to the local water column `[z_top, z_bot]` (`[z_levels[0],
depth]` on z-level meshes; `[0, max(max(H_p, Dmin) - z0b_min, 0)]` on FESOM-C
sigma meshes), so a band deeper than the local bed collapses onto
`[z_bot, z_bot]` and the swimmer rests `ALIVE` on the bed.

The module declares no random stream, no boundary outcomes, no status
proposals, and no state; its only per-particle property is the optional
diagnostic `dvm_phase` (`write_phase: true`, `solar_switch` only), written to
trajectory output and never to restarts. Sharded, resumed, and multi-threaded
runs reproduce the uncut run bit for bit.

- **The three rules (`rule`):**
  - `solar_switch` (default): targets `day_band` while the sun's elevation `h`
    satisfies `sin h > sin h_c`, and `night_band` otherwise. A deeper
    `day_band` than `night_band` produces classical diel vertical migration; a
    shallower `day_band` produces reverse migration (daytime ascent and
    night-time descent; Bandara et al. 2021; Steidle & Vennell 2024). In
    continuous polar day (`sin h > sin h_c` throughout) or continuous polar
    night (`sin h <= sin h_c` throughout), no switching occurs and particles
    stay in the active band. The default `h_c = 0°` is the geometric horizon
    (without atmospheric refraction; the reference used for scattering-layer
    timing by Bianchi & Mislan 2016); `h_c = -6°` and `h_c = -12°` mark the
    starts of nautical and astronomical twilight — at high latitudes such as
    Kongsfjorden (79° N), classical migration continues into twilight until
    early December and restarts in early January (Last et al. 2016), which
    `h_c ≈ -12°` reproduces.
  - `isolume`: follows the depth
    `z* = ln(max(I_0, 1e-12 · i_pref) / i_pref) / k` where the surface light
    `I_0` attenuated by the coefficient `k` equals the preferred irradiance
    `i_pref` (Richards et al. 1996, Eqs. 9–10). The surface light is, by
    `light.source`, the clear-sky `I_0 = i_zen · tau(sin h)` (`solar`; `tau` is
    `sin h` by day and falls through the twilight to `i_s`, see below),
    the photosynthetically available part of a shortwave flux field
    `I_0 = f_par · swr` (`swr`), or a surface PAR field `I_0 = PAR_0` (`par0`);
    the attenuation is, by `attenuation.kind`, the constant `k = k_c`
    (`constant`) or `k = k_w + a_chl · max(Chl, 0)` from a chlorophyll field
    (`chl`; `k = k_w` where Chl is missing or not finite). Where the light is
    zero (night) the floor `1e-12 · i_pref` places `z*` above the surface, so
    the band clips to the surface. The particles target `[z* - deadband, z* + deadband]` clipped first to
    `[z_min, z_max]` and then to `[z_top, z_bot]`. Near sunrise and sunset the
    isolume can move faster than `w_down` or `w_up`, so swimmers lag behind it
    and catch up later (Richards et al. 1996).
  - `fixed_band`: swims towards a single constant band `band`, clipped to
    `[z_top, z_bot]`. Uses neither geographic un-rotation nor solar time
    (runs on any time axis, even without a calendar epoch or with an
    unsupported calendar, and its generated column driver omits `n_j` and
    `lon_geo`/`lat_geo`).

- **Keys, defaults, and valid values:**

| Key | Default | Rules | Valid values and meaning |
|---|---|---|---|
| `rule` | `solar_switch` | all | `solar_switch`, `isolume`, or `fixed_band`. |
| `w_down`, `w_up` | *(at least one required; the other equals it)* | all | Finite real numbers in `[1e-5, 0.3]` m/s (maximum descent and ascent speeds; typical values range from ~0.5 mm/s for copepod nauplii (Johnsen et al. 2014) and ~2 mm/s for small zooplankton (Richards et al. 1996) through ~10–16 mm/s in ADCP zooplankton communities (Cisewski et al. 2010) to 6.5–7.6 cm/s for sound-scattering layers (Bianchi & Mislan 2016)). |
| `day_band` | *(required)* | `solar_switch` | Two-element list or tuple `[z_t, z_b]` in m with `0 <= z_t <= z_b` (not compared with `night_band`). |
| `night_band` | *(required)* | `solar_switch` | Two-element list or tuple `[z_t, z_b]` in m with `0 <= z_t <= z_b`. |
| `h_c` | `0.0` | `solar_switch` | Finite real number in `[-18, 10]` degrees (solar elevation threshold). |
| `i_pref` | *(required)* | `isolume` | Finite real number `> 0` (preferred irradiance, in the units of the light: those of `light.i_zen` for `solar`, `light.units` for `swr` and `par0`). |
| `light` | *(required)* | `isolume` | Mapping with `source` and the keys of that source: `solar` takes `i_zen` and optional `i_s`, `epsilon`; `swr` takes `stream`, `units` and optional `f_par`; `par0` takes `stream` and `units`. |
| `light.source` | *(required)* | `isolume` | `solar` (clear sky), `swr` (a shortwave flux field), or `par0` (a surface PAR field). |
| `light.i_zen` | *(required)* | `isolume`, `solar` | Finite real number `> 0` (clear-sky surface irradiance with the sun at zenith, in the units of `i_pref`). |
| `light.i_s` | `1.0e-6` | `isolume`, `solar` | Finite real number in `[0, 1)`: the light of the night as a fraction of `i_zen` (the full moon gives about `2e-6`). |
| `light.epsilon` | *(not set)* | `isolume`, `solar` | Finite real number `> 0`: takes the smoothing at the horizon of Richards et al. (1996, Eq. 8) in place of the twilight. Their `1.0e-3` leaves far too much light at night (below). |
| `light.stream` | *(required)* | `isolume`, `swr`/`par0` | The name of an entry of `data.aux_streams` (§5.2) whose role `swr` (source `swr`) or `par` (source `par0`) gives the light. |
| `light.units` | *(required)* | `isolume`, `swr`/`par0` | `W m-2` or `umol m-2 s-1`: the units of `i_pref` and of the light field (checked against the field's `units`; KELP converts no units). `swr` is in `W m-2` only (`umol m-2 s-1` is refused: there is no conversion). |
| `light.f_par` | `0.43` | `isolume`, `swr` | Finite real number in `[0.4, 0.5]` (the photosynthetically available fraction of the shortwave flux). |
| `attenuation` | `{kind: constant, k_c: 0.04}` | `isolume` | Optional mapping with `kind` and the keys of that kind: `constant` takes `k_c`; `chl` takes `stream` and optional `k_w`, `a_chl`. |
| `attenuation.kind` | `constant` | `isolume` | `constant` or `chl`. |
| `attenuation.k_c` | `0.04` | `isolume`, `constant` | Finite real number in `[0.02, 2]` m⁻¹ (constant diffuse attenuation coefficient). |
| `attenuation.stream` | *(required)* | `isolume`, `chl` | The name of an entry of `data.aux_streams` whose role `chl` gives the chlorophyll in `mg m-3`. |
| `attenuation.k_w` | `0.04` | `isolume`, `chl` | Finite real number `> 0` m⁻¹ (attenuation of clear water). |
| `attenuation.a_chl` | `0.03` | `isolume`, `chl` | Finite real number `>= 0` m² per mg Chl (specific attenuation of chlorophyll). |
| `deadband` | `0.0` | `isolume` | Finite real number `>= 0` m (half-width around `z*` for depth hysteresis). |
| `z_min` | `0.0` | `isolume` | Finite real number `>= 0` m (shallow migration limit). |
| `z_max` | `null` | `isolume` | `null` (the local bed) or finite real number `>= z_min` m (deep migration limit). |
| `band` | *(required)* | `fixed_band` | Two-element list or tuple `[z_t, z_b]` in m with `0 <= z_t <= z_b`. |
| `dt_switch` | `600.0` | `solar_switch`, `isolume` | Finite real number `>= 1` s (largest sub-step `dt_sub` allowed for switch timing with the solar time; with `swr` or `par0` the largest outer step `|dt|` before a warning; refused for `fixed_band`). |
| `write_phase` | `false` | `solar_switch` | `true` or `false`: write the per-particle diagnostic `dvm_phase` (uint8, 0 night, 1 day: the day test `sin h > sin h_c` at the step start and the step-start position) at every record. `true` with another rule is refused. |

- **Clear-sky solar source, light and chlorophyll fields, and solar time:**
  - *Solar elevation:* `solar_switch` and `isolume` compute `sin h` using the
    Astronomical Almanac's low-precision formulas (Michalsky 1988, as printed
    by Zhang et al. 2021, Sect. 2.1–2.2, Eqs. 1–8, with the coefficients of its
    code), at the particle's geographic position (`lon_geo`, `lat_geo`,
    un-rotated from any `mesh.rotation` frame) and each sub-step's `n_j2000`.
    The elevation error is at most about 0.03° for years 1950–2050 (no
    atmospheric refraction, geocentric latitude, `h = 0°` geometric horizon;
    error outside 1950–2050 is not bounded).
  - *Twilight and night:* with `s = sin h`,
    `tau(s) = i_s + (1 - i_s) · (max(s, 0) + 0.017 · ln(1 + exp(-|s| / 0.017)))`:
    `s` by day, and below the horizon a fall by a factor e per 0.017 of `s`.
    With 1.2·10⁵ lux for the sun in the zenith this is 4 lux at `h = −6°` and
    0.01 lux at `−12°`; the Glossary of Meteorology of the American
    Meteorological Society gives 3.5–2 lux and 0.008 lux for a clear sky. At the
    horizon it is 1 400 lux, two to three times the 585–410 lux given there,
    which puts an isolume about 25 m too deep at `k = 0.04` for that moment. The
    night value `i_s = 1e-6` is reached at about `h = −10°`, some 40 minutes
    after sunset at the equator. With `epsilon` set, `tau(s) = i_s + 0.5 · (1 -
    i_s) · (1 + s + sqrt(epsilon + s²) - sqrt(epsilon + 1))` instead: its light
    at night stays near `epsilon/4 · (1/|s| - 1)`, with `epsilon = 1e-3` 250 times
    `i_s` at `−30°`, so an animal that follows a dim isolume stays tens of metres
    below the surface all night. The run log and `kelp info` print `i_s`, the form
    in use and, with a constant attenuation, the depth of the isolume for the sun
    at 45°, 0°, −6°, −12° and −18°.
  - *Clear-sky limits:* `light.source: solar` represents clear-sky solar
    geometry only: no clouds, no sea-ice shading, no phases of the moon.
  - *Light and chlorophyll fields:* `light.source: swr | par0` and
    `attenuation.kind: chl` read a field of a stream of `data.aux_streams`
    (§5.2): the role `swr` (in `W m-2`), `par` (in `light.units`; read at the
    top level of a 3-D field) or `chl` (in `mg m-3`; a role may sum several
    source variables, such as `chl: [PhyChl, DiaChl]`). A stream the
    configuration does not have, a role it does not give, and a field whose
    `units` attribute is in another class are refused before any output and in
    `kelp info`. Each field is sampled once per outer step, at the step start
    (linear in time between the stream's records, at the particle's step-start
    position; a latitude-longitude field at the geographic position), and held
    over all sub-steps of the step; where a sample is missing (not finite, or
    outside the stream's grid) the light gives no swimming in that step and the
    chlorophyll gives `k = k_w`. A 2-D chlorophyll field is used at every depth
    (`kelp info` says so: `chl: 2-D field, used at every depth`); a 3-D field on
    the run's mesh is taken at the particle's depth. The light records must be
    at most 3 h apart (refused above) and give a warning above 1 h: the diel
    cycle of the light is no finer than its records. `kelp info` prints the
    streams, variables and units:
    `modules.dvm:       light swr from stream <s> (<variables>, W m-2); attenuation chl from stream <s> (<variables>, mg m-3)`.
  - *Solar time and calendar mapping* (`solar_switch`, `isolume` with
    `light.source: solar`, and `write_phase`; `isolume` with a light field
    needs no solar calendar mapping, its streams check the calendar epoch
    instead): `n_j2000` (`JD(UT) - 2451545.0`) is
    formed once per step on the host by
    `kelp.engine.solar_time.days_since_j2000` at the sub-step run-clock times
    `t_n + (k · dt_sub) · time_dir` on the forcing time axis's epoch
    (`units = "seconds since ..."`, from `kelp.readers.time_axis_epoch`). With
    `data.time_stamp` the epoch is the first record of the resolved axis (the
    window centre, not the raw stamp), the same origin the run clock and the
    output `time` use, so the solar time is that of the instant the run clock
    represents. Under
    `time.on_exhausted: cycle`, `t_n` is the unwrapped run clock, so the solar
    clock continues smoothly across forcing seams. Supported calendars
    (`kelp.engine.solar_time.CALENDAR_MAPPINGS`, compared lower-case):
    - `standard`, `gregorian`, `proleptic_gregorian` → `"exact"` (the
      difference to `2000-01-01 12:00 UT` is taken in the calendar itself,
      preserving Julian dates before 1582-10-15 on `standard`/`gregorian`);
    - `noleap`, `365_day` → `"labels"` (year, month, day, and time of day read
      as a proleptic-Gregorian instant);
    - `360_day`, `all_leap`, `366_day` → `"day_of_year"` (model day of year `d`
      in `1 ... N_M` mapped to Gregorian day
      `January 1 + (2 · (d - 1) · N_G + N_M) // (2 · N_M)` of the same year,
      keeping UT time of day unchanged).
    For `solar_switch` and `isolume` with `light.source: solar`, any time axis without a calendar epoch or
    with another calendar (such as `julian` or `none`) is refused in preflight
    before any output and in `kelp info`:
    - `"modules.dvm: rule <rule>: the solar time needs a time axis with a calendar epoch (units 'seconds since <date>'); valid: such a time axis, or rule: fixed_band"`;
    - `"modules.dvm: rule <rule>: time axis calendar <cal> has no mapping to the solar time; valid: a time axis in standard, gregorian, proleptic_gregorian, noleap, 365_day, 360_day, all_leap, 366_day, or rule: fixed_band"`.

- **Parse-time refusals** (all raised as `ValueError` prefixed with
  `modules.dvm: ` before any output and in `kelp info`):
  - invalid `rule` (`"rule: <v>; valid: solar_switch, isolume, fixed_band"`);
  - a key belonging to another rule
    (`"<key>: a key of rule <owners>, not of rule <rule>; valid: <rule keys>"`,
    such as `day_band` or `dt_switch` under `fixed_band`), or any unknown key
    at the top level, inside `light`, or inside `attenuation`;
  - neither `w_down` nor `w_up` given (`"w_down or w_up is required; valid: a finite number of m/s in [1e-05, 0.3]"`), or either speed out of `[1e-5, 0.3]`, non-finite, non-real, or boolean;
  - missing `day_band`/`night_band` (`solar_switch`) or `band` (`fixed_band`),
    or any band that is not a 2-element list/tuple with `0 <= z_t <= z_b`;
  - `h_c` outside `[-18, 10]` degrees, `dt_switch < 1` s, `i_pref <= 0`,
    missing `light` or `light.source`, an unknown `light.source`
    (`"light.source: '<v>'; valid: solar, swr, par0"`), a key of another source
    (`"light: unknown key i_zen; valid: source, stream, units, f_par"`), missing
    or `<= 0` `light.i_zen`, `light.i_s` outside `[0, 1)`,
    `light.epsilon <= 0`, a missing `light.stream` or `attenuation.stream`
    (`"<key> is required; valid: the name of an entry of data.aux_streams"`),
    a missing or unknown `light.units`, `swr` with `umol m-2 s-1`
    (`"light.units: 'umol m-2 s-1': swr is in W m-2, so i_pref must be in W m-2; there is no conversion"`),
    `light.f_par` outside `[0.4, 0.5]`, an unknown `attenuation.kind`
    (`"attenuation.kind: '<v>'; valid: constant, chl"`), `k_c` with `chl`,
    `attenuation.k_c` outside `[0.02, 2]`, `attenuation.k_w <= 0`,
    `attenuation.a_chl < 0`, `write_phase` not a boolean or `true` with a rule
    other than `solar_switch`, negative `deadband`/`z_min`/`z_max`,
    or `z_max < z_min` (`"z_max: <v> is shallower than z_min <lo>; valid: z_max >= z_min, or null (the local bed)"`).

- **3-D requirement, mesh support, and backward tracking:**
  - `dvm` requires a 3-D run (`mode.Fdrift3D: true`); 2-D runs are refused by
    capability row `dvm_2d`
    (`"diel migration needs a 3-D run (mode.Fdrift3D: true)"`).
  - Supported on FESOM2, FESOM 1.4, and HEALPix 3-D z-level meshes (capability
    row `default`), on 3-D side-velocity C-grid meshes (`mesh.nemo_grid: cgrid`,
    capability row `side_3d_dvm`, `nemo.md` §5b; `Δz_min` is the smallest layer
    thickness over all wet cells, including partial bottom cells), and on
    FESOM-C 3-D sigma meshes (capability row `dvm_sigma`:
    `"the vertical column step on the end-of-step sigma column"`, with constant
    `az_const` or no `A_z`). Refused with `numerics.integrator: rk45` (row
    `rk45`).
  - **Backward runs (`mode.time_dir < 0`) are refused** (`backward_policy() =
    BackwardPolicy.REFUSE`:
    `"modules.dvm: backward tracking refused by the module (backward policy refuse)"`;
    also refused in `preflight`:
    `"backward tracking: a band attracts, so the swimming is not time-reversible; valid: mode.time_dir: 1"`):
    converging onto a target band is many-to-one and cannot be inverted.

- **Preflight guards, `N_sub`, and attributes:**
  - *Sub-step count (`N_sub`):* `dvm` emits `"set"` sub-step guards:
    - `"layer crossing"` with bound `0.5 · Δz_min / max(w_down, w_up)` whenever
      mesh-wide `Δz_min` is finite (on z-level meshes `Δz_min` is the thinnest
      full wet layer across the entire water column from `z_levels[0]` to
      `max(depth)`, counting full layers only so every shard receives the same
      `N_sub` regardless of seed depths; on z-level meshes with thin surface
      layers, those thin layers set `Δz_min` even when target bands lie deeper,
      which can raise `N_sub` noticeably; on sigma meshes `Δz_min` is the
      smallest positive `|Δσ|` times the median wet depth, as for `buoyancy` —
      a mesh-wide bound, the same in every shard, so in columns much shallower
      than the median a sub-step can cross more than half a sigma layer);
    - `"switch timing"` with bound `dt_switch` (for `solar_switch` and
      `isolume` with `light.source: solar`; omitted for `fixed_band` and for a
      light field).
    The core sets `N_sub = max(1, N_Az, ceil(|dt| / bound))` over all `"set"`
    guards, so `dvm` sets `N_sub > 1` whenever needed even with vertical `A_z`
    diffusion off.
  - *Outer-step warning:* whenever `Δz_min` is finite, preflight also emits an
    `OuterGuard("layer crossing per step", 0.5 · Δz_min / max(w_down, w_up))`,
    warning when `max(w_down, w_up) · |dt| > 0.5 · Δz_min` (naming
    `dt = <bound> s`; more sub-steps do not reduce the horizontal/vertical
    splitting over an outer step). With `light.source: swr | par0` the light is
    held over the outer step, so sub-steps do not refine the switch: preflight
    emits `OuterGuard("switch timing", dt_switch)` instead of the sub-step
    guard, warning when `|dt| > dt_switch`.
  - *Global attributes* (all shard-, leg-, and realization-invariant):
    - every rule: `dvm_rule` (`str`), `dvm_n_sub` (`int`, equal to `run.n_sub`);
    - `solar_switch`: also `dvm_h_c_deg` (`float`) and `dvm_calendar_mapping`
      (`str`);
    - `isolume`: also `dvm_light_source` (`"solar"`, `"swr"` or `"par0"`) and
      `dvm_attenuation` (`"constant"` or `"chl"`); `dvm_calendar_mapping`
      (`str`) with `solar`; `dvm_light_stream`, `dvm_light_variable` (the
      source variables joined by `" + "`), `dvm_light_units` with `swr` and
      `par0`, and `dvm_f_par` with `swr`; `dvm_chl_stream`, `dvm_chl_variable`,
      `dvm_k_w` and `dvm_a_chl` with `chl`;
    - `write_phase: true`: also `dvm_phase_written = 1`;
    - `fixed_band`: `dvm_rule` and `dvm_n_sub` only.

- **Pairing `modules.dvm` with `modules.buoyancy`:**
  Both modules write the multi-writer resource `velocity.vertical`; the core
  orders them by name (`buoyancy`, `dvm`) and sums their terms inside each
  sub-step (`w_col = w_term(buoyancy) + w_dvm`, and floating-point addition of
  two terms commutes). No limiter acts on the sum (only on DVM's own term), and
  each module's preflight guard uses its own speed — DVM's `"set"` sub-step
  guards raise `N_sub` for the whole column step and therefore satisfy
  buoyancy's `"warn"` sub-step guard whenever the resulting `dt_sub` is small
  enough. Three consequences apply when both are active:
  1. *Steady band-edge offset:* a swimmer holding an interior band against
     buoyancy sits `|w_sink| · dt_sub` beyond the edge towards which buoyancy
     pushes it (below `z_b` for a sinker, above `z_t` for a riser); the offset
     halves with `dt_sub` and vanishes in the continuum limit.
  2. *Overwhelmed swimming cap:* if `|w_sink|` exceeds the opposing swimming
     cap (`w_up` for a sinker, `w_down` for a riser), the swimmer cannot hold
     the band and leaves it at the net speed (`w_sink - w_up` for a sinker).
  3. *Boundary outcomes on clipped bands:* `dvm` writes no boundary resource,
     so buoyancy's `surface_outcome` and `bed_outcome` govern the sea surface
     and the bed. Where a target band collapses onto the bed or surface, DVM
     alone stops strictly short of the boundary (`GAMMA`) and never fires an
     outcome, whereas a nonzero `w_sink` pushing into that boundary carries the
     particle across it and triggers buoyancy's outcome (`to_settled` /
     `to_retired` at the bed for a sinker, `to_surfaced` at the surface for a
     riser). Use `clamp_alive` when swimmers resting on the bed or surface
     should stay `ALIVE`.

- **Worked example (classical solar-switched DVM with vertical mixing):**

```yaml
mode:
  Fdrift2D: false
  Fdrift3D: true
  time_dir: 1.0
  w_positive: up

numerics:
  dt: 3600.0
  integrator: rk2
  uv_interp: barycentric
  w_interp: barycentric
  temporal_interp: true
  output_freq: 1
  diffusion:
    enabled: true
    scheme: uniform
    az_enabled: true
    az_const: 1.0e-3
    seed: 7

mesh:
  type: fesom2
  meshpath: path/to/fesom.mesh.diag.nc
  rotation: fesom2             # geographic (lon_geo, lat_geo) is un-rotated for solar geometry

data:
  ncinput: path/to/output_dir/
  inicloud: seeds.dat
  output_path: dvm.zarr
  time_averaging: mean

time:
  start_time_idx: 0
  n_steps: 72
  on_exhausted: stop

modules:
  dvm:
    rule: solar_switch
    w_down: 0.01               # m/s; w_up defaults to w_down if omitted
    w_up: 0.01
    day_band: [100.0, 150.0]   # m, positive down (shallower day_band = reverse migration)
    night_band: [0.0, 30.0]
    h_c: 0.0                   # deg (use -6.0 or -12.0 for polar twilight)
    dt_switch: 600.0           # s
```

  For isolume following, set `rule: isolume` with `i_pref`,
  `light: {source: solar, i_zen: 1.0, i_s: 1.0e-6}` (or
  `light: {source: swr | par0, stream: <name>, units: ...}` from
  `data.aux_streams`, see `docs/aux_streams.md` and
  `examples/config_dvm_field_light.yaml`), and
  optional `attenuation: {kind: constant, k_c: 0.04}` (or
  `attenuation: {kind: chl, stream: <name>}`), `deadband`, `z_min`,
  `z_max`, and `dt_switch`. For depth keeping without solar geometry, set
  `rule: fixed_band` with `band: [50.0, 80.0]` and `w_down`/`w_up` (omitting
  `dt_switch`).

- **Tests:** host solar time and calendar mappings are tested in
  `tests/test_solar_time.py`; the `vertical_velocity` inputs (`needs_geo_pos`,
  `lon_geo`, `lat_geo`, `n_j2000`), driver byte identity, rotated-frame
  un-rotation, and core preflight refusals live in
  `tests/test_column_solar_inputs.py`; solar geometry, polar switching
  calendar, band velocity and round-off guard, isolume band, parse refusals,
  canonical config, declarations, capability rows, preflight guards, calendar
  refusals, attributes, and `kelp info` live in `tests/test_dvm_module.py`;
  field-light (`swr`, `par0`), chlorophyll attenuation, and `dvm_phase`
  diagnostic runs live in `tests/test_dvm_field_light.py`;
  configured one-column z-level and FESOM-C sigma runs against exact event
  solutions (polar day/night, isolume chases/catches, asymmetric speeds,
  bed-clipped bands, and pairing with `buoyancy`) live in
  `tests/test_dvm_runs.py`; configured invariance runs (`--stop-every` resume,
  particle sharding, thread-count invariance, rotated-frame equivalence,
  calendar variants, `data.time_stamp`, cycling clocks, and untouched driver
  fingerprints) live in `tests/test_dvm_invariance.py`; and slow-tier
  statistical validation of migrating particles with vertical `A_z` mixing
  against an Eulerian finite-volume solution lives in
  `tests/test_dvm_validation.py`.

### 8.3 `modules.sea_ice` — particles carried by sea ice

Full guide (masked interpolation, two-state rules and velocity lock, clock and
cadence rules, concentration units, vector frame, HEALPix wet mask and open
water, diagnostics, caveats, and refusals): `docs/sea_ice.md`.
Ready templates: `examples/config_sea_ice_fesom2.yaml`,
`examples/config_sea_ice_healpix.yaml`, and
`examples/config_sea_ice_two_state.yaml`.

`sea_ice` (`kelp.modules.sea_ice`, built-in module id `34`, version `"3"`)
supports two modes:

- **`mode: pure`** (default; 2-D only, horizontal diffusion off, `fesom2` node
  mesh or `healpix` dual mesh): particles drift with the primary sea-ice
  velocity (`mode.var_u` / `mode.var_v`, e.g. `uice` / `vice`), masked where
  `conc_var < conc_floor`, and retire when the ice under them disappears, with
  optional coastal `LANDFAST` anchoring, `year_class`, and `diagnostics: true`.
- **`mode: two_state`** (2-D or 3-D z-level, `mode.uv_vertical: layer`,
  `fesom2` or `healpix` dual mesh, diffusion off or `uniform` with `split`; in
  2-D RK2/RK4 runs also `em`/`m1` with `split_rk`):
  ocean velocity is the primary field and sea-ice velocity (`u`, `v`) and
  concentration (`conc`) come from a `data.aux_streams` mesh stream on the
  run's own mesh. Particles drift with the ocean in water, freeze into the ice
  when concentration reaches `A_in` (moving with the masked ice velocity at
  every integrator stage with no horizontal diffusion, staying at the surface,
  and discarding windage/Stokes terms), and release back into the ocean when
  concentration falls below `A_out`.

```yaml
# Pure sea-ice mode (2-D)
modules:
  sea_ice:
    mode: pure
    conc_var: a_ice          # concentration variable (fraction or percent)
    # conc_units: "1"        # "1" | "%", needed only where the files hold no ice at all
    conc_min: 0.15
    min_ice_free_steps: 1
    landfast: true           # optional
    year_class: true         # optional
    # diagnostics: true      # optional (+ thickness_var or volume_var)
```

```yaml
# Two-state sea-ice mode (2-D or 3-D z-level; requires data.aux_streams.ice)
modules:
  sea_ice:
    mode: two_state
    stream: ice              # data.aux_streams entry (reader: fesom2 | healpix; u, v, conc)
    conc_floor: 0.01
    A_in: 0.40
    A_out: 0.15
    n_in: 1
    N_out: 1
    N_res_water: 1           # residence in steps: T_res = N_res * |dt|
    N_res_ice: 1
    # z_entrain: null        # 3-D only: deepest entry (m); null = first layer interface
    # H_entrain: null        # optional bed-depth gate (m)
    # z_release: 0.0         # 3-D only: release depth (m), clamped to local bed
    initial_state: water     # water | ice
    backward: refuse         # refuse | symmetric
    # landfast: true
    # diagnostics: true      # optional (+ thickness_source: thickness | volume)
    # counts: true           # optional: per-particle switch counts
```

All concentration thresholds are fractions of 1 regardless of whether the
input files store fractions or percentages. Strict parser: an unknown key, a
key belonging to the other mode, a wrong type, a `bool` for a number, or a
non-finite number is refused with `"modules.sea_ice: ..."` before any output
and in `kelp info`.

**Keys of `mode: pure`:**

| Key | Default | Valid | Refusal |
|---|---|---|---|
| `mode` | `pure` | `pure`, `two_state` | other values: `mode: '<x>'; valid: pure, two_state` |
| `conc_var` | required | non-empty string | missing: `conc_var is required: name the concentration variable (e.g. a_ice, avg_siconc)` |
| `conc_units` | *(not set)* | `"1"` (fraction), `"%"` | `conc_units: <v>; valid: "1" (a fraction) or "%"`. Read only where the first file holds no ice; otherwise the values decide and a contradiction warns. |
| `conc_floor` | `0.01` | `0 < conc_floor <= conc_min` | the range, with both values |
| `conc_min` | `0.15` | `conc_floor <= conc_min < 1` | the range, with both values |
| `min_ice_free_steps` | `1` | integer `>= 1` | `an integer >= 1` |
| `landfast` | `false` | `true` / `false` | - |
| `u_fast` | `0.01` m/s | finite, `> 0` | set with `landfast: false`: `has no effect without landfast: true` |
| `A_fast` | `0.85` | `conc_min <= A_fast < 1` | the same |
| `n_fast` | `null`: `ceil(7 d / \|dt\|)` | integer `>= 1` or `null` | the same |
| `release_steps` | `1` | integer `>= 1` | the same |
| `landfast_gate` | `coastal_element` | `coastal_element`, `depth`, `none` | the same; `depth` on a mesh without bathymetry (every depth `<= 0`) refused at preflight |
| `depth_max` | `25.0` m | finite, `> 0` | the same; set without `landfast_gate: depth` refused |
| `year_class` | `false` | `true` / `false` | - |
| `diagnostics` | `false` | `true` / `false` | - |
| `thickness_var` | `null` | non-empty string or `null` | set without `diagnostics: true`: `thickness_var has no effect without diagnostics: true`; set with `volume_var` refused |
| `volume_var` | `null` | non-empty string or `null` | set without `diagnostics: true`: `volume_var has no effect without diagnostics: true`; set with `thickness_var` refused |

**Keys of `mode: two_state`:**

| Key | Default | Valid | Refusal |
|---|---|---|---|
| `stream` | required | name of a `data.aux_streams` entry (`fesom2` or `healpix`) with roles `u`, `v`, `conc` | missing: `stream is required in mode: two_state; valid: the name of a data.aux_streams entry with the roles u, v and conc` |
| `conc_floor` | `0.01` | `0 < conc_floor <= A_out` | `conc_floor <v> is above A_out <v>; valid: 0 < conc_floor <= A_out` |
| `A_in` | `0.40` | `A_out <= A_in < 1` | `A_in <v> is below A_out <v>; valid: conc_floor <= A_out <= A_in < 1`; `A_in == A_out` emits a `UserWarning` |
| `A_out` | `0.15` | `conc_floor <= A_out <= A_in` | see `conc_floor` and `A_in` |
| `n_in`, `N_out`, `N_res_water`, `N_res_ice` | `1` | integer `>= 1` (in steps; `T = N * \|dt\|`) | `<key>: <v>; valid: an integer >= 1` |
| `z_entrain` | `null` (`mesh.z_levels[1]` in 3-D) | finite `>= 0` (m, positive down) or `null` | refused in 2-D: `z_entrain is a depth and this run is 2-D; valid: leave it out (every particle is in the entrainment window)` |
| `H_entrain` | `null` | finite `> 0` (m) or `null` | refused at preflight on a mesh with every depth `<= 0` |
| `z_release` | `0.0` | `0 <= z_release <= z_entrain` (m, clamped to bed `min(z_release, z_bot)`) | deeper than `z_entrain`: `z_release <v> is deeper than z_entrain <v>; valid: 0 <= z_release <= z_entrain (metres, positive down)`; refused in 2-D when explicitly set |
| `initial_state` | `water` | `water`, `ice` | `initial_state: '<v>'; valid: water, ice` |
| `backward` | `refuse` | `refuse`, `symmetric` | other values: `backward: '<v>'; valid: refuse, symmetric (a frozen state is an ocean-only or pure-ice run)`; backward run with `refuse` refused at preflight |
| `landfast`, `u_fast`, `A_fast`, `n_fast`, `release_steps`, `landfast_gate`, `depth_max` | as in `pure` | as in `pure`, with `A_out <= A_fast < 1` | as in `pure` |
| `diagnostics` | `false` | `true` / `false` | - |
| `thickness_source` | `null` | `thickness`, `volume`, or `null` | set without `diagnostics: true`: `thickness_source has no effect without diagnostics: true` |
| `counts` | `false` | `true` / `false` | - |

Pure-mode keys given under `mode: two_state` are refused with `"<key> belongs
to mode: pure; in mode: two_state the stream's roles name the variables"`, and
two-state keys given under `mode: pure` are refused with `"<key> belongs to
mode: two_state; valid: mode: two_state, or leave the key out"`. In 2-D
two-state runs, `mode.sigma_layer` other than null/`0` or `mode.sigma_mean:
true` is refused (`for_run`), and in 3-D two-state runs `mesh.z_levels[0] != 0`
is refused at preflight.

The bounds of `u_fast` and `A_fast` (and of `depth_max`, with
`landfast_gate: depth`) are checked only with `landfast: true`. Every key of
the active mode enters the canonical run record (in pure mode, the three
diagnostics keys enter only when `diagnostics: true`), so `kelp run --resume`
refuses any changed setting.

**Pure-mode rules:**

- **The ice end.** A step end at which the concentration at the particle is
  below `conc_min` or not valid (`conc_min` itself counts as ice) adds one to
  `ice_free_streak`, ice resets it; at `min_ice_free_steps` consecutive
  ice-free step ends the particle ends `RETIRED` / `ICE_ABSENT` at its step-end
  position. An all-masked stage ends the particle at once at its step-start
  position. `BEACHED` particles of any reason are tested too, except in a step
  whose advection ended outside the mesh (`ice_outside = 1`).
- **LANDFAST** (`landfast: true`). A particle `ALIVE` at the step start whose
  step ended inside the mesh with a valid stencil, now `ALIVE` or stranded in
  this step (`BEACHED` / `NONE`), inside `landfast_gate`, with `|ũ_ice| <
  u_fast` and valid `A_p >= A_fast` for `n_fast` consecutive steps becomes
  `BEACHED` / `LANDFAST` at its position; coastal resuspension skips it, and
  `sea_ice` releases it (`ALIVE` / `NONE`) after `release_steps` consecutive
  steps with `|ũ_ice| >= u_fast`. At `time.max_age_days` a `LANDFAST` particle
  expires (`EXPIRED` / `NONE`) whatever `beaching.resuspension` is.
- **The year class** (`year_class: true`, forward runs only). Adds one on each
  step whose `(t_start, t_end]` holds 15 September 00:00 (`lat_geo >= 0`) or
  15 March 00:00 (`lat_geo < 0`), not on an all-masked end. Backward runs leave
  it at 0 (every pure-ice run requires a time axis with a calendar epoch).

**Two-state rules:**

- **Velocity lock and diffusion.** A frozen-in particle (`SURFACED` /
  `FROZEN_IN`, code `6` / reason `11`) is locked for the entire step to the
  ice stream's concentration-masked velocity at every integrator stage, stays
  at `z = 0` (3-D `w` zeroed, column step and `A_z` skip `SURFACED`), receives
  no horizontal diffusion (`kh_scale = 0`; `composition: combined` is refused),
  and discards `windage`/`stokes` velocity terms. Water particles (`ALIVE`, or
  `SURFACED` with another reason such as `SURFACE_HIT`) drift with the ocean
  and any `velocity_add` terms with full horizontal diffusion.
- **Switches and residence.** Water → ice (**entry**): `A_p >= A_in` for `n_in`
  consecutive step ends inside `z <= z_entrain` (3-D) and `H_p <= H_entrain`
  (when set), once `ice_res_steps >= N_res_water`. Ice → water (**release**):
  `A_p < A_out` or invalid for `N_out` consecutive step ends once
  `ice_res_steps >= N_res_ice`, releasing at `min(z_release, z_bot)` in 3-D.
  When a streak is satisfied before the residence count is reached, the switch
  is **deferred**. A **forced release** releases a `FROZEN_IN` particle after
  an all-masked stage (reverted to step start) or a `LANDFAST` particle whose
  anchor has no ice at the step end without waiting for `N_res_ice` or `N_out`.
  Residence counts are in steps (`T_res = N_res * |dt|`). With `landfast: true`,
  `LANDFAST` operates inside the ICE state and breaks out back to `SURFACED` /
  `FROZEN_IN` at `z = 0`.
- **Backward runs.** Refused by default (`backward: refuse`). With
  `backward: symmetric`, the same thresholds run in reverse time: an entry
  marks a possible melt-out site and a release/exit marks formation.
- **Ice stream checks.** The units (fraction or percent) are decided from the
  values of the first file of the ice stream; where it holds no ice at all, they
  must be declared, `conc: {name: a_ice, units: "1"}` or `units: "%"` in the
  stream's `variables` (else the run is refused); source-stamp cadence must be `<= 1 d` (+60 s), coverage
  includes every step end `t_end`, and HEALPix streams apply the open-water
  rule and the 5 % non-finite guard over ice pixels (`sea_ice/data_checks.md` §10.5).

**Output and `kelp info`.** All per-particle summaries are 1-D `(trajectory,)`
variables in their own dtypes (unaffected by `numerics.output_float32: true`)
and are checkpointed in restarts (along with internal streaks and
`ice_res_steps`; two-state `ice_forced` and `ice_deferred` are `restart=False`
and omitted from checkpoints):

- *Pure mode:* `ice_end_n` (`int32`, −1 none), `ice_end_conc` (`float64`,
  NaN), `ice_end_kind` (`uint8`: `0 none`, `1 threshold`, `2 all_masked`); with
  `landfast: true`, `landfast_entries`, `landfast_first_n`,
  `landfast_first_lon`, `landfast_first_lat`, each written only where the
  resolved status of the step is that end or that entry; with
  `year_class: true`, `year_class` (`int8`).
- *Two-state mode:* `ice_entry_n`, `ice_entry_lon`, `ice_entry_lat`,
  `ice_exit_n`, `ice_exit_lon`, `ice_exit_lat` (last entry and exit,
  geographic, booked in `post_resolve`); with `landfast: true`,
  `landfast_entries` and `landfast_first_*` (resolved entries); with
  `counts: true`, `ice_entries`, `ice_releases`, `ice_forced_releases`,
  `ice_deferred_entries`, `ice_deferred_releases` (steps a switch waited and
  the particle stayed in the water or in the ice), `landfast_exits`,
  `water_to_other`, `ice_to_other`, `other_to_water`, plus a per-leg summary
  line in the run log (`sea_ice: entries ..., releases ..., forced ...,
  deferred in ..., deferred out ...`).
- *Diagnostics (`diagnostics: true`, both modes):* `ice_time_in` (s),
  `ice_conc_min` (fraction, `-1.0` sentinel when no sample in ice), and with a
  thickness or volume source `ice_thick_max` (m, `-1.0` sentinel; volume per
  area divided by `max(A, 0.001)`). Pure mode also writes `ice_conc_release`,
  and with a thickness/volume variable `ice_thick_release` and `ice_thick_end`
  (on `RETIRED / ICE_ABSENT` only). In pure mode with `diagnostics: true`, the
  per-trajectory variable `ice_conc_min` (smallest concentration met in ice) is
  distinct from the core global attribute `ice_conc_min` (the configured
  ice-end threshold).

Global attributes include `sea_ice_*` (mode settings, resolved `sea_ice_n_fast`
when `landfast: true`, and in two-state mode resolved `sea_ice_z_entrain` in
3-D plus `sea_ice_entry_meaning` and `sea_ice_exit_meaning`) and the core
`ice_conc_units_decision` and `ice_conc_units_attribute` (when the variable has
a `units` attribute; pure mode adds the full `ice_*` data-decision block,
`sea_ice/output.md` §8). In `kelp info`, pure mode prints the `Sea ice (pure-ice mode,
modules.sea_ice):` block (with a `diagnostics:` row when `diagnostics: true`),
and two-state mode prints six `modules.sea_ice:` note lines summarizing
thresholds, stream and units, entrainment window, lock rule, initial/backward
settings, and per-particle bytes.

**In-run statistics.** Two-state mode adds `FROZEN_IN` (`11`) to the `reason`
coordinate of `failures`, appends `beached_to_surfaced` last when `landfast:
true`, keeps ice particles and surface slicks together under `budget`'s
`surfaced`, and refuses all horizontal-velocity statistics items and
`FlowSampler` / `sample_velocity` with the velocity-lock message (`sea_ice/output.md`
§10.6).

- **Tests:** pure-mode unit and run tests live in `tests/test_sea_ice_module.py`
  and `tests/test_sea_ice_v2_runs.py`; two-state module, kernel, stream, lock,
  `kh_scale`, `post_resolve`, `status.initial`, and core-rule tests live in
  `tests/test_sea_ice_two_state_module.py`,
  `tests/test_sea_ice_two_state_kernels.py`, `tests/test_ice_stream_eval.py`,
  `tests/test_velocity_lock.py`, `tests/test_kh_scale_restore.py`,
  `tests/test_post_resolve.py`, `tests/test_status_initial.py`,
  `tests/test_module_lock_contract.py`, and
  `tests/test_two_state_core_rules.py`.

### 8.4 `modules.windage` — direct wind drag on floating objects

Full guide (equations, sources, recipes, missing-data and coastal-band
behaviour, backward runs, and all exact refusal messages):
`docs/surface_drift.md`. Ready template:
`examples/config_surface_drift.yaml`.

`windage` (`kelp.modules.windage`, built-in module id `35`, version `"1"`)
adds a horizontal windage velocity at every Runge–Kutta stage through the
`velocity_add` hook (Wagner et al. 2022, Eq. 6; OpenDrift's depth taper and
relative wind):

```text
Δu_w = time_dir · α · w(d) · (U10 − u_rel)          [m s⁻¹]
```

where `U10 = (u10, v10)` comes from an auxiliary forcing stream
(`data.aux_streams`, `docs/aux_streams.md`), `u_rel = (0, 0)` by default or
the stage's physical ocean velocity `(u_base, v_base)` when
`relative_wind: true`, and `d` is depth below the sea surface (`0` in 2-D and
for `SURFACED` particles; `max(z, 0)` in 3-D, never subtracting
`z_levels[0]`).

```yaml
modules:
  windage:
    stream: atmos                      # required: data.aux_streams entry with roles u10, v10
    wind_factor: 0.03                  # required: fraction in [0, 0.1] or {source: seed_column, column: 7}
    depth: 0.1                         # linear taper depth D in (0, 10] m, or surface_only
    relative_wind: false               # true subtracts the stage's physical ocean velocity
    # stokes_attribution: fitted_without_stokes   # required with modules.stokes (source: waves)
    max_forcing_interval_h: 6.0        # longest accepted interval between wind records, hours
```

- **Keys, defaults, and valid values** (strict parser: unknown keys, booleans
  for numbers, and non-finite numbers are refused with `modules.windage: ...`):

| Key | Default | Valid values and meaning |
|---|---|---|
| `stream` | *(required)* | Non-empty string naming a `data.aux_streams` entry with vector roles `u10`, `v10` (`m s-1`, `active_stage`). |
| `wind_factor` | *(required)* | Finite real number in `[0, 0.1]` (fraction: `0.03` is 3 %, not a percent), or `{source: seed_column, column: k}` with integer `k >= 7` (per-particle fraction from `data.inicloud`; non-finite values refused by the seed reader, finite values outside `[0, 0.1]` refused in preflight naming the count and first seed row). |
| `depth` | `0.1` | Finite real number in `(0, 10]` m (linear taper `w(d) = clip(1 - d / D, 0, 1)` in 3-D), or `"surface_only"` (`w(d) = 1` at `d <= 0`, else `0`). In 2-D, `w = 1` unconditionally (`z` is not read). |
| `relative_wind` | `false` | `true` or `false`. |
| `stokes_attribution` | *(unset)* | `fitted_with_stokes`, `fitted_without_stokes`, or `unknown`. Required when `modules.stokes` (`source: waves`) is in the same run; refused without `modules.stokes`. |
| `max_forcing_interval_h` | `6.0` | Finite real number `> 0` (hours); maps to `max_interval_s = 3600.0 * max_forcing_interval_h` on the wind stream requirement. |

- **Run shape, cross-module, and scope rules:**
  - Refused in 2-D runs with `mode.sigma_layer` not null and not `0`, or with
    `mode.sigma_mean: true` (surface-only drag).
  - Refused alongside `modules.stokes` with `source: wind_fraction` (both add
    a fraction of `U10` along the wind) and alongside pure sea-ice mode
    (`modules.sea_ice` with `mode: pure`, `masked_primary_add`). Allowed
    alongside two-state sea ice (`mode: two_state`), where water particles
    receive windage and frozen-in particles discard it.
  - Inherits the `velocity_add` run scope (`docs/aux_streams.md` §9):
    `fesom2` and `healpix` (`dual`) in 2-D or 3-D z-level with
    `mode.uv_vertical: layer`, and side-velocity C-grid meshes
    (`mesh.nemo_grid: cgrid`, `nemo.md` §5b) in 2-D only (with diffusion off or
    `uniform` horizontal diffusion; refused in 3-D), `euler`/`rk2`/`rk4`, linear
    time reconstruction, diffusion off or `uniform` with `split` (in 2-D RK2/RK4
    runs on `fesom2`/`healpix` also `em`/`m1` with `split_rk`), any
    `mesh.rotation`, `time.on_exhausted: stop`, and no horizontal-velocity
    statistics consumers. Backward runs are allowed (`BackwardPolicy.ALLOW`).
  - A missing wind sample fails the particle (`OUTSIDE` /
    `INTERPOLATION_FAILED`, subject to `beaching.on_failure`) only where
    `α · w(d) > 0`; a particle below the taper or with `α = 0` does not fail.
- **Properties and global attributes:** with `source: seed_column`, declares
  `wind_factor` (`float64`, `to_write=False`: carried in restarts as
  `restart_extra_wind_factor`, not written to trajectory output). Global
  attributes: `windage_stream`, `windage_wind_factor_source`,
  `windage_wind_factor` (float `α` or int column index), `windage_depth_form`
  (`surface` | `taper` | `surface_only`), `windage_taper_depth_m` (3-D taper
  only), `windage_relative_wind` (`0` | `1`),
  `windage_max_forcing_interval_s`, and `windage_stokes_attribution` (when
  set), plus `velocity_add_modules` and `aux_stream_*`.
- **Tests:** unit, kernel, parser, run-shape, and preflight tests live in
  `tests/test_windage.py`; configured physics runs in
  `tests/test_surface_drift_runs.py`; plumbing, failure, seed-column,
  cadence, attribute, `kelp info`, and cross-module runs in
  `tests/test_surface_drift_plumbing.py`.

### 8.5 `modules.stokes` — wave-induced Stokes drift

Full guide (profiles, transport guards, `tm02`/`tp` bias, coupled-wave
caveat, missing-sample counter, masked coastal band, sea ice, and all exact
refusal messages): `docs/surface_drift.md`. Ready template:
`examples/config_surface_drift.yaml`.

`stokes` (`kelp.modules.stokes`, built-in module id `36`, version `"1"`)
adds wave-induced horizontal Stokes drift at every Runge–Kutta stage through
the `velocity_add` hook — either from a wave product (`source: waves`, using
Breivik et al. 2014, 2016 depth profiles in 3-D and the surface vector alone
in 2-D) or, in 2-D runs only, as an explicit fraction of the 10-m wind
(`source: wind_fraction`; Durgadoo et al. 2021; Sutherland et al. 2024):

```yaml
modules:
  stokes:
    source: waves                      # waves (default) | wind_fraction (2-D only)
    stream: waves                      # required: data.aux_streams entry
    profile: phillips                  # phillips (default) | exponential | monochromatic (waves)
    transport_factor: 0.86             # c_V in (0, 1] (waves)
    period_kind: tm01                  # tm01 (default) | tm02 | tp (waves; names period role)
    on_missing: zero                   # zero (default, counted) | fail (waves)
    # wind_fraction: 0.015             # c_s in (0, 0.03] (required with wind_fraction)
    max_forcing_interval_h: 6.0        # longest accepted interval between wave/wind records, hours
```

- **Keys, defaults, and valid values** (strict parser: unknown keys, booleans
  for numbers, non-finite numbers, `wind_fraction` set with `source: waves`,
  and any of `profile`, `transport_factor`, `period_kind`, or `on_missing`
  set with `source: wind_fraction` are refused with `modules.stokes: ...`):

| Key | Default | Sources | Valid values and meaning |
|---|---|---|---|
| `source` | `waves` | all | `waves` (wave stream) or `wind_fraction` (10-m wind fraction, 2-D only). |
| `stream` | *(required)* | all | Name of a `data.aux_streams` entry: roles `ust0`, `vst0` (`m s-1`) plus in 3-D `hs` (`m`) and `<period_kind>` (`s`) for `waves`; roles `u10`, `v10` (`m s-1`) for `wind_fraction`. |
| `profile` | `phillips` | `waves` | `phillips`, `exponential`, or `monochromatic` (all carry the same transport `V_s` in 3-D; in 2-D `F(0) = 1` and only `ust0`/`vst0` are requested). |
| `transport_factor` | `0.86` | `waves` | Finite real number in `(0, 1]` (`c_V` in `V_s = c_V · (2π / T) · H_s² / 16`). |
| `period_kind` | `tm01` | `waves` | `tm01`, `tm02`, or `tp`: names the 3-D period role and is recorded without conversion (`tm02 <= tm01` overestimates or matches transport; `tp` has no fixed sign of bias). |
| `on_missing` | `zero` | `waves` | `zero` (missing `ust0`/`vst0` gives `+0.0` drift and counts in `stokes_missing_steps`) or `fail` (stage failure). |
| `wind_fraction` | *(required)* | `wind_fraction` | Finite real number in `(0, 0.03]` (fraction, not percent). Refused with `source: waves`. |
| `max_forcing_interval_h` | `6.0` | all | Finite real number `> 0` (hours); maps to `max_interval_s = 3600.0 * max_forcing_interval_h`. |

- **Run shape, missing data, and scope rules:**
  - `source: wind_fraction` is refused in 3-D runs; both sources are refused
    in 2-D runs with `mode.sigma_layer` not null and not `0`, or with
    `mode.sigma_mean: true`.
  - In 3-D `waves`, a calm sea (`|u_s0| = 0`) never fails even when `hs` or
    the period is missing; a finite `|u_s0| > 0` with missing or invalid `hs`
    (`not in [0, 100] m`), invalid period (`< 0.1 s`), or `V_s = 0` fails the
    particle under both `on_missing` settings.
  - Inherits the `velocity_add` run scope (`docs/aux_streams.md` §9; on
    side-velocity C-grid meshes such as `mesh.nemo_grid: cgrid`, runs in 2-D
    only and is refused in 3-D, `nemo.md` §5b) and is
    refused with pure sea-ice mode (`modules.sea_ice` with `mode: pure`,
    `masked_primary_add`); allowed alongside two-state sea ice
    (`mode: two_state`), where frozen-in particles discard the Stokes term.
    Backward runs are allowed (`BackwardPolicy.ALLOW`).
- **Properties and global attributes:** with `source: waves` and
  `on_missing: zero`, declares the 1-D `(trajectory,)` `int32` summary
  property `stokes_missing_steps` (incremented via `update_state` from the
  step-start `passive_step` sample of `ust0`/`vst0` for `ALIVE` and
  `SURFACED` particles, but not for a particle that starts the step frozen in;
  persisted in restarts as `restart_extra_stokes_missing_steps`, unaffected by `output_float32`,
  joined by `utils/concat_trajectories.py`). Global attributes:
  `stokes_source`, `stokes_stream`, `stokes_depth_form` (`profile` |
  `surface`), `stokes_max_forcing_interval_s`, `stokes_velocity_caveat`
  (Eulerian-mean / wave-coupling caveat), plus in 3-D `waves`
  `stokes_profile`, `stokes_transport_factor`, `stokes_period_kind`, for
  `waves` `stokes_on_missing`, and for `wind_fraction`
  `stokes_wind_fraction`.
- **Tests:** unit, profile, guard, parser, run-shape, and preflight tests
  live in `tests/test_stokes.py`; configured physics runs in
  `tests/test_surface_drift_runs.py`; counter, resume, shard, cadence,
  attribute, `kelp info`, and scope runs in
  `tests/test_surface_drift_plumbing.py`.

### 8.6 `modules.bgc_traits` — super-individual weight and mortality

`bgc_traits` (`kelp.modules.bgc_traits`, built-in module id `38`, version
`"1"`) carries a per-particle weight `bgc_n` (individuals, or any scalar mass)
that decays exponentially by mortality on `ALIVE` particles (`N <- N * exp(-m *
dt)`, exact for `m` held constant over `dt = |numerics.dt|`; Scheffer et al.,
1995), optionally scales the mortality rate with temperature (`q10`, `t_ref`),
optionally retires particles below `retire_below`, and pairs directly with
dynamic statistics weights (`statistics.weights.property: bgc_n`, §7.1). Full
guide: `docs/bgc_traits.md`; ready template: `examples/config_bgc_traits.yaml`.

```yaml
modules:
  bgc_traits:
    m0_median: 1.1574e-6       # s-1: drawn once per particle (or m0, or rate_var / rate_stream)
    m0_sigma_ln: 0.5           # paired with m0_median
    # seed: 7                  # optional uint64 seed for the draw (default numerics.diffusion.seed)
    # m0: 1.1574e-6            # s-1: constant mortality rate for all particles
    # rate_var: mort           # variable of the run's own output (with rate_units: s-1 | d-1)
    # rate_stream: bgc         # or auxiliary stream role 'rate' (no rate_var; with rate_units)
    # rate_units: d-1          # required in field mode: s-1 | d-1
    q10: 2.0                   # optional temperature scaling (default 1.0; refused != 1 in field mode)
    t_ref: 10.0                # degC (required when q10 != 1)
    temp_var: temp             # variable of the run's own output (K or degC; default temp)
    # temp_stream: met         # or auxiliary stream role 'temp' (no explicit temp_var)
    n0: 1.0                    # start weight when seed file has no fifth column (default 1.0)
    retire_below: 1000.0       # optional threshold: RETIRED (MORTALITY) when bgc_n < retire_below
```

- **Keys** (strict: unknown keys, booleans for numbers, and non-finite numbers
  are refused with `modules.bgc_traits: ...`; keys given as `null` count as not
  set):

| Key | Default | Meaning and valid values |
|---|---|---|
| `m0` | *(unset)* | Finite real `>= 0` (`s-1`). Constant mortality rate. Mutually exclusive with `m0_median` and a rate field. |
| `m0_median`, `m0_sigma_ln` | *(unset)* | Log-normal per-particle draw (`m0_median > 0` in `s-1`, `m0_sigma_ln >= 0`, both or neither). Drawn once at release into `bgc_m0` (`to_write=False`, checkpointed). |
| `seed` | `numerics.diffusion.seed` | Integer in `[0, 2**64)`. Valid only with `m0_median`; omitted from canonical config when unset. |
| `rate_var` | *(unset)* | Non-empty variable name in the run's own dataset (selects field mode). Refused beside an auxiliary `rate_stream`. |
| `rate_stream` | `primary` | `primary` or a stream name of `data.aux_streams` with role `rate` (an auxiliary stream selects field mode by itself; explicit `primary` without `rate_var` is refused). |
| `rate_units` | *(unset)* | `s-1` or `d-1`. Required in field mode (primary or auxiliary); refused outside field mode. |
| `q10` | `1.0` | Finite real `> 0`. Scales `m0` by `q10 ** ((T - t_ref) / 10)` when `!= 1`. Refused `!= 1` in field mode. |
| `t_ref` | *(unset)* | Finite real (`degC`). Required when `q10 != 1`. |
| `temp_var` | `temp` | Non-empty variable name in the run's own dataset (read only when `q10 != 1`). Refused when explicitly set beside an auxiliary `temp_stream`. |
| `temp_stream` | `primary` | `primary` or a stream name of `data.aux_streams` with role `temp`. |
| `n0` | `1.0` | Finite real `> 0`. Start value of `bgc_n` on every slot when the seed file has no fifth column. |
| `retire_below` | *(unset)* | Finite real `> 0`. Proposes `(RETIRED, MORTALITY)` in `post_step` for step-start `ALIVE` particles whose post-decay `bgc_n < retire_below` (strict `<`). Refused in backward runs. |

- **Temperature units, missing samples, primary scalars, and scope:**
  - When `q10 != 1`, temperature `units` (from the primary dataset variable or
    auxiliary stream override) must be kelvin (`K`, `kelvin`, `Kelvin`,
    subtracting `273.15`) or Celsius (`degC`, `deg_C`, `degree_C`,
    `degree_Celsius`, `degrees_Celsius`, `celsius`, `Celsius`, `C`, offset
    `0.0`); missing or unknown units are refused before any output.
  - A rate field's factor comes from `rate_units` only. If the field (primary
    or auxiliary) has a `units` attribute of the other time unit (`d-1`, `1/d`,
    `day-1`, `1/day`, `d^-1` against `s-1`; `s-1`, `1/s`, `s^-1` against `d-1`;
    surrounding spaces ignored), a run and `kelp info` warn, naming the
    variable or stream role, the attribute and the configured unit, which is
    used. A missing or any other attribute gives no warning.
  - Missing temperature or missing/negative rate samples give `m = 0` for that
    step (`0` is valid) and increment the 1-D `(trajectory,)` `int32` summary
    `bgc_invalid_rate_steps` (declared only when `q10 != 1` or in field mode;
    printed per leg as `bgc_traits: <total> particle-steps with an invalid
    <temperature|rate> sample so far, mortality 0 for them`).
  - A primary `temp_var` or `rate_var` is sampled once per step at the
    step-start position, depth (3-D), and time (same records and linear blend
    as the step-start velocity; single snapshot in discrete mode; on NEMO
    C-grid, cell value without spatial interpolation, `nemo.md` §5b), and is
    refused with `temporal_reconstruction: pchip` and on HEALPix pixel
    geometry (`docs/bgc_traits.md` §3).
  - Runs in 2-D and 3-D on `fesom2`, `fesom14`, `healpix` dual, and NEMO
    C-grid (`mesh.nemo_grid: cgrid`, capability row `side_3d_bgc_traits` in
    3-D, `nemo.md` §5b), and in 2-D on `nemo` T-point and `fesomc`; refused on
    FESOM-C sigma and with `rk45`. Backward runs freeze `bgc_n` at start values
    (`BackwardPolicy.FREEZE_STATE`, `backward_frozen_modules`) when
    `retire_below` is unset, and are refused when `retire_below` is set.
    Combines freely with `buoyancy`, `dvm`, `sea_ice`, `windage`, and `stokes`.
  - **Properties and global attributes:** declares `bgc_n` (`float64`, record
    scope, `initial_from="seed_weight"`, written per record wherever position
    is finite; under `numerics.output_float32: true` written as float32 while
    statistics still quantise float64 state), `bgc_m0` (drawn mode,
    `to_write=False`), and `bgc_invalid_rate_steps` (sampled modes, trajectory
    scope, `int32`). Global attributes: `bgc_traits_mode`, rate parameters
    (`bgc_traits_m0`, or `bgc_traits_m0_median`/`bgc_traits_m0_sigma_ln`, or
    `bgc_traits_rate_units` plus `bgc_traits_rate_var` or
    `bgc_traits_rate_stream`), `bgc_traits_q10`, temperature attributes when
    `q10 != 1` (`bgc_traits_t_ref`, `bgc_traits_temp_offset`, plus
    `bgc_traits_temp_var` or `bgc_traits_temp_stream`), `bgc_traits_n0`,
    `bgc_traits_n_init` (`seed_weight` | `n0`), and `bgc_traits_retire_below`
    when set.
- **Tests:** `tests/test_bgc_traits.py`, `tests/test_property_initial_from.py`,
  `tests/test_primary_passive.py`, and `tests/test_statistics_dynamic_weights.py`.

- **Module combinations:** not allowed with `modules.oil` (`bgc_n` and
  `oil_mass` both start from the seed file's one weight column; the run is
  refused).

### 8.7 `modules.oil` — oil spill drift, weathering, and wave entrainment

`oil` (`kelp.modules.oil`, built-in module id `37`, version `"1"`) models oil
parcels released at the sea surface (`z = 0`, status `SURFACED` /
`SURFACE_HIT`) that evaporate (Fingas logarithmic or MEDSLIK wind-driven law),
conserve mass in exact integer quanta (`oil_mass`, `oil_mass_evap`, internal
`int64` `oil_q0`), drift with slick wind drag and optional sea-ice velocity
lock (`ice_ramp: true`), and — in 3-D runs — entrain by breaking waves into
buoyant subsurface droplets (`ALIVE`, diameter `oil_d`) that rise back to the
surface. Providing a JSON oil record file (`record:`) enables
temperature-dependent density and viscosity fits, weathering viscosity growth,
and emulsification (`oil_y`, `oil_rho`, `oil_mu`). Full guide: `docs/oil.md`;
ready template: `examples/config_oil_3d.yaml`.

```yaml
modules:
  oil:
    # record: path/to/oil_record.json   # adios_db JSON record (replaces rho_kgm3, mu_pas, sigma_ow)
    rho_kgm3: 880.0                     # density, (600, 1100) kg m-3 (without record)
    mu_pas: 0.05                        # dynamic viscosity, > 0 Pa s (without record)
    sigma_ow: 0.022                     # interfacial tension, (0.001, 0.1) N m-1 (without record)
    temp_var: temp                      # required: run's own temperature (K or degC units)
    salt_var: salt                      # required: run's own salinity
    evaporation: fingas_log             # fingas_log | medslik | none
    pct_d: 15.0                         # %, required for fingas_log without a record; overrides record
    f_max: 0.6                          # (0, 1], required unless evaporation: none
    # p0_bar: 0.05                      # bar, required with medslik
    # film_m: 1.0e-3                    # m, required with medslik
    # vertical: true                    # default true in 3-D, false in 2-D
    # entrainment: true                 # default same as vertical
    sea_state: waves                    # waves | jonswap_from_wind
    fetch_m: 170000.0                   # m (jonswap_from_wind)
    period_kind: tp                     # tp | tm02 | tm01 (wave period role)
    sigma_log10: 0.4                    # [0.1, 1], droplet size log10 width
    rise_law: tkalich                   # tkalich | johansen2000
    # windage: 0.02                     # [0, 0.1]; default 0.02 with stokes, 0.03 without
    # stokes_attribution: fitted_with_stokes   # required with stokes + explicit windage
    ice_ramp: false                     # true requires ice_stream (field lock on surfaced oil)
    # emulsification: true              # default true with record (needs atmos_stream), false without
    # y_max: 0.85                       # [0, 1), overrides record value
    # f_bull: 0.2                       # [0, 1], overrides record value
    particle_mass_kg: 1.0               # kg, used when seed file has no weight column
    # mass_max_kg: 2.0                  # kg, required with a seed weight column
    # mass_quantum_kg: 1.1920928955078125e-07   # default mass_max_kg * 2**-24
    atmos_stream: atmos                 # data.aux_streams entry with u10, v10 (m s-1)
    waves_stream: waves                 # data.aux_streams entry with hs (m), <period_kind> (s)
    # ice_stream: ice                   # fesom2 or healpix stream with conc, u, v
    dt_vert_s: 60.0                     # s, droplet rise vertical sub-step
    max_forcing_interval_h: 6.0         # h, cadence limit for atmos_stream and waves_stream
    ice_max_interval_d: 1.0             # d, cadence limit for ice_stream
    # seed: 7                           # uint64 RNG seed (default numerics.diffusion.seed)
```

- **Keys** (strict: unknown keys, booleans for numbers, and non-finite values
  are refused with `modules.oil: ...`; `null` counts as unset; legacy keys
  `medslik_n_sub` and `dt_vert` are refused naming the current rule):

| Key | Default | Meaning and valid values |
|---|---|---|
| `record` | *(unset)* | Path to an `adios_db`-schema JSON oil record file (resolved relative to the config folder via `PATH_KEYS`; tilde expanded). KELP bundles no records; download one from the NOAA ADIOS Oil Database and check its licence. Refused alongside `rho_kgm3`, `mu_pas`, or `sigma_ow`. |
| `rho_kgm3`, `mu_pas`, `sigma_ow` | *(required without `record`)* | Fixed oil density in `(600, 1100)` kg m-3, dynamic viscosity `> 0` Pa s, and interfacial tension in `(0.001, 0.1)` N m-1. Refused when `record` is set. |
| `temp_var`, `salt_var` | *(required)* | Variable names in the run's own ocean dataset (sampled once per step; `temp_var` requires kelvin or Celsius `units`; respects `data.ts_convention`). |
| `evaporation` | `fingas_log` | `fingas_log` (Fingas logarithmic law), `medslik` (Mackay–Matsugu wind-driven law), or `none`. |
| `pct_d` | from `record` (required for `fingas_log` without `record`) | Mass percentage distilled at 180 °C in `[0, 100]`. Overrides a record's distillation cuts when set. |
| `f_max` | *(required unless `evaporation: none`)* | Maximum evaporable mass fraction in `(0, 1]`. |
| `p0_bar`, `film_m` | *(required with `medslik`)* | Initial vapour pressure (`bar`, `> 0`) and slick thickness (`m`, `> 0`). |
| `vertical` | `true` (3-D) / `false` (2-D) | Boolean. Enables 3-D water column (`z_levels[0] == 0` required; refused in 2-D and in backward runs). |
| `entrainment` | same as `vertical` | Boolean. Breaking-wave entrainment into droplets; requires `vertical: true`, `atmos_stream`, and either `waves_stream` or `sea_state: jonswap_from_wind`. |
| `sea_state` | `waves` | `waves` (reads `waves_stream`) or `jonswap_from_wind` (Carter fetch-limited sea from `U10` and `fetch_m`). |
| `fetch_m` | `170000.0` | Fetch in metres (`> 0`) for `jonswap_from_wind`. |
| `period_kind` | `tp` | Wave period role read from `waves_stream`: `tp`, `tm02`, or `tm01` (recorded without conversion). |
| `sigma_log10` | `0.4` | Log10 standard deviation of the droplet diameter distribution in `[0.1, 1]`. |
| `rise_law` | `tkalich` | Droplet rise law: `tkalich` (Tkalich and Chan, 2002) or `johansen2000` (Johansen, 2000). |
| `windage` | `0.02` with `stokes`, `0.03` without | Slick 10-m wind drag fraction in `[0, 0.1]` (not percent). `0` turns off wind drag. |
| `stokes_attribution` | `fitted_with_stokes` (when `stokes` active and `windage` omitted) | `fitted_with_stokes`, `fitted_without_stokes`, or `unknown`. Required with `stokes` (`waves`) and an explicit `windage`; refused without `stokes`. |
| `ice_ramp` | `false` | Boolean. Enables per-stage field velocity lock `alpha = clip((A - 0.3) / 0.5, 0, 1)` on `SURFACED` oil (horizontal diffusion unchanged) and `(1 - A)` entrainment damping; requires `ice_stream`. |
| `emulsification` | `true` with `record`, `false` without | Boolean. Water-in-oil emulsification; `true` requires both `record` and `atmos_stream`. |
| `y_max`, `f_bull` | from `record` | Overrides for maximum emulsion water content in `[0, 1)` and onset evaporated fraction in `[0, 1]`; refused without `record`. |
| `particle_mass_kg` | `1.0` | Release mass per particle (`> 0`, kg) when the seed file has no fifth column (unused when a weight column is present). |
| `mass_max_kg` | `particle_mass_kg` (required with seed weight column) | Upper bound on release mass (`> 0`, kg); fixes the mass quantum across shards. |
| `mass_quantum_kg` | `mass_max_kg * 2^-24` | Mass quantum (`>= sys.float_info.min`, kg); `rint(mass_max_kg / q)` must be `< 2^53` (power of two) or `< 2^51` (otherwise). |
| `atmos_stream`, `waves_stream`, `ice_stream` | *(unset)* | Names of `data.aux_streams` entries (`atmos_stream` roles `u10`/`v10` in `m s-1`; `waves_stream` roles `hs` in `m` and `<period_kind>` in `s`; `ice_stream` `fesom2` or `healpix` with roles `conc`, `u`, `v`). |
| `dt_vert_s` | `60.0` | Target vertical sub-step (`> 0`, s) for droplet rise (`n_sub = max(1, ceil(|dt| / dt_vert_s))`). |
| `max_forcing_interval_h` | `6.0` | Maximum interval (`> 0`, h) between consecutive `atmos_stream` or `waves_stream` records. |
| `ice_max_interval_d` | `1.0` | Maximum interval (`> 0`, d) between consecutive `ice_stream` records. |
| `seed` | `numerics.diffusion.seed` | Integer in `[0, 2^64)` for entrainment and droplet-size draws. |

- **Scope, combinations, beaching, and statistics:**
  - Runs on `fesom2` and `healpix` (`dual` geometry) in 2-D (`vertical: false`,
    `mode.sigma_layer` null or `0`, `mode.sigma_mean: false`) and 3-D z-levels
    (`mode.uv_vertical: layer`), with `euler`/`rk2`/`rk4`, linear time
    reconstruction, diffusion off or `split`/`split_rk` (`combined` refused);
    `time.on_exhausted: stop` is required when the run reads an auxiliary
    stream (without one, `cycle` is allowed). Refused on `fesomc`, `fesom14`, `nemo`,
    HEALPix `pixel`, `rk45`, and `pchip`.
  - Release depth must be `0` on every seed row. With `numerics.beaching.enabled:
    true`, `resuspension` must be `never` (refused at load otherwise).
  - Backward runs require `vertical: false` (weathering frozen via
    `BackwardPolicy.FREEZE_STATE`; `vertical: true` refused).
  - Refused alongside `buoyancy`, `dvm`, `windage`, `sea_ice` (both modes),
    `biofouling`, `regulated_sinking`, `bgc_traits` (both modules start a
    property from the one weight column of the seed file), and `stokes`
    (`source: wind_fraction`); allowed with `stokes` (`source: waves`).
  - With `statistics.weights.property: oil_mass`, `quantum` and `max` must
    match `oil`'s effective `mass_quantum_kg` and `mass_max_kg` and `units`
    must be `kg` (`docs/oil.md` §3, `docs/statistics/weights.md` §6.2).
  - Declares `oil_mass`, `oil_mass_evap`, `oil_f_evap` (plus `oil_d` with
    entrainment, and `oil_y`, `oil_rho`, `oil_mu` with a record) as written
    record properties, `oil_q0` (`int64`, plus column internals) as internal
    `restart=True` properties, and nine `int32` trajectory counters
    (`oil_n_entrained`, `oil_n_surfaced`, `oil_n_beached`, `oil_n_ts_invalid`,
    `oil_n_wind_invalid`, `oil_n_sea_state_invalid`, `oil_n_ice_invalid`,
    `oil_n_not_lighter`, `oil_n_below_pour_point`).
- **Tests:** `tests/test_oil_config.py`, `tests/test_oil_kernels.py`,
  `tests/test_oil_mass.py`, `tests/test_oil_entrainment.py`,
  `tests/test_oil_drag_lock.py`, `tests/test_oil_records.py`,
  `tests/test_oil_v2.py`, and `tests/test_oil_runs.py`.

### 8.8 `modules.biofouling` — algal biofouling of microplastic spheres

Full guide (equations, published sources, surface held rule, `dt_ode` and
outer-step coupling table, model variable pairings, accepted units, invalid
samples, caveats, and output attributes): `docs/biofouling.md`. Ready
template: `examples/config_biofouling.yaml`.

`biofouling` (`kelp.modules.biofouling`, built-in module id `39`, version
`"2"`) tracks spherical plastic particles of radius `r_pl` and density
`rho_pl` that accumulate an algal biofilm `bf_a` (`cells m-2`) from ambient
algae and primary production (Kooi et al. 2017; Lobelle et al. 2021; Fischer
et al. 2022), update their fouled radius `bf_r_tot`, bulk density
`bf_rho_tot`, and settling velocity `bf_w` (`m s-1`, positive down) once per
step in `update_state`, and apply `bf_w` as the sole vertical velocity inside
the vertical column step.

```yaml
modules:
  biofouling:
    r_pl: 1.0e-3                       # required: m, sphere radius in [1e-7, 1e-3]
    rho_pl: 920.0                      # required: kg m-3 in (0, 2000]
    law: dietrich1982                  # dietrich1982 (default) | stokes | cheng2009
    basis: carbon                      # carbon (default) | nitrogen
    growth: npp                        # npp (default) | none (collision only)
    bgc_stream: bgc                    # OR algae_vars / npp_vars / npp_denom_vars on primary
    npp_denom: true                    # with bgc_stream and growth: npp (default false)
    algae_units: mmol_m3               # optional override: mmol_m3 | mol_m3
    npp_units: mmol_m3_d               # optional override (required for per-day REcoM NPP)
    temp_var: temp                     # primary 3-D T (K or degC/C units required)
    salt_var: salt                     # primary 3-D S (interpreted via data.ts_convention)
    surface_outcome: clamp_alive       # required; only accepted value
    bed_outcome: to_settled            # required: clamp_alive | to_settled | to_retired
    guard:
      w_max: 0.05                      # optional m/s bound for layer-crossing warnings
      layer_fraction: 0.5              # c_w in (0, 1], default 0.5
```

- **Keys, defaults, and valid values** (strict parser: unknown keys, booleans
  in numeric fields, and non-finite numbers are refused with
  `modules.biofouling: ...` before any range check):

| Key | Units | Default | Valid values and meaning |
|---|---|---|---|
| `r_pl` | m | *(required)* | Finite in `[1e-7, 1e-3]` (clean sphere radius, one value per run). |
| `rho_pl` | `kg m-3` | *(required)* | Finite in `(0, 2000]` (clean polymer density). |
| `law` | — | `dietrich1982` | `dietrich1982` (sphere `CSF = 1`, `powers = 6`), `stokes`, or `cheng2009`. |
| `rho_bf` | `kg m-3` | `1388.0` | Finite in `(1000, 2000]` (biofilm density). |
| `v_a` | `m3` | `2.0e-16` | Finite in `(0, 1e-12]` (volume of one algal cell). |
| `a0` | `m-2` | `0.0` | Finite `>= 0` (initial attached algal cells per unit clean surface). |
| `m_a` | `d-1` | `0.39` | Finite `>= 0` (grazing rate; converted to `s-1`). |
| `r20` | `d-1` | `0.1` | Finite `>= 0` (respiration rate at `20 °C`; converted to `s-1`). |
| `q10` | — | `2.0` | Finite `> 0` (respiration temperature factor). |
| `gamma` | `s-1` | `2.0` | Finite `>= 0` (shear rate in encounter kernel). |
| `mu_max` | `d-1` | `1.85` | Finite `>= 0` (maximum algal growth rate cap; converted to `s-1`). |
| `collision_eff` | — | `1.0` | Finite in `[0, 1]` (collision attachment efficiency). |
| `dt_ode` | s | `3600.0` | Finite in `(0, 86400]`; `n_ode = max(1, ceil(\|dt\| / dt_ode)) <= 2**31`. |
| `basis` | — | `carbon` | `carbon` (`12.011 / 2726e-9` cells/mmol C) or `nitrogen` (`14.007 / 356.04e-9` cells/mmol N). |
| `growth` | — | `npp` | `npp` (production over denominator, capped at `mu_max`) or `none` (collision only, `mu_A = 0`). |
| `algae_vars` | — | *(required without `bgc_stream`)* | List of exactly one non-empty primary variable name; multi-variable lists require `bgc_stream`; refused when present beside `bgc_stream`. |
| `npp_vars` | — | *(required with `growth: npp` without `bgc_stream`)* | List of one primary variable name; refused when present beside `bgc_stream`; ignored when `growth: none` without `bgc_stream`. |
| `npp_denom_vars` | — | `null` (uses `algae_vars`) | List of one primary variable name; refused when present beside `bgc_stream`; ignored when `growth: none` without `bgc_stream`. |
| `bgc_stream` | — | `null` | Name of a `data.aux_streams` entry (cannot be `"primary"`) providing `algae`, `npp` (`growth: npp`), and `npp_denom` (`npp_denom: true`). |
| `npp_denom` | — | `false` | Boolean (`true` valid only with `bgc_stream` and `growth: npp`; ignored with `growth: none`). |
| `algae_units` | — | `null` | `mmol_m3` (`1`) or `mol_m3` (`1e3`); overrides the `units` attribute for both `algae` and `npp_denom`. Recognised attributes: `mmol/m3`, `mmol m-3`, `mol/m3`, `mol m-3`. |
| `npp_units` | — | `null` | `mmol_m3_d`, `mmol_m3_s`, `mol_m3_s`, `mol_m3_d`, or (`basis: carbon` only) `mgC_m3_d`; ignored with `growth: none`. Recognised attributes: `mmol/m3/s`, `mol/m3/s`, `molC/m3/s`. |
| `temp_var`, `salt_var` | — | `temp`, `salt` | Non-empty primary dataset variable names (`temp_var` requires kelvin or Celsius `units`; `salt_var` units not checked; follows `data.ts_convention`). |
| `guard` | `{layer_fraction: 0.5}` | `{layer_fraction: 0.5}` | Optional mapping with `w_max` (finite `> 0` `m s-1`, optional) and `layer_fraction` (finite in `(0, 1]`). |
| `surface_outcome` | — | *(required)* | `clamp_alive` only (`to_surfaced` is refused). |
| `bed_outcome` | — | *(required)* | `clamp_alive` (stays `ALIVE` on the bed, only loses biofilm there, and rises when it is lighter than the water), `to_settled`, or `to_retired`. |
| `max_bgc_interval_s` | s | `432000.0` | Finite `> 0` (BGC record-interval limit, plus `60 s` tolerance; checked on unshifted source stamps; the refusal names this key). |

- **Scope, incompatibilities, and output:**
  - **3-D z-level forward runs only** (`fesom2`, `fesom14`, `healpix` `dual`,
    and NEMO C-grid with `mesh.nemo_grid: cgrid`, row `side_3d_biofouling`,
    `nemo.md` §5b; `euler`/`rk2`/`rk4`; `temporal_reconstruction: linear`).
    Refused in 2-D, on FESOM-C sigma, on HEALPix `pixel`, with `rk45`, with
    `pchip`, and in backward runs (`BackwardPolicy.REFUSE`). Every field
    must have a vertical dimension (2-D and `cf_latlon` stream fields are
    refused). On a stream list role, members must share one `units` attribute
    unless overridden by `data.aux_streams.<name>.variables.<role>.units`
    (checked even when `algae_units` or `npp_units` is set).
  - Refused with `modules.oil` (rule `oil_biofouling`, regardless of
    `oil.vertical`) and with any other writer of `velocity.vertical`
    (`buoyancy`, `dvm`, `regulated_sinking`; rule `vertical_biofouling`).
    Allowed with `bgc_traits` and horizontal `velocity_add` modules
    (`windage`, `stokes`).
  - Declares `reads_ts_convention() = True`: setting `data.ts_convention:
    teos10` writes `biofouling_ts_convention = "teos10"` and records `teos10`
    in the resume run record and statistics compatibility record.
  - Emits an outer-step warning (`OuterGuard("biofilm-depth coupling", ...)`)
    when `|numerics.dt|` exceeds `120 s` (`r_pl > 1e-4 m`), `600 s`
    (`1e-5 < r_pl <= 1e-4 m`), or `3600 s` (`r_pl <= 1e-5 m`).
  - Writes record-scope `float64` properties `bf_a`, `bf_r_tot`,
    `bf_rho_tot`, `bf_w` (`float32` under `output_float32: true`) and 1-D
    `(trajectory,)` `int32` counters `bf_invalid_ts_steps`,
    `bf_invalid_bgc_steps`, `bf_layer_cross_steps` (unaffected by
    `output_float32`, printed as cumulative totals at leg end, persisted in
    restarts; 44 B per particle). Global attributes carry the `biofouling_`
    prefix (`biofouling.md` §9).
- **Tests:** `tests/test_biofouling_kernels.py`,
  `tests/test_biofouling_config.py`, `tests/test_pair_rules_vertical.py`,
  `tests/test_const_int_input.py`, `tests/test_primary_cadence.py`,
  `tests/test_field_has_depth.py`, `tests/test_biofouling_runs.py`, and
  `tests/test_physics_ast.py`.

### 8.9 `modules.regulated_sinking` — nutrient-regulated phytoplankton sinking

Full guide (relaxation and logistic laws, equations, Richardson and Cullen
1995 parameter-synthesis caveat, DIN units and cadence, layer-crossing guards,
invalid samples, and output attributes): `docs/regulated_sinking.md`.

`regulated_sinking` (`kelp.modules.regulated_sinking`, built-in module id
`40`, version `"1"`) advances a per-particle sinking index `rs_s` in `[0, 1]`
once per step in `update_state` from the ambient dissolved inorganic nitrogen
(DIN, `mmol m-3`) held at the step start, computes
`rs_w = w_min + (w_max - w_min) * rs_s` (`m s-1`, positive down), and applies
`rs_w` as the sole vertical velocity inside the vertical column step.

```yaml
modules:
  regulated_sinking:
    law: relax                         # relax (default) | logistic
    w_min: 0.0                         # m/d, nitrate-replete (negative values rise)
    w_max: 1.1                         # m/d, nitrate-starved
    tau: 25.0                          # h
    k_n: 1.95                          # mmol m-3 (relax only)
    # n_dep: 0.5                       # mmol m-3 (logistic only)
    # tau_r: 24.0                      # h (logistic only)
    # s_floor: 0.009900990099009901    # 1/101 (logistic only)
    s0: 0.0                            # initial index at release in [0, 1]
    din_var: DIN                       # primary 3-D DIN, OR omit and set bgc_stream
    # din_units: mmol_m3               # optional override: mmol_m3 | mol_m3
    surface_outcome: clamp_alive       # required; only accepted value
    bed_outcome: to_retired            # required: clamp_alive | to_settled | to_retired
```

- **Keys, defaults, and valid values** (strict parser: unknown keys, keys of
  the other law, booleans in numeric fields, and non-finite numbers are
  refused with `modules.regulated_sinking: ...` before any range check):

| Key | Units | Default | Valid values and meaning |
|---|---|---|---|
| `law` | — | `relax` | `relax` or `logistic`. |
| `w_min` | `m d-1` | `0.0` | Finite `<= w_max` (positive down; negative rises; converted to `m s-1`). |
| `w_max` | `m d-1` | `1.1` | Finite `>= w_min` (converted to `m s-1`). |
| `tau` | h | `25.0` | Finite `> 0` (converted to s). |
| `k_n` | `mmol m-3` | `1.95` | Finite `> 0` (`relax` only; refused with `logistic`). |
| `n_dep` | `mmol m-3` | `0.5` | Finite `> 0` (`logistic` only; refused with `relax`). |
| `tau_r` | h | `24.0` | Finite `> 0` (converted to s; `logistic` only; refused with `relax`). |
| `s_floor` | — | `1/101` | Finite in `(0, 1)` (`logistic` only; refused with `relax`). |
| `s0` | — | `0.0` | Finite in `[0, 1]` (initial sinking index at release). |
| `din_var` | — | `DIN` | Non-empty primary variable name; refused when present beside `bgc_stream`. |
| `bgc_stream` | — | `null` | Name of a `data.aux_streams` entry (cannot be `"primary"`) providing role `din`. |
| `din_units` | — | `null` | `mmol_m3` (`1`) or `mol_m3` (`1e3`). Recognised attributes: `mmol/m3`, `mmol m-3`, `mol/m3`, `mol m-3`. |
| `guard` | `{layer_fraction: 0.5}` | `{layer_fraction: 0.5}` | Mapping with `layer_fraction` in `(0, 1]` (`w_max` is refused: the bound is `max(\|w_min\|, \|w_max\|)`). |
| `surface_outcome` | — | *(required)* | `clamp_alive` only (`to_surfaced` is refused). |
| `bed_outcome` | — | *(required)* | `clamp_alive`, `to_settled`, or `to_retired`. |
| `max_bgc_interval_s` | s | `432000.0` | Finite `> 0` (DIN record-interval limit, plus `60 s` tolerance; checked on unshifted source stamps; the refusal names this key). |

- **Scope, incompatibilities, and output:**
  - **3-D z-level forward runs only** (`fesom2`, `fesom14`, `healpix` `dual`,
    and NEMO C-grid with `mesh.nemo_grid: cgrid`, row
    `side_3d_regulated_sinking`, `nemo.md` §5b; `euler`/`rk2`/`rk4`). Refused
    in 2-D, on FESOM-C sigma, on HEALPix `pixel`, with `rk45`, and in backward
    runs (`BackwardPolicy.REFUSE`). Primary `din_var` also refuses
    `temporal_reconstruction: pchip`, whereas `bgc_stream` refuses
    `time.on_exhausted: cycle`. DIN must have a vertical dimension (2-D and
    `cf_latlon` stream fields are refused).
  - Refused with `modules.oil` (rule `oil_regulated`, regardless of
    `oil.vertical`) and with any other writer of `velocity.vertical`
    (`buoyancy`, `dvm`, `biofouling`; rule `vertical_regulated`). Allowed with
    `bgc_traits` and horizontal `velocity_add` modules (`windage`, `stokes`).
  - Does not read `data.ts_convention`.
  - Automatically emits `OuterGuard("layer crossing", ...)` and (with `A_z`
    enabled) a `"warn"` `SubstepGuard("layer crossing", ...)` from
    `w_bound = max(|w_min|, |w_max|)` whenever `w_bound > 0`.
  - Writes record-scope `float64` properties `rs_s` and `rs_w` (`float32`
    under `output_float32: true`) and 1-D `(trajectory,)` `int32` counters
    `rs_invalid_din_steps` and `rs_layer_cross_steps` (unaffected by
    `output_float32`, printed as cumulative totals at leg end, persisted in
    restarts; 24 B per particle). Global attributes carry the
    `regulated_sinking_` prefix (`regulated_sinking.md` §9).
- **Tests:** `tests/test_regulated_sinking_kernels.py`,
  `tests/test_regulated_sinking_config.py`, `tests/test_pair_rules_vertical.py`,
  `tests/test_primary_cadence.py`, `tests/test_field_has_depth.py`,
  `tests/test_regulated_sinking_runs.py`, and `tests/test_physics_ast.py`.

### 8.10 `modules.iceberg` — icebergs that drift, melt, capsize, ground and break up

Full guide with the equations and their sources: `docs/iceberg.md`. Ready
templates: `examples/config_iceberg.yaml` (iceberg run) and
`examples/config_iceberg_meltwater.yaml` (passive 3-D meltwater run seeded by
`utils/iceberg_seeds.py`).

`iceberg` (`kelp.modules.iceberg`, built-in module id `41`, version `"1"`) makes
every particle an iceberg, or `scale` equal ones. An iceberg drifts at the sea
surface (`SURFACED` / `ICEBERG`, code `12`) with the current averaged over its
draft and the wind drift of Wagner et al. (2017a), and moves with sea ice that is
dense and strong (Rackow et al., 2017). It melts at the base and at the sides and
is eroded by waves. It capsizes when it is too narrow for its thickness (Wagner et
al., 2017b), may break up into fragments (England et al., 2020; Huth et al., 2022),
rests while its keel is on the bed (`SETTLED` / `GROUNDED`, code `10`), floats
again when it is thin enough, and ends when it has melted (`RETIRED` / `MELTED`,
code `6`).

```yaml
modules:
  iceberg:
    length_m:    {source: seed_column, column: 7}   # m, [1, 500000], or one number
    width_m:     {source: seed_column, column: 8}   # m; length and width in either order
    thickness_m: {source: seed_column, column: 9}   # m, [1, 1000] (total thickness, not draft)
    scale:       {source: seed_column, column: 10}  # > 0; default 1.0
    temp_var: temp                       # ocean temperature (K or degC); needed with decay
    salt_var: salt                       # needed with basal_gate: freezing, basal_law: three_equation
                                         # or side_melt: rackow2017
    atmos_stream: atmos                  # 10-m wind stream (u10, v10)
    ice_stream: ice                      # sea-ice stream (conc, u, v, volume); needed with lock
    current: draft_mean                  # draft_mean | surface
    lock: true                           # sea-ice velocity lock
    lock_strength: true                  # false: concentration ramp alone
    # lock_max_length_m: 80000           # m, > 0; the ice does not carry longer icebergs; default: no limit
    thickness_source: volume             # volume (per unit area) | thickness
    decay: true                          # false: no melt
    coeffs: martin_adcroft2010           # martin_adcroft2010 | england2020
    basal_law: weeks_campbell1973        # weeks_campbell1973 | three_equation
    basal_level: keel                    # keel | surface
    slip_ref: keel                       # keel | current (needed with current: surface)
    slip_background: 0.0                 # m s-1, [0, 0.3]; for the melt at the base alone
    basal_gate: freezing                 # freezing | none; with basal_law: weeks_campbell1973 only
    # heat_transfer: 1.1e-3              # (0, 0.1]; these three with basal_law: three_equation only
    # salt_transfer: 3.1e-5              # (0, 0.1]
    # ice_temperature: -15.0             # degC, [-60, 0]
    side_melt: merino2016                # merino2016 | neshyba_josberger1980 | rackow2017
    erosion: martin_adcroft2010          # martin_adcroft2010 | england2020
    basal_factor: 1.0                    # [0, 100]; multiplies the melt at the base; 0: off
    side_factor: 1.0                     # the same for the sides
    erosion_factor: 1.0                  # the same for the waves
    slip_floor: 0.01                     # m s-1, [0, 0.1]
    capsize: true
    breakup: none                        # none | england2020 | huth2022 (needs decay: true)
    # breakup_rate_per_day: 4.0          # (0, 100], mean <= 8/step; breakup: england2020 only
    # breakup_youngs_modulus: 1.0e+8     # Pa, [1e6, 1e10]; default 1e8 (england2020), 1e7 (huth2022)
    # breakup_yield_stress: 2.5e+5       # Pa, [1e3, 1e7]; breakup: huth2022 only
    # seed: 7                            # integer in [0, 2**64); breakup: england2020 only
    grounding: true
    boundaries_as_coast: false           # true required on regional meshes
    rho_berg: 850.0                      # kg m-3, (800, 920)
    rho_water: 1025.0                    # kg m-3, (1000, 1040)
    c_air: 1.3                           # > 0
    c_water: 0.9                         # > 0
    # gamma: 0.018659                    # [0, 0.1]; default derived from densities and drags
    mass_quantum_kg: 1000.0              # kg, > 0
    max_forcing_interval_h: 6.0          # wind cadence limit, h
    ocean_max_interval_d: 1.0            # ocean cadence limit, d
    ice_max_interval_d: 1.0              # ice cadence limit, d
```

- **Where it runs:** `fesom2` (node or element velocities) and `healpix` (`dual`)
  meshes, 2-D or 3-D z-levels, forward in time. `numerics.integrator` `euler`, `rk2`
  or `rk4`; `numerics.uv_interp` `barycentric` or `leastsq`; `numerics.elem_search:
  local`; `numerics.temporal_reconstruction: linear`; `mode.uv_vertical: layer`;
  `time.on_exhausted: stop`; `numerics.dt` at most `86400` s.
- **`numerics.sample_interp`** must be `barycentric` or `nearest` with `side_melt:
  merino2016` (the default) or `rackow2017`; its own default `leastsq` is refused there.
- **2-D runs** need `current: surface`, and with `decay: true` also `side_melt: neshyba_josberger1980`,
  `basal_level: surface` and `slip_ref: current`; `grounding: false` where the store has no bed;
  `mode.sigma_layer` null or `0` and `mode.sigma_mean: false`.
- **Regional meshes** (a regional extract, `mesh.crop_bbox`, or less than 55 % of the
  globe) need `boundaries_as_coast: true`; every edge of the mesh then acts
  as a coast, also the open ones. Icebergs slide along a coast (`berg_n_slid`) and are held
  only where nothing is left of the motion along it (`berg_n_held`).
- **`slip_ref`** is the water whose speed past the iceberg melts its base: `keel` the
  layer that holds the keel, `current` the current that moves the iceberg.
- **`lock_max_length_m`** (default: none) is a length in metres above which the sea ice does not
  carry an iceberg: while its present length is greater, it drifts as with `lock: false`. Refused
  with `lock: false`. `docs/iceberg.md` §3.1 says when giant icebergs need it.
- **`basal_law`** is the law of the melt at the base: `weeks_campbell1973` (Weeks and Campbell,
  1973, the law of most iceberg models), or `three_equation`, the balances of heat and salt at the base with the freezing point there
  (Jenkins et al., 2010). The second needs `salt_var` and refuses `basal_gate`, whose condition
  it contains. `heat_transfer`, `salt_transfer` and `ice_temperature` are its numbers; `weeks_campbell1973`
  refuses them.
- **`basal_factor`, `side_factor`, `erosion_factor`** multiply the three rates; 0 switches a
  process off. `docs/iceberg.md` §3.1 has a table of all choices and three ready blocks.
- **`slip_background`** is the speed of the water at the base that the ocean output does not
  have, such as tides. Both laws add it in quadrature to the slip, before `slip_floor`.
- **`breakup`** is `none` (default), `england2020` (Poisson draw with `breakup_rate_per_day`,
  `breakup_youngs_modulus` default `1.0e+8` Pa, and `seed`; refused if mean pieces per step
  exceeds `8`; active while drifting, `L > 3 l`, and step-end ice concentration `<= 0.5`),
  or `huth2022` (deterministic underwater foot area with `breakup_youngs_modulus` default
  `1.0e+7` Pa and `breakup_yield_stress` default `2.5e+5` Pa; requires `decay: true`;
  no ice concentration cutoff). A key belonging to another breakup scheme is refused.
  Both schemes: `docs/iceberg/physics.md` §10. Further runs with the fragments and the
  meltwater (`utils/iceberg_seeds.py`): `docs/iceberg/meltwater.md`.
- **Warning:** icebergs narrower than a tenth of their thickness (sides in km beside a
  thickness in m).
- **Refused:** diffusion, every other physics module, backward runs, a release depth
  other than `0`. `numerics.beaching` has no effect on icebergs.
- **Output:** the sizes, the depth of the water, the mass, the melt by process, and
  (with breakup) `berg_calved` at every record, plus the released mass and ten counters
  once per trajectory (`docs/iceberg/output.md` §8); 144 bytes per particle with `breakup: none`,
  152 bytes with `england2020`, and 176 bytes with `huth2022` (which also keeps three
  restart-only foot properties), all in the restart. Global attributes `iceberg_<key>`
  (random seed of `england2020` in `modules_seeds`).
- **Statistics weights:** with `statistics.weights` on `berg_mass` or `berg_dmelt`,
  `quantum` must equal `mass_quantum_kg` and `units` must be `kg`. For `berg_mass`,
  `max` must not be below the largest released mass of a particle (released minus sum over
  statuses equals melted plus calved mass). Weighted items with `berg_dmelt` need
  `every_steps: 1` (`berg_dmelt` holds melt only, not calved mass).
- **Tests:** `tests/test_iceberg_kernels.py`, `tests/test_iceberg_config.py`,
  `tests/test_iceberg_runs.py`, `tests/test_iceberg_restart.py`,
  `tests/test_iceberg_statistics.py`, `tests/test_iceberg_seeds.py`, `tests/test_iceberg_chain.py`,
  `tests/test_column_mean.py`, `tests/test_coast_hold.py`,
  `tests/test_grounded_status.py`, `tests/test_column_requirements.py`,
  `tests/test_step_inputs.py`, `tests/test_property_reset.py`,
  `tests/test_column_terms.py`, `tests/test_column_loop.py`, and
  `tests/test_physics_ast.py`.

## 9. Command-line overrides

`kelp run config.yaml` accepts overrides that win over the YAML values:

| Flag | Overrides |
|---|---|
| `-o / --output PATH` | `data.output_path` (the default statistics store follows it: `<stem>_stats.zarr`, §7.1) |
| `--checkpoint-freq N` | `numerics.checkpoint_freq` |
| `--temporal-interp` | `numerics.temporal_interp` (only forces *on*; absence keeps the YAML value) |
| `--seed N` | `numerics.diffusion.seed` (re-validated) |
| `--flush-every N` | `numerics.output_flush_every` (NetCDF only; re-validated) |
| `-v / --verbose` | progress + per-step timing |

## 10. Quick checklist for writing a config

1. Pick `mesh.type` (`fesom2`, `fesom14`, `fesomc`, `healpix` or `nemo`) — this fixes the
   vertical coordinate, the default variable names, and the file-discovery rules.
2. Point `mesh.meshpath` at the mesh; prefer NetCDF mesh-diag or Zarr for
   large FESOM2 meshes.
3. Pin input files explicitly (`ncinput` + `ncinput_v`/`ncinput_w`) unless you
   deliberately want FESOM2 directory discovery — then keep the directory
   clean and remember: first sorted `u*`/`v*`/`w*`/`ssh*` match only.
4. Set `data.time_averaging` explicitly (`mean` for averaged output stamped at
   the end of its window, `instant` for snapshots) — never rely on the guess.
   Stamps at the window start (or any other place than the window end) →
   `data.time_stamp` + `data.time_window` instead, without `time_averaging`
   (daily means stamped at 00:00 of their day: `time_stamp: start`,
   `time_window: calendar_day`). **Except `fesom14`**: leave `time_averaging`
   unset; the reader resolves the record times from the files (time bounds or
   the raw writer's schedule), and `data.time_stamp` + `data.time_window` say
   what the stamps mean when the files cannot.
5. 3-D run (FESOM2 `unod`/`vnod` or `u`/`v`, HEALPix, FESOM-C)?
   Decide `mode.uv_vertical`: `layer` (default) or `linear` in depth (node
   u/v: `uv_interp: barycentric`; element u/v: `leastsq`, `edge_leastsq` or
   `barycentric`, on FESOM2 with a mesh diagnostic that has `nlevels` or
   `zbar_e_bottom`; on FESOM-C linear in the sigma fraction); check the
   output's `uv_vertical` attribute.
   (`fesom14`: its u/v are on the levels and always linear in depth — leave the
   key unset.)
6. Decide discrete vs temporal-interp: `dt == file_dt` with
   `temporal_interp: false`, or `dt < file_dt` with `temporal_interp: true`.
7. Set the window: `start_time_idx` (or `start_date`) + `n_steps` (or
   `duration_days`), and `on_exhausted`.
8. Give `data.output_path` (`.nc` or `.zarr`) for anything longer than a toy
   run; add `checkpoint_freq` for long runs (resumable restart). If you want to
   **watch the output as it grows** or the run might be interrupted, prefer
   `.zarr` (lock-free, readable mid-run; records appear a chunk of up to 256 at a time) or `numerics.output_flush_every: N`
   (buffered NetCDF) — a plain `.nc` is HDF5-locked and unreadable until close.
9. Want maps, section crossings or status changes of many particles without
   writing every trajectory at every step? Add a `statistics:` section (§7,
   `statistics.md`), and thin the trajectories with `statistics.trajectories`.
10. Verify with `kelp info config.yaml` (mesh loads, dataset opens, time
   range is what you expect, the statistics items and their sizes), then a short
   `n_steps` smoke run with `--verbose`.

## 11. References

- ADIOS Oil Database (`adios_db` schema), NOAA Office of Response and Restoration. https://adios.orr.noaa.gov/
- Bandara, K., Varpe, Ø., Wijewardene, L., Tverberg, V., & Eiane, K. (2021). Two hundred years of zooplankton vertical migration research. *Biological Reviews*, 96, 1547-1589. https://doi.org/10.1111/brv.12715
- Bianchi, D., & Mislan, K. A. S. (2016). Global patterns of diel vertical migration times and velocities from acoustic data. *Limnology and Oceanography*, 61, 353-364. https://doi.org/10.1002/lno.10219
- Breivik, Ø., Bidlot, J.-R., & Janssen, P. A. E. M. (2016). A Stokes drift approximation based on the Phillips spectrum. *Ocean Modelling*, 100, 49-56. https://doi.org/10.1016/j.ocemod.2016.01.005
- Breivik, Ø., Janssen, P. A. E. M., & Bidlot, J.-R. (2014). Approximate Stokes drift profiles in deep water. *Journal of Physical Oceanography*, 44(9), 2433-2445. https://doi.org/10.1175/JPO-D-14-0020.1
- Carter, D. J. T. (1982). Prediction of wave height and period for a constant wind velocity using the JONSWAP results. *Ocean Engineering*, 9(1), 17-33. https://doi.org/10.1016/0029-8018(82)90042-7
- Cisewski, B., Strass, V. H., Rhein, M., & Krägefsky, S. (2010). Seasonal variation of diel vertical migration of zooplankton from ADCP backscatter time series data in the Lazarev Sea, Antarctica. *Deep-Sea Research Part I: Oceanographic Research Papers*, 57, 78-94. https://doi.org/10.1016/j.dsr.2009.10.005
- Dagestad, K.-F., Röhrs, J., Breivik, Ø., & Ådlandsvik, B. (2018). OpenDrift v1.0: a generic framework for trajectory modelling. *Geoscientific Model Development*, 11(4), 1405-1420. https://doi.org/10.5194/gmd-11-1405-2018
- De Dominicis, M., Pinardi, N., Zodiatis, G., & Lardner, R. (2013). MEDSLIK-II, a Lagrangian marine surface oil spill model for short-term forecasting – Part 1: Theory. *Geoscientific Model Development*, 6(6), 1851-1869. https://doi.org/10.5194/gmd-6-1851-2013
- Delandmeter, P., & van Sebille, E. (2019). The Parcels v2.0 Lagrangian framework: new field interpolation schemes. *Geoscientific Model Development*, 12(8), 3571-3584. https://doi.org/10.5194/gmd-12-3571-2019
- Dormand, J. R., & Prince, P. J. (1980). A family of embedded Runge–Kutta formulae. *Journal of Computational and Applied Mathematics*, 6(1), 19-26. https://doi.org/10.1016/0771-050X(80)90013-3
- Durgadoo, J. V., Biastoch, A., New, A. L., Rühs, S., Nurser, A. J. G., Drillet, Y., & Bidlot, J.-R. (2021). Strategies for simulating the drift of marine debris. *Journal of Operational Oceanography*, 14(1), 1-12. https://doi.org/10.1080/1755876X.2019.1602102
- Fingas, M. F. (2004). Modeling evaporation using models that are not boundary-layer regulated. *Journal of Hazardous Materials*, 107(1-2), 27-36. https://doi.org/10.1016/j.jhazmat.2003.11.007
- Fischer, R., Lobelle, D., Kooi, M., Koelmans, A., Onink, V., Laufkötter, C., Amaral-Zettler, L., Yool, A., & van Sebille, E. (2022). Modelling submerged biofouled microplastics and their vertical trajectories. *Biogeosciences*, 19, 2211-2234. https://doi.org/10.5194/bg-19-2211-2022
- Fritsch, F. N., & Carlson, R. E. (1980). Monotone Piecewise Cubic Interpolation. *SIAM Journal on Numerical Analysis*, 17(2), 238-246. https://doi.org/10.1137/0717021
- Johansen, Ø. (2000). DeepBlow – a Lagrangian plume model for deep water blowouts. *Spill Science & Technology Bulletin*, 6(2), 103-111. https://doi.org/10.1016/S1353-2561(00)00042-6
- Johnsen, I. A., Fiksen, Ø., Sandvik, A. D., & Asplin, L. (2014). Vertical salmon lice behaviour as a response to environmental conditions and its influence on regional dispersion in a fjord system. *Aquaculture Environment Interactions*, 5(2), 127-141. https://doi.org/10.3354/aei00098
- Kooi, M., van Nes, E. H., Scheffer, M., & Koelmans, A. A. (2017). Ups and downs in the ocean: effects of biofouling on vertical transport of microplastics. *Environmental Science & Technology*, 51, 7963-7971. https://doi.org/10.1021/acs.est.6b04702
- Last, K. S., Hobbs, L., Berge, J., Brierley, A. S., & Cottier, F. (2016). Moonlight drives ocean-scale mass vertical migration of zooplankton during the Arctic winter. *Current Biology*, 26, 244-251. https://doi.org/10.1016/j.cub.2015.11.038
- Lobelle, D., Kooi, M., Koelmans, A. A., Laufkötter, C., Jongedijk, C. E., Kehl, C., & van Sebille, E. (2021). Global modeled sinking characteristics of biofouled microplastic. *Journal of Geophysical Research: Oceans*, 126, e2020JC017098. https://doi.org/10.1029/2020JC017098
- Mackay, D., & Matsugu, R. S. (1973). Evaporation rates of liquid hydrocarbon spills on land and water. *The Canadian Journal of Chemical Engineering*, 51(4), 434-439. https://doi.org/10.1002/cjce.5450510407
- McDougall, T. J., & Barker, P. M. (2011). *Getting started with TEOS-10 and the Gibbs Seawater (GSW) Oceanographic Toolbox*. SCOR/IAPSO WG127.
- Michalsky, J. J. (1988). The Astronomical Almanac's algorithm for approximate solar position (1950–2050). *Solar Energy*, 40, 227-235. https://doi.org/10.1016/0038-092X(88)90045-X
- Nordam, T., Kristiansen, R., Nepstad, R., van Sebille, E., & Booth, A. M. (2023). A comparison of Eulerian and Lagrangian methods for vertical particle transport in the water column. *Geoscientific Model Development*, 16, 5339-5363. https://doi.org/10.5194/gmd-16-5339-2023
- Richards, S. A., Possingham, H. P., & Noye, J. (1996). Diel vertical migration: modelling light-mediated mechanisms. *Journal of Plankton Research*, 18, 2199-2222. https://doi.org/10.1093/plankt/18.12.2199
- Richardson, T. L., & Cullen, J. J. (1995). Changes in buoyancy and chemical composition during growth of a coastal marine diatom: ecological and biogeochemical consequences. *Marine Ecology Progress Series*, 128, 77-90. https://doi.org/10.3354/meps128077
- Scheffer, M., Baveco, J. M., DeAngelis, D. L., Rose, K. A., & van Nes, E. H. (1995). Super-individuals a simple solution for modelling large populations on an individual basis. *Ecological Modelling*, 80(2-3), 161-170. https://doi.org/10.1016/0304-3800(94)00055-M
- Steidle, L., & Vennell, R. (2024). Phytoplankton retention mechanisms in estuaries: a case study of the Elbe estuary. *Nonlinear Processes in Geophysics*, 31(1), 151-164. https://doi.org/10.5194/npg-31-151-2024
- Sutherland, G., Chang, K.-H., & Pestieau, P. (2024). Revisiting the leeway of shipping containers: a case study of the M/V Zim Kingston incident. *Ocean Dynamics*, 74(3), 237-249. https://doi.org/10.1007/s10236-024-01600-3
- Tkalich, P., & Chan, E. S. (2002). Vertical mixing of oil droplets by breaking waves. *Marine Pollution Bulletin*, 44(11), 1219-1229. https://doi.org/10.1016/S0025-326X(02)00178-9
- Wagner, T. J. W., Eisenman, I., Ceroli, A. M., & Constantinou, N. C. (2022). How winds and ocean currents influence the drift of floating objects. *Journal of Physical Oceanography*, 52(5), 907-916. https://doi.org/10.1175/JPO-D-20-0275.1
- Zhang, T., Stackhouse, P. W., Macpherson, B., & Mikovitz, J. C. (2021). A solar azimuth formula that renders circumstantial treatment unnecessary without compromising mathematical rigor: Mathematical setup, application and extension of a formula based on the subsolar point and atan2 function. *Renewable Energy*, 172, 1333-1340. https://doi.org/10.1016/j.renene.2021.03.047
