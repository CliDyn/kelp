# CLAUDE.md — Developer Guide for LLM agents

This file describes the `kelp` package internals so an LLM can continue development without re-reading every source file. It records **non-obvious** facts: conventions, cross-module contracts, gotchas. Plain API details live in the docstrings — read the module when you need them.

## What this project is

A Python Lagrangian particle tracker for unstructured ocean meshes, reimplementing Fortran tracer models. Status:

- **2D surface tracking** — complete; validated against the Fortran reference (forward + backward, < 1 mm) while both used 111 300 m per degree — since the switch to 111 120 the comparison test is skipped (~11.6 m systematic offset after 2 h at 1 m/s, see the Fortran section).
- **3D vertical tracking** — FESOM2 z-levels (direct W input; a 3-D run whose W is not found is refused before any output and in `kelp info`, via `Fesom2Reader.prepare`, and at read time as the last guard), FESOM 1.4 z-levels (u/v/w on the levels) and FESOM-C sigma coordinates (a 3-D run without W or with `w_cart` is likewise refused before any output and in `kelp info`, via `FesomCReader.prepare`).
- **Stochastic diffusion** -- uniform Kh / Euler-Maruyama / Milstein, wired into Euler/RK2/RK4 via three composition modes (split / combined / split_rk), counter-based RNG; **vertical Az** (TODO 2.2b, 3-D only) -- split kick with mandatory Ito drift (Visser 1997) + reflective boundaries, `az_const` everywhere / `var_az` field on FESOM2 z-level and NEMO `cgrid` 3-D (W points, `SideGrid.az_columns`, `readers/_sides.py:az_at_interfaces`, validated before output by `readers.check_az_source`), `COMP_VERTICAL=1`; curvature scan counts partial bottom cells (`AzColumns.partial_bottom = True`) on 3-D side-velocity meshes.
- **Time-aware RK2/RK4** — stages lerp velocity to substep times on non-autonomous flows (one pair of fields per step, so every record the run reaches must lie on the step grid — `_check_step_grid` refuses any other `dt` for RK2/RK4/RK45; a step within `1e-5·dt` of a record ends on it and resets the clock there); opt-in 4-snapshot PCHIP in time (`numerics.temporal_reconstruction`); adaptive **RK45** (Dormand–Prince, 2-D element leastsq).
- **u/v interpolation** — `leastsq` (default), `barycentric` (node layout: HEALPix, FESOM2 `unod`/`vnod`, FESOM 1.4), `edge_leastsq` (FESOM-style).
- **HEALPix** reader (2-D + 3-D, dual or pixel geometry, regional extracts) besides FESOM2, FESOM 1.4, FESOM-C, NEMO, and MITgcm; each variable's vertical axis found on its own (`_vertical_dim`: any known name or `level*`, so w on its own `level_w` axis) and, in 3-D, checked strictly against the FULL interface table (w exactly K entries; u, v and the sampled 3-D scalars K−1, or K with an empty last level at the tracked columns; else refused — u/v/w before any output and in `kelp info` through the check-only `prepare(mesh, ds, *, mode_cfg=None)` hook, which `_prepare_dataset(reader, mesh, ds, mode=None)` calls with the run's mode; scalars in the probes; a later record at its read); the extractor (v1.1) checks before cutting and keeps M interfaces / M−1 layers under `region.max_levels: M` (w renamed to `level_w*` when it shared the dim, the table and the bed carried; `max_levels: 1` = table-less surface extract); 3-D extracts cut by v1.0 (`tool` attribute) run as before with one warning; v, w and the sampled scalars may come from separate stores (`data.ncinput_v` / `ncinput_w`, one store each, and `data.ncinput_scalars`; 2026-11): `data.ncinput` is u's store, each separate store is checked against it (exact time axis, grid, cells) and only the variables the run reads are joined, as bare variables (a vertical dim of another size renamed, e.g. `level_w`), a joined variable without data at a record is refused at that read, `kelp info` names the store of each variable, and a mesh store without v gives a wet mask from finite u alone (`docs/healpix.md` §2).
- **FESOM 1.4** reader (`mesh.type: fesom14`, `readers/fesom14/`) — mesh from an ASCII mesh directory or recovered exactly from the cell polygons of level-wise data; level-wise and raw 3-D-node files; u/v/w on the levels (`native_uv_vertical = "level"`, always linear in depth — a prism-wise approximation of FESOM 1.4's interpolation on tetrahedra); the reader resolves what time each record represents (time bounds, the raw `output_schedule`, or `data.time_stamp` + `time_window`; `data.time_offset`), so no midpoint shift and `data.time_averaging` is refused; a check-only `prepare(mesh, ds)` hook. The raw form is validated against the format description and a real-geometry round trip, not against real raw output.
- **Record-time options for every reader** (`data.time_stamp` / `time_window` / `time_offset`) — where each stamp sits in its averaging window (`start | centre | end | instant`; calendar or fixed-duration windows), for output not stamped at the window end (e.g. stores written from GRIB with the reference time, stamped at the window START, which `time_averaging: mean` places a whole window early). For readers other than fesom14 they take the place of `data.time_averaging` (refused next to them) and resolve the opened dataset's one axis once, at the open (`readers.apply_time_options` inside `_open_run_dataset`, the arithmetic of `fesom14/_timeaxis.resolve_stamps`): each record at its exact window centre, no midpoint shift, `kelp info` and the run print the resolved first/last instants; refused: stamps off the convention, gaps, the offset alone, `on_exhausted: cycle` with snapshots (`instant`) on calendar-month/year windows (every reader, fesom14 included) and `cycle` in discrete mode on windows of unequal length. Means with known unequal windows (the options, or FESOM 1.4's bounds or schedule) cycle with the exact period — the sum of the windows, 365 d not 364.5 for twelve months, seam `period − span` (`readers.exact_cycle`, the `kelp_time_windows` coordinate both resolving paths attach); everything else keeps span + last interval bit for bit, with a warning for irregular records without windows. Output `time_averaging = "resolved_from_options"` plus each set key (`readers._time_metadata`); runs without the keys are bit for bit unchanged. Direct callers of `run_single_realization` / `track_particles` apply `apply_time_options` themselves (once: a second call shifts again).
- **Arakawa C-grid / side-velocity meshes** (`core/side_grid.py`: `SideGrid`, `SideGrid.az_columns`, `ZLevelSides`, `check_side_grid`; `readers/_sides.py`: `compact_sides`, `gather`, `w_from_side_fluxes`, `az_at_interfaces`, `refuse_other_times`; `readers/_declare.py`: `ReaderDeclaration`, `MeshOption`; `numerics/side_velocity.py`: `apply_side_kicks`, `into_column`, `SideColumn`; `side_checks.py`: `refuse_run`, `kick_length_warning`; `docs/writing_a_cgrid_reader.md`), the **NEMO C-grid path** (`mesh.nemo_grid: cgrid`, `readers/nemo/`, `docs/nemo.md`, skill `kelp-nemo`), and the **MITgcm reader** (`mesh.type: mitgcm`, `readers/mitgcm/`, `docs/mitgcm.md`, skill `kelp-mitgcm`, `examples/config_mitgcm.yaml`: single-face lon-lat/curvilinear grids, joined `pkg/mnc` NetCDF and `xmitgcm` NetCDF/Zarr, 2-D and 3-D fixed z-levels with partial bottom cells at rest, W from continuity, regional boxes with optional `maskInC` and global periodic grids auto-detected from `XG`/`YG`/`dxG`, `mesh.rotation`, `time_averaging` default `mean`, tested in `tests/test_mitgcm_reader.py` with synthetic files from `tests/_mitgcm_files.py`) -- structured C-grid models map onto an unstructured quadrilateral mesh with normal velocities on cell sides (`Mesh.sides`, `Mesh.reader_data`, `VelocityField.uv_layout = "side"`, `numerics.uv_interp: side`, capability fact `side` and rows `side_3d_*` / `side_3d`, output attributes `mesh_layout` and `partial_cells`; no model name outside `readers/`). Delandmeter & van Sebille (2019) flux scheme on the model's own staggering (for NEMO: F-point nodes, wet T-cell elements, one dry ring, land = zero velocity, no in-code land handling without physics modules); 2-D and 3-D (z-levels, zps partial cells, fractional level coordinate, W from continuity = model W on ORCA05); regional boxes and global ORCA with E-W seam + T/F-pivot north fold, halo or halo-free, crops with open absorbing edges; cell scalar sampling (`sample_field` dispatches to `sample_side_cells`); **separate scalar files (`data.ncinput_scalars`)** on both NEMO `cgrid` and MITgcm (single file, glob, or list of both; main `ncinput` wins; cell-centre horizontal size and U's exact timestamps enforced; `kelp info` lists `Separate files:`; globs inside lists work for all NEMO paths; NEMO `var_az` reads W-point diffusivity from `grid_T` or a `grid_W` file named in `data.ncinput_scalars`, never reading its W velocity); **3-D mixing on side-velocity meshes** (`docs/nemo.md` Section 4b): uniform isotropic horizontal diffusion (`kh_zonal == kh_meridional`, `nemo_partial_cells: shrunk`; kicks into dry cells or below the end cell's bed are rejected; `kick_length_warning` warns when `3 sqrt(2 Kh |dt|)` exceeds the shortest geometric wet-cell edge) and vertical `A_z` mixing (`az_const` on all C-grid readers, `var_az` on NEMO `cgrid` W points, zero at the cell floor, linear across partial and thick bottom cells, curvature scan over partial cells, surfaced particles kicked horizontally at `z_top` only; MITgcm refuses `var_az`); **physics modules on side-velocity meshes** (`docs/nemo.md` Section 5b): 3-D `buoyancy` (prescribed speeds and settling laws), `dvm`, `biofouling`, `regulated_sinking`, and `bgc_traits` (rows `side_3d_*`, using `module_bed` = cell floor minus `BED_GAP` `1e-3 m`, `module_layer` = cell thickness, `_dz_min_sides` across all wet cells, and `sample_primary` -> `sample_side_cells(..., hold_bed=True)` holding the lowest wet layer at the bed, vertical dim `z` recognised by `primary_depths(..., on_sides=True)`), and 2-D `windage`, `stokes` (including with uniform horizontal diffusion), and `bgc_traits` (coast rule `tracking._end_on_land`, with any module, marks particles starting or ending in a dry cell `OUTSIDE` / `OUT_OF_BOUNDS` at step start and prints pushed/started counts in `_end_lines`); still refused: `windage`/`stokes` in 3-D, `oil`, `iceberg`, `sea_ice`, beaching, unequal `kh_zonal`/`kh_meridional` in 3-D, 3-D diffusion with `nemo_partial_cells: porous`, `em`/`m1` diffusion, `rk45`, `pchip`, and C-grid auxiliary streams; `uv_interp: side` follows automatically from `mesh.nemo_grid: cgrid` (legacy YAML spelling `nemo_cgrid` accepted; in Python `MeshConfig(type="nemo", options={"nemo_grid": "cgrid"})`). Validated on ORCA05, eORCA025 (data-gated, `KELP_TEST_NEMO_DATA`), ORCA2 CMIP5 topology only, and the synthetic 4-tile reader contract (`tests/test_side_reader_contract.py`; modules on side meshes validated synthetically in `tests/test_side_modules.py` and `tests/test_side_drift.py`; 3-D mixing and scalar files in `tests/test_side_mixing_runs.py`, `tests/test_nemo_var_az.py`, `tests/test_scalar_files_cgrid.py`).
- **Offline W reconstruction** (`w_reconstruct.py`) from u, v, ssh, and for HEALPix stores without w (`w_reconstruct_healpix.py` + `utils/reconstruct_w_healpix.py`, 2026-11): top-down continuity on the full NEST pixel grid (finite volumes, linear edge velocities, an optional conservative filter, coastal ring fill, w = 0 at the bed), positive up, written in the DestinE layout for `data.ncinput_w`, resumable per record; the 13-km filter is calibrated for ICON on the DestinE nside-1024 stores (`docs/w_reconstruction.md` §6, with the limits).
- **Per-particle FailureReason diagnostics** — why each particle died.
- **What a run says about its particles** (`seedcheck.py`, `docs/running.md`) — negative release depths refused in 3-D, one line on the seeds against the mesh, one warning for unknown configuration keys (`x-` keys are the user's), the particles by status and reason at the end of every run and leg.
- **Beaching model** (TODO 2.2) — 4 combinable criteria (depth/coastal_element/on_failure/stochastic), tidal resuspension (never/auto/stochastic/auto_or_stochastic), Fortran fix_* freeze via the alive-mask.
- **Delayed release, release dates and maximum age** (TODO 2.5) — every particle preallocated, frozen as `NOT_RELEASED` until its release step (the seed file's 4th column, `time.n_pulses` × `pulse_interval`, or `time.release_dates`: one pulse per calendar date, each a whole number of steps from the record-clock origin `T_g0`, refused otherwise); `time.max_age_days` (a whole number `N` of steps) retires a particle released at step `r` at the start of step `r + N`, before the integrator, as `EXPIRED = 5` (irreversible; BEACHED too unless `resuspension: never`), its final position written once, then NaN; the status code, the flag attribute and every statistics end state `expired` exist only with the key; restarts store `max_age_steps` (no new per-particle array); a pulsed release with any shard header or `data.particle_offset` (0 included) is refused.
- **Field sampling along trajectories** (TODO 2.4) — T/S/any node-based scalar sampled at record points, written to trajectory output; standalone `sample_field` API.
- **In-run statistics** (`statistics:` section, package `statistics/`, `docs/statistics.md`, 2026-12) — `counts` / `failures` / `crossings` (section lines; `net` = direction 0 minus direction 1, 58 B per particle and line; `log_properties`) / `horizon_crossings` (with `log` and `log_properties`) / `snapshots` (each particle counted once at each age of `ages_days`, whole steps of `dt`: `count` / `outside` / `ended` / `no_cohort`, row sum is the denominator — late releases are censored; at-age connectivity = `by: [cohort, label]`; `group` also on `outside` and `ended`) / `sums` (fixed-point integer sums and products of `u`, `v`, `w`, `z`, `age`, `u_eddy`, `v_eddy` and `statistics.variables`; matched validity `n` / `invalid` / `beyond` / `outside`; `statistics.quantities` + `beyond_max: refuse | count`; `statistics.references` int32 mean velocity; decoded float64 `mean_*`, `moment_*`, `cov_*` and weighted `wmean_*`, `wmoment_*`, `wcov_*`; `delta_<name>` quantities sum the change of a variable, a derived scalar or depth over each step a particle starts and ends alive, exact from the rounded ends, never mixed with plain quantities or a reference, rounding term q²/6) / `field_events` (level sets of a static lon-lat `statistics.fields` entry formed in exact decimal arithmetic, in-run `(offset, days)` holds with `hold: side | offset`, `candidate: first | any`, `label_per_entry: true`, pending buffer + restart + window look-back + resumable `pending_capacity` stop, named streams `holds`, `values`, `status` with `splitmix64` hash subsampling; `hold: home` counts only the events that change the side a particle calls home (first finite side, never reset; the others in `returned`); `log_instants: true` adds to every hold row the level crossing that began the interval, the state at the decision and `max_offset`, also in the pending table and the restart, crossing step rebased in jobs merges; `change_sums` sums per counted event the change of each `log_properties` name (and depth in 3-D) between the crossing and the decision, fixed point from the two rounded ends, bound `statistics.quantities.change_<p>`) / `field_excursions` (`excursions.py`: every interval on one side of a level of a static lon-lat field in a histogram of duration (`duration_edges_days`) and largest passed `offsets`, by begin and end kind (crossing, gap, stranding, exit, expiry), optional `release_side` and `label`; intervals open at the store's end are not counted, their number is printed) / `statistics.derived` (`eos.py`: `sigma2_teos10` for `data.ts_convention: eos80` (default; potential temperature and practical salinity, Reference Salinity in place of Absolute Salinity) and `sigma2_teos10_ct_sa` for `data.ts_convention: teos10` (Conservative Temperature and Absolute Salinity directly), TEOS-10 sigma2 at 2000 dbar, temperature in K or °C — including `"C"` — by `units`, else refused; `teos10` enters the compatibility and run records inside each `derived` entry only when `derived` is configured, and `kelp info` and the run summary print the convention; a derived name is usable wherever a `statistics.variables` name is) / `regions` (entries, first entries with optional `first_entry_ages_days`, exits, stays binned at exit, `(particle, layer)` open-stay state/table + derived `open_stays`, optional `(particle, region)` per-particle table 50 B/P/R, optional unnamed row stream 63 B + 8 B/prop, `source_labels`, `window_rule = "event"`) / `age_moments` (once-per-age fixed-point sums up to 4,096 ages for `displacement` with int16 antimeridian `turns`, `across`/`along` lon-lat fields with release `k0` and `by: field_index`, `velocity` with int32 release velocity sentinels and optional `reference`, and `davis`, `step_bound = 1`) / `groups` (`statistics.groups: {file, var}`, `by: group` on every dense item, two-pass workflow verified by `trajectory_key` and format-2 `release_fingerprint`, never checkpointed) / `budget` (every particle at every sampled step end by post-hook status `not_released`/`alive`/`beached`/`outside` and the module statuses a run declares, `by: [window, ...]` with `window` required; row sum = `P` × sampled step ends) / `along_path` (table-only, one row per particle: `path_m`, `path_vertical_m`, `min_/max_<q>` with `min_n_/max_n_<q>`, `exposure_s` `(particle, region, decay)` with `exp(-γ·age)·dt`, `first_contact_n`/`last_contact_n`/`contact_entries`/`steps_in_layer`; per-particle compiled kernels with pinned scalar expressions, so float64 columns are bit-identical across threads, shards and legs on one platform; −1 = none, entry rule `last_contact_n < 0 or != n − 1`) / `snapshots` `per_particle: true` (positions table `(particle, snapshot_age)` 25 B/P/age, release columns `release_lon/lat/z/n` in `_set` formed every leg, never checkpointed; `statistics.seed_grid` lattice → `analysis.ftle`) / the end record (`statistics.end_record: true`: `end_n`, `end_status` 0/1/2, 3 expired with `time.max_age_days`, and the module statuses a run declares (`settled`, `retired`), `end_reason`, `end_lon/lat/z`, `resuspensions` in `_set`, 38 B/P, cleared on resuspension; `end_status` → `write_groups` for a fate split) / hash classes (`statistics.classes: {count 2–64, seed}`, `by: class` on every dense item but `pair_separation`, uint8 recomputed every start, never checkpointed; `analysis.class_spread` sum SE and delete-one-class jackknife) / particle pairs (`statistics.pairs: {max_cluster 2–8}`, cluster ids in the sixth seed column, clusters per pulse, pair list recomputed every start and never checkpointed, digest in the compat record; shards only from `split_seeds.py --keep-pairs` (manifest key `keep_pairs`); `pair_separation`: great-circle separation on the 111 120 m/° sphere, active while both members ALIVE, permanent closure with cause outside > expired > beached, `hist` / fixed-point moments (`separation` quantity) at `ages_days`, first crossings of `scales_km` (`reached`, `completed`, `sum_tau`, `hist_tau`, rows with `log`), pair table sorted by `(a, b)`, `by` cohort/group only; `analysis.relative_dispersion`, `fsle`, `exit_times`) / derived band labels (`statistics.labels.<name>.derived`, evaluated per particle from a signed field) / `face_transports` (signed int64 crossings of the faces of a lon-lat grid: `east` `(…, [vertical,] lat, lon_edge)`, `north` `(…, [vertical,] lat_edge, lon)`, `down` `(…, depth_edge, lat, lon)`, unsigned `outside` on `face`; +1 toward larger lon/lat/depth in physical time, also backward; the face walk (`face_walk.py`) moves one cell per crossed line from the edge counts of the two ends, the transverse index always the walk's, so inflow − outflow = step ends − step starts per cell exactly; `M = nlon` full turn / `nlon + 1` regional (one pseudo-column); vertical axis `{depth_bins}` (walk bin with `down`, else at the crossing) or `{variable, edges}`; no per-particle state, 48 B/P scratch; HEALPix grids and periodic windows refused; helpers `face_divergence`, `barotropic_streamfunction` (u = −∂ψ/∂y, ψ = 0 at the first corner, `residual` = horizontal divergence south-west of each corner), `overturning_streamfunction` (zero at the first configured edge), exact int64, never divided by time) / `first_of_set` on `crossings` (first kept crossing per particle: `first_hit_line/g/frac/direction`, −1/−1/NaN/−1 for none, 21 B/P checkpointed; dense `first_hit` + `first_hit_outside` and weight twins; `first_hit_g` rebased where ≥ 0 in jobs merges) / `kelp.statistics.sample_velocity` / `FlowSampler` (the velocity a configured run reads at points and release offsets, through the run's own reader, clock and refusals, bit for bit the run's step-start velocity; `bed_depth`; lazy, never imported by a run or `kelp info`) / `utils/seed_by_transport.py` + `statistics/seeding.py` (seeds along a section with weight `|T|` of their sub-cell, `N × N` split so `|T|/N² ≤ max_transport`, cells clipped to the bed, `n_pulses: 1`) accumulated at EVERY step from pre-step and post-hook states (`stats.update(prev, state, g, fields=...)` after the beaching hook and time advance; endpoint sampler evaluates forcing quantities per particle linearly in time, never mutating snapshots or state) into a Zarr statistics store of generations (`<trajectory stem>_stats.zarr`, format 1 or 2; format-1 configs stay byte-identical); particle weights (static `statistics.weights: {quantum, units}` from the fifth seed column `q_p = rint(w / quantum)`, or dynamic `{property, quantum, max, units}` refreshed in place per step from a `float64` record-scope `restart=True` module property via `statistics/weights_kernel.py:quantise_dynamic` with `DynamicWeights`, configuration-fixed headroom `max(1, rint(max/quantum))`, start/in-run bound checks, interval-item refusal on `regions`/`field_events`/`field_excursions`, static-only compatibility records, and `compare_statistics` comparing `property` while ignoring `max`; int64 twins and `wsum_*`); strict parser; standalone restart beside the store (`load_restart(...)["statistics"]`); bounded-memory merges `legs` → `shards` → `jobs` (`utils/concat_statistics.py --chunk-rows`); `open_statistics` (`rows(item, stream=)`, `table(item)` with `last_covered_step` along `table_row_dim`) and post-run `kelp.statistics.analysis` (`field_intervals`, `dt_crossings`, `excursions`, `survival`, `first_stay_survival`, `stays`, `transit_times`, `connectivity`, `dispersion`, `diffusivity`, `davis_diffusivity`, `velocity_autocovariance`, `eke`, `write_groups`, `positions_at_age`, `ftle`, `ftle_from_positions`, `class_spread`, `bin_table`, `relative_dispersion`, `fsle`, `exit_times`, `face_divergence`, `barotropic_streamfunction`, `overturning_streamfunction`, `compare_statistics`); `statistics.trajectories` all / none / every_nth / `{sample: p, seed: s}` (hash sample, no stripes on gridded seeds); jobs merges rebase integer step columns of tables where ≥ 0, float64 per-particle columns concatenate; memory estimate (incl. sampler scratch, item scratch and resident snapshots of `statistics.variables`) against `max_memory_gb` before any output; without the section nothing runs (dormant baseline).
- **Resumable runs** (`resume.py`, `kelp run --resume --max-wall <N>m --stop-every N`; `numerics.resume` / `max_wall_minutes` / `stop_every`, single realization) — resume mode writes one standalone restart (`<store>_restart.nc` with statistics, else `<trajectory>_restart.nc`), appends to the same trajectory store (extra records past the checkpoint truncated: Zarr in place, NetCDF by one copy) and continues the same statistics store from the checkpoint's base generation; `WallBudget` stops at a step boundary when `elapsed + margin > budget` (`margin = max(last 20 steps) + 1.5·C + R + 10 s`), `--stop-every N` at the first global step `g > start` with `g % N == 0` (shards stay aligned), `SIGTERM` at the next step boundary: complete checkpoint, exit 75; a completed run exits 0 without work on `--resume`; the canonical run record `kelp_run_record` (restart + trajectory store) refuses a changed run, the operational keys are free; no lock file (one job per shard); bit for bit the uncut run (`docs/running.md` "Resumable runs"). Background read-ahead `numerics.prefetch_background` (0/1/2, bit-identical). Trajectory records in float32 with `numerics.output_float32` (`lon`, `lat`, `z`, velocities, sampled fields, written module properties; `time`, release, restart and statistics stay float64; attribute `output_float32 = 1`; recorded as `trajectory_dtype` in the run record, so a resumed job cannot flip it; concat refuses mixed precisions).
- **Rotated-frame tracking** (FESOM2 + HEALPix + FESOM 1.4 + NEMO C-grid + MITgcm, opt-in `mesh.rotation`) — Euler-rotated sphere (default `None` byte-identical; `"fesom2"` = (50,15,−90)); transpolar-capable, geographic output, frame-validated restart.
- **FESOM-style elemental interpolation + element tracking** (reviewer items, 2026-07) — `uv_interp: edge_leastsq` (LSQ over the containing element + its edge neighbors; boundary ghosts per `edge_leastsq_bc: freeslip|noslip`); `elem_search: walk` (containing element searched ONCE at release, then tracked across edges; verdict-identical to the per-step scan, unfused paths, ~3.6× faster containment); quad vertex weights = guard-free product-form Wachspress (convex quads are a mesh contract).
- Streaming trajectory output (NetCDF **and Zarr**, both readable mid-run — Zarr is lock-free, NetCDF via `numerics.output_flush_every`; **output format 2**: CF trajectory layout with a calendar `time`, release positions/times, velocities NaN outside ALIVE steps — `vel_u`/`vel_v` also kept while SURFACED — sampled forcing fields, and written float module properties such as buoyancy's `w_sink` wherever the record's position is finite) with restart checkpoints, temporal velocity interpolation, installable package (`pip install -e .`), `kelp` CLI (`run` / `info`).
- **Physics modules, vertical column step, and sea-ice drift** (`api/`, `engine/`, `backends/numba/`, `modules/`) — runs configured with physics modules get data-aware preflight (`engine/preflight.py`), the `init_particles` passes (including `status.initial` for modules declaring `initial_pairs`), Stage 2 `update_state`, Stage 3 `velocity_add` and `velocity_lock` (`LockStep` / `LockDriver` returning `(alpha, kh_scale)` per particle, integrated through `backends/numba/rk_driver.py:generic_step` with post-kick `kh_scale` restore in `integrators.py`), (in 3-D when active with work) the sub-stepped vertical column step (`engine/column.py`: `A_z` kick hand-over, `vertical_velocity` terms — with optional end-of-step geographic `lon_geo`/`lat_geo` via `KernelSpec(..., needs_geo_pos=True)` and sub-step solar time `n_j2000` via `engine/solar_time.py`, rendered conditionally so drivers reading neither stay byte-identical — and strict surface/bed boundary outcomes), (in 2-D or 3-D when a module has a `post_step` kernel) the `post_step` hook (`PostStep` after the periodic fold and beaching hook, before `resolve_state`, supporting property inputs of five dtypes and property writes under `KernelSpec.write_when` masks), and `post_resolve` (`ResolveStep` / `ResolveDriver` after `resolve_state`, seeing the resolved status and pre-activation baseline inputs), executed by generated Numba drivers written beside the run (never into the home folder) and fingerprinted from the in-memory code Numba compiles; record-scope module properties with `to_write=True` (the default; `WET_STREAK` sets `False`; integer dtypes written in their own dtype with the record fill, clashes with `mode.sample_vars` refused at resolution) are declared up front (`TrajectoryWriter.declare_properties`) and written at every record wherever the position is finite (`float32` under `numerics.output_float32`; `kelp info` lists them on an `output:` line), and trajectory-scope properties (`scope="trajectory"`, any dtype in `PROPERTY_DTYPES`, optional CF `flags` on integer dtypes) are written once per trajectory as 1-D `(trajectory,)` summaries in their own dtype (`TrajectoryWriter.declare_summaries` / `write_summaries`, restored on resume reopen, rewritten at checkpoints and loop finish, merged by `utils/concat_trajectories.py`, listed on a `per trajectory:` line in `kelp info`). Built-in modules: **buoyancy** (`modules.buoyancy`, `modules/buoyancy.py`, id `32`, `version = "1"`, `docs/buoyancy.md`), either assigning a per-particle settling or rise velocity `w_sink` (m/s, positive down, written to trajectory output) once at release (`constant`, `seed_column`, `uniform`, `normal`, `lognormal`) with surface (`clamp_alive` / `to_surfaced`) and bed (`clamp_alive` / `to_settled` / `to_retired`) outcomes plus optional surface-slick re-entrainment (`reentrain: {tau, depth: [d1, d2]}`, needs `to_surfaced`, forward only, positive ownership `SURFACED` + `SURFACE_HIT` at step start, `p = 1 - exp(-|dt|/tau)`, depth uniform in `[d1, d2]` clipped to the end-of-step column) on 3-D z-level and FESOM-C sigma meshes (backward runs allowed with `clamp_alive` at both boundaries and no `reentrain`), or — when `law` is set (mutually exclusive with `w_sink` and `reentrain`, 3-D z-level only, capability name `buoyancy/v3`, `reads_ts_convention() = True`, runs without `law` byte-identical) — computing `w_sink` once per step for `ALIVE` particles via `update_state` from nine published drag laws and in-situ seawater density and viscosity (`kelp.api.seawater`, sharing the TEOS-10 75-term polynomials with `statistics/eos.py` bit for bit, `p [dbar] = z [m]`, `data.ts_convention`, kelvin/Celsius `units` check, `temp_var`/`salt_var` with trajectory counters `buoyancy_invalid_ts_steps` and `buoyancy_layer_cross_steps` plus `leg_summary`, or `fixed_water`, and `particle.<p>` as `constant` or `seed_column` `>= 7`), validated by `tests/test_buoyancy_module.py`, `tests/test_buoyancy_runs.py`, `tests/test_buoyancy_reentrain.py`, `tests/test_buoyancy_validation.py`, `tests/test_buoyancy_v3.py`, `tests/test_seawater.py`, `tests/test_seawater_laws.py`, and `tests/test_ts_convention_record.py`; **dvm** (`modules.dvm`, `modules/dvm.py`, id `33`), diel vertical migration moving active particles towards a target depth band with capped band velocity (`GAMMA = 1 - 2^-51` preventing boundary round-off crossings) via `solar_switch` (day/night bands, `h_c`, classical or reverse), `isolume` (light from the clear-sky `light.source: solar`, a shortwave flux field `swr` (`I0 = f_par·swr`) or a surface PAR field `par0`, from `data.aux_streams`, sampled at the step start and held over the sub-steps; attenuation `constant` or `chl`, `k = k_w + a_chl·max(Chl, 0)`, `k_w` where Chl is missing), or `fixed_band` on 3-D z-level and FESOM-C sigma meshes (forward only; solar rules require a time axis with a calendar epoch in `engine/solar_time.py:CALENDAR_MAPPINGS`; sums with `buoyancy` in each sub-step; sets `N_sub` via `"set"` guards over the whole wet column; stateless; the only per-particle output is the optional diagnostic `dvm_phase` of `solar_switch`, `write_phase: true`, uint8, not in restarts), tested in `tests/test_solar_time.py`, `tests/test_column_solar_inputs.py`, `tests/test_dvm_module.py`, `tests/test_dvm_runs.py`, `tests/test_dvm_invariance.py`, `tests/test_dvm_validation.py`, and `tests/test_dvm_field_light.py`; and **sea_ice** (`modules.sea_ice`, `modules/sea_ice.py`, id `34`, version `"3"`, `docs/sea_ice.md`), supporting both `mode: pure` (2-D pure sea-ice drift on FESOM2 node meshes and HEALPix dual-mesh stores with horizontal diffusion off, `masked_uv` primary-field requirement, `RETIRED`/`ICE_ABSENT`, optional `BEACHED`/`LANDFAST`, optional `year_class`, and optional `diagnostics: true` with `thickness_var`/`volume_var` via `post_resolve`) and `mode: two_state` (2-D or 3-D z-level ocean+ice switching between `ALIVE` and `SURFACED`/`FROZEN_IN` = 11 via `velocity_lock` on a `data.aux_streams` FESOM2/HEALPix ice stream with `kh_scale = 0`, 3-D vertical motion zeroed, coastal beaching criteria skipped via `beaching.coastal_set`, `windage`/`stokes` allowed and discarded while locked, optional `landfast: true` appending `beached_to_surfaced` to `statistics.failures`, optional `counts: true` + leg summary, optional `diagnostics: true` + `thickness_source: thickness | volume`, and `backward: symmetric`), with preflight data decisions per realization (`engine/primary_ice.py`: units decided from values with per-file provenance, FESOM2 vector-frame rule `readers.check_fesom_frame`, cadence on unshifted source stamps <= 1 d, CF bounds check, cumulative discrete clock, step-length speed warning, `kelp info` block, and `ice_*`/`sea_ice_*` global attributes), 1-D trajectory summaries, and declared reason codes 5–11, tested in `tests/test_fesom_frame_rule.py`, `tests/test_sea_ice_contract.py`, `tests/test_trajectory_summaries.py`, `tests/test_module_post_contract.py`, `tests/test_post_step_2d_runs.py`, `tests/test_sea_ice_kernels.py`, `tests/test_sea_ice_clock.py`, `tests/test_sea_ice_reading.py`, `tests/test_sea_ice_units.py`, `tests/test_sea_ice_loop.py`, `tests/test_sea_ice_reasons.py`, `tests/test_sea_ice_module.py`, `tests/test_sea_ice_v2_runs.py`, `tests/test_sea_ice_info.py`, `tests/test_sea_ice_runs.py`, `tests/test_module_lock_contract.py`, `tests/test_velocity_lock.py`, `tests/test_post_resolve.py`, `tests/test_status_initial.py`, `tests/test_ice_stream_eval.py`, `tests/test_two_state_core_rules.py`, `tests/test_sea_ice_two_state_kernels.py`, `tests/test_sea_ice_two_state_module.py`, and `tests/test_sea_ice_consumers.py`.
- **Auxiliary forcing streams, Stage 2 `update_state`, `velocity_add` and the generic RK driver, field-driven DVM, and surface-drift modules (`windage`, `stokes`)** (`data.aux_streams`, `docs/aux_streams.md`, `docs/surface_drift.md`, `examples/config_dvm_field_light.yaml`, `examples/config_surface_drift.yaml`) — strict `data.aux_streams` (`cf_latlon` stream-only CF rectilinear lat-lon reader, `fesom2` node streams, `healpix` dual-mesh streams at the run's nside/ordering; per-variable `cftime` combine in `readers/streams.py`, explicit stream clocks, CF calendar classes, closed-span coverage, mean regularity and unshifted source-stamp cadence checks in `engine/streams.py` naming `modules.<m>` and `modules.<m>.max_forcing_interval_h` on cadence refusals, strict no-conversion 6-class units in `engine/units.py`, tracking-frame vector rotation in `numerics/stream_sampling.py`, per-stream `_StreamCache` sharing the single background read-ahead thread, `kelp info` stream block, `aux_stream_*` global attributes with basename paths, never in `shared_fields_dir`, `on_exhausted: cycle` and unused streams refused); Stage 2 (`passive_step` sampling at `t_start` held over the step + `UpdateStep` / `UpdateDriver` on `KernelSpec.statuses`, `PropertySpec(..., restart=False)` diagnostic record properties, record-scope integer output with CF fills and flags, `backward_frozen_modules` for `FREEZE_STATE`); Stage 3 `velocity_add` (`engine/velocity_terms.py`, `AddDriver`) integrated by the generic RK driver (`backends/numba/rk_driver.py:generic_step`, dispatched via `numerics/integrators.py:_fused_choice`: 10 fused twin families in blocks of `16384`, unfused families whole-array via `stage_hook`, `select(S == 0, U, U + S)` bit-identical with zero terms, `velocity_add_modules` attribute, scope/pair/horizontal-velocity-statistics refusals); `kelp.api.RunShape` and optional `Module.for_run(shape)` (per-run specialisation in `engine/registry.py:_apply_for_run`, exact class and unchanged canonical JSON, `RunFacts.sigma_mean`); `modules.dvm` with `light.source: swr | par0`, `attenuation.kind: chl`, and `write_phase: true` (`dvm_phase`, `uint8`, `restart=False`); built-in **`windage`** (`modules/windage.py`, id `35`: 10-m wind drag, constant or `seed_column` factor, linear taper or `surface_only` in 3-D, `relative_wind`, `stokes_attribution`, `max_forcing_interval_h`) and **`stokes`** (`modules/stokes.py`, id `36`: wave-stream Phillips/exponential/monochromatic depth profiles in 3-D, height-free `ust0`/`vst0` in 2-D, `on_missing: zero` counting `stokes_missing_steps` via `update_state`, or explicit 2-D `source: wind_fraction`, `stokes_velocity_caveat`; both `BackwardPolicy.ALLOW`, tested in `tests/test_run_shape.py`, `tests/test_windage.py`, `tests/test_stokes.py`, `tests/test_surface_drift_runs.py`, `tests/test_surface_drift_plumbing.py`); and **`bgc_traits`** (`modules/bgc_traits.py`, id `38`, version `"1"`, `docs/bgc_traits.md`, `examples/config_bgc_traits.yaml`): super-individual weight `bgc_n` (`PropertySpec(..., initial_from="seed_weight")` via `core/release.py:read_seed_weights_optional` and `PreflightContext.seed_weights()`) decaying exponentially on `ALIVE` particles (`N <- N * exp(-m * dt)`) with `constant`, `drawn` (log-normal `bgc_m0`), or `field` (`rate_var`/`rate_stream`, `rate_units: s-1 | d-1`) mortality, optional Q10 temperature scaling (primary `temp_var` or aux `temp_stream`, 11 kelvin/Celsius `units` spellings via per-module `PreflightContext.field_units`), once-per-step primary passive scalar sampling (`FieldRequirement.source_var`, `engine/registry.py:PrimaryField`, `readers/__init__.py:_open_mode(extra=)` / `passive_vars=`, `numerics/stream_sampling.py:sample_primary`, `engine/preflight.py:primary_units`), `bgc_invalid_rate_steps` (`int32` trajectory summary), optional `retire_below` (`post_step` on `status0 == ALIVE` -> `RETIRED`/`MORTALITY`), and `BackwardPolicy.FREEZE_STATE` (refused backward with `retire_below`), tested in `tests/test_property_initial_from.py`, `tests/test_primary_passive.py`, `tests/test_statistics_dynamic_weights.py`, and `tests/test_bgc_traits.py`; and **`oil`** (`modules/oil.py`, `modules/oil_record.py`, id `37`, version `"1"`, `PATH_KEYS = ("record",)`, `docs/oil.md`, `examples/config_oil_3d.yaml`): surface oil slicks (`SURFACED` / `SURFACE_HIT` at `z = 0`, non-zero release depth refused) with Fingas or MEDSLIK evaporation, exact integer-quanta mass budgets (`oil_mass`, `oil_mass_evap`, `int64` `oil_q0` via `ops.rint` and guarded `int64` cast, pairing with dynamic `statistics.weights: {property: oil_mass, quantum, max, units: kg}` checked via `PreflightContext.statistics_weights()`), slick wind drag (`velocity_add`), optional per-stage sea-ice drift ramp (`vel_lock_kind="field"`, `FieldLock`, `stage_field_lock`, `FieldLockDriver`), 3-D breaking-wave entrainment (`waves` or Carter `jonswap_from_wind`, `(1 - A)` ice damping, Delvigne–Sweeney depth band, log-normal `oil_d`, Tkalich or Johansen rise), nine `int32` trajectory counters, optional `adios_db`-schema JSON oil records (not bundled; temperature/weathering density and viscosity, Mooney viscosity, Mackay emulsification, pour-point counter), `refuses_resuspension()`, `backward_refusal()` (`vertical: true` refused backward, `vertical: false` `FREEZE_STATE`), and `RunShape.uv_vertical`, tested in `tests/test_ops_rint_int64.py`, `tests/test_velocity_lock_field.py`, `tests/test_core_widenings.py`, `tests/test_oil_config.py`, `tests/test_oil_kernels.py`, `tests/test_oil_mass.py`, `tests/test_oil_entrainment.py`, `tests/test_oil_drag_lock.py`, `tests/test_oil_records.py`, `tests/test_oil_v2.py`, and `tests/test_oil_runs.py`. Runs without streams or the new hooks stay byte-identical (with a one-time driver fingerprint change from `ops.rint` in `fingerprint_roots()`).
- **Biofouling (`modules.biofouling`)** (`modules/biofouling.py`, id `39`, `version = "2"`, `docs/biofouling.md`, `examples/config_biofouling.yaml`) — algal biofouling of spherical microplastics in 3-D z-level forward runs (Kooi et al. 2017; Lobelle et al. 2021; Fischer et al. 2022), advancing `bf_a`, `bf_r_tot`, `bf_rho_tot`, and `bf_w` (`m s-1`, positive down) once per step via exponential sub-steps (`const_int.n_ode` in `ops.fori_loop`, `phi1`, held rule at `z <= z_top` for rising spheres, only loss of biofilm in a step that starts on the bed (`on_bed`), `kelp.api.seawater` with `dietrich1982`/`stokes`/`cheng2009`, `reads_ts_convention() = True`), reading 3-D primary `temp_var`/`salt_var` and 3-D algae/NPP/optional `npp_denom` from primary output or `bgc_stream` (enforced via `PreflightContext.field_has_depth`, strict units, 5-day default cadence via `engine/primary_cadence.py` or stream cadence, list-role unit agreement), warning on outer steps above `120` / `600` / `3600` s by `r_pl`, writing 1-D `int32` trajectory counters `bf_invalid_ts_steps`, `bf_invalid_bgc_steps`, `bf_layer_cross_steps` + `leg_summary`, exclusive vertical writer (`PAIR_RULES`: refused with `oil`, `buoyancy`, `dvm`, `regulated_sinking`), `surface_outcome: clamp_alive` only, backward refused.
- **Regulated sinking (`modules.regulated_sinking`)** (`modules/regulated_sinking.py`, id `40`, `version = "1"`, `docs/regulated_sinking.md`) — nutrient-regulated sinking of phytoplankton cells in 3-D z-level forward runs (Richardson and Cullen 1995), advancing `rs_s` in `[0, 1]` and `rs_w` (`m s-1`, positive down) once per step via exact `relax` or `logistic` laws from 3-D DIN (`din_var` or `bgc_stream`, `field_has_depth`, 5-day default cadence), writing 1-D `int32` trajectory counters `rs_invalid_din_steps` and `rs_layer_cross_steps` + `leg_summary`, emitting layer-crossing guards from `max(|w_min|, |w_max|)`, exclusive vertical writer (refused with `oil`, `buoyancy`, `dvm`, `biofouling`), `surface_outcome: clamp_alive` only, backward refused.
- **Icebergs (`modules.iceberg`)** (`modules/iceberg.py`, id `41`, `version = "1"`, `docs/iceberg.md` (index; `docs/iceberg_{inputs,physics,output,meltwater}.md`), `examples/config_iceberg.yaml`, `examples/config_iceberg_meltwater.yaml`) — every particle is one iceberg or `berg_scale` equal ones; 2-D or 3-D z-levels, forward only, `fesom2` or `healpix` `dual`, no diffusion, no other module, seeds at `z = 0`. Drift: the current averaged over the draft (`numerics/column_mean.py`; `FieldRequirement` evaluators `column_anomaly` / `column_mean` / `column_at` / `column_top` with `depth_from`, `offset_const`, `cadence_key`), the wind drift of Wagner et al. (2017a), and the ice velocity in dense, strong ice (`lock_thick`, `lock_thick_ok`; the ice volume is per area; `lock_max_length_m`, default none: a berg whose present `berg_length` is greater takes no share of it, in the drift and in the counters alike). Melt at the base (with the water that passes the keel, `slip_ref`; `basal_law: weeks_campbell1973` or `three_equation`, Jenkins et al. 2010, which reads the salinity at the keel and refuses `basal_gate`; `slip_background` in quadrature, for the base alone; `heat_transfer`, `salt_transfer`, `ice_temperature` for the three equations only; a key of the other law is refused and `None` in the canonical configuration; `basal_factor` / `side_factor` / `erosion_factor` multiply the three rates, 0 = off) and the sides and erosion by waves, in whole quanta (`berg_mass`, `berg_melt_basal` / `_side` / `_erosion`; `berg_dmelt` = the melt of one step, `PropertySpec.reset`), capsize (Wagner et al., 2017b), grounding (`SETTLED` / `GROUNDED` at `z = 0`, against `depth_nn + eta_nn`, written as `berg_water_depth`; on a HEALPix store without a depth variable the bed is stepped), and optional breakup in `post_resolve` (`breakup: none | england2020 | huth2022`, booking `berg_calved` in exact quanta; `england2020` Poisson draw with `rng_streams = {"breakup": 1}`, seed in `modules_seeds`, `breakup_rate_per_day`, `breakup_youngs_modulus` default `1e8`, `lam <= 8`, step-end `conc <= 0.5`; `huth2022` deterministic underwater foot area with `breakup_youngs_modulus` default `1e7`, `breakup_yield_stress` default `2.5e5`, `decay: true`, restart-only `berg_foot`/`berg_foot_erosion`/`berg_foot_side`; 23 / 24 / 27 properties, 144 / 152 / 176 bytes per particle). Companion tool `utils/iceberg_seeds.py` (`fragments`, `meltwater`) turns iceberg stores into seed files for fragment and passive 3-D meltwater runs. A drifting berg is `SURFACED` with the reason `ICEBERG` (12), which also turns on the slide along coasts and ice shelves, or the hold where nothing is left of the motion (`engine/coast.py`, `berg_n_slid`, `berg_n_held`) and keeps beaching away. Regional meshes need `boundaries_as_coast: true` (`mesh_cut`, `mesh_share()`); 3-D runs need `numerics.sample_interp: barycentric` or `nearest`. Tests: `tests/test_iceberg_*.py`, `tests/test_column_*.py`, `tests/test_coast_hold.py`, `tests/test_grounded_status.py`, `tests/test_step_inputs.py`, `tests/test_property_reset.py`.
- Performance: measured rows live in `benchmarks/` and `docs/performance.md` (the old "15–19× faster than Fortran" figure has no measurement in this repository).

## Running an experiment (start here for a new run)

To turn a described experiment into a runnable setup, do NOT re-derive
capabilities from the source — the mechanics are already written down:

- **Skill `kelp-run`** (`.claude/skills/kelp-run/SKILL.md`) — the entry
  point: a described task (release location, forward/backward, surface/3D,
  diffusion, beaching, T/S sampling, time window) → **seeds + config + run
  command**. **Skill `kelp-config`** — the YAML-writing mechanics.
  **Skill `kelp-experiment`** — the campaign layer for a **big / long /
  big-mesh** experiment (millions of particles, runs that outlive one allocation,
  region cropping): the order-of-operations (isolate clone → crop+validate →
  wait-for-extraction → probe → load-probe → resumable dependency chain) and the
  setup pitfalls to avoid. The other skills: **`kelp-nemo`** (NEMO input adaptation: variable names per version, mesh_mask vs domain_cfg, halo/fold/crop pitfalls), **`kelp-mitgcm`** (MITgcm input adaptation: joined mnc vs xmitgcm files, split grid merging, time stamps, partial cells), **`kelp-analysis`** (reading
  trajectory output at the writer's chunking and the statistics store of a run with
  a `statistics:` section; cohort statistics, denominators, censoring, timing numbers), **`kelp-visualize`** (figures, montages,
  videos; the figure contract), **`kelp-diagnose`** (a run slower than
  documented, silent, or scaling oddly — the diagnosis path BEFORE any code or
  config change), and **`kelp-bench`** (the portable benchmark row per
  machine).
- **`docs/dev/README.md`** — the per-module notes, when a run needs a fine detail
  of a module (a default, a fail-fast, a known trap); see "Module notes" below.
- **`docs/configuration.md`** — authoritative option-by-option reference
  (defaults, validation, file-discovery rules, pitfalls). **`docs/architecture.md`**
  — the config→reader→mesh→loop→writer pipeline.
- **Ready templates** — `examples/config_*.yaml` (genericized real runs):
  `config_global_2d_10yr.yaml` (2D, multi-year, node velocities, pulsed release,
  rotated frame), `config_global_2d_1yr.yaml` (simpler), `config_weddell_3d.yaml`
  (3D, W + T/S sampling), `config_nemo.yaml` / `config_nemo_cgrid_3d.yaml` (NEMO exact C-grid, 2-D / 3-D),
  `config_mitgcm.yaml` (MITgcm exact C-grid, 3-D), `config_healpix_2d.yaml` / `config_healpix_3d.yaml` (HEALPix stores),
  `config_fesom14_levelwise.yaml` (3-D on FESOM 1.4 level-wise output, the mesh
  from the files' cell polygons), `config_sea_ice_fesom2.yaml` /
  `config_sea_ice_healpix.yaml` (pure sea-ice drift on FESOM2 native node output
  and HEALPix dual stores), `config_sea_ice_two_state.yaml` (2-D two-state
  sea-ice + ocean drift with uniform diffusion and a FESOM2 `data.aux_streams`
  ice stream), `config_dvm_field_light.yaml` (3-D DVM isolume
  driven by `cf_latlon` shortwave radiation and `fesom2` monthly chlorophyll
  auxiliary streams), `config_surface_drift.yaml` (3-D `windage` + `stokes`
  driven by hourly `cf_latlon` wind and wave auxiliary streams),
  `config_bgc_traits.yaml` (3-D `bgc_traits` larval mortality scaled by primary
  ocean `temp` with dynamic `statistics.weights`),
  `config_oil_3d.yaml` (3-D `oil` + `stokes` with evaporation, wave entrainment,
  sea-ice ramp, and a daily `oil_mass` budget),
  `config_biofouling.yaml` (3-D `biofouling` of 1 mm LDPE spheres on FESOM2
  with 5-day REcoM biogeochemistry via `data.aux_streams`),
  `config_iceberg.yaml` (3-D `iceberg` on FESOM2 with wind and ice streams,
  sizes from the seed file, and a monthly budget of the ice mass),
  `config_iceberg_meltwater.yaml` (passive 3-D meltwater run seeded by
  `utils/iceberg_seeds.py meltwater`, with `az_const`, T/S sampling, and
  kilogram-weighted statistics),
  `config_statistics.yaml` (3-D HEALPix run with
  a `statistics:` section: maps, strip counts by cohort and age, strandings, a
  section line, a depth horizon, positions at three ages, a budget by status and
  hash class, per-particle path records, the end record, the first line reached,
  face transports by month). Copy and set the paths.
- **Tools** — `utils/extract_fesom_region.py` (crop a region/years → Zarr; the
  memory lever for big meshes so 3D / 4-snapshot reconstruction fits in RAM);
  `utils/reconstruct_w.py` (offline W when a dataset lacks vertical velocity);
  `utils/reconstruct_w_healpix.py` (the same for a HEALPix store, e.g. ICON in
  the DestinE stores; the result goes to `data.ncinput_w`);
  `utils/concat_statistics.py` (merge the statistics stores of legs, shards or
  jobs of a run with a `statistics:` section);
  `utils/seed_by_transport.py` (a seed file along a section weighted by the
  transport each seed carries, for weighted crossings and `face_transports`);
  the full list is in `utils/README.md`.
- **Mesh ≠ data**: the mesh diagnostic (`fesom.mesh.diag*.nc` / dir / Zarr) and
  the model output normally live in *different* directories — set both.
- **Data shapes seen in practice** (no fixed locations — set paths per run):
  *FESOM2* multi-year output is one file per variable per year
  (`<var>.fesom.<year>.nc`); a single run cadence must be consistent, so pick
  one family — node velocities `unod`/`vnod`/`w` (+ `temp`/`salt`/`ssh`) are
  often **daily**, while element `u`/`v` may be **monthly**; the mesh is a
  FESOM2 `fesom.mesh.diag.nc` (core2/`.comp`/UGRID conventions auto-detected).
  *FESOM-C* is a single coastal NetCDF (sigma coordinates).
  *HEALPix twins* (validation-grade): combined one-year stores with daily node
  `uo/vo/wo/ssh/temp/salt`, self-contained incl. the vertical table; the tests that
  use them read the directory from `KELP_TEST_DATA` (see `tests/test_healpix_real_core2.py`).
  *FESOM 1.4*: level-wise files, one per variable and period, `(time, depth, ncells)`
  with time bounds and cell polygons (e.g. the published CMIP6 output, monthly means
  per decade, each file with its own epoch; `deptho` in a separate file), or the raw
  writer's `<var>_<runid>_<YYYYMMDD>.nc` per job segment, `(time, nodes_3d)` with an
  `output_schedule` attribute, next to an ASCII mesh directory; the data-gated tests
  read the published LR member directory from `KELP_TEST_FESOM14_DATA`
  (`tests/test_fesom14_published_lr.py`).

## Repository layout

**`src/` layout** — `pip install -e .` from the repo root makes `kelp` importable without sys.path hacks (tests fall back to inserting `src/` via `conftest.py`).

### Documentation map (read before diving into source)

Topic docs live in `docs/`; `docs/architecture.md` is the entry point
(full data flow + per-step call sequence + core data structures). Each
doc's header names the authoritative `file:symbol` anchors.
`docs/doc_map.yaml` is the canonical subsystem ↔ code ↔ doc map; run
`python docs/check_doc_sync.py` to see which docs have code changed under
them since they were last verified.
The per-module developer notes are in `docs/dev/` (see "Module notes" below).

```
kelp/                     ← repo root
├── pyproject.toml            ← packaging + pytest config + [project.scripts] + extras
├── environment.yml, requirements*.txt, CITATION.cff, .zenodo.json, LICENSE
├── README.md / CLAUDE.md / AGENTS.md / CHANGELOG.md
├── config.yaml               ← annotated copy-paste config template (root)
├── docs/                     ← topic docs; architecture.md = entry point, configuration.md =
│                                every option, interpolation.md = formula reference;
│                                doc_map.yaml + check_doc_sync.py = doc ↔ code sync
│   └── dev/                  ← developer notes per module, read on demand (index: dev/README.md)
├── manual/                   ← LaTeX user manual (make -C manual pdf)
├── benchmarks/               ← exact_nearest_cost.py, nearest_scan_table.md,
│                                grid_hash_cell_rule_table.md, generic_driver.py (generic RK driver timings),
│                                single_node/ (the kelp-bench row)
├── gallery/                  ← figure helpers for the README gallery
├── .claude/skills/kelp-*/    ← agent skills (run, config, experiment, analysis, visualize,
│                                diagnose, bench, nemo, mitgcm)
├── src/kelp/
│   ├── api/                  ← public surface a physics module is written against
│   │   ├── ids.py            ← BUILTIN_MODULE_IDS (permanent 16-bit module ids: buoyancy=32, dvm=33, sea_ice=34, windage=35, stokes=36, oil=37, bgc_traits=38, biofouling=39, regulated_sinking=40, iceberg=41)
│   │   ├── specs.py          ← KNOWN_HOOKS, HOOK_INPUTS, FIELD_ROLES, FieldRequirement, KernelSpec, BackwardPolicy, Resources, RunShape
│   │   ├── preflight.py      ← Outcome, Boundaries, RunSubsteps, SubstepGuard, OuterGuard, Preflight, PreflightContext
│   │   ├── module.py         ← Module (incl. optional for_run/preflight/attributes/reads_ts_convention/refuses_resuspension/backward_refusal/PATH_KEYS) and Observer protocols, REQUIRED_ATTRIBUTES, REQUIRED_METHODS
│   │   ├── ops.py            ← scalar ops (incl. rint) and counter-based draws for module kernels (Python reference, stdlib only; not re-exported)
│   │   └── seawater.py       ← seawater state (TEOS-10 density shared with statistics/eos.py, Sharqawy viscosity), temp_offset, and nine settling laws for module kernels (imports ops only)
│   ├── backends/             ← compiled side of module kernels (never imported without module kernels or a running column step)
│   │   └── numba/
│   │       ├── ops_numba.py  ← Numba overloads for kelp.api.ops, unfused libm wrappers, register_physics_modules, forget_compiled_physics, fingerprint roots
│   │       ├── fingerprint.py ← in-memory code walk and driver fingerprinting (walk, walk_for_driver, fingerprint)
│   │       ├── driver_gen.py ← bind_kernel, render_sum_driver, kernel_closure, resolve_generated_dir, generated_dir, build, clean_generated, before_compile, SumDriver
│   │       ├── hook_drivers.py ← generated drivers for init_particles, update_state, velocity_add, velocity_lock (state & field), the vertical column step, post_step, and post_resolve (HookLayout, layout_of, InitDriver, UpdateDriver, AddDriver, LockDriver, FieldLockDriver, ColumnDriver, PostDriver, ResolveDriver, check_int64_flags)
│   │       └── rk_driver.py  ← generic RK driver for velocity_add terms and velocity_lock (generic_step, DEFAULT_BLOCK, FAMILIES; 10 fused twins in blocks + unfused stage_hook/_LockHooks)
│   ├── core/                 ← primitives, no domain logic
│   │   ├── geometry.py       ← spherical math, physical constants
│   │   ├── mesh.py           ← Mesh dataclass (incl. sides, reader_data), grid-hash/KD-tree search, containment, edge walk
│   │   ├── side_grid.py      ← SideGrid, ZLevelSides, check_side_grid (quadrilateral cells with normal velocity on cell sides)
│   │   ├── particles.py      ← ParticleState, ParticleStatus, StatusReason (FailureReason alias)
│   │   ├── properties.py     ← per-particle properties (PropertySpec, Extras, WET_STREAK, written_properties)
│   │   ├── particles_gen.py  ← grid + around-point seeding
│   │   ├── release.py        ← delayed/staggered release (TODO 2.5), release dates, maximum age
│   │   │                        (expire_aged, expired_hidden), shard offset, seed-file readers (incl. read_seed_column)
│   │   ├── io.py             ← VelocityField container + lerp, LazyLerpField
│   │   ├── rotation.py       ← Euler rotated-frame primitives (pole-safe tracking)
│   │   ├── shared_fields.py  ← node-shared snapshot cache (TODO 6.9)
│   │   └── config.py         ← YAML → AppConfig (incl. modules:, resolve_composition)
│   ├── engine/               ← status resolution, module registry, resource graph, capability matrix, preflight, and column step
│   │   ├── status.py         ← declared_codes, resolve, resolve_state
│   │   ├── coast.py          ← icebergs at coasts and ice shelves: slide or hold (shelf_elements, hold_at_coast)
│   │   ├── resources.py      ← resource vocabulary, writer/reader checks, topological run order, pair rules
│   │   ├── capabilities.py   ← RunFacts, run_facts, capability matrix ROWS, check_capabilities, render_markdown
│   │   ├── registry.py       ← register_module, BUILTIN_MODULES, DRIVEN_HOOKS, column_active, resolve_modules, resolve_config, info_lines
│   │   ├── solar_time.py     ← CALENDAR_MAPPINGS, calendar_mapping, days_since_j2000 (host solar time n_j2000)
│   │   ├── preflight.py      ← data-aware preflight: ColumnPlan, build_context, preflight_modules, az_curvature_bound, dz_min, run_folder_of, check_preflighted
│   │   ├── column.py         ← driver build, init pass (incl. status.initial), Stage-2 update_state, Stage-3 velocity_lock, vertical column step, post_step, post_resolve, kick hand-over, A_z record monitor (build_drivers, InitStep, UpdateStep, LockStep, ColumnStep, PostStep, ResolveStep, make_*_step, make_add_drivers)
│   │   ├── streams.py        ← auxiliary streams on the run clock (resolve_streams, place_stream, stream_records, check_coverage, check_mean_stamps, check_cadence, records_bound, stream_attributes, info_lines)
│   │   ├── units.py          ← auxiliary-stream units table and strict check (UNIT_CLASSES, check_units; no unit conversion)
│   │   ├── velocity_terms.py ← Stage-2 passive sampling (sample_passive) and Stage-3 velocity_add / velocity_lock terms (ActiveSource, VelocityTerms, stage_terms)
│   │   ├── primary_cadence.py ← record-interval check on primary passive scalars (PrimaryAxis, primary_axis, check_primary_cadence, not_checked_lines)
│   │   └── primary_ice.py    ← sea-ice preflight & helpers: clock_text, source_axis, records_read, cadence_decision, bounds_check, check_discrete_clock, units_scan/recheck, decide_units, stream_units, preflight_ice, post_eval, ice_stream_records, stream_ice_inputs, speed_warning, info_block, ice_attributes
│   ├── modules/              ← built-in physics modules (lazy-loaded via engine/registry.py)
│   │   ├── __init__.py       ← package docstring only
│   │   ├── buoyancy.py       ← Buoyancy (id 32): per-particle settling/rising w_sink (prescribed or from nine seawater drag laws), surface/bed outcomes, and optional surface re-entrainment
│   │   ├── dvm.py            ← DielMigration (id 33): diel vertical migration (solar_switch, isolume, fixed_band)
│   │   ├── sea_ice.py        ← SeaIce (id 34, version "3"): pure sea-ice drift (masked_uv, ICE_ABSENT, LANDFAST, year_class, diagnostics) and two-state ocean+ice switching (velocity_lock, FROZEN_IN, post_resolve, landfast, counts, diagnostics)
│   │   ├── windage.py        ← Windage (id 35): direct 10-m wind drag (constant/seed_column, taper/surface_only/2-D, relative_wind)
│   │   ├── stokes.py         ← Stokes (id 36): wave-induced Stokes drift (Phillips/exponential/monochromatic, 2-D surface/wind_fraction, stokes_missing_steps)
│   │   ├── oil.py            ← Oil (id 37): surface oil slicks, evaporation, integer-quanta mass budgets, wind drag, sea-ice field lock, 3-D wave entrainment, droplet rise, and oil-record weathering/emulsification
│   │   ├── oil_record.py     ← host JSON reader (adios_db schema) for Oil (OilRecord, read_record, derive)
│   │   ├── bgc_traits.py     ← BgcTraits (id 38): super-individual weight bgc_n decaying by mortality (constant/drawn/field, Q10, retire_below)
│   │   ├── biofouling.py     ← Biofouling (id 39): algal biofouling of spherical microplastics (Kooi/Lobelle/Fischer, exponential sub-steps, surface held rule, trajectory counters)
│   │   ├── regulated_sinking.py ← RegulatedSinking (id 40): nutrient-regulated phytoplankton sinking (relax and logistic laws, 3-D DIN, trajectory counters)
│   │   └── iceberg.py        ← Iceberg (id 41, version "1"): icebergs (current over the draft, wind drift, sea ice, melt in quanta, capsize, grounding, breakup england2020/huth2022; 144/152/176 B/particle)
│   ├── numerics/             ← math kernels (Numba hot paths)
│   │   ├── interpolate.py    ← u/v interpolation: leastsq, barycentric, edge_leastsq
│   │   ├── ice_drift.py      ← sea-ice masked barycentric interpolation, 2-D pure ice step, stream masked evaluation, LockTerms/lock_stage, and post-step evaluation
│   │   ├── side_velocity.py  ← Side-velocity C-grid numerics: flux interpolator, 3-D Euler/RK step
│   │   │                        (fractional level coordinate), module_bed/module_layer, cell scalar sampling
│   │   ├── integrators.py    ← Euler / RK2 / RK4 / RK45 (2D + 3D), fused kernels,
│   │   │                        diffusion + time-aware dispatch
│   │   ├── temporal_reconstruct.py ← 4-snapshot PCHIP in time
│   │   ├── rng.py            ← component codes of the counter-based random draws
│   │   ├── diffusion.py      ← counter-RNG, uniform/EM/M1 SDE kernels, Kh interp, Az kick
│   │   ├── az_substeps.py    ← the step of the Az kick: curvature bound, sub-steps, record monitor
│   │   ├── beaching.py       ← beaching criteria + resuspension (TODO 2.2)
│   │   ├── sampling.py       ← scalar field sampling at particle positions (TODO 2.4)
│   │   ├── stream_sampling.py ← cf_latlon locator/bilinear sampler and stream vector rotation (latlon_locate, latlon_value, sample_latlon, sample_latlon_vector, rotate_record_vectors)
│   │   ├── vertical.py       ← z-level layer/W helpers
│   │   ├── vertical_uv.py    ← depth-linear u/v (mode.uv_vertical): data points, bracket, record check
│   │   ├── column_mean.py    ← depth-averaged ocean velocity and scalars over a per-particle draft (ColumnTable, column_table, column_uv, column_top_uv, column_scalar_mean)
│   │   └── vertical_sigma.py ← sigma layer/W helpers (FESOM-C)
│   ├── readers/              ← registry: get_reader("fesomc" | "fesom2" | "fesom14" | "nemo" | "mitgcm" | "healpix" | "cf_latlon" stream-only); NetCDF + Zarr + kerchunk;
│   │                            the reader hook prepare + optional check_run / mesh_layout / variable_files + the stamp options shared by tracking and `kelp info`;
│   │                            _declare.py (ReaderDeclaration, MeshOption, option resolution, record_mesh_section) + _sides.py (compact_sides, gather, w_from_side_fluxes);
│   │                            streams.py (stream protocol, combine_source_variables, MeshGrid, LatLonGrid) + cf_latlon.py (CF lat-lon stream reader);
│   │                            (structured.py = curvilinear→quad-Mesh foundation; nemo/ = NEMO package: _declare.py (options, layout) + reader.py (C-grid 2-D/3-D +
│   │                             T-point 2-D) + _layout (raster layouts, seam/fold, detection), _mesh (C-grid SideGrid mesh),
│   │                             _vertical (zps checks and thicknesses) — docs/nemo.md;
│   │                             mitgcm/ = MITgcm package: _declare.py (side layout, time_averaging default mean) + _grid.py (load_grid, build_mesh) +
│   │                             reader.py (MitgcmReader, 2-D/3-D fixed z-levels, continuity W, mnc and xmitgcm) — docs/mitgcm.md;
│   │                             healpix.py = HEALPix dual/pixel mesh builder + native reader, 2-D and 3-D — docs/healpix.md;
│   │                             fesom14/ = FESOM 1.4 package: reader.py + _ascii_mesh, _polygons (triangles from cell
│   │                             polygons), _layout (the two data forms, the validity predicate), _timeaxis (record times))
│   ├── statistics/           ← in-run statistics (`statistics:` section): config.py (strict parser,
│   │                            store_format, added_read_vars, destinations, estimates, `kelp info` lines),
│   │                            base.py (item contract, StepFields, StreamSpec, StepView), item_types.py,
│   │                            clock.py, quantities.py, fields.py (static fields, int32 references,
│   │                            bilinear kernel), hashing.py (splitmix64), grids.py, lines.py,
│   │                            sampler.py (EndpointSampler, lazy), items.py (counts, failures,
│   │                            crossings, horizon_crossings, snapshots; log_properties), sums.py,
│   │                            field_events.py, excursions.py (field_excursions), eos.py (derived
│   │                            sigma2), regions.py, age_moments.py, budget.py,
│   │                            flags.py (CF flags of the coded table columns),
│   │                            along_path.py (table-only per-particle item), records.py (the end
│   │                            record and release columns of the _set table), groups.py, weights.py,
│   │                            weights_kernel.py (quantise_dynamic for dynamic weights),
│   │                            pairs.py (clusters → pair list), pair_separation.py (pair item),
│   │                            face_walk.py (the face walk), face_transports.py (face item),
│   │                            velocity.py (FlowSampler, sample_velocity; lazy),
│   │                            seeding.py (seeds weighted by transport),
│   │                            collection.py (StatisticsSet), store.py (Zarr generations, named streams,
│   │                            bounded merge), merge.py (concat_statistics), read.py (open_statistics),
│   │                            analysis.py (field_intervals, dt_crossings, excursions, survival,
│   │                            first_stay_survival, stays, transit_times, connectivity, dispersion,
│   │                            diffusivity, davis_diffusivity, velocity_autocovariance, eke,
│   │                            write_groups, positions_at_age, ftle, class_spread, bin_table,
│   │                            relative_dispersion, fsle, exit_times, face_divergence,
│   │                            barotropic_streamfunction, overturning_streamfunction,
│   │                            compare_statistics)
│   ├── visualization/        ← matplotlib 2D/3D plots, animation, stats
│   ├── tracking.py           ← orchestration: run_tracking, run_single_realization, track_particles
│   ├── writers.py            ← trajectory writer (NetCDF4 / Zarr v3) + checkpoints + restart files
│   ├── seedcheck.py          ← seeds against the mesh: refusal of negative depths, `Seeds:` line, warnings
│   ├── side_checks.py        ← allow-list and layout checks for side-velocity runs (`refuse_run`, `check_layout`)
│   ├── resume.py             ← resume mode: run record, checkpoint discovery, WallBudget, stop flag
│   ├── w_reconstruct.py      ← offline W reconstruction (FESOM2 z-level only)
│   ├── w_reconstruct_healpix.py ← offline w on HEALPix NEST pixels (driver: utils/reconstruct_w_healpix.py)
│   └── cli/main.py           ← `kelp run|info`, argparse subcommands
├── examples/                 ← runnable YAML configs only (genericized real runs):
│      config_global_2d_10yr.yaml, config_global_2d_1yr.yaml,
│      config_weddell_3d.yaml, config_nemo.yaml, config_nemo_cgrid_3d.yaml, config_mitgcm.yaml, config_healpix_2d.yaml,
│      config_healpix_3d.yaml, config_fesom14_levelwise.yaml, config_sea_ice_fesom2.yaml,
│      config_sea_ice_healpix.yaml, config_sea_ice_two_state.yaml, config_dvm_field_light.yaml,
│      config_surface_drift.yaml, config_bgc_traits.yaml, config_oil_3d.yaml, config_biofouling.yaml, config_iceberg.yaml, config_iceberg_meltwater.yaml, config_statistics.yaml
├── utils/                    ← README.md (what each tool is for),
│                               extract_fesom_region.py (region → Zarr subset),
│                               extract_healpix_region.py (HEALPix pixel subset → self-describing Zarr),
│                               reconstruct_w.py (offline W; YAML-driven),
│                               reconstruct_w_healpix.py (offline w for HEALPix stores → data.ncinput_w;
│                               YAML-driven, resumable),
│                               check_grid_hash_cell.py (window occupancy / exactness of a cell
│                               for a config's seeds and mesh),
│                               sort_seeds.py (spatial (NEST cell, depth) seed sort for cache
│                               locality — sort FIRST, then shard),
│                               split_seeds.py + concat_trajectories.py (particle sharding:
│                               contiguous shards → parallel runs → order-preserving merge,
│                               bit-identical to the unsharded run incl. stochastic runs — each
│                               shard file carries `# kelp particle_offset N`),
│                               concat_statistics.py (merge statistics stores: legs → shards → jobs),
│                               seed_by_transport.py (seeds weighted by section transport; YAML job),
│                               iceberg_seeds.py (fragment and meltwater seed files from iceberg stores, exact integer quanta),
│                               + example yamls
└── tests/                    ← pytest suite; one file per module + feature suites
       (test_vertical.py, test_vertical_sigma.py, test_w_reconstruct.py,
        test_w_spatial_interp.py, test_3d_analytical.py, test_analytical_3d_benchmarks.py,
        test_downwelling_psi.py, test_sigma_time_aware_eta.py, test_fesomc_sigma_medi.py,
        test_diffusion.py, test_integrators_diffusion.py, test_tracking_diffusion.py,
        test_sampling.py, test_beaching.py, test_sharding.py, test_exact_nearest.py,
        test_integrators_time_aware.py, test_temporal_interp.py, test_failure_reason.py,
        test_regression.py, test_real_mesh.py, test_visualization.py, test_cli.py,
        test_parcels_comparison.py, test_parcels_diffusion_parity.py,
        test_parcels_diffusion_comparison.py, test_healpix_*.py, test_fesom14_*.py,
        test_statistics_*.py, test_seed_by_transport.py, test_output_float32_*.py,
        test_buoyancy_module.py, test_buoyancy_runs.py, test_buoyancy_reentrain.py, test_buoyancy_validation.py,
        test_buoyancy_v3.py, test_seawater.py, test_seawater_laws.py, test_ts_convention_record.py,
        test_solar_time.py, test_column_solar_inputs.py, test_dvm_module.py, test_dvm_runs.py,
        test_dvm_invariance.py, test_dvm_validation.py, test_fesom_frame_rule.py,
        test_sea_ice_contract.py, test_trajectory_summaries.py, test_module_post_contract.py,
        test_post_step_2d_runs.py, test_sea_ice_kernels.py, test_sea_ice_clock.py,
        test_sea_ice_reading.py, test_sea_ice_units.py, test_sea_ice_loop.py,
        test_sea_ice_reasons.py, test_sea_ice_module.py, test_sea_ice_v2_runs.py,
        test_sea_ice_info.py, test_sea_ice_runs.py, test_module_lock_contract.py,
        test_velocity_lock.py, test_post_resolve.py, test_status_initial.py,
        test_ice_stream_eval.py, test_two_state_core_rules.py,
        test_sea_ice_two_state_kernels.py, test_sea_ice_two_state_module.py,
        test_sea_ice_consumers.py, test_run_shape.py, test_windage.py,
        test_stokes.py, test_surface_drift_runs.py, test_surface_drift_plumbing.py,
        test_property_initial_from.py, test_primary_passive.py,
        test_statistics_dynamic_weights.py, test_bgc_traits.py, ...)
```

## Module notes (`docs/dev/`)

The per-module notes — contracts, data shapes, traps, measured costs — and the
import graph live in `docs/dev/`. They are read on demand and never imported into
this file:

- **before changing code or tests of a module**: read
  [`docs/dev/README.md`](docs/dev/README.md) (one entry per module: what it does,
  its main trap where there is one, its notes file and the main other places),
  then those notes, and find every other mention with
  `grep -n '<module or function>' docs/dev/*.md`;
- **during a run**: open them when a fine detail of a module matters (a default,
  a fail-fast, a metadata attribute, a known trap).

| notes file | modules (below `src/kelp/`) |
|---|---|
| [`docs/dev/config.md`](docs/dev/config.md) | `core/config.py`; also the grid-hash cell rule and the exact nearest-node guard (internals of `core/mesh.py` and the fused kernels) and `core/shared_fields.py` |
| [`docs/dev/mesh.md`](docs/dev/mesh.md) | `core/geometry.py`, `core/mesh.py` |
| [`docs/dev/core.md`](docs/dev/core.md) | `core/particles.py`, `core/properties.py`, `core/release.py`, `core/particles_gen.py`, `core/io.py`, `core/rotation.py`, `core/side_grid.py` |
| [`docs/dev/engine.md`](docs/dev/engine.md) | `engine/status.py`, `engine/coast.py`, `engine/registry.py`, `engine/resources.py`, `engine/capabilities.py`, `engine/solar_time.py`, `engine/preflight.py`, `engine/column.py`, `engine/streams.py`, `engine/units.py`, `engine/velocity_terms.py`, `engine/primary_ice.py`, `api/` (`__init__.py`, `ids.py`, `specs.py`, `preflight.py`, `module.py`, `seawater.py`), `modules/buoyancy.py`, `modules/dvm.py`, `modules/sea_ice.py`, `modules/windage.py`, `modules/stokes.py`, `modules/oil.py`, `modules/bgc_traits.py`, `modules/biofouling.py`, `modules/regulated_sinking.py`, `modules/iceberg.py` |
| [`docs/dev/backends.md`](docs/dev/backends.md) | `api/ops.py`, `backends/numba/ops_numba.py`, `backends/numba/fingerprint.py`, `backends/numba/driver_gen.py`, `backends/numba/hook_drivers.py`, `backends/numba/rk_driver.py` |
| [`docs/dev/writers.md`](docs/dev/writers.md) | `writers.py` |
| [`docs/dev/numerics.md`](docs/dev/numerics.md) | `numerics/interpolate.py`, `numerics/vertical_uv.py`, `numerics/column_mean.py`, `numerics/vertical.py`, `numerics/vertical_sigma.py`, `numerics/rng.py`, `numerics/diffusion.py`, `numerics/az_substeps.py`, `numerics/beaching.py`, `numerics/sampling.py`, `numerics/stream_sampling.py`, `numerics/side_velocity.py`, `numerics/ice_drift.py`, `w_reconstruct.py`, `w_reconstruct_healpix.py` |
| [`docs/dev/integrators.md`](docs/dev/integrators.md) | `numerics/integrators.py`, `numerics/temporal_reconstruct.py`, `backends/numba/rk_driver.py`; the 3-D step of `numerics/side_velocity.py`; the ice step of `numerics/ice_drift.py` |
| [`docs/dev/tracking.md`](docs/dev/tracking.md) | `tracking.py`, `side_checks.py`, `resume.py`, `cli/main.py` |
| [`docs/dev/readers.md`](docs/dev/readers.md) | `readers/` |
| [`docs/dev/visualization.md`](docs/dev/visualization.md) | `visualization/` |
| [`docs/dev/statistics.md`](docs/dev/statistics.md) | `statistics/` (in-run statistics) |

## Test patterns

Tests use synthetic data built in `tmp_path` fixtures or small committed fixtures under `tests/data/` (e.g. `test_real_mesh.py`, `test_regression.py`) — no external data needed (exceptions: the `@slow` suites, the data-gated HEALPix suites — see `KELP_TEST_DATA` in their docstrings — and the data-gated NEMO suites: `KELP_TEST_NEMO_DATA`, built by `utils/fetch_nemo_test_data.py`, `docs/nemo.md` "Test data").

- Canonical mesh: 3×3 grid (9 nodes, 8 triangles) centred at (5°, 5°) — interior node gets ~6 surrounding elements for robust interpolation.
- Constant velocity fields so displacement is analytic: `Δlon ≈ U·dt / (cos(lat)·METERS_PER_DEG_LAT)`.
- Output format 2 is pinned by `tests/test_output_format.py` (layout, CF attributes, time units per calendar, the record clock in both modes incl. backward/cycle/chain cuts, release variables, velocity NaN rule, lazy restart block, format-1 reads, concat refusals).

```bash
python -m pytest tests/          # default: 8207 collected (8140 pass, 67 skips without test data, 2026-12-09), 47 slow deselected
python -m pytest tests/ -n 4     # the same in 4 processes (pytest-xdist; tests/conftest.py gives each its own NUMBA_CACHE_DIR)
python -m pytest tests/ -m slow  # Parcels comparison + data-gated HEALPix-twin / W-sign suites
```

`@slow` tests: `test_parcels_comparison.py` (kinematic benchmarks vs v4 reference CSVs) and `test_parcels_diffusion_comparison.py` (cross-system moment comparison vs v4 reference) need a sibling Parcels repo (its benchmark outputs directory, see the test docstrings; own venv); `test_healpix_native_twin.py` and `test_w_sign_contract.py` need the HEALPix twin / native data (`KELP_TEST_DATA`, `KELP_TEST_NATIVE_DATA`); `test_fesom14_published_lr.py` needs the published FESOM 1.4 LR output (`KELP_TEST_FESOM14_DATA`; ~0.7 GB of temporary files — use `--basetemp` on a scratch file system); `test_golden_3d_runs.py::test_golden_bitwise_numba_off` re-runs the golden cases with the Numba JIT off. `test_parcels_diffusion_parity.py` (Parcels' two diffusion benchmarks re-run natively: Brownian moments, spatially-varying Kh skewness) is NOT slow and runs in the default suite.


**Validation suites get a mutation/honesty pass** (HEALPix validation, 2026-08): after pinning measured tolerances, perturb the code or data in ~10 deliberate ways — including a UNIFORM time-axis offset, which statistics-only pins cannot see — and check that each pin fails; pin the ORDERING too (finer resolution → closer to the reference), the claim a broken remap would violate.

**Numba cache and concurrency (2026-09-12):** two processes compiling the SAME kernels into one on-disk cache (the suite plus a benchmark, a reviewer subagent, or a second worktree sharing `src/**/__pycache__`) corrupt each other's index and crash with `NRT_adapt_ndarray_to_python: 'descr' is NULL` or stale-callee results — give every concurrent process its own `NUMBA_CACHE_DIR` (under `./.tmp/`), and wipe `src/**/__pycache__` after editing a callee that is inlined across files (mesh.py → integrators.py). Same rule for campaign clones after a `git pull`.

## Fortran reference

The original Fortran tracker, its bug reports, and the comparison/benchmark
scripts are not part of this repository. The facts worth keeping:

Validation (10 particles, 10 steps, dt=3600 s, Euler): forward and backward both < 0.6 mm vs Fortran with the Fortran constant `SLM = 111300`; after the switch to 111 120 the parity test (`tests/test_regression.py::test_forward_euler_vs_fortran`) is skipped — a systematic ~11.6 m offset after 2 h at 1 m/s. Two Fortran bugs were found and fixed in the Python port: the **a11 summation bug**, and **catastrophic cancellation** in the absolute-coordinate Sarrus determinant — fixed by centering the least-squares fit on the particle (see docs/interpolation.md §1 and docs/velocity_interpolation.md §2).

| Fortran | Python |
|---------|--------|
| `SLM = 111300.0` | `METERS_PER_DEG_LAT = 111120.0` (Parcels convention; parity broken intentionally) |
| `z0 = dcos(yp*rad)*SLM` | `np.cos(yp * DEG2RAD) * METERS_PER_DEG_LAT` |
| `st_lon = xp + dt*tam_tr(i)*UU/z0` | `lon_new = lon + dt * UU / z0` |
| `elem2D_nodes(4,elem2D)` | `mesh.elem_nodes` (transposed, 0-based) |
| `nod_in_elem2D` | `mesh.node_to_elems` |
| `sFB` (+1/-1) | `mode.time_dir` (config) / `time_dir` argument |
| `tam_tr` (0/1 activation) | `state.alive_mask` |

## Remaining work

`TODO N.N` markers in the code and in this file are stable labels of the
project's internal backlog items, not links to a file in the repository.

- **Vertical beaching (v2)**: `FailureReason.SURFACE_HIT`/`BOTTOM_HIT` are written only by the absorbing boundary outcomes of physics modules in the vertical column step — horizontal beaching (TODO 2.2) shipped; core bottom/surface contact in 3-D did not.
- **3D diffusion**: combined and split_rk modes (the em/m1 schemes) are 2-D only; a 3-D run with them is refused before any output and by `kelp info` (`core/config.py:diffusion_3d_refusal`). Of the four originally planned 3-D diffusion items, **vertical Kz shipped** as the Az kick (TODO 2.2b, incl. its reflective vertical boundaries); still open: anisotropic Kh tensor, adaptive dres_m, horizontal reflective boundaries. Az v1 gaps (staged): no horizontal Az interpolation (nearest-node column), no Az field on sigma meshes (const only), Az not PCHIP-reconstructed in time.
- **Sampling on sigma meshes**: mid-layer `(K-1, N)` scalars (T/S) are sampled per neighbour at the particle's DEPTH (bottom-aware), not along the sigma surfaces like W and the u/v layer (review of fix/sigma-step) — make `sampling._loop_sample_mid_sigma` sigma-following with the method's `H_p`.
- **Output**: no Fortran-compatible ASCII `.dat` writer; multi-realization runs write one file per realization (`_rN`), no single-file mode.
- **W reconstruction**: edge-flux divergence (exact FESOM2 match, needs edge connectivity) and proper z-star layer distribution for the ALE correction not done. (The divergence kernels' antimeridian fragility was gate-fixed 2026-07, same idiom as the leastsq cores — no raw-lon-delta consumers remain.)
- **NEMO / MITgcm / structured grids** (TODO 4.6): the side-velocity C-grid path (`core/side_grid.py`, `readers/_sides.py`, `readers/nemo/`, `readers/mitgcm/`, `numerics/side_velocity.py`, `side_checks.py`) is shipped for 2-D and 3-D fixed z-levels with partial bottom cells, separate scalar files (`data.ncinput_scalars`), 3-D uniform isotropic horizontal mixing and vertical `A_z` mixing (`az_const` on all C-grid readers, `var_az` on NEMO `cgrid` W points; `docs/nemo.md` Section 4b), plus physics modules in 3-D (`buoyancy`, `dvm`, `biofouling`, `regulated_sinking`, `bgc_traits`) and 2-D (`windage`, `stokes`, `bgc_traits`; `docs/nemo.md` Section 5b); refusals and open items: `docs/nemo.md` Sections 6 and 8 and `docs/mitgcm.md` Sections 7 and 8; guide for adding another C-grid reader: `docs/writing_a_cgrid_reader.md`. Moving-layer vertical forms (time-varying thicknesses, moving free surface), beaching, 3-D `windage`/`stokes`, `oil`, `sea_ice`, and auxiliary streams on C-grid meshes remain open. The default NEMO T-point path (`nemo_grid: tpoint`) stays 2-D, E/N-aligned grids only; follow-ups there: vector rotation, global ORCA, 3-D, an offline `utils/nemo_to_mesh.py` converter, em/m1 diffusion onto T-points.

## Conventions

1. **Numba for hot paths** — no Jax, no PyTorch. Always with a graceful Python fallback.
2. **Type hints + NumPy-style docstrings** on all public functions.
3. **Tests for every module** — synthetic data in `tmp_path`, no external files.
4. **Immutable state** — integrators return a new `ParticleState` via `.replace()`, never mutate.
5. **Reader interface** — `load_mesh` / `open_dataset` / `read_velocities` + `@register("name")`.
6. **Transient files go to `./.tmp/`** (gitignored) — never to system temp directories.

## Documentation sync

- **Docs sync:** after a behaviour change > ~50 LOC, run `python
  docs/check_doc_sync.py`; update any doc it flags as drifted and re-stamp
  with `--bless <subsystem>`. New subsystem behaviour → add/extend its
  `docs/doc_map.yaml` entry.
