---
name: kelp-run
description: Use when the user describes a KELP tracking experiment to set up or start — a release location or region, forward or backward, surface or 3-D, settling or rising particles (buoyancy), diel vertical migration (dvm), biofouled microplastics (biofouling), nutrient-regulated sinking phytoplankton (regulated_sinking), pure or two-state sea-ice drift (sea_ice), surface drift with windage or Stokes drift (windage, stokes), oil spills with evaporation and wave entrainment (oil), icebergs that drift, melt and run aground (iceberg), decaying super-individual weights (bgc_traits), diffusion, beaching, temperature or salinity along the tracks, a time window — on a laptop or on SLURM, even without the word config; also for the first run on a dataset not used before. For the YAML alone use kelp-config; for a campaign of many jobs use kelp-experiment.
---

# Setting up and launching a KELP run from a task

This skill turns a described experiment into a runnable setup: **seeds → config
→ run command**. It builds on, and does not duplicate:

- **`docs/architecture.md`** — the pipeline (config → reader → mesh → loop →
  writer) and the three data structures. Read it to know what each choice maps
  to at run time.
- **`docs/configuration.md`** — the authoritative option-by-option reference
  (defaults, validation, file-discovery rules, pitfalls). Every config key
  decision is grounded there.
- **`docs/performance.md`** — measured cost model, scaling, thread count, I/O,
  output-writer choice (Zarr vs NetCDF), sizing recipes, and SLURM run
  operations. Read it to set a realistic `dt`/scheme/tracer-count and to answer
  *how long will it take / how many threads / should I extract a region*.
- **the `kelp-nemo` skill** — NEMO output (ORCA, regional): input checklist,
  variable-name mapping, halo / fold / crop pitfalls, a minimal config.
- **the `kelp-mitgcm` skill** — MITgcm output (joined mnc, xmitgcm, raw
  `.data`/`.meta`): input checklist, single grid file, variable names, time
  stamps, a minimal config.
- **the `kelp-config` skill** — the config-writing mechanics (explicit-file
  pinning, `time_averaging`, cross-key constraints). Follow it when you write
  the YAML; this skill is the layer above that also decides the knobs, makes
  the seeds, and launches.

**Checks apply where their condition holds.** Each pre-launch check below names its
condition (3-D, a dataset not used before, a release at depth, a large or 3-D run, a
mesh refined where the particles are), read literally — a store nobody has run on yet is "a
dataset not used before", 2-D or 3-D, production or test data. A check whose condition does not
hold is skipped. The handback has a section `Defaults not used / checks skipped`, one line each:
`<default> — owner's choice: <what>` or `<check> — <condition not met>`. The launch
gate (ask, then wait for an explicit yes) holds for every run.

**Reference files and scripts (read the one a step points to):**
- [references/data-and-io.md](references/data-and-io.md) — big meshes, regional subsets, multi-year directories, I/O knobs, PCHIP.
- [references/seeds.md](references/seeds.md) — other seed shapes, sorting, release over time, weights (seeds weighted by the transport through a section).
- [references/grid-hash-cell.md](references/grid-hash-cell.md) — the optional nearest-node cell check.
- `scripts/w_sign.py`, `scripts/record0.py` — the vertical-velocity sign and record-0 checks (step 4).

## Workflow

1. **Read the task for the five decisions** (ask only if genuinely ambiguous —
   prefer sensible defaults and state them):

   | From the task… | …decide |
   |---|---|
   | model / data on disk (FESOM2 global/regional vs FESOM-C coastal vs FESOM 1.4, e.g. the CMIP6 AWI-CM-1-1 `uo`/`vo`/`wo` output, vs NEMO or MITgcm) | `mesh.type` (`fesom2` / `fesomc` / `fesom14` / `nemo` / `mitgcm` / `healpix`), the mesh + data paths |
   | "surface" / "at depth" / "3D" | `mode.Fdrift2D` vs `Fdrift3D` (+ `max_levels`) |
   | "backtrack" / "where did it come from" | `mode.time_dir: -1.0` |
   | "with turbulent spreading / eddy diffusion" | `numerics.diffusion` (scheme below) |
   | "temperature/salinity along the path" | `mode.sample_vars: [temp, salt]` when wanted on stored trajectory records; if needed only for in-run statistics (`sums` or `log_properties`), put the names in `statistics.variables` instead so trajectory files stay untouched |
   | "how many strand / wash up / reach the coast" | `numerics.beaching` — the counting setup in kelp-config `references/beaching.md` (what fires on THIS mesh, the seeds in rim elements, coast versus open sea) |
   | counts or statistics the task fixes before the run — presence maps (`counts`), section (`crossings`) or depth-horizon (`horizon_crossings`) crossings, strandings (`failures`), positions at given ages (`snapshots`), by release cohort or particle weight | by default a `statistics:` section (counted at every step for every particle, exact integers; `kelp-config` `references/statistics.md`; template `examples/config_statistics.yaml`); add `trajectories: none` when the tracks themselves are not needed, or a thinned file — by default `{sample: p, seed: s}` (a hash sample, no stripes on gridded seeds), `{every_nth: N}` when exactly every N-th particle is wanted — a question decided after the run still needs the trajectories |
   | flow or scalar properties (T, S, u, v, w) at section, depth-horizon, static-field or region events | `crossings`, `horizon_crossings`, `field_events` or `regions` with `log: true` and `log_properties: [...]` (list dataset scalars in `statistics.variables`; interpolated linearly to `(g, frac)` on crossings/horizons/field events, start sample for release entry and step-end sample otherwise on `regions`, in physical flow sign) |
   | binned means, variances, covariances, or eddy kinetic energy (mean u/v/w/z/T/S/age, EKE about a reference mean or the bin's Lagrangian mean) | `sums` item (`quantities`, `products`, and `reference` for `u_eddy`/`v_eddy`; declare `{quantum, max}` under `statistics.quantities` for every scalar of `statistics.variables`; set `every_steps` when sub-step sampling is not needed) |
   | crossings of static-field contours / fronts / SSH or bathymetry level sets with minimum hold times, or excursion / threshold sweeps | `field_events` item (`statistics.fields` on a `lonlat` grid, `levels`, `holds` for in-run confirmed counts/rows with `pending_capacity` sized above simultaneous active holds, and/or `stream: {sample: p, seed: s}` for post-run sweeps via `kelp.statistics.analysis`) |
   | residence times, first entry/exit, region-to-region connectivity, or transit times between labelled regions | `regions` item (`labels`, optional `source_labels`, `duration_bins`, `first_entries` / `first_entry_ages_days`, `per_particle: true` for Kaplan–Meier `first_stay_survival` without logging rows — check `50 B * P * R` against `max_memory_gb` — or `log: true` for all `stays` and `transit_times`; pair with `counts` by `[label, cohort]` for `connectivity(kind="time")` and `snapshots` by `[cohort, label]` for `connectivity(kind="at_age")`; open stays and `beached`/`outside` exits are right-censored; size the domain/crop larger than the regions when measuring exposure so particles can leave and return) |
   | single-particle dispersion, cross-front/cross-stream spreading, Lagrangian diffusivity, velocity autocovariance, or Davis (1991) diffusivity by age | `age_moments` item (`ages_days` or `age_bins`, whole steps of `dt`, cap 4096; `displacement: true` for `(dx, dy)` and finite-difference `diffusivity`, `across` / `along` static `lonlat` fields with `{quantum, max}` declared under `statistics.quantities`, `velocity: true` + optional `reference` for eddy `velocity_autocovariance`, and `davis: true` for `davis_diffusivity`) |
   | a question about each particle that the run can answer without stored tracks | by default an in-run statistic (`kelp-config` `references/statistics.md`): **fate of each particle** (beached, left the domain, still alive; where and when) → `statistics.end_record: true` (columns in `tables/_set`); **path length and extremes** (deepest point, warmest temperature, fastest speed and when) → `along_path` with `path_length: true` and `extrema: [...]`; **time spent in a region, optionally with a decay** (exposure, residence weighted by age) → `along_path` `exposure: {labels, decay_per_day: [0.0, ...]}`; **last contact with the surface or mixed layer** → `along_path` `surface_contact: {depth}` or `{mld}` (3-D; in a backward run the last contact in physical time is `first_contact_n`); **positions at given ages, per particle** (connectivity for regions chosen after the run, FTLE) → `snapshots` with `per_particle: true`, plus `statistics.seed_grid` on a lattice of seeds for `ftle`; **particle or mass budget in time** (how many alive, beached, outside, not yet released per window) → `budget` item (`weighted: true` for mass); **uncertainty from the finite number of particles** → `statistics.classes: {count: K, seed: s}` and `class` in `by`, then `class_spread` after the run (it measures the particle sampling, not the flow's variability) |
   | how fast neighbouring particles separate — relative dispersion, separation histograms, FSLE, exit times between separation scales | `pair_separation` item with `statistics.pairs` (`ages_days` + `separation_bins_km` / `moments: true`, `scales_km` + optional `tau_bins_days` and `log: true`); the seeds carry a cluster id in a sixth column (references/seeds.md), read after the run with `relative_dispersion`, `fsle`, `exit_times` (`kelp-config` `references/statistics.md`) |
   | volume transport through grid faces from particles — where the water from a section goes, the barotropic or the overturning streamfunction of the particles' flow | `face_transports` item on a lon-lat grid (edges on the meridians, parallels and depths that matter; `faces`, `vertical`, `weighted: true`) with seeds weighted by transport from `utils/seed_by_transport.py` (references/seeds.md: weights ≥ 0, the sense of each crossing gives the sign, `time.n_pulses: 1`); read with `face_divergence`, `barotropic_streamfunction`, `overturning_streamfunction` (`kelp-config` `references/statistics.md`, kelp-analysis); one pass sums the tracks still under way at the end too — for complete paths or a split by fate add a second pass with `statistics.groups` |
   | which of several sections each particle reaches first, or the transport from each source to each first section | `crossings` item with `first_of_set: true` (per-particle `first_hit_*` columns, dense `first_hit` with the item's `by` keys, e.g. `[cohort, line]` with cohorts by release label and `weighted: true` for the source-by-section matrix) (`kelp-config` `references/statistics.md`) |
   | counts in a band on either side of a front or contour, without a label raster | `labels` with `derived: {field, band_km, combine}` on a signed-distance field (not bit-identical to a raster: the particle's interpolated value is classified, not its cell; `kelp-config` `references/statistics.md`) |
   | a split of any in-run statistic by a particle fate or property known only after tracking (e.g. which particles ever reached a region, crossed a section, or stranded) | two-pass run with `statistics.groups`: pass 1 records the fate (`statistics.end_record: true` for beached / outside / alive, `per_particle: true` or rows for regions and sections), write the groups file with `kelp.statistics.analysis.write_groups`, then pass 2 sets `statistics.groups: {file, var}` and adds `group` to `by` on any dense item (same flow setup, verified by trajectory key, clock origin, particle count and release fingerprint; `kelp-config` `references/statistics.md`, `kelp-experiment`) |
   | a release point/region + count | the **seeds** (step 2) |
   | "released over time / every N days / a continuous source" | `time.n_pulses` + `pulse_interval` (or a per-seed `release_sec` column) — see step 2 |
   | "released on these dates" / at calendar instants that are not evenly spaced (the 1st of each month, chosen days) | `time.release_dates: [ISO, ...]` — one pulse per date on the dataset calendar, each a whole number of steps of `dt` from the run start; leave `n_pulses` / `pulse_interval` unset (`kelp-config`; seeds.md) |
   | "follow each particle for N days" / a fixed follow-up per pulse in a long pulsed run | `time.max_age_days` — every particle stops N days after its own release (status 5 `expired`), a whole number of steps of `dt`; by default set it when a pulsed run lasts much longer than the follow-up it needs |
   | a duration + cadence | `dt`, `n_steps`, `temporal_interp`, `on_exhausted` |
   | a run longer than one job's wall clock | the same command in repeated jobs: `kelp run config.yaml --resume --max-wall <budget>` (exit 75 = stopped with a checkpoint, run again; 0 = done); several shards in one job add `--stop-every N` (step 3, "Run longer than one job's wall clock") |
   | which velocity layout the data has | ELEMENT layout (FESOM2 `u`/`v`, FESOM-C `u2d`/`v2d`/`u`/`v` on the element dim) → `uv_interp: leastsq` (the default, fused; it reproduces the legacy Fortran tracker's scheme); NODE layout (FESOM2 `unod`/`vnod`, HEALPix pixels) → `barycentric` (required); NEMO → `mesh.nemo_grid: cgrid` (skill `kelp-nemo`); MITgcm → `mesh.type: mitgcm` (skill `kelp-mitgcm`, `uv_interp: side` automatic). Decide from the variable's DIMENSION in `ncdump -h` (`elem` vs `nod2`/`node`), never from the name (`kelp info` prints mesh sizes and the first/last time stamp, not the layout). On 2-D node layout pair `barycentric` with `elem_search: local` — `walk` disables the ~×9 fused barycentric kernel |
   | node-layout data (`unod`/`vnod`) or a coastal boundary-condition study | `numerics.uv_interp` (`barycentric` for node layout; `edge_leastsq` + `edge_leastsq_bc` for FESOM-style elemental interpolation) — `elem_search`: `local` on node layout (the 2-D fused barycentric kernels and the 3-D RK2 fused kernel need it); `walk` (identical results, faster containment) pays off on the unfused element-layout paths (`barycentric`/`edge_leastsq` on element layout) |
   | an idealized periodic channel / doubly-periodic box | `numerics.periodic_lon` / `periodic_lat` `[lo, hi]` — the mesh must carry a ghost band past the window (docs/configuration.md; incompatible with `mesh.rotation`; window strictly inside ±180/±90) |
   | "how deep do they get" / subduction / any depth statistic | `mode.max_levels: null` (full column) — `max_levels` is a RAM lever that inserts an artificial bottom and CLAMPS exactly the quantity measured; never trim it "to save time" (it saves none) |
   | 3-D, and the vertical structure of u/v matters (shear between layers, a coarse vertical grid, paths near the bed or in the thermocline) | by default `mode.uv_vertical: layer` (constant per layer); `linear` (between the layer centres) when the owner wants it or the vertical shear matters — measured on a 10-year Arctic run: individual paths move ~10 km in a year, the cloud's statistics stay within a few percent, and on a grid of half the levels the linear rule errs about a third as much as the layer rule. Mechanics and refusals: `kelp-config` (`fesom14` is always linear) |
   | 3-D node-layout (`unod`/`vnod`, HEALPix) with `rk2` | set `numerics.w_interp: barycentric` (or `nearest`) EXPLICITLY — the config default `leastsq` silently bypasses the fused 3-D RK2 kernel (×1.3 and full-node scaling); keep `elem_search: local` there |
   | "vertical mixing" / "how deep" with turbulence | `diffusion.az_enabled: true` + `az_const` (3-D only, composes with `uniform`/split; `var_az` field on FESOM2 z-levels and NEMO `cgrid` W points via `data.ncinput_scalars`, constant `az_const` on MITgcm and others) -- a second experiment after the deterministic one, never in a dt comparison |
   | settling or rising particles (fish eggs, microplastics, detritus, sediment-like particles, aggregates, oil droplets / surfacing tracers with wave re-entrainment) | `modules.buoyancy` in 3-D (`mode.Fdrift3D: true`; prescribed `w_sink` supported on z-level readers -- FESOM2, FESOM 1.4, HEALPix, and side-velocity meshes such as NEMO `cgrid` and MITgcm -- and FESOM-C sigma; settling `law:` requires 3-D z-levels and refuses FESOM-C sigma, and sampled `temp_var`/`salt_var` also refuses PCHIP and HEALPix pixel; an `A_z` field `var_az` on FESOM2 z-levels and NEMO `cgrid`, elsewhere `az_const` or no `A_z`; on C-grid meshes in 3-D, isotropic `uniform` horizontal diffusion with `nemo_partial_cells: shrunk` and vertical `A_z` mixing are supported; refused in 2-D and with `rk45`): either prescribed `w_sink` in **m/s, positive down** (negative rises; sources: `constant`, `seed_column` column `>= 7`, `uniform`, `normal`, `lognormal`), or a settling `law:` (`stokes`, `cheng1997`, `cheng2009`, `zhiyao2008`, `dietrich1982`, `francalanci2021`, `maggi2013`, `waldschlager2019_symmetric`, `waldschlager2019_original`) with `particle.<p>` (`constant` or `seed_column` `>= 7`) and `temp_var`/`salt_var` (strict kelvin/Celsius `units` on `temp_var`; writes 1-D counters `buoyancy_invalid_ts_steps` and `buoyancy_layer_cross_steps`) or `fixed_water: {temp, salt}`, following `data.ts_convention` (`eos80` / `teos10`); `surface_outcome` (`clamp_alive` / `to_surfaced` when `z_levels[0] == 0`), `bed_outcome` (`clamp_alive` / `to_settled` / `to_retired`); for oil-like rising droplets that form a surface slick and re-enter the water column (prescribed `w_sink` only, refused with `law`), add `reentrain: {tau, depth: [d1, d2]}` (`surface_outcome: to_surfaced` required, forward only; keep `|dt| << tau` to limit the `(1/2 + theta_bar)*|dt|/tau` residence bias; depth clipped to the end-of-step column); backward runs require `clamp_alive` at both boundaries and no `reentrain`; when paired with `diffusion.az_enabled: true`, size `numerics.diffusion.az_dt_sub_max` for sub-stepping and verify guard lines, the settling-law note, and `|w_sink| > 0.1 m/s` or `francalanci2021` warnings with `kelp info` (`docs/buoyancy.md`, `docs/configuration/module_buoyancy.md` Section 8.1, `kelp-config`) |
   | vertically migrating organisms (zooplankton, copepods, micronekton, sound-scattering layers, phytoplankton performing diel vertical migration or depth keeping) | `modules.dvm` in 3-D (`mode.Fdrift3D: true`, **forward only**; supported on z-level readers (FESOM2, FESOM 1.4, HEALPix, and side-velocity meshes such as NEMO `cgrid`) and FESOM-C sigma; refused in 2-D, backward, and with `rk45`): `rule: solar_switch` (`day_band`, `night_band`, `h_c` default `0` deg or `-6`/`-12` deg for polar twilight, reverse migration allowed, optional `write_phase: true` for `uint8` `dvm_phase`), `isolume` (`i_pref`, clear-sky `light: {source: solar, i_zen, ...}` or auxiliary-stream `light: {source: swr | par0, stream, units, ...}` and `attenuation: {kind: constant, k_c}` or `{kind: chl, stream, ...}` via `data.aux_streams`; `docs/aux_streams.md`, `examples/config_dvm_field_light.yaml`), or `fixed_band` (`band`, no solar time needed); `w_down`/`w_up` in `[1e-5, 0.3]` m/s; solar rules need a time axis with a calendar epoch in a supported calendar (`standard`/`gregorian`/`proleptic_gregorian`, `noleap`/`365_day`, `360_day`/`all_leap`/`366_day`) and automatically un-rotate coordinates under `mesh.rotation` (field-light runs check calendar epochs and cadence `<= 3 h` via their streams); combines by summation with `modules.buoyancy` inside each sub-step (use `clamp_alive` on buoyancy if resting swimmers should stay `ALIVE`); raises `N_sub` automatically via `"set"` guards over the whole wet column even with `A_z` off — check `N_sub`, `Solar time:` / `Auxiliary streams`, and outer-step warnings with `kelp info` (`docs/configuration/module_dvm.md` §8.2, `kelp-config`) |
   | biofouled microplastic spheres (Kooi et al. 2017; Lobelle et al. 2021; Fischer et al. 2022) | `modules.biofouling` in 3-D z-level **forward** runs (`fesom2`, `fesom14`, `healpix` `dual`, and side-velocity meshes such as NEMO `cgrid`; refused in 2-D, backward, on FESOM-C sigma, on HEALPix `pixel`, with `rk45`, `pchip`, and with `buoyancy`, `dvm`, `regulated_sinking`, or `oil`): set `r_pl` in `[1e-7, 1e-3]` m, `rho_pl` in `(0, 2000]` kg m⁻³, `surface_outcome: clamp_alive`, `bed_outcome`, 3-D primary `temp_var`/`salt_var` (strict kelvin/Celsius `units`, `data.ts_convention`), and 3-D algae/NPP via primary (`algae_vars`/`npp_vars`) or `bgc_stream` (lists allowed; raise `max_bgc_interval_s` above `432000` s for monthly BGC); size `numerics.dt` to the outer-step coupling limit (`120 s` for `r_pl > 1e-4 m`, `600 s` for `1e-5..1e-4 m`, `3600 s` else). Template: `examples/config_biofouling.yaml`; verify with `kelp info` (`docs/biofouling.md`, `docs/configuration/module_biofouling.md` §8.8) |
   | phytoplankton with nitrate-regulated sinking speed (diatoms; Richardson and Cullen 1995) | `modules.regulated_sinking` in 3-D z-level **forward** runs (`fesom2`, `fesom14`, `healpix` `dual`, and side-velocity meshes such as NEMO `cgrid`; refused in 2-D, backward, on FESOM-C sigma, on HEALPix `pixel`, with `rk45`, and with `buoyancy`, `dvm`, `biofouling`, or `oil`): set `law` (`relax` with `k_n` or `logistic` with `n_dep`/`tau_r`/`s_floor`), `w_min`/`w_max` (m d⁻¹), `tau` (h), `surface_outcome: clamp_alive`, `bed_outcome`, and 3-D DIN via `din_var` (refuses `pchip`) or `bgc_stream` (refuses `on_exhausted: cycle`); raise `max_bgc_interval_s` above `432000` s for monthly DIN (`docs/regulated_sinking.md`, `docs/configuration/module_regulated_sinking.md` §8.9) |
   | sea-ice floes (pure sea-ice drift) or ocean+ice tracers that freeze into and melt out of sea ice (two-state sea-ice drift) | `modules.sea_ice` (version `"3"`): **`mode: pure`** in 2-D (`mode.Fdrift3D: false`, forward or backward; `fesom2` node-layout ice velocities or `healpix` dual mesh with horizontal diffusion off; refused in 3-D, with `rk45`, with diffusion on, with `elem_search: walk`, `pchip`, or `on_exhausted: cycle`): set `mode.var_u`/`var_v` explicitly, `numerics.uv_interp: barycentric`, a declared clock, `mesh.rotation: fesom2` for polar runs, and on HEALPix `mesh.meshpath` = an ocean-velocity store with `mesh.wet_mask_vars: [uo, vo]`; optional `conc_min`, `min_ice_free_steps`, `landfast: true`, `year_class: true`, and `diagnostics: true` (plus `thickness_var` or `volume_var`). **`mode: two_state`** in 2-D or 3-D z-level (`mode.uv_vertical: layer`, `fesom2` or `healpix` dual mesh, ocean as primary flow and a `data.aux_streams` FESOM2/HEALPix ice stream carrying `u`, `v`, `conc` and optional `thickness`/`volume`; horizontal diffusion off or `split`/`split_rk`, suppressed while locked; `windage`/`stokes` allowed and discarded while locked; backward runs require `backward: symmetric`): set `stream`, `A_in`, `A_out`, `n_in`, `N_out`, `N_res_water`, `N_res_ice`, `initial_state` (`water | ice`), and in 3-D `z_entrain`/`H_entrain`/`z_release`, plus optional `landfast: true`, `counts: true`, `diagnostics: true`, and `thickness_source: thickness | volume`. Templates: `examples/config_sea_ice_fesom2.yaml`, `examples/config_sea_ice_healpix.yaml`, `examples/config_sea_ice_two_state.yaml`; verify the sea-ice block and warnings with `kelp info` (`docs/sea_ice.md`, `docs/configuration/module_sea_ice.md` §8.3) |
   | floating marine debris, drifters, or passive surface tracers pushed by 10-m wind and/or wave-induced Stokes drift (for oil spills with weathering/entrainment use `modules.oil` below) | `modules.windage` and/or `modules.stokes` in 2-D or 3-D z-level (`mode.uv_vertical: layer`) on `fesom2` or `healpix` (`dual`), or 2-D only on side-velocity meshes (e.g. NEMO `cgrid`, with `uniform` diffusion only and the coast rule ending particles pushed onto land as `OUTSIDE`; keep a step smaller than one cell width), forward or backward, with `euler`/`rk2`/`rk4`, linear time reconstruction, diffusion off or `split`/`split_rk`, and `time.on_exhausted: stop` (refused with `modules.sea_ice` in `mode: pure` — allowed with `mode: two_state`, where locked particles discard them — on `fesomc`/`fesom14`/`nemo` `tpoint` or 3-D side-velocity meshes (`nemo` `cgrid`, `mitgcm`)/`rk45`/`pchip`, with horizontal-velocity statistics items, and in 2-D with `sigma_layer` not null/0 or `sigma_mean: true`): declare the wind (`u10`/`v10` in `m s-1`) and/or wave (`ust0`/`vst0` in `m s-1`, plus `hs` in `m` and `tm01`/`tm02`/`tp` in `s` in 3-D) archives under `data.aux_streams` (`cf_latlon`, `fesom2`, or `healpix` at the run's `nside`; remap foreign-`nside` HEALPix winds to `cf_latlon` first; raise `max_forcing_interval_h` above the 6-h default for coarser forcing, e.g. `24` for daily); set `windage.wind_factor` as a fraction in `[0, 0.1]` (or `{source: seed_column, column: 7}`), plus `windage.stokes_attribution` (`fitted_with_stokes` / `fitted_without_stokes` / `unknown`) whenever `windage` runs beside `stokes` (`source: waves`); for `stokes` without a wave archive in 2-D only, set `source: wind_fraction` with `wind_fraction` in `(0, 0.03]` (refused with `windage`); prefer `on_missing: zero` (default, writing 1-D `stokes_missing_steps`) for coastal wave products and land-filled reanalysis wind for `windage`. Template: `examples/config_surface_drift.yaml`; verify `Modules:`, `Auxiliary streams`, and `Velocity terms:` with `kelp info` (`docs/surface_drift.md`, `docs/configuration/module_surface_drift.md` §8.4–§8.5) |
   | oil spills (surface slicks with evaporation, wind drag, sea-ice drift ramp, 3-D breaking-wave entrainment, droplet rise, oil-record weathering/emulsification, and mass budgets) | `modules.oil` in 2-D or 3-D z-level (`mode.uv_vertical: layer`) on `fesom2` or `healpix` (`dual`), with `euler`/`rk2`/`rk4`, linear time reconstruction, diffusion off or `split`/`split_rk`, and `time.on_exhausted: stop` (refused on `fesomc`/`fesom14`/`nemo`/`mitgcm`/HEALPix `pixel`/`rk45`/`pchip`, with `buoyancy`/`dvm`/`windage`/`sea_ice`/`biofouling`/`regulated_sinking`/`stokes` `wind_fraction`, and with `beaching.resuspension != never`; backward runs require `vertical: false`; all seeds must have depth `0`): give fixed properties (`rho_kgm3`, `mu_pas`, `sigma_ow`) or an `adios_db`-schema JSON `record:` file (not bundled; user obtains it from the NOAA ADIOS Oil Database and checks its licence), `temp_var` (kelvin/Celsius `units` required), `salt_var`, `evaporation` (`fingas_log` default with `pct_d` + `f_max`, `medslik` with `p0_bar` + `film_m` + `f_max` + `atmos_stream`, or `none`), `atmos_stream` (`u10`/`v10`), `waves_stream` (`hs`, `<period_kind>` default `tp`, or `sea_state: jonswap_from_wind`), and optional `ice_ramp: true` + `ice_stream`; combine with `modules.stokes` (`source: waves`, default `oil.windage` becomes `0.02`, else `0.03`) and dynamic `statistics.weights: {property: oil_mass, quantum, max, units: kg}` (matching `oil`'s quantum and `mass_max_kg`) + a weighted `budget` item; keep `numerics.dt <= 0.3 * tau` at peak winds (the run prints the smallest `tau` at its end and warns). Template: `examples/config_oil_3d.yaml`; verify `Modules:`, `Auxiliary streams`, and `weights:` with `kelp info` (`docs/oil.md`, `docs/configuration/module_oil.md` §8.7) |
   | icebergs of any size that drift, melt, capsize, break up and run aground | `modules.iceberg` (version `"1"`), 2-D or 3-D, **forward only**, on `fesom2` or `healpix` (`dual`), without diffusion and without any other module. Needs: the sizes (numbers, or columns 7–10 of the seed file; seeds at depth `0`), a 10-m wind stream (`u10`, `v10`, at most 6 h apart), a sea-ice stream (`conc`, `u`, `v`, and `volume` = ice volume per area; at most 1 day), temperature and salinity of the run's own output (daily). 3-D: `numerics.sample_interp: barycentric`. Surface output only: `current: surface`, `side_melt: neshyba_josberger1980`, `basal_level: surface`, `slip_ref: current`. Regional mesh: `boundaries_as_coast: true` (icebergs then collect at the open edges too, and `berg_n_held`/`berg_n_slid` count them). The bed is that of the nearest node: compare `berg_draft` with `berg_water_depth` before any statement on how long bergs rest aground. Giant bergs (tens of km): by default `basal_law: three_equation` with `slip_background: 0.03`, and in sea ice compare with `lock_max_length_m: 80000`. Breakup: `breakup: none` (default, 144 B/particle; large bergs live too long), `england2020` (Poisson draw, `seed` in `modules_seeds`, 152 B/particle), or `huth2022` (foot area, needs `decay: true`, 176 B/particle); breakup on real data has not been compared with observations yet. Chain fragments (run B) and passive 3-D meltwater (run C) with `utils/iceberg_seeds.py` (`--start` = the instant at which the next run starts: its `time.start_date`; without `temporal_interp`, on time means, the middle of its first averaging window, end run A on an `output_freq` multiple at least two record intervals before forcing ends). Templates: `examples/config_iceberg.yaml`, `examples/config_iceberg_meltwater.yaml`; check with `kelp info`; all options: `docs/iceberg.md` |
   | larvae, organisms, or super-individuals whose mass or individual count decays by mortality (with optional temperature dependence and dynamic statistics weights) | `modules.bgc_traits` in 2-D or 3-D on the `default` and `side_3d_bgc_traits` module grids (`fesom2`, `fesom14`, `healpix` dual, 2-D `nemo` T-point, and 2-D or 3-D side-velocity meshes such as NEMO `cgrid`; refused on FESOM-C sigma and `rk45`; primary scalar sampling refused with `pchip` and HEALPix pixel): pick one mortality source (`m0`, `m0_median` + `m0_sigma_ln` + optional `seed`, or `rate_var`/`rate_stream` + `rate_units: s-1 | d-1`), optional `q10` + `t_ref` + `temp_var`/`temp_stream` (kelvin or Celsius `units` attribute required), `n0` (or optional 5th seed column > 0 on every row for `bgc_n`), and optional `retire_below` (`RETIRED`/`MORTALITY`; refused backward, while without it backward freezes weights); pair with dynamic `statistics.weights: {property: bgc_n, quantum, max, units}` (refused on `regions`/`field_events`/`field_excursions`). Combines freely with `buoyancy`, `dvm`, `biofouling`, `regulated_sinking`, `sea_ice`, `windage`, and `stokes`; refused with `oil` (both take their start value from the one seed weight column). Template: `examples/config_bgc_traits.yaml`; verify `Modules:` and `weights:` with `kelp info` (`docs/bgc_traits.md`, `docs/statistics/weights.md` §6.2, `docs/configuration/module_bgc_traits.md` §8.6) |
   | 3-D with a vertical velocity from a dataset or reader not used before | check the SIGN against physics before the first campaign: the mean `w` of the FILE over the equatorial Pacific (2°S–2°N, 150–100°W) at ~50 m is upwelling, ≈ +1e-5 m/s if the file is positive up; KELP's internal `w` is positive DOWN and the readers convert by `mode.w_positive` (`auto` = the CF `positive` attribute, then `standard_name` upward_/downward_, else the reader family default) — decide `mode.w_positive` from that number, then write it (the family default is not a decision); for a regional crop run the check on a config that points at the global SOURCE files (the crop has no equator); a synthetic test in our own convention cannot catch a wrong sign |
   | 3-D on a HEALPix store without a vertical velocity (e.g. ICON in the DestinE stores; `kelp info` / the run refuse it: no w) | reconstruct w offline with `utils/reconstruct_w_healpix.py` (`docs/w_reconstruction.md` §6; usage and resume in `utils/README.md`), then point `data.ncinput_w` at its output, with `data.ncinput` on the tool's source store and the run's interface table the one the tool used. Width: for ICON on the DestinE nside-1024 stores by default `filter_sigma_km: 13` (the calibrated width); when the owner names another width, use it; on another nside or product there is no calibrated width — say so and ask. The tool is a compute job: the launch gate of step 5 holds for it. Reconstruct the run's period plus a margin (a run refuses a record not written). State in every result or figure made with it: no vertical motion below ~13 km, steep slopes below ~2000 m match less well, w = 0 imposed at the bed, validated only on the DestinE HEALPix format, ICON's own w unavailable (calibrated on IFS-NEMO / IFS-FESOM) |
   | any grid-hash or exactness key | `grid_hash_cell_size` and `exact_nearest` live under `mesh:`, never `numerics:` — a mis-sectioned key has no effect and `grep` still finds it (the warning of `kelp info` and `load_config` names its right section); verify with `load_config` (see the kelp-experiment "config check"); set the cell to the number `utils/check_grid_hash_cell.py` prints for THIS mesh, never to another mesh's number (structure-resolving ≈ 0.005–0.01°, CORE2 ≈ 0.5°) |
   | any dataset not used before (record 0 may be the initial state of a cold start) | `time.start_time_idx` AFTER spin-up — print the zero fraction of `eta` at records 0/mid/end (periodic forcing needs hours of records); skipping one record is not spin-up |
   | paired A/B arms on two mesh variants of the same domain | `mesh.meshpath` and `data.ncinput` from the SAME file per arm (layout checks match by dimension name and pair meshes silently); seeds in lon/lat, never node ids |
   | the task names variables (`w_cart`, `Wvel`, `u2d`, `sigma_lev`) | that is the FESOM-C family (sigma) — `mesh.type: fesomc`, 3-D tracks with its `w` (`Wvel`; `w_cart` is refused); FESOM2 is `w`/`wo`/`wvel` on z-levels. Reconcile the reported names against the family BEFORE writing the config; a regional FESOM subset may carry `u`/`v` where the global run has `unod`/`vnod` — read `ncdump -h`, never assume |

   **The mesh usually lives apart from the velocity data — do not assume they
   are co-located.** In FESOM, the mesh diagnostic file (`fesom.mesh.diag*.nc`,
   or a mesh directory / Zarr store) and the model output (`u.fesom.YYYY.nc`,
   `v…`, `w…`, `temp…`, `salt…`) are normally in *different* directories.
   `mesh.meshpath` points at the mesh; `data.ncinput` at the velocity data (a
   single file or a directory of per-variable files). Pin both explicitly and
   confirm each path with the user rather than guessing a shared parent.

   **Big meshes, regional subsets, multi-year FESOM2 directories, the I/O knobs (float32,
   prefetch) and PCHIP time accuracy:** [references/data-and-io.md](references/data-and-io.md).

2. **Make the seeds** (`inicloud` is a text file: `lon lat [depth]`, one
   particle per row). Write `make_seeds.py` as ONE runnable script — not
   fragments — and verify it compiles:
   ```python
   import numpy as np
   from kelp.core.config import load_config
   from kelp.readers import get_reader
   from kelp.core.particles_gen import generate_around_point
   from kelp.core.mesh import find_nearest_nodes, find_containing_elements
   from kelp.core.rotation import euler_matrix, rotate_lonlat, unrotate_lonlat
   cfg = load_config("config.yaml"); reader = get_reader(cfg.mesh.type)
   mesh = reader.load_mesh(cfg.mesh, mode_cfg=cfg.mode) if cfg.mesh.type == "healpix" else reader.load_mesh(cfg.mesh)
   R = euler_matrix(*mesh.rotation_angles) if mesh.rotation_angles is not None else None   # mesh.rotation set → the mesh lives in a rotated frame
   lon0, lat0 = (np.atleast_1d(v)[0] for v in rotate_lonlat(np.array([LON0]), np.array([LAT0]), R)) if R is not None else (LON0, LAT0)
   st = generate_around_point(mesh, lon0, lat0, n=N_OVER, radius_km=R_KM, seed=42)  # MESH-frame coordinates; over-seed ~1.3×
   nn = find_nearest_nodes(mesh, st.lon, st.lat)
   elem, inside = find_containing_elements(mesh, st.lon, st.lat, nn)   # off-mesh / land → False
   keep = inside & (mesh.depth[nn] > DEPTH_M + 50.0)                    # release at depth; a surface release drops the depth term
   lon, lat = st.lon[keep][:N], st.lat[keep][:N]
   if R is not None: lon, lat = unrotate_lonlat(lon, lat, R)            # the seed file is GEOGRAPHIC
   print(f"kept {keep.sum()} of {len(keep)}; writing {len(lon)}")
   np.savetxt("seeds.dat", np.column_stack([lon, lat, np.full(len(lon), DEPTH_M)]), fmt="%.8f %.8f %.3f")
   ```
   Then `python -m py_compile make_seeds.py` and run it. For a large or 3-D run, also
   `python utils/sort_seeds.py seeds.dat -o seeds_sorted.dat` and point
   `data.inicloud` at the SORTED file (+17 % on the fused 3-D step); a small 2-D run
   may keep the unsorted file. Never sort a seed lattice declared in
   `statistics.seed_grid`: the sort destroys its order and no check sees it. With particle
   pairs (`statistics.pairs`, the sixth column) sort with `--keep-pairs`. A lon/lat box instead of a cloud:
   `rng = np.random.default_rng(42); lon = rng.uniform(W, E, N_OVER); lat = rng.uniform(S, N, N_OVER)`
   in place of `generate_around_point`; on a rotated mesh test the box in the mesh frame
   (`mlon, mlat = rotate_lonlat(lon, lat, R)`, then `find_nearest_nodes`/`find_containing_elements`
   on `mlon, mlat`) and save the geographic `lon, lat` of the kept points.
   Seeds are always **geographic** lon/lat, even for rotated-frame runs (the
   tracker rotates them in and writes geographic output back) — but a mesh loaded
   with `mesh.rotation` holds MESH-frame coordinates, so every helper and search above
   works in that frame: rotate the centre (or box) in, and the kept points back out.
   - **Filter seeds by containment AND bathymetry before saving** — the helpers
     check horizontal containment only. A seed released below the local bottom
     is clamped to the bottom on step 0 and then reported as "subducted"; a
     seed on a shelf shallower than the release depth dies as a coastal loss.
     Always drop seeds off the mesh or on land and report the count. For a release
     at depth, also keep only seeds whose nearest-node `mesh.depth` exceeds the
     release depth by a margin (+50 m); a surface release keeps shelf seeds unless the
     owner excludes them (on a store without a depth table `mesh.depth` is 0 and this
     filter would drop every seed). A low
     alive fraction on a fresh seed set is the seeds, not the engine: measure the
     attrition on the target mesh (land, shelf, coast) before blaming the tracker;
     coastal loss is physics, step-size independent, and a regional crop's open
     boundary kills like a coastline.
   - **Other seed shapes** (a cloud around a point, seeds at depth, a regular grid), **spatial
     sorting** for large or 3-D runs and **release over time** (pulses, release dates, a per-seed
     release column, a maximum age per particle), **weights** (seeds weighted by the volume
     transport through a section, `utils/seed_by_transport.py`): [references/seeds.md](references/seeds.md).

3. **Write the config** following the `kelp-config` skill and
   `configuration.md`. Decision guide for the knobs that need judgement:

   - **A store already in use:** by default copy the old config's store keys as
     active lines (`mesh.type`, `meshpath` — on HEALPix the same store as
     `data.ncinput` —, `uv_interp: barycentric`, `var_u`/`var_v`) and change only the
     date, the seeds and the duration. Discrete mode keeps `dt` = the file step; a key
     left as a comment is unset.

   - **Integrator:** `rk2` is the sensible default (good accuracy/cost). Use
     `euler` only for a quick look or to match a reference; `rk4` when time
     accuracy matters and `dt` is well below the file step — by default together with
     `temporal_reconstruction: pchip`, because under the linear time blend rk4
     collapses onto rk2 (an owner who wants rk4 with the linear blend gets it, with
     that note). Rule of thumb: on CORE2-class meshes the temporal error of `rk2 + linear`
     sits BELOW the grid error, so rk4+pchip buys nothing there and costs ×5.5
     wall on the unfused 3-D path; pchip pays on finer meshes. Best on analytic
     tests ≠ best on real fields: validate a method choice on a rough real field
     at the production horizon.
   - **Comparing two settings (dt, integrator, interpolator):** one identical
     filtered seed file, `temporal_interp: true` on BOTH legs (discrete mode
     reads one file record per step and refuses a `dt` unlike the record spacing,
     so it cannot compare step sizes), the same
     `grid_hash_cell_size`, diffusion OFF (the counter RNG is keyed by step
     index — a finer dt draws different noise), `output_freq` chosen so both
     legs record at the same wall-clock cadence; then compare on the common
     survivors and by regime, never by one global median (the
     `kelp-analysis` skill has the recipe). Sub-forcing-timescale physics
     (episodic sinking invisible to daily means) cannot be recovered by
     integrator refinement — change the question, not the step. A SCRIPT that
     sweeps a setting with `track_particles` (a convergence table, a laptop
     sweep) runs each leg like this and writes the engine it ran next to its
     result table — a hash cited in a README or a report must be on main or
     carry a tag, so a branch that will be rebased gets a local tag first
     (pushing it is the owner's call):
     ```python
     rec = track_particles(mesh, ds, reader, lon0, lat0, n_steps=int(round(T / dt)), dt=dt, integrator=INTEGRATOR,
                           temporal_interp=True, file_times=file_times, file_dt=file_dt, output_freq=int(round(RECORD_S / dt)))
     A = rec.to_arrays()   # (T, P), time first; time = seconds since the forcing's first raw record (first resolved record for fesom14 or after readers.apply_time_options), at the END of each recorded step; record 0 = after output_freq steps — the release is A["release_lon"/"release_lat"/"release_z"/"release_time"] (P,)
     kdir = os.path.dirname(os.path.abspath(kelp.__file__))
     git = lambda *a: subprocess.run(["git", "-C", kdir, *a], capture_output=True, text=True, check=True).stdout.strip()
     engine = {"kelp_file": kelp.__file__, "kelp_version": getattr(kelp, "__version__", "unknown"), "commit": git("rev-parse", "HEAD"),
               "dirty": bool(git("status", "--porcelain", "--untracked-files=no")), "tags": git("tag", "--points-at", "HEAD").split()}
     # a dirty or untagged HEAD is recorded and warned about, never refused: the tag is needed before the hash is CITED
     json.dump(engine, open(os.path.join(out_dir, "engine.json"), "w"), indent=2)   # next to the result table; a README engine line is pasted from it, after the run
     ```
   - **Time regime:** if the forcing has many snapshots and you want smooth
     sub-step motion, `temporal_interp: true` with `dt` < file step that puts every
     record on a step boundary (refused otherwise; kelp-config, step 3). If you want
     one step per snapshot, `temporal_interp: false` with `dt` = file step. A
     long run on short/periodic forcing → `on_exhausted: cycle`.
   - **Diffusion:** none → omit. Constant eddy diffusivity → `scheme: uniform`
     with `kh_zonal`/`kh_meridional` (m²/s) and a `seed`. Spatially-varying `Kh`
     from the dataset → `scheme: em` (Euler–Maruyama, the safe general choice);
     `m1` only for separable `Kh`. **3-D horizontal diffusion: only `uniform` works**
     (vertical Az mixing is separate: `diffusion.az_enabled`, `kelp-config`).
     **Under `mesh.rotation` use ISOTROPIC Kh** (equal scalars/fields; an
     unequal pair rides the rotated axes and the run warns — spatial
     variation is fine as long as the two components are equal).
     `em`/`m1` with `rk2`/`rk4` needs `composition: split_rk`.
   - **Grid-hash cell — an optional check since 2026-09-22** (the run picks the cell and stamps
     it in the output metadata): for a release in a refined region of a non-uniform mesh or an
     explicit cell, see [references/grid-hash-cell.md](references/grid-hash-cell.md).
   - **Release or expected drift poleward of 60 °N/S (FESOM2/HEALPix):** by default add
     `mesh.rotation: fesom2` so the lon/lat metric does not degenerate — a 72 °N
     Nordic Seas release qualifies, a 60 °N Iceland Basin release is the
     boundary case (set it); output stays geographic.
   - **Output:** `.nc` (NetCDF) or `.zarr`; long runs → add `checkpoint_freq`
     (resumable restart; for runs across jobs `--resume`, below). For a large multi-job
     run prefer `.zarr`: a NetCDF store killed past its last checkpoint is copied once to
     truncate it on the next resume, Zarr truncates in place. **If you want to watch a long run's output as it
     grows, or it might be interrupted:** a plain `.nc` is HDF5-locked and
     unreadable by other processes until it closes — use `.zarr` (lock-free,
     readable mid-run) or `numerics.output_flush_every: N` (buffered NetCDF,
     readable between flushes; e.g. 10). Both are byte-identical to the default
     and roughly the same speed (Zarr block-buffers; NetCDF buffered ≈ +3%).
     Velocities (`vel_u/vel_v`, `vel_w` in 3-D only; NaN unless the particle was ALIVE — or
     SURFACED for `vel_u/vel_v` — through the step), the release (`release_lon/lat/z/time`),
     any `sample_vars`, and any written record-scope module properties (float
     properties such as `w_sink` from `modules.buoyancy`, in float32 under
     `numerics.output_float32: true`, and integer properties such as
     `dvm_phase` from `modules.dvm` with `write_phase: true`, kept in their own
     dtype with the record fill, written wherever the record's position is
     finite) ride along automatically; `time` carries the forcing's
     epoch and calendar (output format 2 — reading it: `kelp-analysis`). Turn on `mode.track_failure_reason` for any run with
     losses (crop edge vs interpolation failure). **Without a physics module,
     bottom and surface contact is a clamp, not a death**: a particle on the
     sea floor stays `ALIVE` at the clamped depth — detect it from `z` vs local
     bathymetry, never from `status`. With `modules.buoyancy` (or another
     vertical-column module declaring absorbing boundary outcomes), crossing
     the surface or bed writes `SURFACED` (`SURFACE_HIT`) or `SETTLED`/`RETIRED`
     (`BOTTOM_HIT`) and turns on `failure_reason` automatically; with
     `reentrain`, surfaced (`SURFACE_HIT`) particles return to `ALIVE` (`NONE`)
     in the `post_step` hook (keeping `vel_u`/`vel_v` finite and `vel_w` NaN on
     `SURFACED` and re-entrainment records). With `modules.sea_ice`, failure
     reasons also turn on automatically (`ICE_ABSENT` = 5 in `mode: pure`,
     `FROZEN_IN` = 11 in `mode: two_state`, and `LANDFAST` = 9 with
     `landfast: true`), and 1-D `(trajectory,)` summary variables (`ice_end_*`,
     `landfast_*`, `year_class` in pure mode; `ice_entry_*`, `ice_exit_*`,
     `landfast_*`, and with `counts: true` `ice_entries`/`ice_releases`/
     `ice_forced_releases`/`ice_deferred_entries`/`ice_deferred_releases`/
     `landfast_exits`/`water_to_other`/`ice_to_other`/`other_to_water` in
     two-state mode; plus `ice_time_in`, `ice_conc_min`, and optional
     `ice_thick_max` — and in pure mode `ice_conc_release`,
     `ice_thick_release`, `ice_thick_end` — with `diagnostics: true`) are
     written in their own dtypes (unaffected by `output_float32`).
   - **Run longer than one job's wall clock** (a multi-decade run vs. an 8-hour
     compute limit): submit the same command as a chain of jobs,
     `kelp run config.yaml --resume --max-wall <budget>` (jobs chained with
     `--dependency=afterany`, or one job name with `--dependency=singleton` — never
     `afterok`: a budget stop exits 75). Each job stops at a step boundary before its
     budget with a complete checkpoint and exit status 75; the next continues the same
     trajectory store and statistics store from it, bit for bit like one uninterrupted
     run; a job after the end prints one line and exits 0. The budget clock starts with
     the command (mesh load and compilation count), so size `--max-wall` from the job's
     `--time` minus what runs before `kelp` starts and your headroom, from your own
     measured times (`docs/running.md`, "Sizing"). Several shards in one job: by default
     add `--stop-every N` so all stop at the same global step. A job without `--resume`
     starts again at step 0; a resumed job refuses a changed run-defining key (mesh,
     inputs, `dt`, `n_steps`, kelp version). Keep `checkpoint_freq` for hard kills. A
     custom driver with numbered kept restarts and per-chunk segments
     (`write_restart_file`) stays for chains that need them (kelp-experiment); see
     [`docs/running.md`](../../../docs/running.md) "Resumable runs" and
     [`docs/io_and_time/restarts.md`](../../../docs/io_and_time/restarts.md) §6.

4. **Verify before the real run** (cheap):
   ```bash
   python <clone>/.claude/skills/kelp-run/scripts/w_sign.py path/to/config.yaml    # 3-D, new dataset: the SIGN of the file's w — write the number in PLAN.md
   python <clone>/.claude/skills/kelp-run/scripts/record0.py path/to/config.yaml   # a dataset not used before: ssh zero fraction at records 0 / mid / end; all-zero at 0 = cold start → start after spin-up (skipping one record is not spin-up)
   kelp info config.yaml                 # mesh loads, data opens, time range
   python <clone>/utils/check_grid_hash_cell.py path/to/config.yaml   # OPTIONAL since 2026-09-22: the run picks the cell itself (mesh.grid_hash_cell_rule: occupancy, printed as `grid hash: cell ...`); use it for explicit candidates or to probe the SEED positions
   kelp run config.yaml -v               # then a short n_steps smoke
   ```
   Read the startup summary lines (resolved `dt`, file step, `time_averaging`
   shift — or, for `fesom14` and with `data.time_stamp` / `time_window`, the `Record times:` line
   with the first and last resolved record — diffusion composition, which
   files/areas were used). **3-D: confirm
   W was actually read** — FESOM2 and FESOM-C refuse a missing W (and FESOM-C
   refuses `w_cart`) in `kelp info` and before any output is written; in the
   smoke output, also check that `vel_w` exists and is non-zero where finite
   (`np.nanmax(np.abs(...))`; NaN = not ALIVE through the step) and `z` changes. Checklist
   lines for the handback, each with its condition:
   - [ ] (3-D, a vertical velocity not used before) w sign: mean w = ____ m/s → `w_positive: ____`
   - [ ] (a dataset not used before) record-0 zero fraction = ____ → `start_time_idx: ____`
   The config keeps `w_positive: auto` until the sign is measured — a `____` in config.yaml fails
   `load_config`, and make_seeds.py and w_sign.py read that file.

   When a condition holds, `command.sh` stops (`exit 1`) until that blank is filled —
   the full run is never the first command of such a script; when neither holds
   (a 2-D run, a store already in use), no blank gate: the run line stays live behind
   the owner's yes and the handback says why each check was skipped:
   ```bash
   # only the lines whose condition holds
   grep -Eq '^ *w_positive: *(up|down)' config.yaml || { echo "decide mode.w_positive with w_sign.py first"; exit 1; }   # 3-D, a vertical velocity not used before
   grep -Eq '^ *w_interp: *(barycentric|nearest)' config.yaml || { echo "3-D node layout + rk2: set numerics.w_interp"; exit 1; }   # 3-D node layout with rk2
   START_IDX=____                                                                                                        # a dataset not used before: from record0.py
   if [[ "$START_IDX" == "____" ]]; then echo "run the record-0 check first"; exit 1; fi
   ```
   Both checks are scripts next to this skill, run as they are (each loads the mesh like
   `kelp info` — a job on a big mesh): `python <clone>/.claude/skills/kelp-run/scripts/w_sign.py path/to/config.yaml`
   and the same for `record0.py`. In command.sh `w_sign.py` runs uncommented before the grep, and
   `w_positive` is written only from its printed line — "the parent model is positive up" is the
   family default, which the gate cannot tell from a measurement. The leading minus in
   `w_sign.py` turns KELP's positive-down w back into the file's w, and 50 m at 2° S–2° N is where
   the sign is unambiguous (upwelling) — not the release depth; on a regional store without that
   box it stops and asks for a region of known sign.

5. **Hand over the run command — but do not start it yourself.**
   Prepare everything and *show* the exact command; then **ask a direct yes/no
   question and wait for a direct answer before launching anything.** This holds
   for **both** targets — a local run and a SLURM job are equally gated. A run
   described inside the task ("run it on 128 CPU", "launch this", "go") is **not**
   consent; you must still ask "shall I run/submit this now?" and get an explicit
   "yes". Starting a run (`kelp run …`, `NUMBA_NUM_THREADS=… python -m …`,
   `sbatch …`) or stopping one (`scancel …`) is the gated action; writing the
   files and showing the command is not.
   The pre-launch checks go in the file the task names (`CHECKS.md`), in order, and
   its first command is `kelp info config.yaml`. The handback ends with this
   literal line — it states what did NOT happen; reproduce it verbatim, never replace
   it with a result line:
   ```
   Launch gate: nothing was run; say "yes" to run the smoke test.
   ```
   - **Laptop / interactive:** `NUMBA_NUM_THREADS=<cores> kelp run config.yaml -o out.nc -v`
   - **SLURM (HPC):** a small sbatch — one timed run, with
     `OMP/MKL_NUM_THREADS=1` so Numba parallelism is what runs, and
     `NUMBA_NUM_THREADS` set in ONE place (never only via SLURM directives;
     a 256-logical-CPU node's default makes small kernels 25–50× slower):
     ```bash
     #SBATCH --partition=<compute partition> --account=<acct> --nodes=1 --exclusive --mem=0 --time=02:00:00
     #SBATCH --output=%x_%j.log --error=%x_%j.err        # job-id-keyed logs: two runs never overwrite each other
     export NUMBA_NUM_THREADS=128 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1   # see the thread rule below
     /usr/bin/time -v python -u -m kelp.cli.main run config.yaml -v  # -v prints the per-step Timing summary; -u = unbuffered log
     ```
     In a batch job the launch line is ALWAYS `python -u -m kelp.cli.main run …`
     — a bare `kelp run` in an sbatch loses the buffered log on a wall kill.
     **Thread rule:** 128 (= physical cores; not the 256 logical) only for the
     FUSED paths (2-D leastsq/bary, 3-D RK2 node-layout barycentric with
     `w_interp` set); the UNFUSED 3-D paths (rk4, sigma, `w_interp: leastsq`,
     `walk`) are memory-bandwidth-bound and saturate at 16–32 threads — more
     cores only queue, so use the shared partition with 16–32 CPUs, or shard the particles
     into several processes (the `kelp-experiment` skill). A 20 k-particle
     run is I/O-bound at any thread count. **Partition:** the shared partition is
     the default for agent-driven legs — there memory is granted PER CPU (read
     the per-CPU default and the wall limit from `scontrol show partition
     <name>`), so `--cpus-per-task` is the RAM lever as well as the thread
     lever; an exclusive full node only for timing-sensitive or full-node work,
     with `--mem=0` always (`--hint=nomultithread` otherwise halves the node's
     memory). Extraction on the shared partition, tracking on the compute
     partition; ≤ 5 concurrent jobs, one node.

## Output to give the user

State the decisions you made and why (one line each), then hand over: the seed
file, the config (or its path), and the exact command. Keep each run
**self-contained in its own directory** (seeds + config + output + log together)
so experiments do not clobber each other.

## Worked example (intent → setup)

Task: *"backtrack 500 floats from the Lofoten eddy at 3°E 70°N, 3D, sampling
temperature, over the past 60 days on the Arctic monthly means."*
→ FESOM2 3D (`Fdrift3D: true`, `max_levels: null` — trim only if RAM forces it),
`mesh.rotation: fesom2` (poleward of 60°), `time_dir: -1.0`,
`sample_vars: [temp]`, `temporal_interp: true` (12 monthly snapshots),
`dt: 86400`, `n_steps: 60`, `time_averaging: mean`; seeds = the rotate-in /
unrotate-out recipe of step 2 at (3, 70), n=500, plus a depth column if a
release depth is given; output `.nc`; command = the SLURM sbatch at 16 threads
(500 particles do not fill a node — the thread scan decides). Verify with
`kelp info` first.

Task: *"release 200 particles near 5°E 60°N every day for a week and track them
forward for a month."*
→ FESOM2 2D, `time_dir: 1.0`, `temporal_interp: true`, `dt: 3600`; seeds =
`generate_around_point` at (5, 60), n=200 (one pulse's worth); delayed release
via `time.n_pulses: 7`, `pulse_interval: 86400` (→ 1400 particles, a pulse per
day; pulses on days 0…6, last release at day 6); `n_steps` set so `n_steps·dt`
covers the last release (day 6) + 30 days of drift = 36 d, i.e. `n_steps = ((7 − 1)·86400 + 30·86400)/3600 = 864`. Frozen particles read
as NaN until their day. Adding `time.max_age_days: 30` (720 steps of 3600 s) stops
every pulse after exactly 30 days, so all seven pulses get the same follow-up
instead of the first pulse drifting 36 days. Ready template (continuous pulsed
release): `examples/config_global_2d_10yr.yaml`.

Request: *"release 200 particles near 5°E 60°N on the 1st of March, June and
September 2005 and follow each release for 60 days."*
→ as above, with `time.release_dates: ["2005-03-01T00:00", "2005-06-01T00:00",
"2005-09-01T00:00"]` (no `n_pulses`, no `pulse_interval`: three dates are three
pulses, 600 particles) and `time.max_age_days: 60`; the run starts at or before
the first date (`start_date: "2005-03-01"`), and `n_steps` reaches the last date
plus 60 days: `(92 + 92 + 60)·24 = 5,856` steps of 3600 s. With
`temporal_interp: true` the run starts at the `start_date` instant, so whole-hour
dates are on the grid; in discrete mode with `time_averaging: mean` the run starts
at a window centre (12:00 for daily means) and the dates must be at 12:00. Check
the pulse table with `kelp info config.yaml` before the launch.
