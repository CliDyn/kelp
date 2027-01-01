# Developer notes — built-in physics modules (`modules/`)

> **Covers:** what each module holds, its main trap, and where its notes are.
> **Index:** [README.md](../README.md).
> **Code:** `src/kelp/engine/registry.py:register_module`.

## modules/

- **`modules/__init__.py`** — package docstring for built-in physics modules;
  imports nothing. Notes: [engine.md](../engine.md).
- **`modules/_settings.py`** — checks of configuration values shared by the
  modules (`_is_bool`, `_real`, `_flag`, `_name`, `_choice`, `_unknown`): each
  returns the value or refuses it with the key, the value and what is valid. No
  kernels. A module whose refusal has another text keeps its own function.
- **`modules/buoyancy.py`** — built-in physics module (`Buoyancy`,
  id `32`, version `"1"`): assigns a per-particle settling or rise speed
  `w_sink` (m/s, positive down, written to trajectory output) either once at
  release (`w_sink`: `constant`, `seed_column` column `>= 7`, `uniform`,
  `normal`, or `lognormal`, with optional `reentrain: {tau, depth: [d1, d2]}`
  in `post_step` on 3-D z-level, sigma (FESOM-C, FVCOM) and ROMS meshes, and `resuspend`: lift-off from the bed by the stress of
  currents and waves) or once per step for
  `ALIVE` particles from one of nine published drag laws (`law`, `particle`,
  and primary `temp_var`/`salt_var` or `fixed_water` via `kelp.api.seawater`
  and `data.ts_convention`, with 1-D trajectory counters
  `buoyancy_invalid_ts_steps` and `buoyancy_layer_cross_steps` in runs that sample the
  water), applying `w_sink * time_dir` plus surface (`clamp_alive` /
  `to_surfaced`) and bed (`clamp_alive` / `to_settled` / `to_retired`) outcomes
  inside the vertical column step; imports only `kelp.api`, NumPy, and the
  standard library; kernels enrolled in `tests/test_physics_ast.py`. Trap:
  `w_sink` is positive down in m/s (negative values rise), `to_surfaced` is
  refused when `z_levels[0] != 0`, absorbing outcomes and `reentrain` cannot
  run backward, `reentrain` requires `to_surfaced` (and `|dt| ≪ tau` to limit
  residence bias), settling laws require a 3-D run (refused with
  `reentrain`, and sampled water refuses PCHIP / HEALPix pixel),
  and the `|w_sink| > 0.1 m/s` notice is a Python `UserWarning` on stderr
  rather than a line of `plan.lines`. Notes: [engine.md](../engine.md); user
  reference [../buoyancy.md](../../buoyancy.md), [../configuration/module_buoyancy.md](../../configuration/module_buoyancy.md) §8.1.
- **`modules/dvm.py`** — built-in physics module (`DielMigration`, id `33`,
  version `"1"`): moves active particles towards a target depth band using the
  capped band velocity with `GAMMA = 1 - 2^-51` inside the vertical column step
  (`solar_switch`, `isolume` with clear-sky `solar` light or auxiliary-stream
  `swr`/`par0` light and `constant` or chlorophyll `chl` attenuation, or
  `fixed_band`) in 3-D on z-levels, sigma layers (FESOM-C, FVCOM) and ROMS layers; stateless except for
  the optional `solar_switch` diagnostic `dvm_phase` (`write_phase: true`,
  `uint8`, `restart=False`, set via `update_state`), sums with `buoyancy` in
  each sub-step, imports only `kelp.api`, NumPy, and the standard library, and
  kernels are enrolled in `tests/test_physics_ast.py`. Trap: refused in 2-D and
  backward runs; solar rules refuse axes without a calendar epoch or with an
  unmapped calendar; light streams require cadence `<= 3 h` (warning `> 1 h`)
  and matching units (no conversion); `N_sub` layer-crossing `"set"` guards use
  the thinnest full wet layer across the whole column (shard-invariant, so thin
  surface layers raise `N_sub` even for deep bands; on sigma meshes the smallest
  `|Δσ|` times the median wet depth, or with `mesh.sigma_nodes` the median over wet nodes of each node's thinnest layer, so columns much shallower than the median
  can cross more than half a sigma layer per sub-step). Notes:
  [engine.md](../engine.md); user reference [../configuration/module_dvm.md](../../configuration/module_dvm.md) §8.2,
  [../aux_streams.md](../../aux_streams.md).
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
  holds 16 functions on shared helpers so every kernel writes only its declared
  properties; every sea-ice run needs a time axis with a calendar epoch; in
  `mode: two_state`, `thickness_source: volume` divides by `max(A, 0.001)` and
  `windage`/`stokes` are allowed (discarded while locked). Notes:
  [engine.md](../engine.md); user guide [../sea_ice.md](../../sea_ice.md),
  [../configuration/module_sea_ice.md](../../configuration/module_sea_ice.md) §8.3.
- **`modules/windage.py`** — built-in physics module (`Windage`, id `35`,
  version `"1"`): horizontal air drag `time_dir · alpha · w(d) · (U10 - u_rel)`
  added at every RK stage (`velocity_add`) from a `data.aux_streams` 10-m wind
  stream (`u10`/`v10`, `m s-1`, `active_stage`, by default a warning above `6 h` between records).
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
  Notes: [engine.md](../engine.md); user guide [../surface_drift.md](../../surface_drift.md),
  [../configuration/module_surface_drift.md](../../configuration/module_surface_drift.md) §8.4.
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
  in `mode: pure`, allowed with `mode: two_state` (discarded while locked). Notes: [engine.md](../engine.md);
  user guide [../surface_drift.md](../../surface_drift.md),
  [../configuration/module_surface_drift.md](../../configuration/module_surface_drift.md) §8.5.
- **`modules/oil.py`** — built-in physics module (`Oil`, id `37`,
  version `"1"`, `PATH_KEYS = ("record",)`): surface oil slicks (`SURFACED` /
  `SURFACE_HIT` at `z = 0`) with Fingas, MEDSLIK, or seven-fraction
  boiling-point evaporation (`evaporation: fractions`, `oil_c1` to `oil_c7`,
  `film_m`, `slick_diam_m`, `write_fractions`, +56 B/particle, composition-based
  density), exact integer-quanta mass budgets (`oil_mass`, `oil_mass_evap`,
  `int64` `oil_q0`), slick wind drag (`velocity_add`), optional per-stage
  sea-ice drift ramp (`vel_lock_kind="field"`), 3-D breaking-wave entrainment
  (`post_step`) into buoyant droplets (`ALIVE`, diameter `oil_d`, Tkalich or
  Johansen rise in the vertical column step), nine trajectory-scope `int32`
  counters, and optional oil-record weathering and emulsification (`oil_y`,
  `oil_rho`, `oil_mu`). Refuses non-zero release depths,
  `beaching.resuspension != "never"`, backward runs with `vertical: true`, and
  incompatible partners (`buoyancy`, `dvm`, `windage`, `sea_ice`, `biofouling`,
  `regulated_sinking`, `iceberg`, `bgc_traits`, `stokes` with `wind_fraction`). Pairs with
  dynamic `statistics.weights: {property: oil_mass, quantum, max, units: kg}`.
  Notes: [engine.md](../engine.md); user guide [../oil.md](../../oil.md),
  [../configuration/module_oil.md](../../configuration/module_oil.md) §8.7.
- **`modules/oil_record.py`** — host-side JSON reader for `adios_db`-schema oil
  records (`OilRecord`, `Fractions`, `read_record`, `derive`,
  `record_fractions`, `UNIT_FACTORS`): derives linear density and exponential
  viscosity fits, 15 degC properties, interfacial tension, `y_max`, `f_bull`,
  pour point, optional `%D` at 180 degC (mass-fraction cuts only), and optional
  seven equal-width boiling fractions plus residue (`record_fractions`, mass- or
  volume-fraction cuts; lazily imports `RESIDUE_DENSITY` and `fraction_density`
  from `kelp.modules.oil`) using only the standard library and NumPy (not
  enrolled in `PHYSICS_MODULES`). Notes: [engine.md](../engine.md); user guide
  [../oil/records.md](../../oil/records.md) §2.6.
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
  (`statistics.weights.property: bgc_n`). Notes: [engine.md](../engine.md); user
  guide [../bgc_traits.md](../../bgc_traits.md),
  [../configuration/module_bgc_traits.md](../../configuration/module_bgc_traits.md) §8.6.
- **`modules/biofouling.py`** — built-in physics module (`Biofouling`, id `39`,
  version `"2"`): algal biofouling of spherical microplastics (Kooi et al.
  2017; Lobelle et al. 2021; Fischer et al. 2022) in 3-D forward runs on z-levels, sigma layers (FESOM-C, FVCOM) and ROMS layers.
  Updates `bf_a` (`m-2`), `bf_r_tot` (`m`), `bf_rho_tot` (`kg m-3`), and
  `bf_w` (`m s-1`, positive down) once per step via exponential sub-steps
  (`const_int.n_ode`, `ops.fori_loop`, `phi1`, held rule at `z <= z_top` for
  rising particles, decay only in a step that starts on the bed (`on_bed`), `kelp.api.seawater`
  with `dietrich1982`/`stokes`/`cheng2009`), writes 1-D `int32` trajectory counters `bf_invalid_ts_steps`,
  `bf_invalid_bgc_steps`, `bf_layer_cross_steps` + `leg_summary`, enforces
  3-D fields (`field_has_depth`) and warns above 5 days (default) between BGC records and on outer
  steps above 120 / 600 / 3600 s by `r_pl`, and declares
  `reads_ts_convention() = True`. Trap: exclusive vertical writer (refused
  with `oil`, `buoyancy`, `dvm`, `regulated_sinking`, `iceberg`), `surface_outcome` must
  be `clamp_alive`, `n_ode > 2**31` refused, backward runs refused. Notes:
  [engine.md](../engine.md); user guide [../biofouling.md](../../biofouling.md),
  [../configuration/module_biofouling.md](../../configuration/module_biofouling.md) §8.8.
- **`modules/regulated_sinking.py`** — built-in physics module
  (`RegulatedSinking`, id `40`, version `"1"`): nutrient-regulated sinking of
  phytoplankton cells (`relax` and `logistic` laws; Richardson and Cullen
  1995) in 3-D forward runs on z-levels, sigma layers (FESOM-C, FVCOM) and ROMS layers. Advances `rs_s` (`[0, 1]`) and `rs_w`
  (`m s-1`, positive down) once per step from 3-D DIN (`din_var` or
  `bgc_stream`, by default a warning above 5 days between records, `field_has_depth`), writes 1-D
  `int32` trajectory counters `rs_invalid_din_steps` and
  `rs_layer_cross_steps` + `leg_summary`, and emits layer-crossing guards from
  `max(|w_min|, |w_max|)`. Trap: exclusive vertical writer (refused with `oil`,
  `buoyancy`, `dvm`, `biofouling`, `iceberg`), `surface_outcome` must be `clamp_alive`,
  keys of the other law refused, backward runs refused, `w_min`/`w_max` are
  configured in `m d-1` and `tau`/`tau_r` in `h`. Notes:
  [engine.md](../engine.md); user guide
  [../regulated_sinking.md](../../regulated_sinking.md),
  [../configuration/module_regulated_sinking.md](../../configuration/module_regulated_sinking.md) §8.9.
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
  other physics module), forward only, on `fesom2`, `fesom14`, `fesomc`, `fvcom`, `healpix` `dual` and the
  meshes with velocities on the cell sides (including 3-D on ROMS and sigma layers).
  Companion tool `utils/iceberg_seeds.py` turns stores into fragment and
  meltwater seed files. Notes: [engine.md](../engine.md); user guide
  [../iceberg.md](../../iceberg.md), [../configuration/module_iceberg.md](../../configuration/module_iceberg.md) §8.10.
- **`modules/tides.py`** — built-in physics module (`Tides`, id `42`, version `"1"`): the tidal current of an atlas
  (`harmonics()`, `engine/harmonics.py`) added at every stage (`velocity_add`), the counter `tides_missing_steps`
  (`update_state`) and in 3-D the vertical speed that keeps the share of the depth (`vertical_velocity`); `fesom2` only.
  Notes: [../engine/module_tides.md](../engine/module_tides.md); user guide [../../tides.md](../../tides.md).
