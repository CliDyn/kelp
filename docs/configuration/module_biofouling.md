# Configuration: `modules.biofouling`

> **Covers:** algae that grow on microplastic spheres.
> **Index of the guide:** [configuration.md](../configuration.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/modules/biofouling.py:Biofouling`.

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
| `algae_units` | — | `null` | `mmol_m3` (`1`) or `mol_m3` (`1e3`); overrides the `units` attribute for both `algae` and `npp_denom`. Recognised attributes: `mmol/m3`, `mmol m-3`, `mmol m**-3`, `mmol m^-3` and the same with `mol`. |
| `npp_units` | — | `null` | `mmol_m3_d`, `mmol_m3_s`, `mol_m3_s`, `mol_m3_d`, or (`basis: carbon` only) `mgC_m3_d`; ignored with `growth: none`. Recognised attributes: `mmol/m3/s`, `mmol m-3 s-1`, `mmol m**-3 s**-1`, the same with `mol`, and `molC/m3/s`. |
| `temp_var`, `salt_var` | — | `temp`, `salt` | Non-empty primary dataset variable names (`temp_var` requires kelvin or Celsius `units`; `salt_var` in kg/kg is refused; follows `data.ts_convention`). |
| `guard` | `{layer_fraction: 0.5}` | `{layer_fraction: 0.5}` | Optional mapping with `w_max` (finite `> 0` `m s-1`, optional) and `layer_fraction` (finite in `(0, 1]`). |
| `surface_outcome` | — | *(required)* | `clamp_alive` only (`to_surfaced` is refused). On the base of an ice shelf algae grow too fast: [ice_shelves.md](../vertical/ice_shelves.md) §6.5. |
| `bed_outcome` | — | *(required)* | `clamp_alive` (stays `ALIVE` on the bed, only loses biofilm there, and rises when it is lighter than the water), `to_settled`, or `to_retired`. |
| `max_bgc_interval_s` | s | `432000.0` | Finite `> 0`. The run warns where BGC records are further apart (plus `60 s`, on the unshifted source stamps; [biofouling.md](../biofouling.md) §5.3). |

- **Scope, incompatibilities, and output:**
  - **3-D forward runs on z-levels or the layers of `roms` only** (`fesom2`, `fesom14`, `healpix` `dual`,
    and C-grid meshes `mesh.nemo_grid: cgrid`, `mesh.type: mitgcm` / `oceananigans` / `mom6` / `icon` / `roms` / `lonlat_centre`, row `side_3d_biofouling` (ROMS: `side_terrain`),
    [cgrid_modules.md](../cgrid_modules.md); `euler`/`rk2`/`rk4`; `temporal_reconstruction: linear`).
    Refused in 2-D, on sigma meshes (`fesomc`, `fvcom`), on HEALPix `pixel`, with `rk45`, with
    `pchip`, and in backward runs (`BackwardPolicy.REFUSE`). Every field
    must have a vertical dimension (2-D and `cf_latlon` stream fields are
    refused). On a stream list role, members must share one `units` attribute
    unless overridden by `data.aux_streams.<name>.variables.<role>.units`
    (checked even when `algae_units` or `npp_units` is set).
  - Refused with `modules.oil` (rule `oil_biofouling`, regardless of
    `oil.vertical`) and with any other writer of `velocity.vertical`
    (`buoyancy`, `dvm`, `regulated_sinking`; rule `vertical_biofouling`).
    Refused with `iceberg`, as every module. Allowed with `bgc_traits`,
    `windage`, `stokes` and `sea_ice` with `mode: two_state`.
  - Declares `reads_ts_convention() = True`: setting `data.ts_convention:
    teos10` writes `biofouling_ts_convention = "teos10"` and records `teos10`
    in the resume run record and statistics compatibility record.
  - Emits an outer-step warning (`OuterGuard("biofilm-depth coupling", ...)`)
    when `|numerics.dt|` exceeds `120 s` (`r_pl > 1e-4 m`), `600 s`
    (`1e-5 < r_pl <= 1e-4 m`), or `3600 s` (`r_pl <= 1e-5 m`), and with
    `guard.w_max` a layer-crossing warning ([biofouling.md](../biofouling.md) §4.3).
  - Writes record-scope `float64` properties `bf_a`, `bf_r_tot`,
    `bf_rho_tot`, `bf_w` (`float32` under `output_float32: true`) and 1-D
    `(trajectory,)` `int32` counters `bf_invalid_ts_steps`,
    `bf_invalid_bgc_steps`, `bf_layer_cross_steps` (unaffected by
    `output_float32`, printed as cumulative totals at leg end, persisted in
    restarts; 44 B per particle). Global attributes carry the `biofouling_`
    prefix ([biofouling.md](../biofouling.md) §9).
- **Tests:** `tests/test_biofouling_kernels.py`,
  `tests/test_biofouling_config.py`, `tests/test_pair_rules_vertical.py`,
  `tests/test_const_int_input.py`, `tests/test_primary_cadence.py`,
  `tests/test_field_has_depth.py`, `tests/test_biofouling_runs.py`, and
  `tests/test_physics_ast.py`.
