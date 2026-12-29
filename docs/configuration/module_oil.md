# Configuration: `modules.oil`

> **Covers:** drift, weathering and entrainment of oil.
> **Index of the guide:** [configuration.md](../configuration.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/modules/oil.py:Oil`, `src/kelp/modules/oil_record.py:read_record`.

### 8.7 `modules.oil` — oil spill drift, weathering, and wave entrainment

`oil` (`kelp.modules.oil`, built-in module id `37`, version `"1"`) models oil
parcels released at the sea surface (`z = 0`, status `SURFACED` /
`SURFACE_HIT`) that evaporate (Fingas logarithmic law, MEDSLIK wind-driven law,
or seven boiling-point fractions from an oil record), conserve mass in exact
integer quanta (`oil_mass`, `oil_mass_evap`, internal `int64` `oil_q0`), drift
with slick wind drag and optional sea-ice velocity lock (`ice_ramp: true`), and
— in 3-D runs — entrain by breaking waves into buoyant subsurface droplets
(`ALIVE`, diameter `oil_d`) that rise back to the surface. Providing a JSON oil
record file (`record:`) enables temperature-dependent density and viscosity
fits, weathering viscosity growth, emulsification (`oil_y`, `oil_rho`,
`oil_mu`), and — with `evaporation: fractions` — boiling-point fractions
(`oil_c1` to `oil_c7`) with composition-dependent density. Full guide:
`docs/oil.md`; ready template: `examples/config_oil_3d.yaml`.

```yaml
modules:
  oil:
    # record: medium.json               # invented example; adios_db JSON record (replaces rho_kgm3, mu_pas, sigma_ow)
    rho_kgm3: 880.0                     # density, (600, 1100) kg m-3 (without record)
    mu_pas: 0.05                        # dynamic viscosity, > 0 Pa s (without record)
    sigma_ow: 0.022                     # interfacial tension, (0.001, 0.1) N m-1 (without record)
    temp_var: temp                      # required: run's own temperature (K or degC units)
    salt_var: salt                      # required: run's own salinity
    evaporation: fingas_log             # fingas_log | medslik | fractions (with record) | none
    pct_d: 15.0                         # %, required for fingas_log without a record; overrides record; refused with fractions
    f_max: 0.6                          # (0, 1], required with fingas_log and medslik; refused with fractions
    # p0_bar: 0.05                      # bar, required with medslik; refused with fractions
    # film_m: 1.0e-3                    # m, required with medslik and fractions
    # slick_diam_m: 100.0               # m, with fractions only: along-wind slick length
    # write_fractions: false            # with fractions only: write oil_c1 ... oil_c7 to trajectory output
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
    # ice_stream: ice                   # sea ice, with the reader of the run's mesh: conc, u, v
    dt_vert_s: 60.0                     # s, droplet rise vertical sub-step
    max_forcing_interval_h: 6.0         # h, a warning where wind or wave records are further apart
    ice_max_interval_d: 1.0             # d, the same for ice_stream
    # seed: 7                           # uint64 RNG seed (default numerics.diffusion.seed)
```

- **Keys** (strict: unknown keys, booleans for numbers, and non-finite values
  are refused with `modules.oil: ...`; `null` counts as unset; legacy keys
  `medslik_n_sub` and `dt_vert` are refused naming the current rule):

| Key | Default | Meaning and valid values |
|---|---|---|
| `record` | *(unset)* | Path to an `adios_db`-schema JSON oil record file (resolved relative to the config folder via `PATH_KEYS`; tilde expanded). KELP bundles no records; download one from the NOAA ADIOS Oil Database and check its licence. Refused alongside `rho_kgm3`, `mu_pas`, or `sigma_ow`. |
| `rho_kgm3`, `mu_pas`, `sigma_ow` | *(required without `record`)* | Fixed oil density in `(600, 1100)` kg m-3, dynamic viscosity `> 0` Pa s, and interfacial tension in `(0.001, 0.1)` N m-1. Refused when `record` is set. |
| `temp_var`, `salt_var` | *(required)* | Variable names in the run's own ocean dataset (sampled once per step; `temp_var` requires kelvin or Celsius `units`, `salt_var` in kg/kg is refused; respects `data.ts_convention`). |
| `evaporation` | `fingas_log` | `fingas_log` (Fingas logarithmic law), `medslik` (wind-driven bulk law), `fractions` (seven boiling-point fractions from a record's distillation cuts; requires `record`, `film_m`, and `atmos_stream`), or `none`. Choice between laws: `docs/oil/physics.md` §2.2. |
| `pct_d` | from `record` (required for `fingas_log` without `record`) | Mass percentage distilled at 180 degC in `[0, 100]`. Overrides a record's distillation cuts when set. Refused with `evaporation: fractions`. |
| `f_max` | *(required with `fingas_log` and `medslik`)* | Maximum evaporable mass fraction in `(0, 1]`. Refused with `evaporation: fractions`. |
| `p0_bar` | *(required with `medslik`)* | Initial vapour pressure (`bar`, `> 0`). Refused with `evaporation: fractions`. |
| `film_m` | *(required with `medslik` and `fractions`)* | Constant slick thickness (`m`, `> 0`; largest uncertainty of `fractions`, `docs/oil/physics.md` §2.2). |
| `slick_diam_m` | `100.0` (with `fractions`) | Along-wind slick length (`m`, `> 0`) for `fractions` evaporation (weak influence, power `-1/9`). Refused with any other `evaporation` law. |
| `write_fractions` | `false` (with `fractions`) | Boolean. Writes `oil_c1` to `oil_c7` to trajectory output when `true`. Refused with any other `evaporation` law. |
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
| `atmos_stream`, `waves_stream`, `ice_stream` | *(unset)* | Names of `data.aux_streams` entries (`atmos_stream` roles `u10`/`v10` in `m s-1`; `waves_stream` roles `hs` in `m` and `<period_kind>` in `s`; `ice_stream` with the reader of the run's own mesh -- `fesom2`, `fesom14`, `fvcom`, `healpix`, `nemo`, `mitgcm`, `icon`, `mom6`, `roms` or `lonlat_centre` -- and roles `conc`, `u`, `v`). |
| `dt_vert_s` | `60.0` | Target vertical sub-step (`> 0`, s) for droplet rise (`n_sub = max(1, ceil(|dt| / dt_vert_s))`). |
| `max_forcing_interval_h` | `6.0` | Interval (`> 0`, h) between consecutive `atmos_stream` or `waves_stream` records above which the run warns ([oil/setup.md](../oil/setup.md) §4.2). |
| `ice_max_interval_d` | `1.0` | The same (`> 0`, d) for `ice_stream` records. |
| `seed` | `numerics.diffusion.seed` | Integer in `[0, 2^64)` for entrainment and droplet-size draws. |

- **Scope, combinations, beaching, and statistics:**
  - Runs on `fesom2`, `fesom14`, `fesomc`, `fvcom`, `healpix` (`dual` geometry), and C-grid side-velocity
    meshes (`nemo` with `nemo_grid: cgrid`, `mitgcm`, `oceananigans`, `mom6`, `icon`, `roms` and `lonlat_centre`; capability rows
    `oil_side_2d` in 2-D, `side_3d_oil` and, for `roms`, `side_terrain` in 3-D, `docs/oil/setup.md` §6.5) in
    2-D (`vertical: false`, `mode.sigma_layer` null or `0`, `mode.sigma_mean:
    false`) and 3-D (`mode.uv_vertical: layer` or `linear`; on `fesom14` the velocities sit on the levels, so the key stays unset), with
    `euler`/`rk2`/`rk4`, linear time reconstruction, diffusion off or
    `split`/`split_rk` (`uniform`, or `hastings1970` in 3-D, on C-grid meshes, isotropic in 3-D with
    `nemo_partial_cells: shrunk`; `combined` refused); `time.on_exhausted`
    `stop` or `cycle` (the streams repeat with the ocean). Refused on `nemo` (`tpoint`),
    HEALPix `pixel`, `rk45`, and `pchip`.
  - Release depth must be `0` on every seed row. With `numerics.beaching.enabled:
    true`, `resuspension` must be `never` (refused at load otherwise).
  - Backward runs require `vertical: false` (weathering frozen via
    `BackwardPolicy.FREEZE_STATE`; `vertical: true` refused).
  - Refused alongside `buoyancy`, `dvm`, `windage`, `sea_ice` (both modes),
    `biofouling`, `regulated_sinking`, `iceberg`, `bgc_traits` (both modules start a
    property from the one weight column of the seed file), and `stokes`
    (`source: wind_fraction`); allowed with `stokes` (`source: waves`).
  - With `statistics.weights.property: oil_mass`, `quantum` and `max` must
    match `oil`'s effective `mass_quantum_kg` and `mass_max_kg` and `units`
    must be `kg` (`docs/oil/mass_budget.md` §3, `docs/statistics/weights.md` §6.2).
  - Declares `oil_mass`, `oil_mass_evap`, `oil_f_evap` (plus `oil_d` with
    entrainment, `oil_y`, `oil_rho`, `oil_mu` with a record, and `oil_c1` to
    `oil_c7` when `evaporation: fractions` and `write_fractions: true`) as
    written record properties, `oil_q0` (`int64`, plus column internals, and
    `oil_c1` to `oil_c7` when `write_fractions: false`) as internal
    `restart=True` properties, and nine `int32` trajectory counters
    (`oil_n_entrained`, `oil_n_surfaced`, `oil_n_beached`, `oil_n_ts_invalid`,
    `oil_n_wind_invalid`, `oil_n_sea_state_invalid`, `oil_n_ice_invalid`,
    `oil_n_not_lighter`, `oil_n_below_pour_point`). Per-particle memory: 68 B
    (fixed, surface), 117 B (fixed, entrainment), 92 B (record, surface), 141 B
    (record, entrainment), 148 B (`fractions`, surface), 197 B (`fractions`,
    entrainment; +56 B for `oil_c1` to `oil_c7`).
- **Tests:** `tests/test_oil_config.py`, `tests/test_oil_kernels.py`,
  `tests/test_oil_mass.py`, `tests/test_oil_entrainment.py`,
  `tests/test_oil_drag_lock.py`, `tests/test_oil_records.py`,
  `tests/test_oil_v2.py`, `tests/test_oil_runs.py`,
  `tests/test_oil_fractions.py`, `tests/test_oil_fractions_runs.py`, and
  `tests/test_side_oil.py`.
