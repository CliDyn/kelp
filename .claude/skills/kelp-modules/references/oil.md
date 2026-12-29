# `modules.oil`

**For:** oil spills (surface slicks with evaporation, wind drag, sea-ice drift ramp, 3-D breaking-wave entrainment, droplet rise, oil-record weathering/emulsification, and mass budgets).

## Setup

`modules.oil` in 2-D or 3-D (`mode.uv_vertical: layer` or `linear`; unset on `fesom14`) on `fesom2`, `fesom14`, `healpix` (`dual`), `fesomc`, `fvcom`, or C-grid meshes (`nemo` with `nemo_grid: cgrid`, `mitgcm`, `oceananigans`, `mom6`, `icon`, `roms`, `lonlat_centre`), with `euler`/`rk2`/`rk4`, linear time reconstruction, diffusion off or `split`/`split_rk` (`uniform`, or `hastings1970` in 3-D, on C-grid meshes, isotropic in 3-D with `nemo_partial_cells: shrunk`) (refused on `nemo` `tpoint`/HEALPix `pixel`/`rk45`/`pchip`, with `buoyancy`/`dvm`/`windage`/`sea_ice`/`biofouling`/`regulated_sinking`/`bgc_traits`/`stokes` `wind_fraction`, and with `beaching.resuspension != never`; backward runs require `vertical: false`; all seeds must have depth `0`): give fixed properties (`rho_kgm3`, `mu_pas`, `sigma_ow`) or an `adios_db`-schema JSON `record:` file (not bundled; user obtains it from the NOAA ADIOS Oil Database and checks its licence), `temp_var` (kelvin/Celsius `units` required), `salt_var`, `evaporation` (`fingas_log` default with `pct_d` + `f_max`, `medslik` with `p0_bar` + `film_m` + `f_max` + `atmos_stream`, `fractions` with `record` + `film_m` + `atmos_stream` and optional `slick_diam_m` / `write_fractions`, or `none`; how to choose: `docs/oil/physics.md` §2.2), `atmos_stream` (`u10`/`v10` via `cf_latlon` or `healpix`), `waves_stream` (`hs`, `<period_kind>` default `tp`, same readers, or `sea_state: jonswap_from_wind`), and optional `ice_ramp: true` + `ice_stream` (reader of the run's own mesh: `fesom2`, `fesom14`, `healpix`, `fvcom`, `nemo`, `mitgcm`, `mom6`, `icon`, `roms`, or `lonlat_centre`; not on `fesomc` or `oceananigans`); combine with `modules.stokes` (`source: waves`, default `oil.windage` becomes `0.02`, else `0.03`) and dynamic `statistics.weights: {property: oil_mass, quantum, max, units: kg}` (matching `oil`'s quantum and `mass_max_kg`) + a weighted `budget` item; keep `numerics.dt <= 0.3 * tau` at peak winds (the run prints the smallest `tau` at its end and warns). Templates: `examples/config_oil_3d.yaml`, C-grid snippets in `docs/oil/setup.md` §6.5; verify `Modules:`, `Auxiliary streams`, and `weights:` with `kelp info` (`docs/oil.md`, `docs/configuration/module_oil.md` §8.7)

## Keys

```yaml
modules:
  oil:                          # 2-D or 3-D (fesom2, fesom14, healpix dual, fesomc, fvcom, C-grid); surface release only (z = 0)
    # record: medium.json       # invented example; adios_db JSON record (not bundled; replaces rho_kgm3, mu_pas, sigma_ow)
    rho_kgm3: 880.0             # (600, 1100) kg m-3 (required without record)
    mu_pas: 0.05                # > 0 Pa s (required without record)
    sigma_ow: 0.022             # (0.001, 0.1) N m-1 (required without record)
    temp_var: temp              # required: run's own temperature (K or degC units)
    salt_var: salt              # required: run's own salinity
    evaporation: fingas_log     # fingas_log | medslik | fractions (with record) | none
    pct_d: 15.0                 # %, required for fingas_log without record; overrides record; refused with fractions
    f_max: 0.6                  # (0, 1], required with fingas_log and medslik; refused with fractions
    # film_m: 1.0e-3            # m, required with medslik and fractions (constant slick thickness)
    # slick_diam_m: 100.0       # m, with fractions only: along-wind slick length
    # write_fractions: false    # with fractions only: write oil_c1 ... oil_c7
    atmos_stream: atmos         # u10, v10 (m s-1)
    waves_stream: waves         # hs (m), <period_kind> (s; default tp)
    # ice_stream: ice           # optional stream with the reader of the run's mesh (conc, u, v) only with ice_ramp: true (a stream nobody reads is refused)
    ice_ramp: false             # true enables per-stage alpha = clip((A - 0.3) / 0.5, 0, 1) on slicks
    mass_max_kg: 2.0            # required with seed weight column; default particle_mass_kg (1.0)
    dt_vert_s: 60.0             # droplet rise vertical sub-step, s
```

## Rules

2-D or 3-D (`mode.uv_vertical: layer` or `linear`; unset on `fesom14`) on `fesom2`, `fesom14`, `healpix` (`dual`), `fesomc`, `fvcom`,
or C-grid meshes (`nemo` with `nemo_grid: cgrid`, `mitgcm`, `oceananigans`, `mom6`, `icon`, `roms`,
`lonlat_centre`; `docs/oil/setup.md` §6.5), `euler`/`rk2`/`rk4`, linear time reconstruction,
diffusion off or `split`/`split_rk` (`uniform`, or `hastings1970` in 3-D, on C-grid meshes, isotropic
in 3-D with `nemo_partial_cells: shrunk`; `combined` refused). Refused on
`nemo` (`tpoint`), HEALPix `pixel`, `rk45`, and `pchip`,
and in 2-D with `vertical: true`, `sigma_layer` not null/0, or `sigma_mean:
true`. On C-grid meshes, `oil` reads cell T/S, cell ice speed and concentration
(the reader of the run's mesh, not `oceananigans`; `docs/sea_ice/cgrid.md` §14, `docs/sea_ice/more_models.md` §15), `cf_latlon` or `healpix` wind and
waves, and droplet bed `floor - 1 mm`; a step onto or across land strands as
`BEACHED` with `beaching` (`criteria: [on_failure]`, `resuspension: never`) or
ends as `OUTSIDE` without beaching, keeping its mass in that status (stranded
oil neither evaporates nor floats again, so report the stranded mass as an upper limit; steps
across land are checked along the whole step on every mesh, `docs/beaching.md`
section 7). Every seed row
must have depth `0`; `vertical: true` needs `z_levels[0] == 0`; beaching with
`enabled: true` requires `resuspension: never`; backward runs require
`vertical: false` (weathering frozen). Provide either
`rho_kgm3`/`mu_pas`/`sigma_ow` or an `adios_db`-schema JSON `record:` file (not
bundled; user downloads from the NOAA ADIOS Oil Database and checks its
licence; relative paths resolve against the config folder). Always set `temp_var` (kelvin/Celsius `units` required) and `salt_var` (kg/kg refused), plus
`f_max` with `fingas_log` or `medslik`. Take `evaporation: fractions` when
wind, water temperature, and slick thickness should matter and the oil record
has mass- or volume-fraction distillation cuts (`record`, `film_m`, and
`atmos_stream` required; `f_max`, `pct_d`, and `p0_bar` refused; `slick_diam_m`
and `write_fractions` are refused with other laws; see `docs/oil/physics.md`
§2.2 for the law comparison). Trap for `fractions`: `film_m` is a constant set
by the user and is the largest uncertainty (a factor of 10 in `film_m` shifts
the evaporated share by 8 to 10 percentage points); light oils evaporate too
fast, emulsification does not slow evaporation, and weathered density runs
about 20 kg m-3 high. Default `windage` is `0.02` with `stokes` (`source:
waves`), `0.03` without; an explicit `windage` beside `stokes` requires
`stokes_attribution`. Refused with `buoyancy`, `dvm`, `windage`, `sea_ice`,
`biofouling`, `regulated_sinking`, `bgc_traits`, and `stokes` (`source:
wind_fraction`). With `statistics.weights.property: oil_mass`, `quantum` and
`max` must equal `oil`'s effective `mass_quantum_kg` and `mass_max_kg` (`kelp
info` prints both) and `units` must be `kg`. For 3-D entrainment, keep
`numerics.dt <= 0.3 * tau` at peak winds (about 5 % too much evaporation; at
`dt = tau` 16 %); a short test run prints the smallest `tau` at its end and
warns with the step to take. Template: `examples/config_oil_3d.yaml`; C-grid
YAML snippets: `docs/oil/setup.md` §6.5. Full guide: `docs/oil.md`,
`docs/configuration/module_oil.md` §8.7.
