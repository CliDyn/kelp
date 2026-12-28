# `modules.biofouling`

**For:** biofouled microplastic spheres (Kooi et al. 2017; Lobelle et al. 2021; Fischer et al. 2022).

## Setup

`modules.biofouling` in 3-D **forward** runs (`fesom2`, `fesom14`, `healpix` `dual`, and all C-grid meshes: NEMO `cgrid`, MITgcm, Oceananigans, MOM6, ICON-O, ROMS, `lonlat_centre`; refused in 2-D, backward, on sigma layers (FESOM-C, FVCOM), on HEALPix `pixel`, with `rk45`, `pchip`, and with `buoyancy`, `dvm`, `regulated_sinking`, `oil` or `iceberg`): set `r_pl` in `[1e-7, 1e-3]` m, `rho_pl` in `(0, 2000]` kg m⁻³, `surface_outcome: clamp_alive`, `bed_outcome`, 3-D primary `temp_var`/`salt_var` (strict kelvin/Celsius `units`, `data.ts_convention`), and 3-D algae/NPP via primary (`algae_vars`/`npp_vars`) or `bgc_stream` (lists allowed; monthly BGC runs with a warning); size `numerics.dt` to the outer-step coupling limit (`120 s` for `r_pl > 1e-4 m`, `600 s` for `1e-5..1e-4 m`, `3600 s` else). Template: `examples/config_biofouling.yaml`; verify with `kelp info` (`docs/biofouling.md`, `docs/configuration/module_biofouling.md` §8.8)

## Keys

```yaml
modules:
  biofouling:                   # 3-D forward only, not on sigma layers (FESOM-C, FVCOM); exclusive vertical writer (refused with buoyancy, dvm, regulated_sinking, oil, iceberg)
    r_pl: 1.0e-3                # required: m in [1.0e-7, 1.0e-3] (outer-step warning > 120 s for r_pl > 1e-4, 600 s for 1e-5..1e-4, 3600 s else)
    rho_pl: 920.0               # required: kg m-3 in (0, 2000]
    law: dietrich1982           # dietrich1982 | stokes | cheng2009
    basis: carbon               # carbon | nitrogen
    growth: npp                 # npp | none (collision only)
    bgc_stream: bgc             # OR algae_vars: [DiaC], npp_vars: [NPPd3D] on primary (one name each)
    npp_denom: true             # with bgc_stream and growth: npp (default false)
    algae_units: mmol_m3        # mmol_m3 | mol_m3 (optional if units attribute is recognised)
    npp_units: mmol_m3_d        # mmol_m3_d | mmol_m3_s | mol_m3_s | mol_m3_d | mgC_m3_d (carbon only)
    temp_var: temp              # primary 3-D T (kelvin or Celsius units required; follows data.ts_convention)
    salt_var: salt              # primary 3-D S
    surface_outcome: clamp_alive  # required; only valid value
    bed_outcome: to_settled     # required: clamp_alive | to_settled | to_retired
    max_bgc_interval_s: 432000.0  # s; a warning where BGC records are further apart (default 5 d)
```

## Rules

- The module sets the whole vertical speed of a particle: refused with `buoyancy`,
  `dvm`, `regulated_sinking`, `oil` and `iceberg`, allowed with `bgc_traits`, `windage`, `stokes` and `sea_ice` (`mode: two_state`).
- `surface_outcome: clamp_alive` is required (`to_surfaced` is refused).
- Every algae and NPP field needs a vertical dimension (`cf_latlon` and 2-D fields are
  refused). Records further apart than `max_bgc_interval_s` (default `432000.0`, 5 d) give a
  warning; monthly BGC runs with that warning.
- `temp_var`/`salt_var` come from the run's own output, with kelvin or Celsius `units` on
  `temp_var` and a salinity that is not in kg/kg; the density follows `data.ts_convention`.
- Algae and NPP come from the run's own output (one variable per key) or from `bgc_stream`
  (lists allowed; the members must agree in units unless the stream sets `units:`; one
  variable may serve both `algae` and `npp_denom`).
- A warning comes when `|numerics.dt|` exceeds `120 s` (`r_pl > 1e-4 m`), `600 s`
  (`1e-5 < r_pl <= 1e-4 m`), or `3600 s` (`r_pl <= 1e-5 m`).
- Output: `bf_a`, `bf_r_tot`, `bf_rho_tot`, `bf_w`, and the 1-D `int32` counters
  `bf_invalid_ts_steps`, `bf_invalid_bgc_steps`, `bf_layer_cross_steps`.

Full guide: `docs/biofouling.md`; keys: `docs/configuration/module_biofouling.md` §8.8.
