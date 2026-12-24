# `modules.biofouling`

**For:** biofouled microplastic spheres (Kooi et al. 2017; Lobelle et al. 2021; Fischer et al. 2022).

## Setup

`modules.biofouling` in 3-D z-level **forward** runs (`fesom2`, `fesom14`, `healpix` `dual`, and side-velocity meshes such as NEMO `cgrid`; refused in 2-D, backward, on FESOM-C sigma, on HEALPix `pixel`, with `rk45`, `pchip`, and with `buoyancy`, `dvm`, `regulated_sinking`, or `oil`): set `r_pl` in `[1e-7, 1e-3]` m, `rho_pl` in `(0, 2000]` kg m⁻³, `surface_outcome: clamp_alive`, `bed_outcome`, 3-D primary `temp_var`/`salt_var` (strict kelvin/Celsius `units`, `data.ts_convention`), and 3-D algae/NPP via primary (`algae_vars`/`npp_vars`) or `bgc_stream` (lists allowed; raise `max_bgc_interval_s` above `432000` s for monthly BGC); size `numerics.dt` to the outer-step coupling limit (`120 s` for `r_pl > 1e-4 m`, `600 s` for `1e-5..1e-4 m`, `3600 s` else). Template: `examples/config_biofouling.yaml`; verify with `kelp info` (`docs/biofouling.md`, `docs/configuration/module_biofouling.md` §8.8)

## Keys

```yaml
modules:
  biofouling:                   # 3-D z-level forward only; exclusive vertical writer (refused with buoyancy, dvm, regulated_sinking, oil)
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
    max_bgc_interval_s: 432000.0  # 5 d default (+60 s); raise for monthly BGC
```

## Rules

3-D z-level **forward
only** (`fesom2`, `fesom14`, `healpix` `dual`, and side-velocity meshes such
as NEMO `cgrid`; refused in 2-D, on FESOM-C sigma, on HEALPix `pixel`, with
`rk45`, and backward).
Both are exclusive vertical writers (refused with `buoyancy`, `dvm`, `oil`,
and each other; allowed with `bgc_traits`, `windage`, `stokes`). Both
require `surface_outcome: clamp_alive` (`to_surfaced` is refused), require
every field to have a vertical dimension (`cf_latlon` and 2-D fields are
refused), and enforce `max_bgc_interval_s: 432000.0` (5 d + 60 s tolerance)
on unshifted source timestamps (raise explicitly for monthly BGC).
- *`biofouling`* reads primary `temp_var`/`salt_var` (refuses `pchip`;
  requires kelvin/Celsius `units` on `temp_var`; declares
  `reads_ts_convention() = True`), reads algae/NPP from primary (one
  variable per key) or `bgc_stream` (lists allowed, members must agree in
  units unless the stream sets `units:`; one variable may serve both `algae`
  and `npp_denom`), warns when `|numerics.dt|` exceeds `120 s`
  (`r_pl > 1e-4 m`), `600 s` (`1e-5 < r_pl <= 1e-4 m`), or `3600 s`
  (`r_pl <= 1e-5 m`), and writes `bf_a`, `bf_r_tot`, `bf_rho_tot`, `bf_w`
  plus 1-D `int32` counters `bf_invalid_ts_steps`, `bf_invalid_bgc_steps`,
  `bf_layer_cross_steps`. Template: `examples/config_biofouling.yaml`.
- *`regulated_sinking`* reads 3-D DIN from primary `din_var` (refuses
  `pchip`) or `bgc_stream` (refuses `on_exhausted: cycle`), refuses keys of
  the other law (`relax` vs `logistic`), takes speeds in `m d-1` and
  timescales in `h`, emits layer-crossing guards from
  `max(|w_min|, |w_max|)`, and writes `rs_s`, `rs_w` plus 1-D `int32`
  counters `rs_invalid_din_steps`, `rs_layer_cross_steps`.
Full guides: `docs/biofouling.md`, `docs/regulated_sinking.md`,
`docs/configuration/module_biofouling.md` §8.8, `docs/configuration/module_regulated_sinking.md` §8.9.
