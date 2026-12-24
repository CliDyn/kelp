# `modules.regulated_sinking`

**For:** phytoplankton with nitrate-regulated sinking speed (diatoms; Richardson and Cullen 1995).

## Setup

`modules.regulated_sinking` in 3-D z-level **forward** runs (`fesom2`, `fesom14`, `healpix` `dual`, and side-velocity meshes such as NEMO `cgrid`; refused in 2-D, backward, on FESOM-C sigma, on HEALPix `pixel`, with `rk45`, and with `buoyancy`, `dvm`, `biofouling`, or `oil`): set `law` (`relax` with `k_n` or `logistic` with `n_dep`/`tau_r`/`s_floor`), `w_min`/`w_max` (m d⁻¹), `tau` (h), `surface_outcome: clamp_alive`, `bed_outcome`, and 3-D DIN via `din_var` (refuses `pchip`) or `bgc_stream` (refuses `on_exhausted: cycle`); raise `max_bgc_interval_s` above `432000` s for monthly DIN (`docs/regulated_sinking.md`, `docs/configuration/module_regulated_sinking.md` §8.9)

## Keys

```yaml
modules:
  regulated_sinking:            # 3-D z-level forward only; exclusive vertical writer (refused with buoyancy, dvm, biofouling, oil)
    law: relax                  # relax (k_n) | logistic (n_dep, tau_r, s_floor)
    w_min: 0.0                  # m/d (negative rises)
    w_max: 1.1                  # m/d (>= w_min)
    tau: 25.0                   # h (> 0)
    k_n: 1.95                   # mmol m-3 (relax only)
    s0: 0.0                     # initial index in [0, 1]
    din_var: DIN                # primary 3-D DIN, OR omit and set bgc_stream
    surface_outcome: clamp_alive  # required; only valid value
    bed_outcome: to_retired     # required: clamp_alive | to_settled | to_retired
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
