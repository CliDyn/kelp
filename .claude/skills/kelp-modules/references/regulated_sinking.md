# `modules.regulated_sinking`

**For:** phytoplankton with nitrate-regulated sinking speed (diatoms; Richardson and Cullen 1995).

## Setup

`modules.regulated_sinking` in 3-D **forward** runs (`fesom2`, `fesom14`, `healpix` `dual`, and all C-grid meshes: NEMO `cgrid`, MITgcm, Oceananigans, MOM6, ICON-O, ROMS, `lonlat_centre`; refused in 2-D, backward, on sigma layers (FESOM-C, FVCOM), on HEALPix `pixel`, with `rk45`, and with `buoyancy`, `dvm`, `biofouling`, `oil` or `iceberg`): set `law` (`relax` with `k_n` or `logistic` with `n_dep`/`tau_r`/`s_floor`), `w_min`/`w_max` (m d⁻¹), `tau` (h), `surface_outcome: clamp_alive`, `bed_outcome`, and 3-D DIN via `din_var` (refuses `pchip`) or `bgc_stream`; monthly DIN runs with a warning (`docs/regulated_sinking.md`, `docs/configuration/module_regulated_sinking.md` §8.9)

## Keys

```yaml
modules:
  regulated_sinking:            # 3-D forward only, not on sigma layers (FESOM-C, FVCOM); exclusive vertical writer (refused with buoyancy, dvm, biofouling, oil, iceberg)
    law: relax                  # relax (k_n) | logistic (n_dep, tau_r, s_floor)
    w_min: 0.0                  # m/d (negative rises)
    w_max: 1.1                  # m/d (>= w_min)
    tau: 25.0                   # h (> 0)
    k_n: 1.95                   # mmol m-3 (relax only)
    s0: 0.0                     # initial index in [0, 1]
    din_var: DIN                # primary 3-D DIN, OR omit and set bgc_stream
    # din_units: mmol_m3        # mmol_m3 | mol_m3: needed where the files give no unit KELP knows

    surface_outcome: clamp_alive  # required; only valid value
    bed_outcome: to_retired     # required: clamp_alive | to_settled | to_retired
```

## Rules

- The module sets the whole vertical speed of a particle: refused with `buoyancy`,
  `dvm`, `biofouling`, `oil` and `iceberg`, allowed with `bgc_traits`, `windage`, `stokes` and `sea_ice` (`mode: two_state`).
- `surface_outcome: clamp_alive` is required (`to_surfaced` is refused).
- The nitrate field needs a vertical dimension (2-D fields are refused). It
  comes from the run's own output (`din_var`, refused with `pchip`; in files of its own: `data.ncinput_scalars`) or from
  `bgc_stream`, a stream on the nodes of the run (`fesom2`, or `healpix` at the `nside` of the run; not `cf_latlon`).
  Records further apart than `max_bgc_interval_s` (default `432000.0`, 5 d) give a warning;
  monthly nitrate runs with that warning.
- Keys of the other law are refused (`relax` or `logistic`). Speeds are in `m d-1`, times in `h`.
- The check of layers crossed in a step uses `max(|w_min|, |w_max|)`.
- Output: `rs_s`, `rs_w`, and the 1-D `int32` counters `rs_invalid_din_steps`,
  `rs_layer_cross_steps`.

Full guide: `docs/regulated_sinking.md`; keys: `docs/configuration/module_regulated_sinking.md` §8.9.
