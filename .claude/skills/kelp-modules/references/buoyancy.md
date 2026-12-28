# `modules.buoyancy`

**For:** settling or rising particles (fish eggs, microplastics, detritus, sediment-like particles, aggregates, oil droplets / surfacing tracers with wave re-entrainment).

For sand, silt or mud that settles and is lifted off the bed again (`resuspend`) read [sediment.md](sediment.md) as well.

## Setup

`modules.buoyancy` in 3-D (`mode.Fdrift3D: true`; prescribed `w_sink` supported on FESOM2, FESOM 1.4, HEALPix, all C-grid meshes (NEMO `cgrid`, MITgcm, Oceananigans, MOM6, ICON-O, ROMS, `lonlat_centre`) and sigma layers (FESOM-C, FVCOM); settling `law:` runs on the same meshes, and sampled `temp_var`/`salt_var` refuses PCHIP and HEALPix pixel; an `A_z` field `var_az` on FESOM2 z-levels, FESOM-C and FVCOM sigma, NEMO `cgrid` and ROMS, elsewhere `az_const` or no `A_z`; on meshes with velocities on the cell sides in 3-D, isotropic `uniform` or `hastings1970` horizontal diffusion with `nemo_partial_cells: shrunk` and vertical `A_z` mixing are supported; refused in 2-D and with `rk45`): either prescribed `w_sink` in **m/s, positive down** (negative rises; sources: `constant`, `seed_column` column `>= 7`, `uniform`, `normal`, `lognormal`), or a settling `law:` (`stokes`, `cheng1997`, `cheng2009`, `zhiyao2008`, `dietrich1982`, `francalanci2021`, `maggi2013`, `waldschlager2019_symmetric`, `waldschlager2019_original`) with `particle.<p>` (`constant` or `seed_column` `>= 7`) and `temp_var`/`salt_var` (strict kelvin/Celsius `units` on `temp_var`; writes 1-D counters `buoyancy_invalid_ts_steps` and `buoyancy_layer_cross_steps`) or `fixed_water: {temp, salt}`, following `data.ts_convention` (`eos80` / `teos10`); `surface_outcome` (`clamp_alive` / `to_surfaced` when `z_levels[0] == 0`), `bed_outcome` (`clamp_alive` / `to_settled` / `to_retired`); for oil-like rising droplets that form a surface slick and re-enter the water column (prescribed `w_sink` only, refused with `law`), add `reentrain: {tau, depth: [d1, d2]}` (`surface_outcome: to_surfaced` required, forward only; keep `|dt| ≪ tau` to limit the `(1/2 + θ̄)·|dt|/tau` residence bias; depth clipped to the end-of-step column); backward runs require `clamp_alive` at both boundaries and no `reentrain`; when paired with `diffusion.az_enabled: true`, size `numerics.diffusion.az_dt_sub_max` for sub-stepping and verify guard lines, the settling-law note, and `|w_sink| > 0.1 m/s` or `francalanci2021` warnings with `kelp info` (`docs/buoyancy.md`, `docs/configuration/module_buoyancy.md` §8.1, `kelp-config`)

## Keys

```yaml
modules:
  buoyancy:
    w_sink:                     # prescribed speed OR use law: below (mutually exclusive)
      source: constant          # constant {value} | seed_column {column >= 7} | uniform {low, high} | normal {mean, sd} | lognormal {median, sigma_ln}
      value: 1.0e-3             # m/s, positive down (negative rises); write decimals with dot + exponent
    # law: waldschlager2019_symmetric   # settling law (3-D, same meshes; mutually exclusive with w_sink and reentrain)
    # temp_var: temp                    # with salt_var (kelvin/Celsius units required), OR fixed_water: {temp, salt}
    # salt_var: salt
    # particle:                         # constant {value} or seed_column {column >= 7}; axes a >= b >= c > 0, rho_p > 0, plus law-specific keys
    #   a: {source: constant, value: 2.0e-3}
    #   b: {source: constant, value: 1.0e-4}
    #   c: {source: seed_column, column: 7}
    #   rho_p: {source: constant, value: 1380.0}
    #   is_fibre: {source: constant, value: 1}
    surface_outcome: clamp_alive  # required: clamp_alive | to_surfaced (needs z_levels[0] == 0)
                                  # under an ice shelf (FESOM2 cavities) a rising particle stays ALIVE on the base with
                                  # either value, and the front stops what floats (docs/vertical/ice_shelves.md §6.4, 6.5)
    bed_outcome: to_settled       # required: clamp_alive | to_settled | to_retired
    # reentrain:                  # optional (null = off); needs surface_outcome: to_surfaced, forward only
    #   tau: 3600.0               # finite s > 0; keep |dt| << tau to limit residence bias
    #   depth: [2.0, 3.2]         # [d1, d2] in m below surface, 0 <= d1 < d2 (clipped to end-of-step column)
    guard:
      layer_fraction: 0.5         # optional c_w in (0, 1], default 0.5
    # seed: 7                     # optional integer in [0, 2**64); defaults to numerics.diffusion.seed
```

## Rules

`w_sink` is in m/s, **positive down** (negative values rise),
either assigned once at release (`w_sink:`) and kept fixed, or computed once
per step for `ALIVE` particles from the local seawater density and viscosity
using one of nine published drag laws (`law:`, `docs/buoyancy.md`). In both
modes `w_sink` is persisted in restarts as `restart_extra_w_sink` and written
as the `(trajectory, time)` variable `w_sink` wherever the record's position
is finite — float64, or float32 with `numerics.output_float32: true`; listed
under `output:        w_sink` in `kelp info` (a written module property may
not share a name with `mode.sample_vars`). Backward
runs (`mode.time_dir < 0`) require `clamp_alive` at both boundaries and no
`reentrain`; any absorbing outcome or status proposal is refused. Optional
`reentrain: {tau, depth: [d1, d2]}` (`reentrain: null` = off) requires
`surface_outcome: to_surfaced` and is refused with `law`: particles that were
`SURFACED` (`SURFACE_HIT`) at the step start re-enter `ALIVE` (`NONE`) with
probability `1 - exp(-|dt|/tau)` at a depth uniform in `[d1, d2]` clipped to
the end-of-step column (shallower than `d1` re-enters at the bed); keep `|dt|`
much smaller than `tau` so the `(1/2 + θ̄)·|dt|/tau` residence bias stays
small. With `law:` (`stokes`, `cheng1997`, `cheng2009`, `zhiyao2008`,
`dietrich1982`, `francalanci2021`, `maggi2013`, `waldschlager2019_symmetric`,
`waldschlager2019_original`), provide `particle.<p>` (`constant` or
`seed_column` `>= 7`) and either `temp_var` + `salt_var` (strict kelvin or
Celsius `units` on `temp_var`, a salinity in kg/kg refused; primary passive samples refuse PCHIP and
HEALPix pixel geometry; writes 1-D `int32` trajectory counters
`buoyancy_invalid_ts_steps` and `buoyancy_layer_cross_steps` plus a leg
summary) or `fixed_water: {temp, salt}` (no counters); set `data.ts_convention`
(`eos80` or `teos10`; `teos10` enters the run and compatibility records);
settling laws need a 3-D run, on z-levels, C-grids or sigma layers (FESOM-C, FVCOM). Vertical sub-step
control lives on the core key `numerics.diffusion.az_dt_sub_max` (not under
`modules.buoyancy`, where `dt_vert` is refused): it defaults to `300.0` s with
an `A_z` field (`var_az`) and to `null` (one kick per step) with `az_const`,
acting in runs with and without modules (`docs/diffusion.md` §7). On MITgcm, Oceananigans,
MOM6, ICON-O, `lonlat_centre`, HEALPix and FESOM 1.4 use `az_const` (or no `A_z`), never `var_az` (it runs on FESOM2 z-levels, FESOM-C and FVCOM sigma, NEMO `cgrid` and ROMS in 3-D). Check `kelp info config.yaml`
before launching to inspect `N_sub`, layer-crossing guard warnings (including
fast-particle counts for non-constant `w_sink` sources) or the settling-law
note line, and any `|w_sink| > 0.1 m/s` or `francalanci2021` `CSF < 0.068`
warning. Full schema and refusals: `docs/buoyancy.md` and
`docs/configuration/module_buoyancy.md` §8.1.
