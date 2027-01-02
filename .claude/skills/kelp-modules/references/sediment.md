# Sediment: `modules.buoyancy` with `resuspend`

**For:** sand, silt or mud that sinks, rests on the bed and is lifted off it again by the current and the waves.
Guide with the numbers and their sources: `docs/sediment.md`. Start from `examples/config_sediment.yaml`,
on FESOM-C from `examples/config_sediment_fesomc.yaml`.

## Setup

3-D and forward, on `fesom2`, `fesom14`, `healpix` (`dual`), `nemo` with `nemo_grid: cgrid`, `mitgcm`, `oceananigans`, `mom6`, `icon`,
`lonlat_centre`, `roms`, `fesomc` or `fvcom` (what is said of `fesomc` below holds for `fvcom` too). Refused
with `data.eddy_velocity`, in 2-D, backward, with `rk45`, with `temporal_reconstruction: pchip`, and on `fesom2`, `fesom14`, `healpix` and `fesomc` with another
`uv_interp` than `barycentric` or `leastsq` (`barycentric` on `fesom14`). Refused too: a `mode.max_levels` (or an extract) without the lowest layer of
a wet column, and `waves` with `mesh.nemo_partial_cells: porous`. Switch vertical mixing on (`numerics.diffusion.az_enabled: true`):
without it a lifted grain sinks straight back (KELP warns).

## Keys

```yaml
modules:
  buoyancy:
    w_sink: {source: constant, value: 1.8e-3}   # m/s, positive down; or seed_column, or `law:` in place of w_sink
    surface_outcome: clamp_alive
    bed_outcome: to_settled         # required by resuspend
    resuspend:
      critical_stress: 0.12         # N m-2, required; or {source: seed_column, column: 8}
      rate: 1.0e-3                  # s-1, required: the rate of leaving the bed at twice the critical stress
      height: 1.0                   # m, required: a lifted grain starts between the bed and this height
      drag_coefficient: 0.0025      # default; better that of the ocean model. On fesomc, fvcom and roms no default: see roughness
      # roughness: 4.0e-4           # m, fesomc, fvcom and roms only, in place of drag_coefficient: the roughness length of the bed
      waves:                        # optional
        stream: waves               # required: data.aux_streams entry with the roles hs and tm02 (or tp)
        period_kind: tm02           # tm02 (default) | tp
        grain_diameter: 6.3e-5      # m, required; or {source: seed_column, column: 9}
```

## Choices

| Choice | Recommended | Whose |
|---|---|---|
| Speed of sand and silt | `law: cheng1997` with the size, or the table in `docs/sediment.md` §2 | the grain size: the owner |
| Speed of mud | `w_sink` of the flocs, usually 0.5 to 5 mm/s in estuaries; never the size of a clay grain in a law | the owner |
| Critical stress of clean sand and silt | `kelp.modules.buoyancy.critical_stress_soulsby_whitehouse1997(diameter, 2650.0)` | you |
| Critical stress of mud | no formula; published values usually lie between 0.1 and 5 N m-2 | the owner; without a value run a low and a high one |
| `roughness` or `drag_coefficient` on `fesomc`, `fvcom` and `roms` (one is required) | `roughness`: 2.0e-4 m for mud, 4.0e-4 m for flat sand (Whitehouse and Chesher 1994); the flat value on ripples too, because grains feel the skin friction only. A `drag_coefficient` when the owner wants one fixed number | you; name the choice in the handback |
| Range of `roughness` | flat value, then up to `1.0e-2`; on `fvcom` compare the stress with `tauc` of the files times the density | you; report the spread |
| `rate`, `height` | `1.0e-3` and `1.0`, then `rate` times and divided by 10, `height` times and divided by 3 | you; report the spread |
| Waves | when grains rest in shallow water and a wave file exists | say it in the handback when they are left out |

## Checks before the run

1. Records of the current: hourly where there are tides. Daily means lose the peaks of the stress; tell the owner. On FESOM2 without tides `modules.tides` can add them ([tides.md](tides.md)).
2. On `fesomc` set `numerics.w_interp: barycentric` (the bed of the mesh, not a plane through its nodes) and
   `numerics.Dmin`, `numerics.z0b_min` to the values of the model's namelist (shallower water counts as dry), and keep
   `mode.max_levels: null`: the lowest layer is needed. A warning says when that layer is so thick that
   the logarithmic profile behind `roughness` no longer holds; report it.
3. `kelp info` prints `grains leave the bed where the current of the lowest layer exceeds ... cm/s`. Compare it with the
   speed near the bed in the data. If the data never reach it, the current alone lifts nothing; waves still can.
4. `dt`: at most `height / (3 · w_sink)` of the fastest class, so 20 s for sand of 0.2 mm and 180 s for silt of 63 um with
   `height: 1.0`. Longer steps make the time in the water too short. With `w_sink` a warning names a step that is short enough; do not
   raise `height` to silence it. With `law` nothing warns before the run: compute it yourself. In shallow water with thin layers set also `numerics.diffusion.az_dt_sub_max` so that
   a grain falls at most a fifth of the thinnest layer in a sub-step.
   Where the profile near the bed or the surface is the result, take a twentieth of `height` and of the layer (`docs/sediment.md` §6).
5. With waves: check with `ncdump -h` whether the period is the peak period (`VTPK`, `pp1d`, a `standard_name` ending in
   `variance_spectral_density_maximum`): then `tp`, not `tm02`. The file covers the whole run (the run starts at the time of the first velocity record, which for
   hourly means stamped at their end is half an hour before the first stamp), and `kelp info` prints the depth down to which a wave lifts.

## Checks after the run

1. The last line `Particles at end:` gives how many are `alive` and `settled`.
2. The line `buoyancy: ... lifts off the bed so far, ... never lifted` (per grain: `buoyancy_n_lifts`). No lift at all means
   that the threshold was never exceeded: compare it with the current near the bed and check the unit, N m-2.
3. `buoyancy_n_no_waves` and its line in the log: steps at rest without a valid wave. Many of them mean that the wave
   file has gaps near the coast.
4. A grain can settle many times. Take the final deposit from `end_record: true` of the statistics, not from the
   transition `alive_to_settled`, which counts every arrival.
5. On `fesomc`, `fvcom` and `roms` `z` counts from the moving surface: a resting grain goes up and down with the tide; `z - eta` with
   `mode.sample_vars: [eta]` (or `zeta` on `roms`) does not.
6. In the handback name the source of every value, the spread over `roughness`, `rate` and `height`, and the limits: no more mixing by
   waves, no clumping, no sand rolling along the bed, no limited stock, no change of the bed, too little lift on
   tidal flats next to dry cells (`docs/sediment.md` §8). On z-level meshes settling and lift-off use the bed of the grain's cell, and a moving grain waits at a step of the bed (a corner) or goes along it (`docs/vertical/bounds.md` §4).
