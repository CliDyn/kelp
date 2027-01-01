---
name: kelp-modules
description: Use when KELP particles are more than passive water — microplastics, eggs, detritus or aggregates that sink or rise, sediment (sand, silt, mud) that settles and is lifted off the bed again, zooplankton with diel vertical migration, biofouled plastic, sinking phytoplankton, larvae with mortality, floating debris pushed by wind or waves, oil spills, sea-ice floes, icebergs and their meltwater — or when tidal currents of an atlas (FES2014, TPXO) are to be added to a model without tides, or when a `modules:` section of a config is written, checked or refused, two modules are to run together, or an output variable of a module (`w_sink`, `buoyancy_n_lifts`, `berg_mass`, `oil_mass`, `ice_*`, `bf_*`, `bgc_n`) has to be read.
---

# Physics modules (`modules:`)

A module changes how particles move or what they carry. Choose it in the table, then read **its one
reference file** — not the others. The run itself follows **kelp-run**, the rest of the YAML
**kelp-config**, the output **kelp-analysis**.

## Which module

| Particles | Module | Read |
|---|---|---|
| sink or rise at a speed you know, or by size, shape and density (microplastics, eggs, detritus) | `buoyancy` | [references/buoyancy.md](references/buoyancy.md) |
| sand, silt, mud that settles, rests and is lifted again | `buoyancy` | [references/sediment.md](references/sediment.md) |
| swim up and down with the day, follow the light, or keep a depth band | `dvm` | [references/dvm.md](references/dvm.md) |
| plastic spheres on which algae grow, so that they sink and rise again | `biofouling` | [references/biofouling.md](references/biofouling.md) |
| phytoplankton that sinks faster when nitrate runs out | `regulated_sinking` | [references/regulated_sinking.md](references/regulated_sinking.md) |
| lose individuals or mass by mortality (larvae, super-individuals) | `bgc_traits` | [references/bgc_traits.md](references/bgc_traits.md) |
| float and are pushed by the 10-m wind (`windage`) or drift with the waves (`stokes`): debris, drifters | `windage`, `stokes` | [references/surface_drift.md](references/surface_drift.md) |
| water of a model run without tides, to which the tidal current of an atlas is added | `tides` | [references/tides.md](references/tides.md) |
| an oil slick that evaporates and is mixed into the water by waves | `oil` | [references/oil.md](references/oil.md) |
| sea-ice floes, or tracers that freeze in and melt out | `sea_ice` | [references/sea_ice.md](references/sea_ice.md) |
| icebergs, their fragments and their meltwater | `iceberg` | [references/iceberg.md](references/iceberg.md) |

Water without own motion needs no module, also with T and S sampled along the track or with
vertical mixing (`numerics.diffusion.az_enabled`).

A data set **without a vertical velocity of the water** still carries a 3-D module run with `mode.w_source: zero`: the particle then
moves up and down only by the speed of its module and by mixing. For FVCOM files take `mode.w_source: continuity` in its place: w from u and v (`docs/fvcom.md` §3). Compare that speed with the w of the region first, and say it in the
result (`docs/vertical/w.md` §3.1).

## Where each module runs

| Module | Dimension | Meshes | Backward |
|---|---|---|---|
| `buoyancy` | 3-D | z-levels, C-grid, sigma layers (FESOM-C, FVCOM) | with `clamp_alive` at both boundaries |
| `dvm` | 3-D | z-levels, C-grid, sigma layers (FESOM-C, FVCOM) | no |
| `biofouling`, `regulated_sinking` | 3-D | z-levels, C-grid, sigma layers (FESOM-C, FVCOM) | no |
| `bgc_traits` | 2-D, 3-D | z-levels, C-grid, sigma layers (FESOM-C, FVCOM) | weights frozen |
| `windage`, `stokes` | 2-D, 3-D | `fesom2`, `fesom14`, `healpix` dual, `fesomc`, `fvcom`, C-grid (`stokes` `wind_fraction`: 2-D only) | yes |
| `oil` | 2-D, 3-D | `fesom2`, `fesom14`, `healpix` dual, `fesomc`, `fvcom`, C-grid | with `vertical: false` |
| `sea_ice` | `pure` 2-D; `two_state` 2-D, 3-D | `fesom2`, `fesom14`, `healpix` dual, `fvcom`, C-grid | `pure` yes; `two_state` with `backward: symmetric` |
| `iceberg` | 2-D, 3-D | `fesom2`, `fesom14`, `healpix` dual, `fesomc`, `fvcom`, C-grid | no |
| `tides` | 2-D, 3-D | `fesom2`, `fesom14`, `fesomc`, `healpix`, C-grids (3-D on z-levels) | yes |

None runs with `integrator: rk45`. The table that decides is in `docs/capabilities.md`; `kelp info` applies it. For what is common to C-grid meshes (`mesh.nemo_grid: cgrid`, `mesh.type: mitgcm`, `oceananigans`, `mom6`, `icon`, `roms`, `lonlat_centre`), see `docs/cgrid_modules.md`. FVCOM files bring wind and ice themselves (`reader: fvcom`, `docs/fvcom.md` §6). Sea ice of ICON-O, MOM6, ROMS and Copernicus Marine files: names and rules in `docs/sea_ice/more_models.md`. On `fesomc` and `oceananigans` there is no stream of sea ice: no `sea_ice`, no ice options of `oil`, no `iceberg` with an `ice_stream`. On `roms` the bed of a module is the moving bed `h + zeta` (`docs/roms/modules.md`).

## Which modules run together

- `buoyancy` + `dvm`: the two speeds are added.
- `biofouling` and `regulated_sinking` each set the whole vertical speed: not with each other, `buoyancy` or `dvm`.
- `windage`, `stokes` and `bgc_traits` go with all of these and with `sea_ice` `two_state`; `bgc_traits` also with `sea_ice` `pure`.
- `windage` + `stokes` (`source: waves`) needs `windage.stokes_attribution`; not with `source: wind_fraction`.
- `sea_ice` `pure`: not with `windage` or `stokes`.
- `oil`: only with `stokes` (`source: waves`); it has wind drag and ice of its own.
- `iceberg`: alone or with `tides`, and without diffusion.
- `tides`: with `windage`, `stokes`, `oil`, `dvm`, `bgc_traits`, `buoyancy`, `biofouling`, `regulated_sinking`, `iceberg`, and `sea_ice`
  `two_state`; not with `sea_ice` `pure`. **Released near a coast, particles can be pushed onto land and lost: tell the
  owner and let them choose the coast setting before the run** (`references/tides.md`, *Near a coast*).
- With `data.eddy_velocity` (FESOM2, 3-D): no `iceberg`, no `buoyancy` with `resuspend`; `oil`, `windage` and `stokes`
  run with a warning (`docs/eddy_velocity.md` §6).

## Steps

1. Choose the module, read its reference file, start from the example configuration it names.
2. Look at the input before writing keys: `ncdump -h` for the variables, their `units` and the time between
   records. KELP converts no units of forcing streams. Records that are far apart give a warning and the run
   goes on (only `dvm` refuses light records more than 3 h apart), so decades on 5-day or monthly output are
   possible; tell the owner what is then too small or missing (`docs/surface_drift/setup.md` §3.3 wind and waves,
   `docs/sea_ice/pure.md` §3 sea ice, `docs/iceberg/inputs.md` §4 icebergs). Raising the interval key only silences
   the warning.
   Wind, waves, sea ice and light come through `data.aux_streams` (`docs/aux_streams.md`).
3. Values that are the owner's choice (settling speed, wind factor, mortality, melt law) are asked for or
   marked as assumed in the handback, with the source. Never invent one silently.
4. Run `kelp info config.yaml`. It refuses a wrong combination with a text that ends in `valid: ...`:
   do what it says, and do not switch a check off. Read its lines on the module: numbers, sub-steps, warnings.
   A layer-crossing warning is often stricter than needed: test with half the step (`docs/running.md`, "Time step").
5. After the run read the last lines of the log (what happened to the particles) and the counters of missing
   input (`*_invalid_*_steps`, `*_missing_steps`, `berg_n_no_*`): they must be small, else the result
   rests on gaps in the forcing.

Under an ice shelf (3-D on a FESOM2 mesh with cavities) a rising particle stays `ALIVE` on the base of the ice whatever `surface_outcome`
says, wind and waves are 0 and it is night: `docs/vertical/ice_shelves.md` §6.5.

An unknown module, an unknown key or a key of another variant is refused at load, unlike in the core
sections. All keys with defaults: `docs/configuration/modules.md` §8.
