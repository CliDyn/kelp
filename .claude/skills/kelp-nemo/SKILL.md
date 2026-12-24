---
name: kelp-nemo
description: Use when KELP is to track particles on NEMO output (ORCA family, regional NEMO configs, GYRE, crops of them) — adapting the model files to a config (mesh_mask vs domain_cfg, which variables, file names without a grid_T token, halo / fold / crop detection, partial cells, z* output, 360-day calendars) or when a NEMO run is refused, opens the wrong variable or loses particles at the edge.
---

# Adapting NEMO output to a KELP run

Authoritative references: **`docs/nemo.md`** (what the C-grid path does, layouts,
3-D mixing, refusals, validation) and **`docs/configuration.md`** (keys `mesh.nemo_grid`,
`nemo_partial_cells`, `data.ncinput`, `ncinput_u/v`, `ncinput_scalars`). This skill is the
adaptation workflow. The run itself follows **kelp-run**; the YAML mechanics
**kelp-config**.

Use `mesh.nemo_grid: cgrid` (exact C-grid, 2-D and 3-D) for any real NEMO
output. The default `tpoint` path is 2-D, E/N-aligned grids only.
`numerics.uv_interp` is set to `side` automatically: do not set another interpolator.

## Input checklist

1. **Mesh file** (`mesh.meshpath`): a `mesh_mask.nc` or a `domain_cfg.nc`.
   Needed: `glamf`, `gphif`, `tmask` (a `domain_cfg` without `tmask`: the mask is
   built from `bottom_level`), the T coordinates (`glamt/gphit` or
   `nav_lon/nav_lat`), `e2u`, `e1v`. 3-D also: `e3t_1d`, `e1t`, `e2t`, and
   `e3t_0`, `e3u_0`, `e3v_0` (partial cells; without them full reference
   cells are assumed — wrong on zps output, check `VertCoord` / `ncdump -h`).
   A 2-D run uses the surface faces only: a 3-D `mesh_mask` / `domain_cfg`
   gives the same trajectories as its 2-D form.
2. **Velocity, scalar, and `A_z` files**: u in grid_U, v in grid_V; T/S and `ssh`
   in grid_T. W velocity is NOT read: the reader computes it from continuity
   (equal to the model's W on ORCA05), and `data.ncinput_w` is refused.
   Variables that live outside `data.ncinput` (temperature, salinity, BGC
   tracers, or a W-point vertical diffusivity field `diffusion.var_az` such as
   `votkeavt`, `avt`, or `difvho` in a `grid_W` file) can be supplied via
   `data.ncinput_scalars` (`nemo_grid: cgrid` only): `data.ncinput` wins if a
   variable is present there, remaining variables are grouped per variable from
   the files of `data.ncinput_scalars` that hold them, horizontal size must
   match grid_U, and timestamps must match grid_U record for record. The reader
   never searches for a neighbouring `grid_W` file on its own, and the vertical
   velocity of a `grid_W` file in `data.ncinput_scalars` is never read.
3. **File names**: the reader finds grid_U/V by swapping the `grid_T` token in
   the `data.ncinput` name. Files without that token (crops, renamed
   files): set `data.ncinput_u`, `ncinput_v` explicitly. Each of `ncinput`,
   `ncinput_u`, `ncinput_v`, and `ncinput_scalars` takes a file, a glob, or a
   list of files and globs (glob entries inside a list expand in place, sorted);
   several files per grid or variable join along time (each file may carry its
   own epoch; the joined axis must be strictly increasing). `kelp info` lists
   variables opened from `data.ncinput_scalars` under `Separate files:`.
4. **Halo / fold / crop**: nothing to set. The layout is detected from the
   coordinates, printed at load and by `kelp info` (`mesh layout:`), and written
   as the output attribute `mesh_layout`: read that line.
   A crop (the file's `Iperio/NFold/NFtype` attributes claim more than the raster
   has) gets OPEN edges: a particle that reaches one is absorbed and ends
   `OUT_OF_BOUNDS` or `INTERPOLATION_FAILED`; count both as exits.
   Land-processor-eliminated output (zero-filled coordinate tiles) is refused:
   rebuild the global files (`rebuild_nemo`) first.
5. **Vertical and 3-D mixing**: `zco`/`zps` only. s-coordinates and ice-shelf
   cavities are refused. Partial cells: `mesh.nemo_partial_cells: shrunk`
   (NEMO <= 4.2) or `porous` (NEMO 5); only the depth in metres differs, and
   3-D diffusion requires `shrunk` (`porous` with 3-D diffusion is refused).
   z*/vvl output (a time-varying `e3t` in grid_T): a warning with the
   deviation, fixed `e3*_0` geometry is used (transports off by ~eta/H) --
   decide whether that is acceptable; there is no real z* yet. In 3-D,
   `diffusion.scheme: uniform` with `kh_zonal == kh_meridional` and vertical
   mixing (`diffusion.az_enabled: true` with `az_const` or W-point `var_az`)
   run on `[z_top, bed]` (`bed = floor - 1e-3 m`): kicks into dry cells, over a
   closed raster border, or below the end cell's bed are rejected (keeping the
   projected end-of-flow position), and `A_z` goes linearly to zero at each
   cell's actual floor (including partial and thick bottom cells). With
   `var_az`, `numerics.diffusion.az_dt_sub_max` defaults to `300.0` s
   (`docs/diffusion.md` §7, `docs/nemo.md` §4b).
6. **Seeds**: `lon lat depth_m` with depth positive down (3-D). A seed on land
   stays put with zero velocity without a physics module and without beaching
   (with a module or beaching, it ends `OUTSIDE`); in a 3-D run with a
   diffusion kick (`Kh > 0` or vertical mixing active), a seed below a wet
   cell's floor moves up to the bed on its first step and drifts thereafter.
   Check seed cells against the mesh's `tmask` first.
7. **Arctic / transpolar**: add `mesh.rotation: fesom2` (cells degenerate above
   ~88 N; the reader warns).

## Variable names → config keys

| NEMO name(s) | what | kelp |
|---|---|---|
| `uo`, `vozocrtx`, `uos` (grid_U) | zonal velocity | auto alias; `mode.var_u` for others |
| `vo`, `vomecrty`, `vos` (grid_V) | meridional velocity | auto alias; `mode.var_v` |
| `wo`, `vovecrtz` (grid_W) | model W | not used (continuity W); `ncinput_w` is refused |
| `votkeavt`, `avt`, `difvho` (grid_W) | vertical diffusivity `A_z` on W points | `numerics.diffusion.var_az` with the `grid_W` file in `data.ncinput_scalars` (`cgrid` 3-D only; W velocity is never read) |
| `ssh`, `zos`, `sossheig`, `sshn` | free surface | auto alias; `mode.var_eta` |
| `votemper`, `thetao`, `thetao_con`, `toce` | temperature | `mode.sample_vars` — EXACT name in grid_T, no alias |
| `vosaline`, `so`, `so_abs`, `soce` | salinity | `mode.sample_vars` — exact name |
| `e3t`, `e3t_0`, `e3t_1d`, `e3u_0`, `e3v_0` | layer thicknesses | mesh file (`e3t` in grid_T: z* check only) |
| `glamf`, `gphif`, `glamt`, `gphit`, `nav_lon`, `nav_lat` | F / T coordinates | mesh file; F coordinates are required |
| `e2u`, `e1v`, `e1t`, `e2t` | model face / cell widths | mesh file |
| `tmask`, `bottom_level`, `top_level` | wet mask | mesh file (`mesh_mask` / `domain_cfg`) |
| `sivelu`, `iicevelu`, `siu` / `sivelv`, `iicevelv`, `siv` | sea-ice velocity at U and V points | `mode.var_u`/`var_v` (`pure`) or `data.aux_streams.<name>` `u`/`v` (`two_state`, `oil`, `iceberg`; cell-centre speeds are refused) |
| `siconc`, `ileadfra` / `sithic`, `sithick`, `sivol`, `sivolu` | sea-ice concentration / thickness or volume on T points | `modules.sea_ice.conc_var` (+ `thickness_var`/`volume_var`) or stream `conc` (+ `thickness`/`volume`) |
| `time_counter` | time axis | automatic; record times via `data.time_averaging` or `time_stamp`/`time_window`/`time_offset` |

Density from temperature and salinity (`statistics.derived`, `sigma2`) and seawater physics modules
(`modules.buoyancy` settling laws, `modules.biofouling`, `modules.oil`): set `data.ts_convention` from the run's
namelist (`nameos`), not from the variable names: `teos10` for `ln_teos10` (Conservative Temperature and Absolute
Salinity, e.g. `thetao_con`, `so_abs`), the default `eos80` for `ln_eos80` (potential temperature, practical salinity).

`sample_vars` and `statistics.variables` accept T-point fields only (U/V/W/F-point
variables refuse) and return the T-cell value, NaN on land (3-D: also at or below the
column's floor, where the velocity is zero).

## Physics modules and beaching

In 3-D (`mesh.nemo_grid: cgrid`, `mode.Fdrift3D: true`), `buoyancy` (constant speeds and settling laws), `dvm`,
`biofouling`, `regulated_sinking`, `bgc_traits`, `windage`, `stokes` (`source: waves`, with `cf_latlon`
auxiliary streams), `oil` (with `cf_latlon` wind/waves and optional `reader: nemo` sea-ice stream;
`docs/oil/setup.md` §6.5), `sea_ice` (`mode: two_state` with a `reader: nemo` sea-ice stream on the run's own
mesh), and `iceberg` (alone, forward, diffusion off, with `cf_latlon` wind and `reader: nemo` sea ice;
`docs/iceberg/inputs.md` §7) run on the containing cell's floor (held 1 mm above the floor for water-column modules;
for icebergs, grounding uses the cell floor with elevation 0 m, and a `zps` mesh file without `e3t_0`, `e3u_0`,
`e3v_0` gives full reference cells in 2-D, too deep for grounding; a particle clamped `ALIVE` moves with the bottom
current on a flat floor but stops at the next step up, whereas waves and wind can lift a particle at the bed over a
bottom step), cell layer thickness, and cell scalars (linear in time; lowest wet layer holds at the bed; land is never
valid; one thin partial bottom cell sets `dz_min` for `dvm` sub-steps and layer guards). In 2-D (`mode.Fdrift2D:
true`), `windage`, `stokes` (with `cf_latlon` auxiliary streams and optional `uniform` horizontal diffusion),
`bgc_traits`, `oil`, `sea_ice` (`mode: pure` using ice speeds as the run's own velocity, or `mode: two_state` with
a `reader: nemo` sea-ice stream), and `iceberg` (alone, forward, diffusion off, surface settings) run. For sea ice on NEMO C-grid, the ice speeds must be the normal speeds at the U
and V points (files with speeds at the cell centres are refused); YAML snippets and cell rules stand in
`docs/sea_ice/cgrid.md` §14 and `docs/iceberg/inputs.md` §7. With any physics module (except `iceberg`, which slides along closed sides, leaves through open edges as `OUTSIDE`, refuses `boundaries_as_coast: true`, and ignores `numerics.beaching`) and beaching off, a particle whose step (drift plus any diffusion
kick) ends in a land cell becomes `OUTSIDE` / `OUT_OF_BOUNDS` at its step-start position and a particle released on
land ends at once, with both counts printed at the end of the run (`docs/nemo.md` §5b). With `numerics.beaching`
enabled (`criteria` must include `on_failure`, alone or with `coastal_element` or `stochastic`; `depth`, `use_eta`,
`dry_mask_var`, and `zone_depth` are refused on fixed levels; `docs/beaching.md` §6; `resuspension: never` required
with `oil`), steps ending on land (in a dry cell or over a closed border of the raster) strand as `BEACHED` (reason
`NONE`) at the step-start position in both 2-D and 3-D, with or without modules, while open edges of a crop stay
`OUTSIDE` and seeds on land stay `OUTSIDE`. Choose `numerics.dt` so one step moves a particle by less than one cell
width, because a step that jumps over a narrow strip of land and ends in water is not detected. Still refused on NEMO
C-grid: plain (non-ice) auxiliary fields on `reader: nemo` streams (use `reader: cf_latlon` for wind,
waves, light, or other auxiliary scalars), `sea_ice` `mode: pure` in 3-D or with diffusion, and `iceberg` with
diffusion, another module, or `boundaries_as_coast: true`.

## Pitfalls

- **Land values**: files carry 0 or NaN on land; both are fine, the closed
  faces are zeroed from `tmask`. Do not pre-fill or mask the files.
- **Calendars**: XIOS spellings `360d`, `365d`, `366d` are accepted and mapped
  to `360_day`, `noleap`, `all_leap`. A 360-day run starts with the model's
  dates: use `time.start_date` in the same calendar, and a record step that is
  a whole number of days (NEMO/XIOS stamps a mean at the CENTRE of its window,
  `time_counter == time_centered`: use `time_stamp: centre` + `time_window:
  calendar_month` (or e.g. `"5 d"`), not `time_averaging: mean`, which assumes
  window-end stamps and places records half a window early; snapshots:
  `time_stamp: instant` + `time_window` = the cadence).
- **Stale halos** (older NEMO, copies in `e3t_0`, u, v): a halo or fold copy that
  differs from its canonical point refuses the mesh or the record; it means a
  wrong grid file for the output, not a kelp problem.
- **A `sample_vars` typo** is caught at the startup probe, not silently dropped.
- **Refused combinations**: `rk45`, `temporal_reconstruction: pchip`, `em`/`m1`,
  unequal `kh_zonal` and `kh_meridional` in 3-D, 3-D diffusion with
  `nemo_partial_cells: porous`, beaching without `on_failure` or with `depth` /
  `use_eta` / `dry_mask_var` / `zone_depth`, `elem_search: walk` in 3-D,
  `mode.uv_vertical: linear`, `mode.max_levels` below the mesh's full
  interface count in 3-D, `Fdrift3D` / `var_az` / `ncinput_scalars` with
  `tpoint`, `var_az` not on W points or with missing values in wet cells at a
  starting record, `iceberg` with diffusion or another module or `boundaries_as_coast: true`, and plain (non-ice) auxiliary fields on a
  `reader: nemo` stream. Euler / RK2 /
  RK4 only.
- **Particles on land without physics modules and without beaching**: in 2-D, a
  seed on land or a diffusion kick onto the first dry cell stays `ALIVE` without
  a current (only later kicks move it); filter post hoc, or enable
  `numerics.beaching` (`criteria: [on_failure]`, `resuspension: auto`,
  `min_wet_steps: 1` to hold particles at the coast). In 3-D, horizontal
  diffusion kicks into a dry cell, over a closed raster border, or below the end
  cell's bed are rejected (`docs/nemo.md` §4b), and when `3 sqrt(2 Kh |dt|)`
  exceeds the shortest wet-cell edge the run warns. With physics modules
  (beaching off) a particle in a dry cell ends `OUTSIDE`; with beaching it
  strands as `BEACHED`.
- **Discrete mode** (`temporal_interp: false`): `dt` must equal the record step.
  Use `temporal_interp: true` to sub-step.
- A run cost: ORCA05 global 3-D, ~9000 particles: ~14 ms per RK4 step on 4
  threads (`docs/nemo.md` §8; measure on your machine with `kelp-bench`).

## Minimal config (2-D surface, ORCA output)

```yaml
mode:
  Fdrift2D: true
  # sample_vars: [thetao, so]
numerics: {dt: 3600.0, integrator: rk4, output_freq: 24, temporal_interp: true}
mesh:
  type: nemo
  nemo_grid: cgrid
  meshpath: path/to/mesh_mask.nc       # or domain_cfg.nc
  # rotation: fesom2                    # Arctic
data:
  ncinput: path/to/EXP_*_grid_T_*.nc   # grid_U / grid_V siblings by the grid_T token
  # ncinput_u: path/to/EXP_U_*.nc      # when the names lack the token
  # ncinput_v: path/to/EXP_V_*.nc
  inicloud: seeds.dat
  output_path: ./.tmp/nemo_tracks.zarr
  time_averaging: instant               # means: time_stamp: centre + time_window instead
time: {start_time_idx: 0, n_steps: 240, on_exhausted: stop}
```

For 3-D set `mode.Fdrift3D: true` (and drop `Fdrift2D`), add
`mesh.nemo_partial_cells`, seed depths; the template is
`examples/config_nemo_cgrid_3d.yaml`. Check `kelp info config.yaml` before the
run: layout line, number of cells, first and last record time.
