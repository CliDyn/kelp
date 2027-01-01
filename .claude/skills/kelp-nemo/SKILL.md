---
name: kelp-nemo
description: Use when KELP is to track particles on NEMO output (ORCA family, regional NEMO configs, GYRE, crops of them) — adapting the model files to a config (mesh_mask vs domain_cfg, which variables, file names without a grid_T token, halo / fold / crop detection, partial cells, z* output, 360-day calendars) or when a NEMO run is refused, opens the wrong variable or loses particles at the edge.
---

# Adapting NEMO output to a KELP run

Authoritative references: **`docs/nemo.md`** (index of the C-grid path, layouts,
3-D mixing, refusals, validation), **`docs/cgrid_modules.md`** (physics modules,
bed and coast rules common to all C-grid meshes), **`docs/nemo/moving_layers.md`** (layers that move with the
sea surface), and **`docs/configuration.md`** (keys `mesh.nemo_grid`,
`nemo_partial_cells`, `data.ncinput`, `ncinput_u/v`, `ncinput_scalars`). This skill is the
adaptation workflow. The run itself follows **kelp-run**; the YAML mechanics
**kelp-config**.

Use `mesh.nemo_grid: cgrid` (exact C-grid, 2-D and 3-D) for any real NEMO
output. The default `tpoint` path is 2-D, E/N-aligned grids only.
`numerics.uv_interp` is set to `side` automatically: do not set another interpolator.

## Input checklist

1. **Mesh file** (`mesh.meshpath`): a `mesh_mask.nc` or a `domain_cfg.nc`.
   Needed: `glamf`, `gphif`, `tmask` (a `domain_cfg` without `tmask`: the mask is
   built from `bottom_level`, and `top_level` and `e3t_1d` must be there), the T coordinates (`glamt/gphit` or
   `nav_lon/nav_lat`), `e2u`, `e1v` (2-D runs do without). 3-D also: `e3t_1d`, `e1t`, `e2t`, and
   `e3t_0`, `e3u_0`, `e3v_0` (partial cells; without them full reference
   cells are assumed — wrong on zps output, check `VertCoord` / `ncdump -h`).
   A 2-D run uses the surface faces only: a 3-D `mesh_mask` / `domain_cfg`
   gives the same trajectories as its 2-D form.
   Only published output (CMIP6) and no mesh file: `docs/nemo/preparing_files.md` has the scripts and the checks.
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
   3-D diffusion and the waves of `modules.buoyancy.resuspend` require `shrunk` (refused with `porous`).
   In 3-D, `diffusion.scheme: uniform` (one number, `kh_zonal == kh_meridional`) or `hastings1970` with a cell-centre `var_kh` (from `data.ncinput` or `data.ncinput_scalars`; `docs/diffusion/varying_in_3d.md`) and vertical
   mixing (`diffusion.az_enabled: true` with `az_const` or W-point `var_az`)
   run on `[z_top, bed]` (`bed = floor - 1e-3 m`): kicks into dry cells, across
   land or a closed raster border (`docs/beaching.md` section 7), or below the
   end cell's bed are rejected (keeping the projected end-of-flow position),
   and `A_z` goes linearly to zero at each cell's actual floor (including
   partial and thick bottom cells). With `var_az`,
   `numerics.diffusion.az_dt_sub_max` defaults to `300.0` s
   (`docs/diffusion.md` section 7, `docs/nemo/vertical_and_mixing.md` section 4b).
6. **Layers that move with the sea surface** (z*/vvl; a 3-D run). Look for `e3t`
   in the grid_T files and for `e3u`, `e3v` in grid_U and grid_V
   (`ncdump -h`), under exactly these names.
   - `e3t` changes in time: KELP moves the layers by itself
     (`mesh.moving_layers: auto`). All depths, seeds included, then count from
     the moving surface.
   - `e3u`, `e3v` missing: set `mesh.nemo_side_thickness` from the NEMO version
     of the output: `layer` for 3.6 to 4.0.6; `column` for 5.x, for 4.2 with
     `key_qco`, and for 4.0.7 / 4.2 with `nn_vvl_interp = 2` in `nam_vvl`. The
     default `layer` is wrong for these. Ask for the namelist when unsure.
   - `e3t` missing on a shelf or in an estuary: tell the user that the
     transports are off by about tide height / depth, and that the model run can write `e3t`.
   - Read the line `moving layers:` of `kelp info` and act on its warnings
     (`docs/nemo/moving_layers.md`).
   - The statistic `w` is refused, and particles cross fixed depth edges with the tide.
7. **Seeds**: `lon lat depth_m` with depth positive down (3-D). A seed on land
   ends `OUTSIDE` in the step of its release. A particle in water that meets a
   shallower cell without its layer goes along the closed side (a wall), and one
   that sinks below its floor is put on `floor - 1 mm`, also without a module
   (`docs/vertical/bounds.md` §4); only a seed placed below a wet cell's floor
   stays there (`ALIVE`, zero velocity) unless a physics module or diffusion
   kick moves it to the bed. Check seed cells against the mesh's `tmask` first.
8. **Arctic / transpolar**: add `mesh.rotation: fesom2` (cells degenerate above
   ~88 N; the reader warns).

## Variable names → config keys

| NEMO name(s) | what | kelp |
|---|---|---|
| `uo`, `vozocrtx`, `uos` (grid_U) | zonal velocity | auto alias; `mode.var_u` for others |
| `vo`, `vomecrty`, `vos` (grid_V) | meridional velocity | auto alias; `mode.var_v` |
| `wo`, `vovecrtz` (grid_W) | model W | not used (continuity W); `ncinput_w` is refused, `mode.var_w` and `mode.w_positive` are ignored |
| `votkeavt`, `avt`, `difvho` (grid_W) | vertical diffusivity `A_z` on W points | `numerics.diffusion.var_az` with the `grid_W` file in `data.ncinput_scalars` (`cgrid` 3-D only; W velocity is never read) |
| `ssh`, `zos`, `sossheig`, `sshn` | free surface | auto alias; `mode.var_eta` |
| `votemper`, `thetao`, `thetao_con`, `toce` | temperature | `mode.sample_vars` — EXACT name in grid_T, no alias |
| `vosaline`, `so`, `so_abs`, `soce` | salinity | `mode.sample_vars` — exact name |
| `e3t_0`, `e3t_1d`, `e3u_0`, `e3v_0` | layer thicknesses at rest | mesh file |
| `e3t` (grid_T), `e3u` (grid_U), `e3v` (grid_V) | layer thicknesses at each record | read by these names when the layers move; `thkcello` is not read |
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
variables refuse) and return the value of the particle's T-cell, in 3-D linear in depth between
the centres of its layers (`numerics.sample_interp: nearest`: the value of the layer), NaN on land
(3-D: also at or below the column's floor, where the velocity is zero).

`mode.uv_vertical: linear` makes u and v linear in depth too: take it for tracks near the surface and in
strong shear, keep the default `layer` for transports and volumes (`docs/vertical/uv_in_depth.md` §2.1).

## Physics modules and beaching

Which physics modules run on NEMO `cgrid` in 2-D and 3-D, what they read from the cell and bed (`floor - 1 mm`), how coast and open edges work, and YAML examples stand in **`docs/cgrid_modules.md`**.

NEMO-specific points to check before running:

- **Auxiliary streams**: use `reader: cf_latlon`, or `reader: healpix` for fields on HEALPix pixels (`docs/aux_streams/healpix.md`), for wind, waves, or radiation; `reader: nemo` streams carry sea ice on the run's own C-grid only (plain non-ice fields on `reader: nemo` are refused; `docs/aux_streams.md` §3).
- **Sea ice and icebergs**: ice speeds must be the normal speeds at the U and V points (cell-centre speeds are refused; `docs/sea_ice/cgrid.md` §14). For icebergs in 2-D, a `zps` mesh file without `e3t_0`, `e3u_0`, `e3v_0` gives full reference cell floors that are too deep for grounding (`docs/iceberg/inputs.md` §7, `docs/iceberg/physics.md` §2.7).
- **Beaching**: `numerics.beaching` runs in 2-D and 3-D with `on_failure` in `criteria` (alone or with `coastal_element` or `stochastic`; `use_eta`, `zone_depth`, and `depth` without `dry_mask_var` are refused; `resuspension: never` required with `oil`; no effect on `iceberg`; `docs/beaching.md` section 6). In runs with wind, waves, ice, oil or horizontal diffusion KELP checks the straight line of a step against the coast (`docs/beaching.md` section 7); with currents only it looks at the end of the step alone. Keep `numerics.dt` short against the scales of the flow and the coast because a stopped step ends at its start position (`docs/cgrid_modules.md` section 3).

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
- **A `sample_vars` typo** is refused by `kelp info` and at the start of a run, not silently dropped.
- **Refused combinations**: `mode.w_source: file`, `data.eddy_velocity`, `rk45`, `temporal_reconstruction: pchip`, `em`/`m1`,
  unequal `kh_zonal` and `kh_meridional` in 3-D, 3-D diffusion with
  `nemo_partial_cells: porous`, beaching without `on_failure` or with `use_eta` /
  `zone_depth` or `depth` without `dry_mask_var`,
  `mode.max_levels` below the mesh's full
  interface count in 3-D, `Fdrift3D` / `var_az` / `ncinput_scalars` with
  `tpoint`, `var_az` not on W points or with missing values in wet cells at a
  starting record, `iceberg` with diffusion or another module or `boundaries_as_coast: true`, and plain (non-ice) auxiliary fields on a
  `reader: nemo` stream. Euler / RK2 /
  RK4 only.
- **Particles on land**: a seed on land, and a particle whose step ends in a dry
  cell or crosses land, ends `OUTSIDE` (the end of the run counts them); with
  beaching the latter strands as `BEACHED`. Use a shorter `dt`, or
  `numerics.beaching` (`criteria: [on_failure]`, `resuspension: auto`,
  `min_wet_steps: 1` to hold particles at the coast). In 3-D, horizontal
  diffusion kicks into a dry cell, across land or a closed raster border, or
  below the end cell's bed are rejected (`docs/nemo/vertical_and_mixing.md`
  section 4b, `docs/beaching.md` section 7).
- **Discrete mode** (`temporal_interp: false`): `dt` must equal the record step.
  Use `temporal_interp: true` to sub-step.
- A run cost: ORCA05 global 3-D, ~9000 particles: ~14 ms per RK4 step on 4
  threads (`docs/nemo/refusals.md` §8; measure on your machine with `kelp-bench`).
  Leave `numerics.elem_search` unset on C-grid runs: KELP selects `walk`
  automatically in 2-D and 3-D (there is no whole-step kernel on cell sides,
  results are bit-identical to `local`, and outputs write `elem_search = "walk"`
  and `restart_elem`; `docs/localization.md` section 7).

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

For 3-D set `mode.Fdrift2D: false` and `mode.Fdrift3D: true`, add
`mesh.nemo_partial_cells`, seed depths, and check the layers (point 6); the template is
`examples/config_nemo_cgrid_3d.yaml`. Check `kelp info config.yaml` before the
run: layout line, number of cells, first and last record time.
