---
name: kelp-roms
description: Use when KELP is to track particles on output of ROMS or CROCO (ocean_his / ocean_avg files, LiveOcean, UCLA ROMS, ROMS-AGRIF; layers that follow the bottom, s_rho, Vtransform, zeta, AKs) — which files and keys, seeds under a tide, time step, vertical mixing, rivers and open edges, physics modules — or when a run with `mesh.type: roms` is refused or warns.
---

# ROMS and CROCO output

The guide is **`docs/roms.md`** with one page per question: files and keys (§2), a complete case (§3), depth and `w` (§4), time step and records (§5), mixing (§6),
modules (§7), edges and rivers (§8), messages (§9), what was tested (§10), volumes and exchange of a region (§11). The run setup follows **kelp-run**, the YAML mechanics **kelp-config**.
`numerics.uv_interp` becomes `side` by itself.

## Input checklist

Look at the header of one file (`ncdump -h FILE`):

1. **`u` and `v` with the dimensions of the sides** (`xi_u`, `eta_v`), all layers (`s_rho`). `u_eastward`, `v_northward` do not work.
2. **`zeta` in the same files.** A 3-D run is refused without it.
3. **`h`, `pm`, `pn`, `lon_rho`, `lat_rho`, `mask_rho`, `Cs_w`, `hc`** in the data files or in a grid file. A ROMS history file as `mesh.meshpath` has them all; with CROCO give the grid file (`croco_grd.nc`).
4. **`Vtransform`.** Missing: set `mesh.vertical_transform`. 2 for the UCLA version and for CROCO of today, else ask the user for the input file of the model run. Never try both.
5. **Units of the time.** `seconds since ...` is fine. `second` alone: ask for the date of second 0 (`mesh.time_origin`), or run with `start_time_idx`.
   The clock is taken as UTC. For a model in local time see `data.time_offset` in `docs/roms/files.md` §2; it matters for `dvm` and release hours.
6. **History or averages, how often?** With a tide take hourly history files. A daily mean cost 1.2 km (median) and 5.4 km (90 %) after a day in a tidal fjord. If the user has only daily means, say this.
7. **`CPP_options`**: an ice shelf (`zice`), a moving bed (`SED_MORPH`) or non-hydrostatic CROCO (`NBQ_MASS`) are refused in 3-D.

Real files of ROMS (Rutgers) and of one idealised CROCO run (flat bottom, no coast) were tried. Tell the user of UCLA files, or of CROCO files with a slope and a coast, that theirs would be the first, and check depths and `temp` along the tracks against the files.

## Minimal configuration (3-D)

```yaml
mode:
  Fdrift2D: false
  Fdrift3D: true
numerics:
  dt: 60.0                        # cells of 200 m; 300 s for 7 km
  integrator: rk4
  output_freq: 60
  temporal_interp: true
mesh:
  type: roms
  meshpath: ocean_his_0002.nc     # one history file of the run
data:
  ncinput: ocean_his_*.nc         # file, glob or list; a repeated first record is left out
  inicloud: seeds.dat             # lon lat depth_m (positive down, from the moving surface)
  output_path: tracks.zarr
  time_averaging: instant         # history files and averages alike
time:
  start_time_idx: 0
  n_steps: 1380
  on_exhausted: stop
```

A complete file with vertical mixing and samples: `examples/config_roms.yaml`.

## Traps

- **Time step.** About a tenth of a cell at the strong speeds. `kelp info` warns (`is long for this grid`) only when particles cross whole cells in more than 1 % of them, and names a better step; silence does not mean a good step (`docs/roms/time_step.md` §5 has the errors).
- **Depth counts from the moving surface.** The largest seed depth is `h + zeta` of the first record, not `h`: a seed below the bed at low water never moves. Take the bed from `FlowSampler.bed_depth` (kelp-run, step 2; it needs `time.start_date` and no `windage`, `stokes`, `oil`, `iceberg` or `sea_ice` in the configuration: give it a copy), also for "1 m above the bed". Read `below the floor` in the line `Seeds:`.
- **Cells that fall dry** (`WET_DRY`) need no key; a particle in one waits for the water and stays `alive`. To mark it `beached` while it lies dry: beaching with `criteria: [on_failure, depth]`, `dry_mask_var: dry_rho`, `resuspension: auto`, `min_wet_steps: 1` (`docs/roms/layers.md` §4).
- **The layers always move with `zeta`.** There is no `mesh.moving_layers` here. `z` of a drifting particle changes with the tide and over a slope.
- **`w` of the files is not used and must not be**: it holds the motion along the sloping layers. `data.ncinput_w` and `mode.var_w` are refused.
- **Mixing**: vertical `numerics.diffusion` with `enabled: true`, `scheme: uniform` (or `hastings1970` with a rho-point `var_kh` in 3-D, `docs/diffusion/varying_in_3d.md`), `kh_zonal: 0.0`, `kh_meridional: 0.0`, `az_enabled: true`, `var_az: AKs` (or `AKt`). Not `AKv`: it is the viscosity, and the run only warns. `kelp info` names the variable in `A_z kick:`.
- **`outside: ... left the water at the coast`** at the end counts particles that a long step led onto land, mostly in shallow cells. Take a shorter step or beaching with `on_failure` (`docs/roms/edges.md` §8).
- **`outside` at the end** means left through an open edge, apart from those that line counts. Report the share.
- **Rivers** through a side are found by themselves and counted in the layout line. Rivers from above (`LwSrc`) push no particle.
- **Modules**: `buoyancy`, `dvm`, `biofouling`, `regulated_sinking`, `bgc_traits`, `windage`, `stokes`, `oil`, `sea_ice` (`mode: two_state`, give `z_entrain`), `iceberg` run in 3-D. `buoyancy.resuspend` needs `roughness` (m) or `drag_coefficient`. Sea ice, and `lock` of an iceberg, need `uice`, `vice`, `aice`, `hice` in the files (`docs/sea_ice/more_models.md` §15); without them an iceberg takes `lock: false`.
- **"Add tides to this run"** (`modules.tides`): most ROMS and CROCO files hold the tide already. `SSH_TIDES`, `UV_TIDES` or `POT_TIDES` in `CPP_options` say so; without them look at `zeta` over two days. Do not add it then (`kelp-modules`, `references/tides.md`).
- **Vectors of the files** (wind, stress) point along the axes of the grid; sampled values are not turned.
- **Refused keys**: `mesh.crop_bbox`, `mode.sigma_layer`, `mode.sigma_mean`, `mode.max_levels` in 3-D, `mode.w_source: file`, `mode.w_positive`, `rk45`, `temporal_reconstruction: pchip`, diffusion `em`/`m1`.

## Before the run

`kelp info config.yaml`: compare `mesh layout:` (open edges, rivers) with the model, read `moving layers:`, `Seeds:`, `Run:` and, with mixing, `A_z kick:`. Then follow the launch gate of `kelp-run`.
Its script `w_sign.py` has nothing to check here: w is computed, `mode.w_positive` stays unset. `record0.py` shows whether the first record is a start from rest.
