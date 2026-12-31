---
name: kelp-mom6
description: Use when KELP is to track particles on output of MOM6 (ocean_static.nc, umo, vmo, uo, vo, ssh, z_l, z_i, geolon_c, xq, yq; regional runs such as those of NOAA, global runs, CMIP6 files such as those of GFDL-CM4) — which files and keys, 2-D or 3-D, the reference density, cutting a region, times of means — or when a run with `mesh.type: mom6` is refused or warns.
---

# MOM6 output

The guide is **`docs/mom6.md`**: what can be read (§1), what the model must write (§2), keys (§3), depths and steps of the bed (§4), times (§5), modules (§6), messages (§7),
what was tested (§8). The run setup follows **kelp-run**, the YAML mechanics **kelp-config**.

## Input checklist

Look at the headers (`ncdump -h FILE`):

1. **The static file** (`ocean_static.nc`): `geolon`, `geolat`, `geolon_c`, `geolat_c`, `deptho`, `areacello`, `dyCu`, `dxCv`, `wet_u`, `wet_v`.
2. **3-D: `umo`, `vmo` on `z_l`, with `z_i`, and `ssh`.** On `zl` (layers of the model) or `rho2_l` a 3-D run is not possible: ask for output of the module `ocean_model_z`.
   Only `uo`, `vo`: works, but the eddy transports are missing and the vertical velocity is poor (3 to 4 m/day left over at the surface, `docs/mom6.md` §8); tell the user, and draw no conclusions on depth.
3. **2-D: `ssu`, `ssv`**, else the top level of `uo`, `vo` (on `z_l` from the surface down or on `zl`, not on density).
4. **`mesh.rho0`**: `RHO_0` in `MOM_parameter_doc.all` of the run. Not at hand: 1035.0, with the files of `uo` and `vo` in `data.ncinput` as well; the run then compares and warns.
5. **Region or globe.** A global file is closed around the Earth and folded in the north by the reader (`docs/mom6.md` §1.1); set `mesh.rotation: fesom2` and look for "closed around the Earth, folded in the north" in `mesh layout:`.
   Files of CMIP6 (`gn` only, never `gr`): `mesh.meshpath` is the file of `deptho`, there is no static file (§1.2). For a region cut the static file and the output with the same rows and columns. When `xq` has one point more than `xh`, keep one more in the cut:
   `ncks -d xh,200,399 -d xq,200,400 -d yh,400,599 -d yq,400,600`.
6. **`cell_methods`** with `time: mean`: `data.time_stamp: centre` and `data.time_window`. Snapshots: `data.time_averaging: instant`. Never `time_averaging: mean`.

## Minimal configuration (3-D)

```yaml
mode:
  Fdrift2D: false
  Fdrift3D: true
numerics:
  dt: 1800.0                      # below one cell per step at the strongest current
  integrator: rk2
  temporal_interp: true
  output_freq: 12
mesh:
  type: mom6
  meshpath: ocean_static.nc
  rho0: 1035.0
data:
  ncinput: [ocean_daily_z.*.nc, ocean_daily.*.nc]
  inicloud: seeds.dat             # lon lat depth_m (positive down, from the moving surface)
  output_path: tracks.zarr
  time_stamp: centre
  time_window: calendar_day
time:
  start_time_idx: 0
  n_steps: 1440
```

A complete file: `examples/config_mom6.yaml`.

## Traps

- **`zos` is not `ssh`**: its mean over the area was taken away. It is refused.
- **Edges of a cut are open**: particles leave there and end `outside`. Keep the seeds away from the edge, or cut a larger region.
- **Monthly means** carry no eddies: tell the user that tracks spread too slowly. Daily means are better.
- **Mixing in 3-D**: horizontal `uniform` (equal `kh_zonal`/`kh_meridional`) or `hastings1970` with a cell-centre `var_kh` from `data.ncinput` or `data.ncinput_scalars` (`docs/diffusion/varying_in_3d.md`); vertical `az_const` or `diffusion.var_az` (`Kd_interface`, `Kd_heat`, `Kd_salt`, CMIP6 `difvho`, `difvso` on remapped `z_i` from `ocean_model_z`, in `data.ncinput` or `data.ncinput_scalars`; native `zi` and layer-centre `Kd_layer` on `z_l` are refused, viscosities warn; `docs/mom6.md` §6).
- **Sea ice** (SIS2: `siu`, `siv`, `siconc`, `sithick`): `reader: mom6` as a stream, or the velocity of a 2-D run with `modules.sea_ice`; the ice files cut to the same rows and columns; block in `docs/sea_ice/more_models.md` §15. Monthly means make the ice too slow: tell the user.
- **Refused keys**: `mesh.crop_bbox`, `mode.var_w`, `mode.w_positive`, `mode.sigma_layer`, `mode.sigma_mean`, `data.ncinput_w`.
- Tell the user what was tried on synthetic files only (`docs/mom6.md` §8): output that is not symmetric, snapshots, `ssu` and `ssv`.

## Before the run

`kelp info config.yaml`: `mesh layout:` names the layout and the open sides at the edge, `moving layers:` the range of the stretch, `transports:` the share brought above the bed (more than a
few per cent: the static file is of another run), `Time range:` the dates at the centre of the windows, `Seeds:` the seeds on land or below the floor. Then follow the launch gate of `kelp-run`.
