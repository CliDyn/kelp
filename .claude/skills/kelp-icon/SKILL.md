---
name: kelp-icon
description: Use when KELP is to track particles on output of ICON-O, the ocean of ICON, on its own triangles (ncells, clon, clat, clon_bnds, clon_vertices, u, v, to, so; CMIP6 files of ICON-ESM-LR on grid gn with uo, vo) — which files and keys, 2-D or 3-D, cutting a region, time stamps — or when a run with `mesh.type: icon` is refused or warns. For ICON data on HEALPix use the HEALPix path.
---

# ICON-O output

The guide is **`docs/icon.md`**: what can be read (§1), what the files must hold (§2), keys (§3), triangles and depths (§4), times (§5), modules (§6), messages (§7),
what was tested (§8). The run setup follows **kelp-run**, the YAML mechanics **kelp-config**.

## Input checklist

Look at the headers (`ncdump -h FILE`):

1. **On which grid?** A dimension `ncells` (or `i`, with three corners per cell): this reader. A dimension `cell` or `healpix`, or pixels: `mesh.type: healpix` (`docs/healpix.md`). Axes `lon` and `lat`: `kelp-lonlat`.
2. **`u`, `v`** (CMIP6: `uo`, `vo`) at the centres of the triangles. Only `normal_velocity` or `mass_flux`: not possible, ask for `u` and `v`.
3. **Corners of the triangles**: `clon_vertices` in the grid file, or `clon_bnds`, `vertices_longitude` in the output. One file with them is `mesh.meshpath`.
4. **3-D: all levels.** Files cut at the bottom are not noticed by the reader: ask the user.
   **No missing values in `u`, `v`** (0 on land): name all files of the run in `data.ncinput`, since water that moves in none of them counts as land (`docs/icon.md` §2).
5. **Time stamps.** Means of the model: `data.time_averaging: mean`. Snapshots: `instant`. CMIP6: `data.time_stamp: centre` with `data.time_window: calendar_month`.
6. **Global grid:** `mesh.rotation: fesom2`.
7. **A region:** `cdo sellonlatbox,lon1,lon2,lat1,lat2 in.nc out.nc` for all files with the same box, and one of them as `mesh.meshpath`.

## Minimal configuration (3-D)

```yaml
mode:
  Fdrift2D: false
  Fdrift3D: true
numerics:
  dt: 1800.0                      # below one third of a triangle per step at the strongest current
  integrator: rk2
  temporal_interp: true
  output_freq: 12
mesh:
  type: icon
  meshpath: icon_grid_O.nc
  rotation: fesom2
data:
  ncinput: [ocean_daily_3d_*.nc]
  inicloud: seeds.dat             # lon lat depth_m (positive down)
  output_path: tracks.zarr
  time_averaging: mean
time:
  start_time_idx: 0
  n_steps: 1440
```

A complete file: `examples/config_icon.yaml`.

## Traps

- **`data.ncinput` is needed for the mesh too**, also in 2-D: it says where water is.
- **Edges of a cut are open**: particles leave there and end `outside`. Keep the seeds away from the edge, or cut a larger region.
- **Coast and time step.** A long step can carry a particle onto land, which ends it as `outside`. For questions about the coast take `dt: 900` or less, or `numerics.beaching` with `criteria: [on_failure]` (`docs/icon.md` §6, numbers in §8).
- **Monthly means** carry no eddies: tell the user that tracks spread too slowly. Daily means are better.
- **Coarse runs** move water with parameterized eddies, which are not in `u`, `v`: tell the user.
- **Mixing in 3-D**: horizontal `uniform` (equal `kh_zonal`/`kh_meridional`) or `hastings1970` with a triangle-centre `var_kh` from `data.ncinput` or `data.ncinput_scalars` (`docs/diffusion/varying_in_3d.md`); vertical `az_const` or `diffusion.var_az` (`A_tracer_v_to`, `A_tracer_v_so` of the model — written with unit `kg/kg`, values are in m²/s — or CMIP6 `difvho`, `difvso`, at triangle centres on level interfaces, from `data.ncinput` or `data.ncinput_scalars`; background and convection included; layer centres refused, viscosities warn; `docs/icon.md` §6).
- **Sea ice** of CMIP6 (`siu`, `siv`, `siconc`, `sithick`): `reader: icon` as a stream, or the velocity of a 2-D run with `modules.sea_ice`; block in `docs/sea_ice/more_models.md` §15.
- **Refused keys**: `mesh.crop_bbox`, `mode.var_w`, `mode.var_eta`, `mode.w_positive`, `mode.sigma_layer`, `mode.sigma_mean`, `data.ncinput_w`.
- Tell the user what was not tried on output of the model (`docs/icon.md` §8).

## Before the run

`kelp info config.yaml`: `mesh layout:` names the triangles, the wet ones, the levels and the open edges at the end of the file (0 on a global grid), `Time range:` the dates, `Seeds:` the seeds on land or
below the floor. Then follow the launch gate of `kelp-run`.
