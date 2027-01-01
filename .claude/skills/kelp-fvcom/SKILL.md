---
name: kelp-fvcom
description: Use when KELP is to track particles on output of FVCOM (siglay, siglev, nv, omega, zeta, wet_nodes; coastal and lake forecasts such as those of NOAA, files of the surface or of averages) — which files and keys, 2-D or 3-D, projections, tidal flats, vertical mixing, physics modules — or when a run with `mesh.type: fvcom` is refused or warns.
---

# FVCOM output

The guide is **`docs/fvcom.md`**: files (§1), 2-D runs (§2), depth and vertical velocity (§3), times (§4), tidal flats (§5), modules, wind and ice of the files, mixing (§6),
messages (§7), what was tested (§8), a check of new files (§9). The run setup follows **kelp-run**, the YAML mechanics **kelp-config**.

## Input checklist

Look at the header of one file (`ncdump -h FILE`):

1. **`lon`, `lat`, `h`, `nv`** in the file for `mesh.meshpath`; any output file of the run has them. Without longitudes and latitudes no run is possible.
2. **3-D: `u`, `v`, `omega`, `zeta`, `siglev`.** No `omega`: `mode.w_source: continuity` computes it from `u` and `v`; tell the user that rivers and rain are not in it and that it is wrong at the nodes of the open boundary (`docs/fvcom.md` §3). Never `mode.var_w: ww`.
3. **`CoordinateSystem`.** `GeoReferenced`: nothing to do. `Cartesian`: the reader turns the speeds itself; the mesh file needs `x` and `y` of the nodes. Missing: ask the user.
4. **Title.** `Average output file!` means averages: `data.time_averaging: mean`. Else `instant`.
5. **`wet_nodes`**: the model has tidal flats. Set the block of `docs/fvcom.md` §5, and ask for `MIN_DEPTH` in the namelist of the model.
6. **Only `u_surface`, `v_surface`, or only `ua`, `va`**: a 2-D run. The surface pair is found by itself; `ua`, `va` need `mode.var_u`, `mode.var_v` (always both keys). `mode.sigma_layer` and `mode.sigma_mean` need files with layers.
7. **Files nobody has used with KELP yet**, records about hourly: recommend the check of `docs/fvcom.md` §9 (eight records, seconds), above all when the question is about the shore. It tells whether the speeds balance the water; where they do not,
   particles gather at the shore without a physical reason. Give the user the two numbers beside those of the table.

## Minimal configuration (3-D)

```yaml
mode:
  Fdrift2D: false
  Fdrift3D: true
numerics:
  dt: 300.0                       # about a tenth of a triangle at the strong currents
  integrator: rk2
  w_interp: barycentric
  temporal_interp: true
  output_freq: 12
mesh:
  type: fvcom
  meshpath: fvcom_0001.nc         # one output file
data:
  ncinput: fvcom_*.nc             # file, glob or list; a record two files share is taken once
  inicloud: seeds.dat             # lon lat depth_m (positive down, from the moving surface)
  output_path: tracks.zarr
  time_averaging: instant
time:
  start_time_idx: 0
  n_steps: 288
```

A complete file with vertical mixing and samples: `examples/config_fvcom.yaml`.

## Traps

- **Depth counts from the moving surface**, and a drifting particle keeps its place among the levels: its `z` changes with the tide and over a slope.
- **Thin water.** A warning about `numerics.Dmin` means that wet nodes are shallower than 0.5 m: set `numerics.Dmin` to `MIN_DEPTH` and `numerics.z0b_min` below it.
- **Beaching on flats** needs `use_eta: true`. Without it the depth is the one below the zero level, and a flat above that level stays dry at high water.
- **The mask is `dry_nodes`**, which the reader makes. `wet_nodes` has the opposite sense and is refused.
- **Vertical mixing**: `var_az: kh`, not `km`. The constant background of the model (`UMOL`) is not in the files.
- **Levels that depend on the depth** (`GENERALIZED`) run in 3-D; `kelp info` prints `each node with levels of its own`. Keep `w_interp: barycentric`; cutting the column with `mode.max_levels` and `mode.sigma_mean` are refused.
- **Wind and ice of the files** (`uwind_speed`, `vwind_speed`; `uuice`, `vvice`, `aice`, `vice`): a stream of `data.aux_streams` with `reader: fvcom` and the files of the run as `path`; block in `docs/fvcom.md` §6. They cannot be sampled along the tracks. Wind stress (`uwind_stress`) is not a wind.
- **Modules**: all run in 3-D, all but the vertical ones in 2-D (skill `kelp-modules`). `iceberg` needs `numerics.sample_interp: barycentric` and `boundaries_as_coast: true`; `sea_ice` in 3-D needs `z_entrain`; `biofouling` and `regulated_sinking` need algae or nitrate, which most files do not hold.
- **"Add tides to this run"** (`modules.tides`): most FVCOM files hold the tide already, also with `Tidal_Forcing: ... OFF` in the header (nested runs). Look at `zeta` of a shelf node over two days first; with two highs a day do not add it (`kelp-modules`, `references/tides.md`).
- **Horizontal mixing of the model** (`viscofh`): 3-D `scheme: hastings1970` with `var_kh`, 2-D `scheme: em` with `var_kh_zonal` and `var_kh_meridional`, and always `var_kh_factor`. The file holds the field before the model multiplies it by `HORIZONTAL_MIXING_COEFFICIENT` of its namelist: ask the user for that number and for `HORIZONTAL_MIXING_TYPE`, never guess it; where nobody knows it, show two values far apart. In 3-D set the vertical mixing (`az_enabled: true`, `var_az: kh`) with it. With type `constant` leave the field out and set `kh_zonal`, `kh_meridional` to the coefficient.
- **Refused keys**: `mesh.rotation`, `mesh.crop_bbox`, `mode.Vpuls`, `data.ncinput_v`, `data.ncinput_w`.
- **`outside` at the end** in a closed lake or bay means lost at the shore (12 of 3000 in two days on Lake Erie). `criteria: [on_failure]` holds or strands them (`docs/beaching.md`).
  The number of strandings from a release beside the shore is mostly numerical: three times that of the speeds of the model in one test (`docs/fvcom.md` §8). Never hand it over as transport to the coast.
- **The triangles at the shore gather particles** (1.5 times an even mixture after two days on the Gulf of Maine). Do not hand over a concentration in the last triangle. Whether other files do the same: `docs/fvcom.md` §9.
- Tell the user what has not run on real files yet: files of averages (`docs/fvcom.md` §8). With such files compare depths and `temp` along the first tracks with the files.

## Before the run

`kelp info config.yaml`: `Velocity:` names the variables, `Time range:` the dates, `Seeds:` the seeds outside the mesh or below the bed, and with mixing `A_z kick:` names `kh`. Then follow the launch gate of `kelp-run`.
