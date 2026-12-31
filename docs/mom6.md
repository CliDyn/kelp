# MOM6 output

> **Covers:** `mesh.type: mom6`: what the model must write, regions and global grids, files of CMIP6, the keys, how the transports are read over steps of the bed, moving layers, times, messages, limits, what was tested.
> **Does not cover:** every key of the configuration ([configuration.md](configuration.md)), physics modules on such a mesh ([cgrid_modules.md](cgrid_modules.md)), the interpolation formulas ([velocity_interpolation.md](velocity_interpolation.md) §8).
> **Code:** `src/kelp/readers/mom6/reader.py:Mom6Reader`, `src/kelp/readers/mom6/reader.py:bring_above_the_floor`, `src/kelp/readers/mom6/_grid.py:load_grid`, `src/kelp/readers/mom6/_grid.py:build_mesh`, `src/kelp/readers/mom6/_declare.py`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

**To set up a run:** copy `examples/config_mom6.yaml`. Set `mesh.meshpath` to the static file of the run and `data.ncinput` to the files with `umo`, `vmo`
and `ssh`. Then read the lines `mesh layout:`, `moving layers:` and `transports:` of `kelp info config.yaml`.

| Question | Section |
|---|---|
| Can my output be used? The whole Earth? CMIP6? | §1 |
| What must the model write? | §2 |
| Which keys do I set? | §3 |
| What happens at steps of the bed? What do depths mean? | §4 |
| Times of means and snapshots | §5 |
| Modules, mixing, sampled fields | §6 |
| A run is refused or warns | §7 |
| What was tested, what is not there | §8 |

## 1. What the reader takes

MOM6 calculates on layers of its own and writes its output on a coordinate that is chosen for the diagnostics. KELP reads the output on **levels in metres**: the
axis is called `z_l`, its interfaces `z_i`, and the files usually have `_z` in their names.

| Output | 2-D run | 3-D run |
|---|---|---|
| on `z_l`, all levels | yes, the top level | yes |
| on `z_l`, without the levels at the surface | refused | refused |
| surface speeds `ssu`, `ssv` | yes | no |
| on the layers of the model (`zl`) | the top layer | refused |
| on density (`rho2_l`) | refused | refused |
| turned to east and north, brought to the cell centres, or thinned out (`_d2`) | refused | refused |

The grid may be a **region** or the **whole Earth** (§1.1). Files of a **CMIP6 archive** are read too (§1.2). Curved grids are fine. To cut a region, take the same rows and columns
of the static file and of the output. Output that is cut already, with a static file that is not: the axes say which rows belong together.

```python
import xarray as xr
static, u, v = (xr.open_dataset(f) for f in ("ocean_static.nc", "umo.nc", "vmo.nc"))
static.sel(xh=v.xh, yh=u.yh, xq=u.xq, yq=v.yq, method="nearest").to_netcdf("static_cut.nc")
```

- **Cells.** The cells of the run are the cells of the model, and the velocities stay on the sides of the cells (`numerics.uv_interp: side` is set by itself).
- **Two layouts.** With `SYMMETRIC_MEMORY_` the files hold one corner more than cells in each direction, else as many. The reader finds out from the places of the
  corners whether corner `[j, i]` lies south-west or north-east of cell `[j, i]`, and says so in `mesh layout:`. A cut of a symmetric file works too.
  With as many corners as cells the first row and column of cells (in a cut of a symmetric file the last ones) have no side on the edge of the files. They are left out, and `mesh layout:` counts
  the wet ones among them.
- **Edges.** A side is open where the model's own mask (`wet_u`, `wet_v`) is 1. At an open boundary, and at the edge of a cut, particles leave the grid and end as `OUTSIDE`.
- **Vertical velocity.** It is computed from the transports through the sides, so that no water is lost or made in a cell. The model writes no vertical velocity
  that fits. A file for it is refused.

### 1.1 The whole Earth

A global grid is closed by itself: the last column borders the first one, and on a tripolar grid the last row is folded, so that particles cross the Arctic as they do in the model. There is
no key for it. `mesh layout:` says what was found:

```
mesh layout: 1080 x 1440 cells (rows x columns), not symmetric (corner [j, i] north-east of cell [j, i]), closed around the Earth, folded in the north, 35 levels, 0 open sides at the edge
```

- The reader tells it from the places of the points: the first and the last column of cells touch, and the corners of the last row lie in pairs at the same place.
- Set `mesh.rotation: fesom2`. The grid of the GFDL models has a corner at the North Pole itself, and near the Pole degrees of longitude are no measure.
- Files cut to all columns but not to the last row are closed around the Earth and open in the north. Files cut in longitude are a region: at the edge, and at the fold of such a cut, the water
  does not pass from one side to the other. Keep the seeds away from there.
- A grid of a quarter degree with 35 levels needs about 10 GB of memory.

### 1.2 Files of a CMIP6 archive

Files of a model with MOM6 on the grid of the model itself, `gn` in the name; tried with GFDL-CM4 (§8). Files on `gr` hold speeds that were turned and brought to another grid; do not use them.

| Key | File |
|---|---|
| `mesh.meshpath` | `deptho`, from the table `Ofx` of any experiment of the same model |
| `data.ncinput` | 3-D: `umo`, `vmo` where they exist (with `mesh.rho0`), else `uo`, `vo`; 2-D: `uo`, `vo`, of which the first level is taken |
| `data.time_stamp`, `data.time_window` | `centre`, `calendar_month` |

- **Where the speeds lie.** The files give all variables on `(y, x)` and name the places of the cell centres, also for `uo` and `vo`. The values are those of the east and the north sides of the cells, and the
  reader takes them there. The speeds of the sea ice (`siu`, `siv`) do lie at the centres.
- **The grid** comes from the corners of the cells in the file of `deptho` (`lon_bnds`, `lat_bnds`). Lengths and areas (Van Oosterom and Strackee, 1983) are worked out from them on a sphere of 6378 km, the one of MOM6 (areas of GFDL-CM4: 0.03 % from those of its `areacello`).
- **The sea surface** cannot be had from `zos` (its mean over the area was taken away). The run warns, and the layers stay at rest: in the open ocean an error of the speeds well below 0.1 %.
- **Monthly means** have no eddies in them (§5).

## 2. What the model must write

| Variable | Why | Where |
|---|---|---|
| `geolon`, `geolat`, `geolon_c`, `geolat_c`, `deptho` (or `depth_ocean`), `areacello` (or `area_t`), `dyCu`, `dxCv` (or `dyCuo`, `dxCvo`, the open widths, which are taken first), `wet_u`, `wet_v` | the grid | the static file (`ocean_static.nc`) |
| `umo`, `vmo` on `z_l`, with `z_i` | the flow of a 3-D run | module `ocean_model_z` of the `diag_table` |
| `ssh` | the layers move with the sea surface | module `ocean_model` |
| `ssu`, `ssv` | the flow of a 2-D run at the surface | module `ocean_model` |
| `thetao`, `so` on `z_l`, other fields at the cell centres | only when they are sampled or a module reads them | module `ocean_model_z` |
| `Kd_interface`, `Kd_heat`, `Kd_salt` (CMIP6: `difvho`, `difvso`) on `z_i` | only when `diffusion.var_az` is used | module `ocean_model_z` |

```
"ocean_model_z", "umo", "umo", "ocean_daily_z", "all", "mean", "none", 2
"ocean_model_z", "vmo", "vmo", "ocean_daily_z", "all", "mean", "none", 2
"ocean_model",   "ssh", "ssh", "ocean_daily",   "all", "mean", "none", 2
```

- **Why transports and not speeds.** `umo`, `vmo` hold all the water that crossed the side, also what the eddy parameterizations moved. The speeds `uo`, `vo` hold only the
  resolved flow. KELP takes `uo`, `vo` when the files have no transports, and warns. With them the vertical velocity is poor as well: the flow through the sides does not close at
  the sea surface (§8). Take the transports for every question about depth.
- `umo` and `vmo` are in kg/s; the model multiplied them by its reference density `RHO_0`. The files do not hold this number: see `mesh.rho0` below. `uh`, `vh` in m³/s are read as well.
- Parts of the transports (`uhml`, `uhGM`, ...) and transports summed up over time (`uhtr`) are refused.
- Each variable may have files of its own.

## 3. Keys

| Key | Value |
|---|---|
| `mesh.meshpath` | the static file of the run, cut like the output |
| `mesh.rho0` | reference density in kg/m³, needed with `umo`, `vmo`. It is `RHO_0` in `MOM_parameter_doc.all` of the run; 1035.0 unless the run changed it |
| `mesh.rotation` | `fesom2` for particles north of about 60 degrees ([coordinate_frame.md](coordinate_frame.md)) |
| `data.ncinput` | file, glob or list: all files with `umo`, `vmo`, `ssh` (2-D: `ssu`, `ssv`), in any order |
| `data.ncinput_v` | only when `v` shall come from other files |
| `data.ncinput_scalars` | sampled fields, `var_kh`, or `var_az` in other files, at the same times |
| `data.time_stamp`, `data.time_window` | for means: `centre` and the length of the window, for example `calendar_month` (§5) |
| `mode.var_u`, `mode.var_v` | another pair than the first one found. 3-D: `umo`/`vmo`, `uh`/`vh`, `uo`/`vo`, `u`/`v`; 2-D: `ssu`/`ssv`, `uos`/`vos`, `uo`/`vo`, `u`/`v` |
| `mode.uv_vertical` | `layer` (default) or `linear` ([vertical/uv_in_depth.md](vertical/uv_in_depth.md) §2.1) |

**Is `rho0` right?** Add the files of `uo` and `vo` on the same levels to `data.ncinput`. The run then compares the transports with the speeds and warns when they differ by more than 2 %.

## 4. Depths, layers and steps of the bed

**Moving layers.** The levels of the output are stretched evenly over the column when the sea surface moves (z-star), and KELP does the same with `ssh`: a layer is
`1 + ssh / H` times as thick as at rest. Depths in the seeds and in the output count from the moving surface. What this means for seeds and for the bed is the same as for NEMO:
[nemo/moving_layers.md](nemo/moving_layers.md) §4a, "What depth means". There is no key for it. Without `ssh` the layers stay at rest and the run warns; the error of the speeds is
about `ssh / H`, small in the deep ocean and large on a shelf with tides. `zos` cannot be used, because its mean over the area was taken away.

**Lowest layer.** It ends at the bed of the model. Where it would be thinner than a tenth of its level, the column ends one level higher and the water of
this layer is counted to the level above.

**Steps of the bed.** Between a deep and a shallow cell the model gives a level the mean thickness of the two cells. So its transports reach below the
bed of the shallow cell. In KELP a side ends at the higher bed. The reader therefore keeps the share of each level that lies above this bed, and lets the rest pass right above
it, in a layer as thick as the water it came from. The transport of the whole column stays that of the model, and thin layers get no speeds that the model does
not know. The line `transports:` says how much was brought up:

```
transports: umo, vmo / 1035 kg m-3; 0.26 % brought above the higher floor of the sides (first record)
```

A few per cent are normal over steep slopes with thick levels. Much more means that the static file belongs to another run.

## 5. Times

MOM6 stamps a mean at the **centre** of its window and a snapshot with its own time. So the stamps can be used as they are.

- **Means:** `data.time_stamp: centre` and `data.time_window: calendar_month` (or `calendar_day`, or the seconds of the window).
- **Snapshots:** `data.time_averaging: instant`. With this setting on a file of means the run is the same but warns.
- Never `time_averaging: mean`: it moves the records back by half a window.
- Monthly means show the mean circulation. Eddies and tides are not in them, and particles spread too slowly. Take daily means or shorter ones for tracks.

## 6. Modules, mixing, sampled fields

- **Modules** run as on the other C-grid meshes with z-levels ([cgrid_modules.md](cgrid_modules.md)); what they read of this model are fields at the cell centres.
- **Water for settling laws:** `temp_var: thetao`, `salt_var: so`. `data.ts_convention: eos80` fits as long as the model writes potential temperature and practical salinity;
  a run with conservative temperature needs `teos10`.
- **Horizontal mixing (3-D):** constant `uniform` (`kh_zonal == kh_meridional`), or `hastings1970` with a cell-centre `var_kh` from `data.ncinput` or `data.ncinput_scalars` ([diffusion/varying_in_3d.md](diffusion/varying_in_3d.md)).
- **Vertical mixing:** constant `numerics.diffusion.az_const`, or the model's vertical diffusivity field `diffusion.var_az` (`Kd_interface`, `Kd_heat`, `Kd_salt`; CMIP6 names `difvho`, `difvso`), on the interfaces `z_i` of the remapped `z` output (`ocean_model_z`), from `data.ncinput` or `data.ncinput_scalars`, on the times of `u`. Fields on the native moving interfaces (`zi`) and fields on layer centres (`Kd_layer` on `z_l`) are refused; viscosities warn; missing values at wet interfaces above the sea floor in starting records are refused; `A_z` falls linearly to 0 at each cell's floor ([diffusion.md](diffusion.md) §7). With moving layers, the field stays on the interfaces at rest and the kick scales each column by `J`.
- **Sampled fields** (`mode.sample_vars`): variables at the cell centres, on the levels of the velocity or without levels, for example `[thetao, so]`.
- **Sea ice** of the coupled model SIS2 (`siu`, `siv`, `siconc`, `sithick`): `modules.sea_ice` in both modes, `ice_ramp` of `modules.oil`, `ice_stream` of `modules.iceberg`, with `reader: mom6`
  ([sea_ice/more_models.md](sea_ice/more_models.md) §15). Archives often hold monthly means alone, which give too slow a drift. Wind, waves and light come from streams ([aux_streams.md](aux_streams.md)).

## 7. Messages

All messages begin with `MOM6 reader:` unless the table shows another beginning.

| Message | What to do |
|---|---|
| `... holds no wet_u; mesh.meshpath is the static file of the run` | give `ocean_static.nc`, complete |
| `... cells and ... corners; there must be one corner more than cells in each direction, or as many` | cut `xh` and `xq`, `yh` and `yq` alike (§1) |
| `the corners ... lie neither south-west nor north-east of the cells of the same index` | the corners were cut at another place than the cells |
| `... wet cells have a corner without a place` | the static file was written without the processors that hold land only; fill `geolon_c` and `geolat_c` from `ocean_hgrid.nc` |
| `... lies on the axis ..., the layers of the model itself or of another coordinate` | output on `z_l` (§1) |
| `... lies on the axis rho2_l, whose first layer is not the surface` | 2-D: `ssu`, `ssv`, or speeds on `z_l`; the same for a sampled field |
| `the first level of ... begins at ... m, not at the surface` | 2-D: `ssu`, `ssv`, or files with the levels from the surface down; the same for a sampled field |
| `... without its interfaces z_i` | keep `z_i` when the files are cut |
| `the levels end at ... m and the sea floor lies at ... m`, `... interfaces from ... to ... m for ... levels` | do not cut in depth |
| `... is a mass transport (kg s-1), and the reference density ... set mesh.rho0` | §3 |
| `... is a part of the transport, or one added up over time` | take `umo`, `vmo` |
| `... does not lie on the cell sides` | speeds on `(yh, xq)` and `(yq, xh)`; no turned, centred or thinned output |
| `... is a transport; a 2-D run takes the speeds at the surface` | `ssu`, `ssv` |
| `zos is the sea surface height without its mean over the area` | `ssh` |
| `the velocities have ... cells and ... corners, mesh.meshpath ...`, `... files of another region` | cut the static file and the output alike |
| `... have no number at any level at ... open sides`, `... cross ... sides of land` | the static file belongs to another run or region |
| `... lies on z_i and the velocity on z_l` | a sampled field has the levels of the velocity |
| `diffusion.var_az: ... lies on zi, the layers of the model itself ...` | take the diffusivity remapped to depths (`z_i`, module `ocean_model_z`) |
| `diffusion.var_az: ... lies on the layer centres (z_l)` (e.g. `Kd_layer`) | take `Kd_interface`, `Kd_heat`, `Kd_salt`, `difvho` or `difvso` on `z_i`, or use `az_const` |
| `diffusion.var_az=...: ... wet cells have no value at an interface above their sea floor` | check the diffusivity file against the static file and times of `u` |
| `numerics.diffusion.var_az: ... is a viscosity, the mixing of momentum` (warning) | take a tracer diffusivity (`Kd_interface`, `Kd_heat`, `Kd_salt`, `difvho`, `difvso`) instead |
| `the transports are ... times the speeds uo, vo` (warning) | `mesh.rho0` is wrong, or `uo` belongs to another run |
| `the files hold no ssh: the layers are taken at rest` (warning) | add the files with `ssh` (§4) |
| `the run takes the speeds ...: the eddy transports of the model are not in them` (warning) | add `umo`, `vmo` where the model wrote them |

`mesh.crop_bbox`, `mode.var_w`, `mode.w_positive`, `mode.sigma_layer`, `mode.sigma_mean` and `data.ncinput_w` are refused.

## 8. Tests and limits

**Synthetic files** (`tests/test_mom6_reader.py`) with the names and layouts of the model: every column of every side carries the transport that was put in; the vertical
velocity equals the one worked out by hand; the three layouts give the same tracks.

**Output of the model.** Twelve monthly means (September 2009 to August 2010) of the hindcast of the Northwest Atlantic with 1/12 degree by NOAA (Ross et al., 2023;
[data](https://doi.org/10.5281/zenodo.7893386), release of 15 July 2025), cut to 200 x 200 cells and 52 levels. 3000 particles were spread evenly over the volume and followed for 60 days.
Half of them moved more than 150 km; 901 left over the open edges of the cut.

| Check | Result |
|---|---|
| depths stay evenly filled | the fifths of the water column lost particles over the edge only; what they exchanged with each other is at most 29 of about 600 |
| run back from the end points | 0.35 m from the start (median), 203 m (90 %), 7.9 km (99 %) |
| step of 1 hour with RK2 against 10 minutes with RK4 | 90 m after 60 days (median), 0.8 km (90 %) |
| transports `umo` against speeds `uo` | 1.4 km after 60 days (median), 11 km (90 %) |
| highest speed at a side | 1.67 m/s, in `uo` 1.66 m/s |
| vertical speed left over at the sea surface above the slope (rms; it should be the motion of the surface alone) | 0.01 m/day with `umo`, `vmo`; 3 to 4 m/day with `uo`, `vo`, as much as the vertical speeds of the ocean at 20 m (1 to 5 m/day) |

**How far back.** The way back over 60 days is that good only for particles spread over the region. For a release at the front above the shelf break the distance after the way there and back was 0.5 km for 60 days
and 41 km for 180 days (median), and one in six left the region on the way back: there two neighbours part by a factor e in 8 to 9 days. Beyond about two months take the origins of
many particles as a distribution, and do not read a single track.

A step against a shallower cell without the particle's layer meets a closed-side
wall, and a particle that sinks below its own cell's floor is placed on the bed
(1 mm above the floor, [vertical/bounds.md](vertical/bounds.md) §4). The end of
the run (`below the floor of their cell`) counts seeds placed below the floor.

Three runs of 10 days on the same files tried the modules: grains that sink 5 mm/s settled on the bed (2764 of 3000, 116 left over the edge) while their number fell as the constant
mortality says; swimmers with a band of 20 to 60 m were in it at the end (99.95 % of those in the water); with horizontal and vertical mixing no particle was lost inside the region.

**The whole Earth.** Monthly means of GFDL-CM4 (Held et al., 2019; CMIP6, 1080 x 1440 cells, 35 levels, grid of `gn`; not symmetric files).

| Check | Result |
|---|---|
| layout | closed around the Earth, folded in the north, all 969 446 wet cells in the mesh, no open side |
| `w` from `umo`, `vmo` against `wmo` of the same run | correlation 0.99 at 40 m, 0.93 to 0.96 from 175 to 2750 m; at the fold 0.95 to 1.00 |
| 2-D tracks north of 78 N over 60 days against an integration with three-dimensional vectors, which knows no longitudes and no fold | water: 1.1 km apart after 132 km (median), 1.2 km for those that went over the fold, 1.4 km for those that came within 100 km of the Pole; sea ice: 0.4, 0.6 and 0.7 km after 229 km |
| 3-D over 360 days, 20 000 particles | 19 997 stay in the water; the fold was crossed 811 times, 77 km at most in the 5 days between two records |
| there and back over 89.5 days, step of 1 hour | 0.03 m from the start (median), 0.6 km (90 %); with a step of 6 hours 1.4 m and 8.3 km |
| transports `umo` against speeds `uo` | 2.6 km after 90 days (median), 91 km (90 %) |

73 of the 20 000 particles came to rest below a step of the bed within the year; the temperature sampled along their tracks ends there.

Runs of 30 days with 4000 particles north of 65 N, half of them released within 150 km of the fold, tried the modules on this grid: sinking grains with mortality, swimmers in a band of depth, wind, beaching,
oil with the drift of the ice, icebergs in the ice, and mixing. No run lost a particle in the water. What can be worked out by hand is the same near the fold and elsewhere: a wind of 8 m/s with a factor of 2 % moves the particles by 69 km in 5 days (69.1 km by
hand), and a random walk with 100 m²/s spreads them by 13.4 and 14.3 km (rms; 13.1 km by hand, without the shear of the current).

With `uo`, `vo` alone the vertical velocity is poor: correlation with `wmo` 0.03 at 40 m, 0.6 below 900 m. Take `umo`, `vmo` where they exist; not every experiment of the archive has them.

**Tried on synthetic files only:** snapshots, `uh` and `vh`, `ssu` and `ssv`, and sampled fields. No published MOM6 files with both currents and a vertical diffusivity were found: `diffusion.var_az` was checked with synthetic files (`tests/test_var_az_side_readers.py`) and on the regional grid above with the diffusivity of another model ([validation_and_performance.md](validation_and_performance.md) §3).

**Not there:** the layers of the model itself and density layers. Ice shelves were not tried.

## References

- Adcroft, A., et al. (2019): The GFDL Global Ocean and Sea Ice Model OM4.0: Model Description and Simulation Features. *Journal of Advances in Modeling Earth Systems*, 11, 3167–3211. https://doi.org/10.1029/2019MS001726
- Held, I. M., et al. (2019): Structure and Performance of GFDL's CM4.0 Climate Model. *Journal of Advances in Modeling Earth Systems*, 11, 3691–3727. https://doi.org/10.1029/2019MS001829
- Ross, A. C., et al. (2023): A high-resolution physical–biogeochemical model for marine resource applications in the northwest Atlantic (MOM6-COBALT-NWA12 v1.0). *Geoscientific Model Development*, 16,
  6943–6985. https://doi.org/10.5194/gmd-16-6943-2023
- Van Oosterom, A., and Strackee, J. (1983): The Solid Angle of a Plane Triangle. *IEEE Transactions on Biomedical Engineering*, BME-30, 125–126. https://doi.org/10.1109/TBME.1983.325207
