# ROMS and CROCO: refusals and warnings

> **Covers:** the messages of the reader you may meet, with cause and way out, and what is refused on every C-grid.
> **Index of the guide:** [roms.md](../roms.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/readers/roms/_grid.py:load_grid`, `src/kelp/readers/roms/_grid.py:build_mesh`, `src/kelp/readers/roms/reader.py:RomsReader`, `src/kelp/side_checks.py:refuse_run`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

## 9. Refusals and warnings

`kelp info` and `kelp run` refuse before any output is made. Only a fault in a later record stops a run when that record is read. The messages begin with `ROMS reader:` unless the table shows another beginning. Dots stand
for names and numbers.

### The run of the model

These are refused in 3-D. In a 2-D run (`mode.Fdrift2D: true`, the top layer) all of them but the last three are accepted.

| Message | Cause | What to do |
|---|---|---|
| `the run has an ice shelf (zice): not supported in 3-D` | `zice` is not 0 in the water | none in 3-D |
| `the bed moves in this run (SED_MORPH, bath): not supported in 3-D` | the depth changes in time | a run of the model with a fixed bed |
| `NBQ_MASS: the thickness of the layers holds the density: not supported` | an option of CROCO | none in 3-D |
| `h has the dimensions ...: a bed that moves is not supported` | `h` has a time | as above; in 2-D give a grid file with one `h` as `mesh.meshpath` |
| `there is no lon_rho in ...; give the grid file of the run as mesh.meshpath ...` | history files without coordinates, as CROCO may write them | the grid file (`croco_grd.nc`) as `mesh.meshpath` |
| `there is no lon_rho in ..., only x_rho in metres: such a box has no place on the Earth` | an idealised case | write `lon_rho` and `lat_rho` in degrees into a copy of the files |

### The layers

| Message | Cause | What to do |
|---|---|---|
| `the files do not say which transform of the vertical the model used (Vtransform): set mesh.vertical_transform: 2 ... or 1 ...` | UCLA files, or stripped files | set the key from the set-up of the model run; do not try both and take the one that runs |
| `mesh.vertical_transform is 1, the files say 2; remove the key` | the key contradicts the files | remove the key |
| `... cells (... of them in the water) have layers without a thickness above 0, with the transform 1 and hc = ... m` | the wrong transform, or `hc` of another run | correct `mesh.vertical_transform` |
| `Cs_w and hc is neither a variable nor an attribute of ...` | neither `mesh.meshpath` nor the first data file has the layers | give a history file as `mesh.meshpath` |
| `water crosses <n> sides of land in the record of ..., rivers (LuvSrc) without a flow in the up to six records ...` | a river that flows only at times: it was dry in every record in which KELP looked for rivers | give as `mesh.meshpath` a history file in which all rivers flow; one record is enough. If the history files hold no coordinates (CROCO), copy `u` and `v` of such a record into a copy of the grid file and give that copy: `cp croco_grd.nc grid_rivers.nc; ncks -A -v u,v -d time,K HISTORY.nc grid_rivers.nc` (`K`: number of the record from 0; `time`: the name of the time dimension) |
| `s_w (... values) and Cs_w (...) must both rise from -1 at the bottom to 0 at the surface` | a cut or changed vertical axis | take the axis of the model |
| `u holds 1 of 30 layers; a 3-D run needs all of them` | surface files, or files cut in depth | the full files, or a 2-D run |

### Files, names and times

| Message | Cause | What to do |
|---|---|---|
| `a 3-D run needs the sea surface height, with which the layers move: zeta is not in the files of data.ncinput ...` | no `zeta` beside `u` | write `zeta` into the files; `mode.var_eta` for another name |
| `... do not lie between the rho points; the reader needs the speeds of the model on the cell sides` | `u_eastward`, `v_northward` or other means at the cells | take `u` and `v` |
| `mode.var_u: ... is not in the files. They hold u, the speed of the model on the cell sides ...` | `mode.var_u` names a variable that is not there | remove `mode.var_u` and `mode.var_v` |
| `u is not in the files, which hold ...; set mode.var_u` | another name | set the key; for `v` in files of its own `data.ncinput_v` |
| `pm is not in ...; give a history or grid file of the run as mesh.meshpath` (or `h`, `pn`) | stripped data files | the grid file or a full history file as `mesh.meshpath` |
| `the depths h of data.ncinput and of ... are not the same (...)` | the grid file of another run or version | give one of the history files as `mesh.meshpath` |
| `the velocities have ... rho points, mesh.meshpath ...: files of another grid` | the same | the same |
| `U has no number at ... open sides in the record of ...: a grid file of another run?` | missing speeds in the water | check the files; the grid file must be that of the run |
| `the files hold dates (...); remove mesh.time_origin` | the key is not needed | remove it |
| `start_date needs a time axis of dates ...` | `time.start_date` with a clock without a date | set `mesh.time_origin`, or use `time.start_time_idx` |
| `... has no time (ocean_time, time, scrum_time)` | no time axis under these names | rename it in the files |
| a message that the times `do not increase` | two files share more than one record, or a glob takes files of two runs | a narrower glob |
| `the sea surface is no number above the floor in ... cells ...` or `... at ... points of the edge of the grid ...` | `zeta` lies below the bed or is missing in the water | the file is damaged; or the run of the model has cells that fall dry and the files hold neither `wetdry_mask_rho` nor `CPP_options`: write the mask into the files |

### Keys

| Message | What to do |
|---|---|
| `data.ncinput_w is not used by mesh.type roms ...`, `mesh.type roms does not support mode.var_w ...` (also `w_positive`), `mode.w_source: file: ...` | remove the key; `w` is computed ([layers.md](layers.md) §4) |
| `mesh.type roms does not support mode.sigma_layer: a 2-D run uses the top layer ...`, in 3-D `mode.sigma_layer and mode.sigma_mean on layers that follow the bottom ...` | remove the key, `sigma_layer: 0` too |
| `mesh.moving_layers applies to mesh.type 'nemo' or 'mitgcm' or 'oceananigans' only` | remove the key; the layers of this reader always move |
| `mesh.crop_bbox is not supported by mesh.type roms; cut the files` | remove the key; the run may use the whole grid |
| `diffusion.var_az: temp ... does not lie on the interfaces of the layers`, `diffusion.var_az: ... is not in the files ...; take AKs` | take `AKs` or `AKt`, or the constant `az_const` |
| `AKt ... lies on the interfaces of the layers ...; only variables at the rho points can be sampled` | take it out of `mode.sample_vars` |
| `beaching.dry_mask_var must be above 0.5 where a cell is DRY, and wetdry_mask_rho is 1 where it has water: set beaching.dry_mask_var: dry_rho ...` | take `dry_rho`, which the reader makes from it ([layers.md](layers.md) §4) |
| `data.aux_streams.<name> has the reader roms, whose streams carry the sea ice of the run's own mesh alone ...` | take `cf_latlon` or `healpix` for wind, waves and light; `reader: roms` reads sea ice alone ([sea_ice/more_models.md](../sea_ice/more_models.md) §15) |
| `data.eddy_velocity: the reader of mesh.type 'roms' adds no eddy-induced velocity ...` | remove the key ([eddy_velocity.md](../eddy_velocity.md)) |

Refused on every C-grid: `rk45`, `temporal_reconstruction` other than `linear`, the diffusion schemes `em` and `m1`, `kh_zonal` other than `kh_meridional` in 3-D, `mode.max_levels` in 3-D, and beaching with `use_eta` or `zone_depth`,
or with `depth` without `dry_mask_var`.

### Warnings

| Message | What to do |
|---|---|
| `data.time_averaging is not set ... For averages set data.time_stamp: centre and data.time_window in its place, for snapshots instant` | do so |
| `data.time_averaging is 'mean', which takes each stamp as the END of its averaging window, but ROMS and CROCO stamp an average at the CENTRE ...`, or `is 'mean', but ...` with a single record | set `instant` |
| `numerics.dt: ... s is long for this grid: in ... of ... cells ... a particle crosses more than one whole cell in a step ...` | take a step in the range it names; about a tenth of a cell is good ([time_step.md](time_step.md) §5) |
| `numerics.diffusion.var_az = AKs is not used: az_enabled is false ...` | set `az_enabled: true` ([mixing.md](mixing.md) §6) |
| `numerics.diffusion.var_az: AKv is a viscosity, the mixing of momentum ...` | take `AKs` or `AKt` |
| `... seeds lie on land or below the floor of their cell in the first record ...`, at the end `... of them lie at the floor at rest or above it: the sea surface stands lower in that record` | take `h + zeta` of the release as the largest depth ([layers.md](layers.md) §4) |
