# Currents at the cell centres of a longitude-latitude grid (Copernicus Marine)

> **Covers:** `mesh.type: lonlat_centre`: which files it reads, how to download them from Copernicus Marine, the time stamps, how land, the sea floor and the vertical velocity are made, all messages, limits.
> **Does not cover:** every key of the configuration ([configuration.md](configuration.md)), physics modules on such a mesh ([cgrid_modules.md](cgrid_modules.md)), a model's own C-grid output ([nemo.md](nemo.md), [mitgcm.md](mitgcm.md), [oceananigans.md](oceananigans.md), [mom6.md](mom6.md), [icon.md](icon.md), [roms.md](roms.md)).
> **Code:** `src/kelp/readers/lonlat_centre/reader.py:LonLatCentreReader`, `src/kelp/readers/lonlat_centre/_grid.py:load`, `src/kelp/readers/lonlat_centre/_declare.py`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

**To set up a run:** download a cut-out and its static file (§2), copy `examples/config_lonlat_centre.yaml`, set
`data.time_stamp` and `data.time_window` from the table in §3, and read what `kelp info config.yaml` prints.

| Question | Section |
|---|---|
| Is my data of this kind? What does the reader do with it? | §1 |
| Which files do I need, and how do I download them? | §2 |
| What do the time stamps mean? | §3 |
| Where is land, where is the sea floor? | §4 |
| Where does the vertical velocity come from, and what if there is none? | §5 |
| A run is refused or warns | §6 |
| What is not supported, what was tested | §7 |

## 1. What the reader does

Use `mesh.type: lonlat_centre` when the eastward and the northward velocity are given **on the same points**, and these
points form a grid with one axis of longitudes and one of latitudes. The spacing may change along an axis. Most products of ocean
services look like this: the service has averaged the currents from the grid of the model to the centres of the cells.

Do not use it for the model's own output, where each velocity lies on a side of the cell. That output conserves the
transport exactly and has a reader of its own (`nemo`, `mitgcm`, `oceananigans`, `mom6`, `icon`, `roms`).

- **Cells.** Each point of the file becomes the centre of a cell. The corners lie half way between the points. The coast is a
  wall along the sides of the land cells.
- **Flow.** The velocity through a side is the mean of the two cells it separates. It is 0 where one of them is land, and 0
  below the floor of the shallower one. A particle moves with these velocities as on any C-grid
  ([velocity_interpolation.md](velocity_interpolation.md) §8; `numerics.uv_interp: side` is set by itself).
  What leaves one cell enters the next one, so the flow does not push particles onto land. A long step can still cut a corner (§6).
- **What is lost.** The mean of two averages is smoother than the velocity of the model. The horizontal flow also no longer
  balances the vertical velocity of the file exactly. KELP therefore takes the vertical velocity from the files and does not
  compute it (§5).
- **2-D runs** use the top level. **3-D runs** use fixed levels with a partial lowest layer.
- **Edges.** The edge of a cut-out is open: a particle that crosses it ends as `OUTSIDE`
  (or `INTERPOLATION_FAILED`, when a stage of the integrator leaves the grid first). A grid that goes
  around the Earth is closed in longitude by itself; a repeated last column is dropped. Rows whose cells would reach a pole
  are left out and form an open edge.

`kelp info` and the run print one line about the grid, for example:

```
24 x 30 cells (rows x columns), 7 levels, all four edges open where wet, layers at rest; floor from static.nc (deptho): 641 wet cells, 1 made land (less than 0.1 m of water), 0 cut at the last level; speeds averaged from the centres to the sides
```

The output holds the same line in its attribute `mesh_layout`. A second line names what was taken as velocity, for example
`Velocity: u = uo, v = vo (currents.nc), w = wo (vertical.nc, positive up)`. Compare it with your files.

## 2. Files and download

| Key | File | When |
|---|---|---|
| `data.ncinput` | the currents: a NetCDF file, a Zarr store, a glob, or a list of them | always |
| `data.ncinput_v` | the northward velocity | only when it has files of its own |
| `data.ncinput_w` | the vertical velocity | 3-D, when it is in another dataset |
| `data.ncinput_scalars` | temperature, salinity, `var_kh`, `var_az`, and other variables to sample | when they are in another dataset |
| `mesh.meshpath` | the static file with the depth of the sea floor (`deptho`) | required in 3-D, optional in 2-D |

**Names.** The reader finds a velocity by its `standard_name` (`eastward_sea_water_velocity`, `northward_sea_water_velocity`,
`upward_sea_water_velocity`) and then by its usual name (`uo`, `vo`, `wo`). Other names go into `mode.var_u`, `mode.var_v`,
`mode.var_w`. The floor is found by `sea_floor_depth_below_geoid`, then by the name `deptho`. Longitude, latitude and
depth are found by their attributes. Depth is in metres, positive down.

**One grid.** All variables of a run lie on the same points and times as the eastward velocity. Sampled variables also need its
levels, or no levels at all. A sampled value belongs to the cell the particle is in. In 3-D it is linear in depth between the centres of the
layers of this cell (`numerics.sample_interp: nearest`: the value of the layer); it is **not interpolated** from cell to cell
([field_sampling.md](field_sampling.md) §2). The centre of a layer is the middle between its faces, which lie half way between the depths of the
file (§4); on uneven levels it is not exactly the depth in the file. At 300 m in GLORYS12 the value given for 318.1 m stands at 320.6 m, and the
temperature is 0.05 degC off the profile through the depths of the file. Only the vertical velocity may have levels of its own. The static file may be larger than the
cut-out: its points are matched by their coordinates, within 1 % of the spacing.

**Several files** of one variable are joined along time. Each file may have its own time epoch.

### Download from Copernicus Marine

The program `copernicusmarine` (`pip install copernicusmarine`) needs a free account. It asks for the login once
(`copernicusmarine login`). One command per dataset:

```bash
copernicusmarine subset -i cmems_mod_bal_phy_anfc_PT1H-i -v uo -v vo -v wo \
  -x 10 -X 13 -y 54.5 -Y 57 -t 2026-06-01T00:00:00 -T 2026-06-06T00:00:00 \
  --coordinates-selection-method inside \
  -o data -f baltic_currents.nc --file-format netcdf --netcdf-compression-level 1

copernicusmarine subset -i cmems_mod_bal_phy_anfc_static --dataset-part bathy -v deptho \
  -x 10 -X 13 -y 54.5 -Y 57 --coordinates-selection-method inside \
  -o data -f baltic_static.nc --file-format netcdf
```

- `--coordinates-selection-method inside` takes only the points inside the box. Use the same box for every dataset of a run, so
  that all variables have the same points.
- **Leave out the depth limits** `-z` and `-Z`. A cut-out that ends above the floor makes a false floor at its last level (§4).
- Download one day more than the run needs at each end when the records are means (§3).
- The amount of data that is transferred can be many times the size of the file. `--dry-run` shows both numbers.

### Products

The reader knows no product by name. It needs only what stands above. Some products whose data have this form:

| Region | Product | DOI | Vertical velocity | Remarks |
|---|---|---|---|---|
| Baltic Sea | BALTICSEA_ANALYSISFORECAST_PHY_003_006 | [10.48670/moi-00010](https://doi.org/10.48670/moi-00010) | yes | u, v, w, temperature and salinity in one dataset |
| Baltic Sea | BALTICSEA_MULTIYEAR_PHY_003_011 | [10.48670/moi-00013](https://doi.org/10.48670/moi-00013) | no | |
| North-West European Shelf | NWSHELF_ANALYSISFORECAST_PHY_004_013 | [10.48670/moi-00054](https://doi.org/10.48670/moi-00054) | yes, but see §5 | currents continue below the sea floor: the static file is needed |
| North-West European Shelf | NWSHELF_MULTIYEAR_PHY_004_009 | [10.48670/moi-00059](https://doi.org/10.48670/moi-00059) | no | |
| Mediterranean Sea | MEDSEA_ANALYSISFORECAST_PHY_006_013 | [10.48670/mds-00359](https://doi.org/10.48670/mds-00359) | in a dataset of its own | temperature and salinity in datasets of their own |
| Mediterranean Sea | MEDSEA_MULTIYEAR_PHY_006_004 | [10.48670/mds-00375](https://doi.org/10.48670/mds-00375) | no | |
| Global Ocean | GLOBAL_MULTIYEAR_PHY_001_030 (GLORYS12) | [10.48670/moi-00021](https://doi.org/10.48670/moi-00021) | no | |
| Global Ocean | GLOBAL_ANALYSISFORECAST_PHY_001_024 | [10.48670/moi-00016](https://doi.org/10.48670/moi-00016) | in a dataset of its own | temperature and salinity in datasets of their own |

The table was made from the descriptions of the products in December 2026. Read the manual of your product.

**Credit.** Work with these data names the source: "This study has been conducted using E.U. Copernicus Marine Service
Information", followed by the DOIs of the products. Read the licence of the service before you pass data on.

## 3. Time stamps: two keys that you must set

`data.time_stamp` and `data.time_window` are **required**. The same daily mean is stamped 00:00 in a cut-out (`copernicusmarine subset`)
and may be stamped 12:00 in the original file (`copernicusmarine get`). The file does not say which one it is. A wrong choice shifts
the currents by half a window, 12 hours for daily means, and nothing would tell you.

The id of a dataset ends in `-m` for means and in `-i` for instantaneous values. The part before it is the step: `P1D` a day,
`PT1H` an hour, `P1M` a month.

| Records | Got by | `time_stamp` | `time_window` |
|---|---|---|---|
| hourly values, `PT1H-i` | `subset` or `get` | `instant` | `1 h` |
| daily means, `P1D-m` | `subset` | `start` | `1 d` |
| daily means stamped 12:00 | `get` (Mediterranean Sea) | `centre` | `1 d` |
| hourly means, `PT1H-m` | `subset` | `start` | `1 h` |
| monthly means, `P1M-m` | `subset` | `start` | `calendar_month` |

- **Check it.** Print the first stamps with `ncdump -t -v time FILE`. A daily mean at 00:00 is `start`, at 12:00 it is `centre`.
  Exceptions exist: the catalogue stamps the 6-hourly means of the Arctic at the centre. The manual of the product decides.
- The attribute `field_type: daily_mean_centered_at_time_field` in files of the Mediterranean Sea does not speak against `start`: a
  cut-out keeps it although its stamps stand at 00:00. The stamps decide.
- With `instant`, `time_window` is the step between the records.
- Write `1 d`, not `1 day`. All values stand in [configuration/data.md](configuration/data.md).
- `data.time_averaging` is refused next to these keys. Do not set it.
- A daily mean counts as the value at noon. A run with daily means can therefore start at 12:00 of the first day and end at
  12:00 of the last one ([io_and_time/time_axis.md](io_and_time/time_axis.md)).

## 4. Land and the sea floor

**Land** is what has no number in the eastward or the northward velocity of the **first record**, level by level. A wet cell must
have a number in all later records.

**2-D.** The static file is optional. With it, a cell with less than 0.1 m of water becomes land, and the depth of the mesh is that
of the floor.

**3-D.** The static file is required, because in some products the currents go on below the floor.

- The layers lie around the levels of the file. The first one begins at the surface. The boundaries lie half way between
  two levels. The last layer reaches half a step below the last level.
- A cell has as many layers as it has levels with numbers, but none that begins less than 0.1 m above the floor.
- The lowest layer is partial: it ends at the floor. The levels of the file with numbers
  usually end at the last level above the floor, so this layer can be thicker than its layer elsewhere (in the deep part of GLORYS12 by
  up to half a level). Where even a level above the floor has no number, the last number holds down to the floor all the same; the printed
  line counts these cells.
- A cell without any layer becomes land. The printed line counts these cells.
- In a pit of the floor, a cell deeper than its four neighbours, all sides of the deepest layer are closed and the water there stands still.
- When all levels of a cell have numbers and the floor lies still deeper, the floor is put at the lower edge of the last level, and
  KELP warns. That is right for a run that stays far above it. It is wrong for particles that sink so deep.

The sea level is not used. The layers are at rest, and a depth is the depth below the mean surface. In shallow water with strong
tides the transports are therefore off by about the ratio of the tide to the depth.

**u and v inside a layer.** The current is constant inside a layer by default; `mode.uv_vertical: linear` makes it linear in depth between the
centres of the layers. Which one to take: [vertical/uv_in_depth.md](vertical/uv_in_depth.md) §2.1, *Cell sides*.

## 5. The vertical velocity

In 3-D the vertical velocity `w` is read from the files: from `data.ncinput`, or from `data.ncinput_w`. Positive is up, unless the
file or `mode.w_positive` says otherwise.

- `w` is taken at the interfaces between the layers of the currents, from the levels of the file by straight lines, and is linear in
  depth between the interfaces. The levels of `w` may differ from those of the currents, but structure finer than the layers is lost.
- Files that hold `w` on the levels of the currents, as the products of Copernicus Marine do, are smoothed a little by this: at a level the
  run has about a quarter of each neighbour's `w` and half of its own. In three records of daily means each, the vertical speed of the run differed from straight lines
  through the file by 3 % (Gulf of Lions, 141 levels) and 7 % (Baltic Sea, 27 levels) of its root mean square, and was 1 % and 3 % weaker.
- `w` is exactly 0 at the surface and at the floor. From the last level with a number above the floor it falls to 0 at the floor.
- `w` is not computed from the currents. The averaging to the cell centres has destroyed the balance that this needs.

**A product without `w`.** The run is refused. Decide what fits the question:

1. Another product or dataset that has `w`, given in `data.ncinput_w`. It must have the same points and times.
2. `mode.w_source: zero`: the water has no vertical motion. Particles stay in their layer unless a physics module moves them or
   vertical mixing is on. In the lowest layer, which is thinner or thicker from cell to cell, the depth then changes with it: by up to 45 m in
   a test in the Gulf of Lions and 147 m in GLORYS12. This fits particles that sink or rise much faster than the water moves up and down, and short runs near
   the surface. It does not fit the deep circulation, upwelling or fronts. Meaning and rules:
   [vertical/w.md](vertical/w.md) §3.1.

**A `w` that is 0 everywhere.** Some files hold a `w` full of zeros. In the hourly 3-D files of the North-West Shelf forecast (004_013)
that were looked at in December 2026, `w` was 0 in all records but one per day. KELP looks at the first, the middle and the last record
and warns once. Look for another dataset of the product with a `w` that moves, or state `mode.w_source: zero`.

## 6. Messages

All messages begin with `cell-centre reader:` unless the table shows another beginning. Dots stand for names and numbers.

### Refusals about the configuration

| Message | Meaning | What to do |
|---|---|---|
| `data.time_stamp and data.time_window are required: ...` | one of the two keys is missing | §3 |
| `mode.Fdrift3D needs the depth of the sea floor: set mesh.meshpath to the static file of the product (deptho)` | a 3-D run without the static file | download it (§2) |
| `no upward velocity in the files, which hold ...; give data.ncinput_w, or set mode.w_source: zero` | the files have no `w` | §5 |
| `no upward velocity in the files, which hold ...; these are the files of data.ncinput_w: ...` | `data.ncinput_w` names files without `w` | give the right file, or `mode.var_w` |
| `data.ncinput: there is no file ...` (also `no file matches ...`) | a path is wrong; the message names its key | correct the path |
| `the sampled variable ... is not in the files of data.ncinput, ...; if other files hold it, name them in data.ncinput_scalars` | temperature or salinity is in another dataset | give its files |
| `...: gap ... check data.time_window first: it is ..., but all ... records are ... apart` | the key does not fit the files | §3 |
| `no eastward velocity in the files, which hold ...; set mode.var_u` | neither the `standard_name` nor the usual name was found | name the variable |
| `... are both eastward velocities; set mode.var_u` | several variables fit, for example with and without the tide | choose one |
| `... is labelled eastward_sea_water_velocity; set mode.var_u and mode.var_v to say which is which` | name and label of a variable contradict each other, as in some files without tides | compare with another product, then set both keys |
| `mode.w_source: zero reads no vertical velocity; remove ...` | `zero` together with `mode.var_w`, `mode.w_positive` or `data.ncinput_w` | remove one of them |
| `mesh.crop_bbox is not supported by mesh.type lonlat_centre; cut the files` | the reader does not crop | download a smaller box |
| `mesh.type lonlat_centre does not support mode.sigma_layer ...` (also `sigma_mean`, `var_eta`) | 2-D uses the top level, and the sea level is not used | remove the keys |
| `diffusion.var_az: ... lies on the layer centres ...` (or `does not lie on the points of the currents`, `is not in the files`) | `diffusion.var_az` does not lie at the cell centres on the interfaces half way between the levels of the currents | provide a field on those interfaces, or use `az_const` (§7) |
| `diffusion.var_az=...: ... wet cells have no value at an interface above their sea floor` | missing values in wet water in a starting record | check the diffusivity file against the wet cells and times of `u` |

### Refusals about the files

| Message | Meaning | What to do |
|---|---|---|
| `lon and lat must be axes (1-D), known by their standard_name or units: a rotated or projected grid is not supported` | two-dimensional coordinates, or a polar projection | take the longitude-latitude version of the product |
| `a 3-D run needs at least two levels, ... has ...` | the file holds the surface only | download all levels, or run in 2-D |
| `the second one must be the depth in metres, positive down and growing downward from the surface` | the vertical axis is not a depth | rewrite the file with depths in metres |
| `...; all variables of a run must be on the points of the currents` | another box, another product or another grid | download with the same box |
| `... All variables of a run must have the same times` | other records in one of the files | download the same period and step |
| `... has other levels than ...` | v or a sampled variable on other levels than u | interpolate it first, or leave it out |
| `the static file does not hold the points of the currents: ...` | another product, or a box that is too small | download the static file of the same product with the same or a larger box |
| `no depth of the sea floor (deptho) in ...` | the wrong part of the static dataset | `--dataset-part bathy` |
| `... has no number in ... wet cells in the record of ...; land is what has none in the first record of the currents` | a gap in a later record | leave the record out; KELP does not fill gaps |
| `the times of ... in ... files do not increase` | the files overlap | leave out the repeated records |

### Warnings

| Message | Meaning | What to do |
|---|---|---|
| `the currents end above the floor in ... cells, whose floor is set to the lower edge of the last level, ... m` | a depth limit in the download, or a product that ends above the sea floor | nothing for a run that stays above; else download all levels |
| `... is 0 everywhere in ... of the ... records looked at (first, middle, last), but the currents are not` | the file holds an empty `w` | §5 |
| `... is taken as u, but its standard_name is northward_...` | `mode.var_u` and `mode.var_v` are exchanged | exchange them |
| `numerics.sample_interp: ... is not read with velocities on the cell sides` | `barycentric` or `idw` is set, but nothing is interpolated from cell to cell on this grid (§2) | remove the key, or set `nearest` for the value of the layer |
| `numerics.diffusion.var_az: ... is a viscosity, the mixing of momentum` | a viscosity was named as `var_az` | take a tracer diffusivity instead, or `az_const` |

### At the end of the run

`outside: ... left the water at the coast` counts particles that a step carried across a corner of the coast; they end where that step began.
`alive: ... are below the floor of their cell` counts seeds placed below the floor of their cell (steps against a shallower cell without the particle's layer meet a closed-side wall instead, and sinking below the floor puts a particle on the bed, [vertical/bounds.md](vertical/bounds.md) §4). Take a shorter `numerics.dt`, or use `numerics.beaching` ([beaching.md](beaching.md)), when particles leave at the coast.

## 7. Limits and tests

**Memory and reading** grow with the number of cells in the files, not with the number of particles (a 3-D step blends only the values each particle reads, [performance.md](performance.md) §1). A box of 121 x 121 cells and 50 levels needs less than
1 GB. A global file of GLORYS12 needs about 45 GB (estimated from files of 1 and 4 million cells). Download the region that the particles can reach.

**Not supported:** rotated, curvilinear and polar grids (the `originalGrid` of the Arctic products); climatologies without a time axis of real
dates; terrain-following levels; the sea level; layers that move; `rk45`, `pchip`, and the other
options that no C-grid run has ([cgrid_modules.md](cgrid_modules.md) §1).

**Sea ice** (`usi`, `vsi`, `siconc`, `sithick`): `modules.sea_ice` in both modes, `ice_ramp` of `modules.oil` and `ice_stream` of `modules.iceberg`, with
`reader: lonlat_centre` ([sea_ice/more_models.md](sea_ice/more_models.md) §15). A run with the ice drift as its velocity needs the static file. Wind, waves and light come
from `reader: cf_latlon` streams as on every mesh ([aux_streams.md](aux_streams.md)).

**The other modules** run as on every C-grid mesh ([capabilities.md](capabilities.md)). In 3-D, spatially varying horizontal diffusion (`numerics.diffusion.scheme: hastings1970`) reads a cell-centre `var_kh` from `data.ncinput` or `data.ncinput_scalars` ([diffusion/varying_in_3d.md](diffusion/varying_in_3d.md)). Vertical mixing uses constant `az_const` or a field `diffusion.var_az` (m²/s) at the cell centres on the interfaces half way between the levels of the currents (one row per layer top, or one per interface; on the times of the currents, from `data.ncinput` or `data.ncinput_scalars`; `A_z` falls linearly to 0 at each cell's floor; values on the layer levels of the currents or missing in wet water at starting records are refused; viscosities warn; [diffusion.md](diffusion.md) §7). No Copernicus Marine product with a vertical diffusivity on those interfaces is known to us.

**Near the poles** set `mesh.rotation: fesom2` for particles north of about 60 degrees ([coordinate_frame.md](coordinate_frame.md)).

**Tested** on synthetic files (`tests/test_lonlat_centre_mesh.py`, `tests/test_lonlat_centre_records.py`, `tests/test_var_az_side_readers.py`) and on cut-outs of four products
([validation_and_performance.md](validation_and_performance.md) §3). Not tested on real files: a global file, original files got with `get`, and Zarr stores. No published files with currents and a vertical diffusivity on interfaces were found: `diffusion.var_az` was checked with synthetic files and on a cut-out of the global product with the diffusivity of a model.
