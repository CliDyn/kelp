# Icebergs: forcing fields, seed file, 2-D output, coasts

> **Covers:** the fields the module reads with their units and record intervals, the columns of
> the seed file, runs on surface output, coasts, regional meshes, ice shelves, and C-grid
> configurations for NEMO and MITgcm.
> The sections keep their numbers over all pages of this guide; the index is in [iceberg.md](../iceberg.md).
>
> **Code:** `src/kelp/engine/coast.py:shelf_elements`,
> `src/kelp/engine/coast.py:water_neighbors`,
> `src/kelp/engine/coast.py:stopped_on_the_way`,
> `src/kelp/engine/coast.py:crossed_land`,
> `src/kelp/engine/coast.py:slide_along_edge`,
> `src/kelp/engine/coast.py:hold_at_coast`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

---

## 4. Fields read, when they are sampled, and the interval of the records

The module asks only for the fields that the chosen options use.

| Field | Read when | Needed for |
|---|---|---|
| Current of all layers down to the draft | at every stage of the time integration; with `decay` and `slip_ref: current` also at the step start | `current: draft_mean` |
| Current of the layer that holds the keel | step start | `decay` with `slip_ref: keel` |
| Current of the top layer | step start | `decay` |
| Temperature of the top layer | step start | `decay` |
| Temperature at the keel | step start | `decay` with `basal_level: keel` |
| Temperature averaged over the draft | step start | `decay` with `side_melt: merino2016` or `rackow2017` |
| Salinity of the top layer | step start | `decay` with `basal_gate: freezing`, or with `basal_law: three_equation` and `basal_level: surface` |
| Salinity at the keel | step start | `decay` with `basal_law: three_equation` and `basal_level: keel` |
| Salinity averaged over the draft | step start | `decay` with `side_melt: rackow2017` |
| 10-m wind | at every stage and at the step start | always |
| Ice concentration | with `lock` at every stage; at the step end | `ice_stream` (also wave damping and `breakup: england2020`) |
| Ice velocity, ice volume or thickness | at every stage | `lock`, and `lock_strength` for the last two; without effect on icebergs longer than `lock_max_length_m` |
| Bed depth and sea-surface elevation | step end, at the nearest node (on C-grids with levels, the floor of the containing cell, with elevation 0 m unless the layers move with the surface), or from `bed_map` at the geographic position, falling back to the mesh where the map has no value | `grounding`, `berg_water_depth` |

- **The ice volume is per area.** With `thickness_source: volume` give the mean
  thickness over the whole cell (`m_ice` of FESOM2, `sivol` or `sivolu` of NEMO,
  `SIheff` of MITgcm, `avg_sivol` of DestinE). If the output has the thickness of the
  floes (such as `sithick` of CMIP6 NEMO output), map the role `thickness` and
  set `thickness_source: thickness`.
- **Intervals between the records.** The interval of the ocean records is taken from
  the files of the run's own velocity (and any temperature or salinity variable the
  module reads). Where records are further apart than `max_forcing_interval_h`,
  `ocean_max_interval_d` or `ice_max_interval_d` ([§3](../iceberg.md)), `kelp info` and
  the run give a warning, and the run goes on: the fields are interpolated linearly in
  time. So long runs on 5-day or monthly output are possible. A higher value of the key
  silences the warning and changes nothing else. What longer means lose:
  - *Wind.* A monthly mean wind is much weaker than the wind itself
    ([surface_drift/setup.md](../surface_drift/setup.md) §3.3). The erosion by waves is
    worked out from the speed of the wind and comes out too small, and so does the wind
    drift.
  - *Ocean.* Monthly means have no eddies, so the drift has none either.
  - *Sea ice.* Monthly means drift at about half the speed of daily ones
    ([sea_ice/pure.md](../sea_ice/pure.md) §3).
- **Planning a long run.** One experiment shows what the interval of the records and the
  step do: 1000 icebergs over 325 days on the output of a global ocean and sea-ice model.
  Way and loss are at the end of the run, the distance is the median between the same
  icebergs in the run and in the first one (given for two runs).

  | Ocean and ice | Wind | `numerics.dt` | Median way | Share of the mass lost | Distance to the first run |
  |---|---|---|---|---|---|
  | daily means | hourly | 6 h | 292 km | 37.4 % | - |
  | daily means | hourly | 1 day | 316 km | 37.5 % | - |
  | 5-day means | hourly | 6 h | 276 km | 37.0 % | 31 km |
  | monthly means | hourly | 6 h | 283 km | 37.2 % | 111 km |
  | 5-day means | hourly | 5 days | 514 km | 37.2 % | - |
  | 5-day means | 5-day means | 5 days | 321 km | 34.3 % | - |

  Keep the step short, also on 5-day or monthly output: with a step of 5 days and hourly
  wind the icebergs went much too far. With a short step the interval of the ocean and ice
  records changed the way and the melt of the whole group little, but the place of the
  single iceberg by 31 and 111 km in the median. Even a 6-hour step is too long for hourly
  wind: in an open-water check of 800 m icebergs on monthly ocean and hourly ERA5 wind, a
  1-hour step differed by 31 m of 16 km a day from a direct calculation, while a 6-hour step
  differed by 350 m a day ([validation_and_performance.md](../validation_and_performance.md) §3).
  These are single experiments and no general bound.
- **The step and the ocean records.** With `rk2` and `rk4` every record of the ocean must
  lie on a step ([time_integration.md](../time_integration.md)). Means of calendar months,
  placed at the middle of each month, therefore allow a step of at most 12 h, and a step
  longer than the interval of the ocean records is refused.
- **Without sea ice.** With `lock: false` the `ice_stream` may be left out. The erosion
  is then that of open water, and `kelp info` says so. An `ice_stream` that is given
  must have `conc`, `u` and `v`, also with `lock: false`, where only `conc` is used.
- **`mode.max_levels`** saves memory in 3-D runs on FESOM2, FESOM 1.4 and HEALPix. The levels that
  are kept must reach the deepest keel, and with `basal_level: keel` the middle of the
  layer below it, because the temperature at the keel is taken between the middles of two
  layers. The refusal names the smallest `max_levels` that is enough. In 3-D on C-grid
  meshes, cutting `mode.max_levels` is refused because continuity `w` requires all layers.
- **An ice stream without any ice.** KELP decides from the values whether a concentration
  is a fraction or a percentage. Where no record that the run reads has ice, it cannot, and
  the run is refused. State the unit then: `conc: {name: a_ice, units: "1"}`.
- **HEALPix files.** The ocean and the ice are read in the pixel order that the file states: a
  variable (usually `crs`) with the attributes `grid_mapping_name = "healpix"`, `healpix_nside`
  and `healpix_order`, which is `"nest"` or `"ring"`. Without `healpix_order` the order is
  taken as `nest` ([healpix.md](../healpix.md) §2).

**Missing values.** A gap in a field does not stop the run. The module counts the steps
for every iceberg:

| Counter | What was missing | What the iceberg did in that step |
|---|---|---|
| `berg_n_no_wind` | the wind | no wind drift; the erosion is that of calm air |
| `berg_n_no_water` | a current, temperature or salinity that the melt needs | no melt and no erosion |
| `berg_n_no_ice` | the velocity or thickness of sea ice denser than 86 %; not counted for icebergs longer than `lock_max_length_m` | drifted freely |
| `berg_n_no_bed` | the bed depth or the elevation | no grounding test |
| `berg_n_no_map` | the map of `bed_map` had no value under the iceberg (only when `bed_map` is set) | used the bed of the mesh instead |

Where the ice concentration itself is missing, the module assumes open water and counts
nothing.

### 4.1 The bed from a map

When a coarse ocean mesh smooths out the shoals where icebergs ground, you can supply a
higher-resolution sea-bed relief in `data.maps` and point `modules.iceberg.bed_map` at it.
Use a single static NetCDF, Zarr, or kerchunk file on a 1-D longitude-latitude grid in
degrees, with units in metres (no unit conversion) and a bedrock relief rather than an
ice-surface relief (so floating ice shelves are not treated as land above sea level). Set
`positive: up` for heights where the sea bed is negative (ETOPO, GEBCO) or `positive: down`
for depths positive downward, and verify the `depth:` line of `kelp info` (land must appear
negative). Full details, the two rules (`footprint` and `centre`), and how to choose between
them: [bed_map.md](bed_map.md) §15; all `data.maps` keys and refusals:
[configuration/data.md](../configuration/data.md) §5.3.

---

## 5. Seed columns and the ten size classes of the NEMO icebergs

The sizes can stand in the seed file (`data.inicloud`), from column 7 on. Columns 1 to 6
are those of every seed file:

    lon  lat  depth  release_s  weight  cluster  length_m  width_m  thickness_m  scale

Set `depth` to 0. Fill `release_s`, `weight` and `cluster` with 0 where they are not
used. Delayed and pulsed releases work as in every run ([configuration/time.md](../configuration/time.md) §6), and
`utils/split_seeds.py` keeps all columns.

The following table has the ten size classes of the iceberg model of NEMO (Marsh et al.,
2015, Table 1). Mass, thickness and scale are given there. The sides follow from `L / W =
1.5` and a density of 850 kg m-3; the draft is `0.829 * H`.

| Class | Mass of one berg (kg) | `length_m` | `width_m` | `thickness_m` | Draft (m) | `scale` |
|---|---|---|---|---|---|---|
| 1 | `8.8e7` | `62.3` | `41.5` | `40` | 33.2 | `2000` |
| 2 | `4.1e8` | `103.9` | `69.3` | `67` | 55.6 | `200` |
| 3 | `3.3e9` | `209.3` | `139.5` | `133` | 110.3 | `50` |
| 4 | `1.8e10` | `426.0` | `284.0` | `175` | 145.1 | `20` |
| 5 | `3.8e10` | `517.9` | `345.3` | `250` | 207.3 | `10` |
| 6 | `7.5e10` | `727.6` | `485.1` | `250` | 207.3 | `5` |
| 7 | `1.2e11` | `920.4` | `613.6` | `250` | 207.3 | `2` |
| 8 | `2.2e11` | `1246.2` | `830.8` | `250` | 207.3 | `1` |
| 9 | `3.9e11` | `1659.2` | `1106.1` | `250` | 207.3 | `1` |
| 10 | `7.4e11` | `2285.5` | `1523.7` | `250` | 207.3 | `1` |

As a seed file (`bergs.dat`):

```text
# lon   lat  depth release_s weight cluster length  width  thick scale
-50.0 -66.0   0     0        0      0        62.3    41.5   40   2000
-50.2 -66.0   0     0        0      0       103.9    69.3   67    200
-50.4 -66.0   0     0        0      0       209.3   139.5  133     50
-50.6 -66.0   0     0        0      0       426.0   284.0  175     20
-50.8 -66.0   0     0        0      0       517.9   345.3  250     10
-51.0 -66.0   0     0        0      0       727.6   485.1  250      5
-51.2 -66.0   0     0        0      0       920.4   613.6  250      2
-51.4 -66.0   0     0        0      0      1246.2   830.8  250      1
-51.6 -66.0   0     0        0      0      1659.2  1106.1  250      1
-51.8 -66.0   0     0        0      0      2285.5  1523.7  250      1
```

---

## 6. Runs on 2-D output

Many archives keep only the surface fields. The defaults need all layers, so a 2-D run
with them is refused. Choose the surface options yourself:

```yaml
mode:
  Fdrift2D: true
  Fdrift3D: false
  time_dir: 1.0
  var_u: unod
  var_v: vnod
  var_eta: ssh

modules:
  iceberg:
    length_m:    {source: seed_column, column: 7}
    width_m:     {source: seed_column, column: 8}
    thickness_m: {source: seed_column, column: 9}
    scale:       {source: seed_column, column: 10}
    temp_var: temp
    salt_var: salt                 # not needed with basal_law: weeks_campbell1973 and basal_gate: none
    atmos_stream: atmos
    ice_stream: ice
    current: surface               # needed in 2-D
    side_melt: neshyba_josberger1980  # needed in 2-D
    basal_level: surface           # needed in 2-D
    slip_ref: current              # needed in 2-D, and in every run with current: surface
    grounding: false               # needed where the data have no bed depth
```

`mode.sigma_layer` must be `null` or `0`, and `mode.sigma_mean` must be `false`. The same
options also work in a 3-D run; the module then uses only the top layer. `basal_law:
three_equation` works too, with the temperature and the salinity of the top layer. At a
deep keel the water is often much colder or warmer than that.

---

### 6.1 Sigma layers (FVCOM, FESOM-C)

A 3-D run on sigma layers takes the mean over the draft from the layers at the place of the iceberg: the depth of the bed and the elevation of the sea surface are
blended from the nodes around it. `numerics.sample_interp` must be `barycentric` or `nearest`, and `mode.max_levels` is refused. Grounding compares the keel with the water depth at the
nearest node, as on every mesh with values at the nodes. An iceberg on the ground takes its melt from the water around its draft, not from the bed. FVCOM files hold wind and sea ice
themselves ([fvcom.md](../fvcom.md) §6); FESOM-C output holds no sea ice, so it needs `lock: false`.

## 7. Coasts, regional meshes, ice shelves, and C-grid runs

**Coast.** A coast stops only the motion against it. When the step of an iceberg would end
on land or cross land without a short way round through water ([beaching.md](../beaching.md)
section 7), KELP follows the straight path of this step, with the velocity at its start, to the
first edge of the mesh. From the start of the step the iceberg then goes only as far as the
part of the path that runs along this edge. It slides along the coast and keeps its distance
from it. If the coast bends into its way, the slide ends just before the bend, and the next
step follows the next piece of the coast. `berg_n_slid` counts these steps.

Where nothing is left of the motion, the iceberg is held: it stays where the step began.
This happens when it is pushed straight against the coast, and in a corner or a bay that
faces the push. `berg_n_held` counts these steps. A held iceberg goes on melting, as an
iceberg at rest, and drifts away when wind and current allow it.

The coast is that of the mesh, a line of straight pieces, on HEALPix and C-grid meshes a
staircase of cell edges. On C-grid meshes, icebergs cannot enter dry cells and slide along closed cell sides (`SideGrid.closed_sides`,
including closed faces between wet cells and closed walls at the border of the raster). An
iceberg on its way along a staircase coast is slower than the current, because it follows
every step of the staircase, and a pocket between two cells can hold it when the push
towards the coast is stronger than the one along it. On every mesh, KELP checks the straight
line from the start to the end of the step against coasts and ice shelves, so a long step does
not jump across a strip of land into water behind it ([beaching.md](../beaching.md) section 7);
still keep `numerics.dt` short against the scales of the flow and the coast because a stopped
or slid step starts from its step-start position.

An iceberg that is released on land or outside the mesh becomes `OUTSIDE`.

**Ice shelves.** A FESOM2 mesh with cavities goes on under the ice shelves. The front of a
shelf acts on an iceberg as a coast does. An iceberg released under a shelf becomes `OUTSIDE`
in its first step. A run of icebergs alone needs none of the settings that other particles need on such a
mesh ([../vertical/ice_shelves.md](../vertical/ice_shelves.md) §6.3), and takes currents on elements too. On C-grid meshes the readers refuse grids with ice-shelf cavities, ROMS in 3-D:
the NEMO reader refuses with `has ice-shelf cavities (IsfCav / misf > 1 / top_level > 1 /
isfdraft > 0 at wet columns); they are not supported (levels must start at the surface)`,
the MITgcm reader with `has partial cells above the lowest level: ice shelves are not
supported`, and the Oceananigans reader with `<n> columns have land above water (an ice shelf): not
supported`. Where a C-grid model represents ice shelves as land, their front is a closed
coast like any other.

**Regional meshes and open edges.** On FESOM2, FESOM 1.4, HEALPix, FVCOM and FESOM-C, the mesh does not say which of its
edges are coast and which are open water. A run on a regional mesh of these types is
therefore refused unless `boundaries_as_coast: true` is set. Every edge then acts as a coast,
also the open ones: icebergs do not leave the region, they collect at its edges and melt
there. `berg_n_held` and `berg_n_slid` count the steps at open edges too, so on such a regional
mesh they do not tell how often an iceberg met a real coast. Keep the
region large enough, and leave the melt near its open edges out of a map. Such a
mesh counts as regional when it was cut by one of KELP's extraction tools or by
`mesh.crop_bbox`, or when it covers less than 55 % of the globe (the world ocean covers about
71 %).

On C-grid meshes, the mesh distinguishes closed sides from open edges (`SideGrid.closed_sides`). Icebergs slide along closed sides and
leave through open edges with status `OUTSIDE` (`OUT_OF_BOUNDS`), keeping their step-start
position and step velocity and counted in neither `berg_n_held` nor `berg_n_slid`. A regional
box or crop therefore needs no `boundaries_as_coast` key, and setting
`boundaries_as_coast: true` is refused with:

```text
boundaries_as_coast: true, and this mesh knows its open edges: bergs leave there and slide along the coast; valid: no boundaries_as_coast
```

**Beaching.** `numerics.beaching` has no effect on icebergs. `kelp info` says so when it is
switched on.

### 7.1 C-grid configurations

On a C-grid (`mesh.nemo_grid: cgrid`, `mesh.type: mitgcm`, `icon`, `mom6`, `lonlat_centre`, `oceananigans`, `roms`), `numerics.uv_interp` is
set to `side` automatically, `numerics.sample_interp` is not needed for averages over the draft (they add up
the layers of the containing cell; the option only chooses how the temperature at the keel is
read: linear in depth, or `nearest` = the value of the layer), and no vertical-velocity file is needed (`w` comes from continuity of side
fluxes). The 10-m wind comes from a `reader: cf_latlon` or `reader: healpix` stream; sea ice comes from a
`data.aux_streams` entry using the reader of the run's own mesh (sea ice from `cf_latlon` is refused): on NEMO and
MITgcm with normal ice speeds at the U and V points ([sea_ice/cgrid.md](../sea_ice/cgrid.md) §14.1), on ICON-O, MOM6, ROMS and
`lonlat_centre` as [sea_ice/more_models.md](../sea_ice/more_models.md) §15 says. Sea-surface
elevation is 0 m (in a 3-D run whose layers move with the surface, that of the containing cell), and the bed is the floor of the containing cell on any mesh with levels
([§2.7](physics.md)).

Oceananigans writes no sea ice: leave `ice_stream` out there and set `lock: false`. So do runs whose region has none.

**NEMO (`mesh.nemo_grid: cgrid`)**, 3-D with sea ice from `siu`, `siv`, `siconc`, `sithick`
(for ice volume per area such as `sivol` or `sivolu`, map role `volume` and leave
`thickness_source: volume` at its default):

```yaml
mode:
  Fdrift2D: false
  Fdrift3D: true
  time_dir: 1.0
  track_failure_reason: true

numerics:
  dt: 10800.0
  integrator: rk2
  elem_search: local
  temporal_interp: true
  temporal_reconstruction: linear
  output_freq: 8
  diffusion:
    enabled: false

mesh:
  type: nemo
  nemo_grid: cgrid
  meshpath: path/to/mesh_mask.nc
  rotation: fesom2

data:
  ncinput: path/to/nemo_grid_T.nc
  ncinput_u: path/to/nemo_grid_U.nc
  ncinput_v: path/to/nemo_grid_V.nc
  inicloud: path/to/bergs.dat
  output_path: tracks_bergs_nemo.zarr
  time_stamp: centre
  time_window: calendar_day
  aux_streams:
    atmos:
      reader: cf_latlon
      path: path/to/wind_10m_*.nc
      variables: {u10: uas, v10: vas}
      time_averaging: instant
    ice:
      reader: nemo
      path:
        - path/to/siu_SIday.nc
        - path/to/siv_SIday.nc
        - path/to/siconc_SIday.nc
        - path/to/sithick_SIday.nc
      variables: {u: siu, v: siv, conc: siconc, thickness: sithick}
      time_stamp: centre
      time_window: calendar_day

time:
  start_time_idx: 0
  n_steps: 240
  on_exhausted: stop

modules:
  iceberg:
    length_m:    {source: seed_column, column: 7}
    width_m:     {source: seed_column, column: 8}
    thickness_m: {source: seed_column, column: 9}
    scale:       {source: seed_column, column: 10}
    temp_var: thetao
    salt_var: so
    atmos_stream: atmos
    ice_stream: ice
    thickness_source: thickness
```

**MITgcm (`mesh.type: mitgcm`)**, 3-D with ocean output (`UVEL`, `VVEL`, `THETA`, `SALT`)
and sea ice (`SIuice`, `SIvice`, `SIarea`, and `SIheff`, the ice volume per area):

```yaml
mode:
  Fdrift2D: false
  Fdrift3D: true
  time_dir: 1.0
  track_failure_reason: true

numerics:
  dt: 10800.0
  integrator: rk2
  elem_search: local
  temporal_interp: true
  temporal_reconstruction: linear
  output_freq: 8
  diffusion:
    enabled: false

mesh:
  type: mitgcm
  meshpath: path/to/mitgcm_grid.nc

data:
  ncinput: path/to/mitgcm_ocean.nc
  inicloud: path/to/bergs.dat
  output_path: tracks_bergs_mitgcm.zarr
  time_averaging: mean
  aux_streams:
    atmos:
      reader: cf_latlon
      path: path/to/wind_10m_*.nc
      variables: {u10: u10, v10: v10}
      time_averaging: instant
    ice:
      reader: mitgcm
      path: path/to/mitgcm_seaice.nc
      variables: {u: SIuice, v: SIvice, conc: SIarea, volume: SIheff}
      time_averaging: mean

time:
  start_time_idx: 0
  n_steps: 240
  on_exhausted: stop

modules:
  iceberg:
    length_m:    {source: seed_column, column: 7}
    width_m:     {source: seed_column, column: 8}
    thickness_m: {source: seed_column, column: 9}
    scale:       {source: seed_column, column: 10}
    temp_var: THETA
    salt_var: SALT
    atmos_stream: atmos
    ice_stream: ice
    thickness_source: volume
```
