# KELP vertical motion: under an ice shelf

> **Covers:** 3-D runs on a FESOM2 mesh with ice-shelf cavities: the configuration, what the mesh file must hold, what a
> particle does at the ice, what wind, waves, light and the physics modules do below it, what the run prints, and the limits.
> **Does not cover:** icebergs, which stop at the front of a shelf ([iceberg/inputs.md](../iceberg/inputs.md) §7); sea ice
> ([sea_ice.md](../sea_ice.md)).
> **Index of the guide:** [vertical.md](../vertical.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/engine/ceiling.py:keep_below`, `src/kelp/numerics/ceiling.py:ceiling_of`, `src/kelp/side_checks.py:refuse_under_ice`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

## 6. Under an ice shelf

FESOM2 can compute the water below floating ice shelves. On such a mesh the water of an element begins at the base of
the ice and not at z = 0. A 3-D run keeps its particles below that base. Nothing has to be switched on: the reader
finds the cavities in the mesh file. Depths stay metres below z = 0, so a particle on a base at 200 m has `z` = 200. A
2-D run does not use the depth and knows no base.

### 6.1 Set up the run

Four settings are needed. They hold for the whole mesh, also when all particles are far from the ice.

```yaml
mode:
  Fdrift2D: false
  Fdrift3D: true
  var_u: unod                   # currents on the nodes; u and v on the elements are refused
  var_v: vnod
  var_w: w
numerics:
  dt: 1800
  integrator: rk2
  uv_interp: barycentric        # needed by currents on the nodes
  w_interp: barycentric         # or nearest; the default leastsq is refused
  sample_interp: barycentric    # or nearest; needed when variables with a depth are sampled (temp, salt)
  temporal_interp: true
mesh:
  type: fesom2
  meshpath: path/to/fesom.mesh.diag.nc    # the file, not the folder of the ASCII mesh (6.2)
  rotation: fesom2              # advised poleward of 60 degrees; the output stays in geographic coordinates
data:
  ncinput: path/to/fesom2_output          # folder with unod, vnod, w
  inicloud: seeds.dat
  output_path: tracks.nc
  time_averaging: mean
time:
  start_time_idx: 0
  n_steps: 1000
```

Then run `kelp info` and look for two lines:

```text
  Ice shelves:       80 of 160 elements; particles stay below the ice (tops 100 to 100 m)
  Seeds:             5, of them 0 outside the mesh, 0 below the bed, 1 inside the ice, put on its base, ...
```

- **No line `Ice shelves:`** on a mesh that has cavities means that the mesh file does not tell where they are. Do not
  start the run; go to 6.2.
- **Seeds inside the ice** lie above the base. The run puts them on the base when they are released; `release_z` in
  the output keeps the depth that was asked for. When many seeds are meant to be in the water, correct their depths
  instead.

### 6.2 What the mesh file must hold

Take the mesh diagnostic `fesom.mesh.diag.nc` of the model run. KELP needs from it:

| Variable | Meaning |
|---|---|
| `ulevels` | first level of water of every element, counted from 1; above 1 under ice |
| `ulevels_nod2D` | the same of every node: the shallowest of the elements around it |
| `nlevels` or `zbar_e_bottom` | the bed of every element; without one of them `ulevels` is not read |

A file with only one of the first two is refused. `utils/extract_fesom_region.py` copies all of them from the source
mesh, so a cut-out region keeps its cavities.

A mesh without both variables, and the folder of an ASCII mesh, look like a mesh without cavities. What happens then
depends on the output files:

- Files that hold **missing values** in the ice stop the run at its first record with `velocity 'unod' has no value
  inside the water`. The message names the two variables. Do not fill the gap: it is the ice.
- Files that hold **zeros** in the ice let the run go on. Particles then enter the ice and stop there, `ALIVE`. The run
  warns once, `... elements have velocities of exactly zero in the first layer above moving water`, when its first record
  has whole elements where `u`, `v` and `w` are exactly zero at the top and not below. Stop such a run and take the complete
  mesh file. Small numbers instead of zeros give no warning.

`kelp info` does not read the records and sees neither.

### 6.3 What is refused

`kelp run` and `kelp info` refuse the same with the same words, before any output exists. One message names all settings
of the first three rows that must change; for a field of a stream (`data.aux_streams`) there is a message of its own. Only 3-D runs are refused, and not those of icebergs alone, which never come
below the ice.

| Setting | Why | Valid |
|---|---|---|
| `numerics.w_interp: leastsq` (the default) or `idw` | they take values of neighbours that may lie in the ice | `barycentric` or `nearest`; with `mode.w_source: zero` the key is not used and nothing is refused |
| `numerics.sample_interp: leastsq` (the default) or `idw`, when the run or one of its modules samples a variable with a depth from the model output or from a stream | the same: a particle at the surface in front of the ice would get the temperature of the water at its base | `barycentric` or `nearest` |
| currents on elements (`u`, `v`), with either value of `mode.uv_vertical` | the same | `var_u: unod`, `var_v: vnod` with `uv_interp: barycentric` |
| a mesh file with `ulevels` or `ulevels_nod2D` alone | the base would be known for a part of what is read | the complete mesh diagnostic (6.2) |

`mode.uv_vertical: linear` runs with currents on nodes. Between the base and the centre of the first layer of water
the current is that of this layer.

**When the model wrote only `u` and `v`.** KELP has no tool that brings them to the nodes. Make files with `unod` and
`vnod` before the run: in every layer the value of a node is the mean over the triangles around it that hold this layer,
weighted by their area. A triangle holds the layers from `ulevels` to `nlevels - 1`, counted from 1; leave the others out
instead of counting them as zero. FESOM2 makes its own `unod` and `vnod` in this way ([eddy_velocity.md](../eddy_velocity.md)
§7). For the next model run add `unod` and `vnod` to the output list.

### 6.4 What a particle does at the ice

The limit is the base of the ice in **the element that contains the particle**: the upper level of its first layer of
water. It is not the base at the nearest node, which can be shallower. After every step the run compares the end of
the step with this limit.

| The particle | What the run does |
|---|---|
| came **from open water** into an element where it lies above the base | The face of the ice is a wall, however little the particle lies above the base. |
| came **from an element under the ice** into another one where it lies above the base | This is a wall when the base there is deeper by **more than the first layer of water** of that element; a smaller step is followed, and the particle is put on the base. |
| was kicked into the ice by a **horizontal random walk** (`numerics.diffusion` with `kh_zonal`, `kh_meridional`) | The kick is not made, and the particle stays where the current of this step has brought it. This holds at the front and at every step of the base. |
| floats at the sea surface (`SURFACED`) and came under the ice | Every element under ice is a wall, however thin the ice is. |
| rose into the base within its element, by its own speed or with the water | It is put on the base. |
| was released inside the ice | It is put on the base, also in a later pulse. |
| lies exactly **on an edge or a node** between elements with different bases | The shallowest of these bases counts, at the release and in every step. A particle that is released on a node of the front keeps its depth. |
| came to an element where `mode.max_levels` keeps **no layer of water** below the ice | This is a wall at every depth. A particle that is released there becomes `OUTSIDE`. |

**At a wall** the particle goes along the ice. Of its way in this step it keeps the part parallel to the edge at which it
met the ice, counted from the place where the step began. So water that flows along a front with a small push into it goes
on along the front, and debris in an oblique wind drifts along it. When this new place would lie in the ice, outside the
mesh or behind land, the particle stays where the step began. In both cases it keeps its new depth, as far as the water
there reaches.

All of them stay in the run: `ALIVE` ones stay `ALIVE`, floating ones stay `SURFACED`.

*Why a wall:* the model lets no water through these faces. But a node at the front belongs also to open elements, its
current can point into the ice, and the interpolation between the nodes carries particles there. Putting all of them
on the base would bring surface water down to the base.

*Why a lower step is followed under the ice:* the base in the model is a stair of whole layers. Water that flows below a
base that gets deeper meets a step of one layer in the next element. Held there, many particles would hang on the stair.

**Horizontal random walk.** The current moves the particle first, with the rules above, also along a wall. The kick of the
random walk is made after that, from the place where the current has left the particle. It knows no water, so a kick that would end in
the ice is refused as a whole. Nothing of it is kept along the wall, and it leads no particle down a stair, because no
kick would bring it back up. In this way water at rest that fills the sea evenly stays even: at the front, beside its
corners, on a base with stairs in both directions, and together with vertical mixing. A refused kick does not change the vertical one
of the same step. Without vertical mixing a random walk is purely horizontal: a particle keeps
its depth and never comes under ice whose base lies deeper than the particle. Use `az_enabled` together with `kh_zonal` and `kh_meridional` when
the question is how much water is exchanged below the front.

**Vertical mixing** (`numerics.diffusion.az_enabled`, a constant or a field) acts between the base and the bed of the cell ([bounds.md](bounds.md) §4), as it
does between the surface and the bed in the open sea. The mixing is made after the bed rule ([bounds.md](bounds.md) §4) and the rule of the table, in the column
where the particle then is. An evenly filled column below the ice stays even.

### 6.5 Physics modules, wind, waves and light below the ice

The keys of the modules stay as they are. Below an ice shelf they act so:

- **A particle that reaches the ice stays `ALIVE` on its base**, whatever `surface_outcome` says. `to_surfaced` holds
  in the open sea only. The run says this once for each module that has such an outcome. A slick of `modules.oil` that
  is released under the ice begins as droplets on the base, and nothing freezes into sea ice there
  (`modules.sea_ice`).
- **What floats in the open sea does not get under the shelf**, with either value of `surface_outcome` and also where the
  ice is thin: the front stops it, and it drifts along the front.
- **There is no wind, there are no waves and there is no light.** `windage` and `stokes` push nothing, `resuspend`
  lifts grains by the current alone (`buoyancy_n_no_waves` counts these steps), and for `dvm` it is night: the animals
  go to the night band, or up to the base where the band is shallower.
- **The tide of `modules.tides` acts below the ice too**: particles keep their share of the water between the ice and the bed
  ([tides.md](../tides.md) §5).
- **Every field of a stream (`data.aux_streams`) without a depth is 0** below the ice, also where the file has no
  value there. This holds for a surface temperature or a surface chlorophyll too. Give such a field with its depth
  when it is meant for the water in the cavity: a field on the mesh with a depth is read as it is, and so are the
  fields of the run's own output.
- **Whether a particle is below the ice is asked at the start of the step.** A step that begins in the open sea and
  crosses the face keeps the light it began with. At its inner stages it still takes the wind and the waves of the
  file where the file has values under the ice; where it has none, they are 0 and the particle goes on. The next step
  takes none. So a wind file with values under the ice and one without give tracks that differ by the push of a part
  of this one step. A shorter `dt` makes the difference smaller.
- **Beside the front, in the open sea**, a wind on a grid of its own can be missing because one corner of its cell
  lies in a gap of the file. Such a particle is stopped as beside any gap
  ([surface_drift/missing_data.md](../surface_drift/missing_data.md)). Fill the gap in the file before the run: the
  values under the ice are not used except in the one step above.
- **`modules.biofouling`** takes only the sea surface as the place where a floating sphere is held. A sphere that
  rests on the base of the ice collects algae as if it rose through the water, so the time at which it begins to sink
  there is too early.

### 6.6 What the run says and writes

At the end, a run in which the ice did something prints one line. Parts that are 0 are left out:

```text
    ice shelf: 1 seeds inside the ice were put on its base; 1 particles stopped at its face (70 steps), 1 came onto its base (1 steps)
```

It counts the seeds that were put on the base, and for the face and for the base the particles and, in brackets, their
steps. The face stops the motion into the ice: the count holds the particles that went on along it, those that
stayed where the step began, and those whose kick of the random walk was refused. In a run that goes on from a restart file the line ends with `in this call` and counts from
there on.

**Which particles were in the cavity, and for how long?** No output variable tells whether a particle is under the ice.
Draw the cavity as a region of the in-run statistics, from the elements with `ulevels` above 1 in the mesh file, and let a
`regions` item count ([statistics/regions.md](../statistics/regions.md) §6.6). A box serves where the front follows a
meridian; `polygons` or a label file take any other shape ([statistics/places.md](../statistics/places.md) §5.3):

```yaml
statistics:
  grids:
    g: {lonlat: {lon: [0.0, 4.0, 0.1], lat: [-74.0, -73.6, 0.05]}}    # start, end, width of a cell
  labels:
    shelf: {grid: g, boxes: {cavity: [0.0, 2.0, -74.0, -73.6]}}       # west, east, south, north
  items:
    - {name: stay, type: regions, labels: shelf, per_particle: true, log: true}
```

```python
from kelp.statistics import open_statistics
from kelp.statistics.analysis import stays
table = stays(open_statistics("tracks_stats.zarr"), "stay")    # one row per stay
table["duration_days"], table["censored"]                      # censored: still inside at the end
```

A particle in the open sea above no ice, but inside the box, counts as inside: keep the edge of the region at the front.

- **Sea level.** Where the file has no `ssh` under the ice (a missing value), KELP counts it as 0 when it needs a
  number: in `numerics.beaching.use_eta` ([beaching.md](../beaching.md) §2) and in the physics modules. An `ssh` that
  is sampled with `mode.sample_vars` stays missing in the output.
- **Temperature, salinity** and other variables on the layers are filled node by node: a node under the ice has the value of
  its first layer of water also at every depth above that layer, and a node in open water has its own
  value at the depth of the particle. So a particle just below the ice, with all nodes of its element under ice of the same base, gets the
  value of the first layer of water. In an element at the front, or beside a step of the base, some nodes have water
  above the base, and the sample contains their values from the depth of the particle ([field_sampling.md](../field_sampling.md) §2).
- **Velocity asked for from Python** (`kelp.statistics.FlowSampler`) is NaN inside the ice.

### 6.7 Limits

- **The base is as coarse as the model's.** A particle can be put down by up to the thickness of the first layer in
  one step, and under a base that slopes down it can go down with it step by step. In front of the ice nothing is put down.
- **In a corner of the front** the way along one edge can end in the ice behind the next. The particle then stays where the
  step began, and a steady current can hold it there. This is rare: in synthetic runs of 5 days with a current of 0.1 m/s
  along fronts with bends and fronts that cut across the triangles, 0 to 0.5 % of the particles stood still at the end, and none
  with a random walk of 10 m2/s.
- **Along a ragged front** particles follow every edge of the triangles. In the same runs they came 0 to 4 % less
  far along the front than the current alone would have carried them, and up to 12 % less when released within a kilometre of it.
- **On a stair under the ice** a step of more than one layer is a wall. In synthetic
  runs of 4 days, 0 to 2 % of the particles below the ice stood still at the end where 12 % of the steps were that high,
  and 1 to 15 % where 34 % were. How many it is depends on the direction of the current: water that flows below a deeper base
  is held most often. A random walk frees such particles again.
- **Only the two ends of a step are compared.** A step longer than an element can jump over a narrow piece of ice.
  Choose `dt` so that the fastest water crosses less than one element in a step. For the same reason a step that meets a narrow
  piece of ice first and then the edge of the mesh ends there: the particle becomes `OUTSIDE` (or strands with `beaching`), it is not
  held at the ice.
- **The inner stages of `rk2` and `rk4`** that fall into the ice take the current of each node as a sample does: a node under the
  ice gives its first layer of water, a node in open water its own current at the depth of the stage. In an element
  at the front the two are mixed.
- **A backward run** (`mode.time_dir: -1`) follows the same rules, but it is not the exact reverse of a forward run
  where the ice held or moved a particle. The same is true at the bed ([bounds.md](bounds.md) §4).
- **`mode.max_levels`** must keep water below the deepest base of interest. Where it keeps no layer of water, the ice is closed at every
  depth (6.4).
- **The ice does not melt and gives no melt water**, and its base does not move.
- **Other models:** NEMO, MITgcm, Oceananigans and FESOM 1.4 meshes with cavities are refused, and so is ROMS in 3-D.
- **Cost:** with `numerics.elem_search: local` the rule adds one search of the element per step; with `walk` the
  element is known already. A horizontal random walk adds one more search, with `local` only.

The rules are tested on synthetic meshes, and on the output of a global FESOM2 mesh with cavities: 27 days with about
4000 particles, released 20 m below the ice and at the front. At the end none was in the ice, with the current alone, with
vertical mixing, with a random walk of 50 m2/s and rising at 1 mm/s. Over the last two days none stood still, except 2 % of the rising ones.
