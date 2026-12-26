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

Three settings are needed. They hold for the whole mesh, also when all particles are far from the ice.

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
  temporal_interp: true
mesh:
  type: fesom2
  meshpath: path/to/fesom.mesh.diag.nc    # the file, not the folder of the ASCII mesh (6.2)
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
  inside the water`. `kelp info` does not read the records and does not see it.
- Files that hold **zeros** in the ice let the run go on. Particles then enter the ice and stop there, `ALIVE`.

### 6.3 What is refused

`kelp run` and `kelp info` refuse the same with the same words, before any output exists. Only 3-D runs are refused.

| Setting | Why | Valid |
|---|---|---|
| `numerics.w_interp: leastsq` (the default) or `idw` | they take values of neighbours that may lie in the ice | `barycentric` or `nearest`; with `mode.w_source: zero` the key is not used and nothing is refused |
| currents on elements (`u`, `v`), with either value of `mode.uv_vertical` | the same | `var_u: unod`, `var_v: vnod` with `uv_interp: barycentric` |
| a mesh file with `ulevels` or `ulevels_nod2D` alone | the base would be known for a part of what is read | the complete mesh diagnostic (6.2) |

`mode.uv_vertical: linear` runs with currents on nodes. Between the base and the centre of the first layer of water
the current is that of this layer.

### 6.4 What a particle does at the ice

The limit is the base of the ice in **the element that contains the particle**: the upper level of its first layer of
water. It is not the base at the nearest node, which can be shallower. After every step the run compares the end of
the step with this limit.

| The particle | What the run does |
|---|---|
| came into another element and lies above the base there by **more than the first layer of water** of that element | The face of the ice is a wall. The particle goes back to the longitude and latitude where the step began and keeps its new depth, as far as the water there reaches. |
| came into another element and lies above the base there by one layer or less | It is put on the base. |
| rose into the base within its element, by its own speed or with the water | It is put on the base. |
| floats at the sea surface (`SURFACED`) and came under the ice | It goes back as at the wall, however thin the ice is. |
| was released inside the ice | It is put on the base, also in a later pulse. |

All of them stay in the run: `ALIVE` ones stay `ALIVE`, floating ones stay `SURFACED`.

*Why a wall:* the model lets no water through these faces. But a node at the front belongs also to open elements, its
current can point into the ice, and the interpolation between the nodes carries particles there. Putting all of them
on the base would bring surface water down to the base in one step.

*Why one layer is followed:* the base in the model is a stair of whole layers. Water that flows below a base that gets
deeper meets a step of one layer in the next element. Held there, many particles would hang on the stair.

**Vertical mixing** (`numerics.diffusion.az_enabled`, a constant or a field) acts between the base and the bed, as it
does between the surface and the bed in the open sea. The mixing is made after the rule of the table, in the column
where the particle then is. An evenly filled column below the ice stays even. The horizontal random walk comes before
the rule, so the wall holds for it too.

### 6.5 Physics modules, wind, waves and light below the ice

The keys of the modules stay as they are. Below an ice shelf they act so:

- **A particle that reaches the ice stays `ALIVE` on its base**, whatever `surface_outcome` says. `to_surfaced` holds
  in the open sea only. The run says this once for each module that has such an outcome. A slick of `modules.oil` that
  is released under the ice begins as droplets on the base, and nothing freezes into sea ice there
  (`modules.sea_ice`).
- **There is no wind, there are no waves and there is no light.** `windage` and `stokes` push nothing, `resuspend`
  lifts grains by the current alone (`buoyancy_n_no_waves` counts these steps), and for `dvm` it is night: the animals
  go to the night band, or up to the base where the band is shallower.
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
steps. In a run that goes on from a restart file the line ends with `in this call` and counts from there on. If a
large part of the particles was stopped at the face for many steps, look at them before you interpret how long water
stays at the front.

- **Sea level.** Where the file has no `ssh` under the ice (a missing value), KELP counts it as 0 when it needs a
  number: in `numerics.beaching.use_eta` ([beaching.md](../beaching.md) §2) and in the physics modules. An `ssh` that
  is sampled with `mode.sample_vars` stays missing in the output.
- **Temperature, salinity** and other variables on the layers have a value down from the base: between the base and
  the centre of the first layer it is the value of this layer ([field_sampling.md](../field_sampling.md) §2).
- **Velocity asked for from Python** (`kelp.statistics.FlowSampler`) is NaN inside the ice.

### 6.7 Limits

- **The base is as coarse as the model's.** A particle can be put down by up to the thickness of the first layer in
  one step, and on a base that slopes down it can go down with it step by step. In a synthetic run with a base that
  falls from 0 to 200 m over half a degree of longitude, a particle released at 3 m in front of it came to 200 m.
- **At the face the whole horizontal move of the step is undone**, also the part along the face. Water that flows
  along the ice with a small push into it stands still there; it does not slide.
- **Only the two ends of a step are compared.** A step longer than an element can jump over a narrow piece of ice.
  Choose `dt` so that the fastest water crosses less than one element in a step.
- **The inner stages of `rk2` and `rk4`** that fall into the ice read the current of the first layer of water below
  it.
- **A backward run** (`mode.time_dir: -1`) follows the same rules, but it is not the exact reverse of a forward run
  where the ice held or moved a particle. The same is true at the bed.
- **`mode.max_levels`** must keep water below the deepest base of interest. A particle released where no layer of
  water is kept becomes `OUTSIDE`.
- **The ice does not melt and gives no melt water**, and its base does not move.
- **Other models:** NEMO, MITgcm, Oceananigans and FESOM 1.4 meshes with cavities are refused.
- **Cost:** with `numerics.elem_search: local` the rule adds one search of the element per step; with `walk` the
  element is known already.

The rules are tested on synthetic meshes. A run on the output of a global FESOM2 mesh with cavities, 27 days with
about 4000 particles, had none in the ice at its end.
