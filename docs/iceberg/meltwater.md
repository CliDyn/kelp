# Icebergs: follow the fragments and the meltwater

> **Covers:** the chain of three runs (icebergs, fragments, meltwater) and the tool
> `utils/iceberg_seeds.py` between them: commands, complete configurations, clock and run
> lengths, the choice of `--mass`, how to read the answer, limits.
> The sections keep their numbers over all pages of this guide; the index is in [iceberg.md](../iceberg.md).
>
> **Code:** `utils/iceberg_seeds.py:Store`,
> `utils/iceberg_seeds.py:fragments`,
> `utils/iceberg_seeds.py:meltwater`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

---

## 11. Follow the meltwater

An iceberg run records how much mass left each iceberg by melting (`berg_melt_basal`,
`berg_melt_side`, `berg_melt_erosion`) and by breaking up (`berg_calved`), but it tracks
only the parent icebergs. To follow the fragments and then the meltwater itself, KELP uses
a chain of three runs linked by `utils/iceberg_seeds.py`:

- **Run A (parent icebergs):** runs `modules.iceberg` with `breakup: england2020` (or
  `huth2022`), recording `berg_calved` and the three melt variables.
- **Run B (fragments):** seeds fragments from run A's store with
  `utils/iceberg_seeds.py fragments` and runs `modules.iceberg` with `breakup: none`
  (fragments do not break up again).
- **Run C (meltwater):** seeds passive 3-D water particles from the stores of both run A
  and run B with `utils/iceberg_seeds.py meltwater`, and tracks them in the same ocean
  output without `modules.iceberg`, with vertical mixing (`az_const`), T/S sampling, and
  in-run statistics weighted by particle mass in kilograms.

If run A has `breakup: none`, skip run B and pass only run A's store to
`utils/iceberg_seeds.py meltwater`.

### 11.1 The commands

```bash
# 1. Parent icebergs (run A)
kelp run config_bergs_a.yaml

# 2. Build the fragment seed file from run A, then track the fragments (run B)
python utils/iceberg_seeds.py fragments tracks_bergs_a.zarr \
    --output fragments.dat --start 2005-01-02 --dt 21600
kelp run config_bergs_b.yaml

# 3. Build the meltwater seed file from runs A and B, then track the water (run C)
python utils/iceberg_seeds.py meltwater tracks_bergs_a.zarr tracks_bergs_b.zarr \
    --output water.dat --start 2005-01-02 --dt 21600 --mass 1.0e+8
kelp run config_meltwater_c.yaml
```

### 11.2 Complete configurations for runs A, B, and C

All three configurations share the same ocean output, mesh, start date and time step. The
daily means of 2005 carry the end of their day as time stamp, so the first record is that of
2 January and the runs start there. Run A stops after 360 days, so that runs B and C still
have forcing for the last fragments and their meltwater. Replace the placeholder paths with
the files on your system. A regional FESOM2, FESOM 1.4, HEALPix, FVCOM or FESOM-C mesh needs
`boundaries_as_coast: true` in runs A and B ([§7](inputs.md)); a regional C-grid mesh
distinguishes coasts from open edges and refuses `boundaries_as_coast: true`.

**Run A (`config_bergs_a.yaml`) — parent icebergs with breakup:**

```yaml
mode:
  Fdrift2D: false
  Fdrift3D: true
  time_dir: 1.0
  var_u: unod
  var_v: vnod
  var_w: w
  var_eta: ssh
  track_failure_reason: true

numerics:
  dt: 21600.0
  integrator: rk2
  uv_interp: barycentric
  w_interp: barycentric
  sample_interp: barycentric
  elem_search: local
  temporal_interp: true
  temporal_reconstruction: linear
  output_freq: 4
  checkpoint_freq: 120
  diffusion:
    enabled: false

mesh:
  type: fesom2
  meshpath: path/to/fesom2_mesh/fesom.mesh.diag.nc
  rotation: fesom2

data:
  ncinput: path/to/fesom2_output
  inicloud: path/to/bergs.dat
  output_path: tracks_bergs_a.zarr
  time_averaging: mean
  aux_streams:
    atmos:
      reader: cf_latlon
      path: path/to/forcing/wind_10m_2005_*.nc
      variables: {u10: u10, v10: v10}
      time_averaging: instant
    ice:
      reader: fesom2
      path: path/to/fesom2_output
      variables: {conc: a_ice, u: uice, v: vice, volume: m_ice}
      time_averaging: mean

time:
  start_date: "2005-01-02"
  n_steps: 1440
  on_exhausted: stop
  num_runs: 1

modules:
  iceberg:
    length_m:    {source: seed_column, column: 7}
    width_m:     {source: seed_column, column: 8}
    thickness_m: {source: seed_column, column: 9}
    scale:       {source: seed_column, column: 10}
    temp_var: temp
    salt_var: salt
    atmos_stream: atmos
    ice_stream: ice
    breakup: england2020
    breakup_rate_per_day: 4.0
    breakup_youngs_modulus: 1.0e+8
    seed: 7
    rho_berg: 850.0
    rho_water: 1025.0
    mass_quantum_kg: 1000.0
```

**Run B (`config_bergs_b.yaml`) — fragments from `fragments.dat`:**

Keep `rho_berg`, `rho_water`, and `mass_quantum_kg` identical to run A (the header of
`fragments.dat` prints the exact values read from run A's store) so that run B recovers
the exact calved mass in quanta. Set `breakup: none`, and set `time.n_steps` to a
multiple of `numerics.output_freq` that is at least the minimum printed by
`utils/iceberg_seeds.py fragments`.

```yaml
mode:
  Fdrift2D: false
  Fdrift3D: true
  time_dir: 1.0
  var_u: unod
  var_v: vnod
  var_w: w
  var_eta: ssh
  track_failure_reason: true

numerics:
  dt: 21600.0
  integrator: rk2
  uv_interp: barycentric
  w_interp: barycentric
  sample_interp: barycentric
  elem_search: local
  temporal_interp: true
  temporal_reconstruction: linear
  output_freq: 4
  checkpoint_freq: 120
  diffusion:
    enabled: false

mesh:
  type: fesom2
  meshpath: path/to/fesom2_mesh/fesom.mesh.diag.nc
  rotation: fesom2

data:
  ncinput: path/to/fesom2_output
  inicloud: path/to/fragments.dat
  output_path: tracks_bergs_b.zarr
  time_averaging: mean
  aux_streams:
    atmos:
      reader: cf_latlon
      path: path/to/forcing/wind_10m_2005_*.nc
      variables: {u10: u10, v10: v10}
      time_averaging: instant
    ice:
      reader: fesom2
      path: path/to/fesom2_output
      variables: {conc: a_ice, u: uice, v: vice, volume: m_ice}
      time_averaging: mean

time:
  start_date: "2005-01-02"
  n_steps: 1444
  on_exhausted: stop
  num_runs: 1

modules:
  iceberg:
    length_m:    {source: seed_column, column: 7}
    width_m:     {source: seed_column, column: 8}
    thickness_m: {source: seed_column, column: 9}
    scale:       {source: seed_column, column: 10}
    temp_var: temp
    salt_var: salt
    atmos_stream: atmos
    ice_stream: ice
    breakup: none
    rho_berg: 850.0
    rho_water: 1025.0
    mass_quantum_kg: 1000.0
```

**Run C (`config_meltwater_c.yaml`) — passive 3-D meltwater with weighted statistics:**

This configuration is also provided as `examples/config_iceberg_meltwater.yaml`.

```yaml
mode:
  Fdrift2D: false
  Fdrift3D: true
  time_dir: 1.0
  var_u: unod
  var_v: vnod
  var_w: w
  var_eta: ssh
  sample_vars: [temp, salt]
  track_failure_reason: true

numerics:
  dt: 21600.0
  integrator: rk2
  uv_interp: barycentric
  w_interp: barycentric
  sample_interp: barycentric
  elem_search: local
  temporal_interp: true
  temporal_reconstruction: linear
  output_freq: 4
  checkpoint_freq: 120
  diffusion:
    enabled: true
    scheme: uniform
    kh_zonal: 0.0
    kh_meridional: 0.0
    az_enabled: true
    az_const: 1.0e-4
    seed: 7

mesh:
  type: fesom2
  meshpath: path/to/fesom2_mesh/fesom.mesh.diag.nc
  rotation: fesom2

data:
  ncinput: path/to/fesom2_output
  inicloud: path/to/water.dat
  output_path: tracks_meltwater.zarr
  time_averaging: mean

time:
  start_date: "2005-01-02"
  n_steps: 1448
  on_exhausted: stop
  num_runs: 1

statistics:
  output_path: meltwater_statistics.zarr
  trajectories: {sample: 0.05, seed: 7}
  weights:
    quantum: 1000.0
    units: kg
  grids:
    so: {lonlat: {lon: [-180, 180, 1.0], lat: [-80, -40, 1.0]}}
  depth_bins:
    upper: [0.0, 50.0, 150.0, 300.0, 1000.0, 6000.0]
  windows:
    month: {every: 1M}
  items:
    - name: meltwater_mass
      type: counts
      grid: so
      depth_bins: upper
      by: [cell, depth, window]
      window: month
      weighted: true
    - name: meltwater_budget
      type: budget
      by: [window]
      window: month
      weighted: true
```

### 11.3 Clock, run lengths, chains, and shards

- **The clock (`--start` and `--dt`).** Record `g` of a trajectory store is the end of
  step `g`. Each seed is released at the record in which its mass loss appears, with
  `release_sec = t_record - start` computed in the calendar of the store. Pass as
  `--start` the instant at which the next run starts, and as `--dt` its `numerics.dt`.
  With `temporal_interp: true`, as here, a run starts at its `time.start_date`. With
  `temporal_interp: false` on time means it starts in the middle of its first averaging
  window, for example at 12:00 for daily means: pass that instant, and leave
  `time.start_date` in the configuration as it is. Any record with a loss
  that lies before `--start` or not a whole number of steps after `--start` is refused.
- **Smallest `time.n_steps`.** A particle released at step `n` of a run of `n` steps never
  moves. After writing the seed file, `utils/iceberg_seeds.py` prints the last release
  step `last` and states that the next run needs `time.n_steps` of at least `last + 1`.
  With `numerics.output_freq: f`, choose a multiple of `f` that is at least `last + 1`:
  otherwise the last fragments of run B are not written to run B's store and their melt is
  missing in run C.
- **End run A on a record boundary.** Losses that occur in steps after the last written
  record of a run (`time.n_steps` not a multiple of `numerics.output_freq`) are not in the
  store, so `utils/iceberg_seeds.py` cannot see them. Make `time.n_steps` a multiple of
  `numerics.output_freq` in both run A and run B.
- **Leave forcing margin after run A.** Run A must end at least two record intervals before
  the forcing ends, so that its last fragments (released at the last record of run A) and
  their meltwater (released at the last record of run B) still have currents to move in.
- **Resumes, shards, and chained segments.** A run continued with `kelp run --resume`
  produces one store and works directly. Shards of a run may be merged first with
  `utils/concat_trajectories.py` or passed to `utils/iceberg_seeds.py` as separate stores
  in order. If a run was executed as a chain of separate stores (one store per time
  segment), join the segments along time first (`docs/io_and_time/output.md` §5.7): passing a
  later segment alone is refused whenever an iceberg already carries losses from earlier
  records.

### 11.4 Choosing `--mass`, the printed account, and run B capsizing

`utils/iceberg_seeds.py` reads the cumulative integer quanta from the store in bounded
blocks (at most 20 million values per variable in memory) and works in exact integer
arithmetic.

- **Choosing `--mass`.** `--mass` (in kilograms) must be a whole multiple of
  `mass_quantum_kg` in every input store. The loss of an iceberg is cut into portions of `--mass` and one
  lighter rest, and each of them starts at the record in which half of it is lost, so that
  a portion is on average neither early nor late. For `fragments`, leave `--mass` out: the
  default is one quantum and gives one seed row per iceberg and record with a breakup. A
  larger `--mass` groups several breakups into one row. For `meltwater`, `--mass` is
  required and sets the mass of each water particle (each source — `base`, `side`, `waves`
  — is cut into portions of its own; `--sources` selects any subset). Choose it well below
  what one iceberg or fragment loses by the weakest source you care about: with a `--mass`
  above that loss, all water of this source starts at one place and time. The tool prints
  how much of each source is in seeds lighter than `--mass`; with more than about a tenth,
  take a smaller `--mass`. If the total seed count exceeds
  `--max-particles` (default `2 000 000`), the tool refuses without writing a file and
  prints a `--mass` value with which the seeds fit.
- **The printed account.** For every store and source, the tool prints the exact mass
  balance in quanta:

```text
tracks_bergs_a.zarr: mass quantum 1000 kg
  base: 81509097 quanta in the store = 81509097 in 818 seeds + 0 not placed; 0.379 % of it in seeds lighter than --mass
  side: 2165224 quanta in the store = 2165224 in 25 seeds + 0 not placed; 12.2 % of it in seeds lighter than --mass
  waves: 773877394 quanta in the store = 773877394 in 7742 seeds + 0 not placed; 0.0358 % of it in seeds lighter than --mass
  still ice at the last record: 25921345599 of 56138420000 quanta released
tracks_bergs_b.zarr: mass quantum 1000 kg
  base: 151318997 quanta in the store = 151318997 in 1545 seeds + 0 not placed; 2.13 % of it in seeds lighter than --mass
  side: 9657693 quanta in the store = 9657693 in 135 seeds + 0 not placed; 26.5 % of it in seeds lighter than --mass
  waves: 3451641030 quanta in the store = 3451641030 in 34547 seeds + 0 not placed; 0.0968 % of it in seeds lighter than --mass
  still ice at the last record: 25746904966 of 29359522686 quanta released
broken off and released again as fragments: 2.93595e+13 kg
44812 seeds
wrote water.dat
last release step 124: the next run needs time.n_steps of at least 125; with numerics.output_freq: f take a multiple of f, else the last particles are not in its store
```

  The line on the fragments compares the mass that broke off in run A with the mass that run
  B released. A difference is printed as a warning; it means that run B has another
  `rho_berg` or `mass_quantum_kg`, has no `scale` (column 10), or has no
  record after the release of the last fragments. When one of the stores has breakup, every
  store without breakup counts as a run of its fragments: make the meltwater of other
  icebergs in a call of its own. The ice of an iceberg that reached `time.max_age_days` is
  what was left of it at that age. A note tells when `--start` is not the start of the run in the
  store. For `fragments`, "not placed" counts calved quanta from an iceberg that never appears in
  any record with a positive thickness (for example, one that melted out before its first
  record). An iceberg that melted out after earlier records takes its thickness (or draft)
  from the latest earlier record with a positive value. Parents thinner than `1` m (the
  smallest thickness `modules.iceberg` accepts) produce fragments written with thickness
  `1` m and an adjusted `scale` so that the total mass stays exact; the tool prints how
  many seeds were adjusted. For `meltwater`, if no earlier record shows a draft, the water
  starts at the surface and the count is printed.
- **Fragments rolling immediately in run B.** A fragment starts as a block of length `3 l`,
  width `l`, and thickness `H`. The capsize criterion of [§2.6](physics.md) rolls any iceberg whose
  `W / H` is below `sqrt(6 * r * (1 - r))` (`0.9217` at default densities). Fragments
  therefore capsize at once in run B whenever `l / H < 0.9217`: for default densities this
  occurs for thicknesses above about `192` m with `E = 1.0e+7` Pa (`huth2022` default) and
  above about `1920` m with `E = 1.0e+8` Pa (`england2020` default, beyond the `1000` m
  maximum thickness). This behaviour follows directly from applying the capsize rule to
  blocks of width `l`.
- **Statistics of run C weighted in kilograms.** Column 5 of `water.dat` holds each water
  particle's mass in kilograms. Setting `statistics.weights: {quantum: 1000.0, units: kg}`
  (a static seed-column weight, matching `mass_quantum_kg`) makes every `weighted: true`
  item accumulate exact integer quanta of meltwater mass. In `meltwater_mass` above,
  `weight` divided by `steps_in_window` gives the mean meltwater mass (in kg) present in
  each grid cell and depth layer during each month, and `meltwater_budget` verifies that
  all released meltwater mass is accounted for across `not_released`, `alive`, and
  `outside` statuses. Water that is not yet released is not in the map.

### 11.5 Reading the answer

**Where the water is.** The map of the mean mass in each month, and the share of each
status in the budget:

```python
from kelp.statistics import open_statistics

items = open_statistics("meltwater_statistics.zarr").items
water = items["meltwater_mass"]
mass = water["weight"] / water["steps_in_window"]            # kg, by month, layer and cell
column = mass.sum("depth")                                   # kg below each cell
budget = items["meltwater_budget"]
share = budget["weight"] / budget["weight"].sum("status")    # alive, outside, not_released
print(share.to_series().unstack("status"))
```

Look at the budget first. A water particle that reaches a coast or an open edge of the mesh
leaves the run with the status `outside` and stays out of the map. Icebergs ground and melt
near coasts, so this share can be large; give it beside every map.

**At what depth the water enters.** The map shows where the water is, not where it entered.
The entry depth is in the seed file, column 3, with the mass in column 5:

```python
import numpy as np

lon, lat, depth, release_sec, kg = np.loadtxt("water.dat", comments="#", unpack=True)
for low, high in ((0, 10), (10, 100), (100, 1000)):
    here = (depth >= low) & (depth < high)
    print(low, high, "m:", round(100 * kg[here].sum() / kg.sum(), 1), "%")
```

Much of this answer is a rule and not a result: the water of the wave erosion starts at the
surface by definition, and it is often the largest part.

**How much comes from the fragments, or from one source.** The printed account gives the
masses. For separate maps, make one seed file per store (or per `--sources`) and one run C
for each. The water particles do not act on one another, so the maps add up to that of all
the water. Compare the icebergs and their fragments over the same dates: the icebergs stop
melting in the store when run A ends, while run B goes on, so a longer run B raises the share
of the fragments. The lines `still ice at the last record` say how much has not melted yet.

**How much the scheme matters.** `none`, `england2020` and `huth2022` give very different
amounts of fragments. `england2020` breaks off a fixed number of pieces per day in open water,
whatever the temperature, the waves and the size of the iceberg: with the default rate and
`H = 250` m it takes `4 * 3 * l^2`, about 1.8 km2, off the area each day. Compare this with
the known decay of an iceberg before the run. In `huth2022` the pieces follow the wave
erosion; its equation (16) takes the same length off both sides, so a long iceberg becomes a
narrow strip before it is gone. Run both and give the difference as part of the uncertainty.

### 11.6 Limits of the meltwater chain

- **Birth time resolution.** Fragments and meltwater particles are released at the record
  time in which the loss appears, so birth times are known only to the record interval of
  runs A and B. Daily records (`output_freq: 4` at 6-hour steps) are usually fine.
- **Release positions and depths.** Fragments and meltwater start at the centre of the
  parent iceberg (also when that centre is closer to a coast than the parent is long).
  Meltwater from the base starts at the draft, side melt at half the draft, and wave
  erosion at the surface, capped by `berg_water_depth` where that is positive (`min(draft,
  berg_water_depth)` first, then multiplied by `1`, `0.5`, or `0`). Buoyant rise of
  meltwater plumes along the submerged side of an iceberg is not computed.
- **Water at the coast.** Water particles that reach a coast leave run C as `outside`
  (§11.5).
- **A warning of run C about the bed.** On FESOM2, FESOM 1.4, HEALPix, FVCOM and FESOM-C,
  `berg_water_depth` includes the elevation of the sea surface (on C-grids elevation is 0 m
  unless the layers move with the surface), so the water of a grounded iceberg can start a
  few decimetres below the bed of the mesh. Run C says so and moves it to the bed; this is
  no mistake.
- **No sea ice in run C.** Run C is a passive ocean run without `modules.iceberg` and does
  not read sea-ice fields.
