# utils

Standalone tools, kept out of the `kelp` package. The data tools are
driven by their own YAML config (separate from the run config: copy the matching
`*.example.yaml`, edit the paths, and run); the others take command-line
arguments (`--help`).

| Tool | Driven by | What it does |
|------|-----------|--------------|
| `extract_fesom_region.py` | YAML (`--config`) | Cut a region out of a large FESOM2 mesh + variable files → a smaller NetCDF/Zarr subset that the FESOM2 reader loads directly. |
| `extract_healpix_region.py` | YAML (positional) | Cut a pixel subset out of a HEALPix store → one self-describing Zarr the HEALPix reader consumes transparently (docs/healpix.md §4). With an interface table (the store's own, else `source.levels`) every vertical axis is checked against it before any cut; `region.max_levels: M` then keeps M interfaces for w and M−1 entries for the layer variables, and the extract carries the table and the source's bed. `max_levels: 1` = a surface extract for 2-D runs (no table). For a sea-ice extract, list the ice variables (such as `uice`, `vice`, `a_ice`) explicitly under `variables:`. |
| `reconstruct_w.py` | YAML (positional) | Reconstruct Cartesian vertical velocity W from u, v, ssh when the model output has no W. |
| `reconstruct_w_healpix.py` | YAML (positional) | Reconstruct the vertical velocity w from layer u, v and the sea-surface height of a HEALPix store (whole sphere, NEST) into a store in the DestinE layout that the HEALPix reader takes through `data.ncinput_w`; resumable, one flag per record (docs/w_reconstruction.md §6). |
| `check_grid_hash_cell.py` | a run config | Report nodes per grid-hash window and widened anchors for candidate cells, at the seeds and the element centres. |
| `sort_seeds.py` | arguments | Sort a seed file by (HEALPix NEST cell, depth) for memory locality — sort first, then shard. Rows are moved whole, so extra columns such as the release offset and the weight stay with their particle. `--keep-pairs` sorts every cluster of the sixth column (`statistics.pairs`) as one unit by the key of its first row, which also gathers a cluster whose rows are scattered; without the flag the output is unchanged. A sorted seed file is no longer in lattice order: do not declare `statistics.seed_grid` for it (sort, or declare the lattice, not both). |
| `split_seeds.py` | arguments | Split a seed file into contiguous shards; each shard file carries `# kelp particle_offset N`. Rows are copied whole, so every shard keeps the extra columns (the weight column of `statistics.weights` included). `--keep-pairs` (needed for the shards of a run with `statistics.pairs`) moves every cut forward to a row where no cluster of the sixth column is open, refuses a file whose clusters are not runs of consecutive rows (sort it first with `sort_seeds.py --keep-pairs`), and records `keep_pairs` in the `shards_meta.npz` manifest; every check is made before a file is written or removed. Without the flag the output is unchanged. Sort first, then split. Do not shard a pulsed release (`time.n_pulses > 1`, or more than one `time.release_dates`): the tool reads only the seed file and cannot refuse it, but `kelp run` and `kelp info` refuse a pulsed configuration next to any shard header, the first shard with offset 0 included. |
| `concat_trajectories.py` | arguments | Merge shard Zarr outputs in shard order; equals the unsharded run bit for bit. Reads output format 2 and format 1; refuses mixed formats (see below). |
| `concat_statistics.py` | arguments | Merge in-run statistics stores: the shards of one run, the legs of one particle set (a killed store and its resumed store included) or independent jobs on a common step grid; the result equals the store of the one run it stands for (see below). |
| `seed_by_transport.py` | YAML job (positional) | Write a seed file along a section whose fifth column is the volume transport each seed carries (m³ s⁻¹), from the velocity the run of a configuration reads; for weighted crossings and `face_transports` items (see below). |
| `iceberg_seeds.py` | arguments | Turn the trajectory store of an iceberg run (`modules.iceberg`) into a 10-column seed file of fragments (`fragments`) or a 5-column seed file of meltwater particles (`meltwater`) with exact integer-quanta mass accounting (see below). |
| `fetch_nemo_test_data.py` | arguments | Download the public ORCA05 / eORCA025 / ORCA2 sources and write the crops of the data-gated NEMO tests (`KELP_TEST_NEMO_DATA`), idempotent, `--verify`. |

---

## `extract_fesom_region.py` — regional subsetting

The memory lever for big meshes: extract a region once, then track on the small
subset (lighter mesh load and per-step I/O). Variables on **nodes** or
**elements** are auto-detected by matching mesh sizes; output is streamed
timestep-by-timestep (bounded memory).

```bash
cp utils/extract_fesom_region.example.yaml my_extract.yaml   # edit paths + region
python utils/extract_fesom_region.py --config my_extract.yaml
```

Config sections (full annotated example: `extract_fesom_region.example.yaml`):

- **`source`** — `mesh` (FESOM2 diag NetCDF, required) and the variables to cut.
  Velocity as `u_path`/`v_path` (+ optional `w_path`/`ssh_path`) or an `input`
  directory of `u*`/`v*`/… ; any extras under `extra_vars` (node- or
  element-based). Common name aliases (`temp`/`thetao`, `salt`/`so`) are applied.
  For a pure sea-ice extract, point `u_path` and `v_path` at `uice` and `vice`
  and include `a_ice` in `extra_vars` (or list `uice`, `vice`, `a_ice` in the
  extractor's `variables:` for `extract_healpix_region.py`).
- **`region`** — `mode: bbox` with a nested `bbox: {min_lon, max_lon, min_lat,
  max_lat}`; or `center_radius` with `center: {lon, lat}` + `radius_km`; or
  `polygon` with `polygon_path`. An element is kept when it intersects the
  closed region (`bbox`/`polygon` in the lon/lat plane, the circle on the
  sphere: a region inside one element, or crossing an element without
  holding one of its vertices, keeps that element), so the cut follows the
  region's shape, not its bounding box. A circle that reaches a pole spans
  every longitude.
  `halo_layers` adds boundary element rings (1–2 avoids edge artifacts).
- **`time`** — index-based `start` / `stop` / `step`.
- **`output`** — `dir`, `format: netcdf|zarr`, `layout: split|combined` (split =
  one file per variable, recommended for KELP), optional `zarr_chunks`.
- **`metadata`** — optional provenance written into output attributes.

Point KELP at the result:

```yaml
mesh: { type: fesom2, meshpath: path/to/output_subset/fesom.mesh.diag.region.nc }
data: { ncinput: path/to/output_subset }
```

The subset mesh keeps the level variables of the source diagnostic when it has
them: `nlevels`, `ulevels` and `zbar_e_bottom` for the kept elements and
`nlevels_nod2D` and `ulevels_nod2D` for the kept nodes, values and signs as in the source, and the
model's element areas `elem_area` for the kept elements (the FESOM2 reader uses them
in place of its own spherical areas; a subset written before the tool kept them
falls back to those). The FESOM2
reader declares each element's bottom from `nlevels` / `zbar_e_bottom`; depth-linear
u/v on element data (`mode.uv_vertical: linear`) needs them, so a subset written
before the tool kept them must be extracted again.

The individual `source`/`region`/`output` settings can also be given as CLI flags
(`--mesh`, `--bbox`, `--output-dir`, …); run with `-h` to list them.

**Limitations:** a region is one longitude interval: one that crosses the
dateline is given in continuous longitudes (e.g. `min_lon: 170`, `max_lon: 190`),
never as `min_lon > max_lon` (triangles across the ±180 seam are handled either
way); polygons are simple (GeoJSON `Polygon`); time selection is index-based only.

---

## `reconstruct_w.py` — vertical-velocity reconstruction

Reconstruct Cartesian W (positive-down) from FESOM2 horizontal velocities and
SSH when the output has no W (or only `w_ALE`). FESOM 1.4 inputs are refused before
anything is loaded (an ASCII mesh directory holding `nod3d.out`; u over the 3-D nodes
or on levels starting at the surface): their u/v lie on the levels, and the output
holds `wo`. Two methods:

- **`divergence`** — integrate continuity from the surface down (weak-form
  shape-function divergence on the triangular mesh).
- **`ale`** — heuristic `w_cart ≈ w_ALE − (1 − D/H)·ssh_t` (fast, approximate).

```bash
cp utils/reconstruct_w.example.yaml my_w_config.yaml          # edit paths
python utils/reconstruct_w.py my_w_config.yaml                # or --method divergence|ale|auto
```

Config keys (full example: `reconstruct_w.example.yaml`): `source` (mesh + u/v/ssh),
`output`, `method` (`auto`/`divergence`/`ale`), `correct_bottom`, `use_nod_area`,
`max_levels`, `time_range`.

The output (`w.reconstructed.nc` / `.zarr`) is read by the FESOM2 reader via
`data.ncinput_w`:

```yaml
data:
  ncinput:   path/to/u.nc
  ncinput_v: path/to/v.nc
  ncinput_w: path/to/w.reconstructed.nc
```

---

## `reconstruct_w_healpix.py` — vertical velocity for HEALPix stores

Rebuilds the vertical velocity w from continuity for a HEALPix store that carries
the layer velocities u, v and the sea-surface height but no w (ICON in the
DestinE stores, for example), and writes it into a Zarr store in the DestinE
layout, which a 3-D run takes through `data.ncinput_w`. The method, its options,
the output layout and the limits of the reconstructed field are in
`docs/w_reconstruction.md` §6; read the limits there before using the result.
The source must be the whole sphere in NEST order (no regional extract), with
at least two records; it needs the `healpix` and `zarr` extras.

```bash
cp utils/reconstruct_w_healpix.example.yaml my_w_healpix.yaml   # edit paths
NUMBA_NUM_THREADS=<cores of the job> python utils/reconstruct_w_healpix.py my_w_healpix.yaml
```

Set `NUMBA_NUM_THREADS` to the cores the job has: with Numba's default thread
count on a login node the kernels ran about 30 times slower on small grids.
Measured on one day of ICON data at nside 1024 with 72 layers and
`filter_sigma_km: 13`: 69 s for the daily record on 32 cores (93 s including the
geometry build and the Numba compilation), a peak memory of 19 GB, and 1.9 GB on
disk per daily record with the default compression (about 230 GB for 120 days).

The YAML (full example: `reconstruct_w_healpix.example.yaml`; unknown keys are
refused, relative paths are taken from the current directory):

- `source` — `path` (u, v and the sea-surface height), optionally `v_path` and
  `eta_path` for v and the sea-surface height in their own stores (same time axis
  and cells), `levels` (an `aux3d.out` path or a list of the K interface depths
  in m, starting at 0; the store's own `level_interfaces_m` wins, and both given
  and different is refused), `var_u` / `var_v` / `var_eta` (default: the HEALPix
  reader's aliases);
- `output` — `path` and `var_w` (default `avg_wo`);
- `time_range` — `[start, stop]` record indices, stop excluded; `null` = every
  record;
- `filter_sigma_km` — `null` (default) = no filter; for ICON on the DestinE
  nside-1024 stores use 13, the calibrated width (`docs/w_reconstruction.md`
  §6.4); widths up to 2.85 km at nside 1024 round to no filter pass and are
  refused;
- `coastal_fill` — `true` (default) refills the ring of coastal pixels at each
  interface from the open water;
- `bed_zero` — `true` (default) sets w = 0 at each column's bed interface.

The sea-surface height tendency is centred over the neighbouring records inside
the store and one-sided at the store's first and last record, whatever
`time_range` says.

**Resume and parallel jobs.** The output store carries a flag `filled_<var_w>`
per record, set to 1 after the record's w is written. A re-run with the same
YAML computes only the records of `time_range` whose flag is not 1, so a job
killed by its wall clock, or in the middle of a record, is continued by running
it again; a re-run with other settings (filter, coastal fill, bed rule, sources,
names, interface table) is refused, naming the attribute that differs. Once the
store exists, jobs on disjoint `time_range`s may run at the same time; create the
store with one job first (two jobs creating it at once collide). A record whose
input flags (a `filled_<var>` variable in the source store) are not 1 is skipped
with a warning and the tool exits with code 2; it is computed by a later re-run
once its inputs are filled. u or v holding data in a K-th level stops the tool at
that record with an error; the records already written keep their flags, and a
re-run resumes after the store is fixed.

Point the run at the result; `data.ncinput` must be the source store (or one on
the same time axis), and the run's interface table the one the tool used:

```yaml
mode:
  Fdrift2D: false
  Fdrift3D: true
  var_w: avg_wo
mesh:
  type: healpix
  meshpath: path/to/store.zarr
  levels: path/to/aux3d.out       # the table the tool used, when the store carries none
data:
  ncinput:   path/to/store.zarr   # u, v and the sea-surface height: the tool's source
  ncinput_w: path/to/w.zarr       # the tool's output
```

A run that reaches a record the tool has not written is refused at that record;
reconstruct a margin around the run's period (a step also reads the next
record, PCHIP the next two). The run uses the whole stores (`mesh.crop_bbox`
for a region): the extractor cannot cut a store that holds only w.

---

## `concat_trajectories.py` — merging shards

```bash
python utils/concat_trajectories.py merged.zarr shard000.zarr shard001.zarr ...
```

Merges the Zarr outputs of a sharded release along the particle axis, in shard
order (`--help` lists the options and the safety checks). It reads both
trajectory output formats (`docs/io_and_time/output.md` §5):

- **Format 2** (global attribute `kelp_output_format = 2`, record dimension
  `time`): the merged store keeps the record dimension `time`, the `time`
  `units` and `calendar`, and the `release_*` variables (one value per
  particle, concatenated like the particles). Every other `(trajectory,)`
  variable — the per-trajectory module properties, of any integer or float
  dtype — is joined the same way in its own dtype, thinned shards included;
  its dtype and attributes must be equal in every shard, else the merge is
  refused naming the variable and the shard. Float arrays keep NaN as fill
  value, and the merged `trajectory` holds the global particle index, starting
  at the first shard's `particle_offset`. A shard written without velocity
  variables because none of its particles was ever alive gets NaN velocities,
  as format 2 records them for particles that are not alive.
- **Format 1** (no `kelp_output_format`, record dimension `obs`): shards merge
  as before, including the zero back-fill of `vel_w` for a 2-D shard whose
  particles were never released.
- **Refused:** shards that differ in `kelp_output_format`, in the name of the
  record dimension (`obs` against `time`), or in the `units` or `calendar` of
  `time` — the merge compares the time values, and equal numbers on different
  epochs are not the same instants. Every other run-defining attribute must
  agree as well, among them the module attributes of a run with physics
  modules: `modules_record` (each module's settings), and when a module draws
  random numbers `modules_seeds` and `modules_realization_id` — so two
  buoyancy shards with other `seed` values, two DVM shards with other bands, or
  two realizations of one run are refused, naming the attribute and both
  values, before the merged store is created. With `--independent-shards`
  `modules_seeds` may differ, like `diffusion_seed` and `beaching_seed`; one
  module seed shared over overlapping particle indices is refused.
- **Thinned shards** (`statistics.trajectories: {every_nth: N}` or `{sample: p,
  seed: s}`, attribute `n_particles_run`): each shard holds only its selected
  particles, under their global ids. The order and overlap checks use each
  shard's full particle range, the merged store keeps those ids and carries
  `n_particles_run` summed over the shards, and a shard without a selected
  particle is accepted. `statistics_trajectories` (`"every_nth:N"` or
  `"sample:<p>:<seed>"`) must be equal in all shards. A hash sample keeps the
  same particles in a shard as in the unsharded run, so the merge equals the
  thinned file of the unsharded run.
- **Resumed shards** (`kelp run --resume`): the attribute `kelp_run_record`,
  which identifies the resumable run of one shard (its particle offset and seed
  file), differs between the shards; the merge leaves it out of the comparison
  and does not copy it into the merged store, which is not itself a resumable run.
- **Precision** (`numerics.output_float32`): every per-record variable must have
  one dtype in all shards; shards written with and without the key are refused,
  and the message names the variable. A merge of float32 shards is float32 and
  keeps the attribute `output_float32 = 1`.

---

## `seed_by_transport.py` — seeds weighted by transport

```bash
python utils/seed_by_transport.py job.yaml [--force]
```

Cuts a section into pieces and depth cells, splits each cell into `N × N` sub-cells
(along the piece only in 2-D) so that no seed carries more than `max_transport`,
and writes one seed per sub-cell centre (1 cm before the section, so that the run counts it
when it crosses) with the weight `|T|`, the magnitude of
the transport through the sub-cell computed from the velocity the run of `config`
reads there at each release instant (`kelp.statistics.sample_velocity`). The sign
of the transport is never in the weight: a run that reads the file with
`statistics.weights` gets it from the direction in which each particle crosses a
line or a face. The job file (example with comments:
`seed_by_transport_example.yaml`; paths relative to the job file; unknown keys
refused):

- **`config`** (required) — the run configuration; it needs `time.start_date`
  and `numerics.dt`, and is refused with `time.n_pulses` other than 1,
  `time.release_dates` or `time.num_runs` above 1 (the release instants are rows of
  the file). A 3-D side-velocity run with `cell_metres == "porous"` (for NEMO,
  `mesh.nemo_partial_cells: porous`) is refused before any velocity is read,
  because the depth of a partial bottom cell then spans the full reference layer
  and would overstate its transport; use `shrunk`, which carries the same fluxes.
- **`section`** (required) — `{file: path.geojson}` or `{inline: [{name, coords}]}`
  as `crossings.lines`; a line with `depth_range` is refused.
- **`max_piece_km`** (default `5.0`) — the longest piece of the section.
- **`depth_edges`** (3-D, required there) — at least two depths ≥ 0, strictly
  increasing; each depth cell is clipped to the run's bed at each column. On a
  sigma mesh (FESOM-C, FVCOM) that bed is the deepest interface the run keeps, so it follows
  `mode.max_levels` where levels are shared.
- **`thickness`** (2-D, required there) — the layer thickness in metres.
- **`release_sec`** (required) — the release offsets, each a whole number of
  steps of `numerics.dt`, two never on one step, before the run's last step.
- **`max_transport`** (required) — the largest transport of one seed, m³ s⁻¹
  (write `10000.0` or `1.0e+4`: YAML reads `1e4` as text).
- **`direction`** (default `both`) — `positive`, `negative` or `both`: keep the
  sub-cells whose transport goes toward the `+` side of the section (the left of
  its vertex order), away from it, or both.
- **`output`** (required) — the seed file (five columns `lon lat depth
  release_sec weight`, comment lines with the job keys and, per release instant,
  the rows, the sum of the weights and the net transport toward the `+` side); an
  existing file needs `--force`.

The file can be sorted with `sort_seeds.py` and sharded with `split_seeds.py`.
The weights are a quadrature of the run's interpolated velocity, not the model's
own face transports. The quadrature, the bed clipping, what remains of the
quadrature error and the refusals are described in `docs/statistics/velocity_and_seeds.md` §6.19.

---

## `iceberg_seeds.py` — fragment and meltwater seeds from iceberg runs

```bash
python utils/iceberg_seeds.py fragments STORE [STORE ...] \
    --output fragments.dat --start ISO --dt S [--mass KG] [--max-particles N] [--sort] [--force]
python utils/iceberg_seeds.py meltwater STORE [STORE ...] \
    --output water.dat --start ISO --dt S --mass KG [--sources base,side,waves] [--max-particles N] [--sort] [--force]
```

Turns the trajectory store (NetCDF or Zarr, format 2) of one or more iceberg runs
(`modules.iceberg`) into the seed file of a follow-up run on the same dates
(`docs/iceberg/meltwater.md` §11):

- **`fragments`** — reads `berg_calved` and `berg_thickness` and writes one 10-column seed
  row (`lon lat 0 release_sec weight_kg 0 3l l H scale`) per iceberg and record with
  a breakup (`--mass` groups several breakups into one row; default: one mass quantum of the
  store). Parents that melted out use the
  latest earlier positive thickness (bergs with none are counted as `not placed`); parents
  thinner than `1` m are written `1` m thick with `scale` preserving the exact mass. All
  input stores must share `rho_berg`, `rho_water`, `mass_quantum_kg`, and calendar; the
  seed file header prints those values for the fragment run (`breakup: none`).
- **`meltwater`** — reads `berg_melt_basal` (`base`, depth = draft), `berg_melt_side`
  (`side`, half the draft), and `berg_melt_erosion` (`waves`, depth = 0 m) — or any subset
  selected by `--sources` — and writes 5-column passive water seeds (`lon lat depth
  release_sec weight_kg`) of `--mass` kg each (plus one lighter particle per berg and
  source). Each starts at the record in which half of it is lost. It prints how much of each
  source is in lighter particles (then take a smaller `--mass`), how much is still ice, and a
  warning when the runs of the fragments did not release the mass that broke off (every store
  without breakup counts as such a run when another store has breakup). Depths are capped by `berg_water_depth` where that is
  positive (`min(draft, berg_water_depth)` before applying the factor `1`, `0.5`, or `0`);
  if no earlier record shows a draft, water starts at the surface. Stores with different
  `mass_quantum_kg` are accepted as long as `--mass` is a whole multiple of each.

**Accounting, clock, and limits:**

- Reads in bounded blocks (at most 20 million values per variable in memory) in exact
  integer quanta and prints `in the store = in seeds + not placed` per store and source.
  Exceeding `--max-particles` (default `2 000 000`) refuses without writing and suggests a
  `--mass` with which the seeds fit.
- `--start` is the instant at which the next run starts, in the calendar of the store: its
  `time.start_date` with temporal interpolation; without it, on time means, the middle of
  its first averaging window (12:00 for daily means). `--dt` is its `numerics.dt`. Every record with a
  loss must fall at or after `--start` on a whole multiple of `--dt`.
- Prints the last release step `last` and the minimum `time.n_steps` (`last + 1`; choose a
  multiple of `numerics.output_freq` at least that large). Losses after the last record of
  a run (`time.n_steps` not a multiple of `numerics.output_freq`) are not in the store and
  cannot be seen.
- A run continued with `--resume` is one store and works directly; shards may be merged
  first or passed as separate stores; segments of a chain with one store per segment must
  be joined along time first (`docs/io_and_time/output.md` §5.7).

---

## `concat_statistics.py` — merging statistics stores

```bash
python utils/concat_statistics.py --kind shards merged_stats.zarr s0_stats.zarr s1_stats.zarr ...
python utils/concat_statistics.py --kind legs   job_stats.zarr segments/stats_*.zarr
python utils/concat_statistics.py --kind jobs   all_stats.zarr jobA_stats.zarr jobB_stats.zarr
```

Merges the statistics stores of `statistics:` runs into one store of the same
format, with one generation. Inputs may be given in any order; every check runs
before anything is written, and a refusal names the input and the field.

- **`--kind shards`** — the stores of the particle shards of one run. They must
  agree in configuration, `statistics.job`, realization, clock and covered
  steps; their particle ranges must be disjoint and together equal the full
  range: the stores' own expected range, `--expected-particles N` (counted from
  the first particle of the inputs) or `--manifest shards_meta.npz` (from
  `split_seeds.py`); every source given must agree. Dense arrays are added,
  tables concatenated in particle order, rows merged in canonical order; the
  result equals the unsharded run's store bit for bit (rotated meshes are the
  exception: their shard trajectories already differ at round-off).
- **`--kind legs`** — the consecutive legs of one particle set, sorted by their
  first step. Every leg but the last is read through its complete generation
  that ends at the step before the next leg starts, so a killed store and the
  store resumed from its checkpoint merge without a duplicate or a gap. A gap,
  an overlap, an input given twice and a superseded leg (two inputs that start
  at the same step) are refused, the last two with the path to drop.
- **`--kind jobs`** — independent runs of one experiment (equal configuration
  except the time window and `statistics.job`; distinct job keys; a calendar
  time axis; whole-second `t_g0` and `dt`). Each job's steps move onto the step
  grid of the first job in run order (`rebase`); rows and tables get a `job`
  column, and every table row the `last_covered_step` of its own job, where a
  particle of a job that ended earlier is censored.
- **Order:** the kinds compose — `legs` per shard and per job, then `shards` per
  job, then `jobs`.
- **Headroom:** the merged particles and the covered step span must fit the
  smallest `statistics.headroom` scope of the inputs, per axis. A run's default
  scope is its planned steps times its expected particle range: the whole
  release for a shard with `shards_meta.npz` beside its seed file, else its own
  particles. A merge that grows beyond that (a `jobs` merge, shards without the
  manifest) needs the merged scope declared in every run.
- **Weights:** stores of runs with `statistics.weights` carry a `weights` section in
  their compatibility record (quantum, units, particle count, the exact sum of the
  integer weights, a digest of them). `--kind legs` compares it whole and keeps it;
  `--kind shards` and `--kind jobs` compare only the quantum and the units and write
  a merged record (the particle counts and sums added; for shards a digest of the
  inputs' offsets, counts and digests in particle order, for jobs none). Weights that change during the run
  (`statistics.weights.property`) have no sum and no digest: `property`, `quantum`, `max` and `units` are compared. That shards
  digest depends on how the shards are grouped: merge the shards of every leg the
  same way. The weight twins are added like the counts.
- **Per-particle tables:** the end record and the release columns of the `_set`
  table, the `along_path` tables and the positions tables are kept from the last
  leg and concatenated across shards and jobs, never added; a `--kind jobs` merge
  rebases their integer step columns (`end_n`, `release_n`, `min_n_*`, `max_n_*`,
  `first_contact_n`, `last_contact_n`) and those of the tables of `crossings`, `regions`,
  `field_events` and `pair_separation` where they are ≥ 0, leaving −1 ("none") alone. Dense arrays split by `class` are added class by class.
- **`--chunk-rows N`** — merge event rows (of every unnamed and named stream)
  in particle ranges of at most about `N` rows (default `4,000,000`, four times
  the part flush size), keeping memory bounded at roughly three times the bytes
  of `N` rows plus a small coarse index per part, independent of the total row
  count. The output does not depend on `N`, but read volume does: each part is
  one chunk read whole by every range that overlaps it, so raw run parts are
  read roughly `2 × rows / N` times and already-merged parts (1,000,000 rows in
  canonical order) roughly `1 + 2,000,000 / N` times (about 1.5 at the default).
  Raise `--chunk-rows` when merging very large raw row streams if memory allows.
- An existing non-empty output is replaced only with `--force`; the output may
  not be one of the inputs.

---

## `fetch_nemo_test_data.py` — the data-gated NEMO test directory

`tests/test_nemo_cgrid_data.py` and `tests/test_nemo_cgrid_lagrangian.py` skip
unless `KELP_TEST_NEMO_DATA` is set. One command builds it:

```bash
python utils/fetch_nemo_test_data.py all --verify      # default --out ./.tmp/data/nemo_crops
export KELP_TEST_NEMO_DATA=$PWD/.tmp/data/nemo_crops
python utils/fetch_nemo_test_data.py all --dry-run     # list the source URLs only
```

Sources: ORCA05 = Zenodo 3755721 (CC-BY-4.0; 3.8 GB of year-2011 files fetched into
`<out>/_sources/orca05/`, `--drop-sources` removes them); eORCA025 = NOC zarr store
(read remotely, only the crops; **licence unstated, do not redistribute**; needs
`zarr>=3`, `fsspec`, `aiohttp`); ORCA2 = IPSL-CM5A-LR CMIP5 from ESGF/CEDA (OPeNDAP
for the `*_t0.nc` records, HTTPS for the fixed fields; CMIP5 terms of use).
Existing files are skipped; a failed download prints the URL and the target path
for a manual download (the exit status is then non-zero).
