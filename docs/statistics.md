# KELP in-run statistics

> **Covers:** statistics computed inside a tracking run (the `statistics:` section) — what each item counts and for which particles, the clock, grids, labels, lines and horizons, the statistics store and its generations, checkpoints and chains, merging stores, reading the results, memory and cost, and the limits of this version.
> **Does not cover:** every key with its form and default (see `configuration.md` §7); reading the trajectory file itself (see `io_and_time.md` §5 and the `kelp-analysis` skill); the developer notes of the package (see [dev/statistics.md](dev/statistics.md)).
> **Code:** `src/kelp/statistics/collection.py:StatisticsSet`, `src/kelp/statistics/base.py:Statistic`, `src/kelp/statistics/store.py:StatisticsStore`, `src/kelp/statistics/merge.py:concat_statistics`, `src/kelp/statistics/read.py:open_statistics` (authoritative implementation).
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

A Lagrangian experiment is usually analysed after the run: the tracker writes
every trajectory, and a script counts where the particles were, which sections
they crossed and when they stranded. For millions of particles followed for
years that file becomes the largest cost of the experiment, and it still holds
the positions only at the record steps. The **in-run statistics** count while
the run moves the particles: at every step, for every particle, before anything
is written. The run then writes small arrays of counts (and, where asked, one
row per event) into a **statistics store** beside the trajectory output, and the
trajectories can be thinned or left out.

This document explains what is counted and how to read the result. The keys are
listed in `configuration.md` §7; a complete configuration is
`examples/config_statistics.yaml`.

## §1 Why statistics inside the run

- **Every step, every particle.** A count made in the run sees each step of each
  particle, not only the steps the trajectory file records. A section crossing
  between two records, or a stay shorter than the record interval, is counted.
- **Exact and reproducible.** Every count is an integer, accumulated in a fixed
  order, so the result does not depend on the number of threads, on how the
  particles are split into shards, or on where a long run was cut into legs:
  merged stores equal the store of the one uninterrupted run (§8).
- **Small output.** A presence map by HEALPix cell, depth layer and month is a
  few tens of megabytes whatever the number of particles; the trajectories can be
  thinned to every N-th particle or not written at all (§10).
- **The same rules everywhere.** Status, time and position are taken from the
  same observable states the trajectory file records, so a statistic computed
  in the run equals the one computed from a trajectory written at every step.

## §2 A first run

```yaml
statistics:
  grids:
    hp64: {healpix: 64}
  depth_bins:
    layers: [0.0, 100.0, 500.0, 1000.0, 6000.0]
  windows:
    month: {every: 1M}
  items:
    - name: presence
      type: counts
      by: [cell, depth, window]
      grid: hp64
      depth_bins: layers
      window: month
```

Added to a 3-D run whose trajectories go to `tracks.zarr`, this section makes the
run count, at the end of every step, each alive particle in its HEALPix cell
(nside 64), its depth layer and its calendar month. When the run starts it prints
a summary — the items, the store, the trajectory selection, the estimated peak
memory against the cap (`statistics.max_memory_gb`), one line per item with its
number of bins and bytes, the shared inputs and the volume the store will write —
and refuses before any output exists when something does not fit (§11). At the
end the counts are in `tracks_stats.zarr`:

```python
from kelp.statistics import open_statistics

res = open_statistics("tracks_stats.zarr")
ds = res.items["presence"]                 # an xarray Dataset
count = ds["count"]                        # int64 (cell, depth, window): particle-steps
mean_particles = count / ds["steps_in_window"]   # mean number of particles per cell and month
```

`count` holds particle-steps: one particle counted at the end of one step. Divided
by the number of steps that ended in each window (`steps_in_window`, §9), it is the
mean number of particles per cell, layer and month.

## §3 The clock

### Steps and the instant of an event

The statistics use the run's **record clock**, the clock the trajectory file's
`time` follows (`io_and_time.md` §5.2). Global step `g` (0 for the run's first step,
counted on across legs) runs from `t_g0 + g·dt·direction` to
`t_g0 + (g + 1)·dt·direction`, where `t_g0` is the start of step 0 in seconds on the
run's time axis (the axis of the trajectory file's `time`, whose epoch is the
forcing's first record), `dt` the step and `direction` +1 forward, −1 backward.

Every event is stored as the pair `(g, frac)`: the integer step and a float64
fraction `frac` in [0, 1] of the way through it. Its instant is

```
time(g, frac) = (t_g0 + (g·direction)·dt) + (frac·dt)·direction
```

with the integer part first. With a whole-second `t_g0` and `dt` (every run on a
forcing stamped in whole seconds) the end of a step equals the trajectory time
label of that step bit for bit; for another `dt` the two may differ by roundoff.
A `jobs` merge (§8) needs whole-second values. `t_g0` is computed once, at the
run's first start, kept in every checkpoint and reused by every later leg, so the
times of a chain never drift by roundoff.

The **age** of a particle at `(g, frac)` is `(g − r)·dt + frac·dt` seconds, where
`r` is its release step; it is counted in the run's order of steps, so it grows in
a backward run too. Contributions made at a step end (counts, failures) use the
step end; events (crossings) use their own instant.

The store keeps `t_g0` (and its exact hexadecimal form `t_g0_hex`), `dt`,
`direction` and, when the time axis has a calendar, `time_units` and
`time_calendar`, from which absolute dates follow. A run without a calendar axis
has relative times only.

### Windows

A **window** splits time into intervals:

- `{every: 1D}` — calendar days, keys `YYYYMMDD`;
- `{every: 1M}` — calendar months, keys `YYYYMM`;
- `{every_days: N, origin: ISO date}` — fixed windows of N days, key
  `k = floor((t − origin) / (N·86400))`; without `origin`, the start of the run's
  first step.

Calendar windows need a calendar time axis; a run without one is refused when it
starts. Under `time.on_exhausted: cycle` the record clock runs on through the
repeated forcing, so windows follow the run's own time. The window axis of a store
holds the windows the store **covered**, not every window that could be named:
for counts and failures the windows that hold at least one counted step end, for
crossings the windows that meet the covered time range. A merge takes the union.

### Cohorts

`statistics.cohorts` groups particles by their release: `release_time` (one cohort
per release step, or per bin of `bins_days` days from an `origin`), `release_depth`
(bins of `edges_m`) and `release_label` (the label of the release position). The
cohort of each particle is computed once, when it is released, and never changes.
The store holds the cohort table: one row per cohort with its key columns
(`release_step` or `release_bin`, `release_depth`, `release_label`) and, for
release steps, the derived `release_time`. A release depth outside the `edges_m`
is cohort value −1. A 2-D run tracks no depth, so `release_depth` in `cohorts.by`
is refused there when the run starts (also when the seed file has a depth column).

### Sampling: `every_steps` and `min_follow_up_days`

A counts item counts at every step end by default (`every_steps: 1`), wherever
the run starts. `every_steps: N` counts only the step ends on the grid
`every_steps_origin + k·N·dt`: the item then measures particle-samples, not
particle-steps (the item attribute `measure` says which). Without
`every_steps_origin` the grid starts at time 0 of the run's clock axis, the epoch
of its time units: the forcing's first raw record, or its first resolved record when
`data.time_stamp` / `data.time_window` or a FESOM 1.4 dataset resolved the record
times (12:00, not 00:00, for daily means stamped at the window start); it is not a
calendar epoch. Jobs on different datasets, and runs with `data.time_averaging: mean`
whose `dt` equals the record interval (their first step starts half an interval before
the first record), set the origin. A run whose steps do not lie exactly on that grid
is refused when it starts, with the nearest grid instant in the message.

`min_follow_up_days: D` counts only the step ends that leave at least `D` days to
the planned end of the run (`time.n_steps`), so every counted step has the same
follow-up after it; the item attribute `last_counted_g` is the last step that
qualifies.

## §4 Who is counted: the status contract

Every item looks at two observable states of a step: the state **before** the
step (after delayed releases are activated) and the state **after** the
beaching hook (the state the trajectory file records). A particle released in
this step is ALIVE before it, at its release position.

| Item | Particles that count in a step | Where and when |
|---|---|---|
| `counts` | after the step ALIVE (or ALIVE and BEACHED with `status: alive_and_beached`) | at the post-step position, at the step end |
| `crossings`, `horizon_crossings` | ALIVE before the step, ALIVE or BEACHED after it, and moved | at the crossing point, at the crossing instant |
| `failures` | a status change from before to after the step: ALIVE→BEACHED, ALIVE→OUTSIDE, BEACHED→ALIVE (resuspension) | at the post-step position — for a reverted step the position the particle was kept at — at the step end |

A failure that the beaching hook turns into a stranding and resuspends within the
same call is not observable in either state, so no item counts it. The statistics
never change the particles' state, and a run with statistics moves its particles
exactly as the run without them.

On a rotated mesh (`mesh.rotation`) the positions are turned back into geographic
coordinates once per step before any item sees them; every grid, label, line and
box is geographic. The conversion is done particle by particle on all threads, so
a particle's statistics position does not depend on the shard it runs in or on the
thread count. These positions agree with the positions in the trajectory file to
rounding, not bit for bit: the difference is well below a micrometre further than
100 km from a geographic pole and below a millimetre down to 10 m from it. A
particle that close to a cell edge, a section line or a label boundary can
therefore be counted on the other side than its stored position suggests.

## §5 Where: grids, labels, lines and horizons

Every bin is half-open, `[lo, hi)`. A contribution that falls outside every bin of
one of its keys adds 1 to the item's `outside` counter instead (per label layer for
a label item), so nothing is lost.

### 5.1 Lon-lat grids

`lonlat: {lon: [start, stop, step], lat: [start, stop, step]}` gives the cell
**edges**: one float array `start + k·step`, `k = 0 … n`, computed once;
`stop − start` must be a whole number of steps. A position is placed by comparing
it with that array, after its longitude is shifted by whole multiples of 360 into
`[start, start + 360)`.

- A point exactly on an edge belongs to the cell that **starts** there; a point
  one float below an edge to the cell before.
- `lon` and `lon + 360` are different floats. For a point within a few units of
  the last digit of an edge, the two can fall on different sides of it; each one
  always falls on the same side.
- At the seam a point keeps its side: a longitude just west of `start` whose shift
  rounds onto `start + 360` is outside a regional axis and in the last column of a
  full-turn axis, never in the first column.
- A grid with more than 2³¹ − 1 cells is refused.

`lonlat: {file: path}` reads the 1-D `lon` and `lat` coordinates of a file as the
cell **centres** (regular to 1e-9 relative); the edges lie half a step outside
them. A label or lookup file is bound to a grid the same way: its coordinates
must be the centres of the grid's cells. Worked example: a lookup file whose
longitudes are −85.000, −84.975, …, 1.000 (step 0.025°) has the edges −85.0125 …
1.0125, so the grid is `lon: [-85.0125, 1.0125, 0.025]` — or simply
`lonlat: {file: <the lookup file>}`. Writing `lon: [-85.0, 1.0, 0.025]` instead
would shift every cell by half a step.

The coordinates of a lon-lat item are `cell_lon` and `cell_lat` (the centres) on
the `cell` dim; cell `j·nlon + i` is row `j`, column `i`.

### 5.2 HEALPix grids

`healpix: nside` gives HEALPix pixels in NEST order; a position gets the pixel
healpy gives it, also on a pixel boundary. With `box: [lon0, lon1, lat0, lat1]`
the grid keeps the pixels whose centres lie in the box (a box with no pixel
centre is refused); above nside 8192 a box is required. The item's `pixel`
coordinate holds the NEST id of every cell. A position that is not finite gets
no cell (−1).

### 5.3 Labels

Labels are integer maps on a grid, one value per cell and label layer; −1 means
no label.

- **From a file** (`{grid, file, var}`): the variable is `(layer, lat, lon)` or
  `(lat, lon)` on a lon-lat grid, `(layer, cell)` or `(cell,)` on a HEALPix grid; a
  `cell` or `pixel` coordinate, when present, must hold NEST ids in ascending order
  (a file in RING order is refused). The number of labels is the largest value + 1.
- **From boxes** (`{grid, boxes: {name: box}}`) and **polygons**
  (`{grid, polygons: path}`, a GeoJSON `FeatureCollection` of `Polygon` features
  with distinct `properties.name`): one layer, one label per shape, rasterised by
  cell centre. Where shapes overlap, the **first listed** shape that holds a cell
  centre gives the label, so the order of the boxes is part of the configuration.
  A polygon is taken in its raw longitudes as a planar polygon in (lon, lat), as
  shapely and GeoPandas take it, with holes by the even-odd rule over all its
  rings; a cell centre is inside when that rule holds for the centre at `lon`,
  `lon − 360` or `lon + 360`. So a polygon written as 170 … 190 holds a centre at
  −175, a polygon may span more than 180° (a band from −160 to 160 is one
  polygon), and a box with corners at −180 and 180 holds every longitude of its
  latitude range. An edge that spans more than 180° of longitude, other than
  exactly 360°, is ambiguous (an unsplit polygon across the antimeridian, such as
  170 → −170) and is refused when the labels are built, naming the file, the
  polygon, the ring and the edge: split the polygon at the antimeridian
  (RFC 7946 §3.1.9) or give longitudes beyond 180 (e.g. 170 … 190).

A label item has the dims `layer` and `label` (with `label_name` for boxes and
polygons) and counts each contribution once per layer. A cohort's
`release_label` and a horizon's `area` use one layer: `layer` may be left out
only when the labels have one.

### 5.4 Lines and the side rule

A `crossings` item counts the crossings of **section lines**, polylines in
longitude and latitude, from a GeoJSON file (a `FeatureCollection` of `LineString`
features with `properties.name` and the optional `properties.depth_range` and
`properties.segment_ids`; a third coordinate is dropped) or inline in the config.
The order of the lines is part of the configuration: it gives each line its
index.

**Pieces.** At start every edge of a line is cut into equal pieces of at most
`max_piece_km` (5 km by default; the piece count takes the longitude scale at the
edge's latitude nearest the equator), keeping the original vertices; an edge of zero
length (a repeated vertex) is dropped, and a line with no edge of non-zero length
is refused. A line whose last vertex equals its first is a closed ring. Every
piece takes the segment id of the vertex that starts its edge (`segment_ids`, one
per vertex; without them the edge index 0 … V−2), which is the `line_segment` dim
of the counts; the number of segments is the largest id + 1.

**Sides.** The `+` side of a piece is the left of its direction (the order of the
line's vertices); a point exactly on the line is on the `+` side. The side is the
sign of the cross product of the piece and the point in a local chart of degrees,
in which the step is lifted continuously across the antimeridian from its start.
A step crosses a piece when its two ends are on different sides and the meeting
point lies on the piece; `frac` is where along the step the meeting point lies.

**Who owns a point.** Every point of a line belongs to exactly one piece: a piece
owns its start and not its end (`0 <= s < 1` along the piece), except the last
piece of an open line, which also owns the end vertex. The closing vertex of a
ring belongs to the first piece. So a step through an interior vertex is counted
once.

**Ties.** Because a point on the line is on the `+` side:

- a particle that arrives exactly on the line from the `−` side crosses at `frac = 1`
  of that step;
- a particle that leaves the line to the `−` side crosses at `frac = 0` of the next
  step;
- a particle that touches the line from the `−` side and returns gives two
  crossings, one each way, which cancel in a net count; a touch from the `+` side
  gives none;
- a chain cut exactly at the touch gives the same result as the uncut run.

A crossing exactly at `frac` 0 or 1 takes the step's own end point as its
position. Several crossings of one particle in one step are ordered by `frac`,
then by piece.

**Directions.** `direction` 0 is a crossing from the `−` side to the `+` side,
1 the reverse, **in physical time**: in a backward run the direction of the step
is reversed, so the result describes the water's motion as a forward run would.
"First", "last" and age follow the run's order of steps. Both conventions are
written into the item's attributes (`direction_convention`, `first_last_order`).

**Depth range.** A line with `depth_range: [lo, hi]` (3-D runs) counts only the
crossings whose depth, interpolated linearly along the step, lies in `[lo, hi)`;
a crossing outside the range is not a crossing of that line at all (not in the
counts, the per-particle summary or the rows). A crossing outside the item's
`depth_bins` goes to `outside` but stays in the summary and the rows.

**The whole sphere.** Lines have no latitude limit and may run over the
antimeridian and near a pole. Within about 1° of a pole the degree chart distorts
distances along a line, while the sides stay consistent. A step that changes
longitude by almost 180° (near a pole) is also tested against the neighbouring
longitude images of a piece, shifted by ±360°, so no crossing is lost there. The
event longitude is normalised to [−180, 180). A spatial hash of the pieces
(cells of about twice `max_piece_km`, at least 0.05°) only selects candidate
pieces; it changes no result.

### 5.5 Depth horizons

A `horizon_crossings` item counts the crossings of the depth `depth` (metres,
positive down) in 3-D runs. A depth `z` is on the lower side when `z >= depth`; a
crossing is a step whose two depths are on different sides, at
`frac = (depth − z0) / (z1 − z0)`. `direction` 0 is downward (z increasing through
the horizon), 1 upward, in physical time as for lines. An `area`
(`{labels: name, layer: k}` or `{boxes: {...}}`) restricts the item **whether or not
`label` is in its `by`**: a crossing outside the area adds to `outside`. With
`by: label` the count is split by the area label at the crossing point.

## §6 The four items

All four keep int64 counts with one dim per `by` key, in the listed order, plus
the `outside` counter.

**`counts`** — particle-steps (or particle-samples with `every_steps > 1`): every
counted particle adds 1 at the end of every counted step, binned at its
post-step position and the step end (cell or label, depth, window, cohort, age).
Attributes: `status`, `every_steps`, `sample_phase` (with `every_steps > 1`),
`min_follow_up_days`, `last_counted_g`, `measure` (`"particle-steps"` or
`"particle-samples"`).

**`failures`** — status changes, one count per transition (`measure =
"transitions"`), with the extra dim `transition` (`alive_to_beached`,
`alive_to_outside`, `beached_to_alive`) and, when the run tracks failure reasons
(`mode.track_failure_reason`), the dim `reason` (the `FailureReason` code 0 … 4).
Binned at the post-step position and the step end (§4).

**`crossings`** — one count per crossing of a line (§5.4), binned by `line`,
`line_segment`, `direction`, the interpolated depth, the window and age of the
crossing instant, and the cohort. Coordinates: `line` (the line names),
`line_segment`, `direction` (0, 1). Two optional products keep more than counts:

- `per_particle: true` — a table with one entry per particle and line: `count`
  (int64), `first_g`, `first_frac`, `first_direction`, `first_segment`, `last_g`,
  `last_frac`, `last_direction`, `last_segment`. An entry is **missing exactly when
  its `count` is 0**; no value of `first_g` marks a missing entry (the reader adds
  `valid = count > 0`). The table costs 50 bytes per particle and line.
- `log: true` — one row per crossing: `particle` (global index), `line`, `segment`,
  `piece`, `g`, `frac`, `ordinal` (the rank among the particle's crossings of this
  item in the step), `direction`, `lon`, `lat`, `z`.

**`horizon_crossings`** — one count per crossing of the horizon (§5.5), binned by
the area `label`, `direction`, window, cohort and age.

## §7 The store, checkpoints and restarts

### 7.1 Layout

The store is a Zarr v3 directory of parts that are never written over:

```
<store>.zarr/
  zarr.json                          root attributes, written once
  rows/<item>/p<8-digit number>/     one part of event rows (at most 1,000,000 rows)
  gen_<N>/dense/<item>/              the counts and coordinates of generation N
  gen_<N>/tables/<item>/             the tables at the end of N (_set: the particles
                                     and their cohorts; per-particle crossing summaries)
  gen_<N>/record/zarr.json           the record of generation N
```

The root attributes describe the run: `kelp_statistics_format` (1), `store_uuid`,
the canonical configuration text `statistics_config`, `input_provenance` (the
SHA-256 of every input file), the clock (`t_g0`, `t_g0_hex`, `dt`, `direction`,
`time_units`, `time_calendar`), `job`, `realization`, `particle_offset`,
`n_particles`, `particle_range`, `leg_first_step`, `planned_steps`,
`headroom_scope`, `expected_particles`, `kelp_version`, `compat` (the compatibility
record, §7.3) and `resumed_from` (the store and generation a resumed leg continues).
The configuration text keeps every mapping sorted and every list in its given order:
boxes, lines, items and cohort keys are order-sensitive, and their order is part of
the configuration a merge compares.

Each part of event rows is sorted by particle, line, step and ordinal (a
jobs-merged store: by job first). A run with several realizations
(`time.num_runs`) writes one store per realization.

### 7.2 Generations and what "complete" means

The store grows in **generations**. Generation N is written in this order: the
event rows buffered since N−1 (as new parts), the dense snapshot, the tables,
then the record — written to a temporary file, synced and renamed into place. The
record lists the row parts and the checksums of the snapshot and the tables. A
generation is **complete** when its record exists and holds its own number;
readers and merges use one complete generation and ignore every row part its
record does not list. The previous generation is removed only after the next one
(and, with checkpoints, its restart, §7.3) is in place, record first. "In place"
means written and closed by the process: the protocol survives a killed process,
not the loss of power before the file system flushed its buffers.

A run that ends normally always writes a final generation, also without
checkpoints and also when no step ran (an empty generation). A run that stops
with an exception writes none: its store holds the last checkpoint generation, or
no complete generation at all. A new run replaces a store that exists at its
destination; a fresh run with checkpoints (not a resume) first removes the
standalone restart an earlier run left beside it (§7.3), so no restart names a
generation of the deleted store, even when the new run is killed before its first
checkpoint.

### 7.3 Checkpoints, restarts and resuming

With `numerics.checkpoint_freq > 0` a run with statistics writes its checkpoint as
a **standalone restart file beside the store** (`<store without .zarr>_restart.nc`,
e.g. `tracks_stats_restart.nc`), replaced atomically at every checkpoint (a
temporary file renamed into place). It holds every particle and the statistics'
own state (`restart_stats__<item>__<name>` variables and the `restart_statistics`
attribute). Each checkpoint step (`(g + 1) % checkpoint_freq == 0`) and the last
step are statistics checkpoints, in the order: generation N complete → the
restart naming N → generation N−1 removed. So after a kill the newest restart
always names a complete generation.

The trajectory file's own restart block is unchanged and holds no statistics;
with `trajectories: all` the trajectory file is the file of the run without
statistics. A statistics run is resumed from the standalone restart:
`load_restart(path)["statistics"]` returns its state (`None` for a file without
one, and always for a trajectory file's embedded block), and a driver passes it to
the next leg (`build_statistics_set(..., restart=..., start_step_i=...)`; the leg
driver of the `kelp-experiment` skill does this). A resume without the
`statistics:` section is allowed and writes no store.

**What a resume compares.** Before the resumed leg opens any output:

- the restart must hold statistics;
- the compatibility record must be equal in its five sections: `run` (the
  `mode`, `numerics`, `mesh`, `data` and `time` sections, without the output paths,
  `data.inicloud`, `data.particle_offset` and the output, flush, checkpoint,
  prefetch and shared-field settings), `resolved` (what the run resolved: the
  integrator, the interpolation, the time averaging, the rotation, the kelp version
  and so on), `data_stat` (name, size and modification time of the mesh and of every
  input file), `statistics` (the section without `output_path`, `max_memory_gb`,
  `trajectories` and `job`) and `provenance` (the SHA-256 of every statistics
  input);
- `job`, `realization`, the particle range and the planned steps must be equal —
  the planned length of the run (`time.n_steps`) may not change;
- so the input files must be the same, unchanged files, and the kelp version the
  same (it is part of `resolved`);
- the leg must start at the step after the restart's step;
- the clock must agree: `dt`, direction, time units and calendar, and the start of
  step 0 within 1e-6 s (the restart's `t_g0` is then reused).

Each leg writes its own store (with `resumed_from` naming the store and generation
it continues); the legs are merged with `--kind legs` (§8).

### 7.4 Chains

A run longer than one job is a chain of legs (`io_and_time.md` §6). With
statistics every leg writes its statistics store and its standalone restart, and
the next leg resumes from that restart. The leg driver of the `kelp-experiment`
skill names each leg's store by its first global step (`stats_<step>.zarr` beside
the segments), so a leg run again after a kill replaces its own store, and the
numbered restarts carry the statistics state from leg to leg. At the end the legs
are merged into one store, `python utils/concat_statistics.py --kind legs`, which
equals the store of the uncut run bit for bit.

## §8 Merging stores

`utils/concat_statistics.py` (Python: `kelp.statistics.merge.concat_statistics`)
merges stores into one store of the same format, with one generation:

```bash
python utils/concat_statistics.py --kind legs   leg_merged.zarr segments/stats_*.zarr
python utils/concat_statistics.py --kind shards run_merged.zarr s0_stats.zarr s1_stats.zarr
python utils/concat_statistics.py --kind jobs   all_jobs.zarr jobA.zarr jobB.zarr
```

The kinds compose in the order **`legs` → `shards` → `jobs`**: the legs of each
shard first, then the shards of each job, then the jobs. A jobs-merged store cannot
be an input of any further merge. Every check runs before anything is written, and
a refusal starts with `statistics merge (--kind K):` and names the input and the
field.

| Kind | Inputs | Compared between the inputs | Validated on their own |
|---|---|---|---|
| `shards` | the particle shards of one run | all five sections of the compatibility record, `job`, `realization`, the clock, the covered steps (equal) | particle ranges disjoint, together the expected range: the stores' own `expected_particles`, `--expected-particles N` (counted from the smallest particle offset of the inputs) or `--manifest shards_meta.npz`, every source given agreeing; a missing shard is refused |
| `legs` | the consecutive legs of one particle set | the five sections, `job`, `realization`, the particle range, the clock | every leg but the last read through its complete generation that ends at the step before the next leg starts; each later leg resumed from exactly that store and generation; gaps, overlaps, an input given twice and two legs that start at the same step are refused |
| `jobs` | independent runs of one experiment | the five sections without the time window (`start_time_idx`, `start_date`, `n_steps`, `end_time_idx`, `duration_days`, `n_pulses`, `pulse_interval`), `realization`, `dt`, direction, time units and calendar | distinct `statistics.job` keys; a calendar axis in every job; whole-second `t_g0` and `dt`; every job a whole, non-negative number of steps after the first job in run order; equal sampling phases (`every_steps`), equal fixed-window origins, equal follow-up cutoffs; release-time cohort bins without `origin` only when every job has the same `t_g0` |

What the claims mean:

- **shards**: the shards must cover the same steps, so a killed shard and its
  resumed leg are merged with `--kind legs` first. The merged store equals the
  unsharded run's bit for bit where the shards' trajectories equal the unsharded
  run's — which sharded runs do, stochastic ones included, except on rotated
  meshes, where the seed rotation rounds differently for different batch sizes.
- **legs**: the merged store equals the uncut run's bit for bit.
- **jobs**: the jobs are placed on the step grid of the first job in run order;
  every step of a job becomes `g + rebase` on that grid, and rows and tables gain a
  `job` column. The equal time units mean the same epoch: jobs whose datasets start
  at different first records are refused, as no conversion between epochs is made.
  Jobs with `min_follow_up_days` need planned ends that coincide on the common grid.
  The merged store equals the store of one combined run bit for bit only when the
  flow is deterministic (no random draws).

As the compatibility record includes the kelp version and the fingerprints of the
input files, every kind needs inputs written by one kelp version from the same
files. Dense counts are added on the union of their coordinates (cohorts by their
cohort-table row, windows by key); rows are merged in canonical order. The
merged particles and the covered step span must fit the smallest `headroom`
scope of the inputs, per axis (§11). The merge writes directly at the output path:
an interrupted merge leaves a store with no complete generation, which readers
refuse; `--force` replaces an existing output. A merged store keeps a list of
coverages per item (one per leg, or per job with its `rebase`) and the root
attributes `merged_kind`, `merged_from`, `particle_ranges`, `n_particles_total`,
`legs`, `covered_span` and `jobs`.

## §9 Reading the results

`open_statistics(path, *, generation=None, verify=True)` (import
`from kelp.statistics import open_statistics`) opens a store through one complete
generation — the latest by default — and checks the checksums of the snapshot and
the tables. It refuses a store without a complete generation and a store of a
format other than 1. The result has:

- `items[name]` — an xarray Dataset per item: `count` and `outside`, the item's
  coordinates (§5, §6), the item attributes, and the derived variables below;
- `rows(item, chunk_rows=1_000_000)` — the event rows in canonical order, in
  blocks (one particle's rows are never split), each with a `time` column;
- `table(item)` — the end-of-store tables (`"_set"`: the particles and their
  cohorts; a crossings item's per-particle summary with `valid = count > 0`), each
  with `last_covered_step` per particle;
- `calendar_day(item)` — the calendar day of every `(cohort, age)` bin, where it is
  exact (below);
- `attrs` — the root attributes plus `kelp_statistics_generation`,
  `covered_steps` and `coverage`.

The item attributes keep the store's JSON values (dictionaries, `None`): serialise
them before writing an item Dataset to NetCDF.

**Denominators.** `steps_in_window` (dim `window`) is the number of covered step
ends per window that the item counts (sampled, before the follow-up cutoff): the
denominator of a particle-step count per window. In a merged store it is the union
of the covered steps on the common grid; a step covered twice counts once.
`steps_in_window_cohort` (dims `window`, `cohort`; with `release_step` cohorts)
counts the same from each cohort's release on, so a cohort released late is not
diluted by the windows before it existed.

**Age and calendar.** With `release_step` cohorts the coordinates
`age_interval_start` and `age_interval_end` (dims `cohort`, `age`) give the instants
at which each age bin of each cohort starts and ends, `release_time + k·w` and
`release_time + (k + 1)·w` for bin width `w`; in a backward run they run backward in
time (`release_time − k·w`). On a calendar axis these instants, `window_start`,
`window_end` and `release_time` carry the clock's CF `units` and `calendar`. A
calendar day from cohort and age is exact only for releases at a calendar midnight
with daily age bins in a forward run on a calendar axis; `calendar_day` then gives
it (int64 `YYYYMMDD`). Otherwise a daily age bin spans two dates (in a backward run
a bin ends at a midnight that belongs to the later date), `calendar_day` is refused,
and calendar-day totals need a `window` axis in the item's `by`.

**Censoring.** Nothing in a store knows whether the run ended at its last step, so
per-particle state that is still open — a crossing summary — is written as a table
of the state at the store's last covered step: read it as censored there. In a
`jobs` store every table row is censored at the last covered step of its own job,
and particles are keyed by `(job, particle)`. The `time` of a row in a jobs store is
that of its own job's clock, bit for bit the time of the same row in the job's own
store.

## §10 Trajectories next to the statistics

`statistics.trajectories` decides what the trajectory file still holds:

- `all` (default) — every particle; the file is the file of the run without
  statistics.
- `{every_nth: N}` — the particles whose **global** index is a multiple of N, under
  their global ids, with the attributes `statistics_trajectories = "every_nth:N"`
  and `n_particles_run`. The thinned file has no embedded restart block (the
  standalone restart holds every particle), and `utils/concat_trajectories.py`
  merges thinned shards. A shard that selects no particle cannot be written as
  `.nc`: use a `.zarr` output (a store of zero trajectories), a smaller N, or
  `none`. The record sampling of scalar fields and the un-rotation still run on
  every particle.
- `none` — no trajectory file at all and no record sampling; the output path
  still names the default statistics store. `run_single_realization` then returns
  an empty record and refuses a writer.

## §11 Memory, cost and `kelp info`

**Memory.** At start the run estimates the memory of its statistics, part by
part: the decoded inputs (grids, labels, lines; shared by every realization), every
dense array (its bins × 8 bytes), the per-step scratch, the pre-step state the loop
already holds, the event buffers (up to 1,000,000 rows per item that logs rows,
about 62 MiB for a crossings item with `log: true`), the per-particle state (the
crossing summaries, the release steps and cohorts) and one checkpoint copy of the
state and the snapshot. The crossing events of one step are not in the estimate:
while they are found and binned they need about 90 bytes each (measured; up to
about 140 with window and age keys, `per_particle` or `log`), which is small
unless very many particles cross many lines in one step (100,000 events: about
9 to 14 MB). The inputs are estimated from the files' metadata before
anything is decoded, then everything in the preflight. The printed peak is the
shared inputs, once, plus the largest working set of one realization, plus the
light plans of all realizations. A run above `statistics.max_memory_gb` is refused
before any output exists; the message lists the parts. The summary also prints the
write volume: the dense snapshot times the number of generations
(`ceil(n_steps / checkpoint_freq)`, or 1 without checkpoints).

**Headroom.** Every count is an int64. At start, and in every merge, the
statistics check per axis that the run fits its scope (`statistics.headroom:
{particles, steps}`; by default the expected full particle range — the whole
release for a shard with `shards_meta.npz` beside its seed file — times the
planned steps) and that no count can reach 2⁶³ over that scope. A run that will be
merged into a larger store declares the merged scope in every run.

**Cost.** Measured on one 128-core node with 1.55 M particles
(`benchmarks/single_node/statistics_cost.md`): in the geographic frame the
statistics phase costs about 3–6 ns per particle-step for `failures`, 6–7 ns for
`horizon_crossings`, 11–22 ns for a section line of 4,000 pieces and 27–32 ns for
a `counts` map; five such items together added 9–10 % to the step at 16 and 128
threads. In a rotated frame (`mesh.rotation`) every statistics step first
converts the positions to geographic coordinates, which adds about 5 ns per
particle-step at 128 threads and 12 ns at 16 threads; there the five items
together cost 76–98 ns per particle-step and added 11–19 % to the step. Most of
the statistics phase (the binning and the accumulation)
runs on one thread; the HEALPix pixel lookup, the crossing search and the
conversion of rotated-frame positions are parallel loops. Its share of the step
therefore grows with the thread count. The verbose step line gains a
` stat=…ms` field with the time of the statistics in that step.

**`kelp info`.** With a `statistics:` section `kelp info config.yaml` prints the
items with their number of bins and bytes and the inputs estimated from metadata.
It reads no label array, so sizes that depend on label values or on the release
are given as known only at run start ("bins: known at run start", "needs the
release cohorts", "needs time.n_steps and numerics.dt"), others as upper bounds
("at most"); the peak memory is printed by the run. An error in the section, and
what the config and the dataset's time axis already decide (a 2-D key of §7.5 of the
configuration reference, a periodic window with crossings, a calendar window without
calendar epoch), is printed as `error: statistics: …` with exit status 1.

## §12 Limits of this version

- A failure that the beaching hook remaps and resuspends within one call is not
  counted (§4).
- Calendar windows need a calendar time axis.
- A single particle with more than a million logged events in one store is held in
  memory as one block when the rows are read or merged.
- A step through an interior vertex of a line whose meeting point rounds to
  neither piece exactly may, in rare cases, count 0 or 2 crossings instead of 1.
- The item types and keys of a later version (`field_events`, `regions`, `sums`,
  `age_moments`; the keys `fields`, `variables`, `groups`; the `by` key `group`) are
  refused with "not available in this version".
- Not in this version: a connectivity helper built on the per-particle summaries,
  and sampling of fields at event end points.
