# KELP in-run statistics

> **Covers:** statistics computed inside a tracking run (the `statistics:` section) — what each item counts and for which particles, endpoint sampling, fixed-point quantities and sums, static gridded fields and velocity references, level-set crossings with holds, properties on event rows, particle weights, the clock, grids, labels, lines and horizons, the statistics store (formats 1 and 2) and its generations, checkpoints and chains, bounded-memory merges, reading and post-run analysis helpers, memory and cost, and the limits.
> **Does not cover:** every key with its form and default (see `configuration.md` §7); reading the trajectory file itself (see `io_and_time.md` §5 and the `kelp-analysis` skill); the developer notes of the package (see [dev/statistics.md](dev/statistics.md)).
> **Code:** `src/kelp/statistics/collection.py:StatisticsSet`, `src/kelp/statistics/base.py:Statistic`, `src/kelp/statistics/store.py:StatisticsStore`, `src/kelp/statistics/merge.py:concat_statistics`, `src/kelp/statistics/read.py:open_statistics`, `src/kelp/statistics/sampler.py:EndpointSampler`, `src/kelp/statistics/sums.py:Sums`, `src/kelp/statistics/field_events.py:FieldEvents`, `src/kelp/statistics/analysis.py:compare_statistics` (authoritative implementation).
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

A Lagrangian experiment is usually analysed after the run: the tracker writes
every trajectory, and a script counts where the particles were, which sections
they crossed, what properties they carried and when they stranded. For millions
of particles followed for years that file becomes the largest cost of the
experiment, and it still holds the positions only at the record steps. The
**in-run statistics** accumulate while the run moves the particles: at every
step, for every particle, before anything is written. The run then writes small
arrays of exact integer counts and fixed-point sums (and, where asked, one row
per event with interpolated flow or tracer properties) into a **statistics
store** beside the trajectory output, and the trajectories can be thinned or
left out.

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
a backward run too. Contributions made at a step end (counts, failures,
snapshots) use the step end; events (crossings) use their own instant.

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
for counts, failures and snapshots the windows that hold at least one counted step
end, for crossings the windows that meet the covered time range. A merge takes the union.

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
| `sums` | after the step ALIVE, on sampled steps (`every_steps`, `min_follow_up_days`) | at the post-step position, with step-end samples |
| `crossings`, `horizon_crossings` | ALIVE before the step, ALIVE or BEACHED after it, and moved | at the crossing point, at the crossing instant `(g, frac)` |
| `field_events` | crossings: ALIVE before the step, ALIVE or BEACHED after it, and moved; status events also catch releases, gaps, beaching, exits and resuspensions (§6.5) | at the crossing point and instant `(g, frac)`; hold events are binned at the pass |
| `failures` | a status change from before to after the step: ALIVE→BEACHED, ALIVE→OUTSIDE, BEACHED→ALIVE (resuspension) | at the post-step position — for a reverted step the position the particle was kept at — at the step end |
| `snapshots` | every particle whose age reaches one of the item's ages at the end of this step, whatever its status: ALIVE (or ALIVE and BEACHED with `status: alive_and_beached`) in `count`, the others in `ended` (§6.1) | at the post-step position, at the step end |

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
is refused. A line whose last vertex is its first — in any longitude branch, so
`152.3 … 512.3` closes as `152.3 … 152.3` does — is a closed ring, and it closes
exactly on its first vertex. Every piece takes the segment id of the vertex that
starts its edge (`segment_ids`, one per vertex; without them the edge index 0 …
V−2), which is the `line_segment` dim of the counts; the number of segments is the
largest id + 1.

**Sides.** The `+` side of a piece is the left of its direction (the order of the
line's vertices). A step crosses a piece when its two ends lie on different sides
of the piece's line **and** the piece's two vertices lie on different sides of the
step's line. Both tests are decided with exact arithmetic on the stored coordinates
— the float64 longitudes and latitudes of the particle and of the line's vertices,
each longitude together with its whole turns around the globe — so no decision
depends on rounding. `frac` is where along the step the meeting point lies, in a
local chart of degrees in which the step is lifted continuously across the
antimeridian.

**Exact hits.** A position exactly on a line has no side of its own, and a vertex
exactly on a step's line has none either. Both are decided as if every particle
position stood an infinitesimal distance to the east and, where that decides
nothing (a line or a step that runs exactly east–west), to the north. East and
north are geographic, also on a rotated mesh and across the antimeridian, and the
same for both ends of every step. What follows:

- a particle that reaches a line exactly from the west crosses at `frac = 1` of
  that step, and one that leaves it to the west crosses at `frac = 0` of the next
  step (south in place of west on a line that runs exactly east–west); reaching
  the line from the east or leaving it to the east is no crossing;
- a touch from the west and back gives two crossings, one each way, which cancel
  in a net count; a touch from the east gives none;
- motion along a line is no crossing;
- a step through a vertex shared by two pieces is counted once, on the piece (and
  segment) that the displaced step meets;
- a step through the tip of a corner that does not change sides counts two
  crossings in opposite directions, or none;
- a step through the end vertex of an open line counts when the displaced step
  still meets the line;
- on a closed line — a ring around a pole and a ring across the antimeridian
  included — the net count of every step is the change of inside/outside between
  its two ends, and a step taken backwards gives the same crossings with the
  directions exchanged;
- a chain cut exactly at a touch gives the result of the uncut run, because the
  rule reads only the two positions of a step.

A longitude is the number that is stored: `350.0` lies on a line at `−10.0`
(it is `−10.0 + 360` exactly), while the float64 of `350.1` is not the float64 of
`−9.9` plus 360 (the two differ by 2.3e-14°), so a particle at `350.1` is beside a
line at `−9.9`.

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
longitude by almost 180° (near a pole) is tested in every longitude image, shifted
by whole turns of 360°, that can meet a piece, so no crossing is lost there. The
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
`by: label` the count is split by the area label at the crossing point. With
`log: true` the item writes one row per crossing (`particle`, `g`, `frac`,
`ordinal` = 0, `direction`, `lon`, `lat`, `z`), and `log_properties` adds
interpolated forcing properties at the crossing instant (§6.3).

### 5.6 Static fields and velocity references

Two static gridded inputs can be attached to a grid of `statistics.grids`:

- **Static fields** (`statistics.fields: {<name>: {grid, file, var}}`): a static
  scalar field on a grid, with an optional leading `field` dimension for multiple
  entries — `(field, lat, lon)` or `(lat, lon)` on a lon-lat grid, `(field, cell)`
  or `(cell,)` on a HEALPix grid (`cell` of the full length `12·nside²` in NEST
  order, also when the grid carries a `box`: the box cells are extracted from it).
  On a lon-lat grid the file's `lon` and `lat` coordinates must match the bound
  grid's cell centres to 1e-9 relative (the rule of label files; a file on another
  longitude branch or with descending latitude is refused and never reordered).
  CF scale, offset and fill attributes are applied on load and the read-only array
  keeps its decoded float32 or float64 type. Evaluation is a function of
  geographic position alone:
  - on a **lon-lat** grid, **bilinear** interpolation between the four surrounding
    cell centres (requiring at least 2 × 2 centres; periodic in longitude when the
    grid spans 360°; NaN outside the hull of the centres, NaN if any of the four
    corners is NaN even when its weight is zero, and NaN at a non-finite
    position);
  - on a **HEALPix** grid, **nearest pixel** (NaN outside a `box`). Because a
    nearest-pixel field jumps discontinuously at every pixel edge across a sharp
    front, `field_events` refuses any field on a HEALPix grid and instructs you to
    regrid it onto a lon-lat grid first.
- **Velocity references** (`statistics.references: {<name>: {grid, depth_bins,
  file, u, v}}`): a static mean velocity field (eastward `u` and northward `v` in
  m s⁻¹) used to form eddy velocities `u_eddy` and `v_eddy` in `sums` (§6.4).
  Dims are `(layer, lat, lon)` or `(layer, cell)` in 3-D (full NEST length on
  HEALPix, cells outside a `box` are not kept) and `(lat, lon)` or `(cell,)` in
  2-D; `depth_bins` is required in 3-D (with `layer` length equal to the number
  of bins) and refused in 2-D. At each particle position the reference is sampled
  at the nearest grid cell and the depth bin of the particle's `z`; outside the
  grid, outside the depth bins or at a fill value the reference is invalid and so
  is the eddy velocity. Each component is decoded once at startup to int32
  `rint(v_ref / quantum)` using its own velocity component's quantum (`u` for `u`,
  `v` for `v`): NaN and fill values are recorded before the cast as the reserved
  sentinel `−2³¹`, any finite value outside its component's bound is refused at
  start naming the variable, layer and cell, and any component whose `I_max` is
  `≥ 2³¹ − 1` is refused.

Both file types enter `input_provenance` (SHA-256), so a resume or merge with a
modified file is refused.

## §6 The items

The dense items keep int64 counts (or fixed-point integer sums for `sums`) with
one dim per `by` key, in the listed order, plus outside counters. With
`weighted: true` each count array gets a weighted twin (§6.2), and `sums` also
gets weighted fixed-point sums (§6.4).

**Dims and coordinates.** The dims are named after the `by` keys. `cell` carries
`cell_lon` and `cell_lat` (the centres, lon-lat grid) or `pixel` (the NEST id,
HEALPix grid); `label` carries `label` and, for boxes and polygons, `label_name`;
`depth` carries the bin edges `depth_lo` and `depth_hi` (metres, positive down);
`window` carries the window keys of §3 (`YYYYMMDD`, `YYYYMM` or the fixed-window
index `k`) with their bounds `window_start` and `window_end` (seconds on the clock
axis); `age` carries the bin edges `age_lo_days` and `age_hi_days`; `cohort`
carries the columns of the cohort table. In `counts`, `failures` and `snapshots`
a `label` key gives the two dims `layer` and `label` (no coordinate on `layer`),
and `outside` gains the dim `layer` (a `snapshots` item's other dims: §6.1); in
`crossings` and `horizon_crossings` every `by` key is one dim of its own name (a
horizon's area uses one layer, so there is no `layer` dim) and `outside` is a
scalar. An item with a `window` key carries the
attribute `window_definition` (the definition's name and kind and, for fixed
windows, the origin in seconds and the width in days): the reader rebuilds the
windows from it for `steps_in_window` (§9), and a `jobs` merge compares the
origins.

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
  (int64, the number of crossings in both directions), `net` (int64: +1 for each
  crossing in direction 0, −1 for each crossing in direction 1), `first_g`,
  `first_frac`, `first_direction`, `first_segment`, `last_g`, `last_frac`,
  `last_direction`, `last_segment`. With `count` the net count gives both
  directional counts, `(count + net) / 2` in direction 0 and `(count − net) / 2` in
  direction 1, and the parity `count mod 2`. On a line that cannot be passed
  around (from coast to coast, or closed) the crossings alternate in direction, so
  an odd count means that the particle ended on the other side; on a line with
  free ends a particle can pass around an end, and neither the directional counts
  nor the parity follow from the first and last crossing alone. An entry is
  **missing exactly when its `count` is 0**; no value of `first_g` marks a missing
  entry (the reader adds `valid = count > 0`). The table costs 58 bytes per
  particle and line.
- `log: true` — one row per crossing: `particle` (global index), `line`, `segment`,
  `piece`, `g`, `frac`, `ordinal` (the rank among the particle's crossings of this
  item in the step), `direction`, `lon`, `lat`, `z`. With `log_properties` (§6.3)
  the rows gain float64 `prop_<name>` columns interpolated to `(g, frac)`.

**`horizon_crossings`** — one count per crossing of the horizon (§5.5), binned by
the area `label`, `direction`, window, cohort and age. With `log: true` it writes
one row per crossing (`particle`, `g`, `frac`, `ordinal` = 0, `direction`, `lon`,
`lat`, `z`, plus any `prop_<name>` columns from `log_properties`).

**`snapshots`** — where the particles are at given ages: each particle is counted
once for each age in `ages_days`, at the step its age reaches that age (§6.1).
`measure = "particles at age"`.

**`sums`** — fixed-point integer sums and products of sampled quantities (`u`,
`v`, `w`, `z`, `age`, `u_eddy`, `v_eddy`, and scalars of `statistics.variables`)
at sampled step ends, giving exact means, second moments, covariances and eddy
kinetic energy (§6.4). `measure = "particle-step sums"`.

**`field_events`** — crossings of level sets of a static lon-lat field with
excursion offsets and minimum-duration holds decided inside the run, plus an
optional exploratory crossing stream (§6.5). `measure = "hold events at the pass"`
(or `"level-set crossings stream"` for a stream-only item).

### 6.1 Particles at given ages: the `snapshots` item

Endpoint maps, maps at a fixed time after the release and connectivity at a
fixed age are exact only when each particle is counted once, at the step at which
its age reaches the chosen age. A `snapshots` item does this for a list of ages
`ages_days` (1 to 256 ages, strictly increasing). Each age must be a whole number
of steps, `n_k = ages_days[k] · 86400 / dt` (to 1e-9 relative, the rule of the age
bins), and the steps strictly increasing, `1 ≤ n_0 < n_1 < …`; otherwise the run
is refused at start, with the nearest whole-step ages in the message, or with the
two ages that fall on the same step. The item attribute `snapshot_steps` holds the
resolved `n_k`.

**The event.** With `r = max(release step, 0)`, a particle is counted for age `k`
at the end of the global step `g` with `g − r + 1 = n_k`: its age at that step end,
`(g − r + 1)·dt`, is the age `ages_days[k]`. Each particle meets each age at most
once in a run, so the item keeps no per-particle state, writes nothing into the
restart, and legs, shards and jobs add exactly. Backward runs count the ages in the
run's direction, like the age bins (§3).

**Where a particle is counted**, by its status after the beaching hook at that
step end:

- with `cohort` in `by`, a particle without a cohort (cohort −1: its release point
  outside the `release_label` labels or the `release_depth` edges) adds 1 to
  `no_cohort`, whatever its status;
- otherwise an ALIVE particle (and a BEACHED one with `status: alive_and_beached`)
  adds 1 to `count` at its post-step position, by the `by` keys; when one of those
  keys has no bin (outside the grid, no label, beyond the depth bins) it adds 1 to
  `outside` instead;
- otherwise it adds 1 to `ended`, by the `end_state` dim: `beached` (a BEACHED
  particle; always 0 under `alive_and_beached`) or `outside` (OUTSIDE status,
  including particles frozen at release because their release point was outside
  the mesh).

The state counted is the one at the age: a particle beached at the age and
resuspended later stays in `beached` for that age.

**Arrays.** `count` has the `by` dims (a label item `layer, label`, as for
`counts`) and `snapshot_age` last; `outside` has the dims `(snapshot_age[, cohort][,
layer])`; `ended` `(snapshot_age[, cohort], end_state)`; `no_cohort` `(snapshot_age,)`,
present only when `cohort` is a `by` key. The coordinates are `ages_days` on
`snapshot_age` and `end_state` = `["beached", "outside"]`, always in this order. The
`by` keys are `cell`, `label`, `depth`, `window` and `cohort`; `depth` needs a 3-D
run, and a `window` is the window of the step end. The keys `age`, `age_bins`,
`every_steps` and `min_follow_up_days` are refused on this item: its ages are its
own dim.

**Row sum and censoring.** For every age `k` and cohort `c` (and per layer for a
label item), `count` summed over its other dims plus `outside` plus `ended` summed
over `end_state` is the number of particles of cohort `c` that reached age `k`
within the run; summed over the cohorts plus `no_cohort` it is every particle that
reached age `k`. Particles released too late to reach the age before the run ends
are not in any of them (they are right-censored: their fate at that age is
unknown). A fraction at age `k` therefore divides by this row sum, never by the
number released:

```python
ds = res.items["where_after"]                      # a snapshots item by [cell, cohort]
reached = ds["count"].sum("cell") + ds["outside"] + ds["ended"].sum("end_state")
fraction = ds["count"] / reached                   # (cell, cohort, snapshot_age)
```

**Connectivity at an age.** A `snapshots` item with `by: [cohort, label]`, the
cohorts keyed by `release_label` (the sources) and `labels` naming the
destinations, is the connectivity matrix at each age (Mitarai et al. 2009; Froyland
et al. 2014):

```yaml
statistics:
  grids:
    g: {healpix: 128, box: [-40.0, 0.0, 50.0, 70.0]}
  labels:
    sources:
      grid: g
      boxes:
        shelf: [-20.0, 0.0, 50.0, 60.0]
        basin: [-40.0, -20.0, 50.0, 60.0]
    destinations:
      grid: g
      boxes:
        north: [-40.0, 0.0, 60.0, 70.0]
        south: [-40.0, 0.0, 50.0, 60.0]
  cohorts:
    by: [release_label]
    release_label: {labels: sources}
  items:
    - name: connectivity
      type: snapshots
      by: [cohort, label]
      labels: destinations
      ages_days: [30.0, 90.0, 180.0]
```

`count` then has the dims `(cohort, layer, label, snapshot_age)`. The row of source
`c` at age `k` is `count[c, :, :, k]` divided by its row sum; `outside` (no
destination label) and `ended` (beached, left the domain) are the absorbing
columns of the matrix, and `no_cohort` holds the particles released outside every
source:

```python
ds = res.items["connectivity"]
reached = ds["count"].sum("label") + ds["outside"] + ds["ended"].sum("end_state")
matrix = ds["count"] / reached                     # source c -> destination j at age k
```

### 6.2 Particle weights

Section transports, mass budgets and transport-weighted maps need a weight per
particle (Döös 1995; Blanke & Raynaud 1997). With `statistics.weights: {quantum:
q, units: text}` and `weighted: true` on an item, the run sums the particles'
weights exactly, in fixed point.

- **Where the weight comes from.** The weight `w_p` of a particle is the fifth
  column of its seed row: `lon lat depth release_sec weight`. The depth and the
  release offset must then be written (0 allowed). A pulsed release gives every
  pulse's copy of a seed the weight of its row. Without `statistics.weights` a
  fifth column is ignored, as before.
- **Fixed point.** At start the run forms the integer weight `q_p = rint(w_p /
  quantum)` (int64, halves rounded to even) of every particle, once per leg. The
  items add `q_p` where a count adds 1, so weighted sums are exact integers like the
  counts, independent of the thread count, and add exactly across legs, shards and
  jobs. Zero and negative weights are allowed; the sums are signed.
- **Refused at start**, before any output: a seed row without a fifth column (the
  first such line is named), a weight that is not a finite number, a weight with
  `|w_p / quantum| ≥ 2⁵³` (a larger quantum is the way out), and non-zero weights
  that round to 0 (their number and the smallest of them are named; a quantum at
  most that weight keeps them). The headroom check (§11) uses `max(1, max|q_p|)` as
  the largest term of a weighted array. `weighted: true` without
  `statistics.weights`, and `statistics.weights` without a weighted item, are
  refused at load.
- **The twins.** Every count array of a weighted item gets an int64 twin with the
  same dims: `weight` beside `count`, `outside_weight` beside `outside`, and for a
  `snapshots` item `ended_weight` and `no_cohort_weight`. A label item adds `q_p`
  once per layer, like its count; a crossing item once per crossing. The item
  attributes `weight_quantum` and, when `units` is set, `weight_units` record the
  quantum and the unit. `weight / count` is the mean weight of the counted
  particles in a bin.
- **Reading.** `open_statistics` returns the twins decoded, float64 `raw ·
  weight_quantum`, under the same names, with the attribute `units` when
  `statistics.weights.units` is set. The exact int64 sums stay readable with
  `kelp.statistics.store.read_generation(path)["dense"][item]["weight"][0]` (and the
  other twin names; `read_generation` gives each array as a pair `(array, dims)`).
- **The printed line.** The "Statistics:" summary of the run and `kelp info` print
  `weights: quantum <q> <units>, max |q_p| = <n>, largest relative rounding error
  <e>`, where the error is the largest `|q_p·quantum − w_p| / |w_p|` over the
  non-zero weights (0 when every weight is zero).
- **No weight elsewhere.** The trajectory output, the per-particle crossing table
  and the event rows carry no weight; join them to the seed file by the particle id
  (the global index).
- **Shards, legs and the leg driver.** Each shard reads the fifth column of its own
  seed file (`utils/split_seeds.py` and `utils/sort_seeds.py` copy whole rows, so
  the column stays). The weights are never written into a checkpoint: every leg
  reads the column again, and the compatibility record holds the quantum, the
  units, the particle count, the exact sum `Σ q_p` and the SHA-256 of the `q_p`
  bytes, so a resume with another weight column (other values, or the same values
  in another order) is refused (§7.3). The leg driver of the `kelp-experiment`
  skill reads the column on every leg and passes it to `build_statistics_set(...,
  particle_weights=...)`. A run with several realizations forms the integer weights
  once and shares one read-only array between them.

### 6.3 Endpoint samples, quantities and row properties

Items that accumulate velocity or tracer values (`sums`) or log flow and tracer
properties on event rows (`log_properties`) share one definition of the
**endpoint sample** and one fixed-point **quantities** system.

**The read set (`statistics.variables`).** Any forcing scalar that the statistics
sample — temperature, salinity, or another node-based model variable — is listed
under `statistics.variables` (names must match `[A-Za-z][A-Za-z0-9_]*` without
`__`). Those variables are appended to the run's internal read set (alongside
`mode.sample_vars` and any beaching dry mask), opened through the reader (including
separate HEALPix scalar stores via `data.ncinput_scalars`, FESOM2 multi-year
directories, FESOM 1.4 and NEMO), probed before any writer exists, and read with
every snapshot, without being written to the trajectory file unless also listed in
`mode.sample_vars`. Velocities (`u`, `v`, `w`) need no entry in `variables:`: the
run reads them already. Direct callers of `run_single_realization` (such as a leg
driver) pass `StatisticsSet.read_vars()` in `sample_vars` on every leg.

**The endpoint sample.** Whenever an item requests a forcing quantity at the step
start (`start`) or step end (`end`), the step loop hands `StatisticsSet.update` a
read-only record (`StepFields`) containing the two forcing brackets of the step
(start and end) and the mesh and numerics settings. When no item needs samples the
loop passes nothing and builds nothing. For a masked set of particles the endpoint
sampler evaluates each requested quantity as a pure function of position and
instant alone (returning `NaN` outside the mask):

- **Position and instant.** `start` uses the pre-step position (after delayed
  releases are activated, so a particle released in the step is sampled at its
  release point and release instant) and the step-start forcing bracket; `end`
  uses the post-hook position and the step-end forcing bracket (in temporal mode
  the bracket at the advanced `sim_time`, falling back to the step's field at the
  final boundary of a `stop` run; in discrete mode the next record
  `file_idx + direction`, wrapped under `cycle`, else the step's record). On a
  rotated mesh the interpolation uses the state's mesh-frame coordinates and
  returns geographic east and north velocities via a per-particle rotation kernel
  (independent of batch size, shards and thread count).
- **Anchors.** The sampler always searches `find_nearest_nodes` (and
  `find_containing_elements` where the interpolator requires an element) at the
  sampled point. It never trusts the state's carried `nearest_node` or `elem`,
  which are −1 before a particle's first step and stale at a BEACHED end point.
- **Velocity (`u`, `v`, `w`) and scalars.** `u` and `v` are evaluated with the
  run's `numerics.uv_interp` (including `edge_leastsq_bc`, `mode.uv_vertical` and
  the particle's layer or depth) with `time_dir = +1` (flow velocity in both
  forward and backward runs). `w` uses `numerics.w_interp` in m s⁻¹ **positive
  down** (matching the trajectory output) and is refused at start on sigma meshes
  (where vertical velocity is a dia-sigma flux) and in 2-D runs. On the NEMO
  C-grid path (`mesh.nemo_grid: cgrid`), 2-D runs evaluate surface face fluxes,
  3-D runs evaluate the fractional level coordinate, the 3-D face fluxes and
  `w = (ds/dt)·Δz` (m s⁻¹ positive down, only on the masked particles; points
  outside wet cells return NaN), and scalars use `sample_field_nemo_cgrid`. Other
  meshes sample scalars via `sample_field` with `numerics.sample_interp` (using
  each snapshot's `eta` on sigma meshes). `z` and `age` come directly from the
  particle state and clock (no snapshot interpolation).
- **Time blend.** Each quantity is interpolated per particle in each snapshot of
  the bracket and blended per particle as `(1 − α)·x_a + α·x_b`; when `α` lies
  within `1e-12` of 0 or 1, only the single snapshot is loaded and evaluated (so
  a step ending on a record never reads the record beyond it). A NaN in either
  snapshot gives NaN. The blend is O(particles), never a whole-field blend, so it
  may differ at roundoff from the trajectory writer's whole-field blend, and even
  when `numerics.temporal_reconstruction: pchip` is enabled the endpoint sample
  stays this linear blend of the two bracketing records.
- **Cost.** One interpolation per requested quantity, masked particle and
  snapshot of the bracket. Event-row properties sample only the particles that
  actually emit a row in that step; `sums` samples every ALIVE particle on
  sampled steps (making `every_steps` its primary cost lever).

**Quantities, quanta and bounds.** Every value that enters a fixed-point integer
sum (`sums`) is converted to an integer `I(x) = rint(x / quantum)` (half to even)
and checked against `I_max = int(rint(max / quantum))` in float64 before the cast
to int64 (so out-of-range values that overflow int64 are still detected;
`I_max < 2⁵³` is required, and `I_max < 2³¹ − 1` for velocity components stored
in an int32 reference). Defaults can be overridden, and scalars from
`statistics.variables` configured, under `statistics.quantities: {<name>:
{quantum, max}}`:

| Quantity | Units | Default `quantum` | Default `max` | Notes |
|---|---|---|---|---|
| `u`, `v` | m s⁻¹ | `1e-3` | `6.0` | geographic flow velocity |
| `w` | m s⁻¹, positive down | `2e-6` | `1e-2` | 3-D z-level runs only |
| `z` | m | `2.0` | `12000.0` | 3-D runs only |
| `age` | steps | `1` (exact) | scope steps | integer step count, no rounding |
| `u_eddy`, `v_eddy` | m s⁻¹ | locked to `u` / `v` | twice `u` / `v` (configurable) | exact integer difference `I(u) − I(u_ref)` |
| scalar of `variables:` | dataset's `units` | none | none | **required** in `quantities` for `sums`; not required for `log_properties` |

Rounding adds a variance term of `quantum² / 12` to any mean square; `sums`
records this per quantity in the item attribute `rounding_term`, and no reader or
helper subtracts it.

`statistics.beyond_max` controls what happens when a finite sample exceeds `max`:

- `refuse` (default): stops the run at that step, naming the item, quantity and
  offending value (whether or not the particle fell inside a bin).
- `count`: excludes the sample from every sum of that item and adds 1 to the
  item's `beyond` array per bin, so a long run does not abort on an outlier while
  keeping exclusions visible.

**Properties on event rows (`log_properties`).** `crossings` (with `log: true`),
`horizon_crossings` (with `log: true`) and `field_events` (with `log: true` or
`stream`) accept `log_properties: [<names>]` with names drawn from `u`, `v`, `w`
and `statistics.variables`. Each listed name adds one float64 column `prop_<name>`
to the item's row stream (and records `[name, units]` in the item attribute
`log_properties`, which is written only when the key is set). For an event at
`(g, frac)`, the property value is `X0 + frac·(X1 − X0)` from the particle's
step-start sample `X0` and step-end sample `X1`, with `frac == 0` returning `X0`
exactly and `frac == 1` returning `X1` exactly (otherwise a NaN at either end
gives NaN). Only particles that emit a row in that step are sampled. Properties
are flow quantities and do not change sign in a backward run.

### 6.4 Fixed-point sums and products: the `sums` item

A `sums` item computes exact, reproducible means, second moments, covariances and
eddy kinetic energy on the same bins as `counts`. At every sampled step end
(`every_steps`, `every_steps_origin`, `min_follow_up_days`), every particle with
post-hook status `ALIVE` is sampled at the step end for each listed quantity
(`quantities`, 1 to 16 names) and binned at its post-hook position (`by` from
`cell` or `label`, `depth`, `window`, `cohort`, `age`). Optional `products`
lists pairs `[a, b]` of listed quantities whose integer products `I(a)·I(b)` are
summed (a square is `[a, a]`). When `u_eddy` or `v_eddy` is listed, `reference`
must name a velocity reference in `statistics.references` (§5.6).

**Eddy velocities.** `u_eddy` is formed as the exact integer difference
`I(u) − I(u_ref)` (in float64 from `rint(u / q_u)` minus the reference integer
before testing `u_eddy`'s own bound), and likewise `v_eddy` with `q_v`. The bound
of `u` (or `v`) is applied only when `u` (or `v`) is itself listed in `quantities`.

**Matched validity.** Every sum and product of a `sums` item shares one valid
count `n` per bin, so means and covariances always share one denominator by
construction. Precedence for each eligible particle-step is:

1. Under `beyond_max: refuse`, any finite sample of a listed quantity beyond its
   bound stops the run immediately (whether or not the particle falls inside the
   bins).
2. Otherwise, if any `by` key falls outside its bins, the sample adds 1 to
   `outside` (per layer for a label item, else a scalar) regardless of validity.
3. Else if any listed quantity is non-finite (or the reference cell/layer is
   invalid), the sample adds 1 to `invalid`.
4. Else if any listed quantity is finite and beyond its bound (`beyond_max:
   count`), the sample adds 1 to `beyond`.
5. Else the sample adds 1 to `n`, `I(q)` to each `sum_<q>`, and `I(a)·I(b)` to
   each `sum_<a>__<b>`.

**Arrays and weighted twins.** Dense int64 arrays are `n`, `invalid`, `beyond`,
`sum_<q>`, `sum_<a>__<b>` on the `by` dims, plus `outside`. With `weighted: true`
the item adds the count twins `n_weight`, `invalid_weight`, `beyond_weight`,
`outside_weight` (sums of `q_p`) and the signed int64 weighted sums `wsum_<q>`
(sums of `q_p·I(q)`) and `wsum_<a>__<b>` (sums of `q_p·I(a)·I(b)`). Keeping the
`wsum_*` prefix distinct from `*_weight` leaves the count-twin decoding rule
intact. Item attributes record `quantities` (quantum, max and units per
quantity), `rounding_term`, `beyond_max`, `reference`, `every_steps`,
`sample_phase` (when `every_steps > 1`), `min_follow_up_days`, `last_counted_g`
and `measure = "particle-step sums"`.

**Reading, denominators and EKE.** `open_statistics` keeps every raw int64 array
and attaches decoded float64 derived variables (NaN where the denominator is 0):

- `mean_<q> = sum_<q> · q_q / n` (with the quantity's `units` attribute),
- `moment_<a>__<b> = sum_<a>__<b> · q_a · q_b / n` (raw second moment),
- `cov_<a>__<b> = moment_<a>__<b> − mean_<a> · mean_<b>`,
- and with `weighted: true`, `wmean_<q>`, `wmoment_<a>__<b>`, `wcov_<a>__<b>`
  computed from raw int64 `wsum_*` and raw int64 `n_weight` so `weight_quantum`
  cancels exactly.

`steps_in_window` and `steps_in_window_cohort` are attached as for `counts`, so
`n / steps_in_window` is the mean number of valid particles per bin and window.
Eddy kinetic energy is read via `kelp.statistics.analysis.eke(result, item,
about="reference" | "lagrangian_mean")` (§9), which returns a float64 DataArray
(`units = "m2 s-2"`) using each velocity component's own quantum:
`(sum_u_eddy__u_eddy · q_u² + sum_v_eddy__v_eddy · q_v²) / (2n)` for
`about="reference"`, or `½(var(u) + var(v))` for `about="lagrangian_mean"`. In a
backward run velocities remain flow velocities and `age` still increases in the
run's order of steps.

```yaml
statistics:
  variables: [thetao, so]
  quantities:
    thetao: {quantum: 0.01, max: 50.0}
    so:     {quantum: 0.01, max: 50.0}
  beyond_max: count
  grids:
    hp128: {healpix: 128}
  depth_bins:
    layers: [0.0, 100.0, 500.0, 1000.0, 6000.0]
  windows:
    month: {every: 1M}
  references:
    mean_uv: {grid: hp128, depth_bins: layers, file: mean_uv.nc, u: u_mean, v: v_mean}
  items:
    - name: flow_stats
      type: sums
      grid: hp128
      depth_bins: layers
      window: month
      by: [cell, depth, window]
      quantities: [u, v, u_eddy, v_eddy, thetao, so, age]
      products: [[u_eddy, u_eddy], [v_eddy, v_eddy], [u_eddy, v_eddy]]
      reference: mean_uv
      every_steps: 6
```

### 6.5 Level sets and holds: the `field_events` item

A `field_events` item tracks crossings of level sets `F(x) = level_k` of a static
scalar field `field` (from `statistics.fields`, **lon-lat grid only**; a HEALPix
field is refused, §5.6), with optional excursion offsets `D` and minimum hold
durations `T`. If the field variable has a leading `field` dimension of size `E`,
the item tracks all `E` entries. At least one of `holds` (in-run hold counts and
optional hold rows) or `stream` (exploratory level-set crossing stream) must be
set.

**Level sets, exact decimal rule and bands.** Given `levels` (1 to 1,024 finite,
strictly increasing values; default `[0.0]`) and all positive offsets `D` from
`holds` and `stream`, the threshold values are formed in exact decimal arithmetic
from the configured numbers — `float(Decimal(repr(level)) + s · Decimal(repr(D)))`
with `s ∈ {−1, +1}`, keeping every level's own float — and deduplicated into a
sorted array `c_0 < … < c_{V−1}` (at most 32,766 distinct values). Forming the
sums in decimal ensures that evenly spaced levels share thresholds cleanly (for
example, 17 levels spaced by 0.1 with offsets 0.05, 0.10 and 0.15 yield 39
distinct values rather than 62 float64 artifacts). The **band** of a finite field
value `F` is `b(F) = searchsorted(c, F, side="right") ∈ [0, V]` (`−1` for NaN),
so `F >= c` lies on the upper side of `c`.

**Crossings of a step.** Eligible particles are those of a line crossing
(pre-step ALIVE, post-hook ALIVE or BEACHED, moved). When both `F0` and `F1` are
finite and `b(F0) ≠ b(F1)`, the step crosses every value strictly between the
bands once in travel order (`b0 … b1 − 1` rising, `b0 − 1 … b1` falling) at
`frac = (c − F0) / (F1 − F0) ∈ [0, 1]`, with position and depth interpolated
linearly along the step segment and instant `(g, frac)`. A crossing of `levels[k]`
is a **level crossing**; a crossing of `levels[k] + s·D` moving away from the
level is a **pass** of offset `D` on side `s`, and moving toward the level is a
**return**. `direction` is `0` when the field rises in **physical** time and `1`
when it falls (flipped in a backward run). Exact ties follow the `F >= c` side
rule: touching `c` from below and returning counts two crossings (net zero),
while touching from above counts none, and a chain cut at the touch changes
nothing. Because `frac` is linear between `F0` and `F1`, two passages of the same
value inside one step cancel unseen.

**Starts, ends and intervals.** For each field entry the item also detects record
starts and ends from the same step pair:

| Kind | When | Instant |
|---|---|---|
| `release` | particle's release step, pre-step ALIVE | `(r, 0)` |
| `gap` | eligible step with `F0` finite and `F1` NaN | `(g, 0)` (last instant with a valid value) |
| `after_gap` | eligible step with `F0` NaN and `F1` finite | `(g, 1)` |
| `resuspended` | pre-step BEACHED, post-hook ALIVE | `(g, 1)` |
| `beached`, `outside` | pre-step ALIVE, post-hook BEACHED or OUTSIDE (moved or not) | `(g, 1)`, after step crossings |

For each level, an **interval** is the stay on one side of it: it begins at a
level crossing or at a start (`release`, `after_gap`, `resuspended` — a
`from_start` interval) and ends at the next level crossing or at `gap`, `beached`
or `outside`.

**Holds decided in the run.** Each entry of `holds` (1 to 16 entries) specifies
`{offset: D ≥ 0, days: T ≥ 0, hold: side | offset, candidate: first | any, log:
true | false}` (defaults `hold: side`, `candidate: first`, `log: true`). Elapsed
time between a pass `(g_p, frac_p)` and instant `(g, f)` is evaluated in float64
steps as `float(g − g_p) + (f − frac_p)` (with the end of step `g` written as
`(g + 1, 0.0)`) and compared with `T_steps = T · 86400 / dt` by `>=`:

| Event at instant `t` | Effect for each hold `h` |
|---|---|
| pass of offset `D_h` (`D_h = 0`: the level crossing itself) | in a `from_start` interval: adds 1 to `from_start` (once per interval); otherwise, if the interval has no decided or pending pass of `h`, this pass becomes the candidate — confirmed immediately if `T = 0`, else placed in the pending buffer |
| return through offset `D_h` | for `hold: offset` with a pending pass at `t_p`: confirmed if `t − t_p ≥ T`, else `failed`; under `candidate: any` a failed pass frees the interval for the next pass |
| crossing of the level | ends the interval: every pending pass of that level is confirmed if `t − t_p ≥ T`, else `failed`; the level's done bits are cleared (then the first row runs for any `D_h = 0` hold) |
| step end `(g + 1, 0.0)` | every pending pass with `(g + 1 − g_p) − frac_p ≥ T_steps` is confirmed (scanned at every step for every pending record, whether or not the particle moved) |
| `gap`, `beached`, `outside` at `t` | every pending pass of the entry is confirmed if `t − t_p ≥ T`, else `unresolved` with that cause |

Inside one step, events for a particle and field entry run in the order:
(1) `release` at `(r, 0)`, (2) `gap` at `(g, 0)`, (3) crossings in travel order
(at equal `frac`, by value index in travel order; level crossing decides pending
passes, clears done bits, widens band range, then acts as a `D = 0` pass),
(4) step-end scan, (5) `beached`/`outside`, (6) `after_gap`/`resuspended` at
`(g, 1)`. Every interval produces at most one confirmed event per hold. Every
outcome (`count`, `failed`, `unresolved`, `from_start`) is binned **at the pass**
— the pass instant's window and age bin, the pass position's depth bin and label,
the level, the physical direction of the pass crossing, and the particle's cohort.

**`label_per_entry: true`.** When a multi-entry field (`E` entries) is paired
with a multi-layer label map that has exactly `E` layers (for example, overlapping
corridor segments per contour), setting `label_per_entry: true` (default `false`)
reads the label of each event of entry `k` from layer `k` alone and omits the
`layer` dimension from the dense arrays (`*_outside` then counts events with label
`−1` in their own entry's layer). A mismatch between the number of field entries
and label layers is refused at start and in `kelp info`.

**Dense arrays.** With `holds` configured, the item writes int64 arrays `count`
(confirmed), `failed`, `unresolved` (trailing dim `cause` = `["gap", "beached",
"outside"]`) and `from_start` over the `by` dims (`hold`, `field`, `level`,
`direction`, `depth`, `label`, `window`, `cohort`, `age`), plus one outside array
per outcome (`count_outside`, `failed_outside`, `unresolved_outside`,
`from_start_outside`) so each outcome balances on its own. With `weighted: true`,
the weighted twins are `weight`, `failed_weight`, `unresolved_weight`,
`from_start_weight` and `*_outside_weight`. Coordinates include `value`, `level`,
`level_value`, `field`, the pair table (`pair_value`, `pair_level`, `pair_sign`,
`pair_offset`), `hold`, `hold_offset`, `hold_days`, `hold_kind`, `hold_candidate`,
`hold_log` and `cause`.

**Pending passes, censoring and window look-back.** Any pass whose hold has not
yet elapsed at the store's last covered step stays in the end-of-store `pending`
table (`res.table(item)`), sorted by `(particle, field, level, hold)` with global
`particle` indices and `last_covered_step`. Those passes are right-censored at
the store end, so the last `T` days of a store are not final until followed by
another leg or read together with `pending`. Because a pass from up to `T` days
before a leg started can be confirmed inside that leg, `field_events` resolves
its windows with a look-back of `L = ceil(max T_steps)` steps (`max(0, g_first − L)`
through `g_last`) so legs add cleanly by window key.

**Sizing `pending_capacity`, the capacity stop and resume.** The pending buffer
is a fixed-capacity slot pool of `C = ceil(pending_capacity × P)` records (zero
when every hold has `days: 0`; default `pending_capacity: 1.0`). One particle can
hold several pending passes at the same time across different levels and offsets:
for example, on the cost benchmark with 17 levels × 3 offsets and a 1-day hold,
step 7 required 1.17 pending records per particle, so the default `1.0` stopped
the run and the benchmark uses `pending_capacity: 4.0`. Size `pending_capacity`
above the peak simultaneous pending passes per particle you expect (the absolute
upper bound is `E × levels × number of holds with T > 0`; a short probe run shows
the actual `pending_high_water` in the item attributes and summary). If a step
would exceed `C`, the run stops cleanly at that step with a message naming the
item, `pending_capacity` and the record count needed. The previous complete
generation and its standalone restart remain intact, and because
`pending_capacity` is excluded from the compatibility record, you can raise
`pending_capacity` in the YAML and resume from that restart without losing any
work.

**Row streams (`holds`, `values`, `status`).**

- `log: true` writes the named stream `holds` (subkey `(field, level, hold)`,
  step columns `g` and `at_g`): one row per confirmed or unresolved pass of each
  hold with `log: true` — `particle`, `field`, `level`, `hold`, `g`, `frac` (the
  pass), `ordinal` (rank among the particle's candidate passes of step `g` by
  field, travel order, level and hold; gaps are normal because failed and
  unlogged passes still claim ordinals), `direction`, `kind` (0 = confirmed,
  1 = unresolved gap, 2 = beached, 3 = outside), `at_g`, `at_frac` (decision
  instant), `lon`, `lat`, `z`, plus any `prop_*` columns (75 B + 8 B per
  property). Set `log: false` on `days: 0` sensitivity holds: they typically
  confirm several times more events than multi-day holds and inflate disk volume.
- `stream: true` or `stream: {offsets: [...], sample: p, seed: s}` writes two
  exploratory named streams with no per-particle hold state (subkey `(field,)`):
  - `values`: every crossing of a distinct level-set value (`particle`, `field`,
    `value`, `g`, `frac`, `ordinal`, `direction`, `lon`, `lat`, `z`, `prop_*`);
  - `status`: every start and end (`particle`, `field`, `g`, `frac`, `ordinal`,
    `kind`, `reason`, `value`, `lon`, `lat`, `z`, `prop_*`).
  When `0 < sample < 1` (requiring `seed`), particles are chosen deterministically
  by a 64-bit `splitmix64` hash of `(purpose, seed, statistics.job, global_id)`
  against the exact unsigned 64-bit threshold `int(Fraction(sample) · 2⁶⁴)`,
  independent of shards, legs and thread count. Because an unsubsampled stream on
  millions of particles and many levels can produce hundreds of millions of rows,
  use `sample` (e.g. `0.02`) while exploring `D`, `T` or the hold rule, then
  analyse with `kelp.statistics.analysis.dt_crossings` (§9).

**Choosing between lines, in-run holds and the stream.**

| | `crossings` with offset polylines | `field_events` with `holds` | `field_events` with `stream` |
|---|---|---|---|
| What the run writes | every crossing of every line as a row | exact integer counts of configured `(D, T)` holds; optional row per confirmed/unresolved event | every crossing of every distinct level-set value (`values`) and every start/end (`status`) |
| When `(D, T)` is chosen | after the run, for the drawn polylines | before the run (the `holds` list) | after the run, for the streamed offsets |
| Per-step work | step segment against nearby line pieces; grows with line density | one bilinear lookup per particle-step; second lookup only when band changes; pending scan | same field lookups as `holds`, no pending scan |
| State memory | none (rows only; `per_particle` scales as `58 B × P × lines`) | compact band/done state + pending buffer (`pending_capacity`) and its checkpoint copy | none |
| Typical row volume | similar to an unsubsampled stream | much smaller (only confirmed/unresolved holds with `log: true`; keep `log: false` on `days: 0`) | large without subsampling (hundreds of millions of rows on multi-million-particle runs) |
| Use when | few contours, open sections with free ends, or a hand-traced polyline is the geometric authority | production runs once `(D, T)` and the hold rule are chosen | exploratory runs on a hash subsample (`stream: {sample: p, seed: s}`) to test `(D, T)` and hold rules |

For the same `(D, T)`, `holds` and `dt_crossings` on `stream` produce identical
events; `crossings` agrees with them on a planar field whose level sets match the
polylines and differs on curved contours by the difference between the traced
polyline and the bilinear field. In a backward run directions remain physical
while interval order and holds follow the run's order of steps.

```yaml
statistics:
  variables: [thetao, so]
  grids:
    ll25: {lonlat: {lon: [-180.0, 180.0, 0.25], lat: [-80.0, -30.0, 0.25]}}
  windows:
    day: {every: 1D}
  fields:
    ssh_mean: {grid: ll25, file: mean_ssh.nc, var: zos}
  items:
    - name: fronts
      type: field_events
      field: ssh_mean
      levels: [-1.2, -1.1, -1.0]
      holds:
        - {offset: 0.10, days: 7.0, hold: side, candidate: first, log: true}
        - {offset: 0.10, days: 0.0, log: false}
      by: [hold, level, direction, window]
      window: day
      pending_capacity: 4.0
      log: true
      log_properties: [thetao, so]
      stream: {sample: 0.02, seed: 7}
```

## §7 The store, checkpoints and restarts

### 7.1 Layout

The store is a Zarr v3 directory of parts that are never written over:

```
<store>.zarr/
  zarr.json                          root attributes, written once
  rows/<item>/p<8-digit number>/     unnamed event-row stream (at most 1,000,000 rows per part)
  rows/<item>__<stream>/p<8-digit>/  named event-row stream (e.g. holds, values, status)
  gen_<N>/dense/<item>/              the counts, sums and coordinates of generation N
  gen_<N>/tables/<item>/             the tables at the end of N (_set: particles and
                                     cohorts; per-particle crossing summaries; pending passes)
  gen_<N>/record/zarr.json           the record of generation N
```

The root attributes describe the run: `kelp_statistics_format` (1 for
configurations using only `counts`, `failures`, `crossings` without
`log_properties`, `horizon_crossings` without `log`/`log_properties`, and
`snapshots`; 2 when the configuration sets `variables`, `quantities`,
`beyond_max`, `fields`, `references`, `sums`, `field_events`, `log_properties` or
`horizon_crossings` `log`), `store_uuid`, the canonical configuration text
`statistics_config`, `input_provenance` (the SHA-256 of every input file,
including `fields` and `references` files), the clock (`t_g0`, `t_g0_hex`, `dt`,
`direction`, `time_units`, `time_calendar`), `job`, `realization`,
`particle_offset`, `n_particles`, `particle_range`, `leg_first_step`,
`planned_steps`, `headroom_scope`, `expected_particles`, `kelp_version`, `compat`
(the compatibility record, §7.3) and `resumed_from` (the store and generation a
resumed leg continues). A store with a format this version does not read was
written by a newer KELP version: `open_statistics` and `utils/concat_statistics.py`
refuse it and name the formats they read (1 and 2).
The configuration text keeps every mapping sorted and every list in its given order:
boxes, lines, items and cohort keys are order-sensitive, and their order is part of
the configuration a merge compares. Keys that are not set (`variables`,
`quantities`, `beyond_max`, `fields`, `references`, `log_properties`,
`horizon_crossings` `log`) are omitted from `statistics_config`, so format-1
stores stay byte for byte unchanged.

Each part of event rows is sorted in canonical order:
`(job, particle, *subkey, g, ordinal)` (without `job` in an unmerged, `legs` or
`shards` store). A format-1 crossing stream keeps its single subkey `"line"`;
named streams in format 2 store their subkey as a list of zero or more columns
(empty for `horizon_crossings`, `["field", "level", "hold"]` for `field_events`
`holds`, `["field"]` for `values` and `status`). A `pending` table carries its
own row dimension `pending` (rather than `particle`) with global `particle`
indices sorted by `(particle, field, level, hold)`. A run with several
realizations (`time.num_runs`) writes one store per realization.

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
- the compatibility record must be equal in each of its sections: `run` (the
  `mode`, `numerics`, `mesh`, `data` and `time` sections, without the output paths,
  `data.inicloud`, `data.particle_offset` and the output, flush, checkpoint,
  prefetch and shared-field settings), `resolved` (what the run resolved: the
  integrator, the interpolation, the time averaging, the rotation, the kelp version
  and so on), `data_stat` (name, size and modification time of the mesh and of every
  input file), `statistics` (the section without `output_path`, `max_memory_gb`,
  `trajectories`, `job` and any `field_events` `pending_capacity` — so a resumed
  leg may raise `pending_capacity` after a capacity stop, §6.5), `provenance`
  (the SHA-256 of every statistics input, including `fields` and `references`)
  and, only in a run with `statistics.weights`, a sixth section `weights` (the
  quantum, the units, the particle count, the exact sum `Σ q_p` and the SHA-256 of
  the `q_p` bytes, §6.2). A resume whose weight column differs — other values, or
  the same values in another order — is therefore refused (`weights.sha256
  differs`), although `data.inicloud` itself is not compared;
- `job`, `realization`, the particle range and the planned steps must be equal —
  the planned length of the run (`time.n_steps`) may not change;
- so the input files must be the same, unchanged files, and the kelp version the
  same (it is part of `resolved`);
- the leg must start at the step after the restart's step;
- the clock must agree: `dt`, direction, time units and calendar, and the start of
  step 0 within 1e-6 s (the restart's `t_g0` is then reused);
- the statistics state must hold every array the items need: a per-particle
  crossing summary without `net`, or a `field_events` restart missing any of its
  `band`, `band_lo`, `band_hi`, `done` or `pending_*` arrays, is refused before
  the leg's store is created.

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
| `shards` | the particle shards of one run | every section of the compatibility record (of the `weights` section only the quantum and the units), `job`, `realization`, the clock, the covered steps (equal) | particle ranges disjoint, together the expected range: the stores' own `expected_particles`, `--expected-particles N` (counted from the smallest particle offset of the inputs) or `--manifest shards_meta.npz`, every source given agreeing; a missing shard is refused |
| `legs` | the consecutive legs of one particle set | every section of the compatibility record, the `weights` section whole, `job`, `realization`, the particle range, the clock | every leg but the last read through its complete generation that ends at the step before the next leg starts; each later leg resumed from exactly that store and generation; gaps, overlaps, an input given twice and two legs that start at the same step are refused |
| `jobs` | independent runs of one experiment | every section of the compatibility record without the time window (`start_time_idx`, `start_date`, `n_steps`, `end_time_idx`, `duration_days`, `n_pulses`, `pulse_interval`) and, of the `weights` section, only the quantum and the units; `realization`, `dt`, direction, time units and calendar | distinct `statistics.job` keys; a calendar axis in every job; whole-second `t_g0` and `dt`; every job a whole, non-negative number of steps after the first job in run order; equal sampling phases (`every_steps`), equal fixed-window origins, equal follow-up cutoffs; release-time cohort bins without `origin` only when every job has the same `t_g0` |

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
- **weights** (only for stores of runs with `statistics.weights`, §6.2): the weight
  twins are dense arrays and are added like the counts. A `legs` merge compares the
  whole `weights` record of the compatibility record (the same particles carry the
  same weights in every leg) and keeps it. A `shards` or `jobs` merge compares only
  the quantum and the units, and writes a merged record: the particle counts and
  the sums `Σ q_p` of the inputs added as exact integers; for `shards` the digest
  becomes the SHA-256 of the inputs' `[particle_offset, particle_count, digest]`
  triples in particle order (so a later `legs` merge of shard-merged stores still
  compares every shard's weights); for `jobs` the digest is empty (`null`), since a
  jobs merge is the last. The shards digest depends on how the shards are grouped:
  merging four shards at once gives another digest than merging two pairs and then
  the two results, and a `legs` merge of two leg results grouped differently is
  refused on `weights.sha256`. Merge the shards of every leg the same way.

As the compatibility record includes the kelp version and the fingerprints of the
input files, every kind needs inputs written by one kelp version from the same
files, and sharing one store format (1 or 2). Dense counts and fixed-point sums
are added on the union of their coordinates (cohorts by their cohort-table row,
windows by key); tables merge by their declared row dim (`particle`, `pending`)
with `concat` for shards and jobs and `last` for legs; rows of every unnamed and
named stream are merged in canonical order, with every declared step column (`g`,
`at_g`, and non-negative table step columns; `first_g` / `last_g` on crossing
summaries where `count > 0`) rebased in a `jobs` merge.

**Bounded-memory row merge (`--chunk-rows`).** Event rows are merged in particle
ranges of at most about `chunk_rows` rows (CLI `--chunk-rows N`, Python
`concat_statistics(..., chunk_rows=N)`; default `4 × 1,000,000 = 4,000,000` rows)
using a coarse index computed part by part, so peak memory stays of the order of
three times the bytes of `chunk_rows` rows plus a small per-part index,
independent of the total number of rows. The merged output does not depend on
`chunk_rows`; the read cost does. Because each row part is stored as one chunk,
every particle range reads every overlapping part whole: a raw store's parts
(written step by step across all particles) are read roughly
`2 × rows / chunk_rows` times, whereas an already-merged store's parts (sorted in
canonical particle order, 1,000,000 rows each) are read about
`1 + 2,000,000 / chunk_rows` times (about 1.5 passes at the default). For raw
stores with tens or hundreds of millions of rows, raise `--chunk-rows` as memory
allows to reduce repeated reads.

The merged particles and the covered step span must fit the smallest `headroom`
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
the tables. It reads store formats 1 and 2 and refuses a store without a complete
generation or of a format this version does not read. The result has:

- `items[name]` — an xarray Dataset per item: `count` and `outside` (a
  `snapshots` item also `ended` and, by cohort, `no_cohort`; a `sums` item `n`,
  `invalid`, `beyond`, `sum_*`, `outside` and the decoded float64 `mean_*`,
  `moment_*`, `cov_*` plus weighted `wmean_*`, `wmoment_*`, `wcov_*`, §6.4; a
  `field_events` item `count`, `failed`, `unresolved`, `from_start` and their
  `*_outside` arrays, §6.5), the weight twins of a weighted item decoded to
  float64 (§6.2), the item's coordinates (§5, §6), the item attributes, and the
  derived variables below;
- `rows(item, stream=None, chunk_rows=1_000_000)` — the event rows of one stream
  in canonical order, in blocks (one particle's rows are never split), each with
  a `time` column. Leave `stream=None` for an item's unnamed stream (`crossings`,
  `horizon_crossings`), or pass a named stream (`"holds"`, `"values"`, `"status"`
  on `field_events`);
- `table(item)` — the end-of-store tables (`"_set"`: the particles and their
  cohorts; a `crossings` item's per-particle summary with `count`, `net`, the
  first and last crossing and `valid = count > 0`; a `field_events` item's
  `pending` passes table), each carrying `last_covered_step` along its row
  dimension (`particle`, `pending`);
- `calendar_day(item)` — the calendar day of every `(cohort, age)` bin, where it is
  exact (below);
- `attrs` — the root attributes plus `kelp_statistics_generation`,
  `covered_steps` and `coverage`.

The item attributes keep the store's JSON values (dictionaries, `None`): serialise
them before writing an item Dataset to NetCDF. The weight twins come decoded, `raw ·
weight_quantum` in float64, with the attribute `units` when `statistics.weights.units`
is set; the exact int64 sums are
`kelp.statistics.store.read_generation(path)["dense"][item][name][0]` (each array comes
as a pair `(array, dims)`).

**Denominators.** `steps_in_window` (dim `window`) is the number of covered step
ends per window that the item counts (sampled, before the follow-up cutoff): the
denominator of a particle-step count per window. In a merged store it is the union
of the covered steps on the common grid; a step covered twice counts once.
`steps_in_window_cohort` (dims `window`, `cohort`; with `release_step` cohorts)
counts the same from each cohort's release on, so a cohort released late is not
diluted by the windows before it existed. A `snapshots` item gets neither: it
counts particles at an age, not particle-steps, and its denominator is the row sum
of §6.1. A weighted sum shares the denominators of its count: `weight /
steps_in_window` is the mean weight present per bin and window, `weight / count` the
mean weight of a counted particle.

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
per-particle state that is still open — a crossing summary or a `field_events`
pending pass — is written as a table of the state at the store's last covered
step: read it as censored there. In a `jobs` store every table row is censored at
the last covered step of its own job, and particles are keyed by `(job, particle)`.
The `time` of a row in a jobs store is that of its own job's clock, bit for bit
the time of the same row in the job's own store.

**Post-run analysis helpers (`kelp.statistics.analysis`).** An optional post-run
module (never imported by a tracking run) provides six helpers that respect
per-job censoring and exact fixed-point quanta:

- `field_intervals(result, item, level, field=0)` — reconstructs every level
  interval from a `field_events` item's `values` and `status` streams, returning
  a dict of NumPy arrays (`particle`, `job` on a jobs-merged store, `begin_g`,
  `begin_frac`, `begin_kind`, `end_g`, `end_frac`, `end_kind`, `side`, plus CSR
  `passes` and `returns` keyed by each streamed positive offset).
- `dt_crossings(result, item, offset, hold_days, level=None, hold="side",
  candidate="first", field=None)` — applies the hold rule of §6.5 interval by
  interval to the `values` and `status` streams for any `hold_days` and any
  streamed `offset`, returning separate dicts for `confirmed`, `failed`,
  `unresolved` (with `cause`), `from_start` and `pending` (censored at each job's
  last covered step). Refuses an offset that was not streamed. When `stream.sample
  < 1`, counts cover only the sampled particles.
- `excursions(result, item, level, home="release", field=0)` — extracts every
  interval on the side opposite `home` (`"release"`, `−1` or `+1`) with its
  `duration_s`, largest streamed `max_offset` reached and boolean `censored`
  flag (`end_kind != "crossing"`).
- `survival(durations, censored)` — Kaplan–Meier product-limit survival curve
  for non-negative durations with right-censoring, returning `time`, `survival`,
  `at_risk`, `events` and `censored_fraction`.
- `eke(result, item, about="reference" | "lagrangian_mean")` — float64
  `xarray.DataArray` (`units = "m2 s-2"`) of eddy kinetic energy from a `sums`
  item's raw integer sums using each component's own quantum (`NaN` where
  `n == 0`); refuses missing required sums by name.
- `compare_statistics(paths, names=None, *, items=None)` — compares stores from
  different runs (for example, forcing variants) bin for bin: verifies that the
  statistics definitions (`items`, `grids`, `labels`, `depth_bins`, `age_bins`,
  `windows`, `cohorts`, `weights` quantum/units, `quantities`, `beyond_max`,
  `fields`, `references`) and the SHA-256 provenance of their input files agree,
  while ignoring `output_path`, `max_memory_gb`, `trajectories`, `job`,
  `headroom`, `pending_capacity`, input folder paths and the forcing/run settings.
  Supports comparing format-1 and format-2 stores side by side (stacking shared
  items, or the named `items`) and returns each aligned item Dataset stacked
  along a `run` dimension.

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
  every particle. The selection is by global index, not by position: on a seed file
  written as a regular grid row by row, a row length that shares a factor with N
  selects stripes of the grid. Choose N coprime with the row length (no common
  factor), or sort the seeds first with `utils/sort_seeds.py`.
- `none` — no trajectory file at all and no record sampling; the output path
  still names the default statistics store. `run_single_realization` then returns
  an empty record and refuses a writer.

## §11 Memory, cost and `kelp info`

**Memory.** At start the run estimates the memory of its statistics, part by
part: the decoded inputs (grids, labels, lines, fields and references; shared by
every realization), every dense array (its bins × 8 bytes), the per-step scratch
(including `8·Q·P` for a `sums` item with `Q` quantities, and `8·E·P` plus
`4·P + 8·C` for a `field_events` item's `F1` scratch and pending-buffer lookup),
the pre-step state the loop already holds, the sampler scratch
(`8 × |sample_needs| × P × 2` when any item samples forcing quantities), the
resident snapshots of `statistics.variables` (two snapshots per variable not
already in `mode.sample_vars` or the beaching dry mask), the event buffers (up to
1,000,000 rows per logged stream: about 62 MiB for `crossings`, 53 MiB for
`horizon_crossings`, 75 MiB for `field_events` `holds`, plus `8 MiB` per property
of `log_properties`), the per-particle state (crossing summaries, release steps
and cohorts, `field_events` band/done arrays and pending buffer of `C` records at
`58 + 8·props` bytes each, and with `statistics.weights` the integer weights
`q_p`, 8 bytes per particle) and one checkpoint copy of the state and the
snapshot (excluding `q_p`, lookup/sampler scratch and resident snapshots, which
are never checkpointed). A weighted item's twins are dense arrays like its counts,
so they double its dense bytes; its per-step scratch grows by 8 bytes per particle
(the gathered `q_p`), and a `snapshots` item adds 25 bytes per particle of scratch
for its pass over every particle in a step. The crossing events of one step are
not in the estimate: while they are found and binned they need about 90 bytes
each (measured; up to about 140 with window and age keys, `per_particle` or
`log`), which is small unless very many particles cross many lines in one step
(100,000 events: about 9 to 14 MB). The inputs are estimated from the files'
metadata before anything is decoded, then everything in the preflight. The
printed peak is the shared inputs, once, plus the largest working set of one
realization, plus the light plans of all realizations. A run above
`statistics.max_memory_gb` is refused before any output exists; the message lists
the parts (naming the resident snapshots of `statistics.variables` when present).
The summary also prints the write volume: the dense snapshot times the number of
generations (`ceil(n_steps / checkpoint_freq)`, or 1 without checkpoints).

**Headroom.** Every count and fixed-point sum is an int64. At start, and in every
merge, the statistics check per axis that the run fits its scope
(`statistics.headroom: {particles, steps}`; by default the expected full particle
range — the whole release for a shard with `shards_meta.npz` beside its seed file
— times the planned steps) and that no accumulator can reach 2⁶³ over that scope.
A run that will be merged into a larger store declares the merged scope in every
run. Each accumulator bounds the number of step ends that can land in one bin
(`step_bound`): arrays carrying a `window` dim use the definition's calendar
upper limit (31 days for `1M`, 1 day for `1D`, `N` days for `every_days: N`,
never the dates of a single leg); arrays carrying `age` use the widest age bin;
`every_steps: N` bounds by `ceil(scope_steps / N) + 1`; arrays without those dims
(such as `outside`, `invalid` totals or unwindowed maps) keep `scope_steps`. For
`sums`, products use `max_term = I_max,a × I_max,b` (multiplied by `max(1,
max|q_p|)` for `wsum_*`), and a refusal names a coarser quantum or axis that
passes. For `field_events`, one step can add at most twice per direction and
`(hold, field, level)`, so the multiplicity of `count`, `failed`, `unresolved`
and `from_start` is the product of the sizes of `hold`, `field` and `level` not
in `by`, times 2 when `direction` is not in `by`; the outside arrays carry
multiplicity `2 × holds × entries × levels` over `scope_steps`. A weight twin
multiplies its term by `max(1, max|q_p|)`; when it fails, a coarser quantum makes
the integers smaller.

**Cost.** Measured on one 128-core node with 1.55 M particles
(`benchmarks/single_node/statistics_cost.md`): in the geographic frame the
statistics phase costs per particle-step about 3–6 ns for `failures`, 6 ns for
`horizon_crossings`, 12–22 ns for a section line of 4,000 pieces, 28–32 ns for a
`counts` map and 40–41 ns for a `snapshots` item at eight ages; five such items
together cost 64–77 ns, added 8 % to the step at 16 threads and took 21 % of it
at 128 threads. In a rotated frame (`mesh.rotation`) every statistics step first
converts the positions to geographic coordinates, which adds about 5 ns per
particle-step at 128 threads and 12 ns at 16 threads; there the five items
together cost 78–99 ns per particle-step, added 11 % to the step at 16 threads
and took 15 % of it at 128 threads. A `snapshots` item costs 59–82 ns per
particle-step at a step where every particle reaches an age and 8–29 ns at the
other steps, and weights on all five items add 11–24 % to their statistics
phase. For items that sample forcing quantities, `sums` evaluates one endpoint
sample per listed quantity and ALIVE particle on each sampled step (so
`every_steps` is the main cost lever), `field_events` evaluates one bilinear
lookup per entry and eligible particle-step (a second only when the band changes)
plus the pending-buffer scan, and `log_properties` samples only the particles
that emit a row in that step. Most of
the statistics phase (the binning and the accumulation)
runs on one thread; the HEALPix pixel lookup, the crossing search, the bilinear
field lookup and the conversion of rotated-frame positions are parallel loops. Its
share of the step therefore grows with the thread count. The verbose step line
gains a ` stat=…ms` field with the time of the statistics in that step, and the
mean-phases summary at the end of the run a `stat=` entry.

**`kelp info`.** With a `statistics:` section `kelp info config.yaml` prints the
items with their number of bins and bytes, per-input shapes and bytes from
metadata (including `fields` and `references` without reading their data arrays),
and the `variables:` list (`resident snapshots: known at run start`; on HEALPix
separate stores, `describe_stores` also prints which store supplies each
variable). For `sums` it prints the bin count from `n`, the number of arrays,
their bytes and the resolved quanta; for `field_events` it prints field entries ×
levels, holds, distinct level-set values, bins and bytes, per-particle state
bytes ("needs the particle count"), row bytes and `pending_capacity`; for
`horizon_crossings` with `log: true` and any item with `log_properties` it prints
the row-byte breakdown. It reads no label, field or reference data arrays, and
imports neither `kelp.tracking` nor `kelp.statistics.sampler`, so sizes that
depend on label values, cohorts or particle counts are given as known at run
start, others as upper bounds ("at most"); the peak memory is printed by the run.
An error in the section, and what the config and the dataset's time axis already
decide (a 2-D key of §7.5 of the configuration reference, `w` on a sigma mesh, a
HEALPix field given to `field_events`, a `label_per_entry` count mismatch, a
periodic window with crossings or `field_events`, a calendar window without
calendar epoch), is printed as `error: statistics: …` with exit status 1.
The byte counts of a weighted item include its twins. The ages of a `snapshots`
item are checked only against a `numerics.dt` set in the configuration, and a
configured `dt` that is not a finite number > 0 is refused; with a `dt` detected
from the time axis the item line ends with "ages: whole-step check known at run
start", and the run checks them. With `statistics.weights`, `kelp info` reads the
seed file's fifth column as the run does (tiled by `time.n_pulses`), refuses what
the run would refuse, and prints the run's `weights:` line (§6.2); without a seed
file it prints the quantum and the units and says that the weight column is known
at run start.

## §12 Limits

- A failure that the beaching hook remaps and resuspends within one call is not
  counted (§4).
- Calendar windows need a calendar time axis.
- A single particle with more than a million logged events in one store is held in
  memory as one block when the rows are read or merged.
- **Endpoint samples use a linear time blend.** Even with
  `numerics.temporal_reconstruction: pchip`, endpoint samples (§6.3) linearly
  blend the two bracketing snapshots per particle, and can differ at roundoff
  from the trajectory writer's whole-field blend. Vertical velocity `w` sampling
  is refused on sigma meshes (where vertical velocity is a dia-sigma flux) and in
  2-D runs.
- **No equation of state in KELP.** Derived properties such as potential density
  are computed after the run from logged `prop_*` temperature and salinity (or a
  precomputed density variable in `statistics.variables`).
- **Level-set crossings in `field_events`.** `field_events` refuses fields on
  HEALPix grids (regrid to a lon-lat grid first, §5.6). Crossing instants `frac`
  are linear between `F0` and `F1`, so two crossings of the same value inside one
  step cancel unseen. Passes still pending at the store's last covered step are
  right-censored there, so the last `T` days of a store are not final. Analysis
  helpers on a `stream` with `sample < 1` reflect only the sampled particles.
- **Gross crossing counts depend on `dt` in diffusive runs.** With horizontal or
  vertical diffusion (`numerics.diffusion`, including the vertical `az_*` keys) a
  particle's random walk crosses a line, a horizon or a field level many times
  while it is near it, and the finer the step, the more of these crossings are
  resolved: gross counts grow by roughly a factor √2 for every halving of `dt`.
  This holds for the aggregate crossing counts summed over the two directions,
  the per-particle `count`, the event rows, the gross horizon crossings and
  `days: 0` holds. Net counts (direction 0 minus direction 1, and the per-particle
  `net`), the first and the last crossing and the parity `count mod 2` are
  stable. Report net counts from diffusive runs.
- **`every_nth` on a gridded seed file selects stripes.** `trajectories:
  {every_nth: N}` keeps the particles whose global index is a multiple of N. On a
  seed file written as a regular grid row by row, a row length that shares a factor
  with N keeps whole columns or bands of the grid. Choose N coprime with the row
  length, or sort the seeds first with `utils/sort_seeds.py`.
- **The shards digest of the weights depends on the grouping** (§8): merge the
  shards of every leg the same way, or a later `legs` merge is refused.
- Not built: a helper that builds connectivity matrices or transit statistics
  from per-particle crossing summaries (connectivity at a fixed age is read from
  a `snapshots` item, §6.1).
