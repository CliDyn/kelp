# In-run statistics: start here

> **Covers:** what statistics computed inside a tracking run are, a first run, the list of the items, and the index of
> the pages of this guide.
> **Does not cover:** every key with its form and default ([configuration/statistics_section.md](configuration/statistics_section.md) §7); reading the trajectory
> file ([io_and_time.md](io_and_time.md), skill `kelp-analysis`); developer notes ([dev/statistics.md](dev/statistics.md)).
> **Code:** `src/kelp/statistics/collection.py:StatisticsSet`, `src/kelp/statistics/base.py:Statistic`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

With a `statistics:` section a run counts and sums at every step, for every particle, before anything is written: where
the particles are, which sections they cross, what properties they carry, when they strand. The result is a small
**statistics store** beside the trajectory output (exact integer counts, fixed-point sums, and, where asked, rows per
event or per particle), and the trajectories can be thinned or left out. For millions of particles followed for years the
trajectory file is the largest cost of the experiment, and it still holds the positions only at the record steps.

**To set up a run:** find the item below or in §6, copy its block from its page or from
`examples/config_statistics.yaml`, and read what `kelp info` prints about memory.

| Question | Item or key | Page |
|---|---|---|
| At which instants is counted; which statuses count (alive, beached, settled, expired) | `window`, `cohort`, `every_steps`, `status` | [clock_and_status.md](statistics/clock_and_status.md): §3, §4 |
| Where: grids, regions, section lines, depth horizons, fields from a file | `grids`, `labels`, `lines`, `horizons`, `fields`, `references` | [places.md](statistics/places.md): §5 |
| Where are the particles after N days; positions per particle; a lattice of seeds | `snapshots`, `seed_grid` | [snapshots.md](statistics/snapshots.md): §6.1, §6.11 |
| Seeds that stand for a volume or a mass; a mass that changes on the way | `weights` | [weights.md](statistics/weights.md): §6.2 |
| Mean temperature, speed, eddy kinetic energy per cell; properties on event rows | `quantities`, `sums`, `log_properties`, `derived` | [quantities_and_sums.md](statistics/quantities_and_sums.md): §6.3, §6.4 |
| Crossings of a front or a contour with a minimum duration | `field_events` | [field_events.md](statistics/field_events.md): §6.5 |
| How long and how far on one side of a contour | `field_excursions` | [field_excursions.md](statistics/field_excursions.md): §6.20 |
| Residence times, entries and exits, connectivity | `regions` | [regions.md](statistics/regions.md): §6.6 |
| Dispersion, diffusivity, autocovariance by age | `age_moments` | [age_moments.md](statistics/age_moments.md): §6.7 |
| A split by a fate known only after a first run; sampling error of a number | `groups`, `classes` | [groups_and_classes.md](statistics/groups_and_classes.md): §6.8, §6.13 |
| Fate, path length, extremes and exposure of each particle; how many are alive or beached | `end_record`, `along_path`, `budget` | [per_particle.md](statistics/per_particle.md): §6.9, §6.10, §6.12, §6.21 |
| How fast neighbours separate; FSLE | `pairs`, `pair_separation` | [pairs.md](statistics/pairs.md): §6.14 |
| Volume transport, streamfunctions, the section reached first | `face_transports`, `first_of_set` | [transports.md](statistics/transports.md): §6.15 to §6.17 |
| The velocity a run reads at a point; seeds weighted by the transport of a section | `sample_velocity`, `utils/seed_by_transport.py` | [velocity_and_seeds.md](statistics/velocity_and_seeds.md): §6.18, §6.19 |
| The store on disk, checkpoints, resumed runs, thinned trajectories | `trajectories` | [store.md](statistics/store.md): §7, §10 |
| Joining the stores of shards, legs and jobs | `utils/concat_statistics.py` | [merging.md](statistics/merging.md): §8 |
| Reading the result in Python | `open_statistics`, `kelp.statistics.analysis` | [reading.md](statistics/reading.md): §9 |
| Memory, disk and time a section costs | `max_memory_gb` | [memory_and_cost.md](statistics/memory_and_cost.md): §11 |
| What is refused or not possible; sources | | [limits.md](statistics/limits.md): §12, §13 |

Section crossings, strandings, presence maps and depth horizons (`crossings`, `failures`, `counts`,
`horizon_crossings`) are described in §6 on this page. The sections keep their numbers over all pages.

## §1 Why statistics inside the run

- **Every step, every particle.** A count made in the run sees each step of each
  particle, not only the steps the trajectory file records. A section crossing
  between two records, or a stay shorter than the record interval, is counted.
- **Exact and reproducible.** Every count is an integer, accumulated in a fixed
  order, so the result does not depend on the number of threads, on how the
  particles are split into shards, or on where a long run was cut into legs:
  merged stores equal the store of the one uninterrupted run ([§8](statistics/merging.md)).
- **Small output.** A presence map by HEALPix cell, depth layer and month is a
  few tens of megabytes whatever the number of particles; the trajectories can be
  thinned to every N-th particle or not written at all ([§10](statistics/store.md)).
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
and refuses before any output exists when something does not fit ([§11](statistics/memory_and_cost.md)). At the
end the counts are in `tracks_stats.zarr`:

```python
from kelp.statistics import open_statistics

res = open_statistics("tracks_stats.zarr")
ds = res.items["presence"]                 # an xarray Dataset
count = ds["count"]                        # int64 (cell, depth, window): particle-steps
mean_particles = count / ds["steps_in_window"]   # mean number of particles per cell and month
```

**Particles at the surface or on the bed.** `counts` counts `alive` particles. In a run
whose modules bring particles to the surface (`surfaced`: floating litter, oil, ice) or to
the bed (`settled`), those are left out, and the map of a floating object stays empty. Name
the statuses then:

```yaml
    - name: presence
      type: counts
      by: [cell, window]
      grid: hp64
      window: month
      status: [alive, surfaced]        # needs a module that declares surfaced
```

The run and `kelp info` name every `counts` and `snapshots` item without these particles in
one line, with the `status:` to set; `sums` items hold alive particles only and are named
too. A status no module of the run declares is refused ([§4](statistics/clock_and_status.md)). Deposits on the bed are better
counted once, on arrival ([§6.21](statistics/per_particle.md)).

`count` holds particle-steps: one particle counted at the end of one step. Divided
by the number of steps that ended in each window (`steps_in_window`, [§9](statistics/reading.md)), it is the
mean number of particles per cell, layer and month.

## §6 The items

The dense items keep int64 counts (or fixed-point integer sums for `sums` and
`age_moments`) with one dim per `by` key, in the listed order, plus outside
counters. With `weighted: true` each count array gets a weighted twin ([§6.2](statistics/weights.md)),
and `sums` and `age_moments` also get weighted fixed-point sums ([§6.4](statistics/quantities_and_sums.md), [§6.7](statistics/age_moments.md)).
With `statistics.groups` ([§6.8](statistics/groups_and_classes.md)), `group` is a valid `by` key on every dense
item type, carrying the sorted distinct group values of the whole groups file
on the `group` coordinate; with `statistics.classes` ([§6.13](statistics/groups_and_classes.md)), `class` splits any
dense item but `pair_separation` into hash classes for the sampling error. A `face_transports` item keeps
signed int64 face arrays instead of a `count` ([§6.15](statistics/transports.md)), a `field_excursions` item
the int64 `intervals` ([§6.20](statistics/field_excursions.md)). The `along_path` item ([§6.10](statistics/per_particle.md))
keeps no dense array, only a table with one row per particle, and the end record
([§6.12](statistics/per_particle.md)) adds per-particle columns to the `_set` table.

**Dims and coordinates.** The dims are named after the `by` keys. `cell` carries
`cell_lon` and `cell_lat` (the centres, lon-lat grid) or `pixel` (the NEST id,
HEALPix grid); `label` carries `label` and, for boxes and polygons, `label_name`;
`depth` carries the bin edges `depth_lo` and `depth_hi` (metres, positive down);
`window` carries the window keys of [§3](statistics/clock_and_status.md) (`YYYYMMDD`, `YYYYMM` or the fixed-window
index `k`) with their bounds `window_start` and `window_end` (seconds on the clock
axis); `age` carries the bin edges `age_lo_days` and `age_hi_days`; `cohort`
carries the columns of the cohort table. In `counts`, `failures` and `snapshots`
a `label` key gives the two dims `layer` and `label` (no coordinate on `layer`),
and `outside` gains the dim `layer` (a `snapshots` item's other dims: [§6.1](statistics/snapshots.md)); in
`crossings` and `horizon_crossings` every `by` key is one dim of its own name (a
horizon's area uses one layer, so there is no `layer` dim) and `outside` is a
scalar. An item with a `window` key carries the
attribute `window_definition` (the definition's name and kind and, for fixed
windows, the origin in seconds and the width in days): the reader rebuilds the
windows from it for `steps_in_window` ([§9](statistics/reading.md)), and a `jobs` merge compares the
origins.

**`counts`** — particle-steps (or particle-samples with `every_steps > 1`): every
counted particle adds 1 at the end of every counted step, binned at its
post-step position and the step end (cell or label, depth, window, cohort, age).
Attributes: `status` (`"alive"`, `"alive_and_beached"`, or a list of names),
`every_steps`, `sample_phase` (with `every_steps > 1`),
`min_follow_up_days`, `last_counted_g`, `measure` (`"particle-steps"` or
`"particle-samples"`).

**`failures`** — status changes, one count per transition (`measure =
"transitions"`): strandings, exits, and also every arrival at the bed or at the
surface, so a map of where particles settled is this item ([§6.21](statistics/per_particle.md)). It has the extra dim `transition` (`alive_to_beached`,
`alive_to_outside`, `beached_to_alive`, in a run with `time.max_age_days`
also `alive_to_expired` and `beached_to_expired`, and in a run whose modules
declare `surfaced`, `settled` or `retired` also the module transitions of [§4](statistics/clock_and_status.md),
such as `alive_to_settled`)
and, when the run tracks failure reasons
(`mode.track_failure_reason`), the dim `reason`: the run's declared `StatusReason` / `FailureReason` codes in code order, `0 … 4` in every run whose modules declare no other reason, `0 1 2 3 4 7` with `modules.bgc_traits` and `retire_below` (`MORTALITY`), `0 1 2 3 4 5` in a pure-ice run (`ICE_ABSENT`), `0 1 2 3 4 5 9` in a pure-ice run with `landfast: true` (`ICE_ABSENT` and `LANDFAST`), `0 1 2 3 4 11` in a two-state sea-ice run (`FROZEN_IN`), `0 1 2 3 4 9 11` in a two-state run with `landfast: true`, or `0 1 2 3 4 6 10 12` in an iceberg run (`MELTED`, `GROUNDED`, `ICEBERG`). The coordinate holds codes, not indices: a reason is binned at the position of its code in the coordinate. Stores whose `reason` coordinates differ are not merged.
Binned at the post-step position and the step end ([section 4](statistics/clock_and_status.md)). In a run with physics modules on a
C-grid, particles pushed onto or across land or starting on land also count under
`alive_to_outside` with reason `OUT_OF_BOUNDS` (`cgrid_modules.md` section 3, `beaching.md` section 7).

**`crossings`** — one count per crossing of a line ([§5.4](statistics/places.md)), binned by `line`,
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
  item in the step), `direction`, `lon`, `lat`, `z`. With `log_properties` ([§6.3](statistics/quantities_and_sums.md))
  the rows gain float64 `prop_<name>` columns interpolated to `(g, frac)`.
- `first_of_set: true` — the first line of the item each particle reaches, as four
  table columns and the dense array `first_hit` ([§6.17](statistics/transports.md)).

**`horizon_crossings`** — one count per crossing of the horizon ([§5.5](statistics/places.md)), binned by
the area `label`, `direction`, window, cohort and age. With `log: true` it writes
one row per crossing (`particle`, `g`, `frac`, `ordinal` = 0, `direction`, `lon`,
`lat`, `z`, plus any `prop_<name>` columns from `log_properties`).

**`snapshots`** — where the particles are at given ages: each particle is counted
once for each age in `ages_days`, at the step its age reaches that age ([§6.1](statistics/snapshots.md)).
`measure = "particles at age"`. With `per_particle: true` it also keeps the
position of every particle at each age ([§6.11](statistics/snapshots.md)).

**`sums`** — fixed-point integer sums and products of sampled quantities (`u`,
`v`, `w`, `z`, `age`, `u_eddy`, `v_eddy`, and scalars of `statistics.variables`
and `statistics.derived`) at sampled step ends, or of their changes over each
step (`delta_<name>`), giving exact means, second moments, covariances and eddy
kinetic energy ([§6.4](statistics/quantities_and_sums.md)). `measure = "particle-step sums"`.

**`field_events`** — crossings of level sets of a static lon-lat field with
excursion offsets and minimum-duration holds decided inside the run, plus an
optional exploratory crossing stream ([§6.5](statistics/field_events.md)); optionally the instants of each hold
row (`log_instants`), sums of the property changes of the confirmed events
(`change_sums`) and holds that count only the events that change the side a
particle calls home (`hold: home`). `measure = "hold events at the pass"`
(or `"level-set crossings stream"` for a stream-only item).

**`field_excursions`** — every interval a particle spends on one side of a level
of a static lon-lat field, counted by its duration and the largest configured
offset it passed, by how it began and how it ended ([§6.20](statistics/field_excursions.md)). `measure = "intervals
by duration and largest offset passed"`.

**`regions`** — entries, first entries, exits, completed stays, open stays, an
optional per-particle summary table and optional event rows for labelled regions
([§6.6](statistics/regions.md)). `measure = "region events at step ends"`.

**`age_moments`** — fixed-point moments of displacement, cross-field and
along-field coordinates, release and end velocities and Davis velocity–displacement
cross-products at listed particle ages ([§6.7](statistics/age_moments.md)). `measure = "particles at age"`.

**`budget`** — every particle of the run at every sampled step end by its status
(`not_released`, `alive`, `beached`, `outside`, `expired` in a run with
`time.max_age_days`, and each declared module status `surfaced`, `settled`,
`retired`), per window and optionally by
cohort, class and group ([§6.9](statistics/per_particle.md)). `measure = "particles at sampled step ends"`.

**`along_path`** — one table row per particle: path length, extremes of sampled
quantities, exposure in labelled regions with decay, and contact with the surface or
the mixed layer ([§6.10](statistics/per_particle.md)). `measure = "per-particle accumulators"`.

**`pair_separation`** — the separation of pairs of particles formed from the sixth
seed column (`statistics.pairs`): a histogram and fixed-point moments of the
separation at listed ages, and the first crossings of separation scales with their
exit times for the finite-size Lyapunov exponent ([§6.14](statistics/pairs.md)). `measure = "pairs"`.

**`face_transports`** — signed crossings of the faces of a lon-lat grid (`east`,
`north` and the depth faces `down`), optionally on a vertical axis of depth or of
a sampled scalar; with weights from seeds weighted by transport, the volume
transport of the trajectories through every face, from which the divergence and
the barotropic and overturning streamfunctions follow after the run ([§6.15](statistics/transports.md),
[§6.16](statistics/transports.md)). `measure = "signed face crossings"`.
