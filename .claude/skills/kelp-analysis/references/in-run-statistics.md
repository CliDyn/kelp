# Reading a statistics store (in-run statistics)

Read when a run had a `statistics:` section and the numbers come from its statistics
store (`<trajectory stem>_stats.zarr`, or a merged store) rather than from the
trajectory file. The checks of the skill still hold (status, release-relative time,
denominators, censoring); this file says where the store already carries them and
where it does not. Background: `docs/statistics.md`.

| Question | Page |
|---|---|
| Is the number in the store or only in the trajectories; opening it, rows and tables; censoring; merged stores | this page |
| What do I divide by: maps per window or cohort, particles at an age (`snapshots`, `age_moments`), budget by status, per-particle tables, weights, means and covariances (`sums`), changes per step, `field_events` with holds, `regions` | [store-denominators.md](store-denominators.md) |
| Net and gross crossings, the first line reached, transports and streamfunctions, particle pairs and FSLE, excursions, band labels, runs with a maximum age | [store-items.md](store-items.md) |
| Functions for survival, stays, transit times, connectivity, dispersion, diffusivity, FTLE, eddy kinetic energy, sampling error, groups for a second pass | [store-helpers.md](store-helpers.md) |

## Store or trajectories?

- **The store** when the statistic is one the run could accumulate at every step:
  presence by cell, depth and window (`counts`); section or horizon crossings by
  direction (`crossings`, `horizon_crossings`, optionally with `log_properties`
  interpolated to the event instant); strandings and resuspensions (`failures`); where
  the particles are at fixed ages after release (`snapshots`: +τ maps, endpoint maps,
  connectivity at an age); fixed-point binned means, moments, covariances and EKE
  (`sums`), also of the change of a scalar over each step (`delta_<name>`, e.g.
  diapycnal drift of a derived `sigma2`); crossings of static-field contours with
  minimum hold times, the instants and properties at each event's level crossing and
  decision, the property changes between them and the home rule, and exploratory
  threshold streams (`field_events`); the durations and largest offsets of every
  interval on one side of a level (`field_excursions`); labelled-region entries, exits, first entries,
  stays, per-particle tables and rows (`regions`); single-particle displacement,
  cross-field, velocity and Davis moments at listed ages (`age_moments`); particle
  counts by status over time (`budget`); relative dispersion, separation histograms,
  FSLE and exit times of seeded particle pairs (`pair_separation`); signed crossings of
  the faces of a lon-lat grid, with transport-weighted seeds the transport through every
  face and the streamfunctions from it (`face_transports`); the first of several section
  lines each particle reaches (`crossings` with `first_of_set`); the same per release cohort, age, first-pass
  particle group (`by: group`) or hash class (`by: class`), and with `weighted: true`
  the same summed over particle weights. Per particle, in end-of-store tables: the
  outcome (`statistics.end_record`), path length, extrema, exposure and surface contact
  (`along_path`), positions at listed ages (`snapshots` with `per_particle: true`), the
  first line reached (`crossings` with `first_of_set: true`). It
  sees every step of every particle (a crossing between two records is counted, a stay
  shorter than the record interval too); its accumulators are exact int64 integers and
  its per-particle float64 columns are bit-identical on one platform, both equal
  across shards, legs and thread counts.
- **The trajectories** for anything the run did not accumulate: a statistic decided
  after the run, a +τ map at an age no `snapshots` item lists, separations of particle
  pairs the seed file did not declare (or at ages and scales no `pair_separation` item
  lists), a path shape, an excursion offset or duration bin no `field_excursions` item
  lists, or a value sampled along full trajectories at records. With `statistics.trajectories:
  {every_nth: N}` only every N-th particle (global index) is in the file; with
  `{sample: p, seed: s}` each particle with probability `p`, chosen by a hash of the
  seed, the job and the global index (the file's `trajectory` holds those ids, not
  multiples of anything; their count is binomial around `p * P`, so divide by the
  number of ids in the file, never by `p * P`). A fraction from the thinned file is a
  sample of the release, and the store has the full counts for the same run.
  `every_nth` is by index, not by position: on a seed file written as a grid row by
  row, an N sharing a factor with the row length keeps stripes of the grid, so check
  the release map of the kept particles before treating them as an even sample; the
  hash sample has no stripes.
- Never mix the two in one ratio without saying so: the store counts at every step
  end, the file at the record steps.

```yaml
statistics:                      # a store this reference reads below
  age_bins:
    daily: {every_days: 1.0, max_days: 365.0}
  labels:
    regions:
      grid: g
      boxes:
        shelf: [-20.0, 0.0, 50.0, 60.0]
        basin: [-40.0, -20.0, 50.0, 60.0]
  grids:
    g: {healpix: 128, box: [-40.0, 0.0, 50.0, 60.0]}
  windows:
    month: {every: 1M}
  cohorts:
    by: [release_time]
  items:
    - name: region_age
      type: counts
      by: [label, cohort, age]
      labels: regions
      age_bins: daily
    - name: region_month
      type: counts
      by: [label, window]
      labels: regions
      window: month
```

## Open it

```python
from kelp.statistics import open_statistics

res = open_statistics("tracks_stats.zarr")       # the latest complete generation, checksums verified
print(res)                                         # covered steps, items, tables
ds = res.items["region_month"]                     # xarray Dataset: dense arrays, coordinates, attrs
print(ds.attrs["measure"])                         # e.g. particle-steps / particle-step sums / hold events at the pass
tbl = res.table("_set")                            # end-of-store table (also crossings, regions, field_events pending,
                                                   #   along_path items, snapshots positions, pair_separation pairs;
                                                   #   _set holds the end record)
for blk in res.rows("section"):                    # unnamed row stream (crossings, horizon_crossings, regions,
                                                   #   pair_separation with log: true)
    ...                                            # blk carries derived "time" (+ "prop_<n>" when log_properties set)
for blk in res.rows("fronts", stream="holds"):     # named row streams on field_events: "holds", "values", "status"
    ...                                            # optional chunk_rows= controls block size (never splits a particle)
                                                   # holds rows: + x_*, at_*, max_offset with log_instants,
                                                   #   + home_change (last) with a home hold
```

A store whose run was killed opens at its last complete generation; `res.attrs
["covered_steps"]` says how far it reaches — quote it as DATA THROUGH, PARTIAL until the
chain is finished (and, for a custom driver chain, its legs merged; a `kelp run --resume`
chain continues one store, so there is nothing to merge). `res.rows(item, stream=None, chunk_rows=...)` yields
canonical blocks of one stream at a time (`stream=None` for the unnamed stream of
`crossings`, `horizon_crossings`, `regions`, or `pair_separation` with `log: true` — its
passage rows `particle`, `partner`, `scale`, `g`, `frac`, `ordinal`, `tau_valid`;
`stream="holds"`, `"values"`, or
`"status"` for `field_events`), adding a derived `time` column (evaluated on each row's
own job clock in a jobs-merged store) and keeping `prop_<name>` columns (float64,
physical flow sign) when `log_properties` was set. Note that `regions` rows are ordered
`(particle, layer, region, g, ordinal)` — grouped by region, NOT chronological across
regions — so cross-region queries reorder by step end `n = g + int(frac)` (as
`transit_times` does). `res.table(item)` returns the end-of-store table along the item's
row dim (`particle` for `_set`, `crossings`, `along_path`, the positions of a `snapshots`
item with `per_particle: true` (`(particle, snapshot_age)`: `lon`, `lat`, `z` in 3-D,
`state` 0 `not_reached`, 1 `alive`, 2 `beached`, 3 `outside`, plus `expired`
with `time.max_age_days` and declared module statuses `surfaced`, `settled`,
`retired` in code order; read codes by name from the `position_states` attribute), and `regions` — open stays
`(particle, layer)` plus optional per-particle summary `(particle, region)`; `pending`
for `field_events`; `pair` for `pair_separation`: the global members `a`, `b` and each
pair's state at the last covered step, `k`, `last_g`, `last_frac`, `started`, `closed_n`,
`cause`), carrying `last_covered_step` per row. `open_statistics` also attaches
derived variables: `mean_*`/`moment_*`/`cov_*` (and weighted twins) on `sums`,
single-quantity `mean_*`/`wmean_*` on `age_moments`, `open_stays` on `regions`, and
`mean_d` on `pair_separation` with `moments: true`, and `change_mean_<p>`,
`change_moment_<a>__<b>`, `change_cov_<a>__<b>` (weighted `change_wmean_*` ...) on a
`field_events` item with `change_sums`. A derived scalar (`statistics.derived`, e.g.
`sigma2`) carries the units `kg m-3` in its columns and attributes; it uses
potential temperature and practical salinity via Reference Salinity under
`data.ts_convention: eos80` (default) or Conservative Temperature and Absolute
Salinity directly under `teos10` (recorded in the compatibility record under
`statistics.derived.<name>.ts_convention` when `teos10`).

## Censoring

- A store knows nothing after its last covered step. The end-of-store tables — the
  crossing summaries of `per_particle: true` (row dim `particle`), the open-stay and
  optional per-particle tables of `regions` (row dim `particle`), the end record in
  `_set`, `along_path`, the positions of `snapshots` (`state == 0`: the age not reached
  yet), and the pending passes of `field_events` (row dim `pending`) — hold the state
  at that step (the open intervals of `field_excursions` are only counted, in the
  generation line): a
  particle without a crossing, entry or first hit (`first_hit_line == -1`) there may
  cross/enter later, an open region stay
  has not ended yet, and a pending pass within the last `T` days has not yet confirmed
  or failed (all right-censored, never "never crosses" or "completed"). `table(item)`
  carries `last_covered_step` per row; in a crossings summary an entry is missing
  exactly when `count == 0` (`valid`), and in a regions table exactly when `entries == 0`
  (`-1` in step/source/cause columns). In `first_stay_survival` and `stays`, stays
  ended by `beached` or `outside` are right-censored alongside open stays (only cause
  `left` is an uncensored exit event).
- An age statistic needs the same follow-up horizon for every counted step: either
  `min_follow_up_days` in the item (steps whose end leaves less than that to the planned
  end are not counted; `last_counted_g`), or drop the cohorts whose age range the run
  did not cover, as for trajectories.

## Merged stores

- Merge legs first, then shards, then jobs (`utils/concat_statistics.py --kind legs |
  shards | jobs`; a run resumed with `kelp run --resume` is already one store per shard,
  so it starts at `--kind shards`); a store of one shard alone describes only its particles. All inputs
  of one merge must share one store format (`kelp_statistics_format`: 1 or 2), and the
  merged store keeps it (`compare_statistics` can compare format-1 and format-2 stores
  side by side).
- Event rows merge in bounded memory using particle-range passes controlled by
  `--chunk-rows N` (default `4_000_000`; output is independent of it). On stores with
  tens of millions of event rows (e.g. `field_events` hold rows or streams), raising
  `--chunk-rows` reduces how many times raw one-chunk parts are re-read (roughly
  `2 * rows / chunk_rows` on raw stores, ~`1 + 2_000_000 / chunk_rows` on merged
  stores).
- For `field_events` with `holds`, each leg resolves windows with a look-back of
  `ceil(max T_steps)` before its first step so a pass made in one leg and confirmed in
  the next lands in the pass window when legs are added; the `pending` end-of-store
  table takes the last leg for `--kind legs` and concatenates for `--kind shards` and
  `--kind jobs` (its `g` and, with `log_instants`, `x_g` rebased in a jobs merge).
  Similarly, `regions` end-of-store tables (open stays and optional
  per-particle summary), the `_set` table with the end record and the release columns,
  `along_path` tables, `snapshots` positions and the first-hit columns of `crossings` with
  `first_of_set` take the last leg for `--kind legs` and
  concatenate for `--kind shards` and `--kind jobs` (float columns are concatenated,
  never added), rebasing every non-negative `*_n` step column (`end_n`, `release_n`,
  the contact and extremum steps) onto the common grid while keeping `-1` ("none")
  unchanged (`first_hit_g` too); `budget` and `by: class` arrays add; `age_moments`,
  `face_transports` and `first_hit` dense arrays add across legs, shards and jobs (the face
  arrays of a jobs merge on the union of the jobs' windows). With `statistics.groups`, every input of a merge must
  share the same groups provenance and `group` coordinate. `field_excursions`,
  `change_*`, `returned*` and `delta_*` sums add like any dense array.
- A `jobs` merge accepts jobs with different `time.max_age_days` when every job sets
  it (e.g. one release per job, each closed at its own age); one job with and one
  without the key are refused, and `legs` / `shards` merges need it equal. A groups
  file written from such a merged store serves the second pass of every job.
- Stores of runs with weights carry a `weights` record: a `legs` merge needs it
  equal, a `shards` / `jobs` merge only the same quantum and units. The shards digest
  depends on how shards were grouped: merge every leg's shards the same way, or the
  `legs` merge is refused on `weights.sha256`.
- In a `jobs` store particles are keyed by **(job, particle)** — the same particle
  index in two jobs is two particles — and every table row is censored at the last
  covered step of its own job. Event rows carry `job` (with every non-negative step
  column — `g`, and `at_g` and `x_g` on `field_events` `holds` rows — rebased onto the
  common grid); their derived `time` is their own job's clock. A count over all jobs is on
  the common step grid of the first job in run order.
- The window axis holds the windows the store covered (for counts: those with at least
  one counted step end), not every window that could be named: reindex to the full
  calendar before plotting a time series, and keep a window that is not on the axis
  missing, not zero — the run did not count there.
