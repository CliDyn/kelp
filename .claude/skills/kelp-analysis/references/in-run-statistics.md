# Reading a statistics store (in-run statistics)

Read when a run had a `statistics:` section and the numbers come from its statistics
store (`<trajectory stem>_stats.zarr`, or a merged store) rather than from the
trajectory file. The checks of the skill still hold (status, release-relative time,
denominators, censoring); this file says where the store already carries them and
where it does not. Background: `docs/statistics.md`.

## Store or trajectories?

- **The store** when the statistic is a count the run could make at every step:
  presence by cell, depth and window; section or horizon crossings by direction;
  strandings and resuspensions; the same per release cohort and age. It sees every
  step of every particle (a crossing between two records is counted, a stay
  shorter than the record interval too) and its counts are exact integers, equal
  across shards, legs and thread counts.
- **The trajectories** for anything the run did not count: a statistic decided after
  the run, a +τ snapshot map, pair separations, a path shape, a value sampled at
  records. With `statistics.trajectories: {every_nth: N}` only every N-th particle
  (global index) is in the file: a fraction from the thinned file is a sample of
  1/N of the release, and the store has the full counts for the same run.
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
ds = res.items["region_month"]                     # xarray Dataset: count, outside, coordinates
print(ds.attrs["measure"])                         # particle-steps / particle-samples / transitions
```

A store whose run was killed opens at its last complete generation; `res.attrs
["covered_steps"]` says how far it reaches — quote it as DATA THROUGH, PARTIAL until the
chain is finished and merged.

## Denominators (state one on every number)

- **Particle-steps per window.** `count` of a counts item is particle-steps: one
  particle at one step end. The mean number of particles per bin and window is
  `count / steps_in_window` (dim `window`): the covered step ends of each window that
  the item counts. A month the run covered only partly has fewer steps; dividing by the
  month's length instead biases it low.
- **Per cohort, from its release.** `steps_in_window_cohort` (dims `window`, `cohort`)
  counts the steps from each cohort's release on, so a cohort released mid-month is not
  diluted by the days before it existed. Use it for any per-cohort mean per window.
- **Particle-samples.** With `every_steps: N` the item counts only every N-th step end
  (`measure = "particle-samples"`, `sample_phase` in the attributes);
  `steps_in_window` then counts the sampled step ends, so `count / steps_in_window` is
  still the mean number of particles.
- **Born-only fractions** come from the cohort table and the `_set` table
  (`res.table("_set")`: particles and their cohorts): the number released per cohort is
  the denominator of a fraction of that cohort, as in the trajectory recipes.
- **`outside`** holds every contribution that fell outside the bins (outside the grid
  or box, no label, beyond the last depth or age bin): add it to the total before a
  fraction "of all particle-steps", or quote it.
- **Age bins** are relative to each particle's release; the instants of bin `k` of a
  cohort are `age_interval_start` / `age_interval_end` (dims `cohort`, `age`). Calendar
  days from cohort and age are exact only for releases at a calendar midnight, daily
  age bins and a forward run: `res.calendar_day(item)` gives them then and refuses
  otherwise. Calendar-day totals need a `window` axis in the item's `by` (here
  `region_month` gives calendar months directly).

## Censoring

- A store knows nothing after its last covered step. The per-particle tables (the
  crossing summaries of `per_particle: true`) are the state at that step: a particle
  without a crossing there may cross later — censored, not "never crosses".
  `table(item)` carries `last_covered_step` per row; in a crossings summary an entry is
  missing exactly when `count == 0` (`valid`), never marked by a value of `first_g`.
- An age statistic needs the same follow-up horizon for every counted step: either
  `min_follow_up_days` in the item (steps whose end leaves less than that to the planned
  end are not counted; `last_counted_g`), or drop the cohorts whose age range the run
  did not cover, as for trajectories.

## Merged stores

- Merge legs first, then shards, then jobs (`utils/concat_statistics.py --kind legs |
  shards | jobs`); a store of one shard alone describes only its particles.
- In a `jobs` store particles are keyed by **(job, particle)** — the same particle
  index in two jobs is two particles — and every table row is censored at the last
  covered step of its own job. Event rows carry `job`; their `time` is their own job's
  clock. A count over all jobs is on the common step grid of the first job in run order.
- The window axis holds the windows the store covered (for counts: those with at least
  one counted step end), not every window that could be named: reindex to the full
  calendar before plotting a time series, and keep a window that is not on the axis
  missing, not zero — the run did not count there.
