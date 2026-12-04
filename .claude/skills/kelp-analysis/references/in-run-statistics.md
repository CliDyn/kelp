# Reading a statistics store (in-run statistics)

Read when a run had a `statistics:` section and the numbers come from its statistics
store (`<trajectory stem>_stats.zarr`, or a merged store) rather than from the
trajectory file. The checks of the skill still hold (status, release-relative time,
denominators, censoring); this file says where the store already carries them and
where it does not. Background: `docs/statistics.md`.

## Store or trajectories?

- **The store** when the statistic is one the run could accumulate at every step:
  presence by cell, depth and window (`counts`); section or horizon crossings by
  direction (`crossings`, `horizon_crossings`, optionally with `log_properties`
  interpolated to the event instant); strandings and resuspensions (`failures`); where
  the particles are at fixed ages after release (`snapshots`: +τ maps, endpoint maps,
  connectivity at an age); fixed-point binned means, moments, covariances and EKE
  (`sums`); crossings of static-field contours with minimum hold times and exploratory
  threshold streams (`field_events`); the same per release cohort and age, and with
  `weighted: true` the same summed over particle weights. It sees every step of every
  particle (a crossing between two records is counted, a stay shorter than the record
  interval too) and its accumulators are exact int64 integers, equal across shards,
  legs and thread counts.
- **The trajectories** for anything the run did not accumulate: a statistic decided
  after the run, a +τ map at an age no `snapshots` item lists, pair separations, a path
  shape, or a value sampled along full trajectories at records. With
  `statistics.trajectories: {every_nth: N}`
  only every N-th particle (global index) is in the file: a fraction from the thinned
  file is a sample of 1/N of the release, and the store has the full counts for the
  same run. The sample is by index, not by position: on a seed file written as a
  grid row by row, an N sharing a factor with the row length keeps stripes of the
  grid, so check the release map of the kept particles before treating them as an
  even sample.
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
tbl = res.table("_set")                            # end-of-store table (also crossings summary, field_events pending)
for blk in res.rows("section"):                    # unnamed row stream (crossings, horizon_crossings)
    ...                                            # blk carries derived "time" (+ "prop_<n>" when log_properties set)
for blk in res.rows("fronts", stream="holds"):     # named row streams on field_events: "holds", "values", "status"
    ...                                            # optional chunk_rows= controls block size (never splits a particle)
```

A store whose run was killed opens at its last complete generation; `res.attrs
["covered_steps"]` says how far it reaches — quote it as DATA THROUGH, PARTIAL until the
chain is finished and merged. `res.rows(item, stream=None, chunk_rows=...)` yields
canonical blocks of one stream at a time (`stream=None` for the unnamed stream of
`crossings` or `horizon_crossings`; `stream="holds"`, `"values"`, or `"status"` for
`field_events`), adding a derived `time` column (evaluated on each row's own job clock
in a jobs-merged store) and keeping `prop_<name>` columns (float64, physical flow sign)
when `log_properties` was set. `res.table(item)` returns the end-of-store table along
the item's row dim (`particle` for `_set` and `crossings`; `pending` for `field_events`),
carrying `last_covered_step` per row.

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
- **Particles at an age** (`snapshots`, `measure = "particles at age"`): one count per
  particle and age, not particle-steps, so no `steps_in_window`. For age `k` (and
  cohort `c`) the denominator is the row sum: `count` summed over its other dims +
  `outside` + `ended` summed over `end_state`; with cohorts, `no_cohort` holds the
  particles released outside every cohort bin. Particles released too late to reach
  the age are in none of them (censored): never divide by the number released.
  `ended` is the state AT the age (`beached`, `outside`): a particle beached then
  and resuspended later stays `beached` for that age. Connectivity at an age is
  `count[c, :, :, k]` of a `by: [cohort, label]` item over its row sum, `outside`
  and `ended` the absorbing columns (`docs/statistics.md` §6.1).
- **Weights** (items with `weighted: true`): the twins `weight`, `outside_weight`,
  `ended_weight`, `no_cohort_weight` (and on `sums` `n_weight`, `invalid_weight`,
  `beyond_weight`; on `field_events` `failed_weight`, `unresolved_weight`,
  `from_start_weight`, `<x>_outside_weight`) come decoded as float64, in the unit
  `ds[...].attrs.get("units")` (present only when `statistics.weights.units` was
  set; the quantum is the item attribute `weight_quantum`). `weight / count` is
  the mean weight of the counted particles in a bin; `weight / steps_in_window` the
  mean weight present per window. Exact integers (multiples of the quantum):
  `kelp.statistics.store.read_generation(path)["dense"][item]["weight"][0]` (each
  array comes as a pair `(array, dims)`). Weights
  can be negative: a sum near zero is not an empty bin; check `count` (or `n` on `sums`).
- **Fixed-point sums and covariances** (`sums`, `measure = "particle-step sums"`):
  validity is matched across ALL listed quantities of the item. At each sampled step
  end, an `ALIVE` particle whose bin is outside adds to `outside` regardless of
  validity; otherwise a non-finite quantity (or invalid reference) adds to `invalid`,
  a finite quantity beyond its bound adds to `beyond` (under `beyond_max: count`;
  `refuse` stops the run), and only a sample valid in every listed quantity adds 1 to
  `n` and its integer values to `sum_<q>` / `sum_<a>__<b>`. `open_statistics` keeps
  the int64 sums (`sum_*`, `wsum_*`) and adds float64 `mean_<q>`, `moment_<a>__<b>`,
  `cov_<a>__<b>` (denominator `n`, `NaN` where `n == 0`) and, when `weighted: true`,
  `wmean_<q>`, `wmoment_<a>__<b>`, `wcov_<a>__<b>` (computed from raw `n_weight`, so
  the weight quantum cancels; `NaN` where `n_weight == 0`). Always state `n` (and
  `invalid` / `beyond` / `outside` when non-zero) beside means; `rounding_term`
  (`quantum² / 12`) is stored in `ds.attrs`. `steps_in_window` and
  `steps_in_window_cohort` apply as for `counts`.
- **Level-set crossings with holds** (`field_events`, `measure = "hold events at the
  pass"`): every outcome is binned at the PASS instant and position (never at the
  confirmation step): `count` (confirmed), `failed`, `unresolved` (dim `cause`: `gap`,
  `beached`, `outside`), and `from_start` (passes in an interval begun by `release`,
  `after_gap`, or `resuspended` — never counted as crossings), each with its own
  `*_outside` array so every outcome balances on its own (and weight twins when
  `weighted: true`; `label_per_entry: true` reads entry `k` from layer `k` and omits the
  `layer` dim). Two hold rules decide whether a candidate pass of offset `D` confirms:
  - `hold: side` (default; `candidate: first`): stays on that side of level `k` for
    `elapsed >= T_steps`; returning across level `k` before `T` fails the hold
    (re-entering the band between level `k` and `levels[k] ± D` without crossing the
    level does not).
  - `hold: offset` (requires `offset > 0`): stays beyond `levels[k] ± D` for
    `elapsed >= T_steps`; returning across the offset before `T` fails it. With
    `candidate: first` (default) only the interval's first pass is tested; with
    `candidate: any` a failed pass frees the interval to test a later pass.
  - **Pending passes are NOT final:** passes still waiting for their `T`-day hold at
    the store's last covered step are NOT in `count`, `failed`, or `unresolved` — they
    sit in `res.table(item)` (row dim `pending`, with `last_covered_step`). The last
    `T` days of a store are censored and not final; quote the pending count from
    `res.table(item)` (or drop the final `T` days) before reporting windowed rates.
- **Age bins** are relative to each particle's release; the instants of bin `k` of a
  cohort are `age_interval_start` / `age_interval_end` (dims `cohort`, `age`). Calendar
  days from cohort and age are exact only for releases at a calendar midnight, daily
  age bins and a forward run: `res.calendar_day(item)` gives them then and refuses
  otherwise. Calendar-day totals need a `window` axis in the item's `by` (here
  `region_month` gives calendar months directly).

## Net and gross crossing counts

- A crossings item counts each crossing with its `direction` (0 or 1, in physical
  time). The net count is `count.sel(direction=0) − count.sel(direction=1)`; the
  per-particle summary (`per_particle: true`) carries `count` (both directions) and
  `net` per particle and line, so `(count + net) / 2` crossed in direction 0,
  `(count − net) / 2` in direction 1, and the parity `count % 2`; on a line that
  cannot be passed around (coast to coast, closed) an odd count means the particle
  ended on the other side, on a line with free ends it need not.
- **With diffusion, report net counts.** A random walk near a line or a horizon
  crosses it again and again; the gross counts (summed over directions, the
  per-particle `count`, the event rows, gross horizon crossings) grow by roughly √2
  per halving of `dt`, so they are not a property of the flow. Net counts, the first
  and last crossing and the parity are stable. A gross count from a diffusive run is
  quoted with its `dt` and called a step-dependent number, never a transport.

## Post-run analysis helpers (`kelp.statistics.analysis`)

Optional post-processing module (never imported by a tracking run); operates on a
`StatisticsResult` from `open_statistics` (or on store paths for `compare_statistics`):

- **`eke(res, item, about="reference" | "lagrangian_mean")`** — float64
  `xarray.DataArray` (`units = "m2 s-2"`) from a `sums` item using each component's
  own quantum (`about="reference"` uses `sum_u_eddy__u_eddy` and `sum_v_eddy__v_eddy`;
  `about="lagrangian_mean"` uses `cov_u__u` and `cov_v__v`). Denominator `n`; `NaN`
  where `n == 0`.
- **`compare_statistics(paths, names=None, *, items=None)`** — opens each store,
  verifies that statistics definitions and file-input SHA-256 provenances agree
  (ignoring paths, `output_path`, `max_memory_gb`, `trajectories`, `job`, `headroom`,
  `pending_capacity`), allows mixing store formats 1 and 2 (stacking shared items, or
  refusing missing items when formats match or `items` is given), and stacks aligned
  datasets along `run` (outer join, `NaN` where a run has no bin).
- **Exploratory stream helpers** (require a `field_events` item run with `stream`
  enabled; when `stream.sample < 1`, results cover the hash-sampled particles ONLY —
  state the sample fraction in every table and caption; in a jobs-merged store every
  helper groups tracks by `(job, particle)` and censors each track at its own job's
  `covered_steps[1] + rebase`):
  - `field_intervals(res, item, level, field=0)` — reconstructs per-level intervals
    (`begin_*`, `end_*`, `side`) and CSR `passes`/`returns` per streamed offset; open
    intervals end with `end_kind == "open"` at `(S + 1, 0.0)`.
  - `dt_crossings(res, item, offset, hold_days, level=None, hold="side",
    candidate="first", field=None)` — applies any `(offset, hold_days, hold,
    candidate)` rule to a streamed offset, returning `confirmed`, `failed`,
    `unresolved` (with `cause`), `from_start`, and `pending` (equals in-run `count`
    for any configured hold).
  - `excursions(res, item, level, home="release", field=0)` — intervals on the side
    opposite `home` (`"release"`, `-1`, or `1`) with `duration_s`, `max_offset`
    (largest streamed offset passed), and right-censoring flag
    `censored = (end_kind != "crossing")`.
  - `survival(durations, censored)` — Kaplan–Meier product-limit survival curve
    (`time`, `survival`, `at_risk`, `events`, `censored_fraction`).

## Censoring

- A store knows nothing after its last covered step. The end-of-store tables — the
  crossing summaries of `per_particle: true` (row dim `particle`) and the pending
  passes of `field_events` (row dim `pending`) — hold the state at that step: a
  particle without a crossing there may cross later, and a pending pass within the
  last `T` days has not yet confirmed or failed (censored, not "never crosses" and not
  "confirmed"). `table(item)` carries `last_covered_step` per row; in a crossings
  summary an entry is missing exactly when `count == 0` (`valid`), never marked by a
  value of `first_g`.
- An age statistic needs the same follow-up horizon for every counted step: either
  `min_follow_up_days` in the item (steps whose end leaves less than that to the planned
  end are not counted; `last_counted_g`), or drop the cohorts whose age range the run
  did not cover, as for trajectories.

## Merged stores

- Merge legs first, then shards, then jobs (`utils/concat_statistics.py --kind legs |
  shards | jobs`); a store of one shard alone describes only its particles. All inputs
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
  `--kind jobs`.
- Stores of runs with weights carry a `weights` record: a `legs` merge needs it
  equal, a `shards` / `jobs` merge only the same quantum and units. The shards digest
  depends on how shards were grouped: merge every leg's shards the same way, or the
  `legs` merge is refused on `weights.sha256`.
- In a `jobs` store particles are keyed by **(job, particle)** — the same particle
  index in two jobs is two particles — and every table row is censored at the last
  covered step of its own job. Event rows carry `job` (with every non-negative step
  column — `g`, and `at_g` on `field_events` `holds` rows — rebased onto the common
  grid); their derived `time` is their own job's clock. A count over all jobs is on
  the common step grid of the first job in run order.
- The window axis holds the windows the store covered (for counts: those with at least
  one counted step end), not every window that could be named: reindex to the full
  calendar before plotting a time series, and keep a window that is not on the axis
  missing, not zero — the run did not count there.
