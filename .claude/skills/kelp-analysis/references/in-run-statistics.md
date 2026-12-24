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
  cohort `c`, and group `g` or class when `group` or `class` is in `by` — `outside` and
  `ended` carry those dims too) the denominator is the row sum: `count` summed over its other dims +
  `outside` + `ended` summed over `end_state`; with cohorts, `no_cohort` holds the
  particles released outside every cohort bin. Particles released too late to reach
  the age are in none of them (censored): never divide by the number released.
  `ended` is the state AT the age (`beached`, `outside`, `expired` in a run with
  `time.max_age_days`, plus any declared module status not in the item's `status`
  set): a particle beached then and resuspended later stays `beached`
  for that age. Connectivity at an age is
  `count[c, :, :, k]` of a `by: [cohort, label]` item over its row sum, `outside`
  and `ended` the absorbing columns (`docs/statistics/snapshots.md` §6.1; or
  `kelp.statistics.analysis.connectivity(res, item, kind="at_age")`).
- **Status budget** (`budget`): `count` has the dims of `by` plus `status`
  (`not_released`, `alive`, `beached`, `outside`, plus `expired` in a run with
  `time.max_age_days` and any declared module status `surfaced`, `settled`,
  `retired`; the status after the step). Every
  particle of the run, released or not, adds once per sampled step end, so for each
  window `count` summed over `status` and the other `by` dims, plus `no_cohort` (with
  `cohort` in `by`), is the number of particles times the sampled step ends of the
  window; step ends before a fixed window origin are in the scalar `outside`. A
  fraction alive per window is `count.sel(status="alive")` over that sum, never over
  the number released (the not-yet-released are in the sum).
- **Hash classes** (`by: class`, coordinate `0 … K−1`): every particle is in exactly one
  class, so the sum over `class` is the item without the split. A single class is a
  random 1/K of the particles: its counts are not a region or a cohort, only a
  replicate for `class_spread`.
- **Per-particle tables** (`res.table(item)`, one row per particle): a mean over rows
  divides by the rows counted, so state which rows (all, the ALIVE at the end, one
  cohort). Missing values are `NaN` in float columns and `-1` in step columns (`*_n`):
  an `along_path` extremum without any finite sample, a particle without contact, an
  end record that does not stand. Step columns are step ends `n` on the run's step grid
  (in a jobs-merged store rebased onto the common grid; with the release columns of a
  `per_particle` `snapshots` item the time after release is `(n − release_n) * dt`). The end
  record (`tables/_set`: `end_n`, `end_status` 0 `none` / 1 `beached` / 2 `outside`,
  then `expired` with `time.max_age_days` and `settled` / `retired` where declared
  by the run's modules; read codes by name from the `end_status_codes` attribute,
  `end_reason`, `end_lon`, `end_lat`, `end_z`, `resuspensions`) is the outcome that
  stands at the last covered step: a beached or settled particle that returns to a
  mobile status loses it again, `end_status == 0` means mobile (`alive` or
  `surfaced`) or never released at the end. `along_path` columns:
  `path_m` (horizontal, tangent plane), `path_vertical_m` (3-D), `min_<q>` / `max_<q>`
  with `min_n_<q>` / `max_n_<q>` (the first occurrence of a tie), `exposure_s`
  (`(particle, region, decay)`, seconds, `Σ exp(−λ·age_days)·dt` over the step ends
  inside; `decay_per_day = 0` is the time inside), `first_contact_n`,
  `last_contact_n`, `contact_entries`, `steps_in_layer`. First and last follow the
  run's order: in a backward run the last contact with the surface in physical time is
  `first_contact_n`.
- **Weights** (items with `weighted: true`): the twins `weight`, `outside_weight`,
  `ended_weight`, `no_cohort_weight` (and on `sums` `n_weight`, `invalid_weight`,
  `beyond_weight`; on `field_events` `failed_weight`, `unresolved_weight`,
  `from_start_weight`, `returned_weight`, `change_n_weight` and the other `change_*`
  twins, `<x>_outside_weight`; on `field_excursions` `intervals_weight`,
  `intervals_outside_weight`; on `regions` `entries_weight`,
  `first_entries_weight`, `exits_weight`, `stays_weight` and their `*_outside_weight`
  twins; on `age_moments` `n_*_weight`, `invalid_*_weight`, `beyond_*_weight`,
  `no_field_weight`, plus `wsum_*`) come decoded as float64, in the unit
  `ds[...].attrs.get("units")` (present only when `statistics.weights.units` was
  set; the quantum is the item attribute `weight_quantum`, and for dynamic
  weights `weight_property` and `weight_max` are also recorded on the item).
  `weight / count` is the mean weight of the counted particles in a bin;
  `weight / steps_in_window` the mean weight present per window. Exact integers
  (multiples of the quantum):
  `kelp.statistics.store.read_generation(path)["dense"][item]["weight"][0]` (each
  array comes as a pair `(array, dims)`). Weights can be negative or zero (for
  dynamic weights, `q = 0` after underflow is accepted): a sum near zero is not
  an empty bin; check `count` (or `n` on `sums`). With dynamic weights
  (`statistics.weights.property`, e.g. `bgc_n` from `modules.bgc_traits`), each
  item books each particle's **post-step** `q_p = rint(value / quantum)` from
  the float64 state (a `float32` trajectory record of `bgc_n` under
  `numerics.output_float32: true` is rounded and is not the exact weight summed
  by the store); on a weighted `budget` with `bgc_traits`, removed individuals
  equal `sum(q_setup) - sum_status(weight)` exactly in int64. Dynamic weights
  are not allowed on `regions`, `field_events`, or `field_excursions`.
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
  (`quantum² / 12`, or `quantum² / 6` for a `delta_<name>` quantity, the difference
  of two rounded ends; recorded, never subtracted) is stored in `ds.attrs`.
  `steps_in_window` and `steps_in_window_cohort` apply as for `counts`.
- **Drift sums** (`delta_<name>` quantities of `sums`): `mean_delta_<name>` is the
  mean change of `<name>` over ONE step, in its units per step (divide by `dt` for a
  rate, whatever `every_steps` is), over the steps that start and end ALIVE, binned
  by the step end; the steps of a stranding, a resuspension, an exit and expiry are
  in none of `n`, `invalid`, `beyond`, `outside`, so a delta item counts fewer
  particle-steps than a plain `sums` item over the same bins. With `every_steps: 1`
  the sum over a track's steps telescopes to the change from its first to its last
  ALIVE end of an unbroken stretch; with `every_steps > 1` only every N-th step is
  summed, so the sum is not a total drift.
- **Level-set crossings with holds** (`field_events`, `measure = "hold events at the
  pass"`): every outcome is binned at the PASS instant and position (never at the
  confirmation step): `count` (confirmed), `failed`, `unresolved` (dim `cause`: `gap`,
  `beached`, `outside`, and `expired` with `time.max_age_days`), and `from_start` (passes in an interval begun by `release`,
  `after_gap`, or `resuspended` — never counted as crossings), each with its own
  `*_outside` array so every outcome balances on its own (and weight twins when
  `weighted: true`; `label_per_entry: true` reads entry `k` from layer `k` and omits the
  `layer` dim). Three hold rules decide whether a candidate pass of offset `D` confirms:
  - `hold: side` (default; `candidate: first`): stays on that side of level `k` for
    `elapsed >= T_steps`; returning across level `k` before `T` fails the hold
    (re-entering the band between level `k` and `levels[k] ± D` without crossing the
    level does not).
  - `hold: offset` (requires `offset > 0`): stays beyond `levels[k] ± D` for
    `elapsed >= T_steps`; returning across the offset before `T` fails it. With
    `candidate: first` (default) only the interval's first pass is tested; with
    `candidate: any` a failed pass frees the interval to test a later pass.
  - `hold: home` (decides as `hold: side`): a confirmed event counts in `count` only
    when its interval lies on the side other than the particle's home (the side at
    its first finite value, never reset, moved by every kept event); the others are
    in `returned` (and `returned_outside`). For a home hold beside a side hold of the
    same offset and days, `count(home) + returned(home) == count(side)` per bin, and
    `failed`, `unresolved`, `from_start` agree. Rows of the `holds` stream then carry
    `home_change` (int8, last column): 1 kept, 0 returned or unresolved, −1 rows of
    other holds; a home hold with `log: true` gives both definitions from one log.
  - **`log_instants`**: each hold row also carries the level crossing that began its
    interval (`x_g`, `x_frac`, `x_lon`, `x_lat`, `x_z`, `x_prop_<p>`), the decision
    (`at_g`, `at_frac` as before, now with `at_lon`, `at_lat`, `at_z`, `at_prop_<p>`)
    and `max_offset`, the largest `|F − level|` from the crossing to the decision
    (at least the hold's offset for a confirmed row). The time from the crossing to
    the decision is `((at_g − x_g) + (at_frac − x_frac)) × dt`; the pending table
    gains the crossing columns and `max_offset` so far. Columns of one instant are
    equal bit for bit (`x_*` equal the pass columns for `offset: 0`, `at_*` equal
    them for `days: 0`).
  - **`change_sums`** (`change_n`, `change_invalid`, `change_beyond`,
    `change_outside`, `change_sum_<p>`, `change_sum_<a>__<b>`, decoded
    `change_mean_<p>`, `change_cov_<a>__<b>`): the change of each property (and `z`
    in 3-D) from the interval's level crossing to the decision of every event that
    adds to `count` (logged hold or not), binned at the pass by `change_sums.by`.
    With `change_sums.by` equal to the item's `by`, `change_n + change_invalid +
    change_beyond == count` per bin: quote `change_n` beside every mean change, and
    the attribute `change_quantities` for the quanta.
  - **Pending passes are NOT final:** passes still waiting for their `T`-day hold at
    the store's last covered step are NOT in `count`, `failed`, or `unresolved` — they
    sit in `res.table(item)` (row dim `pending`, with `last_covered_step`). The last
    `T` days of a store are censored and not final; quote the pending count from
    `res.table(item)` (or drop the final `T` days) before reporting windowed rates.
    When every particle's expiry step lies inside the run (`time.max_age_days`,
    below), the pending table is empty: every pass is decided.
- **Labelled regions** (`regions`, `measure = "region events at step ends"`):
  regions are `(layer, label)` pairs (`region = layer * n_labels + label`, coordinates
  `region_layer`, `region_label`, `region_name`); `BEACHED` and `OUTSIDE` particles
  are in no region. An entry by release occurs at `(r, 0.0)` (step end `n = r`,
  source `released_inside`); every other entry and every exit occurs at `(g, 1.0)`
  (step end `n = g + 1`; sources `0..S-1`, `none`, `resuspended`; causes `left`,
  `beached`, `outside`, and `expired` with `time.max_age_days`). `stays` is binned at the EXIT instant by duration
  `(n_exit - n_entry) * dt`; `first_entries` counts a particle's first entry into each
  region (or first entry within `first_entry_ages_days: [lo, hi)`). Each dense array
  carries its own `*_outside` array (dim `region`). Because the release instant is not
  a step end, a stay begun by release has `steps_inside = (n_exit - n_entry) - 1` in
  the per-particle table. **Open stays are right-censored and NOT in `exits` or
  `stays`:** `open_statistics` attaches `open_stays` (`(region,)` or `(region, cohort)`,
  counting `cohort >= 0` only) from the open-stay table — quote `open_stays` beside
  `exits`/`stays`, and use `first_stay_survival` or `stays` rather than averaging
  completed stays alone. In a backward run, `entry` and `exit` follow step order (so an
  entry is water leaving the region in physical time; see `ds.attrs["entry_sense"]`).
- **Moments at listed ages** (`age_moments`, `measure = "particles at age"`):
  one sample per particle per listed age `tau_k` (`moment_age`, coordinate `ages_days`;
  no `steps_in_window`). Strict eligibility gives the denominator identity at every
  age `k`: `no_cohort[k]` (if `cohort` in `by`) + `no_field[k]` (if `field_index` in
  `by`, particles with no finite `across` entry at release, `k0 == -1`) +
  `ended[k, :, <by>]` (`beached` or `outside` AT age `k`; a particle beached at an
  earlier age and resuspended by a later one is in `ended` at the earlier age and in
  the blocks at the later age) + `n_<block> + invalid_<block> + beyond_<block>` for
  each enabled block (`disp`, `field`, `vel`, `davis`). Late-released particles that
  never reach age `k` are in none of them (censored). Each block keeps its own
  matched-validity denominator (`n_davis` requires both displacement and velocity valid
  and has its own marginal sums `sum_davis_*`). `open_statistics` adds single-quantity
  `mean_<sym>` / `wmean_<sym>`; full variances, covariances and diffusivities come from
  the helpers below (which form weighted moments from raw integer count twins so the
  weight quantum cancels). Quantization rounding `q² / 12` is not subtracted from
  variances (it cancels in finite-difference `diffusivity`). Displacements `(dx, dy)`
  are physical east/north metres from release (`displacement_convention`), in backward
  runs too.
- **Age bins** are relative to each particle's release; the instants of bin `k` of a
  cohort are `age_interval_start` / `age_interval_end` (dims `cohort`, `age`). Calendar
  days from cohort and age are exact only for releases at a calendar midnight, daily
  age bins and a forward run: `res.calendar_day(item)` gives them then and refuses
  otherwise. Calendar-day totals need a `window` axis in the item's `by` (here
  `region_month` gives calendar months directly).

## Runs with a maximum age (`time.max_age_days`)

The status 5 `expired` (a particle that reached its maximum age of `N` steps) is an
end state of its own in every item, and only in a run with the key; a store written
without it keeps its shapes, coordinates and attributes unchanged, so a reader that
indexes `end_state`, `cause` or `status` by NAME works on both. A particle moves exactly
`N` steps after its release and is ALIVE at age `N` (a `snapshots` or `age_moments` age
equal to `N` counts it at its position); it expires at the start of the next step, so
it is in `ended` "expired" from age `N + 1` on. The expiry step moves no particle, so
it adds no path length and no crossing. Where each item puts it:

- `failures`: two more transitions, `alive_to_expired` and `beached_to_expired` (the
  second when `beaching.resuspension` is other than `never`, or for a `LANDFAST`
  particle of `modules.sea_ice`), counted in the step
  after the last step of motion; a stranding in the last step of motion stays an
  `alive_to_beached`. In a sea-ice run (`modules.sea_ice`), `failures` appends
  `beached_to_retired` in `mode: pure` (ice melting under a beached or landfast
  particle) and `beached_to_surfaced` last in `mode: two_state` with
  `landfast: true` (a landfast particle released back into mobile sea ice); its
  `reason` coordinate holds the run's declared `StatusReason` codes in sorted
  order (`0 1 2 3 4 5` / `0 1 2 3 4 5 9` in pure mode; `0 1 2 3 4 11` /
  `0 1 2 3 4 9 11` in two-state mode — codes, not dense 0-based indices): select
  reasons by code (`ds.sel(reason=9)` for `LANDFAST`, `ds.sel(reason=11)` for
  `FROZEN_IN`), never by positional index (`isel(reason=9)`). Stores with
  different `reason` coordinates cannot be merged.
- `snapshots`: `ended` gains `expired`; `position_states` puts `expired` at code 4 (before any declared module statuses).
- `budget`: the `status` coordinate gains `expired`.
- The end record: `end_status` 3 (`expired`, before any declared `settled`/`retired` codes in `end_status_codes`), `end_n` the step end of the expiry step, the final
  position; a BEACHED particle that expires has its beached end replaced.
- `regions`: the exit cause `expired` (code 3 in the rows' `cause` / `first_cause`);
  `first_stay_survival` treats a stay ended by expiry as right-censored, like
  `beached` and `outside`, and returns `censored_expired` when the store's `cause`
  coordinate holds `expired` (the keys of older stores are unchanged).
- `field_events`: the unresolved cause `expired` and the status row kind `expired`; a
  hold still pending when its particle expires closes as unresolved `expired`, never
  as confirmed. `field_intervals` ends such an interval with `end_kind == "expired"`,
  `dt_crossings` reports it unresolved with cause `expired`, and `excursions` marks it
  censored.
- `field_excursions`: the `end` entry `expired`; such an interval includes the expiry
  step (one `dt`).
- `pair_separation`: the close cause `expired`; a pair closes as `outside` when
  either partner is outside, else as `expired` when either has expired, else as
  `beached`.
- `age_moments`: `ended` gains `expired`.

Denominators: the row sums above include `expired` (sum `ended` over all its
`end_state` entries; never pick the first two by position). An expired particle is
neither retained nor lost: quote it as its own row beside `beached` and `outside`.

**A store closed by expiry.** When every particle's expiry step `r + N` lies inside the
run (a run of one step more than the motion), the store holds no open state at its end:
the `field_events` pending table is empty, the `regions` open-stay table holds no open
stay, and `field_excursions` reports `open intervals 0`. Every hold is decided, every stay and
interval ended, so durations need no censoring by the store end; the ends by expiry
(`expired`) are then the right-censored part, cut by the chosen age, not by the data.
A store whose expiry steps fall outside the run keeps everything open, as without the
key: check the pending table and the generation line before treating counts as final.

## Particle pairs (`pair_separation`)

The item counts every pair of a cluster declared in the sixth seed column (`kelp-config`
`references/statistics.md`). Arrays: over `(pair_age, <by>)` `n` (open pairs with a valid
separation at the age), the fixed-point sums `sum_d`, `sum_d__d`, `sum_dx__dx`,
`sum_dy__dy`, `sum_dx__dy`, `beyond` and a decoded `mean_d` (with `moments: true`), `hist`
over `(pair_age, separation, <by>)` with `hist_outside` (separations outside the edges),
`invalid` (no finite separation), and
`closed` over `(pair_age, cause, <by>)`; over `(scale, <by>)` `reached`, `completed`,
`sum_tau` and, with `tau_bins_days`, `hist_tau` and `tau_outside`; `no_cohort` /
`no_cohort_reached` with `cohort` in `by`. `d` is the great-circle distance (111,120 m per
degree of arc), `dx`/`dy` east and north of the member with the larger index, at the mean
latitude, in metres; a backward run gives backward dispersion.

- **`relative_dispersion(res, item)`** (`moments: true`) — `n`, `closed` (summed over
  causes), `mean_d` (m), `mean_d2`, `mean_dx2`, `mean_dy2`, `mean_dxdy` (m²) per age;
  `NaN` where `n == 0`; the rounding term `q² / 12` is an attribute, never subtracted.
  Denominator: the pairs still open at that age. Pairs closed by beaching, leaving the
  domain or expiry, and pairs released too late to reach the age, are out of `n`: quote
  `closed` beside every mean, and the share `closed / (n + closed)`.
- **`fsle(res, item, estimator="mean_tau")`** (`scales_km`) — `ratio` of consecutive
  scales, `reached`, `completed`, `censored = reached − completed`, `mean_tau_s`,
  `fsle_per_s = ln(ratio) / mean_tau_s` over `(scale, <by>)`;
  `estimator="mean_inverse_tau"` (needs `log: true`) averages `1 / tau` over the passage
  rows (`scale` only, `zero_tau` counted apart). Both average completed intervals only, so
  the rate leans fast when `censored` is not small against `completed`: print both counts
  with every FSLE value.
- **`exit_times(res, item)`** (`scales_km` and `log: true`) — per pair and completed
  interval `job`, `particle`, `partner`, `scale` (the lower scale), `tau_s`; intervals that
  started at scales already exceeded at release are not returned; the same censoring bias.
- A pair closes for good when either member stops being ALIVE (cause `outside`, else
  `expired`, else `beached`); scales at or below the release separation count as passed at
  release and start no interval, so seed pairs below the smallest scale.

## Derived band labels (`labels` with `derived`)

An item over a derived band label counts each particle by the band or side its
interpolated field value falls in, evaluated at its position; it is not bit-identical to
the same item over a precomputed band raster (a raster classifies grid cells). The
denominators differ too: `counts` skips a particle outside the band (`-1`) instead of
counting it in `outside`, so a band count over the released particles needs the
out-of-band number from another item (a `budget` or an undivided `counts`); `snapshots` and
`failures` put out-of-band particles in `outside`, so their row sums stay the denominator.
The store stamps `derived_label_sha256` per item (the definition and the field's digest):
compare it before setting two runs side by side.

## Excursions beyond a level (`field_excursions`)

`intervals` over `(<by>..., begin, end, duration, offset)` counts every ENDED interval
a particle spent on one side of a level: `begin` `crossing` (began at a level
crossing) or `start` (release, after a gap, resuspension); `end` `crossing`, `gap`,
`beached`, `outside` (and `expired`); `duration` bins `[duration_lo_days,
duration_hi_days)`; `offset` the largest configured offset passed inside the interval,
bins `[offset_lo, offset_hi)` with bin 0 = none passed. `intervals_outside` holds the
ended intervals with a key outside its bins (a duration beyond the last edge, label
−1, no cohort, a release value not finite for `release_side`); weight twins with
`weighted: true`. Attributes: `measure`, `offsets`, `duration_edges_days`,
`side_convention` (0 below, 1 at or above).

- **Excursions from home:** `side != release_side` (with `release_side` in `by`) are
  the intervals away from the release side, `analysis.excursions(..., home="release")`
  as a dim. An interval begun at a start beyond an offset without passing it inside
  has a smaller offset bin; the `begin` dim separates those.
- **Censoring:** `end == crossing` is a completed excursion; `gap`, `beached`,
  `outside`, `expired` end it without a return (the `censored` of
  `analysis.excursions`). Intervals still open at the store's end are NOT in
  `intervals`; their number is the item's generation line (`<item>: open intervals
  <n>` in the run log). For a duration distribution or a survival estimate over the
  duration bins take `end == crossing` as events and the other ends as censored, and
  quote the open count; with a store closed by expiry it is 0.
- **Durations** run from the begin instant to the end instant (`(g + 1, 0)` for the
  end-state ends), so a `start` interval of a particle released at a step begins at
  that step's start. `label` is the label at the begin, `depth`, `window` and `age`
  those at the end: an interval is counted in the window it ends in.
- Arrays add in every merge (windows and cohorts by their union); no rows, no table.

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

## The first line reached (`crossings` with `first_of_set`)

- `res.table(item)` holds per particle `first_hit_line` (index into the item's `line`
  coordinate), `first_hit_g`, `first_hit_frac` and `first_hit_direction` (0 from the − to the
  + side, 1 the reverse, in physical time); "none" is −1 (NaN for `frac`). The first hit is
  the first crossing the item keeps (inside its line's depth range) in the run's order of
  steps (attribute `first_hit_order`): in a backward run the run's order is the reverse of
  physical time.
- `first_hit` (the dims of `count`, one count per particle in its whole life) plus the scalar
  `first_hit_outside` (a hit with a `by` key of −1) is the number of particles with a hit. With
  `by: [cohort, line]` (cohorts by release label) and weights, `first_hit_weight` is the matrix
  from each source to the first section reached; sum or select `direction` when it is in `by`,
  and add `first_hit_outside_weight` before a row total.
- A particle without a hit (`first_hit_line == -1`) has not crossed any line by the store's last
  covered step: right-censored, never "never reaches". Count them from the table (never
  released particles are among them: take the released ones from `_set`) and quote them beside
  every fraction or matrix row.

## Transports through grid faces (`face_transports`)

`ds = res.items["flux"]` holds, with the `by` dims first and then the item's own:
`east` over `([vertical,] lat, lon_edge)`, `north` over `([vertical,] lat_edge, lon)`,
`down` over `(depth_edge, lat, lon)`, `outside` over `face` (no `by` dims), and with
`weighted: true` the twins `east_weight`, `north_weight`, `down_weight`, `outside_weight`
(decoded float64 in `weight_units`). Coordinates: always the four horizontal ones, `lat` and
`lon` (cell centres), `lat_edge` (all edges) and `lon_edge` (`nlon` edges on a full-turn grid,
`lon_full_turn = 1`, else `nlon + 1`), also when a family that uses them is not listed;
`depth_edge` with `down`; `vertical_lo` / `vertical_hi` with a vertical axis; `face` (the listed
families). Attributes: `measure = "signed face crossings"`, `sign_convention`, `faces`,
`vertical` (`none`, `depth_bins:<name>` or `variable:<name>`), `vertical_from` (`walk` with
`down`, `crossing` without it, `none`), `vertical_units` when known. The face `east` at
`lon_edge` i lies between the cells i − 1 and i.

- **Signs:** +1 (or + the weight) per crossing toward larger longitude, latitude and depth, −1
  the other way, in physical time, also in a backward run. Unweighted values are net particle
  crossings (int64); exact integer weight sums: `read_generation(path)["dense"][item]`.
- **Two readings, no division by time** (no helper divides by a time): seeds weighted by
  their transport (m³ s⁻¹, `utils/seed_by_transport.py`) released at one instant give the
  transport of the particles' stream tubes through each face, in m³ s⁻¹ (with K release
  instants the sums hold K transports: divide by K for their mean); particles carrying a
  volume or a mass released over a period give the volume or mass through each face over the
  run: divide by the release period for a mean transport. State which reading a number is.
- **Check `outside` before trusting a divergence or a streamfunction.** For every cell
  `inflow − outflow = step ends − step starts` holds exactly in integers for the crossings
  the arrays hold; a crossing outside the grid, outside the vertical bins or with a `by` key
  of −1 is in `outside` instead. With a vertical axis and without `down`, the vertically
  summed faces keep the identity only when no crossing fell outside the bins.
- **Open tubes are sources and sinks.** One pass sums every trajectory, also those still under
  way at the end and those that stranded or left: their release cells are sources and their
  end cells sinks. A closed set of paths has zero divergence; expect sources along the release
  section and sinks where the particles are at the end. Transport of complete paths, or by
  fate, comes from a second pass with `by: group` (kelp-experiment, two-pass campaigns).
- **The faces are geographic, not the model's:** the transport is that of KELP's trajectories,
  exact as bookkeeping and as free of divergence as the trajectories conserve volume
  (interpolated node velocities do not exactly; side-velocity C-grid paths (NEMO, MITgcm) do by their flux scheme).

Helpers (`weighted=None` by default: weighted when the item has weight twins; `True` decodes
the exact integer sums once by `weight_quantum`; `False` gives signed particle counts; the
attribute `units` is the item's `weight_units` when it has one and is left out otherwise,
`"particles"` unweighted; `time_division = "none"`):

- **`face_divergence(res, item)`** (needs `east` and `north`; a missing family is refused by
  name, never read as zero) — `divergence` over `(<by>..., [vertical,] lat, lon)` = outflow −
  inflow of every cell = step starts − step ends **in physical-time order** (a particle tracked
  backward from A to B is a source at B and a sink at A), per depth bin with `down`, else
  summed over the vertical axis (attribute `vertical_sum`); `outside` over `face` beside it.
- **`barotropic_streamfunction(res, item)`** — on the corners `(<by>..., lat_edge, lon_corner)`
  (`lon_corner`: all `nlon + 1` longitude edges, on a full turn the last a turn after the
  first), the vertical axis summed: eastward transport `= −∂ψ/∂y`, northward `= ∂ψ/∂x`
  (a counter-clockwise gyre is a minimum), `ψ = 0` at the corner of the first latitude and
  longitude edges. With `east` and `north`: `psi_north` (up the first meridian, then along the
  parallel), `psi_east` (along the first parallel, then up the meridian) and `residual =
  psi_north − psi_east`, the horizontal divergence summed over the cells south-west of each
  corner — exactly 0 for every set of paths free of divergence (circumpolar flow and a
  throughflow of a regional grid included), non-zero where open tubes start or end: look at
  the residual before quoting ψ (with `down` listed it is not `face_divergence` summed over
  depth). With one horizontal family there is one path: `psi_north` alone (`anchor = "first
  meridian"`, that meridian taken as a streamline) or `psi_east` alone (`"first parallel"`).
- **`overturning_streamfunction(res, item)`** (needs `north` and a vertical axis) — `psi`
  over `(<by>..., vertical_edge, lat_edge)`: the net northward transport through each latitude
  edge between the first vertical edge and edge K, summed over longitude. `psi = 0` at the
  first configured edge: for depth bins the shallowest depth edge (the surface only when it is
  0 m; crossings above it are in `outside`), for a scalar axis its smallest edge. A northward
  upper flow over a southward deeper one gives a positive `psi` between them.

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
  `pending_capacity`, `weights.max`, and `groups` file path/SHA-256 — though differing
  `weights.property` or `group` coordinate values on an item are refused; `classes` must
  agree), allows mixing store formats 1 and 2
  (stacking shared items, or refusing missing items when formats match or `items` is
  given), and stacks aligned datasets along `run` (outer join, `NaN` where a run has no
  bin).
- **Region helpers** (on a `regions` item, plus `counts`/`snapshots` for
  `connectivity`; in a jobs-merged store every row-reading helper groups tracks by
  `(job, particle)` and censors each track at its own job's `last_covered_step + 1`):
  - `first_stay_survival(res, item, region, by="cohort" | None)` — Kaplan–Meier
    survival curve of first-stay durations `(n_exit - n_entry) * dt` (seconds) in
    `region` (index or `(layer, label)`), using `per_particle: true` if stored else
    reconstructing from `log: true` rows + open-stay table. Denominator `n` = tracks
    that entered `region` at least once (per cohort with `by="cohort"`, excluding
    `cohort == -1`). **Censoring:** only cause `left` is an uncensored event; open
    stays AND stays ended by `beached` or `outside` are right-censored (`time`,
    `survival`, `at_risk`, `events`, `n`, `censored_fraction`, `censored_open`,
    `censored_beached`, `censored_outside`).
  - `stays(res, item, min_days=None)` — reconstructs all stays (or, with `min_days`,
    each track and region's first stay with `duration_days >= min_days`) from
    `log: true` rows and the open-stay table (`particle`, `region`, `entry_n`,
    `exit_n`, `source`, `cause`, `duration_days`, `censored`, plus `job` on
    jobs-merged stores). Same censoring rule: open stays (`exit_n == -1`, `cause == -1`,
    duration to `last_covered_step + 1`) and `beached`/`outside` exits have
    `censored == True`; open stays reaching `min_days` are included with
    `censored == True`.
  - `transit_times(res, item, origin, destination, which="last" | "first")` — from
    `log: true` rows, reordered per track by step end `n = g + int(frac)` (independent
    of the region-grouped stream order): `(n_d - n_o) * dt` from the last exit of
    `origin` with `n_o <= n_d` (`which="last"`, default) or the first exit
    (`which="first"`) to the first entry into `destination` with `n_d >= n_o_first`
    (an exit and entry in the same step give time `0.0`). Denominator `n_exited`;
    tracks without an arrival go into `not_arrived` (`censored_time_s`,
    `censored_time_days`) with `censored_fraction`.
  - `connectivity(res, item, kind="first_entry" | "time" | "at_age", counts_item=None,
    snapshots_item=None)` — float64 `DataArray`: `kind="first_entry"` (`regions` with
    `first_entries: true` and `cohort` in `by`) gives `first_entries.sum("source") /
    cohort_size` (units `"1"`); `kind="time"` (`counts` by `[label, cohort]`) gives
    `count * dt * every_steps / cohort_size` (mean time inside per released particle,
    units `"s"`, scaling automatically by `every_steps`); `kind="at_age"` (`snapshots`
    by `[cohort, label]`) gives `count / row_sum` per age, cohort, optional group or
    class and layer (units `"1"`, late releases censored out of the denominator while
    `outside` and `ended` remain in it). With the keyword-only `age_days=`, `sources=`
    and `destinations=` on a `snapshots` item with `per_particle: true` it classifies
    each particle once from the positions table, with regions chosen AFTER the run
    (a GeoJSON polygon file, a mapping `name -> [lon0, lon1, lat0, lat1]`, or one integer
    label per row with `-1` for none; sources at the release position): an int64
    `Dataset` of `count[source, destination]` (`alive` and any module status named
    in the item's `status` set; `beached` and `expired` stay in `ended`, as do
    module statuses not named in `status`, partitioned by name from
    `position_states`), `ended[source, end_state]` and `not_reached[source]`, each
    axis ending with the category `none`;
    per source the three sum to its particles, so quote `not_reached` (censored) beside
    any fraction.
- **Per-particle helpers** (on `snapshots` with `per_particle: true`, `along_path`, the
  end record):
  - `positions_at_age(res, item, age_days)` — a `Dataset` along `particle` of `lon`,
    `lat`, `z` (3-D), `state` (codes named by the `position_states` attribute:
    `not_reached`, `alive`, `beached`, `outside`, plus `expired` and declared
    module statuses; ended particles keep their retained position, not-reached ones
    are `NaN`) paired with
    `release_lon`, `release_lat`, `release_z`, `release_n` (and `job` in a jobs-merged
    store), with attributes `item`, `age_days`, `position_states` and `status`.
    `age_days` must be one of the item's ages.
  - `ftle(res, item, age_days, *, job=None)` — finite-time Lyapunov exponent in `s-1`
    on the recorded `seed_grid` lattice, dims `(pulse, [level,] row, column)`: the
    flow-map gradient from lattice-neighbour differences (central inside, one-sided at
    the edge and beside a missing neighbour) on the local tangent plane in metres,
    `ln sqrt(λ_max(FᵀF)) / |τ|`. Limits: a node whose particle is not ALIVE at the age
    is `NaN`, and so is a direction without a valid pair; a backward run gives the
    backward exponent (attracting structures in forward time); ridges indicate
    attracting or repelling structures only and are not a rigorous identification of
    hyperbolic material lines (Haller 2015); the value of a finite lattice depends on
    its spacing, so compare two spacings before quoting a number. It refuses a store
    without `seed_grid`, an unmerged shard (merge `--kind shards` first: a single-job
    store must hold the whole lattice), and a jobs-merged store without `job=`.
  - `class_spread(res, item, array, ratio_to=None)` — over the `class` dim of an item
    with `by: class`: `total` with `standard_error = sqrt(K · s²)` for a sum (`s²` the
    sample variance of the K class values, `ddof=1`), or `ratio` with the
    delete-one-class jackknife `standard_error` when `ratio_to` names the denominator
    array (for a fraction at an age pass the class-split row sum, e.g. as a
    `DataArray`; named fixed-point sums such as `("sum_u", ratio_to="n")` are decoded
    with the item's quanta). It measures the sampling error from the finite number of
    particles (release points and times), not the physical variability of the flow
    (Stohl et al. 2005); `NaN` where a denominator is 0.
  - `bin_table(res, item, column, by)` — bins a numeric column of a per-particle table
    (`along_path`, positions, `_set`) by `"cohort"`, `"class"` (recomputed from the
    store's `classes`), `"group"` (from the groups file, its SHA-256 checked),
    `(table, column)` of another per-particle table, or one integer label per row:
    `n`, `sum`, `mean`, `min`, `max` over the finite values, empty bins kept with
    `n = 0`, rows without a bin counted in the attribute `n_without_bin`. Float64
    after the run, not the exact fixed-point sums of the run: quote `n` beside every
    mean.
- **Age-moment helpers** (on an `age_moments` item; `weighted=True` uses raw integer
  count twins from the store generation so the weight quantum cancels exactly):
  - `dispersion(res, item, weighted=False)` — `xarray.Dataset` of `n_disp`/`n_field`
    (plus `weight_disp`/`weight_field` when weighted), `mean_dx`, `mean_dy`, `var_xx`,
    `var_yy`, `cov_xy`, and `mean_c`, `var_cc` (`mean_a`, `var_aa`, `cov_ac` with
    `along`). Zero denominator → `NaN`.
  - `diffusivity(res, item, component, plateau_days=None, *, weighted=False)` —
    finite-difference `(1/2) d(var)/dt` for `component` in `{"xx", "yy", "cc", "aa"}`
    on even or uneven ages (centred difference inside, one-sided at the first and last
    age; requires ≥ 2 ages; differentiates w.r.t. `|tau|` in backward runs). **Never
    clipped at 0:** negative diffusivities of a contracting ensemble are returned as
    they are — report them honestly rather than clamping to zero. Optional
    `plateau_days=(lo, hi)` adds `plateau_mean` and `plateau_std` (`ddof=0`) over
    listed ages with `lo <= ages_days <= hi`.
  - `davis_diffusivity(res, item, *, weighted=False)` — Davis (1991) diffusivity
    tensors `K_end_{xx,xy,yx,yy} = cov(u_t,i, d_j)` and `K_release_{xx,xy,yx,yy} =
    cov(u_r,i, d_j)` (`m2 s-1`, means removed over `n_davis`, never clipped).
  - `velocity_autocovariance(res, item, *, weighted=False)` — `R_{uu,vv,uv,vu}`
    (`m2 s-2`), `rho_{uu,vv,uv,vu}`, and for `uu`/`vv` the trapezoidal integral time
    scale `integral_time_{uu,vv}_days` from `(0, 1)` to the first linearly interpolated
    zero crossing (or to the last age with `reached_zero_{uu,vv} = False` when `rho`
    stays positive — always check `reached_zero` before quoting an integral time scale).
- **Two-pass groups helper:**
  - `write_groups(path, res, values, var="group")` — writes a NetCDF groups file
    pairing each row of `res.table("_set")` with its non-negative int32 group label,
    stamping `group_values`, `trajectory_key`, `kelp_version`, and per-job entries
    (`job`, `n_particles`, `t_g0_hex`, `release_fingerprint`) for a second pass with
    `statistics.groups`.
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
    `censored = (end_kind != "crossing")`, for the streamed particles only. A
    `field_excursions` item gives the same binned for every particle (equal to these
    intervals with the open ones dropped): by default use it when the offsets and
    duration bins are known before the run, and the stream to explore them.
  - `survival(durations, censored)` — Kaplan–Meier product-limit survival curve
    (`time`, `survival`, `at_risk`, `events`, `censored_fraction`).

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
