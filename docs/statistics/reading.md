# In-run statistics: reading the results

> **Covers:** `open_statistics`, rows and tables, and the analysis functions with their denominators.
> **Index of the guide:** [statistics.md](../statistics.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/statistics/read.py:open_statistics`, `src/kelp/statistics/analysis.py:compare_statistics`, `src/kelp/statistics/analysis.py:bin_table`.

## §9 Reading the results

`open_statistics(path, *, generation=None, verify=True)` (import
`from kelp.statistics import open_statistics`) opens a store through one complete
generation — the latest by default — and checks the checksums of the snapshot and
the tables. It reads store formats 1 and 2 and refuses a store without a complete
generation or of a format this version does not read. The result has:

- `items[name]` — an xarray Dataset per item: `count` and `outside` (a
  `snapshots` item also `ended` and, by cohort, `no_cohort`; a `sums` item `n`,
  `invalid`, `beyond`, `sum_*`, `outside` and the decoded float64 `mean_*`,
  `moment_*`, `cov_*` plus weighted `wmean_*`, `wmoment_*`, `wcov_*`, [§6.4](quantities_and_sums.md); a
  `field_events` item `count`, `failed`, `unresolved`, `from_start` and their
  `*_outside` arrays, with a home hold `returned` and `returned_outside`, with
  `change_sums` the `change_*` arrays and the decoded float64 `change_mean_*`,
  `change_moment_*`, `change_cov_*` (and `change_wmean_*`, `change_wmoment_*`,
  `change_wcov_*` when weighted), [§6.5](field_events.md); a `field_excursions` item `intervals` and
  `intervals_outside`, [§6.20](field_excursions.md); a `regions` item `entries`, `first_entries`,
  `exits`, `stays`, their `*_outside` arrays and the derived int64 `open_stays`
  on `(region, cohort)` or `(region,)`, [§6.6](regions.md); an `age_moments` item its block
  counts/invalid/beyond/sums, `ended`, `no_cohort`, `no_field` and decoded
  float64 single-quantity `mean_*` / `wmean_*`, [§6.7](age_moments.md); a `budget` item `count`
  with the dim `status`, `outside` and, by cohort, `no_cohort`, [§6.9](per_particle.md); an item with
  `class` in `by` the dim `class` with the coordinate `0 … K − 1`, [§6.13](groups_and_classes.md); an
  `along_path` item a Dataset with its attributes only, its values being in
  its table; a `pair_separation` item its separation histogram, moments
  (with decoded float64 `mean_d`), `closed`, `invalid`, `beyond`, `reached`,
  `completed`, `sum_tau` and exit-time histogram ([§6.14](pairs.md)); a
  `face_transports` item the listed face arrays among `east`,
  `north`, `down`, and `outside` on the dim `face`, [§6.15](transports.md); a `crossings` item
  with `first_of_set` also `first_hit` and `first_hit_outside`, [§6.17](transports.md)), the weight twins of a
  weighted item decoded to float64 ([§6.2](weights.md)), the item's coordinates ([§5](places.md), [§6](../statistics.md)), the
  item attributes, and the derived variables below;
- `rows(item, stream=None, chunk_rows=1_000_000)` — the event rows of one stream
  in canonical order, in blocks (one particle's rows are never split), each with
  a `time` column. Leave `stream=None` for an item's unnamed stream (`crossings`,
  `horizon_crossings`, `regions`, `pair_separation`), or pass a named stream (`"holds"`, `"values"`,
  `"status"` on `field_events`);
- `table(item)` — the end-of-store tables (`"_set"`: the particles and their
  cohorts; a `crossings` item's per-particle summary with `count`, `net`, the
  first and last crossing and `valid = count > 0`; a `field_events` item's
  `pending` passes table; with `first_of_set` the `first_hit_*` columns of a
  `crossings` item ([§6.17](transports.md)); a `regions` item's `(particle, layer)` open-stay
  arrays and, with `per_particle: true`, `(particle, region)` summary columns;
  an `along_path` item's table, one row per particle; a `snapshots` item's
  positions table `(particle, snapshot_age)` with `per_particle: true`; a
  `pair_separation` item's pair table, one row per pair; and in
  `"_set"` the end record and the release columns when configured),
  each carrying `last_covered_step` along its row dimension (`particle`,
  `pending`, `pair`);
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
diluted by the windows before it existed. `snapshots` and `age_moments` items
get neither: they count particles at listed ages, not particle-steps, and their
denominators are the row sums of [§6.1](snapshots.md) and [§6.7](age_moments.md). A weighted sum shares the
denominators of its count: `weight / steps_in_window` is the mean weight
present per bin and window, `weight / count` the mean weight of a counted
particle.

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
per-particle state that is still open — a crossing summary, a `field_events`
pending pass, a `regions` open stay, the end record, an `along_path` table or a
positions table — is written as a table of the state at the store's last covered
step: read it as censored there. In a `jobs` store
every table row is censored at the last covered step of its own job, and
particles are keyed by `(job, particle)`. The `time` of a row in a jobs store
is that of its own job's clock, bit for bit the time of the same row in the
job's own store.

**Post-run analysis helpers (`kelp.statistics.analysis`).** An optional post-run
module (never imported by a tracking run) provides helpers that respect per-job
censoring, denominators and exact fixed-point quanta:

- `field_intervals(result, item, level, field=0)` — reconstructs every level
  interval from a `field_events` item's `values` and `status` streams, returning
  a dict of NumPy arrays (`particle`, `job` on a jobs-merged store, `begin_g`,
  `begin_frac`, `begin_kind`, `end_g`, `end_frac`, `end_kind`, `side`, plus CSR
  `passes` and `returns` keyed by each streamed positive offset). An interval
  ended by the expiry of its particle has `end_kind = "expired"`; `dt_crossings`
  then reports its pending passes as `unresolved` with cause `expired`, and
  `excursions` flags such an interval `censored`.
- `dt_crossings(result, item, offset, hold_days, level=None, hold="side",
  candidate="first", field=None)` — applies the hold rule of [§6.5](field_events.md) interval by
  interval to the `values` and `status` streams for any `hold_days` and any
  streamed `offset`, returning separate dicts for `confirmed`, `failed`,
  `unresolved` (with `cause`), `from_start` and `pending` (censored at each job's
  last covered step). Refuses an offset that was not streamed. When `stream.sample
  < 1`, counts cover only the sampled particles.
- `excursions(result, item, level, home="release", field=0)` — extracts every
  interval on the side opposite `home` (`"release"`, `−1` or `+1`) with its
  `duration_s`, largest streamed `max_offset` passed and boolean `censored`
  flag (`end_kind != "crossing"`). A `field_excursions` item ([§6.20](field_excursions.md)) counts the
  same intervals in the run, binned by duration and largest offset passed, for
  every particle and without a stream.
- `survival(durations, censored)` — Kaplan–Meier product-limit survival curve
  for non-negative durations with right-censoring, returning `time`, `survival`,
  `at_risk`, `events` and `censored_fraction`.
- `first_stay_survival(result, item, region, by="cohort")` — Kaplan–Meier
  survival curve of first-stay durations `(n_exit − n_entry)·dt` (seconds) in
  `region` (integer region index or `(layer, label)` pair), read from the
  per-particle table when `per_particle: true` and otherwise reconstructed from
  the rows and open-stay table (`log: true`). Denominator `n` is all tracks
  that entered `region` at least once (per cohort when `by="cohort"`, excluding
  `cohort == -1`; pooled when `by=None`). Only stays ended with cause `left`
  are uncensored events; stays still open at `last_covered_step + 1` (per job
  in a jobs-merged store) or ended by `beached` / `outside` are right-censored,
  with `censored_open`, `censored_beached`, `censored_outside`,
  `censored_fraction` and `n` returned beside `time`, `survival`, `at_risk` and
  `events`. On a store written with `time.max_age_days` stays ended by
  `expired` are right-censored too, counted in `censored_expired`.
- `stays(result, item, min_days=None)` — reconstructs every region stay from
  event rows (`log: true`) and the open-stay table, returning arrays
  (`job` on jobs-merged stores, `particle`, `region`, `entry_n`, `exit_n`,
  `source`, `cause`, `duration_days`, `censored`). Open stays (`exit_n == -1`,
  `cause == -1`, duration measured to `last_covered_step + 1` of the track's
  own job) and stays ended by `beached`, `outside` or `expired` are flagged
  `censored == True`; only stays ended with cause `left` are uncensored. With
  `min_days` set, returns the first stay per track and region reaching
  `duration_days >= min_days` (including open stays whose lower-bound duration
  reaches `min_days`, still flagged `censored == True`).
- `transit_times(result, item, origin, destination, which="last")` — transit
  times from exits of `origin` to the first later entry into `destination` from
  a `regions` item's rows (`log: true`), ordering each track's events by step
  end `n = g + int(frac)`. Let `n_o_first` be the track's first exit of
  `origin` and `n_d` its first entry into `destination` with `n_d >= n_o_first`;
  the transit time is `(n_d − n_o)·dt` (seconds and days) with `n_o` the last
  exit of `origin` satisfying `n_o <= n_d` (`which="last"`, default) or
  `n_o_first` (`which="first"`). An exit and entry in the same step share a
  step end and give time `0.0`. Denominator is `n_exited` (tracks with at least
  one exit of `origin`); tracks that exited `origin` without arriving are
  returned right-censored under `not_arrived` (lower-bound time to
  `last_covered_step + 1` of their job) alongside `censored_fraction`.
- `connectivity(result, item, kind="first_entry", counts_item=None,
  snapshots_item=None)` — float64 `xarray.DataArray` of region connectivity:
  - `kind="first_entry"`: `first_entries.sum("source") / cohort_size` from a
    `regions` item with `first_entries: true` and `cohort` in `by` (dimensionless,
    denominator: cohort size from `tables/_set`);
  - `kind="time"`: `count * dt * every_steps / cohort_size` from a `counts` item
    with `label` and `cohort` in `by` (seconds, taking `every_steps` from the
    item's attributes; denominator: cohort size from `tables/_set`);
  - `kind="at_age"`: `count / (count.sum(<non-denominator dims>) + outside +
    ended.sum("end_state"))` from a `snapshots` item with `cohort` and `label`
    in `by` (dimensionless, per age, cohort, optional group, class and layer;
    late releases censored out of the denominator).
  - `kind="at_age"` with the keyword-only arguments `age_days`, `sources` and
    `destinations`: a connectivity matrix from the positions table of a
    `snapshots` item with `per_particle: true` ([§6.11](snapshots.md)), for sources and
    destinations chosen after the run. Each of `sources` and `destinations` is a
    GeoJSON polygon file, a mapping of names to boxes `[lon0, lon1, lat0, lat1]`,
    or an integer label array with one value per row (−1 for none). Every
    particle is classified once, by its release position into a source and by
    the name of its `state` code in the item's `position_states` attribute,
    partitioned by the item's `status` set (forwarded by `positions_at_age`;
    `"alive"` if absent): `alive` and every module status (`surfaced`, `settled`,
    `retired`) named in `status` go into `count[source, destination]`; every
    other reached state goes into `ended[source, end_state]` under its name, with
    `end_state` in `position_states` order (`beached`, `outside`, `expired` when
    present, then each module status in `position_states` that `status` does not
    name); and `not_reached` goes into `not_reached[source]`. Note how this
    differs from the dense `snapshots` counts: under `[alive, beached, ...]`
    (including `alive_and_beached`) and under `[alive, expired, ...]`, the
    positions-table form keeps `beached` and `expired` in `ended`, whereas the
    dense `snapshots` item puts them in `count` (leaving their `ended` columns
    zero); declared module statuses named in `status` go to `count` in both
    forms. Both spatial coordinates end with the category `none`, the result
    holds integers only, and for every source the three parts add up to its
    particles. An unknown state name in `position_states` is refused with a
    `ValueError` naming the store, item and state.
- `dispersion(result, item, weighted=False)` — float64 `xarray.Dataset` of mean
  displacements and variance/covariance tensors from an `age_moments` item:
  `n_disp`, `mean_dx`, `mean_dy`, `var_xx`, `var_yy`, `cov_xy` (from
  `displacement`) and `n_field`, `mean_c`, `var_cc` (plus `mean_a`, `var_aa`,
  `cov_ac` with `along`, from `across`), with each block keeping its own
  matched denominator (`NaN` where 0). With `weighted=True`, forms weighted
  moments from `wsum_*` and raw integer `n_*_weight` twins (so `weight_quantum`
  cancels) and returns decoded `weight_disp` / `weight_field`. Does not
  subtract `q² / 12`.
- `diffusivity(result, item, component, plateau_days=None, *, weighted=False)`
  — finite-difference Lagrangian diffusivity `K = (1/2) d(var)/dt` for
  `component` in `{"xx", "yy", "cc", "aa"}` across the listed ages (evenly
  spaced or uneven; central difference `(var[k+1] − var[k-1]) / (2 (t[k+1] −
  t[k-1]))` inside, one-sided at the two ends; with respect to `|tau|` in
  backward runs). Never clips negative values (contracting ensembles return
  negative `K`). With `plateau_days=(lo, hi)`, also returns `plateau_mean` and
  `plateau_std` (`ddof=0`) over listed ages in `[lo, hi]`.
- `davis_diffusivity(result, item, *, weighted=False)` — Davis (1991)
  diffusivity tensors `K_end[i, j] = cov(u_t,i, d_j)` and `K_release[i, j] =
  cov(u_r,i, d_j)` (`K_end_xx`, `K_end_xy`, `K_end_yx`, `K_end_yy`,
  `K_release_xx`, `K_release_xy`, `K_release_yx`, `K_release_yy`, units
  `"m2 s-1"`) over `n_davis` (means removed via `sum_davis_*`, never clipped).
- `velocity_autocovariance(result, item, *, weighted=False)` — lagged velocity
  autocovariances `R_uu`, `R_vv`, `R_uv`, `R_vu` (`"m2 s-2"`), correlations
  `rho_uu`, `rho_vv`, `rho_uv`, `rho_vu` (`"1"`) over `n_vel`, and integral
  time scales `integral_time_uu_days`, `integral_time_vv_days` with boolean
  `reached_zero_uu`, `reached_zero_vv` (trapezoidal integral of `rho` from
  `(0, 1)` over the listed ages to the linearly interpolated first zero
  crossing `rho <= 0`, or to the last age with `reached_zero = False`). The
  means and centred moments are formed from the integer sums before the quanta
  are applied; a bin with `n_vel <= 1` or with zero variance has `R = 0` and
  `rho = NaN`, and its integral time is `NaN` with `reached_zero = False`.
- `eke(result, item, about="reference" | "lagrangian_mean")` — float64
  `xarray.DataArray` (`units = "m2 s-2"`) of eddy kinetic energy from a `sums`
  item's raw integer sums using each component's own quantum (`NaN` where
  `n == 0`); refuses missing required sums by name.
- `positions_at_age(result, item, age_days)` — the positions table of a
  `snapshots` item with `per_particle: true` at one of its listed ages: an
  `xarray.Dataset` along `particle` with `lon`, `lat`, `z` (3-D runs), `state`,
  the release columns `release_lon`, `release_lat`, `release_z`, `release_n`, the
  global `particle` index and, in a jobs-merged store, `job`, carrying attributes
  `item`, `age_days`, `position_states` (read `state` codes by name from it) and
  `status` (the item's status set, defaulting to `"alive"`, [§6.11](snapshots.md)).
- `ftle(result, item, age_days, *, job=None)` — the finite-time Lyapunov
  exponent in s⁻¹ on the seed lattice of `statistics.seed_grid`, with the dims
  `(pulse, row, column)` or `(pulse, level, row, column)` ([§6.11](snapshots.md)). Refused with a
  clear message on a store that does not hold the whole lattice (an unmerged
  shard, also one whose row count is a whole number of lattices) and on a
  jobs-merged store without `job=`. `ftle_from_positions(release_lon, release_lat,
  lon, lat, valid, tau_s)` applies the same rule to arrays given directly.
- `class_spread(result, item, array, ratio_to=None)` — the total with its
  standard error, or the ratio with its jackknife standard error, over the hash
  classes of an item with `class` in `by` ([§6.13](groups_and_classes.md)). `array` and `ratio_to` are
  array names of the item, `(item, array)` pairs (named fixed-point sums of
  `sums` and `age_moments` items decoded with their quanta) or
  `xarray.DataArray` objects with a `class` dim. Refused: an array without a
  `class` dim, fewer than two classes, and coordinates that differ between the two
  arrays.
- `bin_table(result, item, column, by)` — bins a numeric column of a table whose
  rows are particles (an `along_path` table, a positions table, `"_set"`) after
  the run, in float64: per bin and per trailing element the number `n` of finite
  values, their `sum`, `mean`, `min` and `max`. `by` is `"cohort"` (from the
  `_set` table), `"class"` (recomputed from the store's `classes`, each row's job
  and its global index), `"group"` (from the groups file named by the store, after
  its SHA-256 is checked), `(table, column)` (an integer column of another
  per-particle table) or an integer array with one value per row. A bin without a
  finite value keeps its place with `n = 0`, `sum = 0` and NaN for the rest; rows
  without a bin (no cohort, a negative label) are left out and counted in the
  attribute `n_without_bin`. These are floating-point sums formed after the run,
  not the exact integer sums of the dense items:

  ```python
  from kelp.statistics.analysis import bin_table
  length_by_cohort = bin_table(res, "paths", "path_m", by="cohort")
  ```
- `relative_dispersion(result, item)` — float64 `xarray.Dataset` over
  `(pair_age, <by>)` from a `pair_separation` item with `moments: true`: `n`,
  `closed` (summed over the causes), `mean_d` (m), `mean_d2`, `mean_dx2`,
  `mean_dy2`, `mean_dxdy` (m²) over the denominator `n` (pairs still open at the
  age with a valid sample; NaN where 0), and the attribute `rounding_term`
  (`quantum² / 12`, not subtracted). Closed pairs, pairs released too late to reach
  an age and invalid or beyond-bound samples are not in `n` ([§6.14](pairs.md)).
- `fsle(result, item, *, estimator="mean_tau")` — the finite-size Lyapunov exponent
  of a `pair_separation` item with `scales_km`: `ratio = scale_km[k + 1] /
  scale_km[k]`, `reached`, `completed`, `censored = reached − completed` and
  `fsle_per_s`. `"mean_tau"` (Aurell et al. 1997) uses the mean exit time
  `sum_tau / completed` of the dense arrays, per `(scale, <by>)`, and returns
  `mean_tau_s`; `"mean_inverse_tau"` (Lumpkin & Elipot 2010) uses the mean of
  `1/τ` over the completed intervals of the rows (`log: true`), with every count
  from the rows, over `scale` only, and the count `zero_tau` of exit times of 0.
  The last scale has no interval: `ratio` and the rate are NaN there and
  `censored` is 0; a mean exit time of 0 gives NaN. Both average over completed
  intervals only, so the rate is biased towards fast separation when `censored` is
  not small against `completed`.
- `exit_times(result, item)` — every completed scale interval of the passage rows
  of a `pair_separation` item (`log: true`), as NumPy arrays `job` (the row's job
  in a jobs store, else the store's `job`), `particle`, `partner`, `scale` (the
  lower scale of the interval) and `tau_s` (seconds); intervals that started at a
  scale already passed at release are not returned, and censored pairs give none.
- `write_groups(path, result, values, var="group")` — writes a NetCDF groups
  file from a first-pass store (`particle`, `job`, `var` aligned with
  `result.table("_set")`) with `group_values`, `trajectory_key`,
  `kelp_version` and per-job `jobs` metadata (including `release_fingerprint`
  when present) and the store's `realization` for a two-pass run ([§6.8](groups_and_classes.md)).
- `face_divergence(result, item, *, weighted=None)`,
  `barotropic_streamfunction(result, item, *, weighted=None)` and
  `overturning_streamfunction(result, item, *, weighted=None)` — the divergence of
  the cells, the barotropic streamfunction on the grid corners with its
  `residual`, and the overturning streamfunction on `(vertical_edge, lat_edge)`
  from a `face_transports` item, in exact integer arithmetic, never divided by a
  time ([§6.16](transports.md)).
- `compare_statistics(paths, names=None, *, items=None)` — compares stores from
  different runs (for example, forcing variants) bin for bin: verifies that the
  statistics definitions (`items`, `grids`, `labels`, `depth_bins`, `age_bins`,
  `windows`, `cohorts`, `weights` `quantum`, `units` and `property` — ignoring
  `max`, like `headroom`, so a static store and a dynamic store or two dynamic
  stores with different properties are refused, while stores differing only in
  `max` compare — `pairs` `max_cluster` (not the
  cluster column), `quantities`, `beyond_max`, `fields`, `references`, `classes`
  count and seed) and the SHA-256 provenance of their input files agree,
  while ignoring `output_path`, `max_memory_gb`, `trajectories`, `job`,
  `headroom`, `pending_capacity`, `groups` (and the groups file provenance),
  input folder paths and the forcing/run settings. Supports comparing format-1
  and format-2 stores side by side (stacking shared items, or the named
  `items`) and returns each aligned item Dataset stacked along a `run`
  dimension.
