# Statistics store: the functions of `kelp.statistics.analysis`

Index of the store pages: [in-run-statistics.md](in-run-statistics.md).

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
    stamping `group_values`, `trajectory_key`, `kelp_version`, `realization`, and per-job entries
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
