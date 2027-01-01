# Statistics store: what each count is divided by

Index of the store pages: [in-run-statistics.md](in-run-statistics.md).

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
    [store-items.md](store-items.md)), the pending table is empty: every pass is decided.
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
  `ended[k, :, <by>]` (`beached`, `outside`, or `expired` with `time.max_age_days`, AT age `k`; a particle beached at an
  earlier age and resuspended by a later one is in `ended` at the earlier age and in
  the blocks at the later age) + `n_<block> + invalid_<block> + beyond_<block>` for
  each enabled block (`disp`, `field`, `vel`, `davis`). Late-released particles that
  never reach age `k` are in none of them (censored). Each block keeps its own
  matched-validity denominator (`n_davis` requires both displacement and velocity valid
  and has its own marginal sums `sum_davis_*`). `open_statistics` adds single-quantity
  `mean_<sym>` / `wmean_<sym>`; full variances, covariances and diffusivities come from
  the helpers in [store-helpers.md](store-helpers.md) (which form weighted moments from raw integer count twins so the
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
