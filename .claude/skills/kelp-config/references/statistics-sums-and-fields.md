# Positions at ages, sums, derived scalars, level sets of a field

## `snapshots`

- Ages in `ages_days` (1–256, strictly increasing): an age off the step grid,
  or two ages on one step, is refused at start with the nearest whole-step
  ages; no `age_bins`, `every_steps` or `min_follow_up_days` on this item.
- Particles that stranded or left the domain by the age land in `ended`; when
  `group` or `class` is in `by`, `outside` and `ended` also carry that dim (in
  the order `group`, then `class`) so per-group or per-class fractions divide by
  the row sum per age (and cohort/group/class), never by the number released
  (`docs/statistics/snapshots.md` §6.1).
- `per_particle: true` adds the positions table (see "Positions at ages" below).

## Sampled scalars, fixed-point quantities and `sums`

- `statistics.variables` names dataset scalars read for statistics only (never
  written to trajectories; probed at start; names must match
  `[A-Za-z][A-Za-z0-9_]*` without `__` and cannot collide with built-in
  quantities or `dx`/`dy`).
- **Fixed-point quanta (`statistics.quantities`):**
  - Built-in defaults: `u`/`v` (`1e-3`, max `6.0` m/s), `w` (`2e-6`, max `1e-2`
    m/s, positive down), `z` (`2.0`, max `12000.0` m), `u_eddy`/`v_eddy`
    (quantum locked to `u`/`v`, only `max` may be set, default twice `u`/`v`),
    `age` (exact integer steps, takes no entry).
  - Displacement defaults (for `age_moments` only; refused in `sums`,
    `log_properties`, and `variables`): `dx`/`dy` (`100.0`, max `5.0e7` m —
    one equatorial circuit is ~4.0×10⁷ m; raise `max` if particles loop more
    than once around the globe).
  - **Every scalar of `statistics.variables` used in `sums`, and every static
    field used as `across` or `along` in `age_moments`, MUST declare BOTH
    `quantum` and `max` under `statistics.quantities.<name>`** (row properties
    need no entry; unused fields are refused under `statistics.quantities`;
    field quanta are in the field file's units).
  - **Change bounds** `change_<p>` (for `change_sums`) and `delta_<name>` (for
    `sums`) take `max` only: the quantum is locked to that of `<p>` / `<name>`
    (as `u_eddy` to `u`), which must itself have quantum and max; the default
    `max` is twice the max of `<p>`. A headroom refusal advises the parent's
    quantum, e.g. `statistics.quantities.sigma2.quantum`.
  - `max / quantum` must round to `>= 1` and stay below `2^53`. In addition,
    for `age_moments` with `velocity: true`, the velocity bound (`u`/`v`, or
    `u_eddy`/`v_eddy` with `reference`) must satisfy
    `round(max / quantum) < 2^31 - 1` because release velocities are stored as
    int32 with two reserved values (checked at preflight before any output).
  - `statistics.beyond_max` is `refuse` (default; stops the run on an
    out-of-bound finite sample) or `count` (tallies it in `beyond` /
    `beyond_<block>`).
- `sums` takes `quantities` (1–16), optional `products: [[a, b], ...]` (squares
  as `[a, a]`), `reference` (a `statistics.references` entry `{grid,
  [depth_bins], file, u, v}`, required with `u_eddy`/`v_eddy` and refused
  without), optional `every_steps` (main cost lever) and `min_follow_up_days`.
  `status` is always `alive`.
- **Drift sums (`delta_<name>` in `sums`):** `quantities: [delta_sigma2]` sums
  the change of `<name>` (a scalar of `statistics.variables` or
  `statistics.derived`, or `z` in 3-D) over each sampled step, as
  `rint(x1/q) − rint(x0/q)` of the step's two ends, exact in integers. Only steps
  that start AND end ALIVE count (the release step counts; strandings,
  resuspensions and the steps that end outside or expired do not); an end that is
  not finite adds to `invalid`. Refused: delta and plain quantities in one item
  (they count different steps; use two items), `reference` with a delta, and
  `delta_z` in 2-D. With `every_steps: 1` the sums telescope along a track; with
  `N > 1` each sampled step still contributes the change over one step, so the
  mean stays a change per step. Size the bound from the largest change in one
  step: `delta_sigma2: {max: 0.04}` with `sigma2` quantum `1e-5` passes the square
  with a monthly window. Each delta adds a start sample of its base name (9 B per
  particle).
- **Derived scalars (`statistics.derived`):**
  ```yaml
  statistics:
    variables: [thetao, so]
    derived:
      sigma2: {formula: sigma2_teos10, theta: thetao, salinity: so}
    quantities:
      sigma2: {quantum: 1.0e-5, max: 50.0}   # only where a fixed-point sum uses it
  ```
  A derived name (at most 16; not a built-in, variable or field name) is accepted
  wherever a name of `statistics.variables` is: `log_properties`, `sums`
  quantities and `delta_<name>`, `change_sums`, `along_path` extrema,
  `face_transports` `vertical.variable`, `statistics.quantities`. It is computed
  from the sampled inputs, never read from the dataset, and carries the units
  `kg m-3`. `sigma2_teos10` is TEOS-10 sigma2 at 2000 dbar from the 75-term
  polynomial (Roquet et al. 2015), one equation of state for every model (not
  the model's own), NaN for a negative salinity or a value not finite, no
  warning outside the fitted range. How the inputs enter the polynomial follows
  `data.ts_convention` (default `eos80`, matched exactly): under `eos80`
  (FESOM2, FESOM 1.4, FESOM-C, ROMS, NEMO with `ln_eos80`, MITgcm default) `theta` is potential
  temperature and `salinity` is practical salinity (using Reference Salinity in
  place of Absolute Salinity, up to ~0.007 kg m-3 in the Southern Ocean); under
  `teos10` (NEMO with `ln_teos10`, MITgcm or Oceananigans with TEOS-10) `theta` is Conservative Temperature and
  `salinity` is Absolute Salinity taken directly (`sigma2_teos10_ct_sa`). Set
  `data.ts_convention` from the model run's namelist or documentation (file
  labels cannot decide it: some stores call the salinity "practical salinity"
  with units `g/kg` either way); a wrong choice biases sigma2 by about 0.02 to
  0.17 kg m-3 (0.13 at CT 10 °C, SA 35 g/kg). `theta` must carry a `units`
  attribute `K`, `kelvin`, `Kelvin` (minus 273.15) or `degC`, `deg_C`,
  `degree_C`, `degrees_C`, `degree_Celsius`, `degrees_Celsius`, `celsius`, `Celsius`, `C`, `grad C`, `°C`;
  any other or none is refused before output and by `kelp info`. A salinity with
  units in kg/kg (near 0.035 in place of 35) is refused before output and by
  `kelp info`; other units (or no units attribute) pass.

## Static fields and `field_events`

- `statistics.fields.<name>: {grid, file, var}` holds a static field on a
  `lonlat` grid (2-D `(lat, lon)` or 3-D `(field, lat, lon)` for multiple
  entries; coordinates must match the grid's cell centres). **HEALPix fields
  are refused for `field_events`, `field_excursions` and `age_moments`** because pixel steps
  follow pixel edges. A field used as `across` or `along` in `age_moments`
  cannot share a name with a built-in quantity, `dx`/`dy`, or a
  `statistics.variables` scalar.
- `field_events` takes `field`, `levels` (default `[0.0]`, 1–1024 strictly
  increasing), and at least one of `holds` (1–16 entries `{offset: D >= 0,
  days: T >= 0, hold: side | offset | home, candidate: first | any, log: true |
  false}`; `hold: offset` needs `offset > 0`; `candidate: any` needs `hold:
  offset`) and `stream` (`false` | `true` | `{offsets: [...], sample: p, seed:
  s}`; `sample < 1` needs `seed`, `sample == 1` refuses `seed`). With `holds`
  and `label` in `by`, `label_per_entry: true` reads entry `k`'s label from
  layer `k` (requires layers equal to entries) and drops the `layer` dim. Keep
  `log: false` on `days: 0` sensitivity holds (they confirm far more events
  than multi-day holds) and use `stream: {sample: p, seed: s}` when exploring
  thresholds.
- **`hold: home`** (a third rule; `candidate: first` only) decides as `hold: side`
  and then keeps only the confirmed events that change the side the particle
  calls home: home is the side at the first finite value (release, after a gap,
  resuspension), never reset, and every kept event moves it. Returned events go to
  `returned` / `returned_outside`. Put a home hold beside a side hold of the same
  offset and days when both definitions are wanted: per bin `count(home) +
  returned(home) == count(side)`. 1 B per particle, entry, level and home hold.
- **`log_instants: true`** (needs `log: true` and a logged hold) adds to each hold
  row the level crossing that began the interval (`x_g`, `x_frac`, `x_lon`,
  `x_lat`, `x_z`, `x_prop_<p>`), the position and properties at the decision
  (`at_lon`, `at_lat`, `at_z`, `at_prop_<p>`) and `max_offset`, and the crossing
  columns plus `max_offset` to the pending table. Row size 147 B + 24 B per
  property (75 B + 8 without; +1 B for `home_change` with a home hold).
- **`change_sums: true`** (or `{by: [...], products: [[a, b], ...]}`; needs
  `holds`) sums, for every confirmed event that adds to `count`, the change of each
  `log_properties` name (and `z` in 3-D) from the interval's level crossing to the
  decision, logged hold or not, also without `log` and `stream`. `by` (default the
  item's) must be a subset of the item's `by`, `products` default to the square of
  every property. Every property needs quantum and max; the change bound is
  `statistics.quantities.change_<p>: {max}`. Refused in 2-D without
  `log_properties`.
- **Interval state memory:** `log_instants` or `change_sums` keeps, per particle,
  `(48 + 8 × n_properties) × entries × levels` B (17 entries, 1 level, 2
  properties: 1088 B per particle, about 3.9 GB per 3.57 M particles, twice in the
  estimate for the checkpoint copy, and in every restart). With many entries,
  check `kelp info` and `max_memory_gb` before adding the key to more than one
  item.
- **Sizing `pending_capacity`** (default `1.0` records per particle; allocated
  only when at least one hold has `days > 0`): a particle can wait on several
  levels and offsets at once. On the 17-level × 3-offset benchmark with a 1-day
  hold, step 7 already needed 1.17 records per particle and the default `1.0`
  stopped the run with the resume hint — that benchmark uses `4.0`. Size above
  the expected simultaneous active holds per particle (check the high-water
  line printed per generation in a probe); if a run stops on capacity, resume
  from the last restart with a larger `pending_capacity` — it is excluded from
  the compatibility record.

## Excursions beyond a level (`field_excursions`)

Counts every interval a particle spends on one side of a level of a static field,
by its duration and the largest offset it passed, in a dense histogram: excursion
statistics in the run, without streams or trajectories.

```yaml
    - name: excursions
      type: field_excursions
      field: dist_front                     # a statistics.fields entry on a lon-lat grid
      levels: [0.0]                         # default [0.0]
      offsets: [10.0, 25.0, 50.0, 100.0]    # 1–64, > 0, strictly increasing, field units
      duration_edges_days: [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 430]   # 2–257 edges, >= 0
      by: [label, side, release_side]       # field, level, side, release_side, label,
      labels: basins                        #   depth, window, cohort, age, class, group
```

- An interval begins at release (or after a gap, or at resuspension; `begin` =
  `start`) or at a level crossing (`begin` = `crossing`) and ends at the next
  crossing, a gap, a stranding, an exit, or expiry (`end` = `crossing`, `gap`,
  `beached`, `outside`, `expired`). The array `intervals` has the `by` dims, then
  `begin`, `end`, `duration` and `offset` (bin 0: no offset passed); an interval
  with a key outside its bins goes to `intervals_outside`; `weighted: true` adds
  the twins.
- `side` is the side of the interval, `release_side` the side at the release
  position: the excursions away from where the particles started are the cells with
  `side != release_side`. `label` is taken at the interval's begin (one layer, or
  `label_per_entry: true` with one layer per entry; a several-layer set without it
  is refused), `depth`, `window` and `age` at its end.
- Only ended intervals are counted; the intervals still open at the store's end are
  only a number in the generation line (`<item>: open intervals <n>`). When the
  long intervals matter, close everything inside the run with `time.max_age_days`
  (below).
- Each key multiplies the bins: by default start from the keys the question needs
  and read the bins and bytes in `kelp info` (17 entries × 6 labels × 2 sides × 10
  durations × 10 offset bins × 5 ends × 2 begins = 204 000 bins, 1.6 MB; a monthly
  window over 14 months and 18 cohorts makes it 411 MB). State: `2E + 18EK` B per
  particle (`+ 4EK` with `label`), plus the checkpoint copy. Refused with a derived
  label, a HEALPix field and a periodic window.
