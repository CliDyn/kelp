# In-run statistics (`statistics:`)

Read when adding, editing or reviewing the optional sixth top-level section
`statistics:`. Unlike the other five sections it refuses every unknown key,
wrong type and explicit `null` at load, naming the dotted path of the key.
Authoritative key reference: `docs/configuration/statistics_section.md` §7; what each item counts
and how to read the store: `docs/statistics.md` and `kelp-analysis`
`references/in-run-statistics.md`; template: `examples/config_statistics.yaml`.

## Definitions and item structure

Named definitions live at the top level (`grids`, `labels`, `depth_bins`,
`age_bins`, `windows`, `cohorts`, `fields`, `references`) alongside
`output_path`, `max_memory_gb`, `job`, `trajectories`, `headroom`, `weights`,
`variables`, `derived`, `quantities`, `beyond_max`, `groups`, `classes`, `end_record`,
`seed_grid`, `pairs`, and `items`.

Every item names the definitions it uses. For most `by` keys, reference and
key are paired strictly (`grid` ↔ `cell`, `labels` ↔ `label`, `depth_bins` ↔
`depth`, `window` ↔ `window`, `age_bins` ↔ `age`; `cohort` needs `cohorts`;
`group` needs `groups`; `class` needs `classes`; `pair_separation` needs `pairs`), and a key without its reference
or a reference without its key is refused. Item-specific exceptions:
- `regions` requires `labels` directly (never `label` in `by`) and takes
  `duration_bins` independently of `age` in `by`.
- `age_moments` takes `ages_days` or `age_bins` directly (never `age` in `by`),
  and `field_index` in `by` requires `across`.
- `face_transports` requires `grid` (a lon-lat grid, not paired with `cell` in `by`) and
  takes `by` from `window`, `cohort`, `class` and `group` only.
- `by` is optional (default `[]`) on `field_events`, `field_excursions`, `regions`,
  `age_moments`, `pair_separation` and `face_transports`; `along_path` takes no
  `by` at all, and `budget` must have `window` in its `by`. `by: group` is accepted on every item type that takes
  `by` when `statistics.groups` is set, and `by: class` on the same types
  (except `pair_separation`) when `statistics.classes` is set.

```yaml
statistics:
  trajectories: {sample: 0.02, seed: 1}  # all (default) | none | {every_nth: N} | {sample: p, seed: s}
  variables: [thetao]                    # scalars read for statistics only (not written to tracks)
  quantities:
    thetao: {quantum: 0.001, max: 45.0}  # required (quantum + max) for scalars in sums
    cross_dist: {quantum: 100.0, max: 5.0e+6}  # required (quantum + max) for across/along fields
  grids:
    box_grid: {lonlat: {lon: [-40.0, 0.0, 0.25], lat: [50.0, 70.0, 0.25]}}   # cell EDGES
  labels:
    basins:
      grid: box_grid
      boxes:
        west: [-40.0, -20.0, 50.0, 70.0]
        east: [-20.0, 0.0, 50.0, 70.0]
  fields:
    ssh_mean: {grid: box_grid, file: ssh_mean.nc, var: zos}                  # lonlat grid only
    cross_dist: {grid: box_grid, file: cross_dist.nc, var: dist}             # lonlat grid only
  references:
    mean_uv: {grid: box_grid, file: mean_uv.nc, u: uo, v: vo}                # + depth_bins in 3-D
  windows:
    month: {every: 1M}                   # calendar windows need a calendar time axis
  age_bins:
    daily: {every_days: 1.0, max_days: 30.0}
  groups:
    file: groups.nc                      # NetCDF from a first pass (write_groups); read every leg
    var: group
  items:
    - name: presence
      type: counts
      by: [cell, window, group]
      grid: box_grid
      window: month
    - name: section
      type: crossings
      by: [line, direction]
      log: true
      log_properties: [thetao]           # interpolated to (g, frac); no quantities entry needed
      lines:
        inline:
          - name: s1
            coords: [[-30.0, 60.0], [-10.0, 62.0]]
    - name: where_after                  # each particle once per age, at the step it reaches it
      type: snapshots
      by: [cell, group]
      grid: box_grid
      ages_days: [30.0, 90.0]            # whole steps of numerics.dt, strictly increasing
    - name: mean_fields
      type: sums
      by: [cell, window]
      grid: box_grid
      window: month
      every_steps: 4                     # cost lever: sample every N-th step
      quantities: [u, v, thetao]
      products: [[u, u], [v, v]]
    - name: fronts
      type: field_events
      field: ssh_mean
      levels: [-0.2, 0.0, 0.2]
      by: [hold, level, direction, window]
      window: month
      pending_capacity: 4.0              # records/particle; size above simultaneous active holds
      holds:
        - {offset: 0.05, days: 0.0, log: false}
        - {offset: 0.05, days: 7.0, hold: side, candidate: first, log: true}
    - name: basin_stays
      type: regions
      labels: basins
      duration_bins: daily
      by: [window, group]
      window: month
      per_particle: true                 # 50 B per particle and region; check max_memory_gb
      log: true
      log_properties: [thetao]           # start sample for release entry, step-end sample otherwise
    - name: spread
      type: age_moments
      ages_days: [1.0, 5.0, 10.0, 30.0]  # whole steps of numerics.dt, cap 4096 (or age_bins)
      by: [group]
      displacement: true
      across: cross_dist
      velocity: true
      reference: mean_uv
      davis: true
```

## Grids, 3-D and periodic-window refusals

- `lonlat` `[start, stop, step]` are cell edges; a file of cell centres goes in
  as `lonlat: {file: path}` (centres −85.000 … 1.000 at 0.025° = edges
  `[-85.0125, 1.0125, 0.025]`).
- **3-D only:** `depth` in a `by`, `horizon_crossings`, a line `depth_range`,
  `release_depth` in `cohorts.by`, `w`/`z` in `sums` or `log_properties`, and
  `depth_bins` on a `references` entry (`references.<n>.depth_bins` is required
  in 3-D and refused in 2-D; `w` is refused on sigma meshes), a
  `face_transports` item with `down` or `vertical.depth_bins`, `delta_z` in
  `sums` and `z` in `change_sums.products` (a 2-D `change_sums` needs
  `log_properties`).
- **Periodic windows:** `crossings`, `horizon_crossings`, `field_events`,
  `field_excursions`, `regions`, `age_moments` and `face_transports` are refused
  with `numerics.periodic_lon` or `numerics.periodic_lat`.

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
  (FESOM2, FESOM 1.4, FESOM-C, NEMO with `ln_eos80`, MITgcm default) `theta` is potential
  temperature and `salinity` is practical salinity (using Reference Salinity in
  place of Absolute Salinity, up to ~0.007 kg m-3 in the Southern Ocean); under
  `teos10` (NEMO with `ln_teos10`, MITgcm TEOS-10) `theta` is Conservative Temperature and
  `salinity` is Absolute Salinity taken directly (`sigma2_teos10_ct_sa`). Set
  `data.ts_convention` from the model run's namelist or documentation (file
  labels cannot decide it: some stores call the salinity "practical salinity"
  with units `g/kg` either way); a wrong choice biases sigma2 by about 0.02 to
  0.17 kg m-3 (0.13 at CT 10 °C, SA 35 g/kg). `theta` must carry a `units`
  attribute `K`, `kelvin`, `Kelvin` (minus 273.15) or `degC`, `deg_C`,
  `degree_C`, `degree_Celsius`, `degrees_Celsius`, `celsius`, `Celsius`, `C`;
  any other or none is refused before output and by `kelp info`. Salinity units
  are not checked.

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

## Labelled regions (`regions`)

Tracks entries, exits, first entries, and stay durations of labelled regions at
step ends (`ALIVE` inside a label; `BEACHED` and `OUTSIDE` are in no region).

- Required: `labels: <name>` (not paired with `by: label`). Optional `by` from
  `[cohort, window, age, class, group]` (default `[]`).
- `source_labels`: a labels name (uses its single layer) or `{labels: name,
  layer: k}`; default `{labels: <item's labels>, layer: 0}`. The pre-step
  source label is looked up on `source_labels`' own grid; special sources
  `none`, `released_inside`, `resuspended` are appended after the source
  labels.
- `duration_bins`: optional `statistics.age_bins` name; bins completed stay
  durations `(n_exit - n_entry) * dt` at the EXIT instant.
- `first_entries` (default `true`) and `first_entry_ages_days: [lo, hi]`
  (`0 <= lo < hi`, half-open `[lo, hi)` in days; refused when `first_entries:
  false`).
- `per_particle` (default `false`): keeps a 9-column `(particle, region)`
  summary table (`first_entry_n`, `first_source`, `first_exit_n`,
  `first_cause`, `last_entry_n`, `last_exit_n`, `steps_inside`, `entries`,
  `inside`; **50 B per particle and region** plus a checkpoint copy — check
  against `max_memory_gb` when `P * R` is large). Open stays (`16 B` per
  particle and layer) are always tracked and written as an end-of-store table.
- `log` (default `false`; 63 B + 8 per property per row) and optional
  `log_properties` (requires `log: true`; start sample for an entry by release,
  step-end sample otherwise). `weighted` (default `false`).
- **Domain size for residence / exposure studies:** a crop boundary kills
  particles as `OUTSIDE` instead of letting them leave and return; size the
  domain larger than the regions being measured.

## Moments at listed ages (`age_moments`)

Accumulates fixed-point sums and products once per particle at each listed age
for dispersion, cross-field spreading, lagged velocity autocovariance, and
Davis (1991) diffusivity.

- **Ages (exactly one required):** `ages_days: [d1, ...]` (strictly
  increasing, whole steps of `numerics.dt`, cap 4096) or `age_bins: <name>`
  (uses the upper bin edges `every_days * (k + 1)`, 1–4096 bins, whole steps
  of `dt`).
- Optional `by` from `[cohort, class, group, field_index]` (default `[]`;
  `field_index` requires `across`).
- **Blocks (at least one of `displacement`, `across`, `velocity` required):**
  - `displacement: true` — zonal/meridional displacement `(dx, dy)` in metres
    from release with an int16 antimeridian turn counter (2 B per particle of
    checkpointed state). Uses `dx`/`dy` quanta (defaults `100.0` m, max
    `5.0e7` m).
  - `across: <field>` and optional `along: <field>` (`along` requires `across`
    and the same `field` dim size) — static `lonlat` fields; **BOTH MUST
    declare `{quantum, max}` under `statistics.quantities.<field>`** in the
    field file's units. Each particle's release field entry `k0` (minimizing
    `|F_k(x_release)|`) and release values are recomputed from the release
    positions at every start (20 B per particle of scratch, never checkpointed).
  - `velocity: true` — release velocity (`u_release`, `v_release`, int32, 8 B
    per particle of checkpointed state, sampled at the start of the release
    step) and step-end velocity at each age. Optional `reference: <name>`
    (requires `velocity: true`) switches to integer-difference eddy velocity
    against that reference.
  - `davis: true` (requires both `displacement: true` and `velocity: true`) —
    cross-products between `(u_r, v_r, u_t, v_t)` and `(dx, dy)` plus marginals
    over the matched Davis sample set.
- `weighted` (default `false`).

## Particle groups (`statistics.groups`) and two-pass runs

Splits any item type that takes `by` by a per-particle integer group assigned
after a first pass (e.g. fate, region reached, crossing parity). The simplest
fate split comes from the end record of the first pass (`statistics.end_record:
true`; see below): `write_groups(path, res, res.table("_set")["end_status"].values)`
gives the groups 0 (still mobile or never released at the end), 1 (beached) and
2 (outside), plus the codes of `expired` (with `time.max_age_days`) and
`settled` / `retired` when declared by the run's modules (read names from
`end_status_codes`).

- `statistics.groups: {file: path, var: name}` points at a NetCDF file with
  1-D integer `particle` (global index), optional `job`, and non-negative int32
  group variable `var` — normally written from a first-pass store by
  `kelp.statistics.analysis.write_groups`.
- `by: group` is accepted on every item type and refused without
  `statistics.groups`. The `group` coordinate always holds the sorted distinct
  values of the WHOLE file (also in shards, which read only their own
  `[particle_offset, particle_offset + n_particles)` slice).
- **Never checkpointed:** the file is re-read on every leg; its SHA-256 enters
  provenance and is checked on resume. When the file carries `trajectory_key`,
  the second pass verifies:
  - the trajectory key (mesh, velocity/eta stores and stamps, `dt`, integrator,
    temporal settings, `on_exhausted`, diffusion + seed, beaching + dry-mask
    variable, rotation, and the `modules` section when configured — ignoring job
    time keys and the value of a set `time.max_age_days` (only whether it is set
    counts), `sample_vars`, `sample_interp` unless a module samples a primary
    scalar, `ncinput_scalars` unless beaching reads a dry mask, a module
    samples a primary scalar, or `diffusion.enabled` and `diffusion.az_enabled`
    are true with `diffusion.var_az` set, and `kelp_version`);
  - the job entry (`n_particles`, clock origin `t_g0_hex`, and
    `release_fingerprint` when present — covering the fifth seed column too when
    a module property declares `initial_from="seed_weight"`);
  - `kelp_version` — a difference emits one `RuntimeWarning` naming both
    versions (not refused). A file without `trajectory_key` is accepted with
    one `RuntimeWarning`.

## Hash classes, end record, `budget`, `along_path`, positions at ages

```yaml
statistics:
  classes: {count: 16, seed: 7}         # by: class on dense items; class = hash mod K
  end_record: true                      # fate of each particle in tables/_set
  seed_grid: {shape: [200, 300]}        # or [levels, rows, columns]; per pulse, C order
  grids:
    box_grid: {lonlat: {lon: [-40.0, 0.0, 0.25], lat: [50.0, 70.0, 0.25]}}
  labels:
    basins:
      grid: box_grid
      boxes: {west: [-40.0, -20.0, 50.0, 70.0], east: [-20.0, 0.0, 50.0, 70.0]}
  windows:
    month: {every: 1M}
  variables: [thetao]
  items:
    - name: fate_budget
      type: budget
      by: [window, class]               # window required; cohort, class, group optional
      window: month
    - name: path
      type: along_path                  # no by, no weighted; at least one of the four keys
      path_length: true
      extrema: [z, thetao]              # z, u, v, w, statistics.variables, single-entry fields
      exposure: {labels: basins, decay_per_day: [0.0, 0.1]}
      surface_contact: {depth: 10.0}    # or {mld: <a statistics.variables name>}; 3-D only
    - name: where_after_pp
      type: snapshots
      by: [cell]
      grid: box_grid
      ages_days: [10.0, 30.0]
      per_particle: true                # positions table, 25 B (17 B in 2-D) per particle and age
```

- **Hash classes** (`statistics.classes: {count: K, seed: s}`, `2 <= K <= 64`,
  both keys required): each particle's class is a hash of `(seed,
  statistics.job, global index)` modulo `K`, recomputed at every start (1 B per
  particle, never checkpointed), the same in shards, legs and the unsharded run.
  `by: class` then splits the item `K` times (every array with the key is `K`
  times larger: check `kelp info` bytes), and `class_spread` after the run gives
  the total or ratio with its standard error. By default take `K` from 10 to 20
  when the standard error is the goal (fewer classes give a noisy error, more
  classes cost memory without a better estimate); the spread measures the
  sampling of release points and times by the particles, not the variability
  of the flow.
- **End record** (`statistics.end_record: true`): adds to `tables/_set` per
  particle `end_n`, `end_status` (0 `none`, 1 `beached`, 2 `outside`, plus
  `expired` with `time.max_age_days` and `settled` / `retired` when declared by
  the run's modules; read names from `end_status_codes`), `end_reason`
  (when failure reasons are tracked), `end_lon`, `end_lat`, `end_z` and
  `resuspensions`: the outcome that stands at the store's last covered step (a
  return from an immobile status to a mobile status clears it). 38 B per
  particle (37 B without the reason) plus its checkpoint copy.
- **`budget`**: at every sampled step end every particle of the run (released or
  not) adds 1 to `count` by its post-step status (`not_released`, `alive`,
  `beached`, `outside`, plus `expired` with `time.max_age_days` and each
  declared module status `surfaced`, `settled`, `retired`) and its `by` keys; keys `window` (required, also in
  `by`), `every_steps`, `every_steps_origin`, `weighted`. No
  `min_follow_up_days`. A window as long as one step
  (`{every_days: <dt / 86400>}`) gives the per-step budget.
- **`along_path`** (a table, one row per particle; no dense arrays, no `by`, no
  `weighted`): `path_length: true` (`path_m`, `path_vertical_m` in 3-D);
  `extrema: [...]` (1–16 distinct names from `z`, `u`, `v`, `w`, the names of
  `statistics.variables` and of single-entry `statistics.fields`; a name that is
  both a variable and a field is refused; `z` and `w` need a 3-D run, `w` is
  refused on sigma meshes); `exposure: {labels, layer, decay_per_day}`
  (`layer` exactly when the labels have more than one layer; 1–16 decay rates
  per day, finite, >= 0, strictly increasing; `0.0` gives the plain time
  inside); `surface_contact` with exactly one of `depth` (>= 0 m) and `mld` (a
  name of `statistics.variables`), 3-D only. Refused with a periodic window.
  Per particle: 16 B for the path length (8 B in 2-D), 32 B per extremum,
  `8 * R * D` B for exposure (R regions, D decay rates), 28 B for contact, plus
  the checkpoint copy.
- **Positions at ages** (`per_particle: true` on a `snapshots` item): a table
  `(particle, snapshot_age)` of `lon`, `lat`, `z` (3-D) and `state` at each
  particle's age step, and the release columns `release_lon`, `release_lat`,
  `release_z`, `release_n` in `tables/_set`. 25 B per particle and age (17 B in
  2-D) plus the checkpoint copy (5 M particles × 8 ages ≈ 1 GB before the copy).
- **`seed_grid`** (`{shape: [rows, columns]}` or `{shape: [levels, rows,
  columns]}`, rows and columns >= 2, levels >= 1; one integer is refused) records
  the seed lattice for `ftle`. The seed file must be written in that C order:
  levels slowest, then rows, columns fastest, one pulse of the lattice per
  `time.n_pulses`. The run checks only that the product times `time.n_pulses`
  equals the particles of the full run, not the order: never run
  `utils/sort_seeds.py` on a seed file whose lattice is declared (sorting
  destroys the lattice order without any refusal; shuffle-free sharding with
  `utils/split_seeds.py` keeps it). A shard needs `shards_meta.npz` beside its
  seed file (written by `utils/split_seeds.py`), or the key is refused.

## Derived band labels (`labels` with `derived`)

A band or side label evaluated per particle from a static signed field (a signed distance to
a front or a contour, in the field's units), with no label raster in memory:

```yaml
statistics:
  grids:
    front_grid: {lonlat: {lon: [-60.0, 0.0, 0.05], lat: [-70.0, -40.0, 0.05]}}
  fields:
    dist_km: {grid: front_grid, file: signed_distance.nc, var: dist_km}   # (lat, lon) or (field, lat, lon), signed km
  labels:
    band_50km:
      derived: {field: dist_km, band_km: 50.0, combine: side}   # side | label | "2*label+side"
  items:
    - name: band_counts
      type: counts
      by: [label]
      labels: band_50km
```

- `field` names a `statistics.fields` entry (one label layer per entry), `band_km` is the
  half-width (> 0, finite), `combine` one of `side` (0 or 1), `label` (the segment) or
  `"2*label+side"`; `entry_labels` (optional, refused with `combine: side`) names a gridded
  label on the same grid with one layer per field entry, else the segment is the layer index;
  `grid` is optional (the field's grid). A particle is outside the band (`-1`) when `|v| >
  band_km`, when `v` is NaN, or when its segment is negative; `|v| == band_km` is inside,
  `v >= 0` is side 1.
- **Accepted** by `counts` (an out-of-band particle is skipped, not counted in `outside`),
  `snapshots` and `failures` (out-of-band observations go to `outside`), `regions`
  (`labels` and `source_labels`) and `along_path` `exposure.labels`. **Refused at load** by
  `sums`, `field_events`, `field_excursions`, `horizon_crossings` `area.labels`, `cohorts.release_label`, and as
  the `entry_labels` of another derived label.
- **Not bit-identical to a precomputed band raster:** the derived label classifies the
  bilinearly interpolated field value at each particle's position, a raster classifies grid
  cells, and `counts` skips `-1` where a raster's no-label cells would land in `outside`.
  By default take the derived label when the raster would be large (many layers on a fine
  grid: 17 layers on a 0.025° grid of 360° × 50° are about 2 GB of int32 label map); keep a raster when results must
  match an earlier raster run. The field interpolation is shared with `field_events` and
  `age_moments` items that read the same field. `kelp info` prints each derived label's
  field, band width, combine rule and entry labels (`docs/statistics/places.md` §5.3).

## Particle pairs (`statistics.pairs`) and `pair_separation`

How fast neighbouring particles separate: relative dispersion, separation histograms,
finite-size Lyapunov exponents (FSLE) and scale-to-scale exit times of particle pairs, at
every step of the run.

```yaml
statistics:
  pairs: {max_cluster: 2}                # clusters from the sixth seed column; 2 = pairs only
  items:
    - name: pair_spread
      type: pair_separation
      by: []
      ages_days: [1.0, 5.0, 10.0, 30.0]  # whole steps of numerics.dt
      separation_bins_km: [0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0]
      moments: true                      # relative_dispersion
      scales_km: [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]   # FSLE scales, strictly increasing
      tau_bins_days: [0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]
      log: true                          # passage rows: exit_times, fsle(estimator="mean_inverse_tau")
```

- **Seeds:** the cluster id is the SIXTH seed column (`lon lat depth release_sec weight
  cluster`, every column written on every row; the weight is read only with
  `statistics.weights`), a whole number ≥ 0; 0 = unpaired. Particles with the same positive
  id form one cluster of 2 to `max_cluster` members (`2 <= max_cluster <= 8`, default 2),
  and every unordered pair of a cluster is a pair; a pulsed release repeats the column per
  pulse, pairs stay inside their pulse. A cluster of one member, or above `max_cluster`, is
  refused at start, and so is a cluster whose members differ in release step (the 4th
  seed column), cohort or group. The pair list is recomputed at every start from the seed file and
  compared by digest: a resume or a legs merge with another column is refused.
- **The item:** at least one of `separation_bins_km` (2–4097 edges, half-open bins),
  `moments: true` and `scales_km` (2–64 scales > 0); `ages_days` is required with the
  first two and refused without them; `tau_bins_days` and `log: true` need `scales_km`.
  `by` takes `cohort` and `group` only (no `class`, no `window`, no `weighted`). The
  separation is the great-circle distance on the sphere of 111,120 m per degree (horizontal
  only, also in 3-D), quantum 100 m, max 2.1 × 10⁷ m by default.
- **Who is counted:** a pair is active while both members are ALIVE before and after the
  step; it closes for good at the first step end where either is not, with cause
  `outside`, else `expired` (with `time.max_age_days`), else `beached`. Closed pairs are
  counted in `closed` by cause at every listed age, never in `n` or the histogram. Scales
  at or below the release separation count as passed at the start and begin no exit time.
- **Shards:** `utils/sort_seeds.py --keep-pairs` then `utils/split_seeds.py --keep-pairs`;
  a shard of a run with `pairs` whose `shards_meta.npz` was written without `--keep-pairs`
  is refused (kelp-experiment `references/performance-and-sharding.md`).
- **Memory:** 28 B of checkpointed state per pair (plus its checkpoint copy), a 16 B pair
  index (not checkpointed) and 17 B of per-step scratch per pair; passage rows 39 B each. `kelp info` reads the sixth column as
  the run does (the shard rule and every refusal included) and prints the `pairs:` line and
  the item's bins and bytes ("known at run start" without the seed file): check it there.
- **Reading:** `relative_dispersion`, `fsle` and `exit_times` in
  `kelp.statistics.analysis` (kelp-analysis `references/in-run-statistics.md`).

## Transports through grid faces (`face_transports`)

Every step of every particle is walked from its start cell to its end cell one grid line
at a time, and each crossed line adds +1 or −1 to its face: the signed crossings of the
faces of a lon-lat grid. With seeds weighted by their volume transport (`utils/seed_by_transport.py`,
kelp-run `references/seeds.md`) the weighted faces are the transport through every face;
the divergence of each cell and the barotropic and overturning streamfunctions follow after
the run (kelp-analysis `references/in-run-statistics.md`).

```yaml
statistics:
  weights: {quantum: 0.01, units: m3 s-1}     # the fifth seed column, m3 s-1 from seed_by_transport
  grids:
    flux_grid: {lonlat: {lon: [-180.0, 180.0, 1.0], lat: [-80.0, 80.0, 1.0]}}   # cell EDGES: a full turn
  depth_bins:
    layers: [0.0, 100.0, 500.0, 1000.0, 6000.0]
  windows:
    month: {every: 1M}
  items:
    - name: flux
      type: face_transports
      grid: flux_grid                 # required: a lon-lat grid (HEALPix refused)
      faces: [east, north, down]      # default [east, north]; down needs vertical.depth_bins
      vertical: {depth_bins: layers}  # optional; or {variable: sigma0, edges: [26.0, 27.0, 27.5, 28.0]}
      by: [window]                    # optional: window, cohort, class, group
      window: month
      weighted: true
```

- **The grid.** `grid` names a lon-lat grid of `statistics.grids` (a definition or a grid
  file); a HEALPix grid is refused because its pixels have no faces along coordinate lines.
  The faces lie on the grid's edges, so by default put an edge on every meridian, parallel or
  depth the transport is wanted through. A grid whose longitude edges span 360° (within
  10⁻⁹ of a turn, judged from the built edges) is a **full turn**: its last edge is its first
  one turn on, so `lon_edge` has `nlon` entries; any other grid is regional, `lon_edge` has
  `nlon + 1` entries, and a step that leaves it crosses the edge it leaves through.
- **`faces`**: a non-empty list from `east` (the lines of longitude, positive toward larger
  longitude), `north` (the lines of latitude, positive northward) and `down` (the depth
  edges, positive downward), each once; stored in that order whatever the listed order.
  `down` needs `vertical.depth_bins` and a 3-D run.
- **`vertical`** (optional) takes exactly one of `depth_bins` (a name of
  `statistics.depth_bins`; 3-D only) and `variable` with `edges` (a name of
  `statistics.variables` and at least two finite, strictly increasing numbers; `edges` with
  `depth_bins` is refused). The vertical bin of an `east` or `north` face is the walk's depth
  bin with `down`, else the depth interpolated at the crossing, or the scalar interpolated at
  the crossing between the particle's step-start and step-end samples (a NaN at either end
  has no bin). A scalar axis needs a scalar the model writes: a density axis needs a density
  variable in the data.
- **Signs and `outside`:** a face holds the crossings toward larger longitude, latitude and
  depth minus those the other way, in physical time, also in a backward run; `weighted: true`
  adds the twins `east_weight`, `north_weight`, `down_weight` that sum the particle's weight
  with that sign. A crossing without a face (outside the grid, outside the vertical bins, or a
  `by` key of −1) adds 1, unsigned, to `outside` of its family (`outside_weight`: the absolute
  weight). Eligible steps are those of a line crossing: ALIVE before the step, ALIVE, BEACHED
  or EXPIRED after it, and moved.
- **Memory and format:** 8 B per element of every array (the `outside` entries and the weight
  twins included; the twins double it) times the `by` dims, no per-particle state, and 48 B
  per particle of per-step scratch (not checkpointed). From the tests: a 1° global grid
  with 50 depth bins and the three families is 9 802 800 bins, 78 422 424 B (twice that
  weighted). `kelp info` prints the grid (`nlat x nlon`, full turn or regional), the vertical
  axis (`N depth bins (walk)`, `N depth bins (at the crossing)`, `<variable> N bins (at the
  crossing)` or `no vertical axis`), the faces, the bins per family and the bytes; the run's
  summary prints the same bins and bytes. The item makes the store format 2. Shards, legs
  and jobs add its arrays (the window axis of a jobs merge is the union of the jobs' windows).
- **What it gives and what not:** the faces are geographic, not the model's: the result is the
  transport carried by KELP's trajectories, exact as bookkeeping and as free of divergence as
  the trajectories conserve volume (interpolated node velocities do not conserve volume
  exactly; side-velocity C-grid paths (NEMO, MITgcm) do by their flux scheme). One pass sums every trajectory,
  also those still under way at the end of the run: by default add a second pass with
  `statistics.groups` and `group` in `by` when the transport of complete paths or by fate is
  wanted (kelp-experiment, two-pass campaigns).

## The first line reached (`crossings` with `first_of_set`)

`first_of_set: true` on a `crossings` item keeps, per particle, the first crossing of **any**
of the item's lines: which of several sections each particle reaches first, and with weights
the transport from each source to each first section.

```yaml
    - name: gates
      type: crossings
      by: [line, direction]           # the keys of the first hit too (cohort, window, class, group, ...)
      lines: {file: gates.geojson}
      first_of_set: true              # default false
      weighted: true                  # adds first_hit_weight and first_hit_outside_weight
```

- The first hit is the first crossing the item keeps (inside its line's `depth_range`,
  whatever the bins), in the run's order of steps and, within a step, by `frac`, then piece
  (attribute `first_hit_order`); in a backward run the run's order is the reverse of physical time. A
  later crossing never changes it, but every crossing is still counted in `count`.
- Table columns along `particle` (`res.table(item)`): `first_hit_line` (int32, index into
  the item's `line` coordinate, which is always written with the key), `first_hit_g` (int64),
  `first_hit_frac` (float64), `first_hit_direction` (int8, 0 / 1 in physical time as the
  rows); "none" is −1 / −1 / NaN / −1. Dense arrays: `first_hit` (the dims of `count`) and the
  scalar `first_hit_outside` (a hit with a `by` key of −1), so `first_hit.sum() +
  first_hit_outside` is the number of particles with a hit.
- Memory: 21 B per particle, checkpointed (plus its checkpoint copy); `kelp info` and the run's
  summary end the item's line with `; first line reached: 21 B per particle`. A restart
  without the first-hit columns is refused, naming the column. `first_of_set: false` writes
  nothing extra but still makes the store format 2.

## Runs with a maximum age (`time.max_age_days`)

The key needs nothing in the `statistics:` section; the statistics pick it up from the run.
A particle released at step `r` moves in steps `r … r+N−1` and is EXPIRED from step `r+N`
on, so every item sees it ALIVE at age `N` (a `snapshots` or `age_moments` age equal to the
maximum age counts it at its position) and treats `expired` as an end state of its own:

- `failures` gains `alive_to_expired` and `beached_to_expired`; `snapshots` and
  `age_moments` count it in `ended` under `expired` at every listed age above `N`; `budget`
  gains the status `expired`; `regions` closes an open stay with cause `expired`;
  `field_events` closes its pending passes as unresolved `expired`; `field_excursions`
  ends its open intervals with `end` = `expired`; `pair_separation` closes its pairs
  with cause `expired`; the end record writes `end_status = 3` (`expired`, before
  any declared `settled`/`retired` codes in `end_status_codes`).
- **Closing everything at the store's end.** The expiry happens only when step
  `r + N` is in the run (`r + N <= last step`); otherwise pending passes, open stays
  and open intervals stay open (right-censored). When the statistics should hold no
  open state at the end, by default give the run one step more than the motion: a
  release at step 0 with `max_age_days: 426` at `dt = 3600` s (N = 10224) runs
  `n_steps: 10225`; the last step moves nothing and closes everything, and the
  forcing must reach that one step further. A release cut by the end of the data
  takes `max_age_days` = the whole days available after its release minus 1 and
  `n_steps = 24 × max_age_days + 1` at `dt = 1 h`. The age must be a whole number of
  steps: 425.96 d at `dt = 3600` s is refused.
- Ages listed beyond the maximum age find every particle in `ended`: by default keep
  `ages_days`, `age_bins` and `first_entry_ages_days` at or below `max_age_days` unless the
  `ended` counts are the point.
- Every array with an end-state dim is one entry wider (`failures` two), 8 B per row of
  such an array; the per-particle state and the restart do not grow (`kelp info` and the
  start-up estimate count it).
- The key is part of the compatibility record only when set: a resume, a `legs` or a
  `shards` merge that adds, removes or changes `time.max_age_days` (or `dt`) is
  refused, and a store written without the key keeps its byte-identical layout. A
  `jobs` merge accepts different values when every job sets the key (one release per
  job, each with its own age); a job with it and one without are refused.

## Sea-ice runs (`modules.sea_ice`)

- In `mode: pure`, `modules.sea_ice` declares `RETIRED` (status 8) with reason
  `ICE_ABSENT` (5) and, when `landfast: true`, `LANDFAST` (9). In
  `mode: two_state`, it declares `SURFACED` (status 6) with reason `FROZEN_IN`
  (11) and, when `landfast: true`, `LANDFAST` (9). In both modes, the six item
  types not yet extended for module statuses (`field_events`, `field_excursions`,
  `regions`, `age_moments`, `along_path`, `pair_separation`) are refused;
  `budget`, `counts`, `snapshots`, `failures`, `crossings`, `horizon_crossings`,
  `face_transports`, `sums`, and `statistics.end_record` run.
- `failures` maps post-step reason codes through the run's declared `reason`
  coordinate (`0 1 2 3 4 5` or `0 1 2 3 4 5 9` in pure mode; `0 1 2 3 4 11` or
  `0 1 2 3 4 9 11` in two-state mode; codes, not 0-based indices), appends
  `beached_to_retired` in pure mode, and appends `beached_to_surfaced` last in
  two-state `landfast: true` runs (a landfast particle released back into mobile
  sea ice). Stores with different `reason` coordinates cannot be merged.
- Horizontal-velocity quantities (`u`, `v`, `u_eddy`, `v_eddy` and their
  `delta_`/`change_` forms in `sums.quantities`, `log_properties`, and
  `along_path.extrema`; `age_moments` with `velocity` or `davis`;
  `statistics.references`; and `kelp.statistics.FlowSampler` /
  `sample_velocity`) are refused at load in both sea-ice modes (pure mode:
  masked primary velocity; two-state mode: velocity lock) as well as whenever a
  run has a `velocity_add` module (`docs/aux_streams.md` §9; `w` keeps its
  normal rules). In pure mode, listing `conc_var` in `statistics.variables`
  keeps it in the physics payload without writing it to trajectory output.

## Row properties, weights, trajectories and store format

- **Row properties (`log_properties`):** `crossings` (`log: true`),
  `horizon_crossings` (`log: true`), `field_events` (`log: true`, `stream` or
  `change_sums`), and `regions` (`log: true`) accept `log_properties: [<names>]`
  from `u`, `v`, `w`, `statistics.variables` and `statistics.derived`, written as
  float64 `prop_<name>` in physical
  flow sign (no `quantities` entry needed). On crossings, horizons and field
  events values are interpolated linearly to `(g, frac)`; on `regions` they are
  the start sample for an entry by release and the step-end sample otherwise.
- **Particle weights (static and dynamic):**
  - *Static:* `statistics.weights: {quantum: 0.001, units: Sv}` plus
    `weighted: true` on the items that should sum them; the weight is the FIFTH
    seed column (`lon lat depth release_sec weight`, depth and release_sec
    written, 0 allowed). Each weight is rounded to whole quanta: a weight ≥ 2⁵³
    quanta, or a non-zero weight that rounds to 0, is refused — pick the quantum
    from the smallest and largest weight. Weights for a transport through a
    section come from `utils/seed_by_transport.py` (kelp-run `references/seeds.md`):
    each is the volume transport a seed carries (m³ s⁻¹, ≥ 0, the sense of each
    crossing gives its sign), so set `units: m3 s-1` and a quantum well below
    the smallest weight.
  - *Dynamic:* `statistics.weights: {property: bgc_n, quantum: 1.0, max: 1.0e+6,
    units: individuals}` reads the weight at every step end from a `float64`
    record-scope `restart=True` property of an active module (such as `bgc_n` of
    `modules.bgc_traits`, `docs/bgc_traits.md`, or `oil_mass` of `modules.oil`,
    `docs/oil.md` — for `oil_mass`, `quantum` and `max` must match `oil`'s
    `mass_quantum_kg` and `mass_max_kg`, and `units: kg` is required). `max` is required with
    `property` and refused without it (`max >= quantum`,
    `rint(max / quantum) < 2^53`). No fifth seed column is required by the
    statistics (though `bgc_n` reads it optionally if present on all rows).
    `q = 0` is accepted on the dynamic path; any non-finite value or `|w| > max`
    stops the run (and is refused at start and in `kelp info`). The headroom
    term is `max(1, rint(max / quantum))` from the configuration — size
    `quantum` for the run's `headroom` and item types (`sums` multiplies by
    `i_max_q`). The interval items `regions`, `field_events`, and
    `field_excursions` refuse `weighted: true` with a dynamic weight.
  - `weighted` without `weights`, and `weights` without a weighted item, are
    refused at load.
- **Trajectory thinning:** `trajectories: {every_nth: N}` keeps global indices
  divisible by N; `trajectories: {sample: p, seed: s}` keeps each particle whose
  hash of `(seed, statistics.job, global index)` falls below the threshold of
  `p` (`0 < p <= 1`; `seed` an integer >= 0, required when `p < 1`; `p = 1` keeps
  every particle). The sample is by default the choice for a seed file written as
  a grid row by row (or any ordered seed file): it keeps about `p * P` tracks
  (binomially, not exactly; the run prints the number) with no stripes, the same
  selection in every shard as in the unsharded run, and another selection for
  another `job` or `seed`. `every_nth` stays when the owner wants exactly every
  N-th particle; on a gridded seed file pick N with no common factor with the row
  length then, or the kept tracks form stripes. Either way the thinned file holds
  the kept global ids in `trajectory` and `n_particles_run` in its attributes
  (`statistics_trajectories = "every_nth:N"` or `"sample:p:seed"`). A selection of
  no particle writes a Zarr store of zero trajectories and is refused for NetCDF
  output (use Zarr or `trajectories: none`).
- **Store, restart and format:** the store goes to `<trajectory stem>_stats.zarr`
  (set `statistics.output_path`, ending in `.zarr`, when the run writes no
  trajectories); with `checkpoint_freq > 0` the standalone restart
  `<store without .zarr>_restart.nc` (e.g. `tracks_stats_restart.nc`) lies
  beside it. In resume mode (`kelp run --resume`, `--max-wall` or `--stop-every`) that
  restart is the run's only checkpoint, and `--resume` finds it from the statistics
  destination: with an explicit `statistics.output_path` a changed `-o` alone still
  resumes the old run (and refuses the missing trajectory store) — change both for a
  separate run. A resumed job continues the SAME store in place (no `--kind legs` merge);
  the resume compares the run record and refuses a changed key by name: the statistics
  compatibility record, the `trajectories` selection and the trajectory format included
  (`numerics.output_float32` too: a float64 store is never continued in float32, nor the
  reverse; the statistics store does not depend on it).
  Free to change between jobs: `pending_capacity`, `max_memory_gb`, and the `numerics` keys
  `resume`, `max_wall_minutes`, `stop_every`, `checkpoint_freq`, `output_flush_every`,
  `prefetch_size`, `prefetch_background`, `shared_fields_dir`, `shared_fields_generation`.
  Keep both output paths as well: the checkpoint is found from the statistics destination,
  and the trajectory store must be the one the checkpoint names.
  While a resumed job runs, the checkpoint's generation stays on disk and the start-up
  estimate adds twice its dense bytes. Any of `variables`, `derived`, `quantities`,
  `beyond_max`, `fields`, `references`, `groups`, `classes`, `end_record`, `seed_grid`,
  `pairs`, a `sample` under `trajectories`, `sums`, `field_events`, `field_excursions`,
  `regions`, `age_moments`, `budget`, `along_path`, `pair_separation`,
  `face_transports`, `by: group`, `by: class`,
  `log_properties`, `first_of_set` on `crossings` (also `false`), `horizon_crossings` `log`
  or `snapshots` `per_particle` writes store format 2; a section without them keeps format 1 byte for byte.

## Checking with `kelp info` and memory sizing

Run `kelp info config.yaml` before launching: it validates field and reference
shapes and coordinates, `along`/`across` field dims, `source_labels.layer`,
prints each input's shape and bytes, the items' bins, quanta (`sums` and
`age_moments`), `field_events` levels/holds/distinct values/state/rows/
`pending_capacity`, `regions` regions×sources/state/rows, `age_moments`
ages/blocks/arrays/state, row properties, `snapshots` and `age_moments` ages
against a configured `numerics.dt`, the `weights:` line (from the seed file for
static weights, or property/quantum/max plus `start values:` and headroom check
without requiring a fifth seed column for dynamic weights),
the `groups:` line (group count from `group_values`, else "known at run
start"), the `classes:` line (an item with `class` in `by` has `K` times the
bins), the `end record:` bytes per particle, the `seed lattice:` line, the bytes
per particle of a table-only item (`along_path`: `table, N B per particle`; with
file-backed labels the exposure bytes need the label values), the positions
table of a `snapshots` item with `per_particle`, the `pairs:` line and the
`pair_separation` bins and bytes per pair, each derived label's field, band width and
combine rule, the `face_transports` grid, vertical axis, faces and bins per family, the
`first line reached` bytes of a `crossings` item with `first_of_set`, on the
`field_events` line the `interval state <B> B per particle (log_instants,
change_sums)` and the `change sums of <names> by [<keys>]` bins, bytes and quanta,
the `field_excursions` line (`item <name> (field_excursions, by [...]): ...` with
offsets, duration bins, end causes, bins and state), the `derived:` line of each
derived scalar (theta units only when `kelp info` opens the dataset), the `delta_*`
quanta on a `sums` line, and `statistics.variables` (with HEALPix store
assignments).

At start, the run prints the peak memory — dense arrays, per-particle state
(including `4 B` per particle for `groups`, `1 B` for `classes`,
`16 B * L + ceil(R / 8) + 50 B * R` for `regions` with `per_particle: true`,
`2 B` / `8 B` for `age_moments`, 38 B for the end record, the `along_path`
table bytes, 25 B (17 B in 2-D) per age for `snapshots` positions, 21 B for
`first_of_set`, the interval state of `log_instants` / `change_sums`, 1 B per entry,
level and home hold, and `2E + 18EK` B for `field_excursions`),
checkpoint copies (excluding weights, group indices, classes and the 16 B per pair of the
pair index, which is counted once on its own), item scratch (48 B per particle for each
`face_transports` item), sampler scratch, and resident snapshots (two per added `statistics.variables` scalar, plus
`depth × window` more with `numerics.prefetch_background`)
— and refuses above `statistics.max_memory_gb` (8 GiB by default). The estimate is the
statistics' own; a `shared_fields_dir` cache on a node-local tmpfs is outside it and counts
against the job's memory limit. With that cache open (a valid
`shared_fields_generation`) the decoded labels, fields and references and the start-up
probe of `statistics.variables` are decoded once per node and mapped read-only by the
other processes.
