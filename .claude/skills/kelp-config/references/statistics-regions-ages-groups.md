# Regions, moments by age, groups, classes, records per particle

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
    samples a primary scalar, or `diffusion.enabled` is true with
    `diffusion.var_kh` set or with `diffusion.az_enabled` and `diffusion.var_az` set, and `kelp_version`);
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
  `statistics.variables`, `statistics.derived` and of single-entry `statistics.fields`; a name that is
  both a variable and a field is refused; `z` and `w` need a 3-D run, `w` is
  refused on sigma meshes and with moving layers); `exposure: {labels, layer, decay_per_day}`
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
