# In-run statistics (`statistics:`)

Read when adding, editing or reviewing the optional sixth top-level section
`statistics:`. Unlike the other five sections it refuses every unknown key,
wrong type and explicit `null` at load, naming the dotted path of the key.
Authoritative key reference: `docs/configuration.md` §7; what each item counts
and how to read the store: `docs/statistics.md` and `kelp-analysis`
`references/in-run-statistics.md`; template: `examples/config_statistics.yaml`.

## Definitions and item structure

Named definitions live at the top level (`grids`, `labels`, `depth_bins`,
`age_bins`, `windows`, `cohorts`, `fields`, `references`) alongside
`output_path`, `max_memory_gb`, `job`, `trajectories`, `headroom`, `weights`,
`variables`, `quantities`, `beyond_max`, `groups`, `classes`, `end_record`,
`seed_grid`, and `items`.

Every item names the definitions it uses. For most `by` keys, reference and
key are paired strictly (`grid` ↔ `cell`, `labels` ↔ `label`, `depth_bins` ↔
`depth`, `window` ↔ `window`, `age_bins` ↔ `age`; `cohort` needs `cohorts`;
`group` needs `groups`; `class` needs `classes`), and a key without its reference
or a reference without its key is refused. Item-specific exceptions:
- `regions` requires `labels` directly (never `label` in `by`) and takes
  `duration_bins` independently of `age` in `by`.
- `age_moments` takes `ages_days` or `age_bins` directly (never `age` in `by`),
  and `field_index` in `by` requires `across`.
- `by` is optional (default `[]`) on `field_events`, `regions`, and
  `age_moments`; `along_path` takes no `by` at all, and `budget` must have
  `window` in its `by`. `by: group` is accepted on every item type that takes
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
  in 3-D and refused in 2-D; `w` is refused on sigma meshes).
- **Periodic windows:** `crossings`, `horizon_crossings`, `field_events`,
  `regions` and `age_moments` are refused with `numerics.periodic_lon` or
  `numerics.periodic_lat`.

## `snapshots`

- Ages in `ages_days` (1–256, strictly increasing): an age off the step grid,
  or two ages on one step, is refused at start with the nearest whole-step
  ages; no `age_bins`, `every_steps` or `min_follow_up_days` on this item.
- Particles that stranded or left the domain by the age land in `ended`; when
  `group` or `class` is in `by`, `outside` and `ended` also carry that dim (in
  the order `group`, then `class`) so per-group or per-class fractions divide by
  the row sum per age (and cohort/group/class), never by the number released
  (`docs/statistics.md` §6.1).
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

## Static fields and `field_events`

- `statistics.fields.<name>: {grid, file, var}` holds a static field on a
  `lonlat` grid (2-D `(lat, lon)` or 3-D `(field, lat, lon)` for multiple
  entries; coordinates must match the grid's cell centres). **HEALPix fields
  are refused for both `field_events` and `age_moments`** because pixel steps
  follow pixel edges. A field used as `across` or `along` in `age_moments`
  cannot share a name with a built-in quantity, `dx`/`dy`, or a
  `statistics.variables` scalar.
- `field_events` takes `field`, `levels` (default `[0.0]`, 1–1024 strictly
  increasing), and at least one of `holds` (1–16 entries `{offset: D >= 0,
  days: T >= 0, hold: side | offset, candidate: first | any, log: true |
  false}`; `hold: offset` needs `offset > 0`; `candidate: any` needs `hold:
  offset`) and `stream` (`false` | `true` | `{offsets: [...], sample: p, seed:
  s}`; `sample < 1` needs `seed`, `sample == 1` refuses `seed`). With `holds`
  and `label` in `by`, `label_per_entry: true` reads entry `k`'s label from
  layer `k` (requires layers equal to entries) and drops the `layer` dim. Keep
  `log: false` on `days: 0` sensitivity holds (they confirm far more events
  than multi-day holds) and use `stream: {sample: p, seed: s}` when exploring
  thresholds.
- **Sizing `pending_capacity`** (default `1.0` records per particle; allocated
  only when at least one hold has `days > 0`): a particle can wait on several
  levels and offsets at once. On the 17-level × 3-offset benchmark with a 1-day
  hold, step 7 already needed 1.17 records per particle and the default `1.0`
  stopped the run with the resume hint — that benchmark uses `4.0`. Size above
  the expected simultaneous active holds per particle (check the high-water
  line printed per generation in a probe); if a run stops on capacity, resume
  from the last restart with a larger `pending_capacity` — it is excluded from
  the compatibility record.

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
gives the groups 0 (still alive or never released at the end), 1 (beached) and
2 (outside).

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
    variable, rotation — ignoring job time keys, `sample_vars`,
    `sample_interp`, `ncinput_scalars` unless beaching reads a dry mask, and
    `kelp_version`);
  - the job entry (`n_particles`, clock origin `t_g0_hex`, and
    `release_fingerprint` when present);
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
  particle `end_n`, `end_status` (0 none, 1 beached, 2 outside), `end_reason`
  (when failure reasons are tracked), `end_lon`, `end_lat`, `end_z` and
  `resuspensions`: the outcome that stands at the store's last covered step (a
  resuspension clears it). 38 B per particle (37 B without the reason) plus its
  checkpoint copy.
- **`budget`**: at every sampled step end every particle of the run (released or
  not) adds 1 to `count` by its post-step status (`not_released`, `alive`,
  `beached`, `outside`) and its `by` keys; keys `window` (required, also in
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

## Row properties, weights, trajectories and store format

- **Row properties (`log_properties`):** `crossings` (`log: true`),
  `horizon_crossings` (`log: true`), `field_events` (`log: true` or `stream`),
  and `regions` (`log: true`) accept `log_properties: [<names>]` from `u`, `v`,
  `w` and `statistics.variables`, written as float64 `prop_<name>` in physical
  flow sign (no `quantities` entry needed). On crossings, horizons and field
  events values are interpolated linearly to `(g, frac)`; on `regions` they are
  the start sample for an entry by release and the step-end sample otherwise.
- **Particle weights:** `statistics.weights: {quantum: 0.001, units: Sv}` plus
  `weighted: true` on the items that should sum them; the weight is the FIFTH
  seed column (`lon lat depth release_sec weight`, depth and release_sec
  written, 0 allowed). Each weight is rounded to whole quanta: a weight ≥ 2⁵³
  quanta, or a non-zero weight that rounds to 0, is refused — pick the quantum
  from the smallest and largest weight. `weighted` without `weights`, and
  `weights` without a weighted item, are refused at load.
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
  beside it. Any of `variables`, `quantities`, `beyond_max`, `fields`,
  `references`, `groups`, `classes`, `end_record`, `seed_grid`, a `sample`
  under `trajectories`, `sums`, `field_events`, `regions`, `age_moments`,
  `budget`, `along_path`, `by: group`, `by: class`, `log_properties`,
  `horizon_crossings` `log` or `snapshots` `per_particle` writes store format 2;
  a section without them keeps format 1 byte for byte.

## Checking with `kelp info` and memory sizing

Run `kelp info config.yaml` before launching: it validates field and reference
shapes and coordinates, `along`/`across` field dims, `source_labels.layer`,
prints each input's shape and bytes, the items' bins, quanta (`sums` and
`age_moments`), `field_events` levels/holds/distinct values/state/rows/
`pending_capacity`, `regions` regions×sources/state/rows, `age_moments`
ages/blocks/arrays/state, row properties, `snapshots` and `age_moments` ages
against a configured `numerics.dt`, the `weights:` line from the seed file,
the `groups:` line (group count from `group_values`, else "known at run
start"), the `classes:` line (an item with `class` in `by` has `K` times the
bins), the `end record:` bytes per particle, the `seed lattice:` line, the bytes
per particle of a table-only item (`along_path`: `table, N B per particle`; with
file-backed labels the exposure bytes need the label values), the positions
table of a `snapshots` item with `per_particle`, and `statistics.variables`
(with HEALPix store assignments).

At start, the run prints the peak memory — dense arrays, per-particle state
(including `4 B` per particle for `groups`, `1 B` for `classes`,
`16 B * L + ceil(R / 8) + 50 B * R` for `regions` with `per_particle: true`,
`2 B` / `8 B` for `age_moments`, 38 B for the end record, the `along_path`
table bytes and 25 B (17 B in 2-D) per age for `snapshots` positions),
checkpoint copies (excluding weights, group indices and classes), item scratch, sampler
scratch, and resident snapshots (two per added `statistics.variables` scalar)
— and refuses above `statistics.max_memory_gb` (8 GiB by default).
