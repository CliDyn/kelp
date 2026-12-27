# In-run statistics (`statistics:`)

Read when adding, editing or reviewing the optional sixth top-level section
`statistics:`. Unlike the other five sections it refuses every unknown key,
wrong type and explicit `null` at load, naming the dotted path of the key.
Authoritative key reference: `docs/configuration/statistics_section.md` §7; what each item counts
and how to read the store: `docs/statistics.md` and `kelp-analysis`
`references/in-run-statistics.md`; template: `examples/config_statistics.yaml`.

| Task | Page |
|---|---|
| write any section: structure of an item, grids, what `kelp info` prints, memory | this page |
| positions at ages, means and covariances (`sums`), quanta, drift sums, `derived` scalars, level sets of a field (`field_events`), excursions | [statistics-sums-and-fields.md](statistics-sums-and-fields.md) |
| residence and connectivity (`regions`), `age_moments`, `groups` in two passes, `classes`, `end_record`, `budget`, `along_path`, `seed_grid` | [statistics-regions-ages-groups.md](statistics-regions-ages-groups.md) |
| band labels from a signed field, particle pairs, `face_transports`, `first_of_set` | [statistics-pairs-faces-lines.md](statistics-pairs-faces-lines.md) |
| a run with `time.max_age_days` or `modules.sea_ice`, weights, row properties, thinned trajectories, store and restart | [statistics-weights-store.md](statistics-weights-store.md) |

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
          - name: s60                    # a circle of latitude: vertices less than 180 degrees apart
            coords: [[-180.0, -60.0], [-60.0, -60.0], [60.0, -60.0], [180.0, -60.0]]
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
- **Section lines:** an edge is taken the short way round, whatever its longitudes read:
  `[-100, y] -> [100, y]` crosses 180, not Greenwich. The run and `kelp info` warn; put vertices
  between for the other way. A line of one edge round the whole Earth (`-180 -> 180`) is refused.
- **3-D only:** `depth` in a `by`, `horizon_crossings`, a line `depth_range`,
  `release_depth` in `cohorts.by`, `w`/`z` in `sums` or `log_properties`, and
  `depth_bins` on a `references` entry (`references.<n>.depth_bins` is required
  in 3-D and refused in 2-D; `w` is refused on sigma meshes and where the layers move with the sea surface), a
  `face_transports` item with `down` or `vertical.depth_bins`, `delta_z` in
  `sums` and `z` in `change_sums.products` (a 2-D `change_sums` needs
  `log_properties`).
- **Periodic windows:** `crossings`, `horizon_crossings`, `field_events`,
  `field_excursions`, `regions`, `age_moments`, `along_path`, `pair_separation` and
  `face_transports` are refused with `numerics.periodic_lon` or `numerics.periodic_lat`.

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
