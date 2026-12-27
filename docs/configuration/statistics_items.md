# Configuration: `statistics.items`

> **Covers:** every item of the in-run statistics with its keys.
> **Index of the guide:** [configuration.md](../configuration.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/statistics/config.py:_count_status`.

### 7.4 Items

Every item has `name` (unique), `type` and `by` (the dimensions of its counts, in
the listed order; optional with default `[]` for `field_events`, `regions`,
`age_moments`, `pair_separation`, `face_transports` and `field_excursions`),
and the options of its type:

| `type` | `by` keys | Options (default) |
|---|---|---|
| `counts` | `cell`, `label`, `depth`, `window`, `cohort`, `age`, `class`, `group` | `grid`, `labels`, `depth_bins`, `window`, `age_bins`; `status` (`alive`; or `alive_and_beached`, or a status list), `every_steps` (`1`), `every_steps_origin` (none), `min_follow_up_days` (none), `weighted` (`false`) |
| `failures` | `cell`, `label`, `depth`, `window`, `cohort`, `age`, `class`, `group` | `grid`, `labels`, `depth_bins`, `window`, `age_bins`; `weighted` (`false`) |
| `crossings` | `line`, `line_segment`, `direction`, `depth`, `window`, `cohort`, `age`, `class`, `group` | `lines` (required), `depth_bins`, `window`, `age_bins`; `max_piece_km` (`5.0`), `per_particle` (`false`), `log` (`false`), `log_properties` (`[]`), `first_of_set` (`false`), `weighted` (`false`) |
| `horizon_crossings` | `label`, `direction`, `window`, `cohort`, `age`, `class`, `group` | `depth` (required, metres positive down), `area` (none), `window`, `age_bins`; `log` (`false`), `log_properties` (`[]`), `weighted` (`false`) |
| `snapshots` | `cell`, `label`, `depth`, `window`, `cohort`, `class`, `group` | `grid`, `labels`, `depth_bins`, `window`; `ages_days` (required), `status` (`alive`; or `alive_and_beached`, or a status list naming `alive`), `per_particle` (`false`), `weighted` (`false`) |
| `sums` | `cell`, `label`, `depth`, `window`, `cohort`, `age`, `class`, `group` | `grid`, `labels`, `depth_bins`, `window`, `age_bins`; `quantities` (required, 1–16 names), `products` (`[]`), `reference` (required with `u_eddy` / `v_eddy`), `every_steps` (`1`), `every_steps_origin` (none), `min_follow_up_days` (none), `weighted` (`false`) |
| `field_events` | `hold`, `field`, `level`, `direction`, `depth`, `label`, `window`, `cohort`, `age`, `class`, `group` | `field` (required), `levels` (`[0.0]`, 1–1024 strictly increasing), `holds` (none, 1–16 entries), `depth_bins`, `labels`, `window`, `age_bins`, `label_per_entry` (`false`), `log` (`false`), `log_properties` (`[]`), `pending_capacity` (`1.0`), `stream` (`false`), `weighted` (`false`), `log_instants` (`false`), `change_sums` (none); at least one of `holds` or `stream` required; with more than one hold `hold` must be in `by` (and in `change_sums.by`), else refused |
| `regions` | `cohort`, `window`, `age`, `class`, `group` | `labels` (required), `source_labels` (`{labels: <item labels>, layer: 0}`), `window`, `age_bins`, `duration_bins` (none), `first_entries` (`true`), `first_entry_ages_days` (none), `per_particle` (`false`), `log` (`false`), `log_properties` (`[]`), `weighted` (`false`) |
| `age_moments` | `cohort`, `class`, `group`, `field_index` | `ages_days` or `age_bins` (exactly one required, 1–4096 ages), `displacement` (`false`), `across` (none), `along` (none), `velocity` (`false`), `reference` (none), `davis` (`false`), `weighted` (`false`); at least one of `displacement`, `across`, `velocity` required |
| `budget` | `window` (required), `cohort`, `class`, `group` | `window` (required), `every_steps` (`1`), `every_steps_origin` (none), `weighted` (`false`) |
| `along_path` | none (`by` is refused) | `path_length` (`false`), `extrema` (none, 1–16 names), `exposure` (none), `surface_contact` (none); at least one of them required; `weighted` is refused |
| `pair_separation` | `cohort`, `group` (optional, default `[]`) | `ages_days` (none, 1–256 ages; required with `separation_bins_km` or `moments`), `separation_bins_km` (none), `moments` (`false`), `scales_km` (none), `tau_bins_days` (none), `log` (`false`); at least one of `separation_bins_km`, `moments`, `scales_km` required; needs `statistics.pairs`; `weighted` and `class` are refused |
| `face_transports` | `window`, `cohort`, `class`, `group` (optional, default `[]`) | `grid` (required, a lon-lat grid), `faces` (`[east, north]`), `vertical` (none), `window`, `weighted` (`false`) |
| `field_excursions` | `field`, `level`, `side`, `release_side`, `label`, `depth`, `window`, `cohort`, `age`, `class`, `group` (optional, default `[]`) | `field` (required), `levels` (`[0.0]`), `offsets` (required, 1–64), `duration_edges_days` (required, 2–257), `depth_bins`, `labels`, `window`, `age_bins`, `label_per_entry` (`false`), `weighted` (`false`) |

The references go with their `by` key: `cell` ↔ `grid`, `label` ↔ `labels`
(except on `regions`, where `labels` is always required and `label` is not a
`by` key), `depth` ↔ `depth_bins`, `window` ↔ `window`, `age` ↔ `age_bins`
(except on `age_moments`, where `age_bins` names the sampled ages without `age`
in `by`); `cohort` needs `statistics.cohorts`, `group` needs
`statistics.groups` (refused without it), `class` needs `statistics.classes`
(refused without it: `by: class needs statistics.classes`), and `field_index`
needs `across`. A `budget` item must list `window` in its `by` (`a budget item
is by window`). A
key without its reference, or a reference without its key, is refused; `cell`
and `label` cannot split one item. A stream-only `field_events` item (no
`holds`) must have `by: []` and may not set `weighted: true`. A `field_events`
item with more than one hold must list `hold` in its `by` (and in
`change_sums.by`): each interval can count once per hold, so without the `hold`
dim the arrays would add the counts of every hold (refused, naming the item and
the number of holds; valid: add `hold` to `by`). One hold needs no `hold` key.

- `status` (counts, snapshots): which particles count as present — either one of
  the strings `alive` (default) and `alive_and_beached`, or a non-empty list of
  distinct status names from `alive`, `beached`, `expired`, `surfaced`,
  `settled`, `retired` (for `snapshots`, the list must include `alive`). The
  parser canonicalises every list into code order (`alive`, `beached`,
  `expired`, `surfaced`, `settled`, `retired`), storing `[alive]` as `"alive"`
  and `[alive, beached]` (in either order) as `"alive_and_beached"`, and any
  other list as a tuple of names (written as a list in the item's `status`
  attribute). Refused at load: any other string (write a list instead), an empty
  list, a non-string entry, a duplicate name, `outside` or `not_released` (never
  counted), an unknown name, and for `snapshots` a list without `alive`; refused
  against the run's statuses (`check_statuses`): `expired` without
  `time.max_age_days`, and `surfaced`, `settled` or `retired` when the run's
  modules do not declare them. A `counts` item counts every particle whose
  post-step status is in the set; a `snapshots` item counts those particles in
  `count` (or `outside`) at an age and puts every other particle that reaches
  the age into `ended` (`end_state` holds `beached`, `outside`, `expired` with
  `time.max_age_days`, and every declared module status not in the set; named
  `beached` or `expired` keep their `ended` columns, always 0).
- `ages_days` (snapshots, required): 1 to 256 ages in days after each particle's
  release, strictly increasing, each a whole number of steps (`ages_days · 86400 /
  dt`, to 1e-9 relative); refused at run start otherwise, with the nearest
  whole-step ages, and when two ages resolve to the same step. A particle is counted
  once per age, at the end of the step at which its age reaches it, by its status
  then: `count` (dims of `by`, then `snapshot_age`), `outside` (a `by` key without a
  bin), `ended` (`end_state`: `beached`, `outside`, `expired` in a run with
  `time.max_age_days`, and every declared module status not in the item's
  `status` set) and, with `cohort` in `by`,
  `no_cohort` (particles without a cohort); see `statistics/snapshots.md` §6.1 for the row sum
  that is the denominator of every fraction. The keys `age`, `age_bins`,
  `every_steps` and `min_follow_up_days` are refused on a `snapshots` item.
- `per_particle` (snapshots, default `false`): also keep where every particle was
  at each of its ages, a table `(particle, snapshot_age)` with `lon`, `lat`, `z`
  (3-D runs) and `state` (0 `not_reached`, 1 `alive`, 2 `beached`, 3 `outside`,
  then `expired` in a run with `time.max_age_days`, then every declared module
  status `surfaced`, `settled`, `retired` in code order; read codes by name from
  `position_states`), 25 bytes
  per particle and age (17 bytes in 2-D), and write the release columns
  `release_lon`, `release_lat`, `release_z`, `release_n` into the `_set` table
  (`statistics/snapshots.md` §6.11).
- `every_steps: N` (counts, sums, budget): count only the step ends on a sampling grid of every N
  steps, `every_steps_origin + k·N·dt`. Without `every_steps_origin` the grid starts at
  time 0 of the run's clock axis, the epoch of its time units: the forcing's first raw
  record, or its first resolved record when `data.time_stamp` / `data.time_window` or a
  FESOM 1.4 dataset resolved the record times (12:00, not 00:00, for daily means stamped
  at the window start); it is not a calendar epoch. Jobs on different datasets, and runs
  with `data.time_averaging: mean` whose `dt` equals the record interval (their first
  step starts half an interval before the first record), set the origin. `every_steps: 1`
  counts every step wherever the run starts; `N > 1` needs a run whose steps lie
  exactly on the sampling grid (refused at start otherwise).
- `min_follow_up_days` (counts, sums): count only the step ends that leave at least that
  many days to the planned end of the run (`time.n_steps`), so every counted step has
  the same follow-up. Not a key of `budget`, which counts every particle at every
  sampled step end.
- `window` (budget, required): the window definition of the required `window` key of
  `by`. A `budget` item counts every particle of the run, released or not, at every
  sampled step end by its status after the beaching hook: `count` with the `by` dims
  and `status` last (`not_released`, `alive`, `beached`, `outside`, `expired`
  in a run with `time.max_age_days`, and each declared module status `surfaced`,
  `settled`, `retired`), the scalar
  `outside` (step ends before the origin of a fixed window) and, with `cohort` in
  `by`, `no_cohort` (`window`, `status`) (`statistics/per_particle.md` §6.9).
- `path_length`, `extrema`, `exposure`, `surface_contact` (along_path): the columns of
  the item's table, one row per particle (`statistics/per_particle.md` §6.10).
  `path_length: true` sums the step segments into `path_m` (and, in 3-D,
  `path_vertical_m`), in metres. `extrema` lists 1 to 16 distinct names from `z`,
  `u`, `v`, `w`, the names of `statistics.variables` and `statistics.derived` and the names of
  `statistics.fields` entries without a field dim; each name `q` adds `min_<q>`,
  `max_<q>`, `min_n_<q>` and `max_n_<q>`. Refused: a field with several entries, a
  name that is both a variable and a field, two names whose columns would collide
  (`q` and `n_q`), `z` or `w` in a 2-D run, `w` on a sigma mesh or with moving layers.
  `exposure: {labels: name, layer: k, decay_per_day: [d0, ...]}` names a label
  definition, its layer (required when the definition has more than one layer)
  and 1 to 16 decay rates per day, finite, ≥ 0 and strictly increasing; it adds
  `exposure_s` with the dims `(particle, region, decay)`, in seconds.
  `surface_contact` takes exactly one of `depth: z0` (a finite number ≥ 0, metres
  positive down) and `mld: name` (a name of `statistics.variables` holding the
  mixed-layer depth); it adds `first_contact_n`, `last_contact_n`,
  `contact_entries` and `steps_in_layer` and needs a 3-D run.
- `lines` (crossings): `{file: path.geojson}` (a `FeatureCollection` of `LineString`
  features with `properties.name` and the optional `properties.depth_range` and
  `properties.segment_ids`) or `{inline: [{name, coords: [[lon, lat], ...], depth_range: [lo, hi], segment_ids: [...]}]}`.
  `depth_range` (metres, positive down, `lo < hi`, 3-D runs only) restricts the line to
  crossings at depths in `[lo, hi)`; `segment_ids` (one integer ≥ 0 per vertex) names
  the edge each vertex starts (the `line_segment` dim; default: the edge index).
  An edge goes the short way round between its vertices; keep them less than 180° of
  longitude apart. A circle of latitude is
  `coords: [[-180, y], [-60, y], [60, y], [180, y]]`; as one edge it is refused
  ([statistics/places.md](../statistics/places.md) §5.4).
- `max_piece_km` (crossings): lines are cut into pieces of at most this length at
  start; the counts do not depend on it beyond rounding.
- `per_particle` (crossings): keep per particle and line the number of crossings
  (`count`), the net count (`net`: +1 per crossing in direction 0, −1 per crossing in
  direction 1) and the first and last crossing (time, direction, segment), as a
  table in the store (58 bytes per particle and line).
- `first_of_set` (crossings, default `false`): `true` keeps, for every particle, the
  first crossing of any of the item's lines that the item keeps (inside the line's
  `depth_range`), in the run's order of steps and, within a step, by `frac` and
  then piece: the table columns `first_hit_line` (int32, an index into the item's
  `line` coordinate, −1 for none), `first_hit_g` (int64, the step, −1),
  `first_hit_frac` (float64, NaN) and `first_hit_direction` (int8, 0 or 1 in
  physical time, −1), and the dense array `first_hit` (the dims of `count`) with the
  scalar `first_hit_outside` for a hit with a `by` key of −1; with `weighted: true`
  also `first_hit_weight` and `first_hit_outside_weight`. 21 bytes per particle,
  checkpointed; a restart without the columns is refused. `false` writes nothing
  more but makes the store format 2. Combines with `per_particle` and `log`
  (`statistics/transports.md` §6.17).
- `log` (crossings, horizon_crossings, field_events, regions): write one row per
  crossing (or, on `field_events`, one row per confirmed or unresolved pass of
  every hold with `log: true` into the named stream `holds`; on `regions`, one
  row per entry and per exit into the unnamed stream with subkey `(layer,
  region)`). Refused on a stream-only `field_events` item (no `holds`).
- `log_properties` (crossings, horizon_crossings, field_events, regions): list
  of forcing quantities drawn from `u`, `v`, `w`, `statistics.variables` and
  `statistics.derived` (no duplicates). Adds float64 columns `prop_<name>` interpolated linearly in
  `frac` between the particle's step-start and step-end samples (start sample
  for `regions` entries by release, end sample for `regions` exits and step-end
  entries; `statistics/quantities_and_sums.md` §6.3, `statistics/regions.md` §6.6). Refused without `log: true` (on
  `field_events`: without `log: true`, `stream` and `change_sums`).
- `area` (horizon_crossings): `{labels: name, layer: k}` or `{boxes: {name: box}}`;
  a crossing outside the area adds to `outside`, whether or not `label` is in `by`.
  `by: label` needs an `area`.
- `quantities`, `products`, `reference` (sums): `quantities` is a non-empty list
  (1 to 16 distinct names) drawn from `u`, `v`, `w`, `z`, `age`, `u_eddy`,
  `v_eddy`, `statistics.variables` and `statistics.derived`, or of `delta_<name>`
  changes; every listed scalar from `variables` or `derived` must have an entry in
  `statistics.quantities`. `delta_<name>` (`<name>` a scalar of `variables` or
  `derived` with `quantum` and `max`, or `z` in a 3-D run) sums the change
  `rint(x1/q) − rint(x0/q)` of `<name>` over each sampled step that starts and
  ends ALIVE; its bound is `statistics.quantities.delta_<name>: {max: m}` (default
  twice the `max` of `<name>`). Delta and plain quantities in one item are refused
  (`delta and plain quantities in one sums item`), and so is `delta_z` in a 2-D
  run. `products` is a list of pairs `[a, b]`
  whose names are in `quantities` (duplicate pairs are refused). `reference` names
  a `statistics.references` entry; required when `u_eddy` or `v_eddy` is listed
  and refused otherwise. `every_steps`, `every_steps_origin` and
  `min_follow_up_days` work as on `counts`; `status` is always `alive`
  (`statistics/quantities_and_sums.md` §6.4).
- `field`, `levels` (field_events): `field` names an entry of `statistics.fields`
  on a lon-lat grid (HEALPix fields are refused). `levels` (default `[0.0]`) is a
  list of 1 to 1,024 finite numbers, strictly increasing, in the field's units;
  the distinct level-set values `levels[k]` and `levels[k] ± D` (formed in exact
  decimal arithmetic) may not exceed 32,766.
- `holds` (field_events): 1 to 16 entries `{offset: D, days: T, hold: side |
  offset | home, candidate: first | any, log: true | false}` (`offset >= 0`, `days >= 0`;
  defaults `hold: side`, `candidate: first`, `log: true`). Refused: two entries
  equal in `(offset, days, hold, candidate)`, `hold: offset` with `offset: 0`, or
  `candidate: any` with `hold: side` or `hold: home`. Set `log: false` on `days: 0` sensitivity
  holds to avoid writing several times more rows (`statistics/field_events.md` §6.5).
  `hold: home` decides as `hold: side` and counts a confirmed event only when it
  changes the side the particle calls home (set at its first start with a finite
  value, never reset); the others go to `returned` and `returned_outside`, and
  with the `holds` stream every row carries `home_change` (1 kept, 0 returned or
  unresolved, −1 other holds).
- `log_instants` (field_events, default `false`): `true` adds to every `holds` row
  the level crossing that began its interval (`x_g`, `x_frac`, `x_lon`, `x_lat`,
  `x_z`), the position at the decision (`at_lon`, `at_lat`, `at_z`), the largest
  offset reached (`max_offset`) and each property at both instants (`x_prop_<p>`,
  `at_prop_<p>`); the `pending` table gains the instant columns. Needs `log: true`
  and a hold with `log: true` (`statistics/field_events.md` §6.5).
- `change_sums` (field_events, default none): `true` or `{by: [...], products:
  [[a, b], ...]}`: fixed-point sums of the change of each `log_properties` name
  (and of `z` in 3-D) from the level crossing to the decision of every confirmed
  event (`change_n`, `change_invalid`, `change_beyond`, `change_sum_<p>`,
  `change_sum_<a>__<b>`, `change_outside`). `by` (default the item's `by`) is a
  subset of the item's `by`; `products` (default the square of every property)
  are pairs of the properties. Every `log_properties` name must be a quantity
  with `quantum` and `max`; the bound of a change is `change_<p>: {max: m}`.
  Refused without `holds`, and in a 2-D run without `log_properties` or with `z`
  in `products` (`statistics/field_events.md` §6.5).
- `label_per_entry` (field_events, default `false`): when `true` (requires
  `by: label` and `labels`), reads the label of each event of field entry `k`
  from layer `k` alone and omits the `layer` dim from the dense arrays. Refused
  when the label map's layer count differs from the field's entry count.
- `pending_capacity` (field_events, default `1.0`): positive finite float giving
  the slot-pool capacity in pending records per particle (`C = ceil(capacity × P)`,
  zero when every hold has `days: 0`). A particle can hold multiple pending passes
  at once across levels and offsets (for example, 17 levels × 3 offsets with a
  1-day hold needed 1.17 records per particle on the cost benchmark, which uses
  `4.0`); if exceeded, the run stops cleanly with the last checkpoint intact, and
  because `pending_capacity` is excluded from the compatibility record, a resumed
  leg may raise it (`statistics/field_events.md` §6.5).
- `stream` (field_events, default `false`): `true` or `{offsets: [...], sample: p,
  seed: s}` to write the exploratory `values` and `status` streams. `offsets`
  defaults to the positive offsets of `holds` (none without `holds`: levels only;
  each offset must be finite and `> 0`). `sample` (default `1.0`, `0 < sample <=
  1`) selects particles by a 64-bit hash of global particle id and `job`; `seed`
  (integer `>= 0`) is required when `sample < 1` and refused when `sample == 1`.
- `source_labels`, `duration_bins`, `first_entries`, `first_entry_ages_days`,
  `per_particle` (`regions`): `labels` (required) defines the regions
  `(layer, label)`. `source_labels` (`<labels name>` or `{labels: <name>, layer:
  k}`; default `{labels: <item labels>, layer: 0}`) chooses one label layer
  (which may live on another grid) evaluated at the pre-step position to record
  entry sources (`layer` may be omitted only when the label definition has one
  layer). `duration_bins` names an `age_bins` entry and enables the `stays`
  array (binned at each stay's exit). `first_entries` (default `true`) keeps
  the visited bits and the `first_entries` array. `first_entry_ages_days: [lo,
  hi]` (`0 <= lo < hi`, refused when `first_entries: false`) restricts
  `first_entries` and the visited bits to entries in `[lo, hi)` days without
  changing the per-particle table. `per_particle: true` (default `false`) adds
  the nine `(particle, region)` summary columns (50 B per particle and region)
  to the end-of-store table alongside the `(particle, layer)` open-stay arrays
  (`statistics/regions.md` §6.6).
- `ages_days`, `age_bins`, `displacement`, `across`, `along`, `velocity`,
  `reference`, `davis` (`age_moments`): takes exactly one of `ages_days` (1 to
  4,096 strictly increasing ages in days) or `age_bins` (samples at each bin's
  upper edge, 1 to 4,096 bins); every age must resolve to a distinct whole
  number of steps of `dt`. At least one of `displacement: true`, `across:
  <field>` or `velocity: true` is required. `across` and `along` must name
  `statistics.fields` entries on lon-lat grids (HEALPix fields are refused),
  not collide with built-in quantities or `statistics.variables`, and carry
  both `quantum` and `max` under `statistics.quantities`; `along` requires
  `across` and the same number of field entries; `by: field_index` requires
  `across`. `reference` names a `statistics.references` entry (requires
  `velocity: true`; forms exact integer-difference eddy velocities). `davis:
  true` requires both `displacement: true` and `velocity: true`
  (`statistics/age_moments.md` §6.7).
- `ages_days`, `separation_bins_km`, `moments`, `scales_km`, `tau_bins_days`,
  `log` (`pair_separation`): `ages_days` lists 1 to 256 ages in days after the
  common release of a pair, strictly increasing, each a whole number of steps of
  `dt` (as on `snapshots`); it is required with `separation_bins_km` or `moments`
  and refused without both. `separation_bins_km`: 2 to 4097 edges in km, ≥ 0,
  strictly increasing, of the histogram `hist` of the separation at each age
  (half-open bins; a separation outside them goes to `hist_outside`). `moments:
  true`: the fixed-point count `n` and the sums `sum_d`, `sum_d__d`, `sum_dx__dx`,
  `sum_dy__dy`, `sum_dx__dy` at each age, in the quantity `separation`, with
  `beyond` under `beyond_max: count`. `scales_km`: 2 to 64 separation scales in km,
  > 0, strictly increasing, for the first crossings (`reached`, `completed`,
  `sum_tau`) of the finite-size Lyapunov exponent. `tau_bins_days`: 2 to 4097 edges
  in days, ≥ 0, strictly increasing, of the exit-time histogram `hist_tau` (needs
  `scales_km`). `log: true`: one row per scale passage, 39 B per row (needs
  `scales_km`). At each age the closed pairs are counted in `closed` by `cause`
  (`beached`, `outside`, and `expired` in a run with `time.max_age_days`)
  (`statistics/pairs.md` §6.14).
- `grid`, `faces`, `vertical` (face_transports): `grid` names a lon-lat grid of
  `statistics.grids` (required; a HEALPix grid is refused: `face_transports needs a
  lon-lat grid`). `faces` is a non-empty list of the face families `east` (faces on
  lines of longitude), `north` (faces on lines of latitude) and `down` (the edges of
  a depth-bin definition), each at most once, stored in that order; default `[east,
  north]`. `vertical` is absent, `{depth_bins: name}` (a name of
  `statistics.depth_bins`) or `{variable: name, edges: [e0, e1, ...]}` (a name of
  `statistics.variables` or `statistics.derived` with at least two finite, strictly increasing edges);
  exactly one of `depth_bins` and `variable`, and `edges` only with `variable`.
  `down` needs `vertical: {depth_bins: ...}`, whose edges are its faces. The item
  writes signed int64 arrays `east` `([vertical,] lat, lon_edge)`, `north`
  `([vertical,] lat_edge, lon)`, `down` `(depth_edge, lat, lon)` after the `by` dims,
  and the unsigned `outside` on `face`; +1 is toward larger longitude, latitude and
  depth in physical time, also in a backward run (`statistics/transports.md` §6.15, §6.16, the
  latter for the divergence and the streamfunctions after the run).
- `offsets`, `duration_edges_days`, `side`, `release_side` (field_excursions):
  `field` and `levels` as on `field_events`; `offsets` (required) is 1 to 64
  numbers > 0, strictly increasing, in field units; `duration_edges_days`
  (required) is 2 to 257 numbers ≥ 0, strictly increasing, the edges of the
  duration bins in days. The item writes `intervals` with the dims of `by`, then
  `begin` (`crossing`, `start`), `end` (`crossing`, `gap`, `beached`, `outside`,
  and `expired` with `time.max_age_days`), `duration` and `offset` (the largest
  offset passed, `n_offsets + 1` bins), and `intervals_outside`. `by: side` bins
  the side of the interval and `by: release_side` the side at the particle's
  release (`below`, `above`); `label` is read at the interval's begin, `depth`,
  `window` and `age` at its end. A label set of several layers needs
  `label_per_entry: true`; intervals still open at the store end are not counted
  (`statistics/field_excursions.md` §6.20).
- `weighted` (every type but `along_path` and `pair_separation`): also sum the particle weights. Each count array gets an
  int64 twin with the same dims (`weight` beside `count`, `outside_weight`,
  `ended_weight`, `no_cohort_weight`, `no_field_weight`, `n_weight`,
  `returned_weight`, `change_n_weight`, `intervals_weight`,
  `invalid_weight`, `beyond_weight`, `failed_weight`, `unresolved_weight`,
  `from_start_weight`, `entries_weight`, `first_entries_weight`, `exits_weight`,
  `stays_weight`, `n_disp_weight`, `n_field_weight`, `n_vel_weight`,
  `n_davis_weight`, `*_outside_weight`) that adds the particle's integer weight
  `q_p = rint(w_p / quantum)` (half to even) where the count adds 1; on `sums`
  and `age_moments` the weighted fixed-point sums are `wsum_<q>` and
  `wsum_<a>__<b>` (`q_p·I(q)` and `q_p·I(a)·I(b)`). For static weights, `w_p`
  is the fifth column of the particle's seed row (`lon lat depth release_sec
  weight`, depth and release_sec written, 0 allowed; every pulse of a pulsed
  release carries the weight of its row). For dynamic weights
  (`statistics.weights.property`), `w_p` is the property's post-step value at
  each step end (no fifth seed column required for statistics; `q_p = 0` is
  accepted; `weighted: true` is refused on the interval items `regions`,
  `field_events`, and `field_excursions`). `weighted: true` needs
  `statistics.weights` and is refused on a stream-only `field_events` item.
  Zero and negative weights are allowed.
  `open_statistics` returns the count twins as float64 `raw · quantum`, and
  keeps `wsum_*` as int64 while deriving `wmean_*` (and `wmoment_*` / `wcov_*`
  on `sums`) from the raw integers (`statistics/weights.md` §6.2, `statistics/quantities_and_sums.md` §6.4, `statistics/age_moments.md` §6.7).

**Crossing counts in diffusive runs.** With horizontal or vertical diffusion
(`numerics.diffusion`) a particle's random walk crosses a line or a horizon many
times while it is near it, so gross crossing counts — the counts of a `crossings` or
`horizon_crossings` item summed over the two directions, the per-particle `count`
and the event rows — grow as `dt` shrinks, by roughly a factor √2 per halving of
`dt`. Net counts (direction 0 minus direction 1, the per-particle `net`), the first
and last crossing and the parity are stable: report net counts from diffusive runs.
