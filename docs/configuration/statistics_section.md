# Configuration: `statistics`

> **Covers:** the keys of the section, grids, labels, fields, references and cohorts.
> **Index of the guide:** [configuration.md](../configuration.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/statistics/config.py:parse_statistics`.

## 7. `statistics` — in-run statistics

An optional sixth section. With it the run accumulates, at every step and for
every particle, counts, status changes, section and depth-horizon crossings,
positions at given ages, fixed-point sums and products of sampled quantities,
level-set crossings with holds (with the instants of each hold row, sums of the
property changes of the confirmed events and the home rule), intervals on one
side of a level by duration and largest offset passed, labelled-region
entries/exits/stays, fixed-point moments at listed ages, a budget of the particles by status and
the separation of particle pairs, signed transports through the faces of a lon-lat grid (optionally split by particle groups or hash classes, summing particle weights
and logging interpolated properties on event rows), keeps per-particle tables
(the end record of every particle, the path length, extremes, exposure and
surface contact of each path, the position of each particle at given ages, the first line of a `crossings` item each particle reaches),
and writes the result into a statistics store (a Zarr directory) beside the
trajectory output. What each item computes, the store, the checkpoints,
merging, reading and post-run analysis helpers are described in
[statistics.md](../statistics.md); this section lists the keys. A complete example is
`examples/config_statistics.yaml`.

```yaml
statistics:
  grids:
    hp64: {healpix: 64}
  depth_bins:
    layers: [0.0, 100.0, 500.0, 1000.0, 6000.0]
  windows:
    month: {every: 1M}
  items:
    - name: presence
      type: counts
      by: [cell, depth, window]
      grid: hp64
      depth_bins: layers
      window: month
```

**The section is validated strictly**, unlike the five others: an unknown or
misspelled key, a value of the wrong type, an explicit `null`, a reference to a
definition that does not exist, an item option given without the `by` key it
belongs to (and a `by` key without its option) are all refused at load, by
`kelp run` and `kelp info` alike, with a message that starts with the dotted path of
the key (`statistics.items[2].grid: ...`) and ends with `valid: ...`. In this
version, when the run's `modules:` section declares `surfaced`, `settled`, or
`retired` (through a boundary outcome other than `clamp_alive` or a status
proposal), the six item types `field_events`, `field_excursions`, `regions`,
`age_moments`, `along_path`, and `pair_separation` are refused; every other
item type runs (`statistics/clock_and_status.md` §4). Definitions
that no item uses are allowed, with two exceptions: a calendar window (`every:`),
used or not, is refused on a time axis without a calendar epoch ([§7.5](statistics_checks.md)), and
`weights` without an item with `weighted: true` is refused at load. Without the section the run is unchanged: nothing of
the statistics is imported, read or written.

### 7.1 Top-level keys

| Key | Default | Meaning |
|---|---|---|
| `output_path` | `<trajectory stem>_stats.zarr` | The statistics store; must end in `.zarr`. By default it lies beside the trajectory file and takes its stem (`tracks.zarr` → `tracks_stats.zarr`; a realization's `tracks_r1.zarr` → `tracks_r1_stats.zarr`). A given path gets `_r<N>` in its stem when `time.num_runs > 1`. Required when the run has no trajectory path. Relative paths resolve against the config file's directory. |
| `max_memory_gb` | `8` | Cap on the memory the statistics may use (GiB). The run prints its estimate at start and is refused before any output exists when the estimate is larger (`statistics/memory_and_cost.md` §11). |
| `job` | `0` | Integer key (≥ 0) of this run among independent jobs of one experiment; a `jobs` merge needs distinct keys (`statistics/merging.md` §8). |
| `trajectories` | `all` | Which trajectories the run still writes: `all` (every particle, the file is the file of the run without statistics), `none` (no trajectory file at all), `{every_nth: N}` (the particles whose global index is a multiple of N, under their global ids), or `{sample: p, seed: s}` (a deterministic hash sample of about the fraction `p` of the particles, `0 < p <= 1`, under their global ids; `seed`, an integer ≥ 0, is required when `p < 1`; one of `every_nth` and `sample`, not both). The statistics always see every particle (`statistics/store.md` §10). |
| `grids` | — | Named grids: `{healpix: nside}` with an optional `box: [lon0, lon1, lat0, lat1]`, `{lonlat: {lon: [start, stop, step], lat: [start, stop, step]}}`, or `{lonlat: {file: path}}` (§7.2). |
| `labels` | — | Named integer label maps on a grid: `{grid, file, var}`, `{grid, boxes: {name: box}}`, `{grid, polygons: path}`, or `{derived: {field, band_km, combine, entry_labels (optional)}, grid (optional)}` (§7.2; `statistics/places.md` §5.3). |
| `depth_bins` | — | Named lists of depth edges in metres, positive down, strictly increasing (`[0.0, 100.0, 500.0]`). Where the layers move with the sea surface, particles cross them with the tide (`statistics/limits.md`). |
| `age_bins` | — | Named age bins `{every_days: d, max_days: m}`; `max_days` a whole multiple of `every_days` (to 1e-9 relative, so decimal widths work: `every_days: 0.1, max_days: 0.3` is three bins). Age is counted from each particle's release. |
| `windows` | — | Named time windows: `{every: 1D}` (calendar days), `{every: 1M}` (calendar months), or `{every_days: N}` with an optional `origin: ISO date` (fixed windows of N days; default origin the start of the run's first step). Calendar windows need a calendar time axis. |
| `cohorts` | — | How release cohorts are formed: `{by: [...]}` with the keys `release_time`, `release_depth`, `release_label`, and the definition of each listed key (§7.3). Needed by every item with `cohort` in its `by`. |
| `weights` | — | `{quantum: q, units: text}` (static weights from the fifth seed column) or `{property: name, quantum: q, max: M, units: text}` (dynamic weights read every step from a `float64` record-scope `restart=True` property of an active module, such as `bgc_n` of `modules.bgc_traits`), summed in units of `quantum` ([§7.4](statistics_items.md) `weighted`; `statistics/weights.md` §6.2). `quantum` is a finite number > 0; `units` is optional text; `max` is required with `property` and refused without it (`max >= quantum` and `rint(max / quantum) < 2⁵³`). Refused when no item has `weighted: true`. |
| `pairs` | — | `{max_cluster: m}`: particle clusters from the sixth seed column (`lon lat depth release_sec weight cluster`; 0 = unpaired, a positive integer = a cluster), every two members of a cluster being a pair, for `pair_separation` items (`statistics/pairs.md` §6.14). `max_cluster` an integer from 2 to 8, default 2 (`pairs: {}` is 2). Accepted without a `pair_separation` item (the column is then read, checked and recorded); a `pair_separation` item without it is refused. Without the key a sixth column is ignored. |
| `variables` | `[]` | List of model scalar variable names (e.g. `[thetao, so]`) appended to the run's internal read set for `sums` and `log_properties` without adding them to trajectory output (`statistics/quantities_and_sums.md` §6.3). Names match `[A-Za-z][A-Za-z0-9_]*` without `__`; built-in quantity names (including `dx`, `dy`, `separation`) and duplicates are refused. |
| `derived` | `{}` | Derived scalars `{<name>: {formula: sigma2_teos10, theta: t, salinity: s}}`, at most 16, computed from the endpoint samples of two different names of `variables` and taken wherever a name of `variables` is (`log_properties`, `sums` quantities and `delta_<name>`, `extrema`, a `face_transports` `vertical.variable`, `quantities`, `change_sums`); never read from the dataset. `formula: sigma2_teos10` (the only formula) is the TEOS-10 potential density anomaly at 2000 dbar in `kg m-3`, whose interpretation of `theta` and `salinity` follows `data.ts_convention` ([§5](data.md)): under `eos80` (default) `theta` is potential temperature and `salinity` is practical salinity (converted via Reference Salinity and `gsw_ct_from_pt`); under `teos10` `theta` is Conservative Temperature and `salinity` is Absolute Salinity taken directly. The units of `theta` come from its `units` attribute: `K`, `kelvin`, `Kelvin` or `degC`, `deg_C`, `degree_C`, `degrees_C`, `degree_Celsius`, `degrees_Celsius`, `celsius`, `Celsius`, `C`, `grad C`, `°C`; anything else, or no attribute, is refused ([§7.5](statistics_checks.md)). A salinity variable whose `units` say kg/kg is refused ([§7.5](statistics_checks.md)); any other text or missing units pass, and the convention is never inferred from file metadata — set `data.ts_convention` from the model run's namelist or documentation. A name may not be a built-in quantity, a name of `variables` or of `fields` (`statistics/quantities_and_sums.md` §6.3). |
| `quantities` | `{}` | Named fixed-point rules `{<name>: {quantum: q, max: m}}` for `sums`, `age_moments`, `pair_separation` and `change_sums` (`statistics/quantities_and_sums.md` §6.3, `statistics/age_moments.md` §6.7, `statistics/pairs.md` §6.14). Built-in defaults exist for `u`, `v`, `w`, `z`, `age`, `u_eddy`, `v_eddy`, `dx` (`100.0`, `5.0e+7` m), `dy` (`100.0`, `5.0e+7` m) and `separation` (`100.0`, `2.1e+7` m; the pair separation `d` and its components `dx`, `dy` in a `pair_separation` item with `moments: true`). `quantum` and `max` are **required** for any scalar of `variables` used in a `sums` item (not required for `log_properties`) and for any `fields` entry used as `across` or `along` in an `age_moments` item (in the field file's units). `u_eddy` / `v_eddy` lock their quantum to `u` / `v` (setting `quantum` on them is refused; `max` may be set). Setting an entry for `age` is refused. The bounds `change_<p>` (the change of a property `p` of `change_sums`) and `delta_<name>` (the change of `name` over one step in a `sums` item) take `max` only (default: twice the `max` of `p` or `name`); their quantum is that of `p` or `name`, which must be a quantity with `quantum` and `max`. A derived scalar is a quantity when its entry sets both. `I_max = int(rint(max / quantum))` must be `< 2⁵³` (and `< 2³¹ − 1` for velocity components used by a `reference` or by `age_moments` with `velocity: true`). |
| `beyond_max` | `refuse` | What happens when a finite sample in a `sums`, `age_moments` or `pair_separation` (`moments: true`) item exceeds its quantity's `max`: `refuse` (stop the run at that step, binned or not) or `count` (exclude the sample from every sum of that item or block and increment its `beyond` counter per bin; `statistics/quantities_and_sums.md` §6.3–§6.4, `statistics/age_moments.md` §6.7, `statistics/pairs.md` §6.14). |
| `fields` | `{}` | Named static gridded scalar fields `{<name>: {grid, file, var}}` (§7.2; `statistics/places.md` §5.6). |
| `references` | `{}` | Named static mean-velocity fields `{<name>: {grid, depth_bins, file, u, v}}` for `u_eddy` / `v_eddy` in `sums` and `age_moments` (§7.2; `statistics/places.md` §5.6). `depth_bins` is required in 3-D runs and refused in 2-D runs. |
| `groups` | — | `{file: path, var: name}`: NetCDF file assigning a non-negative integer group (fitting in int32) to each particle (`particle`, optional `job`, and `var`), enabling `by: group` on every dense item type for two-pass analyses (`statistics/groups_and_classes.md` §6.8). Written from a first-pass store by `kelp.statistics.analysis.write_groups`. Both `file` and `var` are required. |
| `classes` | — | `{count: K, seed: s}`: put every particle into one of K hash classes (`2 <= K <= 64`, `seed` an integer ≥ 0, both required), enabling `by: class` on every dense item type but `pair_separation` and the class spread after the run (`statistics/groups_and_classes.md` §6.13). The classes are recomputed at every start and never checkpointed. |
| `end_record` | — | `true`: keep the end record of every particle (`end_n`, `end_status`, `end_reason`, `end_lon`, `end_lat`, `end_z`, `resuspensions`) as columns of the `_set` table, 38 bytes per particle (`statistics/per_particle.md` §6.12). `false` is the same as leaving the key out. |
| `seed_grid` | — | `{shape: [rows, columns]}` or `{shape: [levels, rows, columns]}`: declares that the rows of the seed file form a lattice in C order (columns fastest), `rows, columns >= 2`, `levels >= 1`, for the FTLE helper (`statistics/snapshots.md` §6.11). A single integer is refused. The product of the shape times `time.n_pulses` must equal the number of particles of the whole run, checked before any output; a shard needs the `shards_meta.npz` manifest beside its seed file. A seed file sorted with `utils/sort_seeds.py` is no longer in lattice order. |
| `headroom` | the full run: its particles (for a shard with `shards_meta.npz` beside its seed file, the whole release) × its planned steps | `{particles: P, steps: S}`: the size of the largest merged store this run will become part of, used for the integer-overflow check at start, in every merge and in `kelp info` when it knows the scope (`statistics/memory_and_cost.md` §11). Both integers ≥ 1. |
| `items` | — (required) | The non-empty list of statistics items ([§7.4](statistics_items.md)). |

**`trajectories: {every_nth: N}` on a gridded seed file.** The selection keeps the
particles whose global index is a multiple of N, whatever their position. On a seed
file written as a regular grid row by row, a row length that shares a factor with N
keeps whole columns or bands of the grid instead of an even sample. Choose N coprime
with the row length (no common factor), sort the seeds first with
`utils/sort_seeds.py`, or use `{sample: p, seed: s}`, whose selection does not depend
on the order of the seed file. The YAML integer `sample: 1` is read as `1.0` and keeps
every particle without hashing.

Names (of grids, labels, fields, references, bins, windows, variables and items)
are letters, digits and single underscores, starting with a letter
(`[A-Za-z][A-Za-z0-9_]*`, no `__`). Dates (`origin`, `every_steps_origin`) are ISO
dates `YYYY-MM-DD` or `YYYY-MM-DDTHH:MM[:SS]`, without a time zone or fractional
seconds. A box `[lon0, lon1, lat0, lat1]` needs `lon0 < lon1 <= lon0 + 360` and
`-90 <= lat0 < lat1 <= 90`; a box over the antimeridian is written with
`lon1 > 180`, e.g. `[170, 190, -10, 10]`.

### 7.2 Grids, labels, fields and references

| Form | Meaning |
|---|---|
| `{healpix: nside}` | HEALPix NEST pixels; `nside` a power of 2 from 1 to 2**29. Above `nside` 8192 a `box` is required. |
| `{healpix: nside, box: [lon0, lon1, lat0, lat1]}` | The pixels whose centres lie in the box (only a HEALPix grid takes a `box`; a box with no pixel centre is refused at run start). |
| `{lonlat: {lon: [start, stop, step], lat: [start, stop, step]}}` | A regular lon-lat grid. The three numbers are cell **edges**: the edges are `start + k·step`, and `stop − start` must be a whole number of steps. `lon` needs `start < stop <= start + 360`, `lat` needs `-90 <= start < stop <= 90`. A point exactly on an edge belongs to the cell that starts there. |
| `{lonlat: {file: path}}` | A lon-lat grid from a file whose 1-D `lon` and `lat` coordinates are the cell **centres** (regular to 1e-9 relative); the edges lie half a step outside them. |

A lookup file with centres −85.000, −84.975, …, 1.000 (step 0.025°) is the grid
`lon: [-85.0125, 1.0125, 0.025]`, or simply `lonlat: {file: <that file>}`
(`statistics/places.md` §5.1 has the rule at the edges and at the 0/360 seam).

| Label form | Meaning |
|---|---|
| `{grid: g, file: path, var: name}` | An integer variable of the file, `(layer, lat, lon)` or `(lat, lon)` on a lon-lat grid (centres as above), `(layer, cell)` or `(cell,)` on a HEALPix grid (a `cell` or `pixel` coordinate, when present, must hold the NEST pixel ids in ascending order). Values ≥ 0 are labels, −1 means no label. |
| `{grid: g, boxes: {name: [lon0, lon1, lat0, lat1], ...}}` | One label per box, in the listed order: a cell gets the label of the **first** box that holds its centre. One layer. |
| `{derived: {field: f, band_km: b, combine: c, entry_labels: name}, grid: g}` | Labels worked out at the particle from the static field `f`, without a label file: `combine` is `side`, `label` or `2*label+side` ([places.md](../statistics/places.md) §5.3). `entry_labels` (not with `side`) and `grid` (that of `f`) may be left out. |
| `{grid: g, polygons: path}` | A GeoJSON `FeatureCollection` of `Polygon` features with distinct `properties.name`; a cell gets the label of the first polygon that holds its centre. One layer. Each polygon is planar in its raw longitudes (holes by the even-odd rule); a centre is inside when it is inside at `lon`, `lon − 360` or `lon + 360`, so 170 … 190 holds −175 and a box from −180 to 180 holds every longitude. An edge spanning more than 180° of longitude (other than exactly 360°), e.g. an unsplit 170 → −170, is refused with its polygon, ring and edge named: split the polygon at the antimeridian (RFC 7946 §3.1.9) or write 170 … 190. |

An item takes a `grid` (with `by: cell`) or `labels` (with `by: label`), never both.
A label item counts once per label layer (dims `layer`, `label`), except
`field_events` with `label_per_entry: true` ([§7.4](statistics_items.md)).

| Static input | Form | Meaning |
|---|---|---|
| `fields.<name>` | `{grid: g, file: path, var: name}` | Static scalar field on grid `g`: dims `(field, lat, lon)` or `(lat, lon)` on a lon-lat grid (at least 2 × 2 centres, matching `g`'s centres to 1e-9 relative, never reordered; evaluated bilinearly, periodic on a 360° grid, NaN outside hull or beside any NaN corner), or `(field, cell)` / `(cell,)` on a HEALPix grid (full NEST length `12·nside²`, nearest pixel; refused by `field_events` and `age_moments`). CF scale/offset/fill applied. |
| `references.<name>` | `{grid: g, depth_bins: d, file: path, u: uname, v: vname}` | Static mean geographic velocity (`u` east, `v` north, m s⁻¹) on grid `g`: dims `(layer, lat, lon)` or `(layer, cell)` in 3-D (`depth_bins` required, `layer` length = bin count), `(lat, lon)` or `(cell,)` in 2-D (`depth_bins` refused). Decoded once at start to int32 using the quanta of `u` and `v`; finite values beyond the bound of `u` or `v` are refused at start (`statistics/places.md` §5.6). |

### 7.3 Cohorts

| Key | Meaning |
|---|---|
| `cohorts.by` | The cohort keys, a non-empty list of `release_time`, `release_depth`, `release_label`. Every key defined below must be listed here. |
| `release_time` | Without a definition: one cohort per release step (cohort column `release_step`). With `{bins_days: d}` and an optional `origin: ISO date`: one cohort per release-time bin of `d` days counted from the origin (default the start of the run's first step; column `release_bin`). |
| `release_depth` | Without a definition: one cohort per distinct release depth. With `{edges_m: [e0, e1, ...]}`: the release depth binned by these edges (−1 outside them). 3-D runs only: a 2-D run has no release depth and is refused when it starts. |
| `release_label` | `{labels: name, layer: k}`: the label of the release position; `layer` may be left out only when the labels have one layer (box labels: `layer` 0). Labels of the form `derived` are refused. Required when `release_label` is listed. |

The cohort of each particle is computed once, when it is released, and never
changes.
