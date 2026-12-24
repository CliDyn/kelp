# In-run statistics: merging stores

> **Covers:** legs, shards and jobs, what must agree, and what is equal to the run in one piece.
> **Index of the guide:** [statistics.md](../statistics.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/statistics/merge.py:concat_statistics`, `utils/concat_statistics.py`.

## §8 Merging stores

`utils/concat_statistics.py` (Python: `kelp.statistics.merge.concat_statistics`)
merges stores into one store of the same format, with one generation:

```bash
python utils/concat_statistics.py --kind legs   leg_merged.zarr segments/stats_*.zarr
python utils/concat_statistics.py --kind shards run_merged.zarr s0_stats.zarr s1_stats.zarr
python utils/concat_statistics.py --kind jobs   all_jobs.zarr jobA.zarr jobB.zarr
```

The kinds compose in the order **`legs` → `shards` → `jobs`**: the legs of each
shard first, then the shards of each job, then the jobs. A jobs-merged store cannot
be an input of any further merge. Every check runs before anything is written, and
a refusal starts with `statistics merge (--kind K):` and names the input and the
field.

| Kind | Inputs | Compared between the inputs | Validated on their own |
|---|---|---|---|
| `shards` | the particle shards of one run | every section of the compatibility record (of the `weights` section `quantum`, `units`, `property` and `max`, of the `pairs` section only `max_cluster`; `statistics.derived.<name>.ts_convention` when `teos10` with `derived`), `job`, `realization`, the clock, the covered steps (equal) | particle ranges disjoint, together the expected range: the stores' own `expected_particles`, `--expected-particles N` (counted from the smallest particle offset of the inputs) or `--manifest shards_meta.npz`, every source given agreeing; a missing shard is refused |
| `legs` | the consecutive legs of one particle set | every section of the compatibility record (`statistics.derived.<name>.ts_convention` when `teos10` with `derived`), the `weights` and `pairs` sections whole, `job`, `realization`, the particle range, the clock | every leg but the last read through its complete generation that ends at the step before the next leg starts; each later leg resumed from exactly that store and generation; gaps, overlaps, an input given twice and two legs that start at the same step are refused |
| `jobs` | independent runs of one experiment | every section of the compatibility record (`statistics.derived.<name>.ts_convention` when `teos10` with `derived`) without the time window (`start_time_idx`, `start_date`, `n_steps`, `end_time_idx`, `duration_days`, `n_pulses`, `pulse_interval`, `release_dates`; `time.max_age_days` may differ when every job sets it, and a job with it next to one without it is refused naming `run.time.max_age_days`) and, of the `weights` section, `quantum`, `units`, `property` and `max` (of the `pairs` section only `max_cluster`); `realization`, `dt`, direction, time units and calendar | distinct `statistics.job` keys; a calendar axis in every job; whole-second `t_g0` and `dt`; every job a whole, non-negative number of steps after the first job in run order; equal sampling phases (`every_steps`), equal fixed-window origins, equal follow-up cutoffs; release-time cohort bins without `origin` only when every job has the same `t_g0` |

What the claims mean:

- **shards**: the shards must cover the same steps, so a killed shard and its
  resumed leg are merged with `--kind legs` first. The merged store equals the
  unsharded run's bit for bit where the shards' trajectories equal the unsharded
  run's — which sharded runs do, stochastic ones included, except on rotated
  meshes, where the seed rotation rounds differently for different batch sizes.
- **legs**: the merged store equals the uncut run's bit for bit.
- **jobs**: the jobs are placed on the step grid of the first job in run order;
  every step of a job becomes `g + rebase` on that grid, and rows and tables gain a
  `job` column. The equal time units mean the same epoch: jobs whose datasets start
  at different first records are refused, as no conversion between epochs is made.
  Jobs with `min_follow_up_days` need planned ends that coincide on the common grid.
  The merged store equals the store of one combined run bit for bit only when the
  flow is deterministic (no random draws), with one structural difference for `budget`:
  the `budget` item counts each job inside its own coverage only (`not_released` before
  a job's start and every status after its end are not counted for that job, so a
  `--kind jobs` merge of per-pulse runs differs from a single pulsed run on steps a job
  does not cover).
- **weights** (only for stores of runs with `statistics.weights`, [§6.2](weights.md)): the weight
  twins are dense arrays and are added like the counts. A `legs` merge compares the
  whole `weights` record of the compatibility record and keeps it. A `shards` or
  `jobs` merge compares `quantum`, `units`, `property` and `max` (refusing to mix
  a static store with a dynamic store, or two dynamic stores with differing
  `property` or `max`). For static weights, the merged record sums `particles` and
  `sum_q` as exact integers; for `shards` the digest becomes the SHA-256 of the
  inputs' `[particle_offset, particle_count, digest]` triples in particle order
  (so a later `legs` merge of shard-merged stores still compares every shard's
  weights); for `jobs` the digest is empty (`null`), since a jobs merge is the
  last. For dynamic weights, the merged record keeps `property`, `quantum`, `max`
  and `units` and sums `particles` (no `sum_q` and no digest). For static weights,
  the shards digest depends on how the shards are grouped: merging four shards at
  once gives another digest than merging two pairs and then the two results, and a
  `legs` merge of two leg results grouped differently is refused on
  `weights.sha256`. Merge the shards of every leg the same way.
- **pairs** (only for stores of runs with `statistics.pairs`, [§6.14](pairs.md)): the `pairs`
  section of the compatibility record merges as the `weights` section does — a
  `legs` merge compares it whole; a `shards` or `jobs` merge compares only
  `max_cluster` and writes the summed pair count with, for `shards`, the SHA-256 of
  the inputs' `[particle_offset, particle_count, digest]` triples and, for `jobs`,
  no digest. The pair tables concatenate for shards and jobs and take the last leg on
  a legs merge; in a `jobs` merge `a` and `b` stay the indices of their own job and
  `last_g`, `closed_n` are rebased where ≥ 0.
- **modules** (only for stores of runs with a `modules:` section, [configuration/modules.md](../configuration/modules.md)
  §8): every merge, of any kind, compares the `modules` section of the compatibility
  record whole (each module's name, id, version and settings) and keeps it; stores of
  runs with other modules or other module settings are refused.
- **face transports** ([§6.15](transports.md)): the face arrays, `outside` and their weight twins
  are dense and add like the counts, windows on the union of their keys; the cell
  identity holds in the merged store for every cell, because it holds in every
  input. The four coordinates `lat`, `lon`, `lat_edge` and `lon_edge` (and
  `depth_edge`, `vertical_lo`, `vertical_hi`, `face`) must agree by value.
- **maximum age** (`time.max_age_days`, [§4](clock_and_status.md)): a `jobs` merge accepts jobs that
  each retire their particles at their own age, as long as every job sets the key
  (the expiry layout — the `expired` entries, the fifth `budget` status, end
  status 3 — is then the same in all of them); `shards` and `legs` merges keep
  requiring the same value. A groups file ([§6.8](groups_and_classes.md)) written from such a jobs-merged
  store serves the second pass of every job: the trajectory key counts a set
  `max_age_days` only as set, not by its value.
- **the additions to `field_events`** ([§6.5](field_events.md)): the `holds` rows with `log_instants`
  concatenate, with `x_g` rebased like `g` and `at_g` in a `jobs` merge, and the
  `pending` table's `x_g` is rebased where ≥ 0; the `change_*` arrays, `returned`,
  `returned_outside` and their twins add. The interval state and `home` ride the
  restart of a leg. `field_excursions` ([§6.20](field_excursions.md)) has dense arrays only, which add.
- **first line reached** ([§6.17](transports.md)): the four `first_hit_*` columns concatenate for
  shards and jobs and take the last leg on a legs merge; a `jobs` merge rebases
  `first_hit_g` where it is ≥ 0 and keeps −1. `first_hit`, `first_hit_outside` and
  their weight twins add.

As the compatibility record includes the kelp version and the fingerprints of the
input files, every kind needs inputs written by one kelp version from the same
files (including any `groups` file), and sharing one store format (1 or 2).
Dense counts and fixed-point sums are added on the union of their coordinates
(cohorts by their cohort-table row, windows by key; fixed coordinates such as
`group`, `region`, `source`, `cause`, `duration`, `moment_age` and
`field_index` must agree by value across inputs). Tables merge by their
declared row dim (`particle`, `pending`) with `concat` for shards and jobs and
`last` for legs: a `regions` item's `(particle, layer)` open-stay arrays and
`(particle, region)` per-particle columns concatenate across shards and jobs
and take the final leg on a legs merge, with all five `*_n` step columns
(`open_entry_n`, `first_entry_n`, `first_exit_n`, `last_entry_n`,
`last_exit_n`) rebased in a `jobs` merge only where `>= 0` (leaving `−1`
untouched). The same rule rebases the `_set` columns `end_n` and `release_n` and
the `along_path` instants `min_n_<q>`, `max_n_<q>` (named by the configured
`extrema`), `first_contact_n` and `last_contact_n`. The float64 columns of the end
record, the positions tables and the `along_path` tables are values of single
particles and are only ever concatenated, never added. The dense arrays of an item
with `class` in `by` are added class by class, aligned on the `class` coordinate,
and a `budget` item's arrays add like the counts. Rows of every unnamed and named stream (including `regions` rows
with subkey `["layer", "region"]`) are merged in canonical order, with every
declared step column (`g`, `at_g`, and non-negative table step columns;
`first_g` / `last_g` on crossing summaries where `count > 0`) rebased in a
`jobs` merge. `age_moments` has no tables and no rows; its dense arrays add.

**Bounded-memory row merge (`--chunk-rows`).** Event rows are merged in particle
ranges of at most about `chunk_rows` rows (CLI `--chunk-rows N`, Python
`concat_statistics(..., chunk_rows=N)`; default `4 × 1,000,000 = 4,000,000` rows)
using a coarse index computed part by part, so peak memory stays of the order of
three times the bytes of `chunk_rows` rows plus a small per-part index,
independent of the total number of rows. The merged output does not depend on
`chunk_rows`; the read cost does. Because each row part is stored as one chunk,
every particle range reads every overlapping part whole: a raw store's parts
(written step by step across all particles) are read roughly
`2 × rows / chunk_rows` times, whereas an already-merged store's parts (sorted in
canonical particle order, 1,000,000 rows each) are read about
`1 + 2,000,000 / chunk_rows` times (about 1.5 passes at the default). For raw
stores with tens or hundreds of millions of rows, raise `--chunk-rows` as memory
allows to reduce repeated reads.

The merged particles and the covered step span must fit the smallest `headroom`
scope of the inputs, per axis ([§11](memory_and_cost.md)). The merge writes directly at the output path:
an interrupted merge leaves a store with no complete generation, which readers
refuse; `--force` replaces an existing output. A merged store keeps a list of
coverages per item (one per leg, or per job with its `rebase`) and the root
attributes `merged_kind`, `merged_from`, `particle_ranges`, `n_particles_total`,
`legs`, `covered_span` and `jobs`. The root `release_fingerprint` stays after a
legs merge and is dropped by a shards or jobs merge; a jobs merge records each
job's fingerprint in its `jobs` entry.
