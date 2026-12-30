# In-run statistics: the store, checkpoints, thinned trajectories

> **Covers:** layout and generations of the store, checkpoints and resumed runs, chains, and which trajectories are written.
> **Index of the guide:** [statistics.md](../statistics.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/statistics/store.py:StatisticsStore`.

## §7 The store, checkpoints and restarts

### 7.1 Layout

The store is a Zarr v3 directory of parts that are never written over:

```
<store>.zarr/
  zarr.json                          root attributes, written once
  rows/<item>/p<8-digit number>/     unnamed event-row stream (at most 1,000,000 rows per part)
  rows/<item>__<stream>/p<8-digit>/  named event-row stream (e.g. holds, values, status)
  gen_<N>/dense/<item>/              the counts, sums and coordinates of generation N
  gen_<N>/tables/<item>/             the tables at the end of N (_set: particles and
                                     cohorts, the end record, the release columns;
                                     per-particle crossing summaries; pending passes;
                                     region open stays and optional per-particle region table;
                                     along_path tables; positions at ages;
                                     the first line reached; the open state of pairs)
  gen_<N>/record/zarr.json           the record of generation N
```

The root attributes describe the run: `kelp_statistics_format` (1 for
configurations using only `counts`, `failures`, `crossings` without
`log_properties`, `horizon_crossings` without `log`/`log_properties`, and
`snapshots` without `by: group`; 2 when the configuration sets `variables`,
`quantities`, `beyond_max`, `fields`, `references`, `groups`, `classes`,
`end_record`, `seed_grid`, a trajectory hash sample, `sums`, `field_events`,
`regions`, `age_moments`, `budget`, `along_path`, `by: group`, `by: class`,
`log_properties`, `horizon_crossings` `log`, `per_particle` on `snapshots`,
`pairs`, `pair_separation`, `face_transports`, `derived`, `field_excursions` or
`first_of_set` on `crossings`, `true` or `false`), `store_uuid`, the canonical configuration text
`statistics_config`, `input_provenance` (the SHA-256 of every input file,
including `fields`, `references` and `groups` files), the clock (`t_g0`,
`t_g0_hex`, `dt`, `direction`, `time_units`, `time_calendar`), `job`,
`realization`, `particle_offset`, `n_particles`, `particle_range`,
`leg_first_step`, `planned_steps`, `headroom_scope`, `expected_particles`,
`kelp_version`, `release_fingerprint` (on format-2 stores: SHA-256 of the
release `lon`, `lat`, `z` and `release_time` arrays in particle order, then of
the seed columns the run's modules read, [§6.8](groups_and_classes.md)),
`seed_grid` (the lattice shape, when it is set, [§6.11](snapshots.md)),
`compat` (the compatibility record, §7.3) and `resumed_from` (the store and
generation a resumed leg continues). A store with a format this version does
not read was written by a newer KELP version: `open_statistics` and
`utils/concat_statistics.py` refuse it and name the formats they read (1 and
2). The configuration text keeps every mapping sorted and every list in its
given order: boxes, lines, items and cohort keys are order-sensitive, and their
order is part of the configuration a merge compares. Keys that are not set
(`variables`, `quantities`, `beyond_max`, `fields`, `references`, `groups`,
`classes`, `end_record`, `seed_grid`, `log_properties`, `horizon_crossings` `log`,
`per_particle` on `snapshots`, `pairs`, `derived`, `first_of_set` on `crossings`, `log_instants` and
`change_sums` on `field_events`) are omitted from `statistics_config`, so format-1
stores stay byte for byte unchanged.

Each part of event rows is sorted in canonical order:
`(job, particle, *subkey, g, ordinal)` (without `job` in an unmerged, `legs` or
`shards` store). A format-1 crossing stream keeps its single subkey `"line"`;
streams in format 2 store their subkey as a list of zero or more columns (empty
for `horizon_crossings`, `["layer", "region"]` for `regions`, `["field",
"level", "hold"]` for `field_events` `holds`, `["field"]` for `values` and
`status`, `["partner"]` for `pair_separation`). A `pending` table carries its own row dimension `pending` (rather
than `particle`) with global `particle` indices sorted by `(particle, field,
level, hold)`; a `regions` table carries `(particle, layer)` open-stay arrays
and, with `per_particle: true`, `(particle, region)` summary columns. An item
without dense arrays (`along_path`) writes only its table; an `along_path` table
has one row per particle, with `exposure_s` on `(particle, region, decay)`, and a
positions table has the dims `(particle, snapshot_age)`. The `_set` table holds,
besides the particles and their cohorts, the end record ([§6.12](per_particle.md)) and the release
columns ([§6.11](snapshots.md)) when they are configured. Step columns of the tables (`end_n`,
`release_n`, `min_n_*`, `max_n_*`, `first_contact_n`, `last_contact_n`, the `*_n`
columns of `regions`, `first_hit_g`) hold −1 for "none". A run with several realizations
(`time.num_runs`) writes one store per realization.

### 7.2 Generations and what "complete" means

The store grows in **generations**. Generation N is written in this order: the
event rows buffered since N−1 (as new parts), the dense snapshot, the tables,
then the record — written to a temporary file, synced and renamed into place. The
record lists the row parts and the checksums of the snapshot and the tables. A
generation is **complete** when its record exists and holds its own number;
readers and merges use one complete generation and ignore every row part its
record does not list. The previous generation is removed only after the next one
(and, with checkpoints, its restart, §7.3) is in place, record first. "In place"
means written and closed by the process: the protocol survives a killed process,
not the loss of power before the file system flushed its buffers.

A run that ends normally always writes a final generation, also without
checkpoints and also when no step ran (an empty generation). A run that stops
with an exception writes none: its store holds the last checkpoint generation, or
no complete generation at all. A new run replaces a store that exists at its
destination; a fresh run with checkpoints (not a resume) first removes the
standalone restart an earlier run left beside it (§7.3), so no restart names a
generation of the deleted store, even when the new run is killed before its first
checkpoint.

### 7.3 Checkpoints, restarts and resuming

With `numerics.checkpoint_freq > 0` a run with statistics writes its checkpoint as
a **standalone restart file beside the store** (`<store without .zarr>_restart.nc`,
e.g. `tracks_stats_restart.nc`), replaced atomically at every checkpoint (a
temporary file renamed into place). It holds every particle and the statistics'
own state (`restart_stats__<item>__<name>` variables and the `restart_statistics`
attribute). Each checkpoint step (`(g + 1) % checkpoint_freq == 0`) and the last
step are statistics checkpoints, in the order: generation N complete → the
restart naming N → generation N−1 removed. So after a kill the newest restart
always names a complete generation.

The trajectory file's own restart block is unchanged and holds no statistics;
with `trajectories: all` the trajectory file is the file of the run without
statistics. A statistics run is resumed from the standalone restart:
`load_restart(path)["statistics"]` returns its state (`None` for a file without
one, and always for a trajectory file's embedded block), and a driver passes it to
the next leg (`build_statistics_set(..., restart=..., start_step_i=...)`; the leg
driver of the `kelp-experiment` skill does this). A resume without the
`statistics:` section is allowed and writes no store.

**What a resume compares.** Before the resumed leg opens any output:

- the restart must hold statistics;
- the compatibility record must be equal in each of its sections: `run` (the
  `mode`, `numerics`, `mesh`, `data` and `time` sections, without the output paths,
  `data.inicloud`, `data.particle_offset`, `data.ts_convention` (except as
  `"teos10"` when a configured physics module reads it, e.g. `modules.buoyancy`
  with a settling `law`) and the output, flush, checkpoint,
  prefetch (including `prefetch_background`), shared-field, `output_float32` and resume settings (`resume`, `max_wall_minutes`, `stop_every`); `time.max_age_days`, `time.release_dates`, `mode.w_source`,
  `mesh.wet_mask_vars`, `data.aux_streams`, `data.maps` and `data.eddy_velocity` enter it only when set, and a
  resume that adds, removes or changes one is refused), `resolved` (what the run resolved: the
  integrator, the interpolation, the time averaging, the rotation, the kelp version
  and so on), `data_stat` (name, size and modification time of the mesh and of every
  input file, those of auxiliary streams, maps, the eddy velocity and a tidal atlas included), `statistics` (the section without `output_path`, `max_memory_gb`,
  `trajectories`, `job` and any `field_events` `pending_capacity` — so a resumed
  leg may raise `pending_capacity` after a capacity stop, [§6.5](field_events.md); when
  `data.ts_convention: teos10` and `statistics.derived` is configured, each entry
  of `derived` carries `"ts_convention": "teos10"`, while `eos80` and runs without
  `derived` omit it so omitting the key and setting `eos80` explicitly share one
  compatibility record and resuming `eos80` against `teos10` with derived scalars
  is refused naming `statistics.derived.<name>.ts_convention`), `provenance`
  (the SHA-256 of every statistics input, including `fields`, `references` and
  `groups`) and, only in a run with `statistics.weights`, a sixth section
  `weights` — for static weights, the quantum, the units, the particle count,
  the exact sum `Σ q_p` and the SHA-256 of the `q_p` bytes (so a resume whose
  weight column differs is refused with `weights.sha256 differs`, although
  `data.inicloud` itself is not compared); for dynamic weights
  (`statistics.weights.property`), the static fields `property`, `quantum`,
  `max`, `units` and `particles` only (no live sum or digest, so a resumed leg
  with decayed weights stays compatible, [§6.2](weights.md)); with `statistics.pairs` a section `pairs` (the digest of
  the pair list), and with physics modules a section `modules`;
- `job`, `realization`, the particle range and the planned steps must be equal —
  the planned length of the run (`time.n_steps`) may not change;
- so the input files must be the same, unchanged files, and the kelp version the
  same (it is part of `resolved`);
- the leg must start at the step after the restart's step;
- the clock must agree: `dt`, direction, time units and calendar, and the start of
  step 0 within 1e-6 s (the restart's `t_g0` is then reused);
- the statistics state must hold every array the items need: a per-particle
  crossing summary without `net`, a `field_events` restart missing any of its
  `band`, `band_lo`, `band_hi`, `done` or `pending_*` arrays, a `regions`
  restart missing `open_region`, `open_entry_n`, `open_source`, `visited` (with
  `first_entries: true`) or any per-particle column (with `per_particle: true`),
  an `age_moments` restart missing `turns` (with `displacement: true`) or
  `u_release` / `v_release` (with `velocity: true`), an `along_path` restart
  missing one of its columns, a `snapshots` item with `per_particle: true`
  missing `pos_lon`, `pos_lat`, `pos_z` (3-D) or `pos_state`, the state of a `pair_separation` or `field_excursions` item, or an end record
  missing one of its columns (`restart_stats___set__<column>`) is refused by name
  before the leg's store is created.

What is recomputed at every start and never checkpointed or compared: the hash
classes and the trajectory selection (both pure functions of the global particle
index, the job and the seed), the release columns of the `_set` table (formed from
the release positions the particle state carries), the particle weights and the
group index and the pair list (compared through their digests). `classes` is part of the statistics
configuration, so a resume with other classes is refused; `trajectories` is not
compared, so a resumed leg may write another selection.

Each leg of a custom chain driver writes its own store (with `resumed_from` naming the
store and generation it continues); those legs are merged with `--kind legs` ([§8](merging.md)).

**Continuing the same store in resume mode (`kelp run --resume`).** With
`numerics.resume: auto` (CLI `--resume`, [running.md](../running.md)), `kelp run` does
not create separate leg stores: it **continues the same statistics store** in place
(`StatisticsStore.reopen` + `build_statistics_set(..., continue_store=True)`). Setting
`numerics.max_wall_minutes` or `numerics.stop_every` alone writes the resumable layout
and stops on the budget or at the next multiple of `stop_every`, but without
`resume: auto` / `--resume` a subsequent invocation removes the old restart and starts
fresh from step 0. On reopen, the store verifies `store_uuid` and the checkpoint's generation `G`, removes any
later or older `gen_*` directories and any row parts not listed in generation `G`'s
record, and keeps generation `G` (the **base generation**) on disk for the whole job.
Every commit of the resumed job folds its in-memory counts into generation `G` using the
exact same `legs` merge rule (`merge.fold_legs`: union of window/cohort coordinates,
int64 sums added, tables from the current state, row parts = base parts + new parts,
`covered_steps = [0, c]`), so the resulting store equals the uncut store without any
`--kind legs` merge. `retire_previous()` never removes the base generation `G`; it is
retired (`retire_base()`) only after the job's final restart (a stop by the wall
budget, by `stop_every` or by `SIGTERM`, or the normal end) is in place, so a kill at any point leaves either `G` or a newer restart-committed
generation intact. Each commit adds the job's counts into the arrays of `G` it reads, in place, so
preflight counts the base generation's dense-array bytes once in its working-memory
estimate against `statistics.max_memory_gb` (part `base generation`): a resumed job
needs what the same job run fresh needs plus that part. Arrays with a `window` dim
grow by the job's windows into new arrays and count their bytes in `G` and in the job
again. The per-particle tables of `G` are read and checked against their checksum one
array at a time and not kept (only the cohort table is): the part counts the largest
table array when it exceeds that window growth. Sharded resume-mode runs
merge directly with `utils/concat_statistics.py --kind shards`.

### 7.4 Chains

For most multi-job runs, `kelp run --resume --max-wall` ([running.md](../running.md)) continues one
statistics store across jobs with no legs merge needed. When a custom driver wants
separate per-segment trajectory and statistics stores, each leg writes its own store and
standalone restart, resumes from the previous leg's restart, and merges at the end with
`python utils/concat_statistics.py --kind legs`, which equals the uncut store bit for
bit.

## §10 Trajectories next to the statistics

`statistics.trajectories` decides what the trajectory file still holds:

- `all` (default) — every particle; the file is the file of the run without
  statistics.
- `{every_nth: N}` — the particles whose **global** index is a multiple of N, under
  their global ids, with the attributes `statistics_trajectories = "every_nth:N"`
  and `n_particles_run`. The thinned file has no embedded restart block (the
  standalone restart holds every particle), and `utils/concat_trajectories.py`
  merges thinned shards. A shard that selects no particle cannot be written as
  `.nc`: use a `.zarr` output (a store of zero trajectories), a smaller N, or
  `none`. The record sampling of scalar fields and the un-rotation still run on
  every particle. The selection is by global index, not by position: on a seed file
  written as a regular grid row by row, a row length that shares a factor with N
  selects stripes of the grid. Choose N coprime with the row length (no common
  factor), sort the seeds first with `utils/sort_seeds.py`, or use a hash sample.
- `{sample: p, seed: s}` (`0 < p ≤ 1`; `seed` an integer ≥ 0, required when
  `p < 1`) — a deterministic random subset that does not depend on the layout of
  the seed file: a particle is kept when its 64-bit hash of the global index, the
  job key and the seed (with a purpose of its own, independent of the hash
  classes, [§6.13](groups_and_classes.md)) lies below the exact integer threshold `floor(p · 2⁶⁴)`. The kept
  fraction is `p` in expectation, the exact number of kept particles is known at
  start, and a shard keeps exactly the particles the unsharded run keeps; the same
  index in two jobs gives independent choices. `p = 1` keeps every particle without
  hashing (the YAML integer `sample: 1` is read as `1.0`). The thinned file follows
  the paths of `every_nth`: the kept particles under their global ids, the attributes
  `statistics_trajectories = "sample:<p>:<seed>"` (`"sample:1.0"` without a seed) and
  `n_particles_run`, no embedded restart block, and `utils/concat_trajectories.py`
  merges thinned shards whose attributes are equal, a shard that keeps no particle
  included. A shard or a small run that keeps no particle is written as a Zarr store
  of zero trajectories and refused as NetCDF, as with `every_nth`. The kept ids are
  hashed ids, not multiples of N. The selection is recomputed at every start and not
  compared on resume.
- `none` — no trajectory file at all and no record sampling; the output path
  still names the default statistics store. `run_single_realization` then returns
  an empty record and refuses a writer.
