# In-run statistics: groups (two passes) and hash classes

> **Covers:** a split by a property known only after a first run, and the sampling error from hash classes.
> **Index of the guide:** [statistics.md](../statistics.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/statistics/groups.py:load_groups`, `src/kelp/statistics/analysis.py:write_groups`, `src/kelp/statistics/hashing.py:hash_classes`, `src/kelp/statistics/analysis.py:class_spread`.

### 6.8 Particle groups and two-pass runs (`statistics.groups`, `by: group`)

Some analyses split statistics by a particle property that is known only after
a run finishes — for example, final fate, region of arrival, or whether a
particle crossed a front. `statistics.groups` and `by: group` support this as a
reproducible two-pass workflow.

**The groups file.** `statistics.groups: {file: path, var: name}` points to a
NetCDF file with one 1-D row dimension (of any name), an integer `particle`
variable (global particle index in its run, pulses included), an optional
integer `job` variable (omitted for a single-job file, in which case all rows
apply to the reading run's job), and the configured integer group variable
(values `>= 0` fitting in int32). Every particle in the run's `(job,
particle_offset .. particle_offset + n_particles)` range must appear exactly
once; missing or duplicated rows are refused with their counts. Shards read
only their own `[particle_offset, particle_offset + n_particles)` slice.

**`by: group` on every dense item.** When `statistics.groups` is set, `group`
is accepted in `by` on every dense item type (`counts`, `failures`, `crossings`,
`horizon_crossings`, `snapshots`, `sums`, `field_events`, `regions`,
`age_moments`, `budget`, `pair_separation`, `face_transports`, `field_excursions`);
using `by: group` without `statistics.groups` is refused at
load. The `group` coordinate of every item is the sorted distinct group values
of the **whole** groups file (not only the values present in one shard), so
shards and jobs align cleanly on merge. On `snapshots`, `group` is also carried
on `outside` and `ended` so every age's row sum holds per group ([§6.1](snapshots.md)).

**Two-pass workflow.**

1. Run **pass 1** to compute the trajectories and whichever statistics decide
   each particle's group (for example, `regions` with `per_particle: true` or
   `log: true`, `crossings` with `per_particle: true`, or `field_events`).
2. Open the pass-1 store (`res = open_statistics(...)`), compute a 1-D array of
   non-negative integers `values` aligned with `res.table("_set")` (which works
   identically on a single run, a shard-merged store or a jobs-merged store),
   and write the groups file with:

   ```python
   from kelp.statistics import open_statistics
   from kelp.statistics.analysis import write_groups

   res = open_statistics("pass1_stats.zarr")
   write_groups("fates.nc", res, values, var="fate")
   ```

3. Run **pass 2** with the same flow configuration, `statistics.groups: {file:
   fates.nc, var: fate}` and `by: [..., group]` on the items you want split.
   Because statistics never alter integration, pass 2 reproduces the pass-1
   trajectories bit for bit.

**What the trajectory key holds and what pass 2 checks.** `write_groups` writes
five global attributes to the NetCDF file:

- `group_values`: sorted distinct int32 group values of the whole file (checked
  against the group variable at start; read by `kelp info` without scanning all
  rows).
- `trajectory_key`: SHA-256 of the trajectory-determining compatibility fields
  common to every job of an experiment — the `run` section without the per-job
  time window keys (`start_time_idx`, `start_date`, `n_steps`, `end_time_idx`,
  `duration_days`, `n_pulses`, `pulse_interval`, `release_dates`), with
  `time.max_age_days` recorded only as set or not set, without `mode.sample_vars`,
  without `numerics.sample_interp` **unless** a module samples a scalar of the
  run's own output (`resolved.primary_scalars` present), and without
  `data.ncinput_scalars` **unless** `numerics.beaching.enabled` is true with
  `numerics.beaching.dry_mask_var` set, a module samples a primary scalar, the
  sea surface that moves the layers is read from these files, or
  `numerics.diffusion.enabled` is true with `numerics.diffusion.var_kh` set or with
  `numerics.diffusion.az_enabled` true and `numerics.diffusion.var_az` set (because those files then move the particles);
  `resolved` without `kelp_version` (and without `sample_interp` unless
  `primary_scalars` is present); `data_stat` without `data.ncinput_scalars`
  under the same rule; and `modules` as it is when
  the run has a non-empty `modules:` section (omitted without modules so runs
  without modules keep their key).
- `kelp_version`: the KELP version that wrote the pass-1 store.
- `jobs`: JSON list of per-job entries `{job, n_particles, t_g0_hex}` plus
  `release_fingerprint` (on format-2 stores: SHA-256 of the job's geographic
  release `lon`, `lat`, `z` and `release_time` as little-endian float64 arrays
  in global particle order; when the run's physics modules read seed-file
  columns at release — such as buoyancy's `w_sink: {source: seed_column,
  column: 7}`, or the fifth seed column when a module property declares
  `initial_from="seed_weight"` such as `bgc_traits`'s `bgc_n` — the values of
  those columns follow, each with its column number, so a second pass with
  other values in them is refused; a run that reads none keeps the fingerprint
  of the release alone). A legs merge keeps
  the job's fingerprint, a jobs merge keeps each job's own in its entry, and a
  shards merge carries none (a shard's fingerprint covers its own particles
  only), so a second pass over the whole job is checked against the
  fingerprint only where one is recorded.
- `realization`: the realization of the first pass the groups come from (the
  store's root attribute `realization`; written for every store, format 1 and
  2, whether the run draws random numbers or not). A second pass that draws
  random numbers keyed by the realization (diffusion, stochastic beaching or a
  module's random draws) checks it: each realization draws other numbers, so
  its particles have other fates; every realization of a second pass reads the
  one groups file, and one whose id differs is refused. A two-pass split of
  such a run therefore runs one realization in both passes (`time.num_runs:
  1`), or an ensemble as separate runs with their own seeds
  (`numerics.diffusion.seed`, a module's `seed`), each second pass with the
  groups file of its own first pass. A deterministic second pass does not
  check it, and the groups of one realization serve every realization of the
  second pass as before.

At start, pass 2 checks every attribute before opening any output: a differing
`trajectory_key`, a missing `job` entry, a differing `n_particles`, a differing
`t_g0_hex`, a differing `release_fingerprint` or, in a run that draws random
numbers, a differing `realization` is refused; a differing `kelp_version` emits
one `RuntimeWarning` naming both versions and continues. A hand-built groups
file without `trajectory_key` is accepted with one `RuntimeWarning`, and so is
a file without `realization` for a run that draws random numbers (the
realization is then not checked).

**State and provenance.** The per-particle group index (`4·P` bytes, int32) is
read on every leg and shared read-only across realizations — never written to
a checkpoint. The groups file's SHA-256 enters `input_provenance`, so resuming
or merging with a modified groups file is refused. `compare_statistics` ([§9](reading.md))
ignores `statistics.groups` when comparing stores from different runs.

The simplest fate per particle for a first pass is the end record ([§6.12](per_particle.md)): its
`end_status` column is a ready group value.

### 6.13 Hash classes and the class spread (`statistics.classes`, `by: class`)

A statistic from a finite number of particles carries a sampling error: another set
of release points and times of the same density would give a slightly different map,
fraction or transport. Hash classes estimate this error from the run itself.
`statistics.classes: {count: K, seed: s}`, with `2 ≤ K ≤ 64` and an integer seed
`s ≥ 0`, puts every particle into one of `K` classes, `class = h mod K`, where `h` is
the 64-bit particle hash of its global index, the job key `statistics.job` and the
seed, with a purpose of its own (the trajectory sample of [§10](store.md) and the stream sample of
`field_events` have other purposes, so one seed gives independent selections). The
class depends on nothing else: a particle has the same class in a shard as in the
unsharded run and on every leg, and the same index in two jobs falls into independent
classes. The classes are recomputed at every start (1 byte per particle) and never
checkpointed; `classes` is part of the statistics configuration, so a resume and every
merge compare it.

With `class` in its `by` (valid on every dense item type but `pair_separation` once
`statistics.classes` is set, refused without it), an item gains the dim `class` with the coordinate `0 … K −
1` (every class, also when a small run leaves one empty), and every array that
carries the `by` dims becomes `K` times larger. On a `snapshots` item the class also
splits `outside` and `ended` ([§6.1](snapshots.md)), so a fraction at an age has its own denominator
in every class. Merges add the class arrays by coordinate value, and
`compare_statistics` compares `classes`.

**The class spread.** Each class is a random subsample of about `1/K` of the
particles, drawn across all release points and times, so the `K` class values `x_k`
of a bin are independent estimates of the same quantity at `1/K` of the sample size.
`class_spread(result, item, array, ratio_to=None)` ([§9](reading.md)) returns, over every dim but
`class`:

- for a sum: `total = Σ x_k` and `standard_error = √(K·s²)`, with `s²` the sample
  variance of the class values (divided by `K − 1`);
- for a ratio `R = Σ A_k / Σ B_k` (a fraction, a mean, a fraction at an age with its
  per-class row sum): `ratio` and the delete-one-class jackknife
  `standard_error = √(((K − 1)/K)·Σ (R_(k) − mean R_(·))²)` with `R_(k) = (Σ A − A_k) /
  (Σ B − B_k)`. The ratio is NaN where `Σ B = 0`, its standard error also where a
  leave-one-out denominator is 0.

A named fixed-point sum of a `sums` or `age_moments` item is decoded with its quanta
first, so `class_spread(res, "flow", "sum_u", ratio_to="n")` gives the mean of `u`
with its error; arrays passed as xarray objects are used as given:

```python
ds = res.items["where_after"]                                   # snapshots by [cell, cohort, class]
reached = ds["count"].sum("cell") + ds["outside"] + ds["ended"].sum("end_state")
frac = class_spread(res, "where_after", ds["count"], ratio_to=reached)   # ratio, standard_error
```

**What the spread measures.** The sampling of release points and times by the
particles (and, in a run with diffusion, the sampling of the random walk): the error
of this run's result that more particles would reduce. It does not measure the
variability of the flow, nor errors of the forcing, the model, the time step or the
interpolation, which all classes share. With few classes the estimated standard error
is itself uncertain (for normally distributed class values by a relative amount of
about `1/√(2(K − 1))`), which is the price to set against arrays `K` times larger.
