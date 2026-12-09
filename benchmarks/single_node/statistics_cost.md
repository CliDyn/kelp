# statistics_cost — what the in-run statistics add to a step

`statistics_cost.py` runs the configuration of the single-node benchmark
(`run_bench.py`) without a `statistics:` section and with one, and reports
what the statistics add to the step time. The configuration, the store and the
seeds are those of the benchmark: the synthetic 3-D HEALPix store (a zonal flow
of 0.3 m/s in the rotated frame, a small w, ±5 % in time), particles at every
wet pixel at 100 m and 500 m, fused RK2 with temporal interpolation and
barycentric u/v and W, the rotated frame, z-levels, and the trajectory output of
the benchmark (one record at the end of the run). Zoom 8 gives about 1.55 M
particles (1,548,988 in the benchmark rows); every run prints its own count.

```bash
python benchmarks/single_node/statistics_cost.py                  # zoom 8, 12 steps, all runs
python benchmarks/single_node/statistics_cost.py --zoom 5 --steps 6   # a quick check
```

- `--threads N` — Numba's thread count (default: `NUMBA_NUM_THREADS` or the CPU
  count).
- `--workdir DIR` — store, seeds, outputs, configurations and logs; the
  benchmark's directory reuses its store and seeds. The benchmark's store holds
  three daily records, enough for 8 steps of 6 h; for more steps the same code
  builds a store with more records under its own name (`bench_z8_t4.zarr` for
  12 steps).
- `--runs a,b,...` — a subset of the runs (default: all, see below).
- Each run's full output goes to `<workdir>/statcost_z<zoom>_<run>.log`, the
  table to stdout and to `<workdir>/statistics_cost_z<zoom>_<threads>t.md`
  (a subset of runs: their letters appended).

## The runs

- **(a)** no `statistics:` section: the benchmark configuration itself (the
  configuration file differs from the benchmark's only in the output path);
- **(b)** the five item instances (c)–(g) below together;
- **(c)–(g)** each of the five alone, with only the definitions it references;
- **(h)** the `snapshots` item below alone;
- **(i)** the five items of (b) with `weighted: true` on each, with
  `statistics.weights` and a seed file with a weight column (below);
- **(j)** the five items of (b) and the `snapshots` item of (h) together,
  unweighted;
- **(k)** one `sums` item of `u`, `v`, `thetao`, `so`, `u_eddy` and `v_eddy`
  with the three eddy products (`u_eddy^2`, `v_eddy^2`, `u_eddy * v_eddy`)
  against a mean-velocity reference on `hp128` and the six depth bins, by
  `cell`, `depth` and daily `window`;
- **(k6)** the same `sums` item as (k) with `every_steps: 6`;
- **(l)** one `field_events` item on a synthetic 0.25° global lon-lat field
  (`ll025`), 17 evenly spaced levels and 6 holds (39 distinct level-set
  values), by `hold`, `level`, `direction` and daily `window`, logging
  confirmed and unresolved hold rows with `log_properties: [thetao, so]`;
- **(ls)** the `field_events` item of (l) with `stream: {sample: 0.02, seed: 1}`;
- **(m)** the five items of (b) with `log_properties: [thetao, so]` on the
  crossings item (`section`);
- **(n)** one `regions` item on the seven ocean boxes (`BOXES`), by daily
  `window`, with `per_particle: true` and `log: true`;
- **(o)** one `age_moments` item at the eight ages of `snapshots`
  (`SNAPSHOT_AGES`), by `cohort`, with all blocks (`displacement`, `across`
  on the 0.25° field `contour`, `velocity` against the mean-velocity
  reference `mean_uv`, and `davis`);
- **(rg)** the `counts` map of (c) with `by: [cell, depth, window, group]`
  and eight groups from a NetCDF groups file (`particle index % 8`);
- **(u)** the items of (k6), (l), (m), (n) and (o) together in one section;
- **(p)** one `along_path` item with `path_length: true`,
  `extrema: [z, thetao]`, `exposure` on the seven ocean boxes with
  `decay_per_day: [0, 0.1]` and `surface_contact: {depth: 50}`, with
  `statistics.end_record: true`;
- **(q)** the `snapshots` item of (h) with `per_particle: true`;
- **(r)** the `counts` map of (c) with `by: [cell, depth, window, class]` and
  `statistics.classes: {count: 8, seed: 1}`;
- **(v)** one `budget` item by `[window, cohort]` with daily windows;
- **(a) again**, last: the difference between the two (a) runs is the noise of
  the measurement on that machine.

Runs (a)–(g) are the runs of the first measured rows, with the same
configuration files, so their rows stay comparable; (h)–(j) were added for the
`snapshots` item and the particle weights, (k), (k6), (l), (ls) and (m)
for fixed-point `sums`, `field_events` and row properties (`log_properties`),
(n), (o), (rg) and (u) for `regions`, `age_moments`, per-particle `groups`
and the combined workload, and (p), (q), (r) and (v) for the per-particle
tables (`along_path` with the end record, positions at ages), hash classes
and `budget`.

| run | item | type | `by` | definitions |
|---|---|---|---|---|
| (c) | `map` | `counts` | `cell, depth, window` | HEALPix grid nside 128 (196,608 cells); depth edges 0, 50, 200, 400, 800, 1500, 4000 m; windows `every: 1D` |
| (d) | `strip` | `counts` | `label, cohort, age` | labels rasterised by cell centre on the nside-128 grid from seven ocean boxes (the first listed box wins); cohorts by `release_time` and `release_depth`; age bins of 1 day up to 365 days |
| (e) | `failures` | `failures` | `cell, window` | the nside-128 grid; daily windows |
| (f) | `section` | `crossings` | `line, direction, window` | one polyline of 20,000 km (a zigzag from 80° S to 80° N around 140° E, 4,004 pieces of at most 5 km), `per_particle: true`, `log: true`; daily windows |
| (g) | `horizon` | `horizon_crossings` | `label, direction, window` | horizon at 100 m, `area: {labels: ...}` (the ocean boxes); daily windows |
| (h) | `snapshots` | `snapshots` | `cohort, label` | the labels and cohorts of (d); `ages_days` 0.5, 1, 1.5, 2, 2.5, 3, 10, 30 |
| (k) | `sums` | `sums` | `cell, depth, window` | `quantities: [u, v, thetao, so, u_eddy, v_eddy]`, eddy products `[u_eddy, u_eddy]`, `[v_eddy, v_eddy]`, `[u_eddy, v_eddy]`, reference `mean_uv` on `hp128` × 6 depth bins; daily windows |
| (k6) | `sums` | `sums` | `cell, depth, window` | as (k), with `every_steps: 6` |
| (l) | `fronts` | `field_events` | `hold, level, direction, window` | static 0.25° global lon-lat field (`ll025`), 17 levels (−0.8 to 0.8, step 0.1), 6 holds (offsets 0.05, 0.10, 0.15 at 0 d with `log: false` and 1 d with `log: true`; 39 distinct values), `log: true`, `log_properties: [thetao, so]`, `pending_capacity: 4.0`; daily windows |
| (ls) | `fronts` | `field_events` | `hold, level, direction, window` | as (l), with `stream: {sample: 0.02, seed: 1}` |
| (m) | `all five` (`section` with properties) | `counts`, `failures`, `crossings`, `horizon_crossings` | as (b) | the five items of (b) with `variables: [thetao, so]` and `log_properties: [thetao, so]` on `section` |
| (n) | `regions` | `regions` | `window` | seven ocean boxes (`ocean`) on `hp128`, `per_particle: true`, `log: true`; daily windows |
| (o) | `age_moments` | `age_moments` | `cohort` | cohorts of (d); `ages_days` of (h); `displacement: true`, `across: contour` (`quantum: 1e-4`, `max: 2.5`), `velocity: true`, `reference: mean_uv`, `davis: true` |
| (rg) | `map` | `counts` | `cell, depth, window, group` | as (c), with `statistics.groups` from `statcost_groups_z<zoom>.nc` (8 groups, `particle index % 8`) |
| (p) | `along_path` | `along_path` | (none: a table, one row per particle) | `path_length: true`; `extrema: [z, thetao]` (with `variables: [thetao, so]`); `exposure: {labels: ocean, decay_per_day: [0, 0.1]}` (the labels of (d)); `surface_contact: {depth: 50}`; `statistics.end_record: true` |
| (q) | `snapshots` | `snapshots` | `cohort, label` | as (h), with `per_particle: true` (the positions table at the eight ages and the release columns of the `_set` table) |
| (r) | `map` | `counts` | `cell, depth, window, class` | as (c), with `statistics.classes: {count: 8, seed: 1}` |
| (v) | `budget` | `budget` | `window, cohort` | daily windows; the cohorts of (d) |
| (u) | `k6 + l + m + n + o` | `counts`, `failures`, `crossings`, `horizon_crossings`, `sums`, `field_events`, `regions`, `age_moments` | as (k6), (l), (m), (n), (o) | all items of (k6), (l), (m), (n) and (o) in one section |

The exact section is in the script (`ITEMS`, `DEFINITIONS`, `SNAPSHOT_AGES`,
`WEIGHT_QUANTUM`, `SCALAR_QUANTITIES`, `FIELD_LEVELS`, `FIELD_HOLDS`,
`FIELD_QUANTITY`, `GROUPS_COUNT`, `CLASSES`, `EXPOSURE_DECAYS`,
`CONTACT_DEPTH`, `ALONG_PATH_EXTREMA`) and in
each run's configuration file in the work directory.

**The ages of (h).** With the step of 6 h the eight ages end at the steps
2, 4, 6, 8, 10, 12, 40 and 120. The script checks them with the engine's rule
(whole, distinct steps of `dt`) before any run and refuses its own
configuration otherwise, and it refuses a run with the `snapshots` item when
`--steps` reaches no age. Every particle is released at the start, so every
particle reaches an age at the same step end: at such a step the item bins
every particle, at the other steps it only tests each particle's age. Of the
five steady steps, three end at an age both at the default 12 steps (steps 8,
10, 12) and at 6 steps (steps 2, 4, 6); six of the eight ages fall within 12
steps, the last two only in longer runs. The steady `stat=` of a run with the
item therefore mixes the two kinds of step, and a line under the table gives
`stat=` over the steady steps at an age and over the other steady steps
apart. With releases spread over time, as in most experiments, a step bins
only the particles that reach an age at that step: its cost lies between the
two.

**The weights of (i).** The seed file of the weighted run is a copy of the
benchmark's seed file, written into the work directory as
`statcost_seeds_z<zoom>_weighted.dat` on every call with a weighted run (the
benchmark's own seed file is never changed): each row keeps its three fields
as they are and gains a release offset of 0 (the release stays at the start,
so the run tracks the same particles in the same way) and the weight
`10 ** (1 + sin(2π i / 1000))` of row `i`, from 1 to 100. With
`statistics.weights: {quantum: 1.0e-4, units: kg}` the integer weights run
from 10⁴ to 10⁶, with a relative rounding error of at most 5·10⁻⁵. The largest
headroom bound of the run is the weight twin of the section,
particles × steps × line pieces × the largest integer weight: at zoom 8 and 12
steps 1.55·10⁶ × 12 × 4,004 × 10⁶ ≈ 7.4·10¹⁶, far below 2⁶³ ≈ 9.2·10¹⁸ (the
same quantum holds up to about 1,480 steps at zoom 8).

**The scalars, field and reference of (k)–(m).** For runs that sample scalars,
`statistics_cost.py` adds synthetic 3-D `thetao` (degC) and `so` (psu) arrays
to the synthetic Zarr store with the same `(time, level, value)` shape, wet
mask and `K − 1` mid-layer layout as `uo` and `vo` (runs (a)–(j) never read
them and keep identical configuration files). Run (k) and (k6) generate a
synthetic mean-velocity reference (`statcost_ref_hp128.nc`, 6 depth layers on
`hp128`, `u_mean` and `v_mean` in float32) and use `quantum: 1e-3` with
`max: 45` (`thetao`) and `max: 50` (`so`). Runs (l) and (ls) generate a
synthetic 0.25° global lon-lat field (`statcost_field_ll025.nc`, 720 × 1440
float32, `0.55 sin(24 lat) + 0.45 sin(36 lon)`), evaluated by bilinear
interpolation against 17 levels (−0.8 to 0.8, step 0.1) and 6 holds (offsets
0.05, 0.10, 0.15 at `days: 0` with `log: false` and `days: 1` with `log: true`,
giving 39 distinct level-set values) with `pending_capacity: 4.0`.

**`regions`, `age_moments`, `groups` and the combined run (n), (o), (rg) and (u).** Run (n)
tracks entries, exits, first entries, per-particle summaries and event rows
across the seven ocean boxes of `BOXES` on `hp128` by daily window. Run (o)
evaluates all blocks of `age_moments` (`displacement`, `across` on `contour`
with `quantum: 1e-4` and `max: 2.5`, `velocity` against `mean_uv`, and `davis`)
at the eight ages of `SNAPSHOT_AGES`, split by cohort (the two release depths);
its steady steps mix active age steps and non-age steps like (h), and a line
under the table reports both apart. Run (rg) adds `by: group` to the `counts`
map of (c) using `statcost_groups_z<zoom>.nc` (8 groups, `particle index % 8`).
Run (u) combines all items of (k6), (l), (m), (n) and (o) in one section; the
target for (u) is at most 25 % added to the step at 16 threads, or the measured
cost and lever are stated. Measured rows for (k), (k6), (l), (ls), (m), (n),
(o), (rg) and (u) are added after the compute-node cost job.

**The per-particle tables, classes and `budget` (p), (q), (r) and (v).** Run (p)
updates one row per particle at every step: the path length, the minimum and
maximum of `z` and of the sampled `thetao` (so it adds the synthetic scalars
to the store, as (k)), the exposure time in each of the seven ocean boxes
with two decay rates, the contact with the top 50 m (the particles start at
100 m and 500 m, so contact is tested at every step but rarely met), and the
end record of the `_set` table. Run (q) is (h) with the positions table: at
each age every particle's position is written into its row besides the
binning, so its steady steps mix active age steps and non-age steps like (h),
and a line under the table reports both apart. Run (r) is the map of (c) with
the `class` dim (eight classes from the particle hash, recomputed at the
start and never checkpointed): the map is eight times larger. Run (v) counts
every particle by status, daily window and cohort at every step. The
warm-up of these runs is one process with the requested items among them in
one section. Their measured rows are added after the compute-node cost job.

What the synthetic flow does with them: the zonal flow crosses the zigzag
about 20 times per step at zoom 6 (97 k particles; zoom 8 has sixteen times as
many), so crossing rows and per-particle entries are written every step. The vertical velocity
depends on depth only, so every particle at one depth moves in lockstep: all
the 100-m particles cross the 100-m horizon in the first step (outside the
steady window) and none later. The steady rows of (g) therefore measure the
per-step test of the horizon item, not its cost per event. Few particles
change status (some leave the wet band in the first step), so (e) measures the
item's per-step test as well.

## Method

- Every run is a fresh process with the same environment: `NUMBA_NUM_THREADS`
  from `--threads`, and `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and
  `MKL_NUM_THREADS` set to 1 for the numpy side, so only Numba's thread count
  varies and no run inherits the heap, the caches or the thread pool of another.
- Warm-up processes compile the requested runs' kernels into Numba's on-disk
  cache before the timed runs and are discarded (run (j) for (a)–(j), run (i)
  when weighted runs are requested, a combined warm-up of the requested items
  among (k)–(o) and (u), a warm-up of (rg) when grouped runs are
  requested, and one warm-up with the requested items among (p), (q), (r)
  and (v)). Set `NUMBA_CACHE_DIR` to a private
  directory when another process compiles the same kernels.
- Each process prints its `numba.get_num_threads()`, its CPU affinity
  (`len(os.sched_getaffinity(0))`), the numpy thread settings and the particle
  count of its run; the table repeats them.
- The machine line: the platform, the CPU model, the Python version and the
  commit of the source tree.

## Metric

Every number comes from the verbose step line of the run,
`... <total>ms  (io=... step=... stat=... rec=...)`, whose phases tile the
step: `io` (record reads and payload preparation), `step` (the integrator),
`stat` (the statistics hook, present only with a `statistics:` section) and
`rec` (record and writer append).

- **Total steady step time** `T`: the mean over the last five steps of the
  whole per-step time the line prints. This is the comparable number: it holds
  every phase, so it includes the record read and the trajectory write that
  fall into the last five steps, the same in every run.
- **Slowdown** `(T - T_a) / T_a` against run (a).
- **`stat=`** and **`step=`**: the means of those phases over the same five
  steps. `step=` of run (a) is the steady step of `run_bench.py` itself.
- **Statistics cost per particle-step**, twice: from the total,
  `(T - T_a) / particles`, and from the hook alone, `stat= / particles`. The
  hook's NumPy binning and accumulation run on one thread (the HEALPix pixel
  lookup, the crossing search and the conversion of rotated-frame positions are
  parallel loops), so their cost per particle-step shrinks little with Numba's
  thread count while the step shrinks with it: the slowdown at a given zoom grows with the
  thread count.
- **Peak RSS** of the run's process and the **run wall** time (the whole run,
  set-up and the final statistics store included).
- For a run with the `snapshots` (also (q)) or `age_moments` item, a line under the table:
  `stat=` over the steady steps that end at an age and over the other steady
  steps, in ms and per particle (see "The ages of (h)"); similarly for a run
  with `every_steps: 6` (`k6`, `u`), sampled vs skipped steady steps.

The per-step numbers leave out what happens outside the steps: building the
statistics inputs at the start and writing the final generation of the store
after the last step (the run wall time includes both). This configuration
writes no checkpoints; with checkpoints, each statistics checkpoint falls into
the `rec` phase of its step.

The design target: the five items together add at most 15 % to the total steady
step time of run (a). Where the measured cost is larger, it is stated as
measured.

## Results

Machine: HPC compute node, 2× AMD EPYC 7763 (128 cores, 256 GB), one exclusive
node; Python 3.13; zoom 8, 1,548,988 particles, 12 steps of 6 h; every run a
fresh process after a warm-up process; inside each run numba used the stated
threads and `OMP_NUM_THREADS = OPENBLAS_NUM_THREADS = MKL_NUM_THREADS = 1`;
measured 2026-12-03 at commit `3a485de`. The source tree, the store, the seeds,
the outputs and the Numba cache were all on the node's local storage, so the
shared file system enters no step time. Rows "(a) again" show the noise of the
total steady step between the two runs without statistics: −2.0 to +0.2 %.

At 128 threads the totals of single runs scatter more than that: the integrator
phase `step=` of one process came out either near 165–180 ms or near 213–236 ms,
with or without statistics, in both frames (the measurement of 2026-12-01 showed
the same split). For a cheap item at 128 threads the slowdown column is
therefore dominated by that split and can come out negative; the `stat=` column
is the measurement, and the share of the step the statistics take is `stat=`
over the total of run (a). At 16 threads `step=` stayed within 946–995 ms and the
totals follow `stat=`.

The same runs measured earlier with the work directory on a shared file system,
(a)–(g) on 2026-12-01 (commits `cf5a885` and `7f93fb7`) and (h)–(j) in the
rotated frame at 128 threads on 2026-12-02 (commit `7ad7d1d`), gave `stat=` for
the sets of items within 5 % of these rows (all five: 76.2, 97.5, 64.1 and
78.0 ns per particle-step against 78.0, 99.4, 63.7 and 76.6 below) and for the
single items within 1–19 %, the largest differences in the cheapest items. Their
tables are in the history of this file.

### Rotated frame (`mesh.rotation: fesom2`, the benchmark as it is), 128 threads

| run | statistics | total steady step [ms] | slowdown vs (a) | step= [ms] | stat= [ms] | (T - T_a) / particle-step [ns] | stat= / particle-step [ns] | peak RSS [GB] | run wall [s] |
|---|---|---|---|---|---|---|---|---|---|
| (a) | none (the benchmark) | 812.8 | +0.0 % | 227.2 | – | 0.0 | – | 2.34 | 22 |
| (b) | all five | 885.7 | +9.0 % | 170.7 | 120.8 | 47.0 | 78.0 | 2.55 | 24 |
| (c) | map | 821.1 | +1.0 % | 213.5 | 46.5 | 5.4 | 30.0 | 2.47 | 23 |
| (d) | strip | 852.6 | +4.9 % | 201.7 | 67.4 | 25.7 | 43.5 | 2.40 | 22 |
| (e) | failures | 784.5 | -3.5 % | 195.9 | 11.9 | -18.3 | 7.7 | 2.40 | 21 |
| (f) | section | 830.6 | +2.2 % | 225.4 | 29.1 | 11.5 | 18.8 | 2.49 | 23 |
| (g) | horizon | 763.6 | -6.1 % | 166.2 | 16.0 | -31.8 | 10.3 | 2.40 | 21 |
| (h) | snapshots | 792.0 | -2.6 % | 165.8 | 69.1 | -13.5 | 44.6 | 2.38 | 22 |
| (i) | all five, weighted | 903.6 | +11.2 % | 179.3 | 136.8 | 58.6 | 88.3 | 2.64 | 27 |
| (j) | all five + snapshots | 995.3 | +22.4 % | 235.8 | 177.0 | 117.8 | 114.3 | 2.54 | 24 |
| (a) again | none (the benchmark), repeated | 813.1 | +0.0 % | 226.6 | – | 0.2 | – | 2.34 | 22 |

- (h) snapshots, steady steps ending at an age, n = 8, 10, 12: stat= 101.4 ms (65.5 ns per particle); the other steady steps, n = 9, 11: stat= 20.6 ms (13.3 ns per particle)
- (j) all five + snapshots, steady steps ending at an age, n = 8, 10, 12: stat= 204.1 ms (131.8 ns per particle); the other steady steps, n = 9, 11: stat= 136.4 ms (88.1 ns per particle)

### Rotated frame, 16 threads

| run | statistics | total steady step [ms] | slowdown vs (a) | step= [ms] | stat= [ms] | (T - T_a) / particle-step [ns] | stat= / particle-step [ns] | peak RSS [GB] | run wall [s] |
|---|---|---|---|---|---|---|---|---|---|
| (a) | none (the benchmark) | 1533.3 | +0.0 % | 950.3 | – | 0.0 | – | 2.36 | 30 |
| (b) | all five | 1699.7 | +10.8 % | 956.8 | 153.9 | 107.4 | 99.4 | 2.56 | 33 |
| (c) | map | 1574.7 | +2.7 % | 960.2 | 61.8 | 26.7 | 39.9 | 2.49 | 31 |
| (d) | strip | 1606.7 | +4.8 % | 946.1 | 80.1 | 47.3 | 51.7 | 2.43 | 32 |
| (e) | failures | 1574.5 | +2.7 % | 974.0 | 28.3 | 26.5 | 18.3 | 2.39 | 31 |
| (f) | section | 1597.0 | +4.2 % | 949.9 | 58.9 | 41.1 | 38.0 | 2.50 | 32 |
| (g) | horizon | 1565.2 | +2.1 % | 958.8 | 30.5 | 20.6 | 19.7 | 2.43 | 31 |
| (h) | snapshots | 1649.2 | +7.6 % | 967.5 | 94.1 | 74.8 | 60.7 | 2.42 | 32 |
| (i) | all five, weighted | 1715.9 | +11.9 % | 956.1 | 171.2 | 117.8 | 110.5 | 2.65 | 37 |
| (j) | all five + snapshots | 1731.3 | +12.9 % | 949.4 | 204.6 | 127.8 | 132.1 | 2.56 | 34 |
| (a) again | none (the benchmark), repeated | 1535.9 | +0.2 % | 949.6 | – | 1.7 | – | 2.36 | 30 |

- (h) snapshots, steady steps ending at an age, n = 8, 10, 12: stat= 126.4 ms (81.6 ns per particle); the other steady steps, n = 9, 11: stat= 45.5 ms (29.4 ns per particle)
- (j) all five + snapshots, steady steps ending at an age, n = 8, 10, 12: stat= 232.5 ms (150.1 ns per particle); the other steady steps, n = 9, 11: stat= 162.7 ms (105.0 ns per particle)

### Geographic frame (no `mesh.rotation`), 128 threads

| run | statistics | total steady step [ms] | slowdown vs (a) | step= [ms] | stat= [ms] | (T - T_a) / particle-step [ns] | stat= / particle-step [ns] | peak RSS [GB] | run wall [s] |
|---|---|---|---|---|---|---|---|---|---|
| (a) | none (the benchmark) | 473.6 | +0.0 % | 177.8 | – | 0.0 | – | 2.12 | 17 |
| (b) | all five | 572.1 | +20.8 % | 182.4 | 98.6 | 63.6 | 63.7 | 2.32 | 19 |
| (c) | map | 566.9 | +19.7 % | 227.5 | 43.9 | 60.2 | 28.3 | 2.19 | 18 |
| (d) | strip | 575.1 | +21.4 % | 228.6 | 46.9 | 65.6 | 30.3 | 2.19 | 18 |
| (e) | failures | 474.3 | +0.2 % | 176.5 | 4.3 | 0.5 | 2.8 | 2.13 | 17 |
| (f) | section | 521.8 | +10.2 % | 213.5 | 17.9 | 31.1 | 11.6 | 2.23 | 18 |
| (g) | horizon | 516.2 | +9.0 % | 222.3 | 9.8 | 27.6 | 6.3 | 2.13 | 17 |
| (h) | snapshots | 562.1 | +18.7 % | 196.5 | 61.6 | 57.2 | 39.8 | 2.16 | 18 |
| (i) | all five, weighted | 589.0 | +24.4 % | 175.2 | 122.6 | 74.5 | 79.2 | 2.39 | 22 |
| (j) | all five + snapshots | 612.8 | +29.4 % | 166.8 | 155.4 | 89.9 | 100.3 | 2.29 | 19 |
| (a) again | none (the benchmark), repeated | 464.3 | -2.0 % | 171.2 | – | -6.0 | – | 2.11 | 16 |

- (h) snapshots, steady steps ending at an age, n = 8, 10, 12: stat= 91.9 ms (59.4 ns per particle); the other steady steps, n = 9, 11: stat= 16.1 ms (10.4 ns per particle)
- (j) all five + snapshots, steady steps ending at an age, n = 8, 10, 12: stat= 181.0 ms (116.9 ns per particle); the other steady steps, n = 9, 11: stat= 116.8 ms (75.4 ns per particle)

### Geographic frame, 16 threads

| run | statistics | total steady step [ms] | slowdown vs (a) | step= [ms] | stat= [ms] | (T - T_a) / particle-step [ns] | stat= / particle-step [ns] | peak RSS [GB] | run wall [s] |
|---|---|---|---|---|---|---|---|---|---|
| (a) | none (the benchmark) | 1270.2 | +0.0 % | 976.6 | – | 0.0 | – | 2.12 | 26 |
| (b) | all five | 1375.9 | +8.3 % | 966.5 | 118.6 | 68.3 | 76.6 | 2.33 | 29 |
| (c) | map | 1314.1 | +3.5 % | 972.6 | 49.5 | 28.4 | 31.9 | 2.20 | 27 |
| (d) | strip | 1316.1 | +3.6 % | 963.9 | 48.9 | 29.7 | 31.5 | 2.20 | 27 |
| (e) | failures | 1277.4 | +0.6 % | 973.2 | 9.4 | 4.7 | 6.1 | 2.14 | 27 |
| (f) | section | 1294.4 | +1.9 % | 968.1 | 34.3 | 15.7 | 22.2 | 2.25 | 27 |
| (g) | horizon | 1257.4 | -1.0 % | 955.8 | 9.2 | -8.3 | 6.0 | 2.14 | 26 |
| (h) | snapshots | 1310.5 | +3.2 % | 967.3 | 64.1 | 26.0 | 41.4 | 2.17 | 27 |
| (i) | all five, weighted | 1402.8 | +10.4 % | 964.5 | 141.6 | 85.6 | 91.4 | 2.40 | 32 |
| (j) | all five + snapshots | 1464.0 | +15.3 % | 995.0 | 175.9 | 125.1 | 113.6 | 2.30 | 30 |
| (a) again | none (the benchmark), repeated | 1261.7 | -0.7 % | 965.8 | – | -5.5 | – | 2.12 | 26 |

- (h) snapshots, steady steps ending at an age, n = 8, 10, 12: stat= 98.1 ms (63.4 ns per particle); the other steady steps, n = 9, 11: stat= 13.1 ms (8.4 ns per particle)
- (j) all five + snapshots, steady steps ending at an age, n = 8, 10, 12: stat= 201.1 ms (129.8 ns per particle); the other steady steps, n = 9, 11: stat= 138.1 ms (89.2 ns per particle)

The lines under each table split the steady `stat=` of (h) and (j) into the
steady steps that end at an age (every particle binned) and the other steady
steps (the age test only).

### Reading the numbers

- Per particle-step the statistics phase of the five items together costs
  64–77 ns in the geographic frame and 78–99 ns in a rotated frame (128 and 16
  threads). Alone, `failures` costs 3–18 ns, `horizon_crossings` 6–20 ns, the
  section with its 4,004 pieces 12–38 ns, the `counts` map 28–40 ns, the counts
  by label, cohort and age 30–52 ns and the `snapshots` item 40–61 ns.
- At 16 threads the five items add 8.3 % (geographic frame) and 10.8 % (rotated
  frame) to the total steady step, inside the design target of 15 %. At 128
  threads their statistics phase is 20.8 % (geographic) and 14.9 % (rotated) of
  the total step of run (a): the step there is 2.7 and 1.9 times shorter than at
  16 threads, the statistics phase only about a fifth shorter. The measured
  slowdowns at 128 threads, +20.8 % and +9.0 %, also carry the split of `step=`
  described above.
- The rotated frame converts the positions before and after each step to
  geographic coordinates (`statistics.grids.geographic_positions`, two calls of
  1.55 M points per step, on all threads), once per step for all items together:
  about 5 ns per particle-step at 128 threads and 12 ns at 16 threads (`failures`
  alone: 7.7 against 2.8 ns, and 18.3 against 6.1 ns). Before the conversion
  became a parallel kernel (commit `7f93fb7`: `core.rotation.unrotate_lonlat` in
  NumPy, on one thread) the rotated statistics phase cost 300–380 ns per
  particle-step, +58 to +70 % at 128 threads.
- The binning and the accumulation run on one thread, so the statistics phase
  shrinks little with threads (by about a fifth from 16 to 128 threads, while
  `step=` shrinks 4.2-fold in the rotated and 5.5-fold in the geographic frame):
  its share of the step grows with the thread count.
- A `snapshots` item by cohort and label costs 59–82 ns per particle-step at a
  step where every particle reaches an age and 8–29 ns at the other steps (the
  age test of every particle). With releases spread over time a step bins only
  the particles that reach an age at it, so its cost lies between the two.
- Weights (`weighted: true` on all five items, the weight twins) add 11–24 % to
  the statistics phase of the five items: 88 against 78, 111 against 99, 79
  against 64 and 91 against 77 ns per particle-step.
- All five items and the `snapshots` item together cost 100–132 ns per
  particle-step and add 12.9 % (rotated) and 15.3 % (geographic) to the total
  steady step at 16 threads.
- Peak memory: +0.2 GB for all five items over run (a) (2.33 against 2.12 GB in
  the geographic frame at 16 threads), +0.07 to +0.09 GB more with weights, and
  +0.04 to +0.05 GB for the `snapshots` item alone.

### Run (f) with the exact crossing rule (2026-12-03, commit `1315da3`)

From commit `1315da3` on, the crossing rule of a `crossings` item is exact at
the vertices of a line and at the closure of a ring, and a step that starts
exactly on a line takes an exact path. Runs (a), (f) and (a) again were
measured with it and, beside it, with the source before it (commit `7690111`,
the same source as the tables above), in one job on one exclusive node of the
same kind (2× AMD EPYC 7763), with the settings above: zoom 8, 1,548,988
particles, 12 steps of 6 h, every run a fresh process after a warm-up process,
the source trees, the store, the seeds, the outputs and the Numba caches of
both commits on the node's local storage. Each configuration ran on `7690111`
first and on `1315da3` right after it.

| frame | threads | stat= before [ms] | stat= exact [ms] | stat= / particle-step before [ns] | stat= / particle-step exact [ns] | change |
|---|---|---|---|---|---|---|
| rotated | 128 | 25.6 | 27.2 | 16.5 | 17.6 | +6.3 % |
| rotated | 16 | 57.8 | 61.2 | 37.3 | 39.5 | +5.9 % |
| geographic | 128 | 16.3 | 17.8 | 10.5 | 11.5 | +9.2 % |
| geographic | 16 | 33.5 | 36.9 | 21.6 | 23.8 | +10.1 % |

Total steady step of the three runs:

| frame | threads | commit | (a) [ms] | (f) [ms] | (a) again [ms] |
|---|---|---|---|---|---|
| rotated | 128 | `7690111` | 748.7 | 758.3 | 758.7 |
| rotated | 128 | `1315da3` | 764.7 | 820.9 | 756.7 |
| rotated | 16 | `7690111` | 1537.1 | 1603.4 | 1539.1 |
| rotated | 16 | `1315da3` | 1536.3 | 1605.6 | 1531.5 |
| geographic | 128 | `7690111` | 466.6 | 485.4 | 519.4 |
| geographic | 128 | `1315da3` | 464.6 | 530.1 | 501.2 |
| geographic | 16 | `7690111` | 1274.2 | 1284.9 | 1263.2 |
| geographic | 16 | `1315da3` | 1284.8 | 1281.8 | 1260.7 |

The exact rule adds about 1.0 ns per particle-step at 128 threads and 2.2 ns at
16 threads to the statistics phase of the section, in both frames: +6 to +10 %.
The totals at 128 threads carry the split of `step=` described above (run (f)
on `1315da3` had `step=` 218.6 ms in the rotated and 226.6 ms in the geographic
frame, against 165.7 and 177.5 ms on `7690111`), so their difference is not the
cost of the rule; `stat=` is. At 16 threads the totals of (f) on the two
commits differ by +2.2 ms (rotated) and −3.1 ms (geographic), no more than the
two runs (a) of one commit differ from each other (2.0 to 24.1 ms). The rows of
`7690111` lie 2–12 % below the (f) rows of the tables above (29.1, 58.9, 17.9
and 34.3 ms in the same order), measured in another job on the same source:
`stat=` of a single item scatters that much from job to job, which is why the
two commits were measured in one job.
