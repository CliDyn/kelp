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
- **(a) again**, last: the difference between the two (a) runs is the noise of
  the measurement on that machine.

Runs (a)–(g) are the runs of the first measured rows, with the same
configuration files, so their rows stay comparable; (h)–(j) were added for the
`snapshots` item and the particle weights.

| run | item | type | `by` | definitions |
|---|---|---|---|---|
| (c) | `map` | `counts` | `cell, depth, window` | HEALPix grid nside 128 (196,608 cells); depth edges 0, 50, 200, 400, 800, 1500, 4000 m; windows `every: 1D` |
| (d) | `strip` | `counts` | `label, cohort, age` | labels rasterised by cell centre on the nside-128 grid from seven ocean boxes (the first listed box wins); cohorts by `release_time` and `release_depth`; age bins of 1 day up to 365 days |
| (e) | `failures` | `failures` | `cell, window` | the nside-128 grid; daily windows |
| (f) | `section` | `crossings` | `line, direction, window` | one polyline of 20,000 km (a zigzag from 80° S to 80° N around 140° E, 4,004 pieces of at most 5 km), `per_particle: true`, `log: true`; daily windows |
| (g) | `horizon` | `horizon_crossings` | `label, direction, window` | horizon at 100 m, `area: {labels: ...}` (the ocean boxes); daily windows |
| (h) | `snapshots` | `snapshots` | `cohort, label` | the labels and cohorts of (d); `ages_days` 0.5, 1, 1.5, 2, 2.5, 3, 10, 30 |

The exact section is in the script (`ITEMS`, `DEFINITIONS`, `SNAPSHOT_AGES`,
`WEIGHT_QUANTUM`) and in each run's configuration file in the work directory.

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
- A warm-up process with the full set (the items of run (j)) runs first and is
  discarded, and a second one with the weighted set of run (i) when a weighted
  run is asked for, so every compiled kernel is in Numba's on-disk cache before
  the timed runs (including the kernels that compile only at the first crossing
  and the accumulation of the weights). Set `NUMBA_CACHE_DIR` to a private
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
- For a run with the `snapshots` item, a line under the table: `stat=` over
  the steady steps that end at an age and over the other steady steps, in ms
  and per particle (see "The ages of (h)").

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
measured 2026-12-01. The rotated-frame tables are from commit `cf5a885`, after
the conversion of rotated-frame positions became a parallel kernel; the
geographic-frame tables are from commit `7f93fb7`. The geographic path did not
change between the two: a re-run at `cf5a885` gave the same `stat=` within 3 %
(62.5 and 76.2 ns per particle-step for all five at 128 and 16 threads, against
64.1 and 78.0), with a noisier total (its repeated run without statistics came
out 14 % slower at 128 threads), so the earlier geographic tables stay. Rows
"(a) again" show the noise of the total steady step: about ±3 to ±4 %. For a single cheap item the slowdown column
is inside that noise (it can come out negative); its `stat=` column is the
measurement.

### Rotated frame (`mesh.rotation: fesom2`, the benchmark as it is), 128 threads

| run | statistics | total steady step [ms] | slowdown vs (a) | step= [ms] | stat= [ms] | (T - T_a) / particle-step [ns] | stat= / particle-step [ns] | peak RSS [GB] | run wall [s] |
|---|---|---|---|---|---|---|---|---|---|
| (a) | none (the benchmark) | 805.2 | +0.0 % | 167.6 | – | 0.0 | – | 2.35 | 22 |
| (b) | all five | 959.1 | +19.1 % | 172.8 | 118.0 | 99.4 | 76.2 | 2.54 | 27 |
| (c) | map | 892.1 | +10.8 % | 233.3 | 52.8 | 56.1 | 34.1 | 2.44 | 23 |
| (d) | strip | 853.5 | +6.0 % | 171.5 | 66.1 | 31.2 | 42.7 | 2.40 | 23 |
| (e) | failures | 778.0 | -3.4 % | 166.0 | 11.7 | -17.5 | 7.5 | 2.40 | 22 |
| (f) | section | 823.7 | +2.3 % | 174.0 | 27.3 | 12.0 | 17.7 | 2.48 | 24 |
| (g) | horizon | 831.5 | +3.3 % | 176.1 | 16.6 | 17.0 | 10.7 | 2.41 | 23 |
| (a) again | none (the benchmark), repeated | 840.5 | +4.4 % | 174.4 | – | 22.8 | – | 2.35 | 23 |

### Rotated frame, 16 threads

| run | statistics | total steady step [ms] | slowdown vs (a) | step= [ms] | stat= [ms] | (T - T_a) / particle-step [ns] | stat= / particle-step [ns] | peak RSS [GB] | run wall [s] |
|---|---|---|---|---|---|---|---|---|---|
| (a) | none (the benchmark) | 1563.1 | +0.0 % | 950.0 | – | 0.0 | – | 2.37 | 31 |
| (b) | all five | 1741.3 | +11.4 % | 945.9 | 151.1 | 115.1 | 97.5 | 2.56 | 37 |
| (c) | map | 1643.4 | +5.1 % | 975.7 | 61.5 | 51.8 | 39.7 | 2.45 | 33 |
| (d) | strip | 1691.4 | +8.2 % | 955.4 | 79.4 | 82.8 | 51.3 | 2.43 | 34 |
| (e) | failures | 1583.3 | +1.3 % | 952.9 | 28.6 | 13.0 | 18.5 | 2.39 | 32 |
| (f) | section | 1646.9 | +5.4 % | 949.4 | 57.9 | 54.1 | 37.4 | 2.50 | 33 |
| (g) | horizon | 1591.4 | +1.8 % | 953.0 | 29.8 | 18.3 | 19.3 | 2.43 | 32 |
| (a) again | none (the benchmark), repeated | 1570.7 | +0.5 % | 955.0 | – | 4.9 | – | 2.37 | 31 |

### Geographic frame (no `mesh.rotation`), 128 threads

| run | statistics | total steady step [ms] | slowdown vs (a) | step= [ms] | stat= [ms] | (T - T_a) / particle-step [ns] | stat= / particle-step [ns] | peak RSS [GB] | run wall [s] |
|---|---|---|---|---|---|---|---|---|---|
| (a) | none (the benchmark) | 536.6 | +0.0 % | 211.5 | – | 0.0 | – | 2.12 | 18 |
| (b) | all five | 584.1 | +8.9 % | 174.5 | 99.2 | 30.7 | 64.1 | 2.31 | 22 |
| (c) | map | 573.0 | +6.8 % | 178.5 | 44.5 | 23.5 | 28.7 | 2.21 | 20 |
| (d) | strip | 526.4 | -1.9 % | 169.7 | 42.3 | -6.5 | 27.3 | 2.19 | 19 |
| (e) | failures | 523.5 | -2.4 % | 175.9 | 4.6 | -8.5 | 3.0 | 2.13 | 19 |
| (f) | section | 506.4 | -5.6 % | 176.5 | 16.8 | -19.5 | 10.8 | 2.24 | 19 |
| (g) | horizon | 519.2 | -3.2 % | 173.8 | 9.7 | -11.2 | 6.2 | 2.13 | 18 |
| (a) again | none (the benchmark), repeated | 538.1 | +0.3 % | 176.4 | – | 1.0 | – | 2.10 | 18 |

### Geographic frame, 16 threads

| run | statistics | total steady step [ms] | slowdown vs (a) | step= [ms] | stat= [ms] | (T - T_a) / particle-step [ns] | stat= / particle-step [ns] | peak RSS [GB] | run wall [s] |
|---|---|---|---|---|---|---|---|---|---|
| (a) | none (the benchmark) | 1286.4 | +0.0 % | 971.0 | – | 0.0 | – | 2.12 | 27 |
| (b) | all five | 1419.8 | +10.4 % | 963.3 | 120.8 | 86.1 | 78.0 | 2.32 | 32 |
| (c) | map | 1334.9 | +3.8 % | 948.6 | 50.2 | 31.3 | 32.4 | 2.21 | 28 |
| (d) | strip | 1328.3 | +3.3 % | 969.9 | 49.3 | 27.0 | 31.9 | 2.20 | 29 |
| (e) | failures | 1326.9 | +3.1 % | 966.5 | 9.8 | 26.1 | 6.3 | 2.14 | 29 |
| (f) | section | 1330.2 | +3.4 % | 962.1 | 34.1 | 28.3 | 22.0 | 2.23 | 32 |
| (g) | horizon | 1330.2 | +3.4 % | 954.1 | 11.5 | 28.3 | 7.4 | 2.14 | 29 |
| (a) again | none (the benchmark), repeated | 1287.4 | +0.1 % | 969.3 | – | 0.6 | – | 2.13 | 28 |

### Snapshots and weights: rotated frame, 128 threads, `stat=` only

Measured 2026-12-02 at commit `7ad7d1d`, the same node type, zoom, particles and
steps as above. The shared file system was about ten times slower than on
2026-12-01 that day (each run took 240–400 s of wall time against 22–27 s), so
the total steady step was dominated by the trajectory output and is not usable:
run (a) and its repeat gave 6,140 and 3,696 ms. The `stat=` phase does not touch
the file system, and for the five old items it came out within 1–12 % of the
table above ((b) 117.6 against 118.0 ms). The job reached its time limit after
this configuration, so the 16-thread and geographic-frame rows of runs (h)–(j)
are not measured.

| run | statistics | stat= [ms] | stat= / particle-step [ns] | peak RSS [GB] |
|---|---|---|---|---|
| (b) | all five | 117.6 | 75.9 | 2.58 |
| (c) | map | 46.7 | 30.1 | 2.48 |
| (d) | strip | 65.3 | 42.1 | 2.40 |
| (e) | failures | 12.1 | 7.8 | 2.40 |
| (f) | section | 25.5 | 16.5 | 2.49 |
| (g) | horizon | 17.0 | 11.0 | 2.41 |
| (h) | snapshots | 67.9 | 43.8 | 2.39 |
| (i) | all five, weighted | 136.1 | 87.9 | 2.64 |
| (j) | all five + snapshots | 169.4 | 109.4 | 2.59 |

The steady `stat=` of (h) and (j), split into the steady steps that end at an age
(steps 8, 10, 12: every particle binned) and the other steady steps (9, 11: the age
test only):

| run | at an age [ms] (ns per particle-step) | other steps [ms] (ns per particle-step) |
|---|---|---|
| (h) snapshots | 99.5 (64.2) | 20.4 (13.2) |
| (j) all five + snapshots | 196.3 (126.7) | 129.1 (83.4) |

### Reading the numbers

- In the geographic frame the five items together add 8.9 % (128 threads) and
  10.4 % (16 threads) to the total steady step, inside the design target of
  15 %. Per particle-step the statistics phase costs 64–78 ns for all five;
  `failures` 3–6 ns, `horizon_crossings` 6–7 ns, the section with its 4,004
  pieces 11–22 ns, each `counts` map 27–32 ns.
- In a rotated frame the five items together add 19.1 % (128 threads) and
  11.4 % (16 threads) to the total steady step; per particle-step the statistics
  phase costs 76–98 ns for all five. The conversion of the positions before and
  after each step from the rotated frame to geographic coordinates
  (`statistics.grids.geographic_positions`, two calls of 1.55 M points per step,
  on all threads), done once per step for all items together, adds about 5 ns per
  particle-step at 128 threads and about 12 ns at 16 threads (`failures` alone:
  7.5 against 2.9 ns, and 18.5 against 6.2 ns). Before the conversion became a
  parallel kernel (commit `7f93fb7`: `core.rotation.unrotate_lonlat` in NumPy, on
  one thread) the rotated statistics phase cost 300–380 ns per particle-step,
  +58 to +70 % at 128 threads.
- The binning and the accumulation run on one thread, so the statistics phase
  shrinks little with threads (by about a fifth from 16 to 128 threads, while the
  step shrinks 5.7-fold): its share of the step grows with the thread count.
- Peak memory: +0.2 GB for all five items over run (a) (2.3 against 2.1 GB).
- A `snapshots` item by cohort and label (rotated frame, 128 threads) costs about
  64 ns per particle-step at a step where every particle reaches an age and about
  13 ns at the other steps (the age test of every particle). With releases spread
  over time a step bins only the particles that reach an age at it, so its cost
  lies between the two.
- Weights (`weighted: true` on all five items, the weight twins) add about 16 % to
  the statistics phase of the five items: 87.9 against 75.9 ns per particle-step,
  and +0.06 GB to the peak memory.
