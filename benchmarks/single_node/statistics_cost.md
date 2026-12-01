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
python benchmarks/single_node/statistics_cost.py                  # zoom 8, 12 steps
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
- **(b)** the five item instances below together;
- **(c)–(g)** each of the five alone, with only the definitions it references;
- **(a) again**, last: the difference between the two (a) runs is the noise of
  the measurement on that machine.

| run | item | type | `by` | definitions |
|---|---|---|---|---|
| (c) | `map` | `counts` | `cell, depth, window` | HEALPix grid nside 128 (196,608 cells); depth edges 0, 50, 200, 400, 800, 1500, 4000 m; windows `every: 1D` |
| (d) | `strip` | `counts` | `label, cohort, age` | labels rasterised by cell centre on the nside-128 grid from seven ocean boxes (the first listed box wins); cohorts by `release_time` and `release_depth`; age bins of 1 day up to 365 days |
| (e) | `failures` | `failures` | `cell, window` | the nside-128 grid; daily windows |
| (f) | `section` | `crossings` | `line, direction, window` | one polyline of 20,000 km (a zigzag from 80° S to 80° N around 140° E, 4,004 pieces of at most 5 km), `per_particle: true`, `log: true`; daily windows |
| (g) | `horizon` | `horizon_crossings` | `label, direction, window` | horizon at 100 m, `area: {labels: ...}` (the ocean boxes); daily windows |

The exact section is in the script (`ITEMS`, `DEFINITIONS`) and in each run's
configuration file in the work directory.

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
- A warm-up process with the full set runs first and is discarded, so every
  compiled kernel is in Numba's on-disk cache before the timed runs (including
  the kernels that compile only at the first crossing). Set `NUMBA_CACHE_DIR`
  to a private directory when another process compiles the same kernels.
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
  hook's numpy work runs on one thread, so the cost per particle-step does not
  shrink with Numba's thread count while the step does: the slowdown at a given
  zoom grows with the thread count.
- **Peak RSS** of the run's process and the **run wall** time (the whole run,
  set-up and the final statistics store included).

The per-step numbers leave out what happens outside the steps: building the
statistics inputs at the start and writing the final generation of the store
after the last step (the run wall time includes both). This configuration
writes no checkpoints; with checkpoints, each statistics checkpoint falls into
the `rec` phase of its step.

The design target: the five items together add at most 15 % to the total steady
step time of run (a). Where the measured cost is larger, it is stated as
measured.

## Results

Machine: *(to be filled)*

| run | statistics | total steady step [ms] | slowdown vs (a) | step= [ms] | stat= [ms] | (T - T_a) / particle-step [ns] | stat= / particle-step [ns] | peak RSS [GB] | run wall [s] |
|---|---|---|---|---|---|---|---|---|---|
| (a) | none | | | | | | | | |
| (b) | all five | | | | | | | | |
| (c) | map | | | | | | | | |
| (d) | strip | | | | | | | | |
| (e) | failures | | | | | | | | |
| (f) | section | | | | | | | | |
| (g) | horizon | | | | | | | | |
| (a) again | none | | | | | | | | |
