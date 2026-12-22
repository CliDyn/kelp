# Performance, the shared snapshot cache and sharding

Read when choosing threads, processes per node, the node-shared snapshot cache (`shared_fields_dir`)
or a sharded multi-node layout.

## Contents
- Performance note: 3D RK stage interpolation is parallel
- Background reads and the memory of the shared cache
- Sharding: how a memory-bandwidth-bound run uses a whole node (and many)
- Resumable sharded runs

## Performance note: 3D RK stage interpolation is parallel
**3D RK2/RK4 use the *unfused multi-pass* path, but each stage's u/v
interpolation now runs through the parallel vectorised kernels** (it was a serial
per-particle Python loop until 2026-06, which capped 3D throughput on
million-particle runs). Measured on a 10 M-particle 3D probe (rk2, node-layout
barycentric, global mesh, 128 threads): steady step **70.7 s → 15.9 s (~4.5×)**,
CPU 284% → 662%, trajectories bit-identical. The kernel is
**memory-bandwidth-bound**, so it does NOT scale to all 128 cores — ~16–32 threads
saturate it (docs/performance.md §2). **The FUSED 3-D RK2 barycentric kernel
(node-layout, z-level, w_interp nearest/barycentric — the HEALPix 3-D
config) is different (2026-08-22)**: it scales to the full node (×6.2 from
16 → 128 threads measured at 6M particles) and its steady step is
nearly mesh-size-independent (0.63–0.91 s/step for 6.0 M particles from 9.4 k
to 35.5 M wet nodes, re-measured 2026-09-24; docs/performance.md §2). Size 3D compute from a **load-probe on the real
mesh**, not from core count. **Verify before quoting** — perf is a moving target.

**Shared snapshot cache — decide from this table before anything else:**

| forcing + layout | `numerics.shared_fields_dir` |
|---|---|
| kerchunk/HEALPix snapshot read > 1 s, ≥ 2 processes per node | YES — the generator writes `shared_fields_dir` = `<node-local root>/kelp_cache_<run_tag>` (the root passed to the generator as an argument: the partition's node-local in-memory filesystem, the same path on every node — never `$HOME`, never a shared filesystem; config values do not expand `$VARS`) AND `prefetch_size: 1` into every shard config; both asserted in the config check (campaign-templates.md). The cache forces `prefetch_size: 1`; `temporal_reconstruction: pchip` still works with it (the cache keeps the 4-snapshot stencil). The node-local placement is expected to be the fast one but was never measured — every measurement put the cache on the shared filesystem: nearly free within one node, slow across nodes |
| per-year NetCDF, a regional Zarr crop, or one process per node | NO — use `prefetch_size` instead (a Lustre cache made z11 5.5 s vs 1.22 s/step; yearly NetCDF went to 8.9–15 s/step) |

**Big-mesh multi-process recipe (2026-08-22, in order):** sort seeds
(`utils/sort_seeds.py`) → shard (`utils/split_seeds.py`) → run one process
per shard → merge (`utils/concat_trajectories.py`). **The shared snapshot
cache (`numerics.shared_fields_dir`) is for EXPENSIVE single snapshots read
by many co-resident processes** (HEALPix kerchunk stores: 1×128 1.19 s →
8×16+shared 0.86 s per step): point every shard at ONE directory on node
tmpfs — one process reads each snapshot, the rest attach the same bytes
read-only. It is poison in two other cases, both measured: across nodes via
the shared filesystem (a Lustre cache made z11 2×64 5.5 s vs 1.22 s per step), and on
per-year NetCDF forcing (it forces `prefetch_size: 1`; a single-day read
from a lazily concatenated multi-decade dataset costs 10–19 s, so a
full-mesh leg went to 8.9–15.2 s per step, while the 8-day prefetch
amortises it to 0.8 s) — there the prefetch is the lever and a regional
Zarr crop (0.06 s/step input) beats both; fields that fit in RAM need no
cache. Budget the layout: per-process floor ~19 GB at zoom 9 (catalog +
xarray + numba, replicated per process) and the transient read/rotate PEAK
(zoom 10: 58.9 GB vs 15 GB steady) set node feasibility — the floor and the
peak are two different numbers; take the peak from the probe's `sacct MaxRSS`
and write "peak: not yet measured" until you have it, never a guess. Copy this table into
`PLAN.md` and fill the value column ONLY from the named source:
```
| memory item        | value             | source                                   |
|--------------------|-------------------|------------------------------------------|
| per-process floor  | <TBD> GB          | probe log, steady state (`sacct AveRSS`) |
| transient peak     | NOT YET MEASURED  | probe `sacct -j <id> --format=MaxRSS`    |
| processes per node | <TBD>             | (node RAM − 10 % headroom) / peak         |
```
`velocity_float32: true` is a MEMORY knob, not a speed knob
(15–20 % slower per step). SLURM traps that cost us OOM rounds:
`--hint=nomultithread` makes SLURM allocate memory per PHYSICAL CPU
(≈117.5 GB = HALF a 256-GB node even with `--exclusive`) — always add
`--mem=0`; when benchmarking shards, quote the steady step (median rule
above) with ALL siblings running (staggered starts create a flattering
"solo window" for early finishers), and remember MaxRSS double-counts
mmap'd shared pages — judge node fit by unique bytes per node. Speed
numbers are comparable only inside one identical exclusive allocation
(the scan runs its matrix sequentially in one node). Throughput comes from
NODES (2026-09-24, zoom 9, 6.0 M particles, slowest process: 1/2/4/8/16 nodes
0.486/0.222/0.148/0.094/0.050 s, ×9.7 on 16 nodes); splitting a node into
processes shortens the fused step by 22 % (16×8 vs 1×128; 17 % at 8×16) and was worth 3.4× on
the memory-bound unfused 3-D path (2026-08: 1×128 3.87 s → 32×4 1.13 s slowest shard).

## Background reads and the memory of the shared cache

- **`numerics.prefetch_background`** (`false`/`0` off, `1` one record or prefetch window
  read ahead, `2` two): a helper thread reads the next snapshot (velocities, every
  sampled scalar including `statistics.variables`, and any `data.aux_streams` records)
  while the steps run; the outputs are
  bit-identical. By default turn it on when the verbose log shows `io=` spikes on the
  read steps (a day-boundary read of seconds between steps of milliseconds): measured on a
  synthetic 3-D HEALPix run (zoom 8, 200 k particles, 11 statistics items, 32 threads) the
  boundary read fell from 1,339 ms to 17 ms and the model day from 9.8 to 7.9 s, peak RSS
  10.6 → 10.7 GB (`docs/performance.md` §3). Each depth step holds one more resident
  snapshot (with `prefetch_size > 1`, one more window), counted in the statistics memory
  estimate (auxiliary-stream resident bytes are printed separately by `kelp info` and
  are outside `statistics.max_memory_gb`). When the primary input or any auxiliary stream
  is read through NetCDF / HDF5 (not a Zarr store), the periodic
  NetCDF trajectory appends and every checkpoint (a NetCDF file, also next to Zarr
  trajectory output) wait for a read in flight, and the start-up line says `NetCDF writes
  wait for input reads`; with Zarr inputs everywhere nothing waits; under
  Numba's `workqueue` threading layer it falls back to synchronous reads with a warning
  (`NUMBA_THREADING_LAYER=omp` or `tbb`). It stays on under `--max-wall`: the longest
  background read of the job enters the stop margin.
- **`shared_fields_dir` shares the statistics inputs too** (never auxiliary streams:
  each process reads its own `data.aux_streams`, and the cache tag is unchanged). With a valid
  `shared_fields_generation` one co-resident process also publishes the decoded static
  statistics inputs (labels, fields, references) and the start-up size probe of
  `statistics.variables`; the others map them read-only, so a large label or field file is
  decoded once per node. A failure of that part falls back to local decoding with a warning,
  independently of the snapshot cache.
- **The cache on a node-local tmpfs is job memory.** Files there count against the job's
  memory limit (and mapped pages may also show in each process's RSS), and the cache has no
  size cap: size `--mem` for the processes plus the cache directory (`du -sh` at the end of
  the probe). Shards of one run that stop at different steps map separate record windows
  and lose the sharing — in a resumable run keep them in step with `--stop-every N`
  (below).

**Runs that are unfused anyway: consider `numerics.elem_search: walk`.** It
replaces the per-step containing-element search with FESOM-style edge crossing
(seeded once at release, checkpointed, verdict-identical — any uncertain walk
falls back to the old search): measured ~3.6× faster containment and ~1.3× faster
rk2 steps at 200k particles on the unfused path. That covers element-layout
`barycentric`, `edge_leastsq`, steady barycentric and the unfused 3-D paths.
Keep `local` for node-layout `barycentric` with a next snapshot (HEALPix, NEMO,
FESOM2 `unod`/`vnod`, discrete or interpolated): those runs take the fused
barycentric kernels, and `walk` switches them off. It does nothing for fused
`leastsq` runs (a one-time RuntimeWarning says so).

## Sharding: how a memory-bandwidth-bound run uses a whole node (and many)

One process saturates a node's memory bus at ~16-32 threads — more cores
only queue. The scaling lever is SHARDING (particles are independent):

0. `python utils/sort_seeds.py seeds.dat --nside <mesh-scale>` — spatial
   sort for cache locality (+17% measured on the fused 3-D step); do it
   BEFORE sharding so every shard is spatially compact. Skip it for a seed
   lattice declared in `statistics.seed_grid` (for `ftle`): the sort breaks the
   lattice order and nothing refuses it; `split_seeds.py` keeps the order, and
   every shard then needs `shards_meta.npz` beside its seed file or the run
   refuses `seed_grid`. With particle pairs (`statistics.pairs`, the cluster id in the
   sixth seed column) sort with `--keep-pairs`: the members of a cluster stay together
   and consecutive.
1. `python utils/split_seeds.py seeds_sorted.dat --shards S --outdir
   shards/` — contiguous, order-preserving, deterministic. Only for a release of
   one pulse: a run of a pulsed configuration on these shard files is refused,
   shard 0 included (see below). With `statistics.pairs` split with `--keep-pairs`: no
   cut falls inside a cluster (a cut moves forward to the next cluster boundary; a
   scattered cluster is refused — sort with `--keep-pairs` first), and the manifest records
   it; a shard of a run with `statistics.pairs` whose `shards_meta.npz` is missing, does not
   list it, or was written without `--keep-pairs` is refused at start.
2. Run each shard as its OWN process with its OWN config (same everything,
   different `inicloud`/`output_path`). Within one exclusive node, pin one
   process per NUMA domain so each gets its own memory channels:
   prefer explicit `numactl --cpunodebind=$k --membind=$k <run>` per
   shard with `NUMBA_NUM_THREADS=$((cores/S))` (srun's
   `--cpu-bind=cores --distribution=block:block` does NOT by itself
   guarantee one task per NUMA domain — verify the achieved binding with
   `--cpu-bind=verbose` or hwloc before trusting scan numbers). Across
   nodes: an array job, one or more shards per node — linear by
   construction.
3. `python utils/concat_trajectories.py merged.zarr shards_out/*.zarr` —
   for `n_pulses=1` tracking the merged store is DATA-identical to the
   unsharded run (every variable's values bit for bit; container chunk
   layout may differ; pinned by tests/test_sharding.py), stochastic runs
   included. Zarr only. The merge refuses shards passed out of order, and shards written
   with different `numerics.output_float32` (float32 and float64 records), naming the
   variable: run every shard with the same value.
4. With a `statistics:` section each shard also writes its own store
   (`<shard output stem>_stats.zarr`, so step 3's `*.zarr` glob would take it: name
   the trajectory files there, e.g. `shards_out/shard_???.zarr`). A shard run as a
   chain merges its legs first (`--kind legs`); then `python utils/concat_statistics.py --kind shards
   merged_stats.zarr shards_out/*_stats.zarr --manifest shards/shards_meta.npz` —
   equal to the unsharded run's store bit for bit (except on rotated meshes, where
   the shard trajectories already differ at round-off). With `shards_meta.npz`
   beside the shard seed files every shard takes the whole release as its
   headroom scope; a shard built another way needs `statistics.headroom:
   {particles, steps}` of the merged run in every config. For stores with many event
   rows, raise `--chunk-rows` on `concat_statistics.py` when memory allows to cut
   re-read passes (default `4_000_000`; output is unchanged). With `statistics.groups`,
   each shard reads its own `(job, [particle_offset, particle_offset + n_particles))`
   slice from the one groups file while keeping the whole file's `group` coordinate, so
   shards merge directly with `--kind shards` even if a shard holds only a subset of
   groups. `field_events`
   `stream: {sample, seed}` hashes the global index (`particle_offset + i`), so sharded
   streams select the same particles as the unsharded run; so do hash classes
   (`statistics.classes`) and the trajectory sample (`trajectories: {sample, seed}`).
   Thinned trajectory shards (`trajectories: {every_nth: N}` or `{sample: p, seed:
   s}`, also a shard that selected no particle) merge with step 3 as they are.
   `face_transports` items and `crossings` with `first_of_set` need nothing special in
   shards, legs and jobs: their dense arrays add, the first-hit columns concatenate (legs
   take the last), and a jobs merge rebases `first_hit_g` where it is ≥ 0.
   A seed file from `utils/seed_by_transport.py` (kelp-run `references/seeds.md`) is made
   ONCE before the campaign, from the run's own configuration, and then sorted and split
   like any seed file (its release instants are rows and the run keeps `time.n_pulses: 1`,
   so the seed-file route is open); never regenerate it per shard.

Seeds: keep `diffusion.seed` and `beaching.seed` EQUAL across shards. Each
shard file starts with a `# kelp particle_offset N` header (written by the
splitter; an engine older than 2026-10-04 ignores it and draws per-shard
streams), and the engine keys every random draw by the global index
`N + i`. A shard built another way sets `data.particle_offset` instead; a
chain driver passes `particle_offset=` itself (the leg driver in
[campaign-templates.md](campaign-templates.md) does). Re-splitting a shard keeps
its offset (into a NEW `--outdir`: the splitter refuses to overwrite shard files); sorting
a shard file is refused (sort the full file, then split).
Do not shard a pulsed run (`n_pulses > 1`, or `time.release_dates` with more than one
date) through the SEED file: per-shard seed-set replication changes the particle
ordering, so the run refuses a pulsed configuration whenever a
`# kelp particle_offset` header or `data.particle_offset` is present, shard 0 with
offset 0 included (`split_seeds.py` reads only the seed file, so it cannot refuse;
the run does). Shard a pulsed run through its
RESTART instead, **by seed block** — those shards are not contiguous blocks of
the release, so no offset can key them like the unsharded run: give each such
shard its OWN `diffusion.seed`/`beaching.seed` (the run stays statistically
valid, not bitwise equal). Shard k holds seeds
`[k·n_seed/S, (k+1)·n_seed/S)` of EVERY pulse — the repo ships no restart
splitter; this is the whole of one (tested against the writer API; the last
shard absorbs the remainder), run once per shard k:
```python
import numpy as np
from kelp.writers import load_restart, write_restart_file
r = load_restart(SRC); st = r["state"]
sid = np.arange(st.n_particles) % n_seed                          # seed index of every particle, every pulse
keep = (sid >= k * n_seed // S) & (sid < (k + 1) * n_seed // S)   # shard k = one seed block of EVERY pulse
sub = st.subset(keep)                    # EVERY per-particle array, release_lon/lat/z included; never a hand-written field list
wet = None if r["wet_streak"] is None else r["wet_streak"][keep]
write_restart_file(DST, sub, r["step_i"], r["file_idx"], wet_streak=wet,
                   rotation_angles=r["rotation_angles"], release_step=sub.release_step,
                   uv_vertical=r["uv_vertical"],      # the run's mode.uv_vertical rule; without it a linear resume is refused
                   max_age_steps=r["max_age_steps"])  # the run's time.max_age_days in steps; without it a resume of a run with a maximum age is refused
```
A hand-written field list misses fields added later (it left the release positions of output
format 2 unsliced, and `write_restart_file` refuses such a state with a length `ValueError`).
Shards by seed block are what a real sharded
pulsed run would hold — contiguous particle blocks of a pulsed run are not
representative (early pulses are mostly dead) and alive-only balancing
leaves a 1.7× slowest-vs-mean tail; balance on alive AND allocated counts.
Checkpoints are per-shard; resume each shard independently before merging, and
merge these shards with `concat_trajectories.py --independent-shards` (they are not
blocks of one release keyed like it, and each has its own seed: without the option the
merge refuses them).
This split writes no statistics state into the shard restarts: a run with a `statistics:`
section resumed from one is refused (the counts before it would be lost), and seed-block
shards are no particle ranges a `--kind shards` merge accepts. A pulsed release that needs
in-run statistics therefore runs unsharded (the seed-file route is refused for pulses too).
A shard's own particle index is `pulse*n_seed_shard + seed_local`, and a merged
sharded store is shard-major, not the pulse-major order the cohort formula
`pulse = i // n_seed` assumes — keep each shard's seed-block offset next to it
and rebuild cohort ids from the offsets after merging.

## Resumable sharded runs

Each shard is its own run (own seed file, output path, standalone restart and statistics
store), so every shard resumes independently with the same command, `kelp run
shard_<k>.yaml --resume --max-wall <budget>`, and the shards merge afterwards with
`concat_trajectories.py` and `concat_statistics.py --kind shards` as above (a resumed
store is one store; no `--kind legs` step). The run takes no lock: the scheduler must
keep one job per shard at a time. Two layouts, by condition:

- **Shards in one job** (several processes per node, and always when they share a
  `shared_fields_dir` cache): add `--stop-every N` to every shard, so each stops at the
  first global step that is a multiple of `N` and the next job starts them all at the same
  step; `--max-wall` is then the emergency stop (an off-grid stop prints a warning and the
  next leg realigns at the next multiple). `SIGTERM` stops at the next step boundary too.
- **One chain per shard** (no shared cache, shards that fit a node each): a queue of jobs
  per shard with one job name per shard and `--dependency=singleton`; small independent
  jobs fill gaps in the schedule, and a slow shard delays no other. Without a shared cache
  the shards need not stay in step, so `--stop-every` is optional there.

Size `--max-wall` and `N` from the probe of the slowest shard (references/probes-and-timing.md).
A pulsed release stays unsharded through the seed file, as above.
