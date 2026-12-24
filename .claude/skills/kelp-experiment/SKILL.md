---
name: kelp-experiment
description: Use when starting a KELP experiment that is big (millions of particles, several processes or nodes), long (longer than one job's wall clock, so a resumable chain), on a large mesh that may need regional cropping, or a speed and memory showcase without output; also when planning probes, shards, restarts or a campaign folder. For one ready run use kelp-run.
---

# Setting up a new KELP experiment (big / long / big-mesh)

This is the **campaign layer** above the two run skills — use it to decide the
*order of operations* and avoid the traps that bite when an experiment is large,
long, or on a big mesh. It does not replace them:

- **kelp-run** — turns one described task into **seeds + config + command**.
- **kelp-config** — the **YAML** mechanics for one config.
- **`docs/performance.md`** — measured cost model, big-mesh I/O knobs, SLURM ops.
- **`docs/running.md`, "Resumable runs"** — `kelp run --resume`, `--max-wall`, `--stop-every`,
  exit status 75 and the sizing of a leg; **`docs/io_and_time/restarts.md` §6** — the restart mechanics
  (resume mode, truncation, the standalone restart files of a custom driver).

Keep the methodology here **generic**: concrete paths, mesh names, and data
locations belong in the experiment's own folder/config, never in this skill.

**Reference files (read the one the step points to):**
- [references/campaign-templates.md](references/campaign-templates.md) — folder files, job scripts, chain driver, config check, generator.
- [references/huge-release.md](references/huge-release.md) — ≥ 10⁸ particles per process, showcases without output.
- [references/performance-and-sharding.md](references/performance-and-sharding.md) — threads, shared snapshot cache, sharding.
- [references/grid-hash-cell.md](references/grid-hash-cell.md) — the nearest-node cell on non-uniform meshes.
- [references/probes-and-timing.md](references/probes-and-timing.md) — benchmark legs on a running campaign.

## The order that avoids rework

Each step exists because skipping it cost a rerun at least once.

1. **Isolate the experiment from the dev code.** Give the experiment its own
   folder OUTSIDE the repo *and its own KELP clone* (or a worktree off main
   when a main-bound fix must be extracted), and write
   the folder's `AGENTS.md` AND `REPORT.md` (its four headings, empty) FIRST from the
   templates in [references/campaign-templates.md](references/campaign-templates.md); the handback `SUMMARY.md` ends with the
   literal line `Launch gate: nothing was run; say "yes" to run the smoke test.`
   Every step below is a SLURM job unless it is pure file generation — `kelp
   run`, `kelp info` on a million-node mesh and `check_grid_hash_cell.py` are
   jobs, not login-node work. Then run that clone via
   `PYTHONPATH=<clone>/src` so the development repository can keep changing
   without disturbing a multi-week run. Pin the clone to a known commit; pull a
   newer one only deliberately. (A resumable chain re-imports KELP every job,
   so a mid-run pull lets *later* jobs pick up a fix — e.g. a speed-up — without
   restarting, as long as the kelp version number stays: `kelp run --resume` (every run)
   and any run with a `statistics:` section refuse, at the next resume, a pull that changes
   the version number, and a touched input file — the run record holds the version number
   and each input's size and modification time.) The editable `pip install -e` in the environment stays pointed at
   the dev repo; `PYTHONPATH` wins over it per job. Print `kelp.__file__` and
   the clone's commit at job start so the log says which copy ran; wipe the
   clone's `src/**/__pycache__` after every `git pull` (stale numba kernels).
   Every run whose numbers are reported — campaign job, laptop run, one-off
   sweep script — records the engine it ran (commit + dirty flag) in its result
   folder: for a `kelp run` output the store's `kelp_version` (version + commit, no
   dirty flag — the job prints `git -C <clone> status --porcelain --untracked-files=no`
   at start), an `engine.json` for a script (the `kelp-run` "Comparing two settings" block
   writes it). A hash cited in a README or a report is on main or carries a
   tag: tag a branch that will be rebased BEFORE its hash is cited (a local
   tag; pushing it is the owner's call). A README or pin engine line is pasted
   from what the run recorded, after the run, in the same commit as its results.
   **Configs are build artefacts:** write a generator script, regenerate, never
   hand-edit or overwrite an old run's config/store (a protocol change = a new
   run tag); validate every generated config with `load_config` on the login
   node before any `sbatch` — a parse error must never be discovered by SLURM.
   Paths in the YAML are absolute (relative ones resolve against the config
   file's directory, not the working directory — a first smoke run died
   on that). Seeds are deterministic and content-addressed by filename (a
   changed seed set = a new file), and a low alive fraction on a fresh seed set
   is the seeds (land, shelf shallower than the release depth), not the engine.
   **Reproducing a published run:** spend ten minutes searching the shared
   filesystem for the producing program and its seed files (the author's project
   space) and ask the author BEFORE georeferencing anything off a figure
   — one setup was digitised off a published figure while the original code,
   seed files and reference trajectories sat on the same cluster; days lost,
   everything re-staged.

2. **Crop the mesh + forcing to the region of interest (big meshes).** Cropping
   to Zarr is the memory lever that makes 3D / multi-snapshot runs fit in RAM and
   cuts per-step I/O. Rules learned:
   - Extract the velocity **family the run will interpolate** — node velocities
     (`unod`/`vnod`/`w`) for node-layout/barycentric runs, not element `u`/`v`.
     Mixing cadences (daily node vs monthly element) fails fast — pick one family.
   - Know what the extractor reads and writes: ONE input file per role (the
     first `u*`/`v*`/`w*`/`ssh*` match of a directory, or the per-role paths of its
     config) — so one extract covers the records of that file; it does NOT
     concatenate years. It writes `<role>.region.zarr` (velocities renamed to their
     role, e.g. `u`/`v`/`w`) plus `fesom.mesh.diag.region.zarr` — NOT the multi-year
     `<var>.fesom.<YYYY>.nc` layout. For several years, cut each year (or a
     pre-concatenated file) and concatenate the extracts along time before the run.
     Point `data.ncinput` at the extract and set `mode.var_u: u` / `var_v: v` (or
     `ncinput_v`/`ncinput_w` per store); make the store's time chunk equal to the
     run's `prefetch_size`.
   - Run the crop on a **compute/shared** partition, never the login node.
   - **Size the crop for the run's duration; the plan carries both lines.** An open crop
     boundary kills every particle that reaches it, so the box holds the region the particles
     can reach in that time (a regional crop can lose all its surface particles within a few
     years):
     ```
     CROP: <box, or "full mesh"> — reach in <duration>: <path length at a typical 5 cm/s ≈ 1,600 km per year, an upper bound; the basin the release connects to>; the box holds that reach, or the run is shortened, or it goes on the full mesh
     ROTATION: <the box or the expected drift reaches poleward of 60° → mesh.rotation: fesom2 | not needed: <reason>>
     ```
     The drift sets the box, and the box sets the rotation: a box cut south of a pole to
     avoid `mesh.rotation` caps the experiment instead.
   - **Validate the crop equals the full mesh** (bit-identical on a shared subset)
     before trusting it.
   - Know what the crop buys: **input ×10–14, tracking only ×1.2–1.5** (measured,
     full mesh vs crop: 0.7–0.85 s vs 0.06 s per step per process on input);
     once tracking is sharded the input term dominates, so crop for I/O. Going
     the other way (crop → full, e.g. continuing a run on the full mesh) the
     input term gets 10–14× MORE expensive: re-probe the shard and thread layout
     on the full mesh before sizing `--time`; the crop's numbers do not transfer.
     `CHECKS.md` carries this row verbatim:
     `| crop → full | input ×10–14, tracking ×1.2–1.5 | re-probe layout before sizing --time |`
   - Symlink only the years a smoke/probe needs into its own directory so the
     multi-year reader does not assemble every year of a multi-decade archive.

3. **Let extraction FINISH before you read it.** The multi-year reader opens the
   dataset **once** at job start and assembles whatever years exist *then* — it
   will not pick up years written later, and a store still being written is
   partial. Launch only when **every year × every variable is complete**. For
   smoke tests, point at a single *finished* year so you don't race the writer.

4. **Fail-fast probe → smoke → scale, in that order.** Run the info probe first
   (mesh loads; the multi-year store assembles into **one monotonically
   increasing time axis**; `n_steps` matches the assembled length; the velocity
   **layout is compatible with the interpolator**). Then a short run. *Then*
   scale. Reading the startup summary catches 90% of misconfigurations for free.
   **3-D: settle the SIGN of the vertical velocity against physics on the real
   forcing before the first leg** (the `kelp-run` check: equatorial upwelling, run on a
   config that points at the global SOURCE files — a regional crop has no equator) —
   every FESOM2/HEALPix 3-D campaign ran with the wrong sign until the readers
   converted it; a synthetic test in our own convention cannot catch this.
   Record the forcing inventory (record count, time span, variables, levels,
   provenance) in the campaign README before writing the experiment description.
   **Record 0 of a model archive is a cold start.** Before writing
   `time.start_time_idx`, print the zero fraction of `eta` at records 0 / mid /
   end; make the chosen index a GENERATOR parameter and assert it
   (`assert c.time.start_time_idx > 0`). Skipping one record is not spin-up — an
   archive whose forcing carries a periodic signal needs hours of records to
   develop; start micro configs and production well past that point.
   **Paired A/B arms on two mesh variants of the same domain**: the two arms'
   configs must differ in EXACTLY one path token (`…_a.nc` → `…_b.nc`);
   take `mesh.meshpath` and `data.ncinput` from the SAME file per arm and `diff`
   the two YAMLs before submitting — the layout checks match by dimension NAME
   and will pair one arm's mesh with the other's velocities silently and run to
   completion (the two meshes differed by three nodes). If the mesh genuinely lives
   in a separate file, assert its node count against the data file. Seeds in
   lon/lat, never node ids; align the arms by record index after asserting equal `time` values
   and `time` `units` (format 2: the same instants).
   **After generating configs, run the config check (references/campaign-templates.md) immediately,
   on every config** — a failing assert is the expected outcome the first time;
   an assert that can pass while the key is unset (`is None or …`) is not a
   check; a `grep` is not a check (a key in the wrong section is silently
   ignored and the grep still finds it).

5. **Load-probe at the TARGET particle count before committing compute.** Measure
   peak **RAM**, **per-step** wall time, **per-record output size**, and — easy to
   miss — **CPU utilisation** (parallel efficiency). Read the verbose per-step
   **phase breakdown** (`io=` vs `step=`), not just the total: a healthy fused 2-D
   step is **µs per particle** — a `step=` phase at ~ms per particle means a
   search structure degenerated (see the non-uniform-mesh trap below), and
   extrapolating it would blow the wall limit ~100×. Do not trust extrapolation
   from a tiny run. Be explicit about what the probe measures: a probe on the
   *full* mesh over-estimates a *cropped* production run, so treat it as an upper
   bound, not the number. Probe on the FULL seed set — all shards, every process, 8 steps, from its OWN
   generated config (`n_steps: 8`, `output_path` under `probe_out/`, everything
   else identical — a probe pointed at the production config runs the whole campaign, and
   `--stop-every 8` is no probe either: it writes into the production stores and leaves a
   checkpoint the first production leg would continue from); a 10 k-particle probe measures
   nothing about node feasibility (its RSS is the floor, not the peak) — it gives
   the wall-clock budget AND the RAM per process. **The steady step is the
   MEDIAN of `step=` over steps ≥ 2 with `io < 0.5 s`, of the worst process** —
   never "the mean of the last 5 steps" (that convention caught a snapshot-read
   step and inflated a reported number: 1.187 → 0.997 s clean). With a `statistics:`
   section the line also carries `stat=`, the statistics' time in that step, outside
   `step=`: take the median of `step=` + `stat=` (cost per item: `docs/statistics/memory_and_cost.md` §11; the
   per-item rows there were measured before the accumulation and the endpoint sampling became
   parallel loops, so take the statistics' share from your own probe, never from the table). When reads
   are NOT rare (a kerchunk store at ~10 s every k-th step), the filtered median
   no longer sizes the leg: size `--time` from the cost per MODEL DAY =
   (Σ io + Σ step (+ Σ stat) over one full read cycle) / (days per cycle), and quote the
   median only as the kernel cross-check. Kernel cost
   is proportional to ALIVE particles: for a pulsed run probe from a mid-run
   restart, not from the seed file (references/probes-and-timing.md).
   On an EXCLUSIVE partition (a job gets all 128 cores whatever
   you ask) request `--cpus-per-task=128`, `NUMBA_NUM_THREADS=$SLURM_CPUS_PER_TASK`
   and confirm with `sacct -j <id> --format=AllocCPUS`.
   **Thread count is measured, never assumed — a thread-scan leg:** one job, three
   `NUMBA_NUM_THREADS` values (16 / 64 / 128), ~250 steps each, ~3 minutes total;
   record all three in the ledger (2-D FESOM-C 1.2 M nodes measured 417 / 148 /
   114 ms per step — the 16-thread sweet spot of small meshes does not hold).
   Record `MaxRSS` from `sacct`: a 2-D run on a regional mesh peaks below 1 GB
   whatever the input file size, so do not tune `--mem` on an exclusive
   partition. (The "MaxRSS double-counts mmap'd pages" caveat applies only to
   multi-process shared-cache legs.) Two settings add memory outside the particle
   arrays: `numerics.prefetch_background` holds one more resident snapshot (or prefetch
   window) per depth step, and a `shared_fields_dir` cache on a node-local tmpfs lives in
   the job's memory: tmpfs files count against the job's memory limit, the cache has no
   size cap, so `--mem` on a shared partition covers the processes AND the cache directory
   (`du -sh` of it at the probe's end goes into the memory table). With a `statistics:` section `kelp run` prints the
   statistics' own memory estimate at start (the dense arrays, the per-particle state —
   e.g. 58 B per particle and line of a crossing summary, `16 B * L + ceil(R / 8) + 50 B * R`
   for `regions` with `per_particle: true`, `2 B` / `8 B` for `age_moments`, `4 B` for
   `statistics.groups`, `1 B` for `statistics.classes`, 38 B for `statistics.end_record`,
   the `along_path` table (16 B path length, 32 B per extremum, `8 * R * D` B exposure,
   28 B contact), 25 B (17 B in 2-D) per age for `snapshots` positions, 21 B for the first
   line reached of a `crossings` item with `first_of_set`, or `field_events`
   bands, done bits and pending buffer — checkpoint
   copies of the checkpointed state, item scratch (48 B per particle for each
   `face_transports` item, whose face arrays are 8 B per bin, twice with weights), sampler
   scratch, and resident snapshots
   of `statistics.variables`, two per added scalar), and every run — the leg driver's
   `preflight` too — refuses it above `statistics.max_memory_gb` (8 GiB by default): put
   that line in the memory table, and raise the cap in the generator only when the node
   has the room. **Watch `regions` `per_particle: true` against the cap when `P * R` is
   large:** 50 B per particle and region plus its 50 B checkpoint copy is 100 B per
   `(particle, region)` (1 M particles × 100 regions = 10 GiB, already over the 8 GiB
   default); disable `per_particle` or trim the region count when you only need dense
   counts or `log: true` rows. **The per-particle tables count twice the same way**
   (the table and its checkpoint copy): `snapshots` positions at 10 M particles × 8 ages
   × 25 B is 2 GB, and 4 GB with the copy; `along_path` exposure at 10 M particles × 20
   regions × 4 decay rates × 8 B is 6.4 GB, 12.8 GB with the copy. Put the bytes per
   particle that `kelp info` prints for each table into the memory table and multiply
   by the run's particles before the probe, then compare with the probe's start line.
   **Row-volume and `pending_capacity` probe before a production run:** when any item
   writes event rows (`log: true` on crossings/horizons/`regions`, `log_properties`, or
   `field_events` `holds` / `stream`), check the probe's store size / row count and
   per-generation pending-buffer line (`<item>: pending passes N, high-water H of C`)
   before submitting a campaign.
   A particle can wait on several levels and offsets at once: on the 17-level × 3-offset
   benchmark with a 1-day hold, step 7 already needed 1.17 records per particle and the
   default `pending_capacity: 1.0` stopped the run with the resume hint — that benchmark
   uses `4.0`. Size `pending_capacity` above the probe's high-water mark per particle,
   keep `log: false` on `days: 0` sensitivity holds, and use `stream: {sample: p,
   seed: s}` for exploratory streams. If a production leg stops on pending capacity, the
   last generation and its restart are intact: raise `pending_capacity` on that item and
   resume — it is excluded from the compatibility record.
   **Processes per node and the node-shared snapshot cache** (`shared_fields_dir`): decide from the
   table in [references/performance-and-sharding.md](references/performance-and-sharding.md) before the probe.
   **Huge releases (≥ 10⁸ particles per process) and showcases without output:** the memory
   fit, the tracking-only driver, the steady-step extractor and the numbered job layout are in
   [references/huge-release.md](references/huge-release.md) — read it before sizing such a job.

6. **Checkpoints are OPT-IN — enable them on EVERY leg that could touch a wall
   limit.** A leg run as `kelp run --resume --max-wall <budget>` stops itself before the
   budget with a complete checkpoint (exit 75), and on `SIGTERM`, even with
   `checkpoint_freq: 0`; by default still set `checkpoint_freq` there, because a hard kill
   (a node failure, a budget sized too large) falls back to the last checkpoint and the
   first periodic checkpoint gives the budget a measured checkpoint time instead of its
   fallback `max(60 s, 0.05 × budget)` (`docs/performance.md` §4). Outside resume mode
   `numerics.checkpoint_freq` defaults to **0 = off**, and the end-of-run
   checkpoint only happens if the run *finishes* — so a job that hits its
   time limit without `checkpoint_freq` set loses **everything** (the output
   store has no `restart_*` block, so `load_restart` raises `ValueError`; a format-1 store keeps
   `restart_valid` 0 — there is nothing to resume from). Set
   `checkpoint_freq` (e.g. a few hundred steps ≈ tens of model days) in the
   config *generator* before the first submit, not after the first timeout;
   the cost is one buffered-flush per interval, negligible. When sizing
   `--time`, budget from the load-probe per-step number **with slack** — and
   still enable checkpoints, because the probe is not a guarantee.

7. **Outlives one wall-clock? Use a dependency CHAIN, not a time prediction.** You
   cannot know when the wall will hit, and a wall-killed job cannot resubmit
   itself — so do not try. Submit N jobs with `--dependency=afterany` (the next
   starts even when the previous was killed or stopped with 75; never `afterok`), or N jobs
   of one name with `--dependency=singleton`, each **resuming from the latest
   restart**. By default every leg runs the same command,
   `kelp run <config> --resume --max-wall <budget>` (several shards in one job: add
   `--stop-every N` so they stop at the same global step): exit 75 = stopped with a
   complete checkpoint, the next leg continues; exit 0 = done, surplus legs print one line
   and exit 0 without work; anything else = a failure to read before the next leg runs. The
   trajectory store is appended in place and the statistics store continued, so nothing is
   concatenated or merged at the end (`docs/running.md`, "Resumable runs"). Use the custom
   leg driver instead only when the chain needs its own segments and numbered kept restarts
   (probe legs from mid-run restarts); its segments are concatenated at the end (with a
   `statistics:` section also merge the chunks' statistics stores:
   `utils/concat_statistics.py --kind legs`, references/campaign-templates.md). Either way
   write a restart **frequently** enough to bound the work lost on a hard kill. **Verify
   restart pickup is bit-for-bit** on the *real* setup (3D + rotation + node-layout,
   whatever applies) **before** launching the chain — resuming and running straight
   through must match exactly; the check is `resume_check_cli.sh` (or `resume_check.sh`
   for the driver) from references/campaign-templates.md, a script in the run folder whose
   last line goes into the README. Size `--max-wall` and `N` from the probe's start-up,
   step and checkpoint times (references/probes-and-timing.md), never from a fixed margin.
   Per-step cost is flat in `dt`, so wall time is LINEAR in substeps: halving
   `dt` doubles the run. Request `--time` = 1.3 × YOUR OWN probe-based estimate,
   rounded up, never above the partition cap (the ceiling is `<cap − 15 min>`:
   11:45:00 under a 12 h cap, 07:45:00 under an 8 h cap — read the cap
   from `sinfo -o '%P %l'`, never copy a number from this text). If the deepest rung still does not fit, shorten the
   horizon — never the margin — or move to a longer-limit partition IF this
   cluster has one (`sinfo -o '%P %l'`; some shared partitions allow 7 days, some
   clusters nothing beyond 12 h); more cores do not help a wall-clock-bound leg. Cancel a doomed leg early (checkpointless past half its wall clock,
   or superseded by a fix) instead of burning the hours. Every submit gets a
   ledger row (job id, config, partition, elapsed, state) and the campaign
   folder gets a `sacct` snapshot the day a job finishes — `sacct` ages out.

8. **Size the output deliberately.** Output volume ≈ `(n_steps / output_freq) ×
   allocated particles × 66 B` uncompressed — the writer stores EVERY allocated
   particle at every record, dead and not-yet-released included (per record:
   lon/lat/z/status + `vel_*` + samples; a compressed Zarr store measured ~37 B;
   `output_freq` counts STEPS, not days — at `dt = 6 h` "every 5 days" is
   `output_freq: 20`). At millions of particles a fine `output_freq`
   is **hundreds of GB to terabytes** — choose it against your storage. The `vel_*`
   diagnostics are ≈ 40 % of the volume but there is NO config key to drop
   them — the levers are `output_freq`, post-processing and
   `numerics.output_float32: true`, which writes every float record variable (positions,
   `vel_*`, sampled fields) in float32: 4 B less per variable and record, at most 0.85 m of
   rounding in longitude, 0.42 m in latitude, 0.24 mm in depth at 4–8 km, while the run, its
   restarts and its statistics stay float64. By default keep float64 when separations or
   displacements below a few metres are read from the file; a resume keeps the precision the
   store was started with, and shards of different precision do not merge. When the questions are
   statistics the run can accumulate itself (maps, section or horizon crossings,
   strandings, positions at given ages, binned means/covariances/EKE with `sums`,
   static-field level sets with `field_events`, labelled-region stays/connectivity with
   `regions`, dispersion and diffusivity by age with `age_moments`, relative dispersion,
   FSLE and exit times of particle pairs with `pair_separation`, properties at events
   with `log_properties`, the fate, path length, extrema, exposure, surface contact and
   positions at ages of each particle in per-particle tables, status budgets, transports
   through grid faces with `face_transports`, the first section reached with
   `first_of_set`, and fate-conditioned splits via two-pass `groups`), another lever is a `statistics:`
   section with `trajectories: none`, `{sample: p, seed: s}` or `{every_nth: N}`: the
   statistics see every particle at every step, the file keeps a sample of the particles
   or nothing (`kelp-config` `references/statistics.md`). On gridded or otherwise
   ordered seeds take the hash `sample` by default instead of `every_nth`: `every_nth`
   keeps stripes of the grid when N shares a factor with the row length, the sample has
   none and selects the same particles in every shard as in the unsharded run.
   - **Two-pass campaigns (`statistics.groups`, e.g. split maps/moments by fate):**
     1. Run pass 1 with `trajectories: none` (or thinned) and the items that record each
        particle's fate (`statistics.end_record: true` for beached / outside / still
        alive, `regions` with `per_particle: true` or `log: true`, `crossings` with
        `per_particle: true`); merge legs → shards → jobs.
     2. Build a non-negative int32 group array aligned to `res.table("_set")` (for the
        fate split straight from the end record: `res.table("_set")["end_status"].values`,
        0 alive or never released at the end, 1 beached, 2 outside, 3 expired in a run with
        `time.max_age_days`) and write
        the groups file with `kelp.statistics.analysis.write_groups(path, res, values,
        var="group")` (stamps `group_values`, `trajectory_key`, `kelp_version`, and
        per-job `n_particles`, `t_g0_hex`, `release_fingerprint`).
     3. Run pass 2 with the SAME flow setup (mesh, velocity/eta stores, `dt`, integrator,
        temporal settings, `on_exhausted`, diffusion + seed, beaching + dry mask,
        rotation; `sample_vars`, `sample_interp`, and `ncinput_scalars` when
        neither beaching dry-mask, module primary scalars, nor `var_az` use it
        may differ), adding `statistics.groups: {file, var}` and `group` in `by` on any dense
        item — trajectories are bit-for-bit identical to pass 1.
     4. The groups file is **never checkpointed** and is **read on every leg** (its
        SHA-256 is verified on resume; keep the file unchanged for the whole chain and
        across all shards). Shards read their own `(job, particle_offset)` slice
        automatically while keeping the whole file's `group` coordinate.
     5. **Transports by fate** (`face_transports`): one pass sums every trajectory, also
        those still under way at the end, whose open tubes are sources and sinks of the
        face divergence; pass 2 with `group` in the item's `by` splits the faces by the
        pass-1 fate (still under way, stranded, left the domain, or any fate decided from
        pass 1), and the sum over `group` equals pass 1 in integers: the transport of the
        particles that left through a boundary is then read apart from that of the
        particles still under way.

## Traps we have actually hit (so you don't)

| Symptom / risk | Cause | Do this |
|---|---|---|
| `KeyError` opening a multi-year native-name store | reader's broad glob renamed `unod`→`u` because `mode_cfg` wasn't passed | pass `mode_cfg` to `open_dataset` so it assembles by **exact** variable names |
| run truncates early / wrong years | started before extraction finished; the reader opens once at start | wait until **all years × vars** complete before launch |
| `OUTSIDE` storm / fails at step 0 | node-layout velocities with `leastsq`, or element-vs-node mismatch | node layout ⇒ `uv_interp: barycentric` (leastsq is element-centre and fails fast) |
| metric blows up near the pole | geographic lon/lat singularity (`cos(lat)→0`) | `mesh.rotation: fesom2` (FESOM2); output stays geographic |
| rotated vs unrotated trajectories diverge | usually Lagrangian **chaos** amplifying a discretisation-level seed (verified once by dt convergence) | call it chaos only after a short-leg check passes — both frames converge as `dt` shrinks and the ensemble statistics agree; otherwise keep a frame-bug hypothesis; trust the **statistics**, not individual paths |
| Zarr write: "chunks overlap multiple dask chunks" | dask chunks not aligned to the zarr encoding chunks | clear inherited `encoding['chunks']` and **rechunk uniformly** before `to_zarr` |
| chain stalls after a wall-kill | tried to self-resubmit / predict the wall | `afterany` dependency chain + frequent restart instead |
| every leg of a chain starts again at step 0 | the legs call `kelp run` without `--resume` (a second job without it removes the old restart) | `--resume` on every leg (or `numerics.resume: auto`); `kelp info --resume <config>` shows the checkpoint before the next leg |
| the chain stopped after leg 1 although the run was not finished | `--dependency=afterok`: a budget stop exits 75, a failed job for the scheduler | `afterany` or `singleton` |
| co-resident shards lost the shared snapshot cache after a few legs (memory and `io=` up) | each shard stopped on its own wall budget, so the next legs started at different steps and mapped separate record windows | `--stop-every N` on every shard, `--max-wall` only as the emergency stop |
| a shared-cache job killed for memory although the processes fit | the cache on a node-local tmpfs counts against the job's memory limit, with no size cap | size `--mem` for processes plus cache; measure the cache directory at the probe's end |
| job timed out → whole run lost: no `restart_*` block, `load_restart` raises `ValueError` (format 1: `restart_valid=0`) | `checkpoint_freq` left at its default **0 = off** (the final checkpoint needs the run to finish) | run the leg as `kelp run --resume --max-wall <budget>` (it stops with a checkpoint before the limit), and set `numerics.checkpoint_freq` in the config generator **before the first submit**; resubmit longer legs with `--dependency=afterany:<old>` so the dead job and the rerun never write the same store concurrently |
| validated, then it still drifted | trusted the test suite / small run | re-validate **convergence and restart bit-for-bit on the real setup** before scaling |
| a multi-shard `srun` step lost its slow shards mid-run | srun's default kills the step 600 s after the FIRST task exits | `srun --wait=0` on every multi-process step with unequal shard runtimes (cost of forgetting: one wasted leg) |
| later probe legs started from a later state / found the run already finished | the probe driver wrote its end restart back into the shared `restarts/` dir | probe drivers write to `<segment_dir>/restart_out/`; the canonical restart dir is READ-ONLY for probes |
| "z8 stuck in the mesh build" for hours | block-buffered stdout — the steps had been running from the start | `python -u` + `stdbuf -oL`; judge progress by the growing output store |
| a node OOMs when 8 processes start together | simultaneous daily reads by every shard | stagger shard starts (`sleep $((SLURM_LOCALID * STAGGER_S))`), isolate legs, put risky legs last |
| a variable set before `srun … bash -c '…'` is empty inside the task | not exported — `bash -c` starts a new shell | `export VAR` (or pass it on the command line); `echo` the task command once first; names built from `SLURM_PROCID` (cache dir, shard, log) stay INSIDE the single-quoted task string |
| a resubmitted job still ran the OLD script | the edit command had failed (its own assertion) and the job was resubmitted anyway | after editing a job script, `grep` the changed line before `sbatch`; a failed edit means nothing changed |
| a queued (`afterok`) job would have produced a superseded product | the choice changed after it was submitted | re-read every pending dependent job's command against the current choice before it starts; cancelling a pending job costs nothing |
| a "re-measurement" is not comparable with the published numbers | configs rewritten by hand, seeds or stores changed | regenerate the published configs with an asserted path-only diff (output and cache paths); same seeds, stores and metric; anything else is a new experiment with its own name |
| a rerun of the same leg overwrote its logs | per-process log names without the job id | include `$SLURM_JOB_ID` in every per-process log name |
| a multi-process step crashes with `NRT_adapt_ndarray_to_python: 'descr' is NULL` | concurrent compiles into one numba cache | `export NUMBA_CACHE_DIR=<campaign>/.tmp/numba_${SLURM_JOB_ID}_${SLURM_PROCID}` INSIDE the task string, or pre-warm with one short run |
| 30-min startup stall, no output | a bad/slow node (the same job compiled instantly elsewhere) | propose the identical job on another node/partition as the first step, before deep-diving, and submit it after the owner's yes (one minute of queue) |
| restarts replayed on another mesh start from garbage anchors | restart files carry mesh-specific `nearest_node` and `restart_elem` ids | on any mesh swap (crop ↔ full) recompute `nearest_node` (`find_nearest_nodes`) and clear the carried `elem`; a restart holds the INTERNAL (rotated) frame, trajectory output the geographic one — seed a new run from the output converted to an `inicloud` file when the frames differ (`kelp-config`) |
| a harness bug is found late (e.g. the `--hint=nomultithread` OOMs) | conclusions drawn from contaminated legs | LIST the conclusions the bug touched and re-run them; tag contaminated metric rows `pre_fix` rather than deleting |
| `step=` phase ~**ms per particle** (io= small), run ~100× over budget | **highly NON-UNIFORM mesh** (resolution spanning orders of magnitude, e.g. structure-resolving 1.4 m → 1.4 km): `build_grid_hash` auto cell size bottoms out at its **0.05° floor**, one cell over the refined zone holds 10⁴–10⁵ nodes, and the in-kernel 3×3 nearest scan goes linear | set `mesh.grid_hash_cell_size` (degrees) in the config — `run_tracking` applies it reader-agnostically and pins it against later rebuilds; the loader also **warns with a suggested value** when it detects the case. See [references/grid-hash-cell.md](references/grid-hash-cell.md) for how to pick and validate it; the milder, warning-free version of the same problem (a regionally refined mesh, 100+ nodes per window, 25–45 % of the tracking phase) is caught by `utils/check_grid_hash_cell.py` |

## Convergence ladders (discrete event statistics)

Design the ladder before any data exists, by these rules, not by a threshold:
- Start AT the forcing cadence (never coarser) and halve down at least 4 rungs;
  expect to need 8–16× below the cadence (a measured ladder converged only ~16×
  below its forcing cadence).
- Size the ladder by bracketing, not by a threshold: run at least 4 rungs and
  report the rung where the published statistic stops moving. The tolerance that
  CALLS convergence is written down before the table is read (`kelp-analysis`,
  "Reading a dt ladder"); it never decides how many rungs to run. A measured ladder
  was non-monotone — two intermediate rungs were WORSE than the coarsest — so a
  two-rung criterion would have declared it converged at the coarsest rung.
- Name the event mechanism in the report only once measured (speed at the
  event, zero-velocity element census, the control arm) and fix one analysis horizon
  first — the reading rules are in `kelp-analysis` ("Reading a dt ladder").
- With diffusion, ladder net crossing counts, not gross ones: the in-run statistics'
  gross crossing counts (summed over directions, per particle, event rows) grow by
  roughly √2 per halving of `dt` and never converge; net counts, first crossings
  and parity do.
- Wall time is linear in substeps: size the deepest rung against the cap (step 7).

## Campaign skeleton (copy these — they are the slots agents skip when left as prose)

The templates — `AGENTS.md`, the job-script preamble, the multi-shard `srun` block, the
dependency chain, the resumable `kelp run --resume` legs (or the custom leg driver
`leg_driver.py`), the CLI resume check, the config check, the config
generator, the steady-step extractor, `LEDGER.md` and `REPORT.md` — are in
[references/campaign-templates.md](references/campaign-templates.md); copy them verbatim.

**Files the campaign folder contains before the first submit — tick each in the handback:**
`[ ] AGENTS.md  [ ] README.md  [ ] PLAN.md (its "## Expected throughput" section holds this row
verbatim: `| nodes ×2.2/×3.3/×5.2/×9.7 on 2/4/8/16 (slowest process) | intra-node split 16×8: step −22 % (fused kernel) | step ∝ mesh size ⇒ BUG → kelp-diagnose |`
and the memory table from step 5)  [ ] SUMMARY.md (every decision → the rule quoted or "own
judgement"; last line the launch gate)  [ ] LEDGER.md (empty table)  [ ] REPORT.md — written NOW
with the four headings of its template verbatim (a skeleton "to add later" is written 1 time in 3)
[ ] the generator  [ ] the seeds script  [ ] `resume_check_cli.sh` (or `leg_driver.py` +
`resume_check.sh` for a driver chain)  [ ] the sbatch scripts (preamble + srun block + chain loop
copied verbatim).

## Worked flow (generic, no paths)
Idea (region, 2D/3D, N particles, M years) → isolate folder + own clone → crop the
region to Zarr (right velocity family, native names, validate vs full) → **wait
for extraction to finish** → info probe → short smoke run → **load-probe at N**
(RAM / per-step / output size / CPU%) → set `output_freq` for storage → resumable
**dependency chain** (`kelp run --resume --max-wall`, `--stop-every N` for shards; the
leg driver only for its own segments) → **smoke the chain** (resume bit-for-bit) → submit
the chain (**gated on the user's go**) → (driver chains: concat segments, merge legs) →
analyse in the experiment folder → **fill `REPORT.md`'s two
mandatory headings while the job ids are still on disk**.
