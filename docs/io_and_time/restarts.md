# Restart checkpoints and resumed runs

> **Covers:** what a restart file holds, resume mode (truncation, durability), standalone restart files, and a long run as a chain of jobs.
> **Index of the guide:** [io_and_time.md](../io_and_time.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/writers.py:load_restart`, `src/kelp/writers.py:write_restart_file`, `src/kelp/resume.py:verify_checkpoint`.

## §6 Restart checkpoints

A long run can be interrupted and resumed. `write_checkpoint` saves a **single**
restart record — the full particle state plus the bookkeeping needed to continue
— and **overwrites** it on each call, so the file never accumulates a history of
checkpoints; it always holds just the latest. What it stores: the particle state
(positions, status, nearest node, and failure reason if present), the release
positions (`restart_release_lon/lat/z`, in the mesh frame like the positions),
the simulation step index `step_i`, the file index `file_idx` the run had
reached, the beaching wet-step counter `restart_wet_streak` (`int32`, read from
`state.extras["wet_streak"]` when beaching is active, or overridden by an
explicit `wet_streak=` keyword), the release steps of a delayed release
(`restart_release_step`), the carried containing elements of an edge-walk run
(`restart_elem`), any other per-particle properties in `state.extras`
(`src/kelp/core/properties.py:PropertySpec`, stored after the other optional
arrays in sorted name order as `restart_extra_<name>` in their own dtype — one
of `float64`, `float32`, `int64`, `int32`, `int8`, `uint8`), and the mesh's
coordinate-frame rotation angles (only for a rotated run). The non-applicable
pieces are simply not written, so runs without module properties write the same
variables, in the same order, with the same `restart_optional` attribute as
1.3.0. A run with `time.max_age_days`
adds no per-particle array: a particle's age follows from its release step and
the global step, so the restart carries only the resolved number of steps,
`max_age_steps` — the global attribute of that name on a trajectory file with
embedded checkpoints, the attribute `restart_max_age_steps` on a standalone
restart (`write_restart_file(..., max_age_steps=N)`). Pulses still in flight
(particles `NOT_RELEASED` at the checkpoint) resume from their stored release
steps.

**The restart block is created by the first checkpoint.** An output written
without checkpoints has no `restart_*` variables at all, and `load_restart` on
it raises `ValueError` ("No valid restart checkpoint"). (Format 1 created the
block when the file was opened, so a file without a checkpoint held 9.97e36 in
NetCDF and 0 in Zarr there.) Every checkpoint lists the optional arrays it
wrote in the attribute `restart_optional`, and `load_restart` reads only those,
so a rewrite without, say, `failure_reason` or a previously stored
`restart_extra_<name>` leaves the old variable in an embedded store while
dropping it from `restart_optional`, and the loader ignores it (a file without
`restart_optional` loads no `restart_extra_*` properties); a geographic
checkpoint also removes rotation angles an earlier one left. Every per-particle
array's length, every module property's dtype (`float64`, `float32`, `int64`,
`int32`, `int8`, `uint8`), and — on an embedded store — any change of a
property's dtype between two checkpoints are checked before the previous
checkpoint is touched: a bad call raises `ValueError` naming the property and
leaves the previous checkpoint valid. On NetCDF (both embedded checkpoints and
standalone restarts), each `restart_extra_<name>` variable is created without
pre-filling (`fill_value=False`); a default `netCDF4` read of an `int32` or
`float64` property can still return masked values equal to the netCDF default
fill, so a user reading such a variable directly with `netCDF4` should call
`set_auto_mask(False)` (as `load_restart` does). When merging shards,
`utils/concat_trajectories.py` drops `restart_extra_*` arrays like every other
`restart_*` array.

`load_restart(path)` returns all of that as a dictionary, or raises if the file
holds no valid checkpoint; the state it returns carries `release_lon`,
`release_lat` and `release_z` when the restart has them, and attaches every
listed `restart_extra_<name>` property to `state.extras` in its stored dtype.
`restart_wet_streak` is still returned only under `r["wet_streak"]` and is not
placed into `r["state"].extras`, so existing chain-driver calls
(`start_wet_streak=r["wet_streak"]`, `write_restart_file(..., wet_streak=...)`)
stay valid unchanged (`start_wet_streak=` takes precedence over
`init_state.extras["wet_streak"]`). A direct call that declares `properties=` or `modules=` on
`run_single_realization` passes the same `properties=` or `modules=` on resume:
any declared property missing from the restart, any undeclared property present
in it, any particle holding a module status (6–8) not declared by `modules=`, or
a missing `failure_reason` array when `modules.needs_reasons` is true is refused
before any output. The resume recipe is
three steps: load the restart, **validate the coordinate frame** against the
mesh you are about to run on, then hand the state to `run_single_realization`
with `start_step_i` set to continue from where it left off and the time
position of the continuation:

```python
r = load_restart(path)
_validate_restart_frame(r["rotation_angles"], mesh)   # see coordinate_frame.md
_validate_restart_uv_vertical(r["uv_vertical"], mode)  # mode.uv_vertical unchanged
_validate_restart_max_age(r["max_age_steps"], max_age_steps)   # time.max_age_days unchanged
n = r["step_i"] + 1          # steps done, counted from a first call with start_step_i = 0
run_single_realization(..., init_state=r["state"],    # carries the release positions
                       max_age_steps=max_age_steps,   # None without time.max_age_days
                       start_step_i=n,
                       start_time_idx=start0 + n * int(time_dir),   # discrete mode; not wrapped
                       file_times=file_times,                  # the SAME axis as the first call
                       sim_time_start=t0 + n * dt * time_dir,  # interpolated mode
                       start_wet_streak=r["wet_streak"], ...)
```

The checkpoint stores no simulation time: the resumed call must pass the time
position of the continuation, or the forcing replays from the original start.
Here `start0` is the original start index and `t0` the original start time in
seconds since the first record (with temporal interpolation, as
`tests/test_restart_record_schedule.py` does). The config stores `time_dir` as
a float, hence `int(time_dir)`; `run_single_realization` accepts a whole-valued
float index and refuses a fractional one. With a `dt` that is not a whole number
of seconds a segment cut between two records starts from `t0 + n·dt` (one
rounding) where the uninterrupted run's clock carries the roundoff of the steps
since the last record (it is set to each record it reaches), so the two agree to
roundoff (1e-13 degrees in a probe 30 years along the axis), not bit for bit; a
segment cut on a record, or any segment with a whole-second `dt`, is bit for bit
the uninterrupted run. Three rules keep the output
`time` labels of the segments equal to those of the uninterrupted run ([§5.2](output.md)):

- **Pass the same `file_times`** the first call used — under
  `time_averaging: mean` the midpoint-shifted axis that `run_tracking` builds
  (`extract_time_info` and then `tracking._shift_to_midpoints`); for `fesom14`
  and with the stamp options the resolved axis as it was opened, with no shift.
  A driver opens the data through `readers._open_run_dataset` (which applies the
  stamp options once) and skips its own midpoint shift when
  `readers._record_time_mode(config)` is not `None`. A segment
  given another axis does not continue the run: its labels — and, with
  temporal interpolation, the forcing times it reads — are off, by half a
  record interval for the raw axis.
- **Do not wrap the start index.** With `on_exhausted: cycle` in discrete mode,
  pass the unwrapped `start0 + n · time_dir`, even when it is past the last
  record; the reads wrap by themselves, and the label counts the forcing
  periods from that index. In discrete mode the `file_idx` that a checkpoint
  stores is that unwrapped index (format 1 stored the wrapped one, which
  labelled a resumed segment whole forcing periods too early), so
  `start_time_idx = r["file_idx"] + time_dir` is right too. With temporal
  interpolation `sim_time_start` is likewise the unwrapped `t0 + n · dt · time_dir`.
- **Open the same forcing, with the same stamp options.** The epoch of `time`
  is the forcing's first raw record (for `fesom14` and with the stamp options,
  its first resolved record); a segment that opens a forcing with another first
  record, or without applying the stamp options, gets other `units`, so its
  seconds count from another origin ([§5.7](output.md) asks for one `units` across the
  segments).

The release positions need no extra step: they ride in the state, so every
segment writes the same `release_*` variables. A driver that splits a restart
state into parts — for example a pulsed run split into independent shards
through its restart — slices it with `ParticleState.subset(index)`, which
slices every per-particle array, the release positions and `extras` included. Slicing the
fields one by one misses fields added later; `write_release` and
`write_restart_file` refuse arrays whose length differs from the particle
count.

A chain over one SHARD of a release passes `particle_offset=` too (the
shard's first global particle index, as `run_tracking` resolves it from
`data.particle_offset` or the shard file's header —
`tracking._resolve_particle_offset(cfg)`): random draws are keyed by the
global index, and every segment output carries the `particle_offset`
attribute the sharding concatenator checks. `load_restart` returns the
offset a restart was written with (`r["particle_offset"]`, from the embedded
checkpoint's output attribute or from `write_restart_file(...,
particle_offset=)`), so a driver can refuse a mismatch.

The frame check refuses to resume a checkpoint on a mesh in a different
coordinate frame — see [coordinate_frame.md](../coordinate_frame.md) for why that matters. The
`uv_vertical` check refuses to resume under another `mode.uv_vertical`
([vertical/uv_in_depth.md](../vertical/uv_in_depth.md) §2.1): a trajectory would mix the piecewise-constant and the
depth-linear horizontal velocity. `load_restart` returns the rule a checkpoint
was written with (`r["uv_vertical"]`: the trajectory file's `uv_vertical`
attribute, or `write_restart_file(..., uv_vertical=)`'s
`restart_uv_vertical`; `None` = `layer`, so checkpoints of runs without the
option hold nothing new). The maximum-age check
(`tracking._validate_restart_max_age`) refuses to resume under another
`time.max_age_days` or `numerics.dt` (another number of steps), and with the
key added to or removed from a run: `load_restart` returns the step count a
checkpoint was written with (`r["max_age_steps"]`, `None` for a run without
the key or a checkpoint written before it existed), and `max_age_steps` is the
run's own, `core.release.resolve_max_age_steps(config.time.max_age_days, dt)`.
`run_single_realization` itself refuses an initial state that holds expired
particles (status 5) when it is called without `max_age_steps`. The reason a
restart reproduces the original run *bit for bit* (rather than merely
approximately) is that the stochastic diffusion draws are keyed by the **global**
step index, not by anything that resets on resume: continuing from step `N`
produces exactly the random numbers the uninterrupted run would have produced at
step `N`. That counter-based randomness is described in [diffusion.md](../diffusion.md).
The record cadence (`output_freq`) and the embedded-checkpoint cadence
(`checkpoint_freq`) follow the same global step index: a record is written
after global step `g` when `(g + 1) % output_freq == 0`, so a run resumed in
chunks writes exactly the records of the uninterrupted run. (Until 2026-09-23
the record counter restarted at every call: a chain of 91-step chunks with
`output_freq = 5` wrote a 6-step gap at every chunk boundary.)

### Resume mode: standalone checkpoints, truncation and durability

When `numerics.resume: auto`, `numerics.max_wall_minutes` or `numerics.stop_every` is
set (CLI `--resume` / `--max-wall` / `--stop-every`), the run uses **resume mode**
([running.md](../running.md)):

- **Standalone checkpoint only.** Every checkpoint is written to one fixed standalone
  restart file — `<statistics store without .zarr>_restart.nc` when `statistics:` is
  configured, else `<trajectory path without .nc / .zarr>_restart.nc`. The trajectory
  file's embedded `restart_*` block is **not** written in resume mode and is never read
  by `--resume`. Each checkpoint runs in strict order:
  1. `writer.flush()` (every trajectory record through step `c` is on disk);
  2. `stats.commit(c)` (when statistics are configured: generation `N` complete, record
     fsynced and renamed into place);
  3. `write_restart_file(...)` to `<restart>.tmp<pid>`, closed, **fsynced**, and
     atomically renamed into place with same-directory `os.replace` — **the commit point**;
  4. `stats.retire_previous()` (never retiring the job's base generation until the job's
     final restart is in place).
- **Resume-mode restart attributes.** Written only in resume mode and returned by
  `load_restart` (absent keys load as `None`, `run_complete` as `False`):

  | attribute | type | `load_restart` key | meaning |
  |---|---|---|---|
  | `restart_run_record` | str (JSON) | `run_record` | canonical run record (`run` settings, `resolved` mesh/run facts, `data_stat` fingerprints, `selection`, `outputs` — including `outputs.statistics`, which carries `derived.<name>.ts_convention` only for `data.ts_convention: teos10` with `statistics.derived`; `resolved.moving_layers`, the source of the side thickness, only when the layers move, so a resume with other layers is refused — and `modules` when physics modules are configured) |
  | `restart_n_records` | int64 | `n_records` | trajectory records written through step `c` (`(c + 1) // max(output_freq, 1)`, or 0 without records) |
  | `restart_sim_time` | float64 | `sim_time` | interpolated mode: exact `sim_time` after step `c` (so resume is bit-identical even for non-integer `dt`) |
  | `restart_t_g0` | float64 | `t_g0` | exact record clock origin `t_g0` |
  | `restart_run_complete` | int 1 | `run_complete` (bool) | set by `mark_restart_complete` when the run finishes (step count reached or forcing exhausted under `stop`) |

- **Reopen and truncation on resume.** A resumed job verifies the restart and stores
  read-only (`resume.verify_checkpoint`: statistics `store_uuid` and complete generation;
  trajectory store `kelp_run_record` and length `>= n_records`), checks that `time[n-1]`
  matches the expected label bitwise, and reopens the trajectory store in place
  (`TrajectoryWriter.reopen`):
  - **Zarr:** when the store holds `M > n` records (possible after a kill), the reopen
    fills `[n, min(M, chunk_end))` of the boundary chunk with the variable fill value
    before calling `resize(n)` so stale values in the boundary chunk never reappear on
    regrow; then appends from index `n`.
  - **NetCDF:** reopened in append mode `"a"` when `M == n` (a normal stop by the wall
    budget, `stop_every` or `SIGTERM`). Only
    when `M > n` (after a kill past the last checkpoint), because HDF5/netCDF-4 cannot
    shrink an unlimited dimension, the reopen writes a one-time truncated copy
    `<path>.trunc<pid>` beside it (same schema, filters, chunking and attributes, data
    `[:, :n]` in particle blocks), fsyncs it and `os.replace`s it into place. Leftover
    `.trunc*` or `.tmp*` siblings from an interrupted job are removed on the next resume.
- **Durability scope.** Job kills (`SIGKILL`, scheduler timeout) keep everything the
  process wrote to the OS page cache, so the next job recovers cleanly from the latest
  complete checkpoint. The restart file is fsynced before `os.replace` because it is
  small and serves as the commit point. After a node crash, if a store holds fewer
  records than the checkpoint names, resume refuses the mismatch (naming the counts)
  rather than repairing or silently overwriting it. An existing restart file under its
  final name that is incomplete (`restart_valid != 1`, unreadable, or missing resume
  attributes) is always refused, never skipped.

### Standalone restart files and the resumable-chain pattern

`write_checkpoint` keeps just the *latest* restart record, embedded in the
trajectory output and overwritten each call. That is all a simple resume needs.
A run that must survive a hard time limit — say an 8-hour compute job continued
across many submissions — wants something more: a **kept history** of restarts it
manages itself. `write_restart_file(path, state, step_i, file_idx, ...)` is the
module-level function for that. It writes a self-contained NetCDF restart with the
same `restart_*` schema (so `load_restart` reads it back identically), but as its
own file rather than embedded in an output — so a driver can drop **one numbered
restart per checkpoint** (`restart_step00012345.nc`) into a dedicated directory
and never overwrite the earlier ones.

Both kinds are safe against an interrupted write. The embedded checkpoint keeps
a validity flag, `restart_valid`. The first checkpoint creates that flag before
any other `restart_*` variable and writes 0 into it (NetCDF: synced to disk),
then writes the payload, then sets the flag to 1. Every later checkpoint clears
the flag to 0 first and sets it to 1 last. So a process killed mid-checkpoint —
the first one included — leaves a file that `load_restart` refuses instead of a
mixture of two steps (detection, not a rollback: the previous checkpoint is
gone once its arrays are overwritten). `load_restart` treats a missing flag, or
a flag that was created but never written, as invalid. `write_restart_file`
writes to a temporary sibling and renames it into place after a clean close, so
the previous file at `path` survives a failed write. (The clear-first order
dates from 2026-09-23; since format 2 the flag is created lazily, and creating
it first keeps the first checkpoint covered.)

> **Engine upgrade inside a chain (2026-09-12):** `mesh.exact_nearest` is on by default and
> restarts carry no record of it. A chain started before the upgrade resumes its next segment
> with exact anchors unless the config pins `exact_nearest: false`; the output metadata attribute
> `exact_nearest` (0/1, always written now) says which engine wrote a segment.

For a chain of jobs of one unchanged configuration, `kelp run --resume` (resume mode
above) is the ready path: it appends to one trajectory store and continues one
statistics store. The **resumable-chain** pattern below is the driver-level
alternative, written with the library calls, for a chain that wants separate
trajectory segments, numbered restarts or an edited configuration between jobs.
It runs a long experiment as a sequence of bounded jobs:

1. **Resume or start.** Find the newest `restart_step*.nc` in the restart dir;
   if one exists, `load_restart` it, validate its frame and its
   `mode.uv_vertical` rule (`_validate_restart_uv_vertical(r["uv_vertical"],
   mode)`), and continue from `step_i + 1`. Otherwise build the seeds and
   start fresh. Either way the data are opened as `run_tracking` opens them
   (`readers._open_run_dataset`: the level cut, every `open_dataset` keyword,
   the stamp options), and a segment of a run with the stamp options writes the
   same time attributes as `run_tracking` (`readers._time_metadata`).
2. **Run in chunks.** Advance `restart_every` steps at a time. Each chunk writes
   one trajectory **segment** (`part_<step>.zarr`) *and* one numbered standalone
   restart file (`write_restart_file(..., uv_vertical=mode.uv_vertical)`, so
   the rule travels with it; with `time.max_age_days` also
   `max_age_steps=...`, without which the next job's maximum-age check refuses
   the resume). Picking up the chunk-end state from the segment's embedded
   checkpoint (`load_restart(segment)`) feeds the next chunk.
3. **Stop on the job budget.** After a configured amount of model time (sized
   conservatively inside the wall-clock limit), stop — and, if the full run is
   not yet done, submit the next job, which resumes from the latest restart.
4. **Concatenate.** When the whole run is complete, stitch the per-chunk segments
   along the time axis into one trajectory store for analysis ([§5.7](output.md): one
   `kelp_output_format`, one `time` `units`; the `release_*` variables are
   kept once).

Because the chunk boundary carries the full state forward and the randomness is
global-step-keyed, the chained run is **bit-for-bit identical** to one
uninterrupted run — the same property §6 relies on, now spanning job
resubmissions. Restart files are never auto-deleted; the driver (and you) manage
their cleanup. To change a parameter mid-run, edit the config before the next
job: the driver restores only the *state* from the restart and reads everything
else from the (possibly edited) config.

**Chains with in-run statistics** ([statistics/store.md](../statistics/store.md) §7). A run with a
`statistics:` section writes its checkpoint as a standalone restart file instead
(`write_restart_file(..., statistics=...)`, replaced atomically): it holds every
particle and the statistics' own state, which `load_restart(path)["statistics"]`
returns (`None` for a file without it and for the embedded block of a trajectory
file, which never holds statistics). Each leg writes its own statistics store and
resumes from the previous leg's standalone restart; the numbered restart of the
driver carries the statistics state on (`write_restart_file(...,
statistics=r["statistics"])` writes a loaded state again unchanged). The resume
refuses a configuration that changed in anything but the output, checkpoint,
prefetch and shared-field settings, the seed-file path, `statistics.max_memory_gb`
and `statistics.trajectories` — in particular `time.n_steps` may not change, so
"edit the config before the next job" is limited to those settings when
statistics are on. At the
end the legs' stores are merged with `utils/concat_statistics.py --kind legs`
(then `--kind shards` across shards), and the merged store equals the uncut run's
bit for bit.
