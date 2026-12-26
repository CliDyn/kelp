# Running a tracking experiment

> **Covers:** how to drive a run from the config — the time window, temporal
> interpolation, direction, output and restart, delayed release, and where each
> optional subsystem (diffusion, beaching, sampling, rotated frame) is configured.
> **Does not cover:** the exhaustive per-key reference and defaults (see
> `configuration.md`) or the implementation mechanics (see the subsystem docs
> linked below). For turning a described experiment into a ready config + seeds +
> launch command, use the `kelp-run` agent skill.
> **Code:** `src/kelp/tracking.py:run_tracking`, `src/kelp/core/config.py:TimeConfig`,
> `src/kelp/cli/main.py:main`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

A run is one YAML config plus one command:

```bash
kelp run config.yaml
```

Everything below is a key in that config. The complete option list with defaults
is in the README's *Config file reference* and, with full prose, in
[`configuration.md`](configuration.md). The run pipeline itself is in
[`architecture.md`](architecture.md).

## Time step (`numerics.dt`)

- **Auto** (omit `dt`): KELP reads the file time coordinate and uses the
  interval between records.
- **Explicit** (`dt: 1800.0`): in discrete mode `dt` must equal the file step —
  every step reads the next record while the particles move by `dt`, so a
  different value is refused at startup. With `temporal_interp: true`, `dt` may be
  **smaller** than the file step; with `rk2`, `rk4` or `rk45` every record the
  run reaches must fall on a step boundary (a `dt` that divides the record
  interval, the start a whole number of steps from a record), or the run is
  refused at startup.

**Choosing a step.** A step should carry a particle over less than one mesh cell,
and it should be shorter than the interval of the wind, currents and tides that
matter. The first limit is the cell width divided by the fastest speed; take a
fraction of it. A 1/6 degree cell at 40 N is about 14 km wide, a current of 1 m/s
crosses it in 4 h, so 1 h is a good start. The test is a second run with half the
step. Without it a step that is too long is easy to miss: on a 1/6 degree box with 3-hourly
wind, after 10 days, particles lay 7 km (median) from those of a run at 1 h when
the step was 1 day, and 21 km when it was 5 days; the largest distances were 210
to 250 km.

**The warning about a step over whole cells.** On the C-grid paths (NEMO `nemo_grid: cgrid`, MITgcm,
Oceananigans, ROMS, `lonlat_centre`), in 2-D and 3-D, `kelp run` and `kelp info` compare the step with the
speeds of the first record. When a particle would cross more than one cell in a step in more than 1 % of the
cells (every layer counted), a warning comes:

```text
numerics.dt: 900 s is long for this grid: in 65675 of 275910 cells (every layer counted) a particle crosses more than one whole cell in a step, up to 4.2 cells, ...  With a step of 33 to 110 s they cross no more than a tenth to a third of a cell in 99% of the cells
```

The run goes on with your `dt`. Silence does not mean that the step is good: a few fast cells (a strait, small
cells near a pole) bring no warning, and speeds that come later (a spring tide, a storm) are not seen. Vertical
motion and the speeds a module adds are not counted. A continued run does not repeat the warning. On other
meshes nothing warns.

**The layer-crossing warning of settling and swimming particles.** `buoyancy`
with prescribed speeds, `dvm`, `regulated_sinking` and, with `guard.w_max`,
`biofouling` warn when a particle can cross more than a set part (half by
default) of the thinnest layer in one step. In every step the current moves the
particle first, near the depth where the step starts, and the vertical motion of
the module follows. In a step over several layers the particle therefore misses
the change of the current over them. With `buoyancy` at prescribed speeds and
`dvm` the depth stays right. With `biofouling`, `regulated_sinking` and the
settling laws of `buoyancy` (which count such steps in the output instead of
warning) the vertical speed too follows from the water where the step starts.

The limit is often much stricter than the result needs, because it takes the
thinnest layer of the whole mesh: a thin layer at the surface, or one thin bottom
cell of a C-grid. The warning names a `dt` that satisfies it and lands on the
records; more vertical sub-steps do not help. Whether you need that `dt` shows
the run with half the step. Two examples: sinking beads ended the same at 1800 s
and at 450 s (348 alive, 34 outside, 3618 settled against 350, 32 and 3618), and
larvae with `dvm` on a grid of 75 levels were at the right depths at 900 s where
the warning asked for 10 s.

Mechanics of the time axis (auto-detection, `file_dt`, the time-averaging
midpoint shift) are in [`io_and_time.md`](io_and_time.md).

## Temporal interpolation (`numerics.temporal_interp`)

By default each tracking step uses one file snapshot (discrete mode). Set
`temporal_interp: true` to linearly blend velocity between adjacent snapshots, so
`dt` can be smaller than the file step for smoother trajectories (with `rk2`,
`rk4` or `rk45` a `dt` that puts every record on a step boundary, see above).

Linear-in-time blending caps the time order at O(dt²) regardless of RK order. To
let RK4 separate from RK2 at coarse file cadence, set
`numerics.temporal_reconstruction: pchip` (a 4-snapshot monotone cubic; with
`prefetch_size > 1`, a value ≥ 4 covers its stencil in one read). Default `linear` is byte-identical. Full treatment:
[`time_integration.md`](time_integration.md).

## The tracking window

| Set | Effect |
|-----|--------|
| `time.start_time_idx` | first file time index (default `0`) |
| `time.n_steps` | number of tracking steps (**preferred**) |
| `time.end_time_idx` | legacy: → `n_steps = end - start` (refused together with `start_date`: use `duration_days` or `n_steps`) |
| `time.start_date` + `time.duration_days` | start at an ISO datetime; `n_steps = days·86400/dt` |

`start_date` matches the raw file timestamps — for `fesom14` and with the stamp
options below, the resolved instants (a daily mean at 12:00); starting **between**
snapshots requires `temporal_interp: true` (else it raises with that suggestion).

## Direction

`mode.time_dir: 1.0` forward, `-1.0` backward. Release times (below) are offsets
from the run start, so they behave the same in both directions.

## When the file runs out (`time.on_exhausted`)

`stop` (default) halts at the file boundary; `cycle` wraps around for periodic
forcing.

## Time-averaged input (`data.time_averaging`)

Models like FESOM2 write time-averaged output (e.g. monthly means) timestamped at
the **end** of the averaging window. Set `time_averaging: mean` to shift each
timestamp to the window midpoint; `instant` for snapshots. If unset, KELP
warns and suggests a default by mesh type (FESOM2, HEALPix, and MITgcm → `mean`, FESOM-C, NEMO, Oceananigans and ROMS → `instant`; for MITgcm state files and snapshots set `instant`, for averages of Oceananigans `mean`, for averages of ROMS `instant`). `lonlat_centre` requires `time_stamp` and `time_window` instead.
Output whose stamps are not the end of the window — a mean stamped at the START of its day or
month, as stores written from GRIB with the reference time are (`healpix.md` §2), or at the CENTRE
of its window, as NEMO (XIOS), CMIP6 and ECCO v4r4 means are (`nemo/inputs_and_layouts.md` §3, `mitgcm/time_stamps.md` §3) — needs
`data.time_stamp` + `data.time_window` (e.g. `start` + `calendar_day`, or `centre` + `calendar_month`) in place of
`time_averaging`, for every mesh type: each record then sits at the centre of its window, and no
midpoint shift follows (`configuration/data.md` §5, `io_and_time/time_axis.md` §3).
`kelp run` and `kelp info` warn when `mean` meets stamps at the centre: where the time bounds of the
files show it, or, in files without bounds, where the model is known to stamp so (NEMO). The run goes
on with the records half a window early. They warn too when a record is missing (an interval more than
1.5 times the usual one): `mean` takes the window of the record after the gap from the record before
it and places it too early. Complete the files, or run the parts before and after the gap separately.
FESOM 1.4 (`mesh.type: fesom14`) is the exception: its reader resolves what time each record
represents (the window centre of a mean, from the files' time bounds or the raw output schedule, or
from `data.time_stamp` + `data.time_window`), so leave `time_averaging` unset — it is refused there
(`io_and_time/time_axis.md` §3).

## Multiple realizations (`time.num_runs`)

`num_runs` repeats tracking with the same seeds, shifting `start_time_idx` by
`run_interval` each time (ensemble over forcing windows). When `num_runs > 1`,
output files get an `_r0`, `_r1`, … suffix; a single run keeps the plain name.
Under `on_exhausted: cycle` a start past either end of the records wraps by
whole forcing periods; under `stop` a schedule whose start (index, or the
`start_date`-shifted time) leaves the records is refused before any output.

## Delayed / staggered release

Release tracers from the same place(s) at different times in one run/output file
— a pulsed or continuous source. All particles are pre-allocated and **frozen**
(status `not_released`, written as NaN gaps) until their release time. The
output records each particle's release position and release instant
(`release_lon/lat/z`, `release_time`; see [`io_and_time/output.md`](io_and_time/output.md)
§5.3). Three ways; a seed-file offset adds to either kind of pulse:

- **Repeated pulses** (config): `time.n_pulses` re-releases the whole seed set,
  `time.pulse_interval` seconds apart. With `n` seeds this makes `n × n_pulses`
  particles.
- **Pulses at calendar dates** (config): `time.release_dates` lists the dates at
  which the whole seed set is released, one pulse per date, on the calendar of
  the dataset's time axis. Each date must lie a whole number of steps after the
  start of the run (refused before any output otherwise, with the nearest valid
  instants named); `n_pulses` is the number of dates and `pulse_interval` stays
  0. Use dates when the releases follow the calendar (the first of each month,
  a spawning season); use an interval for a steady source.
- **Per-particle release time** (seed file): a 4th column `release_sec` — an
  offset in seconds from the run start — per seed line. A 5th column, the
  particle's weight, is read only by the in-run statistics with
  `statistics.weights` (`statistics/weights.md` §6.2) and ignored otherwise; with it the
  depth and `release_sec` columns must be written (0 allowed).

```yaml
time:
  n_pulses: 5            # release the seed set 5 times ...
  pulse_interval: 86400  # ... one day apart (seconds)
```

The schedule is saved in restart checkpoints. Defaults (`n_pulses: 1`,
`pulse_interval: 0`, no 4th column) are byte-identical to no delayed release.

**Maximum age.** `time.max_age_days` stops every particle a fixed time after
its own release: it moves for `N = max_age_days · 86400 / dt` steps (a whole
number, refused otherwise) and is then marked `expired` (status 5) for the rest
of the run. Its last position is written once with status 5, then the records
hold NaN like those of a particle not yet released. With beaching on, a
stranded particle expires too unless `resuspension: never`; a `LANDFAST`
particle (`modules.sea_ice`) and a `GROUNDED` iceberg (`modules.iceberg`) always expire. A long pulsed run
with a maximum age keeps only the pulses still within their age moving; the
expired ones no longer cost integrator time, but every particle keeps its row
in memory and in the output (`performance.md` §3). Monthly releases on a daily
step, each followed for 60 days, on daily snapshots stamped at 00:00:

```yaml
numerics:
  dt: 86400
time:
  start_date: "2001-01-01T00:00"
  duration_days: 150
  release_dates: ["2001-01-01", "2001-02-01", "2001-03-01"]
  max_age_days: 60
```

The dates are checked against the run's own clock, which starts at the start
record's time. Under `data.time_averaging: mean` (the default for FESOM2,
HEALPix, and MITgcm) that is the window centre, 12:00 for daily means, so in the same run on
daily means the dates must be written at 12:00 (`"2001-01-01T12:00"`); the
message of a refused date names the two nearest instants that would do.

`kelp info config.yaml` prints the resolved age and the pulse table before
anything is run: the release step of each date and, with a maximum age, the
last step in which its particles move (release step + N − 1; they are expired
from the step after). For three dates on an hourly step with a two-day age it
reads

```
  Max age:           2 d = 48 steps of 3600 s
  Release pulses:    3 at dates (release step, last step of motion):
    pulse 0  2001-01-31T00:00  step 0  last step 47
    pulse 1  2001-01-31T06:00  step 6  last step 53
    pulse 2  2001-02-01T00:00  step 24  last step 71
```

and a date or an age that the run would refuse is refused there too
(`error: time: …`, exit status 1). A pulsed release cannot be sharded through
the seed file: a shard header or `data.particle_offset` next to more than one
pulse is refused, shard 0 included (`configuration/data.md` §5).

## What the run says about its particles

`kelp run` and `kelp info` print one line about the seeds before the run:

```text
  Seeds:             500, of them 3 outside the mesh, 12 below the bed, 85 at the surface, 415 under it (5 to 380 m)
```

- **Outside the mesh:** no element contains the point (land, or beyond the edge of
  the mesh). These particles get the status `outside` and never move. A warning gives
  the number and the first row; swapped `lon lat` columns show up here.
- **Below the bed:** deeper than the mesh is at the nearest node. The particle is
  moved up to the bed (a tolerance of 1 cm); a warning gives the number, the largest
  excess and the first row. The bed of a z-level mesh is a staircase, so a seed at the
  true depth of a slope can lie some metres under it. On a sigma mesh (FESOM-C) the line
  says "deeper than the still-water depth" and gives no warning, because the sea surface
  may stand higher; on a C-grid path (NEMO `nemo_grid: cgrid`, MITgcm, Oceananigans, ROMS, `lonlat_centre`) it says "on land or below the floor", where
  the velocity is zero and a particle never moves (where the layers move with the sea surface
  the line ends with "(floor of the layers in the first record)": the floor counts from the sea surface in the first record of the run, and the warning says how many seeds lie below it only because the surface stands low then, those written at the depth at rest among them, whatever the rounding (1 cm): [nemo/moving_layers.md](nemo/moving_layers.md), [roms/layers.md](roms/layers.md) §4); in a run with physics modules
  or beaching, one on land ends as `outside` and a module brings one below the
  floor back to it or above it (`cgrid_modules.md`, `beaching.md` §6).
- **A line that is no numbers** (a header line, commas between the columns) is refused with
  the file, the line and the way out: `remove the header line or start it with #`.
- **A negative depth** is refused (`configuration/data.md` §5, `inicloud`), except when a
  run begun before this rule continues from its checkpoint: it goes on with a warning.

With pulses the line reads `500 x 12 pulses = 6000 particles`; a shard counts the seeds
of its own file. A leg that continues from a checkpoint does not compare the seeds again,
and `kelp info` skips the comparison above 2 million seeds and says so.

The next line says when the run starts, how far it can go and at which instants the
records lie; `kelp info` prints the same one:

```text
  Run:               2010-01-01 12:00:00 -> 2010-01-08 13:00:00, only 169 of 200 steps: the forcing ends at 2010-01-08 12:00:00 (time.on_exhausted: stop; cycle repeats the records); records at the centres of their windows, half an interval before the stamps (mean)
```

With a single record and `time.on_exhausted: cycle` the line ends with `the only record is held for the whole run`.
With several realizations (`time.num_runs`) there is a line for the first and one for the
last. A resumed leg (`--resume`) prints the line of the whole run, and `resume: continuing
from ... at step` where it goes on. For a run with `--temporal-interp` give `kelp info` the
same option. A step that starts on the last record is still made, so the run can end one step
after it. A forcing without calendar dates gives the instants in seconds.

At the end of every run, realization and leg one line says where the particles are, with
the reason where the run tracks it (`mode.track_failure_reason: true`, or a module that
needs it):

```text
  Particles at end:  alive 812, outside 60, settled 96, retired (ice_absent) 32
```

A run that used up its records adds a line, `Ended early: the forcing ends at ...; 169 of
200 steps made`; it still ends with exit status 0. A run that ends before the first record
is due (`numerics.output_freq` steps) leaves an output without records, and a warning says
so. Where the forcing is the reason, the usual cause is a single record, or a start near the end of the files (near their
beginning in a backward run): start elsewhere, or set `time.on_exhausted: cycle`, which
repeats the records and turns a single one into a steady flow.

A leg that stopped early adds `(after step 120 of 480)`. Every particle of the run is
counted, whatever the trajectory file keeps. When no particle is left moving after the
first step (seeds on land, no ice at the start date, all on the bed), a warning says so at
once, not after the run. It does not come where the particles can move again: stranded ones
with `numerics.beaching.resuspension` other than `never`, and stranded or settled ones in a
run with a module that can set particles moving again, such as `sea_ice` with `landfast`.

**`outside` and the coast.** Without the beaching model a particle that reaches the coast
leaves the mesh like one that drifts out through an open boundary, and both are
`outside`; the log then says so under the last line. `numerics.beaching` (`enabled:
true`) tells them apart by its `criteria`: `coastal_element` and `on_failure` strand a
particle at every edge of the mesh, at any depth, so the open boundary of a regional mesh
counts as coast too, `depth` in water shallower than `depth_min` (`beaching.md`). On a
C-grid path (NEMO `nemo_grid: cgrid`, MITgcm, Oceananigans, ROMS, `lonlat_centre`) no flow crosses a coast, so without physics modules and without beaching `outside` is the open edge
and the note is absent. `outside (beyond the grid or no data there)` (the flag `interpolation_failed` in the output) is then no error: it counts the particles that left
over an open edge of a crop when a trial point of the Runge-Kutta step crossed the edge first
(`out_of_bounds` when only the end of the step did, so add the two), and the seeds outside the mesh.
In a run with physics modules and beaching off,
wind, waves, or a horizontal diffusion kick can carry a particle onto or across land (`beaching.md` section 7), where it ends
`outside` (`OUT_OF_BOUNDS`) at its step-start position; the end of the run prints how many
particles left the water at the coast (`pushed onto or across land`, counted on C-grid meshes only) and how many started in a land cell. With `numerics.beaching`
enabled (`criteria: [on_failure]`, `beaching.md` section 6), steps that end on or cross land (in a dry cell,
over a closed border of the raster, or across a strip of land) strand as `beached` instead and are counted on the `beached`
line of the end report rather than under `outside`, while seeds that started in a land cell
stay `outside`; open edges of a regional crop stay `outside`.

On such a mesh a run without physics modules and without beaching also counts, in a line of its own, the alive
particles that `are on land or below the floor of their cell, where the velocity is zero`: seeds placed there,
and the few whose step cut a corner of the coast (`mitgcm.md` §1).

## Optional subsystems

Each is off by default and byte-identical when off. Keys and defaults are in the
README reference and [`configuration.md`](configuration.md); the mechanics are in:

- **Stochastic diffusion** (`numerics.diffusion`) — [`diffusion.md`](diffusion.md).
- **Beaching / resuspension** (`numerics.beaching`) — [`beaching.md`](beaching.md).
- **Scalar sampling** (`mode.sample_vars`, `numerics.sample_interp`) —
  [`field_sampling.md`](field_sampling.md).
- **Pole-safe rotated frame** (`mesh.rotation`, FESOM2, HEALPix, FESOM 1.4,
  NEMO C-grid, MITgcm, Oceananigans, ROMS, `lonlat_centre`) — [`coordinate_frame.md`](coordinate_frame.md). Output
  is always geographic.
- **u/v interpolation method** (`numerics.uv_interp`: `leastsq` /
  `barycentric` / `edge_leastsq`, plus `edge_leastsq_bc` coastal ghosts) —
  [`interpolation.md`](interpolation.md) §1 (the edge-neighbor method is
  §1.2).
- **Edge-walk element tracking** (`numerics.elem_search: walk` -- search once
  at release, then cross edges; bit-identical to `local`; choose `walk` on
  C-grid and unfused runs with many particles and `local` on fused runs) --
  [`localization.md`](localization.md) section 7.
- **Horizontal velocity linear in depth** (`mode.uv_vertical: linear`, 3-D
  runs on z-level meshes, on C-grids with levels (no `uv_interp` to set) and on
  FESOM-C sigma meshes, where it is linear in the sigma fraction: node-layout u/v with `uv_interp: barycentric`,
  element-layout u/v with `leastsq`, `edge_leastsq` or `barycentric` — FESOM2
  on a mesh diagnostic with `nlevels` or `zbar_e_bottom`, FESOM-C as it is;
  the output then has the global attribute `uv_vertical = "linear"`) —
  [`vertical.md`](vertical.md) §2.1.

## Output and restart

Set `data.output_path` to stream trajectories to disk (backend by extension:
`.nc` → NetCDF, `.zarr` → Zarr; empty = keep in RAM). A run without `--resume`
**replaces** an output that already exists there, the statistics store included;
`kelp run` and `kelp info` name every file it replaces. Enable periodic restart
checkpoints with `numerics.checkpoint_freq: N` (written into the same file).

```python
from kelp.writers import load_trajectories, load_restart
data    = load_trajectories("trajectories.nc")  # lon/lat/z/status (P, T), time (s), vel_*,
                                                # sampled vars, release_* (P,)
restart = load_restart("trajectories.nc")        # state, step_i, file_idx, uv_vertical, ...

import xarray as xr                             # CF trajectory file (output format 2):
ds = xr.open_dataset("trajectories.nc")         # time decodes to dates; ds.sel(time=...)
```

The file follows output format 2 (`kelp_output_format = 2`): dimensions
`trajectory` and `time`, `time` in seconds since the first forcing record with
that record's date as CF epoch and the forcing's calendar, release positions
and times per particle, velocities NaN where a particle was not alive through
the step (in a run whose modules declare `surfaced`: `vel_u`/`vel_v` also kept
for a surfaced particle, `vel_w` NaN for it). Files written by earlier engines (record dimension `obs`) stay
readable. The full layout is in [`io_and_time/output.md`](io_and_time/output.md) §5.

`numerics.output_float32: true` writes the float record variables (`lon`, `lat`,
`z`, the velocities, the sampled fields, and written record-scope float module
properties) as float32, half the space of the default float64; the run itself
computes in float64, `time`, the release variables and the restart stay float64,
and 1-D trajectory-scope module summaries stay in their declared dtype (the file
carries `output_float32 = 1`, and `kelp info`
prints a `Trajectory output: float32` line). Stored positions are then rounded to
below a metre, so keep the default for analyses of sub-metre position differences.
A resumed job must keep the precision the store was written with
([`io_and_time/output.md`](io_and_time/output.md) §5.1).

NetCDF holds a write lock while open (unreadable mid-run, and a hard-killed run
leaves it unclosed); set `numerics.output_flush_every: N` for periodic
close/append so it stays readable. Zarr is lock-free. The writer/restart
mechanics and the resume recipe are in [`io_and_time.md`](io_and_time.md).

For a long run that spans multiple compute jobs, use **`kelp run --resume --max-wall`** (next subsection), which appends to the same trajectory store and continues the same statistics store in place. The lower-level `write_restart_file(...)` function remains available for custom drivers that want separate numbered restarts and per-segment stores ([`io_and_time/restarts.md`](io_and_time/restarts.md) §6).

### Resumable runs: `--resume`, `--max-wall` and `--stop-every`

A run longer than one scheduler allocation can be split across repeated submissions of the same command:

```bash
kelp run config.yaml --resume --max-wall <budget>
# For sharded runs, align legs on a fixed global-step grid (with --max-wall as an emergency backstop):
kelp run config.yaml --resume --stop-every <N> --max-wall <budget>
```

Setting `numerics.resume: auto` (or `--resume`), `numerics.max_wall_minutes` (or `--max-wall`, accepting `<N>m`, `<N>h`, or plain minutes such as `40` or `1.5h`), or `numerics.stop_every` (or `--stop-every N`, integer `>= 1`) enables **resume mode**. With `--resume`, a job continues from the latest complete standalone checkpoint of the run — or starts at step 0 when none exists. Setting `--max-wall` or `--stop-every` alone writes the resumable layout and stops cleanly with exit `75`, but a subsequent job only continues if `--resume` (or `numerics.resume: auto`) is set; without it, a second job removes the old restart and starts fresh from step 0. Without all three keys, every run is bit-for-bit identical to a plain run. Resume mode requires `time.num_runs: 1`, `n_steps >= 1`, and at least one destination (a trajectory output path or a `statistics:` section); violations are refused before any output is written.

**Exit codes.**

| Exit code | Meaning |
|---|---|
| `0` | Run finished (step count reached, or forcing exhausted under `on_exhausted: stop`). With `--resume` (`numerics.resume: auto`), a further submission sees the completed checkpoint, prints one line and exits `0` without reading the mesh or forcing, leaving committed outputs untouched (any leftover `.tmp*` partial restart sibling may be removed). Without `--resume`, a repeat submission removes the old restart and starts fresh from step 0. |
| `75` | Scheduled `--stop-every` multiple reached, emergency wall budget reached, or `SIGTERM` received (when `--max-wall` or `--stop-every` is set); a complete checkpoint was written. Submit again with `--resume` to continue. |
| Other (`1`, `2`, …) | Failure (configuration/refusal error, bad CLI argument, or runtime error). |

KELP uses **no lock file**: ensure **one job per shard at a time** through the scheduler (for example with Slurm `--dependency=singleton` below).

**Fixed-length legs (`--stop-every N`).** When `numerics.stop_every` (CLI `--stop-every N`) is set, each job stops at the **first global step `g > start_step_i` that is a multiple of `N`** (`g % N == 0`), writes a complete standalone checkpoint, and exits `75`. All shards of a run therefore stop at the exact same global step by construction, regardless of per-shard speed differences. The natural end is unchanged: if the run reaches `n_steps` first, or if forcing is already exhausted for the next step under `on_exhausted: stop` when `g` hits the grid, the run completes normally (`restart_run_complete`, exit `0`). `--stop-every N` does not require `--max-wall` and does not alter `checkpoint_freq`. When paired with `--max-wall`, the wall budget serves only as an **emergency stop**: if `--max-wall` (or `SIGTERM`) stops a leg off the grid (`c % N != 0`), the exit line prints a warning noting that shards may be out of step and naming the next multiple `((c + 1) // N + 1) * N` where the following job realigns. `SIGTERM` always stops immediately at the next step boundary (even without `--max-wall`, via `resume.StopFlag`, cancelling any queued background read or shared-cache lock wait). `--stop-every` is an operational key (excluded from the run record and statistics compatibility record), so adding, changing, or removing it between legs preserves compatibility and bit-identical outputs. When `stop_every` is omitted, stdout and diagnostics are unchanged.

**Wall-clock budget stop rule.** The budget clock starts when the `kelp run` command starts — mesh loading, dataset opening and Numba JIT compilation are **inside** the budget. At every step boundary (except the last step of the run, which always finishes), the job checks whether to stop:

```
stop when:  elapsed + margin > budget
margin   =  max(last 20 step durations) + 1.5 × C + R + 10 s
C        =  max(checkpoint durations measured in this job),
            or max(60 s, 0.05 × budget) before the first checkpoint
R        =  max(background read durations measured in this job),
            or 0 s before the first background read (or when prefetch_background is off)
```

A budget or `--stop-every` exit follows at least one executed step (a run can still finish with zero new steps and exit `0` if forcing is already exhausted; if a budget exit occurs after fewer than 10 steps, the exit line warns that the budget is too small for the run). When a wall budget (`--max-wall` or `numerics.max_wall_minutes`) or `--stop-every` (`numerics.stop_every`) is set, `kelp run` installs a `SIGTERM` handler (`install_sigterm`) that requests an immediate stop at the next eligible step boundary (running `--resume` alone without `--max-wall` or `--stop-every` does not install the `SIGTERM` handler). On a stop the job writes a complete checkpoint at the last executed step (unless a periodic `checkpoint_freq` checkpoint just wrote it), retires the statistics base generation, closes every store and exits `75`. On disk after an exit `75`:

- the trajectory store holds exactly the `n` records through the checkpoint step, flushed and closed;
- the statistics store (when configured) holds one complete generation;
- the standalone restart file (`<store>_restart.nc` with statistics, else `<trajectory>_restart.nc`) is complete and does not carry `restart_run_complete`;
- no temporary files remain.

**What a user meets in practice.**

- **Same-run contract.** A resumed job must be the same run. Before writing any byte, KELP compares the canonical run record stored in the restart and on the trajectory store (`kelp_run_record`) and refuses any mismatch, naming the first differing key. Run-defining keys include `mode`, `mesh` (with `mesh.wet_mask_vars` entering the
record only when set), `time`, `numerics` (including `dt`, `output_freq`, `diffusion.seed`, `temporal_interp`; in a 3-D run with the `A_z` kick, `diffusion.az_dt_sub_max` records the longest sub-step in effect — `300.0` by default with `var_az`, or the explicit value when set — and is omitted otherwise), the `data.ncinput*` / `data.inicloud` / `mesh.meshpath` fingerprints (file names, sizes and mtimes), `data.particle_offset`, `n_particles`, the resolved settings (including `kelp_version`), the `modules` section when physics modules are configured (module names, versions, ids and canonical settings), and the `statistics` compatibility dict (which carries `derived.<name>.ts_convention: "teos10"` inside `outputs.statistics` only when `data.ts_convention: teos10` and `statistics.derived` is configured; in `run.data`, `data.ts_convention` is recorded as `"teos10"` only when a configured physics module reads it — such as `modules.buoyancy` with `law` — and omitted otherwise, so omitting it and setting `eos80` explicitly share one run record, and changing it without `statistics.derived` or a reading module changes no record), `trajectories` selection, trajectory format and, when set, the trajectory precision (`numerics.output_float32`, recorded as `trajectory_dtype`). Keys free to change between jobs are `numerics.resume`, `numerics.max_wall_minutes`, `numerics.stop_every`, `numerics.checkpoint_freq`, `numerics.output_flush_every`, `numerics.prefetch_size`, `numerics.prefetch_background`, `numerics.shared_fields_dir`, `numerics.shared_fields_generation`, `-v`, and the statistics keys already excluded from compatibility (e.g. `statistics.max_memory_gb`, `field_events` `pending_capacity`). Checkpoint discovery follows the restart path: without statistics that path is derived from `-o` / `data.output_path`, so changing `-o` points at a different destination with no checkpoint and starts fresh at step 0; with a `statistics:` section, the statistics destination (`statistics.output_path`, or `<trajectory stem>_stats.zarr` when omitted) controls checkpoint discovery (`<store>_restart.nc`), so if `statistics.output_path` is explicit and only `-o` changes, `--resume` still finds the existing checkpoint and refuses the missing or incompatible trajectory store — change the statistics destination as well when starting a separate run.
- **Kills and recovery.** A process kill (`SIGKILL`, scheduler timeout) with a valid checkpoint and surviving stores falls back to the previous complete checkpoint. The next `--resume` job removes any `.tmp*` restart siblings, truncates any extra trajectory records written past the checkpoint (in-place for Zarr; one-time same-directory copy-truncate for NetCDF when the file holds more records than the checkpoint — see [`io_and_time/restarts.md`](io_and_time/restarts.md) §6), and reopens the statistics store at the checkpoint's generation, removing any uncommitted or later generations and unreferenced row parts. After a node crash or filesystem loss where a store holds fewer records than the checkpoint names, or when a restart file under its final name is incomplete or disagrees with its stores, resume always refuses rather than silently skipping or overwriting.
- **One version of KELP per run.** The version is part of the comparison (`resolved.kelp_version`), so a run that KELP 1.5.0 began is not continued by a later version. Finish it with 1.5.0 or start it again.
- **Pulses at the end of forcing.** In resume mode, delayed-release activation runs after the forcing-availability check: a pulse due on a step without forcing (under `on_exhausted: stop`) is not released, so an uncut run and a run cut right before that step end with identical states.
- **Module seed columns and counters on resume.** In runs whose physics modules read extra seed-file columns (such as `modules.buoyancy` with a settling `law` and `particle.<p>.source: seed_column`), preflight still reads and validates the seed columns on every leg, but particles already released take their parameter values from the restart file rather than re-running init kernels; delayed particles released during a later leg take their values from the seed columns. Trajectory-scope module counters (such as `buoyancy_invalid_ts_steps` and `buoyancy_layer_cross_steps`) continue accumulating from their checkpointed values across resumed legs, and each leg's summary line in the run log prints the running total of the run so far.
- **Sharded runs.** Each shard has its own seed file, output path, standalone restart and statistics store, so shards resume independently with the same `--resume` command and merge afterwards with `utils/concat_trajectories.py` and `utils/concat_statistics.py --kind shards` as before. When co-resident shards share snapshots through `numerics.shared_fields_dir` in a directory on a node-local tmpfs, remember that tmpfs files count against the job's cgroup memory limit (and mapped pages can also appear in each process's RSS) with no cache-enforced size cap; if shards drift apart (for example, each stopping on its own wall budget and resuming at different steps), they map separate record windows and lose the sharing. Use `--stop-every N` (with `--max-wall` as an emergency backstop) so every shard stops at the exact same global step and resumes in step.

**Checking progress with `kelp info`.** When resume mode is configured (or with `kelp info --resume config.yaml`), `kelp info` prints a `Resume:` block showing `resume`, `max wall` and (when set) `stop every <N> step(s)`, the restart file, last checkpoint (global step, steps done, steps left), trajectory record count (and whether extra records will be truncated), statistics generation, and state (`resumable`, `run complete (exit 0 without work)`, `no checkpoint: the next run starts at step 0`, or `not resumable: <reason>`).

**Sizing `--max-wall`, `--stop-every N` and scheduler recipe.** Size `--max-wall` and `--stop-every N` from your own measured times on the target machine — startup time *before* `kelp run` starts (`T_pre`: scheduler launch, environment activation, module load), in-command startup (`T_init`: mesh load, dataset open, JIT), steady step duration (`T_step`), and checkpoint duration (`T_ckpt`). The gap between the scheduler's wall-time limit `T_alloc` and `--max-wall` only needs to cover what lies **outside** the budget clock (`T_pre` and any post-command cleanup), plus any safety headroom `T_headroom` you want for I/O jitter: `--max-wall = T_alloc - (T_pre + T_headroom)`; the internal `margin` already accounts for the next step, one background read and the final checkpoint. For `--stop-every N`, choose `N` from your own measured times so that `T_init + N * T_step + T_ckpt` fits comfortably inside `--max-wall` with headroom for the slowest shard and I/O variance (so normal legs stop on the `N` grid and `--max-wall` fires only in an emergency). Do not rely on a fixed rule of thumb — step costs, mesh sizes, checkpoint sizes and filesystem latencies vary widely.

To run a shard to completion across multiple Slurm allocations without manual resubmission, queue `K` jobs with the **same job name** and `--dependency=singleton` (per `man sbatch`, *"only one job by that name and owned by that user can be running or suspended at any point in time"*), each running the same command:

```bash
# Example: queue K serial jobs for shard 03 (replace <budget> with your sized value)
for i in $(seq 1 "$K"); do
  sbatch --job-name=kelp_s03 --dependency=singleton --time=<limit> \
    --wrap="kelp run shard03.yaml --resume --max-wall <budget>"
done
```

Once a job finishes the run (exit `0`), any remaining queued jobs for that shard start, see the complete checkpoint, print one line and exit `0` without work. As an optional safety net, you can also configure the scheduler to send `SIGTERM` before the hard limit (e.g. Slurm's `--signal`), provided the signal actually reaches the `kelp` process: per `man sbatch`, `--signal=TERM@<seconds>` signals job steps (such as `srun kelp ...`) rather than the batch shell, while `--signal=B:TERM@<seconds>` signals only the batch shell (which requires `exec kelp ...` or forwarding the signal). Because a single step longer than the grace window can still be killed, `--max-wall` remains the primary stop mechanism and `SIGTERM` is best effort.

## Big meshes

On a full global mesh, two `numerics` knobs cut the dominant I/O cost (both
default off → byte-identical for float32 stores): `velocity_float32: true`
(float32 u/v/w, half the memory of each processed snapshot) and
`prefetch_size: N` (read N snapshots per disk read). The prefetch window itself
is loaded in the on-disk dtype with every variable of the dataset at full depth,
so float32 does not shrink the window — size `N` against that raw window. To track only
a region, pre-cut it with `utils/extract_fesom_region.py`
([`utils/README.md`](../utils/README.md)). Sizing guidance:
[`performance.md`](performance.md).
