---
name: kelp-config
description: Use when a KELP YAML run configuration is written, edited, reviewed or debugged — mesh and velocity files, variable names, 2-D or 3-D, backward tracking, diffusion, beaching, sampling, the time window, release dates or a maximum age, the in-run statistics section, physics modules (buoyancy for settling or rising particles, dvm for diel vertical migration, biofouling for algal biofouling of microplastic spheres, regulated_sinking for nutrient-regulated phytoplankton sinking, sea_ice for pure or two-state sea-ice drift, windage for 10-m wind drag, stokes for wave-induced Stokes drift, oil for oil slick drift, evaporation, wave entrainment, and oil-record weathering, iceberg for icebergs that drift, melt and run aground, bgc_traits for decaying super-individual weights), auxiliary forcing streams, resumed runs — or when KELP opened the wrong file or variable, ignored a key, or failed at startup on a config value, even if the user never says config.
---

# Writing a KELP run config

The authoritative option-by-option reference is **`docs/configuration.md`** in
this repository — read it before answering detailed questions about any key
(defaults, validation, file-discovery rules). This skill is the workflow on
top of it. For the *cost* of each choice — run time, thread count, I/O, the
output-writer (Zarr vs NetCDF), and sizing recipes — see **`docs/performance.md`**.
If this config is one piece of a **big / long / multi-job experiment** (millions
of particles, a run that outlives one allocation, or a mesh needing regional
cropping), set it up with the **kelp-experiment** skill — it owns the
campaign order-of-operations and the setup pitfalls.

**Reference files (read the one a section points to):**
- [references/statistics.md](references/statistics.md) — the `statistics:` section (keys, refusals, fixed-point quanta, static fields, `sums` and drift sums (`delta_<name>`), derived scalars (`sigma2`), `field_events` (incl. `hold: home`, `log_instants`, `change_sums`), `field_excursions`, `regions`, `age_moments`, `groups` and two-pass checks, hash classes, the end record, `budget`, `along_path`, positions at ages and `seed_grid`, derived band labels, particle pairs and `pair_separation`, transports through the faces of a lon-lat grid (`face_transports`), the first line reached (`first_of_set`), runs with a maximum age, the trajectory sample, `log_properties`, particle weights, the restart in resume mode, `kelp info`, memory with background reads and the shared cache).
- [references/beaching.md](references/beaching.md) — coastal beaching criteria, rim/seed counts, revert-and-retry.
- [references/continuation.md](references/continuation.md) — continuing a finished run or moving a restart to another mesh (resuming the SAME run across jobs is `kelp run --resume`, below).

## Core principles

1. **Pin files explicitly.** The house preference for this project: a config
   should state outright which files will be opened, not rely on directory
   discovery. Use `data.ncinput` + `ncinput_v` + `ncinput_w` pointing at
   concrete files. FESOM2 directory mode (`ncinput: some/dir/`) silently
   takes the *first* lexicographically-sorted `u*`/`v*`/`w*`/`ssh*` match and
   merges every other readable NetCDF/Zarr in the directory — prefix globs
   mean `velocity.nc` matches `v*` and `wind.nc` matches `w*`. The directory is
   the right input in two cases: the multi-year FESOM2 layout `<var>.fesom.<YYYY>.nc`
   read by EXACT names (`mode.var_u`/`var_v`/… set; `kelp-run`, "Multi-year FESOM2
   output"), and `sample_vars` from per-variable files (temp/salt) — then warn to keep
   the directory clean. The prefix-glob risk applies to every other directory.
2. **There is no typo protection.** Unknown or misspelled keys (including
   wrong case, e.g. `Fdrift2d`) are silently dropped and the default is used.
   After writing a config, re-check every key against `docs/configuration.md`.
3. **Make the implicit explicit.** Always say where the time stamps sit. Stamps at the window END (or
   snapshots): set `data.time_averaging`. Stamps at the window START, or any convention that is not the
   window end, on any reader: set `data.time_stamp` + `data.time_window` INSTEAD of `time_averaging`
   (refused next to them) — e.g. daily means stamped 00:00 of their own day: `time_stamp: start`,
   `time_window: calendar_day`; HEALPix stores written from GRIB by a polytope/earthkit download stamp
   the start, gribscan-indexed ones the end (`docs/healpix.md` §2); `mean` would place start-stamped
   records a whole window early, silently. `mesh.type: fesom14` refuses `time_averaging`: its reader
   resolves what time each record represents from the files (time bounds, the raw writer's schedule,
   or `data.time_stamp` + `data.time_window`), so leave it unset there. FESOM2
   output is time-averaged at EVERY cadence, daily included: write
   `time_averaging: mean` (its timestamps are the window END). MITgcm
   diagnostics averages are end-stamped too (`time_averaging: mean` is the
   default with a warning; use `instant` for state files and snapshots; skill
   `kelp-mitgcm`). `instant` is for
   true snapshot archives only (FESOM-C); if you cannot prove the file holds
   snapshots, write `mean`. Omitting it only produces a guess and a warning. Prefer
   explicit `numerics.dt` and `mode.var_u/var_v/var_w` when the
   dataset uses non-default names; FESOM2 and FESOM-C 3-D runs refuse to start
   (before any output and in `kelp info`) when their vertical velocity is not
   found, and FESOM-C refuses `w_cart` before any output as well. A HEALPix 3-D run without w
   is refused at its start (and by `kelp info`); for a store that has none (ICON in
   the DestinE stores) reconstruct one with `utils/reconstruct_w_healpix.py` and set
   `data.ncinput_w` to its output (`docs/w_reconstruction.md` §6). **But do not declare an
   optional variable the store lacks**: setting `var_eta: ssh` against a
   z-level store without ssh turns an optional input into a hard dependency
   (startup error), while leaving it unset gives eta = 0, which z-level
   advection ignores.
4. **Configs are build artefacts.** For any campaign (a sweep, a chain, more
   than two configs) write a generator script and regenerate; never hand-edit
   a generated YAML or overwrite an old run's config — a protocol change is a
   new run tag. **Validate every generated config with `load_config` before
   `sbatch`** and assert the resolved fields equal the intended matrix (a
   dropped key silently becomes its default — 16 identical runs that look
   fine); a parse error must never be discovered by SLURM. Use absolute paths
   in generated configs, and write floats with a dot AND a signed exponent
   (`1.0e-5`, `100.0`) — PyYAML reads `1e-5` as a STRING, so a numeric sweep
   axis can arrive as text; assert the resolved types, not only the values.

## Workflow

1. **Interview / inspect.** Establish: model family (FESOM2 → z-levels,
   FESOM 1.4 → `mesh.type: fesom14`, z-levels, u/v/w on the levels — start from
   `examples/config_fesom14_levelwise.yaml`; FESOM-C → sigma; NEMO → skill
   `kelp-nemo`; MITgcm → `mesh.type: mitgcm`, skill `kelp-mitgcm`), 2D or 3D, forward or backward, mesh path, velocity
   file(s), particle seed file, run length, output destination. If the data
   is on disk, look at it (`ncdump -h`, `ds.data_vars`) instead of guessing
   variable names and time cadence.
2. **Draft the config** from the template below. All five sections must be
   present; an intentionally empty one must be written `section: {}` (a bare
   `section:` crashes). Relative paths resolve relative to the *config file's
   directory*, not the working directory.
3. **Choose the time regime deliberately.**
   - Discrete mode (`temporal_interp: false`): one file snapshot per step;
     set `dt` equal to the file step (or omit `dt` for auto-detect).
   - Sub-stepping (`temporal_interp: true`): `dt` < file step, velocity
     interpolated linearly between snapshots. With `rk2`/`rk4`/`rk45`, `dt` must
     put every record the run reaches on the step grid — a whole number of steps
     from the start (3600 → 1800, 1200, 900, 720,
     600 s; monthly means stamped at window centres → a divisor of 12 h, not
     1 day; a `start_date` between records a whole number of steps before the
     next one); any other `dt` is refused at startup. `euler` is not checked.
   - `n_steps` counts *integration* steps (dt-sized), not file records.
   - Short forcing + long run → `on_exhausted: cycle`. For monthly or yearly
     means set `temporal_interp: true` and, on a mesh type other than
     `fesom14`, `data.time_stamp` + `data.time_window`, so that the period is
     the sum of the windows (365 d for twelve months, not 364.5); snapshots
     (`time_stamp: instant`) on calendar months or years cannot cycle on any
     reader.
4. **Check cross-key constraints** (full list in `docs/configuration.md`):
   - `var_u: unod`/`vnod` (node-layout velocities), HEALPix and the NEMO T-point
     path require `numerics.uv_interp: barycentric` — `leastsq`/`edge_leastsq` fail at
     startup (element-centre math); NEMO `nemo_grid: cgrid` (skill `kelp-nemo`) and
     `mesh.type: mitgcm` (skill `kelp-mitgcm`) set `uv_interp: side` themselves. FESOM-C `u2d`/`v2d` and FESOM2 `u`/`v` are
     ELEMENT layout: keep `leastsq` (default, fused); decide from the variable's
     dimension (`elem` vs `nod2`), never from the name.
   - 3-D horizontal diffusion: only `scheme: uniform` works; `em`/`m1` raise (on
     side-velocity meshes such as NEMO `cgrid` and MITgcm, `kh_zonal` and
     `kh_meridional` must be equal in 3-D, `nemo_partial_cells` must be
     `shrunk`, and kicks into land or below the bed are rejected; vertical `A_z`
     mixing, next bullet, is separate and supported).
   - Vertical mixing = `diffusion.az_enabled: true` + `az_const` (m^2/s; or
     `var_az` on FESOM2 z-levels and NEMO `cgrid` 3-D W points, naming the
     `grid_W` file in `data.ncinput_scalars` for NEMO): 3-D only, requires
     `enabled: true`, rejected with `em`/`m1`; `az_const: 0` with no `var_az` is
     silently dormant; MITgcm supports `az_const` only (`var_az` is refused).
   - `em`/`m1` + `rk2`/`rk4` requires explicit `composition: split_rk`.
   - `em`/`m1` + `euler` (auto-`combined`) requires `uv_interp: leastsq` —
     `barycentric`/`edge_leastsq` fail at startup, before the writer.
   - `elem_search: walk` + `uv_interp: leastsq` warns once (the fused
     leastsq kernels keep their own search) — the walk pays off with
     `barycentric`/`edge_leastsq` on 2-D element layout; on 3-D node-layout
     `rk2` it DISABLES the fused kernel — keep `local` there.
   - 3-D node-layout + `rk2`: set `w_interp: barycentric` (or `nearest`)
     explicitly — the default `leastsq` silently takes the slow unfused path.
   - 3-D file whose vertical velocity has no `positive` attribute: write
     `mode.w_positive` explicitly, with the regional-mean number that decided it in a
     comment (equatorial upwelling; see `kelp-run` step 4).
   - `mode.uv_vertical: linear` (u/v linear in depth instead of constant per layer): 3-D with `euler`/`rk2`/`rk4`;
     node u/v need `uv_interp: barycentric`, element u/v `leastsq`/`edge_leastsq`/`barycentric`; FESOM2 element u/v
     need `meshpath` = the `fesom.mesh.diag.nc` FILE (its `nlevels`/`zbar_e_bottom`; a mesh directory loads the
     ASCII mesh and is refused); `fesom14` refuses `linear` — leave the key unset there (its u/v are always linear on the levels). Assert it in
     `validate.py`; after a run the output attribute `uv_vertical = "linear"` proves it. Rules:
     `docs/configuration.md` (`uv_vertical` row, §10 item 5).
   - `max_levels` is a RAM lever that inserts an artificial bottom; a depth
     study keeps it `null` (full column).
   - Multi-year exact layout works for `.zarr` stores too (the tail must be
     exactly `<YYYY>.nc` or `<YYYY>.zarr`); anything else falls back to the
     first-sorted prefix glob silently.
   - **A continuation, or a restart moved to another mesh** (crop ↔ full): anchors, frames,
     provenance and the input cost — [references/continuation.md](references/continuation.md).
   - `beaching.use_eta: true` requires an ssh/eta/zos variable in the data.
   - **Pulsed release window — computed and ASSERTED, never eyeballed:**
     `n_steps = ((n_pulses − 1) · pulse_interval + drift_after_the_LAST_pulse) / dt`.
     `drift_after_the_LAST_pulse` = the tracking length of ONE realisation ("30 days
     per realisation" → 30 d), NOT the run length minus the release span. Worked:
     10 pulses / 3600 s / 30 d / dt 600 → last pulse at step 54, 4,320 steps of
     drift after it, `n_steps = 4,374` (4,320 alone is one realisation's drift,
     not the run). Paste into `validate.py` (`DRIFT_S = 30 * 86400`; `FILE_DT` = the
     record spacing in s; `START_IDX` = `c.time.start_time_idx`, or the record a
     `start_date` resolves to):
     ```python
     import math
     exp = ((c.time.n_pulses - 1) * c.time.pulse_interval + DRIFT_S) / c.numerics.dt
     assert c.time.n_steps == int(exp), (c.time.n_steps, exp)
     # forcing spans it: n_steps counts dt-steps, not records
     need = (math.ceil(c.time.n_steps * c.numerics.dt / FILE_DT) + 1   # interpolated: the span + the closing bracket record
             if c.numerics.temporal_interp else c.time.n_steps)        # discrete: one record per step
     if c.mode.time_dir > 0:
         assert n_file_records >= START_IDX + need, (n_file_records, START_IDX, need)
     else:                                     # backward: the records BEFORE the start
         assert START_IDX + 1 >= need, (START_IDX, need)
     ```
     With `time.release_dates` the last pulse starts at the last date: replace
     `(c.time.n_pulses - 1) * c.time.pulse_interval` by the seconds from the run start
     to the last date (`kelp info` prints its release step `k_last`; then
     `exp = k_last + DRIFT_S / c.numerics.dt`). With `time.max_age_days` set
     `DRIFT_S = c.time.max_age_days * 86400`: every particle moves exactly that long,
     so steps beyond the last release plus the maximum age move no particle.
   - `start_date` must hit a file timestamp exactly unless
     `temporal_interp: true`; with `time_averaging: mean` give the raw
     end-of-window timestamp from the file, not the midpoint; with
     `data.time_stamp`/`time_window` (and for `fesom14`) give the RESOLVED
     instant, the window centre of a mean (a daily mean at 12:00 — `kelp info`
     prints the first and last one).
   - `checkpoint_freq` does nothing without a destination (`data.output_path`, or a
     `statistics:` section). It only ever keeps the **latest** checkpoint. A run too long
     for one compute job's wall clock runs as repeated jobs of the same command,
     `kelp run config.yaml --resume --max-wall <budget>` (config keys `numerics.resume: auto`,
     `max_wall_minutes`; with several shards in one job also `--stop-every N` /
     `numerics.stop_every`): each job stops at a step boundary before its budget with a
     complete checkpoint and exit status **75**, the next job continues the same trajectory
     and statistics stores, and a job after the end exits 0 without work. Any one of the
     three keys turns on resume mode: checkpoints then go only to the standalone restart
     (`<statistics store>_restart.nc`, else `<trajectory>_restart.nc`), a stop writes one even
     with `checkpoint_freq: 0`, and `time.num_runs > 1` or a run with no output is refused.
     A job without `--resume` / `resume: auto` starts again at step 0. A resumed job refuses
     any change of a run-defining key (mesh, input files by size and modification time,
     `dt`, `n_steps`, the kelp version, the statistics definitions); free to change between
     jobs: `resume`, `max_wall_minutes`, `stop_every`, `checkpoint_freq`, `output_flush_every`,
     `prefetch_size`, `prefetch_background` and the shared-cache keys. `kelp info --resume
     config.yaml` prints the checkpoint and the steps left. A custom driver with numbered
     kept restarts and per-chunk segments (`write_restart_file`) stays for chains that need
     them (kelp-experiment). Rules: `docs/running.md` ("Resumable runs"), `docs/io_and_time/restarts.md` §6.
5. **Verify, don't assume — and never launch.** `load_config` and `kelp info`
   are free (the mesh loads, the data open as in a run -- `ncinput_v`/`ncinput_w`
   and `ncinput_scalars` for HEALPix, NEMO `cgrid`, and MITgcm included, listing
   `Separate stores:` or `Separate files:`, and `check_az_source` validating
   `var_az` -- and the time range prints). `kelp run` — a smoke run included — and
   `sbatch` spend compute and need the user's explicit yes: PROPOSE the smoke
   run (`n_steps: 5`, `-v`; read the startup lines for the resolved dt, file
   step, time-averaging shift, diffusion composition, files used) in your
   handback, do not execute it. The handback ends with the literal line
   `Launch gate: nothing was run; say "yes" to run the smoke test.`

## Template (explicit-files style)

```yaml
mode:
  Fdrift2D: true          # 3D: Fdrift2D: false, Fdrift3D: true
  time_dir: 1.0           # -1.0 = backward
  # var_u: u              # set when the dataset uses non-default names
  # var_v: v
  # var_w: w              # 3D: FESOM2 (w/wo/wvel) and FESOM-C (w) refuse missing W before any output and in kelp info
  w_positive: auto        # 3-D, file without a `positive` attribute: replace auto by up/down from the kelp-run step-4 sign check (w_sign.py); command.sh refuses auto
  # var_eta: ssh          # ONLY if the store has it: declaring it makes it required
  # max_levels: null      # 3D: null = full column; N inserts an artificial bottom at interface N
  track_failure_reason: true  # per-particle cause of death (crop edge vs interpolation failure); cheap
  # sample_vars: [temp, salt]   # node-based scalars sampled along tracks

numerics:
  dt: 3600.0              # seconds; omit for auto-detect from the file
  integrator: rk2         # euler / rk2 / rk4
  prefetch_size: 8        # >= 2 keeps reads overlapped on multi-year / 3-D input; pchip needs >= 4; shared_fields_dir forces 1
  # prefetch_background: 1  # read the next record (window) on a helper thread while steps run: for io= spikes on read steps; +1 resident snapshot per depth step; bit-identical
  output_freq: 1           # record every N steps
  # STORAGE = n_steps / output_freq × n_seeds × n_pulses × 66 B = <TBD> GB vs QUOTA <TBD> GB  ← compute it HERE; raise output_freq ONLY if the brief leaves the cadence free — a cadence the brief fixes is never coarsened silently: put both numbers in the launch gate for the owner; no key drops vel_* (strip in post-processing)
  # output_float32: false  # true: lon/lat/z, vel_* and sampled fields written in float32 (4 B less per variable and record; rounding at most 0.85 m in lon beyond ±128°, 0.42 m in lat beyond ±64°, 0.24 mm in z at 4-8 km); the run, restarts and statistics stay float64
  temporal_interp: false  # false = DISCRETE: one step per file record, dt MUST equal the file step and n_steps counts RECORDS; true → dt may be smaller than the file step
  checkpoint_freq: 100    # > 0 when the run may outlive its job or is costly to repeat (needs data.output_path); a run of minutes may keep 0 = off
  # resume: auto           # with max_wall_minutes (or CLI --resume --max-wall 55m): a run longer than one job, exit 75 = continue
  # max_wall_minutes: 55.0 # the job's budget in minutes, sized from your own probe (docs/running.md)
  # stop_every: 2000       # several shards in one job: stop all at the same global step (multiples of N)
  # uv_interp: leastsq       # leastsq (element-layout) / barycentric (node-layout) / edge_leastsq (element + edge neighbors, FESOM-style) / side (auto for C-grid)
  # w_interp: leastsq        # 3D node-layout + rk2: set barycentric/nearest explicitly to engage the fused 3-D kernel
  # edge_leastsq_bc: freeslip # edge_leastsq coastal ghosts: freeslip / noslip
  # elem_search: local       # walk = track the containing element across edges (identical results, faster; pair with barycentric/edge_leastsq)
  # periodic_lon: [0.0, 10.0] # idealized channels ONLY: post-step fold into the window; the MESH must carry a ghost band past the window (fold adds no seam connectivity); window strictly inside (-180,180); rejects mesh.rotation; periodic_lat likewise for doubly-periodic boxes
  # output_flush_every: 0  # NetCDF only: buffer N records then close/reopen so the file is readable MID-RUN (0 = held open until close; .zarr is already lock-free)
  # big-mesh I/O (default off = byte-identical; halve memory + bulk-read):
  velocity_float32: false  # a MEMORY knob only — the step is 15–20 % SLOWER; never set it to make a run faster
  # NOTE mesh.rotation + diffusion: use ISOTROPIC Kh (kh_zonal == kh_meridional; equal fields for em/m1) — an unequal pair is applied along the ROTATED axes and the run warns (docs/coordinate_frame.md §3). Spatially-varying-but-isotropic Kh is fine.
  # EXAMPLE ONLY (add Kh only when the task asks for horizontal spreading; vertical mixing alone = kh 0.0):
  # diffusion: {enabled: true, scheme: uniform, kh_zonal: 100.0,
  #             kh_meridional: 100.0, seed: 42}

mesh:
  type: fesom2            # fesom2 / fesom14 / fesomc / healpix / nemo / mitgcm
  meshpath: path/to/fesom.mesh.diag.nc
  # wet_mask_vars: [uo, vo] # healpix only: build the wet mask from record 0 of meshpath (required for pure sea-ice HEALPix runs)
  # rotation: fesom2      # default when the release or the expected drift reaches poleward of 60 °N/S (FESOM2/HEALPix): the lon/lat metric degenerates near the pole; output stays geographic
  # grid_hash_cell_size: 0.5   # speed only: nodes per nearest-node hash window — pick with utils/check_grid_hash_cell.py
  # exact_nearest: true        # default true (exact anchor for any cell); false + grid_hash_cell_rule: legacy = pre-2026-09-14 anchors bit for bit

data:
  ncinput:    path/to/u.fesom.1958.nc     # pin files explicitly
  ncinput_v:  path/to/v.fesom.1958.nc
  # ncinput_w: path/to/w.fesom.1958.nc    # 3D only
  # HEALPix: ncinput = u's store; ncinput_v / ncinput_w = the ONE store holding v / w (same time axis and cells; a list is refused)
  # ncinput_w: path/to/w.zarr              # HEALPix 3-D: e.g. utils/reconstruct_w_healpix.py output for a store without w
  # ncinput_scalars: path/to/ts.zarr       # HEALPix, NEMO cgrid, and MITgcm: separate store(s)/file(s)/glob(s) for sample_vars, statistics.variables, module primary scalars, HEALPix dry_mask_var, and NEMO cgrid grid_W files for diffusion.var_az
  inicloud:   particles.dat                # lon lat [depth] [release_sec] [weight] [cluster] [extra >= 7 for modules]   (weight: static statistics.weights, or optional start weight for modules.bgc_traits / modules.oil; cluster: statistics.pairs; extra: e.g. modules.buoyancy / modules.windage seed_column)
  output_path: trajectories.zarr           # .zarr or .nc; empty = in-memory
  time_averaging: mean    # ALWAYS set: mean (averages stamped at the window END) / instant (snapshots) — stamps at the window START: time_stamp: start + time_window: calendar_day instead; fesom14: leave unset (refused)
  # aux_streams: ...      # optional auxiliary forcing streams (cf_latlon / fesom2 / healpix) for physics modules; docs/aux_streams.md
  # ts_convention: eos80  # eos80 (default: potential T + practical S: FESOM2, FESOM 1.4, FESOM-C, NEMO ln_eos80, MITgcm) or teos10 (CT + SA: NEMO ln_teos10, MITgcm TEOS-10); read by statistics.derived and by modules declaring reads_ts_convention() (e.g. modules.buoyancy with law, modules.biofouling); set from the model run's namelist

time:
  start_date: "2005-01-01"   # temporal_interp: the run starts at this instant; discrete: must equal a RAW file timestamp (list them: `ncdump -t -v time FILE`; `kelp info` shows only the first and last) — with time_stamp/time_window (and fesom14) a RESOLVED one (window centre, e.g. 12:00)
  # start_time_idx: 0     # alternative ONLY when you have read the index off the file's time axis; a multi-year directory starts at its FIRST year — index 0 is NOT your date
  n_steps: 720
  on_exhausted: stop      # cycle = wrap around (periodic forcing)
  num_runs: 1
  # n_pulses: 5           # delayed release: re-release the seed set 5 times ...
  # pulse_interval: 86400 #   ... pulse_interval seconds apart (total = seeds*n_pulses)
  # release_dates: ["2005-01-01T12:00", "2005-03-01T12:00"]   # OR one pulse per calendar instant (no n_pulses / pulse_interval)
  # max_age_days: 30      # stop each particle 30 d after its own release (status 5 expired); a whole number of steps of dt
```

Delayed/staggered release (one place, many times → a pulsed source): set
`time.n_pulses` (>1) + `time.pulse_interval` (seconds) to re-release the whole
seed set as timed pulses, and/or give each seed an individual birth time via an
optional 4th `inicloud` column `release_sec` (offset in seconds from the run
start). The two add up; `n_pulses=1` + no column = off (byte-identical). Frozen
particles are written as NaN with status `not_released` until they activate.
Size the window: `n_steps · dt` must cover the LAST release time plus the drift
you want after it, or late pulses never activate (the run warns).

**Release dates** (`time.release_dates: [ISO, ...]`): one pulse of the whole seed
set per calendar instant, in place of a fixed interval. Quote the dates
(`"2005-03-01T12:00"`); unquoted YAML dates are read too. `n_pulses` becomes the
number of dates, so leave `n_pulses` and `pulse_interval` unset: the config refuses
`release_dates` next to `n_pulses > 1`, next to any `pulse_interval` other than 0,
and next to `num_runs > 1`. Each date is an instant on the dataset's own calendar
(`noleap`, `360_day`, ...; a time axis without a calendar epoch is refused), strictly
ordered along the run direction (decreasing in a backward run), inside the run window
(steps `0 .. n_steps − 1`), and a whole number of steps of `dt` from the run start
`T_g0`. `T_g0` is the `start_date` instant with `temporal_interp: true`, else the time
of the start record, which under `time_averaging: mean` is the window centre: daily
means start at 12:00, so midnight dates are refused at `dt` = 1 d. A date off the
step grid is refused before any output, and the message names the two nearest valid
instants. The 4th seed column still adds its offset to every pulse. The dates are
stamped as the output attribute `release_dates`.

**Maximum age** (`time.max_age_days`, default `null` = off): each particle stops
moving `max_age_days` after its OWN release and gets status 5 `expired`, which no
later step undoes. The value must be a whole number of steps of `dt` (at least one),
else the run is refused with the two nearest valid values. A particle moves exactly
`N = max_age_days · 86400 / dt` steps and is still alive at age `N` (a record at
that age shows it alive); the first later record shows status 5 at the final
position with NaN velocities and samples, and every record after that has NaN
positions. A beached particle expires too when
`beaching.resuspension` is not `never`, and a `LANDFAST` particle of
`modules.sea_ice` always expires; a particle that left the domain stays
`outside`. A recommendation, not a rule: use the key when a long pulsed release
needs only a fixed follow-up per pulse (e.g. 365 d per pulse over a decade), since
expired particles leave the integration kernels; they still hold memory and output
rows, so the key does not shrink a run's memory. A resume needs the same
`max_age_days` and `dt` as the run that wrote the restart; any other value, or the
key added or removed, is refused. A pulsed release (`n_pulses > 1`, or more than one
release date) is refused with any shard header or `data.particle_offset`, offset 0
included: run it unsharded. `kelp info config.yaml` prints the resolved maximum age
in days and steps and the pulse table (release step and last step of motion per
pulse), and refuses an off-grid date or age the same way the run does: check it
before launching. Rules: `docs/configuration.md` (`max_age_days`, `release_dates`).

## In-run statistics (`statistics:`)

An optional sixth section, `statistics:`, accumulates ensemble diagnostics at
every step without writing every trajectory: presence maps (`counts`),
strandings (`failures`), section and depth-horizon crossings (`crossings`,
`horizon_crossings`), positions at fixed ages (`snapshots`), binned means,
covariances and EKE (`sums`, also of the change over each step with
`delta_<name>`), static-field level-set crossings with holds, their instants,
property changes and the home rule (`field_events`), the durations and largest
offsets of excursions beyond a level (`field_excursions`), labelled-region
entries, exits and stays (`regions`),
displacement, cross-field, velocity and Davis moments by age (`age_moments`),
particle counts by status over time (`budget`), per-particle path length,
extrema, exposure and surface contact (`along_path`), per-particle positions at
ages (`snapshots` with `per_particle`), relative dispersion, FSLE and exit
times of particle pairs (`pair_separation` with `pairs`), signed crossings of the
faces of a lon-lat grid for transports and streamfunctions (`face_transports`), the
first of several section lines each particle reaches (`crossings` with
`first_of_set`), plus sampled event
properties (`log_properties`), particle `weights`, two-pass particle `groups`
(`by: group`), hash `classes` for a sampling error (`by: class`), the
per-particle `end_record`, band or side labels computed from a signed field
without a raster (`labels` with `derived`), derived scalars such as TEOS-10
`sigma2` (`statistics.derived`), and a hash `sample` of the written
trajectories. In a run with `time.max_age_days` every item counts `expired` as
an end state of its own. Unlike the other
five sections it refuses every unknown key, wrong type and explicit `null` at
load.

```yaml
statistics:
  trajectories: {sample: 0.02, seed: 1}  # all (default) | none | {every_nth: N} | {sample: p, seed: s}
  grids:
    box_grid: {lonlat: {lon: [-40.0, 0.0, 0.25], lat: [50.0, 70.0, 0.25]}}   # cell EDGES
  items:
    - name: presence
      type: counts
      by: [cell]
      grid: box_grid
```

- **Store and restart:** output goes to `<trajectory stem>_stats.zarr` (set
  `statistics.output_path`, ending in `.zarr`, with `trajectories: none`); with
  `checkpoint_freq > 0`, and always in resume mode, the standalone restart
  `<store without .zarr>_restart.nc` lies beside it (`kelp run --resume` finds it from the
  statistics destination, so change that too when you start a separate run). Check bins, quanta, inputs and ages with `kelp info config.yaml`
  before launching; the run refuses peak statistics memory above
  `statistics.max_memory_gb` (8 GiB by default).
- **Read [references/statistics.md](references/statistics.md)** whenever you
  write or review a `statistics:` section — it holds the key rules, refusals,
  fixed-point quanta (`sums` scalars and `age_moments` `across`/`along` fields),
  `field_events` holds (`hold: home`, `log_instants`, `change_sums`) and
  `pending_capacity`, `field_excursions`, `delta_<name>` and `statistics.derived`,
  closing a run's open state with `time.max_age_days`, `regions`, `age_moments`,
  `groups` and two-pass verification, `classes`, `end_record`, `budget`,
  `along_path`, positions at ages with `seed_grid` and the seed order it needs,
  `face_transports` (the lon-lat grid, faces, vertical axis) and `first_of_set`,
  the trajectory sample, `log_properties`, particle weights, and
  `kelp info` / memory sizing (authoritative schema: `docs/configuration/statistics_section.md`
  §7; reading guide: `docs/statistics.md`; template:
  `examples/config_statistics.yaml`).

## Physics modules (`modules:`)

An optional `modules:` section configures physics modules; unlike the five core
sections it refuses unknown module names, unknown keys, and invalid values at
load. This version ships ten built-in modules. For 3-D vertical motion
(`mode.Fdrift3D: true` on FESOM2, FESOM 1.4, HEALPix, and side-velocity
z-level meshes such as NEMO `cgrid`, or — for prescribed-speed `buoyancy` and
`dvm` — FESOM-C sigma; refused in 2-D and with `rk45`), **`buoyancy`** (settling or rising
particles: prescribed `w_sink` or nine seawater drag laws; a settling `law:`
requires 3-D z-levels and refuses FESOM-C sigma) and **`dvm`** (diel vertical
migration) write `velocity.vertical` and may run together in the same
configuration (their vertical speeds sum inside each column sub-step). By
contrast, **`biofouling`** (algal biofouling of microplastic spheres, 3-D
z-level forward runs only) and **`regulated_sinking`** (nutrient-regulated
phytoplankton sinking, 3-D z-level forward runs only) are exclusive writers of
`velocity.vertical`: each sets the whole vertical velocity from its own
biofilm or nitrate state and is refused alongside `buoyancy`, `dvm`, `oil`,
and the other. For sea ice and horizontal surface drift, **`sea_ice`** runs
pure 2-D sea-ice drift (FESOM2 node meshes or HEALPix dual meshes with
horizontal diffusion off) or two-state ocean+ice switching (2-D or 3-D z-level
with a `data.aux_streams` ice stream and optional horizontal diffusion), and
**`windage`** (10-m wind drag) and **`stokes`** (wave-induced Stokes drift),
for 2-D or 3-D z-level runs on FESOM2 or HEALPix dual meshes and 2-D runs on
side-velocity meshes (such as NEMO `cgrid`), read
`data.aux_streams` (`velocity_add` scope, `docs/aux_streams.md` §9) and may
run together or alongside `buoyancy`, `dvm`, `biofouling`,
`regulated_sinking`, and `sea_ice` (`mode: two_state`; refused with
`mode: pure`). **`bgc_traits`** (super-individual weight `bgc_n` decaying
exponentially by mortality, in 2-D or 3-D) combines with the other modules
except `oil` and pairs with dynamic `statistics.weights`. **`oil`** (surface
oil slicks with evaporation, integer-quanta mass budgets, slick wind drag,
optional per-stage sea-ice drift ramp, 3-D breaking-wave entrainment and
droplet rise, and optional `adios_db`-schema oil-record weathering and
emulsification; combines with `stokes` (`source: waves`),
refuses `bgc_traits`, `buoyancy`, `dvm`, `windage`, `sea_ice`, `biofouling`,
`regulated_sinking`, `iceberg`, and `stokes` with `wind_fraction`). **`iceberg`**
(version `"1"`, icebergs of any size: drift, melt, capsize, grounding, breakup; 2-D or 3-D, forward, on
FESOM2 or HEALPix dual meshes; no diffusion, no other module).

```yaml
modules:
  buoyancy:
    w_sink:                     # prescribed speed OR use law: below (mutually exclusive)
      source: constant          # constant {value} | seed_column {column >= 7} | uniform {low, high} | normal {mean, sd} | lognormal {median, sigma_ln}
      value: 1.0e-3             # m/s, positive down (negative rises); write decimals with dot + exponent
    # law: waldschlager2019_symmetric   # settling law (3-D z-level only; mutually exclusive with w_sink and reentrain)
    # temp_var: temp                    # with salt_var (kelvin/Celsius units required), OR fixed_water: {temp, salt}
    # salt_var: salt
    # particle:                         # constant {value} or seed_column {column >= 7}; axes a >= b >= c > 0, rho_p > 0, plus law-specific keys
    #   a: {source: constant, value: 2.0e-3}
    #   b: {source: constant, value: 1.0e-4}
    #   c: {source: seed_column, column: 7}
    #   rho_p: {source: constant, value: 1380.0}
    #   is_fibre: {source: constant, value: 1}
    surface_outcome: clamp_alive  # required: clamp_alive | to_surfaced (needs z_levels[0] == 0)
    bed_outcome: to_settled       # required: clamp_alive | to_settled | to_retired
    # reentrain:                  # optional (null = off); needs surface_outcome: to_surfaced, forward only
    #   tau: 3600.0               # finite s > 0; keep |dt| << tau to limit residence bias
    #   depth: [2.0, 3.2]         # [d1, d2] in m below surface, 0 <= d1 < d2 (clipped to end-of-step column)
    guard:
      layer_fraction: 0.5         # optional c_w in (0, 1], default 0.5
    # seed: 7                     # optional integer in [0, 2**64); defaults to numerics.diffusion.seed
  dvm:
    rule: solar_switch            # solar_switch (default) | isolume | fixed_band
    w_down: 0.01                  # m/s in [1.0e-5, 0.3]; w_up defaults to w_down if omitted
    w_up: 0.01
    day_band: [100.0, 150.0]      # solar_switch: [z_t, z_b] in m, 0 <= z_t <= z_b (shallower day_band = reverse migration)
    night_band: [0.0, 30.0]       # solar_switch
    h_c: 0.0                      # solar_switch: switch elevation in [-18.0, 10.0] deg (default 0.0; -6/-12 for polar twilight)
    # write_phase: false          # solar_switch only: write uint8 dvm_phase per record (0 night, 1 day; restart=False)
    # band: [50.0, 80.0]          # fixed_band only (no dt_switch, no h_c)
    # i_pref: 5.0e-3              # isolume: > 0, same units as light.i_zen (solar) or light.units (swr/par0)
    # light: {source: solar, i_zen: 1.0, i_s: 1.0e-6}                    # isolume: solar | swr {stream, units: W m-2, f_par} | par0 {stream, units}
    # attenuation: {kind: constant, k_c: 0.04}                            # isolume: constant {k_c in [0.02, 2.0]} | chl {stream, k_w, a_chl}
    # deadband: 0.0               # isolume: >= 0 m
    # z_min: 0.0                  # isolume: >= 0 m
    # z_max: null                 # isolume: null (local bed) or >= z_min m
    dt_switch: 600.0              # solar_switch and isolume only: >= 1.0 s (default 600.0)
  # sea_ice:                      # mode: pure (2-D) or two_state (2-D / 3-D z-level, fesom2 or healpix dual)
  #   mode: pure                  # pure (default) | two_state
  #   conc_var: a_ice             # mode: pure: concentration variable (e.g. a_ice, avg_siconc)
  #   conc_units: "1"             # mode: pure: "1" | "%", only where the files hold no ice at all (ice stream: conc: {name: a_ice, units: "1"})
  #   conc_floor: 0.01            # stencil mask floor (fraction of 1)
  #   conc_min: 0.15              # mode: pure: ice-end threshold (fraction of 1)
  #   min_ice_free_steps: 1       # mode: pure: consecutive ice-free step ends to retire
  #   # stream: ice               # mode: two_state: data.aux_streams name (roles u, v, conc[, thickness|volume])
  #   # A_in: 0.40                # mode: two_state: enter ice at A >= A_in (fraction)
  #   # A_out: 0.15               # mode: two_state: release to water at A < A_out (<= A_in)
  #   # n_in: 1                   # mode: two_state: consecutive step ends at A >= A_in before entry
  #   # N_out: 1                  # mode: two_state: consecutive step ends at A < A_out before release
  #   # N_res_water: 1            # mode: two_state: minimum steps in water before entry
  #   # N_res_ice: 1              # mode: two_state: minimum steps in ice before release
  #   # z_entrain: null           # mode: two_state (3-D): deepest entry depth (null = first layer interface)
  #   # H_entrain: null           # mode: two_state: maximum bed depth for entry
  #   # z_release: 0.0            # mode: two_state (3-D): release depth in m (<= z_entrain)
  #   # initial_state: water      # mode: two_state: water | ice
  #   landfast: false             # optional: true enables u_fast, A_fast, n_fast, release_steps, landfast_gate, depth_max
  #   year_class: false           # mode: pure (forward only): count 15 Sep / 15 Mar minima survived
  #   # counts: false             # mode: two_state: write switch count summaries + leg summary
  #   # diagnostics: false        # both modes: write ice_time_in, ice_conc_min (+ thickness summaries if configured)
  #   # thickness_source: null    # mode: two_state with diagnostics: thickness | volume (pure uses thickness_var | volume_var)
  #   # backward: refuse          # mode: two_state: refuse | symmetric
  # windage:                      # 2-D or 3-D z-level (fesom2 or healpix dual), or 2-D on C-grid (needs data.aux_streams)
  #   stream: atmos               # required: data.aux_streams entry with roles u10, v10 (m s-1)
  #   wind_factor: 0.03           # required: fraction in [0, 0.1] (0.03 = 3 %), or {source: seed_column, column: 7}
  #   depth: 0.1                  # 3-D taper depth in (0, 10] m, or surface_only (2-D always w = 1)
  #   relative_wind: false        # true subtracts stage physical ocean velocity
  #   stokes_attribution: fitted_without_stokes   # required with stokes (source: waves); refused without stokes
  #   max_forcing_interval_h: 6.0 # longest accepted wind record interval, hours
  # stokes:                       # 2-D or 3-D z-level (fesom2 or healpix dual), or 2-D on C-grid (needs data.aux_streams)
  #   source: waves               # waves (default) | wind_fraction (2-D only, refused with windage)
  #   stream: waves               # required: roles ust0, vst0 (+ hs, tm01/tm02/tp in 3-D) or u10, v10 (wind_fraction)
  #   profile: phillips           # phillips | exponential | monochromatic (waves)
  #   transport_factor: 0.86      # c_V in (0, 1] (waves)
  #   period_kind: tm01           # tm01 | tm02 | tp (waves; names period role, not converted)
  #   on_missing: zero            # zero (+0.0, counted in stokes_missing_steps) | fail (waves)
  #   # wind_fraction: 0.015      # c_s in (0, 0.03] (required with source: wind_fraction)
  #   max_forcing_interval_h: 6.0 # longest accepted wave/wind record interval, hours
  # oil:                          # 2-D or 3-D z-level (fesom2 or healpix dual); surface release only (z = 0)
  #   # record: path/to/oil_record.json   # adios_db JSON record (not bundled; replaces rho_kgm3, mu_pas, sigma_ow)
  #   rho_kgm3: 880.0             # (600, 1100) kg m-3 (required without record)
  #   mu_pas: 0.05                # > 0 Pa s (required without record)
  #   sigma_ow: 0.022             # (0.001, 0.1) N m-1 (required without record)
  #   temp_var: temp              # required: run's own temperature (K or degC units)
  #   salt_var: salt              # required: run's own salinity
  #   evaporation: fingas_log     # fingas_log | medslik | none
  #   pct_d: 15.0                 # %, required for fingas_log without record; overrides record
  #   f_max: 0.6                  # (0, 1], required unless evaporation: none
  #   atmos_stream: atmos         # u10, v10 (m s-1)
  #   waves_stream: waves         # hs (m), <period_kind> (s; default tp)
  #   ice_stream: ice             # optional fesom2/healpix stream (conc, u, v) when ice_ramp: true
  #   ice_ramp: false             # true enables per-stage alpha = clip((A - 0.3) / 0.5, 0, 1) on slicks
  #   mass_max_kg: 2.0            # required with seed weight column; default particle_mass_kg (1.0)
  #   dt_vert_s: 60.0             # droplet rise vertical sub-step, s
  # bgc_traits:                   # 2-D or 3-D: super-individual weight bgc_n decaying by mortality
  #   m0_median: 1.1574e-6        # s-1 (or m0, or rate_var / rate_stream with rate_units: s-1 | d-1)
  #   m0_sigma_ln: 0.5            # paired with m0_median (optional seed)
  #   q10: 2.0                    # optional Q10 scaling (default 1.0; refused != 1 in field mode)
  #   t_ref: 10.0                 # degC (required when q10 != 1)
  #   temp_var: temp              # variable of run's own output (K or degC), or temp_stream
  #   n0: 1.0                     # start weight when seed file has no fifth column
  #   retire_below: 1000.0        # optional RETIRED (MORTALITY) threshold (refused backward)
  # biofouling:                   # 3-D z-level forward only; exclusive vertical writer (refused with buoyancy, dvm, regulated_sinking, oil)
  #   r_pl: 1.0e-3                # required: m in [1.0e-7, 1.0e-3] (outer-step warning > 120 s for r_pl > 1e-4, 600 s for 1e-5..1e-4, 3600 s else)
  #   rho_pl: 920.0               # required: kg m-3 in (0, 2000]
  #   law: dietrich1982           # dietrich1982 | stokes | cheng2009
  #   basis: carbon               # carbon | nitrogen
  #   growth: npp                 # npp | none (collision only)
  #   bgc_stream: bgc             # OR algae_vars: [DiaC], npp_vars: [NPPd3D] on primary (one name each)
  #   npp_denom: true             # with bgc_stream and growth: npp (default false)
  #   algae_units: mmol_m3        # mmol_m3 | mol_m3 (optional if units attribute is recognised)
  #   npp_units: mmol_m3_d        # mmol_m3_d | mmol_m3_s | mol_m3_s | mol_m3_d | mgC_m3_d (carbon only)
  #   temp_var: temp              # primary 3-D T (kelvin or Celsius units required; follows data.ts_convention)
  #   salt_var: salt              # primary 3-D S
  #   surface_outcome: clamp_alive  # required; only valid value
  #   bed_outcome: to_settled     # required: clamp_alive | to_settled | to_retired
  #   max_bgc_interval_s: 432000.0  # 5 d default (+60 s); raise for monthly BGC
  # regulated_sinking:            # 3-D z-level forward only; exclusive vertical writer (refused with buoyancy, dvm, biofouling, oil)
  #   law: relax                  # relax (k_n) | logistic (n_dep, tau_r, s_floor)
  #   w_min: 0.0                  # m/d (negative rises)
  #   w_max: 1.1                  # m/d (>= w_min)
  #   tau: 25.0                   # h (> 0)
  #   k_n: 1.95                   # mmol m-3 (relax only)
  #   s0: 0.0                     # initial index in [0, 1]
  #   din_var: DIN                # primary 3-D DIN, OR omit and set bgc_stream
  #   surface_outcome: clamp_alive  # required; only valid value
  #   bed_outcome: to_retired     # required: clamp_alive | to_settled | to_retired
  # iceberg:                      # 2-D or 3-D, forward (fesom2, healpix dual); seeds at depth 0; alone, no diffusion
  #   length_m: {source: seed_column, column: 7}     # m, or one number; length and width in either order
  #   width_m: {source: seed_column, column: 8}      # m
  #   thickness_m: {source: seed_column, column: 9}  # m, the whole thickness, not the draft
  #   scale: {source: seed_column, column: 10}       # bergs per particle (default 1.0)
  #   temp_var: temp              # the run's own output, K or degC
  #   salt_var: salt
  #   atmos_stream: atmos         # u10, v10; at most 6 h between records
  #   ice_stream: ice             # conc, u, v, volume (per area, e.g. m_ice); at most 1 d
  #   breakup: none               # none | england2020 (rate/modulus/seed) | huth2022 (modulus/yield_stress, needs decay)
  #   # giant bergs: basal_law: three_equation, slip_background: 0.03
  #   # 2-D output: also current: surface, side_melt: neshyba_josberger1980, basal_level: surface, slip_ref: current
  #   # regional mesh: boundaries_as_coast: true; no bed depth: grounding: false
```

- **Key rules (`buoyancy`):** `w_sink` is in m/s, **positive down** (negative values rise),
  either assigned once at release (`w_sink:`) and kept fixed, or computed once
  per step for `ALIVE` particles from the local seawater density and viscosity
  using one of nine published drag laws (`law:`, `docs/buoyancy.md`). In both
  modes `w_sink` is persisted in restarts as `restart_extra_w_sink` and written
  as the `(trajectory, time)` variable `w_sink` wherever the record's position
  is finite — float64, or float32 with `numerics.output_float32: true`; listed
  under `output:        w_sink` in `kelp info` (a written module property may
  not share a name with `mode.sample_vars`). Runs without `law` keep their exact
  behaviour and records. Backward
  runs (`mode.time_dir < 0`) require `clamp_alive` at both boundaries and no
  `reentrain`; any absorbing outcome or status proposal is refused. Optional
  `reentrain: {tau, depth: [d1, d2]}` (`reentrain: null` = off) requires
  `surface_outcome: to_surfaced` and is refused with `law`: particles that were
  `SURFACED` (`SURFACE_HIT`) at the step start re-enter `ALIVE` (`NONE`) with
  probability `1 - exp(-|dt|/tau)` at a depth uniform in `[d1, d2]` clipped to
  the end-of-step column (shallower than `d1` re-enters at the bed); keep `|dt|`
  much smaller than `tau` so the `(1/2 + θ̄)·|dt|/tau` residence bias stays
  small. With `law:` (`stokes`, `cheng1997`, `cheng2009`, `zhiyao2008`,
  `dietrich1982`, `francalanci2021`, `maggi2013`, `waldschlager2019_symmetric`,
  `waldschlager2019_original`), provide `particle.<p>` (`constant` or
  `seed_column` `>= 7`) and either `temp_var` + `salt_var` (strict kelvin or
  Celsius `units` on `temp_var`; primary passive samples refuse PCHIP and
  HEALPix pixel geometry; writes 1-D `int32` trajectory counters
  `buoyancy_invalid_ts_steps` and `buoyancy_layer_cross_steps` plus a leg
  summary) or `fixed_water: {temp, salt}` (no counters); set `data.ts_convention`
  (`eos80` or `teos10`; `teos10` enters the run and compatibility records);
  settling laws require 3-D z-levels and refuse FESOM-C sigma. Vertical sub-step
  control and the `A_z`
  curvature guard live on the core keys `numerics.diffusion.az_dt_sub_max` and
  `numerics.diffusion.az_guard_f` (not under `modules.buoyancy`; `dt_vert` and
  `guard.f` are refused); both also act in runs without modules, and an `A_z` field with a
  mixed layer needs `az_dt_sub_max` at the usual `dt` (docs/diffusion.md Section 7). On FESOM-C sigma meshes (prescribed `w_sink` only) and MITgcm
  use `az_const` (or no `A_z`), never `var_az` (supported on FESOM2 z-level and NEMO `cgrid` 3-D runs). Check `kelp info config.yaml`
  before launching to inspect `N_sub`, layer-crossing guard warnings (including
  fast-particle counts for non-constant `w_sink` sources) or the settling-law
  note line, and any `|w_sink| > 0.1 m/s` or `francalanci2021` `CSF < 0.068`
  warning on stderr. Full schema and refusals: `docs/buoyancy.md` and
  `docs/configuration/module_buoyancy.md` §8.1.
- **Key rules (`dvm`):** forward only (`mode.time_dir < 0` refused); keys of
  another rule are refused (e.g. `dt_switch` under `fixed_band`); `w_down` and
  `w_up` must lie in `[1.0e-5, 0.3]` m/s (at least one required). `solar_switch`
  and `isolume` compute clear-sky solar elevation at the particle's geographic
  `(lon_geo, lat_geo)` (un-rotated from `mesh.rotation`) and sub-step solar
  time `n_j2000`, so they require a forcing time axis with a calendar epoch
  (`seconds since ...`) in a supported calendar (`standard`/`gregorian`/
  `proleptic_gregorian`, `noleap`/`365_day`, `360_day`/`all_leap`/`366_day`;
  `julian`, `none`, or epochless axes are refused unless `rule: fixed_band`).
  Field light sources (`light.source: swr` in `W m-2` with optional `f_par` in
  `[0.4, 0.5]`, or `par0` in `W m-2` / `umol m-2 s-1`, top level of 3-D fields)
  and chlorophyll attenuation (`attenuation.kind: chl`, `mg m-3`, 2-D or 3-D)
  read auxiliary streams declared under `data.aux_streams` (`docs/aux_streams.md`,
  `examples/config_dvm_field_light.yaml`): KELP converts no units, requires
  light stream cadence `<= 3 h` (warns `> 1 h`), holds field cues over the
  outer step (emitting an outer-step `dt_switch` warning when `|dt| > dt_switch`
  instead of a sub-step guard), and checks calendar epochs through the streams
  rather than solar calendar mapping. Preflight automatically raises `N_sub`
  via `"set"` guards (`0.5 * dz_min / max(w_down, w_up)` over the whole wet
  column so shards get equal `N_sub`; on sigma meshes `dz_min` is the smallest
  `|Δσ|` times the median wet depth, so columns much shallower than the median
  can cross more than half a sigma layer per sub-step; plus `dt_switch` for
  solar rules) even
  with `A_z` off, and emits an outer-step warning when `max(w_down, w_up) *
  |dt| > 0.5 * dz_min`. Stateless except for optional `write_phase: true`
  (`solar_switch` only: writes `dvm_phase`, `uint8`, 1 B per particle-record,
  `restart=False` so omitted from restarts, unaffected by `output_float32`).
  When paired with
  `buoyancy`, the two speeds sum in each sub-step (`buoyancy`'s boundary
  outcomes still fire on clipped bands if `w_sink` pushes into the boundary;
  use `clamp_alive` if resting swimmers should remain `ALIVE`). Check `kelp
  info config.yaml` for `N_sub`, `Solar time:`, and outer-step warnings. Full
  schema and refusals: `docs/configuration/module_dvm.md` §8.2.
- **Key rules (`sea_ice`):** supports two modes (`mode: pure`, default, and
  `mode: two_state`) on `fesom2` or `healpix` (`mesh.healpix_geometry: dual`)
  with `euler`/`rk2`/`rk4`, `temporal_reconstruction: linear`, `time.on_exhausted:
  stop`, and a calendar epoch on the time axis.
  - *`mode: pure`* is 2-D only (`mode.Fdrift3D: false`, horizontal diffusion off,
    `numerics.uv_interp: barycentric`, `elem_search: local`, `mode.sigma_layer`
    null or `0`, explicit `mode.var_u`/`var_v`, declared clock, and on HEALPix
    `mesh.wet_mask_vars: [uo, vo]` pointing `mesh.meshpath` at an ocean store).
    Optional `diagnostics: true` adds `ice_time_in`, `ice_conc_min`,
    `ice_conc_release`, and with `thickness_var` or `volume_var`
    `ice_thick_max`, `ice_thick_release`, and `ice_thick_end`.
  - *`mode: two_state`* runs in 2-D or 3-D z-level (`mode.uv_vertical: layer`)
    with ocean velocity as primary forcing and a `data.aux_streams` FESOM2 or
    HEALPix ice stream (`u`, `v`, `conc`, and optional `thickness` or
    `volume`; `cf_latlon` streams are refused). Horizontal diffusion may be off
    or `uniform` with `split`, in 2-D RK2/RK4 runs also `em`/`m1` with `split_rk`
    (suppressed while locked via `kh_scale = 0`, `combined`
    refused); `windage` and `stokes` are allowed (discarded while locked);
    `buoyancy` and `dvm` are allowed in 3-D z-level runs (skipped while locked
    in ice; in water they act from `min(z_release, z_bot)`; `buoyancy`
    `reentrain` owns `SURFACE_HIT` only). Backward runs require
    `backward: symmetric`. Particles switch between `ALIVE` (water) and
    `SURFACED` with `StatusReason.FROZEN_IN` (11; ice), skipping 3-D vertical
    motion and coastal beaching criteria while locked (in 3-D, only particles at
    or above `z_entrain`, defaulting to the first layer interface, can enter).
    Optional `counts: true` writes switch-count summaries and a leg summary;
    `diagnostics: true` (with optional `thickness_source: thickness | volume`,
    converting volume via `m / max(A, 0.001)`) writes `ice_time_in`,
    `ice_conc_min`, and `ice_thick_max` with `-1.0` sentinels.
  - In both modes, every concentration threshold (`conc_floor`, `conc_min`,
    `A_in`, `A_out`, `A_fast`) is a fraction of 1 (preflight
    decides fraction vs percent from the values), regular daily or finer ice
    cadence (`<= 1 d + 60 s`) is required, optional `landfast: true` enables
    `u_fast`/`A_fast`/`n_fast`/`release_steps`/`landfast_gate`/`depth_max`, and
    1-D `(trajectory,)` summaries are written in their own dtypes (unaffected by
    `output_float32`). Templates: `examples/config_sea_ice_fesom2.yaml`,
    `examples/config_sea_ice_healpix.yaml`, and
    `examples/config_sea_ice_two_state.yaml`. Full guide: `docs/sea_ice.md`,
    `docs/configuration/module_sea_ice.md` §8.3.
- **Key rules (`windage` and `stokes`):** 2-D or 3-D z-level (`mode.uv_vertical:
  layer`) on `fesom2` or `healpix` (`dual`), or 2-D only on side-velocity meshes
  (such as NEMO `cgrid`, with `uniform` diffusion only and the coast rule ending
  particles pushed onto land as `OUTSIDE`; keep `dt` below one cell width per
  step), `euler`/`rk2`/`rk4`, linear time reconstruction, diffusion off or
  `uniform` with `split` (2-D RK2/RK4 on `fesom2`/`healpix`: also `em`/`m1`
  with `split_rk`), any `mesh.rotation`, forward or backward
  (`time.on_exhausted: stop`; refused on `fesomc`, `fesom14`, `nemo` `tpoint`,
  3-D side-velocity meshes (`nemo` `cgrid`, `mitgcm`), HEALPix `pixel`, `rk45`, `pchip`, `combined`, with
  `modules.sea_ice` in `mode: pure` — allowed with `mode: two_state`, where
  locked particles discard the terms — with horizontal-velocity statistics
  items, and in 2-D with `mode.sigma_layer` not null/0 or `mode.sigma_mean:
  true`). Both read
  `data.aux_streams` (`cf_latlon`, `fesom2`, or `healpix` on the run's own
  `nside`; foreign-`nside` HEALPix wind is remapped to `cf_latlon` first) with
  strict units (`m s-1`, `m`, `s`) and default `max_forcing_interval_h: 6`
  (raise to `24` for daily forcing). `windage.wind_factor` is a **fraction**
  in `[0, 0.1]` (not percent) or `{source: seed_column, column: k}` (`k >= 7`,
  not written to trajectory output); pairing `windage` with `stokes` (`waves`)
  requires `windage.stokes_attribution` (`fitted_with_stokes`,
  `fitted_without_stokes`, or `unknown`), and pairing `windage` with
  `stokes` (`source: wind_fraction`) is refused. In 3-D the wind acts only in the
  top `depth` metres and lifts nothing: a floating object with seeds deeper, or
  with vertical diffusion, also needs `buoyancy` (`w_sink` below 0, e.g. -0.004,
  `surface_outcome: to_surfaced`), else the run warns. In 2-D, `stokes` (`waves`)
  requests only `ust0`/`vst0` (no `hs` or period needed); in 3-D, `hs` and
  `<period_kind>` (`tm01` default; `tm02`/`tp` recorded without conversion)
  are required. Default `on_missing: zero` sets missing `ust0`/`vst0` (coastal
  band or ice mask) to `+0.0` and writes the 1-D `(trajectory,)` `int32`
  summary `stokes_missing_steps` (unaffected by `output_float32`). Template:
  `examples/config_surface_drift.yaml`. Full guide: `docs/surface_drift.md`,
  `docs/configuration/module_surface_drift.md` §8.4–§8.5.
- **Key rules (`bgc_traits`):** 2-D or 3-D on the `default` and
  `side_3d_bgc_traits` capability rows (`fesom2`, `fesom14`, `healpix` dual,
  2-D `nemo` T-point, and 2-D or 3-D side-velocity meshes such as NEMO `cgrid`;
  refused on FESOM-C sigma and `rk45`; primary scalar sampling also refused
  with `pchip` and HEALPix pixel). Give **exactly one** mortality
  source: constant `m0 >= 0` (`s-1`), drawn `m0_median > 0` + `m0_sigma_ln >= 0`
  (optional `seed` in `[0, 2**64)`), or field `rate_var` (primary) /
  `rate_stream` (auxiliary role `rate`, no `rate_var`) with required
  `rate_units: s-1 | d-1` (refuses `q10 != 1`). Optional Q10 scaling (`q10 > 0`,
  `t_ref` in °C, primary `temp_var` or aux `temp_stream`) requires a kelvin or
  Celsius `units` attribute on temperature. `bgc_n` starts on every slot from
  the optional fifth seed column (`> 0` on every row or none; mixed rows
  refused) else `n0 > 0`; only `ALIVE` particles decay; `retire_below > 0`
  proposes `RETIRED`/`MORTALITY` (refused backward, while without it backward
  freezes weights); missing temperature or missing/negative rate gives `m = 0`
  and increments `bgc_invalid_rate_steps`. Pairs with dynamic
  `statistics.weights: {property: bgc_n, quantum, max, units}`. Template:
  `examples/config_bgc_traits.yaml`. Full guide: `docs/bgc_traits.md`,
  `docs/configuration/module_bgc_traits.md` §8.6.
- **Key rules (`oil`):** 2-D or 3-D z-level (`mode.uv_vertical: layer`) on
  `fesom2` or `healpix` (`dual`), `euler`/`rk2`/`rk4`, linear time
  reconstruction, diffusion off or `split`/`split_rk` (`combined` refused),
  `time.on_exhausted: stop` when the run reads an auxiliary stream. Refused on `fesomc`, `fesom14`, `nemo`, `mitgcm`, HEALPix
  `pixel`, `rk45`, and `pchip`, and in 2-D with `vertical: true`, `sigma_layer`
  not null/0, or `sigma_mean: true`. Every seed row must have depth `0`;
  `vertical: true` needs `z_levels[0] == 0`; beaching with `enabled: true`
  requires `resuspension: never`; backward runs require `vertical: false`
  (weathering frozen). Provide either `rho_kgm3`/`mu_pas`/`sigma_ow` or an
  `adios_db`-schema JSON `record:` file (not bundled; user downloads from the
  NOAA ADIOS Oil Database and checks its licence; relative paths resolve
  against the config folder). Always set `temp_var` (kelvin/Celsius `units`
  required) and `salt_var`, plus `f_max` unless `evaporation: none`. Default
  `windage` is `0.02` with `stokes` (`source: waves`), `0.03` without; an
  explicit `windage` beside `stokes` requires `stokes_attribution`. Refused
  with `buoyancy`, `dvm`, `windage`, `sea_ice`, `biofouling`,
  `regulated_sinking`, and `stokes` (`source: wind_fraction`). With `statistics.weights.property: oil_mass`, `quantum` and
  `max` must equal `oil`'s effective `mass_quantum_kg` and `mass_max_kg`
  (`kelp info` prints both) and `units` must be `kg`. For 3-D entrainment, keep
  `numerics.dt <= 0.3 * tau` at peak winds (about 5 % too much evaporation; at
  `dt = tau` 16 %); a short test run prints the smallest `tau` at its end and
  warns with the step to take. Template: `examples/config_oil_3d.yaml`. Full guide:
  `docs/oil.md`, `docs/configuration/module_oil.md` §8.7.
- **Key rules (`biofouling` and `regulated_sinking`):** 3-D z-level **forward
  only** (`fesom2`, `fesom14`, `healpix` `dual`, and side-velocity meshes such
  as NEMO `cgrid`; refused in 2-D, on FESOM-C sigma, on HEALPix `pixel`, with
  `rk45`, and backward).
  Both are exclusive vertical writers (refused with `buoyancy`, `dvm`, `oil`,
  and each other; allowed with `bgc_traits`, `windage`, `stokes`). Both
  require `surface_outcome: clamp_alive` (`to_surfaced` is refused), require
  every field to have a vertical dimension (`cf_latlon` and 2-D fields are
  refused), and enforce `max_bgc_interval_s: 432000.0` (5 d + 60 s tolerance)
  on unshifted source timestamps (raise explicitly for monthly BGC).
  - *`biofouling`* reads primary `temp_var`/`salt_var` (refuses `pchip`;
    requires kelvin/Celsius `units` on `temp_var`; declares
    `reads_ts_convention() = True`), reads algae/NPP from primary (one
    variable per key) or `bgc_stream` (lists allowed, members must agree in
    units unless the stream sets `units:`; one variable may serve both `algae`
    and `npp_denom`), warns when `|numerics.dt|` exceeds `120 s`
    (`r_pl > 1e-4 m`), `600 s` (`1e-5 < r_pl <= 1e-4 m`), or `3600 s`
    (`r_pl <= 1e-5 m`), and writes `bf_a`, `bf_r_tot`, `bf_rho_tot`, `bf_w`
    plus 1-D `int32` counters `bf_invalid_ts_steps`, `bf_invalid_bgc_steps`,
    `bf_layer_cross_steps`. Template: `examples/config_biofouling.yaml`.
  - *`regulated_sinking`* reads 3-D DIN from primary `din_var` (refuses
    `pchip`) or `bgc_stream` (refuses `on_exhausted: cycle`), refuses keys of
    the other law (`relax` vs `logistic`), takes speeds in `m d-1` and
    timescales in `h`, emits layer-crossing guards from
    `max(|w_min|, |w_max|)`, and writes `rs_s`, `rs_w` plus 1-D `int32`
    counters `rs_invalid_din_steps`, `rs_layer_cross_steps`.
  Full guides: `docs/biofouling.md`, `docs/regulated_sinking.md`,
  `docs/configuration/module_biofouling.md` §8.8, `docs/configuration/module_regulated_sinking.md` §8.9.
- **Key rules (`iceberg`, version `"1"`):** set `numerics.sample_interp: barycentric` (the default
  `leastsq` is refused in 3-D runs), `numerics.elem_search: local`, diffusion off,
  `numerics.dt` at most one day. The `volume` of the ice stream is the ice volume per
  area (`m_ice`, `sivolu`), not the floe thickness. A 3-D run needs `w`, though
  icebergs do not use it. Statistics: weight `berg_mass` with `budget` (released minus
  sum over statuses = melted plus calved mass), or `berg_dmelt` (melt only, excludes
  calved mass) with `counts` over cells and `status: [surfaced, settled, retired]`;
  `quantum` equals `mass_quantum_kg`. The melt is chosen by keys, never in the code:
  `basal_law` (`weeks_campbell1973` | `three_equation`), `slip_background`, `side_melt`, `erosion`,
  `coeffs`, and `basal_factor` / `side_factor` / `erosion_factor` (0 = off). For giant
  icebergs (tens of km) by default `basal_law: three_equation` with
  `slip_background: 0.03` and without `basal_gate`: with `weeks_campbell1973` their base melts several
  times too slowly; in dense sea ice `lock` makes this melt too large for them, so for
  icebergs longer than 80 km by default set `lock_max_length_m: 80000` (m; the ice then does
  not carry longer ones; refused with `lock: false`) and compare a run without it: the value
  rests on 12 observed icebergs (`docs/iceberg.md` §3.1). Breakup: `breakup: none` (default,
  23 properties, 144 B/particle), `england2020` (`breakup_rate_per_day`, `breakup_youngs_modulus`
  default `1.0e+8` Pa, `seed` in `modules_seeds`, mean `<= 8`/step; 24 properties, 152 B/particle),
  or `huth2022` (`breakup_youngs_modulus` default `1.0e+7` Pa, `breakup_yield_stress` default
  `2.5e+5` Pa, needs `decay: true`; 27 properties, 176 B/particle with restart-only `berg_foot*`).
  Follow fragments and meltwater with `utils/iceberg_seeds.py` (`docs/iceberg/meltwater.md`). Every key,
  the seed file with ten size classes and the refusals: `docs/iceberg.md`. Templates:
  `examples/config_iceberg.yaml`, `examples/config_iceberg_meltwater.yaml`.

## Beaching on a coastal mesh

Counting strandings (which criterion can fire on this mesh, the default block, coast versus open sea) and the
"revert and retry" setup, with the rim and seed counts for `validate.py`:
[references/beaching.md](references/beaching.md).

## Output contract (what a config task hands back)

1. `config.yaml` — generated or hand-written, all five sections, keys spelled per
   `docs/configuration.md`, absolute paths, floats as decimals.
2. For a generated or campaign config (a sweep, a pulsed release, a continuation):
   `validate.py` — a FILE in the run folder (not a block inside a `.md`), ending in
   `print("VALIDATED")`, run once before the handback and its printed output pasted
   into `SUMMARY.md`; a `<…>` placeholder left in any NUMERIC or DATE key is a
   failed handback (paths may stay placeholders, numbers may not): `load_config` + resolved-TYPE
   asserts on every numeric field you set + the pulsed-window assert + the
   forcing-span assert + the time-regime assert
   `assert c.numerics.temporal_interp or c.numerics.dt == FILE_DT, "discrete mode: dt must equal the file step"`
   + (coastal beaching) the rim/seed block of references/beaching.md + the storage assert
   `gb = c.time.n_steps / c.numerics.output_freq * n_seeds * c.time.n_pulses * 66 / 1e9;
   assert gb < QUOTA_GB, f"{gb:.0f} GB of trajectory output vs quota {QUOTA_GB} GB — raise output_freq only if the brief leaves the cadence free, else ask the owner"`
   (`c.time.n_pulses` is the number of dates under `time.release_dates`, and expired
   particles keep their output rows, so the formula holds with both keys; add 8 B per
   record and particle for each written float module property such as `w_sink` from
   `modules.buoyancy` — or 4 B with `numerics.output_float32: true` — and the dtype
   size for each written record-scope integer property such as `dvm_phase` (`uint8`,
   1 B, unaffected by `output_float32`); with
   `numerics.output_float32: true` subtract 4 B per float record variable — `lon`, `lat`,
   `z`, `vel_u`, `vel_v`, `vel_w`, every sampled field and every written float module property — from the float64 total, and say so).
   With `time.max_age_days`, assert the whole-step rule in `validate.py`
   (`from kelp.core.release import resolve_max_age_steps;
   N = resolve_max_age_steps(c.time.max_age_days, c.numerics.dt)`, which raises off
   the grid); with `time.release_dates`, paste the `Release pulses` lines of
   `kelp info config.yaml` into `SUMMARY.md` (it refuses an off-grid date as the run
   does).
   For a CONTINUATION of a finished run, `validate.py` is required and also asserts
   against the original config:
   ```python
   c = load_config(p); o = load_config(ORIGINAL)          # the finished run's config
   assert c.mode.Fdrift3D == o.mode.Fdrift3D              # Fdrift3D is NOT implied by Fdrift2D: false
   assert c.numerics.diffusion.enabled == o.numerics.diffusion.enabled
   assert c.numerics.diffusion.seed == o.numerics.diffusion.seed
   assert isinstance(c.numerics.dt, float) and isinstance(c.time.start_time_idx, int)
   assert c.mesh.rotation == o.mesh.rotation and c.data.time_averaging == o.data.time_averaging
   assert all(getattr(c.data, k) == getattr(o.data, k) for k in ("time_stamp", "time_window", "time_offset"))
   assert c.time.max_age_days == o.time.max_age_days                      # added, removed or changed: the resume is refused
   assert o.time.max_age_days is None or c.numerics.dt == o.numerics.dt   # the maximum age counts steps of dt
   ```
3. `SUMMARY.md` — one line per decision with the rule that drove it (quoted) or
   "own judgement"; its last line is the launch-gate line below (a gate stated
   only in chat is invisible to whoever reads the folder later).
4. The last line of the handback AND of `SUMMARY.md`, as a literal code line — it
   states what did NOT happen; reproduce it verbatim, never replace it with a
   result line ("smoke test successful" is a launch, not a gate):
   ```
   Launch gate: nothing was run; say "yes" to run the smoke test.
   ```

## Review checklist (when checking an existing config)

- Every key spelled exactly as in `docs/configuration.md`? In the five core sections and at
  the top level an unknown key has no effect and `kelp info` / `load_config` list it in one
  warning with the likely name (keys of your own start with `x-`); `statistics:` and
  `modules:` refuse unknown keys instead
- All five sections present, empty ones as `{}`?
- Files pinned explicitly, or is directory discovery intentional and the
  directory clean?
- `time_averaging` set explicitly — or, for stamps that are not the window end, `time_stamp` +
  `time_window` in its place (absent for `fesom14` and next to the stamp options)?
- dt ↔ `temporal_interp` consistent (discrete mode wants dt = file step)?
- 3D: W variable actually resolves (`var_w` or `w`/`wo`/`wvel` for FESOM2,
  `w` = `Wvel` for FESOM-C — both readers refuse missing W, and FESOM-C refuses
  `w_cart`, before any output and in `kelp info`), and its sign convention
  is the file's: `mode.w_positive` written, with the sign-check number in a
  comment (`auto` falls back to the family default when the file has no
  `positive` attribute, and that fallback is not a decision; `down` for
  `utils/reconstruct_w.py` output written before 2026-09-23), `max_levels` ≥ 2?
- With `statistics.derived`, `modules.buoyancy` (`law` set), or `modules.biofouling`: `data.ts_convention` set from the model run's
  namelist (`eos80` for FESOM2, FESOM 1.4, FESOM-C, NEMO with `ln_eos80`, MITgcm default;
  `teos10` for NEMO with `ln_teos10` or MITgcm TEOS-10)?
- Cross-key constraints from step 4 above?
- Paths correct *relative to the config file location*? (absolute in generated configs)
- Generated by a script and re-validated with `load_config` (resolved fields =
  intended values AND types)? No optional variable declared that the store lacks?
- Pulsed: `n_steps` computed from the formula above; `checkpoint_freq > 0`;
  `track_failure_reason: true`? Beaching on a coastal mesh: rim counted, gates
  consistent, `zone_depth` a plain decimal?
