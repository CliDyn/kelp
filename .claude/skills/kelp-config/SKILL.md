---
name: kelp-config
description: Use when a KELP YAML run configuration is written, edited, reviewed or debugged — mesh and velocity files, variable names, 2-D or 3-D, backward tracking, diffusion, beaching, sampling, the time window — or when KELP opened the wrong file or variable, ignored a key, or failed at startup on a config value, even if the user never says config.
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
   `time_averaging: mean` (its timestamps are the window END). `instant` is for
   true snapshot archives only (FESOM-C); if you cannot prove the file holds
   snapshots, write `mean`. Omitting it only produces a guess and a warning. Prefer
   explicit `numerics.dt` and `mode.var_u/var_v/var_w` when the
   dataset uses non-default names; remember FESOM2 silently runs *without*
   vertical velocity if the W name doesn't resolve. A HEALPix 3-D run without w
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
   `examples/config_fesom14_levelwise.yaml`; FESOM-C → sigma), 2D or 3D, forward or backward, mesh path, velocity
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
     startup (element-centre math); NEMO `nemo_grid: cgrid` sets `uv_interp` itself
     (skill `kelp-nemo`). FESOM-C `u2d`/`v2d` and FESOM2 `u`/`v` are
     ELEMENT layout: keep `leastsq` (default, fused); decide from the variable's
     dimension (`elem` vs `nod2`), never from the name.
   - 3-D horizontal diffusion: only `scheme: uniform` works; `em`/`m1` raise (vertical
     Az mixing, next bullet, is separate and supported).
   - Vertical mixing = `diffusion.az_enabled: true` + `az_const` (m²/s; or
     `var_az` on FESOM2 z-levels): 3-D only, requires `enabled: true`, rejected
     with `em`/`m1`; `az_const: 0` with no `var_az` is silently dormant.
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
     `docs/configuration.md` (`uv_vertical` row, §9 item 5).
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
   - `start_date` must hit a file timestamp exactly unless
     `temporal_interp: true`; with `time_averaging: mean` give the raw
     end-of-window timestamp from the file, not the midpoint; with
     `data.time_stamp`/`time_window` (and for `fesom14`) give the RESOLVED
     instant, the window centre of a mean (a daily mean at 12:00 — `kelp info`
     prints the first and last one).
   - `checkpoint_freq` does nothing without `data.output_path`. It only ever
     keeps the **latest** checkpoint (resume from where the run stopped). A run
     too long for one compute job's wall clock instead needs the driver-level
     **resumable-chain** pattern (`write_restart_file` → segment outputs +
     numbered kept restarts + resubmit + concat) — that is a small run script,
     not a config key; see `docs/running.md` and `docs/io_and_time.md` §6.
5. **Verify, don't assume — and never launch.** `load_config` and `kelp info`
   are free (the mesh loads, the data open as in a run — `ncinput_v`/`ncinput_w`
   and the HEALPix `ncinput_scalars` included, HEALPix lists the store of each
   variable — and the time range prints). `kelp run` — a smoke run included — and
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
  # var_w: w              # 3D: MUST resolve — FESOM2 runs silently without W otherwise
  w_positive: auto        # 3-D, file without a `positive` attribute: replace auto by up/down from the kelp-run step-4 sign check (w_sign.py); command.sh refuses auto
  # var_eta: ssh          # ONLY if the store has it: declaring it makes it required
  # max_levels: null      # 3D: null = full column; N inserts an artificial bottom at interface N
  track_failure_reason: true  # per-particle cause of death (crop edge vs interpolation failure); cheap
  # sample_vars: [temp, salt]   # node-based scalars sampled along tracks

numerics:
  dt: 3600.0              # seconds; omit for auto-detect from the file
  integrator: rk2         # euler / rk2 / rk4
  prefetch_size: 8        # >= 2 keeps reads overlapped on multi-year / 3-D input; pchip needs >= 4; shared_fields_dir forces 1
  output_freq: 1           # record every N steps
  # STORAGE = n_steps / output_freq × n_seeds × n_pulses × 66 B = <TBD> GB vs QUOTA <TBD> GB  ← compute it HERE; raise output_freq ONLY if the brief leaves the cadence free — a cadence the brief fixes is never coarsened silently: put both numbers in the launch gate for the owner; no key drops vel_* (strip in post-processing)
  temporal_interp: false  # false = DISCRETE: one step per file record, dt MUST equal the file step and n_steps counts RECORDS; true → dt may be smaller than the file step
  checkpoint_freq: 100    # > 0 when the run may outlive its job or is costly to repeat (needs data.output_path); a run of minutes may keep 0 = off
  # uv_interp: leastsq       # leastsq (element-layout) / barycentric (node-layout) / edge_leastsq (element + edge neighbors, FESOM-style)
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
  type: fesom2            # fesom2 / fesom14 / fesomc
  meshpath: path/to/fesom.mesh.diag.nc
  # rotation: fesom2      # default when the release or the expected drift reaches poleward of 60 °N/S (FESOM2/HEALPix): the lon/lat metric degenerates near the pole; output stays geographic
  # grid_hash_cell_size: 0.5   # speed only: nodes per nearest-node hash window — pick with utils/check_grid_hash_cell.py
  # exact_nearest: true        # default true (exact anchor for any cell); false + grid_hash_cell_rule: legacy = pre-2026-09-14 anchors bit for bit

data:
  ncinput:    path/to/u.fesom.1958.nc     # pin files explicitly
  ncinput_v:  path/to/v.fesom.1958.nc
  # ncinput_w: path/to/w.fesom.1958.nc    # 3D only
  # HEALPix: ncinput = u's store; ncinput_v / ncinput_w = the ONE store holding v / w (same time axis and cells; a list is refused)
  # ncinput_w: path/to/w.zarr              # HEALPix 3-D: e.g. utils/reconstruct_w_healpix.py output for a store without w
  # ncinput_scalars: path/to/ts.zarr       # HEALPix only: store(s) searched for sample_vars, beaching.dry_mask_var and statistics.variables
  inicloud:   particles.dat                # lon lat [depth] [release_sec] [weight]   (weight: statistics.weights only)
  output_path: trajectories.zarr           # .zarr or .nc; empty = in-memory
  time_averaging: mean    # ALWAYS set: mean (averages stamped at the window END) / instant (snapshots) — stamps at the window START: time_stamp: start + time_window: calendar_day instead; fesom14: leave unset (refused)

time:
  start_date: "2005-01-01"   # temporal_interp: the run starts at this instant; discrete: must equal a RAW file timestamp (list them: `ncdump -t -v time FILE`; `kelp info` shows only the first and last) — with time_stamp/time_window (and fesom14) a RESOLVED one (window centre, e.g. 12:00)
  # start_time_idx: 0     # alternative ONLY when you have read the index off the file's time axis; a multi-year directory starts at its FIRST year — index 0 is NOT your date
  n_steps: 720
  on_exhausted: stop      # cycle = wrap around (periodic forcing)
  num_runs: 1
  # n_pulses: 5           # delayed release: re-release the seed set 5 times ...
  # pulse_interval: 86400 #   ... pulse_interval seconds apart (total = seeds*n_pulses)
```

Delayed/staggered release (one place, many times → a pulsed source): set
`time.n_pulses` (>1) + `time.pulse_interval` (seconds) to re-release the whole
seed set as timed pulses, and/or give each seed an individual birth time via an
optional 4th `inicloud` column `release_sec` (offset in seconds from the run
start). The two add up; `n_pulses=1` + no column = off (byte-identical). Frozen
particles are written as NaN with status `not_released` until they activate.
Size the window: `n_steps · dt` must cover the LAST release time plus the drift
you want after it, or late pulses never activate (the run warns).

## In-run statistics (`statistics:`)

Maps, section crossings, horizon crossings, strandings, positions at given ages,
fixed-point binned means/covariances/EKE (`sums`), static-field level-set crossings
with holds (`field_events`), and properties sampled at events (`log_properties`),
counted at every step without writing every trajectory: an optional sixth section,
`statistics:`. Unlike the other five it refuses every unknown key, a wrong type and an
explicit `null` at load, with the dotted path of the key. Definitions are named
(`grids`, `labels`, `depth_bins`, `age_bins`, `windows`, `cohorts`, `fields`,
`references`) plus top-level `variables`, `quantities` and `beyond_max`; every item
names the definitions it uses, each reference goes with its `by` key (`grid` ↔ `cell`,
`labels` ↔ `label`, `depth_bins` ↔ `depth`, `window` ↔ `window`, `age_bins` ↔ `age`;
`cohort` needs `cohorts`), and a key without its reference or a reference without its
key is refused.

```yaml
statistics:
  trajectories: {every_nth: 50}          # all (default) | none | {every_nth: N}
  variables: [thetao]                    # scalars read for statistics only (not written to tracks)
  quantities:
    thetao: {quantum: 0.001, max: 45.0}  # required (both quantum and max) for any scalar in sums
  grids:
    box_grid: {lonlat: {lon: [-40.0, 0.0, 0.25], lat: [50.0, 70.0, 0.25]}}   # cell EDGES
  fields:
    ssh_mean: {grid: box_grid, file: ssh_mean.nc, var: zos}                  # lonlat grid only
  windows:
    month: {every: 1M}                   # calendar windows need a calendar time axis
  items:
    - name: presence
      type: counts
      by: [cell, window]
      grid: box_grid
      window: month
    - name: section
      type: crossings
      by: [line, direction]
      log: true
      log_properties: [thetao]           # interpolated to (g, frac); no quantities entry needed
      lines:
        inline:
          - name: s1
            coords: [[-30.0, 60.0], [-10.0, 62.0]]
    - name: where_after                  # each particle once per age, at the step it reaches it
      type: snapshots
      by: [cell]
      grid: box_grid
      ages_days: [30.0, 90.0]            # whole steps of numerics.dt, strictly increasing
    - name: mean_fields
      type: sums
      by: [cell, window]
      grid: box_grid
      window: month
      every_steps: 4                     # cost lever: sample every N-th step
      quantities: [u, v, thetao]
      products: [[u, u], [v, v]]
    - name: fronts
      type: field_events
      field: ssh_mean
      levels: [-0.2, 0.0, 0.2]
      by: [hold, level, direction, window]
      window: month
      pending_capacity: 4.0              # records/particle; size above simultaneous active holds
      holds:
        - {offset: 0.05, days: 0.0, log: false}
        - {offset: 0.05, days: 7.0, hold: side, candidate: first, log: true}
```

- `lonlat` `[start, stop, step]` are cell edges; a file of cell centres goes in as
  `lonlat: {file: path}` (centres −85.000 … 1.000 at 0.025° = edges
  `[-85.0125, 1.0125, 0.025]`).
- `depth` in a `by`, `horizon_crossings`, a line `depth_range`, `release_depth` in
  `cohorts.by`, `w`/`z` in `sums` or `log_properties`, and `depth_bins` on a
  `references` entry need a 3-D run (`references.<n>.depth_bins` is required in 3-D and
  refused in 2-D; `w` is refused on sigma meshes). `crossings`, `horizon_crossings` and
  `field_events` items are refused with `numerics.periodic_lon/lat`.
- `snapshots` (ages in `ages_days`): an age off the step grid, or two ages on one step,
  is refused at start with the nearest whole-step ages; no `age_bins`, `every_steps`
  or `min_follow_up_days` on this item. Particles that stranded or left the domain
  by the age land in `ended`; fractions divide by the row sum per age, not by the
  number released (`docs/statistics.md` §6.1).
- **Sampled scalars, quantities and `sums`:**
  - `statistics.variables` names dataset scalars read for statistics only (never written
    to trajectories; probed at start; names must match `[A-Za-z][A-Za-z0-9_]*` without
    `__` and cannot collide with built-in quantity names).
  - Fixed-point quanta (`statistics.quantities`): built-in quantities have defaults
    (`u`/`v`: `1e-3`, max `6.0` m/s; `w`: `2e-6`, max `1e-2` m/s, positive down; `z`:
    `2.0`, max `12000.0` m; `u_eddy`/`v_eddy`: quantum locked to `u`/`v`, only `max` may
    be set, default twice `u`/`v`; `age`: exact integer steps, takes no entry). **Every
    scalar of `statistics.variables` used in a `sums` item MUST declare both `quantum`
    and `max` under `statistics.quantities.<name>`** (row properties need no entry).
    `max / quantum` must round to `>= 1` and stay below `2^53`. `statistics.beyond_max`
    is `refuse` (default; stops the run on an out-of-bound finite sample) or `count`
    (tallies it in `beyond`).
  - `sums` takes `quantities` (1–16), optional `products: [[a, b], ...]` (squares as
    `[a, a]`), `reference` (a `statistics.references` entry `{grid, [depth_bins], file,
    u, v}`, required with `u_eddy`/`v_eddy` and refused without), optional `every_steps`
    (main cost lever) and `min_follow_up_days`. `status` is always `alive`.
- **Static fields and `field_events`:**
  - `statistics.fields.<name>: {grid, file, var}` holds a static field on a `lonlat`
    grid (2-D `(lat, lon)` or 3-D `(field, lat, lon)` for multiple entries; coordinates
    must match the grid's cell centres; HEALPix fields are refused for `field_events`
    because pixel steps follow pixel edges).
  - `field_events` takes `field`, `levels` (default `[0.0]`, 1–1024 strictly
    increasing), and at least one of `holds` (1–16 entries `{offset: D >= 0, days: T >= 0,
    hold: side | offset, candidate: first | any, log: true | false}`; `hold: offset`
    needs `offset > 0`; `candidate: any` needs `hold: offset`) and `stream` (`false` |
    `true` | `{offsets: [...], sample: p, seed: s}`; `sample < 1` needs `seed`,
    `sample == 1` refuses `seed`). With `holds` and `label` in `by`,
    `label_per_entry: true` reads entry `k`'s label from layer `k` (requires layers equal
    to entries) and drops the `layer` dim. Keep `log: false` on `days: 0` sensitivity
    holds (they confirm far more events than multi-day holds) and use
    `stream: {sample: p, seed: s}` when exploring thresholds.
  - **Sizing `pending_capacity`** (default `1.0` records per particle; allocated only
    when at least one hold has `days > 0`): a particle can wait on several levels and
    offsets at once. On the 17-level × 3-offset benchmark with a 1-day hold, step 7
    already needed 1.17 records per particle and the default `1.0` stopped the run with
    the resume hint — that benchmark uses `4.0`. Size above the expected simultaneous
    active holds per particle (check the high-water line printed per generation in a
    probe); if a run stops on capacity, resume from the last restart with a larger
    `pending_capacity` — it is excluded from the compatibility record.
- **Row properties and `horizon_crossings` rows:** `horizon_crossings` also accepts
  `log: true`; `crossings` (`log: true`), `horizon_crossings` (`log: true`), and
  `field_events` (`log: true` or `stream`) accept `log_properties: [<names>]` from
  `u`, `v`, `w` and `statistics.variables`, written as float64 `prop_<name>` interpolated
  to the event's `(g, frac)` instant in physical flow sign (no `quantities` entry needed).
- Particle weights: `statistics.weights: {quantum: 0.001, units: Sv}` plus
  `weighted: true` on the items that should sum them; the weight is the FIFTH seed
  column (`lon lat depth release_sec weight`, depth and release_sec written, 0
  allowed). Each weight is rounded to whole quanta: a weight ≥ 2⁵³ quanta, or a
  non-zero weight that rounds to 0, is refused — pick the quantum from the smallest
  and largest weight. `weighted` without `weights`, and `weights` without a
  weighted item, are refused at load.
- `trajectories: {every_nth: N}` keeps global indices divisible by N: on a seed file
  written as a grid row by row, pick N with no common factor with the row length
  (or sort the seeds with `utils/sort_seeds.py`), or the kept tracks form stripes.
- The store goes to `<trajectory stem>_stats.zarr` (set `statistics.output_path`,
  ending in `.zarr`, when the run writes no trajectories); with `checkpoint_freq > 0`
  the restart `<store without .zarr>_restart.nc` (e.g. `tracks_stats_restart.nc`)
  lies beside it. Any of `variables`, `quantities`, `beyond_max`, `fields`, `references`,
  `sums`, `field_events`, `log_properties` or `horizon_crossings` `log` writes store
  format 2; a section without them keeps format 1 byte for byte.
- Check with `kelp info config.yaml`: it validates field and reference shapes and
  coordinates, prints each input's shape and bytes, the items' bins, quanta (`sums`),
  levels/holds/distinct values/state/rows/`pending_capacity` (`field_events`), row
  properties, `snapshots` ages against a configured `numerics.dt`, the `weights:` line
  from the seed file, and `statistics.variables` (with HEALPix store assignments). The
  run prints the peak memory — including item scratch, sampler scratch, and resident
  snapshots (two per added `statistics.variables` scalar) — and refuses above
  `statistics.max_memory_gb` (8 GiB by default).
- Every key: `docs/configuration.md` §7; what is counted and how to read it:
  `docs/statistics.md`; template: `examples/config_statistics.yaml`.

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
   assert gb < QUOTA_GB, f"{gb:.0f} GB of trajectory output vs quota {QUOTA_GB} GB — raise output_freq only if the brief leaves the cadence free, else ask the owner"`.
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

- Every key spelled exactly as in `docs/configuration.md`? (silent-drop risk; the
  `statistics:` section refuses unknown keys instead)
- All five sections present, empty ones as `{}`?
- Files pinned explicitly, or is directory discovery intentional and the
  directory clean?
- `time_averaging` set explicitly — or, for stamps that are not the window end, `time_stamp` +
  `time_window` in its place (absent for `fesom14` and next to the stamp options)?
- dt ↔ `temporal_interp` consistent (discrete mode wants dt = file step)?
- 3D: W variable actually resolves (`var_w` or `w`/`wo`/`wvel` for FESOM2,
  `w` = `Wvel` for FESOM-C — `w_cart` is refused), and its sign convention
  is the file's: `mode.w_positive` written, with the sign-check number in a
  comment (`auto` falls back to the family default when the file has no
  `positive` attribute, and that fallback is not a decision; `down` for
  `utils/reconstruct_w.py` output written before 2026-09-23), `max_levels` ≥ 2?
- Cross-key constraints from step 4 above?
- Paths correct *relative to the config file location*? (absolute in generated configs)
- Generated by a script and re-validated with `load_config` (resolved fields =
  intended values AND types)? No optional variable declared that the store lacks?
- Pulsed: `n_steps` computed from the formula above; `checkpoint_freq > 0`;
  `track_failure_reason: true`? Beaching on a coastal mesh: rim counted, gates
  consistent, `zone_depth` a plain decimal?
