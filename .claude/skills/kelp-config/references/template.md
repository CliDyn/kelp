# Template of a configuration

Copy, set the paths, delete what the run does not need.

```yaml
mode:
  Fdrift2D: true          # 3D: Fdrift2D: false, Fdrift3D: true
  time_dir: 1.0           # -1.0 = backward
  # var_u: u              # set when the dataset uses non-default names
  # var_v: v
  # var_w: w              # 3D: FESOM2 (w/wo/wvel), FESOM-C (w) and FVCOM (omega) refuse missing W before any output and in kelp info
  # w_source: zero        # 3-D without a vertical velocity: the water does not move up or down; only when the owner agrees (docs/vertical/w.md §3.1)
  w_positive: auto        # 3-D, file without a `positive` attribute: replace auto by up/down from the kelp-run step-4 sign check (w_sign.py); command.sh refuses auto. Unset where the reader computes w (NEMO cgrid, MITgcm, Oceananigans, MOM6, ICON-O, ROMS) and for FVCOM
  # uv_vertical: linear   # 3-D: u and v linear in depth instead of constant in a layer (docs/vertical/uv_in_depth.md); fesom14: leave unset
  # var_eta: ssh          # ONLY if the store has it: declaring it makes it required
  # max_levels: null      # 3D: null = full column; N inserts an artificial bottom at interface N
  track_failure_reason: true  # per-particle cause of death (crop edge vs interpolation failure); cheap
  # sample_vars: [temp, salt]   # node- or cell-based scalars sampled along tracks

numerics:
  dt: 3600.0              # seconds; omit for auto-detect from the file
  integrator: rk2         # euler / rk2 / rk4
  prefetch_size: 8        # >= 2 keeps reads overlapped on multi-year / 3-D input; pchip needs >= 4; shared_fields_dir forces 1
  prefetch_background: 1  # the next record (window) is read by a helper thread while the steps run; bit-identical; holds one snapshot (with prefetch_size > 1 one window) more: 0 when memory is short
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
  # elem_search: null        # auto: walk on C-grid side-velocity meshes, local elsewhere (bit-identical); choose walk on unfused paths, local on whole-step fused kernels; docs/localization.md
  # periodic_lon: [0.0, 10.0] # idealized channels ONLY: post-step fold into the window; the MESH must carry a ghost band past the window (fold adds no seam connectivity); window strictly inside (-180,180); rejects mesh.rotation; periodic_lat likewise for doubly-periodic boxes
  # output_flush_every: 0  # NetCDF only: buffer N records then close/reopen so the file is readable MID-RUN (0 = held open until close; .zarr is already lock-free)
  # big-mesh I/O (default off = byte-identical; halve memory + bulk-read):
  velocity_float32: false  # a MEMORY knob only — the step is 15–20 % SLOWER; never set it to make a run faster
  # NOTE mesh.rotation + diffusion: use ISOTROPIC Kh (kh_zonal == kh_meridional; equal fields for em/m1) — an unequal pair is applied along the ROTATED axes and the run warns (docs/coordinate_frame.md §3). Spatially-varying-but-isotropic Kh is fine.
  # EXAMPLE ONLY (add Kh only when the task asks for horizontal spreading; vertical mixing alone = kh 0.0):
  # diffusion: {enabled: true, scheme: uniform, kh_zonal: 100.0,
  #             kh_meridional: 100.0, seed: 42}

mesh:
  type: fesom2            # fesom2 / fesom14 / fesomc / fvcom / healpix / nemo / mitgcm / oceananigans / mom6 / icon / roms / lonlat_centre
  meshpath: path/to/fesom.mesh.diag.nc
  # wet_mask_vars: [uo, vo] # healpix only: build the wet mask from record 0 of meshpath (required for pure sea-ice HEALPix runs)
  # rotation: fesom2      # default when the release or the expected drift reaches poleward of 60 °N/S (not for fesomc, fvcom and NEMO tpoint): the lon/lat metric degenerates near the pole; output stays geographic
  # grid_hash_cell_size: 0.5   # speed only: nodes per nearest-node hash window — pick with utils/check_grid_hash_cell.py
  # exact_nearest: true        # default true: the anchor is exact for any cell
  # moving_layers: off         # NEMO cgrid and Oceananigans: auto by default; MITgcm 3-D: rstar | off, set it from the namelist; not a key of ROMS and MOM6 (their layers always move) and of ICON-O (at rest)
  # rho0: 1035.0              # MOM6 with umo, vmo only: RHO_0 of the run (skill kelp-mom6)
  # nemo_side_thickness: layer # NEMO cgrid with moving layers and no e3u, e3v in the files: layer | column, by the NEMO version (kelp-nemo)

data:
  ncinput:    path/to/u.fesom.1958.nc     # pin files explicitly
  ncinput_v:  path/to/v.fesom.1958.nc
  # ncinput_w: path/to/w.fesom.1958.nc    # 3D only
  # HEALPix: ncinput = u's store; ncinput_v / ncinput_w = the ONE store holding v / w (same time axis and cells; a list is refused)
  # ncinput_w: path/to/w.zarr              # HEALPix 3-D: e.g. utils/reconstruct_w_healpix.py output for a store without w
  # ncinput_scalars: path/to/ts.zarr       # HEALPix, NEMO cgrid, MITgcm, Oceananigans, MOM6, ICON-O, ROMS, lonlat_centre: separate store(s)/file(s)/glob(s) for sample_vars, statistics.variables, module primary scalars, HEALPix dry_mask_var, diffusion.var_kh, and diffusion.var_az
  inicloud:   particles.dat                # lon lat [depth] [release_sec] [weight] [cluster] [extra >= 7 for modules]   (weight: static statistics.weights, or optional start weight for modules.bgc_traits / modules.oil; cluster: statistics.pairs; extra: e.g. modules.buoyancy / modules.windage seed_column)
  output_path: trajectories.zarr           # .zarr or .nc; empty = in-memory; a run without --resume REPLACES an existing one
  time_averaging: mean    # ALWAYS set: mean (averages stamped at the window END) / instant (snapshots) — stamps at the window START: time_stamp: start + time_window: calendar_day instead; NEMO means (stamps at the CENTRE): time_stamp: centre + time_window: calendar_day / calendar_month / 5 d instead; lonlat_centre: time_stamp + time_window required; fesom14: leave unset (refused)
  # fill_gaps: false      # a missing record stops the run; true: a straight line in time across the gap — the owner's choice, name it in the handback; docs/io_and_time/time_axis.md §3
  # aux_streams: ...      # optional auxiliary forcing streams (cf_latlon / fesom2 / fesom14 / fvcom / healpix; the reader of a C-grid run for its sea ice) for physics modules; docs/aux_streams.md
  # eddy_velocity: ...    # FESOM2 3-D on a coarse mesh, questions of years: {path, axes}; axes is asked, never guessed; docs/eddy_velocity.md
  # ts_convention: eos80  # eos80 (default: potential T + practical S: FESOM2, FESOM 1.4, FESOM-C, ROMS, NEMO ln_eos80, MITgcm) or teos10 (CT + SA: NEMO ln_teos10, MITgcm or Oceananigans with TEOS-10); read by statistics.derived and by modules declaring reads_ts_convention() (e.g. modules.buoyancy with law, modules.biofouling); set from the model run's namelist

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
