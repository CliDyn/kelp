# What the arrays of the trajectory output mean

Authoritative description: `docs/io_and_time/output.md` §5, `docs/io_and_time/restarts.md` §6. Which format: `ds.attrs["kelp_output_format"] == 2`
(release 1.0 on); no such attribute and a record dimension `obs` = format 1 (every older store).

- `lon, lat, z, status` have shape `(trajectory, time)`; `time(time)` and `trajectory(trajectory)`
  are coordinate variables. `trajectory` holds GLOBAL ids (`particle_offset + i` in a shard;
  in a file thinned by `statistics.trajectories` only the kept ids — the multiples of N for
  `{every_nth: N}`, ids chosen by a hash for `{sample: p, seed: s}` (irregular, about
  `p * P` of them; `statistics_trajectories = "sample:p:seed"`) — with `n_particles_run`
  in the attributes: key per-particle data such as a seed row or a pulse by these ids,
  never by position, and never assume a regular spacing).
- `z` is depth, **positive-down metres** — take `abs()` if you only want magnitude.
- `status`: **ALIVE = 1, BEACHED = 2, OUTSIDE = 3, NOT_RELEASED = 4**, **EXPIRED = 5** only in
  a run with `time.max_age_days` (the store's global attribute `max_age_steps` and the
  `flag_values` of `status` then list it), and module statuses **SURFACED = 6, SETTLED = 7,
  RETIRED = 8** when declared by the run's physics modules (listed in `status` `flag_values` /
  `flag_meanings`). Similarly, `failure_reason` carries codes `0..4` plus any module-declared
  codes in `5..12` (`ICE_ABSENT = 5`, `LANDFAST = 9`, `FROZEN_IN = 11` for `modules.sea_ice`; `MELTED = 6`, `GROUNDED = 10`, `ICEBERG = 12` for `modules.iceberg`; `MORTALITY = 7` for `modules.bgc_traits` with `retire_below`) in `flag_values` /
  `flag_meanings`. Filter to `status == ALIVE` for presence maps / live
  paths; an iceberg is never ALIVE: take SURFACED (drifting) and SETTLED (aground). Positions of not-yet-released particles are NaN; dead, beached, settled, and retired
  particles keep their frozen last position. An expired particle is alive through age `max_age_steps` (its last step of
  motion), shows status 5 at its final position in the first record after that, and has NaN
  positions in every later record: take its end position from that first status-5 record (or from
  the last finite position), never from the last record.
- `time`: seconds since the forcing's first RAW record (with `mesh.type: fesom14` or the stamp options
  `data.time_stamp` / `time_window`: its first RESOLVED instant), at the END of the recorded step, in BOTH
  time modes; `units = "seconds since <that record>"` + `calendar`. xarray decodes it to dates by
  default (cftime objects for `noleap`/`360_day`; `ds.sel(time="2005-03-01")` works); for
  arithmetic in seconds open with `decode_times=False` (`units` then sits in `.attrs`;
  `load_trajectories`, netCDF4 and zarr return raw seconds anyway). A forcing without a calendar
  epoch gives `units = "seconds"` and a `time_origin` attribute: seconds, no dates. Under
  `on_exhausted: cycle` the clock does not wrap (`forcing_cycle_period` attribute).
  - The record after global step `g` is `T_g0 + (g + 1)·dt·time_dir`, `T_g0` = the start of the
    whole run in those seconds: the `start_date` instant (interpolated mode), else the time of
    record `start_time_idx` (its window centre under `time_averaging: mean`), in both modes.
    So the run's last record time is `T_g0 + n_last·dt·time_dir`, `n_last` = the last multiple of
    `output_freq` ≤ `n_steps`. Cadence = `median(diff(time))`, seconds.
- **Release: `release_lon`, `release_lat` (geographic), `release_z` (m, positive down),
  `release_time` (the instant the particle starts moving), dims `(trajectory,)`** — the origin of
  every displacement and every age; the first record is one output interval AFTER release, so
  never use it, and no seed file is needed. Every chain segment carries the same values.
  `release_time` is the schedule rounded to `dt` and never NaN (a particle never activated has
  one after the last record); the positions are NaN only after a resume from a pre-format-2 restart.
- `vel_u, vel_v, vel_w` = the FLOW velocity (same sign forward and backward) the integrator evaluated
  at the step's START position and time (`rk45`: at the end of its last accepted substep; in a
  pure sea-ice run in discrete mode, stage 1's masked velocity from the end-of-step record at the
  step-start position); NaN unless the particle was ALIVE through the whole step
  (or SURFACED for `vel_u`/`vel_v`; NaN on dying records and for dead, beached, settled, retired or not-released particles); no `vel_w` in 2-D. With the global attribute `moving_layers = "yes"` (3-D NEMO, Oceananigans, MOM6, MITgcm, always for ROMS), `z` counts from the moving sea surface and `vel_w` is the flow through the moving layers, not dz/dt. Sampled fields (`sample_vars`)
  are at the record's instant (discrete mode: the forcing record at the end of the step) and are NaN outside the mobile set (`ALIVE` or `SURFACED`).
- **Module properties and 1-D trajectory summaries:**
  - *Record-scope properties* (e.g. `w_sink` from `modules.buoyancy`, `bf_a`/`bf_r_tot`/`bf_rho_tot`/`bf_w` from `modules.biofouling`, `rs_s`/`rs_w` from `modules.regulated_sinking`, velocities in m/s positive down; `bgc_n` from `modules.bgc_traits`, super-individual count; `berg_length`/`berg_width`/`berg_thickness`/`berg_draft`/`berg_water_depth` in m, `berg_mass` in kg and the cumulative `berg_melt_basal`/`berg_melt_side`/`berg_melt_erosion` and (when breakup is on) `berg_calved` in quanta (times the attribute `iceberg_mass_quantum_kg` = kg; exact identity `berg_q0 == berg_mass/q + basal + side + erosion + calved`) from `modules.iceberg` (version `"1"`, 144 / 152 / 176 B/particle; `huth2022` keeps `berg_foot*` in restarts only); its `berg_dmelt` is the melt of the one step that ends at the record (never calved mass), so for totals take the cumulative ones, and use `utils/iceberg_seeds.py` to seed fragment and meltwater follow-up runs; `comment = "per-particle module property"`):
    each written float property of a configured module (`scope="record"`) is a `(trajectory, time)` variable holding the
    particle's own value (constant in prescribed-speed `buoyancy`, or updated each `ALIVE` step from the water state in settling-law mode; frozen at capture on non-`ALIVE` statuses; physical sign unchanged in backward runs). It
    is finite wherever the record's position is finite (`ALIVE`, `SURFACED`, `SETTLED`, `RETIRED`,
    `BEACHED`, `OUTSIDE`, and `EXPIRED` on its first record at or after retirement) and NaN only
    where the position is NaN (`NOT_RELEASED`, and `EXPIRED` on later records).
  - *Trajectory-scope summaries* (e.g. in `modules.sea_ice` `mode: pure`: `ice_end_n`,
    `ice_end_conc`, `ice_end_kind`, optional `landfast_*`, `year_class`; in `mode: two_state`:
    `ice_entry_*`, `ice_exit_*`, optional `ice_entries`/`ice_releases`/`ice_forced_releases`/
    `ice_deferred_entries`/`ice_deferred_releases`/`landfast_exits`/`water_to_other`/
    `ice_to_other`/`other_to_water`, `landfast_*`; in either mode with `diagnostics: true`:
    `ice_time_in`, `ice_conc_min`, and optional `ice_thick_max` with `-1.0` sentinels, plus
    `ice_conc_release`, `ice_thick_release`, `ice_thick_end` in pure mode;
    `stokes_missing_steps` from `modules.stokes` with `on_missing: zero`; or
    `bgc_invalid_rate_steps` from `modules.bgc_traits` in sampled modes; or
    `buoyancy_invalid_ts_steps` and `buoyancy_layer_cross_steps` from `modules.buoyancy` with a
    settling `law` and sampled water, or `bf_invalid_ts_steps`, `bf_invalid_bgc_steps`, and
    `bf_layer_cross_steps` from `modules.biofouling`, or `rs_invalid_din_steps` and
    `rs_layer_cross_steps` from `modules.regulated_sinking`, or `berg_scale`, `berg_q0`, and
    `berg_n_grounded`/`berg_n_refloated`/`berg_n_capsized`/`berg_n_held`/`berg_n_slid`/`berg_n_locked`/`berg_n_no_wind`/
    `berg_n_no_water`/`berg_n_no_ice`/`berg_n_no_bed` from `modules.iceberg`): 1-D `(trajectory,)` variables in their declared dtype (unaffected by
    `numerics.output_float32: true`, no `coordinates` attribute; integer summaries may carry CF
    `flag_values`/`flag_meanings` such as `ice_end_kind` `0 none 1 threshold 2 all_masked`). Written
    at checkpoints, restored on resume reopen, and written at loop finish; read once per store (no
    time loop needed). In `xr.concat` across chain segments with `data_vars="minimal"`, check that
    the last segment holds the final summary values (each segment writes its own end-of-segment
    values).
- **Precision:** a store with the global attribute `output_float32 = 1` (run with
  `numerics.output_float32: true`) holds `lon`, `lat`, `z`, `vel_*`, the sampled fields and any
  written module properties as float32, each the rounded float64 value of the run (`time`,
  `release_*` and `restart_*` stay float64). The rounding is at most 0.85 m in longitude beyond
  ±128°, 0.42 m in latitude beyond ±64° and 0.24 mm in depth at 4–8 km; velocities, sampled fields
  and module properties keep about 7 significant digits. Cast to float64 before long sums or
  differences, and do not read separations or displacements below about a metre from such a store;
  the run itself and its statistics store computed in float64 (so a `float32`
  trajectory record of `bgc_n` or another dynamic weights property is not the
  exact `float64` weight quantised by the statistics store).
- `restart_*` variables exist only after a first checkpoint (`load_restart` raises `ValueError`
  without a valid one) — a generic reader skips them.
- xarray loads `lat`, `lon`, `z` as COORDINATES of `status`, the sampled fields and written module
  properties (their `coordinates` attribute): `.load()` on one of them reads the positions too —
  on a big store take `.values` of the one variable, or open with `decode_coords=False`.
- **Format 1** (no `kelp_output_format`, dim `obs`): `time` has no epoch (`"seconds or file
  index"`) — interpolated mode: seconds since the forcing's first raw record (dates = that
  timestamp + seconds); DISCRETE mode: the forcing RECORD INDEX of the step's start, not seconds
  (last record `start_time_idx + (n_last − 1)·time_dir`). No `release_*`: the release position
  is the seed file's row (by `sid` in a pulsed run), the release record the first non-NaN
  record. `vel_w` = 0 in 2-D, the death record keeps a velocity
  (0 afterwards), backward runs store the time-reversed velocity; discrete sampled fields lag one
  record; `restart_*` always present (9.97e36 NetCDF / 0 Zarr without a checkpoint — read them
  only when `restart_valid == 1`).
- Backend by extension: `.nc` (NetCDF4 = HDF5) holds an exclusive lock and is
  **unreadable by other processes until the run closes it**; `.zarr` is
  lock-free and **readable mid-run**. Prefer `.zarr` for live inspection.
