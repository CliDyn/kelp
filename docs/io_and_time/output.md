# The trajectory file (output format 2)

> **Covers:** layout, time, release variables, and how to read the file.
> **Index of the guide:** [io_and_time.md](../io_and_time.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/writers.py:TrajectoryWriter`, `src/kelp/tracking.py:_record_clock_origin`, `src/kelp/tracking.py:_release_arrays`, `tests/test_property_output_config.py`, `tests/test_property_output_runs.py`, `tests/test_property_output_consumers.py`.

## §5 Writing trajectories (output format 2)

`TrajectoryWriter` is a **streaming** writer: it writes the output as the run
goes rather than holding the whole run in memory, so the memory footprint stays
flat regardless of how long the run is. NetCDF appends each record (or, with
`output_flush_every: N`, each batch of N); Zarr buffers records in memory and
writes one whole chunk of records (up to 256) at a time, so a reader sees — and
a killed run keeps — only the flushed chunks; checkpoints and `close()` flush the
buffer. The on-disk format is chosen by the
output file's extension — `.nc` writes compressed NetCDF4 with an unlimited
record dimension, `.zarr` writes a chunked Zarr store. A Zarr
store chunks each `(trajectory, time)` variable `(traj_chunk, obs_chunk)`:
runs up to 500 000 particles keep the whole trajectory axis in one block
(the historical layout), larger runs split it into 500 000-particle blocks
so that a chunk stays near ~4 MB and reading a COMPACT subset of
particles touches only its blocks instead of full columns (scattered
subsets may still touch all blocks — TODO 5.4); the record width of a chunk
adapts to the block size. Both back ends share
one API: `open()`, `append(state, time_value, sampled)` once per output step,
`write_checkpoint(...)` for restarts ([§6](restarts.md)), and `close()`; it also works as a
context manager. Three setters complete the schema; `run_single_realization`
calls them once at its start: `set_time_units(...)` (the epoch and calendar of
`time`, §5.2), `write_release(...)` (the release variables, §5.3) and
`set_trajectory_ids(...)` (the particle identifiers of a shard).

**Output format 2.** Every file this version writes carries the global
attribute `kelp_output_format = 2`. A file without that attribute is a
**format-1** file, written by an engine before release 1.0; [§5.9](output_details.md) says how the two
differ and how old files are read. Format 2 follows the CF conventions for
trajectories (CF = Climate and Forecast metadata conventions; a "trajectory" is
one of its discrete sampling geometries), so xarray, ncview and other CF tools
read the time as dates and know which variables are positions.

### 5.1 Layout

The file has two dimensions. **`trajectory`** has one entry per particle and a
fixed length. **`time`** has one entry per record and grows as the run writes
(unlimited in NetCDF, resized in Zarr). Every per-record variable has the
dimensions `(trajectory, time)`, so one row is the track of one particle.
`trajectory(trajectory)` and `time(time)` are **coordinate variables** — a
variable with the same name as its dimension, which tools use to label that
axis.

| variable | dimensions | type | present | units and main attributes |
|---|---|---|---|---|
| `trajectory` | `(trajectory)` | int32 | always | `cf_role = "trajectory_id"`, `long_name = "particle ID"`; values `particle_offset + 0 … P−1` (the global index of the particle in the whole release, also in a shard); int32, so a release holds at most 2³¹−1 particles (the writer and the shard merge refuse larger IDs) |
| `time` | `(time)` | float64 | always | seconds; the time at the end of the recorded step; epoch, calendar and the no-epoch case in §5.2 |
| `lon` | `(trajectory, time)` | float64 | always | `standard_name = "longitude"`, `units = "degrees_east"`, -180 .. 180 also for seeds given in 0 .. 360; fill NaN |
| `lat` | `(trajectory, time)` | float64 | always | `standard_name = "latitude"`, `units = "degrees_north"`; fill NaN |
| `z` | `(trajectory, time)` | float64 | always | `standard_name = "depth"`, `units = "m"`, `positive = "down"`; 0 in 2-D; fill NaN; `comment = "metres below the moving surface"` in a run whose layers move with the sea surface ([nemo/moving_layers.md](../nemo/moving_layers.md)). On FESOM-C `z` counts from the moving surface too, without the comment |
| `status` | `(trajectory, time)` | int32 | always | `flag_values = 1 2 3 4`, `flag_meanings = "alive beached outside not_released"` (`outside`: left the ocean mesh, or left the area of a forcing file its drift needs, [surface_drift/missing_data.md](../surface_drift/missing_data.md) §4.1), `coordinates = "lat lon z"`; with `time.max_age_days`, `5` (`expired`) is added; in a run whose modules declare `surfaced` (`6`), `settled` (`7`) or `retired` (`8`), `flag_values` and `flag_meanings` list exactly the run's declared codes in sorted order (`TrajectoryWriter.declare_statuses`) |
| `failure_reason` | `(trajectory, time)` | int8 | `mode.track_failure_reason: true`, or when the run's modules need failure reasons | `flag_values = 0 … 4` (`none interpolation_failed out_of_bounds surface_hit bottom_hit`), plus any codes in 5–12 declared by the run's modules in sorted order (`TrajectoryWriter.declare_reasons`, e.g. `5` `ice_absent`, `9` `landfast`, and `11` `frozen_in` for `modules.sea_ice`, or `6` `melted`, `10` `grounded`, and `12` `iceberg` for `modules.iceberg`), `coordinates = "lat lon z"`; `long_name` is `particle failure reason`, and `reason of the particle's status` in a run whose modules declare `surfaced`, `settled` or `retired` (there a reason need not be a failure: `settled` has `bottom_hit`); fill 0 (none) in Zarr, while NetCDF omits `_FillValue` and writes explicit zeros so xarray does not mask `NONE` (0) |
| `vel_u`, `vel_v` | `(trajectory, time)` | float64 | when a record carries velocities (from the first record of a tracking run) | `units = "m s-1"`, a `long_name` that says what they hold in this run and a `comment` on the instant ([§5.4](output_details.md)), no `coordinates`; fill NaN |
| `vel_w` | `(trajectory, time)` | float64 | 3-D runs only | as `vel_u`; positive down |
| sampled fields (`temp`, …) | `(trajectory, time)` | float64 | `mode.sample_vars` | the source variable's `units` and `long_name`, `coordinates = "lat lon z"`, a `comment` on the sampling instant ([§5.5](output_details.md)); fill NaN |
| module properties (`w_sink`, …) | `(trajectory, time)` | float64 | when a configured module declares a record-scope float property with `to_write=True` (the default; e.g. `w_sink` from `modules.buoyancy`) | the spec's `units`, `standard_name` and `long_name` when set, `comment = "per-particle module property"`, `coordinates = "lat lon z"`; fill NaN; declared up front (`TrajectoryWriter.declare_properties`) and masked to NaN for dormant and hidden-expired rows by `mask_dormant_for_record` ([§5.5](output_details.md)) |
| trajectory summaries (`ice_end_n`, …) | `(trajectory)` | declared dtype (`int8`/`uint8`/`int32`/`int64`/`float32`/`float64`) | when a configured module declares a `scope="trajectory"` property (e.g. `ice_end_*`, `landfast_*`, `year_class` from `modules.sea_ice`) | the property's `units`, `standard_name`, `long_name`, `comment`, and optional integer `flag_values`/`flag_meanings`; no `coordinates`, no `_FillValue`; always in its declared dtype (unaffected by `numerics.output_float32: true`); declared up front (`TrajectoryWriter.declare_summaries`) and written at checkpoints, resume reopen, and loop finish ([§5.5](output_details.md)) |
| `release_lon` | `(trajectory)` | float64 | written by `run_single_realization` | `units = "degrees_east"`; fill NaN |
| `release_lat` | `(trajectory)` | float64 | as above | `units = "degrees_north"`; fill NaN |
| `release_z` | `(trajectory)` | float64 | as above | `units = "m"`, depth positive down; fill NaN |
| `release_time` | `(trajectory)` | float64 | as above | the `units` and `calendar` of `time`; never NaN |
| `restart_*` | `(trajectory)` or one value | — | only after the first checkpoint (outside resume mode) | [§6](restarts.md) |
| `kelp_run_record` (global attr) | — | str (JSON) | resume mode only | canonical run record checked on reopen ([§6](restarts.md); `outputs.statistics` carries `derived.<name>.ts_convention` only when `data.ts_convention: teos10` with `statistics.derived`); ignored and dropped by `utils/concat_trajectories.py` |

The release variables have a `long_name` and `units` but no `standard_name`.
The global attributes are
`Conventions = "CF-1.8"`, `featureType = "trajectory"`, `kelp_output_format = 2`
(an int32 in NetCDF, a JSON integer in Zarr), `history`, and the provenance
attributes of [§5.8](output_details.md). Both back ends write the same attributes.

**float32 records (`numerics.output_float32: true`).** The types in the table are
those of the default. With the key the writer stores `lon`, `lat`, `z`, `vel_u`,
`vel_v`, `vel_w`, every sampled field and every written module property as float32: each value is the float32
rounding of the float64 value the run computed, and the run itself computes in
float64, so the particles move exactly as in the run without the key. `time`, the
`release_*` variables, the restart block, the standalone restart file ([§6](restarts.md)) and the
statistics store stay float64; integer variables (`status`, `failure_reason`,
`trajectory`) are unchanged. The file carries the global attribute
`output_float32 = 1`; the fill value stays NaN, and Zarr chunks keep the shapes of
the float64 file (half the bytes per chunk). The record variables take half the
space on disk, uncompressed, and half the memory when they are read back. The rounding bounds of
a stored value (half the float32 spacing) are: longitude at most 0.85 m beyond
±128°, latitude at most 0.42 m beyond ±64°, depth at most 0.24 mm at 4–8 km, and a
relative 6e-8 for velocities, sampled fields and module properties; so a float32 file does not serve
differences of positions below a metre (separations of close pairs, dt
convergence tests), for which the default stays float64. `load_trajectories`
returns float32 arrays from such a file. A store is continued only with the
precision it was written with: `TrajectoryWriter.reopen` refuses a store of the
other precision; in resume mode the key is part of the run record (`outputs`
section, `trajectory_dtype: float32`, present only when the key is set, so the
record of a run without it is unchanged), and a job that flips it is refused
while `kelp info --resume` reports the run as not resumable; `--stop-every` legs
and wall-clock resumes continue a float32 store bit for bit.
`utils/concat_trajectories.py` refuses shards written with different precisions
and names the variable. The key is not the same as `numerics.velocity_float32`,
which concerns the velocities read from the forcing.

**Fill values.** A **fill value** is the number a variable holds where nothing
was written. It is NaN for `lon/lat/z`, the velocities, the sampled fields, the
written module properties and the release variables; for `failure_reason`, Zarr
uses fill 0 (none), whereas NetCDF deliberately omits `_FillValue` (writing
explicit zeros for earlier or missing records) so that xarray does not mask
`NONE` (0) entries as missing. The positions of a particle that is not yet released are
written as NaN (its `status` stays 4, not_released). In a run with
`time.max_age_days`, a particle that has reached its maximum age has status 5
(expired) from the first record after its retirement step on: that record still
holds its final position and any written module properties (velocities and
sampled fields NaN, as for any particle that was not drifting through the step),
and every later record holds NaN positions, velocities, sampled fields and
module properties with status 5 (the status code exists only in such runs;
[configuration/time.md](../configuration/time.md) §6). With `numerics.output_freq > 1` the record that keeps
the final position is the first one written at or after the retirement step. The
writer creates `failure_reason` and the sampled fields **lazily**, the first
time a record carries them, so a run without the feature has no empty variable.
The velocities (`vel_u`, `vel_v`; `vel_w` in a 3-D run) and any written module
properties (`TrajectoryWriter.declare_properties`) are created when the run
starts, before the first record, so every file of a run — each realization, each
chain segment, each shard, and even a leg that writes no record — has the same
variables, even when every particle is dead or not yet released (a direct
`TrajectoryWriter` user without `declare_velocity` still gets the velocities at
the first record that carries a velocity). On resume into a store that already
holds records, a written module property missing from that store is refused by
`TrajectoryWriter.reopen` (it is given the names of the written properties)
before any byte of the store changes, also before the records past the
checkpoint are truncated, so no store ever mixes records with and without the
property; `declare_properties` refuses the same store when a direct caller
reopened it without the names. A lazily created variable reads its
fill value in the records before it existed, and a later record that does not
carry it writes the fill value too. (In format 1 a NetCDF velocity variable
that missed a record read 9.97e36 there — the NetCDF default fill.)

### 5.2 Time

**Values.** `time` holds seconds in both time modes. The origin `T0` is the
first **raw** record of the forcing time axis (`ds["time"][0]`), the origin
`extract_time_info` measures from ([§3](time_axis.md)). Under `time_averaging: mean` the run
reads midpoint-shifted times; the labels follow them, but the origin does not
move, so the dates are the window centres. For `fesom14` and with the stamp
options the dataset's axis already holds the resolved instants, so `T0` is the
first record's resolved time (the centre of its window for a mean).

**The forcing's own clock.** KELP keeps the clock of the forcing and converts
no time zones: the output dates repeat the forcing's timestamps. CF time and
the model files carry no zone; if a hand-built dataset gives timestamps with a
time zone (Python datetimes with `tzinfo`), the zone is dropped and the epoch
repeats their wall-clock value (`03:00+03:00` → `seconds since … 03:00:00`).
Convert such timestamps yourself if the output must be in UTC.

**One formula for both modes.** The record written after global step `g` (the
step counter that starts at 0 with the run and keeps counting across restarts)
holds

```
time = T_g0 + (g + 1) · dt · direction
```

where `direction` is `time_dir` (+1 forward, −1 backward) and `T_g0` is the
time at which global step 0 started — for a resumed call (`start_step_i > 0`),
the start of the whole run, not of this segment:

- **interpolated mode** (`temporal_interp: true`):
  `T_g0 = t_first − start_step_i · dt · direction`, where `t_first`, the time
  at which this call's first step starts, is `sim_time_start` when it is given
  (a `start_date`, or a chain driver), otherwise `file_times[start_time_idx]`;
- **discrete mode**: the time of the record where global step 0 started,
  `T_g0 = file_times[start_time_idx − start_step_i · direction]` (a single
  cycled record repeats with period `dt`: `file_times[0] + idx · dt`), on the axis
  the run reads — `run_tracking` passes the midpoint-shifted axis under
  `mean`; a direct caller who passes no `file_times` gets the dataset's own,
  unshifted axis. Anchoring on the run's first record rather than this
  segment's keeps the labels independent of the chain cuts even when the
  record spacing differs slightly from `dt` ([§3](time_axis.md) allows a small tolerance).
  `sim_time_start` is ignored in discrete mode, because the reads follow
  `start_time_idx` and the label must too. With `on_exhausted: cycle` an index
  beyond the last record counts whole forcing periods. Without a usable axis
  `T_g0 = (start_time_idx − start_step_i · direction) · dt`.

So a label is the time at the **end** of the recorded step, and backward runs
count down. Example: hourly snapshots (`time_averaging: instant`) whose first
record is 2005-01-01 00:00; a forward run from `start_time_idx = 2` with
`dt = 3600` s has `T_g0` = 7 200 s and writes its first record at
`T_g0 + dt` = 10 800 s, which reads as 2005-01-01 03:00.

The labels do not depend on how a run is cut into chain segments, because they
are computed from the global step and the start of the whole run (up to the
rounding of a `t_first` that a driver computes; the resume recipe is in [§6](restarts.md)).
The internal clock of the interpolated mode, which picks the snapshots to
blend, is unchanged, so positions are bit-identical to format 1; only the label
uses the formula.

In discrete mode the label is the particle clock: it advances by `dt` per step,
not by the stamp of the record that was read. `_check_discrete_dt` admits a
record spacing up to `max(0.1 s, 1e-3·file_dt)` away from `dt`, so the label can
drift from the record stamps by that much per step. The in-memory result of a
run without an output file (`TrajectoryRecord.times`) carries the same seconds.

**Attributes of `time`.**

- **Forcing with a calendar epoch** (dates, cftime objects, or numbers with
  `units = "<unit> since <date>"`): `standard_name = "time"`, `axis = "T"`,
  `long_name = "time at the end of the recorded step"`,
  `units = "seconds since YYYY-MM-DD hh:mm:ss[.f]"` (the first raw record, or
  for `fesom14` and with the stamp options the first resolved record; the
  year has four digits; a fraction of a second is written only when it is not
  zero), and `calendar` = the forcing's calendar: the one xarray kept from the
  forcing file, the calendar of cftime objects (for example `noleap`,
  `360_day`), `proleptic_gregorian` for plain `datetime64` dates, `standard`
  for Python datetimes, or the `calendar` attribute of a numeric axis
  (default `standard`). The helper is `readers.time_axis_epoch(ds)`.
- **Forcing without a calendar epoch** (a bare unit such as `hours`, an index
  axis with `numerics.file_dt`, or no usable axis): `units = "seconds"`,
  `long_name`, and `time_origin = "first record of the forcing time axis (the
  forcing has no calendar epoch)"`. There is no `standard_name` and no `axis`,
  because CF requires a reference date for those. The values are seconds from
  the first record all the same.
- **`on_exhausted: cycle`**: `time` is the run's own clock and does not wrap, so
  after the first forcing period the dates lie beyond the end of the forcing.
  The attribute `forcing_cycle_period` gives the period in seconds: the sum of
  the averaging windows of the records the run uses where those windows are
  known and differ in length (monthly or yearly means, [§3](time_axis.md) "The period of a
  cycled forcing"), otherwise the span of the forcing records the run uses plus
  one record interval; `n_time_total · dt` without an axis or with fewer than
  two records. A `comment` says that the forcing repeats with that period.

A `TrajectoryWriter` used directly, without `set_time_units`, writes
`units = "seconds"` and no `standard_name`.

### 5.3 Release variables

A record is written at the end of a step, so even a particle released at the
start of the run first appears one step later; the release position itself is
not in the records. The four release variables keep it, with dimension
`(trajectory)`:

- **`release_lon`, `release_lat`, `release_z`** — the position of each particle
  when the run starts at global step 0: the seed position, after the periodic
  fold of `numerics.periodic_lon/lat` when that is on. A particle with a
  delayed release keeps its seed position. Longitude and latitude are
  **geographic**, un-rotated on a rotated mesh like every record
  ([coordinate_frame.md](../coordinate_frame.md) §4); `release_z` is the depth in metres, positive down.
- **`release_time`** — the instant the particle starts moving:

  ```
  release_time = T_g0 + max(r, 0) · dt · direction
  ```

  with `r` the particle's release step (0 without a delayed release). A
  particle is activated at the start of global step `r`, before the integrator
  runs, so this is the start of its first step. `r = round(release_sec / dt)`
  (`core/release.py`), so `release_time` is the **rounded** schedule, not the
  raw offset from the seed file. A particle that is never activated within the
  run still gets its scheduled `release_time`, which then lies after the last
  record (backward: before it). `release_time` is never NaN and has the
  `units` and `calendar` of `time`.

  With `time.release_dates` the pulses are placed at calendar dates instead of
  `p · pulse_interval`: each date must lie on the step grid, `T_g0 + k · |dt|`
  in the run direction with a whole `k` (refused otherwise, before any output),
  pulse `p` gets the release step `k_p` (plus a seed's own 4th-column offset),
  and `release_time` of a particle of pulse `p` is therefore exactly its date
  ([configuration/time.md](../configuration/time.md) §6, `release_dates`). `T_g0` is the same instant in both
  places: the start of global step 0 on the record clock.

The release positions travel with the particle state (`ParticleState.release_lon`,
`release_lat`, `release_z`, held in the mesh frame like `lon`/`lat`) and every
checkpoint stores them ([§6](restarts.md)). `run_single_realization` writes the release
variables at the start of every call, so each segment of a resumed chain
carries the same values and is self-contained; a chain driver needs no change
for that. The positions are NaN only when they are unknown: a run resumed from
a restart written before format 2 (one `RuntimeWarning` says so). The
displacement of a particle from its release point is `lon − release_lon`, wrapped
into [−180, 180), and `lat − release_lat`; do not use the first record for that.
The wrap is needed with seeds in 0 .. 360 too: `lon` is written in −180 .. 180,
`release_lon` as given in the seed file.

### 5.7 Reading the output

xarray reads both back ends and decodes `time` into dates — cftime objects for
calendars such as `noleap` or `360_day` — and indexes by them:

```python
import xarray as xr
ds = xr.open_dataset("trajectories.nc")                       # NetCDF
ds = xr.open_zarr("trajectories.zarr", consolidated=False)    # Zarr
ds.sel(time="2005-03-01")                     # the records of that day, by date
dx = (ds["lon"] - ds["release_lon"] + 180) % 360 - 180   # degrees from the release
raw = xr.open_dataset("trajectories.nc", decode_times=False)
raw["time"].values                            # seconds, for time arithmetic
```

- For arithmetic in seconds, open with `decode_times=False`;
  `load_trajectories`, `netCDF4` and `zarr` read the raw seconds anyway.
- Because of the `coordinates` attribute, xarray loads `lat`, `lon` and `z` as
  coordinates of `status`, the sampled fields and written module properties, and `.load()` on one of them
  reads the positions too. On a big store take `.values` of the variable you
  need, or open with `decode_coords=False`.
- Segments of a resumed chain join along `time`. All segments must have the
  same `kelp_output_format` and the same `time` `units`; then

  ```python
  ds = xr.concat([xr.open_zarr(p, consolidated=False) for p in parts],
                 dim="time", data_vars="minimal", coords="minimal",
                 compat="override", join="override")
  ```

  keeps the `release_*` variables once.

`load_trajectories(path)` returns plain arrays: `lon`, `lat`, `z`, `status` as
`(P, T)`, `time` `(T,)` in seconds, `trajectory` `(P,)`, plus `failure_reason`,
`vel_*`, the sampled fields, any written module properties and the four `release_*` arrays `(P,)` when they
are in the file. It reads format-1 and format-2 files and returns NaN where a
value was never written. `visualization.TrajectoryDataset` reads through it.

If no output path is given the writer is simply not created, and the run keeps
its results in an in-memory record instead (`TrajectoryRecord`, whose
`to_arrays()` returns `(T, P)` arrays with the same names, times in seconds and
the `release_*` arrays) — convenient for short runs and interactive use, where
writing a file would be overkill.
