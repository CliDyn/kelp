# The trajectory file: values, attributes, old files

> **Covers:** when velocities and sampled fields hold a value, the CF conventions and the one deviation, the attributes that say how the run was made, and files of format 1.
> **Index of the guide:** [io_and_time.md](../io_and_time.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/core/release.py:mask_inactive_velocity`.

### 5.4 Velocities

`vel_u`, `vel_v` and `vel_w` are the velocity the integrator evaluated for the
step that **ends** at this record, at the step's **start** position and time
(for Euler, RK2 and RK4 the evaluation at the start of the step; for RK45 the
velocity at the accepted end of its last substep, [time_integration.md](../time_integration.md) §7).
They belong to the start of the step, not to the recorded position, so they
have no `coordinates` attribute. `vel_u` and
`vel_v` are east and north components in m/s, un-rotated to geographic on a
rotated mesh. `vel_w` is the depth rate in m/s, positive down; on a sigma mesh
it is the dia-sigma flux, positive down, not the rate of `z`
([vertical/w.md](../vertical/w.md) §3). Where the layers of NEMO, Oceananigans, MOM6 or MITgcm move with the sea surface, and always with ROMS,
it is likewise the flow through the moving layers: 0 for water that only rises
and falls with the tide, although its `z` changes. The `long_name` names only the
sigma case; the attribute `moving_layers = "yes"` tells the other one
([nemo/moving_layers.md](../nemo/moving_layers.md)). With `mode.w_source: zero` it is 0. All three have the same sign in
forward and backward runs: the integrators carry `time_dir` times the velocity
(the direction the particle moves), and the record path removes that factor.
Format 1 wrote the time-reversed value in backward runs.

**What they hold.** Without physics modules, the velocity of the water. Modules change
that, and the `long_name` says so:

| run | `vel_u`, `vel_v` | `vel_w` |
|---|---|---|
| no module, or only modules without a velocity | the current | the vertical velocity of the water |
| `windage`, `stokes`, `oil` | the velocity that moved the particle: **current plus windage plus Stokes drift** | the water |
| `tides` | the current **plus the tide** | the water, without the share-of-depth motion of [tides.md](../tides.md) §5 |
| `iceberg` | the velocity of the iceberg ([iceberg/output.md](../iceberg/output.md)) | NaN: icebergs float |
| `sea_ice` in `mode: two_state`, `oil` with `ice_ramp` | as above; in the ice the ice velocity (blended with it for oil) | the water |
| `sea_ice` in `mode: pure` (2-D) | the ice velocity | — |
| `buoyancy`, `biofouling`, `regulated_sinking`, `dvm`, `oil` in 3-D | the current (plus the terms above) | the water **without the particle's own sinking, rising or swimming speed** |

With `data.eddy_velocity` "the current" and "the water" of this table mean the current plus the eddy-induced velocity,
in `vel_u`, `vel_v` and `vel_w`; the `long_name` does not say so, the attribute `eddy_velocity` does (§5.8).

So with 3 % windage in 10 m/s of wind, `vel_u` exceeds the current by 0.3 m/s; for the
current alone run without the module, or sample the current. The particle's own vertical
speed is a variable of its own where the module writes one (`w_sink`, `bf_w`, `rs_w`,
`oil_w`; the `long_name` of `vel_w` names it): the depth changes by
`vel_w` plus that speed, plus the vertical diffusion, and with moving layers plus the
motion of the layers.

**The NaN rule.** Each velocity component is written only where the particle
moved with it **through the whole step**: `vel_u` and `vel_v` where the particle
was in the mobile set (`ALIVE` or `SURFACED`) after the release activation and
before the step, and still in the mobile set after the step and the beaching
hook; `vel_w` where it was in the column set (`ALIVE`) both before and after
(a `SURFACED` particle stays on `z = 0`, so `vel_w` is NaN while `vel_u` and
`vel_v` are kept). Everywhere else the value is NaN. This covers the record in
which a particle dies or strands, every later record of a beached, outside,
settled or retired particle, a particle that is not yet released, and a particle
resuspended during this step (the kernels skipped it). The helper is
`core.release.mask_inactive_velocity`; it masks the output copy
only, never the particle state.

A 2-D run has **no `vel_w` variable** (format 1 wrote zeros). A tracking run
creates `vel_u`/`vel_v` (and `vel_w` in 3-D) when it starts ([§5.1](output.md)). The combined
em/m1 diffusion step (with Euler) records the flow velocity interpolated at the
start of the step, like a plain Euler step (the diffusive displacement is not
part of it).

### 5.5 Sampled fields

Each field listed in `mode.sample_vars` becomes a `(trajectory, time)` float64
variable with the source variable's `units` and `long_name`. The value is the
field at the particle's recorded position and, as far as the forcing allows, at
the record's time ([field_sampling.md](../field_sampling.md) §4):

- **interpolated mode**: the field is interpolated in time (linearly) to the
  record time. At the end of the forcing, where that is not possible, the
  start-of-step field is used.
- **discrete mode**: the field comes from the forcing record at the **end** of
  the step — the next record, the one the label points at — so its instant
  equals `time`. Only when there is no next record (the last step of a `stop`
  run at the end of the forcing; backward, at the first record) the
  start-of-step record is used. Format 1 used the start-of-step record in every
  discrete step, one record behind the label.

The variable's `comment` states these rules. A particle outside the mobile set
(`ALIVE` or `SURFACED`) at the record gets NaN.

**Module properties (`w_sink`, …).** Unlike `vel_*` (§5.4, written only where
the particle moved through the whole step) and sampled forcing fields (written
only for mobile `ALIVE` or `SURFACED` particles), a written module property is a
value carried by the particle itself rather than a flow quantity sampled at its
position. Every float property declared by a configured module with
`to_write=True` (the default; e.g. `w_sink` from `modules.buoyancy`, in m/s
positive down, unchanged in backward runs) becomes a `(trajectory, time)`
variable in the record dtype (`float64`, or `float32` with
`numerics.output_float32: true`), declared up front before the first record
with `comment = "per-particle module property"`, `coordinates = "lat lon z"`,
fill value NaN, and the property's `units`, `standard_name` and `long_name`
attributes when set. At every record it is masked by `core.release.mask_dormant_for_record` using
the same dormant and hidden-expired status mask as the recorded positions — so
it holds the particle's current property value for `ALIVE`, `SURFACED`,
`SETTLED`, `RETIRED`, `BEACHED`, `OUTSIDE`, and `EXPIRED` at the first record
written at or after retirement, and NaN for `NOT_RELEASED` and for `EXPIRED` on
every later record. It is carried unchanged
through trajectory thinning, multi-realization files, resumable legs and
`utils/concat_trajectories.py`, and in-memory `TrajectoryRecord.to_arrays()`
returns it under its own name too. Direct `run_single_realization(properties=...)`
calls without `modules=` write no property variables.

**Per-trajectory module summaries (`ice_end_n`, …).** A module property
declared with `scope="trajectory"` (and `to_write=True`; any dtype in
`PROPERTY_DTYPES`) is created once per particle as a 1-D `(trajectory,)`
variable in its declared dtype (`TrajectoryWriter.declare_summaries`), without
a `coordinates` attribute and unaffected by `numerics.output_float32: true`.
Its live values (selected by the store's trajectory thinning, like
`release_*`) are written at every embedded checkpoint, restored from the
checkpoint right after reopen/truncation in resume mode, and written again at
every clean finish of the loop (including wall-budget, `--stop-every`, and
`SIGTERM` stops and runs with `checkpoint_freq: 0`). Integer summaries may
carry CF `flag_values` and `flag_meanings` (such as `ice_end_kind`: `0 none,
1 threshold, 2 all_masked`). `utils/concat_trajectories.py` joins every 1-D
summary variable along `trajectory` across shards, refusing dtype or attribute
mismatches.

### 5.6 CF conventions and the one deviation

The file states `Conventions = "CF-1.8"` and `featureType = "trajectory"`. The
`coordinates = "lat lon z"` attribute on `status`, `failure_reason`, the
sampled fields and written module properties tells CF tools that those values sit at the recorded position
(the time is the coordinate variable `time`). The velocities carry no such
attribute (§5.4). `trajectory` has `cf_role = "trajectory_id"`.

One deviation is known and deliberate: CF (§9.3) wants an unlimited dimension
to be the outer one, while here the record dimension `time` is the inner one,
`(trajectory, time)`. That keeps one particle's track contiguous on disk, the
layout every trajectory tool reads fastest.

One choice is worth stating: all tracks share the coordinate variable
`time(time)`, CF's orthogonal multidimensional representation (§9.3.1), which
CF allows when every feature has the same element coordinates — here every
particle is recorded at the same instants. CF's trajectory examples use a
per-track `time(trajectory, obs)` instead, so a strict feature-type checker may
remark on the shared coordinate; the values are what the per-track form would
hold for every particle.

### 5.8 Provenance attributes

`run_tracking` stamps the settings that define the
trajectories as global attributes of the output. Always: `integrator`, `dt`,
`time_dir`, `mesh_type`, `start_time_idx`, `n_steps`, `mode_3d`,
`temporal_interp` (0/1), `temporal_reconstruction`, `time_averaging` (the
resolved value: `mean` or `instant`, `"resolved_by_reader"` for `fesom14`,
`"resolved_from_options"` for another reader with the stamp options), `exact_nearest`, `grid_hash_cell`, `grid_hash_cell_rule`,
`particle_offset` (the shard offset of the random draws, 0 for an unsharded run),
`random_draws` (0/1: whether the run draws random numbers at all; a physics
module's random streams count only when one of its kernels runs) and
`kelp_version` (package version plus the commit, read from `.git` without a
`git` binary); in 3-D also `w_interp`, `w_positive` and `w_contract`
(`reader-converted-2026-09-23`: the readers have turned w to positive down; a run with velocities on the cell sides has only
`w_positive`, and that only when its w comes from the files); option-dependent attributes (diffusion,
beaching, rotation, `uv_vertical = "linear"` for `mode.uv_vertical: linear`,
`uv_interp` and `elem_search` when they are not `leastsq` and `local`,
`sample_interp` with `mode.sample_vars` (the value of `numerics.sample_interp`; in 3-D runs on C-grids `linear in depth` or `cell and layer value`; not written in 2-D runs on C-grids),
`w_source` (`zero`, `continuity` or `file`) when `mode.w_source` is set,
`eddy_velocity` (the settings as JSON, each path reduced to its last name) and `eddy_velocity_time` (the clock of its
records, the first and the last of them, their interval) with `data.eddy_velocity` ([eddy_velocity.md](../eddy_velocity.md) §4),
and `ice_*` data-decision attributes for pure sea-ice runs — `sea_ice/output.md` §8)
only when the option is on. A 3-D NEMO, Oceananigans, MOM6, MITgcm or ROMS run whose layers move with the sea surface
writes `moving_layers = "yes"` and `side_thickness` (`files`, `layer` or `column`:
where the thickness of the cell sides came from; Oceananigans always `column`, ROMS always `layer`, MOM6 always `files`, MITgcm `files` for `UVELMASS` and `column` for `UVEL`); a run with layers at rest writes
neither. A pulsed release writes `n_pulses` (when above 1),
a run with `time.max_age_days` writes `max_age_days` (float, days) and
`max_age_steps` (int, the resolved number of steps), and a run with
`time.release_dates` writes `release_dates` (the dates as configured, joined by
commas), and a run with a `modules:` section writes `modules` (each module's
`name:version` in run order, joined by spaces; [configuration/modules.md](../configuration/modules.md) §8); runs without
these keys carry none of them. A run in resume mode
(`numerics.resume: auto`, `numerics.max_wall_minutes`, or `numerics.stop_every` set) writes `kelp_run_record`
(canonical JSON of the run-defining settings, [§6](restarts.md)); `utils/concat_trajectories.py`
ignores `kelp_run_record` when comparing shards (each shard has its own seed file and
offset) and drops it from the merged store. Each of `time_stamp`, `time_window` and
`time_offset` that is set is written as a string attribute of that name (for
every reader, `fesom14` included); a key that is not set is not written, so a
run without the stamp options carries exactly the attributes it carried before.
`data.ts_convention` is never written as a trajectory attribute: sampled scalars
in trajectory output are written raw. The key is read by `statistics.derived` and by the
physics modules that compute a density (`buoyancy` with a settling law, `oil`, `biofouling`);
the resume run record holds it only as `teos10`, and only when one of them reads it.
The sharding concatenator
(`utils/concat_trajectories.py`) compares every attribute and refuses shards
that differ. Shards of runs with physics modules carry
`modules_record` and, when a module draws random numbers, `modules_seeds` and
`modules_realization_id` ([configuration.md](../configuration.md), the `modules:` section), so
shards of other module settings, module seeds or realizations are refused too;
runs without modules write none of them. It also refuses shards that differ in
`kelp_output_format`, in the name of the record dimension (`obs` or `time`), or
in the `units` or `calendar` of `time`; it merges format-1 shards as before.

### 5.9 Format-1 files

Every output written before format 2 is a format-1 file. It is recognised by
the missing `kelp_output_format` attribute and by its record dimension, which
is called **`obs`** instead of `time`. Format 1 differs in these points:

- `time(obs)` is not a coordinate variable and has no epoch
  (`units = "seconds or file index"`): in discrete mode it holds the index of
  the forcing record the step started from, in interpolated mode seconds from
  the first record;
- there are no `release_*` variables;
- a 2-D run has a `vel_w` filled with zeros, and a particle's velocity is
  written in the record in which it dies or strands and is 0 afterwards;
- in discrete mode the sampled fields come from the start-of-step record;
- the `restart_*` variables always exist, holding 9.97e36 (NetCDF) or 0 (Zarr)
  when no checkpoint was written;
- there are no `featureType`, `cf_role` or `positive` attributes, and the Zarr
  arrays carry no units.

Format-1 files stay readable: `load_trajectories`, `load_restart`,
`utils/concat_trajectories.py` (format-1 shards merge as before) and
`visualization.TrajectoryDataset` handle both formats. There is no converter.
Analysis code that must read both checks `"kelp_output_format" in ds.attrs` or
`"obs" in ds.dims`.
