# Sea ice: output, `kelp info`, statistics, diagnostics

> **Covers:** the summaries per trajectory, status and reasons, global attributes, `kelp info`, in-run statistics of both modes, and the sampled diagnostics (`diagnostics: true`).
> **Index of the guide:** [sea_ice.md](../sea_ice.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/engine/primary_ice.py:post_eval`, `src/kelp/engine/primary_ice.py:info_block`, `src/kelp/engine/primary_ice.py:ice_attributes`, `src/kelp/engine/column.py:ResolveStep`, `src/kelp/modules/sea_ice.py:sea_ice_two_state_book`, `src/kelp/modules/sea_ice.py:sea_ice_pure_book`, `src/kelp/numerics/ice_drift.py:ice_post_eval_ext`, `src/kelp/numerics/ice_drift.py:ice_post_eval_stream`.

## 8. Output, `kelp info`, restarts, and in-run statistics

### Per-trajectory (1-D) summaries

Every pure-ice trajectory store carries 1-D `(trajectory,)` summary variables
in their own dtypes (unaffected by `numerics.output_float32: true`, like
`release_*`, with no `coordinates` attribute). They follow the file's
trajectory selection (`statistics.trajectories`) and are written at every
embedded checkpoint, on resume reopen (restored from the checkpoint after
truncating any tail records), and at every clean finish of the loop (including
budget/`--stop-every`/`SIGTERM` stops and runs with `checkpoint_freq: 0`).
`utils/concat_trajectories.py` joins them along `trajectory` across shards
(thinned shards included). `ice_end_*` and `landfast_*` are booked in
`post_resolve`, from the resolved status of the step.

| Variable | dtype | Initial | Present | Meaning |
|---|---|---|---|---|
| `ice_end_n` | `int32` | `-1` | always | Global step-boundary index of the ice end (`g + 1` threshold, `g` all-masked; `-1` none). |
| `ice_end_conc` | `float64` | `NaN` | always | Concentration `A_p` at the ice end (step end for threshold, step start for all-masked; `NaN` if invalid or no end). |
| `ice_end_kind` | `uint8` | `0` | always | CF flags `0 none`, `1 threshold`, `2 all_masked`. |
| `landfast_entries` | `int32` | `0` | `landfast: true` | Number of resolved `LANDFAST` entries. |
| `landfast_first_n` | `int32` | `-1` | `landfast: true` | Global step-boundary index `g + 1` of the first `LANDFAST` entry (`-1` none). |
| `landfast_first_lon`, `landfast_first_lat` | `float64` | `NaN` | `landfast: true` | Geographic position (`degrees_east`, `degrees_north`) of the first `LANDFAST` entry. |
| `year_class` | `int8` | `0` | `year_class: true` | Summer minima survived (`0` = first-year ice at release). |

Internal counters (`ice_free_streak`, `landfast_streak`, `release_streak`) are
checkpointed in restarts as `restart_extra_<name>` (along with every summary
variable) and are never written as trajectory variables.

### `status`, `failure_reason`, and global attributes

- `status` flags include `8` (`retired`). A `RETIRED` particle keeps its end
  position repeated on later records, with `vel_u` and `vel_v` set to `NaN`.
- Failure reasons are tracked automatically. `failure_reason` flags list the
  run's declared codes in sorted order: `0 1 2 3 4 5` (`... ice_absent`) by
  default, and `0 1 2 3 4 5 9` (`... ice_absent landfast`) with
  `landfast: true`.
- Global attributes include `sea_ice_*` (module settings and resolved
  `sea_ice_n_fast` when `landfast: true`) and the core's `ice_*` attributes:
  `ice_conc_var`, `ice_conc_min`, `ice_conc_floor`, `ice_conc_units_decision`,
  `ice_conc_units_attribute` (when the store carries a `units` attribute),
  `ice_conc_interp = "masked_barycentric"` (or `"cell value"` on C-grid
  meshes, [§14](cgrid.md)), `ice_vector_frame` (`"none: speeds through the cell
  sides"` on C-grid meshes), `ice_wet_mask_source` (HEALPix only), `ice_clock`,
  and `ice_end_meaning`.

### `kelp info`

After the `Modules:` block (which lists the 1-D summaries on a
`per trajectory:` line), `kelp info` prints a `Sea ice (pure-ice mode,
modules.sea_ice):` block showing the velocity and mask floor, concentration
units decision and attribute agreement, vector frame, clock and time mode,
cadence and read record count, wet mask (HEALPix only), ice-end rule,
`landfast` settings (with resolved `n_fast`), `year class`, and — when
`diagnostics: true` — a `diagnostics:` line listing the enabled quantities and
any thickness or volume variable. Any units, speed, or open-water warning
prints to stderr as `warning: ...`; any refusal prints `error: ...` and exits
with status 1.

When `diagnostics: true` is paired with `thickness_var` or `volume_var` in pure
mode, preflight probes the thickness or volume variable on the start record of the run alongside
`conc_var` (with open-water reads allowed on HEALPix and missing side speeds
kept on C-grids), refusing a missing variable, an element-layout variable on
FESOM2, or a wrong shape (non-node on node meshes, non-cell on C-grid meshes)
before any output is opened and in `kelp info`.

### In-run statistics (`statistics:`)

- `RETIRED` is supported by `budget`, `counts`, `snapshots`, `failures`,
  `crossings`, `horizon_crossings`, `face_transports`, `sums`, and
  `statistics.end_record` ([statistics/clock_and_status.md](../statistics/clock_and_status.md) §4). The six item types not yet
  extended for module statuses (`field_events`, `field_excursions`, `regions`,
  `age_moments`, `along_path`, `pair_separation`) are refused when `sea_ice`
  is active.
- `failures` maps post-step reason codes through the run's declared `reason`
  coordinate (`0 1 2 3 4 5` or `0 1 2 3 4 5 9`; codes, not dense 0-based
  indices) and appends the transition `beached_to_retired` last (ice melting
  under a beached or landfast particle).
- Quantities that interpolate the **unmasked** primary velocity are refused in
  pure-ice runs (at `load_config`, `run_tracking`, and `kelp info`): `u`, `v`,
  `u_eddy`, `v_eddy` (and their `delta_` / `change_` forms) in `sums`
  `quantities`, in `log_properties`, and in `along_path` `extrema`;
  `age_moments` with `velocity` or `davis`; `statistics.references`; and
  `kelp.statistics.FlowSampler` / `sample_velocity`.
- Listing `conc_var` in `statistics.variables` (without `mode.sample_vars`)
  keeps it in the physics payload and leaves trajectories unchanged.

### 10.6 Booking (`post_resolve`), output, `kelp info`, and in-run statistics

All switch records and counters that depend on the resolved outcome are booked
in the `post_resolve` hook (Stage 7b, right after status resolution and before
statistics and trajectory output), comparing the resolved `(status, reason)`
against the step-start baseline taken before activation and expiry, at
geographic end-of-step positions. A switch on the final step of a run is booked
and appears on that step's output record.

**Per-trajectory (1-D) summaries in two-state mode:**

| Variable | dtype | Initial | Present | Meaning |
|---|---|---|---|---|
| `ice_entry_n`, `ice_exit_n` | `int32` | `-1` | always | Global step-boundary index `g + 1` of the last WATER→ICE / ICE→WATER switch (`-1` none). |
| `ice_entry_lon`, `ice_entry_lat`, `ice_exit_lon`, `ice_exit_lat` | `float64` | `NaN` | always | Geographic position (`degrees_east`, `degrees_north`) of the last entry / exit. |
| `landfast_entries` | `int32` | `0` | `landfast: true` | Number of resolved `LANDFAST` entries. |
| `landfast_first_n`, `landfast_first_lon`, `landfast_first_lat` | `int32` / `float64` | `-1` / `NaN` | `landfast: true` | Global step-boundary index `g + 1` and geographic position of the first resolved `LANDFAST` entry. |
| `ice_entries`, `ice_releases`, `ice_forced_releases`, `ice_deferred_entries`, `ice_deferred_releases`, `landfast_exits`, `water_to_other`, `ice_to_other`, `other_to_water` | `int32` | `0` | `counts: true` | Per-particle switch counts, all booked in `post_resolve` from the resolved pair; a deferred entry counts only while the particle is still in WATER, a deferred release only while it is still in ICE. |

With `counts: true`, the run log prints one leg summary line at the end of each
leg over all particles in the run (regardless of trajectory thinning):

```text
sea_ice: entries <n>, releases <n>, forced <n>, deferred in <n>, deferred out <n>
```

The numbers are totals since the start of the run, not of the leg alone: a resumed
leg takes the counts from the restart file and goes on from them.

Summing the per-particle counts over all particles (with `n_init_water` /
`n_init_ice` equal to the number of activated particles under `initial_state`)
obeys exact state conservation at every step end:

```text
N_ICE      = n_init_ice   + sum(ice_entries) - sum(ice_releases) - sum(ice_to_other)
N_WATER    = n_init_water + sum(ice_releases) + sum(other_to_water) - sum(ice_entries) - sum(water_to_other)
N_LANDFAST = sum(landfast_entries) - sum(landfast_exits)
```

Internal properties (`ice_res_steps`, `ice_entry_streak`, `ice_free_streak`,
`landfast_streak`, `release_streak`) are checkpointed in restarts as
`restart_extra_<name>` and never written as trajectory variables. The transient
flags `ice_forced` and, with `counts: true`, `ice_deferred` (1 entry, 2 release;
both `uint8`, `restart=False`) are written by `post_step`, read and cleared by
`post_resolve` in the same step, and omitted from checkpoints.
Per-particle memory is **85 B** (checkpoint **84 B**) with default options,
**122 B** (checkpoint **120 B**) with `counts: true`, plus **16 B** with
`diagnostics: true` (**24 B** with `thickness_source`).

**`status`, `failure_reason`, and `kelp info`:** `status` flags include `6`
(`surfaced`), and `failure_reason` flags include `11` (`frozen_in`), plus `9`
(`landfast`) when `landfast: true`. On a trajectory record, a particle in ice
has `(status, failure_reason)` equal to `(6, 11)` (`surfaced` / `frozen_in`) or
`(2, 9)` (`beached` / `landfast`). `kelp info` prints six `modules.sea_ice:`
note lines showing the thresholds, residence and streak counts, ice stream and
units decision, entrainment window and release depth, lock rule, initial state
and backward policy, and per-particle bytes (memory and checkpoint).

**In-run statistics in two-state mode:**

- **`failures`:** `reason` coordinate includes `11` (`frozen_in`) and, with
  `landfast: true`, `9` (`landfast`). When both `LANDFAST` (`9`) and
  `FROZEN_IN` (`11`) are declared alongside `SURFACED` (`6`), `failures`
  appends the transition **`beached_to_surfaced`** last (counting `LANDFAST`
  breakouts back into drifting ice).
- **Five definitional differences between `counts: true` and `failures`:**
  1. `failures` bins status transitions without splitting `SURFACED` by reason,
     so `surfaced_to_outside` and `surfaced_to_expired` combine frozen-in ice
     particles with any surface slicks (`SURFACE_HIT`), whereas `ice_to_other`
     and `water_to_other` separate ice from water.
  2. `beached_to_alive` combines a release from `LANDFAST` into water (booked
     in `ice_releases`, and `ice_forced_releases` when forced) with coastal
     resuspension of a `BEACHED / NONE` particle (booked in `other_to_water`).
  3. `beached_to_expired` includes `LANDFAST` particles (booked in
     `ice_to_other`) alongside coastal strandings when `beaching.resuspension`
     allows expiry.
  4. Activation (`NOT_RELEASED` → initial state) is never counted by
     `failures`, whereas `post_resolve` counts from the activated initial state
     so a particle activated and lost in the same step still books
     `water_to_other` or `ice_to_other`.
  5. `failures` splits by the post-step reason only, so it cannot distinguish
     a `LANDFAST` release (`NONE`) from a coastal resuspension (`NONE`).
- **`budget`:** `surfaced` holds frozen-in ice particles and any surface slicks
  (for example `modules.buoyancy` `SURFACE_HIT`) together; `budget` is not
  split by reason. `beached` holds both `LANDFAST` and coastal strandings.
- **`end_record`:** `ALIVE ↔ SURFACED` switches (freeze-in and release) are not
  ends; `LANDFAST` is recorded as `beached` with `end_reason = landfast` and
  cleared on breakout or release; `FROZEN_IN → OUTSIDE` ends as `outside`.
- **Refused velocity statistics:** because a locked particle moves with the ice
  velocity rather than the ocean velocity sampled by the statistics endpoint
  sampler, every horizontal-velocity consumer (`u`, `v`, `u_eddy`, `v_eddy` and
  their `delta_`/`change_` forms in `sums`, `log_properties`, and
  `along_path.extrema`; `age_moments` velocity/davis; `statistics.references`;
  and `statistics.quantities.change_u`/`change_v`) is refused at `load_config`,
  `kelp info`, and run start with:

  ```text
  <path>: the run locks particles to the ice velocity, so <u|v|u and v> would report another velocity than the run's (modules: <writers>); remove u and v here
  ```

  `kelp.statistics.FlowSampler` and `sample_velocity` are likewise refused with:

  ```text
  FlowSampler: the run locks particles to the ice velocity, so u and v would report another velocity than the run's (modules: <writers>); not available with a velocity lock in this version
  ```

## 11. Sampled diagnostics (`diagnostics: true`, both modes)

Setting `diagnostics: true` in either `mode: pure` or `mode: two_state` enables
per-trajectory (`scope="trajectory"`, `float64`, checkpointed) diagnostics
updated in `post_resolve` from the resolved state and concentration/thickness
samples evaluated with the NaN-aware `conc_at` stencil:

| Variable | Units | Initial | Modes | Rule |
|---|---|---|---|---|
| `ice_time_in` | `s` | `0.0` | both | Adds `dt` for each step that began in ice (`ALIVE` or `LANDFAST` in pure mode; `FROZEN_IN` or `LANDFAST` in two-state mode), had no all-masked stage (`ice_all_masked == 0`), and, in pure mode, did not leave the mesh (`ice_outside == 0`; a step stranded by depth, coastal element or chance adds its time) or, in two-state mode, resolved to `{WATER, ICE}` (so not outside or stranded). A release step (ICE -> WATER) and a pure-mode threshold end (`RETIRED / ICE_ABSENT`) count their time. With `beaching` `criteria: [on_failure]` and `resuspension: auto`, a particle that strands on land and is released back to `ALIVE` in the same step continues moving; `ice_time_in` counts that step in `two_state` and not in `pure`, on every mesh. |
| `ice_conc_min` | `1` | `-1.0` | both | Smallest valid concentration `A_p` met at step ends where the particle is resolved in ice. The finite sentinel `-1.0` means "no sample in ice"; mask values `< 0` in analysis. |
| `ice_thick_max` | `m` | `-1.0` | both (with thickness or volume) | Largest valid sea-ice thickness `h_p` met at step ends where the particle is resolved in ice. Sentinel `-1.0` means "no sample in ice". |
| `ice_conc_release` | `1` | `NaN` | `pure` only | Concentration `A_p` at the release point and time (recorded in the particle's first step `g == release_g` when valid). |
| `ice_thick_release` | `m` | `NaN` | `pure` only (with thickness or volume) | Thickness `h_p` at the release point and time (`g == release_g` when valid). |
| `ice_thick_end` | `m` | `NaN` | `pure` only (with thickness or volume) | Thickness `h_p` on the step resolved `RETIRED / ICE_ABSENT` (step end for a threshold end, step start for an all-masked end; stays `NaN` on an open-boundary exit, stranding, or expiry). |

In pure mode with `diagnostics: true`, the per-trajectory variable
`ice_conc_min` (the smallest sea-ice concentration met by a particle in ice) is
not the core global attribute `ice_conc_min` (the configured ice-end
threshold).

**Thickness vs volume per area.** Supply thickness directly (`thickness_var` in
pure mode; `thickness_source: thickness` with stream role `thickness` in
two-state mode) or, when the model writes ice volume per unit area (`m_ice`,
`avg_sivol`), supply it as a volume (`volume_var` in pure mode;
`thickness_source: volume` with stream role `volume` in two-state mode). For a volume source, the core evaluates `m_p` and `A_p` (`conc_at` on node
meshes, cell values on C-grid meshes) at the same point and time and converts
to thickness in metres using FESOM2's concentration floor
(`ice_setup_step.F90`):

```text
h_p = m_p / max(A_p, 0.001),       valid iff both m_p and A_p are valid
```

Where a file holds no thickness in a cell or vertex (for example, published
files that omit thickness where there is no ice), the thickness is unknown and
`ice_thick_*` stay unset at that moment, including between a record with a
number and one without a number. Because volume `m` and concentration `A` are
each blended linearly in time between records, their ratio
`m_p / max(A_p, 0.001)` at intermediate step ends is slightly nonlinear in
time.
