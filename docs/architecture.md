# KELP architecture

> **Covers:** the end-to-end structure of a tracking run — the data-flow
> pipeline, the per-step call sequence, and the three core data structures.
> **Does not cover:** the method internals (see `localization.md`,
> `velocity_interpolation.md`, `time_integration.md`, `vertical.md`,
> `diffusion.md`, `beaching.md`, `coordinate_frame.md`, `field_sampling.md`,
> `io_and_time.md`, `statistics.md`, `buoyancy.md`, `sea_ice.md`,
> `aux_streams.md`, `surface_drift.md`, `bgc_traits.md`, `oil.md`,
> `biofouling.md`, `regulated_sinking.md`, `iceberg.md`); config keys
> (see `configuration.md`).
> **Code:** `src/kelp/tracking.py:run_tracking`,
> `src/kelp/tracking.py:run_single_realization`,
> `src/kelp/engine/capabilities.py:render_markdown`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

`kelp` is a Lagrangian particle tracker for unstructured ocean meshes. It
reads a time series of model velocity fields, releases a set of particles at
chosen positions, and advances each particle through the flow one time step at
a time, writing the resulting trajectories to disk. This document explains how
the pieces fit together: the order in which the run is assembled, what happens
inside a single step of the loop, and the three data structures every other
part of the code is built around. It is the map; the individual subsystem
documents (linked at the end) are the territory.


## 1. Pipeline overview

A run is driven by a configuration object and assembled in one place,
`run_tracking` (`src/kelp/tracking.py:run_tracking`). The configuration is
an `AppConfig` produced by `load_config` from a YAML file; it groups the run
into five sections — `mode`, `numerics`, `mesh`, `data`, `time` — each parsed
into its own small dataclass, plus the optional `statistics` section, parsed
strictly by `kelp.statistics.config.parse_statistics`, and the optional
`modules` section, validated by `kelp.engine.registry.resolve_config`. (Every key is documented in
`configuration.md`; this overview only names the ones the pipeline acts on.)

`run_tracking` builds the run in the following order.

1. **Pick the reader.** `get_reader(config.mesh.type)` returns the reader for
   the model family named in the config — `"fesom2"` (z-level
   coordinates), `"fesom14"` (FESOM 1.4: z-levels, u/v/w on the levels, the mesh
   from ASCII files or from the data's cell polygons; the reader resolves each
   record's time), `"fesomc"` (sigma coordinates), `"healpix"` (HEALPix products,
   the mesh built from the data store; 2-D and 3-D — `healpix.md`), `"nemo"`
   (NEMO: exact C-grid, or a 2-D T-point path — `nemo.md`), or `"mitgcm"`
   (MITgcm: single-face exact C-grid, 2-D and 3-D fixed z-levels — `mitgcm.md`). The reader is a small set of
   static functions that know how to turn that model's files into the generic
   structures the rest of the code consumes, so no domain-specific knowledge
   leaks past this boundary.

2. **Load the mesh.** `reader.load_mesh(config.mesh)` reads the model grid and
   returns a `Mesh`. As part of this, the spatial search structures used to
   locate which mesh cell a particle sits in are built (`build_search`): a
   grid-hash index always (with the node coordinate table `Mesh._node_xyz`
   its nearest scans read, since 2026-09-22), and a KD-tree lazily on first
   fallback use. `run_tracking` then sets the exact-nearest flag and the
   hash cell — an explicit `mesh.grid_hash_cell_size`, or the measured
   choice of `mesh.grid_hash_cell_rule` (`occupancy` by default; see
   `localization.md` §3) — and stamps the resolved cell in the output
   metadata. Whenever `mode.max_levels` is set (2-D layered runs included),
   the vertical interfaces `mesh.sigma` are trimmed to that many levels from
   the surface down (`tracking._apply_max_levels`: the uncut table is kept in
   `mesh.metadata["sigma_full"]` and every cut is taken from it).
   `mode.uv_vertical` is checked against the mesh and the reader here, before
   the dataset is opened (`vertical.md` §2.1).

3. **Open the dataset.** `reader.open_dataset(config.data.ncinput, ...)` opens
   the velocity file (or directory of files) as an xarray dataset, without yet
   reading any velocity data — individual time snapshots are read on demand
   during the loop. A reader with the optional hook `prepare(mesh, ds)` gets it
   called right after (`readers._prepare_dataset`), before anything reads the
   dataset on the mesh and before any output file exists; each realization
   calls it again at its entry (`run_single_realization`, after the
   `max_levels` cut), so a run with R realizations prepares 1 + R times. A
   hook declared as `prepare(mesh, ds, *, mode_cfg=None)` also gets the run's
   mode: the HEALPix hook uses it to check the vertical axes of u, v and w of a
   3-D run against the interface table (`healpix.md` §2), the FESOM2 hook uses
   it to refuse a 3-D run whose vertical velocity is not found, and the FESOM-C
   hook uses it to refuse a 3-D run whose vertical velocity is missing or is
   `w_cart`. The engine keeps no record of what a mesh was prepared for.

4. **Load the seed particles.** `read_seeds_with_release(config.data.inicloud)`
   reads the initial positions (`lon lat [depth] [release_sec]`; a fifth column,
   the particle weight, is read separately by `read_seed_weights` only when
   `statistics.weights` is set); once `dt` is
   known the `ParticleState` is built by `build_release_state` (delayed-release
   aware — not-yet-released particles start frozen as `NOT_RELEASED`). With
   `time.release_dates` the dates are first turned into pulse offsets on the
   record clock (`release_clock_origin`, `release_date_offsets`), and with
   `time.max_age_days` the age is resolved to a whole number of steps
   (`resolve_max_age_steps`); both are refused here, before any output, when
   they do not fit the step grid.
   On a rotated mesh these geographic seed coordinates are rotated into the
   mesh's own frame here (`_maybe_rotate_seeds`); on an ordinary geographic
   mesh this is a no-op and the state object is returned unchanged.

5. **Resolve time.** The file's time coordinate is inspected
   (`extract_time_info`) to recover the spacing between snapshots (`file_dt`)
   and, when the tracking step `dt` is not given explicitly, to auto-detect it.
   For time-averaged model output (`data.time_averaging: mean`) the file
   timestamps mark the *end* of each averaging window, so they are shifted to
   the window midpoints (`_shift_to_midpoints`) — the velocity is effectively
   valid at the middle of the window it averages. A reader that resolves each
   record's time itself (`fesom14`) already returns the window centres: no
   shift, and `data.time_averaging` is refused (`io_and_time/time_axis.md` §3). For
   every other reader, stamps that are not the window end (e.g. the window
   start) are declared with `data.time_stamp` + `data.time_window`; the
   dataset's axis is then resolved to the window centres when it is opened
   (`readers.apply_time_options`, inside `_open_run_dataset`), and no shift
   follows either. A
   `start_date` / `duration_days` request is converted to a start index and
   step count here.

6. **Run the realizations (and resume mode).** The simulation may consist of
   several independent realizations (`time.num_runs`), each starting
   `time.run_interval` snapshots later than the last. For each one,
   `run_tracking` optionally opens a `TrajectoryWriter` for the output file
   (`.nc` for NetCDF, `.zarr` for Zarr; multi-realization runs get a `_rN`
   suffix per realization), stamps the run metadata onto it, and calls
   `run_single_realization` to execute the step loop. The writer is always
   closed afterwards, even on error. With a `statistics:` section the
   statistics of every realization are built and checked first
   (`_build_run_statistics`: destinations, memory, the resume rules), before
   the first writer of any realization exists, so a refusal leaves no output
   (`statistics.md`). Outside the run, `kelp.statistics.sample_velocity` /
   `FlowSampler` read the velocity a configuration's run would read at given
   points and release offsets through the same reader, clock and refusals,
   without stepping (`statistics/velocity_and_seeds.md` §6.18); `utils/seed_by_transport.py` uses it
   to weight seeds by transport.

   In **resume mode** (`numerics.resume: auto`, `numerics.max_wall_minutes`
   or `numerics.stop_every` set, `src/kelp/resume.py:resume_mode`),
   `run_tracking` enforces `time.num_runs == 1`,
   `n_steps >= 1`, and at least one destination. With `resume: auto`, it
   performs a fast mesh-free check on the standalone checkpoint first: if the
   checkpoint is marked `restart_run_complete` and agrees on the mesh-free run
   record (`run`, `data_stat`, `outputs`, `modules`), `run_tracking` prints one line and
   returns immediately without reading the mesh or forcing. Otherwise, after
   loading the mesh and resolving time, it validates the full run record,
   reopens the trajectory store (truncating any extra records past the
   checkpoint) and continues the statistics store in place (`continue_store=True`),
   passing the restored state, exact `sim_time` / `t_g0` clock and `WallBudget`
   into `run_single_realization`. At every step boundary (except the last) the
   loop checks, in this order: a `SIGTERM` request (`WallBudget` or, without a
   wall budget, `resume.StopFlag`), the fixed-length leg end of
   `numerics.stop_every: N` (the first global step `g > start_step` with
   `g % N == 0`, unless the forcing is already exhausted for the next step
   under `on_exhausted: stop`, which then ends the run normally), and
   `budget.should_stop(g)`; on stop it writes a complete standalone
   checkpoint (flush trajectory → commit statistics → fsync & replace restart →
   retire base generation), marks `record.stopped_by_budget = True`, and the CLI
   exits with status `75`. On normal completion it writes the final standalone
   checkpoint and marks it complete (`mark_restart_complete`).

Each realization is the loop inside `run_single_realization`
(`src/kelp/tracking.py:run_single_realization`); its per-step structure is
the subject of §2. Output streams to the writer step by step rather than being
held in memory, so long runs on large meshes stay bounded in memory.

```mermaid
flowchart TD
    cfg[config.yaml] -->|load_config| AC[AppConfig]
    AC -->|get_reader(mesh.type)| R[Reader: fesom2 / fesom14 / fesomc / healpix / nemo / mitgcm]
    R -->|load_mesh| M[Mesh + build_search]
    R -->|open_dataset| DS[xarray Dataset]
    AC -->|build_release_state| PS[ParticleState]
    M --> RT[run_tracking]
    DS --> RT
    PS --> RT
    RT -->|per realization| RSR[run_single_realization loop]
    RSR -->|append per output step| W[TrajectoryWriter]
    W --> OUT[(.nc / .zarr)]
```


Three reader-agnostic switches are applied by `run_tracking` right after `load_mesh`, before
anything reads the mesh, in this order: `mesh.exact_nearest` → `core.mesh.set_exact_nearest`
(the exact nearest-node anchor guard; `localization.md`), then either an explicit
`mesh.grid_hash_cell_size` → `core.mesh.set_grid_hash_cell` (pinned in `mesh.metadata`,
survives rebuilds) or the automatic choice `mesh.grid_hash_cell_rule` →
`core.mesh.apply_grid_hash_cell_rule` (its mode depends on the guard, hence the order). A
driver that calls `load_mesh` directly must apply them itself.

### Capability matrix of physics modules

A physics module written against `kelp.api.Module` and configured under the
optional `modules:` section (`configuration/modules.md` §8) declares its per-particle
properties (record-scope or 1-D trajectory-scope), the resources it writes and
reads, its random-stream identifiers, its backward-tracking policy, its
boundary outcomes, its status proposals (and optional `backward_proposals`),
any primary-field or auxiliary-stream mask requirement (`FieldRequirement` with
`evaluator="masked_uv"` or `"conc_at"`) or auxiliary-stream field requirements
(`passive_step` or `active_stage`, `aux_streams.md`), and kernels on the seven
hooks this version drives: `init_particles` (optionally writing
`status.initial`), `update_state` (Stage 2, step-start state updates),
`velocity_add` (Stage 3, horizontal velocity terms added at every RK stage
through the generic RK driver), `velocity_lock` (Stage 3, state-kind lock to the masked ice stream velocity
with horizontal-diffusion `kh_scale` restore, or field-kind lock re-evaluated
at every RK stage with horizontal diffusion unchanged),
`vertical_velocity` (the vertical column step; `configuration/modules.md` §8,
`dev/engine.md`), `post_step` (in 2-D and 3-D), and `post_resolve` (Stage 7b,
booking outcomes after status resolution against the pre-activation baseline).
Ten built-in physics modules ship: `buoyancy` (`kelp.modules.buoyancy`, id
`32`: per-particle settling or rise velocity — prescribed at release or
computed each step from nine published drag laws and seawater density and
viscosity via `kelp.api.seawater` — with sea-surface and bed outcomes and
optional surface re-entrainment; `buoyancy.md`), `dvm` (`kelp.modules.dvm`, id `33`: diel
vertical migration toward a depth band set by the sun or by an isolume of
clear-sky or auxiliary-stream light with constant or chlorophyll attenuation,
plus optional `dvm_phase` diagnostic via `update_state`; with `buoyancy` the
two speeds add), `sea_ice` (`kelp.modules.sea_ice`, id `34`, version `"3"`:
2-D pure sea-ice drift and 2-D/3-D deterministic two-state ocean/ice switching
with a concentration-masked velocity stencil, velocity lock, `LANDFAST`
anchoring, year class, switch counts, and sampled diagnostics; `sea_ice.md`),
`windage` (`kelp.modules.windage`, id `35`: horizontal air drag on floating
objects from a 10-m wind auxiliary stream, tapered with depth and optionally
relative to the ocean velocity; `surface_drift.md`), `stokes`
(`kelp.modules.stokes`, id `36`: horizontal wave-induced Stokes drift with
Phillips, exponential, or monochromatic depth profiles from a wave stream, or
an explicit 2-D wind fraction, with per-trajectory missing-sample counting;
`surface_drift.md`), `oil` (`kelp.modules.oil`, id `37`: surface oil slicks
with evaporation, integer-quanta mass budgets, wind drag, optional per-stage
sea-ice drift ramp, 3-D breaking-wave entrainment and buoyant droplet rise, and
optional oil-record weathering and emulsification; `oil.md`), `bgc_traits`
(`kelp.modules.bgc_traits`, id `38`: decaying super-individual weights `bgc_n`
under constant, log-normal drawn, or field mortality with optional Q10
temperature scaling and retirement below a threshold; `bgc_traits.md`),
`biofouling` (`kelp.modules.biofouling`, id `39`: algal biofouling of
microplastic spheres that sink and rise with their film, 3-D z-level forward
runs; `biofouling.md`), `regulated_sinking`
(`kelp.modules.regulated_sinking`, id `40`: nutrient-regulated phytoplankton
sinking, 3-D z-level forward runs; `regulated_sinking.md`), and `iceberg`
(`kelp.modules.iceberg`, id `41`, version `"1"`: icebergs that drift
with the current averaged over their draft, the wind and dense sea ice, melt,
capsize, run aground and float again, and slide along coasts and ice shelves;
`iceberg.md`).
Properties are carried, checkpointed (except
`restart=False` diagnostics and transient flags), and resumed, and runs without
modules remain byte-identical (except for the FESOM2 rotated-frame vector
refusal, `io_and_time/finding_files.md` §2).

Before any output is opened, the module registry checks every configured module
against the facts of the run (backend, mesh family, vertical coordinate,
integrator, and diffusion scheme) using the capability table below. The table
is generated from `kelp.engine.capabilities.ROWS` by `render_markdown()` and
pinned against the code by `tests/test_engine_capabilities.py::test_docs_table_is_rendered`;
rows are evaluated from top to bottom and the first matching row decides.

<!-- capability-matrix: generated by kelp.engine.capabilities.render_markdown; do not edit by hand -->
| Row | Backend | Mesh | Vertical | Integrator | Diffusion | Module | Allowed | Reason |
|---|---|---|---|---|---|---|---|---|
| rk45 | numba | any | any | rk45 | any | any | no | the adaptive RK45 step has no module hooks |
| side_3d_buoyancy | numba | side | z_level | any | any | buoyancy | yes | the bed, the layer and the fields of the containing cell |
| side_3d_buoyancy_v3 | numba | side | z_level | any | any | buoyancy/v3 | yes | the bed, the layer and the fields of the containing cell |
| side_3d_dvm | numba | side | z_level | any | any | dvm | yes | the bed, the layer and the fields of the containing cell |
| side_3d_biofouling | numba | side | z_level | any | any | biofouling | yes | the bed, the layer and the fields of the containing cell |
| side_3d_regulated_sinking | numba | side | z_level | any | any | regulated_sinking | yes | the bed, the layer and the fields of the containing cell |
| side_3d_bgc_traits | numba | side | z_level | any | any | bgc_traits | yes | the bed, the layer and the fields of the containing cell |
| side_3d_windage | numba | side | z_level | any | any | windage | yes | the bed, the layer and the fields of the containing cell |
| side_3d_stokes | numba | side | z_level | any | any | stokes | yes | the bed, the layer and the fields of the containing cell |
| side_3d_oil | numba | side | z_level | any | any | oil | yes | the bed, the layer and the fields of the containing cell |
| side_3d_sea_ice | numba | side | z_level | any | any | sea_ice/two_state | yes | the bed, the layer and the fields of the containing cell |
| side_3d | numba | side | z_level | any | any | any | no | with velocities on the cell sides a 3-D run takes buoyancy, dvm, biofouling, regulated_sinking, bgc_traits, windage, stokes, oil and sea_ice with mode: two_state |
| buoyancy_2d | any | any | 2d | any | any | buoyancy | no | buoyancy needs a 3-D run (mode.Fdrift3D: true) |
| buoyancy_sigma | numba | fesomc | sigma | any | any | buoyancy | yes | the vertical column step on the end-of-step sigma column |
| dvm_2d | any | any | 2d | any | any | dvm | no | diel migration needs a 3-D run (mode.Fdrift3D: true) |
| dvm_sigma | numba | fesomc | sigma | any | any | dvm | yes | the vertical column step on the end-of-step sigma column |
| buoyancy_v3_2d | any | any | 2d | any | any | buoyancy/v3 | no | buoyancy with a settling law needs a 3-D run (mode.Fdrift3D: true) |
| oil_fesom2_2d | numba | fesom2 | 2d | any | any | oil | yes | oil on the FESOM2 mesh |
| oil_fesom2_z | numba | fesom2 | z_level | any | any | oil | yes | oil on the FESOM2 mesh |
| oil_healpix_2d | numba | healpix | 2d | any | any | oil | yes | oil on the HEALPix dual mesh |
| oil_healpix_z | numba | healpix | z_level | any | any | oil | yes | oil on the HEALPix dual mesh |
| oil_side_2d | numba | side | 2d | any | any | oil | yes | oil with the water and the ice of the containing cell |
| oil_other | any | any | any | any | any | oil | no | oil runs on fesom2, on healpix or on meshes with velocities on the cell sides (z-levels in 3-D) in this version |
| iceberg_fesom2 | numba | fesom2 | any | any | off | iceberg | yes | icebergs on the FESOM2 mesh |
| iceberg_healpix | numba | healpix | any | any | off | iceberg | yes | icebergs on the HEALPix dual mesh |
| iceberg_other | any | any | any | any | off | iceberg | no | icebergs run on fesom2 or healpix meshes (z-levels in 3-D) in this version |
| iceberg_diffusion | any | any | any | any | any | iceberg | no | numerics.diffusion.enabled: true; a random walk stands for unresolved eddies acting on water parcels, not on a berg of hundreds of metres; valid: numerics.diffusion.enabled: false |
| biofouling_2d | any | any | 2d | any | any | biofouling | no | the module moves particles in the vertical and needs a 3-D run; valid: mode.Fdrift3D true |
| regulated_sinking_2d | any | any | 2d | any | any | regulated_sinking | no | the module moves particles in the vertical and needs a 3-D run; valid: mode.Fdrift3D true |
| fesomc_sigma | numba | fesomc | sigma | any | any | any | no | no other module supports sigma coordinates in this version |
| sea_ice_two_state_fesom2 | numba | fesom2 | any | any | any | sea_ice/two_state | yes | two-state ice on the FESOM2 node mesh |
| sea_ice_two_state_healpix | numba | healpix | any | any | any | sea_ice/two_state | yes | two-state ice on the HEALPix dual mesh |
| sea_ice_two_state_side | numba | side | 2d | any | any | sea_ice/two_state | yes | two-state ice of the containing cell |
| sea_ice_two_state_other | any | any | any | any | any | sea_ice/two_state | no | two-state ice runs on fesom2, on healpix or on meshes with velocities on the cell sides (z-levels in 3-D) in this version |
| sea_ice_fesom2 | numba | fesom2 | 2d | any | off | sea_ice/pure | yes | pure-ice mode on the FESOM2 node mesh |
| sea_ice_healpix | numba | healpix | 2d | any | off | sea_ice/pure | yes | pure-ice mode on the HEALPix dual mesh |
| sea_ice_side | numba | side | 2d | any | off | sea_ice/pure | yes | pure-ice mode with the ice of the containing cell |
| sea_ice_other | any | any | any | any | any | sea_ice/pure | no | pure-ice mode runs 2-D on fesom2, on healpix or on meshes with velocities on the cell sides, with horizontal diffusion off, in this version |
| default | any | any | any | any | any | any | yes | the fixed-step Euler, RK2 and RK4 paths |

The first matching row decides.
<!-- end of capability-matrix -->

## 2. Per-step call sequence

`run_single_realization` advances the particle state one tracking step at a
time. Every step does the same things in order: capture the step-start baseline
`(status_base, reason_base)` (only when a `post_resolve` kernel exists, before
any activation or expiry), release the particles whose delayed-release step has
come (`activate_released`: NOT_RELEASED → ALIVE; in a run whose modules have
`init_particles` kernels, `InitStep.run` then sets the new particles'
properties and, for a `status.initial` writer, their initial `(status, reason)`
and surface depth `z = z_top` — in resume mode this activation runs right after
the forcing-exhaustion check so a step without forcing does not alter the
state), get the velocity for this moment, keep the pre-step state (`prev_state`)
and retire the particles whose maximum age is reached (`expire_aged`: ALIVE or
SURFACED, BEACHED when resuspension is possible or its reason is `LANDFAST`, or
SETTLED when its reason is `GROUNDED`,
→ EXPIRED; only with `time.max_age_days`, after `prev_state` is kept and before
the integrator, so an expired particle does not move in that step), reset any
`PropertySpec(reset=True)` properties back to their initial value
(`reset_values`, e.g. `berg_dmelt`), run Stage 2
for passive sampling (auxiliary streams, primary passive scalars, and
`column_mean`/`column_at`/`column_top` column evaluators) and
`update_state` kernels (only when a run has passive fields or active
`update_state` kernels, see below), run Stage 3's state velocity lock (`LockStep.run`, when a
state-kind `velocity_lock` kernel exists, setting per-particle `alpha` and
optional `kh_scale` from the step-start `(status, reason)`; a field-kind
`velocity_lock` kernel runs instead inside `VelocityTerms.stage` at each RK
stage via `FieldLock` and `stage_field_lock`), move the particles (with
the `kh_scale` horizontal-diffusion restore after the split/`split_rk` kick and
before any `A_z` kick), let icebergs that ran into a coast or an ice shelf slide along it or hold them
(`engine/coast.py:hold_at_coast`, only when `ICEBERG` is declared), run the vertical column step (only when it runs, see
below), fold them back into the periodic window (when configured), optionally
apply the beaching rules (coastal criteria skipping `SURFACED / FROZEN_IN` and
`SURFACED / ICEBERG`; `on_failure` also skipping `SURFACED / ICEBERG`),
run any `post_step` module kernels (`PostStep.step`, with optional
`step_inputs` `u_start`, `v_start`, `eta_nn`, `held`, `slid`), update any module leg
monitors, settle all status
proposals via the status resolver (`resolve_state`), run Stage 7b
`post_resolve` kernels (`ResolveStep.run`, booking resolved switches and
diagnostics against the pre-activation baseline at geographic positions),
advance the simulation clock (`sim_time` in temporal-interpolation mode), hand
the step to the in-run statistics (when configured), and — on output steps —
sample any requested scalar fields and append the snapshot to the writer
(still-dormant particles, and expired particles after their last record,
written as NaN positions, `mask_dormant_for_record` with `expired_hidden`;
velocities of particles that did not move with them through the whole
step written as NaN, `mask_inactive_velocity`; the record labelled with the time
at the end of the step — output format 2, `io_and_time/output.md` §5).

**Building the velocity payload.** The first job of each step is to obtain the
velocity field the integrator will use. There are two modes, and the
distinction matters for everything downstream.

- *Discrete mode* (the default) advances exactly one file snapshot per tracking
  step: step `i` reads the velocity at file index `start + i·direction`, while
  the particles move by the configured `dt`; a `dt` unlike the record spacing is
  therefore refused at startup (`readers._check_discrete_dt`). The payload is a
  plain `VelocityField` read straight from the reader.

- *Temporal-interpolation mode* (`temporal_interp: true`) lets the tracking
  `dt` be smaller than the file spacing; with RK2/RK4/RK45 every record the run
  reaches must lie on the step grid (`readers._check_step_grid`, shared with
  `kelp info` via `readers.refuse_step_grid_starts` and
  re-imported by `tracking`; refused at startup otherwise). The simulation tracks its own clock in seconds, set to
  each record a step ends on; each step resolves which two adjacent snapshots bracket the current
  time (`_resolve_time_bracket`) and builds a blended payload from them
  (`_build_vel_payload`). When the time sits strictly between two snapshots the
  payload is a `LazyLerpField` — a view over the two snapshots that blends each
  field only when something actually reads it, so a step that touches only a
  few fields pays only for those (see §3 and `io_and_time.md`).

In both modes the reads go through a small snapshot cache (`_VelCache`, by
default holding the two bracketing snapshots, more with `numerics.prefetch_size`)
so a snapshot is not re-read when it is reused across consecutive steps —
important when cycling over a few snapshots on a large mesh. When the run is time-aware,
the payload also carries the *next* snapshot the step is moving toward
(`vel_next`) and the time remaining to it (`dt_to_next`), which the multi-stage
integrators use to evaluate velocity at their intermediate substep times.
Details of the time bracketing and lazy blending live in `io_and_time.md`.

**Stage 2: passive sampling and `update_state` kernels.**
When a run has a `passive_step` auxiliary-stream requirement (`aux_streams.md`),
a primary passive scalar (`primary_fields`), a passive column evaluator
(`column_fields`, `column_mean`, `column_at` or `column_top`), or an `update_state` kernel
(not frozen backward under `FREEZE_STATE`), Stage 2
runs right after activation, expiry, `init_particles`, and `reset_values`, and
before the integrator (`kelp.engine.velocity_terms.sample_passive`,
`sample_columns`, and `kelp.engine.column.UpdateStep`). Primary passive scalars
are sampled by `kelp.numerics.stream_sampling.sample_primary` (at each
particle's `z`, or at the property named by `depth_from`) from the step's
velocity payload (the records and time weight of the step-start velocity), and
passive column fields are evaluated by `sample_columns` over each particle's
`depth_from` property (`numerics/column_mean.py`). Passive stream fields are sampled once at the
step-start time `t_start` and step-start positions for particles with a live
position (`ALIVE`, `SURFACED`, `SETTLED`, `BEACHED`), then held for the whole
step so `update_state`, every sub-step of `vertical_velocity`, `post_step`, and
any `velocity_add` kernel reading a passive role see the same values. Each
`update_state` kernel runs on particles whose step-start status is in its
`statuses` tuple (default `("ALIVE",)`) and writes its declared properties
(tracking which particles were stored this step for `restart=False` record
masking). Runs without passive stream fields, primary passive scalars and active
`update_state` kernels skip Stage 2 completely.

**Stepping the particles (and the generic RK driver).** The velocity payload is handed to the integrator
chosen in the config (`step_fn`, one of euler / rk2 / rk4 / rk45). A single call does
the whole position update: it interpolates the velocity to each particle's
position, integrates the new position over `dt`, and applies any stochastic
diffusion kick — returning a brand-new `ParticleState` rather than mutating the
old one (every integrator builds the result with `.replace()`; states are
immutable). Particles that leave the domain or fail interpolation are reverted
to their pre-step position and marked OUTSIDE.

- Without `velocity_add` or `velocity_lock` modules (`terms=None`),
  `euler_step`, `rk2_step`, and `rk4_step` dispatch directly through
  `_fused_choice` to their existing fused Numba kernels or unfused paths,
  untouched.
- When one or more configured modules declare a `velocity_add` or
  `velocity_lock` kernel, the loop passes `terms=VelocityTerms(...)`
  (`engine/velocity_terms.py`, carrying `adds` and optional `lock=LockTerms(...)`
  populated by `LockStep.run`), and the step function selects the **generic RK
  driver** (`src/kelp/backends/numba/rk_driver.py:generic_step`) instead of the
  direct fused kernels. At every step `_fused_choice` picks the same integrator
  family that the run would use without terms: for the 10 supported fused
  families, the generic driver runs the family's fused twin in contiguous
  blocks of `16384` particle slots (ocean pass, active auxiliary-stream
  sampling and rotation, `velocity_add` drivers in module order, guarded
  combine `select(S == 0, U, U + S)`, optional lock pass on `alpha != 0` with
  3-D `W` zeroing and `select` replacement, final arrival check, and all-masked
  hold/revert); for families that dispatch to `"unfused"`, it calls the unfused
  integrator on the whole array with `stage_hook`, `final_hook`, and `w_hold`;
  for `"side_3d"`, it calls `numerics/side_velocity.py:side_step_3d` on the
  whole array with `stage_hook` (and refuses a velocity lock).
  When horizontal diffusion runs (`split` or `split_rk`), `_restore_locked_kick`
  restores every kicked array where `kh_scale == 0` right after the horizontal
  kick and before any `A_z` kick. When every velocity term is zero and
  `alpha == 0`, the generic driver reproduces the reference step bit for bit.
  Unsupported families (`pchip_*`, `*_dl` depth-linear, `euler_combined_em`,
  and `rk45`) are refused before any output.
- In a pure sea-ice run
  (`ResolvedModules.primary_mask` set by `modules.sea_ice`), `euler_step` /
  `rk2_step` / `rk4_step` receive `ice=IceStepArgs(...)` and dispatch to
  `numerics/ice_drift.py:ice_step_2d`, which evaluates every stage with the
  concentration-masked barycentric stencil, records the `all_masked`, `outside`,
  and step-start concentration scratch arrays, and checks arrival containment
  (`sea_ice/pure.md` §1).

The velocity-interpolation method is described in `velocity_interpolation.md`
and `interpolation.md`, the integration schemes in `time_integration.md`, the
vertical motion in `vertical.md`, and the diffusion kick in `diffusion.md`.

**The vertical column step.** In a 3-D run whose physics modules write a
vertical velocity or a sea-surface or bed outcome, the column step is active;
it runs when it also has work, a `vertical_velocity` kernel or the `A_z` kick
(`kelp.engine.column.ColumnStep`, `dev/integrators.md`). It runs right after
the step function and before the periodic fold: `N_sub` sub-steps of the `A_z`
kick, the modules' vertical velocities and the sea-surface and bed outcomes on
each particle's column. It takes the `A_z` kick over from the step function,
which then runs without it; with one sub-step and no terms it equals the kick
of a run without modules bit for bit. Its status proposals go to the resolver
below. Runs without modules, and active column steps without work, change
nothing and build no driver.

**Periodic fold.** With `numerics.periodic_lon`/`periodic_lat` set
(idealized channel domains), a post-step fold (`_apply_periodic_wrap`) maps
drifting particles (the mobile set: ALIVE and SURFACED) that stepped past the
window back into it — BEFORE the beaching hook and recording, so both see
in-window positions. The mesh must carry a ghost band past the window (the fold
adds no seam connectivity); in-window particles are bitwise untouched, and the
feature off is byte-identical. See `configuration.md`.

**Beaching hook, `post_step` kernels, status resolution, and Stage 7b
`post_resolve`.** If beaching is enabled, a post-step hook
(`_apply_beaching_hook`) runs after the integrator and periodic fold and before
the time clock advances. It may turn particles that contacted the coast or
shallow water into BEACHED (criteria skipping `SURFACED / FROZEN_IN`, while
`on_failure` still remaps stage failures), and may release previously beached
particles back to ALIVE (skipping particles with reason `LANDFAST`). When
beaching is disabled the hook is skipped entirely and the path is unchanged.
See `beaching.md`. Immediately after the beaching hook, when the run has an ice
source (`primary_mask` or a `masked_uv` ice stream) and either a `post_step` or
`post_resolve` kernel, `engine/primary_ice.py:post_eval` (pure mode) or
`stream_ice_inputs` (two-state mode) evaluates the end-of-step concentration,
masked ice speed, coastal flag, `ice_end_all_masked`, and any `conc_at`
thickness at the post-hook positions (anchors for `BEACHED` particles). Then
any `post_step` kernels of configured 2-D or 3-D physics modules run on the
folded end-of-step state (`kelp.engine.column.PostStep`; buoyancy
re-entrainment in 3-D, `sea_ice_post` in pure mode, or two-state switching
rules in 2-D/3-D), returning their status proposals and any property writes
(applied via `state.with_extras` before resolution) and appending their
proposals to the column step's proposal when it ran. Every step then passes the
state through the status resolver (`resolve_state` in
`src/kelp/engine/status.py`) with the beaching outcome as its base and those
proposals (without proposals the resolver returns the state unchanged; the
resolution rules and declared codes are documented in `docs/dev/engine.md`).
Immediately after `resolve_state` and before the clock advance and
`stats.update`, Stage 7b runs any `post_resolve` kernels
(`kelp.engine.column.ResolveStep`) on slots whose pre-activation baseline was
not terminal and whose resolved status is not `NOT_RELEASED`, booking switch
positions, counters, and diagnostics at geographic coordinates and clearing any
per-step transient flags (`ice_forced`).

**In-run statistics.** With a `statistics:` section the loop keeps the state
of each step before the integrator (after the delayed releases of that step,
before the maximum-age retirement, so an expiry is seen as a status change of
the step)
and, after the beaching hook and the time advance, calls
`stats.update(before, after, global_step, fields=...)` (`StatisticsSet.update`).
When no item samples forcing quantities, `fields` is `None` and nothing extra is
built; otherwise the loop passes a read-only `StepFields` record of the step's
start and end forcing brackets (including any scalars listed in
`statistics.variables`, which enter the internal read set without being written
to trajectory output), and the set's endpoint sampler interpolates only the
requested quantities and particles without mutating snapshots or the cache. The
items never change the particle state, so the trajectories are those of the run
without statistics. `stats.begin` runs once before the loop, when the record
clock origin is known; after the loop (and at every checkpoint step) the set
commits a generation of its store, and with checkpoints writes a standalone
restart beside it. Without the section none of this runs. See `statistics.md`.

**Recording.** Output is emitted every `output_freq` steps. On an output step,
any requested scalar fields are sampled at the post-step particle positions
(`_sample_record_fields`); on a rotated mesh the positions and velocity
diagnostics are un-rotated back to geographic on a copy for output
(`_geo_view_for_record`) while the working state stays in the mesh frame. The
snapshot is then handed to `writer.append` (which casts the float record
variables — including written record-scope float module properties — to float32
only with `numerics.output_float32`; 1-D trajectory-scope summaries stay in
their declared dtype and the run itself stays float64,
`io_and_time/output.md` §5). Restart checkpoints are written at
the configured interval. Field sampling is covered in `field_sampling.md` and
the rotated frame in `coordinate_frame.md`.

```mermaid
sequenceDiagram
    participant L as run_single_realization
    participant V as _build_vel_payload / _VelCache
    participant S as step_fn (euler/rk2/rk4/rk45)
    participant B as _apply_beaching_hook
    participant P as _sample_record_fields
    participant W as TrajectoryWriter
    loop each step
        L->>L: capture status_base/reason_base (when post_resolve exists)
        L->>L: _activate_and_init (delayed release + init_particles/status.initial; deferred after forcing check in resume mode)
        L->>V: velocity for this time (break if forcing exhausted)
        V-->>L: VelocityField or LazyLerpField (+vel_next, dt_to_next)
        L->>L: capture prev_state, then expire_aged (time.max_age_days only)
        opt Stage 2: passive streams and primary scalars, update_state kernels
            L->>L: sample_passive, sample_primary (t_start, held over step) + UpdateStep.run
        end
        opt Stage 3 lock: state velocity_lock kernel
            L->>L: LockStep.run (alpha, kh_scale from step-start status/reason)
        end
        L->>S: step(state, vel, mesh, dt, time_dir[, terms=VelocityTerms | ice=IceStepArgs], ...)
        S-->>L: new ParticleState (direct kernel, generic RK driver with adds/lock + kh_scale restore, or ice_step_2d)
        opt vertical column step (3-D runs with physics modules)
            L->>L: ColumnStep.step (A_z kick, vertical_velocity terms, boundary outcomes)
        end
        opt periodic fold (numerics.periodic_lon / periodic_lat)
            L->>L: _apply_periodic_wrap
        end
        L->>B: beaching hook (if enabled; coastal criteria skip SURFACED/FROZEN_IN)
        B-->>L: state, wet_streak (stored in state.extras via with_extras)
        opt ice end-of-step evaluation (primary_mask or masked_uv stream)
            L->>L: primary_ice.post_eval / stream_ice_inputs (ice_conc, ice_speed, coastal, ice_thick)
        end
        opt post_step kernels (2-D or 3-D runs with physics modules)
            L->>L: PostStep.step (status proposals + property writes, e.g. re-entrainment, sea_ice)
        end
        L->>L: resolve_state (status changes after the hook)
        opt Stage 7b: post_resolve kernels
            L->>L: ResolveStep.run (outcome booking and diagnostics against step-start baseline)
        end
        L->>L: advance sim_time clock (temporal_interp mode)
        opt statistics section
            L->>L: stats.update(state before, state after, global step[, fields])
        end
        alt output step
            L->>P: sample scalars at record point
            P-->>L: sampled dict
            L->>L: mask_dormant_for_record (NaN for NOT_RELEASED and hidden EXPIRED)
            L->>W: append(state, time, sampled)
        end
    end
```

### Status sets

Which particles each part of a step treats is defined by named sets of
`ParticleStatus` codes (`src/kelp/core/particles.py`, tested with `in_set`):

- **Mobile** (`MOBILE_STATUSES`: `ALIVE`, `SURFACED`) — particles that drift
  with the horizontal flow.
- **Column** (`COLUMN_STATUSES`: `ALIVE`) — particles that move in the vertical
  (`SURFACED` particles stay at `z = 0`).
- **Coastal** (`COASTAL_STATUSES`: `ALIVE`, `SURFACED`) — particles eligible to
  beach (same codes as mobile, kept as a separate set).
- **Immobile** (`IMMOBILE_STATUSES`: `BEACHED`, `SETTLED`) — stay where they
  are and may become mobile again.
- **Terminal** (`TERMINAL_STATUSES`: `OUTSIDE`, `EXPIRED`, `RETIRED`) — never
  move again.

(`MODULE_STATUSES = (6, 7, 8)` groups the three codes only a run with modules
declares.)

**The mobile-set step wrapper.** The integrators and Numba kernels move `ALIVE`
particles only and skip every other status. In `run_single_realization`, the
loop selects `_step_mobile` (`src/kelp/tracking.py:_step_mobile`) when the run's
modules declare `SURFACED`, and `_step_direct` (a direct `step_fn` call)
otherwise. When any particle is `SURFACED`, `_step_mobile` presents `SURFACED`
particles to `step_fn` as `ALIVE`, then restores `SURFACED` (preserving the
status dtype) and resets `z = 0` for those that remain `ALIVE` (any particle
that fails in the step stays `OUTSIDE` with its reverted position and reason).
Without a `SURFACED` particle, `_step_mobile` calls `step_fn(state, ...)`
directly.

**Which part of the step reads which set:**

- `step_fn` (via `_step_mobile` when `SURFACED` is declared): **mobile**
  (restoring `z = 0` on `SURFACED`).
- `_apply_periodic_wrap` (plus `NOT_RELEASED` on the initial fold), exact-nearest
  re-anchor on resume, and `_sample_record_fields`: **mobile**.
- `_apply_beaching_hook` (`on_failure` remap, containment subset, and
  `evaluate_beaching` criteria): **coastal** (`SETTLED` and `RETIRED` never
  beach; coastal criteria also skip `SURFACED / FROZEN_IN` and
  `SURFACED / ICEBERG` via `numerics/beaching.py:coastal_set`, while
  `on_failure` skips `SURFACED / ICEBERG` and still remaps other stage
  failures; a `SURFACED` particle that beaches clears its reason to `0`, and
  resuspension skips `LANDFAST` and always returns to `ALIVE`).
- `expire_aged`: **mobile** (`ALIVE`, `SURFACED`), plus `BEACHED` when
  resuspension is enabled or its reason is `LANDFAST`, plus `SETTLED` when its
  reason is `GROUNDED` (any other `SETTLED` and `RETIRED` never expire in this
  version).
- `mask_inactive_velocity` (record output): **mobile** for `vel_u`/`vel_v`,
  **column** for `vel_w`.
- Presence maps (`visualization/stats.py`): **mobile**.


## 3. Core data structures

Three structures carry essentially all of the run's state. Everything else in
the code reads or transforms one of them.

### `Mesh` — the static grid

Authoritative definition: `src/kelp/core/mesh.py:Mesh`.

The mesh is loaded once by the reader and never changes during a run. It holds
the unstructured grid geometry and the connectivity needed to find which cell a
particle is in.

| field | shape / type | meaning |
|---|---|---|
| `nodes_lon`, `nodes_lat` | `(N,)` | node coordinates, degrees |
| `depth` | `(N,)` | bottom depth at each node, metres, **positive-down** |
| `elem_nodes` | `(E, max_verts)` int | element→node connectivity, **0-based, -1 padded** (FESOM2 max_verts=3; FESOM-C 4) |
| `elem_center_lon`, `elem_center_lat` | `(E,)` | element centre coordinates |
| `node_to_elems`, `node_to_elems_count` | `(N, max_conn)`, `(N,)` | node→element adjacency (the local stencil) |
| `sigma` | `(K,)` | vertical interfaces — physical depths for z-level meshes, sigma values for sigma meshes; empty for 2D |
| `vertical_coord` | `"zlevel"` / `"sigma"` | selects the vertical-geometry backend |
| `rotation_angles` | `(α,β,γ)` or `None` | the Euler frame the coordinates live in; `None` = geographic |
| `metadata` | `dict` | reader and run facts: e.g. the u/v data prefix `uv_data_last` (int `(N,)`; HEALPix, and FESOM 1.4's last wet level per column), the FESOM2 element bottoms `uv_data_last_elem` (int `(E,)`, each element's last wet layer) and `elem_bed` (float `(E,)`) from the mesh diagnostic's `nlevels` / `zbar_e_bottom` (with `elem_ulevels` when it has `ulevels`), the last wet layer of FESOM2's nodes and elements, `node_last_layer` (int `(N,)`, from `nlevels_nod2D`) and `elem_last_layer` (int `(E,)`, from `nlevels`), below which a missing velocity is zero (`io_and_time/finding_files.md` §2), and `scalars_filled_down` (HEALPix, FESOM 1.4), which the module scalars read near the bed (`field_sampling.md` §2), `mesh_cut` (regional-extract / crop tag set by the FESOM2 and HEALPix readers), `bed_stepped` (`True` on HEALPix when the bed comes from the deepest finite level), `node_first_layer` / `elem_ulevels` (ice-shelf cavity layers), and the uncut level table `sigma_full`; shared by shallow copies of the mesh |

The spatial search index (grid hash with its `(N, 3)` node coordinate table
`_node_xyz`, plus a lazily built KD-tree) is attached to the mesh by
`build_search` during `load_mesh`. Several other quantities —
element areas, coastal-element flags, the depth-linear data-point tables
(`_uv_depth_points`, one per placement and layout — node or element —, valid
while `sigma`, the bed (`depth`; `metadata["elem_bed"]`) and the declaration
(`metadata["uv_data_last"]`; `["uv_data_last_elem"]`) are the objects they
were built from — assign a new array to change one, a write in place is not
seen; replaced, never mutated, so a shallow copy never sees another's
rebuild) — are computed lazily and cached on the
mesh the first time a subsystem needs them.

### `VelocityField` — one time snapshot of the flow

Authoritative definition: `src/kelp/core/io.py:VelocityField`.

A `VelocityField` is the velocity (and associated fields) at one instant,
produced by `reader.read_velocities`.

| field | shape | meaning |
|---|---|---|
| `u`, `v` | `(E,)` 2D / `(K-1, E)` 3D | horizontal velocity; mesh location given by `uv_layout` (`"element"` or `"node"`); `(K, N)` for level data (below) |
| `uv_vertical` | `"layer"` / `"layer_linear"` / `"level"` | vertical placement of `u`/`v`: layer centres read per layer (default), layer centres read linearly in depth, or levels read linearly in depth (`vertical.md` §2.1) |
| `eta` | `(N,)` | sea-surface height at nodes |
| `w` | `(K, N)` or `None` | vertical velocity at interfaces; `None` for 2D |
| `t` | `float` or `None` | the snapshot's time, when the reader sets it |
| `kh_zonal`, `kh_meridional` | `(N,)` / `(E,)` or `None` | horizontal diffusivities; both present together or both absent |
| `kh_layout` | `"node"` / `"element"` or `None` | mesh location of the Kh fields |
| `scalars` | `dict` or `None` | optional node-based scalar fields for trajectory sampling |
| `az` | `(K, N)`, `(M, E)`, or `None` | vertical diffusivity at interfaces (`diffusion.var_az`): `(K, N)` on node meshes, `(M, E)` on `SideGrid.az_columns` on side-velocity meshes |

The constructor checks the placement against the shapes: a 2-D field (`u`
1-D) is always `"layer"`; `"level"` needs node layout, with or without `w`,
and `"layer_linear"` takes node or element layout; with `w` present,
`"layer"`/`"layer_linear"` need `K-1` rows of `u` and `"level"` needs `K`
(so FESOM2 u/v delivered on the
levels raise instead of running on their first `K-1` rows). Every blend
(`lerp`, `LazyLerpField`, the PCHIP reconstruction) carries `uv_vertical` and
refuses parents of mixed placement (`_require_same_uv_vertical`); the shared
snapshot cache carries it in its metadata.

`VelocityField.lerp` produces the time-interpolated blend of two snapshots.
`LazyLerpField` (`src/kelp/core/io.py:LazyLerpField`) is its lazy
counterpart: a view over two snapshots and a blend weight that materializes
each field only on first access and caches the result. The blended values are
bit-identical to the eager `lerp`; the laziness exists purely so a step that
reads only `eta`, or whose fused kernel reads the two raw snapshots directly,
does not pay to blend `u`/`v`/`w` it never touches. This is the payload type
the temporal-interpolation path hands the integrator (§2).

### `ParticleState` — the particles, at one moment

Authoritative definition: `src/kelp/core/particles.py:ParticleState`.

`ParticleState` is the only structure that changes during the loop, and it
changes by replacement, not mutation: each integrator step returns a new
`ParticleState` built with `.replace()` (and per-particle properties are
updated with `.with_extras()`), leaving the previous one intact (this
is what lets the beaching hook compare against the pre-step status cheaply).

| field | shape | meaning |
|---|---|---|
| `lon`, `lat` | `(P,)` | particle positions, degrees |
| `z` | `(P,)` | depth, metres positive-down (zero in 2D) |
| `status` | `(P,)` int32 | `ParticleStatus`: ALIVE (1) / BEACHED (2) / OUTSIDE (3) / NOT_RELEASED (4, delayed release — frozen until its step, written as a gap) / EXPIRED (5, only with `time.max_age_days` — maximum age reached, irreversible; its final position is written once, then a gap) / SURFACED (6), SETTLED (7) and RETIRED (8) (declared only in a run whose modules state a boundary outcome or status proposal producing them; emitted by the absorbing boundary outcomes of the vertical column step and by `post_step` status proposals; output flag tables list them only when declared) |
| `nearest_node` | `(P,)` int | cached nearest mesh node (-1 = unknown) |
| `u`, `v`, `w` | `(P,)` or `None` | last interpolated velocity at the particle (flows to output as `vel_*`, NaN where the particle did not move with that component through the step: mobile set for `u`/`v`, column set for `w`; no `w` in 2-D) |
| `failure_reason` | `(P,)` int8 or `None` | per-particle `StatusReason` (also named `FailureReason`) code explaining why a particle changed status or died (0–4 always declared; 5–12 proposable by physics modules and declared when a module proposes or initializes them, e.g. `ICE_ABSENT` = 5, `LANDFAST` = 9, and `FROZEN_IN` = 11 for `modules.sea_ice`, and `MELTED` = 6, `GROUNDED` = 10, and `ICEBERG` = 12 for `modules.iceberg`; allocated under `mode.track_failure_reason` or when the run's modules need reasons; populated by all integrator paths — fused kernels included since 2026-08; output variable keeps its name `failure_reason` and lists the run's declared codes in `flag_values`/`flag_meanings`) |
| `elem` | `(P,)` int32 or `None` | carried containing element (`elem_search: walk`); `None` otherwise |
| `release_step` | `(P,)` int32 or `None` | delayed-release activation step; `None` without a delayed release |
| `release_lon`, `release_lat`, `release_z` | `(P,)` float64 or `None` | release position in the mesh frame, set when the run starts at global step 0, checkpointed; written (geographic) as the output's `release_*` variables. `None` only for a state resumed from a restart older than output format 2 |
| `extras` | read-only `Extras` mapping of `str` to `(P,)` array | per-particle properties (`src/kelp/core/properties.py:PropertySpec`), empty by default; carried by `replace`, `subset` and `snapshot` (added under `"extras"` only when non-empty) and updated only via `with_extras` (returns a new state). Holds `wet_streak` (`int32`) when beaching is enabled and any properties declared through `run_single_realization(..., properties=...)` or `run_single_realization(..., modules=...)`; checkpointed in restarts (except `restart=False` diagnostics); record-scope properties of configured modules with `to_write=True` (float properties such as buoyancy's `w_sink`, and integer properties such as DVM's `dvm_phase` in their own dtype with the record fill) are written as `(trajectory, time)` record variables and trajectory-scope properties (`scope="trajectory"`, such as `sea_ice`'s `ice_end_*`, `landfast_*`, `year_class`) are written as 1-D `(trajectory,)` summary variables in their own dtype, while `wet_streak`, properties with `to_write=False`, and those passed only through `properties=` are not written |

A `ParticleState` is seeded from the initial-position file at the start of the
run and is the object passed into, and returned from, every integrator step.


## 4. Where to go next

Each subsystem has its own focused document. This overview only
names the boundaries; the depth lives there.

- **`localization.md`** — how a particle's position is mapped to a mesh node
  and containing element (the grid-hash / KD-tree search and containment test).
- **`velocity_interpolation.md`** — how `u`/`v` are interpolated from the mesh
  to a particle position (least-squares and barycentric methods).
- **`time_integration.md`** — the Euler / RK2 / RK4 schemes and how the
  multi-stage integrators evaluate velocity at intermediate substep times.
- **`vertical.md`** — 3D vertical motion: z-level and sigma column geometry and
  the vertical-velocity interpolation.
- **`diffusion.md`** — the stochastic diffusion kick: uniform / Euler-Maruyama /
  Milstein schemes, composition modes, and the counter-based RNG.
- **`beaching.md`** — the beaching criteria, the post-step hook, and tidal
  resuspension.
- **`coordinate_frame.md`** — the optional rotated coordinate frame for
  pole-safe tracking, and why output is always geographic.
- **`field_sampling.md`** — sampling temperature, salinity, or any node-based
  scalar along trajectories.
- **`io_and_time.md`** — time-coordinate handling, the snapshot cache, the time
  bracketing and lazy blending, and the trajectory writer / restart format.
- **`statistics.md`** — in-run statistics: counts, failures, section and horizon
  crossings, snapshots, fixed-point sums and products, level-set crossings with
  holds and row properties accumulated at every step into a statistics store; its
  merges, reading and post-run analysis helpers.
- **`buoyancy.md`** — settling and rising particles (`modules.buoyancy`):
  prescribed `w_sink` sources, nine seawater drag laws via `kelp.api.seawater`,
  surface and bed boundary outcomes, and surface re-entrainment.
- **`sea_ice.md`** — sea-ice drift (`modules.sea_ice`, pure and two-state
  modes): concentration-masked velocity interpolation, velocity lock and
  horizontal-diffusion restore, ice-end, freeze-in, release, and `LANDFAST`
  rules, year class, sampled diagnostics, clock and cadence checks,
  concentration units, FESOM2 vector frame, HEALPix wet mask and open water,
  and 1-D trajectory summaries.
- **`aux_streams.md`** — auxiliary forcing streams (`data.aux_streams`):
  configuration, stream clocks, the `cf_latlon`, `fesom2`, and `healpix` stream
  readers, calendars, coverage, cadence, units, vector frames, memory and
  read-ahead, limits, and module-author interfaces (`update_state`,
  `velocity_add`).
- **`surface_drift.md`** — surface drift (`modules.windage`, `modules.stokes`):
  direct 10-m wind drag (linear depth taper, surface-only, relative wind,
  seed-column factors) and wave-induced Stokes drift (Phillips, exponential,
  and monochromatic depth profiles, 2-D height-free archives, explicit wind
  fraction, missing-sample counter, masked coastal band, coupled-wave caveat).
- **`bgc_traits.md`** — super-individual weight and mortality
  (`modules.bgc_traits`): exact exponential decay of `bgc_n`, constant/drawn/field
  mortality, Q10 temperature scaling, primary passive scalar sampling,
  retirement below a threshold, and dynamic statistics weights.
- **`oil.md`** — oil spill drift, weathering, and wave entrainment
  (`modules.oil`): surface slicks and submerged droplets, Fingas and MEDSLIK
  evaporation, integer-quanta mass budgets, breaking-wave entrainment and rise
  laws, oil records and emulsification, wind drag, Stokes drift, and sea-ice
  velocity ramp.
- **`biofouling.md`** — algal biofouling of microplastic spheres
  (`modules.biofouling`): biofilm growth, size and density evolution, and
  seawater settling laws in 3-D z-level runs.
- **`regulated_sinking.md`** — nutrient-regulated phytoplankton sinking
  (`modules.regulated_sinking`): relaxation and logistic sinking-index laws
  driven by 3-D dissolved inorganic nitrogen.
- **`iceberg.md`** — icebergs (`modules.iceberg`): drift with the current over the
  draft, the wind and the sea ice, melt, capsize, grounding, breakup: keys, choice of
  the melt, refusals, and the index of `iceberg/inputs.md` (fields, seed file, coasts),
  `iceberg/physics.md` (equations), `iceberg/output.md` (output, statistics) and
  `iceberg/meltwater.md` (runs of the fragments and the meltwater).
- **`interpolation.md`** — formula-level reference for every
  interpolation method, keyed by config option.
- **`configuration.md`** — the full YAML configuration reference:
  every option, the file-discovery rules, and the common pitfalls.

## 5. References

- De Dominicis, M., Pinardi, N., Zodiatis, G., & Lardner, R. (2013). MEDSLIK-II, a Lagrangian marine surface oil spill model for short-term forecasting – Part 1: Theory. *Geoscientific Model Development*, 6(6), 1851-1869. https://doi.org/10.5194/gmd-6-1851-2013
- Fingas, M. F. (2004). Modeling evaporation using models that are not boundary-layer regulated. *Journal of Hazardous Materials*, 107(1-2), 27-36. https://doi.org/10.1016/j.jhazmat.2003.11.007
