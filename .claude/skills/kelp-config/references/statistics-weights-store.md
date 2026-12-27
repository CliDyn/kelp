# Runs with a maximum age or sea ice, weights, row properties, thinning, store

## Runs with a maximum age (`time.max_age_days`)

The key needs nothing in the `statistics:` section; the statistics pick it up from the run.
A particle released at step `r` moves in steps `r … r+N−1` and is EXPIRED from step `r+N`
on, so every item sees it ALIVE at age `N` (a `snapshots` or `age_moments` age equal to the
maximum age counts it at its position) and treats `expired` as an end state of its own:

- `failures` gains `alive_to_expired` and `beached_to_expired` (and `settled_to_expired`
  with `buoyancy.resuspend` or `iceberg`); `snapshots` and
  `age_moments` count it in `ended` under `expired` at every listed age above `N`; `budget`
  gains the status `expired`; `regions` closes an open stay with cause `expired`;
  `field_events` closes its pending passes as unresolved `expired`; `field_excursions`
  ends its open intervals with `end` = `expired`; `pair_separation` closes its pairs
  with cause `expired`; the end record writes `end_status = 3` (`expired`, before
  any declared `settled`/`retired` codes in `end_status_codes`).
- **Closing everything at the store's end.** The expiry happens only when step
  `r + N` is in the run (`r + N <= last step`); otherwise pending passes, open stays
  and open intervals stay open (right-censored). When the statistics should hold no
  open state at the end, by default give the run one step more than the motion: a
  release at step 0 with `max_age_days: 426` at `dt = 3600` s (N = 10224) runs
  `n_steps: 10225`; the last step moves nothing and closes everything, and the
  forcing must reach that one step further. A release cut by the end of the data
  takes `max_age_days` = the whole days available after its release minus 1 and
  `n_steps = 24 × max_age_days + 1` at `dt = 1 h`. The age must be a whole number of
  steps: 425.96 d at `dt = 3600` s is refused.
- Ages listed beyond the maximum age find every particle in `ended`: by default keep
  `ages_days`, `age_bins` and `first_entry_ages_days` at or below `max_age_days` unless the
  `ended` counts are the point.
- Every array with an end-state dim is one entry wider (`failures` two), 8 B per row of
  such an array; the per-particle state and the restart do not grow (`kelp info` and the
  start-up estimate count it).
- The key is part of the compatibility record only when set: a resume, a `legs` or a
  `shards` merge that adds, removes or changes `time.max_age_days` (or `dt`) is
  refused, and a store written without the key keeps its byte-identical layout. A
  `jobs` merge accepts different values when every job sets the key (one release per
  job, each with its own age); a job with it and one without are refused.

## Sea-ice runs (`modules.sea_ice`)

- In `mode: pure`, `modules.sea_ice` declares `RETIRED` (status 8) with reason
  `ICE_ABSENT` (5) and, when `landfast: true`, `LANDFAST` (9). In
  `mode: two_state`, it declares `SURFACED` (status 6) with reason `FROZEN_IN`
  (11) and, when `landfast: true`, `LANDFAST` (9). In both modes, as with every module
  that declares a status of its own (`buoyancy`, `biofouling`, `regulated_sinking` with `to_surfaced`,
  `to_settled`, `to_retired`; `oil`; `iceberg`), the six item
  types not yet extended for module statuses (`field_events`, `field_excursions`,
  `regions`, `age_moments`, `along_path`, `pair_separation`) are refused;
  `budget`, `counts`, `snapshots`, `failures`, `crossings`, `horizon_crossings`,
  `face_transports`, `sums`, and `statistics.end_record` run.
- `failures` maps post-step reason codes through the run's declared `reason`
  coordinate (`0 1 2 3 4 5` or `0 1 2 3 4 5 9` in pure mode; `0 1 2 3 4 11` or
  `0 1 2 3 4 9 11` in two-state mode; codes, not 0-based indices), appends
  `beached_to_retired` in pure mode, and appends `beached_to_surfaced` last in
  two-state `landfast: true` runs (a landfast particle released back into mobile
  sea ice). Stores with different `reason` coordinates cannot be merged.
- Horizontal-velocity quantities (`u`, `v`, `u_eddy`, `v_eddy` in `sums.quantities`, `u` and `v` in
  `log_properties`, `along_path.extrema` and the `change_sums` of `field_events`; `age_moments` with `velocity` or `davis`;
  `statistics.references`; and `kelp.statistics.FlowSampler` /
  `sample_velocity`) are refused at load in both sea-ice modes (pure mode:
  masked primary velocity; two-state mode: velocity lock) as well as whenever a
  run has a `velocity_add` module (`docs/aux_streams.md` §9; `w` keeps its
  normal rules). In pure mode, listing `conc_var` in `statistics.variables`
  keeps it in the physics payload without writing it to trajectory output.

## Row properties, weights, trajectories and store format

- **Row properties (`log_properties`):** `crossings` (`log: true`),
  `horizon_crossings` (`log: true`), `field_events` (`log: true`, `stream` or
  `change_sums`), and `regions` (`log: true`) accept `log_properties: [<names>]`
  from `u`, `v`, `w`, `statistics.variables` and `statistics.derived`, written as
  float64 `prop_<name>` in physical
  flow sign (no `quantities` entry needed). On crossings, horizons and field
  events values are interpolated linearly to `(g, frac)`; on `regions` they are
  the start sample for an entry by release and the step-end sample otherwise.
- **Particle weights (static and dynamic):**
  - *Static:* `statistics.weights: {quantum: 0.001, units: Sv}` plus
    `weighted: true` on the items that should sum them; the weight is the FIFTH
    seed column (`lon lat depth release_sec weight`, depth and release_sec
    written, 0 allowed). Each weight is rounded to whole quanta: a weight ≥ 2⁵³
    quanta, or a non-zero weight that rounds to 0, is refused — pick the quantum
    from the smallest and largest weight. Weights for a transport through a
    section come from `utils/seed_by_transport.py` (kelp-run `references/seeds.md`):
    each is the volume transport a seed carries (m³ s⁻¹, ≥ 0, the sense of each
    crossing gives its sign), so set `units: m3 s-1` and a quantum well below
    the smallest weight.
  - *Dynamic:* `statistics.weights: {property: bgc_n, quantum: 1.0, max: 1.0e+6,
    units: individuals}` reads the weight at every step end from a `float64`
    record-scope `restart=True` property of an active module (such as `bgc_n` of
    `modules.bgc_traits`, `docs/bgc_traits.md`, or `oil_mass` of `modules.oil`,
    `docs/oil.md` — for `oil_mass`, `quantum` and `max` must match `oil`'s
    `mass_quantum_kg` and `mass_max_kg`, and `units: kg` is required; `berg_mass` and `berg_dmelt` of
    `modules.iceberg`: `docs/configuration/module_iceberg.md`). `max` is required with
    `property` and refused without it (`max >= quantum`,
    `rint(max / quantum) < 2^53`). No fifth seed column is required by the
    statistics (though `bgc_n` reads it optionally if present on all rows).
    `q = 0` is accepted on the dynamic path; any non-finite value or `|w| > max`
    stops the run (and is refused at start and in `kelp info`). The headroom
    term is `max(1, rint(max / quantum))` from the configuration — size
    `quantum` for the run's `headroom` and item types (`sums` multiplies by
    `i_max_q`). The interval items `regions`, `field_events`, and
    `field_excursions` refuse `weighted: true` with a dynamic weight.
  - `weighted` without `weights`, and `weights` without a weighted item, are
    refused at load.
- **Trajectory thinning:** `trajectories: {every_nth: N}` keeps global indices
  divisible by N; `trajectories: {sample: p, seed: s}` keeps each particle whose
  hash of `(seed, statistics.job, global index)` falls below the threshold of
  `p` (`0 < p <= 1`; `seed` an integer >= 0, required when `p < 1`; `p = 1` keeps
  every particle). The sample is by default the choice for a seed file written as
  a grid row by row (or any ordered seed file): it keeps about `p * P` tracks
  (binomially, not exactly; the run prints the number) with no stripes, the same
  selection in every shard as in the unsharded run, and another selection for
  another `job` or `seed`. `every_nth` stays when the owner wants exactly every
  N-th particle; on a gridded seed file pick N with no common factor with the row
  length then, or the kept tracks form stripes. Either way the thinned file holds
  the kept global ids in `trajectory` and `n_particles_run` in its attributes
  (`statistics_trajectories = "every_nth:N"` or `"sample:p:seed"`). A selection of
  no particle writes a Zarr store of zero trajectories and is refused for NetCDF
  output (use Zarr or `trajectories: none`).
- **Store, restart and format:** the store goes to `<trajectory stem>_stats.zarr`
  (set `statistics.output_path`, ending in `.zarr`, when the run writes no
  trajectories); with `checkpoint_freq > 0` the standalone restart
  `<store without .zarr>_restart.nc` (e.g. `tracks_stats_restart.nc`) lies
  beside it. In resume mode (`kelp run --resume`, `--max-wall` or `--stop-every`) that
  restart is the run's only checkpoint, and `--resume` finds it from the statistics
  destination: with an explicit `statistics.output_path` a changed `-o` alone still
  resumes the old run (and refuses the missing trajectory store) — change both for a
  separate run. A resumed job continues the SAME store in place (no `--kind legs` merge);
  the resume compares the run record and refuses a changed key by name: the statistics
  compatibility record, the `trajectories` selection and the trajectory format included
  (`numerics.output_float32` too: a float64 store is never continued in float32, nor the
  reverse; the statistics store does not depend on it).
  Free to change between jobs: `pending_capacity`, `max_memory_gb`, and the `numerics` keys
  `resume`, `max_wall_minutes`, `stop_every`, `checkpoint_freq`, `output_flush_every`,
  `prefetch_size`, `prefetch_background`, `shared_fields_dir`, `shared_fields_generation`.
  Keep both output paths as well: the checkpoint is found from the statistics destination,
  and the trajectory store must be the one the checkpoint names.
  While a resumed job runs, the checkpoint's generation stays on disk and the start-up
  estimate adds twice its dense bytes. Any of `variables`, `derived`, `quantities`,
  `beyond_max`, `fields`, `references`, `groups`, `classes`, `end_record`, `seed_grid`,
  `pairs`, a `sample` under `trajectories`, `sums`, `field_events`, `field_excursions`,
  `regions`, `age_moments`, `budget`, `along_path`, `pair_separation`,
  `face_transports`, `by: group`, `by: class`,
  `log_properties`, `first_of_set` on `crossings` (also `false`), `horizon_crossings` `log`
  or `snapshots` `per_particle` writes store format 2; a section without them keeps format 1 byte for byte.
