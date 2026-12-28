# Configuration: what the `statistics` section refuses

> **Covers:** the combinations that stop a run before it writes any output.
> **Index of the guide:** [configuration.md](../configuration.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/statistics/config.py:check_statuses`, `src/kelp/statistics/config.py:check_weights_property`, `src/kelp/statistics/config.py:lock_writer_of`, `src/kelp/statistics/config.py:check_velocity_terms`.

### 7.5 What is refused when the run starts

Some combinations need the run, not the config alone; they are refused by
`kelp run` before any output exists. `kelp info` already refuses those the config and
the dataset's time axis decide alone: the 2-D keys of the first bullet except a line's
`depth_range`, the periodic window, the `along_path` refusals, a `seed_grid` against
the seed file, a calendar window on a time axis without
calendar epoch, `regions` `source_labels.layer` out of range, `age_moments`
`along`/`across` entry-count mismatch and velocity `I_max >= 2³¹ − 1`, the
`snapshots`, `age_moments` and `pair_separation` ages when `numerics.dt` is set in
the configuration (a configured `dt` that is not a finite number > 0 too), and the
refusals of the weight column and of the cluster column (including the shard rule
below) when the seed file exists, and the integer headroom check when it knows the
scope and the step length (`statistics.headroom` or the seed file, `statistics/memory_and_cost.md`
§11).

- `depth` in a `by`, a `horizon_crossings` item, a line with `depth_range`,
  `release_depth` in `cohorts.by`, `w` or `z` in `sums` or `log_properties`,
  `surface_contact` or `z` or `w` in `extrema` of an `along_path` item,
  `depth_bins` on a `references` entry, or `down` or `vertical.depth_bins` on a
  `face_transports` item in a 2-D run (`mode.Fdrift3D: false`);
  likewise a `references` entry without `depth_bins` in a 3-D run;
- `w` in `sums`, `log_properties` or `extrema` on a sigma mesh (`mesh.type: fesomc`, `fvcom`,
  where vertical velocity is a dia-sigma flux) and in a run whose layers move
  with the sea surface (there it is the flux through the moving layers;
  `mesh.moving_layers: off` allows it on
  `nemo`, `mitgcm` and `oceananigans`; the layers of `roms`, and of `mom6` with `ssh`, always move);
- in a run whose modules declare one of the statuses `surfaced`, `settled` and `retired`, any item type
  not extended for them (`field_events`, `field_excursions`,
  `regions`, `age_moments`, `along_path`, `pair_separation`);
- in a run whose modules change the horizontal velocity of the particles (`windage`, `stokes`, `oil`,
  `iceberg`, `sea_ice`), any
  horizontal-velocity quantity (`u`, `v`, `u_eddy`, `v_eddy` and their
  `delta_`/`change_` forms in `sums`, `log_properties` or `along_path`
  `extrema`, `age_moments` with `velocity` or `davis`, `statistics.references`,
  and `statistics.quantities.change_u`/`change_v` — refused at `load_config`,
  `kelp info` and run start; in a run with a `velocity_lock` writer the
  refusal states `the run locks particles to the ice velocity, so <item> would
  report another velocity than the run's`; `sea_ice/output.md` §8, §10.6);
- a weighted item with `every_steps` above 1 when `statistics.weights.property` holds the amount of one step
  (the meltwater of `modules.iceberg`): the steps between would be left out;
- `change_sums` without `log_properties` or `z` in `change_sums.products`, and
  `delta_z` in `sums`, in a 2-D run;
- a `crossings`, `horizon_crossings`, `field_events`, `regions`, `age_moments`,
  `along_path`, `pair_separation`, `face_transports` or `field_excursions` item together with `numerics.periodic_lon` or `numerics.periodic_lat`
  (the periodic fold moves a particle without a path between its two positions);
- an `along_path` `extrema` field with several entries, and an `exposure` without
  `layer` on a label definition of several layers;
- a `seed_grid` whose product times `time.n_pulses` is not the number of particles
  of the whole run, or that a shard without its `shards_meta.npz` manifest declares;
- a `field_events`, `field_excursions` or `age_moments` item whose field is bound to a HEALPix grid
  (regrid to a lon-lat grid first); a `field_excursions` item whose label set has
  several layers without `label_per_entry: true`; a `field_events` item whose distinct
  level-set values exceed 32,766 or whose `label_per_entry: true` label layer
  count does not equal the field's entry count; a `regions` item whose
  `source_labels.layer` is missing on a multi-layer definition or out of range;
  an `age_moments` item whose `along` and `across` fields have different entry
  counts;
- a variable in `statistics.variables` absent from the dataset (probed before any
  writer opens, also by `kelp info`), and a `statistics.derived` entry whose `theta`
  `units` attribute is missing or not one of the accepted spellings
  (`statistics.derived.<name>.theta: variable <v> has units '<u>'`) or whose `salinity`
  has units in kg/kg (`statistics.derived.<name>.salinity: ...`, both also by
  `kelp info` with the dataset);
- a calendar window (`every: 1D` / `1M`), or any ISO `origin` / `every_steps_origin`, on
  a dataset whose time axis has no calendar epoch;
- `every_steps > 1` on a run whose steps are off the sampling grid;
- a grid, label, field, reference or groups file that does not fit (a lon-lat grid whose
  `stop − start` is not a whole number of steps, a file whose centres are not
  regular or do not match the grid, a lon-lat field smaller than 2 × 2 centres, a
  HEALPix file in RING order, a box with no pixel centre, a reference whose
  `layer` count differs from `depth_bins` or whose finite values exceed the bound
  of `u` / `v`, a velocity quantum with `I_max ≥ 2³¹ − 1` when used by a
  `reference` or an `age_moments` `velocity` block, or a `groups` file whose
  variables, integer group values `>= 0`, `group_values` attribute, per-particle
  coverage for `(job, particle_offset .. particle_offset + n_particles)`,
  `trajectory_key`, per-job `n_particles`, `t_g0_hex` or `release_fingerprint`
  (which also covers the seed columns the run's modules read) do not match the
  run, or, in a run that draws random numbers, whose `realization` (recorded by
  `write_groups` for every first pass) is not the run's realization);
- the memory estimate (including resident snapshots of `statistics.variables` and
  sampler/item scratch) above `max_memory_gb`, and any accumulator that does not
  fit `headroom` (the message names a passing quantum or axis where applicable);
- `snapshots` or `age_moments` ages (including `age_bins` upper edges on
  `age_moments`) that are not a whole number of steps of the run's `dt` (the
  nearest whole-step ages are named), and two ages that fall on the same step;
- with static `statistics.weights` (without `property`): a seed row without the
  fifth (weight) column (the first such line is named), a weight that is not a
  finite number, a weight at or beyond 2⁵³ quanta (`|w / quantum| ≥ 2⁵³`), a
  non-zero weight that rounds to 0 at the quantum (their number and the smallest
  weight are named), and a weighted item whose sums could reach 2⁶³ over the
  `headroom` scope (largest term `max(1, max|q_p|)`; a coarser quantum is the way
  out);
- with dynamic `statistics.weights` (`property` and `max` set): `max` without
  `property`, `property` without `max`, `max < quantum`, `rint(max / quantum) >=
  2⁵³` (or overflowing to `inf`), `property` not naming a `float64` record-scope
  `restart=True` property of an active module, `weighted: true` on `regions`,
  `field_events` or `field_excursions`, a start or restart value that is not
  finite or exceeds `max` (also checked in `kelp info`), a weighted item whose
  sums could reach 2⁶³ using `max(1, rint(max / quantum))` as the weight term,
  and during the run any non-finite property value or `|w| > max` (which stops
  the run naming the smallest failing global particle index and step);
- with `statistics.pairs`: a seed row without the sixth (cluster) column (the first
  such line is named), a cluster id that is not a whole number from 0 to 2⁵³ − 1, a
  cluster with one member in the run (the id, the particle and its seed row are
  named), a cluster with more than `max_cluster` members, two members of a cluster
  with different release steps, cohorts or groups, a particle count that is not a
  multiple of `time.n_pulses`, and a shard (a `# kelp particle_offset` header,
  `data.particle_offset`, or an offset other than 0) whose `shards_meta.npz` beside
  the seed file does not list it or was written without `utils/split_seeds.py
  --keep-pairs`; a pair separation beyond the bound of `separation` stops the run
  under `beyond_max: refuse`;
- a resume whose weight column differs from the one the run started with (other
  values or another order; `weights.sha256 differs`) or whose cluster column differs
  (`pairs.sha256 differs`), a resume with a changed
  `fields`, `references` or `groups` file (SHA-256 provenance), or a resume from
  a restart missing a required state array (a crossing summary without `net`, a
  `field_events` restart missing `band`, `band_lo`, `band_hi`, `done` or
  `pending_*`, or with `log_instants` or `change_sums` one of `x_g`, `x_frac`,
  `x_lon`, `x_lat`, `x_z`, `x_ext`, `x_prop_<p>`, or with a home hold `home`, a
  `field_excursions` restart missing `band`, `begin_g`, `begin_frac`,
  `begin_kind`, `max_pass` or (with `label` in `by`) `begin_label`, a `regions` restart missing `open_region`, `open_entry_n`,
  `open_source`, `visited` or any per-particle column, an `age_moments`
  restart missing `turns`, `u_release` or `v_release`, an `along_path` restart
  missing one of its columns, a `snapshots` item with `per_particle: true` missing
  `pos_lon`, `pos_lat`, `pos_z` (3-D) or `pos_state`, or an end record missing one
  of its columns in the `_set` group);
- destinations that collide: the store, its restart file and the trajectory files of
  every realization must be distinct paths as the file system resolves them (a
  symbolic link in a directory is followed), and none may lie inside another (a
  `.zarr` destination or a trajectory file such as `out.nc/stats.zarr`).

Two refusals can also stop a run **mid-run** (leaving the last checkpoint
generation and its standalone restart intact): a finite `sums` or `age_moments`
sample beyond its quantity's `max` under `beyond_max: refuse` (likewise a
`delta_<name>` change or a `change_sums` change beyond its bound), and a
`field_events` step whose active pending passes exceed `pending_capacity`
(raise `pending_capacity` and resume from the restart).

The CLI's `-o / --output` moves the default store with the trajectory file
(`kelp run c.yaml -o other.zarr` writes `other_stats.zarr`); a given
`statistics.output_path` stays where it is.
