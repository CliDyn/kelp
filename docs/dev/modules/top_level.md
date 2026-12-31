# Developer notes — orchestration, output, command line, figures (top level, `visualization/`)

> **Covers:** what each module holds, its main trap, and where its notes are.
> **Index:** [README.md](../README.md).
> **Code:** `src/kelp/tracking.py:run_tracking`.

## Top level

- **`seedcheck.py`** — the seeds of a run against its mesh, one set of functions for
  `kelp run` and `kelp info`: the refusal of negative depths, the `Seeds:` line and its
  warnings; `count_at_rest`, the alive particles without velocity at the end of a run on a
  mesh with `sides`. `run_tracking` hands the nearest nodes it found to
  `run_single_realization(start_nodes=)`, so a run searches them once. Notes:
  [tracking.md](../tracking.md).
- **`resume.py`** — the parts of a resumed run that need no time loop: the run record that makes two jobs the same run
  (`run_record`, `first_difference`), the search and check of the last complete checkpoint (`find_checkpoint`,
  `verify_checkpoint`), the wall-clock budget (`WallBudget`, exit status 75) and the stop at SIGTERM (`StopFlag`,
  `install_sigterm`), and the outputs a run from step 0 replaces
  (`replaced_stores(config, output_path)`, printed by the run and `kelp info`; one path per realization from
  `realization_path`), refused where one of them would replace what the run reads (`refuse_output_over_input`: mesh, `data`
  paths, streams, maps, eddy velocity; also in `kelp info`). It never imports `kelp.tracking`. Notes: [tracking.md](../tracking.md).
- **`side_checks.py`** — pre-output checks for side-velocity runs (`refuse_run`
  allow-list + optional `reader.check_run`, `check_layout` checking agreement of
  declaration, `mesh.sides`, `probe_uv_layout`, and 3-D `mesh.sigma` vs
  `sides.vertical.nominal`) and general option/layout/periodic-window/rk45 checks
  (`refuse_run_options`, `_check_uv_vertical_option`, `_validate_uv_compat`), shared
  by `run_tracking`, `kelp info`, and `FlowSampler` without importing `tracking` or
  `integrators`; `long_step_text` (step over whole cells) and `kick_size_line`
  (`hastings1970` kick length), shared by the run and `kelp info`. Notes:
  [tracking.md](../tracking.md).
- **`tracking.py`** — orchestration: `run_tracking` (config → mesh → reader →
  realizations → writer), `run_single_realization`, `track_particles`; the record
  clock, the lazy temporal-interp payload, the beaching, sampling, rotation and
  edge-walk hooks, fail-fast checks before the writer exists, `mode.uv_vertical`
  (every field the velocity cache stores is marked and checked,
  `_mark_depth_linear`), the `max_levels` cut (`_apply_max_levels`, defined in
  `readers/__init__.py` with `_open_run_dataset`, the one open path shared with
  `kelp info`) and the reader hook `prepare` (with the run's mode). Notes:
  [tracking.md](../tracking.md); also: periodic windows (`NumericsConfig.periodic_lon`),
  the `start_date` resolution (`TimeConfig`), the shared-fields tag
  (`NumericsConfig.shared_fields_dir`) and the grid-hash / exact-guard calls of
  `run_tracking` in [config.md](../config.md); the time bracket and the PCHIP stencil in
  [integrators.md](../integrators.md); the lazy payload in [core.md](../core.md)
  (`core/io.py`); the `comment` the sampled variables get in [writers.md](../writers.md);
  the surface elevation of the sigma step and the cache's rule for an all-NaN W
  record in [readers.md](../readers.md); the in-run statistics hook (`stats.begin`,
  `stats.update`, the statistics checkpoints, the trajectory selection) in
  [tracking.md](../tracking.md) and [statistics.md](../statistics.md).
- **`writers.py`** — trajectory output, format 2 (CF trajectory; NetCDF4 or Zarr by
  file extension), checkpoints and standalone restart files (with the in-run
  statistics' state when given: `restart_stats__<item>__<name>`). A NetCDF file is
  locked while open; `numerics.output_flush_every` makes it readable mid-run. Notes:
  [writers.md](../writers.md).
- **`w_reconstruct.py`** — offline W from u, v and ssh (FESOM2 z-level only),
  positive down. Notes: [numerics.md](../numerics.md).
- **`w_reconstruct_healpix.py`** — offline w from layer u, v and d(ssh)/dt on
  the full grid of HEALPix NEST pixels (not KELP's dual `Mesh`): finite-volume
  pixel geometry, layer divergence, conservative masked filter, coastal ring
  fill, `reconstruct_w_record` (one record, all interfaces, positive up); the
  driver is `utils/reconstruct_w_healpix.py` (YAML, output store, resume).
  Shares only `w_reconstruct.compute_ssh_tendency` with the FESOM2 tool. Trap:
  the Numba kernels and their pure-Python fallback must give the same numbers
  (no reductions across parallel iterations). Notes: [numerics.md](../numerics.md);
  user doc [../w_reconstruction.md](../../w_reconstruction.md) §6.
- **`cli/main.py`** — the `kelp run|info` console script; `--temporal-interp` and
  `--checkpoint-freq` default to None so the YAML values pass through; `info` opens the
  dataset as a run does (`readers._open_run_dataset`: the `max_levels` cut,
  `ncinput_v` / `ncinput_w` / `ncinput_eta` / `ncinput_scalars`, the `var_az`
  diffusion block, the stamp options; then the reader's `prepare`, with the run's
  mode; for HEALPix the store of each variable read, `describe_stores`) without
  importing `tracking.py` (except `tracking.diffusion_line` when diffusion is enabled). Notes:
  [tracking.md](../tracking.md); what `kelp info` applies and prints (the grid-hash
  cell) in [config.md](../config.md) and [mesh.md](../mesh.md).

## visualization/

Matplotlib helpers, no core module depends on them. Notes (what the package
exports): [visualization.md](../visualization.md). Per file (module contents, not all
of them exported):

- **`visualization/core.py`** — `TrajectoryDataset` (load and access trajectory
  files), `display_coords`. Notes: [visualization.md](../visualization.md).
- **`visualization/plot_2d.py`** — `plot_mesh`, `plot_mesh_nodes`, `plot_field`,
  `plot_trajectories`, `plot_diagnostics`. Notes: [visualization.md](../visualization.md).
- **`visualization/plot_3d.py`** — `plot_mesh_3d`, `plot_trajectories_3d`
  (pyvista/vtk when available, else matplotlib), `build_pyvista_mesh`. Notes: [visualization.md](../visualization.md).
- **`visualization/animation.py`** — `TrajectoryAnimator`. Notes: [visualization.md](../visualization.md).
- **`visualization/stats.py`** — `compute_presence_probability`,
  `compute_presence_density_mesh`, `compute_status_ratios`. Notes: [visualization.md](../visualization.md).
