# NEMO: refusals and known limitations

> **Covers:** every configuration and input refused on NEMO C-grid runs, startup warnings, known limitations, and follow-ups.
> **Index of the guide:** [nemo.md](../nemo.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/readers/nemo/reader.py:NemoReader`, `src/kelp/side_checks.py:refuse_run`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

## 6. Refusals

| what | message source |
|---|---|
| s-coordinates (`VertCoord` other than zco/zps, `e3t_0 != e3t_1d` above the bottom cell) | reader |
| ice-shelf cavities (`top_level > 1`, `misf > 1`, `isfdraft > 0` at wet columns, `IsfCav`) | reader |
| `sample_vars` (and `statistics.variables`) on non-T points | reader |
| `Fdrift3D` with `nemo_grid: tpoint` | reader (`NemoReader.check_run`, via `side_checks.refuse_run`, also in `kelp info`) |
| `rk45`, `temporal_reconstruction` other than linear, `em`/`m1` diffusion | `side_checks.refuse_run` (also in `kelp info`) |
| `kh_zonal != kh_meridional` in 3-D (`"kh_zonal != kh_meridional in 3-D (...; give both the same value)"`), 3-D diffusion with `nemo_partial_cells: porous` (`"diffusion in 3-D with the depth of partial cells on the full layer (cell_metres 'porous')"`), `beaching.criteria` without `on_failure` or with `depth` (`"beaching.criteria ... (give on_failure, which strands a step that ends on land, alone or with coastal_element or stochastic; the criterion depth is for cells that fall dry, which these runs do not have)"`), `beaching.use_eta` / `dry_mask_var` / `zone_depth` (`"beaching.use_eta, dry_mask_var and zone_depth (no cell falls dry in these runs)"`) | same |
| `diffusion.var_az` with `nemo_grid: tpoint` (`"diffusion.var_az: mesh.type 'nemo' reads A_z with nemo_grid: cgrid only; use the constant az_const"`), `diffusion.az_enabled` in 2-D, `var_az` absent from dataset, `var_az` not on W points (`"diffusion.var_az='...' ...; A_z must be given at the layer interfaces (the W points: votkeavt, avt, difvho)"`), or missing values at wet interfaces above the sea floor (`"diffusion.var_az='...': <n> wet cells have no value at an interface above their sea floor in ..."`) | `readers.check_az_source` / `NemoReader.check_var_az` (also in `kelp info` and `FlowSampler`) |
| `diffusion.var_kh` with `nemo_grid: tpoint`, or on non-T points / interfaces / with missing or negative wet values (`scheme: hastings1970`, [diffusion/varying_in_3d.md](../diffusion/varying_in_3d.md)) | `readers._kh.check_kh_source` (also in `kelp info` and `FlowSampler`) |
| `data.ncinput_scalars` with `nemo_grid: tpoint` (`"data.ncinput_scalars: the reader of mesh.type 'nemo' with nemo_grid 'tpoint' takes no separate files for scalars"`), or scalar files whose horizontal size or timestamps differ from grid_U | `readers._open_run_dataset` / `NemoReader.open_dataset` |
| `data.ncinput_w`, `mode.w_source: file` (W is computed), `mode.sigma_mean: true`, `mode.sigma_layer` other than `null` or 0 | reader, `side_checks.refuse_run` |
| velocities whose longitudes and latitudes are 1-D axes (cell-centre currents: `mesh.type: lonlat_centre`) | reader |
| a grid periodic from north to south (`Jperio = 1`) | reader |
| `buoyancy.resuspend.waves`, and `utils/seed_by_transport.py` in 3-D, with `nemo_partial_cells: porous` | module, tool |
| `mesh.moving_layers` or `mesh.nemo_side_thickness` other than their defaults with `nemo_grid: tpoint` | reader (`load_mesh`) |
| a wet cell without a thickness above 0 in `e3t`, when the layers may move (`"moving layers: <n> wet cells have no thickness above 0 in e3t of the record of ..."`) | reader, when the record is read (up to six of them before any output, also in `kelp info`) |
| the statistic `w` in `sums`, `log_properties` or `extrema` when the layers move | statistics, before any output ([statistics/limits.md](../statistics/limits.md)) |
| `data.eddy_velocity` (`"the reader of mesh.type 'nemo' adds no eddy-induced velocity"`) | `load_config` |
| cutting `mode.max_levels` in 3-D | `side_checks.refuse_run` (also in `kelp info`) |
| `mode.uv_vertical: linear` in 2-D, or together with `windage`, `stokes`, `oil`, `iceberg` or `sea_ice` with `mode: two_state` | `load_config`, `engine/registry.py`, `modules/oil.py` |
| `sea_ice` (`mode: pure` in 3-D or with diffusion), `iceberg` with diffusion or another module or `boundaries_as_coast: true` | `engine/capabilities.py`, `engine/registry.py`, `modules/iceberg.py` (`load_config`, also in `kelp info`; [iceberg.md](../iceberg.md) §12) |
| `data.aux_streams` with `reader: nemo` for non-sea-ice fields, or on `nemo_grid: tpoint` (use `cf_latlon` or `healpix` for wind, waves, or radiation; `reader: nemo` carries sea ice on the run's own C-grid only) | `load_config` / `open_stream` (also in `kelp info`) |
| `uv_interp` other than `side` with `nemo_grid: cgrid` (legacy YAML spelling `nemo_cgrid` accepted) | `load_config` |

Out-of-spec configurations are refused at startup with a clear message. A
warning is given when the run stays well-defined but is less accurate, e.g.
a side rule that does not fit the output or columns that are not stretched evenly
(all messages of moving layers: [moving_layers.md](moving_layers.md) §4a), output with
moving layers and `mesh.moving_layers: off` (the transports are off by about
eta/H), cells above about 88 N without `mesh.rotation` ([nemo.md](../nemo.md) §1),
a time step in which particles cross whole cells, `data.time_averaging: mean` (NEMO stamps its means at the centre),
and an unset `data.time_averaging` (`instant` is assumed, [running.md](../running.md)).

## 8. Known limitations and follow-ups

- Layers that do not stretch by one factor per column (z-tilde, layer
  coordinates): the mean factor of the column is used, with a warning
  ([moving_layers.md](moving_layers.md) §4a).
- Eddy-induced (bolus) velocity as an option: only the file's resolved
  velocity is advected.
- Wind, waves and light on the grid of the model: `reader: nemo` carries sea ice only. They come from
  `reader: cf_latlon` or `reader: healpix` streams ([aux_streams.md](../aux_streams.md)).
- Mirror horizontal diffusion kicks at land faces in 2-D (with `beaching`,
  `criteria: [on_failure]` and `resuspension: auto` hold particles at the shore
  in 2-D, [beaching.md](../beaching.md) §6; in 3-D, horizontal kicks into land or below the bed
  are rejected, [vertical_and_mixing.md](vertical_and_mixing.md) §4b).
- In-kernel time blend for 2-D time-aware runs (3-D steps blend only the values
  each particle reads, [performance.md](../performance.md) §1) and region crops of the rasters in the loop.
- AGRIF nests, s-coordinates, ice-shelf cavities, ORCA grids whose land
  processors were eliminated.
- A halo-free F-pivot layout has synthetic tests only.
- Cost: ORCA05 global 3-D with 8926 particles ~ 14 ms per RK4 step on 4
  threads; about 45 % of the step is containment and nearest-node searches.
