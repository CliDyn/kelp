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
| `kh_zonal != kh_meridional` in 3-D (`"kh_zonal != kh_meridional in 3-D (...; give both the same value)"`), 3-D diffusion with `nemo_partial_cells: porous` (`"diffusion in 3-D with the depth of partial cells on the full layer (cell_metres 'porous')"`), `beaching.criteria` without `on_failure` or with `depth` (`"beaching.criteria ... (give on_failure, which strands a step that ends on land, alone or with coastal_element or stochastic; depth has no meaning on fixed levels)"`), `beaching.use_eta` / `dry_mask_var` / `zone_depth` (`"beaching.use_eta, dry_mask_var and zone_depth (nothing falls dry on fixed levels)"`) | same |
| `diffusion.var_az` with `nemo_grid: tpoint` (`"diffusion.var_az: mesh.type 'nemo' reads A_z with nemo_grid: cgrid only; use the constant az_const"`), `diffusion.az_enabled` in 2-D, `var_az` absent from dataset, `var_az` not on W points (`"diffusion.var_az='...' ...; A_z must be given at the layer interfaces (the W points: votkeavt, avt, difvho)"`), or missing values at wet interfaces above the sea floor (`"diffusion.var_az='...': <n> wet cells have no value at an interface above their sea floor in ..."`) | `readers.check_az_source` / `NemoReader.check_var_az` (also in `kelp info` and `FlowSampler`) |
| `data.ncinput_scalars` with `nemo_grid: tpoint` (`"data.ncinput_scalars: the reader of mesh.type 'nemo' with nemo_grid 'tpoint' takes no separate files for scalars"`), or scalar files whose horizontal size or timestamps differ from grid_U | `readers._open_run_dataset` / `NemoReader.open_dataset` |
| `elem_search: walk` in 3-D, `mode.uv_vertical: linear`, cutting `mode.max_levels` in 3-D | same |
| `sea_ice` (`mode: pure` in 3-D or with diffusion), `iceberg` with diffusion or another module or `boundaries_as_coast: true` | `engine/capabilities.py`, `engine/registry.py`, `modules/iceberg.py` (`load_config`, also in `kelp info`; [iceberg.md](../iceberg.md) §12) |
| `data.aux_streams` with `reader: nemo` for non-sea-ice fields, or on `nemo_grid: tpoint` (use `cf_latlon` for wind, waves, or radiation; `reader: nemo` carries sea ice on the run's own C-grid only) | `load_config` / `open_stream` (also in `kelp info`) |
| `uv_interp` other than `side` with `nemo_grid: cgrid` (legacy YAML spelling `nemo_cgrid` accepted) | `load_config` |

Out-of-spec configurations are refused at startup with a clear message. A
warning is given when the run stays well-defined but is less accurate, e.g.
z*/vvl output (the fixed reference thicknesses `e3*_0` are used, the transports
are off by about eta/H), cells above about 88 N without `mesh.rotation` ([nemo.md](../nemo.md) §1),
and an unset `data.time_averaging` (`instant` is assumed, [running.md](../running.md)).

## 8. Known limitations and follow-ups

- Real z\* (time-varying geometry, `d(e3)/dt` in the continuity, moving layer
  search); the fixed-geometry warning above is the current behaviour.
- Eddy-induced (bolus) velocity as an option: only the file's resolved
  velocity is advected.
- Auxiliary forcing streams on the C-grid mesh for non-sea-ice fields.
- Mirror horizontal diffusion kicks at land faces in 2-D (with `beaching`,
  `criteria: [on_failure]` and `resuspension: auto` hold particles at the shore
  in 2-D, [beaching.md](../beaching.md) §6; in 3-D, horizontal kicks into land or below the bed
  are rejected, [vertical_and_mixing.md](vertical_and_mixing.md) §4b).
- In-kernel time blend for time-aware runs (the blend is a whole-field blend
  per stage) and region crops of the rasters in the loop.
- AGRIF nests, s-coordinates, ice-shelf cavities, ORCA grids whose land
  processors were eliminated.
- A halo-free F-pivot layout has synthetic tests only.
- Cost: ORCA05 global 3-D with 8926 particles ~ 14 ms per RK4 step on 4
  threads; about 45 % of the step is containment and nearest-node searches.
