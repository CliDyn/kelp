# KELP manual: chapters and the pages they follow

Each chapter describes the code; the page of `docs/` beside it describes the same feature for users. When the code of a
feature changes, both change. The last column names the pages to compare a chapter with.

| Chapter | Subject | Pages of `docs/` |
|---|---|---|
| 1, 2 | Introduction; architecture and the order of a step | `architecture.md`, `capabilities.md` |
| 3 | Meshes, C-grids, cells of other models | `architecture.md`, `healpix.md`, `nemo.md`, `mitgcm.md`, `roms.md`, `oceananigans.md`, `lonlat_centre.md` |
| 4 | Finding the node and the cell | `localization.md` |
| 5 | Interpolation of u and v, eddy-induced velocity | `interpolation.md`, `velocity_interpolation.md`, `eddy_velocity.md` |
| 6 | Vertical structure, w, moving layers, ice shelves | `vertical.md`, `w_reconstruction.md` |
| 7 | Scalars along the tracks | `field_sampling.md` |
| 8 | Rotated frame | `coordinate_frame.md` |
| 9, 10, 11 | Integrators, reconstruction in time, fused kernels | `time_integration.md` |
| 12 | Diffusion | `diffusion.md` |
| 13 | Release, statuses, beaching, maximum age | `beaching.md`, `running.md` |
| 14, 15 | Input and time; output and restart | `io_and_time.md`, `running.md` |
| 16, 17 | Validation; speed and memory | `validation_and_performance.md`, `performance.md` |
| 18 | In-run statistics | `statistics.md`, `configuration.md` §7 |
| 19 | Agent skills | `.claude/skills/` |
| 20 | Module layer, `buoyancy`, `dvm` | `buoyancy.md`, `sediment.md`, `cgrid_modules.md`, `configuration/module_dvm.md` |
| 21 | `sea_ice` | `sea_ice.md` |
| 22 | Streams, `windage`, `stokes` | `aux_streams.md`, `surface_drift.md` |
| 23 | Seawater, settling laws, `bgc_traits`, `biofouling`, `regulated_sinking` | `buoyancy.md`, `bgc_traits.md`, `biofouling.md`, `regulated_sinking.md` |
| 24 | `oil` | `oil.md` |
| 25 | `iceberg` | `iceberg.md` |
| A | Configuration keys | `configuration.md` |
| B, C, D | Notation; source map; glossary | `dev/README.md` |

A build is finished with 0 errors, 0 overfull boxes and every reference and citation resolved.

`figs/` holds the one reused picture, `revtest_roundtrip.png` (chapter 16, measured in June 2026 and labelled so); every
other figure is drawn in TikZ or pgfplots.
