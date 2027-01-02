# ROMS and CROCO: start here

> **Covers:** what `mesh.type: roms` does, the shortest way to a run, limits in short, and the index of the pages of this guide.
> **Does not cover:** every key of the configuration ([configuration.md](configuration.md)), physics modules on such a mesh ([cgrid_modules.md](cgrid_modules.md)), the interpolation formulas ([velocity_interpolation.md](velocity_interpolation.md) §8).
> **Code:** `src/kelp/readers/roms/reader.py:RomsReader`, `src/kelp/readers/roms/_grid.py:load_grid`, `src/kelp/readers/roms/_grid.py:build_mesh`, `src/kelp/readers/roms/_declare.py`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

**To set up a run:** copy `examples/config_roms.yaml`. Set `mesh.meshpath` to one history file (CROCO: to the grid file) and `data.ncinput` to all of them. Keep
`data.time_averaging: instant`. Choose the time step by the size of the cells ([roms/time_step.md](roms/time_step.md) §5). Then read the lines
`mesh layout:`, `moving layers:` and `Seeds:` of `kelp info config.yaml`. A complete case with published files, from the download to the
result, stands in [roms/hood_canal.md](roms/hood_canal.md) §3.

| Question | Page |
|---|---|
| Can KELP read my files? Which variables, which versions of the model, dates, grid file, which keys? | [roms/files.md](roms/files.md): §2 |
| A run from published files, step by step | [roms/hood_canal.md](roms/hood_canal.md): §3 |
| What does depth mean when the layers follow the bottom and the tide? Tidal flats that fall dry? Why is `w` of the files not used? | [roms/layers.md](roms/layers.md): §4 |
| Which time step? Hourly records or daily means? What does a run cost? | [roms/time_step.md](roms/time_step.md): §5 |
| How do I switch on vertical or spatially varying horizontal mixing? | [roms/mixing.md](roms/mixing.md): §6 |
| Which physics modules run? A sinking grain | [roms/modules.md](roms/modules.md): §7 |
| What happens at open edges, rivers and coasts? What does `outside` mean? | [roms/edges.md](roms/edges.md): §8 |
| A run is refused or warns | [roms/refusals.md](roms/refusals.md): §9 |
| How much water leaves a region, how much is new? Seeds even by volume, regions from the cells of the model | [roms/exchange.md](roms/exchange.md): §11 |
| What was tested, with which result? | [roms/validation.md](roms/validation.md): §10 |

## 1. What the reader does

- **Cells.** The cells of the run are the cells of the model around the rho points. The outer rows and columns of rho points are the boundary of the
  model and give no cells. The velocities `u` and `v` stay on the sides of the cells, where the model has them (`numerics.uv_interp: side`
  is set by itself). Nothing is averaged to the cell centres and no vector has to be turned, on curvilinear grids too.
- **Layers.** All layers of the model are used. They follow the bottom, and they become thicker and thinner with the sea surface
  height `zeta`. A particle that only drifts stays in its layer.
- **Cells that fall dry** (`WET_DRY`) are read: a particle waits in them for the water ([roms/layers.md](roms/layers.md) §4).
- **Vertical velocity.** It is computed from the flow through the sides of the cells. `w` of the files is not read ([roms/layers.md](roms/layers.md) §4).
- **Runs.** 2-D with the top layer (`mode.Fdrift2D: true`), and 3-D; Euler, RK2 and RK4; forward and backward.
- **Along the tracks** any variable at the rho points can be sampled, for example `temp` and `salt`: the value of the cell the particle is in,
  in 3-D linear in depth between the centres of its layers.

### Limits in short

- Tested on real output of ROMS (Rutgers) and of CROCO: an idealised run with a flat bottom and no coast, and the Alboran Sea with a coast and a steep bottom. The UCLA version of ROMS and ROMS-AGRIF were tried on
  synthetic files alone ([roms/files.md](roms/files.md) §2).
- 3-D runs are refused for ice shelves, a bed that moves and output of the non-hydrostatic CROCO (`NBQ_MASS`) ([roms/refusals.md](roms/refusals.md) §9).
- The files must hold longitudes and latitudes. An idealised box in metres is refused.
- Sea ice is read from output with `uice`, `vice`, `aice`, `hice` (ice model of Budgell 2005; [sea_ice/more_models.md](sea_ice/more_models.md) §15); that of a coupled CICE is not.
- KELP counts 111 120 m per degree, and `pm`, `pn` must fit that: where they are 0.5 % off, the tracks are 0.9 % off. Where the grid was made for a sphere of 6371.3 km, all tracks are about 0.14 % too fast
  ([roms/validation.md](roms/validation.md) §10).
