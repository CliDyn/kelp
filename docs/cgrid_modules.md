# Physics modules on meshes with velocities on the cell sides (NEMO, MITgcm, Oceananigans, MOM6, ICON-O, ROMS, `lonlat_centre`)

> **Covers:** what is common to every C-grid (side-velocity) mesh (`mesh.nemo_grid: cgrid`, `mesh.type: mitgcm`, `oceananigans`, `mom6`, `icon`, `roms` or `lonlat_centre`, or any reader declaring `velocity_layout == "side"`): which physics modules run in 2-D and 3-D, what a module reads from the cell and column, what happens at coasts and open edges, beaching, auxiliary streams, sea ice / oil / icebergs, and worked YAML examples.
> **Does not cover:** model-specific setup and refusals ([nemo.md](nemo.md), [mitgcm.md](mitgcm.md), [oceananigans.md](oceananigans.md), [mom6.md](mom6.md), [icon.md](icon.md), [roms.md](roms.md), [lonlat_centre.md](lonlat_centre.md)), 3-D horizontal and vertical mixing rules ([nemo/vertical_and_mixing.md](nemo/vertical_and_mixing.md) §4b), the full capability table ([capabilities.md](capabilities.md)), or the configuration keys of individual modules ([configuration/modules.md](configuration/modules.md)).
> **Code:** `src/kelp/engine/capabilities.py:ROWS`, `src/kelp/numerics/side_velocity.py:module_bed`, `src/kelp/numerics/side_velocity.py:module_bed_layer`, `src/kelp/numerics/side_velocity.py:module_layer`, `src/kelp/numerics/side_velocity.py:sample_side_cells`, `src/kelp/tracking.py:_end_on_land`, `src/kelp/side_checks.py:refuse_run`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

**What "C-grid" means here.** A C-grid says where a model keeps its velocity: the normal component on each side of a cell. The cells can be structured, as in NEMO and MITgcm, or unstructured, as the triangles of ICON-O and the polygons of MPAS-Ocean. In these pages a C-grid mesh is always one of quadrilateral cells: the reader for ICON-O cuts every triangle into three of them ([icon.md](icon.md) §4), and polygons are not supported. The reader `lonlat_centre` is no C-grid of a model: it builds the velocities on the sides from values at the cell centres. Everything on this page holds for it too.

## 1. Which physics modules run on a C-grid

Every reader that builds a `SideGrid` (`numerics.uv_interp: side`, set automatically for `mesh.nemo_grid: cgrid` and `mesh.type: mitgcm`, `oceananigans`, `mom6`, `icon`, `roms` and `lonlat_centre`) inherits the same physics-module support through the capability table ([capabilities.md](capabilities.md)).

| Module | 2-D (`mode.Fdrift2D: true`) | 3-D z-levels (`mode.Fdrift3D: true`) | Capability rows and notes | Guide |
|---|---|---|---|---|
| `buoyancy` | no | yes (prescribed `w_sink`, settling `law`, lift off the bed `resuspend`) | `side_3d_buoyancy`, `side_3d_buoyancy_v3`, `side_3d_buoyancy_resuspend` | [buoyancy.md](buoyancy.md), [sediment.md](sediment.md) |
| `dvm` | no | yes | `side_3d_dvm` | [configuration/module_dvm.md](configuration/module_dvm.md) |
| `biofouling` | no | yes | `side_3d_biofouling` | [biofouling.md](biofouling.md) |
| `regulated_sinking` | no | yes | `side_3d_regulated_sinking` | [regulated_sinking.md](regulated_sinking.md) |
| `bgc_traits` | yes | yes | `default` (2-D), `side_3d_bgc_traits` (3-D) | [bgc_traits.md](bgc_traits.md) |
| `windage` | yes (alone, with `stokes`, or with `uniform` diffusion) | yes | `default` (2-D), `side_3d_windage` (3-D) | [surface_drift.md](surface_drift.md) |
| `stokes` | yes (`source: waves` or `wind_fraction`) | yes (`source: waves` only) | `default` (2-D), `side_3d_stokes` (3-D) | [surface_drift.md](surface_drift.md) |
| `oil` | yes | yes | `oil_side_2d`, `side_3d_oil` | [oil/setup.md](oil/setup.md) §6.5 |
| `sea_ice` (`mode: pure`) | yes (horizontal diffusion off) | no (refused by `side_3d`) | `sea_ice_side`; ice speeds as primary velocity | [sea_ice/cgrid.md](sea_ice/cgrid.md) §14 |
| `sea_ice` (`mode: two_state`) | yes | yes | `sea_ice_two_state_side`, `side_3d_sea_ice` | [sea_ice/cgrid.md](sea_ice/cgrid.md) §14 |
| `iceberg` | yes (surface settings) | yes | `iceberg_side`; alone, forward, diffusion off | [iceberg/inputs.md](iceberg/inputs.md) §7 |
| `tides` | yes | yes | `tides_side_2d`, `tides_side_z`; not on layers that follow the bottom in 3-D | [tides.md](tides.md) |

Every other module is refused in 3-D (capability row `side_3d`).

**Auxiliary forcing streams (`data.aux_streams`).** A C-grid run accepts `reader: cf_latlon` (for example 10-m wind, wave fields, or shortwave radiation), `reader: healpix` for the same fields on HEALPix pixels ([aux_streams/healpix.md](aux_streams/healpix.md)), and the run's own reader (`nemo` on NEMO `cgrid`, `mitgcm`, `mom6`, `icon`, `roms` or `lonlat_centre`) for sea ice on the run's own C-grid ([aux_streams.md](aux_streams.md) §3, [sea_ice/cgrid.md](sea_ice/cgrid.md) §14, [sea_ice/more_models.md](sea_ice/more_models.md) §15). Other (non-sea-ice) fields on a C-grid auxiliary stream are refused. The reader `oceananigans` gives no stream of sea ice: on its mesh `sea_ice`, the ice options of `oil` and `iceberg` with an `ice_stream` cannot run.

**Layers that follow the bottom** (`mesh.type: roms` in 3-D). One row, `side_terrain`, stands there in place of the rows `side_3d_*`. The same modules run ([roms/modules.md](roms/modules.md) §7).

**MITgcm grids of several tiles.** The table holds for them too. Which modules were run there, on synthetic and on real files, stands in [capabilities.md](capabilities.md).

**No vertical motion of the water.** With `mode.w_source: zero` a particle changes depth only by the speed of its module and by vertical mixing ([vertical/w.md](vertical/w.md) §3.1).

**Refused options on C-grid runs.** `sea_ice` with `mode: pure` in 3-D or with diffusion, `iceberg` with diffusion or another module or `boundaries_as_coast: true`, beaching criteria without `on_failure` or with `use_eta`/`zone_depth` or `depth` without `dry_mask_var`, unequal `kh_zonal` and `kh_meridional` in 3-D, 3-D diffusion and `buoyancy.resuspend.waves` with `nemo_partial_cells: porous`, `em`/`m1` diffusion, `rk45`, `pchip` temporal reconstruction, cutting `mode.max_levels` in 3-D, and `mode.w_source: file` where the reader computes w are refused ([nemo/refusals.md](nemo/refusals.md) §6, [mitgcm/refusals.md](mitgcm/refusals.md) §7, [writing_a_cgrid_reader/checks_and_tests.md](writing_a_cgrid_reader/checks_and_tests.md) §13). When `numerics.elem_search` is unset or `null`, C-grid runs automatically select `walk` in both 2-D and 3-D (bit-identical to `local`, writing `elem_search = "walk"` and `restart_elem`; [localization.md](localization.md) section 7).

**u and v linear in depth.** `mode.uv_vertical: linear` runs in 3-D ([vertical/uv_in_depth.md](vertical/uv_in_depth.md) §2.1), alone and with every module that runs on C-grids in 3-D.

## 2. What a module reads: cell scalars, bed, and layer thickness

**Fields of the run's own output.** When a module reads a scalar of the run's own output once per step (temperature, salinity, nitrate, or plankton), the sample is the value of the containing T-cell at the depth of the particle, linear between the centres of its layers (`numerics.sample_interp: nearest`: the value of the layer), blended linearly in time between the two bracketing records (single record in discrete mode), with no interpolation between cells. Components of vectors at the cell centres are not turned to east and north ([mitgcm/inputs.md](mitgcm/inputs.md) §2). At and below the floor of a wet cell, the value of its lowest wet layer holds so a sinking particle keeps a valid sample down to the bed; a dry cell never yields a valid value. Averages over a depth (the draft of an iceberg, the mean current of a column) add up whole layers and depend neither on `numerics.sample_interp` nor on `mode.uv_vertical`. Sea ice, other files (`data.aux_streams`) and the vertical mixing coefficient are not read by this rule.

**The bed and layer thickness.** Each particle's bed is the floor of its containing T-cell (with its own partial bottom-cell thickness) minus a 1 mm gap (`BED_GAP`, clamped not above the sea surface). Holding a particle 1 mm above the floor keeps a `bed_outcome: clamp_alive` particle inside the lowest wet layer, where it moves with the bottom current; at the floor itself (`s >= cell_levels`) the side-velocity kernel returns zero. On layers that follow the bottom the lowest layer goes on from cell to cell, and a particle at the bed follows it up and down a slope. On z-levels the floor is a staircase: a side where the neighbouring cell lacks the particle's layer is a wall ([vertical/bounds.md](vertical/bounds.md) §4), also under wind, waves, or a physics module — the particle keeps its layer and goes along the closed side (or back to the start in a corner), rather than being lifted over a step of the bed. Between two cells with the same number of layers (partial bottom cells) there is no wall; below a step down, a particle starts in the slow water beside the closed side and its way depends on `numerics.dt`. The path along the bed is good on a flat floor; the run gives no transport of bed particles up a slope, or across a shelf break (the log says so). A particle that starts a step in water and sinks below the floor of its own cell is placed on the bed (`floor - 1 mm`, `into_column`), also without a physics module. Bed contact, `to_settled`, and `to_retired` use this same depth.

**Jumps of the depth near the bed.** A particle that passes the side of a cell keeps its place within the layer, so its depth in metres jumps where the lowest layers of the two cells differ in thickness: 90 m in one record at a step of the sea floor of 72 m, for a grain that sinks 25 m in that time ([nemo/vertical_and_mixing.md](nemo/vertical_and_mixing.md) §4).

**Layers that move with the sea surface** (NEMO output with a changing `e3t`, [nemo/moving_layers.md](nemo/moving_layers.md); Oceananigans output with moving axes and `eta`, [oceananigans.md](oceananigans.md) §4; MOM6 output with `ssh`, [mom6.md](mom6.md) §4; MITgcm output with `mesh.moving_layers: rstar`, [mitgcm/moving_layers.md](mitgcm/moving_layers.md) §11; ROMS always, [roms/layers.md](roms/layers.md) §4). All depths count from the moving surface, so the depth of the floor changes with the tide:

- The bed is the floor of the moment minus 1 mm. Contact with the bed is judged at the end of the step.
- A settled grain (`SETTLED`) stays on the bed: its `z` is set to the depth of the bed in every step. A grounded iceberg stays at the surface.
- Lift off the bed (`modules.buoyancy.resuspend`): the current is that of the lowest layer at the start of the step; the depth in the stress of the waves and the place a grain is lifted from are those of the bed at the end of the step. With `nemo_partial_cells: porous` the lift runs without `waves` only, because the depth there is not that of the water. On the layers of ROMS `resuspend.roughness` or `resuspend.drag_coefficient` must be given. With `roughness` the drag follows from half the thickness of the lowest layer of the cell at the end of the step ([sediment.md](sediment.md) §3).
- A stranded particle (`BEACHED`) keeps its share of the column: its `z` rises and falls with the tide, so it returns to the water at the layer it left.
- `layer_dz`, the layer number and the scalars that a module reads belong to the layers at the start of the step.
- A seed below the floor (or a particle already below the floor at a low surface) stays at rest unless a module that adds a velocity, the vertical step of a module, or a diffusion kick puts it onto the bed. A particle that starts a step in water and sinks below the floor is placed on the bed (`floor - 1 mm`), also without a module ([vertical/bounds.md](vertical/bounds.md) §4).

The layer thickness (`layer_dz`) passed to modules is the containing cell's own thickness in that layer, including partial bottom cells. Preflight `dz_min` (which sets `dvm` sub-steps and layer-crossing guard bounds) is the smallest layer thickness over all wet cells (with moving layers, times the smallest stretch in the records looked at before the run; a run that meets thinner layers later warns once), so a single thin partial bottom cell sets `dz_min` for the whole run, and the layer-crossing warning is then stricter than most particles need ([running.md](running.md), "Time step").

## 3. Coast, open edges, and beaching

**Coast and particles on land.** No ocean current crosses a closed cell side, but a long step can cut a corner of the coast, and wind, waves, and the horizontal diffusion kick know of no side. In every run with beaching off, with or without a physics module (except `iceberg`, section 4), a particle whose step ends in a dry cell, or crosses land where the line of the step is checked ("Coast along the whole step" below), is marked `OUTSIDE` with reason `OUT_OF_BOUNDS` at the position where that step began, as on a FESOM2 mesh; a particle released on land ends before the modules act on it, so it keeps its release weight and never counts as settled. At the end of the run, the log prints how many particles left the water at the coast (`pushed onto or across land`, when beaching is off; with beaching on they are counted under `beached`) and how many started in a land cell. Seeds further inland than the ring of dry cells lie outside the mesh: the `Seeds:` line at the start counts them, and they are `OUTSIDE` too.

**Open edges.** `SideGrid.closed_sides` separates coasts at the raster border from open edges of a regional crop or open-boundary domain. A particle crossing an open edge leaves the mesh and ends `OUTSIDE` (`OUT_OF_BOUNDS`, or `INTERPOLATION_FAILED` when an RK stage crossed first).

**Beaching.** With `numerics.beaching` enabled (`criteria: [on_failure]`, optionally with `coastal_element` or `stochastic`; `depth` needs `dry_mask_var`, a variable of the cells; `use_eta` and `zone_depth` are refused), steps ending on or crossing land (entering a dry cell, leaving over a closed raster border, or jumping across land) strand as `BEACHED` (reason `NONE`) at the step-start position in both 2-D and 3-D, with or without physics modules, while steps whose straight line leaves over an open edge first (also from a cell beside a coast) and seeds placed on land stay `OUTSIDE` ([beaching.md](beaching.md) section 6).

**Coast along the whole step.** In runs with wind, waves, sea ice, oil, icebergs or a horizontal diffusion kick, KELP checks the straight line from the step start to the step end against the coast on every mesh, stopping steps across land unless the water leads to the end of the step close by (inside an ellipse 1.5 times as long as the step: past an island narrower than about 0.9 of the step, for example). A run with ocean currents only looks at the end of the step alone, so a step longer than a cell can pass over a dry cell. Keep `numerics.dt` short against the scales of the flow and the coast because a stopped step ends at its start position ([beaching.md](beaching.md) section 7).

**Diffusion in 3-D and the sea floor.** In 3-D, horizontal mixing (`uniform` isotropic or `hastings1970` with cell-centre `var_kh`) and vertical mixing (`az_const` or a model diffusivity field `var_az` at cell centres on layer interfaces, from `data.ncinput` or `data.ncinput_scalars`) run on every C-grid reader ([diffusion.md](diffusion.md) §7, [nemo/vertical_and_mixing.md](nemo/vertical_and_mixing.md) section 4b). A horizontal kick onto or across land or below the end cell's bed is rejected. Closed sides at a step of the sea floor act as walls, and a particle that starts in water and sinks below its own cell's floor is placed on the bed (`floor - 1 mm`), also without a physics module or diffusion ([vertical/bounds.md](vertical/bounds.md) §4); only seeds placed below the floor stay there (`ALIVE`, zero velocity), counted at the end of the run.

## 4. Sea ice, oil, and icebergs

- **Sea ice (`modules.sea_ice`).** Runs in `mode: pure` (2-D, horizontal diffusion off) and `mode: two_state` (2-D and 3-D, on z-levels and on ROMS layers, with sea ice from a stream using the run's own reader: `nemo`, `mitgcm`, `icon`, `mom6`, `roms` or `lonlat_centre`; not `oceananigans`). On `nemo`, `mitgcm` and `roms` ice speeds must be the normal speeds at the U and V points; on `icon`, `mom6` and `lonlat_centre` speeds at the cell centres are taken to the sides from the cells that hold ice. Variable names, cell rules, and YAML examples stand in [sea_ice/cgrid.md](sea_ice/cgrid.md) §14 and [sea_ice/more_models.md](sea_ice/more_models.md) §15.
- **Oil spills (`modules.oil`).** Runs in 2-D and 3-D, on z-levels and on ROMS layers, with wind and waves from `cf_latlon` or `healpix` streams, optional C-grid sea-ice stream, cell-centre T/S sampling, and optional beaching (`criteria: [on_failure]`, `resuspension: never`). Rules and YAML examples stand in [oil/setup.md](oil/setup.md) §6.5.
- **Icebergs (`modules.iceberg`).** Runs in 2-D and 3-D, on z-levels and on ROMS layers (alone, forward, diffusion off), with draft-mean currents from the cell's side fluxes, grounding on the floor of the cell or on a map of the bed (`bed_map`; the depth of the floor at rest plus the surface elevation, which is 0 m unless the layers move with the surface), wind from a `cf_latlon` or `healpix` stream, and an optional C-grid sea-ice stream (the run's own reader: `nemo`, `mitgcm`, `icon`, `mom6`, `roms` or `lonlat_centre`; not `oceananigans`). Instead of ending on land, drifting icebergs slide along closed sides and leave through open edges as `OUTSIDE` (`boundaries_as_coast: true` is refused, and `numerics.beaching` has no effect on them). See [iceberg.md](iceberg.md), [iceberg/inputs.md](iceberg/inputs.md) §7 for complete NEMO and MITgcm YAML configurations, and [iceberg/physics.md](iceberg/physics.md) §2.1 and §2.7 for draft-mean currents and grounding details.

## 5. Example configurations

### Sinking grain in 3-D (settling law reading cell T and S)

```yaml
mode:
  Fdrift2D: false
  Fdrift3D: true
  time_dir: 1.0
numerics:
  dt: 1800.0
  integrator: rk2
  temporal_interp: true
mesh:
  type: nemo
  nemo_grid: cgrid
  meshpath: path/to/mesh_mask.nc
data:
  ncinput: path/to/ORCA05_5d_grid_T.nc
  inicloud: path/to/grains_3d.dat
  output_path: grains_3d.zarr
  time_stamp: centre
  time_window: 5 d
  ts_convention: teos10
time:
  start_time_idx: 0
  n_steps: 480
modules:
  buoyancy:
    law: cheng1997
    temp_var: thetao
    salt_var: so
    particle:
      a: {source: constant, value: 2.0e-4}
      b: {source: constant, value: 2.0e-4}
      c: {source: constant, value: 2.0e-4}
      rho_p: {source: constant, value: 2650.0}
    surface_outcome: clamp_alive
    bed_outcome: to_settled
```

### 2-D surface windage (`cf_latlon` 10-m wind stream)

```yaml
mode:
  Fdrift2D: true
  Fdrift3D: false
  time_dir: 1.0
numerics:
  dt: 1800.0
  integrator: rk2
  temporal_interp: true
mesh:
  type: nemo
  nemo_grid: cgrid
  meshpath: path/to/mesh_mask.nc
data:
  ncinput: path/to/ORCA05_5d_grid_T.nc
  inicloud: path/to/drifters_2d.dat
  output_path: windage_2d.zarr
  time_stamp: centre
  time_window: 5 d
  aux_streams:
    atmos:
      reader: cf_latlon
      path: path/to/wind_10m_*.nc
      variables:
        u10: u10
        v10: v10
      time_averaging: instant
time:
  start_time_idx: 0
  n_steps: 480
modules:
  windage:
    stream: atmos
    wind_factor: 0.03
```

### 3-D wind, waves, buoyancy, and beaching

```yaml
mode:
  Fdrift2D: false
  Fdrift3D: true
  time_dir: 1.0
numerics:
  dt: 1800.0
  integrator: rk4
  temporal_interp: true
  beaching:
    enabled: true
    criteria: [on_failure]
    resuspension: never
mesh:
  type: nemo
  nemo_grid: cgrid
  meshpath: path/to/mesh_mask.nc
data:
  ncinput: path/to/ORCA05_5d_grid_T.nc
  inicloud: path/to/drifters_3d.dat
  output_path: surface_drift_3d.zarr
  time_stamp: centre
  time_window: 5 d
  aux_streams:
    atmos:
      reader: cf_latlon
      path: path/to/wind_10m_*.nc
      variables:
        u10: u10
        v10: v10
      time_averaging: instant
    waves:
      reader: cf_latlon
      path: path/to/waves_*.nc
      variables:
        ust0: ust
        vst0: vst
        hs: swh
        tm01: mp1
      time_averaging: instant
time:
  start_time_idx: 0
  n_steps: 480
modules:
  buoyancy:
    w_sink: {source: constant, value: -0.004}
    surface_outcome: to_surfaced
    bed_outcome: clamp_alive
  windage:
    stream: atmos
    wind_factor: 0.03
    stokes_attribution: fitted_without_stokes
  stokes:
    stream: waves
    profile: phillips
```
