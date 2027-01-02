# Developer notes — index

Read on demand, one page at a time:

- **before changing code or tests of a module**: find it in the tables below, read its entry (the page named above the
  table), then the notes named in its row, then search for every other mention:
  `grep -rn '<module or function>' docs/dev`. A module's contract is sometimes written down under another module's
  heading;
- **during a run**, when a fine detail of a module matters (a default, a refusal before the run, a metadata attribute, a
  known trap).

The documentation for users is one level up, in `docs/` (entry point [../architecture.md](../architecture.md)).

## Notes files

| file | modules |
|---|---|
| [config.md](config.md) | `core/config.py`; also the grid-hash cell rule and the exact nearest-node guard (internals of `core/mesh.py` and the fused kernels) and `core/shared_fields.py` |
| [mesh.md](mesh.md) | `core/geometry.py`, `core/mesh.py` |
| [core.md](core.md) | `core/particles.py`, `core/properties.py`, `core/release.py`, `core/particles_gen.py`, `core/io.py`, `core/rotation.py`, `core/side_grid.py` |
| [engine.md](engine.md) | `engine/status.py`, `engine/coast.py`, `engine/bed.py`, `engine/ceiling.py`, `engine/registry.py`, `engine/resources.py`, `engine/capabilities.py`, `engine/solar_time.py`, `engine/preflight.py`, `engine/column.py`, `engine/maps.py`, `engine/streams.py`, `engine/units.py`, `engine/velocity_terms.py`, `engine/primary_cadence.py`, `engine/primary_ice.py`, `api/` (`__init__.py`, `ids.py`, `specs.py`, `preflight.py`, `module.py`, `seawater.py`), `modules/buoyancy.py`, `modules/dvm.py`, `modules/sea_ice.py`, `modules/windage.py`, `modules/stokes.py`, `modules/oil.py`, `modules/oil_record.py`, `modules/bgc_traits.py`, `modules/biofouling.py`, `modules/regulated_sinking.py`, `modules/iceberg.py` |
| [backends.md](backends.md) | `api/ops.py`, `backends/numba/ops_numba.py`, `backends/numba/fingerprint.py`, `backends/numba/driver_gen.py`, `backends/numba/hook_drivers.py`, `backends/numba/rk_driver.py` |
| [writers.md](writers.md) | `writers.py` |
| [numerics.md](numerics.md) | `numerics/interpolate.py`, `numerics/column_mean.py`, `numerics/vertical_uv.py`, `numerics/vertical.py`, `numerics/bed.py`, `numerics/ceiling.py`, `numerics/vertical_sigma.py`, `numerics/sigma_nodes.py`, `numerics/rng.py`, `numerics/diffusion.py`, `numerics/varying_kh.py`, `numerics/az_substeps.py`, `numerics/beaching.py`, `numerics/sampling.py`, `numerics/bilinear.py`, `numerics/map_sampling.py`, `numerics/stream_sampling.py`, `numerics/healpix_sampling.py`, `numerics/side_velocity.py`, `numerics/ice_drift.py` (masked interpolation, end-of-step evaluation), `w_reconstruct.py`, `w_reconstruct_healpix.py` |
| [integrators.md](integrators.md) | `numerics/integrators.py`, `numerics/read_columns.py`, `numerics/temporal_reconstruct.py`, `backends/numba/rk_driver.py`; the 3-D step of `numerics/side_velocity.py`; the ice step of `numerics/ice_drift.py` |
| [tracking.md](tracking.md) | `tracking.py`, `side_checks.py`, `resume.py`, `cli/main.py` |
| [readers.md](readers.md) | `readers/` |
| [visualization.md](visualization.md) | `visualization/` |
| [statistics.md](statistics.md) | `statistics/` (in-run statistics) |

## Modules

Paths are below `src/kelp/`. Which module imports which: [modules/imports.md](modules/imports.md).

### The module interface and its compiled side (`api/`, `backends/`)

Entries: [modules/api_backends.md](modules/api_backends.md).

| Module | What it holds | Notes |
|---|---|---|
| `api/__init__.py` | the names a physics module is written against | [engine](engine.md) |
| `api/ids.py` | permanent number of each built-in module | [engine](engine.md) |
| `api/specs.py` | what a module declares: fields it reads, kernels, resources, backward policy, the shape of the run | [engine](engine.md) |
| `api/preflight.py` | what a module decides before the run: boundary outcomes, sub-steps, guards; the context it is given | [engine](engine.md) |
| `api/module.py` | the protocols `Module` and `Observer` with their required and optional methods | [engine](engine.md) |
| `api/ops.py` | the scalar operations and random draws a kernel may use | [backends](backends.md) |
| `api/seawater.py` | density, viscosity and settling laws for kernels | [engine](engine.md) |
| `backends/numba/ops_numba.py` | compiled versions of `api/ops.py`; what must be registered before compiling | [backends](backends.md) |
| `backends/numba/fingerprint.py` | fingerprint of a generated driver from the code that Numba compiles | [backends](backends.md) |
| `backends/numba/driver_gen.py` | writes, builds and cleans the generated drivers beside the run | [backends](backends.md) |
| `backends/numba/hook_drivers.py` | the generated driver of each hook | [backends](backends.md) |
| `backends/numba/rk_driver.py` | Euler and Runge-Kutta steps with velocities added or locked by modules | [integrators](integrators.md), [backends](backends.md) |

### Primitives (`core/`)

Entries: [modules/core.md](modules/core.md).

| Module | What it holds | Notes |
|---|---|---|
| `core/config.py` | YAML to `AppConfig`: defaults, strict checks, refusals | [config](config.md) |
| `core/geometry.py` | metres per degree and other constants, spherical helpers | [mesh](mesh.md) |
| `core/mesh.py` | the `Mesh`, nearest node, containing element, edge walk | [mesh](mesh.md), [config](config.md) |
| `core/particles.py` | particle state, status and reason codes | [core](core.md), [engine](engine.md) |
| `core/properties.py` | per-particle properties of modules, which of them are written or restarted | [core](core.md), [writers](writers.md) |
| `core/particles_gen.py` | seeds on a grid or around a point | [core](core.md), [mesh](mesh.md) |
| `core/release.py` | release times, pulses, release dates, maximum age, seed files, shard offset | [core](core.md), [config](config.md) |
| `core/io.py` | the velocity field of one record and its blend in time | [core](core.md), [tracking](tracking.md) |
| `core/rotation.py` | rotated frame for runs near the poles | [core](core.md), [tracking](tracking.md) |
| `core/shared_fields.py` | one copy of the forcing for all processes of a node | [config](config.md) |
| `core/side_grid.py` | cells with normal velocities on their sides (C-grids) | [core](core.md) |

### The engine of physics modules (`engine/`)

Entries: [modules/engine.md](modules/engine.md).

| Module | What it holds | Notes |
|---|---|---|
| `engine/status.py` | which status a particle has after a step, codes a run declares | [engine](engine.md), [tracking](tracking.md) |
| `engine/coast.py` | icebergs slide along or stop at a coast or an ice shelf; ways along walls | [engine](engine.md), [tracking](tracking.md) |
| `engine/bed.py` | steps of the bed act as walls; particles stay above the bed of their cell | [engine/bed](engine/bed.md) |
| `engine/ceiling.py` | particles stay below an ice shelf | [engine/ice_shelves](engine/ice_shelves.md) |
| `engine/resources.py` | which module writes what, order of the modules, pairs that are refused | [engine](engine.md) |
| `engine/capabilities.py` | the table of supported combinations and its check | [engine](engine.md) |
| `engine/registry.py` | table of the built-in modules, resolving `modules:` of a configuration | [engine](engine.md), [tracking](tracking.md) |
| `engine/solar_time.py` | time argument of the sun's height for a run's calendar | [engine](engine.md) |
| `engine/preflight.py` | checks of the modules against data and mesh before any output | [engine](engine.md), [tracking](tracking.md) |
| `engine/column.py` | runs the hooks of the modules, and the vertical column step with its sub-steps | [engine](engine.md), [integrators](integrators.md) |
| `engine/maps.py` | static sea-bed maps of a run (`data.maps`), clamping, `kelp info` lines | [engine](engine.md) |
| `engine/harmonics.py` | the atlas of tidal currents as a source of velocity, `kelp info` lines | [engine/module_tides](engine/module_tides.md) |
| `engine/streams.py` | auxiliary streams on the clock of the run, coverage and record interval | [engine](engine.md) |
| `engine/units.py` | accepted units of auxiliary streams | [engine](engine.md) |
| `engine/velocity_terms.py` | sampling of module fields at the step start and in the stages of an integrator | [engine](engine.md) |
| `engine/primary_cadence.py` | warning on record intervals of the model output longer than a module sets | [engine](engine.md) |
| `engine/primary_ice.py` | clock and units of sea-ice runs | [engine](engine.md) |

### Built-in physics modules (`modules/`)

Entries: [modules/physics.md](modules/physics.md).

| Module | What it holds | Notes |
|---|---|---|
| `modules/__init__.py` | empty package | [engine](engine.md) |
| `modules/_settings.py` | checks of configuration values shared by the modules | [modules/physics.md](modules/physics.md) |
| `modules/buoyancy.py` | settling and rising particles | [engine](engine.md) |
| `modules/dvm.py` | diel vertical migration | [engine](engine.md) |
| `modules/sea_ice.py` | drift with the sea ice, alone or in turn with the ocean | [engine](engine.md) |
| `modules/windage.py` | wind drag | [engine](engine.md) |
| `modules/stokes.py` | Stokes drift | [engine](engine.md) |
| `modules/oil.py` | oil slicks and droplets | [engine](engine.md) |
| `modules/oil_record.py` | reads an oil record (JSON) and its boiling fractions | [engine](engine.md) |
| `modules/bgc_traits.py` | weight of a super-individual with mortality | [engine](engine.md) |
| `modules/biofouling.py` | microplastic spheres with a growing algal film | [engine](engine.md) |
| `modules/regulated_sinking.py` | phytoplankton that sinks by its nutrient state | [engine](engine.md) |
| `modules/iceberg.py` | icebergs with melt, capsize, grounding and breakup | [engine](engine.md) |
| `modules/tides.py` | tidal current of an atlas, share of the depth kept in 3-D | [engine/module_tides](engine/module_tides.md) |

### Math kernels (`numerics/`)

Entries: [modules/numerics.md](modules/numerics.md).

| Module | What it holds | Notes |
|---|---|---|
| `numerics/column_mean.py` | velocity and scalars averaged over a draft | [numerics](numerics.md) |
| `numerics/interpolate.py` | horizontal interpolation of u and v | [numerics](numerics.md), [integrators](integrators.md) |
| `numerics/vertical_uv.py` | u and v linear in depth | [numerics](numerics.md), [integrators](integrators.md) |
| `numerics/vertical.py` | layers and w on z-levels | [numerics](numerics.md), [config](config.md) |
| `numerics/bed.py` | bed of every cell on z-levels (`CellBed`, `bed_of`, `beds_at`, `shallowest_around`) | [engine/bed](engine/bed.md) |
| `numerics/ceiling.py` | base of the ice per element, water values in the ice above a node | [engine/ice_shelves](engine/ice_shelves.md) |
| `numerics/vertical_sigma.py` | layers and w on sigma coordinates | [numerics](numerics.md), [readers](readers.md) |
| `numerics/sigma_nodes.py` | sigma levels that differ from node to node (`Columns`, `nominal`, `carry`, `layer`) | [numerics](numerics.md), [readers/fvcom](readers/fvcom.md) |
| `numerics/temporal_reconstruct.py` | blend of four records in time | [integrators](integrators.md) |
| `numerics/rng.py` | component codes of the random draws | [numerics](numerics.md) |
| `numerics/diffusion.py` | horizontal and vertical random walk | [numerics](numerics.md), [config](config.md) |
| `numerics/varying_kh.py` | 3-D spatially varying horizontal random walk (`hastings1970`) | [numerics](numerics.md), [config](config.md) |
| `numerics/az_substeps.py` | sub-steps of the vertical random walk | [numerics](numerics.md) |
| `numerics/beaching.py` | when a particle strands and when it returns | [numerics](numerics.md), [tracking](tracking.md) |
| `numerics/sampling.py` | scalars at the particles | [numerics](numerics.md), [tracking](tracking.md) |
| `numerics/stream_sampling.py` | values of a lon-lat stream at the particles, rotation of vectors | [numerics](numerics.md), [engine](engine.md) |
| `numerics/healpix_sampling.py` | values of a HEALPix stream at the particles, rotation of vectors | [numerics](numerics.md), [engine](engine.md) |
| `numerics/bilinear.py` | bilinear value of a lon-lat field between cell centres (statistics fields, maps) | [numerics](numerics.md), [statistics](statistics.md) |
| `numerics/map_sampling.py` | value of a map of `data.maps` at a point, least value under a disc | [numerics](numerics.md) |
| `numerics/tides.py` | tidal arguments and nodal corrections, sum of the constituents at the particles | [engine/module_tides](engine/module_tides.md) |
| `numerics/read_columns.py` | lazy per-particle temporal blending of 3-D fields at each stage | [integrators](integrators.md) |
| `numerics/integrators.py` | Euler, RK2, RK4, RK45; which compiled path a run takes | [integrators](integrators.md), [readers](readers.md) |
| `numerics/ice_drift.py` | interpolation of the ice velocity with a mask, the ice step | [numerics](numerics.md), [integrators](integrators.md) |
| `numerics/side_velocity.py` | velocity, w and scalars on C-grid cells | [numerics](numerics.md), [integrators](integrators.md) |
| `numerics/side_ice.py` | ice velocity, concentration and thickness on C-grid cells | [integrators](integrators.md) |

### Readers and in-run statistics (`readers/`, `statistics/`)

Entries: [modules/readers_statistics.md](modules/readers_statistics.md).

| Module | What it holds | Notes |
|---|---|---|
| `readers/__init__.py` | registry, interface, record times | [readers/interface](readers/interface.md), [tracking](tracking.md) |
| `readers/fesom2.py` | FESOM2 | [readers/fesom](readers/fesom.md), [config](config.md) |
| `readers/fesom14/` | FESOM 1.4 | [readers/fesom14](readers/fesom14.md), [config](config.md) |
| `readers/fesomc.py` | FESOM-C | [readers/fesom](readers/fesom.md) |
| `readers/healpix.py` | HEALPix stores | [readers/healpix](readers/healpix.md), [config](config.md) |
| `readers/streams.py` | protocol of auxiliary streams | [readers/streams](readers/streams.md) |
| `readers/_lonlat.py` | shared rectilinear lon-lat grid rules (streams and maps) | [readers/streams](readers/streams.md) |
| `readers/maps.py` | static user maps (`data.maps`): box slicing, bed units and sign | [readers/streams](readers/streams.md) |
| `readers/tides/` | harmonic constants of FES2014, TPXO9 and TPXO10 atlases | [engine/module_tides](engine/module_tides.md) |
| `readers/cf_latlon.py` | auxiliary streams on a lon-lat grid | [readers/streams](readers/streams.md) |
| `readers/_velocities.py` | the lines of a run on its velocity variables, a warning when u and v are exchanged | [readers/interface](readers/interface.md) |
| `readers/_declare.py`, `_fesom2_declare.py`, `_fesom14_declare.py`, `_fesomc_declare.py`, `_healpix_declare.py` | options and layout a reader declares | [readers/interface](readers/interface.md), [config](config.md) |
| `readers/_az.py` | shared validation and reading of interface vertical diffusivity (`var_az`) | [readers/interface](readers/interface.md), [readers/cgrid](readers/cgrid.md) |
| `readers/_kh.py` | shared validation of 3-D horizontal diffusivity (`var_kh`) | [readers/interface](readers/interface.md), [config](config.md) |
| `readers/_sigma.py` | thickness-weighted mean over sigma layers | [readers/fvcom](readers/fvcom.md) |
| `readers/_sides.py` | array helpers for C-grid readers | [readers/cgrid](readers/cgrid.md) |
| `readers/_raster.py` | the mesh from quadrilateral cells or a raster of cell corners | [readers/cgrid](readers/cgrid.md) |
| `readers/_tiles.py` | corners and joints of grids stored as several tiles | [readers/cgrid](readers/cgrid.md) |
| `readers/_records.py` | files, joined variables and records of readers with speeds on the cell sides | [readers/cgrid](readers/cgrid.md) |
| `readers/structured.py` | rectangular index grid to a mesh of quadrilaterals | [readers/cgrid](readers/cgrid.md) |
| `readers/nemo/` | NEMO | [readers/cgrid](readers/cgrid.md) |
| `readers/mitgcm/` | MITgcm | [readers/cgrid](readers/cgrid.md) |
| `readers/oceananigans/` | Oceananigans | [readers/oceananigans](readers/oceananigans.md) |
| `readers/mom6/` | MOM6 | [readers/mom6](readers/mom6.md) |
| `readers/icon/` | ICON-O | [readers/icon](readers/icon.md) |
| `readers/roms/` | ROMS and CROCO | [readers/roms](readers/roms.md) |
| `readers/fvcom/` | FVCOM | [readers/fvcom](readers/fvcom.md) |
| `readers/lonlat_centre/` | currents at the cell centres of a lon-lat grid | [readers/cgrid](readers/cgrid.md) |
| `readers/_w_source.py` | `mode.w_source`: water without vertical motion, w from u and v | [readers/interface](readers/interface.md) |
| `readers/_node_streams.py` | streams on the nodes of the run's own mesh (`NodeStreams`), variables on elements to nodes | [readers/interface](readers/interface.md), [readers/fvcom](readers/fvcom.md) |
| `readers/_eddy.py` | `data.eddy_velocity`: files, clock, refusals and the sum's records | [readers/interface](readers/interface.md) |
| `statistics/` | statistics counted during the run (its own index) | [statistics](statistics.md) |

### Orchestration, output, command line, figures (top level, `visualization/`)

Entries: [modules/top_level.md](modules/top_level.md).

| Module | What it holds | Notes |
|---|---|---|
| `seedcheck.py` | what a run says about its seeds | [tracking](tracking.md) |
| `resume.py` | resumed runs: run record, checkpoint, wall-clock budget | [tracking](tracking.md) |
| `side_checks.py` | what is refused on C-grids | [tracking](tracking.md) |
| `tracking.py` | a run from the configuration to the output; the time loop | [tracking](tracking.md), [config](config.md) |
| `writers.py` | trajectory files, restarts, checkpoints | [writers](writers.md) |
| `w_reconstruct.py` | w from u, v and ssh on FESOM2 | [numerics](numerics.md) |
| `w_reconstruct_healpix.py` | w from u, v and ssh on HEALPix | [numerics](numerics.md) |
| `cli/main.py` | the commands `kelp run` and `kelp info` | [tracking](tracking.md), [config](config.md) |
| `visualization/core.py` | reads trajectory files for figures | [visualization](visualization.md) |
| `visualization/plot_2d.py` | maps | [visualization](visualization.md) |
| `visualization/plot_3d.py` | 3-D figures | [visualization](visualization.md) |
| `visualization/animation.py` | animations | [visualization](visualization.md) |
| `visualization/stats.py` | presence maps and status ratios | [visualization](visualization.md) |

Pages that belong to no module: [testing.md](testing.md) (patterns, slow suites, Numba cache),
[open_items.md](open_items.md) (what is not there yet), [fortran_reference.md](fortran_reference.md).
