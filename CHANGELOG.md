# Changelog

All notable changes to KELP are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[Semantic Versioning](https://semver.org/). Public history starts with 0.9.0;
the tracker was developed privately from 2026-06.

## [1.9.0] - 2027-01-01

### Added

- **Tidal currents from an atlas** (`modules.tides`; `docs/tides.md`): the tidal current of FES2014 or TPXO (9, 10) is added to the current of a model run without tides, at the time and
  the place of every particle, in 2-D and 3-D, forward and backward, also below ice shelves, in the stress that lifts sediment and around icebergs. All constituents of the folder or a list. Where the atlas has land there is no tide, or with `on_missing: nearest` that of its nearest water. It runs on FESOM2, FESOM 1.4, FESOM-C, FVCOM, HEALPix, NEMO (C-grid), MITgcm, MOM6, ICON-O, ROMS, CROCO, Oceananigans and Copernicus Marine products. KELP brings no atlas: getting one and the permission to use it is up to you.
- **`data.fill_gaps`** (default `false`; `docs/io_and_time/time_axis.md` §3): `true` lets a run go on over a record that is missing in the
  forcing, with one warning and interpolation in time across the gap. It holds for the currents, the auxiliary streams and the eddy-induced velocity.

### Changed

- **A record missing in the forcing stops the run before any output**, and `kelp info` says the same. Before, a run with `time_averaging` set
  went on with a warning. Only records that the run reads count, and an even series of records far apart is no gap. Ways out: complete files, a run on
  one side of the gap, or `data.fill_gaps: true`.

## [1.8.1] - 2027-01-01

### Fixed

- **`failures` with a derived band label** (`statistics.labels` with `derived`): a particle that strands or leaves where the
  field lies beyond the band is now counted in `outside` (and `outside_weight`), as the guide says and as with labels from a
  file. It was left out of the store without a word. `counts` leaves such particles out on purpose, as before.

### Changed

- **Barycentric sampling of scalars on several threads is faster** (`numerics.sample_interp: barycentric`): the threads no longer
  write into the same piece of memory. On 4 threads with 100,000 particles it took 61 to 87 % less time; the values are the same.
- **Shorter source code.** Blocks that stood in several kernels, statistics and modules stand once. Results and speed of a run do not change otherwise.
- **The documentation was compared with the code** page by page (guides, developer notes, manual, skills) and corrected where the two disagreed.
- **The manual explains the licence**: KELP comes without warranty, and who uses its results is responsible for that use. The README names the families of AI models that were used in the development.

## [1.8.0] - 2026-12-31

### Added

- **FESOM 1.4: all physics modules, auxiliary streams, vertical diffusivity (`var_az`), and depth-linear velocities with velocity terms** (`docs/configuration/input_files.md` §5.1, `docs/diffusion.md` §7, `docs/aux_streams.md` §3, `docs/validation_and_performance.md` §3): `mesh.type: fesom14` now runs every built-in physics module (`windage`, `stokes`, `oil`, `sea_ice` in both `pure` and `two_state` modes, `iceberg` with piecewise-linear draft means on the levels, and `buoyancy` with `resuspend` on each column's last wet level), reads auxiliary streams on the FESOM 1.4 mesh (`reader: fesom14`), and reads `numerics.diffusion.var_az` (`Kv` from `<runid>.<year>.oce.diag.nc` mapped from segments onto levels and blended in time onto `u`'s records, or a level-wise field). Depth-linear horizontal velocities (`mode.uv_vertical: linear` on other meshes, and native level-linear velocities on FESOM 1.4) now run together with every velocity-adding and velocity-locking physics module (routing `euler_3d_dl` and `rk2_3d_bary_tinterp_dl` through the unfused generic path). Checked on published CMIP6 output of AWI-CM-1-1-LR (`hist-1950`, `r1i1p1f2`, 2005) with ERA5 wind and reanalysis waves, and on synthetic files for `var_az` (no published FESOM 1.4 output with `Kv` is known).
- **Vertical diffusivity of the model (`numerics.diffusion.var_az`) on MITgcm, MOM6, ICON-O, Oceananigans, `lonlat_centre`, and HEALPix** (`docs/diffusion.md` §7, and each model's guide): 3-D vertical mixing now reads a time-varying interface diffusivity from `data.ncinput` or `data.ncinput_scalars` on every 3-D reader. Values on layer centres are refused, viscosities warn, missing values in wet water at starting records are refused (above 5 % on HEALPix), and on side-velocity meshes `A_z` falls linearly to zero at each cell's sea floor. Checked on published CMIP6 ICON-ESM-LR `historical` currents with the 1995-2014 monthly climatology of `difvho`, on synthetic files, and, with that diffusivity and water at rest, on real grids of MITgcm, MOM6, Oceananigans and a Copernicus Marine product and on HEALPix pixels (`docs/validation_and_performance.md` §3).
- **ROMS and CROCO: cells that fall dry, in 3-D too** (`docs/roms/layers.md` §4): output of runs with `WET_DRY` is read. A particle in a cell that falls dry waits for the water (wind and random steps still move it). With `numerics.beaching`,
  `criteria: [on_failure, depth]` and `dry_mask_var: dry_rho` it is `beached` meanwhile. On every C-grid the criterion `depth` runs now with a mask of the cells (`docs/beaching.md` §6).
- **Icebergs in 3-D on layers that follow the bottom (ROMS and CROCO)** (`docs/roms/modules.md` §7): the means over the draft are taken from the layers of the cell the berg is in.
- **FVCOM: a check of new files** (`docs/fvcom.md` §9): whether the speeds of the files balance the water. Where they do not, particles gather at the shore without a physical reason.
- **All physics modules on sigma layers** (FVCOM and FESOM-C; `docs/fvcom.md` §6, `docs/capabilities.md`): `windage`, `stokes`, `oil`, `iceberg` in 2-D and 3-D, `biofouling`, `regulated_sinking` and
  `bgc_traits` in 3-D, beside `buoyancy` and `dvm`.
- **Wind and sea ice of FVCOM files** as streams (`reader: fvcom` in `data.aux_streams`; `docs/aux_streams.md`), and `modules.sea_ice` in both modes on FVCOM.
- **Horizontal mixing that varies in space on sigma layers**: `scheme: hastings1970` with `var_kh` in 3-D (FVCOM, FESOM-C), `em` and `m1` on FVCOM in 2-D. New key `numerics.diffusion.var_kh_factor`, a number the
  field is multiplied by; `viscofh` of FVCOM needs it (`docs/fvcom.md` §6).
- **FVCOM files without `omega` in 3-D**: `mode.w_source: continuity` computes the vertical velocity from `u` and `v` (`docs/fvcom.md` §3).
- **Sea ice of ICON-O, MOM6, ROMS and Copernicus Marine products** (`docs/sea_ice/more_models.md`): `modules.sea_ice` in both modes, the ice drift of `modules.oil` and icebergs in dense ice.
  Speeds at the centres of the cells are taken to the sides from the cells that hold ice.
- **Oceananigans on tripolar, rotated and other curvilinear grids** (`docs/oceananigans.md` §1): particles cross the fold in the north, for each of the three kinds of fold
  of the model. Before, only `LatitudeLongitudeGrid` was read.
- **MOM6 output of the whole Earth, and files of a CMIP6 archive** (`docs/mom6.md` §1.1, §1.2): the grid is closed around the Earth and over the fold in the north, so particles cross the Arctic; `mesh.meshpath` may be the file of
  `deptho` of a CMIP6 archive. Before, a grid around the Earth was refused.

### Changed

- **The sea bed is a wall in 3-D runs on z-levels** (FESOM2, FESOM 1.4, HEALPix, and C-grid cell sides: NEMO `cgrid`, MITgcm, Oceananigans, MOM6, ICON-O, `lonlat_centre`, ROMS layers; `docs/vertical/bounds.md` §4).
  Before, node and element meshes clamped depth to the nearest node, so particles carried against a step of the bed could jump up by hundreds of metres in one step or go on below the bed of their cell. Now the bed is that of the cell (element, pixel, or cell with its closed sides): a particle that meets a shallower cell keeps its depth and goes along the wall, or stays where the step began. One that sinks onto the bed of its cell is put on it, also on C-grids.
  Horizontal diffusion, vertical `A_z` mixing, physics modules (`z_bot`, `on_bed`), `kelp info`, and `FlowSampler.bed_depth` use the cell bed; 2-D and sigma-layer runs (FESOM-C, FVCOM) do not change.
  In 14-day tests on real FESOM2, AWI-CM-1-1-LR (FESOM 1.4), and HEALPix output, particles lifted > 100 m within an hour fell from 16, 9, 4, and 34 to 0, records below the bed of the cell fell from 0.36-7.1 % to none, 99 % of 40,000 global FESOM2 particles ended at the same place, and C-grid tracks stayed unchanged (1 of 3000 on MOM6 left the floor).
- **The end of a run names alive particles without a position or a depth** (`docs/running.md`). Such a line means an error in KELP and must never appear.
- **Faster 3-D steps with few particles on a large mesh** (`docs/performance.md` §1): RK4, speeds on elements (FESOM2, also with RK2 and Euler) and sigma layers (FVCOM, FESOM-C) now blend
  the two records only where a particle reads them, as RK2 on nodes and the C-grids did before. On 197,000 nodes a step with 100 particles takes 0.5 to 2 ms instead of 19 to 68 ms.
  The results have the same bits.
- **Ice that comes or goes between two records on a C-grid** (NEMO `cgrid`, MITgcm): where a cell has ice in only one of the two records, the speed of that record holds between them. Before, it was blended with what the other record
  holds there, often 0 or nothing: the ice was too slow at its edge, or a particle came free too early.
- **MOM6: the open width of straits.** Where the static file holds `dyCuo` and `dxCvo`, runs on `uo` and `vo` take these widths of the cell sides
  instead of `dyCu` and `dxCv`. The water of a strait narrower than its cell then passes through the open part, as in the model. Results change beside such straits, on regional grids too. Runs with `umo` and `vmo` do not change.
- **`kelp info` prints the mixing of a run**, with the fields and the factor, and says when a 3-D run has no vertical mixing.
- **`modules.iceberg.rho_water` may be that of fresh water** (from 990 kg m⁻³).
- **FVCOM: a run with the speed of the ice as its velocity** (`mode.var_u: uuice`) reads it at the nodes, from the triangles that hold ice; it needs `aice` in the files and `numerics.uv_interp: barycentric`.

### Fixed

- **Temperatures with the unit `°C`** are accepted (`docs/buoyancy.md` §5). Oceananigans writes this spelling, so settling laws, oil, fouling, melting
  icebergs, mortality by temperature and derived densities were refused on its files.
- **ROMS files whose `lon_psi`, `lat_psi` hold no values** (0 everywhere) are read: the corners of the cells follow from the rho points.
- **Several runs in one Python process, with a forcing file replaced between them** (`docs/running.md`). With xarray 2026.12 the later run could read the old wind, waves or sea ice without a message, because the earlier run still held the file open. A `kelp run` from the command line was never affected.
- **An output in place of the input is refused.** With `data.output_path` or a statistics store at the place of a file the run reads, KELP overwrote that file. Now `kelp run` and `kelp info` stop before anything is opened.

## [1.7.0] - 2026-12-28

Finish a chain of jobs with the version that began it.

### Added

- **A horizontal diffusivity that varies in space, in 3-D** (`numerics.diffusion.scheme: hastings1970`, `var_kh`; `docs/diffusion/varying_in_3d.md`), on FESOM2, FESOM 1.4 (one value per column), HEALPix (`dual`), NEMO (`cgrid`), MITgcm, Oceananigans, MOM6, ICON-O, ROMS/CROCO and files on cell centres (Hastings, 1970). Each horizontal kick is accepted or rejected with the Hastings probability at constant depth, needing no derivative of `K`, keeping evenly filled water even at any time step and beside coasts, slopes and ice shelves; kicks over coasts or open edges are rejected, so the walk ends no particle. Refused on sigma layers (`fesomc`, `fvcom`), in 2-D and with periodic windows.
- **Lift-off of sediment on layers that follow the bottom (`mesh.type: roms`, ROMS and CROCO)** (`modules.buoyancy.resuspend`, with `roughness` or `drag_coefficient`; `docs/sediment.md` §3, `docs/roms/modules.md` §7): grains settled on the bed return to the water under current and wave stress, with one of `roughness` (m) or `drag_coefficient` required; with `roughness` the drag follows from the logarithmic profile (Soulsby, 1997) and half the thickness of each cell's lowest wet layer at the end of the step.
- **ICON-O output (`mesh.type: icon`)** (`docs/icon.md`): tracks on the triangles of the model, global or a region, in 2-D and in 3-D, forward and backward, also on the files
  published for CMIP6. The transports through the edges are those of the model, and the vertical velocity follows from them. Example: `examples/config_icon.yaml`; skill: `kelp-icon`.
- **MOM6 output (`mesh.type: mom6`)** (`docs/mom6.md`): tracks through regional output on levels in metres, in 2-D and in 3-D, forward and backward. The
  flow comes from the transports `umo`, `vmo`, so the eddy transports of the model are in it, or from the speeds; the vertical velocity follows from them. Layers move with `ssh`.
  New key: `mesh.rho0`. Example: `examples/config_mom6.yaml`; skill: `kelp-mom6`.
- **FVCOM output (`mesh.type: fvcom`)** (`docs/fvcom.md`): tracks on the triangles of the model, in 2-D and in 3-D with its
  sigma layers (also where the levels differ from node to node) and its vertical velocity `omega`, forward and backward, with its vertical diffusivity `kh`, with fields along the tracks, and with settling, lift off
  the bed and diel vertical migration. Speeds along the axes of a projection are turned to east and north. The mask
  `dry_nodes` holds particles on tidal flats while these are dry. Example: `examples/config_fvcom.yaml`; skill:
  `kelp-fvcom`.

### Changed

- **3-D steps on C-grids no longer cost by the size of the mesh** (NEMO `cgrid`, MITgcm, Oceananigans, MOM6, ICON-O, ROMS, `lonlat_centre`; `docs/performance.md` §1). With
  `temporal_interp: true` a step blended the two records over all cells; now it blends the values its particles read. With 10,000 particles on 750,000 cells and 64 levels a step takes
  7 ms in place of 0.48 s (16 threads, RK2); with a million it takes 0.7 s in place of 1.1 s. The tracks are the same.
- **A particle on land ends as `outside` in every run on a C-grid** (NEMO `cgrid`, MITgcm, Oceananigans, MOM6, ICON-O, ROMS, `lonlat_centre`;
  `docs/cgrid_modules.md` §3), as on the other meshes and as in runs with physics modules. A long step can cut a corner of the coast, and a random walk in 2-D can lead over it. Without a
  physics module such a particle stood on land with speed 0 and the status `alive`, and in a random walk it could come back to the water. Now it ends where that step began, and the end of the run
  counts it. On published monthly means of ICON-O, 21 of 5000 particles released beside the coast end so in 30 days with a step of one hour, 5 with 15 minutes. The tracks of all other
  particles are the same. `numerics.beaching` with `on_failure` strands it as before.
- **A run that KELP refuses ends with one line** `error: ...` and exit status 1, as `kelp info` does, in place of a Python
  traceback (`docs/running.md`). A failure keeps its traceback, and `run_tracking` called from Python raises as before.
- **`kelp info` refuses options that do not go with the mesh or the layout of u and v** as a run does, with the same text,
  for example currents on the nodes with the default `numerics.uv_interp`. `rk45` on HEALPix pixels with
  `mesh.exact_nearest: false` is refused before the output file is made. It also refuses a variable of `mode.sample_vars`,
  `statistics.variables` or `beaching.dry_mask_var` that is missing or cannot be sampled (a mistyped name was found by the run only, on FESOM2, FESOM-C,
  HEALPix and NEMO), `beaching.use_eta` without a sea surface height, `temporal_interp` without a time axis, and a run whose
  `dt` cannot be found.
- **Temperature in `degrees_C`**, the spelling of FVCOM, is accepted as Celsius wherever a unit is read (settling laws,
  biofouling, oil, icebergs, mortality, `sigma2`).
- **`kelp run` and `kelp info` warn about a missing record among snapshots** too (`time_averaging: instant`), as they did for means: a forgotten file of an hourly
  forecast left only the word "irregular" in the log.
  A gap between only three records is found as well.
- The output of `kelp run` in a log file grows line by line, also without `python -u`.
- An FVCOM file with `mesh.type: fesomc` is refused by name.

### Fixed

- **The depth of the water beside an obtuse triangle** on sigma layers (`mesh.type: fesomc`, `fvcom`) with `numerics.w_interp: barycentric`: where the nearest node is no corner of the triangle that contains the particle, KELP took the depth and
  the vertical velocity of that node. A grain could then come to rest metres above or below the bed. They are now blended in the triangle. On the mesh of the Gulf of Maine hindcast this
  concerns 0.02 % of the area; the tracks of particles that never pass such a place are the same.
- **`utils/seed_by_transport.py`: the weighted crossings of the release section are its transport** (`docs/statistics/velocity_and_seeds.md` §6.19). The seeds stood exactly on
  the section, and a particle that starts on a line crosses it only when it leaves to the west or south. So `crossings` on the release section missed the water that went to the
  east or north; with `mesh.rotation` the rounding decided. Each seed now stands 1 cm before the section, on the side it comes from. Crossings of other lines were right, and
  the weights are the same. Write the seed file again when you count on the release section itself.
- **Times written as dates** (`units: day as %Y%m%d.%f`, from `cdo -a`) were passed over without a word in a run record by
  record. They are refused now, with the command that converts them (`cdo -r copy`), in the files of the currents and of an auxiliary
  stream, also where `numerics.file_dt` gives the interval or, for Oceananigans, `start_date` or `mesh.time_origin` gives the
  date of second 0. ICON-O files are read as before (`docs/io_and_time/time_axis.md`).
- **Salinity in kg/kg** (0.035 in place of 35, told by its `units`) gave wrong densities, viscosities and freezing points without a
  word in settling laws, `biofouling`, `oil`, `iceberg` and `sigma2` of `statistics.derived`. It is refused there; storing it along
  the tracks is still allowed.
- **HEALPix: a separate store of v, w or scalars on other levels** than the run was read at wrong depths. Where the store carries its
  interface depths, other depths than those of the run are refused (`docs/healpix.md` §2), also in 2-D with `mode.max_levels: 1`.
- **FESOM2: `mode.var_v: vnod` with a file of its own in `data.ncinput_v`** stopped at the first record with a `KeyError`; it runs now.
- **FESOM2: v in `data.ncinput` and in another file `data.ncinput_v`**: the second file was passed over without a word. The run is
  refused now, with the variable and both files, and so is a `data.ncinput_v` that does not exist. The same holds where the
  second file has v under another name: name it in `mode.var_v`.
- **A list in `data.ncinput`, `ncinput_v`, `ncinput_w` or `ncinput_eta`** for FESOM2, FESOM-C, FESOM 1.4 and HEALPix, which take one
  path, is refused with the key and what is valid.
- **FESOM-C: `mode.sigma_mean: true` with a `mode.max_levels` that cuts the column** stopped a 2-D run after the output file was
  made, with an unclear message. It is now refused before, also by `kelp info`: the mean is taken over all layers.
- **The depth down to which waves lift grains**, in the lines of `kelp info` and of a run with `resuspend.waves` and a
  critical stress or diameter per seed, looked at a few grains and could be too small; it is that of all grains now.
  The lifts themselves were right.
- **Random walk with wind, waves, oil or sea ice in 3-D on C-grid meshes** (`scheme: uniform` with `modules.windage`, `stokes`, `oil`,
  `sea_ice`): particles that went round a cape within one step could end at it, because the way of the step was looked at together with the random
  kick. The way of the flow is now looked at alone, and the kick by itself, as `docs/beaching.md` §7 says. In a test with
  steps of a day and kicks of 40 km, 9 of 400 particles ended so in three steps. Tracks far from coasts are the same.

## [1.6.0] - 2026-12-27

### Added

- **Particles stay below ice shelves** in 3-D runs on FESOM2 meshes with cavities (`docs/vertical/ice_shelves.md`). The front of a
  shelf is a wall along which the current carries particles on, and a horizontal kick of the random walk that would end in the ice is not
  made. The base of the ice is the upper limit of the water, for the current, the random walks and the physics modules. Rising particles stay alive on the base, there is no wind, no wave and no light under the ice, and
  temperature and salinity next to the base are those of the water. Before, particles entered the ice and stopped there. No key
  is needed; the mesh file must hold `ulevels` and `ulevels_nod2D`. The run and `kelp info` print the ice shelves, and the end of the run
  counts the particles that the ice stopped. A run warns when the output has the zeros of ice shelves that the mesh file does
  not name.
- For modules: the method `kernels_under_ice()` and the kernel input `under_ice` (`docs/configuration/modules.md` §8).
- **Grains are lifted off the bed again (`modules.buoyancy.resuspend`)** (`docs/configuration/module_buoyancy.md`
  §8.1): a particle that settled returns to the water where the stress of the current in the lowest layer exceeds a
  critical value (Partheniades 1965), one for the run or one per particle from the seed file;
  `critical_stress_soulsby_whitehouse1997` gives the value for clean silt and sand. The mean time in the water is
  right also where a flight is shorter than a time step, as long as the rests are longer than a few steps; where they
  are not, the end of the run warns and says by how much. In such a run the items `crossings`, `face_transports` and
  `horizon_crossings` count a lift as a way up, and also the way of a particle at rest whose bed changes its depth with
  the sea level. Runs without `resuspend` count as before. Guide:
  `docs/sediment.md`; examples: `examples/config_sediment.yaml`, `examples/config_sediment_fesomc.yaml`.
- **Waves in the lift off the bed (`modules.buoyancy.resuspend.waves`)** (`docs/configuration/module_buoyancy.md`
  §8.1): the stress on the bed is that of waves and current together (Soulsby 1995, 1997, 2006), with the wave height
  and period from a stream of `data.aux_streams`.
- **The vertical diffusivity of the model on FESOM-C sigma meshes (`numerics.diffusion.var_az`)**
  (`docs/diffusion.md` §7): a 3-D FESOM-C run mixes its particles with a field on the nodes and the interfaces, such
  as `snu`, with and without physics modules. Before, only one number (`az_const`) was possible. An evenly
  filled column stays even while the tide moves the surface and the current carries the particles over a sloping
  bed. A variable on the layers or on the elements is refused before any output. Runs with `az_const` are unchanged.
- **Lift off the bed and settling laws on FESOM-C** (`docs/sediment.md` §3, `docs/buoyancy.md` §7): `resuspend`,
  with and without waves, and `law` now run on sigma layers with their moving surface. The new key
  `modules.buoyancy.resuspend.roughness` gives the roughness length of the bed: the stress then follows from the
  logarithmic profile of the current (Soulsby 1997) and the thickness of the lowest layer, which a fixed drag
  coefficient cannot do where the layers get thin with the water. On FESOM-C one of the two keys has to be given. No
  grain is lifted from a dry bed. The temperature unit `grad C`, which FESOM-C writes, is accepted wherever a
  module or a derived density reads a temperature.
- **Wind, waves and light on HEALPix pixels of any resolution, for any ocean mesh**
  (`docs/aux_streams/healpix.md`): a stream with `reader: healpix` no longer has to match the `nside`
  and ordering of a HEALPix run. Runs on every ocean mesh read it directly, without a
  remap to a latitude-longitude grid. The value comes from the four pixel centres around the particle,
  and vectors keep their direction across the poles. Regional extracts are accepted; `kelp info` and
  the run name the area they leave uncovered. Sea ice must still be on the run's own mesh. There is no new
  key, and a stream at the run's own `nside` and ordering gives the same results as before.
- **Auxiliary streams repeat with the ocean** (`docs/aux_streams/repeating.md`): a run with
  `time.on_exhausted: cycle` may have wind, waves, sea ice, light and biogeochemical streams. Each
  repeats with the period of the run's own records, so it stays in phase with the ocean, for
  example for icebergs over hundreds of years on one year of forcing. Before, such a run was
  refused. A stream shorter than the period or of another year is refused before any output. The
  attribute `aux_stream_<name>_time` and `kelp info` name the period and the records used. Runs
  without `cycle` are unchanged.
- **NEMO layers that move with the sea surface (z\*, "vvl")** in 3-D runs with `mesh.nemo_grid: cgrid`
  (`docs/nemo/moving_layers.md`). When `e3t` of the `grid_T` files changes in time, every column is stretched by one
  factor per record: particles are carried by the transports of the model, stay in their layer when the surface only rises
  and falls, and nothing flows through the surface. All depths in metres count from the moving surface.
  - `mesh.moving_layers: auto | off` (default `auto`; `off` keeps the layers at rest, as before).
  - `mesh.nemo_side_thickness: layer | column`: how thick a cell side is when the files have no `e3u` and `e3v`; the page
    has a table per NEMO version. The run compares both rules with the motion of the surface and warns when the other one fits better.
  - The physics modules, vertical mixing, sampling and the statistics use the layers and the bed of the moment; the
    grounding of icebergs uses the elevation of the surface.
  - Output: `moving_layers = "yes"`, `side_thickness`, and a `comment` of `z`. `vel_w` is the flow through the moving layers.
  - Refused: the statistic `w` in such a run, and a wet cell without a thickness in `e3t`.
- **`mesh.type: lonlat_centre`**: currents given at the cell centres of a longitude-latitude grid, such as the products of
  Copernicus Marine (`docs/lonlat_centre.md`, skill `kelp-lonlat`, `examples/config_lonlat_centre.yaml`). 2-D and 3-D, regional
  or around the Earth. The cells are those of the grid, the coast is a wall, the sea floor comes from the static file, w from
  the files. `data.time_stamp` and `data.time_window` are required, because the same daily mean is stamped 00:00 in a cut-out
  and may be stamped 12:00 in the original file. Compared on four products with a program that does not use KELP (`docs/validation_and_performance.md` §3).
- **`mesh.type: oceananigans`**: NetCDF output of Oceananigans (0.96 or later) on a `LatitudeLongitudeGrid`
  (`docs/oceananigans.md`, skill `kelp-oceananigans`, `examples/config_oceananigans.yaml`). 2-D and 3-D on the C-grid of the
  model, w from the flow through the sides, layers at rest or moving with `eta` (`mesh.moving_layers`), dates from the
  attribute `start_date` or from `mesh.time_origin`, averages without the snapshot of the start and placed by the window that the file declares. Water that crosses an edge
  taken as a wall stops the run. Compared with the online particles of two model runs (`docs/validation_and_performance.md` §3).
- **The eddy-induced velocity of FESOM2 (`data.eddy_velocity`)** (`docs/eddy_velocity.md`): a model on a coarse mesh
  computes the effect of the eddies it cannot resolve as an extra velocity (Gent and McWilliams 1990; Ferrari et al.
  2010) and writes it apart from the current, as `bolus_u`, `bolus_v`, `bolus_w`. A 3-D run now adds it to the current, from
  files of their own with their own interval. It matters for the spread of water over years. The key `axes` is required,
  because FESOM2 leaves this pair on its rotated grid when it turns the currents to east and north. Without the block
  runs are unchanged.
- **`mesh.type: roms`**: NetCDF output of ROMS (Rutgers, UCLA) and CROCO, history or averages (`docs/roms.md`, skill `kelp-roms`,
  `examples/config_roms.yaml`). 2-D and
  3-D on the C-grid of the model, with its layers that follow the bottom and move with `zeta`; w from the flow through the sides; river
  sides open, and a run stops where water crosses a side of land that was not known as a river. `mesh.vertical_transform` for files without `Vtransform`, `mesh.time_origin` for a clock without a date. Refused in 3-D:
  cells that fall dry, ice shelves, a moving bed and icebergs. On hourly output of Hood Canal (ROMS) the tracks lie 2 m (median) and 150 m
  (90 %) from those of an independent program after up to 23 hours. CROCO was tried on one idealised run without slope and coast, UCLA files as synthetic files only.
- **Physics modules on layers that follow the bottom** (`mesh.type: roms` in 3-D): buoyancy, dvm, biofouling, regulated_sinking,
  bgc_traits, windage, stokes, oil, beaching, and `sea_ice` with `mode: two_state` for a reader with a stream of the sea ice and a depth
  for `z_entrain` (`docs/capabilities.md`).
- **`numerics.diffusion.var_az` on layers that follow the bottom**: `AKs`, `AKt` of ROMS and CROCO, read at the interfaces of the
  cell a particle is in. Checked on real files: an evenly mixed water column stays even.
- **`mode.w_source: zero`**: a 3-D run in water without vertical motion, for every reader; no w is needed in the files
  (`docs/vertical/w.md` §3.1). `file` says that w comes from the files. The output has the attribute `w_source` when the key is set. The
  refusals of a missing w (FESOM2, FESOM-C, HEALPix, `lonlat_centre`) name the key.
- **Horizontal velocity linear in depth on C-grids**: `mode.uv_vertical: linear` now runs in 3-D on every C-grid (NEMO `cgrid`,
  MITgcm, Oceananigans, ROMS, currents at cell centres). The speed of every cell side follows straight lines between the centres of its
  layers, with the thickness of its own partial lowest layer. `docs/vertical/uv_in_depth.md` §2.1 has a comparison with the particles of a model
  and says when to take which. The default `layer` gives the same tracks as before.
- **MITgcm grids of several tiles** (`mesh.type: mitgcm`, a dimension `tile` or `face`): the llc grids, ECCO v4 among them, and the
  cubed sphere, as ECCO and xmitgcm write them, whole or some of the tiles. The joints follow from the positions of the corners. A
  grid that holds a pole needs `mesh.rotation: fesom2`. Cells at the rim of the set whose east or north side is in no file are left
  out, and the `mesh layout` line counts them.
- **MITgcm layers that stretch with the sea surface (r\*)** in 3-D runs: `mesh.moving_layers: rstar`, with `ETAN` in the files on the
  times of the velocity (`mode.var_eta` for another name). The files do not tell which free surface a run of the model had: without the key the
  layers stay at rest as before, and a line says so where the files hold `ETAN`. With `ETAN` from `data.ncinput_scalars` the statistics
  take two runs with other such files for two experiments.
- **`UVELMASS` and `VVELMASS` as velocities of MITgcm runs**, divided by `hFacW` and `hFacS` of the grid file. They need
  `mesh.moving_layers: rstar` or `off`.
- **A recipe for ECCO v4r4** from the published files to a run (`docs/mitgcm/ecco_v4r4.md`, `examples/config_ecco_v4r4.yaml`), and the
  comparison of its tracks with a second program: 0.23 km apart (median) and 1.6 km (90 %) after up to 365 days, before a particle meets a
  step of the sea floor (`docs/validation_and_performance.md` §3). The tracks are 0.1 % too fast, because KELP counts 111 120 m per
  degree and the files 111 177.5 m.
- For readers: a `load_mesh` with the parameters `mode_cfg` or `data_cfg` gets these sections, `ReaderDeclaration.computes_w`,
  and the mesh of a raster in one call, `kelp.readers._raster.build_raster_mesh`
  (`docs/writing_a_cgrid_reader/mesh.md` §1).
- `MeshOption(record_default=False)` and an optional `mesh=` of `open_dataset` for readers
  (`docs/writing_a_cgrid_reader/records.md` §8).
- For readers: C-grids whose layers follow the bottom, `kelp.core.side_grid.TerrainSides` with
  `kelp.readers._sides.follow_the_bottom` and `ReaderDeclaration.vertical` (`docs/writing_a_cgrid_reader/mesh.md` §2). Water
  particles, constant A_z and fields of it, the horizontal random walk and most physics modules run on them; `mesh.type: roms` makes them.
- **A warning about a time step over whole cells** on every C-grid (NEMO `cgrid`, MITgcm, Oceananigans, ROMS, `lonlat_centre`), in 2-D and
  3-D, from `kelp run` and `kelp info`: when particles would cross more than one cell in a step in more than 1 % of the cells, by the
  speeds of the first record, it names a better step (`docs/running.md`, "Time step"). `kelp info` reads that record. The tracks do not change.

### Changed

- **Background reads with auxiliary streams no longer hold up the next step** (`docs/aux_streams.md` §8): with
  `numerics.prefetch_background: 1` the records of a stream for the next step waited behind the next ocean record, so
  the wait for the ocean record only moved by one step. The streams are now read one step further ahead. Results are
  the same bit for bit; a stream holds the records of one step more in memory.
- **The example configurations read ahead**: `numerics.prefetch_background: 1` is set in `examples/`. The key stays off
  when it is not given.
- **Messages before a run**, all in `kelp info` and `kelp run`:
  - `numerics.diffusion.var_az` without `az_enabled: true` gives the warning that `az_const` already gave: the run has no vertical mixing.
  - The line `A_z kick:` ends with the variable, `A_z = AKs`. A viscosity as `var_az` in a ROMS run (`AKv`) gives a warning.
  - `mode.sigma_layer: 0` is refused on layers that follow the bottom, as the other values are: layer 0 of such a model is the lowest one.
  - `data.time_averaging: mean` in a ROMS run: the warning names the remedy `instant`, for a single record too.
  - A missing variable of a ROMS run: at most 15 names of the files are listed, those of the same place first, with what to take instead
    (`u` for `u_eastward`, `AKs` for a missing `var_az`).
  - The warning on seeds below the bed counts seeds at the bed at rest by a tolerance of 1 cm, not by the rounding of the seed file.
  - A module that cannot run on a mesh is refused with that reason before its settings are read.
  - `time.start_date` with an offset (`"2021-06-01T01:00-07:00"`) is converted to UTC without a warning of NumPy.
  - `kelp info` begins with "could not open dataset" only when a file cannot be read, not when a key is refused.
- **Pages for ROMS users**: water that leaves a region and water that is new, with seeds even by volume (`docs/roms/exchange.md`); seeds at a
  given depth or 1 m above the bed by `FlowSampler.bed_depth` (`docs/roms/layers.md`); files in local time (`docs/roms/files.md`).
- Where the layers move with the sea surface the seeds are compared with the floor in the first record of the run, no longer with the
  floor at rest: a seed released below the floor of that moment stays below it when the surface rises. The `Seeds:` line and the warning say so.
- A run and `kelp info` name the variables and files taken as u, v and w with the sign of w (`Velocity:`), and the run also prints `mesh layout:`.
  They warn when u and v look exchanged by their `standard_name`, and when `numerics.sample_interp` is `barycentric` or `idw` on a C-grid, where nothing is interpolated between cells.
- **Sampled variables on C-grids are linear in depth** in 3-D runs: `mode.sample_vars`, `statistics.variables` and the temperature, salinity
  and other variables that physics modules read. Until now the value of the layer was used, which changed in jumps from layer to
  layer. Speeds of particles that sink or rise by the density of the water change accordingly. With `mode.sample_vars` the output has the new
  attribute `sample_interp`.
  The numbers therefore differ from version 1.5.0; `numerics.sample_interp: nearest` gives the earlier ones.
- **3-D runs with the default `numerics.w_interp` on a FESOM2 mesh with ice-shelf cavities are now refused**, also when all particles are
  far from the ice. Set `w_interp: barycentric` (or `nearest`); runs with `mode.w_source: zero` need not. `idw` and currents on the elements are refused there too: take the
  currents on the nodes. So are `leastsq` (the default) and `idw` of `numerics.sample_interp` when a variable with a depth is
  sampled. They took values of neighbours that lie in the ice. 2-D runs and runs of icebergs alone are unchanged.
- A sea level that is missing in the file counts as 0 in `beaching.use_eta` and in the physics modules, on every mesh
  (`docs/beaching.md` §2). A sampled `ssh` stays missing.
  In FESOM2 output that writes a fill value for a zero this 0 now enters the interpolation in time; it had removed the
  sea level of the neighbouring record too.
- FESOM2 output of sea ice that writes a fill value for a zero: where one component of the ice speed is missing beside a
  value of the other it is 0 (`docs/sea_ice/data_checks.md` §7). The ice had been taken as absent there.
- A MITgcm run without `data.time_averaging` is refused when the time bounds of the files put the stamps at the centre of their
  windows (ECCO does; the model itself stamps the end). The message gives the two keys to set. With `time_averaging: mean` set by hand it warns.
- MITgcm runs say more: other times of `ETAN` than of the velocity are refused with the way out (the mean of the snapshots at both ends of
  each window), a missing `ETAN` lists the fields of the files only, a 2-D run on `UVELMASS` says that the tracks move with `J` times the speed,
  and the `mesh layout:` line calls the thicknesses those of the grid file. The `Run:` line of every reader says when the only record is
  held for the whole run.
- **Section lines of `crossings`** (`docs/statistics/places.md` §5.4): the run, `kelp info` and `utils/seed_by_transport.py` warn when an edge of
  a line is not taken the way its longitudes read. An edge always goes the short way, so `-100 -> 100` crosses 180 and not Greenwich,
  which counted other particles without a word. A line of one edge round the whole Earth (`-180 -> 180`, `0 -> 360`) is refused with
  the way to write a circle of latitude; `kelp info` failed on it with an unclear text. The counts have not changed.
- `utils/seed_by_transport.py` refuses or warns of means stamped at the centre of their windows as the run does; it had placed the records half
  a window early and said nothing.
- The scripts `w_sign.py` and `record0.py` of the skill `kelp-run` open the data as a run does, so they work with every reader. `w_sign.py` says
  so where the reader computes w, and `record0.py` prints the speeds where there is no sea surface height.
- A `time.start_date` before or after records that are means at the centre of their windows is refused with the reason (half a window at
  each end has a record on one side only) and the way out. An unknown `mesh.type` is named before the options of the mesh.
- Messages of MITgcm runs: `mesh.moving_layers: off` is told where the files hold `ETAN`, the message that asks for the key names ECCO v4, and
  a sampled variable given as snapshots beside means gets the same way out as `ETAN`.
- Clearer messages: particles beyond an open edge are no longer printed as `interpolation_failed` (the flag in the output stays), and the
  refusals of a wrong `data.time_window`, `mesh.type`, `data.ncinput_w` or `data.ncinput_scalars` name the key.
- A 3-D NEMO run on output with a changing `e3t` gives other results than version 1.5.0, which kept the layers at rest.
  `mesh.moving_layers: off` gives the earlier ones.

### Fixed

- **Horizontal random walk beside a slope in 3-D runs** on FESOM2, FESOM 1.4, HEALPix and FESOM-C
  (`numerics.diffusion`, `scheme: uniform`, `kh_zonal` or `kh_meridional` above 0). A random kick that ended over a
  shallower bed put the particle up onto that bed, and on sigma layers a kick kept the particle's fraction of the water
  column instead of its depth. The kick back did not undo this, so particles were moved upwards, out of the deep water
  beside slopes. In a test basin without currents, with a slope of 2 % and 100 m2/s, the water between 2500 and 3000 m
  lost 38 % of its particles in 20 days; with a slope of 0.5 % it lost 4 %. Now the kick is made at constant depth, and
  one that would end below the bed is not made: evenly filled water stays even. Affected are the depths, and with them
  the later paths, of particles that came near the bed, and on sigma layers of all particles; with currents and vertical
  mixing the size of the error is other than in the test. Repeat such a run where the depth of the particles or the
  exchange over slopes matters. Unchanged: 2-D runs, runs with vertical mixing only, runs on C-grids, and on z-levels
  every run in which no kick came to the bed.
- **2-D runs with `scheme: em` or `m1` whose diffusivities have the default names in the files** (neither `var_kh_zonal`
  nor `var_kh_meridional` set) could step over a strip of land. They now follow the line of a step at the coast as every
  other run does (`docs/beaching.md` section 7).
- FESOM2 output of versions from 2026: the model writes a fill value in place of every number below 1e-30, also for a
  vertical velocity that is exactly zero at the sea surface. A 3-D run stopped at the first such node with
  "velocity 'w' has no value inside the water"; it now reads zero there. A value missing deeper in the water still
  stops the run.
- **Icebergs on NEMO grids with `mesh.nemo_partial_cells: porous`** ran aground on the floor of the full layer and not
  on that of the partial cell, so a berg could float over a bed shallower than its draught, and `berg_water_depth` was
  too large by the missing part of the cell. The depth is now that of the water. The default `shrunk` is unchanged.
- **Sea ice of FESOM2 output of versions from June 2026** (`docs/sea_ice/data_checks.md` §7): the same fill value stands for
  the exact zeros of the ice, and runs with `sea_ice`, `iceberg` or `oil` in ice left those nodes out. The concentration
  was too high in the elements of the ice edge (that of the ice nodes instead of a fall to 0), and the ice did not slow
  down towards the coast and the front of an ice shelf, nor at a node on the way from a record with ice to one with less
  than 1 %, where the model sets the speed to 0. In an element with all its nodes on the coast a particle counted as out
  of the ice. A concentration sampled with `mode.sample_vars` or `statistics.variables` was missing in open water instead
  of 0. Older output holds the zeros and gives the same results as before. A record with ice but without any ice speed
  away from the coast now stops a pure-ice run. Shared fields on disk (`numerics.shared_fields_dir`) that an older version
  wrote from such output still hold the missing values: delete them.

## [1.5.0] - 2026-12-24

### Added

- **A NEMO mesh file from published output** (`docs/nemo/preparing_files.md`): CMIP6 publishes no
  `mesh_mask`; the page gives a script that makes one from `thetao` and `thkcello`, a second one that takes the true
  lengths of the sides in narrow straits from `umo` and `vmo`, and the checks of the result. Run on six models in 3-D.
- **Oil evaporation by boiling fractions (`modules.oil.evaporation: fractions`)**
  (`docs/oil/physics.md` §2.2, `docs/oil/records.md` §2.6, `docs/oil/setup.md` §4.1,
  `docs/oil/output.md` §7, `docs/configuration/module_oil.md` §8.7):
  - Partitions an oil record's distillation curve (`mass fraction` or `volume
    fraction`, at least two cuts; `modules/oil_record.py:record_fractions`,
    `Fractions`) into seven equal-width volatile boiling-point bins up to 650 K
    and a non-evaporating residue `w_res` (mass-fraction cuts remain required
    for `fingas_log`'s `%D`).
  - Evaporates each fraction (`oil_c1` to `oil_c7`, +56 bytes per particle,
    written when `write_fractions: true`, internal `restart=True` otherwise) at
    its own rate by Raoult's law (Jones 1997, Lehr et al. 2002), Mackay and
    Matsugu (1973) mass transfer (`U = max(U10, 1 m s-1)`, constant `film_m`,
    along-wind length `slick_diam_m` default `100.0` m), Lyman et al. (1982)
    and Thomson (1946) vapour pressures, and Riazi (2005) molar masses and
    densities, integrated by a two-stage midpoint-exponential step with no
    stability limit on `dt` (`oil_stage2_v3_surface`, `oil_stage2_v3_column`).
    The dry oil density follows the remaining composition (`_fractions_density`),
    matching the record's linear fit at release and increasing as light
    fractions leave.
  - Refuses `f_max`, `pct_d`, and `p0_bar` with `evaporation: fractions`, and
    refuses `slick_diam_m` and `write_fractions` with other evaporation laws;
    requires `record`, `film_m`, and `atmos_stream`. Writes global attributes
    `oil_fractions_tb_k`, `oil_fractions_w`, `oil_residue`, `oil_film_m`, and
    `oil_slick_diam_m` (omitting `oil_f_max`).
- **Static user maps (`data.maps`) and iceberg grounding on a sea-bed map (`modules.iceberg.bed_map`)**
  (`docs/configuration/data.md` §5.3, `docs/iceberg/bed_map.md` §15,
  `docs/configuration/module_iceberg.md` §8.10):
  - `data.maps.<name>` declares a static 2-D variable on a rectilinear
    longitude-latitude grid in degrees (one NetCDF file, Zarr store, or
    kerchunk reference; lists, globs, GRIB files, multi-record time axes,
    curvilinear grids, and maps read by no module are refused). Grid checks
    are shared with `cf_latlon` streams in `readers/_lonlat.py`. Only the
    cells over the mesh's geographic bounding box plus a margin (1 degree;
    250 km, half of the longest iceberg, for `under: footprint`) are read once per run as C-contiguous `float32` (`readers/maps.py`); sea-bed
    maps require metres units (no unit conversion) and an explicit or file
    `positive` (`up` or `down`) attribute.
  - `modules.iceberg.bed_map: {map: <name>, under: footprint | centre}`
    (`under` defaults to `footprint`; refused with `grounding: false`) supplies
    the sea-bed depth for iceberg grounding at each step end from `data.maps`
    via `engine/maps.py` (`BedMap`, `load_run_map`), `numerics/bilinear.py`
    (shared with `statistics/fields.py`), and `numerics/map_sampling.py`
    (`map_centre`, `map_least`). `footprint` takes the least finite depth among
    the centre bilinear value and map cell centres within half the step-start
    length (`L / 2`); `centre` uses the bilinear value at the centre. Land and
    shallow water above 1 m count as 1 m deep (`LEAST_DEPTH = 1.0`); where the
    map has no value, grounding falls back to the mesh bed and increments the
    per-trajectory counter `berg_n_no_map` (+4 bytes per particle).
  - Output files carry `iceberg_bed = "map"` and
    `iceberg_bed_map = "<file>, <variable>, <under>"`. `kelp info` and run
    startup print a `Maps (data.maps):` block (box, cell size, memory, depth
    range, release points without a map value, and a warning when the map is
    coarser than the mesh). Resume run records and statistics compatibility
    records store canonical map settings (`run.data.maps`) and file
    fingerprints (`data_stat["maps.<name>"]`).
- **Edge-walk element tracking (`numerics.elem_search: walk`) in 3-D C-grid runs, with icebergs, and with pure sea ice**
  (`docs/localization.md` section 7, `docs/configuration/numerics.md`,
  `docs/cgrid_modules.md`). `elem_search: walk` now runs wherever `local` runs
  except `rk45`: 2-D and 3-D C-grid (side-velocity) runs including horizontal
  diffusion kicks and C-grid sea-ice stages, `modules.iceberg` on every
  supported mesh (carried elements are updated when icebergs are held, slid, or
  ended at coasts), and `modules.sea_ice` in `mode: pure` (C-grid ice steps
  walk; node-mesh pure-ice kernels accept `walk` and search on their own).
  Results are bit for bit those of `local`, also on edges. Measured with 1e6
  particles on 4 threads: 3-D `rk4` on cell sides (2 layers) drops from 1940 to
  1020 ns per particle and step (2400 to 1300 ns with a horizontal kick), 2-D
  `rk4` on cell sides from 2580 to 1760 ns, and containment alone on triangles
  from 324 to 102 ns.
- **Icebergs (`modules.iceberg`) on C-grid (side-velocity) meshes**
  (`docs/iceberg.md`, `docs/iceberg/inputs.md` §7, `docs/iceberg/physics.md`
  §2.1 and §2.7, `docs/cgrid_modules.md`,
  `docs/writing_a_cgrid_reader/declaration.md` §11,
  `docs/writing_a_cgrid_reader/checks_and_tests.md` §13). `modules.iceberg` runs in 2-D
  and 3-D z-level forward runs (diffusion off, alone) on NEMO
  (`mesh.nemo_grid: cgrid`) and MITgcm (`mesh.type: mitgcm`; capability row `iceberg_side`, with `iceberg_side_diffusion`
  refusing diffusion) with automatic `numerics.uv_interp: side`:
  - Draft-mean currents (`numerics/column_mean.py`) evaluate each wet layer of
    the containing cell with the C-grid flux scheme (Delandmeter and van
    Sebille, 2019), including side-to-cell thickness weights `e3_side / e3_cell`,
    zero normal flow at closed sides, and zero current below the cell floor
    (jumping across a bottom step where the side is thinner than the deeper
    cell, as the 3-D step itself does). Draft-mean temperature and salinity read
    the containing cell's own column (`numerics.sample_interp` ignored).
  - Grounding uses the floor of the containing cell (partial bottom cells
    included) in 3-D and in 2-D whenever the mesh file carries vertical levels,
    or the depth of the nearest node on a surface-only mesh file with a
    bathymetry, with sea-surface elevation 0 m (`berg_water_depth` reports the
    cell floor; a NEMO `zps` mesh file without `e3t_0`, `e3u_0`, `e3v_0` is
    refused in 3-D and loads full reference cells in 2-D).
  - Icebergs cannot enter dry cells, slide along closed sides
    (`engine/coast.py:water_neighbors`, `SideGrid.closed_sides`), and leave
    through open edges of regional grids as `OUTSIDE` (`OUT_OF_BOUNDS`).
    Regional C-grid meshes need no `boundaries_as_coast` key, and
    `boundaries_as_coast: true` is refused. Ice-shelf cavities are refused by
    both readers; where ice shelves are land, their front is a closed coast.
    `numerics.beaching` has no effect on icebergs.
  - Sea ice is read from an auxiliary stream on the run's own C-grid
    (`reader: nemo` or `reader: mitgcm`, normal ice speeds at U and V points;
    cell-centre speeds and `cf_latlon` ice streams are refused), and 10-m wind
    from `reader: cf_latlon`.
  - `MitgcmReader.variable_files` recognises `"u"` as the run's velocity names
    (`UVEL`, `U`, `uVeltave`) so `engine/primary_cadence.py` checks the ocean
    velocity record interval when `mode.var_u` is unset.
- **Oil (`modules.oil`) on C-grid (side-velocity) meshes**
  (`docs/oil/setup.md` §6.4-§6.5, `docs/cgrid_modules.md`,
  `docs/writing_a_cgrid_reader/checks_and_tests.md` §13). `modules.oil` runs in 2-D and 3-D
  z-level runs on NEMO (`mesh.nemo_grid: cgrid`) and MITgcm
  (`mesh.type: mitgcm`; capability rows `oil_side_2d` and `side_3d_oil`) with
  automatic `numerics.uv_interp: side`:
  - Reads temperature and salinity from the containing cell and layer (lowest
    wet layer holding at the bed), sea-ice velocity (normal speeds at U and V
    points) and concentration from the containing cell via an auxiliary stream
    using the reader of the run's own mesh (`reader: nemo` or `reader: mitgcm`,
    `docs/sea_ice/cgrid.md` §14), 10-m wind and waves at the particle position
    from `reader: cf_latlon` streams, and droplet bed depth as the containing
    cell's floor minus 1 mm (`BED_GAP`, `numerics/side_velocity.py:module_bed`).
  - Steps taking a slick or droplet onto or across land strand as `BEACHED` (`NONE`) with
    `numerics.beaching` (`criteria: [on_failure]`, `resuspension: never`) or
    end as `OUTSIDE` (`OUT_OF_BOUNDS`) without beaching, keeping the remaining
    `oil_mass` in that status of the weighted `budget` item.
    `numerics.beaching.resuspension` other than `never` stays refused with
    `oil` on every mesh.
- **Sea ice (`modules.sea_ice`) on C-grid (side-velocity) meshes**
  (`docs/sea_ice/cgrid.md` §14, `docs/cgrid_modules.md`,
  `docs/aux_streams.md` §3, `docs/writing_a_cgrid_reader/declaration.md` §11). Both modes
  of `modules.sea_ice` run on NEMO (`mesh.nemo_grid: cgrid`) and MITgcm
  (`mesh.type: mitgcm`) with automatic
  `numerics.uv_interp: side`:
  - `mode: pure` runs in 2-D with the sea-ice velocities as the run's own
    velocity (`numerics/side_ice.py:side_ice_step`). `mode: two_state` runs in
    2-D and 3-D z-level with the sea-ice fields supplied through a
    `data.aux_streams` stream read by the reader of the run's own mesh
    (`reader: nemo` or `reader: mitgcm`, via `readers/_sides.py:SideStreams`;
    plain non-ice fields on those stream readers are refused).
  - Sea-ice speeds must be the normal speeds at the U and V points; files with
    cell-centre speeds are refused (`readers/_sides.py:refuse_speeds_on_land`)
    at open on the first record read and at every later record read.
  - The containing cell decides velocity validity (`A >= conc_floor` and four
    finite side speeds, closed sides counting as 0), concentration, and
    thickness (`ice_conc_interp = "cell value"`, linear in time; missing
    thickness stays unknown). A stage in a dry cell has speed 0; a step ending
    on land ends as in water (`OUTSIDE` or `BEACHED` with beaching) and adds no
    time to `ice_time_in`. `landfast_gate: depth` and `H_entrain` use the floor
    of the containing cell on C-grid meshes with levels.
- **Beaching and resuspension on C-grid (side-velocity) meshes**
  (`docs/beaching.md` §6, `docs/cgrid_modules.md`,
  `docs/writing_a_cgrid_reader.md`). `numerics.beaching` runs in 2-D and 3-D on
  `mesh.nemo_grid: cgrid` and `mesh.type: mitgcm`:
  - `SideGrid.closed_sides` (`(S,)` bool, required; replaces the `dry_sides`
    argument of `check_side_grid`) records which cell sides are closed (land
    behind the side, including closed walls at the border of a model raster
    without dry cells) and distinguishes coasts from open edges of regional
    crops (`core/side_grid.py:coast_cells`, called by `build_boundary_info`).
  - `beaching.criteria` must include `on_failure` (alone or with
    `coastal_element` or `stochastic`); `depth`, `use_eta`, `dry_mask_var`, and
    `zone_depth` are refused on fixed levels (`depth_min` and
    `rewet_hysteresis` have no effect). Every wet cell counts as under water
    for resuspension (`never`, `auto`, `stochastic`, `auto_or_stochastic`), so
    `auto` with `min_wet_steps: 1` turns the coast into a wall where particles
    wait.
  - A step ending in a dry cell, leaving the mesh over a closed raster border,
    or crossing land strands as `BEACHED` (reason `NONE`) at the step-start
    position and depth, with or without physics modules; seeds placed on land
    stay `OUTSIDE` / `OUT_OF_BOUNDS`. In 3-D horizontal mixing, kicks across
    land or over a closed raster border are rejected like kicks into dry cells
    instead of losing particles as `OUTSIDE`.
- **3-D windage and Stokes drift on C-grid (side-velocity) meshes**
  (`docs/surface_drift/physics.md` §1.5, `docs/cgrid_modules.md`). `modules.windage` and `modules.stokes` (`source: waves`) run in 3-D
  z-level runs on `mesh.nemo_grid: cgrid` and `mesh.type: mitgcm` through
  `side_step_3d` (`rk_driver.generic_step` family `"side_3d"`, refusing
  velocity locks):
  - At every Runge-Kutta stage, the depth in metres below the resting sea
    surface (`z = 0`) is measured in the cell containing the stage position
    (including partial bottom cells; on the full reference layer under
    `mesh.nemo_partial_cells: porous`).
  - At the end of a step with velocity terms, every wet alive particle below
    its cell's bed is placed on that bed (`floor - 1 mm`, before any diffusion
    kick and before the column step), so waves and wind can lift a particle at
    the bed over a bottom step.
  - `modules.windage` adds a third preflight warning in 3-D runs without a
    lifting module and without vertical diffusion when seeds lie within the
    wind's reach (including `z = 0`), noting that downward ocean motion carries
    passive particles out of the wind's reach and advising `modules.buoyancy`
    with negative `w_sink` and `surface_outcome: to_surfaced`, or a 2-D run.
- **3-D horizontal and vertical mixing on C-grid (side-velocity) meshes**
  (`docs/nemo/vertical_and_mixing.md` §4b, `docs/mitgcm/vertical_and_sampling.md` §4, `docs/diffusion.md`
  Sections 3, 5, 6, 7). Three-dimensional runs on `mesh.nemo_grid: cgrid` and
  `mesh.type: mitgcm` support uniform isotropic horizontal diffusion
  (`diffusion.scheme: uniform`, `kh_zonal == kh_meridional`, with
  `nemo_partial_cells: shrunk`) and vertical mixing (`diffusion.az_enabled:
  true`, with `diffusion.az_const` on every C-grid reader and `diffusion.var_az`
  on NEMO `cgrid` W points such as `votkeavt`, `avt`, or `difvho`).
  - Wet alive particles are projected into each cell's wet column `[z_top, bed]`
    (`bed = floor - 1e-3 m`) before kicks act, so a particle seeded below a wet
    cell's floor moves to the bed on its first step when a kick runs.
  - Horizontal kicks that end in a dry cell, lead across land (including over a
    closed raster border), or end below the end cell's bed are rejected
    (keeping the projected end-of-flow state and column), while kicks leaving
    the mesh over an open edge revert to step start as `OUTSIDE`
    (`OUT_OF_BOUNDS`).
  - On NEMO `cgrid`, `diffusion.var_az` reads W-point diffusivity from
    `data.ncinput` or a `grid_W` file named in `data.ncinput_scalars` (without
    reading its W velocity), sets `A_z = 0` at each cell's actual floor across
    partial bottom cells and bottom cells thicker than their reference layer
    (`SideGrid.az_columns`), and validates the W axis and finite wet values in
    every starting record before any output (`kelp run`, `kelp info`, and
    `FlowSampler`). Surfacing particles receive the horizontal kick at
    `z = z_top` and skip the vertical kick.
  - Refused: unequal `kh_zonal` and `kh_meridional` in 3-D, 3-D diffusion with
    `nemo_partial_cells: porous`, `em`/`m1` diffusion, and `diffusion.var_az`
    for `mesh.type: mitgcm` or `mesh.nemo_grid: tpoint`.
- **Separate scalar files (`data.ncinput_scalars`) for NEMO `cgrid` and MITgcm**
  (`docs/nemo/inputs_and_layouts.md` §3, `docs/mitgcm/inputs.md` §2). Both readers accept a
  file, a glob, or a list of files and globs in `data.ncinput_scalars` for
  sampled scalars, statistics variables, module primary scalars, and (on NEMO
  `cgrid`) `diffusion.var_az` from `grid_W` files. Variables present in
  `data.ncinput` take precedence, remaining variables are grouped per variable
  with their own file epochs and checked for cell-centre horizontal size and
  exact timestamp match against U, unrelated files are ignored, `kelp info`
  lists the selected files under `Separate files:`, and `statistics.groups`
  keeps `data.ncinput_scalars` in `trajectory_key` whenever `var_az` runs. For
  NEMO, glob patterns inside a list also expand in place for `ncinput`,
  `ncinput_u`, and `ncinput_v`.
- **Icebergs (`modules.iceberg`).** The particles of a run can be icebergs of
  any size, from small bergs to giant ones. The module runs forward in time on
  FESOM2, HEALPix (`dual`), and C-grid (NEMO `cgrid`, MITgcm) output, in 3-D
  or with surface fields only (`docs/iceberg.md`, `examples/config_iceberg.yaml`).
  - An iceberg drifts with the current averaged over its draft and with the wind
    (Wagner et al., 2017a). In dense, strong sea ice it moves with the ice (Lichey
    and Hellmer, 2001; Rackow et al., 2017). `lock_max_length_m` sets a length above
    which the ice does not carry an iceberg (`docs/iceberg.md` §3.1).
  - It melts at its base and at its sides, and waves erode it. The formulas are
    those of Weeks and Campbell (1973), Neshyba and Josberger (1980; averaged over the
    draft as Merino et al., 2016) and Martin and Adcroft (2010), as in most iceberg
    models; the values of the keys carry these names. Forms of Rackow et al. (2017) and England et al. (2020) can be
    chosen instead.
  - It capsizes when it is too narrow for its thickness (Wagner et al., 2017b). It
    rests while its keel is on the bed, and floats again when it has become thin
    enough. The output has the depth of the water that this test uses
    (`berg_water_depth`).
  - A coast or the front of an ice shelf stops only the motion against it: the
    iceberg slides along the edge of the mesh. Where nothing is left of the motion,
    it stays until wind and current carry it away. The output counts both kinds of
    steps, and those in the grip of the sea ice.
  - The melt at the base takes the speed of the water that passes the keel
    (`slip_ref: keel`); `slip_ref: current` takes the current that moves the iceberg.
    It follows the law of Weeks and Campbell (1973) or, with `basal_law: three_equation`,
    the balances of heat and salt at the base (Jenkins et al., 2010).
    `slip_background` adds the speed of tides and eddies that the ocean output lacks.
  - The strength of the melt is set in the configuration too: a factor for the base,
    the sides and the waves, and the transfer of heat and salt and the temperature of
    the ice in the three equations (`docs/iceberg.md` §3.1).
  - The sizes can be one number for all icebergs or stand in the seed file, from
    column 7 on. The output has the size, the mass and the mass lost by each
    process. Released mass, present mass, melted mass, and calved mass always add
    up exactly.
  - Breakup (`breakup: england2020 | huth2022`, default `none`) removes fragments
    in whole quanta into `berg_calved` (`england2020`: Poisson draw after England
    et al., 2020, with `seed` in `modules_seeds`; `huth2022`: deterministic
    underwater foot area after Huth et al., 2022, requiring `decay: true`; 144,
    152, or 176 bytes per particle; `version = "1"`).
  - `utils/iceberg_seeds.py` (`fragments`, `meltwater`) turns iceberg trajectory
    stores into exact-mass seed files for follow-up fragment runs and passive 3-D
    meltwater runs (`examples/config_iceberg_meltwater.yaml`, `docs/iceberg/meltwater.md`
    §11).
  - The in-run statistics can sum the remaining ice by status, or make a map of the
    meltwater.
- **Maximum age and statistics of icebergs.** `time.max_age_days` also ends an
  iceberg that is aground (`settled` with the reason `grounded`); other settled
  particles are not affected. In a run with icebergs the `failures` item also counts
  the changes from `settled` to `surfaced`, `retired` and `expired`.
- **For authors of modules:**
  - `FieldRequirement` can ask for the run's own output over a depth. `column_mean`
    is the mean from the surface down to a depth, `column_anomaly` the mean of the
    current minus its top layer, `column_at` the current of the layer that holds the
    depth, and `column_top` the current of the top layer.
    `depth_from` names the property that holds the depth, `offset_const` a constant
    to subtract first, and `cadence_key` the setting that the message on a too long
    record interval names.
  - `PropertySpec(reset=True)` sets a property back at the start of every step, for
    an amount that belongs to one step. A weighted statistics item with
    `every_steps` above 1 is refused for such a weight.
  - New inputs of `post_step` kernels: `u_start`, `v_start`, `eta_nn`, `held`,
    `slid`. New inputs of `velocity_lock` kernels of kind `field`: `lock_thick`, `lock_thick_ok`.
  - `PreflightContext` tells more about the run: `mesh_cut`, `mesh_share()`,
    `bed_stepped`, `z_levels_full`, `beaching_enabled`.
  - The observer of a job (`leg_monitor`) now runs after the `post_step` kernels, so
    it sees the properties that the step has written.
  - New reason code `ICEBERG` (12). A particle with it slides along coasts and
    ice shelves or is held there (`kelp.engine.coast`), and never beaches.
  - The refusal of a variable that the run's output does not have names the key of
    the module's section and lists the variables that are there.
- **MITgcm reader (`mesh.type: mitgcm`)** (`docs/mitgcm.md`,
  `examples/config_mitgcm.yaml`). Reads single-face longitude-latitude or
  curvilinear MITgcm output on its Arakawa C-grid (`numerics.uv_interp: side`
  automatic), in both joined `pkg/mnc` NetCDF (older and checkpoint69j names)
  and `xmitgcm` NetCDF/Zarr forms, for 2-D (top level) and 3-D (fixed z-levels
  with partial bottom cells at rest, W computed from side-flux continuity).
  Supports regional boxes (with optional `maskInC` open boundaries) and global
  periodic grids recognised automatically from the grid file, rotated-frame
  tracking for polar grids (`mesh.rotation`), cell-centre scalar sampling,
  in-run statistics, and the physics modules supported on C-grid meshes
  (`docs/cgrid_modules.md`). Refuses multi-face/tile grids (cubed sphere, llc),
  Cartesian grids, pressure coordinates, ice shelves, `UVELMASS`/`VVELMASS`,
  `data.ncinput_w`, and `mesh.crop_bbox`.
- **Physics modules on C-grid (side-velocity) meshes** (`docs/cgrid_modules.md`,
  `docs/writing_a_cgrid_reader/checks_and_tests.md` §13). On meshes with normal velocities on
  cell sides (such as NEMO with `mesh.nemo_grid: cgrid`), 3-D runs support
  `buoyancy` (prescribed speeds and settling laws), `dvm`, `biofouling`,
  `regulated_sinking`, and `bgc_traits` (capability rows `side_3d_*`), and 2-D
  runs support `windage`, `stokes` (including with uniform horizontal
  diffusion), and `bgc_traits`. Modules read scalars of the run's own output
  from the containing wet cell and layer (blended linearly in time, with the
  lowest wet layer holding at the bed and dry cells returning no valid value),
  and use each cell's floor minus a 1 mm clearance (`BED_GAP`), its own
  partial-cell layer thickness, and `dz_min` across all wet cells. In runs with physics
  modules, a particle starting in a dry cell, or whose step (including
  any horizontal diffusion kick) ends in a dry cell or crosses land, ends
  `OUTSIDE` (`OUT_OF_BOUNDS`) at its step-start position, one released there
  before the modules act on it, and the run log prints how many left the water
  at the coast (pushed onto or across land) and how many started in a land
  cell. A particle held at the bed stops in front of the next higher step of the
  floor (the log says so).
  `rk45` and `pchip` stay refused; the entries above describe `windage` and
  `stokes` in 3-D, `oil`, `iceberg`, `sea_ice`, beaching and mixing.
- **Guide for writing an Arakawa C-grid reader**
  (`docs/writing_a_cgrid_reader.md`). Structured C-grid models now map onto
  unstructured quadrilateral meshes carrying normal velocities on cell sides
  (`kelp.core.side_grid.SideGrid`, `ZLevelSides`, `check_side_grid`), compact
  side helpers (`kelp.readers._sides`), reader declarations
  (`kelp.readers._declare.ReaderDeclaration`), and a contract test template
  (`tests/_side_reader.py`, `tests/test_side_reader_contract.py`), so adding
  another C-grid reader needs no changes outside `readers/`.

### Changed

- **Records far apart give a warning, no longer a refusal**
  (`docs/surface_drift/setup.md` §3.3, `docs/sea_ice/pure.md` §3, `docs/biofouling.md` §5.3).
  Runs over decades on 5-day or monthly output are now possible with `sea_ice` (both
  modes), `oil`, `windage`, `stokes`, `biofouling`, `regulated_sinking` and the new
  `iceberg`: the run and `kelp info` warn and interpolate linearly in time.
  - `max_forcing_interval_h`, `ice_max_interval_d` and `max_bgc_interval_s` keep their
    names and defaults. They now say from which interval on the run warns; a higher value
    silences the warning. `sea_ice` has no key and warns above one day.
  - `sea_ice` with `mode: pure` takes records one calendar month or one calendar year apart
    as evenly spaced. A missing record is still refused.
  - A stream with one record is no longer refused for its missing interval, except as the light
    of `dvm`; it must still cover the run.
  - The pages say what longer means lose: monthly mean ice drifts at about half the speed
    of daily ice, and a monthly mean wind is much weaker than the wind.
  - Unchanged: `dvm` refuses light records more than 3 h apart.
- **Coast along the whole step (`src/kelp/engine/coast.py`, `docs/beaching.md`
  section 7).** Previously only the end point of a step was tested for land, so
  a step pushed by wind, waves, sea ice, icebergs, or a horizontal diffusion
  kick could jump across a strip of land into water behind it. KELP now follows
  the straight line from the start to the end of each step from element to
  element on every mesh (FESOM2, HEALPix, C-grid, and others) and stops the
  step when it meets a coast (or an ice shelf for icebergs) and the water
  does not lead to the end close by, over edges inside an ellipse 1.5 times as
  long as the step (`WAY_ROUND = 1.5`; a step through the middle of a square
  island passes when the island is narrower than 0.90 of the step).
  A line that meets an open edge of a regional C-grid mesh first leaves as
  `OUTSIDE` (`OUT_OF_BOUNDS`), never `BEACHED`, also from a cell beside a coast; a
  diffusion kick that leaves over an open edge after the flow has passed an island ends
  `OUTSIDE` too. Stopped icebergs slide along
  the coast or are held; 3-D horizontal diffusion kicks on C-grid meshes over
  land are rejected (keeping the end of the flow); every other stopped particle
  reverts to the step start and ends as `BEACHED` with beaching enabled or
  `OUTSIDE` (`OUT_OF_BOUNDS`) otherwise. **Results change** in runs with wind,
  waves, sea ice, icebergs, or horizontal diffusion where a step crossed land,
  on every mesh (except 2-D C-grid runs with diffusion alone, without physics
  modules and without beaching, which stay as before). Runs with ocean currents
  only are byte-for-byte unchanged.
- **Default of `numerics.elem_search` (`null` / auto)** (`docs/localization.md`
  section 7, `docs/configuration/numerics.md`). When `numerics.elem_search` is
  unset or `null`, KELP now sets `walk` on C-grid side-velocity meshes (NEMO
  `nemo_grid: cgrid`, `mesh.type: mitgcm`, or any reader with
  `velocity_layout == "side"`) and `local` on every other mesh; a value named
  explicitly in the YAML stays, and `track_particles(..., elem_search=None)`
  applies the same rule. C-grid runs give bit-for-bit the same results and now
  write the output attribute `elem_search = "walk"` and the restart variable
  `restart_elem` by default.
- **Edge-walk element tracking (`numerics.elem_search: walk`) on element edges**
  (`docs/localization.md` section 7). Whenever a query lies within a narrow band
  at an edge (1e-5 of the element's size, wider in an element beside much larger
  ones), the walk no longer decides and delegates to
  the same search functions as `local` (`find_nearest_nodes` and
  `find_containing_elements`, with no separate in-loop grid-hash fallback).
  Both elements and verdicts now match `local` everywhere, including on edges.
  In an existing `walk` run with particles landing exactly on an edge, the last
  digits of trajectories can change to match `local`.
- **The element after a horizontal kick:** with `uniform` diffusion or
  `split_rk`, a run with element tracking kept the element from before the kick
  in the state and wrote it to `restart_elem`; it is now the element of the
  position. Trajectories do not change.
- **Sampled scalars on C-grid meshes:** a wet cell without a number in the file
  is sampled as missing (`NaN`), no longer as `0.0` (for example an ice
  thickness that is not written where there is no ice).
- **`mode.max_levels` with `diffusion.var_az`:** a cut above the sea floor makes
  the last kept interface the bottom of the vertical kick, as before; the run
  and `kelp info` now warn about it.
- **Vertical random kick with a field `A_z` (`numerics.diffusion.var_az`)**
  (`docs/diffusion.md` §7, `docs/configuration/diffusion_and_beaching.md` §3.1):
  - Replaced the explicit drift-correction kick for `var_az` with a
    Metropolis-adjusted Langevin step (`numerics/diffusion.py:az_field_kick`,
    Roberts and Tweedie 1996, Hastings 1970, Bou-Rabee, Donev and
    Vanden-Eijnden 2014) in the transformed coordinate `s = integral dz / sqrt(2 A_z)`.
    A uniform column stays uniform at any sub-step and nothing crosses an
    interface where `A_z = 0`; constant `az_const` and sigma meshes are
    unchanged.
  - `numerics.diffusion.az_dt_sub_max` defaults to `300.0` s with `var_az`
    and to `null` (one kick per step) with `az_const`.
  - Removed the option `numerics.diffusion.az_guard_f` and the `A_z`
    curvature bound and record monitor.
  - **Impact on results and restarts:** results change for runs with
    `numerics.diffusion.var_az`, and a checkpoint written by an earlier run
    with `var_az` cannot be continued.
- **The documentation is cut into pages.** The configuration reference, the guides of the
  statistics, of input, output and time, of sea ice, icebergs, oil and surface drift, the
  developer notes and the skills for setting up runs, reading results and drawing figures are
  now a short index and one page per question. The section numbers have not changed.
  `CLAUDE.md` is an index of 9 KB instead of a text of 85 KB; `examples/README.md` lists the
  examples. `docs/check_doc_sync.py` also checks the links, the numbers of the sections that a
  text points to, the indexes and the length of every page.
- **New skill `kelp-modules`**: which physics module fits which particles, on which meshes and
  in which direction it runs, which modules run together, and one page of keys, template and
  refusals for each.
- **A run says when it starts, how far its records reach and why it ended**
  (`docs/running.md`), for every reader. New `Run:` line in the run log and in
  `kelp info`; `Ended early:` when the records are used up, with a warning when
  the output then holds no record; a warning when `data.time_averaging`
  contradicts the `cell_methods` of U. `kelp info` takes `--temporal-interp`
  like the run and refuses, as the run does, a missing seed file, a
  `start_date` outside the records and a `dt` that does not fit them. An empty `mesh.meshpath` is refused by name. Trajectories
  and output files are unchanged.
- **Side-velocity interpolator and output attribute names.** On exact C-grid
  meshes, `numerics.uv_interp` is now `side` (the older YAML value
  `nemo_cgrid` is still accepted in NEMO configuration files; nobody needs to
  write either because `mesh.nemo_grid: cgrid` sets `side` automatically).
  Trajectory outputs now carry the global attributes `uv_interp = "side"`,
  `mesh_layout` (previously `nemo_cgrid_layout`), and in 3-D `partial_cells`
  (previously `nemo_partial_cells`); the line of `kelp info` on the grid begins with
  `mesh layout:`. For the same seeds, NEMO runs give the
  numbers of 1.4.0 bit for bit.
- **Resuming and merging 1.4.0 C-grid runs.** Because `uv_interp` changed in
  the run record and output attributes, a NEMO C-grid run begun with 1.4.0
  cannot be continued with `--resume` in this version (finish it with 1.4.0; a
  plain restart loaded from a restart file still continues). Trajectory files
  and statistics stores of C-grid runs written by 1.4.0 and by this version
  cannot be merged together: run all shards or jobs of one experiment with one
  version. A `statistics.groups` file from a 1.4.0 C-grid
  run is refused. Runs of FESOM2, FESOM 1.4, FESOM-C, HEALPix, and the NEMO
  T-point path keep byte-identical run and compatibility records.
- **Python configuration spelling of reader options.** Model-specific `mesh:`
  options are now declared by each reader and stored in `MeshConfig.options`
  in Python, e.g. `MeshConfig(type="nemo", options={"nemo_grid": "cgrid"})`;
  the old keyword arguments (`nemo_grid=`, `nemo_partial_cells=`) and
  `NumericsConfig(uv_interp="nemo_cgrid")` in Python now raise an error (leave
  `uv_interp` out, it follows from the option). YAML
  files (`mesh.nemo_grid`, `mesh.nemo_partial_cells`) are unchanged.
- **`kelp info` refuses what a C-grid or NEMO run refuses.** `kelp info` now
  runs the same option allow-list, layout consistency check, and reader
  `check_run` hook as `kelp run` and `FlowSampler`, refusing unsupported
  combinations (`rk45`, `pchip`, `em`/`m1` diffusion, `mode.uv_vertical: linear`, 3-D on the NEMO T-point
  grid, and a 3-D C-grid run on a 2-D mesh file or a partial-step mesh lacking
  `e3t_0`/`e3u_0`/`e3v_0`) before any output exists.
- **`mode.max_levels` cutting a 3-D C-grid mesh is refused.** Setting
  `mode.max_levels` below the mesh's full interface count in a 3-D C-grid run
  is now refused before any output and in `kelp info`; previously the key was
  printed and had no effect on the 3-D step, which always used all interfaces.
  Remove the key to keep the same result.
- **Lower memory use and faster reading of 3-D C-grid records.** Side-velocity
  records now store only the active cell sides rather than full model rasters,
  reducing memory use per record and speeding up 3-D C-grid reads with
  bit-identical results.
- **Warnings and messages of `kelp run` and `kelp info`** (`docs/running.md`):
  - `data.time_averaging: mean` on means stamped at the centre of their window gives a
    warning, for the run and for auxiliary streams: where the time bounds of the files show
    it or, without bounds, for NEMO. The records are then placed half a window early.
  - `mean` also gives a warning when a record is missing: the one after the gap is placed too
    early, because its window is taken from the record before.
  - An existing trajectory file or statistics store that the run replaces is named.
  - The layer-crossing warning of `buoyancy`, `dvm`, `biofouling` and `regulated_sinking`
    says what a longer step does to the result and names a `dt` that lands on the records.
  - A list of NEMO files with different variables, and a list in `mesh.meshpath`, are refused
    with the keys that take the files.
- **Names seen by physics modules.** `RunFacts.mesh` and the 3-D capability row
  are now `side` and `side_3d` (previously `nemo_cgrid` and `nemo_cgrid_3d`),
  and `PreflightContext.mesh_type` is always `mesh.type`.

### Fixed

- A configuration with `numerics.diffusion.az_const` above 0 and `az_enabled: false` gives a
  warning: the value was ignored without a word.

- **Global NEMO files that write every point once are read.** Several published global
  CMIP6 files leave the repeated halo columns, the halo row and the mirrored half of the
  fold row empty; with `mesh.nemo_grid: cgrid` such a run stopped with "halo / fold copies
  differ". They are now filled from the cells they repeat. A copy with a different value is
  still refused.
- **NEMO grids with a few stray halo copies are read.** Some published ORCA1 grids hold
  one or two repeated T points in the wrong place. With `mesh.nemo_grid: cgrid`, up to one
  copy in 200 may now differ; it takes the position of the cell it repeats, and KELP says
  so. The corner points must still agree exactly.
- **`modules.oil`: a wind too weak for waves is a calm sea.** With
  `sea_state: jonswap_from_wind`, steps with a wind below about 0.12 m/s were counted in
  `oil_n_sea_state_invalid`. They no longer are; the entrainment is zero there as before.
- **Written longitudes stay in -180 .. 180.** A particle seeded in 0 .. 360 that ended in
  its first step was written with the longitude of the seed file. `release_lon` still holds
  the number of the seed file.
- **3-D NEMO C-grid: particles move again in the deepest part of very deep columns.**
  NEMO's deepest wet level may be thicker than its reference layer. Below the depth of the
  reference layer particles stood still there and sampled fields were missing. **Whose
  results change:** 3-D runs with `mesh.nemo_grid: cgrid` with particles in such water
  (ORCA05: deeper than 5750 m, eORCA025: deeper than 5800 m, in the columns whose
  floor lies below that). All other runs give the same numbers.
- **Seeds made with KELP's Python functions stay in the water on a C-grid.**
  `ParticleState.from_grid` and `ParticleState.from_around_point`
  (`generate_grid`, `generate_around_point`) also placed seeds on the ring of dry
  cells around the water, where the velocity is zero, and they stayed there for the
  whole run. **Whose results change:** scripts that make their seeds with these
  functions on a mesh with `nemo_grid: cgrid` get fewer particles. Seed files, and
  so every run started from a YAML file, are not touched.
- **2-D scalar fields sampled in a 3-D NEMO C-grid run.** A variable without a
  depth axis (such as sea surface height) listed in `mode.sample_vars` or
  `statistics.variables` now samples in a 3-D C-grid run instead of failing on
  its shape.
- **Auxiliary streams over many files.** A record of a latitude-longitude stream is read
  directly from the file that holds it. With ten years of hourly wind each record took
  about two seconds before, now milliseconds. The values are the same.
- **`modules.biofouling`: a sphere that lies on the bed no longer collects algae.**
  With `bed_outcome: clamp_alive` a sphere resting on the bed went on collecting algae
  as if it were still sinking. On a shallow bed with light and algae it grew heavier and
  larger in every step, without limit. Now a sphere that starts a step on the bed
  collects nothing and grows nothing in that step; it loses biofilm by grazing and
  respiration, and it rises when it has become lighter than the water
  (`docs/biofouling.md` §3). **Whose results change:** runs with `bed_outcome: clamp_alive`
  in which spheres reach the bed, most of all where the bed is lit; runs with `to_settled`
  or `to_retired` keep their results. A biofouling run begun with 1.4.0 cannot be continued
  with `--resume`. Module authors: the `update_state` hook has the new input `on_bed`
  (`docs/aux_streams.md` §10).

## [1.4.0] - 2026-12-22

### Changed

- **Particles near a coast go on with `uv_interp: leastsq`** (the default) on element
  velocities. Beside a coast node with one or two elements, where no plane can be
  fitted, a particle used to end as `outside` (`interpolation_failed`), though it lay
  in the water up to half a cell from the coast; now it takes the velocity of the
  element that contains it. In a current along a straight coast every particle goes the
  full way; in a channel two cells wide 5 of 100 particles end at the coast, 46 before.
  The same rule holds for `Kh` on elements (`em` / `m1`). **Whose results change:** runs
  on element velocities with `leastsq` (FESOM2 `u`/`v`, FESOM-C, HEALPix pixel meshes),
  2-D and 3-D, with every integrator, and `em` / `m1` runs with `Kh` on elements. More
  particles stay alive near coasts, and with `beaching.criteria: [on_failure]` fewer
  strand there. A particle that did not end that way keeps its path bit for bit. The
  velocity statistics find a value beside such a node where they counted the sample as
  invalid. A run begun earlier can be resumed: the particles still alive follow the new
  rule from there, those that had ended stay ended.
- **`modules.dvm`, `light.source: solar`:** the clear-sky light falls through the
  twilight as measured (by a factor e per 0.017 of `sin h`; 4 lux at -6 degrees
  and 0.01 lux at -12 degrees for 1.2e5 lux at the zenith) down to the night
  value `i_s`, so an animal that follows a dim isolume reaches the surface soon
  after dusk. `light.epsilon` is not set by default; set, it takes the smoothing of
  Richards et al. (1996), the former default with `1e-3`, bit for bit. The log
  prints `i_s`, the form of the twilight and the depth of the isolume by the
  height of the sun.
- **`modules.oil`:** a run with entrainment prints at its end the smallest time scale
  of the mixing into the water beside `dt`, and warns when more than 1 % of the
  steps with mixing were longer than 0.3 of it, with the step to take (with `ice_ramp`
  the scale is that under the ice, and there is none in full ice); the measured
  error of the evaporation by `dt / tau` is in `docs/oil.md` §2.3;
  `examples/config_oil_3d.yaml` runs with 60 s.
- **An ice concentration without any ice** (a warm year, a summer start, a small
  region) is accepted when the configuration declares its units: `units:` of the
  role `conc` of the ice stream, `modules.sea_ice.conc_units` for pure ice. The
  refusal without them names the setting.
- **Messages.** Warnings of a run with modules are told once: a run issues them as
  warnings, `kelp info` prints them as lines; the variables of a stream no module
  reads are named in one sentence. New at the start: `bgc_traits` when particles can
  surface, settle or strand and keep their weight there; `windage` in 3-D when
  seeds lie below its reach or vertical diffusion mixes the particles down and no
  module lifts them; `buoyancy` with `to_surfaced` that the vertical diffusion acts
  no more on surfaced particles; a wind or wave file smaller than the ocean mesh, with
  the seeds outside it. New at the end: the particles stopped because they left the
  area of a stream, and the particles and weight of `bgc_traits` that stand still.
- **Module interface:** `leg_summary` also gets the final `status`; the optional
  `leg_monitor(dt)` observes the steps of a leg; `PreflightContext` has `statuses`
  and `resuspension`.
- A 3-D run with a negative release depth (depth is positive downward) is refused
  before any output and by `kelp info`; it used to start those particles at the surface.
  A run begun earlier continues from its checkpoint with a warning. 2-D runs are not
  affected.
- In runs whose modules declare `surfaced`, `settled` or `retired` the long name of
  `failure_reason` in the trajectory file is "reason of the particle's status": a
  particle that settled has a reason and no failure. Other runs keep the old text.
- Generated drivers for physics modules are now fingerprinted from the
  in-memory code objects, global/attribute values, closure cells, fixed
  `ops_numba` roots, template roots, and library versions that Numba compiles
  (`kelp.backends.numba.fingerprint`), never reading `.py` source files from
  disk (bytecode-only modules are accepted; moving comments or lines keeps the
  driver name; an array value enters with its dtype, shape, strides and
  values, so another layout gives another driver; unhashable values,
  `NamedTuple`s, object/structured/void NumPy
  dtypes, foreign Numba registrations, and any Numba dispatcher outside `kelp.`
  are refused). Before every compilation, `driver_gen.before_compile` re-walks
  the kernels, refuses physics changed in memory since the build, and calls
  `ops_numba.forget_compiled_physics()` to drop in-process compiled forms of
  registered physics functions and `kelp.api.ops` overloads (`fori_loop`
  included) so stale code is never linked or cached.
- Generated drivers are now written beside the run rather than in the home
  folder: `$KELP_GENERATED_DIR`, else `<run_folder>/kelp_generated` (the parent
  of `data.output_path`, or of `statistics.output_path` when trajectories are
  off or unset), else `$NUMBA_CACHE_DIR/kelp_generated`, else refused
  (`RuntimeError`). Drivers are written only after every refusal and after the
  resume check (`kelp.engine.column.build_drivers`); `clean_generated()` now
  requires an explicit folder or `$KELP_GENERATED_DIR`.
- The stochastic stranding and resuspension draws in `kelp.numerics.beaching`
  are now evaluated by one compiled Numba kernel (`_bernoulli_draws`) with the
  same keys, 53-bit uniform construction and results as before, independent of
  the number of threads. A `BEACHED` particle whose failure reason is
  `StatusReason.LANDFAST` (when failure reasons are tracked) never resuspends
  and keeps a zero `wet_streak`. Runs remain byte-identical to 1.3.0.
- KELP refuses FESOM2 output whose vectors are in the model's rotated frame
  (`FESOM_autorotate_back_to_geo = 0` with `FESOM_force_rotation ≠ 0`); earlier
  versions tracked them as geographic. The rule
  (`kelp.readers.check_fesom_frame`) reads the global attributes of every
  source file of `u` and `v` in the FESOM2 reader (single file or store, a
  separate `v` file, every yearly file, the `u*`/`v*` directory files) and of
  the main and `v` stores in the HEALPix reader when they carry them; it
  compares both flags with `≠ 0`, so older (−1) and newer (1) FESOM2 output
  are both read as written. Runs on files with the vectors rotated back
  (autorotate on), on an unrotated mesh, or without the attributes are
  unchanged, `kelp info` text included (docs/io_and_time.md §2).
- **`numerics.diffusion.az_dt_sub_max` works without physics modules:** a 3-D run with the
  vertical `A_z` kick splits it into sub-steps when the key is set, with the numbers of the
  column step of the modules. Before, the key was ignored there. Runs that do not set it
  are unchanged. The key is in the run record of such a run, its range is checked, and the
  trajectory stores `diffusion_az_n_sub`.
- **`vel_u`, `vel_v`, `vel_w` say what they hold** in runs whose modules add to the velocity
  (current plus windage plus Stokes drift, the ice velocity) or move the particle
  vertically (the velocity of the water without the sinking speed): `long_name`, and for
  the first two the `comment`. The numbers, and the attributes of every other run, are
  unchanged (a table in `docs/io_and_time.md` §5.4).
- **Units** written with `**`, `^` or either micro sign are the same units: an entry
  `units: W m-2` for a file with `W m**-2` draws no warning.
- **Messages.** A stream that does not cover the run: the first possible start and the last
  possible end. A stream in another calendar: the call that converts the file. A seed file
  with a header line or commas: the file, the line and what to do, from `kelp run` and
  `kelp info`.

### Added

- **The step of the vertical kick is checked in every run with an `A_z` field**, not only
  with physics modules: one warning per run when it is too long for the curvature of `A_z`,
  with the `az_dt_sub_max` to set (before, one warning per record in runs with modules,
  none without). `docs/diffusion.md` §7 has the measured error by step.
- `kelp info` refuses every time-interpolated RK2, RK4 or RK45 run whose steps do not
  land on the records, with the message of the run (before, only runs with auxiliary
  streams or pure sea ice; the others were refused by `kelp run` alone).
- One line at the start of a run and in `kelp info` names the statistics items that leave
  out the particles its modules bring to the surface or to the bed, and the `status:` that
  includes them.
- `docs/diffusion.md` §3: what a random walk loses at a coast, and how to close it.

- What a run says about its particles (`docs/running.md`): `kelp run` and `kelp info`
  count the seeds outside the mesh, below the bed, at the surface and under it, with a
  warning for the first two; every run, realization and leg ends with the number of
  particles in each status and its reason; a warning after the first step when it left no
  particle moving and none that can float again or be released; a note under the last
  line that `outside` also holds what reached the coast when beaching is off.
- Unknown keys of a configuration (misspelt, misplaced or of the wrong case) are listed
  in one warning with the likely name; keys that start with `x-` belong to the user.
- `flag_values` and `flag_meanings` on the coded columns of the statistics tables
  (`end_status`, `end_reason`, `state`, `first_cause`, `cause`), in the store after runs
  and merges and from `open_statistics` also for older stores.
- Worked examples that print what they show: settled where and the fate of each release
  (`docs/statistics.md` §6.21), the mass budget of an oil spill as a table
  (`docs/oil.md` §3).

- Biofilm module **`biofouling`** (`kelp.modules.biofouling`, id `39`) and
  nutrient-regulated sinking **`regulated_sinking`**
  (`kelp.modules.regulated_sinking`, id `40`), both for forward 3-D z-level runs
  (`docs/biofouling.md`, `docs/regulated_sinking.md`,
  `examples/config_biofouling.yaml`):
  - `modules.biofouling`: a plastic sphere collects algae, grows a biofilm (Kooi
    et al., 2017), sinks and may rise again; growth from the primary production of
    the host model or none, the speed from one of three settling laws, the
    concentrations from the run's own output or an auxiliary stream.
  - `modules.regulated_sinking`: the sinking speed of a cell follows the nitrate it
    meets, by a relaxation or a logistic law.
  - Records of these fields rarer than `max_bgc_interval_s` (5 days) are refused
    before any output, also for the run's own files.

- Oil spill module **`oil`** (`kelp.modules.oil`, `kelp.modules.oil_record`,
  id `37`, version `"1"`), `ops.rint` and guarded `int64` kernel properties,
  field-kind velocity lock (`vel_lock_kind: field`), and module contract
  extensions (`docs/oil.md`, `docs/configuration.md` §8.7,
  `examples/config_oil_3d.yaml`):
  - `modules.oil`: surface oil slicks (`SURFACED` / `SURFACE_HIT` at `z = 0`;
    non-zero release depth refused) with Fingas (`fingas_log`) or MEDSLIK
    (`medslik`) evaporation, exact integer-quanta mass budgets (`oil_mass`,
    `oil_mass_evap`, internal `int64` `oil_q0`, pairing with dynamic
    `statistics.weights: {property: oil_mass, quantum, max, units: kg}` and a
    weighted `budget` item), slick 10-m wind drag (`velocity_add`; default
    `0.02` with `stokes`, `0.03` without), optional per-stage sea-ice drift
    ramp (`ice_ramp: true`, `alpha = clip((A - 0.3) / 0.5, 0, 1)` on surfaced
    oil with horizontal diffusion unchanged), 3-D breaking-wave entrainment
    (Li et al., 2017; Röhrs et al., 2018; `sea_state: waves` or
    `jonswap_from_wind` after Carter, 1982; Delvigne and Sweeney, 1988
    intrusion band `[1.15, 1.85] Hs`; `(1 - A)` open-water factor with ice;
    log-normal droplet diameter `oil_d`; Tkalich and Chan, 2002 or Johansen,
    2000 rise in `dt_vert_s` sub-steps), nine per-trajectory `int32` counters
    and leg summary, and optional `adios_db`-schema JSON oil records
    (`oil.record`, not bundled) adding temperature-dependent density/viscosity
    fits, `exp(4 F)` and Mooney (1951) viscosity growth, Mackay (1980)
    emulsification, and pour-point counting. Backward runs require
    `vertical: false` (`BackwardPolicy.FREEZE_STATE`); beaching requires
    `resuspension: never`; runs on `fesom2` and `healpix` dual meshes in 2-D
    and 3-D z-level (`mode.uv_vertical: layer`), refusing every other
    built-in module except `stokes` with `source: waves`.
  - `kelp.api.ops.rint` and guarded `int64` properties
    (`backends/numba/hook_drivers.py:check_int64_flags`, `int64_refused`,
    `INT64_GUARD`; `core/properties.py:INT64_EXACT = 2**53`): kernels may read
    and write `int64` properties (integral values within `±2**53`, checked at
    start, in generated drivers via per-slot flags reporting the smallest
    failing particle, and on the host in `InitStep._cast_int64`). Adding
    `ops_numba._ol_rint` to `fingerprint_roots()` causes a one-time driver
    filename/fingerprint change across generated drivers while leaving existing
    driver sources and stores unchanged. Amended `status.initial` init rule:
    exactly one `init_particles` kernel outputs `(status, reason[, property])`
    while other init kernels each write one `float64` or `int64` property.
  - Field-kind velocity lock (`vel_lock_kind="field"`):
    `FieldLockDriver`, `render_field_lock_driver`, `engine/column.py:FieldLock`,
    `make_field_lock`, `engine/velocity_terms.py:stage_field_lock`, and
    `numerics/ice_drift.py:FieldLockTerms` / `_stream_masked_stage` /
    `_field_alpha_rule` / `_field_lock_select`, re-evaluating `alpha` in
    `[0, 1]` at every RK stage for particles in `KernelSpec.statuses`
    (`ALIVE`, `SURFACED`) with no `kh_scale` output.
  - Module contract extensions: `Module.refuses_resuspension()`,
    `Module.backward_refusal()`, `Module.PATH_KEYS` (`resolve_module_paths` in
    `load_config`), `RunShape.uv_vertical`, and `PreflightContext.release_z` /
    `statistics_weights()`.

- Super-individual mortality module **`bgc_traits`** (`kelp.modules.bgc_traits`,
  id `38`, version `"1"`), dynamic in-run statistics weights
  (`statistics.weights.property` / `max`), `PropertySpec(initial_from="seed_weight")`,
  and once-per-step passive sampling of scalars from the run's own output
  (`docs/bgc_traits.md`, `docs/statistics.md` §6.2,
  `examples/config_bgc_traits.yaml`):
  - `modules.bgc_traits`: represents each particle as a super-individual
    (Scheffer et al., 1995) carrying weight `bgc_n` (`float64`, record scope,
    initialized on every slot including `NOT_RELEASED` from the optional fifth
    seed column or `n0`), decaying on `ALIVE` particles at step start via the
    exact step update `N <- N * exp(-m * dt)` (`dt = |numerics.dt|`; underflow
    to `+0.0` leaves the particle `ALIVE`); three mutually exclusive mortality
    sources — constant `m0` (`s-1`), per-particle log-normal draw (`m0_median`,
    `m0_sigma_ln`, optional `seed`, stored in `bgc_m0`), or a rate field
    (`rate_var` from the run's own output or `rate_stream` from
    `data.aux_streams` with required `rate_units: s-1 | d-1`); optional Q10
    temperature scaling (`q10`, `t_ref`, `temp_var` or `temp_stream`, accepting
    11 kelvin/Celsius `units` spellings); per-trajectory `int32`
    `bgc_invalid_rate_steps` counter (plus leg summary) for missing temperature
    or missing/negative rate samples (`m = 0` in those steps); optional
    `retire_below` proposing `(RETIRED, MORTALITY)` in `post_step` on
    `status0 == ALIVE` (so same-step stranding resolves to `RETIRED`); and
    `BackwardPolicy.FREEZE_STATE` (weights frozen backward; `retire_below`
    refused backward).
  - Dynamic statistics weights (`statistics/weights.py:DynamicWeights`,
    `statistics/weights_kernel.py:quantise_dynamic`,
    `statistics/config.py:check_weights_property`): `statistics.weights` accepts
    `property` (a `float64` record-scope `restart=True` property of an active
    module) and required `max` (`max >= quantum`, `rint(max / quantum) < 2^53`),
    refreshing `RunContext.weight_q` in place from the post-step state at every
    step (accepting `q = 0` and signed values; stopping on non-finite or
    `|w| > max` naming the smallest global particle index), sizing int64
    headroom from `max(1, rint(max / quantum))` in runs and `kelp info`,
    refusing `weighted: true` on interval items (`regions`, `field_events`,
    `field_excursions`), writing static-only compatibility records
    (`property`, `quantum`, `max`, `units`, `particles`) compared across merges
    and keeping `property` (ignoring `max`) in `compare_statistics`.
  - Primary passive scalar sampling and seed-weight property setup:
    `FieldRequirement(..., source_var=...)` enables `stream="primary"`,
    `role="passive_step"` scalar sampling at step-start position, depth, and
    time (`numerics/stream_sampling.py:sample_primary`, opened via
    `readers/__init__.py:_open_mode(config, extra=passive_vars)` and
    `_scalar_names(..., passive=)` rather than `extra_vars`, refused with
    `pchip`, NEMO C-grid, and HEALPix pixel geometry; units exposed per module
    via `PreflightContext.field_units(stream, role)` and
    `engine/preflight.py:primary_units`); `PropertySpec(initial_from="seed_weight")`
    with `core/release.py:read_seed_weights_optional` and
    `PreflightContext.seed_weights()` initializes every slot from the optional
    fifth seed column (or `initial`), enters `release_fingerprint` for
    two-pass `statistics.groups`, and leaves runs without the new options
    byte-identical.
- The scalars a physics module reads end at the last wet layer of each node: on
  FESOM2 meshes nothing stored below the bed (no data, a fill value, zero) enters,
  so particles that sink by a settling law reach `bed_outcome` instead of stopping
  in the lower half of the bottom layer; `mode.sample_vars` and the statistics
  sample as before (`docs/field_sampling.md` §2).
- Seawater kernel library (`kelp.api.seawater`) and water-dependent settling
  laws in `modules.buoyancy` (`docs/buoyancy.md`, `docs/configuration.md`
  §8.1):
  - `kelp.api.seawater` (imports `kelp.api.ops` only; enrolled in
    `tests/test_physics_ast.py` with `KERNEL_NAMES` for calls and
    `KERNEL_CONSTANTS` for loads): TEOS-10 75-term specific-volume and
    potential-enthalpy polynomials (Roquet et al. 2015, shared directly with
    `kelp.statistics.eos` so `sigma2_teos10` and `sigma2_teos10_ct_sa` stay bit
    for bit identical), Sharqawy et al. (2010) Eqs. 22–23 dynamic viscosity
    (`mu_water`, `mu_seawater`), in-situ seawater `state(t, s, z, teos)` with
    `p [dbar] = z [m]` and two-step `theta_from_ct` under `teos10`,
    `ts_valid`, `excess_density`, `d_equi`, `csf`, host-only `temp_offset`
    (`TEMP_KELVIN`, `TEMP_CELSIUS`), and nine published drag laws (`w_stokes`,
    `w_cheng1997`, `w_cheng2009`, `w_zhiyao2008`, `w_dietrich1982`,
    `w_francalanci2021`, `w_maggi2013`, `w_waldschlager2019_symmetric`, and
    `w_waldschlager2019_original` with 6 Newton steps).
  - `modules.buoyancy` (`version = "1"` unchanged; runs without `law` remain
    byte-identical): setting `law:` replaces `w_sink` with once-per-step
    settling or rise speeds for `ALIVE` particles on 3-D z-level meshes from
    per-particle axes/density/shape parameters (`particle.<p>` as `constant` or
    `seed_column` `>= 7`) and either primary `temp_var`/`salt_var` (with
    strict kelvin/Celsius `units` checking and 1-D trajectory counters
    `buoyancy_invalid_ts_steps` and `buoyancy_layer_cross_steps` plus a leg
    summary line) or `fixed_water: {temp, salt}`, following
    `data.ts_convention` (`eos80` or `teos10`). Capability row `buoyancy_v3_2d`
    and `capability_name() == "buoyancy/v3"` refuse 2-D and FESOM-C sigma for
    settling-law runs while keeping prescribed-speed `w_sink` on FESOM-C sigma
    unchanged.
  - `Module.reads_ts_convention()` (optional, default `False`),
    `PreflightContext.ts_convention`, and
    `engine.registry.reads_ts_convention_config(config)`: when
    `data.ts_convention: teos10` and a configured module reads it,
    `run.data.ts_convention = "teos10"` enters both the resume run record and
    the statistics compatibility record so `--resume` and merges refuse mixing
    `eos80` and `teos10`; `eos80` runs and runs without such a module keep
    their records unchanged.

- Two-state sea-ice drift (`modules.sea_ice` version `"3"`, `mode: two_state`),
  sampled sea-ice diagnostics in both modes (`diagnostics: true`), velocity
  lock (`velocity_lock`), `post_resolve`, and initial particle status
  (`status.initial`) (`docs/sea_ice.md` §§10–12,
  `examples/config_sea_ice_two_state.yaml`):
  - `modules.sea_ice` (`kelp.modules.sea_ice`, id `34`, version `"3"`):
    `mode: two_state` switches particles between water (`ALIVE`, moving with
    the ocean and any horizontal `windage`/`stokes` terms) and sea ice
    (`SURFACED` with `StatusReason.FROZEN_IN = 11`, locked to the
    concentration-masked `data.aux_streams` ice velocity on FESOM2 node meshes
    or HEALPix dual meshes with horizontal diffusion suppressed via
    `kh_scale = 0`, 3-D vertical velocity zeroed, coastal beaching criteria
    skipped, and `windage`/`stokes` discarded while locked); configurable
    `stream` (roles `u`, `v`, `conc`, and optional `thickness` or `volume`),
    `conc_floor`, `A_in`, `A_out`, `n_in`, `N_out`, `N_res_water`, `N_res_ice`,
    `z_entrain`, `H_entrain`, `z_release` (3-D), `initial_state`
    (`water | ice`), optional `landfast: true` (entering/releasing `BEACHED` /
    `LANDFAST` = 9 and appending `beached_to_surfaced` to
    `statistics.failures`), optional `counts: true` (1-D switch counters
    `ice_entries`, `ice_releases`, `ice_forced_releases`,
    `ice_deferred_entries`, `ice_deferred_releases`, `landfast_exits`,
    `water_to_other`, `ice_to_other`, `other_to_water`, plus a per-leg summary
    line), optional `diagnostics: true` (`ice_time_in`, `ice_conc_min`, and
    with `thickness_source: thickness | volume` `ice_thick_max`, converting
    volume by `m / max(A, 0.001)`), and `backward: symmetric`
    (`sea_ice_entry_meaning` / `sea_ice_exit_meaning` attributes). In
    `mode: pure`, `diagnostics: true` adds `ice_time_in`, `ice_conc_min`,
    `ice_conc_release`, and with `thickness_var` or `volume_var`
    `ice_thick_max`, `ice_thick_release`, and `ice_thick_end` (probed on
    record 0 at preflight and listed in `kelp info`).
  - Engine and backend hooks: `StatusReason.FROZEN_IN = 11`
    (`core/particles.py`), `DRIVEN_HOOKS` extended to seven hooks with
    `velocity_lock` (`LockDriver`, `LockStep`, `numerics/ice_drift.py:LockTerms`
    and `lock_stage`, generic RK driver lock pass, 3-D `W` zeroing, and
    all-masked hold in `backends/numba/rk_driver.py`, plus post-kick
    `kh_scale` restore in `numerics/integrators.py:_restore_locked_kick`) and
    `post_resolve` (`ResolveDriver`, `ResolveStep`, pre-activation baseline
    inputs, `restart=False` diagnostic pattern 2), `status.initial` in
    `InitStep.run` (`Module.initial_pairs`), `Module.capability_name`,
    `Module.leg_summary`, 2-D `SURFACED` proposals when holding `status.initial`
    or `velocity.lock`, `numerics/beaching.py:coastal_set` excluding
    `SURFACED` + `FROZEN_IN`, pair rule `masked_primary_lock`, and
    stream-based ice concentration units (`engine/primary_ice.py:stream_units`,
    `SourceVar.file_counts`, HEALPix stream `open_water_ok` and 5 %
    `ice_guard`).
  - In-run statistics (`statistics/items.py`, `statistics/config.py`,
    `statistics/velocity.py`): `failures` appends `beached_to_surfaced` when
    `SURFACED`, `LANDFAST`, and `FROZEN_IN` are declared; horizontal-velocity
    statistics items, `statistics.references`, and `FlowSampler` /
    `sample_velocity` are refused when a module holds `velocity_lock`.

- Built-in surface-drift physics modules **`windage`** (`kelp.modules.windage`,
  module id `35`) and **`stokes`** (`kelp.modules.stokes`, module id `36`)
  adding horizontal drift velocity terms at every RK stage through the
  `velocity_add` hook (`docs/surface_drift.md`,
  `examples/config_surface_drift.yaml`), plus per-run module specialisation
  (`kelp.api.RunShape` and optional `Module.for_run(shape)`):
  - `kelp.api.RunShape(vertical, sigma_layer=None, sigma_mean=False)` (frozen,
    exported from `kelp.api`) and `RunFacts.sigma_mean`, applied in
    `kelp.engine.registry.resolve_modules` (`_apply_for_run`) right after
    parsing and canonical config (requiring the exact module class and
    unchanged canonical JSON; identity for modules without `for_run`).
  - `modules.windage`: direct 10-m wind drag
    `time_dir · α · w(d) · (U10 - u_rel)` from a `data.aux_streams` wind stream
    (`u10`/`v10`, `m s-1`, default `max_forcing_interval_h: 6`), with constant
    `wind_factor` in `[0, 0.1]` or per-particle `{source: seed_column, column:
    k}` (`k >= 7`, `to_write=False`), 3-D linear depth taper `depth` in
    `(0, 10]` m (default `0.1`) or `surface_only` (2-D `w = 1`, `SURFACED`
    `d = 0`), optional `relative_wind: true` subtracting the stage's physical
    ocean velocity, required `stokes_attribution` when paired with
    `modules.stokes` (`source: waves`), and `windage_*` global attributes.
  - `modules.stokes`: wave-induced Stokes drift from a `data.aux_streams` wave
    stream (`source: waves`: `ust0`/`vst0`, plus in 3-D `hs` and `tm01`/`tm02`/
    `tp` with `phillips`, `exponential`, or `monochromatic` depth profiles of
    the same transport `V_s = c_V · (2π/T) · H_s²/16`, `c_V = 0.86`; 2-D runs
    require only `ust0`/`vst0`) or an explicit 2-D wind fraction
    (`source: wind_fraction`, `c_s` in `(0, 0.03]`, refused in 3-D and beside
    `windage`), with `on_missing: zero` (default: `+0.0` drift and per-trajectory
    `int32` summary `stokes_missing_steps` via `update_state`, checkpointed in
    restarts and joined by `utils/concat_trajectories.py`) or `fail`, and
    `stokes_*` global attributes including `stokes_velocity_caveat`.
  - `kelp.engine.streams.check_cadence` now names `modules.<m>` and, when the
    module configures `max_forcing_interval_h`, appends
    `, or raise modules.<m>.max_forcing_interval_h` to cadence refusals. Both
    modules support forward and backward runs (`BackwardPolicy.ALLOW`), refuse
    2-D runs with `mode.sigma_layer` not null/0 or `mode.sigma_mean: true`,
    and leave runs without them byte-identical.

- Auxiliary forcing streams (`data.aux_streams`, `docs/aux_streams.md`),
  Stage-2 `update_state`, `velocity_add` terms with the generic RK driver, and
  field-driven diel vertical migration:
  - Strict `data.aux_streams` configuration (`kelp.core.config:AuxStreamConfig`,
    `parse_aux_streams`, `refuse_unread_streams`): supports `cf_latlon`
    (stream-only CF rectilinear latitude-longitude reader for NetCDF, Zarr, and
    kerchunk with 1-D coordinate discovery, axis flipping, cyclic longitude
    wrapping, bilinear sampling with no-renormalisation on non-finite corners,
    and `level="top"` for 3-D fields; GRIB, rotated-pole, and 2-D curvilinear
    grids refused), `fesom2` (node fields on the run's FESOM2 mesh checked
    against the full vertical table), and `healpix` (same `nside` and store
    ordering on the run's dual mesh, non-finite values kept and 3-D columns
    forward-filled); per-variable `cftime` file combining
    (`kelp.readers.streams:combine_source_variables`), explicit stream clocks
    (`time_averaging` or `time_stamp`/`time_window`/`time_offset`), CF §4.4.1
    calendar classes, closed-span coverage over every realization, regularity
    and source-stamp cadence checks (`kelp.engine.streams`), strict no-conversion
    units checking across six classes (`kelp.engine.units`: `W m-2`,
    `umol m-2 s-1`, `mg m-3`, `m s-1`, `m`, `s`, refusing accumulated `J m-2`),
    tracking-frame vector rotation (`kelp.numerics.stream_sampling`),
    per-stream record caching and shared background read-ahead, `kelp info`
    stream summaries, `aux_stream_<name>` / `aux_stream_<name>_time` global
    attributes, and run-record / `data_stat` provenance. Unused streams are
    refused, and `time.on_exhausted: cycle` is refused with streams.
  - Driven `update_state` hook (Stage 2: `kelp.engine.column.UpdateStep`,
    `kelp.backends.numba.hook_drivers.UpdateDriver`, `KernelSpec.statuses`),
    passive step-start stream sampling (`passive_step`, held over the step for
    `update_state`, `vertical_velocity`, `post_step`, and `velocity_add`),
    `PropertySpec(..., restart=False)` diagnostic record properties (omitted
    from checkpoints and masked to record fill when unwritten on a step),
    record-scope integer trajectory output (`int8`, `uint8`, `int32`, `int64`
    with CF `_FillValue` and flags, joined by `utils/concat_trajectories.py`,
    unaffected by `numerics.output_float32`), and `backward_frozen_modules`
    attribute for `FREEZE_STATE` modules in backward runs.
  - Driven `velocity_add` hook (Stage 3: `kelp.engine.velocity_terms`,
    `kelp.backends.numba.hook_drivers.AddDriver`) and the **generic RK driver**
    (`kelp.backends.numba.rk_driver:generic_step`, dispatched through
    `numerics/integrators.py:_fused_choice`): runs the 10 fused twin families
    in contiguous blocks of `16384` particle slots and unfused families
    whole-array via a `stage_hook`, sampling `active_stage` streams at each
    stage time of the snapped step clock, combining terms via
    `select(S == 0, U, U + S)` (bit-identical to direct kernels when terms are
    zero), stamping `velocity_add_modules`, refusing unsupported scopes/pairs
    and horizontal-velocity statistics consumers, and shipping
    `benchmarks/generic_driver.py` for timing comparisons.
  - Diel vertical migration (`modules.dvm`, `examples/config_dvm_field_light.yaml`)
    extended with `light.source: swr` (`I_0 = f_par · swr`, `W m-2`) and `par0`
    (`W m-2` or `umol m-2 s-1`, top level of 3-D fields), `attenuation.kind: chl`
    (`k = k_w + a_chl · max(Chl, 0)` with `k_w` fallback on missing values,
    2-D or 3-D), outer-step `dt_switch` warnings for held light fields, and the
    optional `solar_switch` diagnostic `write_phase: true` (`dvm_phase`,
    `uint8`, `restart=False`). Runs without auxiliary streams or the new hooks
    remain byte-identical, and checkpoints written by the previous version
    resume cleanly.

- Per-particle properties (`kelp.core.properties`: `PropertySpec`, `Extras`,
  `WET_STREAK`, `check_property_specs`, `build_extras`, `restart_variable`)
  carried in `ParticleState.extras` (a read-only sorted mapping of `(P,)`
  arrays, empty by default; preserved by `replace`, `subset` and `snapshot`,
  and updated via `with_extras`) and declared on the Python API
  `run_single_realization(..., properties=...)`. The beaching counter
  `wet_streak` is now carried in `state.extras["wet_streak"]` whenever beaching
  is enabled, while keeping its 1.3.0 restart variable `restart_wet_streak`,
  `load_restart(...)["wet_streak"]` return key, and `start_wet_streak=` /
  `wet_streak=` keyword compatibility. Module properties checkpoint in both
  embedded backends and standalone restart files as `restart_extra_<name>` in
  their own dtype (`float64`, `float32`, `int64`, `int32`, `int8`, `uint8`;
  listed in `restart_optional`, created with `fill_value=False` on NetCDF;
  unsupported dtypes, wrong lengths and dtype changes refused before touching a
  previous checkpoint), resume through `load_restart` (missing or undeclared
  properties refused before any output), and are dropped by
  `utils/concat_trajectories.py` like every other `restart_*` array. Runs
  without properties remain byte-identical to 1.3.0, and 1.3.0 restarts still
  load.
- Reserved status codes `SURFACED = 6`, `SETTLED = 7` and `RETIRED = 8` on
  `ParticleStatus`, and `StatusReason` (codes 0–10, with 5–10 reserved:
  `ICE_ABSENT`, `MELTED`, `MORTALITY`, `TRAPPED`, `LANDFAST`, `GROUNDED`)
  keeping `FailureReason` as an alias for the same class; string and count
  helpers recognise the new codes and include them only when their count is
  above zero, while output flag tables and statistics see only 1–5 and 0–4
  (the `status` flags list 6–8 only in a run whose modules declare them, below).
- `kelp.engine.status`: `declared_codes` (the status and reason codes a run
  declares, feeding the `reason` coordinate of `failures` statistics items) and
  the per-step status resolver (`NO_CHANGE`, `RANK`, `IGNORE_PROPOSALS`,
  `StatusProposal`, `resolve`, `resolve_state`), called once per step after the
  beaching hook with the vertical column step's proposal when active and
  running.
- `kelp.numerics.rng.comp_code` (with checked Python entry `comp_code_py`,
  `CORE_COMPONENTS` and `MODULE_ID_MIN = 32`): 64-bit component codes for the
  counter-based random draws.
- Public physics-module surface (`kelp.api`: `Module` and `Observer` structural
  protocols, `REQUIRED_ATTRIBUTES`, `REQUIRED_METHODS`, `BUILTIN_MODULE_IDS`,
  `KNOWN_HOOKS`, `FIELD_ROLES`, `FieldRequirement`, `KernelSpec`,
  `BackwardPolicy`, `Resources`, plus re-exports of `PropertySpec`, the status
  and reason enums, `MODULE_ID_MIN` and `comp_code`), module registry
  (`kelp.engine.registry`: lazy `BUILTIN_MODULES`, runtime `register_module`,
  `resolve_modules`, `resolve_config`, `OPTIONAL_METHODS` defaults, strict JSON
  validation of canonical configs, and `info_lines`), resource graph and pair
  rules (`kelp.engine.resources`: single- and multi-writer resources, implicit
  `extras.<property>` ownership, deterministic writer-before-reader topological
  ordering with cycle-member reporting, and data-driven `PAIR_RULES` starting
  with `lock_combined`), and capability matrix (`kelp.engine.capabilities`:
  `RunFacts`, `run_facts`, first-match `ROWS` covering `rk45`, `nemo_cgrid_3d`,
  `buoyancy_2d`, `buoyancy_sigma`, `dvm_2d`, `dvm_sigma`, and `fesomc_sigma`,
  and `render_markdown` pinned against `docs/architecture.md`).
- Optional `modules:` configuration section (`AppConfig.modules`, raw mapping
  validated at `load_config` and again in `run_tracking` before any output;
  `resolve_composition` moved verbatim to `kelp.core.config` with
  `tracking._resolve_composition` delegating): configured modules pass their
  declared properties to every realization (fresh and resumed, checked in
  `_resume_prepare` before reopening stores), attach a conditional `modules`
  section (name, id, version, canonical config) to the run record and the
  statistics compatibility record (compared on resume, in the fast complete-run
  check, in `kelp info --resume`, and in `concat_statistics`), write the
  `modules = "<name>:<version> ..."` global trajectory attribute in run order
  (compared by `utils/concat_trajectories.py`), and print a `Modules:` block in
  `kelp info` without importing `kelp.tracking`. Runs without modules remain
  byte-identical to 1.3.0.
- Optional physics-module methods `boundaries()` (returning `kelp.api.Boundaries`
  of `Outcome` values for the sea surface and the bed) and `proposals()`
  (declaring the `(status, reason)` pairs a module may propose), each checked
  against its module resources. Modules can now declare the `surfaced`,
  `settled`, and `retired` particle statuses: the trajectory store's `status`
  flag attributes list exactly the run's declared codes
  (`TrajectoryWriter.declare_statuses`), `surfaced` particles drift with the
  horizontal flow at the sea surface (`z = 0`), wrap across periodic domains,
  sample scalar fields, remain eligible for coastal beaching, age expiry, and
  presence maps, and keep their horizontal velocities in trajectory output while
  masking `vel_w` to NaN; `settled` and `retired` particles stay fixed. The
  status sets (`MOBILE_STATUSES`, `COLUMN_STATUSES`, `COASTAL_STATUSES`,
  `IMMOBILE_STATUSES`, `TERMINAL_STATUSES`) and `in_set` are exported from
  `kelp.api`. Failure reasons are tracked automatically whenever a run's modules
  need them (non-default boundary outcomes, status proposals, or kernels reading
  reasons), and `run_single_realization` accepts `modules=`. Absorbing boundary
  outcomes in the vertical column step produce these statuses at run time, and
  runs without modules remain byte-identical to 1.3.1.
- In-run statistics now handle the `surfaced`, `settled`, and `retired` particle
  statuses that a run's modules declare: `budget` adds each declared status to
  its `status` axis; `counts` and `snapshots` accept status lists naming any
  combination of `alive`, `beached`, `expired`, `surfaced`, `settled`, and
  `retired` (always including `alive` for `snapshots`, with `snapshots` placing
  uncounted declared statuses in `end_state` and every declared status in
  `position_states`); `failures` adds the transitions involving each declared
  status; the end record adds `settled` and `retired` to `end_status_codes` and
  records any transition into a labelled non-mobile status (`end_n = g + 1`) or
  clear from an immobile status to a mobile status; `crossings`,
  `horizon_crossings`, and `face_transports` include steps starting in
  `surfaced` and ending in any status other than `outside` or `not_released`;
  two-pass `statistics.groups` files include the `modules` section in their
  trajectory key when configured; and `connectivity(kind='at_age')` maps
  per-particle position states by name (`positions_at_age` forwards the item's
  `status` attribute). The six item types not yet extended (`field_events`,
  `field_excursions`, `regions`, `age_moments`, `along_path`, and
  `pair_separation`) are refused when a run's modules declare these statuses,
  and `sums` still sums `alive` particles only. Runs without module statuses
  write the same statistics stores as before.
- `kelp.api.ops`, the scalar functions a module kernel is written with (Python
  reference bodies, standard library only), and `kelp.backends.numba`: one
  compiled implementation per function, equal to the Python reference bit for
  bit on the tested platform, and a generator of compiled drivers that call
  module kernels (`driver_gen`, `fingerprint`, `hook_drivers`), cached across
  processes and named by a hash of the in-memory code Numba compiles.
- Driven physics-module hooks (`init_particles` and `vertical_velocity`,
  `kelp.api.HOOK_INPUTS`), data-aware module preflight
  (`kelp.api`: `RunSubsteps`, `SubstepGuard`, `OuterGuard`, `Preflight`,
  `PreflightContext`; `kelp.engine.preflight`: `ColumnPlan`, `build_context`,
  `preflight_modules`, `preflight_clock`, `az_curvature_bound`, `dz_min`,
  `run_folder_of`, `check_preflighted`; optional `Module.preflight` and
  `Module.attributes` methods), and the vertical column step
  (`kelp.engine.column`: `build_drivers`, `InitStep`, `ColumnStep`,
  `hand_over_kick`; `kelp.backends.numba.hook_drivers`: `InitDriver`,
  `ColumnDriver`):
  - `init_particles` kernels run in 2-D and 3-D runs at fresh start (`start_step_i == 0`)
    for already-released particles and at each step for newly activated
    particles, reading fixed inputs, `float64` properties, call-time module
    constants (`const.<name>`), and extra 1-based seed columns
    (`seed_column_<k>` with `k >= 7`, read by `kelp.core.release.read_seed_column`).
  - In 3-D runs where configured modules make the vertical column step active
    (`kelp.engine.registry.column_active`) and give it work (a
    `vertical_velocity` kernel or the `A_z` kick), the `A_z` kick hands over
    from the integrator step function into the column step (`N_sub` sub-steps
    of `dt_sub = step_len / N_sub`, specular reflection, summed
    `vertical_velocity` terms, strict surface/bed boundary crossings and
    outcomes passed as the resolver's proposal, plus sigma-mesh bed updates for
    `SETTLED` particles and an `A_z` per-record curvature monitor with
    `RuntimeWarning`s and an end-of-run summary line). Kick-only runs with
    `N_sub = 1` remain bit-identical to the core `A_z` kick.
  - New `numerics.diffusion` keys `az_dt_sub_max` and `az_guard_f` (default
    `null`, effective `f = 0.01`), active only with an active vertical column
    step (stripped from run and statistics compatibility records otherwise).
  - Global shard-invariant attributes `column_*` (`column_n_sub`,
    `column_dt_sub_s`, `column_az_guard_f`, `column_az_dt_sub_max_s`,
    `column_az_curvature_timescale_s`, `column_az_dt_sub_bound_s`) and
    `<module>_*` (collision-checked against core attributes, `restart_*`, and
    other modules; module name `column` and prefix `column_` reserved).
  - Absorbing boundary outcomes (`!= clamp_alive`) are refused in backward 3-D
    runs at module resolution; `random_draws` is set when a module declares
    random streams and has a kernel that runs (an `init_particles` kernel, or a
    `vertical_velocity` kernel while the column step runs);
    `run_single_realization` refuses unpreflighted modules that need a plan and
    accepts `generated_folder=` and `module_seed_columns=`; `vel_u` and `vel_v`
    carry the `"ALIVE or SURFACED"` comment when `SURFACED` is declared and the
    column step runs (in either writer call order; `declare_statuses(...,
    surfaced_moves=False)` keeps the ALIVE text), while `vel_w` keeps its ALIVE
    comment.
  - Each realization of a run with `time.num_runs > 1` is preflighted at its
    own start, all before any output (its own `t_first`, first record,
    constants, guards, warnings and attributes; the drivers, which do not
    depend on the clock, are built once); under `on_exhausted: cycle` the
    preflight reads the wrapped start record and the unwrapped start time,
    as the tracking loop does.
  - `kelp info` runs module preflight on the run's clock, prints sub-step,
    guard, curvature, attribute, and driver-folder lines without creating the
    folder (or `preflight: needs numerics.dt` when `dt` is unknown), and
    reports module/preflight refusals as `error: modules: <message>` on stderr
    with exit code 1. Runs without configured modules remain byte-identical to
    1.3.1.
- Built-in **buoyancy** physics module (`modules.buoyancy`,
  `kelp.modules.buoyancy:Buoyancy`, module id `32`) for tracking sinking or
  rising particles such as microplastics, detritus, or fish eggs in 3-D runs on
  z-level meshes (FESOM2, FESOM 1.4, HEALPix) and FESOM-C sigma meshes:
  - Each particle receives a fixed settling velocity `w_sink` (m/s, positive
    down; negative values rise) once at release from one of five sources
    (`constant`, `seed_column` from column 7 or higher of `data.inicloud`,
    `uniform`, `normal`, or `lognormal` taking the sign of `median`), carried
    as a `float64` per-particle property and persisted across checkpoints and
    restarts as `restart_extra_w_sink`. Counter-based draws use the module's
    optional `seed` (defaulting to `numerics.diffusion.seed`) so sharded and
    resumed runs reproduce the unsharded run bit for bit.
  - Configurable surface (`clamp_alive` or `to_surfaced`) and bed
    (`clamp_alive`, `to_settled`, or `to_retired`) outcomes apply on strict
    boundary crossings inside the vertical column step; settled particles on
    FESOM-C sigma meshes follow the moving end-of-step bed depth, and
    `to_surfaced` is refused on z-level meshes whose top interface is not at
    `0 m`. Backward 3-D runs are allowed with `clamp_alive` at both boundaries
    (reversing `w_sink` in time) and refused with a message naming the side and
    outcome whenever either boundary is absorbing. Two-dimensional runs are
    refused.
  - Preflight warns on stderr when any particle exceeds `0.1 m/s` (and for a
    `constant` source above `0.1 m/s` even without a seed file), refuses
    non-finite draws before any output, and checks outer-step and (when the
    vertical `A_z` kick is active) sub-step layer-crossing guards
    `c_w · Δz_min / max|w_sink|`, reporting the count and share of particles
    exceeding their own bound for non-constant sources (supported via the
    optional `particle_bounds` field on `SubstepGuard` and `OuterGuard`). Eight
    shard-invariant `buoyancy_*` global attributes (ten with `reentrain`) are
    stamped on trajectory output.
  - Optional surface-slick re-entrainment (`reentrain: {tau, depth: [d1, d2]}`,
    `reentrain: null` = off; `kelp.modules.buoyancy.reentrain` on the
    `post_step` hook): requires `surface_outcome: to_surfaced` and a forward
    run; particles that were `SURFACED` with reason `SURFACE_HIT` at the step
    start return `ALIVE` (`NONE`) with probability `1 - exp(-|dt|/tau)` at a
    depth drawn uniformly in `[d1, d2]` clipped to the end-of-step column
    (z-level bed or FESOM-C end-surface bed; shallower than `d1` re-enters at
    the bed). Both uniforms come from one counter-based draw on stream
    `entrain` (`1`, component code `65568`) keyed by `(seed, real_id, pid, g)`,
    so sharded, resumed, and multi-threaded runs match the uncut run bit for
    bit. Stamps `buoyancy_reentrain_tau_s` and `buoyancy_reentrain_depth_m`
    global attributes and enters `canonical_config` / run record (so resuming
    with a changed `tau` or `depth` is refused). Validated in
    `tests/test_buoyancy_module.py`, `tests/test_buoyancy_runs.py`,
    `tests/test_buoyancy_reentrain.py` (default-tier residence per surfacing,
    exact draw replay, default-mode reasons, reduced oil-droplet smoke case,
    shards, resume, threads, statistics items, velocity masks, and sigma
    end-of-step bed), and the slow-tier suite
    `tests/test_buoyancy_validation.py` (well-mixed column with and without
    sub-steps, closed-column equilibrium forward and backward, rising fish
    eggs, settling microplastics, oil droplets surfacing and re-entering after
    Nordam et al. (2023), mixed-layer residence, and a sigma column).
- Driven `post_step` physics-module hook (`kelp.api.HOOK_INPUTS["post_step"]`,
  `kelp.engine.registry.DRIVEN_HOOKS` / `POST_STEP_OUTPUTS`,
  `kelp.backends.numba.hook_drivers.render_post_driver` / `PostDriver`,
  `kelp.engine.preflight.ColumnPlan.post`, `kelp.engine.column.PostStep` /
  `make_post_step`):
  - Runs in every step of a 3-D run whose modules declare a `post_step` kernel,
    after the periodic fold and the beaching hook and before `resolve_state`,
    masked to particles whose post-hook status is not in `IGNORE_PROPOSALS`
    (`OUTSIDE`, `EXPIRED`, `RETIRED`, `NOT_RELEASED`), with end-of-step column
    bounds `z_top`, `z_bot` at the folded position and fresh anchor (`nearest_node`).
  - Kernels take fixed inputs including step-start `status0`/`reason0` (after
    activation and expiry) and post-hook `status`/`reason`, `float64`
    properties, and `const.<name>` run constants, and return `(status, reason, z)`
    or `(status, reason)` (module must write `status.proposal` and declare every
    proposed pair in `proposals()`; undeclared fired pairs are refused at run
    time). Codes are cast to `int8`, `z` is written to `z_override` only where
    `status != 0` (`NaN` elsewhere and for two-output kernels), and kernels
    clip any proposed depth against `z_top` and `z_bot` themselves. A module
    that proposes `SURFACED` or `SETTLED` gives each `post_step` kernel the
    depth output (a two-output kernel is refused before any output, also by
    `kelp info`), and a fired `SURFACED` proposal not at `z_top`, or `SETTLED`
    not at the particle's `z_bot`, refuses the run.
  - Refused in 2-D runs (checked after `check_capabilities`, so 2-D `buoyancy`
    keeps its `buoyancy_2d` message); the status proposals of a module with a
    `post_step` kernel are refused in backward runs (2-D and 3-D, checked after
    `_check_backward_outcomes` and before `BackwardPolicy.REFUSE`); a module
    that only declares proposals keeps running backward as before. Counted by `build_drivers`,
    `preflight_lines`, `check_preflighted`, `kelp info`, and `random_draws`.
    Runs without a `post_step` kernel build no `post_step` driver and stay
    byte-identical.
- Trajectory output for physics-module properties (`PropertySpec.to_write: bool
  = True`, `kelp.core.properties.written_properties`,
  `TrajectoryWriter.declare_properties`):
  - Every float property (`float64` or `float32`) declared by a configured
    module with `to_write=True` is created up front before the first record as a
    NaN-filled `(trajectory, time)` variable in the record dtype (`float64`, or
    `float32` under `numerics.output_float32: true`) with the spec's `units`,
    `standard_name`, and `long_name` (when set), `comment = "per-particle module
    property"`, and `coordinates = "lat lon z"`. The core beaching property
    `WET_STREAK` sets `to_write=False` and is never written.
  - Built-in `modules.buoyancy` now writes `w_sink` (m/s, positive down) to
    every trajectory store (NetCDF and Zarr) and in-memory `TrajectoryRecord`,
    and `kelp info` prints an `output:` line listing each module's written
    properties whenever it has any (omitted otherwise).
  - At each record, a written property holds the particle's current value
    wherever the recorded position is finite (`ALIVE`, `SURFACED`, `SETTLED`,
    `RETIRED`, `BEACHED`, `OUTSIDE`, and `EXPIRED` at its first record at or
    after retirement) and NaN where the position is NaN (`NOT_RELEASED`, and
    `EXPIRED` on later records), unchanged in backward runs and carried through
    sharding (`utils/concat_trajectories.py`), trajectory thinning,
    multi-realization runs, and resumable legs (a cut and resumed run equals the
    uncut one bit for bit).
  - Refused at module resolution (and in `kelp info`): any written integer
    property (`int8`/`int32`/`int64`/`uint8` with `to_write=True`) and any
    written property sharing a name with `mode.sample_vars` (`RunFacts.sample_vars`).
    Direct `run_single_realization(properties=...)` calls without `modules=`
    write no property variables; direct `modules=` calls also refuse a name
    clash with sampled output variables before any output. Resuming into a
    trajectory store that already holds records but lacks a declared written
    property is refused before any record is appended. Runs without written
    module properties remain byte-identical.
- Solar time and geographic position inputs for `vertical_velocity` physics
  module kernels (`kelp.api.HOOK_INPUTS["vertical_velocity"]`: `lon_geo`,
  `lat_geo`, `n_j2000`; `KernelSpec.needs_geo_pos: bool = False`;
  `kelp.engine.solar_time`: `CALENDAR_MAPPINGS`, `calendar_mapping`,
  `days_since_j2000`):
  - `lon_geo` and `lat_geo` provide the end-of-step geographic coordinates
    (un-rotated from `mesh.rotation` via `kelp.core.rotation.unrotate_lonlat`,
    or the mesh coordinates directly on a geographic mesh), formed once per step
    only when a term reads them. Module resolution refuses `lon_geo`/`lat_geo`
    without `needs_geo_pos=True`, `needs_geo_pos=True` on any hook other than
    `vertical_velocity`, `needs_geo_pos=True` when neither geographic input is
    read, and non-boolean `needs_geo_pos` values (`numpy.bool_` accepted, `int`
    refused). All three new names are reserved property names.
  - `n_j2000` provides `JD(UT) - 2451545.0` (days since `2000-01-01 12:00 UT`)
    for each sub-step, computed once per step on the host from the sub-step
    run-clock instants `t_n + (k * dt_sub) * time_dir` on the forcing time
    axis's epoch (`kelp.readers.time_axis_epoch`, `"seconds since ..."`) and
    calendar (`standard`/`gregorian`/`proleptic_gregorian` → `exact`,
    `noleap`/`365_day` → `labels`, `360_day`/`all_leap`/`366_day` →
    `day_of_year`; other calendars and epochless axes refused by core preflight
    and `ColumnStep`; accepted runs print `Solar time: calendar <c>, mapping
    <m>` in `kelp info` and the run log).
  - Column drivers conditionally include `n_j` (after `consts`) and geographic
    arrays only when a term reads them (`ColumnDriver.reads_n_j2000`), keeping
    generated driver text, fingerprints, and outputs byte-identical for every
    run that reads neither.
- Built-in **dvm** physics module (`modules.dvm`,
  `kelp.modules.dvm:DielMigration`, module id `33`) for diel vertical migration
  in 3-D runs on z-level meshes (FESOM2, FESOM 1.4, HEALPix) and FESOM-C sigma
  meshes:
  - Moves active particles towards a target depth band `[z_t, z_b]` inside the
    vertical column step with the capped band velocity (`w_down`, `w_up` in
    `[1e-5, 0.3]` m/s; `GAMMA = 1 - 2^-51` so swimming alone never crosses a
    column boundary by round-off), clipped to the local water column. Supports
    three rules: `solar_switch` (day/night bands switched by clear-sky solar
    elevation `sin h > sin h_c`, classical or reverse migration), `isolume`
    (clear-sky `light.source: solar` with constant attenuation
    `attenuation.kind: constant`, deadband, and `[z_min, z_max]`; `swr`,
    `par0`, and `chl` are refused in this version), and `fixed_band` (constant
    band, no solar time or geographic arrays rendered).
  - Solar elevation uses the Astronomical Almanac low-precision formulas
    (Michalsky 1988; Zhang et al. 2021) at geographic `(lon_geo, lat_geo)` and
    sub-step `n_j2000`; solar rules require a time axis with a calendar epoch
    in a supported calendar.
  - Refused in 2-D runs (`dvm_2d`), backward runs (`BackwardPolicy.REFUSE`),
    with `rk45`, and with NEMO C-grid 3-D; allowed on FESOM-C sigma
    (`dvm_sigma`).
  - Preflight sets `"set"` sub-step guards for layer crossing
    (`0.5 * dz_min / max(w_down, w_up)` using the mesh-wide thinnest full wet
    layer so every shard receives the same `N_sub`) and switch timing
    (`dt_switch` for solar rules), plus an outer-step layer-crossing warning.
    Stamps shard-invariant `dvm_*` global attributes (`dvm_rule`, `dvm_n_sub`,
    and for solar rules `dvm_calendar_mapping`, `dvm_h_c_deg` or
    `dvm_light_source`/`dvm_attenuation`). Stateless with no per-particle
    properties or random draws; pairs with `modules.buoyancy` by summing
    vertical speeds inside each sub-step.
- Built-in **sea_ice** physics module (`modules.sea_ice`,
  `kelp.modules.sea_ice:SeaIce`, module id `34`, version `"2"`;
  `docs/sea_ice.md`, `examples/config_sea_ice_fesom2.yaml`,
  `examples/config_sea_ice_healpix.yaml`) for 2-D pure sea-ice drift on the
  FESOM2 node mesh and HEALPix dual-mesh stores (horizontal diffusion off;
  Euler, RK2, or RK4; `uv_interp: barycentric`; forward and backward):
  - Primary-field masking (`FieldRequirement(..., evaluator="masked_uv",
    params={"floor": conc_floor})`, `kelp.numerics.ice_drift`): interpolates
    the model ice velocity (`mode.var_u`, `mode.var_v`, explicitly named) over
    valid vertices (`A_k >= conc_floor` inclusive, finite `A`, `u`, `v`) with
    zero-clamped, renormalised barycentric/Wachspress weights, concentration
    blended in time as `A0 + a · (A1 − A0)`, and linear concentration `conc_at`
    over all finite vertices. Discrete mode reads every stage from the
    end-of-step record (`vel_u`/`vel_v` is stage 1's masked velocity).
  - End-of-step rules (`sea_ice_post` on the 2-D `post_step` hook): retires
    particles (`RETIRED` / `ICE_ABSENT`) after `min_ice_free_steps` consecutive
    step ends with `A_p < conc_min` (or invalid `A_p`, threshold end
    `ice_end_kind = 1`), or immediately at the step-start position when any RK
    stage has no valid ice node (all-masked end `ice_end_kind = 2`); exit
    steps (`OUTSIDE` or `beaching.on_failure`) hold the streak without ending
    as `ICE_ABSENT`. Optional `landfast: true` anchors slow, packed ice
    (`|u_ice| < u_fast`, `A_p >= A_fast` for `n_fast` consecutive steps,
    default `ceil(7 d / |dt|)`, inside `landfast_gate`: `coastal_element`,
    `depth` with `depth_max`, or `none`) as `BEACHED` / `LANDFAST` (skipped by
    coastal resuspension; expires at `time.max_age_days` regardless of
    `beaching.resuspension`) and releases back to `ALIVE` after `release_steps`
    moving steps at the anchor. Optional `year_class: true` counts survived
    15 September (north) / 15 March (south) minima in forward runs.
  - Per-realization data preflight (`kelp.engine.primary_ice:preflight_ice`,
    before any output and in `kelp info`): refuses undeclared clocks, cadence
    above 1 d (+ 60 s) or irregular (> 60 s) on unshifted source timestamps in
    the axis's own calendar, CF time bounds differing from the cadence by
    `> 60 s`, cumulative discrete-clock drift over traversed records
    (replacing `_check_discrete_dt` in pure-ice runs), element-layout `u`/`v`,
    non-yearly FESOM2 directories or year gaps, and missing bathymetry under
    `landfast_gate: depth`; decides concentration units (fraction or percent)
    from the values with per-file provenance (accepting a later ice-free file
    in both units and warning when the `units` attribute disagrees); emits a
    step-length speed warning when the 99th percentile of `|u_ice|·|dt|/h_node`
    exceeds `0.5`; stamps `ice_*` global attributes and prints a `Sea ice`
    block in `kelp info`.
  - New HEALPix configuration key `mesh.wet_mask_vars` (list of 1–2 variable
    names of `mesh.meshpath`, required for pure ice on HEALPix, dropped from
    run/compatibility/cache records while `null`), grid verification in
    `HealpixReader.prepare`, ice-only 5 % non-finite guard, no zeroing of
    non-finite ice velocities, and open-water handling for joined `v` and
    `conc_var` stores (including startup probes).
  - Core module-contract extensions: `post_step` kernels in 2-D (refusing
    `z_top`, `z_bot`, `z`), property inputs of `float64`/`float32`/`int32`/
    `int8`/`uint8` with finite initial values, masked property writes
    (`KernelSpec.write_when`), calendar inputs (`cal_md0`, `cal_md`,
    `cal_dyear`, requiring a calendar epoch in `preflight_modules`), optional
    `Module.backward_proposals()`, per-trajectory 1-D module properties
    (`PropertySpec.scope="trajectory"`, optional CF `flags`, NaN initial
    values, `TrajectoryWriter.declare_summaries`/`write_summaries`, restored on
    resume reopen and joined by `utils/concat_trajectories.py`), and declared
    reason codes 5–10 through `TrajectoryWriter.declare_reasons` and
    `statistics.failures` (code-mapped `reason` coordinate and
    `beached_to_retired` transition, plus pure-ice refusals of unmasked `u`/`v`
    statistics quantities, `statistics.references`, and `FlowSampler`).

### Fixed

- **`numerics.beaching.criteria` with `on_failure`, alone or with `depth`:** a particle
  whose step leaves the mesh over deep water now becomes `beached`, as the documents
  said. Before, it stranded only in water shallower than `zone_depth` (default 0.6 m) and was
  `outside` elsewhere. With `on_failure` next to `coastal_element` or `stochastic` the
  particles that left from an element with only a corner on the coast are `beached` now
  too. **Whose results change:** runs with `on_failure` in which particles were lost over
  water deeper than `zone_depth`; with a resuspension policy those particles go on.
  Runs without `on_failure` are unchanged. An open boundary of a regional mesh counts as
  edge (`docs/beaching.md` §2).
- FESOM2 stores with fill values (NaN) below the bed: a particle drifting up a
  slope stopped the whole run with a SciPy error, or went on without a depth.
  A missing `u`, `v` or `w` below the last wet layer of a node or an element now
  counts as zero, as in the model's own files, in 2-D and 3-D runs. A value
  missing inside the water stops the run at that record with a message that
  names the variable, the time and the first node or element. Runs on files
  without missing values are unchanged. `utils/extract_fesom_region.py` also
  keeps `ulevels_nod2D` (docs/io_and_time.md §2).
- Restart files, and checkpoints in a NetCDF trajectory, with netCDF4 1.7.6: this
  version refuses the way KELP wrote three single numbers, and the run stopped at its
  first checkpoint with an `IndexError`. Zarr trajectories without a restart file were
  not affected. The files are the same as before.

## [1.3.1] - 2026-12-14

### Changed

- Three-dimensional FESOM2 and FESOM-C runs now refuse to start when their vertical velocity is not found, raising a `ValueError` before any output file is created and in `kelp info`, and naming the variable names tried together with how to supply the vertical velocity or switch to two-dimensional tracking. Previously, a three-dimensional FESOM2 run on a single file or a non-yearly directory proceeded silently without vertical motion whenever the vertical velocity was absent (even if `mode.var_w` was set explicitly but misspelled), while a three-dimensional FESOM-C run failed with a bare `KeyError` on the first velocity read after the trajectory output file had already been opened; FESOM-C's refusal of `w_cart` now also happens before any output and in `kelp info`. A resumable three-dimensional FESOM2 chain started under 1.3.0 that ran without a vertical velocity will be refused at its next leg after upgrading.

### Added

- New configuration key `data.ts_convention` (`eos80` or `teos10`, default `eos80`, accepted for every reader and matched exactly) declaring whether the model's temperature and salinity variables are potential temperature and practical salinity (`eos80`: FESOM2, FESOM 1.4, FESOM-C, and NEMO run with `ln_eos80`) or Conservative Temperature and Absolute Salinity (`teos10`: NEMO run with `ln_teos10`). Derived potential density (`statistics.derived` with `formula: sigma2_teos10`) evaluates the 75-term TEOS-10 specific volume polynomial directly on Conservative Temperature and Absolute Salinity under `teos10` (`kelp.statistics.eos.sigma2_teos10_ct_sa`), avoiding the 0.02 to 0.17 kg m-3 bias of applying the potential-temperature and practical-salinity conversions to TEOS-10 model output. Both `kelp info` and the run's statistics summary now state the input convention on each `derived:` line. Omitting the key and setting `eos80` explicitly remain identical to 1.3.0 in every output, restart, compatibility record and run record, whereas `teos10` enters the compatibility and run records only inside `derived` entries so resumes and merges refuse mixing conventions on derived densities.

### Fixed

- Accepted `units = "C"` as a degree Celsius spelling for the `theta` variable of `statistics.derived` (such as FESOM2 temperature files carrying `units = "C"`), which was previously refused at startup and in `kelp info`.

## [1.3.0] - 2026-12-09

### Added — in-run statistics (`statistics:`)

- In-run statistics: an optional `statistics:` section makes a run count, at
  every step and for every particle, where the particles are, which status
  changes they go through and which section lines and depth horizons they cross,
  and write the counts into a statistics store (Zarr) beside the trajectory
  output. Five basic item types count positions, status changes and crossings:
  `counts` (particle-steps per HEALPix or lon-lat cell or per label, depth layer,
  time window, release cohort and age),
  `failures` (strandings, exits from the domain and resuspensions), `crossings`
  (section lines, by line, segment, direction and depth, with an optional row per
  crossing and an optional summary per particle and line that holds the number of
  crossings, the net count in the two directions and the first and last
  crossing), `horizon_crossings` (a depth horizon, by direction, optionally inside
  an area) and `snapshots` (where each particle is at given ages after its
  release, counted once at the step at which it reaches each age, which gives
  endpoint maps and, with release-label cohorts and destination labels, the
  connectivity matrix at a fixed age; particles that left the domain or stranded
  are kept in separate columns, so the counts of each age and cohort add up to the
  particles that reached that age). Directions are those of the water in physical
  time, also in backward runs. Crossings are decided with exact arithmetic on the
  stored coordinates. A particle that lies exactly on a section line, and a step
  that passes exactly through a vertex of one, are counted as if the particle
  stood an infinitesimal distance to the east, or to the north where the line runs
  exactly east–west. With this one rule the net count over a closed line, a ring
  around a pole included, equals the change of inside and outside for every step,
  a step and its reverse give opposite counts, and a step through a vertex shared
  by two pieces of a line is counted once.
  Every count is an exact integer, so the result does not depend on the number
  of threads, and stores written by the shards of a run, by the legs of a chain or
  by independent jobs on one step grid are merged with
  `utils/concat_statistics.py` into the store of the one run they stand for. A run
  with statistics writes its checkpoints as standalone restart files beside the
  store, and `kelp.statistics.open_statistics` reads a store with the denominators
  (`steps_in_window`, per cohort from its release) and the end-of-store tables
  censored at the last covered step. `statistics.trajectories` keeps every
  trajectory, every N-th one, or none. The section is checked strictly at load,
  and the memory the statistics need is estimated before the run starts and
  checked against `statistics.max_memory_gb`; `kelp info` prints the items and
  their sizes. With `-v` the timing line of every step gains a `stat=` field
  with the time the statistics took in that step, and the mean phase times at
  the end of the run a `stat=` entry. `utils/concat_trajectories.py` also
  merges the thinned trajectory files of sharded runs. Runs without the section
  are unchanged. `docs/statistics.md` describes what is counted and how to read
  it, `docs/configuration.md` §7 lists every key, and
  `examples/config_statistics.yaml` is a complete example.
- Particle weights in the in-run statistics: with `statistics.weights` and
  `weighted: true` on an item, the run also sums a weight per particle, such as a
  volume transport or a mass, read from a fifth column of the seed file. The
  weights are summed exactly as integer multiples of a chosen quantum, so the
  weighted sums are as reproducible as the counts and merge in the same way over
  shards, legs and jobs; zero and negative weights are allowed. Weights that the
  quantum cannot represent are refused before the run starts, a resume with a
  changed weight column is refused, and `kelp.statistics.open_statistics` returns
  the sums in the units of the weights. The documentation also states two limits
  of the statistics: in runs with diffusion, the gross number of crossings of a
  line or a horizon grows as the time step shrinks while net counts do not, so net
  counts are the ones to report; and `statistics.trajectories: {every_nth: N}` on
  a seed file written as a regular grid selects stripes of the grid unless N has
  no common factor with the row length or the seeds are sorted first.
- In-run statistics: endpoint sampling, fixed-point sums, level-set events with
  holds, event-row properties, store format 2 and post-run analysis helpers.
  - Sampled forcing: `statistics.variables` adds forcing scalars to what the run
    reads (for every reader, separate HEALPix scalar stores and the shared-fields
    cache included) without writing them to the trajectory output. Items that
    need forcing quantities at the start or end of a step get `u`, `v`, `w`
    (z-level 3-D runs; positive down) and the listed scalars per particle,
    blended linearly in time between the bracketing records, with vectors
    rotated on rotated meshes, also on 2-D and 3-D NEMO C-grid runs. Runs without
    such items keep format-1 stores and their outputs byte for byte.
  - Fixed-point quantities (`statistics.quantities`, `statistics.beyond_max:
    refuse | count`), static gridded scalar fields (`statistics.fields`,
    bilinear on lon-lat grids, nearest pixel on HEALPix) and static mean
    velocity references (`statistics.references`, int32 with per-component
    quanta); before the run starts, every accumulator is checked for int64
    headroom over the steps it can add up.
  - Event-row properties (`log_properties`) on `crossings`, `horizon_crossings`
    (which also gains `log: true`) and `field_events`, adding float64
    `prop_<name>` columns interpolated linearly in `frac` between step-start
    and step-end samples.
  - `sums` item: exact fixed-point integer sums and products (`quantities`,
    `products`, `reference` for exact integer eddy velocities `I(u) − I(u_ref)`,
    matched validity across `n` / `invalid` / `beyond` / `outside`, weighted
    twins `n_weight` and `wsum_*`), with `open_statistics` deriving float64
    `mean_*`, `moment_*`, `cov_*` and weighted `wmean_*`, `wmoment_*`, `wcov_*`.
  - `field_events` item: level sets of a static lon-lat field (threshold values
    formed in exact decimal arithmetic so evenly spaced levels share values)
    with in-run `(offset, days)` holds (`hold: side | offset`, `candidate:
    first | any`, `label_per_entry: true`, pending buffer with restart and
    window look-back, capacity stop resumable with a raised `pending_capacity`)
    and named streams (`holds`, plus exploratory hash-sampled `values` and
    `status`).
  - Store format 2 (named row streams, and tables with their own row dimension,
    such as the `pending` table of `field_events`, whose step columns are rebased
    in `jobs` merges), bounded-memory row merging in
    `utils/concat_statistics.py` (`--chunk-rows`), and
    `kelp.statistics.analysis` helpers (`field_intervals`, `dt_crossings`,
    `excursions`, `survival`, `eke`, `compare_statistics`).
- In-run statistics: labelled regions (`regions`), fixed-point moments at listed
  ages (`age_moments`), particle groups (`statistics.groups`, `by: group`) and
  two-pass runs.
  - `regions` item: entries by release, step-end exits and step-end entries for
    `(layer, label)` regions decided from the step pair alone, with
    `source_labels` (on the same or another grid), `entries`,
    `first_entries` (optional competency window `first_entry_ages_days`),
    `exits`, `stays` (`duration_bins`, binned at exit), `*_outside` arrays and
    weighted twins; always-recorded `(particle, layer)` open-stay state and
    end-of-store table (plus derived `open_stays` on `open_statistics`),
    optional `(particle, region)` per-particle summary table (`per_particle:
    true`, 50 B per particle and region) and optional unnamed row stream
    (`log: true`, `log_properties`, 63 B + 8 B per property), with all five
    `*_n` step columns rebased where `>= 0` in `jobs` merges.
  - `age_moments` item: once-per-age (`ages_days` or `age_bins`, up to 4,096
    whole distinct steps) fixed-point sums and weighted twins for
    `displacement` (followed across the antimeridian; defaults `dx`, `dy`
    quantum 100 m, max 5e7 m), `across` / `along` lon-lat
    fields (selecting release entry `k0`, `by: field_index`), `velocity` (plain
    or integer-difference eddy velocity against `reference`, release velocity
    sampled at the start of each particle's release step with int32 sentinels)
    and `davis` velocity–displacement cross-products, with the counts of the
    particles left out (`no_cohort`, `no_field`, `ended`), per block
    `n`/`invalid`/`beyond`, and derived single-quantity `mean_*` / `wmean_*` on
    `open_statistics`.
  - Particle groups (`statistics.groups: {file, var}`, `by: group` on every
    dense item, including `snapshots` `outside` and `ended` so row sums hold
    per group): read again at every start for the job's particle range (never
    checkpointed) and verified against the file's SHA-256 provenance, the
    settings that determine the trajectories (`trajectory_key`), the particle
    count of each job, the clock origin and the release fingerprint (with a
    warning on a different `kelp_version` or missing attributes); second-pass
    trajectories are bit-for-bit identical to the first pass.
  - Post-run `kelp.statistics.analysis` helpers: `first_stay_survival`
    (Kaplan–Meier with open/beached/outside censoring), `stays` (with optional
    `min_days`), `transit_times` (`which="last" | "first"`), `connectivity`
    (`kind="first_entry" | "time" | "at_age"`), `dispersion`, `diffusivity`
    (uneven ages, unclipped, optional `plateau_days`), `davis_diffusivity`,
    `velocity_autocovariance` (with integral time scales to first zero
    crossing) and `write_groups` (writing the two-pass groups NetCDF file from
    any single, shard-merged or jobs-merged store); `compare_statistics`
    ignores `statistics.groups`.
- In-run statistics: per-particle records, a budget by status, hash classes and a
  hash sample of the trajectories.
  - `budget` item: every particle of the run at every sampled step end by its
    status after the beaching hook (`not_released`, `alive`, `beached`,
    `outside`), per window (`by: [window, ...]`, `window` required) and optionally
    by cohort, class and group; the counts of each window add up to the number of
    particles times the sampled step ends, and with `weighted: true` it is a mass
    budget.
  - `along_path` item: one table row per particle with the path length
    (`path_m`, `path_vertical_m`), the extremes of `z`, `u`, `v`, `w`, sampled
    variables and static fields with the instants at which they were met, the
    exposure time in labelled regions with optional first-order decay
    (`exposure_s`), and the contact with a surface layer of fixed depth or with
    the mixed layer (`first_contact_n`, `last_contact_n`, `contact_entries`,
    `steps_in_layer`; in a backward run `first_contact_n` is the last contact of
    the water parcel with the surface layer). Its float64 columns are equal bit
    for bit for any thread count, shard layout and leg cut on one platform.
  - The end record (`statistics.end_record: true`): for every particle the
    standing outcome (still drifting, stranded or out of the domain), its step,
    position and failure reason, and the number of resuspensions, as columns of
    the `_set` table; its `end_status` is a ready group value for a second pass
    split by fate.
  - Positions at ages (`per_particle: true` on `snapshots`): the position and
    state of every particle at each listed age, the release columns of the
    `_set` table, the seed lattice (`statistics.seed_grid`) and the post-run
    helpers `positions_at_age`, `connectivity(..., kind="at_age", age_days=...,
    sources=..., destinations=...)` for sources and destinations chosen after the
    run, and `ftle` / `ftle_from_positions` (the finite-time Lyapunov exponent on
    the seed lattice, NaN where it is undefined).
  - Hash classes (`statistics.classes: {count, seed}`, `by: class` on every dense
    item): every particle in one of 2 to 64 classes chosen by a hash of its
    global index, its job and a seed, independent of the shard layout; the
    helper `class_spread` gives the standard error of a total, or the jackknife
    standard error of a ratio, from the spread between the classes.
  - `trajectories: {sample: p, seed: s}`: a deterministic hash sample of the
    trajectories that does not depend on the order of the seed file (no stripes
    on gridded seeds); `utils/concat_trajectories.py` merges sampled shards.
  - `bin_table` bins any per-particle column after the run by cohort, class,
    group or another integer column; `compare_statistics` compares `classes`;
    a `jobs` merge rebases the integer step columns of the new tables where they
    are ≥ 0.
- **Derived band labels under `statistics.labels`**:
  - `derived: {field, band_km, combine ("side"|"label"|"2*label+side"),
    entry_labels (optional)}` evaluates per-particle band/side labels on the fly
    from a static signed `statistics.fields` entry with zero resident label map
    memory. Accepted by `counts` (out-of-band skipped), `snapshots` and
    `failures` (eligible unmatched `-1` observations placed in `outside`, plus
    `outside_weight` when `weighted: true`), `regions`, and `along_path`
    (`exposure.labels`); refused by `sums`, `field_events`,
    `horizon_crossings`, `cohorts.release_label` and chained derived labels.
- **Particle pairs and their separation (`statistics.pairs`, `pair_separation`)**:
  - `statistics.pairs: {max_cluster: m}` (2 to 8, default 2) forms clusters from a
    sixth seed column, `lon lat depth release_sec weight cluster` (0 = unpaired),
    inside each pulse of a pulsed release; every two members of a cluster are a
    pair. Clusters with one member or more than `max_cluster` members, members with
    different release steps, cohorts or groups, and shards not cut with
    `utils/split_seeds.py --keep-pairs` are refused at start (and by `kelp info`
    when the seed file exists). The pair list is formed at every start and never
    checkpointed; the compatibility record holds its digest. Without the key a
    sixth column is ignored.
  - The item `pair_separation` follows the great-circle separation of every pair
    (on the sphere of 111 120 m per degree, the tracker's metric; a 6371 km sphere
    gives 0.067 % larger separations) at every step while both members are alive;
    a pair closes for good when a member stops being alive, with the cause
    `outside`, `expired` (with `time.max_age_days`) or `beached`, in that order of
    precedence. At listed ages it keeps a separation histogram and fixed-point
    moments (`n`, `sum_d`, `sum_d__d`, `sum_dx__dx`, `sum_dy__dy`, `sum_dx__dy`,
    quantity `separation`); with `scales_km` the first crossings of separation
    scales (`reached`, `completed`, `sum_tau` in whole seconds, an optional
    exit-time histogram and one row per passage with `log: true`); and an
    end-of-store pair table. `by` takes `cohort` and `group`.
  - `kelp.statistics.analysis.relative_dispersion`, `fsle` (the mean exit time
    and the mean inverse exit time estimators, with the censored counts) and
    `exit_times`; `compare_statistics` compares `pairs`.
  - `utils/split_seeds.py --keep-pairs` moves the cuts to cluster boundaries and
    records `keep_pairs` in `shards_meta.npz`; `utils/sort_seeds.py --keep-pairs`
    sorts each cluster as one unit.
- **Transports through the faces of a lon-lat grid (`face_transports`)**:
  - The item counts, with a sign, every crossing of the faces of a lon-lat grid of
    `statistics.grids`: `east` (faces on lines of longitude), `north` (faces on
    lines of latitude) and `down` (the edges of a depth-bin definition); +1 toward
    larger longitude, latitude and depth in physical time, also in a backward run.
    Keys `grid` (required; HEALPix grids refused), `faces` (default `[east,
    north]`), `vertical` (`{depth_bins: name}` or `{variable: name, edges: [...]}`
    for an axis of a sampled scalar; `down` needs `vertical.depth_bins`), `window`,
    `weighted`, `by` from `window`, `cohort`, `class`, `group`. Refused in a 2-D run
    with `down` or `vertical.depth_bins`, and next to a periodic window.
  - The steps of the line crossings are walked from cell to cell through the grid
    lines between the edge counts of their two ends, so for every cell the inflow
    minus the outflow equals the step ends minus the step starts in it, exactly in
    integers. Crossings without a face (outside the grid or the vertical axis, or
    with a `by` key of −1) go to the unsigned `outside` on the dim `face`. With
    weights the twins `east_weight`, `north_weight`, `down_weight` and
    `outside_weight` hold the weight sums. The arrays add in every merge; the item
    keeps no per-particle state. `kelp info` and the run summary name the grid, the
    vertical axis, the faces and the bins per family.
  - `kelp.statistics.analysis.face_divergence`, `barotropic_streamfunction` (on the
    grid corners, eastward transport `−∂ψ/∂y`, zero at the first corner, with a
    `residual` that marks the open stream tubes) and `overturning_streamfunction`
    (zero at the first vertical edge), in exact integer arithmetic and never divided
    by a time.
- **The first line reached (`first_of_set` on `crossings`)**: per particle the first
  crossing of any of the item's lines, as the table columns `first_hit_line`,
  `first_hit_g`, `first_hit_frac` and `first_hit_direction` (−1, −1, NaN and −1 for
  no hit; 21 bytes per particle, checkpointed) and the dense `first_hit` with
  `first_hit_outside` and their weight twins; with seeds weighted by transport, the
  transport from the release section to each final section. Jobs merges rebase
  `first_hit_g` where it is ≥ 0.
- The hold rows of a `field_events` item can now describe the whole interval of
  each event. With `log_instants: true` every row of a logged hold also carries the
  level crossing that began the interval (its step, fraction, position and the
  `log_properties` there), the position and properties at the decision, and
  `max_offset`, the largest distance from the level in field units reached between the
  crossing and the decision. The pending table at the store's end gains the crossing
  and the largest offset so far, and jobs merges rebase the crossing step like the
  other step columns. The key keeps 48 bytes per particle, field entry and level, plus
  8 bytes per property, and that state is written to every restart.
- `change_sums` on a `field_events` item sums, for every confirmed event that is
  counted, the change of each `log_properties` name (and of depth in a 3-D run) between
  the level crossing of its interval and its decision. The sums are fixed-point
  integers from the two rounded ends, so they are exact and add up along a track; the
  bound of each change is `statistics.quantities.change_<p>`, whose quantum follows
  that of the property. The arrays `change_n`, `change_invalid`, `change_beyond`,
  `change_sum_<p>` and their products are binned at the pass by `change_sums.by`, and
  `open_statistics` adds the mean changes and their covariances. The events of holds
  that log nothing are included, so a run can count these changes without writing
  rows.
- A third hold rule, `hold: home`, decides as `hold: side` but counts only the events
  that change the side a particle calls home. Home is the side of the particle's first
  finite field value and is never reset; every counted event moves it to the other
  side, and the events that do not change it go to the new arrays `returned` and
  `returned_outside`. A home hold beside a side hold of the same offset and duration
  therefore gives both definitions in one run, and the rows of the `holds` stream carry
  the column `home_change`, which marks the counted events.
- A new item, `field_excursions`, counts every interval a particle spends on one side
  of a level of a static field in a histogram of its duration (`duration_edges_days`)
  and of the largest of the configured `offsets` it passed, by how the interval began
  and ended (a level crossing, a gap in the field, a stranding, an exit from the domain
  or expiry). Among its keys, `release_side` separates the excursions away from the
  side where a particle was released and `label` takes the label at the start of each
  interval. The item gives for every particle what
  `kelp.statistics.analysis.excursions` reconstructs from a sampled stream; intervals
  still open at the store's end are not counted, and their number is printed in the
  item's line of the run log.
- `statistics.derived` defines scalars computed from sampled variables. The one formula
  so far, `sigma2_teos10`, gives the TEOS-10 potential density anomaly referenced to
  2000 dbar from potential temperature and practical salinity, using the 75-term
  polynomial of Roquet et al. (2015) transcribed from the GSW-C library with Reference
  Salinity in place of Absolute Salinity. The neglected anomaly shifts sigma2 by up to
  about 0.007 kg m-3 in the Southern Ocean, and the same equation of state is used for
  every model, so the surfaces differ slightly from a model's own. Potential
  temperature is accepted in kelvin or degrees Celsius according to its `units`
  attribute, and any other unit is refused before the run starts; salinity is read as
  practical salinity, and absolute salinity is not detected. A derived name can be used
  wherever a variable of `statistics.variables` can, as a row property, in `sums`, in
  `change_sums`, as an `along_path` extremum or as the vertical axis of
  `face_transports`, and `kelp info` prints its definition.
- A `sums` item accepts quantities `delta_<name>`, which sum the change of a variable,
  a derived scalar or depth over each step that a particle starts and ends alive, so
  that, for example, the mean diapycnal drift per step follows from
  `delta_sigma2`. The changes are formed from the rounded values at both ends of the
  step and are exact; such an item cannot mix them with plain quantities or use a
  reference velocity, and its recorded rounding term is a sixth of the squared quantum
  instead of a twelfth.
- When a run has one step more than the motion of its particles under
  `time.max_age_days`, that last step moves nothing and closes every pending pass,
  open stay and open interval, so the statistics store holds no open state at its end;
  the documentation now describes this layout, including releases cut by the end of
  the forcing. A `jobs` merge now accepts stores whose maximum ages differ, as long as
  every job sets one, and the trajectory key of a groups file records only whether the
  maximum age is set, so a groups file written from such a merged store serves the
  second pass of every job; legs and shards merges still require the same value.
  Configurations without the new keys write byte-identical stores.
- **The velocity a run reads (`kelp.statistics.sample_velocity`, `FlowSampler`)**:
  the eastward and northward velocity a configured run reads at given points for
  particles released at given offsets, through the run's own reader, time axis,
  clock and refusals, equal bit for bit to the start velocity of the run's step at
  the release step; `FlowSampler.bed_depth` gives the depth a particle is kept above
  (z-level, sigma and NEMO C-grid meshes). Refused without `numerics.dt` or
  `time.start_date`. Neither a run nor `kelp info` imports it.
- **Seeds weighted by transport (`utils/seed_by_transport.py`)**: a YAML job
  (`config`, `section`, `max_piece_km`, `depth_edges` or `thickness`, `release_sec`,
  `max_transport`, `direction`, `output`) writes a five-column seed file along a
  section whose weight is the magnitude of the transport each seed carries
  (m³ s⁻¹), split so that no seed carries more than `max_transport` and clipped to
  the run's bed, from the velocity the run reads; the run that reads it keeps
  `time.n_pulses: 1`. Library: `kelp.statistics.seeding`.
- **Statistics inputs shared per node (`numerics.shared_fields_dir`)**: the node-shared
  snapshot cache (one reader per node, read-only memory maps) now also holds the
  decoded static statistics inputs (labels, fields and references) and the result
  of the startup size probe of `statistics.variables`.
- `kelp info` runs the same overflow-headroom check as the run preflight, so a
  `sums` item whose bound can reach 2⁶³ is refused there and not only when the
  run starts.
- A `field_events` item with several holds must name `hold` in its `by`;
  otherwise it is refused, where before the counts of the holds were summed
  without notice.
- The memory estimate of a resumed leg no longer counts the base generation of
  the statistics store twice.

### Added — runs longer than one job

- **Resumable runs and wall-clock budget (`kelp run --resume --max-wall`)**:
  - `numerics.resume` (`never` | `auto`) and `numerics.max_wall_minutes` (CLI
    `--resume` and `--max-wall <N>m|<N>h|<N>`) enable resume mode for
    single-realization runs: checkpoints go only to one standalone restart file,
    the trajectory store is reopened in place (records past the checkpoint, left
    by a kill, are truncated: in place for Zarr, by a one-time copy in the same
    directory for NetCDF), and the statistics store continues in place from the
    checkpoint's base generation (retired only after the job's final restart).
  - `kelp run` measures its wall budget from the moment it starts and stops
    cleanly at a step boundary when `elapsed + margin > budget` (`margin = max(last
    20 steps) + 1.5 × C + R + 10 s`, with `C` the longest checkpoint duration or
    `max(60 s, 0.05 × budget)` and `R` the longest background read duration or
    `0 s`), or on `SIGTERM`, writing a complete checkpoint and exiting with code
    `75` (`0` on completion; with `--resume`, a further submission of a finished
    run prints one line and exits `0` without reading the mesh or the forcing).
    `kelp info --resume` prints the checkpoint state, `stop_every` when set, and
    the remaining steps.
  - `numerics.stop_every` (CLI `--stop-every N`, an integer ≥ 1) stops each job at
    the first global step `g > start_step` that is a multiple of `N` (complete
    standalone checkpoint, exit `75`), so all shards of a run stop together and
    keep `shared_fields_dir` aligned across legs. It enables resume mode on its
    own, without `--max-wall`; next to `--max-wall` the wall budget acts as an
    emergency stop (with a warning when a leg ends off the grid, naming the next
    multiple at which the following job realigns); `SIGTERM` stops at once also
    without `--max-wall`; the natural end and `checkpoint_freq` are unchanged. The
    key is operational: it may change between jobs and is left out of the run
    record and of the statistics compatibility record.
  - A resumed job refuses a changed run-defining key (mesh, inputs, `dt`,
    `n_steps`, kelp version) through the run record `kelp_run_record` stored in
    the restart and the trajectory store; the result is bit for bit that of one
    uninterrupted run (`docs/running.md`, "Resumable runs").
- **Background read-ahead (`numerics.prefetch_background`)**:
  - `false`/`0` (default), `true`/`1` (one record or prefetch window ahead) or
    `2` (two ahead) overlaps the reads of velocities and sampled scalars
    (including resident `statistics.variables`) with the tracking steps, bit for
    bit. Each additional record read ahead holds one extra resident snapshot
    (each window contributes up to `prefetch_size` records). The run logs the
    effective depth at startup. Periodic NetCDF trajectory appends and checkpoints
    wait for reads in flight unless the input dataset is recognized as free of
    HDF5. The read-ahead stays active under `--max-wall` (read durations enter the
    stop margin), falls back to synchronous reads under Numba's `workqueue`
    threading layer, and drops from depth `2` to `1` with a warning if an active
    `shared_fields_dir` snapshot cache fails at run time.

### Added — release dates, maximum age and float32 output

- A maximum particle age, `time.max_age_days`, and a new particle status,
  expired (code 5). Each particle moves for the given number of days after its
  own release, which must be a whole number of time steps, and then stops for
  good. A particle released at step r with a maximum age of N steps moves in the
  steps r to r + N − 1 and is marked expired at the start of step r + N, so a
  stranding or an exit in its last step of motion is still recorded as such. A
  stranded particle expires too, unless resuspension is switched off. The first
  record after the expiry shows the particle at its final position with status
  5, and later records hold missing values, as for a particle not yet released.
  The output then carries the attributes `max_age_days` and `max_age_steps` and
  the status flag `5 expired`, restarts store the number of steps, and a resume
  under another maximum age or time step is refused. The in-run statistics treat
  expired as an end state of its own: `failures` gains the transitions
  `alive_to_expired` and `beached_to_expired`, `snapshots` and `age_moments` an
  `expired` end state, `field_events` and `regions` an `expired` cause, `budget`
  an `expired` status and the end record the end status 3, and the analysis
  helpers report stays and intervals ended by expiry as censored
  (`censored_expired` in `first_stay_survival`). The integrators skip expired
  particles, but in this version they keep their rows in memory and in the
  output. `kelp info` prints the age in days and steps.
- Release at calendar dates, `time.release_dates`: the seed set is released once
  at each listed date on the calendar of the dataset, one pulse per date, in
  place of a fixed pulse interval. Every date must lie a whole number of steps
  after the start of the run and inside it; a date off the step grid is refused
  before any output, with the two nearest valid instants in the message. The
  dates are written to the output attribute `release_dates`, each particle's
  `release_time` is its date, and `kelp info` prints the pulse table with the
  release step of each date and, with a maximum age, the last step in which its
  particles move.
  Runs without the two keys are unchanged, bit for bit, and so are their
  statistics stores and compatibility records.
- **Trajectory output in float32 (`numerics.output_float32`)**: `true` writes `lon`,
  `lat`, `z`, the velocities and the sampled fields of the trajectory file as
  float32 (half the bytes; rounding bounds 0.85 m in longitude beyond ±128°, 0.42 m
  in latitude beyond ±64°, 0.24 mm in depth at 4–8 km), with the global attribute
  `output_float32 = 1`; `time`, the release variables, the restart block, the
  standalone restart and the statistics store stay float64 and the run computes in
  float64. Default `false` (files unchanged). A resumed run cannot change the key
  between jobs, and `utils/concat_trajectories.py` refuses shards of different
  precisions.

### Added — HEALPix: separate stores and the vertical velocity from continuity

- The HEALPix reader takes v, w and the sampled scalars from separate stores.
  `data.ncinput` is then the store of u, `data.ncinput_v` and `data.ncinput_w`
  each name the single store that holds v or w, and the new key
  `data.ncinput_scalars` names one or more stores that are searched for the
  variables of `mode.sample_vars` and for the beaching dry mask. Every separate
  store must have the time axis, the grid and the cells of the main store, and
  only the variables the run reads are joined. A vertical dimension whose name
  is already used with another length is renamed, so that the check against the
  interface table applies to it as to any other, and a joined variable without
  data at a record the run reaches stops the run at that record instead of being
  read as zero. `kelp info` names the store each variable comes from, and
  `mesh.meshpath` may point at a store without v, whose wet mask then comes from
  u alone. Until now `ncinput_v` and `ncinput_w` were refused for HEALPix; runs
  that do not set these keys are unchanged.
- `utils/reconstruct_w_healpix.py` reconstructs the vertical velocity from
  continuity for HEALPix stores that carry the layer velocities and the
  sea-surface height but no vertical velocity, such as ICON in the DestinE
  stores. Starting from the tendency of the sea-surface height, it integrates the
  divergence of the layer velocities from the surface down, on finite volumes
  formed by the pixels themselves, with the velocities reconstructed linearly to
  the pixel edges; an optional conservative filter smooths the divergence, the
  ring of coastal pixels is refilled from the open water, and w is set to zero at
  the bed of each column. The result is written positive up into a Zarr store in
  the DestinE layout, on the time axis of the source, and a 3-D run reads it
  through `data.ncinput_w`. The tool works one record at a time, marks each
  record once it is written and continues from there when it is run again, so
  several jobs can share a long period. The method was calibrated against the
  vertical velocity stored by IFS-NEMO and IFS-FESOM, with all validation data in
  the DestinE HEALPix format, and for ICON on the DestinE nside-1024 stores a
  filter width of 13 km (`filter_sigma_km: 13`) was found to be needed. That
  width applies to those stores only; the filtered field holds no vertical
  motion on scales below about 13 km, matches the stored fields less well below
  about 2000 m on steep slopes, and has w = 0 imposed at the bed, and another
  resolution or product needs its own calibration. `docs/w_reconstruction.md` §6
  describes the method, the calibration and these limits.

### Changed

- Faster statistics and HEALPix 3-D reads, with bit-identical output:
  multi-layer `counts` accumulate their layers in parallel without per-layer
  index arrays; large `counts` and `sums` targets are filled by parallel
  bucketed kernels; `sums` samples its forcing scalars in one batch per step;
  `field_events` shares one field view per step and scans its pending buffer in
  parallel; lon-lat cell, depth-bin and HEALPix pixel lookups run in parallel
  from 2,048 inputs. HEALPix 3-D reads of local Zarr v2 stores decode the needed
  chunks directly and in parallel when the store is C-ordered floating point
  with no filters and no CF transforms, one record (when there is a time axis)
  and one level per chunk, a positive cell chunk width and a non-null fill
  value; other stores (null fill value, filters, several records or levels per
  chunk, CF transforms, NetCDF, kerchunk or Zarr v3) are read level by level over
  runs of contiguous cell chunks when their chunk layout is known, and as one
  bounding cell slice otherwise.
- A pulsed release (`time.n_pulses > 1`, or more than one release date) is now
  refused whenever the seed file carries a shard header or
  `data.particle_offset` is set, also for the first shard with offset 0, which
  used to run. A shard of a pulsed release is not a block of the full release,
  so its random draws were keyed differently from those of the unsharded run.
  Pulsed releases are run unsharded.

### Fixed

- The leg driver of the campaign template (skill `kelp-experiment`) moved the
  records of time-mean output to the centres of their averaging windows only
  when `data.time_averaging: mean` was written in the configuration, so a chain
  on FESOM2 or HEALPix output that left the key unset (`mean` is the default
  there) placed each record at the end of its window, half a window later than
  `kelp run` does; the template now resolves the default of the mesh type
  exactly as `kelp run` does.

## [1.2.0] - 2026-11-22

### Added — NEMO exact C-grid path (`mesh.nemo_grid: cgrid`)

- NEMO output is tracked on the model's own Arakawa C-grid with the flux scheme
  of Delandmeter and van Sebille (2019): nodes are the F-points, elements the
  wet T-cells, u/v stay on the cell faces, so no flow crosses a closed face and
  the model's discrete continuity is reproduced. `numerics.uv_interp` becomes
  `nemo_cgrid` by itself; naming another interpolator is refused. 2-D and 3-D
  (z-levels with partial bottom cells; the vertical position is a fractional
  level coordinate; W is computed from continuity and equals the model's W on
  ORCA05). Land is zero velocity inside one ring of dry cells; particles on land
  are not handled in the code.
- Layouts: regional boxes, and global ORCA with the east-west seam and a T- or
  F-point-pivot north fold, with or without halos (ORCA05, ORCA1, ORCA2,
  ORCA025, eORCA), read from the coordinates; crops get open absorbing edges.
  `mesh.rotation` works with the C-grid path.
- Inputs: `mesh_mask.nc` or `domain_cfg.nc`; a file, glob or list per grid
  (`data.ncinput`, new `ncinput_u`, `ncinput_v`; `ncinput_w` is refused: W comes from continuity); XIOS calendar
  spellings (`360d`, ...). New `mesh.nemo_partial_cells: shrunk | porous`.
  `mode.sample_vars` return the T-cell value, and NaN at or below the floor of
  the column. A 2-D run on a 3-D `mesh_mask` or `domain_cfg` uses the surface
  faces only and gives the same trajectories as with the 2-D form of the file.
- Refused at startup: s-coordinates, ice-shelf cavities, non-T `sample_vars`,
  rk45, PCHIP, em/m1 diffusion, diffusion in 3-D, beaching, `elem_search: walk`
  in 3-D. z*/vvl output warns and uses the fixed reference thicknesses.
- Docs: `docs/nemo.md`, `docs/velocity_interpolation.md` section 8, the
  `examples/config_nemo*.yaml` templates and the `kelp-nemo` skill.
- `utils/fetch_nemo_test_data.py` builds the data directory of the data-gated
  NEMO tests (`KELP_TEST_NEMO_DATA`) from public ORCA05, eORCA025 and ORCA2
  sources.
- The C-grid path was implemented by Willi Rath (@willirath) and contributed
  in #6.

### Added — record-time options for every reader

- The keys `data.time_stamp`, `data.time_window` and `data.time_offset`,
  introduced for the FESOM 1.4 reader in 1.1.0, now work for every mesh type.
  They say where each record's time stamp sits in its averaging window:
  `time_stamp` is `start`, `centre` or `end` (or `instant` for snapshots),
  `time_window` is `calendar_day`, `calendar_month`, `calendar_year` or a fixed
  duration such as `"5 d"`, and the optional `time_offset` first shifts the raw
  stamps by a fixed amount such as `"+45 min"`. They are meant for output that
  is not stamped at the end of its window, which `data.time_averaging: mean`
  assumes. A store written from GRIB with the reference time, for example,
  stamps a daily mean at 00:00 of its own day; with `time_stamp: start` and
  `time_window: calendar_day` that record sits at 12:00 of its day.
- For every reader other than FESOM 1.4 the keys take the place of
  `data.time_averaging`. The time axis of the opened dataset, with all its files
  joined, is resolved once when it is opened: each record is placed at the
  exact centre of its window for a mean, calendar months of different lengths
  included, or at its shifted stamp for a snapshot, and no midpoint shift
  follows. `time.start_date` is matched against these resolved times, so a
  discrete-mode start on daily means names 12:00, and monthly means need
  `numerics.temporal_interp: true`. `docs/healpix.md` §2 explains how to tell
  which convention a HEALPix store follows.
- Such a run is refused, with a message that names the record and the fix, when
  a stamp does not fit the declared convention (for example a stamp off the day
  boundary with `calendar_day`), when a record is missing, when
  `data.time_averaging` is set next to the keys, when `data.time_offset` is
  given without the other two, when the time axis carries no calendar dates,
  and, under `time.on_exhausted: cycle`, when snapshots (`time_stamp: instant`)
  come on a `calendar_month` or `calendar_year` cadence, since a snapshot
  carries no averaging window and the period after which such records repeat
  is not known, or when a discrete-mode run (`numerics.temporal_interp: false`)
  would cycle means whose averaging windows differ in length.
- `kelp info` prints the resolved first and last instants, and the run summary
  prints the same line.
- Output files of such a run carry `time_averaging = "resolved_from_options"`
  and, as string attributes, each of `time_stamp`, `time_window` and
  `time_offset` that is set; the shard concatenator therefore refuses to merge
  shards run with different options.
- `readers.apply_time_options(ds, config.data, mesh_type)` applies the keys for
  callers that open a dataset with `reader.open_dataset` and pass it to
  `run_single_realization` or `track_particles` themselves. It is meant to be
  applied once: a second call shifts the axis again.

### Changed — HEALPix vertical axes checked against the interface table

- The HEALPix reader now finds the vertical axis of each variable separately,
  and any dimension whose name starts with `level` counts as one, besides the
  names it knew before. A store that keeps the vertical velocity on its own
  `level_w` axis, next to u, v, temperature and salinity on `level`, is
  therefore read in 3-D runs; before, such a run stopped at the first read of
  w.
- In a 3-D run every vertical axis is now checked against the full interface
  table, which is the store's own `level_interfaces_m` or else `mesh.levels`,
  taken before any `mode.max_levels` cut. With K interfaces, w must have
  exactly K entries, and u, v and every scalar read in 3-D (sampled variables
  and the beaching dry mask) must have K−1 entries, or K entries whose last
  level holds no data at the tracked columns; velocities located on the
  interfaces are not supported. A configuration that does not fit, for example
  a `mesh.levels` that lists the layer mid-depths in place of the interface
  depths, is refused, and the message gives the lengths found and the table
  they were checked against. The
  checks of u, v and w are made at the first record, before any output file
  exists, and `kelp info` refuses the same configurations; sampled scalars and
  the dry mask are checked in the probes a run makes before it writes, and
  every later record is checked when it is read. Runs on stores whose axes
  already fit their table, including padded stores with u, v and w on one
  `level` axis whose last level is empty for u and v, give the same
  trajectories as before.
- `utils/extract_healpix_region.py`, now version 1.1, applies the same rule.
  It takes the source's own interface table when the store carries one and
  `source.levels` otherwise, refuses a `source.levels` that differs from the
  store's table, and writes the table into the extract in both cases. Before
  anything is cut, every vertical axis is checked against the full table, and
  the last level of a layer variable, which a cut drops, must be empty at the
  exported cells in every exported record. With a table,
  `region.max_levels: M` keeps M interfaces: w keeps M entries and the layer
  variables M−1, and when w shared its axis with them, its axis is renamed to
  `level_w` (or `level_w_1`, and so on, when that name is taken). When the cut
  keeps fewer interfaces than the source has and the source has no bathymetry
  variable, the extract carries `deptho`, the sea floor computed from the
  uncut source, so that a run on the extract has the same bed as
  `mode.max_levels: M` on the whole store. The new key `source.var_w` names a
  vertical velocity whose name the extractor does not know.
  `region.max_levels: 1` stays a surface extract for 2-D runs and no longer
  writes a one-level table; a 3-D extract needs at least two interfaces. A 2-D
  run that picks `mode.sigma_layer: M−1` on a region extracted again with a
  table finds that index out of range, because the layer variables now have
  M−1 entries.
- A 3-D extract that the earlier extractor cut with `region.max_levels`
  carries the attribute `tool = "extract_healpix_region v1.0"` and kept M
  entries on every vertical axis, so its layer variables hold one layer below
  the deepest interface of its table. Such an extract still runs exactly as
  before, without that layer, and a warning names the variables and the unused
  layer, and says when the sea floor is placed no deeper than the deepest
  interface. To use that layer and the true bed, extract the region again from
  the whole store with the current extractor and a `region.max_levels` at
  least one larger than the size of the old extract's table. The same layout
  in a store without this attribute is refused.

### Changed

- A run that does not set the keys is unchanged: the same trajectories, sampled
  values and output attributes. The warning printed when `data.time_averaging`
  is left unset on FESOM2 or HEALPix data adds one sentence pointing to the keys
  for stamps that are not the window end.
- Setting one of the keys with another reader than FESOM 1.4 used to raise a
  `TypeError`; the new refusals are `ValueError`s.
- A FESOM 1.4 run with any of the keys now also writes the keys it sets as
  output attributes; its `time_averaging` attribute stays
  `"resolved_by_reader"`.
- The chain-driver template of the `kelp-experiment` skill opens the data
  through `readers._open_run_dataset`, as `run_tracking` does, and applies its
  own midpoint shift only when the record times were not resolved at the open.
  A segment of a run with the keys writes the same time attributes as
  `run_tracking`; a segment without them writes what it wrote before. A leg
  driver copied from the 1.1.0 template opens the data itself and does not
  apply the keys, which 1.1.0 refused outside FESOM 1.4 and which are now
  accepted: copy the new driver before using the keys in a chain.
- `README.md` and `CITATION.cff` ask users to cite the article that describes
  KELP (arXiv:2611.18528, https://doi.org/10.48550/arXiv.2611.18528);
  `CITATION.cff` gives it as `preferred-citation`.
- A run with `temporal_interp: true` and the RK2, RK4 or RK45 integrator is
  refused when it starts unless every record it reaches is a whole number of
  time steps from its start. A time-interpolated
  RK step takes the velocity at its start and at the next record, so its end
  has to fall on that record; until now a step that crossed a record was taken
  with the velocity of its start and a warning. The
  message names time steps that fit: for hourly records 1800, 1200, 900, 720 or
  600 s; for monthly means stamped at the centres of their windows, which lie
  29.5 to 31 days apart, any divisor of half a day, so a daily step is refused
  there. The Euler integrator, which has a single stage, and the discrete mode
  are not affected.
- Under `time.on_exhausted: cycle`, means whose averaging windows are known now
  repeat after the sum of their windows. The windows are known when
  `data.time_stamp` is set with `data.time_window: calendar_month` or
  `calendar_year`, and for FESOM 1.4 output from the files' time bounds or
  output schedule. Twelve monthly means of a common year therefore repeat after
  365 days, and the interval from the last December to the first January of the
  next pass is 31 days; the earlier rule, the span from the first to the last
  record plus the last interval, gave 364.5 days. A cycled FESOM 1.4 run on
  monthly means changes accordingly. When the windows differ in length, the
  cycle needs `numerics.temporal_interp: true` and is refused in discrete mode
  when the run starts. Snapshots on a monthly or yearly cadence under `cycle`
  are now refused for FESOM 1.4 as well. Records whose windows are not known
  keep the earlier rule, which is exact for equally spaced records; when they
  are irregularly spaced, the run warns once. The output attribute
  `forcing_cycle_period` records the period used.

### Fixed

- With a time step that is not a whole number of seconds, rounding in the run
  clock could make an RK2 or RK4 step that should end exactly on a record end
  slightly before or after it, and that step was then not interpolated in
  time. A step that reaches a record to within 10⁻⁵ of
  the time step now ends exactly on it, and the run clock is set to the record,
  so the rounding error never builds up beyond one interval between records,
  however long the run. Runs whose time step is a whole number of seconds, on
  records stamped at whole seconds, are unchanged.

## [1.1.0] - 2026-11-16

### Added — horizontal velocity linear in depth (`mode.uv_vertical`)

- New option `mode.uv_vertical`: `layer` (default, unchanged — the horizontal
  velocity is constant within each layer) or `linear` — linear in depth between
  the layer centres, the value of the first centre above it and of each column's
  last wet centre below it, never extrapolated; a partial bottom layer is never
  read, and every vertex of the interpolation stencil is read in its own column
  (`docs/vertical/uv_in_depth.md` §2.1; a vertex whose bed lies above the particle is a
  wall: next section). For 3-D z-level runs with node-layout u/v (FESOM2
  `unod`/`vnod`, the HEALPix dual geometry), `numerics.uv_interp: barycentric`
  and `euler`, `rk2` or `rk4`, steady, linearly interpolated or PCHIP in time
  (each stored value is blended in time first, then read in depth). Refused before
  the output file is written: 2-D runs, other u/v interpolators, `rk45` (FESOM2
  element-layout u/v and FESOM-C sigma meshes: the next sections).
- Each record a run reads with the option is checked once, when the run stores
  it: a non-finite `u` or `v` above a column's last usable layer centre stops the
  run with the node, the layer and the record named; the interpolators and the
  step functions do not check again. The HEALPix reader also checks the raw record
  before it zeroes missing values (so a drifting surface mask is refused, not
  zeroed; a HEALPix record is therefore scanned twice); a mesh loaded with the option declares where each column's u data end
  (`mesh.metadata["uv_data_last"]`, one extra pass over u's first record), and a
  run with the option on a mesh loaded without it is refused at its first record.
- Output files of runs with the option carry the global attribute
  `uv_vertical = "linear"` — the proof the option was on (a misspelled key is
  ignored silently, like every unknown key). Runs without it are bit for bit
  unchanged and carry no new attribute.
- The rule cannot change inside one trajectory: `load_restart` returns the rule
  a checkpoint was written with (`uv_vertical`, `None` = `layer`;
  `write_restart_file` takes `uv_vertical=`), `tracking._validate_restart_uv_vertical`
  refuses a resume under the other rule (the resume recipe calls it next to the
  frame check).
- Engine: `VelocityField.uv_vertical` (`"layer"`, `"layer_linear"`, `"level"`)
  records where u/v sit in the vertical and travels through every time blend and
  the shared snapshot cache; the new module `numerics/vertical_uv.py` holds the
  data-point table, the bracket and the record check. Readers may set
  `native_uv_vertical = "level"` (u/v on the levels, always linear in depth) and
  provide a hook `prepare(mesh, ds)`; the FESOM 1.4 reader (next section) uses
  both.
  `prepare` runs at every entry: right after `open_dataset` (before any output
  file exists) and again at the entry of each realization, after the
  `max_levels` cut — 1 + R calls for R realizations, one per direct
  `run_single_realization` — so mesh facts a dataset declares (`uv_data_last`)
  are always those of the dataset, mesh, levels and reader in use; the engine
  keeps no record of earlier calls. The depth-point table is built from the
  declaration's values at first use and kept while the levels, the bed and the
  declaration are the same arrays: assign a new array to change one (a write
  into an array in place is not seen).
- The cost of the option is measured by
  `benchmarks/single_node/depth_linear_cost.py` (128 threads, 1e5 particles,
  with the walls at depth of the next section): +10 % per fused 3-D node RK2
  step with a linear time blend, no measurable cost with PCHIP; element
  `leastsq`: +6 % per fused 3-D Euler step, +3 % per unfused 3-D RK2 step,
  no measurable cost with PCHIP.

### Added — depth-linear u/v on FESOM2 element layout; walls at depth

- `mode.uv_vertical: linear` works on FESOM2 element-layout u/v (`u`/`v` on
  the triangles) with `numerics.uv_interp` `leastsq` (the default),
  `edge_leastsq` (either `edge_leastsq_bc`) or `barycentric`, and `euler`,
  `rk2` or `rk4`, steady, linearly interpolated or PCHIP in time, with
  `elem_search: walk`, the split uniform and Az kicks, prefetch windows, the
  shared snapshot cache, checkpoints and restarts, multi-realization runs and
  `max_levels`. Each element is read linearly in depth between its own layer
  centres, down to its own last wet layer (`docs/vertical/uv_in_depth.md` §2.1). The fused
  3-D Euler kernel has a depth-linear twin (bit for bit the unfused step);
  RK2 and RK4 on element data run unfused, as in layer mode.
- **Walls at depth, for nodes too** — a change of the node-layout rule of the
  previous section, which is in no release yet: a member of the
  interpolation stencil (a vertex, or an element) whose bed lies above the
  particle is a wall, like the coast. It is left out of the barycentric sum
  (the weights of the wet vertices renormalised, a negative one — a particle
  just outside an edge — counted as zero) or of the `leastsq` fit; for
  `edge_leastsq` its edge is a boundary edge with the `edge_leastsq_bc` ghost;
  for element `barycentric` it is left out of each vertex mean. Not a zero
  velocity, which would brake every particle along the wall, and no longer the
  shallow vertex's bottom value read below its bed (the earlier node rule),
  which could speed a particle up. When the wet members cannot support the
  interpolator, their area-weighted mean (`leastsq`, `edge_leastsq`) or the
  equal-weight mean of the remaining vertices (`barycentric`, when their
  weights vanish); when none is wet, the containing element (node layout: the
  vertex with the largest bed) at its last usable point. With every member wet
  the result is the layer interpolator's arithmetic. The velocity jumps where
  a particle crosses the depth of a neighbour's bed, and near the bed the two
  modes differ by more than the vertical interpolation: layer mode reads a
  shallow neighbour's stored zeros, linear mode leaves that neighbour out.
- Element bottoms: the FESOM2 reader reads `nlevels`, `zbar_e_bottom` and
  `ulevels` from the mesh diagnostic (NetCDF or Zarr) when present and
  declares each element's bed and last wet layer in `mesh.metadata`
  (`elem_bed`, `uv_data_last_elem`; `elem_ulevels`). A level variable the
  reader uses (`zbar_e_bottom`, else `nlevels`; and `ulevels`) that is not one
  finite value per element, or holds levels outside `1..K`, refuses the mesh at
  load, in layer runs too, naming the file and the fix.
  `utils/extract_fesom_region.py` keeps `nlevels`, `ulevels`, `zbar_e_bottom`
  and `nlevels_nod2D` in the subset mesh when the source has them; a subset
  written before must be extracted again to use the option on element data.
- Refused before the output file exists, naming the mesh file: element data on
  a mesh without element bottoms (a diagnostic with neither `nlevels` nor
  `zbar_e_bottom`, an ASCII mesh directory, an older subset), meshes with
  ice-shelf cavities (`ulevels > 1` anywhere; not supported yet), and an
  interpolator outside the table (node layout: `barycentric`; element layout:
  `leastsq`, `edge_leastsq`, `barycentric`). Each element record a run reads is
  checked like a node record: a non-finite `u` or `v` at a usable layer refuses
  the run, naming the element, the layer and the record. Runs without the
  option are bit for bit unchanged.
- Engine: `VelocityField(uv_vertical="layer_linear")` accepts element layout;
  `numerics.vertical_uv.depth_points(mesh, placement, layout)` builds one table
  per placement and layout, with the physical bed of every column
  (`DepthPoints.bed`, the wet test `uv_wet`). Analytic tests through the public
  run path (`tests/test_depth_linear_analytic.py`, with a mutation pass): a
  depth-constant field gives the layer answer, a field linear in depth is
  exact, a smooth profile converges at second order in the layer thickness
  (layer mode at first), and a flow along a trench keeps its speed at the
  trench walls.

### Added — depth-linear u/v on FESOM-C sigma meshes

- `mode.uv_vertical: linear` works on FESOM-C sigma meshes (`mesh.type:
  fesomc`): element u/v (`u`/`v`) with `leastsq`, `edge_leastsq` or
  `barycentric`, node u/v with `barycentric`; `euler`, `rk2` or `rk4`, steady,
  linearly interpolated or PCHIP in time, with the same companions as on FESOM2
  (edge walk, kicks, caches, restarts, multi-realization runs, `max_levels`).
  u/v are read linearly in the sigma fraction `s = z / H_p` of the particle's
  column between the sigma layer centres `1 − (σ_k + σ_{k+1}) / 2`, each RK
  stage at the `s` of its own depth and column height; every column is wet to
  the bed (no walls at depth, no element bottoms needed), and every layer of
  every record read must be finite (`docs/vertical/uv_in_depth.md` §2.1). Exact for a field
  linear in `s`; on a sloping bed a field linear in `z` is not claimed. The
  sigma path stays unfused, as in layer mode; runs without the option are bit
  for bit unchanged. Analytic tests through `run_tracking` (the layer answer
  for a depth-constant field, second order in the sigma layer thickness for a
  smooth profile, layer mode first) with sigma mutants in their mutation pass;
  `benchmarks/single_node/depth_linear_cost.py --vertical sigma` measures the
  cost per unfused 3-D RK2 step (128 threads, 1e5 particles): element
  `leastsq` no measurable cost with a linear time blend, +3 % with PCHIP;
  node `barycentric` +3 % and +4 %.

### Added — FESOM 1.4 reader (`mesh.type: fesom14`)

- A reader for FESOM 1.4 output. The mesh comes from a FESOM 1.4 ASCII mesh
  directory (`nod2d.out`, `elem2d.out`, `nod3d.out`, `aux3d.out`, cross-checked
  on load) or from level-wise data files that hold the node cell polygons
  (`lon_bnds`/`lat_bnds`): the triangles are recovered exactly from the
  polygons, and a `deptho` variable is checked against the wet mask. A mesh
  stored in the model's rotated frame is rotated back with
  `mesh.input_rotation` (the Euler angles of the run; refused for other mesh
  types); a global ASCII mesh without a node north of 85° N draws a warning
  when the angles are missing.
- Data in either form FESOM 1.4 writes: level-wise `(time, depth, node)` files
  (e.g. the published CMIP6 output) and the raw writer's vectors over the 3-D
  nodes `(time, nodes_3d)`, mapped through the ASCII mesh's index table. Files
  are grouped by the variables they hold, not by their names; only the
  variables a run consumes are opened (the velocities, `zos`, the
  `mode.sample_vars` and, with beaching enabled, `beaching.dry_mask_var`). u, v and w come back on the levels and
  are always read linearly in depth (`uv_vertical = "level"`): a prism-wise
  approximation (barycentric on the triangle, linear in depth per vertex) of
  FESOM 1.4's own interpolation on tetrahedra. Every record of every variable
  is checked against the mesh's static wet mask on every level before anything
  is changed; values below the bed are then 0 (u, v, w) or the column's last
  value (sampled scalars). 2-D tracking takes one level (`mode.sigma_layer`),
  the depth mean (`mode.sigma_mean`) or the surface.
- Time: each file is decoded with its own epoch and calendar, and the reader
  resolves what each record represents — the centre of its averaging window
  for a mean, the stamp for a snapshot — from the files' time bounds, the raw
  writer's `output_schedule` (checked against the stamps) or the new keys
  `data.time_stamp` + `data.time_window`; `data.time_offset` shifts the raw
  stamps first (a raw job that started mid-day). A window is never estimated
  and a gap in the records refuses the run. For this reader `run_tracking`
  applies no midpoint shift, refuses `data.time_averaging`, and writes
  `time_averaging = "resolved_by_reader"`; the three new keys are refused for
  every other mesh type.
- Refused before the output file exists: em/m1 diffusion (FESOM 1.4 output
  has no Kh fields) and `beaching.use_eta: true` without a sea-surface
  height in the files. The offline W reconstruction (`w_reconstruct.py`,
  `utils/reconstruct_w.py`) refuses FESOM 1.4 meshes and data on the levels:
  FESOM 1.4 output holds `wo` itself.
- Validation: the level-wise form against the published CMIP6 AWI-CM-1-1-LR
  output (data-gated `tests/test_fesom14_published_lr.py`, directory from
  `KELP_TEST_FESOM14_DATA`): mesh recovery, the absolute time axis, first-step
  velocities against hand values, the w sign, PCHIP in time. The raw form and
  the ASCII mesh are checked against FESOM 1.4's description of its formats
  and by a round trip on real geometry (the published mesh and fields written
  in those forms give bit-identical trajectories), not against real raw
  output. Example: `examples/config_fesom14_levelwise.yaml`; I/O cost on that
  mesh: `benchmarks/single_node/fesom14_lr_cost.md`.
- `cftime` is a declared runtime dependency (it was installed with `netCDF4`
  already).

### Changed

- `kelp info` opens the data as a run does, for every reader: `data.ncinput`
  together with `data.ncinput_v` / `data.ncinput_w` (before, `ncinput` only),
  the stamp options, and the reader's `prepare` checks against the mesh. It no
  longer imports the tracking loop: the helpers it shares with a run
  (`_prepare_dataset`, `_time_option_kwargs`, `_describe_record_times`) moved
  from `tracking.py` to `readers/__init__.py`, and `tracking` imports them
  under the same names.
- `VelocityField` checks the rows of a 3-D `u`/`v` against `w`: layer data must
  carry `K-1` rows (one per layer). A FESOM2 dataset whose u/v carry `K` rows
  (on the levels) now raises in the constructor instead of running on the first
  `K-1` rows.
- `mode.max_levels` keeps the uncut level table (`mesh.metadata["sigma_full"]`)
  and cuts from it, so a mesh used again with another limit gets that limit;
  `run_single_realization` re-applies the limit to a mesh cut this way before
  (also for runs without the option).
- A HEALPix 3-D mesh load for a depth-linear run (dual geometry,
  `mode.uv_vertical: linear`) reads the first record of `u` once more, down every
  column, to declare the u data prefix; other loads do not.

### Fixed

- **Offline W reconstruction had the wrong sign on FESOM2 meshes.** The
  weak-form divergence in `w_reconstruct.py` dropped the sign of each
  element's signed area, so every clockwise element contributed with the wrong
  sign. FESOM2 orders its triangles clockwise, so `utils/reconstruct_w.py` and
  `reconstruct_w()` returned a W whose divergence part was negated on every
  FESOM2 mesh (in 1.0.0 too): on a global mesh, W reconstructed from monthly
  u/v correlated with the model's own `w` at −0.68 to −0.86 between 100 and
  2000 m, and at +0.68 to +0.86 after the fix. Both divergence kernels now
  multiply the flux term by the sign of the element's area; counter-clockwise
  meshes give bit-identical results. W files written by the tool from FESOM2
  output before this fix should be written again.
- `utils/reconstruct_w.py` orients u, v, the ALE `w` and `nod_area` by
  dimension name, so files stored `(time, elem, nz1)` no longer give a wrong
  W or an index error; the printed bottom residual is taken at each node's own
  bottom; `integrate_continuity` no longer bottom-corrects a node deeper than
  the last integrated interface (a `max_levels` cut).
- Euler with `diffusion.scheme: em` or `m1` (2-D, combined step) wrote
  `vel_u`/`vel_v` as NaN on every record; the step now returns its velocity
  like plain Euler. Positions were not affected.
- Multi-realization runs (`num_runs > 1`) with temporal interpolation: a
  realization whose start index leaves the records now wraps by whole periods
  under `on_exhausted: cycle` (before: `IndexError`, or for a negative index the
  end of the records without the period offset); under `stop` such a schedule
  is refused before the first output file is written, as is a schedule whose
  `time.start_date`-shifted start falls after the last record.
- `time.start_date` with `time.end_time_idx` and neither `time.n_steps` nor
  `time.duration_days` is refused at load (the step count was counted from
  index 0, not from the start date).
- `kelp info` opens the dataset through the same helper as a run: the eta path
  (`data.ncinput_eta`), the Az field family and the `max_levels` cut now reach
  it.
- Sampling with `temporal_reconstruction: pchip` no longer evicts the PCHIP
  flank snapshots on every record step (they were read again; results were
  unchanged).
- `read_scalar_fields` (FESOM2, FESOM-C): a variable whose vertical dimension
  is named `depth` or `level` is classified as layer or interface field by its
  size before a `max_levels` cut, so a mid-layer field is no longer sampled half
  a layer shifted; FESOM-C 2-D `sigma_mean` of an interface field no longer
  raises.
- `numerics.shared_fields_dir` expands a leading `~`.
- `utils/extract_fesom_region.py`: the `bbox` and `center_radius` modes took
  every element whose bounding box touched the region's bounding box (a circle
  became a square), and a triangle across the dateline joined every region in
  its latitude band. Crops now hold the triangles that intersect the
  region (smaller than before for the same config; `halo_layers` adds rings), a
  circle near a pole covers its whole cap, and the subset carries `elem_area`.
- `utils/check_grid_hash_cell.py`: window counts and anchor counts use the
  kernel's cell rule (queries at negative longitude were one cell off).
- `plot_2d`: start markers sit at the release position for delayed releases,
  end markers at the last finite record; `plot_diagnostics` handles the
  dateline step and uses the record times.

### Documentation

- The per-module notes of `CLAUDE.md` (the module details and the import graph)
  moved, word for word, to `docs/dev/`: an index (`docs/dev/README.md`) and nine
  notes files. `CLAUDE.md` shrinks from about 140 kB to 23 kB and names the notes
  files; agents read them on demand. No code change.

## [1.0.0] - 2026-10-14

Release 1.0 fixes the trajectory output format (format 2, below): from this
version on, a change to the file schema is a breaking change. The persistent
identifier of the archived release is added to `CITATION.cff` once the release
has been archived.

### Changed — BREAKING: trajectory output format 2

The trajectory file is a public contract from release 1.0 on, so its schema was
fixed before the release. Every file now carries the global attribute
`kelp_output_format = 2`; a file without it was written by an earlier engine
(format 1). Particle positions are unchanged bit for bit; labels, attributes
and masks change. The full description is in `docs/io_and_time.md` §5.

- **Record dimension renamed `obs` → `time`.** Every per-record variable is
  `(trajectory, time)`, and `time(time)` and `trajectory(trajectory)` are
  coordinate variables. `release_lon`, `release_lat`, `release_z` and
  `release_time` are reserved names, so a sampled field cannot use them
  (`obs` stays reserved).
- **`time` has a calendar epoch and holds seconds in both time modes.**
  Discrete mode used to write the index of the forcing record. The record
  written after global step `g` now holds
  `T_g0 + (g + 1) · dt · time_dir`, the time at the end of the step, in
  seconds since the first raw record of the forcing (`T_g0` is the start of
  the run on that clock). `units` is `seconds since <first record>` with the
  forcing's `calendar` (for example `noleap` or `360_day`), so xarray decodes
  the dates and `ds.sel(time=...)` works; arithmetic in seconds needs
  `decode_times=False`. A forcing without a calendar epoch gives
  `units = "seconds"` and a `time_origin` attribute. With
  `on_exhausted: cycle` the time keeps counting past the end of the forcing
  (attribute `forcing_cycle_period`). The labels do not depend on how a run is
  cut into chain segments.
- **Release positions and times are written.** `release_lon`/`release_lat`
  (geographic), `release_z` (m, positive down) and `release_time` (the instant
  the particle starts moving, from the rounded release schedule; never NaN)
  have the dimension `(trajectory)`. A particle's first record lies at least one
  step after its release, so before this change the release position was lost. The particle
  state carries the positions (`ParticleState.release_lon/lat/z`), and
  checkpoints and standalone restart files store them
  (`restart_release_lon/lat/z`), so every segment of a resumed chain writes
  the same values without a change to the driver. A run resumed from an older
  restart writes NaN positions and warns once. `ParticleState.subset(index)`
  slices every per-particle array, these included; drivers that split a state
  should use it instead of slicing fields one by one.
- **Velocities are NaN unless the particle was alive through the whole step.**
  `vel_u/vel_v/vel_w` used to carry a value in the record in which a particle
  died or stranded and 0 afterwards; now that record, dead, stranded and
  not-yet-released particles, and a particle resuspended during the step are
  NaN (`core.release.mask_inactive_velocity`). The attribute `comment` states
  the meaning: the velocity of the step that ends at the record, at the step's
  start position and time (RK45: at its end).
- **Velocities are flow velocities in backward runs too.** A backward run
  wrote `time_dir` times the velocity (an eastward current read negative); the
  record now removes the factor, so `vel_u/vel_v/vel_w` have the same sign in
  both directions.
- **No `vel_w` in 2-D.** A 2-D run used to write a `vel_w` of zeros; the
  variable is now absent. The in-memory `TrajectoryRecord` no longer invents a
  zero `w` either and keeps its velocity lists aligned with the positions.
- **Fill values.** Positions, velocities, sampled fields and the release
  variables use NaN as fill value on both back ends; `failure_reason` uses 0.
  A NetCDF velocity variable that missed a record read back 9.97e36 there; a
  lazily created variable now reads NaN in every record that did not carry it.
- **Sampled fields in discrete mode are taken at the record's time.** They come
  from the forcing record at the end of the step, so their instant equals
  `time`; only the last step of a `stop` run without a next record uses the
  start-of-step record. Before, every discrete-mode sample was one record
  behind the label.
- **The restart block is created by the first checkpoint.** A file without
  checkpoints has no `restart_*` variables (it used to hold 9.97e36 in NetCDF
  or 0 in Zarr). The first checkpoint creates `restart_valid` first and writes
  0 before any other restart variable, so an interrupted first checkpoint
  reads as invalid; `load_restart` also refuses a flag that was never written.
- **CF trajectory attributes on both back ends.** `featureType = "trajectory"`,
  `cf_role = "trajectory_id"` on `trajectory` (values `particle_offset +
  0 … P−1`, the global particle index also in a shard), `standard_name` and
  `units` on `lon`/`lat`/`z` (`z`: `positive = "down"`), `coordinates =
  "lat lon z"` on `status`, `failure_reason` and the sampled fields, and the
  same attributes in Zarr as in NetCDF. Known deviation: the record dimension
  is the inner one, so that each track is contiguous on disk.
- **Format-1 files stay readable.** `load_trajectories` (it also returns the
  `release_*` arrays when present), `load_restart`, `visualization.TrajectoryDataset`
  and `utils/concat_trajectories.py` read both formats. The concatenator now
  refuses shards that differ in `kelp_output_format`, in the record dimension
  name or in the `units`/`calendar` of `time`; it merges format-1 shards as
  before. There is no converter for old files. Analysis code that must read
  both formats can check `"obs" in ds.dims`.

### Fixed

- **Rotated mesh: `vel_u`/`vel_v` were turned to geographic components at the
  wrong point.** A velocity's east/north components depend on where the vector
  sits; the record un-rotated the velocity evaluated at the step's start at the
  step's END position, which turned it by the frame's change of direction along
  the step (about 0.4 % of the speed at 80 °N over a daily step; up to 180° for a
  step across the geographic pole). The record now un-rotates at the start
  position (`rk45`, which evaluates at the end, keeps the end). Positions were
  never affected; geographic meshes are unchanged.
- **`rk45` in a rotated mesh with diffusion un-rotated `vel_u`/`vel_v` at the
  kicked position.** `rk45` evaluates the velocity at the end of the step,
  before the diffusion kick; the record now uses that point.
- **Interpolated forcing read records past `n_time_total`.** A direct caller
  passing an axis longer than `n_time_total` got a cycle period and labels from
  the records the run uses, but brackets from the whole axis (`cycle` read
  records beyond the period, `stop` ran past it). One active axis now serves
  the brackets, the exhaustion check, the period and the labels; `run_tracking`
  was not affected (it passes the whole axis).
- **A shard or segment whose particles were all dead had no velocity
  variables**, and `concat_trajectories` refused to merge it with the other
  shards. A tracking run now creates `vel_u`/`vel_v` (and `vel_w` in 3-D) when
  it starts (`TrajectoryWriter.declare_velocity`), so every file of a run has
  the same variables; `concat_trajectories` fills NaN velocities for such a
  format-2 shard written before this change (none of its particles ever alive).
- **The kelp-analysis "last segment" check failed on every backward archive**
  (the record spacing is negative there); it compares with the spacing's
  magnitude now.
- **A single cycled forcing record ignored the start index.** With one record
  and `on_exhausted: cycle`, every start (and every realization shifted by
  `run_interval`) was labelled from that record's time; record `k` is now
  `t0 + k·dt`, the period the file states.
- **A float start index broke a resumed run.** The resume recipe computes
  `start0 + n * time_dir` with the config's float `time_dir`; xarray refused the
  float index. `run_single_realization` now accepts a whole-valued float index
  and refuses a fractional one, and the recipe uses `int(time_dir)`.
- **`utils/extract_fesom_region.py` wrote only the last time step to NetCDF.**
  The streaming writer appended every step after the first with xarray's
  `to_netcdf(mode="a")`, which overwrites a variable of the same name instead
  of extending the unlimited time dimension: a 10-day crop came out as one
  record (day 10), silently. Steps are now appended with netCDF4 along the time
  dimension, and the first write fixes the time encoding (float seconds) so
  sub-daily steps are not truncated. The `combined` layout had the same defect
  and is fixed the same way. Zarr output kept every step but stored sub-daily
  steps in the unit xarray chose from the first value (6-hourly stamps came
  out 6 days apart); the first write now fixes float seconds there too. A
  packed (scale/offset) integer source no longer turns missing values into a
  finite number on appended steps. Found by the real-data runs and the review
  of the output-format work (`tests/test_extract_region_stream.py`).

- **BREAKING — vertical velocity sign (FESOM2 and HEALPix, 3-D).** FESOM2
  writes `w` positive **upward** (`oce_ale.F90:vert_vel_ale`), and so do the
  HEALPix products derived from it (`wo`; ng5 `avg_wo`, "upward sea water
  velocity"). KELP integrates a positive-down depth and passed the file value
  through unchanged, so every FESOM2/HEALPix 3-D run moved particles
  vertically in the wrong direction. The readers now negate it. The file's
  convention is resolved from the new `mode.w_positive` (`auto` | `up` |
  `down`), then the variable's CF `positive` attribute, then its CF
  `standard_name` (`upward_…` / `downward_…`), then the reader's producer
  default (`up`). Listing the vertical velocity under `mode.sample_vars` is
  refused where the scalar path would mis-stagger it (HEALPix, FESOM-C
  `w_cart`): `vel_w` records W at the particle.
  The recorded `vel_w` is the tracker's positive-down rate, so its sign in
  FESOM2/HEALPix 3-D outputs is opposite to that of older outputs (which
  recorded the file's positive-up value); a FESOM2 `w` listed in
  `mode.sample_vars` is sampled as a scalar with the file's sign.
  `utils/reconstruct_w.py` writes positive-down W
  and now stamps `positive = "down"`; files it wrote before this change need
  `mode.w_positive: down`. 3-D trajectories from earlier versions are not
  reproducible and should be rerun.
- **Coastal FESOM 3-D vertical velocity.** The reader used FESOM-C's `w_cart`
  as a positive-down interface field and dropped the motion of the sea surface,
  although the sigma tracker integrates the depth below that moving surface —
  and `w_cart` itself lacks the dia-sigma part of the vertical velocity. KELP
  now tracks with FESOM-C's `w` (`Wvel`, the flux through the sigma
  interfaces) and integrates the particle's sigma fraction, `ds/dt = −Wvel/H`,
  placing it at `z = s·H` in its water column at every stage: the moving
  surface and the flow along a sloping bottom are carried exactly, for any
  time interpolation. Vertical velocity is sampled along the sigma surfaces,
  and the diffusion kicks keep the sigma level (horizontal) or reflect in the
  end-of-step column (vertical). `w_cart` is refused with an explanation. On
  sigma meshes the recorded `vel_w` is the dia-sigma flux. Coastal 3-D
  trajectories change; 2-D runs are unaffected.
- Backward runs with a spatially varying diffusivity (`em`/`m1` and the
  vertical `Az` kick): the diffusivity-gradient drift was multiplied by the
  signed time step, so a backward ensemble drifted into low-diffusivity water
  (closed column: density ∝ K⁻² instead of uniform). The drift belongs to the
  diffusion and now uses `|dt|` like the noise; only the advection reverses.
  Forward runs are unchanged.
- Vertical `Az` drift: the gradient was a central difference over half a
  layer, which straddles the next interface, so it was not the derivative of
  the piecewise-linear `Az` used for the noise and the uniform (well-mixed)
  density was not stationary even for vanishing `dt` on non-linear profiles.
  It is now the slope of the segment at the particle depth.
- `edge_leastsq_bc: freeslip` used a ghost that copied the element's whole
  velocity — a zero-gradient condition that let the reconstructed flow cross
  the coast. The ghost is now the mirror image (tangential kept, normal
  reversed). Runs with `uv_interp: edge_leastsq` change near coasts.
- Random walk on the sphere: horizontal kicks were applied on the
  longitude–latitude chart, which lacks the metric drift `−K tan(lat)/R`
  (equilibrium uniform in latitude instead of area). Kicks now move along
  the great circle (rotation-invariant for isotropic `K`: the uniform area
  density is kept exactly; regular at the poles);
  `Kx ≠ Ky` adds `(Kx − Ky) tan(lat)/R`. Diffusion runs change slightly,
  most at high latitude.
- Checkpoints: the embedded checkpoint rewrote its arrays under a
  `restart_valid` flag left at 1 from the previous checkpoint, so a write
  interrupted between two arrays loaded as a valid mixture of two steps. The
  flag is now cleared first and set last; `write_restart_file` writes a
  temporary file and renames it into place, so a failed write keeps the
  previous restart.
- Time axis: `cftime` axes (e.g. noleap) and integer axes with time units were
  not decoded, and sub-second `datetime64` steps were truncated; a run that
  requested `temporal_interp` then fell back silently to one snapshot per
  step. The axes are decoded now (CF epochs through xarray's decoder, bare units
  such as `h`, `d`, `ms` by an exact token table), `start_date` is resolved in
  the axis calendar (e.g. `2001-02-30` on a 360-day axis), and requested
  interpolation without a usable axis (and without `numerics.file_dt`) stops
  before the output is created.
- Offline W reconstruction (`w_reconstruct`): the bottom correction read the
  residual at the global last interface (so `w(H) ≠ 0` on shallow nodes) and
  re-filled masked below-bottom interfaces. It now uses the local bottom and
  masks after the correction.
- Beaching: the dry mask beached particles but did not stop their
  resuspension — a permanently masked node with a large nominal depth released
  its particle every step. Masked (and unlocated) nodes are never wet now.
- Output provenance: `temporal_interp`, `temporal_reconstruction`,
  `time_averaging` and `kelp_version` (version + commit), and in 3-D `w_interp`,
  `w_positive` and `w_contract`, are now always written to the output metadata
  (drivers that call `run_single_realization` with their own writer get all of
  them except `time_averaging`, which only `run_tracking` resolves),
  so the sharding concatenator refuses shards that differ in them.
- Shared snapshot cache (`numerics.shared_fields_dir`): the namespace hashed the
  configuration and paths only, so data rewritten at the same path was served
  from the old cache. It now includes the size and modification time of the
  mesh and data files (and of a data directory's top-level entries), the
  engine version and the run generation (new `numerics.shared_fields_generation`,
  default: the SLURM array/job id and srun step; outside SLURM without it the
  cache is not used), so separate runs never share snapshots. A new run
  removes the namespaces of earlier runs whose processes have all ended.
- Record and checkpoint cadence across restarts: `run_single_realization`
  counted `output_freq` with a per-call counter, so a resumed chunk started
  a new record phase — a chain of 91-step chunks with `output_freq: 5` wrote
  a 6-step gap at every boundary (252 such gaps in a 63-year run). Records and
  embedded checkpoints now follow the global step index; runs that are not
  resumed are unchanged.
- Separately stored fields attached by label: a W file written by
  `utils/reconstruct_w.py` carried its time axis as relative seconds without
  units, and the FESOM2 reader attaches `data.ncinput_w` (and `ncinput_v`, and
  the per-variable files of an input directory, and FESOM-C's separate v/w
  files) onto the velocity dataset by its time labels — no stamp matched, and
  the attached W was NaN at every record. The tool now writes its source's own
  time coordinate (units and calendar kept) and refuses separate v/ssh/ALE-w
  inputs on other records. The readers match an attached file to the velocity
  file record by record, as instants: it may hold more records (with dates a
  finer cadence is sub-sampled onto the velocity records with a warning), a W
  may cover a block of the records (a `time_range` sub-run; FESOM2 single-file
  and directory inputs; a run that needs an uncovered record is refused at
  that record, look-ahead reads are not), and a coarser cadence, another
  epoch or unit, a v file missing records (FESOM-C: any attached file missing
  records), a file without a time dimension, or stamps repeated on one side
  only are refused instead of padded with NaN; in a 2-D run a W file that does
  not fit is skipped with a warning. The FESOM2 multi-year layout keeps its
  exact merge. In an input directory a non-fitting `w*` file is refused in
  3-D and skipped with a warning in 2-D, a non-fitting `ssh*` or extra file is
  skipped with a warning (one covering only a block of the records is attached
  with a warning naming the NaN records), and `ncinput_v`/`ncinput_w` next to a directory
  `ncinput` (which ignores them) now warn. W files written by the tool before
  this change must be regenerated.
- Configuration values that passed the load-time checks silently are now
  refused when the file is loaded: `mode.time_dir` other than 1 or -1 (the
  value multiplied every velocity while the clock advanced by its sign only,
  so `2.0` doubled every displacement), an unknown `numerics.integrator`
  (checked only after the output file had been created) or `w_interp`,
  `data.time_averaging` other than `mean`/`instant`, `time.on_exhausted` other
  than `stop`/`cycle` (the `start_date` + `duration_days` path ran `Cycle` as
  `stop`), `time.duration_days` without `start_date` (dropped silently),
  `mode.sigma_layer` together with `mode.sigma_mean` (FESOM-C took the mean for
  the velocity and the layer for sampled scalars), a quoted string where a list
  is expected (`periodic_lon: "12"` became `(1.0, 2.0)`), a boolean grid-hash
  cell, and a cell of 45 degrees or more (accepted, then refused by the next
  rebuild). An empty configuration section now loads with its defaults
  instead of raising `AttributeError`.
- Discrete-mode `dt` check: a configured `numerics.file_dt` replaced the
  decoded record axis in the comparison, so calendar-month stamps with
  `file_dt: 2592000` (or a `file_dt` contradicting an hourly axis) passed and
  the forcing ran off the particle clock. The decoded axis now decides; the
  configured `file_dt` counts only for a file without a usable time axis (or
  with all stamps equal; one repeated stamp is irregular and refused), also
  for direct callers of `run_single_realization`.
- `start_date` with `time_averaging: mean` and temporal interpolation: an
  exact stamp started at its record's window centre — half a record before
  the requested date — while a date one second later started at the date.
  With temporal interpolation the run now starts at the requested instant,
  exact stamp or not (the last stamp of averaged records, past the last window
  centre, keeps its record start with a warning); discrete mode still starts
  the record, and `instant` axes are unchanged.
- Zarr v3 stores without a `.zarr` suffix (they carry `zarr.json`, not
  `.zattrs`) were opened with the NetCDF engine; they are now recognised.
- Zarr trajectory output now carries the CF `flag_values`/`flag_meanings` of
  `status` and `failure_reason`, as the NetCDF output always did.
- The Milstein variable-diffusivity warning was keyed by the diffusivity
  arrays' identity and re-issued at every step of a temporal-interpolation run;
  it is now issued once per realization.
- Seed generation (`generate_grid`, `generate_around_point`) rebuilt the whole
  grid hash on every call (it tested the lazily built KD-tree); it now keeps an
  existing hash, including a pinned or rule-chosen cell.
- The NEMO reader's 3-D refusal now names the key that decides
  (`mode.Fdrift3D: false`) instead of the inert `mode.Fdrift2D`, and a
  `mode.sigma_layer` other than 0 is refused: the v1 reader always reads the
  surface level and ignored the setting silently.
- A sharded run with stochastic diffusion or stochastic beaching now equals
  the unsharded run bit for bit. `utils/split_seeds.py` writes a
  `# kelp particle_offset N` header into each shard file, and the engine keys
  every random draw by the particle's global index (new key
  `data.particle_offset`, keyword `particle_offset=` of
  `run_single_realization` and `track_particles`, output attribute
  `particle_offset`). Use the same seed in every shard. The merge tool
  refuses shards whose offsets do not follow the merge order unless they
  declare `random_draws = 0` (then it warns); `split_seeds.py` refuses to
  overwrite existing shard files (its cleanup removes only the names it
  writes, never the input, and never writes through a link); shards that are
  independent by design merge with `--independent-shards`, which refuses
  shards sharing any one seed over the same particle indices and records each
  shard's count, offset and seeds; stochastic shards without any offset
  (written before this change) merge with a warning; a comment that mentions `particle_offset` but is not
  the exact header is refused instead of read as 0. `write_restart_file(particle_offset=)` stores
  the offset and `load_restart` returns it for chain drivers; re-splitting a
  shard keeps its offset, and sorting a shard file is refused. An unknown
  reader name now lists every known reader.
- When every particle of a run (or shard) had died, the step returned the
  last velocities, so `vel_*` kept stale values where a run with live
  particles elsewhere recorded 0; the all-dead step now reports 0.
- The legacy `time.end_time_idx` meant `end − start` steps in `run_tracking`
  but `end − start + 1` in `run_single_realization` and `track_particles`; it
  now means `end − start` everywhere.
- `docs/check_doc_sync.py` ran its drift query in the current directory and
  reported "all docs in sync" whenever it was started outside the repository
  root; it now queries the repository (`--root`), and `--bless` stamps that
  repository's HEAD.

### Changed

- Grid-hash cell: the automatic cell is now chosen by measurement
  (`mesh.grid_hash_cell_rule: occupancy`, the default) — a ladder of
  candidate cells is scored on sampled element centres (window occupancy,
  empty windows, widening share, scan cost) and the cheapest safe cell is
  taken — under the exact guard among the candidates with ≤ 20 % widening
  and ≤ 128 MB of hash offsets, and only when it predicts ≥ 2.75× on the
  scan (quasi-uniform meshes — HEALPix, CORE2 — keep the legacy cell;
  measured: the FESOM-C North Sea mesh 0.058° → 0.014°, search 1.7×; the
  11.5 M-node global mesh 0.145° → 0.051°, search 1.7–2.6×; a 100:1 estuary
  0.05° → 0.0016°, ×26 on the search); `legacy` keeps the pre-2026-09-22
  mean-spacing cell bit for bit.
  The resolved cell and the rule are written to the output metadata
  (`grid_hash_cell`, `grid_hash_cell_rule`); `kelp run --verbose` and
  `kelp info` print the choice. Runs are exact under `exact_nearest` at
  any cell; only exact ties (scan order), anchors beyond the far-rows budget
  (a query outside every element) and `exact_nearest: false` runs can differ
  from the legacy cell — pin `grid_hash_cell_size` from an old run's metadata
  to repeat it, and add `grid_hash_cell_rule: legacy` to `exact_nearest:
  false` when reproducing a pre-guard run.
- Nearest-node search: node coordinates are converted to unit-sphere
  Cartesian once when the grid hash is built (`Mesh._node_xyz`) instead of
  per candidate per query; anchors and trajectories are bit-identical, the
  scan is ~6× faster (CORE2, automatic cell). Wipe `src/**/__pycache__`
  after updating (inlined kernels).

## [0.9.0] - 2026-09-19

The first public version: the whole tracker, published so that it can be read,
used and cited. Version 1.0.0 will follow and will be the one archived with a
persistent identifier; that identifier is minted only when a release is
archived, so no version before it can carry one.

### Features
- 2-D surface tracking on FESOM2 and FESOM-C meshes and on HEALPix grids;
  Euler, RK2, RK4 and adaptive RK45 integrators.
- 3-D tracking on z-levels (FESOM2, HEALPix) and sigma coordinates (FESOM-C);
  offline reconstruction of the vertical velocity from u, v and ssh.
- Temporal velocity interpolation (linear, 4-snapshot monotone cubic) and
  rotated-frame (pole-safe) tracking with geographic output.
- Stochastic diffusion (uniform, Euler–Maruyama, Milstein; vertical Az kick with
  reflective boundaries), beaching and resuspension, delayed and pulsed release,
  scalar-field sampling along trajectories, per-particle failure diagnostics.
- Streaming NetCDF and Zarr output readable mid-run, restart checkpoints and the
  resumable-chain pattern for runs longer than one compute job.
- Numba kernels: the tracking loop runs 15–19× faster than the Fortran reference.
- Agent skills for run set-up, configuration, experiments, analysis,
  visualization, diagnosis and benchmarking (`.claude/skills/`).
- An experimental structured C-grid reader that maps a logically rectangular
  grid onto a quad mesh. Two-dimensional, limited to grids whose axes line up
  with east and north, and it refuses rather than guesses outside those limits.
