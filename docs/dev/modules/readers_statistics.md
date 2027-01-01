# Developer notes — readers and in-run statistics (`readers/`, `statistics/`)

> **Covers:** what each module holds, its main trap, and where its notes are.
> **Index:** [README.md](../README.md).
> **Code:** `src/kelp/readers/__init__.py:get_reader`.

## readers/

- **`readers/__init__.py`** — the registry (`get_reader("fesomc" | "fesom2" | "fesom14" |
  "fvcom" | "nemo" | "mitgcm" | "oceananigans" | "mom6" | "icon" | "lonlat_centre" | "roms" | "healpix")`) and shared helpers: engine detection, the time axis and its
  epoch, the sign rule for W in the file; the reader hook `prepare` (`_prepare_dataset`,
  which passes the run's mode to a hook that takes `mode_cfg`)
  and the stamp options with their rules (`_time_option_kwargs`; passed to a reader
  that resolves its record times, applied to the opened dataset of every other one by
  `apply_time_options`, with `_time_metadata` for the output attributes) and the
  beaching dry mask of a reader that opens only the
  consumed variables (`_dry_mask_kwargs`), the `max_levels` cut (`_apply_max_levels`),
  the FESOM2 geographic-vector check (`check_fesom_frame`), the HEALPix open-water
  scalar-read helper (`open_water_kwargs`), the temporal-interpolation step-grid check
  (`_snapshot_band`, `_check_step_grid`, `refuse_step_grid_starts`), and the
  dataset open of a run (`_open_run_dataset`), which `tracking.py` and `kelp info` share — they live here
  so that `kelp info` does not import the integrators. Notes:
  [readers.md](../readers.md); how a run uses the hook and the options in
  [tracking.md](../tracking.md); the W sign from
  `mode.w_positive` in [config.md](../config.md); the time units the output takes from
  the axis in [tracking.md](../tracking.md) and [writers.md](../writers.md).
- **`readers/fesom2.py`** — FESOM2: NetCDF mesh diagnostics in several
  conventions, ASCII or Zarr meshes; single files, directories, multi-year
  `<var>.fesom.<year>.nc`; W is turned positive down by `resolve_w_sign` —
  negated by default, since FESOM2 writes it positive up, unless `mode.w_positive`
  or the file's CF metadata say otherwise (e.g. a reconstructed W, stamped
  `positive="down"`); the element bottoms (`nlevels` / `zbar_e_bottom`, `ulevels`)
  of a mesh diagnostic are declared in `mesh.metadata` for depth-linear element
  u/v; a missing u, v or w below the last wet layer is read as zero, one inside
  the water refused at the read; a check-only `prepare(mesh, ds, *, mode_cfg=None)` hook refuses a 3-D run
  whose W is not found before any output and in `kelp info` (and `read_velocities`
  repeats the refusal as the last guard). Notes: [readers.md](../readers.md); the sign precedence and how
  `mesh.rotation` is resolved in [config.md](../config.md) (`ModeConfig.w_positive`,
  `MeshConfig.rotation`).
- **`readers/fesom14/`** — FESOM 1.4 (a package: `reader.py` with `Fesom14Reader`;
  `_ascii_mesh.py`, `_polygons.py`, `_layout.py`, `_timeaxis.py`, `_diffusivity.py`, `_streams.py`): the mesh from an
  ASCII mesh directory or recovered from the cell polygons of level-wise data;
  level-wise, 3-D-node, or 2-D surface files (including pure sea ice with `variable_files`);
  u/v/w on the levels (`native_uv_vertical = "level"`, always linear in depth);
  vertical diffusivity `var_az` (`_diffusivity.py`: segment-to-level mapping and snapshot-to-record linear blend of `Kv` in `oce.diag.nc`, or level-wise);
  auxiliary streams on the run's mesh (`_streams.py`, `reader: fesom14`);
  each record's time resolved by the reader (no midpoint
  shift, `data.time_averaging` refused; `data.time_stamp` / `time_window` /
  `time_offset` when the files do not say what their stamps mean — the same keys the
  other readers take, whose axis `_timeaxis.resolve_stamps` resolves); a check-only
  `prepare` hook. Trap: every record is checked against
  the static wet mask on every level BEFORE values are changed — a missing value in a
  wet slot is refused, never zeroed. Notes: [readers.md](../readers.md) (incl. what is
  validated against what); the keys `mesh.input_rotation` and `data.time_*` in
  [config.md](../config.md); the time rule and the pre-writer refusals of `run_tracking`
  in [tracking.md](../tracking.md); the W reconstruction's refusal in
  [numerics.md](../numerics.md).
- **`readers/fesomc.py`** — FESOM-C: one NetCDF on sigma coordinates; 3-D W =
  −`Wvel` by default (the sign through `resolve_w_sign`, as for FESOM2); a
  check-only `prepare(mesh, ds, *, mode_cfg=None)` hook refuses a 3-D run without
  W or with `w_cart` before any output and in `kelp info` (repeated in
  `read_velocities`); rejects `mesh.rotation`. Notes: [readers.md](../readers.md).
- **`readers/fvcom/`** — FVCOM (a package: `_declare.py` with `DECLARATION`;
  `_mesh.py` with `FvcomGrid`, `load`; `_continuity.py` with `w_from_continuity`;
  `_ice.py` with `elements_with_ice`; `reader.py` with `FvcomReader(NodeStreams)`): triangular
  mesh on sigma coordinates (including per-node levels via `Mesh.sigma_nodes`),
  vertical velocity `omega` (or `mode.w_source: continuity` from `u`/`v`), vertical diffusivity `kh`,
  horizontal diffusivity fields (`var_kh` and 2-D `em`/`m1`, with `var_kh_factor`), `dry_nodes` tidal-flat
  mask, wind and ice streams (`reader: fvcom`) and pure sea ice (`uuice`/`vvice` averaged onto nodes),
  and projected velocity rotation to east/north; rejects `mesh.rotation` and
  `crop_bbox`. Notes: [readers/fvcom.md](../readers/fvcom.md); user page
  [../fvcom.md](../../fvcom.md).
- **`readers/healpix.py`** — HEALPix stores (Zarr, NetCDF, kerchunk): the mesh is
  built from the data (dual or pixel geometry; the dual geometry has node-layout
  u/v and needs `uv_interp: barycentric`), regional extracts, rotation, 2-D and
  3-D; a check-only `prepare` hook (u, v and w of a 3-D run against the interface
  table, with the run's mode). Trap: every vertical axis is checked against the FULL
  interface table, before any `mode.max_levels` cut — a direct caller cuts a mesh
  with `readers._apply_max_levels`, never by slicing `mesh.sigma` by hand; extracts
  of the extractor before version 1.1 are recognised by their `tool` attribute.
  v, w and the sampled scalars may come from separate stores (`data.ncinput_v`,
  `ncinput_w`, `ncinput_scalars`; joined as bare variables after explicit checks,
  a joined variable without data at a record is refused at that read, except
  the concentration of a pure sea-ice run, which is open water there), `mesh.wet_mask_vars`
  builds the wet mask from record 0 of `meshpath` (e.g. an ocean-velocity store
  for a pure sea-ice run), `IceReadArgs` keeps non-finite ice velocities
  unzeroed and passes `conc_var`, velocity stores are checked with
  `check_fesom_frame`, and a mesh store without v gives a wet mask from finite
  u alone.
  Notes: [readers.md](../readers.md); the pixel geometry, `crop_bbox`, `levels`,
  `healpix_zoom`, `ncinput_eta` and the rotation in [config.md](../config.md)
  (`MeshConfig.rotation` and the healpix-only keys bullet); topic doc
  [../healpix.md](../../healpix.md).
- **`readers/_lonlat.py`** -- shared rectilinear longitude-latitude grid rules
  (`TIME_DIMS`, `AxisNames`, `LonLatAxes`, `open_raw`, `bounds_variables`,
  `find_coord`, `check_mapping`, `lonlat_axes`) used by `readers/cf_latlon.py`
  and `readers/maps.py`. Notes: [readers/streams.md](../readers/streams.md).
- **`readers/maps.py`** -- static user maps (`data.maps`): `Box`, `LonLatMap`,
  `box_of` (1-degree margin, full circle past 85 deg or width > 180 deg),
  `load_map` (box-sliced C-contiguous `float32`, NaN for non-finite, refuses
  multi-record time and extra dims > 1, refuses maps without a cell over `over`),
  and `load_bed` (metres only via `engine/units.py`, `positive: up | down`,
  negates `up` to positive-down depths). Notes: [readers/streams.md](../readers/streams.md).
- **`readers/streams.py`**, **`readers/cf_latlon.py`** — auxiliary streams
  (`data.aux_streams`): the stream protocol, the file combine (per-file
  `cftime` decoding, one calendar, concatenation by position, one axis per
  stream), `SourceVar`, `MeshGrid`, `LatLonGrid`; the CF latitude-longitude
  stream reader (`stream_only`: refused as `mesh.type`). Notes:
  [readers.md](../readers.md).
- **`readers/_declare.py`** — light reader declarations (`MeshOption`,
  `ReaderDeclaration`, `declaration`, `declared_options`, `velocity_layout`,
  `resolve_mesh_options`, `split_mesh_section`, `record_mesh_section`) queried
  by `core/config.py`, `engine/capabilities.py`, `resume.py`, and `tracking.py`
  without importing xarray or any reader; the declarations stand in `_fesom14_declare.py`, `_fesom2_declare.py`, `_fesomc_declare.py`,
  `_healpix_declare.py` and the `_declare.py` of each package. Notes: [readers.md](../readers.md),
  [config.md](../config.md).
- **`readers/_kh.py`** — pre-output checks and layer layout for 3-D horizontal
  diffusivity fields (`numerics.diffusion.var_kh`): `named_error`, `kh_columns`,
  `kh_layers`, `kh_check`, `first_records`, and `check_kh_source`. Notes:
  [numerics/diffusion_and_beaching.md](../numerics/diffusion_and_beaching.md); user guide
  [../diffusion/varying_in_3d.md](../../diffusion/varying_in_3d.md).
- **`readers/_az.py`** — shared `diffusion.var_az` helper for side-velocity readers
  (`mitgcm`, `mom6`, `icon`, `oceananigans`, `lonlat_centre`, `roms`; `nemo` uses
  `off_interfaces`): `wanted`,
  `off_interfaces`, `off_levels`, `AzField`, `with_az`, `read_az`, `record_az`,
  and `check_az`. Notes: [readers/cgrid.md](../readers/cgrid.md); reader guide
  [../writing_a_cgrid_reader/records.md](../../writing_a_cgrid_reader/records.md).
- **`readers/_sigma.py`** — shared sigma-column helper `layer_mean` (thickness-weighted
  mean over sigma layers) used by `readers/fesomc.py` and `readers/fvcom/reader.py`.
- **`readers/_sides.py`** — model-agnostic helpers for C-grid readers:
  `compact_sides`, `gather`, `w_from_side_fluxes`, `az_at_interfaces`,
  `refuse_other_times`, `refuse_speeds_on_land`, those of moving layers (`cell_stretch`,
  `side_stretch`, `close_surface`, `surface_residual`), and `SideStreams` (sea-ice
  auxiliary streams on C-grid meshes). Notes:
  [readers.md](../readers.md); reader guide
  [../writing_a_cgrid_reader.md](../../writing_a_cgrid_reader.md).
- **`readers/_raster.py`** — `QuadGrid`, `QuadIds`, `build_quad_mesh`: the
  quadrilateral mesh with its `SideGrid` from single cells (wet cells, one ring of
  land cells); `RasterGrid`, `RasterIds`, `build_raster_mesh`: the same from a raster
  of cell corners. Used by `readers/mitgcm/`, `readers/oceananigans/`, `readers/mom6/`,
  `readers/lonlat_centre/` and `readers/roms/`; `readers/icon/` uses the first, with `signs`. Notes:
  [readers/cgrid.md](../readers/cgrid.md).
- **`readers/_tiles.py`** — grids stored as several tiles: `corners_from_sw`,
  `join_corners`, `sides_across`, `without_corner`, `tile_dim`, `tiles_first`. Used by
  `readers/_records.py`, `readers/mitgcm/` and `readers/icon/`. Notes:
  [readers/cgrid.md](../readers/cgrid.md).
- **`readers/_records.py`** — files and records of readers with speeds on the cell
  sides: `files`, `open_raw_file`, `is_time`, `decode`, `join`, `held`, `holders`,
  `with_dims`, `open_scalars`, `side_speeds`, `cell_scalars`. Used by all C-grid readers,
  `readers/lonlat_centre/` and `readers/fvcom/`. Notes: [readers/cgrid.md](../readers/cgrid.md).
- **`readers/structured.py`** — maps a logically rectangular grid onto a quad
  `Mesh` (a quad of four neighbouring cell centres is kept only when all four are
  wet; the nodes are the wet cell centres that belong to at least one such quad).
  Notes: [readers.md](../readers.md).
- **`readers/nemo/`** — NEMO (a package: `_declare.py` with `DECLARATION`;
  `reader.py` with `NemoReader`; `_layout.py`, `_mesh.py`, `_vertical.py`).
  Default T-point path: 2-D, grids aligned with east and north only (others are
  refused), the `structured.py` mesh, node-layout u/v. Exact C-grid path
  `mesh.nemo_grid: cgrid`: raster layouts, seam and north fold and their
  detection (`_layout.py`), the F-point / T-cell `SideGrid` mesh (`_mesh.py`),
  partial-step checks and thicknesses (`_vertical.py`); any grid orientation
  incl. global ORCA, 2-D + 3-D z-levels / zps; W via `readers/_sides.py` and
  numerics in `numerics/side_velocity.py`. Notes: [readers.md](../readers.md);
  user page [../nemo.md](../../nemo.md).
- **`readers/mitgcm/`** — MITgcm (a package: `_declare.py` with `DECLARATION`;
  `_grid.py` with `Grid`, `ReaderData`, `load_grid`, `build_mesh`; `reader.py`
  with `MitgcmReader`; lazy `__init__.py`): longitude-latitude or curvilinear
  grids of one face or several tiles (`readers/_tiles.py`) with z-levels, at rest or stretched by `r*`, and partial bottom cells
  (mesh via `readers/_raster.py`, files and records via `readers/_records.py`, W
  via `readers/_sides.py`), joined
  `pkg/mnc` NetCDF and `xmitgcm` NetCDF/Zarr, regional boxes and global
  periodic grids detected from `XG`/`YG`/`dxG`, optional `maskInC`, and
  `mesh.rotation`. Notes: [readers.md](../readers.md); user page
  [../mitgcm.md](../../mitgcm.md).
- **`readers/oceananigans/`** — Oceananigans (a package: `_declare.py` with `DECLARATION`, options
  `moving_layers` and `time_origin`; `_grid.py` with `Grid`, `ReaderData`, `load_grid`, `build_mesh`,
  `outer_flow`; `reader.py` with `OceananigansReader`): lon-lat and curvilinear grids (tripolar with its fold) with a floor, W from
  continuity, layers at rest or moving with eta. Notes: [readers/cgrid.md](../readers/cgrid.md); user page
  [../oceananigans.md](../../oceananigans.md).
- **`readers/mom6/`** — MOM6 (a package: `_declare.py` with `DECLARATION`, option `rho0`; `_cmip6.py` with `open_file`, `own_names`, `static_of`; `_grid.py` with `Grid`,
  `ReaderData`, `load_grid`, `build_mesh`, `lies`, `level_axis`; `reader.py` with `Mom6Reader(SideStreams)`, `bring_above_the_floor`):
  regional and global output (with the north fold and CMIP6 archive files) on levels in metres, side speeds from mass transports, layers moving with `ssh`, W from continuity, `var_az`, and sea ice. Notes:
  [readers/mom6.md](../readers/mom6.md); user page [../mom6.md](../../mom6.md).
- **`readers/icon/`** — ICON-O (a package: `_declare.py` with `DECLARATION`; `_grid.py` with `Triangles`, `Transfer`, `ReaderData`,
  `load_triangles`, `interfaces`, `build_mesh`; `reader.py` with `IconReader`): triangles cut into three quadrilaterals each, transports
  through the edges from the speeds at the centres, layers at rest, W from continuity. Notes:
  [readers/icon.md](../readers/icon.md); user page [../icon.md](../../icon.md).
- **`readers/lonlat_centre/`** — currents at the cell centres of a lon-lat grid (a package: `_declare.py`
  with `DECLARATION`; `_grid.py` with `ReaderData`, `Currents`, `find_velocity`, `open_currents`, `load`;
  `reader.py` with `LonLatCentreReader`): side speeds as means of two centres, w from the files. Notes:
  [readers/cgrid.md](../readers/cgrid.md); user page [../lonlat_centre.md](../../lonlat_centre.md).
- **`readers/roms/`** — ROMS and CROCO (a package: `_declare.py` with `DECLARATION`, options `vertical_transform` and
  `time_origin`; `_grid.py` with `Layers`, `Grid`, `Rim`, `ReaderData`, `load_grid`, `build_mesh`; `reader.py` with
  `RomsReader`): layers that follow the bottom, W from continuity, river sides. Notes:
  [readers/roms.md](../readers/roms.md); user guide [../roms.md](../../roms.md).
- **`readers/_velocities.py`** — what a run says about its velocities: `velocity_line` (the variables taken as u, v and w,
  their files, the direction of w) and `exchanged_uv_text` (a warning when the files label u and v the other way round).
  Notes: [readers/interface.md](../readers/interface.md).
- **`readers/_w_source.py`** — `no_water_w`, `w_from_flow`, `refuse_w_source`, `w_source_line`, `ZERO_HINT` for
  `mode.w_source`. Notes: [readers/interface.md](../readers/interface.md).
- **`readers/_node_streams.py`** — `NodeStreams`: auxiliary streams on the nodes of the run's own mesh, `elements_to_nodes`,
  `element_areas`. Notes: [readers/interface.md](../readers/interface.md), [readers/fvcom.md](../readers/fvcom.md).
- **`readers/_eddy.py`** — `data.eddy_velocity`: `attach_eddy_velocity` (opens the files and places every record of the
  current between their records), `EddySource.at` (the velocity at a position), the refusals, warnings, line and attributes.
  Notes: [readers/interface.md](../readers/interface.md); user page [../eddy_velocity.md](../../eddy_velocity.md).

## statistics/

In-run statistics (the optional `statistics:` section): counts, failures, section
and horizon crossings, positions at given ages, fixed-point sums and products
(`sums`), level-set crossings with holds (`field_events`), labelled-region
entries/exits/stays (`regions`), fixed-point moments at listed ages
(`age_moments`), particle groups (`groups`, `by: group`) and properties on event
rows (`log_properties`) accumulated at every step into a Zarr statistics store
(format 1 or 2), optionally with exact sums of particle weights, bounded-memory
merges, reader and post-run analysis helpers. `statistics/config.py` (strict
parser, `store_format`, `added_read_vars`, destinations, memory estimates,
`kelp info` lines; imports nothing heavy), `base.py` (item contract `Statistic`,
`StepFields`, `Bracket`, `StreamSpec`, `StepView` with `cell0`/`label0`/`sample`,
`check_headroom` with `step_bound`), `item_types.py` (registers every item type
for runs, merges, readers and `kelp info`), `clock.py`, `quantities.py`,
`fields.py` (static fields and int32 velocity references; imports `bilinear` from `numerics/bilinear.py`),
`hashing.py` (`splitmix64` particle hash), `grids.py`, `lines.py`, `sampler.py`
(`EndpointSampler`, loaded lazily only when items sample forcing quantities),
`items.py`, `sums.py`, `field_events.py`, `regions.py`, `age_moments.py`,
`excursions.py` (`field_excursions`: intervals on one side of a level by duration
and largest offset passed), `eos.py` (`sigma2_teos10` and `sigma2_teos10_ct_sa`,
the TEOS-10 sigma2 kernels of `statistics.derived` for `eos80` and `teos10`,
importing the polynomials and constants from `kelp.api.seawater`),
`budget.py` (particles by status at every sampled step
end), `along_path.py` (table-only: per-particle path length, extrema, exposure,
contact), `records.py` (`SetRecords`: the end record and release columns of the
`_set` table), `flags.py` (`table_flags`: `flag_values` / `flag_meanings` of the coded
table columns, written by the store and added by the reader), `groups.py`, `weights.py`, `weights_kernel.py` (weights that change during the run), `pairs.py`, `pair_separation.py`,
`face_walk.py` (`find_face_crossings`: the lon-lat grid faces a step crosses, in
order), `face_transports.py` (`face_transports`: signed crossings of grid faces),
`velocity.py` (`sample_velocity`, `FlowSampler`: the velocity a configured run
reads; never imported by a run), `seeding.py` (seeds weighted by their share of
the transport through a section; `utils/seed_by_transport.py`), `collection.py` (`build_statistics_set`,
`StatisticsSet`), `store.py` (generations, named streams, bounded-memory row
merge), `merge.py` (`concat_statistics`; CLI `utils/concat_statistics.py`),
`read.py` (`open_statistics`), `analysis.py` (`field_intervals`, `dt_crossings`,
`excursions`, `survival`, `first_stay_survival`, `stays`, `transit_times`,
`connectivity`, `dispersion`, `diffusivity`, `davis_diffusivity`,
`velocity_autocovariance`, `eke`, `relative_dispersion`, `fsle`, `exit_times`,
`face_divergence`, `barotropic_streamfunction`, `overturning_streamfunction`,
`write_groups`, `compare_statistics`; never
imported by a run).
Trap: without the section nothing of the package may run or be imported — the
dormant baseline pins outputs bit for bit, and format-1 configurations stay
byte-identical (`tests/test_statistics_golden.py`). Notes:
[statistics.md](../statistics.md); the hook sites and read set in
[tracking.md](../tracking.md) and [readers.md](../readers.md); the restart variables in
[writers.md](../writers.md); user doc [../statistics.md](../../statistics.md).
