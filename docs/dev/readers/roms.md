# Developer notes — readers: ROMS and CROCO

> **Covers:** the package `readers/roms/`: the mesh from rho points, the transform of the vertical, rivers, the thickness of
> the sides, W, the clock, what is refused.
> **Does not cover:** how to set up a run: user guide [roms.md](../../roms.md).
> **Index:** [readers.md](../readers.md); shared helpers: [cgrid.md](cgrid.md).
> **Code:** `src/kelp/readers/roms/reader.py:RomsReader`, `src/kelp/readers/roms/_grid.py:load_grid`, `src/kelp/readers/roms/_grid.py:build_mesh`, `src/kelp/readers/roms/_declare.py`.

`mesh.type: roms` reads history and average files of four families: Rutgers ROMS, UCLA ROMS, CROCO of today, and ROMS-AGRIF with the
older CROCO. The files differ in names, not in the grid. Files of the package: `_declare.py`, `_grid.py` (`Layers`, `Grid`, `Rim`,
`ReaderData`, `load_grid`, `build_mesh`), `reader.py` (`RomsReader`). The rules below name the file of the ROMS source they come from.

## Mesh

- `load_mesh(mesh_cfg, mode_cfg, data_cfg)`. A static field is taken from `mesh.meshpath`, else from the first file of
  `data.ncinput` (`_Statics`): a grid file has no layers. The depths `h` of the two must agree in the water.
- The cells are the interior rho points. The outer rows and columns of rho are the boundary of the model: they have no corners and
  give no cells, but they count in the thickness of the outer sides.

| Of cell `(j, i)` | In the files |
|---|---|
| centre | rho `(j + 1, i + 1)` |
| corner in the south-west | psi `(j, i)`, or the mean of the four rho points around it (also when psi is constant, e.g. 0 everywhere) |
| west side, length `2 / (pn_a + pn_b)` | `u[j + 1, i]` |
| south side, length `2 / (pm_a + pm_b)` | `v[j, i + 1]` |

- A side is open where `mask_u` or `mask_v` is water, without them where both rho points are water.
- **Rivers** (`_speeds_on_land`): with `LuvSrc` the model lets a river in through a side of land and writes the speed there, although
  the mask is 0 (`set_masks.F`). A side between water and land with a number other than 0 in one of up to six records
  of all files of `data.ncinput` together, or of `mesh.meshpath`, is open; flow through any other wall is refused in the record that is read (`ReaderData.walls`, `side_speeds(look=)`).
  Behind it stands no land cell, as at every open edge. The first record alone is not enough: a run from rest starts without a flow.
  Rivers from above (`LwSrc`) are in no side speed.
- A 2-D run (`Fdrift3D: false`) reads nothing about the vertical and refuses nothing about it; `sides.vertical` is None.
- A periodic model is read with open edges; the layout line says so (`EW_PERIODIC`, `NS_PERIODIC`, `Per` in `NLM_LBC`).

## Vertical

- `Layers.thickness` has the two transforms of `set_depth.F`; form 2 is that of Shchepetkin and McWilliams (2005). `Vtransform` is a
  variable; `VertCoordType = "NEW"` says 2; UCLA files say nothing. Then `mesh.vertical_transform` is required, never guessed.
- `Cs_w`, `hc`, `s_w` (`sc_w`) are variables or global attributes. A missing `s_w` is even (UCLA).
- The files begin at the bottom. The order is turned round in two places: `Layers.thickness` and `reader._top_first`.
- For both transforms the layers of a column are stretched by one factor, `J = 1 + zeta / h`: `_sides.stretch_of_height`.
- A side is as thick as the plain mean of its two rho points (`set_massflux.F`), not as the transform of the mean depth.
  `_side_stretch` is `side_stretch(rule="layer", weights=ones)`, and at the sides with one cell (`Rim`: edges and rivers) the mean
  with the point outside the mesh: `zeta` of the outer rho points, 0 on land. In a tidal estuary this matters: on real files the
  water budget of the river cells closed to 3.4e-5 m/s, with the one cell alone to 5.4e-5, with closed river sides to 3.6e-4
  (motion of the surface: 1.1e-4).
- W is `w_from_side_fluxes` and `close_surface`, as in `omega.F`. `w` of the files is the motion in metres; it holds
  `u * grad(z)` of the sloping layers and must not be used. `omega` is not read.
- **`diffusion.var_az`** (`_diffusivity`, via `readers/_az.py`): `AKs`, `AKt` or any variable on `(s_w, eta_rho, xi_rho)`, m2/s; another place is refused. `AzField(..., momentum=("AKv",))` checks existence and warns on viscosities; turned to top first, `record_az` puts it through `az_at_interfaces` onto the interfaces of each cell, and `check_var_az = staticmethod(check_az)` checks the starting records. The files hold 0 or the background value at the surface and at the bed; the value at the bed is not read, A_z falls to 0 there.
- `h` on land may be 0 or missing: the least depth of the water stands in for it, because `TerrainSides.cell_h` must be above 0.

## Records and clock

- `_on_time` gives every file the dimension and coordinate `time`: from `ocean_time`, `time` or `scrum_time`, the one with a date
  first. The dimension and the variable may have different names (UCLA: `ocean_time(time)`). Without a date: `mesh.time_origin`.
- `_records.once` leaves out the first record of a file that repeats the last time of the file before; `variable_files` does the same, so
  the clocks of modules agree. More records in common are refused by `join`.
- Averages are stamped at the centre of their window (`set_avg.F`): `stamps_centred`, default `instant`.
  `always_instant`: the remedy in the warning is `instant`, not `time_stamp`, also for one record.
- `cell_methods` is not used: the check in `averaging_warnings` knows the word `time:`, not `ocean_time:`.
- Masked points hold 1e37 (Rutgers) or 0. In the real files looked at there was no exact 0 in the water and no fill value at an open
  side, so a missing number at an open side is refused.
- A sampled variable lies at the rho points, in the layers of u or at the surface; its place is told by its size, because the names of
  the dimensions differ. `AKs`, `AKt` lie on `s_w` and are refused as samples.
- `_records.held` lists at most 15 names in a message.
- *Sea ice:* `RomsReader` inherits `SideStreams` (`_open_stream_file`, `_stream_shapes`) for sea-ice streams and pure sea ice (`keep_gaps=True` in `prepare` and `read_velocities`, leaving open-side NaNs, skipping `no_other_river` and `dries`, and zeroing NaN on `ReaderData.rivers` so no ice leaves through a river).

## Cells that fall dry (`WET_DRY`)

- Known by `wetdry_mask_rho` in a data, scalar or grid file or by `CPP_options` (`_grid._cells_dry`). Then `Grid.model_h` and `ReaderData.model_h` hold `h` of the model, which may be below 0; `Grid.h`, the depth at
  rest, is `max(h, LEAST_REST)` with `LEAST_REST` = 1 m. The shares of the layers (`Layers.share`) come from the `h` of the model, for `Hz = (zeta + h) * share(h)` holds for `h` below 0 too (`set_depth.F`, form 2).
- `J = (h + zeta) / rest` (`reader._stretch`); `FILM` = 0.01 m stands for the water where `h + zeta` is not above 0 or no number (averages over a time in which the cell was dry). `J` is small (0.1) and `MovingLayers.least` with it.
- `u` and `v` have the fill value at a side between two dry cells: `_records.side_speeds(..., dries=True)` reads 0 there. In runs without dry cells a missing number at an open side stays refused.
- `open_dataset` makes `dry_rho` = 1 - `wetdry_mask_rho` for `beaching.dry_mask_var`, one value per cell (`evaluate_beaching` looks at the containing cell when the mesh has sides). `wetdry_mask_rho` itself as the mask is refused.
- 2-D: the depth of the mesh is the one at rest, so an iceberg on a flat is held against `max(h, 1 m)` there.

## Refused in 3-D

An ice shelf (`zice` not 0), a moving bed (`bath`, `SED_MORPH`, an `h` with a time),
`NBQ_MASS`, no `zeta`. The options come from the attributes
`CPP_options` and `CPP-options`; one with a `!` before it was off. In every run: no longitudes and latitudes, `mesh.crop_bbox`,
`data.ncinput_w`, `mode.var_w`, `mode.w_positive`, `mode.w_source: file`, `mode.sigma_layer` (also `0`), `mode.sigma_mean`.

A calendar the decoder does not know (`proleptic_julian` of runs with `time_ref = -2`) stops the opening with the message of xarray.

## Seeds in shallow water with a tide

A seed depth counts from the surface of the moment, and the count of seeds below the floor in the log takes the floor in
the first record of the run (`seedcheck.first_stretch`). With
4 m of water and a tide of 2 m a seed in the lowest quarter can lie below the floor at low water; it then does not move, and
keeps its place below the floor when the water rises.

Tests: `tests/test_roms_reader.py`, files from `tests/_roms_files.py`.
