# Oceananigans output

> **Covers:** `mesh.type: oceananigans`: what to write from the model, how the files are read, layers that move with the sea surface, the clock and means, all messages, limits, why single tracks differ from the model's own particles.
> **Does not cover:** every key of the configuration ([configuration.md](configuration.md)), physics modules on such a mesh ([cgrid_modules.md](cgrid_modules.md)), the interpolation formulas ([velocity_interpolation.md](velocity_interpolation.md) §8).
> **Code:** `src/kelp/readers/oceananigans/reader.py:OceananigansReader`, `src/kelp/readers/oceananigans/_grid.py:load_grid`, `src/kelp/readers/oceananigans/_grid.py:build_mesh`, `src/kelp/readers/oceananigans/_declare.py`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

**To set up a run:** write the output as in §2, copy `examples/config_oceananigans.yaml`, set `data.time_averaging` (`instant` for
snapshots, `mean` for averages), and read the lines `mesh layout:` and `moving layers:` of `kelp info config.yaml`.

| Question | Section |
|---|---|
| What does the reader do? | §1 |
| What must the model write? | §2 |
| Which keys do I set? | §3 |
| Do the layers move with the sea surface? | §4 |
| How do I give the run dates? What about means? | §5 |
| A run is refused or warns | §6 |
| Why do single tracks differ from the model's own particles? | §7 |
| What is not supported, what was tested | §8 |

## 1. What the reader does

[Oceananigans](https://github.com/CliMA/Oceananigans.jl) is an ocean model in Julia. The reader takes its NetCDF output on
a grid of the sphere with a sea floor (`ImmersedBoundaryGrid`), from version 0.96 on:

| Grid of the model | Note |
|---|---|
| `LatitudeLongitudeGrid` | a region or around the Earth |
| `TripolarGrid` | the whole Earth, with each of its three folds (`UPivot`, `TPivot`, `FPivot`) |
| `RotatedLatitudeLongitudeGrid` and other curvilinear grids (`OrthogonalSphericalShellGrid`) | a region; the places of all points stand in the file |


- **Cells.** The cells of the run are the cells of the model. The velocities stay on the sides of the cells, where the model has
  them (`numerics.uv_interp: side` is set by itself). Nothing is averaged to the cell centres. The file holds all faces of the
  grid, so no row or column is lost.
- **Vertical.** Depth is positive down. The file has the deepest layer first; the reader turns the layers over. The lowest cell is
  partial where the floor cuts it. A side is as thick as the thinner one of its two cells.
- **Vertical velocity.** It is computed from the fluxes through the sides, as the model computes its own. The `w` of the
  files is not read.
- **2-D runs** use the top level. A file with one level is enough for them.
- **Outer edge.** The model writes a wall and an open boundary alike. The reader takes an outer side as **open** when water crosses
  it in one of up to six records of the file `mesh.meshpath` (the first, the last and some between), else as a **wall**. A particle that leaves through
  an open side ends as `OUTSIDE`.
- **Around the Earth.** Columns that close around the Earth are recognised by themselves.
- **The fold in the north.** The last row of a tripolar grid is folded: its two halves lie side by side. The reader finds this from the
  places of the points, and particles cross the fold like any other side. Where the fold runs through the centres of the cells (`UPivot`, the
  default of the model, and `TPivot`), the file holds each cell of the last row twice; the mesh has it once, and the line `mesh layout:` says
  `half of the last row of cells is a copy`. The two poles of the grid must lie on land, as they do in the model's own set-ups.
- **Curvilinear grids.** `u` and `v` are the speeds along the rows and columns of the grid, not to the east and north; the reader knows this.
  Seeds and output are in longitude and latitude as always.

`kelp info` and the run print how the grid was read, for example:

```
15 x 20 cells (rows x columns), 4 levels, walls: south, north; open: east; layers move with eta (r axes); origin 2024-01-01T00:00:00 (start_date of the file)
```

The output holds the same line in its attribute `mesh_layout`. A second line, `Velocity:`, names the variables taken as u and v and their file.

## 2. What the model must write

```julia
outputs = merge(model.velocities, model.tracers, (; eta = model.free_surface.displacement))
simulation.output_writers[:kelp] = NetCDFWriter(model, outputs;
    filename = "ocean3d.nc",
    schedule = AveragedTimeInterval(1day),          # or TimeInterval(1hour) for snapshots
    global_attributes = Dict("start_date" => "2024-01-01T00:00:00"))
```

| In the file | Why | How |
|---|---|---|
| `u`, `v` of all layers, on the cell sides | the flow | `model.velocities`; no averages to other places, no part of the grid (`indices`) |
| the grid with side lengths and `bottom_height` | cells, floor | the defaults of the writer: `include_grid_metrics = true`, `with_halos = false` |
| `eta` | the layers move with the sea surface (§4) | `eta = model.free_surface.displacement` in the outputs; the files belong to `data.ncinput` |
| `start_date` | dates in the output, seasons, light, forcing from other files | `global_attributes`, or later `mesh.time_origin` (§5) |
| tracers | only when they are sampled or a physics module reads them | `model.tracers` |
| vertical diffusivity `κc` (or `κᶜ`) | only when `diffusion.var_az` is used | diffusivity of the closure at `(Center, Center, Face)` (`z_aaf` or `r_aaf`) |

**On a tripolar or another curvilinear grid** version 0.120 of the model stops with a `DimensionMismatch` when
`model.free_surface.displacement` itself is written. Write it as a flat field:

```julia
@inline top(i, j, k, grid, η) = @inbounds η[i, j, grid.Nz + 1]
eta = KernelFunctionOperation{Center, Center, Nothing}(top, model.grid, model.free_surface.displacement.data)
outputs = merge(model.velocities, model.tracers, (; eta))
```

The writer splits long output into parts (`_part1.nc`, `_part2.nc`). Give all of them as a glob or a list. The format JLD2 is not
read.

## 3. Keys

| Key | Value |
|---|---|
| `mesh.meshpath` | one output file with the grid; usually the first data file. For a run with open boundaries take a file in which water crosses them |
| `mesh.moving_layers` | `auto` (default) or `off` (§4) |
| `mesh.time_origin` | the date of second 0 of the model clock, for files without one (§5) |
| `mesh.rotation` | `fesom2` for particles north of about 60 degrees, and always for a tripolar grid ([coordinate_frame.md](coordinate_frame.md)). It puts the pole of the run's frame on Greenland and its opposite on Antarctica. In an ocean with other coasts give three angles `[lon + 90, 90 - lat, -90]` for a place `lon`, `lat` that is land, with land opposite to it too |
| `data.ncinput` | a file, a glob or a list. It holds `u`, `eta`, and normally `v` and the tracers |
| `data.ncinput_v` | only when `v` has files of its own |
| `data.ncinput_scalars` | tracers, `var_kh`, or `var_az` in other files, at the same times and cells |
| `data.time_averaging` | `instant` for snapshots, `mean` for averages (§5) |
| `data.ts_convention` | `teos10` when the model runs with the TEOS-10 equation of state: its temperature and salinity are then Conservative Temperature and Absolute Salinity |
| `mode.var_u`, `mode.var_v`, `mode.var_eta` | only for names other than `u`, `v`, `eta` (or the Greek letter that the model uses for the sea surface) |
| `mode.sample_vars` | tracers at the cell centres, for example `[T, S]`; the value belongs to the cell the particle is in; in 3-D it is linear in depth between the centres of the layers of this cell, not interpolated from cell to cell |
| `mode.uv_vertical` | `layer` (default): `u` and `v` are constant in a layer; `linear`: straight lines between the centres of the layers (§7) |
| `numerics.sample_interp` | only `nearest` has a meaning of its own: tracers with the value of the layer. `barycentric` and `idw` give a warning |

An example to copy is `examples/config_oceananigans.yaml`.

## 4. Layers that move with the sea surface

With a `MutableVerticalDiscretization` the layers of the model become thicker when the sea surface rises (z-star). The
vertical axes in the file are then called `r_aac` and `r_aaf`, otherwise `z_aac` and `z_aaf`. In a 3-D run KELP moves its layers too:

- The stretch of a column is `J = 1 + eta / H`, with the depth `H` of the floor. All layers of the column are stretched by it.
- A side is stretched by the plain mean of `eta` in its two cells over the depth of the side. That is the rule of the model.
- The vertical velocity is the flow *through* the moving layers. It is 0 at the surface and at the floor.
- **Every depth in metres is the depth below the moving surface**, in the seeds and in the output. What this means for seeds, for the
  floor and for statistics is the same as for NEMO: [nemo/moving_layers.md](nemo/moving_layers.md) §4a, "What depth means" and
  "What changes elsewhere".

The run prints `moving layers: J from ... to ... (6 of ... records), side thickness: column rule, plain mean of eta; J = thickness of the layers over that at rest`.

| Vertical axis | `eta` in `data.ncinput` | `mesh.moving_layers` | Layers |
|---|---|---|---|
| `r_...` | yes | `auto` | move |
| `r_...` | no | `auto` | at rest, with a warning: the transports are off by about `eta / H` |
| `r_...` | any | `off` | at rest |
| `z_...` | any | any | at rest, as in the model |

`eta` is searched in the files of `data.ncinput` only, not in `data.ncinput_scalars`. A 2-D run never moves its layers.

## 5. Clock and means

**Dates.** The model counts seconds. The reader makes dates of them when the file has the global attribute `start_date` or the
configuration has `mesh.time_origin: "2024-01-01T00:00:00"`. Without either the run works with seconds: use
`time.start_time_idx`, not `time.start_date`. A model with a clock of dates writes dates itself; then both are not needed.

**Snapshots** (`TimeInterval`, `IterationInterval`) are stamped with their own time: `data.time_averaging: instant`.

**Means** (`AveragedTimeInterval`) are stamped at the **end** of their window: `data.time_averaging: mean`. KELP then moves each
record to the middle of its window, by the length of the window that the file declares (`time_averaging_window`). So a single mean,
means over one day written every five days, and the mean behind a missing record all lie where they belong; between two
records the speeds are interpolated in time. A run that reads over a missing record needs `data.fill_gaps: true`. One thing is special:

- **The first record is no mean.** The writer puts a snapshot of the start there. The reader leaves it out and prints
  `means over 1 day, stamped at the end; the first record (...) is left out`. The index 0 of `time.start_time_idx` is then the first
  mean. When you give only a later part of split output, its first record is a good mean but is left out all the same: give all
  parts.

`time_averaging: instant` on a file of means only warns. The tracks are then half a window late, 12 hours for daily means.

## 6. Messages

All messages begin with `Oceananigans reader:` unless the table shows another beginning. Dots stand for names and numbers.

### Refusals about the grid

| Message | Meaning | What to do |
|---|---|---|
| `the names xC, yC, zC are those of Oceananigans before 0.96` | old output without the grid | write it again with a newer version |
| `the grid is a box in metres (x_caa, y_aca): it has no place on the Earth` | a `RectilinearGrid` | not supported |
| `... has no λ_ffa, φ_ffa, the places of the points of a curvilinear grid` | a file cut or written by another program | write it with the model's `NetCDFWriter` |
| `... wet cells lie at a pole of the grid, where its last row bends back on itself` | water at one of the two northern poles of a tripolar grid | there must be land |
| `... wet cells lie at a pole of the run's frame, ...; set mesh.rotation: fesom2` | without `mesh.rotation` the geographic pole is in the water; with `fesom2` this ocean has water in Greenland or opposite to it | `fesom2`, or three angles (§3) |
| `... rows of cells with ... faces, and the last row is not folded: a part of the grid ...` | rows were cut from a tripolar grid | write the whole grid |
| `... columns of cells with ... faces that do not close around the Earth: a box periodic in x, or a part of the grid ...` | columns were cut, or a periodic box | write the whole grid; a periodic box is not supported |
| `... is the file of one rank; join the ranks first` | output of a distributed run | join the files |
| `the file holds halo cells; write it with with_halos = false` | halo cells in the file | write it again |
| `... is not in the file: write it with include_grid_metrics = true` | no side lengths | write it again |
| `bottom_height is not in the file: ...` | as before, or a model without an immersed boundary | a flat floor without `ImmersedBoundaryGrid` is not supported |
| `a part of the grid (indices of the writer) is not supported` | the writer cut the grid | write the whole horizontal grid |
| `a box periodic in longitude or a part of the grid (indices of the writer) is not supported` | a periodic box that does not go around the Earth | not supported |
| `... columns have land above water (an ice shelf): not supported` | an ice shelf | not supported |
| `mode.Fdrift3D: the grid of mesh.meshpath holds ... without both interfaces of each; a 3-D run needs a file with all levels` | a file of one or some levels | give a file with all levels as `mesh.meshpath`, or run in 2-D |

### Refusals about the data and the keys

| Message | Meaning | What to do |
|---|---|---|
| `the speeds of the sea ice cannot be the velocity of the run` | `modules.sea_ice` with `mode: pure` | not supported (§8) |
| `... lies at ...; the reader needs the speeds of the model on the cell sides, ...: write model.velocities` | velocities averaged to the centres | write `model.velocities` |
| `... is not in the files, which hold ...; set mode.var_u` | another name | name the variable |
| `data.ncinput_w is not used by mesh.type oceananigans: W comes from the fluxes of u and v; remove it` | a file of w was given | remove the key |
| `mesh.type oceananigans does not support mode.var_w ...` (also `w_positive`, `sigma_layer`, `sigma_mean`) | keys without a meaning here | remove them |
| `mode.w_source: file: mesh.type 'oceananigans' reads no vertical velocity, ...` | w is computed | remove the key; `zero` is allowed |
| `mesh.crop_bbox is not supported by mesh.type oceananigans; cut the files` | the reader does not crop | remove the key; the run may use the whole grid |
| `the files hold dates (...); remove mesh.time_origin` | two origins | remove the key |
| `mesh.time_origin ... differs from start_date ... of the file; remove the key` | two origins | remove the key |
| `data.time_stamp ... are set, but the time axis carries no calendar dates ...: Give the date of second 0 in mesh.time_origin, or remove the stamp options` | the clock of the model counts seconds | set `mesh.time_origin` (§5) |
| `the file holds only the snapshot of the start, no mean` | a file of means after a very short run | give a longer run |
| `... lies on the sides or corners of the cells; only variables at the cell centres can be sampled` | a sampled variable such as a vorticity or a flux | average it to the centres in the model |
| `the levels of the velocities begin at ... m, those of mesh.meshpath at ... m: files of another grid, or not the top level, which a 2-D run uses` | a cut at some depth, or another run | give the top level, or the right file |
| `water crosses the edge of the grid at ... in the record of ..., but the speeds there are 0 in mesh.meshpath, a wall, ...` | the file says nowhere which edge is open; no water crossed this one in the records of `mesh.meshpath` that were looked at (up to six). Checked at the start in six records, then in every record that is read | give as `mesh.meshpath` a file in which water crosses this edge; one record is enough, for example cut from the same output |
| `... files of another grid` | `mesh.meshpath` and `data.ncinput` are not of one run | give files of one run |
| `the sea surface is no number above the floor in ... cells of the record of ...` | `eta` reaches the floor, or the model blew up | look at the record; `moving_layers: off` hides the problem |
| `diffusion.var_az: ... lies on the layer centres (z_aac)` (or `does not lie at the cell centres`, `is not in the files`) | `diffusion.var_az` is not at `(Center, Center, Face)` on all interfaces | write `κc` (or `κᶜ`) on `z_aaf`/`r_aaf`, or use `az_const` |
| `diffusion.var_az=...: ... wet cells have no value at an interface above their sea floor` | missing values in wet water in a starting record | check the diffusivity field against the grid and times of `u` |

### Warnings

| Message | Meaning | What to do |
|---|---|---|
| `the layers of the model move with the sea surface (r axes), but the files hold no eta: ...` | §4 | write `eta`; in the deep ocean the error is small |
| `cell_methods of ... are 'time: mean' ...` | `data.time_averaging: instant` on a file of means | `mean` (§5) |
| `numerics.diffusion.var_az: ... is a viscosity, the mixing of momentum` | a viscosity (`κu`, `κᵘ`, `ν`) was named as `var_az` | take a tracer diffusivity (`κc`, `κᶜ`) instead |

## 7. Why single tracks differ from the model's own particles

Oceananigans can carry particles itself (`LagrangianParticles`). Do not expect the same tracks from KELP, even with snapshots of every
step:

- **Between the points.** The model interpolates each velocity component linearly in all three directions. KELP uses the fluxes through the
  sides: in a cell each component changes along its own direction only. By default `u` and `v` are constant within a layer, and the flow of KELP
  crosses no closed side and conserves volume in every cell.
- **In depth.** With the default `mode.uv_vertical: layer` this is the largest difference near the surface: in a test with strong shear, starts
  that lay exactly between two layers at 5 m were 0.5 to 1.6 km from the model's particles after a day, starts below 100 m about 3 m.
  The difference has a direction. The speed falls with depth, but it is constant within the top layer. In the test
  KELP took particles in the top 5 m about 5 % too far (52.8 km against 50.5 km in 10 days).
  `mode.uv_vertical: linear` removes most of it: 25 m in place of 1.6 km after a day and 0.7 km in place of 25 km after 30 days at 5 m,
  144 m in place of 260 m after a day on the shelf, and no change at 300 m (medians of the run with moving layers).
  Its price is that water is made or lost inside a layer, below 1 % a day in the mean of the month. Take
  `linear` for tracks near the surface and in strong shear, `layer` for transports and volumes
  (table and numbers: [vertical/uv_in_depth.md](vertical/uv_in_depth.md) §2.1, *Cell sides*).
  The model's particles are one more interpolation, not the truth.
- **Sampled temperature and salinity** are linear in depth in both, but KELP does not interpolate them from cell to cell.
- **At the floor.** The particles of the model do not know that a partial cell is thinner. KELP follows the partial floor.
- **With moving layers** the model carries its particles in the coordinate at rest and does not divide the vertical velocity by the stretch
  of the column. KELP does. The `z` of the model's particles is then not a height: compare `-z` with the depth of KELP divided by `J = 1 + eta / H`.
- **Length of a degree.** KELP takes 111 120 m, the model 111 195 m: the tracks of KELP are 0.1 % faster, metres in a day.
- **Time.** The model uses each of its own steps. KELP reads the records of the file.

A long step can cut a corner of land. Such a particle ends as `outside` where that step began, and the end of the run counts it (`left the water at
the coast`). Take a shorter `numerics.dt` or `rk4`.

Small differences grow with time wherever the flow is turbulent. Compare clouds and statistics, not single tracks. If single tracks are
to be compared, take the open ocean away from the floor and the first day.

## 8. Limits and tests

**Not supported:** boxes in metres; the whole cubed sphere (the NetCDF writer of the model writes single panels only; one panel is read as a region); JLD2 files; a flat floor without an immersed boundary; ice shelves; a box that is
periodic in x and does not go around the Earth; `rk45`, `pchip`, and the other options that no C-grid run has
([cgrid_modules.md](cgrid_modules.md) §1).

**Sea ice.** The reader gives no stream of sea ice: the ice of Oceananigans is a package of its own (ClimaSeaIce.jl), and no published output with it
is known to us to build the reading on and to check it with. An ice drift must lie on the mesh of the run. So `modules.sea_ice`, the ice options of
`modules.oil` and `modules.iceberg` with `ice_stream` do not run on this mesh. Wind, waves and light come from
`reader: cf_latlon` or `reader: healpix` streams as on every mesh ([aux_streams.md](aux_streams.md)); they need dates (§5).

**The other modules** run as on every C-grid mesh ([capabilities.md](capabilities.md)). In 3-D, spatially varying horizontal diffusion (`numerics.diffusion.scheme: hastings1970`) reads a cell-centre `var_kh` from `data.ncinput` or `data.ncinput_scalars` ([diffusion/varying_in_3d.md](diffusion/varying_in_3d.md)). Vertical mixing uses constant `az_const` or the model's diffusivity field `diffusion.var_az` (`κc` or `κᶜ` of the closure at `(Center, Center, Face)`, from `data.ncinput` or `data.ncinput_scalars`, on the times of `u`; a constant background closure used beside it is not in that field). Values on layer centres are refused, viscosities (`κu`, `κᵘ`, `ν`) warn, missing values in wet water at starting records are refused, and `A_z` falls linearly to 0 at each cell's floor ([diffusion.md](diffusion.md) §7). With moving layers (`r_aaf`), the field stays on the interfaces at rest and the kick scales the column by `J`.

**Tested** on the output of a regional case of 30 days with version 0.120, with layers at rest and with moving layers, and on synthetic files with the names, dimensions and attributes that version 0.120 of the model writes
(`tests/test_oceananigans_reader.py`, `tests/test_oceananigans_curvilinear.py`). Tripolar grids with each fold and a rotated grid were tested on own runs of the model of
10 days, the fold also on a published snapshot ([20950679](https://zenodo.org/records/20950679)). Open boundaries, a grid around the Earth, split output, a clock of dates and files of other
versions were tested only in this form. No published Oceananigans files with both currents and a vertical diffusivity were found: `diffusion.var_az` was checked with synthetic files (`tests/test_var_az_side_readers.py`) and on the grid of the regional case with the diffusivity of another model. The numbers stand in
[validation_and_performance.md](validation_and_performance.md) §3.
