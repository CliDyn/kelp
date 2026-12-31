# MITgcm support (exact Arakawa C-grid path): start here

> **Covers:** what `mesh.type: mitgcm` does, the shortest way to a working run, limits in short, and the index of the pages of this guide.
> **Does not cover:** the general option reference ([configuration.md](configuration.md)), the side-flux interpolation formulas ([velocity_interpolation.md](velocity_interpolation.md) §8), the physics-module rules shared by every C-grid mesh ([cgrid_modules.md](cgrid_modules.md)), writing another C-grid reader ([writing_a_cgrid_reader.md](writing_a_cgrid_reader.md)), or MITgcm file preparation recipes (skill `kelp-mitgcm`).
> **Code:** `src/kelp/readers/mitgcm/reader.py:MitgcmReader`, `src/kelp/readers/mitgcm/_grid.py:load_grid`, `src/kelp/readers/mitgcm/_grid.py:build_mesh`, `src/kelp/readers/mitgcm/_declare.py`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

**To set up a run:** for ECCO v4r4 follow [mitgcm/ecco_v4r4.md](mitgcm/ecco_v4r4.md). For other output copy `examples/config_mitgcm.yaml` (or one of the 2-D / 3-D configurations in [mitgcm/inputs.md](mitgcm/inputs.md) §2), point `mesh.meshpath` at a single grid file (NetCDF or Zarr) and `data.ncinput` at joined `mnc` or `xmitgcm` velocity files (`numerics.uv_interp` becomes `side` automatically), set `data.time_averaging` explicitly (`mean` for diagnostics averages, `instant` for state files/snapshots; for means stamped at the centre of their window `data.time_stamp` and `data.time_window` instead), and check `kelp info config.yaml`. For a 3-D run find out first how the layers of the model moved ([mitgcm/moving_layers.md](mitgcm/moving_layers.md) §11): no file tells it.

| Question | Page |
|---|---|
| `mnc` and `xmitgcm` files, grid variables, merging split grids, preparing files (box crop, metre grids), velocity/scalar files, YAML examples | [mitgcm/inputs.md](mitgcm/inputs.md): §2 |
| Grids of several tiles: llc (ECCO v4), cubed sphere; the pole; some tiles alone | [mitgcm/tiles.md](mitgcm/tiles.md): §10 |
| Layers that stretch with the sea surface (r\*), `mesh.moving_layers`, `ETAN`, `UVELMASS`/`VVELMASS`, what depth means | [mitgcm/moving_layers.md](mitgcm/moving_layers.md): §11 |
| ECCO v4r4 from the published files to a run | [mitgcm/ecco_v4r4.md](mitgcm/ecco_v4r4.md): §12 |
| Time stamps (diagnostics averages vs snapshots, means stamped at the centre, `time_stamp`/`time_window`, bare seconds, `xmitgcm` `iter` warning, steady flow, multi-file epochs) | [mitgcm/time_stamps.md](mitgcm/time_stamps.md): §3 |
| 3-D z-levels, continuity W, 3-D mixing, output longitudes, scalar sampling | [mitgcm/vertical_and_sampling.md](mitgcm/vertical_and_sampling.md): §4, §5 |
| Physics modules on MITgcm and NEMO C-grids (2-D/3-D table, cell scalars, bed, coast, beaching, sea ice, oil, icebergs) | [cgrid_modules.md](cgrid_modules.md) |
| Limits, caveats, and all grid, config, data-file, and record refusals | [mitgcm/refusals.md](mitgcm/refusals.md): §7, §8 |
| Synthetic test suite and checks on real MITgcm output | [mitgcm/validation.md](mitgcm/validation.md): §9 |
| What the path does | this page: §1 |

The sections keep their numbers over all pages.

## 1. What the path does

`mesh.type: mitgcm` reads a longitude-latitude, stretched or rotated MITgcm grid,
or one of several tiles (llc, cubed sphere), as an unstructured mesh of quadrilateral cells with the
normal velocities U and V on the cell sides (`numerics.uv_interp: side` is set
automatically from `mesh.type: mitgcm`, with no extra option). Nothing is
averaged onto cell centres and no vector rotation is needed:

- **Mesh.** Corner nodes are the grid corners `XG` and `YG`. Cell `(j, i)` has
  corner `(j, i)` at its south-west corner, `U (j, i)` on its west side, and
  `V (j, i)` on its south side. The mesh holds every wet cell that has all four
  sides, followed by one ring of dry land cells around the wet region (excluding
  pole cells and non-convex quadrilaterals).
- **Flux interpolation.** Inside each cell, particles move in index space from
  the model's side transports `U * dyG * drF * hFacW` and
  `V * dxG * drF * hFacS`, using the model's face lengths and areas
  ([velocity_interpolation.md](velocity_interpolation.md) §8, [nemo.md](nemo.md) §1). Flow through a closed side is
  zero.
- **2-D and 3-D.** 2-D runs (`mode.Fdrift2D: true`) track on the top level.
  3-D runs (`mode.Fdrift3D: true`) track on z-levels with partial bottom cells
  (`hFacC`, `hFacW`, `hFacS` at rest). With `mesh.moving_layers: rstar` all layers
  stretch with the sea surface ([mitgcm/moving_layers.md](mitgcm/moving_layers.md) §11).
- **Several tiles.** The tiles are joined by the positions of their corners, turned ones
  included. The next point is about grids of one array ([mitgcm/tiles.md](mitgcm/tiles.md) §10).
- **Regional boxes and global grids.** Periodicity in longitude is recognised
  automatically from the grid file without a configuration key: if the
  great-circle distance from the last corner column to the first matches
  `dxG[:, -1]` within 2 % and leads onward rather than back across the domain,
  the last column shares its eastern sides and corners with the first column.
  Otherwise the domain is open in longitude. All grid and velocity arrays are
  cut to the `(ny, nx)` size of `hFacC` (even when joined `mnc` files carry an
  extra column and row, because that extra slice holds values from the opposite
  side of the domain). Consequently, the last row of cells never has a known
  north side and is left out; on a non-periodic box, the last column has no
  known east side and is left out as well. The layout line printed by
  `kelp info` and written to the output attribute `mesh_layout` states the
  grid size, periodicity, and how many wet cells were left out.
- **Open boundaries.** Where the grid file carries `maskInC` (runs with
  `pkg/obcs`), water cells with `maskInC == 0` lie outside the open boundary
  and are omitted from the mesh (not added to the dry ring). Without
  `maskInC` nothing tells an open boundary of the model from the edge of a
  cut-out, and in the boundary cells the model does not close continuity: the
  vertical velocity that KELP derives there would be false (on a published
  regional run up to 4.5 cm/s, enough to carry surface particles to the bed).
  So the wet cells of the first row, and of the first column on a non-periodic
  box, are left out as well, and the layout line says how many. For a cut-out
  whose first row and column are ordinary cells, add a `maskInC` that is 1
  everywhere to keep them. A particle that
  crosses an open boundary leaves the mesh and ends `OUTSIDE` (`OUT_OF_BOUNDS`
  or `INTERPOLATION_FAILED` if a Runge-Kutta stage leaves first).
- **Land.** Land has zero velocity, and no flow crosses a closed side. A step of
  finite length can still cut the corner of a coast: in runs of 44 days with 5000
  particles this happened to none at the surface and to 1-3 in 3-D; it is more
  frequent for seeds placed exactly on a coastal side (12 % in 10 days). Such
  a particle ends `OUTSIDE` at its step-start position; with
  `numerics.beaching` enabled (`criteria: [on_failure]`), it strands as
  `BEACHED` there instead ([beaching.md](beaching.md) sections 6 and 7). The dry-ring, closed-side, and coast rules
  are the same as on every C-grid mesh ([nemo.md](nemo.md) section 1 and [cgrid_modules.md](cgrid_modules.md) section 3).
- **Geometry check and poles.** Corner distances (on a sphere of radius
  6 370 km) are checked against `dxG` and `dyG` at mesh load (median relative
  difference below 2 %), which catches Cartesian grids, index coordinates, and
  mismatched grid files. If any wet cell touches or spans a pole of the run's
  frame, the load is refused: set `mesh.rotation: fesom2` (or custom Euler
  angles `[alpha, beta, gamma]`) to rotate the corner points away from the
  poles. Velocities remain normal to cell sides in the rotated frame and
  trajectory output is always geographic ([coordinate_frame.md](coordinate_frame.md)).
- **Integrators.** Euler, RK2, and RK4, discrete or time-interpolated
  (`numerics.temporal_interp: true`), forward or backward. Leaving
  `numerics.elem_search` unset selects `walk` automatically in 2-D and 3-D with
  bit-identical results to `local` (writing `elem_search = "walk"` and
  `restart_elem`; see [localization.md](localization.md) section 7).
- **In depth.** 3-D: `mode.uv_vertical: layer` (default, u and v constant in a layer) or
  `linear` ([vertical/uv_in_depth.md](vertical/uv_in_depth.md) §2.1).

### Limits in short

- Grids of one array, or of several tiles in one file with a dimension `tile` or `face`. One file per tile, Cartesian grids, pressure coordinates, ice shelves, `mesh.crop_bbox`, and raw `.data`/`.meta` files are refused.
- W is computed from continuity, or 0 with `mode.w_source: zero` (`data.ncinput_w`, `mode.var_w` and `mode.w_source: file` are refused). The layers are at rest, or stretch as r\* does with `mesh.moving_layers: rstar`; a free surface that changes the top layer alone is taken at rest, with a small error near the surface.
- `UVELMASS`/`VVELMASS` are read once `mesh.moving_layers` is set.
- 3-D vertical mixing supports constant `diffusion.az_const` or a vertical diffusivity field `diffusion.var_az` (`KPPdiffT`, `KPPdiffS`, `GGL90Kr`, on the upper faces of the layers; [mitgcm/vertical_and_sampling.md](mitgcm/vertical_and_sampling.md) §4). Spatially varying 3-D horizontal mixing runs with `diffusion.scheme: hastings1970` and a cell-centre `var_kh` ([diffusion/varying_in_3d.md](diffusion/varying_in_3d.md)).
- Physics modules follow the shared C-grid rules ([cgrid_modules.md](cgrid_modules.md)). Full limits and refusals: [mitgcm/refusals.md](mitgcm/refusals.md) §7, §8.
