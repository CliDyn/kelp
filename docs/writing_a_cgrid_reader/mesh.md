# Writing a C-grid reader: the mesh and `SideGrid`

> **Covers:** building `Mesh`, `SideGrid`, `ZLevelSides` and `TerrainSides` in `load_mesh`, sign conventions, seams, folds, tile joints, `closed_sides`, open edges, and the optional dry ring.
> **Index of the guide:** [writing_a_cgrid_reader.md](../writing_a_cgrid_reader.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/core/side_grid.py:SideGrid`, `src/kelp/core/side_grid.py:ZLevelSides`, `src/kelp/core/side_grid.py:coast_cells`, `src/kelp/core/side_grid.py:check_side_grid`, `src/kelp/readers/_sides.py:compact_sides`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

## 1. What `load_mesh` delivers, step by step

Build the `Mesh` and its `SideGrid` in this order inside `load_mesh(mesh_cfg)`. A reader that needs more than the `mesh:` section names it: with the parameters `mode_cfg` or `data_cfg` in the signature it gets the sections `mode:` and `data:` as well (`kelp.readers.load_run_mesh`, which every entry of a run calls; `lonlat_centre` finds land in the first record of `data.ncinput`).

**A short way for one raster.** When the corners of all cells lie on one array of rows and columns, `kelp.readers._raster.build_raster_mesh` does the steps 1 to 10 except for the reader's own state: give it a `RasterGrid` (corners, wet and land cells, side lengths, areas, interfaces) and a function that returns the levels and lowest thicknesses of cells and sides. The readers `mitgcm`, `oceananigans`, `mom6`, `lonlat_centre` and `roms` are built on it ([../dev/readers/cgrid.md](../dev/readers/cgrid.md)). For cells that do not lie on one raster, `build_quad_mesh` of the same file does the same steps from a `QuadGrid`: the four corners and the four side places of every cell, and, where the sides have no common positive direction, their signs (the reader `icon` cuts triangles into such cells: [../dev/readers/icon.md](../dev/readers/icon.md)). `kelp.readers._records` has the helpers that open files and join them along time. By hand the steps are:

1. **Corner nodes.** Collect the unique corner nodes referenced by the cells as 1-D `float64` arrays `nodes_lon` and `nodes_lat` in degrees, and `depth` in metres positive downward (`np.zeros(n_nodes)` if no node depth is available).
2. **Cells and corner order.** Assemble `elem_nodes` of shape `(E, 4)` and dtype `int32` with all wet cells first (`0 .. n_wet - 1`) and any dry cells after them (`n_wet .. E - 1`). List the four corners of every cell in the order **SW, SE, NE, NW** in the cell's own `(xi, eta)` axes. Validate convexity with `kelp.core.mesh.validate_quad_convexity(elem_nodes, nodes_lon, nodes_lat)` (convex quadrilaterals are a mesh contract for containment).
3. **Side ids and signs.** For each wet cell, identify the four storage points of its sides in the order **W, E, S, N** and the sign (`+1` or `-1`) that turns each stored speed into the cell's own `+xi` or `+eta` direction. Call `kelp.readers._sides.compact_sides(point_ids, signs, n_ring)` to obtain `cell_sides`, `cell_side_sign`, and `used`.
4. **Widths and areas.** Gather the model's side lengths into `side_width` `(S,)` `float64` (metres) and cell areas into `cell_area` `(E,)` `float64` (m^2). In 2-D, `side_width` may be empty (`np.empty(0)`) to use plane edge lengths, and `cell_area` may be empty. In 3-D, `cell_area` is required, and `w_from_side_fluxes` needs `side_width` too.
5. **Levels and partial bottom cells.** Build `cell_levels` `(E,)` `int32` holding the count of wet layers per cell (`1` for a wet 2-D cell, `0` for dry cells). For a 3-D z-level mesh, construct `ZLevelSides(zw, cell_bottom_e3, side_kb, side_e3, cell_metres)`:
   - `zw` `(K + 1,)` `float64`: reference layer interface depths in metres, positive down, strictly increasing.
   - `cell_bottom_e3` `(E,)` `float64`: thickness of each cell's deepest wet layer (`0.0` in dry cells).
   - `side_kb` `(S,)` `int32`: the single layer index where a side's thickness differs from the reference layer (`-1` if none). For partial bottom cells, this is the lowest level at which the side is open (`side_levels - 1`, or `-1` where closed).
   - `side_e3` `(S,)` `float64`: thickness of the side at level `side_kb` (the smaller thickness of the two adjacent cells there; not read where `side_kb == -1`).
   - `cell_metres`: `"shrunk"` (the partial bottom cell spans its own thickness `cell_bottom_e3` in metres) or `"porous"` (it spans the full reference layer in metres).
6. **Element centres.** Compute `elem_center_lon` and `elem_center_lat` `(E,)` `float64` in degrees. Unwrap longitudes around the first corner before averaging so cells crossing the antimeridian do not average to the opposite side of the globe.
7. **Node-to-element adjacency.** Call `kelp.core.mesh.build_node_to_elems(n_nodes, elem_nodes)` (note that `n_nodes` is the first argument).
8. **Create `Mesh` and attach `SideGrid`.** Construct `Mesh(...)` and assign `mesh.sides = SideGrid(..., closed_sides=...)`, where `closed_sides` is a required `(S,)` `bool` array marking every side that carries no flow at any level (land behind the side, with or without a dry cell in the mesh). In 3-D, set `mesh.sigma = sides.vertical.nominal`: the interfaces `zw` of a `ZLevelSides`, those of the deepest cell for layers that follow the bottom (`kelp.readers._sides.follow_the_bottom` sets both); `kelp.side_checks.check_layout` refuses a 3-D mesh where they differ.
9. **Validate the side grid.** Call `kelp.core.side_grid.check_side_grid(mesh.sides, elem_nodes)`.
10. **Save reader state and build spatial search.** Store the reader's private index maps (such as `used` and cell indices) in `mesh.reader_data`, and call `kelp.core.mesh.build_search(mesh)` before returning `mesh`.

---

## 2. `SideGrid` and `ZLevelSides` fields

Both dataclasses live in `kelp.core.side_grid` and are frozen. Their arrays are shared without copying and must not be mutated after construction.

### `SideGrid`

| Field | Shape | Dtype | Unit | Meaning |
|---|---|---|---|---|
| `cell_sides` | `(E, 4)` | `int32` | — | Side ids of each cell in order `(W, E, S, N)`; `-1` in dry cells (`e >= n_wet`). |
| `cell_side_sign` | `(E, 4)` | `int8` | — | `+1` or `-1` in wet cells, `0` in dry cells; `cell_side_sign[e, k] * u[side]` is the speed along the cell's `+xi` (W, E) or `+eta` (S, N) axis. |
| `side_width` | `(S,)` or `(0,)` | `float64` | m | Model side lengths; empty in 2-D falls back to plane edge lengths. Positive and finite on every side of a wet cell. |
| `cell_area` | `(E,)` or `(0,)` | `float64` | m^2 | Model cell areas; required when `vertical` is set. Positive and finite on every wet cell. |
| `cell_levels` | `(E,)` | `int32` | — | Number of wet layers in each cell (`>= 1` for `e < n_wet`, `0` for `e >= n_wet`). |
| `n_wet` | scalar | `int` | — | Count of wet cells (`1 <= n_wet <= E`); wet cells occupy indices `0 .. n_wet - 1`. |
| `closed_sides` | `(S,)` | `bool` | — | `True` where a side carries no flow at any level (land behind it, with or without a dry cell in the mesh). A single-cell side with `closed_sides == False` is an open edge of a regional mesh. |
| `vertical` | `ZLevelSides`, `TerrainSides` or `None` | — | — | Vertical level geometry; `None` for a 2-D mesh. |
| `moving` | `MovingLayers` or `None` | — | — | Set when the data are opened, not here: the layers move with the sea surface, and `vertical` is their state at rest ([records.md](records.md) §8). |

`SideGrid.n_sides` is a cached property giving `S`, the length of the side axis of every velocity record. `SideGrid.side_cells` is a cached `(S, 2)` `int32` array with the wet cells of every side, `-1` in the second place where a side has one cell only.

`SideGrid.az_columns` is a cached property (3-D only; raises `ValueError` when `vertical is None`) returning `(z, floor)` as C-contiguous `float64` arrays for vertical diffusivity (`VelocityField.az`):

- `floor` `(E,)`: each wet cell's actual sea-floor depth `zw[cell_levels[e] - 1] + cell_bottom_e3[e]`, and `0.0` in dry cells;
- `z` `(M,)`: `vertical.zw`, with `deepest = floor.max()` appended when `deepest - zw[-1] >= 1e-3 m` so a bottom cell thicker than the last reference layer still has an interface at or below its floor. With layers that follow the bottom (`TerrainSides`) `z` is `(K + 1, E)`, the interfaces of each cell, and the floor is the last of them.

### `ZLevelSides`

| Field | Shape | Dtype | Unit | Meaning |
|---|---|---|---|---|
| `zw` | `(K + 1,)` | `float64` | m | Reference layer interface depths, positive downward, strictly increasing (`K >= 1`). Must match `mesh.sigma`. |
| `cell_bottom_e3` | `(E,)` | `float64` | m | Thickness of each cell's lowest wet layer (`cell_levels[e] - 1`); positive and finite for wet cells, `0.0` for dry cells. |
| `side_kb` | `(S,)` | `int32` | — | The single level index (`0 .. K - 1`) where a side has thickness `side_e3` instead of `zw[k + 1] - zw[k]`; `-1` means reference thickness at all levels. |
| `side_e3` | `(S,)` | `float64` | m | Thickness of side `i` at level `side_kb[i]` (finite and `>= 0`; positive where two adjacent cells are open to each other at that level). |
| `cell_metres` | scalar | `str` | — | Depth-in-metres convention in a partial bottom cell: `"shrunk"` or `"porous"`. Written to 3-D trajectory outputs as `partial_cells`. |

### `TerrainSides`: layers that follow the bottom

For a model with terrain-following layers every wet cell has all `K` layers, each with a thickness of its own; a side is open in all layers or closed.

| Field | Shape | Dtype | Unit | Meaning |
|---|---|---|---|---|
| `cell_h` | `(K, E)` | `float64` | m | Thickness at rest of the layers of every cell, layer 0 at the top. Above `0` in dry cells too: in them the depth of a particle is measured that ended on land. |
| `side_h` | `(K, S)` | `float64` | m | Thickness at rest of the layers of every side, as the model makes its transports (often the mean of the two cells); above `0` on open sides. |

Build the mesh without levels (`zw=None` in `kelp.readers._raster.build_raster_mesh`), then call `kelp.readers._sides.follow_the_bottom(mesh, cell_h, side_h)`: it sets `cell_levels`, `sides.vertical`, `mesh.sigma` (a nominal axis), `mesh.vertical_coord = "terrain"` and `mesh.depth`, and checks the result. Declare `vertical=lambda options: "terrain"` ([declaration.md](declaration.md) §10). W, the stretch of moving layers and the closed surface come from the functions of [records.md](records.md) unchanged.

A particle that crosses a side stays in its layer, so its depth in metres steps where the bottom slopes. Physics modules (including icebergs and means over the water column) run as [capabilities.md](../capabilities.md) says. Refused, before any output: `mode.sigma_layer` (0 too: in the files that may be the layer at the bed) and `mode.sigma_mean`.

---

## 3. Sign convention

Every quadrilateral cell has its own local logical coordinates `xi` and `eta` in `[0, 1] x [0, 1]`. Corner indices in `elem_nodes[e]` run counter-clockwise in `(xi, eta)`: corner 0 is SW `(0, 0)`, corner 1 is SE `(1, 0)`, corner 2 is NE `(1, 1)`, and corner 3 is NW `(0, 1)`. The side positions in `cell_sides[e]` and `cell_side_sign[e]` are constants `W, E, S, N = 0, 1, 2, 3` in `kelp.core.side_grid`:

```text
        NW (3) ---- N (side 3) ---- NE (2)
          |                           |
          |          + eta            |      elem_nodes[e]     = (SW, SE, NE, NW)
      W (side 0)     |___ + xi    E (side 1) cell_sides[e]     = (W, E, S, N)
          |                           |      cell_side_sign[e] = (sW, sE, sS, sN)
        SW (0) ---- S (side 2) ---- SE (1)
```

For each side `k` of cell `e`, `cell_side_sign[e, k] * u[cell_sides[e, k]]` is the velocity component along the cell's own `+xi` axis (for `W` and `E`) or `+eta` axis (for `S` and `N`).

Because `+xi` points out through `E` and in through `W`, and `+eta` points out through `N` and in through `S`, the outward normal sign of side position `k` is `-1` for `W` and `S`, and `+1` for `E` and `N`. Whenever two wet cells share a side id `i`, the product `outward[k] * cell_side_sign[e, k]` must have **opposite signs** in the two cells: water leaving one cell through side `i` enters the neighbouring cell through side `i`.

---

## 5. Seams, folds, and tile joints

A seam (periodic wrap), a bipolar fold, or a joint between rotated tiles requires no special code in the kernel:

- **Shared corner nodes.** Both cells across the joint must reference the same two corner node ids in `elem_nodes` (no coincident duplicate nodes).
- **One side id.** In `point_ids`, both cells must pass the same canonical point id for the shared side. Where a model stores a side twice (in a halo column, on a fold row, or on two tile edges), map every copy to the canonical point before calling `compact_sides`.
- **Sign where axes turn round.** Whenever the local axis of the neighbouring cell points opposite to the canonical stored velocity on that side (for example, north-to-north across a bipolar fold, or west-to-west between rotated tiles), set `cell_side_sign` to `-1` in the cell whose axis is reversed. Because all sides live in one flat array `u (S,)`, a side that is an east (`+xi`) side of one tile and a south (`+eta`) side of another works naturally with one id and the matching sign (`+1` or `-1` so their outward signs are opposite).
- **Two kinds of fold in one raster.** `RasterGrid.fold` is for a fold through the last row of corners: two halves of a row of sides are one. With `fold_in_cells` the fold runs through the centres of the last row of cells: each of these cells is stored twice, the mesh takes the first copy, and the place of its north side is the south side of its mirror with the sign `-1`. `kelp.readers._raster.is_folded` tells from the places of a row whether it is folded; do not rely on an attribute.
- **Side identity is by point id, not by corner nodes.** Beside a dry pivot of a T-fold, two distinct dry faces can share the same two corner nodes and keep two separate side ids. `check_side_grid` allows two single-cell sides on one geometric edge only when `closed_sides` marks both of them as closed; everywhere else two ids on one edge raise `ValueError`.

---

## 6. Shore, open edges, and the optional dry ring

A side that belongs to only one wet cell is either a **closed shore** (adjacent to land) or an **open boundary** (adjacent to the edge of a regional domain or crop). The topology alone cannot distinguish them, so the reader decides via `SideGrid.closed_sides`:

- Set `closed_sides` (`(S,)` `bool`) to `True` on every side closed at all levels, and `False` on every open side (both interior sides and open-boundary edges).
- Set `u` to `0.0` on every closed side (and at every closed level in 3-D) in `read_velocities`.
- Many models store as many U and V points as cells, so the last row or column of sides is in no array. Add these sides yourself: as closed sides with speed 0 where the model has a wall, or leave the outermost cells out so that every cell has its four sides.
- Leave open-boundary sides with their model velocity. A particle that crosses an open edge leaves the mesh and becomes `OUTSIDE` (`OUT_OF_BOUNDS` or `INTERPOLATION_FAILED` if an RK stage leaves first).

**What depends on `closed_sides`.** `kelp.core.side_grid.coast_cells(sides, elem_nodes)` (called by `core/mesh.py:build_boundary_info`) derives two per-cell boolean flags from `closed_sides`: `at_side` (`mesh._elem_is_coastal`: wet cells with a closed side, used by `coastal_element` and `stochastic` beaching) and `near` (`mesh._elem_touches_coast`: wet cells that touch a closed side by a side or corner and have no open edge of their own, used by `on_failure` beaching for steps leaving the mesh, unless their line meets an open edge first). In addition, `kelp.engine.coast.water_neighbors` reads `closed_sides` to separate closed coasts from open edges for iceberg coast sliding, 3-D horizontal diffusion kick rejection, and checking steps that cross land ([beaching.md](../beaching.md) section 7). A wrong `closed_sides` mask therefore produces wrong boundary behaviour without failing `check_side_grid`:

- marking an open boundary edge as closed causes `on_failure` beaching to strand particles that exit through that open boundary, causes icebergs to slide along it instead of leaving, and causes 3-D horizontal diffusion kicks across that edge to be rejected instead of exiting;
- leaving a closed coast at the raster border (where there is no dry cell) marked `False` causes 3-D horizontal diffusion kicks across that wall to lose particles as `OUTSIDE` instead of rejecting them, lets icebergs leave through that wall, and prevents `on_failure` beaching from stranding particles pushed over that wall.

**Dry cells (optional ring).** Dry cells (`cell_levels[e] == 0`, placed at `n_wet .. E - 1`, `cell_sides = -1`, `cell_side_sign = 0`) are optional. The kernel returns `(0, 0, 0, True)` inside any dry cell, so a particle or RK stage that enters one reads zero velocity instead of failing immediately. A reader may append one ring of dry cells around the wet ocean (as `NemoReader` and `MitgcmReader` do), include all land cells of its grid as dry cells (as `tests/_side_reader.py` does), or omit dry cells altogether (`n_wet == E`). Never place dry cells outside an open boundary edge, or particles that should exit as `OUTSIDE` will stall there with zero velocity.
