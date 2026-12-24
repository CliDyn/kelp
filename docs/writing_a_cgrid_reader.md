# Writing a reader for an Arakawa C-grid model

> **Covers:** how a reader turns a structured C-grid ocean model (normal velocities on cell sides) into an unstructured quadrilateral `Mesh` with `Mesh.sides`, supplies velocity and scalar records, declares its options and hooks, and verifies its topology and sign conventions.
> **Does not cover:** the interpolation equations (see `velocity_interpolation.md` §8), the NEMO and MITgcm user guides (see `nemo.md` and `mitgcm.md`), or the general configuration schema (see `configuration.md`).
> **Code:** `src/kelp/core/side_grid.py:SideGrid`, `src/kelp/core/side_grid.py:ZLevelSides`, `src/kelp/core/side_grid.py:coast_cells`, `src/kelp/core/side_grid.py:check_side_grid`, `src/kelp/readers/_sides.py:compact_sides`, `src/kelp/readers/_sides.py:gather`, `src/kelp/readers/_sides.py:w_from_side_fluxes`, `src/kelp/readers/_sides.py:az_at_interfaces`, `src/kelp/readers/_sides.py:refuse_other_times`, `src/kelp/readers/_sides.py:SideStreams`, `src/kelp/readers/_sides.py:refuse_speeds_on_land`, `src/kelp/readers/_declare.py:ReaderDeclaration`, `src/kelp/side_checks.py:refuse_run`, `src/kelp/side_checks.py:kick_length_warning`, `src/kelp/numerics/side_velocity.py:interp_side_velocity_3d`, `src/kelp/numerics/side_velocity.py:apply_side_kicks`, `tests/_side_reader.py:SideReader`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

A structured C-grid ocean model becomes an ordinary unstructured quadrilateral mesh in KELP. Each cell is a quadrilateral element defined by its four corner nodes, and each normal velocity sits on one of its four sides. Nothing outside `src/kelp/readers/` knows rows, columns, halos, seams, folds, tiles, or model index order; those exist only while the reader builds the mesh and gathers each record.

---

## 1. What `load_mesh` delivers, step by step

Build the `Mesh` and its `SideGrid` in this order inside `load_mesh(mesh_cfg)`:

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
8. **Create `Mesh` and attach `SideGrid`.** Construct `Mesh(...)` and assign `mesh.sides = SideGrid(..., closed_sides=...)`, where `closed_sides` is a required `(S,)` `bool` array marking every side that carries no flow at any level (land behind the side, with or without a dry cell in the mesh). In 3-D, set `mesh.sigma = sides.vertical.zw` so `mesh.sigma` and `sides.vertical.zw` hold the exact same interface table; `kelp.side_checks.check_layout` refuses a 3-D mesh where they differ.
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
| `vertical` | `ZLevelSides` or `None` | — | — | Vertical level geometry; `None` for a 2-D mesh. |

`SideGrid.n_sides` is a cached property giving `S`, the length of the side axis of every velocity record.

`SideGrid.az_columns` is a cached property (3-D only; raises `ValueError` when `vertical is None`) returning `(z, floor)` as C-contiguous `float64` arrays for vertical diffusivity (`VelocityField.az`):

- `floor` `(E,)`: each wet cell's actual sea-floor depth `zw[cell_levels[e] - 1] + cell_bottom_e3[e]`, and `0.0` in dry cells;
- `z` `(M,)`: `vertical.zw`, with `deepest = floor.max()` appended when `deepest - zw[-1] >= 1e-3 m` so a bottom cell thicker than the last reference layer still has an interface at or below its floor.

### `ZLevelSides`

| Field | Shape | Dtype | Unit | Meaning |
|---|---|---|---|---|
| `zw` | `(K + 1,)` | `float64` | m | Reference layer interface depths, positive downward, strictly increasing (`K >= 1`). Must match `mesh.sigma`. |
| `cell_bottom_e3` | `(E,)` | `float64` | m | Thickness of each cell's lowest wet layer (`cell_levels[e] - 1`); positive and finite for wet cells, `0.0` for dry cells. |
| `side_kb` | `(S,)` | `int32` | — | The single level index (`0 .. K - 1`) where a side has thickness `side_e3` instead of `zw[k + 1] - zw[k]`; `-1` means reference thickness at all levels. |
| `side_e3` | `(S,)` | `float64` | m | Thickness of side `i` at level `side_kb[i]` (finite and `>= 0`; positive where two adjacent cells are open to each other at that level). |
| `cell_metres` | scalar | `str` | — | Depth-in-metres convention in a partial bottom cell: `"shrunk"` or `"porous"`. Written to 3-D trajectory outputs as `partial_cells`. |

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

## 4. Worked example: a 2 x 2 cell grid

Consider a 2 x 2 grid of 0.1 deg x 0.1 deg cells on `[0, 0.2] x [0, 0.2]` (side length `L = 11112.0 m`, area `L^2`), with cell `(j=1, i=1)` on land and two reference layers `[0, 10] m` and `[10, 30] m`. Cell 0 (SW) has 2 levels with a 15 m partial bottom cell, cell 1 (SE) has 2 levels with a full 20 m bottom cell, cell 2 (NW) has 1 level (10 m), and cell 3 (NE) is dry (`0` levels). U points sit on the west and east edges (`0..5`) and V points on the south and north edges (`6..11`):

```python
import numpy as np
from kelp.core.io import VelocityField
from kelp.core.mesh import (
    Mesh, build_node_to_elems, build_search, validate_quad_convexity,
)
from kelp.core.side_grid import SideGrid, ZLevelSides, check_side_grid
from kelp.numerics.side_velocity import interp_side_velocity_3d
from kelp.readers._sides import compact_sides, gather, w_from_side_fluxes

h = 0.1
L = 111120.0 * h  # 11112.0 m
lon_n, lat_n = np.meshgrid(np.array([0.0, h, 2 * h]), np.array([0.0, h, 2 * h]))
nodes_lon, nodes_lat = lon_n.reshape(-1), lat_n.reshape(-1)

# Wet cells first: 0=(0,0), 1=(0,1), 2=(1,0); dry cell last: 3=(1,1).
cells_ji = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
n_wet, n_ring = 3, 1
elem_nodes = np.array([
    [3 * j + i, 3 * j + i + 1, 3 * (j + 1) + i + 1, 3 * (j + 1) + i]
    for j, i in cells_ji
], dtype=np.int32)

u_pt = np.arange(6).reshape(2, 3)
v_pt = 6 + np.arange(6).reshape(3, 2)
point_ids = np.array([
    [u_pt[j, i], u_pt[j, i + 1], v_pt[j, i], v_pt[j + 1, i]]
    for j, i in cells_ji[:n_wet]
])
signs = np.ones((n_wet, 4), dtype=np.int8)
cell_sides, cell_side_sign, used = compact_sides(point_ids, signs, n_ring)

zw = np.array([0.0, 10.0, 30.0])
dz = np.diff(zw)
lev_raster = np.array([[2, 2], [1, 0]], dtype=np.int32)
cell_levels = np.array([2, 2, 1, 0], dtype=np.int32)
cell_bottom_e3 = np.array([15.0, 20.0, 10.0, 0.0])

u_lev = np.column_stack([lev_raster[:, 0], np.minimum(lev_raster[:, 0], lev_raster[:, 1]),
                         lev_raster[:, 1]])
v_lev = np.vstack([lev_raster[0], np.minimum(lev_raster[0], lev_raster[1]), lev_raster[1]])
side_levels = np.concatenate([u_lev.reshape(-1), v_lev.reshape(-1)])[used]

side_kb = np.where(side_levels > 0, side_levels - 1, -1).astype(np.int32)
k_mat = side_kb[cell_sides[:n_wet]]
own_e3 = np.where(k_mat == cell_levels[:n_wet, None] - 1, cell_bottom_e3[:n_wet, None], dz[k_mat])
side_e3 = np.full(used.size, np.inf)
np.minimum.at(side_e3, cell_sides[:n_wet], own_e3)
side_e3 = np.where(side_kb >= 0, side_e3, 0.0)

vertical = ZLevelSides(zw, cell_bottom_e3, side_kb, side_e3, "shrunk")
sides = SideGrid(cell_sides, cell_side_sign, np.full(used.size, L),
                 np.full(4, L * L), cell_levels, n_wet, side_levels == 0, vertical)
validate_quad_convexity(elem_nodes, nodes_lon, nodes_lat)
check_side_grid(sides, elem_nodes)

n2e, n2e_count = build_node_to_elems(nodes_lon.size, elem_nodes)
mesh = Mesh(
    name="example", nodes_lon=nodes_lon, nodes_lat=nodes_lat, depth=np.zeros(nodes_lon.size),
    elem_nodes=elem_nodes, elem_center_lon=nodes_lon[elem_nodes].mean(axis=1),
    elem_center_lat=nodes_lat[elem_nodes].mean(axis=1),
    node_to_elems=n2e, node_to_elems_count=n2e_count, sigma=zw,
)
mesh.sides = sides
build_search(mesh)

# Eastward flow 0.2 m/s on open U sides, 0 on V sides and closed sides.
u_raw = np.full((2, 2, 3), 0.2)
v_raw = np.zeros((2, 3, 2))
u_compact = gather(np.concatenate([u_raw.reshape(2, -1), v_raw.reshape(2, -1)], axis=-1), used)
u_compact[np.arange(2)[:, None] >= side_levels] = 0.0
w = w_from_side_fluxes(u_compact, sides)

vel = VelocityField(u=u_compact, v=np.empty(0, u_compact.dtype), eta=np.zeros(mesh.n_nodes),
                    w=w, uv_layout="side")
U, V, ds, ok = interp_side_velocity_3d(
    np.array([0.05, 0.15, 0.05, 0.15]),
    np.array([0.05, 0.05, 0.15, 0.15]),
    np.array([1.5, 1.5, 0.5, 0.5]),
    np.array([True, True, True, True]),
    mesh, vel, np.array([0, 1, 3, 8]),
)
```

Output from running the snippet above:

- `used` (the 10 active raster points out of 12; points 5 and 11 belong only to dry cell 3): `[0, 1, 2, 3, 4, 6, 7, 8, 9, 10]`.
- `cell_sides` (`(W, E, S, N)` per cell):
  - cell 0 (SW): `[0, 1, 5, 7]`
  - cell 1 (SE): `[1, 2, 6, 8]` (shares side 1 with cell 0)
  - cell 2 (NW): `[3, 4, 7, 9]` (shares side 7 with cell 0)
  - cell 3 (NE, dry): `[-1, -1, -1, -1]`
- `side_levels`: `[2, 2, 2, 1, 0, 2, 2, 1, 0, 1]` (sides 4 and 8 face dry cell 3 and are closed at all levels).
- `side_kb`: `[1, 1, 1, 0, -1, 1, 1, 0, -1, 0]` and `side_e3`: `[15., 15., 20., 10., 0., 15., 20., 10., 0., 10.]`. Side 1 lies between the 15 m bottom of cell 0 and the 20 m bottom of cell 1, so its thickness at level 1 is `min(15, 20) = 15 m`.
- `w` (`(3, 4)`, positive downward, m/s):
  - level 0 (surface): `[0.0, +8.99928e-5, -1.79986e-4, 0.0]`
  - level 1 (10 m): `[0.0, +8.99928e-5, 0.0, 0.0]`
  - level 2 (bottom): `[0.0, 0.0, 0.0, 0.0]`
- Interpolated velocities at the four cell centres: `U = [0.2, 0.175, 0.1, 0.0] m/s`, `V = [0.0, 0.0, 0.0, 0.0] m/s`, `ds = [0.0, +2.2498e-6, -8.9993e-6, 0.0] levels/s`, `ok = [True, True, True, True]`. In cell 1 at `s = 1.5`, the western side carries `15/20` of the cell thickness and the eastern side carries `20/20`, giving `U = 0.5 * (0.75 + 1.0) * 0.2 = 0.175 m/s` and positive (downward) `w` supplying the extra eastern outflow. In cell 2 at `s = 0.5`, the closed eastern side gives `U = 0.1 m/s` and upward `w`. In dry cell 3, velocity is zero with `ok = True`.

---

## 5. Seams, folds, and tile joints

A seam (periodic wrap), a bipolar fold, or a joint between rotated tiles requires no special code in the kernel:

- **Shared corner nodes.** Both cells across the joint must reference the same two corner node ids in `elem_nodes` (no coincident duplicate nodes).
- **One side id.** In `point_ids`, both cells must pass the same canonical point id for the shared side. Where a model stores a side twice (in a halo column, on a fold row, or on two tile edges), map every copy to the canonical point before calling `compact_sides`.
- **Sign where axes turn round.** Whenever the local axis of the neighbouring cell points opposite to the canonical stored velocity on that side (for example, north-to-north across a bipolar fold, or west-to-west between rotated tiles), set `cell_side_sign` to `-1` in the cell whose axis is reversed. Because all sides live in one flat array `u (S,)`, a side that is an east (`+xi`) side of one tile and a south (`+eta`) side of another works naturally with one id and the matching sign (`+1` or `-1` so their outward signs are opposite).
- **Side identity is by point id, not by corner nodes.** Beside a dry pivot of a T-fold, two distinct dry faces can share the same two corner nodes and keep two separate side ids. `check_side_grid` allows two single-cell sides on one geometric edge only when `closed_sides` marks both of them as closed; everywhere else two ids on one edge raise `ValueError`.

---

## 6. Shore, open edges, and the optional dry ring

A side that belongs to only one wet cell is either a **closed shore** (adjacent to land) or an **open boundary** (adjacent to the edge of a regional domain or crop). The topology alone cannot distinguish them, so the reader decides via `SideGrid.closed_sides`:

- Set `closed_sides` (`(S,)` `bool`) to `True` on every side closed at all levels, and `False` on every open side (both interior sides and open-boundary edges).
- Set `u` to `0.0` on every closed side (and at every closed level in 3-D) in `read_velocities`.
- Many models store as many U and V points as cells, so the last row or column of sides is in no array. Add these sides yourself: as closed sides with speed 0 where the model has a wall, or leave the outermost cells out so that every cell has its four sides.
- Leave open-boundary sides with their model velocity. A particle that crosses an open edge leaves the mesh and becomes `OUTSIDE` (`OUT_OF_BOUNDS` or `INTERPOLATION_FAILED` if an RK stage leaves first).

**What depends on `closed_sides`.** `kelp.core.side_grid.coast_cells(sides, elem_nodes)` (called by `core/mesh.py:build_boundary_info`) derives two per-cell boolean flags from `closed_sides`: `at_side` (`mesh._elem_is_coastal`: wet cells with a closed side, used by `coastal_element` and `stochastic` beaching) and `near` (`mesh._elem_touches_coast`: wet cells that touch a closed side by a side or corner and have no open edge of their own, used by `on_failure` beaching and 3-D horizontal diffusion kick rejection at closed raster borders). A wrong `closed_sides` mask therefore produces wrong boundary behaviour without failing `check_side_grid`:
- marking an open boundary edge as closed causes `on_failure` beaching to strand particles that exit through that open boundary and causes 3-D horizontal diffusion kicks across that edge to be rejected instead of exiting;
- leaving a closed coast at the raster border (where there is no dry cell) marked `False` causes 3-D horizontal diffusion kicks across that wall to lose particles as `OUTSIDE` instead of rejecting them, and prevents `on_failure` beaching from stranding particles pushed over that wall.

**Dry cells (optional ring).** Dry cells (`cell_levels[e] == 0`, placed at `n_wet .. E - 1`, `cell_sides = -1`, `cell_side_sign = 0`) are optional. The kernel returns `(0, 0, 0, True)` inside any dry cell, so a particle or RK stage that enters one reads zero velocity instead of failing immediately. A reader may append one ring of dry cells around the wet ocean (as `NemoReader` and `MitgcmReader` do), include all land cells of its grid as dry cells (as `tests/_side_reader.py` does), or omit dry cells altogether (`n_wet == E`). Never place dry cells outside an open boundary edge, or particles that should exit as `OUTSIDE` will stall there with zero velocity.

---

## 7. Velocity and scalar records

`open_dataset(path, v_path=None, w_path=None, mode_cfg=None)` must accept `v_path`, `w_path`, and `mode_cfg` (plus `u_path` if the reader supports `data.ncinput_u`, `diffusion` if the reader reads `diffusion.var_az`, and `scalar_paths, scalar_names` if the reader declares `scalar_files`), and return an `xarray.Dataset` with a `time` dimension. When variables are opened from `data.ncinput_scalars`, store `{variable: [file, ...]}` as JSON in `ds.attrs["scalar_sources"]` so `kelp.readers.scalar_sources(ds)` exposes them to `kelp info` and `engine/primary_cadence.py`. Use `kelp.readers._sides.refuse_other_times(reader, what, times, u_what, want)` to verify that every variable from a separate file shares U's exact timestamps.

`read_velocities(ds, timestep, mesh, mode_cfg=None, diffusion=None, sample_vars=None, velocity_float32=False)` returns a `kelp.core.io.VelocityField` with `uv_layout="side"`:

- **`u`**: `float64` or `float32` (when `velocity_float32=True`) array of shape `(S,)` in 2-D or `(K, S)` in 3-D, gathered in the order of `used` from `compact_sides` (using `kelp.readers._sides.gather`). Closed sides and closed levels **must be `0.0`, never `NaN`**. A `NaN` on a side is not checked per step and ends the run with an unrelated message once a particle meets it, for example `'x' must be finite, check for nan or inf values` from SciPy. Many models write `NaN` or a fill value on land, so this is the first thing to look at.
- **`v`**: an empty 1-D array of the same dtype as `u`, `np.empty(0, u.dtype)` (not `None`: temporal interpolation, the shared cache, and prefetch inspect `v.shape` and `v.dtype`).
- **`w`**: `None` in 2-D; in 3-D, `(K + 1, E)` in m/s **positive downward** (same dtype as `u`), `0.0` at and below each cell's floor and in dry cells.
- **`eta`**: `np.zeros(mesh.n_nodes, dtype=np.float64)`.
- **`az`**: `None` unless the reader supports `diffusion.var_az` and the vertical kick is active (`kelp.numerics.diffusion.az_kick_runs(diffusion)` with `diffusion.var_az` set); when populated, an `(M, E)` `float64` array (always `float64`, even with `velocity_float32=True`) built with `kelp.readers._sides.az_at_interfaces` (Section 8).
- **`scalars`**: `None` unless `sample_vars` is non-empty, in which case `read_scalar_fields` returns `{name: array}` of shape `(E,)` in 2-D or `(K, E)` in 3-D (matching the cell order of `elem_nodes`), with `NaN` in dry cells and at or below each column's floor (`k >= cell_levels`). A 2-D surface scalar read in a 3-D run can be returned with shape `(1, E)` or `(E,)`.

Note that `mesh.sides.vertical` describes the mesh, not the run. When a 2-D run reads a 3-D mesh file (`mode.Fdrift3D: false`), `read_velocities` returns 1-D `u (S,)` and `w=None`; the kernel then skips the 3-D thickness ratios and uses the plain surface speeds.

---

## 8. Vertical velocity `w` from continuity

For 3-D z-level meshes, `kelp.readers._sides.w_from_side_fluxes(u, mesh.sides)` computes `w` of shape `(K + 1, E)` (`float64`, positive downward) from the side speeds `u (K, S)`:

```python
w = w_from_side_fluxes(u, mesh.sides).astype(u.dtype, copy=False)
```

It integrates the outward volume fluxes `u * side_width * thickness` upward from `w = 0` at each wet column's floor and divides by `cell_area`, leaving `0.0` at and below the floor and in dry cells. Call it on the rounded speeds (after casting `u` to `float32` when `velocity_float32=True`) so the vertical velocity matches the discrete horizontal divergence of the stored record. It requires `sides.vertical`, `sides.side_width`, and `sides.cell_area` to be present.

### Vertical diffusivity `az` at layer interfaces

When a 3-D reader supports `diffusion.var_az`, `kelp.readers._sides.az_at_interfaces(a, sides, name, record)` turns the model's interface diffusivity `a` of shape `(K, n_wet)` (layer tops) or `(K + 1, n_wet)` (all interfaces) into `VelocityField.az` of shape `(M, E)` `float64` on `sides.az_columns`:

- It verifies that every wet interface above a column's sea floor (`k < cell_levels[e]`) is finite (raising `ValueError` naming `name`, the count of wet cells, and `record` otherwise) and clips negative values above the floor to `0.0`.
- Values stored in the file at or below the floor are ignored; every row `k >= cell_levels[e]` stores the linear continuation `lowest * (floor - z[k]) / (floor - zw[n - 1])` so linear interpolation in `az_field_kick` (`numerics/diffusion.py`) reaches `0.0` at each cell's exact `floor` (including partial bottom cells and bottom cells thicker than their reference layer). Dry cells hold `0.0`.

---

## 9. What to keep in `mesh.reader_data`

`Mesh.reader_data` is an opaque slot reserved for the reader that built the mesh. Nothing outside `src/kelp/readers/` may read it (enforced by `tests/test_import_boundaries.py`).

Store in a frozen dataclass or `NamedTuple` on `mesh.reader_data` everything `read_velocities`, `read_scalar_fields`, and optional hooks need on every record so they never rebuild topology at read time:

- the `used` side indices returned by `compact_sides` (or separate U/V raster index lists) for `gather`;
- the raster indices of the wet cells (in `0 .. n_wet - 1` order) for gathering scalars;
- `side_levels` `(S,)` `int32` so closed sides and levels are zeroed directly from the mesh mask;
- any grid layout or validation metadata needed by `check_run`, `prepare`, or `mesh_layout`.

---

## 10. Reader declaration (`ReaderDeclaration`)

A reader declares what the core needs before opening any file using `kelp.readers._declare.ReaderDeclaration` and `MeshOption`. Place `DECLARATION` in a light module that imports neither `xarray` nor the reader itself, and register the pair in `kelp.readers._KNOWN_READERS` (or pass `declaration=` to `@kelp.readers.register(name, declaration=...)`).

For a reader whose velocities always sit on cell sides, the minimal declaration is:

```python
from kelp.readers._declare import ReaderDeclaration

DECLARATION = ReaderDeclaration(velocity_layout=lambda options: "side")
```

**A reader outside the package.** `kelp run` finds the readers of the package by itself. The module of any other reader has to be imported before the configuration is read. Put the reader, decorated with `@register("mymodel", declaration=DECLARATION)`, into a file `mymodel_reader.py`, and start KELP through a small script beside it:

```python
# my_kelp.py
import sys
import mymodel_reader                   # registers mesh.type: mymodel
from kelp.cli.main import main
sys.exit(main())
```

`python my_kelp.py info run.yaml` and `python my_kelp.py run run.yaml` then work like the `kelp` command with `mesh.type: mymodel`. A reader that becomes part of the package gets one row in `_KNOWN_READERS` and needs no script.

Fields of `ReaderDeclaration`:

- `mesh_options` (`tuple[MeshOption, ...]`, default `()`): model-specific keys accepted in the YAML `mesh:` section and stored in `MeshConfig.options` in Python (`MeshOption(name, default, valid=(), in_every_record=False)`).
- `velocity_layout` (`(options) -> "side" | None`, default returns `None`): returns `"side"` when the configured options select velocities on cell sides, which sets `numerics.uv_interp` to `"side"` automatically and tells the module engine that `RunFacts.mesh == "side"`.
- `normalise_yaml` (`(raw_dict) -> dict`, optional): rewrites deprecated spellings in a raw YAML dictionary before validation.
- `needs` (`(config) -> None`, optional): raises `ValueError` before opening data if velocity times depth in metres does not equal transport (asked by `utils/seed_by_transport.py`).
- `time_averaging_default` (`"mean" | "instant" | None`, optional): default assumed when `data.time_averaging` is omitted (`None` uses the registry default `"instant"`).
- `time_stamp_hint` (`(str, str) | None`, optional): two sentences for the warning emitted when `data.time_averaging` is omitted (how the model stamps records, and closing advice with leading space).
- `var_az` (`Optional[Callable[[Mapping[str, Any]], Optional[str]]]`, default `None`): called by `kelp.core.config.var_az_refusal(mesh_type, options)` when `diffusion.var_az` is set with the vertical kick active. Return `None` when the reader reads `var_az` for those options, or a refusal reason string (without the `"diffusion.var_az: "` prefix) when it does not. Leaving `var_az` as `None` refuses `diffusion.var_az` with the default message.
- `scalar_files` (`Callable[[Mapping[str, Any]], bool]`, default returns `False`): returns `True` when the reader accepts `data.ncinput_scalars` for those mesh options (and its `open_dataset` accepts `scalar_paths` and `scalar_names`). Returning `False` causes `kelp.readers._open_run_dataset` to refuse `data.ncinput_scalars` before calling `open_dataset`.

---

## 11. Optional reader methods

Besides `load_mesh`, `open_dataset`, and `read_velocities`, a reader may define any of these optional `@staticmethod`s:

- **`read_scalar_fields(ds, timestep, mesh, varnames, mode_cfg=None) -> dict`**: required for `mode.sample_vars`, `statistics.variables`, and physics modules that read scalars of the run's own output; returns `{name: (E,) or (K, E)}` with `NaN` on dry cells and below each column's floor. For a 3-D scalar read by a physics module (`PreflightContext.field_has_depth` / `engine/preflight.py:primary_depths`), its vertical dimension in `ds` must be named `z` or one of the standard depth dimension names in `kelp.readers._VERTICAL_DIM_HINTS`.
- **`probe_uv_layout(ds, mode_cfg=None, mesh=None) -> str`**: metadata-only layout probe called before any output file is created. For a side-velocity mesh it **must return `"side"`**. `kelp.side_checks.check_layout` verifies that the declaration's `velocity_layout`, `mesh.sides is not None`, and `probe_uv_layout` (when present) all agree, and in 3-D that `mesh.sigma` equals `sides.vertical.zw`.
- **`prepare(mesh, ds[, *, mode_cfg=None][, keep_gaps=False]) -> None`**: check-only validation of the opened dataset against the mesh, run by `run_tracking` and `kelp info` before output files are created. If `prepare` accepts `keep_gaps`, `_prepare_dataset` passes `keep_gaps=True` in a pure sea-ice run so missing ice speeds on open sides are kept as `NaN` rather than refused (and `refuse_speeds_on_land` checks the closed sides).
- **Sea-ice auxiliary streams (`kelp.readers._sides.SideStreams`)**: mix `SideStreams` into the reader class to provide `open_stream`, `stream_grid`, and `read_stream_record` for `modules.sea_ice` (`mode: two_state`), `modules.oil` (`ice_ramp: true`), and `modules.iceberg` on the run's own cells and sides. The reader must provide:
  - `read_velocities(ds, timestep, mesh, mode_cfg=..., keep_gaps=False)`: reads variables named `u` and `v` from `ds`; when `keep_gaps=True`, leaves missing speeds on open sides as `NaN`, calls `kelp.readers._sides.refuse_speeds_on_land(out[closed], velocity_names(mode_cfg))`, and zeroes closed sides afterwards;
  - `read_scalar_fields` returning cell arrays `(E,)` with `NaN` on dry cells (and where a wet cell has no number, e.g. missing ice thickness);
  - `_open_stream_file(path) -> xr.Dataset`: opens one file with `decode_times=False` and its time dimension named `time`;
  - `_stream_shapes(mesh, role) -> list of tuple`: returns the allowed trailing raster shapes for `role` (`"u"`, `"v"`, or cell scalars), or an empty list when `mesh` was not built by this reader.
- **`check_run(mesh, config) -> None`**: raises `ValueError` or `NotImplementedError` for unsupported run combinations before the dataset is opened (called by `kelp.side_checks.refuse_run` in `run_tracking`, `kelp info`, and `FlowSampler`).
- **`mesh_layout(mesh) -> Optional[str]`**: returns a short description printed as `mesh layout: <text>` by `kelp info` and written to the trajectory global attribute `mesh_layout`.
- **`variable_files(config, var) -> list[(path, opener)]`**: returns the files and openers carrying the time axis of `var` when a reader reads a variable outside `data.ncinput` (including `data.ncinput_scalars`; used by `engine/primary_cadence.py`). It **must recognise `"u"` as the run's velocity** (when `mode.var_u` is unset, `primary_cadence.py` queries `"u"` for modules such as `iceberg`; map `"u"` to the file's U names, such as `UVEL`/`U`/`uVeltave` in MITgcm).
- **`check_var_az(mesh, ds, var_az, records) -> None`**: validates a `diffusion.var_az` variable before any output file is created. Called by `kelp.readers.check_az_source(config, reader, mesh, ds)` in `run_tracking`, `kelp info`, and `FlowSampler` with `records = kelp.readers.start_records(config, ds)` (the deduplicated starting record indices of all realizations, computed even when `numerics.dt` is unset). Use this hook to refuse wrong vertical staggerings or grids from metadata and to probe-read `records` so missing wet values fail before output.

---

## 12. What the checks find and what they cannot find

`check_side_grid(sides, elem_nodes)` catches structural bugs at mesh load:

- wrong array shapes or dtypes, or `n_wet` out of range;
- dry cells placed before wet cells, non-zero levels in dry cells, or dry cells with side ids other than `-1` or signs other than `0`;
- non-positive or non-finite `side_width` or `cell_area` on wet cells;
- a wet cell without four different corner nodes, such as a triangle with a repeated corner;
- a side belonging to zero or more than two wet cells;
- two wet cells sharing a side id whose corner nodes for that side do not match (catches swapped W/E, S/N, x/y sides, or wrong corner winding);
- two wet cells sharing a side id with the same outward sign (catches a missing `-1` across a fold or joint, or a single flipped sign);
- two distinct side ids lying on the same two corner nodes when at least one is not marked in `sides.closed_sides`;
- invalid `zw`, `cell_bottom_e3`, `side_kb`, or zero `side_e3` on a side open between two wet cells at that level.

`check_side_grid` **cannot** see a mistake that leaves the topology consistent. The run then ends normally with wrong tracks. Examples:

1. **All signs of one axis reversed**, or all signs of both. The outward signs across every shared side stay opposite, and the particles move backwards along that axis. A uniform flow in each direction shows it.
2. **Record order disagreeing with the mesh.** Gathering `u` in a different order than `used`, swapping the U and V arrays, or gathering scalars in a different cell order than `elem_nodes`. A solid-body rotation shows it, and a scalar that holds the cell's own position.
3. **Widths of the U and V sides exchanged.** Visible where cells are not square: a flow whose transport is known, for example along a channel at high latitude.
4. **Partial bottom cells left at the full layer thickness**, or a `w` of the reader's own with the wrong sign. A flow that converges at a known rate shows both through the depth of a particle.

Only integration tests against flows with known analytic solutions (such as solid-body rotation from a streamfunction, uniform translation in four directions across every joint, and a divergent flow with analytic `w` and depth evolution) catch these errors.

---

## 13. Options refused on a side-velocity mesh

`kelp.side_checks.refuse_run(config, reader, mesh)` (called before any output by `run_tracking`, `kelp info`, and `FlowSampler`) enforces the allow-list for `numerics.uv_interp: side`:

- **Integrators & time:** only `euler`, `rk2`, `rk4`, and `temporal_reconstruction: linear` (`rk45` and `pchip` are refused).
- **Diffusion:** `uniform` horizontal diffusion (isotropic in 3-D with `cell_metres != "porous"`; `kick_length_warning` warns when `3 sqrt(2 Kh |dt|)` exceeds the shortest wet-cell side) and 3-D `A_z` (`az_const` always; `var_az` per `ReaderDeclaration.var_az`). Refused: `em`, `m1`, unequal 3-D `Kh`, 3-D diffusion with `porous` (`nemo.md` §4b).
- **Beaching:** requires `on_failure` in `criteria` (with optional `coastal_element`/`stochastic`); refuses `depth`, `use_eta`, `dry_mask_var`, and `zone_depth` (`beaching.md` §6; coastal flags come from `SideGrid.closed_sides`).
- **Search, vertical, levels:** refuses 3-D `elem_search: walk`, `mode.uv_vertical: linear`, 3-D `mode.max_levels < sides.vertical.zw.size`, and 3-D runs without `ZLevelSides`. `uv_interp` is set to `"side"` automatically; any other value is refused.
- **Physics modules:** inherited automatically (`nemo.md` §5b, `oil/setup.md` §6.5, `sea_ice/cgrid.md` §14, `iceberg/inputs.md` §7): 3-D allows `buoyancy`, `dvm`, `biofouling`, `regulated_sinking`, `bgc_traits`, `windage`, `stokes` (`waves`), `oil`, `sea_ice` (`two_state`), and `iceberg`; 2-D allows `windage`, `stokes`, `bgc_traits`, `oil`, `sea_ice` (`pure` without diffusion, `two_state`), and `iceberg`. Land endings end `OUTSIDE` (or `BEACHED`) via `tracking._end_on_land`, except `iceberg` (slides along `SideGrid.closed_sides`, exits open edges via `engine/coast.py`). Refused: non-ice fields on `SideStreams` (`aux_streams.md` §3), `sea_ice` (`pure`) in 3-D or with diffusion, and `iceberg` with diffusion, another module, or `boundaries_as_coast: true`.

---

## 14. Configuration keys the reader must handle or refuse itself

The core validates generic configuration syntax and passes several keys through to the reader without acting on them. A reader that does not support these keys must inspect and refuse them explicitly, or they will be ignored silently:

- **`mesh.rotation`**: rotate corner nodes into the tracking frame before building the mesh and set `mesh.rotation_angles`, or raise `ValueError` if unsupported.
- **`mesh.crop_bbox`**: crop the grid or refuse if unsupported.
- **`data.ncinput_v`** and **`data.ncinput_w`**: open them if used, or raise `ValueError` in `open_dataset` (for example, refuse `w_path` when `w` is computed from continuity).
- **`mode.var_u`** and **`mode.var_v`** (and `mode.var_eta` / `mode.var_w` if applicable): honour explicit overrides and raise `KeyError` if a named variable is missing, rather than falling back silently.

`data.ncinput_u` is checked by `kelp.readers._open_run_dataset`: if the reader's `open_dataset` signature does not accept `u_path`, setting `data.ncinput_u` is refused automatically.

---

## 15. Contract test and template

For a concrete package reader that needs no model-specific `mesh:` options and lives entirely in one folder plus one row of `kelp.readers._KNOWN_READERS`, see `src/kelp/readers/mitgcm/` (`_declare.py`, `_grid.py`, `reader.py`) alongside `src/kelp/readers/nemo/`.

Copy `tests/_side_reader.py` as a starting template (it numbers the sides again for every record; keep them in `mesh.reader_data` instead, section 9) and mirror `tests/test_side_reader_contract.py` for a C-grid reader.

- `tests/_side_reader.py` implements a minimal reader (`SideReader` + `DECLARATION`) for a 4-tile mosaic with U on west sides and V on south sides, covering fold-like joints (sign `-1`), rotated joints where a tile's x-side meets another tile's y-side, closed shore, open edges, and 3-D partial bottom cells.
- `tests/test_side_reader_contract.py` registers the reader under two names unknown to the core and verifies solid-body rotation in 2-D and 3-D, `elem_search: walk`, uniform flow in four directions, shore vs open-edge behaviour, analytic vertical sinking in a divergent flow, cell scalar sampling, `kelp run` with statistics, cut-and-resume, `velocity_float32`, `prefetch_size`, `kelp info`, `FlowSampler`, `utils/seed_by_transport.py`, pre-output refusals, and deliberate reader mutants (swapped sides, dropped signs, all signs reversed, rolled side or cell order).

Run both the contract suite and the import boundary test (which checks that no model name leaks outside `src/kelp/readers/` and nothing outside `readers/` accesses `mesh.reader_data`):

```bash
python -m pytest tests/test_side_reader_contract.py tests/test_import_boundaries.py
```
