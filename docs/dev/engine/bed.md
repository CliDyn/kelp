# Developer notes — the bed as a wall

> **Covers:** 3-D z-level cell bed and bed wall: `CellBed`, `BedRule`, `end_elem`, tie rule, `nextafter`, `OFF_EDGE_M` and second face, HEALPix unit vectors, calls without `bed`, traps, tests.
> **Does not cover:** user rules ([../../vertical/bounds.md](../../vertical/bounds.md) §4); C-grid cell sides ([../numerics/side_velocity.md](../numerics/side_velocity.md)).
> **Index:** [engine.md](../engine.md).
> **Code:** `src/kelp/numerics/bed.py:CellBed`, `src/kelp/numerics/bed.py:bed_of`, `src/kelp/numerics/bed.py:beds_at`, `src/kelp/numerics/bed.py:shallowest_around`, `src/kelp/engine/bed.py:BedRule`, `src/kelp/engine/bed.py:bed_rule_of`, `src/kelp/engine/coast.py:along_the_ice`, `src/kelp/engine/coast.py:along_the_pixels`.

## Data and shapes (`numerics/bed.py`, `engine/bed.py`)

- `CellBed(depth, of_node)`: `depth` is `float64` `(E,)` (`of_node=False`) or `(N,)` (`of_node=True`, metres positive down); `of_node` is `True` where `mesh.metadata["node_is_cell"]` (HEALPix pixels).
- **Ask `bed_of(mesh) -> Optional[CellBed]`, never the keys.** Returns `None` on sigma layers, C-grids (`mesh.sides is not None`), or `< 2` levels (reading `sigma_full` when set, so `mode.max_levels` leaves the bed unchanged).
  - `of_node=True`: `float64(mesh.depth)` without `nextafter` (node layers end at the node's depth).
  - `of_node=False`: `mesh.metadata["elem_bed"]`, else `min` of `mesh.depth` over valid (`>= 0`) `elem_nodes` (FESOM 1.4, ASCII FESOM2). Beds within `_ON_A_LEVEL = 1e-6` relative of a level snap to it (single-precision files). If `elem_last_layer` is set, capped at `levels[min(last + 1, levels.size - 1)]` (velocities end there even if a partial cell extends deeper).
- **Why `nextafter`:** for elements, `bed_of` stores `np.nextafter(bed, 0.0)` (`0.0` if `bed <= 0`). At the exact depth of a level, `numerics/vertical.py:find_layer` picks the layer below (`z_k <= z < z_{k+1}`), which beside a step is rock in that element and water at its nearest node; the last `float64` above the level keeps bed particles in water without a tolerance parameter.
- **Tie rule (`beds_at`, `_deepest`):** on a shared edge or node (within `_polygon_contains_bool` tolerance), element search depends on index order. `beds_at(mesh, bed, lon, lat, nearest, mask, *, z=None, elem=None) -> (beds, cells)` looks up known cells in `_look_up`, searches the others, and scans vertex-adjacent neighbours via `_deepest` (only where `bed[e] > bed[best]`) for the deepest containing element. With `z` given, `_deepest` runs only where `z >= beds` (zero cost in open water).
- `shallowest_around(mesh, bed) -> float64 (N,)`: two-ring minimum of element beds around each node (`bed.depth` if `of_node`); `UpdateStep` skips element searches for `on_bed` where `z < shallowest_around[nn]`.
- `BedRule(mesh, bed, n)` (`bed_rule_of(mesh, mode, n)`, `None` in 2-D, sigma, or `mesh.sides`): holds `bed`, `end_elem: int32 (n,)` (`-1` unset), `steps: int64 (3,)` (`[along, held, on_bed]`), `ever: bool (2, n)` (`[met_wall, on_bed]`), `_skip: bool (n,)` (shallow view via `without(mask)` for `tracking._step_mobile` to skip `SURFACED` particles), and `_tops = None if of_node else -bed.depth`.

## Place in the step (`integrators.py`, `tracking.py`)

- **Without `bed`:** `euler_step`, `rk2_step`, `rk4_step` default `bed=None` (`_NO_ELEM`) and clamp `z` to `mesh.depth[nearest_node]` as always. Passing `bed` on 2-D, sigma, or side steps raises `ValueError`.
- **With `bed`:** `_end_elements` checks length and clears `end_elem` via `bed.room(n)`. All 3-D families (6 fused kernels, unfused local/walk, `rk_driver.generic_step`) keep the surface clamp, omit the bottom clamp, write surviving elements into `end_elem`, and call `bed.keep(state, result)` between flow and kicks (skipped if none alive).
- **`BedRule.keep(before, after)`:** `_to_look_at` picks `ALIVE` (not `_skip`) particles with `cell < 0` or `z >= bed[cell]` (`nearest_node` if `of_node`, else `end_elem`). `beds_at(..., z=after.z[i], elem=end_elem[i])` resolves ties and updates `end_elem` (and `after.elem`). For `after.z > beds`, `_at(lon0, lat0, after.z[k])` finds `(node0, elem0, bed0)` and `depth = min(after.z[k], bed0)` (own bed first). Where `elem0 >= 0` and `bed1 < depth`, `_along` calls `along_the_ice` or `along_the_pixels` and checks `(found == SLID) & (elem1 >= 0) & (beds1 >= depth)`: valid slides update position, node, and element keeping `depth`; blocked slides/corners stay at step start with `depth`; `found == LAND_FIRST` drops into `on_bed` for coast rules. Remaining low particles (sank in cell, flat ground, seed below bed, `LAND_FIRST`) get `z = bed1`. Statuses stay `ALIVE`; nothing carries across steps or restarts.
- **Step order (`tracking.py`):** flow -> `BedRule.keep` -> coast checks -> ice-shelf `keep_below` -> horizontal kick (`bed.beds` refuses kicks below cell bed; `refuse_kicks` under ice) -> `A_z` kick (folds at `bed.beds`) -> `ColumnStep` -> periodic fold -> beaching -> `PostStep` (without cavities or `kick_after`, kicks run inside the step function after `bed.keep`). `_bed_end_line` prints when `bed_rule.steps.any()`.

## `end_elem`: writers, validity, invalidation

| Stage | Effect on `bed.end_elem` |
|---|---|
| `_end_elements` -> `bed.room(n)` | Filled with `-1` |
| 3-D flow kernels (fused, unfused, `rk_driver._final`) | Written for surviving unheld particles (`-1` dead/failed/held) |
| `BedRule.keep` | Tie-resolved deeper element; wall-moved `elem0`/`elem1` |
| `hold_at_coast`, `_end_on_land`, `_apply_periodic_wrap` | `bed.moved(before, after)` sets `-1` where `lon` or `lat` changed |
| `ceiling.keep_below` | Reads `end_elem`; writes `elem0` for ice-wall moves |
| `_apply_split_diffusion_kick`, `varying_kh.node_kick` | Writes accepted kick element (`-1` on failed uniform kick) |
| `_restore_locked_kick(..., bed=bed)` | Sets `-1` where a kick is undone (lock, `ceiling.refuse_kicks`) |
| `_apply_split_az_kick`, `ColumnStep.step`, `PostStep.step` | Read `end_elem` (searching `-1` entries only) |

Valid from the step function through `PostStep.step`; cleared at the next step's `room(n)`.

## Way along the wall (`engine/coast.py`)

- **Elements (`along_the_ice`):** called with `depth=-own`, `top=-bed.depth`, `through=-own` (`closed > depth` tests `bed < own`). `_first_edge` walks from `elem0` in local metres (`dlon * cos(lat)`, `dlat`) to the first closed edge and projects `(way_x, way_y)` along it.
- **1 cm offset (`OFF_EDGE_M = 0.01`):** when `through < inf` (bed wall; ice shelves pass `inf`), the `_first_edge` check along the projected way starts `inward = max(off - dist, 0.0)` before the wall (`x - inward * nx, y - inward * ny`), so a particle on or within 1 cm of the wall does not hit it immediately. Returned position still starts from `(lon[i], lat[i])`.
- **Second face (`for _ in range(2)`):** if the projected way hits a second closed element (`t <= 1.0`, `behind >= 0`), pass 2 projects `(way_x, way_y)` along that face; another hit gives `NO_WAY` (corner -> stays at start). Prevents triangle-edge zigzags from trapping particles.
- **HEALPix (`along_the_pixels`):** Voronoi pixels on the unit sphere; start and end become unit vectors (`_unit`) with chord `(dx, dy, dz)`. `_first_pixel` walks neighbours (sharing an element with `a`) across bisector `p . (b - a) = 0`, normal `(b - a) / |b - a|`, with the same `OFF_EDGE_M` offset (radians) and two-face loop, returning `_degrees`. Land is tested in `(lon, lat)` via `_first_edge` (`closed=False`); land first returns `LAND_FIRST`.

## Traps

- **Ties are asked at the depth of the particle.** Exactly on an edge, a particle above both beds has the bed of the element found, so a vertical kick folds at one bed or the other: both columns hold water there.
- **Loops over all particles in `beds_at` and in the ways along the wall are compiled and parallel.** With NumPy indexing they cost 20 ms a step for a million particles.

- **Call `bed_rule.moved(before, after)` after horizontal moves:** `end_elem` exists under both `local` and `walk` (`state.elem` only under `walk`); missing `moved` leaves stale elements for `A_z`, `ColumnStep`, and `PostStep`.
- **`BedRule.without(mask)` shares arrays** (`copy.copy`); only `_skip` differs.
- **`_zlevel_bed` passes `z = np.nextafter(state.z, -np.inf)`** so particles strictly below their element's bed take the deepest edge neighbour, while those on their own bed stay.
- **`along_the_ice` wraps longitude only outside `[-180, 180)`** to keep exact bits; `beds_at` skips `_deepest` when `z < beds`.

## Tests

- `tests/_bed_case.py`: stair meshes. `test_bed_of_cells.py`: `CellBed`, `bed_of`, `beds_at`, `nextafter`, tie rule. `test_bed_unclamped.py`: `bed=` across all 16 3-D families, `bed=None` parity, `end_elem`, refusals. `test_bed_wall.py`: `BedRule.keep`, `along_the_ice`, `along_the_pixels`, `OFF_EDGE_M`, second face/zigzags, corners, `LAND_FIRST`. `test_bed_kicks.py`: `uniform`/`hastings1970`/`A_z`, well-mixed stair/pit, locks, cavities. `test_bed_modules.py`: `_zlevel_bed`, `ColumnStep`, `PostStep`, `UpdateStep.on_bed`, periodic fold, C-grid `_cells_at`. `test_bed_runs.py`: full runs, backward, walk vs local, ASCII/FESOM 1.4/HEALPix, resume/shard, `_bed_end_line`. `test_side_bed_wall.py`: C-grid `_along_the_closed_side`, `_deeper_at_the_side`, partial cells, sinking vs seed below floor, moving layers, turned grids.
