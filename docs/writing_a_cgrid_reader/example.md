# Writing a C-grid reader: worked 2 x 2 example

> **Covers:** a complete runnable 2 x 2 cell example with partial bottom cells, a dry cell, continuity W, and `interp_side_velocity_3d` output.
> **Index of the guide:** [writing_a_cgrid_reader.md](../writing_a_cgrid_reader.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/core/side_grid.py:SideGrid`, `src/kelp/core/side_grid.py:ZLevelSides`, `src/kelp/readers/_sides.py:compact_sides`, `src/kelp/readers/_sides.py:gather`, `src/kelp/readers/_sides.py:w_from_side_fluxes`, `src/kelp/numerics/side_velocity.py:interp_side_velocity_3d`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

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
