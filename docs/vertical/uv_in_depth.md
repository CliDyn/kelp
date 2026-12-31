# KELP vertical motion: the horizontal velocity in depth

> **Covers:** how the horizontal velocity is read in depth (per layer, or linearly in depth with `mode.uv_vertical: linear`) and which of the two to choose.
> **Index of the guide:** [vertical.md](../vertical.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/numerics/vertical_uv.py:depth_points`, `src/kelp/numerics/vertical_uv.py:uv_bracket`, `src/kelp/numerics/vertical_uv.py:check_depth_linear_record`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

### 2.1 The horizontal velocity in depth: per layer, or linear

The horizontal velocity of a 3-D run sits at the **layer centres** (FESOM2
`unod`/`vnod` on the nodes and `u`/`v` on the elements, the HEALPix `uo`/`vo`,
FESOM-C and FVCOM `u`/`v` on the sigma layers: `K-1` rows; on C-grids the speeds on the cell sides). By default it is
**piecewise constant in depth**: every member of the interpolation stencil — a
vertex, or an element — reads the row of the particle's layer (the layer of
[layers.md](layers.md) §2, found in the nearest node's column; on a sigma mesh in the particle's own
column; at the end of a step on z-levels the bed rule of [bounds.md](bounds.md) §4 holds the particle above the bed of its cell), so a particle crossing a level sees the velocity jump. With
`mode.uv_vertical: linear` the same data are read **linearly in depth** between
the layer centres instead (on a sigma mesh linearly in the sigma fraction, see
*Sigma columns* below; on C-grids for every side of a cell, see
*Cell sides*). Inside the engine the choice is a property of the
field, `VelocityField.uv_vertical`:

| `uv_vertical` | rows of `u`/`v` | data points `p` (positive down) | how it gets there |
|---|---|---|---|
| `"layer"` (default) | `K-1` | — (one value per layer) | every reader; the option off |
| `"layer_linear"` | `K-1` (node, element or side layout) | the layer centres `(z_k + z_{k+1}) / 2` (sigma mesh: `1 − (σ_k + σ_{k+1}) / 2`, in the sigma fraction) | `mode.uv_vertical: linear`: the tracking layer marks the fields it reads |
| `"level"` | `K` (node layout) | the levels `\|mesh.sigma\|` | a reader whose u/v sit on the levels (`native_uv_vertical = "level"`: the FESOM 1.4 reader, `mesh.type: fesom14`); always linear in depth, the option is refused there |

`depth_points(mesh, placement, layout)` (`src/kelp/numerics/vertical_uv.py`)
builds the table once per mesh, placement and layout (`"node"` or
`"element"`, the `uv_layout` of the field): the points `p[0..M-1]` and, per
*column* (a node, or an element), the **last usable point** and the **bed**.
Per node `i` the last usable point is

`last_i = max(0, min(M-1, max({k : lower_k <= depth_i} ∪ {0}), D_i))`

with `lower_k = p_k` for level data and `lower_k = z_{k+1}` — the layer's
LOWER level — for layer data. That is `find_layer`'s rule ([layers.md](layers.md) §2): a partial
bottom layer, whose lower level lies below the bed, is never read. `D_i` is a
reader's declaration of the last finite point of its own data column
(`mesh.metadata["uv_data_last"]`: the HEALPix reader, `healpix.md`; the FESOM
1.4 reader declares each column's last wet level); `-1`
there means "the surface only", and the surface value must then be finite.
Infinite bed depths follow the formula as written: `+inf` keeps every point
(`last_i = M-1`, then capped by `D_i`), `-inf` keeps the surface point only. A
NaN bed depth compares false with every `lower_k`, so the set is empty and
`last_i = 0` (the code sets it explicitly: a sorted search would place the
NaN after the last point). A node's bed is `mesh.depth[i]`.

**Element columns** (FESOM2 `u`/`v`, element layout). FESOM2 fixes the number
of levels of each element first and gives a node the deepest of its elements,
so the node depths cannot tell where an element's water ends. The FESOM2
reader takes it from the mesh diagnostic and declares two arrays in
`mesh.metadata` (`readers/fesom2.py`, `dev/readers.md`): `elem_bed` (float
`(E,)`, positive down: `|zbar_e_bottom|` when the diagnostic has it, else the
level `|zbar|[nlevels − 1]`) and `uv_data_last_elem` (int `(E,)`: the last
layer whose lower level is at or above the element's bed — the node rule, so a
partial bottom layer is not read; `-1` = the surface only). The element table
takes `last_e = max(0, min(M-1, D_e))` from that declaration (no bathymetry
rule: the declaration is geometric already) and `elem_bed` as the bed. A mesh
without them — a diagnostic with neither `nlevels` nor `zbar_e_bottom`, an
ASCII mesh directory, a region extracted before `utils/extract_fesom_region.py`
kept them — has no element table: the option refuses element data on it before
the output file exists, and so it does on a mesh with ice-shelf cavities
(`ulevels > 1` anywhere); there take the currents on the nodes, with which
`linear` runs ([ice_shelves.md](ice_shelves.md) §6.3). A `max_levels` cut caps `last_e`
at the last kept point; the bed stays.

**Sigma columns** (FESOM-C and FVCOM, `vertical_coord == "sigma"`). A sigma column with one level table has
the same layers everywhere, stretched to its own height, so the coordinate of
the rule is the **sigma fraction** `s = z / H_p` of the particle's column (0 at
the surface, 1 at the bed; `H_p = max(d + η, D_min)` interpolated at the
particle as in [w.md](w.md) §3) instead of the depth. The data points are the layer centres
in `s`, `c_k = 1 − ½(σ_k + σ_{k+1})` for `k = 0 … K−2` (`mesh.sigma` is 1 at
the surface and 0 at the bed, so the interfaces sit at `s_k = 1 − σ_k`, the
convention of `find_layer_sigma`), and only `"layer_linear"` data are served,
on either layout (FESOM-C `u`/`v` on the elements, or u/v on the nodes). Every
layer of every column holds water: the table reads no bathymetry, no
declaration and no element bottom (`last = M − 1` and `bed = +inf` for every
column), so **every column is wet to the bed** — every stencil member is wet at
every `s`, there are no walls at depth and none of their fallbacks, and the
record check wants every layer of every column finite. Every member is read at
the particle's `s`, i.e. along the sigma surface through the particle, as W is
([w.md](w.md) §3) and as layer mode reads every member in the row of the particle's sigma
layer: above `c_0` and below `c_{K−2}` the outer centre's value. **Each stage's
`s` comes from its own `H_p`**: the integrators hand the interpolator
`clip(z_stage / H_p(x_stage, t_stage), 0, 1)` of the stage's own depth,
position and time (`integrators._sigma_frac_for_uv`; Euler the entry, RK2 the
entry and the midpoint, RK4 all four stages), and keep metres for W, its layers
and the clamp. A `max_levels` cut keeps the first interfaces from the surface:
the table follows the kept `mesh.sigma`, and every column reads down to the
last kept centre (the layer path stays in the last kept layer there). A NaN `s`
is read as `+inf`: the bottom centre. "Exact" on a sigma mesh means **exact for
a field linear in `s`**; on a flat bed that is also linear in `z`, but **on a
sloping bed a field linear in `z` is not claimed**: sigma data cannot represent
it exactly in either mode. Where the sigma levels differ from node to node
(FVCOM), each stage maps `clip(z_stage / H_p, 0, 1)` into the nominal equal-layer
coordinate so that linear interpolation between the nominal layer centres matches
linear interpolation between the blended layer centres at the particle
(`integrators._sigma_uv_coord`, `sigma_nodes.nominal(..., centres=True)`).

**Cell sides** (C-grids: NEMO `cgrid`, MITgcm, Oceananigans, MOM6, ICON-O, ROMS, currents at cell centres). No table is built;
`mode.uv_vertical: linear` works on every side of a cell by itself. The speed follows straight lines between the centres of
the layers of this side, with the thickness the side has in each layer (a partial lowest layer with its own). The place inside a
layer is the fraction of the layer of the particle's cell: a thinner side is stretched over it, as with `layer`. At the interface between the layers `k-1` and `k`, of the thicknesses `h`, the speed is
`(u[k-1] h[k] + u[k] h[k-1]) / (h[k-1] + h[k])`. Above the centre of the first layer and below the centre of the last
open layer of the side the speed is that of the layer. A side that is closed in the layer of the particle lets nothing
through, and a layer in which the side is closed is not used for the layers above it (except at the open edge of a cut-out: the floor
beyond it is not known). Between two opposite sides of a cell the
speed is interpolated as before (`velocity_interpolation.md` §8). `numerics.uv_interp` stays unset (`side`); `euler`, `rk2` and
`rk4` run, forward and backward, also with layers that move with the sea surface. There the rule is exact where all layers of
a side are stretched by one factor. With the side thickness `layer` the lowest, partial layer can have another factor than the
layer above it; the speed near this one interface is then off by a part of the difference.

**`layer` or `linear` on a C-grid?** The vertical velocity is the same with both: it balances the flow of whole layers. `layer`
(the default) keeps the volume of every cell. With `linear` the flow inside a layer is not exactly free of
divergence: next to an interface it is off by up to half the difference between the two layers, with opposite signs above and below a
centre, so that it nearly cancels over a layer. The test compares with the particles that Oceananigans moved itself (own test case, 60 x 60 x 15
cells, first layer 5 m thick, 2000 particles, 30 days, layers that move). Median distance after 1 day / 30 days:

| Start | `layer` | `linear` |
|---|---|---|
| 5 m (between the first two layers) | 1.6 km / 25 km | 25 m / 0.7 km |
| 30 m | 16 m / 2.6 km | 5 m / 1.6 km |
| on the shelf | 260 m / 8.7 km | 144 m / 5.7 km |
| 300 m | 3 m / 1.8 km | 3 m / 1.7 km |

The particles of the model are one more interpolation, not the truth, and they too are read linearly in depth, which
explains part of the agreement. Take `linear` for tracks near the surface and in strong shear, and to compare with particles that a
model moved with interpolation in depth. Take `layer` for transports and volumes.

The tables of the node and element layouts are cached on the mesh per `(placement, layout)`; a table is
rebuilt whenever `mesh.sigma`, its bed array (`mesh.depth` for nodes,
`mesh.metadata["elem_bed"]` for elements) or its declaration
(`mesh.metadata["uv_data_last"]` / `["uv_data_last_elem"]`) is replaced (a
`max_levels` cut included). The table is built from their values and keeps
its own arrays; a write into one of them in place after the first use is not
seen — assign a new array to declare another prefix.

The rule at one column `c` (a vertex or an element) and particle depth `z`:

- the depth is clipped to the column, `z_c = max(p[0], min(z, p[last_c]))`:
  **above the first point and below the last usable point the value of that
  point is used** — constant ends, no extrapolation;
- between two points it is the linear blend `(1 − α) f_k + α f_{k+1}`; exactly
  on a point the point is read directly (of two coincident points, the deeper
  one — except at the surface end: at or above `p[0]` point 0 is read even
  when point 1 coincides with it, e.g. `p = [0, 0, 10]`, `z = 0` reads point
  0);
- points below `last_c` are **never read**, not even multiplied by zero, so
  dry or fill values there are harmless (FESOM2: a bottom layer the bed cuts is
  still water, and the reader refuses a NaN in it; `io_and_time/finding_files.md` §2). Points
  `<= last_c` must be finite: the
  record check (`check_depth_linear_record`) refuses a record with a
  non-finite `u` or `v` there, naming the component, node or element, point
  and record. A run checks every record once, where it stores the record it
  read (`tracking._mark_depth_linear`); the interpolators and the step
  functions trust the fields they receive.

**Walls at depth.** A column is *wet* at the particle depth when
`z <= bed_c`, its physical bed (nodes: `mesh.depth`; elements: `mesh.metadata["elem_bed"]`; `DepthPoints.bed` in
the table, unchanged by a `max_levels` cut; for the end-of-step bed wall see [bounds.md](bounds.md) §4). A wet member reads its own column
by the rule above: below its last usable point (a partial bottom layer, a
`max_levels` cut, a declared prefix ending above the bed) the value of that
point. A member whose bed lies above the particle is *dry*: it is a wall, like
the coast, and is **left out**. Not a zero velocity, which would brake every
particle along the wall, and not the dry member's bottom value read below its
bed, which could speed it up. One rule, applied by each interpolator the way it
treats the coast:

- node `barycentric`: a dry vertex is left out of the barycentric sum and the
  weights of the wet vertices are renormalised to sum to one (a negative
  weight — a particle just outside an edge, which containment accepts —
  counted as zero, so the result stays between the wet vertex values);
- `leastsq`: a dry element is left out of the plane fit over the nearest
  node's ring, as the elements beyond a coast are absent from a coastal node's
  ring;
- `edge_leastsq`: the edge to a dry neighbour is a boundary edge — its ghost
  (the own centroid mirrored across the edge) takes the own element's value at
  `z`, mirrored (`edge_leastsq_bc: freeslip`) or negated (`noslip`), the
  coastal construction; with `noslip` a wall at depth therefore brakes the flow
  as the coast does;
- element `barycentric`: a dry element is left out of each vertex's
  area-weighted mean; a vertex with no wet element is left out and the
  barycentric weights of the other vertices are renormalised (a negative
  one counted as zero, as for nodes).

With every member wet the result is exactly the layer interpolator's
arithmetic (metric, summation order, singular guard) on the depth-linear
values, and a `leastsq` fit that is singular with every member wet (a coast node
with one or two elements) gives way to the containing element as in layer mode,
read at the particle's depth (`velocity_interpolation.md` §2). When at least one
member is dry:

- the wet members cannot support the interpolator: their **area-weighted mean**
  (element areas, `build_elem_areas`) for `leastsq` (fewer than three wet
  elements, or a singular fit over them — one or two wet elements in a narrow
  trench, where no plane can be fitted) and for
  `edge_leastsq` (a singular fit: the own element and its wet neighbours);
  the **equal-weight mean** of the remaining vertex values for node and
  element `barycentric` when their weights sum below 1e-12 (the particle on a
  left-out vertex);
- no member wet (the particle below every bed of its stencil — possible
  at an intermediate Runge-Kutta stage, or for a seed before the end-of-step bed rule of [bounds.md](bounds.md) §4 acts): node
  `barycentric` reads the vertex with the largest bed, the first of the
  element's vertices on ties, at its last usable point; the element
  interpolators read the containing element at its last usable point
  (`leastsq`, whose ring does not need it, searches the containing element in
  this case only — a particle outside the mesh fails; found outside the ring
  and wet at `z`, it is read at `z`);
- `edge_leastsq` with the containing element itself dry: the area-weighted
  mean of its wet edge neighbours (no ghosts), and with none wet the
  containing element at its last usable point.

A NaN particle depth is read as `+inf`, as the layer path reads it
(`find_layer` puts a NaN depth in the deepest valid layer): dry wherever the
bed is finite, so the no-member-wet fallback.

The velocity therefore **jumps where a particle crosses the depth of a
neighbour's bed** (that member leaves or enters the stencil), as it jumps at a
layer interface in layer mode. Near the bed the two modes differ by more than
the vertical interpolation: layer mode reads every member in the row of the
nearest node's layer, a vertex or an element shallower than that layer
included — the values stored there are zeros in FESOM2 files, so a shallow
neighbour pulls the velocity (for `leastsq`, the plane fit) towards zero;
linear mode leaves that member out, and loses no speed at RK middle stages
beside a step of the bed ([bounds.md](bounds.md) §4). A uniform flow along a trench below the
bed of the shelf beside it keeps its speed in linear mode and is slowed in
layer mode (`tests/test_depth_linear_analytic.py::test_trench_wall_keeps_speed`).

In time-interpolated runs each stored value is blended in time FIRST, then
read in depth, then combined horizontally (`velocity_interpolation.md` §7);
for the 4-snapshot PCHIP the order matters. Every Runge–Kutta stage reads the
horizontal velocity at its own stage depth (Euler: the step-entry depth; RK2:
`z` and `z_mid`; RK4: `z`, `z_2`, `z_3`, `z_4`; on a sigma mesh the stage's
sigma fraction, clipped to `[0, 1]`), unclamped: a stage below a member's bed
meets that wall, a stage below every bed of its stencil the no-member-wet
fallback, and a stage above the surface reads `p[0]` everywhere.

The rule reproduces the layer answer where it should. Where every member is
wet, data uniform in depth give the layer result bit for bit wherever every
member reads a data point directly (on a point, or clipped at either end);
between points each member value `(1 − α) c + α c` is within 1 ulp of `c`,
and the velocity within a few ulp of the largest member value (2 for node
`barycentric`, 4 for element `barycentric`, 8 for `leastsq` and
`edge_leastsq`) — absolute bounds, never relative to the result. A field
linear in depth is reproduced exactly between the first and the last centre
of the columns read, and a smooth profile converges at second order in the
layer thickness, layer mode at first order
(`tests/test_interp_depth_linear.py`,
`tests/test_interp_depth_linear_elements.py`,
`tests/test_depth_linear_analytic.py`). On a sigma mesh the same holds in
`s`: data uniform in `s` give the layer result within those bounds (bit for
bit beyond the outer centres), a field linear in `s` is reproduced exactly,
stage by stage with each stage's own `H_p` (a moving surface and a sloping bed
included), and a smooth profile in `s` converges at second order in the sigma
layer thickness, layer mode at first order
(`tests/test_integrators_depth_linear_sigma.py`,
`tests/test_uv_vertical_sigma_run.py`, the sigma tests of
`tests/test_depth_linear_analytic.py`).

Scope: 3-D tracking with `euler`, `rk2` or `rk4` on z-level meshes, on
node-layout u/v (FESOM2 `unod`/`vnod`, the HEALPix dual geometry, FESOM 1.4)
with `numerics.uv_interp: barycentric`, and on FESOM2 element-layout u/v
(`u`/`v`) with `leastsq`, `edge_leastsq` (either `edge_leastsq_bc`) or
`barycentric`; the other element-layout geometry, the HEALPix pixel geometry,
is 2-D only. On FESOM-C and FVCOM sigma meshes the same table of layouts and
interpolators: element u/v (`u`/`v`) with `leastsq`, `edge_leastsq` or
`barycentric`, node u/v with `barycentric` (no element bottoms needed). On C-grids,
ROMS layers included, `uv_interp` is `side`. Every physics module that runs on a mesh in 3-D runs with `linear` too (with `integrator` `euler`, `rk2` or `rk4` and `temporal_reconstruction: linear` where velocity terms apply). The
configuration keys and refusals are in `configuration/mode.md` §2.

**FESOM 1.4 is approximated prism-wise.** FESOM 1.4 is a P1 finite-element
model: u, v, w, T and S live on the same 3-D nodes, on the levels, and vary
linearly over the tetrahedra of its 3-D mesh. KELP does not interpolate on
those tetrahedra: it combines the barycentric weights of the surface triangle
with the linear profile in depth of each vertex's own column (the rule above).
The two agree on the levels and along each node's column; inside the prism
between two levels they differ: the model's field is linear within each
tetrahedron, KELP's is barycentric at every depth and linear in depth at every
position (it holds products of the two). A FESOM2 mesh read from ASCII files without
`depth.out` has depth 0 everywhere: depth-linear data then collapse to the
surface point, as `find_layer` puts layer data in layer 0.
