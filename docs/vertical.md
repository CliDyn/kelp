# KELP vertical motion (3-D tracking)

> **Covers:** how a particle moves up and down in three-dimensional tracking — the two vertical coordinate systems (fixed z-levels and terrain-following sigma), finding which vertical layer a particle sits in, how the horizontal velocity is read in depth (per layer, or linearly in depth with `mode.uv_vertical: linear`; which of the two to choose), interpolating the vertical velocity `W`, and clamping the depth to the water column.
> **Does not cover:** the horizontal combination of the `u`/`v` vertex or element values (see `velocity_interpolation.md`); how the vertical displacement `z += W·dt` is applied within a step (see `time_integration.md`); the algebraic formulas for the vertical profile and the four horizontal-combine methods (see `interpolation.md` §2–§3).
> **Code:** `src/kelp/numerics/vertical.py:interp_w_spatial`, `src/kelp/numerics/vertical_sigma.py:interp_w_sigma_spatial`, `src/kelp/numerics/vertical.py:clamp_depth`, `src/kelp/numerics/vertical_uv.py:depth_points`, `src/kelp/numerics/vertical_uv.py:uv_bracket`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

In two-dimensional tracking a particle only ever has a longitude and a latitude;
its depth never changes. In three-dimensional tracking the particle also carries
a depth `z` (in metres, positive downward — `z = 0` is the surface, larger `z`
is deeper), and each step moves that depth up or down according to the model's
vertical velocity `W`. This document explains the machinery behind that vertical
motion: how the model's vertical layers are laid out, which layer a given
particle depth falls in, how `W` is interpolated to the particle, and how the
depth is held inside the valid water column.

The overview of the whole step is `architecture.md`.


## 1. Two vertical coordinate systems

The ocean models KELP tracks in store their fields on vertical layers, but
the two model families describe those layers differently. The mesh records which
description applies in `mesh.vertical_coord`, and the integrators dispatch on
that string to choose the right backend.

**z-level (`vertical_coord == "zlevel"`).** Here the vertical layers have
**fixed physical depths** that are the same everywhere in the domain. The
interface depths are stored directly in `mesh.sigma` as metres
(positive-down), for example `[0, 10, 20, 50, ...]`. The local bottom is a
separate per-node depth in `mesh.depth`, so two columns can use different numbers
of the shared levels but the level depths themselves never move. This is the
arrangement used by the FESOM2 z-level model. One exception: in 3-D NEMO runs
whose layers move with the sea surface, every column stretches its levels by a
factor of its own, and the depth counts from the moving surface
([nemo/moving_layers.md](nemo/moving_layers.md)).

**sigma (`vertical_coord == "sigma"`).** Here the layers are
**terrain-following**: each water column is split into the same number of layers,
but their physical depths stretch and shrink with the local water depth and the
moving free surface. `mesh.sigma` no longer holds metres — it holds the
dimensionless sigma values of the interfaces (for this model family, `1` at the
surface descending to `0` at the bottom). The physical depth of an interface in a
given column is recovered on the fly from the column thickness. With node depth
`d`, free-surface elevation (sea-surface height) `\eta`, and a minimum thickness
`D_\mathrm{min}` that guards against degenerate near-dry columns,

$$ H = \max(d + \eta,\; D_\mathrm{min}) $$

is the local column thickness, and an interface at sigma value `\sigma` sits at
physical depth

$$ z = (1 - \sigma)\, H. $$

So `\sigma = 1` maps to `z = 0` (surface) and `\sigma = 0` maps to `z = H`
(bottom). These two relations are the whole sigma geometry; they are implemented
as `column_depth` (`src/kelp/numerics/vertical_sigma.py:column_depth`) and
`sigma_interfaces_to_z` (`src/kelp/numerics/vertical_sigma.py:sigma_interfaces_to_z`).
This is the arrangement used by the FESOM-C sigma model. The key consequence is
that a sigma column's geometry depends on `\eta`, which changes every snapshot —
so layer finding and clamping in the sigma backend always take the live
free-surface elevation, whereas the z-level backend needs only the fixed levels
and the per-node bottom.

In both systems the vertical velocity field `W` is **node-based and stored at the
`K` interfaces**: `VelocityField.w` has shape `(K, N)` for `K` interfaces and `N`
nodes (it is `None` in 2-D runs). The particle's depth, by contrast, is always a
physical depth in metres regardless of which coordinate system the mesh uses —
the sigma transform is applied locally, inside the vertical kernels, and never
leaks into the particle state.


## 2. Finding the layer

Before `W` can be read, the model needs to know which pair of interfaces a
particle's depth sits between — its **mid-layer** index. With `K` interfaces
there are `K-1` mid-layers; mid-layer `k` spans the depth range from interface
`k` down to interface `k+1`.

For z-levels this is a direct bracket search against the fixed level depths.
`find_layer` (`src/kelp/numerics/vertical.py:find_layer`) returns the index
`k` such that `z_levels[k] <= z < z_levels[k+1]`, clamping a particle at or above
the surface to layer `0` and a particle at or below the local bottom to the
deepest valid layer. The deepest valid layer is itself capped by the per-node
bottom depth, so a particle never lands in a layer that lies entirely below the
sea floor at its location. `find_layers`
(`src/kelp/numerics/vertical.py:find_layers`) is the vectorised wrapper that
does this for every alive particle at once (dead particles get layer `0`).

For sigma the same idea applies, but the interface depths must first be
reconstructed for the particle's own water column from the live geometry of §1.
`find_layer_sigma` (`src/kelp/numerics/vertical_sigma.py:find_layer_sigma`)
computes each interface depth inline as `(1 - sigma_lev[k]) * H` and then
brackets the particle against those, with the same surface/bottom clamping.
`find_layers_sigma` (`src/kelp/numerics/vertical_sigma.py:find_layers_sigma`)
is the vectorised wrapper; because the column thickness `H = max(depth + eta,
Dmin)` depends on the free surface, it is given the per-node bottom depth and the
current `\eta` field as well. The integrators pass the particle's own column
`H_p` (`H_particle=`, interpolated at the particle like W, §3) instead of the
nearest node's; direct callers without it get the nearest node's column.

### 2.1 The horizontal velocity in depth: per layer, or linear

The horizontal velocity of a 3-D run sits at the **layer centres** (FESOM2
`unod`/`vnod` on the nodes and `u`/`v` on the elements, the HEALPix `uo`/`vo`,
FESOM-C `u`/`v` on the sigma layers: `K-1` rows; on C-grids the speeds on the cell sides). By default it is
**piecewise constant in depth**: every member of the interpolation stencil — a
vertex, or an element — reads the row of the particle's layer (the layer of
§2, found in the nearest node's column; on a sigma mesh in the particle's own
column), so a particle crossing a level sees the velocity jump. With
`mode.uv_vertical: linear` the same data are read **linearly in depth** between
the layer centres instead (on a sigma mesh linearly in the sigma fraction, see
*Sigma columns* below; on C-grids with levels for every side of a cell, see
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
LOWER level — for layer data. That is `find_layer`'s rule (§2): a partial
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
(`ulevels > 1` anywhere; not supported yet). A `max_levels` cut caps `last_e`
at the last kept point; the bed stays.

**Sigma columns** (FESOM-C, `vertical_coord == "sigma"`). A sigma column has
the same layers everywhere, stretched to its own height, so the coordinate of
the rule is the **sigma fraction** `s = z / H_p` of the particle's column (0 at
the surface, 1 at the bed; `H_p = max(d + η, D_min)` interpolated at the
particle as in §3) instead of the depth. The data points are the layer centres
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
(§3) and as layer mode reads every member in the row of the particle's sigma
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
it exactly in either mode.

**Cell sides** (C-grids: NEMO `cgrid`, MITgcm, Oceananigans, currents at cell centres). No table is built;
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
`z <= bed_c`, its physical bed (nodes: `mesh.depth`, the bed the end-of-step
clamp of §4 uses; elements: `mesh.metadata["elem_bed"]`; `DepthPoints.bed` in
the table, unchanged by a `max_levels` cut). A wet member reads its own column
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
  because the end-of-step clamp uses the nearest node's bed only): node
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
linear mode leaves that member out. A uniform flow along a trench below the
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
is 2-D only. On FESOM-C sigma meshes the same table of layouts and
interpolators: element u/v (`u`/`v`) with `leastsq`, `edge_leastsq` or
`barycentric`, node u/v with `barycentric` (no element bottoms needed). On C-grids
with levels `uv_interp` is `side`. No mesh takes `linear` together with a module that adds a
velocity (`windage`, `stokes`, `oil`, `iceberg`, `sea_ice` with `mode: two_state`). The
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


## 3. Vertical velocity `W` interpolation

**What `W` means inside KELP, and what the files contain.** The tracker
integrates `z += W·dt` with `z` the positive-down depth, so the internal
`VelocityField.w` is the **positive-down rate of the tracked depth**, on the
`K` interfaces. Ocean models write the opposite sign, and each reader
converts once, at read time (`src/kelp/readers/__init__.py:resolve_w_sign`):

| Producer (reader) | Variable | File convention | Conversion |
|---|---|---|---|
| FESOM2 (`fesom2`) | `w` on `nz` | positive **up**; zstar: the velocity *through* the moving interfaces (`oce_ale.F90:vert_vel_ale`) | negated |
| HEALPix CORE2 twins (`healpix`) | `wo` | positive up (remapped FESOM2 `w`) | negated |
| FESOM 1.4 (`fesom14`) | `wo` on the levels | positive up (published: `standard_name = upward_sea_water_velocity`; raw output: no attribute, the family default) | negated |
| ng5 IFS-FESOM (`healpix`) | `avg_wo` | positive up ("Time-mean upward sea water velocity"; +2·10⁻⁵ m/s at 50 m in the equatorial Pacific) | negated |
| FESOM-C (`fesomc`) | `w` (= `Wvel`) on `sigma` | positive **up**; the flux through the **sigma interfaces** per unit area, zero at the surface and the bottom (`fv_3D_vel.F90:vert_vel_sigma`) | negated; the step integrates the sigma fraction with it (below); `w_cart` is refused |
| `utils/reconstruct_w.py` output | `w` | positive **down** (KELP internal), stamped `positive = "down"` | none |
| `utils/reconstruct_w_healpix.py` output (`healpix`, `data.ncinput_w`) | `avg_wo` on `level_w` | positive up, stamped `positive = "up"` and `standard_name = upward_sea_water_velocity` (`w_reconstruction.md` §6) | negated |

The file's convention is resolved as `mode.w_positive` (`up`/`down`) >
the variable's CF `positive` attribute > its CF `standard_name`
(`upward_…`/`downward_…`) > the reader's producer default. A W
file written by `utils/reconstruct_w.py` before 2026-09-23 carries no
attribute; read it with `mode.w_positive: down`. Until 2026-09-23 no reader
converted: every FESOM2/HEALPix 3-D run moved particles vertically in the
wrong direction (`tests/test_w_sign_contract.py` now checks the sign on real output).

*Coastal FESOM (sigma).* FESOM-C writes the sigma-coordinate vertical
velocity `w` (`Wvel`): the flux through the sigma interfaces per unit area,
positive up, zero at the surface and the bottom. With `q = (1 − σ) H` the
depth below the moving surface and `H = d + η`, the particle's sigma level
obeys `dσ/dt = Wvel/H`, i.e. its sigma fraction `s = q/H = 1 − σ` obeys

`ds/dt = −Wvel / H` .

(Written as a depth rate this is `dq/dt = (1 − σ)(η_t + u·∇H) − Wvel`; the
sigma form carries the moving surface and the flow along a sloping bottom
without any derivative of `η` or `H`.) The reader supplies `W = −Wvel` on the
interfaces (sign per `mode.w_positive`, default up). The integrators
(`numerics/integrators.py`, `_euler/_rk2/_rk4_step_unfused`) advance `s` with
`ds/dt = W/H_p` at every RK stage and place the particle at
`z = s·H_p(x_stage, t_stage)`, and at the end at `z = s_new·H_p(x_new, t_end)`;
`H_p = max(d + η, D_min)` is the column height interpolated at the particle
by the same horizontal method as W (`numerics/vertical_sigma.py:
sigma_column_height`; exact for a linear bottom with `leastsq` and
`barycentric`, the nearest node's column with `nearest`), and `η` at each
stage is the step's own temporal interpolant (linear, PCHIP, across the cycle
seam). The surface at the start and at the end of every step comes from
one function of time in the tracking layer (`tracking.py:_eta_at_time`: the
PCHIP value where a 4-snapshot stencil exists and PCHIP is on, else the
linear payload blend; in discrete mode the end is the next record), so the
end of one step and the start of the next are bit-identical — `s` is
continuous across steps even where consecutive steps interpolate `η`
differently (a steady-fallback step, `dt` not fitting the file step, between
PCHIP steps blends the surface linearly between its start and end), and a
resumed run reproduces the continuous one. The layer of the horizontal velocity, the depth clamp and the
diffusion kicks use the same `H_p` (the horizontal kick keeps `s`, the Az kick
reflects in the end-of-step column); with `mode.uv_vertical: linear` the
horizontal velocity is read at each stage's `s = clip(z / H_p, 0, 1)` instead
of a layer (§2.1). With a linear time interpolant, a linear
bottom and a uniform `σ̇` the discrete solution is exact
(`tests/test_fesomc_w_contract.py::TestSigmaIntegration`: tide + slope +
flow + flux, Euler/RK2/RK4, forward/backward, uniform and stretched σ, to
1e-9 relative); with a `σ̇` linear in `s` (an exponential exact solution) the
schemes converge at orders 1/2/4 (`TestSigmaStepOrder`).

W is sampled **along the sigma surfaces**: every neighbour column of the
horizontal stencil is evaluated at the particle's σ, `z_j = (z/H_p)·H_j`
(`numerics/vertical_sigma.py`); sampling at the particle's depth mixed sigma
levels on a sloping bottom. FESOM-C's other diagnostic, `w_cart`
(`vert_vel_cart`), is **refused**: its flux term is `z_mid (Wvel_t − Wvel_b)`
instead of `z_t Wvel_t − z_b Wvel_b`, so it lacks the dia-sigma part of the
Cartesian velocity. On sigma meshes the recorded `vel_w` is `W = −Wvel`, the
dia-sigma flux positive down, not the rate of `z` (the flow value: the same sign in forward and
backward runs, like `vel_u`/`vel_v`). As for every recorded velocity (output format 2,
`io_and_time/output_details.md` §5.4), it is the value evaluated at the start of the step that
ends at the record, NaN wherever the particle was not alive through that step,
and a 2-D run writes no `vel_w` variable at all.

*zstar.* FESOM2's `w` is not the Cartesian vertical velocity: interfaces
sit at fixed zstar coordinate `s` and move with the sea surface, and `w` is
the flow through them. The particle's zstar coordinate obeys
`ds/dt = w·H/(H+η)`; KELP integrates `w` itself on the fixed reference levels
(where the horizontal velocities also live), i.e. it drops the factor
`H/(H+η)` — a relative error `η/H` in the vertical RATE (about 10⁻⁴ in the deep
ocean, 1–2 % on a 50–100 m shelf; the regional crops carry no `ssh`, so the
factor cannot be applied there). Integrated over a trajectory this is at most
`η/H` times the particle's total vertical excursion, and it can accumulate
when `w` and `η` are correlated. Separately, the recorded depth is the zstar
(reference) depth, which differs from the physical depth by `η·(1 − z/H)` at
any instant (at most |η|, under a metre in CORE2).

Interpolating `W` to the particle is a **two-stage** operation: first a vertical
interpolation that collapses the `(K, N)` interface field to one value per node
at the particle's depth, then a horizontal combine that blends those node values
into a single value at the particle's longitude and latitude.

**Stage 1 — vertical, per node.** At each node involved, `W` is linearly
interpolated between the two interfaces that bracket the particle depth (the
layer found in §2), with hard clamping to the surface and bottom interface (no
extrapolation past the ends of the column). The z-level kernel is
`interp_w_linear` (`src/kelp/numerics/vertical.py:interp_w_linear`, single
particle `_interp_w_linear_single`); the sigma kernel is `interp_w_sigma_linear`
(`src/kelp/numerics/vertical_sigma.py:interp_w_sigma_linear`), which
reconstructs the interface depths from `H` exactly as in §1 before bracketing.
The formula for this linear blend is in `interpolation.md` §2 and is not repeated
here.

**Stage 2 — horizontal combine.** The per-node `W` values from the 1-ring
stencil around the nearest node — the centre node plus the unique nodes of the
elements touching it, built by `_collect_neighbour_nodes`
(`src/kelp/numerics/vertical.py:_collect_neighbour_nodes`) — are combined by
one of four methods, selected with the configuration key `numerics.w_interp`:

- **`nearest`** — use the vertical profile at the nearest node only (it does not
  enter the horizontal stencil at all);
- **`leastsq`** *(the default)* — a least-squares plane fit over the 1-ring node
  values;
- **`barycentric`** — locate the 1-ring element that contains the particle and
  blend its vertex `W` values;
- **`idw`** — inverse-distance-squared weighting over the 1-ring nodes.

These are dispatched by integer flag inside the kernels — the constants are
`W_NEAREST = 0`, `W_LEASTSQ = 1`, `W_BARYCENTRIC = 2`, `W_IDW = 3` — so the hot
loop never branches on a string. The dispatcher is `interp_w_spatial`
(`src/kelp/numerics/vertical.py:interp_w_spatial`) for z-levels and
`interp_w_sigma_spatial`
(`src/kelp/numerics/vertical_sigma.py:interp_w_sigma_spatial`) for sigma; the
per-method formulas are in `interpolation.md` §3 and are not re-derived here.

**Bottom-aware per-neighbour clamping.** When stage 1 samples the vertical
profile at a *neighbour* node, the evaluation depth is clamped to that
neighbour's own bottom: `z_eval = min(z, node_bottom)`. Without this, a particle
near the sea floor could pull a below-bottom `W` from a shallower neighbour into
the horizontal blend. Clamping each neighbour to its own column keeps the
contribution physical. Every method also degrades gracefully — if its stencil is
unusable (too few neighbours, a singular fit matrix, or no containing element),
it falls back to the nearest-node bottom-aware profile value, so the result is
always a finite `W` and never NaN.

### 3.1 No vertical motion of the water: `mode.w_source: zero`

Many archives hold `u` and `v` but no vertical velocity. `mode.w_source: zero` runs them in 3-D: the reader looks for no w and
computes none, and the water has **no vertical motion relative to the layers**. It works with every reader. The run and `kelp info`
say `vertical velocity of the water: none (mode.w_source: zero)`, and the output has the attribute `w_source`.

What a particle without own motion then does depends on the mesh:

- On z-levels with velocities at nodes or elements (FESOM2, FESOM 1.4, HEALPix) its depth stays the same, and it is held above a floor that rises.
- With velocities on the cell sides (C-grids, `lonlat_centre`) it keeps its fractional level. In a cell whose lowest layer is thinner
  or thicker, its depth changes with it: metres on a shelf, 100 m and more in thick deep layers. With layers that move, it rises and falls with the sea surface.
- On sigma levels (FESOM-C) it keeps its share of the water column, so it follows the bottom.

Everything else still acts: the speeds of the physics modules (settling, swimming), vertical mixing (`diffusion.az_const`) and the rules at
the surface and the floor. The statistic `w` is then 0.

**When it fits:** particles that sink, rise or swim much faster than the water moves up and down; short runs near the surface; a
test of how much w matters. **When it does not fit:** upwelling, fronts, convection, the deep circulation. There, use output with w, or compute it
where KELP can ([w_reconstruction.md](w_reconstruction.md)). In a report say that w was set to zero.

`file` is the opposite statement: w comes from the files. Readers that compute w from the flow (NEMO `cgrid`, MITgcm, Oceananigans) refuse
it. A resumed run must have the same `w_source` as the first one.


## 4. Depth clamping

After the vertical displacement has been applied the particle's new depth must be
held inside the water column: not above the surface, not below the bottom. This
clamp runs **after** the step has moved the depth (see `time_integration.md` for
where in the step sequence it sits), against the per-node bottom at the
particle's nearest node.

Without a physics module this is all that happens at the bed and at the surface: the
particle stays `ALIVE` and keeps moving. Statuses for contact with the bed or the surface
exist only as boundary outcomes of a module.

For z-levels, `clamp_depth` (`src/kelp/numerics/vertical.py:clamp_depth`)
clamps the depth into `[z_levels[0], node_depths[nearest_node]]` — the surface
interface (typically `0` m) at the top and the local bottom depth at the bottom.

For sigma, `clamp_depth_sigma`
(`src/kelp/numerics/vertical_sigma.py:clamp_depth_sigma`) clamps against the
**live** column. The surface boundary is fixed at `z = 0`; the bottom boundary is
the local thickness `H = max(depth + eta, Dmin)` minus a small offset `z0b_min`,
which keeps the particle strictly above the bed rather than exactly on it.
Because `H` carries the free-surface elevation, the sigma clamp follows a moving
sea surface and a drying/wetting column from one snapshot to the next. The
integrators clamp in the particle's end-of-step column `H_p` (`H_particle=`),
the same column the sigma step placed it in (§3).

Dead particles pass through both clamps unchanged.

**Ice shelves.** On a FESOM2 mesh with ice-shelf cavities particles are not kept below the ice: they can enter it and
stop there, still `ALIVE`, and rising ones go through it to the sea surface. A 3-D run and `kelp info` warn. Tracks
elsewhere are not affected.

## 5. What is called when

For a 3-D step the integrator detects three-dimensionality automatically (the
velocity field carries a `W` and the horizontal velocity is layered) and runs the
vertical pipeline around the horizontal update. Every stage dispatches on
`mesh.vertical_coord`, so the same call sequence serves both coordinate systems:

1. **Find the layer** — `find_layers` (z-level) or `find_layers_sigma` (sigma),
   giving each particle its mid-layer index.
2. **Interpolate `W`** — `interp_w_spatial` (z-level) or `interp_w_sigma_spatial`
   (sigma), with the horizontal method taken from `numerics.w_interp`.
3. **Advance the depth** — `z += W·dt` (the integrator's vertical update; see
   `time_integration.md`).
4. **Clamp the depth** — `clamp_depth` (z-level) or `clamp_depth_sigma` (sigma).

A depth-linear horizontal velocity (§2.1) skips step 1 for `u`/`v`: each
stage hands its depth (on a sigma mesh its sigma fraction) to the interpolator
instead, and no stage looks a layer up for `u`/`v` (W brackets the depth itself
either way).

On z-level meshes some combinations run **fused** 3-D kernels, which do the whole step in one compiled pass: Euler with
element-layout `leastsq` u/v and `w_interp` `nearest`/`leastsq`, and RK2 with node-layout `barycentric` u/v and `w_interp`
`nearest`/`barycentric`. Everything else, sigma meshes and velocities on the cell sides included, takes the unfused path. The
difference is speed only, the results are the same bit for bit (`tests/test_fused_3d_bary.py`); which run takes which path
stands in `time_integration.md` §6.
