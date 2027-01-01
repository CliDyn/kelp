# KELP velocity interpolation

> **Covers:** how the horizontal `u`/`v` velocity at a particle is computed once its nearest node and containing element are known — the default least-squares plane fit (and why it is particle-centered), the barycentric/Wachspress vertex blend, and node- vs element-based velocity layouts.
> **Does not cover:** the NEMO and MITgcm C-grid user guides (see `nemo.md` and `mitgcm.md`) or writing a C-grid reader (see `writing_a_cgrid_reader.md`); finding the nearest node / containing element (see `localization.md`); the full weight formulas and normal-equation derivations (see `interpolation.md` §1, §1.1, §7); the vertical `W` velocity (see `vertical.md`); where the velocity layout is detected on input (see `io_and_time.md`, `configuration.md`).
> **Code:** `src/kelp/numerics/interpolate.py:_interp_leastsq_core`, `src/kelp/numerics/interpolate.py:_interp_barycentric_core`, `src/kelp/numerics/interpolate.py:_interp_barycentric_core_dl`, `src/kelp/numerics/interpolate.py:_interp_leastsq_core_dl`, `src/kelp/numerics/interpolate.py:get_interpolator`, `src/kelp/numerics/side_velocity.py:_interp_side_core`, `src/kelp/numerics/side_velocity.py:interp_side_velocity_3d`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

This document explains how the tracker turns a particle's position into a
velocity vector `(u, v)` in metres per second. By the time this step runs,
*localization* (the subject of `localization.md`) has already supplied the two
facts it needs: the **nearest mesh node** and, for the `barycentric` and
`edge_leastsq` methods, the **containing element**. From there the model fields — discrete velocities stored
on the mesh — are blended into a single value at the exact particle location.
That blend is the interpolation described here; the integrator then uses
`(u, v)` to advance the particle (see `time_integration.md`).

The companion overview is `architecture.md`. This document adds the call-flow,
the input/output contracts (including the success flag that decides whether a
particle survives the step), and the rules for *when* each method is used. For
the algebraic derivations — the normal equations, the Wachspress formula, the
polygon weights — link out to `interpolation.md` rather than expecting them
here.


The methods for elements and nodes start from the particle's **nearest node** delivered by the grid hash
(`localization.md`). That anchor is exact only where the window provably contains the true
nearest node; where it does not (high latitude of a rotated frame, a small explicit cell) the
least-squares ring and the containment start differ from the exact-anchor run — a stencil
perturbation, not a failure — unless `mesh.exact_nearest` is on, which is the default.

## 1. Three methods, one registry

There are three horizontal velocity interpolators for velocities on elements and
nodes, and the configuration key `numerics.uv_interp` chooses between them (the
fourth value, `side`, belongs to C-grid meshes and is set by the reader: §8):

- **`leastsq`** (the default) — a least-squares plane fitted to the velocities
  of the elements surrounding the nearest node (§2).
- **`barycentric`** — a vertex blend over the single element that contains the
  particle, using barycentric weights on triangles and Wachspress weights on
  quadrilaterals (§3).
- **`edge_leastsq`** — the FESOM-style elemental fit: the same least-squares
  plane, but over the containing element and its edge-sharing neighbors (3 for
  a triangle, 4 for a quad), with boundary edges replaced by mirrored ghost
  points carrying the `numerics.edge_leastsq_bc` lateral boundary condition
  (`freeslip` default / `noslip`). Formula-level details:
  `interpolation.md` §1.2.

All are reached through a small registry rather than by name-checking in the
hot loop. `get_interpolator(name, edge_leastsq_bc="freeslip")`
(`src/kelp/numerics/interpolate.py:get_interpolator`) maps the config string
to the vectorised function — `"leastsq"` → `interp_leastsq`, `"barycentric"` →
`interp_barycentric`, `"edge_leastsq"` → `interp_edge_leastsq` (a
`functools.partial` binding the non-default boundary condition when asked),
`"side"` → `interp_side_velocity` — and raises a `ValueError` listing the valid
names if the string is anything else. Each method also has a single-particle
twin, resolved by `get_interpolator_single(name)`
(`src/kelp/numerics/interpolate.py:get_interpolator_single` →
`interp_leastsq_single` / `interp_barycentric_single` /
`interp_edge_leastsq_single` / `interp_side_single`); these are kept as the single-point API (tests
and direct callers); the Runge-Kutta stages go
through the vectorised `_interp_uv_at`. The registry contract is simply: a name resolves to a
function with a fixed signature, and the rest of the code never needs to know
which method is active.


## 2. Least-squares plane fit (default)

The default method (`src/kelp/numerics/interpolate.py:_interp_leastsq_core`)
fits a **plane** to the velocity samples around the particle and reads the
velocity off that plane. The element-centre velocities of the ring of elements
touching the nearest node (typically about six around an interior node, found
via `node_to_elems` — see `localization.md` §2) are the samples; the model is

$$
u(x, y) = a_0 + a_1\,dx + a_2\,dy,
$$

and the same fit is done independently for `v`. Solving for the three
coefficients `(a0, a1, a2)` is a 3×3 linear least-squares problem; the code
builds the symmetric normal matrix and right-hand side in one pass over the ring
elements, then solves with the Sarrus determinant and Cramer's rule. The full
normal-equation assembly is written out in `interpolation.md` §1.

### Particle-centered coordinates

The key implementation choice is that the element-centre coordinates are
expressed **relative to the particle**, not in absolute degrees. Each element
centre is first scaled from degrees to approximate metres with a per-latitude
metric factor

$$
z_0 = \cos(y_p\cdot\mathrm{DEG2RAD})\cdot \mathrm{METERS\_PER\_DEG\_LAT},
$$

and then shifted so the particle sits at the origin:

$$
e_x = \mathrm{lon}_{\mathrm{elem}}\cdot z_0 - x_p\,z_0,
\qquad
e_y = \mathrm{lat}_{\mathrm{elem}}\cdot \mathrm{METERS\_PER\_DEG\_LAT} - y_p\,\mathrm{METERS\_PER\_DEG\_LAT}.
$$

Because the particle is the origin, `dx = dy = 0` *at the particle*, so the
interpolated velocity is simply the constant term:

$$
u = a_0, \qquad v = a_0^{\,V}.
$$

There is no separate evaluation step — fitting the plane and reading the value
are the same operation.

This centering is not a convenience; it is what keeps the fit numerically
sound. There exists a legacy absolute-coordinate variant of this kernel, kept
in the module only for comparison, that builds the same normal matrix from raw
`lon·z0` / `lat·metric` values. Those values are large
(hundreds of kilometres from the equator and prime meridian), and the entries of
the normal matrix then differ by many orders of magnitude. Computing the
determinant of such a matrix loses almost all significant digits to
**catastrophic cancellation** — large nearly-equal products subtracted from one
another — and the resulting velocity is corrupted. Centering on the particle
makes every coordinate a small displacement (metres, not thousands of
kilometres), the matrix entries become comparable in size, and the determinant
is computed accurately. The centered kernel above is the one actually used; the
absolute-coordinate variant is retained only as a documented reference and is
never called in a tracking run.

### Beside a coast: the containing element

A node on a convex piece of coast can have only one or two elements around it,
or elements whose centres lie on one line. No plane goes through so few points:
the normal matrix is singular (`|det| < 1e-30`, or the scale-relative
`|det| < 1e-12 · |a11·a22·a33|`, which is the test that fires on a
rank-deficient ring; `interpolation.md` §1). On a regular triangulation every
second node of a straight coast is of this kind.

A particle beside such a node lies in the water, up to half a cell from the
coast. It takes the velocity of the **element that contains it**, constant in
the element, in the layer the particle is in (zero where the element's bed lies
above that layer; with depth-linear velocities the element is read at the depth
of the particle, §7). The element is searched in this case only, so a normal
step costs what it did, and always from the nearest node, so that
`elem_search: local` and `walk` give the same result. In FESOM-C a particle in
an element that has fallen dry reads the velocity the file holds there; where that is
zero, it lies still until the water comes back.

The rule has the same shape in every variant of the method: the steady field,
the blend of two records, PCHIP in time (the containing element's value is
formed in time as the elements of the fit are), layers on z-levels and sigma,
RK45, and the velocities the statistics sample. RK45 takes the containing
element only where the step would otherwise end the particle: a trial substep
that runs into such a node is first repeated with a smaller one.

The fit is used wherever it can be made, also when its element centres lie
almost on one line. Such a fit extrapolates: with three elements at a coast
node of an irregular mesh the weights add up to 5 to 10 in absolute value at
worst (1 is a plain mean), and three centres that deviate from a line by 1 % of
a cell give about 70. Unusually large velocities beside a single coast node can
come from there; `barycentric` never extrapolates.

**The methods in a narrow channel.** A flow without divergence, tangential to
the coast everywhere, through a gap of two cells (11 km); 100 particles across
the inflow, RK4 with 1800 s, 58 days, element velocities. By the stream function
none should touch the coast:

| `uv_interp` | ended at the coast | where | drift across the streamlines, median / largest |
|---|---|---|---|
| `leastsq` | 5 of 100 | 4 within 12 m of the straight coasts, 1 at the end of the wall | 0.4 % / 6 % of the transport |
| `barycentric` | 30 | the corners before the channel | 0.01 % / 0.06 % |
| `edge_leastsq`, `freeslip` | 18 | the corners and the entrance | 0.8 % / 11 % |
| `edge_leastsq`, `noslip` | 11 | the same, slower beside the coast | 0.9 % / 12 % |

Every end there is a step, or a stage of one, that crosses the coast. None of the methods keeps the
flow strictly tangential in the last half cell. For runs near a coast the
default `leastsq` loses the fewest particles; `barycentric` follows the flow
most closely away from corners; `edge_leastsq` with `freeslip` turns the flow
along the coast in every coast element, and `noslip` slows it there (its side
effects: `interpolation.md` §1.2). In a uniform current along a straight coast
all of them but `noslip` carry a particle the full way at any distance from the
coast. What
happens to a particle that does reach the coast is the choice of the beaching
criteria (`beaching.md`).

### Success flag and failure

`_interp_leastsq_core` returns `(u, v, ok)`. The `ok` flag is `False` only where
the fit cannot be made **and** no element contains the point: a stage of the
integrator that crossed the coast beside such a node. The caller then treats the
particle as having left the domain: its position is reverted to the pre-step
value and its status is set to OUTSIDE (the same handling localization applies
on a containment miss). A successful fit returns
the velocity already multiplied by the `time_dir` sign, so backward tracking
(`time_dir = -1`) reverses the flow with no extra branching.


## 3. Barycentric / Wachspress vertex blend

The alternative method
(`src/kelp/numerics/interpolate.py:_interp_barycentric_core`) does not fit a
plane. It locates the single element that **contains** the particle (via
`_find_containing_element_local`, see `localization.md` §5), reads a velocity
value at each of that element's vertices, and blends them with weights that
depend on where the particle sits inside the cell.

**The weights** come from `mesh._polygon_weights`
(`src/kelp/core/mesh.py:_polygon_weights`), the same weight dispatcher used by
barycentric `W`, scalar sampling, and `mesh._polygon_contains`:

- a **triangle** (`nv == 3`) uses classical barycentric weights
  (`_barycentric_weights_tri`);
- a **quadrilateral** (`nv == 4`) uses **product-form Wachspress** weights
  (`src/kelp/core/mesh.py:_wachspress_weights_quad`) — a smooth,
  vertex-order-invariant generalisation of barycentric coordinates in which all
  four vertices contribute; the form is division-free, so it is valid on edges
  and vertices too (no guards, no fallback — convex quads are a mesh
  contract).

The weight formulas are derived in `interpolation.md` §1.1 and §7.

**The vertex values** depend on the velocity layout (§4):

- **node layout** — the velocity is stored at nodes, so the vertex value is a
  direct lookup;
- **element layout** — the velocity is stored at element centres, so the value
  *at* a vertex is reconstructed as the **area-weighted average** of the
  elements sharing that vertex (`node_to_elems`, weighted by element areas from
  `build_elem_areas`).

The blend is computed on a local metric plane built around the **element
centroid** (not the particle, as in §2). Vertex and particle longitudes are
unwrapped relative to the first vertex so a dateline-straddling cell does not
collapse its projection origin, and coordinates are scaled with `mesh.r_earth`.
The radius only sets the units of the projection: the barycentric/Wachspress
weights are scale-invariant (they are ratios of areas), so the returned velocity
does not depend on `r_earth`.

**Exactness.** The blend reproduces a constant velocity field exactly in both
layouts. It is exact for a *linear* field only in the node layout; in the
element layout the vertex reconstruction (area-averaging neighbouring element
centres) smooths the field, so linear gradients are not reproduced exactly.

As with the least-squares method, the core returns `(u, v, ok)`; `ok` is `False`
when the particle has no containing element, when the cell has fewer than three
distinct vertices, or when the weight computation degenerates — and the caller
again reverts the particle to OUTSIDE.


## 4. Node vs element velocity layout

Meshes of triangles and quadrilaterals have horizontal velocity in one of two places, and
`VelocityField.uv_layout` records which one a given run uses (`"side"`, the third value, is §8):

- **element layout** (the FESOM default) — `u` and `v` live at element centres,
  one value per element. This is the natural input for the least-squares fit,
  which is built around element-centre samples.
- **node layout** — `u` and `v` live at mesh nodes (for example the `unod` /
  `vnod` fields), one value per node.

How each interpolator handles the two:

- **`leastsq`** is *element-centre math*: it fits a plane to the velocities of
  the elements around the nearest node. It has no meaning for node-stored
  velocity.
- **`barycentric`** handles both, branching on `uv_layout`: node values are read
  directly at the cell vertices, element values are area-averaged onto the
  vertices first (§3).

Because of this, `leastsq` on node-layout velocity is **rejected fail-fast**.
The tracking layer validates the combination (`_validate_uv_compat`): node
layout with `uv_interp = "leastsq"` raises a `ValueError` before any tracking
work, with a message directing the user to `uv_interp: barycentric`. The check
runs twice — once as a metadata-only probe before the output writer is created
(also in `kelp info`),
and once as a step-0 backstop inside the realization loop for callers that
bypass the probe. Where and how the layout is detected from the input files is
covered in `io_and_time.md` and `configuration.md`.

A **depth-linear** field (`uv_vertical` `"level"` or `"layer_linear"`, §7) is
evaluated by the same layout rule: node layout (`"level"` or
`"layer_linear"`) by `barycentric` only; element layout (`"layer_linear"`:
FESOM2, FESOM-C or FVCOM `u`/`v` with `mode.uv_vertical: linear`) by `leastsq`,
`edge_leastsq` and `barycentric`; side layout (`"layer_linear"`) by `side` (§8). `leastsq` and `edge_leastsq` refuse a depth-linear node
field with a `ValueError` naming the layout and the interpolator; the
nearest-element read and every single-particle entry refuse any depth-linear
field; both before reading any data. With the option on, the tracking layer
checks the layout and the interpolator against that table at the same sites as
above and once more at the entry of each realization, and, for element
layout on a z-level mesh, that the mesh declares the element bottoms and has
no ice-shelf cavities (`configuration.md`, `mode.uv_vertical`; a sigma mesh
needs neither).


## 5. What is called when

Inside the integrator hot loop, the chosen interpolator is invoked once per
substep, per alive particle (dead particles are skipped — see `localization.md`
§6). The call-flow depends on whether a fused Numba kernel is in play:

- **Fused 2-D kernels** (Euler / RK2 / RK4 for 2-D tracking, and the fused 3-D
  Euler kernel) call `_interp_leastsq_core` directly (a depth-linear
  element field: the 3-D Euler twin `_fused_euler_step_3d_dl` calls
  `_interp_leastsq_core_dl`, §7). Two time-aware
  variants call a sibling core that fits the same least-squares plane but
  blends the per-element value in time first: `_interp_leastsq_core_tinterp` (the
  two-snapshot linear blend) and `_interp_leastsq_core_pchip4` (the four-snapshot
  monotone-cubic PCHIP blend; see `time_integration.md` §4). The leastsq kernel
  math *is* the least-squares fit, so those kernels are only eligible when
  `uv_interp == "leastsq"` on element-layout velocity.
  **Node-layout `barycentric` with a next snapshot supplied**
  takes its own fused RK2/RK4 kernels (`_fused_rk{2,4}_step_2d_bary_tinterp` →
  `_interp_barycentric_core_tinterp`, the same nested time blend applied per
  VERTEX on the untouched barycentric geometry); with `mesh.exact_nearest:
  false` they are gated additionally on the grid-hash density certificate
  (`grid_hash_dense_for_elements` — see `time_integration.md` §5; under the
  default guard they search exactly in-kernel and fuse on any mesh). 3-D RK2
  on z-level meshes has its own fused barycentric kernel (steady, linear or
  PCHIP in time). Element-layout barycentric, steady 2-D runs, `edge_leastsq`, walk-carried
  elements and, with the guard off, certificate-denied meshes (HEALPix polar
  rows) take the **unfused dispatcher path** instead.
- **Unfused dispatcher path** calls the vectorised registry function —
  `get_interpolator(uv_interp)` → `interp_leastsq`, `interp_barycentric` or
  `interp_edge_leastsq` —
  over the alive subset of particles. This is the path used for the non-default
  methods outside the fused-bary exception above, and the RK2/RK4 and sigma 3-D
  paths.
- **3-D Runge-Kutta stages** after the first evaluate at per-particle sample
  points fed through `_interp_uv_at` to the same vectorised (parallel) registry
  kernels via a shallow stage state. The single-particle twins from
  `get_interpolator_single` serve the diffusion-kick revalidation and direct callers.

In every case the interpolator returns `(u, v, ok)` per particle; `ok = False`
sends that particle OUTSIDE as described in §2 and §3, and the integrator
advances only the particles that interpolated successfully.

## 6. 3-D layer-indexed barycentric cores

The fused 3-D RK2 kernel interpolates node-layout u/v with layer-indexed
twins of the barycentric time-blend cores:
`_interp_barycentric_core_tinterp_3d` (nested two-level linear blend per
vertex, endpoint shortcuts identical to `_make_stage_vels`) and
`_interp_barycentric_core_pchip4_3d` (per-vertex 4-snapshot
Fritsch–Carlson cubic via `_pchip_value_scalar`).  Geometry — containment
search, compacted vertex ring, centroid-anchored dateline-safe metric
projection, `_polygon_weights` — is that of the 2-D core; the only difference is that every vertex read happens at the
particle's mid-layer (`u[layer, node]`), because u/v are layer-piecewise
in the vertical. A depth-linear field (§7) is read linearly in depth instead,
by the `_dl` twins of these cores.

## 7. Depth-linear horizontal velocity (`uv_vertical`)

With `mode.uv_vertical: linear` the layer-centred u/v are linear in depth
between the layer centres (a reader with level data, `uv_vertical =
"level"` — the FESOM 1.4 reader — between the levels); the rule — the data
points, each column's last usable point, constant ends, never a point below
the bed, a stencil member dry at the particle depth as a wall — is in
`vertical/uv_in_depth.md` §2.1, with the note that for FESOM 1.4 this
barycentric-times-linear-in-depth reading is a prism-wise approximation of the
model's own interpolation on tetrahedra. Every route below reads each particle
at its own depth `state.z` (the `layer` argument is ignored) and trusts the
values it receives: a run checks every record once
(`check_depth_linear_record`), where it stores it. On a sigma mesh (FESOM-C, FVCOM)
the routes are the same
and `state.z` holds the stage's sigma fraction `s = clip(z / H_p, 0, 1)` (or the
nominal equal-layer coordinate where the levels differ from node to node),
which the integrators put there; the table's points are the sigma layer
centres in `s` and every column is wet to the bed (`bed = +inf`), so no member
is ever a wall and no fallback runs (`vertical/uv_in_depth.md` §2.1, *Sigma columns*).

**Node layout.** `interp_barycentric` hands such a field to
`_interp_barycentric_dl` → `_loop_interp_bary_dl` →
`_interp_barycentric_core_dl`. The geometry — containment,
the elements hint of the edge walk, the compacted vertex ring, the
centroid-anchored projection, `_polygon_weights` — is the node-layout
`_interp_barycentric_core`'s; the vertex value differs: at vertex `nd`,
`(k, α) = uv_bracket(p, last[nd], z)` and `u_nd = uv_at(u, nd, k, α)`
(`src/kelp/numerics/vertical_uv.py`). A vertex whose bed lies above the
particle (`z > bed[nd]`, `bed` = `mesh.depth`; `uv_wet`) is a wall, left out
of the sum like the coast, and the weights of the wet vertices are
renormalised (`_dl_node_wall`), a negative one (a particle just outside an
edge, which containment accepts down to `-1e-6`) counted as zero so that the
result stays a convex blend of the wet vertex values: their equal-weight mean
when those weights sum below 1e-12; with no vertex wet, the vertex with the
largest bed (the first on ties) at its last usable point; with every vertex
wet, the plain sum — the arithmetic of the layer kernel (`vertical/uv_in_depth.md` §2.1).

**Element layout** (`"layer_linear"`, FESOM2, FESOM-C or FVCOM `u`/`v`). Each
interpolator has its own route, on the element table `depth_points(mesh,
"layer_linear", "element")` (the FESOM2 reader's element bottoms; on a sigma
mesh none) and the element areas
(`build_elem_areas`): `interp_leastsq` → `_interp_leastsq_dl` →
`_loop_interp_leastsq_3d_dl` → `_interp_leastsq_core_dl`;
`interp_edge_leastsq` → `_interp_edge_leastsq_dl` →
`_loop_interp_edge_lsq_3d_dl` → `_interp_edge_leastsq_core_dl`;
`interp_barycentric` → `_interp_barycentric_dl` (both layouts) →
`_loop_interp_bary_elem_dl` → `_interp_bary_elem_core_dl`. Element `e` is
read at `(k, α) = uv_bracket(p, last[e], z)`, `u_e = uv_at(u, e, k, α)`, and
is wet while `z <= bed[e]` (`bed` = `mesh.metadata["elem_bed"]`). Each core
keeps its layer core's geometry and arithmetic — the `leastsq` ring around
the nearest node with its metric, antimeridian gate, summation order, Sarrus
determinant and singular guard; the `edge_leastsq` containment, compacted
ring, ghosts and guard; the element `barycentric` containment, projection,
`_polygon_weights` and area-weighted vertex mean — and leaves dry members out
as `vertical/uv_in_depth.md` §2.1 describes: out of the `leastsq` fit, a boundary edge
with the `edge_leastsq_bc` ghost for `edge_leastsq`, out of each vertex mean
(and a vertex without a wet element out of the sum, the weights of the others
renormalised as for nodes, a negative one counted as zero) for `barycentric`.
The fallbacks share one helper, `_dl_elem_wet_mean`: the area-weighted mean of
the wet elements of a list and, when none of them is wet, one given element
(the containing element) read at `z`; it also returns how many were wet.
`edge_leastsq` and element `barycentric` take the edge walk's pre-validated
elements (`elems=`) as their layer twins do; `leastsq` needs no containing
element except in its no-member-wet fallback, where it searches one
(`_find_containing_element_local`). The fused 3-D Euler kernel has a
depth-linear twin, `_fused_euler_step_3d_dl`, which inlines
`_interp_leastsq_core_dl` — bit for bit the unfused step. There is no
fused element-layout RK2 or RK4 kernel in 3-D: their stages go through the
vectorised interpolators above.

The fused 3-D RK2 kernels (node layout) have depth-linear twins of their
time-blend cores, `_interp_barycentric_core_tinterp_dl` and
`_interp_barycentric_core_pchip4_dl`.
Per vertex they blend every stored value they need in **time first** (the
same expressions and endpoint shortcuts as the layer twins;
`_tinterp_point_uv` widens each stored value to float64 before the blend),
**then** apply the vertical rule to the blended values, **then** combine the
vertices with the same walls at depth (a dry vertex is never read, not even
blended in time) — bit for bit the unfused path, which materializes the time
blend before `_interp_barycentric_core_dl`. PCHIP is not linear, so the order
is part of the contract (the vertical-first result differs).

Exactness: where every member is wet, depth-uniform depth-linear data
reproduce the layer answer bit for bit wherever every member reads a data
point directly (the depth on a point, or clipped at either end); between
points each member value `(1 − α)·c + α·c` is within 1 ulp of `c`, and the
combined velocity within 2 ulp of the largest vertex value for node
`barycentric`
(`tests/test_interp_depth_linear.py::test_depth_uniform_field_reproduces_layer_answer`),
within 4 ulp for element `barycentric` (two levels of weighted means) and
within 8 ulp for `leastsq` and `edge_leastsq` (plane fits) of the largest
element value (`tests/test_interp_depth_linear_elements.py`) — absolute
bounds: when member values of opposite sign cancel, the relative error of the
result is unbounded. Where a member is dry the layer kernel still reads it and
the two answers differ by design.

## 8. Exact C-grid interpolation (`side`)

`uv_interp: side` (used for meshes with `Mesh.sides`, such as NEMO with
`mesh.nemo_grid: cgrid` and `mesh.type: mitgcm`, `oceananigans`, `mom6`, `icon`, `roms` and `lonlat_centre`, see `nemo.md`,
`mitgcm.md`, `oceananigans.md`, `mom6.md`, `icon.md`, `roms.md`, `lonlat_centre.md`, and `writing_a_cgrid_reader.md`) does not
interpolate a point velocity from nodes: it moves the particle with the model's
side fluxes (Delandmeter and van Sebille 2019). The mesh elements are the
quadrilateral cells (corners in order SW, SE, NE, NW); `SideGrid` maps each
cell to its four sides `(W, E, S, N)` via `cell_sides` and `cell_side_sign`.
Each record carries `VelocityField.u` of length `S` (the active cell sides;
`(K, S)` in 3-D), an empty `v`, and `uv_layout = "side"`.

- **Flux form.** In the containing cell `e`, the speeds along the cell's own
  `+xi` (W, E) and `+eta` (S, N) axes are `cell_side_sign[e, k] * u[side]`. The
  fluxes are `U0 = uW * wW`, `U1 = uE * wE`, `V0 = vS * wS`, `V1 = vN * wN`
  using the model's `side_width` (or plane edge lengths when `side_width` is
  empty; in 3-D weighted by `e3_side / e3_cell`). The particle's position in the
  cell is `(xi, eta)` from the closed-form bilinear inverse of the corner
  quadrilateral; `dxi/dt = ((1-xi) U0 + xi U1) / |detJ|`,
  `deta/dt = ((1-eta) V0 + eta V1) / |detJ|`.
- **Local-plane Jacobian.** The corners are projected to a plane around the
  particle with the integrators' metric (`METERS_PER_DEG_LAT`, `cos(lat_p)`,
  wrapped longitude differences); `J` is the Jacobian of the bilinear map there,
  and `(u, v) = J (dxi/dt, deta/dt)` in the frame of the mesh (a rotated mesh
  returns rotated-frame velocities). `|detJ|`, not `detJ`, so either handedness of
  the index space works.
- **What is exact.** A closed (zero-velocity) side carries zero flux, so a
  particle approaches land only asymptotically; and when the model's fluxes
  balance in a cell the interpolated field is non-divergent, for any `detJ`
  (the Piola identity). Uniform-flow reproduction is exact only up to the
  metric difference between the model widths and the plane.
- **Vertical (3-D).** u and v are constant per layer by default (side fluxes of layer
  `k`); with `mode.uv_vertical: linear` the speed of each side is linear in depth
  between the centres of its layers, and the 3-D field is then not exactly
  non-divergent inside a layer (`vertical/uv_in_depth.md` §2.1, *Cell sides*). The vertical coordinate is the fractional level `s = k + zeta`; W
  `(K+1, E)` is given at the cell interfaces (from continuity) and is linear in
  `zeta` inside the cell: `ds/dt = ((1-zeta) W[k] + zeta W[k+1]) * area / (|detJ| e3cell)`.
  The factor `area/|detJ|` (`cell_area` over the Jacobian of the plane map)
  keeps the 3-D field non-divergent; the discrete non-divergence holds up to
  the float32 rounding of the stored records. Partial bottom cells
  (`ZLevelSides`) and all layers of ROMS scale the side fluxes by `e3_side / e3_cell`.
- **Containment.** One search per evaluation gives the cell, the layer and the
  floor; a stage in a dry cell (`cell_levels[e] == 0`) or at or below a column's
  floor (`s >= cell_levels[e]`) reads zero velocity.
- **Layers that move with the sea surface.** The kernel then receives the transports of the
  layers at rest, and the step divides `u`, `v` and `ds/dt` by the stretch of the column
  ([nemo/moving_layers.md](nemo/moving_layers.md)).

Fused kernels compare `uv_interp` by name, so `side` takes the unfused registry
path in 2-D; in 3-D the step functions call `side_step_3d` directly.

## 9. References

- Delandmeter, P., & van Sebille, E. (2019). The Parcels v2.0 Lagrangian framework: new field interpolation schemes. *Geoscientific Model Development*, 12(8), 3571-3584. https://doi.org/10.5194/gmd-12-3571-2019
- Fritsch, F. N., & Carlson, R. E. (1980). Monotone Piecewise Cubic Interpolation. *SIAM Journal on Numerical Analysis*, 17(2), 238-246. https://doi.org/10.1137/0717021
