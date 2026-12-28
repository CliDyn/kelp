# KELP field sampling

> **Covers:** recording the value of a scalar field (temperature, salinity, or any other) at each particle's position along its trajectory — the shape-dispatched vertical handling, the four horizontal interpolation methods on node meshes, the rule on C-grids, and where in the step the value is read.
> **Does not cover:** the config keys that switch sampling on (`mode.sample_vars`) and pick the method (`numerics.sample_interp`) — see `configuration.md`; the per-method horizontal weight formulas — see `interpolation.md` §4; the two-stage `W` interpolation that interface-located fields reuse — see `vertical.md`.
> **Code:** `src/kelp/numerics/sampling.py:sample_field`, `src/kelp/tracking.py:_sample_record_fields` (authoritative implementation).
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

This document explains how the tracker records the value of an ocean field —
temperature, salinity, or any other scalar quantity stored on the mesh — at the
place where each particle happens to be, at every point along its path. The
result is a column of numbers written into the trajectory output file next to
the particle's longitude, latitude and depth, so that afterwards you can ask not
only *where did the particle go* but *what water did it travel through*.

A **scalar field** here means a single number defined at every mesh node (in
contrast to the velocity, which is a vector). "Node-based" means the field's
values live at the mesh vertices — the points whose coordinates are
`mesh.nodes_lon` / `mesh.nodes_lat`. On a C-grid the values belong to the cells: read
the paragraph **C-grids** in §2; §3 does not apply there. The companion overview is
`architecture.md`; the interpolation mathematics this feature reuses are in
`interpolation.md` §4 and `vertical.md`.

## §1 What it does

Sampling records the value of a dataset scalar — for example the model's
`temp` (temperature) or `salt` (salinity) field — at each particle's position,
once per output step, and writes it into the trajectory file alongside the
positions. After a run you get, for every recorded time, a temperature (or
salinity, or whatever you asked for) for every particle, lined up with that
particle's coordinates at the same instant.

The feature is **off by default.** When no scalar variables are requested the
whole path is dormant: nothing is read, nothing is interpolated, and the output
is byte-for-byte identical to a run without sampling. It is switched on by
naming the dataset variables to sample (`mode.sample_vars`) and choosing the
horizontal method (`numerics.sample_interp`); both keys live in
`configuration.md`.

Sampling is also available directly as a standalone function,
`sample_field(...)` in `src/kelp/numerics/sampling.py`, for use outside a
tracking run — for instance to evaluate a field at an arbitrary set of points.
The tracking integration described below is a thin wrapper around it.

## §2 Shape-dispatched vertical handling

`sample_field` looks at the *shape* of the field array to decide how — or
whether — to resolve the vertical (depth) dimension before doing the horizontal
blend. A field has one value per node; depending on the model it may also carry
a vertical axis, and the position of that axis relative to the model's vertical
grid determines the rule. Throughout, `N` is the number of mesh nodes and `K`
is the number of vertical *interfaces* (the layer boundaries), so there are
`K-1` *layers* between them.

- **`(N,)` — purely horizontal.** A single value per node, no depth axis. The
  particle's depth is irrelevant; only the horizontal blend (§3) runs. This is
  the 2D case.

- **`(K-1, N)` — mid-layer field.** One value per *layer* per node, conceptually
  located at the midpoint depth of each layer. For each neighbour node the
  value is first interpolated *linearly* in the vertical between the two
  bracketing layer midpoints, clamped to the topmost / bottommost midpoint when
  the particle sits above or below the column's mid-layer range. The clamp is
  **bottom-aware per neighbour**: each neighbour node's evaluation depth is
  capped at that node's own sea-floor depth, so a shallow neighbour never
  contributes a value from below its own bottom. Only after this per-node
  vertical resolve does the horizontal blend (§3) run on the resulting node
  values.

  The value stored below a node's bed still takes part in one place: between the
  mid-depth of the last wet layer and the sea floor the bracket reaches the layer
  below the bed. There a FESOM2 sample is missing where the file holds no data,
  and a blend with zeros where it holds zeros. Scalars sampled for the output and
  by the statistics keep this rule; the scalars a physics module reads do not
  (below).

  Under an ice shelf (FESOM2, 3-D; not in a run of `modules.iceberg` alone, which keeps the values of
  the file) the layers of a node above its base hold the value of its first layer of water, so a sample just below the ice is one of the water; a node in
  open water keeps its own values, and an element at the front mixes both
  (`vertical/ice_shelves.md` §6.6). `sample_interp` must be `barycentric` or `nearest` there for
  a variable with a depth (`vertical/ice_shelves.md` §6.3).

- **`(K, N)` — interface field.** One value per *interface* per node, located at
  the layer boundaries — the same vertical layout as the vertical velocity `W`.
  This case is delegated to the existing `W` interface-interpolation machinery
  (`interp_w_spatial` for z-level meshes, `interp_w_sigma_spatial` for sigma
  meshes), reusing its two-stage scheme described in `vertical.md` — on sigma
  meshes that scheme samples the neighbour columns at the particle's σ (the
  mid-layer case above evaluates each neighbour at the particle's depth,
  bottom-aware). Because the
  `W` kernels were built for an integration that has a direction, they take a
  `time_dir` sign argument; scalar sampling hardcodes `time_dir=+1.0`. Scalars
  are **direction-free** — the temperature at a point does not depend on whether
  the model is being integrated forwards or backwards in time — so backward
  sampling produces exactly the same value as forward sampling.

The reader hands `sample_field` the shape: a variable on a canonical vertical
dimension (`nz1`/`nz`, FESOM-C `sigma_lay`/`sigma`, FVCOM `siglay`/`siglev`) is a layer or interface field
by that name; one on a dimension named `depth` or `level` is classified by its
size in the file, before a `mode.max_levels` cut (one row fewer than the
interfaces = layers), and cut to the run's levels afterwards.

For sigma-coordinate meshes (FESOM-C, FVCOM) the depth of each layer or interface
depends on the local water-column thickness, which in turn depends on the
free-surface elevation. So **sigma meshes require the `eta` (sea-surface
height) field** to be supplied for any 3D (`(K-1, N)` or `(K, N)`) sampling;
`sample_field` raises a `ValueError` if it is missing. The column geometry is
then computed per neighbour node as `H = max(depth + eta, Dmin)` — `Dmin` is a
`sample_field` keyword, passed the run's `numerics.Dmin` by the record sampler
— and the interface/midpoint depths
follow from the sigma levels (with each node's own levels where they differ
from node to node, as in FVCOM). Every column is read at the depth of the particle in metres, not at its share
of the column: layered water lies flat over a sloping bed. See
`vertical/layers.md` for the sigma column geometry (§1: which model uses which
coordinate).

**C-grids** (`mesh.sides`: NEMO `cgrid`, MITgcm, Oceananigans, MOM6, ICON-O, ROMS, `lonlat_centre`). The arrays are cell values, `(E,)` or
`(K, E)`, and a sample belongs to the cell that contains the particle; there is no interpolation between cells. In 3-D a
variable on the layers is **linear in depth** between the centres of the layers of this cell, with the thickness of its own lowest
layer. Above the first and below the last centre the value of that layer holds. When the next layer has no number, the
value of the particle's own layer is used. At and below the floor and on land the sample is NaN. With moving layers the
lines move with the layers. A variable on one level (sea surface height, mixed-layer depth) gives the value of the cell.

- `numerics.sample_interp: nearest` gives the value of the layer. That value changes in jumps
  from layer to layer, and it is off where the layers are thick: at 300 m in GLORYS12, between the levels at 266 m and 318 m, the
  temperature of a particle was 0.35 degC off the profile, always to the same side while the particle kept its depth.
- `leastsq` (the default), `barycentric` and `idw` all mean linear in depth here. A run warns when `barycentric` or `idw`
  is set, because nothing is interpolated between cells.
- The printed line `Sampling: ... (method=...)` names the rule: `linear in depth` or `cell and layer value`, in 2-D
  `cell value`. A 3-D run writes it to the output attribute `sample_interp`.

**The scalars a module reads** (`modules:`; once per step, from the run's own
output or from a stream on the run's mesh) end at the bed (`hold_bed=True` of
`sample_scalars_bracketed_compact`, `_bed_columns`). On a z-level mesh, below the
mid-depth of a neighbour node's last wet layer the value of that layer holds, so
nothing the file stores below the bed (no data, a fill value, zero) enters, and a
particle that sinks to the bed has a sample all the way. Above that mid-depth the
two rules are the same bit for bit. A wet layer without data stays missing and is
counted by the module.

- *The last wet layer* comes from the mesh: `nlevels_nod2D` of the FESOM2 mesh
  file (`mesh.metadata["node_last_layer"]`), cut to `mode.max_levels`. A file
  without it leaves the bed depth: the deepest layer whose mid-depth lies above
  the bed. That is the layer that ends at the bed on full cells, and the right one
  on FESOM2's partial cells, whose bed lies between the mid-depth of the last wet
  layer and the mid-depth of the dry layer below. For a bed exactly on a mid-depth
  the depth cannot decide, and the upper layer is taken.
- *A bed above the mid-depth of the last wet layer* ends the column there, between
  two wet mid-depths.
- *Interface fields* `(K, N)` hold a value on the bed itself: they are read down to
  the lower interface of the last wet layer (or to the bed, if that is shallower),
  and that value holds below it.
- *HEALPix and FESOM 1.4* need no rule: their readers continue every 3-D scalar
  downward from the column's last value. On *sigma meshes* (FESOM-C, FVCOM) the layers end
  at the bed of each column; nothing lies below.
- *Side-velocity C-grid meshes* (`mesh.sides`, such as NEMO with `mesh.nemo_grid:
  cgrid` or MITgcm with `mesh.type: mitgcm`, `cgrid_modules.md` §2): the sample is that of the containing wet cell, linear in depth between the centres of its
  layers (`numerics.sample_interp: nearest`: the value of the layer; `sample_side_cells(..., hold_bed=True)`), with the value of the lowest wet layer
  at and below the cell's floor; dry cells return no valid value.

So on a FESOM2 mesh a variable listed in `mode.sample_vars` can be missing in the
output near the bed while the module beside it had a value.

## §3 Horizontal combine — the four methods

Once each neighbour node carries a single (possibly vertically-resolved) value,
`_combine_horizontal` blends those node values into one number at the exact
particle position. It works over the **1-ring** of the particle's nearest node
— that node plus every node sharing an element with it — and offers the same
four methods used elsewhere in the tracker for velocity and `W`:

- **`nearest`** — the value at the nearest node only, with no spatial blending.
- **`leastsq`** (the default) — a planar least-squares fit over the 1-ring,
  evaluated at the particle. The fit is done in metric coordinates *centered on
  the particle* to avoid loss of precision; the value at the particle is then
  simply the fit's constant term.
- **`barycentric`** — locate the element of the 1-ring that contains the
  particle and blend its vertices (classical barycentric weights for triangles,
  Wachspress weights for quadrilaterals).
- **`idw`** — inverse-distance-squared weighting of the 1-ring node values;
  exact when the particle sits on a node.

The full weight formulas for all four are in `interpolation.md` §4. Note that
`_combine_horizontal` deliberately **re-implements** them rather than calling
the `W` per-method helpers: those helpers fuse the vertical interpolation and
the `time_dir` sign into one kernel and so cannot serve a direction-free,
already-vertically-resolved scalar.

The combine is **never-NaN by construction.** Whenever a method cannot produce a
result for the local stencil — too few neighbours for the plane fit, a singular
normal matrix, or no containing element found — it falls back to the
nearest-node value rather than emitting `NaN`. The only ways a sampled value is
`NaN` are a particle that is neither `ALIVE` nor `SURFACED`, a particle with
no valid nearest node (`nearest < 0`), or a nearest node whose own source
value is fill (below).

Source-field `NaN`s at stencil nodes — decoded fill values at the coast or
below the sea floor — are **filtered out of the blends**:
`leastsq` skips non-finite neighbours and requires at least three finite
points (otherwise the nearest fallback), `idw` skips them, and a containing
element with a non-finite vertex sends `barycentric` to the nearest
fallback. The nearest value itself is returned raw — when the particle's own
nearest node carries fill, the honest sample is that fill value. Two edges: a particle sitting exactly ON a fill node under `idw`
gets that raw fill (blending the remaining ring would invent water on a dry
spot), and interface-shaped `(K, N)` sampled fields — which delegate to the
unfiltered W kernels — still propagate a poisoned neighbour.

## §4 When it is sampled (the record instant)

Sampling does **not** run on every integration step. It runs only at the
**record points** — the steps whose state is actually written to the trajectory
output — via `_sample_record_fields`. At a record point it uses the
particle's *post-step* position and its *post-step* nearest node
(`state.nearest_node`), so the value is read where the particle ended up.

The record is labelled with the time at the **end** of the step
(`io_and_time/output.md` §5.2), and the field is read, as far as the forcing allows,
at that same instant. Which snapshot of the field is read depends on the time
mode (see `io_and_time.md` for the two modes):

- **Discrete mode** (one file timestep per tracking step). The scalar is read
  from the forcing record at the *end* of the step — the next record in the
  direction of the run, already in the velocity cache because the step uses it
  as its target — so the sampled instant equals the recorded `time`. Only when
  there is no next record (the last step of an `on_exhausted: stop` run that
  reaches the end of the forcing, or, backward, the first record) the
  *start-of-step* record is used, one record behind the label; the sampled
  variable's `comment` attribute says so. The velocity diagnostics `vel_u`/`vel_v`/`vel_w` still belong to
  the start of the step (`io_and_time/output_details.md` §5.4).

- **Temporal-interpolation mode** (velocity blended between snapshots, allowing
  a sub-file timestep). The scalars *and* `eta` are **re-interpolated in time**
  to the exact post-step simulation time — the timestamp that is actually
  recorded — so the field value lines up with the recorded position with no
  lag. At the very end of the time range, when the time bracket for that
  instant cannot be resolved, it falls back to the in-hand (start-of-step)
  field.

In both modes the eta used for sigma column geometry comes from the *same*
field snapshot the scalars themselves came from, never from the mesh, keeping
the column geometry self-consistent with the sampled values. The sampler reads
only the scalars and `eta` of that field — never `u`/`v` — so the vertical rule
of the horizontal velocity (`mode.uv_vertical`, `vertical/uv_in_depth.md` §2.1) does not
change a sample (pinned in `tests/test_uv_vertical_matrix.py`).

## §5 Reading the fields

The raw fields come from each reader's `read_scalar_fields` method
(`src/kelp/readers/fesom2.py`, `src/kelp/readers/fesomc.py`,
`src/kelp/readers/fvcom/reader.py`, `src/kelp/readers/fesom14/reader.py`,
`src/kelp/readers/healpix.py`,
`src/kelp/readers/nemo/reader.py` (C-grid: the T-cell, linear in depth, `nemo/vertical_and_mixing.md` §5),
`src/kelp/readers/mitgcm/reader.py` (cell centre, linear in depth, `mitgcm/vertical_and_sampling.md` §5), and the readers
of Oceananigans, MOM6, ICON-O, ROMS and `lonlat_centre` in the same way; the HEALPix pixel geometry refuses sampling in v1;
the FESOM 1.4 reader returns 3-D scalars `(K, N)` on the levels, filled below
each bed with the column's last value). It reads
the named node-based variables for one timestep and trims the vertical
dimension so that it lines up with the mesh's vertical grid:

- FESOM2 trims an `nz1`-dimensioned variable to `K-1` layers and an
  `nz`-dimensioned variable to `K` interfaces; in 2D mode it picks a single
  level just as the velocities do. A field without a vertical dimension (`a_ice`, `ssh`)
  that is missing at a node of the open sea is zero there if the model wrote it so: versions of
  FESOM2 from June 2026 on write a fill value in place of every number below 1e-30 (the newest write
  the zero again), and all give every variable the attribute `mesh = "fesom_mesh"`, by which KELP
  knows such a file. Without that attribute (older
  output, files made by hand) a missing value stays missing. It stays missing too under an ice
  shelf, in the records a file lacks, and in a field that a physics module reads (a rate, a
  temperature): the module counts it.
- FESOM-C and FVCOM trim their sigma layer / interface dimensions the same way,
  and in 2D mode collapse the vertical axis to a single value per node (layer
  pick, thickness-weighted mean, or surface).

The orientation is decided by the *dimension name*, not by the array shape, so
a field that happens to be square (number of layers equal to number of nodes)
is never silently transposed. A variable that is **missing** from the dataset,
or that turns out to be **element-based** rather than node-based, raises a
`ValueError`. This check runs once at the very start of `run_tracking` (and in
`kelp info`) — before any tracking I/O or output file is created — so a typo in
a variable name fails fast rather than partway through a long run. On HEALPix
(`healpix.md` Section 2) and with every C-grid reader (NEMO `cgrid`, MITgcm,
Oceananigans, MOM6, ICON-O, ROMS, `lonlat_centre`;
`configuration/input_files.md`), a sampled variable may come from separate files or stores via
`data.ncinput_scalars`; it is joined to the dataset when the data are opened,
and a name found in no file or store is refused there.

Once read, the fields ride along on the velocity payload as
`VelocityField.scalars`, a `{variable_name: array}` dictionary. When two
snapshots are blended in time, the scalars are interpolated only when both sides
carry the identical set of keys (a key or shape mismatch raises). See
`io_and_time.md` for the velocity-field container and the time blending.
The payload may carry more scalars than `mode.sample_vars`: the variables a
`statistics:` section reads (`statistics.variables`, `statistics.md`) ride along
with every snapshot, but a record point samples and writes only the
`mode.sample_vars` names (`_sample_record_fields(..., names=...)`), so they never
appear in the trajectory output.

## §6 What is called when

At each record point, with sampling switched on:

1. `_sample_record_fields(state, mesh, vel, sample_interp, Dmin, names)` is invoked with the
   post-step particle state, the resolved (discrete or re-interpolated)
   field snapshot `vel` and the `mode.sample_vars` names.
2. For each scalar variable in `vel.scalars` that is one of `names`, it calls

   ```
   sample_field(values, mesh, state.lon, state.lat,
                zs=state.z if values.ndim == 2 else None,
                nearest=state.nearest_node,
                alive=in_set(state.status, MOBILE_STATUSES),   # ALIVE and SURFACED
                eta=vel.eta,
                method=sample_interp,
                Dmin=Dmin,          # numerics.Dmin; used on sigma meshes only
                stretch=vel.stretch)   # layers that move with the sea surface, else None
   ```

   passing depth `zs` only for 3D fields, reusing the post-step nearest node,
   and supplying the same field's `eta` for sigma column geometry.
3. `sample_field` dispatches on the field shape (§2), resolves the vertical
   dimension where present, and runs the horizontal combine (§3), returning one
   value per particle (`NaN` for dead/invalid particles).
4. The resulting `{variable_name: (P,) array}` is written into the trajectory
   output as a per-particle, per-record column next to the positions: a
   `(trajectory, time)` float64 variable (float32 with
   `numerics.output_float32`, `io_and_time/output.md` §5.1) with NaN as fill value, the source
   variable's `units` and `long_name`, `coordinates = "lat lon z"` and a
   `comment` on the sampling instant (`io_and_time/output_details.md` §5.5).
