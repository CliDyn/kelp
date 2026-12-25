# Offline reconstruction of the vertical velocity W (FESOM2 z-levels, HEALPix stores)

> **Covers:** how a vertical velocity is rebuilt offline from archived `u`, `v`
> and `ssh` when a FESOM2 z-level archive carries no `w` (§1–§5), and when a
> HEALPix store in the DestinE layout carries none (§6).
> **Does not cover:** how `w` is used once it exists (see `vertical.md`), or the
> configuration keys that point a run at it (see `configuration/data.md` §5;
> for HEALPix the separate stores of `healpix.md` §2).
> **Authoritative code:** `src/kelp/w_reconstruct.py:reconstruct_w`,
> `src/kelp/w_reconstruct.py:compare_variants`; CLI `utils/reconstruct_w.py`
> (YAML-driven, see `utils/reconstruct_w.example.yaml`). HEALPix:
> `src/kelp/w_reconstruct_healpix.py:reconstruct_w_record`; CLI
> `utils/reconstruct_w_healpix.py:run` (YAML-driven, see
> `utils/reconstruct_w_healpix.example.yaml`).
> **Verified at:** see docs/doc_map.yaml (stamped via check_doc_sync --bless).

The two tools share the sea-surface height tendency (§3) and nothing else. The
FESOM2 tool (§1–§5) works on KELP's triangular mesh and writes `w` positive down;
the HEALPix tool (§6) works on the full grid of HEALPix pixels and writes `w`
positive up, like the vertical velocity the DestinE stores carry. Both stamp the
CF `positive` attribute, so `mode.w_positive: auto` reads either correctly.

Some FESOM2 archives carry no vertical velocity. This module rebuilds a node-based
`w` on the vertical interfaces from the archived `u`, `v` and `ssh`, in exactly the
layout the tracker consumes (`VelocityField.w`, shape `(K, N)`, positive-down). It is
an offline approximation of what the model computes online; §4 states how far from
the model's own algorithm it is.

It needs **layer** u/v — `K-1` layers between the `K` interfaces, as FESOM2 writes
them. FESOM 1.4 output (`mesh.type: fesom14`) keeps u and v on the levels and holds
the vertical velocity `wo` itself, so both the module (`require_layer_data`: a FESOM
1.4 mesh, or u/v marked `uv_vertical = "level"`) and `utils/reconstruct_w.py` (a FESOM
1.4 ASCII mesh directory, or u data over the 3-D nodes or on levels that start at the
surface) refuse it before anything is computed; track with its `wo` instead.

## 1. Sign convention

Three conventions meet here and must not be mixed:

| | typical reference derivation | KELP (`numerics/vertical.py`, this module) |
|---|---|---|
| z direction | z up, depth D ≥ 0 down | z positive-down (`mesh.sigma` holds depths) |
| w > 0 means | upward | downward (consistent with z) |
| surface condition | w_surf = +∂ssh/∂t | w_surf = −∂ssh/∂t |

FESOM2 archives store their depth axes (`zbar`, `zbar_n_bottom`) as negative
numbers growing downward; the reader takes their absolute value, so everything
downstream of it — including this module — is positive-down.

Everything below is **positive-down**, as in the tracker: `w > 0` is
downwelling, a rising sea surface gives a negative surface velocity. FESOM2's own
`w` output is positive **up** (`oce_ale.F90:vert_vel_ale`); the readers negate it
(`docs/vertical/w.md` §3). The reconstructed field is written positive-down and the
output variable carries `positive = "down"`, so the readers pass it through
unchanged; a file written before 2026-09-23 lacks that attribute and needs
`mode.w_positive: down`.

## 2. Continuity and the vertical integral

With z increasing downward and `w > 0` = downwelling, continuity reads

```
∂u/∂x + ∂v/∂y + ∂w/∂z = 0 .
```

Integrating from the surface (z = 0) down to depth D:

```
w(D) = w_surf − ∫₀ᴰ div_h(z') dz' ,        w_surf = −∂(ssh)/∂t .
```

**Variant A (divergence).** On the discrete interfaces k + ½ with layer thicknesses
Δz_j taken from the z-levels:

```
ssh_t   = (ssh(t_{i+1}) − ssh(t_{i−1})) / (t_{i+1} − t_{i−1})     # real intervals, not a nominal step
w_surf  = −ssh_t
w(k+½)  = w_surf − Σ_{j=1..k} div_h(j) · Δz_j
```

The raw integral does not vanish at the bottom (the offline divergence is only
approximate). The residual is taken at the node's **local bottom** `H`,
`R = w_raw(H)` (linear between the two interfaces around `H`, so a partial bottom
layer counts), before any masking, and removed linearly over the column above it:

```
w_corr(D) = w_raw(D) − (D/H) · R   for D ≤ H      →   w_corr(H) = 0 ,
```

interfaces deeper than `H` are set to zero, and the inactive-level mask
(`nlevels_nod`) is applied after the correction. A node deeper than the last
integrated interface (the CLI's `max_levels` cut) has no bottom in the column and
is left uncorrected; until 2026-11 its residual was clamped to the cut interface,
which the correction then pulled to zero as if it were the bed. The CLI prints the
same residual, `|w_raw(H)|` before the mask, over the nodes it corrects (until
2026-11 it printed the masked last interface, ~0). Until 2026-09-23 the residual
came from the global last interface when `nlevels_nod` was absent (so `w(H) ≠ 0`
on shallow nodes) and the correction re-filled masked below-bottom interfaces.
The correction adds a uniform divergence `R/H` to the column that the horizontal
velocities do not have: it closes the bottom condition, it does not make the
field conservative.

**Variant B (ALE heuristic).** When the archive carries the model's ALE vertical
velocity `w_ALE` (the velocity relative to the moving layer interfaces of a z-star
vertical coordinate), a Cartesian estimate is

```
w_cart(D) ≈ w_ALE(D) − (1 − D/H) · ssh_t .
```

This is a **heuristic**, not the model's exact z-star kinematics: in the model not
every layer stretches with the free surface (the layers near the bottom stay fixed),
the distribution depends on the node's number of active levels rather than on the
full depth H, and the linear profile `(1 − D/H)` is a coarse stand-in. It gives the
order of magnitude, not a tracking-grade field.

**Method selection.** `method: divergence` computes Variant A only; `method: ale`
Variant B only (an explicit user choice); `method: auto` always computes Variant A
and, when `w_ALE` is available, Variant B as well, reporting the comparison
diagnostics of `compare_variants`: the absolute difference between the two
variants, and `chi_ALE` = |(1 − D/H)·ssh_t| / max(|w_ALE|, 1e-8), the size of the
ALE correction relative to `w_ALE` itself (max and mean). A mean at or above 0.5 means the
heuristic correction is as large as the field it corrects: the library entry point
`reconstruct_w` prints the diagnostics and emits a warning there. The CLI calls the
variant kernels and `compare_variants` directly and prints the same numbers without
that warning, for the FIRST output step only (later steps are not compared). Either way the user sees the disagreement instead of silently getting
the worse estimate.

## 3. SSH tendency

The centred difference above uses the **real** time intervals of the archive
(`extract_time_info` gives the times in seconds), so monthly means with 28–31-day
spacing are differenced correctly. At the first and last record a one-sided
difference is used.

## 4. Horizontal divergence: what the model does and what this module does

**FESOM2 online.** The model loops over mesh edges, forms the flux
`(v·dx − u·dy) · h_k` with the layer thickness `h_k` (depth- and ssh-dependent) and
the edge cross-vectors, scatters the fluxes to the nodes, accumulates them vertically
and divides by a **depth-dependent** control-volume area `area(nz, n)` (with an extra
volume correction in cavity configurations). That needs the edge geometry, the
per-node and per-element level counts and the per-level node areas from the mesh
diagnostic file.

**Tier 1: weak-form divergence on shape functions.** The library default
(`mesh_extras=None`); only the `Mesh` is needed. For node n, element e contributes (integration by parts supplies the sign)

```
δ_n   = −sign(2A_e) · [ u_e · (y_next − y_prev) + v_e · (x_prev − x_next) ] / 2
div_n = Σ_e δ_n / A_cluster_n ,        A_cluster_n = Σ_e |A_e| / 3 ,
```

with (n, next, prev) the vertices of e in their stored cyclic order, `2A_e` the
signed double area in that order (positive counter-clockwise; ∇N_n carries
1/(2A_e), so the sign makes the result independent of the vertex order — FESOM2
writes its triangles clockwise; until 2026-11 the sign was dropped and the
divergence came out negated on clockwise elements; a zero-area element is skipped),
and (x, y) in metres on a local
flat metric (`lon · cos(lat_ref) · METERS_PER_DEG_LAT`, `lat · METERS_PER_DEG_LAT`).
Differences from the model: the surface cluster area replaces `area(nz, n)`; the
z-level thickness Δz replaces the layer thickness `h_k`; the metric is flat, not
spherical. Accuracy degrades near steep slopes, in cavities and over large domains
(more than about 10°); for a regional extract of a few degrees and monthly-mean
fields it is adequate.

**Tier 2: depth-dependent areas and level masks.** This is what the CLI does by
default (`use_nod_area: true`): when it reads the mesh diagnostic directly it uses `nod_area(nz, nod2)` as the denominator and
the per-element active-level range (`ulevels(e)` … `nlevels(e) − 1`) as a mask, with
the same signed flux term as Tier 1, so
an element contributes only on the levels where it is wet; outside that range its
`u_e`, `v_e` are taken as zero. This gives the correct bottom mask on slopes. The
numerator is still the shape-function estimate: without the edge cross-vectors the
edge-flux form of the model is not reproduced, and that remains the main
approximation.

## 5. Output

`reconstruct_w(u, v, eta_prev, eta_next, dt_real, mesh, ...)` returns `w` on the
interfaces, `(K, N)`, node-based, positive-down — the layout of `VelocityField.w`.
The CLI writes it to `output.dir` / `output.filename` (default
`./w.reconstructed.nc`), with the interfaces on the `nz` dimension and the
velocity file's own time coordinate (values, units and calendar of the
processed records) — the layout `data.ncinput_w` expects in a run
configuration. The reader attaches the W file by its time stamps and refuses
one on another record axis; a `time_range` sub-run attaches to its full source
file, and a run that reaches a record outside the reconstructed range is
refused at that record (a step also reads the next record, PCHIP the next
two — reconstruct a margin). The tool refuses separate `v`, `ssh` or ALE-`w` inputs
that are not on the `u` file's records (it pairs them by record position). It
orients `u`, `v` (`(time, nz1, elem)` or `(time, elem, nz1)`), the ALE `w` and
`nod_area` by dimension name, vertical axis first (until 2026-11 they were taken as
stored, and the spatial-first order gave a wrong W without an error). (A W
carrying the mid-layer dimension `nz1` is rejected by the FESOM2 reader. Files
written before 2026-10-04 carry relative seconds instead of the source's stamps
and must be regenerated.) The tests (`tests/test_w_reconstruct.py`)
pin the sign convention (rising ssh → negative surface w), the bottom closure,
Tier 1 on synthetic meshes, both tiers on clockwise, counter-clockwise and mixed
meshes, and the Variant A/B comparison diagnostics; `tests/test_reconstruct_w_utility.py`
pins the tool's dimension orientation and its printed residual. Tier 2's
denominator is exercised with the cluster areas (analytic linear fields) and, in the
tool test, with a depth-dependent `nod_area`; its active-level mask is not yet pinned
by a test.

## 6. HEALPix stores (DestinE layout)

Some HEALPix stores carry the layer velocities and the sea-surface height but no
vertical velocity (ICON in the DestinE stores is one), and a 3-D run on such a
store is refused at its start because w is missing. `utils/reconstruct_w_healpix.py`
rebuilds w on the interfaces of the vertical table from continuity and writes it
into a Zarr store in the DestinE layout (`avg_wo (time, level_w, cell)`, the
source's time axis and cells), which a run takes through `data.ncinput_w`
(`healpix.md` §2, "Separate stores"). It is not a mode of the FESOM2 tool: that one
needs KELP's triangular mesh, its shape functions and the mesh diagnostic, while
this method works on the full grid of NEST pixels, and the two write opposite
signs. The method is `w_reconstruct_healpix.reconstruct_w_record` (one record, all
interfaces); the tool is the driver around it (inputs, the sea-surface height
tendency, the output store, resume).

### 6.1 The method

**Finite volumes on the pixels.** Each pixel is the spherical quadrilateral through
its four HEALPix corners, with great-circle arcs as edges. Neighbouring pixels share
the two corners of an edge, so the quadrilaterals tile the sphere exactly and the
flux that leaves one pixel through an edge enters its neighbour: summed over the
sphere, divergence times area vanishes to rounding (below 10⁻¹⁷ of the summed
absolute flux on the synthetic tests), with dry pixels taking part as walls.

**Edge velocities.** The velocity of each wet pixel, taken as a Cartesian vector
tangent to the sphere, is reconstructed linearly at the midpoints of its four edges
by a least-squares fit over its wet neighbours (of eight) in the pixel's tangent
plane; with fewer than three wet neighbours the pixel's own velocity is used. The
flux through an edge between two wet pixels is the mean of the two midpoint values
projected on the arc's outward normal, times the arc length; no flux crosses an
edge to a dry pixel. The simpler choice, the mean of the two pixel-centre
velocities, has a divergence error of about 5 % of the divergence scale on a smooth
potential flow at every nside, so it does not converge; the linear fit gives
0.57 % at nside 16 and 0.045 % at nside 256, about first order.

**Integration from the surface down.** The column sum of the layer divergences,
computed from the stored velocities of the DestinE stores, is 600–1900·10⁻⁶ m/s
rms, against a sea-surface height tendency of about 0.2·10⁻⁶ m/s. Integrated from
the bed up, w would carry that whole error at the surface, so the tool integrates
from the surface down, positive up, with the depth `z` of the interfaces positive
down:

```
w(0) = F(∂ζ/∂t)
w(k) = w(0) + Σ_{j<k} F(div_j) · h_j ,      h_j = z_{j+1} − z_j
```

with `ζ` the sea-surface height, `div_j` the divergence of layer j, `h_j` the
thickness of layer j taken from the interface table, and `F` the filter of §6.2
(the identity without one), applied to ∂ζ/∂t over the surface pixels that have
velocities and a sea-surface height, and to each layer's divergence over that
layer's wet pixels. `w(k)` is kept where the layer below interface k is wet and the
column has a sea-surface height. With `coastal_fill` (the default and the validated
variant), the coastal ring at each interface — the wet pixels of the layer above it
with a dry pixel among their eight neighbours — is then replaced from the open water
inward by the mean of the neighbours already valid (at most four passes). Last,
the bed interface of each
column (the bottom of its deepest wet layer) gets w = 0 (`bed_zero: true`, the
default) or keeps the top-down value (`false`), but only under a column that carries
values: a wet column whose surface pixel has no sea-surface height stays empty (NaN
at every interface). The reader requires every column to be a run of finite values
from the surface down and reads NaN as w = 0, so a run sees w = 0 in such a column
(about 2 % of the coastal cells on some stores, where the masks of ζ and of u, v
differ). The reference implementation the tool was ported from put the 0 at the bed
of every wet column, also under an empty one, which the reader refuses. That is one
of three intended differences from it; the others are the divergence kept in
float64 (the reference rounds it to float32) and the refusal of filter widths that
round to no pass (§6.2), for which the reference used one pass.

The sea-surface height tendency comes from the real record intervals
(`extract_time_info`), centred over the two neighbouring records inside the store,
forward at the store's first record and backward at its last (the rule of §3). It
depends on the store, not on the `time_range` processed, and is recorded in the
output attribute `ssh_tendency`. The velocities are taken as Cartesian vectors on
the fixed reference thicknesses of the interface table: z*-type vertical
coordinates are not represented and there are no partial cells. The Earth radius is
6 371 000 m (`core.geometry.R_EARTH_STANDARD`).

### 6.2 Configuration

The tool reads one YAML file (`utils/reconstruct_w_healpix.example.yaml`; usage in
`utils/README.md`). Unknown keys are refused at every level, since a misspelt
`filter_sigma: 13` would otherwise run without a filter. Relative paths in it are
taken from the current directory.

- **`source`**: `path` holds u, v and ζ; `v_path` and `eta_path` optionally hold v
  and ζ in their own stores, which must have the same time axis (record count,
  exact stamps, the encoding of a numeric axis) and the same nside. The names are
  `var_u`, `var_v`, `var_eta`, else the HEALPix reader's aliases (`avg_uoe`, `uo`,
  `uos`, `u`; `avg_von`, `vo`, `vos`, `v`; `avg_zos`, `zos`, `ssh`, `eta`,
  `sossheig`); a name that is set but absent is refused. The interface table is the
  store's own `level_interfaces_m` when it has one, else `levels` (an `aux3d.out`
  path or a list of the K depths in m); both given and different, or neither, is
  refused, and the table must start at 0 m. u and v must have K−1 levels, or K with
  the K-th level empty; data in that level stops the tool at the record where it is
  read, naming variable and record. Refused before anything is computed: a regional
  extract (`healpix_index`: the divergence needs the whole sphere), RING order (the
  geometry and neighbour tables are NEST), a `path` store without a HEALPix `crs`
  (the stores of `v_path` and `eta_path` are checked against it when they carry
  one), and a store with a single record.
- **`output`**: `path`, and `var_w` (default `avg_wo`), which also names the flag
  variable `filled_<var_w>`.
- **`time_range`**: `[start, stop]` record indices, stop excluded and clipped to the
  record count; `null` (default) = every record; a start beyond the last record is
  refused.
- **`filter_sigma_km`**: the Gaussian width of the filter in km; `null` (default) =
  no filter. The filter adds `0.2 · Σ_j (x_j − x_i)` over the wet edge neighbours j
  of each wet pixel i, pass after pass: the sum over the wet pixels is kept exactly,
  constants are kept, and nothing passes to or across a dry pixel. n passes spread a
  point like a Gaussian of width `σ = √(0.4 n)` pixels, so the tool takes
  `n = round(σ_px² / 0.4)` with `σ_px` the asked width over the pixel size
  (`√(4π/npix) · R`, 6.37 km at nside 1024), and prints and writes the width that n
  gives (attributes `filter`, `filter_passes`, `filter_sigma_km`). At nside 1024:
  12.7 or 13 km → 10 passes = 2.0 px = 12.73 km; 26 km → 42 passes = 4.10 px;
  51 km → 160 passes = 8.0 px. Widths up to √0.2 = 0.447 px (2.85 km at nside 1024)
  round to 0 passes and are refused, with a message naming the width of one pass,
  √0.4 = 0.632 px (4.0 km at nside 1024); non-positive, non-finite and boolean
  widths are refused too. The width achieved depends on the position on the grid,
  measured at nside 128 as measured over nominal width: 1.004–1.007 in the HEALPix
  equatorial zone (|lat| < 41.8°), 1.02–1.08 in the polar caps and up to 1.13 next
  to the zone boundary at 41.8°. The width printed and written is the equatorial
  value.
- **`coastal_fill`**: `true` (default) refills the coastal ring at each interface
  (§6.1).
- **`bed_zero`**: `true` (default) sets w = 0 at each column's bed interface;
  `false` writes the top-down value there (§6.4 says why the default is 0).

### 6.3 Output, resume, and the run that reads it

The output is a Zarr store holding:

- `<var_w>` (default `avg_wo`), float32 `(time, level_w, cell)`, in m/s, positive
  up (`positive = "up"`, `standard_name = "upward_sea_water_velocity"`, like the
  stores' own `avg_wo`; the reader negates it into KELP's positive-down rate),
  NaN on land, below the bed and in wet columns without a sea-surface height;
- `level_w`, int32 interface indices 1..K (the DestinE layout; the reader uses
  only the length of the axis), and `level_w_depth`, the interface table in m,
  positive down;
- `time`, the source's full time axis with its values, units, calendar and dtype,
  so that it passes the reader's exact check against the main store; `crs`, copied
  from the source;
- `filled_<var_w>` `(time)`, 1 for each record written and 0 for the others;
- the attributes `tool`, `kelp_version`, `method`, `filter`, `filter_passes`,
  `filter_sigma_km`, `coastal_fill`, `bed`, `ssh_tendency`, `earth_radius_m`, the
  source paths and variable names, `interfaces_source` and `caveats` (the limits of
  §6.4 in a few sentences).

The chunks are one record, one interface and one NEST base pixel (`nside²` cells).
The store is created once (metadata, coordinates and zero flags, no data); then
each record is written as one region of w, followed by its flag, so a record
killed in between keeps flag 0 and is computed again. A re-run computes the records
of `time_range` whose flag is not 1 and refuses a store written with other settings
(filter passes, coastal fill, bed rule, Earth radius, source paths, variable names,
interface table, cells, nside or time axis), naming the attribute. Jobs on disjoint
`time_range`s may run at the same time once the store exists; create it with one
job first. A record whose inputs are not filled (a `filled_<var>` flag other than 1
in the store that holds the variable: u and v at the record, ζ at the records of
the difference; a store without such flags counts as filled) is skipped with a
warning and keeps flag 0; the tool lists the skipped records at the end and exits
with code 2 (0 when every record was written, 1 on an error). A record stopped by
an error leaves its flag at 0 too, and a re-run resumes from there.

A run takes the store through `data.ncinput_w`, with `data.ncinput` (and
`mesh.meshpath`) on the source store or another store on the same time axis. The
reader checks the length of the w axis against the run's interface table (the main
store's `level_interfaces_m`, else `mesh.levels`), not the depths in
`level_w_depth`, so give the run the table the tool used. A run that reaches a
record not yet written is refused at that record, not tracked with w = 0; a step
also reads the next record, and PCHIP the next two, so reconstruct a margin around
the period of the run. The tool refuses extracts, and the reader needs a separate
store to hold the same cells as the main store, so a run with the reconstructed w
uses the whole stores, with `mesh.crop_bbox` for a region.

**Memory and time.** One record is processed at a time. At nside 1024
(12.58 M pixels) with 72 layers, u and v are held as read (float32, 3.6 GB each),
each layer is converted to float64 for the divergence and the filter, no array of
all layer divergences is kept, the output record takes 3.7 GB (float32) and the
geometry about 6 GB. Measured on one day of ICON data in the DestinE stores
(nside 1024, 72 layers, `filter_sigma_km: 13`, that is 10 passes and 12.73 km), the
tool computed the daily record in 69 s on 32 cores (`NUMBA_NUM_THREADS=32`), 93 s
from start to end including the geometry build and the Numba compilation, with a
peak memory of 19 GB; the record of `avg_wo` (73 interfaces) took 1.9 GB on disk
with the tool's default compression, about 230 GB for 120 days. Set
`NUMBA_NUM_THREADS` to the cores of the job: with Numba's default thread count on a
login node the kernels ran about 30 times slower on small grids. On that day the
tool's w agreed with the reference implementation it was ported from: the same
number of pixels with a value on all 72 interfaces above the deepest one (the deepest holds only bed values), a relative rms difference of at
most 2.2·10⁻¹⁰, and w = 0 at the bed interface of every ocean column. An
independent implementation of the same recipe had reproduced the reference on one
ICON day to a relative rms difference of 1.1·10⁻¹⁰, with w exactly 0 at the bed;
over a 120-day ICON period it took 79–82 s per day on 32 cores, with a peak of
23 GB, and wrote 1.8 GB per day with zstd compression.

The tests: `tests/test_w_reconstruct_healpix.py` pins the method (the geometry
tiles the sphere, the divergence converges on a potential flow and vanishes for a
solenoidal one, exact conservation with dry pixels, the filter's passes, width,
conservation and mask, the coastal ring, the Python fallback equal to the compiled
kernels, the column integral against an analytic one, the sign, the bed rule and
the empty columns); `tests/test_reconstruct_w_healpix_utility.py` pins the tool
(the output layout, the one-sided end records, resume, a record killed in the
middle, refused settings and inputs, skipped records, layouts with a `noleap`
calendar, u and v padded to K levels and v and ζ in their own stores), its
agreement with the reference implementation the tool was ported from on a
synthetic store (`tests/data/healpix_w_reference.npz`, to 10⁻⁵ of the field's
maximum), and a KELP run on the written store.

### 6.4 The DestinE result and the limits

**The filter width.** For ICON on the nside-1024 DestinE stores a filter of 13 km
(σ 2 px, 10 passes, 12.7 km) was found to be the right width, and a filter is
needed. ICON's own w is not available, so the method was calibrated on IFS-NEMO and
IFS-FESOM, whose stores carry w, over four days (2013-04-14 to 2013-04-17).
Compared with the stored w at 1000 m, the unfiltered reconstruction has a
correlation of 0.78 and an rms ratio of 1.14 for IFS-NEMO, and 0.55 and 1.53 for
IFS-FESOM; with the 13-km filter 0.93 and 1.04, and 0.96 and 0.99. Of the widths
6, 13, 26 and 51 km, 13 km is the smallest that gives a correlation of at least 0.9
and an rms ratio between 0.9 and 1.1 in both models, globally, south of 30°S and in
the Drake Passage–Scotia Sea region, down to 2000 m. Unfiltered, the ICON
reconstruction is about ten times stronger than the other two at 1000 m (rms
988·10⁻⁶ m/s against 89 and 116·10⁻⁶ m/s): the ICON velocities remapped to the
pixels carry structure on the scale of single pixels, which adds up with depth in
the integral. With the 13-km filter the three are close (84 against 64 and
75·10⁻⁶ m/s). Over a 120-day ICON period the rms of the filtered w at 100, 1000 and
3000 m had medians of 34.2, 86.2 and 126.3·10⁻⁶ m/s, within 32.2–38.8,
83.7–90.0 and 122.9–134.5·10⁻⁶ m/s. The width holds for nside 1024; another nside
needs its own calibration, and other models or layouts need their own check.

**The limits.** State them with every result or figure made with a reconstructed w:

- There is no vertical motion on scales below about 13 km. Motion with a 50-km
  spacing keeps about a quarter of its amplitude, at 25 km and less almost nothing
  is left; the validation models keep 54–72 % of the rms of their w globally.
- Below about 2000 m on steep slopes the correlation with the stored w is 0.85–0.9
  at best, and wider filters do worse.
- The top-down w does not vanish at the bed. With the 13-km filter its rms at the
  bed interface is 110–131·10⁻⁶ m/s globally (IFS-NEMO, IFS-FESOM, ICON) and
  216–308·10⁻⁶ m/s in the Drake Passage–Scotia Sea region, about 310·10⁻⁶ m/s in
  an interior box test there. A linear correction over the column, as the FESOM2
  tool applies (§2), made the match with the stored w worse, so only the bed
  interface is set to 0; the stored w of IFS-NEMO and IFS-FESOM is itself non-zero
  at the pixel's bed in about one column in ten.
- ICON's own w is not available; the method was calibrated on IFS-NEMO and
  IFS-FESOM. All validation data were in the DestinE HEALPix format; other layouts
  have not been checked.
- The velocities are treated as Cartesian on the fixed reference thicknesses of the
  interface table; the models use z*-type coordinates, and partial cells are not
  represented.
- The filter width is calibrated for nside 1024, and the width achieved is up to
  8 % wider in the polar caps and 13 % next to the boundary of the equatorial zone
  (§6.2).
- The tool needs the whole sphere in NEST order (no extracts), and it sets the bed
  interface only under a column that carries values (§6.1).
