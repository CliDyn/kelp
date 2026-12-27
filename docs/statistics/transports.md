# In-run statistics: transports and streamfunctions

> **Covers:** signed crossings of grid faces, divergence, barotropic and overturning streamfunction, and the first line reached.
> **Index of the guide:** [statistics.md](../statistics.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/statistics/face_transports.py:FaceTransports`, `src/kelp/statistics/analysis.py:face_divergence`, `src/kelp/statistics/analysis.py:barotropic_streamfunction`, `src/kelp/statistics/analysis.py:overturning_streamfunction`.

### 6.15 Transports through the faces of a lon-lat grid: the `face_transports` item

A `face_transports` item counts how many particles cross each face of the cells of
a lon-lat grid, with a sign: a crossing toward larger longitude, latitude or depth
adds +1 to its face and a crossing the other way −1. With particle weights
(`weighted: true`, [§6.2](weights.md)) each crossing also adds the particle's weight with that
sign, so a run seeded by transport ([§6.19](velocity_and_seeds.md)) gives the volume transport of its
trajectories through every face, and the helpers of §6.16 turn the faces into a
divergence, a barotropic streamfunction and an overturning streamfunction.

```yaml
statistics:
  grids:
    g1: {lonlat: {lon: [-180.0, 180.0, 1.0], lat: [-80.0, 90.0, 1.0]}}
  depth_bins:
    layers: [0.0, 100.0, 500.0, 1000.0, 6000.0]
  weights: {quantum: 1.0, units: m3 s-1}
  items:
    - name: transport
      type: face_transports
      by: []
      grid: g1
      faces: [east, north, down]
      vertical: {depth_bins: layers}
      weighted: true
```

**Keys.** `grid` (required) names a lon-lat grid of `statistics.grids`; a HEALPix
grid is refused, because its pixels have no faces along lines of longitude and
latitude. `faces` lists the face families, each at most once: `east` (the faces on
lines of longitude, crossed by eastward or westward motion), `north` (the faces on
lines of latitude) and `down` (the depth edges of a depth-bin definition); the
default is `[east, north]`. `vertical` adds a vertical axis to the `east` and
`north` faces: `{depth_bins: <name>}` (the depth bins of `statistics.depth_bins`)
or `{variable: <name>, edges: [e0, e1, ...]}` (a scalar of `statistics.variables` or
`statistics.derived` with at least two finite, strictly increasing edges, for an axis of temperature,
salinity or density). `down` needs `vertical: {depth_bins: ...}`, whose edges are
then the depth faces. `by` takes `window`, `cohort`, `class` and `group`; the
window of a crossing is the window of its crossing instant. `weighted` (default
`false`) keeps a weighted twin of every array. Refused: `down` or
`vertical.depth_bins` in a 2-D run, the item together with `numerics.periodic_lon`
or `periodic_lat` (the periodic fold moves a particle without a path between its
two positions), and the usual errors of the section ([§7.5](../configuration/statistics_checks.md) of the configuration
reference).

**Who is counted.** The steps of a line crossing ([§4](clock_and_status.md)): mobile before the step
(`ALIVE` or `SURFACED`), not `OUTSIDE` or `NOT_RELEASED` after the beaching hook
(`ALIVE`, `BEACHED`, `EXPIRED`, `SURFACED`, `SETTLED` or `RETIRED`), and moved.
In a run with `modules.buoyancy.resuspend` a step begun `SETTLED` counts too, so a grain that is lifted off the bed
counts on `down` with its way up.
A step from the
position before the step to the position after the hook is the straight segment
of [§5.4](places.md) in the chart of degrees, lifted continuously across the antimeridian;
on a rotated mesh both positions are geographic. The step that takes a particle
out of the domain (OUTSIDE) is not counted, so the particle's last counted
position is where its path ends.

**The walk.** The grid lines a step crosses follow from the **edge counts** of its
two ends: the number of grid lines at or below each coordinate, the grid's own
half-open rule (a point exactly on an edge belongs to the cell that starts there,
[§5.1](places.md)). This is done separately for longitude, latitude and, with `down`, depth. On
a grid that spans the whole globe the longitude lines repeat every 360°; on a
regional grid the stretch from its last longitude edge to its first edge one turn
later is one column outside the grid. Every crossed line gets the fraction `frac`
of the step at which the segment reaches it, the lines are ordered by `frac`, then
by family (longitude, latitude, depth), then by index, and the walk starts in the
cell of the step's start and moves one cell per line. A longitude line adds to
`east` at the row of the walk's current cell, a latitude line to `north` at its
column, a depth edge to `down` at its row and column. The transverse index of a
face is always that of the walk, never one computed from an interpolated
position, so the walk ends in the cell of the step's end whatever the rounding of
`frac` near a grid corner.

**The cell identity.** For every cell of the item and every set of eligible steps

    inflow − outflow through the cell's faces = step ends in the cell − step starts in the cell

holds exactly, in integers (and in the integer weight sums). Because the end of one
step and the start of the next are the same floating-point numbers, they lie in
the same cell, and the identity adds up along every path: a path that starts and
ends in one cell leaves no trace in its divergence. The identity covers:

- without `vertical`: the 2-D cells `(lat, lon)`;
- with `down` listed: the 3-D cells `(depth bin, lat, lon)`, the vertical index of
  a horizontal face being the walk's depth bin;
- with a vertical axis taken at the crossing (`vertical: {depth_bins}` without
  `down`, or a scalar axis): the 2-D cells after the faces are summed over the
  vertical axis, **provided no crossing fell outside the vertical bins**. Such a
  crossing is in `outside`, not on a face, and so is a crossing with a `by` key of
  −1 (no window, no cohort); read `outside` before trusting the identity of a
  slice.

**Signs and backward runs.** The sign of a crossing is `s = (sign of the walk) ×
(run direction)`: positive toward larger longitude, latitude and depth **in
physical time**, also in a backward run. A backward run therefore gives the same
faces as the forward run that follows the same water forward, and its identity
reads with the two ends exchanged: in physical time each step goes from the run's
end position to its start position.

**The store.** The dims of each array are the `by` dims, in the listed order,
followed by the item's own:

| Array | Own dims | Lengths |
|---|---|---|
| `east` | `[vertical,] lat, lon_edge` | `[V,] nlat, M` |
| `north` | `[vertical,] lat_edge, lon` | `[V,] nlat + 1, nlon` |
| `down` | `depth_edge, lat, lon` | `nd + 1, nlat, nlon` |
| `outside` | `face` (no `by` dims) | the number of listed families |

`M` is `nlon` on a grid that spans 360° (edge 0 and edge `nlon` are one face) and
`nlon + 1` on a regional grid. Only the listed families are written. The
coordinates are `lat` and `lon` (the cell centres), `lat_edge` (all `nlat + 1`
latitude edges) and `lon_edge` (the first `M` longitude edges) — these four always,
whatever the listed families, so the helpers and the merges can align on them —,
`depth_edge` (the depth edges, with `down`), `vertical_lo` and `vertical_hi` (the
bins of the vertical axis, on the dim `vertical`, which exists only with the key)
and `face` (the listed families, in the order `east`, `north`, `down`); the `by`
coordinates are those of the event items ([§6](../statistics.md)). The index of a family on `face` is
its position among the listed families. All arrays are int64. The attributes are
`measure = "signed face crossings"`, `sign_convention` (the sentence of the sign
rule above), `faces`, `vertical` (`"none"`, `"depth_bins:<name>"` or
`"variable:<name>"`), `vertical_from` (`"walk"` with `down`, `"crossing"` for a
vertical axis without it, `"none"` without the key), `vertical_units` (only with
the key: `"m"` for depth bins, the variable's `units` when the data have them,
else left out) and `lon_full_turn` (1 on a grid that spans 360°, else 0).

**`outside`.** A crossing without a face adds 1 to `outside` at its family's entry,
**unsigned**: a crossing whose transverse index lies outside the grid (a parallel
crossed east or west of a regional grid, a meridian crossed north or south of the
grid's latitude range, a depth edge crossed outside the grid), a horizontal
crossing whose vertical bin lies outside the vertical axis (above the first or
below the last edge, or a scalar sample that is NaN at either end of the step,
except for a crossing exactly at a step end, which takes that end's sample), and a
crossing with a `by` key of −1. The crossings of the grid's outer edges themselves
are faces: they are the flow into and out of a regional grid.

**The vertical bin of a horizontal face.** With `down` listed it is the walk's
depth bin, the bin of the cell the walk is in when it crosses the line, so the
`east`, `north` and `down` faces close the 3-D cells. With `vertical: {depth_bins}`
and without `down` it is the bin of the depth interpolated linearly along the step
to the crossing. With `vertical: {variable, edges}` it is the half-open bin of the
scalar interpolated linearly to the crossing between the particle's step-start and
step-end samples (the endpoint samples of [§6.3](quantities_and_sums.md), taken only for the particles that
cross a listed horizontal family in the step).

**Weights.** With `weighted: true` the twins `east_weight`, `north_weight`,
`down_weight` and `outside_weight` add `s·q_p` where the arrays add `s` (and
`|q_p|` to `outside_weight`), as exact integers in units of the weight quantum
([§6.2](weights.md)); `open_statistics` decodes them to float64.

**Headroom, memory and cost.** One particle crosses one face at most once per
step, so `east`, `north` and `down` have multiplicity 1, with the window step bound
when `window` is in `by` and the planned steps otherwise; `outside` takes up to one
entry per crossed line, so its multiplicity is the number of grid lines of the
item (`M + nlat + 1`, plus `nd + 1` with `down`) over the planned steps ([§11](memory_and_cost.md)). The
item keeps no per-particle state (nothing goes into a checkpoint) and needs 48
bytes per particle of scratch in a step. Its bins are the elements of its listed
face arrays together (`outside` and the twins are not bins); its bytes are those
of every array. A 1° global grid (360 × 180 cells) with 50 depth bins and the
three families holds 9,802,800 bins, 78 MB (78,422,424 bytes), twice that with
weights. The run summary prints the bins per family, for example
`flux (face_transports, by []): 843840 bins (east 259200, north 260640, down 324000), 6.4 MiB`,
and `kelp info` adds the grid, the vertical axis and the faces ([§11](memory_and_cost.md)). The cost of
the item has not been measured yet.

**Merges and restarts.** The arrays are dense and add like the counts: shards,
legs and jobs merge bit for bit ([§8](merging.md)), windows on the union of their keys, and a
resumed or continued run equals the uncut run.

**What the result is.**

1. **One pass sums every trajectory**, also those still under way when the run
   ends. A release position is a source of the identity, the last counted
   position a sink, so the faces of one pass hold open stream tubes wherever
   particles were released or still drifting at the end. Streamfunctions of
   complete paths only, or split by the particles' fate, need a second pass with
   `by: group` ([§6.8](groups_and_classes.md)): the first pass writes the end record ([§6.12](per_particle.md)), its
   `end_status` (or the first line reached, §6.17) becomes the groups file, and
   the second pass splits the faces by group.
2. **The faces are geographic, not the model's.** The result is the transport of
   KELP's trajectories: exact as bookkeeping, and non-divergent only as far as the
   trajectories conserve volume. Velocities interpolated from nodes or elements
   do not conserve volume exactly, so closed paths are rare in long runs and the
   divergence of a cell holds the trajectories' own convergence; with velocities on
   the cell sides (a C-grid) the trajectories follow the model's flux field, which conserves
   volume up to the time stepping. Faces of the model's own grid are not available.
3. **A scalar axis needs a scalar the data hold or derive.** `vertical: {variable:
   ...}` samples a variable of the dataset or a derived scalar: a density axis takes
   a density variable of the data or the derived sigma2 of `statistics.derived`
   ([§6.3](quantities_and_sums.md)).

### 6.16 Divergence and streamfunctions from the faces

Three post-run helpers of `kelp.statistics.analysis` read a `face_transports` item.
Each takes `(result, item, *, weighted=None)`: `weighted=None` means weighted when
the item has weight twins, `True` asks for the weight sums (refused without twins)
and `False` for the signed particle counts. Weighted results are computed in exact
int64 arithmetic on the stored integers and decoded once by the weight quantum, so
the residual or the divergence of a closed set of paths is exactly 0.0. The
`units` attribute is the item's `weight_units` when it is weighted and has units
(left out otherwise) and `"particles"` for counts; the attribute `time_division =
"none"` says that **no helper divides by a time**. A missing family is refused by
name, never read as zero.

```python
from kelp.statistics import open_statistics
from kelp.statistics.analysis import (barotropic_streamfunction, face_divergence,
                                      overturning_streamfunction)

res = open_statistics("tracks_stats.zarr")
div = face_divergence(res, "transport")             # divergence, outside
psi = barotropic_streamfunction(res, "transport")   # psi_north, psi_east, residual
moc = overturning_streamfunction(res, "transport")  # psi on (vertical_edge, lat_edge)
```

**`face_divergence`** (needs `east` and `north`) returns `divergence` on
`(<by>..., [vertical,] lat, lon)` = outflow − inflow of every cell: the east face
minus the west face of `east`, the north face minus the south face of `north` and,
with `down` listed, the lower face minus the upper face of `down`. By the cell
identity it equals the step starts minus the step ends in the cell **in
physical-time order**: in a backward run each step's physical end is its start in
the run, so a particle tracked backward from A to B is a source (+) at B and a sink
(−) at A. A closed set of paths has zero divergence everywhere; an open stream tube
is a source where it starts and a sink where it ends. With `down` listed the result
is per depth bin; otherwise the faces are summed over the vertical axis first, and
that sum holds the identity only when no crossing fell outside the bins, so the
item's `outside` (or `outside_weight`) is returned beside the divergence. The
attributes are `units`, `convention`, `time_division` and `vertical_sum` (1 when a
vertical axis was summed).

**`barotropic_streamfunction`** (needs `east` or `north`) works on the grid corners
`(lat_edge J, lon_corner I)`, `I = 0 … nlon` (`lon_corner` holds all `nlon + 1`
longitude edges; on a grid that spans 360° the last corner is the first one a turn
later). With `E` = `east` and `N` = `north` summed over the vertical axis:

    EJ[J, I] = sum over j < J of E[j, I mod M]
    NI[J, I] = sum over i < I of N[J, i]
    psi_north[J, I] = -EJ[J, 0] + NI[J, I]   # up the first meridian, then along the parallel J
    psi_east[J, I]  =  NI[0, I] - EJ[J, I]   # along the first parallel, then up the meridian I
    residual        =  psi_north - psi_east

so that the eastward transport is `−∂ψ/∂y` and the northward transport `∂ψ/∂x`
(the usual oceanographic sign convention, e.g. Gill 1982, Vallis 2017: a
counter-clockwise gyre is a minimum of ψ), and both paths start at **one corner**,
the corner of the grid's first latitude and longitude edges, where ψ is zero. The
`residual` is the **horizontal** divergence (the `east` and `north` faces only,
summed over the vertical axis) summed over the cells south-west of each corner: it
is exactly zero for every set of paths whose vertically summed horizontal flow is
divergence-free — a circumpolar current, a gyre across the grid's first meridian
and a flow through a regional grid included — and nonzero exactly where open tubes
start or end. With `down` listed the residual is not the depth sum of
`face_divergence`, which also holds the `down` faces of the first and last depth
edges: a closed overturning cell that crosses an outer depth edge has zero
divergence and a nonzero residual. With one horizontal family there is one path
and no residual: `psi_north = NI` alone (the first meridian taken as a streamline,
`anchor = "first meridian"`) or `psi_east = −EJ` alone (the first parallel,
`anchor = "first parallel"`); with both, `anchor = "corner"`. The result is a
Dataset with the attributes `units`, `convention`, `time_division` and `anchor`.

**`overturning_streamfunction`** (needs `north` and a vertical axis) returns the
DataArray `psi` on `(<by>..., vertical_edge, lat_edge)`: `psi[K, J]` is the sum
over the vertical bins `k < K` and over longitude of `north[k, J, lon]`, the net
northward transport through the latitude edge `J` between the first vertical edge
and edge `K`. `psi` is zero at the first configured edge: for depth bins the
shallowest depth edge, which is the surface only when that edge is 0 m (with edges
from 10 m the reference is 10 m, and the crossings above it are in `outside`, not
in `psi`); for a scalar axis its smallest edge. A northward upper flow over a
southward deeper flow gives a positive `psi` between them. `vertical_edge` carries
the item's `vertical_units`; the attributes are `units`, `convention`,
`time_division` and the item's `vertical`. A streamfunction anchored at the bottom
instead of the first edge differs from this one by the net transport through each
latitude edge where that is not zero.

**Two readings of the units.** The helpers sum what the particles carry. Seeded by
transport ([§6.19](velocity_and_seeds.md)) at **one release instant**, each particle is a stream tube of the
flow through the section at that instant, its weight a transport in m³ s⁻¹, and the
faces and streamfunctions are the transport of those tubes (a steady-flow reading).
Seeded at **several release instants**, the sums add the transports of every
instant: divide them by the number of instants for the mean transport through the
section over the release period, or give each seed the volume it carries (its
transport times the interval between release instants, in m³) and divide the sums
by the release period.

### 6.17 The first line reached (`first_of_set` on `crossings`)

`first_of_set: true` on a `crossings` item keeps, for every particle, the first
line of the item that it reaches: its first crossing of **any** of the item's lines
that the item keeps (inside the line's `depth_range`, whatever the item's bins), in
the run's order of steps and, within a step, by `frac`, then by piece (the item's
attribute `first_hit_order`). Later crossings never change it; they are still
counted in `count` and written as rows. The key may be combined with
`per_particle` and `log`.

The four per-particle columns go into the item's end-of-store table (row dim
`particle`, beside the `per_particle` summary when that is set):

| Column | Type | Meaning | "No hit" |
|---|---|---|---|
| `first_hit_line` | int32 | index into the item's `line` coordinate (written whenever the key is set, also without `line` in `by`) | −1 |
| `first_hit_g` | int64 | the step of the crossing | −1 |
| `first_hit_frac` | float64 | where along that step | NaN |
| `first_hit_direction` | int8 | 0 from the `−` side to the `+` side, 1 the reverse, in physical time ([§5.4](places.md)) | −1 |

The hit is also counted once, with the `by` keys of that crossing, in the dense
array `first_hit` (the dims of `count`), or in the scalar `first_hit_outside` when
one of its keys is −1 (no window, age bin, depth bin or cohort); a weighted item
adds the particle's weight to the twins `first_hit_weight` and
`first_hit_outside_weight`. So `first_hit.sum() + first_hit_outside` is the number
of particles with a hit, and the particles without one are those with
`first_hit_line == −1` in the table. The state costs 21 bytes per particle, goes
into every checkpoint and restart, and is refused by name when a restart lacks one
of the columns. `kelp info` and the run summary add `; first line reached: 21 B per
particle` to the item's line. `first_of_set: false` writes nothing more than the
item without the key, but makes the store format 2 like any format-2 key.

**Merges.** Shards and jobs concatenate the table, legs keep the last; a jobs merge
rebases `first_hit_g` where it is ≥ 0 and keeps −1, while `first_g` and `last_g`
of the summary keep their rule (rebased where `count > 0`). The dense arrays add.

**The section-to-section matrix.** With seeds weighted by transport on one section
([§6.19](velocity_and_seeds.md)) and the item's lines as the possible destinations, `first_hit_weight` with
`by: [line]` (and `cohort` with release-label cohorts, for several release
sections) is the transport from the release section to each final section, and
`direction` in `by` separates the two senses of arrival. The particles that reached
no line are read from the table. KELP's statistics never stop a particle, so this
key does not cut a transport field off at the final section: the faces of a
`face_transports` item in the same run still hold every particle's whole path.

```yaml
statistics:
  weights: {quantum: 1.0, units: m3 s-1}
  items:
    - name: gates
      type: crossings
      by: [line, direction]
      lines:
        inline:
          - {name: north_gate, coords: [[-20.0, 66.0], [-5.0, 66.0]]}
          - {name: south_gate, coords: [[-20.0, 60.0], [-5.0, 60.0]]}
      first_of_set: true
      weighted: true
```
