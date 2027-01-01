# In-run statistics: grids, labels, lines, horizons, fields

> **Covers:** the shapes in which an item counts, and static fields and velocity references from a file.
> **Index of the guide:** [statistics.md](../statistics.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/statistics/grids.py:LonLatGrid`, `src/kelp/statistics/lines.py:find_crossings`, `src/kelp/statistics/items.py:Crossings`, `src/kelp/statistics/fields.py:load_field`, `src/kelp/statistics/fields.py:load_reference`.

## §5 Where: grids, labels, lines and horizons

Every bin is half-open, `[lo, hi)`. A contribution that falls outside every bin of
one of its keys adds 1 to the item's `outside` counter instead (per label layer for
a label item), so nothing is lost.

### 5.1 Lon-lat grids

`lonlat: {lon: [start, stop, step], lat: [start, stop, step]}` gives the cell
**edges**: one float array `start + k·step`, `k = 0 … n`, computed once;
`stop − start` must be a whole number of steps. A position is placed by comparing
it with that array, after its longitude is shifted by whole multiples of 360 into
`[start, start + 360)`.

- A point exactly on an edge belongs to the cell that **starts** there; a point
  one float below an edge to the cell before.
- `lon` and `lon + 360` are different floats. For a point within a few units of
  the last digit of an edge, the two can fall on different sides of it; each one
  always falls on the same side.
- At the seam a point keeps its side: a longitude just west of `start` whose shift
  rounds onto `start + 360` is outside a regional axis and in the last column of a
  full-turn axis, never in the first column.
- A grid with more than 2³¹ − 1 cells is refused.

`lonlat: {file: path}` reads the 1-D `lon` and `lat` coordinates of a file as the
cell **centres** (regular to 1e-9 relative); the edges lie half a step outside
them. A label or lookup file is bound to a grid the same way: its coordinates
must be the centres of the grid's cells. Worked example: a lookup file whose
longitudes are −85.000, −84.975, …, 1.000 (step 0.025°) has the edges −85.0125 …
1.0125, so the grid is `lon: [-85.0125, 1.0125, 0.025]` — or simply
`lonlat: {file: <the lookup file>}`. Writing `lon: [-85.0, 1.0, 0.025]` instead
would shift every cell by half a step.

The coordinates of a lon-lat item are `cell_lon` and `cell_lat` (the centres) on
the `cell` dim; cell `j·nlon + i` is row `j`, column `i`.

### 5.2 HEALPix grids

`healpix: nside` gives HEALPix pixels in NEST order; a position gets the pixel
healpy gives it, also on a pixel boundary. With `box: [lon0, lon1, lat0, lat1]`
the grid keeps the pixels whose centres lie in the box (a box with no pixel
centre is refused); above nside 8192 a box is required. The item's `pixel`
coordinate holds the NEST id of every cell. A position that is not finite gets
no cell (−1).

### 5.3 Labels

Labels are integer maps on a grid, one value per cell and label layer; −1 means
no label.

- **From a file** (`{grid, file, var}`): the variable is `(layer, lat, lon)` or
  `(lat, lon)` on a lon-lat grid, `(layer, cell)` or `(cell,)` on a HEALPix grid; a
  `cell` or `pixel` coordinate, when present, must hold NEST ids in ascending order
  (a file in RING order is refused). The number of labels is the largest value + 1.
- **From boxes** (`{grid, boxes: {name: box}}`) and **polygons**
  (`{grid, polygons: path}`, a GeoJSON `FeatureCollection` of `Polygon` features
  with distinct `properties.name`): one layer, one label per shape, rasterised by
  cell centre. Where shapes overlap, the **first listed** shape that holds a cell
  centre gives the label, so the order of the boxes is part of the configuration.
  A polygon is taken in its raw longitudes as a planar polygon in (lon, lat), as
  shapely and GeoPandas take it, with holes by the even-odd rule over all its
  rings; a cell centre is inside when that rule holds for the centre at `lon`,
  `lon − 360` or `lon + 360`. So a polygon written as 170 … 190 holds a centre at
  −175, a polygon may span more than 180° (a band from −160 to 160 is one
  polygon), and a box with corners at −180 and 180 holds every longitude of its
  latitude range. An edge that spans more than 180° of longitude, other than
  exactly 360°, is ambiguous (an unsplit polygon across the antimeridian, such as
  170 → −170) and is refused when the labels are built, naming the file, the
  polygon, the ring and the edge: split the polygon at the antimeridian
  (RFC 7946 §3.1.9) or give longitudes beyond 180 (e.g. 170 … 190).

A label item has the dims `layer` and `label` (with `label_name` for boxes and
polygons) and counts each contribution once per layer. A cohort's
`release_label` and a horizon's `area` use one layer: `layer` may be left out
only when the labels have one.

- **Derived band labels** (`{derived: {field, band_km, combine, entry_labels (optional)}, grid (optional)}`):
  a per-particle band/side label evaluated on the fly from a static signed field
  (`statistics.fields`), with **no label map stored in memory** (`nbytes = 0`) and one
  layer per entry of `field`. `grid` is optional and defaults to the field's grid
  (if given, it must match). `band_km` is a finite positive half-width in the field's
  units; `combine` is one of `"side"`, `"label"`, or `"2*label+side"`; optional
  `entry_labels` names a gridded (non-derived) label definition on the same grid with
  the same number of layers as `field` has entries (`entry_labels` is refused when
  `combine: side`).
  - **NaN, boundary and side rule** (`grids.band_label`): a particle with field value
    `v` and segment `s` (from `entry_labels[layer, p]` when set, else the layer index
    `layer`) is outside the band (`-1`) whenever `not (abs(v) <= band_km)` or `s < 0`.
    Because `abs(NaN) <= band_km` is false, **NaN always maps to `-1`**; the exact
    boundary `|v| == band_km` is **inside** (`<=`). Inside the band, `side = 1` if
    `v >= 0.0` else `0` (so `0.0` lies on side `1`). Then `combine: "side"` yields
    `side` (axis length 2), `"label"` yields `s`, and `"2*label+side"` yields
    `2 * s + side`.
  - **Accepted and refused consumers:** accepted by `counts` (where out-of-band `-1`
    particles are skipped rather than counted in `outside`), `snapshots` and `failures`
    (each places its eligible unmatched `-1` observations in `outside`, and updates
    `outside_weight` when `weighted: true`; for `snapshots` this preserves the per-layer
    denominator across the applicable `count`, `outside`, `ended` and `no_cohort`
    outputs), `regions` (`labels` and `source_labels`), and `along_path`
    (`exposure.labels`). Refused at parse time by `sums`, `field_events`,
    `field_excursions`, `horizon_crossings` (`area.labels`), `cohorts.release_label`,
    and as `entry_labels` of another derived label.
  - **Compatibility and provenance:** the compatibility record stores
    `{"grid": ..., "derived": {"field": ..., "band_km": ..., "combine": ..., "entry_labels": ...}}`;
    each item using a derived label stamps `derived_label_sha256` as a
    `{label_name: digest}` mapping (hashing the definition together with the field's
    and any `entry_labels`'s SHA-256). `kelp info` lists each derived label's field,
    band width, combine rule and entry labels.

  *Worked example — 17-layer band/side label from a signed distance field (`|d| <= 50 km`, `side = int(d >= 0)`, `band = 2*segment + side`):*

  ```yaml
  statistics:
    grids:
      front_grid:
        lonlat: {lon: [-180.0, 180.0, 0.025], lat: [-80.0, -30.0, 0.025]}
    windows:
      monthly: {every: 1M}           # calendar months: requires a calendar time axis
    fields:
      dist_km:
        grid: front_grid
        file: signed_distance_17.nc
        var: dist_km                 # (field, lat, lon) with 17 entries, signed distance in km
    labels:
      seg_17:
        grid: front_grid
        file: segment_ids_17.nc
        var: seg_id                  # (layer, lat, lon) with 17 layers, int32 segment index
      band_50km:
        derived:
          field: dist_km
          band_km: 50.0
          combine: "2*label+side"
          entry_labels: seg_17       # omit to use the layer index 0..16 as label
    items:
      - name: band_counts
        type: counts
        labels: band_50km
        window: monthly
        by: [window, label]
  ```

  This avoids storing a `(17, lat, lon)` band/side label raster in memory (and shares
  the per-step `dist_km` interpolation with any `field_events` or `age_moments` items
  that read the same field). Note that derived band counts are **not** bit-identical to
  a precomputed band raster: `StepView.band_end` classifies the bilinearly interpolated
  distance at each particle's position whereas a precomputed raster classifies grid
  cells, and `Counts._skip_derived_outside` skips `-1` instead of counting it in
  `outside`. Calendar windows (`every: 1M`) require a forcing time axis with a calendar
  epoch (`collection._config_refusals`).

### 5.4 Lines and the side rule

A `crossings` item counts the crossings of **section lines**, polylines in
longitude and latitude, from a GeoJSON file (a `FeatureCollection` of `LineString`
features with `properties.name` and the optional `properties.depth_range` and
`properties.segment_ids`; a third coordinate is dropped) or inline in the config.
The order of the lines is part of the configuration: it gives each line its
index.

**Pieces.** At start every edge of a line is cut into equal pieces of at most
`max_piece_km` (5 km by default; the piece count takes the longitude scale at the
edge's latitude nearest the equator), keeping the original vertices; an edge of zero
length (a repeated vertex) is dropped, and a line with no edge of non-zero length
is refused. A line whose last vertex is its first — in any longitude branch, so
`152.3 … 512.3` closes as `152.3 … 152.3` does — is a closed ring, and it closes
exactly on its first vertex. Every piece takes the segment id of the vertex that
starts its edge (`segment_ids`, one per vertex; without them the edge index 0 …
V−2), which is the `line_segment` dim of the counts; the number of segments is the
largest id + 1.

**Long edges.** An edge is taken the short way round between its two vertices, so
`170 → −170` is 20° long and crosses 180. It does the same where the longitudes read
the other way: `−100 → 100` is taken over the 160° through 180, not over the 200°
through Greenwich. The run and `kelp info` tell this in one warning, with the first
such edge. Put vertices less than 180° apart between the two for the other way, or
write the second longitude beyond 180 (`170 → 190`) to say that the short way is meant.

A line of one edge round the whole Earth (`−180 → 180`, `0 → 360`) has both ends at one
point and is refused. With two latitudes (`[-180, -5] → [180, 5]`) it is a piece of that meridian. Inside a longer line such an edge has no length and gives the
warning only, since files often hold the vertex at 180 twice (`180, −180`), which
changes nothing. A **circle of latitude** needs vertices between:

```yaml
lines:
  inline:
    - name: s60                  # eastward: direction 0 is northward
      coords: [[-180, -60], [-60, -60], [60, -60], [180, -60]]
```

**Sides.** The `+` side of a piece is the left of its direction (the order of the
line's vertices). A step crosses a piece when its two ends lie on different sides
of the piece's line **and** the piece's two vertices lie on different sides of the
step's line. Both tests are decided with exact arithmetic on the stored coordinates
— the float64 longitudes and latitudes of the particle and of the line's vertices,
each longitude together with its whole turns around the globe — so no decision
depends on rounding. `frac` is where along the step the meeting point lies, in a
local chart of degrees in which the step is lifted continuously across the
antimeridian.

**Exact hits.** A position exactly on a line has no side of its own, and a vertex
exactly on a step's line has none either. Both are decided as if every particle
position stood an infinitesimal distance to the east and, where that decides
nothing (a line or a step that runs exactly east–west), to the north. East and
north are geographic, also on a rotated mesh and across the antimeridian, and the
same for both ends of every step. What follows:

- a particle that reaches a line exactly from the west crosses at `frac = 1` of
  that step, and one that leaves it to the west crosses at `frac = 0` of the next
  step (south in place of west on a line that runs exactly east–west); reaching
  the line from the east or leaving it to the east is no crossing;
- a touch from the west and back gives two crossings, one each way, which cancel
  in a net count; a touch from the east gives none;
- motion along a line is no crossing;
- a step through a vertex shared by two pieces is counted once, on the piece (and
  segment) that the displaced step meets;
- a step through the tip of a corner that does not change sides counts two
  crossings in opposite directions, or none;
- a step through the end vertex of an open line counts when the displaced step
  still meets the line;
- on a closed line — a ring around a pole and a ring across the antimeridian
  included — the net count of every step is the change of inside/outside between
  its two ends, and a step taken backwards gives the same crossings with the
  directions exchanged;
- a chain cut exactly at a touch gives the result of the uncut run, because the
  rule reads only the two positions of a step.

A longitude is the number that is stored: `350.0` lies on a line at `−10.0`
(it is `−10.0 + 360` exactly), while the float64 of `350.1` is not the float64 of
`−9.9` plus 360 (the two differ by 2.3e-14°), so a particle at `350.1` is beside a
line at `−9.9`.

A crossing exactly at `frac` 0 or 1 takes the step's own end point as its
position. Several crossings of one particle in one step are ordered by `frac`,
then by piece.

**Directions.** `direction` 0 is a crossing from the `−` side to the `+` side,
1 the reverse, **in physical time**: in a backward run the direction of the step
is reversed, so the result describes the water's motion as a forward run would.
"First", "last" and age follow the run's order of steps. Both conventions are
written into the item's attributes (`direction_convention`, `first_last_order`).

**Depth range.** A line with `depth_range: [lo, hi]` (3-D runs) counts only the
crossings whose depth, interpolated linearly along the step, lies in `[lo, hi)`;
a crossing outside the range is not a crossing of that line at all (not in the
counts, the per-particle summary or the rows). A crossing outside the item's
`depth_bins` goes to `outside` but stays in the summary and the rows.

**The whole sphere.** Lines have no latitude limit and may run over the
antimeridian and near a pole. Within about 1° of a pole the degree chart distorts
distances along a line, while the sides stay consistent. A step that changes
longitude by almost 180° (near a pole) is tested in every longitude image, shifted
by whole turns of 360°, that can meet a piece, so no crossing is lost there. The
event longitude is normalised to [−180, 180). A spatial hash of the pieces
(cells of about twice `max_piece_km`, at least 0.05°) only selects candidate
pieces; it changes no result.

### 5.5 Depth horizons

A `horizon_crossings` item counts the crossings of the depth `depth` (metres,
positive down) in 3-D runs. A depth `z` is on the lower side when `z >= depth`; a
crossing is a step whose two depths are on different sides, at
`frac = (depth − z0) / (z1 − z0)`. `direction` 0 is downward (z increasing through
the horizon), 1 upward, in physical time as for lines. An `area`
(`{labels: name, layer: k}` or `{boxes: {...}}`) restricts the item **whether or not
`label` is in its `by`**: a crossing outside the area adds to `outside`. With
`by: label` the count is split by the area label at the crossing point. With
`log: true` the item writes one row per crossing (`particle`, `g`, `frac`,
`ordinal` = 0, `direction`, `lon`, `lat`, `z`), and `log_properties` adds
interpolated forcing properties at the crossing instant ([§6.3](quantities_and_sums.md)).

### 5.6 Static fields and velocity references

Two static gridded inputs can be attached to a grid of `statistics.grids`:

- **Static fields** (`statistics.fields: {<name>: {grid, file, var}}`): a static
  scalar field on a grid, with an optional leading `field` dimension for multiple
  entries — `(field, lat, lon)` or `(lat, lon)` on a lon-lat grid, `(field, cell)`
  or `(cell,)` on a HEALPix grid (`cell` of the full length `12·nside²` in NEST
  order, also when the grid carries a `box`: the box cells are extracted from it).
  On a lon-lat grid the file's `lon` and `lat` coordinates must match the bound
  grid's cell centres to 1e-9 relative (the rule of label files; a file on another
  longitude branch or with descending latitude is refused and never reordered).
  CF scale, offset and fill attributes are applied on load and the read-only array
  keeps its decoded float32 or float64 type. Evaluation is a function of
  geographic position alone:
  - on a **lon-lat** grid, **bilinear** interpolation between the four surrounding
    cell centres (requiring at least 2 × 2 centres; periodic in longitude when the
    grid spans 360°; NaN outside the hull of the centres, NaN if any of the four
    corners is NaN even when its weight is zero, and NaN at a non-finite
    position);
  - on a **HEALPix** grid, **nearest pixel** (NaN outside a `box`). Because a
    nearest-pixel field jumps discontinuously at every pixel edge across a sharp
    front, `field_events` and `age_moments` refuse any field on a HEALPix grid and
    instruct you to regrid it onto a lon-lat grid first.
- **Velocity references** (`statistics.references: {<name>: {grid, depth_bins,
  file, u, v}}`): a static mean velocity field (eastward `u` and northward `v` in
  m s⁻¹) used to form eddy velocities `u_eddy` and `v_eddy` in `sums` ([§6.4](quantities_and_sums.md)) and
  optionally in `age_moments` ([§6.7](age_moments.md)).
  Dims are `(layer, lat, lon)` or `(layer, cell)` in 3-D (full NEST length on
  HEALPix, cells outside a `box` are not kept) and `(lat, lon)` or `(cell,)` in
  2-D; `depth_bins` is required in 3-D (with `layer` length equal to the number
  of bins) and refused in 2-D. At each particle position the reference is sampled
  at the nearest grid cell and the depth bin of the particle's `z`; outside the
  grid, outside the depth bins or at a fill value the reference is invalid and so
  is the eddy velocity. Each component is decoded once at startup to int32
  `rint(v_ref / quantum)` using its own velocity component's quantum (`u` for `u`,
  `v` for `v`): NaN and fill values are recorded before the cast as the reserved
  sentinel `−2³¹`, any finite value outside its component's bound is refused at
  start naming the variable, layer and cell, and any component whose `I_max` is
  `≥ 2³¹ − 1` is refused.

Both file types enter `input_provenance` (SHA-256), so a resume or merge with a
modified file is refused.
