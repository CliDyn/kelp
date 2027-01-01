# Icebergs: the sea bed from a map (`bed_map`)

> **Covers:** grounding icebergs on a user-supplied bathymetry map (`data.maps` with
> `modules.iceberg.bed_map`), the two sampling rules (`footprint` and `centre`), how to
> choose between them, and what to check in the relief file.
> **Does not cover:** the full parser rules and refusals of `data.maps`
> ([configuration/data.md](../configuration/data.md) §5.3); the other grounding equations
> ([physics.md](physics.md) §2.7); the output variables ([output.md](output.md) §8).
> The sections keep their numbers over all pages of this guide; the index is in
> [iceberg.md](../iceberg.md).
>
> **Code:** `src/kelp/engine/maps.py:BedMap`, `src/kelp/engine/maps.py:load_run_map`,
> `src/kelp/readers/maps.py:load_bed`, `src/kelp/numerics/map_sampling.py:map_centre`,
> `src/kelp/numerics/map_sampling.py:map_least`, `src/kelp/numerics/bilinear.py:bilinear`,
> `src/kelp/modules/iceberg.py:iceberg_no_map`,
> `src/kelp/modules/iceberg.py:iceberg_no_map_2d`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

---

## 15. The bed from a map (`bed_map`)

A coarse ocean mesh smooths out the shoals and banks where icebergs run aground. To test
grounding against a finer sea-bed relief without changing the ocean mesh, declare a static
map in `data.maps` ([configuration/data.md](../configuration/data.md) §5.3) and name it in
`modules.iceberg.bed_map`:

```yaml
data:
  maps:
    bed:
      path: path/to/ETOPO_2022_bedrock.nc
      variable: z
      positive: up                  # heights above mean sea level (sea bed negative)
      units: m                      # optional if the variable has a metres units attribute

modules:
  iceberg:
    grounding: true
    bed_map:
      map: bed
      under: footprint              # footprint (default) | centre
```

### 15.1 How the map depth is computed

The map is read once per run over the geographic bounding box of the mesh nodes (widened by
1 degree on every side with `under: centre`, by 250 km, half of the longest iceberg, and at
least 1 degree with `under: footprint`) and kept in memory as `float32` depths in metres, positive downward,
with land negative and missing values as NaN. At the end of each step, before the grounding
test, KELP samples the map at the geographic position of each active iceberg (unrotated from
the mesh frame when `mesh.rotation` is set):

- **`under: centre`:** bilinear interpolation between the four cell centres surrounding the
  iceberg position (`numerics/bilinear.py:bilinear`). On a periodic 360-degree grid, the
  last column and the first are neighbours across the seam. The value is NaN outside the
  hull of the cell centres or when any of the four corners has no value.
- **`under: footprint` (default):** the smallest finite value among the bilinear value at
  the centre and every map cell whose centre lies within a great-circle radius `L / 2` of
  the iceberg position (on a sphere of 111 120 m per degree), where `L` is the iceberg's
  length (`berg_length`) at the start of the step. Cells without a value are skipped; the
  result is NaN only when neither the centre nor any cell inside the disc has a value.

The sampled depth is rounded to the `float32` precision of the map (so a flat map of 200 m
gives exactly 200.0 m) and clamped from below to 1.0 m: land and shallow water above 1 m
count as water 1 m deep, because a bed depth of 0 m means that the bed is unknown. The
grounding test then compares the new draft with this bed depth plus the sea-surface
elevation `eta_nn` from the ocean model, and writes that water depth to `berg_water_depth`
([output.md](output.md) §8).

Wherever the map has no value under an iceberg, the grounding test falls back to the bed of
the mesh (the nearest node on node, dual, and surface-only C-grid meshes, or the floor of
the containing cell on a C-grid with levels) and increments the per-trajectory counter
`berg_n_no_map`. Because the mesh serves
as the fallback, `grounding: true` still requires a mesh that has a bed depth. With
`grounding: false`, `bed_map` is refused.

### 15.2 Choosing between `footprint` and `centre`

The choice between `footprint` and `centre` is a setting of the run and depends on the
icebergs, the map, and the ocean model. The table below compares 90-day runs from 1487
observed starts of Antarctic icebergs over five years (tracks of the Antarctic Iceberg
Tracking Database, Budge and Long, 2018) on a global ocean model of coarse resolution, using
the bedrock relief of ETOPO 2022 at 2 arc minutes and an assumed thickness of 250 m for all icebergs. Standing
icebergs moved less than 5 km in the observations; moving icebergs moved more than 90 km.

| bed | standing bergs within 10 km after 90 days | their median error | way of the moving bergs (observed 324 km) | their median error |
|---|---|---|---|---|
| mesh | 15 % | 206 km | 296 km | 196 km |
| map, footprint | 34 % | 22 km | 186 km | 210 km |
| map, centre | 5 % | 105 km | 245 km | 195 km |

Use **`footprint`** (the default) where icebergs should stand on banks and shoals: more than
twice as many standing icebergs stay in place as on the bed of the mesh. The price is that
moving icebergs run aground too often: at 90 days 41 % of them are aground, against 18 % on
the mesh. **`centre`** stops fewer moving icebergs (28 %), but in this comparison it did not
hold the standing ones better than the mesh did. No bed made the moving icebergs drift
better: where only their drift matters, compare a run with `bed_map` against one without it.
Four properties of the model explain the table:

1. **Disc diameter equals length.** Under `footprint`, the search disc has diameter `L`
   (radius `L / 2`) around the centre. For a long, narrow iceberg, the disc reaches well
   beyond the actual footprint of the ice and touches shoals that the iceberg would pass.
2. **An iceberg aground is held as a whole.** KELP does not pivot an iceberg around a single
   grounded corner or let it scrape past a shoal: touching shallow ground anywhere inside
   the disc stops the entire iceberg until its draft decreases below the shallowest depth in
   the disc.
3. **Near a coast, `footprint` grounds immediately.** A large iceberg close to a coastline
   has land cells inside its disc of radius `L / 2`, which count as 1 m deep, so it runs
   aground at once rather than sliding along the coast. With an ice-surface relief the same
   happens along every ice shelf (§15.3).
4. **Thickness matters as much as the rule.** The draft is set by the user's `thickness_m`,
   which is rarely known for observed icebergs. With 350 m in place of 250 m, 49 % of the
   standing icebergs stay within 10 km under `footprint` and 19 % under `centre`, and the
   way of the moving ones falls to 131 km and 201 km.

### 15.3 Choosing and checking the relief file

- **Use bedrock, not the ice surface.** Global relief products such as ETOPO 2022 come in
  two versions: *bedrock* (the elevation of the solid bed below ice sheets and ice shelves)
  and *ice surface* (the top of grounded ice sheets and floating ice shelves). Use the
  **bedrock** grid. An ice-surface grid puts positive elevations above sea level across
  floating ice shelves and coastal glaciers, which KELP takes as water 1 m deep; icebergs
  near a shelf front then stand there for the wrong reason. The file may not say which
  version it is: look at a point on a large ice shelf (81 S, 180 E: some 50 m above sea
  level in the ice-surface version, several hundred metres below it in the bedrock one).
- **Ice shelves.** On a bedrock relief, the sea bed under a floating ice shelf lies below
  sea level, while the shelf front in a FESOM2 cavity mesh already acts as a coast
  ([inputs.md](inputs.md) §7). On a mesh without cavities, an ice-shelf area that is part of
  the wet mesh will follow whatever depth the bedrock map has there, whereas an ice-surface
  map marks it as land (1 m deep).
- **Check the sign and units.** Relief files such as ETOPO and GEBCO store elevation
  positive upward (`positive: up`, ocean negative, land positive). Bathymetry files that
  store positive ocean depths need `positive: down`. KELP never guesses the sign and never
  converts units (metres only). Run `kelp info config.yaml` before launching and inspect the
  `Maps (data.maps):` block: the `depth:` line must show negative numbers for land and
  positive metres for ocean depths, and `release:` shows how many release points fall
  outside the map or on missing cells. If the map cells are coarser than the mesh, `kelp
  info` prints a warning because the mesh bed may then be better.
