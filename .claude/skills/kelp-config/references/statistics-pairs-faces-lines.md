# Band labels, particle pairs, transports through faces, the first line reached

## Derived band labels (`labels` with `derived`)

A band or side label evaluated per particle from a static signed field (a signed distance to
a front or a contour, in the field's units), with no label raster in memory:

```yaml
statistics:
  grids:
    front_grid: {lonlat: {lon: [-60.0, 0.0, 0.05], lat: [-70.0, -40.0, 0.05]}}
  fields:
    dist_km: {grid: front_grid, file: signed_distance.nc, var: dist_km}   # (lat, lon) or (field, lat, lon), signed km
  labels:
    band_50km:
      derived: {field: dist_km, band_km: 50.0, combine: side}   # side | label | "2*label+side"
  items:
    - name: band_counts
      type: counts
      by: [label]
      labels: band_50km
```

- `field` names a `statistics.fields` entry (one label layer per entry), `band_km` is the
  half-width (> 0, finite), `combine` one of `side` (0 or 1), `label` (the segment) or
  `"2*label+side"`; `entry_labels` (optional, refused with `combine: side`) names a gridded
  label on the same grid with one layer per field entry, else the segment is the layer index;
  `grid` is optional (the field's grid). A particle is outside the band (`-1`) when `|v| >
  band_km`, when `v` is NaN, or when its segment is negative; `|v| == band_km` is inside,
  `v >= 0` is side 1.
- **Accepted** by `counts` (an out-of-band particle is skipped, not counted in `outside`),
  `snapshots` and `failures` (out-of-band observations go to `outside`), `regions`
  (`labels` and `source_labels`) and `along_path` `exposure.labels`. **Refused at load** by
  `sums`, `field_events`, `field_excursions`, `horizon_crossings` `area.labels`, `cohorts.release_label`, and as
  the `entry_labels` of another derived label.
- **Not bit-identical to a precomputed band raster:** the derived label classifies the
  bilinearly interpolated field value at each particle's position, a raster classifies grid
  cells, and `counts` skips `-1` where a raster's no-label cells would land in `outside`.
  By default take the derived label when the raster would be large (many layers on a fine
  grid: 17 layers on a 0.025° grid of 360° × 50° are about 2 GB of int32 label map); keep a raster when results must
  match an earlier raster run. The field interpolation is shared with `field_events` and
  `age_moments` items that read the same field. `kelp info` prints each derived label's
  field, band width, combine rule and entry labels (`docs/statistics/places.md` §5.3).

## Particle pairs (`statistics.pairs`) and `pair_separation`

How fast neighbouring particles separate: relative dispersion, separation histograms,
finite-size Lyapunov exponents (FSLE) and scale-to-scale exit times of particle pairs, at
every step of the run.

```yaml
statistics:
  pairs: {max_cluster: 2}                # clusters from the sixth seed column; 2 = pairs only
  items:
    - name: pair_spread
      type: pair_separation
      by: []
      ages_days: [1.0, 5.0, 10.0, 30.0]  # whole steps of numerics.dt
      separation_bins_km: [0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0]
      moments: true                      # relative_dispersion
      scales_km: [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]   # FSLE scales, strictly increasing
      tau_bins_days: [0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]
      log: true                          # passage rows: exit_times, fsle(estimator="mean_inverse_tau")
```

- **Seeds:** the cluster id is the SIXTH seed column (`lon lat depth release_sec weight
  cluster`, every column written on every row; the weight is read only with
  `statistics.weights`), a whole number ≥ 0; 0 = unpaired. Particles with the same positive
  id form one cluster of 2 to `max_cluster` members (`2 <= max_cluster <= 8`, default 2),
  and every unordered pair of a cluster is a pair; a pulsed release repeats the column per
  pulse, pairs stay inside their pulse. A cluster of one member, or above `max_cluster`, is
  refused at start, and so is a cluster whose members differ in release step (the 4th
  seed column), cohort or group. The pair list is recomputed at every start from the seed file and
  compared by digest: a resume or a legs merge with another column is refused.
- **The item:** at least one of `separation_bins_km` (2–4097 edges, half-open bins),
  `moments: true` and `scales_km` (2–64 scales > 0); `ages_days` is required with the
  first two and refused without them; `tau_bins_days` and `log: true` need `scales_km`.
  `by` takes `cohort` and `group` only (no `class`, no `window`, no `weighted`). The
  separation is the great-circle distance on the sphere of 111,120 m per degree (horizontal
  only, also in 3-D), quantum 100 m, max 2.1 × 10⁷ m by default.
- **Who is counted:** a pair is active while both members are ALIVE before and after the
  step; it closes for good at the first step end where either is not, with cause
  `outside`, else `expired` (with `time.max_age_days`), else `beached`. Closed pairs are
  counted in `closed` by cause at every listed age, never in `n` or the histogram. Scales
  at or below the release separation count as passed at the start and begin no exit time.
- **Shards:** `utils/sort_seeds.py --keep-pairs` then `utils/split_seeds.py --keep-pairs`;
  a shard of a run with `pairs` whose `shards_meta.npz` was written without `--keep-pairs`
  is refused (kelp-experiment `references/performance-and-sharding.md`).
- **Memory:** 28 B of checkpointed state per pair (plus its checkpoint copy), a 16 B pair
  index (not checkpointed) and 17 B of per-step scratch per pair; passage rows 39 B each. `kelp info` reads the sixth column as
  the run does (the shard rule and every refusal included) and prints the `pairs:` line and
  the item's bins and bytes ("known at run start" without the seed file): check it there.
- **Reading:** `relative_dispersion`, `fsle` and `exit_times` in
  `kelp.statistics.analysis` (kelp-analysis `references/in-run-statistics.md`).

## Transports through grid faces (`face_transports`)

Every step of every particle is walked from its start cell to its end cell one grid line
at a time, and each crossed line adds +1 or −1 to its face: the signed crossings of the
faces of a lon-lat grid. With seeds weighted by their volume transport (`utils/seed_by_transport.py`,
kelp-run `references/seeds.md`) the weighted faces are the transport through every face;
the divergence of each cell and the barotropic and overturning streamfunctions follow after
the run (kelp-analysis `references/in-run-statistics.md`).

```yaml
statistics:
  weights: {quantum: 0.01, units: m3 s-1}     # the fifth seed column, m3 s-1 from seed_by_transport
  grids:
    flux_grid: {lonlat: {lon: [-180.0, 180.0, 1.0], lat: [-80.0, 80.0, 1.0]}}   # cell EDGES: a full turn
  depth_bins:
    layers: [0.0, 100.0, 500.0, 1000.0, 6000.0]
  windows:
    month: {every: 1M}
  items:
    - name: flux
      type: face_transports
      grid: flux_grid                 # required: a lon-lat grid (HEALPix refused)
      faces: [east, north, down]      # default [east, north]; down needs vertical.depth_bins
      vertical: {depth_bins: layers}  # optional; or {variable: sigma0, edges: [26.0, 27.0, 27.5, 28.0]}
      by: [window]                    # optional: window, cohort, class, group
      window: month
      weighted: true
```

- **The grid.** `grid` names a lon-lat grid of `statistics.grids` (a definition or a grid
  file); a HEALPix grid is refused because its pixels have no faces along coordinate lines.
  The faces lie on the grid's edges, so by default put an edge on every meridian, parallel or
  depth the transport is wanted through. A grid whose longitude edges span 360° (within
  10⁻⁹ of a turn, judged from the built edges) is a **full turn**: its last edge is its first
  one turn on, so `lon_edge` has `nlon` entries; any other grid is regional, `lon_edge` has
  `nlon + 1` entries, and a step that leaves it crosses the edge it leaves through.
- **`faces`**: a non-empty list from `east` (the lines of longitude, positive toward larger
  longitude), `north` (the lines of latitude, positive northward) and `down` (the depth
  edges, positive downward), each once; stored in that order whatever the listed order.
  `down` needs `vertical.depth_bins` and a 3-D run.
- **`vertical`** (optional) takes exactly one of `depth_bins` (a name of
  `statistics.depth_bins`; 3-D only) and `variable` with `edges` (a name of
  `statistics.variables` and at least two finite, strictly increasing numbers; `edges` with
  `depth_bins` is refused). The vertical bin of an `east` or `north` face is the walk's depth
  bin with `down`, else the depth interpolated at the crossing, or the scalar interpolated at
  the crossing between the particle's step-start and step-end samples (a NaN at either end
  has no bin). A scalar axis takes a name of `statistics.variables` or `statistics.derived`; without a density in
  the data, derive one from temperature and salinity (`sigma2`).
- **Signs and `outside`:** a face holds the crossings toward larger longitude, latitude and
  depth minus those the other way, in physical time, also in a backward run; `weighted: true`
  adds the twins `east_weight`, `north_weight`, `down_weight` that sum the particle's weight
  with that sign. A crossing without a face (outside the grid, outside the vertical bins, or a
  `by` key of −1) adds 1, unsigned, to `outside` of its family (`outside_weight`: the absolute
  weight). Eligible steps are those of a line crossing: ALIVE before the step, ALIVE, BEACHED
  or EXPIRED after it, and moved.
- **Memory and format:** 8 B per element of every array (the `outside` entries and the weight
  twins included; the twins double it) times the `by` dims, no per-particle state, and 48 B
  per particle of per-step scratch (not checkpointed). From the tests: a 1° global grid
  with 50 depth bins and the three families is 9 802 800 bins, 78 422 424 B (twice that
  weighted). `kelp info` prints the grid (`nlat x nlon`, full turn or regional), the vertical
  axis (`N depth bins (walk)`, `N depth bins (at the crossing)`, `<variable> N bins (at the
  crossing)` or `no vertical axis`), the faces, the bins per family and the bytes; the run's
  summary prints the same bins and bytes. The item makes the store format 2. Shards, legs
  and jobs add its arrays (the window axis of a jobs merge is the union of the jobs' windows).
- **What it gives and what not:** the faces are geographic, not the model's: the result is the
  transport carried by KELP's trajectories, exact as bookkeeping and as free of divergence as
  the trajectories conserve volume (interpolated node velocities do not conserve volume
  exactly; paths from velocities on the cell sides (NEMO `cgrid`, MITgcm, Oceananigans, MOM6, ICON-O, ROMS) do by their flux scheme). One pass sums every trajectory,
  also those still under way at the end of the run: by default add a second pass with
  `statistics.groups` and `group` in `by` when the transport of complete paths or by fate is
  wanted (kelp-experiment, two-pass campaigns).

## The first line reached (`crossings` with `first_of_set`)

`first_of_set: true` on a `crossings` item keeps, per particle, the first crossing of **any**
of the item's lines: which of several sections each particle reaches first, and with weights
the transport from each source to each first section.

```yaml
    - name: gates
      type: crossings
      by: [line, direction]           # the keys of the first hit too (cohort, window, class, group, ...)
      lines: {file: gates.geojson}
      first_of_set: true              # default false
      weighted: true                  # adds first_hit_weight and first_hit_outside_weight
```

- The first hit is the first crossing the item keeps (inside its line's `depth_range`,
  whatever the bins), in the run's order of steps and, within a step, by `frac`, then piece
  (attribute `first_hit_order`); in a backward run the run's order is the reverse of physical time. A
  later crossing never changes it, but every crossing is still counted in `count`.
- Table columns along `particle` (`res.table(item)`): `first_hit_line` (int32, index into
  the item's `line` coordinate, which is always written with the key), `first_hit_g` (int64),
  `first_hit_frac` (float64), `first_hit_direction` (int8, 0 / 1 in physical time as the
  rows); "none" is −1 / −1 / NaN / −1. Dense arrays: `first_hit` (the dims of `count`) and the
  scalar `first_hit_outside` (a hit with a `by` key of −1), so `first_hit.sum() +
  first_hit_outside` is the number of particles with a hit.
- Memory: 21 B per particle, checkpointed (plus its checkpoint copy); `kelp info` and the run's
  summary end the item's line with `; first line reached: 21 B per particle`. A restart
  without the first-hit columns is refused, naming the column. `first_of_set: false` writes
  nothing extra but still makes the store format 2.
