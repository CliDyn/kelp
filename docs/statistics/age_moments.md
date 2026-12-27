# In-run statistics: moments at listed ages (`age_moments`)

> **Covers:** displacement, motion across and along a field, velocities, and the Davis diffusivity by age.
> **Index of the guide:** [statistics.md](../statistics.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/statistics/age_moments.py:AgeMoments`, `src/kelp/statistics/analysis.py:dispersion`.

### 6.7 Moments at listed ages: the `age_moments` item

An `age_moments` item accumulates fixed-point integer sums and cross-products
of particle displacement, cross-field / along-field displacement, release and
current velocity, and Davis velocity–displacement products at listed particle
ages.

**One sample per listed age.** Each particle contributes at most once per
listed age `tau_k`, at the step end whose age in steps `(g + 1) − max(r, 0)`
equals `n_k = tau_k · 86400 / dt` (the `snapshots` event, [§6.1](snapshots.md)). Ages are given
by either `ages_days` (1 to 4,096 strictly increasing ages) or `age_bins`
(which samples at each bin's upper edge `every_days · (k + 1)` up to 4,096
ages); every age must resolve to a distinct whole number of steps of `dt`
(recorded in `moment_steps`). Sampling once per age avoids mixing drift across
an age bin into the variance and makes `step_bound = 1`, so integer headroom
does not grow with the run length. Periodic fold windows are refused.

**Eligibility and denominator identity.** With `by` drawn from `cohort`, `class`,
`group` and `field_index` (optional; default `[]`), every particle reaching age
`k` is classified in strict order:

1. With `cohort` in `by`, `cohort == -1` adds 1 to `no_cohort[k]`.
2. With `field_index` in `by`, `k0 == -1` (no finite field entry at release)
   adds 1 to `no_field[k]`.
3. A post-hook status other than `ALIVE` adds 1 to
   `ended[k, end_state, <by>]` (`end_state`: `0 beached`, `1 outside`, and
   `2 expired` in a run with `time.max_age_days`: a particle with a maximum age
   of `N` steps is ALIVE at age `N` and in the moment blocks there, and `ended`
   `expired` at every listed age above it). A
   particle that is `BEACHED` at one age and resuspended before a later age is
   counted in `ended` at the first age and in the moment blocks at the later
   age.
4. Otherwise each enabled block tests matched validity across all of its
   values: if all are finite and within their bounds, the particle adds 1 to
   `n_<block>` and its integer samples and products to every sum of the block;
   if any value is non-finite, it adds 1 to `invalid_<block>`; if all are
   finite and any exceeds its bound, it stops the run under `beyond_max:
   refuse` or adds 1 to `beyond_<block>` under `beyond_max: count`.

For every age `k` and every enabled block,

```
(n_<block> + invalid_<block> + beyond_<block>).sum(<by>)
  + ended.sum(("end_state", <by>)) + no_field + no_cohort
```

equals the exact number of particles that reached age `k`. Late-released
particles that never reach an age are censored out of that age's denominator;
an age no particle reaches stays zero.

**Blocks and sums.** Every block array has dims `(moment_age, <by>)` (with
`ages_days` on `moment_age`). With `weighted: true`, every count array gets a
`*_weight` twin and every `sum_*` gets a signed int64 `wsum_*` twin:

| Block option | Count, `invalid`, `beyond` | Int64 sums |
|---|---|---|
| `displacement: true` | `n_disp`, `invalid_disp`, `beyond_disp` | `sum_dx`, `sum_dy`, `sum_dx__dx`, `sum_dy__dy`, `sum_dx__dy` |
| `across: <field>` (+ optional `along: <field>`) | `n_field`, `invalid_field`, `beyond_field` | `sum_c`, `sum_c__c`; with `along`: `sum_a`, `sum_a__a`, `sum_a__c` |
| `velocity: true` (+ optional `reference: <ref>`) | `n_vel`, `invalid_vel`, `beyond_vel` | `sum_ur`, `sum_ut`, `sum_ur__ur`, `sum_ut__ut`, `sum_ur__ut`, `sum_vr`, `sum_vt`, `sum_vr__vr`, `sum_vt__vt`, `sum_vr__vt`, `sum_ur__vt`, `sum_vr__ut` |
| `davis: true` (needs `displacement` and `velocity`) | `n_davis`, `invalid_davis`, `beyond_davis` | `sum_ut__dx`, `sum_ut__dy`, `sum_vt__dx`, `sum_vt__dy`, `sum_ur__dx`, `sum_ur__dy`, `sum_vr__dx`, `sum_vr__dy`, plus marginals over the Davis samples `sum_davis_ut`, `sum_davis_vt`, `sum_davis_ur`, `sum_davis_vr`, `sum_davis_dx`, `sum_davis_dy` |

The item also writes `ended (moment_age, end_state, <by>)`, plus `no_cohort
(moment_age)` (with `cohort` in `by`) and `no_field (moment_age)` (with
`field_index` in `by`).

**Displacement and the count of turns.** Displacements are computed in float64
metres from the particle's geographic release position `(lon_r, lat_r)` and
post-hook geographic position `(lon, lat)`:

```
dx = ((lon + 360.0 * turns) - lon_r) * cos(lat_r * pi / 180) * M
dy = (lat - lat_r) * M
```

with `M = 111 120 m/deg` (`kelp.core.geometry.METERS_PER_DEG_LAT`). To keep
zonal displacements continuous across the antimeridian without accumulating
floating-point drift, the item maintains an integer turn counter `turns`
(int16 per particle, checkpointed): in every step with pre-step status `ALIVE`,
post-hook status `ALIVE` or `BEACHED` and both longitudes finite, `turns`
changes by `+1` when `lon1 − lon0 < −180°` and `−1` when `lon1 − lon0 > 180°`.

**Cross-field coordinate (`across` / `along`) and `k0`.** Both `across` and
`along` must name `statistics.fields` entries on **lon-lat** grids (HEALPix
fields are refused, [§5.6](places.md)) with the same number of field entries `K`, and their
field names must not collide with built-in quantities or `statistics.variables`.
For a particle released at `x_r`, `k0` is the entry index `0 … K − 1` that
minimizes `|F_k(x_r)|` among finite entries (the smallest `k` wins a tie; `−1`
if every entry is NaN at release). At age `tau_k`, the field block evaluates
`c = F_k0(x) − F_k0(x_r)` (and `a = A_k0(x) − A_k0(x_r)` when `along` is set).
`k0`, `c_r` and `a_r` are recomputed from the release positions at every start
(never checkpointed); `by: field_index` bins by `k0`.

To measure cross-contour dispersion in metres, prepare the `across` NetCDF file
offline as a signed distance (in metres) to each target contour on a lon-lat
grid (one entry per contour along the leading `field` dimension, or a single
cross-stream coordinate). Passing a raw sea-surface-height field produces
displacements in metres of sea-surface height — KELP does not convert field
values to distances by local gradients.

**Release velocity (`u_r`, `v_r`).** When `velocity: true` is set, each
particle's release velocity `u_release`, `v_release` (2 × int32 per particle,
checkpointed) is sampled at the **step start** of its release step (`g ==
release_step`, pre-step `ALIVE`) — at step 0, at every pulse and at every
delayed release, in whichever leg it falls — and quantized immediately as plain
`u`, `v` (item attribute `velocity = "plain"`) or exact integer-difference eddy
velocity `I(u) − I(u_ref)`, `I(v) − I(v_ref)` when `reference` is set
(`velocity = "eddy"`). Two reserved int32 values encode invalid release
velocities: `−2³¹` for non-finite samples (counted in `invalid_vel` and
`invalid_davis` at every age) and `−2³¹ + 1` for samples beyond the velocity
bound under `beyond_max: count` (counted in `beyond_vel` and `beyond_davis` at
every age; under `beyond_max: refuse` the run stops at the release step).
Because of those two reserved values, `i_max >= 2³¹ − 1` for the velocity
component is refused in preflight before any output exists.

**Quanta, rounding and backward runs.** `dx` and `dy` default to `quantum:
100.0 m` and `max: 5.0e+7 m` (more than one equatorial circuit). Every field
used as `across` or `along` must set both `quantum` and `max` under
`statistics.quantities.<field_name>` in the field file's units (stored `units`
metadata is `None`). Rounding adds `quantum² / 12` to variances (recorded in
`rounding_term`, never subtracted; it cancels in the finite differences of
`diffusivity`). `open_statistics` attaches float64 `mean_<sym>` (and
`wmean_<sym>` from raw integer weight twins) for single-quantity sums; variance
tensors, finite-difference diffusivity, Davis diffusivity and velocity
autocovariance are computed by the `kelp.statistics.analysis` helpers ([§9](reading.md)). In
a backward run, ages increase in the run's order of steps, `dx` and `dy` remain
physical displacements (east and north), velocities remain flow velocities (so
lags are negative in physical time) and `diffusivity` differentiates with
respect to `|tau|`.

```yaml
statistics:
  grids:
    ll25: {lonlat: {lon: [-40.0, 10.0, 0.25], lat: [40.0, 70.0, 0.25]}}
  fields:
    cross_dist: {grid: ll25, file: cross_contour_m.nc, var: dist_m}
  quantities:
    dx:         {quantum: 100.0, max: 5.0e+7}
    dy:         {quantum: 100.0, max: 5.0e+7}
    cross_dist: {quantum: 100.0, max: 5.0e+6}
  references:
    mean_uv: {grid: ll25, file: mean_uv.nc, u: u_mean, v: v_mean}
  items:
    - name: dispersion_stats
      type: age_moments
      ages_days: [1.0, 2.0, 5.0, 10.0, 20.0, 30.0]
      by: [field_index]
      displacement: true
      across: cross_dist
      velocity: true
      reference: mean_uv
      davis: true
```
