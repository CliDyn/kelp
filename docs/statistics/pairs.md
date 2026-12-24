# In-run statistics: particle pairs (`pair_separation`)

> **Covers:** clusters in the seed file, separation by age, exit times and FSLE.
> **Index of the guide:** [statistics.md](../statistics.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/statistics/pairs.py:resolve_pairs`, `src/kelp/statistics/pair_separation.py:PairSeparation`, `src/kelp/statistics/analysis.py:fsle`, `src/kelp/statistics/analysis.py:relative_dispersion`.

### 6.14 Particle pairs and their separation (`statistics.pairs`, `pair_separation`)

Relative dispersion and the finite-size Lyapunov exponent (FSLE) describe how fast
two water parcels that start close together move apart. Both need the separation of
the same two particles at every step, which a trajectory file holds only at its
records. With `statistics.pairs` the run forms pairs of particles from a column of
the seed file, and a `pair_separation` item follows the separation of every pair at
every step.

**Clusters and pairs.** The sixth column of the seed file holds a cluster id:
`lon lat depth release_sec weight cluster`. The depth, the release offset and the
weight must then be written on every row (0 allowed); the fifth column must be a
number also without `statistics.weights`, which alone gives it a meaning. The id 0
marks an unpaired particle; the particles with the same positive id form a cluster
of 2 to `max_cluster` members, and every two members of a cluster are a pair, so a
cluster of `s` members gives `s(s − 1)/2` pairs. `statistics.pairs: {max_cluster:
m}` sets the largest cluster, `2 ≤ m ≤ 8`, default 2 (`pairs: {}` is 2). In a pulsed
release the column is repeated for every pulse and the clusters are formed inside
each pulse, so a pair never joins particles of two pulses. Without
`statistics.pairs` a sixth column is ignored and the run is unchanged bit for bit;
`statistics.pairs` without a `pair_separation` item is accepted (the column is read,
checked and recorded). The `pairs:` line of the run summary and of `kelp info` gives
the number of pairs and clusters, `pairs: 3 pairs in 2 clusters (max_cluster 3)`.

Refused at start, before any output: a seed row without the sixth column (its line
is named); an id that is not a whole number from 0 to `2⁵³ − 1` (`3.0000000` is the
id 3); a cluster with a single member in the run (the id, the particle and its seed
row are named, with the hint to split with `--keep-pairs`); a cluster with more than
`max_cluster` members; two members with different release steps, cohorts or (with
`statistics.groups`) groups; and a particle count that is not a multiple of
`time.n_pulses`. The pair list is formed again from the column at every start and
is never written into a checkpoint; the compatibility record holds a `pairs`
section with `max_cluster`, the pair count and the SHA-256 of the ids, so a resume
with another column is refused.

**The separation.** The separation `d` of a pair is the great-circle distance of
its two geographic positions, computed in float64 by one haversine expression on
the sphere on which one degree of arc is 111 120 m (radius 6 366 707.019 m), the
metric of the integrators and of every other distance of the run. A sphere of radius
6371 km gives separations 0.067 % larger. The components are `dx`, east, and `dy`,
north, of the member with the larger particle index against the other, in metres at
the mean latitude of the two (`dx = wrap180(lon_b − lon_a)·cos((lat_a + lat_b)/2)·
111 120`, `dy = (lat_b − lat_a)·111 120`); for close pairs `d` and `√(dx² + dy²)`
agree. In a 3-D run pairs are compared by their horizontal separation only; the
depths of the two members do not enter.

**Active steps and closure.** A pair is active in a step when both members are
`ALIVE` before and after it. When either member stops being `ALIVE`, the pair is
closed at the end of that step, for good: a pair whose beached member is
resuspended later stays closed, in this leg and in every later one. The cause of a
closure is `outside` when either member left the domain, else `expired` when either
reached its maximum age (`time.max_age_days`, [§4](clock_and_status.md)), else `beached`: the precedence is
outside > expired > beached, and it does not depend on which member is listed first.
The `cause` coordinate holds `beached`, `outside` and, only in a run with
`time.max_age_days`, `expired`. A pair that the run never releases adds nothing.

**Separations at listed ages.** With `ages_days` (1 to 256 ages, each a whole
number of steps of `dt`, as in [§6.1](snapshots.md)) every pair is classified once at each listed
age, at the end of the step at which the common age of its members reaches it, in
this order:

1. with `cohort` in `by`, a pair without a cohort adds 1 to `no_cohort[pair_age]`;
2. a closed pair adds 1 to `closed[pair_age, cause, <by>]`;
3. an open pair whose separation is not finite adds 1 to `invalid[pair_age, <by>]`;
4. otherwise, with `separation_bins_km` (2 to 4097 edges in km, at least 0,
   strictly increasing), the separation at the end of the step goes into
   `hist[pair_age, separation, <by>]` (half-open bins `[lo, hi)`) or into
   `hist_outside[pair_age, <by>]`; with `moments: true` the pair adds 1 to `n` and
   its integer samples `I(d)`, `I(d)²`, `I(dx)²`, `I(dy)²` and `I(dx)·I(dy)` to
   `sum_d`, `sum_d__d`, `sum_dx__dx`, `sum_dy__dy` and `sum_dx__dy` (the quantity
   `separation` of [§6.3](quantities_and_sums.md): quantum 100 m and max 2.1e7 m by default, set by
   `statistics.quantities.separation`). A pair with `d`, `dx` or `dy` beyond the
   bound stops the run under `beyond_max: refuse`, naming the step and both
   particles, or adds 1 to `beyond` under `count`.

So, for every age, `hist.sum("separation") + hist_outside + invalid +
closed.sum("cause")`, and with moments `n + beyond + invalid + closed.sum("cause")`,
summed over the `by` dims and plus `no_cohort`, are the number of pairs that reached
the age within the run. A pair released too late to reach an age is not counted at
that age. The signed sums of `dx` and `dy` are not kept: they would depend on which
member the seed file lists first, while the three products do not. The age arrays
have the dim `pair_age` with the coordinate `ages_days`, `separation` with
`separation_lo_km` and `separation_hi_km`, and the item attribute `pair_steps` gives
each age in steps.

**First crossing of separation scales (FSLE).** With `scales_km` (2 to 64 scales
`δ_0 < δ_1 < …` in km, all > 0) every pair tracks the next scale it has to reach.
The scales at or below the separation at release count as passed at start and begin
no interval. In an active step whose end separation `d1` reaches the next scale
`δ_k`, the passage is placed at the fraction `frac = (δ_k − d0)/(d1 − d0)` of the
step, linear in the separation between its start and end values `d0` and `d1`;
`reached[k]` gains 1, and when the pair reached the scale before by a passage, the
exit time from `δ_(k−1)` to `δ_k`, `τ = ((g − g_prev) + (frac − frac_prev))·dt`,
adds 1 to `completed[k − 1]` and its seconds, rounded to whole seconds, to
`sum_tau[k − 1]`. With `tau_bins_days` (edges in days, needs `scales_km`) the exit
time also goes into `hist_tau[scale, tau_bin, <by>]` or `tau_outside[scale, <by>]`.
The next scale is then tested in the same step, so one step can pass several scales.
The arrays have the dim `scale` with the coordinate `scale_km` (and `tau_bin` with
`tau_lo_days`, `tau_hi_days`); `completed`, `sum_tau` and the exit-time histogram
are zero at the last scale, where no interval exists. With `cohort` in `by` a pair
without a cohort adds to `no_cohort_reached[scale]` only. A pair that reached `δ_k`
and did not reach `δ_(k+1)` before its closure or the end of the store is censored
at `k`: `reached[k] − completed[k]` pairs, reported by the helpers. With `log: true`
(needs `scales_km`) the item writes one row per passage: `particle` and `partner`
(the global indices of the two members, `particle < partner`), `scale`, `g`, `frac`,
`ordinal` (the rank among the pair's passages of the step) and `tau_valid` (1 when
the passage closes an interval), 39 bytes per row.

**Estimators.** `fsle(result, item, estimator="mean_tau")` gives `λ(δ_k) =
ln(δ_(k+1)/δ_k) / ⟨τ⟩_k` with the mean exit time `⟨τ⟩_k = sum_tau / completed`
from the dense arrays (Aurell et al. 1997; Lacorata et al. 2001), per `scale` and
`by` bin; `estimator="mean_inverse_tau"` gives `ln(δ_(k+1)/δ_k)·⟨1/τ⟩_k` from the
rows (Lumpkin & Elipot 2010; needs `log: true`), with every count taken from the
rows, so its result has the dim `scale` only; exit times of exactly 0 are left out
of the mean and counted in `zero_tau`. Both return `reached`, `completed` and
`censored`, and both average over completed intervals only, so the rate is biased
towards fast separation when `censored` is not small against `completed`.
`relative_dispersion(result, item)` decodes the moments of an item with `moments:
true` into `mean_d`, `mean_d2`, `mean_dx2`, `mean_dy2` and `mean_dxdy` over the
denominator `n`, with `closed` summed over the causes; the rounding term `quantum²/12`
of each mean square is the attribute `rounding_term` and is not subtracted.
`exit_times(result, item)` returns every completed interval of the rows (`job`,
`particle`, `partner`, `scale` = the lower scale of the interval, `tau_s`).
`open_statistics` also adds `mean_d` to the item's Dataset when `moments: true`.

**The pair table.** At every commit the item writes its state as a table with one
row per pair (row dim `pair`, sorted by `(a, b)`): the global indices `a < b` of the
two members, `k` (the next scale), `last_g` and `last_frac` (the step and the fraction of the
last passage; −1 and 0 while there is none), `started` (1 from the pair's release step on), `closed_n` (the
step end of the closure, −1 while open) and `cause` (an index into the `cause`
coordinate, −1 while open). It is read with `res.table(item)` and, like every table,
is censored at the store's last covered step ([§9](reading.md)). A pair the run never released
keeps `started = 0`, `last_g = −1`, `closed_n = −1`.

**`by`, backward runs and refusals.** `by` is optional (default `[]`) and takes
`cohort` and `group`, the common values of the two members; `class` and `weighted`
are refused on this item (a pair has no weight). A backward run counts the
separations in the run's order, which is backward dispersion; the attribute
`time_order` says so. The item attributes `measure` (`"pairs"`), `distance`,
`max_cluster`, `components`, `quantities`, `rounding_term`, `beyond_max` (with
moments), `tau_quantum_s` and `scales_m` (with scales) describe the store. Refused
at load: `pair_separation` without `statistics.pairs`, an item without any of
`separation_bins_km`, `moments` and `scales_km`, `ages_days` without
`separation_bins_km` or `moments` (and the reverse), `tau_bins_days` or `log: true`
without `scales_km`. Refused at start: a periodic window (`numerics.periodic_lon` /
`periodic_lat`) and ages that are not whole steps.

**Diffusion and limits.** With horizontal diffusion the random walk adds separation
at small scales, up to tens of times the length of one random step, which is not
dispersion by the flow; random position errors of drifters affect dispersion
estimates in the same way (Haza et al. 2014). Read the small scales of a diffusive
run with this in mind, and choose the first scale and the first histogram edges
above it.

**Shards, merges and memory.** A shard of a run with `statistics.pairs` must be cut
by `utils/split_seeds.py --keep-pairs`, which moves every cut to a row where no
cluster is open and writes the key `keep_pairs` into the `shards_meta.npz` manifest;
a shard (a seed file with a `# kelp particle_offset` header, `data.particle_offset`
set, or a particle offset other than 0) whose manifest lacks this shard or the key is
refused at start, because a cluster of four or more cut into parts of two would lose
pairs without leaving a single member. `split_seeds.py --keep-pairs` refuses a file
whose clusters are not runs of consecutive rows; `utils/sort_seeds.py --keep-pairs`
sorts every cluster as one unit by its first row and so gathers scattered clusters:
sort first, then split, both with `--keep-pairs`. Merges add the dense arrays,
concatenate the pair tables of shards and jobs (in a `jobs` merge `a`, `b` stay the
indices of their own job, `last_g` and `closed_n` are rebased where ≥ 0) and keep
the last for legs; the rows merge as every row stream does. A `legs` merge compares
the `pairs` record whole; a `shards` or `jobs` merge compares `max_cluster` and
writes a merged record (the pair counts added; for shards the digest of the inputs'
`[particle_offset, particle_count, digest]` triples, for jobs none), as for the
weights ([§8](merging.md)). `compare_statistics` compares `max_cluster`. The memory estimate adds
the pair index (16 bytes per pair, formed at every start), the state (28 bytes per
pair, and its checkpoint copy), the per-step scratch (17 bytes per pair) and the
arrays; the integer headroom counts up to `ceil((max_cluster − 1)/2)` pairs per
particle, and `sum_tau` takes at most `ceil(steps·dt)` seconds per pair and scale.
Each active pair costs two separations per step. **[The measured cost of a
`pair_separation` item (run (t) of `benchmarks/single_node/statistics_cost.py`) is
not yet in this document; it will be added from the cost benchmark.]**

```yaml
statistics:
  pairs: {max_cluster: 2}
  items:
    - name: pair_spreading
      type: pair_separation
      ages_days: [1.0, 2.0, 5.0, 10.0]
      separation_bins_km: [0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0]
      moments: true
      scales_km: [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]
      tau_bins_days: [0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0]
      log: true
```

```python
from kelp.statistics import open_statistics
from kelp.statistics.analysis import fsle, relative_dispersion

res = open_statistics("tracks_stats.zarr")
disp = relative_dispersion(res, "pair_spreading")      # mean_d2 over n, by pair_age
lam = fsle(res, "pair_spreading")                      # fsle_per_s, censored, by scale
lam_rows = fsle(res, "pair_spreading", estimator="mean_inverse_tau")
```
