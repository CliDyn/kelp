# In-run statistics: particles at given ages (`snapshots`)

> **Covers:** counts at given ages, their denominators, positions per particle, and seeds on a lattice.
> **Index of the guide:** [statistics.md](../statistics.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/statistics/items.py:Snapshots`, `src/kelp/statistics/analysis.py:positions_at_age`, `src/kelp/statistics/analysis.py:connectivity`, `src/kelp/statistics/analysis.py:ftle`.

### 6.1 Particles at given ages: the `snapshots` item

Endpoint maps, maps at a fixed time after the release and connectivity at a
fixed age are exact only when each particle is counted once, at the step at which
its age reaches the chosen age. A `snapshots` item does this for a list of ages
`ages_days` (1 to 256 ages, strictly increasing). Each age must be a whole number
of steps, `n_k = ages_days[k] · 86400 / dt` (to 1e-9 relative, the rule of the age
bins), and the steps strictly increasing, `1 ≤ n_0 < n_1 < …`; otherwise the run
is refused at start, with the nearest whole-step ages in the message, or with the
two ages that fall on the same step. The item attribute `snapshot_steps` holds the
resolved `n_k`.

**The event.** With `r = max(release step, 0)`, a particle is counted for age `k`
at the end of the global step `g` with `g − r + 1 = n_k`: its age at that step end,
`(g − r + 1)·dt`, is the age `ages_days[k]`. Each particle meets each age at most
once in a run, so the item keeps no per-particle state, writes nothing into the
restart, and legs, shards and jobs add exactly. Backward runs count the ages in the
run's direction, like the age bins ([§3](clock_and_status.md)).

**Where a particle is counted**, by its status after the beaching hook at that
step end:

- with `cohort` in `by`, a particle without a cohort (cohort −1: its release point
  outside the `release_label` labels or the `release_depth` edges) adds 1 to
  `no_cohort`, whatever its status;
- otherwise a particle whose status is in the item's `status` set (`ALIVE` by
  default; `ALIVE` and `BEACHED` with `status: alive_and_beached`; or a list of
  status names that always includes `alive`, [§4](clock_and_status.md))
  adds 1 to `count` at its post-step position, by the `by` keys; when one of those
  keys has no bin (outside the grid, no label, beyond the depth bins) it adds 1 to
  `outside` instead;
- otherwise it adds 1 to `ended`, by the `end_state` dim: `beached` (a BEACHED
  particle; always 0 when `beached` is in the `status` set), `outside` (OUTSIDE
  status, including particles frozen at release because their release point was
  outside the mesh), `expired` in a run with `time.max_age_days` (EXPIRED
  status; always 0 when `expired` is in the `status` set), and then, in code
  order, every declared module status (`surfaced`, `settled`, `retired`) that
  the item's `status` set does not name.

The state counted is the one at the age: a particle beached at the age and
resuspended later stays in `beached` for that age. With a maximum age of `N`
steps a particle is still ALIVE at age `N`, the end of its last step of motion,
and is counted there at its position; it is in `ended` (`expired`) at every
listed age above `N` that it reaches within the run, so the row sum below keeps
every particle that reached the age.

**Arrays.** `count` has the `by` dims (a label item `layer, label`, as for
`counts`) and `snapshot_age` last; `outside` has the dims `(snapshot_age[, cohort][,
group][, class][, layer])`; `ended` `(snapshot_age[, cohort][, group][, class],
end_state)`, in this order whatever the order of the keys in `by`;
`no_cohort` `(snapshot_age,)`, present only when `cohort` is a `by` key. The
coordinates are `ages_days` on `snapshot_age` and `end_state` = `["beached",
"outside"]`, followed by `"expired"` in a run with `time.max_age_days`, followed
by every declared module status not in the item's `status` set in code order
(`surfaced`, `settled`, `retired`). With `per_particle: true`, the item
attribute `position_states` lists `not_reached`, `alive`, `beached`, `outside`,
then `expired` (with `time.max_age_days`), then every declared module status in
code order (§6.11). The `by` keys are `cell`, `label`, `depth`,
`window`, `cohort`, `class` and `group`; `depth` needs a 3-D run, and a `window` is the
window of the step end. The keys `age`, `age_bins`, `every_steps` and
`min_follow_up_days` are refused on this item: its ages are its own dim.

**Row sum and censoring.** For every age `k`, cohort `c`, group `g` and class (when
present, and per layer for a label item), `count` summed over its other dims plus `outside` plus
`ended` summed over `end_state` is the number of particles of that cohort and
group that reached age `k` within the run, whatever their status (including
declared module statuses); summed over cohorts and groups plus
`no_cohort` it is every particle that reached age `k`. Particles released too late
to reach the age before the run ends are not in any of them (they are
right-censored: their fate at that age is unknown). A fraction at age `k`
therefore divides by this row sum, never by the number released:

```python
ds = res.items["where_after"]                      # a snapshots item by [cell, cohort]
reached = ds["count"].sum("cell") + ds["outside"] + ds["ended"].sum("end_state")
fraction = ds["count"] / reached                   # (cell, cohort, snapshot_age)
```

**Connectivity at an age.** A `snapshots` item with `by: [cohort, label]`, the
cohorts keyed by `release_label` (the sources) and `labels` naming the
destinations, is the connectivity matrix at each age (Mitarai et al. 2009; Froyland
et al. 2014):

```yaml
statistics:
  grids:
    g: {healpix: 128, box: [-40.0, 0.0, 50.0, 70.0]}
  labels:
    sources:
      grid: g
      boxes:
        shelf: [-20.0, 0.0, 50.0, 60.0]
        basin: [-40.0, -20.0, 50.0, 60.0]
    destinations:
      grid: g
      boxes:
        north: [-40.0, 0.0, 60.0, 70.0]
        south: [-40.0, 0.0, 50.0, 60.0]
  cohorts:
    by: [release_label]
    release_label: {labels: sources}
  items:
    - name: connectivity
      type: snapshots
      by: [cohort, label]
      labels: destinations
      ages_days: [30.0, 90.0, 180.0]
```

`count` then has the dims `(cohort, layer, label, snapshot_age)`. The row of source
`c` at age `k` is `count[c, :, :, k]` divided by its row sum; `outside` (no
destination label) and `ended` (beached, left the domain) are the absorbing
columns of the matrix, and `no_cohort` holds the particles released outside every
source:

```python
ds = res.items["connectivity"]
reached = ds["count"].sum("label") + ds["outside"] + ds["ended"].sum("end_state")
matrix = ds["count"] / reached                     # source c -> destination j at age k
```

A matrix whose sources and destinations are chosen only after the run needs the
position of every particle at the age: `per_particle: true` and the helper
`connectivity(..., kind="at_age", age_days=..., sources=..., destinations=...)`
(§6.11, [§9](reading.md)).

### 6.11 Positions at ages and the seed lattice

With `per_particle: true` a `snapshots` item (§6.1) also keeps where each particle
was at each of its ages: a table with the dims `(particle, snapshot_age)` holding the
geographic `lon` and `lat`, the depth `z` in 3-D runs (float64) and `state` (int8:
0 `not_reached`, 1 `alive`, 2 `beached`, 3 `outside`, then `expired` in a run
with `time.max_age_days`, then every declared module status `surfaced`, `settled`,
`retired` in code order; item attribute `position_states`). The code of a state
is its position in `position_states` — for example, `surfaced` is 4 without
`time.max_age_days` and 5 with it — so read codes by name from `position_states`, or
from `flag_values` and `flag_meanings` on the column ([§6.12](per_particle.md)).
It is written at the item's own event: at the end of the global
step `g` with `g − r + 1 = n_k`, every particle that reaches the age gets its
post-step position and its status after the beaching hook, whatever that status and
whether or not it has a cohort. A stranded particle keeps the position at which it
stranded, a particle that left the domain the position at which it was kept, and a
particle that does not reach the age within the run keeps `state = 0` and NaN
positions (the censoring of §6.1, written per particle).

With such an item every generation also writes the **release columns** into the
`_set` table: `release_lon`, `release_lat`, `release_z` (float64, geographic; in a
2-D run the depth column of the seed file) and `release_n` (int64, the release step).
They are not restart state: every leg forms them again from the release positions of
the particle state, which every restart carries, so a resumed leg writes the columns
of the uncut run. The positions table is restart state
(`restart_stats__<item>__pos_lon`, `pos_lat`, `pos_z`, `pos_state`; a restart
without one of them is refused) and costs 25 bytes per particle and age (17 in 2-D)
plus the checkpoint copy. Merges keep the last leg's table and concatenate the tables
of shards and jobs.

Three helpers read the table after the run ([§9](reading.md)): `positions_at_age` gives the
positions and state of every particle at one listed age, row for row with the release
columns; `connectivity(..., kind="at_age", age_days=..., sources=..., destinations=...)`
forms a connectivity matrix for sources and destinations chosen after the run; and
`ftle` gives the finite-time Lyapunov exponent on the seed lattice.

**The seed lattice.** The FTLE needs to know which particles were released next to
each other. `statistics.seed_grid: {shape: [rows, columns]}` or `{shape: [levels,
rows, columns]}` declares that the rows of the seed file form such a lattice in C
order (columns fastest, then rows, then levels), with `rows, columns ≥ 2` and
`levels ≥ 1`; a single integer is refused, because a line of seeds has no gradient
across it. The pulses of a pulsed release follow one another, as the release lays
them out. Before any output, and in `kelp info`, the product of the shape times
`time.n_pulses` must equal the number of particles of the whole run; a shard knows
the whole run only from the `shards_meta.npz` manifest beside its seed file and is
refused without it. The shape is written as the root attribute `seed_grid`, and the
summary prints `seed lattice: R x C per pulse`. The lattice may be turned against the
parallels and its spacing need not be uniform: only the neighbourhood is used. A seed
file sorted with `utils/sort_seeds.py` is no longer in lattice order: declare the
lattice only for a seed file in its original order.

**The FTLE.** At every node and along each of the two lattice directions, `ftle`
differences the two neighbours (central difference), or the node and its one usable
neighbour (one-sided, at the lattice edge and beside a missing neighbour). A node
whose own particle is not `ALIVE` at the age (`state == 1`, which is `alive` in
every `position_states` list; `expired`, `surfaced`, `settled` and `retired` are
all treated as invalid regardless of the item's `status` set) is NaN, a particle
not `ALIVE` at the age is no usable neighbour, and a direction without a usable
pair gives NaN. Each difference
is a tangent-plane vector in metres at the mean latitude of its two points (the rule
of the path length), formed for the release positions (`X_a`, `X_b`) and for the
positions at the age (`x_a`, `x_b`). With the columns of the 2 × 2 matrices along the
lattice directions,

```
F = [x_a x_b] · [X_a X_b]⁻¹,   C = Fᵀ F,   λ_max = largest eigenvalue of C,
FTLE = ln(√λ_max) / |τ|   (s⁻¹),   τ = age · 86400 s.
```

A node where `[X_a X_b]` is singular, where `λ_max ≤ 0` or where a term is not finite
is NaN, without an exception. A backward run gives the backward exponent. The helper
needs the whole lattice: a store of one job must hold the run's full particle range
(merge the shards first), and a jobs-merged store needs `job=`. FTLE ridges mark
regions of strong stretching over the chosen time; they indicate attracting
(backward) or repelling (forward) material lines but do not identify them rigorously
(Haller 2015), and the field depends on the lattice spacing and on the integration
time. `ftle_from_positions` applies the same rule to arrays given directly.
