# In-run statistics: labelled regions (`regions`)

> **Covers:** entries, exits, stays, open stays, the table per particle and the event rows.
> **Index of the guide:** [statistics.md](../statistics.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/statistics/regions.py:Regions`, `src/kelp/statistics/analysis.py:first_stay_survival`.

### 6.6 Labelled regions: the `regions` item

A `regions` item tracks entries, first entries, exits, completed stays, open
stays, an optional per-particle summary table and optional event rows for
labelled regions.

**Regions as labels.** Regions are always defined by a label map
(`labels`, required — from a label file, `boxes`, `polygons`, or `derived` bands, [§5.3](places.md)). Every
`(layer, label)` pair is a distinct region indexed on the `region` dimension as
`region = layer * n_labels + label`, with coordinates `region_layer`,
`region_label` (int32) and `region_name` (text: the label's name when the label
definition carries names, else its decimal integer). Overlapping layers that
share a label value therefore represent distinct regions with independent open
stays.

**Visit rule at step ends.** Occupancy is decided at step ends: a particle is
inside region `L` on a layer when its status is `ALIVE` and its label on that
layer is `L >= 0`. `BEACHED` and `OUTSIDE` particles are in no region. A stay
is a run of consecutive inside step ends; a step that jumps across a region
with both ends outside emits no visit. Periodic fold windows
(`numerics.periodic_lon`, `numerics.periodic_lat`) are refused. The item uses
`window_rule = "event"` so the window of an entry by release at `(r, 0)` (such
as a 23:00 release with daily windows, or a backward run starting at midnight)
is kept even when that window contains no step end.

**The three events of a step and their order.** Let `L0` be the pre-step label
on a layer when the pre-step status (after release activation) is `ALIVE`, else
`−1`, and `L1` the post-hook label when the post-hook status is `ALIVE`, else
`−1`. In global step `g`, events are decided from the step pair alone (never
from carried state) per particle and layer, ordered per particle by
`(layer, frac, exit before entry)`:

| Event | When | Instant `(g, frac)` | Step end `n` | Carries |
|---|---|---|---|---|
| entry by release | `g == release_step` and `L0 >= 0` | `(r, 0.0)` | `n = r` | source `released_inside` |
| exit | `L0 >= 0` and `L1 != L0` | `(g, 1.0)` | `n = g + 1` | cause `left` (post-hook ALIVE), `beached`, `outside` or, with `time.max_age_days`, `expired` (an expired particle is in no region) |
| step-end entry | `L1 >= 0` and `L1 != L0` | `(g, 1.0)` | `n = g + 1` | pre-step label on `source_labels`, `resuspended` (if pre-step BEACHED), or `none` (outside every source label) |

Because an entry by release sits at `frac = 0.0` and an exit at `frac = 1.0`,
a particle released inside a region that leaves it on its release step records
the release entry first and the exit second. A particle that leaves region A
and enters region B in one step records the exit from A before the entry into
B. A resuspension (`BEACHED → ALIVE`) inside a region starts a new stay with
source `resuspended`.

**Sources and causes.** `source_labels` (a label definition name or `{labels:
<name>, layer: k}`; default `{labels: <item labels>, layer: 0}`) specifies a
single label layer — which may live on a different grid than the item's
`labels` — evaluated at the **pre-step** position to classify where an entering
particle came from (for example, upstream gates). On the `source` dimension,
indices `0 … S − 1` are the labels of `source_labels`, followed by the three
special sources `none` (`source_label = -1`), `released_inside` (`-2`) and
`resuspended` (`-3`), with coordinates `source_label` (int32) and `source_name`
(text). On the `cause` dimension, codes are `0` (`left`), `1` (`beached`) and
`2` (`outside`), and in a run with `time.max_age_days` also `3` (`expired`): a
particle inside a region at the end of its last step of motion leaves it with
cause `expired` at the end of the next step. In a run with physics
modules on a C-grid, a particle pushed onto or across land exits with cause
`outside` ([cgrid_modules.md](../cgrid_modules.md) section 3, [beaching.md](../beaching.md) section 7).

**Dense arrays and binning instants.** With `by` drawn from `cohort`, `window`,
`age`, `class` and `group` (all optional; default `[]`), the item writes int64 dense
arrays (plus `*_weight` twins under `weighted: true`):

| Array | Dims | Binned at | Meaning |
|---|---|---|---|
| `entries` | `region, source, <by>` | entry instant `(r, 0)` or `(g, 1)` | every entry |
| `first_entries` | `region, source, <by>` | entry instant | first entry of each particle into each region (present when `first_entries: true`, default) |
| `exits` | `region, cause, <by>` | exit instant `(g, 1)` | every exit |
| `stays` | `region, cause, duration, <by>` | **exit** instant `(g, 1)` | every completed stay, duration `(n_exit − n_entry)·dt` binned by `duration_bins` (present when `duration_bins` is set) |
| `entries_outside`, `first_entries_outside`, `exits_outside`, `stays_outside` | `region` | same instant | events whose window, age, cohort or duration bin is `−1` |

A completed stay is binned at its exit instant because its duration is known
only when it ends; `duration` carries `duration_lo_days` and
`duration_hi_days`.

**Competency window (`first_entry_ages_days`).** Setting
`first_entry_ages_days: [lo, hi]` (with `0 <= lo < hi`, refused when
`first_entries: false`) restricts `first_entries` to entries whose age lies in
`[lo, hi)` days (`lo * 86400 <= age_seconds(g, frac, r, dt) < hi * 86400`),
and only those entries set the particle's visited bit for that region. A
particle that entered before `lo`, left, and re-entered inside `[lo, hi)` is
therefore counted at that re-entry. `first_entry_ages_days` affects only
`first_entries` and the visited bits; it does not change the per-particle table,
whose `first_*` columns always record the particle's true first entry.

**Per-particle table (`per_particle: true`).** Adds nine columns on dims
`(particle, region)` (50 B per particle and region) to the item's end-of-store
table: `first_entry_n` (int64), `first_source` (int32), `first_exit_n` (int64),
`first_cause` (int8), `last_entry_n` (int64), `last_exit_n` (int64),
`steps_inside` (int64), `entries` (int32) and `inside` (int8: 1 while a stay is
open at the table's step). Step, source and cause columns hold `−1` for "none",
and a particle has never entered a region exactly when `entries == 0`.
**One-step note for stays from release:** `steps_inside` counts inside step
ends only (`time inside = steps_inside · dt`), whereas the release instant
`(r, 0)` is not a step end. A stay that began by release and ended at `n_exit`
therefore has duration `(n_exit − r)·dt` — one step longer than its
`steps_inside` count — while the sum of `steps_inside` over all particles equals
the `counts` item on the same labels.

**Open stays and censoring.** Every `regions` item keeps the open stay per
`(particle, layer)` in state (`open_region` int32, `open_entry_n` int64,
`open_source` int32; 16 B per particle and layer, `−1` when no stay is open)
and writes it to the end-of-store table (`res.table(item)`). On open,
`open_statistics` also derives an int64 `open_stays` array on the item Dataset
with dims `(region, cohort)` when `cohort` is in `by` (counting only particles
with `cohort >= 0`) and `(region,)` otherwise. Stays that are still open when
the run ends — and stays terminated by `beached`, `outside` or `expired` — are treated as
right-censored at `last_covered_step + 1` (per job in a jobs-merged store) by
`first_stay_survival` and `stays` ([§9](reading.md)).

**Rows (`log: true`).** Writes one row per entry and per exit to the item's
unnamed stream (subkey `(layer, region)`, 63 B + 8 B per property):
`particle` (int64, global), `layer` (int16), `region` (int32), `g` (int64),
`frac` (float64: `0.0` for entry by release, `1.0` otherwise), `ordinal`
(int32), `kind` (int8: `0` entry, `1` exit), `code` (int32: source or cause),
`lon`, `lat`, `z` (float64: pre-step position for entry by release, post-hook
otherwise), plus any `prop_<name>` columns from `log_properties` (step-start
sample for entry by release, step-end sample otherwise).

**Time inside by origin, exposure and backward runs.** `regions` does not
duplicate a total time-inside array: a `counts` item with `by: [label, cohort]`
and a `release_label` cohort already gives total time inside each region per
origin (and volume or mass per region and origin when weighted), equal to
`Σ steps_inside · dt`, and `connectivity(result, item, kind="time")` ([§9](reading.md)) reads
it directly. Exposure times and return counts require a tracking domain larger
than the region itself and depend on where `OUTSIDE` particles leave the
domain. In a backward run, entry, exit, first and last follow the run's order
of steps, so in physical time an entry is water leaving the region and an exit
is water entering it (recorded in the `entry_sense` and `first_last_order` item
attributes).

```yaml
statistics:
  grids:
    g: {healpix: 128, box: [-40.0, 10.0, 40.0, 70.0]}
  labels:
    basins:
      grid: g
      boxes:
        west: [-40.0, -15.0, 40.0, 70.0]
        east: [-15.0, 10.0, 40.0, 70.0]
  age_bins:
    stay_days: {every_days: 5.0, max_days: 100.0}
  cohorts:
    by: [release_label]
    release_label: {labels: basins}
  items:
    - name: basin_stays
      type: regions
      labels: basins
      source_labels: basins
      by: [cohort]
      duration_bins: stay_days
      first_entries: true
      first_entry_ages_days: [2.0, 60.0]
      per_particle: true
      log: true
```
