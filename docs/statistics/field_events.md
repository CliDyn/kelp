# In-run statistics: level sets and holds (`field_events`)

> **Covers:** crossings of contours of a static field, minimum durations and offsets, the home rule, the instants and property changes of the events, and the sampled crossing stream.
> **Index of the guide:** [statistics.md](../statistics.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/statistics/field_events.py:FieldEvents`, `src/kelp/statistics/hashing.py:particle_hash`, `src/kelp/statistics/analysis.py:dt_crossings`.

### 6.5 Level sets and holds: the `field_events` item

A `field_events` item tracks crossings of level sets `F(x) = level_k` of a static
scalar field `field` (from `statistics.fields`, **lon-lat grid only**; a HEALPix
field is refused, [§5.6](places.md)), with optional excursion offsets `D` and minimum hold
durations `T`. If the field variable has a leading `field` dimension of size `E`,
the item tracks all `E` entries. At least one of `holds` (in-run hold counts and
optional hold rows) or `stream` (exploratory level-set crossing stream) must be
set.

**Level sets, exact decimal rule and bands.** Given `levels` (1 to 1,024 finite,
strictly increasing values; default `[0.0]`) and all positive offsets `D` from
`holds` and `stream`, the threshold values are formed in exact decimal arithmetic
from the configured numbers — `float(Decimal(repr(level)) + s · Decimal(repr(D)))`
with `s ∈ {−1, +1}`, keeping every level's own float — and deduplicated into a
sorted array `c_0 < … < c_{V−1}` (at most 32,766 distinct values). Forming the
sums in decimal ensures that evenly spaced levels share thresholds cleanly (for
example, 17 levels spaced by 0.1 with offsets 0.05, 0.10 and 0.15 yield 39
distinct values rather than 62 float64 artifacts). The **band** of a finite field
value `F` is `b(F) = searchsorted(c, F, side="right") ∈ [0, V]` (`−1` for NaN),
so `F >= c` lies on the upper side of `c`.

**Crossings of a step.** Eligible particles are those of a line crossing
(pre-step ALIVE, post-hook ALIVE or BEACHED, moved). When both `F0` and `F1` are
finite and `b(F0) ≠ b(F1)`, the step crosses every value strictly between the
bands once in travel order (`b0 … b1 − 1` rising, `b0 − 1 … b1` falling) at
`frac = (c − F0) / (F1 − F0) ∈ [0, 1]`, with position and depth interpolated
linearly along the step segment and instant `(g, frac)`. A crossing of `levels[k]`
is a **level crossing**; a crossing of `levels[k] + s·D` moving away from the
level is a **pass** of offset `D` on side `s`, and moving toward the level is a
**return**. `direction` is `0` when the field rises in **physical** time and `1`
when it falls (flipped in a backward run). Exact ties follow the `F >= c` side
rule: touching `c` from below and returning counts two crossings (net zero),
while touching from above counts none, and a chain cut at the touch changes
nothing. Because `frac` is linear between `F0` and `F1`, two passages of the same
value inside one step cancel unseen.

**Starts, ends and intervals.** For each field entry the item also detects record
starts and ends from the same step pair:

| Kind | When | Instant |
|---|---|---|
| `release` | particle's release step, pre-step ALIVE | `(r, 0)` |
| `gap` | eligible step with `F0` finite and `F1` NaN | `(g, 0)` (last instant with a valid value) |
| `after_gap` | eligible step with `F0` NaN and `F1` finite | `(g, 1)` |
| `resuspended` | pre-step BEACHED, post-hook ALIVE | `(g, 1)` |
| `beached`, `outside` | pre-step ALIVE, post-hook BEACHED or OUTSIDE (moved or not) | `(g, 1)`, after step crossings |
| `expired` (only with `time.max_age_days`) | pre-step ALIVE or BEACHED, post-hook EXPIRED ([§4](clock_and_status.md)) | `(g, 1)`, with the field value at the unchanged position |

For each level, an **interval** is the stay on one side of it: it begins at a
level crossing or at a start (`release`, `after_gap`, `resuspended` — a
`from_start` interval) and ends at the next level crossing or at `gap`, `beached`,
`outside` or, with a maximum age, `expired`.

**Holds decided in the run.** Each entry of `holds` (1 to 16 entries) specifies
`{offset: D ≥ 0, days: T ≥ 0, hold: side | offset | home, candidate: first | any, log:
true | false}` (defaults `hold: side`, `candidate: first`, `log: true`; `hold: home`
is `hold: side` with a filter on the confirmed events, see "The home rule" below). Elapsed
time between a pass `(g_p, frac_p)` and instant `(g, f)` is evaluated in float64
steps as `float(g − g_p) + (f − frac_p)` (with the end of step `g` written as
`(g + 1, 0.0)`) and compared with `T_steps = T · 86400 / dt` by `>=`:

| Event at instant `t` | Effect for each hold `h` |
|---|---|
| pass of offset `D_h` (`D_h = 0`: the level crossing itself) | in a `from_start` interval: adds 1 to `from_start` (once per interval); otherwise, if the interval has no decided or pending pass of `h`, this pass becomes the candidate — confirmed immediately if `T = 0`, else placed in the pending buffer |
| return through offset `D_h` | for `hold: offset` with a pending pass at `t_p`: confirmed if `t − t_p ≥ T`, else `failed`; under `candidate: any` a failed pass frees the interval for the next pass |
| crossing of the level | ends the interval: every pending pass of that level is confirmed if `t − t_p ≥ T`, else `failed`; the level's done bits are cleared (then the first row runs for any `D_h = 0` hold) |
| step end `(g + 1, 0.0)` | every pending pass with `(g + 1 − g_p) − frac_p ≥ T_steps` is confirmed (scanned at every step for every pending record, whether or not the particle moved) |
| `gap`, `beached`, `outside` at `t` | every pending pass of the entry is confirmed if `t − t_p ≥ T`, else `unresolved` with that cause |
| `expired` at `t` (ALIVE → EXPIRED) | as `beached`: every pending pass of the particle is confirmed if `t − t_p ≥ T`, else `unresolved` with cause `expired`; a BEACHED → EXPIRED particle has no pending pass left (its passes closed when it stranded) |

Inside one step, events for a particle and field entry run in the order:
(1) `release` at `(r, 0)`, (2) `gap` at `(g, 0)`, (3) crossings in travel order
(at equal `frac`, by value index in travel order; level crossing decides pending
passes, clears done bits, widens band range, then acts as a `D = 0` pass),
(4) step-end scan, (5) `beached`/`outside`, (6) `after_gap`/`resuspended` at
`(g, 1)`. Every interval produces at most one confirmed event per hold. Every
outcome (`count`, `failed`, `unresolved`, `from_start`) is binned **at the pass**
— the pass instant's window and age bin, the pass position's depth bin and label,
the level, the physical direction of the pass crossing, and the particle's cohort.

**`label_per_entry: true`.** When a multi-entry field (`E` entries) is paired
with a multi-layer label map that has exactly `E` layers (for example, overlapping
corridor segments per contour), setting `label_per_entry: true` (default `false`)
reads the label of each event of entry `k` from layer `k` alone and omits the
`layer` dimension from the dense arrays (`*_outside` then counts events with label
`−1` in their own entry's layer). A mismatch between the number of field entries
and label layers is refused at start and in `kelp info`.

**Dense arrays.** With `holds` configured, the item writes int64 arrays `count`
(confirmed), `failed`, `unresolved` (trailing dim `cause` = `["gap", "beached",
"outside"]`, with `"expired"` appended in a run with `time.max_age_days`) and `from_start` over the `by` dims (`hold`, `field`, `level`,
`direction`, `depth`, `label`, `window`, `cohort`, `age`, `class`, `group`), plus one outside array
per outcome (`count_outside`, `failed_outside`, `unresolved_outside`,
`from_start_outside`) so each outcome balances on its own. With `weighted: true`,
the weighted twins are `weight`, `failed_weight`, `unresolved_weight`,
`from_start_weight` and `*_outside_weight`. Coordinates include `value`, `level`,
`level_value`, `field`, the pair table (`pair_value`, `pair_level`, `pair_sign`,
`pair_offset`), `hold`, `hold_offset`, `hold_days`, `hold_kind`, `hold_candidate`,
`hold_log` and `cause`. An item with more than one hold must list `hold` in
`by` (and in `change_sums.by`): every interval can confirm one event per hold, so
without the `hold` dim the arrays would add the counts of all holds; the parser
refuses it (naming the item and the number of holds), while one hold needs no
`hold` key. Levels and field entries left out of `by` are summed by design: each
counts its own crossings.

**Pending passes, censoring and window look-back.** Any pass whose hold has not
yet elapsed at the store's last covered step stays in the end-of-store `pending`
table (`res.table(item)`), sorted by `(particle, field, level, hold)` with global
`particle` indices and `last_covered_step`. Those passes are right-censored at
the store end, so the last `T` days of a store are not final until followed by
another leg or read together with `pending`. Because a pass from up to `T` days
before a leg started can be confirmed inside that leg, `field_events` resolves
its windows with a look-back of `L = ceil(max T_steps)` steps (`max(0, g_first − L)`
through `g_last`) so legs add cleanly by window key.

**Sizing `pending_capacity`, the capacity stop and resume.** The pending buffer
is a fixed-capacity slot pool of `C = ceil(pending_capacity × P)` records (zero
when every hold has `days: 0`; default `pending_capacity: 1.0`). One particle can
hold several pending passes at the same time across different levels and offsets:
for example, on the cost benchmark with 17 levels × 3 offsets and a 1-day hold,
step 7 required 1.17 pending records per particle, so the default `1.0` stopped
the run and the benchmark uses `pending_capacity: 4.0`. Size `pending_capacity`
above the peak simultaneous pending passes per particle you expect (the absolute
upper bound is `E × levels × number of holds with T > 0`; a short probe run shows
the actual `pending_high_water` in the item attributes and summary). If a step
would exceed `C`, the run stops cleanly at that step with a message naming the
item, `pending_capacity` and the record count needed. The previous complete
generation and its standalone restart remain intact, and because
`pending_capacity` is excluded from the compatibility record, you can raise
`pending_capacity` in the YAML and resume from that restart without losing any
work.

**Row streams (`holds`, `values`, `status`).**

- `log: true` writes the named stream `holds` (subkey `(field, level, hold)`,
  step columns `g` and `at_g`): one row per confirmed or unresolved pass of each
  hold with `log: true` — `particle`, `field`, `level`, `hold`, `g`, `frac` (the
  pass), `ordinal` (rank among the particle's candidate passes of step `g` by
  field, travel order, level and hold; gaps are normal because failed and
  unlogged passes still claim ordinals), `direction`, `kind` (0 = confirmed,
  1 = unresolved gap, 2 = beached, 3 = outside, and 4 = expired in a run with
  `time.max_age_days`), `at_g`, `at_frac` (decision
  instant), `lon`, `lat`, `z`, plus any `prop_*` columns (75 B + 8 B per
  property). With `log_instants` the rows carry the instants of the hold
  (below; 147 B + 24 B per property), and with a `hold: home` hold the column
  `home_change` follows last (1 B). Set `log: false` on `days: 0` sensitivity holds: they typically
  confirm several times more events than multi-day holds and inflate disk volume.
- `stream: true` or `stream: {offsets: [...], sample: p, seed: s}` writes two
  exploratory named streams with no per-particle hold state (subkey `(field,)`):
  - `values`: every crossing of a distinct level-set value (`particle`, `field`,
    `value`, `g`, `frac`, `ordinal`, `direction`, `lon`, `lat`, `z`, `prop_*`);
  - `status`: every start and end (`particle`, `field`, `g`, `frac`, `ordinal`,
    `kind`, `reason`, `value`, `lon`, `lat`, `z`, `prop_*`); `kind` indexes the
    item attribute `status_kinds`, which ends with `expired` (kind 6) in a run
    with `time.max_age_days`.
  When `0 < sample < 1` (requiring `seed`), particles are chosen deterministically
  by a 64-bit `splitmix64` hash of `(purpose, seed, statistics.job, global_id)`
  against the exact unsigned 64-bit threshold `int(Fraction(sample) · 2⁶⁴)`,
  independent of shards, legs and thread count. Because an unsubsampled stream on
  millions of particles and many levels can produce hundreds of millions of rows,
  use `sample` (e.g. `0.02`) while exploring `D`, `T` or the hold rule, then
  analyse with `kelp.statistics.analysis.dt_crossings` ([§9](reading.md)).

**Choosing between lines, in-run holds and the stream.**

| | `crossings` with offset polylines | `field_events` with `holds` | `field_events` with `stream` |
|---|---|---|---|
| What the run writes | every crossing of every line as a row | exact integer counts of configured `(D, T)` holds; optional row per confirmed/unresolved event | every crossing of every distinct level-set value (`values`) and every start/end (`status`) |
| When `(D, T)` is chosen | after the run, for the drawn polylines | before the run (the `holds` list) | after the run, for the streamed offsets |
| Per-step work | step segment against nearby line pieces; grows with line density | one bilinear lookup per particle-step; second lookup only when band changes; pending scan | same field lookups as `holds`, no pending scan |
| State memory | none (rows only; `per_particle` scales as `58 B × P × lines`) | compact band/done state + pending buffer (`pending_capacity`) and its checkpoint copy | none |
| Typical row volume | similar to an unsubsampled stream | much smaller (only confirmed/unresolved holds with `log: true`; keep `log: false` on `days: 0`) | large without subsampling (hundreds of millions of rows on multi-million-particle runs) |
| Use when | few contours, open sections with free ends, or a hand-traced polyline is the geometric authority | production runs once `(D, T)` and the hold rule are chosen | exploratory runs on a hash subsample (`stream: {sample: p, seed: s}`) to test `(D, T)` and hold rules |

For the same `(D, T)`, `holds` and `dt_crossings` on `stream` produce identical
events; `crossings` agrees with them on a planar field whose level sets match the
polylines and differs on curved contours by the difference between the traced
polyline and the bilinear field. In a backward run directions remain physical
while interval order and holds follow the run's order of steps.

```yaml
statistics:
  variables: [thetao, so]
  grids:
    ll25: {lonlat: {lon: [-180.0, 180.0, 0.25], lat: [-80.0, -30.0, 0.25]}}
  windows:
    day: {every: 1D}
  fields:
    ssh_mean: {grid: ll25, file: mean_ssh.nc, var: zos}
  items:
    - name: fronts
      type: field_events
      field: ssh_mean
      levels: [-1.2, -1.1, -1.0]
      holds:
        - {offset: 0.10, days: 7.0, hold: side, candidate: first, log: true}
        - {offset: 0.10, days: 0.0, log: false}
      by: [hold, level, direction, window]
      window: day
      pending_capacity: 4.0
      log: true
      log_properties: [thetao, so]
      stream: {sample: 0.02, seed: 7}
```

**The instants of a hold row (`log_instants: true`).** Every confirmed or
unresolved row of a hold has a **level crossing**: the crossing of `levels[k]` that
began the interval the pass belongs to (for `offset: 0` the crossing is the pass
itself; under `candidate: any` the last crossing of the level before the pass, the
same for every candidate of the interval). With `log_instants: true` the `holds`
rows carry that crossing, the position at the decision and the largest offset
reached on the way. After the existing columns and the `prop_<p>` columns follow,
in this order:

| Column | dtype | Meaning |
|---|---|---|
| `x_g`, `x_frac` | int64, float64 | the instant `(g, frac)` of the level crossing |
| `x_lon`, `x_lat`, `x_z` | float64 | the position there (the step segment at `x_frac`) |
| `at_lon`, `at_lat`, `at_z` | float64 | the position at the decision instant `(at_g, at_frac)` |
| `max_offset` | float64, field units | the largest `\|F − level\|` from the crossing to the decision |
| `x_prop_<p>` | float64 | each `log_properties` name at the level crossing |
| `at_prop_<p>` | float64 | each `log_properties` name at the decision instant |

Positions and properties at an instant `(g, f)` come from the step's two ends, as
every property of a row ([§6.3](quantities_and_sums.md)), so two columns that name the same instant are equal
bit for bit: for a hold with `offset: 0` the `x_*` columns equal the pass columns
(`x_g == g`, `x_lon == lon`, `x_prop_<p> == prop_<p>`, ...); for a hold with
`days: 0` the `at_*` columns equal them; a decision at a level crossing has `at_*`
equal to the `x_*` of the next interval's rows. The decision instant is:

| Decision | `(at_g, at_frac)` | samples and position |
|---|---|---|
| at a level crossing, or a return through `D` (`hold: offset`) | the crossing or return `(g, frac)` | the step's two ends at `frac` |
| immediate (`days: 0`) | the pass | the pass's own values |
| step-end scan | `(g, 1.0)` | the step end |
| gap closure | `(g, 0.0)` | the step start |
| `beached`, `outside`, `expired` closure | `(g, 1.0)` | the step end |

`max_offset` is the largest `|F − level|` over the linear path of `F` from the
level crossing (where it is 0) to the decision: the step-end values of the
particle's crossing-eligible steps after the crossing, and the value at the
decision itself — 0 for a decision at a level crossing, `D` for a pass of a
`days: 0` hold or a return through `D`. So `max_offset >= D` for every confirmed row
of a hold with offset `D`. An `outside` closure reports the largest value up to the
step start (the field is not evaluated outside the domain), and an `expired`
closure the value before the expiry step (the particle does not move in it).

`x_g` is a step column of the stream, rebased like `g` and `at_g` in a `jobs`
merge. The end-of-store `pending` table gains, after its columns and `prop_<p>`,
the columns `x_g`, `x_frac`, `x_lon`, `x_lat`, `x_z`, `max_offset` (the value at
the last covered step end) and `x_prop_<p>` of each pending pass, so a pass
censored at the store end keeps its crossing; a `jobs` merge rebases `x_g` where it
is ≥ 0. The key needs `log: true` and at least one hold with `log: true`
(`log_instants needs log: true and a logged hold`).

**The interval state.** `log_instants` and `change_sums` share one per-particle
state on `(particle, entry, level)`: `x_g` (int64), `x_frac`, `x_lon`, `x_lat`,
`x_z`, the running maximum `x_ext` (float64) and one float64 `x_prop_<p>` per
property, `(48 + 8 n)` bytes per entry and level with `n` properties (1088 bytes
per particle for 17 entries, one level and two properties), counted twice in the
memory estimate for the checkpoint copy. The state is reset at every start
(`release`, `after_gap`, `resuspended`) and every end (`gap`, `beached`,
`outside`, `expired`), rides the restart as `restart_stats__<item>__x_g`, ...,
`__x_prop_<p>` (a restart without one of them is refused by name) and survives
legs; shards have their own restarts and jobs start fresh, so the three merges
give the rows and tables of the uncut run.

**Sums of the property changes (`change_sums`).** `change_sums: true` or
`change_sums: {by: [...], products: [[a, b], ...]}` sums, for every confirmed event
that adds to `count`, the change of each property from the level crossing of its
interval to its decision. The properties are the item's `log_properties` and, in a
3-D run, `z`. `by` (default: the item's `by`) is a subset of the item's `by`;
`products` are pairs of property names (`z` allowed), each pair once in either
order, by default the square of every property. For each property `p` with quantum
`q`:

```
dI_p = rint(x_dec / q) − rint(x_cross / q)
```

with `x_cross` the value at the level crossing (`x_prop_<p>`, `x_z`) and `x_dec` the
value at the decision instant (`at_prop_<p>`, `at_z`). Both rounded values are
exact integers below 2⁵³, so the change is exact and telescopes along a track.
Validity is matched across the item's properties, as in `sums`: an end of any
property that is not finite makes the event `change_invalid` (and invalid wins:
such an event is never refused); else a change above the bound of `change_<p>`, or
an end with `|rint(x / q)| >= 2⁵³`, stops the run under `beyond_max: refuse`
(naming the item, the property, the particle and the step) or adds to
`change_beyond` under `count`; else the event adds 1 to `change_n`, `dI_p` to
`change_sum_<p>` and `dI_a · dI_b` to `change_sum_<a>__<b>`. Each event is binned
at its pass by the keys of `change_sums.by`; one with a key outside its bins adds
to `change_outside`.

The arrays are int64: `change_n`, `change_invalid`, `change_beyond`,
`change_sum_<p>`, `change_sum_<a>__<b>`, with the dims `count` has for a `by` equal
to `change_sums.by` (with `label` and without `label_per_entry` the `layer` dim
stands before `label`), and `change_outside` with the dims `count_outside` has for
`change_sums.by` (`(layer,)` when `label` is in `change_sums.by` without
`label_per_entry`, else scalar);
with `weighted: true` the twins `change_n_weight`, `change_invalid_weight`,
`change_beyond_weight`, `change_outside_weight` and the weighted sums
`change_wsum_<p>`, `change_wsum_<a>__<b>`. The item attributes
`change_quantities` (per property its quantum, the `max` of `change_<p>` and the
units) and `change_products` let `open_statistics` decode `change_mean_<p>`
(`change_sum_<p> · q_p / change_n`), `change_moment_<a>__<b>` and
`change_cov_<a>__<b>` (NaN where `change_n` is 0), and with weights
`change_wmean_<p>`, `change_wmoment_<a>__<b>`, `change_wcov_<a>__<b>` over the raw
`change_n_weight`. With `change_sums.by` equal to the item's `by`,
`change_n + change_invalid + change_beyond == count` in every bin; in every case,
per layer, the sum of the three plus `change_outside` is the number of confirmed
events that add to `count`.

The bound of a change is `statistics.quantities.change_<p>: {max: m}` (`max`
only; the quantum is that of `p`), by default twice the `max` of `p`. Each array
is checked for headroom on its own ([§11](memory_and_cost.md)): a sum by the `i_max` of `change_p`, a
product by the product of the two, with the multiplicity of `count` over
`change_sums.by` and the window or age step bound when those keys are in it; a
refusal names a coarser quantum that passes. A bound close to the largest change
an event can make keeps `i_max` small: a theta quantum of 0.01 with
`change_thetao: {max: 46}` gives `i_max` 4600 and a square term of about
2.1 × 10⁷.

The decision samples are taken for every confirmed event of every hold, also of a
hold with `log: false` and of an item without `log` or `stream`, so
`log_properties` is accepted with `change_sums` alone. Refused: `change_sums`
without `holds`, a property that is not a quantity with `quantum` and `max`, a
`change_sums.by` key that is not in the item's `by`, and in a 2-D run an item
without `log_properties` (no property to sum) or `z` in `products`.

**The home rule (`hold: home`).** A `hold: home` hold decides its events as
`hold: side` does (candidates, pending passes, `failed`, `unresolved`,
`from_start` are those of `hold: side`), and then counts a confirmed event only
when it changes the side the particle calls **home**. `home` is kept per particle,
entry, level and home hold: it is set at the first start with a finite field value
(the release, else the first `after_gap` or `resuspended`) to the side of that
value, and is never reset — not at gaps, strandings or resuspensions. A confirmed
event whose interval lies on the side other than `home` is **kept**: it adds to
`count` (and to the change sums) and sets `home` to that side. A confirmed event on
the home side is **returned**: it adds to `returned` (dims of `count`) or
`returned_outside`, with the weight twins `returned_weight` and
`returned_outside_weight`. Unresolved events never change `home`. The events of one
step are filtered in the order the step makes them: gap closures, the crossings
of the step, the step-end scan, then the `beached`, `outside` and `expired` closures.
These four arrays exist only when the item has a home hold (the entries of other
holds stay 0); the `hold_kind` coordinate reads `home`. `candidate: any` is refused
with `hold: home`.

A home hold and a side hold with the same `offset` and `days` may stand side by
side; then, per bin, `count(home) + returned(home) == count(side)`, and `failed`,
`unresolved` and `from_start` of the two are equal. When the item has a home hold
and the `holds` stream, its rows carry `home_change` (int8, the last column): for
rows of a home hold 1 for a kept event and 0 for a returned or an unresolved one,
−1 for rows of the other holds. A home hold with `log: true` thus logs every
confirmed decision of the side rule: all its confirmed rows are the side
definition, those with `home_change == 1` the home definition. The column is
written also when the home hold itself has `log: false` (it is then −1 in every
row). The state `home` (int8, 1 byte per entry, level and home hold) rides the
restart as `restart_stats__<item>__home`.

```yaml
statistics:
  variables: [thetao, so]
  derived:
    sigma2: {formula: sigma2_teos10, theta: thetao, salinity: so}
  quantities:
    thetao:        {quantum: 0.01, max: 40.0}
    so:            {quantum: 0.001, max: 45.0}
    sigma2:        {quantum: 1.0e-5, max: 50.0}
    change_thetao: {max: 20.0}
    change_so:     {max: 3.0}
    change_sigma2: {max: 0.5}
  grids:
    ll25: {lonlat: {lon: [-180.0, 180.0, 0.25], lat: [-80.0, -30.0, 0.25]}}
  fields:
    ssh_mean: {grid: ll25, file: mean_ssh.nc, var: zos}
  items:
    - name: fronts
      type: field_events
      field: ssh_mean
      levels: [-1.2, -1.1, -1.0]
      holds:
        - {offset: 0.10, days: 7.0, hold: side, log: false}   # the dense twin of the home hold
        - {offset: 0.10, days: 7.0, hold: home, log: true}    # its rows give both definitions
      by: [hold, level, direction]
      pending_capacity: 4.0
      log: true
      log_properties: [thetao, so, sigma2]
      log_instants: true
      change_sums:
        products: [[thetao, thetao], [so, so], [sigma2, sigma2], [thetao, so]]
```
