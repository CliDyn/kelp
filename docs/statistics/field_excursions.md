# In-run statistics: intervals on one side of a contour (`field_excursions`)

> **Covers:** every interval on one side of a contour by duration and largest offset.
> **Index of the guide:** [statistics.md](../statistics.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/statistics/excursions.py:FieldExcursions`.

### 6.20 Intervals by duration and largest offset passed: the `field_excursions` item

A `field_excursions` item follows a static field on a lon-lat grid across its
`levels`, as `field_events` does ([§6.5](field_events.md); the same level sets, bands, crossings,
starts and ends), and counts every **interval** — the time a particle spends on
one side of a level — in a dense histogram of its duration and of the largest
configured offset it passed, by how it began and how it ended. It answers what
otherwise needs the `values` and `status` streams of every particle and
`kelp.statistics.analysis.excursions` after the run.

```yaml
statistics:
  grids:
    ll25: {lonlat: {lon: [-180.0, 180.0, 0.25], lat: [-80.0, -30.0, 0.25]}}
  fields:
    ssh_mean: {grid: ll25, file: mean_ssh.nc, var: zos}
  items:
    - name: excursions
      type: field_excursions
      field: ssh_mean
      levels: [-1.2, -1.1, -1.0]
      offsets: [0.05, 0.10, 0.20, 0.40]
      duration_edges_days: [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 430]
      by: [level, side, release_side]
```

**Keys.** `field` (required) and `levels` (default `[0.0]`) as for `field_events`;
`offsets` (required): 1 to 64 numbers > 0, strictly increasing, in field units,
the offset bins; `duration_edges_days` (required): 2 to 257 numbers ≥ 0, strictly
increasing, the duration bins `[e_j, e_{j+1})` in days (they need not be uniform,
so nearly logarithmic bins are possible); `by` from `field`, `level`, `side`,
`release_side`, `label`, `depth`, `window`, `cohort`, `age`, `class`, `group`
(default `[]`), with `labels`, `label_per_entry`, `depth_bins`, `window`,
`age_bins` and `weighted` as on `field_events`.

**Intervals.** For each particle, field entry and level, inside a step:

1. **release** (the release step, pre-step ALIVE): with a finite value at the
   release position an interval begins at `(g, 0.0)`, begin `start`;
2. **gap** (a crossing-eligible step from a finite to a value that is not finite):
   the open interval ends at `(g, 0.0)`, end `gap`;
3. **crossings** in travel order: a crossing of the level ends the open interval at
   `(g, frac)`, end `crossing`, and begins a new one there, begin `crossing`, on the
   side the particle moves to; a crossing of `level + s·D_j` moving away from the
   level while an interval is open raises the interval's largest offset passed to
   `j`;
4. **`beached`, `outside`, `expired`** (pre-step ALIVE, post-step BEACHED, OUTSIDE
   or EXPIRED): the open interval ends at `(g, 1.0)` with that end;
5. otherwise **`after_gap`** or **`resuspended`** with a finite value: an interval
   begins at `(g, 1.0)`, begin `start`.

The side of an interval is `above` when `F >= level`, else `below`. Its duration is
`elapsed(begin, end) · dt` with the end instant `(g, frac)` of a crossing or a gap
and `(g + 1, 0.0)` for the ends of rule 4 (an interval closed by an end state
includes the closing step), binned by `searchsorted(edges_s, duration_s, "right")
− 1` with `edges_s = duration_edges_days × 86400`. The offset bin is the largest
offset index passed: 0 when none was passed, else `j` for `D_j`. It counts offsets
**passed**, not reached: an interval that begins at a start beyond `D_j` without
passing `D_j` inside the interval has an offset bin below `j`, and the `begin` dim
tells such intervals apart. These are the rules of
`kelp.statistics.analysis.excursions` on a streamed `field_events` item with the
same offsets, whose `max_offset` is the same largest offset passed.

**Binning keys of an interval**: `field`, `level`; `side` of the interval;
`release_side`, the side of the level at the particle's release position
(recomputed at every start; a value at release that is not finite sends the
particle's intervals to `intervals_outside`); `label` at the interval's **begin**
(from layer `e` with `label_per_entry: true`, else from the one layer of the label
set: a set of several layers without `label_per_entry` is refused); `depth` of the
**end** position; `window` and `age` of the **end** instant; `cohort`, `class` and
`group` of the particle. The excursions of a particle away from where it started
are the cells with `side != release_side`.

**Store.** `intervals` (int64) with the dims of `by` in the listed order, then
`begin` (`crossing`, `start`), `end` (`crossing`, `gap`, `beached`, `outside`, and
`expired` in a run with `time.max_age_days`), `duration` (`n_edges − 1` bins) and
`offset` (`n_offsets + 1` bins); the scalar `intervals_outside` counts an ended
interval with a key outside its bins (a duration outside the edges, a label −1, a
depth, window or age outside its bins, no cohort, a release value that is not
finite); with `weighted: true` the twins `intervals_weight` and
`intervals_outside_weight`. Coordinates: `begin`, `end`, `duration_lo_days`,
`duration_hi_days`, `offset_lo` (`0, D_1, …, D_n`), `offset_hi` (`D_1, …, D_n,
inf`), `side` and `release_side` (`below`, `above`), `field`, `level`,
`level_value` and those of the other `by` keys as on `field_events`. Attributes:
`measure = "intervals by duration and largest offset passed"`, `offsets`,
`duration_edges_days` and `side_convention`
(`"0 = below the level, 1 = at or above"`).

**Open intervals are not counted.** An interval still open at the store's last
covered step is not in the arrays; the item's generation line in the run summary
gives their number (`<name>: open intervals <n>`). Closing every interval inside
the run with `time.max_age_days` ([§4](clock_and_status.md)) leaves none open.

**State, merges and cost.** Per particle: `band` (int16) on `(particle, entry)`,
and on `(particle, entry, level)` `begin_g` (int64), `begin_frac` (float64),
`begin_kind` (int8), `max_pass` (int8) and, with `label` in `by`, `begin_label`
(int32): `2E + 18EK` bytes per particle (`+ 4EK` with labels), twice in the
memory estimate for the checkpoint copy. The state rides the restart as
`restart_stats__<item>__band`, `__begin_g`, ... (a missing one is refused by
name); shards have their own restarts and jobs start fresh. The arrays add in
every merge, aligned by coordinate value; the item has no table and no rows. An
interval adds once, at its end, so the window rule is that of an event item
(look-back 0); one step ends at most two intervals of one entry and level (a
crossing and then a stranding), which is the headroom multiplicity of
`intervals` for each of `field` and `level` not in `by`. The per-step scratch is
`8 E P` bytes for the field values, `E K P` for the release sides with
`release_side`, and the end buffers of one entry, sized by the particles that can
end an interval in the step (at most `52 × 2 K × P` bytes). The item is refused
with `numerics.periodic_lon` or `periodic_lat`, with a field on a HEALPix grid and
with derived labels, as `field_events` is.
