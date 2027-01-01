# In-run statistics: fate, path and budget of the particles

> **Covers:** the budget by status, path records per particle (`along_path`), the end record, and recipes for where particles settled and the fate of each release.
> **Index of the guide:** [statistics.md](../statistics.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/statistics/budget.py:Budget`, `src/kelp/statistics/budget.py:budget_statuses`, `src/kelp/statistics/along_path.py:AlongPath`, `src/kelp/statistics/records.py:SetRecords`, `src/kelp/statistics/records.py:end_status_labels`.

### 6.9 The particle budget by status: the `budget` item

A `budget` item counts every particle of the run at every sampled step end by its
status after the beaching hook: not released, alive, beached or outside, in a
run with `time.max_age_days` also expired, and in a run whose modules declare
`surfaced`, `settled` or `retired` also those declared statuses. It answers
how many particles (or, with weights, how much mass) are still drifting, stranded or
lost through an open boundary (or pushed onto or across land in a run with
physics modules on a C-grid, [cgrid_modules.md](../cgrid_modules.md) section 3) in each window, without the trajectories. It is
written like every other dense item: `by` lists `window`, which is required, and any
of `cohort`, `class` and `group`; the item key `window` names the window definition:

```yaml
statistics:
  windows:
    month: {every: 1M}
  cohorts:
    by: [release_time]
  items:
    - name: fates
      type: budget
      by: [window, cohort]
      window: month
```

It samples like a `counts` item, at every step end or with `every_steps` and
`every_steps_origin` on the same sampling grid ([§3](clock_and_status.md)), but it has no
`min_follow_up_days`: it counts every particle, released or not, so a cutoff by age
has no meaning there.

**Arrays.** `count` has the `by` dims in their listed order and the dim `status`
last, with the coordinate `status` = `not_released`, `alive`, `beached`, `outside`,
followed by `expired` in a run with `time.max_age_days`, followed by each module
status the run's modules declare (`surfaced`, `settled`, `retired`) in code order.
One sampled step end is routed in this order: when the step end lies in no window of
the item (before the origin of a fixed window), all `P` particles add to the scalar
`outside` and nothing else happens; otherwise, with `cohort` in `by`, a particle
without a cohort adds to `no_cohort` `(window, status)`; every other particle adds to
`count`.

**The row-sum identity.** With every status the run can hold on the `status` axis,
for every window `w`, `count` summed over `status` and its
other `by` dims, plus `no_cohort` summed over `status`, is `P` times
`steps_in_window` (the sampled step ends of the window that the store covers, [§9](reading.md));
over the whole run `count`, `no_cohort` and `outside` together are `P` times the
sampled step ends. A share is therefore `count / count.sum("status")` per window, and
a weighted item (`weighted: true`) adds `q_p` to the twins `weight`,
`no_cohort_weight` and `outside_weight` at the same places, so its row sum is
`Σ q_p` times `steps_in_window`: a mass budget.

The status is the one the trajectory file records: a particle that the hook strands
and resuspends within one call is counted alive. The item keeps no per-particle
state and merges by addition. Attributes: `every_steps`, `sample_phase` (with
`every_steps > 1`) and `measure = "particles at sampled step ends"`.

### 6.10 Per-particle path records: the `along_path` item

An `along_path` item keeps, for every particle, quantities of its whole path: the
path length, the extremes of sampled quantities, the time spent in labelled regions
with an optional decay, and the contact with the surface or the mixed layer. It has
no dense array: it writes one table with a row per particle, read with
`res.table("paths")`. It takes the keys `path_length`, `extrema`, `exposure` and
`surface_contact` (at least one of them) and neither `by` nor `weighted`:

```yaml
statistics:
  variables: [thetao]
  grids:
    g: {lonlat: {lon: [-40.0, 0.0, 0.5], lat: [50.0, 70.0, 0.5]}}
  labels:
    shelves:
      grid: g
      boxes:
        west: [-40.0, -20.0, 50.0, 70.0]
        east: [-20.0, 0.0, 50.0, 70.0]
  items:
    - name: paths
      type: along_path
      path_length: true
      extrema: [z, thetao]
      exposure: {labels: shelves, decay_per_day: [0.0, 0.1]}
      surface_contact: {depth: 20.0}
```

**Which samples.** A particle released at step `r` is sampled at its **release
instant** `n = r` (in its release step `g = r`, when it is ALIVE in the pre-step
state, at the pre-step position) and at every step end `n = g + 1` at which it is
ALIVE after the beaching hook. The release instant belongs to the step `g = r`
alone, so it is sampled once whichever leg of a chain holds that step. Instants `n`
are step ends on the run's step grid; a column `*_n` holds −1 for "none".

**Path length** (`path_length: true`). Every step whose pre-step status is ALIVE and
in which the particle moved adds the length of its straight segment to `path_m`: the
tangent-plane length at the mean latitude of the segment, `c = cos(½(lat0 + lat1))`,
`dx = wrap180(lon1 − lon0)·c·111 120 m`, `dy = (lat1 − lat0)·111 120 m`,
`√(dx² + dy²)`, with the longitude difference taken the short way across 180°. In 3-D
`|z1 − z0|` adds to `path_vertical_m`. Both are in metres. A path that curves within
a step is shortened to its chord, and a step that ends BEACHED or OUTSIDE adds the
segment to the position at which the particle is kept. In a run with
`time.max_age_days` the step of the expiry adds nothing, since the particle does
not move in it: the path is that of its `N` steps of motion.

**Extrema** (`extrema: [names]`, 1 to 16 distinct names from `z`, `u`, `v`, `w`, the
names of `statistics.variables` and `statistics.derived`, and the names of `statistics.fields` entries without
a field dim). For each name `q` the table holds `min_<q>` and `max_<q>` (float64) and
the instants `min_n_<q>` and `max_n_<q>` (int64) at which they were met. Samples are
taken in the particle's order of instants and replace the running value only when
strictly smaller or larger, so the first occurrence wins a tie; NaN samples are
skipped, and a particle without a finite sample keeps NaN and −1. `z` is the
particle's depth; `u`, `v`, `w` and the variables are endpoint samples in flow sense
([§6.3](quantities_and_sums.md): velocities keep their sign in a backward run); a field is evaluated at the
position, bilinearly on a lon-lat grid and at the nearest pixel on a HEALPix grid.
The item attribute `extrema_units` gives the units (`m`, `m s-1`, `kg m-3` for a
derived scalar, the variable's `units` attribute, or none for a field).

**Exposure with decay** (`exposure: {labels, layer, decay_per_day}`). For every
region of the named label layer and every decay rate `γ` (per day),
`exposure_s` sums `exp(−γ·a)·dt` over the step ends at which the particle is ALIVE
after the hook and its post-step position lies in the region, with `a = (n − r)·dt /
86400` its age in days at that step end. With `γ = 0` every term is `dt` exactly and
the column is the time spent in the region, in seconds; every return into the region
counts, so it is an exposure time (Delhez 2013) rather than a residence time, which
ends at the first exit. A rate `γ > 0` weights each step inside by the fraction of a
property with first-order decay that remains at the particle's age. `exposure_s` has
the dims `(particle, region, decay)`; the table also holds the coordinates `region`,
`region_name` (for boxes and polygons) and `decay_per_day`.

**Contact with the surface or the mixed layer** (`surface_contact`, exactly one of
`depth: z0` and `mld: name`; 3-D runs only). A sample is in contact when its depth is
at most `z0`, or at most the mixed-layer depth of the variable `mld` sampled at the
particle (a NaN depth is no contact). At a sample in contact at instant `n`,
`contact_entries` grows by one when `last_contact_n < 0` or `last_contact_n ≠ n − 1`;
then `first_contact_n` is set to `n` if it is still −1, and `last_contact_n` to `n`.
`steps_in_layer` counts the step ends in contact (not the release instant). The rule
counts the runs of consecutive samples in contact: a stranding leaves a gap in the
instants and ends an episode, and a resuspension inside the layer begins a new one.
Contact is decided by depth alone; no equation of state is evaluated. First and last
follow the run's order of steps (item attribute `first_last_order`): in a backward
run `first_contact_n` is the contact nearest to the release in physical time, the
**last contact of the water parcel with the surface layer** before it reached its
release position.

**Reproducibility, restarts and merges.** Every column is updated per particle, in
the run's order of steps, by a compiled kernel that treats one particle at a time
with fixed scalar expressions (the same in the Python fallback), and no running sum
is formed again from its parts. The float64 columns are therefore equal bit for bit
for any thread count, shard layout and leg cut on one platform. They are values of
single particles, so merges concatenate them, never add them. The table is the item's
restart state (`restart_stats__<item>__<column>`; a restart without one of the
columns is refused). Per particle it costs 16 bytes for the path length (8 in 2-D),
32 bytes per extremum, `8·R·D` bytes for the exposure in `R` regions at `D` rates
and 28 bytes for the contact, plus the checkpoint copy. Refused before any output: a
field with several entries in `extrema`, a name that is both a variable and a field,
two names whose columns would collide, `z` or `w` in `extrema` and `surface_contact`
in a 2-D run, `w` on a sigma mesh or with moving layers, and the item together with
`numerics.periodic_lon` or `periodic_lat`. The table is binned after the run with
`bin_table` ([§9](reading.md)).

### 6.12 The end record (`statistics.end_record`)

With `statistics.end_record: true` the run keeps, for every particle, the outcome
that stands at the end: whether it is still drifting, stranded or gone out of the
domain (in a run with physics modules on a C-grid, `outside`
with reason `OUT_OF_BOUNDS` also includes particles pushed onto or across land or starting
on land, [cgrid_modules.md](../cgrid_modules.md) section 3), when and where that happened, and how often it was
resuspended. The record
belongs to the set, not to an item, and is written as columns of the `_set` table:

| Column | Type | Meaning |
|---|---|---|
| `end_n` | int64 | the step end of the standing outcome; −1 for none |
| `end_status` | int8 | 0 `none`, 1 `beached`, 2 `outside`, `expired` in a run with `time.max_age_days`, then `settled` and `retired` where declared by the run's modules (in code order; never `surfaced`); **not the codes of `status` in the trajectory file**; `flag_values` and `flag_meanings` name them |
| `end_reason` | int8 | the reason code (the codes of `failure_reason` in the trajectory file; `flag_values`, `flag_meanings`), only when the run tracks failure reasons |
| `end_lon`, `end_lat`, `end_z` | float64 | the geographic position (NaN for none); `end_z` is 0 in a 2-D run |
| `resuspensions` | int32 | the number of resuspensions |

**A particle that is still drifting has no outcome**, so its row holds no position: `end_n` is −1, `end_status` `none`,
and `end_lon`, `end_lat`, `end_z` are NaN. Its last position comes from a `snapshots` item with
`per_particle: true` whose `ages_days` holds the length of the run ([§6.11](snapshots.md)).

**Read the codes by name.** `end_status` counts the ends of this run (0, 1, 2, ...),
the trajectory file has one fixed code for every status, so the same number means
different things: 3 is `settled` here in a run with a settling module and no maximum
age, and `outside` in the trajectory file, where `settled` is 7. The names stand on the
column itself, as the CF attributes `flag_values` and `flag_meanings`:

```python
end = open_statistics("tracks_stats.zarr").table("_set")["end_status"]
names = dict(zip(end.attrs["flag_values"].tolist(), end.attrs["flag_meanings"].split()))
```

The same two attributes are on every coded column of the tables: `state` of a
`snapshots` table ([§6.11](snapshots.md)), `first_cause` of `regions` ([§6.6](regions.md)), `cause` of
`pair_separation` ([§6.14](pairs.md)), and on the coordinate `reason` of a `failures` item as
`open_statistics` returns it. They are written into the store by a run and by a merge
(on the arrays under `gen_<n>/tables/`); for a store written without them
`open_statistics` adds what the store itself records. The names of `end_status` are also
the list `end_status_codes`, an attribute of the store (`open_statistics(...).attrs`).

**The rule.** In every executed step `g`, the record classifies statuses into
the mobile set (`ALIVE`, `SURFACED`) and the immobile set (`BEACHED`, `SETTLED`),
and assigns each ending status the index of its label in `end_status_codes`:

- a particle whose pre-step status at its release step `g == r` is `BEACHED` or
  `OUTSIDE` (frozen outside the mesh at its activation) gets `end_n = r`, the
  code of `beached` or `outside`, `end_reason = 0` (when tracked) and its
  pre-step geographic position;
- any status change (`s0 != s1`) of a released particle (`s0 != NOT_RELEASED`)
  into a non-mobile status that carries a label (`BEACHED`, `OUTSIDE`, `EXPIRED`,
  `SETTLED`, `RETIRED`) sets `end_n = g + 1`, the code of `s1` in
  `end_status_codes`, `end_reason = reason1` (when tracked) and the post-hook
  geographic position (for a reverted step the position the particle was kept
  at); it replaces any standing end (for example, `BEACHED → EXPIRED` or
  `BEACHED → RETIRED`);
- any status change from an immobile status (`BEACHED`, `SETTLED`) into a mobile
  status (`ALIVE`, `SURFACED`) clears the whole record (`end_n = −1`, status and
  reason 0, positions NaN) and adds one to `resuspensions`;
- a change between `ALIVE` and `SURFACED` leaves the record alone (`SURFACED` is
  still mobile and never appears in `end_status_codes`).

For the statuses 1–5 these are the ends `ALIVE → BEACHED`, `ALIVE → OUTSIDE`,
`ALIVE → EXPIRED`, `BEACHED → EXPIRED` (codes 1, 2 and 3) and the clear
`BEACHED → ALIVE`. The record therefore holds the outcome standing at the
store's last covered step and is read as censored there ([§9](reading.md)): a particle stranded
or settled, later returned to a mobile status and still drifting at the end has
none.

The record costs 38 bytes per particle (37 without the reason) and its checkpoint
copy; it rides the standalone restart as `restart_stats___set__<column>`, in the
group that also holds the cohorts, and a restart without one of its columns is
refused. Merges keep the last leg's columns and concatenate those of shards and
jobs; a `jobs` merge rebases `end_n` where it is ≥ 0 ([§8](merging.md)). The summary and
`kelp info` print `end record: 38 B per particle` (`37 B` without failure reasons).

**A fate split in two passes.** `end_status` is a ready group value for the two-pass
workflow of [§6.8](groups_and_classes.md):

```python
import numpy as np
from kelp.statistics import open_statistics
from kelp.statistics.analysis import write_groups

res = open_statistics("pass1_stats.zarr")
fate = np.asarray(res.table("_set")["end_status"].values, dtype=np.int32)
write_groups("fates.nc", res, fate, var="fate")
```

writes group 0 (still drifting or never released), 1 (stranded) and 2 (out of the
domain) for every particle, plus the codes of `expired` (with
`time.max_age_days`), `settled` and `retired` (when declared by the run's
modules; read the mapping from `end_status_codes`), and a second pass with
`groups: {file: fates.nc, var: fate}` and `by: [..., group]` splits every dense
item by the fate. The statistics section is not part of the trajectory key (the
`modules` section is, when configured), so the second pass may leave out
`end_record` and add any items.

### 6.21 Recipes: settled where, and the fate of each release

Two questions of every run with sinking particles, on a small example: a shelf 60 m
deep west of 1° E that falls to 400 m, a current of 0.1 m/s to the east, grains
that sink at 0.5 mm/s (`modules.buoyancy` with `bed_outcome: to_settled`), and 15
surface seeds between 0.25 and 0.95° E released twice, two days apart
(`time.n_pulses: 2`). The run ends after 3.5 days.

```yaml
statistics:
  output_path: fate_stats.zarr
  end_record: true                    # the outcome of every particle (§6.12)
  cohorts: {by: [release_time]}       # one cohort per release
  grids:
    boxes: {lonlat: {lon: [0.0, 2.0, 0.5], lat: [60.0, 60.4, 0.4]}}
  items:
    - name: deposits                  # each arrival at the bed, once
      type: failures
      by: [cell]
      grid: boxes
    - name: shelf_edge                # who left the shelf
      type: crossings
      by: [line, direction]
      per_particle: true
      lines:
        inline:
          - {name: edge, coords: [[1.0, 60.5], [1.0, 59.9]]}   # north to south: direction 0 is eastward
```

**Settled where.** A map of the deposit is a `failures` item: it counts the change
into `settled` once, in the cell where the particle landed. A `counts` item with
`status: [settled]` is something else, particle-steps: a grain that landed early is
counted again at every later step and weighs more than one that landed late.
With `modules.buoyancy.resuspend` a grain that is lifted off the bed and lands again
is counted at every landing; the deposit that remains is then `alive_to_settled` minus
`settled_to_alive`, each in the cell where it happened.

```python
from kelp.statistics import open_statistics

res = open_statistics("fate_stats.zarr")
ds = res.items["deposits"]
settled = ds["count"].sel(transition="alive_to_settled").sum("reason")
for lon, n in zip(ds["cell_lon"].values, settled.values):
    print(f"box around {lon:.2f} E: {n:2d} settled")
```

```text
box around 0.25 E:  2 settled
box around 0.75 E: 20 settled
box around 1.25 E:  4 settled
box around 1.75 E:  0 settled
```

In a run whose particles can also float (`surfaced`), add the transition
`surfaced_to_settled`. A presence map of such a run needs `status: [alive, surfaced]`
([§2](../statistics.md)). With `by: [cell, cohort]` every release gets its own map. The
places themselves are in the end record: `end_lon`, `end_lat` and `end_z` of the
rows whose `end_status` is `settled`.

**Exported, settled, still in the water.** The table `_set` has one row per particle
with its cohort and its end, the table of the `crossings` item the crossings of the
edge by the same particles (`net` > 0: across it to the east and not back).

```python
import numpy as np
from kelp.statistics import open_statistics

res = open_statistics("fate_stats.zarr")
particles = res.table("_set")
code = particles["end_status"].attrs["flag_meanings"].split().index("settled")
settled = particles["end_status"].values == code
exported = res.table("shelf_edge")["net"].values[:, 0] > 0
drifting = particles["end_status"].values == 0          # no end: still in the water
cohort = particles["cohort"].values

print("release  particles  exported  settled on the shelf  in the water on the shelf")
for k, step in enumerate(particles["release_step"].values):
    c = cohort == k
    print(f"step {step:2d} {c.sum():10d} {(c & exported).sum():9d} "
          f"{(c & settled & ~exported).sum():21d} {(c & drifting & ~exported).sum():26d}")
```

```text
release  particles  exported  settled on the shelf  in the water on the shelf
step  0         15         4                    11                          0
step 48         15         4                    11                          0
```

Each row adds up to its particles as long as every end is `settled`; count `outside`
and `beached` the same way where they occur (in a regional mesh `outside` holds what
left through the open boundary, [§4](clock_and_status.md); in a run with physics modules on a
C-grid, it also holds particles pushed onto or across land or starting on land, [cgrid_modules.md](../cgrid_modules.md)
section 3). A particle that is not released yet has no end
either. Without a section line the split by `end_status` alone needs only
`end_record`.
