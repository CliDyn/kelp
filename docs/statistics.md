# KELP in-run statistics

> **Covers:** statistics computed inside a tracking run (the `statistics:` section) — what each item counts and for which particles, endpoint sampling, fixed-point quantities and sums, static gridded fields and velocity references, level-set crossings with holds (the instants of a hold row, sums of the property changes of the confirmed events, the home rule `hold: home`), intervals on one side of a level by duration and largest offset passed (`field_excursions`), the derived scalar sigma2 of TEOS-10 (`statistics.derived`), per-step change sums (`delta_<name>`), closing every open interval inside a run through `time.max_age_days`, labelled-region entries/exits/stays (`regions`), fixed-point moments at listed ages (`age_moments`), particle groups and two-pass runs (`groups`, `by: group`), the particle budget by status (`budget`), per-particle path records (`along_path`: path length, extrema, exposure with decay, surface and mixed-layer contact), positions at ages with the seed lattice and the FTLE, the end record of every particle, hash classes (`classes`, `by: class`) and the class spread, particle pairs and their separation (`pairs`, `pair_separation`: separations at listed ages, relative dispersion and the finite-size Lyapunov exponent), signed transports through the faces of a lon-lat grid (`face_transports`) with the divergence and the barotropic and overturning streamfunctions after the run, the first line a particle reaches (`first_of_set`), the velocity a configured run reads (`sample_velocity`, `FlowSampler`), seeds weighted by their share of a section transport (`utils/seed_by_transport.py`), the hash sample of the trajectories, properties on event rows, static and dynamic particle weights (`statistics.weights`), the clock, grids, labels, lines and horizons, the statistics store (formats 1 and 2) and its generations, checkpoints and chains, bounded-memory merges, reading and post-run analysis helpers, memory and cost, and the limits.
> **Does not cover:** every key with its form and default (see `configuration.md` §7); reading the trajectory file itself (see `io_and_time.md` §5 and the `kelp-analysis` skill); the developer notes of the package (see [dev/statistics.md](dev/statistics.md)).
> **Code:** `src/kelp/statistics/collection.py:StatisticsSet`, `src/kelp/statistics/base.py:Statistic`, `src/kelp/statistics/store.py:StatisticsStore`, `src/kelp/statistics/merge.py:concat_statistics`, `src/kelp/statistics/read.py:open_statistics`, `src/kelp/statistics/sampler.py:EndpointSampler`, `src/kelp/statistics/sums.py:Sums`, `src/kelp/statistics/field_events.py:FieldEvents`, `src/kelp/statistics/excursions.py:FieldExcursions`, `src/kelp/statistics/eos.py:sigma2_teos10`, `src/kelp/statistics/regions.py:Regions`, `src/kelp/statistics/age_moments.py:AgeMoments`, `src/kelp/statistics/groups.py:load_groups`, `src/kelp/statistics/budget.py:Budget`, `src/kelp/statistics/along_path.py:AlongPath`, `src/kelp/statistics/records.py:SetRecords`, `src/kelp/statistics/weights.py:resolve_weights`, `src/kelp/statistics/weights.py:DynamicWeights`, `src/kelp/statistics/weights.py:check_start_values`, `src/kelp/statistics/weights_kernel.py:quantise_dynamic`, `src/kelp/statistics/pairs.py:resolve_pairs`, `src/kelp/statistics/pair_separation.py:PairSeparation`, `src/kelp/statistics/face_transports.py:FaceTransports`, `src/kelp/statistics/analysis.py:face_divergence`, `src/kelp/statistics/velocity.py:FlowSampler`, `src/kelp/statistics/seeding.py:seeds_by_transport`, `src/kelp/statistics/analysis.py:compare_statistics` (authoritative implementation).
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

A Lagrangian experiment is usually analysed after the run: the tracker writes
every trajectory, and a script counts where the particles were, which sections
they crossed, what properties they carried and when they stranded. For millions
of particles followed for years that file becomes the largest cost of the
experiment, and it still holds the positions only at the record steps. The
**in-run statistics** accumulate while the run moves the particles: at every
step, for every particle, before anything is written. The run then writes small
arrays of exact integer counts and fixed-point sums (and, where asked, one row
per event with interpolated flow or tracer properties, or one row per particle
with its end record, path records or positions at given ages) into a
**statistics store** beside the trajectory output, and the trajectories can be
thinned or left out.

This document explains what is counted and how to read the result. The keys are
listed in `configuration.md` §7; a complete configuration is
`examples/config_statistics.yaml`.

## §1 Why statistics inside the run

- **Every step, every particle.** A count made in the run sees each step of each
  particle, not only the steps the trajectory file records. A section crossing
  between two records, or a stay shorter than the record interval, is counted.
- **Exact and reproducible.** Every count is an integer, accumulated in a fixed
  order, so the result does not depend on the number of threads, on how the
  particles are split into shards, or on where a long run was cut into legs:
  merged stores equal the store of the one uninterrupted run (§8).
- **Small output.** A presence map by HEALPix cell, depth layer and month is a
  few tens of megabytes whatever the number of particles; the trajectories can be
  thinned to every N-th particle or not written at all (§10).
- **The same rules everywhere.** Status, time and position are taken from the
  same observable states the trajectory file records, so a statistic computed
  in the run equals the one computed from a trajectory written at every step.

## §2 A first run

```yaml
statistics:
  grids:
    hp64: {healpix: 64}
  depth_bins:
    layers: [0.0, 100.0, 500.0, 1000.0, 6000.0]
  windows:
    month: {every: 1M}
  items:
    - name: presence
      type: counts
      by: [cell, depth, window]
      grid: hp64
      depth_bins: layers
      window: month
```

Added to a 3-D run whose trajectories go to `tracks.zarr`, this section makes the
run count, at the end of every step, each alive particle in its HEALPix cell
(nside 64), its depth layer and its calendar month. When the run starts it prints
a summary — the items, the store, the trajectory selection, the estimated peak
memory against the cap (`statistics.max_memory_gb`), one line per item with its
number of bins and bytes, the shared inputs and the volume the store will write —
and refuses before any output exists when something does not fit (§11). At the
end the counts are in `tracks_stats.zarr`:

```python
from kelp.statistics import open_statistics

res = open_statistics("tracks_stats.zarr")
ds = res.items["presence"]                 # an xarray Dataset
count = ds["count"]                        # int64 (cell, depth, window): particle-steps
mean_particles = count / ds["steps_in_window"]   # mean number of particles per cell and month
```

**Particles at the surface or on the bed.** `counts` counts `alive` particles. In a run
whose modules bring particles to the surface (`surfaced`: floating litter, oil, ice) or to
the bed (`settled`), those are left out, and the map of a floating object stays empty. Name
the statuses then:

```yaml
    - name: presence
      type: counts
      by: [cell, window]
      grid: hp64
      window: month
      status: [alive, surfaced]        # needs a module that declares surfaced
```

The run and `kelp info` name every `counts` and `snapshots` item without these particles in
one line, with the `status:` to set; `sums` items hold alive particles only and are named
too. A status no module of the run declares is refused (§4). Deposits on the bed are better
counted once, on arrival (§6.21).

`count` holds particle-steps: one particle counted at the end of one step. Divided
by the number of steps that ended in each window (`steps_in_window`, §9), it is the
mean number of particles per cell, layer and month.

## §3 The clock

### Steps and the instant of an event

The statistics use the run's **record clock**, the clock the trajectory file's
`time` follows (`io_and_time.md` §5.2). Global step `g` (0 for the run's first step,
counted on across legs) runs from `t_g0 + g·dt·direction` to
`t_g0 + (g + 1)·dt·direction`, where `t_g0` is the start of step 0 in seconds on the
run's time axis (the axis of the trajectory file's `time`, whose epoch is the
forcing's first record), `dt` the step and `direction` +1 forward, −1 backward.

Every event is stored as the pair `(g, frac)`: the integer step and a float64
fraction `frac` in [0, 1] of the way through it. Its instant is

```
time(g, frac) = (t_g0 + (g·direction)·dt) + (frac·dt)·direction
```

with the integer part first. With a whole-second `t_g0` and `dt` (every run on a
forcing stamped in whole seconds) the end of a step equals the trajectory time
label of that step bit for bit; for another `dt` the two may differ by roundoff.
A `jobs` merge (§8) needs whole-second values. `t_g0` is computed once, at the
run's first start, kept in every checkpoint and reused by every later leg, so the
times of a chain never drift by roundoff.

The **age** of a particle at `(g, frac)` is `(g − r)·dt + frac·dt` seconds, where
`r` is its release step; it is counted in the run's order of steps, so it grows in
a backward run too. Contributions made at a step end (counts, failures,
snapshots) use the step end; events (crossings) use their own instant.

The store keeps `t_g0` (and its exact hexadecimal form `t_g0_hex`), `dt`,
`direction` and, when the time axis has a calendar, `time_units` and
`time_calendar`, from which absolute dates follow. A run without a calendar axis
has relative times only.

### Windows

A **window** splits time into intervals:

- `{every: 1D}` — calendar days, keys `YYYYMMDD`;
- `{every: 1M}` — calendar months, keys `YYYYMM`;
- `{every_days: N, origin: ISO date}` — fixed windows of N days, key
  `k = floor((t − origin) / (N·86400))`; without `origin`, the start of the run's
  first step.

Calendar windows need a calendar time axis; a run without one is refused when it
starts. Under `time.on_exhausted: cycle` the record clock runs on through the
repeated forcing, so windows follow the run's own time. The window axis of a store
holds the windows the store **covered**, not every window that could be named:
for counts, failures and snapshots the windows that hold at least one counted step
end, for crossings the windows that meet the covered time range. A merge takes the union.

### Cohorts

`statistics.cohorts` groups particles by their release: `release_time` (one cohort
per release step, or per bin of `bins_days` days from an `origin`), `release_depth`
(bins of `edges_m`) and `release_label` (the label of the release position). The
cohort of each particle is computed once, when it is released, and never changes.
The store holds the cohort table: one row per cohort with its key columns
(`release_step` or `release_bin`, `release_depth`, `release_label`) and, for
release steps, the derived `release_time`. With `release_time` cohorts each pulse
of `time.n_pulses` or each date of `time.release_dates` is a cohort of its own when
the seed file's fourth column is constant (otherwise every distinct release step
is one). A
release depth outside the `edges_m` is cohort value −1. A 2-D run tracks no depth, so `release_depth` in `cohorts.by`
is refused there when the run starts (also when the seed file has a depth column).

### Sampling: `every_steps` and `min_follow_up_days`

A counts item counts at every step end by default (`every_steps: 1`), wherever
the run starts. `every_steps: N` counts only the step ends on the grid
`every_steps_origin + k·N·dt`: the item then measures particle-samples, not
particle-steps (the item attribute `measure` says which). Without
`every_steps_origin` the grid starts at time 0 of the run's clock axis, the epoch
of its time units: the forcing's first raw record, or its first resolved record when
`data.time_stamp` / `data.time_window` or a FESOM 1.4 dataset resolved the record
times (12:00, not 00:00, for daily means stamped at the window start); it is not a
calendar epoch. Jobs on different datasets, and runs with `data.time_averaging: mean`
whose `dt` equals the record interval (their first step starts half an interval before
the first record), set the origin. A run whose steps do not lie exactly on that grid
is refused when it starts, with the nearest grid instant in the message.

`min_follow_up_days: D` counts only the step ends that leave at least `D` days to
the planned end of the run (`time.n_steps`), so every counted step has the same
follow-up after it; the item attribute `last_counted_g` is the last step that
qualifies.

## §4 Who is counted: the status contract

Every item looks at two observable states of a step: the state **before** the
step (after delayed releases are activated) and the state **after** the
beaching hook (the state the trajectory file records). A particle released in
this step is ALIVE before it, at its release position.

| Item | Particles that count in a step | Where and when |
|---|---|---|
| `counts` | after the step in the item's status set (default `ALIVE`; `ALIVE` and `BEACHED` with `status: alive_and_beached`; or any configured list of status names, below) | at the post-step position, at the step end |
| `sums` | after the step ALIVE (both ends ALIVE for `delta_<name>`), on sampled steps (`every_steps`, `min_follow_up_days`) | at the post-step position, with step-end samples |
| `crossings`, `horizon_crossings` | mobile before the step (`ALIVE` or `SURFACED`), not `OUTSIDE` or `NOT_RELEASED` after it (`ALIVE`, `BEACHED`, `EXPIRED`, `SURFACED`, `SETTLED` or `RETIRED`), and moved | at the crossing point, at the crossing instant `(g, frac)` |
| `face_transports` | mobile before the step (`ALIVE` or `SURFACED`), not `OUTSIDE` or `NOT_RELEASED` after it, and moved (the steps of `crossings`) | at each face the step crosses, at the crossing instant `(g, frac)` (§6.15) |
| `field_events` | crossings: ALIVE before the step, ALIVE or BEACHED after it, and moved; status events also catch releases, gaps, beaching, exits and resuspensions (§6.5; refused next to declared module statuses) | at the crossing point and instant `(g, frac)`; hold events are binned at the pass |
| `field_excursions` | the steps and status events of `field_events` (§6.20; refused next to declared module statuses) | an interval is binned at its end instant, its label at its begin |
| `failures` | a status change from before to after the step: ALIVE→BEACHED, ALIVE→OUTSIDE, BEACHED→ALIVE (resuspension); with `time.max_age_days` also ALIVE→EXPIRED and BEACHED→EXPIRED; with declared module statuses also the transitions listed below | at the post-step position — for a reverted step the position the particle was kept at — at the step end |
| `snapshots` | every particle whose age reaches one of the item's ages at the end of this step, whatever its status: statuses in the item's status set in `count`, the others in `ended` (§6.1) | at the post-step position, at the step end |
| `regions` | entries by release (release step, pre-step ALIVE inside a region), exits (pre-step ALIVE inside a region, post-hook not in that region) and step-end entries (post-hook ALIVE in a region different from pre-step) (§6.6; refused next to declared module statuses) | pre-step position at `(r, 0)` for entries by release; post-hook position at `(g, 1)` for exits and step-end entries |
| `age_moments` | every particle whose age reaches one of the item's listed ages at the end of this step: ALIVE particles into enabled moment blocks, non-ALIVE into `ended` (§6.7; refused next to declared module statuses) | at the post-step position and step end (with release velocity sampled at the start of the release step when `velocity: true`) |

A failure that the beaching hook turns into a stranding and resuspends within the
same call is not observable in either state, so no item counts it. The crossing
items (`crossings`, `horizon_crossings`, `face_transports`) take the mobile
pre-set (`ALIVE` and `SURFACED`) and every post-hook status except `OUTSIDE`
(a failed step reverts the position) and `NOT_RELEASED`, gated by movement. For
`counts` and `snapshots`, the `status` option accepts the strings `alive`
(default) and `alive_and_beached`, or a non-empty list of distinct status names
from `alive`, `beached`, `expired`, `surfaced`, `settled`, `retired` (sorted to
code order; `[alive]` and `[alive, beached]` are stored as the two strings; a
`snapshots` list must include `alive`; `outside` and `not_released` are never
counted; `expired` requires `time.max_age_days` and module statuses require
modules that declare them). The statistics never change the particles' state,
and a run with statistics moves its particles exactly as the run without them.

**The expired status (`time.max_age_days`).** In a run with a maximum age of `N`
steps, a particle released at step `r` moves in the steps `r … r+N−1` and is
EXPIRED (status 5) from the start of step `e = r + N`, before the integrator, so
it does not move in step `e`. The state before step `e` is kept before that
retirement: step `e` shows the status change ALIVE → EXPIRED (or BEACHED →
EXPIRED when resuspension is on) with the same position before and after, and the
event belongs to the end of step `e`. The state at the end of step `r + N − 1`,
age `N`, is an ordinary ALIVE state: every item sees the particle there at its
position, as in a run without the key, and a stranding or an exit in that step is
counted as a stranding or an exit. Every item treats EXPIRED as an end state of
its own:

- `failures` adds the transitions `alive_to_expired` and `beached_to_expired`;
- `snapshots` and `age_moments` count a particle at every listed age above `N`
  that it reaches in `ended` under `expired` (§6.1, §6.7) — `snapshots` in
  `count` instead when its `status` set names `expired` — and the positions table
  gives it state 4 (§6.11);
- `field_events` writes a status row `expired` and closes the pending passes of a
  particle that goes from ALIVE to EXPIRED as unresolved with cause `expired`
  (§6.5);
- `field_excursions` ends the open intervals with the end `expired` (§6.20);
- `regions` closes an open stay with an exit of cause `expired` (§6.6);
- `budget` counts it under the status `expired` (§6.9);
- the end record writes `end_status = 3` (§6.12).

The crossing items never count the step of the expiry, since the particle does not
move in it; `sums` and `along_path` leave an expired particle out like any
particle that is not ALIVE, and `counts` counts it only when its `status` set
names `expired`. The new coordinate values and attributes
appear only in a run with the key (the item flag `expiry`); the stores of a run
without it are byte-identical to those written before the key existed.

**Module statuses (`surfaced`, `settled`, `retired`).** When a run's `modules:`
section declares any of the module statuses `surfaced` (code 6), `settled`
(code 7) or `retired` (code 8) — through a boundary outcome other than
`clamp_alive` or a status proposal — the sorted declared codes are carried by
the set and every item (`declared`), and the status-reading items append the
corresponding labels in code order (6, 7, 8) after the base entries (and after
`expired` when `time.max_age_days` is set):

- `budget` appends each declared module status (`surfaced`, `settled`, `retired`)
  to its `status` coordinate, so every particle lands in its own column at every
  sampled step end and the per-window row sum stays `P × steps_in_window` (§6.9).
- `failures` appends to its `transition` coordinate, for each declared code in
  code order: for `surfaced` (6), `alive_to_surfaced`, `surfaced_to_alive`,
  `surfaced_to_beached`, `surfaced_to_outside`, and (with `time.max_age_days`)
  `surfaced_to_expired` (binned under reason 0 because expiry clears the reason);
  for `settled` (7), `alive_to_settled` and (when `surfaced` is declared too)
  `surfaced_to_settled`; for `retired` (8), `alive_to_retired` and (when
  `surfaced` is declared too) `surfaced_to_retired`. Each listed transition is
  binned at the post-hook position with the post-hook reason (`reason` stays
  0–4, which already includes `SURFACE_HIT = 3` and `BOTTOM_HIT = 4`, unless the
  modules declare more reasons, below). A run whose modules declare `retired`
  with the reason `ICE_ABSENT` (pure ice) also gets `beached_to_retired`, after
  every other transition (the ice melting under a beached or landfast
  particle); a run whose modules declare `surfaced` with both `LANDFAST` and
  `FROZEN_IN` (two-state sea ice with `landfast: true`) appends
  `beached_to_surfaced` last, after `beached_to_retired` (a landfast particle
  released back into mobile sea ice); a run whose `retired` or `surfaced` comes
  from a bed or surface outcome does not.
  When `settled` is declared and the reason `GROUNDED` (code 10,
  `modules.iceberg`) is among the run's reasons, `failures` appends
  `settled_to_surfaced` (when `surfaced` is declared), `settled_to_retired`
  (when `retired` is declared), and (with `time.max_age_days`)
  `settled_to_expired` at the end of its `transition` coordinate. Any other
  transition out of `settled` or `retired` is not listed, because no module of
  this version produces it.
- `counts` counts every particle whose post-hook status is in the item's
  `status` set (a string or list of status names, above; stored as a list in the
  item's `status` attribute whenever it is not `alive` or `alive_and_beached`).
- `snapshots` counts every matched particle whose status is in the item's
  `status` set (which always includes `alive`) into `count` (or `outside`), and
  puts every other reached status into `ended`: `end_state` appends every
  declared module status not in the `status` set in code order (`beached` and
  `expired` keep their columns, always 0 when named in `status`). With
  `per_particle: true`, `position_states` appends every declared module status
  in code order, and the per-particle `state` code is its position in that list
  (§6.1, §6.11).
- The end record (`statistics.end_record`) appends `settled` and `retired`
  where declared to `end_status_codes` (never `surfaced`, because a `SURFACED`
  particle is still mobile). Any status change of a released particle into a
  labelled non-mobile status (`BEACHED`, `OUTSIDE`, `EXPIRED`, `SETTLED`,
  `RETIRED`) writes `end_n = g + 1`, its code, `end_reason` and the post-hook
  position (replacing any standing end); any change from an immobile status
  (`BEACHED`, `SETTLED`) to a mobile status (`ALIVE`, `SURFACED`) clears the
  record and increments `resuspensions`; changes between `ALIVE` and `SURFACED`
  leave the record alone (§6.12).
- `crossings`, `horizon_crossings` and `face_transports` count any moved step
  whose pre-step status is mobile (`ALIVE` or `SURFACED`) and whose post-hook
  status is not `OUTSIDE` or `NOT_RELEASED` (`ALIVE`, `BEACHED`, `EXPIRED`,
  `SURFACED`, `SETTLED` or `RETIRED`, §6.15). On a crossing row of a `SURFACED`
  particle, `log_properties: [w]` carries the flow's vertical velocity `w`,
  blended to the crossing from the two step-end samples like every logged
  property, each taken at the particle's depth (`z = 0` at an end where it is
  `SURFACED`, so a step that enters `SURFACED` blends a subsurface and a surface
  sample), not the particle's state velocity.
- `sums` stays restricted to `ALIVE` (both ends `ALIVE` for `delta_<name>`): a
  `SURFACED`, `SETTLED` or `RETIRED` particle is not summed in this version
  (§6.4, §12).
- `field_events`, `field_excursions`, `regions`, `age_moments`, `along_path`
  and `pair_separation` handle statuses 1–5 only in this version and are refused
  before any input is read or output created whenever the run's modules declare
  `surfaced`, `settled` or `retired` (§12).

A `counts` or `snapshots` status list naming a status the run cannot hold
(`expired` without `time.max_age_days`, or a module status no module declares)
is likewise refused before any input is read. Runs without declared module
statuses write the same coordinates, attributes and bytes as before. The
built-in `buoyancy` module emits `surfaced`, `settled` or `retired` when its
`surface_outcome` or `bed_outcome` is `to_surfaced`, `to_settled` or `to_retired`;
the built-in `sea_ice` module (`modules.sea_ice`) emits `retired` (reason
`ICE_ABSENT`, code 5) in `mode: pure`, `surfaced` (reason `FROZEN_IN`, code 11)
in `mode: two_state`, and with `landfast: true` in either mode `beached` with
reason `LANDFAST` (code 9), appending `beached_to_retired` in pure mode and
`beached_to_surfaced` in two-state landfast runs to `failures` (§6.1); the
built-in `iceberg` module (`modules.iceberg`) emits `surfaced` (reason
`ICEBERG`, code 12), `settled` (reason `GROUNDED`, code 10), and `retired`
(reason `MELTED`, code 6), appending `settled_to_surfaced`,
`settled_to_retired`, and (with `time.max_age_days`) `settled_to_expired` to
`failures`. In a
pure sea-ice run (any module masking the primary velocity), unmasked
primary-velocity quantities (`u`, `v`, `u_eddy`, `v_eddy` and their
`delta_`/`change_` forms in `sums`, `log_properties` or `along_path` `extrema`,
`age_moments` with `velocity` or `davis`, and `statistics.references`, as well
as `FlowSampler` / `sample_velocity`) are refused before any input is read or
output created (and in `kelp info`), because the endpoint sampler interpolates
unmasked velocities rather than the concentration-masked ice stencil
(`sea_ice.md` §8). The same horizontal velocity quantities, references, and
`FlowSampler` / `sample_velocity` are also refused in runs with a velocity lock
(`modules.sea_ice` in `mode: two_state`) or `velocity_add` terms (`windage`,
`stokes`, `oil`, `iceberg`), because the sampler would report another velocity than the particle's
(`sea_ice.md` §10).

**Closing every open interval inside the run.** Whatever is still open at the
store's last covered step — a pending pass of `field_events`, an open stay of
`regions`, an open interval of `field_excursions` — is censored there (§9). With
`time.max_age_days` the run can close all of it itself: the expiry step of a
particle released at step `r` is `r + N`, and the statistics hook of that step
closes everything the particle holds open. This happens only when that step is a
step of the run:

```
r + N <= last step of the run        (start step + n_steps − 1)
```

Otherwise the particle is never retired and everything stays open at the store's
end. `N = max_age_days · 86400 / |dt|` must be a whole number of steps, else the
run is refused (`time.max_age_days`, `configuration.md` §6). For one release
at step 0 with `dt = 3600` s:

| Setting | `N` | Expiry step | Result |
|---|---|---|---|
| `n_steps: 10224`, `max_age_days: 426` | 10224 | 10224, not a step of the run (steps 0 … 10223) | nothing closes |
| `n_steps: 10225`, `max_age_days: 425.96` | — | — | refused: 425.96 days are 10223.04 steps |
| `n_steps: 10225`, `max_age_days: 426` | 10224 | 10224, the last step | the steps 0 … 10223 move the particles as before; the one extra step moves nothing and closes everything |

Two layouts follow from the rule:

- **A whole run with one extra step.** For a release at step `r` and a wanted
  follow-up of `N` steps, set `max_age_days` to `N` steps and `n_steps` to
  `r + N + 1` (for a release at the run start, `N + 1`). The last step reads the
  forcing one step beyond the motion, so the data must reach that far.
- **A release cut by the end of the data.** When the forcing ends before the
  wanted follow-up, set `max_age_days` to the whole days of forcing available
  after the release minus 1, and at `dt = 1 h` `n_steps = 24 × max_age_days + 1`:
  the expiry step `N = 24 × max_age_days` is then the run's last step and lies
  inside the data.

Before the expiry step the key changes nothing in the tracks and nothing in the
values of the statistics: the arrays only gain their `expired` entries (zero until
then), and the extra step of the first layout may move a `min_follow_up_days`
cutoff one step later and add the window of the extra step end to an item's window
axis. Jobs that each set their own `max_age_days` merge with `--kind jobs` (§8).

On a rotated mesh (`mesh.rotation`) the positions are turned back into geographic
coordinates once per step before any item sees them; every grid, label, line and
box is geographic. The conversion is done particle by particle on all threads, so
a particle's statistics position does not depend on the shard it runs in or on the
thread count. These positions agree with the positions in the trajectory file to
rounding, not bit for bit: the difference is well below a micrometre further than
100 km from a geographic pole and below a millimetre down to 10 m from it. A
particle that close to a cell edge, a section line or a label boundary can
therefore be counted on the other side than its stored position suggests.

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
    `horizon_crossings` (`area.labels`), `cohorts.release_label`, and as `entry_labels`
    of another derived label.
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
interpolated forcing properties at the crossing instant (§6.3).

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
  m s⁻¹) used to form eddy velocities `u_eddy` and `v_eddy` in `sums` (§6.4) and
  optionally in `age_moments` (§6.7).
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

## §6 The items

The dense items keep int64 counts (or fixed-point integer sums for `sums` and
`age_moments`) with one dim per `by` key, in the listed order, plus outside
counters. With `weighted: true` each count array gets a weighted twin (§6.2),
and `sums` and `age_moments` also get weighted fixed-point sums (§6.4, §6.7).
With `statistics.groups` (§6.8), `group` is a valid `by` key on every dense
item type, carrying the sorted distinct group values of the whole groups file
on the `group` coordinate; with `statistics.classes` (§6.13), `class` splits any
dense item but `pair_separation` into hash classes for the sampling error. A `face_transports` item keeps
signed int64 face arrays instead of a `count` (§6.15), a `field_excursions` item
the int64 `intervals` (§6.20). The `along_path` item (§6.10)
keeps no dense array, only a table with one row per particle, and the end record
(§6.12) adds per-particle columns to the `_set` table.

**Dims and coordinates.** The dims are named after the `by` keys. `cell` carries
`cell_lon` and `cell_lat` (the centres, lon-lat grid) or `pixel` (the NEST id,
HEALPix grid); `label` carries `label` and, for boxes and polygons, `label_name`;
`depth` carries the bin edges `depth_lo` and `depth_hi` (metres, positive down);
`window` carries the window keys of §3 (`YYYYMMDD`, `YYYYMM` or the fixed-window
index `k`) with their bounds `window_start` and `window_end` (seconds on the clock
axis); `age` carries the bin edges `age_lo_days` and `age_hi_days`; `cohort`
carries the columns of the cohort table. In `counts`, `failures` and `snapshots`
a `label` key gives the two dims `layer` and `label` (no coordinate on `layer`),
and `outside` gains the dim `layer` (a `snapshots` item's other dims: §6.1); in
`crossings` and `horizon_crossings` every `by` key is one dim of its own name (a
horizon's area uses one layer, so there is no `layer` dim) and `outside` is a
scalar. An item with a `window` key carries the
attribute `window_definition` (the definition's name and kind and, for fixed
windows, the origin in seconds and the width in days): the reader rebuilds the
windows from it for `steps_in_window` (§9), and a `jobs` merge compares the
origins.

**`counts`** — particle-steps (or particle-samples with `every_steps > 1`): every
counted particle adds 1 at the end of every counted step, binned at its
post-step position and the step end (cell or label, depth, window, cohort, age).
Attributes: `status` (`"alive"`, `"alive_and_beached"`, or a list of names),
`every_steps`, `sample_phase` (with `every_steps > 1`),
`min_follow_up_days`, `last_counted_g`, `measure` (`"particle-steps"` or
`"particle-samples"`).

**`failures`** — status changes, one count per transition (`measure =
"transitions"`): strandings, exits, and also every arrival at the bed or at the
surface, so a map of where particles settled is this item (§6.21). It has the extra dim `transition` (`alive_to_beached`,
`alive_to_outside`, `beached_to_alive`, in a run with `time.max_age_days`
also `alive_to_expired` and `beached_to_expired`, and in a run whose modules
declare `surfaced`, `settled` or `retired` also the module transitions of §4,
such as `alive_to_settled`)
and, when the run tracks failure reasons
(`mode.track_failure_reason`), the dim `reason`: the run's declared `StatusReason` / `FailureReason` codes in code order, `0 … 4` in every run whose modules declare no other reason, `0 1 2 3 4 5 9` in a pure-ice run with `landfast: true` (`ICE_ABSENT` and `LANDFAST`), `0 1 2 3 4 11` in a two-state sea-ice run (`FROZEN_IN`), `0 1 2 3 4 9 11` in a two-state run with `landfast: true`, or `0 1 2 3 4 6 10 12` in an iceberg run (`MELTED`, `GROUNDED`, `ICEBERG`). The coordinate holds codes, not indices: a reason is binned at the position of its code in the coordinate. Stores whose `reason` coordinates differ are not merged.
Binned at the post-step position and the step end (§4). In a run with physics modules on a
C-grid, particles pushed onto land or starting on land also count under
`alive_to_outside` with reason `OUT_OF_BOUNDS` (`nemo.md` §5b).

**`crossings`** — one count per crossing of a line (§5.4), binned by `line`,
`line_segment`, `direction`, the interpolated depth, the window and age of the
crossing instant, and the cohort. Coordinates: `line` (the line names),
`line_segment`, `direction` (0, 1). Two optional products keep more than counts:

- `per_particle: true` — a table with one entry per particle and line: `count`
  (int64, the number of crossings in both directions), `net` (int64: +1 for each
  crossing in direction 0, −1 for each crossing in direction 1), `first_g`,
  `first_frac`, `first_direction`, `first_segment`, `last_g`, `last_frac`,
  `last_direction`, `last_segment`. With `count` the net count gives both
  directional counts, `(count + net) / 2` in direction 0 and `(count − net) / 2` in
  direction 1, and the parity `count mod 2`. On a line that cannot be passed
  around (from coast to coast, or closed) the crossings alternate in direction, so
  an odd count means that the particle ended on the other side; on a line with
  free ends a particle can pass around an end, and neither the directional counts
  nor the parity follow from the first and last crossing alone. An entry is
  **missing exactly when its `count` is 0**; no value of `first_g` marks a missing
  entry (the reader adds `valid = count > 0`). The table costs 58 bytes per
  particle and line.
- `log: true` — one row per crossing: `particle` (global index), `line`, `segment`,
  `piece`, `g`, `frac`, `ordinal` (the rank among the particle's crossings of this
  item in the step), `direction`, `lon`, `lat`, `z`. With `log_properties` (§6.3)
  the rows gain float64 `prop_<name>` columns interpolated to `(g, frac)`.
- `first_of_set: true` — the first line of the item each particle reaches, as four
  table columns and the dense array `first_hit` (§6.17).

**`horizon_crossings`** — one count per crossing of the horizon (§5.5), binned by
the area `label`, `direction`, window, cohort and age. With `log: true` it writes
one row per crossing (`particle`, `g`, `frac`, `ordinal` = 0, `direction`, `lon`,
`lat`, `z`, plus any `prop_<name>` columns from `log_properties`).

**`snapshots`** — where the particles are at given ages: each particle is counted
once for each age in `ages_days`, at the step its age reaches that age (§6.1).
`measure = "particles at age"`. With `per_particle: true` it also keeps the
position of every particle at each age (§6.11).

**`sums`** — fixed-point integer sums and products of sampled quantities (`u`,
`v`, `w`, `z`, `age`, `u_eddy`, `v_eddy`, and scalars of `statistics.variables`
and `statistics.derived`) at sampled step ends, or of their changes over each
step (`delta_<name>`), giving exact means, second moments, covariances and eddy
kinetic energy (§6.4). `measure = "particle-step sums"`.

**`field_events`** — crossings of level sets of a static lon-lat field with
excursion offsets and minimum-duration holds decided inside the run, plus an
optional exploratory crossing stream (§6.5); optionally the instants of each hold
row (`log_instants`), sums of the property changes of the confirmed events
(`change_sums`) and holds that count only the events that change the side a
particle calls home (`hold: home`). `measure = "hold events at the pass"`
(or `"level-set crossings stream"` for a stream-only item).

**`field_excursions`** — every interval a particle spends on one side of a level
of a static lon-lat field, counted by its duration and the largest configured
offset it passed, by how it began and how it ended (§6.20). `measure = "intervals
by duration and largest offset passed"`.

**`regions`** — entries, first entries, exits, completed stays, open stays, an
optional per-particle summary table and optional event rows for labelled regions
(§6.6). `measure = "region events at step ends"`.

**`age_moments`** — fixed-point moments of displacement, cross-field and
along-field coordinates, release and end velocities and Davis velocity–displacement
cross-products at listed particle ages (§6.7). `measure = "particles at age"`.

**`budget`** — every particle of the run at every sampled step end by its status
(`not_released`, `alive`, `beached`, `outside`, `expired` in a run with
`time.max_age_days`, and each declared module status `surfaced`, `settled`,
`retired`), per window and optionally by
cohort, class and group (§6.9). `measure = "particles at sampled step ends"`.

**`along_path`** — one table row per particle: path length, extremes of sampled
quantities, exposure in labelled regions with decay, and contact with the surface or
the mixed layer (§6.10). `measure = "per-particle accumulators"`.

**`pair_separation`** — the separation of pairs of particles formed from the sixth
seed column (`statistics.pairs`): a histogram and fixed-point moments of the
separation at listed ages, and the first crossings of separation scales with their
exit times for the finite-size Lyapunov exponent (§6.14). `measure = "pairs"`.

**`face_transports`** — signed crossings of the faces of a lon-lat grid (`east`,
`north` and the depth faces `down`), optionally on a vertical axis of depth or of
a sampled scalar; with weights from seeds weighted by transport, the volume
transport of the trajectories through every face, from which the divergence and
the barotropic and overturning streamfunctions follow after the run (§6.15,
§6.16). `measure = "signed face crossings"`.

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
run's direction, like the age bins (§3).

**Where a particle is counted**, by its status after the beaching hook at that
step end:

- with `cohort` in `by`, a particle without a cohort (cohort −1: its release point
  outside the `release_label` labels or the `release_depth` edges) adds 1 to
  `no_cohort`, whatever its status;
- otherwise a particle whose status is in the item's `status` set (`ALIVE` by
  default; `ALIVE` and `BEACHED` with `status: alive_and_beached`; or a list of
  status names that always includes `alive`, §4)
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
(§6.11, §9).

### 6.2 Particle weights

Section transports, mass budgets and transport-weighted maps need a weight per
particle (Döös 1995; Blanke & Raynaud 1997). With `statistics.weights: {quantum:
q, units: text}` and `weighted: true` on an item, the run sums the particles'
weights exactly, in fixed point.

- **Where the weight comes from.** The weight `w_p` of a particle is the fifth
  column of its seed row: `lon lat depth release_sec weight`. The depth and the
  release offset must then be written (0 allowed). A pulsed release gives every
  pulse's copy of a seed the weight of its row. Without `statistics.weights` a
  fifth column is ignored, as before.
- **Fixed point.** At start the run forms the integer weight `q_p = rint(w_p /
  quantum)` (int64, halves rounded to even) of every particle, once per leg. The
  items add `q_p` where a count adds 1, so weighted sums are exact integers like the
  counts, independent of the thread count, and add exactly across legs, shards and
  jobs. Zero and negative weights are allowed; the sums are signed.
- **Refused at start**, before any output: a seed row without a fifth column (the
  first such line is named), a weight that is not a finite number, a weight with
  `|w_p / quantum| ≥ 2⁵³` (a larger quantum is the way out), and non-zero weights
  that round to 0 (their number and the smallest of them are named; a quantum at
  most that weight keeps them). The headroom check (§11) uses `max(1, max|q_p|)` as
  the largest term of a weighted array. `weighted: true` without
  `statistics.weights`, and `statistics.weights` without a weighted item, are
  refused at load.
- **The twins.** Every count array of a weighted item gets an int64 twin with the
  same dims: `weight` beside `count`, `outside_weight` beside `outside`, and for a
  `snapshots` item `ended_weight` and `no_cohort_weight`. A label item adds `q_p`
  once per layer, like its count; a crossing item once per crossing. The item
  attributes `weight_quantum` and, when `units` is set, `weight_units` record the
  quantum and the unit. `weight / count` is the mean weight of the counted
  particles in a bin.
- **Reading.** `open_statistics` returns the twins decoded, float64 `raw ·
  weight_quantum`, under the same names, with the attribute `units` when
  `statistics.weights.units` is set. The exact int64 sums stay readable with
  `kelp.statistics.store.read_generation(path)["dense"][item]["weight"][0]` (and the
  other twin names; `read_generation` gives each array as a pair `(array, dims)`).
- **The printed line.** The "Statistics:" summary of the run and `kelp info` print
  `weights: quantum <q> <units>, max |q_p| = <n>, largest relative rounding error
  <e>`, where the error is the largest `|q_p·quantum − w_p| / |w_p|` over the
  non-zero weights (0 when every weight is zero).
- **No weight elsewhere.** The trajectory output, the per-particle crossing table
  and the event rows carry no weight; join them to the seed file by the particle id
  (the global index).
- **Shards, legs and the leg driver.** Each shard reads the fifth column of its own
  seed file (`utils/split_seeds.py` and `utils/sort_seeds.py` copy whole rows, so
  the column stays). The weights are never written into a checkpoint: every leg
  reads the column again, and the compatibility record holds the quantum, the
  units, the particle count, the exact sum `Σ q_p` and the SHA-256 of the `q_p`
  bytes, so a resume with another weight column (other values, or the same values
  in another order) is refused (§7.3). The leg driver of the `kelp-experiment`
  skill reads the column on every leg and passes it to `build_statistics_set(...,
  particle_weights=...)`. A run with several realizations forms the integer weights
  once and shares one read-only array between them.

**Dynamic particle weights (`statistics.weights.property` and `max`).** When a
particle's mass or individual count changes during the run — such as
`bgc_n` from `modules.bgc_traits` (`bgc_traits.md`) — configure
`statistics.weights: {property: <name>, quantum: q, max: M, units: text}`:

- **Configuration and resolution.** `property` must name a `float64` property
  of scope `record` with `restart=True` declared by an active module of the
  run; a run without modules or naming another dtype, scope, or `restart=False`
  property is refused at load, in `kelp info`, and before any output. `max` is
  required with `property` and refused without it (static weights are bounded
  by the seed file's own values). `max` must be finite, `max >= quantum`, and
  `rint(max / quantum) < 2⁵³` (an overflow in `max / quantum` is also refused).
  A dynamic weight does not require a fifth seed column for the statistics (a
  module property declaring `initial_from="seed_weight"`, such as `bgc_n`, uses
  the fifth column when present and falls back to its initial value otherwise).
- **The weight at each step.** Once per step, before any item updates, the set
  reads the property from the **post-step state** (`state.extras[property]`,
  after status resolution and `post_resolve`) for every particle slot and
  quantises `q_p = int64(rint(w_p / quantum))` (half to even) in place into
  `RunContext.weight_q`. Because `rint(max / quantum) < 2⁵³`, every accepted
  value's quotient rounds to an exact float64 integer and casts to int64
  without loss, depending only on the bits of `w_p` and `quantum`: thread
  counts, shards, and restarts produce identical integers. Signed values and
  `q_p = 0` (for example after exponential decay underflows to `+0.0`) are
  accepted on the dynamic path (the static "non-zero weights round to 0"
  refusal does not apply).
- **Bounds and overflow check.** Start values — the seed weight column when the
  property declares `initial_from="seed_weight"` and the file has one, else the
  property's `initial`, or the restart array on resume — are checked finite and
  `|w_p| <= max` before any output and in `kelp info`. During the run, any
  non-finite value or `|w_p| > max` stops the run at that step with a
  `ValueError` naming the smallest failing global particle index (independent
  of thread count), the failing value, the step, and the number of failing
  particles when more than one; earlier checkpoints stay valid.
- **Headroom term.** The int64 overflow check (§11) uses
  `wt = max(1, int(rint(max / quantum)))` from the configuration — never from
  the current or initial values — so every shard, leg, job, and `kelp info`
  check computes the same headroom bound. For example, with `10⁷` particles
  over `8760` hourly steps and `max = 10⁶` individuals: a weighted `budget`
  allows `wt <= 105 289 635` (so `quantum >= 0.0095`), whereas a weighted
  `sums` item on `z` (default `z` quantum `2 m`, `max = 12 000 m`,
  `i_max = 6000`) allows `wt <= 17 548` (so `quantum >= 57`, or `50` with a
  `20 m` depth quantum).
- **Which items accept a dynamic weight.** `counts`, `failures`, `snapshots`,
  `budget`, `crossings` (including `first_of_set` and `log`),
  `horizon_crossings`, `face_transports`, `sums`, and `age_moments` (when no
  module statuses 6–8 are declared) accept `weighted: true` and book each
  particle's step-end `q_p`. The three interval items **`regions`,
  `field_events`, and `field_excursions`** refuse `weighted: true` with a
  dynamic weight, because an interval booked at its end has no single weight
  when the weight changes along the interval.
- **Attributes, printed summary, and float32 precision.** Weighted items of a
  dynamic run carry `weight_property` and `weight_max` beside `weight_quantum`
  and `weight_units`. The run summary and `kelp info` print
  `weights: property <name>, quantum <q> <units>, max <M> (<wt> quanta per
  particle); taken every step from the particle; a value beyond max stops the
  run` (and `kelp info` adds a `start values:` line). Under
  `numerics.output_float32: true`, trajectory records store float module
  properties in float32, whereas the statistics always quantise from the
  float64 state: a float32 trajectory record of `bgc_n` (or another weights
  property) is not the exact weight summed in the statistics store.
- **Compatibility record, resumes, and merges.** For a dynamic weight, the
  `weights` section of the compatibility record holds only the static fields
  `{property, quantum, max, units, particles}` (no live `sum_q` or `sha256`),
  so resumed legs stay compatible as weights change (§7.3). `shards` and `jobs`
  merges compare `quantum`, `units`, `property`, and `max` — refusing to mix a
  static store with a dynamic store or two dynamic stores with different
  `property` or `max` — and sum `particles` in the merged record (§8).
  `compare_statistics` (§9) compares `property` alongside `quantum` and
  `units`, and ignores `max`.
- **Weighted oil mass budgets (`modules.oil`).** Setting `statistics.weights:
  {property: oil_mass, quantum: q, max: M, units: kg}` beside `modules.oil`
  and a weighted `budget` item (§6.9) closes the oil mass budget exactly in
  integer quanta at every sampled step end because `budget` includes the
  `surfaced` status bin alongside `not_released`, `alive`, `beached`,
  `outside` (and `expired` when `time.max_age_days` is set). The oil module's
  preflight requires `quantum` and `max` to match `oil`'s effective
  `mass_quantum_kg` and `mass_max_kg` (`kelp info` prints both) and requires
  `units: kg`. Because the store does not record the setup total `M_tot` for
  dynamic weights, compute `M_tot` in quanta from the seed weight column
  (`n_pulses * sum(rint(w / q))`) or from `P * rint(particle_mass_kg / q)`:
  evaporated mass in a window with `S` sampled step ends is then
  `M_tot * q - sum_status(weight / S)` (`oil.md` §3).
- **Weights that hold the amount of one step (`modules.iceberg`).** The weight
  `berg_dmelt` is the mass that melted in the last step (never including calved
  fragments), not a mass that is still there; it starts anew at every step
  (`PropertySpec.reset`). A weighted item with `every_steps` above 1 would miss the
  melt of the steps between, so it is refused. A weighted `snapshots` item is
  accepted, but it sums only the melt of the single steps that end at its ages.
- **Icebergs.** The weight `berg_mass` with a weighted `budget` item gives the mass
  of ice that is left, by status (released mass minus the sum over all statuses is
  melted plus calved mass). The weight `berg_dmelt` with a weighted `counts`
  item over grid cells gives a map of the meltwater; the item needs `status:
  [surfaced, settled, retired]`. `quantum` must equal the module's
  `mass_quantum_kg` and `units` must be `kg`. A run has one weight, so the two need
  two runs. Complete examples: `iceberg_output.md` §9.

### 6.3 Endpoint samples, quantities and row properties

Items that accumulate velocity or tracer values (`sums`, `age_moments` with
`velocity: true`) or log flow and tracer properties on event rows
(`log_properties`) share one definition of the **endpoint sample** and one
fixed-point **quantities** system.

**The read set (`statistics.variables`).** Any forcing scalar that the statistics
sample — temperature, salinity, or another node-based model variable — is listed
under `statistics.variables` (names must match `[A-Za-z][A-Za-z0-9_]*` without
`__`). Those variables are appended to the run's internal read set (alongside
`mode.sample_vars` and any beaching dry mask), opened through the reader (including
separate scalar files or stores via `data.ncinput_scalars` on HEALPix, NEMO
`cgrid`, and MITgcm, FESOM2 multi-year directories, FESOM 1.4, NEMO, and MITgcm),
probed before any writer exists, and read with
every snapshot, without being written to the trajectory file unless also listed in
`mode.sample_vars`. Velocities (`u`, `v`, `w`) need no entry in `variables:`: the
run reads them already. Direct callers of `run_single_realization` (such as a leg
driver) pass `StatisticsSet.read_vars()` in `sample_vars` on every leg.

**The endpoint sample.** Whenever an item requests a forcing quantity at the step
start (`start`) or step end (`end`), the step loop hands `StatisticsSet.update` a
read-only record (`StepFields`) containing the two forcing brackets of the step
(start and end) and the mesh and numerics settings. When no item needs samples the
loop passes nothing and builds nothing. For a masked set of particles the endpoint
sampler evaluates each requested quantity as a pure function of position and
instant alone (returning `NaN` outside the mask):

- **Position and instant.** `start` uses the pre-step position (after delayed
  releases are activated, so a particle released in the step is sampled at its
  release point and release instant) and the step-start forcing bracket; `end`
  uses the post-hook position and the step-end forcing bracket (in temporal mode
  the bracket at the advanced `sim_time`, falling back to the step's field at the
  final boundary of a `stop` run; in discrete mode the next record
  `file_idx + direction`, wrapped under `cycle`, else the step's record). On a
  rotated mesh the interpolation uses the state's mesh-frame coordinates and
  returns geographic east and north velocities via a per-particle rotation kernel
  (independent of batch size, shards and thread count).
- **Anchors.** The sampler always searches `find_nearest_nodes` (and
  `find_containing_elements` where the interpolator requires an element) at the
  sampled point. It never trusts the state's carried `nearest_node` or `elem`,
  which are −1 before a particle's first step and stale at a BEACHED end point.
- **Velocity (`u`, `v`, `w`) and scalars.** `u` and `v` are evaluated with the
  run's `numerics.uv_interp` (including `edge_leastsq_bc`, `mode.uv_vertical` and
  the particle's layer or depth) with `time_dir = +1` (flow velocity in both
  forward and backward runs). `w` uses `numerics.w_interp` in m s⁻¹ **positive
  down** (matching the trajectory output) and is refused at start on sigma meshes
  (where vertical velocity is a dia-sigma flux) and in 2-D runs. On side-velocity
  meshes (`uv_interp: side`, such as NEMO with `mesh.nemo_grid: cgrid` or MITgcm
  with `mesh.type: mitgcm`), 2-D runs
  evaluate surface side fluxes, 3-D runs evaluate the fractional level coordinate,
  the 3-D side fluxes and `w = (ds/dt)·Δz` (m s⁻¹ positive down, only on the
  masked particles; points outside wet cells return NaN), and scalars use
  `sample_side_cells` (dispatched by `sample_field`). Other
  meshes sample scalars via `sample_field` with `numerics.sample_interp` (using
  each snapshot's `eta` on sigma meshes). `z` and `age` come directly from the
  particle state and clock (no snapshot interpolation).
- **Time blend.** Each quantity is interpolated per particle in each snapshot of
  the bracket and blended per particle as `(1 − α)·x_a + α·x_b`; when `α` lies
  within `1e-12` of 0 or 1, only the single snapshot is loaded and evaluated (so
  a step ending on a record never reads the record beyond it). A NaN in either
  snapshot gives NaN. The blend is O(particles), never a whole-field blend, so it
  may differ at roundoff from the trajectory writer's whole-field blend, and even
  when `numerics.temporal_reconstruction: pchip` is enabled the endpoint sample
  stays this linear blend of the two bracketing records.
- **Cost.** One interpolation per requested quantity, masked particle and
  snapshot of the bracket. Event-row properties sample only the particles that
  actually emit a row in that step; `sums` samples every ALIVE particle on
  sampled steps (making `every_steps` its primary cost lever).

**Quantities, quanta and bounds.** Every value that enters a fixed-point integer
sum (`sums` or `age_moments`) is converted to an integer `I(x) = rint(x / quantum)`
(half to even) and checked against `I_max = int(rint(max / quantum))` in float64
before the cast to int64 (so out-of-range values that overflow int64 are still
detected; `I_max < 2⁵³` is required, and `I_max < 2³¹ − 1` for velocity
components stored in an int32 reference or in `age_moments` release velocities).
Defaults can be overridden, and scalars from `statistics.variables` or fields
used by `age_moments` configured, under `statistics.quantities: {<name>:
{quantum, max}}`:

| Quantity | Units | Default `quantum` | Default `max` | Notes |
|---|---|---|---|---|
| `u`, `v` | m s⁻¹ | `1e-3` | `6.0` | geographic flow velocity |
| `w` | m s⁻¹, positive down | `2e-6` | `1e-2` | 3-D z-level runs only |
| `z` | m | `2.0` | `12000.0` | 3-D runs only |
| `age` | steps | `1` (exact) | scope steps | integer step count, no rounding |
| `u_eddy`, `v_eddy` | m s⁻¹ | locked to `u` / `v` | twice `u` / `v` (configurable) | exact integer difference `I(u) − I(u_ref)` |
| `dx`, `dy` | m | `100.0` | `5.0e+7` | `age_moments` displacement only (refused in `sums`, `log_properties` and `variables`) |
| scalar of `variables:` | dataset's `units` | none | none | **required** in `quantities` for `sums`; not required for `log_properties` |
| `across` / `along` field of `age_moments` | file's units (`units` metadata `None`) | none | none | **both `quantum` and `max` required** in `quantities` under the field's name |
| derived scalar of `derived:` | `kg m-3` | none | none | as a scalar of `variables:` |
| `change_<p>` | units of `p` | locked to `p` | twice the `max` of `p` (configurable) | the change of property `p` across a hold of `change_sums` (§6.5); `max` only |
| `delta_<name>` | units of `name` | locked to `name` | twice the `max` of `name` (configurable) | the change of `name` over one step in a `sums` item (§6.4); `max` only |

Rounding adds a variance term of `quantum² / 12` to any mean square of a quantity
rounded once, and `quantum² / 6` to the mean square of a `delta_<name>` change,
the difference of two rounded ends; `sums` and `age_moments` record this per
quantity in the item attribute `rounding_term`, and no reader or helper subtracts
it. A headroom refusal that names a quantum names the key that sets it: the
quantum of `u` for `u_eddy`, of `p` for `change_<p>`, of `name` for
`delta_<name>`.

`statistics.beyond_max` controls what happens when a finite sample exceeds `max`:

- `refuse` (default): stops the run at that step, naming the item, quantity and
  offending value (whether or not the particle fell inside a bin).
- `count`: excludes the sample from every sum of that item (or block in
  `age_moments`) and adds 1 to the `beyond` array per bin, so a long run does not
  abort on an outlier while keeping exclusions visible.

**Properties on event rows (`log_properties`).** `crossings` (with `log: true`),
`horizon_crossings` (with `log: true`), `field_events` (with `log: true` or
`stream`, or `change_sums` alone) and `regions` (with `log: true`) accept
`log_properties: [<names>]` with names drawn from `u`, `v`, `w`,
`statistics.variables` and `statistics.derived`. Each listed name
adds one float64 column `prop_<name>` to the item's row stream (and records
`[name, units]` in the item attribute `log_properties`, which is written only
when the key is set). For an event at `(g, frac)`, the property value is
`X0 + frac·(X1 − X0)` from the particle's step-start sample `X0` and step-end
sample `X1`, with `frac == 0` returning `X0` exactly (used by `regions` entries
by release) and `frac == 1` returning `X1` exactly (used by `regions` exits and
step-end entries; otherwise a NaN at either end gives NaN). Only particles that
emit a row in that step are sampled. Properties are flow quantities and do not
change sign in a backward run; on a crossing row of a `SURFACED` particle,
`log_properties: [w]` carries the flow's vertical velocity `w` from the two
step-end samples, each at the particle's depth (`z = 0` at an end where it is
`SURFACED`, so a step that enters `SURFACED` blends a subsurface and a surface
sample), not the particle's state velocity.

**Derived scalars: sigma2 (`statistics.derived`).** A derived scalar is computed
from the endpoint samples of two variables of `statistics.variables` and is then
taken wherever an item takes a name of `statistics.variables`: `log_properties`,
`sums` quantities (and `delta_<name>`), `extrema` of `along_path`, the
`vertical.variable` of `face_transports`, `statistics.quantities` and the
properties of `change_sums`. It is never read from the dataset: the read set stays
`statistics.variables`. The one formula is `sigma2_teos10`, the potential density
anomaly referenced to 2000 dbar of TEOS-10:

```yaml
statistics:
  variables: [thetao, so]
  derived:
    sigma2: {formula: sigma2_teos10, theta: thetao, salinity: so}
  quantities:
    thetao: {quantum: 0.01, max: 50.0}
    so:     {quantum: 0.001, max: 45.0}
    sigma2: {quantum: 1.0e-5, max: 50.0}     # only where a fixed-point sum needs it
  items:
    - name: sigma2_map
      type: sums
      by: []
      quantities: [sigma2]
```

For each particle and end of a step, with `t` and `S` the endpoint samples of
`theta` and `salinity`, how the inputs enter the polynomial is decided by
`data.ts_convention` (`configuration.md` §5):

- Under `data.ts_convention: eos80` (default; potential temperature and practical
  salinity — FESOM2, FESOM 1.4, FESOM-C, and NEMO run with `ln_eos80`):

  ```
  pt     = t − 273.15 (theta in kelvin)   or   t (theta in degrees Celsius)
  SR     = S × (35.16504 / 35)                    # Reference Salinity in place of Absolute Salinity
  CT     = gsw_ct_from_pt(SR, pt)                 # Conservative Temperature: potential enthalpy / cp0
  sigma2 = 1 / gsw_specvol(SR, CT, 2000) − 1000   # kg m-3
  ```

- Under `data.ts_convention: teos10` (Conservative Temperature and Absolute
  Salinity — NEMO run with `ln_teos10`):

  ```
  CT     = t − 273.15 (theta in kelvin)   or   t (theta in degrees Celsius)
  sigma2 = 1 / gsw_specvol(S, CT, 2000) − 1000    # kg m-3 (S taken as Absolute Salinity)
  ```

`gsw_specvol` is the 75-term polynomial for the specific volume of seawater of
Roquet et al. (2015). Both polynomials, their constants and the 75 coefficients are
transcribed from the Gibbs SeaWater Oceanographic Toolbox in C, GSW-C 3.05.0-3
(BSD 3-clause licence), operation for operation in the toolbox's evaluation order
(no fused multiply-add, no reassociation): `statistics/eos.py` imports them from
`kelp.api.seawater`, the same library physics modules use for in-situ density, so
the two stay bit-identical. On one platform each path (`sigma2_teos10`
for `eos80`, `sigma2_teos10_ct_sa` for `teos10`) equals the `gsw` toolbox built
without fused multiply-add bit for bit, and a build with it differs by a few units
in the last place (below 1e-12 kg m-3). The compiled kernels and their NumPy
fallbacks give the same bits. What to know before using it:

- **Temperature and salinity convention (`data.ts_convention`).** Set
  `data.ts_convention` from the model run's namelist or documentation: `eos80` for
  FESOM2, FESOM 1.4, FESOM-C and NEMO with `ln_eos80`, or `teos10` for NEMO with
  `ln_teos10`. File metadata cannot decide it (some stores call the salinity
  "practical salinity" with units `g/kg` either way). A wrong choice biases sigma2
  by about 0.02 to 0.17 kg m-3 (0.13 kg m-3 at Conservative Temperature 10 °C and
  Absolute Salinity 35 g/kg).
- **Reference Salinity (`eos80` only).** Under `eos80` the Absolute Salinity anomaly
  is set to zero, which shifts sigma2 by up to about 0.007 kg m-3 in the Southern
  Ocean (0.004 to 0.007 kg m-3 between 40° S and 60° S at practical salinity 34.5
  and 2 °C). Under `teos10` Absolute Salinity is taken as given with no conversion.
- **One equation of state for every model.** It is TEOS-10, not the model's own
  equation of state, so a model's own density surfaces differ slightly.
- **The funnel.** The polynomial is fitted inside the oceanographic funnel and is
  evaluated outside it without a warning; warm surface water referenced to
  2000 dbar lies near or outside it.
- **Units of theta.** The `units` attribute of the theta variable decides:
  `K`, `kelvin`, `Kelvin` (the value minus 273.15, applied to potential temperature
  and Conservative Temperature alike) or `degC`, `deg_C`, `degree_C`,
  `degree_Celsius`, `degrees_Celsius`, `celsius`, `Celsius`, `C` (as is). Any other
  spelling, or no attribute, is refused before any output, and by `kelp info`
  with the dataset, naming the variable and what it found
  (`statistics.derived.<name>.theta: variable <v> has units '<u>'` or
  `has no units attribute`, followed by the valid spellings and
  `(a temperature in kelvin or in degrees Celsius: potential temperature, or Conservative Temperature with data.ts_convention: teos10)`).
- **Units of salinity are not read.** Salinity units are not checked: under `eos80`
  the variable is taken as practical salinity (whether `units` is `1e-3`, `psu` or
  absent), and under `teos10` it is taken as Absolute Salinity in `g/kg`.
- **NaN.** A temperature or salinity that is not finite gives NaN, and so does any
  negative salinity (practical or Absolute).

A derived scalar is computed once per particle and end of a step from the samples
of its inputs, which are shared with every other item that samples them, so a
particle gives the same bits whether it is sampled alone, in a batch or by
another item. On event rows it enters, like every property, linear in `frac`
between the sigma2 of the two step ends. Its units are `kg m-3` in `prop_<name>`
columns, quantities and item attributes. The section key makes the store format
2.

### 6.4 Fixed-point sums and products: the `sums` item

A `sums` item computes exact, reproducible means, second moments, covariances and
eddy kinetic energy on the same bins as `counts`. At every sampled step end
(`every_steps`, `every_steps_origin`, `min_follow_up_days`), every particle with
post-hook status `ALIVE` is sampled at the step end for each listed quantity
(`quantities`, 1 to 16 names) and binned at its post-hook position (`by` from
`cell` or `label`, `depth`, `window`, `cohort`, `age`). A particle with a
declared module status (`SURFACED`, `SETTLED` or `RETIRED`) is not summed in
this version of KELP (§12). Optional `products`
lists pairs `[a, b]` of listed quantities whose integer products `I(a)·I(b)` are
summed (a square is `[a, a]`). When `u_eddy` or `v_eddy` is listed, `reference`
must name a velocity reference in `statistics.references` (§5.6).

**Eddy velocities.** `u_eddy` is formed as the exact integer difference
`I(u) − I(u_ref)` (in float64 from `rint(u / q_u)` minus the reference integer
before testing `u_eddy`'s own bound), and likewise `v_eddy` with `q_v`. The bound
of `u` (or `v`) is applied only when `u` (or `v`) is itself listed in `quantities`.

**Matched validity.** Every sum and product of a `sums` item shares one valid
count `n` per bin, so means and covariances always share one denominator by
construction. Precedence for each eligible particle-step is:

1. Under `beyond_max: refuse`, any finite sample of a listed quantity beyond its
   bound stops the run immediately (whether or not the particle falls inside the
   bins).
2. Otherwise, if any `by` key falls outside its bins, the sample adds 1 to
   `outside` (per layer for a label item, else a scalar) regardless of validity.
3. Else if any listed quantity is non-finite (or the reference cell/layer is
   invalid), the sample adds 1 to `invalid`.
4. Else if any listed quantity is finite and beyond its bound (`beyond_max:
   count`), the sample adds 1 to `beyond`.
5. Else the sample adds 1 to `n`, `I(q)` to each `sum_<q>`, and `I(a)·I(b)` to
   each `sum_<a>__<b>`.

**Arrays and weighted twins.** Dense int64 arrays are `n`, `invalid`, `beyond`,
`sum_<q>`, `sum_<a>__<b>` on the `by` dims, plus `outside`. With `weighted: true`
the item adds the count twins `n_weight`, `invalid_weight`, `beyond_weight`,
`outside_weight` (sums of `q_p`) and the signed int64 weighted sums `wsum_<q>`
(sums of `q_p·I(q)`) and `wsum_<a>__<b>` (sums of `q_p·I(a)·I(b)`). Keeping the
`wsum_*` prefix distinct from `*_weight` leaves the count-twin decoding rule
intact. Item attributes record `quantities` (quantum, max and units per
quantity), `rounding_term`, `beyond_max`, `reference`, `every_steps`,
`sample_phase` (when `every_steps > 1`), `min_follow_up_days`, `last_counted_g`
and `measure = "particle-step sums"`.

**Reading, denominators and EKE.** `open_statistics` keeps every raw int64 array
and attaches decoded float64 derived variables (NaN where the denominator is 0):

- `mean_<q> = sum_<q> · q_q / n` (with the quantity's `units` attribute),
- `moment_<a>__<b> = sum_<a>__<b> · q_a · q_b / n` (raw second moment),
- `cov_<a>__<b> = moment_<a>__<b> − mean_<a> · mean_<b>`,
- and with `weighted: true`, `wmean_<q>`, `wmoment_<a>__<b>`, `wcov_<a>__<b>`
  computed from raw int64 `wsum_*` and raw int64 `n_weight` so `weight_quantum`
  cancels exactly.

`steps_in_window` and `steps_in_window_cohort` are attached as for `counts`, so
`n / steps_in_window` is the mean number of valid particles per bin and window.
Eddy kinetic energy is read via `kelp.statistics.analysis.eke(result, item,
about="reference" | "lagrangian_mean")` (§9), which returns a float64 DataArray
(`units = "m2 s-2"`) using each velocity component's own quantum:
`(sum_u_eddy__u_eddy · q_u² + sum_v_eddy__v_eddy · q_v²) / (2n)` for
`about="reference"`, or `½(var(u) + var(v))` for `about="lagrangian_mean"`. In a
backward run velocities remain flow velocities and `age` still increases in the
run's order of steps.

```yaml
statistics:
  variables: [thetao, so]
  quantities:
    thetao: {quantum: 0.01, max: 50.0}
    so:     {quantum: 0.01, max: 50.0}
  beyond_max: count
  grids:
    hp128: {healpix: 128}
  depth_bins:
    layers: [0.0, 100.0, 500.0, 1000.0, 6000.0]
  windows:
    month: {every: 1M}
  references:
    mean_uv: {grid: hp128, depth_bins: layers, file: mean_uv.nc, u: u_mean, v: v_mean}
  items:
    - name: flow_stats
      type: sums
      grid: hp128
      depth_bins: layers
      window: month
      by: [cell, depth, window]
      quantities: [u, v, u_eddy, v_eddy, thetao, so, age]
      products: [[u_eddy, u_eddy], [v_eddy, v_eddy], [u_eddy, v_eddy]]
      reference: mean_uv
      every_steps: 6
```

**Per-step changes: `delta_<name>`.** A `sums` item whose `quantities` are
`delta_<name>` names sums the change of `<name>` over each sampled step instead of
its value: `<name>` is a scalar of `statistics.variables` or `statistics.derived`
(a quantity with `quantum` and `max`) or, in a 3-D run, `z`. With
`delta_sigma2` this is the diapycnal drift of the particles. For every particle
whose status is ALIVE before **and** after the sampled step `g`:

```
dI = rint(x1 / q) − rint(x0 / q)
```

with `x0`, `x1` the step-start and step-end samples (for `z` the depths of the two
states) and `q` the quantum of `<name>`. The change is the difference of the two
rounded ends, never `rint((x1 − x0) / q)`, so the changes over an uninterrupted
stretch of ALIVE steps add up exactly to `rint(x_last / q) − rint(x_first / q)`.
The sample is binned at the step end by the item's `by`, as every `sums` sample.

- **Which steps count.** The release step counts (the particle is ALIVE from the
  start of the step); the step that strands a particle, every step it rests
  stranded, the resuspension step, the step that ends OUTSIDE or EXPIRED, and
  any step involving a `SURFACED`, `SETTLED` or `RETIRED` particle do
  not; a particle that is ALIVE but does not move adds the change of the field at
  its position. A step with a sample that is not finite at either end (a gap) adds
  to `invalid`.
- **Bounds.** The bound is `statistics.quantities.delta_<name>: {max: m}`
  (`max` only; the quantum is that of `<name>`), by default twice the `max` of
  `<name>`. A change above it, or an end with `|rint(x / q)| >= 2⁵³`, is beyond:
  under `beyond_max: refuse` the run stops naming the item and the physical change
  `x1 − x0`; under `count` it adds to `beyond`.
- **Refused.** `delta_*` and plain quantities in one `sums` item (their steps
  differ: write two items), `reference` with `delta_*`, and `delta_z` in a 2-D
  run.

Arrays and reader are those of every `sums` item: `sum_delta_sigma2`,
`sum_delta_sigma2__delta_sigma2`, the decoded `mean_delta_sigma2` (kg m-3 per
step), `moment_*` and `cov_*`; the item attribute `quantities` lists
`delta_<name>` with the quantum of `<name>`, and `rounding_term` is
`quantum² / 6`. The item samples `<name>` at both ends of the step (24 bytes per
quantity and particle of scratch instead of 8); `kelp info` prints the quantum of
`delta_<name>` in the item's quanta list (`quanta delta_sigma2 1e-05`).

```yaml
statistics:
  variables: [thetao, so]
  derived:
    sigma2: {formula: sigma2_teos10, theta: thetao, salinity: so}
  quantities:
    sigma2:       {quantum: 1.0e-5, max: 50.0}
    delta_sigma2: {max: 0.04}
  grids:
    hp32: {healpix: 32}
  windows:
    month: {every: 1M}
  items:
    - name: drift
      type: sums
      grid: hp32
      window: month
      by: [cell, window]
      quantities: [delta_sigma2]
      products: [[delta_sigma2, delta_sigma2]]
```

### 6.5 Level sets and holds: the `field_events` item

A `field_events` item tracks crossings of level sets `F(x) = level_k` of a static
scalar field `field` (from `statistics.fields`, **lon-lat grid only**; a HEALPix
field is refused, §5.6), with optional excursion offsets `D` and minimum hold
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
| `expired` (only with `time.max_age_days`) | pre-step ALIVE or BEACHED, post-hook EXPIRED (§4) | `(g, 1)`, with the field value at the unchanged position |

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
`direction`, `depth`, `label`, `window`, `cohort`, `age`), plus one outside array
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
  analyse with `kelp.statistics.analysis.dt_crossings` (§9).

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
every property of a row (§6.3), so two columns that name the same instant are equal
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
stands before `label`), and `change_outside` with the dims of `count_outside`;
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
is checked for headroom on its own (§11): a sum by the `i_max` of `change_p`, a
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

### 6.6 Labelled regions: the `regions` item

A `regions` item tracks entries, first entries, exits, completed stays, open
stays, an optional per-particle summary table and optional event rows for
labelled regions.

**Regions as labels.** Regions are always defined by a label map
(`labels`, required — from a label file, `boxes`, or `polygons`, §5.3). Every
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
modules on a C-grid, a particle pushed onto land exits with cause
`outside` (`nemo.md` §5b).

**Dense arrays and binning instants.** With `by` drawn from `cohort`, `window`,
`age` and `group` (all optional; default `[]`), the item writes int64 dense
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
`first_stay_survival` and `stays` (§9).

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
`Σ steps_inside · dt`, and `connectivity(result, item, kind="time")` (§9) reads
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

### 6.7 Moments at listed ages: the `age_moments` item

An `age_moments` item accumulates fixed-point integer sums and cross-products
of particle displacement, cross-field / along-field displacement, release and
current velocity, and Davis velocity–displacement products at listed particle
ages.

**One sample per listed age.** Each particle contributes at most once per
listed age `tau_k`, at the step end whose age in steps `(g + 1) − max(r, 0)`
equals `n_k = tau_k · 86400 / dt` (the `snapshots` event, §6.1). Ages are given
by either `ages_days` (1 to 4,096 strictly increasing ages) or `age_bins`
(which samples at each bin's upper edge `every_days · (k + 1)` up to 4,096
ages); every age must resolve to a distinct whole number of steps of `dt`
(recorded in `moment_steps`). Sampling once per age avoids mixing drift across
an age bin into the variance and makes `step_bound = 1`, so integer headroom
does not grow with the run length. Periodic fold windows are refused.

**Eligibility and denominator identity.** With `by` drawn from `cohort`,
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
fields are refused, §5.6) with the same number of field entries `K`, and their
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
autocovariance are computed by the `kelp.statistics.analysis` helpers (§9). In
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

### 6.8 Particle groups and two-pass runs (`statistics.groups`, `by: group`)

Some analyses split statistics by a particle property that is known only after
a run finishes — for example, final fate, region of arrival, or whether a
particle crossed a front. `statistics.groups` and `by: group` support this as a
reproducible two-pass workflow.

**The groups file.** `statistics.groups: {file: path, var: name}` points to a
NetCDF file with one 1-D row dimension (of any name), an integer `particle`
variable (global particle index in its run, pulses included), an optional
integer `job` variable (omitted for a single-job file, in which case all rows
apply to the reading run's job), and the configured integer group variable
(values `>= 0` fitting in int32). Every particle in the run's `(job,
particle_offset .. particle_offset + n_particles)` range must appear exactly
once; missing or duplicated rows are refused with their counts. Shards read
only their own `[particle_offset, particle_offset + n_particles)` slice.

**`by: group` on every dense item.** When `statistics.groups` is set, `group`
is accepted in `by` on every dense item type (`counts`, `failures`, `crossings`,
`horizon_crossings`, `snapshots`, `sums`, `field_events`, `regions`,
`age_moments`, `budget`, `pair_separation`); using `by: group` without `statistics.groups` is refused at
load. The `group` coordinate of every item is the sorted distinct group values
of the **whole** groups file (not only the values present in one shard), so
shards and jobs align cleanly on merge. On `snapshots`, `group` is also carried
on `outside` and `ended` so every age's row sum holds per group (§6.1).

**Two-pass workflow.**

1. Run **pass 1** to compute the trajectories and whichever statistics decide
   each particle's group (for example, `regions` with `per_particle: true` or
   `log: true`, `crossings` with `per_particle: true`, or `field_events`).
2. Open the pass-1 store (`res = open_statistics(...)`), compute a 1-D array of
   non-negative integers `values` aligned with `res.table("_set")` (which works
   identically on a single run, a shard-merged store or a jobs-merged store),
   and write the groups file with:

   ```python
   from kelp.statistics import open_statistics
   from kelp.statistics.analysis import write_groups

   res = open_statistics("pass1_stats.zarr")
   write_groups("fates.nc", res, values, var="fate")
   ```

3. Run **pass 2** with the same flow configuration, `statistics.groups: {file:
   fates.nc, var: fate}` and `by: [..., group]` on the items you want split.
   Because statistics never alter integration, pass 2 reproduces the pass-1
   trajectories bit for bit.

**What the trajectory key holds and what pass 2 checks.** `write_groups` writes
five global attributes to the NetCDF file:

- `group_values`: sorted distinct int32 group values of the whole file (checked
  against the group variable at start; read by `kelp info` without scanning all
  rows).
- `trajectory_key`: SHA-256 of the trajectory-determining compatibility fields
  common to every job of an experiment — the `run` section without the per-job
  time window keys (`start_time_idx`, `start_date`, `n_steps`, `end_time_idx`,
  `duration_days`, `n_pulses`, `pulse_interval`), without `mode.sample_vars`,
  without `numerics.sample_interp` **unless** a module samples a scalar of the
  run's own output (`resolved.primary_scalars` present), and without
  `data.ncinput_scalars` **unless** `numerics.beaching.enabled` is true with
  `numerics.beaching.dry_mask_var` set, a module samples a primary scalar, or
  `numerics.diffusion.enabled` and `numerics.diffusion.az_enabled` are true with
  `numerics.diffusion.var_az` set (because those files then move the particles);
  `resolved` without `kelp_version` (and without `sample_interp` unless
  `primary_scalars` is present); `data_stat` without `data.ncinput_scalars`
  under the same dry-mask / primary-scalar / `var_az` rule; and `modules` as it is when
  the run has a non-empty `modules:` section (omitted without modules so runs
  without modules keep their key).
- `kelp_version`: the KELP version that wrote the pass-1 store.
- `jobs`: JSON list of per-job entries `{job, n_particles, t_g0_hex}` plus
  `release_fingerprint` (on format-2 stores: SHA-256 of the job's geographic
  release `lon`, `lat`, `z` and `release_time` as little-endian float64 arrays
  in global particle order; when the run's physics modules read seed-file
  columns at release — such as buoyancy's `w_sink: {source: seed_column,
  column: 7}`, or the fifth seed column when a module property declares
  `initial_from="seed_weight"` such as `bgc_traits`'s `bgc_n` — the values of
  those columns follow, each with its column number, so a second pass with
  other values in them is refused; a run that reads none keeps the fingerprint
  of the release alone). A legs merge keeps
  the job's fingerprint, a jobs merge keeps each job's own in its entry, and a
  shards merge carries none (a shard's fingerprint covers its own particles
  only), so a second pass over the whole job is checked against the
  fingerprint only where one is recorded.
- `realization`: the realization of the first pass the groups come from (the
  store's root attribute `realization`; written for every store, format 1 and
  2, whether the run draws random numbers or not). A second pass that draws
  random numbers keyed by the realization (diffusion, stochastic beaching or a
  module's random draws) checks it: each realization draws other numbers, so
  its particles have other fates; every realization of a second pass reads the
  one groups file, and one whose id differs is refused. A two-pass split of
  such a run therefore runs one realization in both passes (`time.num_runs:
  1`), or an ensemble as separate runs with their own seeds
  (`numerics.diffusion.seed`, a module's `seed`), each second pass with the
  groups file of its own first pass. A deterministic second pass does not
  check it, and the groups of one realization serve every realization of the
  second pass as before.

At start, pass 2 checks every attribute before opening any output: a differing
`trajectory_key`, a missing `job` entry, a differing `n_particles`, a differing
`t_g0_hex`, a differing `release_fingerprint` or, in a run that draws random
numbers, a differing `realization` is refused; a differing `kelp_version` emits
one `RuntimeWarning` naming both versions and continues. A hand-built groups
file without `trajectory_key` is accepted with one `RuntimeWarning`, and so is
a file without `realization` for a run that draws random numbers (the
realization is then not checked).

**State and provenance.** The per-particle group index (`4·P` bytes, int32) is
read on every leg and shared read-only across realizations — never written to
a checkpoint. The groups file's SHA-256 enters `input_provenance`, so resuming
or merging with a modified groups file is refused. `compare_statistics` (§9)
ignores `statistics.groups` when comparing stores from different runs.

The simplest fate per particle for a first pass is the end record (§6.12): its
`end_status` column is a ready group value.

### 6.9 The particle budget by status: the `budget` item

A `budget` item counts every particle of the run at every sampled step end by its
status after the beaching hook: not released, alive, beached or outside, in a
run with `time.max_age_days` also expired, and in a run whose modules declare
`surfaced`, `settled` or `retired` also those declared statuses. It answers
how many particles (or, with weights, how much mass) are still drifting, stranded or
lost through an open boundary (or pushed onto land in a run with
physics modules on a C-grid, `nemo.md` §5b) in each window, without the trajectories. It is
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
`every_steps_origin` on the same sampling grid (§3), but it has no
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
`steps_in_window` (the sampled step ends of the window that the store covers, §9);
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
names of `statistics.variables` and the names of `statistics.fields` entries without
a field dim). For each name `q` the table holds `min_<q>` and `max_<q>` (float64) and
the instants `min_n_<q>` and `max_n_<q>` (int64) at which they were met. Samples are
taken in the particle's order of instants and replace the running value only when
strictly smaller or larger, so the first occurrence wins a tie; NaN samples are
skipped, and a particle without a finite sample keeps NaN and −1. `z` is the
particle's depth; `u`, `v`, `w` and the variables are endpoint samples in flow sense
(§6.3: velocities keep their sign in a backward run); a field is evaluated at the
position, bilinearly on a lon-lat grid and at the nearest pixel on a HEALPix grid.
The item attribute `extrema_units` gives the units (`m`, `m s-1`, the variable's
`units` attribute, or none for a field).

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
in a 2-D run, `w` on a sigma mesh, and the item together with
`numerics.periodic_lon` or `periodic_lat`. The table is binned after the run with
`bin_table` (§9).

### 6.11 Positions at ages and the seed lattice

With `per_particle: true` a `snapshots` item (§6.1) also keeps where each particle
was at each of its ages: a table with the dims `(particle, snapshot_age)` holding the
geographic `lon` and `lat`, the depth `z` in 3-D runs (float64) and `state` (int8:
0 `not_reached`, 1 `alive`, 2 `beached`, 3 `outside`, then `expired` in a run
with `time.max_age_days`, then every declared module status `surfaced`, `settled`,
`retired` in code order; item attribute `position_states`). The code of a state
is its position in `position_states` — for example, `surfaced` is 4 without
`time.max_age_days` and 5 with it — so read codes by name from `position_states`, or
from `flag_values` and `flag_meanings` on the column (§6.12).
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

Three helpers read the table after the run (§9): `positions_at_age` gives the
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

### 6.12 The end record (`statistics.end_record`)

With `statistics.end_record: true` the run keeps, for every particle, the outcome
that stands at the end: whether it is still drifting, stranded or gone out of the
domain (in a run with physics modules on a C-grid, `outside`
with reason `OUT_OF_BOUNDS` also includes particles pushed onto land or starting
on land, `nemo.md` §5b), when and where that happened, and how often it was
resuspended. The record
belongs to the set, not to an item, and is written as columns of the `_set` table:

| Column | Type | Meaning |
|---|---|---|
| `end_n` | int64 | the step end of the standing outcome; −1 for none |
| `end_status` | int8 | 0 `none`, 1 `beached`, 2 `outside`, `expired` in a run with `time.max_age_days`, then `settled` and `retired` where declared by the run's modules (in code order; never `surfaced`); **not the codes of `status` in the trajectory file**; `flag_values` and `flag_meanings` name them |
| `end_reason` | int8 | the reason code (the codes of `failure_reason` in the trajectory file; `flag_values`, `flag_meanings`), only when the run tracks failure reasons |
| `end_lon`, `end_lat`, `end_z` | float64 | the geographic position (NaN for none); `end_z` is 0 in a 2-D run |
| `resuspensions` | int32 | the number of resuspensions |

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
`snapshots` table (§6.11), `first_cause` of `regions` (§6.6), `cause` of
`pair_separation` (§6.14), and on the coordinate `reason` of a `failures` item as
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
store's last covered step and is read as censored there (§9): a particle stranded
or settled, later returned to a mobile status and still drifting at the end has
none.

The record costs 38 bytes per particle (37 without the reason) and its checkpoint
copy; it rides the standalone restart as `restart_stats___set__<column>`, in the
group that also holds the cohorts, and a restart without one of its columns is
refused. Merges keep the last leg's columns and concatenate those of shards and
jobs; a `jobs` merge rebases `end_n` where it is ≥ 0 (§8). The summary and
`kelp info` print `end record: 38 B per particle`.

**A fate split in two passes.** `end_status` is a ready group value for the two-pass
workflow of §6.8:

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

### 6.13 Hash classes and the class spread (`statistics.classes`, `by: class`)

A statistic from a finite number of particles carries a sampling error: another set
of release points and times of the same density would give a slightly different map,
fraction or transport. Hash classes estimate this error from the run itself.
`statistics.classes: {count: K, seed: s}`, with `2 ≤ K ≤ 64` and an integer seed
`s ≥ 0`, puts every particle into one of `K` classes, `class = h mod K`, where `h` is
the 64-bit particle hash of its global index, the job key `statistics.job` and the
seed, with a purpose of its own (the trajectory sample of §10 and the stream sample of
`field_events` have other purposes, so one seed gives independent selections). The
class depends on nothing else: a particle has the same class in a shard as in the
unsharded run and on every leg, and the same index in two jobs falls into independent
classes. The classes are recomputed at every start (1 byte per particle) and never
checkpointed; `classes` is part of the statistics configuration, so a resume and every
merge compare it.

With `class` in its `by` (valid on every dense item type but `pair_separation` once
`statistics.classes` is set, refused without it), an item gains the dim `class` with the coordinate `0 … K −
1` (every class, also when a small run leaves one empty), and every array that
carries the `by` dims becomes `K` times larger. On a `snapshots` item the class also
splits `outside` and `ended` (§6.1), so a fraction at an age has its own denominator
in every class. Merges add the class arrays by coordinate value, and
`compare_statistics` compares `classes`.

**The class spread.** Each class is a random subsample of about `1/K` of the
particles, drawn across all release points and times, so the `K` class values `x_k`
of a bin are independent estimates of the same quantity at `1/K` of the sample size.
`class_spread(result, item, array, ratio_to=None)` (§9) returns, over every dim but
`class`:

- for a sum: `total = Σ x_k` and `standard_error = √(K·s²)`, with `s²` the sample
  variance of the class values (divided by `K − 1`);
- for a ratio `R = Σ A_k / Σ B_k` (a fraction, a mean, a fraction at an age with its
  per-class row sum): `ratio` and the delete-one-class jackknife
  `standard_error = √(((K − 1)/K)·Σ (R_(k) − mean R_(·))²)` with `R_(k) = (Σ A − A_k) /
  (Σ B − B_k)`. The ratio is NaN where `Σ B = 0`, its standard error also where a
  leave-one-out denominator is 0.

A named fixed-point sum of a `sums` or `age_moments` item is decoded with its quanta
first, so `class_spread(res, "flow", "sum_u", ratio_to="n")` gives the mean of `u`
with its error; arrays passed as xarray objects are used as given:

```python
ds = res.items["where_after"]                                   # snapshots by [cell, cohort, class]
reached = ds["count"].sum("cell") + ds["outside"] + ds["ended"].sum("end_state")
frac = class_spread(res, "where_after", ds["count"], ratio_to=reached)   # ratio, standard_error
```

**What the spread measures.** The sampling of release points and times by the
particles (and, in a run with diffusion, the sampling of the random walk): the error
of this run's result that more particles would reduce. It does not measure the
variability of the flow, nor errors of the forcing, the model, the time step or the
interpolation, which all classes share. With few classes the estimated standard error
is itself uncertain (for normally distributed class values by a relative amount of
about `1/√(2(K − 1))`), which is the price to set against arrays `K` times larger.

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
reached its maximum age (`time.max_age_days`, §4), else `beached`: the precedence is
outside > expired > beached, and it does not depend on which member is listed first.
The `cause` coordinate holds `beached`, `outside` and, only in a run with
`time.max_age_days`, `expired`. A pair that the run never releases adds nothing.

**Separations at listed ages.** With `ages_days` (1 to 256 ages, each a whole
number of steps of `dt`, as in §6.1) every pair is classified once at each listed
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
   `separation` of §6.3: quantum 100 m and max 2.1e7 m by default, set by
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
is censored at the store's last covered step (§9). A pair the run never released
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
weights (§8). `compare_statistics` compares `max_cluster`. The memory estimate adds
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

### 6.15 Transports through the faces of a lon-lat grid: the `face_transports` item

A `face_transports` item counts how many particles cross each face of the cells of
a lon-lat grid, with a sign: a crossing toward larger longitude, latitude or depth
adds +1 to its face and a crossing the other way −1. With particle weights
(`weighted: true`, §6.2) each crossing also adds the particle's weight with that
sign, so a run seeded by transport (§6.19) gives the volume transport of its
trajectories through every face, and the helpers of §6.16 turn the faces into a
divergence, a barotropic streamfunction and an overturning streamfunction.

```yaml
statistics:
  grids:
    g1: {lonlat: {lon: [-180.0, 180.0, 1.0], lat: [-80.0, 90.0, 1.0]}}
  depth_bins:
    layers: [0.0, 100.0, 500.0, 1000.0, 6000.0]
  weights: {quantum: 1.0, units: m3 s-1}
  items:
    - name: transport
      type: face_transports
      by: []
      grid: g1
      faces: [east, north, down]
      vertical: {depth_bins: layers}
      weighted: true
```

**Keys.** `grid` (required) names a lon-lat grid of `statistics.grids`; a HEALPix
grid is refused, because its pixels have no faces along lines of longitude and
latitude. `faces` lists the face families, each at most once: `east` (the faces on
lines of longitude, crossed by eastward or westward motion), `north` (the faces on
lines of latitude) and `down` (the depth edges of a depth-bin definition); the
default is `[east, north]`. `vertical` adds a vertical axis to the `east` and
`north` faces: `{depth_bins: <name>}` (the depth bins of `statistics.depth_bins`)
or `{variable: <name>, edges: [e0, e1, ...]}` (a scalar of `statistics.variables`
with at least two finite, strictly increasing edges, for an axis of temperature,
salinity or density). `down` needs `vertical: {depth_bins: ...}`, whose edges are
then the depth faces. `by` takes `window`, `cohort`, `class` and `group`; the
window of a crossing is the window of its crossing instant. `weighted` (default
`false`) keeps a weighted twin of every array. Refused: `down` or
`vertical.depth_bins` in a 2-D run, the item together with `numerics.periodic_lon`
or `periodic_lat` (the periodic fold moves a particle without a path between its
two positions), and the usual errors of the section (§7.5 of the configuration
reference).

**Who is counted.** The steps of a line crossing (§4): mobile before the step
(`ALIVE` or `SURFACED`), not `OUTSIDE` or `NOT_RELEASED` after the beaching hook
(`ALIVE`, `BEACHED`, `EXPIRED`, `SURFACED`, `SETTLED` or `RETIRED`), and moved.
A step from the
position before the step to the position after the hook is the straight segment
of §5.4 in the chart of degrees, lifted continuously across the antimeridian;
on a rotated mesh both positions are geographic. The step that takes a particle
out of the domain (OUTSIDE) is not counted, so the particle's last counted
position is where its path ends.

**The walk.** The grid lines a step crosses follow from the **edge counts** of its
two ends: the number of grid lines at or below each coordinate, the grid's own
half-open rule (a point exactly on an edge belongs to the cell that starts there,
§5.1). This is done separately for longitude, latitude and, with `down`, depth. On
a grid that spans the whole globe the longitude lines repeat every 360°; on a
regional grid the stretch from its last longitude edge to its first edge one turn
later is one column outside the grid. Every crossed line gets the fraction `frac`
of the step at which the segment reaches it, the lines are ordered by `frac`, then
by family (longitude, latitude, depth), then by index, and the walk starts in the
cell of the step's start and moves one cell per line. A longitude line adds to
`east` at the row of the walk's current cell, a latitude line to `north` at its
column, a depth edge to `down` at its row and column. The transverse index of a
face is always that of the walk, never one computed from an interpolated
position, so the walk ends in the cell of the step's end whatever the rounding of
`frac` near a grid corner.

**The cell identity.** For every cell of the item and every set of eligible steps

    inflow − outflow through the cell's faces = step ends in the cell − step starts in the cell

holds exactly, in integers (and in the integer weight sums). Because the end of one
step and the start of the next are the same floating-point numbers, they lie in
the same cell, and the identity adds up along every path: a path that starts and
ends in one cell leaves no trace in its divergence. The identity covers:

- without `vertical`: the 2-D cells `(lat, lon)`;
- with `down` listed: the 3-D cells `(depth bin, lat, lon)`, the vertical index of
  a horizontal face being the walk's depth bin;
- with a vertical axis taken at the crossing (`vertical: {depth_bins}` without
  `down`, or a scalar axis): the 2-D cells after the faces are summed over the
  vertical axis, **provided no crossing fell outside the vertical bins**. Such a
  crossing is in `outside`, not on a face, and so is a crossing with a `by` key of
  −1 (no window, no cohort); read `outside` before trusting the identity of a
  slice.

**Signs and backward runs.** The sign of a crossing is `s = (sign of the walk) ×
(run direction)`: positive toward larger longitude, latitude and depth **in
physical time**, also in a backward run. A backward run therefore gives the same
faces as the forward run that follows the same water forward, and its identity
reads with the two ends exchanged: in physical time each step goes from the run's
end position to its start position.

**The store.** The dims of each array are the `by` dims, in the listed order,
followed by the item's own:

| Array | Own dims | Lengths |
|---|---|---|
| `east` | `[vertical,] lat, lon_edge` | `[V,] nlat, M` |
| `north` | `[vertical,] lat_edge, lon` | `[V,] nlat + 1, nlon` |
| `down` | `depth_edge, lat, lon` | `nd + 1, nlat, nlon` |
| `outside` | `face` (no `by` dims) | the number of listed families |

`M` is `nlon` on a grid that spans 360° (edge 0 and edge `nlon` are one face) and
`nlon + 1` on a regional grid. Only the listed families are written. The
coordinates are `lat` and `lon` (the cell centres), `lat_edge` (all `nlat + 1`
latitude edges) and `lon_edge` (the first `M` longitude edges) — these four always,
whatever the listed families, so the helpers and the merges can align on them —,
`depth_edge` (the depth edges, with `down`), `vertical_lo` and `vertical_hi` (the
bins of the vertical axis, on the dim `vertical`, which exists only with the key)
and `face` (the listed families, in the order `east`, `north`, `down`); the `by`
coordinates are those of the event items (§6). The index of a family on `face` is
its position among the listed families. All arrays are int64. The attributes are
`measure = "signed face crossings"`, `sign_convention` (the sentence of the sign
rule above), `faces`, `vertical` (`"none"`, `"depth_bins:<name>"` or
`"variable:<name>"`), `vertical_from` (`"walk"` with `down`, `"crossing"` for a
vertical axis without it, `"none"` without the key), `vertical_units` (only with
the key: `"m"` for depth bins, the variable's `units` when the data have them,
else left out) and `lon_full_turn` (1 on a grid that spans 360°, else 0).

**`outside`.** A crossing without a face adds 1 to `outside` at its family's entry,
**unsigned**: a crossing whose transverse index lies outside the grid (a parallel
crossed east or west of a regional grid, a meridian crossed north or south of the
grid's latitude range, a depth edge crossed outside the grid), a horizontal
crossing whose vertical bin lies outside the vertical axis (above the first or
below the last edge, or a scalar sample that is NaN at either end of the step,
except for a crossing exactly at a step end, which takes that end's sample), and a
crossing with a `by` key of −1. The crossings of the grid's outer edges themselves
are faces: they are the flow into and out of a regional grid.

**The vertical bin of a horizontal face.** With `down` listed it is the walk's
depth bin, the bin of the cell the walk is in when it crosses the line, so the
`east`, `north` and `down` faces close the 3-D cells. With `vertical: {depth_bins}`
and without `down` it is the bin of the depth interpolated linearly along the step
to the crossing. With `vertical: {variable, edges}` it is the half-open bin of the
scalar interpolated linearly to the crossing between the particle's step-start and
step-end samples (the endpoint samples of §6.3, taken only for the particles that
cross a listed horizontal family in the step).

**Weights.** With `weighted: true` the twins `east_weight`, `north_weight`,
`down_weight` and `outside_weight` add `s·q_p` where the arrays add `s` (and
`|q_p|` to `outside_weight`), as exact integers in units of the weight quantum
(§6.2); `open_statistics` decodes them to float64.

**Headroom, memory and cost.** One particle crosses one face at most once per
step, so `east`, `north` and `down` have multiplicity 1, with the window step bound
when `window` is in `by` and the planned steps otherwise; `outside` takes up to one
entry per crossed line, so its multiplicity is the number of grid lines of the
item (`M + nlat + 1`, plus `nd + 1` with `down`) over the planned steps (§11). The
item keeps no per-particle state (nothing goes into a checkpoint) and needs 48
bytes per particle of scratch in a step. Its bins are the elements of its listed
face arrays together (`outside` and the twins are not bins); its bytes are those
of every array. A 1° global grid (360 × 180 cells) with 50 depth bins and the
three families holds 9,802,800 bins, 78 MB (78,422,424 bytes), twice that with
weights. The run summary prints the bins per family, for example
`flux (face_transports, by []): 843840 bins (east 259200, north 260640, down 324000), 6.4 MiB`,
and `kelp info` adds the grid, the vertical axis and the faces (§11). The cost of
the item has not been measured yet.

**Merges and restarts.** The arrays are dense and add like the counts: shards,
legs and jobs merge bit for bit (§8), windows on the union of their keys, and a
resumed or continued run equals the uncut run.

**What the result is.**

1. **One pass sums every trajectory**, also those still under way when the run
   ends. A release position is a source of the identity, the last counted
   position a sink, so the faces of one pass hold open stream tubes wherever
   particles were released or still drifting at the end. Streamfunctions of
   complete paths only, or split by the particles' fate, need a second pass with
   `by: group` (§6.8): the first pass writes the end record (§6.12), its
   `end_status` (or the first line reached, §6.17) becomes the groups file, and
   the second pass splits the faces by group.
2. **The faces are geographic, not the model's.** The result is the transport of
   KELP's trajectories: exact as bookkeeping, and non-divergent only as far as the
   trajectories conserve volume. Velocities interpolated from nodes or elements
   do not conserve volume exactly, so closed paths are rare in long runs and the
   divergence of a cell holds the trajectories' own convergence; on the NEMO
   C-grid path the trajectories follow the model's flux field, which conserves
   volume up to the time stepping. Faces of the model's own grid are not available
   in this version.
3. **A scalar axis needs a scalar the data hold or derive.** `vertical: {variable:
   ...}` samples a variable of the dataset or a derived scalar: a density axis takes
   a density variable of the data or the derived sigma2 of `statistics.derived`
   (§6.3).

### 6.16 Divergence and streamfunctions from the faces

Three post-run helpers of `kelp.statistics.analysis` read a `face_transports` item.
Each takes `(result, item, *, weighted=None)`: `weighted=None` means weighted when
the item has weight twins, `True` asks for the weight sums (refused without twins)
and `False` for the signed particle counts. Weighted results are computed in exact
int64 arithmetic on the stored integers and decoded once by the weight quantum, so
the residual or the divergence of a closed set of paths is exactly 0.0. The
`units` attribute is the item's `weight_units` when it is weighted and has units
(left out otherwise) and `"particles"` for counts; the attribute `time_division =
"none"` says that **no helper divides by a time**. A missing family is refused by
name, never read as zero.

```python
from kelp.statistics import open_statistics
from kelp.statistics.analysis import (barotropic_streamfunction, face_divergence,
                                      overturning_streamfunction)

res = open_statistics("tracks_stats.zarr")
div = face_divergence(res, "transport")             # divergence, outside
psi = barotropic_streamfunction(res, "transport")   # psi_north, psi_east, residual
moc = overturning_streamfunction(res, "transport")  # psi on (vertical_edge, lat_edge)
```

**`face_divergence`** (needs `east` and `north`) returns `divergence` on
`(<by>..., [vertical,] lat, lon)` = outflow − inflow of every cell: the east face
minus the west face of `east`, the north face minus the south face of `north` and,
with `down` listed, the lower face minus the upper face of `down`. By the cell
identity it equals the step starts minus the step ends in the cell **in
physical-time order**: in a backward run each step's physical end is its start in
the run, so a particle tracked backward from A to B is a source (+) at B and a sink
(−) at A. A closed set of paths has zero divergence everywhere; an open stream tube
is a source where it starts and a sink where it ends. With `down` listed the result
is per depth bin; otherwise the faces are summed over the vertical axis first, and
that sum holds the identity only when no crossing fell outside the bins, so the
item's `outside` (or `outside_weight`) is returned beside the divergence. The
attributes are `units`, `convention`, `time_division` and `vertical_sum` (1 when a
vertical axis was summed).

**`barotropic_streamfunction`** (needs `east` or `north`) works on the grid corners
`(lat_edge J, lon_corner I)`, `I = 0 … nlon` (`lon_corner` holds all `nlon + 1`
longitude edges; on a grid that spans 360° the last corner is the first one a turn
later). With `E` = `east` and `N` = `north` summed over the vertical axis:

    EJ[J, I] = sum over j < J of E[j, I mod M]
    NI[J, I] = sum over i < I of N[J, i]
    psi_north[J, I] = -EJ[J, 0] + NI[J, I]   # up the first meridian, then along the parallel J
    psi_east[J, I]  =  NI[0, I] - EJ[J, I]   # along the first parallel, then up the meridian I
    residual        =  psi_north - psi_east

so that the eastward transport is `−∂ψ/∂y` and the northward transport `∂ψ/∂x`
(the usual oceanographic sign convention, e.g. Gill 1982, Vallis 2017: a
counter-clockwise gyre is a minimum of ψ), and both paths start at **one corner**,
the corner of the grid's first latitude and longitude edges, where ψ is zero. The
`residual` is the **horizontal** divergence (the `east` and `north` faces only,
summed over the vertical axis) summed over the cells south-west of each corner: it
is exactly zero for every set of paths whose vertically summed horizontal flow is
divergence-free — a circumpolar current, a gyre across the grid's first meridian
and a flow through a regional grid included — and nonzero exactly where open tubes
start or end. With `down` listed the residual is not the depth sum of
`face_divergence`, which also holds the `down` faces of the first and last depth
edges: a closed overturning cell that crosses an outer depth edge has zero
divergence and a nonzero residual. With one horizontal family there is one path
and no residual: `psi_north = NI` alone (the first meridian taken as a streamline,
`anchor = "first meridian"`) or `psi_east = −EJ` alone (the first parallel,
`anchor = "first parallel"`); with both, `anchor = "corner"`. The result is a
Dataset with the attributes `units`, `convention`, `time_division` and `anchor`.

**`overturning_streamfunction`** (needs `north` and a vertical axis) returns the
DataArray `psi` on `(<by>..., vertical_edge, lat_edge)`: `psi[K, J]` is the sum
over the vertical bins `k < K` and over longitude of `north[k, J, lon]`, the net
northward transport through the latitude edge `J` between the first vertical edge
and edge `K`. `psi` is zero at the first configured edge: for depth bins the
shallowest depth edge, which is the surface only when that edge is 0 m (with edges
from 10 m the reference is 10 m, and the crossings above it are in `outside`, not
in `psi`); for a scalar axis its smallest edge. A northward upper flow over a
southward deeper flow gives a positive `psi` between them. `vertical_edge` carries
the item's `vertical_units`; the attributes are `units`, `convention`,
`time_division` and the item's `vertical`. A streamfunction anchored at the bottom
instead of the first edge differs from this one by the net transport through each
latitude edge where that is not zero.

**Two readings of the units.** The helpers sum what the particles carry. Seeded by
transport (§6.19) at **one release instant**, each particle is a stream tube of the
flow through the section at that instant, its weight a transport in m³ s⁻¹, and the
faces and streamfunctions are the transport of those tubes (a steady-flow reading).
Seeded at **several release instants**, the sums add the transports of every
instant: divide them by the number of instants for the mean transport through the
section over the release period, or give each seed the volume it carries (its
transport times the interval between release instants, in m³) and divide the sums
by the release period.

### 6.17 The first line reached (`first_of_set` on `crossings`)

`first_of_set: true` on a `crossings` item keeps, for every particle, the first
line of the item that it reaches: its first crossing of **any** of the item's lines
that the item keeps (inside the line's `depth_range`, whatever the item's bins), in
the run's order of steps and, within a step, by `frac`, then by piece (the item's
attribute `first_hit_order`). Later crossings never change it; they are still
counted in `count` and written as rows. The key may be combined with
`per_particle` and `log`.

The four per-particle columns go into the item's end-of-store table (row dim
`particle`, beside the `per_particle` summary when that is set):

| Column | Type | Meaning | "No hit" |
|---|---|---|---|
| `first_hit_line` | int32 | index into the item's `line` coordinate (written whenever the key is set, also without `line` in `by`) | −1 |
| `first_hit_g` | int64 | the step of the crossing | −1 |
| `first_hit_frac` | float64 | where along that step | NaN |
| `first_hit_direction` | int8 | 0 from the `−` side to the `+` side, 1 the reverse, in physical time (§5.4) | −1 |

The hit is also counted once, with the `by` keys of that crossing, in the dense
array `first_hit` (the dims of `count`), or in the scalar `first_hit_outside` when
one of its keys is −1 (no window, age bin, depth bin or cohort); a weighted item
adds the particle's weight to the twins `first_hit_weight` and
`first_hit_outside_weight`. So `first_hit.sum() + first_hit_outside` is the number
of particles with a hit, and the particles without one are those with
`first_hit_line == −1` in the table. The state costs 21 bytes per particle, goes
into every checkpoint and restart, and is refused by name when a restart lacks one
of the columns. `kelp info` and the run summary add `; first line reached: 21 B per
particle` to the item's line. `first_of_set: false` writes nothing more than the
item without the key, but makes the store format 2 like any format-2 key.

**Merges.** Shards and jobs concatenate the table, legs keep the last; a jobs merge
rebases `first_hit_g` where it is ≥ 0 and keeps −1, while `first_g` and `last_g`
of the summary keep their rule (rebased where `count > 0`). The dense arrays add.

**The section-to-section matrix.** With seeds weighted by transport on one section
(§6.19) and the item's lines as the possible destinations, `first_hit_weight` with
`by: [line]` (and `cohort` with release-label cohorts, for several release
sections) is the transport from the release section to each final section, and
`direction` in `by` separates the two senses of arrival. The particles that reached
no line are read from the table. KELP's statistics never stop a particle, so this
key does not cut a transport field off at the final section: the faces of a
`face_transports` item in the same run still hold every particle's whole path.

```yaml
statistics:
  weights: {quantum: 1.0, units: m3 s-1}
  items:
    - name: gates
      type: crossings
      by: [line, direction]
      lines:
        inline:
          - {name: north_gate, coords: [[-20.0, 66.0], [-5.0, 66.0]]}
          - {name: south_gate, coords: [[-20.0, 60.0], [-5.0, 60.0]]}
      first_of_set: true
      weighted: true
```

### 6.18 The velocity a run reads: `sample_velocity` and `FlowSampler`

`kelp.statistics.sample_velocity(config, lon, lat, z=None, *, release_sec=0.0)`
returns the horizontal velocity that the run of a configuration reads at given
points, for particles released `release_sec` seconds after the start: the eastward
and northward components in m s⁻¹, geographic, in the sense of the flow (also for a
backward run), NaN where the run has no velocity (outside the mesh; on the NEMO
C-grid path outside every cell). A configuration whose modules mask the primary
velocity with an ice concentration (pure ice), lock particles to a stream ice
velocity (two-state sea ice), or add `velocity_add` terms (`windage`, `stokes`)
is refused: the sampler would return another velocity than the one the run moves
with. `FlowSampler(config)` keeps the data open for many
calls (`velocity(lon, lat, z=None, *, release_sec=0.0)`, `release_instant`,
`bed_depth`, `close`, and use as a context manager); `config` is an `AppConfig` or
the path of its YAML file and is never changed.

```python
from kelp.statistics import FlowSampler

with FlowSampler("run.yaml") as fs:
    u, v = fs.velocity([5.0, 5.1], [60.0, 60.0], [10.0, 10.0], release_sec=86400.0)
    bed = fs.bed_depth([5.0, 5.1], [60.0, 60.0])   # metres, positive down
```

**What it serves.** The sample is the velocity the run's step evaluates first at the
point: the run's field at the instant (the two records blended in time, then
interpolated in space with the run's `numerics.uv_interp`, its layer or depth rule
and, on a side-velocity C-grid path (NEMO `nemo_grid: cgrid`, MITgcm), its face fluxes). The time axis is the run's own: the
record times from the reader or from `data.time_stamp` / `data.time_window`, or
shifted to the window centres under `data.time_averaging: mean`; without
`data.time_averaging` the mesh type's default applies as in a run (`mean` for
FESOM2, HEALPix, and MITgcm, `instant` for the others). The run starts at `time.start_date`,
forward or backward. A release offset stands for the release step `r =
rint(release_sec / dt)` (the rule of the seed file's fourth column), and
`release_instant(release_sec)` returns `r` and its instant: with temporal
interpolation the run's clock at the start of step `r` (advanced by `dt` per step
and set onto a record whenever a multistage step reaches it), in discrete mode the
record `start + r × direction`; `time.on_exhausted: cycle` wraps the instant as the
run does. On a sigma mesh the layer is taken from the surface at the instant; on a
rotated mesh the points are rotated into the mesh frame and the velocity turned
back to geographic components; a point in the ghost band of a periodic window is
folded into the window. The sample equals the start velocity of the run's step at
that release step bit for bit. With `numerics.temporal_reconstruction: pchip` the
field is the linear blend of the two bracketing records (equal to the run on a
record). In a 3-D run `z` (metres, positive down) is required; in a 2-D run it is
refused.

**What it refuses**, naming the key, before any data variable is read:

- a configuration without `numerics.dt` (a run can detect the step from the
  records; the sampler needs it to place the release steps);
- a configuration without `time.start_date` (a run that starts at
  `time.start_time_idx` or, backward, at `time.end_time_idx`): the sampler takes
  the start from a date, as a driver of resumable legs does;
- a dataset whose time coordinate cannot be decoded into dates.

Every other configuration that a run refuses before its first step is refused with
the run's own functions, messages and order: `mode.uv_vertical`, the discrete
cycle and `dt`, the starts of the realizations and the step grid of RK
integrators, `time.max_age_days`, `time.release_dates`, the diffusion composition,
the probes of `mode.sample_vars` and `beaching.dry_mask_var`, the option checks
(the velocity layout, the exact C-grid options, NEMO in 3-D off the C-grid path,
a spatially varying Kh, the periodic windows, rk45, vertical diffusion) and the
beaching inputs. A release offset must be a finite number ≥ 0. An instant outside the records under
`time.on_exhausted: stop` raises an error with the instant and the range of the
records, and a record that the run's step at the instant reads and that the reader
refuses gives the reader's error here as in the run. The refusals of the seeds,
the outputs, the restarts and the `statistics:` section stay with the run, which
the sampler does not start; in a multi-realization run the first realization's
start is used (the starts of the others are checked).

**`bed_depth(lon, lat, *, release_sec=0.0)`** (3-D runs) gives the depth a particle
of the run is kept above: on a z-level mesh (FESOM2, HEALPix, FESOM 1.4) the bottom
depth of the nearest node, never below the deepest level of the mesh; on a sigma
mesh (FESOM-C) the depth of the deepest interface the run keeps, `(1 − sigma[-1])·H`
with the column height `H = max(depth + eta, Dmin)` at the release instant,
interpolated as the run's step interpolates it (`numerics.w_interp`): that is `H`
itself unless `mode.max_levels` cuts the levels above the bed;
on a side-velocity C-grid path (NEMO `nemo_grid: cgrid`, MITgcm) the floor of the cell that holds the point (the partial
bottom cell's own thickness for shrunk partial cells), at and below which the run's
velocity is zero (0 in a dry cell, NaN outside every cell).

The module is imported lazily as `kelp.statistics.sample_velocity` /
`kelp.statistics.FlowSampler`; neither a run nor `kelp info` imports it. It opens
its own dataset, reads in the calling thread only the records the run's step at an
instant reads, keeps its own snapshot cache, and does not use
`numerics.shared_fields_dir`, `prefetch_size` or `prefetch_background`, which
change where and when a run reads its records but never their values.

### 6.19 Seeds weighted by transport: `utils/seed_by_transport.py`

`utils/seed_by_transport.py` writes a seed file along a section whose fifth column
is the volume transport each seed carries (m³ s⁻¹), computed from the velocity the
run of a configuration reads (§6.18). A run that reads the file with
`statistics.weights` and weighted items sums those weights where the particles
cross lines or faces: the sense of each crossing gives the transport its sign, so
the weighted crossings of the release section add up to the section transport, and
the faces of a `face_transports` item and the streamfunctions of §6.16 are
transports.

```bash
python utils/seed_by_transport.py job.yaml [--force]
```

The job file (an example with comments: `utils/seed_by_transport_example.yaml`;
paths relative to the job file; every key checked, unknown keys refused):

| Key | Default | Meaning |
|---|---|---|
| `config` | required | the run configuration (YAML): mesh, data, time with `start_date`, numerics with `dt`, mode |
| `section` | required | `{file: section.geojson}` or `{inline: [{name, coords: [[lon, lat], ...]}]}`, as `crossings.lines` (§5.4); several lines are seeded one after another; a line with `depth_range` is refused (the depth cells are `depth_edges`) |
| `max_piece_km` | `5.0` | the section is cut into pieces of at most this length, as a `crossings` item cuts it |
| `depth_edges` | — | 3-D runs (required there, refused in 2-D): at least two finite, strictly increasing depths ≥ 0 (m, positive down; 0 is the surface) |
| `thickness` | — | 2-D runs (required there, refused in 3-D): the layer thickness (m), a finite number above 0 |
| `release_sec` | required | a non-empty list of release offsets from the run's start (s): each finite, ≥ 0, a whole number of `numerics.dt` (to 1e-6 steps), two entries never on the same step, and before the run's last step (`time.n_steps` or `time.duration_days`) |
| `max_transport` | required | the largest transport of one seed (m³ s⁻¹), a finite number above 0; write `10000.0` or `1.0e+4` (YAML reads `1e4` and `1.0e4` as text) |
| `direction` | `both` | `positive`, `negative` or `both`: keep the sub-cells whose transport goes toward the `+` side of the section, away from it, or both |
| `output` | required | the seed file to write (its folder must exist; an existing file needs `--force`) |

**The quadrature.** Every piece `A → B` of the section times every depth cell
`[z_lo, z_hi)` times every release instant is one cell. With 111 120 m per degree
and the cosine at the piece's mean latitude (the piece on its local tangent plane),
`dx = wrap180(lon_B − lon_A)·cos(mean lat)·111 120`, `dy = (lat_B − lat_A)·111 120`,
and the transport through the whole cell carried by the velocity `(u, v)` at a point
of it is `T = (v·dx − u·dy)·(z_hi − z_lo)`: positive toward the `+` side of the
section, the left of its vertex order (the `+` side of a `crossings` item on the
same polyline). The velocity at the cell centre fixes `N`, the smallest integer ≥ 1
with `|T| / N² ≤ max_transport`; the velocity is then taken again at the centre of
each of the `N × N` sub-cells (`N` along the piece, `N` down), and each sub-cell
gives one seed at its centre whose **weight is the magnitude of its own transport**,
`|T_ij| = |T(sub-cell centre)| / N²`, never negative: the volume flux the seed
carries. The direction of the transport comes from the sign of each crossing in the
run, not from the weight. In a 2-D run the depth is 0 and the split is along the
piece only: `N` the smallest integer with `|T| / N ≤ max_transport`, weights
`|T_i| / N` with `T` computed with `thickness`. This is the seeding of Blanke and
Raynaud (1997), on the run's interpolated velocity.

A sub-cell gives no seed when its velocity is NaN (dry, outside the mesh), when its
transport is exactly 0, or when its sign is not asked for (`direction`); the
direction is read from the physical flow, also for a backward run. A cell whose
centre velocity is NaN or zero is not split.

**At the bed** (3-D): each depth cell is clipped to the run's bed
(`FlowSampler.bed_depth`, §6.18): only its wet part `[z_lo, min(z_hi, bed)]` is
split. On a FESOM-C sigma mesh this bed is the deepest interface the run keeps, so
it follows `mode.max_levels`. `N` follows from the transport at the centre of the wet part at mid-piece;
each of the `N` columns along the piece reads the bed at its own centre and splits
its own wet part into `N` layers. A column wholly below the bed gives no seed, and
a cell wholly below the bed at mid-piece is not split. On a uniform flow the weights
add up to the transport of the wet thickness exactly where the bed is constant over
each column. What remains is the midpoint error of a non-uniform flow and the
error of a bed that changes along a piece (each column takes the bed at its
centre; a cell whose mid-piece column lies below the bed is not split, so its wet
parts elsewhere on that piece are lost).

**Release instants are rows.** Every entry of `release_sec` gives its own rows,
with the velocity of the run at that release step, and the fourth column holds the
offset. The run that reads the file therefore keeps `time.n_pulses: 1`, has no
`time.release_dates` and one realization (`time.num_runs: 1`): a pulsed release
would release every row again, release dates would move every row away from the
instant the tool sampled, and a later realization would start later. The tool
refuses a run configuration with any of them, before any data are read. It also
refuses, naming the key: unknown or missing keys, `depth_edges` in a 2-D run or
`thickness` in a 3-D run (both, or neither), values out of range, a missing or
invalid `numerics.dt`, a release step at or past the run's last step, a section
line with `depth_range`, an existing output without `--force`, the refusals of
`FlowSampler` (§6.18), and, after the sampling, a job that yields no seed (with the
reason: every sub-cell below the run's bed, no velocity across the section, or the
direction filter took every sub-cell; the message counts the sub-cells without
velocity, with zero transport and below the bed). A 3-D side-velocity run with `cell_metres == "porous"` (for NEMO,
`mesh.nemo_partial_cells: porous`) is refused as well, before any data are opened:
there the depth of a partial bottom cell spans the full reference layer while the
velocity is the physical one, so velocity times layer thickness would overstate the
bottom cell's transport. Use `shrunk`, which carries the same fluxes.

**Output.** The file is an ordinary five-column seed file `lon lat depth
release_sec weight`, every number written with 17 significant digits, the rows in
the order release instant, piece, depth cell, position along the piece, position
down. Comment lines before the rows give the columns, their units, the sentence
about `time.n_pulses`, the job keys and, per release instant, the number of rows,
the sum of the weights and the net transport toward the `+` side; the tool prints
the same lines and the largest `N`. Read the file with `data.inicloud` and
`statistics.weights` (for example `{quantum: 1.0, units: m3 s-1}`; a refusal of the
headroom check asks for a coarser quantum); the run checks the fifth column as for
any weighted run (§6.2). The file may be sorted (`utils/sort_seeds.py`) and sharded
(`utils/split_seeds.py`): both keep every row whole.

**Limits.** The weights are a quadrature of the run's interpolated velocity (the
endpoint sample of §6.18; with `pchip`, the linear blend of the bracketing
records), not the model's flux-form face transports: their signed sum converges to
the transport of that velocity field through the section as `max_transport`
shrinks, and differs from the model's own transport by the interpolation error on
every grid but a side-velocity C-grid path (NEMO `nemo_grid: cgrid`, MITgcm). A cell whose centre velocity is small is not
split even where the flow inside it is not, so near a zero of the normal velocity
(where the flow changes sign along the section) the transport of one sign alone
converges more slowly than the net transport. The number of rows grows as `N²` per
cell: a very small `max_transport` against a large transport writes many rows.

The library behind the tool is `kelp.statistics.seeding`: `n_split(transport,
max_transport, power=2)` (the smallest `N`), `seeds_by_transport(velocity, *,
lon_a, lat_a, lon_b, lat_b, depth_edges, thickness, release_sec, max_transport,
direction="both", bed=None)` (the rows for any velocity function) and
`write_seed_file(path, rows, header)`.

### 6.20 Intervals by duration and largest offset passed: the `field_excursions` item

A `field_excursions` item follows a static field on a lon-lat grid across its
`levels`, as `field_events` does (§6.5; the same level sets, bands, crossings,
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
the run with `time.max_age_days` (§4) leaves none open.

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
box around 0.75 E: 18 settled
box around 1.25 E:  1 settled
box around 1.75 E:  0 settled
```

In a run whose particles can also float (`surfaced`), add the transition
`surfaced_to_settled`. A presence map of such a run needs `status: [alive, surfaced]`
(§2). With `by: [cell, cohort]` every release gets its own map. The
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
step  0         15         5                    10                          0
step 48         15         4                    10                          1
```

Each row adds up to its particles as long as every end is `settled`; count `outside`
and `beached` the same way where they occur (in a regional mesh `outside` holds what
left through the open boundary, §4; in a run with physics modules on a
C-grid, it also holds particles pushed onto land or starting on land, `nemo.md`
§5b). A particle that is not released yet has no end
either. Without a section line the split by `end_status` alone needs only
`end_record`.

## §7 The store, checkpoints and restarts

### 7.1 Layout

The store is a Zarr v3 directory of parts that are never written over:

```
<store>.zarr/
  zarr.json                          root attributes, written once
  rows/<item>/p<8-digit number>/     unnamed event-row stream (at most 1,000,000 rows per part)
  rows/<item>__<stream>/p<8-digit>/  named event-row stream (e.g. holds, values, status)
  gen_<N>/dense/<item>/              the counts, sums and coordinates of generation N
  gen_<N>/tables/<item>/             the tables at the end of N (_set: particles and
                                     cohorts, the end record, the release columns;
                                     per-particle crossing summaries; pending passes;
                                     region open stays and optional per-particle region table;
                                     along_path tables; positions at ages;
                                     the first line reached)
  gen_<N>/record/zarr.json           the record of generation N
```

The root attributes describe the run: `kelp_statistics_format` (1 for
configurations using only `counts`, `failures`, `crossings` without
`log_properties`, `horizon_crossings` without `log`/`log_properties`, and
`snapshots` without `by: group`; 2 when the configuration sets `variables`,
`quantities`, `beyond_max`, `fields`, `references`, `groups`, `classes`,
`end_record`, `seed_grid`, a trajectory hash sample, `sums`, `field_events`,
`regions`, `age_moments`, `budget`, `along_path`, `by: group`, `by: class`,
`log_properties`, `horizon_crossings` `log`, `per_particle` on `snapshots`,
`pairs`, `pair_separation`, `face_transports`, `derived`, `field_excursions` or
`first_of_set` on `crossings`, `true` or `false`), `store_uuid`, the canonical configuration text
`statistics_config`, `input_provenance` (the SHA-256 of every input file,
including `fields`, `references` and `groups` files), the clock (`t_g0`,
`t_g0_hex`, `dt`, `direction`, `time_units`, `time_calendar`), `job`,
`realization`, `particle_offset`, `n_particles`, `particle_range`,
`leg_first_step`, `planned_steps`, `headroom_scope`, `expected_particles`,
`kelp_version`, `release_fingerprint` (on format-2 stores: SHA-256 of the
release `lon`, `lat`, `z` and `release_time` arrays in particle order, then of
the seed columns the run's modules read, §6.8),
`seed_grid` (the lattice shape, when it is set, §6.11),
`compat` (the compatibility record, §7.3) and `resumed_from` (the store and
generation a resumed leg continues). A store with a format this version does
not read was written by a newer KELP version: `open_statistics` and
`utils/concat_statistics.py` refuse it and name the formats they read (1 and
2). The configuration text keeps every mapping sorted and every list in its
given order: boxes, lines, items and cohort keys are order-sensitive, and their
order is part of the configuration a merge compares. Keys that are not set
(`variables`, `quantities`, `beyond_max`, `fields`, `references`, `groups`,
`classes`, `end_record`, `seed_grid`, `log_properties`, `horizon_crossings` `log`,
`per_particle` on `snapshots`) are omitted from `statistics_config`, so format-1
stores stay byte for byte unchanged.

Each part of event rows is sorted in canonical order:
`(job, particle, *subkey, g, ordinal)` (without `job` in an unmerged, `legs` or
`shards` store). A format-1 crossing stream keeps its single subkey `"line"`;
streams in format 2 store their subkey as a list of zero or more columns (empty
for `horizon_crossings`, `["layer", "region"]` for `regions`, `["field",
"level", "hold"]` for `field_events` `holds`, `["field"]` for `values` and
`status`). A `pending` table carries its own row dimension `pending` (rather
than `particle`) with global `particle` indices sorted by `(particle, field,
level, hold)`; a `regions` table carries `(particle, layer)` open-stay arrays
and, with `per_particle: true`, `(particle, region)` summary columns. An item
without dense arrays (`along_path`) writes only its table; an `along_path` table
has one row per particle, with `exposure_s` on `(particle, region, decay)`, and a
positions table has the dims `(particle, snapshot_age)`. The `_set` table holds,
besides the particles and their cohorts, the end record (§6.12) and the release
columns (§6.11) when they are configured. Step columns of the tables (`end_n`,
`release_n`, `min_n_*`, `max_n_*`, `first_contact_n`, `last_contact_n`, the `*_n`
columns of `regions`, `first_hit_g`) hold −1 for "none". A run with several realizations
(`time.num_runs`) writes one store per realization.

### 7.2 Generations and what "complete" means

The store grows in **generations**. Generation N is written in this order: the
event rows buffered since N−1 (as new parts), the dense snapshot, the tables,
then the record — written to a temporary file, synced and renamed into place. The
record lists the row parts and the checksums of the snapshot and the tables. A
generation is **complete** when its record exists and holds its own number;
readers and merges use one complete generation and ignore every row part its
record does not list. The previous generation is removed only after the next one
(and, with checkpoints, its restart, §7.3) is in place, record first. "In place"
means written and closed by the process: the protocol survives a killed process,
not the loss of power before the file system flushed its buffers.

A run that ends normally always writes a final generation, also without
checkpoints and also when no step ran (an empty generation). A run that stops
with an exception writes none: its store holds the last checkpoint generation, or
no complete generation at all. A new run replaces a store that exists at its
destination; a fresh run with checkpoints (not a resume) first removes the
standalone restart an earlier run left beside it (§7.3), so no restart names a
generation of the deleted store, even when the new run is killed before its first
checkpoint.

### 7.3 Checkpoints, restarts and resuming

With `numerics.checkpoint_freq > 0` a run with statistics writes its checkpoint as
a **standalone restart file beside the store** (`<store without .zarr>_restart.nc`,
e.g. `tracks_stats_restart.nc`), replaced atomically at every checkpoint (a
temporary file renamed into place). It holds every particle and the statistics'
own state (`restart_stats__<item>__<name>` variables and the `restart_statistics`
attribute). Each checkpoint step (`(g + 1) % checkpoint_freq == 0`) and the last
step are statistics checkpoints, in the order: generation N complete → the
restart naming N → generation N−1 removed. So after a kill the newest restart
always names a complete generation.

The trajectory file's own restart block is unchanged and holds no statistics;
with `trajectories: all` the trajectory file is the file of the run without
statistics. A statistics run is resumed from the standalone restart:
`load_restart(path)["statistics"]` returns its state (`None` for a file without
one, and always for a trajectory file's embedded block), and a driver passes it to
the next leg (`build_statistics_set(..., restart=..., start_step_i=...)`; the leg
driver of the `kelp-experiment` skill does this). A resume without the
`statistics:` section is allowed and writes no store.

**What a resume compares.** Before the resumed leg opens any output:

- the restart must hold statistics;
- the compatibility record must be equal in each of its sections: `run` (the
  `mode`, `numerics`, `mesh`, `data` and `time` sections, without the output paths,
  `data.inicloud`, `data.particle_offset`, `data.ts_convention` (except as
  `"teos10"` when a configured physics module reads it, e.g. `modules.buoyancy`
  with a settling `law`) and the output, flush, checkpoint,
  prefetch (including `prefetch_background`), shared-field and resume settings
  (`resume`, `max_wall_minutes`, `stop_every`); `time.max_age_days` and
  `time.release_dates` enter it only when set, so a run without them keeps the
  record it had before they existed, and a resume that adds, removes or changes
  either is refused), `resolved` (what the run resolved: the
  integrator, the interpolation, the time averaging, the rotation, the kelp version
  and so on), `data_stat` (name, size and modification time of the mesh and of every
  input file), `statistics` (the section without `output_path`, `max_memory_gb`,
  `trajectories`, `job` and any `field_events` `pending_capacity` — so a resumed
  leg may raise `pending_capacity` after a capacity stop, §6.5; when
  `data.ts_convention: teos10` and `statistics.derived` is configured, each entry
  of `derived` carries `"ts_convention": "teos10"`, while `eos80` and runs without
  `derived` omit it so omitting the key and setting `eos80` explicitly share one
  compatibility record and resuming `eos80` against `teos10` with derived scalars
  is refused naming `statistics.derived.<name>.ts_convention`), `provenance`
  (the SHA-256 of every statistics input, including `fields`, `references` and
  `groups`) and, only in a run with `statistics.weights`, a sixth section
  `weights` — for static weights, the quantum, the units, the particle count,
  the exact sum `Σ q_p` and the SHA-256 of the `q_p` bytes (so a resume whose
  weight column differs is refused with `weights.sha256 differs`, although
  `data.inicloud` itself is not compared); for dynamic weights
  (`statistics.weights.property`), the static fields `property`, `quantum`,
  `max`, `units` and `particles` only (no live sum or digest, so a resumed leg
  with decayed weights stays compatible, §6.2);
- `job`, `realization`, the particle range and the planned steps must be equal —
  the planned length of the run (`time.n_steps`) may not change;
- so the input files must be the same, unchanged files, and the kelp version the
  same (it is part of `resolved`);
- the leg must start at the step after the restart's step;
- the clock must agree: `dt`, direction, time units and calendar, and the start of
  step 0 within 1e-6 s (the restart's `t_g0` is then reused);
- the statistics state must hold every array the items need: a per-particle
  crossing summary without `net`, a `field_events` restart missing any of its
  `band`, `band_lo`, `band_hi`, `done` or `pending_*` arrays, a `regions`
  restart missing `open_region`, `open_entry_n`, `open_source`, `visited` (with
  `first_entries: true`) or any per-particle column (with `per_particle: true`),
  an `age_moments` restart missing `turns` (with `displacement: true`) or
  `u_release` / `v_release` (with `velocity: true`), an `along_path` restart
  missing one of its columns, a `snapshots` item with `per_particle: true`
  missing `pos_lon`, `pos_lat`, `pos_z` (3-D) or `pos_state`, or an end record
  missing one of its columns (`restart_stats___set__<column>`) is refused by name
  before the leg's store is created.

What is recomputed at every start and never checkpointed or compared: the hash
classes and the trajectory selection (both pure functions of the global particle
index, the job and the seed), the release columns of the `_set` table (formed from
the release positions the particle state carries), the particle weights and the
group index (compared through their digests). `classes` is part of the statistics
configuration, so a resume with other classes is refused; `trajectories` is not
compared, so a resumed leg may write another selection.

Each leg of a custom chain driver writes its own store (with `resumed_from` naming the
store and generation it continues); those legs are merged with `--kind legs` (§8).

**Continuing the same store in resume mode (`kelp run --resume`).** With
`numerics.resume: auto` (CLI `--resume`, `running.md`), `kelp run` does
not create separate leg stores: it **continues the same statistics store** in place
(`StatisticsStore.reopen` + `build_statistics_set(..., continue_store=True)`). Setting
`numerics.max_wall_minutes` or `numerics.stop_every` alone writes the resumable layout
and stops on the budget or at the next multiple of `stop_every`, but without
`resume: auto` / `--resume` a subsequent invocation removes the old restart and starts
fresh from step 0. On reopen, the store verifies `store_uuid` and the checkpoint's generation `G`, removes any
later or older `gen_*` directories and any row parts not listed in generation `G`'s
record, and keeps generation `G` (the **base generation**) on disk for the whole job.
Every commit of the resumed job folds its in-memory counts into generation `G` using the
exact same `legs` merge rule (`merge.fold_legs`: union of window/cohort coordinates,
int64 sums added, tables from the current state, row parts = base parts + new parts,
`covered_steps = [0, c]`), so the resulting store equals the uncut store without any
`--kind legs` merge. `retire_previous()` never removes the base generation `G`; it is
retired (`retire_base()`) only after the job's final restart (a stop by the wall
budget, by `stop_every` or by `SIGTERM`, or the normal end) is in place, so a kill at any point leaves either `G` or a newer restart-committed
generation intact. Each commit adds the job's counts into the arrays of `G` it reads, in place, so
preflight counts the base generation's dense-array bytes once in its working-memory
estimate against `statistics.max_memory_gb` (part `base generation`): a resumed job
needs what the same job run fresh needs plus that part. Arrays with a `window` dim
grow by the job's windows into new arrays and count their bytes in `G` and in the job
again. The per-particle tables of `G` are read and checked against their checksum one
array at a time and not kept (only the cohort table is): the part counts the largest
table array when it exceeds that window growth. Sharded resume-mode runs
merge directly with `utils/concat_statistics.py --kind shards`.

### 7.4 Chains

For most multi-job runs, `kelp run --resume --max-wall` (`running.md`) continues one
statistics store across jobs with no legs merge needed. When a custom driver wants
separate per-segment trajectory and statistics stores, each leg writes its own store and
standalone restart, resumes from the previous leg's restart, and merges at the end with
`python utils/concat_statistics.py --kind legs`, which equals the uncut store bit for
bit.

## §8 Merging stores

`utils/concat_statistics.py` (Python: `kelp.statistics.merge.concat_statistics`)
merges stores into one store of the same format, with one generation:

```bash
python utils/concat_statistics.py --kind legs   leg_merged.zarr segments/stats_*.zarr
python utils/concat_statistics.py --kind shards run_merged.zarr s0_stats.zarr s1_stats.zarr
python utils/concat_statistics.py --kind jobs   all_jobs.zarr jobA.zarr jobB.zarr
```

The kinds compose in the order **`legs` → `shards` → `jobs`**: the legs of each
shard first, then the shards of each job, then the jobs. A jobs-merged store cannot
be an input of any further merge. Every check runs before anything is written, and
a refusal starts with `statistics merge (--kind K):` and names the input and the
field.

| Kind | Inputs | Compared between the inputs | Validated on their own |
|---|---|---|---|
| `shards` | the particle shards of one run | every section of the compatibility record (of the `weights` section `quantum`, `units`, `property` and `max`, of the `pairs` section only `max_cluster`; `statistics.derived.<name>.ts_convention` when `teos10` with `derived`), `job`, `realization`, the clock, the covered steps (equal) | particle ranges disjoint, together the expected range: the stores' own `expected_particles`, `--expected-particles N` (counted from the smallest particle offset of the inputs) or `--manifest shards_meta.npz`, every source given agreeing; a missing shard is refused |
| `legs` | the consecutive legs of one particle set | every section of the compatibility record (`statistics.derived.<name>.ts_convention` when `teos10` with `derived`), the `weights` and `pairs` sections whole, `job`, `realization`, the particle range, the clock | every leg but the last read through its complete generation that ends at the step before the next leg starts; each later leg resumed from exactly that store and generation; gaps, overlaps, an input given twice and two legs that start at the same step are refused |
| `jobs` | independent runs of one experiment | every section of the compatibility record (`statistics.derived.<name>.ts_convention` when `teos10` with `derived`) without the time window (`start_time_idx`, `start_date`, `n_steps`, `end_time_idx`, `duration_days`, `n_pulses`, `pulse_interval`, `release_dates`; `time.max_age_days` may differ when every job sets it, and a job with it next to one without it is refused naming `run.time.max_age_days`) and, of the `weights` section, `quantum`, `units`, `property` and `max` (of the `pairs` section only `max_cluster`); `realization`, `dt`, direction, time units and calendar | distinct `statistics.job` keys; a calendar axis in every job; whole-second `t_g0` and `dt`; every job a whole, non-negative number of steps after the first job in run order; equal sampling phases (`every_steps`), equal fixed-window origins, equal follow-up cutoffs; release-time cohort bins without `origin` only when every job has the same `t_g0` |

What the claims mean:

- **shards**: the shards must cover the same steps, so a killed shard and its
  resumed leg are merged with `--kind legs` first. The merged store equals the
  unsharded run's bit for bit where the shards' trajectories equal the unsharded
  run's — which sharded runs do, stochastic ones included, except on rotated
  meshes, where the seed rotation rounds differently for different batch sizes.
- **legs**: the merged store equals the uncut run's bit for bit.
- **jobs**: the jobs are placed on the step grid of the first job in run order;
  every step of a job becomes `g + rebase` on that grid, and rows and tables gain a
  `job` column. The equal time units mean the same epoch: jobs whose datasets start
  at different first records are refused, as no conversion between epochs is made.
  Jobs with `min_follow_up_days` need planned ends that coincide on the common grid.
  The merged store equals the store of one combined run bit for bit only when the
  flow is deterministic (no random draws), with one structural difference for `budget`:
  the `budget` item counts each job inside its own coverage only (`not_released` before
  a job's start and every status after its end are not counted for that job, so a
  `--kind jobs` merge of per-pulse runs differs from a single pulsed run on steps a job
  does not cover).
- **weights** (only for stores of runs with `statistics.weights`, §6.2): the weight
  twins are dense arrays and are added like the counts. A `legs` merge compares the
  whole `weights` record of the compatibility record and keeps it. A `shards` or
  `jobs` merge compares `quantum`, `units`, `property` and `max` (refusing to mix
  a static store with a dynamic store, or two dynamic stores with differing
  `property` or `max`). For static weights, the merged record sums `particles` and
  `sum_q` as exact integers; for `shards` the digest becomes the SHA-256 of the
  inputs' `[particle_offset, particle_count, digest]` triples in particle order
  (so a later `legs` merge of shard-merged stores still compares every shard's
  weights); for `jobs` the digest is empty (`null`), since a jobs merge is the
  last. For dynamic weights, the merged record keeps `property`, `quantum`, `max`
  and `units` and sums `particles` (no `sum_q` and no digest). For static weights,
  the shards digest depends on how the shards are grouped: merging four shards at
  once gives another digest than merging two pairs and then the two results, and a
  `legs` merge of two leg results grouped differently is refused on
  `weights.sha256`. Merge the shards of every leg the same way.
- **pairs** (only for stores of runs with `statistics.pairs`, §6.14): the `pairs`
  section of the compatibility record merges as the `weights` section does — a
  `legs` merge compares it whole; a `shards` or `jobs` merge compares only
  `max_cluster` and writes the summed pair count with, for `shards`, the SHA-256 of
  the inputs' `[particle_offset, particle_count, digest]` triples and, for `jobs`,
  no digest. The pair tables concatenate for shards and jobs and take the last leg on
  a legs merge; in a `jobs` merge `a` and `b` stay the indices of their own job and
  `last_g`, `closed_n` are rebased where ≥ 0.
- **modules** (only for stores of runs with a `modules:` section, `configuration.md`
  §8): every merge, of any kind, compares the `modules` section of the compatibility
  record whole (each module's name, id, version and settings) and keeps it; stores of
  runs with other modules or other module settings are refused.
- **face transports** (§6.15): the face arrays, `outside` and their weight twins
  are dense and add like the counts, windows on the union of their keys; the cell
  identity holds in the merged store for every cell, because it holds in every
  input. The four coordinates `lat`, `lon`, `lat_edge` and `lon_edge` (and
  `depth_edge`, `vertical_lo`, `vertical_hi`, `face`) must agree by value.
- **maximum age** (`time.max_age_days`, §4): a `jobs` merge accepts jobs that
  each retire their particles at their own age, as long as every job sets the key
  (the expiry layout — the `expired` entries, the fifth `budget` status, end
  status 3 — is then the same in all of them); `shards` and `legs` merges keep
  requiring the same value. A groups file (§6.8) written from such a jobs-merged
  store serves the second pass of every job: the trajectory key counts a set
  `max_age_days` only as set, not by its value.
- **the additions to `field_events`** (§6.5): the `holds` rows with `log_instants`
  concatenate, with `x_g` rebased like `g` and `at_g` in a `jobs` merge, and the
  `pending` table's `x_g` is rebased where ≥ 0; the `change_*` arrays, `returned`,
  `returned_outside` and their twins add. The interval state and `home` ride the
  restart of a leg. `field_excursions` (§6.20) has dense arrays only, which add.
- **first line reached** (§6.17): the four `first_hit_*` columns concatenate for
  shards and jobs and take the last leg on a legs merge; a `jobs` merge rebases
  `first_hit_g` where it is ≥ 0 and keeps −1. `first_hit`, `first_hit_outside` and
  their weight twins add.

As the compatibility record includes the kelp version and the fingerprints of the
input files, every kind needs inputs written by one kelp version from the same
files (including any `groups` file), and sharing one store format (1 or 2).
Dense counts and fixed-point sums are added on the union of their coordinates
(cohorts by their cohort-table row, windows by key; fixed coordinates such as
`group`, `region`, `source`, `cause`, `duration`, `moment_age` and
`field_index` must agree by value across inputs). Tables merge by their
declared row dim (`particle`, `pending`) with `concat` for shards and jobs and
`last` for legs: a `regions` item's `(particle, layer)` open-stay arrays and
`(particle, region)` per-particle columns concatenate across shards and jobs
and take the final leg on a legs merge, with all five `*_n` step columns
(`open_entry_n`, `first_entry_n`, `first_exit_n`, `last_entry_n`,
`last_exit_n`) rebased in a `jobs` merge only where `>= 0` (leaving `−1`
untouched). The same rule rebases the `_set` columns `end_n` and `release_n` and
the `along_path` instants `min_n_<q>`, `max_n_<q>` (named by the configured
`extrema`), `first_contact_n` and `last_contact_n`. The float64 columns of the end
record, the positions tables and the `along_path` tables are values of single
particles and are only ever concatenated, never added. The dense arrays of an item
with `class` in `by` are added class by class, aligned on the `class` coordinate,
and a `budget` item's arrays add like the counts. Rows of every unnamed and named stream (including `regions` rows
with subkey `["layer", "region"]`) are merged in canonical order, with every
declared step column (`g`, `at_g`, and non-negative table step columns;
`first_g` / `last_g` on crossing summaries where `count > 0`) rebased in a
`jobs` merge. `age_moments` has no tables and no rows; its dense arrays add.

**Bounded-memory row merge (`--chunk-rows`).** Event rows are merged in particle
ranges of at most about `chunk_rows` rows (CLI `--chunk-rows N`, Python
`concat_statistics(..., chunk_rows=N)`; default `4 × 1,000,000 = 4,000,000` rows)
using a coarse index computed part by part, so peak memory stays of the order of
three times the bytes of `chunk_rows` rows plus a small per-part index,
independent of the total number of rows. The merged output does not depend on
`chunk_rows`; the read cost does. Because each row part is stored as one chunk,
every particle range reads every overlapping part whole: a raw store's parts
(written step by step across all particles) are read roughly
`2 × rows / chunk_rows` times, whereas an already-merged store's parts (sorted in
canonical particle order, 1,000,000 rows each) are read about
`1 + 2,000,000 / chunk_rows` times (about 1.5 passes at the default). For raw
stores with tens or hundreds of millions of rows, raise `--chunk-rows` as memory
allows to reduce repeated reads.

The merged particles and the covered step span must fit the smallest `headroom`
scope of the inputs, per axis (§11). The merge writes directly at the output path:
an interrupted merge leaves a store with no complete generation, which readers
refuse; `--force` replaces an existing output. A merged store keeps a list of
coverages per item (one per leg, or per job with its `rebase`) and the root
attributes `merged_kind`, `merged_from`, `particle_ranges`, `n_particles_total`,
`legs`, `covered_span` and `jobs`. The root `release_fingerprint` stays after a
legs merge and is dropped by a shards or jobs merge; a jobs merge records each
job's fingerprint in its `jobs` entry.

## §9 Reading the results

`open_statistics(path, *, generation=None, verify=True)` (import
`from kelp.statistics import open_statistics`) opens a store through one complete
generation — the latest by default — and checks the checksums of the snapshot and
the tables. It reads store formats 1 and 2 and refuses a store without a complete
generation or of a format this version does not read. The result has:

- `items[name]` — an xarray Dataset per item: `count` and `outside` (a
  `snapshots` item also `ended` and, by cohort, `no_cohort`; a `sums` item `n`,
  `invalid`, `beyond`, `sum_*`, `outside` and the decoded float64 `mean_*`,
  `moment_*`, `cov_*` plus weighted `wmean_*`, `wmoment_*`, `wcov_*`, §6.4; a
  `field_events` item `count`, `failed`, `unresolved`, `from_start` and their
  `*_outside` arrays, with a home hold `returned` and `returned_outside`, with
  `change_sums` the `change_*` arrays and the decoded float64 `change_mean_*`,
  `change_moment_*`, `change_cov_*` (and `change_wmean_*`, `change_wmoment_*`,
  `change_wcov_*` when weighted), §6.5; a `field_excursions` item `intervals` and
  `intervals_outside`, §6.20; a `regions` item `entries`, `first_entries`,
  `exits`, `stays`, their `*_outside` arrays and the derived int64 `open_stays`
  on `(region, cohort)` or `(region,)`, §6.6; an `age_moments` item its block
  counts/invalid/beyond/sums, `ended`, `no_cohort`, `no_field` and decoded
  float64 single-quantity `mean_*` / `wmean_*`, §6.7; a `budget` item `count`
  with the dim `status`, `outside` and, by cohort, `no_cohort`, §6.9; an item with
  `class` in `by` the dim `class` with the coordinate `0 … K − 1`, §6.13; an
  `along_path` item a Dataset with its attributes only, its values being in
  its table; a `face_transports` item the listed face arrays among `east`,
  `north`, `down`, and `outside` on the dim `face`, §6.15; a `crossings` item
  with `first_of_set` also `first_hit` and `first_hit_outside`, §6.17), the weight twins of a
  weighted item decoded to float64 (§6.2), the item's coordinates (§5, §6), the
  item attributes, and the derived variables below;
- `rows(item, stream=None, chunk_rows=1_000_000)` — the event rows of one stream
  in canonical order, in blocks (one particle's rows are never split), each with
  a `time` column. Leave `stream=None` for an item's unnamed stream (`crossings`,
  `horizon_crossings`, `regions`, `pair_separation`), or pass a named stream (`"holds"`, `"values"`,
  `"status"` on `field_events`);
- `table(item)` — the end-of-store tables (`"_set"`: the particles and their
  cohorts; a `crossings` item's per-particle summary with `count`, `net`, the
  first and last crossing and `valid = count > 0`; a `field_events` item's
  `pending` passes table; with `first_of_set` the `first_hit_*` columns of a
  `crossings` item (§6.17); a `regions` item's `(particle, layer)` open-stay
  arrays and, with `per_particle: true`, `(particle, region)` summary columns;
  an `along_path` item's table, one row per particle; a `snapshots` item's
  positions table `(particle, snapshot_age)` with `per_particle: true`; a
  `pair_separation` item's pair table, one row per pair; and in
  `"_set"` the end record and the release columns when configured),
  each carrying `last_covered_step` along its row dimension (`particle`,
  `pending`, `pair`);
- `calendar_day(item)` — the calendar day of every `(cohort, age)` bin, where it is
  exact (below);
- `attrs` — the root attributes plus `kelp_statistics_generation`,
  `covered_steps` and `coverage`.

The item attributes keep the store's JSON values (dictionaries, `None`): serialise
them before writing an item Dataset to NetCDF. The weight twins come decoded, `raw ·
weight_quantum` in float64, with the attribute `units` when `statistics.weights.units`
is set; the exact int64 sums are
`kelp.statistics.store.read_generation(path)["dense"][item][name][0]` (each array comes
as a pair `(array, dims)`).

**Denominators.** `steps_in_window` (dim `window`) is the number of covered step
ends per window that the item counts (sampled, before the follow-up cutoff): the
denominator of a particle-step count per window. In a merged store it is the union
of the covered steps on the common grid; a step covered twice counts once.
`steps_in_window_cohort` (dims `window`, `cohort`; with `release_step` cohorts)
counts the same from each cohort's release on, so a cohort released late is not
diluted by the windows before it existed. `snapshots` and `age_moments` items
get neither: they count particles at listed ages, not particle-steps, and their
denominators are the row sums of §6.1 and §6.7. A weighted sum shares the
denominators of its count: `weight / steps_in_window` is the mean weight
present per bin and window, `weight / count` the mean weight of a counted
particle.

**Age and calendar.** With `release_step` cohorts the coordinates
`age_interval_start` and `age_interval_end` (dims `cohort`, `age`) give the instants
at which each age bin of each cohort starts and ends, `release_time + k·w` and
`release_time + (k + 1)·w` for bin width `w`; in a backward run they run backward in
time (`release_time − k·w`). On a calendar axis these instants, `window_start`,
`window_end` and `release_time` carry the clock's CF `units` and `calendar`. A
calendar day from cohort and age is exact only for releases at a calendar midnight
with daily age bins in a forward run on a calendar axis; `calendar_day` then gives
it (int64 `YYYYMMDD`). Otherwise a daily age bin spans two dates (in a backward run
a bin ends at a midnight that belongs to the later date), `calendar_day` is refused,
and calendar-day totals need a `window` axis in the item's `by`.

**Censoring.** Nothing in a store knows whether the run ended at its last step, so
per-particle state that is still open — a crossing summary, a `field_events`
pending pass, a `regions` open stay, the end record, an `along_path` table or a
positions table — is written as a table of the state at the store's last covered
step: read it as censored there. In a `jobs` store
every table row is censored at the last covered step of its own job, and
particles are keyed by `(job, particle)`. The `time` of a row in a jobs store
is that of its own job's clock, bit for bit the time of the same row in the
job's own store.

**Post-run analysis helpers (`kelp.statistics.analysis`).** An optional post-run
module (never imported by a tracking run) provides helpers that respect per-job
censoring, denominators and exact fixed-point quanta:

- `field_intervals(result, item, level, field=0)` — reconstructs every level
  interval from a `field_events` item's `values` and `status` streams, returning
  a dict of NumPy arrays (`particle`, `job` on a jobs-merged store, `begin_g`,
  `begin_frac`, `begin_kind`, `end_g`, `end_frac`, `end_kind`, `side`, plus CSR
  `passes` and `returns` keyed by each streamed positive offset). An interval
  ended by the expiry of its particle has `end_kind = "expired"`; `dt_crossings`
  then reports its pending passes as `unresolved` with cause `expired`, and
  `excursions` flags such an interval `censored`.
- `dt_crossings(result, item, offset, hold_days, level=None, hold="side",
  candidate="first", field=None)` — applies the hold rule of §6.5 interval by
  interval to the `values` and `status` streams for any `hold_days` and any
  streamed `offset`, returning separate dicts for `confirmed`, `failed`,
  `unresolved` (with `cause`), `from_start` and `pending` (censored at each job's
  last covered step). Refuses an offset that was not streamed. When `stream.sample
  < 1`, counts cover only the sampled particles.
- `excursions(result, item, level, home="release", field=0)` — extracts every
  interval on the side opposite `home` (`"release"`, `−1` or `+1`) with its
  `duration_s`, largest streamed `max_offset` passed and boolean `censored`
  flag (`end_kind != "crossing"`). A `field_excursions` item (§6.20) counts the
  same intervals in the run, binned by duration and largest offset passed, for
  every particle and without a stream.
- `survival(durations, censored)` — Kaplan–Meier product-limit survival curve
  for non-negative durations with right-censoring, returning `time`, `survival`,
  `at_risk`, `events` and `censored_fraction`.
- `first_stay_survival(result, item, region, by="cohort")` — Kaplan–Meier
  survival curve of first-stay durations `(n_exit − n_entry)·dt` (seconds) in
  `region` (integer region index or `(layer, label)` pair), read from the
  per-particle table when `per_particle: true` and otherwise reconstructed from
  the rows and open-stay table (`log: true`). Denominator `n` is all tracks
  that entered `region` at least once (per cohort when `by="cohort"`, excluding
  `cohort == -1`; pooled when `by=None`). Only stays ended with cause `left`
  are uncensored events; stays still open at `last_covered_step + 1` (per job
  in a jobs-merged store) or ended by `beached` / `outside` are right-censored,
  with `censored_open`, `censored_beached`, `censored_outside`,
  `censored_fraction` and `n` returned beside `time`, `survival`, `at_risk` and
  `events`. On a store written with `time.max_age_days` stays ended by
  `expired` are right-censored too, counted in `censored_expired`.
- `stays(result, item, min_days=None)` — reconstructs every region stay from
  event rows (`log: true`) and the open-stay table, returning arrays
  (`job` on jobs-merged stores, `particle`, `region`, `entry_n`, `exit_n`,
  `source`, `cause`, `duration_days`, `censored`). Open stays (`exit_n == -1`,
  `cause == -1`, duration measured to `last_covered_step + 1` of the track's
  own job) and stays ended by `beached`, `outside` or `expired` are flagged
  `censored == True`; only stays ended with cause `left` are uncensored. With
  `min_days` set, returns the first stay per track and region reaching
  `duration_days >= min_days` (including open stays whose lower-bound duration
  reaches `min_days`, still flagged `censored == True`).
- `transit_times(result, item, origin, destination, which="last")` — transit
  times from exits of `origin` to the first later entry into `destination` from
  a `regions` item's rows (`log: true`), ordering each track's events by step
  end `n = g + int(frac)`. Let `n_o_first` be the track's first exit of
  `origin` and `n_d` its first entry into `destination` with `n_d >= n_o_first`;
  the transit time is `(n_d − n_o)·dt` (seconds and days) with `n_o` the last
  exit of `origin` satisfying `n_o <= n_d` (`which="last"`, default) or
  `n_o_first` (`which="first"`). An exit and entry in the same step share a
  step end and give time `0.0`. Denominator is `n_exited` (tracks with at least
  one exit of `origin`); tracks that exited `origin` without arriving are
  returned right-censored under `not_arrived` (lower-bound time to
  `last_covered_step + 1` of their job) alongside `censored_fraction`.
- `connectivity(result, item, kind="first_entry", counts_item=None,
  snapshots_item=None)` — float64 `xarray.DataArray` of region connectivity:
  - `kind="first_entry"`: `first_entries.sum("source") / cohort_size` from a
    `regions` item with `first_entries: true` and `cohort` in `by` (dimensionless,
    denominator: cohort size from `tables/_set`);
  - `kind="time"`: `count * dt * every_steps / cohort_size` from a `counts` item
    with `label` and `cohort` in `by` (seconds, taking `every_steps` from the
    item's attributes; denominator: cohort size from `tables/_set`);
  - `kind="at_age"`: `count / (count.sum(<non-denominator dims>) + outside +
    ended.sum("end_state"))` from a `snapshots` item with `cohort` and `label`
    in `by` (dimensionless, per age, cohort, optional group, class and layer;
    late releases censored out of the denominator).
  - `kind="at_age"` with the keyword-only arguments `age_days`, `sources` and
    `destinations`: a connectivity matrix from the positions table of a
    `snapshots` item with `per_particle: true` (§6.11), for sources and
    destinations chosen after the run. Each of `sources` and `destinations` is a
    GeoJSON polygon file, a mapping of names to boxes `[lon0, lon1, lat0, lat1]`,
    or an integer label array with one value per row (−1 for none). Every
    particle is classified once, by its release position into a source and by
    the name of its `state` code in the item's `position_states` attribute,
    partitioned by the item's `status` set (forwarded by `positions_at_age`;
    `"alive"` if absent): `alive` and every module status (`surfaced`, `settled`,
    `retired`) named in `status` go into `count[source, destination]`; every
    other reached state goes into `ended[source, end_state]` under its name, with
    `end_state` in `position_states` order (`beached`, `outside`, `expired` when
    present, then each module status in `position_states` that `status` does not
    name); and `not_reached` goes into `not_reached[source]`. Note how this
    differs from the dense `snapshots` counts: under `[alive, beached, ...]`
    (including `alive_and_beached`) and under `[alive, expired, ...]`, the
    positions-table form keeps `beached` and `expired` in `ended`, whereas the
    dense `snapshots` item puts them in `count` (leaving their `ended` columns
    zero); declared module statuses named in `status` go to `count` in both
    forms. Both spatial coordinates end with the category `none`, the result
    holds integers only, and for every source the three parts add up to its
    particles. An unknown state name in `position_states` is refused with a
    `ValueError` naming the store, item and state.
- `dispersion(result, item, weighted=False)` — float64 `xarray.Dataset` of mean
  displacements and variance/covariance tensors from an `age_moments` item:
  `n_disp`, `mean_dx`, `mean_dy`, `var_xx`, `var_yy`, `cov_xy` (from
  `displacement`) and `n_field`, `mean_c`, `var_cc` (plus `mean_a`, `var_aa`,
  `cov_ac` with `along`, from `across`), with each block keeping its own
  matched denominator (`NaN` where 0). With `weighted=True`, forms weighted
  moments from `wsum_*` and raw integer `n_*_weight` twins (so `weight_quantum`
  cancels) and returns decoded `weight_disp` / `weight_field`. Does not
  subtract `q² / 12`.
- `diffusivity(result, item, component, plateau_days=None, *, weighted=False)`
  — finite-difference Lagrangian diffusivity `K = (1/2) d(var)/dt` for
  `component` in `{"xx", "yy", "cc", "aa"}` across the listed ages (evenly
  spaced or uneven; central difference `(var[k+1] − var[k-1]) / (2 (t[k+1] −
  t[k-1]))` inside, one-sided at the two ends; with respect to `|tau|` in
  backward runs). Never clips negative values (contracting ensembles return
  negative `K`). With `plateau_days=(lo, hi)`, also returns `plateau_mean` and
  `plateau_std` (`ddof=0`) over listed ages in `[lo, hi]`.
- `davis_diffusivity(result, item, *, weighted=False)` — Davis (1991)
  diffusivity tensors `K_end[i, j] = cov(u_t,i, d_j)` and `K_release[i, j] =
  cov(u_r,i, d_j)` (`K_end_xx`, `K_end_xy`, `K_end_yx`, `K_end_yy`,
  `K_release_xx`, `K_release_xy`, `K_release_yx`, `K_release_yy`, units
  `"m2 s-1"`) over `n_davis` (means removed via `sum_davis_*`, never clipped).
- `velocity_autocovariance(result, item, *, weighted=False)` — lagged velocity
  autocovariances `R_uu`, `R_vv`, `R_uv`, `R_vu` (`"m2 s-2"`), correlations
  `rho_uu`, `rho_vv`, `rho_uv`, `rho_vu` (`"1"`) over `n_vel`, and integral
  time scales `integral_time_uu_days`, `integral_time_vv_days` with boolean
  `reached_zero_uu`, `reached_zero_vv` (trapezoidal integral of `rho` from
  `(0, 1)` over the listed ages to the linearly interpolated first zero
  crossing `rho <= 0`, or to the last age with `reached_zero = False`). The
  means and centred moments are formed from the integer sums before the quanta
  are applied; a bin with `n_vel <= 1` or with zero variance has `R = 0` and
  `rho = NaN`, and its integral time is `NaN` with `reached_zero = False`.
- `eke(result, item, about="reference" | "lagrangian_mean")` — float64
  `xarray.DataArray` (`units = "m2 s-2"`) of eddy kinetic energy from a `sums`
  item's raw integer sums using each component's own quantum (`NaN` where
  `n == 0`); refuses missing required sums by name.
- `positions_at_age(result, item, age_days)` — the positions table of a
  `snapshots` item with `per_particle: true` at one of its listed ages: an
  `xarray.Dataset` along `particle` with `lon`, `lat`, `z` (3-D runs), `state`,
  the release columns `release_lon`, `release_lat`, `release_z`, `release_n`, the
  global `particle` index and, in a jobs-merged store, `job`, carrying attributes
  `item`, `age_days`, `position_states` (read `state` codes by name from it) and
  `status` (the item's status set, defaulting to `"alive"`, §6.11).
- `ftle(result, item, age_days, *, job=None)` — the finite-time Lyapunov
  exponent in s⁻¹ on the seed lattice of `statistics.seed_grid`, with the dims
  `(pulse, row, column)` or `(pulse, level, row, column)` (§6.11). Refused with a
  clear message on a store that does not hold the whole lattice (an unmerged
  shard, also one whose row count is a whole number of lattices) and on a
  jobs-merged store without `job=`. `ftle_from_positions(release_lon, release_lat,
  lon, lat, valid, tau_s)` applies the same rule to arrays given directly.
- `class_spread(result, item, array, ratio_to=None)` — the total with its
  standard error, or the ratio with its jackknife standard error, over the hash
  classes of an item with `class` in `by` (§6.13). `array` and `ratio_to` are
  array names of the item (named fixed-point sums decoded with their quanta) or
  `xarray.DataArray` objects with a `class` dim. Refused: an array without a
  `class` dim, fewer than two classes, and coordinates that differ between the two
  arrays.
- `bin_table(result, item, column, by)` — bins a numeric column of a table whose
  rows are particles (an `along_path` table, a positions table, `"_set"`) after
  the run, in float64: per bin and per trailing element the number `n` of finite
  values, their `sum`, `mean`, `min` and `max`. `by` is `"cohort"` (from the
  `_set` table), `"class"` (recomputed from the store's `classes`, each row's job
  and its global index), `"group"` (from the groups file named by the store, after
  its SHA-256 is checked), `(table, column)` (an integer column of another
  per-particle table) or an integer array with one value per row. A bin without a
  finite value keeps its place with `n = 0`, `sum = 0` and NaN for the rest; rows
  without a bin (no cohort, a negative label) are left out and counted in the
  attribute `n_without_bin`. These are floating-point sums formed after the run,
  not the exact integer sums of the dense items:

  ```python
  from kelp.statistics.analysis import bin_table
  length_by_cohort = bin_table(res, "paths", "path_m", by="cohort")
  ```
- `relative_dispersion(result, item)` — float64 `xarray.Dataset` over
  `(pair_age, <by>)` from a `pair_separation` item with `moments: true`: `n`,
  `closed` (summed over the causes), `mean_d` (m), `mean_d2`, `mean_dx2`,
  `mean_dy2`, `mean_dxdy` (m²) over the denominator `n` (pairs still open at the
  age with a valid sample; NaN where 0), and the attribute `rounding_term`
  (`quantum² / 12`, not subtracted). Closed pairs, pairs released too late to reach
  an age and invalid or beyond-bound samples are not in `n` (§6.14).
- `fsle(result, item, estimator="mean_tau")` — the finite-size Lyapunov exponent
  of a `pair_separation` item with `scales_km`: `ratio = scale_km[k + 1] /
  scale_km[k]`, `reached`, `completed`, `censored = reached − completed` and
  `fsle_per_s`. `"mean_tau"` (Aurell et al. 1997) uses the mean exit time
  `sum_tau / completed` of the dense arrays, per `(scale, <by>)`, and returns
  `mean_tau_s`; `"mean_inverse_tau"` (Lumpkin & Elipot 2010) uses the mean of
  `1/τ` over the completed intervals of the rows (`log: true`), with every count
  from the rows, over `scale` only, and the count `zero_tau` of exit times of 0.
  The last scale has no interval: `ratio` and the rate are NaN there and
  `censored` is 0; a mean exit time of 0 gives NaN. Both average over completed
  intervals only, so the rate is biased towards fast separation when `censored` is
  not small against `completed`.
- `exit_times(result, item)` — every completed scale interval of the passage rows
  of a `pair_separation` item (`log: true`), as NumPy arrays `job` (the row's job
  in a jobs store, else the store's `job`), `particle`, `partner`, `scale` (the
  lower scale of the interval) and `tau_s` (seconds); intervals that started at a
  scale already passed at release are not returned, and censored pairs give none.
- `write_groups(path, result, values, var="group")` — writes a NetCDF groups
  file from a first-pass store (`particle`, `job`, `var` aligned with
  `result.table("_set")`) with `group_values`, `trajectory_key`,
  `kelp_version` and per-job `jobs` metadata (including `release_fingerprint`
  when present) and the store's `realization` for a two-pass run (§6.8).
- `face_divergence(result, item, *, weighted=None)`,
  `barotropic_streamfunction(result, item, *, weighted=None)` and
  `overturning_streamfunction(result, item, *, weighted=None)` — the divergence of
  the cells, the barotropic streamfunction on the grid corners with its
  `residual`, and the overturning streamfunction on `(vertical_edge, lat_edge)`
  from a `face_transports` item, in exact integer arithmetic, never divided by a
  time (§6.16).
- `compare_statistics(paths, names=None, *, items=None)` — compares stores from
  different runs (for example, forcing variants) bin for bin: verifies that the
  statistics definitions (`items`, `grids`, `labels`, `depth_bins`, `age_bins`,
  `windows`, `cohorts`, `weights` `quantum`, `units` and `property` — ignoring
  `max`, like `headroom`, so a static store and a dynamic store or two dynamic
  stores with different properties are refused, while stores differing only in
  `max` compare — `pairs` `max_cluster` (not the
  cluster column), `quantities`, `beyond_max`, `fields`, `references`, `classes`
  count and seed) and the SHA-256 provenance of their input files agree,
  while ignoring `output_path`, `max_memory_gb`, `trajectories`, `job`,
  `headroom`, `pending_capacity`, `groups` (and the groups file provenance),
  input folder paths and the forcing/run settings. Supports comparing format-1
  and format-2 stores side by side (stacking shared items, or the named
  `items`) and returns each aligned item Dataset stacked along a `run`
  dimension.

## §10 Trajectories next to the statistics

`statistics.trajectories` decides what the trajectory file still holds:

- `all` (default) — every particle; the file is the file of the run without
  statistics.
- `{every_nth: N}` — the particles whose **global** index is a multiple of N, under
  their global ids, with the attributes `statistics_trajectories = "every_nth:N"`
  and `n_particles_run`. The thinned file has no embedded restart block (the
  standalone restart holds every particle), and `utils/concat_trajectories.py`
  merges thinned shards. A shard that selects no particle cannot be written as
  `.nc`: use a `.zarr` output (a store of zero trajectories), a smaller N, or
  `none`. The record sampling of scalar fields and the un-rotation still run on
  every particle. The selection is by global index, not by position: on a seed file
  written as a regular grid row by row, a row length that shares a factor with N
  selects stripes of the grid. Choose N coprime with the row length (no common
  factor), sort the seeds first with `utils/sort_seeds.py`, or use a hash sample.
- `{sample: p, seed: s}` (`0 < p ≤ 1`; `seed` an integer ≥ 0, required when
  `p < 1`) — a deterministic random subset that does not depend on the layout of
  the seed file: a particle is kept when its 64-bit hash of the global index, the
  job key and the seed (with a purpose of its own, independent of the hash
  classes, §6.13) lies below the exact integer threshold `floor(p · 2⁶⁴)`. The kept
  fraction is `p` in expectation, the exact number of kept particles is known at
  start, and a shard keeps exactly the particles the unsharded run keeps; the same
  index in two jobs gives independent choices. `p = 1` keeps every particle without
  hashing (the YAML integer `sample: 1` is read as `1.0`). The thinned file follows
  the paths of `every_nth`: the kept particles under their global ids, the attributes
  `statistics_trajectories = "sample:<p>:<seed>"` (`"sample:1.0"` without a seed) and
  `n_particles_run`, no embedded restart block, and `utils/concat_trajectories.py`
  merges thinned shards whose attributes are equal, a shard that keeps no particle
  included. A shard or a small run that keeps no particle is written as a Zarr store
  of zero trajectories and refused as NetCDF, as with `every_nth`. The kept ids are
  hashed ids, not multiples of N. The selection is recomputed at every start and not
  compared on resume.
- `none` — no trajectory file at all and no record sampling; the output path
  still names the default statistics store. `run_single_realization` then returns
  an empty record and refuses a writer.

## §11 Memory, cost and `kelp info`

**Memory.** At start the run estimates the memory of its statistics, part by
part: the decoded inputs (grids, labels, lines, fields and references; shared by
every realization, and — when `numerics.shared_fields_dir` opens with a valid
generation — decoded once per node and mapped read-only across co-resident processes
via `_SharedInputs`, with the startup `statistics.variables` size probe shared under
`probe<index>`; static-input fallback to local decoding is independent of the snapshot
cache), every dense array (its bins × 8 bytes; multiplied by the
number of groups whenever `group` is in `by`, and by `K` whenever `class` is), the per-step scratch (including
`8·Q·P` for a `sums` item with `Q` quantities, `8·E·P` plus `4·P + 8·C` for a
`field_events` item's `F1` scratch and pending-buffer lookup, and `20·P` for an
`age_moments` item with `across` to hold `k0`, `c_r` and `a_r`), the pre-step
state the loop already holds, the sampler scratch (`8 × |sample_needs| × P × 2`
when any item samples forcing quantities), the resident snapshots of
`statistics.variables` (two snapshots per variable not already in
`mode.sample_vars` or the beaching dry mask, plus `depth × window` extra snapshots
when `numerics.prefetch_background` is enabled), the event buffers (up to
1,000,000 rows per logged stream: about 62 MiB for `crossings`, 53 MiB for
`horizon_crossings`, 63 MiB for `regions`, 75 MiB for `field_events` `holds`,
plus `8 MiB` per property of `log_properties`), the per-particle state
(crossing summaries, release steps and cohorts, `field_events` band/done arrays
and pending buffer of `C` records at `58 + 8·props` bytes each, `regions`
open-stay arrays `16·P·layers` plus `P·ceil(R / 8)` visited bits with
`first_entries: true` and `50·P·R` with `per_particle: true`, `age_moments`
`turns` `2·P` with `displacement: true` and `u_release`/`v_release` `8·P` with
`velocity: true`, the `along_path` tables (16 bytes per particle for the path
length, 8 in 2-D, 32 per extremum, `8·R·D` for the exposure in `R` regions at `D`
rates, 28 for the contact), the positions tables (25 bytes per particle and age, 17
in 2-D), the end record `38·P` (`37·P` without failure reasons), with
`statistics.weights` the integer weights `q_p` at `8·P`, with `statistics.groups`
the per-particle group index at `4·P`, with `statistics.classes` the class
array at `1·P`, with `statistics.pairs` the pair index at 16 bytes per pair, and
the state of a `pair_separation` item at 28 bytes per pair with 17 bytes per pair
of per-step scratch, the first line reached of a `crossings` item with
`first_of_set` at 21 bytes per particle; a `face_transports` item keeps no
per-particle state and needs 48 bytes per particle of scratch) and one checkpoint copy of the state and the snapshot
(excluding `q_p`, the group index, the class array, the pair index,
item/lookup/sampler scratch and resident snapshots, which are never checkpointed; the release columns of the `_set` table
add nothing, being formed from arrays the run already holds). The integer
accumulation runs in parallel with per-thread partial arrays where they are small;
all threads' partial arrays together stay within 32 MiB, a fixed term
(`parallel partials`) of the estimate. A weighted item's twins are dense arrays like its counts, so
they double its dense bytes; its per-step scratch grows by 8 bytes per particle
(the gathered `q_p`), and a `snapshots` item adds 25 bytes per particle of
scratch for its pass over every particle in a step. The crossing events of one
step are not in the estimate: while they are found and binned they need about
90 bytes each (measured; up to about 140 with window and age keys,
`per_particle` or `log`), which is small unless very many particles cross many
lines in one step (100,000 events: about 9 to 14 MB). The inputs are estimated
from the files' metadata before anything is decoded, then everything in the
preflight. The printed peak is the shared inputs, once, plus the largest working
set of one realization, plus the light plans of all realizations. A run above
`statistics.max_memory_gb` is refused before any output exists; the message lists
the parts (naming the resident snapshots of `statistics.variables` when present).
The summary also prints the write volume: the dense snapshot times the number of
generations (`ceil(n_steps / checkpoint_freq)`, or 1 without checkpoints).

In a run with `time.max_age_days` every dense array that carries an end state is
one entry wider along it: `ended` of `snapshots` and `age_moments` (`end_state`),
`unresolved` of `field_events` and the `regions` arrays with a `cause` dim, the
`status` dim of `budget`, and the `failures` `transition` dim by two entries. That
is 8 bytes more per row of such an array, and the estimate, the summary and
`kelp info` count it from the item shapes. The same holds when a run's modules
declare `surfaced`, `settled` or `retired`: `budget` (`status`), `failures`
(`transition`) and `snapshots` (`end_state` for declared module statuses not in
the item's `status` set) grow by the new label counts, and the memory estimate,
the run summary and `kelp info` count them from the item shapes. The
per-particle state does not grow in either case:
the end record (38 or 37 B per particle), the positions table (25 or 17 B per
particle and age) and the restart keep their size, and the
restart carries only the resolved step count for `time.max_age_days`.

The additions to `field_events` and `field_excursions` (§6.5, §6.20) count in the
estimate as follows: the interval state of `log_instants` or `change_sums`,
`(48 + 8 n)·E·K` bytes per particle with `n` properties, and `home`, `E·K·H`
bytes per particle with `H` home holds, are particle state (counted twice, with
the checkpoint copy), as is the `field_excursions` state `2E + 18EK` (`+ 4EK`
with labels); the `change_*`, `returned*` and `intervals*` arrays are dense
arrays; the decision buffers of the interval state add `(72 + 16 n)` bytes per record of
the pending capacity and a `field_excursions` item its own field values and end buffers to the
scratch; a `delta_<name>` quantity of `sums` takes 24 bytes per particle of
scratch instead of 8. A derived scalar counts its two inputs as sampled names in
the sampler scratch. For a configuration with 17 entries, one level and two
properties the interval state is 1088 bytes per particle, about 3.9 GB for 3.57
million particles, twice in the estimate, and about as much again in each restart
file.

**Headroom.** Every count and fixed-point sum is an int64. At start, and in every
merge, the statistics check per axis that the run fits its scope
(`statistics.headroom: {particles, steps}`; by default the expected full particle
range — the whole release for a shard with `shards_meta.npz` beside its seed file
— times the planned steps) and that no accumulator can reach 2⁶³ over that scope.
A run that will be merged into a larger store declares the merged scope in every
run. Each accumulator bounds the number of step ends that can land in one bin
(`step_bound`): arrays carrying a `window` dim use the definition's calendar
upper limit (31 days for `1M`, 1 day for `1D`, `N` days for `every_days: N`,
never the dates of a single leg); arrays carrying `age` use the widest age bin;
`every_steps: N` bounds by `ceil(scope_steps / N) + 1`; `age_moments` uses
`step_bound = 1` because each particle contributes at most once per listed age;
arrays without those dims (such as `outside`, `invalid` totals or unwindowed
maps) keep `scope_steps`. For `sums` and `age_moments`, products use
`max_term = I_max,a × I_max,b` (multiplied by `max(1, max|q_p|)` for `wsum_*`),
and a refusal names a coarser quantum or axis that passes. For `field_events`,
one step can add at most twice per direction and `(hold, field, level)` (the
`returned` arrays of a home hold as `count`; the `change_*` arrays over
`change_sums.by` with the `i_max` of each change as their term, §6.5), so the
multiplicity of `count`, `failed`, `unresolved` and `from_start` is the product
of the sizes of `hold`, `field` and `level` not in `by`, times 2 when
`direction` is not in `by`; the outside arrays carry multiplicity `2 × holds ×
entries × levels` over `scope_steps`. For `regions`, `first_entries` uses
`step_bound = 1`, while `entries`, `exits` and `stays` use the window or age
step bound (and `scope_steps` without either). For `face_transports`, `east`,
`north` and `down` have multiplicity 1 (one particle crosses a face at most once
per step) with the window step bound when `window` is in `by` and `scope_steps`
otherwise; `outside` has the multiplicity of the item's number of grid lines over
`scope_steps` (§6.15). `first_hit` adds at most once per particle. A weight twin multiplies its
term by `max(1, max|q_p|)`; when it fails, a coarser quantum makes the integers
smaller. `kelp info` makes the same check with the same message (exit status 1)
when it knows the scope: `statistics.headroom`, or the seed file's particles times
`time.n_pulses` (the expected full range of a shard as above) and the planned
steps, resolved as the run resolves them (with `time.start_date`,
`duration_days` over the step length before `time.n_steps`; else `time.n_steps`
or `end_time_idx − start_time_idx`; the step length is `numerics.dt`, else the
run's own detection from the time axis). It takes the
weight term from the seed file's fifth column (1 without the file) and the step
bounds of windows and age bins on whole-second window edges, the smallest bound a
run can have, so what it refuses every run refuses; without a known scope or step
length the run checks it at its start.

**Cost.** Measured on one 128-core node with 1.55 M particles
(`benchmarks/single_node/statistics_cost.md`): in the geographic frame the
statistics phase costs per particle-step about 3–6 ns for `failures`, 6 ns for
`horizon_crossings`, 11–24 ns for a section line of 4,000 pieces, 28–32 ns for a
`counts` map and 40–41 ns for a `snapshots` item at eight ages; five such items
together cost 64–77 ns, added 8 % to the step at 16 threads and took 21 % of it
at 128 threads. In a rotated frame (`mesh.rotation`) every statistics step first
converts the positions to geographic coordinates, which adds about 5 ns per
particle-step at 128 threads and 12 ns at 16 threads; there the five items
together cost 78–99 ns per particle-step, added 11 % to the step at 16 threads
and took 15 % of it at 128 threads. A `snapshots` item costs 59–82 ns per
particle-step at a step where every particle reaches an age and 8–29 ns at the
other steps, and weights on all five items add 11–24 % to their statistics
phase. For the other items: `sums` evaluates one endpoint sample per listed
quantity and ALIVE particle on each sampled step (so `every_steps` is the main
cost lever); `field_events` evaluates one bilinear lookup per entry and eligible
particle-step (a second only when the band changes) plus the pending-buffer
scan; `regions` performs one pre-step cell-and-label lookup per particle-step
(sharing the post-hook lookup with the other items) plus state and table updates
for particles with events; `age_moments` runs the age check on ordinary steps
(plus the lightweight longitude-turn check when `displacement: true`), samples
step-start velocities on release steps (`velocity: true`), and evaluates field
or velocity samples only on the particles matching a listed age; `by: group`
adds one index term to the binning; and `log_properties` samples only the
particles that emit a row in that step. A `budget` item makes one pass over all
particles at each sampled step end; an `along_path` item makes one compiled pass
over the particles per step, plus one endpoint sample per sampled extremum and
mixed-layer depth; a `snapshots` item with `per_particle: true` copies the
positions of the particles that reach an age in that step; the end record compares
the two status arrays and writes only the rows of the particles whose status
changed; `by: class` adds one index term to the binning, as `by: group` does.
**[The measured cost of `along_path`, the end record, positions at ages, an item
split by hash classes and `budget` (runs (p), (q), (r) and (v) of
`benchmarks/single_node/statistics_cost.py`) is not yet in this document; it will be
added from the cost benchmark.]** **[The measured cost of a `face_transports` item and
of `first_of_set` is not yet in this document; it will be added from the cost
benchmark.]** The rows above were measured with the binning and
the accumulation on one thread; the HEALPix pixel lookup, the crossing search, the
bilinear field lookup and the conversion of rotated-frame positions were parallel
loops, so the share of the statistics in the step grew with the thread count. In
this version the integer accumulation of the dense arrays (`sums`, `field_events`,
`regions`, `age_moments` and the shared scatter of the counts) and the scalar
endpoint sampling also run as parallel loops, with unchanged stored bytes; the rows
have not been measured again since. The verbose step line gains a ` stat=…ms` field with the time of
the statistics in that step, and the mean-phases summary at the end of the run a
`stat=` entry.

**`kelp info`.** With a `statistics:` section `kelp info config.yaml` prints the
items with their number of bins and bytes, per-input shapes and bytes from
metadata (including `fields` and `references` without reading their data arrays),
and the `variables:` list (`resident snapshots: known at run start`; on HEALPix
separate stores, `describe_stores` also prints which store supplies each
variable). For `sums` it prints the bin count from `n`, the number of arrays,
their bytes and the resolved quanta; for `field_events` it prints field entries ×
levels, holds, distinct level-set values, bins and bytes, per-particle state
bytes ("needs the particle count"), row bytes and `pending_capacity`; for
`regions` it prints regions × sources (when known without reading label files),
bins and bytes (or "known at run start" when either `labels` or `source_labels`
is file-backed), per-particle state bytes (`16 B per particle and layer` plus
visited-bit and per-particle table terms, "needs the particle count") and row
bytes (`63 B + 8 per property` when `log: true`); for `age_moments` it prints
the age count, enabled blocks, bins, array count, bytes, per-particle state
bytes (`2 B`, `8 B` or `10 B per particle`) and resolved quanta; for
`horizon_crossings` with `log: true` and any item with `log_properties` it
prints the row-byte breakdown; and with `statistics.groups` it prints a
`groups:` line with the file path and the number of groups from the
`group_values` attribute (or "groups known at run start" without it). With the
features of §6.9–§6.13 it prints the line `classes: K (seed s)`, the bins of an
item with `class` in `by` `K` times larger, `end record: 38 B per particle`,
`seed lattice: R x C per pulse` (checked against the seed file, or at run start
without it), the positions table of a `snapshots` item (`positions table 25 B per
particle and age`, 17 B in 2-D) and a table-only `along_path` item as `table, n B
per particle (needs the particle count)` (with labels from a file, the exposure as
`+ 8 B per region and decay (needs the label values)`). It reads
no label, field, reference or group-row data arrays, and imports neither
`kelp.tracking` nor `kelp.statistics.sampler`, so sizes that depend on label
values, cohorts, group rows or particle counts are given as known at run start,
others as upper bounds ("at most"); the peak memory is printed by the run.
An error in the section, and what the config and the dataset's time axis already
decide (a 2-D key of §7.5 of the configuration reference, `w` on a sigma mesh, a
HEALPix field given to `field_events` or `age_moments`, a `label_per_entry` or
`along`/`across` entry-count mismatch, a `regions` `source_labels.layer` out of
range, an `age_moments` velocity `I_max >= 2³¹ − 1`, a periodic window with
`crossings`, `horizon_crossings`, `field_events`, `regions`, `age_moments` or
`along_path`, an `along_path` refusal of §6.10, a `seed_grid` that does not fit the
seed file, a calendar window without calendar epoch, the integer headroom check
above when the scope is known), is printed as `error: statistics: …`
with exit status 1. The byte counts of a weighted item include its twins. The
ages of `snapshots` and `age_moments` items (including `age_bins` upper edges on
`age_moments`) are checked only against a `numerics.dt` set in the
configuration, and a configured `dt` that is not a finite number > 0 is refused;
with a `dt` detected from the time axis the item line ends with "ages:
whole-step check known at run start", and the run checks them. With static `statistics.weights`, `kelp info` reads the seed file's fifth column as
the run does (tiled by `time.n_pulses`), refuses what the run would refuse, and
prints the run's `weights:` line (§6.2); without a seed file it prints the quantum
and the units and says that the weight column is known at run start. With dynamic
`statistics.weights` (`property` and `max`), `kelp info` validates the property
against the run's modules, checks the headroom using
`max(1, rint(max / quantum))` without requiring a fifth seed column, checks the
start values (the optional fifth seed column when the property declares
`initial_from="seed_weight"`, else the property's `initial`) against `max`, and
prints the dynamic `weights:` and `start values:` lines (§6.2). With
`statistics.pairs` it reads the sixth column of the seed file in the same way,
makes the cluster refusals and the shard rule of §6.14, and prints `pairs: N pairs
in C clusters (max_cluster m)`; without a seed file it prints `max_cluster` and says
that the cluster column is known at run start. A `pair_separation` item line names
its ages and separation bins, `moments`, its scales and exit-time bins, the bins and
bytes, the state of 28 B per pair (with the total once the pair count is known), the
rows of 39 B with `log: true` and the quantum of `separation`; its ages are checked
against a configured `numerics.dt` as those of `snapshots`.

A `face_transports` item line names the grid with its shape and whether it spans a
full turn, the vertical axis and where its bin is taken, the listed faces, the
bins (the elements of the listed face arrays, per family) and the bytes of every
array, for example

    item flux (face_transports, by []): grid g1 180 x 360 (full turn), vertical 4 depth bins (walk), faces east north down, 843840 bins (east 259200, north 260640, down 324000), 6.4 MiB (6750744 B)

The vertical axis reads `N depth bins (walk)` with `down`, `N depth bins (at the
crossing)` with `vertical: {depth_bins}` without `down`, `<variable> N bins (at
the crossing)` for a scalar axis and `no vertical axis` without the key; whether
the grid spans a full turn is decided by building the grid as the run does. A
`crossings` item with `first_of_set: true` ends its line with `; first line
reached: 21 B per particle`, and the run summary does the same. `kelp info` refuses
`down` or `vertical.depth_bins` of a `face_transports` item in a 2-D run and the
item next to a periodic window, as the run does.

With the additions of §6.4, §6.5 and §6.20 the `field_events` line counts the
interval state and `home` in its `state`, gives the row bytes with the instant
columns (`rows 147 B + 24 per property` with `log_instants`; a home hold adds the
1-byte `home_change` whenever the `holds` stream exists: `rows 76 B + 8 per
property`, `rows 148 B + 24 per property`; the `row properties` part counts 24 B
per property with `log_instants`; an item with one of these keys that writes no
row stream, no logged hold and no `stream`, makes no row claim), and ends with the
interval state and the change sums, sized by the keys of `change_sums.by` (known
also when the item's own bins wait for the run, e.g. `label` in `by` but not in
`change_sums.by`), for example

    item fronts (field_events, by [hold, level, direction]): 1 field x 2 levels, 2 holds, 6 distinct values, 8 bins (1.0 KiB), state 212 B per particle (needs the particle count), rows 148 B + 24 per property, pending_capacity 1; row properties thetao, sigma2 (+48 B per row); interval state 128 B per particle (log_instants, change_sums); change sums of thetao, sigma2, z by [hold, level, direction], 8 bins (584 B), quanta thetao 0.01, sigma2 1e-05, z 2

(`interval state` names whichever of `log_instants` and `change_sums` the item
sets); a `sums` item of `delta_<name>` quantities lists their quanta
(`; quanta delta_sigma2 1e-05`); a `field_excursions` item prints

    item exc (field_excursions, by [level, side]): 1 field x 2 levels, 2 offsets (3 offset bins), 3 duration bins, 4 end causes, 288 bins (2.3 KiB), state 38 B per particle (needs the particle count)

with `bins: known at run start (the label values are not read by kelp info)` in
place of the bins when `label` is in `by`, and refuses a label set of several
layers without `label_per_entry: true` as the run does; and each derived scalar
gets one line after the `variables:` line (and in the run's `Statistics:` summary),

    derived: sigma2 = TEOS-10 sigma2 (75-term polynomial, 2000 dbar, Reference Salinity) of thetao [K] and so, kg m-3; inputs: potential temperature and practical salinity (data.ts_convention: eos80)

or, with `data.ts_convention: teos10`,

    derived: sigma2 = TEOS-10 sigma2 (75-term polynomial, 2000 dbar) of thetao [K] and so, kg m-3; inputs: Conservative Temperature and Absolute Salinity (data.ts_convention: teos10)

where the units of theta (`[K]`) appear only when `kelp info` has the dataset,
which it then also checks against the accepted spellings (§6.3); without
`statistics.derived` neither `kelp info` nor the run summary prints a derived or
convention line.

## §12 Limits

- A failure that the beaching hook remaps and resuspends within one call is not
  counted (§4).
- Calendar windows need a calendar time axis.
- A single particle with more than a million logged events in one store is held in
  memory as one block when the rows are read or merged.
- **Endpoint samples use a linear time blend.** Even with
  `numerics.temporal_reconstruction: pchip`, endpoint samples (§6.3) linearly
  blend the two bracketing snapshots per particle, and can differ at roundoff
  from the trajectory writer's whole-field blend. Vertical velocity `w` sampling
  is refused on sigma meshes (where vertical velocity is a dia-sigma flux) and in
  2-D runs.
- **One equation of state: TEOS-10 sigma2.** The only derived scalar is sigma2
  (`statistics.derived`, §6.3), evaluated with Reference Salinity in place of
  Absolute Salinity under `data.ts_convention: eos80` (up to about 0.007 kg m-3
  in the Southern Ocean) or directly from Conservative Temperature and Absolute
  Salinity under `data.ts_convention: teos10`, the same for every model, and
  evaluated outside the polynomial's funnel without a warning. Salinity units are
  not checked, so `data.ts_convention` must be set from the model run's namelist
  or documentation (a wrong choice biases sigma2 by about 0.02 to 0.17 kg m-3).
  Another density is computed after the run from logged `prop_*`
  temperature and salinity, or read as a precomputed variable of
  `statistics.variables`. On event rows sigma2 is linear in `frac` between the
  sigma2 of the two step ends, not the sigma2 of interpolated temperature and
  salinity (a second-order difference in one step).
- **Level-set crossings in `field_events`.** `field_events` refuses fields on
  HEALPix grids (regrid to a lon-lat grid first, §5.6). Crossing instants `frac`
  are linear between `F0` and `F1`, so two crossings of the same value inside one
  step cancel unseen. Passes still pending at the store's last covered step are
  right-censored there, so the last `T` days of a store are not final, unless
  `time.max_age_days` closes them inside the run (§4); a `field_excursions` item
  does not count the intervals still open at the store end. Analysis
  helpers on a `stream` with `sample < 1` reflect only the sampled particles.
- **Region visits and exposure (`regions`).** Occupancy is evaluated at step
  ends only, so a step that skips across a region with both ends outside is no
  visit. Because the release instant is not a step end, a stay that began by
  release has `steps_inside` one less than its duration in steps (§6.6). Stays
  still open at the end of a run (and stays ended by `beached` or `outside`) are
  right-censored at `last_covered_step + 1` per job. Exposure times and return
  counts need a tracking domain larger than the region and depend on where
  `OUTSIDE` particles leave.
- **Moments at ages (`age_moments`).** `across` and `along` require lon-lat
  fields (HEALPix fields are refused); KELP does not convert field units (such
  as mean sea-surface height) into metres via local gradients. Quantization adds
  `quantum² / 12` to variances (recorded in `rounding_term`, never subtracted;
  it cancels in `diffusivity`). `diffusivity` and `davis_diffusivity` never clip
  negative values.
- **Gross crossing counts depend on `dt` in diffusive runs.** With horizontal or
  vertical diffusion (`numerics.diffusion`, including the vertical `az_*` keys) a
  particle's random walk crosses a line, a horizon or a field level many times
  while it is near it, and the finer the step, the more of these crossings are
  resolved: gross counts grow by roughly a factor √2 for every halving of `dt`.
  This holds for the aggregate crossing counts summed over the two directions,
  the per-particle `count`, the event rows, the gross horizon crossings and
  `days: 0` holds. Net counts (direction 0 minus direction 1, and the per-particle
  `net`), the first and the last crossing and the parity `count mod 2` are
  stable. Report net counts from diffusive runs.
- **`every_nth` on a gridded seed file selects stripes.** `trajectories:
  {every_nth: N}` keeps the particles whose global index is a multiple of N. On a
  seed file written as a regular grid row by row, a row length that shares a factor
  with N keeps whole columns or bands of the grid. Choose N coprime with the row
  length, sort the seeds first with `utils/sort_seeds.py`, or use `{sample: p, seed:
  s}`, which does not depend on the order of the seed file (§10).
- **Per-particle float64 values are bit-identical on one platform only.**
  Interpolated row properties and field values, the end record, the positions at
  ages and the `along_path` columns are equal bit for bit across thread counts,
  shards and legs on one platform, not across platforms with different math
  libraries.
- **Path lengths sum chords.** The path length of `along_path` sums the straight
  segments of the steps. With diffusion it depends on `dt` like the gross crossing
  counts: a random walk's path grows as the step is refined.
- **Contact by depth only.** Contact with the surface layer is decided by a fixed
  depth or a sampled mixed-layer depth; no density criterion is evaluated.
- **The class spread is a sampling error.** It measures the sampling of a run by its
  particles, not the variability of the flow or the errors of the forcing and the
  model (§6.13).
- **`seed_grid` and sorted seed files.** `seed_grid` declares the order of the seed
  file; a seed file sorted with `utils/sort_seeds.py` is no longer in lattice order,
  and `ftle` needs the whole lattice in one store (§6.11). FTLE ridges are an
  indicator of stretching only.
- **Positions tables grow with particles × ages.** A positions table costs 25 bytes
  per particle and age, plus its checkpoint copy.
- **The shards digest of the weights depends on the grouping** (§8): merge the
  shards of every leg the same way, or a later `legs` merge is refused. The same
  holds for the digest of the `pairs` record.
- **Pairs in diffusive and 3-D runs.** With horizontal diffusion the random walk
  adds separation at small scales, up to tens of times the length of one random
  step, which is not dispersion by the flow (§6.14). In a 3-D run pairs are
  compared by their horizontal separation only. The FSLE estimators average over
  completed intervals, so they are biased towards fast separation when many pairs
  are censored; a closed pair stays closed after a resuspension of its member.
- **Face transports are those of the trajectories, on geographic faces** (§6.15).
  They are exact as bookkeeping and non-divergent only as far as the trajectories
  conserve volume; interpolated velocities do not conserve volume exactly. One pass
  includes every open stream tube: complete paths, or paths split by fate, need a
  second pass with `by: group`. The faces of the model's own grid (its edges or C-grid
  faces) are left for a later version, as are faces of a HEALPix grid. A step is
  walked as a straight segment in the chart of degrees, not along a great circle.
  A scalar axis needs the scalar in the data, a density axis a density variable.
- **The first line reached is not a stopping rule** (§6.17). KELP never stops a
  particle at a line, so transport fields of the paths cut off at the final section
  are not available: the faces of a second pass split by the first line reached
  (`by: group`) still hold each particle's whole path.
- **Seeds weighted by transport carry the run's interpolated velocity** (§6.19),
  not the model's face transports, and the quadrature leaves the midpoint error of
  a non-uniform flow and of a bed that changes along a piece.
- **Module statuses (`surfaced`, `settled`, `retired`) in this version** (§4,
  §6.4). Six item types read statuses 1–5 only and are refused before any input
  is read or output created whenever the run's modules declare `surfaced`,
  `settled` or `retired`: `field_events`, `field_excursions`, `regions`,
  `age_moments`, `along_path` and `pair_separation`. `sums` runs next to
  declared module statuses, but sums `ALIVE` particles only (both ends `ALIVE`
  for `delta_<name>`): a `SURFACED`, `SETTLED` or `RETIRED` particle is not
  summed in this version. On a crossing row of a `SURFACED` particle,
  `log_properties: [w]` carries the flow's vertical velocity `w` from the two
  step-end samples, each at the particle's depth (`z = 0` at an end where it is
  `SURFACED`).
- **Left for later versions.** Every item type and key the parser knows is active
  (nothing is held back as "not available in this version"). Not available: the
  faces of the model's own grid, faces of HEALPix grids, a mode that stops
  particles at a line, and module-status handling in the six refused item types
  and in `sums` above.

## §13 References

- Aurell, E., Boffetta, G., Crisanti, A., Paladin, G., & Vulpiani, A. (1997). Predictability in the large: an extension of the concept of Lyapunov exponent. *Journal of Physics A: Mathematical and General*, 30(1), 1-26. https://doi.org/10.1088/0305-4470/30/1/003
- Blanke, B., & Raynaud, S. (1997). Kinematics of the Pacific Equatorial Undercurrent: an Eulerian and Lagrangian approach from GCM results. *Journal of Physical Oceanography*, 27(6), 1038-1053. https://doi.org/10.1175/1520-0485(1997)027<1038:KOTPEU>2.0.CO;2
- Davis, R. E. (1991). Observing the general circulation with floats. *Deep-Sea Research Part A. Oceanographic Research Papers*, 38(Suppl. 1), S531-S571.
- Delhez, É. J. M. (2013). On the concept of exposure time. *Continental Shelf Research*, 71, 27-36. https://doi.org/10.1016/j.csr.2013.09.026
- Döös, K. (1995). Interocean exchange of water masses. *Journal of Geophysical Research: Oceans*, 100(C7), 13499-13514. https://doi.org/10.1029/95JC00337
- Froyland, G., Stuart, R. M., & van Sebille, E. (2014). How well-connected is the surface of the global ocean? *Chaos*, 24(3), 033126. https://doi.org/10.1063/1.4892530
- Gill, A. E. (1982). *Atmosphere-Ocean Dynamics*. Academic Press. https://doi.org/10.1016/s0074-6142(08)x6002-4
- Haller, G. (2015). Lagrangian coherent structures. *Annual Review of Fluid Mechanics*, 47, 137-162. https://doi.org/10.1146/annurev-fluid-010313-141322
- Haza, A. C., Özgökmen, T. M., Griffa, A., Poje, A. C., & Lelong, M.-P. (2014). How does drifter position uncertainty affect ocean dispersion estimates? *Journal of Atmospheric and Oceanic Technology*, 31(12), 2809-2828. https://doi.org/10.1175/JTECH-D-14-00107.1
- Kaplan, E. L., & Meier, P. (1958). Nonparametric estimation from incomplete observations. *Journal of the American Statistical Association*, 53(282), 457-481. https://doi.org/10.1080/01621459.1958.10501452
- Lacorata, G., Aurell, E., & Vulpiani, A. (2001). Drifter dispersion in the Adriatic Sea: Lagrangian data and chaotic model. *Annales Geophysicae*, 19(1), 121-129. https://doi.org/10.5194/angeo-19-121-2001
- Lumpkin, R., & Elipot, S. (2010). Surface drifter pair spreading in the North Atlantic. *Journal of Geophysical Research: Oceans*, 115(C12), C12017. https://doi.org/10.1029/2010JC006338
- McDougall, T. J., & Barker, P. M. (2011). *Getting started with TEOS-10 and the Gibbs Seawater (GSW) Oceanographic Toolbox*. SCOR/IAPSO WG127.
- Mitarai, S., Siegel, D. A., Watson, J. R., Dong, C., & McWilliams, J. C. (2009). Quantifying connectivity in the coastal ocean with application to the Southern California Bight. *Journal of Geophysical Research: Oceans*, 114, C10026. https://doi.org/10.1029/2008JC005166
- Roquet, F., Madec, G., McDougall, T. J., & Barker, P. M. (2015). Accurate polynomial expressions for the density and specific volume of seawater using the TEOS-10 standard. *Ocean Modelling*, 90, 29-43. https://doi.org/10.1016/j.ocemod.2015.04.002
- Vallis, G. K. (2017). *Atmospheric and Oceanic Fluid Dynamics: Fundamentals and Large-Scale Circulation* (2nd ed.). Cambridge University Press. https://doi.org/10.1017/9781107588417
