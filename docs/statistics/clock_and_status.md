# In-run statistics: the clock, and who is counted

> **Covers:** steps and the instant of an event, windows, cohorts, sampling every n-th step, and which statuses count in which item.
> **Index of the guide:** [statistics.md](../statistics.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/statistics/clock.py:StatsClock`, `src/kelp/statistics/config.py:check_statuses`, `src/kelp/statistics/items.py:failure_transitions`, `src/kelp/statistics/items.py:snapshot_end_states`, `src/kelp/statistics/items.py:snapshot_position_states`.

## §3 The clock

### Steps and the instant of an event

The statistics use the run's **record clock**, the clock the trajectory file's
`time` follows (`io_and_time/output.md` §5.2). Global step `g` (0 for the run's first step,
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
A `jobs` merge ([§8](merging.md)) needs whole-second values. `t_g0` is computed once, at the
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
| `crossings`, `horizon_crossings` | mobile before the step (`ALIVE` or `SURFACED`; with `modules.buoyancy.resuspend` also `SETTLED`), not `OUTSIDE` or `NOT_RELEASED` after it (`ALIVE`, `BEACHED`, `EXPIRED`, `SURFACED`, `SETTLED` or `RETIRED`), and moved | at the crossing point, at the crossing instant `(g, frac)` |
| `face_transports` | mobile before the step (`ALIVE` or `SURFACED`; with `modules.buoyancy.resuspend` also `SETTLED`), not `OUTSIDE` or `NOT_RELEASED` after it, and moved (the steps of `crossings`) | at each face the step crosses, at the crossing instant `(g, frac)` ([§6.15](transports.md)) |
| `field_events` | crossings: ALIVE before the step, ALIVE or BEACHED after it, and moved; status events also catch releases, gaps, beaching, exits and resuspensions ([§6.5](field_events.md); refused next to declared module statuses) | at the crossing point and instant `(g, frac)`; hold events are binned at the pass |
| `field_excursions` | the steps and status events of `field_events` ([§6.20](field_excursions.md); refused next to declared module statuses) | an interval is binned at its end instant, its label at its begin |
| `failures` | a status change from before to after the step: ALIVE→BEACHED, ALIVE→OUTSIDE, BEACHED→ALIVE (resuspension); with `time.max_age_days` also ALIVE→EXPIRED and BEACHED→EXPIRED; with declared module statuses also the transitions listed below | at the post-step position — for a reverted step the position the particle was kept at — at the step end |
| `snapshots` | every particle whose age reaches one of the item's ages at the end of this step, whatever its status: statuses in the item's status set in `count`, the others in `ended` ([§6.1](snapshots.md)) | at the post-step position, at the step end |
| `regions` | entries by release (release step, pre-step ALIVE inside a region), exits (pre-step ALIVE inside a region, post-hook not in that region) and step-end entries (post-hook ALIVE in a region different from pre-step) ([§6.6](regions.md); refused next to declared module statuses) | pre-step position at `(r, 0)` for entries by release; post-hook position at `(g, 1)` for exits and step-end entries |
| `age_moments` | every particle whose age reaches one of the item's listed ages at the end of this step: ALIVE particles into enabled moment blocks, non-ALIVE into `ended` ([§6.7](age_moments.md); refused next to declared module statuses) | at the post-step position and step end (with release velocity sampled at the start of the release step when `velocity: true`) |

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
  that it reaches in `ended` under `expired` ([§6.1](snapshots.md), [§6.7](age_moments.md)) — `snapshots` in
  `count` instead when its `status` set names `expired` — and the positions table
  gives it state 4 ([§6.11](snapshots.md));
- `field_events` writes a status row `expired` and closes the pending passes of a
  particle that goes from ALIVE to EXPIRED as unresolved with cause `expired`
  ([§6.5](field_events.md));
- `field_excursions` ends the open intervals with the end `expired` ([§6.20](field_excursions.md));
- `regions` closes an open stay with an exit of cause `expired` ([§6.6](regions.md));
- `budget` counts it under the status `expired` ([§6.9](per_particle.md));
- the end record writes `end_status = 3` ([§6.12](per_particle.md)).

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
  sampled step end and the per-window row sum stays `P × steps_in_window` ([§6.9](per_particle.md)).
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
  `settled_to_expired` at the end of its `transition` coordinate. In a run whose
  `modules.buoyancy` has `resuspend` it appends `settled_to_alive` and (with
  `time.max_age_days`) `settled_to_expired`. Any other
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
  ([§6.1](snapshots.md), [§6.11](snapshots.md)).
- The end record (`statistics.end_record`) appends `settled` and `retired`
  where declared to `end_status_codes` (never `surfaced`, because a `SURFACED`
  particle is still mobile). Any status change of a released particle into a
  labelled non-mobile status (`BEACHED`, `OUTSIDE`, `EXPIRED`, `SETTLED`,
  `RETIRED`) writes `end_n = g + 1`, its code, `end_reason` and the post-hook
  position (replacing any standing end); any change from an immobile status
  (`BEACHED`, `SETTLED`) to a mobile status (`ALIVE`, `SURFACED`) clears the
  record and increments `resuspensions`; changes between `ALIVE` and `SURFACED`
  leave the record alone ([§6.12](per_particle.md)).
- `crossings`, `horizon_crossings` and `face_transports` count any moved step
  whose pre-step status is mobile (`ALIVE` or `SURFACED`) and whose post-hook
  status is not `OUTSIDE` or `NOT_RELEASED` (`ALIVE`, `BEACHED`, `EXPIRED`,
  `SURFACED`, `SETTLED` or `RETIRED`, [§6.15](transports.md)). In a run with
  `modules.buoyancy.resuspend` a step begun `SETTLED` counts too. Such a particle moves only up and down: when it
  is lifted off the bed, and with a bed whose depth changes with the sea level (moving layers, FESOM-C, FVCOM). In every
  other run a particle at rest makes no crossing, also where its depth changes with the sea level. On a crossing row of a `SURFACED`
  particle, `log_properties: [w]` carries the flow's vertical velocity `w`,
  blended to the crossing from the two step-end samples like every logged
  property, each taken at the particle's depth (`z = 0` at an end where it is
  `SURFACED`, so a step that enters `SURFACED` blends a subsurface and a surface
  sample), not the particle's state velocity.
- `sums` stays restricted to `ALIVE` (both ends `ALIVE` for `delta_<name>`): a
  `SURFACED`, `SETTLED` or `RETIRED` particle is not summed in this version
  ([§6.4](quantities_and_sums.md), [§12](limits.md)).
- `field_events`, `field_excursions`, `regions`, `age_moments`, `along_path`
  and `pair_separation` handle statuses 1–5 only in this version and are refused
  before any input is read or output created whenever the run's modules declare
  `surfaced`, `settled` or `retired` ([§12](limits.md)).

A `counts` or `snapshots` status list naming a status the run cannot hold
(`expired` without `time.max_age_days`, or a module status no module declares)
is likewise refused before any input is read. Runs without declared module
statuses write the same coordinates, attributes and bytes as before. The
built-in `buoyancy` module emits `surfaced`, `settled` or `retired` when its
`surface_outcome` or `bed_outcome` is `to_surfaced`, `to_settled` or `to_retired`,
and `biofouling` and `regulated_sinking` emit `settled` or `retired` via
`bed_outcome`;
the built-in `sea_ice` module (`modules.sea_ice`) emits `retired` (reason
`ICE_ABSENT`, code 5) in `mode: pure`, `surfaced` (reason `FROZEN_IN`, code 11)
in `mode: two_state`, and with `landfast: true` in either mode `beached` with
reason `LANDFAST` (code 9), appending `beached_to_retired` in pure mode and
`beached_to_surfaced` in two-state landfast runs to `failures` ([§6.1](snapshots.md)); the
built-in `iceberg` module (`modules.iceberg`) emits `surfaced` (reason
`ICEBERG`, code 12), `settled` (reason `GROUNDED`, code 10), and `retired`
(reason `MELTED`, code 6), appending `settled_to_surfaced`,
`settled_to_retired`, and (with `time.max_age_days`) `settled_to_expired` to
`failures`; the built-in `oil` module emits `surfaced` (reason `SURFACE_HIT`, code 3), and
`bgc_traits` with `retire_below` emits `retired` (reason `MORTALITY`, code 7). In a
pure sea-ice run (any module masking the primary velocity), unmasked
primary-velocity quantities (`u`, `v`, `u_eddy`, `v_eddy` and their
`delta_`/`change_` forms in `sums`, `log_properties` or `along_path` `extrema`,
`age_moments` with `velocity` or `davis`, and `statistics.references`, as well
as `FlowSampler` / `sample_velocity`) are refused before any input is read or
output created (and in `kelp info`), because the endpoint sampler interpolates
unmasked velocities rather than the concentration-masked ice stencil
(`sea_ice/output.md` §8). The same horizontal velocity quantities, references, and
`FlowSampler` / `sample_velocity` are also refused in runs with a velocity lock
(`modules.sea_ice` in `mode: two_state`, `oil` with `ice_ramp`, `iceberg` with
`lock`) or `velocity_add` terms (`windage`, `stokes`, `oil`, `iceberg`), because
the sampler would report another velocity than the particle's
(`sea_ice/two_state.md` §10).

**Closing every open interval inside the run.** Whatever is still open at the
store's last covered step — a pending pass of `field_events`, an open stay of
`regions`, an open interval of `field_excursions` — is censored there ([§9](reading.md)). With
`time.max_age_days` the run can close all of it itself: the expiry step of a
particle released at step `r` is `r + N`, and the statistics hook of that step
closes everything the particle holds open. This happens only when that step is a
step of the run:

```
r + N <= last step of the run        (start step + n_steps − 1)
```

Otherwise the particle is never retired and everything stays open at the store's
end. `N = max_age_days · 86400 / |dt|` must be a whole number of steps, else the
run is refused (`time.max_age_days`, [configuration/time.md](../configuration/time.md) §6). For one release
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
axis. Jobs that each set their own `max_age_days` merge with `--kind jobs` ([§8](merging.md)).

On a rotated mesh (`mesh.rotation`) the positions are turned back into geographic
coordinates once per step before any item sees them; every grid, label, line and
box is geographic. The conversion is done particle by particle on all threads, so
a particle's statistics position does not depend on the shard it runs in or on the
thread count. These positions agree with the positions in the trajectory file to
rounding, not bit for bit: the difference is well below a micrometre further than
100 km from a geographic pole and below a millimetre down to 10 m from it. A
particle that close to a cell edge, a section line or a label boundary can
therefore be counted on the other side than its stored position suggests.
