# Statistics store: crossings, transports, pairs, excursions, maximum age

Index of the store pages: [in-run-statistics.md](in-run-statistics.md).

## Net and gross crossing counts

- A crossings item counts each crossing with its `direction` (0 or 1, in physical
  time). The net count is `count.sel(direction=0) − count.sel(direction=1)`; the
  per-particle summary (`per_particle: true`) carries `count` (both directions) and
  `net` per particle and line, so `(count + net) / 2` crossed in direction 0,
  `(count − net) / 2` in direction 1, and the parity `count % 2`; on a line that
  cannot be passed around (coast to coast, closed) an odd count means the particle
  ended on the other side, on a line with free ends it need not.
- **With diffusion, report net counts.** A random walk near a line or a horizon
  crosses it again and again; the gross counts (summed over directions, the
  per-particle `count`, the event rows, gross horizon crossings) grow by roughly √2
  per halving of `dt`, so they are not a property of the flow. Net counts, the first
  and last crossing and the parity are stable. A gross count from a diffusive run is
  quoted with its `dt` and called a step-dependent number, never a transport.

## The first line reached (`crossings` with `first_of_set`)

- `res.table(item)` holds per particle `first_hit_line` (index into the item's `line`
  coordinate), `first_hit_g`, `first_hit_frac` and `first_hit_direction` (0 from the − to the
  + side, 1 the reverse, in physical time); "none" is −1 (NaN for `frac`). The first hit is
  the first crossing the item keeps (inside its line's depth range) in the run's order of
  steps (attribute `first_hit_order`): in a backward run the run's order is the reverse of
  physical time.
- `first_hit` (the dims of `count`, one count per particle in its whole life) plus the scalar
  `first_hit_outside` (a hit with a `by` key of −1) is the number of particles with a hit. With
  `by: [cohort, line]` (cohorts by release label) and weights, `first_hit_weight` is the matrix
  from each source to the first section reached; sum or select `direction` when it is in `by`,
  and add `first_hit_outside_weight` before a row total.
- A particle without a hit (`first_hit_line == -1`) has not crossed any line by the store's last
  covered step: right-censored, never "never reaches". Count them from the table (never
  released particles are among them: take the released ones from `_set`) and quote them beside
  every fraction or matrix row.

## Transports through grid faces (`face_transports`)

`ds = res.items["flux"]` holds, with the `by` dims first and then the item's own:
`east` over `([vertical,] lat, lon_edge)`, `north` over `([vertical,] lat_edge, lon)`,
`down` over `(depth_edge, lat, lon)`, `outside` over `face` (no `by` dims), and with
`weighted: true` the twins `east_weight`, `north_weight`, `down_weight`, `outside_weight`
(decoded float64 in `weight_units`). Coordinates: always the four horizontal ones, `lat` and
`lon` (cell centres), `lat_edge` (all edges) and `lon_edge` (`nlon` edges on a full-turn grid,
`lon_full_turn = 1`, else `nlon + 1`), also when a family that uses them is not listed;
`depth_edge` with `down`; `vertical_lo` / `vertical_hi` with a vertical axis; `face` (the listed
families). Attributes: `measure = "signed face crossings"`, `sign_convention`, `faces`,
`vertical` (`none`, `depth_bins:<name>` or `variable:<name>`), `vertical_from` (`walk` with
`down`, `crossing` without it, `none`), `vertical_units` when known. The face `east` at
`lon_edge` i lies between the cells i − 1 and i.

- **Signs:** +1 (or + the weight) per crossing toward larger longitude, latitude and depth, −1
  the other way, in physical time, also in a backward run. Unweighted values are net particle
  crossings (int64); exact integer weight sums: `read_generation(path)["dense"][item]`.
- **Two readings, no division by time** (no helper divides by a time): seeds weighted by
  their transport (m³ s⁻¹, `utils/seed_by_transport.py`) released at one instant give the
  transport of the particles' stream tubes through each face, in m³ s⁻¹ (with K release
  instants the sums hold K transports: divide by K for their mean); particles carrying a
  volume or a mass released over a period give the volume or mass through each face over the
  run: divide by the release period for a mean transport. State which reading a number is.
- **Check `outside` before trusting a divergence or a streamfunction.** For every cell
  `inflow − outflow = step ends − step starts` holds exactly in integers for the crossings
  the arrays hold; a crossing outside the grid, outside the vertical bins or with a `by` key
  of −1 is in `outside` instead. With a vertical axis and without `down`, the vertically
  summed faces keep the identity only when no crossing fell outside the bins.
- **Open tubes are sources and sinks.** One pass sums every trajectory, also those still under
  way at the end and those that stranded or left: their release cells are sources and their
  end cells sinks. A closed set of paths has zero divergence; expect sources along the release
  section and sinks where the particles are at the end. Transport of complete paths, or by
  fate, comes from a second pass with `by: group` (kelp-experiment, two-pass campaigns).
- **The faces are geographic, not the model's:** the transport is that of KELP's trajectories,
  exact as bookkeeping and as free of divergence as the trajectories conserve volume
  (interpolated node velocities do not exactly; paths from velocities on the cell sides (NEMO `cgrid`, MITgcm, Oceananigans, MOM6, ICON-O, ROMS) do by their flux scheme).

Helpers (`weighted=None` by default: weighted when the item has weight twins; `True` decodes
the exact integer sums once by `weight_quantum`; `False` gives signed particle counts; the
attribute `units` is the item's `weight_units` when it has one and is left out otherwise,
`"particles"` unweighted; `time_division = "none"`):

- **`face_divergence(res, item)`** (needs `east` and `north`; a missing family is refused by
  name, never read as zero) — `divergence` over `(<by>..., [vertical,] lat, lon)` = outflow −
  inflow of every cell = step starts − step ends **in physical-time order** (a particle tracked
  backward from A to B is a source at B and a sink at A), per depth bin with `down`, else
  summed over the vertical axis (attribute `vertical_sum`); `outside` over `face` beside it.
- **`barotropic_streamfunction(res, item)`** — on the corners `(<by>..., lat_edge, lon_corner)`
  (`lon_corner`: all `nlon + 1` longitude edges, on a full turn the last a turn after the
  first), the vertical axis summed: eastward transport `= −∂ψ/∂y`, northward `= ∂ψ/∂x`
  (a counter-clockwise gyre is a minimum), `ψ = 0` at the corner of the first latitude and
  longitude edges. With `east` and `north`: `psi_north` (up the first meridian, then along the
  parallel), `psi_east` (along the first parallel, then up the meridian) and `residual =
  psi_north − psi_east`, the horizontal divergence summed over the cells south-west of each
  corner — exactly 0 for every set of paths free of divergence (circumpolar flow and a
  throughflow of a regional grid included), non-zero where open tubes start or end: look at
  the residual before quoting ψ (with `down` listed it is not `face_divergence` summed over
  depth). With one horizontal family there is one path: `psi_north` alone (`anchor = "first
  meridian"`, that meridian taken as a streamline) or `psi_east` alone (`"first parallel"`).
- **`overturning_streamfunction(res, item)`** (needs `north` and a vertical axis) — `psi`
  over `(<by>..., vertical_edge, lat_edge)`: the net northward transport through each latitude
  edge between the first vertical edge and edge K, summed over longitude. `psi = 0` at the
  first configured edge: for depth bins the shallowest depth edge (the surface only when it is
  0 m; crossings above it are in `outside`), for a scalar axis its smallest edge. A northward
  upper flow over a southward deeper one gives a positive `psi` between them.

## Particle pairs (`pair_separation`)

The item counts every pair of a cluster declared in the sixth seed column (`kelp-config`
`references/statistics.md`). Arrays: over `(pair_age, <by>)` `n` (open pairs with a valid
separation at the age), the fixed-point sums `sum_d`, `sum_d__d`, `sum_dx__dx`,
`sum_dy__dy`, `sum_dx__dy`, `beyond` and a decoded `mean_d` (with `moments: true`), `hist`
over `(pair_age, separation, <by>)` with `hist_outside` (separations outside the edges),
`invalid` (no finite separation), and
`closed` over `(pair_age, cause, <by>)`; over `(scale, <by>)` `reached`, `completed`,
`sum_tau` and, with `tau_bins_days`, `hist_tau` and `tau_outside`; `no_cohort` /
`no_cohort_reached` with `cohort` in `by`. `d` is the great-circle distance (111,120 m per
degree of arc), `dx`/`dy` east and north of the member with the larger index, at the mean
latitude, in metres; a backward run gives backward dispersion.

- **`relative_dispersion(res, item)`** (`moments: true`) — `n`, `closed` (summed over
  causes), `mean_d` (m), `mean_d2`, `mean_dx2`, `mean_dy2`, `mean_dxdy` (m²) per age;
  `NaN` where `n == 0`; the rounding term `q² / 12` is an attribute, never subtracted.
  Denominator: the pairs still open at that age. Pairs closed by beaching, leaving the
  domain or expiry, and pairs released too late to reach the age, are out of `n`: quote
  `closed` beside every mean, and the share `closed / (n + closed)`.
- **`fsle(res, item, estimator="mean_tau")`** (`scales_km`) — `ratio` of consecutive
  scales, `reached`, `completed`, `censored = reached − completed`, `mean_tau_s`,
  `fsle_per_s = ln(ratio) / mean_tau_s` over `(scale, <by>)`;
  `estimator="mean_inverse_tau"` (needs `log: true`) averages `1 / tau` over the passage
  rows (`scale` only, `zero_tau` counted apart). Both average completed intervals only, so
  the rate leans fast when `censored` is not small against `completed`: print both counts
  with every FSLE value.
- **`exit_times(res, item)`** (`scales_km` and `log: true`) — per pair and completed
  interval `job`, `particle`, `partner`, `scale` (the lower scale), `tau_s`; intervals that
  started at scales already exceeded at release are not returned; the same censoring bias.
- A pair closes for good when either member stops being ALIVE (cause `outside`, else
  `expired`, else `beached`); scales at or below the release separation count as passed at
  release and start no interval, so seed pairs below the smallest scale.

## Excursions beyond a level (`field_excursions`)

`intervals` over `(<by>..., begin, end, duration, offset)` counts every ENDED interval
a particle spent on one side of a level: `begin` `crossing` (began at a level
crossing) or `start` (release, after a gap, resuspension); `end` `crossing`, `gap`,
`beached`, `outside` (and `expired`); `duration` bins `[duration_lo_days,
duration_hi_days)`; `offset` the largest configured offset passed inside the interval,
bins `[offset_lo, offset_hi)` with bin 0 = none passed. `intervals_outside` holds the
ended intervals with a key outside its bins (a duration beyond the last edge, label
−1, no cohort, a release value not finite for `release_side`); weight twins with
`weighted: true`. Attributes: `measure`, `offsets`, `duration_edges_days`,
`side_convention` (0 below, 1 at or above).

- **Excursions from home:** `side != release_side` (with `release_side` in `by`) are
  the intervals away from the release side, `analysis.excursions(..., home="release")`
  as a dim. An interval begun at a start beyond an offset without passing it inside
  has a smaller offset bin; the `begin` dim separates those.
- **Censoring:** `end == crossing` is a completed excursion; `gap`, `beached`,
  `outside`, `expired` end it without a return (the `censored` of
  `analysis.excursions`). Intervals still open at the store's end are NOT in
  `intervals`; their number is the item's generation line (`<item>: open intervals
  <n>` in the run log). For a duration distribution or a survival estimate over the
  duration bins take `end == crossing` as events and the other ends as censored, and
  quote the open count; with a store closed by expiry it is 0.
- **Durations** run from the begin instant to the end instant (`(g + 1, 0)` for the
  end-state ends), so a `start` interval of a particle released at a step begins at
  that step's start. `label` is the label at the begin, `depth`, `window` and `age`
  those at the end: an interval is counted in the window it ends in.
- Arrays add in every merge (windows and cohorts by their union); no rows, no table.

## Derived band labels (`labels` with `derived`)

An item over a derived band label counts each particle by the band or side its
interpolated field value falls in, evaluated at its position; it is not bit-identical to
the same item over a precomputed band raster (a raster classifies grid cells). The
denominators differ too: `counts` skips a particle outside the band (`-1`) instead of
counting it in `outside`, so a band count over the released particles needs the
out-of-band number from another item (a `budget` or an undivided `counts`); `snapshots` and
`failures` put out-of-band particles in `outside`, so their row sums stay the denominator.
The store stamps `derived_label_sha256` per item (the definition and the field's digest):
compare it before setting two runs side by side.

## Runs with a maximum age (`time.max_age_days`)

The status 5 `expired` (a particle that reached its maximum age of `N` steps) is an
end state of its own in every item, and only in a run with the key; a store written
without it keeps its shapes, coordinates and attributes unchanged, so a reader that
indexes `end_state`, `cause` or `status` by NAME works on both. A particle moves exactly
`N` steps after its release and is ALIVE at age `N` (a `snapshots` or `age_moments` age
equal to `N` counts it at its position); it expires at the start of the next step, so
it is in `ended` "expired" from age `N + 1` on. The expiry step moves no particle, so
it adds no path length and no crossing. Where each item puts it:

- `failures`: two more transitions, `alive_to_expired` and `beached_to_expired` (the
  second when `beaching.resuspension` is other than `never`, or for a `LANDFAST`
  particle of `modules.sea_ice`), counted in the step
  after the last step of motion; a stranding in the last step of motion stays an
  `alive_to_beached`. In a sea-ice run (`modules.sea_ice`), `failures` appends
  `beached_to_retired` in `mode: pure` (ice melting under a beached or landfast
  particle) and `beached_to_surfaced` last in `mode: two_state` with
  `landfast: true` (a landfast particle released back into mobile sea ice); its
  `reason` coordinate holds the run's declared `StatusReason` codes in sorted
  order (`0 1 2 3 4 5` / `0 1 2 3 4 5 9` in pure mode; `0 1 2 3 4 11` /
  `0 1 2 3 4 9 11` in two-state mode — codes, not dense 0-based indices): select
  reasons by code (`ds.sel(reason=9)` for `LANDFAST`, `ds.sel(reason=11)` for
  `FROZEN_IN`), never by positional index (`isel(reason=9)`). Stores with
  different `reason` coordinates cannot be merged.
- `snapshots`: `ended` gains `expired`; `position_states` puts `expired` at code 4 (before any declared module statuses).
- `budget`: the `status` coordinate gains `expired`.
- The end record: `end_status` 3 (`expired`, before any declared `settled`/`retired` codes in `end_status_codes`), `end_n` the step end of the expiry step, the final
  position; a BEACHED particle that expires has its beached end replaced.
- `regions`: the exit cause `expired` (code 3 in the rows' `cause` / `first_cause`);
  `first_stay_survival` treats a stay ended by expiry as right-censored, like
  `beached` and `outside`, and returns `censored_expired` when the store's `cause`
  coordinate holds `expired` (the keys of older stores are unchanged).
- `field_events`: the unresolved cause `expired` and the status row kind `expired`; a
  hold still pending when its particle expires closes as unresolved `expired`, never
  as confirmed. `field_intervals` ends such an interval with `end_kind == "expired"`,
  `dt_crossings` reports it unresolved with cause `expired`, and `excursions` marks it
  censored.
- `field_excursions`: the `end` entry `expired`; such an interval includes the expiry
  step (one `dt`).
- `pair_separation`: the close cause `expired`; a pair closes as `outside` when
  either partner is outside, else as `expired` when either has expired, else as
  `beached`.
- `age_moments`: `ended` gains `expired`.

Denominators: the row sums of [store-denominators.md](store-denominators.md) include `expired` (sum `ended` over all its
`end_state` entries; never pick the first two by position). An expired particle is
neither retained nor lost: quote it as its own row beside `beached` and `outside`.

**A store closed by expiry.** When every particle's expiry step `r + N` lies inside the
run (a run of one step more than the motion), the store holds no open state at its end:
the `field_events` pending table is empty, the `regions` open-stay table holds no open
stay, and `field_excursions` reports `open intervals 0`. Every hold is decided, every stay and
interval ended, so durations need no censoring by the store end; the ends by expiry
(`expired`) are then the right-censored part, cut by the chosen age, not by the data.
A store whose expiry steps fall outside the run keeps everything open, as without the
key: check the pending table and the generation line before treating counts as final.
