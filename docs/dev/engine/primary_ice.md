# Developer notes — sea ice of the run's own output

> **Covers:** clock, cadence, units of the concentration, preflight and post-step evaluation of `engine/primary_ice.py`.
> **Index:** [engine.md](../engine.md).
> **Code:** `src/kelp/engine/primary_ice.py:stream_units`, `src/kelp/engine/primary_ice.py:ice_stream_records`, `src/kelp/engine/primary_ice.py:stream_ice_inputs`.

## Pure-ice clock (`engine/primary_ice.py`)

The time-axis decisions of a pure-ice run (a module with a `masked_uv` requirement on the primary field), made
from the data before any output. Pure functions on arrays and on datasets the caller opened; nothing here changes
the readers, the resolved axis or the run clock. `kelp.readers` and `cftime` are imported inside the functions.

- **`clock_text(data_cfg, from_files=False) -> str`:** the declared clock in words: `"time_averaging: mean (end-stamped means at
  window midpoints)"`, `"time_averaging: instant"`, `"time_stamp: <s>, time_window: <w>[, time_offset: <o>]
  (each record at its window centre)"` (no suffix for `time_stamp: instant`: snapshots sit at their stamps; the
  stamp options are read first; a run never has both), or when `from_files=True` (readers with
  `ReaderDeclaration.clock_from_files = True`, i.e. `fesom14`, where `data.time_averaging` stays unset)
  `"the clock of the files (each record at its window centre)"`. No clock declared (with `from_files=False`):
  `ValueError(CLOCK_REFUSAL)`, the three cases (end-stamped means -> `time_averaging: mean`; centre-stamped ->
  `time_stamp: centre` + `time_window: calendar_day`; start-stamped -> `time_stamp: start` + `time_window:
  calendar_day`), without the `modules.<name>: ` prefix that `preflight._module_error` adds. The default guess
  `mean` of an ocean run is never taken: it would put centre-stamped means half a window early.
- **`SourceAxis`** (frozen): `seconds` (float64, every record's decoded stamp in seconds after the first record of
  the first source), `labels` (ISO text in the axis' calendar, `2005-01-01T23:15:00`), `files` (`(path, first
  merged index, record count)` per source), `widths` (CF bounds width per record in seconds, NaN for a source
  without bounds; None when no source has bounds), `leads` (the part of the window before the stamp, in seconds,
  as `widths`) and `bounds` (`(lower, upper)` ISO text per record, None for a
  record without; None when no source has bounds).
- **`source_axis(sources, time_name="time")`:** the header pass over the `(path, dataset)` sources of the ice
  velocity, in time order, as the reader's own opener opened them — the stamps as written, before the midpoint
  shift of `time_averaging: mean` (`readers._shift_to_midpoints`) and before `apply_time_options` places anything.
  Record `k` of source `j` is merged record `sum(n_i, i < j) + k`. Every stamp is differenced as a `cftime`
  datetime of the axis' own calendar, never coerced to another: `cftime` values keep their class (`standard` /
  `gregorian` is the mixed Julian/Gregorian `DatetimeGregorian`, where 29 February 1500 exists and 4 -> 15 October
  1582 is one day; a `noleap` 28 February -> 1 March 2004 is 86 400 s, coerced to the Gregorian calendar it would be
  172 800 s); `datetime64` and plain `datetime` values take the class of the coordinate's calendar attribute or
  encoding (`proleptic_gregorian` -> `DatetimeProlepticGregorian`, else `DatetimeGregorian`), so a file decoded to
  `datetime64` and the next one decoded to `cftime` (past 2262) form one axis. Calendar aliases (`gregorian`,
  `365_day`, `366_day`) are folded for the same-calendar check. Undecoded numbers with
  CF units are decoded with `cftime.num2date`; bounds without units take the coordinate's. The bounds come from the
  variable the time coordinate's `bounds` attribute names (`(time, 2)`); width = upper - lower in the same
  calendar. Refused (`ValueError` naming the path): a source without the time dimension, a time axis without a
  calendar epoch, a source in another calendar than the first.
- **`records_read(*, temporal_interp, start_idx, sim_time_start, file_times, n_steps, dt, time_dir)`:** the record
  indices a run reads, in travel order, on the RESOLVED axis (the indices are the same on the source stamps).
  Interpolation mode: `t_first`, `t_last` from `preflight_clock` (stop mode), then from the record at or before
  `t_first` (forward; at or after it backward) to the first record at or past `t_last` (the arrival record), with
  the loop's snap band `snap` (a time this close to a record is on it): the caller passes `1e-5·max(|dt|, 1)` for
  time-interpolated RK2/RK4 (`tracking._snapshot_band`) and `5e-10·max(|dt|, 1)` for Euler (the loop's `_snap`),
  None = the RK band, backward starts `max(1e-6, snap)` as the loop's downward shift; discrete mode: `start_idx + g·dir` for `g = 0 … n_steps` (each
  step's record and its next one); both clipped to the axis (the loop stops there).
- **`cadence_decision(axis, indices) -> (max interval s, number of records)`:** the intervals `|Δt|` between
  consecutive needed records on `axis.seconds`. Fewer than two records: `ValueError("the ice cadence cannot be
  established from one record")`. Records
  that are not evenly spaced are refused: the largest interval minus the smallest exceeds 60 s, unless
  `calendar_form` finds months or years; the message names the largest interval (the first on a
  tie), its two records (index and stamp) and the smallest interval. On the source stamps because the midpoint
  shift hides a missing record: six-hourly stamps at hours 0, 6, 18, 24 become -3, 3, 12, 21 h, whose last two
  intervals are both 9 h.
- **`calendar_form(axis, indices) -> "month" | "year" | None`:** the form when every two consecutive needed records
  are one calendar month (28 to 31 days) or one calendar year (360 to 366 days) apart, by the lengths and by
  `SourceAxis.months` (`12·year + month` of each stamp).
- **`cadence_warning(cadence_s) -> str | None`:** the text of the warning when the largest interval exceeds
  `WARN_INTERVAL_S + CADENCE_TOL_S` (86 400 + 60 s); it ends with `streams.SLOW_ICE_TEXT`, which the warning on an ice
  stream shares. `preflight_ice` emits it as `modules.<module>: ...`.
- **`bounds_check(axis, indices, cadence_s)`:** no-op when `axis.widths is None`; else a needed record with a finite
  width more than 60 s from `cadence_s` (for a `calendar_form`, outside
  28 to 31 or 360 to 366 days, with the same tolerance) is refused, naming the record, its width and both bounds. Without bounds
  the stamps cannot show a partial first window, and the run treats the first record as a full window (no
  detection logic).
- **`check_discrete_clock(file_times, labels, *, start_idx, n_steps, dt, time_dir, start_step=0)`:** discrete mode, on the
  RESOLVED axis, on the grid of the run's origin record `k0 = start_idx − start_step·dir` (the call's start record
  when `k0` is off the axis): for every global boundary `g = start_step … start_step + n_steps` whose record
  `k = k0 + g·dir` lies on the axis, `|file_times[k] − (file_times[k0] + g·dir·|dt|)| ≤ max(0.1, 1e-3·|dt|)`
  (a resumed call, `start_step > 0`, checks what the uncut run checked), else `ValueError("discrete mode
  advances one record per step: record <k> (<label>) is <d> s off the step grid at boundary <g>; set numerics.dt
  to the record interval, or numerics.temporal_interp: true")` (`<label>` the time in seconds when `labels` is
  None). Cumulative, so a `dt` a little off the record interval is refused once the labels drift past the
  tolerance (86 399 s on daily records at boundary 87), which the legacy per-axis `readers._check_discrete_dt`
  accepts; records outside the run's range are never looked at, so a gap after the run's last record passes, which
  the legacy check refuses. In a pure-ice run this check takes the place of both calls of `_check_discrete_dt`;
  every other run keeps the legacy check.

### Pure-ice preflight and post-step evaluation (`engine/primary_ice.py`)

- **`IceDecision`** (frozen): `module`, `conc_var`, `floor`, `scale` (1.0 or 0.01), `units_text`, `units_warning`, `units_attribute`, `frame_text`, `clock_text`, `cadence_s`, `n_records` (the records the realization reads), `discrete`, `wet_mask_text` (`"<names> at record 0 of <meshpath>"` on HEALPix, else None), `on_sides: bool = False` (True when `mesh.sides is not None`). Attached per realization as `ResolvedModules.primary_ice`.
- **`preflight_ice(config, mesh, reader, ds, resolved, *, start_idx, sim_time_start, file_times, n_steps, dt, time_dir, temporal_interp, realization) -> IceDecision`:** in order: the velocity layout (`reader.probe_uv_layout` must be `"side"` when `mesh.sides is not None`, else `"node"`: `"element u, v are refused: the speeds of the ice are read at the nodes"`); the declared clock (`clock_text`); a missing time axis refused; the header pass over the sources of `mode.var_u` (`ice_sources`: `(path, dataset)` pairs opened with the reader's own `variable_files` opener when present, closed after) -> `source_axis` and `frame_summary` (`"none: speeds through the cell sides"` when `on_sides`, else the `check_fesom_frame` texts of the u and v sources, distinct ones joined by `; `); `records_read` with the loop's snap band (`5e-10·max(|dt|,1)`, `1e-5·max(|dt|,1)` for RK2/RK4/RK45 with interpolation); the source count against the dataset's; `cadence_decision`, `bounds_check`; in discrete mode `check_discrete_clock` with the source labels; `decide_units` (its warning emitted); the start record read with `sample_vars=[conc_var]` (plus `readers.ice_read_kwargs(...)`: `ice=IceReadArgs(...)` on HEALPix, `keep_gaps=True` when `on_sides`, or what the reader's `ice_read_kwargs(...)` returns, as with FESOM2, which runs `refuse_speeds_on_land`) for `speed_warning` (emitted on node meshes; skipped when `on_sides`); with a `conc_at` thickness or volume on the primary stream (`resolved.ice_source.thick`) the same read probes it (`sample_vars=[conc_var, thick]`, `IceReadArgs(thick_var=thick)` on HEALPix, `keep_gaps=True` on sides): a variable not in the dataset ("the ice thickness variable '<v>' (the conc_at field requirement) is not in the dataset", "ice volume variable" for a volume), a reader refusal naming it (prefixed "the ice thickness variable '<v>': "), or a read that is not a 1-D field of `mesh.n_elements` ("cell", when `on_sides`) or `mesh.n_nodes` ("node") values is refused before any output and in `kelp info`. A `ValueError` is re-raised through `preflight._module_error` as `modules.<m>: [realization <k>: ]<text>` (the realization only with `time.num_runs > 1`).
- **`info_block(decision, config, module_cfg, *, dt=None) -> List[str]`:** the `kelp info` block of a pure-ice run (layout in [tracking.md](../tracking.md), `cli/main.py`); when `decision.on_sides` is true, `velocity` prints `SIDE_SPEEDS_TEXT` (`"taken as normal speeds at the U and V points"`) and `"none in a cell with <conc_var> < <floor>"`, and `end` says `"no ice velocity in its cell"` instead of `"no ice node"`; `module_cfg` is the configured masking module (its settings read by attribute) or a dict of settings; the `end`, `landfast`, `year class`, and `diagnostics` (only with `diagnostics: true`: `"time in ice, smallest concentration[, thickness '<var>' | volume '<var>']"`) lines appear when the module has those settings; `n_fast` is the module's `n_fast_steps(dt)` (`dt` defaults to `numerics.dt`).
- **`ice_attributes(decision, config, module_cfg, time_dir) -> Dict`:** the core's `ice_*` global attributes of a pure-ice store (list in [tracking.md](../tracking.md)); `ice_conc_min` and `ice_conc_floor` are floats, the rest strings; `ice_conc_interp` is `"cell value"` when `decision.on_sides` else `"masked_barycentric"`; `ice_conc_min` and `ice_end_meaning` (`END_MEANING_SIDES` on side meshes, `END_MEANING_FORWARD` on node meshes, `END_MEANING_BACKWARD` backward) only with a `conc_min` setting. `ICE_ATTRIBUTE_NAMES` lists every name; each is in `preflight.CORE_ATTRIBUTES`.
- **`speed_warning(mesh, u, v, A, scale, floor, dt) -> Optional[str]`:** over the nodes with finite `A`, `A·scale >= floor` and finite `u`, `v`: `q = |(u, v)|·|dt| / h` with `h` the node's shortest incident edge (great circle on `mesh.r_earth`); the 99th percentile of `q` above 0.5 → "the ice moves more than half the shortest incident edge in one step at more than 1 % of the ice nodes (99th percentile <q>); consider a smaller numerics.dt", else None.
- **`post_eval(state, mesh, vel, vel_next, dt_to_next, dt, time_dir, ice, run_mask) -> dict`:** the end-of-step evaluation at the post-hook position: when `mesh.sides is not None`, delegates to `numerics/side_ice.py:side_ice_inputs` on `side_step_records(...)` at `float(time_dir) * float(dt)`; otherwise calls `numerics.ice_drift.ice_post_eval` on the fields of `_ice_fields(..., start=False)` at `alpha = dt / dt_to_next` (`dt` the loop's step length), 0 without a next record, 1 in discrete mode (the end record); returns float64 `ice_conc`, `ice_conc_ok`, `ice_speed`, `coastal`, `ice_end_all_masked`, and with a thickness `ice_thick`, `ice_thick_ok` (zeros outside `run_mask`). For an interpolated step that crossed a record the loop passes the field of the step-end bracket as `vel` with `vel_next=None` (alpha 0 on that field: its own bracket blend), not the step's pair (`docs/dev/tracking.md`, pure-ice step order). **`ice_inputs(post, ice)`** adds the step-start scratch of `ice` as float64 `ice_conc0`, `ice_conc0_ok`, `ice_all_masked`, `ice_outside` (plus `ice_thick0`, `ice_thick0_ok` with a thickness).
- **Stream ice (`stream_units`, `ice_stream_records`, `stream_ice_inputs`):** `stream_units(...) -> StreamIce` runs `units_scan` / `units_recheck` across each file segment of a stream's concentration role over the union of all realizations' read records (all records when `clock=None`), storing the deciding file's base name in `StreamIce.units_text` (while refusals and the units-attribute warning keep full paths); `ice_stream_records(step_records, times, ice_source, scale, band) -> IceStreamRecords` packs the step's stream arrays; `stream_ice_inputs(state, mesh, records, t_end, time_dir, run_mask, all_masked=None) -> dict` delegates to `numerics/side_ice.py:side_ice_inputs` when `mesh.sides is not None`, else calls `ice_post_eval_stream` at `t_end`, returning `ice_conc`, `ice_conc_ok`, `ice_speed`, `coastal`, `ice_all_masked` (the lock scratch), `ice_end_all_masked`, and with a thickness `ice_thick`, `ice_thick_ok`.

### Concentration units (`engine/primary_ice.py`)

A concentration store holds fractions (0-1) or percentages (0-100); the `units` attribute is not trusted (an
archive writes `units = "%"` over fractions). The units are decided from the values at preflight, for every file
the run reads, before any output and in `kelp info`.

- **`units_scan(maxima, start, direction) -> UnitsScan(kind, index, m)`:** the scan of one segment's record maxima
  (any sequence with `len` and indexing; read lazily, the scan stops at the deciding record) from `start` along
  `direction` to the end of the segment, past the run's last record too. A maximum that is not finite or `<= 0` is
  a record without ice. The first record with ice decides: `M <= 1.01` (`FRACTION_MAX`, a remap overshoot)
  fraction, `15 < M <= 101` (`AMBIGUOUS_MAX`, `PERCENT_MAX`) percent, `M > 101` refused; `1.01 < M <= 15` opens the
  band, in which the first later maximum above 15 decides (percent, or refused above 101); none -> `ambiguous`
  (`index` None, `m` the largest band maximum). No record with ice -> `none` (`index`, `m` None). The band edge 15
  is an inference: below it a store may be a fraction overshoot or percent with little ice.
- **`units_recheck(scans, labels, *, stamps=None) -> "fraction" | "percent"`:** the segments in travel order. The
  first must decide fraction or percent (`ambiguous`, `none`, `refused` there: `ValueError`; a run whose first file
  has no ice cannot decide). A later segment is accepted when it decides the same, when it is `none` (no ice is 0 in
  both units, so the file says nothing about them: an ice-free year in a regional crop), or when it is `ambiguous`
  in a percent run (a file with little ice); else refused (the other units, `ambiguous` in a fraction run, a maximum
  above 101). Messages
  name the file, the record (`record <k> (<time>) of <file>`, the time from `stamps` when given) and `M`.
- **`attribute_disagrees(units_attr, kind)`:** percent tokens `%`, `percent`, `percentage`, `pct`; fraction tokens
  `1`, `fraction`, `frac`, `0-1`, `dimensionless` (case and blanks ignored); a fraction decision disagrees with a
  percent token; a percent decision with a fraction token, but not with an empty or missing attribute.
  **`units_attribute(ds, conc_var)`:** the variable's `units` (attributes, then encoding) or None.
- **`conc_segments(reader_name, ds, config, conc_var, indices, time_dir) -> [Segment(label, merged, start,
  stamps)]`:** the source files of `conc_var`, each opened header-only with the reader's opener and passed through
  `source_axis` (stamps as written, the record count). Readers exposing `variable_files(config, var)` (such as
  `Fesom14Reader` and `Fesom2Reader` yearly `<conc_var>.fesom.<YYYY>.nc` via `_fesom2_var_files`) supply the
  per-file segments in time order; record `k` of the `j`-th file is merged
  record `sum(n_i, i < j) + k` — the order `_open_var_mf` combines the files in (`by_coords`, overlaps refused),
  which holds under the stamp options too, where the merged axis no longer carries the source stamps (a test pins
  that each file's decoded stamps equal the merged stamps on its range, per-file and common epochs, `standard` and
  `noleap`). A single FESOM2 file or store: one segment, `data.ncinput`. HEALPix: one segment, the store that holds
  `conc_var` (`readers/healpix.py:_variable_sources`, a `data.ncinput_scalars` store) or the main store. Only files
  whose merged range meets `indices` (the records the run reads, travel order) are segments; ordered by the travel
  order; `start` is the position in the file of the first record the run reads there. `conc_var` not in `ds`:
  `ValueError("<conc_var> is not in the dataset; variables present: [...]")`; the files' records not adding up to
  the dataset's: `ValueError`.
- **`decide_units(reader, ds, mesh, config, conc_var, indices, time_dir, declared=None) -> (scale, text, warning)`** (`declared`: `modules.sea_ice.conc_units`, and in `stream_units` the role's `units:` entry; `units_recheck` takes it only where the first segment holds no ice, or is ambiguous and declared in percent, and holds the later segments to it)**:** per segment
  the maxima over the run's nodes, read through `reader.read_scalar_fields` with
  `readers.open_water_kwargs(mesh.type, ...)` — so a HEALPix concentration store whose record has no finite value
  (open water in summer) is a record without ice, not the joined-store refusal; `scale` 1.0 or 0.01; `text =
  "<fraction|percent> (max <M> at record <k> of <file>)"` (`M` six digits, `1.0` not `1`); `warning` when the
  attribute disagrees, else None (the caller emits it). The attribute never decides.
