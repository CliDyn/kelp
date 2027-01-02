# The time axis

> **Covers:** what time a record stands for (means, snapshots, stamp options), the simulation step against the record interval, the start date, and what happens after the last record.
> **Index of the guide:** [io_and_time.md](../io_and_time.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/readers/__init__.py:extract_time_info`, `src/kelp/readers/__init__.py:_shift_to_midpoints`, `src/kelp/readers/__init__.py:time_axis_epoch`, `src/kelp/readers/__init__.py:apply_time_options`, `src/kelp/readers/__init__.py:exact_cycle`, `src/kelp/readers/fesom14/_timeaxis.py:resolve_axis`, `src/kelp/readers/fesom14/_timeaxis.py:resolve_stamps`.

## §3 The time axis

Reading the data is only half the job; the tracker also has to know *what time*
each snapshot represents, so it can advance particles by the right amount and
stamp the output with real timestamps.

### Interpreting the time coordinate

`extract_time_info(ds)` turns the dataset's time coordinate into two things: an
array of times in **seconds since the first record**, and a single regular
spacing `file_dt` (the seconds between consecutive records). It understands the
common ways a model stores time — calendar dates (`datetime64`), climate-model
calendars (`cftime` objects), and plain numbers carrying a `units` attribute:
a CF epoch (`hours since 2001-01-01`, with its `calendar`) goes through
xarray's CF decoder, a bare unit (`h`, `hours`, `d`, `min`, `s`, `ms`, `us`, …)
is scaled by an exact token table, and an unknown unit is not guessed. A
numeric axis with **no** `units` attribute at all is read as seconds (except
the bare integer index below) — set `numerics.file_dt` or add units when it is
not.

Two guards keep it honest. A coordinate that is just an auto-generated integer
index (0, 1, 2, …) **without time units** is rejected as *not real time* — it
carries no physical duration, so the tracker refuses to invent one (an integer
axis whose `units` say `hours since …` is a real axis). And `file_dt` is only
returned when the spacing between records is regular to within a small tolerance
(about 0.1%); irregular spacing yields `file_dt = None`, signalling that no single
file step exists. `cftime` axes are differenced in their own calendar (noleap,
360_day, …), and `datetime64` keeps sub-second steps.

Dates written as numbers (`units: day as %Y%m%d.%f`, where 20100201.5 is noon of 1 February 2010),
which `cdo -a` writes, are no time since a date. They are refused, in the files of the currents and in
those of an auxiliary stream; `cdo -r copy in.nc out.nc` converts them. The ICON reader reads the
form with days itself ([icon.md](../icon.md)).

When `temporal_interp` is requested and no physical axis can be decoded (and no
`numerics.file_dt` declares the interval), the run stops before the output is
created.

### The simulation step versus the file step

There are two distinct time steps, and keeping them apart matters:

- **`file_dt`** is the spacing of the input data — how far apart the snapshots
  on disk are.
- **`dt`** is the simulation step — how far the integrator advances particles in
  one move. When `dt` is left unset in the config it is auto-detected from
  `file_dt`.

In **discrete mode** the two are the same: one file snapshot per simulation step.
In **temporal-interpolation mode** `dt` may be *smaller* than `file_dt`, and the
tracker blends adjacent snapshots to produce a velocity at each sub-step time.
That blending — and the accuracy caveat that comes with linear interpolation
between snapshots — is the subject of [time_integration.md](../time_integration.md). In discrete mode a
`dt` unlike the file step, or irregular record times, are refused at startup
(`readers._check_discrete_dt`); in a pure sea-ice run (`modules.sea_ice`),
that whole-axis check is replaced by a cumulative grid check over only the
records the run traverses (`engine/primary_ice.py:check_discrete_clock`:
`|t_rec[start + g·dir] − (t_rec[start] + g·dir·|dt|)| <= max(0.1 s,
1e-3·|dt|)` for `g = 0 … n_steps`, so a gap outside the run's window is
accepted while small cumulative drift is refused; a resumed run is checked on
the start record and the boundaries of the uncut run; see `sea_ice/pure.md` §3).
In temporal-interpolation mode RK2, RK4 and RK45 refuse a `dt` that does not
put every record the run reaches on the step grid (`readers._check_step_grid`,
shared with `kelp info` via `readers.refuse_step_grid_starts`), and a step that
reaches a snapshot to within `1e-5·dt`, the roundoff of the run clock, ends
exactly on it and sets the clock to it ([time_integration.md](../time_integration.md)).

### Time-averaged output and the midpoint shift

(Not for `mesh.type: fesom14`, whose reader resolves each record's time itself,
and not for a run with the stamp options `data.time_stamp` / `data.time_window`,
which resolve them for every other reader — the next two subsections.)

Some models write **time-averaged** output: each record is the mean over an
averaging window (a day, a month), and the file stamps that record with the time
at the *end* of the window. But the velocity that average best represents is the
one at the *middle* of the window. So when `data.time_averaging` is set to
`"mean"`, `_shift_to_midpoints` moves every timestamp back to the midpoint of its
window — record `i` is re-timed to halfway between records `i-1` and `i`, and the
very first record is extrapolated back by half the first interval. Where the files declare the length of
the window (Oceananigans), every record moves back by half of it instead, a single one too. Setting
`time_averaging` to `"instant"` (snapshots that already represent a single
instant) skips the shift. If the key is left unset, the tracker warns and guesses
a sensible default for the model family; `lonlat_centre` guesses nothing and requires
`data.time_stamp` and `data.time_window`. In files of averages of Oceananigans the
first record, a snapshot of the start, is left out ([oceananigans.md](../oceananigans.md) §5).
ROMS, CROCO and MOM6 stamp an average at the centre of its window. The averages of ROMS and CROCO take `"instant"`, like their history files
([roms/files.md](../roms/files.md) §2); those of MOM6 take `data.time_stamp: centre` with `data.time_window` ([mom6.md](../mom6.md) §5). ICON-O stamps an average at the end of its window (`"mean"`), but its files
published for CMIP6 are stamped at the centre ([icon.md](../icon.md) §5). The config keys are in
[configuration/time.md](../configuration/time.md) §6.

The shift moves the time *values*, not the origin they are measured from: the
times stay seconds since the first **raw** record, so the first window centre is
a negative number (half an interval before that record). The trajectory output
uses the same origin as its epoch ([§5.2](output.md)), so its dates are the window centres.

### Readers that resolve what each record represents (FESOM 1.4)

The FESOM 1.4 reader does not hand on the stamps as written. For every variable
it decodes each file with that file's own epoch and calendar (the published
CMIP6 files start a new epoch every decade; raw output starts one per job
segment) and resolves, once, the instant each record represents: the **centre of
its averaging window** for a time mean, the stamp itself for a snapshot. The
window comes from exactly one source, in this order:

1. **Explicit options**, `data.time_stamp` (where the stamp sits in its window:
   `start`, `centre`, `end`; or `instant` for snapshots) together with
   `data.time_window` (`calendar_month`, `calendar_year`, `calendar_day` or a
   fixed duration). They decide for every file; when a file also has time
   bounds or an output schedule, a warning names what was overridden and the
   first record where the two disagree.
2. The files' **time bounds** (found through `time.attrs["bounds"]`), as in the
   published CMIP6 files: a January record bounded by 0 and 31 days represents
   day 15.5, 12:00 on the 16th.
3. The raw writer's **`output_schedule`** attribute
   (`unit: <y|m|d|s> first: <n> rate: <n>`): its stamps are the window ends in
   seconds since the job's start date; the reader enumerates the output events
   the schedule implies and requires the stamps to be exactly those.
4. Otherwise the run is refused, naming the options.

An optional `data.time_offset` is added to the raw stamps (and bounds and
epochs) before any of this — for raw output of a job that started at a time of
day other than 00:00, whose stamps all sit early by that time of day. A window
is never estimated from the spacing of neighbouring stamps, and every record the
source says must exist has to be there: a gap refuses the run (without `data.fill_gaps: true`). All variables of
a run must resolve to the same records (instants and windows), except a vertical
diffusivity (`numerics.diffusion.var_az`), whose records are blended linearly in
time onto u's instants (and held at the nearest record outside them;
[diffusion.md](../diffusion.md) §7).

The resolved instants become the dataset's time coordinate, and nothing
downstream moves them again: `run_tracking` gives no `time_averaging` warning
and applies no midpoint shift, a set `data.time_averaging` is refused (it would
shift the axis a second time), and the output's `time_averaging` attribute reads
`"resolved_by_reader"`. Daily means therefore sit at 12:00 — a discrete run
starts at a record (12:00), and a `start_date` at 00:00 needs temporal
interpolation — and monthly means, a calendar month apart, need
`temporal_interp: true` (discrete mode refuses irregular spacing). The run
summary and `kelp info` print one line saying what resolved the times and the
first and last instant.

### Record times from the stamp options (every other reader)

The other readers hand on the stamps as the files carry them, and
`time_averaging: mean` assumes that each stamp is the end of its averaging
window. Output stamped elsewhere — a store written from GRIB with the reference
time stamps the START of the window ([healpix.md](../healpix.md) §2) — is placed one full
window early under `mean` and half a window early under `instant`, and nothing
fails. For such output set `data.time_stamp` and `data.time_window` in place of
`time_averaging`, and `data.time_offset` when the stamps sit early or late by a
fixed amount. `readers.apply_time_options(ds, config.data, mesh_type)` then
resolves the time coordinate of the opened dataset — one axis, with every file
already joined (yearly files concatenated, the HEALPix `ncinput_eta` store
and separate stores merged) — once, in this order: the offset is added to every stamp; the stamp and
the window give each record's window (`start`: the window begins at the stamp,
`end`: it ends there, `centre`: it is centred on it); the record's time is the
centre of its window for a mean, the shifted stamp for `instant`. The arithmetic
and the refusals are those of the FESOM 1.4 reader's options
(`readers/fesom14/_timeaxis.py:resolve_stamps`). Calendar windows are computed
exactly in the calendar of the axis (a `datetime64` axis in
`proleptic_gregorian`, a cftime axis in its own), so monthly means stamped on
the first of the month at 00:00 with `start` / `calendar_month` sit at
16 January 12:00, 15 February 00:00 (12:00 in a leap year), and so on. With a
calendar window a stamp off its boundary (for `centre`, off the centre) is
refused, as are gaps between windows (without `data.fill_gaps: true`, below), overlapping or duplicate records and a
broken snapshot cadence; the messages name the configured data paths in place of
a file and a variable. The resolved axis keeps its form — cftime stays cftime
in its calendar, `datetime64` stays `datetime64` (in nanoseconds while every
instant fits that range, else in microseconds) — with the axis's attributes
and its `calendar` encoding, so the output's time units and calendar are those
of the input.

`_open_run_dataset` applies the options right after `open_dataset`, so
`run_tracking` and `kelp info` resolve the same axis, and resolve it once (a
second application would shift it again). `_time_option_kwargs` checks the rules
before the mesh or any data is read: `time_stamp` and `time_window` come
together; `data.time_averaging` next to any of the keys is refused, with a
message saying to remove it; `time_offset` alone is refused, since these readers
have no time bounds or output schedule for it to act on; and
`time.on_exhausted: cycle` with snapshots (`time_stamp: instant`) on a
`calendar_month` or `calendar_year` cadence is refused — for every mesh type,
`fesom14` included (`_time_option_kwargs` checks this rule for that reader too):
a snapshot carries no averaging window, and calendar months and years differ in
length, so the period after which such records repeat is not known. Means over
calendar months or years do cycle, with the sum of their averaging windows as
the period (365 days for twelve monthly means, not 364.5; see "The period of a
cycled forcing" below), and fixed-duration and `calendar_day` windows are of
equal length and cycle exactly. A dataset without a `time` dimension, or whose
axis carries no calendar dates, is refused when it is opened.

From there on the run treats the axis as it treats that of the FESOM 1.4
reader: no `time_averaging` warning, no midpoint shift, the output's
`time_averaging` attribute reads `"resolved_from_options"` ([§5.8](output_details.md)), a
`start_date` is matched against the resolved instants (a daily mean stamped
D 00:00 with `start` sits at D 12:00, so a discrete-mode start names 12:00),
monthly means need `temporal_interp: true`, and the run summary prints one line
`Record times: resolved from data.time_stamp=…, data.time_window=…[,
data.time_offset=…]; first …, last …`, which `kelp info` prints too. A caller
that opens a dataset with `reader.open_dataset` and passes it to
`run_single_realization` or `track_particles` directly gets the raw stamps, and
calls `apply_time_options` on it once before.

### Missing records

A record is missing where two neighbours lie more than 1.5 times the usual interval of the series apart (the median; months
and years of unequal length stay below that). An even series of records far apart has no gap. The rule holds for the
currents, for each stream of `data.aux_streams` and for `data.eddy_velocity`.

| | `data.fill_gaps: false` (default) | `data.fill_gaps: true` |
|---|---|---|
| `time_averaging: instant`, or `time_stamp` + `time_window` | refused before any output, by `kelp info` too | one warning; interpolation in time across the gap |
| `time_averaging: mean` | refused | refused: the window of the record behind the gap begins at the stamp that is missing. Set `time_stamp: end` and `time_window` in its place |

For the currents and the streams only the records count that the run reads, over all its realizations: a run that ends before the gap or starts
behind it goes on without a word. Under `time.on_exhausted: cycle` a run that passes the end of the records counts as one that reads all of them, and the time
between two passes is the usual interval, also when the gap lies before the last record. `kelp info` without a number of steps
cannot know what is read and gives a warning. With windows that are declared
(`time_stamp` + `time_window`) or resolved by the reader (`fesom14`) the whole series is checked when it is opened, by the windows
themselves. Of the eddy-induced velocity the records beside those of the currents count.

A series whose interval changes for good (daily files, then monthly ones) is treated in the same way: give each part to a run of its own.

The gap is filled as the time between any two records is: by a straight line, or by the curve of
`numerics.temporal_reconstruction: pchip`. What lies there is then a guess: over a gap of some days the eddies of both records fade into each other.
A run of pure sea ice (`modules.sea_ice`, mode `pure`) needs even records and refuses a gap with the key too. The key is not written to the output or to a restart file; the warning is in the log of the run. Nothing repairs files:
add the missing record when it exists.

### Starting from a calendar date

Instead of a numeric index into the file, a run can name an ISO **`start_date`**
(for example `2020-01-15T00:00`). `_resolve_start_date` matches that date against
the **raw** file timestamps — the original on-disk times, *not* the
midpoint-shifted ones — and returns the corresponding file index. If the
requested date falls exactly on a snapshot, the run starts there. (For
`fesom14` and with the stamp options the file timestamps are the resolved
instants of the two previous subsections, so a `start_date` is matched against
the window centres.) If it falls
*between* two snapshots, that only works with temporal interpolation enabled
(so the tracker can construct a velocity at the in-between instant); otherwise it
raises with an explanatory message. With temporal interpolation the run clock
starts at the requested instant itself, exact stamp or not; under
`time_averaging: mean` the velocity at that instant is interpolated between the
window centres, and the last stamp — past the last window centre, with nothing
to interpolate towards — keeps the record start (with a warning). In discrete mode an exact stamp starts its
record, whose time under `mean` is the window centre. A date outside the file's time range is also
rejected. The date is built in the axis's own calendar — the ISO components are
read without Gregorian validation, so `2001-02-30` is a valid start on a
360-day axis — and an undecoded numeric CF axis is decoded with its `units` and
`calendar` first. The output's first record is labelled one step after the
start ([§5.2](output.md)): with temporal interpolation at `start_date + dt · time_dir`, in
discrete mode at the start record's time `+ dt · time_dir`.

### Running off the end of the data: stop or cycle

When the simulation wants a snapshot beyond the last one in the file,
`on_exhausted` decides what happens. `"stop"` (the default) ends the run at the
file boundary. `"cycle"` wraps around to the beginning, mapping the requested
index back into range with a modulo against the total number of records
(`% n_time_total`) — useful for driving a long integration from a short,
repeating sequence of snapshots (an idealised or climatological forcing). The
time written to the trajectory output does not wrap: it is the run's own clock,
so past the first forcing period its dates lie beyond the end of the forcing
([§5.2](output.md)). A run
can also be repeated as several independent **realizations** (`num_runs`), each
offset in time by `run_interval`; these are mainly relevant to stochastic
diffusion and are described in [configuration/time.md](../configuration/time.md) §6.

**The period of a cycled forcing.** A cycled forcing repeats after one period,
and the interval from the last record to the first record of the next pass —
the seam — is one more bracket of the temporal interpolation. Two rules decide
the period, by what is known about the records:

- **Averaging windows known and of unequal length** — means over calendar months
  or years, whose windows come from the stamp options (`data.time_stamp`
  `start`, `centre` or `end` with `data.time_window: calendar_month` or
  `calendar_year`) or from the FESOM 1.4 reader (the files' time bounds, the raw
  output schedule, or the same options). The period is the sum of the windows,
  and the seam is the period minus the span from the first to the last record.
  Twelve monthly means of a common year repeat after 365 days (366 in a leap
  year), and the seam from the December centre to the January centre of the
  next pass is 31 days.
- **Everything else**: the period is the span
  from the first to the last record plus the last interval, and the seam is
  that last interval. This is exact for equally spaced records — means over
  windows of equal length (daily, a fixed duration) and snapshots at a fixed
  cadence. A single record repeats with period `dt`.

With a record missing (`data.fill_gaps: true`) the period runs from the start of the first window to the end of the last one,
gaps included; without known windows the usual interval stands in for a last interval that holds a gap.

The windows travel with the dataset as the coordinate `kelp_time_windows`
(dimensions `time` and `kelp_time_window_edge`: the start and end of each
record's window), which `readers.apply_time_options` and the FESOM 1.4 reader
attach for means and leave out for snapshots. `readers.exact_cycle` reads it
and selects the first rule only when the window lengths of the records the run
uses differ by more than 1 ms or the windows leave a gap. Records whose windows are not known — set with
`data.time_averaging` — take the second rule; when they are irregularly spaced (for
example monthly means under `time_averaging: mean`), the run warns once that the
period is exact only for equally spaced records and that `data.time_stamp` with
`data.time_window` gives the sum of the windows. Discrete mode
(`temporal_interp: false`) reads one record per step of `dt` and cannot follow
a seam unlike the record spacing: a cycle on windows of unequal length is
refused there before any output exists, with a message naming
`numerics.temporal_interp: true`. Snapshots on a calendar-month or
calendar-year cadence carry no window and cannot be cycled at all (refused as
described in the stamp-option rules above). With PCHIP in time
(`numerics.temporal_reconstruction: pchip`) the seam bracket falls back to the
linear blend, as the first and last brackets do. The output attribute
`forcing_cycle_period` records the period used ([§5.2](output.md)). A caller who passes a
dataset to `run_single_realization` or `track_particles` directly gets the sum
of the windows only from a dataset resolved by `apply_time_options` or opened
by the FESOM 1.4 reader; any other dataset, and an axis built from
`numerics.file_dt` without record times, takes the second rule.

A cycled run on means starts within the record times: a `start_date` before
the first record's centre (1 January 00:00 for monthly means, whose first
record sits at 16 January 12:00) or after the last one (16 December 12:00) is
refused as a date outside the record times. Start between the first and the
last centre; the run then crosses the seam into the next pass on its own.
