# Release over time and maximum age

Delayed/staggered release (one place, many times → a pulsed source): set
`time.n_pulses` (>1) + `time.pulse_interval` (seconds) to re-release the whole
seed set as timed pulses, and/or give each seed an individual birth time via an
optional 4th `inicloud` column `release_sec` (offset in seconds from the run
start). The two add up; `n_pulses=1` + no column = off (byte-identical). Frozen
particles are written as NaN with status `not_released` until they activate.
Size the window: `n_steps · dt` must cover the LAST release time plus the drift
you want after it, or late pulses never activate (the run warns).

**Release dates** (`time.release_dates: [ISO, ...]`): one pulse of the whole seed
set per calendar instant, in place of a fixed interval. Quote the dates
(`"2005-03-01T12:00"`); unquoted YAML dates are read too. `n_pulses` becomes the
number of dates, so leave `n_pulses` and `pulse_interval` unset: the config refuses
`release_dates` next to `n_pulses > 1`, next to any `pulse_interval` other than 0,
and next to `num_runs > 1`. Each date is an instant on the dataset's own calendar
(`noleap`, `360_day`, ...; a time axis without a calendar epoch is refused), strictly
ordered along the run direction (decreasing in a backward run), inside the run window
(steps `0 .. n_steps − 1`), and a whole number of steps of `dt` from the run start
`T_g0`. `T_g0` is the `start_date` instant with `temporal_interp: true`, else the time
of the start record, which under `time_averaging: mean` is the window centre: daily
means start at 12:00, so midnight dates are refused at `dt` = 1 d. A date off the
step grid is refused before any output, and the message names the two nearest valid
instants. The 4th seed column still adds its offset to every pulse. The dates are
stamped as the output attribute `release_dates`.

**Maximum age** (`time.max_age_days`, default `null` = off): each particle stops
moving `max_age_days` after its OWN release and gets status 5 `expired`, which no
later step undoes. The value must be a whole number of steps of `dt` (at least one),
else the run is refused with the two nearest valid values. A particle moves exactly
`N = max_age_days · 86400 / dt` steps and is still alive at age `N` (a record at
that age shows it alive); the first later record shows status 5 at the final
position with NaN velocities and samples, and every record after that has NaN
positions. A beached particle expires too when
`beaching.resuspension` is not `never`, and a `LANDFAST` particle of
`modules.sea_ice` always expires, and so do a
grounded iceberg and a settled grain in a run with `buoyancy.resuspend`; a particle that left the domain stays
`outside`. A recommendation, not a rule: use the key when a long pulsed release
needs only a fixed follow-up per pulse (e.g. 365 d per pulse over a decade), since
expired particles leave the integration kernels; they still hold memory and output
rows, so the key does not shrink a run's memory. A resume needs the same
`max_age_days` and `dt` as the run that wrote the restart; any other value, or the
key added or removed, is refused. A pulsed release (`n_pulses > 1`, or more than one
release date) is refused with any shard header or `data.particle_offset`, offset 0
included: run it unsharded. `kelp info config.yaml` prints the resolved maximum age
in days and steps and the pulse table (release step and last step of motion per
pulse), and refuses an off-grid date or age the same way the run does: check it
before launching. Rules: `docs/configuration.md` (`max_age_days`, `release_dates`).

## Length of the run

- **Pulsed release window — computed and ASSERTED, never eyeballed:**
  `n_steps = ((n_pulses − 1) · pulse_interval + drift_after_the_LAST_pulse) / dt`.
  `drift_after_the_LAST_pulse` = the tracking length of ONE realisation ("30 days
  per realisation" → 30 d), NOT the run length minus the release span. Worked:
  10 pulses / 3600 s / 30 d / dt 600 → last pulse at step 54, 4,320 steps of
  drift after it, `n_steps = 4,374` (4,320 alone is one realisation's drift,
  not the run). Paste into `validate.py` (`DRIFT_S = 30 * 86400`; `FILE_DT` = the
  record spacing in s; `START_IDX` = `c.time.start_time_idx`, or the record a
  `start_date` resolves to):
  ```python
  import math
  exp = ((c.time.n_pulses - 1) * c.time.pulse_interval + DRIFT_S) / c.numerics.dt
  assert c.time.n_steps == int(exp), (c.time.n_steps, exp)
  # forcing spans it: n_steps counts dt-steps, not records
  need = (math.ceil(c.time.n_steps * c.numerics.dt / FILE_DT) + 1   # interpolated: the span + the closing bracket record
          if c.numerics.temporal_interp else c.time.n_steps)        # discrete: one record per step
  if c.mode.time_dir > 0:
      assert n_file_records >= START_IDX + need, (n_file_records, START_IDX, need)
  else:                                     # backward: the records BEFORE the start
      assert START_IDX + 1 >= need, (START_IDX, need)
  ```
  With `time.release_dates` the last pulse starts at the last date: replace
  `(c.time.n_pulses - 1) * c.time.pulse_interval` by the seconds from the run start
  to the last date (`kelp info` prints its release step `k_last`; then
  `exp = k_last + DRIFT_S / c.numerics.dt`). With `time.max_age_days` set
  `DRIFT_S = c.time.max_age_days * 86400`: every particle moves exactly that long,
  so steps beyond the last release plus the maximum age move no particle.
