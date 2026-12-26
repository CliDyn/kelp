# MITgcm: time stamps

> **Covers:** MITgcm diagnostics average vs snapshot timestamps, `data.time_averaging` and `time_stamp`/`time_window`, means stamped at the centre (ECCO), thinned means, the record distance of sea ice, files without a calendar, `xmitgcm` iteration numbers, steady flow and single-record runs, and multi-file epochs.
> **Index of the guide:** [mitgcm.md](../mitgcm.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/readers/mitgcm/reader.py:MitgcmReader`, `src/kelp/readers/mitgcm/_declare.py`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

## 3. Time stamps

- **Diagnostics averages vs. snapshots.** MITgcm stamps `pkg/diagnostics` time
  averages at the **end** of the averaging interval, without writing time
  bounds. When `data.time_averaging` is omitted, `mesh.type: mitgcm` defaults
  to `mean` (shifting every timestamp back by half an interval to the window
  midpoint) and emits a warning stating that averages are stamped at the end of
  the interval and advising `data.time_averaging: instant` for state files and
  snapshots. Always set `data.time_averaging` explicitly.
- **Stamp options.** `data.time_stamp`, `data.time_window`, and
  `data.time_offset` work as for every other reader ([configuration/data.md](../configuration/data.md) §5,
  [io_and_time/time_axis.md](../io_and_time/time_axis.md) §3). Use them in place of `data.time_averaging` for
  post-processed datasets stamped at the start or centre of calendar months or
  other intervals.
- **Means stamped at the centre (ECCO v4).** The files of ECCO v4r4 are written anew after the model run, with the stamp
  at the **centre** of the month or day and with time bounds. A run without `data.time_averaging` would shift them by half
  a window; it is refused when the time bounds show this. Give the two keys instead:

  ```yaml
  data:
    time_stamp: centre
    time_window: calendar_month     # daily means: calendar_day
  ```

  With `time_averaging: mean` set by hand the run goes on with a warning, and every record lies half a window early.
- **Thinned means.** `mean` takes the averaging length from the distance of the
  records. Where an archive keeps only some of the means, that is too long: with every
  8th 5-day mean the records are 40 d apart and `mean` places each of them 17.5 d
  too early, without a warning. Set the distance of the records as window and half
  the averaging length as negative offset instead:

  ```yaml
  data:
    time_stamp: instant
    time_window: 40 d       # the distance of the records
    time_offset: -60 h      # half of the 5-day averaging length
  ```

- **Sea ice from 5-day means.** `modules.sea_ice` and `modules.iceberg` run on the 5-day
  means of many archives with a warning, and the ice then drifts too slowly
  ([sea_ice/pure.md](../sea_ice/pure.md) §3). For icebergs `ice_max_interval_d: 5`
  silences the warning.
- **Files without a calendar.** Time axes with bare units (`s`, `seconds`) and
  no reference date remain numeric seconds on the run clock.
- **Iteration numbers from `xmitgcm`.** Opening raw MITgcm output in `xmitgcm`
  without `delta_t` writes the model iteration numbers as `time`. When `time`
  is numeric and equals the file's `iter` variable (for two or more records),
  the reader emits a `RuntimeWarning` telling you to reopen the run with
  `delta_t` and rewrite the files.
- **Start of a run.** Under `mean` a run from `start_time_idx: 0` begins at the
  centre of the first window, half an interval before the first stamp, and can go
  on to the centre of the last window.
- **One record, or a run longer than the files.** Under
  `time.on_exhausted: stop` (the default) a run ends with the forcing, so a file
  with a single record gives no trajectory. To track in a steady flow, or to
  repeat the records, set `time.on_exhausted: cycle` and `numerics.dt`. With one record the `Run:` line
  then ends with `the only record is held for the whole run`. A backward
  run starts from a late record: with `start_time_idx: 0` nothing lies before it.
- **Multi-file epochs.** Each file of a glob or list is decoded with its own
  epoch and calendar before concatenation; the joined timestamps of every
  variable must strictly increase and must match U's timestamps record for
  record.
