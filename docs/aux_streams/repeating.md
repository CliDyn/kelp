# Streams that repeat with the ocean (`time.on_exhausted: cycle`)

> **Covers:** auxiliary streams (`data.aux_streams`) in a run with `time.on_exhausted: cycle`: the
> period, the records used, the seam, refusals, what `kelp info` prints.
> **Index:** [aux_streams.md](../aux_streams.md).
> **Code:** `src/kelp/engine/streams.py:cycle_pass`, `src/kelp/engine/streams.py:repeat_axis`.

Under `cycle` the forcing repeats: the run's own records and, with the same period, every
stream. Wind, ice, waves and light so keep their phase with the ocean however long the run is.
There is no key for it. The period is that of the run's records
([io_and_time/time_axis.md](../io_and_time/time_axis.md) §3, "The period of a cycled forcing").

- **The records used** are those of one period. They begin at the first record time of the
  ocean, or at the nearest time from which the file holds a whole period. A wind file of the
  calendar year 2010 under daily-mean currents (the first at 1 January 12:00) is used from
  1 January 00:00, and its first morning serves the end of the pass. Records of a longer file
  outside the period are not read.
- **Between two passes** the stream is interpolated linearly from the last record used to the
  first, as the ocean is.
- **Refused before any output**, in the run and in `kelp info`: fewer than two records of the
  stream in the period; a stream shorter than the period (from its last record to the first of
  the next pass more than 1.5 of its longest interval); a stream that holds a period only
  further from the first ocean record than the longest record interval of the two, such as the
  wind of another year; an ocean of one record, which has no period.
- **Checked over the whole pass**, whatever part of it the run reads: the regular stamps of
  `time_averaging: mean` and the record intervals
  ([aux_streams.md](../aux_streams.md) §4). The interval between two passes counts
  as one of the record intervals.
- **Monthly means of the ocean:** give `data.time_stamp` and `data.time_window: calendar_month`.
  The period is then the sum of the months. Under `time_averaging: mean` the period is taken from the
  distances between the records and is not exact: 363 days for the twelve means of 2005 stamped at the ends of
  the months. A stream of the full year then repeats with that period.
- **The dates of the run go on.** A repeated year of 365 days moves by one day against the
  calendar with every 29 February. Solar time (`dvm` with `rule: solar_switch`) follows the
  dates, a stream follows the ocean.

A stream with a period of its own, such as one climatological year of wind under ten years of
ocean, is not possible: write it out over the years of the ocean.

## What `kelp info` prints

Under `time.on_exhausted: cycle` the `clock:` line counts and names the records of
the period, and both lines give the period. Here a file of 3-hourly wind of the one year 2010 under daily means
of the ocean at 12:00:

```text
    clock:     time_averaging: instant; 2920 records, 2010-01-01T00:00:00 .. 2010-12-31T21:00:00, 10800 s, repeats every 365 days (31536000 s)
    coverage:  covered: the run samples it at 2010-01-01T12:00:00 .. 2209-11-13T12:00:00; repeats every 365 days (31536000 s), the records 2010-01-01T00:00:00 .. 2010-12-31T21:00:00
```

From a file that is longer than the period the line says `2920 of 8760 records`; which of them are used stands in
the section above.

The attribute `aux_stream_<name>_time` of the output names the same records and the period. It does not
depend on the length of the run, so resumed runs and shards agree.
