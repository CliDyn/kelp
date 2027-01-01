# Which record of the eddy-induced velocity is used when

> **Covers:** the time keys of `data.eddy_velocity`: what the stamps mean, how records are joined in time, which time they must
> cover, windows of unequal length.
> **Index of the guide:** [eddy_velocity.md](../eddy_velocity.md).
> **Code:** `src/kelp/readers/_eddy.py:record_positions`, `src/kelp/readers/_eddy.py:covered_span`, `src/kelp/readers/_eddy.py:refuse_outside_eddy_records`,
> `src/kelp/engine/streams.py:check_mean_stamps`.

**Do first:** print the stamps with `ncdump -t -v time <file>` (without `ncdump`:
`python -c "import xarray as xr; print(xr.open_dataset('<file>').time.values)"`) and compare them with the windows of the means. Take
the keys from the table in §1, run `kelp info`, and compare the two dates in the line `Eddy velocity:` with the
middles of the first and the last window.

## 1. What the stamps mean

The eddy records have time keys of their own. Those of the currents (`data.time_averaging`, `data.time_stamp`) do not
act on them.

| Stamps of the files | Keys in the block |
|---|---|
| means, stamped at the end of the window or one model step before it: yearly means at 31 December 23:20 or 1 January 00:00 | none: `time_averaging: mean` is the default |
| means, stamped at the middle of the window: yearly means in July | `time_stamp: centre` and `time_window: calendar_year` (monthly means: `calendar_month`) |
| means of calendar months or years, exactly at the end of the window | `time_stamp: end` and `time_window: calendar_month` or `calendar_year`; exact to the hour (§4) |
| values of one instant | `time_averaging: instant` |

**Newer versions of FESOM2 stamp the middle of the window** and write the window itself into the variable
`time_bounds`; older ones stamp the end. When the default meets such files, the run and `kelp info` go on with a
warning (`the time bounds of the files put it at the CENTRE`), and every record lies half a window too early: set the
two keys it names. Files without `time_bounds` give no warning. For yearly means of such a run:

```yaml
data:
  time_stamp: centre              # the currents, here daily means: stamped at the middle as well
  time_window: calendar_day       # these two keys take the place of time_averaging
  eddy_velocity:
    path: eddy
    axes: fesom2
    time_stamp: centre            # the eddy records
    time_window: calendar_year
```

The keys of the currents and those of the block are set apart from each other: check both. Yearly means of 2009 to 2011 must give `2009-07-02 .. 2011-07-02` in the line
`Eddy velocity:`. With the wrong keys the line says `2009-01-01 .. 2011-01-01`.

## 2. Between the records

Each record of the current gets the eddy part at its own time: on a straight line between the middles of the two
windows around it. Before the first middle and after the last one the first and the last record stay constant. The
interval of the eddy records does not have to fit that of the currents.

With yearly means the seasons are missing, and nothing brings them back.

**One record alone is constant for the whole run.** KELP does not compare its date with the run. So one file with the
mean of many years can be used, and so can one of the wrong year, without a warning. The line `Eddy velocity:` shows
the date of the record (`one record 2015-12-31, constant`): its stamp with `time_averaging`, the middle of its window
with `time_stamp` and `time_window`. Compare it with the years of the run.

With `time.on_exhausted: cycle` the eddy part repeats together with the currents: it belongs to the record of the
current, not to the date of the run.

## 3. The time the records must cover

Every record of the current that the run reaches, from its start to its end, must lie in the time the eddy records stand for: with means from the
start of the first window to the end of the last. The start of the first window is not in the files, so KELP takes the
length of the second window and allows up to 4 days more. With values of one instant the time goes from the first to
the last stamp. With `cycle` all records of the currents must lie in it. Without `cycle` the run itself may leave this time by less than one
interval of the currents; the end record of the eddy part holds there.

A run outside is refused before any output:

```
data.eddy_velocity: its 2 records cover 2006-12-31 00:00:00 to 2009-01-01 00:00:00 (time_averaging: mean), but the run reads
the current of 2010-01-01 12:00:00; valid: a run inside that time, files of the eddy-induced velocity for the whole run, or one
record alone, which stays constant
```

Give the files of the missing years, or shorten the run. When the model run has no such files for these years, a mean
over the years there are, in one record, is a choice to make with the owner of the experiment and to name in the
result.

A year or a month missing between the records is refused too, with the two stamps around the gap. With `time_stamp` and
`time_window` in place of `time_averaging: mean`, `data.fill_gaps: true` draws a straight line in time across it.

## 4. Windows of unequal length

**Months and years** have unequal lengths, and both forms of the keys take them. With `time_averaging: mean` the
middle is taken between two stamps, which puts the mean of January on 18 instead of 16 January. The other form is
exact:

```yaml
data:
  eddy_velocity:
    path: output/bolus_*.nc       # monthly means, stamped at the end of the month
    axes: fesom2
    time_stamp: end
    time_window: calendar_month
```

The stamps must then lie exactly on the boundary. Yearly means stamped at 31 December 23:20, one step of 40 minutes
before the end, need `data.eddy_velocity.time_offset: "+40 min"` as well.

**Five-day means** (or any window of a fixed number of days) fit a year of 365 days, but not one of 366. One window is
then shorter or longer than the others: 1 day when it is cut at the end of the year, 6 days when it runs on to 5
January. Such files are refused:

- with `time_averaging: mean`: `needs regular record stamps ... the interval between records 72 and 73
  (2008-12-31T00:00:00 .. 2009-01-01T00:00:00) is 1 day`;
- with `time_stamp: end` and `time_window: 5 d` as well: `records overlap`
  for the short window, `gap between` for the long one.

What helps:

1. **Name only the files of years without such a window**, when the run lies inside them. The start of 2009 is covered
   without the file of 2008:

   ```yaml
   data:
     eddy_velocity:
       path: ["output/bolus_?.fesom.2009.nc", "output/bolus_?.fesom.2010.nc"]   # with quotes, because of the ?
       axes: fesom2
   ```

2. **Average the records to months or years** with a tool of your own, weighted by the length of the windows, and
   stamp the end of the month or year. The eddy-induced velocity is needed for runs over years, so little is lost.
3. **Use `time_averaging: instant`.** It takes any stamps and puts each mean at its stamp, half a window (2.5 days)
   too late. The run must then start after the first stamp.
