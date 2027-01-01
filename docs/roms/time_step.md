# ROMS and CROCO: time step, records, cost

> **Covers:** the choice of `numerics.dt` with measured errors, why hourly records and not daily means, time and memory of a run.
> **Index of the guide:** [roms.md](../roms.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/numerics/side_velocity.py:side_step_3d`, `src/kelp/side_checks.py:long_step_text`, `examples/config_roms.yaml`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

## 5. Time step and records

### Which step

**Take a step in which a particle moves about a tenth of a cell at the strong speeds of the run.**

`dt = 0.1 * size of a cell / strong speed`

| Cells | Step |
|---|---|
| 200 m, 99 % of the speeds below 0.4 m/s (Hood Canal) | 60 s |
| 7 km (a second shelf model) | 300 s |

**KELP warns when the step is far too long.** `kelp info` and `kelp run` look at the first record. When particles cross more than one whole cell in a step in more than 1 % of the cells (every layer counted), a warning
gives the number of these cells, the largest number of cells crossed, and a step that keeps 99 % of the cells at a tenth to a third ([running.md](../running.md)). It changes nothing in the run.
In Hood Canal it comes at 900 s with each of the 24 hourly records as the first one (1.1 to 24 % of the cells, up to 4.2 cells in a step); for the strongest tide it names 33 to 110 s. **It is silent at 300 s**, where up to 0.4 % of the cells are crossed whole,
and at 120 and 60 s, where none is. So no warning does not mean a good step: take the rule above. A run that starts at slack water sees weak currents.

The table shows the distance to tracks of an independent program ([validation.md](validation.md) §10) for 2000 particles in Hood Canal over 23 hours, before a particle met the coast or very thin layers:

| Step | median | 90 % | 99 % |
|---|---|---|---|
| 900 s | 24 m | 0.88 km | 4.9 km |
| 300 s | 9 m | 0.48 km | 3.5 km |
| 120 s | 4 m | 0.24 km | 2.5 km |
| **60 s** | **2 m** | **0.15 km** | **2.1 km** |
| 30 s | 0.9 m | 0.08 km | 1.4 km |
| 15 s | 0.4 m | 0.05 km | 1.0 km |

Half the step gives half the error in the median, with RK4 too, because the speed jumps from cell to cell. The 99 % are large at any step: neighbouring particles are pulled apart by the
flow itself. Seeds moved by 1 m end up to 1.1 km apart (99 %) with an exact calculation.

With 900 s, 4 of the 2000 particles ended on land or below the bed (measured with KELP 1.6), with 300 s one, with 120 s and less none.

### Hourly history files, not daily means

**Where tides are strong, track with hourly history files.** A daily mean has lost the tide, and the tide carries particles. The cost was measured in Hood Canal:
tracks of the independent program over 23 hours, with the mean of the day against the hourly records.

| median | 90 % | 99 % |
|---|---|---|
| 1.2 km | 5.4 km | 11 km |

The median way of a particle in that time is 1.5 km. **A single daily mean that is held for the whole run (`time.on_exhausted: cycle`) has no tide at all.** The run then ends without a warning; only
the line `Run:` says `the only record is held for the whole run`. Larvae released 1 m above the bed lay 1.6 km (median) from their places with the hourly records after 23 hours, more than their own net way. Set `numerics.temporal_interp: true` with hourly files, else the tide moves in steps.

A second error of means is smaller. The mean speed times the mean thickness of a layer is not the mean transport. In water shallower than 30 m the difference is about 7 % of the
transport (median). `Huon` and `Hvom` of average files are not read. They would remove this second error only.

If you have only daily means, use them for the slow drift away from strong tides, and say so in the result.

### Cost

Measured with 2 threads on a shared machine, 2000 particles, 9197 cells in the water and 30 layers, without mixing:

| | |
|---|---|
| one step | 7 ms |
| reading one record | 0.10 s |
| the whole run, 1380 steps | 77 s, of it about 27 s to make and close the output store |
| memory | 1.05 GiB; 1.5 GiB with `temp` and `salt` |

Vertical mixing with `AKs` made a run of 5000 particles about a fifth longer (30 s in place of 25 s, output in one NetCDF file) and took 0.25 GiB more.
Shorter steps are cheap on such a grid. Two records are blended in time only where a particle reads them, so on a large grid the step grows with the number of particles rather than with the size of the grid ([performance.md](../performance.md) §1).
