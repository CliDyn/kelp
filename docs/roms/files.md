# ROMS and CROCO: which files, which keys

> **Covers:** the variables a run needs, the versions of the model and what was tried of each, the grid file, one or many files, time and dates, the keys of the reader.
> **Index of the guide:** [roms.md](../roms.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/readers/roms/_grid.py:load_grid`, `src/kelp/readers/roms/reader.py:RomsReader`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

## 2. Files

### What a run needs

Look at the header of one file (`ncdump -h FILE`). A history file of ROMS usually holds all of this.

| Variable | Meaning | 2-D run | 3-D run |
|---|---|---|---|
| `u`, `v` | speeds on the sides of the cells, along the axes of the grid | yes | yes, all layers |
| `zeta` | height of the sea surface, m | no | yes, in the same files and at the same times as `u` |
| `h`, `pm`, `pn` | depth at rest; one over the size of a cell | yes | yes |
| `lon_rho`, `lat_rho` (or `lon_psi`, `lat_psi`) | places of the points | yes | yes |
| `mask_rho` (`mask_u`, `mask_v` where present) | land and water; without it all is water and the layout line says so | wanted | wanted |
| `Cs_w`, `hc` | how the layers are spread over the depth | no | yes, as variables or global attributes |
| `s_w` (or `sc_w`) | the same; without it the layers are taken as even in `s` | no | wanted |
| `Vtransform` | which of the two formulas gives the layers | no | yes, or the key `mesh.vertical_transform` |

`Cs_r`, `s_rho`, `w` and `omega` are not needed.

**`u_eastward` and `v_northward` are refused.** They are means at the rho points. KELP needs the flow through the sides of the cells, so take `u` and `v`.

### Which versions of the model

| Output of | Read | Tried on |
|---|---|---|
| ROMS of Rutgers University (`myroms.org`) and set-ups built on it, such as LiveOcean | yes | real files of two models: Hood Canal with cells of 200 m, and a second shelf model with cells of 7 km |
| UCLA version of ROMS | yes; it writes no `Vtransform`, so set `mesh.vertical_transform: 2`; its clock has no date | **synthetic files only** |
| CROCO (`VertCoordType = "NEW"`) | yes; give the grid file as `mesh.meshpath`; the clock (`scrum_time`) may have no date | real files of two runs, both with layers of form 2: an idealised box with a flat bottom and no coast, and the Alboran Sea with cells of 500 m, a coast and a steep bottom |
| ROMS-AGRIF and older CROCO (`scrum_time`, `sc_w`) | yes; the clock has no date | **synthetic files only** |

If you run KELP on UCLA files, treat the first run as a test. Compare the depth of the cells and the sampled `temp` with the files,
and look at the tracks near the bottom.

### The keys

```yaml
mesh:
  type: roms
  meshpath: path/to/ocean_his_0002.nc   # a history, average or grid file of the run
  # vertical_transform: 2               # only for files without Vtransform
  # time_origin: "2024-01-01T00:00:00"  # only for a clock without a date
data:
  ncinput: path/to/ocean_his_*.nc       # a file, a glob or a list
  time_averaging: instant               # history files and averages
```

- **`mesh.meshpath`**: with ROMS a history file is the best choice. **With CROCO give the grid file** (`croco_grd.nc`): its history files may hold neither `h` nor longitudes and
  latitudes, and the run is refused with `there is no lon_rho`. What a grid file lacks (it has no layers) is taken from the first file of
  `data.ncinput`. The depths `h` of both must agree, else the run is refused.
- **`mesh.vertical_transform`**: `1` or `2`, the `Vtransform` of the model. KELP never guesses it, because a wrong value puts the particles into the wrong
  layers without any other sign. In the UCLA version and in CROCO of today it is always 2. Otherwise look into the input file of the model run.
- **`data.ncinput_v`** and **`data.ncinput_scalars`** take files of their own for `v` and for sampled variables. They must have the times of `u`.
- **`mode.var_u`, `mode.var_v`, `mode.var_eta`** are for other names than `u`, `v`, `zeta`.
- **`mesh.rotation: fesom2`** is for grids near the pole ([coordinate_frame.md](../coordinate_frame.md)).

### One file or many

One record per file, a day per file and one long file all work. The files are put in order by their times, not by their names.
ROMS writes the last record of a file again as the first of the next one. KELP leaves out this second copy. Every other overlap is refused.

A glob must match files of one run and one kind only: `ocean_his_*.nc`, not `*.nc`, which would also take averages and restart files.

### Time and dates

- The time is `ocean_time`, `time` or `scrum_time`.
- **History files and averages both take `data.time_averaging: instant`.** ROMS and CROCO stamp an average at the centre of its window, so its
  time is right as it stands. `mean` would move the records by half a window, and a warning says so. For averages whose variables carry `cell_methods` with `time: mean`, set `data.time_stamp: centre` and `data.time_window` in place of `time_averaging` to avoid the warning.
- **A clock without a date** (`units: second`) runs as it is, with `time.start_time_idx`. Set `mesh.time_origin` to the date of second 0 if you want dates
  in `time.start_date` and in the output, or if a module reads wind or waves from other files. The date stands in the set-up of the model run. Files that hold dates
  refuse the key.

- **KELP takes the clock of the files as UTC.** The same holds for every date of the configuration, and the sun of `modules.dvm` stands where it stands at that time in UTC. A release at 01:00 local time
  in a zone 7 hours behind UTC is `time.start_date: "2021-06-01T08:00"`, or `"2021-06-01T01:00-07:00"` with the offset written out. Did the model run in local time? The files rarely say so. Look at `swrad`: it is 0 at
  night, and the sun must rise and set at the times of the place in UTC. If the clock is a local one, move the records with these keys in place of `time_averaging` (here for hourly history files, 7 hours behind UTC):

```yaml
data:
  time_stamp: instant      # snapshots; centre for averages
  time_window: "1 h"       # the interval of the records
  time_offset: "+7 h"      # what is added to every stamp
```

### Sampled variables

Any variable at the rho points can go into `mode.sample_vars`. Variables on the interfaces of the layers (`w`, `AKs`, `AKt`) are refused there.
**Vectors are not turned**: wind or stress of the files points along the axes of the grid, not to the east and north.
