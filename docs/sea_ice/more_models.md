# Sea ice of ICON-O, MOM6, ROMS and lon-lat products

> **Covers:** which ice files of `icon`, `mom6`, `roms` and `lonlat_centre` fit, their variable names, how speeds at the cell centres go to the cell sides, limits, YAML configurations.
> **Index of the guide:** [sea_ice.md](../sea_ice.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/readers/_sides.py:ice_from_centres`, `src/kelp/readers/_sides.py:side_of_ice`, `src/kelp/readers/_sides.py:IceCover`, `src/kelp/readers/icon/_grid.py:Transfer.speeds`.

## 15. ICON-O, MOM6, ROMS, `lonlat_centre`

Both modes of `modules.sea_ice`, the ice drift of `modules.oil` (`ice_ramp`) and icebergs in dense ice (`modules.iceberg` with `ice_stream`) take the sea ice of
these models from files on the grid of the run. What [cgrid.md](cgrid.md) §14.2 says about the ice of a cell, missing values, land and coasts holds here too.

### 15.1 Which files fit

| `mesh.type` | Speeds | Where they lie | Concentration | Thickness |
|---|---|---|---|---|
| `lonlat_centre` (GLORYS12 and other products of Copernicus Marine) | `usi`, `vsi` | cell centres, to the east and north | `siconc` | `sithick`: role `thickness` |
| `icon` (published for CMIP6 on the native grid) | `siu`, `siv` | cell centres, to the east and north | `siconc` | `sithick`: `thickness` |
| `mom6` (sea ice model SIS2) | `siu`, `siv` | cell centres, along the axes of the grid | `siconc` | `sithick`: `thickness` |
| `mom6`, other output of SIS2 | `UI`, `VI` | cell sides | as above | as above |
| `roms` (ice model of Budgell 2005) | `uice`, `vice` | cell sides | `aice` | `hice` is the volume per area: role `volume` |

- **Time steps of the files.** Daily means are needed. With monthly means, which is what MOM6 archives often hold, a run gives a warning: the drift is too slow and too smooth.
- **Not read:** speeds at the corners of the cells (ice model CICE, for example ROMS or MOM6 coupled to it). Oceananigans writes no sea ice that KELP knows.
- **`roms`:** a grid file or a file of the run gives the mesh; the ice may stand in the files of the ocean. A river brings no ice.
- **`mom6`:** the ice files name their axes `xT`, `yT`, `xB`, `yB`. They must be cut to the same rows and columns as the static file.
- **`lonlat_centre`:** `mode: pure` needs the static file of the product in `mesh.meshpath`, because an ice file does not say where land is: open water has no number either.

### 15.2 From the centres to the sides

KELP moves a particle with the speeds through the sides of its cell. A side takes the mean of the two cells beside it. At the edge of the ice one of them holds no ice,
and its speed is missing, zero or left over from earlier. So a side takes its speed **from the cells with ice alone**:

- a cell has ice where its two speeds are numbers and its concentration reaches `conc_floor` (0.01);
- a side between two such cells takes the mean, one with a single such cell takes the speed of that cell, one with none has no speed;
- a side beside land is closed, its speed is 0.

The ice therefore keeps its speed up to the outer side of its last cell. Products that write very small speeds where the ice is thin (GLORYS12 below about 15 % concentration) slow the ice down at its edge;
a larger `conc_floor`, for example 0.15, leaves these cells out.

### 15.3 Configurations

**Drift with the ice alone** (`mode: pure`), GLORYS12:

```yaml
mode:
  Fdrift2D: true
  var_u: usi
  var_v: vsi
  track_failure_reason: true
numerics:
  dt: 1800
  integrator: rk2
  temporal_interp: true
mesh:
  type: lonlat_centre
  meshpath: path/to/static.nc        # holds deptho
data:
  ncinput: path/to/ice_*.nc          # usi, vsi, siconc, sithick
  inicloud: seeds.dat
  output_path: ice.zarr
  time_stamp: start
  time_window: calendar_day
time:
  start_date: "2020-02-03"
  n_steps: 720
modules:
  sea_ice:
    mode: pure
    conc_var: siconc
    thickness_var: sithick
    diagnostics: true
```

The other three differ in `mesh`, the names and the time keys: `icon` with the files of CMIP6 `time_stamp: centre`, `time_window: calendar_day`; `mom6` with a list of files, one for each variable; `roms` with
`var_u: uice`, `var_v: vice`, `conc_var: aice`, `volume_var: hice`.

**Freezing in and coming free** (`mode: two_state`), ROMS in 3-D, ice and water in the same files:

```yaml
mode:
  Fdrift2D: false
  Fdrift3D: true
  track_failure_reason: true
numerics:
  dt: 1800
  integrator: rk2
  temporal_interp: true
mesh:
  type: roms
  meshpath: path/to/ocean_avg_0001.nc
data:
  ncinput: path/to/ocean_avg_*.nc
  inicloud: seeds.dat
  output_path: two_state.zarr
  time_stamp: centre
  time_window: calendar_day
  aux_streams:
    ice:
      reader: roms
      path: path/to/ocean_avg_*.nc
      time_stamp: centre
      time_window: calendar_day
      variables: {u: uice, v: vice, conc: aice, volume: hice}
time:
  start_date: "2010-03-03T12:00:00"
  n_steps: 720
modules:
  sea_ice:
    mode: two_state
    stream: ice
    A_in: 0.40
    A_out: 0.15
    z_entrain: 5.0                   # needed where the layers follow the bottom
    thickness_source: volume
```

**ICON-O, drift with the ice alone.** The mesh is made of the cells with a number in the files of the ice. Files that hold no missing values at all, or leave out water without ice too, are refused: land could not be told from
open water. Take the currents for the run then and the ice as a stream (`mode: two_state`).

**A sharp edge of the ice.** The cover is one number per cell. On a coarse grid a cell with 70 % may lie beside one without ice, and at such an edge the ice often moves out while the water moves in. A particle there freezes in, leaves with the ice, comes free in the empty cell and is
carried back, many times. In ICON-ESM-LR (cells of about 40 km), with all particles released beside the edge, half of them froze in once in 15 days, but one in ten nine times or more. Before you count entries or releases set `N_res_water` and `N_res_ice` to about a day of steps.

For icebergs name the same stream in `modules.iceberg.ice_stream`, for oil in `modules.oil.ice_stream`.

### 15.4 What was tested

Drift with the ice alone, 2000 particles in ice of more than 60 % cover, step 30 minutes, against an integration outside KELP (step 10 minutes, the same rules for the sides, written for each grid). Compared are the particles that stayed in more than 30 % cover:

| Files | Time | Way, median | Apart, median | 90 % |
|---|---|---|---|---|
| GLORYS12, Fram Strait, February 2020, daily | 15 days | 225 km | 22 m | 0.2 km |
| ICON-ESM-LR, CMIP6 historical, Arctic, February 2014, daily | 15 days | 80 km | 135 m | 0.5 km |
| ROMS hindcast SVIM, Barents Sea, March 2010, daily | 15 days | 107 km | 83 m | 0.8 km |
| MOM6 hindcast of the Northwest Atlantic, Labrador Sea, 2010, monthly | 20 days | 117 km | 172 m | 1.4 km |

A few particles end kilometres apart: at the edge of the ice and beside the coast a small distance decides which cell a particle is in.

The spacing `pm`, `pn` of the ROMS grid is 0.5 % smaller than the distances between its points on the sphere of KELP. That slows its tracks by 0.9 %, about 1 km here, and is taken into account in the table ([roms/validation.md](../roms/validation.md) §10).

Freezing in and coming free (`mode: two_state`) ran on the same files in 2-D and in 3-D (the currents of ICON-O and MOM6 are monthly means). While they are frozen in, particles move with the speed of the ice in their cell: the means agree within 0.5 %, the correlation is 0.995 or more.

Icebergs of 200 x 130 x 100 m ran in 3-D in the ice of the ROMS files for 10 days, without wind. Of 1000 bergs, 56 were held by dense ice at every step; they went the way of the ice, 249 km: half of them within a metre, 90 % within 0.7 km.

These runs show that KELP follows the ice of the files. They do not compare it with buoys.

Tests: `tests/test_centre_ice.py`, `tests/test_centre_ice_runs.py`, `tests/test_side_ice.py`.


## References

- Budgell, W. P. (2005). Numerical simulation of ice-ocean variability in the Barents Sea region. *Ocean Dynamics*, 55, 370–387. https://doi.org/10.1007/s10236-005-0008-3
