# ECCO v4r4: from the published files to a run

> **Covers:** a 3-D run on the ECCO Version 4 Release 4 ocean state estimate (llc90, 13 tiles): files and citation, the monthly `ETAN`, seeds, configuration, time step, what the check should print, what the result does not contain.
> **Index of the guide:** [mitgcm.md](../mitgcm.md); the sections keep their numbers over all its pages.
> **Code:** `examples/config_ecco_v4r4.yaml`, `src/kelp/readers/mitgcm/reader.py:MitgcmReader`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

## 12. Recipe for ECCO v4r4

### 1. Files

The monthly means of 2010 are published without a login as Zenodo record 21479854 (https://doi.org/10.5281/zenodo.21479854, CC0).
The values are those of the NASA archive PO.DAAC, which has all years behind a free login.

| File of the Zenodo record | Holds | Original at PO.DAAC |
|---|---|---|
| `GRID_GEOMETRY_ECCO_V4r4_native_llc0090.nc` (9 MB) | the grid | https://doi.org/10.5067/ECL5A-GRD44 |
| `OCEAN_3D_VOLUME_FLUX_mon_mean_2010_ECCO_V4r4_native_llc0090.nc` (340 MB) | `UVELMASS`, `VVELMASS` | https://doi.org/10.5067/ECL5M-3VF44 |
| `SEA_SURFACE_HEIGHT_snap_2010_ECCO_V4r4_native_llc0090.nc` (15 MB) | `ETAN` at the ends of the months | https://doi.org/10.5067/ECL5S-SSH44 |
| `OCEAN_TEMPERATURE_SALINITY_mon_mean_2010_ECCO_V4r4_native_llc0090.nc` (167 MB) | `THETA`, `SALT`, only if you sample them | https://doi.org/10.5067/ECL5M-OTS44 |

**Cite** ECCO itself, and the data sets you used by their PO.DAAC addresses; the authors of the Zenodo record ask for this:
ECCO Consortium, Fukumori, I., Wang, O., Fenty, I., Forget, G., Heimbach, P., & Ponte, R. M. (2020). *Synopsis of the ECCO
Central Production Global Ocean and Sea-Ice State Estimate (Version 4 Release 4)*. https://doi.org/10.5281/zenodo.3765928

### 2. The sea surface of each month

KELP needs `ETAN` at the times of the velocities. The velocities are monthly means, the `ETAN` of this record are 13 snapshots at the
ends of the months. The mean of the two snapshots at both ends stands for the month:

```python
import xarray as xr

flux = xr.open_dataset("OCEAN_3D_VOLUME_FLUX_mon_mean_2010_ECCO_V4r4_native_llc0090.nc", decode_times=False)
snap = xr.open_dataset("SEA_SURFACE_HEIGHT_snap_2010_ECCO_V4r4_native_llc0090.nc", decode_times=False)
assert flux.time.attrs["units"] == snap.time.attrs["units"]
start, end = (snap["ETAN"].sel(time=flux.time_bnds[:, k].values).values for k in (0, 1))
eta = xr.Dataset({"ETAN": (("time", "tile", "j", "i"), 0.5 * (start + end), {"units": "m"})},
                 coords={"time": flux.time.variable, "tile": flux.tile})
del eta["time"].attrs["bounds"]                    # the bounds are not in the new file
eta.to_netcdf("ETAN_month_2010.nc")
```

If you have `ETAN` as monthly means, use that file instead.

### 3. Seeds

One line per particle: longitude, latitude, depth in metres below the moving sea surface, positive down. This example fills the
Arctic Ocean:

```python
import numpy as np
import xarray as xr

grid = xr.open_dataset("GRID_GEOMETRY_ECCO_V4r4_native_llc0090.nc")
north = (grid.hFacC[0] > 0) & (grid.YC > 70) & (grid.Depth > 500)      # wet cells, deeper than the deepest seed
lon, lat = grid.XC.values[north], grid.YC.values[north]
seeds = np.concatenate([np.c_[lon, lat, np.full(lon.size, z)] for z in (5.0, 50.0, 200.0)])
np.savetxt("seeds_ecco.dat", seeds, fmt="%.5f")
```

### 4. Configuration

Copy `examples/config_ecco_v4r4.yaml` and set the paths. These keys belong to ECCO v4r4:

| Key | Value | Why |
|---|---|---|
| `mesh.rotation` | `fesom2` | the North Pole is a corner of wet cells |
| `mesh.moving_layers` | `rstar` | the model ran with r\*; the files do not say it ([moving_layers.md](moving_layers.md) §11) |
| `data.ncinput` | the file of the volume fluxes | `UVELMASS`, `VVELMASS` are found by themselves |
| `data.ncinput_scalars` | the file of step 2, and that of `THETA`, `SALT` | |
| `data.time_stamp`, `data.time_window` | `centre`, `calendar_month` | ECCO stamps its means at the centre of the month. The model itself stamps the end, so a run without the two keys is refused. Daily means: `calendar_day` |
| `numerics.dt` | `3600.0` | see step 5 |

Do not set `data.time_averaging`.

### 5. Time step

Use 1 h. Halving the step halves the error: the speed along a side jumps from cell to cell, so RK4 does not gain more here. The
table gives the distance to a run with half the step, for 2000 particles after up to 365 days in the flow of January 2010, and before a
particle met a step of the sea floor:

| Step | median | 90 % | 99 % |
|---|---|---|---|
| 4 h | 0.013 km | 0.42 km | 12.8 km |
| 2 h | 0.007 km | 0.24 km | 6.8 km |
| **1 h** | **0.003 km** | **0.11 km** | 3.5 km |
| 30 min | 0.002 km | 0.05 km | 1.7 km |

Take 15 to 30 min if single tracks near steps of the sea floor matter.

### 6. Check

`kelp info config.yaml` must print these lines before you run (shortened):

```
mesh layout: 13 tiles of 90 x 90 cells ..., 50 levels, 23 joints with water, 8 of them turned, ...; mesh.moving_layers: rstar
moving layers: J from 0.70059 to 1.06379 (6 of 12 records), side thickness: of the files (UVELMASS, VVELMASS); J = thickness of the layers over that at rest
record times resolved from data.time_stamp=centre, data.time_window=calendar_month; first 2010-01-16T12:00:00, last 2010-12-16T12:00:00
```

The twelve months of 2010 carry a run from 16 January 12:00 to 16 December 12:00 (step 7, "Start and end"). To track in the flow of one
month alone, give files with that month only, set `time.on_exhausted: cycle`
and replace `time.start_date` by `time.start_time_idx: 0`; the `Run:` line then says that the only record is held
for the whole run.

**Cost.** A 3-D step blends the velocity records only where particles read them, so its time grows with the number of particles
rather than the size of the global grid ([performance.md](../performance.md) §1); sampled fields (`THETA`, `SALT`) are still blended
over the whole grid at each output record. Memory: about 1 GiB, 1.6 GiB with both.

### 7. What to know about the result

- **Shallow water.** `J` lies between 0.70 and 1.07 in 2010. Small values belong to cells 20 to 35 m deep in high latitudes, near ice
  or the coast. Where the sea is deeper than 200 m, `J` of the monthly means stays between 0.976 and 1.005.
- **Speed.** KELP counts 111 120 m per degree, the grid file of ECCO 111 177.5 m. All tracks are therefore about 0.1 % fast. That makes up
  most of the 0.23 km (median) by which KELP differs from another program after up to 365 days ([validation.md](validation.md) §9).
  `mesh.r_earth` does not change it.
- **Eddies.** The model moves its tracers with an additional eddy-induced (bolus) velocity. `UVELMASS` does not contain it, so these
  tracks do not either (`data.eddy_velocity` is for FESOM2).
- **Monthly means** hold no motion shorter than a month.
- **Start and end.** A monthly mean stands at the middle of its month, and between two of them the flow is interpolated. The first
  half of January and the second half of December 2010 have a mean on one side only, so a start there is refused, with
  `time.on_exhausted: cycle` too. Give December 2009 or January 2011 as one more file, for the fluxes and for `ETAN`, or start inside
  the range. A run that is longer than the records stops on 16 December 12:00; with `cycle` it goes on into January 2010.
- **2-D and 3-D agree near the surface** because u and v are constant within a layer, and the top layer is 10 m thick. Particles
  released at 5 m in the North Atlantic were 10 m apart (median) after 30 days, and 0.48 km with `mode.uv_vertical: linear`. The
  10 m tell about the layer, not about the ocean ([uv_in_depth.md](../vertical/uv_in_depth.md) §2.1).
- **Depths count from the moving surface.** A settled particle lies still, but its `z` changes with `ETAN`, by up to 2.2 m in 60 days
  in the Arctic, and differs from the depth on a chart ([moving_layers.md](moving_layers.md) §11).
- **2-D runs** with `UVELMASS` move with `J` times the surface speed ([moving_layers.md](moving_layers.md) §11).
