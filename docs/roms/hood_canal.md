# ROMS: from published files to a run (Hood Canal)

> **Covers:** a 3-D run of 23 hours with tides and the vertical mixing of the model on published files: download and citation, seeds, configuration, what the check must print, the result.
> **Index of the guide:** [roms.md](../roms.md); the sections keep their numbers over all its pages.
> **Code:** `examples/config_roms.yaml`, `src/kelp/readers/roms/reader.py:RomsReader`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

## 3. Recipe for Hood Canal

Hood Canal is a fjord of Puget Sound in the state of Washington. It is up to 190 m deep, and the sea surface moves by 3.5 m between high and low water. The model has cells of
200 m and 30 layers.

### 1. Files

The files belong to a comparison of tracking programs: Xiong, J., & MacCready, P. (2024). Intercomparisons of Tracker v1.1 and four other ocean
particle-tracking software packages in the Regional Ocean Modeling System. *Geoscientific Model Development*, 17, 3341-3356. https://doi.org/10.5194/gmd-17-3341-2024.
Data: https://doi.org/10.5281/zenodo.10810102, licence CC BY 4.0. **Cite both.**

The record holds one zip file, `LPT_intercomparison_tracking_packages.zip` (3.2 GB). You need 24 files of it, 10 MB each: `ocean_his_0002.nc` to `ocean_his_0025.nc`
of 1 June 2021, one record an hour from 01:00 to 24:00 UTC. Take them out of the zip into a folder of their own:

```bash
unzip -l LPT_intercomparison_tracking_packages.zip | grep 'f2021.06.01/ocean_his_'      # where they are
unzip -j LPT_intercomparison_tracking_packages.zip '*f2021.06.01/ocean_his_*.nc' -x '__MACOSX/*'
```

### 2. Seeds

One line per particle: longitude, latitude, depth in metres below the sea surface, positive down. This example puts 2000 particles at all depths into the
water deeper than 20 m:

```python
import netCDF4
import numpy as np

with netCDF4.Dataset("ocean_his_0002.nc") as d:
    lon, lat, h, zeta = d["lon_rho"][:], d["lat_rho"][:], d["h"][:], d["zeta"][0]
    wet = d["mask_rho"][:] > 0.5
wet[[0, -1]] = wet[:, [0, -1]] = False              # the outer rows and columns are no cells
j, i = np.nonzero(wet & (h > 20))
rng = np.random.default_rng(1)
k = rng.integers(0, j.size, 2000)
depth = rng.random(k.size) * (h + zeta)[j[k], i[k]]  # from the sea surface of that moment to the bed
np.savetxt("seeds_hood_canal.dat", np.c_[lon[j[k], i[k]], lat[j[k], i[k]], depth], fmt="%.6f")
```

Every cell has the same chance here, so shallow cells get more particles per cubic metre than deep ones. For questions about volumes of water take the seeds of
[exchange.md](exchange.md) §11, for a release near the bed those of [layers.md](layers.md) §4.

The depth counts from the sea surface at the start, so the script takes `h + zeta` of the first record, not `h`. At 01:00 the water stands
1.3 m below the zero of the model in most of the canal.

### 3. Configuration

Copy `examples/config_roms.yaml` and set the paths. What belongs to these files:

| Key | Value | Why |
|---|---|---|
| `mesh.type` | `roms` | |
| `data.time_averaging` | `instant` | history files |
| `numerics.dt` | `60.0` | cells of 200 m, 99 % of the speeds below 0.4 m/s ([time_step.md](time_step.md) §5) |
| `numerics.temporal_interp` | `true` | the tide turns between the records |
| `numerics.diffusion.var_az` | `AKs` | vertical mixing of the model ([mixing.md](mixing.md) §6); leave the section `diffusion` out for tracks without mixing |

`mesh.vertical_transform` and `mesh.time_origin` stay unset: these files hold `Vtransform` and dates.

### 4. Check

`kelp info config.yaml` must print these lines before you run (shortened):

```
mesh layout: 332 x 246 cells (rows x columns); 30 layers that follow the bottom (transform 2, hc = 10 m); open edges: north (23 sides); rivers: 12 sides of land with a flow
moving layers: J from 0.50905 to 1.36389 (6 of 24 records), side thickness: plain mean of the two cells in each layer; J = thickness of the layers over that at rest
Velocity:          u = u, v = v (ocean_his_0002.nc, the first of its files), w from the flow through the sides of the cells
Seeds:             2000, of them 0 outside the mesh, 0 on land or below the floor, 0 at the surface, 2000 under it (0.009354 to 179.751 m) (floor of the layers in the first record)
Run:               2021-06-01 01:00:00 -> 2021-06-02 00:00:00, 1380 steps; records at their stamps (instant)
A_z kick:          1 sub-step of 60 s in each step, A_z = AKs
```

How to read them: the open edge is the mouth of the canal in the north. The 12 river sides are rivers that enter through the coast. `J` says that in the shallowest cells
the layers become half as thick at low water and more than a third thicker at high water.

### 5. Run and result

`kelp run config.yaml` takes one to two minutes with 2 threads and needs 1.8 GiB of memory. Its last line must read

```
Particles at end:  alive 1933, outside 67
```

The 67 left through the open edge in the north. None stood on land or below the floor. With another version of the random numbers the count
differs by a few.

The output holds one position an hour in `lon`, `lat`, `z`, with `temp` and `salt` of the water around the particle. `z` counts from the
moving sea surface ([layers.md](layers.md) §4).
