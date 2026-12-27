# ROMS and CROCO: volumes of water and exchange

> **Covers:** seeds that stand for equal volumes of water, a region made from the cells of the model, how much water left a region and how much is new, also on curvilinear grids.
> **Does not cover:** the keys of the statistics ([statistics.md](../statistics.md)) and transports through a section ([statistics/transports.md](../statistics/transports.md)).
> **Index of the guide:** [roms.md](../roms.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/readers/roms/reader.py:RomsReader`, `src/kelp/statistics/weights.py`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

## 11. Volumes and exchange

The example asks what happens in 12 hours to the water in the shallowest cells of Hood Canal (`h` below 5 m), from high water at 06:00 on. The files are those of [hood_canal.md](hood_canal.md) §3.

### Seeds and region

A cell gets particles in proportion to its volume at the release, `(h + zeta) / (pm * pn)`. Every particle then stands for the same volume, the weight in the fifth column.
The script works on curvilinear grids too, because it puts the particles between the corners of the cells.

```python
import netCDF4
import numpy as np

N = 5000
with netCDF4.Dataset("ocean_his_0007.nc") as d:       # the record of the release
    zeta = np.ma.filled(d["zeta"][0], 0.0)
    h, pm, pn = (np.asarray(d[v][:]) for v in ("h", "pm", "pn"))
    lon_c, lat_c = np.asarray(d["lon_psi"][:]), np.asarray(d["lat_psi"][:])    # the corners
    lon, lat = np.asarray(d["lon_rho"][:]), np.asarray(d["lat_rho"][:])
    region = d["mask_rho"][:] > 0.5
region[[0, -1]] = region[:, [0, -1]] = False          # the outer rows and columns are no cells
region &= h < 5                                       # the region; leave this out for all the water

volume = np.where(region, (h + zeta) / (pm * pn), 0.0)
rng = np.random.default_rng(1)
j, i = np.unravel_index(rng.choice(volume.size, N, p=volume.ravel() / volume.sum()), volume.shape)
s, t = rng.random((2, N))

def place(c):
    return (1 - t) * ((1 - s) * c[j - 1, i - 1] + s * c[j - 1, i]) + t * ((1 - s) * c[j, i - 1] + s * c[j, i])

depth = rng.random(N) * (h + zeta)[j, i]
np.savetxt("seeds.dat", np.c_[place(lon_c), place(lat_c), depth, np.zeros(N), np.full(N, volume.sum() / N)],
           fmt="%.7f %.7f %.5f %.0f %.6f")            # lon lat depth release_sec weight (m3)
```

The statistics take regions as numbers on a longitude-latitude grid with even steps ([statistics/places.md](../statistics/places.md) §5). **Where `lon_rho` changes only along the rows and `lat_rho` only along the
columns, both in even steps, the cells of the model are such a grid**, as in Hood Canal. Then the region is exact:

```python
import xarray as xr

numbers = np.where(region, 0, -1).astype("i4")        # 0: in the region, -1: outside
xr.Dataset({"region": (("lat", "lon"), numbers)}, coords={"lat": lat[:, 0], "lon": lon[0]}).to_netcdf("region.nc")
```

**On a curvilinear grid** make a finer longitude-latitude grid and give each of its points the number of the nearest rho point:

```python
from scipy.spatial import cKDTree

step = 0.25 / np.sqrt(np.median(pm * pn)) / 111120.0  # a quarter of a cell, in degrees
x, y = np.arange(lon.min(), lon.max(), step), np.arange(lat.min(), lat.max(), step)
X, Y = np.meshgrid(x, y)
c = np.cos(np.radians(lat.mean()))
near = cKDTree(np.c_[lon.ravel() * c, lat.ravel()]).query(np.c_[X.ravel() * c, Y.ravel()])[1]
numbers = np.where(region.ravel()[near], 0, -1).reshape(X.shape).astype("i4")
xr.Dataset({"region": (("lat", "lon"), numbers)}, coords={"lat": y, "lon": x}).to_netcdf("region.nc")
```

The edge of the region is then right to about an eighth of a cell. In Hood Canal the two files put 2772 and 2822 of 5000 particles into the region after 12 hours. A region of the size of many cells depends less on its edge.
This second way was tried on the files of Hood Canal only, not on those of a curvilinear grid.

### The run

Add to the configuration of [hood_canal.md](hood_canal.md) §3, with `time.start_date: "2021-06-01T06:00"` and `n_steps: 720`:

```yaml
statistics:
  grids: {model: {lonlat: {file: region.nc}}}
  labels: {shallow: {grid: model, file: region.nc, var: region}}
  weights: {quantum: 1.0, units: m3}
  items:
    - {name: at_age, type: snapshots, by: [label], labels: shallow, ages_days: [0.25, 0.5], weighted: true}
```

```python
from kelp.statistics import open_statistics

inside = open_statistics("run_stats.zarr").items["at_age"]["weight"].values.squeeze()   # m3 of the first water, per age
```

### Left, or new: two questions

With a tide the volume of the region changes, so these two shares are not the same. Say which one you mean, or give both.

| Question | Share | Here after 12 hours |
|---|---|---|
| **How much of the first water has left?** | 1 - `inside` / volume at the start | 44 % (36.0 of 63.8 million m3 are still inside) |
| **How much of the water that is there now is new?** | 1 - `inside` / volume now | 25 % (36.0 of 47.9 million m3 are not new) |

The volume at the start is the sum of the weights, 63.8 million m3; the volume now is the sum of `(h + zeta) / (pm * pn)` over the region in the last record, 47.9 million m3.

**The second number has a check of its own: a backward run.** Release seeds even by volume in the region at the END (here the record of 18:00), run with `mode.time_dir: -1.0`, and count how many were in the region at the
beginning. The rest is new water. It gives 26 % here. The two runs agree only if the release holds all the water of the region, and within the chance of the number of particles (about 1 % with 5000).

- Water that comes in through an open edge carries no particles ([edges.md](edges.md) §8). The forward run needs none for either number, the backward one counts it as new, as it should.
- Particles that a step leads onto land end as `outside` but have not left through the open edge. The last lines of the run count them ([edges.md](edges.md) §8, Coasts).
- "Was away and came back" is a third question: `regions` counts entries and exits ([statistics/regions.md](../statistics/regions.md)).
