# HEALPix streams (`reader: healpix`)

> **Covers:** auxiliary streams (`data.aux_streams`) read from HEALPix stores: any resolution on any
> ocean mesh, the interpolation between the pixels, vectors, regional extracts, levels, what is
> refused.
> **Index:** [aux_streams.md](../aux_streams.md).
> **Code:** `src/kelp/numerics/healpix_sampling.py:healpix_locate`,
> `src/kelp/numerics/healpix_sampling.py:sample_healpix_stage`,
> `src/kelp/numerics/healpix_sampling.py:sample_healpix_vector_stage`,
> `src/kelp/readers/streams.py:HealpixGrid`, `src/kelp/readers/healpix.py:HealpixReader`.

Wind, waves, light and other plain fields on HEALPix pixels are read by a run on any mesh, at the
resolution they were written in. The stream need not have the resolution of the ocean, and nothing
has to be remapped to a latitude-longitude grid first.

```yaml
data:
  aux_streams:
    atmos:
      reader: healpix
      path: path/to/wind_hourly.zarr
      variables:
        u10: {name: 10u, units: m s-1}
        v10: {name: 10v, units: m s-1}
      time_averaging: instant        # snapshots; see the record clock for means
```

`nside` and the pixel ordering come from the `crs` variable of the store (`healpix_nside`,
`healpix_order`). A store without one needs `healpix_zoom` (`nside = 2**zoom`, NEST ordering).

## 1. Which values a particle gets

There are two cases. `kelp info` shows which one applies in the line `grid:` of the stream.

| Case | `grid:` in `kelp info` | Values |
|---|---|---|
| A HEALPix run with `mesh.healpix_geometry: dual`, and the stream has the `nside` and the ordering of the run's own store | `the run mesh (… nodes)` | Fields on the nodes of the mesh, interpolated like the run's own scalars (§4). |
| Every other run: another mesh, another `nside`, another ordering, the pixel geometry | `HEALPix nside 1024, nest ordering, 12582912 cells` | The four pixel centres around the particle (§2). |

There is no key for the choice.

## 2. Interpolation between the pixel centres

HEALPix pixels lie on rings of equal latitude (Górski et al., 2005). The value at a particle comes
from the two rings to the north and south of it, and on each ring from the two neighbouring pixel
centres. The interpolation is linear in longitude along each ring and linear in colatitude between
the rings. Between a pole and the first ring, the value at the pole is the mean of the four pixels
of that ring.

- The interpolation is of second order: with half the pixel size, a quarter of the error.
- The pixels and weights equal those of `healpy.get_interp_weights`, except for a particle exactly on a ring of
  pixel centres or on the longitude of a centre. There healpy may name other pixels with the weight zero; the
  value is the same. healpy is not needed for a run.
- Between two records the values are interpolated linearly in time, as for every stream.
- **Speed:** store one record per chunk. The whole record is read in every case, so chunks that hold many records are
  unpacked again for each of them. A drift run with hourly wind at `nside` 256 took 13 ms a step with one record per chunk, as
  with the same wind on a latitude-longitude grid, and 21 ms with 35 records per chunk.
- **Missing values:** if one of the four pixels has no finite value, the particle has no value,
  also where the weight of that pixel is zero. Nothing is filled from the other pixels. What a
  module does then is described in [surface_drift/missing_data.md](../surface_drift/missing_data.md).

### Vectors

The components of a vector are geographic, east and north. In the polar caps (poleward of
41.8°, where `|sin(lat)| > 2/3`) the four pixels can lie on very different meridians, and "east"
points in another direction at each of them. There each pixel's vector is turned to the meridian of
the particle before the average: by the difference of the longitudes times the sine of the latitude.
A wind that blows across a pole therefore keeps its speed and direction there. Between the caps the
neighbouring pixels are less than a pixel apart in longitude and the components are averaged as they
are, so a wind of constant components stays exactly constant. In the caps it does so only to the
second order of the pixel size, because there constant components are a wind that turns in space.
The change between the two rules at 41.8° is a small step: a wind of constant components loses there at most 13 % of its
speed at `nside` 1, less than 5e-5 of it at `nside` 64, and a quarter of that with every doubling of `nside`.
Within a few rings of a pole such a field is a vortex, whose mean at the pole is no wind: do not test a setup
there with constant components.

With `mesh.rotation` the position is turned back to geographic coordinates, the vector is sampled
there, and then turned into the tracking frame, as for latitude-longitude streams.

## 3. Regional extracts

A store with a `healpix_index` holds a part of the sphere (NEST ordering, the index strictly
increasing). A particle has a value only where all four pixels are in the store. Where the extract
does not hold every node of the ocean mesh, `kelp info` prints the area line:

```text
    area:      a HEALPix extract of 1886 cells (0.015 % of the sphere): smaller than the ocean mesh (55.6 % of the mesh nodes lie outside, 1 of 3 particles start outside); a particle that leaves the area is stopped by windage and gets the status 'outside'
```

The warning about seeds outside and the count at the end of the run are those of a
latitude-longitude file ([aux_streams.md](../aux_streams.md) §7). Cut the extract at least two pixels
wider than the region the particles can reach.

## 4. A stream on the nodes of a HEALPix run

- Every pixel of the run's mesh nodes must be in the store; an extract that lacks one is refused,
  with the number of missing pixels and the first one.
- **Levels:** in a 3-D run, the level axis of each 3-D variable is checked against the **full**
  interface table (`K - 1` layers, or `K` with an empty last plane; the first needed record is read
  before the run starts, so an occupied last plane is refused before any output), trimmed to
  `mode.max_levels`, and forward-filled down each column (a missing surface value stays missing). In
  a 2-D run index `mode.sigma_layer` (default `0`) is read. `level="top"` reads index `0`.
- **Missing values** are kept as read, and a record without any value is accepted. The scalar sampler
  of the run skips neighbour nodes without a value and gives none (`ok = 0`) only where no neighbour
  has one or the particle sits on such a node.

## 5. Rules for both cases

- A stream may list several stores. Each variable comes from **one** store (HEALPix stores are not
  joined in time), and all stores share one grid and one time axis.
- Vector roles pass `check_fesom_frame` on stores that carry `FESOM_*` attributes.
- **Memory:** on pixels that are not the nodes of the run a record holds every pixel of the store as float64:
  101 MB for one variable at `nside` 1024, 25 MB at 512; on the nodes of the run it holds the wet nodes. The line `resident:` of `kelp info` gives the sum. For a region, a
  cut-out of the store saves memory and time.

## 6. What is refused

| Case | What to do |
|---|---|
| Sea ice for `sea_ice` (`mode: two_state`), `iceberg` or the ice of `oil` on pixels that are not the nodes of the run | These modules mask the ice at the nodes of the run's own mesh. Give the ice with the reader of that mesh. |
| A variable with several levels that a module reads at depth, on pixels that are not the nodes of the run | A module that needs the surface alone reads the first level there; there is no key for it. An axis with one level, such as a wind at 10 m, is no depth and is accepted. |
| A store without `crs` and without `healpix_zoom` | Set `healpix_zoom`. |
| A `healpix_index` that is not strictly increasing | Sort the store by `healpix_index`. |

## Reference

Górski, K. M., Hivon, E., Banday, A. J., Wandelt, B. D., Hansen, F. K., Reinecke, M., and
Bartelmann, M. (2005). HEALPix: a framework for high-resolution discretization and fast analysis of
data distributed on the sphere. *The Astrophysical Journal*, 622, 759–771.
https://doi.org/10.1086/427976
