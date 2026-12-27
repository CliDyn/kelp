# Developer notes — readers: FVCOM

> **Covers:** the package `readers/fvcom/` and `readers/_sigma.py`: mesh, projections, sigma levels, the clock, the names of the run's dataset, checks.
> **Does not cover:** how to set up a run: user guide [fvcom.md](../../fvcom.md).
> **Index:** [readers.md](../readers.md); the interface: [interface.md](interface.md).
> **Code:** `src/kelp/readers/fvcom/reader.py:FvcomReader`, `src/kelp/readers/fvcom/_mesh.py:load`, `src/kelp/readers/fvcom/_declare.py`, `src/kelp/readers/_sigma.py:layer_mean`.

The rules below name the file of the FVCOM source they come from.

## Mesh (`_mesh.py`)

- The mesh file is read with netCDF4, not xarray: `siglev(siglev, node)` is an array over a dimension of its own name, which older versions of
  xarray refuse to open. For the same reason `open_raw_file(path, drop=LEVELS)` leaves `siglev` and `siglay` out of the data files.
- `nv(three, nele)` counts from 1; the build for UCF writes the same array as `grid1`, with a `start_index` that is wrong.
- `mesh.sigma = 1 + siglev` of one column, 1 at the surface, 0 at the bed. `FvcomGrid.one_table` says whether all nodes agree within `SAME_TABLE` (1e-6);
  3-D and `sigma_mean` need it.
- `mesh.reader_data` is the `FvcomGrid`: number of layers, `one_table`, `turn`, `moving_bed` (`h_morpho` in the file), `thinnest` (least water at the wet nodes of the
  first record, for the warning about `numerics.Dmin`).

## Speeds along a projection

`mod_vector_projection.F` (`SETUP_UV_PROJECTION`) turns with the slopes of x and y over longitude and latitude inside a triangle. `_turn` does the
same from the nodes: four numbers per element, applied in `read_velocities`. `CoordinateSystem: GeoReferenced`: `u`, `v` are east and north already, and
`turn` is not used. That was checked on output of the model: its gradient coefficients `awx`, `awy` belong to true east and north there.

## Clock

`_clock` counts whole milliseconds from `Itime` (days since the DAY of the reference date) and `Itime2` (milliseconds of the day), else from `time`, rounded to
milliseconds. The hour in the units of `Itime` is not added. Units without a date (`days since 0.0`) give a time axis without an epoch.
`_records.once` leaves out the first record of a file that repeats the last one of the file before.

## Dataset of a run

| Name | From | Where |
|---|---|---|
| `u`, `v` | `mode.var_u`, `var_v`; else `u`, `v`; else in 2-D `u_surface`, `v_surface`; in a projection first `u_EAST`, `v_NORTH` | elements, layers |
| `w` | `mode.var_w` or `omega`, positive up in the files | nodes, levels |
| `eta` | `mode.var_eta` or `zeta` | nodes |
| `dry_nodes` | `1 - wet_nodes` | nodes |
| sampled names, `var_az` | the same name | nodes |

Fields are placed by the names of their dimensions, so a variable on the elements cannot be taken for one on the nodes. The step is the sigma step of the core
(`ds/dt = W / H`); `omega` is the flow through a level in m/s (`mod_lag.F` divides it by the depth), not a rate as its unit says.
Files whose title says `Average output file!` get `cell_methods: time: mean` on `u`, which gives the common warning about means taken as snapshots.

`_sigma.layer_mean(field, sigma)` is the mean weighted by the thickness of the layers; `fesomc.py` uses it too.

## Tests

`tests/test_fvcom_reader.py`, files from `tests/_fvcom_files.py` (`write`: the layout of `mod_ncdio.F`; `write_fesomc`: the same flow as a FESOM-C file). The
main check compares the tracks of the two.
