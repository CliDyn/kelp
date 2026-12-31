# Developer notes — readers: FVCOM

> **Covers:** the package `readers/fvcom/` and `readers/_sigma.py`: mesh, projections, sigma levels, the clock, the names of the run's dataset, wind and ice as streams, w from continuity, `viscofh`, checks.
> **Does not cover:** how to set up a run: user guide [fvcom.md](../../fvcom.md).
> **Index:** [readers.md](../readers.md); the interface: [interface.md](interface.md).
> **Code:** `src/kelp/readers/fvcom/reader.py:FvcomReader`, `src/kelp/readers/fvcom/_mesh.py:load`, `src/kelp/readers/fvcom/_continuity.py:w_from_continuity`, `src/kelp/readers/fvcom/_ice.py:elements_with_ice`, `src/kelp/readers/fvcom/_declare.py`, `src/kelp/readers/_sigma.py:layer_mean`.

The rules below name the file of the FVCOM source they come from.

## Mesh (`_mesh.py`)

- The mesh file is read with netCDF4, not xarray: `siglev(siglev, node)` is an array over a dimension of its own name, which older versions of
  xarray refuse to open. For the same reason `open_raw_file(path, drop=LEVELS)` leaves `siglev` and `siglay` out of the data files.
- `nv(three, nele)` counts from 1; the build for UCF writes the same array as `grid1`, with a `start_index` that is wrong.
- `mesh.sigma = 1 + siglev` of one column, 1 at the surface, 0 at the bed. `FvcomGrid.one_table` says whether all nodes agree within `SAME_TABLE` (1e-6). When `one_table` is false, a 3-D run (or `load(..., mode_cfg=None)`) checks every node in `_levels_of_nodes` (ends within `ENDS` = 1e-5 of 0 and -1, strictly descending, ends then pinned to 1 and 0), stores the `(K, N)` C-ordered table in `mesh.sigma_nodes`, and sets `mesh.sigma` to `sigma_nodes.nominal_table(K)`; a 2-D run keeps `mesh.sigma_nodes = None`. `mode.sigma_mean` needs `one_table`, and `readers._apply_max_levels` refuses cutting a mesh with `sigma_nodes`.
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
| `u`, `v` | `mode.var_u`, `var_v`; else `u`, `v`; else in 2-D `u_surface`, `v_surface`; in a projection first `u_EAST`, `v_NORTH`; half a pair is refused | elements, layers |
| `w` | `mode.var_w` or `omega`, positive up in the files | nodes, levels |
| `eta` | `mode.var_eta` or `zeta` | nodes |
| `dry_nodes` | `1 - wet_nodes` | nodes |
| sampled names, `var_az`, `var_kh`, `var_kh_zonal`, `var_kh_meridional` | the same name | nodes |

Fields are placed by the names of their dimensions, so a variable on the elements cannot be taken for one on the nodes. The step is the sigma step of the core
(`ds/dt = W / H`); `omega` is the flow through a level in m/s (`mod_lag.F` divides it by the depth), not a rate as its unit says.
Files whose title says `Average output file!` get `cell_methods: time: mean` on `u`, which gives the common warning about means taken as snapshots.

`_sigma.layer_mean(field, sigma)` is the mean weighted by the thickness of the layers; `fesomc.py` uses it too.

## w from continuity (`_continuity.py`)

- `boxes(...)` once per mesh (`FvcomGrid.boxes`, only with `mode.w_source: continuity`): the box around a node is bounded by the lines from the middles of the edges to the centres of the triangles, as the
  tracer box of the model. The thickness of a layer in a triangle is the mean share of its three nodes times the mean of `h + zeta`.
- `w_from_continuity` sums the gain of the boxes from the surface down and gives every layer its share of the gain of the whole column: `w = f - levels * f[-1]`. That is the rise of the surface divided by the
  shares, so no second record of `zeta` is read, w is 0 at both ends, and an error of the balance of the files is spread by the thickness. `vertvl_edge.F` spreads it evenly over the levels; by share the result lies nearer to `omega` of the Gulf of Maine.
- *Edge of the mesh:* the files do not tell the coast from the open boundary. At a node on the edge the water through the edge is counted where that leaves less than `OPEN` (0.4) of the sum of the layers' gains and losses.
- All layers are read, also with `mode.max_levels`: the sum needs them.

## Wind and ice as streams (`_ice.py`)

`FvcomReader` is a `NodeStreams`. `elements_with_ice` repeats the mask of the model (`mod_ice2d.F`, `ISICEC`): two of the three nodes and the mean of the three have ice, or the element moves. `STREAM_ICE` = `vice`,
`vsno`: opened where the files hold them, for the least mass. In a pure-ice run (`mode.var_u: uuice`), `open_dataset` opens `aice` (and `STREAM_ICE` where present), `probe_uv_layout` returns `"node"`, and `read_velocities` averages the ice speeds onto the nodes weighted by `element_areas * elements_with_ice`. Tests: `tests/test_sigma_sea_ice.py`.

## `viscofh`

`viscofh` is the deformation times the area (`mod_main.F`, `viscofh.F`); the tracer equations multiply it by `FACT * NN_HVC`, for salt and heat without the Prandtl number of the momentum. So `_check_diffusion` asks for
`numerics.diffusion.var_kh_factor`, the coefficient of the namelist, even when it is 1.

## Tests

`tests/test_fvcom_reader.py`, files from `tests/_fvcom_files.py` (`write`: the layout of `mod_ncdio.F`; `write_fesomc`: the same flow as a FESOM-C file). The
main check compares the tracks of the two. Per-node sigma levels: `tests/test_fvcom_node_levels.py` (whole runs, files from `tests/_node_levels.py`) and
`tests/test_sigma_nodes.py` (kernels and steps). w from continuity: `tests/test_fvcom_continuity.py`. Modules: `tests/test_sigma_modules.py`, `tests/test_sigma_icebergs.py`; varying mixing: `tests/test_sigma_hastings.py`.
