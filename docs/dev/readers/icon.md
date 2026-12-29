# Developer notes — readers: ICON-O

> **Covers:** the package `readers/icon/`: output on triangles, each cut into three quadrilaterals, transports rebuilt from the speeds at the cell centres.
> **Index:** [readers.md](../readers.md).
> **Code:** `src/kelp/readers/icon/reader.py:IconReader`, `src/kelp/readers/icon/_grid.py:load_triangles`, `src/kelp/readers/icon/_grid.py:Transfer`, `src/kelp/readers/icon/_grid.py:interfaces`, `src/kelp/readers/icon/_grid.py:build_mesh`, `src/kelp/readers/icon/_declare.py`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

User page: [../../icon.md](../../icon.md). The mesh, the records and the shared rules of the cell sides: [cgrid.md](cgrid.md).

- *Cells:* `load_triangles(path) -> Triangles` takes the corners from the bounds of the cell coordinates, in the grid file and in output alike (`CORNERS`, `CENTRES`: pairs of names, the first pair in the file counts), numbers them with `_tiles.join_corners` and turns every cell counterclockwise. Edge `k` runs from corner `k` to `k + 1`. The published CMIP6 files store the pole as 90.0000025 degrees, hence the limit 90.001.
- *Parts:* part `k` of a triangle has the corners corner `k` (SW), middle of edge `k` (SE), barycentre (NE), middle of edge `k - 1` (NW). There is no common positive direction for the sides of such a mesh, so `QuadGrid.signs` gives the sign of every side of every cell: `[-out_(k-1), +1, -out_k, -1]`, with `out` = +1 where the normal of an edge points out of the triangle.
- *Outer sides* (two halves of an edge): the speed at the edge from `u`, `v` in its two triangles, weighted with the distance of centre and edge over the sum of both. This is how the model gets the speed that carries its water. `normal_velocity` is another field and must not be read in its place.
- *Inner sides:* with `F_k` the transport out through edge `k`, the one from part `k` to part `k + 1` is `(F_(k+1) - F_(k+2)) / 6`, exact for the field of Raviart and Thomas (1977) of lowest order. Each part then has a third of the divergence of the triangle, and with `cell_area` a third of its area the same w. `Transfer.speeds` does both kinds for one level.
- *Water:* `_wet_levels` reads the first record: missing values at any level are land; in a file without any the water goes down to the deepest level with `u` or `v` other than 0 in one of the `uneven_records` (the first record alone can be a state at rest). An edge between water and land is closed, one with a single cell is open (the end of a cut).
- *Levels:* `interfaces` from the centres, `z_(k+1) = 2 c_k - z_k`. `lev_bnds` of the CMIP6 files are not the layers and are not read. Levels cut off at the bottom cannot be seen.
- *Layers at rest*, also for z-star: the files do not say which coordinate ran. The speeds of the run are those of the water, not transport over the thickness at rest; what is left is a small w at the surface.
- *Time:* `variable_files` hands on the time bounds, by which the shared check tells the centred stamps of CMIP6 from those of the model.
- *Dates as numbers:* `_open` turns `day as %Y%m%d.%f`, the axis of the default `mode = 2` of `output_nml`, into seconds since a date, bounds included. xarray does not refuse such units, it returns the numbers, and a run would take them for seconds: every file of this reader must be opened by `_open`.
- *Pole:* five wet cells of the published grid meet at the pole, so a global run needs `mesh.rotation`.
- *Vertical diffusivity (`diffusion.var_az`):* uses `readers/_az.py` (`_AZ = ("A_tracer_v_to", "A_tracer_v_so", "difvho", "difvso")`, `_off_the_interfaces` checking triangle centres and interface depths because axis names are generic `depth`/`depth_2`/`lev`; `check_var_az = staticmethod(check_az)`). In `load_mesh`, `raws` is sorted so the file holding `u` is checked first for the level axis when a separate `difvho` file also has a `lev` axis.
- Tests: `tests/test_icon_reader.py`, `tests/test_var_az_side_readers.py`, files from `tests/_icon_files.py`.
