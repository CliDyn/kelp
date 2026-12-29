# Developer notes — readers: MOM6

> **Covers:** the package `readers/mom6/`: regional output on levels in metres, side speeds from the transports of the model.
> **Index:** [readers.md](../readers.md).
> **Code:** `src/kelp/readers/mom6/reader.py:Mom6Reader`, `src/kelp/readers/mom6/reader.py:bring_above_the_floor`, `src/kelp/readers/mom6/_grid.py:load_grid`, `src/kelp/readers/mom6/_grid.py:build_mesh`, `src/kelp/readers/mom6/_declare.py`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

User page: [../../mom6.md](../../mom6.md). The mesh, the records and the shared rules of the cell sides: [cgrid.md](cgrid.md).

- *Grid:* `load_grid(path, zw) -> Grid` reads the static file. `_corner_shift` finds from the places of the corners whether corner `[j, i]` lies south-west or north-east of cell `[j, i]` (symmetric memory, a cut of it, or not symmetric), so no attribute decides. The masks `wet_u`, `wet_v` are required: an open boundary is a side of value 1 with one wet cell. The static file has no levels in depth: `load_mesh` takes them from `z_i` of the files of the velocity, which is why a 3-D mesh needs `data_cfg`.
- *Levels:* `levels_of(depth, zw)`: a lowest layer thinner than a tenth of its level (`THIN`) is left out; its water is counted to the level above by the rule below. `J` is taken from the depth of the mesh; with `uo`, `vo` (not with `umo`, `vmo`) this makes the transport of such a cell too large by `ssh / H` times the share of the depth that is left out. A static file deeper than the last interface is refused: the files were cut in depth.
- *Transports over a step of the bed:* the model brings its transports to levels that are on a side as thick as the mean of its two cells (`MOM_diag_remap.F90`); a side of the mesh ends at the higher bed. `bring_above_the_floor` keeps the share of each level above that bed and lets the rest pass evenly over a layer above it, as thick as the water it came from, at least the lowest level. Tried and dropped: all of it into the lowest layer (speeds of many m/s in thin layers) and an even spread over the column (it moves deep water to the surface). The transport of a column is exact.
- *Moving layers:* `ssh` gives `J = 1 + ssh / H`, `MovingLayers("files", ...)`. The speeds of the run are transport over the side at rest, so no rule for the thickness of a side now is needed; only from `uo`, `vo` the transport is made first, with the mean of the two stretched cells.
- *Checks of a run:* `prepare` refuses mass transports without `mesh.rho0`, prints the part brought up in the first record, and compares the columns with `uo`, `vo` where the files hold them on the same axis (`u_speed`, `v_speed`; a warning above 2 %).
- *2-D:* `refuse_below_the_surface` holds for the velocity and for sampled variables: the first level must begin at 0 m by the interfaces in the files; `zl`, the layers of the model, begin there.
- *Cells left out:* a cell at the edge of the files without its four corners/sides there is not in the mesh, and `layout` counts the wet ones; a wet cell inside with a blank corner (`geolon_c`, `geolat_c`) is refused.
- *Vertical diffusivity (`diffusion.var_az`):* uses `readers/_az.py` (`_AZ = ("Kd_interface", "Kd_heat", "Kd_salt", "difvho", "difvso")`, `_off_the_interfaces` accepting `z_i` and refusing `zi`, `zl`, other `*_i` axes, and `z_l` centres; `check_var_az = staticmethod(check_az)`).
- Tests: `tests/test_mom6_reader.py`, `tests/test_var_az_side_readers.py`, files from `tests/_mom6_files.py`.
