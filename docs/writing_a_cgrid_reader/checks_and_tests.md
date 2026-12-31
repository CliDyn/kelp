# Writing a C-grid reader: checks, refusals, and the contract test

> **Covers:** what `check_side_grid` finds and cannot find, options refused by `side_checks.refuse_run`, configuration keys the reader must handle or refuse itself, and the contract test template.
> **Index of the guide:** [writing_a_cgrid_reader.md](../writing_a_cgrid_reader.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/core/side_grid.py:check_side_grid`, `src/kelp/side_checks.py:refuse_run`, `src/kelp/side_checks.py:check_layout`, `src/kelp/numerics/side_velocity.py:apply_side_kicks`, `src/kelp/engine/coast.py:stopped_on_the_way`, `tests/_side_reader.py:SideReader`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

## 12. What the checks find and what they cannot find

`check_side_grid(sides, elem_nodes)` catches structural bugs at mesh load:

- wrong array shapes or dtypes, or `n_wet` out of range;
- dry cells placed before wet cells, non-zero levels in dry cells, or dry cells with side ids other than `-1` or signs other than `0`;
- non-positive or non-finite `side_width` or `cell_area` on wet cells;
- a wet cell without four different corner nodes, such as a triangle with a repeated corner;
- a side belonging to zero or more than two wet cells;
- two wet cells sharing a side id whose corner nodes for that side do not match (catches swapped W/E, S/N, x/y sides, or wrong corner winding);
- two wet cells sharing a side id with the same outward sign (catches a missing `-1` across a fold or joint, or a single flipped sign);
- two distinct side ids lying on the same two corner nodes when at least one is not marked in `sides.closed_sides`;
- invalid `zw`, `cell_bottom_e3`, `side_kb`, or zero `side_e3` on a side open between two wet cells at that level;
- with `TerrainSides`: a wet cell without all layers, a thickness of a cell that is not above 0, an open side with a layer of no thickness.

`check_side_grid` **cannot** see a mistake that leaves the topology consistent. The run then ends normally with wrong tracks. Examples:

1. **All signs of one axis reversed**, or all signs of both. The outward signs across every shared side stay opposite, and the particles move backwards along that axis. A uniform flow in each direction shows it.
2. **Record order disagreeing with the mesh.** Gathering `u` in a different order than `used`, swapping the U and V arrays, or gathering scalars in a different cell order than `elem_nodes`. A solid-body rotation shows it, and a scalar that holds the cell's own position.
3. **Widths of the U and V sides exchanged.** Visible where cells are not square: a flow whose transport is known, for example along a channel at high latitude.
4. **Partial bottom cells left at the full layer thickness**, or a `w` of the reader's own with the wrong sign. A flow that converges at a known rate shows both through the depth of a particle.

Only integration tests against flows with known analytic solutions (such as solid-body rotation from a streamfunction, uniform translation in four directions across every joint, and a divergent flow with analytic `w` and depth evolution) catch these errors.

---

## 13. Options refused on a side-velocity mesh

`kelp.side_checks.refuse_run(config, reader, mesh)` (called before any output by `run_tracking`, `kelp info`, and `FlowSampler`) enforces the allow-list for `numerics.uv_interp: side`:

- **Integrators & time:** only `euler`, `rk2`, `rk4`, and `temporal_reconstruction: linear` (`rk45` and `pchip` are refused).
- **Diffusion:** `uniform` horizontal diffusion (isotropic in 3-D with `cell_metres != "porous"`, rejecting kicks onto or across land or below the bed via `stopped_on_the_way`), 3-D `hastings1970` (with `var_kh` per `ReaderDeclaration.var_kh` or isotropic constant `Kh`, ending no particle), and 3-D `A_z` (`az_const` always; `var_az` per `ReaderDeclaration.var_az`). Refused: `em`, `m1`, unequal 3-D `Kh`, 3-D diffusion with `porous` ([nemo/vertical_and_mixing.md](../nemo/vertical_and_mixing.md) section 4b, [beaching.md](../beaching.md) section 7).
- **Beaching:** requires `on_failure` in `criteria` (with optional `coastal_element`/`stochastic`); takes `depth` with `dry_mask_var` only (one value per cell, above 0.5 where it is dry: make it in `open_dataset` when the model has the mask the other way round); refuses `use_eta` and `zone_depth` ([beaching.md](../beaching.md) §6; coastal flags come from `SideGrid.closed_sides`).
- **Search, vertical, levels:** refuses 3-D `mode.max_levels` below the number of interfaces, and 3-D runs without `sides.vertical`; on layers that follow the bottom also `mode.sigma_layer` and `mode.sigma_mean`. `uv_interp` is set to `"side"` automatically; any other value is refused. `elem_search: walk` runs in both 2-D and 3-D ([localization.md](../localization.md) section 7). `mode.uv_vertical: linear` runs in 3-D for every reader, from `sides.vertical` alone ([vertical/uv_in_depth.md](../vertical/uv_in_depth.md) §2.1, *Cell sides*).
- **Physics modules:** inherited automatically via the capability table and `tracking._end_on_land` / `engine/coast.py` (with non-ice fields refused on `SideStreams`, [aux_streams.md](../aux_streams.md) §3). For the full 2-D and 3-D module table, bed/coast behaviour, and module-specific refusals, see [cgrid_modules.md](../cgrid_modules.md).

---

## 14. Configuration keys the reader must handle or refuse itself

The core validates generic configuration syntax and passes several keys through to the reader without acting on them. A reader that does not support these keys must inspect and refuse them explicitly, or they will be ignored silently:

- **`mesh.rotation`**: rotate corner nodes into the tracking frame before building the mesh and set `mesh.rotation_angles`, or raise `ValueError` if unsupported.
- **`mesh.crop_bbox`**: crop the grid or refuse if unsupported.
- **`data.ncinput_v`** and **`data.ncinput_w`**: open them if used, or raise `ValueError` in `open_dataset` (for example, refuse `w_path` when `w` is computed from continuity).
- **`mode.var_u`** and **`mode.var_v`** (and `mode.var_eta` / `mode.var_w` if applicable): honour explicit overrides and raise `KeyError` if a named variable is missing, rather than falling back silently.

`data.ncinput_u` is checked by `kelp.readers._open_run_dataset`: if the reader's `open_dataset` signature does not accept `u_path`, setting `data.ncinput_u` is refused automatically.

---

## 15. Contract test and template

For a concrete package reader that needs no model-specific `mesh:` options and lives entirely in one folder plus one row of `kelp.readers._KNOWN_READERS`, see `src/kelp/readers/lonlat_centre/`; with one such option, `src/kelp/readers/mitgcm/` (`_declare.py`, `_grid.py`, `reader.py`).

Copy `tests/_side_reader.py` as a starting template (it numbers the sides again for every record; keep them in `mesh.reader_data` instead, [records.md](records.md) §9) and mirror `tests/test_side_reader_contract.py` for a C-grid reader.

- `tests/_side_reader.py` implements a minimal reader (`SideReader` + `DECLARATION`) for a 4-tile mosaic with U on west sides and V on south sides, covering fold-like joints (sign `-1`), rotated joints where a tile's x-side meets another tile's y-side, closed shore, open edges, and 3-D partial bottom cells.
- `src/kelp/readers/_raster.py` and `src/kelp/readers/_records.py` hold what the readers of the package share for one raster of cells and for files along time ([mesh.md](mesh.md) §1).
- `tests/test_side_reader_contract.py` registers the reader under two names unknown to the core and verifies solid-body rotation in 2-D and 3-D, `elem_search: walk`, uniform flow in four directions, shore vs open-edge behaviour, analytic vertical sinking in a divergent flow, cell scalar sampling, `kelp run` with statistics, cut-and-resume, `velocity_float32`, `prefetch_size`, `kelp info`, `FlowSampler`, `utils/seed_by_transport.py`, pre-output refusals, and deliberate reader mutants (swapped sides, dropped signs, all signs reversed, rolled side or cell order).

Run both the contract suite and the import boundary test (which checks that no model name leaks outside `src/kelp/readers/` and nothing outside `readers/` accesses `mesh.reader_data`):

```bash
python -m pytest tests/test_side_reader_contract.py tests/test_import_boundaries.py
```

## 16. Files to test a reader with

The contract test knows the flow and hands it to the core. The files of a model add mistakes of their own, and one tidy test file does not show them. Write these small files too, each with
the answer known in advance:

| File | Mistake it shows |
|---|---|
| Water everywhere, no land at the surface | a land mask taken from the first field that has missing values, or an edge of the box taken for a coast |
| Water that flows to the east alone, `v` = 0 everywhere; the same to the north | a zero speed taken for land or for "no value" |
| `0` on land and below the sea floor in place of missing values; missing values | a sea floor in the wrong place, or land with water in it |
| Water at rest in one column or one layer of the first record, that moves in a later one | a mask made from the speeds of one record |
| A value missing in a later record where the first one has a number | a hole that enters the speeds without a word. Refuse it, with the name of the variable and the record |
| Longitudes of 0 to 360, a box over 180 degrees, latitudes from north to south | cells at the wrong place, or turned over |
| Records in several files, one of them twice, one missing | a record used twice, or a gap that is bridged |
| Calendars without leap days and with 360 days, a time axis without the attribute `calendar` | dates that drift away from those of the model |
| Speeds in `cm s-1`, or without `units` | tracks 100 times too long |
| Speeds that are packed (`scale_factor`) or stored as float32 | rounded or unscaled speeds |
| A cell with a missing corner, a grid without its last row | a side without a partner that nobody notices |

Then read one real file of the model, and compare: the speeds at the start of the tracks (`vel_u`, `vel_v`) with those of the file, the sampled temperature with the value of the cell, the
places of the coast with a map, and a run forward and back with its start. A test that passes at once proves little: put the mistake into the reader and see the test fail.
