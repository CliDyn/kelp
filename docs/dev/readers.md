# Developer notes — readers (`readers/`)

> **Covers:** the index of the notes on the package `src/kelp/readers/`: which page holds the contract and the traps of
> which reader.
> **Does not cover:** the YAML keys of each reader ([../configuration.md](../configuration.md)) and their load-time
> checks ([config.md](config.md)); how to write a C-grid reader
> ([../writing_a_cgrid_reader.md](../writing_a_cgrid_reader.md)).
> **Code:** `src/kelp/readers/__init__.py:get_reader`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

Developer notes, level 2 — index: [README.md](README.md).

| What | Page |
|---|---|
| The registry, the interface every reader fulfils (`load_mesh`, `open_dataset`, `read_velocities`, the optional hooks), record times and the clock of a run, reader declarations | [readers/interface.md](readers/interface.md) |
| `fesom2.py` and `fesomc.py`: mesh forms, vertical velocity, vector frame; reads of pure sea-ice runs (FESOM2 and HEALPix) | [readers/fesom.md](readers/fesom.md) |
| `fesom14/`: FESOM 1.4, mesh from ASCII files or cell polygons, record times from bounds or schedule | [readers/fesom14.md](readers/fesom14.md) |
| `fvcom/`: FVCOM, `_sigma.py`: the mean over sigma layers | [readers/fvcom.md](readers/fvcom.md) |
| `healpix.py`: dual and pixel mesh, vertical axes, separate stores, compact 3-D reads | [readers/healpix.md](readers/healpix.md) |
| `structured.py`, `_sides.py`, `_raster.py`, `_records.py`, `nemo/`, `mitgcm/`, `lonlat_centre/`: structured grids and C-grids | [readers/cgrid.md](readers/cgrid.md) |
| `mom6/`: MOM6 | [readers/mom6.md](readers/mom6.md) |
| `oceananigans/`: Oceananigans | [readers/oceananigans.md](readers/oceananigans.md) |
| `icon/`: ICON-O, triangles cut into quadrilaterals | [readers/icon.md](readers/icon.md) |
| `roms/`: ROMS and CROCO, layers that follow the bottom, rivers, the clock of the four families of files | [readers/roms.md](readers/roms.md) |
| `streams.py`, `cf_latlon.py`, `_lonlat.py`, `maps.py`, and the stream side of `fesom2.py` and `healpix.py`: auxiliary forcing streams and static user maps | [readers/streams.md](readers/streams.md) |

A new reader starts with the interface page; a reader never brings the name of its model into the code outside
`readers/`.
