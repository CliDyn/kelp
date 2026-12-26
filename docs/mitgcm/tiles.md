# MITgcm: grids of several tiles (llc, cubed sphere)

> **Covers:** output on llc grids (ECCO v4 among them) and on the cubed sphere, stored as `tile` or `face`: which files are read, how the tiles are joined, the pole, some tiles alone, messages, what was tested.
> **Does not cover:** a complete recipe for ECCO v4r4 ([ecco_v4r4.md](ecco_v4r4.md)), layers that move with the sea surface ([moving_layers.md](moving_layers.md)).
> **Index of the guide:** [mitgcm.md](../mitgcm.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/readers/_tiles.py`, `src/kelp/readers/mitgcm/_grid.py:load_grid`, `src/kelp/readers/mitgcm/_grid.py:build_mesh`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

## 10. Several tiles

**What to do.** Give the files as they are; no key switches the tiles on. If the tiles hold a pole, as those of the whole
Earth do, set `mesh.rotation: fesom2`. Read the line `mesh layout:` that `kelp info` prints.

### Which files

Every variable of the grid file and of the data files has a dimension called `tile` or `face`. It may stand at any place:

| Source | Dimensions |
|---|---|
| ECCO v4r4 (PO.DAAC, Zenodo) | `(time, k, tile, j, i)`, 13 tiles |
| `xmitgcm`, llc grids | `(time, k, face, j, i)`, 13 faces |
| `xmitgcm`, cubed sphere | `(time, k, j, face, i)`, 6 faces |

- All files of a run have the same tiles in the same order. Where the files number them, KELP compares the numbers.
- Every variable has the size of `hFacC` in each tile. Files in which a tile repeats the sides of its neighbour (one row or
  column more) are refused.
- One file per tile, as older ECCO releases and `pkg/mnc` write them, is not read, nor are raw `.data`/`.meta` files. Open
  raw files with `xmitgcm` (`geometry="llc"` or `"cs"`) and write them to NetCDF or Zarr ([inputs.md](inputs.md) §2).

### How the tiles are joined

No table of neighbours is needed. Two cells are neighbours when they have two corners in common, and two corners are one when
they lie less than 10 m apart.

- **Corners.** They come from `XC_bnds` and `YC_bnds` of the grid file, in the order south-west, south-east, north-east,
  north-west. ECCO files have them. Without them KELP looks for the missing corners of a tile among those of the other tiles.
  Two corners of a cubed sphere are stored by no tile: if a wet cell needs one, the run is refused and the message asks for
  `XC_bnds` and `YC_bnds`.
- **Sides.** A cell stores the speeds of its west and south side. Its east and north side are the west or south side of
  another cell, in the same tile or in another one. Where two tiles are turned against each other, U of one is V of the other;
  KELP takes the right one.
- **Between tiles there is no edge.** A particle passes a joint as it passes any other cell side.

### The pole

On these grids a pole is a corner of cells, and the interpolation cannot work in longitude and latitude there. With
`mesh.rotation: fesom2` the tracks are computed in a rotated frame and written in geographic coordinates
([coordinate_frame.md](../coordinate_frame.md)). Without it a run whose wet cells touch a pole is refused.

### Some tiles alone

Any subset of the tiles will do, for example those around the Arctic. The rim of the set is then an open edge, and particles
that cross it end `OUTSIDE`. Take the same tiles out of the grid file and of all data files:

```python
import xarray as xr

for name in ("grid.nc", "flux.nc", "etan.nc"):
    xr.open_dataset(name, decode_times=False).isel(tile=[2, 5, 6, 7, 10]).to_netcdf("part_" + name)
```

A wet cell at the rim whose east or north side is in no file is left out. If the grid file has no `maskInC`, wet cells at the
rim without a neighbour across their west or south side are left out too, for the reason given in [mitgcm.md](../mitgcm.md) §1.
The layout line counts both.

### What KELP prints

For ECCO v4r4:

```
mesh layout: 13 tiles of 90 x 90 cells (rows x columns), 50 levels, 23 joints with water, 8 of them turned, open where wet at the rim of the set, thicknesses of the grid file (at rest); 0 wet cells left out, whose east or north side, or a corner of it, is not in the file; mesh.moving_layers: rstar
```

Check the number of tiles, and that no wet cells are left out when the set covers the Earth. The refusals stand in
[refusals.md](refusals.md) §8.

### What was tested

- **Real data:** the 13 tiles of ECCO v4r4, for 365 and 180 days, against a second program ([validation.md](validation.md) §9).
- **Synthetic files only:** the layouts that `xmitgcm` writes for llc grids and for the cubed sphere. No real file of these two
  forms was at hand. On your first run with one, compare the tracks near a joint with what you expect.
- Building the mesh of the 13 ECCO tiles takes about 1 s and 230 MB of memory.
