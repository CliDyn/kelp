# MITgcm: inputs and preparing files

> **Covers:** `mnc` and `xmitgcm` input forms, grid-file variables and merging split grids, preparing files (box cropping, idealised metre grids), velocity and scalar files, and complete 2-D and 3-D YAML examples.
> **Index of the guide:** [mitgcm.md](../mitgcm.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/readers/mitgcm/reader.py:MitgcmReader`, `src/kelp/readers/mitgcm/_grid.py:load_grid`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

## 2. Inputs

Two file forms are read without any format key:

1. **Joined `pkg/mnc` NetCDF files** — MITgcm's own NetCDF output whose tiles
   have been joined with `gluemncbig` or `gluemnc`, using either the older
   `mnc` names or the names introduced at checkpoint69j.
2. **Datasets written with `xmitgcm`** — NetCDF files or Zarr stores exported
   from raw `.data`/`.meta` (mdsio) output.

Raw `.data`/`.meta` files are not read directly: open them with `xmitgcm` first
(passing `delta_t` so the time axis is in seconds rather than iteration
numbers) and write them to NetCDF or Zarr.

Output of several tiles (llc grids such as ECCO v4, cubed sphere) is read when all tiles stand in one file along a
dimension `tile` or `face` ([tiles.md](tiles.md) §10). ECCO v4r4 has a recipe of its own ([ecco_v4r4.md](ecco_v4r4.md) §12).

### Grid file (`mesh.meshpath`)

`mesh.meshpath` points to **one** NetCDF file or Zarr store (a list is refused; merge the files as below) containing `XG`,
`YG`, `hFacC`, `hFacW`, `hFacS`, `dxG`, `dyG`, `drF`, and `rA` (or `rAc`),
plus optional `maskInC`, interface depths (`RF` or `Zp1`) and, for several tiles, the corners `XC_bnds`, `YC_bnds`. It may be the
velocity file itself when that file carries the grid variables. Variable names
are matched without regard to letter case, so uppercase grid files (`RAC`,
`DXG`, `DYG`, `DRF`, `RF`) are accepted as well.

| Role | `mnc` (before checkpoint69j) | `mnc` (checkpoint69j onward) | `xmitgcm` | Required |
|---|---|---|---|---|
| SW corner longitude (deg, 1-D or 2-D) | `XG` | `xG` | `XG` | yes |
| SW corner latitude (deg, 1-D or 2-D) | `YG` | `yG` | `YG` | yes |
| Open fraction of cells (at rest) | `HFacC` | `hFacC` | `hFacC` | yes |
| Open fraction of west (U) sides (at rest) | `HFacW` | `hFacW` | `hFacW` | yes |
| Open fraction of south (V) sides (at rest) | `HFacS` | `hFacS` | `hFacS` | yes |
| Length of south (V) sides (m) | `dxG` | `dxG` | `dxG` | yes |
| Length of west (U) sides (m) | `dyG` | `dyG` | `dyG` | yes |
| Reference layer thicknesses (m) | `drF` | `drF` | `drF` | yes |
| Horizontal cell area (m^2) | `rA` | `rAc` | `rA` | yes |
| Open-boundary interior mask | `maskInC` | `maskInC` | `maskInC` | optional; without it the first row (and column of a box) is left out |
| Four corners of each cell (deg), order SW, SE, NE, NW | - | - | `XC_bnds`, `YC_bnds` (ECCO files) | optional, used with several tiles only ([tiles.md](tiles.md) §10) |
| Reference layer interfaces (m) | `RF` / `Zp1` | `rF` / `Zp1` | `Zp1` | optional (checked if present) |
| Reference layer centres (m) | `RC` / `Z` | `rC` / `Z` | `Z` | optional (units checked if present) |

**Merging a split grid.** Published `xmitgcm` datasets often place each
variable in its own file, with `hFacC`, `hFacW`, `hFacS`, `dxG`, `dyG`, `drF`,
and `rA` spread across files and marked as non-dimension coordinates. Merge the
grid variables once into a single `grid.nc` before running, calling
`reset_coords()` on each file so `xr.merge` keeps those coordinates as grid
variables:

```python
import xarray as xr

keep = {"xg", "yg", "hfacc", "hfacw", "hfacs", "dxg", "dyg", "drf", "ra", "rac", "rf", "zp1", "rc", "z", "maskinc",
        "xc_bnds", "yc_bnds"}
parts = [xr.open_dataset(f, decode_times=False).reset_coords() for f in files]
xr.merge([d[[v for v in d.variables if v.lower() in keep]] for d in parts], compat="override").to_netcdf("grid.nc")
```

### Preparing files

**A box of a large grid.** `mesh.crop_bbox` is not supported; memory and the
time to read each record (and to blend sampled fields at output records) grow
with the size of the grid in the files, while a 3-D step with
`numerics.temporal_interp: true` blends the velocities only where particles read
them ([performance.md](../performance.md) §1). Cut the grid file and the data
files with the same index ranges; keep all levels:

```python
import xarray as xr

i, j = slice(300, 700), slice(100, 260)
box = dict(XC=i, XG=i, X=i, Xp1=i, YC=j, YG=j, Y=j, Yp1=j)      # xmitgcm and mnc names of the dimensions
for name in ("grid.nc", "UVEL.nc", "VVEL.nc", "THETA.nc"):
    d = xr.open_dataset(name, decode_times=False)
    d = d.isel({k: v for k, v in box.items() if k in d.dims})
    d.attrs = {k: v for k, v in d.attrs.items() if k not in ("Nx", "Ny")}   # mnc: the size of the whole run
    d.to_netcdf("box_" + name)
```

A particle that reaches the edge of the box ends `OUTSIDE`.

**Only `UVELMASS` and `VVELMASS` saved.** Nothing has to be prepared: set `mesh.moving_layers`
and the reader divides them itself ([moving_layers.md](moving_layers.md) §11).

**An idealised run in metres.** The corner coordinates must be degrees. Place the
domain on the equator and divide by the radius of the sphere; the lengths
`dxG`, `dyG` and the area `rA` stay in metres:

```python
import numpy as np
import xarray as xr

deg = np.degrees(1.0 / 6.37e6)                                  # degrees per metre
g = xr.open_dataset("grid.nc").reset_coords()
y_mid = float(g["YG"].mean())
g["XG"], g["YG"] = g["XG"] * deg, (g["YG"] - y_mid) * deg
g[["XG", "YG", "hFacC", "hFacW", "hFacS", "dxG", "dyG", "drF", "rA"]].to_netcdf("grid_deg.nc")
```

If the velocity files carry `XG` and `YG`, convert them there in the same way.
A degree of longitude shrinks with the cosine of the latitude, so distances in x
are wrong by 0.4 % at 5 degrees from the equator and by 1.5 % at 10 degrees (about
550 km and 1100 km); a grid on which half of the cells differ by more than 2 % is
refused. A channel that is periodic in x has open east and west sides after this
([refusals.md](refusals.md) §7).

### Velocity and scalar files (`data.ncinput`, `data.ncinput_v`, `data.ncinput_scalars`)

- **`data.ncinput`** accepts a single NetCDF file or Zarr store, a glob
  pattern, or a list of paths and globs. Files holding each variable are sorted
  by their first timestamp and concatenated lazily along time (one record per
  chunk, and one level per chunk in 2-D). Unrequested variables and unrelated
  files matched by a glob are ignored.
- **`data.ncinput_v`** accepts a path, glob, or list when V lives in separate
  files from U. Leave it unset when V is already in the files of `data.ncinput`.
- **`data.ncinput_scalars`** accepts a path, glob, or list of both when sampled
  variables (`mode.sample_vars`, `statistics.variables`, or primary scalars
  read by physics modules), or `ETAN` for `mesh.moving_layers: rstar`, live in
  separate files from `data.ncinput`. Each
  requested variable is searched in `data.ncinput` first (the main file wins);
  remaining variables are read from the files of `data.ncinput_scalars` that
  hold them, grouped per variable so different variables may be split across
  time in different ways (each file decoded with its own epoch), while files
  holding none of the requested variables are ignored. Every variable read from
  `data.ncinput_scalars` must have the horizontal size of the cell centres
  `(u.shape[-2], v.shape[-1])` (not U's extra column or V's extra row in joined
  `mnc` files) and must match U's timestamps record for record. `kelp info`
  lists variables read from `data.ncinput_scalars` under `Separate files:`.
- **`data.ncinput_w`** is refused: vertical velocity is 0 with `mode.w_source: zero`, else computed from
  the side fluxes ([vertical_and_sampling.md](vertical_and_sampling.md) §4).
- **Velocity names.** The reader detects `UVEL`, `U`, or `uVeltave` for U and
  `VVEL`, `V`, or `vVeltave` for V (case-insensitive). If a file uses other
  names, or holds more than one of those candidates, set `mode.var_u` and
  `mode.var_v`. Where only `UVELMASS` and `VVELMASS` are there, they are taken; they
  need `mesh.moving_layers` ([moving_layers.md](moving_layers.md) §11). One of them beside a
  velocity (`UVELMASS` with `VVEL`) is refused.
- **Sampled variables** (`mode.sample_vars`, `statistics.variables`, and
  primary scalars read by physics modules) are taken by exact name from the
  files of `data.ncinput`, or from `data.ncinput_scalars` when not present in
  `data.ncinput`.
- **Components of vectors at the cell centres are not turned.** A sampled variable comes out as it
  stands in the file. The components of a wind or a stress at the cell centres (such as `EXFuwind` and
  `EXFvwind` of ECCO) point along the axes of the grid, or of the tile, not to the east and north: on a
  tile turned by 180 degrees an eastward wind of 10 m/s is sampled as -10 m/s. Turn them in the files
  before the run, with `CS` and `SN` of the grid file: `east = CS * u - SN * v`, `north = SN * u + CS * v`.
  This does not concern the velocities of the run, nor `vel_u` and `vel_v` in the output, which are east
  and north.
- **Consistent axes.** Every velocity and sampled variable of a run must share
  U's exact time axis and, for 3-D fields, U's vertical levels.
- **Land values.** Closed sides are zeroed from `hFacW` and `hFacS` at read
  time, so land entries in the data files may be `0`, `NaN`, or carry
  `missing_value`. A `NaN` on an open side is refused (at record 0 before any
  output, and on later records when read).

### Example: 2-D run on joined `mnc` state files

```yaml
mode:
  Fdrift2D: true
  Fdrift3D: false
  time_dir: 1.0
  sample_vars: [Temp, S]

numerics:
  dt: 3600.0
  integrator: rk4
  output_freq: 6
  temporal_interp: true

mesh:
  type: mitgcm
  meshpath: path/to/grid.nc

data:
  ncinput: path/to/state.*.nc
  inicloud: particles_2d.dat
  output_path: mitgcm_2d.zarr
  time_averaging: instant

time:
  start_time_idx: 0
  n_steps: 24
```

### Example: 3-D run on `xmitgcm` diagnostics output

```yaml
mode:
  Fdrift2D: false
  Fdrift3D: true
  time_dir: 1.0
  sample_vars: [THETA, SALT]

numerics:
  dt: 3600.0
  integrator: rk4
  output_freq: 6
  temporal_interp: true

mesh:
  type: mitgcm
  meshpath: path/to/grid.nc

data:
  ncinput:
    - path/to/UVEL_2020.nc
    - path/to/THETA_2020.nc
    - path/to/SALT_2020.nc
  ncinput_v: path/to/VVEL_2020.nc
  inicloud: particles_3d.dat
  output_path: mitgcm_3d.zarr
  time_averaging: mean

time:
  start_time_idx: 0
  n_steps: 24
```

A commented 3-D template is also shipped in `examples/config_mitgcm.yaml`.
