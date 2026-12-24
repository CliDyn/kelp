# MITgcm support (exact Arakawa C-grid path)

> **Covers:** tracking on native MITgcm output (`mesh.type: mitgcm`) on one face of a longitude-latitude or curvilinear grid with fixed z-levels: how the grid maps onto cell sides, the two input forms and complete 2-D and 3-D configurations, grid-file variable names, time stamps, the vertical treatment, scalar sampling, physics modules, limits, all reader refusals, and what was checked.
> **Does not cover:** the general option reference (see `configuration.md`), the side-flux interpolation formulas (see `velocity_interpolation.md` §8), the physics-module rules shared by every C-grid mesh (see `nemo.md` §5b), writing another C-grid reader (see `writing_a_cgrid_reader.md`), or MITgcm file preparation recipes (skill `kelp-mitgcm`).
> **Code:** `src/kelp/readers/mitgcm/reader.py:MitgcmReader`, `src/kelp/readers/mitgcm/_grid.py:load_grid`, `src/kelp/readers/mitgcm/_grid.py:build_mesh`, `src/kelp/readers/mitgcm/_declare.py`, `src/kelp/numerics/side_velocity.py:interp_side_velocity_3d`, `src/kelp/numerics/side_velocity.py:side_step_3d`, `src/kelp/side_checks.py:refuse_run`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

## 1. What the path does

`mesh.type: mitgcm` reads a structured longitude-latitude, stretched, or rotated
single-face MITgcm grid as an unstructured mesh of quadrilateral cells with the
normal velocities U and V on the cell sides (`numerics.uv_interp: side` is set
automatically from `mesh.type: mitgcm`, with no extra option). Nothing is
averaged onto cell centres and no vector rotation is needed:

- **Mesh.** Corner nodes are the grid corners `XG` and `YG`. Cell `(j, i)` has
  corner `(j, i)` at its south-west corner, `U (j, i)` on its west side, and
  `V (j, i)` on its south side. The mesh holds every wet cell that has all four
  sides, followed by one ring of dry land cells around the wet region (excluding
  pole cells and non-convex quadrilaterals).
- **Flux interpolation.** Inside each cell, particles move in index space from
  the model's side transports `U * dyG * drF * hFacW` and
  `V * dxG * drF * hFacS`, using the model's face lengths and areas
  (`velocity_interpolation.md` §8, `nemo.md` §1). Flow through a closed side is
  zero.
- **2-D and 3-D.** 2-D runs (`mode.Fdrift2D: true`) track on the top level.
  3-D runs (`mode.Fdrift3D: true`) track on fixed z-levels with partial bottom
  cells (`hFacC`, `hFacW`, `hFacS` at rest).
- **Regional boxes and global grids.** Periodicity in longitude is recognised
  automatically from the grid file without a configuration key: if the
  great-circle distance from the last corner column to the first matches
  `dxG[:, -1]` within 2 % and leads onward rather than back across the domain,
  the last column shares its eastern sides and corners with the first column.
  Otherwise the domain is open in longitude. All grid and velocity arrays are
  cut to the `(ny, nx)` size of `hFacC` (even when joined `mnc` files carry an
  extra column and row, because that extra slice holds values from the opposite
  side of the domain). Consequently, the last row of cells never has a known
  north side and is left out; on a non-periodic box, the last column has no
  known east side and is left out as well. The layout line printed by
  `kelp info` and written to the output attribute `mesh_layout` states the
  grid size, periodicity, and how many wet cells were left out.
- **Open boundaries.** Where the grid file carries `maskInC` (runs with
  `pkg/obcs`), water cells with `maskInC == 0` lie outside the open boundary
  and are omitted from the mesh (not added to the dry ring). A particle that
  crosses an open boundary leaves the mesh and ends `OUTSIDE` (`OUT_OF_BOUNDS`
  or `INTERPOLATION_FAILED` if a Runge-Kutta stage leaves first).
- **Land.** Land has zero velocity, and no flow crosses a closed side. A step of
  finite length can still cut the corner of a coast: in runs of 44 days with 5000
  particles this happened to none at the surface and to 1-3 in 3-D; it is more
  frequent for seeds placed exactly on a coastal side (12 % in 10 days). Without a
  physics module and without beaching such a particle stays `ALIVE` with zero
  velocity; with a physics module (and beaching off), any step ending on land
  ends the particle `OUTSIDE` at its step-start position; with `numerics.beaching`
  enabled (`criteria: [on_failure]`), it strands as `BEACHED` at its step-start
  position instead (`beaching.md` §6). The dry-ring, closed-side, and coast rules
  are the same as on every C-grid mesh (`nemo.md` §1 and §5b).
- **Geometry check and poles.** Corner distances (on a sphere of radius
  6 370 km) are checked against `dxG` and `dyG` at mesh load (median relative
  difference below 2 %), which catches Cartesian grids, index coordinates, and
  mismatched grid files. If any wet cell touches or spans a pole of the run's
  frame, the load is refused: set `mesh.rotation: fesom2` (or custom Euler
  angles `[alpha, beta, gamma]`) to rotate the corner points away from the
  poles. Velocities remain normal to cell sides in the rotated frame and
  trajectory output is always geographic (`coordinate_frame.md`).
- **Integrators.** Euler, RK2, and RK4, discrete or time-interpolated
  (`numerics.temporal_interp: true`), forward or backward.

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

### Grid file (`mesh.meshpath`)

`mesh.meshpath` points to **one** NetCDF file or Zarr store containing `XG`,
`YG`, `hFacC`, `hFacW`, `hFacS`, `dxG`, `dyG`, `drF`, and `rA` (or `rAc`),
plus optional `maskInC` and interface depths (`RF` or `Zp1`). It may be the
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
| Open-boundary interior mask | `maskInC` | `maskInC` | `maskInC` | optional |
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

keep = {"xg", "yg", "hfacc", "hfacw", "hfacs", "dxg", "dyg", "drf", "ra", "rac", "rf", "zp1", "rc", "z", "maskinc"}
parts = [xr.open_dataset(f, decode_times=False).reset_coords() for f in files]
xr.merge([d[[v for v in d.variables if v.lower() in keep]] for d in parts], compat="override").to_netcdf("grid.nc")
```

### Preparing files

**A box of a large grid.** `mesh.crop_bbox` is not supported, and a 3-D step
with `numerics.temporal_interp: true` costs time in proportion to the whole grid
in the files, whatever the number of particles (about 0.5 s with 4 threads for
1128 x 336 cells and 51 levels). Cut the grid file and the data files with the
same index ranges; keep all levels:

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

**Only `UVELMASS` and `VVELMASS` saved.** They are the velocity times the open
fraction of the side. Divide them by the `hFacW` and `hFacS` of the grid file
where these are above zero, and store the result as `UVEL` and `VVEL`. The reader
multiplies by the same fractions again, so its side transports are those of the
model, also in a run with a moving free surface:

```python
import xarray as xr

u = xr.open_dataset("UVELMASS.nc", decode_times=False)["UVELMASS"]
hw = xr.open_dataset("grid.nc")["hFacW"].reset_coords(drop=True)
(u / hw.where(hw > 0)).fillna(0.0).rename("UVEL").to_netcdf("UVEL.nc")    # the same for V with hFacS
```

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
(§7).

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
  read by physics modules) live in separate files from `data.ncinput`. Each
  requested variable is searched in `data.ncinput` first (the main file wins);
  remaining variables are read from the files of `data.ncinput_scalars` that
  hold them, grouped per variable so different variables may be split across
  time in different ways (each file decoded with its own epoch), while files
  holding none of the requested variables are ignored. Every variable read from
  `data.ncinput_scalars` must have the horizontal size of the cell centres
  `(u.shape[-2], v.shape[-1])` (not U's extra column or V's extra row in joined
  `mnc` files) and must match U's timestamps record for record. `kelp info`
  lists variables read from `data.ncinput_scalars` under `Separate files:`.
- **`data.ncinput_w`** is refused: vertical velocity is always computed from
  the side fluxes (§4).
- **Velocity names.** The reader detects `UVEL`, `U`, or `uVeltave` for U and
  `VVEL`, `V`, or `vVeltave` for V (case-insensitive). If a file uses other
  names, or holds more than one of those candidates, set `mode.var_u` and
  `mode.var_v`. `UVELMASS` and `VVELMASS` are refused as velocities (both
  automatically and when set explicitly) because they already contain `hFac`.
- **Sampled variables** (`mode.sample_vars`, `statistics.variables`, and
  primary scalars read by physics modules) are taken by exact name from the
  files of `data.ncinput`, or from `data.ncinput_scalars` when not present in
  `data.ncinput`.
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

## 3. Time stamps

- **Diagnostics averages vs. snapshots.** MITgcm stamps `pkg/diagnostics` time
  averages at the **end** of the averaging interval, without writing time
  bounds. When `data.time_averaging` is omitted, `mesh.type: mitgcm` defaults
  to `mean` (shifting every timestamp back by half an interval to the window
  midpoint) and emits a warning stating that averages are stamped at the end of
  the interval and advising `data.time_averaging: instant` for state files and
  snapshots. Always set `data.time_averaging` explicitly.
- **Stamp options.** `data.time_stamp`, `data.time_window`, and
  `data.time_offset` work as for every other reader (`configuration/data.md` §5,
  `io_and_time/time_axis.md` §3). Use them in place of `data.time_averaging` for
  post-processed datasets stamped at the start or centre of calendar months or
  other intervals.
- **Files without a calendar.** Time axes with bare units (`s`, `seconds`) and
  no reference date remain numeric seconds on the run clock.
- **Iteration numbers from `xmitgcm`.** Opening raw MITgcm output in `xmitgcm`
  without `delta_t` writes the model iteration numbers as `time`. When `time`
  is numeric and equals the file's `iter` variable (for two or more records),
  the reader emits a `RuntimeWarning` telling you to reopen the run with
  `delta_t` and rewrite the files.
- **Start of a run.** Under `mean` a run from `start_time_idx: 0` begins at the
  centre of the first window, half an interval before the first stamp, and can go
  on to the centre of the last window.
- **One record, or a run longer than the files.** Under
  `time.on_exhausted: stop` (the default) a run ends with the forcing, so a file
  with a single record gives no trajectory. To track in a steady flow, or to
  repeat the records, set `time.on_exhausted: cycle` and `numerics.dt`. A backward
  run starts from a late record: with `start_time_idx: 0` nothing lies before it.
- **Multi-file epochs.** Each file of a glob or list is decoded with its own
  epoch and calendar before concatenation; the joined timestamps of every
  variable must strictly increase and must match U's timestamps record for
  record.

## 4. Vertical (3-D, `mode.Fdrift3D: true`)

- **Levels and partial bottom cells.** Reference interface depths are
  `zw = [0, cumsum(drF)]` in metres, positive down. Each cell's bottom layer
  has thickness `hFacC[kb] * drF[kb]` and each open side's lowest open layer
  has thickness `hFacW[kb] * drF[kb]` or `hFacS[kb] * drF[kb]`, using the
  `shrunk` depth convention (`cell_metres = "shrunk"`). Particles step in the
  fractional level coordinate `s`, exactly as described in `nemo.md` §4.
- **Vertical velocity W.** W is never read from the files (`data.ncinput_w`,
  `mode.var_w`, `mode.var_eta`, and `mode.w_positive` other than `auto` are
  refused). At every 3-D record, the reader computes W from discrete continuity
  of the open-side fluxes `U * dyG * drF * hFacW` and `V * dxG * drF * hFacS`
  integrated upward from `W = 0` at each column's floor and divided by `rA`,
  negated to KELP's positive-down convention.
- **No free-surface motion.** The grid file holds `hFacC`, `hFacW`, and `hFacS`
  at rest, and the reader does not track a moving free surface
  (`nonlinFreeSurf > 0` or `select_rStar > 0`). On output from a run with a
  moving free surface, transports differ from the model's by roughly
  `eta / drF[0]` (surface-level nonlinear free surface) or `eta / H` (`r*`),
  and W near the surface carries a small error. Every run's `mesh layout` line
  records `layer thicknesses at rest`.
- **Levels required.** A 3-D run requires all `K` levels of the grid file; a
  subset of levels is refused. A 2-D run uses the top level only
  (`mode.sigma_layer` other than `null`/`0` and `mode.sigma_mean: true` are
  refused), and accepts either full 3-D velocity files or surface-only files
  (level 1, size-1 vertical axis, or no vertical axis).
- **3-D mixing.** Uniform isotropic horizontal mixing (`diffusion.scheme:
  uniform`, `kh_zonal == kh_meridional`) and vertical mixing with a constant
  diffusivity (`diffusion.az_enabled: true`, `diffusion.az_const`) run in 3-D
  under the same wet-column, kick-rejection, surfaced-particle, and
  kick-length-warning rules as NEMO `cgrid` (`nemo.md` Section 4b). Reading a 3-D
  diffusivity field (`diffusion.var_az`) is refused for `mesh.type: mitgcm`
  (Sections 7 and 8).

## 5. Output and sampling

**Longitudes.** `lon` is written in -180 .. 180 whatever the range of the grid,
and `release_lon` as it stands in the seed file. Wrap a difference of the two:
`(lon - release_lon + 180) % 360 - 180`. The first record is one output interval
after the release; the release position is in `release_lon`, `release_lat` and
`release_z` (`io_and_time/output.md` §5.3).


`mode.sample_vars` (as well as `statistics.variables` and primary scalars read
by physics modules) returns the containing cell's value in the particle's layer
(2-D: the top layer), with no horizontal interpolation between cells, and `NaN`
on land, below the column floor, and outside the mesh (`nemo.md` §5,
`field_sampling.md`).

- Sampled variables must sit at **cell centres** (not sharing the x dimension
  of U or the y dimension of V) and either carry the same vertical layers as U
  or have no vertical dimension.
- Surface diagnostics from `pkg/diagnostics` stored as 4-D arrays with a
  singleton vertical dimension `(T, Zd000001, Y, X)` are accepted when
  `diag_levels` is absent or equals `1`.
- Variables on cell sides or corners (`UVEL`, `VVEL`), on vertical interfaces
  (`WVEL`), or on a single non-surface level are refused.
- **Equation of state.** Most MITgcm runs write potential temperature and
  practical salinity (`data.ts_convention: eos80`, the default). If the model
  ran with TEOS-10 Conservative Temperature and Absolute Salinity, set
  `data.ts_convention: teos10` (`configuration/data.md` §5) when using
  `statistics.derived` or seawater physics modules.

## 6. Physics modules

Physics modules (`modules:`) follow the exact same rules and allow-list as on
every other Arakawa C-grid (side-velocity) mesh -- see `nemo.md` §5b for the
supported 3-D and 2-D modules (`buoyancy`, `dvm`, `biofouling`,
`regulated_sinking`, `bgc_traits`, `windage`, `stokes` (`source: waves`),
`oil`, `sea_ice` (`mode: two_state`), and `iceberg` in 3-D; `windage`, `stokes`,
`bgc_traits`, `oil`, `sea_ice` (`mode: pure` and `mode: two_state`), and
`iceberg` in 2-D), cell-scalar sampling at the bed, the 1 mm bed clearance and
staircase floor behaviour (including how waves and wind can lift a particle at
the bed over a bottom step), and the coast rule (ending particles pushed onto
land as `OUTSIDE`, stranding them as `BEACHED` with `numerics.beaching`,
`beaching.md` §6, or sliding icebergs along closed sides and exiting them
through open edges). For sea-ice variable names (`SIuice`, `SIvice`, `SIarea`,
`SIheff`) and YAML examples, see `sea_ice/cgrid.md` §14; for oil spills on
MITgcm with wind, waves, and ice, see `oil/setup.md` §6.5; for icebergs on
MITgcm (verified on synthetic files), including a YAML configuration, cell-floor
grounding with elevation 0 m, open edges, and velocity record-interval checks,
see `iceberg.md` and `iceberg/inputs.md` §7.

Auxiliary forcing streams (`data.aux_streams`) on a MITgcm run accept
`reader: cf_latlon` (wind, waves, radiation) and `reader: mitgcm` for sea ice
on the run's own mesh (`aux_streams.md` §3, `sea_ice/cgrid.md` §14); other
fields on a `reader: mitgcm` stream are refused.

## 7. Limits

Refused by the MITgcm reader:

- grids with several faces or tiles (`face` or `tile` dimension: cubed sphere,
  llc);
- one tile of a multi-tile run (`Nx > nx` or `Ny > ny`: join the tiles first);
- Cartesian grids and index coordinates (`XG`, `YG` must be longitudes and
  latitudes in degrees matching `dxG`, `dyG`);
- pressure coordinates (`Pa`/`pascal`, or `RF`/`Zp1` not starting at 0 or not
  matching `drF`);
- ice shelves (partial cells anywhere above the lowest open level of `hFacC`,
  `hFacW`, or `hFacS`);
- time-varying grid files (`hFacC`/`hFacW`/`hFacS` with more than one record);
- `mesh.crop_bbox` (cut the NetCDF/Zarr files beforehand);
- `UVELMASS` and `VVELMASS` as velocities;
- `data.ncinput_w`, `mode.var_w`, `mode.var_eta`, `mode.w_positive` other than
  `auto`, `mode.sigma_layer` other than `null`/`0`, and `mode.sigma_mean: true`;
- `diffusion.var_az` (use constant `diffusion.az_const` instead: the value of
  MITgcm vertical-diffusivity diagnostics at the sea floor is not established);
- a subset of levels in 3-D, or a single non-surface level in 2-D;
- raw `.data`/`.meta` files (convert with `xmitgcm` first).

Also refused on every C-grid (side-velocity) mesh: beaching
without `on_failure` in `criteria` or with `depth` / `use_eta` /
`dry_mask_var` / `zone_depth` (`beaching.md` §6), unequal `kh_zonal` and
`kh_meridional` in 3-D, `em`/`m1` horizontal diffusion, `rk45`, `pchip`
temporal reconstruction, `elem_search: walk` in 3-D, `mode.uv_vertical: linear`,
cutting `mode.max_levels` in 3-D, `iceberg` with diffusion or another module or
`boundaries_as_coast: true`, and `data.aux_streams` with `reader: mitgcm`
for fields other than sea ice (see `nemo.md` §4b, §5b, and §6, `iceberg.md` §12,
`sea_ice/cgrid.md` §14, and `writing_a_cgrid_reader.md` §13). Uniform isotropic
horizontal mixing (`kh_zonal == kh_meridional`), constant vertical mixing
(`diffusion.az_const`), beaching (`criteria: [on_failure]`, optionally with
`coastal_element` or `stochastic`), `windage` / `stokes` (`source: waves`) in
3-D, `oil` in 2-D and 3-D, `sea_ice` (`mode: pure` in 2-D, `mode: two_state` in
2-D and 3-D), and `iceberg` (2-D and 3-D, forward, diffusion off, verified on
synthetic files) are supported (`nemo.md` §4b, §5b, `beaching.md` §6,
`oil/setup.md` §6.5, `sea_ice/cgrid.md` §14, `iceberg/inputs.md` §7).

Accepted with caveats:

- a moving free surface (`nonlinFreeSurf > 0` or `select_rStar > 0`) uses
  thicknesses at rest (§4);
- an idealised channel whose MITgcm domain is periodic in longitude but does
  not go round the globe is read as open at its east and west sides, so
  particles that reach an edge end `OUTSIDE`.

## 8. Refusals

Every refusal below stops `kelp info` and `kelp run` before any output file is
created, except a `NaN` on an open side in a record after record 0, which stops
when that record is read.

### Grid-file refusals (`load_grid` / `build_mesh`)

| Message | Cause | Remedy |
|---|---|---|
| `MITgcm grid: the dimension '<d>': grids of several faces or tiles (cubed sphere, llc) are not supported` | Grid file has a `face` or `tile` dimension. | Only single-face lon-lat or curvilinear grids are supported. |
| `MITgcm grid: <path> has no <vars>; it holds <present>` | One or more of `XG, YG, hFacC, hFacW, hFacS, dxG, dyG, drF, rA/rAc` is absent from `mesh.meshpath`. | Point `mesh.meshpath` at a complete grid file, or merge split grid variables (§2). |
| `MITgcm grid: <path> holds <nx> x <ny> of the <Nx> x <Ny> cells, one tile of the run: join the tiles with gluemncbig` | Global attributes `Nx` or `Ny` exceed the array size in `mesh.meshpath`. | Join all `mnc` tiles with `gluemncbig` (or `gluemnc`) before running. |
| `MITgcm grid: <name> has <n> records; the reader takes the layers at rest: give a grid file with one record` | A grid variable carries a time dimension with more than one record. | Supply a static grid file with thicknesses at rest (no time dimension or length 1). |
| `MITgcm grid: <name> is in <units>: pressure coordinates are not supported, the layers must be depths in metres` | `Z`, `RC`, `RF`, or `Zp1` has `units` `Pa` or `pascal`. | Only z-coordinate ocean runs (metres) are supported. |
| `MITgcm grid: the interfaces <name> = ... do not start at 0 or do not fit the layers drF (sum ... m): pressure coordinates and a cut of the levels are not supported` | `RF` or `Zp1` does not start at `0`, does not have `len(drF) + 1` entries, or its differences disagree with `drF` by more than 1 %. | Provide the full z-level grid starting at the surface (`0 m`) with matching `drF` and `RF`/`Zp1`. |
| `MITgcm grid: YG reaches <val>, no latitude: a Cartesian grid, index coordinates, or the grid of another run; ...` | `|YG|` exceeds 90 degrees (for example Cartesian metres or grid indices). | Only geographic lon-lat/curvilinear grids in degrees are supported. |
| `MITgcm grid: the distances between the corners differ from dyG by <ey> and from dxG by <ex> of them (medians): a Cartesian grid, index coordinates, or the grid of another run; ...` | Median relative mismatch between great-circle corner distances and `dxG` or `dyG` is at least 2 %. | Check that `XG`, `YG` are corner coordinates in degrees and belong to the same grid as `dxG`, `dyG`. |
| `MITgcm grid: <name> has partial cells above the lowest level: ice shelves are not supported` | `hFacC`, `hFacW`, or `hFacS` has values different from `1` above a column's deepest open level, or dry cells above wet ones. | Ice-shelf cavities and non-contiguous columns are not supported. |
| `MITgcm grid: no wet cell with its four sides` | No cell with `hFacC > 0` inside `maskInC` has all four sides available. | Check `hFacC`, `maskInC`, and that the grid has at least two rows (and two columns if non-periodic). |
| `MITgcm grid: <n> wet cells lie at a pole of the run's frame, the first one is (j, i) = (<j>, <i>); set mesh.rotation: fesom2` | A wet cell touches `|lat| = 90` or has a side spanning at least 89 degrees in longitude. | Set `mesh.rotation: fesom2` (or custom Euler angles placing the rotated poles on land). |

Non-convex wet quadrilateral cells are also refused by `validate_quad_convexity`
with source `MITgcm grid`.

### Configuration, data-file, and record refusals (`MitgcmReader`)

| Message | Cause | Remedy |
|---|---|---|
| `mesh.crop_bbox is not supported by mesh.type mitgcm; cut the files` | `mesh.crop_bbox` is set. | Remove `mesh.crop_bbox` and subset the grid and data files beforehand. |
| `mesh.type mitgcm does not support <keys>: a 2-D run uses the top level, and W comes from the fluxes of U and V; remove the keys` | One or more of `mode.sigma_layer` (other than `null`/`0`), `mode.sigma_mean: true`, `mode.var_w`, `mode.var_eta`, or `mode.w_positive` (other than `auto`) is set. | Remove the listed keys from `mode:`. |
| `mode.Fdrift3D: hFacC of the grid file has no levels; set mode.Fdrift3D: false or give the grid with all levels` | 3-D run configured with a 2-D `hFacC` in `mesh.meshpath`. | Set `mode.Fdrift3D: false` for a 2-D run, or supply the 3-D grid file. |
| `data.ncinput_w is not used by mesh.type mitgcm: W comes from the fluxes of U and V; remove it` | `data.ncinput_w` is set. | Remove `data.ncinput_w`. |
| `MITgcm reader: no file matches '<pattern>'` | A glob in `data.ncinput` or `data.ncinput_v` matched no file. | Fix the path or glob pattern. |
| `MITgcm reader: <var> has the dimensions <dims>; the first one must be the time (time or T)` | Velocity or sampled variable lacks a leading `time` or `T` dimension. | Provide time-dependent output with `time` or `T` as the first dimension. |
| `MITgcm reader: the times of <var> in <n> files do not increase: <t0> is followed by <t1>; name only the files of one output stream` | Files matched for one variable overlap or duplicate timestamps. | Narrow the glob or list so each record appears once from one output stream. |
| `mode.<var_u\|var_v>: '<name>' is not in the files, which hold <vars>` | Explicit `mode.var_u` or `mode.var_v` is absent from the opened files. | Fix the variable name or the file list (`data.ncinput` / `data.ncinput_v`). |
| `MITgcm reader: <UVELMASS\|VVELMASS> is the velocity times hFac, no velocity; give <UVEL\|VVEL>` | `UVELMASS` or `VVELMASS` was found automatically or requested via `mode.var_u`/`var_v`. | Provide `UVEL` and `VVEL` (or `U` and `V`) instead. |
| `MITgcm reader: none of <names> is in the files, which hold <vars>; set mode.<var_u\|var_v>` | None of `UVEL`/`U`/`uVeltave` (or `VVEL`/`V`/`vVeltave`) is present and no override is set. | Set `mode.var_u` / `mode.var_v` to the file's velocity names, or set `data.ncinput_v`. |
| `MITgcm reader: the files hold <a> and <b>; set mode.<var_u\|var_v>` | More than one candidate U (or V) variable is present in the files. | Set `mode.var_u` / `mode.var_v` explicitly to select one. |
| `MITgcm reader: <u_name> <dims> and <v_name> <dims> must both be (time, level, y, x) or (time, y, x) with the same levels` | U and V have incompatible rank or different vertical dimensions. | Supply U and V from the same output stream and vertical layout. |
| `MITgcm reader: <var> has <n> records and <u> <m>; the first difference is record <k>: <a> against <b>. All variables of a run must have the same times` | V or a sampled scalar has a different record count or timestamp from U. | Use files covering the same timestamps for every variable of the run. |
| `MITgcm reader: <var> and <u> are at different levels: <a> against <b>` | V or a 3-D sampled scalar has different level depths (`Z`/`RC`) or `diag_levels` from U. | Use variables written on the same vertical levels. |
| `diffusion.var_az: mesh.type 'mitgcm' runs support the constant az_const only (the value of its diagnostics at the sea floor is not established)` | `diffusion.var_az` is set with `diffusion.az_enabled: true`. | Remove `diffusion.var_az` and use `diffusion.az_const`. |
| `MITgcm reader: <name> (<files>) has <ny'> x <nx'> points, the cells of <u_name> (<u_files>) are <ny> x <nx>` | A variable in `data.ncinput_scalars` does not have the horizontal cell-centre shape `(u.shape[-2], v.shape[-1])` (for example, it carries U's extra column). | Supply cell-centre variables on the `(ny, nx)` grid matching `hFacC`. |
| `MITgcm reader: the sampled variable '<name>' (mode.sample_vars, statistics.variables or a module) is not in the files of data.ncinput, which hold <vars>` (plus `, nor in those of data.ncinput_scalars, which hold <s_vars>` when `data.ncinput_scalars` is set) | A requested scalar is missing from `data.ncinput` and `data.ncinput_scalars`. | Add the file holding that variable to `data.ncinput` or `data.ncinput_scalars`, or fix its name. |
| `MITgcm reader: <var> holds level <k> alone; a sampled variable has all layers, or is one of the surface` | A 4-D sampled diagnostic has size 1 in depth with `diag_levels != 1`. | Supply all layers of the variable, or a surface field. |
| `MITgcm reader: <var> <dims> lies on the sides or corners of the cells; only variables at the cell centres can be sampled` | A sampled variable shares U's x dimension or V's y dimension. | Sample only cell-centre variables (for example `THETA`, `SALT`, `ETAN`). |
| `MITgcm reader: <var> has the levels <dim>, U has <layers>; only variables in the layers of U, or without levels, can be sampled` | A 4-D sampled variable sits on a different vertical axis from U (for example `WVEL` on `Zl`). | Sample only layer-centre or 2-D surface variables. |
| `MITgcm reader: <U\|V> has <ny'> x <nx'> points, the grid <ny> x <nx> cells: files of another grid` | Velocity horizontal shape differs from `(ny, nx)` by more than 1 point (the optional `mnc` extra row/column). | Point `mesh.meshpath` and `data.ncinput` at the same MITgcm run. |
| `MITgcm reader: the coordinate <XG\|YG> of the velocities is not that of the grid file: files of another grid` | 1-D `XG` or `YG` coordinate in the velocity file disagrees with the grid file. | Use the grid file that matches the velocity files. |
| `MITgcm reader: the velocities have <n> levels, the grid has <K>; a 3-D run needs all of them` | 3-D run given surface-only or level-subset velocity files. | Provide all `K` levels for a 3-D run, or set `mode.Fdrift3D: false`. |
| `MITgcm reader: level <k> of the velocities is <at>, that of the grid goes from <z0> to <z1> m` | Velocity `Z`/`RC` depth lies outside layer `k` of the grid, or `diag_levels` does not match `1 .. K` (or `1` in 2-D). | Provide velocities on the grid's levels starting from level 1. |
| `MITgcm reader: <U\|V> has no number at <n> open sides in the record of <t>: a grid file of another run?` | `NaN` found on an open side (`hFacW > 0` or `hFacS > 0`) in record `<t>`. | Check that `mesh.meshpath` matches the data files and that the record is not corrupted. |

In addition, the reader registry refuses `data.ncinput_u` and
`data.ncinput_eta` for `mesh.type: mitgcm` (`data.ncinput_scalars` is
supported), and `side_checks.refuse_run` and the module capability table
enforce the shared C-grid refusals listed in `nemo.md` Section 6 and
`writing_a_cgrid_reader.md` Section 13.

## 9. What was checked

- **Synthetic suite (`tests/test_mitgcm_reader.py`, `tests/_mitgcm_files.py`).**
  All three file forms (`xmitgcm`, `gluemncbig`, `gluemnc`) build identical
  meshes and give bit-identical trajectories. The tests verify 2-D and 3-D
  solid-body rotation over partial bottom cells, uniform flows in all
  directions, global periodic seam crossings forward and backward, regional
  open edges and `maskInC` open boundaries, analytic sinking in a spreading
  flow, continuity W matching model W, cell scalar sampling, in-run statistics,
  cut-and-resume, `prefetch_size`, `shared_fields_dir`, `velocity_float32`,
  rotated-frame tracking across a pole (`mesh.rotation: fesom2`),
  `FlowSampler`, `utils/seed_by_transport.py`, physics modules (`buoyancy`
  settling law, 2-D `windage`, `regulated_sinking` primary cadence), and all
  grid and run refusals. Icebergs on synthetic MITgcm files (velocity cadence
  for `UVEL`/`U`/`uVeltave`, grounding, coasts, open edges, and full runs) are
  tested in `tests/test_side_iceberg_setup.py` and
  `tests/test_side_iceberg_runs.py`.
- **Real MITgcm output.** Checked on three public datasets — a global 4-degree
  example in `mnc` form, an idealised channel store (Cartesian in the original,
  converted to degrees as in §2, and read with open east and west sides as in
  §7), and a 1/6-degree tropical Pacific state estimate:
  - temperature and salinity along the path equal the file's cell values;
  - the speeds at a step's start agree with the file within 1.3 mm/s (median
    below 0.1 mm/s);
  - surface paths agree with an independent RK4 integration to a median of 8 m
    after one day (path 16 km);
  - W below the surface agrees with the model's: an rms difference of 2e-7 m/s
    for an rms of 4e-5 m/s in the tropical Pacific, 1e-10 m/s and less in the
    other two. At the surface of the tropical Pacific, where the model's free
    surface moves, W is about 1e-7 m/s and the difference is larger than W
    itself.
