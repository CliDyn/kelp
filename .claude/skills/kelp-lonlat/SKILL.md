---
name: kelp-lonlat
description: Use when KELP is to track particles on currents given at the cell centres of a longitude-latitude grid, such as Copernicus Marine products (Baltic, North-West Shelf, Mediterranean, IBI, Black Sea, GLORYS12, global forecast) with uo, vo, wo — downloading a cut-out, choosing data.time_stamp, the static file with deptho, a product without a vertical velocity — or when a run with `mesh.type: lonlat_centre` is refused or warns.
---

# Currents at the cell centres of a longitude-latitude grid

The page is **`docs/lonlat_centre.md`**: download (§2), time stamps (§3), land and floor (§4), vertical velocity (§5), every message and what to
do (§6), limits (§7). The run setup follows **kelp-run**, the YAML mechanics **kelp-config**. `numerics.uv_interp` becomes `side` by itself.

**Is it this kind of data?** `ncdump -h FILE`: u and v have the same coordinates, and longitude and latitude are axes (1-D). Output of the
model itself on a C-grid has its own reader: `kelp-nemo`, `kelp-mitgcm`, `kelp-oceananigans`, `kelp-mom6`, `kelp-icon`, `kelp-roms`.

## Input checklist

1. **Currents** (`data.ncinput`): `uo`, `vo`, or variables with the `standard_name` of the eastward and northward sea water velocity. Several
   candidates or odd names: `mode.var_u`, `mode.var_v`.
2. **3-D only: the static file** of the same product with `deptho` (`mesh.meshpath`). The run is refused without it: some products give
   currents below the sea floor.
3. **3-D only: the vertical velocity.** `wo` in the same file, or in another dataset (`data.ncinput_w`), at the same points and times. Many products,
   GLORYS12 among them, have none: see "Traps".
4. **Temperature, salinity** for sampling or for modules: in `data.ncinput`, else `data.ncinput_scalars`, on the points, levels and times of u.
5. **Means or instantaneous values?** The dataset id ends in `-m` or `-i`. Were the files made by `subset` or by `get`?

## Download

```bash
copernicusmarine subset -i <dataset id> -v uo -v vo -v wo -x W -X E -y S -Y N -t <start> -T <end> \
  --coordinates-selection-method inside -o data -f currents.nc --file-format netcdf --netcdf-compression-level 1
copernicusmarine subset -i <static dataset id> --dataset-part bathy -v deptho -x W -X E -y S -Y N \
  --coordinates-selection-method inside -o data -f static.nc --file-format netcdf
```

The person logs in themselves (`copernicusmarine login`): never ask for the password, never read the credentials file. Use one box for all datasets.
Leave out the depth limits `-z`, `-Z`. Ask before a large download; `--dry-run` shows the size.

## Minimal configuration (3-D)

```yaml
mode:
  Fdrift2D: false
  Fdrift3D: true
numerics:
  dt: 600.0
  integrator: rk4
  temporal_interp: true
mesh:
  type: lonlat_centre
  meshpath: data/static.nc        # deptho
data:
  ncinput: data/currents.nc
  # ncinput_w: data/vertical.nc   # wo from another dataset
  inicloud: seeds.dat             # lon lat depth_m (positive down)
  output_path: tracks.zarr
  time_stamp: start               # daily means of a cut-out; both keys are required
  time_window: 1 d
time:
  start_time_idx: 0
  n_steps: 1440
  on_exhausted: stop
```

A 2-D run (`Fdrift2D: true`) uses the top level and needs neither `meshpath` nor w. A complete file: `examples/config_lonlat_centre.yaml`.

## Traps

- **The stamp of a mean depends on the download.** `subset` stamps a daily mean at 00:00 (`time_stamp: start`), the original file of the
  Mediterranean product at 12:00 (`centre`). Hourly instantaneous data: `instant` with `time_window: 1 h`. Print the first stamps
  (`ncdump -t -v time FILE`) and tell the user which one you took and why. A wrong choice is an error of half a window that nothing reports.
- **No w in the product.** Do not invent one, and do not set `mode.w_source: zero` silently. It says that the water has no vertical motion; it
  fits particles that sink or rise fast, not upwelling or the deep circulation. Offer a product with w first (`docs/lonlat_centre.md` §5).
- **w is 0 in the file.** Some hourly files hold a w full of zeros. The run warns once; do not ignore it.
- **`... cells, whose floor is set to the lower edge of the last level`**: the cut-out ends above the floor. Download all levels when particles sink.
- **A sampled temperature is that of the cell of the particle**, in 3-D linear in depth between the centres of its layers, never interpolated from cell to
  cell. Leave `numerics.sample_interp` unset; `nearest` gives the value of the layer (KELP 1.5.0 and earlier), `barycentric` and `idw` only a warning.
- **u, v inside a layer (3-D)**: constant by default. `mode.uv_vertical: linear` (straight lines between the centres of the layers) for tracks near
  the surface and in strong shear, `layer` for transports and volumes (`docs/vertical/uv_in_depth.md` §2.1).
- **`field_type: daily_mean_centered_at_time_field`** in Mediterranean files does not speak against `time_stamp: start`: look at the stamps.
- **The edge of the box is open.** Particles that reach it end as `OUTSIDE`. Take the box larger than the expected drift.
- **`outside: ... left the water at the coast`** at the end counts steps that cut a corner of the coast (take a shorter `dt`); **`alive: ... are below the floor`** counts seeds placed below the floor of their cell (closed sides at steps of the sea floor act as walls, `docs/vertical/bounds.md` §4, `docs/lonlat_centre.md` §6).
- **Global files** need tens of GB of memory: download the region that the particles can reach.
- **Shallow water with tides**: the layers are at rest and the sea level is not used, so transports are off by about tide over depth.
- **Mixing in 3-D**: horizontal `uniform` (equal `kh_zonal`/`kh_meridional`) or `hastings1970` with a cell-centre `var_kh` from `data.ncinput` or `data.ncinput_scalars` (`docs/diffusion/varying_in_3d.md`); vertical `az_const` or `diffusion.var_az` at cell centres on the interfaces half way between the levels of the currents, from `data.ncinput` or `data.ncinput_scalars` (layer levels refused, viscosities warn; no Copernicus Marine product with such a field is known to us; `docs/lonlat_centre.md` §7).
- **Sea ice** (`usi`, `vsi`, `siconc`, `sithick`): `reader: lonlat_centre` as a stream, or the velocity of a 2-D run with `modules.sea_ice`, which needs the static file; block in `docs/sea_ice/more_models.md` §15.
- **Credit**: "E.U. Copernicus Marine Service Information" and the DOI of the product go into every figure caption and text.

## Before the run

`kelp info config.yaml`: read the `mesh layout:` line (levels, wet cells, cells made land, cells cut at the last level), the line `Velocity:` (which
variable of which file is u, v and w, and the sign of w), the resolved first and last record time, and the line `Seeds:`. Then follow the launch gate of `kelp-run`. The
`standard_name` upward gives the sign of `wo` (read it in `ncdump -h`, then write `mode.w_positive: up`); its script `w_sign.py` measures it
on files that hold the equatorial Pacific. The sea level is not read, so `record0.py` prints the speeds.
