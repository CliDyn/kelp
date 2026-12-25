---
name: kelp-mitgcm
description: Use when KELP is to track particles on MITgcm output (global lon-lat, regional boxes, rotated or stretched single-face grids, joined mnc NetCDF or xmitgcm NetCDF/Zarr) — adapting the model files to a config (single grid file, raw .data/.meta via xmitgcm, variable names, time stamps, open boundaries, poles) or when a MITgcm run is refused, opens the wrong variable or warns on time.
---

# Adapting MITgcm output to a KELP run

Authoritative references: **`docs/mitgcm.md`** (grid rules, refusals, validation), **`docs/nemo/vertical_and_mixing.md` §4b** (3-D mixing rules shared by all C-grid meshes), **`docs/cgrid_modules.md`** (physics modules, bed, and coast rules shared by all C-grid meshes), and **`docs/configuration.md`** (`mesh.type`, `data.ncinput`, `ncinput_v`, `ncinput_scalars`, `time_averaging`, `ts_convention`). The run setup follows **kelp-run**; YAML mechanics follow **kelp-config**. `numerics.uv_interp` becomes `side` automatically: do not set another interpolator.

## Input checklist

Ask the user for the run's namelist settings (free surface, equation of state, whether diagnostics are averages or snapshots) and inspect the headers with `ncdump -h` (or `xr.open_dataset(..., decode_times=False)`):

1. **Grid file (`mesh.meshpath`)**: ONE NetCDF file or Zarr store holding `XG`, `YG`, `hFacC`, `hFacW`, `hFacS`, `dxG`, `dyG`, `drF`, `rA` (`rAc`/`RAC`), optional `maskInC` and interfaces (`RF`/`Zp1`). It may be the velocity file itself when it holds those fields. Verify in `ncdump -h`: no `face` or `tile` dimension (single face only), array sizes equal to `Nx`/`Ny` (join mnc tiles with `gluemncbig`), `Z`/`RF`/`Zp1` in metres starting at 0 (no Pa pressure coordinates), corner coordinates in degrees matching `dxG`/`dyG` (no Cartesian metres), and no partial cells above the lowest open level (no ice shelves).
2. **Velocity and scalar files (`data.ncinput`, optional `data.ncinput_v`, `data.ncinput_scalars`)**: one file, a glob, or a list of files and globs of joined mnc NetCDF or xmitgcm NetCDF/Zarr files; set `data.ncinput_v` when V lies in separate files, and `data.ncinput_scalars` when sampled scalars (`mode.sample_vars`, `statistics.variables`, or module primary scalars) live in separate files (`data.ncinput` wins if a variable is present there; remaining variables are grouped per variable, checked for cell-centre horizontal size `(u.shape[-2], v.shape[-1])` and exact timestamp match against U, and listed under `Separate files:` in `kelp info`). W is computed from the side fluxes with thicknesses at rest; `data.ncinput_w` and `mode.var_w`, `var_eta`, `sigma_layer`, `sigma_mean`, `w_positive` are refused. All variables must share U's times and vertical levels.
3. **Domain edges and poles**: longitudinal closure is detected from `XG`, `YG`, and `dxG` (no key). Regional boxes drop the last column and row; `maskInC == 0` excludes cells on and beyond open boundaries; without `maskInC` the wet cells of the first row (and first column of a box) are left out too, because they may be an open boundary where W from continuity is false (for a cut-out through the interior add a `maskInC` of ones to keep them). Read the `mesh layout:` line of `kelp info`. Add `mesh.rotation: fesom2` if any wet cell holds or touches a pole.
4. **Equation of state**: set `data.ts_convention` from the namelist (`eos80` default; `teos10` for TEOS-10 runs) when using `statistics.derived`, `modules.buoyancy` settling laws, `modules.biofouling`, or `modules.oil`.

## Variable names -> config keys

| MITgcm name(s) | Role | KELP config |
|---|---|---|
| `UVEL`, `U`, `uVeltave` | zonal velocity (west face) | automatic; `mode.var_u` for others (`UVELMASS` refused) |
| `VVEL`, `V`, `vVeltave` | meridional velocity (south face) | automatic; `mode.var_v` for others (`VVELMASS` refused); `data.ncinput_v` if separate |
| `WVEL`, `W`, `wVeltave` | model vertical velocity | not read (computed from U, V fluxes); `data.ncinput_w` and `mode.var_w` refused |
| `THETA`, `Temp`, `SALT`, `S`, `ETAN`, `Eta` | cell-centre scalars | `mode.sample_vars` (exact name, in U's layers or surface); value of the particle's cell, in 3-D linear in depth (`numerics.sample_interp: nearest`: the value of the layer) |
| `SIuice`, `SIvice` | sea-ice velocity at U and V points | `mode.var_u`/`var_v` (`pure`) or `data.aux_streams.<name>` `u`/`v` (`two_state`, `oil`, `iceberg`; cell-centre speeds are refused) |
| `SIarea`, `SIheff` | sea-ice concentration, and ice volume per area (not floe thickness), on cell centres | `modules.sea_ice.conc_var` + `volume_var`, or stream roles `conc` + `volume` |
| `XG`/`xG`, `YG`/`yG`, `hFacC`/`HFacC`, `hFacW`, `hFacS`, `dxG`, `dyG`, `drF`, `rA`/`rAc`/`RAC`, `maskInC` | grid geometry (case-insensitive) | single file or store at `mesh.meshpath` |

## Getting one grid file

When a dataset publishes one file per variable, merge the grid fields once. Because `xmitgcm` marks `dyG`, `drF`, `dxG`, `rA` and `hFac*` as coordinates, call `reset_coords()` on each file before `xr.merge`:

```python
import xarray as xr
want = {"xg", "yg", "hfacc", "hfacw", "hfacs", "dxg", "dyg", "drf", "ra", "rac", "maskinc", "zp1", "rf"}
parts = [xr.open_dataset(p, decode_times=False).reset_coords() for p in files]
keep = [ds[[v for v in ds.variables if v.lower() in want]] for ds in parts]
xr.merge(keep, compat="override").to_netcdf("grid.nc")
```

## Raw `.data`/`.meta` files through `xmitgcm`

Read raw MDSIO output with `xmitgcm.open_mdsdataset` first — always pass `delta_t` (model time step in seconds) and `ref_date` (when a calendar origin is known) — and write NetCDF or Zarr once:

```python
from xmitgcm import open_mdsdataset
ds = open_mdsdataset("run_dir", prefix=["U", "V", "T", "S"], delta_t=1200.0, ref_date="2020-01-01")
ds.to_zarr("mitgcm_run.zarr")
```

Without `delta_t`, `time` holds iteration numbers and the reader emits a `RuntimeWarning`.

## Time stamps

MITgcm diagnostics averages (`frequency > 0`) are stamped at the **END** of the averaging interval, so `data.time_averaging: mean` is the default (with a warning when unset; always set it explicitly). For state files and snapshots (`frequency < 0`), set `data.time_averaging: instant`. For centre- or start-stamped archives, use `data.time_stamp` and `data.time_window` instead of `time_averaging`. Axes with bare `s` or `seconds` units run without a calendar.

- **Thinned means** (e.g. every 8th 5-day mean): `mean` places them far too early without a warning. Set `time_stamp: instant`, `time_window:` the record distance (`40 d`) and `time_offset:` minus half the averaging length (`-60 h`) (`docs/mitgcm/time_stamps.md`).
- **Sea ice** from 5-day means runs with a warning (`sea_ice` and `iceberg`), but the ice drifts too slowly; interpolating the means to days does not change that, only daily or finer model output does (`docs/sea_ice/pure.md` §3).

## Pitfalls

- **Free-surface motion**: the reader uses `hFac` at rest (the layout line prints `layer thicknesses at rest`), so W near the surface carries a small error on runs with a moving free surface; `UVELMASS`/`VVELMASS` are refused as velocities.
- **Misleading metadata**: `mnc` writes `degree_east`/`degree_north` on Cartesian grids too (caught by checking corner distances against `dxG`/`dyG`), `xmitgcm` writes `positive: down` on negative depths, and `mnc` salinity `S` carries no `units`. Land values (`0`, `NaN`, or `missing_value`) are masked from `hFac`; open sides with `NaN` are refused.
- **Periodic channels**: a domain that is periodic in the model but does not go round the globe is read as open in x (`kelp info` says `all four edges open where wet`); particles that reach its edge end `OUTSIDE`.
- **Recipes on the page**: cutting a box (the way to a fast 3-D run on a large grid), `UVELMASS`/`VVELMASS` into velocities, an idealised grid in metres into degrees: `docs/mitgcm/inputs.md` §2 "Preparing files".
- **Steady flow or one record**: set `time.on_exhausted: cycle` with `numerics.dt`; under `stop` a run ends with the last record. A backward run starts from a late `start_time_idx`.
- **Longitudes**: `lon` comes back in -180 .. 180, `release_lon` as in the seed file; wrap the difference. Do not place seeds exactly on cell sides at a coast.
- **3-D mixing, physics modules, and beaching**: `diffusion.scheme: uniform` with `kh_zonal == kh_meridional` and constant vertical mixing (`diffusion.az_enabled: true`, `diffusion.az_const`) work in 3-D under the C-grid kick-rejection rules (including kicks across land; `docs/nemo/vertical_and_mixing.md` section 4b, `docs/beaching.md` section 7); `diffusion.var_az` is refused on MITgcm (use `az_const`). Supported 2-D and 3-D physics modules, bed/coast rules, and auxiliary streams stand in `docs/cgrid_modules.md` (with MITgcm sea-ice/oil/iceberg recipes in `docs/sea_ice/cgrid.md` section 14, `docs/oil/setup.md` section 6.5, and `docs/iceberg/inputs.md` section 7). `numerics.beaching` runs in 2-D and 3-D with `on_failure` in `criteria` (`docs/beaching.md` section 6).
- **u, v inside a layer (3-D)**: constant by default. `mode.uv_vertical: linear` (straight lines between the centres of the layers) for tracks near
  the surface and in strong shear, `layer` for transports and volumes (`docs/vertical/uv_in_depth.md` §2.1). Refused with modules that add a velocity (`windage`, `stokes`, `oil`, `iceberg`, `sea_ice` with `mode: two_state`).
- **Refused grids and options**: multi-face/tile grids (cubed sphere, llc), single tiles, Cartesian grids, pressure coordinates, ice shelves, `mesh.crop_bbox`, `diffusion.var_az`, and all C-grid refusals (`rk45`, `pchip`, `em`/`m1`, unequal `kh_zonal` and `kh_meridional` in 3-D, beaching without `on_failure` or with `depth`/`use_eta`/`dry_mask_var`/`zone_depth`, `iceberg` with diffusion or another module or `boundaries_as_coast: true`, and plain non-ice fields on `reader: mitgcm` auxiliary streams). See `docs/mitgcm/refusals.md` §7 and §8, `docs/nemo/vertical_and_mixing.md` §4b, `docs/cgrid_modules.md`, and `docs/beaching.md` §6.
- **Element search**: leave `numerics.elem_search` unset on C-grid runs; KELP selects `walk` automatically in 2-D and 3-D (no whole-step kernel on cell sides, bit-identical to `local`, writing `elem_search = "walk"` and `restart_elem`; `docs/localization.md` section 7).

## Minimal config (3-D, xmitgcm or joined mnc)

```yaml
mode:
  Fdrift2D: false
  Fdrift3D: true
  sample_vars: [THETA, SALT]
numerics:
  dt: 3600.0
  integrator: rk4
  output_freq: 6
  temporal_interp: true
mesh:
  type: mitgcm
  meshpath: grid.nc                     # or the data file itself when it holds the grid
  # rotation: fesom2                    # required if wet cells touch a pole
data:
  ncinput: data.nc                      # file, glob, or list; NetCDF or Zarr
  # ncinput_v: VVEL_*.nc                # when V is in separate files
  # ncinput_scalars: [THETA_*.nc, SALT_*.nc]  # when scalars live in separate files
  inicloud: seeds.dat                   # lon lat depth_m (positive down)
  output_path: mitgcm_tracks.zarr
  time_averaging: mean                  # diagnostics averages; use instant for state/snapshots
time:
  start_time_idx: 0
  n_steps: 24
  on_exhausted: stop
```

Verify the grid, record times, and refusals with `kelp info config.yaml` before any run (follow the `kelp-run` launch gate).
