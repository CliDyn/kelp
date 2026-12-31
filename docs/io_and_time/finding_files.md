# Finding the data files

> **Covers:** how the paths of the configuration become open files: names, directories of yearly files, mesh files, and the vector frame of FESOM2 output.
> **Index of the guide:** [io_and_time.md](../io_and_time.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/readers/__init__.py:_detect_engine`, `src/kelp/readers/fesom2.py:open_dataset`.

## §2 Finding the data files

`open_dataset` (the FESOM2 reader's version is the richest) accepts the input
data in three shapes:

- **A single file or Zarr store** that already holds the velocity variables
  (`u`, `v`, and optionally `ssh` and `w`) together. Common alias names for the
  velocity variables are renamed to the standard `u`/`v` on the way in.
- **Separate velocity files** named explicitly — a `v`-file and/or `w`-file
  passed alongside the `u`-file — which are merged into one dataset. Each is
  matched to the `u`-file record by record, by instant
  (`readers._align_onto_time_axis`): extra records outside the
  `u`-file's span are dropped; with dates a finer cadence is sub-sampled onto
  the `u` records with a warning (numeric axes without an epoch refuse it); the
  `v`-file must cover every `u` record; a `w`-file may cover a block of them (a
  reconstructed `time_range`; a `u` record missing inside its own range is
  another cadence and refused), and an uncovered record is refused when a run
  reads it — look-ahead reads of the read-ahead window are not. In a 2-D run a
  `w`-file that does not fit is skipped with a warning. Without this, xarray
  attaches a variable by its time labels and pads every unmatched record with
  NaN.
- **A directory of split per-variable files**, which is how raw model output and
  the region-extraction utility both store their data: one variable per file.
  The reader takes the first alphabetically-sorted match of `u*` and of `v*`,
  and optionally the first `w*` and `ssh*`. It then merges in *any other*
  per-variable file in the directory (for example `temp*`, `salt*`) so that
  trajectory sampling can reach those fields. Two guards keep this safe: files
  with `mesh` in the name (mesh-diagnostic stores) are skipped, and variables
  whose dimensions do not match the known model grid are skipped silently rather
  than risking a dimension-alignment error. The `v*`, `w*` and `ssh*` files are
  matched to the `u*` file's records the same way; a `w*` file that does not
  fit is refused in 3-D and skipped with a warning in 2-D, and an `ssh*` or
  extra file that does not fit is skipped with a warning, since merging it
  would stretch the time axis with NaN records.

The FESOM 1.4 reader works differently: `ncinput` is a file, a directory or a
glob, every file's header is read, and the files are grouped by the variable
they hold — never by their names — so the u files are the files holding
`mode.var_u` (default `uo`), wherever they sit and whatever they are called;
only the variables the run consumes are opened. Each variable's records are
then placed in time on their own (next section) and must match those of u
exactly, except a vertical diffusivity (`numerics.diffusion.var_az`), which is
blended linearly in time onto u's records ([diffusion.md](../diffusion.md) §7).

Because the FESOM2 directory case picks files by a **prefix glob** (`u*`, `v*`, …) and
takes the *first sorted match*, it is possible to point it at a directory where
the first `u*` file is not the one you meant — the classic example being a
`uice*` (sea-ice velocity) file sorting ahead of the ocean `u*` file. The full
discovery rules, the exact globs, and the pitfalls to watch for are written out
in [configuration/input_files.md](../configuration/input_files.md) §5.1; this section is only the summary. When a run picks
up an unexpected file or variable, that section is the place to look.

### Multi-year directories and mesh-diagnostic conventions (FESOM2)

Two more rules belong to the directory case:

- **Multi-year reading.** Standard FESOM2 output stores one file *per variable
  per year* (`<var>.fesom.<year>.nc`, e.g. 1958–2020). When `open_dataset`
  receives the run's `mode_cfg` and EITHER configured velocity variable's
  **exact** glob `<name>.fesom.<YYYY>.nc` matches at least one yearly file
  (single-year directories included), the reader assembles the
  variable family named by the config (`var_u`/`var_v`/`var_w`/`var_eta` and any
  `sample_vars`) and concatenates every year **lazily** with `xr.open_mfdataset`
  + `xr.merge`. The exact-token glob (not a `u*` prefix) means `u` no longer
  accidentally matches `uice`/`unod`/`uwind`. Each file's own
  `seconds since <year>-01-01` epoch decodes independently and the records order
  into one monotonic absolute axis spanning all years (leap years included);
  only the per-step slice is ever read into memory. If the selected variables
  disagree on cadence (for example monthly element `u` at 12 records/year versus
  daily node `unod` at 365/year) the merge fails fast with a clear error rather
  than silently misaligning; non-consecutive year tokens raise a `RuntimeWarning`
  (not an error). A non-exact directory (e.g. `u.nc`/`v.nc`) is read by the prefix
  globs above. This path needs `dask` installed.
  *Limitation:* multi-year mode joins the velocities, eta, `mode.sample_vars`,
  `statistics.variables`, the variables that physics modules read from the run's own output,
  `diffusion.var_az` (fesom2, active Az kick), and `diffusion.var_kh`
  (`scheme: hastings1970`) — `beaching.dry_mask_var` and the 2-D `em`/`m1` Kh
  fields (`var_kh_zonal`, `var_kh_meridional`) are not joined over the years
  (use single-year or pre-concatenated input for those).
- **Mesh-diagnostic conventions.** The NetCDF mesh loader is convention-agnostic:
  it reads coordinates, element connectivity, and vertical levels by *variable
  name* across the known FESOM2 diag layouts — `lon`/`lat` + `elements` + `nz`;
  the older core2 form with packed `nodes` (in radians) + `elem` + `zbar`
  (negative-down); and the UGRID form with `face_nodes`. Connectivity is oriented
  to a single `(elements, 3)` shape and made 0-based, and depths are taken
  positive-down regardless of the file's sign convention. When the diagnostic
  (or a subset mesh written by `utils/extract_fesom_region.py`) holds the element
  levels `nlevels` or `zbar_e_bottom` (and `ulevels`), both loaders declare
  each element's bed and last wet layer in `mesh.metadata` — what
  `mode.uv_vertical: linear` needs on element u/v ([vertical/uv_in_depth.md](../vertical/uv_in_depth.md) §2.1).
- **Missing values below the bed are fine.** FESOM2 writes zeros below the last
  wet layer, in versions of 2026 a fill value (in place of every number below 1e-30), and so
  do many stores made from its output; a fill value is read as NaN. KELP reads both the same way: below the last wet layer of a node
  or an element a missing `u`, `v` or `w` counts
  as zero, so the two stores give the same run bit for bit. In the ice above a cavity `w` counts as zero too, while
  `u` and `v` on the nodes and variables on the layers take the value of the first layer of water below the ice in a
  3-D run (not in one of icebergs alone), whatever the file holds there ([vertical/ice_shelves.md](../vertical/ice_shelves.md) §6). For `w` this starts
  at the bed itself, the lower interface of the last wet layer, and it holds at the
  sea surface too, where `w` is exactly zero at some nodes. The wet layers
  come from the mesh file: `nlevels_nod2D` for node velocities and `w`,
  `nlevels` or `zbar_e_bottom` for element velocities, `ulevels_nod2D` and
  `ulevels` under ice shelves.
  - A value missing **inside the water** is never replaced. The run stops at the
    read of that record with a message that names the variable, the time of the
    record, the number of nodes or elements and the first of them. Fill the gap
    in the file or leave the record out.
  - Without `nlevels_nod2D` a node is as deep as the deepest element around it,
    and without `nlevels` too its last wet layer is the deepest one whose
    mid-depth lies above its bed (`zbar_n_bottom`; a bottom cell the bed cuts
    below its middle is water, as in FESOM2). An element without levels and bed
    ends at the latest with the shallowest of its nodes. Where this is
    not enough to place a missing value, the run is refused in the same way and
    the message says which variable the mesh file lacks; use the run's full
    `fesom.mesh.diag.nc`, or extract the region again.
  - Missing values of the **sea ice** are the exact zeros of the model too
    ([sea_ice/data_checks.md](../sea_ice/data_checks.md) §7), and so are those of a sampled
    field without a vertical dimension in the open sea, in files with the attribute
    `mesh = "fesom_mesh"` ([field_sampling.md](../field_sampling.md) §5).
  - A velocity without a vertical dimension (one level) is taken as it
    is stored: nothing in the file tells its depth. If one level is cut out for a
    2-D run, keep the vertical dimension and its depth coordinate.

NEMO (`mesh.type: nemo`) has its own file rules (the grid_T token swap,
`ncinput_u`/`ncinput_v`, separate scalar and `grid_W` files via
`ncinput_scalars` on `nemo_grid: cgrid`, globs and lists of paths/globs per
grid): [nemo/inputs_and_layouts.md](../nemo/inputs_and_layouts.md) §3 and [configuration/input_files.md](../configuration/input_files.md) §5.1. MITgcm
(`mesh.type: mitgcm`) takes a path, glob, or list in `data.ncinput` (plus
`data.ncinput_v` when V lives in separate files and `data.ncinput_scalars` for
separate scalar files), decodes and concatenates only the requested variables
along time per variable, and refuses `data.ncinput_w` (W is computed from side
fluxes): [mitgcm/inputs.md](../mitgcm/inputs.md) §2 and [configuration/input_files.md](../configuration/input_files.md) §5.1. Oceananigans
(`mesh.type: oceananigans`) and currents at cell centres (`mesh.type: lonlat_centre`)
take paths, globs, or lists in the same keys; `lonlat_centre` also in
`data.ncinput_w`: [oceananigans.md](../oceananigans.md) §3, [lonlat_centre.md](../lonlat_centre.md) §2. MOM6 (`mesh.type: mom6`)
takes the same keys as Oceananigans; its variables may lie in files of their own: [mom6.md](../mom6.md) §2; so does ICON-O (`mesh.type: icon`): [icon.md](../icon.md) §2. ROMS (`mesh.type: roms`) takes the same
keys without `data.ncinput_w`, and leaves out a first record that repeats the last one of the file before:
[roms/files.md](../roms/files.md) §2. HEALPix
(`mesh.type: healpix`) takes one store per key: `ncinput` is u's store, and v,
w and the sampled scalars may come from stores of their own (`ncinput_v`,
`ncinput_w`, `ncinput_scalars`), each checked against `ncinput` (exact time
axis, grid, cells) before its variable is joined: [healpix.md](../healpix.md) §2,
"Separate stores".

### The vector frame of FESOM2 output

FESOM2 can run on a rotated grid and writes two global attributes on every
output file: `FESOM_autorotate_back_to_geo` (the vectors were rotated back to
geographic east/north before writing) and `FESOM_force_rotation` (the model ran
on a rotated grid). A Fortran logical is stored as an integer, `.true.` as −1 in
older output (CORE2) and as 1 in newer FESOM2, so both are compared with `≠ 0`.
KELP tracks geographic vectors only, so the readers apply one rule to every
source file of `u` and `v` before they take the variables out of it:

- `FESOM_autorotate_back_to_geo ≠ 0`: geographic, accepted;
- `FESOM_autorotate_back_to_geo = 0` and `FESOM_force_rotation = 0`: an
  unrotated mesh, geographic, accepted;
- `FESOM_autorotate_back_to_geo = 0` and `FESOM_force_rotation ≠ 0`: the vectors
  are in the model's rotated frame; the run is refused before any output (and
  `kelp info` exits with an `error:` line) naming the file, because the Euler
  angles are not in the output and nothing can rotate them back — write the
  output with autorotate on;
- no attribute, or only one of the two attributes: accepted.

The rule does not hold for `bolus_u`, `bolus_v` (`data.eddy_velocity`): FESOM2 leaves them on its rotated grid also when it
turns the currents back ([eddy_velocity/axes.md](../eddy_velocity/axes.md)).

The FESOM2 reader checks the single file or store and a separate `v` file, every
yearly file of `u` and `v` in the multi-year layout (header only), and the `u*`
and `v*` files of the directory case. The HEALPix reader applies the same rule to
the main store and to a separate `v` store when they carry the attributes (a
store remapped from FESOM2 output keeps them; stores without them pass). Scalar
files (`temp`, `ssh`, …) and the other readers are not checked. KELP's own
rotated tracking frame (`mesh.rotation`) is a different thing: the readers still
rotate the geographic vectors into it.

- **Data shapes seen in practice** (no fixed locations — set paths per run):
  *FESOM2* multi-year output is one file per variable per year
  (`<var>.fesom.<year>.nc`); a single run cadence must be consistent, so pick
  one family — node velocities `unod`/`vnod`/`w` (+ `temp`/`salt`/`ssh`) are
  often **daily**, while element `u`/`v` may be **monthly**; the mesh is a
  FESOM2 `fesom.mesh.diag.nc` (core2/`.comp`/UGRID conventions auto-detected).
  *FESOM-C* is a single coastal NetCDF (sigma coordinates).
  *FVCOM*: one or more files with all variables and the mesh ([fvcom.md](../fvcom.md) §1).
  *HEALPix twins* (validation-grade): combined one-year stores with daily node
  `uo/vo/wo/ssh/temp/salt`, self-contained incl. the vertical table; the tests that
  use them read the directory from `KELP_TEST_DATA` (see `tests/test_healpix_real_core2.py`).
  *FESOM 1.4*: level-wise files, one per variable and period, `(time, depth, ncells)`
  with time bounds and cell polygons (e.g. the published CMIP6 output, monthly means
  per decade, each file with its own epoch; `deptho` in a separate file), or the raw
  writer's `<var>_<runid>_<YYYYMMDD>.nc` per job segment, `(time, nodes_3d)` with an
  `output_schedule` attribute, next to an ASCII mesh directory; the data-gated tests
  read the published LR member directory from `KELP_TEST_FESOM14_DATA`
  (`tests/test_fesom14_published_lr.py`).
