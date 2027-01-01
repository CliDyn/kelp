# Configuration: which files `data.ncinput` opens

> **Covers:** the rules by which each reader finds files and variables.
> **Index of the guide:** [configuration.md](../configuration.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/readers/fesom2.py:Fesom2Reader`, `src/kelp/readers/fesomc.py:FesomCReader`, `src/kelp/readers/fesom14/reader.py:Fesom14Reader`.

### 5.1 Exactly which files get opened (`ncinput` discovery rules)

This is where implicit behaviour lives — read carefully, or avoid it entirely
by pointing `ncinput`/`ncinput_v`/`ncinput_w` at explicit files.

**Zarr detection** (everywhere a path is opened): a path is treated as Zarr if
it ends in `.zarr` or is a directory containing a `.zattrs` (Zarr v2) or
`zarr.json` (Zarr v3) file; otherwise NetCDF.

**FESOM-C (`mesh.type: fesomc`)** — no directory scanning at all:

- `ncinput` must be one file (or Zarr store).
- `ncinput_v` / `ncinput_w`, when set, must exist (`FileNotFoundError`
  otherwise) and are merged (`xr.merge(compat="override")`; on duplicate
  variable names the **first** dataset — `ncinput` — wins). Each must have a
  time dimension and cover every record of `ncinput` (extra records are
  dropped; compared as instants, so another epoch or unit, or a coarser
  cadence, is refused — a merge by label would pad the unmatched records with
  NaN).
- Variables are then resolved by name inside the merged dataset (see
  `mode.var_*` in [§2](mode.md)).

**FVCOM (`mesh.type: fvcom`; user page [fvcom.md](../fvcom.md))** — no directory scanning. `ncinput` is a file, a
glob or a list, in any order; the files are joined along time, and the first record of a file that repeats the
last one of the file before is left out. `ncinput_v` and `ncinput_w` are refused: the files hold all variables.
`mesh.meshpath` is one output file.

**NEMO (`mesh.type: nemo`; user page [nemo.md](../nemo.md))** — no directory scanning. `ncinput`, `ncinput_u`,
`ncinput_v` each take a file, a glob or a list of files per grid;
several files of one grid are joined along time (each decoded on its own epoch;
the joined axis must be strictly increasing, else `ValueError`). Without
`ncinput_u` / `_v` the grid_U / grid_V files are the
`grid_T` -> `grid_U` ... token swap of each `ncinput` file (file by file);
files without the token need the explicit keys. The existing pairing checks
(record count, timestamps) run on the joined axes and `data.time_stamp` /
`time_window` / `time_offset` apply to the joined one. `mesh.meshpath` may be a
`mesh_mask.nc` or a `domain_cfg.nc` (C-grid path: without `tmask` the 3-D mask
comes from `top_level` / `bottom_level`).

**MITgcm (`mesh.type: mitgcm`; user page [mitgcm.md](../mitgcm.md))** — no directory scanning.
`ncinput` (and `ncinput_v` when V lives in separate files) accepts a NetCDF file
or Zarr store, a glob pattern, or a list of paths and globs (`ncinput_scalars` the
same, for separate scalar files, `var_kh`, `var_az`, and `ETAN`; `ncinput_u`, `ncinput_w` and `ncinput_eta` are refused). Only the
variables the run uses (U, V, and any requested cell-centre scalars) are decoded
and joined along time per variable, ordered by each file's first timestamp (each
file decoded with its own epoch and calendar; non-increasing timestamps are
refused; split files are chunked one record at a time, and one level at a time
in 2-D). Unrequested variables and unrelated files matched by a glob are
ignored. U and V resolve by `mode.var_u` / `mode.var_v` or auto-detect
`UVEL`/`U`/`uVeltave` and `VVEL`/`V`/`vVeltave`, else `UVELMASS`/`VVELMASS`, which need
`mesh.moving_layers`. With `mesh.moving_layers: rstar` a 3-D run also reads `ETAN` (`mode.var_eta`). All variables of a run must share U's exact time axis and vertical
levels. `mesh.meshpath` is one NetCDF file or Zarr store holding `XG`, `YG`,
`hFacC`, `hFacW`, `hFacS`, `dxG`, `dyG`, `drF`, and `rA` (or `rAc`), which may
be the velocity file itself; see [mitgcm/inputs.md](../mitgcm/inputs.md) §2 for merging split grid files.
Grids of several tiles have a dimension `tile` or `face` in every file ([mitgcm/tiles.md](../mitgcm/tiles.md) §10).

**Oceananigans (`mesh.type: oceananigans`; user page [oceananigans.md](../oceananigans.md))** — no directory scanning.
`ncinput`, `ncinput_v` and `ncinput_scalars` take a file, a glob, or a list; the parts of split output are joined
along time. `ncinput_u`, `ncinput_w` and `ncinput_eta` are refused; `eta` is read from `ncinput`. In files of
averages the first record, a snapshot of the start, is left out and the run says so. `mesh.meshpath` is one output
file with the grid.

**MOM6 (`mesh.type: mom6`; user page [mom6.md](../mom6.md))** — no directory scanning. `ncinput`, `ncinput_v` and
`ncinput_scalars` take a file, a glob, or a list; every variable may have files of its own; `ssh`
is read from `ncinput`. `ncinput_u`, `ncinput_w` and `ncinput_eta` are refused. `mesh.meshpath` is the static file of the run, with the
same rows and columns as the output, or the `deptho` file of a CMIP6 archive.

**ICON-O (`mesh.type: icon`; user page [icon.md](../icon.md))** — no directory scanning. `ncinput`, `ncinput_v` and
`ncinput_scalars` take a file, a glob, or a list; every variable may have files of its own, with the same cells in the same
order. `ncinput_u`, `ncinput_w` and `ncinput_eta` are refused. `mesh.meshpath` is the grid file of the ocean, or an output file
that holds the corners of the triangles.

**ROMS and CROCO (`mesh.type: roms`; user pages [roms.md](../roms.md))** — no directory scanning. `ncinput`, `ncinput_v` and
`ncinput_scalars` take a file, a glob, or a list, joined along time in the order of the times. A file whose first record repeats the
last one of the file before is joined without it. `ncinput_u`, `ncinput_w` and `ncinput_eta` are refused; `zeta` is read from `ncinput`.
`mesh.meshpath` is a history file or the grid file of the run ([roms/files.md](../roms/files.md) §2).

**Currents at cell centres (`mesh.type: lonlat_centre`; user page [lonlat_centre.md](../lonlat_centre.md))** — no
directory scanning. `ncinput`, `ncinput_v`, `ncinput_w` and `ncinput_scalars` take a file, a Zarr store, a glob, or
a list. `ncinput_u` and `ncinput_eta` are refused. All variables lie on the points and times of u; w may have levels
of its own. `mesh.meshpath` is the static file with the depth of the sea floor.

**HEALPix (`mesh.type: healpix`)** — no directory scanning; three carriers,
detected from the path:

- `*.parq` / `*.parquet` / `*.json` → a **kerchunk reference store** opened
  via fsspec (`reference::` protocol, dask-backed); a lazy `import gribscan`
  registers the GRIB codec for GRIB-chunked products (ng5), and KELP
  installs a guard that maps null reference rows (absent chunks) to
  missing-chunk semantics. Anything else follows the usual Zarr/NetCDF
  detection.
- Variables resolve by `mode.var_*` override first, then aliases
  (`avg_uoe`/`uo`/`uos`/`u`, `avg_von`/`vo`/`vos`/`v`, `avg_wo`/`wo`/`w`/`wvel`,
  `avg_zos`/`zos`/`ssh`/`eta`/`sossheig`).
- If `ncinput` lacks an ssh variable: `ncinput_eta` is opened when set, else
  a `3D`→`2D` filename sibling is tried, else eta = 0 (one warning). The two
  stores must share the exact time axis.
- **Separate stores** ([healpix.md](../healpix.md) §2): `ncinput` is u's store;
  `ncinput_v` and `ncinput_w` each name the one store that holds v or w (a list
  is refused), and `ncinput_scalars` one or more stores searched for the
  sampled variables, `var_kh`, `var_az`, and the beaching dry mask. Each separate store must have
  `ncinput`'s exact time axis, the same HEALPix grid when both carry `crs`
  attributes, and the same cells (`healpix_index` in both and equal, or in
  neither). Its variable is joined to the dataset (replacing one of the same
  name in `ncinput`; a vertical dimension of another size is renamed, e.g. to
  `level_w`), a store with other interface depths of its own is refused, and its level axis is checked against the interface table like
  any other. A joined variable that has no data at a record the run reaches is
  refused at that record, not zeroed. `kelp info` names the store of every
  variable the run reads. `mesh.meshpath` may be u's store without v (the wet
  mask is then finite u alone).
- **Regional extracts** made by `utils/extract_healpix_region.py` are
  consumed transparently (the reader finds `healpix_index` inside): point
  both `meshpath` and `ncinput` at the extract; no `ncinput_eta` (ssh was
  merged at extraction); `crop_bbox` composes as a further crop. An extract
  written with an interface table carries it (`level_interfaces_m`), so a
  3-D run on it needs no `levels`. A 3-D extract cut with
  `region.max_levels` by the extractor before version 1.1 (attribute
  `tool = "extract_healpix_region v1.0"`) runs as before, with a warning
  that names the bottom layer it does not use: extract the region again
  from the whole store to use that layer ([healpix.md](../healpix.md) §4).

**FESOM 1.4 (`mesh.type: fesom14`)** — files are grouped by what they hold,
never by their names:

- `ncinput` (and `ncinput_v` / `ncinput_w`, whose files simply join) is a
  NetCDF file, a directory (its `*.nc` files, name order; hidden files
  skipped) or a glob pattern (e.g. `path/to/<member>/Omon/*/gn/*/*.nc` for a
  CMIP6 directory tree); every file must be readable NetCDF, its header is
  read, and the files holding each variable the run consumes are taken
  together — whatever the names (`<var>_<runid>_<YYYYMMDD>.nc` of the raw
  writer, the CMIP6 names, others). Other variables and files are ignored.
- Consumed: `mode.var_u` / `var_v` (`uo` / `vo`, or 2-D surface ice speeds such
  as `siu` / `siv` in 2-D runs with `mode.sigma_layer` null or `0` and
  `mode.sigma_mean: false`), in 3-D `var_w` (`wo`), the
  sea-surface height `var_eta` (`zos`) when some file holds it, every
  `mode.sample_vars` entry (`thetao`, `so`, …), `numerics.diffusion.var_kh`
  (with `scheme: hastings1970` in 3-D: one value per column; a field with a
  depth lies on the levels and is refused; [diffusion/varying_in_3d.md](../diffusion/varying_in_3d.md)),
  `numerics.diffusion.var_az` (with `az_enabled: true` in 3-D: `Kv` from
  `<runid>.<year>.oce.diag.nc` on an ASCII mesh, whose segment values are mapped
  onto the levels and whose snapshots are blended in time to `u`'s records, or a
  level-wise field taken on its levels; broken diagnostic `time` coordinates and
  negative wet values are refused; [diffusion.md](../diffusion.md) §7),
  and, with beaching enabled, `beaching.dry_mask_var`. A required variable that
  no file holds is refused, listing the variables the files hold.
- Each variable's time axis is decoded file by file (each file's own epoch and
  calendar) and resolved (the `fesom14` part of the `data.time_stamp` row of
  [§5](data.md)); then every consumed
  variable must have exactly the records of u — the same instants and windows
  (except snapshot `Kv` in `oce.diag.nc`, which blends onto `u`'s records).
  The default raw output writes `zos` daily and the velocities monthly, which
  is refused (the message suggests leaving `zos` out of `ncinput`).
- Refused with a message: FESOM 1.4 restart files (they hold `wpot` or
  `iter`: snapshots with u/v in the rotated model frame), diagnostic files
  `<runid>.<year>.oce.diag.nc` for anything other than `var_az`, and the older
  branch's `<runid>.<year>.oce.mean.nc` mean output (its writer is not part of
  FESOM 1.4, so neither its frame nor its time axis can be checked); files or
  variables of different layouts, levels or node coordinates; and a variable
  named `lon` or `lat` that is not a node coordinate the reader can check —
  in a file of a consumed variable, `lon` and `lat` must be one-dimensional
  along one horizontal dimension (`ncells`, `nodes_2d` or `nodes_3d`), both
  of them and along the same one (cell bounds such as `lon_bnds` are not
  affected); write them so or remove them from the file.
- **Physics modules and streams on FESOM 1.4:** every built-in physics module
  runs on `mesh.type: fesom14` ([capabilities.md](../capabilities.md)). Auxiliary
  fields on the FESOM 1.4 mesh (such as sea ice for `sea_ice` `mode: two_state`,
  `oil`, or `iceberg`) use `reader: fesom14` in `data.aux_streams` with their
  own declared clock ([aux_streams.md](../aux_streams.md) §3); wind and waves
  come from `reader: cf_latlon` or `healpix`. For pure sea ice
  (`modules.sea_ice`, `mode: pure`), point `mesh.meshpath` at the ocean files
  holding the levels (or the ASCII mesh directory) and `data.ncinput` at the
  ice files (`siu`, `siv`, `siconc`, `sithick`), leaving `data.time_averaging`
  unset ([sea_ice/pure.md](../sea_ice/pure.md) §2–§3). A compact 3-D run with
  two-state sea ice, windage, and vertical mixing looks like:

```yaml
mode: {Fdrift2D: false, Fdrift3D: true, time_dir: 1.0}
numerics:
  dt: 3600.0
  integrator: rk2
  uv_interp: barycentric
  temporal_interp: true
  diffusion: {enabled: true, scheme: uniform, az_enabled: true, var_az: Kv}
mesh:
  type: fesom14
  meshpath: path/to/fesom14_ocean_or_ascii_mesh
  rotation: fesom2
data:
  ncinput: path/to/fesom14_ocean_and_diag/*.nc
  inicloud: path/to/seeds_3d.dat
  output_path: tracks_fesom14.zarr
  aux_streams:
    atmos:
      reader: cf_latlon
      path: path/to/era5_wind_*.nc
      variables: {u10: u10, v10: v10}
      time_averaging: instant
    ice:
      reader: fesom14
      path: path/to/fesom14_ice_*.nc
      variables: {u: siu, v: siv, conc: siconc}
      time_stamp: centre
      time_window: calendar_day
modules:
  windage: {stream: atmos, wind_factor: 0.03}
  sea_ice: {mode: two_state, stream: ice, A_in: 0.40, A_out: 0.15}
```
- The checks against the mesh (sizes, the level axis, node coordinates, the
  wet mask of record 0 of every variable) run right after, before any output
  file exists. Node coordinates count from any file that carries them, along
  any of its horizontal dimensions: next to vectors over the 3-D nodes, the
  `lon`/`lat` over the 2-D nodes of a `zos` file, or of the velocity files
  themselves, are compared with the mesh too. The tolerance is 1e-6°, or two
  spacings of the coordinates' own floating type at their magnitude when that
  is more (float32 coordinates near 180°: 3.05e-5°, still far below the
  distance between two nodes).

**FESOM2 (`mesh.type: fesom2`), `ncinput` is a file or Zarr store** (one
path; a list is refused, as on FESOM-C, HEALPix and FESOM 1.4)**:**

- The file is opened directly; aliases `ua`/`u_vel` → `u`, `va`/`v_vel` → `v`
  are renamed when the standard name is absent.
- `ncinput_v`, when set and `v` is not already present: the variable that
  `mode.var_v` names (e.g. `vnod`; refused when the file has none), under that
  name. Without `mode.var_v` its `v` variable (or, failing that, its **first
  data variable, whatever it is**) becomes `v`. When that variable (`v`, `va`,
  `v_vel` without `mode.var_v`) stands in `ncinput` and `ncinput_v` is another
  file, the run is refused, since `ncinput_v` would not be read: remove it, name
  its variable in `mode.var_v`, or give an `ncinput` without v. The same file in
  both keys is read as one.
- `ncinput_w`, when set and `w` absent: same rule (`w` or first data variable).
- An attached `ncinput_v` / `ncinput_w` is matched to `ncinput` record by
  record, by instant (datetime64 and standard-calendar cftime compare equal;
  numeric axes compare in their units): it may hold more records than
  `ncinput` (only `ncinput`'s are used; with dates even a finer cadence, e.g. a daily W next
  to a 2-day extract, sub-sampled with a warning — next to time MEANS over a
  longer window those are single-instant values, not means). For numeric time axes without an epoch a record of it
  inside `ncinput`'s span that is not one of `ncinput`'s records means
  another origin or unit and is refused; repeated stamps match only when both
  files repeat them identically; a file without a time dimension is refused.
  `ncinput_v` must cover every record of `ncinput`; `ncinput_w` may cover a
  contiguous block of them (a `utils/reconstruct_w.py` run with
  `time_range`; a gap inside its own range is another cadence and is
  refused), and a run that needs an uncovered record is refused when it reads
  it — a step also reads the next record (PCHIP the next two), so keep a
  margin. The NaN fill of the uncovered records is lazy (no extra memory).
  In a 2-D run (mode `Fdrift3D: false`) an `ncinput_w` that does not fit is
  skipped with a warning, since W is never read.

**FESOM2, missing values** — zeros and fill values (NaN) below the bed are both
fine and give the same run, and so is a `w` missing at the sea surface and an ice concentration missing in open water; a value of `u`, `v` or `w` missing inside the water
stops the run at that record, with the variable, the time and the first node or
element in the message (`io_and_time/finding_files.md` §2).

**FESOM2, `ncinput` is a directory** — automatic discovery, in this order:

1. `u*.nc` (else `u*.zarr`) and `v*.nc` (else `v*.zarr`), each list sorted
   lexicographically — **only the first file of each list is used**. Missing
   u or v files → `FileNotFoundError`. Inside the chosen file, variable `u`
   (resp. `v`) is taken if present, else the first data variable.
2. Optionally `w*` and `ssh*`, same "first sorted match, named variable or
   first variable" rule. Each is matched to the chosen `u` file record by
   record (same rules as for `ncinput_v`/`ncinput_w` above): `v` must cover every `u` record; `w` may cover a contiguous
   block of them, and a `w*` file that does not fit is refused in 3-D (and
   when the reader gets no `mode` to tell) and skipped with a warning in 2-D
   (the prefix glob also catches files such as `wind_stress.nc`); an `ssh*`
   file that does not fit is skipped with a warning, and one that covers only a
   contiguous block of the velocity records is attached with a warning naming the
   records it lacks (they are NaN: `beaching.use_eta` sees no surface there).
   `data.ncinput_v` / `ncinput_w` are ignored (with a warning) when
   `ncinput` is a directory.
3. **Every remaining** `*.nc`/`*.zarr` file in the directory is then opened
   and merged so that `mode.sample_vars` can reach per-variable files
   (`temp.fesom.1958.nc`, `salt…`), with two guards: files whose *name*
   contains `mesh` (case-insensitive) are skipped, and only variables whose
   dims are all within the known FESOM2 set
   `{time, nz1, nz, nod2, elem, node, sigma, depth, level}` are merged
   (anything on an alien grid is silently dropped). Unreadable files are
   skipped with a `RuntimeWarning`, and so are variables that do not cover
   every record of the `u` file (another cadence or other stamps): they
   cannot be sampled along the trajectories, and merging them would pad the
   velocities with NaN records.

Pitfalls of directory mode (all verified against the glob logic):

- The patterns are **prefix globs**: `velocity.nc` matches `v*`,
  `wind_stress.nc` matches `w*`, `uv_combined.nc` matches `u*`. A stray file
  with an unlucky name silently becomes your velocity input.
- **Prefix-glob dirs read one file per variable.** Loosely-named files such as
  `u.1958.nc`, `u.1959.nc` → only `u.1958.nc` (sorted first) is read; no
  concatenation. Concatenate beforehand if you need a longer span.
- **Exact multi-year layout DOES concatenate** (FESOM2 only). When files follow
  the model's `<var>.fesom.<YYYY>.nc` naming and the run passes its `mode_cfg`,
  the reader recognises the per-variable/per-year layout and concatenates **all**
  years lazily onto one time axis (driven by the exact
  `var_u`/`var_v`/`var_w`/`var_eta`/`sample_vars` names; needs `dask`). See
  `io_and_time/finding_files.md` §2 "Multi-year directories" for the trigger, cadence
  fail-fast, and limitations.
- The merge in step 3 means *every* readable NetCDF/Zarr in the directory can
  contribute variables. Keep run directories clean, or use explicit file
  paths.

**Recommended explicit style** — no discovery, every file pinned:

```yaml
data:
  ncinput:    path/to/u.fesom.1958.nc
  ncinput_v:  path/to/v.fesom.1958.nc
  ncinput_w:  path/to/w.fesom.1958.nc     # 3-D only
  time_averaging: mean
```

(The single remaining implicit choice is the variable *name* inside each
file — pin those too with `mode.var_u/var_v/var_w/var_eta` if non-standard.
With explicit files on FESOM2 there is no way to attach extra `sample_vars`
files; sampling variables must live in one of the three files, or use directory
mode with a clean directory. HEALPix, NEMO `cgrid`, MITgcm, Oceananigans, MOM6, ICON-O, ROMS and
`lonlat_centre` take separate scalar files from `ncinput_scalars`.)

`kelp info config.yaml` prints the mesh statistics and the time range of
whatever was actually opened -- use it to verify a config before running. It
prints the `Run:` line of the run ([running.md](../running.md)) and refuses, with the message
of the run and exit status 1, a seed file that does not exist, a `start_date`
outside the records, a `dt` unlike the records in discrete mode and one that
misses them in an interpolated RK run, and options that do not go with the mesh or with the
layout of u and v (`uv_interp`, `uv_vertical`, `integrator`). It
opens the data as a run does, through the same helper: `ncinput` with
`ncinput_v`/`ncinput_w`, `ncinput_eta`, `ncinput_scalars` (HEALPix, NEMO
`cgrid`, MITgcm, Oceananigans, MOM6, ICON-O, ROMS and `lonlat_centre`, with the names the run reads as scalars plus `var_kh` with `hastings1970` and `var_az` with `az_enabled`), the diffusion block when it reads a `var_az` field or 2-D `em`/`m1` Kh fields (FESOM2,
FESOM 1.4, FVCOM, NEMO `cgrid`, MITgcm, Oceananigans, MOM6, ICON-O, ROMS and `lonlat_centre`), the `data.time_*` stamp options (passed to the `fesom14` reader,
applied to the opened dataset for every other one) and, for `fesom14` and `fvcom` with
beaching enabled, `beaching.dry_mask_var`; it cuts
`mode.max_levels` from the levels (the `sigma:` line shows the file's count),
runs the reader's checks against the mesh on the kept levels, runs
`readers.check_az_source` (refusing unsupported `var_az` readers, 2-D `A_z`,
missing variables, wrong layouts, and missing wet values in starting records
even without `dt`), and runs `readers._kh.check_kh_source` for `hastings1970`
(refusing unsupported readers, missing or wrong-layout `var_kh`, and missing or
negative wet values in the records of the first steps, and printing the
`Horizontal kicks:` line). For `fesom14`, and for
any other mesh type with `data.time_stamp` / `time_window` set, it also prints what
resolved the record times and the first and last resolved instant. For HEALPix
with separate stores it prints a `Separate stores:` block, one line per variable
the run reads with the store it comes from, and `wet mask: finite u` when
`mesh.meshpath` holds no v ([healpix.md](../healpix.md) Section 2). When a reader attaches
`scalar_sources` from `data.ncinput_scalars` (NEMO `cgrid`, MITgcm, Oceananigans, MOM6, ICON-O, ROMS, `lonlat_centre`), it
prints a `Separate files:` block listing each variable and its files. The stamp-option
rules (`time_averaging` next to the options, the offset alone, and `on_exhausted: cycle`
with snapshots on a calendar month or year cadence, the last for `fesom14` too) are
refused before the mesh is read, as in a run. Discrete mode on a cycle over
averaging windows of unequal length is refused by `kelp info` as well (when
`n_steps` and `dt` are known); only the warning for a cycle on irregularly
spaced records without known windows ([§6](time.md), `on_exhausted`) comes when
a run starts.
