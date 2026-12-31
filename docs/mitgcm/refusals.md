# MITgcm: limits and refusals

> **Covers:** MITgcm grid and run limits, caveats, and the full tables of grid-file, configuration, data-file, and record refusals.
> **Index of the guide:** [mitgcm.md](../mitgcm.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/readers/mitgcm/reader.py:MitgcmReader`, `src/kelp/readers/mitgcm/_grid.py:load_grid`, `src/kelp/readers/mitgcm/_grid.py:build_mesh`, `src/kelp/side_checks.py:refuse_run`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

## 7. Limits

Refused by the MITgcm reader:

- one file per tile (`pkg/mnc` before joining: `Nx > nx` or `Ny > ny`; older ECCO
  releases); several tiles are read from one file with a dimension `tile` or `face`
  ([tiles.md](tiles.md) §10);
- Cartesian grids and index coordinates (`XG`, `YG` must be longitudes and
  latitudes in degrees matching `dxG`, `dyG`);
- pressure coordinates (`Pa`/`pascal`, or `RF`/`Zp1` not starting at 0 or not
  matching `drF`);
- ice shelves (partial cells anywhere above the lowest open level of `hFacC`,
  `hFacW`, or `hFacS`);
- time-varying grid files (`hFacC`/`hFacW`/`hFacS` with more than one record);
- `mesh.crop_bbox` (cut the NetCDF/Zarr files beforehand);
- `UVELMASS` and `VVELMASS` without `mesh.moving_layers`, or one of them beside a
  velocity ([moving_layers.md](moving_layers.md) §11);
- `data.ncinput_w`, `mode.w_source: file`, `data.eddy_velocity`, `mode.var_w`, `mode.w_positive` other than `auto`,
  `mode.var_eta` without `mesh.moving_layers: rstar`, `mode.sigma_layer` other than `null`/`0`, and `mode.sigma_mean: true`;
- a subset of levels in 3-D, or a single non-surface level in 2-D;
- raw `.data`/`.meta` files (convert with `xmitgcm` first).

Also refused on every C-grid (side-velocity) mesh: beaching
without `on_failure` in `criteria`, with `depth` without `dry_mask_var`, or
with `use_eta` / `zone_depth` ([beaching.md](../beaching.md) §6), unequal `kh_zonal` and
`kh_meridional` in 3-D, `em`/`m1` horizontal diffusion, `rk45`, `pchip`
temporal reconstruction,
cutting `mode.max_levels` in 3-D, `iceberg` with diffusion or another module or
`boundaries_as_coast: true`, and `data.aux_streams` with `reader: mitgcm`
for fields other than sea ice (see [nemo/vertical_and_mixing.md](../nemo/vertical_and_mixing.md) §4b, [nemo/refusals.md](../nemo/refusals.md) §6, [cgrid_modules.md](../cgrid_modules.md), [iceberg.md](../iceberg.md) §12, [sea_ice/cgrid.md](../sea_ice/cgrid.md) §14, and [writing_a_cgrid_reader/checks_and_tests.md](../writing_a_cgrid_reader/checks_and_tests.md) §13). For the supported 2-D and 3-D physics modules and auxiliary streams shared by all C-grid meshes, see [cgrid_modules.md](../cgrid_modules.md); for 3-D horizontal mixing (`uniform` or `hastings1970` with `var_kh`, [diffusion/varying_in_3d.md](../diffusion/varying_in_3d.md)) and vertical mixing (`az_const` or `var_az`), see [vertical_and_sampling.md](vertical_and_sampling.md) §4.

Accepted with caveats:

- layers that move are taken at rest unless `mesh.moving_layers: rstar` is set, and
  a free surface that changes the top layer alone (`nonlinFreeSurf > 0` with
  `select_rStar: 0`) always ([vertical_and_sampling.md](vertical_and_sampling.md) §4);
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
| `MITgcm grid: <name> <dims> does not have the dimension '<tile>', which counts the tiles of the other variables` | One grid variable has no tiles, the others do. | Take all grid variables from the same grid file. |
| `MITgcm grid: <name> has <n x ny x nx> points, hFacC <...>: with several tiles every variable must have as many rows and columns as the cells, no side twice` | A tile repeats sides of its neighbour. | Cut the extra row and column off in every tile. |
| `MITgcm grid: <n> wet cells have a corner that is the south-west corner of no cell ...: give a grid file with the corners of all cells, XC_bnds and YC_bnds` | The file holds south-west corners only, and a corner that a wet cell needs is missing (cubed sphere). | Add `XC_bnds` and `YC_bnds`, dimensions `(tile, j, i, 4)`, order south-west, south-east, north-east, north-west. |
| `MITgcm grid: XC_bnds and YC_bnds must hold the corners south-west, south-east, north-east, north-west of every cell, as XG and YG do; ...` | Another order or shape of the corners, or those of another grid. | Put the corners into this order. |
| `MITgcm grid: <n> sides are stored by both of their cells, as the west or south side of each ...` | The tiles do not fit together as those of llc or of the cubed sphere. | Check the tiles of the grid file; this arrangement is not supported. |
| `MITgcm grid: <path> has no <vars>; it holds <present>` | One or more of `XG, YG, hFacC, hFacW, hFacS, dxG, dyG, drF, rA/rAc` is absent from `mesh.meshpath`. | Point `mesh.meshpath` at a complete grid file, or merge split grid variables ([inputs.md](inputs.md) §2). |
| `MITgcm grid: <path> holds <nx> x <ny> of the <Nx> x <Ny> cells, one tile of the run: join the tiles with gluemncbig` | Global attributes `Nx` or `Ny` exceed the array size in `mesh.meshpath`. | Join all `mnc` tiles with `gluemncbig` (or `gluemnc`) before running. |
| `MITgcm grid: <name> has <n> records; the reader takes the layers at rest: give a grid file with one record` | A grid variable carries a time dimension with more than one record. | Supply a static grid file with thicknesses at rest (no time dimension or length 1). |
| `MITgcm grid: <name> is in <units>: pressure coordinates are not supported, the layers must be depths in metres` | `Z`, `RC`, `RF`, or `Zp1` has `units` `Pa` or `pascal`. | Only z-coordinate ocean runs (metres) are supported. |
| `MITgcm grid: the interfaces <name> = ... do not start at 0 or do not fit the layers drF (sum ... m): pressure coordinates and a cut of the levels are not supported` | `RF` or `Zp1` does not start at `0`, does not have `len(drF) + 1` entries, or its differences disagree with `drF` by more than 1 %. | Provide the full z-level grid starting at the surface (`0 m`) with matching `drF` and `RF`/`Zp1`. |
| `MITgcm grid: no cell has an area <rA> above 0` | The areas are 0 or missing in every cell. | Give the grid file of the run, not a cut of blank tiles. |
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
| `mesh.type mitgcm does not support <keys>: a 2-D run uses the top level, and W comes from the fluxes of U and V; remove the keys` | One or more of `mode.sigma_layer` (other than `null`/`0`), `mode.sigma_mean: true`, `mode.var_w`, `mode.var_eta` (without `mesh.moving_layers: rstar`), or `mode.w_positive` (other than `auto`) is set. | Remove the listed keys from `mode:`; `mode.var_eta` is read with `mesh.moving_layers: rstar`. |
| `mode.Fdrift3D: hFacC of the grid file has no levels; set mode.Fdrift3D: false or give the grid with all levels` | 3-D run configured with a 2-D `hFacC` in `mesh.meshpath`. | Set `mode.Fdrift3D: false` for a 2-D run, or supply the 3-D grid file. |
| `data.ncinput_w is not used by mesh.type mitgcm: W comes from the fluxes of U and V; remove it` | `data.ncinput_w` is set. | Remove `data.ncinput_w`. |
| `MITgcm reader: data.<key>: no file matches '<pattern>'` | A glob in `data.ncinput`, `ncinput_v` or `ncinput_scalars` matched no file. | Fix the path or glob pattern. |
| `MITgcm reader: <var> has the dimensions <dims>; the first one must be the time (time or T)` | Velocity or sampled variable lacks a leading `time` or `T` dimension. | Provide time-dependent output with `time` or `T` as the first dimension. |
| `MITgcm reader: the times of <var> in <n> files do not increase: <t0> is followed by <t1>; name only the files of one output stream` | Files matched for one variable overlap or duplicate timestamps. | Narrow the glob or list so each record appears once from one output stream. |
| `mode.<var_u\|var_v>: '<name>' is not in the files, which hold <vars>` | Explicit `mode.var_u` or `mode.var_v` is absent from the opened files. | Fix the variable name or the file list (`data.ncinput` / `data.ncinput_v`). |
| `MITgcm reader: UVELMASS is the velocity times hFac of that moment, and no file tells how the layers of the run moved: set mesh.moving_layers, ...` | The files hold the transport form, and `mesh.moving_layers` is not set. | Set `rstar` or `off` by the namelist of the model run ([moving_layers.md](moving_layers.md) §11), or give `UVEL` and `VVEL`. |
| `MITgcm reader: UVELMASS is the velocity times hFac, <VVEL> the velocity; name two variables of one kind in mode.var_u and mode.var_v` | One component is the transport form, the other one is not. | Name `UVELMASS` and `VVELMASS`, or `UVEL` and `VVEL`. |
| `MITgcm reader: mesh.moving_layers: rstar needs the sea surface height of the model, ETAN, on the times of U, ...` | No `ETAN` (or `Eta`) in `data.ncinput` and `data.ncinput_scalars`. | Add the file that holds it to `data.ncinput_scalars`. |
| `MITgcm reader: mode.var_eta: <SSH> is the sea level corrected for steric change, ice load or air pressure, ...` | `mode.var_eta` names `SSH`, `SSHIBC` or `SSHNOIBC`. | Use `ETAN`. |
| `MITgcm reader: the files hold <ETAN> and <Eta>; set mode.var_eta` | Two candidates for the sea surface height. | Name one in `mode.var_eta`. |
| `MITgcm reader: <name> has <n> levels, it is no sea surface height; set mode.var_eta` | A 3-D variable was taken for the sea surface height. | Name the right variable. |
| `MITgcm reader: the sea surface is no number above the floor in <n> cells of the record of <t>, the first one at <lon>, <lat>` | `ETAN` is `NaN` in a wet cell, or lies below the sea floor. | Check that `ETAN` belongs to the same run and grid. |
| `MITgcm reader: <var> has the tiles <a>, <other> <b>: the tiles must be the same ones in the same order` | Files with other tiles, or in another order. | Take the same tiles out of every file ([tiles.md](tiles.md) §10). |
| `MITgcm reader: <var> has the dimensions <dims>, <other> has '<tile>', which counts the tiles: all files of a run must have the same tiles` | One file has tiles, the other has none. | Use files of one form. |
| `data.time_averaging is not set, and mesh.type mitgcm then takes each stamp as the END of its averaging window, but the time bounds of the files put it at the CENTRE ...` | Means stamped at the centre, as in ECCO v4r4. | Set `data.time_stamp: centre` and `data.time_window` ([time_stamps.md](time_stamps.md) §3). |
| `MITgcm reader: none of <names> is in the files, which hold <vars>; set mode.<var_u\|var_v>` | None of `UVEL`/`U`/`uVeltave` (or `VVEL`/`V`/`vVeltave`) is present and no override is set. | Set `mode.var_u` / `mode.var_v` to the file's velocity names, or set `data.ncinput_v`. |
| `MITgcm reader: the files hold <a> and <b>; set mode.<var_u\|var_v>` | More than one candidate U (or V) variable is present in the files. | Set `mode.var_u` / `mode.var_v` explicitly to select one. |
| `MITgcm reader: <u_name> <dims> and <v_name> <dims> must both be (time, level, y, x) or (time, y, x) with the same levels` | U and V have incompatible rank or different vertical dimensions. | Supply U and V from the same output stream and vertical layout. |
| `MITgcm reader: <var> has <n> records and <u> <m>; the first difference is record <k>: <a> against <b>. All variables of a run must have the same times` | V, `ETAN` or a sampled scalar has a different record count or timestamp from U. | Use files covering the same timestamps for every variable of the run. Snapshots of `ETAN` beside means of U: make their means over each window ([ecco_v4r4.md](ecco_v4r4.md) §12). |
| `MITgcm reader: <var> and <u> are at different levels: <a> against <b>` | V or a 3-D sampled scalar has different level depths (`Z`/`RC`) or `diag_levels` from U. | Use variables written on the same vertical levels. |
| `MITgcm reader: diffusion.var_az: <name> lies on the layer centres (<axis>)` (or `does not lie at the cell centres`, `is not in the files`) | `diffusion.var_az` is missing or not at the cell centres on the layer interfaces (`Zl`, `k_l`, `Zld...`, `Zp1`, `k_p1`). | Name a diffusivity on upper faces (`KPPdiffT`, `KPPdiffS`, `GGL90Kr`), or use `diffusion.az_const` ([vertical_and_sampling.md](vertical_and_sampling.md) §4). Viscosities (`KPPviscA`, `GGL90ArU`, etc.) warn. |
| `diffusion.var_az='<name>': <n> wet cells have no value at an interface above their sea floor in <record>` | Missing value in wet water at a starting record (or at a later record when read). | Check that the diffusivity file matches the grid and times of U. |
| `MITgcm reader: <name> (<files>) has <ny'> x <nx'> points, the cells of <u_name> (<u_files>) are <ny> x <nx>` | A variable in `data.ncinput_scalars` does not have the horizontal cell-centre shape `(u.shape[-2], v.shape[-1])` (for example, it carries U's extra column). | Supply cell-centre variables on the `(ny, nx)` grid matching `hFacC`. |
| `MITgcm reader: the sampled variable '<name>' (mode.sample_vars, statistics.variables or a module) is not in the files of data.ncinput, which hold <vars>` (plus `, nor in those of data.ncinput_scalars, which hold <s_vars>` when `data.ncinput_scalars` is set) | A requested scalar is missing from `data.ncinput` and `data.ncinput_scalars`. | Add the file holding that variable to `data.ncinput` or `data.ncinput_scalars`, or fix its name. |
| `MITgcm reader: <var> holds level <k> alone; a sampled variable has all layers, or is one of the surface` | A 4-D sampled diagnostic has size 1 in depth with `diag_levels != 1`. | Supply all layers of the variable, or a surface field. |
| `MITgcm reader: <var> <dims> lies on the sides or corners of the cells; only variables at the cell centres can be sampled` | A sampled variable shares U's x dimension or V's y dimension. | Sample only cell-centre variables (for example `THETA`, `SALT`, `ETAN`). |
| `MITgcm reader: <var> has the levels <dim>, U has <layers>; only variables in the layers of U, or without levels, can be sampled` | A 4-D sampled variable sits on a different vertical axis from U (for example `WVEL` on `Zl`). | Sample only layer-centre or 2-D surface variables. |
| `MITgcm reader: <U\|V> has <ny'> x <nx'> points, the grid <ny> x <nx> cells: files of another grid` | Velocity horizontal shape differs from `(ny, nx)` by more than 1 point (the optional `mnc` extra row/column). | Point `mesh.meshpath` and `data.ncinput` at the same MITgcm run. |
| `MITgcm reader: <U\|V> has <n x ny' x nx'> points, the grid <n x ny x nx> cells: files of another grid, or with the sides at the joints twice` | The tiles of the velocities have another size or number than those of the grid. | Use the grid file of the run; cut off sides that a tile repeats. |
| `MITgcm reader: the coordinate <XG\|YG> of the velocities is not that of the grid file: files of another grid` | 1-D `XG` or `YG` coordinate in the velocity file disagrees with the grid file. | Use the grid file that matches the velocity files. |
| `MITgcm reader: the velocities have <n> levels, the grid has <K>; a 3-D run needs all of them` | 3-D run given surface-only or level-subset velocity files. | Provide all `K` levels for a 3-D run, or set `mode.Fdrift3D: false`. |
| `MITgcm reader: level <k> of the velocities is <at>, that of the grid goes from <z0> to <z1> m` | Velocity `Z`/`RC` depth lies outside layer `k` of the grid, or `diag_levels` does not match `1 .. K` (or `1` in 2-D). | Provide velocities on the grid's levels starting from level 1. |
| `MITgcm reader: <U\|V> has no number at <n> open sides in the record of <t>: a grid file of another run?` | `NaN` found on an open side (`hFacW > 0` or `hFacS > 0`) in record `<t>`. | Check that `mesh.meshpath` matches the data files and that the record is not corrupted. |

In addition, the reader registry refuses `data.ncinput_u` and
`data.ncinput_eta` for `mesh.type: mitgcm` (`data.ncinput_scalars` is
supported), and `side_checks.refuse_run` and the module capability table
enforce the shared C-grid refusals listed in [nemo/refusals.md](../nemo/refusals.md) §6 and
[writing_a_cgrid_reader/checks_and_tests.md](../writing_a_cgrid_reader/checks_and_tests.md) §13.
