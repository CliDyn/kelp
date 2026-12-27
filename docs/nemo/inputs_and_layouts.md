# NEMO: supported layouts and inputs

> **Covers:** global and regional NEMO C-grid raster layouts, halo and north-fold detection, open crop edges, mesh files (`mesh_mask.nc`, `domain_cfg.nc`), velocity and scalar files (`data.ncinput`, `ncinput_u`, `ncinput_v`, `ncinput_scalars`), and NEMO/XIOS time stamps.
> **Index of the guide:** [nemo.md](../nemo.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/readers/nemo/reader.py:NemoReader`, `src/kelp/readers/nemo/_mesh.py:build_nemo_cgrid_mesh`, `src/kelp/readers/nemo/_layout.py:detect_nemo_cgrid_layout`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

## 2. Supported layouts

The layout is read from the coordinates (exact identities between the T and F
points), never from a key. Every raster is brought to one canonical (halo)
form, so the seam and the fold are interior edges and particles cross them.

| layout | halo columns / row | seen with | validated on |
|---|---|---|---|
| global, F-point-pivot fold | yes | ORCA05, ORCA1 | ORCA05 (2-D and 3-D, real data) |
| global, T-point-pivot fold, halo-free (NEMO >= 4.2, `Iperio=1`) | no | eORCA025 and other ORCA2/025/12 and eORCA output | eORCA025 northern rows and southern band (real data) |
| global, T-point-pivot fold with halos (NEMO <= 4.0) | yes | ORCA2 | ORCA2 CMIP5 (IPSL-CM5A-LR): topology only (no `mesh_mask`, no W) |
| global, F-point-pivot fold, halo-free | no | | synthetic tests only |
| regional box, periodic channel, crops of any of the above | no | GYRE, AGRIF-free regional configs, extracts | GYRE-like synthetic grids; ORCA05 / eORCA025 crops |

A crop (a raster narrower or shorter than its parent file) is detected when the
file's `Iperio`/`NFold`/`NFtype` flags claim more than the raster shows. The
raster edges are then **open**: where water reaches an edge a particle leaves
the domain and is absorbed. It ends OUTSIDE with the label
`OUT_OF_BOUNDS`, or `INTERPOLATION_FAILED` when an RK stage crossed the edge
first (so count both as an exit). The layout and the open edges are printed at
load and by `kelp info` (`mesh layout: ...`), and stored as the output attribute `mesh_layout`.

Refused at load: a partial-width raster whose fold identities hold (a crop
symmetric about a pivot), zero-filled mesh tiles (land-processor elimination),
a pole row, a wet cell at a fold pivot, coincident nodes, a contradiction
between the flags and the raster, and any halo or fold copy of u, v (every
record), `tmask`, `e1t/e2t`, `e2u/e1v`, `e3t_0/e3u_0/e3v_0` that differs from its
canonical point (stale halos, a wrong grid file). Copies that are missing altogether are no error:
several published global CMIP6 files write every point once and leave the halo
columns, the halo row and the mirrored half of the fold row empty; these are filled
from the cells they repeat. T/S samples, bathymetry and
the thicknesses `e3t`, `e3u`, `e3v` of the model output are canonicalised silently.
The positions of the T points allow for a few stray copies, which some published ORCA1
grids have: when at most one repeated T point in 200 lies elsewhere than the cell it repeats, KELP
takes the position of that cell and says so at mesh load. The corners (F points) must
agree exactly.

## 3. Inputs

`mesh.meshpath` is a `mesh_mask.nc` or a `domain_cfg.nc`:

- always `glamf`, `gphif`, `tmask` (a `domain_cfg` without `tmask`: the mask is
  `level <= bottom_level`), the T coordinates `glamt/gphit` or
  `nav_lon/nav_lat` (layout detection), `e2u`, `e1v` (face widths; absent in 2-D: plane
  lengths, logged; required in 3-D);
- for 3-D also `e3t_1d`, `e1t`, `e2t`, and `e3t_0`, `e3u_0`, `e3v_0` for
  partial cells (absent: full reference cells; a `zps` vertical grid without them is
  refused by a 3-D run, and in a 2-D run gives full reference cell floors that are
  too deep for grounding, logged at mesh load; [iceberg/physics.md](../iceberg/physics.md) §2.7).

A 2-D run (`mode.Fdrift3D: false`) reads the surface faces only and does not
use the 3-D tables of a mesh file (levels, partial cells): a standard 3-D
`mesh_mask` / `domain_cfg` gives the same trajectories as its 2-D form.

The model output is `data.ncinput` (the grid_T file(s)), with the grid_U /
grid_V siblings derived by swapping the `grid_T` token in the file
name. Files without that token take `ncinput_u`, `ncinput_v` explicitly
(`ncinput_w` is refused: W is computed from continuity, or 0 with `mode.w_source: zero`, [vertical_and_mixing.md](vertical_and_mixing.md) §4).
Variables that live outside `data.ncinput` (such as temperature, salinity,
biogeochemical tracers, or a vertical diffusivity field `diffusion.var_az` in a
`grid_W` file) can be supplied through `data.ncinput_scalars`. Each of these
path keys (`ncinput`, `ncinput_u`, `ncinput_v`, `ncinput_scalars`) accepts a
single file, a glob (sorted; no match refuses), or a list of files and globs
(each glob entry is expanded in place); several files per grid or variable are
joined along time (each file may have its own time epoch; the joined axis must
be strictly increasing; grid_U, grid_V, and every scalar variable must share
the same timestamps). A list joins files of the same variables; a list of files with
different variables, such as `[uo.nc, vo.nc]`, is refused: give each variable its own key.

**Thickness of the layers (3-D).** If the layers of the model move with the sea
surface, keep `e3t` in the grid_T files and `e3u`, `e3v` in the grid_U and grid_V
files: KELP reads them from there, under exactly these names, and moves the layers
([moving_layers.md](moving_layers.md) §4a).

For `data.ncinput_scalars`, a variable found in `data.ncinput` is taken from
there (the main file wins); any remaining requested variable is read from the
files of `data.ncinput_scalars` that hold it, grouped per variable so different
variables may be split across time in different ways, while files holding none
of the requested variables are not read further. Every variable read from
`data.ncinput_scalars` must have the same horizontal raster size `(ny, nx)` as
grid_U and the same timestamps record for record. For `diffusion.var_az` on the
W points (`votkeavt`, `avt`, `difvho`), name the `grid_W` file(s) in
`data.ncinput_scalars`: the reader never searches for a neighbouring `grid_W`
file automatically, and the vertical velocity inside that `grid_W` file is
never read. `kelp info` lists the files selected from `data.ncinput_scalars`
under `Separate files:`. `data.ncinput_scalars` is supported with
`mesh.nemo_grid: cgrid` only and is refused on the T-point path.

Velocity names `uo`/`vozocrtx`, `vo`/`vomecrty`
are found by alias, others by `mode.var_u`/`var_v`; `sample_vars` take exact
names. Record times are set as for every reader. NEMO/XIOS stamps a mean at the
CENTRE of its averaging window (`time_counter` == `time_centered`), so for means
use `time_stamp: centre` with `time_window` (`calendar_month`, `"5 d"`, ...);
`time_averaging: mean` assumes window-end stamps and would place the records
half a window early. Snapshots: `time_averaging: instant`, or `time_stamp:
instant` with the cadence as `time_window`.

Land values in the velocity files (0 or NaN) are irrelevant: the faces a
`tmask` closes are zeroed from the mask, never from the file.
