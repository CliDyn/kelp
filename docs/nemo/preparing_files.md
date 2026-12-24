# NEMO: preparing files, a mesh file for published output

> **Covers:** how to make a `mesh_mask.nc` when only published model output (CMIP6, native grid) is at hand: the variables KELP needs, what they follow from, one script, the narrow straits, the configuration, and how to check the result.
> **Index of the guide:** [nemo.md](../nemo.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/readers/nemo/reader.py:NemoReader`, `src/kelp/readers/nemo/_mesh.py:build_nemo_cgrid_mesh`, `src/kelp/readers/nemo/_vertical.py:_check_zps_rule`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

## 10. A mesh file from published output

**First ask for the file of the model run itself.** The `mesh_mask.nc` or `domain_cfg.nc`
of the run holds every number below exactly and is always better than a rebuilt one.
CMIP6 does not publish it. The recipe here is for global ORCA output on the native
grid (grid label `gn`); output on another grid (`gr`) has lost the C-grid and cannot be used.

### 10.1 What a run needs and where it comes from

| Variable | Run | Taken from | Quality |
|---|---|---|---|
| `glamt`, `gphit` (cell centres) | 2-D, 3-D | longitude and latitude of the `thetao` file | exact |
| `glamf`, `gphif` (north-east corners) | 2-D, 3-D | the cell bounds of the `thetao` file | exact in the files of section 10.6, apart from the first row |
| `tmask` (wet cells) | 2-D, 3-D | `thetao` has a value | exact |
| `e2u`, `e1v` (lengths of the east and north sides) | 3-D; in 2-D optional | great circles between the corners | as the cell area below, but **2 to 8 times too long in narrow straits** (section 10.3) |
| `e1t`, `e2t` (their product is the cell area) | 3-D | mean of opposite sides | within 0.5 % of the published `areacello` |
| `e3t_1d` (layers at rest) | 3-D | level bounds of the `thetao` file | within 0.13 % of the model's layers |
| `e3t_0` (thickness of each cell at rest) | 3-D | `e3t_1d`; in the lowest wet cell `thkcello` | as `e3t_1d` |
| `e3u_0`, `e3v_0` (thickness of the sides) | 3-D | the smaller of the two cells beside the side, the rule of NEMO's partial steps | as `e3t_0` |

**Thickness that changes in time.** `thkcello` is published once (table `Ofx`, for
example CanESM5) or for every month (table `Omon`). In the second case the layers of a column
stretch together with the sea level, by up to about 10 % in shallow water. The mesh file must hold the
layers at rest, so the script takes one record and divides each column by its stretching, which it
reads from the cells above the lowest one: at rest these are as thick as their level. KELP moves the layers in a run only when the `grid_T` files hold the
thickness under the name `e3t` ([moving_layers.md](moving_layers.md)); `thkcello` is not read, and with published files
the layers stay at rest. If you have your own NEMO output, keep `e3t`, `e3u` and `e3v` in it. At river mouths
the top layer stretches differently from the rest; the median over the column passes over it.
`deptho` does not replace `thkcello`: in EC-Earth3 it contradicts the number of wet levels in
2492 of 65082 columns, and the files of CNRM-CM6-1 hold depths of cell centres under this name.
Without `thkcello` make a mesh for 2-D runs.

### 10.2 The script

It needs one `thetao` file and one `thkcello` file of the same model (any period) and writes
`mesh_mask.nc`. With `THKCELLO = None` it leaves the vertical grid out; such a file serves 2-D runs,
and a 3-D run on it is refused. It uses about 1 GB of memory for a 1 degree grid with 75
levels and 11 GB for a 1/4 degree grid.

```python
import numpy as np
import xarray as xr

THETAO = "path/to/thetao.nc"                  # temperature: cells with their corners, levels, land
THKCELLO = "path/to/thkcello.nc"              # layer thickness; None for a mesh of 2-D runs

T = xr.open_dataset(THETAO, decode_times=False)
wet = np.isfinite(T["thetao"][0].values)      # first record; land has no value
name = {T[v].attrs.get("standard_name"): v for v in T.variables if T[v].ndim == 2}
lon, lat = (T[name[s]].values.astype(float) for s in ("longitude", "latitude"))
ny, nx = lat.shape

# corners of the T cells in the order SW, SE, NE, NW, found in a southern row, where the grid is regular
clon, clat = (T[T[name[s]].attrs["bounds"]].values.astype(float) for s in ("longitude", "latitude"))
dx = np.median((clon[ny // 3] - lon[ny // 3, :, None] + 180) % 360 - 180, axis=0)
dy = np.median(clat[ny // 3] - lat[ny // 3, :, None], axis=0)
order = [np.argmin(dx + dy), np.argmax(dx - dy), np.argmax(dx + dy), np.argmin(dx - dy)]
clon, clat = clon[..., order], clat[..., order]
for c in (clon, clat):
    c[0, :, [2, 3]] = c[1, :, [1, 0]]         # several files have no usable corners in the first row
def side(a, b):
    """Length (m) of the side from corner a to corner b: a great circle on NEMO's sphere."""
    x1, y1, x2, y2 = (np.radians(c) for c in (clon[..., a], clat[..., a], clon[..., b], clat[..., b]))
    s = np.sin((y2 - y1) / 2) ** 2 + np.cos(y1) * np.cos(y2) * np.sin((x2 - x1) / 2) ** 2
    return np.round(2 * 6371229.0 * np.arcsin(np.sqrt(s)), 3)
south, east, north, west = side(0, 1), side(1, 2), side(3, 2), side(0, 3)

# thickness at rest: the level bounds; in the lowest wet cell its own, freed of the stretching by the sea level
dz = np.diff(T[T[T["thetao"].dims[1]].attrs["bounds"]].values.astype(float), axis=1)[:, :, None]
thk = xr.open_dataset(THKCELLO, decode_times=False)["thkcello"] if THKCELLO else dz + 0 * wet
thk = np.asarray(thk[0] if thk.ndim == 4 else thk)
lowest = wet & (np.arange(len(dz))[:, None, None] == wet.sum(axis=0) - 1)
ratio = np.where(wet & ~lowest, thk / dz, np.nan)                 # the stretching, equal in a whole column
stretch = np.nan_to_num(np.nanmedian(ratio, axis=0), nan=1.0)     # 1 in columns of one cell
print("largest difference of a full cell from its level:", np.nanmax(np.abs(ratio / stretch - 1)[1:]))
e3t = np.where(lowest, thk / stretch, np.where(wet, dz, np.nan))

# halo columns, halo row and the pivot of the north fold, seen in the coordinates
x, y = np.radians(lon), np.radians(lat)
p = np.stack([np.cos(y) * np.cos(x), np.cos(y) * np.sin(x), np.sin(y)], axis=-1)
same = lambda a, b: np.median(np.abs(a - b)) < 1e-6
h = int(same(p[:, 0], p[:, -2]))
top, i = p[-3:, h:nx - h], np.arange(nx - 2 * h)
t_pivot = same(top[-1], top[-3, -i]) or same(top[-1], top[-1, -i])
halo_row = int(same(top[-1], top[-3, -i]) or same(top[-1], top[-2, ::-1]))
print(f"halo columns: {bool(h)}, halo row: {bool(halo_row)}, pivot: {'T' if t_pivot else 'F'}")
own = np.s_[..., :ny - halo_row, h:nx - h]                        # the raster without the halo
e = e3t[own]
behind = e[:, -2][:, -i] if t_pivot else e[:, -1, ::-1]           # the row north of the last one
right, up = np.roll(e, -1, axis=2), np.concatenate([e[:, 1:], behind[:, None]], axis=1)
out = xr.Dataset({"glamt": (("y", "x"), lon), "gphit": (("y", "x"), lat), "glamf": (("y", "x"), clon[..., 2]),
                  "gphif": (("y", "x"), clat[..., 2]), "e3t_1d": ("z", dz[:, 0, 0])})
at_water = lambda length, *cells: np.where(np.isfinite([c[0] for c in cells]).any(axis=0), length[own], np.nan)
for key, a in {"tmask": 1.0 * np.isfinite(e), "e3t_0": e, "e3u_0": np.minimum(e, right), "e3v_0": np.minimum(e, up),
               "e2u": at_water(east, e, right), "e1v": at_water(north, e, up),
               "e1t": at_water((south + north) / 2, e), "e2t": at_water((west + east) / 2, e)}.items():
    full = np.full(a.shape[:-2] + (ny, nx), np.nan)               # the halo stays empty: KELP fills it
    full[own] = a
    out[key] = (("z", "y", "x")[-a.ndim:], full)
out.drop_vars([] if THKCELLO else ["e3t_1d", "e3t_0", "e3u_0", "e3v_0"]).to_netcdf("mesh_mask.nc")
```

Some published files repeat the first and last columns and the row beyond the north fold, some
do not, and some leave them empty. The script finds out which, computes across the seam and the fold, and leaves
the repeated points empty; KELP fills them ([inputs_and_layouts.md](inputs_and_layouts.md) section 2).
"Largest difference of a full cell" should be below 0.002. A larger number means that some column has
layers other than its levels; the script gives them the thickness of the level. In UKESM1-0-LL it is 0.095, from two
columns in Denmark Strait. If many columns differ, the model has another vertical grid and the mesh is not usable in 3-D.

### 10.3 Narrow straits: do not skip this for 3-D

NEMO narrows the sides of single cells in straits that are smaller than a cell. The corners do not
show this. With the lengths of the script the flow through such a side is several times too large, and
because KELP computes the vertical velocity from continuity, the cells beside the strait get vertical
velocities of 100 m per day and more, up to the surface. The published mass transports `umo` and `vmo` hold the
true length. This second script compares them with the velocities of the same record, corrects the sides whose
transport is less than 0.8 of the expected one in all levels alike, and prints them:

```python
import numpy as np
import xarray as xr

mesh = xr.open_dataset("mesh_mask.nc").load()
for speed, transport, length, thickness in (("uo", "umo", "e2u", "e3u_0"), ("vo", "vmo", "e1v", "e3v_0")):
    v, m = (xr.open_dataset(f"path/to/{name}.nc", decode_times=False)[name][0].values.astype(float)
            for name in (speed, transport))                       # the same month
    expected = 1026.0 * v * mesh[length].values * mesh[thickness].values               # kg/s
    m, expected = (np.where(np.isfinite(m * expected), a, 0.0) for a in (m, expected))
    mm, me, ee = ((a * b).sum(axis=0) for a, b in ((m, m), (m, expected), (expected, expected)))
    alike = (me > 0) & (me > 0.999 * np.sqrt(mm * ee))            # the same profile over depth
    factor = np.divide(me, ee, out=np.ones_like(me), where=alike)
    factor /= np.median(factor[alike])                            # the model's reference density
    narrow = alike & (factor < 0.8)
    mesh[length].values[narrow] *= factor[narrow]
    for j, i in np.argwhere(narrow):
        print(f"{length} at {float(mesh.gphit[j, i]):.1f} N {float(mesh.glamt[j, i]):.1f} E:",
              f"{float(mesh[length][j, i]) / 1000:.1f} km")
mesh.to_netcdf("mesh_mask_straits.nc")
```

On the 1 degree grid (ORCA1) of the five models in the table below it finds these sides, with lengths that agree
between the models to 0.5 km:

| Side | Where | Length | Between the corners |
|---|---|---|---|
| `e2u` | Strait of Gibraltar | 20 km | 89 km |
| `e2u` | Dardanelles, Sea of Marmara (40.3 N, 26 to 27 E) | 10 km | 69 km |
| `e1v` | Lombok Strait (9 S, 115.5 E), Ombai Strait (9 S, 124.5 E) | 13 km | 110 km |
| `e1v` | Timor passage (9 S, 127.5 E), in CanESM5 only | 20 km | 110 km |
| `e1v` | west and east of Halmahera (2 S, 126.5 E and 129.5 E) | 30 km and 50 km | 111 km |

The Dardanelles did not come out for CNRM-CM6-1 and IPSL-CM6A-LR, where the profiles of the one month used are less alike.
On the 1/4 degree grid of CNRM-CM6-1-HR it finds none. If a model publishes no `umo` and `vmo`, look for the straits with
the check of section 10.5 and set the lengths by hand. In a 2-D run the lengths matter as well: with too long a
side the particles pass the strait too fast by the same factor. The second script needs the vertical grid of the first one.

### 10.4 The configuration

CMIP6 publishes one variable per file, so each velocity has its own key and every other
variable goes to `data.ncinput_scalars`. The time stamps lie in the middle of the averaging window: use
`time_stamp: centre`, not `time_averaging: mean` ([inputs_and_layouts.md](inputs_and_layouts.md) section 3).

```yaml
mode:
  Fdrift2D: false
  Fdrift3D: true
  time_dir: 1.0
  sample_vars: [thetao, so]

numerics:
  dt: 3600.0
  integrator: rk4
  output_freq: 24
  temporal_interp: true

mesh:
  type: nemo
  meshpath: path/to/mesh_mask_straits.nc
  nemo_grid: cgrid
  rotation: fesom2                  # the grid reaches the Arctic

data:
  ncinput: path/to/thetao.nc        # a file, a glob or a list; several files are joined along time
  ncinput_u: path/to/uo.nc
  ncinput_v: path/to/vo.nc
  ncinput_scalars: path/to/so.nc
  inicloud: particles_3d.dat
  output_path: nemo_cmip6_3d.zarr
  time_stamp: centre
  time_window: calendar_month       # monthly means (table Omon)

time:
  start_time_idx: 0
  n_steps: 480
```

Monthly means contain no eddies and no tides. In the 1 degree models the effect of the eddies on tracers
is an extra, parametrised transport that `uo` and `vo` do not contain.

### 10.5 Checking the result

1. **`kelp info config.yaml`.** The `mesh layout:` line must name the north fold and `E-W periodic`, and only `S` as
   open edge. The number of `elements` is that of the wet cells plus the dry cells around them (in the 1 degree
   models of section 10.6 about 65 100 plus 4 500; the check below prints the first number). KELP compares every
   repeated point with its original and the side thicknesses with the rule of the partial steps, and refuses a mesh
   that contradicts itself.
2. **Closed sides.** They follow from `tmask`, so no water crosses the coast. `Seeds:` must count no particle on land
   when all seeds lie in wet cells. After the run a variable of `mode.sample_vars` has a value at every record of a
   particle in the water; a missing value means a dry cell.
3. **The vertical velocity at the surface.** It is what remains of the continuity sum, the motion of the sea surface, and must
   be small. This is the check that finds wrong lengths and thicknesses. The script reads the layers at rest; in a run
   with moving layers this number is 0 by construction, and the `moving layers:` line gives the surface residual instead:

```python
import numpy as np
from kelp.core.config import load_config
from kelp.readers import get_reader

config = load_config("config.yaml")
config.mesh.rotation = None                                       # places in longitude and latitude
reader, data = get_reader("nemo"), config.data
mesh = reader.load_mesh(config.mesh)
ds = reader.open_dataset(data.ncinput, u_path=data.ncinput_u, v_path=data.ncinput_v)
wet = mesh.sides.n_wet
w = 86400 * np.abs(reader.read_velocities(ds, 0, mesh, mode_cfg=config.mode).w[0, :wet])
print(wet, "wet cells; w at the surface (m/day): median, 99.9 %, largest:", np.percentile(w, [50, 99.9, 100]))
for c in np.argsort(-w)[:12]:
    print(f"{mesh.elem_center_lat[c]:.1f} N {mesh.elem_center_lon[c]:.1f} E: {w[c]:.1f} m/day")
```

In the 1 degree models, with the lengths of section 10.3, the median was 0.002 to 0.004 m/day, 99.9 % of the cells
stayed below 0.3 m/day, and the largest value was below 1 m/day (4.3 m/day in UKESM1-0-LL). Without these lengths the
largest values were 97 to 148 m/day, all beside straits. In the 1/4 degree model 99.9 % of the cells stayed below 1.8
m/day, with 11 m/day at the Antarctic ice shelves. There and at river mouths some metres per day are no error of the
mesh: the water that the model adds below the surface is probably the cause, because continuity cannot see it in `uo`
and `vo`. A value of many tens of metres per day marks a side with a wrong length or a cell with a wrong thickness;
the script lists the places. (Without the rotation KELP warns about the cells near the pole; that does not matter
here.)

### 10.6 On which models this was run

Exactly the scripts and the configuration of this page were run on three monthly records (October to December) of these
models, followed by a 3-D run of 424 particles over 20 days, some of them seeded at the seam, at the north fold and in
the straits. In every run all particles stayed in the water, and nothing was refused.

| Model | Grid, levels | Repeated points in the files | Largest w at the surface (m/day), before and after section 10.3 | w against the published `wo` near 100 m: rms difference, rms of `wo` (m/day) |
|---|---|---|---|---|
| CNRM-CM6-1 | 1 degree, 75 | columns and row present, without values in `thetao` | 112, 0.5 | 0.010, 0.55 |
| CNRM-CM6-1-HR | 1/4 degree, 75 | columns and row present, with values | 11, 11 (no narrow side found) | 0.16, 2.3 |
| IPSL-CM6A-LR | 1 degree, 75 | columns and row present, without values in `thetao` | 132, 0.9 | `wo` was not at hand |
| CanESM5 | 1 degree, 45 | none | 148, 0.2 | 0.002, 0.58 |
| HadGEM3-GC31-LL | 1 degree, 75 | none | 107, 0.9 | 0.014, 0.54 |
| UKESM1-0-LL | 1 degree, 75 | none | 97, 4.3 (the two columns in Denmark Strait) | 0.029, 0.60 |

CMCC-CM2-SR5 publishes no `thkcello`: a mesh with `THKCELLO = None` and a 2-D run of the same length worked. The mesh of
EC-Earth3 is refused: its published corners at the north fold do not repeat (up to 68 km off).

**For any other model check:** that the grid label is `gn` and that `uo` and `vo` lie on the sides of the cells (their
longitudes and latitudes differ from those of `thetao` by half a cell); that land has no value in `thetao`; that the
number printed by the script is below 0.002; the three checks of section 10.5; and, where `wo` is published, w against
it, as in the table. Grids with cavities under ice shelves and terrain-following levels are refused
([refusals.md](refusals.md) section 6).
