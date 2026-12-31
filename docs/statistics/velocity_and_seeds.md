# The velocity a run reads, and seeds weighted by transport

> **Covers:** `sample_velocity`, `FlowSampler`, and `utils/seed_by_transport.py`.
> **Index of the guide:** [statistics.md](../statistics.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/statistics/velocity.py:sample_velocity`, `src/kelp/statistics/seeding.py:seeds_by_transport`, `utils/seed_by_transport.py`.

### 6.18 The velocity a run reads: `sample_velocity` and `FlowSampler`

`kelp.statistics.sample_velocity(config, lon, lat, z=None, *, release_sec=0.0)`
returns the horizontal velocity that the run of a configuration reads at given
points, for particles released `release_sec` seconds after the start: the eastward
and northward components in m s⁻¹, geographic, in the sense of the flow (also for a
backward run), with the eddy-induced velocity when the run adds it
(`data.eddy_velocity`), NaN where the run has no velocity (outside the mesh; with
velocities on the cell sides outside every wet cell; above the base of an ice shelf).
A configuration whose modules mask the primary
velocity with an ice concentration (pure ice), lock particles to a stream ice
velocity (two-state sea ice), or add a velocity of their own (`windage`, `stokes`,
`oil`, `iceberg`) is refused: the sampler would return another velocity than the one
the run moves with. `FlowSampler(config)` keeps the data open for many
calls (`velocity(lon, lat, z=None, *, release_sec=0.0)`, `release_instant`,
`bed_depth`, `close`, and use as a context manager); `config` is an `AppConfig` or
the path of its YAML file and is never changed.

```python
from kelp.statistics import FlowSampler

with FlowSampler("run.yaml") as fs:
    u, v = fs.velocity([5.0, 5.1], [60.0, 60.0], [10.0, 10.0], release_sec=86400.0)
    bed = fs.bed_depth([5.0, 5.1], [60.0, 60.0])   # metres, positive down
```

**What it serves.** The sample is the velocity the run's step evaluates first at the
point: the run's field at the instant (the two records blended in time, then
interpolated in space with the run's `numerics.uv_interp`, its layer or depth rule
and, with velocities on the cell sides (NEMO `nemo_grid: cgrid`, MITgcm, Oceananigans,
MOM6, ICON-O, ROMS, `lonlat_centre`), its side fluxes). The time axis is the run's own: the
record times from the reader or from `data.time_stamp` / `data.time_window`, or
shifted to the window centres under `data.time_averaging: mean`; without
`data.time_averaging` the mesh type's default applies as in a run (`mean` for
FESOM2, HEALPix, MITgcm, and ICON-O, `instant` for the others). The run starts at `time.start_date`,
forward or backward. A release offset stands for the release step `r =
rint(release_sec / dt)` (the rule of the seed file's fourth column), and
`release_instant(release_sec)` returns `r` and its instant: with temporal
interpolation the run's clock at the start of step `r` (advanced by `dt` per step
and set onto a record whenever a multistage step reaches it), in discrete mode the
record `start + r × direction`; `time.on_exhausted: cycle` wraps the instant as the
run does. On a sigma mesh the layer is taken from the surface at the instant; on a
rotated mesh the points are rotated into the mesh frame and the velocity turned
back to geographic components; a point in the ghost band of a periodic window is
folded into the window. The sample equals the start velocity of the run's step at
that release step bit for bit. With `numerics.temporal_reconstruction: pchip` the
field is the linear blend of the two bracketing records (equal to the run on a
record). In a 3-D run `z` (metres, positive down) is required; in a 2-D run it is
refused.

**What it refuses**, naming the key, before any data variable is read:

- a configuration without `numerics.dt` (a run can detect the step from the
  records; the sampler needs it to place the release steps);
- a configuration without `time.start_date` (a run that starts at
  `time.start_time_idx` or, backward, at `time.end_time_idx`): the sampler takes
  the start from a date, as a driver of resumable legs does;
- a dataset whose time coordinate cannot be decoded into dates.

Every other configuration that a run refuses before its first step is refused with
the run's own functions, messages and order: `mode.uv_vertical`, the discrete
cycle and `dt`, the starts of the realizations and the step grid of RK
integrators, `time.max_age_days`, `time.release_dates`, the diffusion composition,
the probes of `mode.sample_vars` and `beaching.dry_mask_var`, the option checks
(the velocity layout, the exact C-grid options, NEMO in 3-D off the C-grid path,
a spatially varying Kh, the periodic windows, rk45, vertical diffusion) and the
beaching inputs. A release offset must be a finite number ≥ 0. An instant outside the records under
`time.on_exhausted: stop` raises an error with the instant and the range of the
records, and a record that the run's step at the instant reads and that the reader
refuses gives the reader's error here as in the run. The refusals of the seeds,
the outputs, the restarts and the `statistics:` section stay with the run, which
the sampler does not start; in a multi-realization run the first realization's
start is used (the starts of the others are checked).

**`bed_depth(lon, lat, *, release_sec=0.0)`** (3-D runs) gives the depth a particle
of the run is kept above: on a z-level mesh (FESOM2, HEALPix, FESOM 1.4) the bed
of the cell that holds the point ([vertical/bounds.md](../vertical/bounds.md) §4;
outside the mesh, the nearest node's depth), never below the deepest level of the mesh; on a sigma
mesh (FESOM-C, FVCOM) the depth of the deepest interface the run keeps, `(1 − sigma[-1])·H`
with the column height `H = max(depth + eta, Dmin)` at the release instant,
interpolated as the run's step interpolates it (`numerics.w_interp`): that is `H`
itself unless `mode.max_levels` cuts the levels above the bed;
with velocities on the cell sides the floor of the cell that holds the point (the partial
bottom cell's own thickness for shrunk partial cells; with layers that move with the sea
surface, the depth of the floor below the surface at the release instant), at and below
which the run's velocity is zero (0 in a dry cell, NaN outside every cell).

The module is imported lazily as `kelp.statistics.sample_velocity` /
`kelp.statistics.FlowSampler`; neither a run nor `kelp info` imports it. It opens
its own dataset, reads in the calling thread only the records the run's step at an
instant reads, keeps its own snapshot cache, and does not use
`numerics.shared_fields_dir`, `prefetch_size` or `prefetch_background`, which
change where and when a run reads its records but never their values.

### 6.19 Seeds weighted by transport: `utils/seed_by_transport.py`

`utils/seed_by_transport.py` writes a seed file along a section whose fifth column
is the volume transport each seed carries (m³ s⁻¹), computed from the velocity the
run of a configuration reads (§6.18). A run that reads the file with
`statistics.weights` and weighted items sums those weights where the particles
cross lines or faces: the sense of each crossing gives the transport its sign, so
the weighted crossings of the release section add up to the section transport, and
the faces of a `face_transports` item and the streamfunctions of [§6.16](transports.md) are
transports.

```bash
python utils/seed_by_transport.py job.yaml [--force]
```

The job file (an example with comments: `utils/seed_by_transport_example.yaml`;
paths relative to the job file; every key checked, unknown keys refused):

| Key | Default | Meaning |
|---|---|---|
| `config` | required | the run configuration (YAML): mesh, data, time with `start_date`, numerics with `dt`, mode |
| `section` | required | `{file: section.geojson}` or `{inline: [{name, coords: [[lon, lat], ...]}]}`, as `crossings.lines` ([§5.4](places.md)); several lines are seeded one after another; a line with `depth_range` is refused (the depth cells are `depth_edges`) |
| `max_piece_km` | `5.0` | the section is cut into pieces of at most this length, as a `crossings` item cuts it |
| `depth_edges` | — | 3-D runs (required there, refused in 2-D): at least two finite, strictly increasing depths ≥ 0 (m, positive down; 0 is the surface) |
| `thickness` | — | 2-D runs (required there, refused in 3-D): the layer thickness (m), a finite number above 0 |
| `release_sec` | required | a non-empty list of release offsets from the run's start (s): each finite, ≥ 0, a whole number of `numerics.dt` (to 1e-6 steps), two entries never on the same step, and before the run's last step (`time.n_steps` or `time.duration_days`) |
| `max_transport` | required | the largest transport of one seed (m³ s⁻¹), a finite number above 0; write `10000.0` or `1.0e+4` (YAML reads `1e4` and `1.0e4` as text) |
| `direction` | `both` | `positive`, `negative` or `both`: keep the sub-cells whose transport goes toward the `+` side of the section, away from it, or both |
| `output` | required | the seed file to write (its folder must exist; an existing file needs `--force`) |

**The quadrature.** Every piece `A → B` of the section times every depth cell
`[z_lo, z_hi)` times every release instant is one cell. With 111 120 m per degree
and the cosine at the piece's mean latitude (the piece on its local tangent plane),
`dx = wrap180(lon_B − lon_A)·cos(mean lat)·111 120`, `dy = (lat_B − lat_A)·111 120`,
and the transport through the whole cell carried by the velocity `(u, v)` at a point
of it is `T = (v·dx − u·dy)·(z_hi − z_lo)`: positive toward the `+` side of the
section, the left of its vertex order (the `+` side of a `crossings` item on the
same polyline). The velocity at the cell centre fixes `N`, the smallest integer ≥ 1
with `|T| / N² ≤ max_transport`; the velocity is then taken again at the centre of
each of the `N × N` sub-cells (`N` along the piece, `N` down), and each sub-cell
gives one seed at its centre whose **weight is the magnitude of its own transport**,
`|T_ij| = |T(sub-cell centre)| / N²`, never negative: the volume flux the seed
carries. The direction of the transport comes from the sign of each crossing in the
run, not from the weight. In a 2-D run the depth is 0 and the split is along the
piece only: `N` the smallest integer with `|T| / N ≤ max_transport`, weights
`|T_i| / N` with `T` computed with `thickness`. This is the seeding of Blanke and
Raynaud (1997), on the run's interpolated velocity.

Each seed is written 1 cm before the section, on the side its particle comes from (in
a backward run on the other side). A particle that starts exactly on a line crosses
it only when it leaves to the west or south ([§5.4](places.md), exact hits), so seeds on the
section itself would be counted in one of the two directions only. The velocity and
the weight are those on the section. A line of a `crossings` item that repeats the
section must have the same vertices.

A sub-cell gives no seed when its velocity is NaN (dry, outside the mesh), when its
transport is exactly 0, or when its sign is not asked for (`direction`); the
direction is read from the physical flow, also for a backward run. A cell whose
centre velocity is NaN or zero is not split.

**At the bed** (3-D): each depth cell is clipped to the run's bed
(`FlowSampler.bed_depth`, §6.18): only its wet part `[z_lo, min(z_hi, bed)]` is
split. On a sigma mesh (FESOM-C, FVCOM) this bed is the deepest interface the run keeps, so
it follows `mode.max_levels` where that key is allowed. `N` follows from the transport at the centre of the wet part at mid-piece;
each of the `N` columns along the piece reads the bed at its own centre and splits
its own wet part into `N` layers. A column wholly below the bed gives no seed, and
a cell wholly below the bed at mid-piece is not split. On a uniform flow the weights
add up to the transport of the wet thickness exactly where the bed is constant over
each column. What remains is the midpoint error of a non-uniform flow and the
error of a bed that changes along a piece (each column takes the bed at its
centre; a cell whose mid-piece column lies below the bed is not split, so its wet
parts elsewhere on that piece are lost).

**Release instants are rows.** Every entry of `release_sec` gives its own rows,
with the velocity of the run at that release step, and the fourth column holds the
offset. The run that reads the file therefore keeps `time.n_pulses: 1`, has no
`time.release_dates` and one realization (`time.num_runs: 1`): a pulsed release
would release every row again, release dates would move every row away from the
instant the tool sampled, and a later realization would start later. The tool
refuses a run configuration with any of them, before any data are read. It also
refuses, naming the key: unknown or missing keys, `depth_edges` in a 2-D run or
`thickness` in a 3-D run (both, or neither), values out of range, a missing or
invalid `numerics.dt`, a release step at or past the run's last step, a section
line with `depth_range`, an existing output without `--force`, the refusals of
`FlowSampler` (§6.18), and, after the sampling, a job that yields no seed (with the
reason: every sub-cell below the run's bed, no velocity across the section, or the
direction filter took every sub-cell; the message counts the sub-cells without
velocity, with zero transport and below the bed). A 3-D side-velocity run with `cell_metres == "porous"` (for NEMO,
`mesh.nemo_partial_cells: porous`) is refused as well, before any data are opened:
there the depth of a partial bottom cell spans the full reference layer while the
velocity is the physical one, so velocity times layer thickness would overstate the
bottom cell's transport. Use `shrunk`, which carries the same fluxes.

**Output.** The file is an ordinary five-column seed file `lon lat depth
release_sec weight`, every number written with 17 significant digits, the rows in
the order release instant, piece, depth cell, position along the piece, position
down. Comment lines before the rows give the columns, their units, the sentence
about `time.n_pulses`, the job keys and, per release instant, the number of rows,
the sum of the weights and the net transport toward the `+` side; the tool prints
the same lines and the largest `N`. Read the file with `data.inicloud` and
`statistics.weights` (for example `{quantum: 1.0, units: m3 s-1}`; a refusal of the
headroom check asks for a coarser quantum); the run checks the fifth column as for
any weighted run ([§6.2](weights.md)). The file may be sorted (`utils/sort_seeds.py`) and sharded
(`utils/split_seeds.py`): both keep every row whole.

**Limits.** The weights are a quadrature of the run's interpolated velocity (the
endpoint sample of §6.18; with `pchip`, the linear blend of the bracketing
records), not the model's flux-form face transports: their signed sum converges to
the transport of that velocity field through the section as `max_transport`
shrinks, and differs from the model's own transport by the interpolation error on
every grid but those with velocities on the cell sides. A cell whose centre velocity is
small is not split even where the flow inside it is not, so near a zero of the normal velocity
(where the flow changes sign along the section) the transport of one sign alone
converges more slowly than the net transport. The number of rows grows as `N²` per
cell: a very small `max_transport` against a large transport writes many rows.

The library behind the tool is `kelp.statistics.seeding`: `n_split(transport,
max_transport, power=2)` (the smallest `N`), `seeds_by_transport(velocity, *,
lon_a, lat_a, lon_b, lat_b, depth_edges, thickness, release_sec, max_transport,
direction="both", bed=None, ahead_m=0.0)` (the rows for any velocity function) and
`write_seed_file(path, rows, header)`.
