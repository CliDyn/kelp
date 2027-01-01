# KELP

**Kinematic Engine for Lagrangian Particles.**

![Four moving maps made with KELP: paths in the Beaufort Gyre, particles frozen into the Arctic sea ice and set free again, plastic toys crossing the North Pacific in 1992, and eel larvae in the eddies of the Gulf Stream](gallery/kelp_in_motion.webp)

*Computed with KELP. Beaufort Gyre, ice and toys: currents and ice of the model FESOM2,
winds and waves of ERA5. Larvae: the 6 km ocean of IFS-NEMO from Destination Earth, on
HEALPix. Colours: depth change (red has sunk, blue has risen); in the ice pale blue, in
the water orange; the share of the wind that pushes a toy; the age of the larvae.*

Lagrangian particle tracking quantifies transport pathways, connectivity and
dispersion from the velocity field of an ocean model. Applying it to
high-resolution simulations raises two difficulties: mesh geometry and data
volume. Global models now resolve kilometres on unstructured meshes of tens of
millions of nodes. Regional models resolve metres on mixed meshes of triangles
and quadrilaterals. Their output is distributed on the native mesh, or remapped
to a common grid such as the equal-area HEALPix grid.

KELP is a particle tracker for such output, written in Python with compiled
kernels. It reads triangular meshes, mixed meshes of triangles and
quadrilaterals, among them those of the FESOM family, HEALPix stores, the C-grid
output of NEMO, MITgcm, Oceananigans, MOM6, ICON-O and ROMS (ORCA family, global periodic grids, and
regional configurations), and currents given at the cell centres of a
longitude-latitude grid, such as Copernicus Marine products. One
set of compiled time-stepping kernels serves all of them, with fixed depth levels or
terrain-following sigma layers in the vertical. Trajectories are integrated
forward or backward in time, in two or three dimensions, with an optional random
walk. A particle can follow the water, or have physics of its own: it can freeze into
the sea ice, feel wind and waves, sink or rise, migrate between day and night, collect a
biofilm, be a parcel of oil that evaporates, or be an iceberg that melts, breaks up and runs
aground. The random draws of KELP are keyed to
the particle and the time step, so stochastic trajectories are reproducible bit for bit
across thread counts and restarts.

For scale: six million particles on the HEALPix remap of a kilometre-scale model
(about 13 km pixels, 2.2 million wet surface nodes) with 69 layers, one model year at a six-hour step, took about two
hours on a single 128-core node with input and output included.

## How we actually use it: we tell an agent

We run KELP almost entirely through an LLM coding agent, and the repository is
built for that. A session usually looks like this. Start the agent in a clone of
this repository. Say in ordinary words what you want and where the data is. Let
it work.

> Release 50 000 particles across the Fram Strait on 1 March, track them
> backward for 90 days in 3D, sample temperature and salinity along the way,
> and write the output into a new folder beside the model output.

The agent writes the seed file, writes the YAML configuration, checks it against
the data you pointed it at, and gives you the launch command or the batch job.
Afterwards it reads the output, draws the figures and answers questions about
them. You stay in the conversation instead of in the file format.

What makes this work is not the model but sixteen **skills** under
[`.claude/skills/`](.claude/skills/). A skill is a plain Markdown instruction
file that tells an agent how to do one part of the job properly, including the
traps we have already walked into.

| skill | what the agent does with it |
|---|---|
| `kelp-run` | turn a described experiment into seeds, a config and the exact launch command |
| `kelp-config` | write or review one configuration file, option by option |
| `kelp-modules` | choose and set a physics module: particles that sink, swim, melt, evaporate, float or freeze in; which modules run together, where each runs |
| `kelp-experiment` | the campaign layer for a big or long run: isolate the setup, crop a region, validate before scaling, run as a resumable chain across wall-clock limits |
| `kelp-analysis` | read trajectory output at the chunking the writer used, and the statistics store of a run with in-run statistics; cohort statistics, denominators, censoring |
| `kelp-visualize` | figures, montages and videos from trajectory output |
| `kelp-diagnose` | a run is slow, silent or scales oddly: what to check, in order, before touching code or config |
| `kelp-bench` | one comparable benchmark row for the machine you are on |
| `kelp-nemo` | adapt NEMO output (mesh_mask / domain_cfg, file names, halos, folds, crops, partial cells) to a config |
| `kelp-mitgcm` | adapt MITgcm output (joined mnc or xmitgcm files, split grid merging, time stamps, partial cells) to a config |
| `kelp-oceananigans` | say what an Oceananigans run must write, and adapt its output (moving layers, dates, averages, open boundaries) to a config |
| `kelp-mom6` | adapt MOM6 output (static file, transports and their reference density, levels, time stamps) to a config |
| `kelp-icon` | adapt ICON-O output on its triangles (corners, cuts, time stamps of the model and of CMIP6) to a config |
| `kelp-roms` | adapt ROMS or CROCO output (layers that follow the bottom and the tide, transform of the vertical, rivers, vertical mixing) to a config |
| `kelp-fvcom` | adapt FVCOM output (sigma layers, projections, tidal flats, files of the surface) to a config |
| `kelp-lonlat` | download and use currents at the cell centres of a lon-lat grid, such as Copernicus Marine products (time stamps, sea floor, products without w) |

The skills are written for [Claude Code](https://claude.com/claude-code), which
picks them up from `.claude/skills/` by itself. They are ordinary Markdown, so
another agent can simply be pointed at them. Whichever agent you use, have it
read [`CLAUDE.md`](CLAUDE.md) first: that file is the map of the package,
written for an agent rather than for a human reader.

## Driving it yourself

None of the above is required, and the agent has no private entry point. A run
is described entirely by one YAML file, and two commands do everything:

```bash
kelp info config.yaml      # mesh stats and time range, no tracking
kelp run  config.yaml      # run the tracking
```

A minimal, valid 2D config (complete real ones are in [`examples/`](examples/)):

```yaml
mode:
  Fdrift2D: true                 # 2D surface tracking
numerics:
  integrator: rk2                # euler / rk2 / rk4
  temporal_interp: true          # blend velocity between file snapshots
mesh:
  type: fesom2                   # fesom2 / fesom14 / fesomc / fvcom / healpix / nemo / mitgcm / oceananigans / mom6 / icon / roms / lonlat_centre
  meshpath: path/to/fesom.mesh.diag.nc   # the mesh — usually a separate
data:                                      # directory from the velocity data
  ncinput:  path/to/fesom2_output         # file or directory of <var>.fesom.<year>.nc
  inicloud: particles.dat                  # seeds: "lon lat [depth] [release_sec] [weight]"
  output_path: trajectories.nc             # .nc or .zarr; empty = keep in RAM
  time_averaging: mean                     # mean (averaged output) / instant
time:
  start_time_idx: 0
  n_steps: 240
```

Every feature is a key in this file; a run that outlives one job is continued by
submitting the same `kelp run --resume` command again (below).
The complete list of keys, defaults and validation is in the
[Config file reference](#config-file-reference) below and, with prose and
file-discovery rules, in [`docs/configuration.md`](docs/configuration.md). How to
drive a run (time window, temporal interpolation, backward tracking, delayed
release, diffusion, beaching, scalar sampling, output and restart) is in
[`docs/running.md`](docs/running.md).

### Running from Python

The same config runs from Python. Without `data.output_path` the result is the
in-memory trajectories; with it the trajectories stream to disk and the returned
records stay empty:

```python
from kelp.core.config import load_config
from kelp.tracking import run_tracking

config = load_config("config.yaml")
records = run_tracking(config, verbose=True)
arrs = records[0].to_arrays()      # {"lon": (T, P), "lat": (T, P), "status": ..., "time": (T,) s,
                                   #  "release_lon": (P,), ...}
                                   # (load_trajectories() reads streamed output back as (P, T))
```

The output file is a CF trajectory file (output format 2, global attribute
`kelp_output_format = 2`): dimensions `trajectory` and `time`; `time` in seconds
since the first record of the forcing, with that record's date as epoch and the
forcing's calendar, so xarray decodes it to dates (`xr.open_dataset(path)`,
then `ds.sel(time="2005-03-01")`); the release position and release time of
every particle (`release_lon`, `release_lat`, `release_z`, `release_time`); and
velocities that are NaN wherever a particle was not alive through the step.
Files written by earlier versions (record dimension `obs`) stay readable. The
layout is described in [`docs/io_and_time/output.md`](docs/io_and_time/output.md) §5.

Read streamed output back with `kelp.writers.load_trajectories(path)` (or
xarray) and resume from a checkpoint with `kelp.writers.load_restart(path)`. A run
that outlives a single job's wall clock is best run with `kelp run --resume`
(below), which appends to the same trajectory store and continues the same
statistics store. For a custom driver, `kelp.writers.write_restart_file` drops a
standalone, numbered restart per checkpoint — the building block for a
resumable chain of segments (segments + numbered restarts + resubmit + concat,
bit-for-bit identical to one uninterrupted run); see
[`docs/io_and_time/restarts.md`](docs/io_and_time/restarts.md) §6.

### CLI overrides

The config is the source of truth; a few flags override single keys for one run:
`-o/--output` (`data.output_path`), `--temporal-interp`
(`numerics.temporal_interp`), `--checkpoint-freq` (`numerics.checkpoint_freq`),
`--seed` (`numerics.diffusion.seed`), `--flush-every`
(`numerics.output_flush_every`), `-v/--verbose`; `--resume`, `--max-wall` and
`--stop-every` are described in the next section.

### Runs longer than one job

```bash
kelp run config.yaml --resume --max-wall <budget>                  # one job of a long run
kelp run shard03.yaml --resume --stop-every <N> --max-wall <budget> # shards: legs that stop together
kelp info config.yaml --resume                                      # checkpoint, steps done and left
```

`--resume` (`numerics.resume: auto`) continues from the latest complete checkpoint
of the run, or starts at step 0 when there is none. `--max-wall <N>m|<N>h|<N>`
(`numerics.max_wall_minutes`) stops the job at a step boundary before the budget
runs out; `--stop-every N` (`numerics.stop_every`) stops it at the first global step
after its start that is a multiple of `N`, so the shards of a run stop at the same
step. Both write a complete checkpoint and exit with status `75`; a finished run
exits `0`, and a further `--resume` submission of it exits `0` without work. Submit
the same command again until it exits `0` (for example, several queued jobs of one
name that run one after another). The result is bit for bit that of one
uninterrupted run. Size `<budget>` (for example `55m` or `1.5h`) and `N` from
your own measured start-up, step and checkpoint times. Exit codes, the stop rule,
what may change between jobs and a scheduler recipe are in
[`docs/running/resume.md`](docs/running/resume.md).

## Getting it to run

You need the dependencies either way: numpy, scipy, xarray, netCDF4, dask,
numba and PyYAML, plus `zarr` for Zarr output and `matplotlib` with `cartopy`
for the plotting helpers. On a many-core machine, install numba through conda so
it gets the TBB threading backend (`conda install numba tbb -c conda-forge`);
[`docs/performance.md`](docs/performance.md) covers thread counts and batch
system settings.

Installing KELP **itself** is optional, because the package lives under `src/`
and nothing is generated at install time.

- Editable install from a clone, which is what we do. The code keeps living in
  the clone you edit, and you get the `kelp` command on your path:

  ```bash
  pip install -e .                  # core
  pip install -e '.[viz,zarr]'      # plotting, Zarr I/O
  pip install -e '.[healpix]'       # HEALPix meshes, kerchunk reference stores
  pip install -e '.[kerchunk]'      # GRIB-backed kerchunk stores (needs the eccodes library)
  pip install -e '.[dev]'           # tests
  ```

- Or no install at all, pointing Python at the sources:

  ```bash
  PYTHONPATH=src python -m kelp.cli.main run config.yaml
  ```

There is no package on PyPI. `pip install git+https://github.com/CliDyn/kelp`
works without a clone, but it gives you the library alone, without the agent
skills, the documentation and the example configurations, which is most of what
makes the thing usable.

## Documentation

- **[`CLAUDE.md`](CLAUDE.md)** — the package as an agent needs to see it:
  an index of the guides and the skills, the conventions, and the way into the per-module
  notes in [`docs/dev/`](docs/dev/README.md) (module contracts, data shapes, traps).
- **[`docs/`](docs/)** — the topic documentation. Start at
  [`docs/architecture.md`](docs/architecture.md) for the data flow and the core
  data structures. The full YAML reference is
  [`docs/configuration.md`](docs/configuration.md); a guide to running is
  [`docs/running.md`](docs/running.md).
- **[`examples/`](examples/)** — complete configurations from real runs, with
  the paths genericised.

The publications behind the methods are listed at the end of each document and
in the bibliography of the [manual](manual/).

## Config file reference

Every option, grouped by section, with its default. Relative paths resolve
against the **config file's** directory (not the working directory); `~` expands.
Unknown or misspelled keys have no effect; one warning lists them with the likely
name (the optional `statistics` and `modules` sections refuse them). Keys of your
own start with `x-`. All five sections must be present
(an empty one as `section: {}`). Full prose, validation and the input-file
discovery rules: [`docs/configuration.md`](docs/configuration.md); a copy-paste
annotated template: [`config.yaml`](config.yaml).

### `mode`

| Key | Default | Meaning |
|-----|---------|---------|
| `Fdrift2D` | `true` | 2D surface tracking |
| `Fdrift3D` | `false` | 3D tracking (also set `Fdrift2D: false`) |
| `time_dir` | `1.0` | `+1.0` forward, `-1.0` backward (anything else is refused) |
| `Vpuls` | `false` | FESOM-C 2D pulsation velocity |
| `var_u`, `var_v`, `var_w`, `var_eta` | `null` (auto) | velocity / SSH variable-name overrides (`var_w` 3-D only: FESOM2 tries `w`/`wo`/`wvel`, FESOM-C uses `w` and refuses `w_cart`, FVCOM uses `omega` and refuses `ww`; all three refuse a missing W before any output and in `kelp info`) |
| `sigma_layer` | `null` | 2D-in-3D-data: track this layer index (`0` = surface) |
| `sigma_mean` | `false` | FESOM-C, FVCOM: thickness-weighted vertical mean instead |
| `max_levels` | `null` (all) | 3D: keep only the first N vertical interfaces from the surface |
| `w_positive` | `auto` | sign of the vertical velocity in the FILE: `up` / `down` / `auto` (CF attributes, else the reader default: FESOM2, FESOM 1.4, FESOM-C, FVCOM, HEALPix and `lonlat_centre` `up`) |
| `uv_vertical` | `layer` | 3-D: how u and v vary in depth, `layer` (one value per layer) / `linear` (straight lines between the centres of the layers; `docs/vertical/uv_in_depth.md` §2.1) |
| `w_source` | `null` | 3-D: `null` = the usual way of the reader (files, or computed from the flow) / `file` / `continuity` = computed from u and v (`fvcom` without `omega`) / `zero` = the water has no vertical motion, no w needed (`docs/vertical/w.md` §3.1, §3.2) |
| `sample_vars` | `[]` | node or cell scalars sampled along trajectories (e.g. `[temp, salt]`) |
| `track_failure_reason` | `false` | record WHY each particle died (`failure_reason` output variable) |

### `numerics`

| Key | Default | Meaning |
|-----|---------|---------|
| `dt` | `null` (auto) | integration step (s); auto = file step |
| `file_dt` | `null` (auto) | file time step (s); set only when the file has no usable time axis |
| `integrator` | `euler` | `euler` / `rk2` / `rk4` / `rk45` (adaptive Dormand–Prince; 2D + `leastsq` only) |
| `rk45_tol_m` | `1.0` | `rk45` only: per-substep position tolerance (m) |
| `rk45_h_min` | `null` (`dt·1e-4`) | `rk45` only: minimum substep (s) |
| `output_freq` | `1` | record every N steps |
| `output_flush_every` | `0` | NetCDF only: buffer N records then flush so the file is readable mid-run (`0` = keep open). Zarr is always lock-free |
| `temporal_interp` | `false` | linearly blend velocity between file snapshots (then `dt` may be < file step) |
| `temporal_reconstruction` | `linear` | `linear` / `pchip` (4-snapshot monotone cubic; lets RK4 beat RK2 at coarse cadence) |
| `uv_interp` | `leastsq` | u/v interpolation: `leastsq` (element-layout only) / `barycentric` (node-layout, e.g. FESOM2 `unod`/`vnod` or HEALPix) / `edge_leastsq` (FESOM-style: containing element + edge neighbors; element-layout only) / `side` (velocities on cell sides of an Arakawa C-grid mesh; set automatically by `mesh.nemo_grid: cgrid` and `mesh.type: mitgcm`, `oceananigans`, `mom6`, `icon`, `roms`, `lonlat_centre`, no need to name it; legacy YAML value `nemo_cgrid` accepted for NEMO) |
| `edge_leastsq_bc` | `freeslip` | `edge_leastsq` coastal ghosts: `freeslip` / `noslip` (inert for other methods) |
| `elem_search` | `null` (auto) | containing-element search: `local` (per-step scan) or `walk` (search once at release, then cross edges); unset/`null` selects `walk` on C-grid side-velocity meshes (writing `elem_search = "walk"` and `restart_elem`) and `local` on every other mesh, with bit-identical results; choose `walk` on unfused paths and `local` on whole-step fused kernels ([docs/localization.md](docs/localization.md) section 7) |
| `w_interp` | `leastsq` | 3D W: `nearest` / `leastsq` / `barycentric` / `idw`; on a FESOM2 mesh with ice-shelf cavities only `barycentric` or `nearest` |
| `sample_interp` | `leastsq` | `sample_vars`: `nearest` / `leastsq` / `barycentric` / `idw`; on C-grids always the containing cell, in 3-D `nearest` = the value of the layer, else linear in depth; variables with a depth on a FESOM2 mesh with ice-shelf cavities only `barycentric` or `nearest` |
| `velocity_float32` | `false` | keep u/v/w in float32 to halve snapshot memory / I/O |
| `output_float32` | `false` | write the trajectory positions, velocities and sampled fields in float32 (half the bytes; rounding up to 0.85 m in longitude, 0.42 m in latitude); time, release and restart stay float64; cannot change between the jobs of a resumed run |
| `prefetch_size` | `1` | bulk-read N velocity snapshots per disk read (≥ 4 recommended with `pchip`) |
| `prefetch_background` | `false` | read the next record (`true`/`1`) or the next two (`2`) in the background while the run steps; bit-identical, one resident snapshot more per record read ahead |
| `shared_fields_dir` | `null` | node-shared snapshot cache for sharded runs (one read per node; also the decoded static statistics inputs; see docs/configuration.md) |
| `shared_fields_generation` | `null` | namespace generation of that cache (default: the batch job) |
| `Dmin` | `0.5` | minimum water-column height (m); sigma meshes only |
| `z0b_min` | `0.1` | bottom clamp distance (m); sigma meshes only |
| `Dch` | `1.0` | nearest-node search radius (deg); reserved, currently unused |
| `checkpoint_freq` | `0` | write a restart checkpoint every N steps (needs `output_path`) |
| `resume` | `never` | `auto` (CLI `--resume`): continue from the latest complete checkpoint of this run, or start at step 0 |
| `max_wall_minutes` | `null` | wall budget of one job in minutes (CLI `--max-wall`): stop at a step boundary with a complete checkpoint, exit status 75 |
| `stop_every` | `null` | integer N ≥ 1 (CLI `--stop-every`): stop each job at the first global step after its start that is a multiple of N, exit status 75 |
| `periodic_lon` | `null` | idealized channels: `[lo, hi]` post-step fold window (mesh needs a ghost band past it; strictly inside ±180; see docs/configuration.md) |
| `periodic_lat` | `null` | same for latitude (doubly-periodic boxes; strictly inside ±90) |
| `diffusion` | (off) | stochastic diffusion block, below |
| `beaching` | (off) | beaching block, below |

`numerics.diffusion` (`enabled: false` → byte-identical to no diffusion):

| Key | Default | Meaning |
|-----|---------|---------|
| `enabled` | `false` | turn diffusion on |
| `scheme` | `uniform` | `uniform` (scalar Kh) / `hastings1970` (3-D varying Kh via `var_kh`, or scalar) / `em` / `m1` (2-D spatial Kh from the dataset) |
| `kh_zonal`, `kh_meridional` | `0.0` | m²/s, `uniform` (and `hastings1970` with equal values when `var_kh` is unset) |
| `var_kh` | `null` | 3-D horizontal diffusivity variable name (`hastings1970`, m²/s; z-levels, sigma layers and C-grids) |
| `var_kh_factor` | `null` | positive number multiplying `var_kh` or `var_kh_zonal`/`var_kh_meridional` (required for FVCOM `viscofh`) |
| `var_kh_zonal`, `var_kh_meridional` | `null` | dataset Kh variable names (`em`/`m1`) |
| `dres_m` | `null` (mesh-derived) | central-difference offset (m) for Kh gradients |
| `seed` | `0` | counter-RNG seed (reproducible, thread- and restart-independent) |
| `composition` | `split` | `split` / `combined` / `split_rk` (auto-resolved; `split_rk` required for `em`/`m1` + RK2/RK4) |
| `kh_eval_position` | `end` | `split_rk` only: sample Kh at `start` or `end` of the step |
| `az_enabled` | `false` | vertical Az diffusion (3D only): Brownian walk (`az_const`) or Metropolis-adjusted Langevin step (`var_az`) with reflective surface/bottom boundaries |
| `az_const` | `0.0` | constant vertical diffusivity (m²/s), used when `var_az` unset |
| `az_dt_sub_max` | `null` | longest sub-step of the vertical kick (s); unset: 300 s with `var_az`, one kick per step with `az_const` |
| `var_az` | `null` | dataset Az variable on vertical interfaces (e.g. FESOM2 `Av`, FESOM 1.4 `Kv`, FESOM-C `snu`, FVCOM `kh`, NEMO `cgrid` `votkeavt`/`avt`/`difvho`, MITgcm `KPPdiffT`/`GGL90Kr`, MOM6 `Kd_interface`/`Kd_heat`, ICON-O `A_tracer_v_to`/`difvho`, Oceananigans `κc`, ROMS `AKs`/`AKt`, HEALPix, `lonlat_centre`; every 3-D reader, [`docs/diffusion.md`](docs/diffusion.md) §7) |

`numerics.beaching` (`enabled: false` → byte-identical to no beaching):

| Key | Default | Meaning |
|-----|---------|---------|
| `enabled` | `false` | turn beaching on |
| `criteria` | `[depth]` | subset of `depth` / `coastal_element` / `on_failure` / `stochastic` (OR-combined) |
| `depth_min` | `0.3` | m; beach when raw column height < `depth_min` |
| `use_eta` | `false` | add per-timestep SSH to depth (needs an ssh/eta/zos variable) |
| `dry_mask_var` | `null` | node variable (cell variable on C-grids, e.g. `dry_rho` on ROMS); `> 0.5` = dry |
| `zone_depth` | `null` (`2·depth_min`) | stochastic-zone height (m) |
| `t_beach` | `86400.0` | s; stochastic beaching timescale |
| `resuspension` | `never` | `never` / `auto` / `stochastic` / `auto_or_stochastic` |
| `rewet_hysteresis` | `0.1` | m above `depth_min` for auto release |
| `min_wet_steps` | `1` | wet steps required before resuspension |
| `t_resuspend` | `null` | s; stochastic resuspension timescale |
| `seed` | `null` (`diffusion.seed`) | counter-RNG seed for beaching draws |

### `mesh`

| Key | Default | Meaning |
|-----|---------|---------|
| `type` | `fesomc` | **required**: `fesomc` / `fesom2` / `fesom14` / `fvcom` / `nemo` / `mitgcm` / `oceananigans` / `mom6` / `icon` / `roms` / `lonlat_centre` / `healpix` |
| `meshpath` | `""` | **required**: mesh-diag `.nc` / `.zarr` / ASCII dir (FESOM2); single NetCDF (FESOM-C, FVCOM); ASCII mesh dir, or level-wise data with cell polygons (FESOM 1.4 — the triangles are recovered from the polygons); `mesh_mask.nc`/`domain_cfg.nc` (NEMO); single NetCDF/Zarr grid file with `XG`/`YG`/`hFac*`/`dxG`/`dyG`/`drF`/`rA` (MITgcm — may be the data file itself); an output file with the grid (Oceananigans); the static file of the run or the `deptho` file of a CMIP6 archive (MOM6); the grid file, or an output file with the corners of the triangles (ICON-O); a history file or the grid file (ROMS); the static file with `deptho` (`lonlat_centre`, required in 3-D only); the u/v data store itself (HEALPix — the mesh is derived from the data) |
| `r_earth` | `null` (family default) | Earth radius (m); set only to match a non-default model build |
| `rotation` | `null` | FESOM2 + HEALPix + FESOM 1.4 + NEMO (`nemo_grid: cgrid`) + MITgcm + Oceananigans + MOM6 + ICON-O + ROMS + `lonlat_centre`: pole-safe rotated frame — `null` / `fesom2` / `[α, β, γ]` (deg) |
| `nemo_grid` | `tpoint` | NEMO only: `tpoint` (2-D, E/N-aligned grids) / `cgrid` (exact C-grid, 2-D and 3-D, global ORCA; `docs/nemo.md`) |
| `nemo_partial_cells` | `shrunk` | NEMO C-grid 3-D (`nemo_grid: cgrid`): metres of a partial bottom cell, `shrunk` (NEMO <= 4.2) / `porous` (NEMO 5) |
| `nemo_side_thickness` | `layer` | NEMO C-grid 3-D with moving layers and no `e3u`, `e3v` in the files: how thick a cell side is, `layer` / `column` ([`docs/nemo/moving_layers.md`](docs/nemo/moving_layers.md)) |
| `moving_layers` | `auto` (MITgcm: `null`) | 3-D; NEMO `cgrid` and Oceananigans: `auto` (the layers move with the sea surface when the files show it) / `off`; MITgcm: `rstar` (the model ran with r\*) / `off` |
| `time_origin` | `null` | Oceananigans and ROMS: the date of second 0 of the model clock, for files without `start_date` (Oceananigans) or with a clock without a date (ROMS, CROCO) |
| `vertical_transform` | `null` | ROMS only, 3-D: `1` or `2`, the `Vtransform` of the model run, for files that do not say it |
| `rho0` | `null` | MOM6 only, 3-D with mass transports (`umo`, `vmo`): reference density `RHO_0` of the model run (kg m⁻³), e.g. `1035.0` |
| `input_rotation` | `null` | FESOM 1.4 only: `[α, β, γ]` (deg) of the rotated frame an ASCII mesh is stored in (rotated back to geographic on load) |
| `grid_hash_cell_size` | `null` (rule) | nearest-node hash cell (deg); `null` = chosen by `grid_hash_cell_rule` |
| `grid_hash_cell_rule` | `occupancy` | `occupancy` (measured choice) / `legacy` (the reader's mean-spacing cell) |
| `exact_nearest` | `true` | exact nearest-node anchors for any cell |
| `healpix_geometry` | `dual` | HEALPix only: `dual` (nodes at pixel centres) / `pixel` (pixels as elements; 2D) |
| `healpix_zoom` | `null` | HEALPix only: zoom level (nside = 2^zoom), fallback when the store has no `crs` attributes |
| `wet_mask_vars` | `null` | HEALPix only: the variables of the mesh store that say which pixels are water (pure sea-ice runs need it) |
| `crop_bbox` | `null` | HEALPix only: `[W, E, S, N]` (deg) regional pixel crop; `W > E` = dateline window |
| `levels` | `null` | HEALPix: vertical interfaces — an aux3d file path or an inline list of metres (required in 3D for raw GRIB stores; in 2D it sets the node depths when the store has no `deptho`) |

### `data`

| Key | Default | Meaning |
|-----|---------|---------|
| `ncinput` | `""` | **required**: velocity file or directory (u-file if split); NEMO: a file, glob or list of grid_T files; MITgcm: a file, glob or list of joined `mnc` or `xmitgcm` files; Oceananigans, MOM6, ICON-O, ROMS, FVCOM, `lonlat_centre`: a file, glob or list |
| `ncinput_u` | `""` | separate u file(s) for readers whose `open_dataset` accepts `u_path` (NEMO: grid_U file(s) when their names lack the `grid_T` token) |
| `ncinput_v` | `""` | separate v file (NEMO, MITgcm, Oceananigans, MOM6, ICON-O, ROMS, `lonlat_centre`: a file, glob or list; HEALPix: v's own store) |
| `ncinput_w` | `""` | separate w file (3D); refused for `nemo`, `mitgcm`, `oceananigans`, `mom6`, `icon` and `roms` (W from continuity) and with `mode.w_source: zero`; HEALPix: a w-only store, e.g. from `utils/reconstruct_w_healpix.py` |
| `ncinput_eta` | `""` | separate SSH store (HEALPix two-store recipes) |
| `ncinput_scalars` | `""` | HEALPix, NEMO `cgrid`, MITgcm, Oceananigans, MOM6, ICON-O, ROMS, `lonlat_centre`: separate file(s), glob(s), or store(s) for sampled scalars, module primary scalars, HEALPix beaching dry masks, `diffusion.var_kh`, and `diffusion.var_az` |
| `inicloud` | `""` | **required**: seeds, one `lon lat [depth] [release_sec] [weight] [cluster]` per line (the weight for `statistics.weights` and as the start value of `oil` and `bgc_traits`, the cluster id for `statistics.pairs`; modules read further columns, `seed_column`) |
| `particle_offset` | `null` | global index of the file's first particle in a sharded release (default: the shard file's header, else 0) |
| `output_path` | `""` | `.nc` → NetCDF, `.zarr` → Zarr; empty = in-memory only |
| `time_averaging` | `null` (warns) | `mean` (time-averaged output stamped at the window end; timestamps shifted to window midpoints) / `instant`; leave unset when `time_stamp`/`time_window` are set (NEMO means: `centre`), and for FESOM 1.4 (the reader resolves each record's time; refused); `lonlat_centre` requires the other two |
| `time_stamp`, `time_window`, `time_offset` | `null` | where each stamp sits in its averaging window, for every mesh type: `start`/`centre`/`end`/`instant` + `calendar_month`/`calendar_year`/`calendar_day`/`"<n> <s\|min\|h\|d>"`, and a fixed `"<±n> <unit>"` shift of the raw stamps; each record then sits at its window centre (e.g. means stamped at the window start: `start` + `calendar_day`). FESOM 1.4 needs them only for files that do not say what their stamps mean |
| `ts_convention` | `eos80` | what the model's temperature and salinity are, for `statistics.derived` and the modules that need the density of seawater: `eos80` (potential temperature and practical salinity: FESOM2, FESOM 1.4, FESOM-C, ROMS, MITgcm with EOS-80, NEMO with `ln_eos80`) or `teos10` (Conservative Temperature and Absolute Salinity: NEMO with `ln_teos10`, MITgcm or Oceananigans with TEOS-10); exact case-sensitive match, set from the model run's namelist |
| `aux_streams` | `null` | auxiliary forcing streams (`cf_latlon`, `fesom2`, `fesom14`, `fvcom`, `healpix`, or `nemo`/`mitgcm`/`mom6`/`icon`/`roms`/`lonlat_centre` for sea ice on the run's C-grid mesh) read on their own clocks for physics modules (e.g. light for `modules.dvm`, 10-m wind for `modules.windage` and `modules.oil`, waves for `modules.stokes`, sea ice for `modules.sea_ice` and `modules.oil`); strict parser, unused streams refused ([`docs/aux_streams.md`](docs/aux_streams.md)) |
| `maps` | `null` | static maps on a longitude-latitude grid, so far the relief of the sea bed for the grounding of icebergs ([`docs/iceberg/inputs.md`](docs/iceberg/inputs.md)) |
| `eddy_velocity` | `null` | FESOM2, 3-D: the eddy-induced velocity of a coarse model run (`bolus_u`, `bolus_v`, `bolus_w`), added to the current; `axes` is required ([`docs/eddy_velocity.md`](docs/eddy_velocity.md)) |

### `time`

| Key | Default | Meaning |
|-----|---------|---------|
| `start_time_idx` | `0` | first file time index |
| `n_steps` | `null` | number of tracking steps (**preferred** way to set the window) |
| `end_time_idx` | `null` | legacy alternative → `n_steps = end - start` |
| `start_date` | `null` | ISO datetime, overrides `start_time_idx` (between snapshots needs `temporal_interp`) |
| `duration_days` | `null` | with `start_date` → `n_steps = days·86400/dt` |
| `on_exhausted` | `stop` | `stop` at the file boundary / `cycle` (periodic forcing) |
| `num_runs` | `1` | realizations; when `> 1`, output files get `_r0`, `_r1`, … (a single run keeps the plain name) |
| `run_interval` | `0` | file-index shift between realizations |
| `n_pulses` | `1` | delayed release: re-release the seed set N times (same coords) |
| `pulse_interval` | `0.0` | seconds between pulses |
| `release_dates` | `null` | release the seed set at these ISO dates on the dataset calendar, one pulse each (whole steps from the run start; not with `n_pulses > 1` or `pulse_interval`) |
| `max_age_days` | `null` | maximum particle age: each particle stops this many days after its own release, status `expired` (5); a whole number of steps of `dt` |

### `modules` (optional)

One section per physics module, for example `modules: {windage: {stream: wind,
wind_factor: 0.03}}`. The keys, defaults and refused combinations are in
[`docs/configuration/modules.md`](docs/configuration/modules.md) section 8; ready templates:
`examples/config_sea_ice_*.yaml`, `config_surface_drift.yaml`, `config_sediment.yaml`,
`config_dvm_field_light.yaml`, `config_biofouling.yaml`, `config_bgc_traits.yaml`,
`config_oil_3d.yaml`, `config_iceberg.yaml`, `config_iceberg_meltwater.yaml`.

### `statistics` (optional)

The in-run statistics ([`docs/statistics.md`](docs/statistics.md)); every key, item
option and refusal: [`docs/configuration/statistics_section.md`](docs/configuration/statistics_section.md) §7; a complete
example: [`examples/config_statistics.yaml`](examples/config_statistics.yaml).
Unknown keys, wrong types and an explicit `null` are refused at load.

| Key | Default | Meaning |
|-----|---------|---------|
| `items` | required | the items: `counts`, `failures`, `crossings`, `horizon_crossings`, `snapshots`, `sums`, `field_events`, `field_excursions`, `regions`, `age_moments`, `budget`, `along_path`, `pair_separation`, `face_transports`, each with `name`, `type`, `by` and the definitions it uses |
| `output_path` | `<trajectory stem>_stats.zarr` | the statistics store (`.zarr`); required when the run has no trajectory output path |
| `trajectories` | `all` | which trajectories are still written: `all` / `none` / `{every_nth: N}` / `{sample: p, seed: s}` (a hash sample that does not depend on the order of the seed file) |
| `max_memory_gb` | `8` | cap on the estimated memory of the statistics (GiB) |
| `job` | `0` | key of this run among independent jobs merged with `utils/concat_statistics.py --kind jobs` |
| `grids`, `labels`, `depth_bins`, `age_bins`, `windows`, `cohorts` | — | named definitions the items use |
| `variables`, `quantities`, `beyond_max` | `[]`, `{}`, `refuse` | extra forcing scalars read for statistics, fixed-point quanta/bounds for `sums`, `age_moments` and `pair_separation`, and out-of-bound handling (`refuse` \| `count`) |
| `fields`, `references` | `{}` | static gridded scalar fields (for `field_events`, `field_excursions`, `age_moments`, derived band labels and `along_path`) and static mean-velocity references (for `u_eddy`/`v_eddy` in `sums` and `age_moments`) |
| `derived` | — | scalars computed from `variables`, so far `sigma2_teos10` (TEOS-10 potential density anomaly at 2000 dbar, taking potential temperature and practical salinity under `data.ts_convention: eos80` or Conservative Temperature and Absolute Salinity under `teos10`); usable wherever a variable is |
| `groups` | — | `{file, var}`: NetCDF file assigning a per-particle integer group for two-pass runs (`by: group` on every dense item) |
| `weights` | — | `{quantum, units}`: particle weights from the fifth seed column, or `{property, quantum, max, units}`: the property of a module, such as `oil_mass`, at every step; summed by the items with `weighted: true` |
| `pairs` | — | `{max_cluster}`: particle pairs from the sixth seed column (cluster ids; 0 = unpaired) for `pair_separation` items: separations at listed ages, relative dispersion and the finite-size Lyapunov exponent |
| `classes` | — | `{count, seed}`: hash classes of the particles for `by: class` and the sampling error of an item (`class_spread`) |
| `end_record` | — | `true`: the end record of every particle (still drifting, stranded or out of the domain; when and where) in the `_set` table |
| `seed_grid` | — | `{shape: [rows, columns]}`: the seed file is a lattice in C order, for the FTLE from positions at ages |
| `headroom` | the run | `{particles, steps}` of the largest merged store the run becomes part of (int64 overflow check) |

## Performance

The per-step hot loops are Numba-parallel (`prange`) with fused kernels, and on
large meshes velocity fields are blended lazily, which keeps
temporal-interpolation runs fast. For the cost model, thread
scaling, sizing recipes and SLURM operation see
[`docs/performance.md`](docs/performance.md); for how performance and accuracy
are measured see [`docs/validation_and_performance.md`](docs/validation_and_performance.md).

> **Large meshes, small regions.** KELP runs directly on a full global mesh,
> so you do not have to subset the data. If you only need a region, cut it out
> first with [`utils/extract_fesom_region.py`](utils/README.md) (writes a Zarr
> subset the FESOM2 reader loads directly), which makes the mesh load and per-step
> I/O much lighter. Three `numerics` knobs cut the dominant I/O cost (all default
> off → byte-identical trajectories): `velocity_float32`, `prefetch_size` and
> `prefetch_background` (reads the next record while the run steps).

Preprocessing tools live in [`utils/`](utils/README.md): regional subsetting
(`extract_fesom_region.py`) and offline vertical-velocity reconstruction
(`reconstruct_w.py` for FESOM2, `reconstruct_w_healpix.py` for HEALPix stores in the DestinE layout), and seed files weighted by
transport for weighted statistics (`seed_by_transport.py`). Plotting and animation helpers are in
[`src/kelp/visualization/`](src/kelp/visualization/README.md).

## Tests

```bash
pip install -e '.[dev]'
python -m pytest tests/        # synthetic data and small committed fixtures; the slow suites (Parcels
                               # comparisons, data-gated HEALPix twin / W sign) are deselected
```

See [`docs/validation_and_performance.md`](docs/validation_and_performance.md) for
the validation campaign and the `-m slow` cross-checks against Parcels.

## Features

- **2D and 3D tracking**, forward or backward, on FESOM2 meshes (fixed depth
  levels), FESOM-C and FVCOM meshes (terrain-following sigma layers), FESOM 1.4 output,
  HEALPix stores, NEMO, MITgcm, Oceananigans, MOM6, ICON-O and ROMS C-grid output, and currents at
  the cell centres of a longitude-latitude grid (next bullets). An archive
  without a vertical velocity runs in 3-D with `mode.w_source: zero`
  ([`docs/vertical/w.md`](docs/vertical/w.md) §3.1).
- **FESOM 1.4 reader** — level-wise files (such as the published CMIP6 output,
  whose mesh is recovered exactly from the cell polygons in the files) or the
  raw writer's output next to an ASCII mesh; u, v and w lie on the levels and are
  read linearly in depth; the reader resolves what time each record represents
  (time bounds, the raw output schedule, or explicit options) and refuses gaps.
- **HEALPix reader** — tracks directly on HEALPix-gridded output (e.g. nextGEMS
  dissemination stores; Zarr, NetCDF or kerchunk references), 2D and 3D: the
  mesh is built from the data store itself as the exact corner dual of the
  pixel grid (node-layout velocities → `uv_interp: barycentric`), with regional
  pixel extraction (`utils/extract_healpix_region.py`) that reproduces the
  full-store trajectories bit-for-bit inside the extracted sector. v, w and the
  sampled scalars may come from separate stores (`data.ncinput_v`, `ncinput_w`,
  `ncinput_scalars`), and for a store without a vertical velocity
  `utils/reconstruct_w_healpix.py` rebuilds it from continuity
  ([`docs/w_reconstruction.md`](docs/w_reconstruction.md) §6). Because the
  same simulation can be tracked on its native mesh and on HEALPix with
  identical schemes and releases, the difference between the two isolates the
  effect of the remapping: for a uniform global release the 30-day median
  separation was 4.4, 1.4 and 0.39 km at pixel spacings of 102, 51 and
  25.5 km.
- **NEMO reader and C-grid meshes** — NEMO output on its own Arakawa C-grid
  (`mesh.nemo_grid: cgrid`), with the side fluxes interpolated exactly
  (`uv_interp: side`); 2D and 3D (z-levels with partial cells), regional boxes
  and global ORCA layouts (seam, north fold), beaching and resuspension
  ([`docs/beaching.md`](docs/beaching.md) §6), and the C-grid physics modules
  ([`docs/cgrid_modules.md`](docs/cgrid_modules.md)); transport
  and topology validated on ORCA05 and eORCA025 output
  ([`docs/nemo.md`](docs/nemo.md)). Structured
  C-grid models map onto an unstructured quadrilateral mesh with `Mesh.sides`
  ([`docs/writing_a_cgrid_reader.md`](docs/writing_a_cgrid_reader.md)). The
  default NEMO T-point path (`nemo_grid: tpoint`) is early 2D work.
- **MITgcm reader** (`mesh.type: mitgcm`) — MITgcm output (joined
  `pkg/mnc` NetCDF or `xmitgcm` NetCDF/Zarr) on longitude-latitude, curvilinear and
  tiled grids (llc such as ECCO v4, cubed sphere), on its Arakawa C-grid (`uv_interp: side` automatic): 2D (top level) and 3D
  (z-levels with partial bottom cells, at rest or stretched with the sea surface
  as `r*` does, W from continuity),
  regional boxes (with optional `maskInC` open boundaries) and global periodic
  grids detected from the grid file, rotated-frame tracking for polar grids,
  cell scalar sampling, and the shared C-grid physics modules. Compared with
  independent tracks on ECCO v4r4 ([`docs/mitgcm.md`](docs/mitgcm.md), [`docs/cgrid_modules.md`](docs/cgrid_modules.md)).
- **Oceananigans reader** (`mesh.type: oceananigans`) — NetCDF output on a
  lon-lat, tripolar or rotated grid with a sea floor, 2D and 3D, W from continuity,
  layers at rest or moving with the sea surface, open boundaries, averages and
  snapshots. Compared with the model's own particles
  ([`docs/oceananigans.md`](docs/oceananigans.md)).
- **MOM6 reader** (`mesh.type: mom6`) — regional and global output on levels in metres (tripolar grids with
  their fold, files of a CMIP6 archive), 2D and 3D, from the transports of the model (or from its speeds), W from continuity, layers that move with the
  sea surface, open boundaries. Tried on monthly means of the Northwest Atlantic
  ([`docs/mom6.md`](docs/mom6.md)).
- **ICON-O reader** (`mesh.type: icon`) — output on the triangles of the model,
  global or a region, 2D and 3D: each triangle cut into three quadrilaterals, the
  transports through the edges as in the model, W from continuity. The vertical
  velocity was compared with that of the model, and tracks were made, on published
  CMIP6 output ([`docs/icon.md`](docs/icon.md)).
- **ROMS reader** (`mesh.type: roms`) — history and average files of ROMS, 2D and
  3D, on layers that follow the bottom and move with the sea surface, W from
  continuity, rivers and open edges, vertical mixing from `AKs` or `AKt`.
  Compared with independent tracks on output of a tidal fjord and of an idealised
  CROCO run; files of the UCLA version were tried as synthetic files only
  ([`docs/roms.md`](docs/roms.md)).
- **FVCOM reader** (`mesh.type: fvcom`) — output on triangles, 2D and 3D with
  sigma layers (including levels that differ from node to node) and `omega`,
  vertical mixing from `kh`, projection turning, tidal flats (`dry_nodes`),
  all physics modules with the wind and the ice of the files, w computed from u and v
  where `omega` is missing ([`docs/fvcom.md`](docs/fvcom.md)).
- **Currents at cell centres** (`mesh.type: lonlat_centre`) — eastward and
  northward velocity on the same points of a longitude-latitude grid, such as
  the products of Copernicus Marine: 2D and 3D, sea floor from the static file,
  w from the files or set to zero. Compared with a separate program on four products
  ([`docs/lonlat_centre.md`](docs/lonlat_centre.md)).
- **Time integrators** Euler / RK2 / RK4, with time-aware stages and an optional
  4-snapshot PCHIP temporal reconstruction; plus an adaptive RK45
  (Dormand–Prince, per-particle substepping under a metre error tolerance —
  2D runs).
- **Interpolation** chosen per run: least-squares plane fit, barycentric /
  Wachspress (product form — exact on element edges and vertices), or the
  FESOM-style edge-neighbor least squares (`edge_leastsq`, with freeslip /
  noslip coastal boundary ghosts) for u/v; four schemes (nearest,
  least-squares, barycentric, inverse-distance) for W and sampled scalars.
- **Incremental element tracking** (`numerics.elem_search: walk`) -- the
  containing element is searched once at release and then tracked by crossing
  edges everywhere `local` runs except `rk45`, giving bit-identical results to
  `local` (including on edges); enabled automatically when `elem_search` is
  unset on C-grid meshes and worthwhile on unfused runs with many particles,
  while whole-step fused runs keep `local` ([`docs/localization.md`](docs/localization.md)
  section 7).
- **Periodic boundary windows** (`numerics.periodic_lon` / `periodic_lat`) for
  idealized channel and doubly-periodic domains: particles fold back into the
  window after each step (the mesh carries a ghost band past the window; off =
  byte-identical).
- **Stochastic diffusion** -- horizontal: constant or spatially-varying Kh via
  Euler-Maruyama / Milstein in 2-D, with the Ito drift correction (in 3-D:
  uniform Kh or, with `hastings1970`, a spatially varying field `var_kh` at
  constant depth, accepting kicks with the Hastings, 1970 probability and
  rejecting kicks onto land, across coasts or below the bed; on C-grid meshes
  isotropic);
  vertical (3D): constant-`A_z` Brownian walk with reflective surface/bottom
  boundaries, or a Metropolis-adjusted Langevin step in transformed coordinate
  `s` (Roberts and Tweedie, 1996; Hastings, 1970; Bou-Rabee, Donev and
  Vanden-Eijnden, 2014) for a model `A_z` field (every 3-D reader:
  FESOM2 `Av`, FESOM 1.4 `Kv`, FESOM-C `snu`, FVCOM `kh`, HEALPix, NEMO `cgrid`
  `votkeavt`/`avt`/`difvho`, MITgcm `KPPdiffT`/`GGL90Kr`, MOM6 `Kd_interface`/`Kd_heat`,
  ICON-O `A_tracer_v_to`/`difvho`, Oceananigans `κc`, ROMS `AKs`/`AKt`, and
  `lonlat_centre`); counter-based RNG,
  so results are reproducible regardless of thread count.
- **Water under ice shelves** — on a FESOM2 mesh with cavities the base of the ice is
  the upper limit of the water and the front of the shelf is a wall
  ([`docs/vertical/ice_shelves.md`](docs/vertical/ice_shelves.md)).
- **Beaching and resuspension** by several combinable criteria, in 2D and 3D on
  node, element, and C-grid side-velocity meshes ([`docs/beaching.md`](docs/beaching.md)).
- **Pole-safe tracking** — an optional rotated frame moves the lon/lat
  singularity off the ocean for Arctic / transpolar runs; output is geographic.
- **Scalar sampling along trajectories** — temperature, salinity, or any
  other field on the nodes or the cells, recorded at each particle.
- **Physics modules** (`modules:`) — processes that act on the particles beside the
  current. A run without this section is unchanged; several modules can run
  together, and `kelp info` names every combination that is refused (for the
  modules running on NEMO, MITgcm, Oceananigans, MOM6, ICON-O, ROMS and `lonlat_centre` meshes in 2-D and 3-D, see
  [`docs/cgrid_modules.md`](docs/cgrid_modules.md)).
  - `sea_ice` — drift with the sea ice until it melts, or two states with
    freezing in and release; landfast ice ([`docs/sea_ice.md`](docs/sea_ice.md)).
  - `windage`, `stokes` — wind drag and Stokes drift, added to the current at
    every Runge-Kutta stage ([`docs/surface_drift.md`](docs/surface_drift.md)).
  - `buoyancy` — sinking and rising at a prescribed speed or by one of nine
    settling laws in the surrounding seawater
    ([`docs/buoyancy.md`](docs/buoyancy.md)); sand, silt and mud that settle and
    are lifted off the bed again ([`docs/sediment.md`](docs/sediment.md)).
  - `dvm` — diel vertical migration by the sun, an isolume or fixed bands.
  - `biofouling`, `regulated_sinking` — plastic that collects a biofilm; cells
    whose sinking speed follows the nitrate they meet
    ([`docs/biofouling.md`](docs/biofouling.md),
    [`docs/regulated_sinking.md`](docs/regulated_sinking.md)).
  - `bgc_traits` — particles as groups of organisms that decay
    ([`docs/bgc_traits.md`](docs/bgc_traits.md)).
  - `oil` — evaporation, drift, mixing by breaking waves, rise and weathering of
    oil ([`docs/oil.md`](docs/oil.md)).
  - `iceberg` — icebergs that drift with the current, the wind and the sea ice,
    melt, capsize, break up and run aground ([`docs/iceberg.md`](docs/iceberg.md);
    fragment and meltwater seeds via `utils/iceberg_seeds.py`).
  - your own process as a small Python module
    ([`docs/dev/engine.md`](docs/dev/engine.md)).
- **Forcing from other files** (`data.aux_streams`) — wind, waves, sea ice, light
  or biogeochemistry on their own grid and time axis, from regular lon-lat files,
  HEALPix stores of any resolution, or stores on the run's mesh; with periodic forcing
  they repeat together with the ocean ([`docs/aux_streams.md`](docs/aux_streams.md)).
- **Eddy-induced velocity of FESOM2** (`data.eddy_velocity`) — where a coarse
  model writes the effect of its unresolved eddies apart from the current, the
  particles can follow the sum of both ([`docs/eddy_velocity.md`](docs/eddy_velocity.md)).
- **In-run statistics** — presence maps, strandings, section or depth-horizon
  crossings (with net counts and optional interpolated event properties),
  positions at given ages (endpoint maps, connectivity at a fixed age),
  fixed-point sums and products (means, covariances and eddy kinetic energy,
  and the change of a scalar per step, such as diapycnal drift with the derived
  TEOS-10 `sigma2`),
  level-set crossings with minimum-duration holds (with the crossing that began
  each event and the change of sampled properties across it), the durations of
  excursions beyond a level (`field_excursions`), labelled-region entries,
  exits, stays and per-particle tables (`regions`), fixed-point dispersion,
  cross-field, velocity and Davis moments at listed ages (`age_moments`), a
  budget of the particles by status (`budget`), per-particle path records (path
  length, extremes, exposure with decay, surface and mixed-layer contact:
  `along_path`), the end record and the positions at ages of every particle (with
  the finite-time Lyapunov exponent on a seed lattice), hash classes for the
  sampling error (`by: class`), the separation of particle pairs (histograms and
  moments at listed ages, first crossings of separation scales for the
  finite-size Lyapunov exponent: `pair_separation`), signed transports through
  the faces of a lon-lat grid with the divergence and the barotropic and
  overturning streamfunctions after the run (`face_transports`), the first line a
  particle reaches (`first_of_set`), counts in a band around a front without a
  label raster (derived band labels), seeds weighted by their share of a section
  transport (`utils/seed_by_transport.py`, from the velocity a run reads:
  `kelp.statistics.sample_velocity`), and
  two-pass particle grouping (`groups`, `by: group`) accumulated at every step
  for every particle into a Zarr store, optionally with exact sums of particle
  weights, bounded-memory merges across shards, legs and jobs, and post-run
  analysis helpers, so trajectories can be thinned (also by a hash sample) or left out
  ([`docs/statistics.md`](docs/statistics.md)).
- **Delayed / staggered release** — pulsed or continuous sources, or one release
  at each of a list of calendar dates (`time.release_dates`); not-yet-released
  particles are frozen (written as gaps) until their time.
- **Maximum particle age** (`time.max_age_days`) — every particle stops a fixed
  number of days after its own release with the status `expired`, so all pulses
  of a long pulsed run get the same follow-up.
- **Streaming output** to NetCDF or Zarr with restart checkpoints; both readable
  mid-run (Zarr is lock-free; NetCDF via `numerics.output_flush_every`). The
  files follow the CF trajectory conventions: calendar time, release positions
  and times, and the same attributes in NetCDF and Zarr.
  Positions, velocities and sampled fields can be written in float32
  (`numerics.output_float32`) to halve the file size.
- **Runs longer than one job** — `kelp run --resume --max-wall <budget>` stops at a
  step boundary with a complete checkpoint and continues the same trajectory and
  statistics stores in the next job, bit for bit identical to one continuous run;
  `--stop-every N` makes the shards of a run stop at the same step
  ([`docs/running/resume.md`](docs/running/resume.md)). Standalone numbered
  restart files (`write_restart_file`) remain for custom chain drivers.

## Use of AI models in the development

KELP was developed with the help of large language models of three families, in different versions: Claude
(Anthropic), GPT (OpenAI) and Gemini (Google). They were used to write and to check code, tests and documentation.

## No warranty

KELP is free research software, provided "as is", without warranty of any kind, express or implied, including the
warranties of merchantability and fitness for a particular purpose. In no event are the copyright holder or the
contributors liable for any damage that arises from the use of the software, its documentation or its results. The
binding text is the licence ([`LICENSE`](LICENSE)).

Whoever uses KELP checks whether it suits the purpose and whether the results are right. It is not made for decisions on
which the safety of people, ships or the environment depends, such as navigation, search and rescue or the response to
an oil spill.

## Licence and citation

KELP is released under the BSD 3-Clause licence (`LICENSE`).

If you use KELP in work you publish, please cite the article that describes it:

> Kuznetsov, I., Androsov, A., Pantiukhin, D., Wekerle, C., Danilov, S., Jung, T.,
> and Koldunov, N.: KELP v1.0: an agent-ready Lagrangian particle tracker for
> unstructured meshes and HEALPix grids, arXiv [preprint], arXiv:2611.18528,
> https://doi.org/10.48550/arXiv.2611.18528, 2026.

`CITATION.cff` carries the same reference for GitHub's "Cite this repository"
button, next to the record of the software release itself, and `CHANGELOG.md`
records what changed in each release.
