# Input, output and time: start here

> **Covers:** how a run finds and opens its input, what time each record stands for, how trajectories and restart files
> are written, and the index of the pages of this guide.
> **Does not cover:** the keys that set the paths and the time window ([configuration/data.md](configuration/data.md) §5, [configuration/time.md](configuration/time.md) §6); how
> velocity is blended between two records ([time_integration.md](time_integration.md)); sampling scalars along the tracks
> ([field_sampling.md](field_sampling.md)); the statistics store ([statistics.md](statistics.md)).
> **Code:** `src/kelp/readers/__init__.py:get_reader`, `src/kelp/tracking.py:_VelCache`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

This guide describes what surrounds the particle-stepping loop: files on disk become velocity fields in memory, each
field gets the time it stands for, and the paths go back to disk. [architecture.md](architecture.md) shows where these
pieces sit in a run.

| Question | Page |
|---|---|
| Which file or variable does KELP open, yearly files, mesh files, the vector frame of FESOM2 output | [io_and_time/finding_files.md](io_and_time/finding_files.md): §2 |
| What time does a record stand for, means and snapshots, start date, step and record interval, cycling | [io_and_time/time_axis.md](io_and_time/time_axis.md): §3 |
| What is in the trajectory file, its time, release variables, how to read it | [io_and_time/output.md](io_and_time/output.md): §5 to §5.3, §5.7 |
| When a velocity or a sampled field is missing in the output, CF conventions, global attributes, old files | [io_and_time/output_details.md](io_and_time/output_details.md): §5.4 to §5.6, §5.8, §5.9 |
| Restart files, resume mode, a long run in several jobs | [io_and_time/restarts.md](io_and_time/restarts.md): §6 |
| The readers, the velocity cache, the order of the calls | this page: §1, §4, §7 |

The sections keep their numbers over all pages.

## §1 Readers and the model registry

Different ocean models store their meshes and velocities differently, so the
tracker keeps a small **registry** of model-specific readers. `get_reader(name)`
looks a reader up by model name — `"fesom2"`, `"fesom14"`
(FESOM 1.4), `"fesomc"`, `"fvcom"`, `"nemo"`, `"mitgcm"`,
`"oceananigans"`, `"mom6"`, `"icon"`, `"roms"`, `"lonlat_centre"`, and `"healpix"` — and
auto-imports the matching module the first time it is asked for. An unknown name
raises a clear error listing the readers that are available.

Every reader exposes the same interface, so the tracking loop never
needs to know which model it is reading:

- `load_mesh(mesh_cfg)` builds the mesh (node coordinates, element
  connectivity, depths, vertical grid) from the mesh source named in the config. A
  reader may also ask for the sections `mode` and `data` (`lonlat_centre`: land is
  what has no number in the first record).
- `open_dataset(path)` opens the velocity data and returns it as an xarray
  dataset (see [§2](io_and_time/finding_files.md)).
- `read_velocities(ds, timestep, mesh, mode)` reads one snapshot and returns the
  velocity field for that instant.
- `read_scalar_fields(ds, timestep, mesh, varnames, mode_cfg)` (optional) reads
  named node-based scalar fields for trajectory sampling — see `field_sampling.md`.

A reader may also provide `prepare(mesh, ds)`, a check of the opened dataset
against the mesh: `run_tracking` calls it right after the dataset is opened,
before any output file exists, and each realization calls it again at its
entry, after the `max_levels` cut (`kelp info` calls it once). The FESOM 1.4
reader uses it to compare the sizes, the level axis, the node coordinates and
the wet mask of the first record of every variable with the mesh. A hook
declared as `prepare(mesh, ds, *, mode_cfg=None)` is given the run's mode as
well: the HEALPix reader uses it in 3-D runs to check the vertical axes of u,
v and w at the first record against the interface table (`healpix.md` §2).

Whether a given path is a NetCDF file or a Zarr store is decided by
`_detect_engine`: a `.zarr` suffix, or a directory that contains a `.zattrs`
(Zarr v2) or `zarr.json` (Zarr v3) marker file, is treated as Zarr; everything
else is treated as NetCDF. (NetCDF
and Zarr are two on-disk formats for the same kind of gridded array data; the
tracker reads both transparently.)

## §4 The velocity cache

Reading a snapshot off disk is expensive, especially on a large mesh. The same
snapshot is often needed on several consecutive steps — both endpoints of a time
bracket are reused as the window slides, and a *cycling* run over a handful of
records re-reads the same few snapshots over and over. `_VelCache` avoids that
waste: it holds velocity fields keyed by file index, and `read_velocities` is
only called for an index that is not already in hand. After each step the cache
evicts everything except the indices still needed: the two snapshots a step
can touch, the four of a PCHIP stencil, and — with `prefetch_size > 1` — the
read-ahead window not yet consumed. This is purely a performance shortcut —
it changes nothing about the result, only how many times the disk is read.

Every field the cache stores — a single read, each record of a prefetch window,
a snapshot of the shared cache — first passes `mode.uv_vertical`
(`tracking._mark_depth_linear`): with the default `layer` it is stored as read;
with `linear` it is stored as a shallow copy marked depth-linear and checked
(u/v finite down to each column's last usable point, `vertical/uv_in_depth.md` §2.1), so a
bad record is refused when it is first read, named by its global time index.

## §7 What is called when

The pieces above fire at three different rhythms over a run.

**Once, at startup.** `get_reader(model)` selects the reader; `load_mesh` and
`open_dataset` build the mesh and open the data (§1–[§2](io_and_time/finding_files.md)). `extract_time_info`
reads the time axis into seconds and derives `file_dt`, and `dt` is auto-detected
if unset ([§3](io_and_time/time_axis.md)). If `time_averaging` is `"mean"`, the timestamps are shifted to
window midpoints — unless the record times were resolved at the open, by the
`fesom14` reader or from the stamp options (`readers.apply_time_options`, called
by `_open_run_dataset`), in which case nothing is shifted. If a `start_date` is
given, it is resolved to a starting file index against the dataset's timestamps:
the raw ones, or the resolved instants when the open resolved them.

**Every simulation step.** The step asks `_VelCache.get` for the velocity
snapshot(s) it needs; in temporal-interpolation mode a small helper blends two
adjacent snapshots to the exact step time (§4). The integrator then advances the
particles — see `time_integration.md`.

At the start of `run_single_realization` the writer gets the epoch and calendar
of `time` (`set_time_units`), the release variables (`write_release`) and, for
a shard, the global particle identifiers (`set_trajectory_ids`) ([§5](io_and_time/output.md)).

**Every output step.** `writer.append(state, time, sampled)` writes one
record per particle, labelled with the time at the end of the step ([§5.2](io_and_time/output.md));
velocities of particles that did not move with them through the step are
written as NaN ([§5.4](io_and_time/output_details.md)).

**Every `checkpoint_freq` steps.** `writer.write_checkpoint(...)` overwrites the
single restart record so the run can be resumed ([§6](io_and_time/restarts.md)).

The whole sequence, including where the stepping loop sits, is laid out in
`architecture.md`.
