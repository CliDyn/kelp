# CLAUDE.md — guide for agents that work with KELP

KELP is a Python tracker of Lagrangian particles in the output of ocean models. It runs on the model's own mesh
(triangles, quadrilaterals, HEALPix pixels, C-grid cells) in 2-D and 3-D, forward and backward, on one machine with many
threads (Numba).

This file is an index and the rules. It is read in every session, so it stays below 15 KB: a feature gets one line with
its page, never its details. **Read the page before you use or change the feature.** Every guide is `docs/<topic>.md`;
a long one is an index with pages in `docs/<topic>/`, one page per question.

## Set up and start a run

Do not work a run out from the source code. The skills (`.claude/skills/<name>/SKILL.md`) know the way:

| Task | Skill |
|---|---|
| A described experiment becomes seeds, configuration and command | `kelp-run` (start here) |
| Write, check or repair the YAML file | `kelp-config` |
| Particles that sink, swim, melt, evaporate, float or freeze in: choose and set a physics module | `kelp-modules` |
| Millions of particles, many jobs, a cut-out of a large mesh | `kelp-experiment` |
| Input from NEMO, MITgcm, Oceananigans, MOM6, ICON-O, ROMS, CROCO, FVCOM | `kelp-nemo`, `kelp-mitgcm`, `kelp-oceananigans`, `kelp-mom6`, `kelp-icon`, `kelp-roms`, `kelp-fvcom` |
| Currents at the cell centres of a lon-lat grid (Copernicus Marine products) | `kelp-lonlat` |
| Read results: trajectories, statistics stores | `kelp-analysis` |
| Figures, animations | `kelp-visualize` |
| A run is slow, silent or scales badly | `kelp-diagnose` |
| Measure the speed of a machine | `kelp-bench` |

Examples to copy: `examples/config_*.yaml`, listed in [examples/README.md](examples/README.md). Tools for meshes, seeds,
vertical velocity, merging: [utils/README.md](utils/README.md). `kelp info config.yaml` checks a configuration and
prints what a run would do, without tracking.

## What KELP does, and where it is described

| Topic | Guide |
|---|---|
| The way from the configuration to the output, order of calls in a step | [docs/architecture.md](docs/architecture.md) |
| Which physics module runs with which mesh, vertical coordinate, integrator | [docs/capabilities.md](docs/capabilities.md) |
| Every key of the YAML file | [docs/configuration.md](docs/configuration.md) |
| Files that are opened, the time of a record, trajectory output, restart files | [docs/io_and_time.md](docs/io_and_time.md) |
| Running, resumed runs over several jobs, what a run says about its particles | [docs/running.md](docs/running.md) |
| Integrators (Euler, RK2, RK4, RK45), stages in time, PCHIP | [docs/time_integration.md](docs/time_integration.md) |
| Interpolation of u and v, least squares, barycentric, edge scheme | [docs/interpolation.md](docs/interpolation.md), [docs/velocity_interpolation.md](docs/velocity_interpolation.md) |
| Finding the cell of a particle | [docs/localization.md](docs/localization.md) |
| 3-D: z-levels, sigma, u and v linear in depth, w, runs without w (`mode.w_source`), particles under ice shelves | [docs/vertical.md](docs/vertical.md) |
| Eddy-induced velocity of a coarse FESOM2 run added to the current (`data.eddy_velocity`) | [docs/eddy_velocity.md](docs/eddy_velocity.md) |
| w computed offline from u, v and ssh | [docs/w_reconstruction.md](docs/w_reconstruction.md) |
| Rotated frame for tracks near the pole | [docs/coordinate_frame.md](docs/coordinate_frame.md) |
| Random walk, vertical mixing | [docs/diffusion.md](docs/diffusion.md) |
| Stranding and resuspension | [docs/beaching.md](docs/beaching.md) |
| Temperature, salinity and other scalars along the tracks | [docs/field_sampling.md](docs/field_sampling.md) |
| Counts, crossings, sums, residence times, pairs, transports during the run | [docs/statistics.md](docs/statistics.md) |
| Models: HEALPix stores, NEMO, MITgcm, Oceananigans, MOM6, ICON-O, ROMS and CROCO, FVCOM (FESOM2, FESOM 1.4 and FESOM-C: configuration §4, §5.1) | [docs/healpix.md](docs/healpix.md), [docs/nemo.md](docs/nemo.md), [docs/mitgcm.md](docs/mitgcm.md), [docs/oceananigans.md](docs/oceananigans.md), [docs/mom6.md](docs/mom6.md), [docs/icon.md](docs/icon.md), [docs/roms.md](docs/roms.md), [docs/fvcom.md](docs/fvcom.md) |
| Currents at the cell centres of a lon-lat grid: Copernicus Marine products, download, time stamps | [docs/lonlat_centre.md](docs/lonlat_centre.md) |
| Physics modules, bed and coast rules shared by all C-grid meshes (NEMO, MITgcm, Oceananigans, MOM6, ICON-O, ROMS, `lonlat_centre`) | [docs/cgrid_modules.md](docs/cgrid_modules.md) |
| A reader for another C-grid model | [docs/writing_a_cgrid_reader.md](docs/writing_a_cgrid_reader.md) |
| Wind, waves, ice, light from other files (`data.aux_streams`) | [docs/aux_streams.md](docs/aux_streams.md) |
| Speed, memory, threads, measured rows | [docs/performance.md](docs/performance.md) |
| What was compared with what | [docs/validation_and_performance.md](docs/validation_and_performance.md) |

Physics modules (`modules:` in the configuration, one guide each; §8 of the configuration says which run together):
[buoyancy](docs/buoyancy.md) (settling and rising; sand, silt and mud that are lifted off the bed again:
[sediment](docs/sediment.md)), `dvm` (diel vertical migration,
[configuration](docs/configuration/module_dvm.md)), [sea_ice](docs/sea_ice.md), [windage and stokes](docs/surface_drift.md),
[oil](docs/oil.md), [bgc_traits](docs/bgc_traits.md) (mortality), [biofouling](docs/biofouling.md),
[regulated_sinking](docs/regulated_sinking.md), [iceberg](docs/iceberg.md) (with fragments and meltwater),
[tides](docs/tides.md) (tidal currents of an atlas added to a run without tides).

What is not there yet: [docs/dev/open_items.md](docs/dev/open_items.md).

## Where the code is (`src/kelp/`)

| Folder or file | What |
|---|---|
| `tracking.py` | the run: `run_tracking`, `run_single_realization`, `track_particles` |
| `core/` | mesh, particles, release, configuration, rotation: no physics |
| `numerics/` | the compiled kernels: interpolation, integrators, diffusion, vertical, sampling |
| `readers/` | one reader per model; the only place where a model's name may stand |
| `engine/` | statuses, module registry, capability table, checks before a run, column step |
| `api/` | what a physics module is written against |
| `modules/` | the built-in physics modules |
| `backends/numba/` | generated drivers of the module kernels |
| `statistics/` | in-run statistics and `kelp.statistics.analysis` |
| `writers.py`, `resume.py` | trajectory output, restart files, resumed runs |
| `visualization/`, `cli/main.py` | figures; `kelp run`, `kelp info` |

Every module has an entry in the developer notes: [docs/dev/README.md](docs/dev/README.md).

## Changing code

1. Read the entry of the module in [docs/dev/README.md](docs/dev/README.md) and the notes it names: contracts, data
   shapes, traps, measured costs. Find other mentions with `grep -rn '<module or function>' docs/dev`.
2. Write the test first, with synthetic data in `tmp_path`. Patterns, slow and data-gated suites:
   [docs/dev/testing.md](docs/dev/testing.md).
3. Update the page of the feature in the same change, then run `python docs/check_doc_sync.py`. It names pages whose
   code has changed, broken links, wrong section numbers, pages without an index and pages that are too long. Read the page
   again, correct it, then stamp it with `--bless <entry>`. A new subsystem gets an entry in `docs/doc_map.yaml`.
4. A note for users goes into `CHANGELOG.md` under *Unreleased*; a new option also into the skill that sets it.

```bash
pip install -e .                      # from the root of the repository
python -m pytest tests/ -n 4          # the default suite, no external data needed
python docs/check_doc_sync.py --pages # links, sections, indexes and sizes of the pages (a second)
```

### Conventions

- **Numba for the hot paths**, with a fallback in plain Python. No JAX, no PyTorch in the core.
- **State is immutable**: an integrator returns a new `ParticleState` by `.replace()`, it changes nothing in place.
- **A feature that is off changes nothing**: without its key a run gives the same bytes as before.
- **Refuse, do not repair**: input or a combination that cannot give a right result stops the run before any output, with a
  text that says what is valid. `kelp info` refuses the same.
- **Reader interface**: `load_mesh`, `open_dataset`, `read_velocities`, registered by `@register("name")`
  ([docs/dev/readers/interface.md](docs/dev/readers/interface.md)).
- **Methods are named by their article** (author and year), with the full reference in the guide.
- Type hints and NumPy-style docstrings on public functions; a test for every module.
- Transient files go to `./.tmp/`, not to a folder of the system.

### Traps that cost the most time

- **Two processes must not share a Numba cache.** Give each its own `NUMBA_CACHE_DIR`. After an edit of a function that is
  compiled into another file, delete `src/**/__pycache__`; otherwise the caller keeps the old code.
- **Signs and units**: depth `z` is positive down, in metres; the internal `w` is positive down, the readers convert by
  `mode.w_positive`; 1° of latitude is 111 120 m. A backward run has `mode.time_dir: -1`, `dt` stays positive.
- **Fused and unfused paths**: the step functions choose a compiled kernel by the options of the run; a change of the numerics
  must reach every family ([docs/dev/integrators/dispatch_and_terms.md](docs/dev/integrators/dispatch_and_terms.md)).
- **The mesh file is not in the folder of the data** as a rule: set `mesh.meshpath` and `data.ncinput` both.
- **Threads**: on a machine with many cores set `NUMBA_NUM_THREADS`; small arrays run slower on all of them.

## History

KELP began as a port of a Fortran tracker; what was compared and which names correspond:
[docs/dev/fortran_reference.md](docs/dev/fortran_reference.md). `TODO N.N` in the code is a label of an internal list, not
a link.
