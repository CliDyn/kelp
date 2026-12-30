# KELP configuration reference

> **Covers:** how a run configuration is loaded, the overrides on the command line, a checklist, and the index of the
> pages that describe every option of the YAML file.
> **Does not cover:** how the options act during a run ([io_and_time.md](io_and_time.md),
> [time_integration.md](time_integration.md) and the guides of the subsystems); writing a configuration from a described
> task (the agent skill `kelp-config`); what the statistics count and how their store is read ([statistics.md](statistics.md)).
> **Code:** `src/kelp/core/config.py:load_config`, `src/kelp/core/config.py:AppConfig`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

Every option of the YAML file that `kelp run config.yaml`, `kelp info config.yaml` and
`kelp.tracking.run_tracking(load_config(...))` read is described in one of these pages. Read the page of the section you
write. A template to copy is `config.yaml` at the root of the repository; runnable examples are `examples/config*.yaml`.

| Section of the YAML file | Page |
|---|---|
| `mode`: 2-D or 3-D, forward or backward, variable names, sampled variables | [configuration/mode.md](configuration/mode.md): §2 |
| `numerics`: time step, integrator, interpolation, output interval, checkpoints | [configuration/numerics.md](configuration/numerics.md): §3 |
| `numerics.diffusion`, `numerics.beaching` | [configuration/diffusion_and_beaching.md](configuration/diffusion_and_beaching.md): §3.1, §3.2 |
| `mesh`: which model and grid, rotation, options of the readers | [configuration/mesh.md](configuration/mesh.md): §4 |
| `data`: input, seeds, output, averaging and time stamps; `data.aux_streams` for wind, waves, ice and light; `data.maps` for static user maps; `data.eddy_velocity` for the eddy-induced velocity | [configuration/data.md](configuration/data.md): §5, §5.2, §5.3, §5.4 |
| `data.ncinput`: exactly which files a path or a folder opens | [configuration/input_files.md](configuration/input_files.md): §5.1 |
| `time`: start, length, release over time, maximum age, realizations | [configuration/time.md](configuration/time.md): §6 |
| `statistics`: keys of the section, grids, labels, cohorts | [configuration/statistics_section.md](configuration/statistics_section.md): §7 to §7.3 |
| `statistics.items`: every item with its keys | [configuration/statistics_items.md](configuration/statistics_items.md): §7.4 |
| `statistics`: what is refused when the run starts | [configuration/statistics_checks.md](configuration/statistics_checks.md): §7.5 |
| `modules`: what holds for all physics modules, which ones run together | [configuration/modules.md](configuration/modules.md): §8 |
| `modules.buoyancy`: settling and rising particles | [configuration/module_buoyancy.md](configuration/module_buoyancy.md): §8.1 |
| `modules.dvm`: diel vertical migration | [configuration/module_dvm.md](configuration/module_dvm.md): §8.2 |
| `modules.sea_ice`: particles carried by sea ice | [configuration/module_sea_ice.md](configuration/module_sea_ice.md): §8.3 |
| `modules.windage`, `modules.stokes`: wind drag, Stokes drift | [configuration/module_surface_drift.md](configuration/module_surface_drift.md): §8.4, §8.5 |
| `modules.bgc_traits`: weights that decay by mortality | [configuration/module_bgc_traits.md](configuration/module_bgc_traits.md): §8.6 |
| `modules.oil`: oil slicks | [configuration/module_oil.md](configuration/module_oil.md): §8.7 |
| `modules.biofouling`: algae on microplastic spheres | [configuration/module_biofouling.md](configuration/module_biofouling.md): §8.8 |
| `modules.regulated_sinking`: sinking phytoplankton | [configuration/module_regulated_sinking.md](configuration/module_regulated_sinking.md): §8.9 |
| `modules.iceberg`: icebergs | [configuration/module_iceberg.md](configuration/module_iceberg.md): §8.10 |
| `modules.tides`: tidal currents of an atlas | [configuration/module_tides.md](configuration/module_tides.md): §8.11 |
| References of all pages | [configuration/references.md](configuration/references.md): §11 |
| Loading and checks, overrides on the command line, checklist | this page: §1, §9, §10 |

The sections keep their numbers over all pages.

## 1. How the config is loaded

```yaml
mode:     { ... }   # tracking mode, variable names, sampling
numerics: { ... }   # dt, integrator, interpolation, diffusion, beaching
mesh:     { ... }   # mesh type and path
data:     { ... }   # input/output files
time:     { ... }   # time window, realizations
# statistics: { ... }  # optional sixth section: in-run statistics (§7)
# modules:    { ... }  # optional: physics modules (§8)
```

Rules enforced by `load_config` (verified against the code):

1. **All five sections must be present.** A missing section raises
   `ValueError: Config missing sections: [...]`. The `statistics` ([§7](configuration/statistics_section.md)) and
   `modules` ([§8](configuration/modules.md)) sections are optional.
2. **An empty section loads with its defaults**, written `mode:` with nothing under
   it or `mode: {}`. A section that is not a mapping (`mode: false`) is refused.
3. **Unknown keys have no effect, and one warning lists them all** — misspelled,
   wrong-case or misplaced keys, each with its section and the likely name:
   `run.yaml: 3 unknown keys have no effect: module (did you mean modules?);
   numerics.diffusion.az_enable (did you mean az_enabled?); time.dt (it belongs
   at numerics.dt). ...`. The run goes on with the defaults, so read the warning:
   `module:` for `modules:` is a run without physics modules. `kelp run`,
   `kelp info` and `load_config` give it. **Keys of your own** — a YAML anchor to
   reuse, a note — start with `x-`, at any level, and give no warning:

   ```yaml
   x-mixing: &mixing {enabled: true, az_enabled: true, az_const: 1.0e-2}
   numerics:
     diffusion: {<<: *mixing, seed: 3}
   ```

   The `statistics` section ([§7](configuration/statistics_section.md)) refuses every unknown key instead, and so do
   `data.aux_streams`, `data.maps`, `data.eddy_velocity`, and the `modules` section, which refuses unknown module names
   and lets each module refuse unknown settings ([§8](configuration/modules.md)).
4. **Relative paths are resolved relative to the config file's directory**,
   not the current working directory. `~` is expanded. Applies to
   `mesh.meshpath`, `mesh.levels` (when it is a path), `data.ncinput`,
   `data.ncinput_u`, `data.ncinput_v`, `data.ncinput_w`, `data.ncinput_eta`,
   `data.ncinput_scalars`, `data.eddy_velocity.path`, `data.inicloud`, `data.output_path`, the `path` of every
   auxiliary stream and map, and the path settings of the modules. `numerics.shared_fields_dir` is NOT resolved: a
   relative value is taken from the current working directory (`~` is
   expanded).
5. Validation of values (allowed enum strings, ranges) happens at load time in
   each section's `__post_init__`; invalid values raise `ValueError`
   immediately, before any data is opened. This also covers
   `mode.time_dir`, `numerics.integrator`, `numerics.w_interp`,
   `data.time_averaging`, `data.ts_convention`, `time.on_exhausted`, `time.duration_days` without
   `start_date`, `mode.sigma_layer` together with `mode.sigma_mean`, quoted
   strings where a list is expected, and the grid-hash cell bound. Checked
   when the run starts or when first used: `mesh.type` (the reader registry),
   `n_pulses`/`pulse_interval`, `time.max_age_days` against `numerics.dt`,
   `time.release_dates` against the time axis, and combinations that need the
   dataset (the velocity layout, the time axis, the presence of variables).
   The form of `time.max_age_days` (a number of days > 0) and of
   `time.release_dates` (a list of ISO dates, without `n_pulses > 1`,
   `pulse_interval` or `num_runs > 1` beside it) is checked at load.

## 9. Command-line overrides

`kelp run config.yaml` accepts overrides that win over the YAML values:

| Flag | Overrides |
|---|---|
| `-o / --output PATH` | `data.output_path` (the default statistics store follows it: `<stem>_stats.zarr`, [§7.1](configuration/statistics_section.md)) |
| `--checkpoint-freq N` | `numerics.checkpoint_freq` |
| `--temporal-interp` | `numerics.temporal_interp` (only forces *on*; absence keeps the YAML value) |
| `--seed N` | `numerics.diffusion.seed` (re-validated) |
| `--flush-every N` | `numerics.output_flush_every` (NetCDF only; re-validated) |
| `--resume` | `numerics.resume: auto`: continue from the last checkpoint ([running.md](running.md)) |
| `--max-wall TIME` | `numerics.max_wall_minutes`: `55m`, `1.5h` or plain minutes |
| `--stop-every N` | `numerics.stop_every` |
| `-v / --verbose` | progress + per-step timing |

`kelp info config.yaml` takes `--temporal-interp` and `--resume`: it then describes the run that `kelp run` makes with
the same flag.

## 10. Quick checklist for writing a config

1. Pick `mesh.type` (`fesom2`, `fesom14`, `fesomc`, `fvcom`, `healpix`, `nemo`, `mitgcm`,
   `oceananigans`, `mom6`, `icon`, `roms` or `lonlat_centre`) — this fixes the
   vertical coordinate, the default variable names, and the file-discovery rules.
2. Point `mesh.meshpath` at the mesh; prefer NetCDF mesh-diag or Zarr for
   large FESOM2 meshes.
3. Pin input files explicitly (`ncinput` + `ncinput_v`/`ncinput_w`) unless you
   deliberately want FESOM2 directory discovery — then keep the directory
   clean and remember: first sorted `u*`/`v*`/`w*`/`ssh*` match only.
4. Set `data.time_averaging` explicitly (`mean` for averaged output stamped at
   the end of its window, `instant` for snapshots) — never rely on the guess.
   Stamps at the window start (or any other place than the window end) →
   `data.time_stamp` + `data.time_window` instead, without `time_averaging`
   (daily means stamped at 00:00 of their day: `time_stamp: start`,
   `time_window: calendar_day`). **Except `fesom14`**: leave `time_averaging`
   unset; the reader resolves the record times from the files (time bounds or
   the raw writer's schedule), and `data.time_stamp` + `data.time_window` say
   what the stamps mean when the files cannot.
5. 3-D run (FESOM2 `unod`/`vnod` or `u`/`v`, HEALPix, FESOM-C, FVCOM)?
   Decide `mode.uv_vertical`: `layer` (default) or `linear` in depth (node
   u/v: `uv_interp: barycentric`; element u/v: `leastsq`, `edge_leastsq` or
   `barycentric`, on FESOM2 with a mesh diagnostic that has `nlevels` or
   `zbar_e_bottom`; on FESOM-C and FVCOM linear in the sigma fraction; C-grids with levels: no
   `uv_interp` to set); check the output's `uv_vertical` attribute. Which one
   to take: [vertical/uv_in_depth.md](vertical/uv_in_depth.md) §2.1, *Cell sides*.
   (`fesom14`: its u/v are on the levels and always linear in depth — leave the
   key unset.)
6. Decide discrete vs temporal-interp: `dt == file_dt` with
   `temporal_interp: false`, or `dt < file_dt` with `temporal_interp: true`.
7. Set the window: `start_time_idx` (or `start_date`) + `n_steps` (or
   `duration_days`), and `on_exhausted`.
8. Give `data.output_path` (`.nc` or `.zarr`) for anything longer than a toy
   run; add `checkpoint_freq` for long runs (resumable restart). If you want to
   **watch the output as it grows** or the run might be interrupted, prefer
   `.zarr` (lock-free, readable mid-run; records appear a chunk of up to 256 at a time) or `numerics.output_flush_every: N`
   (buffered NetCDF) — a plain `.nc` is HDF5-locked and unreadable until close.
9. Want maps, section crossings or status changes of many particles without
   writing every trajectory at every step? Add a `statistics:` section ([§7](configuration/statistics_section.md),
   `statistics.md`), and thin the trajectories with `statistics.trajectories`.
10. Verify with `kelp info config.yaml` (mesh loads, dataset opens, time
   range is what you expect, the statistics items and their sizes), then a short
   `n_steps` smoke run with `--verbose`.
