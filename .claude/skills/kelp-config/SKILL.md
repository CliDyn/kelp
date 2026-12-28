---
name: kelp-config
description: Use when a KELP YAML run configuration is written, edited, reviewed or debugged — mesh and velocity files, variable names, 2-D or 3-D, backward tracking, diffusion, beaching, sampling, the time window, release dates or a maximum age, the in-run statistics section, resumed runs — or when KELP opened the wrong file or variable, ignored a key, or failed at startup on a config value, even if the user never says config. For the keys of a physics module (`modules:`) use kelp-modules.
---

# Writing a KELP run config

This skill is the way to a correct configuration. What a key means, its default and its refusals stand in
**`docs/configuration.md`** (an index; read the page of the section you write). What a choice costs stands in
`docs/performance.md`. An experiment of many jobs is set up with **kelp-experiment**.

| When | Read |
|---|---|
| you start a new file | [references/template.md](references/template.md) |
| the file is written: rules between keys | [references/cross-key-rules.md](references/cross-key-rules.md) |
| pulses, release dates, a maximum age, the number of steps they need | [references/release.md](references/release.md) |
| a `statistics:` section | [references/statistics.md](references/statistics.md) (names the page of each item) |
| strandings, "revert and retry" at the coast | [references/beaching.md](references/beaching.md) |
| a finished run is continued, or a restart moves to another mesh | [references/continuation.md](references/continuation.md) |
| you hand back a generated or campaign configuration: `validate.py`, `SUMMARY.md` | [references/handback.md](references/handback.md) |
| particles that sink, swim, melt, evaporate, float or freeze in | skill **kelp-modules** |

## Core principles

1. **Pin files explicitly.** The house preference for this project: a config
   should state outright which files will be opened, not rely on directory
   discovery. Use `data.ncinput` + `ncinput_v` + `ncinput_w` pointing at
   concrete files. FESOM2 directory mode (`ncinput: some/dir/`) silently
   takes the *first* lexicographically-sorted `u*`/`v*`/`w*`/`ssh*` match and
   merges every other readable NetCDF/Zarr in the directory — prefix globs
   mean `velocity.nc` matches `v*` and `wind.nc` matches `w*`. The directory is
   the right input in two cases: the multi-year FESOM2 layout `<var>.fesom.<YYYY>.nc`
   read by EXACT names (`mode.var_u`/`var_v`/… set; `kelp-run`, "Multi-year FESOM2
   output"), and `sample_vars` from per-variable files (temp/salt) — then warn to keep
   the directory clean. The prefix-glob risk applies to every other directory.
2. **Unknown keys have no effect.** A misspelled key (wrong case too, e.g.
   `Fdrift2d`) leaves the default in place; the run and `kelp info` list all of them
   in ONE warning, with the likely name. Read it, and keep own notes under
   `x-` keys. `statistics`, `modules`, `data.aux_streams`, `data.maps` and
   `data.eddy_velocity` refuse unknown keys.
3. **Make the implicit explicit.** Always say where the time stamps sit. Stamps at the window END (or
   snapshots): set `data.time_averaging`. Stamps at the window START, or any convention that is not the
   window end, on any reader: set `data.time_stamp` + `data.time_window` INSTEAD of `time_averaging`
   (refused next to them) — e.g. daily means stamped 00:00 of their own day: `time_stamp: start`,
   `time_window: calendar_day`; HEALPix stores written from GRIB by a polytope/earthkit download stamp
   the start, gribscan-indexed ones the end (`docs/healpix.md` §2); `mean` would place start-stamped
   records a whole window early, silently. NEMO (XIOS) and CMIP6 means are stamped at the CENTRE:
   `time_stamp: centre` + `time_window` (`calendar_month`, `5 d`); `mean` puts them half a window early. `mesh.type: fesom14` refuses `time_averaging`: its reader
   resolves what time each record represents from the files (time bounds, the raw writer's schedule,
   or `data.time_stamp` + `data.time_window`), so leave it unset there. FESOM2
   output is time-averaged at EVERY cadence, daily included. Older output is stamped at the window END: write
   `time_averaging: mean`. Output with the variable `time_bounds` and stamps in the middle of the window (newer
   FESOM2) needs `time_stamp: centre` + `time_window` (`calendar_day`, `calendar_month`) instead. MITgcm
   diagnostics averages are end-stamped too (`time_averaging: mean` is the
   default with a warning; use `instant` for state files and snapshots; skill
   `kelp-mitgcm`), but ECCO v4 stamps its means at the centre (`time_stamp: centre`); Oceananigans stamps its averages at the end (`mean`), snapshots are `instant` (skill `kelp-oceananigans`). ROMS and CROCO: `instant` for history files and averages (skill `kelp-roms`). MOM6 means: `time_stamp: centre` + `time_window` (skill `kelp-mom6`). ICON-O means: `mean`, but its CMIP6 files `time_stamp: centre` + `time_window` (skill `kelp-icon`). `mesh.type: lonlat_centre`
   requires `time_stamp` + `time_window`: a cut-out stamps a daily mean at 00:00, the original file may stamp it
   at 12:00 (skill `kelp-lonlat`). `instant` is for
   true snapshot archives (FESOM-C, FVCOM; ROMS and CROCO also use `instant`); if you cannot prove the file holds
   snapshots, write `mean` (NEMO: `centre`). Omitting it only produces a guess and a warning. Prefer
   explicit `numerics.dt` (less than one cell per step, shorter than the interval of the
   forcing; test with half the step: `docs/running.md` "Time step") and `mode.var_u/var_v/var_w` when the
   dataset uses non-default names; FESOM2, FESOM-C and FVCOM 3-D runs refuse to start
   (before any output and in `kelp info`) when their vertical velocity is not
   found, FESOM-C refuses `w_cart` and FVCOM refuses `ww` before any output as well. A HEALPix 3-D run without w
   is refused at its start (and by `kelp info`); for a store that has none (ICON in
   the DestinE stores) reconstruct one with `utils/reconstruct_w_healpix.py` and set
   `data.ncinput_w` to its output (`docs/w_reconstruction.md` §6). **But do not declare an
   optional variable the store lacks**: setting `var_eta: ssh` against a
   z-level store without ssh turns an optional input into a hard dependency
   (startup error), while leaving it unset gives eta = 0, which z-level
   advection ignores.
4. **Configs are build artefacts.** For any campaign (a sweep, a chain, more
   than two configs) write a generator script and regenerate; never hand-edit
   a generated YAML or overwrite an old run's config — a protocol change is a
   new run tag. **Validate every generated config with `load_config` before
   `sbatch`** and assert the resolved fields equal the intended matrix (a
   key without effect leaves its default — 16 identical runs that look
   fine); a parse error must never be discovered by SLURM. Use absolute paths
   in generated configs, and write floats with a dot AND a signed exponent
   (`1.0e-5`, `100.0`) — PyYAML reads `1e-5` as a STRING, so a numeric sweep
   axis can arrive as text; assert the resolved types, not only the values.

## Workflow

1. **Interview / inspect.** Establish: model family (FESOM2 → z-levels,
   FESOM 1.4 → `mesh.type: fesom14`, z-levels, u/v/w on the levels — start from
   `examples/config_fesom14_levelwise.yaml`; FESOM-C → sigma; NEMO → skill
   `kelp-nemo`; MITgcm, ECCO v4 included → `mesh.type: mitgcm`, skill `kelp-mitgcm`;
   Oceananigans → skill `kelp-oceananigans`; MOM6 → skill `kelp-mom6`; ICON-O on its triangles → skill `kelp-icon`; ROMS, CROCO → skill `kelp-roms`; FVCOM → sigma, skill `kelp-fvcom`; currents at the cell centres of a lon-lat grid, such as
   Copernicus Marine → `mesh.type: lonlat_centre`, skill `kelp-lonlat`), 2D or 3D, forward or backward, mesh path, velocity
   file(s), particle seed file, run length, output destination. If the data
   is on disk, look at it (`ncdump -h`, `ds.data_vars`) instead of guessing
   variable names and time cadence.
2. **Draft the config** from [references/template.md](references/template.md). All five sections must be
   present; an empty one (`section:` or `section: {}`) loads with its defaults. Relative paths resolve relative to the *config file's
   directory*, not the working directory.
3. **Choose the time regime deliberately.**
   - Discrete mode (`temporal_interp: false`): one file snapshot per step;
     set `dt` equal to the file step (or omit `dt` for auto-detect).
   - Sub-stepping (`temporal_interp: true`): `dt` < file step, velocity
     interpolated linearly between snapshots. With `rk2`/`rk4`/`rk45`, `dt` must
     put every record the run reaches on the step grid — a whole number of steps
     from the start (3600 → 1800, 1200, 900, 720,
     600 s; monthly means stamped at window centres → a divisor of 12 h, not
     1 day; a `start_date` between records a whole number of steps before the
     next one); any other `dt` is refused at startup. `euler` is not checked.
   - `n_steps` counts *integration* steps (dt-sized), not file records.
   - Short forcing + long run → `on_exhausted: cycle`. For monthly or yearly
     means set `temporal_interp: true` and, on a mesh type other than
     `fesom14`, `data.time_stamp` + `data.time_window`, so that the period is
     the sum of the windows (365 d for twelve months, not 364.5); snapshots
     (`time_stamp: instant`) on calendar months or years cannot cycle on any
     reader. Auxiliary streams repeat with the ocean: each file must hold the
     period of the ocean records (docs/aux_streams/repeating.md).
4. **Check the rules between keys** in [references/cross-key-rules.md](references/cross-key-rules.md), every time. These
   fail most often:
   - velocities on nodes (`unod`/`vnod`, HEALPix) need `numerics.uv_interp: barycentric`; velocities on elements keep
     `leastsq`. Decide from the variable's dimension, never from its name.
   - 3-D with velocities on nodes and `rk2`: set `w_interp: barycentric`; the default takes a slow path without a word,
     and on a mesh with ice-shelf cavities it is refused.
   - 3-D diffusion: horizontal `scheme: uniform` (one number) or `hastings1970` with `var_kh` (z-levels and C-grids; `docs/diffusion/varying_in_3d.md`); vertical mixing is `diffusion.az_enabled: true` with `az_const` or,
     where the reader takes a field, `var_az`.
   - `mode.w_positive` is written, with the number that decided it (kelp-run, step 4); unset where the reader computes w
     (MITgcm, Oceananigans, MOM6, ICON-O, ROMS, NEMO `cgrid`), for `fvcom` (`omega` is positive up) and with `mode.w_source: zero`.
   - a pulsed release: `n_steps` covers the last pulse plus the drift after it, computed and asserted
     ([references/release.md](references/release.md)).
   - `data.eddy_velocity` (FESOM2, 3-D): never guess `axes`; ask for the namelist of the model run. The block and its rules:
     [references/cross-key-rules.md](references/cross-key-rules.md).
   - `start_date` is an instant of the file's time axis, or `temporal_interp: true` is set.
5. **Verify, don't assume — and never launch.** `load_config` and `kelp info`
   are free (the mesh loads, the data open as in a run -- `ncinput_v`/`ncinput_w`
   and `ncinput_scalars` for HEALPix, NEMO `cgrid`, MITgcm, Oceananigans, MOM6, ICON-O, ROMS and `lonlat_centre` included, listing
   `Separate stores:` or `Separate files:`, and `check_az_source` validating
   `var_az`, a mistyped name in `sample_vars` refused -- and the time range prints). `kelp run` — a smoke run included — and
   `sbatch` spend compute and need the user's explicit yes: PROPOSE the smoke
   run (`n_steps: 5`, `-v`; read the startup lines for the resolved dt, file
   step, time-averaging shift, diffusion composition, files used) in your
   handback, do not execute it. The handback ends with the literal line
   `Launch gate: nothing was run; say "yes" to run the smoke test.`

## Sections of their own

`statistics:` accumulates counts, means, crossings, residence times and transports at every step, without storing the
tracks; `modules:` gives particles a motion or properties of their own. Both refuse an unknown key at load. The first is
written after [references/statistics.md](references/statistics.md), the second after the skill **kelp-modules**. A presence
map, with a hash sample of the tracks beside it:

```yaml
statistics:
  trajectories: {sample: 0.02, seed: 1}  # all (default) | none | {every_nth: N} | {sample: p, seed: s}
  grids:
    box_grid: {lonlat: {lon: [-40.0, 0.0, 0.25], lat: [50.0, 70.0, 0.25]}}   # cell EDGES
  items:
    - name: presence
      type: counts
      by: [cell]
      grid: box_grid
```

## What you hand back

`config.yaml` with all five sections, absolute paths, floats as decimals. For a sweep, a pulsed release or a continuation
also `validate.py`, run once, and `SUMMARY.md` with one line per decision
([references/handback.md](references/handback.md)). The last line of the handback and of `SUMMARY.md` is this one,
verbatim; it says what did NOT happen:

```
Launch gate: nothing was run; say "yes" to run the smoke test.
```

## Review checklist (when checking an existing config)

- Every key spelled exactly as in `docs/configuration.md`? In the five core sections and at
  the top level an unknown key has no effect and `kelp info` / `load_config` list it in one
  warning with the likely name (keys of your own start with `x-`); `statistics:`,
  `modules:`, `data.aux_streams`, `data.maps` and `data.eddy_velocity` refuse unknown keys instead (a map or stream no
  module reads is refused too; `positive` of a map: `docs/configuration/data.md` §5.3)
- All five sections present, empty ones as `{}`?
- Files pinned explicitly, or is directory discovery intentional and the
  directory clean?
- `time_averaging` set explicitly — or, for stamps that are not the window end, `time_stamp` +
  `time_window` in its place (absent for `fesom14` and next to the stamp options)?
- dt ↔ `temporal_interp` consistent (discrete mode wants dt = file step)?
- 3D: W variable actually resolves (`var_w` or `w`/`wo`/`wvel` for FESOM2,
  `w` = `Wvel` for FESOM-C, `omega` for FVCOM — all three refuse missing W,
  FESOM-C refuses `w_cart` and FVCOM refuses `ww`, before any output and in `kelp info`), and its sign convention
  is the file's: `mode.w_positive` written, with the sign-check number in a
  comment (`auto` falls back to the family default when the file has no
  `positive` attribute, and that fallback is not a decision), `max_levels` ≥ 2?
- With `statistics.derived`, `modules.buoyancy` (`law` set), `modules.biofouling` or `modules.oil`: `data.ts_convention` set from the model run's
  namelist (`eos80` for FESOM2, FESOM 1.4, FESOM-C, ROMS, NEMO with `ln_eos80`, MITgcm default;
  `teos10` for NEMO with `ln_teos10` or MITgcm or Oceananigans with TEOS-10)?
- With `data.eddy_velocity`: who said on which axes `bolus_u`, `bolus_v` were written? Do the two dates of the line
  `Eddy velocity:` in `kelp info` lie in the middle of the windows?
- Cross-key constraints from step 4 above?
- Paths correct *relative to the config file location*? (absolute in generated configs)
- Generated by a script and re-validated with `load_config` (resolved fields =
  intended values AND types)? No optional variable declared that the store lacks?
- Pulsed: `n_steps` computed from the formula in [references/release.md](references/release.md); `checkpoint_freq > 0`;
  `track_failure_reason: true`? Beaching on a coastal mesh: rim counted, gates
  consistent, `zone_depth` a plain decimal?
