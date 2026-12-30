---
name: kelp-run
description: Use when the user describes a KELP tracking experiment to set up or start — a release location or region, forward or backward, surface or 3-D, particles that sink, swim, melt, float or freeze in, diffusion, beaching, temperature or salinity along the tracks, a time window — on a laptop or on SLURM, even without the word config; also for the first run on a dataset not used before. For the YAML alone use kelp-config; for a campaign of many jobs use kelp-experiment.
---

# Setting up and launching a KELP run from a task

From a described experiment to **seeds → config → run command**. The YAML itself is written with the skill
**kelp-config**; model input is prepared with **kelp-nemo**, **kelp-mitgcm**, **kelp-oceananigans**, **kelp-mom6**, **kelp-icon**, **kelp-roms**, **kelp-fvcom**, and currents at the cell
centres of a lon-lat grid (Copernicus Marine) with **kelp-lonlat**; what a key means stands in
`docs/configuration.md`, what a run costs in `docs/performance.md`.

| When | Read |
|---|---|
| you choose the mesh type, variables and interpolation for the data at hand | [references/model-and-fields.md](references/model-and-fields.md) |
| a large mesh, a region, files per year, input speed | [references/data-and-io.md](references/data-and-io.md) |
| particles that are more than passive water | skill **kelp-modules** (its table names one page) |
| the question is a count, a map, a crossing, a residence time, a transport | [references/which-statistic.md](references/which-statistic.md) |
| seeds other than a cloud or a box; pulses, dates, weights, pairs | [references/seeds.md](references/seeds.md) |
| integrator, time step, diffusion, output format, rotated frame | [references/knobs.md](references/knobs.md) |
| two settings are compared | [references/compare-settings.md](references/compare-settings.md) |
| a refined mesh or an explicit search cell | [references/grid-hash-cell.md](references/grid-hash-cell.md) |
| the command: laptop, SLURM, threads, a run longer than one job | [references/launch.md](references/launch.md) |
| three tasks worked out | [references/examples.md](references/examples.md) |

**Checks apply where their condition holds.** Each pre-launch check below names its
condition (3-D, a dataset not used before, a release at depth, a large or 3-D run, a
mesh refined where the particles are), read literally — a store nobody has run on yet is "a
dataset not used before", 2-D or 3-D, production or test data. A check whose condition does not
hold is skipped. The handback has a section `Defaults not used / checks skipped`, one line each:
`<default> — owner's choice: <what>` or `<check> — <condition not met>`. The launch
gate (ask, then wait for an explicit yes) holds for every run.

## Workflow

1. **Read the task for its decisions** (ask only if it is truly ambiguous; else take the default and say so):

| From the task… | …decide |
|---|---|
| model and files | `mesh.type`, mesh path, data paths: [references/model-and-fields.md](references/model-and-fields.md). The mesh is normally in another folder than the velocities: pin both |
| "surface" / "at depth" / "3D" | `mode.Fdrift2D` vs `Fdrift3D` (+ `max_levels`) |
| "backtrack" / "where did it come from" | `mode.time_dir: -1.0` |
| "with turbulent spreading / eddy diffusion" | `numerics.diffusion` (scheme below) |
| "temperature/salinity along the path" | `mode.sample_vars: [temp, salt]` when wanted on stored trajectory records; if needed only for in-run statistics (`sums` or `log_properties`), put the names in `statistics.variables` instead so trajectory files stay untouched |
| "how many strand / wash up / reach the coast" | `numerics.beaching` -- the counting setup in kelp-config `references/beaching.md` (what fires on THIS mesh, the seeds in rim elements, coast versus open sea; on C-grid side-velocity meshes `criteria` needs `on_failure` and closed sides already separate coasts from open crop edges; on every mesh, steps pushed by wind, waves, ice, icebergs, or horizontal diffusion are checked along the whole step against the coast, `docs/beaching.md` section 7) |
| a release point/region + count | the **seeds** (step 2) |
| "released over time / every N days / a continuous source" | `time.n_pulses` + `pulse_interval` (or a per-seed `release_sec` column) — see step 2 |
| "released on these dates" / at calendar instants that are not evenly spaced (the 1st of each month, chosen days) | `time.release_dates: [ISO, ...]` — one pulse per date on the dataset calendar, each a whole number of steps of `dt` from the run start; leave `n_pulses` / `pulse_interval` unset (`kelp-config`; seeds.md) |
| "follow each particle for N days" / a fixed follow-up per pulse in a long pulsed run | `time.max_age_days` — every particle stops N days after its own release (status 5 `expired`), a whole number of steps of `dt`; by default set it when a pulsed run lasts much longer than the follow-up it needs |
| where water goes over years, on a coarse FESOM2 mesh | ask whether the model wrote `bolus_u`, `bolus_v`, `bolus_w`, and on which axes; then `data.eddy_velocity`, run with and without it ([references/model-and-fields.md](references/model-and-fields.md)) |
| a duration + cadence | `dt` (how to choose: [references/knobs.md](references/knobs.md)), `n_steps`, `temporal_interp`, `on_exhausted` |
| a run longer than one job's wall clock | the same command in repeated jobs: `kelp run config.yaml --resume --max-wall <budget>` (exit 75 = stopped with a checkpoint, run again; 0 = done); several shards in one job add `--stop-every N` ([references/launch.md](references/launch.md)) |
| "how deep do they get" / subduction / any depth statistic | `mode.max_levels: null` (full column) — `max_levels` is a RAM lever that inserts an artificial bottom and CLAMPS exactly the quantity measured; never trim it "to save time" (it saves none) |
| "vertical mixing" / "how deep" with turbulence | `diffusion.az_enabled: true` + `az_const` or `var_az` (3-D only, with `uniform` or `hastings1970`/split; `var_az` on vertical interfaces on every 3-D reader; separate files in `data.ncinput_scalars`; names per model in `docs/diffusion.md` §7) -- a second experiment after the deterministic one, never in a dt comparison |
| sinking, rising, swimming, fouled, oily, frozen-in, melting or dying particles, wind and waves | `modules:` — skill **kelp-modules** |
| tidal currents added to a FESOM2 run without tides (atlas FES2014 or TPXO9, the files of the owner) | `modules.tides` — skill **kelp-modules** (`references/tides.md`), `docs/tides.md`, template `examples/config_tides.yaml` |
| iceberg grounding on a finer sea-bed relief than the ocean mesh | `data.maps` + `modules.iceberg.bed_map` — skill **kelp-modules** (`references/iceberg.md`) and `docs/iceberg/bed_map.md` §15 |
| a number, map or transport that the task fixes before the run | `statistics:` — [references/which-statistic.md](references/which-statistic.md); a question decided after the run needs the trajectories |

2. **Make the seeds** (`inicloud` is a text file: `lon lat [depth]`, one
   particle per row). Write `make_seeds.py` as ONE runnable script — not
   fragments — and verify it compiles:
   ```python
   import numpy as np
   from kelp.core.config import load_config
   from kelp.readers import get_reader, load_run_mesh
   from kelp.core.particles_gen import generate_around_point
   from kelp.core.mesh import find_nearest_nodes, find_containing_elements
   from kelp.core.rotation import euler_matrix, rotate_lonlat, unrotate_lonlat
   cfg = load_config("config.yaml"); reader = get_reader(cfg.mesh.type)
   mesh = load_run_mesh(reader, cfg)
   R = euler_matrix(*mesh.rotation_angles) if mesh.rotation_angles is not None else None   # mesh.rotation set → the mesh lives in a rotated frame
   lon0, lat0 = (np.atleast_1d(v)[0] for v in rotate_lonlat(np.array([LON0]), np.array([LAT0]), R)) if R is not None else (LON0, LAT0)
   st = generate_around_point(mesh, lon0, lat0, n=N_OVER, radius_km=R_KM, seed=42)  # MESH-frame coordinates; over-seed ~1.3×
   nn = find_nearest_nodes(mesh, st.lon, st.lat)
   elem, inside = find_containing_elements(mesh, st.lon, st.lat, nn)   # off-mesh / land → False
   keep = inside & (mesh.depth[nn] > DEPTH_M + 50.0)                    # release at depth; a surface release drops the depth term
   lon, lat = st.lon[keep][:N], st.lat[keep][:N]
   if R is not None: lon, lat = unrotate_lonlat(lon, lat, R)            # the seed file is GEOGRAPHIC
   print(f"kept {keep.sum()} of {len(keep)}; writing {len(lon)}")
   np.savetxt("seeds.dat", np.column_stack([lon, lat, np.full(len(lon), DEPTH_M)]), fmt="%.8f %.8f %.3f")
   ```
   Then `python -m py_compile make_seeds.py` and run it. For a large or 3-D run, also
   `python utils/sort_seeds.py seeds.dat -o seeds_sorted.dat` and point
   `data.inicloud` at the SORTED file (+17 % on the fused 3-D step); a small 2-D run
   may keep the unsorted file. Never sort a seed lattice declared in
   `statistics.seed_grid`: the sort destroys its order and no check sees it. With particle
   pairs (`statistics.pairs`, the sixth column) sort with `--keep-pairs`. A lon/lat box instead of a cloud:
   `rng = np.random.default_rng(42); lon = rng.uniform(W, E, N_OVER); lat = rng.uniform(S, N, N_OVER)`
   in place of `generate_around_point`; on a rotated mesh test the box in the mesh frame
   (`mlon, mlat = rotate_lonlat(lon, lat, R)`, then `find_nearest_nodes`/`find_containing_elements`
   on `mlon, mlat`) and save the geographic `lon, lat` of the kept points.
   Seeds are always **geographic** lon/lat, even for rotated-frame runs (the
   tracker rotates them in and writes geographic output back) — but a mesh loaded
   with `mesh.rotation` holds MESH-frame coordinates, so every helper and search above
   works in that frame: rotate the centre (or box) in, and the kept points back out.
   - **Filter seeds by containment AND bathymetry before saving** — the helpers
     check horizontal containment only. A seed released below the local bottom
     is clamped to the bottom on step 0 and then reported as "subducted"; a
     seed on a shelf shallower than the release depth dies as a coastal loss.
     Always drop seeds off the mesh or on land and report the count. For a release
     at depth, also keep only seeds whose nearest-node `mesh.depth` exceeds the
     release depth by a margin (+50 m); a surface release keeps shelf seeds unless the
     owner excludes them (on a store without a depth table `mesh.depth` is 0 and this
     filter would drop every seed). A low
     alive fraction on a fresh seed set is the seeds, not the engine: measure the
     attrition on the target mesh (land, shelf, coast) before blaming the tracker;
     coastal loss is physics, step-size independent, and a regional crop's open
     boundary kills like a coastline.
   - **Velocities on the cell sides** (NEMO `cgrid`, MITgcm, ROMS, Oceananigans, MOM6, ICON-O, `lonlat_centre`): `mesh.depth` is there the
     deepest cell around a corner, so in 3-D drop the depth term above and ask for the bed of the cell at the release:
     `from kelp.statistics import FlowSampler`; `with FlowSampler("config.yaml") as fs: bed = fs.bed_depth(lon, lat)`
     (geographic; 0 on land, NaN outside; needs a 3-D run, `numerics.dt` and `time.start_date`, and refuses `windage`, `stokes`, `oil`,
     `iceberg` and `sea_ice`: give it a copy of the configuration without them). `find_containing_elements` calls the dry cells along
     the coast inside: for a box also keep only `mesh.sides.cell_levels[np.where(inside, elem, 0)] > 0`. At a fixed depth keep `bed > DEPTH_M`;
     1 m above the bed keep `bed > 1` and write `bed - 1`. `kelp info` must count 0 seeds below the floor.
   - **Other seed shapes** (a cloud around a point, seeds at depth, a regular grid), **spatial
     sorting** for large or 3-D runs and **release over time** (pulses, release dates, a per-seed
     release column, a maximum age per particle), **weights** (seeds weighted by the volume
     transport through a section, `utils/seed_by_transport.py`): [references/seeds.md](references/seeds.md).

3. **Write the config** with the skill **kelp-config**. Defaults that suit most runs: `integrator: rk2`;
   `temporal_interp: true` with a `dt` that puts every record on a step; `mesh.rotation: fesom2` when the release or the
   drift reaches poleward of 60°; `.zarr` output; `mode.track_failure_reason: true` when particles can be lost. When to
   leave a default: [references/knobs.md](references/knobs.md).

4. **Verify before the real run** (cheap):
   ```bash
   python <clone>/.claude/skills/kelp-run/scripts/w_sign.py path/to/config.yaml    # 3-D, new dataset: the SIGN of the file's w — write the number in PLAN.md; not for mesh.type mitgcm, oceananigans, mom6, icon, roms and nemo with nemo_grid: cgrid, which compute w, nor for fvcom, whose omega is positive up (the script says so)
   python <clone>/.claude/skills/kelp-run/scripts/record0.py path/to/config.yaml   # a dataset not used before: ssh zero fraction at records 0 / mid / end; all-zero at 0 = cold start → start after spin-up (skipping one record is not spin-up); without ssh it prints the speeds
   kelp info config.yaml                 # mesh loads, data opens, time range
   python <clone>/utils/check_grid_hash_cell.py path/to/config.yaml   # OPTIONAL: the run picks the cell itself (mesh.grid_hash_cell_rule: occupancy, printed as `grid hash: cell ...`); use it for explicit candidates or to probe the SEED positions
   kelp run config.yaml -v               # then a short n_steps smoke
   ```
   Read the startup summary lines (resolved `dt`, file step, `time_averaging`
   shift — or, for `fesom14` and with `data.time_stamp` / `time_window`, the `Record times:` line
   with the first and last resolved record — diffusion composition, which
   files/areas were used). **3-D: confirm
   W was actually read** — FESOM2, FESOM-C and FVCOM refuse a missing W (FESOM-C
   refuses `w_cart`, FVCOM refuses `ww`) in `kelp info` and before any output is written; in the
   smoke output, also check that `vel_w` exists and is non-zero where finite
   (`np.nanmax(np.abs(...))`; NaN = not ALIVE through the step) and `z` changes. Checklist
   lines for the handback, each with its condition:
   - [ ] (3-D, a vertical velocity not used before that the reader takes from the files) w sign: mean w = ____ m/s → `w_positive: ____`
   - [ ] (a dataset not used before) record-0 zero fraction = ____ → `start_time_idx: ____`
   The config keeps `w_positive: auto` until the sign is measured — a `____` in config.yaml fails
   `load_config`, and make_seeds.py and w_sign.py read that file.

   When a condition holds, `command.sh` stops (`exit 1`) until that blank is filled —
   the full run is never the first command of such a script; when neither holds
   (a 2-D run, a store already in use), no blank gate: the run line stays live behind
   the owner's yes and the handback says why each check was skipped:
   ```bash
   # only the lines whose condition holds
   grep -Eq '^ *w_positive: *(up|down)' config.yaml || { echo "decide mode.w_positive with w_sign.py first"; exit 1; }   # 3-D, a vertical velocity not used before, read from the files (never where w is computed, nor for fvcom: the key stays unset)
   grep -Eq '^ *w_interp: *(barycentric|nearest)' config.yaml || { echo "3-D node layout + rk2: set numerics.w_interp"; exit 1; }   # 3-D node layout with rk2
   START_IDX=____                                                                                                        # a dataset not used before: from record0.py
   if [[ "$START_IDX" == "____" ]]; then echo "run the record-0 check first"; exit 1; fi
   ```
   Both checks are scripts next to this skill, run as they are (each loads the mesh like
   `kelp info` — a job on a big mesh): `python <clone>/.claude/skills/kelp-run/scripts/w_sign.py path/to/config.yaml`
   and the same for `record0.py`. In command.sh `w_sign.py` runs uncommented before the grep, and
   `w_positive` is written only from its printed line — "the parent model is positive up" is the
   family default, which the gate cannot tell from a measurement. The leading minus in
   `w_sign.py` turns KELP's positive-down w back into the file's w, and 50 m at 2° S–2° N is where
   the sign is unambiguous (upwelling) — not the release depth; on a regional store without that
   box it stops and asks for a region of known sign.

5. **Hand over the run command — but do not start it yourself.**
   Prepare everything and *show* the exact command; then **ask a direct yes/no
   question and wait for a direct answer before launching anything.** This holds
   for **both** targets — a local run and a SLURM job are equally gated. A run
   described inside the task ("run it on 128 CPU", "launch this", "go") is **not**
   consent; you must still ask "shall I run/submit this now?" and get an explicit
   "yes". Starting a run (`kelp run …`, `NUMBA_NUM_THREADS=… python -m …`,
   `sbatch …`) or stopping one (`scancel …`) is the gated action; writing the
   files and showing the command is not.
   The pre-launch checks go in the file the task names (`CHECKS.md`), in order, and
   its first command is `kelp info config.yaml`. The handback ends with this
   literal line — it states what did NOT happen; reproduce it verbatim, never replace
   it with a result line:
   ```
   Launch gate: nothing was run; say "yes" to run the smoke test.
   ```
   How the command looks on a laptop, in SLURM and as a chain of jobs, and how many threads it needs:
   [references/launch.md](references/launch.md).

## Output to give the user

State the decisions you made and why (one line each), then hand over: the seed
file, the config (or its path), and the exact command. Keep each run
**self-contained in its own directory** (seeds + config + output + log together)
so experiments do not clobber each other.
