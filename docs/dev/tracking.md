# Developer notes — orchestration, side checks and command line (`tracking.py`, `side_checks.py`, `cli/main.py`)

> **Covers:** the index of the notes on `src/kelp/tracking.py`, `src/kelp/side_checks.py`, `src/kelp/resume.py` and `src/kelp/cli/main.py`.
> **Does not cover:** the configuration keys ([config.md](config.md)), the trajectory writer ([writers.md](writers.md)), the step functions ([integrators.md](integrators.md)).
> **Code:** `src/kelp/tracking.py:run_tracking`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

Developer notes, level 2 — index: [README.md](README.md).

| What | Page |
|---|---|
| The loop and its clock: `run_tracking`, `run_single_realization`, `track_particles`, record times, cycling, resume mode, the step clock | [tracking/loop_and_clock.md](tracking/loop_and_clock.md) |
| Physics modules, streams and velocity terms in the loop: preflight and drivers, status sets, properties, caches of auxiliary streams, averages over a depth, icebergs | [tracking/modules.md](tracking/modules.md) |
| Options of a run in the loop: beaching, sampled variables, checks of the u/v interpolation, `mode.uv_vertical`, maximum age and release dates, edge walk, rotated frame, diffusion, helpers that other modules borrow | [tracking/options.md](tracking/options.md) |
| In-run statistics and pure sea ice in the loop: the step hook of the statistics, their setup and restart; the preflight and the step of a run on the ice velocity | [tracking/statistics_and_sea_ice.md](tracking/statistics_and_sea_ice.md) |
| Command line and checks before a run: `kelp info` and `kelp run`, the checks of side-velocity runs, the lines on seeds and particles | [tracking/cli_and_checks.md](tracking/cli_and_checks.md) |
