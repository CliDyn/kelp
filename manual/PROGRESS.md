# KELP manual — build progress / plan of record

Project: `manual/` — a `book`-class LaTeX reference for the KELP
engine (numerics + source linkage). Build: `make -C manual` (pins the
TeX Live on PATH or `make TEXBIN=<texlive bin dir>`; runs `latexmk`).

Style: peer-reviewed scientific register inside a navigable book structure.
Diagrams: TikZ schematics for methods + reused method/validation PNGs from
`../plots`. Scope: numerics + code reference (no experiment results).

## Status — v2 (2026-09-24)

All chapters rewritten or checked against the engine at the September 2026 state (exact nearest-node
guard, cell rule by measurement, node table, edge least squares, edge walk, W sign contract, sigma
s-integration, sphere kicks and adjoint drift, vertical Az, RK45, HEALPix and NEMO readers, shared snapshot
cache, resumable chains, the 2026-09 performance measurements) and a new chapter 18 on the agent skills.
`main.pdf`: 106 pages, 0 overfull boxes, all cross-references and citations resolved; 27 TikZ figures,
2 pgfplots charts, 1 reused result PNG.

- [x] Front matter: title, abstract, how-to-use, notation & conventions
- [x] Ch 1 — Introduction
- [x] Ch 2 — Solver architecture & the per-step pipeline  *(pipeline TikZ)*
- [x] Ch 3 — The unstructured mesh  *(mesh, column, mesh sources; nod_in_elem2D rebuild; convexity)*
- [x] Ch 4 — Particle localization  *(grid hash, exact certificate, containment, edge walk)*
- [x] Ch 5 — Horizontal velocity interpolation  *(barycentric, leastsq, edge leastsq, Wachspress)*
- [x] Ch 6 — Vertical structure & W interpolation  *(W sign, column, sigma-following W, sigma step)*
- [x] Ch 7 — Scalar sampling
- [x] Ch 8 — Coordinate frame & rotation  *(incl. HEALPix)*
- [x] Ch 9 — Time-integration schemes  *(RK4 stages, RK45)*
- [x] Ch 10 — Temporal reconstruction  *(linear vs PCHIP timeline)*
- [x] Ch 11 — Fused vs unfused kernels  *(kernel table)*
- [x] Ch 12 — Stochastic diffusion  *(sphere kicks, vertical Az)*
- [x] Ch 13 — Particle lifecycle & boundary conditions  *(state machine, periodic windows, beaching)*
- [x] Ch 14 — Forcing input & time control  *(shared cache figure)*
- [x] Ch 15 — Trajectory output & restart  *(chunking, resumable chain figure)*
- [x] Ch 16 — Verification & validation
- [x] Ch 17 — Computational cost & performance  *(budget, layouts, mesh/particle/node scaling)*
- [x] Ch 18 — Agent skills  *(routing figure)*
- [x] App A — Configuration key reference (full tables + command line)
- [x] App B — Notation & symbols
- [x] App C — Source-code map
- [x] App D — Glossary

## 1.1 additions (2026-10-21): FESOM 1.4 reader, depth-linear horizontal velocity

Methods and code linkage only (no experiment results); 2 new TikZ figures, 5 new tables.

- [x] Front matter, Ch 1 — FESOM 1.4 in the FESOM family (a P1 model, fields on the levels at the nodes), the scope and the test count
- [x] Ch 3 — §3.5 FESOM2 element bottoms (`nlevels`/`zbar_e_bottom` → `elem_bed`, `uv_data_last_elem`; partial cells; the region tool); §3.7 the FESOM 1.4 mesh (ASCII directory, `input_rotation`, triangles from cell polygons *(TikZ)*, `deptho`, cavities planned)
- [x] Ch 5 — Common properties: depth first, then the horizontal combination; the wall rule per scheme; FESOM 1.4 in the layout table
- [x] Ch 6 — §6.4 Horizontal velocity in depth: layers or linear (placements, the data-point table, bracket and blend, walls at depth per interpolator and the fallbacks, time and stages, sigma meshes in `s`, FESOM 1.4 prism-wise, the record check, refusals) *(TikZ: column stencil with a wall)*
- [x] Ch 11 — the depth-linear fused twins (one paragraph)
- [x] Ch 14 — the FESOM 1.4 reader in the reader layer, the `prepare` hook; record times resolved by the reader and why `data.time_averaging` is refused
- [x] Ch 15 — the `uv_vertical` attribute; one vertical rule per trajectory (checkpoint, resume, writer)
- [x] Ch 16 — §16.3 the depth-linear analytic suite, its sigma counterparts and mutation pass; the published FESOM 1.4 data checks
- [x] Ch 17 — the cost of the depth rule per 3-D step (table from `benchmarks/single_node/depth_linear_cost.md`)
- [x] App A — `mode.uv_vertical`, `mesh.type: fesom14`, `mesh.input_rotation`, `data.time_stamp`/`time_window`/`time_offset`, the fesom14 note on `data.time_averaging`
- [x] App B, App D — the new symbols and glossary entries
- [x] App C — the new source files and a symbol table for the depth-linear rule and the FESOM 1.4 reader

## In-run statistics (2026-12-01)

The optional `statistics:` section, documented against `docs/statistics.md`, `docs/configuration/statistics_section.md` §7 and the
code; a new chapter 18 (`chapters/18-statistics.tex`; the agent skills chapter moved to 19, `chapters/19-agent-skills.tex`); 3 new TikZ figures, 3 new tables in the chapter, 1 cost table in Ch 17, 2 key
tables in App A, 1 symbol table in App C. `main.pdf`: 152 pages (128 before), 0 overfull boxes, all
cross-references and citations resolved.

- [x] Ch 18 (new) — In-run statistics: why count inside the run; the worked configuration (the statistics part of
  `examples/config_statistics.yaml`) and the read; the step hook and the status contract *(TikZ: one step on the
  record clock)*; the clock (event instant, age, windows, sampling, follow-up cutoff); grids and labels (cell edges,
  HEALPix NEST); section lines and the crossing rule (pieces, lifted chart, side, ownership, directions, the whole
  sphere) *(TikZ: crossing of a piece)*; depth horizons; the four items; the store and its commit protocol *(TikZ:
  generation commit)*; checkpoints, the standalone restart and the compatibility record; merges legs → shards →
  jobs; reading a store (denominators, age and calendar, censoring); thinned trajectories; memory, overflow
  headroom and `kelp info`; measured cost; verification; limits of this version
- [x] Ch 2 — the statistics preflight before the first writer; the hook in the step figure and in the step prose;
  `stat=` in the verbose line; generations and the standalone restart
- [x] Ch 13 — §13.6 the statuses as the in-run statistics count them
- [x] Ch 14 — the clock of the statistics: `every_steps_origin` and calendar epochs
- [x] Ch 15 — the statistics store beside the trajectories, thinned files (`statistics_trajectories`,
  `n_particles_run`), the standalone restart, chains (`--kind legs`), shards (`--kind shards`)
- [x] Ch 17 — §17.9 in-run statistics: the cost table from `benchmarks/single_node/statistics_cost.md` (geographic and
  rotated frame, 128 and 16 threads), `stat=` in the phase split, the memory estimate
- [x] Ch 19 (skills) — the statistics in `kelp-config`, the `kelp-analysis` reference
  `references/in-run-statistics.md`, the leg driver of `kelp-experiment`
- [x] App A — the `statistics` keys (top level, items, refusals at start); `-o`, `-v` and `kelp info`
- [x] App B, App C, App D — the new symbols, the `statistics/` package and `utils/concat_statistics.py` with a
  symbol table, the glossary entries (particle-step, particle-sample, generation, cohort, censoring, follow-up
  cutoff, statistics store, section line, standalone restart)
- [x] Front matter, Ch 1 — the chapter in the abstract, how-to-use and the organization paragraph
- Two places where the code differs from the Markdown docs are documented as the code, with a
  "Code vs. documentation" callout: the statistics phase is not single-threaded throughout (HEALPix lookup and
  crossing search are parallel kernels), and an unused calendar window is refused on an axis without calendar
  epoch.

## Physics modules (2026-12)

The physics-module layer (`modules:` section, `api/`, `engine/`, `backends/numba/`, `modules/` with built-in
`buoyancy` and `dvm`), per-particle properties, module statuses 6--8, the status resolver, the vertical column
step, generated compiled drivers, property trajectory output, and statistics/skills updates.

- [x] Ch 20 — Physics modules *(module protocol, statuses & resolver, vertical column step, generated drivers,
  property output, built-in `buoyancy` and `dvm`)*
- [x] Front matter (`howtouse`), Ch 1 — physics modules in the capability overview, book map and chapter list
- [x] Ch 2 — `ParticleState.extras` and `release_*`; module resolution, preflight and `build_drivers` in run
  assembly; `api/`, `engine/`, `backends/`, `modules/` in the package layout; `init_particles`, `ColumnStep`,
  `PostStep` and `resolve_state` in the per-step pipeline figure and prose
- [x] Ch 6, Ch 12 — vertical motion from modules and the $A_z$ kick hand-over into the vertical column step
  (`az_dt_sub_max`, `az_guard_f`, curvature monitor); `numerics/rng.py:comp_code`
- [x] Ch 13 — eight statuses (`SURFACED`, `SETTLED`, `RETIRED` and status sets), `StatusReason` codes 0--10,
  updated lifecycle state-machine figure, `resolve_state` order with beaching and expiry, seed columns $\ge 7$
- [x] Ch 15 — `declare_statuses` (6--8), `declare_properties` (written float module properties, `output_float32`),
  mobile velocity mask, `modules`/`column_*`/`<module>_*` attributes, `restart_extra_<name>`, `kelp_generated/`
  driver folder
- [x] Ch 18 — module statuses 6--8 in `budget`, `failures`, `counts`, `snapshots` (incl.\ `position_states` and
  `connectivity`), `end_record`, `crossings`, `horizon_crossings`, `face_transports`, `modules` in compatibility
  records and `trajectory_key`, and refusal of the six unextended item types
- [x] Ch 19 — `modules:` (`buoyancy` and `dvm`) in `kelp-run`, `kelp-config` and `kelp-analysis`
- [x] App A — `numerics.diffusion.az_dt_sub_max`/`az_guard_f`, `modules:` (`modules.buoyancy` and `modules.dvm`
  tables), `statistics` status lists, extra seed columns, `kelp info` module preflight
- [x] App C, App D — `api/`, `engine/`, `backends/numba/`, `modules/`, `core/properties.py` and `numerics/rng.py`
  in the code map and a dedicated symbol table; glossary entries for physics-module concepts

## Bundled result figures (`figs/`, self-contained)
The manual embeds one reused result PNG, `revtest_roundtrip.png` (Ch 16, a June 2026 measurement,
labelled as such); every other figure is inline TikZ or pgfplots.
