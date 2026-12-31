# Developer notes — engine, module API and built-in modules (`engine/`, `api/`, `modules/`)

> **Covers:** the index of the notes on the packages `src/kelp/engine/`, `src/kelp/api/` and `src/kelp/modules/`.
> **Does not cover:** the generated drivers and scalar operations ([backends.md](backends.md)); the keys of a module
> ([../configuration/modules.md](../configuration/modules.md) §8).
> **Code:** `src/kelp/engine/__init__.py`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

Developer notes, level 2 — index: [README.md](README.md).

To write a new module read, in this order: the module protocol, the rules for kernel functions, the page of the built-in
module that is nearest to yours, preflight.

| What | Page |
|---|---|
| Status codes, the step loop, imports, coast hold: import boundaries of `engine/`, declared status and reason codes, the resolver, the call in the step loop, icebergs at a coast or ice shelf | [engine/status_and_loop.md](engine/status_and_loop.md) |
| The module protocol (`kelp.api`): the protocol of a module, the data types of `api/specs.py`, module ids, the seawater library | [engine/module_api.md](engine/module_api.md) |
| Particles under an ice shelf: data, place in the step loop, mixing, drivers, streams, checks, traps | [engine/ice_shelves.md](engine/ice_shelves.md) |
| The bed as a wall (3-D z-levels): `CellBed`, `BedRule`, `end_elem`, tie rule, `nextafter`, `along_the_ice`/`along_the_pixels`, traps, tests | [engine/bed.md](engine/bed.md) |
| Rules for kernel functions: hooks, their inputs and outputs, constants and seeds, what the source check refuses | [engine/kernel_rules.md](engine/kernel_rules.md) |
| Preflight: boundary outcomes and types of the preflight, realizations, the checks before any output, record interval and depth of the scalars of the run's own output | [engine/preflight.md](engine/preflight.md) |
| Registry, resources, capability matrix: the table of built-in modules, driven hooks, pair rules, run order, the rows of the capability matrix | [engine/registry.md](engine/registry.md) |
| `resolve_modules`: what `engine/registry.py:resolve_modules` checks and in which order | [engine/resolve_modules.md](engine/resolve_modules.md) |
| Auxiliary streams, passive samples, velocity terms: the clock, units and coverage of `data.aux_streams`, Stage 2 of a step, `velocity_add` and `velocity_lock` terms, solar time | [engine/streams_and_velocity.md](engine/streams_and_velocity.md) |
| Sea ice of the run's own output: clock, cadence, units of the concentration, preflight and post-step evaluation of `engine/primary_ice.py` | [engine/primary_ice.md](engine/primary_ice.md) |
| `engine/column.py` and `engine/maps.py`: initialisation, vertical column step, velocity lock, `post_step` (with bed maps), and `post_resolve` | [engine/column.md](engine/column.md) |
| `modules/buoyancy.py`: declaration, kernels, preflight and tests of the module | [engine/module_buoyancy.md](engine/module_buoyancy.md) |
| `modules/dvm.py`: declaration, kernels, preflight and tests of the module | [engine/module_dvm.md](engine/module_dvm.md) |
| `modules/sea_ice.py`: declaration of the two modes, preflight and tests of the module | [engine/module_sea_ice.md](engine/module_sea_ice.md) |
| `modules/windage.py`, `modules/stokes.py`: declaration, preflight and tests of the two modules | [engine/module_surface_drift.md](engine/module_surface_drift.md) |
| `modules/bgc_traits.py`: declaration, preflight and tests of the module | [engine/module_bgc_traits.md](engine/module_bgc_traits.md) |
| `modules/oil.py`, `modules/oil_record.py`: declaration, preflight, the reader of oil records and the tests | [engine/module_oil.md](engine/module_oil.md) |
| `modules/biofouling.py`: declaration, preflight and tests of the module | [engine/module_biofouling.md](engine/module_biofouling.md) |
| `modules/regulated_sinking.py`: declaration, preflight and tests of the module | [engine/module_regulated_sinking.md](engine/module_regulated_sinking.md) |
| `modules/iceberg.py`: declaration, breakup, preflight and tests of the module | [engine/module_iceberg.md](engine/module_iceberg.md) |
| `modules/tides.py`, `engine/harmonics.py`: tidal currents of an atlas, from the files to the velocity term | [engine/module_tides.md](engine/module_tides.md) |
