# Developer notes — `modules/tides.py`, `engine/harmonics.py`, `numerics/tides.py`, `readers/tides/`

> **Covers:** the way of the tidal constants from the files to the velocity term, contracts, traps, tests.
> **Index:** [engine.md](../engine.md). User guide: [tides.md](../../tides.md).
> **Code:** `src/kelp/modules/tides.py:Tides`, `src/kelp/engine/harmonics.py:HarmonicSource`,
> `src/kelp/numerics/tides.py:harmonic_vector_stage`, `src/kelp/readers/tides/__init__.py:read_atlas`.

An auxiliary stream has records in time; the constants of an atlas have none. The atlas therefore stands beside the
streams: a source of its own, asked by the same places.

| Layer | What |
|---|---|
| `src/kelp/readers/tides/` | one file per format, `_READERS[name]` gives `Found(files, shared, read)` for a folder; `read_atlas(name, path, constituents, box, over) -> HarmonicAtlas(name, constituents, east, north, files)`; `HarmonicGrid(lon, lat, periodic, z)` with `z` float32 `(nlat, nlon, 2 nc)`, real and imaginary part, NaN = no value (a node without one constituent has none: some files of FES2014 differ in one node), `Z = A exp(-iG)` in m/s. `atlas_files` gives the files that are read (fingerprints of a resumed run). Names of atlases stand here only |
| `numerics/tides.py` | `CONSTITUENTS` (multiples of the astronomical longitudes, offset, nodal functions), `time_factors(names, n_j2000) -> F_k = f_k exp(i (V_k + u_k))`, the kernels `harmonic_vector_stage` (sum at the points, vector turned into the frame of the mesh) and `harmonic_has_value` |
| `engine/harmonics.py` | `load_run_harmonics(config, mesh, resolved, epoch)` reads once per run over the box of the nodes; `HarmonicSource.sample` (a stage), `.sample_step` (a step); `info_lines` (block `Tides`), `harmonic_attributes` |
| `modules/tides.py` | id 42, version `"1"`, imports `kelp.api` only: `add_tide` (`velocity_add`), `count_missing` (`update_state`), `keep_share` (`vertical_velocity`, 3-D) |

**Resolution** (`engine/registry.py`): the optional method `harmonics() -> (atlas, folder, constituents)` gives
`ResolvedModules.harmonics` (`HarmonicUse`), checked by `_check_harmonics`: known names, one atlas per run, no
`buoyancy.resuspend`. Requirements with `stream == HARMONIC` (`"harmonic constants"`, which no name in `data.aux_streams` can be) go to
`ResolvedModules.harmonic_fields`, never to `stream_fields`: no stream plan, no cadence check, no units check.

**The run** (`tracking.py`): `run_tracking` loads the source and hands it to `run_single_realization(harmonics=...)`, which
refuses a run without it. Two places ask it:

- Stage 2: `step_samples.update(harmonics.sample_step(...))`, the field `tide_stretch` (1/s). Its `field_ok` says whether the atlas
  has a value at the step start; the counter reads this one, also in 2-D, where the rate is 0.
- The stages: the source is appended to the active sources of `velocity_terms`. `stage_terms` asks a source that has a method
  `sample` instead of `_sample_source`. Its module never fails a particle, so `StreamStops` has nothing to note.

**The rate of the depth.** `tide_stretch = time_dir ln(H(x + d) / H(x)) / dt`, `d` the way of the tide alone in one step of
the integrator of the run (with another scheme a particle would go up or down on a way it does not take), `H` the nodal `mesh.depth` linear in the triangle (at least `Dmin`). It is measured from the start of the step, not
centred on it: then a run of the tide alone keeps `z / H` exactly, and backward too. `keep_share` returns
`z (exp(rate dt_sub) - 1) / dt_sub`, so the number of sub-steps does not matter.

**Traps**

- The sign of the phase: `A cos(V + u - G)`. The TPXO files hold `Re` and `Im` of `A exp(-iG)`.
- TPXO: east on the nodes half a cell west, north half a cell south; transports in cm²/s, divided by the depth of the same node.
- The calendar mappings of `engine/solar_time.py` keep the season for a 360-day year; the tide needs the instant, so
  `load_run_harmonics` refuses those calendars.
- Tests use made-up atlases only (`tests/_tides_files.py`). No value of a real atlas belongs into the repository.

**Tests:** `tests/test_tides_arguments.py`, `tests/test_tides_sampling.py`, `tests/test_tides_readers.py`,
`tests/test_tides_module.py`, `tests/test_tides_run.py`, `tests/test_tides_depth.py`, `tests/test_physics_ast.py`.
