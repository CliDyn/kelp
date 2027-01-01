# Developer notes — `modules/tides.py`, `engine/harmonics.py`, `numerics/tides.py`, `readers/tides/`

> **Covers:** the way of the tidal constants from the files to the velocity term, contracts, traps, tests.
> **Index:** [engine.md](../engine.md). User guide: [tides.md](../../tides.md).
> **Code:** `src/kelp/modules/tides.py:Tides`, `src/kelp/engine/harmonics.py:HarmonicSource`,
> `src/kelp/numerics/tides.py:harmonic_vector_stage`, `src/kelp/readers/tides/__init__.py:read_atlas`.

An auxiliary stream has records in time; the constants of an atlas have none. The atlas therefore stands beside the
streams: a source of its own, asked by the same places.

| Layer | What |
|---|---|
| `src/kelp/readers/tides/` | one file per format with `TITLE`, `CITATION` and `find(folder) -> Found(files, shared, read)`, listed in `ATLASES`; `read_atlas(name, path, constituents, box) -> HarmonicAtlas(name, constituents, east, north, unknown)`; `HarmonicGrid(lon, lat, periodic, z)` with `z` float32 `(nlat, nlon, 2 nc)`, real and imaginary part, NaN = no value (a node without one constituent has none: some files of FES2014 differ in one node), `Z = A exp(-iG)` in m/s. `constituents=None`: all of the folder that `CONSTITUENTS` has, in its order; the rest in `HarmonicAtlas.unknown`. `atlas_files` gives the files that are read (fingerprints of a resumed run). Names of atlases stand here only |
| `numerics/tides.py` | `CONSTITUENTS` (multiples of the astronomical longitudes, offset, nodal functions), `time_factors(names, n_j2000) -> F_k = f_k exp(i (V_k + u_k))`, the kernel `harmonic_vector_stage` (sum at the points, vector turned into the frame of the mesh; with factors of size 0 only whether there is a value: `HarmonicSource.has_value`); `nearest_with_value` (which node stands for one without a value, `on_missing: nearest`; 4 bytes per node and component: 134 MB for a global grid of 1/16 degree, 467 MB for one of 1/30; `load_run_harmonics` reads a larger part of the atlas once more when nearer water may lie beyond the first); `power_law_share` |
| `engine/harmonics.py` | `load_run_harmonics(config, mesh, resolved, epoch)` reads once per run over the box of the nodes, and refuses an atlas that gives no node of the mesh a tide; `HarmonicSource.sample` (a stage), `.sample_step` and `.add_to_columns` (a step); `info_lines` (block `Tides`), `harmonic_attributes` |
| `modules/tides.py` | id 42, version `"1"`, imports `kelp.api` only: `add_tide` (`velocity_add`), `count_missing` (`update_state`), `keep_share` (`vertical_velocity`, 3-D) |

**Resolution** (`engine/registry.py`): the optional method `harmonics() -> (atlas, folder, constituents, on_missing)`
gives `ResolvedModules.harmonics` (`HarmonicUse`), checked by `_check_harmonics`: known names, one atlas per run.
Requirements with `stream == HARMONIC` (`"harmonic constants"`, which no name in `data.aux_streams` can be) go to
`ResolvedModules.harmonic_fields`, never to `stream_fields`: no stream plan, no cadence check, no units check.

**The run** (`tracking.py`): `run_tracking` loads the source and hands it to `run_single_realization(harmonics=...)`,
which refuses a run without it. Three places ask it:

- Stage 2: `step_samples.update(harmonics.sample_step(...))`, the field `tide_own` and, in 3-D, `tide_stretch` (1/s) and
  `tide_sink` (m/s). The `field_ok` of `tide_own` says whether the atlas has a value at the step start; the counter
  reads this one. That of the other two is 1 for every particle that moves: the depth follows a borrowed tide too, and
  without a tide at the start the way of the tide has no length and both are 0.
- Stage 2, before that: `add_to_columns` adds the tide to the velocities of `sample_columns` (evaluators `column_*`
  without a `source_var`), from which `buoyancy.resuspend` and `iceberg` compute stress and melt. A field with a depth
  below every bed (the probe of `resuspend`) gets the share of `power_law_share`. `column_anomaly` stays: the tide is
  even over the draft, and its `velocity_add` moves the berg.
- The stages: the source is appended to the active sources of `velocity_terms`. `stage_terms` asks a source that has a
  method `sample` instead of `_sample_source`. Its module never fails a particle, so `StreamStops` has nothing to note.
  `covered` (below an ice shelf) switches the streams off, not such a source.

**The rate of the depth.** `tide_stretch = time_dir ln(H(x + d) / H(x)) / dt`, `d` the way of the tide alone in one step
of the integrator of the run (with another scheme a particle would go up or down on a way it does not take), `H` the
bed of the nodes linear in the element (at least `Dmin`): `mesh.depth`, and on cell sides (`mesh.sides`) `node_beds`, the
mean of the floors of the wet cells around a corner, at rest. Readers of C-grids write the deepest neighbour or zeros
into `mesh.depth`. It is measured from the start of the step, not centred on
it: then a run of the tide alone keeps `z / H` exactly, and backward too. `keep_share` returns `z (exp(rate dt_sub) - 1)
/ dt_sub`, so the number of sub-steps does not matter. That holds on z-levels. On sigma layers (`fesomc`, `fvcom`) the steps
carry `s = z / H`, or the layer and the place in it with `mesh.sigma_nodes`, to the end of the way themselves
(`integrators._sigma_carry`). On cell sides with layers that follow the bottom (`terrain`) a particle keeps its layer and its
place in it when it passes into the next cell. There `Tides.deep` is False, the module asks for no `tide_stretch` and writes
no `velocity.vertical`. The same rate on top would count the slope twice.

**Below the ice** (`HarmonicSource.node_top`, from `numerics/ceiling.py:node_tops`; None without cavities) `H` is the
water from the base `B` of the ice to the bed, and the kernel solves `dz/dt = a + r z` exactly over a sub-step.
`tide_sink` is `a = (B1 - B0 g) ln(g) / (g - 1) / dt` with `g = H1 / H0`, so `z - B` grows by `g`. `B` is linear between
the nodes (0 at the front), not the base of the element, which has steps; `engine/ceiling.py:keep_below` holds the
particle at these afterwards.

**At the bed** (`HarmonicSource._share_at_bed`): the lowest wet layer at the nearest node, on cell sides that of the cell
that holds the point. With `mesh.sigma_nodes` the levels of that node: `mesh.sigma` holds equal layers there.

**Meshes**: the rows `tides_*` of `engine/capabilities.py`: all node and element meshes (`nodes`) and all cell sides
(`side`). NEMO at the T-points is neither and is refused. Nothing in the module or the source asks for a model. On land a step ends by the rule of every velocity term (`engine/coast.py`, `_end_on_land`): `OUTSIDE`, or with
`numerics.beaching` back at its start.

**Traps**

- The sign of the phase: `A cos(V + u - G)`. The TPXO files hold `Re` and `Im` of `A exp(-iG)`.
- `M3` has the half turn of Schureman (1958) (`offset` 180°), as the files; pyTMD has none. `M1` is not in the table:
  programs differ in its nodal corrections.
- `tpxo10`: the grid file declares 1 (water) as the fill value of its masks, so they are read unmasked.
- TPXO: east on the nodes half a cell west, north half a cell south; transports in cm²/s, divided by the depth of the
  same node.
- The calendar mappings of `engine/solar_time.py` keep the season for a 360-day year; the tide needs the instant, so
  `load_run_harmonics` refuses those calendars.
- Tests use made-up atlases only (`tests/_tides_files.py`). No value of a real atlas belongs into the repository.

**Tests:** `tests/test_tides_arguments.py`, `tests/test_tides_sampling.py`, `tests/test_tides_readers.py`,
`tests/test_tides_module.py`, `tests/test_tides_run.py`, `tests/test_tides_depth.py`, `tests/test_tides_forces.py`,
`tests/test_tides_meshes.py`, `tests/test_tides_sigma.py`, `tests/test_tides_terrain.py`, `tests/test_physics_ast.py`.
