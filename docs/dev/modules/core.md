# Developer notes — primitives (`core/`)

> **Covers:** what each module holds, its main trap, and where its notes are.
> **Index:** [README.md](../README.md).
> **Code:** `src/kelp/core/mesh.py:Mesh`.

## core/

- **`core/config.py`** — YAML → `AppConfig` (sections `mode`, `numerics`, `mesh`,
  `data`, `time`, plus optional `statistics` and `modules`), validated at load;
  unknown keys at the top level and in the five required sections have no effect and are
  listed in one warning (`unknown_keys`), while
  `statistics` is strict and `modules` is validated by `engine/registry.py`
  (imported lazily only when non-empty). Also defines `resolve_composition`
  (moved verbatim from `tracking.py`, where `_resolve_composition` delegates to
  it). Several keys reach far beyond parsing: the grid-hash cell rule and the
  exact nearest-node guard are applied by `run_tracking`, so a driver that calls
  `load_mesh` directly applies them itself. Notes: [config.md](../config.md).
- **`core/geometry.py`** — constants and spherical helpers. `METERS_PER_DEG_LAT =
  111120.0` (Parcels' convention, deliberately not Fortran's 111 300);
  `great_circle_distance` is the spherical law of cosines, not Vincenty. Notes:
  [mesh.md](../mesh.md).
- **`core/mesh.py`** — the `Mesh` dataclass (`elem_nodes` 0-based and −1-padded,
  `depth` positive down), the grid-hash nearest-node search (KD-tree built lazily),
  containment and vertex weights, lazy caches (areas, coastal flags, neighbours),
  the edge walk. Traps: `build_node_to_elems(n_nodes, elem_nodes)` takes `n_nodes`
  first; `_grid_hash_nearest_exact` is inlined into the fused kernels of
  `integrators.py`, and Numba invalidates only on the caller's file — wipe
  `src/**/__pycache__` after editing `mesh.py`. Notes: [mesh.md](../mesh.md); the cell
  rule and the exact guard in [config.md](../config.md) (`MeshConfig.grid_hash_cell_rule`,
  `MeshConfig.exact_nearest`); the in-kernel exact search as the fused kernels use it
  in [integrators.md](../integrators.md); the local projection, the vertex weights and
  the seam-safe projection origin as the interpolators use them in
  [numerics.md](../numerics.md).
- **`core/particles.py`** — `ParticleState` (immutable: `.replace()` and
  `.with_extras()` return a new state), `ParticleStatus` (ALIVE, BEACHED,
  OUTSIDE, NOT_RELEASED, EXPIRED from `time.max_age_days`, plus SURFACED=6,
  SETTLED=7, RETIRED=8 declared only in a run whose modules state an outcome or
  a proposal that produces them, emitted by the vertical column step when
  absorbing outcomes fire), status sets (`MOBILE_STATUSES`, `COLUMN_STATUSES`,
  `COASTAL_STATUSES`, `IMMOBILE_STATUSES`, `TERMINAL_STATUSES`,
  `MODULE_STATUSES`) and `in_set`,
  `StatusReason` (0–4 plus codes 5–12 declared when proposed or initialised by a
  run's modules, such as `ICE_ABSENT` = 5, `MELTED` = 6, `LANDFAST` = 9,
  `GROUNDED` = 10, `FROZEN_IN` = 11, and `ICEBERG` = 12; `FailureReason` kept as an alias for the same class). A new optional per-particle array goes into
  `_OPTIONAL_ARRAYS`; per-particle properties live in `extras` (`Extras`
  mapping, carried by `replace`/`subset`/`snapshot`); split a state with
  `.subset()`, never field by field. Notes: [core.md](../core.md); declared codes
  and the status resolver in [engine.md](../engine.md).
- **`core/properties.py`** — per-particle properties: `PropertySpec` (with
  `to_write: bool = True`, `scope: str = "record"`, `flags`, `comment`,
  `restart`, `initial_from`, and `reset: bool = False`), `Extras`
  (read-only sorted mapping of property name to `(P,)` array), `WET_STREAK`
  (`to_write=False`), `check_property_specs`, `written_properties`,
  `trajectory_properties`, `build_extras`, `reset_values`, `restart_variable`. Imports only the
  standard library and NumPy; vector properties (`shape_tail != ()`) are not
  supported yet. Notes: [core.md](../core.md); trajectory output and restart
  persistence in [writers.md](../writers.md); `run_single_realization(...,
  properties=..., modules=...)` and `wet_streak` carry in
  [tracking.md](../tracking.md).
- **`core/particles_gen.py`** — seeding: a regular grid over the mesh, or a
  metric-scaled circle around a point; raises when no candidate lies inside the
  mesh. Notes: [core.md](../core.md); the grid-hash cell pin that survives search
  rebuilds: [mesh.md](../mesh.md) (the filter builds the search only when the mesh has
  none, and keeps an existing one).
- **`core/release.py`** — delayed and staggered release: particles are allocated
  up front as `NOT_RELEASED` and frozen until their release step; output masking
  of dormant particles and inactive velocities. The trivial schedule returns a
  plain state (byte-identical runs). Also the pure rules of the maximum age
  (`resolve_max_age_steps`, `expire_aged` at the start of a step, the record mask
  `expired_hidden`) and of the release dates (`release_clock_origin`,
  `release_date_offsets`, `release_schedule_rows`), `read_seed_column` (1-based
  extra float64 columns for module `seed_column_<k>` inputs), and the
  shard-offset rule `resolve_particle_offset` (a pulsed release with any shard
  header or offset is refused). Trap: code 5 must never occur without the key — every statistics
  branch tests it unconditionally. Notes: [core.md](../core.md); the pulse, date and
  age keys in [config.md](../config.md) (`TimeConfig`); the call sites in
  [tracking.md](../tracking.md); the seed-file header `# kelp particle_offset N`
  and its checks in [numerics.md](../numerics.md) (diffusion, "Shards").
- **`core/io.py`** — `VelocityField` (u/v on elements or nodes, `w` positive down
  at interfaces, optional Kh, Az and sampled scalars; `uv_vertical`, the vertical
  placement of u/v, checked against the shapes) and `LazyLerpField`, which
  blends a field between two snapshots only when it is first read. Notes:
  [core.md](../core.md); the cost of the eager blend it replaced: [tracking.md](../tracking.md)
  (temporal-interp mode).
- **`core/rotation.py`** — Euler rotated-frame primitives (`v_rot = R @ v_geo`;
  `"fesom2"` = (50, 15, −90)); plain numpy, run once per mesh load or snapshot,
  never in particle loops. Notes: [core.md](../core.md); how tracking uses the frame:
  [tracking.md](../tracking.md).
- **`core/shared_fields.py`** — node-shared snapshot cache: one process reads and
  publishes each snapshot, sibling shard processes map the same bytes read-only;
  any error falls back to local reads. Notes: only in [config.md](../config.md),
  bullet `NumericsConfig.shared_fields_dir`.
- **`core/side_grid.py`** — quadrilateral cells with normal velocities on their
  sides (Arakawa C-grid): `SideGrid` (hung on `Mesh.sides`, carrying required
  `closed_sides` `(S,)` bool), its layers `SideLayers` (`ZLevelSides`, and `TerrainSides` for layers that
  follow the bottom), `MovingLayers` (layers that move with the sea surface), side slot constants `W, E, S, N`,
  `coast_cells` (coastal and near-coast flags from `closed_sides`), and
  `check_side_grid` (validates corner matching, opposite outward signs, closed-side
  rules and vertical thicknesses at load). Notes: [core.md](../core.md); reader
  guide [../writing_a_cgrid_reader.md](../../writing_a_cgrid_reader.md).
