# Developer notes — math kernels (`numerics/`)

> **Covers:** what each module holds, its main trap, and where its notes are.
> **Index:** [README.md](../README.md).
> **Code:** `src/kelp/numerics/integrators.py:euler_step`.

## numerics/

- **`numerics/column_mean.py`** — per-carrier column averages over `[0, D]`
  (`ColumnTable`, `column_table`, `column_uv`, `column_top_uv`,
  `column_scalar_mean`): anomaly form for velocity (0 below bed, exact `+0.0`
  in a uniform column, partial bottom cells; `at_depth`: the layer at `D`, `barycentric` node or `leastsq`
  element interpolation) and scalar means (identity or clamped quadratic
  `max(c1 x + c2 x^2, 0)` with `offset`, holding last wet layer below bed,
  `barycentric` or `nearest`). Notes: [numerics.md](../numerics.md).

- **`numerics/interpolate.py`** — u/v interpolation registry: `leastsq` (default;
  least-squares fit centred on the particle), `barycentric`, `edge_leastsq`; Numba
  kernels with a Python fallback. Node-layout u/v need `barycentric` (the fail-fast
  is in [tracking.md](../tracking.md)); so does a depth-linear node field
  (`uv_vertical` `"level"`/`"layer_linear"`), while a depth-linear element field
  (`"layer_linear"`, FESOM2, FESOM-C or FVCOM `u`/`v`) is read by `leastsq`,
  `edge_leastsq` and `barycentric`; a stencil member dry at the particle depth
  is a wall (on a sigma mesh every member is wet: the fields are read in the
  sigma fraction that the integrators hand them). Trap: the
  depth-linear cores copy blocks of the layer cores on purpose — change both
  together (the list is in [numerics.md](../numerics.md)).
  Notes: [numerics.md](../numerics.md); the time-blending kernel twins the fused
  integrators call: [integrators.md](../integrators.md).
- **`numerics/vertical_uv.py`** — depth-linear u/v: the data-point table
  per mesh, placement and layout (`depth_points`: the points and, per node or per
  element, the last usable point and the physical bed; the element table from the
  FESOM2 reader's declaration `mesh.metadata["uv_data_last_elem"]` / `["elem_bed"]`;
  on a sigma mesh the layer centres in the sigma fraction, every column wet to the
  bed; cached on the mesh by object identity), the bracket, read and wet test
  (`uv_bracket`, `uv_at`, `uv_wet`, njit) and the record check
  (`check_depth_linear_record`: u/v finite down to each column's last usable point;
  a run calls it once per record it stores, the interpolators and steps never).
  Trap: the cache compares by IDENTITY — replace `mesh.sigma`/`mesh.depth`/the
  declarations/`mesh.metadata["elem_bed"]`, never write them in place (an in-place
  write after the first use is not seen). Notes: [numerics.md](../numerics.md) (its own section and the interpolate.py
  bullet); the entry gate and the fused twins in [integrators.md](../integrators.md);
  the option and the cache marking in [tracking.md](../tracking.md); the HEALPix
  declaration and the FESOM2 element bottoms in [readers.md](../readers.md); `VelocityField.uv_vertical`
  in [core.md](../core.md); topic doc [../vertical/uv_in_depth.md](../../vertical/uv_in_depth.md) §2.1.
- **`numerics/vertical.py`** — z-level layers, depth clamping and W interpolation
  (vertical first, then `nearest`, `leastsq`, `barycentric` or `idw` across the
  neighbours, bottom-aware). Notes: [numerics.md](../numerics.md); the `w_interp`
  validation against its method map: [config.md](../config.md).
- **`numerics/bed.py`** — the bed of the cell that holds a particle on z-levels (`CellBed`, `bed_of`, `beds_at`,
  `shallowest_around`). Ask `bed_of`, never the metadata keys. Notes: [engine/bed.md](../engine/bed.md).
- **`numerics/ceiling.py`** — base of the ice per element (`Ceiling`, `ceiling_of`, `tops_at`)
  and `fill_above`, by which a node reads water above its base. Trap: ask
  `ceiling_of`, never the metadata keys. Notes: [engine/ice_shelves.md](../engine/ice_shelves.md).
- **`numerics/vertical_sigma.py`** — sigma-coordinate (FESOM-C, FVCOM) column geometry,
  layers, and W sampled along the particle's sigma level. Notes:
  [numerics.md](../numerics.md); the sigma step itself in [readers.md](../readers.md)
  (the `fesomc.py` 3-D W bullet).
- **`numerics/sigma_nodes.py`** — sigma levels that differ from node to node
  (`Mesh.sigma_nodes`, FVCOM): two-ring triangle lookup (`columns_at`), nominal
  equal-layer table (`nominal_table`, `nominal` with `s / n` and `centres=True`
  for depth-linear u/v), step-carry share and layer-thickness ratio (`carry`),
  and layer lookup (`layer`). Notes: [numerics/vertical.md](../numerics/vertical.md),
  [readers/fvcom.md](../readers/fvcom.md).
- **`numerics/temporal_reconstruct.py`** — 4-snapshot PCHIP (Fritsch–Carlson) blend
  in time, opt-in via `numerics.temporal_reconstruction: pchip`. Notes: inside the
  integrators section, [integrators.md](../integrators.md).
- **`numerics/rng.py`** — 64-bit component codes of the counter-based random
  draws (`comp_code`, `comp_code_py`, `CORE_COMPONENTS`, `MODULE_ID_MIN = 32`):
  module id in bits 0–15, stream id in bits 16–31, sub-step in bits 32–63;
  built-in draws keep ids 0, 1, 2 (`vertical_accept`), 3 (`horizontal_accept`), 10, 11 (stream 0,
  sub-step 0); the modules draw with `ops.comp_code`, which gives the same
  codes. Notes: [numerics.md](../numerics.md).
- **`numerics/diffusion.py`** — stochastic diffusion: the counter-based RNG (every
  draw fixed by seed, realization, particle, step and component — independent of
  thread order and restarts), the uniform, Euler–Maruyama and Milstein kernels,
  the Hastings acceptance helpers (`hastings_ratio`, `horizontal_kick_accepted`,
  `scan_kh`), Kh
  interpolation and gradients, and the vertical Az kick (constant Brownian kick or
  Metropolis-adjusted Langevin kick `az_field_kick` in transformed coordinate `s`
  for field `A_z`). Trap: the particle key is the
  original state index plus the shard offset, never the alive-compacted index.
  Notes: [numerics.md](../numerics.md); `DiffusionConfig` in [config.md](../config.md); how
  the Kh and Az fields are read in [readers.md](../readers.md) and carried in
  [core.md](../core.md) (`VelocityField`); the `--seed` override in
  [tracking.md](../tracking.md) (`cli/main.py`).
- **`numerics/varying_kh.py`** — 3-D horizontal kicks with a spatially varying
  diffusivity (`scheme: hastings1970`; Hastings, 1970): `node_kick` on node meshes
  and `cell_kick` on C-grid meshes (`Mesh.sides`), accepting each kick at constant
  depth with the Hastings ratio and rejecting kicks onto land, across open edges,
  or below the bed so the walk ends no particle (ice-shelf bases are refused outside
  the kick by `engine/ceiling.py:refuse_kicks`). Notes:
  [numerics/diffusion_and_beaching.md](../numerics/diffusion_and_beaching.md); user guide
  [../diffusion/varying_in_3d.md](../../diffusion/varying_in_3d.md).
- **`numerics/az_substeps.py`** — the step of the vertical Az kick: `az_columns`
  (interface depths and floors on node and C-grid meshes; `1 - sigma` or `(K, N)` `1 - sigma_nodes` and 1 on sigma meshes), `az_dt_sub_max`
  (effective cap: configured value, else `300.0` s with `var_az`, else `None`),
  `az_sub_steps`, and `sub_steps_text`, shared by the column step of the physics
  modules and the core kick. Imports nothing of Numba at import. Notes:
  [numerics.md](../numerics.md).
- **`numerics/beaching.py`** — beaching decisions (four combinable criteria,
  resuspension): criteria masks are NumPy, and the two stochastic draws
  (stranding and resuspension) run in one compiled Numba kernel
  (`_bernoulli_draws`, thread-count independent), ORed into the criteria
  decisions; a `BEACHED` particle with reason `LANDFAST` never resuspends and
  keeps a zero `wet_streak`. The status changes are applied by the hook in
  `tracking.py`. Trap: `_bernoulli_draws` compiles `diffusion._philox_uint64`
  into its Numba cache entry, so a change to `_philox_uint64` needs a cache-bust
  line in `beaching.py` as well. Notes: [numerics.md](../numerics.md); the hook in
  [tracking.md](../tracking.md); the options in [config.md](../config.md); the dry mask in
  multi-year FESOM2 input in [readers.md](../readers.md).
- **`numerics/sampling.py`** — scalar fields (temperature, salinity, …) sampled at
  particle positions for the output; direction-free (backward equals forward).
  Notes: [numerics.md](../numerics.md); when samples are taken: [tracking.md](../tracking.md).
- **`numerics/stream_sampling.py`** — the locator and bilinear value of a CF
  latitude-longitude auxiliary stream (`latlon_locate`, `latlon_value`,
  `sample_latlon`): search, wrap cell, closed ends, no value at a non-finite
  corner; the vector frames of streams (`sample_latlon_vector` rotates in the
  sampler, `rotate_record_vectors` rotates mesh-stream records once at load);
  and once-per-step primary passive scalar sampling (`sample_primary`) from the
  step-start velocity payload.
  Trap: a mesh-stream record must be rotated exactly once, with the factors of
  the nodes' geographic coordinates. Notes: [numerics.md](../numerics.md), [engine.md](../engine.md).
- **`numerics/healpix_sampling.py`** — value and vector of an auxiliary-stream field on a HEALPix grid of any `nside`,
  from the four pixel centres around the point; vectors are turned to the point's meridian in the polar caps.
  Notes: [numerics/sampling.md](../numerics/sampling.md).
- **`numerics/bilinear.py`** -- bilinear value of a rectilinear lon-lat field
  between cell centres (`bilinear`, `_bilinear_at`, `_bilinear_cell`,
  `_bilinear_value`, `_last_le`; Numba `prange` kernel with plain-Python
  fallback, no `fastmath`), shared by `statistics/fields.py` and
  `numerics/map_sampling.py`. Notes: [numerics/sampling.md](../numerics/sampling.md),
  [statistics.md](../statistics.md).
- **`numerics/map_sampling.py`** -- geographic sampling of a static user map
  (`data.maps`, `LonLatMap`): bilinear point value (`map_centre` via
  `numerics/bilinear.py`) and least finite value within a great-circle radius
  (`map_least`, `@njit(parallel=True)`). Notes: [numerics/sampling.md](../numerics/sampling.md).
- **`numerics/read_columns.py`** — blends in time only the columns a 3-D unfused
  stage reads (`columns_pay`, `reading_columns`, `w_columns`, `release`, `buffers`),
  filling thread-local NaN buffers for the particles' stencils and falling back to a
  whole-field blend when many particles make per-column fills dearer. Notes:
  [integrators/step_functions.md](../integrators/step_functions.md).
- **`numerics/integrators.py`** — Euler, RK2, RK4, RK45: fused Numba kernels and
  unfused paths, failure handling (`OUTSIDE` + `failure_reason`), diffusion
  composition, time-aware stages. `step(...)` returns a new state. Notes:
  [integrators.md](../integrators.md); also: the sigma step (integration of the
  particle's sigma fraction) in [readers.md](../readers.md) (the `fesomc.py` 3-D W
  bullet); the M1 warning, the all-dead early exit and the sigma bypass of the
  fused 3-D Euler kernel in [numerics.md](../numerics.md); the exact anchor search inside
  the fused kernels in [config.md](../config.md) (`MeshConfig.exact_nearest`) and
  [mesh.md](../mesh.md); the stage helpers, the lazy payload and the failure-reason
  merge in [core.md](../core.md) (`core/io.py`, `core/particles.py`); the edge walk in
  [tracking.md](../tracking.md).
- **`numerics/ice_drift.py`** — pure sea-ice drift: the concentration-masked
  interpolation (`_masked_combine`, `_masked_bary_core`; a node counts where its
  concentration is at or above the floor, weights clamped at zero and
  renormalised), the 2-D Euler / RK2 / RK4 ice step (`ice_step_2d`, `IceStepArgs`)
  and the end-of-step evaluation (`ice_post_eval`). Trap: every stage is
  evaluated; an outside stage wins over an all-masked one, and an all-masked step
  reverts the particle without a status change. Notes: [numerics.md](../numerics.md)
  (the mask), [integrators.md](../integrators.md) (the step).
- **`numerics/side_ice.py`** — sea ice on C-grid meshes (`Mesh.sides`):
  cell-level concentration, velocity, and thickness evaluation (`SideIce`,
  `side_ice`), stage evaluation for two-state `velocity_lock` (`side_lock_stage`,
  `side_step_records`), the 2-D pure sea-ice integrator (`side_ice_step`, Euler /
  RK2 / RK4), and end-of-step `post_step`/`post_resolve` inputs
  (`side_ice_inputs`). Notes: [numerics.md](../numerics.md),
  [integrators.md](../integrators.md); user page
  [../sea_ice/cgrid.md](../../sea_ice/cgrid.md) §14.
- **`numerics/side_velocity.py`** — the numerics of meshes with velocities on
  cell sides (`Mesh.sides`, `uv_interp: side`): the flux interpolator (Numba
  kernel `_interp_side_core`, the `side` entry of the `interpolate.py`
  registry, `interp_side_velocity`, `interp_side_velocity_3d`), the 3-D
  Euler / RK2 / RK4 step on the fractional level coordinate (`side_step_3d`,
  called from the integrators' 3-D dispatch via `_is_side_3d`), the vertical
  helpers (`level_coord`, `cell_thickness`, `cell_floor`), the physics-module
  column helpers (`BED_GAP`, `module_bed`, `module_bed_layer`, `module_layer`), and cell scalar
  sampling (`sample_side_cells`, with `hold_bed=True` and multi-field batching
  for `stream_sampling.sample_primary`, and dispatched by
  `sampling.sample_field`). Notes:
  [numerics.md](../numerics.md) (the interpolator, column helpers, and sampling),
  [integrators.md](../integrators.md) (the 3-D step); user pages
  [../nemo.md](../../nemo.md), [../writing_a_cgrid_reader.md](../../writing_a_cgrid_reader.md).
