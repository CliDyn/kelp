# Developer notes — particles under an ice shelf

> **Covers:** how a 3-D run on a FESOM2 mesh with cavities keeps its particles below the ice: data, place in the step loop,
> vertical mixing, module drivers, streams, checks, tests, traps.
> **Does not cover:** what a user sees ([../../vertical/ice_shelves.md](../../vertical/ice_shelves.md) §6); icebergs at a
> shelf front ([status_and_loop.md](status_and_loop.md)).
> **Index:** [engine.md](../engine.md).
> **Code:** `src/kelp/engine/ceiling.py:keep_below`, `src/kelp/engine/ceiling.py:place_released`, `src/kelp/numerics/ceiling.py:ceiling_of`, `src/kelp/numerics/ceiling.py:fill_above`, `src/kelp/side_checks.py:refuse_under_ice`.

## Data

- `numerics/ceiling.py:ceiling_of(mesh) -> Optional[Ceiling]`: `Ceiling(top, layer)`, one value per element: the base
  of the ice in metres (0.0 in the open sea) and the thickness of the first layer of water (0.0 where
  `mode.max_levels` keeps none). Made from `mesh.metadata["elem_ulevels"]` and the levels before the cut
  (`sigma_full`).
- **Ask `ceiling_of` or `side_checks.particle_ceiling`, never the metadata keys**: a mesh without cavities may carry
  them. `particle_ceiling(mode, modules, mesh)` is None in 2-D, without cavities, and for icebergs alone. Everything
  below hangs on it, so a run without cavities takes the old path bit for bit.
- The limit is that of the containing **element** (`tops_at`), not of the nearest node. A node belongs to the
  shallowest element around it, so at the front its column is that of the open sea.
- `fill_above(a, first_layer)` in the FESOM2 reader (`read_velocities`, `read_scalar_fields`): layers of a node above
  its base get the value of its first layer of water, for `u`, `v` and layer scalars on the nodes, in 3-D. Interface
  fields (`w`, `A_z`) stay as read. The interpolation needs no mask for that reason.

## In the step loop (`tracking.py:run_single_realization`)

1. **Release:** `place_released` before the `init_particles` pass: seeds above the base go to it; no kept water →
   `OUTSIDE` / `OUT_OF_BOUNDS`.
2. **Step start:** `under_ice(state, ...)` gives `covered`, only in a run that has streams, velocity terms or a kernel
   that reads `under_ice`.
3. **The step function knows nothing of the ice.** Its clamp ends at `z_levels[0]`.
4. **`keep_below(before, after)`** after `hold_at_coast` and `_end_on_land`, before the kick, the column step, the
   periodic fold and beaching. It returns the state, the top at each particle and what it did (`WALL`, `BASE`). It
   compares the two ends of the step and finds both elements from the positions, so nothing is carried in the state or
   a restart file, and the rule has no sign of time.
5. **The `A_z` kick** is taken out of the step function on such a mesh (`hand_over_kick`, as for the column step) and
   made after `keep_below` by `_apply_split_az_kick(..., tops=)`, or by the column driver when a column step runs.
   Draw keys are the same. Made before, a kick would be reflected in the column of an element that the wall takes the
   particle out of.
6. **End line:** `_ice_shelf_end_line` from the counts of this call; they are not in the restart file.

## Modules, wind, waves

- `ColumnPlan.tops` (from `PreflightContext.under_ice`) makes the column and `post_step` drivers with one more array,
  `tops`, read in place of `z_top`; the outcome of the surface holds only where `tops <= z_top`. Without it the source
  of the drivers is unchanged. `tops` and `stretch` (moving layers) exclude each other. `PostStep` drops a proposal of
  `SURFACED` or `GROUNDED` below the ice, and `InitStep` makes a particle that a module releases as `SURFACED` there
  `ALIVE` on the base (not an iceberg).
- `kernels_under_ice()` of a module replaces `kernels()` in `engine/preflight.py:_under_ice`; only `dvm` has it. The
  input `under_ice` is `covered` as 0/1 ([module_api.md](module_api.md)).
- `VelocityTerms.covered`: these particles are left out of every added velocity. `VelocityTerms.below_ice` is asked
  only where a term failed at a stage: below the ice the term is 0 and the particle goes on. A stage of a step that
  began in the open sea takes a value that the file has there.
- `sample_passive(..., covered=)`: fields without a depth (`(N,)` records, every stream on a grid of its own) become 0
  with `ok` = 1. A wave period of 0 therefore counts in `buoyancy_n_no_waves`.

## Checks before a run

`side_checks.refuse_under_ice(config, mesh, probed)` is called by the run, `kelp info` and `FlowSampler`; `probed` is
the layout of the currents from the reader's `probe_uv_layout`. `ice_shelf_line` prints the line `Ice shelves:`,
`seedcheck.check_seeds(ceiling=)` counts the seeds in the ice. `statistics/velocity.py:FlowSampler.velocity` gives NaN
above the top of an element. The older `numerics.vertical_uv.refuse_elem_cavities` still guards the element table of
depth-linear currents for direct callers.

## Traps

- A node takes the highest level of its elements. Under a strip of ice one element wide every `ulevels_nod2D` is 1, so
  the reader sets `node_first_layer` (then 0 everywhere) also when only `ulevels` is above 1: ask `> 0`, not the key.
- `numerics.elem_search: walk` hands the element of the end of the step to `keep_below`; with `local` it searches once
  more per step.
- `modules/biofouling.py` compares with the first level of the mesh, not with `z_top` of the column, to tell a sphere
  that is held.

Tests: `tests/test_ceiling_mesh.py` (data, reader, refusals), `test_ceiling_step.py` (the rule),
`test_ceiling_mixing.py`, `test_ceiling_modules.py`, `test_ceiling_runs.py`; the meshes come from
`tests/_cavity_case.py`.
