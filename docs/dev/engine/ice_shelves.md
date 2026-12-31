# Developer notes — particles under an ice shelf

> **Covers:** how a 3-D run on a FESOM2 mesh with cavities keeps its particles below the ice: data, place in the step loop,
> vertical mixing, module drivers, streams, checks, tests, traps.
> **Does not cover:** what a user sees ([../../vertical/ice_shelves.md](../../vertical/ice_shelves.md) §6); icebergs at a
> shelf front ([status_and_loop.md](status_and_loop.md)).
> **Index:** [engine.md](../engine.md).
> **Code:** `src/kelp/engine/ceiling.py:keep_below`, `src/kelp/engine/ceiling.py:refuse_kicks`, `src/kelp/engine/ceiling.py:place_released`, `src/kelp/engine/coast.py:along_the_ice`, `src/kelp/numerics/ceiling.py:ceiling_of`, `src/kelp/numerics/ceiling.py:fill_above`, `src/kelp/side_checks.py:refuse_under_ice`.

## Data

- `numerics/ceiling.py:ceiling_of(mesh) -> Optional[Ceiling]`: `Ceiling(top, layer)`, one value per element: the base
  of the ice in metres (0.0 in the open sea) and the thickness of the first layer of water. Where
  `mode.max_levels` keeps none, `top` is infinite and `layer` 0.0: closed at every depth, also at exactly the depth of the base. Made from `mesh.metadata["elem_ulevels"]` and the levels before the cut
  (`sigma_full`).
- **Ask `ceiling_of` or `side_checks.particle_ceiling`, never the metadata keys**: a mesh without cavities may carry
  them. `particle_ceiling(mode, modules, mesh)` is None in 2-D, without cavities, and for icebergs alone. Everything
  below hangs on it, so a run without cavities takes the old path bit for bit.
- The limit is that of the containing **element** (`tops_at`), not of the nearest node. A node belongs to the
  shallowest element around it, so at the front its column is that of the open sea.
- **A point on an edge or a node** is in several elements for the search, which returns the first by number. `tops_at`
  looks at the neighbours of an element under ice (`_shallowest`) and gives the element with the shallowest top of those
  that hold the point within the tolerance of the search. It does not use the exact bounding box of `_element_contains`: the end of
  a way along the front lies some last digits beside the edge. Points in the open sea skip this, and so does
  every neighbour that is not shallower.
- `fill_above(a, first_layer)` in the FESOM2 reader (`read_velocities`, `read_scalar_fields`): layers of a node above
  its base get the value of its first layer of water, for `u`, `v` and layer scalars on the nodes, in 3-D. Interface
  fields (`w`, `A_z`) stay as read. The interpolation needs no mask for that reason. The reader asks
  `layers_to_fill(mesh)`: None without cavities and with `metadata["ice_as_read"]`, which `readers.load_run_mesh` sets
  for a run of icebergs alone. Those read the file as it is, with zeros and missing values in the ice, so `leastsq` in the
  open sea beside the front takes nothing from the water below the ice.

## In the step loop (`tracking.py:run_single_realization`)

1. **Release:** `place_released` before the `init_particles` pass: seeds above the base go to it; no kept water →
   `OUTSIDE` / `OUT_OF_BOUNDS`.
2. **Step start:** `under_ice(state, ...)` gives `covered`, only in a run that has streams, velocity terms or a kernel
   that reads `under_ice`.
3. **The step function knows nothing of the ice.** Its clamp ends at `z_levels[0]`.
4. **`keep_below(before, state, mesh, ceiling, bed)`** after `hold_at_coast` and `_end_on_land`, before the kicks, the column step, the
   periodic fold and beaching. It reads `bed.end_elem` for `tops_at` (avoiding a second element search when the step function already found it) and returns the state, the top at each particle and what it did (`WALL`, `BASE`). It
   compares the two ends of the step, so nothing is carried in the state or
   a restart file, and the rule has no sign of time.
   - The height of the wall is `top1 - max(min(z, bed0), top0)`: the base and the bed (`bed.beds_of`) of the element before the step have already held the
     particle. A flat base is therefore no wall, however far the particle rose in the step.
   - `coast.along_the_ice(lon, lat, lon1, lat1, elem, depth, top, ..., through=inf)` finds the first edge on the straight line with
     `top > depth` behind it (`_first_edge`, shared with the icebergs and the bed wall), and returns start + the part along that edge, in
     metres of longitude times `cos(lat)` and latitude. `found` is an `int8` code (`SLID`, `NO_WAY`, `LAND_FIRST`; `along = found == SLID`), and passing `through = inf` stops only at land or the mesh edge (no second ice face). The new place is searched again and must have `top <= depth` and `bed1 >= depth`; otherwise the start is kept. `bed.end_elem` gets the element of the final place for wall-moved particles.
   - `WALL` stands for both outcomes, along the wall and held.
5. **The horizontal kick** (`walk_2d` of the loop) is taken out of the step function on such a mesh, which gets no diffusion arguments, and made
   after `keep_below` by `kick_beside_ice(..., bed=bed_rule)`: the same `_apply_split_diffusion_kick` with the same draws and, with a
   velocity lock, the same `_restore_locked_kick`, so a particle in the open sea has the same bits as without the ice.
   `refuse_kicks(..., bed=bed_rule)` then takes a kick back as a whole when its end lies above the top there, whatever the height of the step (via `_restore_locked_kick(..., bed=bed)`, which sets `bed.end_elem = -1` for refused kicks).
   Such a refusal is the same from either side of a face, so even water stays even. The part along the face does not have this
   property: beside a corner the first face on the line differs with the start, and the water there is thinned out
   (-11 % in one step). Following a step of the base does not have it either, because no kick leads back up. The flow and
   the kick each have their own line for `crossed_land`. A 3-D run uses the `split` composition (`uniform` via `kick_beside_ice`, or `hastings1970` via `kick_after` / `split_kicks`), so flow and kick can always be
   told apart; icebergs are refused together with diffusion.
6. **The `A_z` kick** is taken out of the step function on such a mesh (`hand_over_kick`, as for the column step) and
   made after `keep_below` by `_apply_split_az_kick(..., tops=, bed=bed_rule)`, or by the column driver when a column step runs.
   Draw keys are the same. Made before, a kick would be reflected in the column of an element that the wall takes the
   particle out of.
7. **End line:** `_ice_shelf_end_line` from the counts of this call; they are not in the restart file. A refused kick counts as
   a step at the face.

## Modules, wind, waves

- `ColumnPlan.tops` (from `PreflightContext.under_ice`) makes the column and `post_step` drivers with one more array,
  `tops`, read in place of `z_top`; the outcome of the surface holds only where `tops <= z_top`. Without it the source
  of the drivers is unchanged. `tops` and `stretch` (moving layers) exclude each other. `PostStep` drops a proposal of
  `SURFACED` or `GROUNDED` below the ice, and `InitStep` makes a particle that a module releases as `SURFACED` there
  `ALIVE` on the base (not an iceberg).
- `kernels_under_ice()` of a module replaces `kernels()` in `engine/preflight.py:_under_ice`; only `dvm` has it. The
  input `under_ice` is `covered` as 0/1 ([module_api.md](module_api.md)).
- `VelocityTerms.covered`: these particles are left out of every velocity added from a stream, but not of a source that samples itself (`HarmonicSource`, [module_tides.md](module_tides.md)). `VelocityTerms.below_ice` is asked
  only where a term failed at a stage: below the ice the term is 0 and the particle goes on. A stage of a step that
  began in the open sea takes a value that the file has there.
- `sample_passive(..., covered=)`: fields without a depth (`(N,)` records, every stream on a grid of its own) become 0
  with `ok` = 1. A wave period of 0 therefore counts in `buoyancy_n_no_waves`.

## Checks before a run

`side_checks.refuse_run` refuses a mesh with one of the two level variables. `side_checks.refuse_under_ice(config, mesh,
ds, probed, resolved)` is called later by the run and `kelp info`, with the opened dataset: it collects `w_interp`,
`sample_interp` (when a sampled variable has a depth: `sample_vars`, `statistics.variables`, `resolved.primary_scalars`),
currents on elements and `uv_interp` into one text. `probed` is the layout of the currents from the reader's
`probe_uv_layout`. `engine/preflight.py:_refuse_far_samples` says the same of the fields of streams with a depth, whose
dimensions are known only there. All of them pass icebergs alone. `readers/fesom2.py:_warn_of_unknown_ice` looks once,
at the first 3-D record, for the zeros of ice that the mesh file does not name. `ice_shelf_line` prints the line `Ice shelves:`,
`seedcheck.check_seeds(ceiling=)` counts the seeds in the ice. `statistics/velocity.py:FlowSampler.velocity` gives NaN
above the top of an element. The older `numerics.vertical_uv.refuse_elem_cavities` still guards the element table of
depth-linear currents for direct callers.

## Traps

- A node takes the highest level of its elements. Under a strip of ice one element wide every `ulevels_nod2D` is 1, so
  the reader sets `node_first_layer` (then 0 everywhere) also when only `ulevels` is above 1: ask `> 0`, not the key.
- `keep_below` reads `bed.end_elem` for both `local` and `walk` (only `-1` slots, such as particles moved by another rule, are searched again). The start and the place along the wall are searched only for particles that end in the ice.
- `along_the_ice` wraps the longitude only outside [-180, 180): wrapping every value changes the last bits.
- `modules/biofouling.py` compares with the first level of the mesh, not with `z_top` of the column, to tell a sphere
  that is held.

Tests: `tests/test_ceiling_mesh.py` (data, reader, refusals), `test_ceiling_step.py` and `test_ceiling_wall.py` (the rule),
`test_ceiling_mixing.py`, `test_ceiling_modules.py`, `test_ceiling_runs.py`; the meshes come from
`tests/_cavity_case.py`.
