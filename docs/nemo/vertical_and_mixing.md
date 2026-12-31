# NEMO: vertical coordinate, 3-D mixing, and sampling

> **Covers:** 3-D z-levels and partial bottom cells (`shrunk`/`porous`), continuity W, 3-D horizontal and vertical (`A_z`) mixing on C-grids, and scalar sampling along tracks.
> **Does not cover:** layers that move with the sea surface (z\*/vvl output; [moving_layers.md](moving_layers.md) §4a). This page describes layers at rest and names what changes.
> **Index of the guide:** [nemo.md](../nemo.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/numerics/side_velocity.py:interp_side_velocity_3d`, `src/kelp/numerics/side_velocity.py:side_step_3d`, `src/kelp/numerics/side_velocity.py:apply_side_kicks`, `src/kelp/numerics/side_velocity.py:into_column`, `src/kelp/numerics/side_velocity.py:sample_side_cells`, `src/kelp/readers/_sides.py:az_at_interfaces`, `src/kelp/engine/coast.py:stopped_on_the_way`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

## 4. Vertical (3-D, `mode.Fdrift3D: true`)

- **Levels.** z-coordinates (`VertCoord` zco/zps). Layer interfaces are the
  cumulative `e3t_1d`; the depth is positive down, in metres. If `e3t` of the
  `grid_T` files changes in time, all layers of a column are stretched by one
  factor and the depth counts from the moving surface
  ([moving_layers.md](moving_layers.md)).
- **Fractional level coordinate.** The step runs in `s = k + zeta` (level and
  the fraction within the containing cell). A particle crossing a side face keeps
  `s`, and its depth in metres is measured again in the new cell, so a crossing
  into a thinner partial bottom cell at the same level lands inside that cell,
  above its floor. A face that is closed at the particle's level (a neighbour
  with fewer levels) carries no flow and acts as a wall
  ([vertical/bounds.md](../vertical/bounds.md) §4): a step that overshoots it
  keeps its layer and goes along the closed side (or back to the start in a
  corner), and a particle that starts in water and sinks below its cell's floor
  is placed on the bed (`floor - 1 mm`), also without a module. Only seeds
  placed below the floor stay there, ALIVE, with zero velocity (counted at the
  end of the run, [nemo.md](../nemo.md) §1). Metres are
  a diagnostic of `s` and jump at a face between cells of different bottom
  thickness (two cells with the same number of layers have no wall between
  them). Seeds are converted metres to `s` with the start cell.
- **Partial cells (zps).** The bottom cell has the thickness `e3t_0` there;
  faces use `e3u_0`/`e3v_0` (checked against the zps min rule, else refused).
  The deepest level may be thicker than its reference layer (in ORCA05 up to twice,
  500 m for 250 m, in columns deeper than 5750 m); its water belongs to that level
  down to its own floor.
  `mesh.nemo_partial_cells` chooses the depth in metres of the fractional level in
  a partial cell: `shrunk` (NEMO <= 4.2, default; the cell spans
  `[top, top + e3t_0]`) or `porous` (NEMO 5; the full reference layer), written
  to 3-D trajectory outputs as the attribute `partial_cells`. Only metres
  differ; fluxes, W, lon and lat are identical. `porous` is tested synthetically
  only.
- **W.** Computed by the reader from continuity of the partial-cell fluxes
  `u e2u e3u`, `v e1v e3v` (integrated up from 0 at the floor), or 0 with `mode.w_source: zero`; it equals the
  model's W to float32 rounding on ORCA05. W is never read from a `grid_W` file (`ncinput_w` and `mode.w_source: file`
  are refused; for `var_az` such a file goes into `ncinput_scalars`, §4b); the data-gated tests open it themselves to compare. W is linear in the
  fractional level inside a cell. The output `vel_w` is the level rate times the
  start cell's thickness, in m/s: dz/dt where the layers are at rest, the flow
  through the layers where they move.
- **u and v inside a layer.** They are constant in a layer by default; `mode.uv_vertical: linear` draws straight lines
  between the centres of the layers ([vertical/uv_in_depth.md](../vertical/uv_in_depth.md) §2.1, with the choice between the two).
- **Surface and floor.** `s` is clamped at 0. At the bottom, a particle that
  starts a step in water and sinks below its cell's floor is placed 1 mm above
  the floor (`BED_GAP`, [vertical/bounds.md](../vertical/bounds.md) §4); seeds
  placed below the floor stay there unless a module or kick moves them. With
  layers at rest the continuity W leaves the motion of the free surface as a
  small flow through the surface; with moving layers it is exactly 0 there.

## 4b. Mixing in 3-D

Horizontal and vertical turbulent mixing run in 3-D on every mesh with velocities on the
cell sides ([cgrid_modules.md](../cgrid_modules.md)); on NEMO with `mesh.nemo_grid: cgrid`.
The vertical diffusivity is a constant (`az_const`) or a field of the model (`var_az`):

- **Allowed diffusion settings.** Horizontal mixing uses `diffusion.scheme:
  uniform` with equal zonal and meridional diffusivity (`kh_zonal ==
  kh_meridional`), or `diffusion.scheme: hastings1970` with a cell-centre
  field `var_kh` (from `data.ncinput` or `data.ncinput_scalars`, one value per
  column or per layer; or equal `kh_zonal` and `kh_meridional`,
  [diffusion/varying_in_3d.md](../diffusion/varying_in_3d.md)). Unequal values
  are refused in 3-D, and `em`/`m1` are refused in both 2-D and 3-D. Vertical
  mixing (`diffusion.az_enabled: true`) uses
  either a constant diffusivity (`diffusion.az_const`) or a time-varying 3-D
  model field (`diffusion.var_az`) with the Metropolis-adjusted Langevin kick
  ([diffusion.md](../diffusion.md) §7, default sub-step limit `az_dt_sub_max = 300 s` with
  `var_az`). Enabling diffusion with `Kh = 0` and vertical mixing off changes
  nothing.
- **Wet domain and seeds below the floor.** In any 3-D run with an active kick
  (`Kh > 0` or vertical mixing enabled), each wet cell's vertical domain is
  `[z_top, bed]`, where `bed = floor - 1e-3 m` (`BED_GAP`, clamped not above the
  surface; with moving layers the floor is that at the end of the step;
  [vertical/bounds.md](../vertical/bounds.md) §4). Before the kicks act at the end of a step, every wet alive particle
  is projected into `[z_top, bed]` (`into_column`). A particle seeded below the
  floor of a wet cell therefore moves to the bed at the end of its first step
  and drifts with the bottom layer thereafter, whereas a particle seeded in a
  dry land cell ends `OUTSIDE` in its first step.
- **Horizontal kick and rejection.** The horizontal kick displaces each wet
  particle along a great circle using isotropic `Kh = kh_zonal = kh_meridional`
  while keeping its depth `z` in metres, then checks both the end cell and the
  straight line of the kick against the coast (`stopped_on_the_way`,
  [beaching.md](../beaching.md) section 7). If the kick ends in a dry cell,
  crosses land (including leaving the mesh over a closed side at the border of
  the raster) without a short way round through water, or has depth exceeding
  the end cell's bed (`z > end.bed`), the horizontal kick is rejected: the
  particle keeps its projected end-of-flow position and cell, and any vertical
  kick acts in that column. Because the coast test is symmetric between start
  and end, rejecting kicks across land keeps a well-mixed cloud uniform. Under
  `uniform`, a kick that leaves the mesh over an open edge reverts to the
  step-start position and ends `OUTSIDE` (`OUT_OF_BOUNDS`); under
  `hastings1970`, a kick across an open edge is also rejected (and accepted
  kicks follow the Hastings, 1970 probability,
  [diffusion/varying_in_3d.md](../diffusion/varying_in_3d.md)). Still keep
  `numerics.dt` short against the scales of the flow and of the coast.
- **Vertical diffusivity `var_az` on W points.** On `mesh.nemo_grid: cgrid`,
  `diffusion.var_az` reads a 3-D diffusivity field at the layer interfaces (W
  points such as `votkeavt`, `avt`, or `difvho`), either from `data.ncinput` or
  from a `grid_W` file named in `data.ncinput_scalars` ([inputs_and_layouts.md](inputs_and_layouts.md) §3). Before any output
  is created (in `kelp run`, `kelp info`, and `FlowSampler`),
  `readers.check_az_source` and `NemoReader.check_var_az` verify that the
  variable exists, sits on the W axis (`K` rows at layer tops or `K + 1` rows
  at all interfaces, with depths within 10 % of the layer thickness of `zw`, or
  `nemo_point == "W"` when no depth coordinate is present), and has finite
  values at every wet interface above the sea floor in every starting record of
  the run. Negative values above the floor are clipped to zero; values at or
  below the floor are not read. In a time-interpolated run, only the starting
  record of each realization is checked before output; a missing value in a
  later record (including the second record read on the first step) stops the
  run when that record is read.
- **Partial cells and bottom cells thicker than their layer.** At each wet
  column's sea floor, `A_z` is zero. Inside the lowest wet layer, `A_z` varies
  linearly from the model's value at the top of that layer to zero at the
  cell's actual floor `floor` (whether the bottom cell is a shrunk partial cell
  or extends deeper than its reference layer). Where any wet cell's floor lies
  at least 1 mm below the last reference interface `zw[-1]`, the `A_z` vertical
  axis appends the deepest floor depth (`SideGrid.az_columns`), and every axis
  row at or below a cell's floor stores the continuation of that linear segment
  so linear interpolation and its slope reach zero at the exact floor. Below
  the floor the stored continuation goes negative on purpose and is never read
  by any depth in `[z_top, bed]`. Between two records, `VelocityField.lerp` and
  `LazyLerpField` blend the stored arrays linearly in time, so the profile
  inside a partial bottom cell equals the linear blend of the two records. How
  the profile is stretched with moving layers: [diffusion.md](../diffusion.md) §7.
- **Surfaced particles.** A particle held at the sea surface by a buoyancy
  module (`z = z_top`) receives the horizontal kick at `z = z_top` (rejected if
  it ends in a dry cell) and skips the vertical `A_z` kick.
- **Partial-cell depth convention.** 3-D diffusion requires `mesh.nemo_partial_cells:
  shrunk` (the default) and is refused with `porous` ([refusals.md](refusals.md) §6), because stretching a
  partial cell over its full reference layer makes `A_z` in m^2/s inconsistent
  with the cell's depth.

## 5. Sampling

`mode.sample_vars` returns the value of the **T-cell** that contains the
particle: in 3-D linear in depth between the centres of the layers of this cell
(`numerics.sample_interp: nearest`: the value of the layer), in 2-D the surface
layer; NaN outside, on land and for dead particles
([field_sampling.md](../field_sampling.md) §2). In 3-D the depth is measured by
the fractional level `s` in the containing cell
(§4; with moving layers, in the layers at that instant), and a particle at or below its column's floor is on land and samples NaN,
like its zero velocity. The floor is the lower end of the partial bottom cell (`shrunk`; it can lie below the last
reference interface) or of its reference layer (`porous`).
There is no interpolation between cells. U/V/W/F-point variables are refused.
Names are exact (`thetao`, `thetao_con`, `so`, `so_abs`, `votemper`, ...).
For the derived density of `statistics.derived` and for the modules that compute a density (`buoyancy` with a law,
`biofouling`, `oil`), `data.ts_convention` says what
they are, set from the run's namelist (`nameos`): `teos10` for `ln_teos10`
(Conservative Temperature, Absolute Salinity), the default `eos80` for
`ln_eos80` (potential temperature, practical salinity; [configuration/data.md](../configuration/data.md) §5).
