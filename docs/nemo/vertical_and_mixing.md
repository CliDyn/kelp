# NEMO: vertical coordinate, 3-D mixing, and sampling

> **Covers:** 3-D z-levels and partial bottom cells (`shrunk`/`porous`), continuity W, z\*/vvl handling, 3-D horizontal and vertical (`A_z`) mixing on C-grids, and scalar sampling along tracks.
> **Index of the guide:** [nemo.md](../nemo.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/numerics/side_velocity.py:interp_side_velocity_3d`, `src/kelp/numerics/side_velocity.py:side_step_3d`, `src/kelp/numerics/side_velocity.py:apply_side_kicks`, `src/kelp/numerics/side_velocity.py:into_column`, `src/kelp/numerics/side_velocity.py:sample_side_cells`, `src/kelp/readers/_sides.py:az_at_interfaces`, `src/kelp/side_checks.py:kick_length_warning`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

## 4. Vertical (3-D, `mode.Fdrift3D: true`)

- **Levels.** z-coordinates (`VertCoord` zco/zps). Layer interfaces are the
  cumulative `e3t_1d`; the depth is positive down, in metres.
- **Fractional level coordinate.** The step runs in `s = k + zeta` (level and
  the fraction within the containing cell). A particle crossing a side face keeps
  `s`, and its depth in metres is measured again in the new cell, so a crossing
  into a thinner partial bottom cell at the same level lands inside that cell,
  above its floor. A face that is closed at the particle's level (a neighbour
  with fewer levels) carries no flow, but a large step can overshoot it, as a
  step can overshoot a coast in 2-D, and end below that column's floor; the
  particle then stays there, ALIVE, with zero velocity (in a synthetic rough
  field at about 1 m/s: 2 of 600 particles with RK4 and dt 3600 s, none with
  dt 900 s). Such particles are found with the post-hoc filter of [nemo.md](../nemo.md) §1. Metres are
  a diagnostic of `s` and jump at a face between cells of different bottom
  thickness. Seeds are converted metres to `s` with the start cell.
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
  `u e2u e3u`, `v e1v e3v` (integrated up from 0 at the floor); it equals the
  model's W to float32 rounding on ORCA05. A `grid_W` file is never read (`ncinput_w` is
  refused); the data-gated tests open it themselves to compare. W is linear in the
  fractional level inside a cell. The output `vel_w` is the physical dz/dt in m/s
  (the level rate times the start cell's thickness).
- **Surface.** `s` is clamped at 0 (the continuity W leaves a small surface
  residual, as the model's free surface does); never at the bottom.
- **z\*/vvl output.** If `e3t` in grid_T differs from `e3t_0` the reader warns
  with the deviation and uses the fixed `e3*_0` geometry: the field stays
  exactly non-divergent, transports are off by about eta/H. eORCA025 is such
  a case (up to 3 % in the Arctic).

## 4b. Mixing in 3-D

Horizontal and vertical turbulent mixing run on the 3-D C-grid path (both
`mesh.nemo_grid: cgrid` and `mesh.type: mitgcm`, with `var_az` supported on
NEMO `cgrid` and constant `az_const` on both):

- **Allowed diffusion settings.** Horizontal mixing uses `diffusion.scheme:
  uniform` with equal zonal and meridional diffusivity (`kh_zonal ==
  kh_meridional`; unequal values are refused in 3-D, and `em`/`m1` are refused
  in both 2-D and 3-D). Vertical mixing (`diffusion.az_enabled: true`) uses
  either a constant diffusivity (`diffusion.az_const`) or a time-varying 3-D
  model field (`diffusion.var_az`) with the Metropolis-adjusted Langevin kick
  ([diffusion.md](../diffusion.md) §7, default sub-step limit `az_dt_sub_max = 300 s` with
  `var_az`). Enabling diffusion with `Kh = 0` and vertical mixing off changes
  nothing.
- **Wet domain and seeds below the floor.** In any 3-D run with an active kick
  (`Kh > 0` or vertical mixing enabled), each wet cell's vertical domain is
  `[z_top, bed]`, where `bed = floor - 1e-3 m` (`BED_GAP`, clamped not above the
  surface). Before the kicks act at the end of a step, every wet alive particle
  is projected into `[z_top, bed]` (`into_column`). A particle seeded below the
  floor of a wet cell therefore moves to the bed at the end of its first step
  and drifts with the bottom layer thereafter, whereas a particle seeded in a
  dry land cell stays at rest without a physics module.
- **Horizontal kick and rejection.** The horizontal kick displaces each wet
  particle along a great circle using isotropic `Kh = kh_zonal = kh_meridional`
  while keeping its depth `z` in metres, then searches the mesh at the end
  point. If the end point lies in a dry cell, leaves the mesh from a cell beside
  a closed side at the border of the raster (`core/side_grid.py:coast_cells`),
  or has depth exceeding the end cell's bed (`z > end.bed`), the horizontal kick
  is rejected: the particle keeps its projected end-of-flow position and cell,
  and any vertical kick acts in that column. If the end point leaves the mesh
  over an open edge, the particle reverts to its step-start position and ends
  `OUTSIDE` (`OUT_OF_BOUNDS`). Because only
  the end point is tested, a single kick longer than one cell width can cross a
  wall one cell wide. When three standard deviations of one kick exceed the
  shortest geometric side of the wet cells (`3 sqrt(2 Kh |dt|) > shortest`,
  ignoring pole-touching edges shorter than 1 m), `run_tracking` emits a
  `RuntimeWarning` once and `kelp info` prints a warning: `"the horizontal
  kick: three standard deviations of one kick (3 sqrt(2 Kh dt) = <length> m)
  exceed the shortest side of the wet cells (<shortest> m); only the end point
  of a kick is tested, so a kick may pass a wall one cell wide; numerics.dt <=
  <d> s satisfies the bound"`. When `numerics.dt` cannot be determined, `kelp
  info` prints `"Horizontal kick:   its length is not compared with the cells
  (needs numerics.dt)"`.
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
  inside a partial bottom cell equals the linear blend of the two records.
- **Surfaced particles.** A particle held at the sea surface by a buoyancy
  module (`z = z_top`) receives the horizontal kick at `z = z_top` (rejected if
  it ends in a dry cell) and skips the vertical `A_z` kick.
- **Partial-cell depth convention.** 3-D diffusion requires `mesh.nemo_partial_cells:
  shrunk` (the default) and is refused with `porous` ([refusals.md](refusals.md) §6), because stretching a
  partial cell over its full reference layer makes `A_z` in m^2/s inconsistent
  with the cell's depth.

## 5. Sampling

`mode.sample_vars` returns the **T-cell value** of the containing cell and
layer (2-D: the surface layer), NaN outside, on land and for dead particles.
In 3-D the layer is that of the fractional level `s` in the containing cell
(§4), and a particle at or below its column's floor is on land and samples NaN,
like its zero velocity: below the partial bottom cell's own thickness
(`shrunk`; the reference layer with `porous`) or below the last interface.
There is no interpolation between cells. U/V/W/F-point variables are refused.
Names are exact (`thetao`, `thetao_con`, `so`, `so_abs`, `votemper`, ...).
For the derived density of `statistics.derived`, `data.ts_convention` says what
they are, set from the run's namelist (`nameos`): `teos10` for `ln_teos10`
(Conservative Temperature, Absolute Salinity), the default `eos80` for
`ln_eos80` (potential temperature, practical salinity; [configuration/data.md](../configuration/data.md) §5).
