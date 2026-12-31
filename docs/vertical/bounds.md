# KELP vertical motion: the sea bed, the surface, and the order of calls

> **Covers:** how a 3-D run holds particles inside the water column — at the sea surface, at the sea bed (a wall at steps of the bed), on sigma layers, and on meshes with velocities on the cell sides — and what is called when in a 3-D step.
> **Index of the guide:** [vertical.md](../vertical.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/engine/bed.py:BedRule`, `src/kelp/numerics/bed.py:bed_of`, `src/kelp/numerics/bed.py:beds_at`, `src/kelp/numerics/side_velocity.py:_along_the_closed_side`, `src/kelp/numerics/vertical.py:clamp_depth`, `src/kelp/numerics/vertical_sigma.py:clamp_depth_sigma`, `src/kelp/tracking.py:_bed_end_line`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

## 4. The surface and the sea bed

After the vertical displacement has been applied, a particle's depth is held
inside the water column: not above the sea surface (`z_levels[0]`, typically
`0` m), and not below the sea bed. Without a physics module this is all that
happens at the bed and at the surface: the particle stays `ALIVE` and keeps
moving. Statuses for contact with the bed or the surface exist only as boundary
outcomes of a module. Dead particles pass through unchanged.

In every 3-D run on z-levels — on node and element meshes (FESOM2, FESOM 1.4,
HEALPix) and on meshes with velocities on the cell sides (NEMO `cgrid`, MITgcm,
Oceananigans, MOM6, ICON-O, `lonlat_centre`, and ROMS layers) — **a step of the
bed is a wall**. There is no configuration key; the rule applies to every 3-D
run on these meshes. 2-D runs and sigma-layer runs (FESOM-C, FVCOM) do not use
it.

### Where the bed of a cell comes from

| Mesh | Cell that holds the particle | Bed of the cell |
|---|---|---|
| FESOM2 | containing element | `zbar_e_bottom` or `nlevels` from the mesh diagnostic (capped at the lower interface of the element's last wet layer); without either, the shallowest of the element's nodes |
| FESOM 1.4 | containing element | shallowest of the element's nodes |
| HEALPix (`dual`) | pixel (`mesh.metadata["node_is_cell"]`) | pixel's own depth (`mesh.depth`) |
| Cell sides (NEMO `cgrid`, MITgcm, Oceananigans, MOM6, ICON-O, `lonlat_centre`, ROMS layers) | containing wet cell | counted in layers for walls (a side is closed where the neighbouring cell lacks the particle's layer); bed at `floor - 1 mm` (`BED_GAP`) |
| Sigma (FESOM-C, FVCOM) | live end-of-step column | `H_p - z0b_min`, where `H_p = max(depth + eta, Dmin)` (`clamp_depth_sigma`) |

### Node, element, and HEALPix meshes

The rule (`src/kelp/engine/bed.py:BedRule.keep`, `src/kelp/numerics/bed.py`)
compares the start and end of each step after the flow moves the particle.

| The particle | What the run does |
|---|---|
| lies above the bed of its cell | Nothing happens. |
| came into another cell whose bed lies above it | The step of the bed is a wall. The particle keeps its depth (at most the bed of its start cell) and the part of its way parallel to the wall, counted from the start of the step. If that way leads into a second closed cell, the part along the wall of that one is tried; if that is closed too (a corner), off the mesh, or over land, it stays where the step began. On HEALPix the wall is the line half way between the centres of the two pixels. |
| sank below the bed within its own cell or over flat ground, or was released below the bed | Placed on the bed of its cell. On elements, "on the bed" is the last floating-point number above the bed (`nextafter`), because exactly at a level the layer below is read; on HEALPix pixels it is the pixel's own depth. No tolerance and no length to set. |
| lies on an edge or a node shared by cells with different beds | The deepest bed of those cells counts. |
| meets land along its step before reaching the wall | Placed on the bed and left to the coast rules. |
| is kicked below the bed of the end cell by a horizontal random walk (`numerics.diffusion`) | The kick is refused as a whole; the particle keeps its place and depth from the flow. |
| receives a vertical mixing kick (`numerics.diffusion.az_enabled`) | Reflects specularly between the surface (or ice-shelf base) and the bed of its cell. |
| interacts with a physics module (`buoyancy`, `sediment`, `dvm`, `biofouling`, `regulated_sinking`, `oil`) | Settling, holding on the bed (`z_bot`, `on_bed`), and lift-off use the bed of the particle's cell. |

No status changes: particles stay `ALIVE`. The depth criterion of beaching
([beaching.md](../beaching.md) §2), iceberg grounding
([iceberg/physics.md](../iceberg/physics.md) §2.7), and sea-ice depth gates
([sea_ice/cgrid.md](../sea_ice/cgrid.md)) keep the nearest node's depth on
purpose. `kelp info`, the `Seeds:` line of a run, and `FlowSampler.bed_depth`
use the bed of the cell that holds each point.

*Why a wall:* the bed of a z-level mesh is a staircase. A particle carried
against a step of the bed cannot pass through the face in the ocean model.
Lifting it onto the shallower cell moves it upward by up to hundreds of metres
in one step, while leaving it unstopped carries it below the bed of its cell
into rock and gathers particles on the bed.

### Meshes with velocities on the cell sides (C-grids)

On C-grids (`src/kelp/numerics/side_velocity.py:_along_the_closed_side`), the
wall is counted in **layers**, not in metres: a side is closed where the cell
behind it lacks the layer of the particle. The ocean model has no flow through
a closed side, so the current alone rarely carries a particle over it; an added
push (windage, Stokes drift, a physics module, or a long time step) can.

- **Meeting a closed side:** when a step ends in a wet cell without the
  particle's layer, the particle keeps its layer (not below the start cell's
  floor) and the part of its way along the closed side; in a corner, off the
  mesh, or over land it goes back to where the step began.
- **Partial bottom cells:** two cells with the same number of layers have no
  wall between them, as in the model. The particle keeps its fractional place
  within the layer, so its depth in metres can jump by the difference of the
  two thicknesses. That differs from FESOM2, where every shallower bed is a
  wall. On layers that follow the bottom (`roms`), every wet cell has the same
  layers, so there is no wall at the bed.
- **Sinking below the floor:** a particle that starts a step in water and sinks
  below the floor of its own cell is placed on the bed (`floor - 1 mm`,
  `BED_GAP`, `into_column`), also in a run without a physics module.
- **Seeds below the floor:** a seed placed below the floor of its cell stays
  below it (`ALIVE`, zero velocity) unless a physics module or a diffusion kick
  moves it to the bed.
- **Shared edges:** a particle lying on the edge between two cells (including on
  a turned grid) is read from the deeper cell.

### Sigma layers and ice shelves

For sigma meshes (FESOM-C, FVCOM), `clamp_depth_sigma`
(`src/kelp/numerics/vertical_sigma.py:clamp_depth_sigma`) clamps against the
**live** column. The surface boundary is fixed at `z = 0`; the bottom boundary
is the local thickness `H = max(depth + eta, Dmin)` minus `z0b_min`, which keeps
the particle strictly above the bed. Because `H` carries the free-surface
elevation, the sigma clamp follows a moving sea surface and a drying/wetting
column from one snapshot to the next, in the particle's end-of-step column `H_p`
(`H_particle=`, [w.md](w.md) §3).

On a FESOM2 mesh with ice-shelf cavities, the water below a shelf begins at the
base of the ice. A rule of its own runs after the bed rule and keeps particles
below the ice ([ice_shelves.md](ice_shelves.md) §6).

### What the run prints

On z-level node, element, and HEALPix meshes, a run in which at least one
particle met a step of the bed or came onto the bed prints one line at the end
(`src/kelp/tracking.py:_bed_end_line`; parts that are 0 are omitted; a resumed
leg ends with `in this call`):

```text
    bed: 119 particles met a step of the bed (21353 steps, 0 of them held back), 341 came onto the bed (5120 steps)
```

"Held back" counts steps where the particle went back to where the step began.
Many held steps indicate that `numerics.dt` is long against the mesh cells, or
that particles sit in corners of the bed.

### Limits

- **Corners of the bed** can hold a particle as long as the current points into
  them. In 14-day runs of 5000 particles released within 50 m of the bed on real
  output, 1 (HEALPix) and 5 (FESOM 1.4) rested for more than a day at the end;
  none of 42,000 on FESOM2.
- **Only the two ends of a step are compared:** a step longer than a cell can
  jump a ridge.
- **Inner stages of `rk2` and `rk4`** read their middle stages where they fall,
  including behind a wall where the water has zero speed. Near a wall a particle
  loses about half the share of a cell by which its step would cross the wall
  (measured on a straight slope: under 2 % at 0.1 m/s; 10 % where a step covers
  0.23 of a cell). Euler and depth-linear horizontal velocities
  (`mode.uv_vertical: linear`) lose nothing. A shorter `numerics.dt` reduces the
  loss.
- **Cell sides with an added push:** when wind, waves, or a module pushes a
  particle against a closed side, later stages of `rk2` and `rk4` also read zero
  ocean speed from the rock behind the side.
- **Backward runs** (`mode.time_dir: -1`) follow the same rules and are not the
  exact reverse of a forward run where a particle met a wall.
- **FESOM2 files without `zbar_e_bottom` and without `nlevels`:** the bed falls
  back to the shallowest node of the element, which can lie deeper than the
  element itself, placing the wall too low; use `fesom.mesh.diag.nc`.
- **FESOM 1.4 shaved cells:** FESOM 1.4 can hold water in shaved bottom cells
  below the shallowest node (Wang et al., 2014,
  https://doi.org/10.5194/gmd-7-663-2014); KELP closes that space.

In 14-day tests on real global FESOM2, AWI-CM-1-1-LR (FESOM 1.4), and HEALPix
output, no particle was lifted by more than 100 m within an hour and 0 to
0.03 % of records lay below the cell bed; the full measured table and C-grid
checks stand in [validation_and_performance.md](../validation_and_performance.md) §3.

## 5. What is called when

For a 3-D step the integrator detects three-dimensionality automatically (the
velocity field carries a `W` and the horizontal velocity is layered) and runs the
vertical pipeline around the horizontal update. Every stage dispatches on
`mesh.vertical_coord`, so the same call sequence serves both coordinate systems
of node and element meshes (on C-grids `side_step_3d` does all of it in the
layers of the cell):

1. **Find the layer** — `find_layers` (z-level) or `find_layers_sigma` (sigma),
   giving each particle its mid-layer index.
2. **Interpolate `W`** — `interp_w_spatial` (z-level) or `interp_w_sigma_spatial`
   (sigma), with the horizontal method taken from `numerics.w_interp`.
3. **Advance the depth** — `z += W·dt`, on sigma meshes `s = z / H_p` with
   `ds/dt = W / H_p` and then `z = s · H_p` ([w.md](w.md) §3; see
   `time_integration.md`).
4. **Hold at the surface and the bed** — order in a step: flow; wall and bed
   (`BedRule.keep` on z-level node, element, and HEALPix meshes, §4;
   `clamp_depth_sigma` on sigma meshes; `_along_the_closed_side` and
   `into_column` inside `side_step_3d` on C-grid cell sides); ice-shelf rule
   (only on a FESOM2 mesh with ice-shelf cavities, [ice_shelves.md](ice_shelves.md) §6.4);
   horizontal random kick (refused below the cell bed or in ice); vertical `A_z`
   kick (reflecting at the cell bed, or handed over to the column step); coast;
   physics modules (`architecture.md` §2).

A depth-linear horizontal velocity ([uv_in_depth.md](uv_in_depth.md) §2.1) skips
step 1 for `u`/`v`: each stage hands its depth (on a sigma mesh its sigma
fraction) to the interpolator instead, and no stage looks a layer up for `u`/`v`
(`W` brackets the depth itself either way).

On z-level meshes some combinations run **fused** 3-D kernels, which do the
whole flow step in one compiled pass (followed by `BedRule.keep`): Euler with
element-layout `leastsq` u/v and `w_interp` `nearest`/`leastsq`, and RK2 with
node-layout `barycentric` u/v and `w_interp` `nearest`/`barycentric`. Everything
else, sigma meshes and velocities on the cell sides included, takes the unfused
path. The difference is speed only, the results are the same bit for bit
(`tests/test_fused_3d_bary.py`); which run takes which path stands in
`time_integration.md` §6.
