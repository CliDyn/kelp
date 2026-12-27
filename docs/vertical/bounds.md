# KELP vertical motion: depth clamping and the order of calls

> **Covers:** clamping the depth to the water column, and what is called when in a 3-D step.
> **Index of the guide:** [vertical.md](../vertical.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/numerics/vertical.py:clamp_depth`, `src/kelp/numerics/vertical_sigma.py:clamp_depth_sigma`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

## 4. Depth clamping

After the vertical displacement has been applied the particle's new depth must be
held inside the water column: not above the surface, not below the bottom. This
clamp runs **after** the step has moved the depth (see `time_integration.md` for
where in the step sequence it sits), against the per-node bottom at the
particle's nearest node.

Without a physics module this is all that happens at the bed and at the surface: the
particle stays `ALIVE` and keeps moving. Statuses for contact with the bed or the surface
exist only as boundary outcomes of a module.

For z-levels, `clamp_depth` (`src/kelp/numerics/vertical.py:clamp_depth`)
clamps the depth into `[z_levels[0], node_depths[nearest_node]]` — the surface
interface (typically `0` m) at the top and the local bottom depth at the bottom.

For sigma, `clamp_depth_sigma`
(`src/kelp/numerics/vertical_sigma.py:clamp_depth_sigma`) clamps against the
**live** column. The surface boundary is fixed at `z = 0`; the bottom boundary is
the local thickness `H = max(depth + eta, Dmin)` minus a small offset `z0b_min`,
which keeps the particle strictly above the bed rather than exactly on it.
Because `H` carries the free-surface elevation, the sigma clamp follows a moving
sea surface and a drying/wetting column from one snapshot to the next. The
integrators clamp in the particle's end-of-step column `H_p` (`H_particle=`),
the same column the sigma step placed it in ([w.md](w.md) §3).

Dead particles pass through both clamps unchanged.

**C-grids** (velocities on the cell sides) use neither clamp in 3-D. The step holds a particle at the surface only; one that
the flow brings below the floor of its cell stays `ALIVE` there with zero velocity. Where a module adds a velocity or a
random kick acts, it is put on the bed of the cell, 1 mm above the floor (`src/kelp/numerics/side_velocity.py:into_column`).

**Ice shelves.** On a FESOM2 mesh with ice-shelf cavities the water below a shelf begins at the base of the ice. The clamp
above does not know it: a rule of its own runs after the step and keeps the particles below the ice
([ice_shelves.md](ice_shelves.md) §6).

## 5. What is called when

For a 3-D step the integrator detects three-dimensionality automatically (the
velocity field carries a `W` and the horizontal velocity is layered) and runs the
vertical pipeline around the horizontal update. Every stage dispatches on
`mesh.vertical_coord`, so the same call sequence serves both coordinate systems of node and element
meshes (on C-grids `side_step_3d` does all of it in the layers of the cell):

1. **Find the layer** — `find_layers` (z-level) or `find_layers_sigma` (sigma),
   giving each particle its mid-layer index.
2. **Interpolate `W`** — `interp_w_spatial` (z-level) or `interp_w_sigma_spatial`
   (sigma), with the horizontal method taken from `numerics.w_interp`.
3. **Advance the depth** — `z += W·dt`, on sigma meshes `s = z / H_p` with `ds/dt = W / H_p` and then `z = s · H_p`
   ([w.md](w.md) §3) (the integrator's vertical update; see
   `time_integration.md`).
4. **Clamp the depth** — `clamp_depth` (z-level) or `clamp_depth_sigma` (sigma).
5. **Keep below the ice** — only on a mesh with ice-shelf cavities, once at the end of the step, not at the inner stages
   ([ice_shelves.md](ice_shelves.md) §6.4). The vertical mixing comes after it there.

A depth-linear horizontal velocity ([uv_in_depth.md](uv_in_depth.md) §2.1) skips step 1 for `u`/`v`: each
stage hands its depth (on a sigma mesh its sigma fraction) to the interpolator
instead, and no stage looks a layer up for `u`/`v` (W brackets the depth itself
either way).

On z-level meshes some combinations run **fused** 3-D kernels, which do the whole step in one compiled pass: Euler with
element-layout `leastsq` u/v and `w_interp` `nearest`/`leastsq`, and RK2 with node-layout `barycentric` u/v and `w_interp`
`nearest`/`barycentric`. Everything else, sigma meshes and velocities on the cell sides included, takes the unfused path. The
difference is speed only, the results are the same bit for bit (`tests/test_fused_3d_bary.py`); which run takes which path
stands in `time_integration.md` §6.
