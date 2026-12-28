# KELP vertical motion: coordinate systems and layers

> **Covers:** the vertical coordinate systems (fixed z-levels, sigma, layers of a C-grid) and finding which vertical layer a particle sits in.
> **Index of the guide:** [vertical.md](../vertical.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/numerics/vertical.py:find_layer`, `src/kelp/numerics/vertical.py:find_layers`, `src/kelp/numerics/vertical_sigma.py:column_depth`, `src/kelp/numerics/vertical_sigma.py:sigma_interfaces_to_z`, `src/kelp/numerics/vertical_sigma.py:find_layer_sigma`, `src/kelp/numerics/vertical_sigma.py:find_layers_sigma`, `src/kelp/numerics/sigma_nodes.py:columns_at`, `src/kelp/numerics/sigma_nodes.py:nominal`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

## 1. Vertical coordinate systems

The ocean models KELP tracks in store their fields on vertical layers, but
they describe those layers differently. The mesh records which
description applies in `mesh.vertical_coord`, and the integrators dispatch on
that string to choose the right backend.

**z-level (`vertical_coord == "zlevel"`).** Here the vertical layers have
**fixed physical depths** that are the same everywhere in the domain. The
interface depths are stored directly in `mesh.sigma` as metres
(positive-down), for example `[0, 10, 20, 50, ...]`. The local bottom is a
separate per-node depth in `mesh.depth`, so two columns can use different numbers
of the shared levels but the level depths themselves never move. This is the
arrangement of FESOM2, FESOM 1.4, HEALPix, `lonlat_centre` and the C-grids with z-levels. One exception: in 3-D NEMO, Oceananigans, MOM6 and MITgcm runs whose layers move with the sea surface, every column stretches its levels by a
factor of its own, and the depth counts from the moving surface
([nemo/moving_layers.md](../nemo/moving_layers.md)).

**layers that follow the bottom on a C-grid (`vertical_coord == "terrain"`).** In 3-D ROMS and CROCO runs every cell has the depths of
its own interfaces, and the layers move with the sea surface: [roms/layers.md](../roms/layers.md). `mesh.sigma` then holds nominal
depths only. The step on the cell sides finds the layer of a particle itself; §2 does not apply to it.

**sigma (`vertical_coord == "sigma"`).** Here the layers are
**terrain-following**: each water column is split into the same number of layers,
but their physical depths stretch and shrink with the local water depth and the
moving free surface. `mesh.sigma` holds no metres but the
dimensionless sigma values of the interfaces (`1` at the
surface descending to `0` at the bottom). The physical depth of an interface in a
given column is recovered on the fly from the column thickness. With node depth
`d`, free-surface elevation (sea-surface height) `\eta`, and a minimum thickness
`D_\mathrm{min}` that guards against degenerate near-dry columns,

$$ H = \max(d + \eta,\; D_\mathrm{min}) $$

is the local column thickness, and an interface at sigma value `\sigma` sits at
physical depth

$$ z = (1 - \sigma)\, H. $$

So `\sigma = 1` maps to `z = 0` (surface) and `\sigma = 0` maps to `z = H`
(bottom). These two relations are the whole sigma geometry; they are implemented
as `column_depth` (`src/kelp/numerics/vertical_sigma.py:column_depth`) and
`sigma_interfaces_to_z` (`src/kelp/numerics/vertical_sigma.py:sigma_interfaces_to_z`).
This is the arrangement used by FESOM-C and FVCOM. The key consequence is
that a sigma column's geometry depends on `\eta`, which changes every snapshot —
so layer finding and clamping in the sigma backend always take the live
free-surface elevation, whereas the z-level backend needs only the fixed levels
and the per-node bottom.

With z-levels and sigma on nodes or elements the vertical velocity field `W` is **node-based and stored at the
`K` interfaces**: `VelocityField.w` has shape `(K, N)` for `K` interfaces and `N`
nodes (it is `None` in 2-D runs; on a C-grid it belongs to the cells). The particle's depth, by contrast, is always a
depth in metres regardless of which coordinate system the mesh uses —
the sigma transform is applied locally, inside the vertical kernels, and never
leaks into the particle state.

Where the sigma levels differ from node to node (FVCOM), `mesh.sigma_nodes`
holds the `(K, N)` table of every node (`1` at the surface, `0` at the bed),
and `mesh.sigma` is a nominal table of `n = K - 1` equal layers (`1 - k / n`).
Between the nodes the levels are blended inside the containing triangle, and
the vertical kernels receive the nominal depth `H · s / n`, with `s` the
particle's continuous layer number (`src/kelp/numerics/sigma_nodes.py`).


## 2. Finding the layer

Before `u` and `v` of a layer can be read, the model needs to know which pair of interfaces a
particle's depth sits between — its **mid-layer** index. With `K` interfaces
there are `K-1` mid-layers; mid-layer `k` spans the depth range from interface
`k` down to interface `k+1`.

For z-levels this is a direct bracket search against the fixed level depths.
`find_layer` (`src/kelp/numerics/vertical.py:find_layer`) returns the index
`k` such that `z_levels[k] <= z < z_levels[k+1]`, clamping a particle at or above
the surface to layer `0` and a particle at or below the local bottom to the
deepest valid layer. The deepest valid layer is itself capped by the per-node
bottom depth, so a particle never lands in a layer that lies entirely below the
sea floor at its location. `find_layers`
(`src/kelp/numerics/vertical.py:find_layers`) is the vectorised wrapper that
does this for every alive particle at once (dead particles get layer `0`).

For sigma the same idea applies, but the interface depths must first be
reconstructed for the particle's own water column from the live geometry of §1.
`find_layer_sigma` (`src/kelp/numerics/vertical_sigma.py:find_layer_sigma`)
computes each interface depth inline as `(1 - sigma_lev[k]) * H` and then
brackets the particle against those, with the same surface/bottom clamping.
`find_layers_sigma` (`src/kelp/numerics/vertical_sigma.py:find_layers_sigma`)
is the vectorised wrapper; because the column thickness `H = max(depth + eta,
Dmin)` depends on the free surface, it is given the per-node bottom depth and the
current `\eta` field as well. The integrators pass the particle's own column
`H_p` (`H_particle=`, interpolated at the particle like W, [w.md](w.md) §3) instead of the
nearest node's; direct callers without it get the nearest node's column.
