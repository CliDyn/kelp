# KELP vertical motion (3-D tracking)

> **Covers:** how a particle moves up and down in three-dimensional tracking — the vertical coordinate systems (fixed z-levels, sigma, layers that follow the bottom), finding which vertical layer a particle sits in, how the horizontal velocity is read in depth (per layer, or linearly in depth with `mode.uv_vertical: linear`; which of the two to choose), interpolating the vertical velocity `W`, the sea surface and the sea bed as a wall, and particles under an ice shelf.
> **Does not cover:** the horizontal combination of the `u`/`v` vertex or element values (see `velocity_interpolation.md`); how the vertical displacement `z += W·dt` is applied within a step (see `time_integration.md`); the algebraic formulas for the vertical profile and the four horizontal-combine methods (see `interpolation.md` §2–§3).
> **Code:** `src/kelp/numerics/vertical.py:interp_w_spatial`, `src/kelp/numerics/vertical_sigma.py:interp_w_sigma_spatial`, `src/kelp/engine/bed.py:BedRule`, `src/kelp/numerics/bed.py:bed_of`, `src/kelp/numerics/vertical_uv.py:depth_points`, `src/kelp/numerics/vertical_uv.py:uv_bracket`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

In two-dimensional tracking a particle only ever has a longitude and a latitude;
its depth never changes. In three-dimensional tracking the particle also carries
a depth `z` (in metres, positive downward — `z = 0` is the surface, larger `z`
is deeper), and each step moves that depth up or down according to the model's
vertical velocity `W`. This document explains the machinery behind that vertical
motion: how the model's vertical layers are laid out, which layer a given
particle depth falls in, how `W` is interpolated to the particle, and how the
depth is held inside the valid water column.

The overview of the whole step is `architecture.md`.

| Question | Page |
|---|---|
| z-levels, sigma, layers of a C-grid; which layer a particle is in | [vertical/layers.md](vertical/layers.md): §1, §2 |
| u and v in depth: per layer or linear, walls at depth, C-grids, sigma columns, which to take | [vertical/uv_in_depth.md](vertical/uv_in_depth.md): §2.1 |
| `W`: sign per reader, sigma and zstar, interpolation, runs without w (`mode.w_source: zero`), w from u and v (`continuity`) | [vertical/w.md](vertical/w.md): §3, §3.1, §3.2 |
| The sea surface and the sea bed (a wall at steps of the bed); what is called when in a 3-D step | [vertical/bounds.md](vertical/bounds.md): §4, §5 |
| FESOM2 meshes with ice-shelf cavities: settings, mesh file, what a particle, a module and the wind do under the ice | [vertical/ice_shelves.md](vertical/ice_shelves.md): §6 |

The sections keep their numbers over all pages.
