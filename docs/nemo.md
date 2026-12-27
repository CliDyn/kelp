# NEMO support (exact Arakawa C-grid path): start here

> **Covers:** what `mesh.nemo_grid: cgrid` does, the shortest way to a working run, limits in short, and the index of the pages of this guide.
> **Does not cover:** the option reference ([configuration.md](configuration.md), keys `nemo_grid`, `nemo_partial_cells`, `moving_layers`, `nemo_side_thickness`, `ncinput_u/v`, `ncinput_scalars`), the interpolation formulas ([velocity_interpolation.md](velocity_interpolation.md) §8), physics modules shared by all C-grid meshes ([cgrid_modules.md](cgrid_modules.md)), writing another C-grid reader ([writing_a_cgrid_reader.md](writing_a_cgrid_reader.md)), NEMO file adaptation recipes (skill `kelp-nemo`), or the default T-point path (`nemo_grid: tpoint`, 2-D only, E/N-aligned grids; [dev/readers/cgrid.md](dev/readers/cgrid.md)).
> **Code:** `src/kelp/readers/nemo/reader.py:NemoReader`, `src/kelp/readers/nemo/_mesh.py:build_nemo_cgrid_mesh`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

**To set up a run:** copy `examples/config_nemo.yaml` (2-D) or `examples/config_nemo_cgrid_3d.yaml` (3-D), point `mesh.meshpath` at `mesh_mask.nc` or `domain_cfg.nc` and `data.ncinput` at the `grid_T` file(s) (`numerics.uv_interp` becomes `side` automatically), set `data.time_stamp: centre` and `data.time_window` for NEMO/XIOS means, and inspect `kelp info config.yaml` (especially the `mesh layout:` line).

| Question | Page |
|---|---|
| Global/regional layouts, halos, north folds, open crop edges, mesh/data files, `ncinput_scalars`, time stamps | [nemo/inputs_and_layouts.md](nemo/inputs_and_layouts.md): §2, §3 |
| No mesh file, only published output (CMIP6): a script that makes one, narrow straits, checks | [nemo/preparing_files.md](nemo/preparing_files.md): §10 |
| 3-D z-levels, partial cells (`shrunk`/`porous`), continuity W, 3-D mixing (`Kh`, `A_z`), scalar sampling | [nemo/vertical_and_mixing.md](nemo/vertical_and_mixing.md): §4, §4b, §5 |
| Layers that move with the sea surface (z\*/vvl output): what depth means, `moving_layers`, thickness of the sides per NEMO version, messages | [nemo/moving_layers.md](nemo/moving_layers.md): §4a |
| Physics modules on NEMO and the other C-grids (2-D/3-D table, cell scalars, bed, coast, beaching, YAML examples) | [cgrid_modules.md](cgrid_modules.md) |
| Refused options and inputs, warnings, known limitations and follow-ups | [nemo/refusals.md](nemo/refusals.md): §6, §8 |
| Validation on ORCA05 / eORCA025 / ORCA2 and, for moving layers, SalishSeaCast; Earth-radius scaling, downloading the test data | [nemo/validation.md](nemo/validation.md): §7 |
| What the path does; references | this page: §1, §9 |

The sections keep their numbers over all pages.

## 1. What the path does

`mesh.nemo_grid: cgrid` tracks particles on the model's own staggered grid with
the flux scheme of Delandmeter and van Sebille (2019). Nothing is averaged
onto T-points and no vector rotation is needed:

- **Mesh.** Nodes are the F-points, elements are the wet T-cells with their four
  F-point corners. u lives on the east face and v on the north face of a T-cell.
- **Interpolation.** Inside a cell the particle moves in index space,
  `dxi/dt = ((1-xi) U0 + xi U1) / |detJ|` (and likewise for `eta`), with the
  fluxes `U = u * e2u (* e3u)`, `V = v * e1v (* e3v)` of the model's own face
  widths. The flow through a closed face is exactly zero and the discrete
  continuity of the model is reproduced ([velocity_interpolation.md](velocity_interpolation.md) §8).
- **Land.** Land has zero velocity. The mesh carries **one ring of dry cells**
  around the wet region; a particle that enters the ring or a column below its
  floor stays there, ALIVE, with zero velocity. Beyond the ring a stage
  fails. Without a physics module and without beaching ([cgrid_modules.md](cgrid_modules.md) §3, [beaching.md](beaching.md) §6),
  **particles on land are not handled in the code**: filter them post
  hoc (e.g. by the mesh's wet mask at the final position, or by a zero
  displacement over a record). Horizontal diffusion (`diffusion.scheme:
  uniform`, 2-D) does not see the closed faces: without a physics module and
  without beaching, a kick into the dry ring leaves
  the particle there, ALIVE, and later kicks move it on; a kick past the ring
  is undone and the particle ends OUTSIDE (`OUT_OF_BOUNDS`). On FESOM meshes
  the coast is the mesh edge, so a kick across it ends the particle at once;
  here the first land cell is open to the kick. With a physics module, any
  step (including a 2-D diffusion kick) that ends on or crosses land ends the
  particle OUTSIDE at its step-start position ([cgrid_modules.md](cgrid_modules.md) section 3,
  [beaching.md](beaching.md) section 7); with `numerics.beaching` enabled
  (`criteria: [on_failure]`), it strands as `BEACHED` at its step-start position
  instead ([beaching.md](beaching.md) section 6). In 3-D, horizontal diffusion kicks into a dry
  cell, across land or a closed border of the raster, or below the end cell's bed are
  rejected instead ([nemo/vertical_and_mixing.md](nemo/vertical_and_mixing.md) section 4b).
- **Frames.** The Jacobian is taken in whatever frame the mesh nodes are in, so
  `mesh.rotation` (e.g. `fesom2`) works for the Arctic without any vector
  rotation. Above about 88 N the lon/lat cell geometry degenerates and the
  reader warns; use the rotation there.
- **Integrators.** Euler, RK2, RK4, steady or time-aware (linear blend of the
  snapshots, `numerics.temporal_interp`). 2-D and 3-D.
- **In depth.** 3-D: `mode.uv_vertical: layer` (default, u and v constant in a layer) or
  `linear` ([vertical/uv_in_depth.md](vertical/uv_in_depth.md) §2.1).

`numerics.uv_interp` becomes `side` automatically from `nemo_grid: cgrid` (see [configuration/mesh.md](configuration/mesh.md)), and leaving `numerics.elem_search` unset selects `walk` automatically in 2-D and 3-D with bit-identical results to `local` (writing `elem_search = "walk"` and `restart_elem`; see [localization.md](localization.md) section 7).

### Limits in short

- Only z-coordinates (`zco`/`zps`) without ice-shelf cavities; s-coordinates, and land-processor-eliminated meshes are refused; AGRIF nests are not supported.
- `data.ncinput_w` and `mode.w_source: file` are refused: W is computed from continuity of the partial-cell side fluxes, or 0 with `mode.w_source: zero`. `mode.var_w` and `mode.w_positive` have no effect with `cgrid`: leave them unset.
- Layers that move with the sea surface (z\*/vvl) are followed in 3-D when the `grid_T` files hold `e3t`, with one factor per column ([nemo/moving_layers.md](nemo/moving_layers.md)).
- `rk45`, `pchip`, `em`/`m1` diffusion, unequal 3-D `Kh`, 3-D diffusion with `nemo_partial_cells: porous`, non-T-point `sample_vars`, and non-sea-ice `reader: nemo` auxiliary streams are refused. Full list: [nemo/refusals.md](nemo/refusals.md) §6, §8.

## 9. References

- Delandmeter, P., & van Sebille, E. (2019). The Parcels v2.0 Lagrangian framework: new field interpolation schemes. *Geoscientific Model Development*, 12(8), 3571-3584. https://doi.org/10.5194/gmd-12-3571-2019
