# Which physics module runs where

> **Covers:** the built-in physics modules in one paragraph, and the table that decides whether a
> module runs with the mesh, the vertical coordinate, the integrator and the diffusion of a run.
> **Does not cover:** the keys of the modules (`configuration/modules.md` and the guide of each
> module), which modules run together (`configuration/modules.md` §8).
> **Code:** `src/kelp/engine/capabilities.py:render_markdown`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

The mesh kind `side` in the table stands for every reader with velocities on the cell sides: `nemo` with
`nemo_grid: cgrid`, `mitgcm`, `oceananigans`, `mom6`, `icon`, `roms` and `lonlat_centre`. `nodes` stands for `fesom2`, `fesom14`, `healpix`, `fesomc` and `fvcom`,
which have temperature and salinity at the nodes; `node_streams` for those of them that read sea ice (`fesom2`, `fesom14`, `healpix` and `fvcom`, not `fesomc`).

A physics module written against `kelp.api.Module` and configured under the
optional `modules:` section (`configuration/modules.md` §8) declares its per-particle
properties (record-scope or 1-D trajectory-scope), the resources it writes and
reads, its random-stream identifiers, its backward-tracking policy, its
boundary outcomes, its status proposals (and optional `backward_proposals`),
any primary-field or auxiliary-stream mask requirement (`FieldRequirement` with
`evaluator="masked_uv"` or `"conc_at"`) or auxiliary-stream field requirements
(`passive_step` or `active_stage`, `aux_streams.md`), and kernels on the seven
hooks this version drives: `init_particles` (optionally writing
`status.initial`), `update_state` (Stage 2, step-start state updates),
`velocity_add` (Stage 3, horizontal velocity terms added at every RK stage
through the generic RK driver), `velocity_lock` (Stage 3, state-kind lock to the masked ice stream velocity
with horizontal-diffusion `kh_scale` restore, or field-kind lock re-evaluated
at every RK stage with horizontal diffusion unchanged),
`vertical_velocity` (the vertical column step; `configuration/modules.md` §8,
`dev/engine.md`), `post_step` (in 2-D and 3-D), and `post_resolve` (Stage 7b,
booking outcomes after status resolution against the pre-activation baseline).
Ten built-in physics modules ship: `buoyancy` (`kelp.modules.buoyancy`, id
`32`: per-particle settling or rise velocity — prescribed at release or
computed each step from nine published drag laws and seawater density and
viscosity via `kelp.api.seawater` — with sea-surface and bed outcomes,
optional surface re-entrainment and lift-off from the bed; `buoyancy.md`, `sediment.md`), `dvm` (`kelp.modules.dvm`, id `33`: diel
vertical migration toward a depth band set by the sun or by an isolume of
clear-sky or auxiliary-stream light with constant or chlorophyll attenuation,
plus optional `dvm_phase` diagnostic via `update_state`; with `buoyancy` the
two speeds add), `sea_ice` (`kelp.modules.sea_ice`, id `34`, version `"3"`:
2-D pure sea-ice drift and 2-D/3-D deterministic two-state ocean/ice switching
with a concentration-masked velocity stencil, velocity lock, `LANDFAST`
anchoring, year class, switch counts, and sampled diagnostics; `sea_ice.md`),
`windage` (`kelp.modules.windage`, id `35`: horizontal air drag on floating
objects from a 10-m wind auxiliary stream, tapered with depth and optionally
relative to the ocean velocity; `surface_drift.md`), `stokes`
(`kelp.modules.stokes`, id `36`: horizontal wave-induced Stokes drift with
Phillips, exponential, or monochromatic depth profiles from a wave stream, or
an explicit 2-D wind fraction, with per-trajectory missing-sample counting;
`surface_drift.md`), `oil` (`kelp.modules.oil`, id `37`: surface oil slicks
with evaporation, integer-quanta mass budgets, wind drag, optional per-stage
sea-ice drift ramp, 3-D breaking-wave entrainment and buoyant droplet rise, and
optional oil-record weathering and emulsification; `oil.md`), `bgc_traits`
(`kelp.modules.bgc_traits`, id `38`: decaying super-individual weights `bgc_n`
under constant, log-normal drawn, or field mortality with optional Q10
temperature scaling and retirement below a threshold; `bgc_traits.md`),
`biofouling` (`kelp.modules.biofouling`, id `39`: algal biofouling of
microplastic spheres that sink and rise with their film, 3-D forward runs; `biofouling.md`), `regulated_sinking`
(`kelp.modules.regulated_sinking`, id `40`: nutrient-regulated phytoplankton
sinking, 3-D forward runs; `regulated_sinking.md`), `iceberg`
(`kelp.modules.iceberg`, id `41`, version `"1"`: icebergs that drift
with the current averaged over their draft, the wind and dense sea ice, melt,
capsize, run aground and float again, and slide along coasts and ice shelves;
`iceberg.md`), and `tides` (`kelp.modules.tides`, id `42`: the tidal current of an
atlas added to a FESOM2 run without tides; `tides.md`).
Properties are carried, checkpointed (except
`restart=False` diagnostics and transient flags), and resumed, and runs without
modules remain byte-identical (except for the FESOM2 rotated-frame vector
refusal, `io_and_time/finding_files.md` §2).

Before any output is opened, the module registry checks every configured module
against the facts of the run (backend, mesh family, vertical coordinate,
integrator, and diffusion scheme) using the capability table below. The table
is generated from `kelp.engine.capabilities.ROWS` by `render_markdown()` and
pinned against the code by `tests/test_engine_capabilities.py::test_docs_table_is_rendered`;
rows are evaluated from top to bottom and the first matching row decides.
Whether the layers of a NEMO, Oceananigans, MOM6 or MITgcm run move with the sea surface
(`nemo/moving_layers.md`, `mitgcm/moving_layers.md`) changes none of these answers.

**MITgcm grids of several tiles** (`mitgcm/tiles.md`) are meshes of the kind `side` too, so the table holds for them. What has been run there:

| On several tiles | Modules |
|---|---|
| synthetic files, equal to the run on one array | `windage`, `stokes`, `sea_ice` (`pure`, `two_state`), `iceberg`, `oil`, `buoyancy` (a law with temperature and salinity); also the random walk, beaching and the in-run statistics |
| real files (ECCO v4r4) | `buoyancy` (constant speed), and the random walk |
| not run | `dvm`, `biofouling`, `regulated_sinking`, `bgc_traits` |

Layers that follow the bottom (`vertical: terrain`, the 3-D runs of `mesh.type: roms`) have one row for all modules
that ask only for the bed, the layer and the fields of the cell a particle is in. `sea_ice` with `mode: two_state` needs
there a depth for `z_entrain`, since the top layer has another thickness in every cell, and the sea ice of the files as a stream
([sea_ice/more_models.md](sea_ice/more_models.md) §15). An iceberg runs there too (row `iceberg_side`), taking the
means over its draft from the layers of the cell it is in (`numerics/column_mean.py`). What was run on real files, and an example: [roms/modules.md](roms/modules.md) §7.

`mode.uv_vertical: linear` runs in 3-D with every module that runs on the mesh (`vertical/uv_in_depth.md` §2.1); on `fesom14` the velocities sit on the levels and are always linear in depth (so the key itself is refused there).

The block `data.eddy_velocity` (FESOM2, 3-D) is refused with `iceberg` and with the lift off the bed
(`buoyancy` with `resuspend`), and warns with `windage`, `stokes` and `oil` (`eddy_velocity.md` §6).

A FESOM2 mesh with ice-shelf cavities has rules of its own too, for 3-D runs with and without modules: `leastsq` (the
default) and `idw` are refused for `numerics.w_interp`, and for `numerics.sample_interp` when variables with a depth are
sampled; currents on the elements are refused too (`vertical/ice_shelves.md` §6.3). Every
module that runs on `fesom2` in 3-D runs there.

Horizontal diffusion in 3-D uses `uniform` on every mesh, or `hastings1970` (one number or a spatially varying field `var_kh`) on every 3-D mesh but NEMO `tpoint` (`diffusion/varying_in_3d.md`).

<!-- capability-matrix: generated by kelp.engine.capabilities.render_markdown; do not edit by hand -->
| Row | Backend | Mesh | Vertical | Integrator | Diffusion | Module | Allowed | Reason |
|---|---|---|---|---|---|---|---|---|
| rk45 | numba | any | any | rk45 | any | any | no | the adaptive RK45 step has no module hooks |
| tides_fesom2 | numba | fesom2 | any | any | any | tides | yes | tidal currents of an atlas for a model run without tides |
| tides_fesom14 | numba | fesom14 | any | any | any | tides | yes | tidal currents of an atlas for a model run without tides |
| tides_healpix | numba | healpix | any | any | any | tides | yes | tidal currents of an atlas for a model run without tides |
| tides_side_2d | numba | side | 2d | any | any | tides | yes | tidal currents of an atlas for a model run without tides |
| tides_side_z | numba | side | z_level | any | any | tides | yes | tidal currents of an atlas for a model run without tides |
| tides_fesomc | numba | fesomc | any | any | any | tides | yes | tidal currents of an atlas for a model run without tides |
| tides_other | any | any | any | any | any | tides | no | tidal currents of an atlas are added on the meshes of FESOM2, FESOM 1.4, FESOM-C and HEALPix and, in 2-D and on z-levels, on meshes with velocities on the cell sides |
| side_terrain | numba | side | terrain | any | any | buoyancy, buoyancy/v3, buoyancy/resuspend, dvm, biofouling, regulated_sinking, bgc_traits, windage, stokes, oil, sea_ice/two_state | yes | the bed, the layer and the fields of the containing cell, whose layers follow the bottom |
| side_3d_buoyancy | numba | side | z_level | any | any | buoyancy | yes | the bed, the layer and the fields of the containing cell |
| side_3d_buoyancy_v3 | numba | side | z_level | any | any | buoyancy/v3 | yes | the bed, the layer and the fields of the containing cell |
| side_3d_buoyancy_resuspend | numba | side | z_level | any | any | buoyancy/resuspend | yes | the bed, the layer and the fields of the containing cell |
| side_3d_dvm | numba | side | z_level | any | any | dvm | yes | the bed, the layer and the fields of the containing cell |
| side_3d_biofouling | numba | side | z_level | any | any | biofouling | yes | the bed, the layer and the fields of the containing cell |
| side_3d_regulated_sinking | numba | side | z_level | any | any | regulated_sinking | yes | the bed, the layer and the fields of the containing cell |
| side_3d_bgc_traits | numba | side | z_level | any | any | bgc_traits | yes | the bed, the layer and the fields of the containing cell |
| side_3d_windage | numba | side | z_level | any | any | windage | yes | the bed, the layer and the fields of the containing cell |
| side_3d_stokes | numba | side | z_level | any | any | stokes | yes | the bed, the layer and the fields of the containing cell |
| side_3d_oil | numba | side | z_level | any | any | oil | yes | the bed, the layer and the fields of the containing cell |
| side_3d_sea_ice | numba | side | z_level | any | any | sea_ice/two_state | yes | the bed, the layer and the fields of the containing cell |
| iceberg_side | numba | side | any | any | off | iceberg | yes | icebergs with the current, the bed and the ice of the containing cell |
| iceberg_side_diffusion | numba | side | any | any | any | iceberg | no | numerics.diffusion.enabled: true; a random walk stands for unresolved eddies acting on water parcels, not on a berg of hundreds of metres; valid: numerics.diffusion.enabled: false |
| side_terrain_other | numba | side | terrain | any | any | any | no | on layers that follow the bottom a 3-D run takes buoyancy, dvm, biofouling, regulated_sinking, bgc_traits, windage, stokes, oil, iceberg and sea_ice with mode: two_state |
| side_3d | numba | side | z_level | any | any | any | no | with velocities on the cell sides a 3-D run takes buoyancy, dvm, biofouling, regulated_sinking, bgc_traits, windage, stokes, oil, iceberg and sea_ice with mode: two_state |
| buoyancy_2d | any | any | 2d | any | any | buoyancy | no | buoyancy needs a 3-D run (mode.Fdrift3D: true) |
| buoyancy_sigma | numba | any | sigma | any | any | buoyancy | yes | the vertical column step on the end-of-step sigma column |
| dvm_2d | any | any | 2d | any | any | dvm | no | diel migration needs a 3-D run (mode.Fdrift3D: true) |
| dvm_sigma | numba | any | sigma | any | any | dvm | yes | the vertical column step on the end-of-step sigma column |
| buoyancy_v3_2d | any | any | 2d | any | any | buoyancy/v3 | no | buoyancy with a settling law needs a 3-D run (mode.Fdrift3D: true) |
| buoyancy_resuspend_2d | any | any | 2d | any | any | buoyancy/resuspend | no | buoyancy with resuspend needs a 3-D run (mode.Fdrift3D: true) |
| buoyancy_v3_sigma | numba | any | sigma | any | any | buoyancy/v3 | yes | the settling law with the water and the layer of the step-start sigma column |
| buoyancy_resuspend_sigma | numba | any | sigma | any | any | buoyancy/resuspend | yes | the lowest layer and the bed of the end-of-step sigma column |
| oil_fesom2_2d | numba | fesom2 | 2d | any | any | oil | yes | oil on the FESOM2 mesh |
| oil_fesom2_z | numba | fesom2 | z_level | any | any | oil | yes | oil on the FESOM2 mesh |
| oil_healpix_2d | numba | healpix | 2d | any | any | oil | yes | oil on the HEALPix dual mesh |
| oil_healpix_z | numba | healpix | z_level | any | any | oil | yes | oil on the HEALPix dual mesh |
| oil_side_2d | numba | side | 2d | any | any | oil | yes | oil with the water and the ice of the containing cell |
| oil_nodes | numba | nodes | any | any | any | oil | yes | oil with the water of the nodes around it, also on sigma layers |
| oil_other | any | any | any | any | any | oil | no | oil does not run on this mesh in this version |
| iceberg_nodes | numba | nodes | any | any | off | iceberg | yes | icebergs with the current around them over their draft, also on sigma layers |
| iceberg_other | any | any | any | any | off | iceberg | no | icebergs do not run on this mesh in this version |
| iceberg_diffusion | any | any | any | any | any | iceberg | no | numerics.diffusion.enabled: true; a random walk stands for unresolved eddies acting on water parcels, not on a berg of hundreds of metres; valid: numerics.diffusion.enabled: false |
| biofouling_2d | any | any | 2d | any | any | biofouling | no | the module moves particles in the vertical and needs a 3-D run; valid: mode.Fdrift3D true |
| regulated_sinking_2d | any | any | 2d | any | any | regulated_sinking | no | the module moves particles in the vertical and needs a 3-D run; valid: mode.Fdrift3D true |
| sigma_nodes | numba | nodes | sigma | any | any | biofouling, regulated_sinking, bgc_traits, windage, stokes | yes | the surface, the bed and the layer of the sigma column of the particle |
| sigma_sea_ice | numba | node_streams | sigma | any | any | sea_ice/two_state | yes | two-state ice above sigma layers: a particle in the ice lies at the surface |
| sigma_other | numba | any | sigma | any | any | any | no | on sigma layers a 3-D run takes buoyancy, dvm, biofouling, regulated_sinking, bgc_traits, windage, stokes, oil, iceberg and two-state sea_ice in this version |
| sea_ice_two_state_fesom2 | numba | fesom2 | any | any | any | sea_ice/two_state | yes | two-state ice on the FESOM2 node mesh |
| sea_ice_two_state_healpix | numba | healpix | any | any | any | sea_ice/two_state | yes | two-state ice on the HEALPix dual mesh |
| sea_ice_two_state_side | numba | side | 2d | any | any | sea_ice/two_state | yes | two-state ice of the containing cell |
| sea_ice_two_state_nodes | numba | node_streams | any | any | any | sea_ice/two_state | yes | two-state ice of the nodes around the particle |
| sea_ice_two_state_other | any | any | any | any | any | sea_ice/two_state | no | two-state ice does not run on this mesh in this version |
| sea_ice_fesom2 | numba | fesom2 | 2d | any | off | sea_ice/pure | yes | pure-ice mode on the FESOM2 node mesh |
| sea_ice_healpix | numba | healpix | 2d | any | off | sea_ice/pure | yes | pure-ice mode on the HEALPix dual mesh |
| sea_ice_side | numba | side | 2d | any | off | sea_ice/pure | yes | pure-ice mode with the ice of the containing cell |
| sea_ice_nodes | numba | node_streams | 2d | any | off | sea_ice/pure | yes | pure-ice mode with the ice of the nodes around the particle |
| sea_ice_other | any | any | any | any | any | sea_ice/pure | no | pure-ice mode runs in 2-D with horizontal diffusion off, where the reader gives the ice at the nodes or on the cell sides |
| default | any | any | any | any | any | any | yes | the fixed-step Euler, RK2 and RK4 paths |

The first matching row decides.
<!-- end of capability-matrix -->
