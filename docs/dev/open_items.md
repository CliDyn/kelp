# Developer notes — what is not there yet

> **Covers:** known limits and planned work.
> **Code:** `src/kelp/core/config.py:diffusion_3d_refusal`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

Developer notes, level 2 — index: [README.md](README.md).

`TODO N.N` markers in the code and in these pages are stable labels of the
project's internal backlog items, not links to a file in the repository.

- **Vertical beaching (v2)**: `FailureReason.SURFACE_HIT`/`BOTTOM_HIT` are written only by the absorbing boundary outcomes of physics modules in the vertical column step — horizontal beaching (TODO 2.2) shipped; core bottom/surface contact in 3-D did not.
- **3D diffusion**: combined and split_rk modes (the em/m1 schemes) are 2-D only; a 3-D run with them is refused before any output and by `kelp info` (`core/config.py:diffusion_3d_refusal`). Of the four originally planned 3-D diffusion items, **vertical Kz shipped** as the Az kick (TODO 2.2b, incl. its reflective vertical boundaries); still open: anisotropic Kh tensor, adaptive dres_m, horizontal reflective boundaries. Az v1 gaps (staged): no horizontal Az interpolation (nearest-node column), no Az field on sigma meshes (const only), Az not PCHIP-reconstructed in time.
- **Sampling on sigma meshes**: mid-layer `(K-1, N)` scalars (T/S) are sampled per neighbour at the particle's DEPTH (bottom-aware), not along the sigma surfaces like W and the u/v layer (review of fix/sigma-step) — make `sampling._loop_sample_mid_sigma` sigma-following with the method's `H_p`.
- **Output**: no Fortran-compatible ASCII `.dat` writer; multi-realization runs write one file per realization (`_rN`), no single-file mode.
- **W reconstruction**: edge-flux divergence (exact FESOM2 match, needs edge connectivity) and proper z-star layer distribution for the ALE correction not done. (The divergence kernels' antimeridian fragility was gate-fixed 2026-07, same idiom as the leastsq cores — no raw-lon-delta consumers remain.)
- **NEMO / MITgcm / structured grids** (TODO 4.6): the side-velocity C-grid path (`core/side_grid.py`, `readers/_sides.py`, `readers/nemo/`, `readers/mitgcm/`, `numerics/side_velocity.py`, `numerics/side_ice.py`, `side_checks.py`) is shipped for 2-D and 3-D fixed z-levels with partial bottom cells, separate scalar files (`data.ncinput_scalars`), 3-D uniform isotropic horizontal mixing and vertical `A_z` mixing (`az_const` on all C-grid readers, `var_az` on NEMO `cgrid` W points; `docs/nemo/vertical_and_mixing.md` §4b), beaching and resuspension (`criteria` with `on_failure`, optional `coastal_element`/`stochastic`; `docs/beaching.md` §6), and the C-grid physics modules (`docs/cgrid_modules.md`, with sea ice in `docs/sea_ice/cgrid.md` §14, oil in `docs/oil/setup.md` §6.5, and icebergs in `docs/iceberg/inputs.md` §7); refusals and open items: `docs/nemo/refusals.md` §6 and §8 and `docs/mitgcm/refusals.md` §7 and §8; guide for adding another C-grid reader: `docs/writing_a_cgrid_reader.md`. Moving-layer vertical forms (time-varying thicknesses, moving free surface) and plain-field auxiliary streams on C-grid readers remain open. The default NEMO T-point path (`nemo_grid: tpoint`) stays 2-D, E/N-aligned grids only; follow-ups there: vector rotation, global ORCA, 3-D, an offline `utils/nemo_to_mesh.py` converter, em/m1 diffusion onto T-points.
