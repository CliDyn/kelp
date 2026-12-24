# Developer notes — integrators (`numerics/integrators.py`, `numerics/temporal_reconstruct.py`)

> **Covers:** the index of the notes on the step functions and their dispatch.
> **Does not cover:** the nearest-node search inside the fused kernels ([config.md](config.md)), the interpolation kernels ([numerics.md](numerics.md)), the generated drivers ([backends.md](backends.md)).
> **Code:** `src/kelp/numerics/integrators.py:get_integrator`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

Developer notes, level 2 — index: [README.md](README.md).

| What | Page |
|---|---|
| Step functions, time-aware stages, diffusion: signature, failure of a particle, rk45, fused kernels, stages in time and PCHIP, how the random kick and the vertical column step follow the step | [integrators/step_functions.md](integrators/step_functions.md) |
| U and v linear in depth: the entry gate, the depth of a stage, the fused 3-D kernels | [integrators/depth_linear.md](integrators/depth_linear.md) |
| Dispatch families and velocity terms: `_fused_choice`, the hooks of the unfused functions, `generic_step` with `velocity_add` and `velocity_lock` | [integrators/dispatch_and_terms.md](integrators/dispatch_and_terms.md) |
| C-grid step and pure sea-ice step: `side_step_3d` and `ice_step_2d` from the side of the integrators | [integrators/side_and_ice.md](integrators/side_and_ice.md) |
