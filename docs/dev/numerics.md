# Developer notes — interpolation, vertical, diffusion, beaching, sampling (`numerics/`, `w_reconstruct*.py`)

> **Covers:** the index of the notes on the kernels of `src/kelp/numerics/` and the offline w reconstruction.
> **Does not cover:** the integrators ([integrators.md](integrators.md)), the mesh search ([mesh.md](mesh.md)).
> **Code:** `src/kelp/numerics/__init__.py`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

Developer notes, level 2 — index: [README.md](README.md).

| What | Page |
|---|---|
| Interpolation of u and v: the least-squares plane and its fallback, barycentric and edge schemes, u and v linear in depth | [numerics/interpolation.md](numerics/interpolation.md) |
| Levels, sigma, averages over a depth: `vertical.py`, `vertical_sigma.py`, `sigma_nodes.py`, `column_mean.py` | [numerics/vertical.md](numerics/vertical.md) |
| Offline reconstruction of w: `w_reconstruct.py` for FESOM2 and `w_reconstruct_healpix.py` | [numerics/w_reconstruction.md](numerics/w_reconstruction.md) |
| Random walk and beaching: the counter-based random numbers, horizontal schemes, the vertical kick and its sub-steps, stranding criteria | [numerics/diffusion_and_beaching.md](numerics/diffusion_and_beaching.md) |
| Sampling of scalars, streams, and static maps: `sampling.py`, `stream_sampling.py`, `bilinear.py`, `map_sampling.py`, vector frames | [numerics/sampling.md](numerics/sampling.md) |
| Velocities on cell sides in 3-D: `side_velocity.py` | [numerics/side_velocity.md](numerics/side_velocity.md) |
| Sea ice: the interpolation masked by the concentration, stream kernels of the two-state mode | [numerics/ice_drift.md](numerics/ice_drift.md) |
