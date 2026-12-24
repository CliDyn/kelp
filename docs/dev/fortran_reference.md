# Developer notes — the Fortran tracker that KELP was ported from

> **Covers:** what was compared, which defects were found, which names correspond.
> **Code:** `src/kelp/core/geometry.py:METERS_PER_DEG_LAT`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

Developer notes, level 2 — index: [README.md](README.md).

The original Fortran tracker, its bug reports, and the comparison/benchmark
scripts are not part of this repository. The facts worth keeping:

Validation (10 particles, 10 steps, dt=3600 s, Euler): forward and backward both < 0.6 mm vs Fortran with the Fortran constant `SLM = 111300`; after the switch to 111 120 the parity test (`tests/test_regression.py::test_forward_euler_vs_fortran`) is skipped — a systematic ~11.6 m offset after 2 h at 1 m/s. Two Fortran bugs were found and fixed in the Python port: the **a11 summation bug**, and **catastrophic cancellation** in the absolute-coordinate Sarrus determinant — fixed by centering the least-squares fit on the particle (see docs/interpolation.md §1 and docs/velocity_interpolation.md §2).

| Fortran | Python |
|---------|--------|
| `SLM = 111300.0` | `METERS_PER_DEG_LAT = 111120.0` (Parcels convention; parity broken intentionally) |
| `z0 = dcos(yp*rad)*SLM` | `np.cos(yp * DEG2RAD) * METERS_PER_DEG_LAT` |
| `st_lon = xp + dt*tam_tr(i)*UU/z0` | `lon_new = lon + dt * UU / z0` |
| `elem2D_nodes(4,elem2D)` | `mesh.elem_nodes` (transposed, 0-based) |
| `nod_in_elem2D` | `mesh.node_to_elems` |
| `sFB` (+1/-1) | `mode.time_dir` (config) / `time_dir` argument |
| `tam_tr` (0/1 activation) | `state.alive_mask` |
