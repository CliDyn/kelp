# Developer notes — tests

> **Covers:** patterns of the tests, slow and data-gated suites, the Numba cache of several processes.
> **Code:** `tests/conftest.py`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

Developer notes, level 2 — index: [README.md](README.md).

Tests use synthetic data built in `tmp_path` fixtures or small committed fixtures under `tests/data/` (e.g. `test_real_mesh.py`, `test_regression.py`) — no external data needed (exceptions: the `@slow` suites, the data-gated HEALPix suites — see `KELP_TEST_DATA` in their docstrings — and the data-gated NEMO suites: `KELP_TEST_NEMO_DATA`, built by `utils/fetch_nemo_test_data.py`, `docs/nemo.md` "Test data").

- Canonical mesh: 3×3 grid (9 nodes, 8 triangles) centred at (5°, 5°) — interior node gets ~6 surrounding elements for robust interpolation.
- Constant velocity fields so displacement is analytic: `Δlon ≈ U·dt / (cos(lat)·METERS_PER_DEG_LAT)`.
- Output format 2 is pinned by `tests/test_output_format.py` (layout, CF attributes, time units per calendar, the record clock in both modes incl. backward/cycle/chain cuts, release variables, velocity NaN rule, lazy restart block, format-1 reads, concat refusals).

```bash
python -m pytest tests/          # default: 8207 collected (8140 pass, 67 skips without test data, 2026-12-09), 47 slow deselected
python -m pytest tests/ -n 4     # the same in 4 processes (pytest-xdist; tests/conftest.py gives each its own NUMBA_CACHE_DIR)
python -m pytest tests/ -m slow  # Parcels comparison + data-gated HEALPix-twin / W-sign suites
```

`@slow` tests: `test_parcels_comparison.py` (kinematic benchmarks vs v4 reference CSVs) and `test_parcels_diffusion_comparison.py` (cross-system moment comparison vs v4 reference) need a sibling Parcels repo (its benchmark outputs directory, see the test docstrings; own venv); `test_healpix_native_twin.py` and `test_w_sign_contract.py` need the HEALPix twin / native data (`KELP_TEST_DATA`, `KELP_TEST_NATIVE_DATA`); `test_fesom14_published_lr.py` needs the published FESOM 1.4 LR output (`KELP_TEST_FESOM14_DATA`; ~0.7 GB of temporary files — use `--basetemp` on a scratch file system); `test_golden_3d_runs.py::test_golden_bitwise_numba_off` re-runs the golden cases with the Numba JIT off. `test_parcels_diffusion_parity.py` (Parcels' two diffusion benchmarks re-run natively: Brownian moments, spatially-varying Kh skewness) is NOT slow and runs in the default suite.


**Validation suites get a mutation/honesty pass** (HEALPix validation, 2026-08): after pinning measured tolerances, perturb the code or data in ~10 deliberate ways — including a UNIFORM time-axis offset, which statistics-only pins cannot see — and check that each pin fails; pin the ORDERING too (finer resolution → closer to the reference), the claim a broken remap would violate.

**Numba cache and concurrency (2026-09-12):** two processes compiling the SAME kernels into one on-disk cache (the suite plus a benchmark, a reviewer subagent, or a second worktree sharing `src/**/__pycache__`) corrupt each other's index and crash with `NRT_adapt_ndarray_to_python: 'descr' is NULL` or stale-callee results — give every concurrent process its own `NUMBA_CACHE_DIR` (under `./.tmp/`), and wipe `src/**/__pycache__` after editing a callee that is inlined across files (mesh.py → integrators.py). Same rule for campaign clones after a `git pull`.
