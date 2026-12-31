# Developer notes — tests

> **Covers:** patterns of the tests, slow and data-gated suites, the Numba cache of several processes.
> **Code:** `tests/conftest.py`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

Developer notes, level 2 — index: [README.md](README.md).

The package lies in `src/kelp`. `pip install -e .` makes it importable; the tests also run without an installation, because
`tests/conftest.py` puts `src/` on the path.

## Running the suite

```bash
python -m pytest tests/              # the default selection, no external data needed
python -m pytest tests/ -n 4         # the same in four processes (pytest-xdist)
python -m pytest tests/ -m slow      # comparisons with other programs and with real model output
python -m pytest tests/test_beaching.py   # one module: the usual loop while you work
```

`tests/conftest.py` gives every xdist worker its own Numba cache under `.tmp/numba/<worker>` and limits Numba to 8 threads
unless `NUMBA_NUM_THREADS` is set. `KELP_TEST_SHARD=i/n` runs one of `n` parts of the suite;
`KELP_TEST_CASES=k` runs every test function with at most its first `k` parameter sets.

**What the CI runs.** The CI uses both variables: every test function runs with its first parameter set, but those marked `chain` do not. A test
file runs there with one version of Python only, 3.11 or 3.12 (those marked `heavy` with both). The full
suite is run by hand before a push, in fresh environments with Python 3.11 and 3.12 and the newest libraries. A new test
whose cases differ in what they protect is therefore two tests, not one test with two parameter sets. When the CI gets
slower, shorten its set; do not add jobs.

| Marker | Meaning |
|---|---|
| `slow` | deselected by default (`addopts` in `pyproject.toml`): comparisons with Parcels (they need its benchmark output, see the docstrings), with real model output, and long validations of single modules |
| `heavy` | long checks in pure Python and single long runs; they run by default and have a CI job of their own |
| `chain` | long chains of cut, killed, sharded and merged runs; they run by default, not in the CI |

`test_golden_3d_runs.py::test_golden_bitwise_numba_off` (slow) repeats the golden runs with the Numba compiler switched off
and demands the same bits. `test_parcels_diffusion_parity.py` repeats the two diffusion benchmarks of Parcels in KELP
alone and is in the default suite.

**Synthetic files of a model.** A reader is tested on files that a helper of `tests/` writes with the names, dimensions, attributes
and packing of the real ones, and with its own arithmetic, never that of the reader: `tests/_mitgcm_files.py`,
`tests/_oceananigans_files.py` (`Box`, `make`), `tests/_mom6_files.py` (`Case`, `write`), `tests/_icon_files.py` (`Patch`, `write`), `tests/_roms_files.py` (`Case`, `make`), `tests/_centre_files.py` (`fields`, `static`, `save`). To try a
configuration of the examples, write such a file and point the paths at it.

## Tests on real model output

They are skipped unless an environment variable names the data:

| Variable | Data |
|---|---|
| `KELP_TEST_DATA` | folder of the HEALPix stores made from a FESOM2 run (`tests/test_healpix_real_core2.py`) |
| `KELP_TEST_NATIVE_DATA` | the native output of the same run |
| `KELP_TEST_CORE2_MESH` | the mesh of the same run |
| `KELP_TEST_FESOM14_DATA` | published CMIP6 output of FESOM 1.4; the test writes about 0.7 GB, so give it `--basetemp` on a scratch file system |
| `KELP_TEST_NEMO_DATA` | NEMO test files, built by `utils/fetch_nemo_test_data.py` ([../nemo/validation.md](../nemo/validation.md) §7, "Test data") |
| `KELP_TEST_NG5_STORE`, `KELP_TEST_NG5_AUX3D` | a large FESOM2 mesh on HEALPix and its table of levels |

## How a test is written

- Data are synthetic and built in `tmp_path`, or small committed files (`tests/fixtures/`, `tests/data/`).
- The usual mesh is a 3 × 3 grid (9 nodes, 8 triangles) around (5°, 5°): its inner node has about six elements around it,
  enough for every interpolation.
- The velocity is constant, so the displacement is known: `Δlon = U·dt / (cos(lat)·METERS_PER_DEG_LAT)`.
- A test must be able to fail: run it on the old source, or on a source with the defect put back, and read that it fails for
  the expected reason.
- A test that sets the number of threads asks for `min(n, numba.config.NUMBA_NUM_THREADS)`; the machines of the CI have few.
- Some module tests give the steps a stand-in mesh (`SimpleNamespace(sides=None, ...)`). A new question to the mesh in the
  constructor of a step needs its field there too: `grep -rn "SimpleNamespace(sides=" tests`.
- Printed text that is compared as a whole has its times (`done  (0.1s)`) and its paths removed first.
- Output format 2 is pinned by `tests/test_output_format.py`: layout, CF attributes, time units for each calendar, the record
  clock in both modes (backward, cycling and cut runs included), release variables, the NaN rule of the velocities, the
  restart block, reading format 1, and what a merge refuses.

**A validation suite is checked itself.** After the measured tolerances are pinned, change the code or the data in about ten
deliberate ways and see that each pin fails. One of the changes is a uniform shift of the time axis: pins on statistics alone
cannot see it. Pin the order too, a finer resolution lies closer to the reference: a broken remapping would violate it.

## Numba cache and several processes

Two processes that compile the same kernels into one cache folder (the suite and a benchmark, or two worktrees) damage each
other's cache: a run stops with `NRT_adapt_ndarray_to_python: 'descr' is NULL` or uses the old version of a changed
function. Give every concurrent process its own `NUMBA_CACHE_DIR` below `./.tmp/`. After an edit of a function that is
compiled into another file (`mesh.py` into `integrators.py`) delete `src/**/__pycache__`; the same after a `git pull` in a
clone that runs a campaign.
