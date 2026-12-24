# NEMO: validation and test data

> **Covers:** validation against ORCA05, eORCA025, and ORCA2 output, the Earth-radius scaling factor, and how to download the public test crops.
> **Index of the guide:** [nemo.md](../nemo.md); the sections keep their numbers over all its pages.
> **Code:** `tests/test_nemo_cgrid_data.py`, `tests/test_nemo_cgrid_lagrangian.py`, `utils/fetch_nemo_test_data.py`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

## 7. Validation

- **W against the model.** The recomputed W equals the file's W to float32
  rounding on ORCA05 over every cell of the crop (data-gated test), including
  partial cells.
- **Lagrangian transport benchmark** (ORCA05 window at the Denmark Strait /
  Iceland-Scotland sill, a 5x5-column box, 60 d, dt 3600 s, 20 055
  transport-weighted particles seeded on the inflow faces): the transport leaving
  the box through each edge matches the Eulerian face fluxes; the southern edge
  within 0.34 %, the sum of the deviations 0.8 % of the inflow (which is the
  weight still inside the box); no particle lost; no dt dependence (dt 900 s:
  0.28 %, 0.8 %). The data-gated test repeats it with about 5000 particles:
  0.31 % and 0.95 %.
- **Volume uniformity** (discrete Liouville; particles uniform per volume
  in `(xi, eta, s)` after 3 d): chi2 per degree of freedom 1.01 on the sill window.
  A scheme placing the vertical in metres gives 1.45 with 20-26 % too many
  particles in the bottom cells.
- **Topology** is exercised on real data: ORCA05 F-pivot with halos (model flux
  `u e2u` / `v e1v` balances to 0 on all 443 446 shared edges), eORCA025
  halo-free T-pivot, ORCA2 with halos (topology only).
- All the synthetic suites run without data; the data-gated ones read
  `KELP_TEST_NEMO_DATA` (`tests/test_nemo_cgrid_data.py`,
  `tests/test_nemo_cgrid_lagrangian.py`), built as described under "Test data".

The fluxes use the model's widths and areas (NEMO radius R_NEMO = 6 371 229 m),
the Jacobian the integrators' plane (111 120 m per degree, R_KELP = 6 366 707 m),
so every rate in index space is (R_NEMO/R_KELP)^2 = 1.00142 times the model's:
particles move 0.14 % fast in degrees and in depth (dz/dt, written as `vel_w`),
and transit times are 0.14 % short. The horizontal velocities written in m/s are
0.07 % high (a uniform flow comes out multiplied by `e2u / (dlat * 111120 m)` =
1.00071). The factor is common to every component, so the paths keep their
shape. Particle paths can still cut a convex land corner within about `v*dt/2`
of it in an RK stage (rare; a smaller dt does not remove it).

### Test data

```bash
python utils/fetch_nemo_test_data.py all --verify     # default --out ./.tmp/data/nemo_crops
export KELP_TEST_NEMO_DATA=$PWD/.tmp/data/nemo_crops
python utils/fetch_nemo_test_data.py all --dry-run    # list the source URLs only
```

The script downloads the public sources and writes the crops in the layout the
tests expect; existing files are skipped, a failed download prints the URL and
the target path for a manual download.

| source | where | licence |
|---|---|---|
| ORCA05 / FOCI1.14 | Zenodo 3755721 (the year-2011 files, about 3.8 GB, kept in `<out>/_sources/orca05/`; `--drop-sources` removes them) | CC-BY-4.0 |
| eORCA025 (NOC SE-NEMO JRA55 v1) | NOC S3 zarr store, read remotely (crops only) | unstated: local testing only, do not redistribute the crops |
| ORCA2 (IPSL-CM5A-LR, CMIP5) | ESGF / CEDA, OPeNDAP for the `*_t0.nc` records, HTTPS for the fixed fields | [CMIP5 terms of use](https://pcmdi.llnl.gov/mips/cmip5/terms-of-use.html): unrestricted use, acknowledge the providers, pass the terms on when redistributing |

Extra dependencies: `zarr>=3`, `fsspec`, `aiohttp` (eORCA025) and a netCDF4
library with DAP support (ORCA2). See `utils/README.md`.
