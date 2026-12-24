# NEMO: validation and test data

> **Covers:** validation against ORCA05, eORCA025, and ORCA2 output, moving layers against SalishSeaCast output, the Earth-radius scaling factor, and how to download the public test crops.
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
- **Moving layers** are compared with model output below. `tests/test_moving_layers_*.py` test
  them on synthetic grids, `test_eorca025_moving_layers` on eORCA025.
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

### Moving layers against model output

**Data.** SalishSeaCast (model results v21-11, grid v21-08; SalishSeaCast Project Contributors and The University of British
Columbia), a NEMO model of the Salish Sea: a cut-out of 150 x 150 cells and 40 levels in the Strait of Georgia with the mouth of the Fraser River, hourly means of 4 to 6 June
2023. The tide changes the thickness of the columns between 0.52 and 1.38 times that at rest.

**Test.** 4000 particles at each of 1, 5, 20, 50 and 100 m, 48 h, RK4, step 300 s, no diffusion. The reference is a
calculation written without KELP: it moves the particles in cells and levels with the model's *own* vertical velocity and
the thickness of the moment. The table gives the distance to it, median and 90th percentile over the 11 674 particles that
stay in the cut-out in all runs:

| after | layers at rest: horizontal (km) | layers at rest: depth (m) | moving layers: horizontal (km) | moving layers: depth (m) |
|---|---|---|---|---|
| 1 h | 0.001 / 0.050 | 0.21 / 0.44 | 0.000 / 0.001 | 0.001 / 0.005 |
| 6 h | 0.037 / 0.60 | 0.47 / 1.5 | 0.001 / 0.017 | 0.004 / 0.12 |
| 12 h | 0.12 / 1.6 | 0.50 / 3.8 | 0.002 / 0.12 | 0.013 / 0.65 |
| 24 h | 0.70 / 5.5 | 1.9 / 12 | 0.027 / 1.6 | 0.15 / 5.3 |
| 48 h | 2.8 / 17 | 5.3 / 28 | 0.65 / 10 | 1.6 / 21 |

After about a day neighbouring paths separate by themselves, and the 90th percentile grows for this reason too.

**Vertical velocity.** On the same data the root mean square difference to the model's W is 1.9e-6 m/s with
`nemo_side_thickness: layer`, 1.7e-5 m/s with `column` and 1.1e-4 m/s with layers at rest; the model's W itself is
3.1e-3 m/s. With the `column` rule the median distance after 12 h is 0.005 km and 0.035 m.

**What the test cannot show.** The reference uses the same u, v, `e3t` and side rule as KELP. It does not test the side
rule itself, nor the error that comes from hourly means. The salinity along the paths does not separate the variants
after half a day, because the model mixes the water and the particles are not mixed.

**Open ocean.** On cut-outs of eORCA025 (monthly means, 30 days) the runs with moving layers and with layers at rest end
less than 0.4 km apart in the median, and up to 5 km at the 90th percentile.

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
| SalishSeaCast (not fetched by the script) | ERDDAP server of the project, <https://salishsea.eos.ubc.ca/erddap> | Apache 2.0 |
| ORCA2 (IPSL-CM5A-LR, CMIP5) | ESGF / CEDA, OPeNDAP for the `*_t0.nc` records, HTTPS for the fixed fields | [CMIP5 terms of use](https://pcmdi.llnl.gov/mips/cmip5/terms-of-use.html): unrestricted use, acknowledge the providers, pass the terms on when redistributing |

Extra dependencies: `zarr>=3`, `fsspec`, `aiohttp` (eORCA025) and a netCDF4
library with DAP support (ORCA2). See `utils/README.md`.
