# KELP validation and performance

> **Covers:** how the tracker's correctness is established — analytical
> known-answer benchmarks, statistical and conservation checks, and
> determinism/regression guardrails — and how its performance is characterised
> in absolute terms (throughput, per-step cost, thread scaling).
> **Does not cover:** the methods being validated themselves (see
> `architecture.md`, `time_integration.md`, `diffusion.md`, `vertical.md`);
> configuration keys (see `configuration.md`).
> **Code:** `tests/test_3d_analytical.py`, `tests/test_diffusion.py`,
> `tests/test_integrators_time_aware.py`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

This document is the answer to two questions an agent or a reviewer will ask
before trusting a trajectory: *how do we know the numbers are right?* and *how
fast and how big can a run be?* The first half describes the validation
strategy — what kinds of correctness the test suite establishes and how. The
second half describes how a run's performance is measured. Neither half repeats
the methods themselves; those live in the subsystem documents linked above.
This is about the evidence that they work, and the yardsticks for how well.


## 1. Validation philosophy

Correctness in KELP is established against **known answers**, not by
inspecting plots and judging them plausible. Every claim the test suite makes
falls into one of three families, and each family is anchored to something
that can be computed independently of the code under test:

1. **Closed-form analytical trajectories.** For a handful of simple flows the
   exact particle path is known on paper — a constant velocity gives a straight
   line, a rotational flow gives a circle, a known time-dependent velocity gives
   an integrable path. The tracker is run on that flow and its output is
   compared to the formula. This is the strongest kind of test: there is a
   single right answer and the code either lands on it (to within the
   integrator's expected truncation error) or it does not.

2. **Statistical and conserved quantities.** Some behaviour has no single right
   trajectory but a right *distribution* or a right *invariant*. A cloud of
   diffusing particles must spread at a predictable rate; a particle in a steady
   incompressible flow must conserve its streamfunction. These are checked over
   an ensemble or along a path rather than point-by-point.

3. **Determinism and regression.** A great deal of the code exists in two forms
   — a readable reference path and an optimised "fused" path — and the optimised
   path is only allowed to exist because it produces *bit-identical* output.
   The same applies to restarting a run from a checkpoint and to the
   random-number generator. These tests do not check physics; they check that
   refactoring and parallelism never silently changed an answer.

A practical property of the whole suite is that it is **synthetic-data-driven**.
Almost every test builds its own small mesh and velocity field in a temporary
directory fixture — the canonical case is a 3×3 node grid of triangles centred
at (5°, 5°) with constant or analytically prescribed velocity — so the suite
runs anywhere with no external files to download. The real-mesh smoke test
(`tests/test_real_mesh.py`) exercises the readers against small committed
fixtures cut from genuine model meshes (it skips only if those files are
missing); the tests that need external model data read its place from environment
variables ([dev/testing.md](dev/testing.md)) and skip without them.


## 2. Analytical benchmarks

The analytical tests pin the *accuracy order* of the integrators: how fast the
error shrinks as the time step `dt` is reduced. They come in three flavours,
corresponding to the three things a flow can do.

**Constant velocity (linear trajectory).**
`tests/test_3d_analytical.py` builds local meshes at a range of geographic
locations — the equator, the prime meridian, the dateline, near the pole — and
prescribes a constant velocity. With constant flow the displacement per step is
exactly `Δlon ≈ U·dt / (cos(lat)·METERS_PER_DEG_LAT)` in the horizontal and
`W·dt` in the vertical, so the particle's position after any number of steps is
a closed form. Running this at several latitudes catches metric-term mistakes
(the `cos(lat)` longitude scaling) and confirms that Euler, RK2 and RK4 reproduce
a straight line exactly, which they must, since a first-order scheme is already
exact on a constant field.

**Time-dependent velocity (the time-aware test).**
A constant field cannot distinguish a first-order from a fourth-order
integrator. `tests/test_integrators_time_aware.py` therefore uses a spatially
uniform but **time-dependent** velocity whose exact trajectory is integrable,
and compares each integrator's error against that closed-form solution. This is
where the Runge–Kutta stages earn their keep: when the integrator is told about
the *next* velocity snapshot (the time-aware mode described in
`time_integration.md`), the RK2 and RK4 stages sample the flow at the correct
intermediate times and the error against the exact path collapses by more than
an order of magnitude relative to the steady-velocity step; when they are not
told, every scheme degrades to first order in time. The assertions are ratios:
the time-aware error must fall below the steady-step error by a factor of 10
(RK4) and 5 (RK2). An important ceiling is pinned elsewhere, in
`tests/test_temporal_reconstruction.py`: because the velocity between two
stored snapshots is reconstructed by **linear interpolation in time**, the
time-truncation error can be no better than `O(dt²)` no matter how high the
spatial RK order is — halving the step cuts the RK4 error by a factor of about
four, not sixteen. The fix is not a better integrator but denser snapshots, `dt`
much smaller than the snapshot spacing, or the PCHIP reconstruction, under which
RK4 separates from RK2.

In short, these tests demonstrate that the time-aware stages pay off by large
factors, while flagging that the *time* order is capped by the snapshot
interpolation. See `time_integration.md` for the stage
mechanics behind this.

**Rotational and 3-D flows with closed-form solutions.**
`tests/test_analytical_3d_benchmarks.py` and the 3-D cases in
`tests/test_3d_analytical.py` extend the same idea to flows where the path
curves and to vertical motion. A solid-body rotation traces a circle of known
radius and period, so the integrator's tendency to spiral inward or outward
(its amplitude error) is directly measurable; the 3-D cases additionally check
that vertical displacement and the layer/interface bookkeeping behave as the
geometry predicts.


## 3. Statistical and conservation checks

Some of the physics has no single correct trajectory, only a correct
*statistic* or a correct *invariant*. These tests run an ensemble, or run one
path and watch a quantity that should not change.

**Diffusion — Brownian variance growth.**
The random-walk diffusion model (see `diffusion.md`) is correct when a cloud of
particles spreads at exactly the rate the diffusivity prescribes. For a constant
horizontal diffusivity `Kh`, the displacement variance after time `t` must grow
as

$$\sigma^2 = 2\,K_h\,t.$$

`tests/test_diffusion.py` checks precisely this: it draws the per-step
displacement for a large ensemble (10⁵ particles), and asserts that the sample
variance of each component matches `2·Kh·dt` to within a few percent — a
tolerance set from the statistical error of a variance estimate over that many
samples — while the sample mean stays at zero (an unbiased kick). The
anisotropic version uses different `Kh` in the two directions and checks that
each component reproduces its own variance independently, confirming the two
axes do not leak into each other.

**Diffusion — spatially varying diffusivity.**
When `Kh` varies in space, a naive random walk would pile particles up in the
low-diffusivity regions — a well-known spurious accumulation. The
variable-diffusivity schemes carry a deterministic drift-correction term
precisely to prevent this, and the tests verify that the resulting particle
distribution has the predicted shape with no false accumulation. Several of
these distribution-shape and moment test cases were adapted from Parcels
(Delandmeter and van Sebille, 2019) to
cross-check the results against an independent implementation of the same
stochastic model. Those cross-checks are marked slow (they need a sibling
reference setup), so they are deselected from the default run.

**Vertical streamfunction conservation.**
`tests/test_downwelling_psi.py` exercises a steady two-dimensional overturning
(downwelling) cell in the vertical. Because the flow is steady and
incompressible, a streamfunction ψ exists and is constant along every particle
path — pathlines coincide with streamlines. The test integrates particles
through the cell and asserts that ψ evaluated at each particle stays bounded
near its starting value, i.e. that the vertical-velocity interpolation
(see `vertical.md`) does not inject or destroy mass. It additionally confirms
the smoother interpolation methods conserve ψ about as well as the nearest-
node fallback (least squares within 10 % of it on the coarse mesh; on the fine
one, all four stay within 0.15 % and barycentric matches least squares more
closely in depth than nearest and idw), turning a physical conservation law into
a numerical ranking.

### ROMS: output of a tidal fjord

`mesh.type: roms` was run on hourly output of Hood Canal (cells of 200 m, 30 layers, tides of 3.5 m; data: https://doi.org/10.5281/zenodo.10810102,
CC BY 4.0) and compared with an independent program that follows volume fluxes in the moving layers (after Blanke and Raynaud, 1997). 2000 particles at all depths, 23 hours,
step 60 s, positions every hour. A particle moved 1.5 km (median).

| Positions | Distance, km: median | 90 % | 99 % | Depth, m: median |
|---|---|---|---|---|
| before a particle met the coast or thin layers | 0.002 | 0.15 | 2.1 | 0.04 |
| after a cell at the coast or at the edge | 0.011 | 0.73 | 4.3 | 0.06 |
| after a cell with layers below 0.5 m | 0.010 | 0.66 | 3.7 | 0.03 |

- The computed flow through the layers plus the motion of the layers gives `w` of the files to 1 to 3 % (rms).
- Vertical mixing with `AKs` of the files keeps an evenly mixed water column even within chance (5000 particles, 23 hours).
- One idealised CROCO run (flat bottom, no coast; https://doi.org/10.5281/zenodo.3988614): 0.02 m (median) and 3.4 m (largest) from the second program after up to 9 hours.
- CROCO in the Alboran Sea (cells of 500 m, coast, steep bottom; https://doi.org/10.5281/zenodo.6827621): temperature along the tracks within 0.00006 °C (median) of the file, no record below the bottom in 20 hours.
- Files of the UCLA version and of ROMS-AGRIF were tried as synthetic files only.

The other checks, the errors against the time step and what was not tried: [roms/validation.md](roms/validation.md) §10, [roms/time_step.md](roms/time_step.md) §5.

### Readers for Oceananigans and for currents at cell centres

`mesh.type: oceananigans` and `mesh.type: lonlat_centre` were tested on synthetic files with a known answer
(`tests/test_oceananigans_reader.py`, `tests/test_lonlat_centre_mesh.py`, `tests/test_lonlat_centre_records.py`).

Both were then run on real files and compared with programs written in numpy from the user pages, which do not use KELP. These programs follow the same
method, so they check the code; the last column shows what another method gives.

| Files | Particles, time | Largest distance to the numpy program after a day | Another method after a day, 2-D for the products (median) |
|---|---|---|---|
| Copernicus Marine, Danish straits ([10.48670/moi-00010](https://doi.org/10.48670/moi-00010)), daily means | 5000, 20 days | below 1 mm | linear between the points: 0.12 km |
| Gulf of Lions ([10.48670/mds-00359](https://doi.org/10.48670/mds-00359)), w from its own dataset | 5000, 20 days | below 1 mm | 0.14 km |
| German Bight ([10.48670/moi-00054](https://doi.org/10.48670/moi-00054)), hourly | 5000, 3 days | below 1 mm | 0.13 km |
| Atlantic, GLORYS12 ([10.48670/moi-00021](https://doi.org/10.48670/moi-00021)), no w | 5000, 9 days | below 1 mm | 0.21 km |
| Oceananigans 0.120, a regional case of 60 x 60 x 15 cells with tide and shelf, layers at rest and moving | 2000, 30 days | below 1 mm | the model's own particles: 3 m at 100 to 600 m, 0.26 km on the shelf, 0.5 to 1.6 km at 5 m; with `mode.uv_vertical: linear` 3 m, 0.14 km and 25 m |

- Wet cells, layers and side lengths equal those of the files. Temperature and salinity along the tracks equal the values of the files, with
  `numerics.sample_interp: nearest` those of the layer, by default the line between the centres of the layers.
- With `mode.uv_vertical: linear` the program with the same rule and KELP differ by less than 1 mm after a day too (Oceananigans, layers at rest and moving).
- The vertical velocity from the fluxes equals that of Oceananigans to 4e-11 m/s (rms) for snapshots and to 9e-8 m/s for daily means with moving layers.
- On a tripolar grid with each of its three folds, layers at rest and moving, and on a rotated grid (own runs of version 0.120, 10 days, 1 to 3 degrees) the vertical velocity equals that of the
  model to 1e-19 m/s, also in the rows at the fold and at the seam. 4500 particles, two thirds of them released within 30 km of the fold, crossed it both ways, and backward in time all came
  back to their start, the farthest within 0.4 km after a way of 11 km (median). In a published snapshot of 1 degree ([20950679](https://zenodo.org/records/20950679)) the flow through every side at the fold equals the file.
- After 30 days the centre of the cloud of particles is at most 2.8 km from that of the model's own particles (`mode.uv_vertical: layer`).
  What `linear` changes in this test, up to 30 days, stands in [vertical/uv_in_depth.md](vertical/uv_in_depth.md) §2.1, *Cell sides*.
- 800 grains that sink 20 m a day settle in the same step as in the numpy program and lie on the floor of the moment, which the tide moves by up to 5.6 m.

### Reader for MOM6

`mesh.type: mom6` was tested on synthetic files with a known answer (`tests/test_mom6_reader.py`) and on twelve monthly means of a hindcast of the Northwest
Atlantic with 1/12 degree (Ross et al., 2023; [data](https://doi.org/10.5281/zenodo.7893386)), cut to 200 x 200 cells. 3000 particles, 60 days, 3-D:

- Particles spread evenly over the water stay so: the fifths of the column lose particles over the open edges of the cut only.
- A run back from the end points ends 0.35 m from the start (median), 203 m (90 %).
- A step of 1 hour with RK2 and one of 10 minutes with RK4 differ by 90 m after 60 days (median), 0.8 km (90 %).

The grid of the whole Earth was tried on monthly means of GFDL-CM4 (CMIP6, 1/4 degree). North of 78 N, over the Pole and over the fold of the grid, tracks end 1.1 km from those of an integration with three-dimensional
vectors after 60 days and 132 km (median). The vertical velocity from the transports agrees with that of the model (correlation 0.93 to 0.99 between 40 and 2750 m).

It was not compared with another tracker. The other checks and what was tried on synthetic files only: [mom6.md](mom6.md) §8.

### Reader for FVCOM

`mesh.type: fvcom` was tested on synthetic files with a known answer (`tests/test_fvcom_reader.py`, `tests/test_fvcom_continuity.py`) and on hourly output of three models: the NOAA forecasts for
Lake Erie and San Francisco Bay and the hindcast of the Gulf of Maine (GOM3).

- Particles spread evenly over the water of Lake Erie stay so for 47 hours; a run back from the end points ends 0.5 mm from the start (median).
- In shallow water at the shore of the Gulf of Maine particles gather, because the speeds in these files do not balance the water there.
- The vertical velocity computed from `u` and `v` has a correlation of 0.998 to 0.99999 with `omega` of the files.
- All physics modules ran on the wind, ice, temperature and salinity of the files, biofouling and regulated sinking with made-up algae and nutrients.

It was not compared with another tracker. All numbers: [fvcom.md](fvcom.md) §8.

### Reader for ICON-O

`mesh.type: icon` was tested on synthetic files with a known answer (`tests/test_icon_reader.py`) and on one monthly mean of ICON-ESM-LR (CMIP6, `historical`, `r1i1p1f1`;
235403 triangles, 64 levels). The vertical velocity that KELP computes from `uo`, `vo` agrees with the `wo` of the model: the rms difference over all wet cells is 1e-8 to 3e-8 m/s,
where `wo` itself has 4e-6 to 2e-5 m/s, on the interfaces 1 to 55. Tracks of 5000 particles on the monthly means of four months stay evenly spread over the volume for 90 days, come
back to their start when run backward (median less than 1 mm), and have the speeds of the files. With a step of one hour 21 of 5000 particles released beside the coast were led onto land in 30 days, with 5 minutes 3. More: [icon.md](icon.md) §8.

### Physics modules on the files of ICON-O, MOM6, Copernicus Marine and Oceananigans

300 particles in each model: monthly means of ICON-ESM-LR (CMIP6) and of the MOM6 regional model of the Northwest Atlantic (NWA12), daily means of a global Copernicus
Marine product, and 3-D output of a small Oceananigans run. Each module was compared with a formula or with the difference of two runs from the same
seeds, one with and one without it.

| Module | Compared with | Largest difference in the four models |
|---|---|---|
| Sinking at a given speed | depth = speed x time, 3 days | median 0.04 m of 520 to 1730 m; single particles up to 74 m where the lowest layer changes its thickness ([cgrid_modules.md](cgrid_modules.md) §2) |
| Stokes settling with T and S of the files (not MOM6) | the law with the nearest cell, linear in depth | 0.2 % |
| `dvm`, fixed band | speed and depth of the band | 0.06 m |
| `bgc_traits`, constant mortality | exponential decay | rounding |
| `windage`, `stokes` | the forcing file | 0.0001 m/s |
| `iceberg`, draft 207 m, mean over the draft | mean of 425 passive particles over the draft, and the wind law of Wagner et al. (2017a) | 0.0002 m/s |

`biofouling` and `regulated_sinking` were not run on these files: they hold no algae and no nitrate.

### MITgcm on several tiles: ECCO v4r4

The published monthly fluxes of the ECCO Version 4 Release 4 ocean state estimate (llc90, 13 tiles, layers that stretch with the sea surface;
https://doi.org/10.5281/zenodo.21479854) were tracked with KELP and with a second program that does not use KELP. The second program
computes the exact path inside each cell from the fluxes through its sides (Blanke and Raynaud, 1997; Döös et al., 2013), while KELP takes
steps of 1 h with RK4. 2000 particles started at depths of 5 to 2000 m in all oceans, near the turned joints of the tiles, and in the Arctic. The table
gives the distance between the two tracks at positions 5 days apart.

"Before" and "after" mean before and after a particle first was in a cell with a side lower than the cell itself, that is at a step of the
sea floor. 8 % of the positions are "after" in the first case and 6 % in the second. "Joint" is a joint of two tiles that are turned against each other.

| Flow | Particles | Positions | Median (km) | 90 % (km) | 99 % (km) | Largest (km) | Depth, median (m) | Depth, 90 % (m) |
|---|---|---|---|---|---|---|---|---|
| January 2010, held for 365 days | all oceans, before | 55849 | 0.27 | 1.8 | 7.7 | 94 | 0.02 | 0.13 |
| | seeds near a joint, before | 40972 | 0.31 | 2.0 | 9.0 | 275 | 0.02 | 0.15 |
| | north of 70 N, before | 37261 | 0.14 | 0.8 | 3.7 | 71 | 0.02 | 0.32 |
| | crossed a joint, before | 26363 | 0.53 | 3.2 | 14 | 275 | 0.02 | 0.18 |
| | **all, before** | 134082 | **0.23** | **1.6** | 7.2 | 275 | 0.02 | 0.17 |
| | all, after | 11918 | 0.42 | 3.2 | 62 | 1057 | 0.18 | 1.8 |
| Twelve monthly means, 180 days from 1 February 2010 | all oceans, before | 27995 | 0.16 | 1.1 | 4.1 | 42 | 0.01 | 0.06 |
| | seeds near a joint, before | 20636 | 0.17 | 1.0 | 4.4 | 125 | 0.01 | 0.07 |
| | north of 70 N, before | 19373 | 0.08 | 0.4 | 1.3 | 8 | 0.01 | 0.20 |
| | crossed a joint, before | 9938 | 0.32 | 1.8 | 7.8 | 125 | 0.01 | 0.10 |
| | **all, before** | 68004 | **0.13** | **0.9** | 3.6 | 125 | 0.01 | 0.09 |
| | all, after | 3996 | 0.15 | 1.2 | 7.8 | 42 | 0.07 | 0.81 |

- **No particle was lost**, and none stood on land or below the floor. "Crossed a joint" overlaps with the other groups.
- **Where the difference comes from.** With the geometry of KELP put into the second program, the median falls to 6 m and the 90 % value to 0.06 km
  (365 days, step of 15 min). Most of the 0.23 km is the length of a degree: KELP counts 111 120 m, the files 111 177.5 m, so the tracks are 0.1 % too fast.
- **Large distances** belong to places where the flow pulls neighbouring particles apart. The six largest lie in fast tropical currents at 10 to 44 m depth.
- **The comparison sees errors.** With the layers taken at rest (`mesh.moving_layers: off`) the 90 % value of the first case is 9.1 km instead of 1.6 km. With the sign of
  the flow reversed at the turned joints, the median of the particles that crossed one is 207 km instead of 0.53 km.
- **Time step.** The error halves with the step; the table for steps of 30 min to 4 h stands in [mitgcm/ecco_v4r4.md](mitgcm/ecco_v4r4.md) §12.
- Vertical velocity, temperature, salinity, sinking and the random walk on these files: [mitgcm/validation.md](mitgcm/validation.md) §9.

### The model's vertical diffusivity on real grids

No published output was found that holds both the currents and a vertical diffusivity of MITgcm, MOM6, Oceananigans or a product at cell centres, or that holds them on HEALPix. `numerics.diffusion.var_az` was
therefore run on the grids and files of these models with the diffusivity of another one: the January mean of `difvho` of ICON-ESM-LR (CMIP6, `historical`, 1995-2014), from the nearest water column,
written on the interfaces of each grid. The water stands still, so the depths have a known answer.

- **Columns:** 4000 particles start at 40 m in each of six water columns, with diffusivities at 60 m between 3e-6 and 0.16 m²/s. After two days (steps of 30 min) their depths are compared with the diffusion equation of the
  column, solved by finite volumes without KELP. The table gives the largest of the six Kolmogorov-Smirnov distances; the limit at the 1 % level is 0.026.
- **Even spread:** about 20000 particles spread evenly from the surface to the sea floor must stay even. The table gives chi-square per degree of freedom over 20 equal parts of the depth (1 is expected; 1.9 is the 1 % limit).

| Grid | Largest distance | Even spread | Sea floor in the test of the even spread |
|---|---|---|---|
| MITgcm: ECCO v4r4, 13 tiles, partial cells, `moving_layers: rstar` | 0.016 | 1.02 | 20 to 146 m |
| MOM6: a cut-out of the Northwest Atlantic (NWA12) | 0.017 | 0.44 | 15 to 150 m |
| Oceananigans: a regional case of our own, partial cells | 0.016 | 0.34 | 15 to 149 m |
| Copernicus Marine: a cut-out of the global daily product | 0.018 | 0.62 | 212 to 4738 m |
| HEALPix: nside 64, dual mesh | 0.015 | 1.06 | the whole ocean |

No particle of the columns was lost, and none passed the sea floor. This checks the grids, the partial cells and the kick; the names and units that each model writes were checked on synthetic files only.

### FESOM 1.4: physics modules, streams and vertical mixing

`mesh.type: fesom14` was tested on synthetic files with known answers (`tests/test_fesom14_streams.py`, `tests/test_fesom14_var_az.py`, `tests/test_fesom14_pure_ice.py`, `tests/test_fesom14_column_runs.py`, `tests/test_column_mean_levels.py`) and on published CMIP6 output of AWI-CM-1-1-LR (experiment `hist-1950`, member `r1i1p1f2`, 2005: monthly currents, temperature and salinity, daily sea ice), together with hourly ERA5 wind and waves from a reanalysis, compared against a direct calculation from the files that does not use KELP:

- **Pure sea ice (`mode: pure`):** 300 particles moved with the ice for 60 days differed from the ice speed in the files by 0.0004 m/s (median), at a mean speed of 0.12 m/s.
- **Two-state sea ice (`mode: two_state`):** particles that froze into the ice differed by 0.0015 m/s while frozen in.
- **Surface debris with wind and waves (30 days):** the end point of a day differed by 4 m (median) out of 24 km.
- **Icebergs (800 m long, open water):** with a step of 1 hour, 31 m out of 16 km a day; with a step of 6 hours and hourly wind, 350 m a day because a 6-hour step is too long for hourly wind.
- **Surface oil evaporation (10 days):** within 1 % of Fingas (2004) computed from the temperature in the files.
- **Sediment resuspension (`buoyancy.resuspend`):** the grains lifted off the bed were exactly those over whose bed the current passed the threshold.
- **Vertical mixing (`numerics.diffusion.var_az`):** with a synthetic diffusivity field on this mesh and water at rest, the depths of 4000 particles in each of 6 columns followed the diffusion equation, and evenly spread particles stayed even. No published FESOM 1.4 output with `Kv` is known to us.

### The sea bed as a wall on real model output

14-day 3-D runs comparing the cell-bed wall rule ([vertical/bounds.md](vertical/bounds.md) §4) against clamping to the nearest node's depth:

| Output | Particles | Lifted > 100 m within an hour (nearest-node clamp / cell-bed wall) | Records below the bed of the cell (nearest-node clamp / cell-bed wall) |
|---|---|---|---|
| global FESOM2 run | 2000 near the bed | 16 / 0 | 7.1 % / 0 |
| the same, with random kicks (`Kh` 10 m² s⁻¹, `A_z` 10⁻³ m² s⁻¹) | the same 2000 | 21 / 0 | 7.7 % / 0 |
| the same, sinking at 0.2 mm/s, `bed_outcome: to_settled` | the same 2000 | 13 / 0 | 11.8 % / 0 |
| the same, sinking at 0.2 mm/s, `bed_outcome: clamp_alive` | the same 2000 | 32 / 0 | 23.9 % / 0 |
| global FESOM2 run | 40,000 everywhere | 9 / 0 | 0.36 % / 0 |
| AWI-CM-1-1-LR (FESOM 1.4, CMIP6 `hist-1950`) | 5000 within 50 m of the bed | 4 / 0 | 2.8 % / 0 |
| the FESOM2 run on HEALPix pixels | 5000 within 50 m of the bed | 34 / 0 | 3.6 % / 0 |

With the clamp to the nearest node 402 of the 1186 settled particles lay below the bed of their cell, the deepest by 1420 m; with the wall all 1271 lie on it. A particle on the line between two cells is counted with the deeper one, as the run does.

In the run with 40,000 particles, 99 % ended at the same place under both rules. At the end of 14 days, 1 of 5000 particles on HEALPix and 5 of 5000 on FESOM 1.4 rested in a corner of the bed for more than a day (none of 42,000 on FESOM2). On NEMO, MITgcm, Oceananigans, ICON-O, and Copernicus Marine products every track was unchanged; on MOM6 one of 3000 changed (a particle that had lain below the floor for good).


## 4. Determinism and regression

The third family of tests protects answers across change. They are what makes it
safe to optimise: any rewrite that alters a trajectory by even one bit fails
loudly.

**Fused vs unfused bit-identity.**
Euler, RK2 and RK4 exist as a readable "unfused" path and, for the most used
options, as an optimised "fused" path in one kernel (see `time_integration.md`). The fused
path is only justified if it is numerically indistinguishable from the
reference. Regression tests run both on the same inputs and assert the
trajectories are **bit-identical**, which also nails down summation order — a
subtle source of last-bit drift when a loop is reorganised for speed.

**Restart reproducibility.**
A run can be checkpointed and resumed (see `io_and_time.md`). The contract is
that resuming from step *N* and continuing produces exactly the same
trajectory, bit-for-bit, as a single uninterrupted run. This is tested directly
and is non-trivial because it requires every piece of evolving state — particle
positions, the wet-streak counter for beaching, and the random-number stream —
to be captured and restored faithfully.

**Counter-based RNG determinism.**
The diffusion kick uses a *counter-based* random-number generator: every draw is
a pure function of `(seed, realization_id, particle_index, step_index,
component)` rather than a running stream (see `diffusion.md`). The tests in
`tests/test_diffusion.py` verify the consequences of that design — identical
inputs give identical draws; and changing any one key changes the draw. From
that follows, by construction, the most important property: the result is
**independent of thread count and execution order**, because each draw depends
only on its key. Tests run the draws, the column step of the modules and the
random walk in depth on cell sides with different numbers of threads and compare
the bits;
on a HEALPix store runs with 1 to 64 threads were identical (`healpix.md`). This
is what lets diffusion run on many threads and still reproduce the
single-threaded answer exactly. The same property is what makes restart reproducibility above possible:
resuming at `step_index = N` regenerates the identical continuation.

Together these guardrails are why the performance work in the next section is
allowed to exist — the optimised and parallel paths are held to the standard of
producing the reference answer unchanged.


**Agreement with the Fortran tracker.** KELP began as a port. With 10 particles and 10 Euler steps of 3600 s, forward and
backward runs agreed with the Fortran program to 0.6 mm while both used 111 300 m per degree of latitude. KELP now uses
111 120 m per degree, so that comparison is skipped in the suite: the constant alone moves a particle by about 11.6 m in
2 h at 1 m/s. Details: [dev/fortran_reference.md](dev/fortran_reference.md).

## 5. Performance characterisation

Performance is reported in **absolute terms** — how many particle-updates per
second, how long a step takes, how peak memory grows, and how the work scales
with the number of threads. There is no comparison to any other tool; the
numbers stand on their own as a description of what a run will cost.

**What is measured.** Performance is characterised by a few quantities:

- **Wall time** — the total elapsed time of a run, what a user actually waits.
- **Particle-loop time** — the time spent purely in the per-step particle loop,
  measured separately from the one-time startup.
- **Per-step cost** — the loop time per step, in milliseconds; `--verbose`
  breaks it into the orchestration phases `io` (snapshot read and blend),
  `step` (the integrator, incl. its nearest-node and containment searches),
  `beach` (when beaching is on), `stat` (with a `statistics:` section) and `rec` (record writing) — the phases inside
  a fused kernel are not separable.
- **Throughput** — particle-updates per second, derived from the above.
- **Peak memory** — the high-water resident set, which scales with mesh size and
  particle count and determines whether a run fits on a node.

`kelp run --verbose` reports per-step milliseconds and a first-25%/last-25%
slowdown comparison; the absolute cost model, per-particle kernel costs, and
sizing recipes live in `performance.md`.

**Why startup is separated from the loop.** A run has a large fixed cost paid
exactly once: loading and indexing the mesh (building the search structure for
an 11-million-node global mesh takes seconds) and compiling the Numba kernels on
their first call (the JIT warm-up). On a short run with few particles this fixed
cost *dominates the wall clock* and would completely mask the per-step loop
behaviour — a 100-particle benchmark could spend almost all of its wall time in
mesh load and report a meaningless "throughput". Isolating the loop time
(the tracking-phase step time, with the first few steps dropped as warm-up —
`benchmarks/single_node/run_bench.py` reports the mean of the final five) measures the
thing that actually grows with particle count and step count, which is the
quantity that matters for scaling up a campaign. Timing should warm the JIT
before measuring and skip the initial steps to keep startup out of the measured
loop.

**Thread scaling.** The particle loop is the parallel hot path — a Numba
`prange` over particles — so scaling is characterised by sweeping the thread
count (`NUMBA_NUM_THREADS`) and recording loop time at each setting. The loop time falls as
threads are added (more particles processed in parallel); the **per-record
output writing does not scale** with threads, since it is a serial,
I/O-bound append to the trajectory file. The practical consequence is that on a
write-heavy configuration (frequent output records) the writer can become the
bottleneck even as the compute loop keeps getting cheaper, so throughput is best
read together with the output cadence, not in isolation.

The specific numbers — milliseconds per step on a given CPU, particles per
second at each thread count, peak RSS — depend on the machine, the mesh, and the
thread allocation; the measured rows kept in this repository are in
`performance.md` and `benchmarks/`, the full campaign logs live with the
campaigns. What lives here is the *methodology*: the quantities
above, the separation of startup from loop, and the thread sweep.

### Where a step spends its time

A step does two interpolations, and they cost very differently:

- **Spatial interpolation** — evaluating the velocity *at each particle's
  position* (the least-squares plane fit over the elements around the nearest
  node). This is irreducibly **per particle**: a particle sits at an arbitrary
  continuous point, not at a mesh node, so the interpolation *is* the act of
  evaluating there — it cannot be precomputed once for the whole field. Its cost
  scales with the particle count.
- **Temporal interpolation** — blending the velocity field between two file
  snapshots to get the field "now". This is a **whole-field** operation: on a
  global mesh it touches tens of millions of elements and nodes, independent of
  how many particles there are.

Which one dominates depends on the ratio of particle count to mesh size. With a
*small* cloud on a *large* mesh, materialising the entire blended field every
step — only to read a few thousand values out of tens of millions — is the
overwhelming cost; the per-particle work is milliseconds. With a *dense* cloud
that covers the mesh (a particle in most elements), the per-particle spatial
fits dominate and the whole-field blend is amortised over many reads.

KELP blends the field **lazily**: each field component is interpolated only
when something reads it, and the fused horizontal kernels blend just the elements
a particle actually touches, inline, rather than building the whole field first.
This automatically picks the right strategy — it blends almost nothing for a
small cloud, and degrades to roughly the materialised cost (but parallel) for a
dense one. The change is exact: trajectories are bit-identical with and without
it.

The effect, measured on one HPC node at 128 threads (loop time only, same code
otherwise, results bit-identical) — illustrative, not a fixed benchmark, and not
recorded in this repository beyond this table:

| configuration | particles | regime | loop speedup |
|---|---|---|---|
| Arctic 2D, full global mesh, 2400 steps | 1 000 | field-blend bound | ~85× |
| Arctic 2D (Fram / pole), full mesh, 1 year | 1 000 | field-blend bound | ~10–13× |
| Arctic 3D, full mesh, T/S sampled | 1 000 | field-blend bound | ~8× |
| Svalbard 3D regional, T/S sampled | 1 000 | field-blend bound | ~7× |
| Arctic 2D, whole-ocean seeding | 1 000 000 | particle-loop bound | ~1.2× |
| coastal regional meshes (small) | 1 000 | small mesh | ~1.0–1.3× |

The pattern is the point, not the exact factors: the speedup is large exactly
where the whole-field temporal blend dominated the step (a few particles on a big
mesh with temporal interpolation), and near one where the per-particle loop
dominates (a million particles) or the mesh is small enough that blending it is
already cheap.


## 6. Running the checks

The correctness suite is fast and self-contained:

```bash
python -m pytest tests/          # synthetic data, no external files needed
```

The default selection runs the analytical, statistical, determinism, and
regression tests described above. The slow suites (comparisons with Parcels and with
real model output, long validations of single modules) are run separately:

```bash
python -m pytest tests/ -m slow
```

The real-mesh smoke test (`tests/test_real_mesh.py`) runs on committed fixtures;
the tests on real model output skip unless an environment variable names the data
([dev/testing.md](dev/testing.md)), so a clean checkout still gets a green run.

For run timing, use `kelp run --verbose`, which prints per-step milliseconds
and a first-25%/last-25% slowdown comparison. The cost model, thread-scaling
guidance, and sizing recipes are in `performance.md`.

## 7. References

- Blanke, B., & Raynaud, S. (1997). Kinematics of the Pacific Equatorial Undercurrent: an Eulerian and Lagrangian approach from GCM results. *Journal of Physical Oceanography*, 27(6), 1038-1053. https://doi.org/10.1175/1520-0485(1997)027<1038:KOTPEU>2.0.CO;2
- Delandmeter, P., & van Sebille, E. (2019). The Parcels v2.0 Lagrangian framework: new field interpolation schemes. *Geoscientific Model Development*, 12(8), 3571-3584. https://doi.org/10.5194/gmd-12-3571-2019
- Döös, K., Kjellsson, J., & Jönsson, B. (2013). TRACMASS - a Lagrangian trajectory model. In *Preventive Methods for Coastal Protection* (pp. 225-249). Springer. https://doi.org/10.1007/978-3-319-00440-2_7
