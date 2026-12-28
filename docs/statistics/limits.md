# In-run statistics: limits and references

> **Covers:** what is refused, what is not possible, and the sources.
> **Index of the guide:** [statistics.md](../statistics.md); the sections keep their numbers over all its pages.

## §12 Limits

- A failure that the beaching hook remaps and resuspends within one call is not
  counted ([§4](clock_and_status.md)).
- Calendar windows need a calendar time axis.
- A single particle with more than a million logged events in one store is held in
  memory as one block when the rows are read or merged.
- **Endpoint samples use a linear time blend.** Even with
  `numerics.temporal_reconstruction: pchip`, endpoint samples ([§6.3](quantities_and_sums.md)) linearly
  blend the two bracketing snapshots per particle, and can differ at roundoff
  from the trajectory writer's whole-field blend. Vertical velocity `w` sampling
  is refused on sigma meshes (where vertical velocity is a dia-sigma flux), in
  runs whose layers move with the sea surface (where it is the flux through
  the moving layers) and in 2-D runs.
- **Fixed depths and the tide.** Where the layers move with the sea surface
  ([nemo/moving_layers.md](../nemo/moving_layers.md), and always with ROMS, [roms/layers.md](../roms/layers.md) §4), `z` counts from the moving
  surface, and a particle that stays in its water rises and falls in `z` with the
  tide. It therefore crosses fixed depths (`depth_bins`, `depth_edges`,
  `depth_range`, horizons) back and forth: counts of such crossings contain the
  tide. Net transports over whole tidal periods and depth bins much thicker than
  the tidal range are little affected; for shorter events use
  a tracer such as salinity instead of a depth.
- **One equation of state: TEOS-10 sigma2.** The only derived scalar is sigma2
  (`statistics.derived`, [§6.3](quantities_and_sums.md)), evaluated with Reference Salinity in place of
  Absolute Salinity under `data.ts_convention: eos80` (up to about 0.007 kg m-3
  in the Southern Ocean) or directly from Conservative Temperature and Absolute
  Salinity under `data.ts_convention: teos10`, the same for every model, and
  evaluated outside the polynomial's funnel without a warning. Salinity units in
  kg/kg are refused; any other spelling passes, so `data.ts_convention` must still be set from the model run's namelist
  or documentation (a wrong choice biases sigma2 by about 0.02 to 0.17 kg m-3).
  Another density is computed after the run from logged `prop_*`
  temperature and salinity, or read as a precomputed variable of
  `statistics.variables`. On event rows sigma2 is linear in `frac` between the
  sigma2 of the two step ends, not the sigma2 of interpolated temperature and
  salinity (a second-order difference in one step).
- **Level-set crossings in `field_events`.** `field_events` refuses fields on
  HEALPix grids (regrid to a lon-lat grid first, [§5.6](places.md)). Crossing instants `frac`
  are linear between `F0` and `F1`, so two crossings of the same value inside one
  step cancel unseen. Passes still pending at the store's last covered step are
  right-censored there, so the last `T` days of a store are not final, unless
  `time.max_age_days` closes them inside the run ([§4](clock_and_status.md)); a `field_excursions` item
  does not count the intervals still open at the store end. Analysis
  helpers on a `stream` with `sample < 1` reflect only the sampled particles.
- **Region visits and exposure (`regions`).** Occupancy is evaluated at step
  ends only, so a step that skips across a region with both ends outside is no
  visit. Because the release instant is not a step end, a stay that began by
  release has `steps_inside` one less than its duration in steps ([§6.6](regions.md)). Stays
  still open at the end of a run (and stays ended by `beached` or `outside`) are
  right-censored at `last_covered_step + 1` per job. Exposure times and return
  counts need a tracking domain larger than the region and depend on where
  `OUTSIDE` particles leave.
- **Moments at ages (`age_moments`).** `across` and `along` require lon-lat
  fields (HEALPix fields are refused); KELP does not convert field units (such
  as mean sea-surface height) into metres via local gradients. Quantization adds
  `quantum² / 12` to variances (recorded in `rounding_term`, never subtracted;
  it cancels in `diffusivity`). `diffusivity` and `davis_diffusivity` never clip
  negative values.
- **Gross crossing counts depend on `dt` in diffusive runs.** With horizontal or
  vertical diffusion (`numerics.diffusion`, including the vertical `az_*` keys) a
  particle's random walk crosses a line, a horizon or a field level many times
  while it is near it, and the finer the step, the more of these crossings are
  resolved: gross counts grow by roughly a factor √2 for every halving of `dt`.
  This holds for the aggregate crossing counts summed over the two directions,
  the per-particle `count`, the event rows, the gross horizon crossings and
  `days: 0` holds. Net counts (direction 0 minus direction 1, and the per-particle
  `net`), the first and the last crossing and the parity `count mod 2` are
  stable. Report net counts from diffusive runs.
- **`every_nth` on a gridded seed file selects stripes.** `trajectories:
  {every_nth: N}` keeps the particles whose global index is a multiple of N. On a
  seed file written as a regular grid row by row, a row length that shares a factor
  with N keeps whole columns or bands of the grid. Choose N coprime with the row
  length, sort the seeds first with `utils/sort_seeds.py`, or use `{sample: p, seed:
  s}`, which does not depend on the order of the seed file ([§10](store.md)).
- **Per-particle float64 values are bit-identical on one platform only.**
  Interpolated row properties and field values, the end record, the positions at
  ages and the `along_path` columns are equal bit for bit across thread counts,
  shards and legs on one platform, not across platforms with different math
  libraries.
- **Path lengths sum chords.** The path length of `along_path` sums the straight
  segments of the steps. With diffusion it depends on `dt` like the gross crossing
  counts: a random walk's path grows as the step is refined.
- **Contact by depth only.** Contact with the surface layer is decided by a fixed
  depth or a sampled mixed-layer depth; no density criterion is evaluated.
- **The class spread is a sampling error.** It measures the sampling of a run by its
  particles, not the variability of the flow or the errors of the forcing and the
  model ([§6.13](groups_and_classes.md)).
- **`seed_grid` and sorted seed files.** `seed_grid` declares the order of the seed
  file; a seed file sorted with `utils/sort_seeds.py` is no longer in lattice order,
  and `ftle` needs the whole lattice in one store ([§6.11](snapshots.md)). FTLE ridges are an
  indicator of stretching only.
- **Positions tables grow with particles × ages.** A positions table costs 25 bytes
  per particle and age, plus its checkpoint copy.
- **The shards digest of the weights depends on the grouping** ([§8](merging.md)): merge the
  shards of every leg the same way, or a later `legs` merge is refused. The same
  holds for the digest of the `pairs` record.
- **Pairs in diffusive and 3-D runs.** With horizontal diffusion the random walk
  adds separation at small scales, up to tens of times the length of one random
  step, which is not dispersion by the flow ([§6.14](pairs.md)). In a 3-D run pairs are
  compared by their horizontal separation only. The FSLE estimators average over
  completed intervals, so they are biased towards fast separation when many pairs
  are censored; a closed pair stays closed after a resuspension of its member.
- **Face transports are those of the trajectories, on geographic faces** ([§6.15](transports.md)).
  They are exact as bookkeeping and non-divergent only as far as the trajectories
  conserve volume; interpolated velocities do not conserve volume exactly. One pass
  includes every open stream tube: complete paths, or paths split by fate, need a
  second pass with `by: group`. The faces of the model's own grid (its edges or C-grid
  faces) are left for a later version, as are faces of a HEALPix grid. A step is
  walked as a straight segment in the chart of degrees, not along a great circle.
  A scalar axis needs the scalar in the data, a density axis a density variable.
- **The first line reached is not a stopping rule** ([§6.17](transports.md)). KELP never stops a
  particle at a line, so transport fields of the paths cut off at the final section
  are not available: the faces of a second pass split by the first line reached
  (`by: group`) still hold each particle's whole path.
- **Seeds weighted by transport carry the run's interpolated velocity** ([§6.19](velocity_and_seeds.md)),
  not the model's face transports, and the quadrature leaves the midpoint error of
  a non-uniform flow and of a bed that changes along a piece.
- **Module statuses (`surfaced`, `settled`, `retired`) in this version** ([§4](clock_and_status.md),
  [§6.4](quantities_and_sums.md)). Six item types read statuses 1–5 only and are refused before any input
  is read or output created whenever the run's modules declare `surfaced`,
  `settled` or `retired`: `field_events`, `field_excursions`, `regions`,
  `age_moments`, `along_path` and `pair_separation`. `sums` runs next to
  declared module statuses, but sums `ALIVE` particles only (both ends `ALIVE`
  for `delta_<name>`): a `SURFACED`, `SETTLED` or `RETIRED` particle is not
  summed in this version. On a crossing row of a `SURFACED` particle,
  `log_properties: [w]` carries the flow's vertical velocity `w` from the two
  step-end samples, each at the particle's depth (`z = 0` at an end where it is
  `SURFACED`).
- **Left for later versions.** Every item type and key the parser knows is active
  (nothing is held back as "not available in this version"). Not available: the
  faces of the model's own grid, faces of HEALPix grids, a mode that stops
  particles at a line, and module-status handling in the six refused item types
  and in `sums` above.

## §13 References

- Aurell, E., Boffetta, G., Crisanti, A., Paladin, G., & Vulpiani, A. (1997). Predictability in the large: an extension of the concept of Lyapunov exponent. *Journal of Physics A: Mathematical and General*, 30(1), 1-26. https://doi.org/10.1088/0305-4470/30/1/003
- Blanke, B., & Raynaud, S. (1997). Kinematics of the Pacific Equatorial Undercurrent: an Eulerian and Lagrangian approach from GCM results. *Journal of Physical Oceanography*, 27(6), 1038-1053. https://doi.org/10.1175/1520-0485(1997)027<1038:KOTPEU>2.0.CO;2
- Davis, R. E. (1991). Observing the general circulation with floats. *Deep-Sea Research Part A. Oceanographic Research Papers*, 38(Suppl. 1), S531-S571.
- Delhez, É. J. M. (2013). On the concept of exposure time. *Continental Shelf Research*, 71, 27-36. https://doi.org/10.1016/j.csr.2013.09.026
- Döös, K. (1995). Interocean exchange of water masses. *Journal of Geophysical Research: Oceans*, 100(C7), 13499-13514. https://doi.org/10.1029/95JC00337
- Froyland, G., Stuart, R. M., & van Sebille, E. (2014). How well-connected is the surface of the global ocean? *Chaos*, 24(3), 033126. https://doi.org/10.1063/1.4892530
- Gill, A. E. (1982). *Atmosphere-Ocean Dynamics*. Academic Press. https://doi.org/10.1016/s0074-6142(08)x6002-4
- Haller, G. (2015). Lagrangian coherent structures. *Annual Review of Fluid Mechanics*, 47, 137-162. https://doi.org/10.1146/annurev-fluid-010313-141322
- Haza, A. C., Özgökmen, T. M., Griffa, A., Poje, A. C., & Lelong, M.-P. (2014). How does drifter position uncertainty affect ocean dispersion estimates? *Journal of Atmospheric and Oceanic Technology*, 31(12), 2809-2828. https://doi.org/10.1175/JTECH-D-14-00107.1
- Kaplan, E. L., & Meier, P. (1958). Nonparametric estimation from incomplete observations. *Journal of the American Statistical Association*, 53(282), 457-481. https://doi.org/10.1080/01621459.1958.10501452
- Lacorata, G., Aurell, E., & Vulpiani, A. (2001). Drifter dispersion in the Adriatic Sea: Lagrangian data and chaotic model. *Annales Geophysicae*, 19(1), 121-129. https://doi.org/10.5194/angeo-19-121-2001
- Lumpkin, R., & Elipot, S. (2010). Surface drifter pair spreading in the North Atlantic. *Journal of Geophysical Research: Oceans*, 115(C12), C12017. https://doi.org/10.1029/2010JC006338
- McDougall, T. J., & Barker, P. M. (2011). *Getting started with TEOS-10 and the Gibbs Seawater (GSW) Oceanographic Toolbox*. SCOR/IAPSO WG127.
- Mitarai, S., Siegel, D. A., Watson, J. R., Dong, C., & McWilliams, J. C. (2009). Quantifying connectivity in the coastal ocean with application to the Southern California Bight. *Journal of Geophysical Research: Oceans*, 114, C10026. https://doi.org/10.1029/2008JC005166
- Roquet, F., Madec, G., McDougall, T. J., & Barker, P. M. (2015). Accurate polynomial expressions for the density and specific volume of seawater using the TEOS-10 standard. *Ocean Modelling*, 90, 29-43. https://doi.org/10.1016/j.ocemod.2015.04.002
- Vallis, G. K. (2017). *Atmospheric and Oceanic Fluid Dynamics: Fundamentals and Large-Scale Circulation* (2nd ed.). Cambridge University Press. https://doi.org/10.1017/9781107588417
