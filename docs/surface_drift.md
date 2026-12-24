# Surface drift (`modules.windage`, `modules.stokes`): start here

> **Covers:** the two modules (built-in ids `35` and `36`), which one to take, the sources, and the index of the pages of
> this guide.
> **Does not cover:** auxiliary streams, their readers, clocks and units ([aux_streams.md](aux_streams.md)), general run
> configuration ([configuration.md](configuration.md)), the step loop ([architecture.md](architecture.md)), contracts for
> authors of modules ([dev/engine.md](dev/engine.md)).
> **Code:** `src/kelp/modules/windage.py:Windage`, `src/kelp/modules/stokes.py:Stokes`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

Two built-in physics modules add horizontal surface-drift velocity terms to the ocean velocity at every Runge–Kutta stage:

- **`windage`**: direct air drag on the emerged part of a floating object — a fraction `α` of the 10-m wind, tapered with
  depth below the sea surface. An ocean model's velocity holds the wind-driven current of the water, not this push on the
  object above the water line.
- **`stokes`**: wave-induced Stokes drift, which an Eulerian-mean ocean velocity does not contain — either from a wave
  product's surface Stokes vector, significant wave height, and mean wave period with a depth profile (Phillips by
  default), or, when requested explicitly in a 2-D run, as a fixed fraction of the 10-m wind.

Both read their wind and wave fields from auxiliary forcing streams (`data.aux_streams`), so another wind or wave product
is a change of the configuration. Runs where every added term is zero (`α = 0` or `u_s0 = 0`) give the trajectories of the
ocean-only run bit for bit in both time directions.

**To set up a run:** copy `examples/config_surface_drift.yaml`, set the paths, and read what `kelp info` prints.

| Question | Page |
|---|---|
| Recipes (reanalysis wind, wave product, wind on the run's mesh), every key, refusals, other modules, sea ice | [surface_drift/setup.md](surface_drift/setup.md): §2, §3, §4.3, §4.4 |
| Equations, depth profiles, what a floating object needs in 3-D, coupled wave models, backward runs | [surface_drift/physics.md](surface_drift/physics.md): §1, §5 |
| Missing wind or waves, the strip along the coast without data | [surface_drift/missing_data.md](surface_drift/missing_data.md): §4 to §4.2 |
| What is in the output, restarts, shards, `kelp info` | [surface_drift/output.md](surface_drift/output.md): §6 |
| Sources | this page: §7 |

The sections keep their numbers over all pages.

## 7. References

- Breivik, Ø., & Christensen, K. H. (2020). A combined Stokes drift profile under swell and wind sea. *Journal of Physical Oceanography*, 50(10), 2819-2833. https://doi.org/10.1175/JPO-D-20-0087.1
- Breivik, Ø., Bidlot, J.-R., & Janssen, P. A. E. M. (2016). A Stokes drift approximation based on the Phillips spectrum. *Ocean Modelling*, 100, 49-56. https://doi.org/10.1016/j.ocemod.2016.01.005
- Breivik, Ø., Janssen, P. A. E. M., & Bidlot, J.-R. (2014). Approximate Stokes drift profiles in deep water. *Journal of Physical Oceanography*, 44(9), 2433-2445. https://doi.org/10.1175/JPO-D-14-0020.1
- Dagestad, K.-F., & Röhrs, J. (2019). Prediction of ocean surface trajectories using satellite derived vs. modeled ocean currents. *Remote Sensing of Environment*, 223, 130-142. https://doi.org/10.1016/j.rse.2019.01.001
- Dagestad, K.-F., Röhrs, J., Breivik, Ø., & Ådlandsvik, B. (2018). OpenDrift v1.0: a generic framework for trajectory modelling. *Geoscientific Model Development*, 11(4), 1405-1420. https://doi.org/10.5194/gmd-11-1405-2018
- De Dominicis, M., Pinardi, N., Zodiatis, G., & Lardner, R. (2013). MEDSLIK-II, a Lagrangian marine surface oil spill model for short-term forecasting – Part 1: Theory. *Geoscientific Model Development*, 6(6), 1851-1869. https://doi.org/10.5194/gmd-6-1851-2013
- Durgadoo, J. V., Biastoch, A., New, A. L., Rühs, S., Nurser, A. J. G., Drillet, Y., & Bidlot, J.-R. (2021). Strategies for simulating the drift of marine debris. *Journal of Operational Oceanography*, 14(1), 1-12. https://doi.org/10.1080/1755876X.2019.1602102
- Onink, V., Wichmann, D., Delandmeter, P., & van Sebille, E. (2019). The role of Ekman currents, geostrophy, and Stokes drift in the accumulation of floating microplastic. *Journal of Geophysical Research: Oceans*, 124(3), 1474-1490. https://doi.org/10.1029/2018JC014547
- Rühs, S., van den Bremer, T., Clementi, E., Denes, M. C., Moulin, A., & van Sebille, E. (2025). Non-negligible impact of Stokes drift and wave-driven Eulerian currents on simulated surface particle dispersal in the Mediterranean Sea. *Ocean Science*, 21(1), 217-240. https://doi.org/10.5194/os-21-217-2025
- Sutherland, G., Chang, K.-H., & Pestieau, P. (2024). Revisiting the leeway of shipping containers: a case study of the M/V Zim Kingston incident. *Ocean Dynamics*, 74(3), 237-249. https://doi.org/10.1007/s10236-024-01600-3
- van der Mheen, M., Pattiaratchi, C., Cosoli, S., & Wandres, M. (2020). Depth-dependent correction for wind-driven drift current in particle tracking applications. *Frontiers in Marine Science*, 7, 305. https://doi.org/10.3389/fmars.2020.00305
- Wagner, T. J. W., Eisenman, I., Ceroli, A. M., & Constantinou, N. C. (2022). How winds and ocean currents influence the drift of floating objects. *Journal of Physical Oceanography*, 52(5), 907-916. https://doi.org/10.1175/JPO-D-20-0275.1
