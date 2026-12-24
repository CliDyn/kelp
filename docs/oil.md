# Oil spills (`modules.oil`): start here

> **Covers:** what the module does (built-in id `37`, version `"1"`), what the status of a parcel means, the sources, and
> the index of the pages of this guide.
> **Does not cover:** the setup of auxiliary forcing streams ([aux_streams.md](aux_streams.md)), depth profiles of the
> Stokes drift ([surface_drift.md](surface_drift.md)), in-run statistics in general ([statistics.md](statistics.md)),
> contracts of the engine and the drivers ([dev/engine.md](dev/engine.md), [dev/backends.md](dev/backends.md)).
> **Code:** `src/kelp/modules/oil.py:Oil`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

The `oil` module (`kelp.modules.oil`) tracks oil parcels that start as a floating surface slick, evaporate (by a
logarithmic law, a wind-driven bulk law, or seven boiling-point fractions from an oil record), drift under
currents, wind, waves, and sea ice, and — in 3-D runs — are entrained by breaking waves into buoyant subsurface droplets
that rise back to the surface. It runs either with fixed oil properties (`rho_kgm3`, `mu_pas`, `sigma_ow`) or with a JSON
oil record file that supplies temperature-dependent density and viscosity, weathering viscosity growth, water-in-oil
emulsification, and (under `evaporation: fractions`) boiling-point cuts and composition-dependent density.

**To set up a run:** copy `examples/config_oil_3d.yaml`, set the paths, and read what `kelp info` prints.

| Question | Page |
|---|---|
| Which keys and which wind, wave and ice fields; 2-D or 3-D; backward runs, restarts, other modules | [oil/setup.md](oil/setup.md): §4, §6 |
| How evaporation, entrainment by waves, droplet size, rise and drift are computed, what is left out | [oil/physics.md](oil/physics.md): §2 to §2.5, §2.7, §2.8 |
| Properties of a real oil from a record file: density, viscosity, emulsion | [oil/records.md](oil/records.md): §2.6 |
| How much oil is afloat, submerged, stranded, evaporated: the mass budget, statistics by mass | [oil/mass_budget.md](oil/mass_budget.md): §3 |
| What is in the output, `kelp info`, samples that could not be used | [oil/output.md](oil/output.md): §5, §7 |
| What a status means; sources | this page: §1, §8 |

The sections keep their numbers over all pages.

## 1. What a particle is and what its status means

Each tracked particle is a parcel of oil carrying a mass `oil_mass` (kg). Its
`status` and `failure_reason` distinguish where the parcel sits in the spill:

| Status (code) | Reason (code) | Physical meaning |
|---|---|---|
| `NOT_RELEASED` (`4`) | `NONE` (`0`) | Allocated before its delayed release step; holds its release `oil_mass` in the budget and does not move or weather. |
| `SURFACED` (`6`) | `SURFACE_HIT` (`3`) | Part of the surface slick at depth `z = 0`. Subject to evaporation, emulsification (with a record), wind drag, Stokes drift at `z = 0`, sea-ice drift (`ice_ramp: true`), breaking-wave entrainment (3-D), and coastal beaching. |
| `ALIVE` (`1`) | `NONE` (`0`) | A submerged oil droplet in the water column (3-D runs with `entrainment: true` only). Carries a droplet diameter `oil_d` in `[1e-6 m, d_o]`, rises by buoyancy, moves with the 3-D current, vertical diffusion (`A_z`), horizontal diffusion, and Stokes drift at depth `z`, and feels neither wind drag nor sea ice. Reaches `z = 0` to rejoin the slick (`SURFACED` / `SURFACE_HIT`). |
| `BEACHED` (`2`) | `NONE` (`0`) | Stranded at the coast (from either `SURFACED` or `ALIVE`; on C-grid meshes via `criteria: [on_failure]`, [oil/setup.md](oil/setup.md) §6.5). Immobile and no longer weathers; keeps its remaining `oil_mass`, so the stranded mass is an upper limit ([oil/mass_budget.md](oil/mass_budget.md)). Core resuspension is refused while beaching is enabled (`numerics.beaching.resuspension` must be `never`), because resuspending a stranded slick would return it to `ALIVE` without a droplet diameter. |
| `OUTSIDE` (`3`) | `OUT_OF_BOUNDS` (`2`) or `INTERPOLATION_FAILED` (`1`) | Left the mesh domain, reached land on a C-grid mesh without beaching ([oil/setup.md](oil/setup.md) §6.5), or failed velocity/wind interpolation. Keeps its last `oil_mass`. |
| `EXPIRED` (`5`) | `NONE` (`0`) | Retired at `time.max_age_days` (when configured). Keeps its last `oil_mass`. |

All releases must start at the sea surface (`z = 0`): any seed row with a
non-zero depth is refused before output in both 2-D and 3-D runs. When
`vertical: true`, the mesh's top interface must also lie at the sea surface
(`z_levels[0] == 0`).

## 8. References

- ADIOS Oil Database (`adios_db` schema), NOAA Office of Response and Restoration. https://adios.orr.noaa.gov/
- Brandvik, P. J., Resby, J. L. M., Daling, P. S., Leirvik, F., & Fritt-Rasmussen, J. (2010). *Meso-scale weathering of oil as a function of ice conditions. Oil properties, dispersibility and in situ burnability of weathered oil as a function of time*. Oil in Ice JIP Report No. 19, SINTEF Report A15563.
- Carter, D. J. T. (1982). Prediction of wave height and period for a constant wind velocity using the JONSWAP results. *Ocean Engineering*, 9(1), 17-33. https://doi.org/10.1016/0029-8018(82)90042-7
- De Dominicis, M., Pinardi, N., Zodiatis, G., & Lardner, R. (2013). MEDSLIK-II, a Lagrangian marine surface oil spill model for short-term forecasting – Part 1: Theory. *Geoscientific Model Development*, 6(6), 1851-1869. https://doi.org/10.5194/gmd-6-1851-2013
- Delvigne, G. A. L., & Sweeney, C. E. (1988). Natural dispersion of oil. *Oil and Chemical Pollution*, 4(4), 281-310. https://doi.org/10.1016/S0269-8579(88)80003-0
- Fingas, M. F. (2004). Modeling evaporation using models that are not boundary-layer regulated. *Journal of Hazardous Materials*, 107(1-2), 27-36. https://doi.org/10.1016/j.jhazmat.2003.11.007
- Johansen, Ø. (2000). DeepBlow – a Lagrangian plume model for deep water blowouts. *Spill Science & Technology Bulletin*, 6(2), 103-111. https://doi.org/10.1016/S1353-2561(00)00042-6
- Johansen, Ø., Reed, M., & Bodsberg, N. R. (2015). Natural dispersion revisited. *Marine Pollution Bulletin*, 93(1-2), 20-26. https://doi.org/10.1016/j.marpolbul.2015.02.026
- Jones, R. K. (1997). A simplified pseudo-component oil evaporation model. *Proceedings of the 20th Arctic and Marine Oilspill Program (AMOP) Technical Seminar*, Environment Canada, 43-61.
- Lehr, W., Jones, R., Evans, M., Simecek-Beatty, D., & Overstreet, R. (2002). Revisions of the ADIOS oil spill model. *Environmental Modelling & Software*, 17(2), 189-197. https://doi.org/10.1016/S1364-8152(01)00064-0
- Li, Z., Spaulding, M. L., & French-McCay, D. (2017). An algorithm for modeling entrainment and naturally and chemically dispersed oil droplet size distribution under surface breaking wave conditions. *Marine Pollution Bulletin*, 119(1), 145-152. https://doi.org/10.1016/j.marpolbul.2017.03.048
- Li, Z., Spaulding, M., French McCay, D., Crowley, D., & Payne, J. R. (2017). Development of a unified oil droplet size distribution model with application to surface breaking waves and subsea blowout releases considering dispersant effects. *Marine Pollution Bulletin*, 114(1), 247-257. https://doi.org/10.1016/j.marpolbul.2016.09.008
- Lyman, W. J., Reehl, W. F., & Rosenblatt, D. H. (1982). *Handbook of Chemical Property Estimation Methods: Environmental Behavior of Organic Compounds*. McGraw-Hill, New York.
- Mackay, D. (1980). Oil spill processes and models. Environment Canada Report EE-8.
- Mackay, D., & Matsugu, R. S. (1973). Evaporation rates of liquid hydrocarbon spills on land and water. *The Canadian Journal of Chemical Engineering*, 51(4), 434-439. https://doi.org/10.1002/cjce.5450510407
- Mooney, M. (1951). The viscosity of a concentrated suspension of spherical particles. *Journal of Colloid Science*, 6(2), 162-170. https://doi.org/10.1016/0095-8522(51)90036-0
- Nordam, T., Beegle-Krause, C. J., Skancke, J., Nepstad, R., & Reed, M. (2019a). Improving oil spill trajectory modelling in the Arctic. *Marine Pollution Bulletin*, 140, 65-74. https://doi.org/10.1016/j.marpolbul.2019.01.019
- Nordam, T., Kristiansen, R., Nepstad, R., van Sebille, E., & Booth, A. M. (2023). A comparison of Eulerian and Lagrangian methods for vertical particle transport in the water column. *Geoscientific Model Development*, 16, 5339-5363. https://doi.org/10.5194/gmd-16-5339-2023
- Nordam, T., Nepstad, R., Litzler, E., & Röhrs, J. (2019b). On the use of random walk schemes in oil spill modelling. *Marine Pollution Bulletin*, 146, 631-638. https://doi.org/10.1016/j.marpolbul.2019.07.002
- Reed, M. (1989). The physical fates component of the natural resource damage assessment model system. *Oil and Chemical Pollution*, 5(2-3), 99-123. https://doi.org/10.1016/S0269-8579(89)80009-7
- Reed, M., Turner, C., & Odulo, A. (1994). The role of wind and emulsification in modelling oil spill and surface drifter trajectories. *Spill Science & Technology Bulletin*, 1(2), 143-157. https://doi.org/10.1016/1353-2561(94)90022-1
- Riazi, M. R. (2005). *Characterization and Properties of Petroleum Fractions*. ASTM Manual Series MNL50, ASTM International. https://doi.org/10.1520/MNL50_1ST-EB
- Röhrs, J., Dagestad, K.-F., Asbjørnsen, H., Nordam, T., Skancke, J., Jones, C. E., & Brekke, C. (2018). The effect of vertical mixing on the horizontal drift of oil spills. *Ocean Science*, 14(6), 1581-1601. https://doi.org/10.5194/os-14-1581-2018
- Roquet, F., Madec, G., McDougall, T. J., & Barker, P. M. (2015). Accurate polynomial expressions for the density and specific volume of seawater using the TEOS-10 standard. *Ocean Modelling*, 90, 29-43. https://doi.org/10.1016/j.ocemod.2015.04.002
- Sharqawy, M. H., Lienhard, J. H., & Zubair, S. M. (2010). Thermophysical properties of seawater: a review of existing correlations and data. *Desalination and Water Treatment*, 16, 354-380. https://doi.org/10.5004/dwt.2010.1079
- Thomson, G. W. (1946). The Antoine equation for vapor-pressure data. *Chemical Reviews*, 38(1), 1-39. https://doi.org/10.1021/cr60119a001
- Tkalich, P., & Chan, E. S. (2002). Vertical mixing of oil droplets by breaking waves. *Marine Pollution Bulletin*, 44(11), 1219-1229. https://doi.org/10.1016/S0025-326X(02)00178-9

The formulas of `evaporation: fractions` were taken from the public source code of PyGNOME and `adios_db`, not from the original articles listed above.
