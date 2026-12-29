# Sea-ice drift (`modules.sea_ice`): start here

> **Covers:** the two modes of the module (built-in id `34`, version `"3"`), which one to take, and the index of the
> pages of this guide.
> **Does not cover:** general run configuration ([configuration.md](configuration.md)), auxiliary forcing streams
> ([aux_streams.md](aux_streams.md)), HEALPix stores ([healpix.md](healpix.md)), the time axis and the trajectory file
> ([io_and_time.md](io_and_time.md)), the step loop ([architecture.md](architecture.md)).
> **Code:** `src/kelp/modules/sea_ice.py:SeaIce`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

`modules.sea_ice` moves particles with the sea-ice velocity of the model, on `mesh.type: fesom2` (node-layout ice
velocities), `mesh.type: fesom14`, `mesh.type: healpix` (`mesh.healpix_geometry: dual`), meshes with velocities on the cell sides
(`mesh.type: nemo` with `nemo_grid: cgrid`, `mitgcm`, `icon`, `mom6`, `roms` and `lonlat_centre`), and `mesh.type: fvcom` with the ice of its files ([fvcom.md](fvcom.md) §6). It has two modes:

- **Pure sea-ice mode (`mode: pure`):** 2-D runs (`mode.Fdrift3D: false`, horizontal diffusion off) in which the
  primary velocity field is the model's sea-ice velocity (`uice`/`vice` on FESOM2 with FESIM, `siu`/`siv` on FESOM 1.4,
  `avg_siue`/`avg_sivn` on DestinE HEALPix stores, `sivelu`/`sivelv` or `iicevelu`/`iicevelv` on NEMO `cgrid`, `SIuice`/`SIvice` on MITgcm, `uuice`/`vvice` on FVCOM, `siu`/`siv` on ICON-O and MOM6, `uice`/`vice` on ROMS, or `usi`/`vsi` on Copernicus Marine products). Each particle moves with the sea-ice velocity (interpolated across ice-covered
  element vertices on node meshes, or by the C-grid flux scheme from the four cell sides on side meshes), and retires
  once the ice under it is gone. Optional rules anchor slow, packed ice near the coast as `LANDFAST`, count survived
  summer minima (`year_class`), and record sampled diagnostics (`diagnostics: true`).
- **Two-state sea-ice mode (`mode: two_state`):** 2-D or 3-D ocean runs (horizontal
  diffusion off or `split`, in 2-D on node meshes also `split_rk`) in which the ocean velocity is the primary field
  and the sea-ice velocity and concentration come from an auxiliary forcing stream on the run's own mesh
  (`data.aux_streams`). Particles drift with the ocean in water, freeze into the sea ice where concentration reaches
  `A_in` (moving with the ice velocity at every stage with no horizontal diffusion and staying at the surface), and
  release back into the ocean where concentration falls below `A_out`.

Both modes run with Euler, RK2, or RK4 time stepping (`rk45` is refused).

**To set up a run:** copy `examples/config_sea_ice_fesom2.yaml` or `examples/config_sea_ice_healpix.yaml` (pure) or
`examples/config_sea_ice_two_state.yaml`, set the paths, and read what `kelp info` prints.

| Question | Page |
|---|---|
| Pure drift: keys, clock and cadence, when a particle ends, landfast ice, year class, refusals | [sea_ice/pure.md](sea_ice/pure.md): §1 to §6, §9 |
| Ocean and ice in one run: keys, freezing in and release, diffusion, other modules, backward, refusals | [sea_ice/two_state.md](sea_ice/two_state.md): §10 to §10.4, §12 |
| What is checked in the ice files: units of the concentration, vector frame, open water, record interval of the stream | [sea_ice/data_checks.md](sea_ice/data_checks.md): §7, §10.5 |
| What is in the output, `kelp info`, statistics, ice thickness along the track | [sea_ice/output.md](sea_ice/output.md): §8, §10.6, §11 |
| C-grid models (NEMO `cgrid`, MITgcm): which files fit, cell rules, non-U/V refusal, YAML recipes | [sea_ice/cgrid.md](sea_ice/cgrid.md): §14 |
| ICON-O, MOM6, ROMS, Copernicus Marine products (`lonlat_centre`): which files fit, speeds at the cell centres, YAML recipes | [sea_ice/more_models.md](sea_ice/more_models.md): §15 |
| Sources | this page: §13 |

The sections keep their numbers over all pages.

## 13. References

- Belter, H. J., Krumpen, T., von Albedyll, L., Alekseeva, T. A., Birnbaum, G., Frolov, S. V., Hendricks, S., Herber, A., Polyakov, I., Raphael, I., Ricker, R., Serovetnikov, S. S., Webster, M., & Haas, C. (2021). Interannual variability in Transpolar Drift summer sea ice thickness and potential impact of Atlantification. *The Cryosphere*, 15(6), 2575-2591. https://doi.org/10.5194/tc-15-2575-2021
- Danilov, S., Wang, Q., Timmermann, R., Iakovlev, N., Sidorenko, D., Kimmritz, M., Jung, T., & Schröter, J. (2015). Finite-Element Sea Ice Model (FESIM), version 2. *Geoscientific Model Development*, 8(6), 1747-1761. https://doi.org/10.5194/gmd-8-1747-2015
- Docquier, D., Massonnet, F., Barthélemy, A., Tandon, N. F., Lecomte, O., & Fichefet, T. (2017). Relationships between Arctic sea ice drift and strength modelled by NEMO-LIM3.6. *The Cryosphere*, 11(6), 2829-2846. https://doi.org/10.5194/tc-11-2829-2017
- Harms, I. H., Karcher, M. J., & Dethleff, D. (2000). Modelling Siberian river runoff – implications for contaminant transport in the Arctic Ocean. *Journal of Marine Systems*, 27(1-3), 95-115. https://doi.org/10.1016/S0924-7963(00)00062-2
- Krumpen, T., Belter, H. J., Boetius, A., Damm, E., Haas, C., Hendricks, S., Nicolaus, M., Nöthig, E.-M., Paul, S., Peeken, I., Ricker, R., & Stein, R. (2019). Arctic warming interrupts the Transpolar Drift and affects long-range transport of sea ice and ice-rafted matter. *Scientific Reports*, 9, 5459. https://doi.org/10.1038/s41598-019-41456-y
- Krumpen, T., Birrien, F., Kauker, F., Rackow, T., von Albedyll, L., Angelopoulos, M., Belter, H. J., Bessonov, V., Damm, E., Dethloff, K., Haapala, J., Haas, C., Harris, C., Hendricks, S., Hoelemann, J., Hoppmann, M., Kaleschke, L., Karcher, M., Kolabutin, N., Lei, R., Lenz, J., Morgenstern, A., Nicolaus, M., Nixdorf, U., Petrovsky, T., Rabe, B., Rabenstein, L., Rex, M., Ricker, R., Rohde, J., Shimanchuk, E., Singha, S., Smolyanitsky, V., Sokolov, V., Stanton, T., Timofeeva, A., Tsamados, M., & Watkins, D. (2020). The MOSAiC ice floe: sediment-laden survivor from the Siberian shelf. *The Cryosphere*, 14(7), 2173-2187. https://doi.org/10.5194/tc-14-2173-2020
- Laliberté, F., Howell, S. E. L., Lemieux, J.-F., Dupont, F., & Lei, J. (2018). What historical landfast ice observations tell us about projected ice conditions in Arctic archipelagoes and marginal seas under anthropogenic forcing. *The Cryosphere*, 12(11), 3577-3588. https://doi.org/10.5194/tc-12-3577-2018
- Mountford, A. S., & Morales Maqueda, M. A. (2021). Modeling the accumulation and transport of microplastics by sea ice. *Journal of Geophysical Research: Oceans*, 126(2), e2020JC016826. https://doi.org/10.1029/2020JC016826
- Ning, C., Xu, S., Zhang, Y., Wang, X., Fan, Z., & Liu, J. (2024). Lagrangian tracking of sea ice in Community Ice CodE (CICE; version 5). *Geoscientific Model Development*, 17(17), 6847-6866. https://doi.org/10.5194/gmd-17-6847-2024
- Notz, D. (2014). Sea-ice extent and its trend provide limited metrics of model performance. *The Cryosphere*, 8(1), 229-243. https://doi.org/10.5194/tc-8-229-2014
- Peeken, I., Primpke, S., Beyer, B., Gütermann, J., Katlein, C., Krumpen, T., Bergmann, M., Hehemann, L., & Gerdts, G. (2018). Arctic sea ice is an important temporal sink and means of transport for microplastic. *Nature Communications*, 9, 1505. https://doi.org/10.1038/s41467-018-03825-5
- Pfirman, S. L., Colony, R., Nürnberg, D., Eicken, H., & Rigor, I. (1997). Reconstructing the origin and trajectory of drifting Arctic sea ice. *Journal of Geophysical Research: Oceans*, 102(C6), 12575-12586. https://doi.org/10.1029/96JC03980
- Selyuzhenok, V., Krumpen, T., Mahoney, A., Janout, M., & Gerdes, R. (2015). Seasonal and interannual variability of fast ice extent in the southeastern Laptev Sea between 1999 and 2013. *Journal of Geophysical Research: Oceans*, 120(12), 7791-7806. https://doi.org/10.1002/2015JC011135
- Sumata, H., de Steur, L., Divine, D. V., Granskog, M. A., & Gerland, S. (2023). Regime shift in Arctic Ocean sea ice thickness. *Nature*, 615(7952), 443-449. https://doi.org/10.1038/s41586-022-05686-x
- Tschudi, M. A., Meier, W. N., & Stewart, J. S. (2020). An enhancement to sea ice motion and age products at the National Snow and Ice Data Center (NSIDC). *The Cryosphere*, 14(5), 1519-1536. https://doi.org/10.5194/tc-14-1519-2020
- Wang, S., Bailey, D., Lindsay, K., Moore, J. K., & Holland, M. (2014). Impact of sea ice on the marine iron cycle and phytoplankton productivity. *Biogeosciences*, 11(17), 4713-4731. https://doi.org/10.5194/bg-11-4713-2014
