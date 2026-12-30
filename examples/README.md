# Example configurations

Each file is a complete configuration to copy: set the paths, the seed file and the time window, then run
`kelp info <file>` to check it. The skill `kelp-run` chooses an example for a described experiment. Every key is described
in [docs/configuration.md](../docs/configuration.md).

| File | Model output | What it shows |
|---|---|---|
| `config_global_2d_1yr.yaml` | FESOM2 | surface tracks for one year, the simplest file |
| `config_global_2d_10yr.yaml` | FESOM2, velocities on nodes | surface tracks for ten years, release in pulses, rotated frame |
| `config_weddell_3d.yaml` | FESOM2 | 3-D tracks with w, temperature and salinity along the track |
| `config_fesom14_levelwise.yaml` | FESOM 1.4 on levels | 3-D tracks, the mesh from the cell polygons of the files |
| `config_healpix_2d.yaml`, `config_healpix_3d.yaml` | HEALPix stores | surface and 3-D tracks |
| `config_nemo.yaml`, `config_nemo_cgrid_3d.yaml` | NEMO | the exact C-grid path in 2-D and 3-D |
| `config_mitgcm.yaml` | MITgcm | the exact C-grid path in 3-D |
| `config_ecco_v4r4.yaml` | MITgcm: ECCO v4r4 | 13 tiles, layers that stretch with the sea surface, monthly means; the way from the published files: [docs/mitgcm/ecco_v4r4.md](../docs/mitgcm/ecco_v4r4.md) |
| `config_oceananigans.yaml` | Oceananigans | 3-D tracks, layers that move with the sea surface |
| `config_mom6.yaml` | MOM6, a region, monthly means | 3-D tracks from the transports of the model, the reference density, stamps at the centre of the month |
| `config_icon.yaml` | ICON-O on its triangles, global, daily means | 3-D tracks from the speeds at the centres of the triangles, the rotated frame for the pole |
| `config_roms.yaml` | ROMS (CROCO: same keys), layers that follow the bottom and the tide | 3-D tracks with the vertical mixing of the model, on published files of Hood Canal |
| `config_fvcom.yaml` | FVCOM (triangles, sigma layers), hourly | 3-D tracks with the vertical mixing of the model, temperature along the track |
| `config_lonlat_centre.yaml` | currents at cell centres, for example Copernicus Marine | 3-D tracks, sea floor from the static file, the two keys of the time stamps |
| `config_statistics.yaml` | HEALPix | a `statistics:` section: maps, strandings, section and depth crossings, positions at three ages, budget, path records, face transports |
| `config_surface_drift.yaml` | FESOM2, wind and waves from `cf_latlon` files | wind drag and Stokes drift in 3-D |
| `config_tides.yaml` | FESOM2 without tides, FES2014 atlas (yours) | the tidal current of an atlas added to daily currents |
| `config_dvm_field_light.yaml` | FESOM2, short-wave radiation and chlorophyll | diel vertical migration along a light level |
| `config_sediment.yaml` | FESOM2, hourly; waves from `cf_latlon` files as a commented block | sand, silt and mud that settle, rest on the bed and are lifted again by the current and the waves |
| `config_sediment_fesomc.yaml` | FESOM-C (sigma layers), hourly | the same on FESOM-C: roughness of the bed, the ocean model's own mixing and dry limit |
| `config_bgc_traits.yaml` | FESOM2 | larval mortality that depends on temperature, weights that change in the statistics |
| `config_biofouling.yaml` | FESOM2 with biogeochemistry every five days | 1 mm polyethylene spheres on which algae grow |
| `config_oil_3d.yaml` | FESOM2, wind, waves, ice | an oil slick with evaporation, entrainment by waves and a daily mass budget |
| `config_sea_ice_fesom2.yaml`, `config_sea_ice_healpix.yaml` | FESOM2, HEALPix | particles carried by sea ice only |
| `config_sea_ice_two_state.yaml` | FESOM2 | particles that freeze into the ice and melt out again |
| `config_iceberg.yaml` | FESOM2, wind and ice | icebergs with sizes from the seed file and a monthly budget of the ice mass |
| `config_iceberg_meltwater.yaml` | FESOM2 | meltwater of an iceberg run as passive 3-D particles, seeds from `utils/iceberg_seeds.py meltwater` |
