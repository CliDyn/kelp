# ICON-O output

> **Covers:** `mesh.type: icon`: what the model must write, the keys, how triangles become cells of the run, depths, times, messages, limits, what was tested.
> **Does not cover:** ICON data on a HEALPix grid ([healpix.md](healpix.md)), every key of the configuration ([configuration.md](configuration.md)), physics modules on such a mesh ([cgrid_modules.md](cgrid_modules.md)), the interpolation formulas ([velocity_interpolation.md](velocity_interpolation.md) §8).
> **Code:** `src/kelp/readers/icon/reader.py:IconReader`, `src/kelp/readers/icon/_grid.py:load_triangles`, `src/kelp/readers/icon/_grid.py:build_mesh`, `src/kelp/readers/icon/_grid.py:Transfer`, `src/kelp/readers/icon/_grid.py:interfaces`, `src/kelp/readers/icon/_declare.py`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

**To set up a run:** copy `examples/config_icon.yaml`. Set `mesh.meshpath` to the ocean grid file or to one output file, and `data.ncinput` to the files with `u` and `v`.
Then read the lines `mesh layout:` and `Time range:` of `kelp info config.yaml`.

| Question | Section |
|---|---|
| Can my output be used? | §1 |
| What must the files hold? | §2 |
| Which keys do I set? | §3 |
| How do triangles become a mesh? What do depths mean? | §4 |
| Times of means and snapshots | §5 |
| Modules, mixing, sampled fields | §6 |
| A run is refused or warns | §7 |
| What was tested, what is not there | §8 |

## 1. What the reader takes

| Output | 2-D run | 3-D run |
|---|---|---|
| `u`, `v` at the centres of the triangles, all levels | yes, the top level | yes |
| `uo`, `vo` as published for CMIP6 on the native grid (`gn`) | yes, the top level | yes |
| `u`, `v` of the top level only | yes | no |
| speeds or fluxes on the edges (`normal_velocity`, `mass_flux`) | not read | not read |
| remapped to a longitude-latitude grid | with `mesh.type: lonlat_centre` ([lonlat_centre.md](lonlat_centre.md)) | the same |
| remapped to HEALPix | with `mesh.type: healpix` ([healpix.md](healpix.md)) | the same |

The grid may be global or a region, with a refined part or without.

## 2. What the files must hold

| Variable | Why |
|---|---|
| `u`, `v` (or `uo`, `vo`) in m/s, to the east and north | the flow |
| the depths of the levels, on the axis of `u` | the layers of a 3-D run; all levels of the model are needed |
| `clon`, `clat` with `clon_vertices`, `clat_vertices` (grid file), `clon_bnds`, `clat_bnds` (output), or `longitude`, `latitude` with `vertices_longitude`, `vertices_latitude` (CMIP6) | the triangles, in the file of `mesh.meshpath` |
| `to`, `so`, other fields at the centres of the triangles | only when they are sampled or a module reads them |
| `A_tracer_v_to`, `A_tracer_v_so` (CMIP6: `difvho`, `difvso`) on the level interfaces | only when `diffusion.var_az` is used |

- Each variable may have files of its own. The cells must be the same and in the same order in all files; the reader compares the centres in the files of `u`.
- **Land.** The model keeps a ring of land cells beside the coast in its files. A cell counts as land where the first record of `u` or `v` has no number. In files without missing values, which hold 0 there, the water of a cell reaches down to the deepest level that moves in one of up to six records, taken from the whole time of the files; so a run may start from rest. `mesh layout:` says when land was found this way. Water that rests in all these records counts as land: name all files of the run in `data.ncinput`, and compare the number of wet triangles with the model.
- **Cutting a region:** `cdo sellonlatbox,lon1,lon2,lat1,lat2 in.nc out.nc`, for all files alike. The edges at the end of the cut are open. The speed there is that of the one cell in the file; the model takes the mean of two. So cut a region a few cells larger than the one the particles shall stay in.
- **Never cut in depth from below.** The depth of the sea floor is the last level with water in the files. The reader cannot see that levels are missing at the bottom, and would take the last one for the floor.

## 3. Keys

| Key | Value |
|---|---|
| `mesh.meshpath` | the grid file of the ocean, or any output file that holds the corners of the triangles |
| `mesh.rotation` | `fesom2` for a global grid, and for particles north of about 60 degrees ([coordinate_frame.md](coordinate_frame.md)) |
| `data.ncinput` | file, glob or list: all files with `u` and `v`, in any order. Needed for the mesh as well, because it says where water is |
| `data.ncinput_v` | only when `v` shall come from other files |
| `data.ncinput_scalars` | sampled fields, `var_kh`, or `var_az` in other files, at the same times |
| `data.time_averaging` | `mean` for the means of the model, `instant` for its snapshots (§5) |
| `data.time_stamp`, `data.time_window` | in place of it for files of CMIP6: `centre` and `calendar_month` or `calendar_day` |
| `mode.var_u`, `mode.var_v` | other names than `u`/`v` and `uo`/`vo` |
| `mode.uv_vertical` | `layer` (default) or `linear` ([vertical/uv_in_depth.md](vertical/uv_in_depth.md) §2.1) |

## 4. Triangles, transports and depths

**The mesh.** The model keeps the speed normal to each edge of a triangle (Korn, 2017). KELP follows particles in quadrilaterals. So every triangle is cut into three of them, from its centre of
gravity to the middles of its edges. A mesh has thus three times as many cells as the model, each with a third of the area.

**From `u`, `v` back to the edges.** The files hold vectors at the centres of the triangles. The model carries its water with the speeds at the edges that follow from these vectors: the mean of the two
triangles beside the edge, each weighted with its distance from the edge. The reader does the same, so the water that crosses an edge is that of the model. Inside a triangle the flow is the
simplest one that fits its three edges (Raviart and Thomas, 1977).

**Vertical velocity.** It is computed from these transports, so that no water is lost or made in a cell. It agrees with the `wo` of the model (§8). A file for it is not needed, and is refused.

**Coast.** No water crosses the edge between a wet and a dry triangle. An edge that has only one triangle in the file is the end of a cut: particles leave there and end as `OUTSIDE`.

**Depths.** The interfaces of the levels follow from their centres, which lie in the middle. The levels are at rest: depths in the seeds and in the output count from the mean sea level, for both
vertical coordinates of the model (z and z-star). The movement of the sea surface is not taken into account, which changes depths by no more than its height. Partial cells at the sea floor
(`l_partial_cells`, off by default) do not show in the files, and the lowest cell counts as full.

## 5. Times

- **Means of the model** are stamped at the **end** of their interval: `data.time_averaging: mean`. This is also the default, with a warning.
- **Snapshots:** `data.time_averaging: instant`.
- **Dates as numbers.** In its usual mode the model writes a time as a number: 20100116.5 is noon on 16 January 2010 (units `day as %Y%m%d.%f`). The reader turns these numbers into dates.
- **Files of CMIP6** are stamped at the **centre** and have time bounds: `data.time_stamp: centre` with `data.time_window: calendar_month`. The default is refused for them.
- Monthly means show the mean circulation. Eddies and tides are not in them, and particles spread too slowly. Take daily means or shorter ones for tracks.

## 6. Modules, mixing, sampled fields

- **Modules** run as on the C-grid meshes with z-levels ([cgrid_modules.md](cgrid_modules.md)); what they read of this model are fields at the centres of the triangles.
- **Water for settling laws:** `temp_var: to`, `salt_var: so` (CMIP6: `thetao`, `so`), with `data.ts_convention: eos80` for potential temperature and practical salinity.
- **Horizontal mixing (3-D):** constant `uniform` (`kh_zonal == kh_meridional`), or `hastings1970` with a triangle-centre `var_kh` from `data.ncinput` or `data.ncinput_scalars` ([diffusion/varying_in_3d.md](diffusion/varying_in_3d.md)).
- **Vertical mixing:** constant `numerics.diffusion.az_const`, or the model's vertical diffusivity field `diffusion.var_az` (`A_tracer_v_to`, `A_tracer_v_so` of the model; `difvho`, `difvso` of CMIP6) at the centres of the triangles on the interfaces of the levels, from `data.ncinput` or `data.ncinput_scalars`, on the times of `u`. The model writes the unit `kg/kg` for `A_tracer_v_to` and `A_tracer_v_so`, though the values are in m²/s; background and convective mixing are included. Values on layer centres are refused; viscosities warn; missing values at wet interfaces above the sea floor in starting records are refused; `A_z` falls linearly to 0 at each cell's floor ([diffusion.md](diffusion.md) §7).
- **Sampled fields** (`mode.sample_vars`): the value of the triangle, on the levels of the velocity or without levels.
- **Eddy transports** of a coarse run (the parameterization of Gent and McWilliams) are not in `u`, `v` and thus not in the tracks.
- **Sea ice** (`siu`, `siv`, `siconc`, `sithick` as published for CMIP6): `modules.sea_ice` in both modes, `ice_ramp` of `modules.oil`, `ice_stream` of `modules.iceberg`, with `reader: icon`
  ([sea_ice/more_models.md](sea_ice/more_models.md) §15). Wind, waves and light come from streams ([aux_streams.md](aux_streams.md)).
- **Time step:** a third of a triangle is a small cell. Keep `numerics.dt` so short that a particle does not cross more than one of them in a step at the strongest current. Beside the coast a long step can
  carry a particle around a corner onto land. It ends as `outside` where that step began, and the end of the run counts such particles. A shorter step makes this rare (numbers in §8). With
  `numerics.beaching` and `criteria: [on_failure]` it ends as `beached` ([cgrid_modules.md](cgrid_modules.md) §3).
- **Cost:** a 3-D step costs by the number of particles, about 7 ms for 10,000 of them on 16 threads, also on the global mesh of 235,000 triangles and 64 levels ([performance.md](performance.md) §1); with a step of one
  hour that is 5 seconds for a month and a minute for a year. The compilation at the start, the reading of the records and the output come on top.

## 7. Messages

All messages begin with `mesh.type icon:` unless the table shows another beginning.

| Message | What to do |
|---|---|
| `... holds no centres and corners of the cells` | give the ocean grid file, or an output file with `clon_bnds`, `clat_bnds` |
| `... triangles need ...` | the file is of another grid: remapped, or on edges or corners |
| `the mesh needs data.ncinput, which says where water is` | set `data.ncinput`, in 2-D too |
| `... are not in the files, which hold ...` | set `mode.var_u` and `mode.var_v` |
| `... a speed at the centres of the ... triangles of mesh.meshpath is needed` | speeds on edges, or files of another grid |
| `... has the units ..., not m s-1` | give speeds in m/s |
| `the cells of ... are not those of mesh.meshpath, or are in another order` | cut all files alike |
| `the levels ... are not the middles of layers that begin at the surface` | do not cut in depth |
| `the files of data.ncinput hold no depths of the levels` | keep the vertical axis when variables are selected |
| `u, v have no number at ... edges between cells of water` | the record belongs to another run |
| `... does not lie at the centres of the triangles` | only such variables can be sampled or used as `var_az` |
| `diffusion.var_az: ... lies on the layer centres ...` (or `is not in the files`) | name a diffusivity on the interfaces (`A_tracer_v_to`, `A_tracer_v_so`, `difvho`, `difvso`), or use `az_const` |
| `diffusion.var_az=...: ... wet cells have no value at an interface above their sea floor` | check the diffusivity file against the wet cells and times of `u` |
| `numerics.diffusion.var_az: ... is a viscosity, the mixing of momentum` (warning) | take a tracer diffusivity (`A_tracer_v_to`, `A_tracer_v_so`, `difvho`, `difvso`) instead |
| `the time of ... has the units ...; valid: a time since a date, or 'day as %Y%m%d.%f'` | `cdo -r copy in.nc out.nc` |
| `Set data.time_stamp: centre and data.time_window` | files of CMIP6 (§5) |
| a cell at or around a pole | `mesh.rotation: fesom2` |

`mesh.crop_bbox`, `mode.var_w`, `mode.var_eta`, `mode.w_positive`, `mode.sigma_layer`, `mode.sigma_mean` and `data.ncinput_w` are refused.

## 8. Tests and limits

**Synthetic files** (`tests/test_icon_reader.py`, `tests/test_var_az_side_readers.py`), written as the model and as CMIP6 write them: the transports through all edges and the vertical velocity equal those worked out apart from the
reader, one edge at a time; an even flow moves particles as it should; an even mixture of particles stays even; dates written as numbers are read right; `A_tracer_v_to` and `difvho` on the interfaces are read and checked.

**Output of the model.** One monthly mean (January 2010) of ICON-ESM-LR, CMIP6 experiment `historical`, member `r1i1p1f1` (Max Planck Institute for Meteorology, CC BY-SA 4.0): 235403 triangles, 230124 of them
wet, 64 levels.

| Check | Result |
|---|---|
| vertical velocity against `wo` of the model, all wet cells, interfaces 1 to 55 | rms difference 1e-8 to 3e-8 m/s, where `wo` has an rms of 4e-6 to 2e-5 m/s; correlation 1.00000 |
| vertical velocity left at the sea surface | 1.6e-7 m/s |
| time to build the mesh; to read one record with one sampled field (two threads) | 15 s; 6 s |

**Tracks.** 5000 particles in each run, on the monthly means from January to April 2010 of the same files, global, `rk2`, a step of one hour unless the table says otherwise.

| Check | Result |
|---|---|
| spread evenly over the volume of the ocean, 90 days | all 5000 in the water at the end; 134, 513, 581, 1107, 1218, 873 and 573 particles belong into seven layers of depth by their volume, 128, 533, 576, 1122, 1195, 875 and 571 were there at the start and 129, 522, 588, 1120, 1195, 879 and 567 at the end |
| the same run backward | median distance from the start less than 1 mm, 99 of 100 within 33 m, the largest 14 km |
| `rk4` with a step of 15 minutes, 30 days | median distance to the even run 0.3 m, 99 of 100 within 400 m, the largest 6 km |
| speed of the particles against `uo`, `vo` in their triangle | correlation 0.999, slope 1.00 |
| grains that sink 100 m a day, with vertical mixing, 10 days | median depth gained 1001 m; `thetao` and `so` along the tracks are those of the files |
| released in the cells beside the coast at the surface, 2-D, 30 days | a step led onto land and ended them: 21 of 5000 with a step of 60 minutes, 12 with 30, 5 with 15, 3 with 5; with `numerics.beaching` (`on_failure`) and 60 minutes the 21 end as `beached` |
| released beside the coast and beside steps of the sea floor, 3-D, 30 days | ended the same way: 11 of 5000 with a step of 60 minutes, 2 with 15; none below the sea floor |
| `uv_vertical: linear`, 30 days | median distance to the run with `layer` 0.35 km; one of 5000 stopped behind a step of the sea floor, below the floor of its cell |
| vertical mixing with `difvho` (monthly climatology 1995-2014 of ICON-ESM-LR `historical`, because no monthly values are published), water at rest, 2 days | depths of 4000 particles in each of 6 cells agree with the column diffusion equation (means within 0.4 m) |
| vertical mixing with the same `difvho` and monthly currents of January to April 2010, 30 days | 5000 particles spread evenly over the volume stay even in depth |

**Not tried on output of the model:** the files as the model itself writes them, snapshots, daily means, cuts, grids with a refined part.

**Not there:** `mass_flux` and other variables on the edges; layers that move with the sea surface; its eddy transports.

## References

- Korn, P. (2017): Formulation of an unstructured grid model for global ocean dynamics. *Journal of Computational Physics*, 339, 525–552. https://doi.org/10.1016/j.jcp.2017.03.009
- Korn, P., et al. (2022): ICON-O: The Ocean Component of the ICON Earth System Model – Global Simulation Characteristics and Local Telescoping Capability. *Journal of Advances in Modeling Earth Systems*, 14, e2021MS002952. https://doi.org/10.1029/2021MS002952
- Raviart, P. A., and Thomas, J. M. (1977): A mixed finite element method for 2-nd order elliptic problems. In: *Mathematical Aspects of Finite Element Methods*, 292–315. https://doi.org/10.1007/BFb0064470
