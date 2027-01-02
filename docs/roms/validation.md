# ROMS and CROCO: what was checked

> **Covers:** the comparison with independent tracks and with the vertical velocity of the model on real files, the checks of mixing and settling, the length of a degree, what was not tried.
> **Index of the guide:** [roms.md](../roms.md); the sections keep their numbers over all its pages.
> **Code:** `tests/test_roms_reader.py`, `tests/_roms_files.py`, `tests/test_terrain_layers.py`, `tests/test_terrain_modules.py`, `tests/test_buoyancy_resuspend_terrain.py`, `tests/test_roms_drying.py`, `tests/test_terrain_icebergs.py`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

## 10. What was checked

### Tracks against an independent program

The files are those of Hood Canal ([hood_canal.md](hood_canal.md) §3; data: https://doi.org/10.5281/zenodo.10810102, CC BY 4.0). A second program, which does not use KELP, computes the volume fluxes through the sides and the moving
interfaces of each cell from the files and follows the particles in them (after Blanke and Raynaud, 1997). 2000 particles start anywhere between the surface and the bed; positions are compared every hour over 23 hours. KELP ran with RK4
and a step of 60 s. The range of the tide is about 3.7 m, the median way of a particle 1.5 km.

| Positions | Number | Distance, km: median | 90 % | 99 % | Depth, m: median | 90 % |
|---|---|---|---|---|---|---|
| before a particle met the coast or thin layers | 26576 | 0.002 | 0.15 | 2.1 | 0.04 | 2.1 |
| after a cell at the coast or at the edge | 16757 | 0.011 | 0.73 | 4.3 | 0.06 | 4.9 |
| after a cell with layers below 0.5 m (mostly water shallower than 15 m) | 10045 | 0.010 | 0.66 | 3.7 | 0.03 | 3.3 |
| for scale: the same seeds moved by 1 m, second program alone | 26578 | 0.003 | 0.08 | 1.1 | 0.05 | 1.2 |

The last two groups of particles overlap. The difference comes from the time step and falls with it ([time_step.md](time_step.md) §5). Single tracks of neighbours part by kilometres within a day; use clouds and statistics.

### Vertical velocity against the model

The files hold `w`, which KELP does not read. The flow through the layers from the fluxes, plus the motion of the layers, must give it. In four records, all cells at least three away from the coast:

| 01:00 | `w` of the files, rms | difference, rms | correlation |
|---|---|---|---|
| all | 2.59 mm/s | 0.034 mm/s | 0.9999 |
| flattest quarter of the cells | 1.34 mm/s | 0.004 mm/s | 1.0000 |
| steepest quarter of the cells | 3.36 mm/s | 0.060 mm/s | 0.9999 |

The other three records gave the same: 1 to 3 % of `w`.

### Mixing, settling, backward

- Vertical mixing with `AKs` of these files keeps an even cloud even and spreads clouds as the diffusion equation says ([mixing.md](mixing.md) §6).
- 400 grains that sink with 1 to 5 mm/s in water 5 to 60 m deep, for 10 hours, were compared with a calculation by hand from `h`, `zeta` and the layers, in water without vertical flow. 393 reached the bed, 391 of them in the same step and two one step
  earlier. At rest they followed the bed of the moment through the tide.
- 4908 particles were followed for 23 hours and then back to the start. Half of the 4900 that did not leave the grid on the way back came within 2 m of their seed, 90 % within 0.56 km, 99 % within 4.5 km.

### Physics modules, beaching, statistics

1000 particles each in Hood Canal over 23 hours, step 60 s, compared with calculations outside KELP. Wind and short-wave radiation are those of the files ([modules.md](modules.md) §7).

| Run | Result |
|---|---|
| `dvm` by the sun, day 70 to 90 m, night 5 to 20 m, with `AKs` | the switch comes within 5 minutes (one record) of the sunset and sunrise of the check; 90 minutes later all are in the band at night (within 3 m) and 93 % by day, the others nearly all on a bed that is shallower |
| `dvm` by a light level in `swrad` | depth of the light level or the bed: median 0.00 m, 98 % within -0.7 to 1.6 m |
| `bgc_traits`, mortality with temperature | weight at the end within 2e-4 of the sum along the track |
| `windage`, 3 % | the part of the wind in the first step, 7.9 m, within 0.03 m (median) and 0.42 m (largest) |
| `oil`, waves from the wind | mass left plus mass evaporated is the mass at the start; share evaporated at the surface 0.178, by hand 0.178 |
| `windage`, `kh` of 1 m2/s, beaching (`on_failure`) | 741 beached, all in wet cells beside land |
| `crossings` and `budget` in the same run | equal to the counts from the track of every step |

`mode.uv_vertical: linear` against the default `layer`, 400 particles, 10 hours, no mixing: the end points lie 57 m apart (median), 0.56 km (90 %) and 5.1 km (largest), on a way of 1.2 km (median) from the seed. This says how much
the choice matters, not which one is nearer to the model; that comparison was not made on ROMS files.

### CROCO: an idealised run

Ten hourly records of an idealised CROCO run (Dong et al., 2020; https://doi.org/10.5281/zenodo.3988614, CC BY 4.0): cells of 556 m, 60 layers, a flat bottom at 150 m, periodic, no coast, a surface that moves by 2 mm.
2000 particles from 1 to 149 m depth, 9 hours, RK4 with 60 s; the median way was 178 m, the largest 3.1 km. The second program is the one above.

| Quantity | Result |
|---|---|
| distance to the tracks of the second program | median 0.02 m, 90 % 0.10 m, largest 3.4 m; depth within 0.02 m |
| for scale: the same seeds moved by 1 m, second program alone | median 1.0 m, largest 11 m |
| `w` of the file, rms 0.052 mm/s | difference 0.0002 mm/s, correlation 0.99999 |
| `temp` along the tracks (`sample_interp: nearest`) | equal to the value of the cell in all 2000 samples of one record |
| 8000 particles spread evenly over the depth, mixed with `AKt` | still even after 9 hours |

The run says nothing about layers over a slope or about a coast in CROCO files; the next one does.

### CROCO: a sea with a coast and a steep bottom

Eight three-hourly means of the Alboran Sea (Capó, 2022; https://doi.org/10.5281/zenodo.6827621, grid in https://doi.org/10.5281/zenodo.7814822, both CC BY 4.0): cells of 500 m, 70 layers, depth 10 to 2942 m, tides at the open edges.
In the means the sea level reaches 2.6 m below zero where the water at rest is 10 m deep. 1200 particles from the surface to near the bottom, 20 hours, RK4 with 150 s.

| Quantity | Result |
|---|---|
| `temp` along the tracks at the times of 6 records, against the value computed from the file without KELP (cell of the nearest rho point, depth of the layers from `hc`, `sc_r`, `Cs_r`, `h` and `zeta`; 7181 samples) | difference 0.00006 °C (median), 0.0009 °C (99 %), 0.04 °C (largest) |
| records below the bottom | none of 7181 |
| particles lost | 9 of 1200 in 3-D, 32 in 2-D at the surface |

The tracks were not compared with a second program here, and `w` of the file was not compared.

### Cells that fall dry: a tidal marsh

Twelve files with three hourly records each of the creeks of Barnegat Bay (Reedy Creek), made with ROMS in COAWST (https://doi.org/10.5066/P9QO091Z): cells of 5 m, 7 layers (transform 2, `hc` 0), the ground up to 4.8 m above the zero of the model.
Of the cells, 6064 fall dry or are flooded within these files and 31560 are dry all the time. 2000 particles, 35 hours, RK4 with 30 s, hourly records. The second program is again one that follows the flow through the sides of the cells without KELP.

| Quantity | Result |
|---|---|
| distance to the tracks of the second program after 30 h, `dt` 30 s | median 0.04 m, 90 % 21 m (way of a particle: median 60 m, largest 3.2 km) |
| the same with the length of a degree of the file in the second program, `dt` 10 s | median below 1 mm, 90 % 8.7 m, 99 % 122 m |
| for scale: the same seeds moved by 1 mm, second program alone | 90 % 1.9 m, 99 % 122 m |
| `dt` 1 s, 10 minutes | 1 of 2000 particles more than 5 cm away |
| particles in cells that are dry in both records around | they move less than 1 cm in an hour (median of 8400 particle-hours) |
| with beaching on `dry_rho` and a random walk: `beached` records | 43289 of 44586 in cells dry in both records around, 1297 dry in one of them, none in cells that stay wet |

A particle can still move a little in a dry cell: the model lets water into it from a wet neighbour. The files hold no vertical diffusivity, so `var_az` was not tried together with dry cells.

### Icebergs on the layers: a check of the method

There are no icebergs in Hood Canal; its files serve here because they have slopes, layers and a tide of nearly 4 m. 600 bergs with a draft of 3 to 150 m, 20 hours, RK2 with 60 s, no wind, no erosion by waves. A second program took the means over the draft
from the files, at the place and time of every twentieth step.

| Quantity, 27000 samples | Result |
|---|---|
| speed of the drifting berg against the mean current over the draft (median 0.037 m/s) | difference: median 6e-6 m/s, 99 % 4e-4 m/s |
| for scale: current of the top layer against that mean | median 0.080 m/s |
| `berg_water_depth` against `h + zeta` of the cell | equal |
| aground against draft >= `h + zeta` | the same in every sample; 285 groundings, 97 floated again |
| melt at the sides against the mean of its law over the draft | difference: median 0.05 %, largest 0.3 % |
| for scale: the same law with the temperature of the top layer | median 55 % |

### The length of a degree

KELP counts 111 120 m per degree everywhere. `pm` and `pn` of the files belong to the radius with which the grid was made. In Hood Canal the two agree to 0.01 %. A grid made for a sphere of 6371.3 km has degrees of 111 200 m, and
KELP's tracks are 0.14 % too fast on it: 14 m on a way of 10 km. (The difference counts twice, because KELP divides the flow through the sides, taken
from the files, by the area of the cell in its own degrees.) In general expect 0.1 to 0.2 %. The grid of the hindcast SVIM (4 km, Nordic Seas) is further off: its spacing is 0.5 % smaller than the distances between its points, and the tracks are 0.9 % too slow. Compare `1/pm` with the distance of two neighbouring rho points
before a study of travel times. `mesh.r_earth` does not change it.

### Synthetic files

`tests/test_roms_reader.py` writes files in the form of four families (Rutgers, UCLA, CROCO of today, ROMS-AGRIF) and compares the thickness of the layers, the fluxes, the vertical flow and whole runs with a calculation from the
source of the model. The four forms give the same tracks. The physics modules on layers over a slope with a tide are in `tests/test_terrain_modules.py`. The lift off the bed is in `tests/test_buoyancy_resuspend_terrain.py`: which grains the current lifts, step by step, against a calculation in plain Python.

### Not tried

- Real files of the UCLA version and of ROMS-AGRIF.
- Average files with a tide in the tracks of KELP itself; the cost of means was measured with the second program.
- On real files: `biofouling`, `regulated_sinking`, `stokes`, statistics other than `crossings` and `budget`.
- Runs longer than a day in Hood Canal, and three days in the second model.

**References**

- Blanke, B., & Raynaud, S. (1997). Kinematics of the Pacific Equatorial Undercurrent: an Eulerian and Lagrangian approach from GCM results. *Journal of Physical Oceanography*, 27(6), 1038-1053.
  https://doi.org/10.1175/1520-0485(1997)027<1038:KOTPEU>2.0.CO;2
- Dong, J., Fox-Kemper, B., Zhu, J., & Dong, C. (2020). Symmetric instability model data [Data set]. Zenodo. https://doi.org/10.5281/zenodo.3988614
- Xiong, J., & MacCready, P. (2024). Intercomparisons of Tracker v1.1 and four other ocean particle-tracking software packages in the Regional Ocean Modeling System. *Geoscientific Model Development*, 17, 3341-3356.
  https://doi.org/10.5194/gmd-17-3341-2024
