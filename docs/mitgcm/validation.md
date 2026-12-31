# MITgcm: what was checked

> **Covers:** the synthetic MITgcm test suite and what was run on real MITgcm output, and what was not.
> **Index of the guide:** [mitgcm.md](../mitgcm.md); the sections keep their numbers over all its pages.
> **Code:** `tests/test_mitgcm_reader.py`, `tests/_mitgcm_files.py`, `tests/test_side_iceberg_setup.py`, `tests/_side_iceberg_case.py`, `tests/test_mitgcm_tiles.py`, `tests/test_mitgcm_moving.py`, `tests/test_mitgcm_tiles_modules.py`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

## 9. What was checked

- **Synthetic suite (`tests/test_mitgcm_reader.py`, `tests/_mitgcm_files.py`).**
  All three file forms (`xmitgcm`, `gluemncbig`, `gluemnc`) build identical
  meshes and give bit-identical trajectories. The tests verify 2-D and 3-D
  solid-body rotation over partial bottom cells, uniform flows in all
  directions, global periodic seam crossings forward and backward, regional
  open edges and `maskInC` open boundaries, analytic sinking in a spreading
  flow, continuity W matching model W, cell scalar sampling, in-run statistics,
  cut-and-resume, `prefetch_size`, `shared_fields_dir`, `velocity_float32`,
  rotated-frame tracking across a pole (`mesh.rotation: fesom2`),
  `FlowSampler`, `utils/seed_by_transport.py`, physics modules (`buoyancy`
  settling law, 2-D `windage`, `regulated_sinking` primary cadence), and all
  grid and run refusals. Icebergs on synthetic MITgcm files (velocity cadence
  for `UVEL`/`U`/`uVeltave`, grounding, coasts, open edges, and full runs) are
  tested in `tests/test_side_iceberg_setup.py` (with fixture builders in
  `tests/_side_iceberg_case.py`).
- **Several tiles, synthetic (`tests/test_mitgcm_tiles.py`).** One ocean is written as one array and cut into tiles
  that are turned against each other, in the layout of ECCO v4 and in the two of `xmitgcm`; the tracks are those of the
  uncut ocean. Where three cells meet in a corner, the answer is a circle.
- **Physics modules and statistics on tiles, synthetic (`tests/test_mitgcm_tiles_modules.py`).** Runs on tiles equal those on
  one array for wind and waves (`windage`, `stokes`), sea ice (`pure`, `two_state`), icebergs, an oil spill beside ice, grains that
  sink by temperature and salinity, the random walk, beaching, and the in-run statistics. `dvm`, `biofouling`,
  `regulated_sinking` and `bgc_traits` were not run on tiles.
- **Layers that stretch (r\*), synthetic (`tests/test_mitgcm_moving.py`).** `UVELMASS` and `UVEL` with `ETAN` in 3-D.
- **Vertical diffusivity field (`diffusion.var_az`), synthetic (`tests/test_var_az_side_readers.py`).** `KPPdiffT`, `KPPdiffS`, and `GGL90Kr` on `xmitgcm` (`k_l`, `Zl`) and `gluemnc` (`Zld...`), with moving layers (`rstar`) and on `llc` and `cs` tiles, plus refusals and viscosity warnings.
- **Vertical diffusivity field on the ECCO v4r4 grid** (13 tiles, partial cells, `rstar`), with the diffusivity of another model and water at rest: [validation_and_performance.md](../validation_and_performance.md) §3.
- **ECCO v4r4, real output.** 2000 particles at depths of 5 to 2000 m in all oceans, near the turned joints and in the Arctic,
  compared with a second program that computes the exact path inside each cell from the published fluxes (Blanke and Raynaud,
  1997; Döös et al., 2013). In the flow of January 2010, held for 365 days, the median distance is 0.23 km, and 90 % of the positions
  lie within 1.6 km, as long as a particle has not met a step of the sea floor; no particle was lost. The full tables, with
  180 days in the flow of twelve months, stand in [validation_and_performance.md](../validation_and_performance.md) §3.
  - The vertical velocity agrees with `WVELMASS` to an rms difference of 2.0e-8 to 6.6e-8 m/s, for a model rms of 2.1e-6 to
    9.1e-6 m/s (correlation 0.9995 or more). What remains is fresh water that passes the surface, which KELP does not know.
  - Temperature and salinity along the tracks equal the values of the files to 4e-9 degrees and 6e-9.
  - A particle that sinks at 1 mm/s (`buoyancy`) reached the same depth to the millimetre; the spread by a random walk agrees
    within 2 %. No other module ran on these files.
- **Three other public datasets** — a global 4-degree
  example in `mnc` form, an idealised channel store (Cartesian in the original,
  converted to degrees as in [inputs.md](inputs.md) §2, and read with open east and west sides as in
  [refusals.md](refusals.md) §7), and a 1/6-degree tropical Pacific state estimate:
  - temperature and salinity along the path equal the file's cell values (checked with the value of the layer, which is
    `numerics.sample_interp: nearest` now);
  - the speeds at a step's start agree with the file within 1.3 mm/s (median
    below 0.1 mm/s);
  - surface paths agree with an independent RK4 integration to a median of 8 m
    after one day (path 16 km);
  - W below the surface agrees with the model's: an rms difference of 2e-7 m/s
    for an rms of 4e-5 m/s in the tropical Pacific, 1e-10 m/s and less in the
    other two. At the surface of the tropical Pacific, where the model's free
    surface moves, W is about 1e-7 m/s and the difference is larger than W
    itself.
- **Physics modules on real MITgcm output.** Sea ice (`pure` and `two_state`),
  icebergs, oil with wind and waves, and horizontal and vertical mixing ran on the
  published output of two regional state estimates at 1/6 degree, one of the Southern
  Ocean and one of the tropical Pacific. The steps, the temperature, the ice state, the
  mass and the bed agree with the calculation from the files; the positions of single
  steps agree within 0.3 mm. The sea ice of this test was published as 5-day means
  and was interpolated to days for it. That tests the code, not the speed of the
  drift ([sea_ice/cgrid.md](../sea_ice/cgrid.md) §14.1).
- **Not run on real output:** `UVEL` and `VVEL` with `mesh.moving_layers: rstar`, the llc and cubed-sphere files that
  `xmitgcm` writes, wind, waves, ice, oil and icebergs on several tiles, backward runs on several tiles or with physics
  modules, a bed from a map (`data.maps`), oil evaporation by fractions, and a diffusivity written by MITgcm itself (no published files with both currents and a vertical diffusivity were found).

**References**

- Blanke, B., & Raynaud, S. (1997). Kinematics of the Pacific Equatorial Undercurrent: an Eulerian and Lagrangian approach from GCM
  results. *Journal of Physical Oceanography*, 27(6), 1038-1053. https://doi.org/10.1175/1520-0485(1997)027<1038:KOTPEU>2.0.CO;2
- Döös, K., Kjellsson, J., & Jönsson, B. (2013). TRACMASS - a Lagrangian trajectory model. In *Preventive Methods for Coastal
  Protection* (pp. 225-249). Springer. https://doi.org/10.1007/978-3-319-00440-2_7
