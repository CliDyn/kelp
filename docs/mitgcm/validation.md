# MITgcm: what was checked

> **Covers:** the synthetic MITgcm test suite and what was run on real MITgcm output, and what was not.
> **Index of the guide:** [mitgcm.md](../mitgcm.md); the sections keep their numbers over all its pages.
> **Code:** `tests/test_mitgcm_reader.py`, `tests/_mitgcm_files.py`, `tests/test_side_iceberg_setup.py`, `tests/_side_iceberg_case.py`.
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
- **Real MITgcm output.** Checked on three public datasets — a global 4-degree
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
- **Not run on real output:** ice shelves, `mesh.rotation`, backward runs with
  physics modules, a bed from a map (`data.maps`), and oil evaporation by fractions.
