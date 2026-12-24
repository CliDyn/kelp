# MITgcm: what was checked

> **Covers:** the synthetic MITgcm test suite and validation results on three public real MITgcm datasets.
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
  `tests/_side_iceberg_case.py`). MITgcm: sea ice and icebergs were checked
  on synthetic files only.
- **Real MITgcm output.** Checked on three public datasets — a global 4-degree
  example in `mnc` form, an idealised channel store (Cartesian in the original,
  converted to degrees as in [inputs.md](inputs.md) §2, and read with open east and west sides as in
  [refusals.md](refusals.md) §7), and a 1/6-degree tropical Pacific state estimate:
  - temperature and salinity along the path equal the file's cell values;
  - the speeds at a step's start agree with the file within 1.3 mm/s (median
    below 0.1 mm/s);
  - surface paths agree with an independent RK4 integration to a median of 8 m
    after one day (path 16 km);
  - W below the surface agrees with the model's: an rms difference of 2e-7 m/s
    for an rms of 4e-5 m/s in the tropical Pacific, 1e-10 m/s and less in the
    other two. At the surface of the tropical Pacific, where the model's free
    surface moves, W is about 1e-7 m/s and the difference is larger than W
    itself.
