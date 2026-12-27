# Continuing a finished run, or moving a restart to another mesh

Read when a run continues after it finished, or a restart is reused on another mesh (crop ↔ full).
Resuming the SAME run (same config, same `n_steps`) across jobs is not a continuation:
that is `kelp run config.yaml --resume --max-wall <budget>` ([cross-key-rules.md](cross-key-rules.md), `checkpoint_freq`,
`docs/running/resume.md`).

- A restart written on one mesh cannot seed a run on another (crop ↔ full):
  `nearest_node`/`restart_elem` are indices into the mesh that wrote them.
  Re-derive the anchors on the new mesh, or convert the last valid record
  of the (geographic) trajectory output into an `inicloud` file. Under
  `mesh.rotation` the RESTART stores the internal ROTATED state while the
  trajectory OUTPUT is un-rotated at record time: re-anchor a restart
  against the rotated mesh as-is — never un-rotate it, never feed rotated
  restart coordinates into a seed file; only the OUTPUT record is geographic
  and safe as an `inicloud`. The re-anchoring is this line in `prepare_restart.py`:
  ```python
  nn = find_nearest_nodes(mesh_new, st.lon, st.lat)   # MESH-frame coords as stored: never un-rotated, never via an inicloud
  st = st.replace(nearest_node=nn, elem=None)          # elem re-seeded by the run (elem_search: local)
  ```
  `exact_nearest` lives under `mesh:` only — a copy under `numerics:` is
  without effect and only named in the warning on unknown keys. A continuation never goes through
  `kelp run --resume`: that resumes only the same run and refuses a changed run-defining
  key (`n_steps`, the mesh, the input files, the kelp version), and `data.inicloud` can
  never point at a restart `.nc` — a driver loads it with `load_restart` (the leg driver
  of kelp-experiment, `references/campaign-templates.md`). Record both sides' provenance before resuming:
  the finished run's `exact_nearest` and `rotation_angles` writer-metadata
  attributes and its engine commit, and the same for the continuation — a
  flipped `exact_nearest` changes anchors, a different commit changes
  kernels; either makes "same run, longer" false for a second reason. Crop →
  full multiplies the INPUT cost ×10–14 (tracking ×1.2–1.5): re-probe the
  layout before sizing `--time`; `CHECKS.md` carries this row verbatim:
  `| crop → full | input ×10–14, tracking ×1.2–1.5 | re-probe layout before sizing --time |`
- **A run with a `statistics:` section** resumes with its counts only from its standalone
  statistics restart (`<store without .zarr>_restart.nc` — the one `kelp run --resume`
  writes and finds — or a driver chain's numbered restart) and only as the same run: the resume
  compares the compatibility record, so `time.n_steps`, the mesh, the input files (including
  the SHA-256 of any `statistics.groups` file, which is re-read on every leg and never
  checkpointed) and the kelp
  version stay as they were (only output, checkpoint, cache settings, and `pending_capacity`
  on a `field_events` item may change). A
  continuation past the planned end or on another mesh carries no counts over: run it without
  the section, or as a new run from an `inicloud` of the last record with its own store.
