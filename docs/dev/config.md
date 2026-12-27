# Developer notes — configuration (`core/config.py`)

> **Covers:** the index of the notes on `src/kelp/core/config.py`: the loader, the dataclasses and what the engine does behind some of their fields.
> **Does not cover:** the reference for users ([../configuration.md](../configuration.md)), the mesh search code ([mesh.md](mesh.md)).
> **Code:** `src/kelp/core/config.py:load_config`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

Developer notes, level 2 — index: [README.md](README.md).

| What | Page |
|---|---|
| Loading, `mode`, `time`: `load_config`, `AppConfig`, `ModeConfig`, `TimeConfig` and the resolved times | [config/loading_mode_time.md](config/loading_mode_time.md) |
| `numerics`: `NumericsConfig` with diffusion, beaching, periodic windows, resume and output options | [config/numerics.md](config/numerics.md) |
| `mesh`: `MeshConfig`: options of the readers, rotation, HEALPix keys | [config/mesh.md](config/mesh.md) |
| Nearest-node search: cell rule and exact guard: `grid_hash_cell_size`, `grid_hash_cell_rule`, `exact_nearest` and what they cost | [config/nearest_node.md](config/nearest_node.md) |
| `data`: `DataConfig`: stamp options, T and S convention, auxiliary streams, maps, eddy-induced velocity | [config/data.md](config/data.md) |
| `numerics.shared_fields_dir`: the snapshot cache that processes on one node share | [config/shared_fields.md](config/shared_fields.md) |
