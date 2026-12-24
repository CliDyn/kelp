# Developer notes — kernel operations and compiled drivers (`api/ops.py`, `backends/`)

> **Covers:** the index of the notes on `src/kelp/api/ops.py` and `src/kelp/backends/numba/`.
> **Does not cover:** the hooks from the side of a module ([engine/kernel_rules.md](engine/kernel_rules.md)), the generic RK driver ([integrators/dispatch_and_terms.md](integrators/dispatch_and_terms.md)).
> **Code:** `src/kelp/backends/numba/__init__.py`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

Developer notes, level 2 — index: [README.md](README.md).

| What | Page |
|---|---|
| Scalar operations: `api/ops.py`, its Numba implementation, the bit contract, the test against JAX | [backends/operations.md](backends/operations.md) |
| Fingerprint and generated drivers: the walk over the code in memory, the folder of the drivers, atomic writing, cleaning | [backends/generated_code.md](backends/generated_code.md) |
| Drivers of the hooks: layout, constants and the template of each hook | [backends/hook_drivers.md](backends/hook_drivers.md) |
