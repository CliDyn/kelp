# Developer notes — in-run statistics (`statistics/`)

> **Covers:** the index of the notes on the package `src/kelp/statistics/`: which page holds the contract and the traps
> of which module.
> **Does not cover:** the user-facing description ([../statistics.md](../statistics.md)) and the keys
> ([../configuration/statistics_section.md](../configuration/statistics_section.md) §7).
> **Code:** `src/kelp/statistics/collection.py:StatisticsSet`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

Developer notes, level 2 — index: [README.md](README.md).

| Modules | Page |
|---|---|
| `config.py`, `clock.py`, `quantities.py`, `fields.py`, `hashing.py`, `grids.py`, `lines.py`: the parser, the module statuses, the inputs of the items, exact hits, derived band labels, `kelp info` | [statistics/config_and_inputs.md](statistics/config_and_inputs.md) |
| `base.py`, `item_types.py`, `collection.py`, `sampler.py`, `__init__.py`: the item contract, the hook sites in `tracking.py`, restart payload and resume checks, what is recomputed and never checkpointed, the expiry flag, node-shared inputs | [statistics/run_and_state.md](statistics/run_and_state.md) |
| `items.py`, `sums.py`, `field_events.py`, `excursions.py`, `eos.py`, `regions.py`, `age_moments.py`, `budget.py`, `along_path.py`, `records.py`, `face_walk.py`, `face_transports.py`: the items and their traps, parallel kernels | [statistics/items.md](statistics/items.md) |
| `weights.py`, `weights_kernel.py`, `groups.py`, `pairs.py`, `pair_separation.py`: particle weights, groups of the two-pass run, pairs | [statistics/weights_groups_pairs.md](statistics/weights_groups_pairs.md) |
| `store.py`, `flags.py`, `merge.py`, `read.py`, `analysis.py`, `velocity.py`, `seeding.py`: the store and its generations, merges, reading, helpers after the run, the velocity sampler, seeds by transport | [statistics/store_and_reading.md](statistics/store_and_reading.md) |
| `tests/test_statistics_*.py`: which test file pins what | [statistics/tests.md](statistics/tests.md) |

Two rules hold for every change here. Without a `statistics:` section nothing of the package may run or be imported
(the dormant baseline pins the outputs bit for bit), and a configuration without format-2 keys keeps a byte-identical
store (`tests/test_statistics_golden.py`).
