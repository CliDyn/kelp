# Developer notes — `modules/regulated_sinking.py`

> **Covers:** declaration, preflight and tests of the module.
> **Index:** [engine.md](../engine.md).
> **Code:** `src/kelp/modules/regulated_sinking.py:RegulatedSinking`.

## `modules/regulated_sinking.py` (`RegulatedSinking`, id `40`)

`kelp.modules.regulated_sinking:RegulatedSinking` (`BUILTIN_MODULE_IDS["regulated_sinking"] = 40`, `BUILTIN_MODULES["regulated_sinking"] = "kelp.modules.regulated_sinking:RegulatedSinking"`, `version = "1"`): nutrient-regulated phytoplankton sinking (`relax` and `logistic` laws; Richardson and Cullen 1995) via Stage-2 `update_state` and Stage-5 `vertical_velocity` (user guide `docs/regulated_sinking.md`, `docs/configuration/module_regulated_sinking.md` §8.9). Imports only `kelp.api`, NumPy, and the standard library.

- **Configuration (`parse_config`, `canonical_config`):** strict parser (`KEYS` = 16 keys); finite-number check precedes range checks; keys of the other law (`LAW_KEYS`) are refused naming both laws; `w_min <= w_max` in `m d-1` (converted to `m s-1`); `tau` and `tau_r` in `h` (converted to `s`); `s_floor` in `(0, 1)` (default `1/101`); `s0` in `[0, 1]`; `din_var` refused by key presence beside `bgc_stream`; `guard` accepts only `layer_fraction` in `(0, 1]`; `surface_outcome` `"clamp_alive"` only. `canonical_config()` omits unused law/source keys and round-trips to itself.
- **Declaration:**
  - *Properties (24 B per particle, all `restart=True`, `to_write=True`):* record-scope `float64` `rs_s` (`initial=s0`) and `rs_w` (`initial=w_min + (w_max - w_min) * s0` in `m s-1`); trajectory-scope `int32` counters `rs_invalid_din_steps` and `rs_layer_cross_steps`.
  - *Fields:* one `passive_step` requirement for `din` (primary `din_var` or stream `bgc_stream`) with `warn_interval_s = max_bgc_interval_s` (default `432000.0` s).
  - *Resources, policy, RNG:* writes `"velocity.vertical"` (+ `"boundary.bottom"` when `bed_outcome != "clamp_alive"`) and its properties; `BackwardPolicy.REFUSE`; does not define `reads_ts_convention` (default `False`); `rng_streams() = {}`. Exclusive vertical writer via `PAIR_RULES` (`oil_regulated`, `vertical_regulated`).
  - *Kernels (`KERNEL_FUNCTIONS`, 3 functions, enrolled in `tests/test_physics_ast.py`):* `rs_relax` or `rs_logistic` on `update_state` (`statuses=("ALIVE",)`, exact over constant DIN, holding `rs_s` on invalid DIN) and `rs_w_term(rs_w, time_dir)` on `vertical_velocity`.
- **Preflight, leg summary, and attributes:** resolves `din_f` via `context.field_units` (always called so list-role unit mismatches fail), enforces `context.field_has_depth(stream, "din")`, emits `OuterGuard("layer crossing", ...)` and (when `az_enabled`) `"warn"` `SubstepGuard("layer crossing", ...)` from `w_bound = max(|w_min|, |w_max|)` when `w_bound > 0`, and provides one `Preflight.notes` line. `leg_summary(arrays)` sums the two `int32` counters in `int64`. Global attributes (`regulated_sinking_*`) include `regulated_sinking_guard_w_max` in `m s-1` and `regulated_sinking_max_bgc_interval_s` only when `!= 432000.0`.
- **Tests:** `tests/test_regulated_sinking_kernels.py`, `tests/test_regulated_sinking_config.py`, `tests/test_pair_rules_vertical.py`, `tests/test_regulated_sinking_runs.py`, `tests/test_primary_cadence.py`, `tests/test_field_has_depth.py`, and `tests/test_physics_ast.py`.
