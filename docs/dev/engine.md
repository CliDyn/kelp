# Developer notes — status codes and resolver (`engine/`)

> **Covers:** `engine/status.py` — the declared status and reason codes (`DeclaredCodes`, `declared_codes`) and the per-step status resolver (`NO_CHANGE`, `RANK`, `IGNORE_PROPOSALS`, `StatusProposal`, `resolve`, `resolve_state`), plus the import boundary of `engine/`.
> **Does not cover:** the `ParticleStatus` and `StatusReason` (`FailureReason`) enum definitions and count helpers ([core.md](core.md)); the beaching decisions ([numerics.md](numerics.md), [../beaching.md](../beaching.md)); the surrounding step loop ([tracking.md](tracking.md), [../architecture.md](../architecture.md)).
> **Code:** `src/kelp/engine/status.py:resolve`, `src/kelp/engine/status.py:declared_codes` (authoritative implementation).
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

Developer notes, level 2 — index: [README.md](README.md).

## Package import boundary

- `engine/__init__.py` contains only a docstring and imports nothing at its top level; `kelp.statistics.items` and `kelp.tracking` import `kelp.engine.status` directly.
- `engine/status.py` imports only the standard library (`numbers`, `dataclasses`, `typing`), NumPy, and `kelp.core.particles` (`ParticleState`, `ParticleStatus`, `StatusReason`). It never imports `kelp.tracking`, `kelp.writers`, or `kelp.statistics`, which prevents import cycles.

## Declared status and reason codes

- `DeclaredCodes` (frozen dataclass): holds sorted, unique `int` tuples `statuses` and `reasons` representing the codes a run can produce and write.
- `declared_codes(max_age, extra_statuses=(), extra_reasons=()) -> DeclaredCodes`:
  - Base statuses: `(1, 2, 3, 4)` (`ALIVE`, `BEACHED`, `OUTSIDE`, `NOT_RELEASED`), plus `5` (`EXPIRED`) when `max_age` is true (`time.max_age_days`).
  - Base reasons: `(0, 1, 2, 3, 4)` (`NONE`, `INTERPOLATION_FAILED`, `OUT_OF_BOUNDS`, `SURFACE_HIT`, `BOTTOM_HIT`).
  - Optional `extra_statuses` and `extra_reasons` are validated and merged into the sorted, unique tuples. Each extra must be an integer (`numbers.Integral`, with `bool` and `np.bool_` explicitly refused rather than converted) and a valid member of `ParticleStatus` or `StatusReason`; otherwise `ValueError` is raised naming the argument (`extra_statuses` or `extra_reasons`) and the offending value.
- No part of this version passes extras, so the reserved codes (`ParticleStatus` 6–8 and `StatusReason` 5–10) are never declared in a run. The declared sets match the trajectory writer's explicit flag tables (`_STATUS_FLAGS`, `_STATUS_FLAGS_EXPIRY`, `_failure_flag_values`), and `statistics/items.py:REASON_CODES` takes its `reason` coordinate from `declared_codes(max_age=False).reasons` (`0 ... 4`).

## Status resolver

Vectorised NumPy (no Numba); input arrays are never modified.

- **Constants:**
  - `NO_CHANGE = 0` — sentinel in a proposal's `status` array meaning no request for that particle.
  - `RANK` — precedence map for proposable statuses: `OUTSIDE` (7) > `EXPIRED` (6) > `RETIRED` (5) > `BEACHED` (4) > `SETTLED` (3) > `SURFACED` (2) > `ALIVE` (1). `NOT_RELEASED` cannot be proposed: a slot activates only through its release.
  - `IGNORE_PROPOSALS = frozenset({OUTSIDE, EXPIRED, RETIRED, NOT_RELEASED})` — terminal and dormant statuses that ignore every proposal.
- **`StatusProposal`** (frozen dataclass, `eq=False` because arrays have no scalar truth value):
  - `status`: `(P,)` integer array (`NO_CHANGE` or a key of `RANK`).
  - `reason`: `(P,)` integer array (`StatusReason` code 0–10).
  - `z_override`: optional `(P,)` floating-point array of new depths in metres (positive down); finite values or `NaN` (meaning no override), or `None` for the whole proposal.
- **`resolve(status_after_activation, status_now, reason_now, z_now, proposals) -> (status, reason, z)`**:
  - **Identity shortcut:** when `proposals` is empty, or when no particle has an eligible winning request, returns the three input objects themselves `(status_now, reason_now, z_now)`.
  - **Validation:** when `proposals` is non-empty, every proposal is validated before resolution; `ValueError` (naming the proposal index and field) is raised if `status`, `reason`, or `z_override` does not have exact shape `(P,)` (a `(P, 1)` array is refused), if `status` or `reason` does not have an integer dtype kind (`'i'` or `'u'`; `bool` and float are refused), if `z_override` does not have a floating-point dtype kind (`'f'`) or contains `+inf` or `-inf`, if `status` holds any value outside `{NO_CHANGE} | set(RANK)` (so `NOT_RELEASED` is refused), or if `reason` holds any value outside `StatusReason` (0–10).
  - **Terminal and dormant guard:** a particle whose `status_now` (post-hook status) is in `IGNORE_PROPOSALS` ignores all proposals and keeps its status, reason, and depth.
  - **Minimum residence:** a particle whose status changed during the step (`status_now != status_after_activation`) cannot leave its new status in the same step for a lower-ranked one; any proposal with `RANK[status] < RANK[status_now]` is dropped, while proposals of equal or higher rank remain eligible.
  - **Precedence and order independence:** among eligible non-`NO_CHANGE` proposals, the winner has the largest key `RANK[status] * 256 + reason` (highest rank, breaking ties by the larger reason). Because the key is symmetric across proposals, the order of `proposals` does not change the result.
  - **Reason update:** a winning status different from `status_now` replaces the reason with the winner's reason; a winning status equal to `status_now` can only raise the reason (`max(reason_now, winning reason)`), so a same-status proposal with a smaller reason never erases a more specific current reason (such as `LANDFAST`). When `reason_now` is `None` (the run does not track reasons), statuses are still resolved using the proposals' reasons for ties, and `None` is returned for the reason.
  - **Depth override:** for a winning particle, the candidate depth is the largest finite `z_override` among proposals matching the winning `(status, reason)` key (`NaN` means none). It is applied unless the winning status equals `status_now` and the tracked `reason_now` is strictly greater than the winner's reason; otherwise `z_now` is kept.
  - A winning zero override is written as `+0.0` (`fmax` keeps its first operand of two zeros, so without this the sign of a zero depth would depend on the order of the proposals).
  - Output arrays preserve the dtypes of `status_now`, `reason_now`, and `z_now`.
- **`resolve_state(state, status_after_activation, proposals=()) -> ParticleState`**:
  - Runs `resolve` on `state.status`, `state.failure_reason`, and `state.z`. Returns `state` itself when `proposals` is empty or nothing wins (a winning request that changes no value still gives a new state); otherwise returns `state.replace(status=..., failure_reason=..., z=...)`, carrying `extras` and every other field without mutating `state`.

## Call in the step loop

- In `src/kelp/tracking.py:_run_single_realization`, `status_after_activation = state.status` is captured at the start of the step right after `activate_released` and `expire_aged` (and before the integrator). This reference is distinct from `prev_status`, which is taken before `expire_aged` for the beaching `on_failure` remap.
- Immediately after `_apply_beaching_hook` (and `state.with_extras(wet_streak=wet_streak)`) and before the clock advance and `stats.update`, the loop executes `state = resolve_state(state, status_after_activation, ())`.
- The beaching hook's outcome is the base of the resolution; the resolver's rank and minimum-residence rules do not govern the hook's own transitions (so the same-step flicker described in [../beaching.md](../beaching.md) §5 stays unchanged). No source proposes a status in this version, so the call returns the same state object unchanged.
