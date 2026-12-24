# Surface drift: output, restarts, `kelp info`

> **Covers:** the trajectory store, restarts and shards, global attributes, and `kelp info`.
> **Index of the guide:** [surface_drift.md](../surface_drift.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/modules/windage.py:Windage`, `src/kelp/modules/stokes.py:Stokes`.

## 6. Output, global attributes, restarts, sharding, and `kelp info`

### 6.1 Trajectory store, restarts, and sharding

- **Velocities:** the trajectory store's `vel_u` and `vel_v` record stage 1's
  effective physical velocity `U_eff` (ocean plus added surface-drift terms), not the
  current; their `long_name` names the terms (`eastward velocity of the particle
  (geographic): ocean current plus windage plus Stokes drift`; `io_and_time/output_details.md` §5.4).
- **`stokes_missing_steps`:** present when `source: waves` and `on_missing:
  zero` as a 1-D `(trajectory,)` `int32` variable (`units = "1"`,
  `long_name = "steps without a surface Stokes drift sample (drift set to
  zero)"`, unaffected by `numerics.output_float32: true`). Written at
  checkpoints, restored on resume reopen, written at loop finish, persisted
  in restarts as `restart_extra_stokes_missing_steps`, and joined along
  `trajectory` by `utils/concat_trajectories.py`. Absent with `on_missing:
  fail` or `source: wind_fraction`.
- **`wind_factor`:** with `source: seed_column`, carried as a `float64`
  per-particle property (`to_write=False`: not written to trajectory output,
  since the seed file holds it) and checkpointed in restarts as
  `restart_extra_wind_factor`. `utils/split_seeds.py` preserves column 7 and
  higher per shard, so sharded and resumed runs reproduce the unsharded run
  bit for bit.
- **Run record and `--resume`:** canonical module settings (numbers as floats,
  without the run shape) enter `kelp_run_record` and the statistics
  compatibility record; changing `wind_factor`, `depth`, `relative_wind`,
  `stokes_attribution`, `profile`, `transport_factor`, `period_kind`,
  `on_missing`, `wind_fraction`, or `max_forcing_interval_h` refuses
  `kelp run --resume`.

### 6.2 Global attributes

All module attributes are shard-, leg-, and realization-invariant (and checked
for equality by `utils/concat_trajectories.py`). In addition to `modules`,
`velocity_add_modules`, and `aux_stream_*` ([aux_streams.md](../aux_streams.md) §7), each module
writes:

**`modules.windage`:**

| Attribute | Type | Present | Value |
|---|---|---|---|
| `windage_stream` | `str` | always | Auxiliary stream name. |
| `windage_wind_factor_source` | `str` | always | `"constant"` or `"seed_column"`. |
| `windage_wind_factor` | `float` or `int` | always | Float `α` (`constant`) or 1-based integer column index (`seed_column`). |
| `windage_depth_form` | `str` | always | `"surface"` (2-D), `"taper"` (3-D numeric `depth`), or `"surface_only"` (3-D `depth: surface_only`). |
| `windage_taper_depth_m` | `float` | 3-D `taper` only | Taper depth `D` in metres. |
| `windage_relative_wind` | `int` | always | `0` (`false`) or `1` (`true`). |
| `windage_max_forcing_interval_s` | `float` | always | `3600.0 * max_forcing_interval_h`. |
| `windage_stokes_attribution` | `str` | when set | `"fitted_with_stokes"`, `"fitted_without_stokes"`, or `"unknown"`. |

**`modules.stokes`:**

| Attribute | Type | Present | Value |
|---|---|---|---|
| `stokes_source` | `str` | always | `"waves"` or `"wind_fraction"`. |
| `stokes_stream` | `str` | always | Auxiliary stream name. |
| `stokes_profile` | `str` | 3-D `waves` only | `"phillips"`, `"exponential"`, or `"monochromatic"`. |
| `stokes_transport_factor` | `float` | 3-D `waves` only | Configured `c_V`. |
| `stokes_period_kind` | `str` | 3-D `waves` only | `"tm01"`, `"tm02"`, or `"tp"`. |
| `stokes_depth_form` | `str` | always | `"profile"` (3-D `waves`) or `"surface"` (2-D `waves` and `wind_fraction`). |
| `stokes_on_missing` | `str` | `waves` only | `"zero"` or `"fail"`. |
| `stokes_wind_fraction` | `float` | `wind_fraction` only | Configured `c_s`. |
| `stokes_max_forcing_interval_s` | `float` | always | `3600.0 * max_forcing_interval_h`. |
| `stokes_velocity_caveat` | `str` | always | Prescribed Eulerian-mean / wave-coupling caveat text (for `wind_fraction`, also noting the local-equilibrium assumption). |

### 6.3 `kelp info`

For a 3-D run combining `modules.stokes` (`source: waves`, default options)
and `modules.windage` (constant `wind_factor`), `kelp info config.yaml`
prints the `Modules:`, `Auxiliary streams`, `Velocity terms:`, and
`Attributes:` blocks (in a 2-D run, `stokes`'s `fields:` line lists only
`waves ust0/vst0 active_stage [m s-1], waves ust0/vst0 passive_step [m s-1]`):

```text
  Modules:           stokes, windage
    stokes 1 (id 36)
      properties:    stokes_missing_steps int32 initial 0
      per trajectory: stokes_missing_steps
      fields:        waves ust0/vst0 active_stage [m s-1], waves hs active_stage [m], waves tm01 active_stage [s], waves ust0/vst0 passive_step [m s-1]
      writes:        extras.stokes_missing_steps, velocity.add
      reads:         none
      backward:      allow
      capability:    allowed (row default)
    windage 1 (id 35)
      properties:    none
      fields:        atmos u10/v10 active_stage [m s-1]
      writes:        velocity.add
      reads:         none
      backward:      allow
      capability:    allowed (row default)
  Velocity terms:    stokes, windage through the generic RK driver (the family is chosen per step as without terms; fused families in blocks of 16384, unfused paths on the whole array)
```

Parse and run-shape refusals exit with status `1` and print
`error: modules.<name>: <message>` on stderr; preflight refusals exit with
status `1` and print the same form.
