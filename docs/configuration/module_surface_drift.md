# Configuration: `modules.windage` and `modules.stokes`

> **Covers:** wind drag on floating objects and the drift by waves.
> **Index of the guide:** [configuration.md](../configuration.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/modules/windage.py:Windage`, `src/kelp/modules/stokes.py:Stokes`.

### 8.4 `modules.windage` — direct wind drag on floating objects

Full guide (equations, sources, recipes, missing-data and coastal-band
behaviour, backward runs, and all exact refusal messages):
`docs/surface_drift.md`. Ready template:
`examples/config_surface_drift.yaml`.

`windage` (`kelp.modules.windage`, built-in module id `35`, version `"1"`)
adds a horizontal windage velocity at every Runge–Kutta stage through the
`velocity_add` hook (Wagner et al. 2022, Eq. 6; OpenDrift's depth taper and
relative wind):

```text
Δu_w = time_dir · α · w(d) · (U10 − u_rel)          [m s⁻¹]
```

where `U10 = (u10, v10)` comes from an auxiliary forcing stream
(`data.aux_streams`, `docs/aux_streams.md`), `u_rel = (0, 0)` by default or
the stage's physical ocean velocity `(u_base, v_base)` when
`relative_wind: true`, and `d` is depth below the sea surface (`0` in 2-D and
for `SURFACED` particles; `max(z, 0)` in 3-D, never subtracting
`z_levels[0]`).

```yaml
modules:
  windage:
    stream: atmos                      # required: data.aux_streams entry with roles u10, v10
    wind_factor: 0.03                  # required: fraction in [0, 0.1] or {source: seed_column, column: 7}
    depth: 0.1                         # linear taper depth D in (0, 10] m, or surface_only
    relative_wind: false               # true subtracts the stage's physical ocean velocity
    # stokes_attribution: fitted_without_stokes   # required with modules.stokes (source: waves)
    max_forcing_interval_h: 6.0        # hours; a warning where wind records are further apart
```

- **Keys, defaults, and valid values** (strict parser: unknown keys, booleans
  for numbers, and non-finite numbers are refused with `modules.windage: ...`):

| Key | Default | Valid values and meaning |
|---|---|---|
| `stream` | *(required)* | Non-empty string naming a `data.aux_streams` entry with vector roles `u10`, `v10` (`m s-1`, `active_stage`). |
| `wind_factor` | *(required)* | Finite real number in `[0, 0.1]` (fraction: `0.03` is 3 %, not a percent), or `{source: seed_column, column: k}` with integer `k >= 7` (per-particle fraction from `data.inicloud`; non-finite values refused by the seed reader, finite values outside `[0, 0.1]` refused in preflight naming the count and first seed row). |
| `depth` | `0.1` | Finite real number in `(0, 10]` m (linear taper `w(d) = clip(1 - d / D, 0, 1)` in 3-D), or `"surface_only"` (`w(d) = 1` at `d <= 0`, else `0`). In 2-D, `w = 1` unconditionally (`z` is not read). |
| `relative_wind` | `false` | `true` or `false`. |
| `stokes_attribution` | *(unset)* | `fitted_with_stokes`, `fitted_without_stokes`, or `unknown`. Required when `modules.stokes` (`source: waves`) is in the same run; refused without `modules.stokes`. |
| `max_forcing_interval_h` | `6.0` | Finite real number `> 0` (hours). The run warns where wind records are further apart ([surface_drift/setup.md](../surface_drift/setup.md) §3.3). |

- **Run shape, cross-module, and scope rules:**
  - Refused in 2-D runs with `mode.sigma_layer` not null and not `0`, or with
    `mode.sigma_mean: true` (surface-only drag).
  - Refused alongside `modules.stokes` with `source: wind_fraction` (both add
    a fraction of `U10` along the wind), `modules.oil` (it has its own wind drag), `modules.iceberg` and alongside pure sea-ice mode
    (`modules.sea_ice` with `mode: pure`, `masked_primary_add`). Allowed
    alongside two-state sea ice (`mode: two_state`), where water particles
    receive windage and frozen-in particles discard it.
  - Inherits the `velocity_add` run scope (`docs/aux_streams.md` §9):
    `fesom2`, `fesom14`, `fesomc`, `fvcom`, `healpix` (`dual`), and side-velocity C-grid meshes
    (`mesh.nemo_grid: cgrid`, `mesh.type: mitgcm` / `oceananigans` / `mom6` / `icon` / `roms` / `lonlat_centre`; [cgrid_modules.md](../cgrid_modules.md)) in
    2-D and 3-D (`mode.uv_vertical: layer` or `linear`; on `fesom14` the velocities sit on the levels, so the key stays unset), `euler`/`rk2`/`rk4`,
    linear time reconstruction, diffusion off or `uniform` with `split`
    (in 3-D also `hastings1970` with `split`; isotropic `kh_zonal == kh_meridional` in 3-D on side-velocity meshes;
    in 2-D RK2/RK4 runs on `fesom2`/`fesomc`/`fvcom`/`healpix` also `em`/`m1` with `split_rk`),
    any `mesh.rotation`, and no horizontal-velocity
    statistics consumers. Backward runs are allowed (`BackwardPolicy.ALLOW`).
  - A missing wind sample fails the particle (`OUTSIDE` /
    `INTERPOLATION_FAILED`, subject to `beaching.on_failure`) only where
    `α · w(d) > 0`; a particle below the taper or with `α = 0` does not fail.
- **Properties and global attributes:** with `source: seed_column`, declares
  `wind_factor` (`float64`, `to_write=False`: carried in restarts as
  `restart_extra_wind_factor`, not written to trajectory output). Global
  attributes: `windage_stream`, `windage_wind_factor_source`,
  `windage_wind_factor` (float `α` or int column index), `windage_depth_form`
  (`surface` | `taper` | `surface_only`), `windage_taper_depth_m` (3-D taper
  only), `windage_relative_wind` (`0` | `1`),
  `windage_max_forcing_interval_s`, and `windage_stokes_attribution` (when
  set), plus `velocity_add_modules` and `aux_stream_*`.
- **Tests:** unit, kernel, parser, run-shape, and preflight tests live in
  `tests/test_windage.py`; configured physics runs in
  `tests/test_surface_drift_runs.py`; plumbing, failure, seed-column,
  cadence, attribute, `kelp info`, and cross-module runs in
  `tests/test_surface_drift_plumbing.py`.

### 8.5 `modules.stokes` — wave-induced Stokes drift

Full guide (profiles, transport guards, `tm02`/`tp` bias, coupled-wave
caveat, missing-sample counter, masked coastal band, sea ice, and all exact
refusal messages): `docs/surface_drift.md`. Ready template:
`examples/config_surface_drift.yaml`.

`stokes` (`kelp.modules.stokes`, built-in module id `36`, version `"1"`)
adds wave-induced horizontal Stokes drift at every Runge–Kutta stage through
the `velocity_add` hook — either from a wave product (`source: waves`, using
Breivik et al. 2014, 2016 depth profiles in 3-D and the surface vector alone
in 2-D) or, in 2-D runs only, as an explicit fraction of the 10-m wind
(`source: wind_fraction`; Durgadoo et al. 2021; Sutherland et al. 2024):

```yaml
modules:
  stokes:
    source: waves                      # waves (default) | wind_fraction (2-D only)
    stream: waves                      # required: data.aux_streams entry
    profile: phillips                  # phillips (default) | exponential | monochromatic (waves)
    transport_factor: 0.86             # c_V in (0, 1] (waves)
    period_kind: tm01                  # tm01 (default) | tm02 | tp (waves; names period role)
    on_missing: zero                   # zero (default, counted) | fail (waves)
    # wind_fraction: 0.015             # c_s in (0, 0.03] (required with wind_fraction)
    max_forcing_interval_h: 6.0        # hours; a warning where wave/wind records are further apart
```

- **Keys, defaults, and valid values** (strict parser: unknown keys, booleans
  for numbers, non-finite numbers, `wind_fraction` set with `source: waves`,
  and any of `profile`, `transport_factor`, `period_kind`, or `on_missing`
  set with `source: wind_fraction` are refused with `modules.stokes: ...`):

| Key | Default | Sources | Valid values and meaning |
|---|---|---|---|
| `source` | `waves` | all | `waves` (wave stream) or `wind_fraction` (10-m wind fraction, 2-D only). |
| `stream` | *(required)* | all | Name of a `data.aux_streams` entry: roles `ust0`, `vst0` (`m s-1`) plus in 3-D `hs` (`m`) and `<period_kind>` (`s`) for `waves`; roles `u10`, `v10` (`m s-1`) for `wind_fraction`. |
| `profile` | `phillips` | `waves` | `phillips`, `exponential`, or `monochromatic` (all carry the same transport `V_s` in 3-D; in 2-D `F(0) = 1` and only `ust0`/`vst0` are requested). |
| `transport_factor` | `0.86` | `waves` | Finite real number in `(0, 1]` (`c_V` in `V_s = c_V · (2π / T) · H_s² / 16`). |
| `period_kind` | `tm01` | `waves` | `tm01`, `tm02`, or `tp`: names the 3-D period role and is recorded without conversion (`tm02 <= tm01` overestimates or matches transport; `tp` has no fixed sign of bias). |
| `on_missing` | `zero` | `waves` | `zero` (missing `ust0`/`vst0` gives `+0.0` drift and counts in `stokes_missing_steps`) or `fail` (stage failure). |
| `wind_fraction` | *(required)* | `wind_fraction` | Finite real number in `(0, 0.03]` (fraction, not percent). Refused with `source: waves`. |
| `max_forcing_interval_h` | `6.0` | all | Finite real number `> 0` (hours). The run warns where the records of the stream are further apart ([surface_drift/setup.md](../surface_drift/setup.md) §3.3). |

- **Run shape, missing data, and scope rules:**
  - `source: wind_fraction` is refused in 3-D runs; both sources are refused
    in 2-D runs with `mode.sigma_layer` not null and not `0`, or with
    `mode.sigma_mean: true`.
  - In 3-D `waves`, a calm sea (`|u_s0| = 0`) never fails even when `hs` or
    the period is missing; a finite `|u_s0| > 0` with missing or invalid `hs`
    (`not in [0, 100] m`), invalid period (`< 0.1 s`), or `V_s = 0` fails the
    particle under both `on_missing` settings.
  - Inherits the `velocity_add` run scope (`docs/aux_streams.md` §9; on
    side-velocity C-grid meshes such as `mesh.nemo_grid: cgrid` and
    `mesh.type: mitgcm`, runs in 2-D and in 3-D with `source: waves`,
    [cgrid_modules.md](../cgrid_modules.md)) and is
    refused with `modules.iceberg`, with `source: wind_fraction` also with `oil` and `windage`, and with pure sea-ice mode (`modules.sea_ice` with `mode: pure`,
    `masked_primary_add`); allowed alongside two-state sea ice
    (`mode: two_state`), where frozen-in particles discard the Stokes term.
    Backward runs are allowed (`BackwardPolicy.ALLOW`).
- **Properties and global attributes:** with `source: waves` and
  `on_missing: zero`, declares the 1-D `(trajectory,)` `int32` summary
  property `stokes_missing_steps` (incremented via `update_state` from the
  step-start `passive_step` sample of `ust0`/`vst0` for `ALIVE` and
  `SURFACED` particles, but not for a particle that starts the step frozen in;
  persisted in restarts as `restart_extra_stokes_missing_steps`, unaffected by `output_float32`,
  joined by `utils/concat_trajectories.py`). Global attributes:
  `stokes_source`, `stokes_stream`, `stokes_depth_form` (`profile` |
  `surface`), `stokes_max_forcing_interval_s`, `stokes_velocity_caveat`
  (Eulerian-mean / wave-coupling caveat), plus in 3-D `waves`
  `stokes_profile`, `stokes_transport_factor`, `stokes_period_kind`, for
  `waves` `stokes_on_missing`, and for `wind_fraction`
  `stokes_wind_fraction`.
- **Tests:** unit, profile, guard, parser, run-shape, and preflight tests
  live in `tests/test_stokes.py`; configured physics runs in
  `tests/test_surface_drift_runs.py`; counter, resume, shard, cadence,
  attribute, `kelp info`, and scope runs in
  `tests/test_surface_drift_plumbing.py`.
