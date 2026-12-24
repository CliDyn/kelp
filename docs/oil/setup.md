# Oil: keys, forcing, and scope

> **Covers:** every key of `modules.oil`, which forcing each process needs and how often, backward runs, restarts and shards, combinations with other modules, 2-D and 3-D.
> **Index of the guide:** [oil.md](../oil.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/modules/oil.py:Oil`.

## 4. Configuration keys and forcing requirements

### 4.1 Configuration keys (`modules.oil`)

Unknown keys, booleans in place of numbers, and non-finite numbers are refused
at load (`modules.oil: ...`). Keys given as `null` count as unset. Legacy
aliases `medslik_n_sub` (fixed at 4 sub-steps) and `dt_vert` (use `dt_vert_s`)
are refused with specific guidance.

| Key | Units | Default | Valid range and rules |
|---|---|---|---|
| `record` | — | *(unset)* | Path to an `adios_db`-schema JSON file (relative to the config folder; tilde expanded). Mutually exclusive with `rho_kgm3`, `mu_pas`, `sigma_ow`. |
| `rho_kgm3` | `kg m-3` | *(required without `record`)* | Finite in `(600, 1100)`. Refused with `record`. |
| `mu_pas` | `Pa s` | *(required without `record`)* | Finite `> 0`. Refused with `record`. |
| `sigma_ow` | `N m-1` | *(required without `record`)* | Finite in `(0.001, 0.1)`. Refused with `record`. |
| `temp_var` | — | *(required)* | Non-empty variable name of temperature in the run's own output (must have kelvin or Celsius `units`). |
| `salt_var` | — | *(required)* | Non-empty variable name of salinity in the run's own output. |
| `evaporation` | — | `fingas_log` | `fingas_log`, `medslik`, or `none`. |
| `pct_d` | `%` | from `record`; required for `fingas_log` without `record` | Finite in `[0, 100]`. Mass percentage distilled at 180 °C; overrides a record's distillation cuts. |
| `f_max` | `1` | *(required unless `evaporation: none`)* | Finite in `(0, 1]`. Maximum evaporable mass fraction. |
| `p0_bar` | `bar` | *(required with `medslik`)* | Finite `> 0`. Initial vapour pressure. |
| `film_m` | `m` | *(required with `medslik`)* | Finite `> 0`. Slick thickness for MEDSLIK evaporation. |
| `vertical` | — | `true` in 3-D, `false` in 2-D | Boolean. `true` refused in 2-D and in backward runs; needs `z_levels[0] == 0`. |
| `entrainment` | — | same as `vertical` | Boolean. `true` requires `vertical: true`, `atmos_stream`, and either `waves_stream` or `sea_state: jonswap_from_wind`. |
| `sea_state` | — | `waves` | `waves` or `jonswap_from_wind`. |
| `fetch_m` | `m` | `170000.0` | Finite `> 0`. Fetch for `jonswap_from_wind`. |
| `period_kind` | — | `tp` | `tp`, `tm02`, or `tm01`. Wave period role read from `waves_stream` (recorded without conversion). |
| `sigma_log10` | `1` | `0.4` | Finite in `[0.1, 1]`. Log10 standard deviation of the droplet size distribution. |
| `rise_law` | — | `tkalich` | `tkalich` or `johansen2000`. |
| `windage` | `1` | `0.02` with `stokes`, `0.03` without | Finite fraction in `[0, 0.1]` (`0.02` is 2 %, not percent). Setting `0` disables wind drag. |
| `stokes_attribution` | — | `fitted_with_stokes` when `stokes` is active and `windage` is omitted | `fitted_with_stokes`, `fitted_without_stokes`, or `unknown`. Required with `stokes` (`waves`) and an explicit `windage`; refused without `stokes`. |
| `ice_ramp` | — | `false` | Boolean. `true` requires `ice_stream` (`fesom2` or `healpix` mesh stream). |
| `emulsification` | — | `true` with `record`, `false` without | Boolean. `true` requires both `record` and `atmos_stream`. |
| `y_max` | `1` | from `record` | Finite in `[0, 1)`. Overrides a record's maximum emulsion water content; refused without `record`. |
| `f_bull` | `1` | from `record` | Finite in `[0, 1]`. Overrides a record's emulsion onset fraction; refused without `record`. |
| `particle_mass_kg` | `kg` | `1.0` | Finite `> 0`. Release mass per particle when the seed file has no fifth column (unused when a weight column is present). |
| `mass_max_kg` | `kg` | `particle_mass_kg` (required with a seed weight column) | Finite `> 0`. Upper bound on release mass; fixes the default quantum across shards. |
| `mass_quantum_kg` | `kg` | `mass_max_kg * 2^-24` | Finite `>= sys.float_info.min`. Must satisfy `rint(mass_max_kg / q) < 2^53` (power of two) or `< 2^51` (otherwise). |
| `atmos_stream` | — | *(unset)* | Entry of `data.aux_streams` with vector roles `u10`, `v10` (`m s-1`). |
| `waves_stream` | — | *(unset)* | Entry of `data.aux_streams` with roles `hs` (`m`) and `<period_kind>` (`s`). |
| `ice_stream` | — | *(unset)* | Entry of `data.aux_streams` (`fesom2` or `healpix`) with roles `conc`, `u`, `v`. |
| `dt_vert_s` | `s` | `60.0` | Finite `> 0`. Target vertical sub-step for droplet rise (`n_sub = max(1, ceil(|dt| / dt_vert_s))`). |
| `max_forcing_interval_h` | `h` | `6.0` | Finite `> 0`. Maximum accepted interval between consecutive `atmos_stream` or `waves_stream` records. |
| `ice_max_interval_d` | `d` | `1.0` | Finite `> 0`. Maximum accepted interval between consecutive `ice_stream` records. |
| `seed` | — | `numerics.diffusion.seed` | Integer in `[0, 2^64)`. Seed for entrainment and droplet-size draws. |

### 4.2 Which forcing is needed for which process, and cadence limits

| Process | Source | Roles and units | Sampled when | Cadence limit |
|---|---|---|---|---|
| Seawater state (`rho_w`, `nu`) & Fingas `T` | primary ocean output | `temp_var` (K or °C), `salt_var` | Step start (`passive_step`) | Ocean output cadence |
| Wind drag (`windage > 0`) | `atmos_stream` | `u10`, `v10` (`m s-1`) | Every RK stage (`active_stage`) | `<= max_forcing_interval_h` (default `6 h`) |
| Entrainment breaking (`F_bw`), `jonswap_from_wind`, `medslik` evaporation, `emulsification` | `atmos_stream` | `u10`, `v10` (`m s-1`) | Step start (`passive_step`) | `<= max_forcing_interval_h` (default `6 h`) |
| Wave entrainment (`sea_state: waves`) | `waves_stream` | `hs` (`m`), `tp`/`tm02`/`tm01` (`s`) | Step start (`passive_step`) | `<= max_forcing_interval_h` (default `6 h`) |
| Ice drift ramp (`ice_ramp: true`) and wave damping `(1 - A)` | `ice_stream` (`fesom2` or `healpix`) | `conc` (auto-decided fraction/percent), `u`, `v` | Every RK stage (`active_stage` lock) and step end (`post_step`/`post_resolve`) | `<= ice_max_interval_d` (default `1 d`) |

Because breaking-wave entrainment `(U10 - 5)+` and emulsification `(U10 + 1)^2`
depend nonlinearly on wind speed, daily-mean winds substantially underestimate
entrainment and emulsification compared with hourly or 6-hourly forcing. KELP
therefore enforces `max_forcing_interval_h: 6.0` by default on both
`atmos_stream` and `waves_stream`; coarser forcing is accepted only when
`max_forcing_interval_h` is raised explicitly, and the chosen value is recorded
in `oil_max_forcing_interval_s`.

## 6. Backward runs, restarts, module combinations, and scope

### 6.1 Backward runs (`mode.time_dir < 0`)

- With `vertical: true` (the 3-D default), a backward run is **refused** before
  any output (`modules.oil: a backward oil run is defined for the surface slick
  only; valid: oil.vertical: false`).
- With `vertical: false` (2-D runs, or 3-D runs tracking only the surface
  slick), `oil` runs under `BackwardPolicy.FREEZE_STATE`: Stage 2 weathering is
  skipped (`backward_frozen_modules` records `oil`), wind drag reverses bit for
  bit with `time_dir`, the ice lock uses the same `alpha` with `time_dir *
  u_ice`, `stokes` reverses as configured, and `post_resolve` still books
  strandings and ice validity.

### 6.2 Restarts, sharding, and multi-realization

- Every `oil` property — including internal column-exchange properties and the
  nine trajectory counters — has `restart=True` and is persisted in checkpoints
  (`restart_extra_<name>`). On resume, `oil_mass` comes from the checkpoint
  rather than re-reading the seed weights, and `oil_q0` (`int64`) is validated
  against `|value| <= 2^53` before output.
- **Record changes on resume:** `canonical_config()` records the record's base
  file name (`record`) and the SHA-256 digest of its bytes (`record_sha256`),
  not its directory path. Moving an unchanged record file to another folder
  resumes cleanly; modifying the record file's bytes or substituting another
  file refuses `--resume` (reporting a mismatch on
  `modules.oil.config.record_sha256`).
- **T/S convention on resume:** `oil` implements `reads_ts_convention() = True`,
  so under `data.ts_convention: teos10` the convention enters both the resume
  run record and the statistics compatibility record; changing between `eos80`
  and `teos10` across legs or shards is refused.
- **Shards and realizations:** entrainment and droplet-size draws key on
  `(seed, real_id, pid, g)` with global particle id `pid` (including the shard
  offset), and the mass quantum comes from the configuration, so shards split
  with `utils/split_seeds.py` merge to the unsharded run bit for bit, and
  multiple realizations (`time.num_runs > 1`) draw independently.

### 6.3 Module combinations

| Partner module | Allowed with `oil`? | Rule |
|---|---|---|
| `stokes` (`source: waves`) | Yes | Recommended for surface and droplet Stokes drift; sets default `oil.windage` to `0.02` and requires `oil.stokes_attribution` if `oil.windage` is explicit. |
| `stokes` (`source: wind_fraction`) | Refused | Duplicates the oil slick's wind-parallel drag term. |
| `bgc_traits` | Refused | Both modules start a property (`bgc_n`, `oil_mass`) from the fifth seed column, of which there is one; refused with or without that column (`both declare initial_from 'seed_weight'`). |
| `buoyancy` | Refused | Both move particles vertically by incompatible rules. |
| `dvm` | Refused | Both move particles vertically by incompatible rules. |
| `windage` | Refused | `oil` carries its own slick wind drag (`oil.windage`). |
| `sea_ice` (`pure` or `two_state`) | Refused | Different particle type; oil in ice uses `oil.ice_ramp` with `ice_stream`. |
| `biofouling` | Refused | An oil slick is not a plastic sphere (rule `oil_biofouling`). |
| `regulated_sinking` | Refused | An oil slick is not a cell (rule `oil_regulated`). |

### 6.4 2-D and 3-D scope

`oil` runs on `fesom2` and `healpix` (`mesh.healpix_geometry: dual`) meshes in
2-D and 3-D z-level runs (`mode.uv_vertical: layer`), with `euler`, `rk2`, or
`rk4`, `numerics.temporal_reconstruction: linear`, horizontal diffusion off or
`split`/`split_rk`. A run that reads an auxiliary stream (`atmos_stream`,
`waves_stream`, `ice_stream`, or one of the `stokes` module) also needs
`time.on_exhausted: stop`; without any stream `cycle` is allowed. The following
are refused
before any output and in `kelp info`:

- `fesomc`, `fesom14`, `nemo` (`tpoint` or `cgrid`), `mitgcm`, and HEALPix `pixel`
  geometry;
- `numerics.integrator: rk45`, `numerics.temporal_reconstruction: pchip`,
  `mode.uv_vertical: linear`, and `combined` diffusion composition;
- in 2-D: `oil.vertical: true`, `mode.sigma_layer` other than `null` or `0`,
  and `mode.sigma_mean: true`;
- horizontal-velocity statistics items (`sums` on `u`/`v`, `age_moments` with
  `velocity: true`, `FlowSampler`) when `oil` declares a wind drag or ice lock;
- `numerics.beaching.enabled: true` with `resuspension` other than `never`.
