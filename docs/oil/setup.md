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
| `salt_var` | — | *(required)* | Non-empty variable name of salinity in the run's own output (`units` in `kg/kg` are refused before output). |
| `evaporation` | — | `fingas_log` | `fingas_log`, `medslik`, `fractions` (requires `record` with distillation cuts and `atmos_stream`), or `none`. Choice between laws: [physics.md](physics.md) §2.2. |
| `pct_d` | `%` | from `record`; required for `fingas_log` without `record` | Finite in `[0, 100]`. Mass percentage distilled at 180 degC; overrides a record's distillation cuts. Refused with `evaporation: fractions`. |
| `f_max` | `1` | *(required with `fingas_log` and `medslik`)* | Finite in `(0, 1]`. Maximum evaporable mass fraction. Refused with `evaporation: fractions`. |
| `p0_bar` | `bar` | *(required with `medslik`)* | Finite `> 0`. Initial vapour pressure. Refused with `evaporation: fractions`. |
| `film_m` | `m` | *(required with `medslik` and `fractions`)* | Finite `> 0`. Constant slick thickness for `medslik` and `fractions` evaporation (largest uncertainty of `fractions`, [physics.md](physics.md) §2.2). |
| `slick_diam_m` | `m` | `100.0` (with `fractions`) | Finite `> 0`. Along-wind slick length for `fractions` evaporation (weak influence, power `-1/9`). Refused with any other `evaporation` law. |
| `write_fractions` | — | `false` (with `fractions`) | Boolean. Writes `oil_c1` to `oil_c7` to trajectory output when `true`. Refused with any other `evaporation` law. |
| `vertical` | — | `true` in 3-D, `false` in 2-D | Boolean. `true` refused in 2-D and in backward runs; needs `z_levels[0] == 0`. |
| `entrainment` | — | same as `vertical` | Boolean. `true` requires `vertical: true`, `atmos_stream`, and either `waves_stream` or `sea_state: jonswap_from_wind`. |
| `sea_state` | — | `waves` | `waves` or `jonswap_from_wind`. |
| `fetch_m` | `m` | `170000.0` | Finite `> 0`. Fetch for `jonswap_from_wind`. |
| `period_kind` | — | `tp` | `tp`, `tm02`, or `tm01`. Wave period role read from `waves_stream` (recorded without conversion). |
| `sigma_log10` | `1` | `0.4` | Finite in `[0.1, 1]`. Log10 standard deviation of the droplet size distribution. |
| `rise_law` | — | `tkalich` | `tkalich` or `johansen2000`. |
| `windage` | `1` | `0.02` with `stokes`, `0.03` without | Finite fraction in `[0, 0.1]` (`0.02` is 2 %, not percent). Setting `0` disables wind drag. |
| `stokes_attribution` | — | `fitted_with_stokes` when `stokes` is active and `windage` is omitted | `fitted_with_stokes`, `fitted_without_stokes`, or `unknown`. Required with `stokes` (`waves`) and an explicit `windage`; refused without `stokes`. |
| `ice_ramp` | — | `false` | Boolean. `true` requires `ice_stream` on the run's own mesh (`fesom2`, `fvcom`, `healpix`, `nemo` with `nemo_grid: cgrid`, `mitgcm`, `icon`, `mom6`, `roms` or `lonlat_centre`). |
| `emulsification` | — | `true` with `record`, `false` without | Boolean. `true` requires both `record` and `atmos_stream`. |
| `y_max` | `1` | from `record` | Finite in `[0, 1)`. Overrides a record's maximum emulsion water content; refused without `record`. |
| `f_bull` | `1` | from `record` | Finite in `[0, 1]`. Overrides a record's emulsion onset fraction; refused without `record`. |
| `particle_mass_kg` | `kg` | `1.0` | Finite `> 0`. Release mass per particle when the seed file has no fifth column (unused when a weight column is present). |
| `mass_max_kg` | `kg` | `particle_mass_kg` (required with a seed weight column) | Finite `> 0`. Upper bound on release mass; fixes the default quantum across shards. |
| `mass_quantum_kg` | `kg` | `mass_max_kg * 2^-24` | Finite `>= sys.float_info.min`. Must satisfy `rint(mass_max_kg / q) < 2^53` (power of two) or `< 2^51` (otherwise). |
| `atmos_stream` | — | *(unset)* | Entry of `data.aux_streams` with vector roles `u10`, `v10` (`m s-1`). |
| `waves_stream` | — | *(unset)* | Entry of `data.aux_streams` with roles `hs` (`m`) and `<period_kind>` (`s`). |
| `ice_stream` | — | *(unset)* | Entry of `data.aux_streams` with the reader of the run's own mesh (`fesom2`, `fvcom`, `healpix`, `nemo`, `mitgcm`, `icon`, `mom6`, `roms` or `lonlat_centre`) and roles `conc`, `u`, `v`. |
| `dt_vert_s` | `s` | `60.0` | Finite `> 0`. Target vertical sub-step for droplet rise (`n_sub = max(1, ceil(|dt| / dt_vert_s))`). |
| `max_forcing_interval_h` | `h` | `6.0` | Finite `> 0`. The run warns where consecutive `atmos_stream` or `waves_stream` records are further apart (§4.2). |
| `ice_max_interval_d` | `d` | `1.0` | Finite `> 0`. The same for the `ice_stream` records. |
| `seed` | — | `numerics.diffusion.seed` | Integer in `[0, 2^64)`. Seed for entrainment and droplet-size draws. |

**Law-specific key refusals.** With `evaporation: fractions`, the keys `f_max`,
`pct_d`, and `p0_bar` have no effect and are refused, while `record` (with at
least two mass- or volume-fraction distillation cuts), `film_m`, and
`atmos_stream` are required. With `evaporation: fingas_log`, `medslik`, or
`none`, the keys `slick_diam_m` and `write_fractions` are refused.

**Per-particle memory (module properties).** Fixed properties declare 68 bytes
per particle in surface runs and 117 bytes with entrainment (+49 bytes). Adding
`record` adds 24 bytes (92 or 141 bytes). Selecting `evaporation: fractions`
adds seven `float64` properties (`oil_c1` to `oil_c7`, +56 bytes), for 148 bytes
per particle in surface runs and 197 bytes with entrainment.

### 4.2 Which forcing is needed for which process, and the interval of the records

| Process | Source | Roles and units | Sampled when | Warning when records are further apart than |
|---|---|---|---|---|
| Seawater state (`rho_w`, `nu`) & Fingas `T` | primary ocean output | `temp_var` (K or °C), `salt_var` | Step start (`passive_step`) | no warning |
| Wind drag (`windage > 0`) | `atmos_stream` | `u10`, `v10` (`m s-1`) | Every RK stage (`active_stage`) | `max_forcing_interval_h` (default `6 h`) |
| Entrainment breaking (`F_bw`), `jonswap_from_wind`, `medslik` or `fractions` evaporation, `emulsification` | `atmos_stream` | `u10`, `v10` (`m s-1`) | Step start (`passive_step`) | `max_forcing_interval_h` (default `6 h`) |
| Wave entrainment (`sea_state: waves`) | `waves_stream` | `hs` (`m`), `tp`/`tm02`/`tm01` (`s`) | Step start (`passive_step`) | `max_forcing_interval_h` (default `6 h`) |
| Ice drift ramp (`ice_ramp: true`) and wave damping `(1 - A)` | `ice_stream` (reader of the run's mesh) | `conc` (auto-decided fraction/percent), `u`, `v` | Every RK stage (`active_stage` lock) and step end (`post_step`/`post_resolve`) | `ice_max_interval_d` (default `1 d`) |

Because breaking-wave entrainment `(U10 - 5)+` and emulsification `(U10 + 1)^2`
depend nonlinearly on wind speed, daily-mean winds substantially underestimate
entrainment and emulsification compared with hourly or 6-hourly forcing. Waves
worked out from the wind (`jonswap_from_wind`) come out too small as well. A
monthly mean wind loses much more
([surface_drift/setup.md](../surface_drift/setup.md) §3.3), and longer means of
the ice drift too slowly ([sea_ice/pure.md](../sea_ice/pure.md) §3). KELP
therefore gives a warning where the records are further apart than the last
column says, and the run goes on with linear interpolation in time. A higher
value of the key silences the warning; `oil_max_forcing_interval_s` in the
output records the value for wind and waves.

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

- Every `oil` property — including internal column-exchange properties, the
  seven boiling fractions `oil_c1` to `oil_c7` under `evaporation: fractions`,
  and the nine trajectory counters — has `restart=True` and is persisted in
  checkpoints (`restart_extra_<name>`). On resume, `oil_mass` comes from the
  checkpoint rather than re-reading the seed weights, and `oil_q0` (`int64`) is
  validated against `|value| <= 2^53` before output. `canonical_config()`
  includes `slick_diam_m` and `write_fractions` only when `evaporation:
  fractions`; changing `film_m` or `slick_diam_m` across legs refuses `--resume`.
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
| `iceberg` | Refused | Icebergs run without any other module ([iceberg.md](../iceberg.md) §12). |

### 6.4 2-D and 3-D scope

`oil` runs in 2-D and in 3-D (`mode.uv_vertical: layer`), on:

- `mesh.type: fesom2` (capability rows `oil_fesom2_2d`, `oil_fesom2_z`),
- `mesh.type: healpix` with `mesh.healpix_geometry: dual` (`oil_healpix_2d`,
  `oil_healpix_z`),
- `mesh.type: fesomc` and `fvcom` (`oil_nodes`), on sigma layers in 3-D, and
- meshes with velocities on the cell sides: `mesh.type: nemo` with
  `mesh.nemo_grid: cgrid`, `mesh.type: mitgcm`, `oceananigans`, `mom6`, `icon`, `roms` and `lonlat_centre` (`oil_side_2d` in 2-D,
  `side_3d_oil` in 3-D, with `roms` `side_terrain`),

with `euler`, `rk2`, or `rk4`, `numerics.temporal_reconstruction: linear`, and
horizontal diffusion off or `split`/`split_rk` (on C-grid meshes, `scheme:
uniform` or 3-D `hastings1970`, isotropic `kh_zonal == kh_meridional` with `nemo_partial_cells:
shrunk` in 3-D, and optional vertical `A_z` mixing; see [nemo/vertical_and_mixing.md](../nemo/vertical_and_mixing.md)
§4b and [mitgcm/vertical_and_sampling.md](../mitgcm/vertical_and_sampling.md) §4). Under `time.on_exhausted: cycle` the
streams (`atmos_stream`, `waves_stream`, `ice_stream`, and those of the `stokes` module)
repeat with the ocean ([aux_streams/repeating.md](../aux_streams/repeating.md)).

The following are refused before any output and in `kelp info`:

- `fesom14`, and `nemo` with `nemo_grid: tpoint` (capability row
  `oil_other`: `"oil does not run on this mesh in this version"`);
- HEALPix `pixel` geometry (`"modules.oil: a once-per-step sample of '<var>'
  from the run's own output is not available on the HEALPix pixel geometry in
  this version; valid: mesh.healpix_geometry: dual, or the module's settings
  that read no field"`, or `"modules.oil: velocity terms on a HEALPix mesh need
  the dual geometry (mesh.healpix_geometry pixel); valid: mesh.healpix_geometry:
  dual"`);
- `numerics.integrator: rk45` (capability row `rk45`: `"the adaptive RK45 step
  has no module hooks"`);
- `numerics.temporal_reconstruction: pchip` (`"modules.oil: a once-per-step
  sample of '<var>' from the run's own output is not defined with
  temporal_reconstruction: pchip in this version; valid: linear"`, or with
  velocity terms `"modules.oil: the PCHIP reconstruction is not supported with
  velocity terms in this version; valid: numerics.temporal_reconstruction:
  linear"`);
- `mode.uv_vertical: linear` (`"modules.oil: mode.uv_vertical: linear; valid:
  layer (the generic driver of the slick's wind and ice terms)"`);
- `combined` diffusion composition (pair rule `oil_combined`: `"the combined
  composition adds the diffusion kick inside the Euler step, where the slick's
  wind and ice terms cannot act"`);
- in 2-D: `oil.vertical: true` (`"vertical needs a 3-D run (mode.Fdrift3D:
  true); valid: vertical: false"`), `mode.sigma_layer` other than `null` or
  `0`, and `mode.sigma_mean: true`;
- an `ice_stream` with `reader: cf_latlon` (`"modules.oil: the ice velocity
  (...) of data.aux_streams.<name> must be on the run's own mesh, and the
  stream has the reader cf_latlon; valid: an aux stream with the reader of the
  run's mesh"`);
- any seed row with a non-zero release depth (`"release depth <z> m at seed row
  <n>; valid: 0 (a surface release; subsurface releases arrive in a later
  version)"`);
- backward runs (`mode.time_dir < 0`) with `vertical: true` (`"modules.oil: a
  backward oil run is defined for the surface slick only; valid: oil.vertical:
  false"`);
- horizontal-velocity statistics items (`sums` on `u`/`v`, `age_moments` with
  `velocity: true`, `FlowSampler`) when `oil` declares wind drag or an ice lock
  (`"<path>: u is the primary velocity sample, not the particle's velocity, in
  a run with velocity terms (modules: oil); remove u and v here"`, or with
  `ice_ramp: true`: `"<path>: the run locks particles to the ice velocity, so u
  would report another velocity than the run's (modules: oil); remove u and v
  here"`);
- `numerics.beaching.enabled: true` with `resuspension` other than `never`, on
  every mesh (`"modules.oil: numerics.beaching.resuspension: <value> is refused
  with this module: a beached oil particle would return to the water as a
  neutral particle without a droplet diameter; valid: never"`).

### 6.5 C-grid meshes

On meshes with velocities on the cell sides (`mesh.type: nemo` with
`mesh.nemo_grid: cgrid`, `mitgcm`, `oceananigans`, `mom6`, `icon`, `roms`, `lonlat_centre`),
`numerics.uv_interp` is set to `side` automatically and `oil` reads each field as follows:

- **Temperature and salinity (`temp_var`, `salt_var`):** the value of the
  containing T-cell from the run's own output, linear in depth between the centres of its
  layers (`numerics.sample_interp: nearest`: the value of the layer), blended linearly in
  time between bracketing records with no horizontal interpolation between
  cells; at and below the floor of a wet cell the lowest wet layer holds
  ([cgrid_modules.md](../cgrid_modules.md) §2).
- **Sea ice (`ice_ramp: true`, `ice_stream`; not on `oceananigans`):** the ice speeds on the cell sides
  (interpolated by the C-grid flux scheme) and the ice
  concentration of the containing cell, read through a `data.aux_streams` entry
  whose `reader` is the reader of the run's own mesh. The
  cell rules, missing-speed handling, and the refusal of misplaced speeds
  are identical to two-state sea ice and are documented in
  [sea_ice/cgrid.md](../sea_ice/cgrid.md) §14 (NEMO, MITgcm) and [sea_ice/more_models.md](../sea_ice/more_models.md) §15 (ICON-O, MOM6, ROMS, `lonlat_centre`).
- **Wind and waves (`atmos_stream`, `waves_stream`):** sampled at the particle
  position from auxiliary streams with `reader: cf_latlon` or `reader: healpix`
  ([aux_streams.md](../aux_streams.md)); other fields than sea ice from the reader of a
  C-grid mesh are refused.
- **Bed for droplets (3-D):** the floor of the containing cell (with its own
  partial bottom-cell thickness) minus 1 mm (`BED_GAP = 1e-3 m`,
  `numerics/side_velocity.py:module_bed`). Both entrainment intrusion depths
  and droplet clamping stop at this bed.

**The coast.** On a C-grid mesh, no ocean current crosses a closed cell side,
but wind drag, Stokes drift, and horizontal diffusion kicks can push a slick
(or droplet) onto or across land:

- With `numerics.beaching` enabled (`criteria: [on_failure]`, `resuspension:
  never`; [beaching.md](../beaching.md) section 6), a parcel whose step ends on
  or crosses land strands as `BEACHED` (reason `NONE`) at its step-start
  position in the water and keeps its remaining `oil_mass` without further
  weathering.
- Without beaching, a parcel whose step ends on or crosses land ends as
  `OUTSIDE` (reason `OUT_OF_BOUNDS`) at its step-start position and keeps its
  remaining `oil_mass` there (and a seed placed in a land cell starts `OUTSIDE`
  before `oil` acts on it).
- In both cases, the weighted `budget` item (`statistics.weights.property:
  oil_mass`, [oil/mass_budget.md](mass_budget.md) section 3) records the
  parcel's mass in that status (`beached` or `outside`), so all statuses plus
  evaporated mass sum to the released mass in whole quanta.
- `numerics.beaching.resuspension` other than `never` is refused with `oil` on
  every mesh.
- Steps across land are stopped along the straight line from start to end on
  every mesh ([beaching.md](../beaching.md) section 7); still keep `numerics.dt`
  short against the scales of the flow and the coast because a stopped step
  ends at its start position.

#### Example: 3-D oil spill on NEMO (`nemo_grid: cgrid`) with wind, waves, and ice

```yaml
mode:
  Fdrift2D: false
  Fdrift3D: true
  time_dir: 1.0
  track_failure_reason: true

numerics:
  dt: 600.0
  integrator: rk4
  temporal_interp: true
  beaching:
    enabled: true
    criteria: [on_failure]
    resuspension: never

mesh:
  type: nemo
  meshpath: path/to/mesh_mask.nc
  nemo_grid: cgrid
  rotation: fesom2

data:
  ncinput: path/to/nemo_grid_T.nc
  ncinput_u: path/to/nemo_grid_U.nc
  ncinput_v: path/to/nemo_grid_V.nc
  inicloud: path/to/spill_seeds.dat
  output_path: tracks_oil_nemo.zarr
  time_stamp: centre
  time_window: 5 d
  aux_streams:
    atmos:
      reader: cf_latlon
      path: path/to/wind_10m_*.nc
      variables: {u10: u10, v10: v10}
      time_averaging: instant
    waves:
      reader: cf_latlon
      path: path/to/waves_*.nc
      variables: {hs: swh, tp: pp1d}
      time_averaging: instant
    ice:
      reader: nemo
      path:
        - path/to/siu_SIday.nc
        - path/to/siv_SIday.nc
        - path/to/siconc_SIday.nc
      variables: {u: siu, v: siv, conc: siconc}
      time_stamp: centre
      time_window: calendar_day

time:
  start_time_idx: 0
  n_steps: 720
  on_exhausted: stop

modules:
  oil:
    rho_kgm3: 880.0
    mu_pas: 0.05
    sigma_ow: 0.022
    temp_var: thetao
    salt_var: so
    evaporation: fingas_log
    pct_d: 15.0
    f_max: 0.6
    atmos_stream: atmos
    waves_stream: waves
    ice_stream: ice
    ice_ramp: true
    mass_max_kg: 2.0
```

#### Example: 3-D oil spill on MITgcm with wind, waves, and ice

```yaml
mode:
  Fdrift2D: false
  Fdrift3D: true
  time_dir: 1.0
  track_failure_reason: true

numerics:
  dt: 600.0
  integrator: rk4
  temporal_interp: true
  beaching:
    enabled: true
    criteria: [on_failure]
    resuspension: never

mesh:
  type: mitgcm
  meshpath: path/to/mitgcm_grid.nc

data:
  ncinput: path/to/mitgcm_ocean.nc
  inicloud: path/to/spill_seeds.dat
  output_path: tracks_oil_mitgcm.zarr
  time_averaging: mean
  aux_streams:
    atmos:
      reader: cf_latlon
      path: path/to/wind_10m_*.nc
      variables: {u10: u10, v10: v10}
      time_averaging: instant
    waves:
      reader: cf_latlon
      path: path/to/waves_*.nc
      variables: {hs: swh, tp: pp1d}
      time_averaging: instant
    ice:
      reader: mitgcm
      path: path/to/mitgcm_seaice.nc
      variables: {u: SIuice, v: SIvice, conc: SIarea}
      time_averaging: mean

time:
  start_time_idx: 0
  n_steps: 720
  on_exhausted: stop

modules:
  oil:
    rho_kgm3: 880.0
    mu_pas: 0.05
    sigma_ow: 0.022
    temp_var: THETA
    salt_var: SALT
    evaporation: fingas_log
    pct_d: 15.0
    f_max: 0.6
    atmos_stream: atmos
    waves_stream: waves
    ice_stream: ice
    ice_ramp: true
    mass_max_kg: 2.0
```
