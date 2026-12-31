# Surface drift: recipes, keys, refusals

> **Covers:** configuration recipes, every key of `windage` and `stokes`, the refusals with their messages, sea ice, and combinations with other modules.
> **Index of the guide:** [surface_drift.md](../surface_drift.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/modules/windage.py:Windage`, `src/kelp/modules/stokes.py:Stokes`, `src/kelp/engine/streams.py:check_cadence`, `src/kelp/engine/registry.py:_apply_for_run`, `src/kelp/api/specs.py:RunShape`.

## 2. Configuration recipes

All paths below are relative placeholders; relative paths in a YAML config
resolve against the config file's directory.

### 2.1 Reanalysis 10-m wind on a regular latitude-longitude grid

```yaml
data:
  ncinput: path/to/fesom2_output
  inicloud: path/to/seeds_3d.dat
  output_path: tracks_windage.zarr
  time_averaging: mean
  aux_streams:
    atmos:                            # hourly 10-m wind, NetCDF on a regular lat-lon grid
      reader: cf_latlon
      path: forcing/wind_10m_2005_*.nc
      variables:
        u10: u10                      # role u10 <- file's eastward 10-m wind
        v10: v10                      # units attribute "m s**-1" is in the m s-1 class
      time_averaging: instant         # hourly analyses are instants
      # longitude, latitude, and time (also valid_time) are found by CF attributes;
      # descending latitudes and 0..360 longitudes are normalised by cf_latlon

modules:
  windage:
    stream: atmos
    wind_factor: 0.03                 # fraction: 0.03 is 3 % of the 10-m wind
    # depth: 0.1                      # default: linear taper from the surface to 0.1 m
    # relative_wind: false            # default: absolute wind
    # max_forcing_interval_h: 6       # default: a warning for records > 6 h apart
```

For per-particle windage factors (a mixed set of floating objects), read `α`
from column 7 or higher of `data.inicloud` (columns 1–6 belong to the seed
file: `lon lat depth release_sec weight cluster`):

```yaml
modules:
  windage:
    stream: atmos
    wind_factor: {source: seed_column, column: 7}   # fractions in [0, 0.1]
```

### 2.2 Wave product Stokes drift, alone or with windage

```yaml
data:
  aux_streams:
    waves:                            # hourly wave parameters on a 0.5-degree grid
      reader: cf_latlon
      path: forcing/waves_2005_*.nc
      variables:                      # map each role to the product's variable names
        ust0: ust                     # eastward surface Stokes drift, m s-1
        vst0: vst                     # northward surface Stokes drift, m s-1
        hs: swh                       # significant wave height, m (3-D only)
        tm01: mp1                     # first-moment mean wave period, s (3-D only)
      time_averaging: instant

modules:
  stokes:
    stream: waves
    # source: waves                   # default
    # profile: phillips               # default; or exponential, monochromatic
    # transport_factor: 0.86          # default
    # period_kind: tm01               # default; tm02 or tp only when product lacks tm01
    # on_missing: zero                # default: masked Stokes sample -> +0.0, counted
```

Running `windage` and `stokes` (`source: waves`) together requires
`stokes_attribution` under `modules.windage`:

```yaml
modules:
  windage:
    stream: atmos
    wind_factor: 0.03
    stokes_attribution: fitted_without_stokes   # or fitted_with_stokes, unknown
  stokes:
    stream: waves
```

Both modules may also read from the **same** auxiliary stream if one archive
stores wind and wave variables on one grid and time axis. See
`examples/config_surface_drift.yaml` for a complete runnable template.

### 2.3 Explicit wind-fraction Stokes drift (2-D only)

```yaml
modules:
  stokes:
    source: wind_fraction
    stream: atmos                     # roles u10, v10
    wind_fraction: 0.015              # u_s0 = 0.015 * U10, at the surface
```

### 2.4 Wind on the run's own mesh (`fesom2`) and on HEALPix pixels (`healpix`)

A forced FESOM2 run that wrote its forcing wind as daily node files
(`uwind.fesom.<year>.nc`, `vwind.fesom.<year>.nc`) reads it as a `fesom2`
stream on the run's own mesh. If the native forcing files carry no `units`
attribute, supply `units: m s-1` in the stream mapping (confirm the variable
names and units against the product's documentation). Daily wind gives a
warning (§3.3), which `max_forcing_interval_h: 24` silences:

```yaml
data:
  aux_streams:
    forcing_wind:
      reader: fesom2
      path: path/to/fesom2_output     # uwind.fesom.<year>.nc, vwind.fesom.<year>.nc
      variables:
        u10: {name: uwind, units: m s-1}
        v10: {name: vwind, units: m s-1}
      time_averaging: mean            # daily means stamped at the end of their day

modules:
  windage:
    stream: forcing_wind
    wind_factor: 0.03
    max_forcing_interval_h: 24        # no warning for daily records (default 6 h)
```

Wind or waves on HEALPix pixels are read directly, at any `nside` and pixel ordering and
on any ocean mesh. A remap to a latitude-longitude grid is not needed
([aux_streams/healpix.md](../aux_streams/healpix.md)):

```yaml
data:
  aux_streams:
    atmos:
      reader: healpix
      path: path/to/wind_hourly.zarr
      variables:
        u10: {name: 10u, units: m s-1}
        v10: {name: 10v, units: m s-1}
      time_averaging: instant         # snapshots
```

## 3. Configuration keys and exact refusal messages

Both parsers are strict: unknown keys are refused naming the valid keys, and
a boolean is never accepted as a number. Parse and run-shape (`for_run`)
refusals are raised during `load_config` (printed by `kelp info` as
`error: modules.<name>: ...`, exit status `1`). Preflight refusals are raised
after loading the mesh, dataset, and seeds (printed by `kelp info` as
`error: modules.<name>: ...` as well, exit status `1`). The messages below
show the text after the `modules.<name>: ` prefix.

### 3.1 `modules.windage`

| Key | Default | Valid values |
|---|---|---|
| `stream` | *(required)* | Name of a `data.aux_streams` entry with roles `u10`, `v10`. |
| `wind_factor` | *(required)* | Finite number in `[0, 0.1]` (fraction, not percent), or `{source: seed_column, column: k}` with integer `k >= 7`. |
| `depth` | `0.1` | Finite number of metres in `(0, 10]`, or `surface_only`. |
| `relative_wind` | `false` | `true` or `false`. |
| `stokes_attribution` | *(unset)* | `fitted_with_stokes`, `fitted_without_stokes`, or `unknown`; required with `modules.stokes` (`source: waves`), refused without `modules.stokes`. |
| `max_forcing_interval_h` | `6.0` | Finite number of hours `> 0`; the run warns where records are further apart (§3.3). |

Refusals:

| Stage | Condition | Message (after `modules.windage: `) |
|---|---|---|
| parse | unknown key | `unknown key <k>; valid: stream, wind_factor, depth, relative_wind, stokes_attribution, max_forcing_interval_h` |
| parse | `stream` missing or `null` | `stream is required; valid: the name of a data.aux_streams entry with the roles u10 and v10` |
| parse | `stream` empty or not a string | `stream: <v>; valid: the name of a data.aux_streams entry with the roles u10 and v10` |
| parse | `wind_factor` missing | `wind_factor is required; valid: a fraction in [0, 0.1] (0.03 is 3 %), or {source: seed_column, column: k} with k >= 7` |
| parse | `wind_factor` outside `[0, 0.1]`, non-finite, or `bool` | `wind_factor: <v>; valid: a fraction in [0, 0.1] (0.03 is 3 %), not a percent` |
| parse | `wind_factor` mapping missing `source` | `wind_factor.source is required; valid: seed_column` |
| parse | `wind_factor.source` invalid | `wind_factor.source: <v>; valid: seed_column` |
| parse | `wind_factor` mapping unknown key | `wind_factor: unknown key <k>; valid: source, column` |
| parse | `wind_factor.column` missing | `wind_factor.column is required; valid: an integer >= 7 (columns 1-6 are the seed file's own)` |
| parse | `wind_factor.column` not an integer `>= 7` | `wind_factor.column: <v>; valid: an integer >= 7 (columns 1-6 are the seed file's own)` |
| parse | `depth` invalid (e.g. `0`, `10.5`, `surface`) | `depth: <v>; valid: a finite depth in m with 0 < depth <= 10, or surface_only` |
| parse | `relative_wind` not a boolean | `relative_wind: <v>; valid: true or false` |
| parse | `stokes_attribution` invalid | `stokes_attribution: <v>; valid: fitted_with_stokes, fitted_without_stokes, unknown` |
| parse | `max_forcing_interval_h` invalid | `max_forcing_interval_h: <v>; valid: a finite number of hours > 0` |
| `for_run` | 2-D run with `mode.sigma_layer` not null and not `0` | `the wind drag acts at the surface; this 2-D run tracks layer <L> (mode.sigma_layer); valid: mode.sigma_layer null or 0` |
| `for_run` | 2-D run with `mode.sigma_mean: true` | `the wind drag acts at the surface; this 2-D run asks for the vertical mean (mode.sigma_mean: true); valid: mode.sigma_mean false` |
| preflight | non-finite value in seed column `k` | seed reader's message: `seed file '<path>': line <n>: column <k>: '<val>' is not finite; valid: a finite number in column <k>` |
| preflight | finite seed-column values outside `[0, 0.1]` | `wind_factor (seed column <k>): <N> particles outside [0, 0.1], the first at seed row <r> (<val>); valid: fractions (0.03 is 3 %)` |
| preflight | `stokes` (`waves`) in run without `stokes_attribution` | `stokes_attribution is required with the stokes module: a wind factor fitted to drifter tracks may already contain the Stokes drift; valid: fitted_with_stokes, fitted_without_stokes, unknown` |
| preflight | `stokes_attribution` set without `stokes` | `stokes_attribution: <v> has no effect without the stokes module; remove it` |
| preflight | `stokes` (`wind_fraction`) in run | `the stokes module with source wind_fraction adds a fixed fraction of the 10-m wind along the wind, the same term as windage; use one of the two` |

### 3.2 `modules.stokes`

| Key | Default | Valid values |
|---|---|---|
| `source` | `waves` | `waves` or `wind_fraction`. |
| `stream` | *(required)* | Name of a `data.aux_streams` entry with roles `ust0`, `vst0` (+ `hs` and the period role in 3-D) for `waves`, or `u10`, `v10` for `wind_fraction`. |
| `profile` | `phillips` | `phillips`, `exponential`, or `monochromatic` (`waves` only). |
| `transport_factor` | `0.86` | Finite number in `(0, 1]` (`waves` only). |
| `period_kind` | `tm01` | `tm01`, `tm02`, or `tp` (`waves` only); names the period role in 3-D. |
| `on_missing` | `zero` | `zero` or `fail` (`waves` only). |
| `wind_fraction` | *(unset)* | Finite number in `(0, 0.03]`; required with `wind_fraction`, refused with `waves`. |
| `max_forcing_interval_h` | `6.0` | Finite number of hours `> 0`; the run warns where records are further apart (§3.3). |

Refusals:

| Stage | Condition | Message (after `modules.stokes: `) |
|---|---|---|
| parse | unknown key | `unknown key <k>; valid: source, stream, profile, transport_factor, period_kind, on_missing, wind_fraction, max_forcing_interval_h` |
| parse | `source` invalid | `source: <v>; valid: waves, wind_fraction` |
| parse | `stream` missing or `null` | `stream is required; valid: the name of a data.aux_streams entry with the roles ust0, vst0, hs and <period_kind> (source waves) or u10 and v10 (source wind_fraction)` |
| parse | `stream` empty or not a string | `stream: <v>; valid: the name of a data.aux_streams entry with the roles ust0, vst0, hs and <period_kind> (source waves) or u10 and v10 (source wind_fraction)` |
| parse | `profile` invalid | `profile: <v>; valid: phillips, exponential, monochromatic` |
| parse | `transport_factor` invalid | `transport_factor: <v>; valid: a finite number in (0, 1]` |
| parse | `period_kind` invalid | `period_kind: <v>; valid: tm01, tm02, tp` |
| parse | `on_missing` invalid | `on_missing: <v>; valid: zero, fail` |
| parse | `wind_fraction` missing with `wind_fraction` | `wind_fraction is required with source wind_fraction; valid: a fraction in (0, 0.03] (0.015 is 1.5 %)` |
| parse | `wind_fraction` outside `(0, 0.03]`, non-finite, or `bool` | `wind_fraction: <v>; valid: a fraction in (0, 0.03] (0.015 is 1.5 %), not a percent` |
| parse | `wind_fraction` set with `waves` | `wind_fraction has no effect with source waves; remove it` |
| parse | `profile`, `transport_factor`, `period_kind`, or `on_missing` set with `wind_fraction` | `<key> has no effect with source wind_fraction (the term acts at the surface only); remove it` |
| parse | `max_forcing_interval_h` invalid | `max_forcing_interval_h: <v>; valid: a finite number of hours > 0` |
| `for_run` | `wind_fraction` in a 3-D run | `source wind_fraction has no depth scale and is refused in 3-D runs; valid: source waves` |
| `for_run` | 2-D run with `mode.sigma_layer` not null and not `0` | `the Stokes drift is a surface value in a 2-D run; this run tracks layer <L> (mode.sigma_layer); valid: mode.sigma_layer null or 0` |
| `for_run` | 2-D run with `mode.sigma_mean: true` | `the Stokes drift is a surface value in a 2-D run; this run asks for the vertical mean (mode.sigma_mean: true); valid: mode.sigma_mean false` |

### 3.3 Interval of the records, units, and scope refusals

Where two consecutive records that the run needs are further apart than
`max_forcing_interval_h` (default 6 h, plus 60 s), `kelp info` and the run give
a warning, and the run goes on; wind and waves are interpolated linearly in
time. The interval is measured on the decoded source timestamps before any
midpoint shift ([aux_streams.md](../aux_streams.md) §4). A higher value of the key
silences the warning and changes nothing in the drift. For daily wind the
warning reads:

```text
data.aux_streams.<stream>: role u10: the interval between records <i> and <j> (<t_i> .. <t_j>) is 1 day (86400 s), longer than the 21600 s of modules.windage.max_forcing_interval_h; the run interpolates linearly in time between the records and misses all that is shorter (a larger max_forcing_interval_h silences this warning)
```

**What longer means lose.** A mean wind is the mean of a vector. Where the wind
turns within the averaging period its parts cancel, so a monthly mean wind is
much weaker than the wind itself and has no storms. The drift from `windage`,
and from `stokes` with `source: wind_fraction`, is then too slow: the steady
part of the wind still acts, but the way back and forth and the spreading by
changing winds are lost. Mean surface Stokes vectors of a wave
product lose the same. Processes that grow with the speed of the wind lose
their mean too: waves worked out from the wind and entrainment
([oil/setup.md](../oil/setup.md) §4.2), and the erosion of icebergs by waves
([iceberg/inputs.md](../iceberg/inputs.md) §4). Interpolating the means to
shorter intervals brings none of this back. Take hourly to 6-hourly wind where
it exists, also beside a coarser ocean: a stream has its own time axis.

Stream units are checked without conversion ([aux_streams.md](../aux_streams.md) §5): `u10`/`v10`
and `ust0`/`vst0` require `m s-1`, `hs` requires `m` (`m`, `meter`, `metre`,
`meters`, `metres`), and the period role requires `s` (`s`, `second`,
`seconds`, `sec`). Missing streams or roles, unused streams, and calendar or
coverage mismatches are refused by the auxiliary-stream checks before any
output.

Because both modules declare `velocity_add` kernels, they inherit the
`velocity_add` run scope ([aux_streams.md](../aux_streams.md) §9):

- **Supported:** `mesh.type: fesom2`, `fesom14`, `fesomc`, `fvcom` or `healpix` (`dual`) in 2-D or 3-D
  (`mode.uv_vertical: layer` or `linear`; on `fesom14` the velocities sit on the levels, so the key stays unset), and side-velocity C-grid meshes
  (`mesh.nemo_grid: cgrid`, `mesh.type: mitgcm`, `oceananigans`, `mom6`, `icon`, `roms` or
  `lonlat_centre`, [cgrid_modules.md](../cgrid_modules.md)) in 2-D and 3-D, also on
  the layers of `roms` that follow the bottom (with diffusion off, `uniform` horizontal diffusion
  -- isotropic `kh_zonal == kh_meridional` in 3-D -- or 3-D `hastings1970`, and vertical `A_z` mixing
  in 3-D); integrators `euler`, `rk2`, or `rk4`, `temporal_reconstruction: linear`,
  diffusion off or `split`/`split_rk` (`fesom2`, `fesom14`, `fesomc`, `fvcom` and `healpix`; `em`/`m1` is refused on `fesom14`), vertical `A_z`
  kick (3-D), and any `mesh.rotation`.
- **Refused:** `nemo` with `nemo_grid: tpoint`,
  HEALPix `pixel`, `rk45`, `pchip`, `combined`
  diffusion, `stokes` with `source: wind_fraction`
  in 3-D, and in-run statistics consumers of horizontal velocity (`sums`
  `u`/`v`/`u_eddy`/`v_eddy`, `statistics.references`, `age_moments`
  `velocity`/`davis`, `log_properties` or `along_path.extrema` naming `u`/`v`,
  and `FlowSampler`/`sample_velocity`). Position-based statistics items
  (`counts`, `crossings`, `regions`, `snapshots`, `face_transports`, `budget`,
  `failures`, etc.) work unchanged on the drifted positions.

In a 3-D run, a passive particle follows the water and does not stay at the
surface; a few centimetres of sinking already weaken a wind drift with the
default taper of `0.1 m` (and with `depth: surface_only` the wind is lost in
the first steps). For floating objects use a 2-D run, or add `modules.buoyancy`
with a negative `w_sink` (`surface_outcome: to_surfaced`, or `clamp_alive`
without vertical mixing, which gives practically the 2-D tracks;
[physics.md](physics.md) §1.1).

### 4.3 Sea ice

- **Ocean runs:** neither `windage` nor `stokes` checks sea-ice concentration.
  A particle drifting under sea ice receives whatever wind and wave fields the
  auxiliary streams provide. Many wave archives mask integrated wave outputs
  under sea ice above a model-dependent ice-cover threshold (for example
  ECWAM's `CITHRSH` in `outsetwmask.F90`); with `on_missing: zero` those
  masked samples give zero Stokes drift and are counted in
  `stokes_missing_steps`, without KELP assuming any ice threshold. Applying
  open-water windage under sea ice is a documented limitation of ocean runs.
- **Pure sea-ice runs (`modules.sea_ice` with `mode: pure`):** combining
  `modules.sea_ice` in `mode: pure` with `modules.windage` or `modules.stokes`
  is **refused** before any output and in `kelp info` by pair rule
  `masked_primary_add`:
  `"velocity terms would be added to a masked ice velocity, a combination this version does not define"`.
- **Two-state sea-ice runs (`modules.sea_ice` with `mode: two_state`):**
  combining `modules.sea_ice` in `mode: two_state` with `modules.windage`
  and/or `modules.stokes` is **allowed**. Particles in water (`ALIVE`) receive
  the ocean velocity plus windage and Stokes drift; particles locked in sea ice
  (`SURFACED` with reason `FROZEN_IN`) move at the sea-ice stream velocity
  alone and discard any windage or Stokes terms while locked (`sea_ice/two_state.md`
  §10); a wave sample missing there is not counted in `stokes_missing_steps`.

### 4.4 Combining with other modules

- **`windage` + `stokes` (`source: waves`):** allowed when
  `modules.windage.stokes_attribution` is set. Both modules write the
  multi-writer resource `velocity.add`, so the registry orders them by name
  (`stokes`, then `windage`), sums `S = Δu_s + Δu_w`, and records
  `velocity_add_modules = "stokes windage"`.
- **`buoyancy`:** allowed. `SURFACED` particles get `d = 0`, receiving full
  windage and full surface Stokes drift `u_s0` even when their horizontal RK
  stages lie slightly below the surface; `ALIVE` particles below `D` get no
  windage and depth-attenuated Stokes drift `u_s0 · F(d)`; `SETTLED` particles
  get neither term and are not counted in `stokes_missing_steps`.
- **`data.eddy_velocity`:** a warning. The eddy-induced velocity moves the properties of the
  water, not bodies at the surface, but particles with `windage` or `stokes` get it too.
- **`dvm`:** allowed; both horizontal terms act at each particle's current
  depth.
- **`oil`:** `windage` + `oil` is refused (rule `oil_windage`: `oil` carries its
  own wind drag on the slick, `oil.windage`). `stokes` with `source: waves` is
  allowed with `oil`; `source: wind_fraction` is refused (`oil/setup.md` §6.3).
- **`iceberg`:** refused with both modules. The drift of a berg already contains the drag
  of the wind, and it has no term for the Stokes drift ([iceberg.md](../iceberg.md)).
