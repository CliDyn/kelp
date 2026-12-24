# Surface drift (`modules.windage`, `modules.stokes`)

> **Covers:** horizontal surface-drift velocity terms from the built-in
> `windage` (`kelp.modules.windage`, module id `35`) and `stokes`
> (`kelp.modules.stokes`, module id `36`) physics modules — equations and
> depth profiles, YAML configuration and worked recipes, every parse,
> run-shape, and preflight refusal, auxiliary-stream requirements and
> cadence, missing data and the masked coastal band, sea ice and module
> combinations, backward tracking and densities, output attributes,
> `stokes_missing_steps`, restarts, sharding, and `kelp info`.
> **Does not cover:** auxiliary stream configuration, readers, clocks, and
> units (see `aux_streams.md`), general run configuration (see
> `configuration.md`), the step loop and generic RK driver (see
> `architecture.md`), or internal module-author contracts (see
> `dev/engine.md`).
>
> **Code:** `src/kelp/modules/windage.py:Windage`,
> `src/kelp/modules/windage.py:windage_2d_absolute`,
> `src/kelp/modules/windage.py:windage_2d_relative`,
> `src/kelp/modules/windage.py:windage_taper_absolute`,
> `src/kelp/modules/windage.py:windage_taper_relative`,
> `src/kelp/modules/windage.py:windage_surface_only_absolute`,
> `src/kelp/modules/windage.py:windage_surface_only_relative`,
> `src/kelp/modules/windage.py:init_wind_factor`,
> `src/kelp/modules/stokes.py:Stokes`,
> `src/kelp/modules/stokes.py:stokes_phillips_zero`,
> `src/kelp/modules/stokes.py:stokes_phillips_fail`,
> `src/kelp/modules/stokes.py:stokes_exponential_zero`,
> `src/kelp/modules/stokes.py:stokes_exponential_fail`,
> `src/kelp/modules/stokes.py:stokes_monochromatic_zero`,
> `src/kelp/modules/stokes.py:stokes_monochromatic_fail`,
> `src/kelp/modules/stokes.py:stokes_surface_zero`,
> `src/kelp/modules/stokes.py:stokes_surface_fail`,
> `src/kelp/modules/stokes.py:stokes_wind_fraction`,
> `src/kelp/modules/stokes.py:count_missing`,
> `src/kelp/engine/streams.py:check_cadence`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

Two built-in physics modules add horizontal surface-drift velocity terms to
the ocean velocity at every Runge–Kutta stage through the `velocity_add` hook
(`aux_streams.md` §10, `architecture.md` §2):

- **`windage`** (`kelp.modules.windage`, id `35`): direct air drag on the
  emerged part of a floating object — a fraction `α` of the 10-m wind,
  tapered with depth below the sea surface. An ocean model's velocity holds
  the wind-driven current of the water, not this push on the object above the
  water line.
- **`stokes`** (`kelp.modules.stokes`, id `36`): wave-induced Stokes drift,
  which an Eulerian-mean ocean velocity does not contain — either from a wave
  product's surface Stokes vector, significant wave height, and mean wave
  period with a depth profile (Phillips by default), or, when requested
  explicitly in a 2-D run, as a fixed fraction of the 10-m wind.

Both modules read their wind and wave fields from auxiliary forcing streams
(`data.aux_streams`, `aux_streams.md`), so adopting another wind or wave
product is a configuration change rather than new code. Runs without
`windage` and `stokes` remain byte-identical; runs where every added term is
zero (`α = 0` or `u_s0 = 0`) reproduce the ocean-only trajectory positions,
velocities, statuses, and reasons bit for bit in both time directions. Ready
template: `examples/config_surface_drift.yaml`.

---

## 1. Physics and equations

All velocities are horizontal `(east, north)` components in `m s-1` in the
tracking frame. External vectors are geographic east/north; the core rotates
them into the tracking frame under `mesh.rotation` before passing them to the
modules (`aux_streams.md` §6). Both modules apply only to the mobile set
(`ALIVE` and `SURFACED`); `BEACHED`, `SETTLED`, `OUTSIDE`, `EXPIRED`, and
`RETIRED` particles receive no added drift.

Depth `d >= 0` is the particle's depth below the sea surface in metres:

- in a 2-D run, `d = 0` (the particle state's `z` is not read);
- in a 3-D run, `d = 0` for `SURFACED` particles and `d = max(z, 0)` for
  `ALIVE` particles.

`z` is the depth below the sea surface on every KELP mesh, so the mesh's
first vertical level (`z_levels[0]`) is **never** subtracted.

### 1.1 Windage (`modules.windage`)

From a balance of air and water drag (Wagner et al. 2022, Eq. 6), the added
horizontal drift velocity at every integrator stage is:

```text
Δu_w = time_dir · α · w(d) · (U10 − u_rel)              [m s⁻¹]
```

where `U10 = (u10, v10)` is the 10-m wind vector and `α` is the dimensionless
windage factor (a fraction: `0.03` is 3 %):

- **Absolute vs relative wind (`relative_wind`):** by default
  (`relative_wind: false`), `u_rel = (0, 0)` (absolute wind, matching the
  convention behind empirical fitted windage factors). With
  `relative_wind: true`, `u_rel = (u_base, v_base)` is the stage's **physical**
  ocean velocity before any added terms (OpenDrift's `relative_wind` form,
  `oceandrift.py` and `physics_methods.py`). Other added terms such as Stokes
  drift are not subtracted.
- **Depth weight `w(d)` (`depth`):**
  - linear taper (default `depth: 0.1` m, finite `0 < D <= 10` m; OpenDrift
    `oceandrift.py`, `physics_methods.py`): `w(d) = clip(1 - d / D, 0, 1)`;
  - surface only (`depth: surface_only`): `w(d) = 1` where `d <= 0`, else `0`;
  - 2-D run: `w = 1` unconditionally (`depth` is parsed and recorded, and the
    2-D surface kernel reads neither `z` nor `status`).

#### What a floating object needs in 3-D

An object that floats needs two modules in a 3-D run: `windage` pushes only what
is in its top `D` metres and does not lift anything. `modules.buoyancy` brings the
object up and keeps it there:

```yaml
modules:
  buoyancy:
    w_sink: {source: constant, value: -0.004}   # rises 4 mm/s
    surface_outcome: to_surfaced                # stays at z = 0 with the full wind
    bed_outcome: clamp_alive
  windage:
    stream: atmos
    wind_factor: 0.03
```

Without it, seeds at 1 m depth drift with the current alone, and vertical
diffusion mixes the objects down: with `A_z` = 0.01 m2 s-1, 3 % of a 10 m/s wind
over a current of 0.1 m/s moved them 14 km in two days in place of 69 km (68 km
with the block above). `surface_outcome: clamp_alive` lets the mixing take them
down again and gives the full wind only from about `|w_sink|` = 0.05 m/s on. The
run and `kelp info` warn when seeds lie below the reach of the wind (`N of N
seeds`) or vertical diffusion is on, and no module lifts the particles. A 2-D run
needs none of this: every particle is at the surface.

An object at the surface has the status `surfaced`, not `alive`. **In-run statistics count
`alive` particles by default, so the presence map of such a run stays empty** unless its
item names the status:

```yaml
statistics:
  grids:
    boxes: {lonlat: {lon: [-10.0, 10.0, 0.25], lat: [50.0, 60.0, 0.25]}}
  items:
    - name: presence
      type: counts
      by: [cell]
      grid: boxes
      status: [alive, surfaced]                 # without it: 0 in every cell
```

The run and `kelp info` name the items that leave surfaced particles out (`without the
surfaced particles: presence (status: [alive, surfaced] includes them)`).

Typical windage factors in the literature span `0.01–0.05` (Onink et al.
2019; De Dominicis et al. 2013; Wagner et al. 2022: ~3 % for thin objects,
1.8 % for icebergs, 7.4 % for a cork-density block). A fitted windage factor
is empirical and depends on the ocean model's top-layer thickness and on
whether Stokes drift was modelled explicitly: Dagestad & Röhrs (2019) fitted
3 % for iSphere drifters with Stokes drift included and 4 % without it (and
1 % in more controlled experiments; see also van der Mheen et al. 2020).
Because adding Stokes drift on top of a factor that already absorbed it
double-counts wave drift, pairing `windage` with `stokes` (`source: waves`)
requires declaring `stokes_attribution` (§3.1).

### 1.2 Stokes drift from a wave stream (`modules.stokes`, `source: waves`)

Given the surface Stokes vector `u_s0 = (ust0, vst0)` (`m s-1`), significant
wave height `H_s` (`m`), and first-moment mean wave period `T` (`s`, role
`tm01` by default), the Stokes transport (Breivik et al. 2014, Eq. 35, with
the directional-spreading reduction factor `c_V = 0.86` of their Sect. 7;
Breivik & Christensen 2020) is:

```text
V_s  = c_V · (2π / T) · H_s² / 16                       [m² s⁻¹]
Δu_s = time_dir · u_s0 · F(d)                           [m s⁻¹]
```

Breivik et al. (2014, 2016) write the vertical coordinate `z <= 0` upward;
here `d = -z >= 0`.
Three unidirectional depth profiles are available (`profile`), each choosing
its inverse length scale `k` so that `∫_0^∞ F(d) dd = V_s / |u_s0|` (all
three carry the same depth-integrated transport `V_s` and point along `u_s0`
at every depth):

- **`phillips` (default)** — Breivik et al. (2016), Eqs. 19, 22–23 with
  `β = 1` (Sect. 5; also OpenDrift's default):
  ```text
  k = |u_s0| · (1 − 2β/3) / (2 V_s) = |u_s0| / (6 V_s)
  x = min(2 k d, 700)
  F(d) = max(exp(−x) − β · sqrt(π x) · erfc(sqrt(x)), 0)
  ```
  The cap `x <= 700` keeps `F` finite and positive (`F(700) ≈ 7.03e-308`); in
  float64 the closed form agrees with arbitrary-precision evaluation to
  `8.1e-13` relative for `2 k d <= 60` and `1.3e-10` up to `700`.
- **`exponential`** — exponential-integral approximation of Breivik et al.
  (2014), Eqs. 16, 18–19:
  ```text
  k_e = C_E · |u_s0| / V_s,    C_E = exp(1/4) · E1(1/4) / 8 ≈ 0.16761068060392414
  F(d) = exp(−2 k_e d) / (1 + 8 k_e d)
  ```
- **`monochromatic`** — single-wavenumber decay of Breivik et al. (2014),
  Eqs. 7–8:
  ```text
  k_m = |u_s0| / (2 V_s)
  F(d) = exp(−2 k_m d)
  ```

All three profiles use the surface Stokes direction at every depth; crossing
wind sea and swell are not separated into two components. About one third of
the surface Stokes drift originates in the high-frequency tail and decays
within `0.1–0.5 m` (Breivik et al. 2014, Sect. 5.1; Durgadoo et al. 2021,
p. 6); KELP applies the full surface value `F(0) = 1` at `d = 0`.

**2-D height-free wave archives.** In a 2-D run, `d = 0` and every profile
gives `F(0) = 1`. `modules.stokes` therefore requests **only** `ust0` and
`vst0` in 2-D — `hs` and the period role are neither read nor required, so a
2-D wave archive containing only the surface Stokes vector runs directly. (If
the stream mapping also lists `hs` or a period role in a 2-D run, KELP emits
one unused-role warning and does not open those variables.)

**Transport guards (3-D).** A calm sea (`|u_s0| = 0`) produces zero drift and
never fails, even when `H_s` or `T` is missing. Where `u_s0` is finite and
`|u_s0| > 0`, the transport `V_s` is valid only when `H_s` and `T` are
present, `0 <= H_s <= 100 m`, `T >= 0.1 s` (chosen bounds against unphysical
values), and `V_s > 0` (so a valid zero height `H_s = 0` with `|u_s0| > 0` is
also invalid). An invalid transport gives `F = 1` at `d = 0`, `F = 0` below
(the `k -> ∞` limit), and fails the particle (`fail = 1`) under both
`on_missing: zero` and `on_missing: fail`.

**Using `period_kind: tm02` or `tp`.** Breivik et al.'s (2014) transport
formula (Eq. 35) is defined for the first-moment mean period `T_m01 = m_0 / m_1`
(role `tm01`). When a wave product lacks `tm01`, you may set
`period_kind: tm02` (second-moment zero-crossing period `T_m02 = sqrt(m_0 / m_2)`)
or `period_kind: tp` (peak period). Setting `period_kind` changes the required
stream role name to `tm02` or `tp` (preventing a stream from silently passing
another period under the role `tm01`) and records `stokes_period_kind` in the
trajectory attributes, **without converting the period**:

- By the Cauchy–Schwarz inequality (`m_1² <= m_0 m_2`), `T_m02 <= T_m01` for
  every wave spectrum; substituting `tm02` for `tm01` therefore yields an
  **equal or larger** Stokes transport (`V_s ∝ 1 / T`) and slower depth decay.
- The peak period `tp` has no fixed ordering relative to `tm01`, so the error
  from using `tp` has no fixed sign.

### 1.3 Wind-fraction Stokes drift (`modules.stokes`, `source: wind_fraction`)

In 2-D runs only, when no wave product is available, `stokes` can estimate
surface Stokes drift as a fixed fraction of the 10-m wind (roles `u10`,
`v10`):

```text
Δu_s = time_dir · c_s · U10,     0 < c_s <= 0.03        [m s⁻¹]
```

Typical equilibrium values are `0.01–0.02` (~1.25–1.5 %, Durgadoo et al.
2021, p. 11; Sutherland et al. 2024, p. 238). This approximation assumes
waves in equilibrium with the local wind and does not represent remote swell
or fetch-limited seas (Onink et al. 2019, Sect. 3.4, found the largest errors
in `30–60°` and near the poles). It has no depth scale and is refused in 3-D
runs, and it is refused alongside `modules.windage` because both add a fixed
fraction of `U10` along the wind.

### 1.4 Coupled-wave caveat

Every trajectory store written with `modules.stokes` stamps the global
attribute `stokes_velocity_caveat` (§6.2):

- An Eulerian-mean ocean velocity does not contain the wave-induced Stokes
  drift added by `modules.stokes`.
- If the ocean model was **coupled** to a wave model (including the
  Stokes–Coriolis and wave-stress forcing), its Eulerian currents already
  contain the wave-driven response that partly opposes the Stokes drift (Rühs
  et al. 2025).
- If the ocean model was **not** coupled to a wave model, that opposing
  Eulerian response is missing, and adding Stokes drift on top of the
  uncoupled currents overstates the net wave-induced transport.

---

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
    # max_forcing_interval_h: 6       # default: records > 6 h apart are refused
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

### 2.4 Wind on the run's own mesh (`fesom2`, `healpix`) and foreign-`nside` HEALPix stores

A forced FESOM2 run that wrote its forcing wind as daily node files
(`uwind.fesom.<year>.nc`, `vwind.fesom.<year>.nc`) reads it as a `fesom2`
stream on the run's own mesh. If the native forcing files carry no `units`
attribute, supply `units: m s-1` in the stream mapping (confirm the variable
names and units against the product's documentation) and raise
`max_forcing_interval_h` to match the daily cadence:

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
    max_forcing_interval_h: 24        # daily records are refused under the 6-h default
```

A HEALPix run (`mesh.healpix_geometry: dual`) reads wind stored at the run's
own `nside` and pixel ordering directly as a `healpix` auxiliary stream.

**Foreign-`nside` HEALPix atmosphere streams.** A `healpix` auxiliary stream
must match the run's dual mesh `nside` and ordering (`aux_streams.md` §3, §9).
When an atmosphere product lives on a different HEALPix `nside` (for example
an hourly atmosphere store at another resolution than the ocean store), remap
`u10` and `v10` offline to a regular latitude-longitude NetCDF or Zarr file
first — preserving geographic east/north components, `units = "m s-1"`, and
exact timestamps (e.g. `cdo remapbil,r720x361` or `healpy` / `easygems` onto a
regular lon-lat grid) — and read the resulting file through a `cf_latlon`
auxiliary stream.

---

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
| `max_forcing_interval_h` | `6.0` | Finite number of hours `> 0`. |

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
| `max_forcing_interval_h` | `6.0` | Finite number of hours `> 0`. |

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

### 3.3 Stream cadence, units, and scope refusals

Both modules pass `max_interval_s = 3600.0 * max_forcing_interval_h` (default
`21600 s`, 6 h) on every stream requirement. Stream cadence is checked on the
decoded source timestamps before any midpoint shift (`aux_streams.md` §4).
When consecutive records in the needed range exceed the limit by more than
60 s, `kelp.engine.streams.check_cadence` refuses the run before any output
and in `kelp info`, naming the module and its cadence key:

```text
data.aux_streams.<stream>: role <role>: the interval between records <i> and <j> (<t_i> .. <t_j>) is <interval>, longer than the limit of <limit> s of modules.<m>; give the stream records at the module's cadence, or raise modules.<m>.max_forcing_interval_h
```

For example, a 12-hourly wind stream under the default limit produces:
`... longer than the limit of 21600 s of modules.windage; give the stream records at the module's cadence, or raise modules.windage.max_forcing_interval_h`.

Stream units are checked without conversion (`aux_streams.md` §5): `u10`/`v10`
and `ust0`/`vst0` require `m s-1`, `hs` requires `m` (`m`, `meter`, `metre`,
`meters`, `metres`), and the period role requires `s` (`s`, `second`,
`seconds`, `sec`). Missing streams or roles, unused streams, and calendar or
coverage mismatches are refused by the auxiliary-stream checks before any
output.

Because both modules declare `velocity_add` kernels, they inherit the
`velocity_add` run scope (`aux_streams.md` §9):

- **Supported:** `mesh.type: fesom2` or `healpix` (`dual`) in 2-D or 3-D
  z-level with `mode.uv_vertical: layer`, and side-velocity C-grid meshes
  (`mesh.nemo_grid: cgrid` or `mesh.type: mitgcm`, `nemo.md` §5b) in 2-D only (with diffusion off or
  `uniform` horizontal diffusion); integrators `euler`, `rk2`, or `rk4`,
  `temporal_reconstruction: linear`, diffusion off or `split`/`split_rk`
  (`fesom2` and `healpix`), vertical `A_z` kick (3-D `fesom2` and `healpix`),
  and any `mesh.rotation`.
- **Refused:** `fesomc`, `fesom14`, `nemo` with `nemo_grid: tpoint`,
  side-velocity C-grid meshes in 3-D (`mode.Fdrift3D: true`), HEALPix `pixel`,
  `rk45`, `pchip`, `uv_vertical: linear`, `combined` diffusion,
  `time.on_exhausted: cycle`, and in-run statistics consumers of horizontal
  velocity (`sums` `u`/`v`/`u_eddy`/`v_eddy`, `statistics.references`,
  `age_moments` `velocity`/`davis`, `log_properties` or `along_path.extrema`
  naming `u`/`v`, and `FlowSampler`/`sample_velocity`). Position-based
  statistics items (`counts`, `crossings`, `regions`, `snapshots`,
  `face_transports`, `budget`, `failures`, etc.) work unchanged on the drifted
  positions.

---

## 4. Missing data, coasts, sea ice, and other modules

### 4.1 Missing data and the two missing-sample numbers

| Situation | Outcome |
|---|---|
| Stream or required role absent from `data.aux_streams` | Refused before any output (and by `kelp info`). |
| `u10`/`v10` missing where `α · w(d) > 0` | Stage fails: particle reverts to step start as `OUTSIDE` (`INTERPOLATION_FAILED`), subject to any configured `beaching.on_failure` remap and resuspension. |
| `u10`/`v10` missing where `α · w(d) = 0` (e.g. `α = 0`, below taper `d >= D`, or `surface_only` at `d > 0`) | No added term and no failure. |
| `ust0`/`vst0` missing, `on_missing: zero` (default) | `Δu_s = +0.0` (exact positive zero, also backward), no failure; step counted in `stokes_missing_steps` when the step-start sample is missing (not for a particle that starts the step frozen in, see below). A stage sample missing while the step-start sample is valid gives zero drift at that stage and is not counted. |
| `ust0`/`vst0` missing, `on_missing: fail` | Stage fails (`OUTSIDE` / `INTERPOLATION_FAILED`, subject to `beaching.on_failure`). |
| Finite `u_s0 != 0` with missing or out-of-range `hs` or period, or `V_s = 0` (3-D) | Stage fails under both `on_missing: zero` and `on_missing: fail`. |
| Calm sea (`u_s0 = 0`) with missing `hs` or period (3-D) | No added term and no failure. |
| `u10`/`v10` missing under `source: wind_fraction` | Stage fails (`c_s > 0` always). |

**Beyond the edge of the wind file.** A wind file smaller than the ocean mesh
has no value outside its area, so a particle that drifts out of it is stopped in
the middle of the ocean, with the status `outside`, the one of a particle that
left the ocean mesh (and `failure_reason` `interpolation_failed` where that is
written). Statistics count it as `outside` too: do not read these particles as
exported. The start of the run and `kelp info` give the area of such a file, the
share of the mesh and the number of seeds outside it (`area:` in the block of
the stream), and warn when seeds lie outside; the end of the run counts them:

    Stream atmos:      12 of 50 particles were stopped because they left the area of the stream (longitude -9 .. -7.5, latitude 50.5 .. 51.5); their status is 'outside' although they are still inside the ocean mesh

A second line counts the particles stopped at a missing value inside the area; for a
stream on the run's own mesh (`fesom2`, `healpix`) it is the only one. A particle counts
for the streams of the module that stopped it: a wave field with `on_missing: zero` stops
none.
The remedy is a forcing file that covers the region the particles can reach. The
same holds for the wind drag of `modules.oil` and for `on_missing: fail`; Stokes
drift with `on_missing: zero` is absent out there and the particle goes on.

**Two missing-sample numbers, two meanings.** With `source: waves` and
`on_missing: zero`, KELP produces two different missing-sample diagnostics:

1. **`stokes_missing_steps` (persisted per-trajectory variable):** a 1-D
   `(trajectory,)` `int32` summary variable written to the trajectory store.
   It counts, for each trajectory over the **whole run** (carried across
   restarts in `restart_extra_stokes_missing_steps`), the steps on which that
   particle was `ALIVE` or `SURFACED` (the particles Stokes drift moves;
   `BEACHED` and `SETTLED` particles are not counted) and its step-start
   surface Stokes sample (`ust0`/`vst0`, one joint validity for both
   components) was missing. A particle that starts the step frozen in
   (`SURFACED` / `FROZEN_IN`, `modules.sea_ice` with `mode: two_state`) moves
   with the ice for the whole step, takes no Stokes drift and is not counted.
   An oil slick (`SURFACED` / `SURFACE_HIT`) is counted wherever its wave
   sample is missing, also in ice that moves it in part or alone
   (`modules.oil` with `ice_ramp: true`). A trajectory store holds the counts of the
   trajectories written to that file (`statistics.trajectories`); with
   `statistics.trajectories: none` no trajectory file is written, while the
   standalone restart file still carries `restart_extra_stokes_missing_steps`
   for every particle slot.
2. **Per-leg passive-field log line (run diagnostic):** the generic
   auxiliary-stream summary printed at the end of a leg counts missing
   step-start samples over all passive statuses (`ALIVE`, `SURFACED`,
   `SETTLED`, `BEACHED`) for **that leg alone**.

In a resumed, thinned, stranding, settling, or two-state sea-ice run, the sum of
`stokes_missing_steps` over a trajectory file and the per-leg log line will
differ because they measure different sets of particles and steps. Use
`stokes_missing_steps` when analysing how many steps each tracked particle
drifted without wave forcing.

### 4.2 Masked coastal band

On `cf_latlon` streams, bilinear interpolation requires all four corners of
the enclosing grid cell to be finite (`ok = 0` whenever any corner is
non-finite; weights are not renormalised over the remaining corners,
`aux_streams.md` §3):

- **Wave products** mask land, so Stokes drift is missing within roughly one
  wave grid cell of the product's coast (about 55 km on a 0.5° grid, 28 km on
  a 0.25° grid). Under `on_missing: zero` (recommended for coastal work),
  each RK stage whose sample is missing receives zero Stokes drift; the other
  velocity terms (the ocean current, windage) continue. `stokes_missing_steps`
  counts the steps whose step-start sample is missing, so a step that enters
  the band part-way is not counted, the next one is. Under `on_missing: fail`,
  a particle fails at the first stage whose sample is missing (and takes any
  `beaching.on_failure` remap).
- **Wind products** from atmospheric reanalyses generally fill 10-m wind over
  land, so they have no coastal missing band. An ocean-only wind product that
  masks land will fail windage particles within one wind grid cell of its
  coast whenever `α · w(d) > 0`; prefer a land-filled wind product for coastal
  runs.

On the ocean side, windage and Stokes drift push particles towards downwind
coasts and the core's beaching and resuspension rules apply unchanged. On a
2-D side-velocity C-grid mesh (`nemo.md` §5b), where beaching is refused, a
particle whose step (including any horizontal diffusion kick) ends in a dry
cell is marked `OUTSIDE` (`OUT_OF_BOUNDS`) at its step-start position.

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
- **`dvm`:** allowed; both horizontal terms act at each particle's current
  depth.
- **`oil`:** `windage` + `oil` is refused (rule `oil_windage`: `oil` carries its
  own wind drag on the slick, `oil.windage`). `stokes` with `source: waves` is
  allowed with `oil`; `source: wind_fraction` is refused (`oil.md` §6.3).

---

## 5. Backward runs and particle densities

Both `windage` and `stokes` declare `BackwardPolicy.ALLOW`:

- Every kernel multiplies its physical drift by `time_dir` (`-1` backward),
  while `relative_wind: true` subtracts the **physical** ocean velocity
  `u_base` before multiplying by `time_dir`.
- Auxiliary streams are sampled at the physical stage times
  `t_k = t_start + time_dir · c_k · step_len`, and stream coverage is checked
  over the full backward window before any output.
- The `stokes_missing_steps` counter (`update_state`) runs in backward runs
  just as in forward runs.

**Backward densities.** Individual trajectories are time-reversible (on smooth
analytic fields, a 24 h forward + 24 h backward RK4 round trip returns within
`~1e-8 m`). Where the total horizontal velocity is divergent
(`∇_h · (u_ocean + Δu) != 0`, for instance in a convergent wind or Stokes
field), a backward particle density differs from the normalised forward
density by the Jacobian `exp(∫ ∇_h · u dt)`.

---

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
`velocity_add_modules`, and `aux_stream_*` (`aux_streams.md` §7), each module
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

## 7. References

- Breivik, Ø., & Christensen, K. H. (2020). A combined Stokes drift profile under swell and wind sea. *Journal of Physical Oceanography*, 50(10), 2819-2833. https://doi.org/10.1175/JPO-D-20-0087.1
- Breivik, Ø., Bidlot, J.-R., & Janssen, P. A. E. M. (2016). A Stokes drift approximation based on the Phillips spectrum. *Ocean Modelling*, 100, 49-56. https://doi.org/10.1016/j.ocemod.2016.01.005
- Breivik, Ø., Janssen, P. A. E. M., & Bidlot, J.-R. (2014). Approximate Stokes drift profiles in deep water. *Journal of Physical Oceanography*, 44(9), 2433-2445. https://doi.org/10.1175/JPO-D-14-0020.1
- Dagestad, K.-F., & Röhrs, J. (2019). Prediction of ocean surface trajectories using satellite derived vs. modeled ocean currents. *Remote Sensing of Environment*, 223, 130-142. https://doi.org/10.1016/j.rse.2019.01.001
- Dagestad, K.-F., Röhrs, J., Breivik, Ø., & Ådlandsvik, B. (2018). OpenDrift v1.0: a generic framework for trajectory modelling. *Geoscientific Model Development*, 11(4), 1405-1420. https://doi.org/10.5194/gmd-11-1405-2018
- De Dominicis, M., Pinardi, N., Zodiatis, G., & Lardner, R. (2013). MEDSLIK-II, a Lagrangian marine surface oil spill model for short-term forecasting – Part 1: Theory. *Geoscientific Model Development*, 6(6), 1851-1869. https://doi.org/10.5194/gmd-6-1851-2013
- Durgadoo, J. V., Biastoch, A., New, A. L., Rühs, S., Nurser, A. J. G., Drillet, Y., & Bidlot, J.-R. (2021). Strategies for simulating the drift of marine debris. *Journal of Operational Oceanography*, 14(1), 1-12. https://doi.org/10.1080/1755876X.2019.1602102
- Onink, V., Wichmann, D., Delandmeter, P., & van Sebille, E. (2019). The role of Ekman currents, geostrophy, and Stokes drift in the accumulation of floating microplastic. *Journal of Geophysical Research: Oceans*, 124(3), 1474-1490. https://doi.org/10.1029/2018JC014547
- Rühs, S., van den Bremer, T., Clementi, E., Denes, M. C., Moulin, A., & van Sebille, E. (2025). Non-negligible impact of Stokes drift and wave-driven Eulerian currents on simulated surface particle dispersal in the Mediterranean Sea. *Ocean Science*, 21(1), 217-240. https://doi.org/10.5194/os-21-217-2025
- Sutherland, G., Chang, K.-H., & Pestieau, P. (2024). Revisiting the leeway of shipping containers: a case study of the M/V Zim Kingston incident. *Ocean Dynamics*, 74(3), 237-249. https://doi.org/10.1007/s10236-024-01600-3
- van der Mheen, M., Pattiaratchi, C., Cosoli, S., & Wandres, M. (2020). Depth-dependent correction for wind-driven drift current in particle tracking applications. *Frontiers in Marine Science*, 7, 305. https://doi.org/10.3389/fmars.2020.00305
- Wagner, T. J. W., Eisenman, I., Ceroli, A. M., & Constantinou, N. C. (2022). How winds and ocean currents influence the drift of floating objects. *Journal of Physical Oceanography*, 52(5), 907-916. https://doi.org/10.1175/JPO-D-20-0275.1
