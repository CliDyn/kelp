# Configuration: `modules.dvm`

> **Covers:** diel vertical migration.
> **Index of the guide:** [configuration.md](../configuration.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/modules/dvm.py:DielMigration`, `src/kelp/engine/solar_time.py:days_since_j2000`.

### 8.2 `modules.dvm` — diel vertical migration

`dvm` (`kelp.modules.dvm`, built-in module id `33`, version `"1"`) moves each
active particle towards a target depth band `[z_t, z_b]` (**m, positive down**)
inside the vertical column step on top of the ocean vertical velocity `w`, any
vertical `A_z` diffusion kick, and any other `vertical_velocity` module:

```text
w_swim = clip(GAMMA · (z_t - z_refl) / dt_sub, 0, w_down)
       + clip(GAMMA · (z_b - z_refl) / dt_sub, -w_up, 0)
```

evaluated at the post-reflection depth `z_refl` of each sub-step. Above the
band (`z_refl < z_t`) the particle descends at up to `w_down`; below the band
(`z_refl > z_b`) it rises at up to `w_up`; inside the band `w_swim = 0`. When
an edge is closer than one sub-step's travel, the limiter cuts the speed so the
particle stops on the edge without overshooting or teleporting, and the factor
`GAMMA = 1 - 2^-51` (one minus twice the float64 machine epsilon) keeps the
rounded step `z_refl + w_swim · dt_sub` strictly short of an edge lying on the
sea surface or the bed so swimming alone never fires a boundary outcome. Each
band is clipped to the local water column `[z_top, z_bot]` (`[z_levels[0],
depth]` on z-level meshes; `[0, max(max(H_p, Dmin) - z0b_min, 0)]` on sigma
meshes (`fesomc`, `fvcom`)), so a band deeper than the local bed collapses onto
`[z_bot, z_bot]` and the swimmer rests `ALIVE` on the bed.

The module declares no random stream, no boundary outcomes, no status
proposals, and no state; its only per-particle property is the optional
diagnostic `dvm_phase` (`write_phase: true`, `solar_switch` only), written to
trajectory output and never to restarts. Sharded, resumed, and multi-threaded
runs reproduce the uncut run bit for bit.

- **Under an ice shelf it is night:** there is no light in the water below the ice, whatever the sun or a light field says. The
  animals go to the night band (`solar_switch`; `dvm_phase` is 0) or up to `z_min` (`isolume`), and stop at the base of the
  ice where it is deeper. `fixed_band` keeps its band. [ice_shelves.md](../vertical/ice_shelves.md) §6.5.
- **The three rules (`rule`):**
  - `solar_switch` (default): targets `day_band` while the sun's elevation `h`
    satisfies `sin h > sin h_c`, and `night_band` otherwise. A deeper
    `day_band` than `night_band` produces classical diel vertical migration; a
    shallower `day_band` produces reverse migration (daytime ascent and
    night-time descent; Bandara et al. 2021; Steidle & Vennell 2024). In
    continuous polar day (`sin h > sin h_c` throughout) or continuous polar
    night (`sin h <= sin h_c` throughout), no switching occurs and particles
    stay in the active band. The default `h_c = 0°` is the geometric horizon
    (without atmospheric refraction; the reference used for scattering-layer
    timing by Bianchi & Mislan 2016); `h_c = -6°` and `h_c = -12°` mark the
    starts of nautical and astronomical twilight — at high latitudes such as
    Kongsfjorden (79° N), classical migration continues into twilight until
    early December and restarts in early January (Last et al. 2016), which
    `h_c ≈ -12°` reproduces.
  - `isolume`: follows the depth
    `z* = ln(max(I_0, 1e-12 · i_pref) / i_pref) / k` where the surface light
    `I_0` attenuated by the coefficient `k` equals the preferred irradiance
    `i_pref` (Richards et al. 1996, Eqs. 9–10). The surface light is, by
    `light.source`, the clear-sky `I_0 = i_zen · tau(sin h)` (`solar`; `tau` is
    `sin h` by day and falls through the twilight to `i_s`, see below),
    the photosynthetically available part of a shortwave flux field
    `I_0 = f_par · swr` (`swr`), or a surface PAR field `I_0 = PAR_0` (`par0`);
    the attenuation is, by `attenuation.kind`, the constant `k = k_c`
    (`constant`) or `k = k_w + a_chl · max(Chl, 0)` from a chlorophyll field
    (`chl`; `k = k_w` where Chl is missing or not finite). Where the light is
    zero (night) the floor `1e-12 · i_pref` places `z*` above the surface, so
    the band clips to the surface. The particles target `[z* - deadband, z* + deadband]` clipped first to
    `[z_min, z_max]` and then to `[z_top, z_bot]`. Near sunrise and sunset the
    isolume can move faster than `w_down` or `w_up`, so swimmers lag behind it
    and catch up later (Richards et al. 1996).
  - `fixed_band`: swims towards a single constant band `band`, clipped to
    `[z_top, z_bot]`. Uses neither geographic un-rotation nor solar time
    (runs on any time axis, even without a calendar epoch or with an
    unsupported calendar, and its generated column driver omits `n_j` and
    `lon_geo`/`lat_geo`).

- **Keys, defaults, and valid values:**

| Key | Default | Rules | Valid values and meaning |
|---|---|---|---|
| `rule` | `solar_switch` | all | `solar_switch`, `isolume`, or `fixed_band`. |
| `w_down`, `w_up` | *(at least one required; the other equals it)* | all | Finite real numbers in `[1e-5, 0.3]` m/s (maximum descent and ascent speeds; typical values range from ~0.5 mm/s for copepod nauplii (Johnsen et al. 2014) and ~2 mm/s for small zooplankton (Richards et al. 1996) through ~10–16 mm/s in ADCP zooplankton communities (Cisewski et al. 2010) to 6.5–7.6 cm/s for sound-scattering layers (Bianchi & Mislan 2016)). |
| `day_band` | *(required)* | `solar_switch` | Two-element list or tuple `[z_t, z_b]` in m with `0 <= z_t <= z_b` (not compared with `night_band`). |
| `night_band` | *(required)* | `solar_switch` | Two-element list or tuple `[z_t, z_b]` in m with `0 <= z_t <= z_b`. |
| `h_c` | `0.0` | `solar_switch` | Finite real number in `[-18, 10]` degrees (solar elevation threshold). |
| `i_pref` | *(required)* | `isolume` | Finite real number `> 0` (preferred irradiance, in the units of the light: those of `light.i_zen` for `solar`, `light.units` for `swr` and `par0`). |
| `light` | *(required)* | `isolume` | Mapping with `source` and the keys of that source: `solar` takes `i_zen` and optional `i_s`, `epsilon`; `swr` takes `stream`, `units` and optional `f_par`; `par0` takes `stream` and `units`. |
| `light.source` | *(required)* | `isolume` | `solar` (clear sky), `swr` (a shortwave flux field), or `par0` (a surface PAR field). |
| `light.i_zen` | *(required)* | `isolume`, `solar` | Finite real number `> 0` (clear-sky surface irradiance with the sun at zenith, in the units of `i_pref`). |
| `light.i_s` | `1.0e-6` | `isolume`, `solar` | Finite real number in `[0, 1)`: the light of the night as a fraction of `i_zen` (the full moon gives about `2e-6`). |
| `light.epsilon` | *(not set)* | `isolume`, `solar` | Finite real number `> 0`: takes the smoothing at the horizon of Richards et al. (1996, Eq. 8) in place of the twilight. Their `1.0e-3` leaves far too much light at night (below). |
| `light.stream` | *(required)* | `isolume`, `swr`/`par0` | The name of an entry of `data.aux_streams` ([§5.2](data.md)) whose role `swr` (source `swr`) or `par` (source `par0`) gives the light. |
| `light.units` | *(required)* | `isolume`, `swr`/`par0` | `W m-2` or `umol m-2 s-1`: the units of `i_pref` and of the light field (checked against the field's `units`; KELP converts no units). `swr` is in `W m-2` only (`umol m-2 s-1` is refused: there is no conversion). |
| `light.f_par` | `0.43` | `isolume`, `swr` | Finite real number in `[0.4, 0.5]` (the photosynthetically available fraction of the shortwave flux). |
| `attenuation` | `{kind: constant, k_c: 0.04}` | `isolume` | Optional mapping with `kind` and the keys of that kind: `constant` takes `k_c`; `chl` takes `stream` and optional `k_w`, `a_chl`. |
| `attenuation.kind` | `constant` | `isolume` | `constant` or `chl`. |
| `attenuation.k_c` | `0.04` | `isolume`, `constant` | Finite real number in `[0.02, 2]` m⁻¹ (constant diffuse attenuation coefficient). |
| `attenuation.stream` | *(required)* | `isolume`, `chl` | The name of an entry of `data.aux_streams` whose role `chl` gives the chlorophyll in `mg m-3`. |
| `attenuation.k_w` | `0.04` | `isolume`, `chl` | Finite real number `> 0` m⁻¹ (attenuation of clear water). |
| `attenuation.a_chl` | `0.03` | `isolume`, `chl` | Finite real number `>= 0` m² per mg Chl (specific attenuation of chlorophyll). |
| `deadband` | `0.0` | `isolume` | Finite real number `>= 0` m (half-width around `z*` for depth hysteresis). |
| `z_min` | `0.0` | `isolume` | Finite real number `>= 0` m (shallow migration limit). |
| `z_max` | `null` | `isolume` | `null` (the local bed) or finite real number `>= z_min` m (deep migration limit). |
| `band` | *(required)* | `fixed_band` | Two-element list or tuple `[z_t, z_b]` in m with `0 <= z_t <= z_b`. |
| `dt_switch` | `600.0` | `solar_switch`, `isolume` | Finite real number `>= 1` s (largest sub-step `dt_sub` allowed for switch timing with the solar time; with `swr` or `par0` the largest outer step `|dt|` before a warning; refused for `fixed_band`). |
| `write_phase` | `false` | `solar_switch` | `true` or `false`: write the per-particle diagnostic `dvm_phase` (uint8, 0 night, 1 day: the day test `sin h > sin h_c` at the step start and the step-start position) at every record. `true` with another rule is refused. |

- **Clear-sky solar source, light and chlorophyll fields, and solar time:**
  - *Solar elevation:* `solar_switch` and `isolume` compute `sin h` using the
    Astronomical Almanac's low-precision formulas (Michalsky 1988, as printed
    by Zhang et al. 2021, Sect. 2.1–2.2, Eqs. 1–8, with the coefficients of its
    code), at the particle's geographic position (`lon_geo`, `lat_geo`,
    un-rotated from any `mesh.rotation` frame) and each sub-step's `n_j2000`.
    The elevation error is at most about 0.03° for years 1950–2050 (no
    atmospheric refraction, geocentric latitude, `h = 0°` geometric horizon;
    error outside 1950–2050 is not bounded).
  - *Twilight and night:* with `s = sin h`,
    `tau(s) = i_s + (1 - i_s) · (max(s, 0) + 0.017 · ln(1 + exp(-|s| / 0.017)))`:
    `s` by day, and below the horizon a fall by a factor e per 0.017 of `s`.
    With 1.2·10⁵ lux for the sun in the zenith this is 4 lux at `h = −6°` and
    0.01 lux at `−12°`; the Glossary of Meteorology of the American
    Meteorological Society gives 3.5–2 lux and 0.008 lux for a clear sky. At the
    horizon it is 1 400 lux, two to three times the 585–410 lux given there,
    which puts an isolume about 25 m too deep at `k = 0.04` for that moment. The
    night value `i_s = 1e-6` is reached at about `h = −10°`, some 40 minutes
    after sunset at the equator. With `epsilon` set, `tau(s) = i_s + 0.5 · (1 -
    i_s) · (1 + s + sqrt(epsilon + s²) - sqrt(epsilon + 1))` instead: its light
    at night stays near `epsilon/4 · (1/|s| - 1)`, with `epsilon = 1e-3` 250 times
    `i_s` at `−30°`, so an animal that follows a dim isolume stays tens of metres
    below the surface all night. The run log and `kelp info` print `i_s`, the form
    in use and, with a constant attenuation, the depth of the isolume for the sun
    at 45°, 0°, −6°, −12° and −18°.
  - *Clear-sky limits:* `light.source: solar` represents clear-sky solar
    geometry only: no clouds, no sea-ice shading, no phases of the moon.
  - *Light and chlorophyll fields:* `light.source: swr | par0` and
    `attenuation.kind: chl` read a field of a stream of `data.aux_streams`
    ([§5.2](data.md)): the role `swr` (in `W m-2`), `par` (in `light.units`; read at the
    top level of a 3-D field) or `chl` (in `mg m-3`; a role may sum several
    source variables, such as `chl: [PhyChl, DiaChl]`). A stream the
    configuration does not have, a role it does not give, and a field whose
    `units` attribute is in another class are refused before any output and in
    `kelp info`. Each field is sampled once per outer step, at the step start
    (linear in time between the stream's records, at the particle's step-start
    position; a latitude-longitude field at the geographic position), and held
    over all sub-steps of the step; where a sample is missing (not finite, or
    outside the stream's grid) the light gives no swimming in that step and the
    chlorophyll gives `k = k_w`. A 2-D chlorophyll field is used at every depth
    (`kelp info` says so: `chl: 2-D field, used at every depth`); a 3-D field on
    the run's mesh is taken at the particle's depth. The light records must be
    at most 3 h apart (refused above) and give a warning above 1 h: the diel
    cycle of the light is no finer than its records. `kelp info` prints the
    streams, variables and units:
    `modules.dvm:       light swr from stream <s> (<variables>, W m-2); attenuation chl from stream <s> (<variables>, mg m-3)`.
  - *Solar time and calendar mapping* (`solar_switch`, `isolume` with
    `light.source: solar`, and `write_phase`; `isolume` with a light field
    needs no solar calendar mapping, its streams check the calendar epoch
    instead): `n_j2000` (`JD(UT) - 2451545.0`) is
    formed once per step on the host by
    `kelp.engine.solar_time.days_since_j2000` at the sub-step run-clock times
    `t_n + (k · dt_sub) · time_dir` on the forcing time axis's epoch
    (`units = "seconds since ..."`, from `kelp.readers.time_axis_epoch`). With
    `data.time_stamp` the epoch is the first record of the resolved axis (the
    window centre, not the raw stamp), the same origin the run clock and the
    output `time` use, so the solar time is that of the instant the run clock
    represents.
    **The clock of the files is taken as UTC.** A model that ran in local time
    shifts the migration by the hours of its zone: with `data.time_stamp`,
    `data.time_window` and `data.time_offset` (`"+7 h"` for a clock 7 hours behind
    UTC, [§5](data.md)) the records get their UTC times. A shortwave flux in the
    files shows the clock: it must be 0 between sunset and sunrise in UTC. Under
    `time.on_exhausted: cycle`, `t_n` is the unwrapped run clock, so the solar
    clock continues smoothly across forcing seams. Supported calendars
    (`kelp.engine.solar_time.CALENDAR_MAPPINGS`, compared lower-case):
    - `standard`, `gregorian`, `proleptic_gregorian` → `"exact"` (the
      difference to `2000-01-01 12:00 UT` is taken in the calendar itself,
      preserving Julian dates before 1582-10-15 on `standard`/`gregorian`);
    - `noleap`, `365_day` → `"labels"` (year, month, day, and time of day read
      as a proleptic-Gregorian instant);
    - `360_day`, `all_leap`, `366_day` → `"day_of_year"` (model day of year `d`
      in `1 ... N_M` mapped to Gregorian day
      `January 1 + (2 · (d - 1) · N_G + N_M) // (2 · N_M)` of the same year,
      keeping UT time of day unchanged).
    For `solar_switch` and `isolume` with `light.source: solar`, any time axis without a calendar epoch or
    with another calendar (such as `julian` or `none`) is refused in preflight
    before any output and in `kelp info`:
    - `"modules.dvm: rule <rule>: the solar time needs a time axis with a calendar epoch (units 'seconds since <date>'); valid: such a time axis, or rule: fixed_band"`;
    - `"modules.dvm: rule <rule>: time axis calendar <cal> has no mapping to the solar time; valid: a time axis in standard, gregorian, proleptic_gregorian, noleap, 365_day, 360_day, all_leap, 366_day, or rule: fixed_band"`.

- **Parse-time refusals** (all raised as `ValueError` prefixed with
  `modules.dvm: ` before any output and in `kelp info`):
  - invalid `rule` (`"rule: <v>; valid: solar_switch, isolume, fixed_band"`);
  - a key belonging to another rule
    (`"<key>: a key of rule <owners>, not of rule <rule>; valid: <rule keys>"`,
    such as `day_band` or `dt_switch` under `fixed_band`), or any unknown key
    at the top level, inside `light`, or inside `attenuation`;
  - neither `w_down` nor `w_up` given (`"w_down or w_up is required; valid: a finite number of m/s in [1e-05, 0.3]"`), or either speed out of `[1e-5, 0.3]`, non-finite, non-real, or boolean;
  - missing `day_band`/`night_band` (`solar_switch`) or `band` (`fixed_band`),
    or any band that is not a 2-element list/tuple with `0 <= z_t <= z_b`;
  - `h_c` outside `[-18, 10]` degrees, `dt_switch < 1` s, `i_pref <= 0`,
    missing `light` or `light.source`, an unknown `light.source`
    (`"light.source: '<v>'; valid: solar, swr, par0"`), a key of another source
    (`"light: unknown key i_zen; valid: source, stream, units, f_par"`), missing
    or `<= 0` `light.i_zen`, `light.i_s` outside `[0, 1)`,
    `light.epsilon <= 0`, a missing `light.stream` or `attenuation.stream`
    (`"<key> is required; valid: the name of an entry of data.aux_streams"`),
    a missing or unknown `light.units`, `swr` with `umol m-2 s-1`
    (`"light.units: 'umol m-2 s-1': swr is in W m-2, so i_pref must be in W m-2; there is no conversion"`),
    `light.f_par` outside `[0.4, 0.5]`, an unknown `attenuation.kind`
    (`"attenuation.kind: '<v>'; valid: constant, chl"`), `k_c` with `chl`,
    `attenuation.k_c` outside `[0.02, 2]`, `attenuation.k_w <= 0`,
    `attenuation.a_chl < 0`, `write_phase` not a boolean or `true` with a rule
    other than `solar_switch`, negative `deadband`/`z_min`/`z_max`,
    or `z_max < z_min` (`"z_max: <v> is shallower than z_min <lo>; valid: z_max >= z_min, or null (the local bed)"`).

- **3-D requirement, mesh support, and backward tracking:**
  - `dvm` requires a 3-D run (`mode.Fdrift3D: true`); 2-D runs are refused by
    capability row `dvm_2d`
    (`"diel migration needs a 3-D run (mode.Fdrift3D: true)"`).
  - Supported on FESOM2, FESOM 1.4, and HEALPix 3-D z-level meshes (capability
    row `default`), on 3-D side-velocity C-grid meshes (`mesh.nemo_grid: cgrid`, `mesh.type: mitgcm` / `oceananigans` / `mom6` / `icon` / `roms` / `lonlat_centre`,
    capability row `side_3d_dvm`, with `roms` `side_terrain`, [cgrid_modules.md](../cgrid_modules.md); `Δz_min` is the smallest layer
    thickness over all wet cells, including partial bottom cells), and on
    3-D sigma meshes (`fesomc`, `fvcom`; capability row `dvm_sigma`:
    `"the vertical column step on the end-of-step sigma column"`, with or without
    vertical mixing). Refused with `numerics.integrator: rk45` (row
    `rk45`).
  - **Backward runs (`mode.time_dir < 0`) are refused** (`backward_policy() =
    BackwardPolicy.REFUSE`:
    `"modules.dvm: backward tracking refused by the module (backward policy refuse)"`;
    also refused in `preflight`:
    `"backward tracking: a band attracts, so the swimming is not time-reversible; valid: mode.time_dir: 1"`):
    converging onto a target band is many-to-one and cannot be inverted.

- **Preflight guards, `N_sub`, and attributes:**
  - *Sub-step count (`N_sub`):* `dvm` emits `"set"` sub-step guards:
    - `"layer crossing"` with bound `0.5 · Δz_min / max(w_down, w_up)` whenever
      mesh-wide `Δz_min` is finite (on z-level meshes `Δz_min` is the thinnest
      full wet layer across the entire water column from `z_levels[0]` to
      `max(depth)`, counting full layers only so every shard receives the same
      `N_sub` regardless of seed depths; on z-level meshes with thin surface
      layers, those thin layers set `Δz_min` even when target bands lie deeper,
      which can raise `N_sub` noticeably; on sigma meshes `Δz_min` is the
      smallest positive `|Δσ|` times the median wet depth, as for `buoyancy` —
      a mesh-wide bound, the same in every shard, so in columns much shallower
      than the median a sub-step can cross more than half a sigma layer);
    - `"switch timing"` with bound `dt_switch` (for `solar_switch` and
      `isolume` with `light.source: solar`; omitted for `fixed_band` and for a
      light field).
    The core sets `N_sub = max(1, N_Az, ceil(|dt| / bound))` over all `"set"`
    guards, so `dvm` sets `N_sub > 1` whenever needed even with vertical `A_z`
    diffusion off.
  - *Outer-step warning:* whenever `Δz_min` is finite, preflight also emits an
    `OuterGuard("layer crossing per step", 0.5 · Δz_min / max(w_down, w_up))`,
    warning when `max(w_down, w_up) · |dt| > 0.5 · Δz_min` and naming a `dt`
    that satisfies it and lands on the records (more sub-steps do not help).
    The depths of the particles stay right in a longer step; only the change of
    the current over the crossed layers is missed ([running.md](../running.md),
    "Time step"). *Why the named `dt` can be so short:* `Δz_min` is the thinnest
    layer of the whole mesh, also where no particle is. With layers that follow
    the bottom that is a layer of the shallowest cell at low water: 5 cm in
    water 4 m deep in Hood Canal (ROMS), which asks for 8 s at 3 mm/s. *Is a longer
    step harmful?* There, for swimmers over 43 m of water, 30 s in place of 60 s
    moved the median depth by 0.2 m and the centre of the cloud by 26 m at most
    in 23 hours, so 60 s was enough. For particles that live in the shallow cells
    themselves this was not tried: run it again with half the step and compare.
    With `light.source: swr | par0` the light is
    held over the outer step, so sub-steps do not refine the switch: preflight
    emits `OuterGuard("switch timing", dt_switch)` instead of the sub-step
    guard, warning when `|dt| > dt_switch`.
  - *Global attributes* (all shard-, leg-, and realization-invariant):
    - every rule: `dvm_rule` (`str`), `dvm_n_sub` (`int`, equal to `run.n_sub`);
    - `solar_switch`: also `dvm_h_c_deg` (`float`) and `dvm_calendar_mapping`
      (`str`);
    - `isolume`: also `dvm_light_source` (`"solar"`, `"swr"` or `"par0"`) and
      `dvm_attenuation` (`"constant"` or `"chl"`); `dvm_calendar_mapping`
      (`str`) with `solar`; `dvm_light_stream`, `dvm_light_variable` (the
      source variables joined by `" + "`), `dvm_light_units` with `swr` and
      `par0`, and `dvm_f_par` with `swr`; `dvm_chl_stream`, `dvm_chl_variable`,
      `dvm_k_w` and `dvm_a_chl` with `chl`;
    - `write_phase: true`: also `dvm_phase_written = 1`;
    - `fixed_band`: `dvm_rule` and `dvm_n_sub` only.

- **Pairing `modules.dvm` with `modules.buoyancy`:**
  Both modules write the multi-writer resource `velocity.vertical`; the core
  orders them by name (`buoyancy`, `dvm`) and sums their terms inside each
  sub-step (`w_col = w_term(buoyancy) + w_dvm`, and floating-point addition of
  two terms commutes). No limiter acts on the sum (only on DVM's own term), and
  each module's preflight guard uses its own speed — DVM's `"set"` sub-step
  guards raise `N_sub` for the whole column step and therefore satisfy
  buoyancy's `"warn"` sub-step guard whenever the resulting `dt_sub` is small
  enough. Three consequences apply when both are active:
  1. *Steady band-edge offset:* a swimmer holding an interior band against
     buoyancy sits `|w_sink| · dt_sub` beyond the edge towards which buoyancy
     pushes it (below `z_b` for a sinker, above `z_t` for a riser); the offset
     halves with `dt_sub` and vanishes in the continuum limit.
  2. *Overwhelmed swimming cap:* if `|w_sink|` exceeds the opposing swimming
     cap (`w_up` for a sinker, `w_down` for a riser), the swimmer cannot hold
     the band and leaves it at the net speed (`w_sink - w_up` for a sinker).
  3. *Boundary outcomes on clipped bands:* `dvm` writes no boundary resource,
     so buoyancy's `surface_outcome` and `bed_outcome` govern the sea surface
     and the bed. Where a target band collapses onto the bed or surface, DVM
     alone stops strictly short of the boundary (`GAMMA`) and never fires an
     outcome, whereas a nonzero `w_sink` pushing into that boundary carries the
     particle across it and triggers buoyancy's outcome (`to_settled` /
     `to_retired` at the bed for a sinker, `to_surfaced` at the surface for a
     riser). Use `clamp_alive` when swimmers resting on the bed or surface
     should stay `ALIVE`.

- **Worked example (classical solar-switched DVM with vertical mixing):**

```yaml
mode:
  Fdrift2D: false
  Fdrift3D: true
  time_dir: 1.0
  w_positive: up

numerics:
  dt: 3600.0
  integrator: rk2
  uv_interp: barycentric
  w_interp: barycentric
  temporal_interp: true
  output_freq: 1
  diffusion:
    enabled: true
    scheme: uniform
    az_enabled: true
    az_const: 1.0e-3
    seed: 7

mesh:
  type: fesom2
  meshpath: path/to/fesom.mesh.diag.nc
  rotation: fesom2             # geographic (lon_geo, lat_geo) is un-rotated for solar geometry

data:
  ncinput: path/to/output_dir/
  inicloud: seeds.dat
  output_path: dvm.zarr
  time_averaging: mean

time:
  start_time_idx: 0
  n_steps: 72
  on_exhausted: stop

modules:
  dvm:
    rule: solar_switch
    w_down: 0.01               # m/s; w_up defaults to w_down if omitted
    w_up: 0.01
    day_band: [100.0, 150.0]   # m, positive down (shallower day_band = reverse migration)
    night_band: [0.0, 30.0]
    h_c: 0.0                   # deg (use -6.0 or -12.0 for polar twilight)
    dt_switch: 600.0           # s
```

  For isolume following, set `rule: isolume` with `i_pref`,
  `light: {source: solar, i_zen: 1.0, i_s: 1.0e-6}` (or
  `light: {source: swr | par0, stream: <name>, units: ...}` from
  `data.aux_streams`, see `docs/aux_streams.md` and
  `examples/config_dvm_field_light.yaml`), and
  optional `attenuation: {kind: constant, k_c: 0.04}` (or
  `attenuation: {kind: chl, stream: <name>}`), `deadband`, `z_min`,
  `z_max`, and `dt_switch`. For depth keeping without solar geometry, set
  `rule: fixed_band` with `band: [50.0, 80.0]` and `w_down`/`w_up` (omitting
  `dt_switch`).

- **Tests:** host solar time and calendar mappings are tested in
  `tests/test_solar_time.py`; the `vertical_velocity` inputs (`needs_geo_pos`,
  `lon_geo`, `lat_geo`, `n_j2000`), driver byte identity, rotated-frame
  un-rotation, and core preflight refusals live in
  `tests/test_column_solar_inputs.py`; solar geometry, polar switching
  calendar, band velocity and round-off guard, isolume band, parse refusals,
  canonical config, declarations, capability rows, preflight guards, calendar
  refusals, attributes, and `kelp info` live in `tests/test_dvm_module.py`;
  field-light (`swr`, `par0`), chlorophyll attenuation, and `dvm_phase`
  diagnostic runs live in `tests/test_dvm_field_light.py`;
  configured one-column z-level and FESOM-C sigma runs against exact event
  solutions (polar day/night, isolume chases/catches, asymmetric speeds,
  bed-clipped bands, and pairing with `buoyancy`) live in
  `tests/test_dvm_runs.py`; configured invariance runs (`--stop-every` resume,
  particle sharding, thread-count invariance, rotated-frame equivalence,
  calendar variants, `data.time_stamp`, cycling clocks, and untouched driver
  fingerprints) live in `tests/test_dvm_invariance.py`; and slow-tier
  statistical validation of migrating particles with vertical `A_z` mixing
  against an Eulerian finite-volume solution lives in
  `tests/test_dvm_validation.py`.
