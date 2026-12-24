# Oil spill drift, weathering, and wave entrainment (`modules.oil`)

> **Covers:** the built-in `oil` physics module (`kelp.modules.oil`,
> `kelp.modules.oil_record`, module id `37`, version `"1"`) — surface slick and
> submerged droplet states, seawater state, evaporation (Fingas and MEDSLIK
> laws), breaking-wave entrainment, droplet size and rise velocity, oil records
> and temperature/weathering-dependent density, viscosity, and emulsification,
> wind drag, Stokes drift, sea-ice drift ramp, integer-quanta mass budget and
> dynamic statistics weights, configuration keys, forcing requirements and
> cadence limits, trajectory counters, backward runs, restarts, module
> combinations, 2-D/3-D scope, `kelp info`, and global attributes.
> **Does not cover:** auxiliary forcing stream setup in full (see
> `aux_streams.md`), Stokes drift depth profiles (see `surface_drift.md`),
> general in-run statistics configuration and merges (see `statistics/weights.md` §6.2,
> `statistics/per_particle.md` §6.9, `statistics/merging.md` §8), or internal engine and driver contracts (see `dev/engine.md`,
> `dev/backends.md`, `dev/statistics.md`).
>
> **Code:** `src/kelp/modules/oil.py:Oil`,
> `src/kelp/modules/oil.py:oil_init_status`,
> `src/kelp/modules/oil.py:oil_init_q0`,
> `src/kelp/modules/oil.py:oil_init_mass`,
> `src/kelp/modules/oil.py:oil_init_rho`,
> `src/kelp/modules/oil.py:oil_init_mu`,
> `src/kelp/modules/oil.py:oil_stage2_v1_surface`,
> `src/kelp/modules/oil.py:oil_stage2_v1_column`,
> `src/kelp/modules/oil.py:oil_stage2_v2_surface`,
> `src/kelp/modules/oil.py:oil_stage2_v2_column`,
> `src/kelp/modules/oil.py:oil_wind_drag`,
> `src/kelp/modules/oil.py:oil_ice_lock`,
> `src/kelp/modules/oil.py:oil_w_term`,
> `src/kelp/modules/oil.py:oil_entrain`,
> `src/kelp/modules/oil.py:oil_entrain_ice`,
> `src/kelp/modules/oil.py:oil_book_surface`,
> `src/kelp/modules/oil.py:oil_book_surface_ice`,
> `src/kelp/modules/oil.py:oil_book_column`,
> `src/kelp/modules/oil.py:oil_book_column_ice`,
> `src/kelp/modules/oil_record.py:OilRecord`,
> `src/kelp/modules/oil_record.py:read_record`,
> `src/kelp/modules/oil_record.py:derive`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

The `oil` module (`kelp.modules.oil`, id `37`, version `"1"`) tracks oil
parcels that start as a floating surface slick, evaporate, drift under currents,
wind, waves, and sea ice, and — in 3-D runs — are entrained by breaking waves
into buoyant subsurface droplets that rise back to the surface. It runs either
with fixed oil properties (`rho_kgm3`, `mu_pas`, `sigma_ow`) or with a JSON oil
record file that supplies temperature-dependent density and viscosity,
weathering viscosity growth, and water-in-oil emulsification.

Ready template: `examples/config_oil_3d.yaml`.

---

## 1. What a particle is and what its status means

Each tracked particle is a parcel of oil carrying a mass `oil_mass` (kg). Its
`status` and `failure_reason` distinguish where the parcel sits in the spill:

| Status (code) | Reason (code) | Physical meaning |
|---|---|---|
| `NOT_RELEASED` (`4`) | `NONE` (`0`) | Allocated before its delayed release step; holds its release `oil_mass` in the budget and does not move or weather. |
| `SURFACED` (`6`) | `SURFACE_HIT` (`3`) | Part of the surface slick at depth `z = 0`. Subject to evaporation, emulsification (with a record), wind drag, Stokes drift at `z = 0`, sea-ice drift (`ice_ramp: true`), breaking-wave entrainment (3-D), and coastal beaching. |
| `ALIVE` (`1`) | `NONE` (`0`) | A submerged oil droplet in the water column (3-D runs with `entrainment: true` only). Carries a droplet diameter `oil_d` in `[1e-6 m, d_o]`, rises by buoyancy, moves with the 3-D current, vertical diffusion (`A_z`), horizontal diffusion, and Stokes drift at depth `z`, and feels neither wind drag nor sea ice. Reaches `z = 0` to rejoin the slick (`SURFACED` / `SURFACE_HIT`). |
| `BEACHED` (`2`) | `NONE` (`0`) | Stranded at the coast (from either `SURFACED` or `ALIVE`). Immobile and no longer weathers; keeps its remaining `oil_mass`. Core resuspension is refused while beaching is enabled (`numerics.beaching.resuspension` must be `never`), because resuspending a stranded slick would return it to `ALIVE` without a droplet diameter. |
| `OUTSIDE` (`3`) | `OUT_OF_BOUNDS` (`2`) or `INTERPOLATION_FAILED` (`1`) | Left the mesh domain or failed velocity/wind interpolation. Keeps its last `oil_mass`. |
| `EXPIRED` (`5`) | `NONE` (`0`) | Retired at `time.max_age_days` (when configured). Keeps its last `oil_mass`. |

All releases must start at the sea surface (`z = 0`): any seed row with a
non-zero depth is refused before output in both 2-D and 3-D runs. When
`vertical: true`, the mesh's top interface must also lie at the sea surface
(`z_levels[0] == 0`).

---

## 2. Processes, equations, and sources

Every formula uses SI units internally, `g = 9.81 m s-2`, depth `z` positive
down, vertical velocity `w` positive down (negative values rise), and
temperature `T` in degrees Celsius (`T_K = T + 273.15` where kelvin is needed).

### 2.1 Seawater density and viscosity

Once per step at the step start (Stage 2, before the integrator moves the
particle), the module samples `temp_var` and `salt_var` from the run's own
ocean output at the particle's position (`z = 0` for slicks, `z` for droplets).
From those samples, `kelp.api.seawater.state` computes in-situ seawater density
`rho_w` (kg m-3) from the TEOS-10 75-term specific-volume polynomial (Roquet et
al., 2015) with pressure `p [dbar] = z [m]` and dynamic viscosity `mu_w`
(Pa s) from Sharqawy et al. (2010, Eqs. 22–23), yielding kinematic viscosity
`nu = mu_w / rho_w` (m2 s-1).

- `data.ts_convention` (`eos80` default: potential temperature and practical
  salinity; `teos10`: Conservative Temperature and Absolute Salinity) selects
  the equation-of-state branch.
- `temp_var` must carry a `units` attribute in kelvin (`K`, `kelvin`, `Kelvin`,
  subtracting `273.15`) or Celsius (`degC`, `deg_C`, `degree_C`,
  `degree_Celsius`, `degrees_Celsius`, `celsius`, `Celsius`, `C`, offset `0`).
  Missing or unrecognised units are refused before output.
- A sample is usable when temperature and salinity are finite and salinity is
  `>= 0`. On an unusable sample, evaporation skips the step, entrainment rate
  `Q` and rise speed `oil_w` are set to `0`, density and viscosity (with a
  record) keep their previous values bit for bit, and `oil_n_ts_invalid`
  increments by `1`.
- A droplet near the bed keeps a usable sample: below the mid-depth of a node's
  last wet layer the temperature and salinity of that layer hold, whatever the
  store has below the bed (`field_sampling.md` §2, "The scalars a module reads").

### 2.2 Evaporation (`SURFACED` slicks only)

Evaporation acts only on `SURFACED` particles with a usable temperature and
salinity sample. Submerged droplets and all other statuses keep `oil_f_evap`
unchanged bit for bit. When `evaporation` is not `none`, `f_max` in `(0, 1]`
(the maximum evaporable mass fraction) is required because it has no universal
default.

- **`fingas_log` (default; Fingas, 2004):** logarithmic law using
  the mass percentage distilled at 180 °C (`pct_d`, from the config or oil
  record) and the surface water temperature `T` (°C), with no wind dependence:

      B = (0.165 * pct_d + 0.045 * (T - 15)) / 100
      F_new = min(F + B * ln(1 + (dt / 60) * exp(-F / B)), f_max)    for B > 0
      F_new = F                                                       for B <= 0

  where `dt = |numerics.dt|` is in seconds. Because the law is written in a
  state form rather than advancing an exposure clock, a cold period with
  `B <= 0` neither condenses oil nor ages the slick; at constant temperature
  the steps telescope exactly to `F = B * ln(1 + t / 1 min)`.

- **`medslik` (De Dominicis et al., 2013, Eqs. B2–B4 and Table 2, after Mackay
  and Matsugu, 1973, and Reed, 1989):** wind-driven evaporation requiring
  `atmos_stream`, vapour pressure `p0_bar` (bar), and slick thickness `film_m`
  (m):

      dF/dt = k * (1 - F) * exp(-12 * F)
      k = (8e-4 * (3.6 * U10)^0.78 / film_m) * p0_bar * 2e-4 / (8.2e-5 * (T + 273.15))

  where `U10 = sqrt(u10^2 + v10^2)` is the 10-m wind speed in `m s-1` (`3.6 *
  U10` in `km h-1`). Each step integrates `y = exp(12 * F)` (`dy/dt = k *
  max(12 - ln(y), 0)`) with four fixed RK4 sub-steps and updates
  `F_new = min(F + (ln(y) - ln(y0)) / 12, f_max)`. In calm wind (`U10 = 0`) or
  without a usable wind sample, `F` does not change.

- **`none`:** evaporation is disabled (`oil_f_evap` and `oil_mass_evap` stay
  `0`).

Sea ice does not slow the evaporation down: neither law reads the ice concentration,
with `ice_ramp: true` neither. A slick in closed pack ice therefore evaporates here
like one in open water, which is too much where ice or snow covers the oil. Read the
evaporated mass of such a run as an upper limit; a second run with `evaporation: none`
gives the lower one.

### 2.3 Breaking-wave entrainment (3-D, `vertical: true`, `entrainment: true`)

**Entrainment rate** (Li et al., 2017; Röhrs et al., 2018, Eqs. 1–6). At the
start of each step, for a `SURFACED` slick lighter than seawater (`rho_w >
rho_o`) with usable temperature/salinity, wind, and sea-state samples:

    d_o = 4 * sqrt(sigma_ow / ((rho_w - rho_o) * g))
    We  = rho_w * g * Hs * d_o / sigma_ow
    Oh  = mu_o / sqrt(rho_o * sigma_ow * d_o)
    F_bw = 0.032 * (U10 - 5) / Tp       for U10 > 5 m s-1, else 0
    Q   = 4.604e-10 * We^1.805 * Oh^-1.023 * F_bw     (s-1)

where `d_o` is the Rayleigh–Taylor maximum stable droplet diameter (m), `We` is
the Weber number, `Oh` is the Ohnesorge number, `Hs` is the significant wave
height (m), `Tp` is the wave period (s), `sigma_ow` is the oil–water
interfacial tension (N m-1), and `rho_o`, `mu_o` are the oil density and
dynamic viscosity of the current step. If `rho_o >= rho_w` (not lighter than
water), `Q = 0` and `oil_n_not_lighter` increments.

**Sea state (`sea_state`):**

- `waves` (default): reads `hs` (valid `0 <= Hs <= 100 m`) and the wave period
  role named by `period_kind` (`tp` default, `tm02`, or `tm01`; valid
  `>= 0.1 s`) from `waves_stream` at step start.
- `jonswap_from_wind`: derives a fetch-limited sea state from `U10` and
  `fetch_m` (`X`, default `170 000 m`) using the Carter (1982) JONSWAP
  relations (as used by Nordam et al., 2019b):

      x  = g * X / U^2                         (U = max(U10, 1e-3) for U10 > 0)
      Hs = min(0.243, 0.0016 * sqrt(x)) * U^2 / g
      Tp = min(8.134, 0.286 * x^(1/3)) * U / g

  giving `Hs = 0 m`, `Tp = 1 s` when `U10 <= 0`. This option feeds entrainment
  only, never `modules.stokes`.

**Entrainment event and intrusion depth (`post_step`).** After advection and
beaching, a particle is eligible for entrainment only if it started the step as
`SURFACED` (`6`) with reason `SURFACE_HIT` (`3`) and was released before the
current step (`g > release_g`). A droplet that surfaces during the current step
cannot entrain in the same step (minimum surface residence of one step). The
entrainment probability over the step is:

    p = 1 - exp(-Q * open_water * dt)

where `open_water = 1` when `ice_ramp: false`, and `open_water = clip(1 - A,
0, 1)` from the step-end ice concentration `A` when `ice_ramp: true` (`1` if no
usable step-end ice sample exists). The kernel draws a pair of independent
32-bit uniforms `(u1, u2)` from counter-based RNG stream `entrain` (`1`, module
id `37`, keyed by `(seed, real_id, pid, g)`). If `u1 < p` (strict inequality),
the particle proposes `(ALIVE, NONE)` at a depth drawn uniformly from the
Delvigne and Sweeney (1988) intrusion band (Nordam et al., 2023, Eq. 19),
clipped to the end-of-step wet column `[z_top, z_bot]`:

    d1 = clip(1.15 * Hs, z_top, z_bot)
    d2 = clip(1.85 * Hs, d1, z_bot)
    z_new = d1 + (d2 - d1) * u2

If coastal beaching also fires in the same step, `BEACHED` outranks `ALIVE` and
the particle strands instead of entraining.

**Outer-step residence bias.** Because entrainment is decided once per outer
step `dt` rather than inside the vertical sub-step loop, the physical duration
a slick spends at the surface is biased high by roughly `(1/2 + theta_bar) *
dt / tau` (between `1/2` and `3/2` of `dt / tau`, where `tau = 1 / Q` is the
entrainment timescale and `theta_bar` is the mean fraction of the step
remaining after a droplet resurfaces). Shortening `dt_vert_s` does not remove
this bias.

What it does to a result (a slick of 880 kg m-3 and 0.05 Pa s in a 10 m/s wind
and waves of 2 m and 6 s, so that `tau = 220 s`; 4 000 particles, one day,
`A_z` 0.01 m2 s-1, Fingas evaporation with 30 % distilled at 180 degC):

| `dt / tau` | `dt` | time at the surface, mean of the day | evaporated after 1 day | against the first row |
|---|---|---|---|---|
| 0.03 | 6.75 s | 2.2 % | 15.9 % | |
| 0.14 | 30 s | 2.2 % | 16.2 % | + 1.5 % |
| 0.3 | 67.5 s | 2.4 % | 16.8 % | + 5 % |
| 1 | 216 s | 3.5 % | 18.5 % | + 16 % |
| 1.4 | 300 s | 4.1 % | 19.5 % | + 22 % |
| 4 | 900 s | 8.5 % | 23.4 % | + 47 % |

**The rule:** choose `numerics.dt` at or below `0.3 * tau` for the strongest
wind that matters (about 5 % too much evaporation), and `0.1 * tau` where the
evaporated mass is the result. `tau` need not be computed by hand: at its end
the run prints the smallest one it met beside the step,

    oil: smallest time scale of the mixing into the water 220 s; dt = 300 s, 1.4 of it (this job)

and it warns when `dt` was longer than `0.3 * tau` in more than 1 % of the
particle steps in which waves mix oil in, with the step to take. A test over
the stormiest day therefore gives the step of the whole run. Typical values for
this oil: 220 s at 10 m/s and 2 m waves; `tau` falls with the wave height to the
power 1.8 and with the wind above 5 m/s. With `ice_ramp: true` it is the time
scale under the ice, `1 / (Q (1 - A))` with the concentration `A` where the slick
lies; a slick that never leaves full ice has none, and the run prints neither the
line nor the warning. The line belongs to one job (a resumed run prints one for
each of its jobs). The global attribute `oil_entrainment_caveat` states the rule in the store.

### 2.4 Droplet diameter (`post_resolve`)

The volume median droplet diameter is computed at step start alongside `Q`
(Li et al., 2017; Röhrs et al., 2018, Eq. 12):

    d_V50 = d_o * 1.791 * (1 + 10 * Oh)^0.460 * We^-0.518     (for We > 0, else d_o)

Whenever a slick particle's entrainment proposal wins (`SURFACED` /
`SURFACE_HIT` at step start to resolved `ALIVE`), `post_resolve` draws one
standard normal variate `Z` from the separate stream `droplet_d` (`2`,
independent of `entrain`) and assigns a fresh droplet diameter (Nordam et al.,
2019b; Röhrs et al., 2018):

    oil_d = clip(exp(ln(d_V50) + sigma_ln * Z), 1e-6, d_o)     (m)

where `sigma_ln = sigma_log10 * ln(10)` (`sigma_log10` default `0.4`, in
`[0.1, 1]`). The diameter stays fixed while the particle remains `ALIVE` and is
reset to `0` whenever the resolved status is not `ALIVE`.

### 2.5 Droplet rise velocity (`vertical_velocity`)

For each `ALIVE` droplet with a usable temperature and salinity sample, Stage 2
computes the vertical velocity `oil_w` (m s-1, positive down) from excess
density `Delta = (rho_o - rho_w) / rho_w`, Stokes velocity
`w_S = Delta * g * d^2 / (18 * nu)`, and `Re_S = d * |w_S| / nu`:

- **`tkalich` (default; Tkalich and Chan, 2002, Eq. 13; Röhrs et al., 2018,
  Eq. 7):**

      w = w_S                                       if Re_S <= 50
      w = sign(Delta) * sqrt((8 / 3) * g * |Delta| * d)    otherwise

- **`johansen2000` (Johansen, 2000; Nordam et al., 2019b, Eqs. 8a–8b):**
  harmonic combination of `w_1 = |w_S|` and `w_2 = 1.054 * sqrt(d * g *
  |Delta|)`:

      w = sign(Delta) * (w_1 * w_2) / (w_1 + w_2)     (0 when w_1 + w_2 == 0)

In the vertical column step, `oil_w * time_dir` is integrated over
`n_sub = max(1, ceil(|dt| / dt_vert_s))` sub-steps (`dt_vert_s` default `60 s`;
combined with the vertical `A_z` kick when enabled). Crossing `z_top = 0` turns
the droplet into `SURFACED` (`SURFACE_HIT`); crossing the bed clamps it `ALIVE`.

### 2.6 Oil records, density, viscosity, and emulsification

**Without a record: give the properties of the weathered oil.** `rho_kgm3`, `mu_pas`
and `sigma_ow` stay the same for the whole run, while a real crude thickens within hours
to days, as its light part evaporates and it takes up water. A thin fresh oil kept for
weeks is beaten into small droplets by every sea and hardly comes up again: in a month
of North Sea weather almost all of an oil of 0.01 Pa s was under water, while an
oil of 1 Pa s was mostly at the surface. For a run longer than about a day set the density
and viscosity the oil has after the first day or two, or use a record, which computes
them.

When `oil.record` is set, the module replaces the fixed properties (`rho_kgm3`,
`mu_pas`, `sigma_ow`) with temperature-dependent fits and emulsification
parameters derived from a JSON oil record file (`src/kelp/modules/oil_record.py`).

**Obtaining a record and licence notice.** KELP does not bundle any oil record
files because the redistribution licence of the public generic oil data
collection is not settled. To use `oil.record`, obtain an oil record JSON file
in the NOAA `adios_db` schema from the NOAA ADIOS Oil Database and verify its
licence before use. Set `oil.record` to the file path (relative paths are
resolved against the configuration file's folder, and a leading tilde is
expanded).

**What a record file must contain.** KELP parses the JSON with the Python
standard library once when loading the configuration (no `adios_db` dependency
is required) and derives all parameters in SI units (temperatures in K,
reference temperature 288.15 K):

- `metadata.product_type` (non-empty string) and `metadata.API` (finite API
  gravity);
- `sub_samples[0].physical_properties.pour_point.measurement` (`value`, or
  `max_value` when given as a range, or `min_value` alone, in `C`, `K`, or `F`);
  optional: without it
  the counter of particles below the pour point stays 0;
- `sub_samples[0].physical_properties.densities` (`kg/m^3`, `g/cm^3`, `g/cm³`,
  `g/mL`):
  values at two or more temperatures are fitted by least squares to
  `rho_oil(T_K) = rho_a + rho_b * T_K`; `rho15` is interpolated linearly at
  288.15 K (extrapolated with `rho_b` outside the data), several densities at
  one temperature being averaged first. Most records give the density at one
  temperature only; the line then has a usual slope by the rule of `adios_db`: `rho_b = -0.9`
  kg m-3 K-1 below 875 kg m-3 and `-0.8` above for a value within 5 K of 15 °C,
  `-0.85` for one at another temperature;
- `kinematic_viscosities` (`cSt`, `mm^2/s`, `m^2/s`) or `dynamic_viscosities`
  (`cP`, `mPa.s`, `mPa s`, `mPas`, `Pa.s`, `Pa s`, `kg/(m s)`, divided by `rho_oil(T_K)` when more dynamic
  entries than kinematic entries are present): values at two or more
  temperatures are all fitted by least squares to
  `ln(nu(T_K)) = ln(nu_a) + nu_k / T_K`; `mu15 = rho15 * nu(288.15 K)`. Several
  values at one temperature are allowed; their mean must decrease from each
  temperature to the next. From one temperature only, `nu_k = max(s * rho15 + i,
  m)` with the fits of `adios_db` to the oils of its database by product type
  (`KVIS_SLOPES`; crude oil: `s = 23.99`, `i = -15357`, `m = 149` K); a product
  type without such a fit (`Refinery Intermediate`, `Refined Product NOS`,
  `Other`, `Bitumen`, ...) needs two temperatures;
- interfacial tension `sigma_ow`: `interfacial_tension_seawater` nearest 15 °C
  (ties to the lower temperature), else `interfacial_tension_water`, else the
  API correlation `0.001 * (39 - 0.2571 * API)` (`N/m`, `mN/m`, `dyne/cm`);
- maximum emulsion water content `y_max` and onset evaporated fraction `f_bull`
  from measured `Stable`, `Mesostable`, or `Entrained` emulsions across all
  `sub_samples` (`y_max` from all three stabilities; `f_bull` from `Stable` or
  `Mesostable`). When no qualifying emulsion measurement is present, crude oils
  and bitumen blends (`Crude Oil NOS`, `Bitumen Blend`) use the `adios_db`
  correlations (`y_max = 0.9` for `mu15 <= 0.05 Pa s`, else
  `max(0.9 - 0.0952 * ln(mu15 / 0.05), 0)`; `f_bull` from `nickel`/`vanadium`
  in `bulk_composition`, `SARA.asphaltenes`, and `API`), while other product
  types get `y_max = 0` and `f_bull = 1`. Records whose emulsion entries are
  marked with unknown stability ignore those entries and fall back to the
  product-type rule (so non-crude oils do not emulsify unless `oil.y_max` and
  `oil.f_bull` are set explicitly). With `oil.f_bull` set, the record's
  asphaltenes and metals are not read;
- `distillation_data` (`type: "mass fraction"` and `cuts`, linearly interpolated
  at 180 °C for `%D`), read **only** when `evaporation: fingas_log` and
  `oil.pct_d` is not set. Volume-fraction cuts or 180 °C outside the cuts
  (unless fixed at 0 % below or 100 % above) are refused with instructions to
  set `oil.pct_d`.

The run log and `oil_density_fit_source` / `oil_viscosity_fit_source` (`densities` /
`viscosities`, or `default`) say where the two slopes come from. A measurement
without a value is left out. Of the 1460 records of the database (December 2026)
1347 are read when `oil.pct_d` is set; most of them give no distillation cuts by
mass, so set `oil.pct_d` or choose another evaporation law for these.

Any unrecognised unit string or failed fit is refused at load, naming the
record file and field. So are a temperature at or below absolute zero, a
viscosity not above 0, a fitted density not above 0 at the temperature of a
dynamic viscosity, and an API gravity not above 0 where the onset correlation
for `f_bull` needs it. At release, `oil_rho` and `oil_mu` start at `rho15` and
`mu15`.

**Weathering update of density, viscosity, and emulsion.** At step start (for
`SURFACED` and `ALIVE` particles with a usable temperature and salinity sample,
from step-start `F = oil_f_evap` and `Y = oil_y`):

    rho_oil = rho_a + rho_b * T_K
    mu_oil  = rho_oil * nu_a * exp(nu_k / T_K)
    mu      = mu_oil * exp(4 * F) * exp(2.5 * Y / (1 - 0.65 * Y))
    rho     = (1 - Y) * rho_oil + Y * rho_w

The factor `exp(4 * F)` follows De Dominicis et al. (2013, Eq. B7), and the
emulsion viscosity factor follows Mooney (1951; De Dominicis et al., 2013,
Eq. B14). These `rho` and `mu` values enter entrainment and droplet rise in the
same step; new `F` and `Y` computed later in Stage 2 act on entrainment on the
following step. Without a usable temperature and salinity sample, `oil_rho` and
`oil_mu` keep their previous values bit for bit. Density does not vary directly
with evaporation `F`.

**Emulsification** (`emulsification: true`, default with a record; De Dominicis
et al., 2013, Eq. B15, after Mackay, 1980). For `SURFACED` slicks with
`emulsification: true`, `y_max > 0`, a usable wind sample, and step-start
`F >= f_bull`, water content `Y` advances over `dt` by the exact constant-wind
solution of `dY/dt = 1.6e-6 * (U10 + 1)^2 * (1 - Y / y_max)`:

    Y_new = y_max - (y_max - Y) * exp(-1.6e-6 * (U10 + 1)^2 * dt / y_max)

Otherwise `Y` keeps its bits. The pour point (`pour_c`) is a diagnostic only:
`SURFACED` steps with usable `T < pour_c` increment `oil_n_below_pour_point`
without stopping the slick.

### 2.7 Drift with wind, Stokes drift, and sea ice

| Particle status | Ocean current | Wind drag (`oil`) | Stokes drift (`stokes`) | Ice velocity lock (`ice_ramp: true`) |
|---|---|---|---|---|
| `SURFACED` (slick) | at `z = 0` | `time_dir * windage * (u10, v10)` | `u_s(z = 0)` | `alpha = clip((A - 0.3) / 0.5, 0, 1)` |
| `ALIVE` (droplet) | at `z` | none (`+0.0`) | `u_s(z)` (depth profile) | none (`alpha = 0`) |
| `BEACHED`, terminal | none | none | none | none |

- **Wind drag (`velocity_add`):** acts on `SURFACED` slicks at every RK stage
  (`+0.0` for droplets and all other statuses). When `oil.windage` is omitted,
  it defaults to `0.02` if `modules.stokes` is active and `0.03` otherwise
  (Röhrs et al., 2018, pp. 1585–1586; Reed et al., 1994). When `modules.stokes`
  (`source: waves`) is present and `oil.windage` is set explicitly,
  `oil.stokes_attribution` is required (`fitted_with_stokes`,
  `fitted_without_stokes`, or `unknown`) to record whether the chosen drag
  factor already includes Stokes drift; setting `stokes_attribution` without
  `stokes` is refused. A missing wind sample under a slick sets the stage
  failure flag (`INTERPOLATION_FAILED`), except when full ice lock (`alpha = 1`)
  replaces the velocity.
- **Stokes drift:** supplied by `modules.stokes` (`source: waves`,
  `surface_drift.md`). `stokes` with `source: wind_fraction` is refused beside
  `oil` because it adds a second wind-parallel surface term. Its counter
  `stokes_missing_steps` counts every step a slick starts without a wave sample,
  also in ice (`ice_ramp: true`), whatever `alpha` is.
- **Sea ice (`ice_ramp: true`):** uses a field-kind velocity lock
  (`vel_lock_kind = "field"`) re-evaluated at every RK stage on `SURFACED`
  particles from `ice_stream` using concentration-masked barycentric
  interpolation (`floor = 0.01`; Nordam et al., 2019a):

      alpha = clip((A - 0.3) / 0.5, 0, 1)
      u_stage = (1 - alpha) * (u_ocean + du_wind + du_stokes) + alpha * u_ice

  Notice that wind drag and Stokes drift sit inside the water-side factor
  `(1 - alpha)`. In open water (`A <= 0.3`), or when the ice concentration is
  missing or the ice velocity stencil is all-masked above `0.3`, `alpha` is
  exact `+0.0` and the water-side velocity is kept bit for bit. At `alpha == 1`
  (`A >= 0.8` with a valid ice velocity), the slick moves with the ice velocity
  alone and neither the ocean mask nor a missing wind fails the stage.
  Horizontal diffusion is left unchanged in ice (`oil_kh_scale = 1.0`), because
  scaling `Kh` with a spatially varying `alpha` requires a `Kh * grad(kh_scale)`
  drift term that KELP does not implement.

### 2.8 What the module leaves out

This version does not model:

- pseudo-component evaporation, boiling-point cuts, or direct changes in oil
  density due to evaporation;
- subsurface releases or blowout plume dynamics (all seeds must have depth `0`);
- slick thickness evolution, surface spreading, or film-thickness-dependent
  droplet laws (such as Johansen et al., 2015);
- shoreline holding capacity or refloating of stranded oil;
- dissolution, biodegradation, photo-oxidation, oil–sediment aggregation, or
  encapsulation in growing sea ice;
- a cover of sea ice or snow that hinders evaporation (§2.2);
- mechanical solidification at the pour point (diagnostic counter only).

---

## 3. Mass budget in whole quanta and statistics weights

Oil masses are stored as exact integer multiples of a configured mass quantum
`q = mass_quantum_kg` (default `mass_max_kg * 2^-24`), so mass conservation
holds exactly in any summation order across threads, shards, and restarts.

1. **Setup (`NOT_RELEASED` included).** `oil_mass` declares
   `initial_from="seed_weight"`: when the seed file (`data.inicloud`) has a
   fifth column of release masses in kg, every slot receives its seed mass (and
   `mass_max_kg` is required so every shard shares one quantum); without a
   fifth column, every slot receives `min(particle_mass_kg, mass_max_kg)`
   (where `mass_max_kg` defaults to `particle_mass_kg`). Preflight refuses
   any mass that is non-finite, `<= 0`, above `mass_max_kg`, rounds to `0`
   quanta, or exceeds `mass_max_kg` after rounding to whole quanta.
2. **Release (`init_particles`).** At each particle's release,
   `oil_q0 = rint(oil_mass / q)` (ties to even, stored as `int64`, internal
   `to_write=False`) and `oil_mass = oil_q0 * q` bit for bit.
3. **Each step (`update_state`, `SURFACED` only).** After updating `oil_f_evap`:

       E = min(floor(oil_q0 * oil_f_evap + 0.5), oil_q0)
       oil_mass      = (oil_q0 - E) * q
       oil_mass_evap = E * q

   All non-`SURFACED` statuses keep their bits unchanged. Because `E` is
   computed from the cumulative fraction `oil_f_evap` rather than summing
   rounded per-step increments, slow late evaporation continues to advance
   accurately, and `oil_mass + oil_mass_evap == oil_q0 * q` on every particle
   at every step.
4. **Exact round-trip bound.** Preflight requires `N_max = rint(mass_max_kg /
   q)` to be `< 2^53` when `q` is an exact power of two (`math.frexp(q)[0] ==
   0.5`) and `< 2^51` otherwise, and `q >= sys.float_info.min`. This guarantees
   that `rint((n * q) / q) == n` recovers the exact integer count of quanta
   from the `float64` mass.

### Coupling with `statistics.weights` and computing the budget total

To accumulate an exact mass budget by status inside the run, pair `modules.oil`
with dynamic statistics weights on `oil_mass` and a weighted `budget` item
(`statistics/weights.md` §6.2, `statistics/per_particle.md` §6.9):

```yaml
statistics:
  output_path: spill_statistics.zarr
  weights:
    property: oil_mass
    quantum: 1.1920928955078125e-07   # must match oil's mass_quantum_kg (printed by kelp info)
    max: 2.0                          # must match oil's mass_max_kg
    units: kg                         # required: must be kg
  windows:
    day: {every: 1D}
  items:
    - name: fate
      type: budget
      by: [window]
      window: day
      weighted: true
```

When `statistics.weights.property` is `oil_mass`, `oil`'s preflight checks that
`quantum` equals `oil`'s effective `mass_quantum_kg`, `max` equals `oil`'s
effective `mass_max_kg`, and `units` is `"kg"` (omitting `units` or setting
another unit is refused).

Because the `budget` item includes the `surfaced` status bin alongside
`not_released`, `alive`, `beached`, `outside` (and `expired` with
`time.max_age_days`), every particle is accounted for at every sampled step
end. The statistics store does not store the initial total `M_tot` for dynamic
weights, so compute it from the seed file (or `particle_mass_kg`):

- **with a seed weight column `w` (kg),** tiled across pulses:
  `M_tot_quanta = n_pulses * int(np.sum(np.rint(w / q).astype(np.int64)))`,
  and `M_tot_kg = M_tot_quanta * q`;
- **without a seed weight column** (`P` total particles across pulses):
  `M_tot_quanta = P * int(np.rint(particle_mass_kg / q))`,
  and `M_tot_kg = M_tot_quanta * q`.

For any window `w` with `S = steps_in_window[w]` sampled step ends, dividing
the `budget` `weight` array by `S` gives the window-mean remaining oil mass by
status, and:

    evaporated_mass(w) = M_tot_kg - sum_status(weight(w) / S)
    released_mass(w)   = M_tot_kg - weight(w, status="not_released") / S

In raw integer quanta (`read_generation`), `S * M_tot_quanta -
sum_status(weight_raw(w))` equals the exact sum of evaporated quanta across all
sampled steps, independent of summation order, threads, shards, or restarts.

Note on headroom and precision: with the default quantum `mass_max_kg * 2^-24`,
`max_term = 2^24`, which fits roughly `5.5e11` particle-steps in a weighted
`budget` (for example `10^7` particles over 30 days at 600 s). Weighted `sums`
items multiply `max_term` by the summed quantity's bound and may require a
coarser `mass_quantum_kg`. Under `numerics.output_float32: true`, trajectory
records store `oil_mass` in `float32`, whereas the simulation state and
statistics always compute and quantise from `float64`.

### The mass budget as a table

Where is the oil, and how much has evaporated? The trajectory file and the
statistics store both answer, and the two snippets below print the answer. The
example is a small spill of 100 kg in 50 particles, followed for 3 days at
`dt = 600` s with a record at every step, in a wind of 8 m/s and waves of 1.2 m
near a coast to the east (`beaching: {enabled: true, criteria: [coastal_element],
resuspension: never}`).

**From the trajectory file, at an instant.** The file must hold every particle
(`statistics.trajectories: all`, the default). Particles not released yet have no
mass in it and are missing from the total.

```python
import numpy as np
import xarray as xr

ds = xr.open_dataset("tracks_oil.nc")                 # of a Zarr store: xr.open_zarr
flags = ds["status"].attrs
code = dict(zip(flags["flag_meanings"].split(), np.atleast_1d(flags["flag_values"])))
where = ["surfaced", "alive", "beached", "outside"]   # slick, droplets, ashore, left the mesh

print("kg at the end of" + "".join(f"{w:>10s}" for w in where) + "  evaporated   total")
for day in (1, 2, 3):
    now = ds.isel(time=day * 144 - 1)                 # 144 records a day
    mass, status = now["oil_mass"].values, now["status"].values
    kg = [np.nansum(mass[status == code[w]]) for w in where]
    evaporated = np.nansum(now["oil_mass_evap"].values)
    print(f"day {day}           " + "".join(f"{x:10.2f}" for x in kg)
          + f"{evaporated:12.2f}{sum(kg) + evaporated:8.2f}")
```

```text
kg at the end of  surfaced     alive   beached   outside  evaporated   total
day 1                25.61     60.06      0.00      0.00       14.33  100.00
day 2                28.46     41.90     13.54      0.00       16.10  100.00
day 3                23.11     29.80     30.16      0.00       16.93  100.00
```

**From the statistics store, as daily means.** This needs no trajectories. The item
sums the mass at every step end of a day, so it is divided by the number of step ends;
what is missing from the mass of the seed file has evaporated:

```python
import numpy as np
from kelp.statistics import open_statistics

fate = open_statistics("spill_statistics.zarr").items["fate"]
quantum = fate.attrs["weight_quantum"]
seeds = np.loadtxt("seeds.dat", ndmin=2)[:, 4]        # the release masses, kg
total = np.rint(seeds / quantum).sum() * quantum      # times time.n_pulses in a pulsed release
mean = fate["weight"] / fate["steps_in_window"]       # kg, mean over the step ends of the day
where = ["not_released", "surfaced", "alive", "beached", "outside"]

print("kg, mean of" + "".join(f"{w:>13s}" for w in where) + "  evaporated   total")
for day in mean["window"].values:
    kg = [float(mean.sel(window=day, status=w)) for w in where]
    print(f"{day}   " + "".join(f"{x:13.2f}" for x in kg)
          + f"{total - sum(kg):12.2f}{total:8.2f}")
```

```text
kg, mean of not_released     surfaced        alive      beached      outside  evaporated   total
20050101            0.00        35.39        52.36         0.00         0.00       12.25  100.00
20050102            0.00        32.80        46.76         5.10         0.00       15.34  100.00
20050103            0.00        24.89        36.25        22.30         0.00       16.55  100.00
20050104            0.00        23.11        29.80        30.16         0.00       16.93  100.00
```

The last line is the single step end at midnight that closes the third day: there the
mean is the value itself, the same as in the first table. Shorter fixed
windows (`day: {every_days: 0.25}`) come closer to instants.

---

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

---

## 5. Trajectory counters and sample validity

Every `oil` run declares nine 1-D `(trajectory,)` `int32` summary variables
(unaffected by `numerics.output_float32: true`, checkpointed in restarts, merged
across shards by `utils/concat_trajectories.py`, and summed in 64 bits on the
per-leg summary line in the run log). Counters belonging to disabled processes
stay `0`.

| Counter | Hook | Counts (per particle-step) |
|---|---|---|
| `oil_n_entrained` | `post_resolve` | `SURFACED` / `SURFACE_HIT` at step start resolved to `ALIVE` (entrainment proposal won; a proposal that lost to beaching is not counted). |
| `oil_n_surfaced` | `post_resolve` | `ALIVE` at step start resolved to `SURFACED` / `SURFACE_HIT`. |
| `oil_n_beached` | `post_resolve` | `ALIVE` or `SURFACED` at step start resolved to `BEACHED`. |
| `oil_n_ts_invalid` | `update_state` | `SURFACED` or `ALIVE` at step start with an unusable temperature or salinity sample (`temp_ok == 0`, `salt_ok == 0`, or `salt < 0`). |
| `oil_n_wind_invalid` | `update_state` | `SURFACED` at step start with an unusable wind sample when a Stage-2 wind process is active (entrainment, `medslik`, or `emulsification`). |
| `oil_n_sea_state_invalid` | `post_resolve` | `SURFACED` at step start with entrainment on and an unusable sea state (`oil_sea_ok == 0`), subject to the ice and exit rules below. |
| `oil_n_ice_invalid` | `post_resolve` | `SURFACED` at step start with `ice_ramp: true` and resolved status not `OUTSIDE`, where the step-end ice sample has no valid concentration (`ice_conc_ok == 0`) or has `ice_conc > 0.3` with an all-masked velocity stencil (`ice_end_all_masked != 0`). |
| `oil_n_not_lighter` | `update_state` | `SURFACED` at step start with entrainment on and usable T/S where `rho_o >= rho_w`. |
| `oil_n_below_pour_point` | `update_state` | `SURFACED` at step start with an oil record and usable T/S where `T < pour_c`. |

**Important details on the ice and sea-state counters:**

- **Open-water wording with ice:** both `oil_n_ice_invalid` and
  `oil_n_sea_state_invalid` use the ice sample evaluated at the **end of the
  step**, at the particle's end position (whereas the ice lock itself evaluates
  the ice field at each RK stage). In open water (`ice_conc <= 0.3`), a masked
  ice velocity is normal and is not counted in `oil_n_ice_invalid`. Under sea
  ice (`ice_conc_ok != 0` and `ice_conc > 0` at the end of the step), wave
  archives often mask wave parameters; such missing sea-state samples are
  expected under ice and are **not** counted in `oil_n_sea_state_invalid`
  (only open-water steps with `ice_conc_ok == 0` or `ice_conc <= 0` are
  counted).
- **Slicks leaving the domain with an unusable sea state:** a slick particle
  that exits the domain (`status == OUTSIDE`) during a step in which its
  step-start sea state was unusable **is counted** in `oil_n_sea_state_invalid`
  in runs without `ice_ramp` (where the sea state is evaluated without needing
  a step-end ice sample), and **is not counted** in runs with `ice_ramp: true`
  (because an `OUTSIDE` particle has no step-end position on the mesh at which
  to check whether it was in open water or under ice).

The per-leg summary line printed to the run log has the form:

    oil: entrained <a>, surfaced <b>, beached <c>; invalid samples (particle-steps so far): temperature or salinity <d>, wind <e>, sea state <f>, ice <g>; oil not lighter than the water <h>; below the pour point <i>

---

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

---

## 7. Properties, `kelp info`, and global attributes

**Per-particle properties:**

- *Written record properties (`(trajectory, time)`, `float64`, or `float32`
  under `numerics.output_float32: true`):* `oil_mass` (`kg`), `oil_mass_evap`
  (`kg`), `oil_f_evap` (`1`), plus `oil_d` (`m`, with entrainment) and `oil_y`
  (`1`), `oil_rho` (`kg m-3`), `oil_mu` (`Pa s`) with a record.
- *Internal record properties (`to_write=False`, `restart=True`):* `oil_q0`
  (`int64`), plus with entrainment `oil_w`, `oil_q_ent`, `oil_hs`, `oil_d50`,
  `oil_d_o` (`float64`) and `oil_sea_ok` (`int8`).
- *Written trajectory summaries (`(trajectory,)`, `int32`):* the nine counters in
  §5.

**`kelp info`:** under `Modules:` prints the module declaration (`properties:`,
`output:`, `per trajectory:`, `writes:`, `backward:`, `capability:`), followed
by `modules.oil:` preflight notes showing the oil properties or derived record
summary (`rho15`, `mu15`, `sigma_ow`, `Y_max`, `F_bull`, pour point, `%D` and
their sources), the mass quantum and maximum (in kg and quanta, plus seed-mass
range), the active processes (evaporation, entrainment and sea state, rise law,
wind drag and attribution, ice ramp), and `sub-steps` when `vertical: true`.

**Global attributes** (written to trajectory output; switches are `"on"` or
`"off"`): `oil_form` (`properties` | `record`), `oil_evaporation`, `oil_f_max`
(when evaporating), `oil_pct_d` and `oil_pct_d_source` (`fingas_log`),
`oil_p0_bar` and `oil_film_m` (`medslik`), `oil_vertical`, `oil_entrainment`,
`oil_sea_state` and either `oil_fetch_m` (`jonswap_from_wind`) or
`oil_wave_period_role` (`waves`), `oil_sigma_log10`, `oil_rise_law` (with
entrainment), `oil_windage`, `oil_windage_stokes_attribution` (with `stokes`),
`oil_ice_ramp`, `oil_ice_ramp_limits` (`(0.3, 0.8)`) and `oil_kh_scale` (`1.0`,
with `ice_ramp`), `oil_mass_quantum_kg`, `oil_mass_max_kg`,
`oil_particle_mass_kg` (without seed weights), `oil_max_forcing_interval_s`
(when reading wind or waves), `oil_dt_vert_s` and `oil_n_sub` (with
`vertical`), `oil_temp_offset`, `oil_ts_convention` (`teos10` only),
`oil_sigma_ow`, `oil_entrainment_caveat` (with entrainment); without a record
`oil_rho_kgm3` and `oil_mu_pas`; with a record `oil_record`,
`oil_record_sha256`, `oil_record_product_type`, `oil_record_api`,
`oil_density_fit`, `oil_viscosity_fit`, `oil_density_fit_source`, `oil_viscosity_fit_source`, `oil_rho15`, `oil_mu15`, `oil_y_max`,
`oil_y_max_source`, `oil_f_bull`, `oil_f_bull_source`, `oil_pour_point_c` (when the record gives one), and
`oil_emulsification`.

---

## 8. References

- ADIOS Oil Database (`adios_db` schema), NOAA Office of Response and Restoration. https://adios.orr.noaa.gov/
- Carter, D. J. T. (1982). Prediction of wave height and period for a constant wind velocity using the JONSWAP results. *Ocean Engineering*, 9(1), 17-33. https://doi.org/10.1016/0029-8018(82)90042-7
- De Dominicis, M., Pinardi, N., Zodiatis, G., & Lardner, R. (2013). MEDSLIK-II, a Lagrangian marine surface oil spill model for short-term forecasting – Part 1: Theory. *Geoscientific Model Development*, 6(6), 1851-1869. https://doi.org/10.5194/gmd-6-1851-2013
- Delvigne, G. A. L., & Sweeney, C. E. (1988). Natural dispersion of oil. *Oil and Chemical Pollution*, 4(4), 281-310. https://doi.org/10.1016/S0269-8579(88)80003-0
- Fingas, M. F. (2004). Modeling evaporation using models that are not boundary-layer regulated. *Journal of Hazardous Materials*, 107(1-2), 27-36. https://doi.org/10.1016/j.jhazmat.2003.11.007
- Johansen, Ø. (2000). DeepBlow – a Lagrangian plume model for deep water blowouts. *Spill Science & Technology Bulletin*, 6(2), 103-111. https://doi.org/10.1016/S1353-2561(00)00042-6
- Johansen, Ø., Reed, M., & Bodsberg, N. R. (2015). Natural dispersion revisited. *Marine Pollution Bulletin*, 93(1-2), 20-26. https://doi.org/10.1016/j.marpolbul.2015.02.026
- Li, Z., Spaulding, M. L., & French-McCay, D. (2017). An algorithm for modeling entrainment and naturally and chemically dispersed oil droplet size distribution under surface breaking wave conditions. *Marine Pollution Bulletin*, 119(1), 145-152. https://doi.org/10.1016/j.marpolbul.2017.03.048
- Li, Z., Spaulding, M., French McCay, D., Crowley, D., & Payne, J. R. (2017). Development of a unified oil droplet size distribution model with application to surface breaking waves and subsea blowout releases considering dispersant effects. *Marine Pollution Bulletin*, 114(1), 247-257. https://doi.org/10.1016/j.marpolbul.2016.09.008
- Mackay, D. (1980). Oil spill processes and models. Environment Canada Report EE-8.
- Mackay, D., & Matsugu, R. S. (1973). Evaporation rates of liquid hydrocarbon spills on land and water. *The Canadian Journal of Chemical Engineering*, 51(4), 434-439. https://doi.org/10.1002/cjce.5450510407
- Mooney, M. (1951). The viscosity of a concentrated suspension of spherical particles. *Journal of Colloid Science*, 6(2), 162-170. https://doi.org/10.1016/0095-8522(51)90036-0
- Nordam, T., Beegle-Krause, C. J., Skancke, J., Nepstad, R., & Reed, M. (2019a). Improving oil spill trajectory modelling in the Arctic. *Marine Pollution Bulletin*, 140, 65-74. https://doi.org/10.1016/j.marpolbul.2019.01.019
- Nordam, T., Kristiansen, R., Nepstad, R., van Sebille, E., & Booth, A. M. (2023). A comparison of Eulerian and Lagrangian methods for vertical particle transport in the water column. *Geoscientific Model Development*, 16, 5339-5363. https://doi.org/10.5194/gmd-16-5339-2023
- Nordam, T., Nepstad, R., Litzler, E., & Röhrs, J. (2019b). On the use of random walk schemes in oil spill modelling. *Marine Pollution Bulletin*, 146, 631-638. https://doi.org/10.1016/j.marpolbul.2019.07.002
- Reed, M. (1989). The physical fates component of the natural resource damage assessment model system. *Oil and Chemical Pollution*, 5(2-3), 99-123. https://doi.org/10.1016/S0269-8579(89)80009-7
- Reed, M., Turner, C., & Odulo, A. (1994). The role of wind and emulsification in modelling oil spill and surface drifter trajectories. *Spill Science & Technology Bulletin*, 1(2), 143-157. https://doi.org/10.1016/1353-2561(94)90022-1
- Röhrs, J., Dagestad, K.-F., Asbjørnsen, H., Nordam, T., Skancke, J., Jones, C. E., & Brekke, C. (2018). The effect of vertical mixing on the horizontal drift of oil spills. *Ocean Science*, 14(6), 1581-1601. https://doi.org/10.5194/os-14-1581-2018
- Roquet, F., Madec, G., McDougall, T. J., & Barker, P. M. (2015). Accurate polynomial expressions for the density and specific volume of seawater using the TEOS-10 standard. *Ocean Modelling*, 90, 29-43. https://doi.org/10.1016/j.ocemod.2015.04.002
- Sharqawy, M. H., Lienhard, J. H., & Zubair, S. M. (2010). Thermophysical properties of seawater: a review of existing correlations and data. *Desalination and Water Treatment*, 16, 354-380. https://doi.org/10.5004/dwt.2010.1079
- Tkalich, P., & Chan, E. S. (2002). Vertical mixing of oil droplets by breaking waves. *Marine Pollution Bulletin*, 44(11), 1219-1229. https://doi.org/10.1016/S0025-326X(02)00178-9
