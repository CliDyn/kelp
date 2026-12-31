# Oil: evaporation, entrainment, droplets, drift

> **Covers:** sea water, the three laws of evaporation and how to choose between them, entrainment by breaking waves, droplet diameter and rise, drift with wind, waves and ice, and what the module leaves out.
> **Index of the guide:** [oil.md](../oil.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/modules/oil.py:oil_stage2_v1_surface`, `src/kelp/modules/oil.py:oil_stage2_v1_column`, `src/kelp/modules/oil.py:oil_stage2_v3_surface`, `src/kelp/modules/oil.py:oil_stage2_v3_column`, `src/kelp/modules/oil.py:oil_wind_drag`, `src/kelp/modules/oil.py:oil_ice_lock`, `src/kelp/modules/oil.py:oil_w_term`, `src/kelp/modules/oil.py:oil_entrain`, `src/kelp/modules/oil.py:oil_entrain_ice`.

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
  subtracting `273.15`) or Celsius (`degC`, `deg_C`, `degree_C`, `degrees_C`,
  `degree_Celsius`, `degrees_Celsius`, `celsius`, `Celsius`, `C`, `grad C`, `°C`, offset `0`).
  Missing or unrecognised units are refused before output. A `salt_var` whose
  `units` attribute is in `kg/kg` (`kg/kg`, `kg kg-1`) is also refused before
  output; practical salinity or `g/kg` is expected.
- A sample is usable when temperature and salinity are finite and salinity is
  `>= 0`. On an unusable sample, evaporation skips the step, entrainment rate
  `Q` and rise speed `oil_w` are set to `0`, density and viscosity (with a
  record) keep their previous values bit for bit, and `oil_n_ts_invalid`
  increments by `1`.
- A droplet near the bed keeps a usable sample: on node meshes, below the
  mid-depth of a node's last wet layer the temperature and salinity of that
  layer hold, whatever the store has below the bed ([field_sampling.md](../field_sampling.md)
  §2, "The scalars a module reads"); on C-grid meshes, the
  containing cell is read, linear in depth between the centres of its layers, and the lowest wet layer holds at the bed
  ([oil/setup.md](setup.md) §6.5).

### 2.2 Evaporation (`SURFACED` slicks only)

Evaporation acts only on `SURFACED` particles with a usable temperature and
salinity sample. Submerged droplets and all other statuses keep `oil_f_evap`
(and `oil_c1` to `oil_c7` under `fractions`) unchanged bit for bit. When
`evaporation` is `fingas_log` or `medslik`, `f_max` in `(0, 1]` (the maximum
evaporable mass fraction) is required because it has no universal default;
`fractions` takes its non-evaporating residue from the oil record's distillation
curve and refuses `f_max`.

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

- **`fractions` (evaporation by boiling fractions, requires an oil record with
  distillation cuts):** splits the oil into seven volatile fractions
  (`oil_c1` to `oil_c7`) and a non-evaporating residue (`w_res`) from the
  record's distillation curve ([records.md](records.md) §2.6), and evaporates
  each fraction at its own rate driven by the 10-m wind, water temperature, and
  slick thickness (`film_m`). Light fractions leave within hours while heavy
  fractions remain, so no `f_max` is needed, and the density of the remaining
  oil follows its composition.

  The mass transfer coefficient follows Mackay and Matsugu (1973), multi-fraction
  evaporation by Raoult's law follows Jones (1997) and Lehr et al. (2002), the
  vapour pressures follow Lyman, Reehl and Rosenblatt (1982) with the shift of
  Thomson (1946), and the fraction molar masses and densities follow Riazi
  (2005). These formulas were taken from the public source code of PyGNOME and
  `adios_db`, not from the original articles.

  Let `c_i` (`i = 1 ... 7`, dimensionless) be the mass of volatile fraction `i`
  over the released oil mass (starting from `w_i` of the record), `w_res = 1 -
  sum(w_i)` (dimensionless) the run-constant residue mass fraction, and
  `Tb_i = tb_0 + (i - 1) * tb_step` (K) the midpoint boiling point of bin `i`.
  For each fraction:

      dc_i / dt = -a_i * v(c) * c_i
      a_i       = K_i * P_i(T_K) / (film_m * R * T_K)                           (mol m-3 s-1)
      K_i       = 0.0048 * 1.380277 * U^0.78 * X^(-1/9) * (0.018 / M_i)^(1/3)   (m s-1)
      P_i(T_K)  = 101325 * exp((4.4036 + ln(Tb_i)) * (Tb_i - C_i)^2 / (0.97 * Tb_i)
                               * (1 / (Tb_i - C_i) - 1 / (T_K - C_i)))          (Pa)
      C_i       = 0.19 * Tb_i - 18                                              (K)
      M_i       = 1e-3 * (49.677 * (6.98291 - ln(1070 - Tb_i)))^1.5             (kg mol-1)
      rho_raw_i = 1000 * (1.8 * Tb_i)^(1/3) / 11.8                              (kg m-3)

  where `R = 8.314462618 J mol-1 K-1` is the gas constant, `T_K = T + 273.15 K`
  is the surface water temperature, `U = max(U10, 1) m s-1` is the effective
  10-m wind speed, `film_m` (m, required) is the constant slick thickness,
  `X = slick_diam_m` (m, default `100.0`) is the along-wind slick length,
  `0.018 kg mol-1` is the molar mass of water, and the residue has fixed
  `M_res = 0.8 kg mol-1` and `rho_res = 1050 kg m-3`. The molar volume `v(c)`
  (m3 mol-1) of the remaining oil mixture (residue included) is scaled to the
  record's linear density fit `rho_line(T_K) = rho_a + rho_b * T_K` (kg m-3):

      V_raw(c) = w_res / rho_res + sum_{i=1..7} (c_i / rho_raw_i)   (m3 per released kg)
      N(c)     = w_res / M_res   + sum_{i=1..7} (c_i / M_i)         (mol per released kg)
      v(c)     = V_raw(c) / (V_raw(w) * rho_line(T_K) * N(c))       (m3 mol-1)

  where `V_raw(w)` is `V_raw` evaluated at the fresh fractions `w`. If the
  remaining mass `w_res + sum(c_i)` falls to `1e-200` or below, `c_7` is stood
  in by `1` in `V_raw` and `N` so that all ratios stay finite.

  Each outer step `dt` (s) uses a two-stage midpoint-exponential update:

      c'_i    = c_i * exp(-a_i * 0.5 * dt * v(c))
      c_new,i = c_i * exp(-a_i * dt * v(c'))
      F_new   = max(F, 1 - w_res - sum_{i=1..7} c_new,i)

  This update is second-order accurate, exact when `v` is constant, never
  produces negative fractions or decreasing `F`, and requires no stability
  limit on `dt` (for an invented crude oil, hourly steps stay within 0.05
  percentage points of 1-s integration over two days). Because `U = max(U10,
  1 m s-1)`, evaporation continues at the 1 m s-1 rate in calm wind rather than
  stopping. Without a usable wind sample (`u10_ok == 0` or `v10_ok == 0`) or
  without a usable temperature and salinity sample (`ts_ok == 0`), `oil_c1` to
  `oil_c7`, `oil_f_evap`, `oil_mass`, and `oil_mass_evap` keep their bits
  unchanged, and `oil_n_wind_invalid` or `oil_n_ts_invalid` increments.

- **`none`:** evaporation is disabled (`oil_f_evap` and `oil_mass_evap` stay
  `0`).

Sea ice does not slow evaporation: none of the three evaporation laws reads the
ice concentration, with `ice_ramp: true` neither. A slick in closed pack ice
therefore evaporates here like one in open water, which is too much where ice or
snow covers the oil. Read the evaporated mass of such a run as an upper limit; a
second run with `evaporation: none` gives the lower one.

#### Choosing an evaporation law

Compared against the flume experiments of Brandvik et al. (2010) (evaporated
share of the volume from 0.25 to 72 h at -1.8 degC, 7 m s-1 wind, film thickness
1.8 mm), the root mean square difference in percentage points is given below. For
`fractions` it is the lost volume that is compared; the light oil goes first, so
this share is 3 to 6 points larger than the share of the mass (`oil_f_evap`). The
other two laws do not tell mass from volume, and their share is taken as it is.

| Oil | `fractions` | `fingas_log` | `medslik` (`p0_bar: 0.05`, not calibrated) |
|---|---|---|---|
| light crude, 797 kg/m3 | 7.8 (too fast) | 3.4 | 16 |
| paraffinic crude, 835 kg/m3 | 1.0 | 4.9 | 20 |

- Choose **`fractions`** where wind, water temperature, and film thickness
  should matter and the oil record has distillation cuts.
- Choose **`fingas_log`** where a published fit for the oil exists or nothing is
  known about the slick thickness.
- Choose **`medslik`** where its parameters (`p0_bar`, `film_m`, `f_max`) were
  calibrated for the oil and conditions.

**Limits of `fractions`:**

- `film_m` is the user's constant and the largest uncertainty: changing `film_m`
  by a factor of 10 moves the evaporated share by 8 to 10 percentage points.
- A light oil evaporates too fast.
- Emulsification does not slow evaporation (there is no `1 - Y` factor).
- After days of weathering, the mixture density is about 20 kg m-3 above the
  measured density, and the viscosity of the oil in the sea grows with that
  heavier density too ([records.md](records.md) §2.6).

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

  giving a calm sea, `Hs = 0 m` and `Tp = 1 s`, when `U10 <= 0` or when `Tp`
  comes out below 0.1 s (at the default fetch, a wind below about 0.12 m/s).
  A calm sea entrains nothing and is a usable sea state. This option feeds
  entrainment only, never `modules.stokes`.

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
each of its jobs). The damping `1 - A` has no lower limit of its own: under 99 % ice a storm
that mixes oil in within a minute in open water still does so within hours, and only a
concentration of exactly 1 stops it. The global attribute `oil_entrainment_caveat` states the rule in the store.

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
Under an ice shelf a rising droplet stays `ALIVE` on the base of the ice, and oil released there
begins on the base as droplets ([ice_shelves.md](../vertical/ice_shelves.md) §6.5).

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
  [surface_drift.md](../surface_drift.md)). `stokes` with `source: wind_fraction` is refused beside
  `oil` because it adds a second wind-parallel surface term. Its counter
  `stokes_missing_steps` counts every step a slick starts without a wave sample,
  also in ice (`ice_ramp: true`), whatever `alpha` is.
- **Sea ice (`ice_ramp: true`):** uses a field-kind velocity lock
  (`vel_lock_kind = "field"`) re-evaluated at every RK stage on `SURFACED`
  particles from `ice_stream` using concentration-masked barycentric
  interpolation on node meshes (`floor = 0.01`; Nordam et al., 2019a), or the
  C-grid flux scheme and containing-cell concentration on C-grid meshes
  ([sea_ice/cgrid.md](../sea_ice/cgrid.md) §14):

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

- direct changes in oil density due to evaporation with `fingas_log` or
  `medslik` (with `fractions`, the oil density follows the remaining
  boiling-point composition), and slowing of evaporation by water-in-oil
  emulsification;
- subsurface releases or blowout plume dynamics (all seeds must have depth `0`);
- slick thickness evolution, surface spreading, or film-thickness-dependent
  droplet laws (such as Johansen et al., 2015);
- evaporation of stranded oil, shoreline holding capacity, or refloating of
  stranded oil ([mass_budget.md](mass_budget.md): the stranded mass is an upper limit);
- dissolution, biodegradation, photo-oxidation, oil–sediment aggregation, or
  encapsulation in growing sea ice;
- a cover of sea ice or snow that hinders evaporation (none of the three
  evaporation laws reads ice concentration, §2.2);
- mechanical solidification at the pour point (diagnostic counter only).
