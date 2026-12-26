# Biofouling (`modules.biofouling`)

> **Covers:** algal biofouling of spherical microplastics in 3-D z-level runs (`kelp.modules.biofouling`, module id `39`, `version = "2"`) — the physical model, equations, and published sources; surface clamping, the held rule, and the biofilm on the bed; biofilm sub-steps (`dt_ode`) and the outer-step coupling limit; model variable mappings, accepted units, `data.ts_convention`, and the interval of the records; invalid samples and trajectory counters; supported setups, module incompatibilities, backward refusal, output attributes, and `kelp info`.
> **Does not cover:** fixed-speed or unfouled settling laws (see `buoyancy.md`), auxiliary stream clock and grid rules (see `aux_streams.md`), vertical column integration and `A_z` diffusion (see `vertical.md`, `diffusion.md`), or internal module-author contracts (see `dev/engine.md`).
> **Code:** `src/kelp/modules/biofouling.py:Biofouling`, `src/kelp/modules/biofouling.py:biofilm_geometry`, `src/kelp/modules/biofouling.py:encounter_kernel`, `src/kelp/modules/biofouling.py:loss_rate`, `src/kelp/modules/biofouling.py:phi1`, `src/kelp/modules/biofouling.py:biofilm_substep`, `src/kelp/modules/biofouling.py:bf_dietrich1982_npp`, `src/kelp/modules/biofouling.py:bf_w_term`, `src/kelp/engine/primary_cadence.py:check_primary_cadence`, `src/kelp/api/seawater.py:state` (authoritative implementation).
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

The `biofouling` module (`kelp.modules.biofouling`, built-in module id `39`, `version = "2"`) models spherical microplastic particles that accumulate an algal biofilm, grow heavier, and sink through the water column, then lose biofilm through grazing and respiration in dark or cold water and may rise again. It implements the biofilm model of Kooi et al. (2017) in the 3-D host-model forcing form of Lobelle et al. (2021) and Fischer et al. (2022).

Each particle carries its attached algal cell density `bf_a` (`A`, in `cells m-2` of clean plastic surface), its fouled radius `bf_r_tot` (m), its fouled bulk density `bf_rho_tot` (`kg m-3`), and its settling velocity `bf_w` (`m s-1`, **positive down**). The module sets the entire vertical settling velocity of its particles inside the vertical column step (`vertical.md`) on top of ocean vertical advection `w` and any vertical `A_z` diffusion kick.

---

## 1. Quick-start configuration

Microplastic spheres (`1 mm` LDPE) tracked in a 3-D FESOM2 run with daily ocean fields and 5-day REcoM biogeochemistry supplied through an auxiliary stream (a full runnable template is in `examples/config_biofouling.yaml`):

```yaml
mode:
  Fdrift2D: false
  Fdrift3D: true
  time_dir: 1.0
data:
  ncinput: path/to/ocean_output           # unod, vnod, w, temp, salt
  inicloud: path/to/ldpe_surface.dat      # lon lat depth [release_sec]
  time_averaging: mean
  aux_streams:
    bgc:
      reader: fesom2
      path: path/to/bgc_output            # 5-day REcoM means
      time_averaging: mean
      variables:
        algae: DiaC                       # mmol C m-3
        npp: [NPPd3D, NPPn3D]             # summed at load; mmol C m-3 d-1
        npp_denom: [DiaC, PhyC]           # one variable may appear in two roles
numerics:
  dt: 120.0                               # outer-step limit for 1 mm spheres
  integrator: rk4
  uv_interp: barycentric
  w_interp: barycentric
  temporal_interp: true
modules:
  biofouling:
    r_pl: 1.0e-3                          # m, clean sphere radius (one value per run)
    rho_pl: 920.0                         # kg m-3 (LDPE)
    law: dietrich1982                     # dietrich1982 (default), stokes, or cheng2009
    basis: carbon                         # carbon (default) or nitrogen
    growth: npp                           # npp (default) or none
    bgc_stream: bgc
    npp_denom: true                       # use stream role npp_denom (default false: algae)
    algae_units: mmol_m3
    npp_units: mmol_m3_d
    temp_var: temp                        # default; units attribute must be K or degC/C
    salt_var: salt                        # default
    surface_outcome: clamp_alive          # required; only accepted value
    bed_outcome: to_settled               # required: clamp_alive, to_settled, or to_retired
    guard:
      w_max: 0.05                         # optional bound (m/s) for layer-crossing guards
```

When the biogeochemical fields live in the run's own dataset on the same time axis (one variable per role), omit `bgc_stream` and `npp_denom` and name the variables directly:

```yaml
modules:
  biofouling:
    r_pl: 1.0e-3
    rho_pl: 920.0
    algae_vars: [DiaC]
    npp_vars: [NPPd3D]
    npp_units: mmol_m3_d
    surface_outcome: clamp_alive
    bed_outcome: to_settled
```

---

## 2. Physical model, equations, and scope

### 2.1 Fouled sphere geometry and settling velocity

The biofilm is treated as a uniform spherical shell of density `rho_bf` and cell volume `v_a` around a clean sphere of radius `r_pl`, surface area `theta = 4 pi r_pl^2`, and density `rho_pl` (Kooi et al. 2017, Eqs. 5–10). With the biofilm-to-plastic volume ratio `phi = 3 v_a A / r_pl`, the fouled radius and bulk density are:

```text
phi     = 3 v_a A / r_pl
r_tot   = r_pl (1 + phi)^(1/3)
rho_tot = (rho_pl + phi rho_bf) / (1 + phi)
```

The default cell volume `v_a = 2.0e-16 m3` gives an algal cell radius `r_a = (3 v_a / (4 pi))^(1/3) = 3.628 um` (Kooi et al. 2017).

From `r_tot`, `rho_tot`, and the in-situ seawater density `rho_w` and kinematic viscosity `nu` at the particle's step-start `(T, S, z)` (`kelp.api.seawater.state`: 75-term TEOS-10 specific volume of Roquet et al. 2015 with `p [dbar] = z [m]`, and dynamic viscosity of Sharqawy et al. 2010; see `buoyancy.md` §5), the settling velocity `bf_w` (m s⁻¹, **positive down**) is evaluated with `d = 2 r_tot` and relative excess density `delta = (rho_tot - rho_w) / rho_w` using one of three laws:

- `dietrich1982` (default): Dietrich (1982) for a sphere (`CSF = 1`, Powers roundness `6`), matching Kooi et al. (2017) Eqs. 2–4 with Dietrich's exact low-Reynolds-number Stokes coefficient `1 / 5832`.
- `stokes`: Stokes' law `delta g d^2 / (18 nu)`.
- `cheng2009`: Cheng (2009), Eq. 2 for smooth spheres across viscous to turbulent flow (`Re < 2e5`).

### 2.2 Biofilm rate equation

At the start of each step (Stage 2, `update_state`), for every `ALIVE` particle, temperature, salinity, ambient algae, and (under `growth: npp`) primary production and optional denominator are sampled at the step-start position and time and held over the step. The attached cell density `A` obeys Kooi et al. (2017), Eqs. 11 and 14–15:

```text
dA/dt = C(A) + lambda A
lambda = mu_A - (m_a + r20 * q10^((T - 20) / 10))
C(A)   = eps * beta_A * A_A / theta
beta_A = 4 pi (D_pl + D_a)(r_tot + r_a) + 0.5 pi r_tot^2 u_set + 1.3 gamma (r_tot + r_a)^3
D_x    = k_B (T + 273.16) / (6 pi mu r_x)
```

where `T` is temperature in °C, `mu = nu * rho_w` is dynamic viscosity (`kg m-1 s-1`), `k_B = 1.380649e-23 J K-1` is the Boltzmann constant, `eps = collision_eff`, `gamma` is the advective shear rate (`s-1`), `m_a` is grazing loss (`d-1` in configuration, converted to `s-1`), `r20` and `q10` set temperature-dependent respiration (`d-1` converted to `s-1`), and `u_set` is the differential-settling speed (equal to `|w|`, except zero under the held rule in §3). A sphere that starts the step on the bed collects and grows nothing in that step: there `C = 0` and `mu_A = 0`, so `dA/dt = -(m_a + r20 * q10^((T - 20) / 10)) A` (§3). The three terms of `beta_A` represent Brownian motion, differential settling, and shear encounter. The `273.16` offset in the Brownian term follows Lobelle et al. (2021) and Fischer et al. (2022).

Ambient algal concentration `c` (`mmol m-3`, clipped at `0`) is converted to cell number density `A_A` (`cells m-3`) using `basis` (Menden-Deuer and Lessard 2000; Kooi et al. 2017; Lobelle et al. 2021):

- `basis: carbon` (default): `A_A = max(c, 0) * (12.011 / 2726e-9)` (`4.4060895e6 cells` per `mmol C`).
- `basis: nitrogen`: `A_A = max(c, 0) * (14.007 / 356.04e-9)` (`3.9341085e7 cells` per `mmol N`).

Under `growth: npp` (default; Lobelle et al. 2021; Fischer et al. 2022), the attached algal growth rate `mu_A` (`s-1`) is the host model's primary production divided by the biomass denominator `D` (either the algae concentration or the separate `npp_denom` field, clipped at `0`), capped at `mu_max` (default `1.85 d-1`, Bernard and Rémond 2012):

```text
mu_A = clip(NPP / D, 0, mu_max)    for D > 0,   else 0
```

Under `growth: none`, no production field is read and `mu_A = 0`; the biofilm grows by collision alone and decays by grazing and respiration. This provides a recorded lower-bound fallback when 3-D primary production is not available in the host archive.

### 2.3 What this model leaves out and physical caveats

- **Oscillations remain a hypothesis:** Fischer et al. (2022) note that the predicted defouling–resurfacing oscillation in the open ocean has not yet been observed experimentally, and that biofilm densities above seawater have mainly been measured in coastal waters (Amaral-Zettler et al. 2021 measured `1150`–`1180 kg m-3`, hence Fischer et al. 2022 used `rho_bf = 1170 kg m-3` rather than Kooi et al.'s `1388 kg m-3`). Treat a biofouling run as a test of the Kooi mechanism under the chosen forcing rather than an operational forecast.
- **Validity of small and large particle sizes:** `r_pl` is restricted to `[1e-7, 1e-3]` m (`0.1 um` to `1 mm`); Lobelle et al. (2021) stop at `1 mm` because the Kooi formulation gives unrealistic sinking speeds for `10 mm` spheres. At the small end, Benner and Passow (2024) argue that algal biofouling cannot sink particles `<= 100 um` because `3 um` diatoms cannot coat `1`–`2 um` spheres as a dense shell and microbial biofilms can be lighter than seawater; particles near `0.1 um` are therefore outside the geometric assumptions of a uniform algal shell around a sphere.
- **Spheres and one size per run:** particles are spheres with a single configured `r_pl` and `rho_pl` per run. Non-spherical fouled shapes and per-particle size or density distributions (e.g. via seed columns) are not included.
- **Omitted processes:** fragmentation, aggregation with marine snow or biogenic particles (Michels et al. 2018; Benner and Passow 2024), Kooi et al.'s (2017) explicit light- and temperature-limited growth (which requires 3-D PAR with a diel cycle), host-model grazing fields (Fischer et al. 2022), wind-driven KPP mixing parameterisations (KELP uses its core vertical `A_z` diffusivity), and any two-way feedback onto the ocean biogeochemical fields are not included.

---

## 3. Why a clean floating particle is held at the surface

A clean buoyant plastic sphere (`rho_pl < rho_w`) starts with `bf_w < 0` and rises until it reaches the top of the water column (`z = z_top`, where `z_top = z_levels[0]`).

- **`surface_outcome` must be `clamp_alive`.** Setting `surface_outcome: to_surfaced` is refused (`surface_outcome: to_surfaced; a surfaced particle stops fouling, and fouling is what ends its floating; valid: clamp_alive`). Because `update_state` runs only on `ALIVE` particles, transitioning to `SURFACED` would halt biofilm growth permanently and prevent the particle from ever becoming negatively buoyant.
- **The held rule at `z <= z_top`:** when a particle sits at or above the column top (`z <= z_top`) at the start of a step and its instantaneous velocity in a sub-step is upward (`w < 0`), the module sets `u_set = 0` in the encounter kernel `beta_A` (following Lobelle et al. 2021 and Fischer et al. 2022). A floating particle clamped at the surface is not moving vertically through the water and therefore cannot sweep up algae by differential settling. Brownian motion and advective shear remain active, so the biofilm grows until `rho_tot > rho_w` (`w >= 0`), at which point `u_set = |w|` is restored and the particle begins to sink. Without this rule, a stationary `1 mm` sphere at the surface would collect algae at its full rise speed and sink almost twice as early (about `14.9 d` instead of `27.5 d` under idealised `25 °C`, `1 mmol C m-3` conditions). A particle below `z_top`, or one at `z_top` that is already sinking (`w >= 0`), keeps `u_set = |w|`; so does one held on the base of an ice shelf, where algae then grow too fast (`vertical/ice_shelves.md` §6.5).
- **At the bed (`bed_outcome: clamp_alive`):** a heavy particle stays `ALIVE` on the bed. In every step that starts on the bed it only loses biofilm, by grazing and respiration: `dA/dt = -(m_a + r20 * q10^((T - 20) / 10)) A`. If it is lighter than the bottom water at the end of the step it rises in that same step, and from the next step on it collects algae and grows again in the water (Kreczak et al. 2021 analyse such trapping below the surface). In shallow lit water a sphere can therefore go up and down between the bed and the water above it.
  - *Why nothing is collected:* the equations of §2.2 describe a sphere that moves through the water. One that lies on the bed does not move, so its settling speed `|w|` brings no algae to it. With that speed kept in `beta_A` a sphere on a shallow lit bed would grow heavier, count as faster, collect more, and grow without limit. That algae settle or grow on a sphere at the bed itself is not described by the model; the rule leaves it out.
  - *When a sphere is on the bed:* at the start of a step its depth is that of the bed of its column (the depth at which the previous step stopped it). The rule holds for the whole step and all its biofilm sub-steps, whatever the settling velocity, so on the bed the result does not depend on `dt_ode`. A light sphere that a downward current or a mixing kick has pressed onto the bed loses film for that step too. A sphere carried over a deeper column is above the bed again and falls on. With vertical mixing `A_z` a sphere that a kick has lifted off the bed is in the water.
- **At the bed (`bed_outcome: to_settled` or `to_retired`):** `to_settled` freezes it at `z_bot` as `SETTLED` (`BOTTOM_HIT`) with its biofilm state unchanged; `to_retired` terminates it as `RETIRED` (`BOTTOM_HIT`).

---

## 4. Numerical integration: `dt_ode`, the outer-step limit, and layer crossings

### 4.1 Exponential biofilm sub-steps (`dt_ode`)

Over one outer step of length `dt = |numerics.dt|`, the module cuts the biofilm ODE into `n_ode = max(1, ceil(dt / dt_ode))` equal sub-steps of length `h = dt / n_ode` (computed at preflight and passed to the kernel as an integral constant; `n_ode > 2**31` is refused). In each sub-step, `(r_tot, rho_tot, w)` and the collision rate `C` are evaluated at the start of the sub-step, and the linear growth-minus-loss term `lambda` is integrated exactly with an integrating-factor (exponential Euler) step:

```text
x = lambda * h
A_new = A * exp(min(x, 30)) + C * h * phi1(x),      phi1(x) = (exp(x) - 1) / x
```

`phi1(x)` is evaluated without cancellation (`1 + x/2` for `|x| < 1e-8`, `2 tanh(x/2) / ((1 - tanh(x/2)) x)` for `1e-8 <= |x| <= 0.5`, and `(exp(x) - 1) / x` above `0.5`, with `x` capped at `30`). After all `n_ode` sub-steps finish, `(bf_r_tot, bf_rho_tot, bf_w)` are recomputed from the final `A`, and `bf_w` is held constant across the vertical column step.

Because the linear term is integrated exactly, `A_new >= 0` for every positive `h` (unlike plain explicit Euler, which turns `A` negative for `h > 1 / loss`, about `2 d` at `20 °C`). Only the collision feedback `dC/dA` is explicit; its stability limit is `h < 2 / (kappa c)` with `kappa <= 8.2e-6 s-1` per `mmol C m-3` for the default biofilm parameters across the valid sphere radii, water temperatures from `-2` to `30 °C` and salinities from `0` to `42` (the largest value is in the warmest, freshest water; it grows to `9.3e-6` at `35 °C`; KELP does not limit the temperature itself) — about `6.7 h` at `10 mmol C m-3` and `1.3 h` at `50 mmol C m-3`. With `basis: nitrogen` a `mmol N` holds about nine times as many cells, so the limit per `mmol m-3` is about nine times shorter. The default `dt_ode = 3600 s` is therefore stable up to about `60 mmol C m-3` and keeps the sinking onset within about `2 min` of a high-resolution reference over a `27 d` onset.

**When to make `dt_ode` smaller:** reduce `dt_ode` (for example to `600 s` or `60 s`) in intense blooms exceeding several tens of `mmol C m-3` (especially for sub-micron spheres where Brownian collision feedback is strongest), or when exact sub-minute timing of the sinking onset matters.

### 4.2 Outer-step coupling limit (`numerics.dt`)

What normally limits accuracy is not `dt_ode`, but the outer step `numerics.dt`: the biofilm and `bf_w` are updated once per outer step at the step-start depth and held fixed while the particle moves vertically through the vertical column step. Raising vertical column sub-steps `N_sub` (for example via `numerics.diffusion.az_dt_sub_max`) does **not** re-sample the water column or re-evaluate the biofilm inside a step, so only a smaller `numerics.dt` reduces this splitting error.

In an idealised stratified column (`100 m` euphotic zone, `1 mmol C m-3` algae, `mu_A = 0.8 d-1`, LDPE), the relative error of the first dive's amplitude below the euphotic zone (`z_max - z_eu`) and duration below `z_eu` against a `60 s` reference is:

| Outer step `numerics.dt` | `r_pl = 1 mm` (amplitude / duration) | `r_pl = 0.1 mm` (amplitude / duration) | `r_pl = 10 um` (amplitude / duration) |
|---|---|---|---|
| `120 s` | `0.04 %` / `-0.26 %` | — | — |
| `600 s` | `5.73 %` / `1.30 %` | `0.91 %` / `0.44 %` | `0.16 %` / `0.12 %` |
| `3600 s` | `23.7 %` / `9.09 %` | `-1.25 %` / `-1.24 %` | `0.70 %` / `0.60 %` |

Preflight therefore emits a recorded `OuterGuard("biofilm-depth coupling", ...)` warning (never a refusal) when `|numerics.dt|` exceeds the limit for the configured sphere radius `r_pl` (and records the threshold in `biofouling_outer_step_limit_s`):

| Sphere radius `r_pl` | Longest outer step without warning |
|---|---|
| `r_pl > 1e-4 m` (`> 0.1 mm`) | `120 s` |
| `1e-5 m < r_pl <= 1e-4 m` (`10 um` to `0.1 mm`) | `600 s` |
| `r_pl <= 1e-5 m` (`<= 10 um`) | `3600 s` |

### 4.3 Layer-crossing counter and optional `guard.w_max`

On every step where a particle starts `ALIVE` with valid temperature and salinity, KELP checks whether `|bf_w| * |dt| > guard.layer_fraction * layer_dz` (strict inequality; `guard.layer_fraction` defaults to `0.5`, and `layer_dz` is the thickness of the model z-level layer holding the particle at step start). Each exceeding particle-step increments `bf_layer_cross_steps`.

Because `r_tot` and `bf_w` grow dynamically with the biofilm, `biofouling` has no built-in static speed bound. If you supply `guard.w_max` (m s⁻¹, positive), preflight emits an `OuterGuard("layer crossing", ...)` warning whenever `|dt| > guard.layer_fraction * dz_min / guard.w_max` and (when vertical `A_z` diffusion is enabled) a `"warn"` `SubstepGuard("layer crossing", ...)` against `dt_sub`. Without `guard.w_max`, `biofouling_guard_w_max` is recorded as `"none"` and only `bf_layer_cross_steps` monitors layer crossings.

**When `bf_layer_cross_steps` is large:** particles are crossing more than half a model layer (or multiple layers) on a single step-start sample of `T`, `S`, and biogeochemistry. **Shorten `numerics.dt`** until the count is small — increasing `N_sub` does not re-sample fields within a step and does not reduce `bf_layer_cross_steps`. What a step over several layers does to the result, and how to test it: [running.md](running.md), "Time step".

---

## 5. Forcing fields, units, and interval of the records

### 5.1 Which model variables to supply

Temperature and salinity always come from the run's primary dataset (`temp_var`, `salt_var`). Algae, primary production, and (when used) the growth denominator come either from the run's primary dataset (`algae_vars`, `npp_vars`, `npp_denom_vars`, each a list of **one** variable name) or from one auxiliary stream (`bgc_stream`, where a role in `data.aux_streams.<name>.variables` may name one variable or sum a list of variables in the same units).

Typical 3-D model variables (always verify variable names and units in your archive with `ncdump -h` or `kelp info`):

| Role | FESOM2–REcoM (Gürses et al. 2023) | NEMO–PISCES | Notes |
|---|---|---|---|
| Temperature, salinity | `temp`, `salt` (`nz1`, nodes) | model `thetao`/`toce`, `so`/`soce` | Must be 3-D on the run's primary dataset; set `data.ts_convention` (`eos80` vs `teos10`). |
| Ambient algae (diatoms) | `DiaC` (`mmol C m-3`) | `PHY2` (`mmol m-3`) | Default target for collision. |
| Small phytoplankton (optional) | `PhyC` (`mmol C m-3`) | `PHY` (`mmol m-3`) | Sum with diatoms on `bgc_stream` when modelling total phytoplankton. |
| 3-D primary production | `NPPd3D`, `NPPn3D` (`mmol C m-3 d-1`) | `PPPHYD`, `PPPHYN` (`molC/m3/s`); total `TPP` (`mol/m3/s`) | REcoM writes 3-D group NPP only when requested with `Diags`; 2-D column integrals (`NPPd`, `NPPn`) are refused. |

**Pairing production and denominator:** the numerator (`npp`) and denominator (`npp_denom`, defaulting to `algae`) must describe the same phytoplankton pool:

- *Diatom-specific growth (REcoM default):* `algae_vars: [DiaC]` and `npp_vars: [NPPd3D]` (or on PISCES, `PHY2` and `PPPHYD`).
- *Total phytoplankton (Lobelle et al. 2021):* on `bgc_stream`, `algae: [PhyC, DiaC]` and `npp: [NPPn3D, NPPd3D]`.
- *Diatom collision with total-phytoplankton growth rate (Fischer et al. 2022):* on `bgc_stream`, `algae: DiaC`, `npp: [NPPd3D, NPPn3D]`, and `npp_denom: [DiaC, PhyC]` with `npp_denom: true` in `modules.biofouling` (one variable in the stream may serve both `algae` and `npp_denom`).
- **Do not pair total production (`TPP` or `nppv`) with a single group (`PHY2` or `DiaC`) alone:** dividing total NPP by diatom biomass overstates `mu_A` by the total-to-diatom biomass ratio until `mu_max` hides the error. Either use group NPP or supply the matching total biomass in `npp_denom` / `npp_denom_vars`.

**Every field must have a vertical dimension.** Any 2-D or surface-only variable (such as column-integrated `NPPd`, a `level: top` stream role, or any `cf_latlon` stream role) is refused before any output and in `kelp info` (`<role> (<source>) has no vertical dimension; the module samples it at the particle's depth and does not spread a surface or column field over the water column; valid: a 3-D variable`). A stream list role mixing 2-D and 3-D members is refused by the stream grid check.

### 5.2 Accepted units and `data.ts_convention`

KELP never guesses unknown biogeochemical or temperature units. Factors convert algae and `npp_denom` to `mmol m-3` and `npp` to `mmol m-3 s-1`:

| Field | Recognised `units` attribute (no key needed) | Explicit override key and factor |
|---|---|---|
| `algae`, `npp_denom` | `mmol/m3`, `mmol m-3` (`1`); `mol/m3`, `mol m-3` (`1e3`) | `algae_units`: `mmol_m3` (`1`), `mol_m3` (`1e3`) |
| `npp` | `mmol/m3/s` (`1`); `mol/m3/s`, `molC/m3/s` (`1e3`) | `npp_units`: `mmol_m3_s` (`1`), `mol_m3_s` (`1e3`), `mmol_m3_d` (`1/86400`), `mol_m3_d` (`1e3/86400`), `mgC_m3_d` (`1/(12.011 * 86400)`, requires `basis: carbon`) |
| `temp_var` | Kelvin: `K`, `kelvin`, `Kelvin` (offset `273.15`); Celsius: `degC`, `deg_C`, `degree_C`, `degree_Celsius`, `degrees_Celsius`, `celsius`, `Celsius`, `C`, `grad C` (offset `0.0`) | None (missing or other `units` attribute is refused) |
| `salt_var` | Not checked | Interpreted via `data.ts_convention` (`eos80` practical salinity vs `teos10` Absolute Salinity) |

Rules on units:

- Per-day production rates (such as REcoM `mmol C m-3 d-1`) have no automatically recognised attribute spelling: set `npp_units: mmol_m3_d` explicitly.
- Without `algae_units`, `npp_denom` takes its factor from its own `units` attribute (so `algae` in `mmol m-3` and `npp_denom` in `mol m-3` each receive their own factor). When `algae_units` is set, it overrides the factor for both `algae` and `npp_denom`.
- For a list role on `bgc_stream` (e.g. `npp: [NPPd3D, NPPn3D]`), all members must share the same `units` attribute unless `data.aux_streams.<name>.variables.<role>.units` overrides it; disagreeing members are refused even when `algae_units` or `npp_units` is set (`data.aux_streams.<name>: the variables of role <role> carry different units ...`).
- `biofouling` declares `reads_ts_convention() = True`: set `data.ts_convention` (`eos80` default for FESOM2, FESOM 1.4, and NEMO `ln_eos80`; `teos10` for NEMO `ln_teos10`). Under `teos10`, `biofouling_ts_convention = "teos10"` is written to trajectory attributes and `data.ts_convention = "teos10"` enters the resume run record and statistics compatibility record, so changing it across legs or shards is refused.

### 5.3 Interval of the records (`max_bgc_interval_s`)

Every biogeochemical role (`algae`, and `npp` / `npp_denom` under `growth: npp`) is compared with `max_bgc_interval_s` (default `432000 s` = `5 days`, matching the 5-day means of Lobelle et al. 2021 and Fischer et al. 2022, with a `60 s` tolerance). Where records are further apart, `kelp info` and the run give a warning, and the run goes on with the fields interpolated linearly in time. Temperature and salinity have no such interval.

The interval is measured before any output and in `kelp info` for every realization on the **unshifted source timestamps** over the records the realization reads (before the midpoint shift of `data.time_averaging: mean` or `data.time_stamp`), whether the fields come from `bgc_stream` or from the run's primary dataset (`kelp.engine.primary_cadence`). With `time.on_exhausted: cycle`, a realization that wraps around the axis of the primary output also checks every interval and the cycle seam; on a stream the whole pass and its seam are checked ([aux_streams/repeating.md](aux_streams/repeating.md)). A single record has no interval and gives no warning.

Many archived biogeochemical runs (such as standard REcoM monthly output) write monthly means. Raising `max_bgc_interval_s` (for example to `2764800.0`, 32 days) silences the warning for them; whenever `max_bgc_interval_s` differs from `432000.0`, it is recorded in the output attribute `biofouling_max_bgc_interval_s`. Monthly forcing preserves the qualitative sinking–resurfacing cycle but smooths out individual bloom timing.

---

## 6. Configuration keys

All keys live under `modules.biofouling`. Unknown keys, booleans in numeric fields, and non-finite numbers (`NaN`, `inf`) are refused before any range check.

| Key | Units | Default | Valid range / values |
|---|---|---|---|
| `r_pl` | m | *(required)* | `[1e-7, 1e-3]` (clean sphere radius, one value per run) |
| `rho_pl` | `kg m-3` | *(required)* | `(0, 2000]` (clean polymer density) |
| `law` | — | `dietrich1982` | `dietrich1982`, `stokes`, `cheng2009` |
| `rho_bf` | `kg m-3` | `1388.0` | `(1000, 2000]` (biofilm density; Kooi et al. 2017: `1388`; Fischer et al. 2022: `1170`) |
| `v_a` | `m3` | `2.0e-16` | `(0, 1e-12]` (volume of one algal cell) |
| `a0` | `m-2` | `0.0` | `>= 0` (initial attached algal cells per unit plastic surface at release) |
| `m_a` | `d-1` | `0.39` | `>= 0` (algal grazing mortality rate; converted to `s-1`) |
| `r20` | `d-1` | `0.1` | `>= 0` (algal respiration rate at `20 °C`; converted to `s-1`) |
| `q10` | — | `2.0` | `> 0` (temperature scaling factor for respiration) |
| `gamma` | `s-1` | `2.0` | `>= 0` (advective shear rate in the encounter kernel) |
| `mu_max` | `d-1` | `1.85` | `>= 0` (maximum algal growth rate cap; converted to `s-1`) |
| `collision_eff` | — | `1.0` | `[0, 1]` (collision attachment efficiency `eps`) |
| `dt_ode` | s | `3600.0` | `(0, 86400]`, with `ceil(\|numerics.dt\| / dt_ode) <= 2**31` |
| `basis` | — | `carbon` | `carbon`, `nitrogen` |
| `growth` | — | `npp` | `npp`, `none` |
| `algae_vars` | — | *(required without `bgc_stream`)* | List of exactly one non-empty variable name on the primary dataset (multi-variable lists require `bgc_stream`; refused when present beside `bgc_stream`) |
| `npp_vars` | — | *(required with `growth: npp` without `bgc_stream`)* | List of one variable name on the primary dataset; refused when present beside `bgc_stream`; ignored when `growth: none` without `bgc_stream` |
| `npp_denom_vars` | — | `null` (uses `algae_vars`) | List of one variable name on the primary dataset; refused when present beside `bgc_stream`; ignored when `growth: none` without `bgc_stream` |
| `bgc_stream` | — | `null` | Name of a `data.aux_streams` entry (cannot be `"primary"`); stream provides roles `algae`, `npp` (`growth: npp`), and `npp_denom` (`npp_denom: true`) |
| `npp_denom` | — | `false` | Boolean (`true` valid only with `bgc_stream` and `growth: npp`; ignored with `growth: none`) |
| `algae_units` | — | `null` (from `units` attribute) | `mmol_m3`, `mol_m3` (applies to `algae` and `npp_denom`) |
| `npp_units` | — | `null` (from `units` attribute) | `mmol_m3_d`, `mmol_m3_s`, `mol_m3_s`, `mol_m3_d`, or (with `basis: carbon` only) `mgC_m3_d`; ignored with `growth: none` |
| `temp_var`, `salt_var` | — | `temp`, `salt` | Non-empty variable names in the primary dataset |
| `guard.w_max` | `m s-1` | `null` (no guard) | Finite `> 0` (optional bound for outer-step and `A_z` sub-step layer-crossing warnings) |
| `guard.layer_fraction` | — | `0.5` | `(0, 1]` (fraction of `layer_dz` defining `bf_layer_cross_steps` and layer guards) |
| `surface_outcome` | — | *(required)* | `clamp_alive` only |
| `bed_outcome` | — | *(required)* | `clamp_alive`, `to_settled`, `to_retired` |
| `max_bgc_interval_s` | s | `432000.0` | `> 0`; the run warns where BGC records are further apart (plus `60 s`, §5.3) |

Under `growth: none` without `bgc_stream`, `npp_vars`, `npp_denom_vars`, `npp_denom`, and `npp_units` are ignored and omitted from the canonical run record (and no `biofouling_npp_*` attributes are written). Beside `bgc_stream`, any presence of `algae_vars`, `npp_vars`, or `npp_denom_vars` (even set to `null`) is refused.

---

## 7. Invalid samples, per-particle outputs, and trajectory counters

### 7.1 What an invalid sample does

| Sample condition at step start | Effect on the particle for that step | Counter incremented |
|---|---|---|
| `temp` or `salt` non-finite, or `salt < 0` (`salt = 0` is valid) | `bf_a`, `bf_r_tot`, and `bf_rho_tot` stay unchanged; `bf_w = 0.0` (no fouling, no settling; ocean `w` and `A_z` still act) | `bf_invalid_ts_steps` (`bf_invalid_bgc_steps` and `bf_layer_cross_steps` do **not** increment) |
| Valid `T`/`S`, and `algae`, `npp`, or `npp_denom` non-finite | `A_A = 0` and `mu_A = 0`: biofilm decays by grazing and respiration only; `bf_w` is computed from the decayed biofilm | `bf_invalid_bgc_steps` |
| `algae < 0` or `npp < 0` (finite) | Clipped to `0` (`c = max(algae, 0)`, `mu_A >= 0`) | None |

Near the bed no sample is lost: below the mid-depth of a node's last wet layer the value of that layer holds, whatever the store has below the bed (`docs/field_sampling.md` §2, "The scalars a module reads") — for temperature and salinity as for `algae`, `npp` and `npp_denom`, from the run's own output or from `bgc_stream` (on a side-velocity C-grid mesh, the containing cell's lowest wet layer holds at the bed, `docs/cgrid_modules.md`). A wet layer without data stays missing and is counted.

### 7.2 Output variables and where to read counts

`biofouling` declares four record-scope `float64` properties (`to_write=True`, `restart=True`, written as `(trajectory, time)` variables wherever the recorded position is finite and `NaN` when `NOT_RELEASED` or past `EXPIRED`, written as `float32` under `numerics.output_float32: true`) and three 1-D `(trajectory,)` `int32` trajectory-scope counters (`to_write=True`, `restart=True`, unaffected by `numerics.output_float32: true`):

- **Record variables:** `bf_a` (`m-2`, initial `a0`), `bf_r_tot` (`m`, initial from `biofilm_geometry(a0, ...)` — equals `r_pl` when `a0 = 0`), `bf_rho_tot` (`kg m-3`, initial from `biofilm_geometry(a0, ...)` — equals `rho_pl` when `a0 = 0`), `bf_w` (`m s-1`, positive down, initial `0.0` at release and updated on the first `ALIVE` step before the vertical column step).
- **1-D trajectory counters:** `bf_invalid_ts_steps`, `bf_invalid_bgc_steps`, `bf_layer_cross_steps` (all initial `0`, units `"1"`). They are stored in the trajectory NetCDF or Zarr store alongside each trajectory, persisted in checkpoints (`restart_extra_*`), continued across `--stop-every` / `--resume` legs, and concatenated across particle shards by `utils/concat_trajectories.py`.
- **Run-log summary:** at the end of every leg, the run log prints one line with the 64-bit cumulative sums across particles so far:

```text
biofouling: <N> particle-steps with invalid temperature or salinity so far (no fouling, no settling), <M> with an invalid BGC sample so far (decay only), <K> with a layer crossing so far
```

Total per-particle state is `44` bytes (all carried in restarts; the module makes no random draws, so sharded, resumed, and multi-threaded runs match the uncut run bit for bit).

---

## 8. Supported setups, module combinations, and backward runs

- **3-D only, on z-levels or the layers of `roms`:** requires `mode.Fdrift3D: true` on `fesom2`, `fesom14`, `healpix` (`mesh.healpix_geometry: dual`), or a side-velocity C-grid mesh (`mesh.nemo_grid: cgrid`, `mesh.type: mitgcm`, `oceananigans`, `roms` or `lonlat_centre`, capability row `side_3d_biofouling`, with `roms` `side_terrain`, `docs/cgrid_modules.md`) with `euler`, `rk2`, or `rk4` and `numerics.temporal_reconstruction: linear`.
  - Refused in 2-D, on FESOM-C sigma meshes (capability rows `biofouling_2d` and `fesomc_sigma`), and on HEALPix `pixel` geometry: it is 2-D only, so a 2-D run is refused for that reason, and a 3-D configuration asking for it is refused because a once-per-step sample of the run's own output, or a `healpix` stream, needs the dual geometry.
  - Refused with `numerics.integrator: rk45` (row `rk45`) and `numerics.temporal_reconstruction: pchip` (because primary passive `temp`/`salt` sampling is not defined with PCHIP).
  - `time.on_exhausted: cycle` is allowed, with BGC fields from the primary dataset or from `bgc_stream`, which repeats with the ocean ([aux_streams/repeating.md](aux_streams/repeating.md)); the seam counts as an interval between records.
- **Incompatible modules:**
  - Refused with **`modules.oil`** (rule `oil_biofouling`, regardless of `oil.vertical`): an oil particle starts at the surface as a slick rather than a plastic sphere in the water column.
  - Refused with any other writer of `velocity.vertical` — **`modules.buoyancy`**, **`modules.dvm`**, and **`modules.regulated_sinking`** (rule `vertical_biofouling`): `biofouling` computes the complete vertical settling speed from the particle's biofilm, and adding a second vertical velocity would move particles inconsistently with that biofilm state.
  - Compatible with `modules.bgc_traits` (writes no vertical velocity) and with horizontal surface-drift modules (`windage`, `stokes`, subject to their own run scope).
- **Backward runs (`mode.time_dir < 0`) are refused** before any output and in `kelp info` (`BackwardPolicy.REFUSE`). Biofilm growth and decay integrate the forward history along the trajectory; for backward tracking of a particle with a fixed settling or rise speed, use `modules.buoyancy` with `clamp_alive` at both boundaries.

---

## 9. Global attributes and `kelp info`

Every trajectory store carries shard-invariant `biofouling_*` global attributes: `biofouling_law`, `biofouling_growth`, `biofouling_n_ode`, `biofouling_r_pl`, `biofouling_rho_pl`, `biofouling_rho_bf`, `biofouling_v_a`, `biofouling_a0`, `biofouling_m_a`, `biofouling_r20`, `biofouling_q10`, `biofouling_gamma`, `biofouling_mu_max`, `biofouling_collision_eff`, `biofouling_dt_ode`, `biofouling_basis`; either `biofouling_algae_var` (and with `growth: npp`, `biofouling_npp_var` and `biofouling_npp_denom_var`) or `biofouling_bgc_stream` (and with `growth: npp`, `biofouling_npp_denom` as `"on"` or `"off"`); `biofouling_algae_factor` (and with `growth: npp`, `biofouling_npp_factor` and `biofouling_npp_denom_factor`); `biofouling_temp_var`, `biofouling_salt_var`, `biofouling_temp_offset`, optional `biofouling_ts_convention = "teos10"` (under `teos10` only), `biofouling_outer_step_limit_s`, `biofouling_guard_w_max` (float in `m s-1` or `"none"`), `biofouling_guard_layer_fraction`, `biofouling_surface_outcome`, `biofouling_bed_outcome`, `biofouling_n_sub`, `biofouling_dt_sub_s`, `biofouling_dz_min_m`, and `biofouling_max_bgc_interval_s` whenever it differs from `432000.0`.

In `kelp info`, the `Modules:` block lists `output: bf_a, bf_r_tot, bf_rho_tot, bf_w`, `per trajectory: bf_invalid_ts_steps, bf_invalid_bgc_steps, bf_layer_cross_steps`, `backward: refuse`, and a preflight summary line:

```text
  modules.biofouling: law dietrich1982, growth npp, n_ode 1 (dt_ode 3600 s); outer step limit 120 s; guard w_max 0.05 m/s, layer_fraction 0.5; temp temp [C], salt salt (eos80); algae stream bgc role algae (factor 1.0), npp stream bgc role npp (factor 1.1574074074074073e-05), npp_denom stream bgc role npp_denom (factor 1.0)
```

---

## 10. References

- Amaral-Zettler, L. A., Zettler, E. R., Mincer, T. J., Klaassen, M. A., & Gallager, S. M. (2021). Biofouling impacts on polyethylene density and sinking in coastal waters: a macro/micro tipping point? *Water Research*, 201, 117289. https://doi.org/10.1016/j.watres.2021.117289
- Benner, I., & Passow, U. (2024). Why biofouling cannot contribute to the vertical transport of small microplastic. *Microplastics and Nanoplastics*, 4, 19. https://doi.org/10.1186/s43591-024-00098-2
- Bernard, O., & Rémond, B. (2012). Validation of a simple model accounting for light and temperature effect on microalgal growth. *Bioresource Technology*, 123, 520-527. https://doi.org/10.1016/j.biortech.2012.07.022
- Cheng, N.-S. (2009). Comparison of formulas for drag coefficient and settling velocity of spherical particles. *Powder Technology*, 189, 395-398. https://doi.org/10.1016/j.powtec.2008.07.006
- Dietrich, W. E. (1982). Settling velocity of natural particles. *Water Resources Research*, 18(6), 1615-1626. https://doi.org/10.1029/WR018i006p01615
- Fischer, R., Lobelle, D., Kooi, M., Koelmans, A., Onink, V., Laufkötter, C., Amaral-Zettler, L., Yool, A., & van Sebille, E. (2022). Modelling submerged biofouled microplastics and their vertical trajectories. *Biogeosciences*, 19, 2211-2234. https://doi.org/10.5194/bg-19-2211-2022
- Gürses, Ö., Oziel, L., Karakuş, O., Sidorenko, D., Völker, C., Ye, Y., Zeising, M., Butzin, M., & Hauck, J. (2023). Ocean biogeochemistry in the coupled ocean–sea ice–biogeochemistry model FESOM2.1–REcoM3. *Geoscientific Model Development*, 16, 4883-4936. https://doi.org/10.5194/gmd-16-4883-2023
- Kooi, M., van Nes, E. H., Scheffer, M., & Koelmans, A. A. (2017). Ups and downs in the ocean: effects of biofouling on vertical transport of microplastics. *Environmental Science & Technology*, 51, 7963-7971. https://doi.org/10.1021/acs.est.6b04702
- Kreczak, H., Willmott, A. J., & Baggaley, A. W. (2021). Subsurface dynamics of buoyant microplastics subject to algal biofouling. *Limnology and Oceanography*, 66, 3287-3299. https://doi.org/10.1002/lno.11879
- Lobelle, D., Kooi, M., Koelmans, A. A., Laufkötter, C., Jongedijk, C. E., Kehl, C., & van Sebille, E. (2021). Global modeled sinking characteristics of biofouled microplastic. *Journal of Geophysical Research: Oceans*, 126, e2020JC017098. https://doi.org/10.1029/2020JC017098
- Menden-Deuer, S., & Lessard, E. J. (2000). Carbon to volume relationships for dinoflagellates, diatoms, and other protist plankton. *Limnology and Oceanography*, 45(3), 569-579. https://doi.org/10.4319/lo.2000.45.3.0569
- Michels, J., Stippkugel, A., Lenz, M., Wirtz, K., & Engel, A. (2018). Rapid aggregation of biofilm-covered microplastics with marine biogenic particles. *Proceedings of the Royal Society B: Biological Sciences*, 285, 20181203. https://doi.org/10.1098/rspb.2018.1203
- Roquet, F., Madec, G., McDougall, T. J., & Barker, P. M. (2015). Accurate polynomial expressions for the density and specific volume of seawater using the TEOS-10 standard. *Ocean Modelling*, 90, 29-43. https://doi.org/10.1016/j.ocemod.2015.04.002
- Sharqawy, M. H., Lienhard, J. H., & Zubair, S. M. (2010). Thermophysical properties of seawater: a review of existing correlations and data. *Desalination and Water Treatment*, 16, 354-380. https://doi.org/10.5004/dwt.2010.1079
