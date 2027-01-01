# Buoyancy (`modules.buoyancy`)

> **Covers:** settling and rising particles in 3-D runs (`kelp.modules.buoyancy`, module id `32`) — fixed per-particle speeds (`w_sink`) and water-dependent settling laws (`law`) using seawater density and viscosity (`kelp.api.seawater`), how to choose a law for natural grains, spheres, fragments, fibres, and aggregates, size definitions and release checks, seed-column parameters, `data.ts_convention` and kelvin temperature inputs, invalid samples and trajectory counters, neutral-depth dynamics, backward tracking, refusals, output attributes, and `kelp info`.
> **Does not cover:** the full option-by-option key reference for fixed-speed `w_sink` and `reentrain` (see `configuration/module_buoyancy.md` §8.1), the vertical column step and `A_z` diffusion kick (see `vertical.md`, `diffusion.md`), or internal module-author and seawater-library contracts (see `dev/engine.md`).
> **Code:** `src/kelp/modules/buoyancy.py:Buoyancy`, `src/kelp/modules/buoyancy.py:SettlingLaw`, `src/kelp/modules/buoyancy.py:w_term`, `src/kelp/modules/buoyancy.py:settle_stokes`, `src/kelp/modules/buoyancy.py:settle_waldschlager2019_symmetric`, `src/kelp/api/seawater.py:state`, `src/kelp/api/seawater.py:temp_offset`, `src/kelp/api/seawater.py:ts_valid`, `src/kelp/api/seawater.py:w_stokes`, `src/kelp/api/seawater.py:w_cheng1997`, `src/kelp/api/seawater.py:w_cheng2009`, `src/kelp/api/seawater.py:w_zhiyao2008`, `src/kelp/api/seawater.py:w_dietrich1982`, `src/kelp/api/seawater.py:w_francalanci2021`, `src/kelp/api/seawater.py:w_maggi2013`, `src/kelp/api/seawater.py:w_waldschlager2019_symmetric`, `src/kelp/api/seawater.py:w_waldschlager2019_original` (authoritative implementation).
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

The `buoyancy` module (`kelp.modules.buoyancy`, built-in module id `32`, `version = "1"`) gives each particle a vertical settling or rise speed `w_sink` in `m s-1`, **positive down** (positive values sink, negative values rise). Inside the vertical column step (`vertical.md`), this speed adds to the ocean vertical velocity `w` and any vertical `A_z` diffusion kick as `time_dir * w_sink`, together with surface and bed boundary outcomes (`surface_outcome`, `bed_outcome`).

The module supports two mutually exclusive modes:

1. **Prescribed speed (`w_sink`):** each particle receives a fixed speed once at release (from a constant, a seed-file column, or a uniform, normal, or lognormal distribution), with optional surface-slick re-entrainment (`reentrain`). See `configuration/module_buoyancy.md` §8.1 for the full reference of `w_sink` and `reentrain`.
2. **Settling law (`law`):** `w_sink` is computed once at the start of every step for each `ALIVE` particle from the particle's size, shape, and density and from the in-situ seawater density and kinematic viscosity at the particle's step-start position and depth (or in a configured `fixed_water`), using one of nine published drag laws.

Setting both `w_sink` and `law` is refused; `reentrain` is refused together with `law`.

Sand, silt and mud that settle, rest on the bed and are lifted off it again (`resuspend`, with either mode): [sediment.md](sediment.md).

---

## 1. Quick-start configuration

Settling microplastic fibres driven by the run's own temperature and salinity, with the shortest axis (fibre diameter) provided per particle in column 7 of the seed file:

```yaml
mode:
  Fdrift3D: true
data:
  ncinput: ocean_output                    # u, v, w, temp, salt
  inicloud: fibres.txt                     # lon lat depth release_sec weight cluster c_axis (column 7)
modules:
  buoyancy:
    law: waldschlager2019_symmetric
    temp_var: temp                         # units attribute C, degC or K
    salt_var: salt
    particle:
      a: {source: constant, value: 2.0e-3}         # m, longest axis
      b: {source: constant, value: 1.0e-4}
      c: {source: seed_column, column: 7}          # m, per particle (columns 1-6 belong to the seed file)
      rho_p: {source: constant, value: 1380.0}     # kg m-3 (PET)
      is_fibre: {source: constant, value: 1}       # powers not needed: unused for fibres
    surface_outcome: clamp_alive
    bed_outcome: to_settled
```

---

## 2. How `w_sink` is evaluated during a step

In settling-law mode, `w_sink` is updated **once per step** at the start of the step (Stage 2, `update_state`), after delayed release and expiry and before horizontal and vertical integration:

- It runs only for particles whose step-start status is `ALIVE`. Particles that are `SURFACED`, `SETTLED`, `RETIRED`, or `BEACHED` keep their last `w_sink` value (for a `SURFACED` or `SETTLED` particle, the value at capture). With `resuspend` the law also runs for `SETTLED` grains, with the water at the bed, because a lifted grain falls with this speed for the rest of the step; without a usable sample such a grain keeps its last value.
- Temperature and salinity are sampled once at the particle's step-start position and time from the run's primary dataset (`temp_var`, `salt_var`) using the run's scalar interpolation and time bracket, or taken from `fixed_water`.
- In-situ water density `rho_w` and kinematic viscosity `nu` are computed at that temperature, salinity, and step-start depth `z`.
- The chosen law computes the signed velocity `w_sink` (m s⁻¹, **positive down**), which is stored in the `w_sink` property and held constant across all vertical column sub-steps of that outer step. `w_sink` is not re-evaluated inside the sub-steps.
- On each output record, `w_sink` is written as a `(trajectory, time)` variable (`float64`, or `float32` under `numerics.output_float32: true`) wherever the particle's recorded position is finite, holding the value computed for that step.

---

## 3. Choosing a settling law

Each particle is described by its three principal axes `a >= b >= c` (m) and its density `rho_p` (kg m⁻³). For a sphere, set `a = b = c = d`. From the axes, the module derives:

- **Equivalent spherical diameter:** `d_n = (a b c)^(1/3)` (m).
- **Corey shape factor:** `CSF = c / sqrt(a b)` (dimensionless, in `(0, 1]`; `1` for a sphere).
- **Relative excess density:** `delta = (rho_p - rho_w) / rho_w`. Positive `delta` sinks (`w_sink > 0`); negative `delta` rises (`w_sink < 0`); `delta = 0` gives `+0.0`.
- **Dimensionless diameter:** `d* = d (|delta| g / nu^2)^(1/3)` and `D* = d*^3`, with `g = 9.81 m s-2`.

Every law except `waldschlager2019_original` is evaluated from `|delta|` and given the sign of `delta`, so `w(-delta) = -w(delta)` bit for bit. This extends drag laws fitted to sinking particles to rising particles by symmetry (Nordam et al. 2023, Appendix B4).

### 3.1 Particle types and laws

| `law` | Best suited for | Size definition `d` | Small-`Re` limit / Stokes | Source and applicability |
|---|---|---|---|---|
| `stokes` | Small spheres in viscous flow | `d_n` | `1` | Stokes' law `delta g d_n^2 / (18 nu)`; valid for `Re <= 1` (Cheng 1997). |
| `cheng2009` | Smooth spheres across viscous to turbulent regimes | `d_n` | `1` | Cheng (2009), Eq. 2; valid for `Re < 2e5`. |
| `cheng1997` | Natural sand grains | `d_n` | `0.748` | Cheng (1997), Eq. 9; full Reynolds-number range for natural sand. |
| `zhiyao2008` | Natural sediment grains | `d_n` | `0.745` | Zhiyao et al. (2008), Eq. 11; valid for `Re < 2e5`. |
| `dietrich1982` | Natural mineral grains with known shape and roundness | `d_n` | `1` for a sphere (`CSF = 1`, `P = 6`) only | Dietrich (1982), Eqs. 8, 9, 16, 18, 19; `CSF > 0.2`, `0 <= powers <= 6`, `0.05 <= D* <= 5e9`. |
| `francalanci2021` | Microplastics of any shape (fragments, films, pellets, fibres) | `D_g = a CSF^0.34 (b/a)^0.5` | `18 / C_1` | Francalanci et al. (2021), Eqs. 16–21 (using Janke's shortest-axis shape factor `E = c / sqrt((a^2 + b^2 + c^2)/3)` after Dietrich 1982, p. 1620); fitted on 1.68–5.44 mm, 1040–1370 kg m⁻³. |
| `maggi2013` | Porous fractal aggregates (flocs, marine snow) and compact particles | `L = d_n` (aggregate) and `l_p` (primary particle) | `1` for a compact particle (`d_f = 3`, see right) | Maggi (2013), Eqs. 7, 9, 11, 13; `Re` from `10^-7` to `10^2`. Here `rho_p` is the density of the primary solid particles; porosity enters through `(d_n / l_p)^(d_f - 3)`. Reduces to Rubey's drag law, with the Stokes limit, for a compact grain: `delta_f = 3` with `gamma_f = 0` or with `l_p = d_n`. `l_p = d_n` alone is not enough (`delta_f = 2.4` gives about 1.9 times Stokes' speed at 0.1 mm). |
| `waldschlager2019_symmetric` | Microplastic fragments and fibres (recommended Waldschläger option) | `d_n` for non-fibres (`is_fibre = 0`); shortest axis `c` (fibre diameter) for fibres (`is_fibre = 1`) | `1.2` (`CSF = 1, P = 6`); fibres: no Stokes limit | Waldschläger and Schüttrumpf (2019), Eqs. 7–9, 12–14, applying the rising-particle drag laws (Eqs. 12 and 13) symmetrically in both directions (Nordam et al. 2023, Appendix B4). Solved implicitly with 6 Newton iterations on `sqrt(Re)`. |
| `waldschlager2019_original` | Microplastic fragments and fibres (reproducing the original published pairs) | Same as `waldschlager2019_symmetric` | Fibres and sinking non-fibres: no Stokes limit (see note below) | Waldschläger and Schüttrumpf (2019), Eqs. 10 and 11 when sinking, Eqs. 12 and 13 when rising. Not antisymmetric under sign reversal of `delta`. |

**Guidance on choosing between laws:**

- **Smooth spheres and idealised grains:** use `cheng2009` for general sizes (`Re < 2e5`), or `stokes` when particles stay strictly in the Stokes regime (`Re <= 1`).
- **Natural mineral grains and sand:** use `cheng1997` or `zhiyao2008` when only a nominal diameter is known, or `dietrich1982` when particle shape (`CSF`) and Powers roundness (`powers`, e.g. `2` for crushed grains, `3.5` for natural sand, `6` for round spheres) are available.
- **Microplastic fragments, films, and fibres:** use `francalanci2021` for a single explicit law spanning 1-D to 3-D shapes without a roundness parameter, or `waldschlager2019_symmetric` when separating fragments (`is_fibre = 0`, using `powers`) and fibres (`is_fibre = 1`, using the fibre diameter `c`). Use `waldschlager2019_original` only when specifically reproducing Waldschläger and Schüttrumpf (2019)'s published sinking equations: its sinking non-fibre formula (Eq. 10, `C_D = 3 / (CSF Re^(1/3))`) does not tend to Stokes' law at small sizes and overpredicts small-grain sinking speeds by one to two orders of magnitude (34–87 times Stokes at 20 µm; Nordam et al. 2023).
- **Flocs, detritus, and mineral or biological aggregates:** use `maggi2013` with the primary-particle size `l_p` (typical fitted averages in Maggi 2013: about `1e-6` m for mineral flocs to `4.5e-6` m for biological aggregates), primary-particle density `rho_p`, fractal dimension prefactor `delta_f` (about `2.4` to `2.9`, `3` for compact solids), and multifractality exponent `gamma_f` (about `-0.01`).

### 3.2 Parameters per law, release checks, and behaviour outside validity ranges

Every law reads the parameters listed below under `particle:`. Missing required parameters and extra parameters not belonging to the chosen law are refused at configuration load.

| `law` | Required `particle:` keys | Hard release checks (refused before output) | Behaviour outside regime bounds |
|---|---|---|---|
| `stokes`, `cheng1997`, `cheng2009`, `zhiyao2008` | `a`, `b`, `c`, `rho_p` | `a >= b >= c > 0`; `rho_p > 0` | `Re` bounds (`Re <= 1` for `stokes`, `Re < 2e5` for `cheng2009` and `zhiyao2008`) are not checked at run time; formulas evaluate smoothly. |
| `dietrich1982` | `a`, `b`, `c`, `rho_p`, `powers` | `a >= b >= c > 0`; `rho_p > 0`; `c/sqrt(a*b) > 0.2`; `0 <= powers <= 6` | Below `D* = 0.05`, the sphere term switches to Stokes (Eq. 8) while shape corrections `R_2` and `R_3` stay frozen at `D* = 0.05` (a 4.6 % jump at the switch, keeping `w` proportional to `delta` near neutral buoyancy). Above `D* = 5e9`, `log10(D*)` is clipped to `log10(5e9)`. |
| `francalanci2021` | `a`, `b`, `c`, `rho_p` | `a >= b >= c > 0`; `rho_p > 0` | Preflight emits a `UserWarning` when `c/sqrt(a*b) < 0.068` (Francalanci et al. 2021, p. 6 note that very flat particles below this threshold can be overpredicted by a factor of two); the run proceeds. |
| `maggi2013` | `a`, `b`, `c`, `rho_p`, `l_p`, `delta_f`, `gamma_f` | `a >= b >= c > 0`; `rho_p > 0`; `0 < l_p <= (a*b*c)^(1/3)`; `1 <= delta_f <= 3`; `-0.2 <= gamma_f <= 0`; `1 <= delta_f * ((a*b*c)^(1/3) / l_p)^gamma_f <= 3` | The upper bound on `l_p` and both bounds on the fractal dimension allow a `1e-12` relative floating-point round-off margin so a solid grain with `l_p = a = b = c` is accepted even when `cbrt(d^3) < d` in float64. The `Re` range (`10^-7` to `10^2`) is not checked at run time. |
| `waldschlager2019_symmetric`, `waldschlager2019_original` | `a`, `b`, `c`, `rho_p`, `is_fibre`, `powers` (`powers` optional when `is_fibre` is constant `1`) | `a >= b >= c > 0`; `rho_p > 0`; `is_fibre = 0 or 1`; `0 < powers <= 6 where is_fibre = 0` | `powers` is never used on fibre particles (`is_fibre = 1`), though if read from a seed column every entry must still be finite. Six fixed Newton steps converge to machine precision across `D*` from `1e-12` to `1e10`. |

**When checks run:** rules whose parameters are all `constant` are checked once during preflight (and in `kelp info`, even without a seed file). Rules involving at least one `seed_column` parameter are checked per particle once the seed file is read, reporting the count of failing particles, the first failing global particle id (including `data.particle_offset`), and its parameter values. Every value in a referenced seed column must be finite; non-finite values are refused before any rule runs.

---

## 4. Per-particle parameters and seed columns

Each parameter under `particle.<p>` takes one of two sources:

- `{source: constant, value: <number>}` — one finite real number for every particle, passed as a run constant (no per-particle storage).
- `{source: seed_column, column: <k>}` — a 1-based integer column index `k >= 7` of `data.inicloud` (columns 1–6 belong to the seed file: `lon lat depth release_sec weight cluster`; write `0` for unused columns 4–6). Values are tiled across pulses when `time.n_pulses > 1`.

Each seed-column parameter is stored in a `float64` per-particle property named `buoyancy_<p>` (`to_write=False`, so it is not written to trajectory output, and `restart=True`, so it is written to checkpoints as `restart_extra_buoyancy_<p>`). When a run is split with `--stop-every` and continued with `--resume`, preflight still reads and validates the seed columns on every leg, but particles already released take their parameter values from the restart file rather than from the seed columns, while delayed particles released during the resumed leg take their values from the seed columns. `utils/sort_seeds.py` and `utils/split_seeds.py` preserve columns 7 and beyond alongside each particle.

---

## 5. Seawater state, `data.ts_convention`, and temperature units

### 5.1 Density, pressure, and viscosity

Seawater density and viscosity are computed by `kelp.api.seawater.state`:

- **In-situ density:** `rho_w = 1 / v(SA, CT, p)` using the 75-term TEOS-10 specific-volume polynomial of Roquet et al. (2015), transcribed operation for operation from GSW-C 3.05.0-3 (the same polynomial used by `statistics.derived` for `sigma2_teos10`, bit-identical on one platform). Pressure follows the Boussinesq ocean-model convention `p [dbar] = z [m]` (`buoyancy_pressure = "p[dbar] = z[m]"`). The polynomial is evaluated outside its fitted oceanographic funnel without warning or clamping.
- **Incompressible particles:** `rho_p` is held constant with depth, whereas seawater density increases by about `4.1`–`4.7 kg m-3` per `1000 m` from compression alone. Near-neutral particles can therefore reverse sign and settle at a neutral depth even in a uniform-temperature, uniform-salinity column.
- **Kinematic viscosity:** dynamic viscosity `mu_sw` follows Sharqawy et al. (2010), Eqs. 22 and 23, evaluated at potential temperature `theta` (°C) and salinity `S = max(SA, 0) * 1e-3` (kg kg⁻¹), with `nu = mu_sw / rho_w`. Eqs. 22–23 are fitted for `0–180 °C` and `0–0.15 kg kg-1` at near-atmospheric pressure and are extrapolated smoothly below `0 °C` without clamping.

### 5.2 Temperature and salinity convention (`data.ts_convention`)

File metadata cannot reliably distinguish potential temperature / practical salinity from Conservative Temperature / Absolute Salinity. Set the top-level key `data.ts_convention` (`configuration/data.md` §5) from the ocean model run's namelist or documentation:

- **`eos80` (default):** `temp_var` holds potential temperature `theta` and `salt_var` holds practical salinity `SP` (FESOM2, FESOM 1.4, FESOM-C, FVCOM, ROMS, NEMO with `ln_eos80`, MITgcm with an EOS-80 equation of state, DestinE IFS-FESOM and ICON). Reference Salinity `SA = SP * (35.16504 / 35)` stands in for Absolute Salinity and Conservative Temperature is computed with `gsw_ct_from_pt`.
- **`teos10`:** `temp_var` holds Conservative Temperature `CT` and `salt_var` holds Absolute Salinity `SA` in g kg⁻¹ (NEMO with `ln_teos10`, MITgcm or Oceananigans run with TEOS-10). Potential temperature `theta` for Sharqawy's viscosity is recovered from `(SA, CT)` by two fixed-point iterations from `theta = CT` (maximum error `4.4e-3 K` over `-2.5` to `40 °C` and `0` to `42 g kg-1`, keeping viscosity within `2e-4` relative even in brackish water).

`data.ts_convention` applies to `fixed_water` as well (`fixed_water.temp` is in °C, interpreted as `theta` under `eos80` or `CT` under `teos10`, and `fixed_water.salt >= 0` as `SP` or `SA`).

**Records and resume:** omitting `data.ts_convention` and setting `eos80` explicitly produce identical runs, output attributes, resume run records, and statistics compatibility records. When `data.ts_convention: teos10` is set in a settling-law run, `buoyancy_ts_convention = "teos10"` is written to the trajectory attributes and `run.data.ts_convention = "teos10"` is recorded in both the resume run record (`kelp_run_record`) and the statistics compatibility record. Changing `data.ts_convention` between legs or shards of a settling-law run is therefore refused on `--resume` and in both `utils/concat_trajectories.py` and `utils/concat_statistics.py`. In prescribed-speed (`w_sink`) runs without `law` (and without `statistics.derived`), `data.ts_convention` is not read and changing it changes no trajectory, attribute, or record.

### 5.3 Temperature units and kelvin input

With `temp_var` and `salt_var`, preflight reads the `units` attribute of `temp_var` from the dataset and never guesses:

- **Kelvin spellings** (`K`, `kelvin`, `Kelvin`): `273.15` is subtracted from every sampled temperature before evaluating density and viscosity (`buoyancy_temp_offset = 273.15`).
- **Celsius spellings** (`degC`, `deg_C`, `degree_C`, `degrees_C`, `degree_Celsius`, `degrees_Celsius`, `celsius`, `Celsius`, `C`, `grad C`, `°C`): used as is (`buoyancy_temp_offset = 0.0`).
- **Missing or other `units` attribute:** refused before any output and in `kelp info` (`the temperature variable <temp_var> has no units attribute` or `has units '<u>'`).

A salinity whose `units` say kg/kg (values near 0.035) is refused; no other text is checked, since models write practical salinity as `psu`, `1`, `1e-3`, `g/kg` or without units. With `fixed_water`, `temp` is always in °C (`buoyancy_temp_offset = 0.0`).

---

## 6. Invalid samples, neutral-depth dynamics, and layer crossings

### 6.1 Invalid temperature or salinity samples

When reading `temp_var` and `salt_var`, a particle's step-start water sample is valid when both sampled values are finite and `salt >= 0` (`salt = 0` fresh water is valid). If either variable is non-finite (for example NaN in a dry or masked layer) or `salt < 0`:

- `w_sink` is set to **`0.0`** for that step (the particle does not sink or rise by buoyancy during that step — in still water with no vertical diffusion it stays at its depth; ocean vertical velocity `w` and any vertical diffusion still act normally);
- the particle's counter `buoyancy_invalid_ts_steps` increments by `1`;
- `buoyancy_layer_cross_steps` is **not** incremented on that step.

When temperature or salinity is stored at layer mid-depths, vertical linear interpolation combines both bracketing mid-depths (`(1 - alpha) * v_k + alpha * v_{k+1}`).

**Near the bed the last wet layer holds.** Below the mid-depth of a node's last wet layer the law works with the temperature and salinity of that layer, on every mesh, whatever the store holds below the bed (no data, a fill value or zero). A sinking particle therefore keeps its settling speed through the lower half of the bottom layer and reaches `bed_outcome`, and `buoyancy_invalid_ts_steps` does not count these steps. The last wet layer comes from the mesh (`docs/field_sampling.md` §2, "The scalars a module reads"). On a C-grid mesh (velocities on the cell sides, `docs/cgrid_modules.md`), the sample is the containing cell and layer, and the lowest wet layer holds at and below the cell floor. Temperature and salinity listed in `mode.sample_vars` keep the rule of the output there and can be missing in the same place.

**A wet layer without data stays missing.** If the mesh has water in a layer and the store holds no value there, every depth from the last valid layer midpoint downward (inclusive) to the next valid midpoint produces no valid sample — for example, in a 2000 m deep column of 10-m layers whose valid temperature ends at `300 m` (last valid midpoint at `295 m`, next midpoint at `305 m` missing), particles receive `w_sink = 0` and increment `buoyancy_invalid_ts_steps` from `295 m` downward.

**HEALPix and FESOM 1.4 stores** have no missing value below the first one of a column: their readers fill every sampled 3-D scalar downward (`docs/healpix.md`), below the last level with a value from the nearest level above. If the temperature or salinity of a HEALPix column ends above its last velocity level (the two can carry different masks near the bed), the law works with the water from just above, `w_sink` is not set to `0` and `buoyancy_invalid_ts_steps` does not count the step. Levels above the first value of a column stay missing.

**Where to read the counts:** both `buoyancy_invalid_ts_steps` and `buoyancy_layer_cross_steps` are 1-D `(trajectory,)` `int32` summary variables in the trajectory output file or Zarr store (unaffected by `numerics.output_float32: true`, persisted in checkpoints as `restart_extra_buoyancy_invalid_ts_steps` and `restart_extra_buoyancy_layer_cross_steps`, and concatenated across shards by `utils/concat_trajectories.py`). Across `--stop-every` / `--resume` legs, both counters continue accumulating from their checkpointed values rather than resetting, and at the end of every leg the run log prints one summary line showing the running total of the run so far, summed in 64-bit integers over the leg's particles:

```text
buoyancy: <N> particle-steps with an invalid temperature or salinity sample so far (w_sink 0), <M> particle-steps with |w_sink|*dt above <c_w> of the layer so far
```

With `fixed_water`, nothing is sampled from the dataset, so neither counter variable and no leg summary line are produced.

### 6.2 Neutral depth and the step limit `lambda * dt`

Near a neutral depth `z_n` where `rho_w(z_n) = rho_p`, a particle released above `z_n` sinks (`delta > 0`) and one released below `z_n` rises (`delta < 0`). Because `w_sink` is evaluated once per step at the step-start depth, depth evolution near `z_n` behaves as explicit Euler relaxation with rate `lambda = |dw_sink / dz|`. In the Stokes regime, `lambda = (drho_w / dz) g d^2 / (18 mu)`. The step is monotone for `lambda * dt <= 1`, oscillates while still converging for `1 < lambda * dt < 2`, keeps a constant amplitude at `lambda * dt = 2`, and overshoots further at every step beyond `2` (each step multiplies the offset by `1 - lambda * dt`): the oscillation then grows until the density profile, the surface or the bed limits it.

Indicative relaxation timescales `1 / lambda` for Stokes spheres at `mu = 1.5e-3 kg m-1 s-1`:

| Diameter `d` | `drho_w/dz = 0.0045 kg m-4` (deep, compression only) | `0.01 kg m-4` | `0.05 kg m-4` (strong pycnocline) |
|---|---|---|---|
| `0.1 mm` | `1.7e4 h` | `7.7e3 h` | `1.5e3 h` |
| `1 mm` | `170 h` | `77 h` | `15 h` |
| `3 mm` | `19 h` | `8.5 h` | `1.7 h` |
| `5 mm` | `6.8 h` | `3.1 h` | `0.61 h` |

Only near-neutral particles several millimetres across in a sharp pycnocline approach `lambda * dt = 1` at hourly steps. This limit is not checked at run time; shorten `numerics.dt` if large near-neutral particles are tracked through a strong pycnocline.

### 6.3 The layer-crossing counter

Because `w_sink` varies with the water column, static preflight layer-crossing guards are not emitted in settling-law mode. Instead, whenever a particle starts a step `ALIVE` with a valid water sample, KELP checks whether `|w_sink| * |dt| > guard.layer_fraction * layer_dz` (strict inequality; `guard.layer_fraction` defaults to `0.5`, and `layer_dz` is the thickness of the model layer holding the particle at step start; on sigma layers that of the moment). Each exceeding particle-step increments `buoyancy_layer_cross_steps`.

If `buoyancy_layer_cross_steps` is large in the trajectory store or leg summary, particles are crossing a large fraction of a model layer (or multiple layers) on a single step-start sample of temperature and salinity. **Shorten `numerics.dt`** so `|w_sink| * |dt| <= guard.layer_fraction * layer_dz` — increasing vertical sub-steps (`numerics.diffusion.az_dt_sub_max`) does not re-sample temperature and salinity within a step and therefore does not reduce this count. What a step over several layers does to the result, and how to test it: [running.md](running.md), "Time step".

---

## 7. Boundary outcomes, backward runs, and supported setups

- **Boundary outcomes:** `surface_outcome` (`clamp_alive` or `to_surfaced`; `to_surfaced` requires `z_levels[0] == 0`) and `bed_outcome` (`clamp_alive`, `to_settled`, or `to_retired`) behave as in prescribed-speed mode (`configuration/module_buoyancy.md` §8.1). On z-level meshes `bed_outcome` acts at the bed of the particle's cell, and steps of the bed act as walls during horizontal motion ([vertical/bounds.md](vertical/bounds.md) §4). Under an ice shelf a rising particle stays `ALIVE` on the base of the ice with either value (`vertical/ice_shelves.md` §6.5). For near-neutral particles, `clamp_alive` is recommended at both boundaries so a particle held at the surface can sink again if it enters lighter water. With a settling law a particle does not come back from `to_surfaced` or `to_retired`; from `to_settled` it does with `resuspend` ([sediment.md](sediment.md)).
- **Jumps of the depth on C-grids:** a grain that passes the side of a cell where the sea floor steps down can go deeper by much more than its sinking speed gives, 90 m in one record at a step of 72 m (`nemo/vertical_and_mixing.md` §4).
- **Where the particles settled:** a map with every landing counted once, and the split of each release into exported, settled and still in the water, are worked out in `statistics/per_particle.md` §6.21 ("Recipes: settled where, and the fate of each release").
- **`to_surfaced` with vertical diffusion:** a particle that reaches the surface stays there for good, and the mixing no longer acts on it. In nature a rise of 1 mm/s against `A_z` = 0.01 m2 s-1 gives a layer of `A_z / |w|` = 10 m; `clamp_alive` gives it (mean depth 9-11 m), `to_surfaced` puts every particle at `z = 0`. The run and `kelp info` say so in one line. For an exchange with the water below take `surface_outcome: clamp_alive`, or, with `w_sink`, `reentrain`; `to_surfaced` alone is right for what stays afloat, such as litter (`surface_drift/physics.md` §1.1).
- **Backward runs (`mode.time_dir < 0`):** allowed only when both `surface_outcome` and `bed_outcome` are `clamp_alive` (refused with any absorbing outcome). In a backward run, `update_state` still runs every step (it is not frozen), evaluating `w_sink` from the water at the step start (the later end of the step in physical time) and applying `time_dir * w_sink`. Near a neutral depth, because each step uses the water at its own start (and forward convergence removes information while backward tracking diverges from `z_n`), a forward-then-backward round trip does not return to the starting depth; in linear theory, `N` forward steps followed by `N` backward steps retain fraction `(1 - (lambda * dt)^2)^N` of the initial offset.
- **Where a sinking particle left the surface (backward runs):** a grain caught in a trap and followed backward rises to `z = 0` and then stays `alive` there, drifting on with the surface water to the end of the run. Its last position is therefore *not* its source. The source is the first record at `z = 0`:

  ```python
  import xarray as xr

  ds = xr.open_dataset("trap_backward.nc")
  at_surface = (ds.z <= 0.0) & (ds.status == 1)
  first = at_surface.argmax("time")                      # the first record at the surface
  reached = at_surface.any("time")                       # false: still below it at the end
  lon0 = ds.lon.isel(time=first).where(reached)
  lat0 = ds.lat.isel(time=first).where(reached)
  t0 = ds.time.isel(time=first).where(reached)
  ```

  Its precision is one output interval. To the step, and without a trajectory file, a statistics item gives one row per crossing of a depth just below the surface (`statistics/places.md` §5.5), with `particle`, `lon`, `lat` and the step `g`:

  ```yaml
  statistics:
    items:
      - {name: left_surface, type: horizon_crossings, depth: 0.5, by: [direction], log: true}
  ```

  `open_statistics("trap_backward_stats.zarr").rows("left_surface")` reads the rows; with vertical diffusion a particle may cross more than once, and the row with the smallest `g` is the one nearest to the trap.
- **Supported meshes and integrators:**
  - Settling laws require a **3-D run** (`mode.Fdrift3D: true` on FESOM2, FESOM 1.4, FESOM-C, FVCOM, HEALPix, NEMO C-grid with `mesh.nemo_grid: cgrid`, MITgcm, Oceananigans, MOM6, ICON-O, ROMS or `lonlat_centre`, `cgrid_modules.md`) with Euler, RK2, or RK4 (`rk45` is refused). On a C-grid mesh, prescribed-speed `w_sink` runs use capability row `side_3d_buoyancy` and settling-law runs use `side_3d_buoyancy_v3`; with `resuspend` either uses `side_3d_buoyancy_resuspend`; on ROMS all three use `side_terrain`.
  - With sampled `temp_var`/`salt_var`, `numerics.temporal_reconstruction: pchip` and `mesh.healpix_geometry: pixel` are also refused at config load (primary passive-scalar rules); with `fixed_water`, no primary scalar is sampled, so PCHIP is accepted, while `mesh.healpix_geometry: pixel` is still refused when loading the mesh because it is 2-D only.
  - On sigma meshes (`fesomc`, `fvcom`; capability row `buoyancy_v3_sigma`) the water is taken at the depth of the particle below the moving surface. Between two records each record is read at this depth in the column of its own surface, and the two values are blended in time. FESOM-C writes the unit `grad C`, Oceananigans `°C`, and FVCOM writes `degrees_C`; all three are accepted.
  - 2-D runs are refused, with sampled water or `fixed_water` alike (capability row `buoyancy_v3_2d`). The capability rows come before the check of the `layer_dz` that the sampled-water settling kernel reads.

---

## 8. Global attributes and `kelp info`

Every trajectory store of a settling-law run carries these shard-invariant global attributes (in order):

| Attribute | Value |
|---|---|
| `buoyancy_surface_outcome` | `clamp_alive` or `to_surfaced` |
| `buoyancy_bed_outcome` | `clamp_alive`, `to_settled`, or `to_retired` |
| `buoyancy_law` | Configured law name (one of the nine keys) |
| `buoyancy_variant` | `"symmetric"` or `"original"` (written only for `waldschlager2019_*`) |
| `buoyancy_particle_sources` | Comma-separated `<p>=constant <v>` or `<p>=seed column <k>` in the law's parameter order |
| `buoyancy_temp_offset` | `273.15` (kelvin input) or `0.0` (Celsius input or `fixed_water`) |
| `buoyancy_pressure` | `"p[dbar] = z[m]"` |
| `buoyancy_fixed_water` | 2-tuple of floats `(temp, salt)` (written only with `fixed_water`) |
| `buoyancy_ts_convention` | `"teos10"` (written only when `data.ts_convention: teos10`) |
| `buoyancy_n_sub` | Column sub-step count `N_sub` |
| `buoyancy_dt_sub_s` | Nominal column sub-step `|dt| / N_sub` (s) |
| `buoyancy_guard_layer_fraction` | Configured `guard.layer_fraction` |
| `buoyancy_dz_min_m` | Mesh-wide smallest full layer thickness `Δz_min` (m) |

`buoyancy_w_sink_source` and `buoyancy_w_sink_params` are written only in prescribed-speed (`w_sink`) runs, never with `law`.

In `kelp info` (and the run summary), the `Modules:` block lists `properties:` sorted alphabetically by name (any `buoyancy_<p>` seed-column properties, the two counters when sampling water, and `w_sink`), `output: w_sink`, `per trajectory: buoyancy_invalid_ts_steps, buoyancy_layer_cross_steps` (omitted with `fixed_water`), `capability: allowed (row default)`, and one preflight note line behind `modules.buoyancy:` — no `fields:` line appears because `temp_var` and `salt_var` are primary dataset scalars rather than auxiliary streams:

```text
  modules.buoyancy:  law: waldschlager2019_symmetric (6 Newton steps); water from temp [C], salt (eos80); particle: a constant 0.002 m, b constant 0.001 m, c seed column 7 m, rho_p constant 1380.0 kg m-3, is_fibre constant 1.0
```

With `fixed_water`, the water phrase reads `water fixed at temp <T> C, salt <S> (<convention>)`.

---

## 9. References

- Cheng, N.-S. (1997). Simplified settling velocity formula for sediment particle. *Journal of Hydraulic Engineering*, 123(2), 149-152. https://doi.org/10.1061/(ASCE)0733-9429(1997)123:2(149)
- Cheng, N.-S. (2009). Comparison of formulas for drag coefficient and settling velocity of spherical particles. *Powder Technology*, 189, 395-398. https://doi.org/10.1016/j.powtec.2008.07.006
- Dietrich, W. E. (1982). Settling velocity of natural particles. *Water Resources Research*, 18(6), 1615-1626. https://doi.org/10.1029/WR018i006p01615
- Francalanci, S., Paris, E., & Solari, L. (2021). On the prediction of settling velocity for plastic particles of different shapes. *Environmental Pollution*, 290, 118068. https://doi.org/10.1016/j.envpol.2021.118068
- Maggi, F. (2013). The settling velocity of mineral, biomineral, and biological particles and aggregates in water. *Journal of Geophysical Research: Oceans*, 118, 2118-2132. https://doi.org/10.1002/jgrc.20086
- McDougall, T. J., & Barker, P. M. (2011). *Getting started with TEOS-10 and the Gibbs Seawater (GSW) Oceanographic Toolbox*. SCOR/IAPSO WG127.
- Nordam, T., Kristiansen, R., Nepstad, R., van Sebille, E., & Booth, A. M. (2023). A comparison of Eulerian and Lagrangian methods for vertical particle transport in the water column. *Geoscientific Model Development*, 16, 5339-5363. https://doi.org/10.5194/gmd-16-5339-2023
- Roquet, F., Madec, G., McDougall, T. J., & Barker, P. M. (2015). Accurate polynomial expressions for the density and specific volume of seawater using the TEOS-10 standard. *Ocean Modelling*, 90, 29-43. https://doi.org/10.1016/j.ocemod.2015.04.002
- Sharqawy, M. H., Lienhard, J. H., & Zubair, S. M. (2010). Thermophysical properties of seawater: a review of existing correlations and data. *Desalination and Water Treatment*, 16, 354-380. https://doi.org/10.5004/dwt.2010.1079
- Waldschläger, K., & Schüttrumpf, H. (2019). Effects of particle properties on the settling and rise velocities of microplastics in freshwater under laboratory conditions. *Environmental Science & Technology*, 53, 1958-1966. https://doi.org/10.1021/acs.est.8b06794
- Zhiyao, S., Tingting, W., Fumin, X., & Ruijie, L. (2008). A simple formula for predicting settling velocity of sediment particles. *Water Science and Engineering*, 1(1), 37-43. https://doi.org/10.1016/S1674-2370(15)30017-X
