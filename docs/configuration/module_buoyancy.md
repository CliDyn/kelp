# Configuration: `modules.buoyancy`

> **Covers:** settling and rising particles, with a given speed or a settling law.
> **Index of the guide:** [configuration.md](../configuration.md); the sections keep their numbers over all its pages.

### 8.1 `modules.buoyancy` — settling and rising particles

`buoyancy` (`kelp.modules.buoyancy`, built-in module id `32`) gives each
particle its own vertical settling or rise speed `w_sink` (**m/s, positive
down**; negative values rise), applies surface and bed boundary outcomes
inside the vertical column step on top of the ocean vertical velocity `w` and
any vertical `A_z` diffusion kick, and optionally re-entrains surfaced
particles back into the water column (`reentrain`) and lifts settled ones off the bed
again (`resuspend`). The speed `w_sink` is
either prescribed once at release (`w_sink:`) or computed at the start of
every step from the particle's size, shape, and density and the local seawater
density and viscosity using one of nine published settling laws (`law:`; full
physics and guidance in [buoyancy.md](../buoyancy.md)). Runs without `law` keep their exact
behaviour, capabilities, drivers, attributes, and records.

- **Per-particle property and persistence.** `w_sink` is declared as a
  `float64` per-particle property (`units: "m s-1"`,
  `long_name: "settling velocity, positive down"`, `to_write=True` by default),
  evaluated once at release (at fresh start for initially released particles
  and on the activation step for delayed releases) and kept fixed for the
  remainder of the run. It is carried in `state.extras`, written to restarts as
  `restart_extra_w_sink` (in standalone restart files and in the trajectory
  store's restart block when checkpoints are written), and restored on resume.
  It is also written as the `(trajectory, time)` trajectory output variable
  `w_sink` (`float64`, or `float32` under `numerics.output_float32: true`;
  `units = "m s-1"`, `long_name = "settling velocity, positive down"`,
  `comment = "per-particle module property"`, `coordinates = "lat lon z"`, fill
  NaN; listed under `output:        w_sink` in `kelp info`). At each record
  `w_sink` holds the particle's value wherever the recorded position is finite
  (`ALIVE`, `SURFACED`, `SETTLED`, `RETIRED`, `BEACHED`, `OUTSIDE`, and
  `EXPIRED` at its final position record) and NaN where the position is NaN
  (`NOT_RELEASED`, and `EXPIRED` on later records; `io_and_time/output_details.md` §5.5). It
  is carried unchanged across shards merged by `utils/concat_trajectories.py`,
  trajectory thinning, multi-realization files, and resumed legs.
- **Keys, defaults, and valid values:**

| Key | Default | Valid values and meaning |
|---|---|---|
| `w_sink` | *(required unless `law`)* | Mapping with `source` and that source's parameters (all speeds in m/s, positive down). Mutually exclusive with `law`. |
| `w_sink.source` | *(required)* | One of `constant`, `seed_column`, `uniform`, `normal`, `lognormal`. |
| `w_sink.value` | *(for `constant`)* | Finite real number (m/s, positive down). Every particle gets this speed. |
| `w_sink.column` | *(for `seed_column`)* | Integer `>= 7` (1-based column of `data.inicloud`; columns 1–6 are the seed file's own; tiled across pulses when `time.n_pulses > 1`). |
| `w_sink.low`, `w_sink.high` | *(for `uniform`)* | Finite real numbers with `high >= low`. Draws `low + (high - low) · u`, `u ∈ [0, 1)`. |
| `w_sink.mean`, `w_sink.sd` | *(for `normal`)* | Finite real numbers with `sd >= 0`. Draws `mean + sd · ξ`, `ξ ~ N(0, 1)`. |
| `w_sink.median`, `w_sink.sigma_ln` | *(for `lognormal`)* | Finite real numbers with `sigma_ln >= 0`. Draws `median · exp(sigma_ln · ξ)`, keeping the sign of `median` (a negative `median` yields rising particles). |
| `surface_outcome` | *(required)* | `clamp_alive` or `to_surfaced`. Under an ice shelf always `clamp_alive`, on the base of the ice ([ice_shelves.md](../vertical/ice_shelves.md) §6.5). |
| `bed_outcome` | *(required)* | `clamp_alive`, `to_settled`, or `to_retired`. |
| `reentrain` | `null` | Optional mapping with `tau` and `depth` (`reentrain: null` means off, equal to omitting the key). Requires `surface_outcome: to_surfaced`; refused in backward runs. |
| `reentrain.tau` | *(for `reentrain`)* | Finite real number `> 0` (s; booleans refused). Mean re-entrainment timescale `τ`. |
| `reentrain.depth` | *(for `reentrain`)* | Two-element list or tuple `[d1, d2]` of finite real numbers (m below the surface, positive down; booleans refused) with `0 <= d1 < d2`. |
| `resuspend` | `null` | Optional mapping with `critical_stress`, `rate`, `height` and `drag_coefficient` or `roughness` (`resuspend: null` means off, equal to omitting the key). Requires `bed_outcome: to_settled`; runs with `w_sink` and with `law`; refused backward and in 2-D. |
| `resuspend.critical_stress` | *(for `resuspend`)* | Finite real number `> 0` (N m⁻²), or `{source: seed_column, column: <int >= 7>}` for one value per particle. No grain leaves the bed below this stress. |
| `resuspend.rate` | *(for `resuspend`)* | Finite real number `> 0` (s⁻¹): the rate at which grains leave the bed at twice the critical stress. A grain at rest leaves within the time `t` with the chance `1 - exp(-rate · t)`. |
| `resuspend.height` | *(for `resuspend`)* | Finite real number `> 0` (m): a lifted grain starts at a height drawn evenly in `[0, height]` above the bed. |
| `resuspend.drag_coefficient` | `0.0025`; no default on layers that follow the bottom (`fesomc`, `fvcom`, `roms`) | Finite real number `> 0`: `C_d` of the stress `rho · C_d · (u² + v²)` with `rho` = 1025 kg m⁻³. |
| `resuspend.roughness` | *(`fesomc`, `fvcom` and `roms` only)* | Finite real number `> 0` (m), in place of `drag_coefficient`: the roughness length `z0` of the bed. The stress is `rho · (0.4 · U / ln(1 + z_b/z0))²` with `z_b` half the thickness of the lowest layer at the particle. One of the two keys has to be given there. On `roms` the lowest layer is that of the cell, at the end of the step. |
| `guard.layer_fraction` | `0.5` | Finite real number `c_w` in `(0, 1]` used in the layer-crossing guards `c_w · Δz_min / max|w_sink|`. |
| `seed` | `null` | Optional integer in `[0, 2⁶⁴)` (`bool` refused). When unset, omitted from the canonical configuration and falls back to `numerics.diffusion.seed` (default `0`). |

  Draws for `uniform`, `normal`, and `lognormal` use the counter-based stream
  `init_draw` (stream `0`, module id `32`) keyed by
  `(seed, real_id, pid, max(release_g, 0))`, so sharded runs and restarts draw
  identical values per particle. With `reentrain`, each step draws its two
  uniforms from one call on the counter-based stream `entrain` (stream `1`,
  module id `32`, component code `65568`) keyed by `(seed, real_id, pid, g)`
  (global step `g`), so splitting particles into shards, cutting and resuming a
  run, and changing the number of threads reproduce the same result bit for bit;
  `reentrain` adds no preflight draws and no per-particle state.
  Preflight (the warnings, the guard lines and the refusal of draws that are not
  finite) evaluates the `w_sink` draws of realization 0, which stands for the
  run; with `time.num_runs > 1` each later realization draws its own values from
  the same distribution, and these are not checked separately.

- **Boundary outcomes, statuses, and reasons:**

| Outcome | Boundary | Particle status | `failure_reason` | Behaviour |
|---|---|---|---|---|
| `clamp_alive` | surface or bed | `ALIVE` (`1`) | `NONE` (`0`) | Held at `z_top` or `z_bot` and remains active in the water column. |
| `to_surfaced` | surface only | `SURFACED` (`6`) | `SURFACE_HIT` (`3`) | Placed at `z = 0`; drifts horizontally at the sea surface, wraps across periodic domains, samples scalars, remains eligible for coastal beaching and `time.max_age_days` expiry, and keeps `vel_u`/`vel_v` with `vel_w` masked to NaN. |
| `to_settled` | bed only | `SETTLED` (`7`) | `BOTTOM_HIT` (`4`) | Placed at `z_bot` and stays immobile, unless `resuspend` lifts it again (on sigma meshes (`fesomc`, `fvcom`) its depth follows the end-of-step bed `max(max(H, Dmin) - z0b_min, 0)` every step). |
| `to_retired` | bed only | `RETIRED` (`8`) | `BOTTOM_HIT` (`4`) | Placed at `z_bot` and stays terminal (never moves again). |

  Boundary crossings in the column step are strict (`z_next < z_top` or
  `z_next > z_bot`), so a particle sitting on a boundary with `w_sink = 0` does
  not trigger an absorbing outcome. Whenever either outcome is not
  `clamp_alive`, failure reasons are tracked automatically (even if
  `mode.track_failure_reason` is `false`), and the trajectory store's `status`
  flag attributes include the declared module statuses.

- **Surface-slick re-entrainment (`reentrain`):**
  - Requires `surface_outcome: to_surfaced` and a forward run; `reentrain: null`
    turns re-entrainment off and produces a run identical to omitting the key.
  - Runs in the `post_step` hook, after the periodic fold and the beaching hook
    and before the status resolver, proposing `ALIVE` (`1`) with reason `NONE`
    (`0`).
  - *Positive ownership and minimum residence:* only a particle that was
    `SURFACED` (`6`) with reason `SURFACE_HIT` (`3`) at the **start** of the
    step (after release and expiry) is eligible (`SURFACED` with any other
    reason belongs to another process and is left alone). A particle that
    surfaces during the current step stays `SURFACED` for at least the rest of
    that step; a particle that beaches (`BEACHED`) in the same step stays
    `BEACHED`; and a particle that expired (`EXPIRED`) at the step start is not
    re-entrained.
  - *Probability and residence bias:* each eligible particle re-enters with
    probability `p = 1 - exp(-|dt| / tau)`. Because a newly surfaced particle
    stays at the surface for at least one step end before its first trial, the
    mean residence is `1/p ≈ tau/|dt| + 1/2` step ends per surfacing, with a
    fractional residence bias of `(1/2 + θ̄) · |dt| / tau` (where `θ̄ ∈ [0, 1]`
    is the mean fraction of the surfacing step remaining after surface contact).
    Keep `|dt|` much smaller than `tau` (`|dt| ≪ tau`) so this bias stays small;
    preflight emits no warning for large `|dt| / tau`.
  - *Re-entry depth and column clipping:* when a particle re-enters, its depth
    is drawn uniformly in `[d1', d2']` with `d1' = clip(d1, z_top, z_bot)` and
    `d2' = clip(d2, d1', z_bot)` on the column at the particle's end-of-step
    (post-wrap) position (`z_top = mesh.z_levels[0]` and
    `z_bot = max(mesh.depth[nearest_node], z_top)` on z-level meshes;
    `z_top = 0` and `z_bot = max(max(H_p, Dmin) - z0b_min, 0)` from the step's
    end surface on sigma meshes (`fesomc`, `fvcom`)). In a column shallower than `d1`,
    `d1' = d2' = z_bot` and the particle re-enters at the bed.
  - *Velocity masks, statistics, and resume:* on a re-entrainment record
    (`SURFACED → ALIVE`), `vel_u` and `vel_v` are finite and `vel_w` is NaN,
    with `failure_reason = 0` (`NONE`). In `statistics:`, `failures` counts
    `surfaced_to_alive`, `budget` counts post-hook statuses, `counts` and
    `snapshots` count re-entered particles as `alive`, `end_record` leaves
    `ALIVE ↔ SURFACED` transitions alone (neither an end nor a resuspension),
    and in `sums` plain quantities count every step ending `ALIVE` (including a
    `SURFACED → ALIVE` re-entrainment step at its re-entry position, as for a
    `BEACHED → ALIVE` resuspension), `delta_<name>` quantities count only
    `ALIVE → ALIVE` steps (never the re-entrainment step), and a step ending
    `SURFACED` is never summed (`src/kelp/statistics/sums.py:Sums.update`).
    `reentrain` enters the canonical configuration and run record, so
    `kelp run --resume` refuses a resumed job whose `tau` or `depth` changed.

- **Lift off the bed (`resuspend`)** (which values to choose, and how to read the result: [sediment.md](../sediment.md)):

```yaml
modules:
  buoyancy:
    w_sink: {source: constant, value: 2.0e-3}
    surface_outcome: clamp_alive
    bed_outcome: to_settled
    resuspend:
      critical_stress: 0.12        # N/m2; or {source: seed_column, column: 8}
      rate: 1.0e-3                 # 1/s, at twice the critical stress
      height: 1.0                  # m
      drag_coefficient: 0.0025
```

  - *Which grains:* those that were `SETTLED` (`7`) with reason `BOTTOM_HIT` (`4`) at the start of the step. A grain
    is therefore never lifted in the step in which it settles.
  - *Stress:* `tau = 1025 · drag_coefficient · (u² + v²)` with the velocity of the lowest wet layer (also where the
    bed cuts that layer) at the place of the grain and at the start of the step.
  - *Stress on layers that follow the bottom (`fesomc`, `fvcom`, `roms`):* with `roughness`, `tau = 1025 · (0.4 · U / ln(1 + z_b/roughness))²`
    (Soulsby 1997), with lowest-layer speed `U` at step start. On sigma meshes,
    `z_b = 0.5 · Δp_bed · H` (`H = max(depth + eta, Dmin)` at step end; `Δp_bed` is the lowest layer's share at the grain, blended in the triangle where levels vary by node); grains rest at `H - z0b_min`, and where `H = Dmin` no
    grain is lifted, with `drag_coefficient` too. On `roms`, `z_b` is half the cell's lowest wet layer at step end. `kelp info` prints the threshold at the median wet depth
    (`roms`: median cell; `fvcom` per-node levels: median node, with the mesh range) and warns if `z_b > 5 m`.
  - *Probability:* `P = 1 - exp(-|dt| · r)` with `r = rate · max(tau / critical_stress - 1, 0)`, the excess stress of
    Partheniades (1965, J. Hydraul. Div. ASCE 91, 105–139), read as the chance that one grain leaves the bed. Below
    the critical stress nothing moves. Under a steady stress the share of grains that has not left the bed even once
    after a given time does not depend on `dt`. The share recorded at rest does: it also holds the grains that fell
    back within a step or later.
  - *Return:* the grain leaves the bed at the time `-ln(1 - u1)/r` before the end of the step (`u1 < P`), at
    `max(z_bot - height · u2, z_top)`, `u1` and `u2` uniform in `[0, 1)`, and falls with `w_sink` until the end of the
    step (with `law` the speed in the water at the bed at the start of this step, see below). If it is still above the bed then, it becomes `ALIVE` (`1`) with reason `NONE` (`0`) at this depth; else it
    stays at rest and is not counted. In a strong current a grain leaves the bed several times in one step: the time is
    that of the last lift. A grain drifts in whole steps, and this keeps the mean time in the water right
    where a flight is shorter than a step and a rest is many steps long. Where rests are short the time in the water
    comes out too short, because a grain is never lifted in the step in which it settles ([sediment.md](../sediment.md) §6). In this record `vel_u`, `vel_v` and `vel_w` are NaN: the grain moves from the next step on.
  - *Draws:* two uniforms from one call on the stream `resuspend` (stream `2`), keyed as those of `reentrain`: shards,
    resumed runs and any number of threads give the same bytes.
  - *Output:* `buoyancy_n_lifts` (`int32`, one value per particle: how often it was lifted, kept in the restart); the log gives
    the sum and the number of particles never lifted.
  - *Warnings:* no vertical mixing (`az_enabled: false`); grains that fall further in one step than half of `height`
    (not with `law`), with a step that is short enough; at the end of the run, with `law` too, when more than 30 % of the
    lifts came in the first step at rest, with the largest error this makes in the time in the water; a `roughness` above 0.03 m (millimetres?); a `var_az` too
    weak to hold the grains in the water; on a sigma mesh `w_interp` other than `barycentric`.
  - *Age:* with `time.max_age_days` a grain at rest expires at its age as one in the water does (`failure_reason`
    then 0). Without `resuspend` a settled particle stays `SETTLED`.
  - *Statistics:* `failures` has the transition `settled_to_alive` and, with a maximum age, `settled_to_expired`;
    `budget`, `counts` and `snapshots` count the status of the moment; `end_record` clears the end of a lifted grain
    and counts it in `resuspensions`.
  - *Threshold as a speed:* `kelp info` and the start of a run print `sqrt(critical_stress / (1025 ·
    drag_coefficient))` in cm/s, a range for a seed column. It holds for the current alone; waves lift in slower water too.
  - *With `law`:* the law is evaluated at the start of every step for the grains at rest too, with the temperature and
    the salinity at the bed (or `fixed_water`), so `w_sink` follows the water while a grain rests. Without a usable
    sample a grain at rest keeps the speed it had. The counters `buoyancy_invalid_ts_steps` and
    `buoyancy_layer_cross_steps` count only the steps begun in the water.
  - *The lowest layer must be read:* on a z-level mesh a run is refused when a wet column goes on below the layers it
    reads (`mode.max_levels`, or an extract that was cut in depth), because the current at the bed is then not known. A
    cut below the deepest bed is accepted.
  - *Warnings (the run goes on):* records of the velocity more than 3 h apart (peaks of the stress are lost).
  - *Waves (`waves`, optional; `null` or left out: the current alone, as above):* see the next point.
  - *Critical stress of clean silt and sand:* `kelp.modules.buoyancy.critical_stress_soulsby_whitehouse1997(diameter,
    density)` (Soulsby and Whitehouse 1997, Proc. Pacific Coasts and Ports '97, 149–154). For quartz (2650 kg m⁻³)
    of 16, 63, 200 and 500 µm it gives about 0.055, 0.12, 0.18 and 0.26 N m⁻². Mud that sticks together resists more.

- **Waves in the lift off the bed (`resuspend.waves`):** the stress `tau` is that of waves and current together; the
  critical stress, the rate and the height keep their meaning.

```yaml
data:
  aux_streams:
    waves:
      reader: cf_latlon
      path: path/to/waves_*.nc
      variables: {hs: VHM0, tm02: VTM02}
      time_averaging: instant
modules:
  buoyancy:
    w_sink: {source: constant, value: 2.0e-2}
    surface_outcome: clamp_alive
    bed_outcome: to_settled
    resuspend:
      critical_stress: 0.176
      rate: 1.0e-3
      height: 1.0
      waves:
        stream: waves
        period_kind: tm02          # tm02 (default) | tp
        grain_diameter: 2.0e-4     # m; or {source: seed_column, column: 9}
```

| Key | Default | Valid values and meaning |
|---|---|---|
| `stream` | *(required)* | The name of a `data.aux_streams` entry with the roles `hs` (significant wave height, m) and the period role (s). |
| `period_kind` | `tm02` | The role of the period: `tm02` (zero-crossing period) or `tp` (peak period, divided by 1.28). |
| `grain_diameter` | *(required)* | The diameter of the grains that make the bed rough, m, `> 0`; or a seed column, one value per particle. |

  - *Stress of the waves:* with the depth `h` of the water at the grain, the depth of the bed at the end of the step (on a
    mesh with velocities on the nodes or the elements that of the nearest node, on a C-grid that of its cell; it goes
    up and down with the tide only where the layers move, [../nemo/moving_layers.md](../nemo/moving_layers.md); on a sigma
    mesh the whole depth of the water, `max(depth + eta, Dmin)`), `H = min(hs, 0.6 h)` (breaking waves) and the zero-crossing period `T_z`:
    `U_rms = H/4 · sqrt(g/h) · exp(-((3.65/T_z) · sqrt(h/g))^2.1)` (Soulsby 2006), `U_w = sqrt(2) · U_rms`,
    `A = U_w · 1.28 T_z / (2π)`, `Re = U_w A/nu`, `nu = 1.36e-6` m² s⁻¹,
    `f_w = min(max(1.39 (A/z0)^-0.52, 0.0521 Re^-0.187, 2 Re^-0.5), 0.3)` with `z0 = grain_diameter/12`: a rough bed, a
    smooth bed, laminar flow (Soulsby 1997; Soulsby and Clarke 2005), `tau_w = 0.5 · 1025 · f_w · U_w²`.
  - *Waves and current:* with the stress `tau_c` of the current as above,
    `tau = tau_c · (1 + 1.2 (tau_w/(tau_c + tau_w))^3.2) + tau_w` (Soulsby 1995). This is the largest stress for waves
    along the current. The angle between them is not read; for waves across the current the value is too large by a
    factor of at most `sqrt(2)`.
  - *Size:* waves of 1 m and 4 s over sand of 0.2 mm give about 0.50, 0.20 and 0.06 N m⁻² at 5, 10 and 20 m.
  - *Missing waves:* the height and the period are sampled at the start of the step. Where one of them has no value, or
    the period is 0, the current acts alone; `buoyancy_n_no_waves` (`int32`, one value per particle, kept in the
    restart) counts the steps that a grain began at rest like that. `hs` = 0 with a valid period is a calm sea and is
    not counted.
  - *Draws:* those of `resuspend`; with `hs` = 0 everywhere the particles go as in the run without `waves`.
  - *`kelp info`* and the start of a run print the stream, the period and the depth below which a wave of 1 m and 5 s
    (a period of the configured kind) alone lifts no grain; with seed columns the range over all grains.
  - *Warning:* records of the waves more than 3 h apart. Under `time.on_exhausted: cycle` the waves repeat with the
    ocean ([../aux_streams/repeating.md](../aux_streams/repeating.md)).
  - *Not included:* the mixing of the water by waves, and their drift (module `stokes`).
  - *References:* Soulsby (1995), Bed shear-stresses due to combined waves and currents, in: Advances in Coastal
    Morphodynamics, Delft Hydraulics; Soulsby (1997), Dynamics of Marine Sands, Thomas Telford, London; Soulsby (2006),
    Simplified calculation of wave orbital velocities, Report TR 155, HR Wallingford.

- **Settling-law keys (`law` mode; see [buoyancy.md](../buoyancy.md) for equations, validity ranges, and worked example):**

| Key | Default | Valid values and meaning |
|---|---|---|
| `law` | `null` | One of `stokes`, `cheng1997`, `cheng2009`, `zhiyao2008`, `dietrich1982`, `francalanci2021`, `maggi2013`, `waldschlager2019_symmetric`, `waldschlager2019_original`. Mutually exclusive with `w_sink` and `reentrain`. |
| `temp_var`, `salt_var` | *(required with `law` unless `fixed_water`)* | Non-empty names of temperature and salinity variables in the run's primary dataset, sampled once per step at the step start for `ALIVE` particles. `temp_var` must carry a kelvin (`K`, `kelvin`, `Kelvin`, offset `273.15`) or Celsius (`degC`, `deg_C`, `degree_C`, `degrees_C`, `degree_Celsius`, `degrees_Celsius`, `celsius`, `Celsius`, `C`, `grad C`, `°C`, offset `0.0`) `units` attribute; a salinity in kg/kg is refused. Interpreted by `data.ts_convention` (`eos80` or `teos10`). Mutually exclusive with `fixed_water`. |
| `fixed_water` | `null` | `{temp: <°C>, salt: <number>}` with finite real `temp` and finite `salt >= 0`, evaluated with `data.ts_convention` and depth `p [dbar] = z [m]` instead of sampling primary fields. Mutually exclusive with `temp_var`/`salt_var`. |
| `particle.<p>` | *(per law, required with `law`)* | `{source: constant, value: <float>}` or `{source: seed_column, column: <int >= 7>}`. Every law requires `a`, `b`, `c` (m, `a >= b >= c > 0`; a sphere is `a = b = c`) and `rho_p` (`kg m-3`, `> 0`); `dietrich1982` adds `powers` (`0 <= powers <= 6`, with `CSF = c/sqrt(a*b) > 0.2`); `maggi2013` adds `l_p` (`0 < l_p <= (a*b*c)^(1/3)`), `delta_f` (`1 <= delta_f <= 3`), `gamma_f` (`-0.2 <= gamma_f <= 0`), and checks `1 <= delta_f * ((a*b*c)^(1/3)/l_p)^gamma_f <= 3` (with `1e-12` relative round-off allowance on the `l_p` upper bound and fractal dimension bounds); `waldschlager2019_*` adds `is_fibre` (`0` or `1`) and `powers` (`0 < powers <= 6` where `is_fibre = 0`; optional when `is_fibre` is constant `1`). `francalanci2021` warns at preflight when `CSF < 0.068`. |

  With `law` and sampled water (`temp_var`/`salt_var`), two 1-D `(trajectory,)` `int32` counters are declared (`buoyancy_invalid_ts_steps` and `buoyancy_layer_cross_steps`, persisted in restarts, continuing across resumed legs, concatenated by `utils/concat_trajectories.py`, and totalled per leg in the run log as the running total so far); neither counter is declared with `fixed_water`. No static preflight guard limits the step in settling-law mode: `buoyancy_layer_cross_steps` reports the steps where `|w_sink| * |dt| > guard.layer_fraction * layer_dz`. Seed-column parameters are stored as `float64` `buoyancy_<p>` properties (`to_write=False`, `restart=True`); on `--resume`, already-released particles take their values from the restart while seed columns are still read and checked on every leg and used for delayed particles released in that leg. Settling laws require a 3-D run (refused in 2-D, capability row `buoyancy_v3_2d`; on sigma meshes (`fesomc`, `fvcom`) row `buoyancy_v3_sigma`, with `layer_dz` the thickness of the layer in the column at the start of the step; sampled water refuses `temporal_reconstruction: pchip` and HEALPix pixel geometry; supported on C-grid 3-D meshes via row `side_3d_buoyancy_v3`, ROMS `side_terrain`, [cgrid_modules.md](../cgrid_modules.md)). Changing `data.ts_convention` is refused on resume and in both trajectory and statistics merges with a settling law, whereas in prescribed-speed (`w_sink`) runs without `statistics.derived` it changes nothing. Global attributes replace `buoyancy_w_sink_source`/`_params` with `buoyancy_law`, optional `buoyancy_variant`, `buoyancy_particle_sources`, `buoyancy_temp_offset`, `buoyancy_pressure`, optional `buoyancy_fixed_water`, and optional `buoyancy_ts_convention` (`teos10` only); see [buoyancy.md](../buoyancy.md) §8.

- **Parse-time refusals** (all raised as `ValueError` prefixed with
  `modules.buoyancy: ` before any output and in `kelp info`):
  - missing `w_sink` (when `law` is unset), missing `w_sink.source`, missing source parameter, or
    missing `surface_outcome` / `bed_outcome`; setting both `w_sink` and `law`, setting `reentrain` with `law`, setting `temp_var`/`salt_var`/`fixed_water`/`particle` without `law`, setting both `temp_var`/`salt_var` and `fixed_water` (or only one of `temp_var`/`salt_var`), unknown `law`, or missing/extra `particle.<p>` keys for the chosen law;
  - unknown keys at the top level (`valid: w_sink, surface_outcome, bed_outcome, guard, seed, reentrain, law, temp_var, salt_var, fixed_water, particle, resuspend`), inside `w_sink` or `particle.<p>` for the chosen source, inside `fixed_water` (`valid: temp, salt`), inside `guard` (`valid: layer_fraction`), or inside `reentrain` (`"reentrain: unknown key(s) ...; valid: tau, depth"`);
  - `dt_vert` (`"the sub-step of the vertical diffusion kick is a core setting; valid: the core key numerics.diffusion.az_dt_sub_max"`);
  - `reentrain` structure and value errors (checked after `w_sink`, `surface_outcome`, and `bed_outcome` are validated, and before the coupling check requiring `surface_outcome: to_surfaced` when `reentrain` is present):
    - non-mapping `reentrain` (`"reentrain: <v>; valid: a mapping with tau and depth"`);
    - missing `tau` (`"reentrain.tau is required; valid: a finite number of seconds > 0"`) or missing `depth` (`"reentrain.depth is required; valid: [d1, d2] in m with 0 <= d1 < d2"`);
    - invalid `tau` (boolean, non-real, non-finite, or `<= 0`: `"reentrain.tau: <v>; valid: a finite number of seconds > 0"`);
    - invalid `depth` (not a 2-element list or tuple: `"reentrain.depth: <v>; valid: [d1, d2] in m with 0 <= d1 < d2"`; element boolean, non-real, or non-finite: `"reentrain.depth[<i>]: <v>; valid: a finite number"`; negative or `d1 >= d2`: `"reentrain.depth: [<d1>, <d2>]; valid: [d1, d2] in m with 0 <= d1 < d2"`);
    - `reentrain` with `surface_outcome` other than `to_surfaced` (`"reentrain: needs surface_outcome: to_surfaced; valid: surface_outcome: to_surfaced, or leave reentrain out"`);
  - `resuspend` without `bed_outcome: to_settled` (`"resuspend: needs bed_outcome: to_settled; valid: bed_outcome: to_settled, or leave resuspend out"`), without `critical_stress`, `rate` or `height`, with an unknown key, or with a value that is not a finite number `> 0`; with both `drag_coefficient` and `roughness` (`"valid: one of the two"`), with neither on `fesomc`, `fvcom` or `roms` in 3-D, with `roughness` on any other mesh; with a `mode.max_levels` that cuts off the lowest layer of a wet column (`"resuspend: needs the velocity of the lowest layer, which mode.max_levels cuts off"`), or on an extract that does not hold it; a value of the seed column that is not finite and positive is refused before any output, with the count and the first particle id;
  - `resuspend.waves` without `stream` or `grain_diameter`, with an unknown key, with another `period_kind` than `tm02` or `tp`, with a diameter (or a value of its seed column) that is not finite and positive, with a stream that is not in `data.aux_streams` or lacks one of the two roles, or on a mesh that counts the depth in a partial bottom cell on the full layer (`mesh.nemo_partial_cells: porous`), because the depth there is not that of the water;
  - `w_sink.source: per_group` (`"KELP has no release groups; valid: seed_column (one value per seed row), or constant, seed_column, uniform, normal, lognormal"`) or any unknown `w_sink.source`;
  - invalid parameter values or types: booleans, non-real or non-finite numbers, `column` not an integer or `< 7` (`"columns 1-6 are the seed file's own"`), `high < low`, `sd < 0`, `sigma_ln < 0`, `guard.layer_fraction` outside `(0, 1]`, `seed` not an integer or outside `[0, 2**64)`, or an invalid outcome name (such as `to_settled` at the surface or `to_surfaced` at the bed).

- **3-D requirement, mesh support, and backward tracking:**
  - `buoyancy` requires a 3-D run (`mode.Fdrift3D: true`); a 2-D forward run
    (with or without `reentrain`) is refused by capability row `buoyancy_2d`
    (`"buoyancy needs a 3-D run (mode.Fdrift3D: true)"`), which runs before the
    2-D `post_step` refusal. A 2-D backward run with `reentrain` meets the
    backward status-proposals refusal first
    (`"modules.buoyancy: the status proposals alive/none cannot run backward (a proposed status change is not time-reversible); valid: a forward run"`),
    and a 2-D backward run with an absorbing outcome and no `reentrain` meets
    the module's backward refusal first (`"modules.buoyancy: backward tracking
    refused by the module (backward policy refuse)"`); either way the run is
    refused before any output.
  - Supported on FESOM2, FESOM 1.4, and HEALPix 3-D z-level meshes (capability
    row `default`), on 3-D side-velocity meshes (`mesh.nemo_grid: cgrid` and
    `mesh.type: mitgcm`, `oceananigans`, `mom6`, `icon`, `lonlat_centre`, capability rows `side_3d_buoyancy` and
    `side_3d_buoyancy_v3`; `roms`, row `side_terrain`; [nemo/vertical_and_mixing.md](../nemo/vertical_and_mixing.md) §4b, [cgrid_modules.md](../cgrid_modules.md);
    with isotropic `uniform` or `hastings1970` horizontal diffusion and vertical `A_z` mixing),
    and on 3-D sigma meshes (`fesomc`, `fvcom`; capability row `buoyancy_sigma`: `"the
    vertical column step on the end-of-step sigma column"`, with or
    without `A_z`). An `A_z` field (`numerics.diffusion.var_az`) is
    supported on every 3-D reader except NEMO `tpoint` (where it
    is refused before output by `readers.check_az_source`, so use `az_const`
    there; [diffusion.md](../diffusion.md) §7). Refused with `numerics.integrator: rk45`.
  - With `resuspend`: z-level meshes (including FESOM 1.4, reading the speed of each column's last wet level with default `drag_coefficient: 0.0025`), 3-D side-velocity meshes, the layers of `roms` and sigma meshes (`fesomc`, `fvcom`) (rows
    `default`, `side_3d_buoyancy_resuspend`, `side_terrain` and `buoyancy_resuspend_sigma`); refused in 2-D (`buoyancy_resuspend_2d`), with
    `data.eddy_velocity`, with `temporal_reconstruction: pchip`, on
    node and element meshes with `uv_interp` other than `barycentric` or `leastsq`, and with the HEALPix pixel geometry.
  - **Backward 3-D runs (`mode.time_dir < 0`)** are allowed only when both
    `surface_outcome` and `bed_outcome` are `clamp_alive` (and therefore without
    `reentrain`). Any absorbing outcome — including `to_surfaced` when paired
    with `reentrain` — is refused at module resolution naming the side and the
    outcome
    (`"modules.buoyancy: the <surface|bottom> outcome <outcome> cannot run backward (an absorbing outcome is not time-reversible); valid: clamp_alive at both boundaries in a backward run"`).
    When allowed, the column term is `w_sink * time_dir`, so sinking particles
    rise backward in time.

- **Preflight checks, warnings, guard lines, and attributes:**
  - *Surface level check:* `surface_outcome: to_surfaced` is refused in
    preflight on any z-level mesh whose first interface is not zero
    (`"surface_outcome: to_surfaced needs the sea surface at the top interface (z_levels[0] = 0); the mesh's z_levels[0] is <z0> m; valid: clamp_alive, or a mesh whose first interface is 0"`).
  - *Non-finite draws refusal:* if a drawing source (`uniform`, `normal`,
    `lognormal`) produces a non-finite speed (for example an overflowing
    `lognormal` with a very large `sigma_ln`), preflight refuses before any
    output: `"w_sink: the <source> source gives a value that is not finite for <N> of <P> particles (the first: particle id <pid>); valid: parameters whose draws stay finite"`.
    For `seed_column`, a missing seed file, a row with fewer than `column`
    entries, or a non-finite entry is likewise refused in preflight and in
    `kelp info`.
  - *High-speed warning (`|w_sink| > 0.1 m/s`):* emitted as a Python
    `UserWarning` on stderr (not printed inside the `Modules:` stdout block of
    `kelp info`):
    `"modules.buoyancy: |w_sink| > 0.1 m/s for <N> of <P> particles (the largest <w_max> m/s); w_sink is in m/s, positive down"`,
    or — for a `constant` source when no seed file is present (e.g. `kelp info`
    with empty `data.inicloud`) —
    `"modules.buoyancy: |w_sink| > 0.1 m/s (the constant value <v> m/s); w_sink is in m/s, positive down"`.
  - *Layer-crossing guards:* whenever `max|w_sink| > 0` and the mesh-wide
    minimum full layer thickness `Δz_min` is finite (sigma: smallest positive
    `|Δσ|` times median wet depth, or median over wet nodes of each node's
    thinnest layer for per-node levels), preflight forms the bound
    `c_w · Δz_min / max|w_sink|` (keeping `n_sub = 1`; the module never raises
    `N_sub` on its own):
    - an outer-step guard warns whenever `|dt|` exceeds the bound, naming a
      `dt` that satisfies it and lands on the records (more sub-steps do not
      help); what a longer step does to the result, and why the bound is often
      stricter than needed: [running.md](../running.md), "Time step";
    - when the vertical `A_z` kick is active, a sub-step guard also warns
      whenever `dt_sub` exceeds the bound (naming `N_sub = ceil(|dt| / bound)`).
    - For non-constant sources (`seed_column`, `uniform`, `normal`,
      `lognormal`), each warning line appends the count and percentage of
      particles whose own bound `c_w · Δz_min / |w_i|` the step strictly
      exceeds:
      `"; the dt[_sub] of <step> s exceeds the own bound of <N> of <P> particles (<share>%)"`.
      The `dt` bound from `max|w_sink|` is a log line only and is not stored as
      an attribute (it depends on the shard's particles).
  - *Global attributes:* every trajectory store of a buoyancy run carries eight
    shard-invariant attributes (ten when `reentrain` is configured):
    `buoyancy_surface_outcome`, `buoyancy_bed_outcome`,
    `buoyancy_w_sink_source`, `buoyancy_w_sink_params` (tuple of floats in the
    source's key order; `(column,)` for `seed_column`), when `reentrain` is set
    `buoyancy_reentrain_tau_s` (float, s) and `buoyancy_reentrain_depth_m`
    (tuple of two floats, m), when `resuspend` is set
    `buoyancy_resuspend_critical_stress_n_m2` (or `buoyancy_resuspend_critical_stress_column`),
    `buoyancy_resuspend_rate_s1`, `buoyancy_resuspend_height_m`,
    `buoyancy_resuspend_drag_coefficient` (with `roughness`: `buoyancy_resuspend_roughness_m`) and `buoyancy_resuspend_rho_water_kgm3` (also with
    `law`), with `waves` also `buoyancy_resuspend_waves_stream`, `buoyancy_resuspend_waves_period_kind` and
    `buoyancy_resuspend_waves_grain_diameter_m` (or `buoyancy_resuspend_waves_grain_diameter_column`), `buoyancy_n_sub` (the run's `N_sub`),
    `buoyancy_dt_sub_s` (the run's nominal `dt_sub`),
    `buoyancy_guard_layer_fraction`, and `buoyancy_dz_min_m` (mesh-wide
    `Δz_min`).

- **Worked example (settling microplastics with vertical mixing):**

```yaml
mode:
  Fdrift2D: false
  Fdrift3D: true
  time_dir: 1.0
  w_positive: up

numerics:
  dt: 600.0
  integrator: rk2
  uv_interp: barycentric
  w_interp: barycentric
  temporal_interp: true
  output_freq: 6
  diffusion:
    enabled: true
    scheme: uniform
    az_enabled: true
    var_az: Av
    az_dt_sub_max: 60.0       # 10 column sub-steps per 600 s outer step
    seed: 12

mesh:
  type: fesom2
  meshpath: path/to/fesom.mesh.diag.nc

data:
  ncinput: path/to/output_dir/
  inicloud: seeds.dat
  output_path: microplastics.zarr
  time_averaging: mean

time:
  start_time_idx: 0
  n_steps: 144
  on_exhausted: stop

modules:
  buoyancy:
    w_sink:
      source: normal
      mean: 5.0e-4            # m/s, positive down (negative values rise)
      sd: 1.0e-3
    surface_outcome: clamp_alive
    bed_outcome: to_settled
    guard:
      layer_fraction: 0.5
    seed: 12
```

  For rising fish eggs (no absorption at either boundary), use a negative
  `w_sink` (for instance `source: constant`, `value: -1.0e-3`, or
  `source: seed_column`, `column: 7` with negative values in column 7 of
  `seeds.dat`) with `surface_outcome: clamp_alive` (or `to_surfaced` when
  `z_levels[0] == 0` and particles should stay at the surface) and
  `bed_outcome: clamp_alive`. For buoyant oil droplets that form a surface slick
  and are re-entrained by waves, pair a negative `w_sink` with
  `surface_outcome: to_surfaced`, `bed_outcome: clamp_alive`, and
  `reentrain: {tau: 3600.0, depth: [2.0, 3.2]}` (keeping `|dt| ≪ tau`).
  `to_surfaced` without `reentrain` keeps a particle at the surface for good,
  whatever the vertical diffusion (one line of the run log says so).

- **Validation:** unit, configuration, preflight, and capability checks live in
  `tests/test_buoyancy_module.py`; default-tier configured column runs
  (forward/backward return, FESOM-C sigma column following moving surface
  elevation, reduced reference replays, status/reason/statistics checks,
  sharding and `--stop-every` resume bitwise identity, and backward refusal)
  live in `tests/test_buoyancy_runs.py`; default-tier configured re-entrainment
  runs (residence per surfacing, exact draw replay, default-mode reasons,
  reduced oil-droplet smoke case, sharding, `--stop-every` resume, thread
  invariance, statistics items and velocity masks, refused resume on changed
  `tau`, and a sigma column following the moving end-of-step bed) live in
  `tests/test_buoyancy_reentrain.py`; runs with the lift off the bed (decay of the number at
  rest, threshold, velocity of the lowest layer on FESOM2 and on a C-grid, balance with
  settling, resume, shards, statistics, maximum age) live in
  `tests/test_buoyancy_resuspend.py`, `tests/test_buoyancy_resuspend_waves.py`, `tests/test_buoyancy_resuspend_sigma.py`, and `tests/test_buoyancy_resuspend_terrain.py`; slow-tier statistical validation
  against analytic and finite-volume advection–diffusion solutions (well-mixed
  column with and without sub-steps, closed-column equilibrium forward and
  backward, rising fish eggs, settling microplastics, oil droplets surfacing and
  re-entering after Nordam et al. (2023), mixed-layer residence, and a sigma
  column) lives in `tests/test_buoyancy_validation.py`.
