# Super-individual weight and mortality (`modules.bgc_traits`)

> **Covers:** the built-in `bgc_traits` physics module (`kelp.modules.bgc_traits`,
> module id `38`, version `"1"`) — super-individual particle weight, exact
> exponential decay, mortality rate sources (constant, log-normal per-particle
> draw, and sampled rate fields), Q10 temperature dependence and temperature
> units, once-per-step sampling of scalars from the run's own output, missing
> and invalid samples, particle statuses and retirement below a threshold,
> backward runs, coupling with dynamic statistics weights and float32
> trajectory precision, configuration, properties, global attributes,
> `kelp info`, restarts, sharding, and module combinations.
> **Does not cover:** dynamic statistics weights across all statistics items,
> headroom bounds, and merges in full (see `statistics/weights.md` §6.2, `statistics/store.md` §7.3, `statistics/merging.md` §8),
> auxiliary forcing stream setup (see `aux_streams.md`), general run
> configuration (see `configuration.md`), or internal module-author contracts
> (see `dev/engine.md`, `dev/statistics.md`).
>
> **Code:** `src/kelp/modules/bgc_traits.py:BgcTraits`,
> `src/kelp/modules/bgc_traits.py:bgc_draw_m0`,
> `src/kelp/modules/bgc_traits.py:bgc_decay_plain`,
> `src/kelp/modules/bgc_traits.py:bgc_decay_q10`,
> `src/kelp/modules/bgc_traits.py:bgc_decay_field`,
> `src/kelp/modules/bgc_traits.py:bgc_retire`,
> `src/kelp/numerics/stream_sampling.py:sample_primary`,
> `src/kelp/engine/preflight.py:primary_units`,
> `src/kelp/core/properties.py:PropertySpec`,
> `src/kelp/core/release.py:read_seed_weights_optional`.
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

The `bgc_traits` module (`kelp.modules.bgc_traits`, id `38`, version `"1"`)
represents each tracked particle as a super-individual (Scheffer et al., 1995):
a single trajectory stands for a population weight `bgc_n` (individuals, or any
conserved scalar mass) that decays along the path under mortality while the
number of tracked particles stays fixed.

`bgc_traits` writes no velocity, so particle trajectories stay unchanged unless
optional retirement ends a particle whose weight falls below a chosen threshold.
Ready template: `examples/config_bgc_traits.yaml`.

---

## 1. Particle weight and exact decay

The per-particle property `bgc_n` (`float64`, record scope, written to the
trajectory store) is the number of individuals (or mass) represented by a
particle. Before step 0 of a fresh run, every particle slot — including
particles not yet released (`NOT_RELEASED`) — receives its initial weight:

- when the seed file (`data.inicloud`) has a fifth column (`lon lat depth
  release_sec weight`) on every data row, `bgc_n` starts from that column
  (tiled across pulses for `time.n_pulses > 1` or `time.release_dates`, in the
  same order as the release schedule). Every weight in the column must be a
  finite number strictly greater than `0`; a seed file where some rows carry a
  fifth column and others do not is refused before any output;
- when the seed file has no fifth column (or no seed file is read), every slot
  starts at `modules.bgc_traits.n0` (default `1.0`, finite and `> 0`).

Once per step, at the start of the step (Stage 2, after activation and
maximum-age expiry and before the integrator moves the particle), each `ALIVE`
particle multiplies its current weight `N` by `exp(-m * dt)`, where `m` is the
step's mortality rate in `s-1` and `dt = |numerics.dt|` in seconds. In words,
the weight decreases at rate proportional to itself (`dN/dt = -m N`), and the
exponential update is the exact analytical solution of that differential
equation over a step during which `m` is held constant.

Because the update is exact for constant `m` over the step:

- `bgc_n` never becomes negative and requires no lower clamp;
- over `k` steps with step rates `m_0, ..., m_{k-1}`, the product matches
  `N_0 * exp(-sum(m_j * dt))` to floating-point rounding;
- the factor `exp(-m * dt)` is rounded to float64 before it multiplies `N`, so
  it can underflow on its own: for `m * dt` above about `745.13` it is `+0.0`
  and the weight becomes `+0.0` whatever `N` was, even where the analytical
  product is still representable (a factor close to that limit is subnormal
  and holds only a few digits). Over many steps the weight itself can also
  underflow. In either case the sign bit stays clear, the particle remains
  `ALIVE`, and it continues to drift (contributing `1` to unweighted counts and
  `0` to weighted statistics).

Inside the kernels, `m * dt` is capped at `800.0` before calling `exp` so that
every intermediate remains finite even for extreme field values; because
`exp(-m * dt)` is already `+0.0` in float64 from about `745.13` on, the cap
changes no weight.

---

## 2. Mortality rate sources, temperature scaling, and units

Every configuration of `modules.bgc_traits` selects **exactly one** source of
mortality. Supplying none or more than one is refused at load.

### 2.1 Constant rate (`mode: constant`)

Set `m0` (finite, `>= 0`, in `s-1`). Every `ALIVE` particle shares the same
baseline rate `m0`. Setting `m0: 0.0` leaves `bgc_n` equal to its start value
bit for bit and leaves particle positions, statuses, and reasons unchanged
relative to a run without the module.

### 2.2 Per-particle log-normal trait (`mode: drawn`)

Set both `m0_median` (finite, `> 0`, in `s-1`) and `m0_sigma_ln` (finite,
`>= 0`, dimensionless; `0.0` is accepted). At each particle's release
(`init_particles`), the module draws one standard normal variate `Z` from the
counter-based RNG stream `init_draw` (`0`) of module `38`, keyed by
`(seed, real_id, pid, max(release_step, 0))`, and stores

    bgc_m0 = m0_median * exp(m0_sigma_ln * Z)

in the internal `float64` property `bgc_m0` (`to_write=False`, persisted in
restarts as `restart_extra_bgc_m0`). Because the draw is keyed by the global
particle index and release step, particle shards, restarts, and different
thread counts reproduce the same trait values; separate realizations
(`time.num_runs > 1`) draw independently via `real_id`. The optional `seed`
key (integer in `[0, 2**64)`) defaults to `numerics.diffusion.seed` and is
refused outside drawn mode.

### 2.3 Sampled rate field (`mode: field`)

Supply a spatially and temporally varying mortality field in one of two ways:

- **from the run's own output:** set `rate_var` to the variable name in the
  run's dataset (any non-empty spelling, such as `M_mort`; `rate_stream`
  defaults to `primary`);
- **from an auxiliary stream:** set `rate_stream` to the name of an entry in
  `data.aux_streams` whose `variables` map defines the role `rate` (setting
  `rate_var` beside an auxiliary `rate_stream` is refused; setting
  `rate_stream: primary` without `rate_var` is also refused).

In both forms, `rate_units` is required and must be either `s-1` (factor `1.0`)
or `d-1` (factor `1 / 86400`). The configured unit is always the one applied:
the factor is never taken from the field's `units` attribute. `q10` must stay
at its default `1` (the field already represents the local rate). Setting
`rate_units` outside field mode is refused.

If the field (primary or auxiliary) has a `units` attribute that contradicts
`rate_units`, a run and `kelp info` give a warning that names the variable or
stream role, the attribute and the configured unit; neither refuses. The
recognised spellings, with or without surrounding spaces, are `d-1`, `1/d`,
`day-1`, `1/day`, `d^-1`, `d**-1`, `day**-1` (per day) and `s-1`, `1/s`, `s^-1`, `s**-1` (per second). A
missing or any other attribute gives no warning.

### 2.4 Temperature dependence (`q10` and `t_ref`)

In constant and drawn modes, `q10` (finite, `> 0`, default `1.0`) scales the
baseline rate `m0` exponentially with ambient temperature `T` in degrees
Celsius relative to `t_ref` (degrees Celsius, required whenever `q10 != 1`):

    m = m0 * q10 ** ((T - t_ref) / 10)

When `q10 == 1`, no temperature variable is opened or sampled (even if `t_ref`
is written). When `q10 != 1`, temperature comes either from the run's own
output via `temp_var` (default `temp`, `temp_stream: primary`) or from an
auxiliary stream via `temp_stream` naming an entry of `data.aux_streams` with
role `temp` (setting `temp_var` explicitly beside an auxiliary `temp_stream` is
refused).

At preflight, KELP inspects the `units` attribute of the temperature variable
(or the `units:` override of an auxiliary stream) and determines the offset
subtracted to obtain degrees Celsius:

| Accepted `units` spellings | Offset subtracted |
|---|---|
| `K`, `kelvin`, `Kelvin` | `273.15` |
| `degC`, `deg_C`, `degree_C`, `degrees_C`, `degree_Celsius`, `degrees_Celsius`, `celsius`, `Celsius`, `C`, `grad C` | `0.0` |

Any other `units` spelling, or a temperature variable with no `units` attribute,
is refused before any output and in `kelp info`.

Inside the temperature-scaled kernel, the exponent `(T - t_ref) / 10` is
clipped to `[-x_max, x_max]` with `x_max = 700 / |ln(q10)|`, preventing
floating-point overflow in `q10 ** x` (for `q10 = 2`, `x_max` is about `1010`,
corresponding to temperature differences above `10 000 °C`, so the guard never
binds for ocean temperatures).

---

## 3. Reading a scalar of the run's own output at the step start

Modules may read a scalar variable directly from the run's own forcing files
once per step (`stream="primary"`, `role="passive_step"`), without defining an
auxiliary stream. `bgc_traits` uses this path by default for `temp_var` (when
`q10 != 1`) and `rate_var`.

- **Position and depth:** sampled once per step at the **step-start position**
  (`state.lon`, `state.lat`) for every particle whose status holds a live
  position (`ALIVE`, `SURFACED`, `SETTLED`, `BEACHED`; all other statuses get
  invalid/zero samples). In a 3-D run, 3-D scalars are evaluated at the
  **step-start depth** `state.z` (on sigma meshes each snapshot uses its own
  surface elevation `eta` and `numerics.Dmin`); in a 2-D run, fields are read
  at the tracked level. Horizontal interpolation uses `numerics.sample_interp`.
  Below the mid-depth of a node's last wet layer the value of that layer holds,
  whatever the store has below the bed (`field_sampling.md` §2, "The scalars a
  module reads"); a wet layer without data is an invalid sample. On a
  side-velocity C-grid mesh (`mesh.nemo_grid: cgrid`, `mesh.type: mitgcm`, `oceananigans`, `mom6`, `icon`, `roms` or `lonlat_centre`, `cgrid_modules.md`), the
  sample is that of the containing wet cell, linear in depth between the centres
  of its layers (`numerics.sample_interp: nearest`: the value of the layer), without
  interpolation between cells; the lowest wet layer holds at and below the cell floor, and a
  dry cell gives an invalid sample.
- **Time:** sampled at the **step-start time** `t_start`, using the exact same
  record snapshots and time weight as the step-start velocity:
  - with `numerics.temporal_interp: true` between two forcing records, each
    bracketing snapshot is interpolated in space first and the two values are
    blended linearly as `(1 - alpha) * x_a + alpha * x_b`; at a record instant,
    only that snapshot is read (matching `mode.sample_vars` at that record);
  - with `numerics.temporal_interp: false` (discrete mode), the step's single
    forcing record is sampled without blending.
  The step-start sample is held unchanged over the step.
- **Supported datasets and refusals:** primary passive scalars are opened on
  FESOM2 (single file, directory, and multi-year `<var>.fesom.<YYYY>.nc`),
  FESOM 1.4, HEALPix dual meshes (including `data.ncinput_scalars`, listed
  under `Separate stores:` in `kelp info`), NEMO C-grid (`mesh.nemo_grid:
  cgrid`, 2-D and 3-D, including `data.ncinput_scalars` listed under `Separate
  files:` in `kelp info`, `nemo/inputs_and_layouts.md` §3 and `cgrid_modules.md`), MITgcm (`mesh.type:
  mitgcm`, 2-D and 3-D, including `data.ncinput_scalars` listed under `Separate
  files:` in `kelp info`, `mitgcm/inputs.md` §2), the other C-grid readers (`oceananigans`, `mom6`, `icon`, `roms`,
  `lonlat_centre`), NEMO T-point meshes, and FESOM-C and FVCOM in
  2-D (in 3-D a sigma run refuses the module). Sampling a
  scalar of the run's own output is refused before any output (at load and in
  `kelp info`) with `numerics.temporal_reconstruction: pchip` and on HEALPix
  pixel geometry. A
  missing variable in the run's dataset is refused before module preflight in
  both runs and `kelp info`.

---

## 4. Missing or invalid samples

When a sampled mode (`q10 != 1` or field mode) encounters an invalid value at
an `ALIVE` particle:

- in trait mode with temperature scaling, a non-finite temperature sample gives
  `m = 0` for that step (weight unchanged);
- in field mode, a non-finite or strictly negative rate sample gives `m = 0`
  for that step (a rate of `0.0` is valid).

Every such particle-step increments the 1-D `(trajectory,)` `int32` summary
property `bgc_invalid_rate_steps` (declared only when `q10 != 1` or in field
mode). Its count can be read from two places:

1. the trajectory store's 1-D variable `bgc_invalid_rate_steps` (one `int32`
   value per particle, unaffected by `numerics.output_float32: true`,
   checkpointed as `restart_extra_bgc_invalid_rate_steps`, and merged across
   shards by `utils/concat_trajectories.py`);
2. the per-leg summary line in the run log:
   `bgc_traits: <total> particle-steps with an invalid <temperature|rate> sample so far, mortality 0 for them`.

The `Stage-2 samples:` line printed at the end of a run that sampled fields
(`primary.<role> (bgc_traits): <n> of <total> particle steps without a value`,
or `<stream>.<role>`) is a sampling diagnostic, not this count: it counts
samples without a value whether or not the particle decays (in a backward run
nothing decays and the property stays `0`), and it does not count a negative
rate, which is a value that the module rejects.

---

## 5. Active statuses, retirement, and backward runs

### 5.1 Which particles decay

Only `ALIVE` particles decay in Stage 2. Particles that are `NOT_RELEASED`,
`BEACHED`, `SURFACED` (including particles frozen into sea ice under
`modules.sea_ice` in `mode: two_state`, or surfaced by `modules.buoyancy`),
`SETTLED`, `RETIRED`, `OUTSIDE`, or `EXPIRED` keep their current `bgc_n`
unchanged. A beached or surfaced particle that later returns to `ALIVE` resumes
decaying from its preserved weight.

This is meant for organisms whose drift ends when they strand, settle or freeze
in. **It is wrong for everything that goes on decaying wherever it is:
radionuclides, also on grains that lie on the bed, viruses and bacteria, or eggs
that float at the surface.** In a run of 50 000 individuals with 0.1 per day,
18 394 are left after 10 days when the particles stay in the water; 45 620 are
left when they settle after a day and 48 765 when they float up within hours.

- *At the start* the run and `kelp info` warn when particles can become
  `surfaced`, `settled` or, with `numerics.beaching.resuspension` other than
  `never`, `beached`, and name the statuses.
- *At the end* the run prints how many particles stand still, by status, and
  how much of the weight they carry: `bgc_traits: the weight of 50 of 50
  particles stands still at the end (50 settled): 45620.5 of 45620.5
  individuals`.
- *What to do:* keep the particles alive, with `surface_outcome: clamp_alive`
  and `bed_outcome: clamp_alive` in `modules.buoyancy`: they stay at the surface
  or on the bed as long as their speed holds them there, and they decay. With a constant rate
  (`m0`, no temperature) the weight of every particle is also known without the
  run: its start weight times `exp(-m0 * age)`.

### 5.2 Retirement (`retire_below`)

When `retire_below` (finite, `> 0`, individuals) is set, the `post_step` kernel
`bgc_retire` runs after the integrator, periodic wrap, and beaching hook,
before status resolution:

- any particle that was **`ALIVE` at the step start** (`status0 == ALIVE`) and
  ends the step with `bgc_n < retire_below` (strict inequality; equality stays
  `ALIVE`) proposes `(RETIRED, MORTALITY)` (status `8`, reason `7`);
- in KELP's status ranking (`OUTSIDE` > `EXPIRED` > `RETIRED` > `BEACHED` >
  `SETTLED` > `SURFACED` > `ALIVE`), `RETIRED` outranks `BEACHED`, `SETTLED`,
  and `SURFACED`, and loses to `OUTSIDE` and `EXPIRED`. Because the retirement
  check tests `status0 == ALIVE`, a particle that strands (`BEACHED`), settles,
  or surfaces during the same step in which its weight drops below
  `retire_below` resolves to `(RETIRED, MORTALITY)` while keeping its
  post-hook position. A particle that leaves the domain during that step stays
  `OUTSIDE`;
- a `RETIRED` particle is terminal: it stops moving, keeps its final position
  and its last `bgc_n` value, and no longer samples temperature or rate fields
  on subsequent steps.

### 5.3 Backward runs

In a backward run (`mode.time_dir < 0`), `bgc_traits` uses
`BackwardPolicy.FREEZE_STATE`:

- **without `retire_below`:** nothing decays; the `update_state` kernel is
  skipped, `bgc_n` stays at its start value at every record, and the trajectory
  store records `bgc_traits` in the global attribute `backward_frozen_modules`;
- **with `retire_below`:** the run is refused before any output because
  retirement is a status proposal that is not time-reversible.

---

## 6. Dynamic statistics weights and trajectory precision

`bgc_n` is designed to feed dynamic in-run statistics weights (`statistics/weights.md`
§6.2):

```yaml
statistics:
  weights:
    property: bgc_n
    quantum: 1.0
    max: 1.0e+6
    units: individuals
```

- **Exact budget closure.** Because every slot (`NOT_RELEASED` included) holds
  its initial weight from step 0 and only `ALIVE` slots decay, a weighted
  `budget` item sums all particles at every sampled step end. The total
  individuals lost to mortality by step `g` is exact in integer quanta:
  `sum(q_setup) - sum_status(weight(g))`, where `q_p(g) = rint(bgc_n_p(g) /
  quantum)` (half to even).
- **Start values and bounds.** `bgc_traits` refuses any seed weight `<= 0`
  (or `n0 <= 0`), while the statistics core refuses any start or in-run value
  that is not finite or has `|bgc_n| > max` (see `statistics/weights.md` §6.2 for
  quantisation, headroom sizing, refused interval items, and store merges).
- **Static weights alongside `bgc_traits`.** Configuring `statistics.weights`
  without `property` alongside `modules.bgc_traits` is allowed: the fifth seed
  column initializes `bgc_n` (which decays) and independently supplies fixed
  weights to the statistics.
- **Float32 trajectory records (`numerics.output_float32: true`).** Setting
  `numerics.output_float32: true` is allowed and writes `bgc_n` to the
  trajectory store in `float32` (~7 significant digits), whereas the run and
  the statistics store always compute and quantise from the `float64` state. A
  `bgc_n` value read back from a `float32` trajectory record therefore does not
  in general match the exact `float64` weight quantised by the statistics store.
- **Custom modules overwriting a weights property in `init_particles`.** Any
  module that overwrites a property named by `statistics.weights.property`
  inside `init_particles` at activation changes the total weight across
  particles at release steps, so a weighted `budget` total will jump on
  activation steps rather than remaining conserved. (`bgc_traits` initializes
  `bgc_n` before step 0 via `initial_from="seed_weight"` and only writes
  `bgc_m0` in `init_particles`, so its budget total stays conserved.)

---

## 7. Configuration, outputs, and combinations

### 7.1 Configuration keys (`modules.bgc_traits`)

All numeric keys must be finite real numbers (booleans, `NaN`, and infinities
are refused). Unknown keys are refused; keys given as `null` count as unset.

| Key | Units | Default | Rule |
|---|---|---|---|
| `m0` | `s-1` | *(unset)* | Finite `>= 0`. Constant mortality source (mutually exclusive with `m0_median` and a rate field). |
| `m0_median` | `s-1` | *(unset)* | Finite `> 0`. Drawn log-normal mortality median; must be paired with `m0_sigma_ln`. |
| `m0_sigma_ln` | `1` | *(unset)* | Finite `>= 0`. Log-space standard deviation of drawn `m0`; must be paired with `m0_median`. |
| `seed` | — | `numerics.diffusion.seed` | Integer in `[0, 2**64)`. Valid only in drawn mode. |
| `rate_var` | — | *(unset)* | Non-empty variable name in the run's own dataset (selects field mode). Refused beside an auxiliary `rate_stream`. |
| `rate_stream` | — | `primary` | `primary` or an entry of `data.aux_streams` with role `rate`. An auxiliary stream name selects field mode by itself; explicit `primary` without `rate_var` is refused. |
| `rate_units` | `s-1` or `d-1` | *(unset)* | Required in field mode (primary or auxiliary); refused outside field mode. |
| `q10` | `1` | `1.0` | Finite `> 0`. Refused `!= 1` in field mode. |
| `t_ref` | `degC` | *(unset)* | Finite. Required when `q10 != 1`. |
| `temp_var` | — | `temp` | Non-empty variable name in the run's own dataset (read only when `q10 != 1`). Refused beside an auxiliary `temp_stream`. |
| `temp_stream` | — | `primary` | `primary` or an entry of `data.aux_streams` with role `temp`. |
| `n0` | individuals | `1.0` | Finite `> 0`. Start value for every slot when the seed file has no fifth column. |
| `retire_below` | individuals | *(off)* | Finite `> 0`. Retires step-start `ALIVE` particles whose post-decay `bgc_n` falls strictly below this value. Refused in backward runs. |

### 7.2 Scope and module combinations

- **Grids and integrators:** runs in 2-D and 3-D on `fesom2`, `fesom14`,
  `healpix` dual, and C-grid meshes (`mesh.nemo_grid: cgrid`, `mesh.type: mitgcm`, `oceananigans`, `mom6`, `icon`, `roms` or
  `lonlat_centre`; capability row `side_3d_bgc_traits` in 3-D, with `roms` `side_terrain`, `cgrid_modules.md`), and in 2-D on
  `nemo` T-point
  and `fesomc` or `fvcom`, with `euler`, `rk2`, or `rk4`. Refused on 3-D sigma meshes (`fesomc`, `fvcom`)
  and with `rk45`. On HEALPix pixel geometry, runs only when no primary scalar
  is sampled (`q10 == 1` and not a primary `rate_var`).
- **Module combinations:** `bgc_traits` writes no velocity (only its own
  properties, plus `status.proposal` when `retire_below` is set), so it
  combines with `buoyancy`, `dvm`, `biofouling`, `regulated_sinking`, `sea_ice` (both modes), `windage`, and
  `stokes`. It does not combine with `oil`: `bgc_n` and `oil_mass` both start
  from the seed file's one weight column, so the run is refused. An `iceberg` run takes no other module.
- **Properties:**
  - `bgc_n` (`float64`, `scope="record"`, `to_write=True`, `restart=True`,
    `initial_from="seed_weight"`, `units="1"`): written per record wherever the
    position is finite; checkpointed as `restart_extra_bgc_n`;
  - `bgc_m0` (`float64`, `scope="record"`, `to_write=False`, `restart=True`,
    `units="s-1"`, drawn mode only): checkpointed as `restart_extra_bgc_m0`;
  - `bgc_invalid_rate_steps` (`int32`, `scope="trajectory"`, `to_write=True`,
    `restart=True`, `units="1"`, sampled modes only): 1-D `(trajectory,)`
    summary, checkpointed as `restart_extra_bgc_invalid_rate_steps`.
- **Global attributes:** `bgc_traits_mode` (`constant` | `drawn` | `field`),
  `bgc_traits_m0` (constant) or `bgc_traits_m0_median` and
  `bgc_traits_m0_sigma_ln` (drawn), or `bgc_traits_rate_units` and either
  `bgc_traits_rate_var` (primary) or `bgc_traits_rate_stream` (auxiliary) in
  field mode; `bgc_traits_q10`; when `q10 != 1`, `bgc_traits_t_ref`,
  `bgc_traits_temp_offset`, and either `bgc_traits_temp_var` (primary) or
  `bgc_traits_temp_stream` (auxiliary); `bgc_traits_n0`, `bgc_traits_n_init`
  (`seed_weight` | `n0`); and `bgc_traits_retire_below` when set.
- **`kelp info`:** prints the mortality rule, temperature scaling and units,
  start-weight source and range, retirement rule, per-particle memory and
  checkpoint bytes, optional draw seed, and a backward freeze line when
  `mode.time_dir < 0`.
- **Restarts, sharding, and multi-realization:** a run stopped with
  `--stop-every` or `--max-wall` and resumed with `--resume` reproduces the
  uncut run bit for bit in trajectories, properties, and statistics. A resumed
  call restores `bgc_n` from `restart_extra_bgc_n`; it still reads the seed
  file's weight column at startup (for the checks and the start-weight line),
  but does not apply it to the restored weights. Shards split with `utils/split_seeds.py` (which preserves the
  fifth seed column) merge via `utils/concat_trajectories.py` and
  `utils/concat_statistics.py --kind shards` to the unsharded run bit for bit.

---

## 8. References

- Scheffer, M., Baveco, J. M., DeAngelis, D. L., Rose, K. A., & van Nes, E. H. (1995). Super-individuals a simple solution for modelling large populations on an individual basis. *Ecological Modelling*, 80(2-3), 161-170. https://doi.org/10.1016/0304-3800(94)00055-M
