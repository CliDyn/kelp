# Configuration: `modules.bgc_traits`

> **Covers:** weights of super-individuals that decay by mortality.
> **Index of the guide:** [configuration.md](../configuration.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/modules/bgc_traits.py:BgcTraits`.

### 8.6 `modules.bgc_traits` — super-individual weight and mortality

`bgc_traits` (`kelp.modules.bgc_traits`, built-in module id `38`, version
`"1"`) carries a per-particle weight `bgc_n` (individuals, or any scalar mass)
that decays exponentially by mortality on `ALIVE` particles (`N <- N * exp(-m *
dt)`, exact for `m` held constant over `dt = |numerics.dt|`; Scheffer et al.,
1995), optionally scales the mortality rate with temperature (`q10`, `t_ref`),
optionally retires particles below `retire_below`, and pairs directly with
dynamic statistics weights (`statistics.weights.property: bgc_n`, [§7.1](statistics_section.md)). Full
guide: `docs/bgc_traits.md`; ready template: `examples/config_bgc_traits.yaml`.

```yaml
modules:
  bgc_traits:
    m0_median: 1.1574e-6       # s-1: drawn once per particle (or m0, or rate_var / rate_stream)
    m0_sigma_ln: 0.5           # paired with m0_median
    # seed: 7                  # optional uint64 seed for the draw (default numerics.diffusion.seed)
    # m0: 1.1574e-6            # s-1: constant mortality rate for all particles
    # rate_var: mort           # variable of the run's own output (with rate_units: s-1 | d-1)
    # rate_stream: bgc         # or auxiliary stream role 'rate' (no rate_var; with rate_units)
    # rate_units: d-1          # required in field mode: s-1 | d-1
    q10: 2.0                   # optional temperature scaling (default 1.0; refused != 1 in field mode)
    t_ref: 10.0                # degC (required when q10 != 1)
    temp_var: temp             # variable of the run's own output (K or degC; default temp)
    # temp_stream: met         # or auxiliary stream role 'temp' (no explicit temp_var)
    n0: 1.0                    # start weight when seed file has no fifth column (default 1.0)
    retire_below: 1000.0       # optional threshold: RETIRED (MORTALITY) when bgc_n < retire_below
```

- **Keys** (strict: unknown keys, booleans for numbers, and non-finite numbers
  are refused with `modules.bgc_traits: ...`; keys given as `null` count as not
  set):

| Key | Default | Meaning and valid values |
|---|---|---|
| `m0` | *(unset)* | Finite real `>= 0` (`s-1`). Constant mortality rate. Mutually exclusive with `m0_median` and a rate field. |
| `m0_median`, `m0_sigma_ln` | *(unset)* | Log-normal per-particle draw (`m0_median > 0` in `s-1`, `m0_sigma_ln >= 0`, both or neither). Drawn once at release into `bgc_m0` (`to_write=False`, checkpointed). |
| `seed` | `numerics.diffusion.seed` | Integer in `[0, 2**64)`. Valid only with `m0_median`; omitted from canonical config when unset. |
| `rate_var` | *(unset)* | Non-empty variable name in the run's own dataset (selects field mode). Refused beside an auxiliary `rate_stream`. |
| `rate_stream` | `primary` | `primary` or a stream name of `data.aux_streams` with role `rate` (an auxiliary stream selects field mode by itself; explicit `primary` without `rate_var` is refused). |
| `rate_units` | *(unset)* | `s-1` or `d-1`. Required in field mode (primary or auxiliary); refused outside field mode. |
| `q10` | `1.0` | Finite real `> 0`. Scales `m0` by `q10 ** ((T - t_ref) / 10)` when `!= 1`. Refused `!= 1` in field mode. |
| `t_ref` | *(unset)* | Finite real (`degC`). Required when `q10 != 1`. |
| `temp_var` | `temp` | Non-empty variable name in the run's own dataset (read only when `q10 != 1`). Refused when explicitly set beside an auxiliary `temp_stream`. |
| `temp_stream` | `primary` | `primary` or a stream name of `data.aux_streams` with role `temp`. |
| `n0` | `1.0` | Finite real `> 0`. Start value of `bgc_n` on every slot when the seed file has no fifth column. |
| `retire_below` | *(unset)* | Finite real `> 0`. Proposes `(RETIRED, MORTALITY)` in `post_step` for step-start `ALIVE` particles whose post-decay `bgc_n < retire_below` (strict `<`). Refused in backward runs. |

- **Temperature units, missing samples, primary scalars, and scope:**
  - When `q10 != 1`, temperature `units` (from the primary dataset variable or
    auxiliary stream override) must be kelvin (`K`, `kelvin`, `Kelvin`,
    subtracting `273.15`) or Celsius (`degC`, `deg_C`, `degree_C`, `degrees_C`,
    `degree_Celsius`, `degrees_Celsius`, `celsius`, `Celsius`, `C`, `grad C`, offset
    `0.0`); missing or unknown units are refused before any output.
  - A rate field's factor comes from `rate_units` only. If the field (primary
    or auxiliary) has a `units` attribute of the other time unit (`d-1`, `1/d`,
    `day-1`, `1/day`, `d^-1`, `d**-1`, `day**-1` against `s-1`; `s-1`, `1/s`, `s^-1`, `s**-1` against `d-1`;
    surrounding spaces ignored), a run and `kelp info` warn, naming the
    variable or stream role, the attribute and the configured unit, which is
    used. A missing or any other attribute gives no warning.
  - Missing temperature or missing/negative rate samples give `m = 0` for that
    step (`0` is valid) and increment the 1-D `(trajectory,)` `int32` summary
    `bgc_invalid_rate_steps` (declared only when `q10 != 1` or in field mode;
    printed per leg as `bgc_traits: <total> particle-steps with an invalid
    <temperature|rate> sample so far, mortality 0 for them`).
  - A primary `temp_var` or `rate_var` is sampled once per step at the
    step-start position, depth (3-D), and time (same records and linear blend
    as the step-start velocity; single snapshot in discrete mode; on C-grid
    meshes the containing cell, linear in depth, [cgrid_modules.md](../cgrid_modules.md) §2), and is
    refused with `temporal_reconstruction: pchip` and on HEALPix pixel
    geometry (`docs/bgc_traits.md` §3).
  - Runs in 2-D and 3-D on `fesom2`, `fesom14`, `healpix` dual, and C-grid
    meshes (`mesh.nemo_grid: cgrid`, `mesh.type: mitgcm` / `oceananigans` / `mom6` / `icon` / `roms` / `lonlat_centre`; capability row `side_3d_bgc_traits`, with `roms` `side_terrain`, in
    3-D, [cgrid_modules.md](../cgrid_modules.md)), and in 2-D on `nemo` T-point, `fesomc` and `fvcom`; refused on
    3-D sigma meshes (`fesomc`, `fvcom`) and with `rk45`. Backward runs freeze `bgc_n` at start values
    (`BackwardPolicy.FREEZE_STATE`, `backward_frozen_modules`) when
    `retire_below` is unset, and are refused when `retire_below` is set.
    Combines freely with `buoyancy`, `dvm`, `biofouling`, `regulated_sinking`, `sea_ice`, `windage`, and `stokes`.
  - **Properties and global attributes:** declares `bgc_n` (`float64`, record
    scope, `initial_from="seed_weight"`, written per record wherever position
    is finite; under `numerics.output_float32: true` written as float32 while
    statistics still quantise float64 state), `bgc_m0` (drawn mode,
    `to_write=False`), and `bgc_invalid_rate_steps` (sampled modes, trajectory
    scope, `int32`). Global attributes: `bgc_traits_mode`, rate parameters
    (`bgc_traits_m0`, or `bgc_traits_m0_median`/`bgc_traits_m0_sigma_ln`, or
    `bgc_traits_rate_units` plus `bgc_traits_rate_var` or
    `bgc_traits_rate_stream`), `bgc_traits_q10`, temperature attributes when
    `q10 != 1` (`bgc_traits_t_ref`, `bgc_traits_temp_offset`, plus
    `bgc_traits_temp_var` or `bgc_traits_temp_stream`), `bgc_traits_n0`,
    `bgc_traits_n_init` (`seed_weight` | `n0`), and `bgc_traits_retire_below`
    when set.
- **Tests:** `tests/test_bgc_traits.py`, `tests/test_property_initial_from.py`,
  `tests/test_primary_passive.py`, and `tests/test_statistics_dynamic_weights.py`.

- **Module combinations:** not allowed with `modules.oil` (`bgc_n` and
  `oil_mass` both start from the seed file's one weight column) and with
  `modules.iceberg`; the run is refused.
