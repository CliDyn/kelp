# `modules.bgc_traits`

**For:** larvae, organisms, or super-individuals whose mass or individual count decays by mortality (with optional temperature dependence and dynamic statistics weights).

## Setup

`modules.bgc_traits` in 2-D or 3-D on the `default` and `side_3d_bgc_traits` module grids (`fesom2`, `fesom14`, `healpix` dual, 2-D `nemo` T-point, and 2-D or 3-D C-grid meshes, ROMS layers included; refused on 3-D sigma layers (FESOM-C, FVCOM) and `rk45`; primary scalar sampling refused with `pchip` and HEALPix pixel): pick one mortality source (`m0`, `m0_median` + `m0_sigma_ln` + optional `seed`, or `rate_var`/`rate_stream` + `rate_units: s-1 | d-1`), optional `q10` + `t_ref` + `temp_var`/`temp_stream` (kelvin or Celsius `units` attribute required), `n0` (or optional 5th seed column > 0 on every row for `bgc_n`), and optional `retire_below` (`RETIRED`/`MORTALITY`; refused backward, while without it backward freezes weights); pair with dynamic `statistics.weights: {property: bgc_n, quantum, max, units}` (refused on `regions`/`field_events`/`field_excursions`). Combines freely with `buoyancy`, `dvm`, `biofouling`, `regulated_sinking`, `sea_ice`, `windage`, and `stokes`; refused with `oil` (both take their start value from the one seed weight column) and with `iceberg`. Template: `examples/config_bgc_traits.yaml`; verify `Modules:` and `weights:` with `kelp info` (`docs/bgc_traits.md`, `docs/statistics/weights.md` §6.2, `docs/configuration/module_bgc_traits.md` §8.6)

## Keys

```yaml
modules:
  bgc_traits:                   # 2-D or 3-D: super-individual weight bgc_n decaying by mortality
    m0_median: 1.1574e-6        # s-1 (or m0, or rate_var / rate_stream with rate_units: s-1 | d-1)
    m0_sigma_ln: 0.5            # paired with m0_median (optional seed)
    q10: 2.0                    # optional Q10 scaling (default 1.0; refused != 1 in field mode)
    t_ref: 10.0                 # degC (required when q10 != 1)
    temp_var: temp              # variable of run's own output (K or degC), or temp_stream
    n0: 1.0                     # start weight when seed file has no fifth column
    retire_below: 1000.0        # optional RETIRED (MORTALITY) threshold (refused backward)
```

## Rules

2-D or 3-D on the `default` and
`side_3d_bgc_traits` capability rows (`fesom2`, `fesom14`, `healpix` dual,
2-D `nemo` T-point, and 2-D or 3-D C-grid meshes, ROMS layers included;
refused on 3-D sigma layers (FESOM-C, FVCOM) and `rk45`; primary scalar sampling also refused
with `pchip` and HEALPix pixel). Give **exactly one** mortality
source: constant `m0 >= 0` (`s-1`), drawn `m0_median > 0` + `m0_sigma_ln >= 0`
(optional `seed` in `[0, 2**64)`), or field `rate_var` (primary) /
`rate_stream` (auxiliary role `rate`, no `rate_var`) with required
`rate_units: s-1 | d-1` (refuses `q10 != 1`). Optional Q10 scaling (`q10 > 0`,
`t_ref` in °C, primary `temp_var` or aux `temp_stream`) requires a kelvin or
Celsius `units` attribute on temperature. `bgc_n` starts on every slot from
the optional fifth seed column (`> 0` on every row or none; mixed rows
refused) else `n0 > 0`; only `ALIVE` particles decay; `retire_below > 0`
proposes `RETIRED`/`MORTALITY` (refused backward, while without it backward
freezes weights); missing temperature or missing/negative rate gives `m = 0`
and increments `bgc_invalid_rate_steps`. Pairs with dynamic
`statistics.weights: {property: bgc_n, quantum, max, units}`. Template:
`examples/config_bgc_traits.yaml`. Full guide: `docs/bgc_traits.md`,
`docs/configuration/module_bgc_traits.md` §8.6.
