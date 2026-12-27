# Configuration: `modules.regulated_sinking`

> **Covers:** phytoplankton whose sinking speed follows the nutrients.
> **Index of the guide:** [configuration.md](../configuration.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/modules/regulated_sinking.py:RegulatedSinking`.

### 8.9 `modules.regulated_sinking` — nutrient-regulated phytoplankton sinking

Full guide (relaxation and logistic laws, equations, Richardson and Cullen
1995 parameter-synthesis caveat, DIN units and cadence, layer-crossing guards,
invalid samples, and output attributes): `docs/regulated_sinking.md`.

`regulated_sinking` (`kelp.modules.regulated_sinking`, built-in module id
`40`, version `"1"`) advances a per-particle sinking index `rs_s` in `[0, 1]`
once per step in `update_state` from the ambient dissolved inorganic nitrogen
(DIN, `mmol m-3`) held at the step start, computes
`rs_w = w_min + (w_max - w_min) * rs_s` (`m s-1`, positive down), and applies
`rs_w` as the sole vertical velocity inside the vertical column step.

```yaml
modules:
  regulated_sinking:
    law: relax                         # relax (default) | logistic
    w_min: 0.0                         # m/d, nitrate-replete (negative values rise)
    w_max: 1.1                         # m/d, nitrate-starved
    tau: 25.0                          # h
    k_n: 1.95                          # mmol m-3 (relax only)
    # n_dep: 0.5                       # mmol m-3 (logistic only)
    # tau_r: 24.0                      # h (logistic only)
    # s_floor: 0.009900990099009901    # 1/101 (logistic only)
    s0: 0.0                            # initial index at release in [0, 1]
    din_var: DIN                       # primary 3-D DIN, OR omit and set bgc_stream
    # din_units: mmol_m3               # optional override: mmol_m3 | mol_m3
    surface_outcome: clamp_alive       # required; only accepted value
    bed_outcome: to_retired            # required: clamp_alive | to_settled | to_retired
```

- **Keys, defaults, and valid values** (strict parser: unknown keys, keys of
  the other law, booleans in numeric fields, and non-finite numbers are
  refused with `modules.regulated_sinking: ...` before any range check):

| Key | Units | Default | Valid values and meaning |
|---|---|---|---|
| `law` | — | `relax` | `relax` or `logistic`. |
| `w_min` | `m d-1` | `0.0` | Finite `<= w_max` (positive down; negative rises; converted to `m s-1`). |
| `w_max` | `m d-1` | `1.1` | Finite `>= w_min` (converted to `m s-1`). |
| `tau` | h | `25.0` | Finite `> 0` (converted to s). |
| `k_n` | `mmol m-3` | `1.95` | Finite `> 0` (`relax` only; refused with `logistic`). |
| `n_dep` | `mmol m-3` | `0.5` | Finite `> 0` (`logistic` only; refused with `relax`). |
| `tau_r` | h | `24.0` | Finite `> 0` (converted to s; `logistic` only; refused with `relax`). |
| `s_floor` | — | `1/101` | Finite in `(0, 1)` (`logistic` only; refused with `relax`). |
| `s0` | — | `0.0` | Finite in `[0, 1]` (initial sinking index at release). |
| `din_var` | — | `DIN` | Non-empty primary variable name; refused when present beside `bgc_stream`. |
| `bgc_stream` | — | `null` | Name of a `data.aux_streams` entry (cannot be `"primary"`) providing role `din`. |
| `din_units` | — | `null` | `mmol_m3` (`1`) or `mol_m3` (`1e3`). Recognised attributes: `mmol/m3`, `mmol m-3`, `mmol m**-3`, `mmol m^-3` and the same with `mol`. |
| `guard` | `{layer_fraction: 0.5}` | `{layer_fraction: 0.5}` | Mapping with `layer_fraction` in `(0, 1]` (`w_max` is refused: the bound is `max(\|w_min\|, \|w_max\|)`). |
| `surface_outcome` | — | *(required)* | `clamp_alive` only (`to_surfaced` is refused). Under an ice shelf a rising cell is held on the base of the ice ([ice_shelves.md](../vertical/ice_shelves.md) §6.5). |
| `bed_outcome` | — | *(required)* | `clamp_alive`, `to_settled`, or `to_retired`. |
| `max_bgc_interval_s` | s | `432000.0` | Finite `> 0`. The run warns where DIN records are further apart (plus `60 s`, on the unshifted source stamps; [regulated_sinking.md](../regulated_sinking.md) §4). |

- **Scope, incompatibilities, and output:**
  - **3-D forward runs on z-levels or the layers of `roms` only** (`fesom2`, `fesom14`, `healpix` `dual`,
    and C-grid meshes `mesh.nemo_grid: cgrid`, `mesh.type: mitgcm` / `oceananigans` / `mom6` / `icon` / `roms` / `lonlat_centre`, row
    `side_3d_regulated_sinking` (ROMS: `side_terrain`), [cgrid_modules.md](../cgrid_modules.md); `euler`/`rk2`/`rk4`). Refused
    in 2-D, on FESOM-C sigma, on HEALPix `pixel`, with `rk45`, and in backward
    runs (`BackwardPolicy.REFUSE`). Primary `din_var` also refuses
    `temporal_reconstruction: pchip`. DIN must have a vertical dimension (2-D and
    `cf_latlon` stream fields are refused).
  - Refused with `modules.oil` (rule `oil_regulated`, regardless of
    `oil.vertical`), with `modules.iceberg` and with any other writer of `velocity.vertical`
    (`buoyancy`, `dvm`, `biofouling`; rule `vertical_regulated`). Allowed with
    `bgc_traits`, `sea_ice` with `mode: two_state` and the modules `windage` and `stokes`.
  - Does not read `data.ts_convention`.
  - Automatically emits `OuterGuard("layer crossing", ...)` and (with `A_z`
    enabled) a `"warn"` `SubstepGuard("layer crossing", ...)` from
    `w_bound = max(|w_min|, |w_max|)` whenever `w_bound > 0`; what the
    warning means: [running.md](../running.md), "Time step".
  - Writes record-scope `float64` properties `rs_s` and `rs_w` (`float32`
    under `output_float32: true`) and 1-D `(trajectory,)` `int32` counters
    `rs_invalid_din_steps` and `rs_layer_cross_steps` (unaffected by
    `output_float32`, printed as cumulative totals at leg end, persisted in
    restarts; 24 B per particle). Global attributes carry the
    `regulated_sinking_` prefix ([regulated_sinking.md](../regulated_sinking.md) §9).
- **Tests:** `tests/test_regulated_sinking_kernels.py`,
  `tests/test_regulated_sinking_config.py`, `tests/test_pair_rules_vertical.py`,
  `tests/test_primary_cadence.py`, `tests/test_field_has_depth.py`,
  `tests/test_regulated_sinking_runs.py`, and `tests/test_physics_ast.py`.
