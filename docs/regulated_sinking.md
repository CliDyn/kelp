# Regulated sinking (`modules.regulated_sinking`)

> **Covers:** nutrient-regulated sinking of phytoplankton cells in 3-D runs on z-levels, sigma layers, or the layers of `roms` (`kelp.modules.regulated_sinking`, module id `40`, `version = "1"`) — the relaxation and logistic laws, equations, published sources, and parameter-synthesis caveat; surface clamping and bed outcomes; DIN forcing variables, accepted units, and record-interval limit; layer-crossing guards and counters; invalid samples and trajectory counters; supported setups, module incompatibilities, backward refusal, output attributes, and `kelp info`.
> **Does not cover:** biofouling of microplastics (see `biofouling.md`), fixed-speed or water-dependent settling laws (see `buoyancy.md`), auxiliary stream clock and grid rules (see `aux_streams.md`), vertical column integration and `A_z` diffusion (see `vertical.md`, `diffusion.md`), or internal module-author contracts (see `dev/engine.md`).
> **Code:** `src/kelp/modules/regulated_sinking.py:RegulatedSinking`, `src/kelp/modules/regulated_sinking.py:rs_relax`, `src/kelp/modules/regulated_sinking.py:rs_logistic`, `src/kelp/modules/regulated_sinking.py:rs_w_term`, `src/kelp/engine/primary_cadence.py:check_primary_cadence` (authoritative implementation).
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

The `regulated_sinking` module (`kelp.modules.regulated_sinking`, built-in module id `40`, `version = "1"`) models phytoplankton cells (such as coastal diatoms) whose vertical sinking speed responds to the ambient dissolved inorganic nitrogen (DIN) concentration they encounter along their trajectory, motivated by Richardson and Cullen (1995).

Each particle carries a dimensionless sinking index `rs_s` (`s`) between `0` (nitrate-replete, near-neutral) and `1` (nitrate-starved, fastest sinking) and the corresponding sinking velocity `rs_w` (m s⁻¹, **positive down**):

```text
rs_w = w_min + (w_max - w_min) * rs_s
```

The module sets the entire vertical settling velocity of its particles inside the vertical column step (`vertical.md`) on top of ocean vertical advection `w` and any vertical `A_z` diffusion kick.

---

## 1. Quick-start configuration

Diatoms tracked in a 3-D FESOM2–REcoM run reading `DIN` from the run's own dataset (or from an auxiliary stream via `bgc_stream`):

```yaml
mode:
  Fdrift2D: false
  Fdrift3D: true
  time_dir: 1.0
data:
  ncinput: path/to/ocean_bgc_output       # unod, vnod, w, DIN
  inicloud: path/to/diatoms.dat           # lon lat depth [release_sec]
  time_averaging: mean
numerics:
  dt: 3600.0
  integrator: rk2
  uv_interp: barycentric
  w_interp: barycentric
  temporal_interp: true
modules:
  regulated_sinking:
    law: relax                            # relax (default) or logistic
    w_min: 0.0                            # m/d, nitrate-replete (negative values rise)
    w_max: 1.1                            # m/d, nitrate-starved
    tau: 25.0                             # h, relaxation / depletion timescale
    k_n: 1.95                             # mmol m-3 (relax law only)
    s0: 0.0                               # initial sinking index at release in [0, 1]
    din_var: DIN                          # default; or omit and set bgc_stream
    surface_outcome: clamp_alive          # required; only accepted value
    bed_outcome: to_retired               # required: clamp_alive, to_settled, or to_retired
```

---

## 2. Physical laws, equations, and caveats

At the start of each step (Stage 2, `update_state`), for every `ALIVE` particle, DIN is sampled once at the step-start position and time (`d = DIN * din_f` in `mmol m-3`) and held constant over the step of length `dt = |numerics.dt|`. Both laws integrate analytically over `dt` for constant DIN, so the index `rs_s` needs no inner sub-stepping and is independent of `dt` when DIN is constant. The updated `rs_w` from the end-of-step `rs_s` is then held constant across the vertical column step.

### 2.1 Relaxation law (`law: relax`, default)

The index relaxes exponentially with timescale `tau` (h in configuration, converted to s) towards a Monod-form equilibrium target `s_eq` with half-saturation `k_n` (`mmol m-3`, default `1.95` from Richardson and Cullen's growth half-saturation `K_s`):

```text
s_eq  = k_n / (k_n + max(d, 0))
s_new = s_eq + (s - s_eq) * exp(-dt / tau)
```

Negative finite DIN values are treated as `0` (`s_eq = 1`, depleted).

### 2.2 Logistic law (`law: logistic`)

The logistic law transcribes the sigmoid depletion response of Richardson and Cullen (1995), Eq. 3, paired with exponential recovery when nitrate is resupplied:

```text
s_pos = max(s, s_floor)
if d < n_dep:    # nitrate-depleted
    s_new = 1 / (1 + ((1 - s_pos) / s_pos) * exp(-dt / tau))
else:            # nitrate-replete (d >= n_dep, including d == n_dep)
    s_new = s_floor + (s_pos - s_floor) * exp(-dt / tau_r)
```

With the defaults `s_floor = 1 / 101` (matching `1 / (1 + 100)` at depletion in Richardson and Cullen's Eq. 3), `tau = 25 h`, and `s0 = 0` (raised to `s_floor` on the first step with a valid DIN sample, in depleted and in replete water), `rs_s` reaches `10 %` at `tau * ln(100 / 9) = 60.2 h` and `50 %` at `tau * ln(100) = 115.1 h`, reproducing Richardson and Cullen's reported ~`62 h` and `115 h`. Recovery uses `tau_r = 24 h` (based on Richardson and Cullen's observation that cellular ratios recover within `1`–`2 d` of nitrate resupply). The depletion threshold `n_dep = 0.5 mmol m-3` is a configuration threshold rather than a published constant from that study.

### 2.3 Parameter-synthesis caveat and what the model leaves out

- **Synthesis of two different quantities:** Richardson and Cullen (1995) fitted `T_s = 25 h` to the specific loss rate of chlorophyll from a tank's surface layer (`W_s = 0.22 d-1`, their Eq. 3), whereas `w_max = 1.1 m d-1` is a Stokes speed calculated from batch-culture carbohydrate composition, which those authors explicitly caution should be regarded as a relative change rather than an absolute cell sinking speed. Pairing `tau = 25 h` with `w_max = 1.1 m d-1` is therefore a model synthesis rather than a single published parameter set; adjust `w_min`, `w_max`, and `tau` to your species and experiment.
- **Step-averaged speeds:** Gemmell et al. (2016) observed large centric diatoms alternating rapid sinking bursts with near-zero sinking on timescales of seconds. `rs_w` represents a mean sinking velocity over ocean-tracker time steps (minutes to hours), not individual sub-second bursts.
- **Omitted processes:** carbohydrate ballasting with accumulated light history (White et al. 2006) is not included in this version, nor are cell division, grazing, aggregation, or two-way feedback onto the DIN field.

---

## 3. Surface clamping and bed outcomes

- **`surface_outcome` must be `clamp_alive`.** Setting `surface_outcome: to_surfaced` is refused (`surface_outcome: to_surfaced; a cell at the surface keeps its sinking index and sinks again, so it is held there alive; valid: clamp_alive`). Keeping a rising cell (`w_min < 0`) `ALIVE` at the column top lets `update_state` keep integrating its sinking index so it sinks back into the interior once nitrate depletes.
- **`bed_outcome`** may be `clamp_alive` (stays `ALIVE` on the bed), `to_settled` (`SETTLED` / `BOTTOM_HIT`, index and velocity frozen), or `to_retired` (`RETIRED` / `BOTTOM_HIT`, terminal).

---

## 4. DIN forcing, units, and interval of the records

DIN is read either from the run's primary dataset (`din_var`, default `"DIN"`) or from role `din` of an auxiliary stream (`bgc_stream`, e.g. `NO3` in NEMO–PISCES or `DIN` in FESOM2–REcoM). Unlike `biofouling`, `regulated_sinking` does not read temperature, salinity, or `data.ts_convention`.

- **3-D field required:** DIN must have a vertical dimension. A 2-D surface DIN map, a `level: top` stream role, or any `cf_latlon` stream role is refused before any output and in `kelp info` (`din (<source>) has no vertical dimension; the module samples it at the particle's depth and does not spread a surface or column field over the water column; valid: a 3-D variable`).
- **Accepted units:** `mmol/m3`, `mmol m-3`, `mmol m**-3` and `mmol m^-3` (factor `1.0`) or the same four forms with `mol` (factor `1e3`) are recognised automatically from the `units` attribute. Any other or missing `units` attribute is refused unless `din_units` is set to `mmol_m3` (`1.0`) or `mol_m3` (`1e3`). On an auxiliary stream whose `din` role sums multiple variables, all members must agree in units unless the stream role sets `units:` (checked even when `din_units` is set).
- **Interval of the records (`max_bgc_interval_s`):** where DIN records are further apart than `432000.0 s` (the default, `5 days`, with a `60 s` tolerance), `kelp info` and the run give a warning, and the run goes on with DIN interpolated linearly in time. The interval is measured on the unshifted source timestamps over the records each realization reads (including the cycle seam under `time.on_exhausted: cycle`, and in `kelp info`). Monthly DIN smooths single blooms in time; a higher `max_bgc_interval_s` silences the warning. Any value other than `432000.0` is recorded as `regulated_sinking_max_bgc_interval_s`.

---

## 5. Layer-crossing guards and counter

Because `rs_w` is bounded by `w_bound = max(|w_min|, |w_max|)` (in `m s-1`), preflight automatically computes the layer-crossing bound `guard.layer_fraction * dz_min / w_bound` whenever `w_bound > 0` and `dz_min` is finite:

- It emits an `OuterGuard("layer crossing", ...)` warning if `|numerics.dt|` exceeds that bound.
- When vertical `A_z` diffusion is enabled, it also emits a `"warn"` `SubstepGuard("layer crossing", ...)` against `dt_sub`.
- When `w_min = w_max = 0`, no guard is emitted and `regulated_sinking_guard_w_max = 0.0`.

During the run, every `ALIVE` particle-step with `|rs_w| * |dt| > guard.layer_fraction * layer_dz` (strict inequality, default `layer_fraction = 0.5`) increments `rs_layer_cross_steps`. If `rs_layer_cross_steps` is large, **shorten `numerics.dt`** so particles do not cross a large fraction of a model layer on one step-start DIN sample; raising `N_sub` does not re-sample DIN within a step and does not reduce `rs_layer_cross_steps`. What a step over several layers does to the result, and how to test it: [running.md](running.md), "Time step".

---

## 6. Configuration keys

All keys live under `modules.regulated_sinking`. Unknown keys, keys belonging to the other law, booleans in numeric fields, and non-finite numbers are refused before any range check.

| Key | Units | Default | Valid range / values |
|---|---|---|---|
| `law` | — | `relax` | `relax`, `logistic` |
| `w_min` | `m d-1` | `0.0` | Finite, `<= w_max` (positive down; negative rises; converted to `m s-1`) |
| `w_max` | `m d-1` | `1.1` | Finite, `>= w_min` (converted to `m s-1`) |
| `tau` | h | `25.0` | `> 0` (converted to s; relaxation timescale in `relax`, depletion timescale in `logistic`) |
| `k_n` | `mmol m-3` | `1.95` | `> 0` (`relax` only; refused with `law: logistic`) |
| `n_dep` | `mmol m-3` | `0.5` | `> 0` (`logistic` only; refused with `law: relax`) |
| `tau_r` | h | `24.0` | `> 0` (converted to s; `logistic` only; refused with `law: relax`) |
| `s_floor` | — | `1/101` | `(0, 1)` (`logistic` only; refused with `law: relax`) |
| `s0` | — | `0.0` | `[0, 1]` (initial sinking index at release) |
| `din_var` | — | `DIN` | Non-empty variable name on the primary dataset; refused when present beside `bgc_stream` (even if set to `"DIN"`) |
| `bgc_stream` | — | `null` | Name of a `data.aux_streams` entry providing role `din` (cannot be `"primary"`) |
| `din_units` | — | `null` (from `units` attribute) | `mmol_m3`, `mol_m3` |
| `guard.layer_fraction` | — | `0.5` | `(0, 1]` (fraction of `layer_dz` defining `rs_layer_cross_steps` and layer guards) |
| `surface_outcome` | — | *(required)* | `clamp_alive` only |
| `bed_outcome` | — | *(required)* | `clamp_alive`, `to_settled`, `to_retired` |
| `max_bgc_interval_s` | s | `432000.0` | `> 0`; the run warns where DIN records are further apart (plus `60 s`, §4) |

---

## 7. Invalid samples, per-particle outputs, and trajectory counters

When the step-start DIN sample is non-finite (`din_ok == 0`), `rs_s` is held at its value from the previous step, `rs_w` is computed from that held index (`w_min + (w_max - w_min) * rs_s`), and `rs_invalid_din_steps` increments by `1`. Layer crossing (`rs_layer_cross_steps`) is still tested on `rs_w` for that step.

Near the bed no sample is lost: below the mid-depth of a node's last wet layer the value of that layer holds, whatever the store has below the bed (`docs/field_sampling.md` §2, "The scalars a module reads"), with `din_var` as with `bgc_stream` (on a side-velocity C-grid mesh, the containing cell's lowest wet layer holds at the bed, `docs/cgrid_modules.md`). A wet layer without data stays missing and is counted.

`regulated_sinking` declares two record-scope `float64` properties (`to_write=True`, `restart=True`, written as `float32` under `numerics.output_float32: true`) and two 1-D `(trajectory,)` `int32` trajectory-scope counters (`to_write=True`, `restart=True`, unaffected by `output_float32`):

- **Record variables:** `rs_s` (`1`, initial `s0`) and `rs_w` (`m s-1`, positive down, initial `w_min + (w_max - w_min) * s0`), finite wherever the recorded position is finite and `NaN` when `NOT_RELEASED` or past `EXPIRED`.
- **1-D trajectory counters:** `rs_invalid_din_steps` and `rs_layer_cross_steps` (initial `0`, units `"1"`), stored in the trajectory NetCDF or Zarr store, persisted in checkpoints (`restart_extra_*`), continued across `--resume` legs, and concatenated by `utils/concat_trajectories.py`.
- **Run-log summary:** at the end of every leg, the run log prints the 64-bit cumulative sums so far:

```text
regulated_sinking: <N> particle-steps with an invalid DIN sample so far (index held), <M> with a layer crossing so far
```

Total per-particle state is `24` bytes (all carried in restarts; no random draws, so sharded, resumed, and multi-threaded runs match the uncut run bit for bit).

---

## 8. Supported setups, module combinations, and backward runs

- **3-D only:** requires `mode.Fdrift3D: true` on `fesom2`, `fesom14`, `fesomc`, `fvcom` (row `sigma_nodes`), `healpix` (`mesh.healpix_geometry: dual`), or a side-velocity C-grid mesh (`mesh.nemo_grid: cgrid`, `mesh.type: mitgcm`, `oceananigans`, `mom6`, `icon`, `roms` or `lonlat_centre`, capability row `side_3d_regulated_sinking`, with `roms` `side_terrain`, `docs/cgrid_modules.md`) with `euler`, `rk2`, or `rk4`.
  - Refused in 2-D (capability row `regulated_sinking_2d`) and on HEALPix `pixel` geometry: it is 2-D only, so a 2-D run is refused for that reason, and a 3-D configuration asking for it is refused because a once-per-step sample of the run's own output, or a `healpix` stream, needs the dual geometry.
  - Refused with `numerics.integrator: rk45` (row `rk45`).
  - When reading `din_var` from the primary dataset, `numerics.temporal_reconstruction: pchip` is refused. `time.on_exhausted: cycle` is allowed with either source (checking the cycle seam); `bgc_stream` repeats with the ocean ([aux_streams/repeating.md](aux_streams/repeating.md)).
- **Incompatible modules:**
  - Refused with **`modules.oil`** (rule `oil_regulated`, regardless of `oil.vertical`): an oil particle starts at the surface as a slick rather than a cell in the water column.
  - Refused with any other writer of `velocity.vertical` — **`modules.buoyancy`**, **`modules.dvm`**, and **`modules.biofouling`** (rule `vertical_regulated`): `regulated_sinking` sets the complete vertical sinking speed from the nitrate history, so a second vertical velocity cannot be added to it. `modules.tides` is allowed: its vertical speed is that of the water, which carries the cell along.
  - Refused with **`modules.iceberg`**: every particle of such a run is a berg.
  - Compatible with `modules.bgc_traits` (writes no vertical velocity) and horizontal `velocity_add` modules (`windage`, `stokes`, subject to their own run scope).
- **Backward runs (`mode.time_dir < 0`) are refused** before any output and in `kelp info` (`BackwardPolicy.REFUSE`), because `rs_s` integrates the forward nitrate history along the trajectory.

---

## 9. Global attributes and `kelp info`

Every trajectory store carries shard-invariant `regulated_sinking_*` global attributes: `regulated_sinking_law`, `regulated_sinking_w_min`, `regulated_sinking_w_max` (`m d-1`), `regulated_sinking_tau` (`h`), either `regulated_sinking_k_n` (`relax`) or `regulated_sinking_n_dep`, `regulated_sinking_tau_r`, and `regulated_sinking_s_floor` (`logistic`), `regulated_sinking_s0`, either `regulated_sinking_din_var` or `regulated_sinking_bgc_stream`, `regulated_sinking_din_factor`, `regulated_sinking_guard_w_max` (`m s-1`), `regulated_sinking_guard_layer_fraction`, `regulated_sinking_surface_outcome`, `regulated_sinking_bed_outcome`, `regulated_sinking_n_sub`, `regulated_sinking_dt_sub_s`, `regulated_sinking_dz_min_m`, and `regulated_sinking_max_bgc_interval_s` whenever it differs from `432000.0`.

In `kelp info`, the `Modules:` block lists `output: rs_s, rs_w`, `per trajectory: rs_invalid_din_steps, rs_layer_cross_steps`, `backward: refuse`, and a preflight summary line:

```text
  modules.regulated_sinking: law relax, w 0 .. 1.1 m/d, tau 25 h, k_n 1.95, s0 0; din DIN (factor 1.0); guard w_max 1.27315e-05 m/s, layer_fraction 0.5
```

---

## 10. References

- Gemmell, B. J., Oh, G., Buskey, E. J., & Villareal, T. A. (2016). Dynamic sinking behaviour in marine phytoplankton: rapid changes in buoyancy may aid in nutrient uptake. *Proceedings of the Royal Society B: Biological Sciences*, 283, 20161126. https://doi.org/10.1098/rspb.2016.1126
- Richardson, T. L., & Cullen, J. J. (1995). Changes in buoyancy and chemical composition during growth of a coastal marine diatom: ecological and biogeochemical consequences. *Marine Ecology Progress Series*, 128, 77-90. https://doi.org/10.3354/meps128077
- White, A. E., Spitz, Y. H., & Letelier, R. M. (2006). Modeling carbohydrate ballasting by *Trichodesmium* spp. *Marine Ecology Progress Series*, 323, 35-45. https://doi.org/10.3354/meps323035
