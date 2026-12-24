# Configuration: `numerics.diffusion` and `numerics.beaching`

> **Covers:** random walk, vertical mixing, stranding and resuspension.
> **Index of the guide:** [configuration.md](../configuration.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/core/config.py:DiffusionConfig`, `src/kelp/core/config.py:BeachingConfig`.

### 3.1 `numerics.diffusion`

`enabled: false` (default) is byte-identical to no diffusion at all.

| Key | Default | Meaning |
|---|---|---|
| `enabled` | `false` | Master switch. |
| `scheme` | `uniform` | `uniform` (constant Kh from this config), `em` (Euler–Maruyama with Itô drift correction, spatial Kh from the dataset), `m1` (Milstein; on spatially varying Kh it warns once — cross-derivative terms are not implemented, `em` is safer for general 2-D Kh). |
| `kh_zonal`, `kh_meridional` | `0.0` | Diffusivities in m^2/s, **`uniform` scheme only**. Must be >= 0. On node and element meshes (and in 2-D on side-velocity meshes), a kick over a coast ends the particle: every coast is a sink (with 100 m^2/s a third of a tracer within 30 km of a coast is gone after ten days) unless `beaching` closes it with `criteria: [on_failure]`, `resuspension: auto`, `min_wet_steps: 1` ([diffusion.md](../diffusion.md) Section 3). On side-velocity meshes (`nemo` `cgrid`, `mitgcm`) in 3-D, `kh_zonal` and `kh_meridional` must be equal (unequal values are refused), a kick into a dry cell or below the end cell's bed is rejected rather than absorbing, and a warning fires when `3 sqrt(2 Kh |dt|)` exceeds the shortest geometric side of the wet cells ([nemo.md](../nemo.md) Section 4b). |
| `var_kh_zonal`, `var_kh_meridional` | `null` (auto) | Dataset variable names for spatial Kh (`em`/`m1`). Auto-detection tries, in order: `Kh_zonal`, `kh_zonal`, `kh_x`, `Kh` (zonal) and `Kh_meridional`, `kh_meridional`, `kh_y` (meridional). An explicitly set name that is missing raises `KeyError`; with auto-detection and no match, diffusion Kh is simply absent. Node or element layout is auto-detected from dim names; both components must agree. NaN/Inf or negative values are rejected. **HEALPix carve-out**: the variables live on the FULL pixel axis of the same store and are compacted onto the wet nodes like u/v (`kh_layout` is always `node`); non-finite Kh at wet nodes is ZEROED with a one-time warning (it also perturbs the surrounding LSQ stencil — see docs/healpix.md §5b) instead of raising; negative Kh is rejected as everywhere. Under `mesh.rotation` use ISOTROPIC Kh (equal fields) — an unequal pair is applied along the ROTATED axes and warns once (docs/coordinate_frame.md §3). |
| `dres_m` | `null` (auto) | Central-difference offset in metres for Kh gradients. `null` → mesh-derived default (median element edge length, clipped to [100 m, 50 km]). |
| `seed` | `0` | Counter-based RNG seed, range `[0, 2⁶⁴)`. Fully deterministic and restart-safe. CLI `--seed` overrides. |
| `composition` | `split` | How the random kick combines with the deterministic step. **Resolved automatically — only one combination needs a manual value:** `uniform` + any integrator → `split`; `em`/`m1` + `euler` → `combined`; `em`/`m1` + `rk2`/`rk4` → you must explicitly set `composition: split_rk` (a pragmatic extension, not a rigorous SDE scheme), otherwise startup raises `NotImplementedError`. Any other override is rejected. |
| `kh_eval_position` | `end` | `split_rk` only: sample Kh at the `start` or `end` (post-RK position) of the step. |
| `az_enabled` | `false` | Vertical Az diffusion (TODO 2.2b): a split kick `Δz = ∂Az/∂z·|dt| + √(2·Az·|dt|)·ξ` with the mandatory Itô drift (kept in backward runs: the adjoint process) and **reflective** surface/bottom boundaries, applied after the deterministic step. Requires `enabled: true`, and is rejected together with `scheme: em`/`m1` — both checked at config load regardless of source (v1; for a vertical-only run leave the Kh values at 0). **3-D runs only** (2-D raises at startup when a source is set). Uses its own counter-RNG component, so results stay thread- and restart-independent. See [diffusion.md](../diffusion.md) §7. |
| `az_const` | `0.0` | Constant vertical diffusivity in m²/s (≥ 0), used when `var_az` is unset. Works with every reader and both vertical coordinate systems. `az_enabled: true` with `az_const: 0` and no `var_az` is fully dormant — byte-identical output, no guards, no extra attrs. |
| `var_az` | `null` | Dataset variable name for a 3-D `A_z` field (for example FESOM2 `Av`, or NEMO `votkeavt`, `avt`, `difvho`). Supported on **FESOM2 z-level** runs and **NEMO `cgrid` 3-D** runs; other readers (including NEMO `tpoint` and MITgcm) and sigma meshes fail before any output through `readers.check_az_source` (also in `kelp info` and `FlowSampler`), so use `az_const` there. On FESOM2, read node-based at the `nz` interfaces (same layout and `max_levels` trim as `w`; non-finite entries zeroed; `nz1` mid-layer variables rejected from metadata; multi-year exact-layout directories assemble `<var_az>.fesom.<year>.nc`). On NEMO `cgrid`, read at the W points (from `data.ncinput` or a `grid_W` file named in `data.ncinput_scalars`; non-W variables and missing values at wet interfaces above the sea floor in starting records are refused before output; linear to zero at each cell's floor, [nemo.md](../nemo.md) Section 4b). |
| `az_dt_sub_max` | `null` | The longest sub-step in seconds of the vertical `A_z` kick: `N_sub = ceil(\|dt\| / az_dt_sub_max)` kicks per step, in every 3-D run with the kick (inside the vertical column step when physics modules move particles vertically, where a module may ask for more). `null`: one kick per step. An `A_z` field with a mixed layer needs it at the usual `dt`: with 3600 s and no sub-steps four fifths of the particles left the upper 20 m of a test column, with 30 s it stayed even. Must be a real number (not a boolean; stored as `float`) at load; a run that reads it refuses non-finite values or values `<= 0` before any output. With modules that move particles vertically and the kick off it warns `"no effect"`. Part of the run and compatibility records when set and the kick runs. See [diffusion.md](../diffusion.md) §7. |
| `az_guard_f` | `null` -> `0.01` | Factor `f` of the bound `f * min 1/|A_z''|` of the kick's step, checked on every `A_z` record (`var_az`) a run reads (including the interface above every partial bottom cell on 3-D side-velocity meshes, where thin bottom cells often produce a short bound, [nemo.md](../nemo.md) Section 4b); a longer step draws one warning with the `az_dt_sub_max` to set. `0.01` leaves an error of about 1 % in a mixed layer, `0.1` 4 to 10 %. It changes the warning only. Must be a real number (not a boolean; stored as `float`) at load; a run that reads it refuses non-finite values or values outside `(0, 1]` before any output. Part of the run and compatibility records only when the vertical column step is active. See [diffusion.md](../diffusion.md) Section 7. |

3-D limitation: the `em` and `m1` schemes (compositions `combined` and
`split_rk`) are 2-D only; a 3-D run with either is refused before any output
and by `kelp info`. Only `uniform` (split) horizontal diffusion works in 3-D —
plus the vertical `az_*` kick above, which is 3-D-only.

### 3.2 `numerics.beaching`

`enabled: false` (default) is byte-identical to no beaching. When disabled,
the remaining keys are not even validated.

| Key | Default | Meaning |
|---|---|---|
| `enabled` | `false` | Master switch. |
| `criteria` | `[depth]` | Non-empty subset of `depth`, `coastal_element`, `on_failure`, `stochastic`; OR-combined. A single string is coerced to a list. `on_failure` strands a particle whose step left the mesh or failed beside its edge, at any depth; an open boundary of a regional mesh counts as edge ([beaching.md](../beaching.md) §2). |
| `depth_min` | `0.3` | Metres: beach a particle when the raw (unclamped) column height `H` drops below this. Must be > 0. |
| `use_eta` | `false` | Include the per-timestep sea level in `H = depth + eta` (tidal drying). **Requires an ssh/eta/zos (or `mode.var_eta`) variable in the dataset** — otherwise startup fails with `ValueError` (the FESOM2 reader would silently substitute zeros and hide all drying; for `fesom14` the message names the `zos` files to add to `data.ncinput`). |
| `dry_mask_var` | `null` | Node variable name: value > 0.5 means dry, ORed into the depth criterion. Probe-read at startup (missing → `ValueError`). Read internally each step; appears in output only if also listed in `mode.sample_vars`. With `mesh.type: fesom14` (whose reader opens only the variables a run consumes) the mask is opened as one more of them, like a sampled variable (2-D, or 3-D like the velocities) with the records of u; a mask no file holds is refused when the data are opened, naming this key. With `mesh.type: healpix` the mask may come from a store of `data.ncinput_scalars` (healpix.md [§2](mode.md)). |
| `zone_depth` | `null` → `2·depth_min` | Stochastic-beaching zone: water shallower than this counts as "near shore". |
| `t_beach` | `86400.0` | Seconds: stochastic criterion timescale, `P = 1 − exp(−|dt|/t_beach)` per step inside the zone. Must be > 0 when `stochastic` is enabled. |
| `resuspension` | `never` | `never` / `auto` (release when re-wetted) / `stochastic` (probabilistic release, always re-wet-gated) / `auto_or_stochastic`. |
| `rewet_hysteresis` | `0.1` | Metres above `depth_min` required to count as re-wetted (anti-flicker). |
| `min_wet_steps` | `1` | Consecutive wet steps required before auto release. Must be ≥ 1. |
| `t_resuspend` | `null` | Seconds: stochastic-release timescale. Required (> 0) for `stochastic` / `auto_or_stochastic`. |
| `seed` | `null` | RNG seed for beaching decisions; `null` → reuse `numerics.diffusion.seed`. |
