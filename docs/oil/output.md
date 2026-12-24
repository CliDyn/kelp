# Oil: output, counters, `kelp info`

> **Covers:** the counters of each trajectory and the validity of samples, the written properties, `kelp info`, and global attributes.
> **Index of the guide:** [oil.md](../oil.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/modules/oil.py:Oil`.

## 5. Trajectory counters and sample validity

Every `oil` run declares nine 1-D `(trajectory,)` `int32` summary variables
(unaffected by `numerics.output_float32: true`, checkpointed in restarts, merged
across shards by `utils/concat_trajectories.py`, and summed in 64 bits on the
per-leg summary line in the run log). Counters belonging to disabled processes
stay `0`.

| Counter | Hook | Counts (per particle-step) |
|---|---|---|
| `oil_n_entrained` | `post_resolve` | `SURFACED` / `SURFACE_HIT` at step start resolved to `ALIVE` (entrainment proposal won; a proposal that lost to beaching is not counted). |
| `oil_n_surfaced` | `post_resolve` | `ALIVE` at step start resolved to `SURFACED` / `SURFACE_HIT`. |
| `oil_n_beached` | `post_resolve` | `ALIVE` or `SURFACED` at step start resolved to `BEACHED`. |
| `oil_n_ts_invalid` | `update_state` | `SURFACED` or `ALIVE` at step start with an unusable temperature or salinity sample (`temp_ok == 0`, `salt_ok == 0`, or `salt < 0`). |
| `oil_n_wind_invalid` | `update_state` | `SURFACED` at step start with an unusable wind sample when a Stage-2 wind process is active (entrainment, `medslik`, `fractions`, or `emulsification`). |
| `oil_n_sea_state_invalid` | `post_resolve` | `SURFACED` at step start with entrainment on and an unusable sea state (`oil_sea_ok == 0`): missing or invalid waves. With `jonswap_from_wind` a wind too weak for waves is a calm sea and is not counted, and missing wind is counted in `oil_n_wind_invalid` only. The ice and exit rules below apply. |
| `oil_n_ice_invalid` | `post_resolve` | `SURFACED` at step start with `ice_ramp: true` and resolved status not `OUTSIDE`, where the step-end ice sample has no valid concentration (`ice_conc_ok == 0`) or has `ice_conc > 0.3` with an all-masked velocity stencil (`ice_end_all_masked != 0`). |
| `oil_n_not_lighter` | `update_state` | `SURFACED` at step start with entrainment on and usable T/S where `rho_o >= rho_w`. |
| `oil_n_below_pour_point` | `update_state` | `SURFACED` at step start with an oil record and usable T/S where `T < pour_c`. |

**Important details on the ice and sea-state counters:**

- **Open-water wording with ice:** both `oil_n_ice_invalid` and
  `oil_n_sea_state_invalid` use the ice sample evaluated at the **end of the
  step**, at the particle's end position (whereas the ice lock itself evaluates
  the ice field at each RK stage). In open water (`ice_conc <= 0.3`), a masked
  ice velocity is normal and is not counted in `oil_n_ice_invalid`. Under sea
  ice (`ice_conc_ok != 0` and `ice_conc > 0` at the end of the step), wave
  archives often mask wave parameters; such missing sea-state samples are
  expected under ice and are **not** counted in `oil_n_sea_state_invalid`
  (only open-water steps with `ice_conc_ok == 0` or `ice_conc <= 0` are
  counted).
- **Slicks leaving the domain with an unusable sea state:** a slick particle
  that exits the domain (`status == OUTSIDE`) during a step in which its
  step-start sea state was unusable **is counted** in `oil_n_sea_state_invalid`
  in runs without `ice_ramp` (where the sea state is evaluated without needing
  a step-end ice sample), and **is not counted** in runs with `ice_ramp: true`
  (because an `OUTSIDE` particle has no step-end position on the mesh at which
  to check whether it was in open water or under ice).

The per-leg summary line printed to the run log has the form:

    oil: entrained <a>, surfaced <b>, beached <c>; invalid samples (particle-steps so far): temperature or salinity <d>, wind <e>, sea state <f>, ice <g>; oil not lighter than the water <h>; below the pour point <i>

## 7. Properties, `kelp info`, and global attributes

**Per-particle properties:**

- *Written record properties (`(trajectory, time)`, `float64`, or `float32`
  under `numerics.output_float32: true`):* `oil_mass` (`kg`), `oil_mass_evap`
  (`kg`), `oil_f_evap` (`1`), plus `oil_d` (`m`, with entrainment), `oil_y`
  (`1`), `oil_rho` (`kg m-3`), `oil_mu` (`Pa s`) with a record, and — with
  `evaporation: fractions` and `write_fractions: true` — the seven volatile
  boiling-point fractions `oil_c1` to `oil_c7` (`1`, mass of each fraction over
  the released oil mass, numbered from the lightest, starting at the record's
  initial fractions `w_1` to `w_7`, `long_name`: `"mass of the oil that boils
  near <Tb> K over the released mass"`).
- *Internal record properties (`to_write=False`, `restart=True`):* `oil_q0`
  (`int64`), plus with entrainment `oil_w`, `oil_q_ent`, `oil_hs`, `oil_d50`,
  `oil_d_o` (`float64`) and `oil_sea_ok` (`int8`), and with `evaporation:
  fractions` and `write_fractions: false` (default) `oil_c1` to `oil_c7`
  (`float64`, +56 bytes per particle whether written or not).
- *Written trajectory summaries (`(trajectory,)`, `int32`):* the nine counters in
  §5.

**`kelp info`:** under `Modules:` prints the module declaration (`properties:`,
`output:`, `per trajectory:`, `writes:`, `backward:`, `capability:`), followed
by `modules.oil:` preflight notes showing the oil properties or derived record
summary (`rho15`, `mu15`, `sigma_ow`, `Y_max`, `F_bull`, pour point, `%D` for
`fingas_log`, and their sources), with `evaporation: fractions` a line
`fractions: 7 to <high_c> degC, residue <pct> %` (plus a note when the last
distillation cut is below 250 degC and below 100 %, stating that the rest of the
oil is counted as not evaporating), the mass quantum and maximum (in kg and
quanta, plus seed-mass range), the active processes (evaporation, entrainment and
sea state, rise law, wind drag and attribution, ice ramp), and `sub-steps` when
`vertical: true`.

**Global attributes** (written to trajectory output; switches are `"on"` or
`"off"`): `oil_form` (`properties` | `record`), `oil_evaporation`, `oil_f_max`
(`fingas_log` and `medslik` only; absent for `fractions` and `none`),
`oil_pct_d` and `oil_pct_d_source` (`fingas_log`), `oil_p0_bar` and
`oil_film_m` (`medslik`), `oil_fractions_tb_k` (7-tuple of bin midpoint boiling
points in K), `oil_fractions_w` (7-tuple of initial volatile mass fractions),
`oil_residue` (non-evaporating mass fraction `w_res`), `oil_film_m`, and
`oil_slick_diam_m` (`fractions`), `oil_vertical`, `oil_entrainment`,
`oil_sea_state` and either `oil_fetch_m` (`jonswap_from_wind`) or
`oil_wave_period_role` (`waves`), `oil_sigma_log10`, `oil_rise_law` (with
entrainment), `oil_windage`, `oil_windage_stokes_attribution` (with `stokes`),
`oil_ice_ramp`, `oil_ice_ramp_limits` (`(0.3, 0.8)`) and `oil_kh_scale` (`1.0`,
with `ice_ramp`), `oil_mass_quantum_kg`, `oil_mass_max_kg`,
`oil_particle_mass_kg` (without seed weights), `oil_max_forcing_interval_s`
(when reading wind or waves), `oil_dt_vert_s` and `oil_n_sub` (with
`vertical`), `oil_temp_offset`, `oil_ts_convention` (`teos10` only),
`oil_sigma_ow`, `oil_entrainment_caveat` (with entrainment); without a record
`oil_rho_kgm3` and `oil_mu_pas`; with a record `oil_record`,
`oil_record_sha256`, `oil_record_product_type`, `oil_record_api`,
`oil_density_fit`, `oil_viscosity_fit`, `oil_density_fit_source`, `oil_viscosity_fit_source`, `oil_rho15`, `oil_mu15`, `oil_y_max`,
`oil_y_max_source`, `oil_f_bull`, `oil_f_bull_source`, `oil_pour_point_c` (when the record gives one), and
`oil_emulsification`.
