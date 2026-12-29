# Configuration: `modules.sea_ice`

> **Covers:** particles carried by sea ice.
> **Index of the guide:** [configuration.md](../configuration.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/modules/sea_ice.py:SeaIce`.

### 8.3 `modules.sea_ice` — particles carried by sea ice

Full guide (masked interpolation, two-state rules and velocity lock, clock and
cadence rules, concentration units, vector frame, HEALPix wet mask and open
water, diagnostics, caveats, and refusals): `docs/sea_ice.md`.
Ready templates: `examples/config_sea_ice_fesom2.yaml`,
`examples/config_sea_ice_healpix.yaml`, and
`examples/config_sea_ice_two_state.yaml`.

`sea_ice` (`kelp.modules.sea_ice`, built-in module id `34`, version `"3"`)
supports two modes:

- **`mode: pure`** (default; 2-D only, horizontal diffusion off, `fesom2` node
  mesh, `fesom14`, `fvcom`, `healpix` dual mesh, or C-grid side meshes `nemo` `cgrid` / `mitgcm`,
  [sea_ice/cgrid.md](../sea_ice/cgrid.md) §14): particles drift with the primary
  sea-ice velocity (`mode.var_u` / `mode.var_v`, e.g. `uice` / `vice`, `siu` /
  `siv`, `SIuice` / `SIvice`), masked where `conc_var < conc_floor`, and retire
  when the ice under them disappears, with optional coastal `LANDFAST`
  anchoring, `year_class`, and `diagnostics: true`.
- **`mode: two_state`** (2-D or 3-D, `fesom2`, `fesom14`, `fvcom`, `healpix` dual mesh, or C-grid side meshes `nemo` `cgrid` /
  `mitgcm`, [sea_ice/cgrid.md](../sea_ice/cgrid.md) §14; diffusion off or
  `uniform` with `split`, in 3-D also `hastings1970` with `split`, and in 2-D RK2/RK4 runs on node meshes also `em`/`m1`
  with `split_rk` except `fesom14`): ocean velocity is the primary field and sea-ice velocity
  (`u`, `v`) and concentration (`conc`) come from a `data.aux_streams` stream
  on the run's own mesh (`reader: fesom2`, `fesom14`, `fvcom`, `healpix`, `nemo`, or `mitgcm`).
  Particles drift with the ocean in water, freeze into the ice when
  concentration reaches `A_in` (moving with the masked ice velocity at every
  integrator stage with no horizontal diffusion, staying at the surface, and
  discarding windage/Stokes terms), and release back into the ocean when
  concentration falls below `A_out`.

```yaml
# Pure sea-ice mode (2-D)
modules:
  sea_ice:
    mode: pure
    conc_var: a_ice          # concentration variable (fraction or percent)
    # conc_units: "1"        # "1" | "%", needed only where the files hold no ice at all
    conc_min: 0.15
    min_ice_free_steps: 1
    landfast: true           # optional
    year_class: true         # optional
    # diagnostics: true      # optional (+ thickness_var or volume_var)
```

```yaml
# Two-state sea-ice mode (2-D or 3-D z-level; requires data.aux_streams.ice)
modules:
  sea_ice:
    mode: two_state
    stream: ice              # data.aux_streams entry (reader: fesom2 | fesom14 | fvcom | healpix | nemo | mitgcm; u, v, conc)
    conc_floor: 0.01
    A_in: 0.40
    A_out: 0.15
    n_in: 1
    N_out: 1
    N_res_water: 1           # residence in steps: T_res = N_res * |dt|
    N_res_ice: 1
    # z_entrain: null        # 3-D only: deepest entry (m); null = first layer interface
    # H_entrain: null        # optional bed-depth gate (m)
    # z_release: 0.0         # 3-D only: release depth (m), clamped to local bed
    initial_state: water     # water | ice
    backward: refuse         # refuse | symmetric
    # landfast: true
    # diagnostics: true      # optional (+ thickness_source: thickness | volume)
    # counts: true           # optional: per-particle switch counts
```

All concentration thresholds are fractions of 1 regardless of whether the
input files store fractions or percentages. Strict parser: an unknown key, a
key belonging to the other mode, a wrong type, a `bool` for a number, or a
non-finite number is refused with `"modules.sea_ice: ..."` before any output
and in `kelp info`.

**Keys of `mode: pure`:**

| Key | Default | Valid | Refusal |
|---|---|---|---|
| `mode` | `pure` | `pure`, `two_state` | other values: `mode: '<x>'; valid: pure, two_state` |
| `conc_var` | required | non-empty string | missing: `conc_var is required: name the concentration variable (e.g. a_ice, avg_siconc)` |
| `conc_units` | *(not set)* | `"1"` (fraction), `"%"` | `conc_units: <v>; valid: "1" (a fraction) or "%"`. Read only where the first file holds no ice; otherwise the values decide and a contradiction warns. |
| `conc_floor` | `0.01` | `0 < conc_floor <= conc_min` | the range, with both values |
| `conc_min` | `0.15` | `conc_floor <= conc_min < 1` | the range, with both values |
| `min_ice_free_steps` | `1` | integer `>= 1` | `an integer >= 1` |
| `landfast` | `false` | `true` / `false` | - |
| `u_fast` | `0.01` m/s | finite, `> 0` | set with `landfast: false`: `has no effect without landfast: true` |
| `A_fast` | `0.85` | `conc_min <= A_fast < 1` | the same |
| `n_fast` | `null`: `ceil(7 d / \|dt\|)` | integer `>= 1` or `null` | the same |
| `release_steps` | `1` | integer `>= 1` | the same |
| `landfast_gate` | `coastal_element` | `coastal_element`, `depth`, `none` | the same; `depth` on a mesh without bathymetry (every depth `<= 0`) refused at preflight |
| `depth_max` | `25.0` m | finite, `> 0` | the same; set without `landfast_gate: depth` refused |
| `year_class` | `false` | `true` / `false` | - |
| `diagnostics` | `false` | `true` / `false` | - |
| `thickness_var` | `null` | non-empty string or `null` | set without `diagnostics: true`: `thickness_var has no effect without diagnostics: true`; set with `volume_var` refused |
| `volume_var` | `null` | non-empty string or `null` | set without `diagnostics: true`: `volume_var has no effect without diagnostics: true`; set with `thickness_var` refused |

**Keys of `mode: two_state`:**

| Key | Default | Valid | Refusal |
|---|---|---|---|
| `stream` | required | name of a `data.aux_streams` entry (`fesom2`, `fesom14`, `healpix`, `nemo`, `mitgcm`, or `fvcom`, matching the run's mesh) with roles `u`, `v`, `conc` | missing: `stream is required in mode: two_state; valid: the name of a data.aux_streams entry with the roles u, v and conc` |
| `conc_floor` | `0.01` | `0 < conc_floor <= A_out` | `conc_floor <v> is above A_out <v>; valid: 0 < conc_floor <= A_out` |
| `A_in` | `0.40` | `A_out <= A_in < 1` | `A_in <v> is below A_out <v>; valid: conc_floor <= A_out <= A_in < 1`; `A_in == A_out` emits a `UserWarning` |
| `A_out` | `0.15` | `conc_floor <= A_out <= A_in` | see `conc_floor` and `A_in` |
| `n_in`, `N_out`, `N_res_water`, `N_res_ice` | `1` | integer `>= 1` (in steps; `T = N * \|dt\|`) | `<key>: <v>; valid: an integer >= 1` |
| `z_entrain` | `null` (`mesh.z_levels[1]` in 3-D) | finite `>= 0` (m, positive down) or `null` | refused in 2-D: `z_entrain is a depth and this run is 2-D; valid: leave it out (every particle is in the entrainment window)`; on sigma layers and layers that follow the bottom it must be given ([sea_ice/two_state.md](../sea_ice/two_state.md)) |
| `H_entrain` | `null` | finite `> 0` (m) or `null` | refused at preflight on a mesh with every depth `<= 0` |
| `z_release` | `0.0` | `0 <= z_release <= z_entrain` (m, clamped to bed `min(z_release, z_bot)`) | deeper than `z_entrain`: `z_release <v> is deeper than z_entrain <v>; valid: 0 <= z_release <= z_entrain (metres, positive down)`; refused in 2-D when explicitly set |
| `initial_state` | `water` | `water`, `ice` | `initial_state: '<v>'; valid: water, ice` |
| `backward` | `refuse` | `refuse`, `symmetric` | other values: `backward: '<v>'; valid: refuse, symmetric (a frozen state is an ocean-only or pure-ice run)`; backward run with `refuse` refused at preflight |
| `landfast`, `u_fast`, `A_fast`, `n_fast`, `release_steps`, `landfast_gate`, `depth_max` | as in `pure` | as in `pure`, with `A_out <= A_fast < 1` | as in `pure` |
| `diagnostics` | `false` | `true` / `false` | - |
| `thickness_source` | `null` | `thickness`, `volume`, or `null` | set without `diagnostics: true`: `thickness_source has no effect without diagnostics: true` |
| `counts` | `false` | `true` / `false` | - |

Pure-mode keys given under `mode: two_state` are refused with `"<key> belongs
to mode: pure; in mode: two_state the stream's roles name the variables"`, and
two-state keys given under `mode: pure` are refused with `"<key> belongs to
mode: two_state; valid: mode: two_state, or leave the key out"`. In 2-D
two-state runs, `mode.sigma_layer` other than null/`0` or `mode.sigma_mean:
true` is refused (`for_run`), and in 3-D two-state runs `mesh.z_levels[0] != 0`
is refused at preflight.

The bounds of `u_fast` and `A_fast` (and of `depth_max`, with
`landfast_gate: depth`) are checked only with `landfast: true`. Every key of
the active mode enters the canonical run record (in pure mode, the three
diagnostics keys enter only when `diagnostics: true`), so `kelp run --resume`
refuses any changed setting.

**Pure-mode rules:**

- **The ice end.** A step end at which the concentration at the particle is
  below `conc_min` or not valid (`conc_min` itself counts as ice) adds one to
  `ice_free_streak`, ice resets it; at `min_ice_free_steps` consecutive
  ice-free step ends the particle ends `RETIRED` / `ICE_ABSENT` at its step-end
  position. An all-masked stage ends the particle at once at its step-start
  position. `BEACHED` particles of any reason are tested too, except in a step
  whose advection ended outside the mesh (`ice_outside = 1`).
- **LANDFAST** (`landfast: true`). A particle `ALIVE` at the step start whose
  step ended inside the mesh with a valid stencil, now `ALIVE` or stranded in
  this step (`BEACHED` / `NONE`), inside `landfast_gate`, with `|ũ_ice| <
  u_fast` and valid `A_p >= A_fast` for `n_fast` consecutive steps becomes
  `BEACHED` / `LANDFAST` at its position; coastal resuspension skips it, and
  `sea_ice` releases it (`ALIVE` / `NONE`) after `release_steps` consecutive
  steps with `|ũ_ice| >= u_fast`. At `time.max_age_days` a `LANDFAST` particle
  expires (`EXPIRED` / `NONE`) whatever `beaching.resuspension` is.
- **The year class** (`year_class: true`, forward runs only). Adds one on each
  step whose `(t_start, t_end]` holds 15 September 00:00 (`lat_geo >= 0`) or
  15 March 00:00 (`lat_geo < 0`), not on an all-masked end. Backward runs leave
  it at 0 (every pure-ice run requires a time axis with a calendar epoch).

**Two-state rules:**

- **Velocity lock and diffusion.** A frozen-in particle (`SURFACED` /
  `FROZEN_IN`, code `6` / reason `11`) is locked for the entire step to the
  ice stream's concentration-masked velocity at every integrator stage, stays
  at `z = 0` (3-D `w` zeroed, column step and `A_z` skip `SURFACED`), receives
  no horizontal diffusion (`kh_scale = 0`; `composition: combined` is refused),
  and discards `windage`/`stokes` velocity terms. Water particles (`ALIVE`, or
  `SURFACED` with another reason such as `SURFACE_HIT`) drift with the ocean
  and any `velocity_add` terms with full horizontal diffusion.
- **Switches and residence.** Water → ice (**entry**): `A_p >= A_in` for `n_in`
  consecutive step ends inside `z <= z_entrain` (3-D) and `H_p <= H_entrain`
  (when set), once `ice_res_steps >= N_res_water`. Ice → water (**release**):
  `A_p < A_out` or invalid for `N_out` consecutive step ends once
  `ice_res_steps >= N_res_ice`, releasing at `min(z_release, z_bot)` in 3-D.
  When a streak is satisfied before the residence count is reached, the switch
  is **deferred**. A **forced release** releases a `FROZEN_IN` particle after
  an all-masked stage (reverted to step start) or a `LANDFAST` particle whose
  anchor has no ice at the step end without waiting for `N_res_ice` or `N_out`.
  Residence counts are in steps (`T_res = N_res * |dt|`). With `landfast: true`,
  `LANDFAST` operates inside the ICE state and breaks out back to `SURFACED` /
  `FROZEN_IN` at `z = 0`.
- **Backward runs.** Refused by default (`backward: refuse`). With
  `backward: symmetric`, the same thresholds run in reverse time: an entry
  marks a possible melt-out site and a release/exit marks formation.
- **Ice stream checks.** The units (fraction or percent) are decided from the
  values of the first file of the ice stream; where it holds no ice at all, they
  must be declared, `conc: {name: a_ice, units: "1"}` or `units: "%"` in the
  stream's `variables` (else the run is refused); ice records more than 1 d (+60 s) apart
  give a warning ([sea_ice/pure.md](../sea_ice/pure.md) §3), coverage includes every step end `t_end`, and HEALPix streams apply the open-water
  rule and the 5 % non-finite guard over ice pixels (`sea_ice/data_checks.md` §10.5).

**Output and `kelp info`.** All per-particle summaries are 1-D `(trajectory,)`
variables in their own dtypes (unaffected by `numerics.output_float32: true`)
and are checkpointed in restarts (along with internal streaks and
`ice_res_steps`; two-state `ice_forced` and `ice_deferred` are `restart=False`
and omitted from checkpoints):

- *Pure mode:* `ice_end_n` (`int32`, −1 none), `ice_end_conc` (`float64`,
  NaN), `ice_end_kind` (`uint8`: `0 none`, `1 threshold`, `2 all_masked`); with
  `landfast: true`, `landfast_entries`, `landfast_first_n`,
  `landfast_first_lon`, `landfast_first_lat`, each written only where the
  resolved status of the step is that end or that entry; with
  `year_class: true`, `year_class` (`int8`).
- *Two-state mode:* `ice_entry_n`, `ice_entry_lon`, `ice_entry_lat`,
  `ice_exit_n`, `ice_exit_lon`, `ice_exit_lat` (last entry and exit,
  geographic, booked in `post_resolve`); with `landfast: true`,
  `landfast_entries` and `landfast_first_*` (resolved entries); with
  `counts: true`, `ice_entries`, `ice_releases`, `ice_forced_releases`,
  `ice_deferred_entries`, `ice_deferred_releases` (steps a switch waited and
  the particle stayed in the water or in the ice), `landfast_exits`,
  `water_to_other`, `ice_to_other`, `other_to_water`, plus a per-leg summary
  line in the run log (`sea_ice: entries ..., releases ..., forced ...,
  deferred in ..., deferred out ...`).
- *Diagnostics (`diagnostics: true`, both modes):* `ice_time_in` (s),
  `ice_conc_min` (fraction, `-1.0` sentinel when no sample in ice), and with a
  thickness or volume source `ice_thick_max` (m, `-1.0` sentinel; volume per
  area divided by `max(A, 0.001)`). Pure mode also writes `ice_conc_release`,
  and with a thickness/volume variable `ice_thick_release` and `ice_thick_end`
  (on `RETIRED / ICE_ABSENT` only). In pure mode with `diagnostics: true`, the
  per-trajectory variable `ice_conc_min` (smallest concentration met in ice) is
  distinct from the core global attribute `ice_conc_min` (the configured
  ice-end threshold).

Global attributes include `sea_ice_*` (mode settings, resolved `sea_ice_n_fast`
when `landfast: true`, and in two-state mode resolved `sea_ice_z_entrain` in
3-D plus `sea_ice_entry_meaning` and `sea_ice_exit_meaning`) and the core
`ice_conc_units_decision` and `ice_conc_units_attribute` (when the variable has
a `units` attribute; pure mode adds the full `ice_*` data-decision block,
`sea_ice/output.md` §8). In `kelp info`, pure mode prints the `Sea ice (pure-ice mode,
modules.sea_ice):` block (with a `diagnostics:` row when `diagnostics: true`),
and two-state mode prints six `modules.sea_ice:` note lines summarizing
thresholds, stream and units, entrainment window, lock rule, initial/backward
settings, and per-particle bytes.

**In-run statistics.** Two-state mode adds `FROZEN_IN` (`11`) to the `reason`
coordinate of `failures`, appends `beached_to_surfaced` last when `landfast:
true`, keeps ice particles and surface slicks together under `budget`'s
`surfaced`, and refuses all horizontal-velocity statistics items and
`FlowSampler` / `sample_velocity` with the velocity-lock message (`sea_ice/output.md`
§10.6).

- **Tests:** pure-mode unit and run tests live in `tests/test_sea_ice_module.py`
  and `tests/test_sea_ice_v2_runs.py`; two-state module, kernel, stream, lock,
  `kh_scale`, `post_resolve`, `status.initial`, and core-rule tests live in
  `tests/test_sea_ice_two_state_module.py`,
  `tests/test_sea_ice_two_state_kernels.py`, `tests/test_ice_stream_eval.py`,
  `tests/test_velocity_lock.py`, `tests/test_kh_scale_restore.py`,
  `tests/test_post_resolve.py`, `tests/test_status_initial.py`,
  `tests/test_module_lock_contract.py`, and
  `tests/test_two_state_core_rules.py`; C-grid side-velocity sea-ice tests live
  in `tests/test_side_ice.py`, `tests/test_side_ice_files.py`, and
  `tests/test_side_ice_runs.py`.
