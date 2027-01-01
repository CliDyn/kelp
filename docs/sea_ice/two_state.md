# Sea ice and ocean in one run (`mode: two_state`)

> **Covers:** scope and keys, residence times and the rules of freezing in and release, diffusion and other modules while a particle is in the ice, backward runs, and all refusals of this mode.
> **Index of the guide:** [sea_ice.md](../sea_ice.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/numerics/ice_drift.py:LockTerms`, `src/kelp/numerics/ice_drift.py:lock_stage`, `src/kelp/engine/column.py:LockStep`, `src/kelp/numerics/beaching.py:coastal_set`, `src/kelp/modules/sea_ice.py:SeaIce`, `src/kelp/modules/sea_ice.py:sea_ice_lock`, `src/kelp/modules/sea_ice.py:sea_ice_init_state`, `src/kelp/modules/sea_ice.py:sea_ice_two_state_post_2d`.

## 10. Two-state sea-ice mode (`mode: two_state`)

In two-state mode a particle switches deterministically between two physical
states:

- **in water**, it rides the ocean velocity (plus any configured surface-drift
  terms such as `modules.windage` or `modules.stokes`) with full horizontal
  diffusion and, in 3-D, vertical advection, `A_z` mixing, and vertical modules;
- **in ice**, it is locked to the sea-ice velocity at every integrator stage,
  receives no horizontal diffusion, stays at the sea surface, and ignores other
  horizontal velocity terms (`windage`, `stokes`).

The ocean velocity is the run's primary field, and the sea-ice velocity (`u`,
`v`) and concentration (`conc`) come from an auxiliary forcing stream on the
run's own mesh (`data.aux_streams` with `reader: fesom2`, `fesom14`, `healpix`, `fvcom`, `nemo`,
`mitgcm`, `icon`, `mom6`, `roms`, or `lonlat_centre`, matching the run's mesh; [aux_streams.md](../aux_streams.md),
[§14](cgrid.md), [§15](more_models.md)). Ready template: `examples/config_sea_ice_two_state.yaml`.

### 10.1 Supported scope and configuration

Two-state mode runs in **2-D or 3-D** (`mode.uv_vertical: layer` or `linear`; on `fesom14` velocities sit on the levels, so the key stays unset) on
`mesh.type: fesom2` (node-layout ice stream), `mesh.type: fesom14` (`reader: fesom14` ice stream), `mesh.type: fvcom` (stream from its own files, sigma layers in 3-D), `mesh.type: healpix`
(`mesh.healpix_geometry: dual`, ice stream on the same `nside`, ordering, and
pixel set as the ocean mesh), and meshes with velocities on the cell sides
(`mesh.type: nemo` with `nemo_grid: cgrid`, `mitgcm`, `icon`, `mom6`, `roms`, `lonlat_centre`; ice stream
with the run's own reader on the same grid, [§14](cgrid.md), [§15](more_models.md)), with:

- `numerics.integrator`: `euler`, `rk2`, or `rk4` (`rk45` is refused);
- `numerics.temporal_reconstruction: linear` (`pchip` is refused);
- horizontal diffusion off, or `scheme: uniform` (`composition: split`); in 3-D
  also `scheme: hastings1970` (`composition: split`); in 2-D
  runs on node meshes with `rk2` or `rk4` also `em` / `m1` with
  `composition: split_rk` (`combined` is refused, `em` / `m1` is refused on
  `fesom14`, and in 2-D on C-grid meshes every scheme but `uniform`);
- `time.on_exhausted: stop`, or `cycle`: the ice stream repeats with the ocean
  ([aux_streams/repeating.md](../aux_streams/repeating.md));
- in 2-D runs, `mode.sigma_layer` null or `0` and `mode.sigma_mean: false`
  (two-state mode follows ice at the sea surface);
- any ocean `numerics.uv_interp` accepted by the run (`leastsq`, `barycentric`,
  `edge_leastsq` on node meshes, where the ice velocity uses its
  concentration-masked barycentric/Wachspress stencil; `side` on C-grid meshes,
  where the ice velocity uses the C-grid flux scheme, [§14](cgrid.md));
- `mesh.rotation` supported (stream vectors on node meshes are rotated into the
  tracking frame at load; side speeds on C-grid meshes need no vector rotation;
  booked switch positions are un-rotated back to geographic).

`fesomc` and `oceananigans` (KELP reads no ice from their files), NEMO `tpoint`, HEALPix
`pixel` geometry, and `cf_latlon` ice streams are refused before any output and
in `kelp info`.

```yaml
data:
  ncinput: path/to/fesom2_ocean_output
  time_averaging: mean
  aux_streams:
    ice:
      reader: fesom2
      path: path/to/fesom2_ice_output
      variables:
        u: uice
        v: vice
        conc: a_ice
        # volume: m_ice          # optional, with diagnostics: true and thickness_source: volume
      time_averaging: mean
modules:
  sea_ice:
    mode: two_state
    stream: ice
    conc_floor: 0.01
    A_in: 0.40
    A_out: 0.15
    n_in: 1
    N_out: 1
    N_res_water: 1
    N_res_ice: 1
    initial_state: water
    backward: refuse
```

On HEALPix, `mesh.meshpath` points at the ocean store (which already provides
the ocean wet mask) and `data.aux_streams.ice` points at the ice store with
`reader: healpix` and its declared clock (for example `time_stamp: start` and
`time_window: calendar_day` for start-stamped daily means).

| Key | Default | Valid values | Meaning |
|---|---|---|---|
| `mode` | `"pure"` | `"two_state"` | Selects deterministic two-state ocean/ice switching. |
| `stream` | *(required)* | non-empty string | Name of a `data.aux_streams` entry with the reader of the run's mesh (`fesom2`, `fesom14`, `fvcom`, `healpix`, `nemo`, `mitgcm`, `icon`, `mom6`, `roms` or `lonlat_centre`) and roles `u`, `v`, `conc`. |
| `conc_floor` | `0.01` | `0 < conc_floor <= A_out` | Inclusive stencil mask threshold (fraction) for the ice velocity (FESIM threshold `a_ice >= 0.01`). |
| `A_in` | `0.40` | `A_out <= A_in < 1` | Entry threshold (fraction). Setting `A_in == A_out` emits a parse-time warning because particles near the threshold may switch at every step; setting `A_in > A_out` creates a hysteresis band. The 0.40 default follows Krumpen et al. (2020); published values also include 0.20 (Krumpen et al. 2019) and 0.25 (Belter et al. 2021). |
| `A_out` | `0.15` | `conc_floor <= A_out <= A_in` | Release threshold (fraction; Notz 2014; Peeken et al. 2018; Tschudi et al. 2020). |
| `n_in` | `1` | integer `>= 1` | Consecutive step ends meeting the entry test before proposing freeze-in. |
| `N_out` | `1` | integer `>= 1` | Consecutive ice-free step ends (`A_p < A_out` or invalid) before proposing release. |
| `N_res_water` | `1` | integer `>= 1` | Minimum number of steps in water before a particle may enter ice. |
| `N_res_ice` | `1` | integer `>= 1` | Minimum number of steps in ice before a particle may release into water. |
| `z_entrain` | `null` (`mesh.z_levels[1]` in 3-D) | finite `>= 0` (m, positive down) or `null` | Deepest particle depth eligible to freeze in (inclusive: `z <= z_entrain`; `0` admits only particles at the surface). Defaults to the first layer interface (`mesh.z_levels[1]`, the bottom of the top model layer; compare Mountford & Morales Maqueda 2021). On sigma layers and on layers that follow the bottom it must be given: the top layer has another thickness in every column, and the run is refused without it. Refused in 2-D runs when set. |
| `H_entrain` | `null` | finite `> 0` (m) or `null` | Optional bed-depth gate: entry occurs only where the water depth satisfies `H_p <= H_entrain` (nearest-node depth on node meshes, or the containing cell's floor on C-grid meshes with levels, [§14](cgrid.md); e.g. `30` m for shelf sediment suspension freezing, Krumpen et al. 2019, 2020 and Harms et al. 2000; 20-50 m in Pfirman et al. 1997 and Wang et al. 2014). Refused at preflight if the mesh has no bathymetry (every `mesh.depth <= 0`). |
| `z_release` | `0.0` | `0 <= z_release <= z_entrain` (m, positive down) | Target depth upon release from ice in 3-D, clamped to the local bed `min(z_release, z_bot)`. Refused in 2-D runs when explicitly set (even to `0`). |
| `initial_state` | `"water"` | `"water"`, `"ice"` | State at particle activation. `"ice"` starts every particle frozen in (`SURFACED` / `FROZEN_IN`) at the sea surface (`z = 0`), with its first step already locked to the ice; `release_z` still records the seed depth. |
| `backward` | `"refuse"` | `"refuse"`, `"symmetric"` | Backward-tracking policy (`mode.time_dir < 0`). Refused by default; `"symmetric"` applies the same thresholds in reverse time (§10.4). |
| `landfast`, `u_fast`, `A_fast`, `n_fast`, `release_steps`, `landfast_gate`, `depth_max` | as in pure mode | as in pure mode, with `A_out <= A_fast < 1` | Optional reversible coastal `LANDFAST` state inside the ice state (§10.2). |
| `diagnostics` | `false` | `true` / `false` | Write per-trajectory sampled diagnostics (`ice_time_in`, `ice_conc_min`, and with `thickness_source` also `ice_thick_max`; [§11](output.md)). |
| `thickness_source` | `null` | `"thickness"`, `"volume"`, or `null` | Stream role read for thickness diagnostics (`thickness` in m, or `volume` per unit area in m converted as `m / max(A, 0.001)`). Refused without `diagnostics: true`. |
| `counts` | `false` | `true` / `false` | Write per-particle switch counts (9 `int32` trajectory summaries, 36 B per particle) and print their sums to the run log at the end of each leg ([§10.6](output.md)). |

Pure-mode keys (`conc_var`, `conc_units`, `conc_min`, `min_ice_free_steps`,
`year_class`, `thickness_var`, `volume_var`) are refused in two-state mode. In 3-D runs, the
mesh level table must start at the sea surface (`mesh.z_levels[0] == 0`), else
preflight refuses the run because a frozen-in particle sits at `z = 0`.

### 10.2 Residence times, terms, and switching rules

**Residence times and streaks are counted in steps, not seconds.** Because
`N_res_water`, `N_res_ice`, `n_in`, `N_out`, `n_fast`, and `release_steps` are
step counts, their physical durations depend on `numerics.dt`:

```text
T_res = N_res * |dt|        <=>        N_res = round(T_res / |dt|)
```

For example, a 1-day minimum residence requires `N_res = 4` at `dt = 21600 s`
(6 h), `N_res = 24` at `dt = 3600 s` (1 h), and `N_res = 1` at `dt = 86400 s`
(1 d). Adjust these step counts whenever you change `numerics.dt`.

**What the four switching terms mean:**

- **Entry** (WATER → ICE): a particle moving in water freezes into the sea ice,
  becoming `SURFACED` (`6`) / `FROZEN_IN` (`11`) at `z = 0`. In a backward
  symmetric run, an entry marks a **possible melt-out site** where ice drift
  begins when stepping back in time.
- **Release** (ICE → WATER): a particle in ice leaves the ice for the ocean,
  becoming `ALIVE` (`1`) / `NONE` (`0`) at `min(z_release, z_bot)` in 3-D. In a
  backward symmetric run, a release (exit from ice) marks **ice formation**.
- **Forced release**: an immediate release from ice to water when the particle
  has no valid ice velocity to ride — either a `FROZEN_IN` particle hit an
  all-masked integrator stage (position reverted to the step start), or a
  `LANDFAST` particle has no valid ice vertex at its anchor at the step end.
  A forced release bypasses both `N_res_ice` and `N_out` so a particle never
  sits immobile on a zero velocity for lack of ice nodes; it is still subject
  to status resolution (for instance, a failed stage outside the mesh outranks
  it).
- **Deferred entry / deferred release**: a step end on which the entry or
  release streak reached its threshold (`s_in >= n_in` or `s_out >= N_out`),
  but the particle has not yet spent enough steps in its current state
  (`res < N_res_water` or `res < N_res_ice`). No switch is proposed on that
  step, the streak continues counting, and with `counts: true` the deferral is
  recorded in `ice_deferred_entries` or `ice_deferred_releases` if the particle
  is still in the water (or in the ice) once the step is resolved: a step that
  strands or retires it is not one it waited.

**States.** Two-state mode reads the resolved `(status, reason)` pair directly
instead of keeping a separate boolean flag:

| State | `(status, reason)` | Velocity & diffusion | Vertical column (3-D) |
|---|---|---|---|
| **WATER** | `ALIVE / NONE`, or `SURFACED` with any reason other than `FROZEN_IN` (e.g. `SURFACE_HIT` from `modules.buoyancy`) | ocean velocity + any `velocity_add` terms (`windage`, `stokes`); full horizontal `Kh` | `ALIVE` only (`SURFACED` slicks sit at `z = 0`) |
| **ICE (mobile)** | `SURFACED` (`6`) / `FROZEN_IN` (`11`) | `time_dir · masked_uv` of the ice stream at every stage; no horizontal `Kh`; `windage`/`stokes` discarded | none; stays at `z = 0` |
| **ICE (fast)** | `BEACHED` (`2`) / `LANDFAST` (`9`) | immobile at its anchor; no horizontal `Kh` | none |
| **OTHER** | `BEACHED / NONE`, `SETTLED`, `NOT_RELEASED`, `OUTSIDE`, `EXPIRED`, `RETIRED` | standard core behaviour | standard core behaviour |

**Per-step switching order (`post_step`).** After horizontal advection,
diffusion, any 3-D column step, periodic wrap, and the beaching hook, the core
evaluates `A_p` (`conc_at`), the masked ice speed `|ũ_ice|`, the coastal flag,
and `ice_end_all_masked` on the ice stream at the post-hook position and
step-end time `t_end`:

1. A particle in **OTHER** at step start resets `ice_res_steps` and all four
   streaks to `0` and proposes nothing.
2. Otherwise `ice_res_steps` increments by `1` (counting the current step).
3. **WATER at step start:** resets `ice_free_streak`, `landfast_streak`, and
   `release_streak` to `0`. If inside the depth window (`z <= z_entrain` in
   3-D, always true in 2-D), inside the bed-depth gate (`H_p <= H_entrain`
   when set, nearest node or C-grid cell floor as in §10.1), and `A_p` is valid
   with `A_p >= A_in`, then
   `ice_entry_streak` increments (else resets to `0`). When
   `ice_entry_streak >= n_in` and `ice_res_steps >= N_res_water`, the particle
   proposes `(SURFACED, FROZEN_IN)` with `z = 0` (3-D); if
   `ice_res_steps < N_res_water`, the entry is deferred.
4. **ICE at step start:** resets `ice_entry_streak` to `0`.
   - *Forced release:* if `FROZEN_IN` with `ice_all_masked = 1`, or `LANDFAST`
     with `ice_end_all_masked = 1`, proposes `(ALIVE, NONE)` with
     `z = min(z_release, z_bot)` (3-D), resets `ice_free_streak` and the
     `LANDFAST` streaks to `0`, and sets the per-step transient flag
     `ice_forced = 1`.
   - *Concentration release:* otherwise, if `A_p` is invalid or `A_p < A_out`,
     `ice_free_streak` increments (else resets to `0`). When
     `ice_free_streak >= N_out` and `ice_res_steps >= N_res_ice`, proposes
     `(ALIVE, NONE)` with `z = min(z_release, z_bot)` (3-D) and resets the
     `LANDFAST` streaks; if `ice_res_steps < N_res_ice`, the release is
     deferred. A `LANDFAST` particle releases into water at its anchor.
   - *`LANDFAST` inside ICE (`landfast: true`, whenever no release is proposed,
     including when a release is deferred):* a `FROZEN_IN` particle that is
     still `SURFACED / FROZEN_IN` after the beaching hook (not remapped to
     `BEACHED / NONE` by `on_failure` and not `OUTSIDE`), inside
     `landfast_gate` (`coastal_element`, `depth`, or `none`), with
     `|ũ_ice| < u_fast` and valid `A_p >= A_fast` for `n_fast` consecutive
     steps proposes `(BEACHED, LANDFAST)`. A `LANDFAST` particle whose anchor
     ice speed stays `>= u_fast` for `release_steps` consecutive steps proposes
     `(SURFACED, FROZEN_IN)` at `z = 0` — returning to drifting ice, not water.
     No entries in a wide belt of fast ice: see the note on `landfast_gate` in [§5](pure.md).
     Moving between `FROZEN_IN` and `LANDFAST` stays in the ICE state, so
     `ice_res_steps` keeps counting.

### 10.3 Velocity lock, diffusion, and module interactions

- **Fixed state per step:** `sea_ice_lock` runs once at step start on mobile
  particles (`ALIVE`, `SURFACED`) from their real `(status, reason)` after
  activation and expiry, setting `(alpha, kh_scale) = (1, 0)` in ICE and
  `(0, 1)` in WATER. `alpha` is never recomputed mid-step from stage
  concentration.
- **Stage velocity:** at every RK stage, the ice velocity is evaluated only for
  particles with `alpha = 1`, using the masked stencil on the ice stream at the
  stage position and stage time. Per vertex, `u` and `v` blend as
  `(1 - α_s) x_a + α_s x_b` and `A` (and any thickness or volume) blends as
  `x_a + α_s (x_b - x_a)` on the stream's own linear record bracket (in both
  interpolated and discrete modes of the ocean primary). A water particle
  (`alpha = 0`) never reads the ice stream during integration and is
  bit-identical to a run without `sea_ice` until its first freeze-in. An
  all-masked stage contributes zero velocity while remaining stages still run
  so an out-of-mesh stage still wins (`OUTSIDE`); if no stage fails, the
  particle reverts to its step-start position with `ice_all_masked = 1` for
  forced release.
- **Vertical motion and surface holding:** in 3-D, ocean `w` is zeroed at every
  stage for locked particles (`alpha = 1`), the mobile wrapper restores
  `z = 0` for `SURFACED` particles, and the vertical column step and `A_z` kick
  act on `ALIVE` particles only. After release into water, ocean `w`, `A_z`,
  and any vertical module (`buoyancy`, `dvm`) act from `min(z_release, z_bot)`
  starting on the next step.
- **Under an ice shelf** nothing freezes in: a particle on the base of the shelf stays `ALIVE`, one released there with
  `initial_state: ice` begins in the water, and one in the sea ice is held at the front of the shelf
  ([ice_shelves.md](../vertical/ice_shelves.md) §6.4, §6.5).
- **Horizontal diffusion:** the horizontal kicks (`uniform` with `split`; in 3-D
  also `hastings1970` with `split`; in 2-D
  also `em` and `m1` with `split_rk`) run as normal on water particles (`kh_scale = 1`); for locked
  particles (`kh_scale = 0`), every array modified by the horizontal kick
  (`lon`, `lat`, `z`, `status`, `nearest_node`, `elem`, `failure_reason`) is
  restored bit-identically from the pre-kick deterministic state (preserving
  `-0.0`) before any vertical `A_z` kick runs. Because `kh_scale` is a state
  flag (two populations, as in Mountford & Morales Maqueda 2021) rather than a
  spatially varying diffusivity along one path, no `Kh ∇kh_scale` drift term
  exists. `diffusion.composition: combined` is refused.
- **`windage` and `stokes`:** allowed alongside two-state `sea_ice` (only pure
  sea-ice mode is refused by `masked_primary_add`). Their velocity terms apply
  to water particles and are discarded by `select` for frozen-in particles.
- **Beaching and `buoyancy`:** coastal beaching criteria (`depth`,
  `coastal_element`, `stochastic`) skip `SURFACED / FROZEN_IN`, while
  `beaching.on_failure` still remaps an out-of-mesh stage failure to
  `BEACHED / NONE` (OTHER). Coastal resuspension skips `BEACHED / LANDFAST`.
  `buoyancy` re-entrainment owns `SURFACED / SURFACE_HIT` only and leaves
  `FROZEN_IN` untouched; a buoyancy slick (`SURFACED / SURFACE_HIT`) is in
  WATER and can freeze into ice at `z = 0`.
  On a C-grid with beaching enabled, the coast rule (`tracking._end_on_land`)
  runs first: a particle that is frozen in and whose step ends on land is
  stranded by the coast rule (`BEACHED`, reason `NONE`, reverting to the
  step-start position; with `resuspension: auto` it returns to `ALIVE`), and
  without beaching it ends `OUTSIDE` (`OUT_OF_BOUNDS`), like a particle in the
  water ([§14.2](cgrid.md)).
- **Maximum age (`time.max_age_days`):** a `FROZEN_IN` or `LANDFAST` particle
  expires as `EXPIRED / NONE` at its maximum age and is booked as ICE → OTHER.

### 10.4 Backward runs (`backward: symmetric`)

Two-state switching with hysteresis and minimum residence is not
time-reversible, so backward runs (`mode.time_dir < 0`) are refused by default
(`backward: refuse`). Setting `backward: symmetric` applies the same
thresholds (`A_in`, `A_out`), streaks, residence counts, and `LANDFAST` rules
in reverse time:

- a backward **entry** (`WATER → ICE`, recorded in `ice_entry_*`) marks a
  **possible melt-out site** where the backward trajectory enters the ice;
- a backward **exit / release** (`ICE → WATER`, recorded in `ice_exit_*`) marks
  **ice formation** where the backward trajectory leaves the ice into open
  water.

The global attributes `sea_ice_entry_meaning` and `sea_ice_exit_meaning` record
`"freeze-in"` / `"release"` in forward runs and `"possible melt-out site"` /
`"formation"` in backward runs. Do not expect a backward run started from a
forward run's final positions to retrace the forward path.

## 12. Summary of refusals (`mode: two_state`)

| Stage | Condition | Refusal |
|---|---|---|
| Config load (`parse_config`) | Missing `stream`, pure-mode key in two-state (or vice versa), `A_in < A_out`, `conc_floor > A_out`, count `< 1` or non-integer, `z_release > z_entrain` (both set), `thickness_source` without `diagnostics: true`, invalid `initial_state` or `backward` | `ValueError` prefixed `modules.sea_ice: ` naming the key and valid range. |
| Config load (`for_run`, `resolve_modules`) | `z_entrain` or `z_release` set in 2-D; 2-D with `mode.sigma_layer` not null/0 or `mode.sigma_mean: true`; `stream` missing from `data.aux_streams` or not the reader of the run's mesh, or a reader without sea ice (`oceananigans`, `fesomc`); missing stream role (`u`, `v`, `conc`, or `thickness_source` role); unsupported mesh, integrator (`rk45`), `pchip`, HEALPix `pixel`, or `diffusion.composition: combined` | Refused before any output and in `kelp info`. |
| Config load (`statistics`) | Any horizontal-velocity consumer (`u`, `v`, `u_eddy`, `v_eddy`, `references`, `FlowSampler`/`sample_velocity`) or item types not extended for module statuses (`field_events`, `field_excursions`, `regions`, `age_moments`, `along_path`, `pair_separation`) | Refused naming the offending key with the velocity-lock or status message. |
| Stream open / preflight (`resolve_streams`, `preflight`) | Stream grid mismatch or rotated FESOM2 vector frame; missing coverage at any stage time or step end `t_end`; first stream file holds no ice (or ambiguous `(1.01, 15]`) and the stream declares no units for `conc` ([§7](data_checks.md)), or units change across files; 3-D mesh with `z_levels[0] != 0`; resolved `z_release > z_entrain`; `H_entrain` or `landfast_gate: depth` on a mesh without bathymetry; backward run with `backward: refuse` | Refused before any output and in `kelp info` (exit 1). |
| Record read (HEALPix or C-grid stream) | On HEALPix: more than 5 % non-finite `u` or `v` over wet pixels with `A * scale >= conc_floor`. On C-grid: any finite non-zero speed on a closed side ([§14](cgrid.md)) | Refused at that record's read naming `data.aux_streams.<name>` and the record (or the closed-side count and variable names). |
