# `modules.sea_ice`

**For:** sea-ice floes (pure sea-ice drift) or ocean+ice tracers that freeze into and melt out of sea ice (two-state sea-ice drift).

## Setup

`modules.sea_ice` (version `"3"`): **`mode: pure`** in 2-D (`mode.Fdrift3D: false`, forward or backward; `fesom2` node-layout ice velocities, `fesom14` with `mesh.meshpath` = ocean files/ASCII mesh and `data.ncinput` = ice files and `data.time_averaging` unset, `healpix` dual mesh, or side-velocity C-grid meshes -- NEMO `nemo_grid: cgrid`, `mitgcm`, `icon`, `mom6`, `roms`, `lonlat_centre` --, or `fvcom` with `uuice`, `vvice`, `aice` of its files, with horizontal diffusion off; refused in 3-D, with `rk45`, with diffusion on, `pchip`, or `on_exhausted: cycle`): set `mode.var_u`/`var_v` explicitly, `numerics.uv_interp: barycentric` on `fesom2`/`fesom14`/`healpix`/`fvcom` (automatic `side` on C-grids), a declared clock (file clock on `fesom14`), `mesh.rotation: fesom2` for polar runs, and on HEALPix `mesh.meshpath` = an ocean-velocity store with `mesh.wet_mask_vars: [uo, vo]`; optional `conc_min`, `min_ice_free_steps`, `landfast: true`, `year_class: true`, and `diagnostics: true` (plus `thickness_var` or `volume_var`). **`mode: two_state`** in 2-D or 3-D (`mode.uv_vertical: layer` or `linear`; unset on `fesom14`; `fesom2`, `fesom14`, `healpix` dual, `fvcom` (3-D: give `z_entrain`), or one of these C-grid meshes, ocean as primary flow and a `data.aux_streams` ice stream using the reader of the run's own mesh carrying `u`, `v`, `conc` and optional `thickness`/`volume`; horizontal diffusion off or `split`/`split_rk`, suppressed while locked; `windage`/`stokes` allowed and discarded while locked; backward runs require `backward: symmetric`): set `stream`, `A_in`, `A_out`, `n_in`, `N_out`, `N_res_water`, `N_res_ice`, `initial_state` (`water | ice`), and in 3-D `z_entrain`/`H_entrain`/`z_release`, plus optional `landfast: true`, `counts: true`, `diagnostics: true`, and `thickness_source: thickness | volume`. On NEMO, MITgcm and ROMS, ice speeds must be the normal speeds at the U and V points (cell-centre speeds are refused); ICON-O, MOM6 and Copernicus Marine files hold them at the cell centres, and the reader takes them to the sides (names per model, YAML: `docs/sea_ice/more_models.md` §15). On all C-grids concentration and thickness are cell values (`ice_conc_interp = "cell value"`), and steps onto or across land end as outside or stranded (`docs/sea_ice/cgrid.md` section 14, `docs/beaching.md` section 7). Templates: `examples/config_sea_ice_fesom2.yaml`, `examples/config_sea_ice_healpix.yaml`, `examples/config_sea_ice_two_state.yaml`, and C-grid snippets in `docs/sea_ice/cgrid.md` section 14; verify the sea-ice block and warnings with `kelp info` (`docs/sea_ice.md`, `docs/configuration/module_sea_ice.md` section 8.3)

Ice records more than one day apart run with a warning, and the drift is then too slow (monthly means: about half the speed); interpolating them to days does not change that. Use daily or finer model output where it exists and say so where it does not (`docs/sea_ice/pure.md`, "Cadence on the source stamps"). In `mode: pure` a missing record is refused; months and years count as evenly spaced (`numerics.temporal_interp: true`).

## Keys

```yaml
modules:
  sea_ice:                      # mode: pure (2-D) or two_state (2-D / 3-D, fesom2, fesom14, healpix dual, fvcom, or C-grid)
    mode: pure                  # pure (default) | two_state
    conc_var: a_ice             # mode: pure: concentration variable (e.g. a_ice, avg_siconc)
    # conc_units: "1"           # mode: pure: "1" | "%", only where the values do not tell (no ice in the first file) (ice stream: conc: {name: a_ice, units: "1"})
    conc_floor: 0.01            # stencil mask floor (fraction of 1)
    conc_min: 0.15              # mode: pure: ice-end threshold (fraction of 1)
    min_ice_free_steps: 1       # mode: pure: consecutive ice-free step ends to retire
    # stream: ice               # mode: two_state: data.aux_streams name (roles u, v, conc[, thickness|volume])
    # A_in: 0.40                # mode: two_state: enter ice at A >= A_in (fraction)
    # A_out: 0.15               # mode: two_state: release to water at A < A_out (<= A_in)
    # n_in: 1                   # mode: two_state: consecutive step ends at A >= A_in before entry
    # N_out: 1                  # mode: two_state: consecutive step ends at A < A_out before release
    # N_res_water: 1            # mode: two_state: minimum steps in water before entry
    # N_res_ice: 1              # mode: two_state: minimum steps in ice before release
    # z_entrain: null           # mode: two_state (3-D): deepest entry depth (null = first layer interface)
    # H_entrain: null           # mode: two_state: maximum bed depth for entry
    # z_release: 0.0            # mode: two_state (3-D): release depth in m (<= z_entrain)
    # initial_state: water      # mode: two_state: water | ice
    landfast: false             # optional: true enables u_fast, A_fast, n_fast, release_steps, landfast_gate, depth_max
    year_class: false           # mode: pure: count 15 Sep / 15 Mar minima survived (stays 0 in a backward run)
    # counts: false             # mode: two_state: write switch count summaries + leg summary
    # diagnostics: false        # both modes: write ice_time_in, ice_conc_min (+ thickness summaries if configured)
    # thickness_source: null    # mode: two_state with diagnostics: thickness | volume (pure uses thickness_var | volume_var)
    # backward: refuse          # mode: two_state: refuse | symmetric
```

## Rules

supports two modes (`mode: pure`, default, and
`mode: two_state`) on `fesom2`, `fesom14`, `healpix` (`mesh.healpix_geometry: dual`),
NEMO C-grid (`mesh.nemo_grid: cgrid`), `mitgcm`, `icon`, `mom6`, `roms`, `lonlat_centre`, and `fvcom`
with `euler`/`rk2`/`rk4`, `temporal_reconstruction: linear`, `time.on_exhausted:
stop` (`two_state` also `cycle`: the ice repeats with the ocean), and a calendar epoch on the time axis.
- *`mode: pure`* is 2-D only (`mode.Fdrift3D: false`, horizontal diffusion off,
  `numerics.uv_interp: barycentric` on `fesom2`/`fesom14`/`healpix`/`fvcom` or automatic `side` on
  C-grids, `mode.sigma_layer`
  null or `0`, explicit `mode.var_u`/`var_v`, declared clock -- on `fesom14` leave `data.time_averaging` unset and point `mesh.meshpath` at ocean files/ASCII mesh and `data.ncinput` at ice files -- and on HEALPix
  `mesh.wet_mask_vars: [uo, vo]` pointing `mesh.meshpath` at an ocean store).
  `numerics.elem_search` accepts `local` or `walk` (choose `walk` on C-grid
  runs with many particles and keep `local` on node meshes, where the ice
  kernels search on their own; `docs/localization.md` section 7).
  Optional `diagnostics: true` adds `ice_time_in`, `ice_conc_min`,
  `ice_conc_release`, and with `thickness_var` or `volume_var`
  `ice_thick_max`, `ice_thick_release`, and `ice_thick_end`.
- *`mode: two_state`* runs in 2-D or 3-D (`mode.uv_vertical: layer` or `linear`; unset on `fesom14`)
  with ocean velocity as primary forcing and a `data.aux_streams` ice stream
  read by the reader of the run's own mesh (`fesom2`, `fesom14`, `fvcom`, `healpix`, or the C-grid reader:
  `nemo`, `mitgcm`, `icon`, `mom6`, `roms`, `lonlat_centre`; carrying `u`, `v`, `conc`, and optional `thickness` or
  `volume`; `cf_latlon` streams are refused). Horizontal diffusion may be off
  or `uniform` / 3-D `hastings1970` with `split` (isotropic in 3-D on C-grids with `nemo_partial_cells: shrunk`),
  in 2-D RK2/RK4 runs on `fesom2`/`fvcom`/`healpix` also `em`/`m1` with `split_rk`
  (suppressed while locked via `kh_scale = 0`, `combined`
  refused); `windage` and `stokes` are allowed (discarded while locked);
  `buoyancy` and `dvm` are allowed in 3-D z-level runs (skipped while locked
  in ice; in water they act from `min(z_release, z_bot)`; `buoyancy`
  `reentrain` owns `SURFACE_HIT` only). Backward runs require
  `backward: symmetric`. Particles switch between `ALIVE` (water) and
  `SURFACED` with `StatusReason.FROZEN_IN` (11; ice), skipping 3-D vertical
  motion and coastal beaching criteria while locked (in 3-D, only particles at
  or above `z_entrain`, defaulting to the first layer interface, can enter).
  Optional `counts: true` writes switch-count summaries and a leg summary;
  `diagnostics: true` (with optional `thickness_source: thickness | volume`,
  converting volume via `m / max(A, 0.001)`) writes `ice_time_in` (s; 0 = never
  in ice), `ice_conc_min` and `ice_thick_max` (-1.0 = no value).
- *C-grid meshes (`docs/sea_ice/cgrid.md` §14, `docs/sea_ice/more_models.md` §15):* on NEMO, MITgcm and
  ROMS ice speeds must be the normal speeds at the U and V points; on `icon`, `mom6` and
  `lonlat_centre` they may lie at the cell centres;
  concentration and thickness are cell values (`ice_conc_interp = "cell value"`),
  and missing thickness values stay unknown. A stage in a dry cell has speed 0;
  a step onto or across land ends as in water (outside, or stranded with
  beaching; `docs/beaching.md` section 7) and gives no time in ice. On C-grids
  with levels, `landfast` (`depth` gate)
  and `H_entrain` use the floor of the containing cell.
- In both modes, every concentration threshold (`conc_floor`, `conc_min`,
  `A_in`, `A_out`, `A_fast`) is a fraction of 1 (preflight
  decides fraction vs percent from the values), ice records more than one day
  apart give a warning, optional `landfast: true` enables
  `u_fast`/`A_fast`/`n_fast`/`release_steps`/`landfast_gate`/`depth_max`, and
  1-D `(trajectory,)` summaries are written in their own dtypes (unaffected by
  `output_float32`). Templates: `examples/config_sea_ice_fesom2.yaml`,
  `examples/config_sea_ice_healpix.yaml`,
  `examples/config_sea_ice_two_state.yaml`, and C-grid YAML snippets in
  `docs/sea_ice/cgrid.md` §14. Full guide: `docs/sea_ice.md`,
  `docs/configuration/module_sea_ice.md` §8.3.
