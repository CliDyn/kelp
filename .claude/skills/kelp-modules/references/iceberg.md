# `modules.iceberg`

**For:** icebergs of any size that drift, melt, capsize, break up and run aground.

## Setup

`modules.iceberg` (version `"1"`), 2-D or 3-D, **forward only**, on `fesom2`, `fesom14`, `healpix` (`dual`), `fvcom`, `fesomc`, or C-grid meshes (`mesh.nemo_grid: cgrid`, `mesh.type: mitgcm`, `oceananigans`, `mom6`, `icon`, `roms`, `lonlat_centre`), without diffusion and without `data.eddy_velocity` and without any other module. Needs: the sizes (numbers, or columns 7–10 of the seed file; seeds at depth `0`), a 10-m wind stream (`reader: cf_latlon` or `healpix`, or `fvcom` for the wind in its files; roles `u10`, `v10`), a sea-ice stream (the reader of the run's mesh; roles `conc`, `u`, `v`, and `volume` = ice volume per area or `thickness` = floe thickness with `thickness_source: thickness`; on NEMO and MITgcm normal speeds at U and V points; ICON-O, MOM6, ROMS, `lonlat_centre`: `docs/sea_ice/more_models.md` §15; on `fesomc` and `oceananigans`, which have no sea ice, leave `ice_stream` out and set `lock: false`), temperature and salinity of the run's own output. Records further apart than 6 h (wind) or 1 day (ocean, ice) give a warning and the run goes on: monthly wind gives too little wave erosion and wind drift, monthly ocean means no eddies, monthly ice too slow a drift (`docs/iceberg/inputs.md` §4). 3-D on FESOM2/FESOM 1.4/HEALPix/FVCOM/FESOM-C: `numerics.sample_interp: barycentric`; on C-grids `uv_interp: side` is automatic, `sample_interp` needs no setting, NEMO, MITgcm, Oceananigans, MOM6, ICON-O and ROMS need no W file, and cutting `mode.max_levels` in 3-D is refused. Surface output only: `current: surface`, `side_melt: neshyba_josberger1980`, `basal_level: surface`, `slip_ref: current`. Regional mesh: on FESOM2/FESOM 1.4/HEALPix/FVCOM/FESOM-C set `boundaries_as_coast: true` (icebergs then collect at the open edges too, and `berg_n_held`/`berg_n_slid` count them); on C-grids open edges are known (bergs slide along closed sides and leave through open edges as `OUTSIDE`), so omit `boundaries_as_coast` (`boundaries_as_coast: true` is refused). Bed: nearest node on FESOM2/FESOM 1.4/HEALPix/FVCOM/FESOM-C and surface-only C-grid mesh files; floor of the containing cell (partial bottom cells included, sea surface at 0 m, or at its elevation where the layers move) on C-grids with levels in both 3-D and 2-D (give a NEMO `zps` mesh file `e3t_0`, `e3u_0`, `e3v_0` before using grounding); compare `berg_draft` with `berg_water_depth` before any statement on how long bergs rest aground, or supply a finer sea-bed relief in `data.maps` and set `bed_map: {map: bed, under: footprint}` (`footprint` where bergs should stand on banks; it also stops more of the moving ones, so where only the drift matters compare with a run without `bed_map`; bedrock version of the relief; `docs/iceberg/bed_map.md` §15). Giant bergs (tens of km): by default `basal_law: three_equation` with `slip_background: 0.03`, and in sea ice compare with `lock_max_length_m: 80000`. Breakup: `breakup: none` (default, 144 B/particle; large bergs live too long), `england2020` (Poisson draw, `seed` in `modules_seeds`, 152 B/particle), or `huth2022` (foot area, needs `decay: true`, 176 B/particle); breakup on real data has not been compared with observations yet. Chain fragments (run B) and passive 3-D meltwater (run C) with `utils/iceberg_seeds.py` (`--start` = the instant at which the next run starts: its `time.start_date`; without `temporal_interp`, on time means, the middle of its first averaging window, end run A on an `output_freq` multiple at least two record intervals before forcing ends). Templates: `examples/config_iceberg.yaml`, `examples/config_iceberg_meltwater.yaml`, and NEMO/MITgcm YAML snippets in `docs/iceberg/inputs.md` §7; check with `kelp info`; all options: `docs/iceberg.md`

## Keys

```yaml
# optional: finer sea-bed relief for grounding (data.maps + modules.iceberg.bed_map)
data:
  maps:
    bed:
      path: path/to/ETOPO_2022_bedrock.nc  # 1-D lon-lat bedrock relief (not ice surface), metres
      variable: z
      positive: up                         # up = heights (ETOPO/GEBCO, sea bed negative); down = depths

modules:
  iceberg:                      # 2-D or 3-D, forward (fesom2, fesom14, healpix dual, fvcom, fesomc, C-grid); seeds at depth 0; no other module but tides, no diffusion
    length_m: {source: seed_column, column: 7}     # m, or one number; length and width in either order
    width_m: {source: seed_column, column: 8}      # m
    thickness_m: {source: seed_column, column: 9}  # m, the whole thickness, not the draft
    scale: {source: seed_column, column: 10}       # bergs per particle (default 1.0)
    temp_var: temp              # the run's own output, K or degC
    salt_var: salt              # kg/kg is refused
    atmos_stream: atmos         # u10, v10 (cf_latlon or healpix); 6-hourly or finer where it exists
    ice_stream: ice             # conc, u, v, volume (per area, e.g. m_ice, sivol, SIheff) or thickness (sithick + thickness_source: thickness); daily where it exists
    breakup: none               # none | england2020 (rate/modulus/seed) | huth2022 (modulus/yield_stress, needs decay)
    # bed_map: {map: bed, under: footprint}        # footprint (default, banks) | centre; needs grounding: true
    # giant bergs: basal_law: three_equation, slip_background: 0.03
    # 2-D output: also current: surface, side_melt: neshyba_josberger1980, basal_level: surface, slip_ref: current
    # regional FESOM2/HEALPix, FVCOM, FESOM-C: boundaries_as_coast: true (refused on C-grids); no bed depth: grounding: false
    # silence the warning on records far apart: max_forcing_interval_h, ocean_max_interval_d, ice_max_interval_d
```

## Rules

On FESOM2, FESOM 1.4, HEALPix, FVCOM and FESOM-C set `numerics.sample_interp: barycentric` (the default
`leastsq` is refused in 3-D runs; on C-grids `sample_interp` needs no setting and
`uv_interp: side` is automatic). `numerics.elem_search` accepts `local` or `walk` (choose `walk` on C-grid and unfused runs with many particles, and keep `local` on fused runs; `docs/localization.md` section 7). Set diffusion off,
and keep `numerics.dt` short, about 6 h, also on 5-day or monthly ocean output: a step of days reads a changing wind too rarely and the icebergs drift too far (above one day the run warns). With `rk2`/`rk4` and calendar-month means the step is at most 12 h (`docs/iceberg/inputs.md` §4). `numerics.beaching` has no effect on icebergs.
The `volume` of the ice stream is the ice volume per area (`m_ice`, `sivolu`, `sivol`, `SIheff`), not the floe thickness (for `sithick`, map role `thickness` and set `thickness_source: thickness`). On FVCOM and FESOM-C no `mode.max_levels`. A 3-D run on FESOM2, HEALPix, FVCOM, FESOM-C or `lonlat_centre` needs `w` or `mode.w_source: zero`;
icebergs do not use it (the other C-grid readers compute `w` from side fluxes). Grids with ice-shelf cavities are refused on every C-grid mesh (FESOM2 takes them); where ice shelves are land, their front is a closed coast. On every mesh, steps across land or ice shelves are checked along the straight line from start to end (`docs/beaching.md` section 7), sliding or holding stopped bergs and letting them leave through open C-grid edges as `OUTSIDE`. Statistics: weight `berg_mass` with `budget` (released minus
sum over statuses = melted plus calved mass; on regional C-grids exited bergs stay in `outside`), or `berg_dmelt` (melt only, excludes
calved mass) with `counts` over cells and `status: [surfaced, settled, retired]`;
`quantum` equals `mass_quantum_kg`. The melt is chosen by keys, never in the code:
`basal_law` (`weeks_campbell1973` | `three_equation`), `slip_background`, `side_melt`, `erosion`,
`coeffs`, and `basal_factor` / `side_factor` / `erosion_factor` (0 = off). For giant
icebergs (tens of km) by default `basal_law: three_equation` with
`slip_background: 0.03` and without `basal_gate`: with `weeks_campbell1973` their base melts several
times too slowly; in dense sea ice `lock` makes this melt too large for them, so for
icebergs longer than 80 km by default set `lock_max_length_m: 80000` (m; the ice then does
not carry longer ones; refused with `lock: false`) and compare a run without it: the value
rests on 12 observed icebergs (`docs/iceberg.md` §3.1). Breakup: `breakup: none` (default,
23 properties, 144 B/particle), `england2020` (`breakup_rate_per_day`, `breakup_youngs_modulus`
default `1.0e+8` Pa, `seed` in `modules_seeds`, mean `<= 8`/step; 24 properties, 152 B/particle),
or `huth2022` (`breakup_youngs_modulus` default `1.0e+7` Pa, `breakup_yield_stress` default
`2.5e+5` Pa, needs `decay: true`; 27 properties, 176 B/particle with restart-only `berg_foot*`).
Follow fragments and meltwater with `utils/iceberg_seeds.py` (`docs/iceberg/meltwater.md` §11). **Bed from a map (`bed_map`):** use a finer relief when the coarse ocean mesh smooths banks (`data.maps` + `bed_map: {map: <name>, under: footprint | centre}`, refused with `grounding: false`; adds 4 B/particle for `berg_n_no_map`). Keep `footprint` (default) where bergs should stand on banks; `centre` stops fewer moving bergs but held the standing ones no better than the mesh (`docs/iceberg/bed_map.md` §15). **Sign trap:** ETOPO and GEBCO store heights positive upward (`positive: up`, ocean negative), while bathymetry files store depths positive downward (`positive: down`); use bedrock rather than ice surface, and check the `depth:` line of `kelp info` (land must be negative, ocean positive; metres only, no conversion; `docs/configuration/data.md` §5.3). Every key,
the seed file with ten size classes and the refusals: `docs/iceberg.md`. Templates:
`examples/config_iceberg.yaml`, `examples/config_iceberg_meltwater.yaml`, and C-grid
configurations in `docs/iceberg/inputs.md` §7.
