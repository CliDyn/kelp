# `modules.iceberg`

**For:** icebergs of any size that drift, melt, capsize, break up and run aground.

## Setup

`modules.iceberg` (version `"1"`), 2-D or 3-D, **forward only**, on `fesom2` or `healpix` (`dual`), without diffusion and without any other module. Needs: the sizes (numbers, or columns 7–10 of the seed file; seeds at depth `0`), a 10-m wind stream (`u10`, `v10`, at most 6 h apart), a sea-ice stream (`conc`, `u`, `v`, and `volume` = ice volume per area; at most 1 day), temperature and salinity of the run's own output (daily). 3-D: `numerics.sample_interp: barycentric`. Surface output only: `current: surface`, `side_melt: neshyba_josberger1980`, `basal_level: surface`, `slip_ref: current`. Regional mesh: `boundaries_as_coast: true` (icebergs then collect at the open edges too, and `berg_n_held`/`berg_n_slid` count them). The bed is that of the nearest node: compare `berg_draft` with `berg_water_depth` before any statement on how long bergs rest aground. Giant bergs (tens of km): by default `basal_law: three_equation` with `slip_background: 0.03`, and in sea ice compare with `lock_max_length_m: 80000`. Breakup: `breakup: none` (default, 144 B/particle; large bergs live too long), `england2020` (Poisson draw, `seed` in `modules_seeds`, 152 B/particle), or `huth2022` (foot area, needs `decay: true`, 176 B/particle); breakup on real data has not been compared with observations yet. Chain fragments (run B) and passive 3-D meltwater (run C) with `utils/iceberg_seeds.py` (`--start` = the instant at which the next run starts: its `time.start_date`; without `temporal_interp`, on time means, the middle of its first averaging window, end run A on an `output_freq` multiple at least two record intervals before forcing ends). Templates: `examples/config_iceberg.yaml`, `examples/config_iceberg_meltwater.yaml`; check with `kelp info`; all options: `docs/iceberg.md`

## Keys

```yaml
modules:
  iceberg:                      # 2-D or 3-D, forward (fesom2, healpix dual); seeds at depth 0; alone, no diffusion
    length_m: {source: seed_column, column: 7}     # m, or one number; length and width in either order
    width_m: {source: seed_column, column: 8}      # m
    thickness_m: {source: seed_column, column: 9}  # m, the whole thickness, not the draft
    scale: {source: seed_column, column: 10}       # bergs per particle (default 1.0)
    temp_var: temp              # the run's own output, K or degC
    salt_var: salt
    atmos_stream: atmos         # u10, v10; at most 6 h between records
    ice_stream: ice             # conc, u, v, volume (per area, e.g. m_ice); at most 1 d
    breakup: none               # none | england2020 (rate/modulus/seed) | huth2022 (modulus/yield_stress, needs decay)
    # giant bergs: basal_law: three_equation, slip_background: 0.03
    # 2-D output: also current: surface, side_melt: neshyba_josberger1980, basal_level: surface, slip_ref: current
    # regional mesh: boundaries_as_coast: true; no bed depth: grounding: false
```

## Rules

set `numerics.sample_interp: barycentric` (the default
`leastsq` is refused in 3-D runs), `numerics.elem_search: local`, diffusion off,
`numerics.dt` at most one day. The `volume` of the ice stream is the ice volume per
area (`m_ice`, `sivolu`), not the floe thickness. A 3-D run needs `w`, though
icebergs do not use it. Statistics: weight `berg_mass` with `budget` (released minus
sum over statuses = melted plus calved mass), or `berg_dmelt` (melt only, excludes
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
Follow fragments and meltwater with `utils/iceberg_seeds.py` (`docs/iceberg/meltwater.md` §11). Every key,
the seed file with ten size classes and the refusals: `docs/iceberg.md`. Templates:
`examples/config_iceberg.yaml`, `examples/config_iceberg_meltwater.yaml`.
