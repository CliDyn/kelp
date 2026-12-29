# `modules.windage` and `modules.stokes`

**For:** floating marine debris, drifters, or passive surface tracers pushed by 10-m wind and/or wave-induced Stokes drift (for oil spills with weathering/entrainment use `modules.oil`, [oil.md](oil.md)).

## Setup

`modules.windage` and/or `modules.stokes` in 2-D or 3-D (`mode.uv_vertical: layer` or `linear`; unset on `fesom14`) on `fesom2`, `fesom14`, `healpix` (`dual`), `fesomc`, `fvcom`, or C-grid meshes (NEMO `cgrid`, `mitgcm`, `oceananigans`, `mom6`, `icon`, `roms`, `lonlat_centre`, with `uniform` or 3-D `hastings1970` diffusion -- isotropic in 3-D -- optional vertical `A_z` mixing in 3-D, and the coast rule ending particles pushed onto or across land as `OUTSIDE` or stranding them as `BEACHED` with `numerics.beaching` `criteria: [on_failure]`; `docs/beaching.md` section 7), forward or backward, with `euler`/`rk2`/`rk4`, linear time reconstruction, diffusion off or `split`/`split_rk` (refused with `modules.sea_ice` in `mode: pure` -- allowed with `mode: two_state`, where locked particles discard them --, with `modules.iceberg`, `windage` also with `modules.oil` -- on `nemo` `tpoint`/`rk45`/`pchip`, with horizontal-velocity statistics items, and in 2-D with `sigma_layer` not null/0 or `sigma_mean: true`): declare the wind (`u10`/`v10` in `m s-1`) and/or wave (`ust0`/`vst0` in `m s-1`, plus `hs` in `m` and `tm01`/`tm02`/`tp` in `s` in 3-D) archives under `data.aux_streams` (`cf_latlon`, `healpix` with any `nside` on any ocean mesh, or `fesom2`, `fesom14`, `fvcom` (`uwind_speed`, `vwind_speed` of its files) on the run's own mesh; coarser forcing than `max_forcing_interval_h`, 6 h by default, runs with a warning and loses the drift by changing winds); set `windage.wind_factor` as a fraction in `[0, 0.1]` (or `{source: seed_column, column: 7}`), plus `windage.stokes_attribution` (`fitted_with_stokes` / `fitted_without_stokes` / `unknown`) whenever `windage` runs beside `stokes` (`source: waves`); for `stokes` without a wave archive in 2-D only, set `source: wind_fraction` with `wind_fraction` in `(0, 0.03]` (refused with `windage`); prefer `on_missing: zero` (default, writing 1-D `stokes_missing_steps`) for coastal wave products and land-filled reanalysis wind for `windage`. Template: `examples/config_surface_drift.yaml`; verify `Modules:`, `Auxiliary streams`, and `Velocity terms:` with `kelp info` (`docs/surface_drift.md`, `docs/configuration/module_surface_drift.md` section 8.4, `docs/configuration/module_surface_drift.md` section 8.5)

## Keys

```yaml
modules:
  windage:                      # 2-D or 3-D (fesom2, fesom14, healpix dual, fesomc, fvcom, or C-grid; needs data.aux_streams)
    stream: atmos               # required: data.aux_streams entry with roles u10, v10 (m s-1)
    wind_factor: 0.03           # required: fraction in [0, 0.1] (0.03 = 3 %), or {source: seed_column, column: 7}
    depth: 0.1                  # 3-D taper depth in (0, 10] m, or surface_only (2-D always w = 1)
    relative_wind: false        # true subtracts stage physical ocean velocity
    stokes_attribution: fitted_without_stokes   # required with stokes (source: waves); refused without stokes
    max_forcing_interval_h: 6.0 # hours; a warning where wind records are further apart
  stokes:                       # 2-D or 3-D (fesom2, fesom14, healpix dual, fesomc, fvcom, or C-grid; needs data.aux_streams)
    source: waves               # waves (default) | wind_fraction (2-D only, refused with windage)
    stream: waves               # required: roles ust0, vst0 (+ hs, tm01/tm02/tp in 3-D) or u10, v10 (wind_fraction)
    profile: phillips           # phillips | exponential | monochromatic (waves)
    transport_factor: 0.86      # c_V in (0, 1] (waves)
    period_kind: tm01           # tm01 | tm02 | tp (waves; names period role, not converted)
    on_missing: zero            # zero (+0.0, counted in stokes_missing_steps) | fail (waves)
    # wind_fraction: 0.015      # c_s in (0, 0.03] (required with source: wind_fraction)
    max_forcing_interval_h: 6.0 # hours; a warning where wave/wind records are further apart
```

## Rules

2-D or 3-D (`mode.uv_vertical: layer` or `linear`; unset on `fesom14`) on `fesom2`, `fesom14`, `fesomc`, `fvcom`, `healpix`
(`dual`), or C-grid meshes (`nemo` `cgrid`, `mitgcm`, `oceananigans`, `mom6`, `icon`, `roms`, `lonlat_centre`; with
`uniform` or 3-D `hastings1970` diffusion -- isotropic in 3-D -- and the coast rule ending
particles pushed onto or across land as `OUTSIDE`, or stranding them as
`BEACHED` with `numerics.beaching` `criteria: [on_failure]`; on every mesh,
KELP checks the straight line of each step against the coast (`docs/beaching.md`
section 7), though `dt` should still stay short against the scales of the flow
and the coast because a stopped step ends at its start position), `euler`/`rk2`/`rk4`, linear time reconstruction, diffusion off or
`uniform` / 3-D `hastings1970` with `split` (2-D RK2/RK4 on `fesom2`/`fesomc`/`fvcom`/`healpix`: also `em`/`m1`
with `split_rk`), any `mesh.rotation`, forward or backward
(refused on `nemo` `tpoint`,
HEALPix `pixel`, `rk45`, `pchip`, `combined`, with
`modules.sea_ice` in `mode: pure` -- allowed with `mode: two_state`, where
locked particles discard the terms -- with horizontal-velocity statistics
items, and in 2-D with `mode.sigma_layer` not null/0 or `mode.sigma_mean:
true`). Both read
`data.aux_streams` (`cf_latlon`; `healpix` at any `nside`, on any ocean mesh,
no remap needed; `fesom2`, `fesom14`, or `fvcom` on the run's own mesh) with
strict units (`m s-1`, `m`, `s`) and warn where records are further apart than
`max_forcing_interval_h` (6 h by default; prefer hourly to 6-hourly wind,
`docs/surface_drift/setup.md` §3.3). `windage.wind_factor` is a **fraction**
in `[0, 0.1]` (not percent) or `{source: seed_column, column: k}` (`k >= 7`,
not written to trajectory output); pairing `windage` with `stokes` (`waves`)
requires `windage.stokes_attribution` (`fitted_with_stokes`,
`fitted_without_stokes`, or `unknown`), and pairing `windage` with
`stokes` (`source: wind_fraction`) is refused. A passive particle in a 3-D run
follows the water and does not stay at the surface; a few centimetres of
sinking already weaken a wind drift with the default taper of `0.1 m` (and with
`depth: surface_only` the wind is lost in the first steps, on every mesh), so
even seeds placed at `z = 0` without vertical mixing draw a warning from
`modules.windage`. For floating objects use a 2-D run, or pair `windage` with
a rising speed in `modules.buoyancy` (`w_sink` below 0, e.g. `-0.004`, with
`surface_outcome: to_surfaced` -- or `clamp_alive` without vertical mixing --
which gives practically the 2-D tracks). On a FESOM2 mesh with ice-shelf
cavities (3-D) the front of a shelf stops floating particles with either
value, also where the ice is thin; they drift on along it
(`docs/vertical/ice_shelves.md` §6.4). In 2-D, `stokes` (`waves`)
requests only `ust0`/`vst0` (no `hs` or period needed); in 3-D, `hs` and
`<period_kind>` (`tm01` default; `tm02`/`tp` recorded without conversion)
are required. Default `on_missing: zero` sets missing `ust0`/`vst0` (coastal
band or ice mask) to `+0.0` and writes the 1-D `(trajectory,)` `int32`
summary `stokes_missing_steps` (unaffected by `output_float32`). Template:
`examples/config_surface_drift.yaml`. Full guide: `docs/surface_drift.md`,
`docs/configuration/module_surface_drift.md` §8.4, `docs/configuration/module_surface_drift.md` §8.5.
