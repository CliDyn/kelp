# `modules.dvm`

**For:** vertically migrating organisms (zooplankton, copepods, micronekton, sound-scattering layers, phytoplankton performing diel vertical migration or depth keeping).

## Setup

`modules.dvm` in 3-D (`mode.Fdrift3D: true`, **forward only**; supported on FESOM2, FESOM 1.4, HEALPix, all C-grid meshes (NEMO `cgrid`, MITgcm, Oceananigans, MOM6, ICON-O, ROMS, `lonlat_centre`) and sigma layers (FESOM-C, FVCOM); refused in 2-D, backward, and with `rk45`): `rule: solar_switch` (`day_band`, `night_band`, `h_c` default `0` deg or `-6`/`-12` deg for polar twilight, reverse migration allowed, optional `write_phase: true` for `uint8` `dvm_phase`), `isolume` (`i_pref`, clear-sky `light: {source: solar, i_zen, ...}` or auxiliary-stream `light: {source: swr | par0, stream, units, ...}` and `attenuation: {kind: constant, k_c}` or `{kind: chl, stream, ...}` via `data.aux_streams`; `docs/aux_streams.md`, `examples/config_dvm_field_light.yaml`), or `fixed_band` (`band`, no solar time needed); `w_down`/`w_up` in `[1e-5, 0.3]` m/s; solar rules need a time axis with a calendar epoch in a supported calendar (`standard`/`gregorian`/`proleptic_gregorian`, `noleap`/`365_day`, `360_day`/`all_leap`/`366_day`) and automatically un-rotate coordinates under `mesh.rotation` (field-light runs check calendar epochs and cadence `<= 3 h` via their streams); combines by summation with `modules.buoyancy` inside each sub-step (use `clamp_alive` on buoyancy if resting swimmers should stay `ALIVE`); raises `N_sub` automatically via `"set"` guards over the whole wet column even with `A_z` off — check `N_sub`, `Solar time:` / `Auxiliary streams`, and outer-step warnings with `kelp info` (`docs/configuration/module_dvm.md` §8.2, `kelp-config`)

## Keys

```yaml
modules:
  dvm:
    rule: solar_switch            # solar_switch (default) | isolume | fixed_band
    w_down: 0.01                  # m/s in [1.0e-5, 0.3]; w_up defaults to w_down if omitted
    w_up: 0.01
    day_band: [100.0, 150.0]      # solar_switch: [z_t, z_b] in m, 0 <= z_t <= z_b (shallower day_band = reverse migration)
    night_band: [0.0, 30.0]       # solar_switch
    h_c: 0.0                      # solar_switch: switch elevation in [-18.0, 10.0] deg (default 0.0; -6/-12 for polar twilight)
    # write_phase: false          # solar_switch only: write uint8 dvm_phase per record (0 night, 1 day; restart=False)
    # band: [50.0, 80.0]          # fixed_band only (no dt_switch, no h_c)
    # i_pref: 5.0e-3              # isolume: > 0, same units as light.i_zen (solar) or light.units (swr/par0)
    # light: {source: solar, i_zen: 1.0, i_s: 1.0e-6}                    # isolume: solar | swr {stream, units: W m-2, f_par} | par0 {stream, units}
    # attenuation: {kind: constant, k_c: 0.04}                            # isolume: constant {k_c in [0.02, 2.0]} | chl {stream, k_w, a_chl}
    # deadband: 0.0               # isolume: >= 0 m
    # z_min: 0.0                  # isolume: >= 0 m
    # z_max: null                 # isolume: null (local bed) or >= z_min m
    dt_switch: 600.0              # solar_switch and isolume only: >= 1.0 s (default 600.0)
```

## Rules

forward only (`mode.time_dir < 0` refused); keys of
another rule are refused (e.g. `dt_switch` under `fixed_band`); `w_down` and
`w_up` must lie in `[1.0e-5, 0.3]` m/s (at least one required). `solar_switch`
and `isolume` compute clear-sky solar elevation at the particle's geographic
`(lon_geo, lat_geo)` (un-rotated from `mesh.rotation`) and sub-step solar
time `n_j2000`, so they require a forcing time axis with a calendar epoch
(`seconds since ...`) in a supported calendar (`standard`/`gregorian`/
`proleptic_gregorian`, `noleap`/`365_day`, `360_day`/`all_leap`/`366_day`;
`julian`, `none`, or epochless axes are refused unless `rule: fixed_band`).
Field light sources (`light.source: swr`, role `swr` in `W m-2`, with optional `f_par` in
`[0.4, 0.5]`; or `par0`, role `par` in `W m-2` / `umol m-2 s-1`, top level of 3-D fields)
and chlorophyll attenuation (`attenuation.kind: chl`, role `chl` in `mg m-3`; 3-D only from a
stream on the nodes of the run, 2-D from any)
read auxiliary streams declared under `data.aux_streams` (`docs/aux_streams.md`,
`examples/config_dvm_field_light.yaml`): KELP converts no units, requires
light stream cadence `<= 3 h` (warns `> 1 h`), holds field cues over the
outer step (emitting an outer-step `dt_switch` warning when `|dt| > dt_switch`
instead of a sub-step guard), and checks calendar epochs through the streams
rather than solar calendar mapping. Preflight automatically raises `N_sub`
via `"set"` guards (`0.5 * dz_min / max(w_down, w_up)` over the whole wet
column so shards get equal `N_sub`; on sigma meshes `dz_min` is the smallest
`|Δσ|` times the median wet depth (or, where levels differ from node to node,
the median over wet nodes of each node's thinnest layer), so columns much shallower than the median
can cross more than half a sigma layer per sub-step; plus `dt_switch` for
solar rules) even
with `A_z` off, and emits an outer-step warning when `max(w_down, w_up) *
|dt| > 0.5 * dz_min`. Stateless except for optional `write_phase: true`
(`solar_switch` only: writes `dvm_phase`, `uint8`, 1 B per particle-record,
`restart=False` so omitted from restarts, unaffected by `output_float32`).
When paired with
`buoyancy`, the two speeds sum in each sub-step (`buoyancy`'s boundary
outcomes still fire on clipped bands if `w_sink` pushes into the boundary;
use `clamp_alive` if resting swimmers should remain `ALIVE`). Check `kelp
info config.yaml` for `N_sub`, `Solar time:`, and outer-step warnings. Full
schema and refusals: `docs/configuration/module_dvm.md` §8.2.
