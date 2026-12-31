# Configuration: `modules.iceberg`

> **Covers:** icebergs that drift, melt, capsize, ground and break up.
> **Index of the guide:** [configuration.md](../configuration.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/modules/iceberg.py:Iceberg`.

### 8.10 `modules.iceberg` — icebergs that drift, melt, capsize, ground and break up

Full guide with the equations and their sources: `docs/iceberg.md`. Ready
templates: `examples/config_iceberg.yaml` (iceberg run) and
`examples/config_iceberg_meltwater.yaml` (passive 3-D meltwater run seeded by
`utils/iceberg_seeds.py`).

`iceberg` (`kelp.modules.iceberg`, built-in module id `41`, version `"1"`) makes
every particle an iceberg, or `scale` equal ones. An iceberg drifts at the sea
surface (`SURFACED` / `ICEBERG`, code `12`) with the current averaged over its
draft and the wind drift of Wagner et al. (2017a), and moves with sea ice that is
dense and strong (Rackow et al., 2017). It melts at the base and at the sides and
is eroded by waves. It capsizes when it is too narrow for its thickness (Wagner et
al., 2017b), may break up into fragments (England et al., 2020; Huth et al., 2022),
rests while its keel is on the bed (`SETTLED` / `GROUNDED`, code `10`), floats
again when it is thin enough, and ends when it has melted (`RETIRED` / `MELTED`,
code `6`).

```yaml
modules:
  iceberg:
    length_m:    {source: seed_column, column: 7}   # m, [1, 500000], or one number
    width_m:     {source: seed_column, column: 8}   # m; length and width in either order
    thickness_m: {source: seed_column, column: 9}   # m, [1, 1000] (total thickness, not draft)
    scale:       {source: seed_column, column: 10}  # > 0; default 1.0
    temp_var: temp                       # ocean temperature (K or degC); needed with decay
    salt_var: salt                       # ocean salinity (not in kg/kg); needed with basal_gate: freezing, basal_law: three_equation
                                         # or side_melt: rackow2017
    atmos_stream: atmos                  # 10-m wind stream (u10, v10)
    ice_stream: ice                      # sea-ice stream (conc, u, v, volume); needed with lock
    current: draft_mean                  # draft_mean | surface
    lock: true                           # sea-ice velocity lock
    lock_strength: true                  # false: concentration ramp alone
    # lock_max_length_m: 80000           # m, > 0; the ice does not carry longer icebergs; default: no limit
    thickness_source: volume             # volume (per unit area) | thickness
    decay: true                          # false: no melt
    coeffs: martin_adcroft2010           # martin_adcroft2010 | england2020
    basal_law: weeks_campbell1973        # weeks_campbell1973 | three_equation
    basal_level: keel                    # keel | surface
    slip_ref: keel                       # keel | current (needed with current: surface)
    slip_background: 0.0                 # m s-1, [0, 0.3]; for the melt at the base alone
    basal_gate: freezing                 # freezing | none; with basal_law: weeks_campbell1973 only
    # heat_transfer: 1.1e-3              # (0, 0.1]; these three with basal_law: three_equation only
    # salt_transfer: 3.1e-5              # (0, 0.1]
    # ice_temperature: -15.0             # degC, [-60, 0]
    side_melt: merino2016                # merino2016 | neshyba_josberger1980 | rackow2017
    erosion: martin_adcroft2010          # martin_adcroft2010 | england2020
    basal_factor: 1.0                    # [0, 100]; multiplies the melt at the base; 0: off
    side_factor: 1.0                     # the same for the sides
    erosion_factor: 1.0                  # the same for the waves
    slip_floor: 0.01                     # m s-1, [0, 0.1]
    capsize: true
    breakup: none                        # none | england2020 | huth2022 (needs decay: true)
    # breakup_rate_per_day: 4.0          # (0, 100], mean <= 8/step; breakup: england2020 only
    # breakup_youngs_modulus: 1.0e+8     # Pa, [1e6, 1e10]; default 1e8 (england2020), 1e7 (huth2022)
    # breakup_yield_stress: 2.5e+5       # Pa, [1e3, 1e7]; breakup: huth2022 only
    # seed: 7                            # integer in [0, 2**64); breakup: england2020 only
    grounding: true
    # bed_map: {map: bed, under: footprint}  # sea bed from data.maps.bed; under: footprint | centre
    boundaries_as_coast: false           # true required on regional non-C-grid meshes; refused on C-grids
    rho_berg: 850.0                      # kg m-3, (800, 920)
    rho_water: 1025.0                    # kg m-3, [990, 1040); fresh water: about 1000
    c_air: 1.3                           # > 0
    c_water: 0.9                         # > 0
    # gamma: 0.018659                    # [0, 0.1]; default derived from densities and drags
    mass_quantum_kg: 1000.0              # kg, > 0
    max_forcing_interval_h: 6.0          # h; a warning where wind records are further apart
    ocean_max_interval_d: 1.0            # d; the same for the ocean records
    ice_max_interval_d: 1.0              # d; the same for the ice records
```

- **Where it runs:** `fesom2` (node or element velocities), `fesom14`, `fvcom`, `fesomc`, `healpix` (`dual`),
  and C-grid side-velocity meshes (`mesh.nemo_grid: cgrid`, `mesh.type: mitgcm`, `oceananigans`, `mom6`, `icon`, `roms`, `lonlat_centre`),
  2-D or 3-D (z-levels, sigma layers on `fvcom` and `fesomc`, and layers that follow the bottom on `roms`), forward in
  time. Sea ice (`ice_stream`) is read with the reader of the run's mesh; `oceananigans` and
  `fesomc` have none, set `lock: false` there. `numerics.integrator` `euler`, `rk2` or `rk4`; `numerics.elem_search`
  `local` or `walk` ([localization.md](../localization.md) section 7); `numerics.temporal_reconstruction: linear`; `mode.uv_vertical` `layer` or `linear` (on `fesom14` the velocities sit on the levels, so the key stays unset);
  `time.on_exhausted` `stop` or `cycle` (wind and ice repeat with the ocean,
  [aux_streams/repeating.md](../aux_streams/repeating.md)). On `fesom2`, `fesom14`, `fvcom`, `fesomc` and
  `healpix`, `numerics.uv_interp` is `barycentric` or `leastsq` (`barycentric` on `fesom14`); on C-grids,
  `numerics.uv_interp` is set to `side` automatically; cutting `mode.max_levels`
  in 3-D is refused on C-grids and on sigma layers.
- **`numerics.sample_interp`** must be `barycentric` or `nearest` on `fesom2`, `fesom14`, `fvcom`, `fesomc` and
  `healpix` with `side_melt: merino2016` (the default) or `rackow2017`; its own
  default `leastsq` is refused there. On C-grids the averages over the draft need
  no setting; `sample_interp` only chooses how the temperature at the keel is read (linear in
  depth, or `nearest` = the value of the layer).
- **2-D runs** need `current: surface`, and with `decay: true` also `side_melt: neshyba_josberger1980`,
  `basal_level: surface` and `slip_ref: current`; `grounding: false` where the store has no bed;
  `mode.sigma_layer` null or `0` and `mode.sigma_mean: false`.
- **Regional meshes and open edges:** on non-C-grid meshes (`fesom2`, `fesom14`, `fesomc`, `fvcom`, `healpix`) that are regional (a regional extract,
  `mesh.crop_bbox`, or less than 55 % of the globe) `boundaries_as_coast: true` is
  required; every edge of the mesh then acts as a coast, also the open ones. On
  C-grid meshes, closed sides and
  open edges are distinguished by the mesh itself: bergs slide along closed sides
  (`berg_n_slid`), are held where no motion along the coast remains (`berg_n_held`),
  and leave through open edges as `OUTSIDE` (`OUT_OF_BOUNDS`), so regional boxes need
  no `boundaries_as_coast` key and `boundaries_as_coast: true` is refused
  (`docs/iceberg/inputs.md` §7).
- **`slip_ref`** is the water whose speed past the iceberg melts its base: `keel` the
  layer that holds the keel, `current` the current that moves the iceberg.
- **`lock_max_length_m`** (default: none) is a length in metres above which the sea ice does not
  carry an iceberg: while its present length is greater, it drifts as with `lock: false`. Refused
  with `lock: false`. `docs/iceberg.md` §3.1 says when giant icebergs need it.
- **`basal_law`** is the law of the melt at the base: `weeks_campbell1973` (Weeks and Campbell,
  1973, the law of most iceberg models), or `three_equation`, the balances of heat and salt at the base with the freezing point there
  (Jenkins et al., 2010). The second needs `salt_var` and refuses `basal_gate`, whose condition
  it contains. `heat_transfer`, `salt_transfer` and `ice_temperature` are its numbers; `weeks_campbell1973`
  refuses them.
- **`basal_factor`, `side_factor`, `erosion_factor`** multiply the three rates; 0 switches a
  process off. `docs/iceberg.md` §3.1 has a table of all choices and three ready blocks.
- **`slip_background`** is the speed of the water at the base that the ocean output does not
  have, such as tides (not those of `modules.tides`, which are in the current). Both laws add it in quadrature to the slip, before `slip_floor`.
- **`breakup`** is `none` (default), `england2020` (Poisson draw with `breakup_rate_per_day`,
  `breakup_youngs_modulus` default `1.0e+8` Pa, and `seed`; refused if mean pieces per step
  exceeds `8`; active while drifting, `L > 3 l`, and step-end ice concentration `<= 0.5`),
  or `huth2022` (deterministic underwater foot area with `breakup_youngs_modulus` default
  `1.0e+7` Pa and `breakup_yield_stress` default `2.5e+5` Pa; requires `decay: true`;
  no ice concentration cutoff). A key belonging to another breakup scheme is refused.
  Both schemes: `docs/iceberg/physics.md` §10. Further runs with the fragments and the
  meltwater (`utils/iceberg_seeds.py`): `docs/iceberg/meltwater.md`.
- **`bed_map`** (default: none = bed of the mesh): `{map: <name>, under: footprint | centre}`
  (`under` defaults to `footprint`). Takes the sea-bed depth for grounding from the static map
  `data.maps.<name>` (`docs/configuration/data.md` §5.3), falling back to the bed of the mesh
  where the map has no value. Refused with `grounding: false` or when `<name>` is not in
  `data.maps`. Both rules (`footprint` vs `centre`) and how to choose between them:
  `docs/iceberg/bed_map.md` §15.
- **Warnings:** icebergs narrower than a tenth of their thickness (sides in km beside a
  thickness in m); `numerics.dt` above `86400` s (too few looks at a changing wind; melt and
  grounding once per step); wind, ocean or ice records further apart than the three `*_interval_*` keys (plus
  `60` s), where the run goes on with linear interpolation in time
  ([iceberg/inputs.md](../iceberg/inputs.md) §4).
- **Refused:** diffusion, `data.eddy_velocity`, every other physics module but `tides`, backward runs, a release depth
  other than `0`. `numerics.beaching` has no effect on icebergs.
- **Output:** the sizes, the depth of the water (`berg_water_depth`, using the map depth where
  `bed_map` has a value), the mass, the melt by process, and
  (with breakup) `berg_calved` at every record, plus the released mass and ten counters
  once per trajectory (eleven with `bed_map`, adding `berg_n_no_map`; `docs/iceberg/output.md` §8);
  144 bytes per particle with `breakup: none`, 152 bytes with `england2020`, and 176 bytes with
  `huth2022` (which also keeps three restart-only foot properties), plus 4 bytes with `bed_map`
  (148 / 156 / 180 bytes), all in the restart. Global attributes `iceberg_<key>`
  (random seed of `england2020` in `modules_seeds`; with `bed_map`, `iceberg_bed = "map"` and
  `iceberg_bed_map = "<file>, <variable>, <under>"`).
- **Statistics weights:** with `statistics.weights` on `berg_mass` or `berg_dmelt`,
  `quantum` must equal `mass_quantum_kg` and `units` must be `kg`. For `berg_mass`,
  `max` must not be below the largest released mass of a particle (released minus sum over
  statuses equals melted plus calved mass). Weighted items with `berg_dmelt` need
  `every_steps: 1` (`berg_dmelt` holds melt only, not calved mass).
- **Tests:** `tests/test_iceberg_kernels.py`, `tests/test_iceberg_config.py`,
  `tests/test_iceberg_runs.py`, `tests/test_iceberg_restart.py`,
  `tests/test_iceberg_maps.py`, `tests/test_maps_config.py`,
  `tests/test_maps_reader.py`, `tests/test_map_sampling.py`,
  `tests/test_iceberg_statistics.py`, `tests/test_iceberg_seeds.py`, `tests/test_iceberg_chain.py`,
  `tests/test_column_mean.py`, `tests/test_coast_hold.py`,
  `tests/test_grounded_status.py`, `tests/test_column_requirements.py`,
  `tests/test_step_inputs.py`, `tests/test_property_reset.py`,
  `tests/test_column_terms.py`, `tests/test_column_loop.py`,
  `tests/test_side_column.py`, `tests/test_side_coast.py`,
  `tests/test_side_iceberg_setup.py`, `tests/test_side_iceberg_runs.py`, and
  `tests/test_physics_ast.py`.
