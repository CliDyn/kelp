# Sea ice on C-grid models (NEMO, MITgcm)

> **Covers:** which C-grid ice files fit, how velocity, concentration, thickness, land, and coastal gates work on meshes with velocities on the cell sides, the refusal of non-U/V speeds, and YAML configurations for NEMO and MITgcm in both modes.
> **Index of the guide:** [sea_ice.md](../sea_ice.md); the sections keep their numbers over all its pages.
> **Code:** `src/kelp/numerics/side_ice.py:side_ice`, `src/kelp/numerics/side_ice.py:side_lock_stage`, `src/kelp/numerics/side_ice.py:side_ice_step`, `src/kelp/numerics/side_ice.py:side_ice_inputs`, `src/kelp/readers/_sides.py:SideStreams`, `src/kelp/readers/_sides.py:refuse_speeds_on_land`.

## 14. C-grid models (NEMO `cgrid`, MITgcm)

Both modes of `modules.sea_ice` run on meshes whose velocities sit on the cell sides (`mesh.type: nemo` with `nemo_grid: cgrid`, and `mesh.type: mitgcm`; for `icon`, `mom6`, `roms` and `lonlat_centre` see [§15](more_models.md)):

- **`mode: pure`** runs in 2-D (`mode.Fdrift2D: true`, `mode.Fdrift3D: false`, horizontal diffusion off), with the ice speeds as the run's own velocity field (`numerics.uv_interp: side`, the default on C-grid meshes).
- **`mode: two_state`** runs in 2-D and 3-D z-level runs, with the ocean as the primary velocity field and the ice read from a `data.aux_streams` entry whose `reader` is the reader of the run's own mesh (`nemo` or `mitgcm`) on the same grid.

### 14.1 Which files fit

Ice speeds must be the normal speeds at the U and V points of the C-grid, in m s^-1, representing the velocity of the ice itself (not multiplied by concentration, and not ice volume or mass transports such as `SIuheff` or `siumtrans`). Concentration and thickness sit at the cell centres (T points).

| Model and output | Velocity points | Supported |
|---|---|---|
| NEMO 4.2, 5.0 (SI3): `uice`, `vice`, `sivelu`, `sivelv` | U, V | yes (`icevel` is a T-point speed) |
| NEMO 3.6 (LIM3): `uice_ipa`, `sivelu` | U, V | yes (older T-point outputs are caught by the closed-side refusal) |
| CMIP6 daily `siu`, `siv` of IPSL-CM6A-LR, CNRM-CM6-1, CNRM-CM6-1-HR, CNRM-ESM2-1, CanESM5 | U, V | yes |
| CMIP6 daily `siu`, `siv` of ECMWF-IFS-LR (NEMO 3.4, LIM2) | T | refused |
| MITgcm `pkg/seaice` built with `SEAICE_CGRID`: `SIuice`, `SIvice` (`SIarea`, `SIheff` at T; `SIheff` is the ice volume per area: `volume_var`, or role `volume` of a stream) | U, V | yes |
| MITgcm without `SEAICE_CGRID`; CICE coupled to NEMO | F (B-grid corners) | no (not detectable from the file) |

Variable names and coordinate attributes in a file do not guarantee the stagger: NEMO output definitions can attach T-grid coordinates to U-point velocities.

**Refusal of speeds not on U and V points.** A C-grid sea-ice model masks normal speeds to zero (or missing) on closed sides along land, whereas cell-centred (T-point) speeds averaged onto the sides are non-zero there. Whenever KELP reads an ice velocity record on a C-grid, any finite non-zero speed on a closed side stops the run with:

```text
sea ice: <n> closed cell sides have a speed: these are not the normal speeds at the U and V points of the grid (<u_var>, <v_var>)
```

For an auxiliary stream the message is prefixed by `data.aux_streams.<name>: `. The check runs on the first record that is read (for an auxiliary stream, `open_stream` scans forward from record 0 to the first record with any non-zero speed before any output; for `mode: pure`, preflight reads the start record and MITgcm `prepare` reads record 0) and on every later record when it is read. A file whose ice along the coast stands still in the checked initial record and moves onto closed sides only later is therefore refused in the middle of the run. B-grid corner speeds pass this check because they are zero on coastal corners; `kelp info` states `taken as normal speeds at the U and V points` as a reminder to verify the output grid.

On NEMO global rasters with halo or north-fold copies, empty (`NaN`) copies pass while two different finite values at the same canonical point are refused after the closed-side check.

**Records more than one day apart.** Both modes give a warning and run, for example with the 5-day means that are common in MITgcm archives. The drift of such means is too slow, and interpolating them to daily files does not change that ([pure.md](pure.md), "Cadence on the source stamps").

**Units and daily means.** Concentration units (fraction in SI3 and MITgcm, percent in CMIP6) are decided from the values as on other meshes ([§7](data_checks.md)). In NEMO SI3, ice-free water carries 1 % of the ocean velocity below the ice threshold; a daily mean of raw NEMO output over a cell that was ice-covered for only part of the day mixes hours of that 1 % ocean velocity into the mean. `mesh.rotation` does not rotate side speeds because the flux scheme works in each cell's own axes.

### 14.2 Cell-based velocity, concentration, thickness, and land

- **When a cell has an ice velocity.** The cell that contains the particle decides: it has an ice velocity where its concentration reaches `conc_floor` (`A >= conc_floor`) and all four of its side speeds are finite numbers. A closed side has speed 0 from the mesh's own mask. Neighbouring cells are not checked for ice, so ice moves up to the outer side of the last ice-covered cell and along coasts and one-cell channels without crossing closed sides.
- **Missing side speeds.** If an open side of an ice-covered cell has no finite value (which can happen at thin ice edges in CMIP6 files where `siu` and `siv` are written only where the file's own cell has ice), that cell counts as having no ice velocity (all-masked) and is not filled from the opposite side. Between two records in which the cell has ice, both must hold finite values for the cell to have an ice velocity.
- **Ice that comes or goes between two records.** Where the cell has ice in only one of the two records (its concentration reaches `conc_floor` there and not in the other), the speeds of that record hold for all the time between them. What the other record holds as a speed, 0 or nothing or the speed of the water, is no speed of ice and is not blended in.
- **Concentration and thickness.** Both are read as the values of the containing cell and blended linearly in time between records. In `mode: pure`, the trajectory store stamps `ice_conc_interp = "cell value"`, `ice_vector_frame = "none: speeds through the cell sides"`, and (in forward runs) `ice_end_meaning = "concentration below conc_min at the particle (melt, divergence or drift into open water), or no ice velocity in the cell"`.
- **Missing concentration.** A wet cell without a concentration value counts as water without ice (`A = 0`), also in the blend between two records.
- **Missing thickness.** Published ice files often omit thickness (`NaN`) where there is no ice. In a wet cell with no thickness value, the thickness is unknown (`thick_ok = False`), so `ice_thick_*` stay unset at that moment, including at any time between a record with a number and one without a number.
- **Stages on land and steps onto or across land.** A Runge-Kutta stage that falls in a dry cell has ice velocity 0 (as water does) and does not count as an all-masked stage (it does not retire the particle in `mode: pure` or force a release in `mode: two_state`). A step that ends on land or crosses land into water behind it ([beaching.md](../beaching.md) section 7) is handled as in water (`tracking._end_on_land`): it reverts to the step-start position and ends `OUTSIDE` (`OUT_OF_BOUNDS`), or strands as `BEACHED` (`NONE`) when `numerics.beaching` is enabled with `on_failure`, with no ice end, no forced release, and no time added to `ice_time_in`. With `beaching` `criteria: [on_failure]` and `resuspension: auto`, a particle that strands on land and is released back to `ALIVE` in the same step continues moving; `ice_time_in` counts that step in `mode: two_state` and does not count it in `mode: pure` (on every mesh, [section 11](output.md)).
- **Coastal and depth gates.** For `landfast_gate: coastal_element`, coastal cells on a C-grid are the wet cells that own at least one closed side (`SideGrid.closed_sides`), excluding open edges of a regional mesh and tile joints. For `landfast_gate: depth` and `H_entrain`, the bed depth is the floor of the containing cell on a C-grid with levels (in both 2-D and 3-D), and the depth of the nearest node when the mesh has no levels.

### 14.3 Example configurations (NEMO and MITgcm)

The snippets below show the required keys for each model and mode. All four load with `kelp info` and `kelp run`.

#### NEMO `cgrid`, `mode: pure` (2-D)

Set `data.ncinput` to the file holding concentration (and thickness, if used; with one file per variable, as in CMIP6, put the second file in `data.ncinput_scalars`), `data.ncinput_u` and `data.ncinput_v` to the velocity files (all three may point to the same file), and `mode.var_u` / `mode.var_v` explicitly:

```yaml
mode:
  Fdrift2D: true
  Fdrift3D: false
  var_u: siu
  var_v: siv
  track_failure_reason: true

numerics:
  dt: 3600.0
  integrator: rk4
  temporal_interp: true
  uv_interp: side

mesh:
  type: nemo
  meshpath: path/to/mesh_mask.nc
  nemo_grid: cgrid
  rotation: fesom2

data:
  ncinput: path/to/siconc_SIday.nc
  ncinput_u: path/to/siu_SIday.nc
  ncinput_v: path/to/siv_SIday.nc
  ncinput_scalars: path/to/sithick_SIday.nc
  inicloud: path/to/seeds.dat
  output_path: out_nemo_ice_pure.zarr
  time_stamp: centre
  time_window: calendar_day

time:
  start_time_idx: 0
  n_steps: 240

modules:
  sea_ice:
    mode: pure
    conc_var: siconc
    conc_floor: 0.01
    conc_min: 0.15
    diagnostics: true
    thickness_var: sithick
```

#### NEMO `cgrid`, `mode: two_state` (3-D; set `Fdrift2D: true`, `Fdrift3D: false` for 2-D)

```yaml
mode:
  Fdrift2D: false
  Fdrift3D: true
  track_failure_reason: true

numerics:
  dt: 3600.0
  integrator: rk4
  temporal_interp: true
  uv_interp: side

mesh:
  type: nemo
  meshpath: path/to/mesh_mask.nc
  nemo_grid: cgrid
  rotation: fesom2

data:
  ncinput: path/to/nemo_grid_T.nc
  ncinput_u: path/to/nemo_grid_U.nc
  ncinput_v: path/to/nemo_grid_V.nc
  inicloud: path/to/seeds_3d.dat
  output_path: out_nemo_ice_two_state.zarr
  time_stamp: centre
  time_window: calendar_day
  aux_streams:
    ice:
      reader: nemo
      path:
        - path/to/siu_SIday.nc
        - path/to/siv_SIday.nc
        - path/to/siconc_SIday.nc
        - path/to/sithick_SIday.nc
      time_stamp: centre
      time_window: calendar_day
      variables:
        u: siu
        v: siv
        conc: siconc
        thickness: sithick

time:
  start_time_idx: 0
  n_steps: 240

modules:
  sea_ice:
    mode: two_state
    stream: ice
    conc_floor: 0.01
    A_in: 0.40
    A_out: 0.15
    diagnostics: true
    thickness_source: thickness
```

#### MITgcm, `mode: pure` (2-D)

```yaml
mode:
  Fdrift2D: true
  Fdrift3D: false
  var_u: SIuice
  var_v: SIvice
  track_failure_reason: true

numerics:
  dt: 3600.0
  integrator: rk4
  temporal_interp: true
  uv_interp: side

mesh:
  type: mitgcm
  meshpath: path/to/mitgcm_grid.nc

data:
  ncinput: path/to/mitgcm_seaice.nc
  inicloud: path/to/seeds.dat
  output_path: out_mitgcm_ice_pure.zarr
  time_averaging: mean

time:
  start_time_idx: 0
  n_steps: 240

modules:
  sea_ice:
    mode: pure
    conc_var: SIarea
    conc_floor: 0.01
    conc_min: 0.15
    diagnostics: true
    volume_var: SIheff
```

#### MITgcm, `mode: two_state` (3-D; set `Fdrift2D: true`, `Fdrift3D: false` for 2-D)

```yaml
mode:
  Fdrift2D: false
  Fdrift3D: true
  track_failure_reason: true

numerics:
  dt: 3600.0
  integrator: rk4
  temporal_interp: true
  uv_interp: side

mesh:
  type: mitgcm
  meshpath: path/to/mitgcm_grid.nc

data:
  ncinput: path/to/mitgcm_ocean.nc
  inicloud: path/to/seeds_3d.dat
  output_path: out_mitgcm_ice_two_state.zarr
  time_averaging: mean
  aux_streams:
    ice:
      reader: mitgcm
      path: path/to/mitgcm_seaice.nc
      time_averaging: mean
      variables:
        u: SIuice
        v: SIvice
        conc: SIarea
        volume: SIheff

time:
  start_time_idx: 0
  n_steps: 240

modules:
  sea_ice:
    mode: two_state
    stream: ice
    conc_floor: 0.01
    A_in: 0.40
    A_out: 0.15
    diagnostics: true
    thickness_source: volume
```

MITgcm `SIheff` is the grid-cell-mean effective ice thickness (ice volume per unit cell area), so it is passed as `volume_var` in `mode: pure` and as role `volume` with `thickness_source: volume` in `mode: two_state`.
