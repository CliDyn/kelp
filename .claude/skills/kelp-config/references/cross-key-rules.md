# Rules between keys

The rules come from `docs/configuration.md`; [SKILL.md](../SKILL.md) step 4 names the ones that fail most often.

- `var_u: unod`/`vnod` (node-layout velocities), HEALPix and the NEMO T-point
  path require `numerics.uv_interp: barycentric` — `leastsq`/`edge_leastsq` fail at
  startup (element-centre math); NEMO `nemo_grid: cgrid` (skill `kelp-nemo`) and
  `mesh.type: mitgcm`, `oceananigans`, `mom6`, `icon`, `roms`, `lonlat_centre` (skills `kelp-mitgcm`, `kelp-oceananigans`,
   `kelp-mom6`, `kelp-icon`, `kelp-roms`, `kelp-lonlat`) set `uv_interp: side` themselves. FESOM-C `u2d`/`v2d`, FVCOM `u`/`v` and FESOM2 `u`/`v` are
  ELEMENT layout: keep `leastsq` (default, fused); decide from the variable's
  dimension (`elem` vs `nod2`), never from the name.
- 3-D horizontal diffusion: `scheme: uniform` (one number) or `hastings1970` with `var_kh` (every 3-D mesh but NEMO `tpoint`; `viscofh` of FVCOM needs `var_kh_factor`, skill `kelp-fvcom`; refused in 2-D and with periodic windows; `docs/diffusion/varying_in_3d.md`); `em`/`m1` raise (on
  side-velocity meshes such as NEMO `cgrid` and MITgcm, `kh_zonal` and
  `kh_meridional` must be equal in 3-D, `nemo_partial_cells` must be
  `shrunk`, and kicks into dry cells, across land or closed raster borders
  (`docs/beaching.md` section 7) are rejected). On every z-level mesh a step of the bed is a wall (no key; `docs/vertical/bounds.md` §4), and a horizontal kick that would end below the bed of the end cell is refused (vertical `A_z` mixing reflects at the cell bed). Vertical `A_z` mixing, next bullet, is separate.
- `mode.w_source: zero`, `continuity` (w from u and v, for `fvcom` files without `omega`; both 3-D only): not together with `mode.var_w`, `mode.w_positive` or
  `data.ncinput_w`; `file` is refused where the reader computes w (NEMO `cgrid`, MITgcm,
  Oceananigans, MOM6, ICON-O, ROMS).
- NEMO `cgrid` 3-D on output whose `e3t` changes in time: `mesh.moving_layers`
  stays at `auto`; without `e3u`, `e3v` in the files set
  `mesh.nemo_side_thickness` by the NEMO version (skill `kelp-nemo`, point 6).
  `w` in `statistics` items is then refused.
- `data.eddy_velocity` (FESOM2, 3-D only) adds the eddy-induced velocity of a coarse model run to the current:

  ```yaml
  data:
    eddy_velocity:
      path: path/to/folder      # with bolus_u, bolus_v, bolus_w .fesom.<year>.nc
      axes: fesom2              # required: fesom2 / [alpha, beta, gamma] / geographic
  ```

  `axes` is never guessed: FESOM2 leaves `bolus_u`, `bolus_v` on its rotated grid although it turns the currents, and a wrong
  value mostly gives no message, only a wrong direction. Ask for `namelist.config` (`alphaEuler`, `betaEuler`, `gammaEuler`)
  and whether the files were turned afterwards or written through XIOS (`docs/eddy_velocity/axes.md`). It has time keys of its own;
  the default is means stamped at the end. Stamps at the middle (newer FESOM2, variable `time_bounds`) need
  `time_stamp: centre` + `time_window`, here and, apart from it, in `data` for the currents; the run warns only when the
  files have `time_bounds` (`docs/eddy_velocity/time.md`). Refused with `w_source: zero`,
  `modules.iceberg`, `modules.buoyancy.resuspend`.
- MITgcm 3-D: `mesh.moving_layers` has no `auto`. Set `rstar` or `off` by the namelist of the model run (skill
  `kelp-mitgcm`, checklist 4); `rstar` needs `ETAN`, and `UVELMASS`/`VVELMASS` are refused without the key.
- ROMS 3-D: no `mesh.moving_layers`, the layers always move with `zeta`, which must be in `data.ncinput`. `mesh.vertical_transform` only for
  files without `Vtransform` (skill `kelp-roms`, checklist 4).
- Vertical mixing = `diffusion.az_enabled: true` + `az_const` (m^2/s) or
  `var_az`, a field of the model, on every 3-D reader: on FESOM2 z-levels (`Av`),
  FESOM 1.4 (`Kv` in `<runid>.<year>.oce.diag.nc` on an ASCII mesh, or a level-wise field; `docs/diffusion.md` §7),
  FESOM-C sigma (`snu` or `Kv` on nodes and interfaces; `Av` on elements refused;
  `docs/diffusion.md` §7), FVCOM sigma (`kh`; `km` warns), HEALPix dual mesh
  (on the `K` interfaces, in `ncinput` or `ncinput_scalars`), and all
  side-velocity readers at cell centres on layer interfaces (from `ncinput` or
  `ncinput_scalars`; layer centres refused; viscosities warn): NEMO `cgrid`
  (`votkeavt`/`avt`/`difvho`), MITgcm (`KPPdiffT`/`KPPdiffS`/`GGL90Kr`), MOM6
  (`Kd_interface`/`Kd_heat`/`Kd_salt`/`difvho`/`difvso` on remapped `z_i`),
  ICON-O (`A_tracer_v_to`/`A_tracer_v_so`/`difvho`/`difvso`), Oceananigans
  (`κc`/`κᶜ`), ROMS (`AKs`/`AKt`), and `lonlat_centre`. 3-D only, requires
  `enabled: true`, rejected with `em`/`m1`; `az_const: 0` with no `var_az` is
  silently dormant. With `var_az`, `az_dt_sub_max` defaults to `300.0` s (`null`
  with `az_const`).
- `em`/`m1` + `rk2`/`rk4` requires explicit `composition: split_rk`.
- `em`/`m1` + `euler` (auto-`combined`) requires `uv_interp: leastsq` —
  `barycentric`/`edge_leastsq` fail at startup, before the writer.
- `numerics.elem_search` defaults to `null` (auto: `walk` on C-grid
  side-velocity meshes, `local` elsewhere; a named value stays) and gives
  bit-identical results everywhere `local` runs except `rk45`. Choose `walk`
  where there is no whole-step compiled kernel (C-grid runs, unfused paths,
  3-D `rk4`) and keep `local` where a whole-step kernel runs (`leastsq` warns
  and ignores it; fused barycentric kernels switch off; full table in
  `docs/localization.md` section 7).
- 3-D node-layout + `rk2`: set `w_interp: barycentric` (or `nearest`)
  explicitly — the default `leastsq` silently takes the slow unfused path.
- 3-D file whose vertical velocity has no `positive` attribute: write
  `mode.w_positive` explicitly, with the regional-mean number that decided it in a
  comment (equatorial upwelling; see `kelp-run` step 4). MITgcm, Oceananigans, MOM6, ICON-O, ROMS and NEMO `cgrid` compute w, and FVCOM takes `omega` as positive up: leave it unset there.
- `mode.uv_vertical: linear` (u/v linear in depth instead of constant per layer): 3-D with `euler`/`rk2`/`rk4`;
  C-grids with levels: no `uv_interp` to set; node u/v need `uv_interp: barycentric`, element u/v `leastsq`/`edge_leastsq`/`barycentric`; FESOM2 element u/v
  need `meshpath` = the `fesom.mesh.diag.nc` FILE (its `nlevels`/`zbar_e_bottom`; a mesh directory loads the
  ASCII mesh and is refused); `fesom14` refuses `linear` — leave the key unset there (its u/v are always linear on the levels). Assert it in
  `validate.py`; after a run the output attribute `uv_vertical = "linear"` proves it. Rules:
  `docs/configuration.md` (`uv_vertical` row, §10 item 5).
- FESOM2 mesh with ice-shelf cavities, 3-D: set `w_interp: barycentric` and, when variables with a depth are sampled by the run
  or read by a module, `sample_interp: barycentric` (the default `leastsq` of both is refused), and take currents on
  the nodes (`unod`, `vnod`); currents on elements are refused, and KELP has no tool that averages them to the nodes (rule:
  `docs/vertical/ice_shelves.md` §6.3). To follow water under the shelf set `az_enabled` together with `kh_zonal` / `kh_meridional`. `kelp info` must print a line `Ice shelves:`; if it does not and
  the mesh has cavities, the mesh file lacks `ulevels` / `ulevels_nod2D` and particles would enter the ice: take
  the `fesom.mesh.diag.nc` of the model run. Rules and limits: `docs/vertical/ice_shelves.md` §6.
- `max_levels` is a RAM lever that inserts an artificial bottom; a depth
  study keeps it `null` (full column).
- Multi-year exact layout works for `.zarr` stores too (the tail must be
  exactly `<YYYY>.nc` or `<YYYY>.zarr`); anything else falls back to the
  first-sorted prefix glob silently.
- **A continuation, or a restart moved to another mesh** (crop ↔ full): anchors, frames,
  provenance and the input cost — [continuation.md](continuation.md).
- `beaching.use_eta: true` requires an ssh/eta/zos variable in the data. On
  side-velocity C-grid meshes (`mesh.nemo_grid: cgrid`, `mesh.type: mitgcm` / `oceananigans` / `mom6` / `icon` / `roms` / `lonlat_centre`),
  `beaching.criteria` must include `on_failure` (alone or with `coastal_element`
  or `stochastic`), `depth` needs `dry_mask_var` (`roms`: `dry_rho`), and `use_eta` and `zone_depth` are
  refused (`docs/beaching.md` §6).

- `start_date` must hit a file timestamp exactly unless
  `temporal_interp: true`; with `time_averaging: mean` give the raw
  end-of-window timestamp from the file, not the midpoint; with
  `data.time_stamp`/`time_window` (and for `fesom14`) give the RESOLVED
  instant, the window centre of a mean (a daily mean at 12:00 — `kelp info`
  prints the first and last one).
- `checkpoint_freq` does nothing without a destination (`data.output_path`, or a
  `statistics:` section). It only ever keeps the **latest** checkpoint. A run too long
  for one compute job's wall clock runs as repeated jobs of the same command,
  `kelp run config.yaml --resume --max-wall <budget>` (config keys `numerics.resume: auto`,
  `max_wall_minutes`; with several shards in one job also `--stop-every N` /
  `numerics.stop_every`): each job stops at a step boundary before its budget with a
  complete checkpoint and exit status **75**, the next job continues the same trajectory
  and statistics stores, and a job after the end exits 0 without work. Any one of the
  three keys turns on resume mode: checkpoints then go only to the standalone restart
  (`<statistics store>_restart.nc`, else `<trajectory>_restart.nc`), a stop writes one even
  with `checkpoint_freq: 0`, and `time.num_runs > 1` or a run with no output is refused.
  A job without `--resume` / `resume: auto` starts again at step 0. A resumed job refuses
  any change of a run-defining key (mesh, input files by size and modification time,
  `dt`, `n_steps`, the kelp version, the statistics definitions); free to change between
  jobs: `resume`, `max_wall_minutes`, `stop_every`, `checkpoint_freq`, `output_flush_every`,
  `prefetch_size`, `prefetch_background` and the shared-cache keys. `kelp info --resume
  config.yaml` prints the checkpoint and the steps left. A custom driver with numbered
  kept restarts and per-chunk segments (`write_restart_file`) stays for chains that need
  them (kelp-experiment). Rules: `docs/running/resume.md`, `docs/io_and_time/restarts.md`.
