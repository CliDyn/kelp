# Integrator, time, diffusion, output

- **A store already in use:** by default copy the old config's store keys as
  active lines (`mesh.type`, `meshpath` — on HEALPix the same store as
  `data.ncinput` —, `uv_interp: barycentric`, `var_u`/`var_v`) and change only the
  date, the seeds and the duration. Discrete mode keeps `dt` = the file step; a key
  left as a comment is unset.

- **Integrator:** `rk2` is the sensible default (good accuracy/cost). Use
  `euler` only for a quick look or to match a reference; `rk4` when time
  accuracy matters and `dt` is well below the file step — by default together with
  `temporal_reconstruction: pchip` (refused on C-grids), because under the linear time blend rk4
  collapses onto rk2 (an owner who wants rk4 with the linear blend gets it, with
  that note). Rule of thumb: on CORE2-class meshes the temporal error of `rk2 + linear`
  sits BELOW the grid error, so rk4+pchip buys nothing there and costs ×5.5
  wall on the unfused 3-D path; pchip pays on finer meshes. Best on analytic
  tests ≠ best on real fields: validate a method choice on a rough real field
  at the production horizon.
- **Time step:** less than one mesh cell per step (cell width / fastest speed) and shorter
  than the interval of the wind, currents and tides that matter; 1 h is a good start at
  1/6 degree. Only NEMO `cgrid`, MITgcm, Oceananigans, MOM6, ICON-O, ROMS and `lonlat_centre`
  runs warn, and only of steps over whole cells: run once more with half the step and compare
  (`docs/running.md`, "Time step", also for what a layer-crossing warning means).
- **Comparing two settings** (dt, integrator, interpolator): [compare-settings.md](compare-settings.md).
- **Time regime:** if the forcing has many snapshots and you want smooth
  sub-step motion, `temporal_interp: true` with `dt` < file step that puts every
  record on a step boundary (refused otherwise; kelp-config, step 3). If you want
  one step per snapshot, `temporal_interp: false` with `dt` = file step. A
  long run on short/periodic forcing → `on_exhausted: cycle`; wind, ice and other
  auxiliary streams repeat with the ocean and must hold its whole period (docs/aux_streams/repeating.md).
  Decades and more on 5-day or monthly output are allowed; with `modules:` KELP then warns
  about what the long means lose (skill **kelp-modules**, step 2).
- **Diffusion:** none → omit. Constant eddy diffusivity → `enabled: true`, `scheme: uniform`
  with `kh_zonal`/`kh_meridional` (m²/s) and a `seed`. Spatially-varying `Kh`
  from the dataset → in 2-D `scheme: em` (Euler–Maruyama, the safe general choice;
  `m1` only for separable `Kh`, on FESOM2, FESOM-C, FVCOM and HEALPix); in 3-D
  `scheme: hastings1970` with `var_kh` (every 3-D mesh but NEMO `tpoint`; `viscofh` of FVCOM needs `var_kh_factor`, skill `kelp-fvcom`; refused in 2-D and with periodic windows; `docs/diffusion/varying_in_3d.md`).
  Vertical Az mixing is separate (`diffusion.az_enabled`, `kelp-config`).
  **Under `mesh.rotation` use ISOTROPIC Kh** (equal scalars/fields; an
  unequal pair rides the rotated axes and the run warns — spatial
  variation is fine as long as the two components are equal). On C-grids in 3-D the two must be equal
  always, and NEMO with `nemo_partial_cells: porous` refuses diffusion there.
  `em`/`m1` with `rk2`/`rk4` needs `composition: split_rk`.

- **Release or expected drift poleward of 60 °N/S (every mesh type but `fesomc`, `fvcom` and NEMO `tpoint`):** by default add
  `mesh.rotation: fesom2` so the lon/lat metric does not degenerate — a 72 °N
  Nordic Seas release qualifies, a 60 °N Iceland Basin release is the
  boundary case (set it); output stays geographic.
- **Output:** `.nc` (NetCDF) or `.zarr`; long runs → add `checkpoint_freq`
  (resumable restart; for runs across jobs `--resume`, below). For a large multi-job
  run prefer `.zarr`: a NetCDF store killed past its last checkpoint is copied once to
  truncate it on the next resume, Zarr truncates in place. **If you want to watch a long run's output as it
  grows, or it might be interrupted:** a plain `.nc` is HDF5-locked and
  unreadable by other processes until it closes — use `.zarr` (lock-free,
  readable mid-run) or `numerics.output_flush_every: N` (buffered NetCDF,
  readable between flushes; e.g. 10). Both are byte-identical to the default
  and roughly the same speed (Zarr block-buffers; NetCDF buffered ≈ +3%).
  Velocities (`vel_u/vel_v`, `vel_w` in 3-D only; NaN unless the particle was ALIVE — or
  SURFACED for `vel_u/vel_v` — through the step), the release (`release_lon/lat/z/time`),
  any `sample_vars`, and any written record-scope module properties (float
  properties such as `w_sink` from `modules.buoyancy`, in float32 under
  `numerics.output_float32: true`, and integer properties such as
  `dvm_phase` from `modules.dvm` with `write_phase: true`, kept in their own
  dtype with the record fill, written wherever the record's position is
  finite) ride along automatically; `time` carries the forcing's
  epoch and calendar (output format 2 — reading it: `kelp-analysis`). Turn on `mode.track_failure_reason` for any run with
  losses (crop edge vs interpolation failure). **Without a physics module,
  bottom and surface contact is a clamp, not a death**: a particle on the
  sea floor stays `ALIVE` at the clamped depth — detect it from `z` vs local
  bathymetry, never from `status`. With `modules.buoyancy` (or another
  vertical-column module declaring absorbing boundary outcomes), crossing
  the surface or bed writes `SURFACED` (`SURFACE_HIT`) or `SETTLED`/`RETIRED`
  (`BOTTOM_HIT`) and turns on `failure_reason` automatically; with
  `reentrain`, surfaced (`SURFACE_HIT`) particles return to `ALIVE` (`NONE`)
  in the `post_step` hook (keeping `vel_u`/`vel_v` finite and `vel_w` NaN on
  `SURFACED` and re-entrainment records). With `modules.sea_ice`, failure
  reasons also turn on automatically (`ICE_ABSENT` = 5 in `mode: pure`,
  `FROZEN_IN` = 11 in `mode: two_state`, and `LANDFAST` = 9 with
  `landfast: true`), and 1-D `(trajectory,)` summary variables (`ice_end_*`,
  `landfast_*`, `year_class` in pure mode; `ice_entry_*`, `ice_exit_*`,
  `landfast_*`, and with `counts: true` `ice_entries`/`ice_releases`/
  `ice_forced_releases`/`ice_deferred_entries`/`ice_deferred_releases`/
  `landfast_exits`/`water_to_other`/`ice_to_other`/`other_to_water` in
  two-state mode; plus `ice_time_in`, `ice_conc_min`, and optional
  `ice_thick_max` — and in pure mode `ice_conc_release`,
  `ice_thick_release`, `ice_thick_end` — with `diagnostics: true`) are
  written in their own dtypes (unaffected by `output_float32`).
