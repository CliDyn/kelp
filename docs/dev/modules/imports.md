# Developer notes — which module imports which

> **Covers:** what each module holds, its main trap, and where its notes are.
> **Index:** [README.md](../README.md).
> **Code:** `src/kelp/tracking.py:run_tracking`.

## Dependency graph (imports)

Generated from the import statements; "lazy" = imported inside a
function. Third-party: numpy everywhere, numba optional in the kernels, xarray
in the readers, netCDF4/zarr in the writer.

```
core/config.py            ← standalone (yaml; lazy: release, readers._declare, readers.fesom14._timeaxis when a data.time_* key is set,
                            statistics.config when statistics is present, engine.registry when modules is non-empty)
core/geometry.py          ← standalone
core/io.py                ← standalone (VelocityField, LazyLerpField)
core/rotation.py          ← standalone
core/shared_fields.py     ← standalone (mmap/flock snapshot cache)
core/side_grid.py         ← standalone (SideGrid, ZLevelSides, MovingLayers, check_side_grid)
core/properties.py        ← standalone (PropertySpec, Extras, WET_STREAK)
core/particles.py         ← properties (lazy: particles_gen)
core/mesh.py              ← geometry
core/particles_gen.py     ← geometry, mesh, particles
core/release.py           ← particles
api/ids.py                ← standalone
api/specs.py              ← standalone
api/preflight.py          ← standalone (numpy)
api/module.py             ← core.properties, api.specs
api/ops.py                ← standalone (stdlib only; not re-exported from api/__init__.py)
api/__init__.py           ← core.particles, core.properties, numerics.rng, api.{ids,module,preflight,specs}
backends/numba/ops_numba.py ← api.ops, numerics.diffusion (numpy, numba, llvmlite; imported only by backends and generated drivers)
backends/numba/fingerprint.py ← backends.numba.ops_numba (numpy, numba, llvmlite)
backends/numba/driver_gen.py ← api, backends.numba.{ops_numba,fingerprint} (numpy)
backends/numba/hook_drivers.py ← api, backends.numba.{driver_gen,fingerprint}, numerics.diffusion (numpy)
backends/numba/rk_driver.py ← numerics.{integrators,interpolate,vertical} (lazy: numerics.side_velocity inside generic_step; numpy, numba; named exceptions of the backends boundary; imported only by numerics.integrators._run_generic)
engine/status.py          ← particles
engine/coast.py           ← core.geometry, core.mesh, core.particles
engine/ceiling.py         ← core.mesh, core.particles, numerics.{ceiling,integrators}, engine.coast
engine/resources.py       ← standalone
engine/capabilities.py    ← core.config (resolve_composition; lazy: readers._declare)
engine/solar_time.py      ← standalone (numpy; lazy: cftime)
engine/registry.py        ← api, core.properties, core.particles, engine.resources, engine.capabilities, engine.status, engine.primary_ice (CLOCK_REFUSAL)
engine/preflight.py       ← api, engine.registry, side_checks (lazy: engine.capabilities, engine.maps, engine.solar_time, core.release, numerics.side_velocity, readers.{fesom2,healpix,fesom14.reader} in primary_depths, backends.numba.{driver_gen,fingerprint,hook_drivers})
engine/column.py          ← api, core.particles, engine.preflight, engine.status (lazy: engine.solar_time, core.rotation, core.mesh, numerics.{integrators,side_velocity}, backends.numba.{driver_gen,hook_drivers})
engine/maps.py            ← core.geometry, readers.maps (numpy; lazy: core.rotation, numerics.map_sampling)
engine/primary_ice.py     ← standalone (numpy; lazy: cftime, core.geometry, core.mesh, engine.preflight, numerics.ice_drift, readers, readers.fesom2, readers.healpix)
engine/primary_cadence.py ← standalone (numpy; lazy: engine.{preflight,primary_ice,streams}, readers, readers.fesom2, readers.healpix, xarray)
engine/streams.py         ← standalone (numpy; lazy: api.preflight, cftime, engine.units, readers, readers.fesom14._timeaxis, readers.streams, tracking in planned_steps)
engine/units.py           ← standalone (stdlib only)
engine/velocity_terms.py  ← core.rotation, engine.streams (lazy: numerics.{column_mean,sampling,stream_sampling})
modules/buoyancy.py       ← api (numpy; imported lazily by engine.registry when modules.buoyancy is configured)
modules/dvm.py            ← api (numpy; imported lazily by engine.registry when modules.dvm is configured)
modules/sea_ice.py        ← api (numpy; imported lazily by engine.registry when modules.sea_ice is configured)
modules/windage.py        ← api (numpy; imported lazily by engine.registry when modules.windage is configured)
modules/stokes.py         ← api (numpy; imported lazily by engine.registry when modules.stokes is configured)
modules/oil.py            ← api (ops, seawater; modules.oil_record; numpy; imported lazily by engine.registry when modules.oil is configured)
modules/oil_record.py     ← standalone (numpy; lazy: modules.oil in record_fractions)
modules/bgc_traits.py     ← api (numpy; imported lazily by engine.registry when modules.bgc_traits is configured)
modules/biofouling.py     ← api (ops, seawater; numpy; imported lazily by engine.registry when modules.biofouling is configured)
modules/regulated_sinking.py ← api (ops; numpy; imported lazily by engine.registry when modules.regulated_sinking is configured)
modules/iceberg.py        ← api (ops, seawater; numpy; imported lazily by engine.registry when modules.iceberg is configured)
resume.py                 ← standalone (lazy: netCDF4, zarr, readers._declare, side_checks, statistics.*, engine.registry via modules_section, effective_track_failure_reason, and column_active_config when modules is non-empty)
side_checks.py            ← core.{config,geometry,mesh,side_grid}, numerics.ceiling (lazy: readers._declare)
writers.py                ← particles, properties (netCDF4 / zarr)
w_reconstruct.py          ← geometry (refuses FESOM 1.4 meshes by their metadata, no import)
w_reconstruct_healpix.py  ← geometry (lazy: readers.healpix for healpy); numba optional
numerics/temporal_reconstruct.py ← io
numerics/vertical_uv.py   ← io, mesh
numerics/ceiling.py       ← core.mesh
numerics/column_mean.py   ← core.mesh, numerics.{ice_drift,integrators,interpolate,sampling,side_velocity}
numerics/interpolate.py   ← geometry, io, mesh, particles, side_velocity, temporal_reconstruct, vertical_uv
numerics/vertical.py      ← mesh, temporal_reconstruct
numerics/vertical_sigma.py ← mesh
numerics/rng.py           ← standalone (numba optional)
numerics/diffusion.py     ← geometry, mesh, interpolate
numerics/az_substeps.py   ← standalone (lazy: diffusion)
numerics/beaching.py      ← particles, diffusion
numerics/sampling.py      ← mesh, vertical, vertical_sigma (lazy: side_velocity)
numerics/bilinear.py      ← standalone (numpy, numba optional)
numerics/map_sampling.py  ← core.geometry, numerics.bilinear (numpy, numba optional)
numerics/stream_sampling.py ← core.rotation (numpy, numba; lazy: core.{io,mesh,particles}, numerics.{sampling,side_velocity} in sample_primary)
numerics/integrators.py   ← geometry, io, mesh, particles, diffusion, interpolate, vertical,
                            vertical_uv (lazy: temporal_reconstruct, vertical_sigma, side_velocity, backends.numba.rk_driver in _run_generic)
numerics/side_velocity.py ← geometry, mesh, particles, side_grid (lazy: integrators)
numerics/side_ice.py      ← geometry, io, mesh, particles, side_velocity (lazy: integrators)
numerics/ice_drift.py     ← geometry, mesh, particles, integrators
readers/__init__.py       ← standalone (registry + shared helpers; lazy: _declare)
readers/_declare.py       ← standalone (stdlib only; lazy: readers registry)
readers/_sides.py         ← core.side_grid (numpy)
readers/_raster.py        ← mesh, side_grid, readers._sides (numpy)
readers/_tiles.py         ← nothing (numpy, scipy, xarray)
readers/_records.py       ← readers helpers, readers._sides, readers._tiles (numpy, xarray)
readers/_lonlat.py        ← readers helpers (numpy, xarray; lazy: fsspec for kerchunk)
readers/maps.py           ← core.config, engine.units, readers._lonlat (numpy, xarray)
readers/streams.py        ← readers.fesom14._timeaxis (numpy, xarray)
readers/cf_latlon.py      ← readers helpers, readers._lonlat, readers.streams (numpy, xarray)
readers/fesom2.py, fesomc.py ← config, io, mesh, readers helpers (fesom2: numerics.ceiling; lazy: rotation, readers.streams, numerics.sampling)
readers/fesom14/          ← reader.py: io, mesh, rotation, readers helpers, fesom2 (mesh helpers), _ascii_mesh,
                            _layout, _polygons (geometry; scipy), _timeaxis (cftime)
readers/healpix.py        ← geometry, mesh, readers helpers (lazy: io, rotation, Kh name helpers,
                            vertical_uv)
readers/structured.py     ← mesh
readers/nemo/             ← _declare.py: readers._declare; reader.py: io, mesh, readers helpers, _records, _sides, structured,
                            _declare, _layout, _mesh, _vertical (lazy: fesom2 rotation helpers, rotation);
                            _mesh: mesh, side_grid, _sides, _layout, _vertical (scipy)
readers/mitgcm/           ← _declare.py: readers._declare; _grid.py: mesh, readers helpers, _raster, _records, _sides,
                            _tiles (numpy, xarray); reader.py: io, mesh, readers helpers, _records, _sides, _tiles,
                            _w_source, _grid (numpy, xarray; lazy: fesom2 rotation helpers, rotation)
readers/oceananigans/     ← _declare.py: readers._declare; _grid.py: mesh, _raster, _records (numpy);
                            reader.py: io, mesh, side_grid, readers helpers, _records, _sides, _w_source, _grid
                            (numpy, xarray; lazy: fesom2 rotation helpers, rotation)
readers/lonlat_centre/    ← _declare.py: readers._declare; _grid.py: geometry, mesh, readers helpers, _lonlat, _raster,
                            _records, _sides (numpy, xarray; lazy: fesom2 rotation helpers, rotation); reader.py: io,
                            mesh, readers helpers, _records, _sides, _w_source, _grid (numpy, xarray)
readers/roms/             ← _declare.py: readers._declare; _grid.py: mesh, _raster, _records, _sides (numpy, xarray);
                            reader.py: io, mesh, readers helpers, _records, _sides, _grid (numpy, xarray; lazy: fesom2
                            rotation helpers, rotation)
readers/_w_source.py      ← nothing (used by the readers, side_checks, tracking and cli)
readers/_eddy.py          ← core.config, readers helpers, _w_source (numpy; lazy: core.io, engine.registry, engine.streams);
                            imported only by a run with data.eddy_velocity
readers/_fesom2_declare.py ← core.rotation (the angles of `axes: fesom2`), readers._declare
tracking.py               ← config, geometry, io, mesh, particles, properties, release, engine.status,
                            diffusion, integrators, vertical_uv, readers, side_checks (lazy: writers, shared_fields,
                            beaching, sampling, temporal_reconstruct, rotation, readers.{_declare,fesom2},
                            engine.{registry,preflight,column,maps,primary_ice,ceiling}, resume, __version__)
statistics/collection.py  ← statistics.*, resume (run_sections, modules_section → lazy engine.registry when modules is non-empty)
statistics/fields.py      ← numerics.bilinear, statistics.{config,grids} (numpy, numba optional)
statistics/items.py       ← particles, engine.status, statistics.*
statistics/velocity.py    ← tracking, readers, integrators, numerics.ceiling, side_checks, statistics.sampler (lazy: engine.registry when modules is non-empty)
visualization/*           ← core.geometry, core.mesh, core.particles (lazy: rotation)
cli/main.py               ← __version__ (lazy per subcommand: run → config, tracking; info → config, mesh, readers, side_checks, resume, numerics.ceiling, engine.{registry,preflight,maps,primary_cadence,primary_ice})
```

`interpolate.py` re-exports `VelocityField` from `core.io` (some tests import it
from there); the readers import it from `core.io`.
