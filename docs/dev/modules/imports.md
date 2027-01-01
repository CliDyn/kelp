# Developer notes — which module imports which

> **Covers:** what each module holds, its main trap, and where its notes are.
> **Index:** [README.md](../README.md).
> **Code:** `src/kelp/tracking.py:run_tracking`.

## Dependency graph (imports)

Generated from the import statements; "lazy" = imported inside a function, so a run that does not need it never loads it.
Imports for type checking only are left out. Of `statistics/` only the files are listed that import something from outside
the package. Third-party: numpy everywhere, numba in the kernels (with a fallback), xarray in the readers, netCDF4 and zarr
in the writer. `_numba.py` (Numba's names, and stand-ins in plain Python where Numba is not installed) imports nothing of
KELP, every part may import it, and the list leaves it out. Which imports are allowed is pinned by `tests/test_import_boundaries.py`: `api/` imports only itself, `core.{properties,particles}`, `numerics.rng` (and NumPy); `api/ops.py` stdlib only; `api/seawater.py` `api.ops` only; `core/` none of `api`, `engine`, `writers`, `tracking`, `statistics`, `readers`, `modules` (named lazy exceptions in `core/config.py`); `engine/` and `numerics/` none of `statistics`, `writers`, `modules` (and `engine/` not `tracking`, except `engine/streams.py:planned_steps`); `modules/` only `api/`, itself, and NumPy; `backends/` only `api/`, itself, `numerics.diffusion` (plus named `rk_driver.py` edges) and NumPy/Numba/llvmlite, and is imported only by `backends/`, `engine/preflight.py`, `engine/column.py`, and `numerics/integrators.py:_run_generic`.

```
core/config.py ← lazy: core.release, engine.registry, readers, readers._declare, readers.fesom14._timeaxis,
    statistics.config [statistics.config with a statistics section, engine.registry with modules,
    readers.fesom14._timeaxis with a data.time_* key]
core/geometry.py ← nothing of KELP
core/io.py ← nothing of KELP
core/mesh.py ← core.geometry; lazy: core.side_grid
core/particles.py ← core.properties; lazy: core.particles_gen
core/particles_gen.py ← core.{geometry,mesh,particles}
core/properties.py ← nothing of KELP
core/release.py ← core.particles
core/rotation.py ← nothing of KELP
core/shared_fields.py ← nothing of KELP
core/side_grid.py ← nothing of KELP
api/__init__.py ← api.{ids,module,preflight,specs}, core.{particles,properties}, numerics.rng
api/ids.py ← nothing of KELP
api/module.py ← api.specs, core.properties
api/ops.py ← nothing of KELP [not re-exported by api]
api/preflight.py ← nothing of KELP
api/seawater.py ← api.ops
api/specs.py ← nothing of KELP
backends/numba/driver_gen.py ← api, backends.numba.{fingerprint,ops_numba}
backends/numba/fingerprint.py ← backends.numba.ops_numba
backends/numba/hook_drivers.py ← api, backends.numba.{driver_gen,fingerprint}, numerics.diffusion
backends/numba/ops_numba.py ← api.ops, numerics.diffusion
backends/numba/rk_driver.py ← numerics.{ice_drift,integrators,interpolate,vertical}; lazy: numerics.side_velocity
    [imported only by numerics.integrators._run_generic]
numerics/az_substeps.py ← nothing of KELP
numerics/beaching.py ← core.particles, numerics.diffusion
numerics/bed.py ← core.mesh
numerics/bilinear.py ← nothing of KELP
numerics/ceiling.py ← core.mesh
numerics/column_mean.py ← core.mesh, numerics.{ice_drift,integrators,interpolate,sampling,side_velocity};
    lazy: numerics.{sigma_nodes,vertical_uv}
numerics/diffusion.py ← core.{geometry,mesh}, numerics.interpolate
numerics/healpix_sampling.py ← numerics.stream_sampling
numerics/ice_drift.py ← core.{mesh,particles}, numerics.integrators; lazy: numerics.side_ice
numerics/integrators.py ← core.{geometry,io,mesh,particles},
    numerics.{az_substeps,diffusion,interpolate,read_columns,vertical,vertical_uv}; lazy: backends.numba.rk_driver,
    numerics.{ice_drift,side_velocity,sigma_nodes,temporal_reconstruct,varying_kh,vertical_sigma}
numerics/interpolate.py ← core.{geometry,io,mesh,particles}, numerics.{side_velocity,temporal_reconstruct,vertical_uv}
numerics/map_sampling.py ← core.geometry, numerics.bilinear
numerics/read_columns.py ← core.{io,mesh}, numerics.vertical_sigma
numerics/rng.py ← nothing of KELP
numerics/sampling.py ← core.mesh, numerics.{diffusion,side_velocity,vertical,vertical_sigma}; lazy: numerics.sigma_nodes
numerics/side_ice.py ← core.{io,mesh,particles}, numerics.{ice_drift,integrators,side_velocity}
numerics/side_velocity.py ← core.{geometry,io,mesh,particles,side_grid}, numerics.bed; lazy: engine.coast,
    numerics.{diffusion,integrators,varying_kh}
numerics/sigma_nodes.py ← numerics.vertical_sigma
numerics/stream_sampling.py ← core.rotation; lazy: core.{io,mesh,particles}, numerics.{sampling,side_velocity}
numerics/temporal_reconstruct.py ← core.io
numerics/tides.py ← numerics.stream_sampling [scipy lazy, for places without a value]
numerics/varying_kh.py ← core.{io,mesh}, numerics.diffusion; lazy: engine.coast, numerics.side_velocity
numerics/vertical.py ← core.mesh, numerics.temporal_reconstruct
numerics/vertical_sigma.py ← core.mesh
numerics/vertical_uv.py ← core.mesh
engine/bed.py ← core.{mesh,particles}, engine.coast, numerics.bed
engine/capabilities.py ← core.config; lazy: readers._declare
engine/ceiling.py ← core.{mesh,particles}, engine.{bed,coast}, numerics.{ceiling,integrators}
engine/coast.py ← core.{geometry,mesh,particles,side_grid}
engine/column.py ← api, core.particles, engine.{preflight,status}, numerics.{az_substeps,bed}; lazy:
    backends.numba.{driver_gen,hook_drivers}, core.{mesh,rotation}, engine.solar_time,
    numerics.{ice_drift,integrators,side_velocity,sigma_nodes,vertical_sigma}
engine/harmonics.py ← core.{geometry,rotation}, engine.{ceiling,registry,solar_time,streams}, numerics.{ceiling,tides}; lazy: core.mesh,
    numerics.vertical_sigma, readers.{maps,tides}
engine/maps.py ← core.geometry, readers.maps; lazy: core.rotation, numerics.map_sampling
engine/preflight.py ← api, side_checks, core.{config,particles}, engine.registry, numerics.az_substeps; lazy:
    backends.numba.{driver_gen,fingerprint,hook_drivers}, core.{mesh,release},
    engine.{capabilities,maps,solar_time,units}, numerics.side_velocity, readers, readers.fesom14.reader,
    readers.{fesom2,healpix}
engine/primary_cadence.py ← lazy: engine.{preflight,primary_ice,streams}, readers, readers.{fesom2,healpix}
engine/primary_ice.py ← lazy: core.{geometry,mesh}, engine.{preflight,streams}, numerics.{ice_drift,side_ice},
    readers, readers.{_declare,fesom2,healpix}
engine/registry.py ← api, api.ids, core.{particles,properties}, engine.{capabilities,primary_ice,resources,status};
    lazy: core.config, engine.units, readers._declare
engine/resources.py ← nothing of KELP
engine/solar_time.py ← nothing of KELP
engine/status.py ← core.particles
engine/streams.py ← lazy: api.preflight, engine.{primary_cadence,primary_ice,units,velocity_terms}, readers, tracking,
    readers.fesom14._timeaxis, readers.streams [tracking in planned_steps]
engine/units.py ← nothing of KELP
engine/velocity_terms.py ← core.{particles,rotation}, engine.streams; lazy: core.io,
    numerics.{column_mean,healpix_sampling,ice_drift,sampling,side_ice,stream_sampling}
modules/_settings.py ← nothing of KELP
modules/bgc_traits.py ← api, api.ops, modules._settings
modules/biofouling.py ← api, api.{ops,preflight,seawater}, modules._settings
modules/buoyancy.py ← api, api.{ops,preflight,seawater}, modules._settings
modules/dvm.py ← api, api.{ops,preflight}, modules._settings
modules/iceberg.py ← api, api.{ops,seawater}, modules._settings
modules/oil.py ← api, api.{ops,seawater}, modules.{_settings,oil_record}
modules/oil_record.py ← lazy: modules.oil
modules/regulated_sinking.py ← api, api.{ops,preflight}, modules._settings
modules/sea_ice.py ← api, api.ops, modules._settings
modules/stokes.py ← api, api.ops, modules._settings
modules/tides.py ← api
modules/windage.py ← api, api.ops, modules._settings
readers/__init__.py ← core.config; lazy: core.release, engine.{primary_cadence,primary_ice},
    readers.{_declare,_eddy,_kh}, readers.fesom14._timeaxis, statistics.config
readers/_az.py ← core.config, readers.{_records,_sides}
readers/_declare.py ← lazy: readers
readers/_eddy.py ← core.config, readers, readers._w_source; lazy: core.io, engine.{registry,streams} [imported only by
    a run with data.eddy_velocity]
readers/_fesom14_declare.py ← readers._declare
readers/_fesom2_declare.py ← core.rotation, readers._declare
readers/_fesomc_declare.py ← readers._declare
readers/_healpix_declare.py ← readers._declare
readers/_kh.py ← core.config; lazy: core.rotation, numerics.{diffusion,sampling}, readers
readers/_lonlat.py ← readers
readers/_raster.py ← core.{mesh,side_grid}, readers._sides
readers/_node_streams.py ← readers.streams
readers/_records.py ← readers, readers.{_sides,_tiles}
readers/_sides.py ← core.{mesh,side_grid}, readers._w_source; lazy: readers.streams
readers/_sigma.py ← nothing of KELP
readers/_tiles.py ← nothing of KELP
readers/_velocities.py ← readers, readers.{_declare,_w_source}
readers/_w_source.py ← nothing of KELP
readers/cf_latlon.py ← readers, readers.{_lonlat,streams}
readers/fesom14/_ascii_mesh.py ← nothing of KELP
readers/fesom14/_diffusivity.py ← readers.fesom14.{_layout,_timeaxis}; lazy: readers.streams
readers/fesom14/_layout.py ← nothing of KELP
readers/fesom14/_polygons.py ← core.geometry
readers/fesom14/_streams.py ← readers.{fesom2,streams}, readers.fesom14.{_layout,reader}
readers/fesom14/_timeaxis.py ← lazy: readers
readers/fesom14/reader.py ← core.{config,io,mesh,rotation}, readers, readers.{_w_source,fesom2},
    readers.fesom14.{_ascii_mesh,_diffusivity,_layout,_polygons,_timeaxis}; lazy: readers.fesom14._streams
readers/fesom2.py ← core.{io,mesh}, numerics.ceiling, readers, readers._w_source; lazy: core.rotation,
    numerics.sampling, readers.{_eddy,streams}
readers/fesomc.py ← core.{io,mesh}, readers, readers.{_sigma,_w_source}
readers/fvcom/_continuity.py ← core.geometry
readers/fvcom/_declare.py ← readers._declare
readers/fvcom/_ice.py ← nothing of KELP
readers/fvcom/_mesh.py ← core.mesh, numerics.sigma_nodes, readers._w_source, readers.fvcom._continuity
readers/fvcom/reader.py ← core.{config,io,mesh}, readers, readers.{_node_streams,_records,_sides,_sigma,_w_source},
    readers.fvcom.{_continuity,_ice,_mesh}
readers/healpix.py ← core.{config,geometry,mesh}, readers, readers._w_source; lazy: core.{io,rotation}, numerics.vertical_uv,
    readers.streams
readers/lonlat_centre/_declare.py ← readers._declare
readers/lonlat_centre/_grid.py ← core.{geometry,mesh}, readers, readers.{_lonlat,_raster,_records,_sides}; lazy:
    core.rotation, readers.fesom2
readers/lonlat_centre/reader.py ← core.{io,mesh}, readers, readers.{_az,_records,_sides,_w_source},
    readers.lonlat_centre._grid
readers/maps.py ← core.{config,geometry}, engine.units, readers._lonlat
readers/icon/_declare.py ← readers._declare
readers/icon/_grid.py ← core.mesh, readers.{_raster,_records,_sides,_tiles}
readers/icon/reader.py ← core.{io,mesh}, readers, readers.{_az,_records,_sides}, readers.icon._grid; lazy:
    core.rotation, readers.{fesom2,streams}
readers/mitgcm/_declare.py ← readers._declare
readers/mitgcm/_grid.py ← core.mesh, readers, readers.{_raster,_records,_sides,_tiles}
readers/mitgcm/reader.py ← core.{io,mesh}, readers, readers.{_az,_records,_sides,_tiles}, readers.mitgcm._grid; lazy:
    core.rotation, readers.fesom2
readers/mom6/_cmip6.py ← readers._records
readers/mom6/_declare.py ← readers._declare
readers/mom6/_grid.py ← core.mesh, readers.{_raster,_records}, readers.mom6._cmip6
readers/mom6/reader.py ← core.{io,mesh}, readers, readers.{_az,_records,_sides}, readers.mom6.{_cmip6,_grid}; lazy:
    core.rotation, readers.fesom2
readers/nemo/_declare.py ← readers._declare
readers/nemo/_layout.py ← nothing of KELP
readers/nemo/_mesh.py ← core.{mesh,side_grid}, readers._sides, readers.nemo.{_layout,_vertical}
readers/nemo/_vertical.py ← nothing of KELP
readers/nemo/reader.py ← core.{config,io,mesh,side_grid}, readers, readers.{_az,_records,_sides,_w_source,structured},
    readers.nemo.{_declare,_layout,_mesh,_vertical}; lazy: core.rotation, readers.fesom2
readers/oceananigans/_declare.py ← readers._declare
readers/oceananigans/_grid.py ← core.mesh, readers.{_raster,_records}
readers/oceananigans/reader.py ← core.{io,mesh}, readers, readers.{_az,_records,_sides}, readers.oceananigans._grid; lazy:
    core.rotation, readers.fesom2
readers/roms/_declare.py ← readers._declare
readers/roms/_grid.py ← core.mesh, readers.{_raster,_records,_sides}
readers/roms/reader.py ← core.{io,mesh}, readers, readers.{_az,_records,_sides}, readers.roms._grid; lazy:
    core.rotation, readers.fesom2
readers/streams.py ← readers.fesom14._timeaxis
readers/structured.py ← core.mesh
readers/tides/__init__.py ← numerics.tides, readers.maps, readers.tides.{_grid,fes2014,tpxo9_atlas,tpxo10}
readers/tides/_grid.py ← readers.{_lonlat,maps}
readers/tides/fes2014.py ← readers.maps, readers.tides._grid
readers/tides/tpxo10.py ← readers.maps, readers.tides.{_grid,tpxo9_atlas}
readers/tides/tpxo9_atlas.py ← readers.maps, readers.tides._grid
statistics/age_moments.py ← core.{geometry,particles}
statistics/along_path.py ← core.{geometry,particles}
statistics/analysis.py ← core.geometry
statistics/budget.py ← core.particles
statistics/collection.py ← core.config; lazy: __version__, api.seawater, readers, readers._declare, resume, tracking,
    core.{release,rotation}
statistics/config.py ← lazy: core.{config,particles,release}, engine.registry, readers, resume
statistics/eos.py ← api.seawater
statistics/field_events.py ← core.particles
statistics/fields.py ← numerics.bilinear
statistics/flags.py ← core.particles
statistics/items.py ← core.particles, engine.status
statistics/pair_separation.py ← core.{geometry,particles}
statistics/records.py ← core.particles
statistics/regions.py ← core.particles
statistics/sampler.py ← core.{io,mesh}, numerics.{integrators,sampling,side_velocity}
statistics/seeding.py ← core.geometry; lazy: core.release
statistics/sums.py ← core.particles
statistics/velocity.py ← core.{config,mesh,particles,release}, numerics.{bed,ceiling,integrators,side_velocity}, readers,
    readers._kh, side_checks, tracking; lazy: core.rotation, engine.registry, readers._eddy
visualization/* ← core.{geometry,mesh,particles}; lazy: core.rotation
cli/main.py ← __version__; lazy: core.{config,mesh,release},
    engine.{harmonics,maps,preflight,primary_cadence,primary_ice,registry,streams}, numerics.az_substeps, readers,
    resume, seedcheck, side_checks, tracking, readers.{_eddy,_kh,_velocities,_w_source,healpix}, statistics.{config,store}
resume.py ← lazy: __version__, side_checks, core.config, engine.registry, numerics.az_substeps, readers.{_declare,tides},
    statistics.{config,store}
seedcheck.py ← core.{mesh,particles}, numerics.{bed,ceiling}; lazy: core.rotation, numerics.side_velocity, readers
side_checks.py ← core.{config,geometry,mesh,side_grid}, numerics.{ceiling,vertical_uv}; lazy: readers,
    readers.{_declare,_eddy,_w_source}
tracking.py ← core.{config,geometry,io,mesh,particles,properties,release}, engine.status,
    numerics.{diffusion,integrators,read_columns,vertical_uv}, readers, readers._kh, resume, seedcheck, side_checks; lazy: __version__,
    writers, core.{rotation,shared_fields},
    engine.{bed,ceiling,coast,column,harmonics,maps,preflight,primary_cadence,primary_ice,registry,streams,velocity_terms},
    numerics.{az_substeps,beaching,ice_drift,sampling,stream_sampling,temporal_reconstruct},
    readers.{_declare,_eddy,_velocities,_w_source}, statistics.{base,collection,config,pairs,store,weights}
w_reconstruct.py ← core.geometry [FESOM 1.4 meshes are refused by their metadata, without an import]
w_reconstruct_healpix.py ← core.geometry; lazy: readers.healpix
writers.py ← core.{particles,properties}; lazy: statistics.store
```

`interpolate.py` re-exports `VelocityField` from `core.io` (some tests import it
from there); the readers import it from `core.io`.
