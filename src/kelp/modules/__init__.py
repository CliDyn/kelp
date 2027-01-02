"""The built-in physics modules of KELP.

Each module is a class that follows :class:`kelp.api.Module`, listed by name
in ``kelp.engine.registry.BUILTIN_MODULES`` and imported only when a run's
``modules:`` section names it.  A module imports only :mod:`kelp.api`, its
own package, NumPy and the standard library.

- :mod:`kelp.modules.buoyancy` -- settling and rising particles: a
  per-particle vertical speed ``w_sink`` set at release and the outcomes at
  the sea surface and the bed.
- :mod:`kelp.modules.dvm` -- diel vertical migration: particles swim towards a
  target depth band.
- :mod:`kelp.modules.sea_ice` -- particles carried by sea ice.  Pure ice: the
  end of the ice after a number of ice-free step ends, optional LANDFAST
  anchoring at the coast and an optional year class.  Two-state: particles of
  an ocean run that freeze into the ice, move with it and are released.
- :mod:`kelp.modules.windage` -- the direct wind drag on floating objects.
- :mod:`kelp.modules.stokes` -- the Stokes drift of surface waves.
- :mod:`kelp.modules.bgc_traits` -- super-individuals: a number of individuals
  per particle that decays by mortality along the path, optionally scaled with
  temperature, and optional retirement below a threshold.
- :mod:`kelp.modules.oil` -- oil with a mass: a slick at the sea surface that
  drifts with wind and ice and evaporates, and droplets mixed into the water.
- :mod:`kelp.modules.biofouling` -- plastic spheres that grow a biofilm, become
  heavier and sink, and rise again when the film decays.
- :mod:`kelp.modules.regulated_sinking` -- cells whose sinking velocity follows the
  dissolved inorganic nitrogen around them.
- :mod:`kelp.modules.iceberg` -- icebergs that drift with the current over their
  draft, the wind and dense sea ice, melt, capsize, run aground and float again.
- :mod:`kelp.modules.tides` -- the tidal current of an atlas, added to the current of a
  model without tides.
"""
