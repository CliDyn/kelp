"""The built-in physics modules of KELP.

Each module is a class that follows :class:`kelp.api.Module`, listed by name
in ``kelp.engine.registry.BUILTIN_MODULES`` and imported only when a run's
``modules:`` section names it.  A module imports only :mod:`kelp.api`, its
own package, NumPy and the standard library.

- :mod:`kelp.modules.buoyancy` -- settling and rising particles: a
  per-particle vertical speed ``w_sink`` set at release and the outcomes at
  the sea surface and the bed.
"""
