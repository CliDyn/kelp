"""ROMS reader (``mesh.type: roms``).

``RomsReader`` is loaded on first use: ``_declare`` is read with every
configuration and must not bring xarray with it.
"""
__all__ = ["RomsReader"]


def __getattr__(name):
    if name in __all__:
        from .reader import RomsReader
        return RomsReader
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
