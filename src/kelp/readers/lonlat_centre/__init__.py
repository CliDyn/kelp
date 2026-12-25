"""Reader of currents given at the cell centres of a longitude-latitude grid
(``mesh.type: lonlat_centre``).

``LonLatCentreReader`` is loaded on first use: ``_declare`` is read with every
configuration and must not bring xarray with it.
"""
__all__ = ["LonLatCentreReader"]


def __getattr__(name):
    if name in __all__:
        from .reader import LonLatCentreReader
        return LonLatCentreReader
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
