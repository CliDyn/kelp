"""FVCOM reader (``mesh.type: fvcom``).

``FvcomReader`` is loaded on first use: ``_declare`` is read with every
configuration and must not bring xarray with it.
"""
__all__ = ["FvcomReader"]


def __getattr__(name):
    if name in __all__:
        from .reader import FvcomReader
        return FvcomReader
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
