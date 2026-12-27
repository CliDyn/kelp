"""Oceananigans reader (``mesh.type: oceananigans``).

``OceananigansReader`` is loaded on first use: ``_declare`` is read with every
configuration and must not bring xarray with it.
"""
__all__ = ["OceananigansReader"]


def __getattr__(name):
    if name in __all__:
        from .reader import OceananigansReader
        return OceananigansReader
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
