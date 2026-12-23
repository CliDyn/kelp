"""NEMO reader (``mesh.type: nemo``).

``NemoReader`` is loaded on first use: ``_declare`` is read with every
configuration and must not bring xarray with it.
"""
__all__ = ["NemoReader"]


def __getattr__(name):
    if name in __all__:
        from .reader import NemoReader
        return NemoReader
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
