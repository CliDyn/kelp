"""MITgcm reader (``mesh.type: mitgcm``).

``MitgcmReader`` is loaded on first use: ``_declare`` is read with every
configuration and must not bring xarray with it.
"""
__all__ = ["MitgcmReader"]


def __getattr__(name):
    if name in __all__:
        from .reader import MitgcmReader
        return MitgcmReader
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
