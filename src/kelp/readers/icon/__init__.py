"""ICON-O reader (``mesh.type: icon``).

``IconReader`` is loaded on first use: ``_declare`` is read with every
configuration and must not bring xarray with it.
"""
__all__ = ["IconReader"]


def __getattr__(name):
    if name in __all__:
        from .reader import IconReader
        return IconReader
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
