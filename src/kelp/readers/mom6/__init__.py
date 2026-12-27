"""MOM6 reader (``mesh.type: mom6``).

``Mom6Reader`` is loaded on first use: ``_declare`` is read with every
configuration and must not bring xarray with it.
"""
__all__ = ["Mom6Reader"]


def __getattr__(name):
    if name in __all__:
        from .reader import Mom6Reader
        return Mom6Reader
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
