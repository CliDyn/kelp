"""In-run statistics of a tracking run (the ``statistics:`` config section).

The parser and the destinations live in :mod:`kelp.statistics.config`, which
imports nothing heavy, so ``kelp info`` can read the section without loading
the tracking machinery.  The run-time names below are imported on first
access only.
"""
from importlib import import_module
from typing import Any

_LAZY = {
    "open_statistics": ".read",
    "build_statistics_set": ".collection",
    "StatisticsSet": ".collection",
    "sample_velocity": ".velocity",
    "FlowSampler": ".velocity",
}


def __getattr__(name: str) -> Any:
    try:
        module = _LAZY[name]
    except KeyError:
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}") from None
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value
