"""A ``velocity_add`` test module without ``preflight`` and ``attributes`` (not collected).

:class:`BareAdd` (``bare_add``, id 93) adds nothing: its one kernel
:func:`add_nothing` returns ``du = dv = time_dir·0.0`` and reads no run
constant, so the module needs no ``preflight``.  A run with it as its only
module still renders a driver, so ``kelp info`` prints the driver folder and a
direct call without the preflight is refused.  No settings.
"""
from __future__ import annotations

from kelp.api import BackwardPolicy, KernelSpec, Resources


def add_nothing(time_dir):
    """``du = dv = time_dir·0.0``."""
    return (time_dir * 0.0, time_dir * 0.0)


class BareAdd:
    """The ``velocity_add`` module without ``preflight`` (see the module docstring)."""
    name = "bare_add"
    version = "1.0"
    module_id = 93

    def __init__(self, settings):
        self.settings = settings

    @classmethod
    def parse_config(cls, raw):
        if raw:
            raise ValueError(f"unknown keys {sorted(raw)}; valid: none")
        return cls({})

    def canonical_config(self):
        return {}

    def properties(self):
        return ()

    def required_fields(self):
        return ()

    def resources(self):
        return Resources(writes=("velocity.add",))

    def backward_policy(self):
        return BackwardPolicy.ALLOW

    def rng_streams(self):
        return {}

    def kernels(self):
        return (KernelSpec("velocity_add", add_nothing, ("time_dir",), ("du", "dv")),)
