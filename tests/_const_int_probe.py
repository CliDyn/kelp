"""A module whose kernel loops over an integral run constant (not collected).

:class:`ConstIntProbe` (``const_int_probe``, id 103) has one run constant,
``n`` (setting ``n``, a float, default 3.0).  Its ``update_state`` kernel runs
on the status ``ALIVE`` and counts the passes of ``ops.fori_loop(0, n, ...)``
into the float64 record property ``cip_count``, with ``n`` read as
``const_int.<read>`` (setting ``read``, default ``n``: the name of the
constant; another name is one the module does not give).
"""
from __future__ import annotations

from kelp.api import BackwardPolicy, KernelSpec, Preflight, PropertySpec, Resources, ops


def _count(i, c):
    return c + 1.0


def cip_kernel(n):
    """The number of passes of a loop bounded by ``n``."""
    return ops.fori_loop(0, n, _count, 0.0)


KERNEL_FUNCTIONS = (cip_kernel,)


class ConstIntProbe:
    """The integral constant's test module (see the module docstring)."""
    name = "const_int_probe"
    version = "1.0"
    module_id = 103

    def __init__(self, n, read):
        self.n, self.read = n, read

    @classmethod
    def parse_config(cls, raw):
        unknown = sorted(set(raw) - {"n", "read"})
        if unknown:
            raise ValueError(f"unknown keys {unknown}; valid: n, read")
        return cls(float(raw.get("n", 3.0)), str(raw.get("read", "n")))

    def canonical_config(self):
        return {"n": self.n, "read": self.read}

    def properties(self):
        return (PropertySpec("cip_count", "float64", initial=0.0),)

    def required_fields(self):
        return ()

    def resources(self):
        return Resources()

    def backward_policy(self):
        return BackwardPolicy.ALLOW

    def rng_streams(self):
        return {}

    def preflight(self, context):
        return Preflight(constants={"n": self.n})

    def kernels(self):
        return (KernelSpec("update_state", cip_kernel, (f"const_int.{self.read}",),
                           ("cip_count",), statuses=("ALIVE",)),)
