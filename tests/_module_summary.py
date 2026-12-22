"""A physics module for tests of the per-trajectory properties (``PropertySpec(scope="trajectory")``).

:class:`Summary` (``summary``) gives each particle its depth at release, ``first_z``
(float64, initial NaN), through an ``init_particles`` kernel that copies the hook input
``z``; a particle never released keeps NaN.  Besides it, the module declares one constant
per-trajectory property of every other dtype a property may have, each keeping its
initial value: ``sum_f32`` (float32, 0.5), ``sum_i64`` (int64, 7), ``sum_i32`` (int32,
-1), ``sum_i8`` (int8, -3) and ``sum_u8`` (uint8, 2, with the CF flags ``0 none,
1 threshold, 2 all_masked``).

Setting ``summaries`` (default true): false declares the same properties with
``scope="record"`` and ``to_write=False``, so the run writes none of them.
The kernel is ``tests._physics_column.echo_float``.
"""
from __future__ import annotations

from kelp.api import BackwardPolicy, KernelSpec, PropertySpec, Resources
from tests import _physics_column as phys

#: the CF flags of ``sum_u8``
FLAGS = ((0, "none"), (1, "threshold"), (2, "all_masked"))
#: the comment of ``first_z``
FIRST_Z_COMMENT = "depth of the particle at its release"
#: ``(name, dtype, initial)`` of the constant per-trajectory properties
CONSTANTS = (("sum_f32", "float32", 0.5), ("sum_i64", "int64", 7), ("sum_i32", "int32", -1),
             ("sum_i8", "int8", -3), ("sum_u8", "uint8", 2))


class Summary:
    name = "summary"
    version = "1.0"
    module_id = 52

    def __init__(self, summaries: bool):
        self.summaries = summaries

    @classmethod
    def parse_config(cls, raw):
        unknown = sorted(set(raw) - {"summaries"})
        if unknown:
            raise ValueError(f"unknown keys {unknown}; valid: summaries")
        summaries = raw.get("summaries", True)
        if not isinstance(summaries, bool):
            raise ValueError(f"summaries {summaries!r}; valid: true or false")
        return cls(summaries)

    def canonical_config(self):
        return {"summaries": self.summaries}

    def properties(self):
        kw = ({"scope": "trajectory", "to_write": True} if self.summaries
              else {"scope": "record", "to_write": False})
        out = [PropertySpec("first_z", "float64", initial=float("nan"), units="m",
                            long_name="depth at release", comment=FIRST_Z_COMMENT, **kw)]
        for name, dtype, initial in CONSTANTS:
            flags = FLAGS if (name == "sum_u8" and self.summaries) else None
            out.append(PropertySpec(name, dtype, initial=initial, flags=flags, **kw))
        return tuple(out)

    def required_fields(self):
        return ()

    def resources(self):
        return Resources()

    def backward_policy(self):
        return BackwardPolicy.ALLOW

    def rng_streams(self):
        return {}

    def kernels(self):
        return (KernelSpec("init_particles", phys.echo_float, ("z",), ("first_z",)),)
