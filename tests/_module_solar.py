"""A physics module for tests of the solar time argument and the geographic position.

:class:`SolarProbe` adds vertical velocity terms that read the inputs
``n_j2000`` (the days since 2000-01-01 12:00 UT of each sub-step) and
``lon_geo``, ``lat_geo`` (the geographic position of the particle at the end
of the step) of the ``vertical_velocity`` hook, so a depth pins each input by
value: ``probe_n = c·(n_j2000 − n0)`` and ``probe_geo = c·(lon_geo +
2·lat_geo)``.  Its ``preflight`` has no calendar logic of its own: ``n0`` is
a setting, so an axis without an epoch or with a calendar outside the solar
time's list reaches the core's own refusal.

The module functions below are the kernels (the rules of
``tests/test_physics_ast.py``): ``probe_n``, ``probe_geo``, and for direct
driver tests ``n_minus_z`` (``n_j2000 − z_refl``) and ``n_at_two`` (``n_j2000``
in sub-step 2, else 0).
"""
from __future__ import annotations

from kelp.api import BackwardPolicy, KernelSpec, Preflight, Resources, ops


def probe_n(n_j2000, c, n0):
    """``c`` times the days since ``n0`` (m/s, positive down)."""
    return c * (n_j2000 - n0)


def probe_geo(lon_geo, lat_geo, c):
    """``c`` times ``lon_geo + 2·lat_geo`` (m/s, positive down)."""
    return c * (lon_geo + 2.0 * lat_geo)


def n_minus_z(n_j2000, z_refl):
    """``n_j2000 − z_refl``: with ``dt_sub = 1`` s one sub-step ends at ``n_j2000``."""
    return n_j2000 - z_refl


def n_at_two(sub_step, n_j2000):
    """``n_j2000`` in the sub-step 2, else 0."""
    return ops.select(sub_step == 2, n_j2000, 0.0)


def _number(key, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} {value!r}; valid: a number")
    return float(value)


class SolarProbe:
    """Vertical velocity terms of the solar time argument and of the geographic position.

    Settings: ``read`` (``n``: the term :func:`probe_n`; ``geo``:
    :func:`probe_geo`; ``both``: the two terms, in this order; default
    ``n``), ``c`` (the factor, default 1e-3), ``n0`` (days, default 0) and
    ``n_sub`` (the module's own sub-step count, default 1).
    """
    name = "solar_probe"
    version = "1.0"
    module_id = 63
    _KEYS = ("c", "n0", "n_sub", "read")
    _READS = ("n", "geo", "both")

    def __init__(self, read, c, n0, n_sub):
        self.read, self.c, self.n0, self.n_sub = read, c, n0, n_sub

    @classmethod
    def parse_config(cls, raw):
        unknown = sorted(set(raw) - set(cls._KEYS))
        if unknown:
            raise ValueError(f"unknown keys {unknown}; valid: {', '.join(cls._KEYS)}")
        read = raw.get("read", "n")
        if read not in cls._READS:
            raise ValueError(f"read {read!r}; valid: {', '.join(cls._READS)}")
        n_sub = raw.get("n_sub", 1)
        if isinstance(n_sub, bool) or not isinstance(n_sub, int) or n_sub < 1:
            raise ValueError(f"n_sub {n_sub!r}; valid: an int >= 1")
        return cls(read, _number("c", raw.get("c", 1e-3)), _number("n0", raw.get("n0", 0.0)),
                   n_sub)

    def canonical_config(self):
        return {"c": self.c, "n0": self.n0, "n_sub": self.n_sub, "read": self.read}

    def properties(self):
        return ()

    def required_fields(self):
        return ()

    def resources(self):
        return Resources(writes=("velocity.vertical",))

    def backward_policy(self):
        return BackwardPolicy.ALLOW

    def rng_streams(self):
        return {}

    def kernels(self):
        out = ()
        if self.read in ("n", "both"):
            out += (KernelSpec("vertical_velocity", probe_n, ("n_j2000", "const.c", "const.n0"),
                               ("dw",)),)
        if self.read in ("geo", "both"):
            out += (KernelSpec("vertical_velocity", probe_geo, ("lon_geo", "lat_geo", "const.c"),
                               ("dw",), needs_geo_pos=True),)
        return out

    def preflight(self, context):
        return Preflight(n_sub=self.n_sub, constants={"c": self.c, "n0": self.n0})
