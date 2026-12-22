"""A physics module for tests of the masked primary field.

:class:`Masked` declares one field requirement: the primary velocity
interpolated with a concentration mask (``stream="primary"``,
``role="active_stage"``, ``evaluator="masked_uv"``, ``params={"floor": f}``)
on the variable ``conc_var`` of its settings, and one ``post_step`` kernel,
:func:`masked_post`: a particle whose step was all-masked (no valid ice node
at a stage) is proposed ``RETIRED`` with the reason ``ICE_ABSENT``; the
property ``seen_conc`` (float64, NaN until written, one value per trajectory)
takes the end-of-step concentration ``ice_conc`` where it is valid
(``ice_conc_ok``) and the step was not all-masked.  :func:`make_masked` gives
a fresh class of another name and id with the same requirement (two masked
modules in one run).
"""
from __future__ import annotations

import math

from kelp.api import (BackwardPolicy, FieldRequirement, KernelSpec, ParticleStatus,
                      PropertySpec, Resources, StatusReason, ops)

#: the one proposal of :func:`masked_post`
RETIRED_ICE_ABSENT = (int(ParticleStatus.RETIRED), int(StatusReason.ICE_ABSENT))


def masked_post(ice_all_masked, ice_conc, ice_conc_ok):
    """``RETIRED`` / ``ICE_ABSENT`` on an all-masked step (else no change);
    ``seen_conc = ice_conc`` under the mask ``ice_conc_ok`` and not all-masked."""
    gone = ice_all_masked > 0.5
    ok = ops.select(gone, 0.0, ice_conc_ok)
    return (ops.select(gone, 8, 0), ops.select(gone, 5, 0), ice_conc + 0.0, ok)


class Masked:
    """Settings: ``conc_var`` (the concentration variable; default ``"a_ice"``)
    and ``floor`` (the mask floor, a number; default 0.01)."""
    name = "masked"
    version = "1.0"
    module_id = 70
    _KEYS = ("conc_var", "floor")

    def __init__(self, conc_var, floor):
        self.conc_var, self.floor = conc_var, floor

    @classmethod
    def parse_config(cls, raw):
        unknown = sorted(set(raw) - set(cls._KEYS))
        if unknown:
            raise ValueError(f"unknown keys {unknown}; valid: {', '.join(cls._KEYS)}")
        conc_var = raw.get("conc_var", "a_ice")
        if not isinstance(conc_var, str) or not conc_var:
            raise ValueError(f"conc_var {conc_var!r}; valid: a variable name")
        floor = raw.get("floor", 0.01)
        if isinstance(floor, bool) or not isinstance(floor, (int, float)):
            raise ValueError(f"floor {floor!r}; valid: a number")
        return cls(conc_var, float(floor))

    def canonical_config(self):
        return {"conc_var": self.conc_var, "floor": self.floor}

    def properties(self):
        return (PropertySpec("seen_conc", "float64", initial=math.nan, scope="trajectory",
                             to_write=True, long_name="last valid end-of-step concentration"),)

    def required_fields(self):
        return (FieldRequirement("primary", self.conc_var, "active_stage", evaluator="masked_uv",
                                 params={"floor": self.floor}),)

    def resources(self):
        return Resources(writes=("status.proposal",))

    def backward_policy(self):
        return BackwardPolicy.ALLOW

    def rng_streams(self):
        return {}

    def kernels(self):
        return (KernelSpec("post_step", masked_post,
                           ("ice_all_masked", "ice_conc", "ice_conc_ok"),
                           ("status", "reason", "seen_conc", "mask.ok"),
                           write_when=(("seen_conc", "mask.ok"),)),)

    def proposals(self):
        return (RETIRED_ICE_ABSENT,)


def make_masked(name, module_id):
    """A fresh subclass of :class:`Masked` named ``name`` with id ``module_id``."""
    return type(f"Masked_{name}", (Masked,), {"name": name, "module_id": module_id})
