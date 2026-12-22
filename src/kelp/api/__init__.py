"""kelp.api — the public surface a physics module is written against.

A module declares itself with the data types of :mod:`kelp.api.specs`
(hooks, fields, kernels, the backward policy, resources) and follows the
:class:`Module` protocol; its per-particle properties are
:class:`PropertySpec` declarations, its random draws use component codes
(:func:`comp_code`) with its id at or above :data:`MODULE_ID_MIN`.  Its
outcomes at the sea surface and the bed are :class:`Boundaries` of
:class:`Outcome` values, and what it needs once the run's data are known a
:class:`Preflight` read from a :class:`PreflightContext`
(:mod:`kelp.api.preflight`); the inputs of the hooks this version drives
are :data:`HOOK_INPUTS`; the status sets
(:data:`MOBILE_STATUSES`, ...) and :func:`in_set` say which particles a part
of the step treats; a module's optional ``for_run`` receives the run's
:class:`RunShape`.

This package imports only the standard library, numpy and the core modules
it re-exports (``numerics.rng`` loads Numba when it is installed).
"""
from __future__ import annotations

from ..core.particles import (COASTAL_STATUSES, COLUMN_STATUSES, IMMOBILE_STATUSES,
                              MOBILE_STATUSES, TERMINAL_STATUSES, FailureReason, ParticleStatus,
                              StatusReason, in_set)
from ..core.properties import PropertySpec
from ..numerics.rng import MODULE_ID_MIN, comp_code
from .ids import BUILTIN_MODULE_IDS
from .module import REQUIRED_ATTRIBUTES, REQUIRED_METHODS, Module, Observer
from .preflight import (Boundaries, OuterGuard, Outcome, Preflight, PreflightContext, RunSubsteps,
                        SubstepGuard)
from .specs import (FIELD_ROLES, HOOK_INPUTS, KNOWN_HOOKS, BackwardPolicy, FieldRequirement,
                    KernelSpec, Resources, RunShape)

__all__ = [
    "BUILTIN_MODULE_IDS", "BackwardPolicy", "Boundaries", "COASTAL_STATUSES", "COLUMN_STATUSES",
    "FIELD_ROLES", "FailureReason", "FieldRequirement", "HOOK_INPUTS", "IMMOBILE_STATUSES",
    "KNOWN_HOOKS", "KernelSpec", "MOBILE_STATUSES", "MODULE_ID_MIN", "Module", "Observer",
    "Outcome", "OuterGuard", "ParticleStatus", "Preflight", "PreflightContext", "PropertySpec",
    "REQUIRED_ATTRIBUTES", "REQUIRED_METHODS", "Resources", "RunShape", "RunSubsteps",
    "StatusReason", "SubstepGuard", "TERMINAL_STATUSES", "comp_code", "in_set",
]
