"""kelp.api — the public surface a physics module is written against.

A module declares itself with the data types of :mod:`kelp.api.specs`
(hooks, fields, kernels, the backward policy, resources) and follows the
:class:`Module` protocol; its per-particle properties are
:class:`PropertySpec` declarations, its random draws use component codes
(:func:`comp_code`) with its id at or above :data:`MODULE_ID_MIN`.

This package imports only the standard library, numpy and the core modules
it re-exports (``numerics.rng`` loads Numba when it is installed).
"""
from __future__ import annotations

from ..core.particles import FailureReason, ParticleStatus, StatusReason
from ..core.properties import PropertySpec
from ..numerics.rng import MODULE_ID_MIN, comp_code
from .ids import BUILTIN_MODULE_IDS
from .module import REQUIRED_ATTRIBUTES, REQUIRED_METHODS, Module, Observer
from .specs import FIELD_ROLES, KNOWN_HOOKS, BackwardPolicy, FieldRequirement, KernelSpec, Resources

__all__ = [
    "BUILTIN_MODULE_IDS", "BackwardPolicy", "FIELD_ROLES", "FailureReason", "FieldRequirement",
    "KNOWN_HOOKS", "KernelSpec", "MODULE_ID_MIN", "Module", "Observer", "ParticleStatus",
    "PropertySpec", "REQUIRED_ATTRIBUTES", "REQUIRED_METHODS", "Resources", "StatusReason",
    "comp_code",
]
