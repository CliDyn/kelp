"""A physics module for the tests of the small core hooks a module may use (not collected).

:class:`CoreProbe` (``core_probe``, id 102) does nothing unless a setting switches a part on:

- ``refuse: <text>``: ``refuses_resuspension()`` returns the text (default None);
- ``refuse_bad: <value>``: it returns that value as given (``1``: not a text);
- ``record: <path>``: a key listed in ``PATH_KEYS``; ``parse_config`` keeps the path it is
  given in ``PARSED_RECORDS``, the canonical configuration holds the file name only;
- ``ice_resolve: true``: every particle starts ``(SURFACED, SURFACE_HIT)``, a ``masked_uv``
  requirement on the stream ``ice`` (concentration ``a_ice``, floor 0.15) and one
  ``post_resolve`` kernel, without a ``post_step`` one, that copies ``ice_conc``,
  ``ice_conc_ok`` and ``ice_end_all_masked`` into ``cp_conc``, ``cp_ok`` and ``cp_endm``;
- ``context: true``: ``preflight`` appends ``(context.release_z, context.statistics_weights())``
  to ``SEEN``.
"""
from __future__ import annotations

import os

from kelp.api import (BackwardPolicy, FieldRequirement, KernelSpec, ParticleStatus, Preflight,
                      PropertySpec, Resources, StatusReason)

#: ``(release_z, statistics_weights())`` of every preflight of a ``context: true`` probe
SEEN: list = []
#: the ``record`` value of every ``parse_config`` call that gives one
PARSED_RECORDS: list = []

#: the initial pair of ``ice_resolve``
SURFACE_START = (int(ParticleStatus.SURFACED), int(StatusReason.SURFACE_HIT))


def init_surfaced(g):
    """``(SURFACED, SURFACE_HIT)``."""
    return (6, 3)


def copy_ice(ice_conc, ice_conc_ok, ice_end_all_masked):
    """The three step-end ice inputs, unchanged."""
    return (ice_conc + 0.0, ice_conc_ok + 0.0, ice_end_all_masked + 0.0)


class CoreProbe:
    """See the module docstring."""
    name = "core_probe"
    version = "1.0"
    module_id = 102
    PATH_KEYS = ("record",)
    _KEYS = ("refuse", "refuse_bad", "record", "ice_resolve", "context")

    def __init__(self, raw):
        self.raw = raw
        self.ice = bool(raw.get("ice_resolve", False))

    @classmethod
    def parse_config(cls, raw):
        unknown = sorted(set(raw) - set(cls._KEYS))
        if unknown:
            raise ValueError(f"unknown keys {unknown}; valid: {', '.join(cls._KEYS)}")
        if "record" in raw:
            if not isinstance(raw["record"], str):
                raise ValueError(f"record {raw['record']!r}; valid: a path")
            PARSED_RECORDS.append(raw["record"])
        return cls(dict(raw))

    def canonical_config(self):
        out = dict(self.raw)
        if "record" in out:
            out["record"] = os.path.basename(out["record"])
        return out

    def refuses_resuspension(self):
        return self.raw.get("refuse_bad", self.raw.get("refuse"))

    def properties(self):
        if not self.ice:
            return ()
        return tuple(PropertySpec(n, "float64", initial=-1.0)
                     for n in ("cp_conc", "cp_ok", "cp_endm"))

    def required_fields(self):
        if not self.ice:
            return ()
        return (FieldRequirement("ice", "a_ice", "active_stage", evaluator="masked_uv",
                                 params={"floor": 0.15}),)

    def resources(self):
        return Resources(writes=("status.initial",) if self.ice else ())

    def backward_policy(self):
        return BackwardPolicy.ALLOW

    def rng_streams(self):
        return {}

    def initial_pairs(self):
        return (SURFACE_START,) if self.ice else ()

    def preflight(self, context):
        if self.raw.get("context"):
            SEEN.append((context.release_z, context.statistics_weights()))
        return Preflight()

    def kernels(self):
        if not self.ice:
            return ()
        return (KernelSpec("init_particles", init_surfaced, ("g",), ("status", "reason")),
                KernelSpec("post_resolve", copy_ice,
                           ("ice_conc", "ice_conc_ok", "ice_end_all_masked"),
                           ("cp_conc", "cp_ok", "cp_endm")))
