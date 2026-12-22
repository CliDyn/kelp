"""Modules that sample a scalar of the run's own output once per step (not collected).

:class:`PrimaryProbe` (``primary_probe``, id 110) requests one ``passive_step``
field and copies its sample and its validity, in an ``update_state`` kernel on
the statuses ``ALIVE`` and ``BEACHED``, into the float64 record properties
``pp_value`` and ``pp_ok``.  Settings: ``stream`` (``primary`` or an auxiliary
stream, default ``primary``), ``role`` (the name the kernel reads, default
``temp``), ``source_var`` (the variable of the run's dataset, default
``temp``; read with ``stream: primary`` only), ``ask`` (the role its
``preflight`` asks the units of, default ``role``), and, only when given,
``max_interval_s`` and ``warn_interval_s`` (the limits of the record interval
of a primary field, s).

Its ``preflight`` appends ``(module name, context.field_units(stream, ask))``
to :data:`SEEN` (a units text may be None, which ``Preflight.metadata`` does
not hold).  :class:`PrimaryProbeTwo` (``primary_probe_two``, id 111) is the
same with the properties ``pq_value`` and ``pq_ok``.
"""
from __future__ import annotations

from kelp.api import (BackwardPolicy, FieldRequirement, KernelSpec, Preflight, PropertySpec,
                      Resources)

#: ``(module name, units)`` of every ``preflight`` call since the list was cleared
SEEN: list = []


def copy_sample(value, ok):
    """The sample and its validity, as the driver hands them over."""
    return (value + 0.0, ok + 0.0)


KERNEL_FUNCTIONS = (copy_sample,)


class PrimaryProbe:
    """The sampling test module (see the module docstring)."""
    name = "primary_probe"
    version = "1.0"
    module_id = 110
    prefix = "pp"
    _DEFAULTS = {"stream": "primary", "role": "temp", "source_var": "temp", "ask": None}
    _LIMITS = ("max_interval_s", "warn_interval_s")

    def __init__(self, settings):
        self.settings = settings

    @classmethod
    def parse_config(cls, raw):
        unknown = sorted(set(raw) - set(cls._DEFAULTS) - set(cls._LIMITS))
        if unknown:
            raise ValueError(f"unknown keys {unknown}; valid: {', '.join(cls._DEFAULTS)}")
        limits = {k: float(raw[k]) for k in cls._LIMITS if k in raw}
        s = {**cls._DEFAULTS, **{k: v for k, v in raw.items() if k not in limits}}
        s["ask"] = s["ask"] or s["role"]
        return cls({**{k: str(v) for k, v in s.items()}, **limits})

    def canonical_config(self):
        return dict(self.settings)

    def properties(self):
        return (PropertySpec(f"{self.prefix}_value", "float64", initial=0.0),
                PropertySpec(f"{self.prefix}_ok", "float64", initial=0.0))

    def required_fields(self):
        s = self.settings
        return (FieldRequirement(
            s["stream"], s["role"], "passive_step",
            source_var=s["source_var"] if s["stream"] == "primary" else None,
            **{k: s[k] for k in self._LIMITS if k in s}),)

    def resources(self):
        return Resources()

    def backward_policy(self):
        return BackwardPolicy.ALLOW

    def rng_streams(self):
        return {}

    def preflight(self, context):
        SEEN.append((self.name, context.field_units(self.settings["stream"],
                                                    self.settings["ask"])))
        return Preflight()

    def kernels(self):
        role = self.settings["role"]
        return (KernelSpec("update_state", copy_sample, (f"field.{role}", f"field_ok.{role}"),
                           (f"{self.prefix}_value", f"{self.prefix}_ok"),
                           statuses=("ALIVE", "BEACHED")),)


class PrimaryProbeTwo(PrimaryProbe):
    """:class:`PrimaryProbe` under another name, id and pair of properties."""
    name = "primary_probe_two"
    module_id = 111
    prefix = "pq"
