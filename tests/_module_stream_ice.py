"""A physics module for tests of the ice on an auxiliary stream (and of a thickness).

:class:`StreamIce` declares a ``masked_uv`` field requirement on the stream ``stream`` of its
settings (concentration ``conc_var``, floor ``floor``) and, with ``thick_var``, a ``conc_at``
requirement on the same stream (``params={"volume": 1.0}`` with ``volume: true``).  Its one
``post_step`` kernel proposes nothing and writes the end-of-step ice inputs into record
properties written to the trajectory output: ``s_conc`` (``ice_conc``), ``s_conc_ok``,
``s_endm`` (``ice_end_all_masked``) and, with a thickness, ``s_thick`` (``ice_thick``) and
``s_thick_ok``.

:class:`PrimaryThick` is the masked primary field of ``tests/_module_masked.py`` with a
``conc_at`` requirement on the primary stream beside it; its kernel writes ``s_thick0``
(``ice_thick0``), ``s_thick0_ok``, ``s_thick`` and ``s_thick_ok``.

:class:`PlainIce` reads the role ``conc_var`` (default ``"a_ice"``) of the stream ``ice`` as a
plain ``passive_step`` field (no evaluator) in an ``update_state`` kernel that copies it into
the record property ``p_conc`` (``restart=False``).
"""
from __future__ import annotations

from kelp.api import (BackwardPolicy, FieldRequirement, KernelSpec, ParticleStatus,
                      PropertySpec, Resources, StatusReason)

#: the one proposal of the kernels (never made: they propose no change)
_RETIRED = (int(ParticleStatus.RETIRED), int(StatusReason.ICE_ABSENT))


def stream_post(ice_conc, ice_conc_ok, ice_end_all_masked):
    """No proposal; the end-of-step concentration, its flag and the all-masked flag."""
    return (0, 0, ice_conc + 0.0, ice_conc_ok + 0.0, ice_end_all_masked + 0.0)


def stream_post_thick(ice_conc, ice_conc_ok, ice_end_all_masked, ice_thick, ice_thick_ok):
    """:func:`stream_post` and the end-of-step thickness and its flag."""
    return (0, 0, ice_conc + 0.0, ice_conc_ok + 0.0, ice_end_all_masked + 0.0,
            ice_thick + 0.0, ice_thick_ok + 0.0)


def primary_post_thick(ice_thick0, ice_thick0_ok, ice_thick, ice_thick_ok):
    """No proposal; the thickness at the step start and end and their flags."""
    return (0, 0, ice_thick0 + 0.0, ice_thick0_ok + 0.0, ice_thick + 0.0, ice_thick_ok + 0.0)


def plain_update(field, field_ok):
    """The held step-start sample of the plain field where it is valid, else 0."""
    return field * field_ok + 0.0


def _record(name):
    return PropertySpec(name, "float64", initial=0.0)


class _Base:
    version = "1.0"

    def resources(self):
        return Resources(writes=("status.proposal",))

    def backward_policy(self):
        return BackwardPolicy.ALLOW

    def rng_streams(self):
        return {}

    def proposals(self):
        return (_RETIRED,)

    def canonical_config(self):
        return dict(self.raw)


class StreamIce(_Base):
    """Settings: ``stream`` (default ``"ice"``), ``conc_var`` (``"a_ice"``), ``floor`` (0.15),
    ``thick_var`` (None), ``volume`` (False)."""
    name = "stream_ice"
    module_id = 81
    _KEYS = ("stream", "conc_var", "floor", "thick_var", "volume")

    def __init__(self, raw):
        self.raw = raw
        self.stream = raw.get("stream", "ice")
        self.conc_var = raw.get("conc_var", "a_ice")
        self.floor = float(raw.get("floor", 0.15))
        self.thick_var = raw.get("thick_var")
        self.volume = bool(raw.get("volume", False))

    @classmethod
    def parse_config(cls, raw):
        unknown = sorted(set(raw) - set(cls._KEYS))
        if unknown:
            raise ValueError(f"unknown keys {unknown}; valid: {', '.join(cls._KEYS)}")
        return cls(dict(raw))

    def properties(self):
        names = ("s_conc", "s_conc_ok", "s_endm")
        if self.thick_var is not None:
            names += ("s_thick", "s_thick_ok")
        return tuple(_record(n) for n in names)

    def required_fields(self):
        out = (FieldRequirement(self.stream, self.conc_var, "active_stage",
                                evaluator="masked_uv", params={"floor": self.floor}),)
        if self.thick_var is not None:
            out += (FieldRequirement(self.stream, self.thick_var, "passive_step",
                                     evaluator="conc_at",
                                     params={"volume": 1.0 if self.volume else 0.0}),)
        return out

    def kernels(self):
        if self.thick_var is None:
            return (KernelSpec("post_step", stream_post,
                               ("ice_conc", "ice_conc_ok", "ice_end_all_masked"),
                               ("status", "reason", "s_conc", "s_conc_ok", "s_endm")),)
        return (KernelSpec("post_step", stream_post_thick,
                           ("ice_conc", "ice_conc_ok", "ice_end_all_masked", "ice_thick",
                            "ice_thick_ok"),
                           ("status", "reason", "s_conc", "s_conc_ok", "s_endm", "s_thick",
                            "s_thick_ok")),)


class PrimaryThick(_Base):
    """Settings: ``conc_var`` (default ``"a_ice"``), ``floor`` (0.01), ``thick_var``
    (``"h_ice"``), ``volume`` (False)."""
    name = "primary_thick"
    module_id = 82
    _KEYS = ("conc_var", "floor", "thick_var", "volume")

    def __init__(self, raw):
        self.raw = raw
        self.conc_var = raw.get("conc_var", "a_ice")
        self.floor = float(raw.get("floor", 0.01))
        self.thick_var = raw.get("thick_var", "h_ice")
        self.volume = bool(raw.get("volume", False))

    @classmethod
    def parse_config(cls, raw):
        unknown = sorted(set(raw) - set(cls._KEYS))
        if unknown:
            raise ValueError(f"unknown keys {unknown}; valid: {', '.join(cls._KEYS)}")
        return cls(dict(raw))

    def properties(self):
        return tuple(_record(n) for n in ("s_thick0", "s_thick0_ok", "s_thick", "s_thick_ok"))

    def required_fields(self):
        return (FieldRequirement("primary", self.conc_var, "active_stage", evaluator="masked_uv",
                                 params={"floor": self.floor}),
                FieldRequirement("primary", self.thick_var, "passive_step", evaluator="conc_at",
                                 params={"volume": 1.0 if self.volume else 0.0}))

    def kernels(self):
        return (KernelSpec("post_step", primary_post_thick,
                           ("ice_thick0", "ice_thick0_ok", "ice_thick", "ice_thick_ok"),
                           ("status", "reason", "s_thick0", "s_thick0_ok", "s_thick",
                            "s_thick_ok")),)


class PlainIce:
    """Settings: ``conc_var`` (default ``"a_ice"``)."""
    name = "plain_ice"
    version = "1.0"
    module_id = 83
    _KEYS = ("conc_var",)

    def __init__(self, raw):
        self.raw = raw
        self.conc_var = raw.get("conc_var", "a_ice")

    @classmethod
    def parse_config(cls, raw):
        unknown = sorted(set(raw) - set(cls._KEYS))
        if unknown:
            raise ValueError(f"unknown keys {unknown}; valid: {', '.join(cls._KEYS)}")
        return cls(dict(raw))

    def canonical_config(self):
        return dict(self.raw)

    def properties(self):
        return (PropertySpec("p_conc", "float64", initial=0.0, restart=False),)

    def required_fields(self):
        return (FieldRequirement("ice", self.conc_var, "passive_step"),)

    def resources(self):
        return Resources()

    def backward_policy(self):
        return BackwardPolicy.ALLOW

    def rng_streams(self):
        return {}

    def kernels(self):
        return (KernelSpec("update_state", plain_update,
                           (f"field.{self.conc_var}", f"field_ok.{self.conc_var}"),
                           ("p_conc",)),)
