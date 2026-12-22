"""A test physics module of the velocity lock (``velocity_lock``, kind ``state``), for tests
(not collected).

:class:`LockProbe` (``lock_probe``, id 171) declares a ``masked_uv`` field requirement on the
auxiliary stream ``stream`` of its settings (concentration ``conc_var``, floor ``floor``) and
one ``velocity_lock`` kernel, chosen by the setting ``lock``:

- ``frozen``: ``alpha = 1`` for the pair ``(SURFACED, FROZEN_IN)``, else 0;
- ``alive``: ``alpha = 1`` for the status ``ALIVE``, else 0;
- ``first``: ``alpha = 1`` for the particle with ``pid = 0``, else 0;
- ``never``: ``alpha = 0``;
- ``half``: ``alpha = 0.5`` (a value the run refuses).

The kernel :func:`lock_above` (a property ``lk_x`` and a constant ``const.cap``) serves the
unit test of the lock driver only.

With ``kh: true`` the kernel also gives ``kh_scale = 1 - alpha`` (and the module writes
``diffusion.kh_scale``).  ``initial`` gives the initial state (``status.initial``): ``none``
(the default), ``frozen`` (``(SURFACED, FROZEN_IN)`` for every particle) or ``column``
(``(SURFACED, FROZEN_IN)`` where seed column 7 is above 0.5, else ``(ALIVE, NONE)``).  With
``post: true`` a ``post_step`` kernel proposes nothing and writes the step's
``ice_all_masked`` and ``ice_end_all_masked`` into the record properties ``lk_am`` and
``lk_endm`` (written to the trajectory output).  With ``thick_var`` a ``conc_at``
requirement on the same stream sits beside the ``masked_uv`` one.
"""
from __future__ import annotations

from kelp.api import (BackwardPolicy, FieldRequirement, KernelSpec, ParticleStatus,
                      PropertySpec, Resources, StatusReason, ops)

MODULE_ID = 171
FROZEN = (int(ParticleStatus.SURFACED), int(StatusReason.FROZEN_IN))
_RETIRED = (int(ParticleStatus.RETIRED), int(StatusReason.ICE_ABSENT))


def lock_frozen(status, reason):
    """``alpha = 1`` for ``(SURFACED, FROZEN_IN)``."""
    return ops.select(status == 6, ops.select(reason == 11, 1.0, 0.0), 0.0)


def lock_frozen_kh(status, reason):
    """:func:`lock_frozen` and ``kh_scale = 1 - alpha``."""
    a = ops.select(status == 6, ops.select(reason == 11, 1.0, 0.0), 0.0)
    return (a, 1.0 - a)


def lock_kh_quarter(status, reason):
    """``(alpha, kh_scale) = (1, 0.25)`` (a value the run refuses)."""
    return (1.0 + 0.0 * status, 0.25 + 0.0 * reason)


def lock_alive(status):
    """``alpha = 1`` for ``ALIVE``."""
    return ops.select(status == 1, 1.0, 0.0)


def lock_first(pid):
    """``alpha = 1`` for the particle ``pid = 0``."""
    return ops.select(pid == 0, 1.0, 0.0)


def lock_never(time_dir):
    """``alpha = 0``."""
    return time_dir * 0.0


def lock_half(time_dir):
    """``alpha = 0.5``."""
    return time_dir * 0.0 + 0.5


def lock_above(lk_x, cap):
    """``alpha = 1`` where the property ``lk_x`` exceeds the constant ``const.cap``."""
    return ops.select(lk_x > cap, 1.0, 0.0)


def init_frozen(g):
    """``(SURFACED, FROZEN_IN)``."""
    return (6, 11)


def init_column(c):
    """``(SURFACED, FROZEN_IN)`` where ``c > 0.5``, else ``(ALIVE, NONE)``."""
    frozen = c > 0.5
    return (ops.select(frozen, 6.0, 1.0), ops.select(frozen, 11.0, 0.0))


def post_masked(ice_all_masked, ice_end_all_masked):
    """No proposal; the step's all-masked flags."""
    return (0, 0, ice_all_masked + 0.0, ice_end_all_masked + 0.0)


KERNEL_FUNCTIONS = (lock_frozen, lock_frozen_kh, lock_kh_quarter, lock_alive, lock_first, lock_never, lock_half,
                    lock_above, init_frozen, init_column, post_masked)

_LOCKS = {"frozen": (lock_frozen, ("status", "reason")),
          "alive": (lock_alive, ("status",)),
          "first": (lock_first, ("pid",)),
          "never": (lock_never, ("time_dir",)),
          "half": (lock_half, ("time_dir",))}


class LockProbe:
    """Settings: ``stream`` (default ``"ice"``), ``conc_var`` (``"a_ice"``), ``floor`` (0.15),
    ``lock`` (``"frozen"``), ``kh`` (False), ``initial`` (``"none"``), ``post`` (False),
    ``thick_var`` (None)."""
    name = "lock_probe"
    version = "1.0"
    module_id = MODULE_ID
    _KEYS = ("stream", "conc_var", "floor", "lock", "kh", "initial", "post", "thick_var")

    def __init__(self, raw):
        self.raw = dict(raw)
        self.stream = raw.get("stream", "ice")
        self.conc_var = raw.get("conc_var", "a_ice")
        self.floor = float(raw.get("floor", 0.15))
        self.lock = raw.get("lock", "frozen")
        self.kh = bool(raw.get("kh", False))
        self.initial = raw.get("initial", "none")
        self.post = bool(raw.get("post", False))
        self.thick_var = raw.get("thick_var")

    @classmethod
    def parse_config(cls, raw):
        unknown = sorted(set(raw) - set(cls._KEYS))
        if unknown:
            raise ValueError(f"unknown keys {unknown}; valid: {', '.join(cls._KEYS)}")
        if raw.get("lock", "frozen") not in _LOCKS:
            raise ValueError(f"lock {raw.get('lock')!r}; valid: {', '.join(_LOCKS)}")
        if raw.get("initial", "none") not in ("none", "frozen", "column"):
            raise ValueError(f"initial {raw.get('initial')!r}; valid: none, frozen, column")
        if raw.get("kh") and raw.get("lock", "frozen") != "frozen":
            raise ValueError("kh needs lock: frozen")
        return cls(raw)

    def canonical_config(self):
        return dict(self.raw)

    def properties(self):
        if not self.post:
            return ()
        return (PropertySpec("lk_am", "float64", initial=0.0),
                PropertySpec("lk_endm", "float64", initial=0.0))

    def required_fields(self):
        out = (FieldRequirement(self.stream, self.conc_var, "active_stage",
                                evaluator="masked_uv", params={"floor": self.floor}),)
        if self.thick_var is not None:
            out += (FieldRequirement(self.stream, self.thick_var, "passive_step",
                                     evaluator="conc_at", params={"volume": 0.0}),)
        return out

    def resources(self):
        writes = ["velocity.lock"]
        if self.kh:
            writes.append("diffusion.kh_scale")
        if self.initial != "none":
            writes.append("status.initial")
        if self.post:
            writes.append("status.proposal")
        return Resources(writes=tuple(writes))

    def backward_policy(self):
        return BackwardPolicy.ALLOW

    def rng_streams(self):
        return {}

    def initial_pairs(self):
        if self.initial == "frozen":
            return (FROZEN,)
        if self.initial == "column":
            return ((int(ParticleStatus.ALIVE), 0), FROZEN)
        return ()

    def proposals(self):
        return (_RETIRED,) if self.post else ()

    def kernels(self):
        out = []
        if self.kh:
            out.append(KernelSpec("velocity_lock", lock_frozen_kh, ("status", "reason"),
                                  ("alpha", "kh_scale"), vel_lock_kind="state"))
        else:
            fn, inputs = _LOCKS[self.lock]
            out.append(KernelSpec("velocity_lock", fn, inputs, ("alpha",),
                                  vel_lock_kind="state"))
        if self.initial == "frozen":
            out.append(KernelSpec("init_particles", init_frozen, ("g",), ("status", "reason")))
        elif self.initial == "column":
            out.append(KernelSpec("init_particles", init_column, ("seed_column_7",),
                                  ("status", "reason")))
        if self.post:
            out.append(KernelSpec("post_step", post_masked,
                                  ("ice_all_masked", "ice_end_all_masked"),
                                  ("status", "reason", "lk_am", "lk_endm")))
        return tuple(out)
