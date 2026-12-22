"""Physics modules for tests of the ``post_step`` hook.

:class:`Reenter` rises with the speed ``rise`` in the vertical column step,
becomes ``SURFACED`` at the sea surface (``to_surfaced``) and proposes, in
the ``post_step`` hook, ``ALIVE`` for a particle that was ``SURFACED`` at
the step start with the reason ``owner_reason``, at the depth ``depth``
clipped to the end-of-step column (no draw).  :class:`PostOnly` has only a
``post_step`` kernel: no column resource, no ``preflight`` and no
``attributes`` method; its ``surface*`` kernels propose ``SURFACED``, its
``settle*`` kernels ``SETTLED`` and its ``retire`` kernel ``RETIRED`` (the
``*_bare`` ones without a depth, ``surface_deep`` and ``settle_high`` off the
column bound), its ``negative_*`` kernels pairs with negative codes.  The kernels are in ``tests._physics_post``.
"""
from __future__ import annotations

from kelp.api import (BackwardPolicy, Boundaries, KernelSpec, Outcome, ParticleStatus, Preflight,
                      Resources, StatusReason)
from tests import _physics_column as column
from tests import _physics_post as phys

#: the one proposal of both modules: ALIVE with the reason NONE
_ALIVE_NONE = ((ParticleStatus.ALIVE, StatusReason.NONE),)
#: the proposal of PostOnly per kernel, where it is not ALIVE with the reason NONE
_POST_ONLY_PROPOSALS = {
    "surface": ((ParticleStatus.SURFACED, StatusReason.SURFACE_HIT),),
    "surface_bare": ((ParticleStatus.SURFACED, StatusReason.SURFACE_HIT),),
    "surface_deep": ((ParticleStatus.SURFACED, StatusReason.SURFACE_HIT),),
    "settle": ((ParticleStatus.SETTLED, StatusReason.BOTTOM_HIT),),
    "settle_bare": ((ParticleStatus.SETTLED, StatusReason.BOTTOM_HIT),),
    "settle_high": ((ParticleStatus.SETTLED, StatusReason.BOTTOM_HIT),),
    "retire": ((ParticleStatus.RETIRED, StatusReason.SURFACE_HIT),),
}
#: the fixed inputs of the re-entrainment kernels
_REENTER_INPUTS = ("status0", "reason0", "z_top", "z_bot")


def _number(key, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} {value!r}; valid: a number")
    return float(value)


class Reenter:
    """A particle rises with ``rise`` (m/s, positive down), surfaces, and returns ALIVE.

    Settings: ``depth`` (the re-entry depth, m; default 2.5), ``owner_reason``
    (the step-start reason a ``SURFACED`` particle needs, 0-4; default 3),
    ``rise`` (default -1e-2) and ``kernel`` (``reenter``, the default;
    ``reenter_g``, whose depth adds ``1e-3·g`` m; ``undeclared``, which
    proposes ``SETTLED`` for every particle ``ALIVE`` at the step start, a
    status the module does not declare).
    """
    name = "reenter"
    version = "1.0"
    module_id = 60
    _KEYS = ("depth", "kernel", "owner_reason", "rise")
    _KERNELS = ("reenter", "reenter_g", "undeclared")

    def __init__(self, depth, owner_reason, rise, kernel):
        self.depth, self.owner_reason, self.rise, self.kernel = depth, owner_reason, rise, kernel

    @classmethod
    def parse_config(cls, raw):
        unknown = sorted(set(raw) - set(cls._KEYS))
        if unknown:
            raise ValueError(f"unknown keys {unknown}; valid: {', '.join(cls._KEYS)}")
        kernel = raw.get("kernel", "reenter")
        if kernel not in cls._KERNELS:
            raise ValueError(f"kernel {kernel!r}; valid: {', '.join(cls._KERNELS)}")
        owner = raw.get("owner_reason", 3)
        if isinstance(owner, bool) or not isinstance(owner, int) or not 0 <= owner <= 4:
            raise ValueError(f"owner_reason {owner!r}; valid: an int in 0-4")
        return cls(_number("depth", raw.get("depth", 2.5)), owner,
                   _number("rise", raw.get("rise", -1.0e-2)), kernel)

    def canonical_config(self):
        return {"depth": self.depth, "kernel": self.kernel, "owner_reason": self.owner_reason,
                "rise": self.rise}

    def properties(self):
        return ()

    def required_fields(self):
        return ()

    def resources(self):
        return Resources(writes=("velocity.vertical", "boundary.surface", "status.proposal"))

    def backward_policy(self):
        return BackwardPolicy.ALLOW

    def rng_streams(self):
        return {}

    def boundaries(self):
        return Boundaries(surface=Outcome.TO_SURFACED)

    def proposals(self):
        return _ALIVE_NONE

    def kernels(self):
        term = KernelSpec("vertical_velocity", column.w_term, ("const.rise", "time_dir"), ("dw",))
        consts = ("const.depth", "const.owner_reason")
        if self.kernel == "reenter":
            post = KernelSpec("post_step", phys.post_reenter, _REENTER_INPUTS + consts,
                              ("status", "reason", "z"))
        elif self.kernel == "reenter_g":
            post = KernelSpec("post_step", phys.post_reenter_g, _REENTER_INPUTS + consts + ("g",),
                              ("status", "reason", "z"))
        else:
            post = KernelSpec("post_step", phys.post_undeclared, ("status0",), ("status", "reason"))
        return (term, post)

    def preflight(self, context):
        return Preflight(constants={"depth": self.depth, "owner_reason": float(self.owner_reason),
                                    "rise": self.rise})


class PostOnly:
    """Only a ``post_step`` kernel: it writes ``status.proposal`` and proposes ALIVE.

    Settings: ``kernel`` (``fixed``, the default: ``post_reenter_fixed``, its
    numbers literals; ``const``: ``post_reenter``, which reads ``const.depth``
    and ``const.owner_reason`` that no ``Preflight.constants`` gives, since the
    module has no ``preflight`` method; ``draw``: ``post_draw``, with the
    stream ``entrain``; ``surface``: ``post_surface``, proposing ``SURFACED``
    with ``SURFACE_HIT`` at ``z_top``; ``surface_bare`` and ``surface_deep``:
    ``post_surface_bare`` (no depth) and ``post_surface_deep`` (1 m below
    ``z_top``), proposing the same; ``settle``, ``settle_bare`` and
    ``settle_high``: ``post_settle`` (at ``z_bot``), ``post_settle_bare`` (no
    depth) and ``post_settle_high`` (1 m above ``z_bot``), proposing
    ``SETTLED`` with ``BOTTOM_HIT``; ``retire``: ``post_retire``, proposing
    ``RETIRED`` with ``SURFACE_HIT``; ``negative_reason`` and ``negative_both``:
    ``post_negative_reason`` and ``post_negative_both``, whose pairs the
    module's proposal ``ALIVE`` with the reason NONE does not list).
    """
    name = "post_only"
    version = "1.0"
    module_id = 61
    _KERNELS = ("const", "draw", "fixed", "negative_both", "negative_reason", "retire",
                "settle", "settle_bare", "settle_high", "surface", "surface_bare",
                "surface_deep")

    def __init__(self, kernel):
        self.kernel = kernel

    @classmethod
    def parse_config(cls, raw):
        unknown = sorted(set(raw) - {"kernel"})
        if unknown:
            raise ValueError(f"unknown keys {unknown}; valid: kernel")
        kernel = raw.get("kernel", "fixed")
        if kernel not in cls._KERNELS:
            raise ValueError(f"kernel {kernel!r}; valid: {', '.join(cls._KERNELS)}")
        return cls(kernel)

    def canonical_config(self):
        return {"kernel": self.kernel}

    def properties(self):
        return ()

    def required_fields(self):
        return ()

    def resources(self):
        return Resources(writes=("status.proposal",))

    def backward_policy(self):
        return BackwardPolicy.ALLOW

    def rng_streams(self):
        return {"entrain": 1} if self.kernel == "draw" else {}

    def proposals(self):
        return _POST_ONLY_PROPOSALS.get(self.kernel, _ALIVE_NONE)

    def kernels(self):
        out = ("status", "reason", "z")
        two = {"retire": (phys.post_retire, ("status0", "reason0")),
               "negative_reason": (phys.post_negative_reason, ("status0",)),
               "negative_both": (phys.post_negative_both, ("status0",)),
               "surface_bare": (phys.post_surface_bare, ("status0",)),
               "settle_bare": (phys.post_settle_bare, ("status0",))}
        three = {"surface_deep": (phys.post_surface_deep, ("status0", "z_top")),
                 "settle": (phys.post_settle, ("status0", "z_bot")),
                 "settle_high": (phys.post_settle_high, ("status0", "z_bot"))}
        if self.kernel in two:
            function, inputs = two[self.kernel]
            return (KernelSpec("post_step", function, inputs, ("status", "reason")),)
        if self.kernel in three:
            function, inputs = three[self.kernel]
            return (KernelSpec("post_step", function, inputs, out),)
        if self.kernel == "surface":
            return (KernelSpec("post_step", phys.post_surface, ("status0", "z_top"), out),)
        if self.kernel == "fixed":
            return (KernelSpec("post_step", phys.post_reenter_fixed, _REENTER_INPUTS, out),)
        if self.kernel == "const":
            return (KernelSpec("post_step", phys.post_reenter,
                               _REENTER_INPUTS + ("const.depth", "const.owner_reason"), out),)
        return (KernelSpec("post_step", phys.post_draw,
                           ("seed", "real_id", "pid", "g", "module_id"), out),)
