"""A physics module that writes an ``int64`` property, for tests (not collected).

:class:`Int64Probe` (``int64_probe``, id 101) has the property ``qn`` (``int64``,
initial 0, not written to the output) and one kernel, of the hook ``hook``, that
returns the setting ``value`` for it, or ``value + 0.5`` for the particles of
``bad_pids``.  A kernel computes in float64; the store into an ``int64`` property
needs an integral value of a magnitude up to ``2**53``, so ``bad_pids`` (or a
``value`` that is not integral) stops the run.

Settings:

- ``hook``: ``update_state`` (the default), ``post_step``, ``post_resolve`` or
  ``init_particles``;
- ``value`` (float, default 1.0): the kernel input ``const.value``;
- ``bad_pids`` (a list of at most two particle ids, default empty);
- ``form``: ``plain`` (the default); ``rint``: the kernel returns
  ``ops.rint(value)``; ``count``: it returns ``qn + value``, reading the property it
  writes (both ``update_state`` only); ``two``: two ``init_particles`` kernels, for the
  ``int64`` properties ``qa`` and ``qb`` instead of ``qn``, each with one bad particle,
  the first and the second of ``bad_pids``; ``twice``: two ``post_step`` kernels that both
  write ``qn``;
- ``to_write`` (default false): whether the properties are written to the output;
- ``dtype`` (default ``int64``): the dtype of ``qn``.
"""
from __future__ import annotations

from kelp.api import (BackwardPolicy, KernelSpec, ParticleStatus, Preflight, PropertySpec,
                      Resources, StatusReason, ops)

MODULE_ID = 101


def _value(pid, value, bad0, bad1):
    """``value``, or ``value + 0.5`` for the particles ``bad0`` and ``bad1``."""
    bad = ops.select(pid == bad0, 1.0, ops.select(pid == bad1, 1.0, 0.0))
    return value + 0.5 * bad


def probe_update(pid, value, bad0, bad1):
    """The value for ``qn``."""
    return _value(pid, value, bad0, bad1)


def probe_update_rint(value):
    """The value rounded in the kernel, ties to even."""
    return ops.rint(value)


def probe_update_count(qn, value):
    """The property read back, plus the value."""
    return qn + value


def probe_post(pid, value, bad0, bad1):
    """No status proposal, and the value for ``qn``."""
    return (0, 0, _value(pid, value, bad0, bad1))


def probe_resolve(pid, value, bad0, bad1):
    """The value for ``qn``."""
    return _value(pid, value, bad0, bad1)


def probe_post_second(pid, value, bad0, bad1):
    """A second ``post_step`` writer of ``qn``."""
    return (0, 0, _value(pid, value, bad0, bad1))


def probe_init(pid, value, bad0, bad1):
    """The value for ``qn``."""
    return _value(pid, value, bad0, bad1)


def probe_init_a(pid, value, bad0):
    """The value for ``qa``, bad for the first bad particle."""
    return _value(pid, value, bad0, -1.0)


def probe_init_b(pid, value, bad1):
    """The value for ``qb``, bad for the second bad particle."""
    return _value(pid, value, bad1, -1.0)


def probe_lowest(pid):
    """An integer, not a float: the lowest ``int64`` for the particle 1, else 7."""
    return ops.select(pid == 1, -9223372036854775808, 7)


KERNEL_FUNCTIONS = (probe_update, probe_update_rint, probe_update_count, probe_post,
                    probe_resolve, probe_post_second, probe_init, probe_init_a, probe_init_b, probe_lowest)

_HOOKS = ("update_state", "post_step", "post_resolve", "init_particles")
_FORMS = ("plain", "rint", "count", "two", "twice")
_READS = ("pid", "const.value", "const.bad0", "const.bad1")


class Int64Probe:
    """The ``int64`` test module (see the module docstring)."""
    name = "int64_probe"
    version = "1.0"
    module_id = MODULE_ID
    _KEYS = ("hook", "value", "bad_pids", "form", "dtype", "to_write")

    def __init__(self, settings):
        self.settings = settings

    @classmethod
    def parse_config(cls, raw):
        unknown = sorted(set(raw) - set(cls._KEYS))
        if unknown:
            raise ValueError(f"unknown keys {unknown}; valid: {', '.join(cls._KEYS)}")
        s = {"hook": raw.get("hook", "update_state"), "value": float(raw.get("value", 1.0)),
             "bad_pids": [int(p) for p in raw.get("bad_pids", ())],
             "form": raw.get("form", "plain"), "dtype": raw.get("dtype", "int64"),
             "to_write": bool(raw.get("to_write", False))}
        if s["hook"] not in _HOOKS or s["form"] not in _FORMS or len(s["bad_pids"]) > 2:
            raise ValueError(f"settings {s!r}")
        return cls(s)

    def canonical_config(self):
        return dict(self.settings)

    def properties(self):
        names = ("qa", "qb") if self.settings["form"] == "two" else ("qn",)
        return tuple(PropertySpec(n, self.settings["dtype"], initial=0.0,
                                  to_write=self.settings["to_write"]) for n in names)

    def required_fields(self):
        return ()

    def resources(self):
        return Resources(writes=("status.proposal",) if self.settings["hook"] == "post_step"
                         else ())

    def backward_policy(self):
        return BackwardPolicy.ALLOW

    def rng_streams(self):
        return {}

    def proposals(self):
        if self.settings["hook"] != "post_step":
            return ()
        return ((int(ParticleStatus.ALIVE), int(StatusReason.NONE)),)

    def constants(self):
        """The run constants the kernels read (``bad0``, ``bad1``: -1 for no particle)."""
        bad = [float(p) for p in self.settings["bad_pids"]] + [-1.0, -1.0]
        out = {"value": self.settings["value"], "bad0": bad[0], "bad1": bad[1]}
        read = {x[len("const."):] for k in self.kernels() for x in k.inputs
                if x.startswith("const.")}
        return {name: v for name, v in out.items() if name in read}

    def preflight(self, context):
        return Preflight(constants=self.constants())

    def kernels(self):
        hook, form = self.settings["hook"], self.settings["form"]
        if form == "two":
            return (KernelSpec("init_particles", probe_init_a,
                               ("pid", "const.value", "const.bad0"), ("qa",)),
                    KernelSpec("init_particles", probe_init_b,
                               ("pid", "const.value", "const.bad1"), ("qb",)))
        if form == "rint":
            return (KernelSpec("update_state", probe_update_rint, ("const.value",), ("qn",)),)
        if form == "count":
            return (KernelSpec("update_state", probe_update_count, ("qn", "const.value"),
                               ("qn",)),)
        if form == "twice":
            return tuple(KernelSpec("post_step", f, _READS, ("status", "reason", "qn"))
                         for f in (probe_post, probe_post_second))
        if hook == "post_step":
            return (KernelSpec(hook, probe_post, _READS, ("status", "reason", "qn")),)
        function = {"update_state": probe_update, "post_resolve": probe_resolve,
                    "init_particles": probe_init}[hook]
        return (KernelSpec(hook, function, _READS, ("qn",)),)
