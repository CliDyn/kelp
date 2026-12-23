"""Physics modules of Stage 2 of the step, for tests (not collected).

:class:`PhaseModule` (``phase_mod``, id 96) has one ``update_state`` kernel
without a field: it writes the record-scope integer properties

- ``dvm_phase`` (``uint8``, ``restart=False``, flags ``0 night``,
  ``1 day``; the meanings are the setting ``meanings``): 1 on odd steps,
  else 0;
- ``i8_val`` (``int8``): ``-3``;
- ``i32_val`` (``int32``): ``123456 + g``;

and declares ``i64_big`` (``int64``, record scope, initial ``2**53 - 1``),
which no kernel writes.  Setting ``i64`` (default true) leaves the latter
out when false.

:class:`FieldReader` (``field_reader``, id 97) reads the passive field
``par`` of the stream ``light`` in a ``vertical_velocity`` term
(``dw = const.k * field.par`` where ``field_ok.par``; two sub-steps per
step) and in a ``post_step`` kernel that copies ``field.par`` and
``field_ok.par`` into the float64 properties ``fr_par_post`` and
``fr_ok_post``; it has no ``update_state`` kernel.  Setting ``k``
(default ``1e-7``).

:class:`BedProbe` (``bed_probe``, id 107) copies the input ``on_bed`` of the
``update_state`` hook into the float64 record property ``bp_on_bed``.

The kernels are module-level functions of this file.
"""
from __future__ import annotations

from kelp.api import (BackwardPolicy, FieldRequirement, KernelSpec, ParticleStatus, Preflight,
                      PropertySpec, Resources, StatusReason, ops)


def phase_update(t, g):
    """``(dvm_phase, i8_val, i32_val)`` of the step ``g``."""
    gf = g + 0.0
    odd = gf - 2.0 * ops.floor(gf * 0.5)
    return (ops.select(odd > 0.5, 1.0, 0.0), -3.0, 123456.0 + gf)


def par_term(k, par, ok):
    """The vertical velocity ``k * par`` (positive down) where the sample is valid."""
    return ops.select(ok > 0.5, k * par, 0.0)


def par_post(par, ok):
    """No change, and the held sample with its validity."""
    return (0, 0, par + 0.0, ok + 0.0)


def bed_echo(on_bed):
    """The input itself."""
    return on_bed + 0.0


KERNEL_FUNCTIONS = (phase_update, par_term, par_post, bed_echo)


class PhaseModule:
    """The integer record properties of an ``update_state`` kernel (see the module)."""
    name = "phase_mod"
    version = "1.0"
    module_id = 96
    _KEYS = ("i64", "meanings")

    def __init__(self, settings):
        self.settings = settings

    @classmethod
    def parse_config(cls, raw):
        unknown = sorted(set(raw) - set(cls._KEYS))
        if unknown:
            raise ValueError(f"unknown keys {unknown}; valid: {', '.join(cls._KEYS)}")
        meanings = raw.get("meanings", ["night", "day"])
        if not isinstance(meanings, (list, tuple)) or len(meanings) != 2:
            raise ValueError(f"meanings {meanings!r}; valid: two names")
        i64 = raw.get("i64", True)
        if not isinstance(i64, bool):
            raise ValueError(f"i64 {i64!r}; valid: true or false")
        return cls({"i64": i64, "meanings": [str(m) for m in meanings]})

    def canonical_config(self):
        return dict(self.settings)

    def properties(self):
        night, day = self.settings["meanings"]
        out = [PropertySpec("dvm_phase", "uint8", initial=0, restart=False,
                            flags=((0, night), (1, day))),
               PropertySpec("i8_val", "int8", initial=0),
               PropertySpec("i32_val", "int32", initial=0)]
        if self.settings["i64"]:
            out.append(PropertySpec("i64_big", "int64", initial=2 ** 53 - 1))
        return tuple(out)

    def required_fields(self):
        return ()

    def resources(self):
        return Resources()

    def backward_policy(self):
        return BackwardPolicy.ALLOW

    def rng_streams(self):
        return {}

    def kernels(self):
        return (KernelSpec("update_state", phase_update, ("t", "g"),
                           ("dvm_phase", "i8_val", "i32_val")),)


class FieldReader:
    """A passive field read by a column term and a post_step kernel (see the module)."""
    name = "field_reader"
    version = "1.0"
    module_id = 97
    _KEYS = ("k",)

    def __init__(self, k):
        self.k = k

    @classmethod
    def parse_config(cls, raw):
        unknown = sorted(set(raw) - set(cls._KEYS))
        if unknown:
            raise ValueError(f"unknown keys {unknown}; valid: {', '.join(cls._KEYS)}")
        return cls(float(raw.get("k", 1e-7)))

    def canonical_config(self):
        return {"k": self.k}

    def properties(self):
        return (PropertySpec("fr_par_post", "float64", initial=0.0),
                PropertySpec("fr_ok_post", "float64", initial=0.0))

    def required_fields(self):
        return (FieldRequirement("light", "par", "passive_step"),)

    def resources(self):
        return Resources(writes=("velocity.vertical", "status.proposal"))

    def backward_policy(self):
        return BackwardPolicy.ALLOW

    def rng_streams(self):
        return {}

    def proposals(self):
        return ((ParticleStatus.ALIVE, StatusReason.NONE),)

    def backward_proposals(self):
        return self.proposals()

    def preflight(self, context):
        return Preflight(n_sub=2, constants={"k": self.k})

    def kernels(self):
        return (KernelSpec("vertical_velocity", par_term, ("const.k", "field.par", "field_ok.par"),
                           ("dw",)),
                KernelSpec("post_step", par_post, ("field.par", "field_ok.par"),
                           ("status", "reason", "fr_par_post", "fr_ok_post")))


class BedProbe:
    """The input ``on_bed`` as a record property (see the module)."""
    name = "bed_probe"
    version = "1.0"
    module_id = 107

    @classmethod
    def parse_config(cls, raw):
        if raw:
            raise ValueError(f"unknown keys {sorted(raw)}; valid: none")
        return cls()

    def canonical_config(self):
        return {}

    def properties(self):
        return (PropertySpec("bp_on_bed", "float64", initial=-1.0),)

    def required_fields(self):
        return ()

    def resources(self):
        return Resources()

    def backward_policy(self):
        return BackwardPolicy.ALLOW

    def rng_streams(self):
        return {}

    def kernels(self):
        return (KernelSpec("update_state", bed_echo, ("on_bed",), ("bp_on_bed",)),)
