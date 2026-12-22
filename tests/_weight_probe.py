"""A physics module whose property starts from the seed file's weight column, for
tests (not collected).

:class:`WeightProbe` (``weight_probe``, id 101) declares the property ``wprobe``
(``float64``, scope ``record``) with ``initial_from="seed_weight"`` and one
``update_state`` kernel on ``ALIVE``::

    wprobe = select(g == at, value or NaN, wprobe * factor)

Settings (all optional): ``initial`` (default 7.0; the start value where the
seed file has no weight column), ``from_seed`` (bool, default true; false: no
``initial_from``), ``factor`` (default 1.0), ``at`` (a global step, default -1:
never), ``value`` (default 0.0), ``nan`` (bool, default false: NaN in place of
``value``), ``probe_preflight`` (bool, default false: the module's preflight
appends ``context.seed_weights()`` to :data:`SEEN`) and ``second`` (bool,
default false: a second property ``wseed`` declares ``initial_from`` and
``wprobe`` does not).

The kernel is in ``KERNEL_FUNCTIONS``.
"""
from __future__ import annotations

from kelp.api import BackwardPolicy, KernelSpec, Preflight, PropertySpec, Resources, ops

#: what each preflight with ``probe_preflight: true`` got from the context
SEEN = []

#: the run constants of the kernel (const.<name>), in the order it reads them
_CONSTANTS = ("at", "value", "factor", "nan", "big")


def update_weight(g, wprobe, at, value, factor, nan, big):
    """``wprobe * factor``, and at the step ``at`` the value ``value`` (or NaN)."""
    x = big * 10.0                       # infinite; the constants themselves are finite
    set_to = ops.select(nan > 0.5, x - x, value)
    return ops.select(g == at, set_to, wprobe * factor)


KERNEL_FUNCTIONS = (update_weight,)


def _number(key, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} {value!r}; valid: a number")
    return float(value)


def _flag(key, value):
    if not isinstance(value, bool):
        raise ValueError(f"{key} {value!r}; valid: true or false")
    return value


class WeightProbe:
    """The seed-weight test module (see the module docstring)."""
    name = "weight_probe"
    version = "1"
    module_id = 101
    _NUMBERS = {"initial": 7.0, "factor": 1.0, "value": 0.0}
    _FLAGS = {"from_seed": True, "nan": False, "probe_preflight": False, "second": False}

    def __init__(self, settings):
        self.settings = settings

    @classmethod
    def parse_config(cls, raw):
        valid = sorted({*cls._NUMBERS, *cls._FLAGS, "at"})
        unknown = sorted(set(raw) - set(valid))
        if unknown:
            raise ValueError(f"unknown keys {unknown}; valid: {', '.join(valid)}")
        s = {key: _number(key, raw.get(key, default)) for key, default in cls._NUMBERS.items()}
        s.update({key: _flag(key, raw.get(key, default)) for key, default in cls._FLAGS.items()})
        at = raw.get("at", -1)
        if isinstance(at, bool) or not isinstance(at, int):
            raise ValueError(f"at {at!r}; valid: an integer")
        s["at"] = at
        return cls(s)

    def canonical_config(self):
        return dict(self.settings)

    def properties(self):
        s = self.settings
        seeded = "seed_weight" if s["from_seed"] and not s["second"] else None
        out = [PropertySpec("wprobe", "float64", initial=s["initial"], initial_from=seeded)]
        if s["second"]:
            out.append(PropertySpec("wseed", "float64", initial=s["initial"],
                                    initial_from="seed_weight"))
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
        inputs = ("g", "wprobe") + tuple(f"const.{c}" for c in _CONSTANTS)
        return (KernelSpec("update_state", update_weight, inputs, ("wprobe",),
                           statuses=("ALIVE",)),)

    def preflight(self, context):
        s = self.settings
        if s["probe_preflight"]:
            SEEN.append(context.seed_weights())
        return Preflight(constants={"at": float(s["at"]), "value": s["value"],
                                    "factor": s["factor"], "nan": 1.0 if s["nan"] else 0.0,
                                    "big": 1e308})
