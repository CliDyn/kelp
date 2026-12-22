"""A conformance module of the ``velocity_add`` hook, for tests (not collected).

:class:`StageProbe` (``stage_probe``, id 90) adds, at every integrator stage,
the physical velocity

    du_phys = const_u + alpha·(f_u − relative·u_base) + age_beta·age
    dv_phys = const_v + alpha·(f_v − relative·v_base)

and returns it as ``du = time_dir·du_phys``, ``dv = time_dir·dv_phys`` (the
convention of the hook: physical inputs, the time reversal done by the
module).  ``f_u``, ``f_v`` are the two components of an optional vector field
of an auxiliary stream (``field.<u_role>``, ``field.<v_role>``; 0 where the
sample is missing), ``u_base``, ``v_base`` the physical ocean velocity of the
stage and ``age`` the stage age.  With ``fail_on_missing`` the kernel also
returns ``fail = 1`` where the field sample is missing.

Settings (all optional): ``const_u``, ``const_v``, ``alpha``, ``age_beta``
(numbers, default 0), ``relative`` (bool, default false), ``fail_on_missing``
(bool, default false; needs a stream), ``stream`` (the stream of the vector
field; default none: no field is read), ``u_role``, ``v_role`` (its east and
north roles, default ``u10``, ``v10``), ``kind`` (``active_stage``, the
default, or ``passive_step``), ``units`` (the units class of the field,
default none) and ``max_interval_s`` (default none).

The kernels are :func:`add_const`, :func:`add_field` and
:func:`add_field_fail` (``KERNEL_FUNCTIONS``).
"""
from __future__ import annotations

from kelp.api import BackwardPolicy, FieldRequirement, KernelSpec, Preflight, Resources, ops

#: the constants every kernel reads (const.<name>), in this order
_CONSTANTS = ("const_u", "const_v", "age_beta")
#: the further constants of the field kernels
_FIELD_CONSTANTS = ("alpha", "relative")


def add_const(time_dir, age, const_u, const_v, age_beta):
    """``du = time_dir·(const_u + age_beta·age)``, ``dv = time_dir·const_v``."""
    return (time_dir * (const_u + age_beta * age), time_dir * const_v)


def _field_term(time_dir, age, u_base, v_base, fu, fv, const_u, const_v, age_beta, alpha,
                relative):
    du = const_u + alpha * (fu - relative * u_base) + age_beta * age
    dv = const_v + alpha * (fv - relative * v_base)
    return (time_dir * du, time_dir * dv)


def add_field(time_dir, age, u_base, v_base, fu, fv, fu_ok, fv_ok, const_u, const_v, age_beta,
              alpha, relative):
    """The term with the vector field (``fu``, ``fv`` are 0 where the sample is missing; the
    flags are read, as every reader of ``field.<v>`` reads them, and not used)."""
    term = _field_term(time_dir, age, u_base, v_base, fu, fv, const_u, const_v, age_beta, alpha,
                       relative)
    return (term[0], term[1])


def add_field_fail(time_dir, age, u_base, v_base, fu, fv, fu_ok, fv_ok, const_u, const_v,
                   age_beta, alpha, relative):
    """:func:`add_field` and ``fail = 1`` where either component is missing."""
    term = _field_term(time_dir, age, u_base, v_base, fu, fv, const_u, const_v, age_beta, alpha,
                       relative)
    ok = (fu_ok > 0.5) & (fv_ok > 0.5)
    return (term[0], term[1], ops.select(ok, 0.0, 1.0))


KERNEL_FUNCTIONS = (add_const, add_field, add_field_fail)

_KINDS = ("active_stage", "passive_step")


def _number(key, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} {value!r}; valid: a number")
    return float(value)


def _flag(key, value):
    if not isinstance(value, bool):
        raise ValueError(f"{key} {value!r}; valid: true or false")
    return value


class StageProbe:
    """The ``velocity_add`` conformance module (see the module docstring)."""
    name = "stage_probe"
    version = "1.0"
    module_id = 90
    _KEYS = ("age_beta", "alpha", "const_u", "const_v", "fail_on_missing", "kind",
             "max_interval_s", "relative", "stream", "u_role", "units", "v_role")

    def __init__(self, settings):
        self.settings = settings

    @classmethod
    def parse_config(cls, raw):
        unknown = sorted(set(raw) - set(cls._KEYS))
        if unknown:
            raise ValueError(f"unknown keys {unknown}; valid: {', '.join(cls._KEYS)}")
        s = {key: _number(key, raw.get(key, 0.0))
             for key in ("age_beta", "alpha", "const_u", "const_v")}
        s["relative"] = _flag("relative", raw.get("relative", False))
        s["fail_on_missing"] = _flag("fail_on_missing", raw.get("fail_on_missing", False))
        stream = raw.get("stream")
        if stream is not None and not isinstance(stream, str):
            raise ValueError(f"stream {stream!r}; valid: a stream name")
        if s["fail_on_missing"] and stream is None:
            raise ValueError("fail_on_missing needs a stream")
        s["stream"] = stream
        s["u_role"] = str(raw.get("u_role", "u10"))
        s["v_role"] = str(raw.get("v_role", "v10"))
        kind = raw.get("kind", "active_stage")
        if kind not in _KINDS:
            raise ValueError(f"kind {kind!r}; valid: {', '.join(_KINDS)}")
        s["kind"] = kind
        units = raw.get("units")
        if units is not None and not isinstance(units, str):
            raise ValueError(f"units {units!r}; valid: a units class")
        s["units"] = units
        limit = raw.get("max_interval_s")
        s["max_interval_s"] = None if limit is None else _number("max_interval_s", limit)
        return cls(s)

    def canonical_config(self):
        return dict(self.settings)

    def properties(self):
        return ()

    def required_fields(self):
        s = self.settings
        if s["stream"] is None:
            return ()
        return (FieldRequirement(s["stream"], s["u_role"], s["kind"], north=s["v_role"],
                                 units=s["units"], max_interval_s=s["max_interval_s"]),)

    def resources(self):
        return Resources(writes=("velocity.add",))

    def backward_policy(self):
        return BackwardPolicy.ALLOW

    def rng_streams(self):
        return {}

    def kernels(self):
        s = self.settings
        consts = tuple(f"const.{c}" for c in _CONSTANTS)
        if s["stream"] is None:
            return (KernelSpec("velocity_add", add_const, ("time_dir", "age") + consts,
                               ("du", "dv")),)
        u, v = s["u_role"], s["v_role"]
        inputs = (("time_dir", "age", "u_base", "v_base", f"field.{u}", f"field.{v}",
                   f"field_ok.{u}", f"field_ok.{v}") + consts
                  + tuple(f"const.{c}" for c in _FIELD_CONSTANTS))
        if s["fail_on_missing"]:
            return (KernelSpec("velocity_add", add_field_fail, inputs, ("du", "dv", "fail")),)
        return (KernelSpec("velocity_add", add_field, inputs, ("du", "dv")),)

    def preflight(self, context):
        s = self.settings
        constants = {c: float(s[c]) for c in _CONSTANTS + ("alpha",)}
        constants["relative"] = 1.0 if s["relative"] else 0.0
        return Preflight(constants=constants)
