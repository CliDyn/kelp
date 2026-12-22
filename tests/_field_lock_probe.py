"""A test physics module of the velocity lock of kind ``field``, for tests (not collected).

:class:`FieldLockProbe` (``field_lock_probe``, id 172) declares a ``masked_uv`` field
requirement on the auxiliary stream ``stream`` of its settings (concentration ``conc_var``,
floor ``floor``) and one ``velocity_lock`` kernel, chosen by the setting ``mode``:

- ``ramp`` (the default): ``alpha = clip((lock_conc - 0.3)/0.5, 0, 1)`` where the concentration
  and the lock velocity exist, else 0;
- ``conc``: the same ramp without a look at ``lock_uv_ok`` (the core sets ``alpha = 0`` there);
- ``scaled``: the ramp times the property ``fl_gain`` (initial value ``gain``);
- ``const``: ``alpha = const.a`` (the setting ``a``, which may be outside ``[0, 1]``);
- ``nan``: ``alpha`` is NaN;
- ``late``: ``const.a`` from step 2 on, else 0;
- ``one``: ``const.a`` for the particle ``pid = only``, else 0.25;
- ``stage2``: ``const.a`` at stage 2 of a step (0-based), else 0;
- ``kh``: the ramp and an output ``kh_scale`` (refused at resolution);
- ``state``: a kernel of kind ``state`` reading ``lock_conc`` (refused at resolution);
- ``none``: no lock kernel, no field and no write of ``velocity.lock``.

``statuses`` (default ``["SURFACED"]``) are the kernel's statuses.  ``initial`` gives the
initial state: ``slick`` (the default, ``(SURFACED, SURFACE_HIT)`` for every particle),
``column`` (that pair where seed column 7 is above 0.5, else ``(ALIVE, NONE)``) or ``none``.
"""
from __future__ import annotations

from kelp.api import (BackwardPolicy, FieldRequirement, KernelSpec, ParticleStatus, Preflight,
                      PropertySpec, Resources, StatusReason, ops)

MODULE_ID = 172
SLICK = (int(ParticleStatus.SURFACED), int(StatusReason.SURFACE_HIT))


def field_ramp(lock_conc, lock_conc_ok, lock_uv_ok):
    """The ramp from 0.3 to 0.8 where both samples exist, else 0."""
    k = ops.clip((lock_conc - 0.3) / 0.5, 0.0, 1.0)
    return ops.select((lock_conc_ok != 0) & (lock_uv_ok != 0), k, 0.0)


def field_conc(lock_conc, lock_conc_ok):
    """The ramp where the concentration exists, whatever the lock velocity."""
    return ops.select(lock_conc_ok != 0, ops.clip((lock_conc - 0.3) / 0.5, 0.0, 1.0), 0.0)


def field_scaled(lock_conc, lock_conc_ok, lock_uv_ok, fl_gain):
    """:func:`field_ramp` times the property ``fl_gain``."""
    k = ops.clip((lock_conc - 0.3) / 0.5, 0.0, 1.0)
    return ops.select((lock_conc_ok != 0) & (lock_uv_ok != 0), k * fl_gain, 0.0)


def field_const(a):
    """``const.a``."""
    return a


def field_nan(lock_conc):
    """NaN (an infinity minus itself)."""
    big = (1.0 + lock_conc) * 1e308 * 1e308
    return big - big


def field_late(g, a):
    """``const.a`` from step 2 on, else 0."""
    return ops.select(g >= 2, a, 0.0)


def field_one(pid, a, only):
    """``const.a`` for the particle ``only``, else 0.25."""
    return ops.select(pid == only, a, 0.25)


def field_stage2(stage, a):
    """``const.a`` at stage 2, else 0."""
    return ops.select(stage == 2, a, 0.0)


def field_kh(lock_conc):
    """``(alpha, kh_scale)``."""
    return (ops.clip(lock_conc, 0.0, 1.0), 1.0)


def field_all(t, g, dt, time_dir, status, reason, pid, release_g, real_id, module_id, stage,
              c_stage, lon, lat, z, lock_conc, lock_conc_ok, lock_uv_ok, code):
    """1 where the input number ``const.code`` (0 to 17, the order of the arguments) has the
    value the driver test gives it, else 0."""
    hit = ops.select(code == 0, ops.select(t == 5400.0, 1.0, 0.0), 0.0)
    hit = ops.select(code == 1, ops.select(g == 7, 1.0, 0.0), hit)
    hit = ops.select(code == 2, ops.select(dt == 3600.0, 1.0, 0.0), hit)
    hit = ops.select(code == 3, ops.select(time_dir == -1.0, 1.0, 0.0), hit)
    hit = ops.select(code == 4, ops.select(status == 6, 1.0, 0.0), hit)
    hit = ops.select(code == 5, ops.select(reason == 3, 1.0, 0.0), hit)
    hit = ops.select(code == 6, ops.select(pid == 1002, 1.0, 0.0), hit)
    hit = ops.select(code == 7, ops.select(release_g == 4, 1.0, 0.0), hit)
    hit = ops.select(code == 8, ops.select(real_id == 9, 1.0, 0.0), hit)
    hit = ops.select(code == 9, ops.select(module_id == 172, 1.0, 0.0), hit)
    hit = ops.select(code == 10, ops.select(stage == 2, 1.0, 0.0), hit)
    hit = ops.select(code == 11, ops.select(c_stage == 0.5, 1.0, 0.0), hit)
    hit = ops.select(code == 12, ops.select(lon == 11.0, 1.0, 0.0), hit)
    hit = ops.select(code == 13, ops.select(lat == 12.0, 1.0, 0.0), hit)
    hit = ops.select(code == 14, ops.select(z == 13.0, 1.0, 0.0), hit)
    hit = ops.select(code == 15, ops.select(lock_conc == 0.75, 1.0, 0.0), hit)
    hit = ops.select(code == 16, ops.select(lock_conc_ok == 1, 1.0, 0.0), hit)
    return ops.select(code == 17, ops.select(lock_uv_ok == 1, 1.0, 0.0), hit)


def state_conc(lock_conc):
    """A state lock that reads a stage input."""
    return lock_conc


def init_slick(g):
    """``(SURFACED, SURFACE_HIT)``."""
    return (6, 3)


def init_column(c):
    """``(SURFACED, SURFACE_HIT)`` where ``c > 0.5``, else ``(ALIVE, NONE)``."""
    slick = c > 0.5
    return (ops.select(slick, 6.0, 1.0), ops.select(slick, 3.0, 0.0))


KERNEL_FUNCTIONS = (field_ramp, field_conc, field_scaled, field_const, field_nan, field_late,
                    field_one, field_stage2, field_kh, field_all, state_conc, init_slick,
                    init_column)

#: mode -> (kernel, inputs)
MODES = {"ramp": (field_ramp, ("lock_conc", "lock_conc_ok", "lock_uv_ok")),
         "conc": (field_conc, ("lock_conc", "lock_conc_ok")),
         "scaled": (field_scaled, ("lock_conc", "lock_conc_ok", "lock_uv_ok", "fl_gain")),
         "const": (field_const, ("const.a",)),
         "nan": (field_nan, ("lock_conc",)),
         "late": (field_late, ("g", "const.a")),
         "one": (field_one, ("pid", "const.a", "const.only")),
         "stage2": (field_stage2, ("stage", "const.a")),
         "kh": (field_kh, ("lock_conc",)),
         "state": (state_conc, ("lock_conc",))}


def lock_spec(mode, statuses=("SURFACED",)):
    """The ``KernelSpec`` of ``mode``."""
    fn, inputs = MODES[mode]
    if mode == "state":
        return KernelSpec("velocity_lock", fn, inputs, ("alpha",), vel_lock_kind="state")
    outputs = ("alpha", "kh_scale") if mode == "kh" else ("alpha",)
    return KernelSpec("velocity_lock", fn, inputs, outputs, vel_lock_kind="field",
                      statuses=tuple(statuses))


class FieldLockProbe:
    """Settings: ``stream`` (``"ice"``), ``conc_var`` (``"a_ice"``), ``floor`` (0.01), ``mode``
    (``"ramp"``), ``a`` (0.0), ``only`` (0), ``gain`` (1.0), ``statuses`` (``["SURFACED"]``),
    ``initial`` (``"slick"``)."""
    name = "field_lock_probe"
    version = "1.0"
    module_id = MODULE_ID
    _KEYS = ("stream", "conc_var", "floor", "mode", "a", "only", "gain", "statuses", "initial")

    def __init__(self, raw):
        self.raw = dict(raw)
        self.stream = raw.get("stream", "ice")
        self.conc_var = raw.get("conc_var", "a_ice")
        self.floor = float(raw.get("floor", 0.01))
        self.mode = raw.get("mode", "ramp")
        self.a = float(raw.get("a", 0.0))
        self.only = int(raw.get("only", 0))
        self.gain = float(raw.get("gain", 1.0))
        self.statuses = tuple(raw.get("statuses", ("SURFACED",)))
        self.initial = raw.get("initial", "slick")

    @classmethod
    def parse_config(cls, raw):
        unknown = sorted(set(raw) - set(cls._KEYS))
        if unknown:
            raise ValueError(f"unknown keys {unknown}; valid: {', '.join(cls._KEYS)}")
        if raw.get("mode", "ramp") not in (*MODES, "none"):
            raise ValueError(f"mode {raw.get('mode')!r}; valid: {', '.join(MODES)}, none")
        if raw.get("initial", "slick") not in ("slick", "column", "none"):
            raise ValueError(f"initial {raw.get('initial')!r}; valid: slick, column, none")
        return cls(raw)

    def canonical_config(self):
        return dict(self.raw)

    def properties(self):
        if self.mode != "scaled":
            return ()
        return (PropertySpec("fl_gain", "float64", initial=self.gain),)

    def required_fields(self):
        if self.mode == "none":
            return ()
        return (FieldRequirement(self.stream, self.conc_var, "active_stage",
                                 evaluator="masked_uv", params={"floor": self.floor}),)

    def resources(self):
        writes = [] if self.mode == "none" else ["velocity.lock"]
        if self.mode == "kh":
            writes.append("diffusion.kh_scale")
        if self.initial != "none":
            writes.append("status.initial")
        return Resources(writes=tuple(writes))

    def backward_policy(self):
        return BackwardPolicy.ALLOW

    def rng_streams(self):
        return {}

    def initial_pairs(self):
        return {"slick": (SLICK,), "column": ((int(ParticleStatus.ALIVE), 0), SLICK),
                "none": ()}[self.initial]

    def preflight(self, context):
        if self.mode not in ("const", "late", "one", "stage2"):
            return Preflight()
        constants = {"a": self.a}
        if self.mode == "one":
            constants["only"] = float(self.only)
        return Preflight(constants=constants)

    def kernels(self):
        out = []
        if self.mode != "none":
            out.append(lock_spec(self.mode, self.statuses))
        if self.initial == "slick":
            out.append(KernelSpec("init_particles", init_slick, ("g",), ("status", "reason")))
        elif self.initial == "column":
            out.append(KernelSpec("init_particles", init_column, ("seed_column_7",),
                                  ("status", "reason")))
        return tuple(out)
