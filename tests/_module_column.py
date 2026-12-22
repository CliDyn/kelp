"""Physics modules for tests of the two driven hooks and the vertical column step.

:class:`Sinker` gives each particle its own vertical speed (``w_col``) at
release and moves it with that speed, positive down, in the column step;
its outcomes at the sea surface and the bed, its sub-step guards and its
``n_sub`` come from its settings.  :class:`ColumnEcho` copies every input of
the ``init_particles`` hook into a property of its own and adds a term that
combines every input of the ``vertical_velocity`` hook, so each input is
pinned by value.  The kernels are in ``tests._physics_column``.
"""
from __future__ import annotations

from kelp.api import (BackwardPolicy, Boundaries, KernelSpec, Outcome, Preflight, PropertySpec,
                      Resources, SubstepGuard)
from tests import _physics_column as phys

_OUTCOMES = tuple(m.name.lower() for m in Outcome)


def _number(key, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} {value!r}; valid: a number")
    return float(value)


class Sinker:
    """A particle sinks (``w > 0``) or rises (``w < 0``) with its own speed ``w_col``.

    Settings: ``w`` (m/s, positive down; default 1e-3), ``surface`` and
    ``bottom`` (the lower-case name of an ``Outcome``, default
    ``clamp_alive``), ``guard_set`` and ``guard_warn`` (the ``dt_sub_max`` of
    a sub-step guard with action ``set`` or ``warn``, s, or null), ``n_sub``
    (the module's own sub-step count, kept as given; default 1),
    ``seed_column`` (``k``: ``w_col`` from column ``k`` of the seed file, or
    null) and ``draw`` (``w_col = w`` times a uniform draw of the stream
    ``init_draw``; default false).  ``seed_column`` and ``draw`` exclude each
    other; without either ``w_col = w``.
    """
    name = "sinker"
    version = "1.0"
    module_id = 45
    _KEYS = ("bottom", "draw", "guard_set", "guard_warn", "n_sub", "seed_column", "surface", "w")

    def __init__(self, w, surface, bottom, guard_set, guard_warn, n_sub, seed_column, draw):
        self.w, self.surface, self.bottom = w, surface, bottom
        self.guard_set, self.guard_warn, self.n_sub = guard_set, guard_warn, n_sub
        self.seed_column, self.draw = seed_column, draw

    @classmethod
    def parse_config(cls, raw):
        unknown = sorted(set(raw) - set(cls._KEYS))
        if unknown:
            raise ValueError(f"unknown keys {unknown}; valid: {', '.join(cls._KEYS)}")
        surface = raw.get("surface", "clamp_alive")
        bottom = raw.get("bottom", "clamp_alive")
        for key, value in (("surface", surface), ("bottom", bottom)):
            if value not in _OUTCOMES:
                raise ValueError(f"{key} {value!r}; valid: {', '.join(_OUTCOMES)}")
        guards = {}
        for key in ("guard_set", "guard_warn"):
            value = raw.get(key)
            guards[key] = None if value is None else _number(key, value)
        seed_column = raw.get("seed_column")
        if seed_column is not None and (isinstance(seed_column, bool)
                                        or not isinstance(seed_column, int)):
            raise ValueError(f"seed_column {seed_column!r}; valid: an int or null")
        draw = raw.get("draw", False)
        if not isinstance(draw, bool):
            raise ValueError(f"draw {draw!r}; valid: true or false")
        if seed_column is not None and draw:
            raise ValueError("seed_column and draw exclude each other; valid: one of them")
        return cls(_number("w", raw.get("w", 1e-3)), surface, bottom, guards["guard_set"],
                   guards["guard_warn"], raw.get("n_sub", 1), seed_column, draw)

    def canonical_config(self):
        return {"bottom": self.bottom, "draw": self.draw, "guard_set": self.guard_set,
                "guard_warn": self.guard_warn, "n_sub": self.n_sub, "seed_column": self.seed_column,
                "surface": self.surface, "w": self.w}

    def properties(self):
        return (PropertySpec("w_col", "float64", initial=0.0, units="m s-1", to_write=False),)

    def required_fields(self):
        return ()

    def resources(self):
        writes = ["velocity.vertical"]
        if self.surface != "clamp_alive":
            writes.append("boundary.surface")
        if self.bottom != "clamp_alive":
            writes.append("boundary.bottom")
        return Resources(writes=writes)

    def backward_policy(self):
        return BackwardPolicy.ALLOW

    def rng_streams(self):
        return {"init_draw": 0} if self.draw else {}

    def kernels(self):
        if self.seed_column is not None:
            init = KernelSpec("init_particles", phys.init_w_column,
                              (f"seed_column_{self.seed_column}",), ("w_col",))
        elif self.draw:
            init = KernelSpec("init_particles", phys.init_w_draw,
                              ("const.w", "seed", "real_id", "pid", "release_g", "module_id"),
                              ("w_col",))
        else:
            init = KernelSpec("init_particles", phys.init_w, ("const.w",), ("w_col",))
        return (init, KernelSpec("vertical_velocity", phys.w_term, ("w_col", "time_dir"), ("dw",)))

    def boundaries(self):
        return Boundaries(surface=Outcome[self.surface.upper()], bottom=Outcome[self.bottom.upper()])

    def preflight(self, context):
        guards = []
        if self.guard_set is not None:
            guards.append(SubstepGuard("sinker_set", self.guard_set, "set"))
        if self.guard_warn is not None:
            guards.append(SubstepGuard("sinker_warn", self.guard_warn, "warn"))
        return Preflight(n_sub=self.n_sub, substep_guards=tuple(guards), constants={"w": self.w})

    def attributes(self, preflight, run):
        return {"sinker_n_sub": run.n_sub, "sinker_w": self.w}


#: the init inputs ColumnEcho copies, each into the property ``echo_<input>``
ECHO_FLOAT_INPUTS = ("t", "age", "dt", "time_dir", "z", "lon", "lat")
ECHO_UINT_INPUTS = ("pid", "release_g", "g", "seed", "real_id", "module_id")
#: the inputs of the vertical velocity hook and their coefficients (``const.c_<input>``), distinct
#: and small, so the term stays far below a column's depth per step
ECHO_TERM_COEFFICIENTS = (("t", 1.0e-12), ("age", 2.0e-11), ("dt", 3.0e-9), ("time_dir", 4.0e-6),
                          ("lon", 5.0e-8), ("lat", 6.0e-8), ("z_refl", 7.0e-8), ("dt_sub", 8.0e-9),
                          ("sub_step", 9.0e-7), ("z_top", 1.1e-7), ("z_bot", 1.3e-8))


class ColumnEcho:
    """Copies every ``init_particles`` input into a property and adds a term of every
    ``vertical_velocity`` input.

    Settings: ``seed_column`` (``k`` of the seed column copied into
    ``echo_seed_column``, or null for none; default 7), ``value`` (the run
    constant copied into ``echo_const``; default 0.25) and ``scale`` (a factor
    on every coefficient of the term; default 1.0).
    """
    name = "echo_column"
    version = "1.0"
    module_id = 46
    _KEYS = ("scale", "seed_column", "value")

    def __init__(self, seed_column, value, scale):
        self.seed_column, self.value, self.scale = seed_column, value, scale

    @classmethod
    def parse_config(cls, raw):
        unknown = sorted(set(raw) - set(cls._KEYS))
        if unknown:
            raise ValueError(f"unknown keys {unknown}; valid: {', '.join(cls._KEYS)}")
        seed_column = raw.get("seed_column", 7)
        if seed_column is not None and (isinstance(seed_column, bool)
                                        or not isinstance(seed_column, int)):
            raise ValueError(f"seed_column {seed_column!r}; valid: an int or null")
        return cls(seed_column, _number("value", raw.get("value", 0.25)),
                   _number("scale", raw.get("scale", 1.0)))

    def canonical_config(self):
        return {"scale": self.scale, "seed_column": self.seed_column, "value": self.value}

    def _echoed(self):
        names = ECHO_FLOAT_INPUTS + ECHO_UINT_INPUTS
        return names + (("seed_column",) if self.seed_column is not None else ()) + ("const",)

    def properties(self):
        return tuple(PropertySpec(f"echo_{n}", "float64", initial=0.0, to_write=False)
                     for n in self._echoed())

    def required_fields(self):
        return ()

    def resources(self):
        return Resources(writes=("velocity.vertical",))

    def backward_policy(self):
        return BackwardPolicy.ALLOW

    def rng_streams(self):
        return {}

    def kernels(self):
        out = [KernelSpec("init_particles", phys.echo_float, (n,), (f"echo_{n}",))
               for n in ECHO_FLOAT_INPUTS]
        out += [KernelSpec("init_particles", phys.echo_uint, (n,), (f"echo_{n}",))
                for n in ECHO_UINT_INPUTS]
        if self.seed_column is not None:
            out.append(KernelSpec("init_particles", phys.echo_float,
                                  (f"seed_column_{self.seed_column}",), ("echo_seed_column",)))
        out.append(KernelSpec("init_particles", phys.echo_float, ("const.value",), ("echo_const",)))
        names = tuple(n for n, _ in ECHO_TERM_COEFFICIENTS)
        out.append(KernelSpec("vertical_velocity", phys.echo_term,
                              names + tuple(f"const.c_{n}" for n in names), ("dw",)))
        return tuple(out)

    def preflight(self, context):
        constants = {"value": self.value}
        constants.update({f"c_{n}": c * self.scale for n, c in ECHO_TERM_COEFFICIENTS})
        return Preflight(constants=constants)
