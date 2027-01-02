"""Tidal currents from an atlas, added to the current of a model that has no tides.

An atlas gives the amplitude and the phase of the tidal current of each constituent.  At every
integrator stage the module adds their sum at the place and the time of the stage to the velocity of
the water through the ``velocity_add`` hook::

    u_tide(x, t) = sum_k Re[Z_k(x) F_k(t)]

(:mod:`kelp.numerics.tides` has the arguments and the nodal corrections, after Schureman 1958).

Configuration (``modules.tides``)::

    atlas: fes2014                # fes2014 | tpxo9_atlas | tpxo10
    path: path/to/the/atlas       # the folder of the atlas; the files are the user's
    constituents: [m2, s2, k1, o1]   # default: all constituents of the folder
    on_missing: zero              # zero | nearest, where the atlas has no value

The model must not have had tides of its own: with them the tide would count twice.  KELP cannot see that.

The tide of an atlas is the mean over the depth, and every particle gets it, whatever its depth.  Water
that moves with it over a sloping bed keeps its share of the depth: in a 3-D run on z-levels the module gives
the matching vertical speed (:func:`keep_share`), so that a particle does not run into the slope.  On sigma
layers the steps of the run keep that share themselves.

Where the atlas has no value (land in the atlas, sea in the model) the tide is 0, or with ``on_missing: nearest``
that of the nearest point of the atlas with a value.  Such steps are counted in ``tides_missing_steps`` either way.
Below an ice shelf a particle keeps its share of the water between the ice and the bed.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from kelp.api import (BackwardPolicy, FieldRequirement, KernelSpec, PropertySpec, Resources, ids,
                      ops)

__all__ = ["KERNEL_FUNCTIONS", "KEYS", "MODULE_ID", "Tides"]

MODULE_ID = ids.BUILTIN_MODULE_IDS["tides"]
#: the keys of ``modules.tides``
KEYS = ("atlas", "path", "constituents", "on_missing")
#: where the atlas has no value: no tide, or that of its nearest point with one
ON_MISSING = ("zero", "nearest")
#: ParticleStatus.SURFACED and StatusReason.FROZEN_IN: a particle that moves with the ice
SURFACED = 6
FROZEN_IN = 11
_PROPERTY = "tides_missing_steps"
#: what the numbers of a run stand for (a global attribute of its output)
CAVEAT = ("the tidal current of the atlas is added to the current of the model, which must not contain "
          "tides; one current for the whole depth, no change of the sea level, no tidal mixing")


# --- the kernels ---------------------------------------------------------------------------

def add_tide(time_dir, u_tide, v_tide, u_ok, v_ok):
    """``time_dir`` times the tidal current; 0 where the atlas has no value."""
    ok = (u_ok != 0) & (v_ok != 0)
    return (time_dir * ops.select(ok, u_tide, 0.0), time_dir * ops.select(ok, v_tide, 0.0))


def keep_share(z_refl, dt_sub, time_dir, rate, sink, rate_ok, sink_ok):
    """The vertical speed (m/s, positive down) with which a particle keeps its share of the
    water: ``dz/dt = sink + rate z``.  ``rate``: the change per second of ``ln H``, ``H`` the water from the ice or
    the surface to the bed, along the way of the tide; ``sink``: the part of the base of the ice, 0 in the
    open sea.  The equation is solved exactly over a part of the step, so any number of parts gives the
    same end."""
    ok = (rate_ok != 0) & (sink_ok != 0)
    x = ops.select(ok, time_dir * rate * dt_sub, 0.0)
    grown = ops.exp(x)
    small = ops.abs(x) < 1e-9
    mean = ops.select(small, 1.0, (grown - 1.0) / ops.select(small, 1.0, x))
    return z_refl * (grown - 1.0) / dt_sub + ops.select(ok, time_dir * sink * mean, 0.0)


def count_missing(tides_missing_steps, status, reason, ok):
    """One more where the atlas has no value at the start of the step; a particle that is frozen in
    moves with the ice and is not counted."""
    f_frozen = (status == SURFACED) & (reason == FROZEN_IN)
    return tides_missing_steps + ops.select((ok != 0) | f_frozen, 0.0, 1.0)


#: every function a KernelSpec of this module may hold
KERNEL_FUNCTIONS = (add_tide, keep_share, count_missing)


# --- the settings --------------------------------------------------------------------------

def _text(raw: Mapping[str, Any], key: str, valid: str) -> str:
    value = raw.get(key)
    if value is None:
        raise ValueError(f"{key} is required; valid: {valid}")
    if not isinstance(value, str) or not value:
        raise ValueError(f"{key}: {value!r}; valid: {valid}")
    return value


def _constituents(value: Any) -> Tuple[str, ...]:
    valid = "valid: a list of names, e.g. [m2, s2, k1, o1]"
    if not (isinstance(value, (list, tuple)) and value
            and all(isinstance(c, str) and c for c in value)):
        raise ValueError(f"constituents: {value!r}; {valid}")
    names = tuple(c.lower() for c in value)
    for c in names:
        if names.count(c) > 1:
            raise ValueError(f"constituents: {c!r} is given twice; {valid}")
    return names


class Tides:
    """The tidal current of an atlas (the module docstring has the settings)."""
    name = "tides"
    version = "1"
    module_id = MODULE_ID
    #: the keys whose value is a path (relative to the folder of the configuration file)
    PATH_KEYS = ("path",)

    def __init__(self, atlas: str, path: str, constituents: Optional[Sequence[str]],
                 on_missing: str = "zero", deep: Optional[bool] = None) -> None:
        self.atlas = atlas
        self.path = path
        #: None: all constituents of the folder
        self.constituents = None if constituents is None else tuple(constituents)
        self.on_missing = on_missing
        #: a 3-D run on z-levels, where the module gives a vertical speed; elsewhere the steps themselves keep a
        #: particle in its layer.  Set by for_run, None before it
        self.deep = deep

    @classmethod
    def parse_config(cls, raw: Mapping[str, Any]) -> "Tides":
        """The configured module; refuses (ValueError) naming the key and the valid values.  The names
        of the atlas and of the constituents are checked where the run resolves its modules."""
        unknown = sorted(str(k) for k in raw if k not in KEYS)
        if unknown:
            raise ValueError(f"unknown key{'s' if len(unknown) > 1 else ''} {', '.join(unknown)}; "
                             f"valid: {', '.join(KEYS)}")
        given, missing = raw.get("constituents"), raw.get("on_missing", "zero")
        if missing not in ON_MISSING:
            raise ValueError(f"on_missing: {missing!r}; valid: {', '.join(ON_MISSING)}")
        return cls(_text(raw, "atlas", "the name of an atlas, e.g. fes2014"),
                   _text(raw, "path", "the folder of the atlas"),
                   None if given is None else _constituents(given), missing)

    def canonical_config(self) -> Dict[str, Any]:
        """The settings without the folder: a run may go on with the same files in another place."""
        return {"atlas": self.atlas,
                "constituents": "all" if self.constituents is None else list(self.constituents),
                "on_missing": self.on_missing}

    def for_run(self, shape) -> "Tides":
        """A copy for the shape of the run."""
        return type(self)(self.atlas, self.path, self.constituents, self.on_missing, shape.vertical == "z_level")

    def harmonics(self) -> Tuple[str, str, Optional[Tuple[str, ...]], str]:
        """The atlas, its folder and the constituents (None: all of the folder) and what holds where the atlas
        has no value."""
        return self.atlas, self.path, self.constituents, self.on_missing

    # --- the declaration -----------------------------------------------------------------------

    def properties(self):
        return (PropertySpec(_PROPERTY, "int32", initial=0, scope="trajectory", to_write=True,
                             units="1", long_name="steps without a value of the tidal atlas (tide "
                             + ("set to zero)" if self.on_missing == "zero" else "of its nearest point with one)")),)

    def required_fields(self):
        wanted = (FieldRequirement("harmonic constants", "u_tide", "active_stage", north="v_tide", units="m s-1"),
                  FieldRequirement("harmonic constants", "tide_own", "passive_step"))
        if self.deep:
            wanted += tuple(FieldRequirement("harmonic constants", role, "passive_step")
                            for role in ("tide_stretch", "tide_sink"))
        return wanted

    def resources(self) -> Resources:
        return Resources(writes=("velocity.add",) + (("velocity.vertical",) if self.deep else ()))

    def backward_policy(self) -> BackwardPolicy:
        """ALLOW: the tide depends on the instant alone and turns with ``time_dir``."""
        return BackwardPolicy.ALLOW

    def rng_streams(self) -> Dict[str, int]:
        return {}

    def kernels(self):
        add = KernelSpec("velocity_add", add_tide,
                         ("time_dir", "field.u_tide", "field.v_tide", "field_ok.u_tide",
                          "field_ok.v_tide"), ("du", "dv"))
        count = KernelSpec("update_state", count_missing,
                           (_PROPERTY, "status", "reason", "field_ok.tide_own"), (_PROPERTY,),
                           statuses=("ALIVE", "SURFACED"))
        if not self.deep:
            return (add, count)
        return (add, count, KernelSpec("vertical_velocity", keep_share,
                                       ("z_refl", "dt_sub", "time_dir", "field.tide_stretch",
                                        "field.tide_sink", "field_ok.tide_stretch",
                                        "field_ok.tide_sink"), ("dw",)))

    def attributes(self, preflight, run) -> Dict[str, Any]:
        """The global attributes of the trajectory store; the constituents and the reference of the atlas
        come from its source."""
        return {"tides_atlas": self.atlas, "tides_on_missing": self.on_missing, "tides_velocity_caveat": CAVEAT}
