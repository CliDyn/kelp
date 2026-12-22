"""Data types a physics module declares itself with.

These are plain data: the hook vocabulary, the roles of a field a module
reads, the description of a kernel, the backward-tracking policy and the
resources a module writes and reads.  No code of this module checks them
against a run; the module registry (``kelp.engine.registry``) does.

This module imports only the standard library.
"""
from __future__ import annotations

import enum
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, FrozenSet, Mapping, Optional, Tuple

__all__ = ["FIELD_ROLES", "HOOK_INPUTS", "KNOWN_HOOKS", "BackwardPolicy", "FieldRequirement",
           "KernelSpec", "Resources"]

#: every hook a module kernel may name; this version of KELP drives the hooks of HOOK_INPUTS
KNOWN_HOOKS = ("init_particles", "update_state", "velocity_add", "velocity_lock",
               "base_velocity", "vertical_velocity", "post_step", "post_resolve")
#: fixed input names of each driven hook; besides them: "<property>" (a float64 property of the run),
#: "const.<identifier>" (a run constant from the module's Preflight.constants) and, for init_particles only,
#: "seed_column_<k>" (k >= 7, 1-based column of the seed file).  post_step: "z_top", "z_bot" bound
#: the end-of-step column; "status0", "reason0" are a particle's status and reason at the step start
#: (after release and expiry), "status", "reason" those after the step and the beaching hook.
#: vertical_velocity: "lon_geo", "lat_geo" are the geographic position at the end of the step (the
#: position un-rotated from the frame of mesh.rotation; a kernel that reads them declares
#: KernelSpec(..., needs_geo_pos=True)); "n_j2000" is the solar time argument of the sub-step, the
#: days since 2000-01-01 12:00 UT (JD(UT) - 2451545.0) on the calendar of the forcing time axis
HOOK_INPUTS: Mapping[str, Tuple[str, ...]] = MappingProxyType({
    "init_particles": ("t", "age", "dt", "time_dir", "z", "lon", "lat", "pid", "release_g", "g",
                       "seed", "real_id", "module_id"),
    "vertical_velocity": ("t", "age", "dt", "time_dir", "lon", "lat", "z_refl", "dt_sub", "sub_step",
                          "z_top", "z_bot", "lon_geo", "lat_geo", "n_j2000"),
    "post_step": ("t", "age", "dt", "time_dir", "z", "lon", "lat", "pid", "release_g", "g", "seed",
                  "real_id", "module_id", "z_top", "z_bot", "status0", "reason0", "status",
                  "reason"),
})
#: the roles of a field a module reads: at every integrator stage, or once per step
FIELD_ROLES = ("active_stage", "passive_step")


@dataclass(frozen=True)
class FieldRequirement:
    """A field a module reads (data only).

    Attributes
    ----------
    stream : str
        The input stream the field comes from.
    var : str
        The variable name in that stream.
    role : str
        One of :data:`FIELD_ROLES`.
    evaluator : str or None
        The name of the evaluator that samples the field, if not the default.
    """
    stream: str
    var: str
    role: str
    evaluator: Optional[str] = None


@dataclass(frozen=True)
class KernelSpec:
    """A kernel of a module attached to one hook (data only; the module
    registry checks it against :data:`HOOK_INPUTS`).

    Attributes
    ----------
    hook : str
        One of :data:`KNOWN_HOOKS`.
    function : callable
        The kernel.
    inputs, outputs : tuple of str
        The names the kernel reads and writes.
    needs_geo_pos : bool
        The kernel reads the geographic position ``lon_geo``, ``lat_geo``
        (``vertical_velocity`` kernels only in this version of KELP); the
        registry refuses either input without it, and the flag on a kernel
        that reads neither.
    """
    hook: str
    function: Callable[..., Any]
    inputs: Tuple[str, ...] = ()
    outputs: Tuple[str, ...] = ()
    needs_geo_pos: bool = False


class BackwardPolicy(enum.Enum):
    """What a module does in a backward run (``mode.time_dir < 0``).

    ``ALLOW``: the module runs backward as forward; ``FREEZE_STATE``: the
    module's state is kept unchanged; ``REFUSE``: a backward run with the
    module is refused before any output.
    """
    ALLOW = "allow"
    FREEZE_STATE = "freeze_state"
    REFUSE = "refuse"


def _frozen_names(field: str, value) -> FrozenSet[str]:
    if isinstance(value, (str, bytes)):
        raise TypeError(f"Resources.{field}: give an iterable of resource names, "
                        f"not a {type(value).__name__} ({value!r})")
    items = frozenset(value)
    for item in items:
        if not isinstance(item, str):
            raise TypeError(f"Resources.{field}: {item!r} is a {type(item).__name__}, "
                            "not a resource name (str)")
    return items


@dataclass(frozen=True)
class Resources:
    """The resources a module writes and reads.

    Any iterable of names is stored as a ``frozenset``; a ``str`` or
    ``bytes`` (which would become a set of its characters or an empty set)
    and an item that is not a ``str`` are refused (``TypeError``).
    """
    writes: FrozenSet[str] = frozenset()
    reads: FrozenSet[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "writes", _frozen_names("writes", self.writes))
        object.__setattr__(self, "reads", _frozen_names("reads", self.reads))
