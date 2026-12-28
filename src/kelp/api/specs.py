"""Data types a physics module declares itself with.

These are plain data: the hook vocabulary, the roles of a field a module
reads, the description of a kernel, the backward-tracking policy and the
resources a module writes and reads.  No code of this module checks them
against a run; the module registry (``kelp.engine.registry``) does.

This module imports only the standard library.
"""
from __future__ import annotations

import enum
import math
import numbers
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Callable, FrozenSet, Mapping, Optional, Tuple

__all__ = ["FIELD_ROLES", "HOOK_INPUTS", "KNOWN_HOOKS", "BackwardPolicy", "FieldRequirement",
           "KernelSpec", "Resources", "RunShape"]

#: every hook a module kernel may name; this version of KELP drives the hooks of HOOK_INPUTS
KNOWN_HOOKS = ("init_particles", "update_state", "velocity_add", "velocity_lock",
               "base_velocity", "vertical_velocity", "post_step", "post_resolve")
#: fixed input names of each driven hook; besides them: "<property>" (a property of the run of the
#: dtype float64, float32, int64, int32, int8 or uint8 with a finite initial value, passed as float64; a
#: restart=False property is an input only of its own module's post_resolve kernel, when it is not
#: written to the trajectory output), "const.<identifier>" (a run constant from
#: the module's Preflight.constants), "const_int.<identifier>" (the same constant as an int64, for
#: the bound of ops.fori_loop; its value must be integral with a magnitude <= 2**53),
#: for init_particles only "seed_column_<k>" (k >= 7, 1-based
#: column of the seed file), and, for update_state, velocity_add, vertical_velocity and post_step,
#: "field.<v>" and "field_ok.<v>": the sample of a field the module requests (<v> its role, or the
#: north role of a vector) and its validity (0/1); the driver gives field.<v> = 0 where the sample
#: is not finite, and a kernel that reads field.<v> also reads field_ok.<v>.  vertical_velocity,
#: post_step and update_state read passive_step fields (the step-start sample, held over the
#: step); velocity_add reads the stage sample of an active_stage field, else the held passive one.
#: post_step: "z_top", "z_bot" bound
#: the end-of-step column (3-D runs only); "status0", "reason0" are a particle's status and reason at
#: the step start (after release and expiry), "status", "reason" those after the step and the
#: beaching hook; "ice_conc", "ice_conc_ok" the concentration and its validity (0/1) at the step end,
#: "ice_conc0", "ice_conc0_ok" the same at the step start, "ice_speed" the ice speed at the step end,
#: "ice_all_masked", "ice_outside" (0/1) the step's all-masked and outside flags, "coastal" (0/1) the
#: post-hook position in a coastal element, "ice_end_all_masked" (0/1) the masked stencil at the
#: post-hook position at the step end has no valid node, "ice_thick", "ice_thick_ok" the ice
#: thickness (m) of the run's conc_at requirement and its validity at the step end, "ice_thick0",
#: "ice_thick0_ok" the same at the step start (the ice inputs only in a run with a masked_uv field
#: requirement; "ice_thick*" only with a conc_at one beside it; "ice_conc0*", "ice_outside" and
#: "ice_thick0*" only when that requirement is on the primary stream); "depth_nn" the bed depth at
#: the node nearest the post-hook position (on a mesh with velocities on the cell sides and levels
#: the floor of the cell that contains it); "lon_geo",
#: "lat_geo" as below; "cal_md0", "cal_md"
#: 100*month + day + seconds_of_day/86400 at the step start and end and "cal_dyear" the calendar
#: year at the step end minus at the step start, on the calendar of the forcing time axis;
#: "u_start", "v_start" the velocity at the start of the step, that of the first integrator stage
#: with its velocity terms and lock (m/s, tracking frame; 0 where the particle has not moved yet;
#: of a particle a coast stopped or deflected its displacement over the length of the step);
#: "eta_nn" the sea-surface elevation (m) at the node nearest the post-hook position at the step
#: end (0 where the output has none); "held" (0/1) the particle was held at the coast in this step,
#: "slid" (0/1) it slid along the coast.  Where a module of the run gives a map of the bed
#: (Module.bed_map), "depth_nn" is its depth at the post-hook position instead, and "depth_map_ok"
#: (0/1) says so: 0 where the map has no value there and "depth_nn" is that of the mesh.
#: "bed_layer_dz" the thickness (m) of the lowest wet layer of the cell that contains the particle,
#: at the instant of "z_bot" (3-D runs with velocities on the cell sides only; 0 on land and
#: outside every cell).  "bed_layer_share" the share of the water that the lowest layer has at the
#: particle (3-D sigma runs only).
#: vertical_velocity and post_step: "lon_geo", "lat_geo" are the geographic position at the end of
#: the step (the position un-rotated from the frame of mesh.rotation; a kernel that reads them
#: declares KernelSpec(..., needs_geo_pos=True)).  vertical_velocity: "n_j2000" is the solar time
#: argument of the sub-step, the days since 2000-01-01 12:00 UT (JD(UT) - 2451545.0) on the calendar
#: of the forcing time axis.
#: vertical_velocity and update_state: "under_ice" (0/1), the particle was below the base of an ice
#: shelf at the start of the step (0 on a mesh without cavities).  The "z_top" of vertical_velocity
#: and post_step is that base where the particle is below one after the step.
#: update_state (once per step, before the integrator, at the step start): "t", "age", "lon", "lat",
#: "z", "status", "reason" the step-start values (after release and expiry; "status" is one of the
#: kernel's KernelSpec.statuses, "reason" 0 in a run whose modules give no reasons); "dt" the
#: configured step |numerics.dt|; "g" the global index of the step;
#: "lon_geo", "lat_geo" the geographic step-start position (with needs_geo_pos); "n_j2000" the solar
#: time argument at "t"; "layer", "layer_dz" the step-start layer index of the run's 3-D step and the
#: full thickness of that layer (3-D runs only), "on_bed" 1 where the step-start depth is at or
#: below the bed at which the column step holds a particle, else 0 (3-D z-level runs only); "pid",
#: "release_g", "seed", "real_id", "module_id" the keys of the random draws, as in post_step.
#: Outputs: properties of the module and write masks (KernelSpec.write_when).
#: velocity_add (at every integrator stage k, for the particles the integrator moves): "t" the
#: stage time, "age" the stage age, "dt" the length of the step being integrated (positive),
#: "stage" k (0-based), "c_stage" the stage's fraction of the step, "lon", "lat" the stage
#: position (tracking frame), "z" the stage depth (3-D; the state's z in 2-D), "lon_geo",
#: "lat_geo" the geographic stage position (with needs_geo_pos), "u_base", "v_base" the ocean
#: velocity of the stage, PHYSICAL (as in forward time) and in the tracking frame, "status" the
#: particle's status.  Outputs "du", "dv" (m/s, tracking frame) and optionally "fail" (0/1).
#: velocity_lock, a kernel of KernelSpec.vel_lock_kind "state" (once per step, before the
#: integrator, at the step start): "t", "g", "dt", "time_dir" as in update_state; "status",
#: "reason" the particle's real status and reason at the step start (after release and expiry);
#: "pid", "release_g", "real_id", "module_id" the particle's keys (no position, no field, no seed:
#: a state lock sees nothing that changes within the step and draws nothing).  Outputs "alpha"
#: (0 or 1; 1 moves the particle with the ice velocity of the run's masked_uv requirement) and,
#: optionally, "kh_scale" (0 or 1; 0 takes the horizontal diffusion kick back).
#: velocity_lock, a kernel of KernelSpec.vel_lock_kind "field" (at every integrator stage k, for
#: the particles of its KernelSpec.statuses): the inputs above with "t" the stage time and "dt" the
#: length of the step being integrated ("status", "reason" stay the step-start pair), and, for this
#: kind only, "stage" k (0-based), "c_stage" the stage's fraction of the step, "lon", "lat", "z"
#: the stage position (tracking frame) and depth, "lock_conc", "lock_conc_ok" the concentration of
#: the run's masked_uv requirement at the stage position and time (over the stencil nodes with a
#: finite value) and its validity (0/1), "lock_uv_ok" (0/1) the lock velocity exists there (a
#: valid node of the masked stencil), and "lock_thick", "lock_thick_ok" the ice thickness (m) of
#: the run's conc_at requirement there and its validity (0/1; only with a conc_at requirement
#: beside the masked_uv one; the thickness is 0 where not valid).  Output "alpha" only, a value in [0, 1]: the stage velocity
#: is (1 - alpha) of the ocean velocity with its terms plus alpha of the ice velocity; the core
#: takes alpha = 0 where lock_uv_ok is 0.
#: post_resolve (once per step, after the status resolution, before the clock advance): "t" the
#: step end, "g", "dt", "time_dir"; "status_base", "reason_base" the resolved pair of the previous
#: step (before release and expiry), "status0", "reason0" the pair at the step start (after
#: release and expiry), "status", "reason" the resolved pair of this step; "lon", "lat" the
#: position after the step, "lon_geo", "lat_geo" its geographic form (with needs_geo_pos); the
#: draw keys "pid", "release_g", "seed", "real_id", "module_id"; the ice inputs as in post_step
#: (zero, with their validity 0, where the evaluation did not run).  Outputs: properties of the
#: module and write masks (KernelSpec.write_when); no status, reason or z.
#: In both velocity hooks the kernel does the time reversal, because only the module knows which
#: part of its term reverses with time: a vertical_velocity kernel returns the w of the column
#: step, which the core uses as it is (z_next = z_refl + w * dt_sub, dt_sub > 0 in both
#: directions), so a physical w_phys is returned as time_dir * w_phys; a velocity_add kernel gets
#: physical inputs and returns du = time_dir * (its physical velocity).
HOOK_INPUTS: Mapping[str, Tuple[str, ...]] = MappingProxyType({
    "init_particles": ("t", "age", "dt", "time_dir", "z", "lon", "lat", "pid", "release_g", "g",
                       "seed", "real_id", "module_id"),
    "vertical_velocity": ("t", "age", "dt", "time_dir", "lon", "lat", "z_refl", "dt_sub", "sub_step",
                          "z_top", "z_bot", "lon_geo", "lat_geo", "n_j2000", "under_ice"),
    "post_step": ("t", "age", "dt", "time_dir", "z", "lon", "lat", "pid", "release_g", "g", "seed",
                  "real_id", "module_id", "z_top", "z_bot", "bed_layer_dz", "bed_layer_share",
                  "status0", "reason0", "status", "reason", "ice_conc", "ice_conc_ok", "ice_conc0",
                  "ice_conc0_ok", "ice_speed",
                  "ice_all_masked", "ice_outside", "coastal", "depth_nn", "lon_geo", "lat_geo",
                  "cal_md0", "cal_md", "cal_dyear", "ice_end_all_masked", "ice_thick",
                  "ice_thick_ok", "ice_thick0", "ice_thick0_ok", "u_start", "v_start", "eta_nn",
                  "held", "slid", "depth_map_ok"),
    "update_state": ("t", "age", "dt", "time_dir", "g", "z", "lon", "lat", "lon_geo", "lat_geo",
                     "n_j2000", "status", "reason", "layer", "layer_dz", "on_bed", "pid",
                     "release_g", "seed", "real_id", "module_id", "under_ice"),
    "velocity_add": ("t", "age", "dt", "time_dir", "stage", "c_stage", "lon", "lat", "z",
                     "lon_geo", "lat_geo", "u_base", "v_base", "status"),
    "velocity_lock": ("t", "g", "dt", "time_dir", "status", "reason", "pid", "release_g",
                      "real_id", "module_id", "stage", "c_stage", "lon", "lat", "z",
                      "lock_conc", "lock_conc_ok", "lock_uv_ok", "lock_thick", "lock_thick_ok"),
    "post_resolve": ("t", "g", "dt", "time_dir", "status_base", "reason_base", "status0",
                     "reason0", "status", "reason", "lon", "lat", "lon_geo", "lat_geo", "pid",
                     "release_g", "seed", "real_id", "module_id", "ice_conc", "ice_conc_ok",
                     "ice_speed", "ice_all_masked", "ice_end_all_masked", "ice_outside",
                     "ice_conc0", "ice_conc0_ok", "ice_thick", "ice_thick_ok", "ice_thick0",
                     "ice_thick0_ok"),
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
    params : mapping of str to float, or None
        The evaluator's parameters (e.g. ``{"floor": 0.01}`` for ``masked_uv``).
        Stored as a read-only copy (``MappingProxyType``) with ``float`` values;
        a key that is not a ``str`` and a value that is not a real number
        (``bool`` included) are refused (``TypeError``), a value that is not
        finite too (``ValueError``); each message names the key.  Not part of
        the hash (equal requirements still hash alike).
    north : str or None
        The role of the north component: the requirement is then a vector,
        ``var`` its east component (both rotated into the tracking frame by
        the core).  Not ``var`` itself.
    level : str or None
        ``None`` or ``"top"``: the field is read at the top level of a 3-D
        source (index 0).
    units : str or None
        The units class the field must have (``None``: not checked).
    max_interval_s, warn_interval_s : float or None
        The largest interval between the source records the run accepts,
        and the interval above which it warns, in seconds: positive finite
        numbers (stored as ``float``; a ``bool`` refused), ``warn <= max``
        when both are set.
    source_var : str or None
        On ``stream="primary"`` with ``role="passive_step"`` (a scalar of the
        run's own output, sampled once per step): the variable's name in the
        run's dataset.  ``var`` stays the role the kernels read
        (``field.<var>``), so a kernel does not depend on the dataset's
        spelling.  None on every other stream (the stream's ``variables`` map
        gives the name).
    depth_from : str or None
        On ``stream="primary"``: the name of a ``float64`` record property of
        the module, a depth in metres.  The evaluators ``column_mean`` and
        ``column_anomaly`` average from the surface down to it, ``column_at``
        takes the layer that holds it; without an
        evaluator the scalar is sampled at that depth in place of ``z``.
    offset_const : str or None
        On ``stream="primary"``, a ``column_mean`` of a scalar: the name of a
        constant of the module's ``Preflight.constants`` that is subtracted
        from the scalar before anything else (e.g. 273.15 for kelvin).
    cadence_key : str or None
        The key of the module's configuration that the refusal of a too long
        record interval names.  None: the module's one key for its forcing
        interval, where it has one.

    On ``stream="primary"`` five evaluators read the run's own output over a
    depth or at it; ``north`` marks the run's own velocity (no ``source_var``):
    ``column_anomaly`` (``active_stage``, velocity: the mean over ``[0,
    depth_from]`` minus the top layer), ``column_mean`` (``passive_step``,
    velocity or scalar: the mean; for a scalar with ``params`` ``{c1, c2}`` the
    mean of ``max(c1 x + c2 x**2, 0)``), ``column_at`` (``passive_step``,
    velocity: the layer that holds ``depth_from``, the last wet one where that
    lies below the bed), ``column_bottom`` (``passive_step``, velocity: the last
    wet layer, also on sigma meshes) and ``column_top`` (``passive_step``,
    velocity: the top layer).

    Refused at construction: ``level`` other than None or ``"top"``, a limit
    that is not a positive finite number, ``warn_interval_s >
    max_interval_s``, ``north == var``, a ``north`` or ``units`` that is not a
    str or None, a ``source_var``, ``depth_from``, ``offset_const`` or
    ``cadence_key`` that is not a non-empty str, one of the first three on
    another stream than ``"primary"``.  The module registry checks the rest against the run (the
    stream must be configured, the roles must exist, a kernel must read the
    field).
    """
    stream: str
    var: str
    role: str
    evaluator: Optional[str] = None
    params: Optional[Mapping[str, float]] = field(default=None, hash=False)
    north: Optional[str] = None
    level: Optional[str] = None
    units: Optional[str] = None
    max_interval_s: Optional[float] = None
    warn_interval_s: Optional[float] = None
    source_var: Optional[str] = None
    depth_from: Optional[str] = None
    offset_const: Optional[str] = None
    cadence_key: Optional[str] = None

    def __post_init__(self) -> None:
        self._check_new_fields()
        if self.params is None:
            return
        if not isinstance(self.params, Mapping):
            raise TypeError(f"FieldRequirement.params: give a mapping of names to numbers, "
                            f"not a {type(self.params).__name__}")
        copy = {}
        for key, value in self.params.items():
            if not isinstance(key, str):
                raise TypeError(f"FieldRequirement.params: key {key!r} is a "
                                f"{type(key).__name__}, not a str")
            # numbers.Real covers int, float and the NumPy reals; bool is an int, and
            # numpy.bool_ is not a numbers.Real
            if isinstance(value, bool) or not isinstance(value, numbers.Real):
                raise TypeError(f"FieldRequirement.params: {key!r} is {value!r} "
                                f"({type(value).__name__}); valid: a finite real number")
            number = float(value)
            if not math.isfinite(number):
                raise ValueError(f"FieldRequirement.params: {key!r} is {number!r}; valid: a "
                                 "finite real number")
            copy[key] = number
        object.__setattr__(self, "params", MappingProxyType(copy))

    def _check_new_fields(self) -> None:
        for name in ("north", "units"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, str):
                raise TypeError(f"FieldRequirement.{name}: {value!r} ({type(value).__name__}); "
                                "valid: a str or None")
        if self.level not in (None, "top"):
            raise ValueError(f"FieldRequirement.level: {self.level!r}; valid: None or 'top'")
        if self.north is not None and self.north == self.var:
            raise ValueError(f"FieldRequirement.north: {self.north!r} is the requirement's var; "
                             "valid: the north component's role")
        for name in ("max_interval_s", "warn_interval_s"):
            value = getattr(self, name)
            if value is None:
                continue
            valid = "valid: a positive finite number of seconds"
            if isinstance(value, bool) or not isinstance(value, numbers.Real):
                raise TypeError(f"FieldRequirement.{name}: {value!r} ({type(value).__name__}); "
                                f"{valid}")
            number = float(value)
            if not (math.isfinite(number) and number > 0.0):
                raise ValueError(f"FieldRequirement.{name}: {number!r}; {valid}")
            object.__setattr__(self, name, number)
        if (self.max_interval_s is not None and self.warn_interval_s is not None
                and self.warn_interval_s > self.max_interval_s):
            raise ValueError(f"FieldRequirement.warn_interval_s: {self.warn_interval_s!r} is above "
                             f"max_interval_s {self.max_interval_s!r}; valid: warn_interval_s <= "
                             "max_interval_s")
        if self.source_var is not None:
            text = (f"FieldRequirement.source_var: {self.source_var!r}; valid: a variable name of "
                    "the run's dataset")
            if not isinstance(self.source_var, str):
                raise TypeError(text)
            if not self.source_var:
                raise ValueError(text)
            if self.stream != "primary":
                raise ValueError("FieldRequirement.source_var: valid only with stream='primary' "
                                 "(an auxiliary stream names its variables in "
                                 "data.aux_streams.<stream>.variables)")
        for name, what in (("depth_from", "the name of a property of the module"),
                           ("offset_const", "the name of a constant of the module's preflight"),
                           ("cadence_key", "a key of the module's configuration")):
            value = getattr(self, name)
            if value is None:
                continue
            text = f"FieldRequirement.{name}: {value!r}; valid: {what}"
            if not isinstance(value, str):
                raise TypeError(text)
            if not value:
                raise ValueError(text)
            if name != "cadence_key" and self.stream != "primary":
                raise ValueError(f"FieldRequirement.{name}: valid only with stream='primary'")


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
        (``vertical_velocity``, ``post_step``, ``update_state``,
        ``velocity_add`` and ``post_resolve`` kernels); the registry refuses
        either input without it, and the flag on a kernel that reads neither.
    write_when : tuple of (str, str) pairs
        ``post_step``, ``update_state`` and ``post_resolve`` kernels only:
        ``(property, mask)`` maps a property output of the kernel to one of
        its write-mask outputs (``mask.<name>``).  The driver stores the property for a particle
        where the mask output is non-zero and keeps the stored value
        elsewhere; a property output without an entry is stored wherever the
        kernel runs.  Each property is in at most one entry; every mask
        output is in at least one.
    statuses : tuple of str
        ``update_state`` kernels and ``velocity_lock`` kernels of kind
        ``"field"`` only: the statuses (names) of the particles the kernel
        runs on, by their status at the step start; non-empty, each once,
        from ``ALIVE``, ``SURFACED``, ``SETTLED``, ``BEACHED``
        (``update_state``) or ``ALIVE``, ``SURFACED`` (a field lock);
        default ``("ALIVE",)``, the only value accepted on any other kernel.
    vel_lock_kind : str or None
        ``velocity_lock`` kernels only, where it is required: ``"state"`` (the
        lock is decided once per step from the particle's state at the step
        start) or ``"field"`` (``alpha`` in ``[0, 1]`` from the ice field at
        every integrator stage, for the particles of ``statuses``).  ``None``
        (the default) on every other hook.
    """
    hook: str
    function: Callable[..., Any]
    inputs: Tuple[str, ...] = ()
    outputs: Tuple[str, ...] = ()
    needs_geo_pos: bool = False
    write_when: Tuple[Tuple[str, str], ...] = ()
    statuses: Tuple[str, ...] = ("ALIVE",)
    vel_lock_kind: Optional[str] = None


class BackwardPolicy(enum.Enum):
    """What a module does in a backward run (``mode.time_dir < 0``).

    ``ALLOW``: the module runs backward as forward; ``FREEZE_STATE``: the
    module's state is kept unchanged; ``REFUSE``: a backward run with the
    module is refused before any output.
    """
    ALLOW = "allow"
    FREEZE_STATE = "freeze_state"
    REFUSE = "refuse"


@dataclass(frozen=True)
class RunShape:
    """The shape of a run that a module's optional ``for_run`` receives.

    ``vertical`` is ``"2d"``, ``"z_level"``, ``"sigma"`` (FESOM-C in 3-D) or ``"terrain"``
    (layers that follow the bottom);
    ``sigma_layer`` is ``mode.sigma_layer`` (None when not set),
    ``sigma_mean`` is ``mode.sigma_mean`` and ``uv_vertical`` is
    ``mode.uv_vertical`` (``"layer"`` or ``"linear"``).
    """
    vertical: str
    sigma_layer: Optional[int] = None
    sigma_mean: bool = False
    uv_vertical: str = "layer"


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
