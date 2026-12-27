"""The generated drivers of the driven hooks: ``init_particles``, the vertical
column step, ``post_step``, ``update_state``, ``velocity_add`` and
``post_resolve``.

All six are written as Python source, built and compiled like the
summed-scalar driver of :mod:`kelp.backends.numba.driver_gen` (the same
binding, call rendering, code walk, file folder and compile check), with their
own templates:

- :func:`render_init_driver` / :class:`InitDriver`: one parallel loop over the
  particles of a mask; for each, every init kernel in the given order writes
  its one output property at ``i``, so a later kernel that reads that
  property reads the new value; the one kernel of a module that writes
  ``status.initial`` returns ``(status, reason)`` or ``(status, reason,
  <property>)`` and the driver writes both codes into two int8 arrays (the
  caller applies them);
- :func:`render_column_driver` / :class:`ColumnDriver`: the vertical column
  step.  Per ``ALIVE`` particle and per sub-step ``k``: the ``A_z`` kick
  (of an ``A_z`` field :func:`~kelp.numerics.diffusion.az_field_kick`; of a
  constant ``dz = sqrt(2·A_z·dt_sub)·xi``, drawn with the key ``(k << 32) | 1``
  and folded into ``[z_top, z_bot]`` by
  :func:`~kelp.numerics.diffusion.reflect_depth`), then the
  ``vertical_velocity`` terms at the folded depth, summed left to right, then
  the advection ``z_refl + w·dt_sub``, never reflected; a strict crossing of
  the sea surface or the bed puts the particle on the boundary and, for an
  absorbing outcome, writes its status and reason and ends its sub-steps.
  Without terms the template renders ``z = z_refl`` and no crossing test, so a
  kick-only step is the core kick of a run without modules bit for bit;
- :func:`render_post_driver` / :class:`PostDriver`: one parallel loop over the
  particles; each ``post_step`` kernel, in the given order, returns a status
  proposal ``(status, reason, z)`` or ``(status, reason)`` for the particles
  of a mask, written to its own three output arrays: both codes as int8, the
  depth only where the status is not 0 (no change), NaN elsewhere and
  everywhere for a kernel without a depth output.  Outside the mask every
  kernel's output is ``(0, 0, NaN)`` and no kernel is called.  After the
  proposal a kernel may return values of its module's properties and write
  masks ``mask.<name>`` (``KernelSpec.write_when`` pairs a property with a
  mask): the driver stores each value, cast to the property's dtype
  (``np.int32(x)``, ``np.int8(x)``, ``np.uint8(x)``, ``np.float32(x)``,
  ``np.float64(x)``), into one in/out array per written property
  (``w_<j>``, after the output arrays) where its mask is non-zero, or
  always when it has no mask; elsewhere, and outside the particle mask, the
  array keeps its value; an ``int64`` property is stored by the guarded cast
  below;
- :func:`render_update_driver` / :class:`UpdateDriver`: one parallel loop
  over the particles; each ``update_state`` kernel, in the given order (the
  modules' run order), runs for the particles whose status is one of its
  ``KernelSpec.statuses`` (the codes are written into the source) and
  returns values of its module's properties and write masks ``mask.<name>``;
  each value is stored, cast to the property's dtype, into the property's
  in/out array ``w_<j>`` where its mask is non-zero (always without a mask),
  and, for a property of ``layout.stored``, the uint8 flag ``s_<j>[i] = 1``
  marks the store (the flags are never cleared by the driver: the caller
  passes zeros);
- :func:`render_add_driver` / :class:`AddDriver`: the driver of ONE
  ``velocity_add`` kernel (one per module kernel; the generic RK driver sums
  their terms in module order): one parallel loop; where the mask is set the
  kernel's ``(du, dv)`` or ``(du, dv, fail)`` is stored, elsewhere ``du = dv
  = 0`` and ``fail = 0``.  The fixed inputs are signature arguments; the
  ``field.<role>`` / ``field_ok.<role>`` inputs of the kernel's module are
  layout arrays named :func:`field_key` / :func:`field_ok_key`;
- :func:`render_resolve_driver` / :class:`ResolveDriver`: one parallel loop
  over the particles; for the particles of a mask, each ``post_resolve``
  kernel, in the given order (the modules' run order), returns values of its
  module's properties and write masks ``mask.<name>``, stored as the
  ``post_step`` writes are (cast to the property's dtype, into the in/out
  array ``w_<j>`` where its mask is non-zero, always without a mask);
  outside the mask no kernel is called and every array keeps its value;
- :func:`render_lock_driver` / :class:`LockDriver`: the one ``velocity_lock``
  kernel of a run (kind ``state``): one parallel loop; ``alpha`` (and
  ``kh_scale``) is 0.0 outside the mask and the kernel's value inside it.
  The fixed inputs are signature arguments;
- :func:`render_field_lock_driver` / :class:`FieldLockDriver`: the one
  ``velocity_lock`` kernel of a run of kind ``field``, called at every
  integrator stage: one parallel loop; ``alpha`` is 0.0 outside the mask and
  the kernel's value inside it.

**The guarded cast of an ``int64`` property** (the ``post_step``,
``update_state`` and ``post_resolve`` drivers).  A kernel computes in float64,
where every integer of magnitude up to ``2**53`` (:data:`INT64_GUARD`) is
exact.  The driver takes the value as float64 and stores ``np.int64(x)`` only
where ``x`` is integral and ``|x| <= 2**53``; elsewhere (NaN and infinities
included) the array keeps its value and the driver sets ``bad_<j>[i] = 1``
(uint8) and ``badx_<j>[i] = x`` (float64).  That pair of arrays per written
``int64`` property follows the ``w_<j>``, only in a driver that stores one.
The driver class passes ``bad`` zeroed and, after the call,
:func:`check_int64_flags` stops at the smallest flagged slot, so the report is
the same for any number of threads.  The init driver writes float64 arrays
only; its caller checks and casts them by the same rule
(:func:`int64_refused`).

The column template calls three compiled functions of
:mod:`kelp.numerics.diffusion` (:data:`TEMPLATE_ROOTS`), which enter the
driver's fingerprint as roots of the walk.

Inputs a kernel may read (``HOOK_INPUTS`` of :mod:`kelp.api`): the fixed names
of its hook, a float64 per-particle array named in the layout (a property;
``z``, ``lon``, ``lat`` and ``seed_column_<k>`` of the init hook; ``lon``,
``lat``, ``lon_geo``, ``lat_geo`` and ``under_ice`` of the column hook; ``z``, ``lon``,
``lat``, ``lon_geo``, ``lat_geo``, the pure-ice arrays ``ice_*`` and
``coastal``, ``depth_nn``, ``bed_layer_dz``, ``bed_layer_share``, ``u_start``, ``v_start``,
``eta_nn``, ``held``, ``slid`` and
``depth_map_ok`` of the post_step hook; ``lock_thick`` and ``lock_thick_ok`` of the velocity_lock hook; ``z``, ``lon``, ``lat``,
``lon_geo``, ``lat_geo``, ``reason``, ``layer``, ``layer_dz``, ``on_bed`` and
``under_ice`` of the update_state hook; ``lon``, ``lat``, ``lon_geo``, ``lat_geo`` and the ice
arrays ``ice_*`` of the post_resolve hook; a field sample ``field.<v>`` / ``field_ok.<v>`` of the kernel's own
module, under :func:`field_key` / :func:`field_ok_key`, in every hook but
``init_particles``) and
a run constant ``const.<name>`` of its own
module (the layout's key ``constant_key(module_id, name)``; the values are
passed at call time, so a new value reuses the compiled driver), or the same
constant as an ``int64`` under the name ``const_int.<name>`` (one layout key; a
loop bound of ``ops.fori_loop``).  A column
term that reads ``n_j2000`` reads ``n_j[k]`` in sub-step ``k``: the driver
then takes the array ``n_j`` (one value per sub-step) after ``consts``.  The
column driver of a run with an ``A_z`` field on moving layers or on a sigma mesh takes the array
``stretch`` (one value per particle) after these.  The
column and the post driver of a run with particles below the base of an ice shelf take the array
``tops`` (the top of each particle's water) after these and read it in place of ``z_top``.  A
post_step kernel that reads ``cal_md0``, ``cal_md`` or ``cal_dyear`` (scalars
of the step) makes the post driver take the three scalars after ``consts``.  A
driver whose kernels read none of these inputs and write no property has the
text it had before these inputs existed.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from types import MappingProxyType
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from kelp.api import HOOK_INPUTS
from kelp.backends.numba import driver_gen as _dg
from kelp.backends.numba.driver_gen import BoundKernel
from kelp.backends.numba.fingerprint import fingerprint_from_walk, walk_for_driver
from kelp.numerics.diffusion import _standard_normal, az_field_kick, reflect_depth

__all__ = ["INT64_GUARD", "TEMPLATE_ROOTS", "AddDriver", "ColumnDriver", "FieldLockDriver",
           "HookLayout", "InitDriver", "LockDriver", "PostDriver", "ResolveDriver",
           "UpdateDriver", "check_int64_flags", "constant_key", "field_key", "field_ok_key",
           "int64_refused", "layout_of", "render_add_driver", "render_column_driver",
           "render_field_lock_driver", "render_init_driver", "render_lock_driver",
           "render_post_driver",
           "render_resolve_driver", "render_update_driver"]

#: The compiled functions each driver template calls: roots of its fingerprint walk
TEMPLATE_ROOTS: Mapping[str, Tuple[object, ...]] = MappingProxyType({
    "column": (_standard_normal, reflect_depth, az_field_kick),
    "init": (),
    "post": (),
    "add": (),
    "update": (),
    "resolve": (),
    "lock": (),
    "field_lock": (),
})

_INIT = "init_particles"
_COLUMN = "vertical_velocity"
_POST = "post_step"
_ADD = "velocity_add"
_UPDATE = "update_state"
_RESOLVE = "post_resolve"
_LOCK = "velocity_lock"
#: fixed inputs that are per-particle arrays of the layout
_ARRAY_INPUTS = {_INIT: ("z", "lon", "lat"), _COLUMN: ("lon", "lat", "lon_geo", "lat_geo",
                                                        "under_ice"),
                 _POST: ("z", "lon", "lat", "lon_geo", "lat_geo", "ice_conc", "ice_conc_ok",
                        "ice_conc0", "ice_conc0_ok", "ice_speed", "ice_all_masked",
                        "ice_outside", "coastal", "depth_nn", "bed_layer_dz", "bed_layer_share",
                        "ice_end_all_masked", "ice_thick", "ice_thick_ok", "ice_thick0", "ice_thick0_ok",
                        "u_start", "v_start", "eta_nn", "held", "slid", "depth_map_ok"),
                 # every fixed input of velocity_add is an argument of the driver's signature
                 _ADD: (),
                 _UPDATE: ("z", "lon", "lat", "lon_geo", "lat_geo", "reason", "layer",
                           "layer_dz", "on_bed", "under_ice"),
                 # the position after the step and the ice arrays of the step end
                 _RESOLVE: ("lon", "lat", "lon_geo", "lat_geo")
                 + tuple(name for name in HOOK_INPUTS[_RESOLVE] if name.startswith("ice_")),
                 # the other fixed inputs of velocity_lock are arguments of the driver's signature
                 _LOCK: ("lock_thick", "lock_thick_ok")}
#: the hooks whose kernels write properties (each output a property or a write mask after the
#: post_step head)
_WRITE_HOOKS = (_POST, _UPDATE, _RESOLVE)
#: the heads of the outputs a post_step kernel may have, in this order (the property writes
#: and the write masks follow the head)
_POST_OUTPUTS = (("status", "reason", "z"), ("status", "reason"))
#: the prefix of a write-mask output of a post_step kernel
_MASK_PREFIX = "mask."
#: the calendar scalars of a post_step kernel (the driver takes all three when one is read)
_CALENDAR = ("cal_md0", "cal_md", "cal_dyear")
#: the cast of a stored property value, by the property's dtype
_STORE_CAST = MappingProxyType({"float64": "np.float64", "float32": "np.float32",
                                "int32": "np.int32", "int8": "np.int8", "uint8": "np.uint8"})
#: the dtypes of a property a kernel writes: those of the plain cast, and int64 (guarded cast)
_WRITTEN_DTYPES = (*_STORE_CAST, "int64")
#: the largest magnitude a kernel may return for an int64 property (2**53): every integer up to
#: it is exact in the float64 the kernels compute in
INT64_GUARD = 9007199254740992.0
_SEED_COLUMN_RE = re.compile(r"seed_column_([0-9]+)\Z")
_CONST_PREFIX = "const."
_CONST_INT_PREFIX = "const_int."
_FIELD_PREFIX = "field."
_FIELD_OK_PREFIX = "field_ok."
#: the outputs a velocity_add kernel may have
_ADD_OUTPUTS = (("du", "dv"), ("du", "dv", "fail"))
#: the outputs a velocity_lock kernel (kind state) may have
_LOCK_OUTPUTS = (("alpha",), ("alpha", "kh_scale"))
#: the head of the outputs of an init kernel that gives the initial status (status.initial)
_INIT_STATUS = ("status", "reason")
_GENERATOR = "kelp.backends.numba.hook_drivers"
_INT8 = (-128, 127)


def constant_key(module_id: int, name: str) -> str:
    """The layout key of the run constant ``name`` of the module ``module_id``:
    ``"<module_id>:<name>"`` (two modules may each have a constant of one name)."""
    return f"{int(module_id)}:{name}"


def field_key(module_id: int, role: str) -> str:
    """The layout key of the sample of the field ``role`` that the module
    ``module_id`` reads (its kernels' ``field.<role>``): ``"field:<module_id>:<role>"``."""
    return f"field:{int(module_id)}:{role}"


def field_ok_key(module_id: int, role: str) -> str:
    """The layout key of the validity (0/1) of that sample (``field_ok.<role>``):
    ``"field_ok:<module_id>:<role>"``."""
    return f"field_ok:{int(module_id)}:{role}"


def _field_name(kernel: BoundKernel, name: str) -> Optional[str]:
    """The layout key of a kernel input ``field.<v>`` / ``field_ok.<v>``, else None."""
    if name.startswith(_FIELD_OK_PREFIX):
        return field_ok_key(kernel.module_id, name[len(_FIELD_OK_PREFIX):])
    if name.startswith(_FIELD_PREFIX):
        return field_key(kernel.module_id, name[len(_FIELD_PREFIX):])
    return None


@dataclass(frozen=True)
class HookLayout:
    """The arrays and constants a hook driver passes to its kernels.

    Attributes
    ----------
    particle : tuple of str
        The float64 per-particle arrays the kernels read, in argument order:
        properties; ``z``, ``lon``, ``lat`` and ``seed_column_<k>`` (init);
        ``lon``, ``lat``, ``lon_geo`` and ``lat_geo`` (column); ``z``,
        ``lon``, ``lat`` (post_step); ``lon``, ``lat`` (post_resolve).  An
        init driver reads a property that an init kernel writes from its output
        array, so such a property is not listed here.
    constants : tuple of str
        The run constants read, as :func:`constant_key` keys, in the order of
        the call's constant array.
    written : tuple of (str, str)
        The properties the ``post_step``, ``update_state`` or ``post_resolve`` kernels write,
        ``(name, dtype)`` in output order (first written first); empty for
        the other hooks and for kernels that write none.
    stored : tuple of str
        The written properties (``update_state`` only) whose per-particle
        "stored this step" flag the driver keeps (the ``restart=False``
        properties), in the order of ``written``; empty elsewhere.
    """
    particle: Tuple[str, ...]
    constants: Tuple[str, ...]
    written: Tuple[Tuple[str, str], ...] = ()
    stored: Tuple[str, ...] = ()


def _const_name(kernel: BoundKernel, name: str) -> Optional[str]:
    for prefix in (_CONST_PREFIX, _CONST_INT_PREFIX):
        if name.startswith(prefix):
            return constant_key(kernel.module_id, name[len(prefix):])
    return None


def _sets_status(kernel: BoundKernel) -> bool:
    """An init kernel whose outputs start with ``(status, reason)`` (a module that writes
    ``status.initial``)."""
    return tuple(kernel.spec.outputs[:2]) == _INIT_STATUS


def _init_props(kernel: BoundKernel) -> Tuple[str, ...]:
    """The property outputs of an init kernel: its one output, or the outputs after
    ``(status, reason)``."""
    outputs = tuple(kernel.spec.outputs)
    return outputs[2:] if _sets_status(kernel) else outputs[:1]


def _outputs(kernels: Sequence[BoundKernel], hook: str) -> Tuple[str, ...]:
    if hook != _INIT:
        return ()
    return tuple(o for k in kernels for o in _init_props(k))


def _post_head(outputs: Sequence[str]) -> int:
    """The length of the head (the status proposal) of a post_step kernel's outputs."""
    return 3 if tuple(outputs[:3]) == _POST_OUTPUTS[0] else 2


def _post_writes(kernel: BoundKernel) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """The property outputs and the mask outputs of a post_step kernel (an update_state or a
    post_resolve kernel: every output), in output order."""
    outputs = tuple(kernel.spec.outputs)
    writes = (outputs if kernel.spec.hook in (_UPDATE, _RESOLVE)
              else outputs[_post_head(outputs):])
    return (tuple(o for o in writes if not o.startswith(_MASK_PREFIX)),
            tuple(o for o in writes if o.startswith(_MASK_PREFIX)))


def _written_names(kernels: Sequence[BoundKernel]) -> Tuple[str, ...]:
    """The properties the post_step, update_state or post_resolve ``kernels`` write, in output
    order, each once."""
    names: List[str] = []
    for kernel in kernels:
        for name in _post_writes(kernel)[0]:
            if name not in names:
                names.append(name)
    return tuple(names)


def layout_of(kernels: Sequence[BoundKernel], hook: str, *,
              properties: Sequence[object] = ()) -> HookLayout:
    """The layout that gives ``kernels`` of ``hook`` every input they read.

    ``particle``: each name a kernel reads that is neither a fixed scalar of
    the hook nor a constant (nor, for the init hook, the output of an init
    kernel), in the order first read; ``constants``: each ``const.<name>``
    or ``const_int.<name>`` read, as :func:`constant_key`, in the order first read; ``written`` (the
    post_step, update_state and post_resolve hooks): each property a kernel writes with its
    dtype, taken from ``properties`` (the run's ``PropertySpec`` objects), in
    output order; ``stored`` (update_state): the written properties whose
    spec has ``restart=False``, in that order.

    Raises
    ------
    ValueError
        A hook without a driver, or a written property ``properties`` does
        not give.
    """
    if hook not in _ARRAY_INPUTS:
        raise ValueError(f"kelp: no driver for the hook {hook!r}; valid: {_INIT}, {_COLUMN}, "
                         f"{_POST}, {_UPDATE}, {_ADD}, {_RESOLVE}, {_LOCK}")
    fixed = set(HOOK_INPUTS[hook]) - set(_ARRAY_INPUTS[hook])
    outputs = set(_outputs(kernels, hook))
    particle: List[str] = []
    constants: List[str] = []
    for kernel in kernels:
        for name in kernel.spec.inputs:
            key = _const_name(kernel, name)
            field = _field_name(kernel, name)
            if key is not None:
                if key not in constants:
                    constants.append(key)
            elif field is not None:
                if field not in particle:
                    particle.append(field)
            elif name not in fixed and name not in outputs and name not in particle:
                particle.append(name)
    written: List[Tuple[str, str]] = []
    stored: List[str] = []
    if hook in _WRITE_HOOKS:
        specs = {getattr(p, "name", None): p for p in properties}
        for kernel in kernels:
            for name in _post_writes(kernel)[0]:
                if name not in specs:
                    raise ValueError(f"kelp: kernel {_dg._kernel_name(kernel.spec.function)} "
                                     f"writes the property {name!r}, which properties does not "
                                     "give; valid: the run's property specs")
                entry = (name, str(getattr(specs[name], "dtype", None)))
                if entry not in written:
                    written.append(entry)
                    if hook == _UPDATE and not getattr(specs[name], "restart", True):
                        stored.append(name)
    return HookLayout(particle=tuple(particle), constants=tuple(constants),
                      written=tuple(written), stored=tuple(stored))


def _check_layout(layout: HookLayout, hook: str, outputs: Sequence[str]) -> Tuple[Tuple[str, ...],
                                                                                   Tuple[str, ...]]:
    if not isinstance(layout, HookLayout):
        raise ValueError(f"kelp: {layout!r} is not a HookLayout")
    particle = tuple(layout.particle)
    constants = tuple(layout.constants)
    fixed = set(HOOK_INPUTS[hook]) - set(_ARRAY_INPUTS[hook])
    for name in particle:
        if not isinstance(name, str):
            raise ValueError(f"kelp: the particle array name {name!r} is not a str")
        if name in fixed or name.startswith((_CONST_PREFIX, _CONST_INT_PREFIX)):
            raise ValueError(f"kelp: the particle array name {name!r} is a fixed input of the hook "
                             f"{hook} or a constant; reserved: {', '.join(sorted(fixed))}, "
                             f"{_CONST_PREFIX}<name>, {_CONST_INT_PREFIX}<name>")
        if (hook != _INIT and _SEED_COLUMN_RE.match(name)) or (hook == _COLUMN and name == "z"):
            raise ValueError(f"kelp: the particle array {name!r} is not an input of the hook {hook}")
        if name in outputs:
            raise ValueError(f"kelp: the particle array {name!r} is written by an init kernel; "
                             "the driver reads it from its output array: leave it out of the layout")
    if len(set(particle)) != len(particle):
        raise ValueError(f"kelp: the particle array names {particle} are not unique")
    for key in constants:
        if not (isinstance(key, str) and re.fullmatch(r"[0-9]+:\S+", key)):
            raise ValueError(f"kelp: the constant key {key!r} is not '<module id>:<name>' "
                             "(constant_key)")
    if len(set(constants)) != len(constants):
        raise ValueError(f"kelp: the constant keys {constants} are not unique")
    written = tuple(layout.written)
    if hook not in _WRITE_HOOKS and written:
        raise ValueError(f"kelp: the layout writes the properties {written}; only post_step, "
                         "update_state and post_resolve kernels write properties: written=()")
    for entry in written:
        if not (isinstance(entry, tuple) and len(entry) == 2 and isinstance(entry[0], str)
                and entry[1] in _WRITTEN_DTYPES):
            raise ValueError(f"kelp: the written property {entry!r} is not (name, dtype) with "
                             f"a dtype of {', '.join(_WRITTEN_DTYPES)}")
    stored = tuple(getattr(layout, "stored", ()) or ())
    if stored:
        names = [name for name, _dtype in written]
        if hook != _UPDATE or [n for n in names if n in stored] != list(stored) \
                or len(set(stored)) != len(stored):
            raise ValueError(f"kelp: the stored flags {stored} are not written properties of "
                             "update_state kernels, in the order of written")
    return particle, constants


def _check_written(kernels: Sequence[BoundKernel], layout: HookLayout) -> Tuple[Tuple[str, str],
                                                                                 ...]:
    """``layout.written`` when its names are the properties ``kernels`` write, in output order."""
    written = tuple(layout.written)
    want = _written_names(kernels)
    if tuple(name for name, _dtype in written) != want:
        raise ValueError(f"kelp: the layout's written properties {tuple(n for n, _ in written)} "
                         f"are not the properties the kernels write, in output order: {want}")
    return written


def _check_terms(kernels, hook: str) -> Tuple[BoundKernel, ...]:
    kernels = tuple(kernels)
    for kernel in kernels:
        if not isinstance(kernel, BoundKernel):
            raise ValueError(f"kelp: {kernel!r} is not a BoundKernel: bind each kernel "
                             "with bind_kernel first")
    if hook == _POST:
        for kernel in kernels:
            _check_post_outputs(kernel)
    elif hook == _UPDATE:
        for kernel in kernels:
            _check_update_outputs(kernel)
    elif hook == _RESOLVE:
        for kernel in kernels:
            _check_update_outputs(kernel, "a post_resolve kernel")
    elif hook == _ADD:
        for kernel in kernels:
            if tuple(kernel.spec.outputs) not in _ADD_OUTPUTS:
                raise ValueError(f"kelp: kernel {_dg._kernel_name(kernel.spec.function)}: a "
                                 "velocity_add kernel has the outputs (du, dv) or (du, dv, fail), "
                                 f"got {tuple(kernel.spec.outputs)!r}")
    elif hook == _LOCK:
        for kernel in kernels:
            if tuple(kernel.spec.outputs) not in _LOCK_OUTPUTS:
                raise ValueError(f"kelp: kernel {_dg._kernel_name(kernel.spec.function)}: a "
                                 "velocity_lock kernel has the outputs (alpha) or (alpha, "
                                 f"kh_scale), got {tuple(kernel.spec.outputs)!r}")
    elif hook == _INIT:
        _check_init_outputs(kernels)
    else:
        _dg._check_one_output(kernels, "a vertical velocity term")
    if hook == _INIT:
        outputs = _outputs(kernels, hook)
        doubles = sorted({o for o in outputs if outputs.count(o) > 1})
        if doubles:
            raise ValueError(f"kelp: the init kernels write the properties {doubles} more than "
                             "once; each property has one init kernel")
    return kernels


def _check_init_outputs(kernels: Sequence[BoundKernel]) -> None:
    """The outputs of the init kernels: one property each, or ``(status, reason)`` or
    ``(status, reason, <property>)`` for at most one kernel (the initial status)."""
    setters = []
    for kernel in kernels:
        outputs = tuple(kernel.spec.outputs)
        if _sets_status(kernel) and len(outputs) <= 3:
            setters.append(_dg._kernel_name(kernel.spec.function))
        else:
            _dg._check_one_output((kernel,), "an init kernel")
    if len(setters) > 1:
        raise ValueError(f"kelp: the init kernels {', '.join(setters)} each give the initial "
                         "status; valid: one init kernel with the outputs (status, reason)")


def _check_post_outputs(kernel: BoundKernel) -> None:
    """The outputs of a post_step kernel: a head of :data:`_POST_OUTPUTS`, then property and
    ``mask.<name>`` outputs, each once; ``write_when`` pairs a property output with a mask
    output, one mask per property."""
    name = _dg._kernel_name(kernel.spec.function)
    outputs = tuple(kernel.spec.outputs)
    writes = outputs[_post_head(outputs):]
    if (tuple(outputs[:2]) != _POST_OUTPUTS[1]
            or any(not isinstance(o, str) or o in _POST_OUTPUTS[0] for o in writes)
            or len(set(writes)) != len(writes)):
        raise ValueError(f"kelp: kernel {name}: a post_step kernel has the outputs (status, "
                         f"reason[, z], <writes>...), each write once, got {outputs!r}")
    props, masks = _post_writes(kernel)
    seen = set()
    for entry in tuple(getattr(kernel.spec, "write_when", ()) or ()):
        prop, mask = entry
        if prop not in props or mask not in masks or prop in seen:
            raise ValueError(f"kelp: kernel {name}: write_when entry {tuple(entry)!r}: a "
                             "property output of the kernel with one of its mask outputs, one "
                             "mask per property")
        seen.add(prop)


def _check_update_outputs(kernel: BoundKernel, what: str = "an update_state kernel") -> None:
    """The outputs of an update_state (or post_resolve) kernel: property and ``mask.<name>``
    outputs, at least one, each once; ``write_when`` pairs a property output with a mask
    output, one mask per property."""
    name = _dg._kernel_name(kernel.spec.function)
    outputs = tuple(kernel.spec.outputs)
    if (not outputs or any(not isinstance(o, str) for o in outputs)
            or len(set(outputs)) != len(outputs)):
        raise ValueError(f"kelp: kernel {name}: {what} has the outputs "
                         f"(<writes>...), at least one, each once, got {outputs!r}")
    props, masks = _post_writes(kernel)
    if not props:
        raise ValueError(f"kelp: kernel {name}: {what} writes at least one "
                         f"property, got {outputs!r}")
    seen = set()
    for entry in tuple(getattr(kernel.spec, "write_when", ()) or ()):
        prop, mask = entry
        if prop not in props or mask not in masks or prop in seen:
            raise ValueError(f"kelp: kernel {name}: write_when entry {tuple(entry)!r}: a "
                             "property output of the kernel with one of its mask outputs, one "
                             "mask per property")
        seen.add(prop)


# ---------------------------------------------------------------------------
# The stores of the written properties
# ---------------------------------------------------------------------------


def _int64_names(written: Sequence[Tuple[str, str]]) -> Tuple[str, ...]:
    """The written ``int64`` properties, in the layout's order."""
    return tuple(name for name, dtype in written if dtype == "int64")


def _flag_arguments(written: Sequence[Tuple[str, str]]) -> List[str]:
    """The signature arguments of the guarded casts: ``bad_<j>, badx_<j>`` per written ``int64``
    property (none without one)."""
    return [name for j, (_name, dtype) in enumerate(written) if dtype == "int64"
            for name in (f"bad_{j}", f"badx_{j}")]


def _store_lines(written: Sequence[Tuple[str, str]], prop: str, value: str,
                 also: Sequence[str] = ()) -> List[str]:
    """The lines (not indented) that store the kernel's ``value`` in the array of ``prop``, then
    ``also`` where it was stored: the plain cast, or for an ``int64`` property the guarded one.

    The guard reads ``np.float64(value)``: a raw integer a kernel returns is converted to float64
    at the kernel boundary, so an odd integer above ``2**53`` is rounded before the check
    (``2**53 + 1`` is stored as ``2**53``)."""
    j, dtype = next((j, dtype) for j, (name, dtype) in enumerate(written) if name == prop)
    if dtype != "int64":
        return [f"w_{j}[i] = {_STORE_CAST[dtype]}({value})", *also]
    return [f"v_{j} = np.float64({value})",
            f"if v_{j} == np.floor(v_{j}) and np.abs(v_{j}) <= {INT64_GUARD!r}:",
            f"    w_{j}[i] = np.int64(v_{j})",
            *(f"    {line}" for line in also),
            "else:",
            f"    bad_{j}[i] = 1",
            f"    badx_{j}[i] = v_{j}"]


def _writers_of(kernels: Sequence[BoundKernel], names: Sequence[str]) -> Dict[str, BoundKernel]:
    """The kernel that returns each property of ``names``.

    ``names`` are ``int64`` properties: module resolution refuses two kernels of one hook that
    write the same one.  (Several kernels may write a float property; of those the last one
    would be given.)"""
    return {name: kernel for kernel in kernels for name in names if name in kernel.spec.outputs}


def int64_refused(values: np.ndarray) -> np.ndarray:
    """Where a float64 kernel output is no value of an ``int64`` property: not integral (NaN
    included) or of a magnitude above :data:`INT64_GUARD` (infinities included)."""
    return ~((values == np.floor(values)) & (np.abs(values) <= INT64_GUARD))


def check_int64_flags(kernels_of: Mapping[str, BoundKernel], names: Sequence[str],
                      bad: Sequence[np.ndarray], badx: Sequence[np.ndarray], *, pid_offset: int,
                      g: int, module_of: Optional[Mapping[int, str]] = None) -> None:
    """Stop when a kernel returned a value that an ``int64`` property cannot hold.

    Parameters
    ----------
    kernels_of : mapping of str to BoundKernel
        The kernel that writes each property of ``names``.
    names : sequence of str
        The ``int64`` properties, in the layout's order (init: the kernels' output order).
    bad : sequence of array, one per name
        Non-zero at each particle whose value was refused.
    badx : sequence of float64 array, one per name
        The refused values (read at flagged particles only).
    pid_offset, g : int
        The id of particle 0 and the global step, for the message.
    module_of : mapping of int to str, or None
        Module id -> module name; None: the message gives the id.

    Raises
    ------
    ValueError
        For the smallest flagged particle over all properties (the first of
        ``names`` when two share it), naming the module, the kernel, the
        value, the property, the particle and the step.
    """
    first = None
    for name, flags, values in zip(names, bad, badx):
        slots = np.flatnonzero(flags)
        if slots.size and (first is None or slots[0] < first[0]):
            first = (int(slots[0]), name, float(values[slots[0]]))
    if first is None:
        return
    slot, name, value = first
    kernel = kernels_of[name]
    module = (module_of or {}).get(kernel.module_id, str(kernel.module_id))
    function = getattr(kernel.spec.function, "__name__", repr(kernel.spec.function))
    raise ValueError(f"modules.{module}: the kernel {function} returned {value!r} for the int64 "
                     f"property {name} of particle {int(pid_offset) + slot} at step {int(g)}; "
                     "valid: an integral value with |value| <= 2**53 (round with ops.rint or "
                     "ops.floor)")


def _vocabulary(kernel: BoundKernel, k: int, particle: Sequence[str], constants: Sequence[str],
                scalars: Mapping[str, str], outputs: Sequence[str] = ()) -> Dict[str, str]:
    """The expression of every name ``kernel`` may read in the driver."""
    args = {}
    for j, name in enumerate(particle):
        kind, _, rest = name.partition(":")
        mid, _, role = rest.partition(":")
        if kind in ("field", "field_ok") and role and mid.isdigit():
            # a field sample of the kernel's own module (field_key, field_ok_key)
            if int(mid) == kernel.module_id:
                args[f"{kind}.{role}"] = f"p_{j}[i]"
        else:
            args[name] = f"p_{j}[i]"
    args.update({name: f"o_{j}[i]" for j, name in enumerate(outputs)})
    args.update(scalars)
    for j, key in enumerate(constants):
        mid, _, cname = key.partition(":")
        if int(mid) == kernel.module_id:
            args[_CONST_PREFIX + cname] = f"consts[{j}]"
            args[_CONST_INT_PREFIX + cname] = f"np.int64(consts[{j}])"
    return args


def _reads(kernels: Sequence[BoundKernel], name: str) -> bool:
    return any(name in kernel.spec.inputs for kernel in kernels)


# ---------------------------------------------------------------------------
# The init driver
# ---------------------------------------------------------------------------


def _render_init(kernels: Tuple[BoundKernel, ...], particle: Tuple[str, ...],
                 constants: Tuple[str, ...], closure: Sequence[str]) -> str:
    outputs = _outputs(kernels, _INIT)
    lines = _dg._render_header(kernels, closure, generator=_GENERATOR)
    # the two code arrays only when a kernel gives the initial status: every other text stays
    # as it was
    codes = ["out_status", "out_reason"] if any(_sets_status(k) for k in kernels) else []
    signature = (["mask", "pid_offset", "kernel_seed", "release_g", "g", "real_id", "t", "dt",
                  "time_dir", "consts"] + [f"p_{j}" for j in range(len(particle))]
                 + [f"o_{j}" for j in range(len(outputs))] + codes)
    lines += [
        "",
        "@njit(parallel=True, cache=True)",
        f"def drive({', '.join(signature)}):",
        "    for i in prange(mask.shape[0]):",
        "        if mask[i]:",
        "            pid = np.uint64(pid_offset) + np.uint64(i)",
    ]
    if _reads(kernels, "age"):
        lines.append("            age = (np.float64(g) - np.float64(release_g[i])) * dt")
    for k, kernel in enumerate(kernels):
        scalars = {"t": "t", "age": "age", "dt": "dt", "time_dir": "time_dir", "pid": "pid",
                   "release_g": "release_g[i]", "g": "g", "seed": f"kernel_seed[{k}]",
                   "real_id": "real_id", "module_id": f"np.uint64({kernel.module_id})"}
        args = _vocabulary(kernel, k, particle, constants, scalars, outputs)
        call = _dg.render_call(kernel, k, args)
        props = _init_props(kernel)
        if not _sets_status(kernel):
            lines.append(f"            o_{outputs.index(props[0])}[i] = {call}")
            continue
        values = [f"x_{k}"] if props else []
        lines += [f"            {', '.join([f's_{k}', f'r_{k}'] + values)} = {call}",
                  f"            out_status[i] = np.int8(s_{k})",
                  f"            out_reason[i] = np.int8(r_{k})"]
        if props:
            lines.append(f"            o_{outputs.index(props[0])}[i] = x_{k}")
    lines += ["    return 0", ""]
    return "\n".join(lines)


def render_init_driver(kernels: Sequence[BoundKernel], layout: HookLayout) -> str:
    """The Python source of the init driver of ``kernels``.

    ``drive(mask, pid_offset, kernel_seed, release_g, g, real_id, t, dt,
    time_dir, consts, <particle arrays>, <output arrays>[, out_status,
    out_reason])``: for each ``i`` with ``mask[i]``, each kernel (in the
    given order) writes its property's output array ``o_j[i]``.  The one
    kernel whose outputs start with ``(status, reason)`` (a module that
    writes ``status.initial``) writes both codes, cast to int8, into
    ``out_status[i]`` and ``out_reason[i]`` (the two arrays are arguments
    only then) and its property, when it has a third output.  Inputs: ``t``, ``dt``, ``time_dir``, ``g``, ``real_id``
    (scalars), ``age = (g - release_g[i])·dt``, ``pid = pid_offset + i``,
    ``release_g[i]``, ``seed`` (``kernel_seed[k]``), ``module_id`` (the bound
    id), the layout's arrays, an init kernel's output (``o_j[i]``) and the
    kernel's module constants (``consts[j]``).  The text is deterministic.

    Raises
    ------
    ValueError
        A kernel without exactly one output (other than ``(status,
        reason[, <property>])``), two kernels giving the initial status, two
        kernels writing one property, an unknown input (the message lists the valid ones), a
        layout name that is reserved, written by an init kernel or repeated,
        or a value the code walk refuses.
    """
    kernels = _check_terms(kernels, _INIT)
    if not kernels:
        raise ValueError("kelp: no init kernel: the init driver needs at least one")
    particle, constants = _check_layout(layout, _INIT, _outputs(kernels, _INIT))
    closure = _dg.kernel_closure([kernel.spec.function for kernel in kernels])
    return _render_init(kernels, particle, constants, closure)


# ---------------------------------------------------------------------------
# The column driver
# ---------------------------------------------------------------------------

_COLUMN_SIGNATURE = ("alive", "z_in", "z_bot", "nn", "release_g", "pid_offset", "seed", "real_id",
                     "g", "t_n", "time_dir", "dt", "dt_sub", "n_sub", "kick", "zlevel", "has_field",
                     "az_field", "az_const", "z_levels", "z_top", "top_status",
                     "top_reason", "top_stop", "bot_status", "bot_reason", "bot_stop", "consts")


#: the kick in a field ``A_z``: with layers at rest, and with moving ones on the axis at rest (the
#: expressions of :func:`kelp.numerics.diffusion._loop_az_kick_sub_steps`)
_FIELD_KICK = (
    "                        z_refl = az_field_kick(z, z_top, zb, az_field, z_levels, nn[i],",
    "                                               dt_sub, seed, real_id, pid, g, k)")
_FIELD_KICK_TOPS = tuple(line.replace("z_top", "zt") for line in _FIELD_KICK)
_FIELD_KICK_MOVING = (
    "                        js = stretch[i]",
    "                        z_refl = js * az_field_kick(z / js, z_top, zb / js, az_field, z_levels,",
    "                                                    nn[i], dt_sub / (js * js), seed, real_id,",
    "                                                    pid, g, k)",
    "                        z_refl = min(max(z_refl, z_top), zb)")


def _render_column(terms: Tuple[BoundKernel, ...], particle: Tuple[str, ...],
                   constants: Tuple[str, ...], closure: Sequence[str],
                   stretch: bool = False, tops: bool = False) -> str:
    if stretch and tops:
        raise ValueError("kelp: tops and stretch: one driver takes one of them")
    lines = _dg._render_header(terms, closure, generator=_GENERATOR, imports=(
        "import math",
        "from kelp.numerics.diffusion import _standard_normal, az_field_kick, reflect_depth",
    ))
    # the solar time argument only for terms that read it: every other text stays as it was
    solar = ["n_j"] if _reads(terms, "n_j2000") else []
    moving = ["stretch"] if stretch else []
    # under ice shelves: the top of the particle's water in place of the surface
    ice = ["tops"] if tops else []
    top = "zt" if tops else "z_top"
    kick = _FIELD_KICK_MOVING if stretch else _FIELD_KICK_TOPS if tops else _FIELD_KICK
    signature = (list(_COLUMN_SIGNATURE) + solar + moving + ice
                 + [f"p_{j}" for j in range(len(particle))]
                 + ["z_out", "out_status", "out_reason"])
    lines += [
        "",
        "@njit(parallel=True, cache=True)",
        f"def drive({', '.join(signature)}):",
        "    for i in prange(z_in.shape[0]):",
        "        out_status[i] = 0",
        "        out_reason[i] = 0",
        "        z = z_in[i]",
        "        if alive[i]:",
        "            pid = np.uint64(pid_offset) + np.uint64(i)",
        "            zb = z_bot[i]",
        *(["            zt = tops[i]"] if tops else []),
        "            for k in range(n_sub):",
        "                if kick:",
        "                    if zlevel and has_field:",
        *kick,
        "                    else:",
        "                        xi = _standard_normal(seed, real_id, pid, g,",
        "                                              (np.uint64(k) << np.uint64(32))",
        "                                              | np.uint64(1))",
        "                        z_refl = reflect_depth(z + math.sqrt(2.0 * az_const * dt_sub) * xi,",
        f"                                               {top}, zb)",
        "                else:",
        "                    z_refl = z",
    ]
    if not terms:
        lines.append("                z = z_refl")
    else:
        if _reads(terms, "t"):
            lines.append("                t_k = t_n + (k * dt_sub) * time_dir")
        if _reads(terms, "age"):
            lines.append("                age_k = (np.float64(g) - np.float64(release_g[i])) * dt"
                         " + k * dt_sub")
        scalars = {"t": "t_k", "age": "age_k", "dt": "dt", "time_dir": "time_dir",
                   "z_refl": "z_refl", "dt_sub": "dt_sub", "sub_step": "np.uint64(k)",
                   "z_top": top, "z_bot": "zb", "n_j2000": "n_j[k]"}
        calls = [_dg.render_call(term, k, _vocabulary(term, k, particle, constants, scalars))
                 for k, term in enumerate(terms)]
        lines.append(f"                w_col = {' + '.join(calls)}")
        lines += [
            "                z_next = z_refl + w_col * dt_sub",
            f"                if z_next < {top}:",
            f"                    z = {top}",
            # at the base of the ice there is no outcome: the particle goes on
            f"                    if top_stop{' and zt <= z_top' if tops else ''}:",
            "                        out_status[i] = top_status",
            "                        out_reason[i] = top_reason",
            "                        break",
            "                elif z_next > zb:",
            "                    z = zb",
            "                    if bot_stop:",
            "                        out_status[i] = bot_status",
            "                        out_reason[i] = bot_reason",
            "                        break",
            "                else:",
            "                    z = z_next",
        ]
    lines += ["        z_out[i] = z", "    return 0", ""]
    return "\n".join(lines)


def render_column_driver(terms: Sequence[BoundKernel], layout: HookLayout, *,
                         stretch: bool = False, tops: bool = False) -> str:
    """The Python source of the column driver of ``terms`` (none: the kick only).

    ``drive(<the column arguments>, [n_j,] [stretch,] [tops,] <particle arrays>,
    z_out, out_status, out_reason)``; see the module docstring for one sub-step.
    ``stretch`` True: a run with an ``A_z`` field on moving layers or on a sigma mesh, whose kick
    is made on the axis at rest; only then the argument ``stretch`` exists.
    ``tops`` True: a run with particles below the base of an ice shelf; the column of each begins
    at ``tops[i]``, and the outcome of the surface holds where that is not below ``z_top``.
    Term inputs: ``t`` (``t_n + (k·dt_sub)·time_dir``), ``age`` (``(g -
    release_g[i])·dt + k·dt_sub``), ``dt``, ``time_dir``, ``z_refl``,
    ``dt_sub``, ``sub_step`` (``k``), ``z_top``, ``z_bot`` (the particle's
    bed), ``n_j2000`` (``n_j[k]``; the argument ``n_j`` exists only when a
    term reads it), the layout's arrays (``lon_geo``, ``lat_geo`` among
    them) and the term's module constants.  The text is deterministic.

    Raises
    ------
    ValueError
        A term without exactly one output, an unknown input (the message
        lists the valid ones), a reserved or repeated layout name, or a value
        the code walk refuses.
    """
    terms = _check_terms(terms, _COLUMN)
    particle, constants = _check_layout(layout, _COLUMN, ())
    closure = _dg.kernel_closure([term.spec.function for term in terms])
    return _render_column(terms, particle, constants, closure, stretch, tops)


# ---------------------------------------------------------------------------
# The post_step driver
# ---------------------------------------------------------------------------

_POST_SIGNATURE = ("mask", "status0", "reason0", "status", "reason", "z_top", "z_bot", "release_g",
                   "pid_offset", "kernel_seed", "g", "real_id", "t", "dt", "time_dir", "consts")


def _render_post(kernels: Tuple[BoundKernel, ...], particle: Tuple[str, ...],
                 constants: Tuple[str, ...], closure: Sequence[str],
                 written: Tuple[Tuple[str, str], ...] = (), tops: bool = False) -> str:
    lines = _dg._render_header(kernels, closure, generator=_GENERATOR)
    outputs = [f"{name}_{k}" for k in range(len(kernels))
               for name in ("out_status", "out_reason", "out_z")]
    # the calendar scalars and the written arrays only for kernels that read or write them:
    # every other text stays as it was
    calendar = list(_CALENDAR) if any(_reads(kernels, c) for c in _CALENDAR) else []
    ice = ["tops"] if tops else []
    signature = (list(_POST_SIGNATURE) + calendar + ice + [f"p_{j}" for j in range(len(particle))]
                 + outputs + [f"w_{j}" for j in range(len(written))] + _flag_arguments(written))
    lines += [
        "",
        "@njit(parallel=True, cache=True)",
        f"def drive({', '.join(signature)}):",
        "    for i in prange(mask.shape[0]):",
    ]
    for k in range(len(kernels)):
        lines += [f"        out_status_{k}[i] = 0",
                  f"        out_reason_{k}[i] = 0",
                  f"        out_z_{k}[i] = np.nan"]
    lines += [
        "        if mask[i]:",
        "            pid = np.uint64(pid_offset) + np.uint64(i)",
        *(["            zt = tops[i]"] if tops else []),
    ]
    if _reads(kernels, "age"):
        lines.append("            age = (np.float64(g) - np.float64(release_g[i])) * dt")
    for k, kernel in enumerate(kernels):
        scalars = {"t": "t", "age": "age", "dt": "dt", "time_dir": "time_dir", "pid": "pid",
                   "release_g": "release_g[i]", "g": "g", "seed": f"kernel_seed[{k}]",
                   "real_id": "real_id", "module_id": f"np.uint64({kernel.module_id})",
                   "z_top": "zt" if tops else "z_top", "z_bot": "z_bot[i]", "status0": "status0[i]",
                   "reason0": "reason0[i]", "status": "status[i]", "reason": "reason[i]"}
        if calendar:
            scalars.update({c: c for c in _CALENDAR})
        call = _dg.render_call(kernel, k, _vocabulary(kernel, k, particle, constants, scalars))
        outs = tuple(kernel.spec.outputs)
        head = _post_head(outs)
        writes = outs[head:]
        values = {o: f"x_{k}_{j}" for j, o in enumerate(writes)}
        targets = [f"s_{k}", f"r_{k}"] + ([f"z_{k}"] if head == 3 else []) + list(values.values())
        lines += [f"            {', '.join(targets)} = {call}",
                  f"            out_status_{k}[i] = np.int8(s_{k})",
                  f"            out_reason_{k}[i] = np.int8(r_{k})"]
        if head == 3:
            lines += [f"            if out_status_{k}[i] != 0:",
                      f"                out_z_{k}[i] = z_{k}"]
        masks = dict(tuple(e) for e in (getattr(kernel.spec, "write_when", ()) or ()))
        for o in writes:
            if o.startswith(_MASK_PREFIX):
                continue
            body = _store_lines(written, o, values[o])
            if o in masks:
                lines.append(f"            if {values[masks[o]]} != 0:")
                lines += [f"                {b}" for b in body]
            else:
                lines += [f"            {b}" for b in body]
    lines += ["    return 0", ""]
    return "\n".join(lines)


def render_post_driver(kernels: Sequence[BoundKernel], layout: HookLayout, *,
                       tops: bool = False) -> str:
    """The Python source of the post_step driver of ``kernels``.

    ``drive(mask, status0, reason0, status, reason, z_top, z_bot, release_g,
    pid_offset, kernel_seed, g, real_id, t, dt, time_dir, consts, [cal_md0,
    cal_md, cal_dyear,] [tops,] <particle arrays>, out_status_0, out_reason_0, out_z_0,
    ..., [w_0, ...,] [bad_j, badx_j, ...])`` (three output arrays per kernel,
    in the given order; the calendar scalars only when a kernel reads one, one
    in/out array ``w_j`` per written property of ``layout.written`` and the
    flag arrays of the guarded cast per written ``int64`` property): for each ``i``,
    every output is first ``(0, 0, NaN)``; with ``mask[i]``, kernel ``k``
    returns its proposal, both codes are cast to int8 and the depth is
    written where the status is not 0, then each property value it returns is
    cast to the property's dtype and stored where its write mask is non-zero
    (always without a mask).  Inputs: ``t``, ``dt``, ``time_dir``, ``g``,
    ``real_id``, ``z_top`` (scalars), ``cal_md0``, ``cal_md``, ``cal_dyear``
    (scalars), ``age = (g - release_g[i])·dt``, ``pid = pid_offset + i``,
    ``release_g[i]``, ``seed`` (``kernel_seed[k]``), ``module_id`` (the bound
    id), ``z_bot[i]``, ``status0[i]``, ``reason0[i]``, ``status[i]``,
    ``reason[i]``, the layout's arrays and the kernel's module constants
    (``consts[j]``).  With ``tops`` (as :func:`render_column_driver`)
    ``z_top`` is ``tops[i]``.  The text is deterministic.

    Raises
    ------
    ValueError
        No kernel, a kernel whose outputs are not ``(status, reason[, z],
        <writes>...)``, an unknown input (the message lists the valid ones),
        a layout name that is reserved or repeated, written properties that
        are not those the kernels write, or a value the code walk refuses.
    """
    kernels = _check_terms(kernels, _POST)
    if not kernels:
        raise ValueError("kelp: no post_step kernel: the post_step driver needs at least one")
    particle, constants = _check_layout(layout, _POST, ())
    written = _check_written(kernels, layout)
    closure = _dg.kernel_closure([kernel.spec.function for kernel in kernels])
    return _render_post(kernels, particle, constants, closure, written, tops)


# ---------------------------------------------------------------------------
# The update_state driver
# ---------------------------------------------------------------------------

_UPDATE_SIGNATURE = ("status", "release_g", "pid_offset", "kernel_seed", "g", "real_id", "t",
                     "dt", "time_dir", "consts")


def _status_codes(kernel: BoundKernel) -> Tuple[int, ...]:
    """The status codes an update_state kernel runs on (``KernelSpec.statuses``, names)."""
    from kelp.api import ParticleStatus
    names = tuple(getattr(kernel.spec, "statuses", ("ALIVE",)) or ("ALIVE",))
    codes = []
    for name in names:
        try:
            codes.append(int(ParticleStatus[str(name)]))
        except KeyError:
            raise ValueError(f"kelp: kernel {_dg._kernel_name(kernel.spec.function)}: status "
                             f"{name!r} is not a ParticleStatus name") from None
    return tuple(codes)


def _render_update(kernels: Tuple[BoundKernel, ...], particle: Tuple[str, ...],
                   constants: Tuple[str, ...], closure: Sequence[str],
                   written: Tuple[Tuple[str, str], ...] = (),
                   stored: Tuple[str, ...] = ()) -> str:
    lines = _dg._render_header(kernels, closure, generator=_GENERATOR)
    solar = ["n_j"] if _reads(kernels, "n_j2000") else []
    flag = {name: f"s_{j}" for j, name in enumerate(stored)}
    signature = (list(_UPDATE_SIGNATURE) + solar + [f"p_{j}" for j in range(len(particle))]
                 + [f"w_{j}" for j in range(len(written))] + _flag_arguments(written)
                 + [f"s_{j}" for j in range(len(stored))])
    lines += [
        "",
        "@njit(parallel=True, cache=True)",
        f"def drive({', '.join(signature)}):",
        "    for i in prange(status.shape[0]):",
        "        st = status[i]",
        "        pid = np.uint64(pid_offset) + np.uint64(i)",
    ]
    if _reads(kernels, "age"):
        lines.append("        age = (np.float64(g) - np.float64(release_g[i])) * dt")
    for k, kernel in enumerate(kernels):
        scalars = {"t": "t", "age": "age", "dt": "dt", "time_dir": "time_dir", "pid": "pid",
                   "release_g": "release_g[i]", "g": "g", "seed": f"kernel_seed[{k}]",
                   "real_id": "real_id", "module_id": f"np.uint64({kernel.module_id})",
                   "status": "st", "n_j2000": "n_j"}
        call = _dg.render_call(kernel, k, _vocabulary(kernel, k, particle, constants, scalars))
        outs = tuple(kernel.spec.outputs)
        values = {o: f"x_{k}_{j}" for j, o in enumerate(outs)}
        condition = " or ".join(f"st == {c}" for c in _status_codes(kernel))
        lines += [f"        if {condition}:",
                  f"            {', '.join(values.values())} = {call}"]
        masks = dict(tuple(e) for e in (getattr(kernel.spec, "write_when", ()) or ()))
        for o in outs:
            if o.startswith(_MASK_PREFIX):
                continue
            body = _store_lines(written, o, values[o],
                                [f"{flag[o]}[i] = 1"] if o in flag else ())
            if o in masks:
                lines.append(f"            if {values[masks[o]]} != 0:")
                lines += [f"                {b}" for b in body]
            else:
                lines += [f"            {b}" for b in body]
    lines += ["    return 0", ""]
    return "\n".join(lines)


def render_update_driver(kernels: Sequence[BoundKernel], layout: HookLayout) -> str:
    """The Python source of the update_state driver of ``kernels``.

    ``drive(status, release_g, pid_offset, kernel_seed, g, real_id, t, dt,
    time_dir, consts, [n_j,] <particle arrays>, w_0, ..., [bad_j, badx_j, ...,]
    s_0, ...)`` (the solar time argument ``n_j`` only when a kernel reads
    ``n_j2000``; one in/out array ``w_j`` per written property of
    ``layout.written``, the flag arrays of the guarded cast per written
    ``int64`` property and one uint8 flag array ``s_j`` per property of
    ``layout.stored``): for each
    ``i``, kernel ``k`` (in the given order) runs when ``status[i]`` is one of
    its statuses; each property value it returns is cast to the property's
    dtype and stored where its write mask is non-zero (always without a
    mask), with ``s_j[i] = 1`` for a stored-flag property.  Inputs: ``t``,
    ``dt``, ``time_dir``, ``g``, ``real_id`` (scalars), ``n_j2000``
    (``n_j``), ``status`` (``status[i]``), ``age = (g - release_g[i])·dt``,
    ``pid = pid_offset + i``, ``release_g[i]``, ``seed`` (``kernel_seed[k]``),
    ``module_id`` (the bound id), the layout's arrays and the kernel's module
    constants (``consts[j]``).  The text is deterministic.

    Raises
    ------
    ValueError
        No kernel, a kernel without a property output or with an output
        given twice, an unknown input (the message lists the valid ones), a
        layout name that is reserved or repeated, written properties that
        are not those the kernels write, or a value the code walk refuses.
    """
    kernels = _check_terms(kernels, _UPDATE)
    if not kernels:
        raise ValueError("kelp: no update_state kernel: the update_state driver needs at least "
                         "one")
    particle, constants = _check_layout(layout, _UPDATE, ())
    written = _check_written(kernels, layout)
    closure = _dg.kernel_closure([kernel.spec.function for kernel in kernels])
    return _render_update(kernels, particle, constants, closure, written,
                          tuple(layout.stored))


# ---------------------------------------------------------------------------
# The velocity_add driver
# ---------------------------------------------------------------------------

_ADD_SIGNATURE = ("mask", "t", "dt", "time_dir", "stage", "c_stage", "age", "lon", "lat", "z",
                  "lon_geo", "lat_geo", "u_base", "v_base", "status", "consts")


def _render_add(kernels: Tuple[BoundKernel, ...], particle: Tuple[str, ...],
                constants: Tuple[str, ...], closure: Sequence[str]) -> str:
    kernel = kernels[0]
    lines = _dg._render_header(kernels, closure, generator=_GENERATOR)
    signature = (list(_ADD_SIGNATURE) + [f"p_{j}" for j in range(len(particle))]
                 + ["du_out", "dv_out", "fail_out"])
    scalars = {"t": "t", "dt": "dt", "time_dir": "time_dir", "stage": "stage",
               "c_stage": "c_stage", "age": "age[i]", "lon": "lon[i]", "lat": "lat[i]",
               "z": "z[i]", "lon_geo": "lon_geo[i]", "lat_geo": "lat_geo[i]",
               "u_base": "u_base[i]", "v_base": "v_base[i]", "status": "status[i]"}
    call = _dg.render_call(kernel, 0, _vocabulary(kernel, 0, particle, constants, scalars))
    fail = len(kernel.spec.outputs) == 3
    lines += [
        "",
        "@njit(parallel=True, cache=True)",
        f"def drive({', '.join(signature)}):",
        "    for i in prange(mask.shape[0]):",
        "        du_out[i] = 0.0",
        "        dv_out[i] = 0.0",
        "        fail_out[i] = 0",
        "        if mask[i]:",
    ]
    if fail:
        lines += [f"            du, dv, f = {call}",
                  "            if f != 0:",
                  "                fail_out[i] = 1"]
    else:
        lines.append(f"            du, dv = {call}")
    lines += ["            du_out[i] = du",
              "            dv_out[i] = dv",
              "    return 0", ""]
    return "\n".join(lines)


def render_add_driver(kernels: Sequence[BoundKernel], layout: HookLayout) -> str:
    """The Python source of the driver of one ``velocity_add`` kernel.

    ``drive(mask, t, dt, time_dir, stage, c_stage, age, lon, lat, z, lon_geo,
    lat_geo, u_base, v_base, status, consts, <particle arrays>, du_out,
    dv_out, fail_out)``: for each ``i``, ``du_out[i] = dv_out[i] = 0.0`` and
    ``fail_out[i] = 0``; with ``mask[i]`` the kernel's ``(du, dv[, fail])``
    is stored, ``fail_out[i] = 1`` where the kernel's ``fail`` is not 0.
    Inputs: ``t``, ``dt``, ``time_dir``, ``stage``, ``c_stage`` (scalars),
    ``age``, ``lon``, ``lat``, ``z``, ``lon_geo``, ``lat_geo``, ``u_base``,
    ``v_base``, ``status`` (float64 arrays, element ``i``), the layout's
    arrays (properties, ``field.<v>`` / ``field_ok.<v>`` of the kernel's own
    module under :func:`field_key` / :func:`field_ok_key`) and the kernel's
    module constants (``consts[j]``).  One kernel per driver; the text is
    deterministic.

    Raises
    ------
    ValueError
        Not exactly one kernel, outputs other than ``(du, dv)`` or ``(du, dv,
        fail)``, an unknown input (the message lists the valid ones), a
        reserved or repeated layout name, or a value the code walk refuses.
    """
    kernels = _check_add_kernels(kernels)
    particle, constants = _check_layout(layout, _ADD, ())
    closure = _dg.kernel_closure([kernel.spec.function for kernel in kernels])
    return _render_add(kernels, particle, constants, closure)


def _check_add_kernels(kernels) -> Tuple[BoundKernel, ...]:
    kernels = _check_terms(kernels, _ADD)
    if len(kernels) != 1:
        raise ValueError(f"kelp: a velocity_add driver has one kernel (one driver per module "
                         f"kernel), got {len(kernels)}")
    return kernels


# ---------------------------------------------------------------------------
# The post_resolve driver
# ---------------------------------------------------------------------------

_RESOLVE_SIGNATURE = ("mask", "status_base", "reason_base", "status0", "reason0", "status",
                      "reason", "release_g", "pid_offset", "kernel_seed", "g", "real_id", "t",
                      "dt", "time_dir", "consts")


def _render_resolve(kernels: Tuple[BoundKernel, ...], particle: Tuple[str, ...],
                    constants: Tuple[str, ...], closure: Sequence[str],
                    written: Tuple[Tuple[str, str], ...] = ()) -> str:
    lines = _dg._render_header(kernels, closure, generator=_GENERATOR)
    signature = (list(_RESOLVE_SIGNATURE) + [f"p_{j}" for j in range(len(particle))]
                 + [f"w_{j}" for j in range(len(written))] + _flag_arguments(written))
    lines += [
        "",
        "@njit(parallel=True, cache=True)",
        f"def drive({', '.join(signature)}):",
        "    for i in prange(mask.shape[0]):",
        "        if mask[i]:",
        "            pid = np.uint64(pid_offset) + np.uint64(i)",
    ]
    for k, kernel in enumerate(kernels):
        scalars = {"t": "t", "dt": "dt", "time_dir": "time_dir", "pid": "pid",
                   "release_g": "release_g[i]", "g": "g", "seed": f"kernel_seed[{k}]",
                   "real_id": "real_id", "module_id": f"np.uint64({kernel.module_id})",
                   "status_base": "status_base[i]", "reason_base": "reason_base[i]",
                   "status0": "status0[i]", "reason0": "reason0[i]", "status": "status[i]",
                   "reason": "reason[i]"}
        call = _dg.render_call(kernel, k, _vocabulary(kernel, k, particle, constants, scalars))
        outs = tuple(kernel.spec.outputs)
        values = {o: f"x_{k}_{j}" for j, o in enumerate(outs)}
        lines.append(f"            {', '.join(values.values())} = {call}")
        masks = dict(tuple(e) for e in (getattr(kernel.spec, "write_when", ()) or ()))
        for o in outs:
            if o.startswith(_MASK_PREFIX):
                continue
            body = _store_lines(written, o, values[o])
            if o in masks:
                lines.append(f"            if {values[masks[o]]} != 0:")
                lines += [f"                {b}" for b in body]
            else:
                lines += [f"            {b}" for b in body]
    lines += ["    return 0", ""]
    return "\n".join(lines)


def render_resolve_driver(kernels: Sequence[BoundKernel], layout: HookLayout) -> str:
    """The Python source of the post_resolve driver of ``kernels``.

    ``drive(mask, status_base, reason_base, status0, reason0, status, reason,
    release_g, pid_offset, kernel_seed, g, real_id, t, dt, time_dir, consts,
    <particle arrays>, w_0, ..., [bad_j, badx_j, ...])`` (one in/out array
    ``w_j`` per written property of ``layout.written`` and the flag arrays of
    the guarded cast per written ``int64`` property): for each ``i`` with ``mask[i]``, kernel
    ``k`` (in the given order) returns the values of its outputs; each
    property value is cast to the property's dtype and stored where its write
    mask is non-zero (always without a mask).  Outside the mask nothing is
    called and nothing stored.  Inputs: ``t``, ``dt``, ``time_dir``, ``g``,
    ``real_id`` (scalars), ``pid = pid_offset + i``, ``release_g[i]``,
    ``seed`` (``kernel_seed[k]``), ``module_id`` (the bound id),
    ``status_base[i]``, ``reason_base[i]``, ``status0[i]``, ``reason0[i]``,
    ``status[i]``, ``reason[i]``, the layout's arrays and the kernel's module
    constants (``consts[j]``).  The text is deterministic.

    Raises
    ------
    ValueError
        No kernel, a kernel without a property output or with an output
        given twice, an unknown input (the message lists the valid ones), a
        layout name that is reserved or repeated, written properties that
        are not those the kernels write, or a value the code walk refuses.
    """
    kernels = _check_terms(kernels, _RESOLVE)
    if not kernels:
        raise ValueError("kelp: no post_resolve kernel: the post_resolve driver needs at "
                         "least one")
    particle, constants = _check_layout(layout, _RESOLVE, ())
    written = _check_written(kernels, layout)
    closure = _dg.kernel_closure([kernel.spec.function for kernel in kernels])
    return _render_resolve(kernels, particle, constants, closure, written)


# ---------------------------------------------------------------------------
# The velocity_lock driver
# ---------------------------------------------------------------------------

_LOCK_SIGNATURE = ("mask", "status", "reason", "release_g", "pid_offset", "g", "real_id", "t",
                   "dt", "time_dir", "consts")


def _render_lock(kernels: Tuple[BoundKernel, ...], particle: Tuple[str, ...],
                 constants: Tuple[str, ...], closure: Sequence[str]) -> str:
    kernel = kernels[0]
    kh = len(kernel.spec.outputs) == 2
    lines = _dg._render_header(kernels, closure, generator=_GENERATOR)
    signature = (list(_LOCK_SIGNATURE) + [f"p_{j}" for j in range(len(particle))]
                 + ["alpha_out"] + (["kh_out"] if kh else []))
    scalars = {"t": "t", "g": "g", "dt": "dt", "time_dir": "time_dir", "pid": "pid",
               "release_g": "release_g[i]", "real_id": "real_id",
               "module_id": f"np.uint64({kernel.module_id})", "status": "status[i]",
               "reason": "reason[i]"}
    call = _dg.render_call(kernel, 0, _vocabulary(kernel, 0, particle, constants, scalars))
    lines += [
        "",
        "@njit(parallel=True, cache=True)",
        f"def drive({', '.join(signature)}):",
        "    for i in prange(mask.shape[0]):",
        "        alpha_out[i] = 0.0",
    ]
    if kh:
        lines.append("        kh_out[i] = 0.0")
    lines += ["        if mask[i]:",
              "            pid = np.uint64(pid_offset) + np.uint64(i)"]
    if kh:
        lines += [f"            a, k = {call}",
                  "            alpha_out[i] = np.float64(a)",
                  "            kh_out[i] = np.float64(k)"]
    else:
        lines += [f"            a = {call}",
                  "            alpha_out[i] = np.float64(a)"]
    lines += ["    return 0", ""]
    return "\n".join(lines)


def render_lock_driver(kernels: Sequence[BoundKernel], layout: HookLayout) -> str:
    """The Python source of the driver of the ``velocity_lock`` kernel of a run.

    ``drive(mask, status, reason, release_g, pid_offset, g, real_id, t, dt,
    time_dir, consts, <particle arrays>, alpha_out[, kh_out])``: for each
    ``i``, ``alpha_out[i] = 0.0`` (and ``kh_out[i] = 0.0``); with ``mask[i]``
    the kernel's ``alpha`` (and ``kh_scale``) as float64.  Inputs: ``t``,
    ``g``, ``dt``, ``time_dir``, ``real_id`` (scalars), ``pid = pid_offset +
    i``, ``release_g[i]``, ``module_id`` (the bound id), ``status[i]``,
    ``reason[i]``, the layout's arrays (properties) and the kernel's module
    constants (``consts[j]``).  One kernel per driver; the text is
    deterministic.

    Raises
    ------
    ValueError
        Not exactly one kernel, outputs other than ``(alpha)`` or ``(alpha,
        kh_scale)``, an unknown input (the message lists the valid ones), a
        reserved or repeated layout name, or a value the code walk refuses.
    """
    kernels = _check_lock_kernels(kernels)
    particle, constants = _check_layout(layout, _LOCK, ())
    closure = _dg.kernel_closure([kernel.spec.function for kernel in kernels])
    return _render_lock(kernels, particle, constants, closure)


_FIELD_LOCK_SIGNATURE = ("mask", "status", "reason", "lon", "lat", "z", "lock_conc",
                         "lock_conc_ok", "lock_uv_ok", "release_g", "pid_offset", "g", "real_id",
                         "t", "stage", "c_stage", "dt", "time_dir", "consts")
#: the per-particle arrays of that signature (the kernel reads element ``i``)
_FIELD_LOCK_ARRAYS = ("status", "reason", "lon", "lat", "z", "lock_conc", "lock_conc_ok",
                      "lock_uv_ok", "release_g")
#: its scalars (the kernel reads them as they are)
_FIELD_LOCK_SCALARS = ("t", "stage", "c_stage", "dt", "time_dir", "g", "real_id")


def _render_field_lock(kernels: Tuple[BoundKernel, ...], particle: Tuple[str, ...],
                       constants: Tuple[str, ...], closure: Sequence[str]) -> str:
    kernel = kernels[0]
    lines = _dg._render_header(kernels, closure, generator=_GENERATOR)
    signature = (list(_FIELD_LOCK_SIGNATURE) + [f"p_{j}" for j in range(len(particle))]
                 + ["alpha_out"])
    scalars = {name: name for name in _FIELD_LOCK_SCALARS}
    scalars.update({name: f"{name}[i]" for name in _FIELD_LOCK_ARRAYS})
    scalars.update({"pid": "pid", "module_id": f"np.uint64({kernel.module_id})"})
    call = _dg.render_call(kernel, 0, _vocabulary(kernel, 0, particle, constants, scalars))
    lines += [
        "",
        "@njit(parallel=True, cache=True)",
        f"def drive({', '.join(signature)}):",
        "    for i in prange(mask.shape[0]):",
        "        alpha_out[i] = 0.0",
        "        if mask[i]:",
        "            pid = np.uint64(pid_offset) + np.uint64(i)",
        f"            a = {call}",
        "            alpha_out[i] = np.float64(a)",
        "    return 0",
        "",
    ]
    return "\n".join(lines)


def render_field_lock_driver(kernels: Sequence[BoundKernel], layout: HookLayout) -> str:
    """The Python source of the driver of the ``velocity_lock`` kernel of a run, kind
    ``field`` (one call per integrator stage).

    ``drive(mask, status, reason, lon, lat, z, lock_conc, lock_conc_ok,
    lock_uv_ok, release_g, pid_offset, g, real_id, t, stage, c_stage, dt,
    time_dir, consts, <particle arrays>, alpha_out)``: for each ``i``,
    ``alpha_out[i] = 0.0``; with ``mask[i]`` the kernel's ``alpha`` as
    float64.  Inputs: the scalars, ``pid = pid_offset + i``, ``module_id``
    (the bound id), element ``i`` of the named arrays, the layout's arrays
    (properties) and the kernel's module constants (``consts[j]``).  One
    kernel per driver; the text is deterministic.

    Raises
    ------
    ValueError
        Not exactly one kernel, outputs other than ``(alpha)``, an unknown
        input (the message lists the valid ones), a reserved or repeated
        layout name, or a value the code walk refuses.
    """
    kernels = _check_field_lock_kernels(kernels)
    particle, constants = _check_layout(layout, _LOCK, ())
    closure = _dg.kernel_closure([kernel.spec.function for kernel in kernels])
    return _render_field_lock(kernels, particle, constants, closure)


def _check_field_lock_kernels(kernels) -> Tuple[BoundKernel, ...]:
    kernels = _check_lock_kernels(kernels)
    if tuple(kernels[0].spec.outputs) != ("alpha",):
        raise ValueError(f"kelp: kernel {_dg._kernel_name(kernels[0].spec.function)}: a "
                         "velocity_lock kernel of kind field has the output (alpha), got "
                         f"{tuple(kernels[0].spec.outputs)!r}")
    return kernels


def _check_lock_kernels(kernels) -> Tuple[BoundKernel, ...]:
    kernels = _check_terms(kernels, _LOCK)
    if len(kernels) != 1:
        raise ValueError(f"kelp: a velocity_lock driver has one kernel (one lock per run), got "
                         f"{len(kernels)}")
    return kernels


# ---------------------------------------------------------------------------
# The driver classes
# ---------------------------------------------------------------------------


class _HookDriver:
    """The build shared by the drivers: one walk (closure and fingerprint), the
    rendered source, the file in ``folder`` (default: ``generated_dir()``)."""
    _kind = ""

    def _build(self, kernels, layout, render, hook, folder) -> None:
        self.kernels = _check_terms(kernels, hook)
        self.layout = layout
        self._particle, self._constants = _check_layout(layout, hook, _outputs(self.kernels, hook))
        functions = [kernel.spec.function for kernel in self.kernels]
        roots = TEMPLATE_ROOTS[self._kind]
        code_walk = walk_for_driver(functions, roots)
        self.closure = code_walk.closure
        self.source = render(self.kernels, self._particle, self._constants, self.closure)
        generated = _dg.build(self.source, fingerprint_from_walk(self.source, code_walk),
                              folder=folder)
        self.fingerprint = generated.fingerprint
        self.path = generated.path
        self.created = generated.created
        self.module = generated.module
        self.drive = generated.module.drive
        self._functions = tuple(functions)
        self._roots = tuple(roots)

    def _particle_arrays(self, particle, n: int) -> List[np.ndarray]:
        particle = {} if particle is None else particle
        for name in particle:
            if name not in self._particle:
                raise ValueError(f"kelp: particle: unknown array {name!r}; "
                                 f"valid: {', '.join(self._particle)}")
        arrays = []
        for name in self._particle:
            if name not in particle:
                raise ValueError(f"kelp: particle: the array {name!r} is missing")
            arrays.append(_dg._check_array(f"particle[{name!r}]", particle[name], np.float64, n))
        return arrays

    def _tops(self, tops, n: int) -> Tuple[np.ndarray, ...]:
        """The argument ``tops`` of a driver that takes it."""
        if self.takes_tops:
            return (_dg._check_array("tops", tops, np.float64, n),)
        if tops is not None:
            raise ValueError("kelp: tops: this driver was made for one top of every column; "
                             "valid: None")
        return ()

    def _consts(self, consts) -> np.ndarray:
        if consts is None:
            consts = np.zeros(0, dtype=np.float64)
        consts = _dg._check_array("consts", consts, np.float64, None)
        if consts.shape[0] != len(self._constants):
            raise ValueError(f"kelp: consts has length {consts.shape[0]}; the layout has "
                             f"{len(self._constants)} constants ({', '.join(self._constants)})")
        if consts.shape[0] == 0:
            return np.zeros(1, dtype=np.float64)   # one type for every driver: never read
        return consts

    def _kernel_seed(self, seeds: Optional[Sequence[int]]) -> np.ndarray:
        """The uint64 seed of each kernel: ``seeds`` gives one per kernel; ``None`` only when no
        kernel reads its seed (zeros, never read)."""
        if seeds is None:
            if self._reads_seed:
                raise ValueError("kelp: seeds: missing; a kernel reads its seed, "
                                 f"give one per kernel ({len(self.kernels)})")
            return np.zeros(len(self.kernels), dtype=np.uint64)
        seeds = tuple(seeds)
        if len(seeds) != len(self.kernels):
            raise ValueError(f"kelp: seeds: {len(seeds)} given, one per kernel "
                             f"({len(self.kernels)}) needed")
        return np.array([_dg._as_uint64(f"seeds[{k}]", s) for k, s in enumerate(seeds)],
                        dtype=np.uint64)

    def _guard_int64(self, written, module_of: Optional[Mapping[int, str]]) -> None:
        """What the check of the guarded casts needs: the written ``int64`` properties, the
        kernel that writes each, and the module names."""
        self._int64 = _int64_names(written)
        self._int64_kernels = _writers_of(self.kernels, self._int64)
        self._module_of = dict(module_of or {})

    def _flags(self, n: int) -> List[np.ndarray]:
        """The arguments of the guarded casts for one call: per written ``int64`` property the
        zeroed flags (uint8) and the refused values (float64, read where flagged)."""
        return [a for _ in self._int64
                for a in (np.zeros(n, dtype=np.uint8), np.empty(n, dtype=np.float64))]

    def _check_int64(self, flags: Sequence[np.ndarray], *, pid_offset: int, g: int) -> None:
        """Stop at the first refused value of the call (:func:`check_int64_flags`)."""
        if self._int64:
            check_int64_flags(self._int64_kernels, self._int64, flags[0::2], flags[1::2],
                              pid_offset=pid_offset, g=g, module_of=self._module_of)

    def _call(self, args) -> None:
        _dg.before_compile(self.drive, args, self.fingerprint, self.source, self._functions,
                           roots=self._roots)
        self.drive(*args)


class InitDriver(_HookDriver):
    """The generated driver of the ``init_particles`` kernels of a run.

    Construction renders the source, walks the kernels and
    :data:`TEMPLATE_ROOTS` ``["init"]`` once and builds the file in
    ``folder`` (the folder of the generated drivers itself; default
    :func:`~kelp.backends.numba.driver_gen.generated_dir` without a run
    folder).  The compiled code is made at the first call, after
    :func:`~kelp.backends.numba.driver_gen.before_compile`.

    Attributes: ``source``, ``closure``, ``fingerprint``, ``path``,
    ``created``, ``drive`` (as :class:`~kelp.backends.numba.driver_gen.SumDriver`).
    """
    _kind = "init"

    def __init__(self, kernels: Sequence[BoundKernel], layout: HookLayout, *,
                 folder=None) -> None:
        kernels = tuple(kernels)
        if not kernels:
            raise ValueError("kelp: no init kernel: the init driver needs at least one")
        self._build(kernels, layout, _render_init, _INIT, folder)
        self.outputs = _outputs(self.kernels, _INIT)
        self._reads_seed = _dg._reads_seed(self.kernels)
        #: the index of the kernel that gives the initial status (None: no such kernel)
        self.status_kernel = next((k for k, kernel in enumerate(self.kernels)
                                   if _sets_status(kernel)), None)

    def __call__(self, mask: np.ndarray, *, pid_offset: int, release_g: np.ndarray, g: int,
                 real_id: int, t: float, dt: float, time_dir: float,
                 seeds: Optional[Sequence[int]], consts: Optional[np.ndarray],
                 particle: Mapping[str, np.ndarray], out: Mapping[str, np.ndarray]
                 ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Write each init kernel's output for the particles of ``mask``; with a kernel that
        gives the initial status, return ``(out_status, out_reason)`` (int8, the kernel's
        codes where ``mask``, 0 elsewhere), else None.

        Parameters
        ----------
        mask : bool array of length ``P``
        pid_offset : int
            The id of particle 0 (``pid = pid_offset + i``), in ``[0, 2**64)``.
        release_g : uint64 array of length ``P``
            ``max(release step, 0)`` of each particle.
        g, real_id : int
            The global step and the realization, in ``[0, 2**64)``.
        t, dt, time_dir : float
            The time, ``|dt|`` and the direction (``+1`` or ``-1``).
        seeds : sequence of int, one per kernel (``None`` when none reads ``seed``)
        consts : float64 array of the layout's constants (``None`` when there are none)
        particle : mapping of every layout array to a float64 array of length ``P``
        out : mapping of every output property to a float64 array of length
            ``P``, written in place where ``mask``; the other entries keep their
            values (and a kernel that reads an earlier kernel's output reads it here).

        Raises
        ------
        ValueError
            Naming the argument: a wrong dtype, length or memory order, a
            missing or unknown name, a value outside its range; at a call that
            compiles, physics changed in memory since the build.
        """
        mask = _dg._check_array("mask", mask, np.bool_, None)
        n = mask.shape[0]
        release_g = _dg._check_array("release_g", release_g, np.uint64, n)
        arrays = self._particle_arrays(particle, n)
        out = {} if out is None else out
        for name in out:
            if name not in self.outputs:
                raise ValueError(f"kelp: out: unknown array {name!r}; valid: {', '.join(self.outputs)}")
        outs = []
        for name in self.outputs:
            if name not in out:
                raise ValueError(f"kelp: out: the array {name!r} is missing")
            outs.append(_dg._check_array(f"out[{name!r}]", out[name], np.float64, n))
        kernel_seed = self._kernel_seed(seeds)
        codes = (() if self.status_kernel is None
                 else (np.zeros(n, dtype=np.int8), np.zeros(n, dtype=np.int8)))
        args = (mask, _dg._as_uint64("pid_offset", pid_offset), kernel_seed, release_g,
                _dg._as_uint64("g", g), _dg._as_uint64("real_id", real_id),
                _dg._as_float64("t", t), _dg._as_float64("dt", dt),
                _as_direction(time_dir), self._consts(consts), *arrays, *outs, *codes)
        self._call(args)
        return codes or None


def _as_direction(value) -> np.float64:
    value = _dg._as_float64("time_dir", value)
    if value not in (1.0, -1.0):
        raise ValueError(f"kelp: time_dir must be 1.0 or -1.0, got {float(value)!r}")
    return value


def _as_positive(argument: str, value) -> np.float64:
    value = _dg._as_float64(argument, value)
    if not (math.isfinite(value) and value > 0.0):
        raise ValueError(f"kelp: {argument} must be a finite number > 0, got {float(value)!r}")
    return value


def _as_bool(argument: str, value) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"kelp: {argument} must be a boolean, got {value!r}")
    return bool(value)


def _as_outcome(argument: str, value) -> Tuple[np.int8, np.int8, bool]:
    if not (isinstance(value, tuple) and len(value) == 3):
        raise ValueError(f"kelp: {argument} must be a tuple (status, reason, stop), got {value!r}")
    status, reason, stop = value
    codes = []
    for what, code in (("status", status), ("reason", reason)):
        if (isinstance(code, (bool, np.bool_)) or not isinstance(code, (int, np.integer))
                or not _INT8[0] <= int(code) <= _INT8[1]):
            raise ValueError(f"kelp: {argument}: the {what} must be an integer in "
                             f"[{_INT8[0]}, {_INT8[1]}], got {code!r}")
        codes.append(np.int8(int(code)))
    return codes[0], codes[1], _as_bool(f"{argument}: stop", stop)


_NO_FIELD = np.zeros((1, 1), dtype=np.float64)
_NO_LEVELS = np.zeros(1, dtype=np.float64)


class ColumnDriver(_HookDriver):
    """The generated driver of the vertical column step of a run.

    ``terms`` are the bound ``vertical_velocity`` kernels in sum order (none:
    the ``A_z`` kick only).  Construction renders the source, walks the
    terms and :data:`TEMPLATE_ROOTS` ``["column"]`` once and builds the file
    in ``folder`` (as :class:`InitDriver`).  The mesh kind, the kick and the
    ``A_z`` field are call-time flags of one compiled function.  ``stretch``
    True is the driver of a run with an ``A_z`` field on moving layers or on a sigma mesh,
    ``tops`` True that of a run with particles below the base of an ice shelf.

    Attributes: ``source``, ``closure``, ``fingerprint``, ``path``,
    ``created``, ``drive`` (as :class:`~kelp.backends.numba.driver_gen.SumDriver`),
    ``takes_stretch``, ``takes_tops``.
    """
    _kind = "column"

    def __init__(self, terms: Sequence[BoundKernel], layout: HookLayout, *, folder=None,
                 stretch: bool = False, tops: bool = False) -> None:
        def render(*args):
            return _render_column(*args, stretch=stretch, tops=tops)
        self._build(terms, layout, render, _COLUMN, folder)
        #: the call needs the stretch of the particles' columns
        self.takes_stretch = bool(stretch)
        #: the call needs the top of each particle's water
        self.takes_tops = bool(tops)
        #: a term reads the solar time argument ``n_j2000`` (a fixed scalar of the hook, so it
        #: is not in the layout): the call needs ``n_j2000``
        self.reads_n_j2000 = _reads(self.kernels, "n_j2000")

    def __call__(self, alive: np.ndarray, z: np.ndarray, z_bot: np.ndarray, nn: np.ndarray,
                 release_g: np.ndarray, *, pid_offset: int, seed: int, real_id: int, g: int,
                 t_n: float, time_dir: float, dt: float, dt_sub: float, n_sub: int, kick: bool,
                 zlevel: bool, has_field: bool, az_field: Optional[np.ndarray], az_const: float,
                 z_levels: Optional[np.ndarray], z_top: float,
                 top: Tuple[int, int, bool], bottom: Tuple[int, int, bool],
                 consts: Optional[np.ndarray],
                 particle: Mapping[str, np.ndarray],
                 n_j2000: Optional[np.ndarray] = None,
                 stretch: Optional[np.ndarray] = None,
                 tops: Optional[np.ndarray] = None
                 ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """One column step of every ``alive`` particle.

        Parameters
        ----------
        alive : bool array of length ``P`` (status ``ALIVE`` after the step)
        z : float64 array of length ``P``
        z_bot : float64 array of length ``P``
            The bed of each particle's column, already raised to ``z_top``
            where it is smaller.
        nn : int32 or int64 array of length ``P``
            The nearest node (read only with an ``A_z`` field).
        release_g : uint64 array of length ``P``
        pid_offset, seed, real_id, g : int
            The id of particle 0, the kick's seed, the realization and the
            global step, in ``[0, 2**64)``.
        t_n, time_dir, dt : float
            The step's start time, the direction (``+1`` or ``-1``) and ``|dt|`` (> 0).
        dt_sub : float
            The sub-step length (> 0, the step length over ``n_sub``).
        n_sub : int (>= 1)
        kick, zlevel, has_field : bool
            The ``A_z`` kick runs; depths count from the surface to a floor (else sigma);
            the ``A_z`` field is given (on a sigma mesh only with :attr:`takes_stretch`).
        az_field : float64 array ``(K, N)`` or None (needed with ``has_field``)
        az_const : float
        z_levels : float64 array or None (needed with ``has_field``)
            The interfaces, ``(K,)`` of all columns or ``(K, N)`` of each its own.
        z_top : float
        top, bottom : (status, reason, stop)
            The outcome at the sea surface and at the bed: ``stop`` true
            writes ``status`` and ``reason`` and ends the particle's sub-steps.
        consts : float64 array of the layout's constants (``None`` when there are none)
        particle : mapping of every layout array to a float64 array of length ``P``
        n_j2000 : float64 array of length ``n_sub``, or None
            The solar time argument of each sub-step (days since 2000-01-01
            12:00 UT); required exactly when a term reads ``n_j2000``
            (:attr:`reads_n_j2000`), refused otherwise.
        stretch : float64 array of length ``P``, or None
            The stretch of each particle's column at the end of the step: of moving layers, or
            the height of the water (m) on a sigma mesh, whose ``z_levels`` are ``1 - sigma``;
            required exactly with :attr:`takes_stretch`, refused otherwise.
        tops : float64 array of length ``P``, or None
            The top of each particle's water, m: the base of the ice above it, ``z_top`` in the
            open sea; required exactly with :attr:`takes_tops`, refused otherwise.  ``z_bot`` is
            then raised to it.

        Returns
        -------
        (z_out, status, reason) : float64, int8, int8 arrays of length ``P``
            ``status`` and ``reason`` are ``0`` (no change) unless an
            absorbing outcome fired; a particle not alive keeps its depth.

        Raises
        ------
        ValueError
            Naming the argument: a wrong dtype, length or memory order, a
            missing or unknown name, a value outside its range; at a call that
            compiles, physics changed in memory since the build.
        """
        z = _dg._check_array("z", z, np.float64, None)
        n = z.shape[0]
        alive = _dg._check_array("alive", alive, np.bool_, n)
        z_bot = _dg._check_array("z_bot", z_bot, np.float64, n)
        if not (isinstance(nn, np.ndarray) and nn.dtype in (np.int32, np.int64)):
            raise ValueError(f"kelp: nn must be a 1-D int32 or int64 array, got {nn!r:.80}")
        nn = _dg._check_array("nn", nn, nn.dtype, n)
        release_g = _dg._check_array("release_g", release_g, np.uint64, n)
        if isinstance(n_sub, (bool, np.bool_)) or not isinstance(n_sub, (int, np.integer)) \
                or int(n_sub) < 1:
            raise ValueError(f"kelp: n_sub must be an integer >= 1, got {n_sub!r}")
        kick = _as_bool("kick", kick)
        zlevel = _as_bool("zlevel", zlevel)
        has_field = _as_bool("has_field", has_field)
        if has_field:
            if not (zlevel or self.takes_stretch):
                raise ValueError("kelp: has_field: an A_z field on a sigma mesh needs a driver "
                                 "made with stretch=True")
            zlevel = True       # the sigma layers are levels at rest on the axis z_levels
            if not (isinstance(az_field, np.ndarray) and az_field.dtype == np.float64
                    and az_field.ndim == 2 and az_field.flags.c_contiguous):
                raise ValueError("kelp: az_field must be a C-contiguous 2-D float64 array "
                                 "(K, N) with has_field")
            if getattr(z_levels, "ndim", 1) == 2:             # of each column its own
                if (z_levels.dtype != np.float64 or not z_levels.flags.c_contiguous
                        or z_levels.shape != az_field.shape):
                    raise ValueError("kelp: z_levels with a column for each of az_field must be a "
                                     f"C-contiguous float64 array of its shape {az_field.shape}, got "
                                     f"{z_levels.dtype} {z_levels.shape}")
            else:
                z_levels = _dg._check_array("z_levels", z_levels, np.float64, None)
            if z_levels.shape[0] != az_field.shape[0]:
                raise ValueError(f"kelp: az_field has {az_field.shape[0]} interfaces, "
                                 f"z_levels {z_levels.shape[0]}")
        else:
            az_field = _NO_FIELD
            z_levels = _NO_LEVELS if z_levels is None else _dg._check_array(
                "z_levels", z_levels, np.float64, None)
        top_status, top_reason, top_stop = _as_outcome("top", top)
        bot_status, bot_reason, bot_stop = _as_outcome("bottom", bottom)
        arrays = self._particle_arrays(particle, n)
        solar: Tuple[np.ndarray, ...] = ()
        if self.reads_n_j2000:
            n_j2000 = _dg._check_array("n_j2000", n_j2000, np.float64, None)
            if n_j2000.shape[0] != int(n_sub):
                raise ValueError(f"kelp: n_j2000 has length {n_j2000.shape[0]}, one value per "
                                 f"sub-step (n_sub = {int(n_sub)}) needed")
            solar = (n_j2000,)
        elif n_j2000 is not None:
            raise ValueError("kelp: n_j2000: no term of this driver reads n_j2000; valid: None")
        moving: Tuple[np.ndarray, ...] = ()
        if self.takes_stretch:
            moving = (_dg._check_array("stretch", stretch, np.float64, n),)
        elif stretch is not None:
            raise ValueError("kelp: stretch: this driver was made for layers at rest; valid: None")
        ice = self._tops(tops, n)
        z_out = np.empty(n, dtype=np.float64)
        out_status = np.empty(n, dtype=np.int8)
        out_reason = np.empty(n, dtype=np.int8)
        args = (alive, z, z_bot, nn, release_g, _dg._as_uint64("pid_offset", pid_offset),
                _dg._as_uint64("seed", seed), _dg._as_uint64("real_id", real_id),
                _dg._as_uint64("g", g), _dg._as_float64("t_n", t_n), _as_direction(time_dir),
                _as_positive("dt", dt), _as_positive("dt_sub", dt_sub), np.int64(int(n_sub)),
                kick, zlevel, has_field, az_field, _dg._as_float64("az_const", az_const),
                z_levels, _dg._as_float64("z_top", z_top),
                top_status, top_reason, top_stop, bot_status, bot_reason, bot_stop,
                self._consts(consts), *solar, *moving, *ice, *arrays, z_out, out_status, out_reason)
        self._call(args)
        return z_out, out_status, out_reason


class PostDriver(_HookDriver):
    """The generated driver of the ``post_step`` kernels of a run.

    ``kernels`` are the bound ``post_step`` kernels in run order (the modules'
    run order, then each module's declaration order).  Construction renders the
    source, walks the kernels and :data:`TEMPLATE_ROOTS` ``["post"]`` once and
    builds the file in ``folder`` (as :class:`InitDriver`).  The compiled code
    is made at the first call, after
    :func:`~kelp.backends.numba.driver_gen.before_compile`.

    Attributes: ``source``, ``closure``, ``fingerprint``, ``path``,
    ``created``, ``drive`` (as :class:`~kelp.backends.numba.driver_gen.SumDriver`).

    ``module_of`` (module id -> module name) names the module when a kernel
    returns a value its ``int64`` property cannot hold (None: its id).
    ``tops`` True: as :class:`ColumnDriver`.
    """
    _kind = "post"

    def __init__(self, kernels: Sequence[BoundKernel], layout: HookLayout, *,
                 folder=None, module_of: Optional[Mapping[int, str]] = None,
                 tops: bool = False) -> None:
        kernels = tuple(kernels)
        if not kernels:
            raise ValueError("kelp: no post_step kernel: the post_step driver needs at least one")
        written = _check_written(_check_terms(kernels, _POST), layout)

        def render(kernels, particle, constants, closure):
            return _render_post(kernels, particle, constants, closure, written, tops)

        self._build(kernels, layout, render, _POST, folder)
        #: the call needs the top of each particle's water
        self.takes_tops = bool(tops)
        self._guard_int64(written, module_of)
        self._reads_seed = _dg._reads_seed(self.kernels)
        #: ``(name, dtype)`` of each written property, in the order of the in/out arrays
        self.written = written
        #: a kernel reads a calendar input: the call needs ``calendar``
        self.reads_calendar = any(_reads(self.kernels, c) for c in _CALENDAR)

    def __call__(self, mask: np.ndarray, *, status0: np.ndarray, reason0: np.ndarray,
                 status: np.ndarray, reason: np.ndarray, z_top: float, z_bot: np.ndarray,
                 release_g: np.ndarray, pid_offset: int, seeds: Optional[Sequence[int]], g: int,
                 real_id: int, t: float, dt: float, time_dir: float,
                 consts: Optional[np.ndarray] = None,
                 particle: Optional[Mapping[str, np.ndarray]] = None,
                 written: Optional[Mapping[str, np.ndarray]] = None,
                 calendar: Optional[Tuple[float, float, float]] = None,
                 tops: Optional[np.ndarray] = None
                 ) -> Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray], ...]:
        """The status proposal of each kernel for the particles of ``mask``.

        Parameters
        ----------
        mask : bool array of length ``P``
            The particles the kernels run for (the others get ``(0, 0, NaN)``).
        status0, reason0 : int8 arrays of length ``P``
            Status and reason at the step start.
        status, reason : int8 arrays of length ``P``
            Status and reason after the step and the beaching hook.
        z_top : float
            The top of the column.
        z_bot : float64 array of length ``P``
            The bed of each particle's end-of-step column, raised to ``z_top``.
        release_g : uint64 array of length ``P``
            ``max(release step, 0)`` of each particle.
        pid_offset : int
            The id of particle 0 (``pid = pid_offset + i``), in ``[0, 2**64)``.
        seeds : sequence of int, one per kernel (``None`` when none reads ``seed``)
        g, real_id : int
            The global step and the realization, in ``[0, 2**64)``.
        t, dt, time_dir : float
            The step's start time, ``|dt|`` and the direction (``+1`` or ``-1``).
        consts : float64 array of the layout's constants (``None`` when there are none)
        particle : mapping of every layout array to a float64 array of length ``P``
        written : mapping of str to array, or None
            One C-contiguous array of length ``P`` per written property
            (:attr:`written`), in the property's own dtype, updated in place
            where a kernel stores a value; required exactly when the layout
            writes properties, refused otherwise.
        calendar : (float, float, float) or None
            ``(cal_md0, cal_md, cal_dyear)`` of the step; required exactly
            when a kernel reads one of them (:attr:`reads_calendar`), refused
            otherwise.
        tops : float64 array of length ``P``, or None
            As for :class:`ColumnDriver`.

        Returns
        -------
        tuple of (status, reason, z), one per kernel in the given order
            int8, int8 and float64 arrays of length ``P``: ``(0, 0, NaN)``
            outside the mask; the depth NaN where the status is 0 and for a
            kernel without a depth output.

        Raises
        ------
        ValueError
            Naming the argument: a wrong dtype, length or memory order, a
            missing or unknown name, a value outside its range; at a call that
            compiles, physics changed in memory since the build; or a value a
            kernel returned for an ``int64`` property that is not integral or
            beyond ``2**53`` (:func:`check_int64_flags`; ``written`` is then
            partly updated).
        """
        mask = _dg._check_array("mask", mask, np.bool_, None)
        n = mask.shape[0]
        codes = [_dg._check_array(name, value, np.int8, n)
                 for name, value in (("status0", status0), ("reason0", reason0),
                                     ("status", status), ("reason", reason))]
        z_bot = _dg._check_array("z_bot", z_bot, np.float64, n)
        release_g = _dg._check_array("release_g", release_g, np.uint64, n)
        arrays = self._particle_arrays(particle, n)
        ice = self._tops(tops, n)
        kernel_seed = self._kernel_seed(seeds)
        stores = self._written_arrays(written, n)
        refused = self._flags(n)
        scalars: Tuple[np.float64, ...] = ()
        if self.reads_calendar:
            if calendar is None:
                raise ValueError("kelp: calendar: missing; a kernel reads cal_md0, cal_md or "
                                 "cal_dyear, give (cal_md0, cal_md, cal_dyear)")
            if not (isinstance(calendar, tuple) and len(calendar) == 3):
                raise ValueError("kelp: calendar must be a tuple (cal_md0, cal_md, cal_dyear), "
                                 f"got {calendar!r}")
            scalars = tuple(_dg._as_float64(f"calendar: {name}", v)
                            for name, v in zip(_CALENDAR, calendar))
        elif calendar is not None:
            raise ValueError("kelp: calendar: no kernel of this driver reads cal_md0, cal_md "
                             "or cal_dyear; valid: None")
        outs = []
        for _ in self.kernels:
            outs.append((np.empty(n, dtype=np.int8), np.empty(n, dtype=np.int8),
                         np.empty(n, dtype=np.float64)))
        args = (mask, *codes, _dg._as_float64("z_top", z_top), z_bot, release_g,
                _dg._as_uint64("pid_offset", pid_offset), kernel_seed, _dg._as_uint64("g", g),
                _dg._as_uint64("real_id", real_id), _dg._as_float64("t", t),
                _dg._as_float64("dt", dt), _as_direction(time_dir), self._consts(consts),
                *scalars, *ice, *arrays, *(a for out in outs for a in out), *stores, *refused)
        self._call(args)
        self._check_int64(refused, pid_offset=pid_offset, g=g)
        return tuple(outs)

    def _written_arrays(self, written, n: int) -> List[np.ndarray]:
        """The in/out arrays of the written properties, in the layout's order."""
        if not self.written:
            if written is not None:
                raise ValueError("kelp: written: no kernel of this driver writes a property; "
                                 "valid: None")
            return []
        if written is None:
            raise ValueError("kelp: written: missing; the kernels write the properties "
                             f"{', '.join(name for name, _ in self.written)}, give one array "
                             "per property")
        names = [name for name, _dtype in self.written]
        for name in written:
            if name not in names:
                raise ValueError(f"kelp: written: unknown array {name!r}; valid: "
                                 f"{', '.join(names)}")
        arrays = []
        for name, dtype in self.written:
            if name not in written:
                raise ValueError(f"kelp: written: the array {name!r} is missing")
            arrays.append(_dg._check_array(f"written[{name!r}]", written[name], np.dtype(dtype),
                                           n))
        return arrays


class UpdateDriver(_HookDriver):
    """The generated driver of the ``update_state`` kernels of a run.

    ``kernels`` are the bound ``update_state`` kernels in run order (one per
    module at most).  Construction renders the source, walks the kernels and
    :data:`TEMPLATE_ROOTS` ``["update"]`` once and builds the file in
    ``folder`` (as :class:`InitDriver`).  The compiled code is made at the
    first call, after :func:`~kelp.backends.numba.driver_gen.before_compile`.

    Attributes: ``source``, ``closure``, ``fingerprint``, ``path``,
    ``created``, ``drive`` (as :class:`~kelp.backends.numba.driver_gen.SumDriver`),
    ``written`` (``(name, dtype)`` of each written property), ``stored`` (the
    properties with a stored flag), ``reads_n_j2000``.

    ``module_of`` (module id -> module name) names the module when a kernel
    returns a value its ``int64`` property cannot hold (None: its id).
    """
    _kind = "update"

    def __init__(self, kernels: Sequence[BoundKernel], layout: HookLayout, *,
                 folder=None, module_of: Optional[Mapping[int, str]] = None) -> None:
        kernels = tuple(kernels)
        if not kernels:
            raise ValueError("kelp: no update_state kernel: the update_state driver needs at "
                             "least one")
        written = _check_written(_check_terms(kernels, _UPDATE), layout)
        stored = tuple(layout.stored)

        def render(kernels, particle, constants, closure):
            return _render_update(kernels, particle, constants, closure, written, stored)

        self._build(kernels, layout, render, _UPDATE, folder)
        self._guard_int64(written, module_of)
        self._reads_seed = _dg._reads_seed(self.kernels)
        #: ``(name, dtype)`` of each written property, in the order of the in/out arrays
        self.written = written
        #: the written properties whose stored flag the driver sets, in the order of the flags
        self.stored = stored
        #: a kernel reads the solar time argument: the call needs ``n_j2000``
        self.reads_n_j2000 = _reads(self.kernels, "n_j2000")

    def __call__(self, status: np.ndarray, *, release_g: np.ndarray, pid_offset: int,
                 seeds: Optional[Sequence[int]], g: int, real_id: int, t: float, dt: float,
                 time_dir: float, consts: Optional[np.ndarray] = None,
                 particle: Optional[Mapping[str, np.ndarray]] = None,
                 written: Optional[Mapping[str, np.ndarray]] = None,
                 stored: Optional[Mapping[str, np.ndarray]] = None,
                 n_j2000: Optional[float] = None) -> None:
        """Run the kernels for the particles of their statuses, in place.

        Parameters
        ----------
        status : int8 array of length ``P``
            Each particle's status at the step start.
        release_g : uint64 array of length ``P``
        pid_offset : int
            The id of particle 0 (``pid = pid_offset + i``), in ``[0, 2**64)``.
        seeds : sequence of int, one per kernel (``None`` when none reads ``seed``)
        g, real_id : int
            The global step and the realization, in ``[0, 2**64)``.
        t, dt, time_dir : float
            The step's start time, ``|dt|`` and the direction (``+1`` or ``-1``).
        consts : float64 array of the layout's constants (``None`` when there are none)
        particle : mapping of every layout array to a float64 array of length ``P``
        written : mapping of str to array
            One C-contiguous array of length ``P`` per written property, in
            its own dtype, updated in place where a kernel stores a value.
        stored : mapping of str to uint8 array, or None
            One C-contiguous uint8 array of length ``P`` per property of
            :attr:`stored`, set to 1 where a kernel stores a value (never
            cleared here); required exactly when :attr:`stored` is not empty.
        n_j2000 : float or None
            The solar time argument at ``t``; required exactly when a kernel
            reads it (:attr:`reads_n_j2000`), refused otherwise.

        Raises
        ------
        ValueError
            Naming the argument: a wrong dtype, length or memory order, a
            missing or unknown name, a value outside its range; at a call that
            compiles, physics changed in memory since the build; or a value a
            kernel returned for an ``int64`` property that is not integral or
            beyond ``2**53`` (:func:`check_int64_flags`; ``written`` is then
            partly updated).
        """
        status = _dg._check_array("status", status, np.int8, None)
        n = status.shape[0]
        release_g = _dg._check_array("release_g", release_g, np.uint64, n)
        arrays = self._particle_arrays(particle, n)
        kernel_seed = self._kernel_seed(seeds)
        stores = _named_arrays("written", written, [(nm, np.dtype(dt)) for nm, dt in self.written],
                               n)
        flags = _named_arrays("stored", stored, [(nm, np.dtype(np.uint8)) for nm in self.stored],
                              n)
        refused = self._flags(n)
        solar: Tuple[np.float64, ...] = ()
        if self.reads_n_j2000:
            if n_j2000 is None:
                raise ValueError("kelp: n_j2000: missing; a kernel reads n_j2000")
            solar = (_dg._as_float64("n_j2000", n_j2000),)
        elif n_j2000 is not None:
            raise ValueError("kelp: n_j2000: no kernel of this driver reads n_j2000; valid: None")
        args = (status, release_g, _dg._as_uint64("pid_offset", pid_offset), kernel_seed,
                _dg._as_uint64("g", g), _dg._as_uint64("real_id", real_id),
                _dg._as_float64("t", t), _dg._as_float64("dt", dt), _as_direction(time_dir),
                self._consts(consts), *solar, *arrays, *stores, *refused, *flags)
        self._call(args)
        self._check_int64(refused, pid_offset=pid_offset, g=g)


def _named_arrays(argument: str, given, wanted, n: int) -> List[np.ndarray]:
    """The arrays of ``wanted`` (``(name, dtype)`` pairs) from the mapping ``given``, checked;
    ``given`` must be None exactly when ``wanted`` is empty."""
    if not wanted:
        if given:
            raise ValueError(f"kelp: {argument}: this driver takes none; valid: None")
        return []
    if given is None:
        raise ValueError(f"kelp: {argument}: missing; give one array per property "
                         f"({', '.join(name for name, _ in wanted)})")
    names = [name for name, _ in wanted]
    for name in given:
        if name not in names:
            raise ValueError(f"kelp: {argument}: unknown array {name!r}; valid: "
                             f"{', '.join(names)}")
    out = []
    for name, dtype in wanted:
        if name not in given:
            raise ValueError(f"kelp: {argument}: the array {name!r} is missing")
        out.append(_dg._check_array(f"{argument}[{name!r}]", given[name], dtype, n))
    return out


class AddDriver(_HookDriver):
    """The generated driver of one ``velocity_add`` kernel of a run (one
    driver per module kernel; the generic RK driver sums their outputs in
    module order).

    Construction renders the source, walks the kernel and
    :data:`TEMPLATE_ROOTS` ``["add"]`` once and builds the file in ``folder``
    (as :class:`InitDriver`).  The compiled code is made at the first call,
    after :func:`~kelp.backends.numba.driver_gen.before_compile`.

    Attributes: ``source``, ``closure``, ``fingerprint``, ``path``,
    ``created``, ``drive`` (as :class:`~kelp.backends.numba.driver_gen.SumDriver`),
    ``module_id`` (the kernel's module), ``reads_fail`` (the kernel returns ``fail``).
    """
    _kind = "add"

    def __init__(self, kernels: Sequence[BoundKernel], layout: HookLayout, *,
                 folder=None) -> None:
        kernels = _check_add_kernels(tuple(kernels))
        self._build(kernels, layout, _render_add, _ADD, folder)
        self.module_id = int(self.kernels[0].module_id)
        self.reads_fail = len(self.kernels[0].spec.outputs) == 3

    @property
    def particle(self) -> Tuple[str, ...]:
        """The layout's per-particle arrays (properties and field keys), in argument order."""
        return self._particle

    def __call__(self, mask: np.ndarray, *, t: float, age: np.ndarray, dt: float,
                 time_dir: float, stage: int, c_stage: float, lon: np.ndarray, lat: np.ndarray,
                 z: np.ndarray, lon_geo: np.ndarray, lat_geo: np.ndarray, u_base: np.ndarray,
                 v_base: np.ndarray, status: np.ndarray,
                 fields: Optional[Mapping[str, np.ndarray]] = None,
                 properties: Optional[Mapping[str, np.ndarray]] = None,
                 consts: Optional[np.ndarray] = None
                 ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The kernel's term at one integrator stage, for the particles of ``mask``.

        Parameters
        ----------
        mask : bool array of length ``P``
            The particles the kernel runs for (the others get ``du = dv = 0``,
            ``fail = 0``).
        t, dt, time_dir, stage, c_stage : scalars
            The stage time, the step length (> 0), the direction (``+1`` or
            ``-1``), the stage index ``k`` and its fraction ``c_k``.
        age, lon, lat, z, lon_geo, lat_geo, u_base, v_base, status : float64 arrays of length ``P``
            The stage age, position (tracking frame), depth, geographic
            position, the PHYSICAL ocean velocity of the stage and the status.
        fields : mapping of str to float64 arrays of length ``P``
            The field samples under :func:`field_key` / :func:`field_ok_key`;
            entries the layout does not read are ignored.
        properties : mapping of str to float64 arrays of length ``P``
            The properties the layout reads; entries it does not read are ignored.
        consts : float64 array of the layout's constants (``None`` when there are none)

        Returns
        -------
        (du, dv, fail) : float64, float64, uint8 arrays of length ``P``

        Raises
        ------
        ValueError
            Naming the argument: a wrong dtype, length or memory order, a
            missing array, a value outside its range; at a call that compiles,
            physics changed in memory since the build.
        """
        mask = _dg._check_array("mask", mask, np.bool_, None)
        n = mask.shape[0]
        arrays = [_dg._check_array(name, value, np.float64, n)
                  for name, value in (("age", age), ("lon", lon), ("lat", lat), ("z", z),
                                      ("lon_geo", lon_geo), ("lat_geo", lat_geo),
                                      ("u_base", u_base), ("v_base", v_base),
                                      ("status", status))]
        given: Dict[str, np.ndarray] = {}
        given.update(properties or {})
        given.update(fields or {})
        particle = {}
        for name in self._particle:
            if name not in given:
                raise ValueError(f"kelp: the array {name!r} is missing (fields or properties)")
            particle[name] = given[name]
        layout_arrays = self._particle_arrays(particle, n)
        du = np.empty(n, dtype=np.float64)
        dv = np.empty(n, dtype=np.float64)
        fail = np.empty(n, dtype=np.uint8)
        stage = int(stage)
        if stage < 0:
            raise ValueError(f"kelp: stage must be >= 0, got {stage}")
        args = (mask, _dg._as_float64("t", t), _dg._as_float64("dt", dt),
                _as_direction(time_dir), np.float64(stage), _dg._as_float64("c_stage", c_stage),
                *arrays, self._consts(consts), *layout_arrays, du, dv, fail)
        self._call(args)
        return du, dv, fail


class ResolveDriver(_HookDriver):
    """The generated driver of the ``post_resolve`` kernels of a run.

    ``kernels`` are the bound ``post_resolve`` kernels in run order (one per
    module at most).  Construction renders the source, walks the kernels and
    :data:`TEMPLATE_ROOTS` ``["resolve"]`` once and builds the file in
    ``folder`` (as :class:`InitDriver`).  The compiled code is made at the
    first call, after :func:`~kelp.backends.numba.driver_gen.before_compile`.

    Attributes: ``source``, ``closure``, ``fingerprint``, ``path``,
    ``created``, ``drive`` (as :class:`~kelp.backends.numba.driver_gen.SumDriver`),
    ``written`` (``(name, dtype)`` of each written property).

    ``module_of`` (module id -> module name) names the module when a kernel
    returns a value its ``int64`` property cannot hold (None: its id).
    """
    _kind = "resolve"

    def __init__(self, kernels: Sequence[BoundKernel], layout: HookLayout, *,
                 folder=None, module_of: Optional[Mapping[int, str]] = None) -> None:
        kernels = tuple(kernels)
        if not kernels:
            raise ValueError("kelp: no post_resolve kernel: the post_resolve driver needs at "
                             "least one")
        written = _check_written(_check_terms(kernels, _RESOLVE), layout)

        def render(kernels, particle, constants, closure):
            return _render_resolve(kernels, particle, constants, closure, written)

        self._build(kernels, layout, render, _RESOLVE, folder)
        self._guard_int64(written, module_of)
        self._reads_seed = _dg._reads_seed(self.kernels)
        #: ``(name, dtype)`` of each written property, in the order of the in/out arrays
        self.written = written

    def __call__(self, mask: np.ndarray, *, status_base: np.ndarray, reason_base: np.ndarray,
                 status0: np.ndarray, reason0: np.ndarray, status: np.ndarray,
                 reason: np.ndarray, t: float, g: int, dt: float, time_dir: float,
                 release_g: np.ndarray, pid_offset: int, seeds: Optional[Sequence[int]],
                 real_id: int, consts: Optional[np.ndarray] = None,
                 particle: Optional[Mapping[str, np.ndarray]] = None,
                 written: Optional[Mapping[str, np.ndarray]] = None) -> None:
        """Run the kernels for the particles of ``mask``, writing into ``written`` in place.

        Parameters
        ----------
        mask : bool array of length ``P``
            The particles the kernels run for.
        status_base, reason_base : int8 arrays of length ``P``
            The resolved status and reason of the previous step (before
            release and expiry).
        status0, reason0 : int8 arrays of length ``P``
            Status and reason at the step start, after release and expiry.
        status, reason : int8 arrays of length ``P``
            The resolved status and reason of this step.
        t, dt, time_dir : float
            The step's end time, ``|dt|`` and the direction (``+1`` or ``-1``).
        g, real_id : int
            The global step and the realization, in ``[0, 2**64)``.
        release_g : uint64 array of length ``P``
            ``max(release step, 0)`` of each particle.
        pid_offset : int
            The id of particle 0 (``pid = pid_offset + i``), in ``[0, 2**64)``.
        seeds : sequence of int, one per kernel (``None`` when none reads ``seed``)
        consts : float64 array of the layout's constants (``None`` when there are none)
        particle : mapping of every layout array to a float64 array of length ``P``
        written : mapping of str to array
            One C-contiguous array of length ``P`` per written property
            (:attr:`written`), in its own dtype, updated in place where a
            kernel stores a value.

        Raises
        ------
        ValueError
            Naming the argument: a wrong dtype, length or memory order, a
            missing or unknown name, a value outside its range; at a call that
            compiles, physics changed in memory since the build; or a value a
            kernel returned for an ``int64`` property that is not integral or
            beyond ``2**53`` (:func:`check_int64_flags`; ``written`` is then
            partly updated).
        """
        mask = _dg._check_array("mask", mask, np.bool_, None)
        n = mask.shape[0]
        codes = [_dg._check_array(name, value, np.int8, n)
                 for name, value in (("status_base", status_base), ("reason_base", reason_base),
                                     ("status0", status0), ("reason0", reason0),
                                     ("status", status), ("reason", reason))]
        release_g = _dg._check_array("release_g", release_g, np.uint64, n)
        arrays = self._particle_arrays(particle, n)
        kernel_seed = self._kernel_seed(seeds)
        stores = _named_arrays("written", written,
                               [(nm, np.dtype(dt_)) for nm, dt_ in self.written], n)
        refused = self._flags(n)
        args = (mask, *codes, release_g, _dg._as_uint64("pid_offset", pid_offset), kernel_seed,
                _dg._as_uint64("g", g), _dg._as_uint64("real_id", real_id),
                _dg._as_float64("t", t), _dg._as_float64("dt", dt), _as_direction(time_dir),
                self._consts(consts), *arrays, *stores, *refused)
        self._call(args)
        self._check_int64(refused, pid_offset=pid_offset, g=g)


class LockDriver(_HookDriver):
    """The generated driver of the ``velocity_lock`` kernel of a run (kind ``state``).

    Construction renders the source, walks the kernel and
    :data:`TEMPLATE_ROOTS` ``["lock"]`` once and builds the file in ``folder``
    (as :class:`InitDriver`).  The compiled code is made at the first call,
    after :func:`~kelp.backends.numba.driver_gen.before_compile`.

    Attributes: ``source``, ``closure``, ``fingerprint``, ``path``,
    ``created``, ``drive`` (as :class:`~kelp.backends.numba.driver_gen.SumDriver`),
    ``module_id`` (the kernel's module), ``writes_kh`` (the kernel returns
    ``kh_scale``).
    """
    _kind = "lock"

    def __init__(self, kernels: Sequence[BoundKernel], layout: HookLayout, *,
                 folder=None) -> None:
        kernels = _check_lock_kernels(tuple(kernels))
        self._build(kernels, layout, _render_lock, _LOCK, folder)
        self.module_id = int(self.kernels[0].module_id)
        self.writes_kh = len(self.kernels[0].spec.outputs) == 2

    @property
    def particle(self) -> Tuple[str, ...]:
        """The layout's per-particle arrays (properties), in argument order."""
        return self._particle

    def __call__(self, mask: np.ndarray, *, t: float, g: int, dt: float, time_dir: float,
                 status: np.ndarray, reason: np.ndarray, pid_offset: int,
                 release_g: np.ndarray, real_id: int, consts: Optional[np.ndarray] = None,
                 particle: Optional[Mapping[str, np.ndarray]] = None
                 ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """The kernel's lock for the particles of ``mask``.

        Parameters
        ----------
        mask : bool array of length ``P``
            The particles the kernel runs for (the others get 0.0).
        t, g, dt, time_dir : scalars
            The step's start time, the global step, ``|dt|`` and the
            direction (``+1`` or ``-1``).
        status, reason : int8 arrays of length ``P``
            The status and reason at the step start.
        pid_offset : int
            The id of particle 0 (``pid = pid_offset + i``), in ``[0, 2**64)``.
        release_g : uint64 array of length ``P``
            ``max(release step, 0)`` of each particle.
        real_id : int
            The realization, in ``[0, 2**64)``.
        consts : float64 array of the layout's constants (``None`` when there are none)
        particle : mapping of every layout array to a float64 array of length ``P``

        Returns
        -------
        (alpha, kh_scale) : float64 arrays of length ``P``; ``kh_scale`` None
            when the kernel has no such output.

        Raises
        ------
        ValueError
            Naming the argument: a wrong dtype, length or memory order, a
            missing or unknown name, a value outside its range; at a call that
            compiles, physics changed in memory since the build.
        """
        mask = _dg._check_array("mask", mask, np.bool_, None)
        n = mask.shape[0]
        codes = [_dg._check_array(name, value, np.int8, n)
                 for name, value in (("status", status), ("reason", reason))]
        release_g = _dg._check_array("release_g", release_g, np.uint64, n)
        arrays = self._particle_arrays(particle, n)
        alpha = np.empty(n, dtype=np.float64)
        outs = [alpha]
        kh = None
        if self.writes_kh:
            kh = np.empty(n, dtype=np.float64)
            outs.append(kh)
        args = (mask, *codes, release_g, _dg._as_uint64("pid_offset", pid_offset),
                _dg._as_uint64("g", g), _dg._as_uint64("real_id", real_id),
                _dg._as_float64("t", t), _dg._as_float64("dt", dt), _as_direction(time_dir),
                self._consts(consts), *arrays, *outs)
        self._call(args)
        return alpha, kh


class FieldLockDriver(_HookDriver):
    """The generated driver of the ``velocity_lock`` kernel of a run, kind ``field``: the
    blending factor of one integrator stage.

    Construction renders the source, walks the kernel and
    :data:`TEMPLATE_ROOTS` ``["field_lock"]`` once and builds the file in
    ``folder`` (as :class:`InitDriver`).  The compiled code is made at the
    first call, after :func:`~kelp.backends.numba.driver_gen.before_compile`.

    Attributes: ``source``, ``closure``, ``fingerprint``, ``path``,
    ``created``, ``drive`` (as :class:`~kelp.backends.numba.driver_gen.SumDriver`),
    ``module_id`` (the kernel's module).
    """
    _kind = "field_lock"

    def __init__(self, kernels: Sequence[BoundKernel], layout: HookLayout, *,
                 folder=None) -> None:
        kernels = _check_field_lock_kernels(tuple(kernels))
        self._build(kernels, layout, _render_field_lock, _LOCK, folder)
        self.module_id = int(self.kernels[0].module_id)

    @property
    def particle(self) -> Tuple[str, ...]:
        """The layout's per-particle arrays (properties), in argument order."""
        return self._particle

    def __call__(self, mask: np.ndarray, *, t: float, stage: int, c_stage: float, dt: float,
                 time_dir: float, g: int, status: np.ndarray, reason: np.ndarray,
                 lon: np.ndarray, lat: np.ndarray, z: np.ndarray, lock_conc: np.ndarray,
                 lock_conc_ok: np.ndarray, lock_uv_ok: np.ndarray, pid_offset: int,
                 release_g: np.ndarray, real_id: int, consts: Optional[np.ndarray] = None,
                 particle: Optional[Mapping[str, np.ndarray]] = None) -> np.ndarray:
        """The kernel's ``alpha`` at one integrator stage for the particles of ``mask``.

        Parameters
        ----------
        mask : bool array of length ``P``
            The particles the kernel runs for (the others get 0.0).
        t, stage, c_stage, dt, time_dir : scalars
            The stage time, the stage index ``k`` and its fraction ``c_k``,
            the step length (> 0) and the direction (``+1`` or ``-1``).
        g, real_id : int
            The global step and the realization, in ``[0, 2**64)``.
        status, reason : float64 arrays of length ``P``
            The status and reason at the step start.
        lon, lat, z : float64 arrays of length ``P``
            The stage position (tracking frame) and depth.
        lock_conc, lock_conc_ok, lock_uv_ok : float64 arrays of length ``P``
            The concentration at the stage, its validity (0/1) and the
            existence of the lock velocity (0/1).
        pid_offset : int
            The id of particle 0 (``pid = pid_offset + i``), in ``[0, 2**64)``.
        release_g : uint64 array of length ``P``
            ``max(release step, 0)`` of each particle.
        consts : float64 array of the layout's constants (``None`` when there are none)
        particle : mapping of every layout array to a float64 array of length ``P``

        Returns
        -------
        alpha : float64 array of length ``P``

        Raises
        ------
        ValueError
            Naming the argument: a wrong dtype, length or memory order, a
            missing or unknown name, a value outside its range; at a call that
            compiles, physics changed in memory since the build.
        """
        mask = _dg._check_array("mask", mask, np.bool_, None)
        n = mask.shape[0]
        fields = [_dg._check_array(name, value, np.float64, n)
                  for name, value in (("status", status), ("reason", reason), ("lon", lon),
                                      ("lat", lat), ("z", z), ("lock_conc", lock_conc),
                                      ("lock_conc_ok", lock_conc_ok),
                                      ("lock_uv_ok", lock_uv_ok))]
        release_g = _dg._check_array("release_g", release_g, np.uint64, n)
        arrays = self._particle_arrays(particle, n)
        stage = int(stage)
        if stage < 0:
            raise ValueError(f"kelp: stage must be >= 0, got {stage}")
        alpha = np.empty(n, dtype=np.float64)
        args = (mask, *fields, release_g, _dg._as_uint64("pid_offset", pid_offset),
                _dg._as_uint64("g", g), _dg._as_uint64("real_id", real_id),
                _dg._as_float64("t", t), np.float64(stage), _dg._as_float64("c_stage", c_stage),
                _dg._as_float64("dt", dt), _as_direction(time_dir), self._consts(consts),
                *arrays, alpha)
        self._call(args)
        return alpha
