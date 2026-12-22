"""The generated drivers of the driven hooks: ``init_particles``, the vertical
column step and ``post_step``.

All three are written as Python source, built and compiled like the
summed-scalar driver of :mod:`kelp.backends.numba.driver_gen` (the same
binding, call rendering, code walk, file folder and compile check), with their
own templates:

- :func:`render_init_driver` / :class:`InitDriver`: one parallel loop over the
  particles of a mask; for each, every init kernel in the given order writes
  its one output property at ``i``, so a later kernel that reads that
  property reads the new value;
- :func:`render_column_driver` / :class:`ColumnDriver`: the vertical column
  step.  Per ``ALIVE`` particle and per sub-step ``k``: the ``A_z`` kick
  (``dz = dA_z/dz·dt_sub + sqrt(2·A_z·dt_sub)·xi``, drawn with the key
  ``(k << 32) | 1``, folded into ``[z_top, z_bot]`` by
  :func:`~kelp.numerics.diffusion.reflect_depth`), then the
  ``vertical_velocity`` terms at the folded depth, summed left to right, then
  the advection ``z_refl + w·dt_sub``, never reflected; a strict crossing of
  the sea surface or the bed puts the particle on the boundary and, for an
  absorbing outcome, writes its status and reason and ends its sub-steps.
  Without terms the template renders ``z = z_refl`` and no crossing test, so a
  kick-only step with one sub-step is the 1.3.1 ``A_z`` kick bit for bit;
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
  array keeps its value.

The column template calls three compiled functions of
:mod:`kelp.numerics.diffusion` (:data:`TEMPLATE_ROOTS`), which enter the
driver's fingerprint as roots of the walk.

Inputs a kernel may read (``HOOK_INPUTS`` of :mod:`kelp.api`): the fixed names
of its hook, a float64 per-particle array named in the layout (a property;
``z``, ``lon``, ``lat`` and ``seed_column_<k>`` of the init hook; ``lon``,
``lat``, ``lon_geo`` and ``lat_geo`` of the column hook; ``z``, ``lon``,
``lat``, ``lon_geo``, ``lat_geo``, the pure-ice arrays ``ice_*`` and
``coastal``, and ``depth_nn`` of the post_step hook) and
a run constant ``const.<name>`` of its own
module (the layout's key ``constant_key(module_id, name)``; the values are
passed at call time, so a new value reuses the compiled driver).  A column
term that reads ``n_j2000`` reads ``n_j[k]`` in sub-step ``k``: the driver
then takes the array ``n_j`` (one value per sub-step) after ``consts``.  A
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
from kelp.numerics.diffusion import _standard_normal, az_column_value_gradient, reflect_depth

__all__ = ["TEMPLATE_ROOTS", "ColumnDriver", "HookLayout", "InitDriver", "PostDriver",
           "constant_key", "layout_of", "render_column_driver", "render_init_driver",
           "render_post_driver"]

#: The compiled functions each driver template calls: roots of its fingerprint walk
TEMPLATE_ROOTS: Mapping[str, Tuple[object, ...]] = MappingProxyType({
    "column": (_standard_normal, reflect_depth, az_column_value_gradient),
    "init": (),
    "post": (),
})

_INIT = "init_particles"
_COLUMN = "vertical_velocity"
_POST = "post_step"
#: fixed inputs that are per-particle arrays of the layout
_ARRAY_INPUTS = {_INIT: ("z", "lon", "lat"), _COLUMN: ("lon", "lat", "lon_geo", "lat_geo"),
                 _POST: ("z", "lon", "lat", "lon_geo", "lat_geo", "ice_conc", "ice_conc_ok",
                        "ice_conc0", "ice_conc0_ok", "ice_speed", "ice_all_masked",
                        "ice_outside", "coastal", "depth_nn")}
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
_SEED_COLUMN_RE = re.compile(r"seed_column_([0-9]+)\Z")
_CONST_PREFIX = "const."
_GENERATOR = "kelp.backends.numba.hook_drivers"
_INT8 = (-128, 127)


def constant_key(module_id: int, name: str) -> str:
    """The layout key of the run constant ``name`` of the module ``module_id``:
    ``"<module_id>:<name>"`` (two modules may each have a constant of one name)."""
    return f"{int(module_id)}:{name}"


@dataclass(frozen=True)
class HookLayout:
    """The arrays and constants a hook driver passes to its kernels.

    Attributes
    ----------
    particle : tuple of str
        The float64 per-particle arrays the kernels read, in argument order:
        properties; ``z``, ``lon``, ``lat`` and ``seed_column_<k>`` (init);
        ``lon``, ``lat``, ``lon_geo`` and ``lat_geo`` (column); ``z``,
        ``lon``, ``lat`` (post_step).  An
        init driver reads a property that an init kernel writes from its output
        array, so such a property is not listed here.
    constants : tuple of str
        The run constants read, as :func:`constant_key` keys, in the order of
        the call's constant array.
    written : tuple of (str, str)
        The properties the ``post_step`` kernels write, ``(name, dtype)`` in
        output order (first written first); empty for the other hooks and for
        kernels that write none.
    """
    particle: Tuple[str, ...]
    constants: Tuple[str, ...]
    written: Tuple[Tuple[str, str], ...] = ()


def _const_name(kernel: BoundKernel, name: str) -> Optional[str]:
    if name.startswith(_CONST_PREFIX):
        return constant_key(kernel.module_id, name[len(_CONST_PREFIX):])
    return None


def _outputs(kernels: Sequence[BoundKernel], hook: str) -> Tuple[str, ...]:
    if hook != _INIT:
        return ()
    return tuple(k.spec.outputs[0] for k in kernels)


def _post_head(outputs: Sequence[str]) -> int:
    """The length of the head (the status proposal) of a post_step kernel's outputs."""
    return 3 if tuple(outputs[:3]) == _POST_OUTPUTS[0] else 2


def _post_writes(kernel: BoundKernel) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """The property outputs and the mask outputs of a post_step kernel, in output order."""
    outputs = tuple(kernel.spec.outputs)
    writes = outputs[_post_head(outputs):]
    return (tuple(o for o in writes if not o.startswith(_MASK_PREFIX)),
            tuple(o for o in writes if o.startswith(_MASK_PREFIX)))


def _written_names(kernels: Sequence[BoundKernel]) -> Tuple[str, ...]:
    """The properties the post_step ``kernels`` write, in output order, each once."""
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
    read, as :func:`constant_key`, in the order first read; ``written`` (the
    post_step hook): each property a kernel writes with its dtype, taken from
    ``properties`` (the run's ``PropertySpec`` objects), in output order.

    Raises
    ------
    ValueError
        A hook without a driver, or a written property ``properties`` does
        not give.
    """
    if hook not in _ARRAY_INPUTS:
        raise ValueError(f"kelp: no driver for the hook {hook!r}; valid: {_INIT}, {_COLUMN}, "
                         f"{_POST}")
    fixed = set(HOOK_INPUTS[hook]) - set(_ARRAY_INPUTS[hook])
    outputs = set(_outputs(kernels, hook))
    particle: List[str] = []
    constants: List[str] = []
    for kernel in kernels:
        for name in kernel.spec.inputs:
            key = _const_name(kernel, name)
            if key is not None:
                if key not in constants:
                    constants.append(key)
            elif name not in fixed and name not in outputs and name not in particle:
                particle.append(name)
    written: List[Tuple[str, str]] = []
    if hook == _POST:
        dtypes = {getattr(p, "name", None): getattr(p, "dtype", None) for p in properties}
        for kernel in kernels:
            for name in _post_writes(kernel)[0]:
                if name not in dtypes:
                    raise ValueError(f"kelp: kernel {_dg._kernel_name(kernel.spec.function)} "
                                     f"writes the property {name!r}, which properties does not "
                                     "give; valid: the run's property specs")
                if (name, str(dtypes[name])) not in written:
                    written.append((name, str(dtypes[name])))
    return HookLayout(particle=tuple(particle), constants=tuple(constants),
                      written=tuple(written))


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
        if name in fixed or name.startswith(_CONST_PREFIX):
            raise ValueError(f"kelp: the particle array name {name!r} is a fixed input of the hook "
                             f"{hook} or a constant; reserved: {', '.join(sorted(fixed))}, "
                             f"{_CONST_PREFIX}<name>")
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
    if hook != _POST and written:
        raise ValueError(f"kelp: the layout writes the properties {written}; only post_step "
                         "kernels write properties: written=()")
    for entry in written:
        if not (isinstance(entry, tuple) and len(entry) == 2 and isinstance(entry[0], str)
                and entry[1] in _STORE_CAST):
            raise ValueError(f"kelp: the written property {entry!r} is not (name, dtype) with "
                             f"a dtype of {', '.join(_STORE_CAST)}")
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
    else:
        what = "an init kernel" if hook == _INIT else "a vertical velocity term"
        _dg._check_one_output(kernels, what)
    if hook == _INIT:
        outputs = _outputs(kernels, hook)
        doubles = sorted({o for o in outputs if outputs.count(o) > 1})
        if doubles:
            raise ValueError(f"kelp: the init kernels write the properties {doubles} more than "
                             "once; each property has one init kernel")
    return kernels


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


def _vocabulary(kernel: BoundKernel, k: int, particle: Sequence[str], constants: Sequence[str],
                scalars: Mapping[str, str], outputs: Sequence[str] = ()) -> Dict[str, str]:
    """The expression of every name ``kernel`` may read in the driver."""
    args = {name: f"p_{j}[i]" for j, name in enumerate(particle)}
    args.update({name: f"o_{j}[i]" for j, name in enumerate(outputs)})
    args.update(scalars)
    for j, key in enumerate(constants):
        mid, _, cname = key.partition(":")
        if int(mid) == kernel.module_id:
            args[_CONST_PREFIX + cname] = f"consts[{j}]"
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
    signature = (["mask", "pid_offset", "kernel_seed", "release_g", "g", "real_id", "t", "dt",
                  "time_dir", "consts"] + [f"p_{j}" for j in range(len(particle))]
                 + [f"o_{j}" for j in range(len(outputs))])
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
        lines.append(f"            o_{k}[i] = {_dg.render_call(kernel, k, args)}")
    lines += ["    return 0", ""]
    return "\n".join(lines)


def render_init_driver(kernels: Sequence[BoundKernel], layout: HookLayout) -> str:
    """The Python source of the init driver of ``kernels``.

    ``drive(mask, pid_offset, kernel_seed, release_g, g, real_id, t, dt,
    time_dir, consts, <particle arrays>, <output arrays>)``: for each ``i``
    with ``mask[i]``, kernel ``k`` (in the given order) writes
    ``o_k[i]``.  Inputs: ``t``, ``dt``, ``time_dir``, ``g``, ``real_id``
    (scalars), ``age = (g - release_g[i])·dt``, ``pid = pid_offset + i``,
    ``release_g[i]``, ``seed`` (``kernel_seed[k]``), ``module_id`` (the bound
    id), the layout's arrays, an init kernel's output (``o_j[i]``) and the
    kernel's module constants (``consts[j]``).  The text is deterministic.

    Raises
    ------
    ValueError
        A kernel without exactly one output, two kernels writing one
        property, an unknown input (the message lists the valid ones), a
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
                     "az_field", "az_const", "z_levels", "node_depth", "z_top", "top_status",
                     "top_reason", "top_stop", "bot_status", "bot_reason", "bot_stop", "consts")


def _render_column(terms: Tuple[BoundKernel, ...], particle: Tuple[str, ...],
                   constants: Tuple[str, ...], closure: Sequence[str]) -> str:
    lines = _dg._render_header(terms, closure, generator=_GENERATOR, imports=(
        "import math",
        "from kelp.numerics.diffusion import _standard_normal, az_column_value_gradient, "
        "reflect_depth",
    ))
    # the solar time argument only for terms that read it: every other text stays as it was
    solar = ["n_j"] if _reads(terms, "n_j2000") else []
    signature = (list(_COLUMN_SIGNATURE) + solar + [f"p_{j}" for j in range(len(particle))]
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
        "            for k in range(n_sub):",
        "                if kick:",
        "                    if zlevel and has_field:",
        "                        node = nn[i]",
        "                        az, gz = az_column_value_gradient(az_field, z_levels, node, z,",
        "                                                          node_depth[node])",
        "                    else:",
        "                        az = az_const",
        "                        gz = 0.0",
        "                    if az < 0.0:",
        "                        az = 0.0",
        "                        gz = 0.0",
        "                    xi = _standard_normal(seed, real_id, pid, g,",
        "                                          (np.uint64(k) << np.uint64(32)) | np.uint64(1))",
        "                    dz = gz * dt_sub + math.sqrt(2.0 * az * dt_sub) * xi",
        "                    z_refl = reflect_depth(z + dz, z_top, zb)",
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
                   "z_top": "z_top", "z_bot": "zb", "n_j2000": "n_j[k]"}
        calls = [_dg.render_call(term, k, _vocabulary(term, k, particle, constants, scalars))
                 for k, term in enumerate(terms)]
        lines.append(f"                w_col = {' + '.join(calls)}")
        lines += [
            "                z_next = z_refl + w_col * dt_sub",
            "                if z_next < z_top:",
            "                    z = z_top",
            "                    if top_stop:",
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


def render_column_driver(terms: Sequence[BoundKernel], layout: HookLayout) -> str:
    """The Python source of the column driver of ``terms`` (none: the kick only).

    ``drive(<the column arguments>, [n_j,] <particle arrays>, z_out,
    out_status, out_reason)``; see the module docstring for one sub-step.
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
    return _render_column(terms, particle, constants, closure)


# ---------------------------------------------------------------------------
# The post_step driver
# ---------------------------------------------------------------------------

_POST_SIGNATURE = ("mask", "status0", "reason0", "status", "reason", "z_top", "z_bot", "release_g",
                   "pid_offset", "kernel_seed", "g", "real_id", "t", "dt", "time_dir", "consts")


def _render_post(kernels: Tuple[BoundKernel, ...], particle: Tuple[str, ...],
                 constants: Tuple[str, ...], closure: Sequence[str],
                 written: Tuple[Tuple[str, str], ...] = ()) -> str:
    lines = _dg._render_header(kernels, closure, generator=_GENERATOR)
    outputs = [f"{name}_{k}" for k in range(len(kernels))
               for name in ("out_status", "out_reason", "out_z")]
    # the calendar scalars and the written arrays only for kernels that read or write them:
    # every other text stays as it was
    calendar = list(_CALENDAR) if any(_reads(kernels, c) for c in _CALENDAR) else []
    store = {name: (f"w_{j}", _STORE_CAST[dtype]) for j, (name, dtype) in enumerate(written)}
    signature = (list(_POST_SIGNATURE) + calendar + [f"p_{j}" for j in range(len(particle))]
                 + outputs + [f"w_{j}" for j in range(len(written))])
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
    ]
    if _reads(kernels, "age"):
        lines.append("            age = (np.float64(g) - np.float64(release_g[i])) * dt")
    for k, kernel in enumerate(kernels):
        scalars = {"t": "t", "age": "age", "dt": "dt", "time_dir": "time_dir", "pid": "pid",
                   "release_g": "release_g[i]", "g": "g", "seed": f"kernel_seed[{k}]",
                   "real_id": "real_id", "module_id": f"np.uint64({kernel.module_id})",
                   "z_top": "z_top", "z_bot": "z_bot[i]", "status0": "status0[i]",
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
            array, cast = store[o]
            stored = f"{array}[i] = {cast}({values[o]})"
            if o in masks:
                lines += [f"            if {values[masks[o]]} != 0:",
                          f"                {stored}"]
            else:
                lines.append(f"            {stored}")
    lines += ["    return 0", ""]
    return "\n".join(lines)


def render_post_driver(kernels: Sequence[BoundKernel], layout: HookLayout) -> str:
    """The Python source of the post_step driver of ``kernels``.

    ``drive(mask, status0, reason0, status, reason, z_top, z_bot, release_g,
    pid_offset, kernel_seed, g, real_id, t, dt, time_dir, consts, [cal_md0,
    cal_md, cal_dyear,] <particle arrays>, out_status_0, out_reason_0, out_z_0,
    ..., [w_0, ...])`` (three output arrays per kernel, in the given order;
    the calendar scalars only when a kernel reads one, one in/out array
    ``w_j`` per written property of ``layout.written``): for each ``i``,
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
    (``consts[j]``).  The text is deterministic.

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
    return _render_post(kernels, particle, constants, closure, written)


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

    def __call__(self, mask: np.ndarray, *, pid_offset: int, release_g: np.ndarray, g: int,
                 real_id: int, t: float, dt: float, time_dir: float,
                 seeds: Optional[Sequence[int]], consts: Optional[np.ndarray],
                 particle: Mapping[str, np.ndarray], out: Mapping[str, np.ndarray]) -> None:
        """Write each init kernel's output for the particles of ``mask``.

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
        args = (mask, _dg._as_uint64("pid_offset", pid_offset), kernel_seed, release_g,
                _dg._as_uint64("g", g), _dg._as_uint64("real_id", real_id),
                _dg._as_float64("t", t), _dg._as_float64("dt", dt),
                _as_direction(time_dir), self._consts(consts), *arrays, *outs)
        self._call(args)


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
    ``A_z`` field are call-time flags of one compiled function.

    Attributes: ``source``, ``closure``, ``fingerprint``, ``path``,
    ``created``, ``drive`` (as :class:`~kelp.backends.numba.driver_gen.SumDriver`).
    """
    _kind = "column"

    def __init__(self, terms: Sequence[BoundKernel], layout: HookLayout, *, folder=None) -> None:
        self._build(terms, layout, _render_column, _COLUMN, folder)
        #: a term reads the solar time argument ``n_j2000`` (a fixed scalar of the hook, so it
        #: is not in the layout): the call needs ``n_j2000``
        self.reads_n_j2000 = _reads(self.kernels, "n_j2000")

    def __call__(self, alive: np.ndarray, z: np.ndarray, z_bot: np.ndarray, nn: np.ndarray,
                 release_g: np.ndarray, *, pid_offset: int, seed: int, real_id: int, g: int,
                 t_n: float, time_dir: float, dt: float, dt_sub: float, n_sub: int, kick: bool,
                 zlevel: bool, has_field: bool, az_field: Optional[np.ndarray], az_const: float,
                 z_levels: Optional[np.ndarray], node_depth: Optional[np.ndarray], z_top: float,
                 top: Tuple[int, int, bool], bottom: Tuple[int, int, bool],
                 consts: Optional[np.ndarray],
                 particle: Mapping[str, np.ndarray],
                 n_j2000: Optional[np.ndarray] = None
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
            The ``A_z`` kick runs; the mesh has z-levels (else sigma); the
            ``A_z`` field is given (z-levels only).
        az_field : float64 array ``(K, N)`` or None (needed with ``has_field``)
        az_const : float
        z_levels, node_depth : float64 arrays or None (needed with ``has_field``)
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
            if not zlevel:
                raise ValueError("kelp: has_field: an A_z field needs a z-level mesh "
                                 "(sigma meshes take az_const only)")
            if not (isinstance(az_field, np.ndarray) and az_field.dtype == np.float64
                    and az_field.ndim == 2 and az_field.flags.c_contiguous):
                raise ValueError("kelp: az_field must be a C-contiguous 2-D float64 array "
                                 "(K, N) with has_field")
            z_levels = _dg._check_array("z_levels", z_levels, np.float64, None)
            node_depth = _dg._check_array("node_depth", node_depth, np.float64, None)
            if z_levels.shape[0] != az_field.shape[0]:
                raise ValueError(f"kelp: az_field has {az_field.shape[0]} interfaces, "
                                 f"z_levels {z_levels.shape[0]}")
        else:
            az_field = _NO_FIELD
            z_levels = _NO_LEVELS if z_levels is None else _dg._check_array(
                "z_levels", z_levels, np.float64, None)
            node_depth = _NO_LEVELS if node_depth is None else _dg._check_array(
                "node_depth", node_depth, np.float64, None)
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
        z_out = np.empty(n, dtype=np.float64)
        out_status = np.empty(n, dtype=np.int8)
        out_reason = np.empty(n, dtype=np.int8)
        args = (alive, z, z_bot, nn, release_g, _dg._as_uint64("pid_offset", pid_offset),
                _dg._as_uint64("seed", seed), _dg._as_uint64("real_id", real_id),
                _dg._as_uint64("g", g), _dg._as_float64("t_n", t_n), _as_direction(time_dir),
                _as_positive("dt", dt), _as_positive("dt_sub", dt_sub), np.int64(int(n_sub)),
                kick, zlevel, has_field, az_field, _dg._as_float64("az_const", az_const),
                z_levels, node_depth, _dg._as_float64("z_top", z_top),
                top_status, top_reason, top_stop, bot_status, bot_reason, bot_stop,
                self._consts(consts), *solar, *arrays, z_out, out_status, out_reason)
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
    """
    _kind = "post"

    def __init__(self, kernels: Sequence[BoundKernel], layout: HookLayout, *,
                 folder=None) -> None:
        kernels = tuple(kernels)
        if not kernels:
            raise ValueError("kelp: no post_step kernel: the post_step driver needs at least one")
        written = _check_written(_check_terms(kernels, _POST), layout)

        def render(kernels, particle, constants, closure):
            return _render_post(kernels, particle, constants, closure, written)

        self._build(kernels, layout, render, _POST, folder)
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
                 calendar: Optional[Tuple[float, float, float]] = None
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
            compiles, physics changed in memory since the build.
        """
        mask = _dg._check_array("mask", mask, np.bool_, None)
        n = mask.shape[0]
        codes = [_dg._check_array(name, value, np.int8, n)
                 for name, value in (("status0", status0), ("reason0", reason0),
                                     ("status", status), ("reason", reason))]
        z_bot = _dg._check_array("z_bot", z_bot, np.float64, n)
        release_g = _dg._check_array("release_g", release_g, np.uint64, n)
        arrays = self._particle_arrays(particle, n)
        kernel_seed = self._kernel_seed(seeds)
        stores = self._written_arrays(written, n)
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
                *scalars, *arrays, *(a for out in outs for a in out), *stores)
        self._call(args)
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
