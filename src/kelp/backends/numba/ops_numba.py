"""The Numba implementations of :mod:`kelp.api.ops`.

Importing this module registers one ``@overload`` per name of
``ops.KERNEL_NAMES``, so a jitted function that calls ``ops.sqrt(x)``
compiles the call in nopython mode.  Each implementation gives the same bits
as the Python body in ``kelp.api.ops`` on the tested platform:

- most math names lower to the matching ``math`` function (the same C
  library call CPython makes); where the Python body raises a domain error,
  the compiled call returns NaN or an infinity;
- ``cbrt`` calls the C library ``cbrt`` directly (Numba has no
  ``math.cbrt``, and its ``np.cbrt`` goes through ``pow``);
- ``sin``, ``cos`` and ``pow`` call the C library through private wrapper
  functions that LLVM may neither inline nor optimise (``noinline``,
  ``optnone``): otherwise LLVM merges ``sin(x)`` and ``cos(x)`` of one
  argument into one ``sincos(x)`` call, which differs from ``sin`` / ``cos``
  in the last bit for a small share of arguments on glibc, and rewrites
  ``pow`` with a constant exponent (``pow(x, -1.0)`` into ``1 / x``,
  ``pow(2.0, x)`` into ``exp2(x)``), each giving bits that depend on the
  calling context;
- the draws call the built-in hash and conversion of the diffusion kernels
  (``_philox_uint64`` with five ``uint64`` keys, ``_uint64_to_two_uniforms``
  with one ``uint64``), the compiled forms the core already uses, and
  ``comp_code`` is formed inline.

The contract holds on a Numba without Intel SVML
(``numba.core.config.USING_SVML`` false); with SVML installed, vectorised
loops may call SVML math (``NUMBA_DISABLE_INTEL_SVML=1`` turns it off).

:func:`register_physics_modules` makes the plain top-level functions of
physics modules callable from jitted code without the physics modules
importing Numba; the functions stay the Python functions.
:func:`forget_compiled_physics` drops Numba's compiled forms of them, and of
the overloads of :mod:`kelp.api.ops`, within the process, so the next driver
compiled reads the current code and values.
"""
from __future__ import annotations

import importlib
import inspect
import math
from typing import Callable, Dict, FrozenSet, Sequence, Tuple

import llvmlite.ir as llir
import numba
import numpy as np
from numba import types
from numba.core import cgutils
from numba.extending import intrinsic, overload, register_jitable

from kelp.api import ops
from kelp.numerics.diffusion import _TWO_PI, _philox_uint64, _uint64_to_two_uniforms

__all__ = ["OVERLOADED", "UNFUSED", "fingerprint_code_roots", "fingerprint_roots",
           "forget_compiled_physics", "register_physics_modules"]

#: The names computed through a private ``noinline optnone`` wrapper of the C library.
UNFUSED: Tuple[str, ...] = ("sin", "cos", "pow")

_INV_2_53 = 1.0 / 9007199254740992.0

_overloaded = []
#: name -> the typing function registered for ``ops.<name>`` (the fixed roots of the
#: fingerprint walk: some are registered by module-level code that no function names)
_OVERLOADS: Dict[str, Callable] = {}


def _overload(name: str):
    """``@overload(ops.<name>)``, recording ``name`` in :data:`OVERLOADED` and the
    typing function in ``_OVERLOADS``."""
    def decorate(fn):
        overload(getattr(ops, name))(fn)
        _overloaded.append(name)
        _OVERLOADS[name] = fn
        return fn
    return decorate


# ---------------------------------------------------------------------------
# C library calls
# ---------------------------------------------------------------------------


def _as_double(context, builder, val, ty):
    if isinstance(ty, types.Integer):
        return context.cast(builder, val, ty, types.float64)
    if ty != types.float64:
        return context.cast(builder, val, ty, types.float64)
    return val


def _scalar(ty) -> bool:
    return isinstance(ty, (types.Float, types.Integer))


@intrinsic
def _libm_cbrt(typingctx, x):
    """The C library ``cbrt`` (the function ``math.cbrt`` calls)."""
    if not _scalar(x):
        return None

    def codegen(context, builder, signature, args):
        fnty = llir.FunctionType(llir.DoubleType(), [llir.DoubleType()])
        fn = cgutils.get_or_insert_function(builder.module, fnty, "cbrt")
        return builder.call(fn, [_as_double(context, builder, args[0], x)])

    return types.float64(x), codegen


def _wrapper(module, name: str, nargs: int):
    """The private wrapper ``kelp_ops_unfused_<name>`` of the C library function
    ``name`` in ``module``: one call, ``noinline`` and ``optnone``, so LLVM can
    neither merge it with another call nor propagate a constant argument into it."""
    wname = "kelp_ops_unfused_" + name
    fnty = llir.FunctionType(llir.DoubleType(), [llir.DoubleType()] * nargs)
    w = module.globals.get(wname)
    if w is None:
        w = llir.Function(module, fnty, wname)
        w.linkage = "internal"
        w.attributes.add("noinline")
        w.attributes.add("optnone")
        b = llir.IRBuilder(w.append_basic_block("entry"))
        libf = cgutils.get_or_insert_function(module, fnty, name)
        b.ret(b.call(libf, list(w.args)))
    return w


@intrinsic
def _unfused_sin(typingctx, x):
    if not _scalar(x):
        return None

    def codegen(context, builder, signature, args):
        w = _wrapper(builder.module, "sin", 1)
        return builder.call(w, [_as_double(context, builder, args[0], x)])

    return types.float64(x), codegen


@intrinsic
def _unfused_cos(typingctx, x):
    if not _scalar(x):
        return None

    def codegen(context, builder, signature, args):
        w = _wrapper(builder.module, "cos", 1)
        return builder.call(w, [_as_double(context, builder, args[0], x)])

    return types.float64(x), codegen


@intrinsic
def _unfused_pow(typingctx, x, y):
    if not (_scalar(x) and _scalar(y)):
        return None

    def codegen(context, builder, signature, args):
        w = _wrapper(builder.module, "pow", 2)
        return builder.call(w, [_as_double(context, builder, args[0], x),
                                _as_double(context, builder, args[1], y)])

    return types.float64(x, y), codegen


# ---------------------------------------------------------------------------
# Math
# ---------------------------------------------------------------------------


@_overload("select")
def _ol_select(cond, a, b):
    def impl(cond, a, b):
        return a if cond else b
    return impl


@_overload("abs")
def _ol_abs(x):
    if isinstance(x, (types.Integer, types.Boolean)):
        def impl_int(x):
            return abs(np.float64(x))
        return impl_int

    def impl(x):
        return abs(x)
    return impl


def _math_unary(name: str, mathfunc: Callable) -> None:
    @_overload(name)
    def _ol(x):
        def impl(x):
            return mathfunc(np.float64(x))
        return impl


for _name, _mathfunc in (("sqrt", math.sqrt), ("exp", math.exp), ("log", math.log),
                         ("log10", math.log10), ("tan", math.tan), ("asin", math.asin),
                         ("acos", math.acos), ("tanh", math.tanh), ("erfc", math.erfc),
                         ("isfinite", math.isfinite)):
    _math_unary(_name, _mathfunc)
del _name, _mathfunc


@_overload("cbrt")
def _ol_cbrt(x):
    def impl(x):
        return _libm_cbrt(x)
    return impl


@_overload("pow")
def _ol_pow(x, y):
    def impl(x, y):
        return _unfused_pow(x, y)
    return impl


@_overload("sin")
def _ol_sin(x):
    def impl(x):
        return _unfused_sin(x)
    return impl


@_overload("cos")
def _ol_cos(x):
    def impl(x):
        return _unfused_cos(x)
    return impl


@_overload("atan2")
def _ol_atan2(y, x):
    def impl(y, x):
        return math.atan2(np.float64(y), np.float64(x))
    return impl


@_overload("floor")
def _ol_floor(x):
    def impl(x):
        return np.floor(np.float64(x))
    return impl


@_overload("rint")
def _ol_rint(x):
    def impl(x):
        return np.rint(np.float64(x))
    return impl


@_overload("minimum")
def _ol_minimum(a, b):
    def impl(a, b):
        return a if (a <= b or a != a) else b
    return impl


@_overload("maximum")
def _ol_maximum(a, b):
    def impl(a, b):
        return a if (a >= b or a != a) else b
    return impl


@_overload("clip")
def _ol_clip(x, lo, hi):
    def impl(x, lo, hi):
        return ops.minimum(ops.maximum(x, lo), hi)
    return impl


@_overload("fori_loop")
def _ol_fori_loop(lower, upper, body, init):
    def impl(lower, upper, body, init):
        carry = init
        for i in range(lower, upper):
            carry = body(i, carry)
        return carry
    return impl


# ---------------------------------------------------------------------------
# Counter-based draws
# ---------------------------------------------------------------------------


@_overload("comp_code")
def _ol_comp_code(sub_step, stream_id, module_id):
    def impl(sub_step, stream_id, module_id):
        return ((np.uint64(sub_step) << np.uint64(32)) | (np.uint64(stream_id) << np.uint64(16))
                | np.uint64(module_id))
    return impl


@_overload("rng_hash")
def _ol_rng_hash(k0, k1, k2, k3, k4):
    def impl(k0, k1, k2, k3, k4):
        return _philox_uint64(np.uint64(k0), np.uint64(k1), np.uint64(k2), np.uint64(k3),
                              np.uint64(k4))
    return impl


@_overload("rng_uniform01")
def _ol_rng_uniform01(seed, real_id, pid, step, code):
    def impl(seed, real_id, pid, step, code):
        h = _philox_uint64(np.uint64(seed), np.uint64(real_id), np.uint64(pid), np.uint64(step),
                           np.uint64(code))
        return float(h >> np.uint64(11)) * _INV_2_53
    return impl


@_overload("rng_uniform_pair")
def _ol_rng_uniform_pair(seed, real_id, pid, step, code):
    def impl(seed, real_id, pid, step, code):
        return _uint64_to_two_uniforms(_philox_uint64(
            np.uint64(seed), np.uint64(real_id), np.uint64(pid), np.uint64(step), np.uint64(code)))
    return impl


@_overload("rng_normal")
def _ol_rng_normal(seed, real_id, pid, step, code):
    def impl(seed, real_id, pid, step, code):
        u1, u2 = _uint64_to_two_uniforms(_philox_uint64(
            np.uint64(seed), np.uint64(real_id), np.uint64(pid), np.uint64(step), np.uint64(code)))
        return math.sqrt(-2.0 * math.log(u1)) * _unfused_cos(_TWO_PI * u2)
    return impl


#: The names of ``ops.KERNEL_NAMES`` with a Numba implementation.
OVERLOADED: FrozenSet[str] = frozenset(_overloaded)


# ---------------------------------------------------------------------------
# Physics modules
# ---------------------------------------------------------------------------

#: id -> function of every registered function (the reference keeps the id unique)
_REGISTERED: Dict[int, Callable] = {}


def register_physics_modules(names: Sequence[str]) -> None:
    """Make the plain top-level functions of physics modules callable from jitted code.

    Each module is imported by name; every function defined in it
    (``inspect.isfunction`` and its ``__module__`` the module's name, so
    not the names it imports) is registered with
    ``numba.extending.register_jitable(inline="never")`` once, however often
    this is called.  The module attribute stays the Python function: a call
    from Python runs the Python reference.  Numba keeps the compiled form of
    a registered function for the life of the process;
    :func:`forget_compiled_physics` drops it before each new driver compiles,
    so a value changed in memory is compiled afresh, never reused.

    Parameters
    ----------
    names : sequence of str
        Module names, e.g. ``("kelp.modules.buoyancy",)``.

    Raises
    ------
    TypeError
        ``names`` is a single string.
    """
    if isinstance(names, str):
        raise TypeError(f"register_physics_modules: names must be a sequence of module names, "
                        f"got the string {names!r}")
    for name in names:
        module = importlib.import_module(name)
        for obj in list(vars(module).values()):
            if (inspect.isfunction(obj) and obj.__module__ == name
                    and id(obj) not in _REGISTERED):
                register_jitable(inline="never")(obj)
                _REGISTERED[id(obj)] = obj


#: The attribute of Numba's overload template that holds the compiled form of a
#: registered function per argument types (found by probe on Numba 0.65.1: clearing it
#: alone makes the next compile read the function's current code and values)
_COMPILED_CACHE = "_impl_cache"


def forget_compiled_physics() -> None:
    """Drop Numba's in-process compiled forms of every registered physics
    function and of every overload of :mod:`kelp.api.ops`.

    The next compile of a driver then compiles them afresh from their
    current code and the current values they read; without this, Numba
    links the form it compiled first, whatever changed in memory since
    (``ops.fori_loop`` keeps one per loop body, so a value read in a loop
    body would stay too).  Drivers already compiled keep their code.  With
    ``NUMBA_DISABLE_JIT=1`` nothing is compiled and this does nothing.

    Raises
    ------
    RuntimeError
        The Numba installed keeps the compiled forms where this cannot
        clear them (its template of a registered function or of an
        overload has no ``_impl_cache`` dictionary).
    """
    if numba.config.DISABLE_JIT:
        return
    from numba.core.compiler_lock import global_compiler_lock
    from numba.core.registry import cpu_target

    typing = cpu_target.typing_context
    with global_compiler_lock:      # never in the middle of another thread's compile
        typing.refresh()            # a registration made since the last compile is seen after it
        # the registered physics functions, and the overloads of ``ops`` (``fori_loop``
        # keeps a compiled form per loop body, which a physics value may reach)
        targets = list(_REGISTERED.values()) + [getattr(ops, name) for name in sorted(_OVERLOADS)]
        for fn in targets:
            templates = getattr(typing.resolve_value_type(fn), "templates", None)
            if not templates:
                raise _unknown_layout("templates", "its function types")
            for template in templates:
                cache = getattr(template, _COMPILED_CACHE, None)
                if not isinstance(cache, dict):
                    raise _unknown_layout(_COMPILED_CACHE, "its templates")
                cache.clear()


def _unknown_layout(attribute: str, holder: str) -> RuntimeError:
    return RuntimeError(
        f"kelp: Numba {numba.__version__} keeps compiled physics functions where KELP cannot "
        f"reset them ({holder} have no {attribute}); a driver built after a physics module "
        f"changed in memory could reuse old code. Pin numba to a version KELP supports")


# ---------------------------------------------------------------------------
# The fixed roots of the fingerprint of a generated driver
# ---------------------------------------------------------------------------


def fingerprint_roots() -> Tuple[Callable, ...]:
    """The typing functions of ``_OVERLOADS``, sorted by name: walked fully
    by the fingerprint of every generated driver."""
    return tuple(_OVERLOADS[name] for name in sorted(_OVERLOADS))


def fingerprint_code_roots() -> Tuple[Callable, ...]:
    """``_overload`` and :func:`register_physics_modules`: entered into the
    fingerprint as code records only (their registries grow within a process
    and are not values the walk accepts)."""
    return (_overload, register_physics_modules)
