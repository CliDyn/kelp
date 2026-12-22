"""JAX counterparts of ``kelp.api.ops`` and the re-binding of a physics module.

Test helper only: JAX is not a dependency of KELP and this binding does not
ship.  :data:`JAX_OPS` holds one JAX function per name of
``kelp.api.ops.KERNEL_NAMES``; :func:`bind` re-creates every top-level
function of a physics module from its code object with globals in which
``ops`` is a JAX table, so helpers and ``fori_loop`` bodies follow.  The
physics source is not modified and nothing global is patched.

Import this module only after JAX is known to be importable, with
``jax_enable_x64`` set (the draws work in ``uint64``, the kernels in
``float64``).
"""
from __future__ import annotations

import inspect
import types
from typing import Dict, Optional

import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.scipy.special import erfc as _erfc

_SM_GAMMA = 0x9E3779B97F4A7C15
_SM_MIX1 = 0xBF58476D1CE4E5B9
_SM_MIX2 = 0x94D049BB133111EB
_MASK_32 = 0xFFFFFFFF
_INV_2_32 = 1.0 / 4294967296.0
_HALF_INV_2_32 = 0.5 * _INV_2_32
_INV_2_53 = 1.0 / 9007199254740992.0
_TWO_PI = 2.0 * 3.141592653589793

#: the tolerance factor of the verdict ``|a - b| <= TOLERANCE * scale``
TOLERANCE = 1e-12


def _u64(x):
    return jnp.asarray(x, dtype=jnp.uint64)


def _splitmix64(x):
    x = x + _u64(_SM_GAMMA)
    x = (x ^ (x >> _u64(30))) * _u64(_SM_MIX1)
    x = (x ^ (x >> _u64(27))) * _u64(_SM_MIX2)
    return x ^ (x >> _u64(31))


def comp_code(sub_step, stream_id, module_id):
    return (_u64(sub_step) << _u64(32)) | (_u64(stream_id) << _u64(16)) | _u64(module_id)


def rng_hash(k0, k1, k2, k3, k4):
    h = _u64(k0)
    h = _splitmix64(h ^ _u64(k1))
    h = _splitmix64(h ^ _u64(k2))
    h = _splitmix64(h ^ _u64(k3))
    return _splitmix64(h ^ _u64(k4))


def rng_uniform01(seed, real_id, pid, step, code):
    h = rng_hash(seed, real_id, pid, step, code)
    return (h >> _u64(11)).astype(jnp.float64) * _INV_2_53


def rng_uniform_pair(seed, real_id, pid, step, code):
    h = rng_hash(seed, real_id, pid, step, code)
    u1 = ((h >> _u64(32)) & _u64(_MASK_32)).astype(jnp.float64) * _INV_2_32 + _HALF_INV_2_32
    u2 = (h & _u64(_MASK_32)).astype(jnp.float64) * _INV_2_32 + _HALF_INV_2_32
    return u1, u2


def rng_normal(seed, real_id, pid, step, code):
    u1, u2 = rng_uniform_pair(seed, real_id, pid, step, code)
    return jnp.sqrt(-2.0 * jnp.log(u1)) * jnp.cos(_TWO_PI * u2)


def _clip(x, lo, hi):
    return jnp.minimum(jnp.maximum(x, lo), hi)


JAX_OPS = types.SimpleNamespace(
    select=jnp.where, abs=jnp.abs, sqrt=jnp.sqrt, cbrt=jnp.cbrt, exp=jnp.exp,
    log=jnp.log, log10=jnp.log10, pow=jnp.power, sin=jnp.sin, cos=jnp.cos,
    tan=jnp.tan, asin=jnp.arcsin, acos=jnp.arccos, atan2=jnp.arctan2,
    tanh=jnp.tanh, erfc=_erfc, floor=jnp.floor, minimum=jnp.minimum,
    maximum=jnp.maximum, clip=_clip, isfinite=jnp.isfinite,
    fori_loop=lax.fori_loop, rint=jnp.rint, comp_code=comp_code, rng_hash=rng_hash,
    rng_uniform01=rng_uniform01, rng_uniform_pair=rng_uniform_pair,
    rng_normal=rng_normal,
)


def with_ops(**replaced) -> types.SimpleNamespace:
    """A copy of :data:`JAX_OPS` with the given names replaced."""
    table = dict(vars(JAX_OPS))
    for name in replaced:
        if name not in table:
            raise KeyError(f"{name!r} is not a name of JAX_OPS")
    table.update(replaced)
    return types.SimpleNamespace(**table)


def bind(module: types.ModuleType, ops_table: Optional[types.SimpleNamespace] = None) -> types.SimpleNamespace:
    """Every top-level function of ``module`` re-created with ``ops`` bound to ``ops_table``.

    The new globals are a copy of the module's, with ``ops`` replaced and
    every function defined in the module replaced by its re-created copy, so
    a kernel calls the re-bound helpers.  Returns a namespace of the copies.
    """
    table = JAX_OPS if ops_table is None else ops_table
    g: Dict[str, object] = dict(vars(module))
    g["ops"] = table
    copies = {}
    for name, obj in vars(module).items():
        if inspect.isfunction(obj) and obj.__module__ == module.__name__:
            copies[name] = types.FunctionType(obj.__code__, g, obj.__name__,
                                              obj.__defaults__, obj.__closure__)
    g.update(copies)
    return types.SimpleNamespace(**copies)


def drag_terms(drag_module: types.ModuleType, d, rho_p, rho_w, nu_w, sigma_w, seed, real_id, pid, g,
               module_id):
    """The two terms of ``drag_velocity``: the deterministic velocity and the noise.

    Both come from the copy bound to :data:`JAX_OPS`: the deterministic part
    is the kernel with ``sigma_w = 0`` (its noise term is then ``0 * N``),
    the noise is ``sigma_w * ops.rng_normal`` with the kernel's key.  They
    are magnitudes for the scale of the verdict, not a second result.
    """
    bound = bind(drag_module)
    w_det = bound.drag_velocity(d, rho_p, rho_w, nu_w, jnp.zeros_like(sigma_w), seed, real_id, pid, g,
                                module_id)
    noise = sigma_w * rng_normal(seed, real_id, pid, g, comp_code(0, 0, module_id))
    return w_det, noise


def compare(a, b, scale) -> Dict[str, object]:
    """The verdict of ``b`` against the reference ``a``.

    Returns ``n``; ``bit_identical`` (the count of equal ``uint64`` views, or
    both NaN); ``share`` (that count over ``n``); ``max_rel_to_term_scale``
    (the largest ``|a - b| / scale``, ``inf`` where exactly one is NaN);
    ``within_tolerance`` (``|a - b| <= TOLERANCE * scale`` everywhere).
    ``scale`` is the sum of the magnitudes of the terms that make up ``a``
    (floored at the smallest normal float), so a cancellation between terms
    is not blamed on a backend.
    """
    a = np.ascontiguousarray(a, dtype=np.float64)
    b = np.ascontiguousarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"shapes differ: {a.shape} and {b.shape}")
    both_nan = np.isnan(a) & np.isnan(b)
    same = (a.view(np.uint64) == b.view(np.uint64)) | both_nan
    sc = np.maximum(np.abs(np.asarray(scale, dtype=np.float64)), np.finfo(np.float64).tiny)
    with np.errstate(invalid="ignore", over="ignore"):
        diff = np.abs(a - b)
    diff = np.where(both_nan, 0.0, diff)
    diff = np.where(np.isnan(diff), np.inf, diff)
    rel = diff / sc
    n = int(a.size)
    return dict(n=n, bit_identical=int(np.sum(same)), share=float(np.sum(same)) / n,
                max_rel_to_term_scale=float(np.max(rel)) if n else 0.0,
                within_tolerance=bool(np.all(diff <= TOLERANCE * sc)))
