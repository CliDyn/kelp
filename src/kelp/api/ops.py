"""The scalar functions a module kernel is written with.

A physics module writes its kernels as plain top-level Python functions on
scalars that use arithmetic and the names of :data:`KERNEL_NAMES`, always
called as ``ops.<name>(...)``::

    from kelp.api import ops

    def settling_velocity(d, rho_p, rho_w, nu_w):
        ...
        return ops.select(pos, w, 0.0)

The bodies below are the Python reference: they run when a kernel is called
from Python and with ``NUMBA_DISABLE_JIT=1``.  The compiled side
(``kelp.backends.numba.ops_numba``) registers one Numba implementation per
name that gives the same bits as the body here on the tested platform; this
module itself imports only the standard library and is never what loads the
compiled side.

The math names call the matching :mod:`math` function.  Where the formula is
not defined (``log(0.0)``, ``sqrt(-1.0)``, ``exp(1000.0)``,
``pow(-8.0, 1/3)``) the Python reference raises (``ValueError``,
``OverflowError``) while compiled code returns NaN or an infinity: an
unguarded branch of :func:`select` is loud in Python.  Keep both value
branches of :func:`select` finite (compute on a safe argument, then select).

The draws are counter-based: a draw is a pure function of the key
``(seed, real_id, pid, step, code)``, the same keyed SplitMix64 chain and
the same conversions as the built-in draws of the diffusion and beaching
kernels, so a module draw with a component code of its own (:func:`comp_code`
with its module id) is independent of every built-in draw.
"""
from __future__ import annotations

import math
import numbers
from typing import Any, Callable, Tuple

MATH_NAMES = ("select", "abs", "sqrt", "cbrt", "exp", "log", "log10", "pow", "sin", "cos", "tan", "asin",
              "acos", "atan2", "tanh", "erfc", "floor", "minimum", "maximum", "clip", "isfinite", "fori_loop",
              "rint")
RNG_NAMES = ("comp_code", "rng_hash", "rng_uniform01", "rng_uniform_pair", "rng_normal")
KERNEL_NAMES = MATH_NAMES + RNG_NAMES            # what a kernel may call as ops.<name>
__all__ = [*KERNEL_NAMES, "MATH_NAMES", "RNG_NAMES", "KERNEL_NAMES"]

_builtin_abs = abs


# ---------------------------------------------------------------------------
# Math
# ---------------------------------------------------------------------------


def select(cond, a, b):
    """``a`` where ``cond`` is true, else ``b`` (both are evaluated: keep both finite)."""
    return a if cond else b


def abs(x):  # noqa: A001 - the name is part of the kernel vocabulary
    """Absolute value; of an integer or a boolean (NumPy's included) as a
    float, so that the magnitude of the most negative 64-bit integer is exact
    in compiled code."""
    if isinstance(x, numbers.Integral) or not isinstance(x, numbers.Real):
        return float(_builtin_abs(int(x)))
    return _builtin_abs(x)


def sqrt(x):
    """Square root; raises ``ValueError`` for ``x < 0``."""
    return math.sqrt(x)


def cbrt(x):
    """Real cube root (C library ``cbrt``), defined for negative ``x``."""
    return math.cbrt(x)


def exp(x):
    """Exponential; raises ``OverflowError`` where the result overflows."""
    return math.exp(x)


def log(x):
    """Natural logarithm; raises ``ValueError`` for ``x <= 0``."""
    return math.log(x)


def log10(x):
    """Base-10 logarithm; raises ``ValueError`` for ``x <= 0``."""
    return math.log10(x)


def pow(x, y):  # noqa: A001
    """``x`` to the power ``y`` (``math.pow``, never ``**``: a negative base with a
    non-integer exponent raises ``ValueError`` instead of giving a complex number)."""
    return math.pow(x, y)


def sin(x):
    """Sine; raises ``ValueError`` for an infinite ``x``."""
    return math.sin(x)


def cos(x):
    """Cosine; raises ``ValueError`` for an infinite ``x``."""
    return math.cos(x)


def tan(x):
    """Tangent; raises ``ValueError`` for an infinite ``x``."""
    return math.tan(x)


def asin(x):
    """Arc sine; raises ``ValueError`` outside ``[-1, 1]``."""
    return math.asin(x)


def acos(x):
    """Arc cosine; raises ``ValueError`` outside ``[-1, 1]``."""
    return math.acos(x)


def atan2(y, x):
    """Arc tangent of ``y / x`` in the quadrant of ``(x, y)``."""
    return math.atan2(y, x)


def tanh(x):
    """Hyperbolic tangent."""
    return math.tanh(x)


def erfc(x):
    """Complementary error function."""
    return math.erfc(x)


def floor(x):
    """The largest integral value not above ``x``, as a float.

    The sign of a zero ``x`` is kept, and infinities and NaN pass through
    (``math.floor`` returns an int and raises on them)."""
    if x == 0.0 or not math.isfinite(x):
        return float(x)
    return float(math.floor(x))


def rint(x):
    """The integral value nearest to ``x``, as a float; a tie goes to the even one.

    The sign of ``x`` is kept on a zero result (``rint(-0.4)`` and
    ``rint(-0.0)`` are ``-0.0``), and infinities and NaN pass through."""
    if x == 0.0 or not math.isfinite(x):
        return float(x)
    return math.copysign(float(round(x)), x)


def minimum(a, b):
    """The smaller of ``a`` and ``b``; NaN if either is NaN."""
    return a if (a <= b or a != a) else b


def maximum(a, b):
    """The larger of ``a`` and ``b``; NaN if either is NaN."""
    return a if (a >= b or a != a) else b


def clip(x, lo, hi):
    """``x`` limited to ``[lo, hi]``; NaN if any argument is NaN."""
    return minimum(maximum(x, lo), hi)


def isfinite(x) -> bool:
    """True when ``x`` is neither infinite nor NaN."""
    return math.isfinite(x)


def fori_loop(lower: int, upper: int, body: Callable[[int, Any], Any], init: Any) -> Any:
    """``carry = body(i, carry)`` for ``i`` in ``range(lower, upper)``; returns the carry.

    ``body`` is a top-level function of the same physics module with two
    positional parameters; the carry is a float or a tuple of scalars whose
    types do not change across iterations."""
    carry = init
    for i in range(lower, upper):
        carry = body(i, carry)
    return carry


# ---------------------------------------------------------------------------
# Counter-based draws
# ---------------------------------------------------------------------------

_M64 = (1 << 64) - 1
# SplitMix64 round constants (Vigna), as in the built-in draws.
_SM_GAMMA = 0x9E3779B97F4A7C15
_SM_MIX1 = 0xBF58476D1CE4E5B9
_SM_MIX2 = 0x94D049BB133111EB
_MASK_32 = 0xFFFFFFFF
_INV_2_32 = 1.0 / 4294967296.0
_HALF_INV_2_32 = 0.5 * _INV_2_32
_INV_2_53 = 1.0 / 9007199254740992.0
_TWO_PI = 2.0 * math.pi


def comp_code(sub_step, stream_id, module_id) -> int:
    """The component code ``(sub_step << 32) | (stream_id << 16) | module_id``.

    Each argument is taken as an integer modulo ``2**64``, without range
    checks, as the compiled ``kelp.api.comp_code`` does
    (``kelp.numerics.rng.comp_code_py`` is the checked form)."""
    s = int(sub_step) & _M64
    t = int(stream_id) & _M64
    m = int(module_id) & _M64
    return ((s << 32) | (t << 16) | m) & _M64


def _splitmix64(x: int) -> int:
    x = (x + _SM_GAMMA) & _M64
    x = ((x ^ (x >> 30)) * _SM_MIX1) & _M64
    x = ((x ^ (x >> 27)) * _SM_MIX2) & _M64
    return x ^ (x >> 31)


def rng_hash(k0, k1, k2, k3, k4) -> int:
    """The 64-bit hash of the key ``(seed, real_id, pid, step, code)``: a keyed
    SplitMix64 chain; swapping two keys changes it."""
    h = int(k0) & _M64
    h = _splitmix64(h ^ (int(k1) & _M64))
    h = _splitmix64(h ^ (int(k2) & _M64))
    h = _splitmix64(h ^ (int(k3) & _M64))
    return _splitmix64(h ^ (int(k4) & _M64))


def rng_uniform01(seed, real_id, pid, step, code) -> float:
    """A uniform draw in ``[0, 1)`` with 53 random bits."""
    h = rng_hash(seed, real_id, pid, step, code)
    return float(h >> 11) * _INV_2_53


def rng_uniform_pair(seed, real_id, pid, step, code) -> Tuple[float, float]:
    """Two uniform draws strictly inside ``(0, 1)``: the high and the low 32
    bits of the hash, in that order."""
    h = rng_hash(seed, real_id, pid, step, code)
    return (float((h >> 32) & _MASK_32) * _INV_2_32 + _HALF_INV_2_32,
            float(h & _MASK_32) * _INV_2_32 + _HALF_INV_2_32)


def rng_normal(seed, real_id, pid, step, code) -> float:
    """A standard normal draw (Box-Muller, the cosine half)."""
    u1, u2 = rng_uniform_pair(seed, real_id, pid, step, code)
    return math.sqrt(-2.0 * math.log(u1)) * math.cos(_TWO_PI * u2)
