"""The scalar functions of module kernels (``kelp.api.ops``) and their Numba
implementations (``kelp.backends.numba.ops_numba``): compiled = Python, bit for bit.

"Bitwise" means equal ``uint64`` views of the float64 results, or both NaN;
``-0.0`` and ``+0.0`` are distinct.  Where the Python body raises a domain
error (``ValueError``, ``OverflowError``, ``ZeroDivisionError``), the compiled
call returns NaN or an infinity with the JIT on and raises the same exception
type with ``NUMBA_DISABLE_JIT=1`` (the "compiled" call then runs the Python
body).  The draws are compared with the built-in draws of the diffusion and
beaching kernels.

Each test names the mutant of the source that turns it red.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import inspect
import math
import re
import sys
import uuid

import numba
import numpy as np
import pytest
from numba import njit, prange

from kelp.api import ops
from kelp.backends.numba import ops_numba
from kelp.numerics import beaching, diffusion, rng
from tests import _physics_drag, _physics_settling

NOJIT = bool(numba.config.DISABLE_JIT)
DOMAIN_ERRORS = (ValueError, OverflowError, ZeroDivisionError)
PHYSICS = ("tests._physics_settling", "tests._physics_drag")

INF = math.inf
NAN = math.nan


def _bits(x) -> int:
    return int(np.float64(x).view(np.uint64))


def _same(a, b) -> bool:
    """Bitwise equal, or both NaN (the NaN payload and sign are not compared)."""
    a, b = float(a), float(b)
    if a != a or b != b:
        return a != a and b != b
    return _bits(a) == _bits(b)


def _grid() -> np.ndarray:
    """The edge grid: 4,200 positives over many magnitudes, the special values and
    the values next to 1, and the negatives of all of them."""
    r = np.random.default_rng(7)
    pos = np.concatenate([r.uniform(1e-300, 1e-290, 200), r.uniform(1e-6, 1.0, 2000),
                          r.uniform(1.0, 700.0, 2000)])
    edge = np.array([0.0, INF, NAN, 5e-324, 1.0, np.nextafter(1.0, 2.0), np.nextafter(1.0, 0.0),
                     1e300])
    both = np.concatenate([pos, edge])
    return np.concatenate([both, -both])


GRID = [float(x) for x in _grid()]
SECOND = (0.37, -1.0, 0.5, 2.0, 3.0, -0.5, 0.0, -0.0, INF, -INF, NAN)
BINARY = ("pow", "atan2", "minimum", "maximum")
TESTED_MATH = tuple(n for n in ops.MATH_NAMES if n not in ("fori_loop", "select"))

_COMPILED = {}


def _compiled(name: str):
    """A scalar jitted function with one call of ``ops.<name>`` (one call site)."""
    if name not in _COMPILED:
        if name in BINARY:
            src = f"def f(x, y):\n    return ops.{name}(x, y)\n"
        elif name == "clip":
            src = "def f(x):\n    return ops.clip(x, 0.5, 2.0)\n"
        else:
            src = f"def f(x):\n    return ops.{name}(x)\n"
        ns = {"ops": ops}
        exec(src, ns)
        _COMPILED[name] = njit(ns["f"])
    return _COMPILED[name]


def _compare(pyf, jitf, cases, zero_sign_free=False):
    """Compare ``jitf`` with ``pyf`` on every argument tuple of ``cases`` by the
    domain rule; return ``(mismatches, n_compared, n_domain_errors)``."""
    bad = []
    n_cmp = n_dom = 0
    for args in cases:
        try:
            expect = pyf(*args)
        except DOMAIN_ERRORS as exc:
            n_dom += 1
            if NOJIT:
                try:
                    got = jitf(*args)
                except type(exc):
                    continue
                except Exception as other:  # noqa: BLE001 - reported below
                    bad.append((args, type(exc).__name__, repr(other)))
                    continue
                bad.append((args, type(exc).__name__, got))
            else:
                got = jitf(*args)
                if not (math.isnan(got) or math.isinf(got)):
                    bad.append((args, type(exc).__name__, got))
            continue
        got = jitf(*args)
        n_cmp += 1
        if isinstance(expect, bool):
            if not (isinstance(got, (bool, np.bool_)) and bool(got) is expect):
                bad.append((args, expect, got))
        elif zero_sign_free and all(a == 0.0 for a in args) and expect == 0.0 and got == 0.0:
            continue
        elif not _same(got, expect):
            bad.append((args, expect, got))
    return bad, n_cmp, n_dom


# ---------------------------------------------------------------------------
# The names
# ---------------------------------------------------------------------------


def test_kernel_names():
    """The vocabulary of a kernel, in order. Mutant: a name dropped (``tan``)."""
    assert ops.MATH_NAMES == ("select", "abs", "sqrt", "cbrt", "exp", "log", "log10", "pow", "sin",
                              "cos", "tan", "asin", "acos", "atan2", "tanh", "erfc", "floor",
                              "minimum", "maximum", "clip", "isfinite", "fori_loop", "rint")
    assert ops.RNG_NAMES == ("comp_code", "rng_hash", "rng_uniform01", "rng_uniform_pair",
                             "rng_normal")
    assert ops.KERNEL_NAMES == ops.MATH_NAMES + ops.RNG_NAMES
    assert ops.__all__ == [*ops.KERNEL_NAMES, "MATH_NAMES", "RNG_NAMES", "KERNEL_NAMES"]
    for name in ops.KERNEL_NAMES:
        assert callable(getattr(ops, name)), name
    assert not hasattr(ops, "rng_normal_pair")


def _float_body(i, carry):
    return carry * 0.5 + i


ops_numba.register_physics_modules((__name__,))


@njit
def _call_every_name(x, seed):
    a = ops.select(x > 0.0, x, 1.0) + ops.abs(x) + ops.sqrt(x) + ops.cbrt(x) + ops.exp(x)
    a = a + ops.log(x) + ops.log10(x) + ops.pow(x, 0.5) + ops.sin(x) + ops.cos(x) + ops.tan(x)
    a = a + ops.asin(x) + ops.acos(x) + ops.atan2(x, 0.3) + ops.tanh(x) + ops.erfc(x)
    a = a + ops.floor(x) + ops.minimum(x, 1.0) + ops.maximum(x, 1.0) + ops.clip(x, 0.0, 1.0)
    a = a + ops.select(ops.isfinite(x), 1.0, 0.0) + ops.fori_loop(0, 3, _float_body, x)
    a = a + ops.rint(x)
    code = ops.comp_code(0, 0, 34)
    h = ops.rng_hash(seed, 0, 1, 2, code)
    p, q = ops.rng_uniform_pair(seed, 0, 1, 2, code)
    a = a + ops.rng_uniform01(seed, 0, 1, 2, code) + p + q + ops.rng_normal(seed, 0, 1, 2, code)
    return a, h


def test_one_overload_per_name():
    """Every kernel name has a Numba implementation, and one jitted function that
    calls each name compiles and equals the Python bodies.

    Mutant: the ``erfc`` overload dropped -> ``OVERLOADED`` lacks it (and the
    compile fails with a typing error)."""
    assert ops_numba.OVERLOADED == frozenset(ops.KERNEL_NAMES)
    assert ops_numba.UNFUSED == ("sin", "cos", "pow")
    py_func = getattr(_call_every_name, "py_func", _call_every_name)
    called = set(re.findall(r"ops\.(\w+)\(", inspect.getsource(py_func)))
    assert called == set(ops.KERNEL_NAMES)
    a, h = _call_every_name(0.5, 12345)
    a_py, h_py = py_func(0.5, 12345)
    assert _same(a, a_py)
    assert int(h) == int(h_py)


# ---------------------------------------------------------------------------
# Math
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", TESTED_MATH)
def test_math_ops_bitwise(name):
    """Compiled = Python on the edge grid, by the domain rule; ``isfinite`` as a bool.

    Mutants: the ``cbrt`` overload through ``math.pow(abs(x), 1/3)`` with the
    sign -> red on negatives and most positives; the ``floor`` body without
    the sign of zero -> red at ``-0.0``."""
    pyf = getattr(ops, name)
    if name == "clip":
        def pyf(x):
            return ops.clip(x, 0.5, 2.0)
    if name in BINARY:
        cases = [(x, y) for x in GRID for y in SECOND]
    else:
        cases = [(x,) for x in GRID]
    bad, n_cmp, n_dom = _compare(pyf, _compiled(name), cases,
                                 zero_sign_free=name in ("minimum", "maximum"))
    assert not bad, (name, len(bad), bad[:5])
    assert n_cmp > len(GRID) // 4, (name, n_cmp, n_dom)


@njit
def _floor_of(x):
    return ops.floor(x)


def test_floor_of_an_integer_is_a_float():
    """``floor`` of an integer is a float in both: the value Python's body
    gives, also past 2**53, where the float rounds the integer.

    Mutant: the overload as ``np.floor(x)`` -> red (an int64 comes back)."""
    for value in (0, 3, -2, 2 ** 62 + 1):
        expect = ops.floor(value)
        got = _floor_of(np.int64(value))
        assert isinstance(expect, float) and isinstance(got, float), (value, expect, got)
        assert got == expect, (value, expect, got)


@njit
def _abs_of(x):
    return ops.abs(x)


@njit
def _abs_plus(n, x):
    return ops.abs(n) + x


@njit
def _abs_of_comparisons(x):
    return ops.abs(x > 0.0) + ops.abs(x > -1.0)


def test_abs_of_an_integer_is_a_float():
    """``abs`` of an integer is a float in both, exact also for the most
    negative 64-bit integer, whose magnitude no int64 holds.

    Mutant: the integer overload as ``abs(x)`` -> red (an int64 comes back,
    and ``abs(-2**63) + 1.0`` is negative); the body's NumPy boolean left a
    boolean -> red (``abs(np.True_)`` is not a float, and the sum of two
    is a logical or under ``NUMBA_DISABLE_JIT=1``)."""
    for value in (0, 5, -7, -2 ** 63, 2 ** 63 - 1):
        expect = ops.abs(value)
        got = _abs_of(np.int64(value))
        assert isinstance(expect, float) and isinstance(got, float), (value, expect, got)
        assert got == expect, (value, expect, got)
    assert _abs_plus(np.int64(-2 ** 63), 1.0) == ops.abs(-2 ** 63) + 1.0 == 2.0 ** 63
    assert ops.abs(True) == 1.0 and isinstance(ops.abs(np.int64(-3)), float)
    assert isinstance(ops.abs(np.True_), float) and ops.abs(np.False_) == 0.0
    # a comparison on a particle input is a NumPy boolean under NUMBA_DISABLE_JIT=1
    assert _abs_of_comparisons(np.float64(1.0)) == 2.0


def test_float32_and_integer_arguments_follow_the_body():
    """Every op on float32 and on integer arguments equals its Python body by
    the domain rule: the body computes in double precision, so the overloads
    widen their arguments first.

    Mutant: the unary math overloads without ``np.float64`` -> red
    (``sqrt(float32(0.1))`` is a float32 square root)."""
    f32 = [np.float32(v) for v in (0.1, 0.37, 1.5, -0.7, 2.0, 1e-3, 3.4e38, 1e-40)]
    ints = [np.int64(v) for v in (0, 1, 3, -2, 7)]
    bad = []
    for name in TESTED_MATH:
        pyf = getattr(ops, name)
        if name in BINARY:
            cases = [(a, b) for a in f32 for b in f32[:4]] + [(a, b) for a in ints for b in ints[:3]]
        else:
            cases = [(a,) for a in f32 + ints]
        if name == "clip":
            def pyf(x):
                return ops.clip(x, 0.5, 2.0)
        mismatches, _, _ = _compare(pyf, _compiled(name), cases)
        bad += [(name,) + m for m in mismatches]
    assert bad == []


@njit
def _pow_m1(x):
    return ops.pow(x, -1.0)


@njit
def _pow_half(x):
    return ops.pow(x, 0.5)


@njit
def _pow_two(x):
    return ops.pow(x, 2.0)


@njit
def _pow_three(x):
    return ops.pow(x, 3.0)


@njit
def _pow_base_two(x):
    return ops.pow(2.0, x)


@njit
def _wrapper_base_two(xs, out):
    for i in range(xs.shape[0]):
        out[i] = ops_numba._unfused_pow(2.0, xs[i])


@pytest.mark.parametrize("which", ["x^-1", "x^0.5", "x^2", "x^3", "2^x"])
def test_pow_constant_exponents(which):
    """``ops.pow`` with a literal exponent (or base), each in its own function with
    one call site, equals ``math.pow`` bitwise: LLVM does not rewrite it.  For
    ``2^x`` the C library wrapper is also called directly with the literal
    base in a loop (compiled code only), where a wrapper LLVM may optimise
    gets the constant propagated into it.

    Mutants: the ``pow`` overload as ``x ** y`` (or ``math.pow(x, y)``)
    without the wrapper -> red for ``x^0.5`` (``sqrt``) and ``2^x``
    (``exp2``) on this platform; ``x^-1``, ``x^2`` and ``x^3`` stay equal
    here (``1/x`` and the products are correctly rounded, as glibc ``pow``
    is); the wrapper without ``optnone`` -> red for ``2^x`` (the direct
    call)."""
    jitf, pyf = {
        "x^-1": (_pow_m1, lambda x: math.pow(x, -1.0)),
        "x^0.5": (_pow_half, lambda x: math.pow(x, 0.5)),
        "x^2": (_pow_two, lambda x: math.pow(x, 2.0)),
        "x^3": (_pow_three, lambda x: math.pow(x, 3.0)),
        "2^x": (_pow_base_two, lambda x: math.pow(2.0, x)),
    }[which]
    cases = [(x,) for x in GRID]
    if which == "2^x":   # also exponents near the fractional values exp2 rounds differently
        r = np.random.default_rng(11)
        cases += [(float(x),) for x in r.uniform(-1070.0, 1023.0, 4000)]
    bad, n_cmp, _ = _compare(pyf, jitf, cases)
    assert not bad, (which, len(bad), bad[:5])
    assert n_cmp > 0
    if which == "2^x" and not NOJIT:   # the wrapper has no Python form
        xs = np.random.default_rng(12).uniform(-1070.0, 1023.0, 200_000)
        out = np.empty_like(xs)
        _wrapper_base_two(xs, out)
        want = np.array([math.pow(2.0, x) for x in xs.tolist()])
        n_diff = int(np.count_nonzero(out.view(np.uint64) != want.view(np.uint64)))
        assert n_diff == 0, n_diff


@njit
def _sel_min_max(cond, a, b):
    return (ops.select(cond, a, b), ops.select(a < b, a, b), ops.minimum(a, b),
            ops.maximum(a, b), ops.clip(a, b, 2.0))


def test_select_min_max():
    """``select`` on a bool and on a comparison; ``minimum`` / ``maximum`` / ``clip``
    propagate NaN from either place; for ``(0.0, -0.0)`` only the value 0 is
    pinned. Python = compiled.

    Mutant: ``minimum`` as ``a if a < b else b`` -> red for ``minimum(NaN, 1.0)``."""
    pairs = [(1.0, 2.0), (2.0, 1.0), (NAN, 1.0), (1.0, NAN), (NAN, NAN), (INF, 1.0),
             (-INF, 1.0), (1.0, -INF), (0.0, -0.0), (-0.0, 0.0), (-3.5, -3.5)]
    for cond in (True, False):
        for a, b in pairs:
            got = _sel_min_max(cond, a, b)
            want = (ops.select(cond, a, b), ops.select(a < b, a, b), ops.minimum(a, b),
                    ops.maximum(a, b), ops.clip(a, b, 2.0))
            zeros = a == 0.0 and b == 0.0
            for k, (g, w) in enumerate(zip(got, want)):
                if zeros and k >= 2:
                    assert g == 0.0 and w == 0.0, (a, b, k, g, w)
                else:
                    assert _same(g, w), (cond, a, b, k, g, w)
            if a != a or b != b:
                assert math.isnan(ops.minimum(a, b)) and math.isnan(ops.maximum(a, b)), (a, b)
                assert all(math.isnan(v) for v in got[2:4]), (a, b, got)
                assert math.isnan(got[4]) and math.isnan(ops.clip(a, b, 2.0)), (a, b)
    assert ops.select(True, 1.0, 2.0) == 1.0 and ops.select(False, 1.0, 2.0) == 2.0
    assert _sel_min_max(True, 1.0, 2.0)[0] == 1.0 and _sel_min_max(False, 1.0, 2.0)[0] == 2.0


@njit
def _fori_float(x, n):
    return ops.fori_loop(0, n, _float_body, x)


@njit
def _fori_float_from(x, lo, hi):
    return ops.fori_loop(lo, hi, _float_body, x)


@njit
def _fori_tuple(w, d, nu, k, n):
    return ops.fori_loop(0, n, _physics_drag._newton_body, (w, d, nu, k))


def test_fori_loop():
    """``fori_loop`` with counts 0, 1, 5, 17, a float carry and the tuple carry of
    the drag kernel's Newton step (a helper of its module): compiled = Python.

    Mutant: the overload's loop starting at ``lower + 1`` -> red."""
    ops_numba.register_physics_modules(PHYSICS)
    for n in (0, 1, 5, 17):
        assert _same(_fori_float(3.0, n), ops.fori_loop(0, n, _float_body, 3.0)), n
        assert _same(_fori_float_from(3.0, 2, 2 + n), ops.fori_loop(2, 2 + n, _float_body, 3.0)), n
        want = ops.fori_loop(0, n, _physics_drag._newton_body, (1e-3, 2e-4, 1.2e-6, 3e-3))
        got = _fori_tuple(1e-3, 2e-4, 1.2e-6, 3e-3, n)
        assert len(got) == 4
        assert all(_same(g, w) for g, w in zip(got, want)), (n, got, want)
    assert ops.fori_loop(0, 0, _float_body, 3.0) == 3.0
    assert ops.fori_loop(0, 2, _float_body, 3.0) == (3.0 * 0.5 + 0) * 0.5 + 1


# ---------------------------------------------------------------------------
# sin and cos are never merged into sincos
# ---------------------------------------------------------------------------


@njit
def _ops_sin_cos(xs, s, c):
    for i in range(xs.shape[0]):
        s[i] = ops.sin(xs[i])
        c[i] = ops.cos(xs[i])


@njit
def _math_sin_cos(xs, s, c):
    for i in range(xs.shape[0]):
        s[i] = math.sin(xs[i])
        c[i] = math.cos(xs[i])


def _libm_sincos():
    """glibc ``sincos`` through ctypes, or None where the C library has none."""
    path = ctypes.util.find_library("m")
    if path is None:
        return None
    try:
        fn = ctypes.CDLL(path).sincos
    except (OSError, AttributeError):
        return None
    fn.restype = None
    fn.argtypes = [ctypes.c_double, ctypes.POINTER(ctypes.c_double),
                   ctypes.POINTER(ctypes.c_double)]

    def sincos(x):
        s, c = ctypes.c_double(), ctypes.c_double()
        fn(x, ctypes.byref(s), ctypes.byref(c))
        return s.value, c.value
    return sincos


def test_sin_cos_never_fused():
    """``ops.sin(x)`` and ``ops.cos(x)`` of one argument in one jitted loop equal
    ``math.sin`` / ``math.cos`` bitwise on 200,000 finite arguments and NaN;
    ``+-inf`` follow the domain rule.  The control, the same loop with
    ``math.sin`` / ``math.cos``, may be merged into ``sincos``: each of its
    differences equals glibc ``sincos`` (counted where ``sincos`` is found).

    Mutant: the ``sin`` and ``cos`` overloads through ``math.sin`` /
    ``math.cos`` -> the first assertion red on this machine (257 arguments
    differ, as many as in the control); on a C library whose ``sincos``
    agrees the mutant is not visible.  The ``sin`` overload alone through
    ``math.sin`` stays green: ``cos`` is still a call of its wrapper, so
    there is no pair to merge."""
    r = np.random.default_rng(3)
    xs = np.concatenate([r.uniform(-1e4, 1e4, 200_000),
                         [0.0, -0.0, NAN, 5e-324, -5e-324, 2.2e-308, -1e-310, 1e300, -1e300]])
    s = np.empty_like(xs)
    c = np.empty_like(xs)
    _ops_sin_cos(xs, s, c)
    want_s = np.array([math.sin(x) for x in xs.tolist()])
    want_c = np.array([math.cos(x) for x in xs.tolist()])
    finite = ~np.isnan(xs)
    assert np.isnan(s[~finite]).all() and np.isnan(c[~finite]).all()
    n_ops = int(np.count_nonzero((s.view(np.uint64) != want_s.view(np.uint64))[finite]
                                 | (c.view(np.uint64) != want_c.view(np.uint64))[finite]))
    assert n_ops == 0, n_ops

    for name in ("sin", "cos"):
        bad, _, n_dom = _compare(getattr(ops, name), _compiled(name), [(INF,), (-INF,)])
        assert not bad and n_dom == 2, (name, bad)

    s_m = np.empty_like(xs)
    c_m = np.empty_like(xs)
    _math_sin_cos(xs, s_m, c_m)
    diff = np.flatnonzero(finite & ((s_m.view(np.uint64) != want_s.view(np.uint64))
                                    | (c_m.view(np.uint64) != want_c.view(np.uint64))))
    n_diff = int(diff.size)
    sincos = _libm_sincos()
    if sincos is not None:
        n_explained = 0
        for i in diff.tolist():
            ls, lc = sincos(float(xs[i]))
            n_explained += _same(ls, s_m[i]) and _same(lc, c_m[i])
        assert n_diff == n_explained, (n_diff, n_explained)
    assert n_diff < 0.01 * xs.size, n_diff


# ---------------------------------------------------------------------------
# Draws
# ---------------------------------------------------------------------------


@njit
def _comp_code(a, b, c):
    return ops.comp_code(a, b, c)


def test_comp_code_matches_rng():
    """``ops.comp_code`` (Python and compiled) equals the compiled
    ``kelp.api.comp_code`` on the field edges and beyond them, and the checked
    ``comp_code_py`` inside the fields; the Python body returns an ``int``.

    Mutants: ``stream_id << 8`` -> red; the final ``& (2**64 - 1)`` dropped ->
    red at ``sub_step = 2**32``."""
    inside = [(s, t, m) for s in (0, 1, 2**32 - 1) for t in (0, 1, 2**16 - 1)
              for m in (0, 1, 10, 11, 31, 32, 2**16 - 1)]
    outside = [(0, 2**16, 0), (0, 0, 2**17), (2**32, 0, 0), (2**32 + 5, 2**16 + 3, 2**17 + 1),
               (2**64 - 1, 2**64 - 1, 2**64 - 1)]
    for args in inside + outside:
        # a Python int >= 2**63 does not pass into compiled code: uint64 there
        typed = tuple(np.uint64(a) for a in args) if max(args) >= 2**63 else args
        want = int(rng.comp_code(*typed))
        got_py = ops.comp_code(*args)
        assert type(got_py) is int, args
        assert got_py == want, (args, got_py, want)
        assert int(_comp_code(*typed)) == want, args
        if args in inside:
            assert rng.comp_code_py(*args) == want, args
    assert ops.comp_code(2**32, 0, 0) == 0
    for args, want in (((np.int64(1), 0, np.uint64(34)), (1 << 32) | 34),
                       ((0, 0, np.uint64(34)), 34)):
        got = ops.comp_code(*args)
        assert type(got) is int and got == want, (args, got)


def _draw_keys(n: int = 12_000):
    r = np.random.default_rng(5)
    seeds = np.concatenate([np.array([0, 1, 2**63, 2**64 - 1], dtype=np.uint64),
                            r.integers(0, 2**64, 60, dtype=np.uint64)])
    codes = np.array([0, 1, 10, 11, rng.comp_code_py(0, 0, 32), rng.comp_code_py(3, 2, 40)],
                     dtype=np.uint64)
    pid = r.integers(0, 2**40, n, dtype=np.uint64)
    pid[:3] = (0, 1, 2**40)
    return (r.choice(seeds, n), r.choice(np.array([0, 3], dtype=np.uint64), n), pid,
            r.choice(np.array([0, 1, 2**40], dtype=np.uint64), n), r.choice(codes, n))


@njit
def _draw_hash(k0, k1, k2, k3, k4, out):
    for i in range(out.shape[0]):
        out[i] = ops.rng_hash(k0[i], k1[i], k2[i], k3[i], k4[i])


@njit
def _draw_uniform01(k0, k1, k2, k3, k4, out):
    for i in range(out.shape[0]):
        out[i] = ops.rng_uniform01(k0[i], k1[i], k2[i], k3[i], k4[i])


@njit
def _draw_pair(k0, k1, k2, k3, k4, out, out2):
    for i in range(out.shape[0]):
        out[i], out2[i] = ops.rng_uniform_pair(k0[i], k1[i], k2[i], k3[i], k4[i])


@njit
def _draw_normal(k0, k1, k2, k3, k4, out):
    for i in range(out.shape[0]):
        out[i] = ops.rng_normal(k0[i], k1[i], k2[i], k3[i], k4[i])


def _core(name, key):
    """The built-in draw of ``name`` (called with ``uint64`` keys: the core's own
    compiled signatures)."""
    k = tuple(np.uint64(v) for v in key)
    if name == "rng_hash":
        return int(diffusion._philox_uint64(*k))
    if name == "rng_uniform01":
        return beaching._u01(*key)
    if name == "rng_uniform_pair":
        return diffusion._uint64_to_two_uniforms(np.uint64(diffusion._philox_uint64(*k)))
    return diffusion._standard_normal(*k)


# with the JIT off the built-in hash runs on numpy uint64 scalars, which warn on wrap-around
@pytest.mark.filterwarnings("ignore:overflow encountered in scalar:RuntimeWarning")
@pytest.mark.parametrize("name", ["rng_hash", "rng_uniform01", "rng_uniform_pair", "rng_normal"])
def test_draws_match_the_core(name):
    """On 12,000 keys (edge seeds and random 64-bit seeds, realizations 0 and 3,
    particles up to ``2**40``, steps 0, 1, ``2**40``, the core components and
    two module codes) the Python body and the compiled draw equal the built-in
    draw bitwise.

    Mutants: the uniform as ``float(h) * 2**-64`` -> red; the pair's halves
    swapped -> red; ``rng_normal`` with ``sin`` -> red; the hash with two keys
    swapped -> red."""
    keys = _draw_keys()
    n = keys[0].shape[0]
    if name == "rng_hash":
        out = np.empty(n, dtype=np.uint64)
        _draw_hash(*keys, out)
        compiled = [int(v) for v in out]
    elif name == "rng_uniform_pair":
        out, out2 = np.empty(n), np.empty(n)
        _draw_pair(*keys, out, out2)
        compiled = list(zip(out.tolist(), out2.tolist()))
    else:
        out = np.empty(n)
        (_draw_uniform01 if name == "rng_uniform01" else _draw_normal)(*keys, out)
        compiled = out.tolist()
    pyf = getattr(ops, name)
    rows = list(zip(*(k.tolist() for k in keys)))
    bad = []
    for i, key in enumerate(rows):
        core = _core(name, key)
        py = pyf(*key)
        if name == "rng_hash":
            ok = type(py) is int and py == core == compiled[i]
        elif name == "rng_uniform_pair":
            ok = (len(py) == 2 and all(_same(a, b) for a, b in zip(py, core))
                  and all(_same(a, b) for a, b in zip(compiled[i], core)))
        else:
            ok = _same(py, core) and _same(compiled[i], core)
        if not ok:
            bad.append((key, py, compiled[i], core))
    assert not bad, (name, len(bad), bad[:3])


# ---------------------------------------------------------------------------
# The test physics modules
# ---------------------------------------------------------------------------


@njit(parallel=True)
def _drive_physics(d, rho_p, rho_w, nu_w, sigma_w, seed, real_id, pid0, g, module_id,
                   out_s, out_d):
    for i in prange(d.shape[0]):
        out_s[i] = _physics_settling.settling_velocity(d[i], rho_p[i], rho_w[i], nu_w[i])
        out_d[i] = _physics_drag.drag_velocity(d[i], rho_p[i], rho_w[i], nu_w[i], sigma_w[i],
                                               seed, real_id, pid0 + np.uint64(i), g, module_id)


def _physics_inputs(p: int = 20_000):
    r = np.random.default_rng(13)
    d = r.uniform(1e-6, 2e-3, p)
    d[r.random(p) < 0.1] = 0.0
    rho_w = r.uniform(1020.0, 1030.0, p)
    rho_p = r.uniform(900.0, 2700.0, p)
    rho_p[:40] = rho_w[:40]
    nu_w = r.uniform(1.0e-6, 1.8e-6, p)
    sigma_w = r.uniform(0.0, 1e-3, p)
    return d, rho_p, rho_w, nu_w, sigma_w


def test_physics_python_equals_numba():
    """The two test kernels, called per particle from a hand-written parallel
    jitted loop over 20,000 inputs (10 % with ``d = 0``, a few as dense as the
    water), equal a Python loop over the same functions bitwise, and are finite.

    Mutant: the ``cbrt`` overload through ``pow`` -> red."""
    ops_numba.register_physics_modules(PHYSICS)
    d, rho_p, rho_w, nu_w, sigma_w = _physics_inputs()
    p = d.shape[0]
    seed, real_id, pid0, g, module_id = 2**63 + 12345, 3, 1_000, 17, 34
    out_s, out_d = np.empty(p), np.empty(p)
    _drive_physics(d, rho_p, rho_w, nu_w, sigma_w, np.uint64(seed), np.uint64(real_id),
                   np.uint64(pid0), np.uint64(g), np.uint64(module_id), out_s, out_d)
    ref_s = np.array([_physics_settling.settling_velocity(d[i], rho_p[i], rho_w[i], nu_w[i])
                      for i in range(p)])
    ref_d = np.array([_physics_drag.drag_velocity(d[i], rho_p[i], rho_w[i], nu_w[i], sigma_w[i],
                                                  seed, real_id, pid0 + i, g, module_id)
                      for i in range(p)])
    assert np.isfinite(ref_s).all() and np.isfinite(ref_d).all()
    zero = d == 0.0
    assert (ref_s[zero] == 0.0).all()
    n_s = int(np.count_nonzero(out_s.view(np.uint64) != ref_s.view(np.uint64)))
    n_d = int(np.count_nonzero(out_d.view(np.uint64) != ref_d.view(np.uint64)))
    assert (n_s, n_d) == (0, 0)


_REG_SOURCE = '''
from kelp.api import ops

SCALE = 2.0


def _helper(x):
    return ops.sqrt(x) * SCALE


def kernel(x):
    return _helper(x) + 1.0
'''


def test_register_physics_modules_is_idempotent(tmp_path, monkeypatch):
    """Two calls register each function of a module once; the module attributes
    stay the Python functions; a string in place of a sequence is refused.

    Mutant: no id set -> each function registered twice (Numba accepts the
    second registration, so only the count shows it)."""
    name = "physics_reg_" + uuid.uuid4().hex[:12]
    (tmp_path / f"{name}.py").write_text(_REG_SOURCE)
    monkeypatch.syspath_prepend(str(tmp_path))
    calls = []
    real = ops_numba.register_jitable

    def spy(*args, **kwargs):
        decorate = real(*args, **kwargs)

        def wrapped(fn):
            calls.append((fn.__qualname__, kwargs.get("inline")))
            return decorate(fn)
        return wrapped
    monkeypatch.setattr(ops_numba, "register_jitable", spy)
    try:
        ops_numba.register_physics_modules((name,))
        ops_numba.register_physics_modules([name])
        mod = sys.modules[name]
        assert sorted(calls) == [("_helper", "never"), ("kernel", "never")]
        assert mod.kernel(4.0) == 5.0

        @njit
        def call(x):
            return mod.kernel(x)
        assert _same(call(2.0), mod.kernel(2.0))
    finally:
        sys.modules.pop(name, None)

    ops_numba.register_physics_modules(PHYSICS)
    ops_numba.register_physics_modules(PHYSICS)
    fn = _physics_settling.settling_velocity
    assert inspect.isfunction(fn) and fn.__module__ == "tests._physics_settling"
    assert sys.modules["tests._physics_settling"].settling_velocity is fn
    assert _physics_settling.KERNEL_FUNCTIONS == (fn,)
    assert _physics_drag.KERNEL_FUNCTIONS == (_physics_drag.drag_velocity,)
    assert math.isfinite(fn(1e-4, 2650.0, 1025.0, 1.3e-6))
    with pytest.raises(TypeError, match="sequence of module names"):
        ops_numba.register_physics_modules("tests._physics_drag")
