"""TEOS-10 sigma2 (potential density anomaly at 2000 dbar) of the statistics.

The pinned values are TEOS-10 sigma2 of Reference Salinity and Conservative
Temperature from potential temperature, as the GSW toolbox gives them; they
need no ``gsw`` installation.  The ``gsw`` comparison runs only where the
package is installed.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from kelp.statistics import eos

# (SP, pt in degC, sigma2 in kg m-3)
PINNED_ROWS = [
    (35.0, 10.0, 35.76627025725111),
    (34.7, 2.0, 36.935989178261025),
    (34.0, -1.8, 36.8110403058638),
    (36.5, 25.0, 32.771247751452165),
    (33.8, 0.5, 36.41643924439245),
    (34.9, 0.0, 37.34140252525913),
    (35.0, 20.0, 33.21721223750751),
    (34.5, -1.9, 37.217302768531),
    # corners of the range SP 0-42, pt -2.5-40, and warm salty water where the
    # order of the highest temperature terms shows in the last bit
    (0.0, 0.0, 9.7850051964067),
    (42.0, 40.0, 31.09028077485982),
    (0.0, 40.0, 0.5762615039280945),
    (42.0, -2.5, 43.24528370299549),
    (40.5, 33.5, 32.65770898827691),
]


def _random_points(n: int = 20000, seed: int = 1):
    rng = np.random.default_rng(seed)
    sp = rng.uniform(30.0, 38.0, n)
    pt = rng.uniform(-2.0, 30.0, n)
    return pt, sp


def _kernel(pt: np.ndarray, sp: np.ndarray) -> np.ndarray:
    out = np.empty(pt.shape[0], dtype=np.float64)
    eos._sigma2_kernel(np.ascontiguousarray(pt, dtype=np.float64),
                       np.ascontiguousarray(sp, dtype=np.float64), out)
    return out


def _kernel_python(pt: np.ndarray, sp: np.ndarray) -> np.ndarray:
    """The kernel's source run by the interpreter (as with the JIT disabled)."""
    out = np.empty(pt.shape[0], dtype=np.float64)
    py_func = getattr(eos._sigma2_kernel, "py_func", eos._sigma2_kernel)
    py_func(np.ascontiguousarray(pt, dtype=np.float64),
            np.ascontiguousarray(sp, dtype=np.float64), out)
    return out


def test_sigma2_pinned_values():
    sp = np.array([r[0] for r in PINNED_ROWS])
    pt = np.array([r[1] for r in PINNED_ROWS])
    want = np.array([r[2] for r in PINNED_ROWS])
    got = eos.sigma2_teos10(pt, sp)
    assert got.dtype == np.float64
    for i, (s, t, w) in enumerate(PINNED_ROWS):
        assert got[i] == w, (s, t, repr(float(got[i])), repr(w))
    assert np.array_equal(eos._sigma2_numpy(pt, sp), want)
    assert np.array_equal(_kernel_python(pt, sp), want)
    # Conservative Temperature of Reference Salinity SR(35) at pt = 10 degC.
    assert eos._ct_from_pt(35.0 * eos.UPS, 10.0) == 9.989811727177308
    assert 35.0 * eos.UPS == eos.SSO


def test_sigma2_kernel_equals_fallback_bitwise():
    if not eos._HAVE_NUMBA:  # pragma: no cover
        pytest.skip("Numba not installed")
    pt, sp = _random_points()
    fast = _kernel(pt, sp)
    slow = eos._sigma2_numpy(pt, sp)
    assert np.all(np.isfinite(fast))
    n_unequal = int(np.count_nonzero(fast != slow))
    assert np.array_equal(fast, slow), f"{n_unequal} of {pt.size} points differ"
    # The interpreted kernel (JIT disabled) gives the same bits.
    assert np.array_equal(_kernel_python(pt[:500], sp[:500]), slow[:500])


def test_sigma2_equals_gsw():
    gsw = pytest.importorskip("gsw")
    sp_axis = np.linspace(0.0, 42.0, 85)
    pt_axis = np.linspace(-2.5, 40.0, 86)
    sp_grid, pt_grid = np.meshgrid(sp_axis, pt_axis, indexing="ij")
    pt_r, sp_r = _random_points(seed=7)
    pt = np.concatenate([pt_grid.ravel(), pt_r])
    sp = np.concatenate([sp_grid.ravel(), sp_r])
    sr = gsw.SR_from_SP(sp)
    ref = np.asarray(gsw.sigma2(sr, gsw.CT_from_pt(sr, pt)), dtype=np.float64)
    got = eos.sigma2_teos10(pt, sp)
    n_unequal = int(np.count_nonzero(got != ref))
    print(f"gsw {gsw.__version__}: {n_unequal} of {pt.size} points bitwise unequal, "
          f"max |diff| {float(np.max(np.abs(got - ref))):.3e} kg m-3")
    np.testing.assert_allclose(got, ref, atol=1e-12, rtol=0)


def test_sigma2_nan_inputs(monkeypatch):
    nan, inf = math.nan, math.inf
    tiny_negative = float(np.nextafter(0.0, -1.0))
    pt = np.array([nan, 10.0, inf, 10.0, -inf, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0])
    sp = np.array([35.0, nan, 35.0, inf, 35.0, -inf, -0.01, -1.0, -30.0, tiny_negative, 35.0, 0.0])
    want_nan = np.array([True] * 10 + [False, False])
    results = {
        "public": eos.sigma2_teos10(pt, sp),
        "fallback": eos._sigma2_numpy(pt, sp),
        "interpreted kernel": _kernel_python(pt, sp),
    }
    if eos._HAVE_NUMBA:
        results["compiled kernel"] = _kernel(pt, sp)
    monkeypatch.setattr(eos, "_HAVE_NUMBA", False)
    results["public without Numba"] = eos.sigma2_teos10(pt, sp)
    for path, got in results.items():
        assert np.array_equal(np.isnan(got), want_nan), (path, got)
        assert got[10] == PINNED_ROWS[0][2], path


def test_sigma2_without_jit_runs_the_numpy_fallback(monkeypatch):
    if not eos._HAVE_NUMBA:  # pragma: no cover
        pytest.skip("Numba not installed")

    def element_loop(*args):
        raise AssertionError("the kernel's loop ran although the JIT is disabled")

    pt, sp = _random_points(n=200)
    want = eos._sigma2_numpy(pt, sp)
    monkeypatch.setattr(eos._numba_config, "DISABLE_JIT", True)
    monkeypatch.setattr(eos, "_sigma2_kernel", element_loop)
    assert np.array_equal(eos.sigma2_teos10(pt, sp), want)


def test_sigma2_float32_inputs_equal_the_promoted_float64_result():
    pt, sp = _random_points(n=2000, seed=3)
    pt32 = pt.astype(np.float32)
    sp32 = sp.astype(np.float32)
    got = eos.sigma2_teos10(pt32, sp32)
    assert got.dtype == np.float64
    want = eos.sigma2_teos10(pt32.astype(np.float64), sp32.astype(np.float64))
    assert np.array_equal(got, want)
    assert np.array_equal(eos._sigma2_numpy(pt32, sp32), want)


def test_sigma2_kelvin_first_row():
    theta_k = 283.15
    pt = theta_k - 273.15
    assert pt == 10.0
    got = eos.sigma2_teos10(np.array([pt]), np.array([35.0]))
    assert got[0] == PINNED_ROWS[0][2]


def test_sigma2_keeps_the_shape_and_refuses_unequal_shapes():
    pt = np.full((2, 3), 10.0)
    sp = np.full((2, 3), 35.0)
    got = eos.sigma2_teos10(pt, sp)
    assert got.shape == (2, 3)
    assert np.all(got == PINNED_ROWS[0][2])
    assert eos.sigma2_teos10(np.empty(0), np.empty(0)).shape == (0,)
    with pytest.raises(ValueError, match="shape"):
        eos.sigma2_teos10(np.zeros(3), np.zeros(4))
