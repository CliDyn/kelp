"""TEOS-10 sigma2 (potential density anomaly at 2000 dbar) of the statistics.

The pinned values are TEOS-10 sigma2 of Reference Salinity and Conservative
Temperature from potential temperature (``sigma2_teos10``), and of
Conservative Temperature and Absolute Salinity taken as given
(``sigma2_teos10_ct_sa``), as the GSW toolbox gives them; they need no
``gsw`` installation.  The ``gsw`` comparisons run only where the package is
installed.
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


# ---------------------------------------------------------------------------
# Conservative Temperature and Absolute Salinity taken as given
# ---------------------------------------------------------------------------

# (SA in g/kg, CT in degC, sigma2 in kg m-3): gsw.sigma2(SA, CT), equal to the
# 75-term polynomial of these inputs bit for bit
PINNED_CT_SA_ROWS = [
    (35.16504, 10.0, 35.764096176691055),
    (34.85, 2.0, 36.925301515705314),
    (34.17, -1.8, 36.81904524468655),
    (36.68, 25.0, 32.758221286182106),
    (34.0, 0.5, 36.448896067390706),
    (35.0, 0.0, 37.29073981593706),
    (0.0, 0.0, 9.785058307894246),
    (42.0, 40.0, 30.800245407606553),
    (0.0, 40.0, 1.3250291749550343),
    (42.0, -2.5, 43.08747518412429),
    (40.7, 33.5, 32.56828824298759),
    (35.0, 10.0, 35.638843349097215),
]


def _kernel_ct_sa(ct: np.ndarray, sa: np.ndarray) -> np.ndarray:
    out = np.empty(ct.shape[0], dtype=np.float64)
    eos._sigma2_ct_sa_kernel(np.ascontiguousarray(ct, dtype=np.float64),
                             np.ascontiguousarray(sa, dtype=np.float64), out)
    return out


def _kernel_ct_sa_python(ct: np.ndarray, sa: np.ndarray) -> np.ndarray:
    """The CT/SA kernel's source run by the interpreter (as with the JIT disabled)."""
    out = np.empty(ct.shape[0], dtype=np.float64)
    py_func = getattr(eos._sigma2_ct_sa_kernel, "py_func", eos._sigma2_ct_sa_kernel)
    py_func(np.ascontiguousarray(ct, dtype=np.float64),
            np.ascontiguousarray(sa, dtype=np.float64), out)
    return out


def test_sigma2_ct_sa_pinned_values():
    """Mutants: SA multiplied by ``UPS`` again, or CT converted as if it were
    potential temperature -> every row differs."""
    sa = np.array([r[0] for r in PINNED_CT_SA_ROWS])
    ct = np.array([r[1] for r in PINNED_CT_SA_ROWS])
    want = np.array([r[2] for r in PINNED_CT_SA_ROWS])
    got = eos.sigma2_teos10_ct_sa(ct, sa)
    assert got.dtype == np.float64
    for i, (a, t, w) in enumerate(PINNED_CT_SA_ROWS):
        assert got[i] == w, (a, t, repr(float(got[i])), repr(w))
    assert np.array_equal(eos._sigma2_ct_sa_numpy(ct, sa), want)
    assert np.array_equal(_kernel_ct_sa_python(ct, sa), want)


def test_sigma2_ct_sa_equals_gsw():
    gsw = pytest.importorskip("gsw")
    sa_axis = np.linspace(0.0, 42.0, 85)
    ct_axis = np.linspace(-2.5, 40.0, 86)
    sa_grid, ct_grid = np.meshgrid(sa_axis, ct_axis, indexing="ij")
    ct_r, sa_r = _random_points(seed=7)
    ct = np.concatenate([ct_grid.ravel(), ct_r])
    sa = np.concatenate([sa_grid.ravel(), sa_r])
    ref = np.asarray(gsw.sigma2(sa, ct), dtype=np.float64)
    got = eos.sigma2_teos10_ct_sa(ct, sa)
    n_unequal = int(np.count_nonzero(got != ref))
    print(f"gsw {gsw.__version__}: {n_unequal} of {ct.size} points bitwise unequal, "
          f"max |diff| {float(np.max(np.abs(got - ref))):.3e} kg m-3")
    np.testing.assert_allclose(got, ref, atol=1e-12, rtol=0)


def test_sigma2_ct_sa_of_converted_inputs_is_the_eos80_path():
    """Reference Salinity and Conservative Temperature formed from practical
    salinity and potential temperature give the eos80 path's bits: both
    conventions run one polynomial, and the eos80 path is unchanged."""
    pt_r, sp_r = _random_points()
    pt = np.concatenate([pt_r, [r[1] for r in PINNED_ROWS]])
    sp = np.concatenate([sp_r, [r[0] for r in PINNED_ROWS]])
    sa = sp * eos.UPS
    got = eos.sigma2_teos10_ct_sa(eos._ct_from_pt(sa, pt), sa)
    assert np.array_equal(got, eos.sigma2_teos10(pt, sp))


def test_sigma2_ct_sa_kernel_equals_fallback_bitwise():
    if not eos._HAVE_NUMBA:  # pragma: no cover
        pytest.skip("Numba not installed")
    ct, sa = _random_points()
    fast = _kernel_ct_sa(ct, sa)
    slow = eos._sigma2_ct_sa_numpy(ct, sa)
    assert np.all(np.isfinite(fast))
    n_unequal = int(np.count_nonzero(fast != slow))
    assert np.array_equal(fast, slow), f"{n_unequal} of {ct.size} points differ"
    # The interpreted kernel (JIT disabled) gives the same bits.
    assert np.array_equal(_kernel_ct_sa_python(ct[:500], sa[:500]), slow[:500])


def test_sigma2_ct_sa_nan_inputs(monkeypatch):
    """NaN where an input is not finite or SA < 0, also an SA so small that
    ``SFAC * SA`` underflows to -0.0.  Mutant: ``sa < 0`` dropped from the
    rule -> the negative salinities give finite values."""
    nan, inf = math.nan, math.inf
    tiny_negative = float(np.nextafter(0.0, -1.0))
    ct = np.array([nan, 10.0, inf, 10.0, -inf, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0])
    sa = np.array([35.0, nan, 35.0, inf, 35.0, -inf, -0.01, -1.0, -30.0, tiny_negative, 35.0, 0.0])
    want_nan = np.array([True] * 10 + [False, False])
    results = {
        "public": eos.sigma2_teos10_ct_sa(ct, sa),
        "fallback": eos._sigma2_ct_sa_numpy(ct, sa),
        "interpreted kernel": _kernel_ct_sa_python(ct, sa),
    }
    if eos._HAVE_NUMBA:
        results["compiled kernel"] = _kernel_ct_sa(ct, sa)
    monkeypatch.setattr(eos, "_HAVE_NUMBA", False)
    results["public without Numba"] = eos.sigma2_teos10_ct_sa(ct, sa)
    for path, got in results.items():
        assert np.array_equal(np.isnan(got), want_nan), (path, got)
        assert got[10] == PINNED_CT_SA_ROWS[11][2], path


def test_sigma2_ct_sa_without_jit_runs_the_numpy_fallback(monkeypatch):
    if not eos._HAVE_NUMBA:  # pragma: no cover
        pytest.skip("Numba not installed")

    def element_loop(*args):
        raise AssertionError("the kernel's loop ran although the JIT is disabled")

    ct, sa = _random_points(n=200)
    want = eos._sigma2_ct_sa_numpy(ct, sa)
    monkeypatch.setattr(eos._numba_config, "DISABLE_JIT", True)
    monkeypatch.setattr(eos, "_sigma2_ct_sa_kernel", element_loop)
    assert np.array_equal(eos.sigma2_teos10_ct_sa(ct, sa), want)


def test_sigma2_ct_sa_keeps_the_shape_and_promotes_float32():
    ct = np.full((2, 3), 10.0)
    sa = np.full((2, 3), 35.0)
    got = eos.sigma2_teos10_ct_sa(ct, sa)
    assert got.shape == (2, 3)
    assert np.all(got == PINNED_CT_SA_ROWS[11][2])
    assert eos.sigma2_teos10_ct_sa(np.empty(0), np.empty(0)).shape == (0,)
    with pytest.raises(ValueError, match="shape"):
        eos.sigma2_teos10_ct_sa(np.zeros(3), np.zeros(4))
    ct_r, sa_r = _random_points(n=2000, seed=3)
    ct32, sa32 = ct_r.astype(np.float32), sa_r.astype(np.float32)
    got32 = eos.sigma2_teos10_ct_sa(ct32, sa32)
    assert got32.dtype == np.float64
    want = eos.sigma2_teos10_ct_sa(ct32.astype(np.float64), sa32.astype(np.float64))
    assert np.array_equal(got32, want)
    assert np.array_equal(eos._sigma2_ct_sa_numpy(ct32, sa32), want)
