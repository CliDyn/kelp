"""The nine settling and rise laws of ``kelp.api.seawater`` against published and reference values.

The reference numbers were computed from the printed equations of each paper (the implicit ones
by bisection) or with ``tests/_seawater_reference.py``, the NumPy transcription the conformance
test compares with.  ``delta`` is the relative excess density, ``w`` positive down.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from kelp.api import ops, seawater
from tests import _seawater_reference as ref

NU = 1.0e-6
RHO_W = 1025.0
LAWS = ref.LAWS


def _delta(rho_p):
    return (rho_p - RHO_W) / RHO_W


def _w(law, p, delta, nu):
    """``seawater.w_<law>`` of one particle ``p`` (``a``, ``b``, ``c``, ``powers``, ``is_fibre``,
    ``Lp``, ``delta_f``, ``gamma_f``, as the reference's ``w_sink``)."""
    function = getattr(seawater, f"w_{law}")
    a, b, c = p["a"], p["b"], p["c"]
    d = seawater.d_equi(a, b, c)
    if law == "francalanci2021":
        return function(a, b, c, delta, nu)
    if law == "maggi2013":
        return function(d, p["Lp"], p["delta_f"], p["gamma_f"], delta, nu)
    shape = seawater.csf(a, b, c)
    if law == "dietrich1982":
        return function(d, delta, nu, shape, p["powers"])
    if law.startswith("waldschlager"):
        return function(d, c, delta, nu, shape, p["powers"], p["is_fibre"])
    return function(d, delta, nu)


def test_stokes_limits():
    """The ratio to Stokes' law at ``d* = 1e-4``: 1 for the sphere laws, the known constants for
    the sand laws and 1.2 for the fragment law."""
    delta = 1.65
    d = 1e-4 / math.cbrt(delta * seawater.G / (NU * NU))
    stokes = seawater.w_stokes(d, delta, NU)
    ratio = {
        "cheng2009": seawater.w_cheng2009(d, delta, NU),
        "francalanci2021": seawater.w_francalanci2021(d, d, d, delta, NU),
        "maggi2013": seawater.w_maggi2013(d, d, 3.0, 0.0, delta, NU),
        "dietrich1982": seawater.w_dietrich1982(d, delta, NU, 1.0, 6.0),
    }
    for law, w in ratio.items():
        assert w / stokes == pytest.approx(1.0, rel=1e-6), law
    assert seawater.w_cheng1997(d, delta, NU) / stokes == pytest.approx(0.7482459487350708, rel=1e-12)
    assert seawater.w_zhiyao2008(d, delta, NU) / stokes == pytest.approx(0.7446687860531737, rel=1e-12)
    w = seawater.w_waldschlager2019_symmetric(d, d, delta, NU, 1.0, 6.0, 0.0)
    assert w / stokes == pytest.approx(1.1999998450806948, rel=1e-12)


@pytest.mark.parametrize("size, l_p, delta_f, gamma_f, want", [
    (1e-4, 1e-6, 2.4, -0.01, 6.824812638523259e-4),
    (2e-5, 1e-6, 2.4, -0.01, 1.0350327716509804e-4),
    (5e-4, 4.5e-6, 2.9, -0.01, 3.073317021712744e-2),
])
def test_maggi(size, l_p, delta_f, gamma_f, want):
    """Mineral and biological aggregates of primary particles of 2500 kg m-3 (Maggi 2013, Eq. 11
    with Eq. 13); the first sinks 59 m a day."""
    w = seawater.w_maggi2013(size, l_p, delta_f, gamma_f, _delta(2500.0), NU)
    assert w == pytest.approx(want, rel=1e-12)
    if size == 1e-4:
        assert w * 86400.0 == pytest.approx(58.966, abs=5e-4)


@pytest.mark.parametrize("a, b, c, want", [(4e-3, 2e-3, 5e-4, 5.2306660107329574e-2),
                                           (2e-3, 1e-4, 1e-4, 3.7703162863074397e-3)],
                         ids=["flat", "fibre"])
def test_francalanci(a, b, c, want):
    """A flat fragment and a fibre of 1300 kg m-3 (Francalanci et al. 2021, Eq. 18).

    Mutant: the shape factor ``E`` with the longest axis, as Eq. 17 prints it -> red."""
    assert seawater.w_francalanci2021(a, b, c, _delta(1300.0), NU) == pytest.approx(want, rel=1e-12)


@pytest.mark.parametrize("law, particle, rho_p, want", [
    ("waldschlager2019_symmetric", "fibre", 1300.0, 4.868691145083118e-3),
    ("waldschlager2019_original", "fibre", 1300.0, 7.776790668080077e-3),
    ("waldschlager2019_symmetric", "fragment", 900.0, -1.8541948177105087e-2),
    ("waldschlager2019_original", "fragment", 1300.0, 5.455063951195801e-2),
], ids=["eq13", "eq11", "eq12", "eq10"])
def test_waldschlager(law, particle, rho_p, want):
    """A 2 x 0.1 x 0.1 mm fibre and a 4 x 1 x 0.8 mm fragment through each published equation
    (Waldschlaeger and Schuettrumpf 2019, Eqs. 10-14 solved by bisection).

    Mutant: the equivalent diameter in place of the shortest axis for a fibre -> red."""
    p = {"fibre": dict(a=2e-3, b=1e-4, c=1e-4, powers=6.0, is_fibre=1.0),
         "fragment": dict(a=4e-3, b=1e-3, c=8e-4, powers=2.0, is_fibre=0.0)}[particle]
    assert _w(law, p, _delta(rho_p), NU) == pytest.approx(want, rel=1e-12)


def test_waldschlager_roundness_unused_for_fibres():
    """A fibre's roundness does not enter, 0 included."""
    p = dict(a=2e-3, b=1e-4, c=1e-4, is_fibre=1.0)
    for law in ("waldschlager2019_symmetric", "waldschlager2019_original"):
        for delta in (-0.2, 0.3):
            got = {_w(law, dict(p, powers=powers), delta, NU) for powers in (0.0, 2.0, 6.0)}
            assert len(got) == 1, (law, delta, got)


def test_dietrich():
    """A natural grain (CSF 0.7, roundness 3.5) against a sphere at ``D* = 1.265e5``: about 0.68
    (Dietrich 1982, p. 1623).

    At ``D* = 0.05`` exactly Eq. 9 holds, not Eq. 8, and above ``D* = 5e9`` the logarithm in
    Eqs. 9, 16 and 18 stays at that of ``5e9``.

    Mutants: ``<=`` at the switch -> red; no upper clip -> red."""
    delta = 1.65
    d = math.cbrt(1.265e5 * (NU * NU) / (delta * seawater.G))
    ratio = (seawater.w_dietrich1982(d, delta, NU, 0.7, 3.5)
             / seawater.w_dietrich1982(d, delta, NU, 1.0, 6.0))
    assert ratio == pytest.approx(0.685349191030858, rel=1e-12)

    at_switch = 0.05 / seawater.G
    assert at_switch * seawater.G == 0.05
    w = seawater.w_dietrich1982(1.0, at_switch, 1.0, 1.0, 6.0)
    assert w == pytest.approx(0.0026499062581997147, rel=1e-12)

    assert 1.65 * seawater.G * 0.08**3 / (NU * NU) > 5e9
    w = seawater.w_dietrich1982(0.08, 1.65, NU, 0.7, 3.5)
    assert w == pytest.approx(0.967975514859, rel=1e-12)


@pytest.mark.parametrize("law", LAWS)
def test_nan_input(law):
    """A NaN size, excess density or viscosity gives NaN; in ``maggi2013`` so does every other
    argument of its own.

    Mutant: the guard of ``maggi2013`` taken by ``den > 0`` -> 0.0, red."""
    p = dict(a=4e-3, b=1e-3, c=8e-4, powers=2.0, is_fibre=0.0,
             Lp=1e-6, delta_f=2.4, gamma_f=-0.01)
    assert math.isfinite(_w(law, p, 0.1, NU))
    bad = [(dict(p, a=math.nan), 0.1, NU), (p, math.nan, NU), (p, 0.1, math.nan)]
    if law == "maggi2013":
        bad += [(dict(p, **{key: math.nan}), 0.1, NU) for key in ("Lp", "delta_f", "gamma_f")]
    for case in bad:
        assert math.isnan(_w(law, *case)), case
        if law == "maggi2013":
            q, delta, nu = case
            d = seawater.d_equi(q["a"], q["b"], q["c"])
            assert math.isnan(ref.w_maggi2013(d, q["Lp"], q["delta_f"], q["gamma_f"], delta, nu)), case


def _random_particles(n=500):
    rng = np.random.default_rng(5)
    a = rng.uniform(1e-5, 5e-3, n)
    b = a * rng.uniform(0.3, 1.0, n)
    c = b * rng.uniform(0.3, 1.0, n)
    p = {"a": a, "b": b, "c": np.maximum(c, 0.21 * np.sqrt(a * b)),
         "powers": rng.uniform(2.0, 6.0, n), "is_fibre": rng.integers(0, 2, n).astype(float),
         "Lp": np.minimum(1e-6, a), "delta_f": np.full(n, 2.4), "gamma_f": np.full(n, -0.01)}
    delta, nu = rng.uniform(1e-6, 1.0, n), rng.uniform(0.8e-6, 1.9e-6, n)
    rows = [dict(zip(p, values)) for values in zip(*(v.tolist() for v in p.values()))]
    return rows, delta.tolist(), nu.tolist()


@pytest.mark.parametrize("law", LAWS)
def test_antisymmetry_and_zero(law):
    """``w(-delta) = -w(delta)`` bit for bit in every law but the published Waldschlaeger pair,
    whose rising and sinking laws differ; a neutral particle has ``+0.0``.

    Mutant: the sign taken by ``delta <= 0`` -> ``-0.0`` at ``delta = 0``, red."""
    rows, deltas, nus = _random_particles()
    equal = []
    for p, delta, nu in zip(rows, deltas, nus):
        down, up = _w(law, p, delta, nu), _w(law, p, -delta, nu)
        assert down > 0.0 > up
        equal.append(up == -down)
        zero = _w(law, p, 0.0, nu)
        assert zero == 0.0 and math.copysign(1.0, zero) == 1.0
    assert all(equal) == (law != "waldschlager2019_original")


def test_viscosity_ratio():
    """Seawater of 35 g/kg at the surface is 2.2 times as viscous at 0 degC as at 30 degC: a
    Stokes particle sinks that much faster in the warm water, at a fixed excess density in kg m-3
    and as quartz."""
    sp = 35.0 / seawater.UPS
    rho_0, nu_0 = seawater.state(0.0, sp, 0.0, 0.0)
    rho_30, nu_30 = seawater.state(30.0, sp, 0.0, 0.0)
    assert nu_0 / nu_30 == pytest.approx(2.200377064410924, rel=1e-12)

    def w(rho_p, rho_w, nu):
        return seawater.w_stokes(20e-6, seawater.excess_density(rho_p, rho_w), nu)

    fixed = w(rho_30 + 600.0, rho_30, nu_30) / w(rho_0 + 600.0, rho_0, nu_0)
    assert fixed == pytest.approx(2.214100721037167, rel=1e-12)
    quartz = w(2650.0, rho_30, nu_30) / w(2650.0, rho_0, nu_0)
    assert quartz == pytest.approx(2.2227982225618987, rel=1e-12)


def _newton_grid():
    """Every 29th point of the grid of ``k = (4/3) d*^3`` (``d*^3`` 1e-12 to 1e10, 40 a decade),
    eight shape factors and four roundnesses, for the three implicit equations:
    ``(a, b, c, k)`` arrays."""
    d3 = np.logspace(-12.0, 10.0, 22 * 40 + 1)
    csfs = np.array([0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 0.85, 1.0])
    powers = np.array([1.0, 2.0, 3.5, 6.0])
    cs, ps, ks = (v.ravel() for v in np.meshgrid(csfs, powers, 4.0 / 3.0 * d3, indexing="ij"))
    parts = []
    for fibre, sinking in ((False, False), (True, False), (True, True)):
        a, b, c = ref._wald_coeffs(cs, ps, np.full(cs.shape, fibre), np.full(cs.shape, sinking))
        parts.append(np.stack([a, b, c, ks]))
    return np.concatenate(parts, axis=1)[:, ::29]


def _steps(a, b, c, k, n):
    """``n`` Newton steps from the library's guess, in the expressions of ``_wald_newton``."""
    x = seawater._wald_guess(a, b, c, k)
    for _ in range(n):
        g = ((c * x + b) * x + a) * x * x - k
        gp = ((4.0 * c * x + 3.0 * b) * x + 2.0 * a) * x
        ok = gp > 0.0
        x = x - ops.select(ok, g / ops.select(ok, gp, 1.0), 0.0)
    return x


def test_newton_six_steps():
    """The fixed Newton count of the implicit laws: ``Re`` within 1e-13 of 200 bisection steps
    over 22 decades of ``d*^3``, the guess at most ``sqrt(3)`` above the root, and exactly six
    steps (a fifth step is already at round-off, so only the bits tell five from six).

    Mutants: four steps -> 1.4e-9, red; five steps -> other bits on a tenth of the points, red."""
    a, b, c, k = _newton_grid()
    assert 2000 <= k.size <= 3000

    def g(x):
        return ((c * x + b) * x + a) * x * x - k

    hi = ref.wald_initial_guess(a, b, c, k)
    lo = hi / np.sqrt(3.0) * (1.0 - 1e-9)
    assert np.all(g(lo) <= 0.0) and np.all(g(hi) >= 0.0)
    for _ in range(200):
        mid = np.sqrt(lo * hi)
        below = g(mid) < 0.0
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    root2 = lo * hi

    rows = list(zip(a.tolist(), b.tolist(), c.tolist(), k.tolist()))
    x = np.array([seawater._wald_newton(*row) for row in rows])
    guess = np.array([seawater._wald_guess(*row) for row in rows])
    assert np.max(np.abs(x * x / root2 - 1.0)) <= 1e-13
    assert np.max(guess / np.sqrt(root2)) <= 1.3602360929024075 * (1.0 + 1e-12) < math.sqrt(3.0)
    assert np.array_equal(x, [_steps(*row, 6) for row in rows])
    assert np.mean(x != np.array([_steps(*row, 5) for row in rows])) >= 0.1


# ---------------------------------------------------------------------------
# Conformance, in the Python reference and compiled
# ---------------------------------------------------------------------------


def _all_laws(a, b, c, powers, fibre, l_p, delta_f, gamma_f, delta, nu, out):
    for i in range(len(a)):
        d = seawater.d_equi(a[i], b[i], c[i])
        shape = seawater.csf(a[i], b[i], c[i])
        out[i, 0] = seawater.w_stokes(d, delta[i], nu[i])
        out[i, 1] = seawater.w_cheng1997(d, delta[i], nu[i])
        out[i, 2] = seawater.w_cheng2009(d, delta[i], nu[i])
        out[i, 3] = seawater.w_zhiyao2008(d, delta[i], nu[i])
        out[i, 4] = seawater.w_dietrich1982(d, delta[i], nu[i], shape, powers[i])
        out[i, 5] = seawater.w_francalanci2021(a[i], b[i], c[i], delta[i], nu[i])
        out[i, 6] = seawater.w_maggi2013(d, l_p[i], delta_f[i], gamma_f[i], delta[i], nu[i])
        out[i, 7] = seawater.w_waldschlager2019_symmetric(d, c[i], delta[i], nu[i], shape,
                                                          powers[i], fibre[i])
        out[i, 8] = seawater.w_waldschlager2019_original(d, c[i], delta[i], nu[i], shape,
                                                         powers[i], fibre[i])
        out[i, 9] = d
        out[i, 10] = shape


def _all_states(t, s, z, teos, out):
    for i in range(len(t)):
        out[i, 0], out[i, 1] = seawater.state(t[i], s[i], z[i], teos[i])
        out[i, 2] = seawater.excess_density(1100.0, out[i, 0])


def _runner(function, compiled):
    """``function`` called on arrays: the Python reference on Python floats, or its Numba form."""
    if compiled:
        from numba import njit
        from kelp.backends.numba.ops_numba import register_physics_modules
        register_physics_modules(("kelp.api.seawater",))
        return njit(function)
    return lambda *args: function(*(x.tolist() for x in args[:-1]), args[-1])


@pytest.mark.parametrize("compiled", [False, True], ids=["python", "compiled"])
def test_conformance(compiled):
    """10**4 particles and waters: every law, the two size measures and the water state equal
    the NumPy reference within 1e-12.

    Mutant: any coefficient of a law changed in its last digit -> red."""
    rng = np.random.default_rng(17)
    n = 10_000
    a = np.exp(rng.uniform(math.log(1e-6), math.log(5e-2), n))
    b = a * rng.uniform(0.3, 1.0, n)
    c = np.minimum(np.maximum(b * rng.uniform(0.3, 1.0, n), 0.21 * np.sqrt(a * b)), b)
    d = np.cbrt(a * b * c)
    p = {"a": a, "b": b, "c": c, "powers": rng.uniform(1.0, 6.0, n),
         "is_fibre": rng.integers(0, 2, n).astype(float), "Lp": np.minimum(1e-6, d),
         "delta_f": rng.uniform(2.2, 3.0, n), "gamma_f": rng.uniform(-0.02, 0.0, n)}
    fractal = ref.maggi_fractal_dimension(d, p["Lp"], p["delta_f"], p["gamma_f"])
    assert np.all((fractal >= 1.0) & (fractal <= 3.0)) and np.all(c / np.sqrt(a * b) > 0.2)
    delta = np.exp(rng.uniform(math.log(1e-6), math.log(1.7), n)) * rng.choice([-1.0, 1.0], n)
    nu = rng.uniform(0.8e-6, 1.9e-6, n)
    out = np.empty((n, 11))
    _runner(_all_laws, compiled)(a, b, c, p["powers"], p["is_fibre"], p["Lp"], p["delta_f"],
                                 p["gamma_f"], delta, nu, out)
    for j, law in enumerate(LAWS):
        np.testing.assert_allclose(out[:, j], ref.w_sink(law, p, delta, nu), rtol=1e-12, atol=0.0,
                                   err_msg=law)
    np.testing.assert_allclose(out[:, 9], d, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(out[:, 10], c / np.sqrt(a * b), rtol=1e-12, atol=0.0)

    t, s, z = rng.uniform(-2.5, 40.0, n), rng.uniform(0.0, 42.0, n), rng.uniform(0.0, 6000.0, n)
    teos = rng.integers(0, 2, n).astype(float)
    got = np.empty((n, 3))
    _runner(_all_states, compiled)(t, s, z, teos, got)
    for flag, convention in ((0.0, "eos80"), (1.0, "teos10")):
        m = teos == flag
        _, _, rho_w, _, want_nu = ref.seawater_state(t[m], s[m], z[m], convention)
        np.testing.assert_allclose(got[m, 0], rho_w, rtol=1e-12, atol=0.0)
        np.testing.assert_allclose(got[m, 1], want_nu, rtol=1e-12, atol=0.0)
        np.testing.assert_allclose(got[m, 2], ref.excess_density(1100.0, rho_w), rtol=1e-10)


def test_reference_has_its_own_polynomials():
    """The reference the conformance is judged by shares no function with the library."""
    shared = [name for name, obj in vars(ref).items()
              if getattr(obj, "__module__", "") == seawater.__name__]
    assert shared == [] and ref.ops is not ops
