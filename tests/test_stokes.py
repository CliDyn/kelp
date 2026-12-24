"""The Stokes drift module: the profile kernels, the transport, the guards, the counter, the
configuration and the declarations per run shape.

The kernels are called in their host form (Python scalars through :mod:`kelp.api.ops`) and,
once per variant, through the generated ``velocity_add`` driver.  The common case: the surface
Stokes vector ``u_s0 = (0.08, 0.06)`` m/s (``|u_s0| = 0.1``), ``H_s = 2`` m, ``T = 6`` s,
``c_V = 0.86``, every validity flag 1 unless stated.  The expected numbers are written out (the
profile table and the guard values) or computed by the test's own float64 code from the
formulas of Breivik et al. (2014, 2016); none comes from the code under test.

Each test names the mutants of the source that turn it red.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from kelp.api import RunShape
from kelp.engine import registry
from kelp.engine.capabilities import RunFacts
from kelp.modules import stokes
from kelp.modules.stokes import (CAVEAT_WAVES, CAVEAT_WIND_FRACTION, Stokes, count_missing,
                                 stokes_exponential_fail, stokes_exponential_zero,
                                 stokes_monochromatic_fail, stokes_monochromatic_zero,
                                 stokes_phillips_fail, stokes_phillips_zero, stokes_surface_fail,
                                 stokes_surface_zero, stokes_wind_fraction)

U0, V0, HS, T, CV = 0.08, 0.06, 2.0, 6.0, 0.86
PROFILE_KERNELS = {
    ("phillips", "zero"): stokes_phillips_zero, ("phillips", "fail"): stokes_phillips_fail,
    ("exponential", "zero"): stokes_exponential_zero,
    ("exponential", "fail"): stokes_exponential_fail,
    ("monochromatic", "zero"): stokes_monochromatic_zero,
    ("monochromatic", "fail"): stokes_monochromatic_fail,
}
PROFILES = ("phillips", "exponential", "monochromatic")

#: |Δu_s| (m/s) at depth d (m) for each profile, u_s0 = (0.08, 0.06), H_s = 2 m, T = 6 s, c_V = 0.86
PROFILE_ROWS = {
    0.0: (0.1, 0.1, 0.1),
    0.1: (0.07991031405796005, 0.09298436721555751, 0.09565565854838043),
    0.5: (0.05908827803904504, 0.07152669374768063, 0.08008539646885686),
    1.0: (0.04625089583283565, 0.054003913889582845, 0.0641367072757399),
    2.0: (0.03178254635158397, 0.033885227237211706, 0.04113517220173948),
    5.0: (0.013586097876501148, 0.011941198203377495, 0.010852587580056507),
    10.0: (0.004357159557922491, 0.0032437435423092356, 0.0011777865718279675),
    20.0: (0.0006160976185770683, 0.0003942710427573937, 1.387181208778276e-05),
}
V_S = 0.2251474735072685


@pytest.fixture(autouse=True)
def _drivers_beside_the_run(tmp_path, monkeypatch):
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path / "kelp_generated"))


def _profile(kernel, d, *, td=1.0, u0=U0, v0=V0, uok=1.0, vok=1.0, hs=HS, hs_ok=1.0, t=T,
             t_ok=1.0, status=1.0, cv=CV):
    return kernel(td, d, status, u0, v0, uok, vok, hs, hs_ok, t, t_ok, cv)


def _bits(x) -> int:
    return int(np.array(float(x), dtype=np.float64).view(np.uint64))


# --- the transport, the wavenumbers and the profiles ---------------------------------------

def test_stokes_transport_and_wavenumbers():
    """``V_s = c_V·(2π/T)·H_s²/16 = 0.2251474735072685`` m² s⁻¹ (Breivik et al. 2014, Eq. 35)
    and the wavenumbers of the three profiles, ``k = |u_s0|(1 − 2/3)/(2 V_s) =
    0.07402555492646297`` (Phillips, β = 1), ``k_e = C_E·|u_s0|/V_s = 0.07444484185984576``,
    ``k_m = |u_s0|/(2 V_s) = 0.22207666477938887`` m⁻¹, written out here (these pin the
    reference expressions of the profile table; the profile test pins the kernels).  The
    module's ``C_E`` is ``0.16761068060392414 = e^{1/4}·E1(1/4)/8``, ``E1`` from SciPy where it
    imports, else ``E1(1/4) = 1.0442826344437381``.

    Mutant: ``C_E`` with ``E1(1/4)/8`` (the ``e^{1/4}`` dropped) -> red."""
    s0 = math.sqrt(U0 * U0 + V0 * V0)
    vs = CV * (2.0 * math.pi / T) * HS * HS / 16.0
    assert vs == pytest.approx(V_S, rel=1e-12, abs=0.0)
    assert s0 * (1.0 - 2.0 / 3.0) / (2.0 * vs) == pytest.approx(0.07402555492646297, rel=1e-12,
                                                                abs=0.0)
    assert stokes.C_E * s0 / vs == pytest.approx(0.07444484185984576, rel=1e-12, abs=0.0)
    assert s0 / (2.0 * vs) == pytest.approx(0.22207666477938887, rel=1e-12, abs=0.0)
    assert stokes.C_E == 0.16761068060392414
    try:
        from scipy.special import exp1
        e1 = float(exp1(0.25))
    except ImportError:                                   # pragma: no cover - SciPy is optional
        e1 = 1.0442826344437381
    assert math.exp(0.25) * e1 / 8.0 == pytest.approx(stokes.C_E, rel=1e-15, abs=0.0)
    assert stokes.PHILLIPS_BETA == 1.0 and stokes.PHILLIPS_X_CAP == 700.0


def _speed(du, dv):
    return math.hypot(du, dv)


def _transport_by_quadrature(kernel):
    """``∫₀^∞ |Δu_s| dd`` of a profile kernel: ``d = s²`` (each profile is smooth in ``s``),
    16-point Gauss-Legendre on 80 panels of ``s ∈ [0, 40]`` (``d`` up to 1 600 m, where every
    profile is below 1e-30)."""
    nodes, weights = np.polynomial.legendre.leggauss(16)
    edges = np.linspace(0.0, 40.0, 81)
    total = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        for x, w in zip(nodes, weights):
            s = 0.5 * (b - a) * x + 0.5 * (a + b)
            du, dv, _ = _profile(kernel, float(s * s))
            total += 0.5 * (b - a) * w * 2.0 * s * _speed(du, dv)
    return total


@pytest.mark.parametrize("profile", PROFILES)
def test_stokes_profile_rows(profile):
    """The profile table: ``|Δu_s|`` at 0, 0.1, 0.5, 1, 2, 5, 10 and 20 m equals the table to
    1e-12 relative (Phillips, Breivik et al. 2016, Eqs. 19, 22-23, β = 1; exponential, Breivik et
    al. 2014, Eqs. 16, 18-19; monochromatic, Eqs. 7-8); ``(du, dv)`` is parallel to ``u_s0``
    (cross product below 1e-18) and has its sign; ``time_dir = −1`` gives the negated pair; a
    ``SURFACED`` particle (status 6) at 3 m and a particle above the surface (``z = −1`` m, the
    depth ``max(z, 0) = 0``) get the surface value; the transport ``∫₀^∞ |Δu_s| dd`` by
    quadrature equals ``V_s`` to 1e-8 relative.

    Mutants: the erfc term dropped; ``1 − β/3`` in the Phillips ``k``; ``C = 4`` in the
    exponential; a monochromatic profile growing with depth; ``1/T`` for ``2π/T``; ``c_V``
    ignored; no ``time_dir``; ``phillips`` dispatched to the exponential kernel; the depth
    ``|z|`` for ``max(z, 0)`` -> each red."""
    column = PROFILES.index(profile)
    for on_missing in ("zero", "fail"):
        kernel = PROFILE_KERNELS[(profile, on_missing)]
        for d, row in PROFILE_ROWS.items():
            du, dv, fail = _profile(kernel, d)
            assert _speed(du, dv) == pytest.approx(row[column], rel=1e-12, abs=0.0), (d, profile)
            assert abs(du * V0 - dv * U0) < 1e-18
            assert du > 0.0 and dv > 0.0 and fail == 0
            bu, bv, bfail = _profile(kernel, d, td=-1.0)
            assert (bu, bv, bfail) == (-du, -dv, 0)
        du, dv, _ = _profile(kernel, 3.0, status=6.0)
        assert (du, dv) == (U0, V0)
        assert _profile(kernel, -1.0) == (U0, V0, 0)
        assert _profile(kernel, -1.0, td=-1.0) == (-U0, -V0, 0)
    resolved = _resolve({"stokes": {"stream": "waves", "profile": profile}}, "z_level")
    (add,) = [k for k in resolved.modules[0].kernels if k.hook == "velocity_add"]
    assert add.function is PROFILE_KERNELS[(profile, "zero")]
    assert _transport_by_quadrature(add.function) == pytest.approx(V_S, rel=1e-8, abs=0.0)


def test_stokes_guards():
    """The guards, in both ``on_missing`` forms: a calm sea ``u_s0 = 0`` gives zero and no
    failure, also with the height and period flags 0; ``u_s0 = (0.1, 0)``, ``H_s = 0``, ``T = 0``
    gives 0.1 at ``d = 0``, 0 at ``d = 1`` and ``fail = 1``; ``(0.08, 0.06)``, ``H_s = 0``,
    ``T = 6`` s (a valid period, ``V_s = 0``) gives ``(0.08, 0.06)`` at the surface, ``(0, 0)``
    at 1 m and ``fail = 1``; a missing height or a missing period (each with a valid value
    behind its flag 0) fails, and so does a negative height ``H_s = −1`` m; a missing surface
    sample (both flags 0, or only the north flag) gives ``+0.0`` forward and backward, ``fail``
    0 under ``zero`` and 1 under ``fail``, also where the height and the period are missing too
    (a cell masked in every field); ``T = 0.05`` s and ``H_s = 101`` m fail.  The Phillips cap: ``d = 1e6`` m
    gives ``F = 7.027588390646534e-308`` (``x = 700``) and ``d = 675.4424205218054`` m (``2kd =
    100``) gives ``F = 1.832811561255662e-46`` (1e-9 relative).  Every kernel on the inputs
    ``±0``, ``1e-300``, ``1e-12``, 1, 50 and ``±1e6`` for ``u0``, ``v0``, ``H_s``, ``T`` and ``d``
    raises no floating-point error (underflow excepted) and returns finite values, with some
    rows of a valid transport among them.

    Mutants: a calm sea with a missing period flagged; a signed zero backward for a missing
    ``u_s0``; a missing ``u_s0`` flagged under ``zero``; the ``fail`` form not flagging; only the
    east flag read; the zero height not flagged (``V_s = 0`` with valid inputs); the cap at 70
    (``2.78e-33``); the height flag, the period flag or ``H_s >= 0`` not read; a missing
    surface sample flagged as a sample without a valid transport -> each red."""
    for profile in PROFILES:
        for on_missing in ("zero", "fail"):
            k = PROFILE_KERNELS[(profile, on_missing)]
            missing_fails = 1 if on_missing == "fail" else 0
            for d in (0.0, 1.0):
                assert _profile(k, d, u0=0.0, v0=0.0) == (0.0, 0.0, 0)
                assert _profile(k, d, u0=0.0, v0=0.0, hs=0.0, hs_ok=0.0, t=0.0, t_ok=0.0) \
                    == (0.0, 0.0, 0)
            assert _profile(k, 0.0, u0=0.1, v0=0.0, hs=0.0, t=0.0) == (0.1, 0.0, 1)
            assert _profile(k, 1.0, u0=0.1, v0=0.0, hs=0.0, t=0.0) == (0.0, 0.0, 1)
            assert _profile(k, 0.0, hs=0.0) == (U0, V0, 1)
            assert _profile(k, 1.0, hs=0.0) == (0.0, 0.0, 1)
            assert _profile(k, 0.5, hs=HS, hs_ok=0.0)[2] == 1
            assert _profile(k, 0.5, t=T, t_ok=0.0)[2] == 1
            assert _profile(k, 0.5, hs=-1.0)[2] == 1
            assert _profile(k, 0.5, t=0.05)[2] == 1
            assert _profile(k, 0.5, hs=101.0)[2] == 1
            assert _profile(k, 0.5, hs=100.0)[2] == 0 and _profile(k, 0.5, t=0.1)[2] == 0
            for td in (1.0, -1.0):
                for uok, vok in ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)):
                    du, dv, fail = _profile(k, 0.5, td=td, uok=uok, vok=vok)
                    assert (_bits(du), _bits(dv)) == (0, 0), (td, uok, vok)
                    assert fail == missing_fails
                    du, dv, fail = _profile(k, 0.5, td=td, uok=uok, vok=vok, hs_ok=0.0, t_ok=0.0)
                    assert (_bits(du), _bits(dv), fail) == (0, 0, missing_fails), (td, uok, vok)
    phillips = PROFILE_KERNELS[("phillips", "zero")]
    du, _, _ = _profile(phillips, 1e6, u0=0.1, v0=0.0)
    assert du / 0.1 == pytest.approx(7.027588390646534e-308, rel=1e-9, abs=0.0)
    du, _, _ = _profile(phillips, 675.4424205218054, u0=0.1, v0=0.0)
    assert du / 0.1 == pytest.approx(1.832811561255662e-46, rel=1e-9, abs=0.0)

    values = [np.float64(x) for x in (0.0, -0.0, 1e-300, 1e-12, 1.0, 50.0, 1e6, -1e6)]
    valid_rows = 0
    with np.errstate(all="raise", under="ignore"):
        for u0, v0, hs, t, d in itertools.product(values, repeat=5):
            transport_ok = (0.0 <= hs <= 100.0) and t >= 0.1 and hs * hs > 0.0
            valid_rows += bool(transport_ok and (u0 != 0.0 or v0 != 0.0))
            for k in PROFILE_KERNELS.values():
                out = k(np.float64(1.0), d, np.float64(1.0), u0, v0, np.float64(1.0),
                        np.float64(1.0), hs, np.float64(1.0), t, np.float64(1.0), np.float64(CV))
                assert all(math.isfinite(float(x)) for x in out), (k.__name__, u0, v0, hs, t, d)
        for u0, v0 in itertools.product(values, repeat=2):
            for k in (stokes_surface_zero, stokes_surface_fail):
                assert all(math.isfinite(float(x)) for x in k(np.float64(-1.0), u0, v0,
                                                                np.float64(1.0), np.float64(1.0)))
            out = stokes_wind_fraction(np.float64(-1.0), u0, v0, np.float64(1.0),
                                       np.float64(1.0), np.float64(0.03))
            assert all(math.isfinite(float(x)) for x in out)
    assert valid_rows > 1000


def test_stokes_surface_and_wind_fraction():
    """2-D: ``(0.08, 0.06)`` forward, ``(−0.08, −0.06)`` backward, ``fail = 0``; a missing sample
    gives ``(+0.0, +0.0)`` (bits) and ``fail`` 0 under ``zero``, 1 under ``fail``.  The wind
    fraction ``c_s = 0.015`` of ``U10 = (8, 6)`` m/s: ``(0.12, 0.09)``, backward ``(−0.12,
    −0.09)``; a missing wind (the driver's 0) gives ``(0.0, 0.0)`` and ``fail = 1`` (1e-15).

    Mutants: no ``time_dir`` in the wind fraction; a missing wind not failing -> each red."""
    for k, fails in ((stokes_surface_zero, 0), (stokes_surface_fail, 1)):
        assert k(1.0, U0, V0, 1.0, 1.0) == (U0, V0, 0)
        assert k(-1.0, U0, V0, 1.0, 1.0) == (-U0, -V0, 0)
        for td in (1.0, -1.0):
            for uok, vok in ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)):
                du, dv, fail = k(td, U0, V0, uok, vok)
                assert (_bits(du), _bits(dv), fail) == (0, 0, fails)
    for td in (1.0, -1.0):
        du, dv, fail = stokes_wind_fraction(td, 8.0, 6.0, 1.0, 1.0, 0.015)
        assert du == pytest.approx(td * 0.12, abs=1e-15)
        assert dv == pytest.approx(td * 0.09, abs=1e-15)
        assert fail == 0
    for uok, vok in ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)):
        du, dv, fail = stokes_wind_fraction(1.0, 0.0, 0.0, uok, vok, 0.015)
        assert (du, dv, fail) == (0.0, 0.0, 1)


def test_count_missing_kernel():
    """The counter adds 1 where the step-start sample is missing (5 -> 6) and nothing where there
    is one, integral; of the particles of its statuses, ``ALIVE``, an oil slick (``SURFACED`` with
    the reason 3) and a frozen-in one (reason 11), the last is never counted.

    Mutants: the flag test inverted -> red; every ``SURFACED`` particle left out -> red (the
    slick); the status not tested -> red (``ALIVE`` with a reason left from before)."""
    for status, reason, missing in ((1, 0, 6.0), (6, 3, 6.0), (6, 11, 5.0), (1, 11, 6.0)):
        assert count_missing(5.0, status, reason, 1.0) == 5.0
        assert count_missing(5.0, status, reason, 0.0) == missing
    assert float(count_missing(0.0, 1.0, 0.0, 0.0)).is_integer()


# --- through the generated driver ----------------------------------------------------------

def _driver_rows():
    """Rows of the host tests: ``(time_dir, z, status, u0, v0, uok, vok, hs, hs_ok, T, T_ok)``."""
    rows = []
    for d in PROFILE_ROWS:
        for td in (1.0, -1.0):
            rows.append((td, d, 1.0, U0, V0, 1.0, 1.0, HS, 1.0, T, 1.0))
    rows += [(1.0, 3.0, 6.0, U0, V0, 1.0, 1.0, HS, 1.0, T, 1.0),
             (1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0),
             (1.0, 0.0, 1.0, 0.1, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0),
             (1.0, 1.0, 1.0, 0.1, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0),
             (1.0, 0.0, 1.0, U0, V0, 1.0, 1.0, 0.0, 1.0, T, 1.0),
             (1.0, 1.0, 1.0, U0, V0, 1.0, 1.0, 0.0, 1.0, T, 1.0),
             (1.0, 0.5, 1.0, U0, V0, 1.0, 1.0, 0.0, 0.0, T, 1.0),
             (-1.0, 0.5, 1.0, 0.0, 0.0, 0.0, 0.0, HS, 1.0, T, 1.0),
             (1.0, 0.5, 1.0, U0, V0, 1.0, 1.0, HS, 1.0, 0.05, 1.0),
             (1.0, 0.5, 1.0, U0, V0, 1.0, 1.0, 101.0, 1.0, T, 1.0),
             (1.0, 1e6, 1.0, 0.1, 0.0, 1.0, 1.0, HS, 1.0, T, 1.0),
             (1.0, 675.4424205218054, 1.0, 0.1, 0.0, 1.0, 1.0, HS, 1.0, T, 1.0)]
    return rows


@pytest.mark.parametrize("config, vertical", [
    ({"profile": p, "on_missing": m}, "z_level") for p in PROFILES for m in ("zero", "fail")
] + [({"on_missing": m}, "2d") for m in ("zero", "fail")]
  + [({"source": "wind_fraction", "wind_fraction": 0.015}, "2d")],
    ids=[f"{p}_{m}" for p in PROFILES for m in ("zero", "fail")]
    + ["surface_zero", "surface_fail", "wind_fraction"])
def test_stokes_driver_matches_host(config, vertical, tmp_path):
    """Each velocity kernel through the generated ``velocity_add`` driver built from the resolved
    module (one particle per row of the host tests, every particle in the mask; the driver's
    fields as the samples and flags of the rows): ``du``, ``dv`` and ``fail`` equal the host form
    bit for bit.

    Mutant: the driver handing the east component's array to the north component's slot ->
    red (the bits of ``dv`` differ)."""
    from kelp.backends.numba.driver_gen import bind_kernel
    from kelp.backends.numba.hook_drivers import AddDriver, field_key, field_ok_key, layout_of
    resolved = _resolve({"stokes": {"stream": "waves", **config}}, vertical)
    module = resolved.modules[0]
    (spec,) = [k for k in module.kernels if k.hook == "velocity_add"]
    kernel = bind_kernel(spec, module.module_id)
    layout = layout_of((kernel,), "velocity_add")
    consts = module.module.preflight(None).constants
    values = np.array([float(consts[k.split(":", 1)[1]]) for k in layout.constants])
    driver = AddDriver((kernel,), layout, folder=tmp_path / "gen")
    rows = np.array(_driver_rows(), dtype=np.float64)
    td_values = np.unique(rows[:, 0])
    for td in td_values:
        sel = rows[rows[:, 0] == td]
        n = sel.shape[0]
        mid = 36
        if config.get("source") == "wind_fraction":
            sample = {"u10": (8.0 * sel[:, 5], sel[:, 5]), "v10": (6.0 * sel[:, 6], sel[:, 6])}
            host = [stokes_wind_fraction(td, 8.0 * r[5], 6.0 * r[6], r[5], r[6], 0.015)
                    for r in sel]
        else:
            sample = {"ust0": (sel[:, 3], sel[:, 5]), "vst0": (sel[:, 4], sel[:, 6]),
                      "hs": (sel[:, 7], sel[:, 8]), "tm01": (sel[:, 9], sel[:, 10])}
            if vertical == "2d":
                host = [spec.function(td, r[3], r[4], r[5], r[6]) for r in sel]
            else:
                host = [spec.function(td, r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9],
                                      r[10], CV) for r in sel]
        fields = {}
        for role, (value, ok) in sample.items():
            fields[field_key(mid, role)] = np.ascontiguousarray(value)
            fields[field_ok_key(mid, role)] = np.ascontiguousarray(ok)
        zeros = np.zeros(n)
        du, dv, fail = driver(np.ones(n, dtype=bool), t=0.0, age=zeros, dt=600.0,
                              time_dir=float(td), stage=0, c_stage=0.0, lon=zeros, lat=zeros,
                              z=np.ascontiguousarray(sel[:, 1]), lon_geo=zeros, lat_geo=zeros,
                              u_base=zeros, v_base=zeros,
                              status=np.ascontiguousarray(sel[:, 2]), fields=fields,
                              consts=values if values.size else None)
        expect = np.array(host, dtype=np.float64)
        assert np.array_equal(du.view(np.uint64), expect[:, 0].view(np.uint64))
        assert np.array_equal(dv.view(np.uint64), expect[:, 1].view(np.uint64))
        assert np.array_equal(fail.astype(np.int64), expect[:, 2].astype(np.int64))


# --- the configuration ---------------------------------------------------------------------

def _refused(raw, message):
    with pytest.raises(ValueError) as info:
        Stokes.parse_config(raw)
    assert str(info.value) == message


def test_stokes_parse_and_refusals():
    """Every refusal of the section with its exact message; accepted ``wind_fraction`` 0.015 and
    0.03; refused 1.5, 0.031, 0, NaN; an unknown ``source``, ``profile: jonswap``,
    ``period_kind: tm10``, ``on_missing: skip``, ``transport_factor`` 1.2, each waves-only key set
    with ``wind_fraction``; a ``stream`` missing or null (``stream is required``), empty or not
    a string; the defaults and the canonical configuration (numbers as floats).

    Mutants: an unknown ``source`` accepted; the ``c_s`` range unchecked; an unknown
    ``on_missing`` accepted -> each red."""
    w = {"stream": "waves"}
    a = {"stream": "atmos", "source": "wind_fraction"}
    module = Stokes.parse_config(w)
    assert module.canonical_config() == {
        "source": "waves", "stream": "waves", "profile": "phillips", "transport_factor": 0.86,
        "period_kind": "tm01", "on_missing": "zero", "max_forcing_interval_h": 6.0}
    assert type(module.canonical_config()["max_forcing_interval_h"]) is float
    six = Stokes.parse_config({**w, "max_forcing_interval_h": 6}).canonical_config()
    assert type(six["max_forcing_interval_h"]) is float and six == module.canonical_config()
    for value in (0.015, 0.03):
        assert Stokes.parse_config({**a, "wind_fraction": value}).canonical_config() == {
            "source": "wind_fraction", "stream": "atmos", "wind_fraction": value,
            "max_forcing_interval_h": 6.0}
    valid_wf = "valid: a fraction in (0, 0.03] (0.015 is 1.5 %), not a percent"
    for value, shown in ((1.5, "1.5"), (0.031, "0.031"), (0, "0"), (float("nan"), "nan"),
                         (True, "True")):
        _refused({**a, "wind_fraction": value}, f"wind_fraction: {shown}; {valid_wf}")
    _refused(a, "wind_fraction is required with source wind_fraction; valid: a fraction in "
                "(0, 0.03] (0.015 is 1.5 %)")
    _refused({**w, "wind_fraction": 0.015}, "wind_fraction has no effect with source waves; "
                                            "remove it")
    for key, value in (("profile", "phillips"), ("transport_factor", 0.86),
                       ("period_kind", "tm01"), ("on_missing", "zero")):
        _refused({**a, "wind_fraction": 0.015, key: value},
                 f"{key} has no effect with source wind_fraction (the term acts at the surface "
                 "only); remove it")
    _refused({**a, "wind_fraction": 0.015, "on_missing": "zero", "profile": "phillips"},
             "profile has no effect with source wind_fraction (the term acts at the surface "
             "only); remove it")
    _refused({**w, "source": "model"}, "source: 'model'; valid: waves, wind_fraction")
    _refused({**w, "profile": "jonswap"},
             "profile: 'jonswap'; valid: phillips, exponential, monochromatic")
    _refused({**w, "period_kind": "tm10"}, "period_kind: 'tm10'; valid: tm01, tm02, tp")
    _refused({**w, "on_missing": "skip"}, "on_missing: 'skip'; valid: zero, fail")
    for value, shown in ((1.2, "1.2"), (0.0, "0.0"), (float("inf"), "inf"), (True, "True")):
        _refused({**w, "transport_factor": value},
                 f"transport_factor: {shown}; valid: a finite number in (0, 1]")
    assert Stokes.parse_config({**w, "transport_factor": 1}).transport_factor == 1.0
    for value, shown in ((0, "0"), (-1.0, "-1.0"), (float("nan"), "nan")):
        _refused({**w, "max_forcing_interval_h": value},
                 f"max_forcing_interval_h: {shown}; valid: a finite number of hours > 0")
    _refused({}, "stream is required; valid: the name of a data.aux_streams entry with the roles "
                 "ust0, vst0, hs and tm01 (source waves) or u10 and v10 (source wind_fraction)")
    _refused({"stream": None},
             "stream is required; valid: the name of a data.aux_streams entry with the roles "
             "ust0, vst0, hs and tm01 (source waves) or u10 and v10 (source wind_fraction)")
    for value, shown in (("", "''"), (3, "3")):
        _refused({"stream": value},
                 f"stream: {shown}; valid: the name of a data.aux_streams entry with the roles "
                 "ust0, vst0, hs and tm01 (source waves) or u10 and v10 (source wind_fraction)")
    _refused({"period_kind": "tp"},
             "stream is required; valid: the name of a data.aux_streams entry with the roles "
             "ust0, vst0, hs and tp (source waves) or u10 and v10 (source wind_fraction)")
    _refused({**w, "depth": 1.0},
             "unknown key depth; valid: source, stream, profile, transport_factor, period_kind, "
             "on_missing, wind_fraction, max_forcing_interval_h")
    with pytest.raises(ValueError, match=r"^modules\.stokes: profile: 'jonswap'; valid: "):
        _resolve({"stokes": {**w, "profile": "jonswap"}}, "z_level")


# --- declarations per run shape ------------------------------------------------------------

def _facts(vertical, *, sigma_layer=None, sigma_mean=False, streams=(), mesh="fesom2"):
    return RunFacts(backend="numba", mesh=mesh, vertical=vertical, integrator="rk2",
                    diffusion="off", composition=None, time_dir=1.0, sigma_layer=sigma_layer,
                    sigma_mean=sigma_mean, aux_streams=streams)


def _streams_of(raw, vertical):
    """The one stream the ``stokes`` section of ``raw`` reads, with exactly the roles it needs."""
    section = raw.get("stokes") or {}
    if section.get("source") == "wind_fraction":
        roles = ("u10", "v10")
    elif vertical == "2d":
        roles = ("ust0", "vst0")
    else:
        roles = ("ust0", "vst0", "hs", section.get("period_kind", "tm01"))
    return ((section.get("stream", "waves"), "cf_latlon", roles),)


def _resolve(raw, vertical, **kw):
    if "streams" not in kw:
        kw["streams"] = _streams_of(raw, vertical)
    return registry.resolve_modules(raw, _facts(vertical, **kw))


def _requirements(resolved):
    return [(f.stream, f.role, f.north, f.kind, f.units, f.warn_interval_s)
            for f in resolved.stream_fields]


def test_stokes_for_run_and_requirements():
    """Through ``resolve_modules``: a 2-D run of ``source: waves`` reads the Stokes vector alone
    (active, plus the passive one of the counter with ``on_missing: zero``), no height and no
    period, and runs on a stream with only ``ust0``, ``vst0``; a 3-D run reads the vector, ``hs``
    and the period role (``tp`` with ``period_kind: tp``) at every stage, plus the passive vector
    with ``zero``; every cadence limit is ``3600·max_forcing_interval_h`` (6 h and 24 h); the
    wind fraction is refused in 3-D and accepted in 2-D; ``mode.sigma_layer: 3`` and
    ``mode.sigma_mean`` are refused in 2-D; before ``for_run`` the declarations refuse.

    Mutants: the height and period requested in 2-D; the period role fixed to ``tm01``;
    ``max_forcing_interval_h`` not mapped; ``for_run`` skipped -> each red."""
    six, day = 21600.0, 86400.0
    vec = ("waves", "ust0", "vst0")
    flat = _resolve({"stokes": {"stream": "waves"}}, "2d",
                    streams=(("waves", "cf_latlon", ("ust0", "vst0")),))
    assert _requirements(flat) == [vec + ("active_stage", "m s-1", six),
                                   vec + ("passive_step", "m s-1", six)]
    flat = _resolve({"stokes": {"stream": "waves", "on_missing": "fail"}}, "2d",
                    streams=(("waves", "cf_latlon", ("ust0", "vst0")),))
    assert _requirements(flat) == [vec + ("active_stage", "m s-1", six)]
    deep = _resolve({"stokes": {"stream": "waves", "max_forcing_interval_h": 24}}, "z_level")
    assert _requirements(deep) == [vec + ("active_stage", "m s-1", day),
                                   ("waves", "hs", None, "active_stage", "m", day),
                                   ("waves", "tm01", None, "active_stage", "s", day),
                                   vec + ("passive_step", "m s-1", day)]
    deep = _resolve({"stokes": {"stream": "waves", "on_missing": "fail", "period_kind": "tp"}},
                    "z_level")
    assert _requirements(deep) == [vec + ("active_stage", "m s-1", six),
                                   ("waves", "hs", None, "active_stage", "m", six),
                                   ("waves", "tp", None, "active_stage", "s", six)]
    wind = _resolve({"stokes": {"stream": "atmos", "source": "wind_fraction",
                                "wind_fraction": 0.015}}, "2d")
    assert _requirements(wind) == [("atmos", "u10", "v10", "active_stage", "m s-1", six)]
    for shape, message in (
            ({"vertical": "z_level"}, "source wind_fraction has no depth scale and is refused "
                                      "in 3-D runs; valid: source waves"),
            ({"vertical": "2d", "sigma_layer": 3},
             "the Stokes drift is a surface value in a 2-D run; this run tracks layer 3 "
             "(mode.sigma_layer); valid: mode.sigma_layer null or 0"),
            ({"vertical": "2d", "sigma_mean": True},
             "the Stokes drift is a surface value in a 2-D run; this run asks for the vertical "
             "mean (mode.sigma_mean: true); valid: mode.sigma_mean false")):
        vertical = shape.pop("vertical")
        with pytest.raises(ValueError) as info:
            _resolve({"stokes": {"stream": "atmos", "source": "wind_fraction",
                                 "wind_fraction": 0.015}}, vertical, **shape)
        assert str(info.value) == f"modules.stokes: {message}"
    for layer in (None, 0):
        assert _resolve({"stokes": {"stream": "waves"}}, "2d", sigma_layer=layer) is not None
    with pytest.raises(ValueError, match="this run tracks layer 2 "):
        _resolve({"stokes": {"stream": "waves"}}, "2d", sigma_layer=2)
    parsed = Stokes.parse_config({"stream": "waves"})
    for method in ("required_fields", "kernels"):
        with pytest.raises(RuntimeError, match="for_run"):
            getattr(parsed, method)()
    shaped = parsed.for_run(RunShape("z_level"))
    assert type(shaped) is Stokes and shaped.canonical_config() == parsed.canonical_config()


PROFILE_INPUTS = ("time_dir", "z", "status", "field.ust0", "field.vst0", "field_ok.ust0",
                  "field_ok.vst0", "field.hs", "field_ok.hs")


def test_stokes_kernel_inputs_exact():
    """Every configuration's ``velocity_add`` inputs and outputs are exactly the declared tuples
    (the period role after ``hs``, ``const.c_v`` last; the 2-D form reads neither ``z`` nor
    ``status``); the counter reads exactly itself, the step-start pair and ``field_ok.ust0`` on
    ``ALIVE`` and ``SURFACED``, an ``int32`` trajectory-scope property written to the output;
    ``on_missing: fail`` and the wind fraction have no counter and no property.

    Mutant: an extra input of the profile kernels (the depth of the top interface) -> red."""
    counter = ("update_state", "count_missing",
               ("stokes_missing_steps", "status", "reason", "field_ok.ust0"),
               ("stokes_missing_steps",), ("ALIVE", "SURFACED"))
    vector = ("time_dir", "field.ust0", "field.vst0", "field_ok.ust0", "field_ok.vst0")

    def specs(raw, vertical):
        resolved = _resolve({"stokes": raw}, vertical)
        return ([(k.hook, k.function.__name__, k.inputs, k.outputs, k.statuses)
                 for k in resolved.modules[0].kernels], resolved.modules[0].properties)

    for profile in PROFILES:
        for period in ("tm01", "tm02", "tp"):
            for on_missing in ("zero", "fail"):
                kernels, props = specs({"stream": "waves", "profile": profile,
                                        "period_kind": period, "on_missing": on_missing},
                                       "z_level")
                add = ("velocity_add", f"stokes_{profile}_{on_missing}",
                       PROFILE_INPUTS + (f"field.{period}", f"field_ok.{period}", "const.c_v"),
                       ("du", "dv", "fail"), ("ALIVE",))
                assert kernels == ([add, counter] if on_missing == "zero" else [add])
                if on_missing == "zero":
                    (p,) = props
                    assert (p.name, p.dtype, p.scope, p.to_write, p.initial, p.units) == (
                        "stokes_missing_steps", "int32", "trajectory", True, 0, "1")
                    assert p.long_name == ("steps without a surface Stokes drift sample (drift "
                                           "set to zero)")
                else:
                    assert props == ()
    for on_missing in ("zero", "fail"):
        kernels, props = specs({"stream": "waves", "on_missing": on_missing}, "2d")
        add = ("velocity_add", f"stokes_surface_{on_missing}", vector, ("du", "dv", "fail"),
               ("ALIVE",))
        assert kernels == ([add, counter] if on_missing == "zero" else [add])
    kernels, props = specs({"stream": "atmos", "source": "wind_fraction", "wind_fraction": 0.02},
                           "2d")
    assert kernels == [("velocity_add", "stokes_wind_fraction",
                        ("time_dir", "field.u10", "field.v10", "field_ok.u10", "field_ok.v10",
                         "const.c_s"), ("du", "dv", "fail"), ("ALIVE",))]
    assert props == ()
    assert len(stokes.KERNEL_FUNCTIONS) == 10


def test_stokes_preflight_and_resources():
    """The run constants: ``c_v`` (the transport factor) in a 3-D waves run, ``c_s`` (the wind
    fraction) for the wind fraction, none in a 2-D waves run; the module writes
    ``velocity.add`` (and its counter property), runs backward and draws nothing.

    Mutant: ``c_v`` given in 2-D (a constant no kernel reads) -> red."""
    deep = Stokes.parse_config({"stream": "waves", "transport_factor": 0.9}).for_run(
        RunShape("z_level"))
    assert dict(deep.preflight(None).constants) == {"c_v": 0.9}
    flat = Stokes.parse_config({"stream": "waves"}).for_run(RunShape("2d"))
    assert dict(flat.preflight(None).constants) == {}
    wind = Stokes.parse_config({"stream": "atmos", "source": "wind_fraction",
                                "wind_fraction": 0.02}).for_run(RunShape("2d", 0))
    assert dict(wind.preflight(None).constants) == {"c_s": 0.02}
    resolved = _resolve({"stokes": {"stream": "waves"}}, "z_level")
    module = resolved.modules[0]
    assert module.writes == frozenset({"velocity.add", "extras.stokes_missing_steps"})
    assert module.backward.value == "allow" and dict(module.rng_streams) == {}
    assert module.module_id == 36 and module.version == "1"


def test_stokes_attributes():
    """The global attributes per configuration (2-D waves ``zero``; 3-D Phillips ``fail`` with
    ``tp``; 2-D wind fraction): the exact dictionaries, ``stokes_on_missing`` for waves only, the
    caveat strings the module constants, the waves text character for character.

    Mutants: ``stokes_on_missing`` dropped; the caveat text changed -> each red."""
    waves_text = (
        "The ocean velocity of this run is an Eulerian mean and does not contain the "
        "wave-induced Stokes drift, which is added from the wave stream. If the ocean model was "
        "coupled to a wave model, its currents already contain the wave-driven response that "
        "partly opposes the Stokes drift; if it was not, that response is missing and the added "
        "Stokes drift overstates the net wave transport.")
    wind_text = (
        "The ocean velocity of this run is an Eulerian mean and does not contain the "
        "wave-induced Stokes drift, which is added as a fixed fraction of the 10-m wind (see "
        "stokes_wind_fraction), a rough estimate valid where the waves are in equilibrium with "
        "the local wind; swell and fetch-limited seas are not represented. If the ocean model "
        "was coupled to a wave model, its currents already contain the wave-driven response "
        "that partly opposes the Stokes drift; if it was not, that response is missing and the "
        "added Stokes drift overstates the net wave transport.")
    assert CAVEAT_WAVES == waves_text and CAVEAT_WIND_FRACTION == wind_text

    def attrs(raw, shape):
        module = Stokes.parse_config(raw).for_run(shape)
        return module.attributes(module.preflight(None), None)

    assert attrs({"stream": "waves"}, RunShape("2d")) == {
        "stokes_source": "waves", "stokes_stream": "waves", "stokes_depth_form": "surface",
        "stokes_on_missing": "zero", "stokes_max_forcing_interval_s": 21600.0,
        "stokes_velocity_caveat": waves_text}
    got = attrs({"stream": "w2", "on_missing": "fail", "period_kind": "tp",
                 "max_forcing_interval_h": 3}, RunShape("z_level"))
    assert got == {
        "stokes_source": "waves", "stokes_stream": "w2", "stokes_profile": "phillips",
        "stokes_transport_factor": 0.86, "stokes_period_kind": "tp",
        "stokes_depth_form": "profile", "stokes_on_missing": "fail",
        "stokes_max_forcing_interval_s": 10800.0, "stokes_velocity_caveat": waves_text}
    assert type(got["stokes_transport_factor"]) is float
    assert attrs({"stream": "atmos", "source": "wind_fraction", "wind_fraction": 0.015},
                 RunShape("2d")) == {
        "stokes_source": "wind_fraction", "stokes_stream": "atmos",
        "stokes_depth_form": "surface", "stokes_wind_fraction": 0.015,
        "stokes_max_forcing_interval_s": 21600.0, "stokes_velocity_caveat": wind_text}


def test_stokes_units_classes():
    """The units classes the requirements name: ``m``, ``metre``, ``metres``, ``meter``,
    ``meters`` are the class ``m``; ``s``, ``second``, ``seconds``, ``sec`` the class ``s``;
    ``cm``, ``M``, ``h``, ``hours`` and ``Hz`` are no class (refused for the height and the
    period).

    Mutant: ``cm`` in the ``m`` class -> red."""
    from kelp.engine.units import units_class
    for text in ("m", "metre", "metres", "meter", "meters"):
        assert units_class(text) == "m", text
    for text in ("s", "second", "seconds", "sec"):
        assert units_class(text) == "s", text
    for text in ("cm", "M", "h", "hours", "Hz"):
        assert units_class(text) is None, text
