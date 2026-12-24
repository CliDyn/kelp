"""Evaporation by boiling fractions: the seven fractions and the residue of an oil record, the law,
the kernels of the weathering with it, the configuration and what a run declares.

The expected numbers are worked out by hand or by the NumPy reference (``tests/_oil_reference.py``),
which integrates the differential equation with a step of 1 s.  The oils are invented.

Each test names the mutants of the source that turn it red.
"""
from __future__ import annotations

import inspect
import math

import numpy as np
import pytest

import kelp.modules.oil as oil_mod
from kelp.modules.oil import Oil
from kelp.modules.oil_record import derive, record_fractions
from tests import _oil_records as rec
from tests import _oil_reference as ref
from tests.test_oil_config import (AS_GIVEN, COLUMN, DEEP, FLAT, JONSWAP, RUN, SURFACE, _bytes,
                                   check, refused, refused_at_load, section, shaped)
from tests.test_oil_kernels import OUTPUTS as OUTPUTS_V1
from tests.test_oil_kernels import _wanted
from tests.test_oil_v2 import MEDIUM, STATE, _record_inputs, _update

ALIVE, SURFACED, ZERO_C = 1.0, 6.0, 273.15
CUTS = tuple(f"oil_c{i}" for i in range(1, 8))
WRAPPERS = {"oil_stage2_v3_surface": OUTPUTS_V1[:7] + STATE + CUTS,
            "oil_stage2_v3_column": OUTPUTS_V1 + STATE + CUTS}
LAW = {"evaporation": "fractions", "film_m": 1e-3, "pct_d": None, "f_max": None}


@pytest.fixture(autouse=True)
def _folder(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path_factory.mktemp("generated")))


@pytest.fixture(scope="module")
def record_file(tmp_path_factory):
    return rec.write(tmp_path_factory.mktemp("record"))


def curve(*rows, kind="mass fraction", f_unit="fraction", t_unit="K"):
    """The distillation of a record: ``(fraction, temperature)`` rows."""
    return {"type": kind, "cuts": [{"fraction": rec._q(f, f_unit), "vapor_temp": rec._q(t, t_unit)}
                                   for f, t in rows]}


# ---------------------------------------------------------------------------
# 1. the fractions of a record
# ---------------------------------------------------------------------------

STAIR = ((0.0, 300.0), (0.3, 400.0), (0.4, 500.0), (0.7, 650.0))
STAIR_W = (0.15, 0.15, 0.05, 0.05, 0.1, 0.1, 0.1)
#: rows, the middle of the first bin, the width of a bin, the seven fractions
BINS = {
    "by hand": (STAIR, 325.0, 50.0, STAIR_W),
    "in any order": (STAIR[::-1], 325.0, 50.0, STAIR_W),
    # the line through the first cuts starts at 300 K
    "start by the line": (((0.1, 320.0), (0.3, 360.0), (0.3, 650.0)), 325.0, 50.0,
                          (0.25, 0.05, 0, 0, 0, 0, 0)),
    # the first cut, 400 K, lies above the first bins: they are filled along the line from 300 K
    "the first cut above two bins": (((0.3, 400.0), (0.6, 500.0), (0.6, 650.0)), 325.0, 50.0,
                                     (0.15, 0.15, 0.15, 0.15, 0, 0, 0)),
    # it starts at 260 K, below the first edge: the oil that boils below 266 K is in the first bin
    "start below the first edge": (((0.2, 280.0), (0.4, 300.0), (0.9, 616.0)), 291.0, 50.0,
                                   (0.4 + 0.5 * 16 / 316,) + (0.5 * 50 / 316,) * 6),
    # no line through two equal fractions: the start is the first cut
    "two equal fractions": (((0.1, 300.0), (0.1, 350.0), (0.7, 650.0)), 325.0, 50.0, (0.1,) * 7),
    "above the last edge": (((0.0, 300.0), (1.0, 1000.0)), 325.0, 50.0, (0.05 / 0.7,) * 7),
    "nothing evaporates": (((0.0, 700.0), (1.0, 900.0)), 640.0 + 5 / 7, 10 / 7, (0.0,) * 7),
    "a short curve": (((0.0, 300.0), (0.14, 302.0)), 300.0 + 5 / 7, 10 / 7,
                      (0.1, 0.04, 0, 0, 0, 0, 0)),
    "all distilled": (((0.0, 300.0), (1.0, 440.0)), 310.0, 20.0, (1 / 7,) * 7),
}


@pytest.mark.parametrize("name", BINS)
def test_bins_by_hand(name):
    """The bins, their boiling points and the residue of curves worked out by hand; with the residue
    the fractions add up to 1.

    Mutants: the edges from the first cut instead of the start of the line -> red; the oil below the
    first edge left out -> red; the curve without the start of the line -> red; the last edge at the last cut without a limit -> red; the residue
    without what boils above the last edge -> red."""
    rows, tb_0, tb_step, w = BINS[name]
    got = record_fractions(curve(*rows))
    np.testing.assert_allclose((got.tb_0, got.tb_step), (tb_0, tb_step), rtol=1e-13)
    np.testing.assert_allclose(got.w, w, atol=1e-13)
    assert math.fsum(got.w + (got.w_res,)) == pytest.approx(1.0, abs=1e-15)
    top = max(rows, key=lambda r: r[1])
    assert got.last_c == pytest.approx(top[1] - ZERO_C) and got.complete is (top[0] == 1.0)
    assert got.high_c == pytest.approx(tb_0 + 6.5 * tb_step - ZERO_C)
    assert min(got.w) >= 0.0 and 0.0 <= got.w_res <= 1.0


@pytest.mark.parametrize("kind", ["volume fraction", "Volume Fraction"])
def test_cuts_by_volume(kind):
    """A curve by volume: the volumes of the bins times the densities of the fractions, by hand,
    with 1050 kg m-3 for the residue; the residue is heavier than by mass.

    Mutants: the volumes taken as masses -> red; the residue with the density of the last fraction
    -> red."""
    mass = np.append(STAIR_W, 0.3) * (
        [1000.0 * (1.8 * tb) ** (1 / 3) / 11.8 for tb in range(325, 626, 50)] + [1050.0])
    got = record_fractions(curve(*STAIR, kind=kind))
    np.testing.assert_allclose(got.w + (got.w_res,), mass / mass.sum(), rtol=1e-13)
    assert got.w_res > 0.33 and (got.tb_0, got.tb_step) == (325.0, 50.0)


def test_units_of_the_cuts():
    """Percent and degrees Fahrenheit or Celsius give the fractions of the same curve in kelvin.

    Mutant: the edges in degC -> red."""
    want = record_fractions(curve(*STAIR))
    for t_unit, convert in (("F", lambda t: (t - ZERO_C) * 1.8 + 32.0),
                            ("C", lambda t: t - ZERO_C)):
        got = record_fractions(curve(*((100.0 * f, convert(t)) for f, t in STAIR), f_unit="%",
                                     t_unit=t_unit))
        np.testing.assert_allclose(got.w + got[3:5] + got[:2], want.w + want[3:5] + want[:2],
                                   rtol=1e-12)


FIX = "valid: another oil.evaporation, or a record with "
REFUSED = {
    "none": (curve(), f"no distillation cuts; {FIX}at least two"),
    "one": (curve((0.5, 400.0)), f"one distillation cut; {FIX}at least two"),
    "type": (curve(*STAIR, kind="molar fraction"), f"distillation_data.type 'molar fraction'; {FIX}"
             "a mass fraction or a volume fraction"),
    "above 1": (curve((0.0, 300.0), (1.5, 400.0)), "distillation_data.cuts: the fraction 1.5 at "
                f"126.85 degC; {FIX}fractions from 0 to 1"),
    "below 0": (curve((-0.1, 300.0), (0.5, 400.0)), "distillation_data.cuts: the fraction -0.1 at "
                f"26.85 degC; {FIX}fractions from 0 to 1"),
    "falls": (curve((0.0, 300.0), (0.5, 400.0), (0.4, 500.0)), "distillation_data.cuts: the "
              "distilled fraction falls from 0.5 at 126.85 degC to 0.4 at 226.85 degC; "
              f"{FIX}fractions that grow with temperature"),
}


@pytest.mark.parametrize("name", REFUSED)
def test_record_without_fractions(name):
    """A record whose cuts give no fractions is refused with the name of the field; without the law
    the same record is read.

    Mutants: a check left out -> red; the cuts read with every law -> red."""
    distillation, text = REFUSED[name]
    raw = rec.changed(distillation_data=distillation)
    assert refused(derive, raw, name="r.json", with_pct_d=False, with_fractions=True).endswith(text)
    assert derive(raw, name="r.json", with_pct_d=False).fractions is None


# ---------------------------------------------------------------------------
# 2. the law
# ---------------------------------------------------------------------------

#: the invented crude of the tests
OIL = record_fractions(rec.OILS["medium.json"]["sub_samples"][0]["distillation_data"])
TB = OIL.tb_0 + OIL.tb_step * np.arange(7)
FRESH = np.array(OIL.w)


def line(t_c):
    """The density of that crude (kg m-3) at ``t_c`` degC."""
    return MEDIUM["rho_a"] + MEDIUM["rho_b"] * (t_c + ZERO_C)


#: a slick of that crude, every process on, from the waves
DEFAULTS = dict(
    dt=600.0, status=SURFACED, z=0.0, temp=15.0, temp_ok=1.0, salt=35.0, salt_ok=1.0, u10=7.0,
    v10=0.0, u10_ok=1.0, v10_ok=1.0, hs=2.0, hs_ok=1.0, per=7.0, per_ok=1.0, oil_d=0.0,
    oil_mass=1.0, oil_q0=2.0 ** 24, oil_mass_evap=0.0, oil_f_evap=0.0, oil_y=0.0, oil_rho=885.0,
    oil_mu=0.045, n_ts=0.0, n_wind=0.0, n_light=0.0, n_pour=0.0, teos10=0.0, temp_offset=0.0,
    film_m=1e-3, entrain=1.0, jonswap=0.0, fetch=170000.0, johansen=0.0, wind_used=1.0,
    q=2.0 ** -24, emulsify=1.0, **MEDIUM, w_res=OIL.w_res, tb_0=OIL.tb_0, tb_step=OIL.tb_step,
    volume0=float(ref.cut_volume(FRESH, OIL.w_res, TB)), slick_diam_m=100.0,
    **dict(zip(CUTS, OIL.w)))


def step(name="oil_stage2_v3_surface", **changes):
    """The outputs of one call of a kernel, by name."""
    unknown = set(changes) - set(DEFAULTS)
    assert not unknown, unknown
    fn = getattr(oil_mod, name)
    values = {**DEFAULTS, **changes}
    return dict(zip(WRAPPERS[name],
                    fn(*(values[p] for p in inspect.signature(fn).parameters)), strict=True))


def slick(n, **changes):
    """``(F, c)`` after each of ``n`` steps: arrays ``(n + 1,)`` and ``(n + 1, 7)``."""
    state = {k: {**DEFAULTS, **changes}[k] for k in ("oil_f_evap",) + CUTS}
    f, c = [state["oil_f_evap"]], [[state[k] for k in CUTS]]
    for _ in range(n):
        out = step(**{**changes, **state})
        state = {k: out[k] for k in state}
        f.append(out["oil_f_evap"])
        c.append([out[k] for k in CUTS])
    return np.array(f), np.array(c)


def of_fractions(w, res, tb=TB):
    """The inputs of an oil with the fractions ``w`` and the residue ``res``."""
    w = np.asarray(w, dtype=float)
    return {**dict(zip(CUTS, w.tolist())), "w_res": res,
            "volume0": float(ref.cut_volume(w, res, tb))}


def test_properties_of_a_fraction():
    """The vapour pressure of a fraction that boils at 398.8 K is 1243 Pa at 15 degC (the measured
    one of n-octane, of the same boiling point, is 947 Pa) and one atmosphere at its boiling point;
    molar mass and density equal the reference's and grow with the boiling point.

    Mutants: the shift ``C`` left out of one difference -> red; the factor 0.97 left out -> red;
    ``10^x`` for ``exp`` -> red."""
    p = oil_mod.fraction_vapour_pressure
    np.testing.assert_allclose(p(398.8, 288.15), 1243.0, rtol=0.01)
    assert 1.0 < p(398.8, 288.15) / 947.0 < 1.35
    points = (266.0, 398.8, 510.0, 650.0)
    for tb in points:
        np.testing.assert_allclose(p(tb, tb), 101325.0, rtol=1e-12)
        np.testing.assert_allclose(p(tb, 285.0), ref.cut_pressure(tb, 285.0), rtol=1e-12)
        np.testing.assert_allclose(oil_mod.fraction_molar_mass(tb), ref.cut_molar_mass(tb),
                                   rtol=1e-13)
        np.testing.assert_allclose(oil_mod.fraction_density(tb), ref.cut_density(tb), rtol=1e-13)
    # n-octane has 0.1142 kg/mol
    np.testing.assert_allclose(oil_mod.fraction_molar_mass(398.8), 0.1142, rtol=1e-3)


@pytest.mark.parametrize("film, wind, temp", [(1e-3, 7.0, 15.0), (1e-3, 15.0, 25.0),
                                              (1e-2, 3.0, 5.0)])
def test_against_the_differential_equation(film, wind, temp):
    """Two days in steps of an hour against the solution with a step of 1 s: the evaporated
    fraction within 0.05 points of a percent, from the first hour on.

    Mutants: the molar volume of the step start alone -> red; the residue left out of the mixture
    -> red; the thickness squared -> red."""
    t_k, rho = temp + ZERO_C, line(temp)
    a = ref.cut_rates(TB, t_k, wind, film, 100.0)

    def volume(c):
        return ref.cut_molar_volume(c, OIL.w_res, TB, FRESH, rho)
    f, c = slick(48, dt=3600.0, u10=wind, temp=temp, film_m=film)
    exact = FRESH
    for hour in range(1, 49):
        exact = ref.cut_solution(exact, a, volume, 3600.0, dt=1.0 if hour < 4 else 10.0)
        want = 1.0 - OIL.w_res - exact.sum()
        assert abs(f[hour] - want) < 5e-4, (hour, f[hour], want)
    assert 0.02 < f[-1] < 1.0 - OIL.w_res
    np.testing.assert_allclose(c[-1], exact, atol=5e-4)


def test_one_fraction_alone():
    """Of a single fraction without a residue the molar volume does not change: its mass falls as
    ``exp(-k t)``, exactly at every step, ``k = K P/(h rho R T) M``.

    Mutants: the density of the mixture instead of the record's line in the rate -> red; the
    exponent of the half step in the whole one -> red."""
    k = 3
    w = np.zeros(7)
    w[k] = 1.0
    rho = line(15.0)
    rate = ref.cut_rates(TB[k], 288.15, 7.0, 1e-3, 100.0) * ref.cut_molar_mass(TB[k]) / rho
    for dt in (60.0, 3600.0, 86400.0):
        f, c = slick(5, dt=dt, **of_fractions(w, 0.0))
        np.testing.assert_allclose(c[:, k], np.exp(-rate * dt * np.arange(6)), rtol=1e-11)
        np.testing.assert_allclose(f, 1.0 - c[:, k], atol=1e-15)
        assert not np.delete(c, k, axis=1).any()


def test_one_fraction_and_a_residue():
    """One fraction above a residue: the time it needs to fall from ``c0`` to ``c`` is the integral
    of ``(N + c/M)/(a c (V + c/rho))``, in closed form.  Five hours in steps of a minute reach it to
    0.1 s, and half the step gives a quarter of the error.

    Mutants: the molar volume of the step start alone -> red (first order); a molar mass of the
    residue other than 0.8 kg/mol -> red; its density other than 1050
    kg m-3 -> red."""
    k, res = 2, 0.6
    w = np.zeros(7)
    w[k] = 1.0 - res
    m, raw = ref.cut_molar_mass(TB[k]), ref.cut_density(TB[k])
    scale = float(ref.cut_volume(w, res, TB)) * line(15.0)
    v0, n0 = res / 1050.0 / scale, res / 0.8
    rho = raw * scale
    a = ref.cut_rates(TB[k], 288.15, 7.0, 1e-3, 100.0)

    def elapsed(c):
        def primitive(x):
            return n0 / v0 * np.log(x) + (rho / m - n0 / v0) * np.log(v0 + x / rho)
        return (primitive(w[k]) - primitive(c)) / a
    off = []
    for dt in (60.0, 30.0):
        n = int(18000.0 / dt)
        _f, c = slick(n, dt=dt, **of_fractions(w, res))
        assert c[-1, k] < 0.8 * w[k]
        off.append(elapsed(c[-1, k]) - 18000.0)
    assert abs(off[0]) < 0.1 and 3.8 < off[0] / off[1] < 4.2


@pytest.mark.parametrize("dt, film", [(600.0, 1e-3), (1e6, 1e-3), (3600.0, 1e-6), (1e6, 1e-6)])
@pytest.mark.parametrize("residue", [OIL.w_res, 0.0], ids=["residue", "no residue"])
def test_no_limit_of_the_step(dt, film, residue):
    """No fraction grows or falls below 0 and the evaporated one never falls, with a step of 11 days
    and a film of a micrometre too; the oil without a residue evaporates entirely, and all numbers
    stay finite.  An evaporated fraction above that of the state stays where it is.

    Mutants: an explicit Euler step -> red (negative); the fraction not held -> red; no guard where
    nothing is left -> red (a division by 0)."""
    oil = of_fractions(FRESH / FRESH.sum() * (1.0 - residue), residue)
    f, c = slick(40, dt=dt, film_m=film, **oil)
    assert np.isfinite(c).all() and (c >= 0.0).all() and (np.diff(c, axis=0) <= 0.0).all()
    assert (np.diff(f) >= 0.0).all() and f[-1] <= 1.0 - residue + 1e-15 and f[1] > 0.0
    out = step(dt=dt, film_m=film, oil_f_evap=f[-1], **{**oil, **dict(zip(CUTS, c[-1].tolist()))})
    assert all(np.isfinite(v) for v in out.values())
    if dt == 1e6 and film == 1e-6 and not residue:
        assert f[-1] == 1.0 and c[-1].sum() < 1e-60
    # nothing left at all, as after an underflow
    empty = step(dt=dt, film_m=film, oil_f_evap=1.0 - residue,
                 **{**oil, **dict.fromkeys(CUTS, 0.0)})
    assert all(np.isfinite(v) for v in empty.values()) and not any(empty[k] for k in CUTS)
    assert step(oil_f_evap=0.9)["oil_f_evap"] == 0.9


def test_what_evaporates_first():
    """The lighter a fraction, the larger the part of it that is gone; warmer water, more wind, a
    thinner and a shorter slick evaporate more; a calm counts as a wind of 1 m/s.

    Mutants: the boiling points in the reverse order -> red; the least wind left out -> red; the
    length with a positive exponent -> red."""
    day = dict(n=24, dt=3600.0)
    f, c = slick(**day)
    left = c[-1] / FRESH
    assert (np.diff(left) > 0.0).all() and left[0] < 1e-6 and left[-1] > 0.99
    for more in ({"temp": 25.0}, {"u10": 14.0}, {"film_m": 5e-4}, {"slick_diam_m": 10.0}):
        assert slick(**day, **more)[0][-1] > f[-1] + 1e-3, more
    calm = slick(**day, u10=0.0)[0]
    np.testing.assert_array_equal(calm, slick(**day, u10=0.6, v10=-0.8)[0])
    assert 0.0 < calm[-1] < f[-1]


def test_density_of_the_mixture():
    """At release the oil has the density of the record's line; what is left is heavier, by the
    reference's mixture; the viscosity holds the factor ``exp(4 F)`` and the new density.  Without
    water in the oil.

    Mutants: the density of the new fractions in the step -> red (it acts one step later); the
    released mixture left out -> red."""
    dry = dict(emulsify=0.0, y_max=0.0)
    first = step(**dry)
    np.testing.assert_allclose(first["oil_rho"], line(15.0), rtol=1e-14)
    f, c = slick(24, dt=3600.0, **dry)
    rho = [step(**dry, oil_f_evap=g, **dict(zip(CUTS, row.tolist())))["oil_rho"]
           for g, row in zip(f, c)]
    np.testing.assert_allclose(
        rho, ref.cut_mixture_density(c, OIL.w_res, TB, FRESH, line(15.0)), rtol=1e-13)
    assert (np.diff(rho) > 0.0).all() and 10.0 < rho[-1] - rho[0] < 80.0
    last = step(**dry, oil_f_evap=f[-1], **dict(zip(CUTS, c[-1].tolist())))
    nu = MEDIUM["nu_a"] * math.exp(MEDIUM["nu_k"] / 288.15)
    np.testing.assert_allclose(last["oil_mu"], nu * rho[-1] * math.exp(4.0 * f[-1]), rtol=1e-12)


# ---------------------------------------------------------------------------
# 3. the kernels
# ---------------------------------------------------------------------------

def bits(x):
    return np.float64(x).tobytes()


@pytest.mark.parametrize("name", WRAPPERS)
@pytest.mark.parametrize("change, counter", [
    ({"status": ALIVE, "z": 12.0, "oil_d": 1e-4}, None), ({"temp": 0.0, "temp_ok": 0.0}, "n_ts"),
    ({"salt": 0.0, "salt_ok": 0.0}, "n_ts"), ({"u10": 0.0, "u10_ok": 0.0}, "n_wind"),
    ({"v10": 0.0, "v10_ok": 0.0}, "n_wind")])
def test_nothing_evaporates(name, change, counter):
    """A droplet, and a slick without a usable temperature, salinity or wind, keeps the seven
    fractions, the evaporated one and both masses bit for bit; the present counter counts it.

    Mutants: the fractions advanced in the water -> red; the wind of a missing sample taken as a
    calm -> red."""
    c = dict(zip(CUTS, (FRESH * np.linspace(0.1, 0.9, 7)).tolist()))
    f = 1.0 - OIL.w_res - sum(c.values())
    gone = round(f * 2 ** 24)
    state = {**c, "oil_f_evap": f, "oil_mass": (2 ** 24 - gone) * 2.0 ** -24,
             "oil_mass_evap": gone * 2.0 ** -24}
    out = step(name, **state, **change)
    for key, value in state.items():
        assert bits(out[key]) == bits(value), key
    assert {k: out[k] for k in ("n_ts", "n_wind") if out[k]} == ({counter: 1.0} if counter else {})
    moved = step(name, **state)
    assert all(moved[k] < v for k, v in c.items()) and moved["oil_f_evap"] > f


def _fraction_inputs(n, seed):
    """The particles of the version with a record, each with seven fractions of its own, partly
    evaporated, over the ranges of a record and of the configuration."""
    x, nan = _record_inputs(n, seed)
    rng = np.random.default_rng(seed + 7)
    low = rng.uniform(266.0, 640.0, n)
    width = np.minimum(low + rng.uniform(10.0, 384.0, n), 650.0) - low
    parts = rng.dirichlet(np.ones(8), n)
    fresh, res = parts[:, :7], parts[:, 7]
    tb = (low + width / 14.0)[:, None] + (width / 7.0)[:, None] * np.arange(7)
    c = fresh * rng.uniform(0.0, 1.0, (n, 7))
    own = dict(w_res=res, tb_0=tb[:, 0], tb_step=width / 7.0,
               volume0=ref.cut_volume(fresh, res[:], tb),
               slick_diam_m=np.exp(rng.uniform(0.0, math.log(1e4), n)),
               film_m=np.exp(rng.uniform(math.log(1e-6), math.log(0.05), n)),
               oil_f_evap=np.maximum(1.0 - res - c.sum(axis=1), 0.0), **dict(zip(CUTS, c.T)))
    for table in (x, nan):
        table.update(own)
        for key in ("evap_scheme", "pct_d", "f_max", "p0_bar"):
            del table[key]
    return x, nan, fresh, tb


def _wanted_v3(x, fresh, tb):
    """The outputs from the reference; a sample that is not usable is NaN in ``x``."""
    status, res = x["status"], x["w_res"]
    c = np.column_stack([x[k] for k in CUTS])
    parts = [ref.water_state(x["temp"], x["salt"], x["z"], conv, x["temp_offset"])
             for conv in ("eos80", "teos10")]
    ts_ok, t, rho_w, _nu = (np.where(x["teos10"] == 1.0, b, a) for a, b in zip(*parts))
    wind = np.sqrt(x["u10"] ** 2 + x["v10"] ** 2)
    on = (status == SURFACED) & ts_ok & np.isfinite(wind)
    t_k = t + ZERO_C
    density_line = x["rho_a"] + x["rho_b"] * t_k

    def volume(y):
        moles = res / 0.8 + np.sum(y / ref.cut_molar_mass(tb), axis=1)
        return ref.cut_volume(y, res, tb) / (ref.cut_volume(fresh, res, tb) * density_line) / moles
    a = ref.cut_rates(tb, t_k[:, None], np.where(on, wind, 1.0)[:, None], x["film_m"][:, None],
                      x["slick_diam_m"][:, None])
    new = np.where(on[:, None], ref.cut_step(c, a, volume, x["dt"]), c)
    f = np.where(on, np.maximum(x["oil_f_evap"], 1.0 - res - new.sum(axis=1)), x["oil_f_evap"])

    rho, mu = ref.oil_state(t, x["oil_f_evap"], x["oil_y"], rho_w,
                            ref.cut_mixture_density(c, res, tb, fresh, density_line), 0.0,
                            x["nu_a"], x["nu_k"])
    rho, mu = np.where(ts_ok, rho, x["oil_rho"]), np.where(ts_ok, mu, x["oil_mu"])
    none = np.zeros(len(t))
    want, usable = _wanted({**x, "rho_o": rho, "mu_o": mu, "evap_scheme": none, "pct_d": none,
                            "f_max": none + 1.0, "p0_bar": none})
    want["oil_mass"], want["oil_mass_evap"] = ref.mass_update(
        x["oil_q0"], f, x["q"], x["oil_mass"], x["oil_mass_evap"], status == SURFACED)
    want["n_pour"] = x["n_pour"] + ((status == SURFACED) & ts_ok & (t < x["pour_c"]))
    want.update(oil_f_evap=f, oil_rho=rho, oil_mu=mu, oil_y=ref.emulsion_water(
        x["oil_y"], x["oil_f_evap"], x["f_bull"], x["y_max"], wind, x["dt"],
        (status == SURFACED) & (x["emulsify"] == 1.0)), **dict(zip(CUTS, new.T)))
    return want, usable, on


def _table(name, columns, compiled):
    """The outputs of the kernel ``name`` on every row, one column each."""
    fn = getattr(oil_mod, name)
    names = list(inspect.signature(fn).parameters)
    x = np.column_stack([columns[k] for k in names])
    if not compiled:
        return np.array([fn(*row) for row in x.tolist()])
    from numba import njit
    from kelp.backends.numba.ops_numba import register_physics_modules
    register_physics_modules(("kelp.api.seawater", "kelp.modules.oil"))
    n_out = len(WRAPPERS[name])
    scope = {"oil": oil_mod}
    exec("def run(x, out):\n    for i in range(len(x)):\n"
         f"        {', '.join(f'out[i, {j}]' for j in range(n_out))} = oil.{name}("
         f"{', '.join(f'x[i, {j}]' for j in range(len(names)))})\n", scope)
    out = np.empty((len(x), n_out))
    njit(scope["run"])(x, out)
    return out


@pytest.mark.parametrize("compiled", [False, True], ids=["python", "compiled"])
@pytest.mark.parametrize("name", WRAPPERS)
def test_v3_wrappers_against_oracle(name, compiled):
    """3 000 random inputs: every output equals the NumPy reference within 1e-10, and is finite;
    both masses of a slick are whole quanta that add up to the released ones exactly.

    Mutants: two fractions exchanged between a kernel and its helper -> red; an output in another
    place -> red."""
    x, nan, fresh, tb = _fraction_inputs(3000, 33)
    out = _table(name, x, compiled)
    want, usable, on = _wanted_v3(nan, fresh, tb)
    for j, key in enumerate(WRAPPERS[name]):
        rows = usable if key in ("oil_d50", "oil_d_o") else slice(None)
        np.testing.assert_allclose(out[rows, j], want[key][rows], rtol=1e-10, atol=1e-15,
                                   err_msg=key)
        assert np.isfinite(out[:, j]).all(), key
    got = dict(zip(WRAPPERS[name], out.T))
    surf = x["status"] == SURFACED
    np.testing.assert_array_equal((got["oil_mass"] + got["oil_mass_evap"])[surf],
                                  (x["oil_q0"] * x["q"])[surf])
    assert 1000 < np.count_nonzero(on) < 1500
    for key in CUTS:
        np.testing.assert_array_equal(got[key][~on], x[key][~on])
        assert np.count_nonzero(got[key] != x[key]) > 900


# ---------------------------------------------------------------------------
# 4. the configuration and the declaration
# ---------------------------------------------------------------------------

def settings(path, **kw):
    """The section of a run with the record at ``path`` and this law."""
    return section(**{"rho_kgm3": None, "mu_pas": None, "sigma_ow": None, **LAW,
                      "record": str(path), **kw})


def by_fractions(path, shape=DEEP, **kw) -> Oil:
    return Oil.parse_config(settings(path, **kw)).for_run(shape)


NOT_WITH = ("has no effect with evaporation: fractions (the record's distillation cuts say how "
            "much evaporates and how fast); remove it")
CONFIG = {
    "f_max": ({"f_max": 0.5}, f"f_max {NOT_WITH}"),
    "pct_d": ({"pct_d": 20.0}, f"pct_d {NOT_WITH}"),
    "p0_bar": ({"p0_bar": 0.05}, f"p0_bar {NOT_WITH}"),
    "no film_m": ({"film_m": None}, "film_m is required with evaporation: fractions; valid: a "
                  "finite number > 0 (m)"),
    "film_m": ({"film_m": 0.0}, "film_m: 0.0; valid: a finite number > 0 (m)"),
    "slick": ({"slick_diam_m": 0}, "slick_diam_m: 0; valid: a finite number > 0 (m)"),
    "written": ({"write_fractions": 1}, "write_fractions: 1; valid: true or false"),
    "no wind": ({"atmos_stream": None}, "evaporation: fractions needs the 10-m wind: set "
                "oil.atmos_stream, or oil.evaporation: fingas_log or none"),
    "slick with another law": (
        {"evaporation": "fingas_log", "f_max": 0.6, "slick_diam_m": 100.0}, "slick_diam_m has no "
        "effect with evaporation: fingas_log; remove it, or set oil.evaporation: fractions"),
    "written with another law": (
        {"evaporation": "none", "write_fractions": False}, "write_fractions has no effect with "
        "evaporation: none; remove it, or set oil.evaporation: fractions"),
}


@pytest.mark.parametrize("name", CONFIG)
def test_config_refusals(record_file, tmp_path, name):
    """Every refusal of the law, the same from ``kelp info`` and from a run.

    Mutants: a check left out -> red; ``film_m`` required with MEDSLIK alone -> red."""
    change, text = CONFIG[name]
    assert refused_at_load(tmp_path, settings(record_file, **change)).endswith(text)


def test_needs_a_record(record_file, tmp_path):
    """An oil given by its three numbers is refused with this law, and so is a record without
    distillation cuts, with the name of the field.

    Mutant: the fractions not asked for by the module -> red."""
    text = ("evaporation: fractions needs an oil record (its distillation cuts); valid: with "
            "record, or another oil.evaporation")
    assert refused_at_load(tmp_path, section(**LAW)).endswith(text)
    path = rec.write(tmp_path / "bare", rec.changed(distillation_data=None))
    assert refused(Oil.parse_config, settings(path)).endswith(REFUSED["none"][1])
    volume = rec.write(tmp_path / "volume", rec.changed(
        distillation_data=curve(*STAIR, kind="volume fraction")))
    assert Oil.parse_config(settings(volume)).record.fractions.w_res > 0.33
    assert "volume" in refused(Oil.parse_config, settings(
        volume, evaporation="fingas_log", film_m=None, f_max=0.6))


def test_canonical_configuration(record_file):
    """The canonical configuration holds the two defaults of the law and parses to itself; with
    another law it does not know the keys.

    Mutants: a default left out -> red; the defaults with every law -> red."""
    module = Oil.parse_config(settings(record_file))
    got = module.canonical_config()
    assert (got["evaporation"], got["film_m"], got["slick_diam_m"], got["write_fractions"]) == (
        "fractions", 1e-3, 100.0, False)
    assert not {"f_max", "pct_d", "p0_bar"} & {k for k, v in got.items() if v is not None}
    own = {k: v for k, v in {**got, "record": str(record_file)}.items() if k != "record_sha256"}
    assert Oil.parse_config(own).canonical_config() == got
    other = Oil.parse_config(settings(record_file, evaporation="fingas_log", f_max=0.6))
    assert not {"slick_diam_m", "write_fractions"} & set(other.canonical_config())
    assert other.record.fractions is None
    # the present laws keep their codes in the constants of a run
    assert oil_mod.EVAPORATION == ("none", "fingas_log", "medslik", "fractions")


def test_declaration(record_file):
    """Seven properties more than with another law, each starting at its fraction of the record and
    written where asked for: 56 bytes a particle.  Every parameter of a kernel is bound to the input
    of its name.  A run without entrainment needs the wind all the same.

    Mutants: the fractions started at 0 -> red; two constants exchanged -> red; the wind sampled
    only with MEDSLIK -> red; the kernel of the other laws -> red."""
    base = dict(evaporation="fingas_log", film_m=None, f_max=0.6)
    for shape, kernel in ((FLAT, "oil_stage2_v3_surface"), (DEEP, "oil_stage2_v3_column")):
        module = by_fractions(record_file, shape, windage=0)
        other = by_fractions(record_file, shape, windage=0, **base)
        ours, theirs = module.properties(), other.properties()
        own = [p for p in ours if p.name in CUTS]
        assert [p for p in ours if p.name not in CUTS] == list(theirs)
        assert [(p.name, p.dtype, p.initial, p.to_write, p.units) for p in own] == [
            (n, "float64", w, False, "1") for n, w in zip(CUTS, OIL.w)]
        assert _bytes(ours) - _bytes(theirs) == 56
        spec = _update(module)
        assert spec.function.__name__ == kernel and spec.statuses == ("ALIVE", "SURFACED")
        assert spec.outputs == _update(other).outputs + CUTS
        names = list(inspect.signature(spec.function).parameters)
        counters = {"n_ts": "oil_n_ts_invalid", "n_wind": "oil_n_wind_invalid",
                    "n_light": "oil_n_not_lighter", "n_pour": "oil_n_below_pour_point"}
        bound = dict(zip(names, spec.inputs, strict=True))
        sea = {} if shape is DEEP else dict(hs="const.zero", hs_ok="const.one", per="const.one",
                                            per_ok="const.one")
        fields = {**{n: f"field.{n}" for n in ("temp", "salt", "u10", "v10", "hs")},
                  **{f"{n}_ok": f"field_ok.{n}" for n in ("temp", "salt", "u10", "v10", "hs")},
                  "per": "field.tp", "per_ok": "field_ok.tp"}
        plain = STATE + CUTS + SURFACE + ("dt", "status", "z", "oil_d")
        want = {**fields, **sea, **counters, **{n: n for n in plain}}
        assert bound == {n: want.get(n, f"const.{n}") for n in names}
        assert set(names) >= set(CUTS) | {"w_res", "tb_0", "tb_step", "volume0", "slick_diam_m"}
        used = {n[6:] for k in module.kernels() for n in k.inputs if n.startswith("const.")}
        assert used <= set(check(module, three_d=shape is DEEP).constants)
        assert set(COLUMN) & set(names) == ({"oil_d"} if shape is DEEP else set())
    written = by_fractions(record_file, write_fractions=True).properties()
    assert all(p.to_write for p in written if p.name in CUTS)


def test_constants_notes_and_attributes(record_file, tmp_path):
    """The constants of a run, the lines of ``kelp info`` and the attributes, which come from the
    preflight result alone; no evaporable fraction is recorded, because the law has none.  A curve
    that ends below 250 degC and short of 100 % gets a line of its own.

    Mutants: ``oil_f_max`` recorded -> red; the residue of the note as a fraction -> red; the note
    on a short curve for a complete one -> red, or for one that ends at 260 degC -> red."""
    from kelp.engine.preflight import _check_attributes
    module = by_fractions(record_file, slick_diam_m=250.0, windage=0.02)
    pf = check(module)
    const = pf.constants
    for key, value in dict(tb_0=TB[0], tb_step=OIL.tb_step, w_res=OIL.w_res, w1=FRESH[0],
                           w7=FRESH[6], volume0=DEFAULTS["volume0"], film_m=1e-3,
                           slick_diam_m=250.0, evap_scheme=3.0).items():
        np.testing.assert_allclose(const[key], value, rtol=1e-13, err_msg=key)
    residue = f"fractions: 7 to 376.9 degC, residue {100.0 * OIL.w_res:.3g} %"
    assert pf.notes[1] == residue and not any("distillation" in n for n in pf.notes)
    assert "%D" not in pf.notes[0]
    assert any("evaporation fractions" in n for n in pf.notes)
    got = module.attributes(pf, RUN)
    assert _check_attributes("oil", got) == got
    names = list(got)
    at = names.index("oil_evaporation")
    assert names[at + 1:at + 6] == ["oil_fractions_tb_k", "oil_fractions_w", "oil_residue",
                                    "oil_film_m", "oil_slick_diam_m"]
    np.testing.assert_allclose(got["oil_fractions_tb_k"], TB, rtol=1e-14)
    assert got["oil_fractions_w"] == OIL.w and got["oil_residue"] == OIL.w_res
    assert (got["oil_film_m"], got["oil_slick_diam_m"]) == (1e-3, 250.0)
    assert not {"oil_f_max", "oil_pct_d", "oil_p0_bar"} & set(got)

    short = ("the last distillation cut of the record is at 200 degC and below 100 %: the rest of "
             "the oil is counted as not evaporating")
    for last, end, notes in ((0.4, 200.0, 1), (1.0, 200.0, 0), (0.6, 260.0, 0)):
        path = rec.write(tmp_path / f"{last:g}", rec.changed(
            distillation_data=curve((0.0, 40.0), (last, end), t_unit="C")))
        found = [n for n in check(by_fractions(path)).notes if "distillation cut" in n]
        assert found == [short] * notes


def test_other_laws_have_no_new_constants(record_file):
    """The constants and the attributes of the other laws do not know the boiling fractions.

    Mutant: the constants of the fractions with every record -> red."""
    new = {"w_res", "tb_0", "tb_step", "volume0", "slick_diam_m"} | {f"w{i}" for i in range(1, 8)}
    for module in (shaped(), shaped(**JONSWAP), by_fractions(
            record_file, evaporation="medslik", p0_bar=0.05, f_max=0.6)):
        pf = check(module)
        assert not new & set(pf.constants)
        assert not any(k.startswith(("oil_fractions", "oil_residue", "oil_slick"))
                       for k in module.attributes(pf, RUN))
    assert set(AS_GIVEN) <= set(Oil.parse_config(section()).canonical_config())
