"""The kernels of the oil module: evaporation, the sea state and the entrainment rate, the rise of
a droplet, and the counters, once per step from the samples of the step start.

The expected numbers are those of the published formulas (Fingas 2004; De Dominicis et al.
2013; Carter 1982; Li et al. 2017 in Roehrs et al. 2018; Tkalich and Chan 2002; Johansen 2000 in
Nordam et al. 2019), worked out apart from the kernels; whole tables are compared with
``tests/_oil_reference.py``.  The oils are invented ones, light, medium and heavy, each given
here by the mass percentage distilled at 180 degC.

Each test names the mutants of the source that turn it red.
"""
from __future__ import annotations

import inspect
import math

import numpy as np
import pytest

import kelp.modules.oil as oil_mod
from tests import _oil_reference as ref
from tests import _seawater_reference as sea

ALIVE, SURFACED = 1.0, 6.0
WRAPPERS = ("oil_stage2_v1_surface", "oil_stage2_v1_column")
OUTPUTS = ("oil_mass", "oil_mass_evap", "oil_f_evap", "n_ts", "n_wind", "n_light", "n_pour",
           "oil_w", "oil_q_ent", "oil_hs", "oil_d50", "oil_d_o", "oil_sea_ok")
#: mass percentage distilled at 180 degC
PCT_D = {"light": 75.0, "medium": 15.0, "heavy": 5.0}
#: a slick of a medium crude with usable samples, every process on, from the waves
DEFAULTS = dict(
    dt=600.0, status=SURFACED, z=0.0, temp=10.0, temp_ok=1.0, salt=35.0, salt_ok=1.0, u10=9.0,
    v10=0.0, u10_ok=1.0, v10_ok=1.0, hs=2.0, hs_ok=1.0, per=7.0, per_ok=1.0, oil_d=0.0,
    oil_mass=1.0, oil_q0=2.0 ** 24, oil_mass_evap=0.0, oil_f_evap=0.0, n_ts=0.0, n_wind=0.0,
    n_light=0.0, n_pour=0.0, teos10=0.0, temp_offset=0.0, evap_scheme=1.0,
    pct_d=PCT_D["medium"], f_max=1.0, p0_bar=0.05, film_m=0.02, entrain=1.0, jonswap=0.0,
    fetch=170000.0, johansen=0.0, wind_used=1.0, q=2.0 ** -24, rho_o=880.0, mu_o=0.05,
    sigma_ow=0.022)
#: weathered Troll crude
TROLL = dict(rho_o=992.0, mu_o=1.51, sigma_ow=0.013)


def step(name="oil_stage2_v1_column", **changes):
    """The outputs of one call of a kernel, by name."""
    unknown = set(changes) - set(DEFAULTS)
    assert not unknown, unknown
    fn = getattr(oil_mod, name)
    values = {**DEFAULTS, **changes}
    return dict(zip(OUTPUTS, fn(*(values[p] for p in inspect.signature(fn).parameters))))


def evaporate(n, status=lambda k: SURFACED, f=0.0, **changes):
    """The evaporated fraction after each of ``n`` steps; a callable value is one of the step."""
    out = []
    for k in range(n):
        now = {key: v(k) if callable(v) else v for key, v in changes.items()}
        f = step("oil_stage2_v1_surface", status=status(k), oil_f_evap=f, **now)["oil_f_evap"]
        out.append(f)
    return out


def bits(x):
    return np.float64(x).tobytes()


# ---------------------------------------------------------------------------
# evaporation
# ---------------------------------------------------------------------------

def test_fingas_rows():
    """The law of Fingas in its state form, dt 600 s: a constant temperature, exposure in turns,
    the first step, a negative coefficient and the cap.

    Mutants: a coefficient at or below 0 evaporating -> red (24 h at -4 degC); the fraction of a
    droplet changed -> red; the cap left out -> red."""
    f = evaporate(720, temp=10.0)
    assert [round(f[k - 1], 6) for k in (6, 36, 144, 720)] == [0.092495, 0.1325, 0.163645,
                                                               0.199844]
    b = 0.0225
    np.testing.assert_allclose(f[719], b * math.log1p(7200.0), rtol=2e-5)

    turns = evaporate(300, status=lambda k: SURFACED if k % 5 < 3 else ALIVE)
    assert round(turns[-1], 6) == 0.168662                     # 108000 s in the slick
    assert all(turns[k] == turns[k - 1] for k in range(1, 300) if k % 5 >= 3)

    assert round(evaporate(1, dt=30.0)[0], 7) == 0.009123
    assert round(evaporate(1, dt=600.0)[0], 7) == 0.0539526

    heavy = {"pct_d": PCT_D["heavy"]}
    cold = evaporate(144, temp=-4.0, **heavy)
    assert set(cold) == {0.0}
    assert round(evaporate(144, temp=-3.0, **heavy)[-1], 5) == 0.00109

    capped = evaporate(240, temp=25.0, pct_d=PCT_D["light"], f_max=0.9)
    first = next(k for k, x in enumerate(capped) if x >= 0.9)
    assert round((first + 1) * 600.0 / 3600.0, 3) == 18.667
    assert set(capped[first:]) == {0.9}


def test_fingas_changing_temperature():
    """The law continues from the present fraction: a day of cold water without evaporation does
    not age the oil for the warm day after it, and 6 h at 20 degC after 6 h at 10 degC start from
    the exposure that would have given the fraction at 20 degC.

    Mutant: the time since the release in place of the present fraction -> red (0.005718)."""
    later = evaporate(288, temp=lambda k: -4.0 if k < 144 else 15.0, pct_d=PCT_D["heavy"])
    assert later[143] == 0.0 and round(later[-1], 6) == 0.060003
    warmer = evaporate(72, temp=lambda k: 10.0 if k < 36 else 20.0)
    assert round(warmer[-1], 6) == 0.167539


def test_medslik_rows():
    """The MEDSLIK-II law: the rate at 5 m/s, 15 degC, 0.05 bar and 2 cm; four sub-steps of 900 s
    against the exact solution over five days; a thin sheen ends at ``f_max`` exactly; a calm
    leaves the fraction.

    Mutants: the clamp of the slope dropped in the last stage -> red (the sheen); the exponent
    ``12 F t`` in place of ``12 F`` -> red (one hour); two sub-steps -> red (one hour)."""
    from scipy.optimize import brentq
    from scipy.special import exp1
    rate = oil_mod._medslik_rate
    k = rate(5.0, 15.0, 0.05, 0.02)
    np.testing.assert_allclose(k, 1.613393e-4, rtol=5e-7)
    np.testing.assert_allclose(rate(10.0, 15.0, 0.05, 0.02) / k, 1.7171308729, rtol=1e-10)
    assert rate(0.0, 15.0, 0.05, 0.02) == 0.0

    medslik = dict(evap_scheme=2.0, temp=15.0, u10=3.0, v10=-4.0, dt=3600.0, f_max=0.6)
    f = evaporate(120, **medslik)
    assert [round(f[n - 1], 6) for n in (1, 6, 24, 120)] == [0.164563, 0.292588, 0.394957,
                                                             0.512653]
    def exponential_integral(fraction):
        return math.exp(12.0) * exp1(12.0 * (1.0 - fraction))
    exact = [brentq(lambda x: exponential_integral(x) - exponential_integral(0.0) - k * 3600.0 * n,
                    0.0, 0.99, xtol=1e-14) for n in range(1, 121)]
    assert round(max(abs(a - b) for a, b in zip(f, exact)), 9) == 2.923e-6

    for huge in (1e15, 1e100, 1e300):
        for f0, f_max in ((0.0, 1.0), (0.3, 0.6), (0.0, 0.6)):
            assert oil_mod._medslik(f0, huge, 3600.0, f_max) == f_max
    # the kernel reaches such a rate with a film of 1 nm and 1e20 bar
    assert evaporate(1, **{**medslik, "p0_bar": 1e20, "film_m": 1e-9}) == [0.6]

    for f0 in (0.0, 0.1, 0.35):
        assert bits(evaporate(1, f=f0, **{**medslik, "u10": 0.0, "v10": 0.0})[0]) == bits(f0)
    assert bits(evaporate(1, f=-0.0, status=lambda k: ALIVE, **medslik)[0]) == bits(-0.0)


# ---------------------------------------------------------------------------
# the sea state and the entrainment rate
# ---------------------------------------------------------------------------

def test_sea_state_and_li(monkeypatch):
    """The sea of a wind of 9 m/s over 170 km and the entrainment of weathered Troll crude; no
    breaking up to 5 m/s; the fully developed cap; a calm; the bounds of a usable sea state;
    neutral oil; a missing wind under ``jonswap_from_wind``.

    Mutants: the breaking fraction without ``U10 > 5`` -> red (4 m/s); the Weber number with the
    density of the oil -> red; a missing wind counted as an unusable sea state -> red."""
    monkeypatch.setattr(oil_mod.seawater, "state", lambda t, s, z, teos: (1025.0, 1.36e-6))
    wind = dict(jonswap=1.0, hs=0.0, per=1.0, **TROLL)
    got = step(u10=9.0, **wind)
    assert round(got["oil_hs"], 4) == 1.8956
    assert round(got["oil_d_o"], 6) == 0.025348
    assert f"{got['oil_q_ent']:.5e}" == "5.38461e-04"
    assert f"{got['oil_d50']:.3e}" == "8.936e-04"
    hs, tp, ok = oil_mod._sea_state(9.0, 0.0, 1.0, 1.0, 1.0, 1.0, 170000.0)
    assert ok and (round(hs, 4), round(tp, 4)) == (1.8956, 7.1915)
    assert got["oil_sea_ok"] == 1.0 and got["n_light"] == 0.0

    # the wave numbers behind them, from the outputs: We = rho_w g Hs d_o / sigma
    we = 1025.0 * 9.81 * got["oil_hs"] * got["oil_d_o"] / 0.013
    oh = 1.51 / math.sqrt(992.0 * 0.013 * got["oil_d_o"])
    assert round(we, 2) == 37165.69 and round(oh, 4) == 2.6411
    breaking = got["oil_q_ent"] / (4.604e-10 * we ** 1.805 * oh ** -1.023)
    assert round(breaking, 6) == 0.017799

    for u10, rough in ((4.0, False), (5.0, False), (np.nextafter(5.0, 9.0), True)):
        assert (step(u10=u10, **wind)["oil_q_ent"] > 0.0) is rough
        assert step(u10=u10, **TROLL)["oil_q_ent"] >= 0.0
    capped = oil_mod._sea_state(5.0, 0.0, 1.0, 1.0, 1.0, 1.0, 500000.0)
    assert capped[:2] == (0.6192660550458715, 4.145769622833843)
    calm = step(u10=0.0, **wind)
    assert (calm["oil_hs"], calm["oil_q_ent"], calm["oil_sea_ok"]) == (0.0, 0.0, 1.0)
    assert calm["oil_d50"] == calm["oil_d_o"]
    assert oil_mod._sea_state(0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 170000.0) == (0.0, 1.0, True)

    # a wind too weak for a wave of 0.1 s is a calm sea too, and no unusable sample
    for u10 in (1e-3, 0.12):
        weak = step(u10=u10, **wind)
        assert {k: v for k, v in weak.items() if k in ("oil_hs", "oil_q_ent", "oil_sea_ok",
                                                       "oil_d50")} == {
            k: calm[k] for k in ("oil_hs", "oil_q_ent", "oil_sea_ok", "oil_d50")}
        assert oil_mod._sea_state(u10, 0.0, 1.0, 1.0, 1.0, 1.0, 170000.0) == (0.0, 1.0, True)
    assert oil_mod._sea_state(0.13, 0.0, 1.0, 1.0, 1.0, 1.0, 170000.0)[0] > 0.0

    # a sample that is missing arrives as 0 with the flag 0
    rows = [(1.0, 1.0, 7.0), (0.0, 0.0, 7.0), (-0.1, 1.0, 7.0), (1.0, 1.0, 0.05),
            (101.0, 1.0, 7.0), (0.0, 1.0, 0.1), (100.0, 1.0, 7.0)]
    got = [step(hs=h, hs_ok=h_ok, per=p) for h, h_ok, p in rows]
    assert [g["oil_sea_ok"] for g in got] == [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0]
    assert [g["oil_q_ent"] > 0.0 for g in got] == [True] + 5 * [False] + [True]
    for lost in (dict(per=0.0, per_ok=0.0), dict(per_ok=0.0), dict(hs_ok=0.0)):
        assert step(**lost)["oil_sea_ok"] == 0.0, lost

    neutral = step(rho_o=1025.0)
    assert neutral["oil_q_ent"] == 0.0 and neutral["n_light"] == 1.0
    assert all(math.isfinite(x) for x in neutral.values())
    assert step(rho_o=1024.0)["oil_q_ent"] > 0.0

    missing = step(u10=0.0, u10_ok=0.0, v10_ok=0.0, **wind)
    assert (missing["oil_hs"], missing["oil_q_ent"], missing["oil_sea_ok"], missing["n_wind"]) == (
        0.0, 0.0, 1.0, 1.0)
    assert oil_mod._sea_state(0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 170000.0)[1] == 1.0
    # one missing component is a missing wind
    assert step(u10=20.0, v10=0.0, v10_ok=0.0, **wind)["oil_hs"] == 0.0


def test_usable_samples_entrain():
    """The rate is 0 in a droplet and without a usable temperature, salinity, wind or sea state.

    Mutants: the test of the status or of the water dropped -> red (without a usable wind or sea
    state the kernel already computes with a calm)."""
    assert step()["oil_q_ent"] > 0.0
    for change in ({"status": ALIVE}, {"temp_ok": 0.0, "temp": 0.0}, {"salt_ok": 0.0, "salt": 0.0},
                   {"u10_ok": 0.0}, {"v10_ok": 0.0}, {"hs_ok": 0.0}, {"per_ok": 0.0}):
        assert step(**change)["oil_q_ent"] == 0.0, change


# ---------------------------------------------------------------------------
# the rise of a droplet
# ---------------------------------------------------------------------------

def test_rise_laws(monkeypatch):
    """Tkalich and Chan: Stokes' law up to a Reynolds number of 50 (bit for bit ``w_stokes`` of
    the water library), above it a velocity 0.979796 times as large at the switch.  Johansen: the
    harmonic mean of both regimes.  A droplet without size or without excess density does not
    move, without a floating-point error.  Light oil rises (negative).

    Mutants: ``<`` at the switch -> red; the harmonic form as ``1/(1/w1 + 1/w2)`` -> red
    (``ZeroDivisionError`` at ``d = 0``); the sign dropped in one branch -> red."""
    from kelp.api import seawater
    nu, rho_w = 1.36e-6, 1025.0
    for rho_o in (992.0, 880.0):
        delta = seawater.excess_density(rho_o, rho_w)
        for d in (1e-6, 1e-5, 1e-4, 3e-4):
            w = oil_mod._rise(d, rho_o, rho_w, nu, 0.0)
            assert w < 0.0 and bits(w) == bits(seawater.w_stokes(d, delta, nu))

    rho_o = rho_w * (1.0 - 0.04)
    d50 = (50.0 * 18.0 * nu * nu / (0.04 * 9.81)) ** (1.0 / 3.0)
    low, high = (oil_mod._rise(d50 * (1.0 + e), rho_o, rho_w, nu, 0.0) for e in (-1e-9, 1e-9))
    assert low < 0.0 and round(high / low, 6) == 0.979796
    # exactly 50: d |w_S| / nu with d = nu = 1 and w_S = 50
    monkeypatch.setattr(oil_mod.seawater, "w_stokes", lambda d, delta, nu: 50.0)
    assert oil_mod._rise(1.0, 2.0, 1.0, 1.0, 0.0) == 50.0
    monkeypatch.setattr(oil_mod.seawater, "w_stokes",
                        lambda d, delta, nu: float(np.nextafter(50.0, 99.0)))
    np.testing.assert_allclose(oil_mod._rise(1.0, 2.0, 1.0, 1.0, 0.0), math.sqrt(8.0 / 3.0 * 9.81))
    monkeypatch.undo()

    d, g = 1e-3, 9.81 * 33.0 / 1025.0
    w1, w2 = d * d * g / (18.0 * nu), 1.054 * math.sqrt(d * g)
    np.testing.assert_allclose(oil_mod._rise(d, 992.0, rho_w, nu, 1.0), -w1 * w2 / (w1 + w2),
                               rtol=1e-13)
    assert oil_mod._rise(d, 1058.0, rho_w, nu, 1.0) > 0.0

    for johansen in (0.0, 1.0):
        assert oil_mod._rise(0.0, 880.0, rho_w, nu, johansen) == 0.0
        assert oil_mod._rise(3e-4, rho_w, rho_w, nu, johansen) == 0.0
        assert step(status=ALIVE, oil_d=0.0, johansen=johansen)["oil_w"] == 0.0
        assert step(status=ALIVE, oil_d=3e-4, johansen=johansen)["oil_w"] < 0.0
        assert step(status=SURFACED, oil_d=3e-4, johansen=johansen)["oil_w"] == 0.0


# ---------------------------------------------------------------------------
# samples, statuses, counters
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("scheme", [1.0, 2.0], ids=["fingas", "medslik"])
def test_invalid_samples_and_statuses(scheme):
    """Without a usable temperature or salinity the fraction and the masses keep their bits, the
    droplet does not move and the step is counted; a droplet keeps its fraction and its masses
    whatever the sample; temperatures in kelvin with their offset give the Celsius results.

    Mutants: the kelvin offset not subtracted -> red; the masses formed for a droplet -> red; the
    evaporation without the test of the sample -> red."""
    # masses that do not follow from the fraction show a rewrite
    old = dict(oil_mass=0.7, oil_mass_evap=0.2, oil_f_evap=0.1, evap_scheme=scheme, f_max=0.6)
    kept = {k: bits(old[k]) for k in ("oil_mass", "oil_mass_evap", "oil_f_evap")}
    for change in ({"temp": 0.0, "temp_ok": 0.0}, {"salt": 0.0, "salt_ok": 0.0}, {"salt": -1.0}):
        got = step(**old, **change)
        assert bits(got["oil_f_evap"]) == kept["oil_f_evap"] and got["n_ts"] == 1.0
        e = math.floor(2 ** 24 * 0.1 + 0.5)
        assert (got["oil_mass"], got["oil_mass_evap"]) == ((2 ** 24 - e) / 2 ** 24, e / 2 ** 24)
        again = step(**{**old, **change, "oil_mass": got["oil_mass"],
                        "oil_mass_evap": got["oil_mass_evap"]})
        assert again == got
        drop = step(status=ALIVE, oil_d=3e-4, **old, **change)
        assert (drop["oil_w"], drop["n_ts"]) == (0.0, 1.0)
        assert {k: bits(drop[k]) for k in kept} == kept
    drop = step(status=ALIVE, oil_d=3e-4, **old)
    assert drop["oil_w"] < 0.0 and drop["n_ts"] == 0.0
    assert {k: bits(drop[k]) for k in kept} == kept
    assert step(**old)["oil_f_evap"] > 0.1 and step(**old)["n_ts"] == 0.0

    for status in (ALIVE, SURFACED):
        for teos in (0.0, 1.0):
            args = dict(status=status, oil_d=3e-4, evap_scheme=scheme, teos10=teos, f_max=0.6)
            celsius = step(temp=10.0, **args)
            kelvin = step(temp=283.15, temp_offset=273.15, **args)
            for name in OUTPUTS:
                np.testing.assert_allclose(kelvin[name], celsius[name], rtol=1e-12, err_msg=name)


def test_medslik_needs_the_wind():
    """Without a usable wind MEDSLIK keeps the fraction and the law of Fingas does not.

    Mutant: the flag of the wind left out of the gate -> red (a speed beside the flag 0)."""
    law = dict(surf=True, ts_ok=True, t=10.0, u10=5.0, dt=600.0, evap_scheme=2.0, pct_d=0.0,
               f_max=0.6, p0_bar=0.05, film_m=0.02)
    assert oil_mod._evaporation(0.1, wind_ok=False, **law) == 0.1
    assert oil_mod._evaporation(0.1, wind_ok=True, **law) > 0.1
    f0 = 0.1
    for flags in ({"u10_ok": 0.0}, {"v10_ok": 0.0}):
        got = step(evap_scheme=2.0, oil_f_evap=f0, u10=5.0, **flags)
        assert bits(got["oil_f_evap"]) == bits(f0) and got["n_wind"] == 1.0
        assert step(evap_scheme=1.0, oil_f_evap=f0, **flags)["oil_f_evap"] > f0
    assert bits(step(evap_scheme=0.0, oil_f_evap=f0)["oil_f_evap"]) == bits(f0)


def test_counters_stage2():
    """One more per step and particle: a droplet or a slick without a usable water; a slick
    without a usable wind while a process of the step start reads it; a slick with oil as heavy as
    the water or heavier, with a usable water, while entrainment is on.  The pour point is not
    known for oil of fixed properties: its counter stays.

    Mutants: the wind counted without ``wind_used`` -> red; ``rho_o > rho_w`` -> red; the counter
    of heavy oil without the test of the water -> red; a droplet's wind counted -> red."""
    bad_t, bad_w = dict(temp=0.0, temp_ok=0.0), dict(u10=0.0, u10_ok=0.0)
    names = ("n_ts", "n_wind", "n_light", "n_pour")
    rho_w = float(sea.seawater_state(10.0, 35.0, 0.0, "eos80")[2])
    rows = [({}, (0, 0, 0)), ({**bad_t, "rho_o": 1040.0}, (1, 0, 0)), (bad_w, (0, 1, 0)),
            (dict(hs=0.0, hs_ok=0.0), (0, 0, 0)), (dict(rho_o=1040.0), (0, 0, 1)),
            (dict(rho_o=rho_w), (0, 0, 1)), (dict(temp=-1.9), (0, 0, 0)),
            ({"status": ALIVE, **bad_t}, (1, 0, 0)),
            ({"status": ALIVE, **bad_w, "rho_o": 1040.0}, (0, 0, 0))]
    start = {"n_ts": 3.0, "n_wind": 5.0, "n_light": 7.0, "n_pour": 9.0}
    for changes, (ts, wind, light) in rows:
        for name in WRAPPERS:
            got = step(name, **start, **changes)
            assert tuple(got[n] for n in names) == (3 + ts, 5 + wind, 7 + light, 9), changes
            off = step(name, **start, wind_used=0.0, entrain=0.0, **changes)
            assert tuple(off[n] for n in names) == (3 + ts, 5, 7, 9), changes


# ---------------------------------------------------------------------------
# against the reference
# ---------------------------------------------------------------------------

def _inputs(n, seed):
    """Particles, samples and processes over their whole ranges: 5 % of the samples of each stream
    not usable; slicks and droplets; every evaporation law, sea state and rise law."""
    rng = np.random.default_rng(seed)
    u = rng.uniform
    x = dict(
        dt=u(30.0, 3600.0, n), status=rng.choice([ALIVE, SURFACED], n), temp=u(-2.0, 35.0, n),
        salt=u(0.0, 42.0, n), u10=u(-20.0, 20.0, n), v10=u(-20.0, 20.0, n), hs=u(0.0, 15.0, n),
        per=u(1.0, 20.0, n), oil_d=np.exp(u(math.log(1e-6), math.log(5e-2), n)),
        oil_q0=np.rint(u(1.0, 2.0 ** 24, n)), oil_f_evap=u(0.0, 0.6, n),
        oil_mass=u(0.0, 2.0, n), oil_mass_evap=u(0.0, 2.0, n),
        teos10=rng.integers(0, 2, n).astype(float), temp_offset=rng.choice([0.0, 273.15], n),
        evap_scheme=rng.integers(0, 3, n).astype(float), pct_d=u(0.0, 100.0, n),
        f_max=u(0.6, 1.0, n), p0_bar=np.exp(u(math.log(1e-4), 0.0, n)),
        film_m=np.exp(u(math.log(1e-6), math.log(0.05), n)),
        entrain=rng.integers(0, 2, n).astype(float), jonswap=rng.integers(0, 2, n).astype(float),
        fetch=np.exp(u(math.log(1e3), math.log(1e6), n)),
        johansen=rng.integers(0, 2, n).astype(float),
        wind_used=rng.integers(0, 2, n).astype(float), q=np.full(n, 2.0 ** -23),
        rho_o=u(700.0, 1060.0, n), mu_o=np.exp(u(math.log(1e-3), math.log(50.0), n)),
        sigma_ow=u(0.002, 0.09, n))
    x["z"] = np.where(x["status"] == SURFACED, 0.0, u(0.0, 200.0, n))
    x["temp"] += x["temp_offset"]
    for name in ("n_ts", "n_wind", "n_light", "n_pour"):
        x[name] = rng.integers(0, 9, n).astype(float)
    nan = dict(x)
    for name in ("temp", "salt", "u10", "v10", "hs", "per"):
        lost = rng.random(n) < (0.025 if name in ("temp", "salt") else 0.05)
        if name in ("hs", "per"):
            lost &= x["jonswap"] == 0.0
        x[name] = np.where(lost, 0.0, x[name])
        x[name + "_ok"] = (~lost).astype(float)
        nan[name] = np.where(lost, np.nan, x[name])
    return x, nan


def _wanted(x):
    """The outputs from the reference; a sample that is not usable is NaN in ``x``."""
    n = x["dt"].size
    status = x["status"]
    surf = status == SURFACED
    parts = [ref.water_state(x["temp"], x["salt"], x["z"], conv, x["temp_offset"])
             for conv in ("eos80", "teos10")]
    ts_ok, t, rho_w, nu = (np.where(x["teos10"] == 1.0, b, a) for a, b in zip(*parts))
    wind = np.sqrt(x["u10"] ** 2 + x["v10"] ** 2)
    f = x["oil_f_evap"].copy()
    for code, scheme in ((1.0, "fingas_log"), (2.0, "medslik")):
        f = np.where(x["evap_scheme"] == code, ref.evaporation_step(
            scheme, x["oil_f_evap"], status, t, ts_ok, wind, x["dt"], x["pct_d"], x["f_max"],
            x["p0_bar"], x["film_m"]), f)
    mass, evap = ref.mass_update(x["oil_q0"], f, x["q"], x["oil_mass"], x["oil_mass_evap"], surf)
    hs_j, tp_j = ref.jonswap_hs_tp(wind, x["fetch"])
    hs = np.where(x["jonswap"] == 1.0, hs_j, x["hs"])
    tp = np.where(x["jonswap"] == 1.0, tp_j, x["per"])
    sea_ok = ref.sea_state_valid(hs, tp)
    q, d_o, d50 = ref.entrainment_rate(status, ts_ok, rho_w, x["rho_o"], x["mu_o"], x["sigma_ow"],
                                       hs, tp, wind)
    rise = np.where(x["johansen"] == 1.0, ref.w_rise_johansen(x["oil_d"], x["rho_o"], rho_w, nu),
                    ref.w_rise_tkalich(x["oil_d"], x["rho_o"], rho_w, nu))
    ts, lost, heavy = ref.stage2_counts(status, ts_ok, x["u10"], x["v10"], x["rho_o"], rho_w,
                                        wind_process=x["wind_used"] == 1.0,
                                        entrainment=x["entrain"] == 1.0)
    usable = ts_ok & (rho_w > x["rho_o"])                       # else the diameters are stand-ins
    assert n == f.size
    return dict(oil_mass=mass, oil_mass_evap=evap, oil_f_evap=f, n_ts=x["n_ts"] + ts,
                n_wind=x["n_wind"] + lost, n_light=x["n_light"] + heavy, n_pour=x["n_pour"],
                oil_w=np.where((status == ALIVE) & ts_ok, rise, 0.0), oil_q_ent=q,
                oil_hs=np.where(sea_ok, hs, 0.0), oil_d50=d50, oil_d_o=d_o,
                oil_sea_ok=sea_ok.astype(float)), usable


def _table(name, columns, compiled):
    """The outputs of the kernel ``name`` on every row, one column each."""
    fn = getattr(oil_mod, name)
    names = list(inspect.signature(fn).parameters)
    x = np.column_stack([columns[k] for k in names])
    n_out = len(OUTPUTS) if name.endswith("column") else 7
    if not compiled:
        return np.array([fn(*row) for row in x.tolist()])
    from numba import njit
    from kelp.backends.numba.ops_numba import register_physics_modules
    register_physics_modules(("kelp.api.seawater", "kelp.modules.oil"))
    scope = {"oil": oil_mod}
    exec("def run(x, out):\n    for i in range(len(x)):\n"
         f"        {', '.join(f'out[i, {j}]' for j in range(n_out))} = oil.{name}("
         f"{', '.join(f'x[i, {j}]' for j in range(len(names)))})\n", scope)
    out = np.empty((len(x), n_out))
    njit(scope["run"])(x, out)
    return out


@pytest.mark.parametrize("compiled", [False, True], ids=["python", "compiled"])
@pytest.mark.parametrize("name", WRAPPERS)
def test_wrappers_against_oracle(name, compiled):
    """5 000 random inputs: every output equals the NumPy reference within 1e-12; both masses
    of the slick are whole quanta that add up to the released ones exactly, and a droplet keeps
    its own bit for bit.

    Mutants: two arguments exchanged between a kernel and its helper -> red; the convention not
    handed on -> red."""
    x, nan = _inputs(5000, 21)
    out = _table(name, x, compiled)
    want, usable = _wanted(nan)
    names = OUTPUTS[:out.shape[1]]
    for j, key in enumerate(names):
        rows = usable if key in ("oil_d50", "oil_d_o") else slice(None)
        np.testing.assert_allclose(out[rows, j], want[key][rows], rtol=1e-12, atol=1e-300,
                                   err_msg=key)
        assert np.isfinite(out[:, j]).all(), key
    got = dict(zip(names, out.T))
    surf = x["status"] == SURFACED
    np.testing.assert_array_equal((got["oil_mass"] + got["oil_mass_evap"])[surf],
                                  (x["oil_q0"] * x["q"])[surf])
    for key in ("oil_mass", "oil_mass_evap", "oil_f_evap"):
        np.testing.assert_array_equal(got[key][~surf], x[key][~surf])
    if name.endswith("column"):
        assert 500 < np.count_nonzero(got["oil_q_ent"]) and 1000 < np.count_nonzero(got["oil_w"])
        assert 50 < np.count_nonzero(got["oil_sea_ok"] == 0.0)


# ---------------------------------------------------------------------------
# the declaration and a run
# ---------------------------------------------------------------------------

def _bound(**settings):
    """``(kernel name, {parameter: input}, outputs)`` of the ``update_state`` kernel."""
    from tests.test_oil_config import BARE, DEEP, FLAT, shaped
    flat = settings.pop("flat", False)
    module = shaped(FLAT if flat else DEEP, **{**(BARE if flat else {}), **settings})
    (spec,) = [k for k in module.kernels() if k.hook == "update_state"]
    assert spec.statuses == ("ALIVE", "SURFACED")
    names = list(inspect.signature(spec.function).parameters)
    assert len(names) == len(spec.inputs)
    return spec.function.__name__, dict(zip(names, spec.inputs)), spec.outputs


def test_stage2_declaration():
    """Every parameter of the kernel is bound to the input of its name; the wind and the sea state
    of a process the run does not have to 0 with the flag 1 (the period to 1 s); the column kernel
    runs with entrainment only.

    Mutants: the wave height and the period exchanged -> red; the wind of a run that reads none
    bound to the stream -> red; the column kernel chosen by ``vertical`` -> red."""
    from tests.test_oil_config import JONSWAP, MEDSLIK
    fields = {**{n: f"field.{n}" for n in ("temp", "salt", "u10", "v10", "hs")},
              **{f"{n}_ok": f"field_ok.{n}" for n in ("temp", "salt", "u10", "v10", "hs")}}
    waves = {**fields, "per": "field.tp", "per_ok": "field_ok.tp"}
    counters = {"n_ts": "oil_n_ts_invalid", "n_wind": "oil_n_wind_invalid",
                "n_light": "oil_n_not_lighter", "n_pour": "oil_n_below_pour_point"}
    no_wind = {"u10": "const.zero", "v10": "const.zero", "u10_ok": "const.one",
               "v10_ok": "const.one"}
    no_sea = {"hs": "const.zero", "hs_ok": "const.one", "per": "const.one", "per_ok": "const.one"}
    own = ("dt", "status", "z", "oil_d", "oil_mass", "oil_q0", "oil_mass_evap", "oil_f_evap")
    masses = ("oil_mass", "oil_mass_evap", "oil_f_evap") + tuple(counters.values())
    column = ("oil_w", "oil_q_ent", "oil_hs", "oil_d50", "oil_d_o", "oil_sea_ok")
    for settings, deep, changed in (
            ({}, True, {}),
            ({"period_kind": "tm02"}, True, {"per": "field.tm02", "per_ok": "field_ok.tm02"}),
            (JONSWAP, True, no_sea),
            ({"entrainment": False}, False, {**no_wind, **no_sea}),
            ({"entrainment": False, **MEDSLIK}, False, no_sea),
            ({"flat": True}, False, {**no_wind, **no_sea})):
        name, inputs, outputs = _bound(**settings)
        assert name == WRAPPERS[deep] and outputs == masses + (column if deep else ())
        want = {**waves, **counters, **{n: n for n in own}, **changed}
        assert inputs == {n: want.get(n, f"const.{n}") for n in inputs}, settings
        assert ("oil_d" in inputs) is deep


@pytest.mark.parametrize("jonswap", [False, True], ids=["waves", "jonswap"])
def test_rate_of_a_run(tmp_path, monkeypatch, jonswap):
    """A 3-D run under a wind of 10 m/s with waves of 2 m and 6 s: the rate, the sea state and the
    diameters the restart file holds after the last step are those of the reference.

    Mutant: the inputs of the kernel bound in another order -> red."""
    import xarray as xr
    import yaml
    from tests import _surface_drift_synth as sd
    from tests.test_oil_config import JONSWAP, _run_config, section
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path / "drivers"))
    raw = section(windage=0, **(JONSWAP if jonswap else {}))
    path = _run_config(tmp_path, raw, seeds=[(5.0, 5.0), (5.1, 5.0)], three_d=True, n_steps=2)
    if jonswap:
        doc = yaml.safe_load(path.read_text())
        del doc["data"]["aux_streams"]["waves"]
        path.write_text(yaml.safe_dump(doc))
    out = sd.run(path)
    with xr.open_dataset(out["restart"], decode_times=False) as ds:
        held = {n: ds[f"restart_extra_{n}"].values for n in OUTPUTS if n.startswith("oil_")}
    hs, tp = ref.jonswap_hs_tp(10.0, 170000.0) if jonswap else (2.0, 6.0)
    ok, t, rho_w, _nu = ref.water_state(10.0, 35.0, 0.0, "eos80", 0.0)
    q, d_o, d50 = ref.entrainment_rate(np.full(2, 6), ok, rho_w, 880.0, 0.05, 0.022, hs, tp, 10.0)
    for name, want in (("oil_q_ent", q), ("oil_hs", hs), ("oil_d_o", d_o), ("oil_d50", d50),
                       ("oil_sea_ok", 1), ("oil_w", 0.0)):
        np.testing.assert_allclose(held[name], np.broadcast_to(want, 2), rtol=1e-12, err_msg=name)
    f = ref.fingas_coeff(15.0, t) * np.log1p(20.0)
    np.testing.assert_allclose(held["oil_f_evap"], f, rtol=1e-12)
    assert (q > 0.0).all()
