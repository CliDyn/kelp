"""The kernels of the iceberg module: wind drift, sea-ice lock, melt, capsize and grounding.

The expected numbers are those of the published formulas (Wagner et al. 2017a, 2017b; Rackow et al.
2017; Merino et al. 2016; England et al. 2020) and of the NEMO and FESOM2 iceberg code, worked out
apart from the kernels.

Each test names the mutants of the source that turn it red.
"""
from __future__ import annotations

import inspect
import itertools
import math

import numpy as np
import pytest

import kelp.modules.iceberg as berg

RHO_AIR, RHO_BERG, RHO_WATER, C_AIR, C_WATER = 1.2, 850.0, 1025.0, 1.3, 0.9
GAMMA = math.sqrt(RHO_AIR * (RHO_WATER - RHO_BERG) * C_AIR / (RHO_WATER * RHO_BERG * C_WATER))
RATIO = RHO_BERG / RHO_WATER
EPS_C = math.sqrt(6.0 * RATIO * (1.0 - RATIO))
DAY = 86400.0

DRIFTING, AGROUND, MELTED = (6, 12), (7, 10), (8, 6)
NO_CHANGE = (0, 0)
WRITES = ("berg_length", "berg_width", "berg_thickness", "berg_draft", "berg_water_depth",
          "berg_mass", "berg_melt_basal", "berg_melt_side", "berg_melt_erosion", "berg_dmelt",
          "berg_n_capsized", "berg_n_held", "berg_n_slid", "berg_n_locked", "berg_n_no_wind",
          "berg_n_no_water", "berg_n_no_ice", "berg_n_no_bed")
OUTPUTS_2D = ("status", "reason") + WRITES
OUTPUTS = ("status", "reason", "z") + WRITES

#: a berg of 1000 x 800 x 250 m afloat in deep water, one day, every sample valid
BASE = dict(
    dt=DAY, status0=6.0, held=0.0, slid=0.0, z_top=0.0, depth_nn=4000.0, eta_nn=0.0, u_start=0.1,
    v_start=0.0,
    u_ref=0.0, v_ref=0.0, u_ref_ok=1.0, v_ref_ok=1.0, u_top=0.0, v_top=0.0, u_top_ok=1.0,
    v_top_ok=1.0, t_top=1.0, t_top_ok=1.0,
    t_keel=0.5, t_keel_ok=1.0, side_rate=0.004, side_ok=1.0, t_mean=0.0, t_mean_ok=1.0, s_top=34.0,
    s_top_ok=1.0, s_mean=0.0, s_mean_ok=1.0, u10=9.0, v10=0.0, u10_ok=1.0, v10_ok=1.0, conc=0.5,
    conc_ok=1.0,
    thick=0.5, thick_ok=1.0, all_masked=0.0, berg_length=1000.0, berg_width=800.0,
    berg_thickness=250.0,
    berg_draft=RATIO * 250.0, berg_v0=2.0e8, berg_q0=170_000_000.0, berg_melt_basal=0.0,
    berg_melt_side=0.0, berg_melt_erosion=0.0, berg_n_capsized=0.0, berg_n_held=0.0,
    berg_n_slid=0.0, berg_n_locked=0.0,
    berg_n_no_wind=0.0, berg_n_no_water=0.0, berg_n_no_ice=0.0, berg_n_no_bed=0.0, ratio=RATIO,
    q=1000.0, eps_c=EPS_C, slip_floor=0.01, cb=0.58, b1=7.62e-3, b2=1.29e-3, t_offset=0.0,
    decay=1.0, basal_keel=1.0, gate=1.0, side_kind=0.0, england=0.0, capsize=1.0, grounding=1.0,
    lock_on=1.0, strength_on=1.0)
#: no melt at all: nothing but the capsize and the grounding test
NO_DECAY = dict(decay=0.0)


def raw_step(name="iceberg_step", **changes):
    unknown = set(changes) - set(BASE)
    assert not unknown, unknown
    values = {**BASE, **changes}
    fn = getattr(berg, name)
    return fn(*(float(values[p]) for p in inspect.signature(fn).parameters))


def step(name="iceberg_step", **changes):
    """The outputs of one step, by name."""
    return dict(zip(OUTPUTS if name == "iceberg_step" else OUTPUTS_2D, raw_step(name, **changes)))


def pair(out):
    return out["status"], out["reason"]


def new_berg(length, width, thickness, q=1000.0):
    """The properties of a berg at the release."""
    v0 = berg.iceberg_init_volume(length, width, thickness)
    return dict(berg_length=length, berg_width=width, berg_thickness=thickness,
                berg_draft=berg.iceberg_init_draft(thickness, RATIO), berg_v0=v0,
                berg_q0=berg.iceberg_init_quanta(v0, 1.0, RHO_BERG, q))


def after(state, out):
    """The properties of the next step."""
    return {**state, **{k: out[k] for k in WRITES if k in BASE}}


def melted(out):
    return out["berg_melt_basal"] + out["berg_melt_side"] + out["berg_melt_erosion"]


def melt_rates(**changes):
    """``(basal, side, erosion)`` in m/day, from the helper of the step kernel."""
    v = {**BASE, **changes}
    slip = max(math.hypot(v["u_start"] - v["u_ref"], v["v_start"] - v["v_ref"]), v["slip_floor"])
    v = {**v, "slip": slip}
    fn = berg._melt_rates
    return fn(*(float(v[p]) for p in inspect.signature(fn).parameters))


def drift(ua, va, lat, length, u_anom=0.0, v_anom=0.0, status=6.0, time_dir=1.0,
          anom_ok=(1.0, 1.0), wind_ok=(1.0, 1.0), width=None):
    return berg.iceberg_drift(status, time_dir, lat, u_anom, v_anom, *anom_ok, ua, va, *wind_ok,
                              length, length / 1.5 if width is None else width, GAMMA, C_WATER)


def bits(*values):
    return np.array(values, dtype=np.float64).tobytes()


# ---------------------------------------------------------------------------
# release
# ---------------------------------------------------------------------------

def test_release():
    """The status, the ordered sizes, the draft and the mass at the release.

    Mutants: longer and shorter exchanged -> red; the mass not rounded to whole quanta -> red."""
    assert (GAMMA, EPS_C, RATIO) == pytest.approx(
        (0.01865901325647753, 0.9216801769605457, 0.8292682926829268), rel=1e-15)
    assert berg.iceberg_init_status() == DRIFTING
    assert (berg.iceberg_init_longer(300.0, 500.0), berg.iceberg_init_shorter(300.0, 500.0)) == (
        500.0, 300.0)
    assert berg.iceberg_init_value(7.0) == 7.0
    assert berg.iceberg_init_draft(250.0, RATIO) == RATIO * 250.0
    v0 = berg.iceberg_init_volume(1000.0, 800.0, 250.0)
    assert v0 == 2.0e8
    assert berg.iceberg_init_quanta(v0, 1.0, RHO_BERG, 1000.0) == 170_000_000.0
    assert berg.iceberg_init_quanta(10.0, 3.0, 850.0, 1000.0) == 26.0            # 25.5, to even
    assert berg.iceberg_init_mass(26.0, 1000.0) == 26_000.0


# ---------------------------------------------------------------------------
# drift
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("lat, length, expected", [
    (65.0, 200.0, (0.192050955, 0.019764621)),
    (65.0, 2000.0, (0.052251239, -0.08442236)),
    (65.0, 20000.0, (0.002981718, -0.009839397)),
    (-65.0, 200.0, (0.171215726, 0.089215383)),
    (-65.0, 2000.0, (-0.00284843, 0.099243203)),
    (-65.0, 20000.0, (-0.002926858, 0.009855855))])
def test_wind_term(lat, length, expected):
    """The wind term of Wagner et al. (2017a) for a wind of (10, 3) m/s: a small berg goes with
    the wind, a large one across it, to the right in the north and to the left in the south.

    Mutants: the drag coefficients of air and water exchanged in gamma (0.01298) -> red; the
    cross-wind sign always that of the north -> the southern cases red."""
    np.testing.assert_allclose(drift(10.0, 3.0, lat, length), expected, rtol=0.0, atol=1e-9)


def test_wind_term_second_wind():
    np.testing.assert_allclose(drift(8.0, -6.0, 65.0, 2000.0),
                               (-0.03568312619691163, -0.08430955265889077), rtol=0.0, atol=1e-15)


def test_wind_term_solves_the_momentum_balance():
    """The drift relative to the water balances Coriolis force, water drag and air drag (Wagner et
    al. 2017a, Eq. 3), for winds, sizes and latitudes of both hemispheres.

    Mutant: ``b`` of the branch above 1 without ``3 u^2`` -> red."""
    length, thickness = 900.0, 200.0
    for ua, va, lat, scale in itertools.product((0.5, -12.0), (3.0, 25.0), (-75.0, -30.0, 60.0),
                                                (0.2, 1.0, 30.0)):
        lng, wid = length * scale, length * scale / 1.5
        du, dv = drift(ua, va, lat, lng)
        a_water = RATIO * (2.0 / math.pi) * (lng + wid) * thickness
        a_air = (RHO_WATER - RHO_BERG) / RHO_BERG * a_water
        f = 2.0 * 7.2921e-5 * math.sin(math.radians(lat))
        coriolis = RHO_BERG * lng * wid * thickness * f
        water = 0.5 * RHO_WATER * C_WATER * a_water * math.hypot(du, dv)
        air = 0.5 * RHO_AIR * C_AIR * a_air * math.hypot(ua, va)
        # water minus berg = (-du, -dv); k x (x, y) = (-y, x)
        residual = (coriolis * dv - water * du + air * ua, -coriolis * du - water * dv + air * va)
        assert math.hypot(*residual) < 1e-11 * air * math.hypot(ua, va)


@pytest.mark.parametrize("lam, a, b", [
    (0.01, 0.009999999900000002, 9.999999850000006e-07),
    (1.0, 0.6180339887498948, 0.48586827175664565),
    (1e6, 9.999999999995e-07, 0.99999999999925)])
def test_ab_branches(lam, a, b):
    """The two factors far below, at and far above the change of the branch.

    Mutant: the printed form with its cancelling difference -> ``b`` is 0 at 0.01, red."""
    np.testing.assert_allclose(berg._wagner_ab(lam), (a, b), rtol=1e-14, atol=0.0)


def test_ab_continuous():
    np.testing.assert_allclose(berg._wagner_ab(math.nextafter(1.0, 2.0)), berg._wagner_ab(1.0),
                               rtol=1e-15)


def test_wind_edges():
    """The equator, a berg of no size, a missing and a zero wind stay finite; without wind the
    column term passes bit for bit, without a column it is 0; other statuses get exactly 0.

    Mutants: no lower limit of ``f`` -> ZeroDivisionError at the equator; the validity of the wind
    ignored -> red."""
    at_equator = drift(10.0, 0.0, 0.0, 200.0)
    np.testing.assert_allclose(at_equator, (GAMMA * 10.0, 0.0), rtol=1e-3, atol=1e-3)
    assert all(math.isfinite(x) for x in drift(10.0, 3.0, 65.0, 0.0, width=0.0))
    for lat in (65.0, -65.0, 0.0):
        for anomaly in ((0.0123456789, -0.3), (0.0, 0.0), (1e-300, -1e-17)):
            assert bits(*drift(0.0, 0.0, lat, 2000.0, *anomaly)) == bits(*anomaly)
            for one in ((0.0, 1.0), (1.0, 0.0)):
                assert bits(*drift(9.0, 9.0, lat, 2000.0, *anomaly, wind_ok=one)) == bits(*anomaly)
                assert (drift(9.0, 9.0, lat, 2000.0, *anomaly, anom_ok=one)
                        == drift(9.0, 9.0, lat, 2000.0))
    for status in (0.0, 1.0, 7.0, 8.0):
        assert bits(*drift(9.0, 9.0, 65.0, 2000.0, 0.1, 0.1, status=status)) == bits(0.0, 0.0)
    forward = drift(9.0, 4.0, 65.0, 2000.0, 0.1, 0.2)
    assert drift(9.0, 4.0, 65.0, 2000.0, 0.1, 0.2, time_dir=-1.0) == (-forward[0], -forward[1])


# ---------------------------------------------------------------------------
# lock
# ---------------------------------------------------------------------------

def test_lock():
    """The two ramps of the sea-ice lock.  The thickness input is the volume over the
    concentration, so the kernel multiplies by the same concentration, which may exceed 1.

    Mutants: the strength ramp from 8000 N/m -> red at 0.95; the thickness not multiplied by the
    concentration -> red; the concentration not clipped in the exponential -> red at 1.005."""
    ramp = {0.0: 0.0, 0.85: 0.0, 0.86: 0.0, 0.87: 0.25, 0.88: 0.5, 0.89: 0.75, 0.90: 1.0, 0.95: 1.0,
            1.01: 1.0}
    for conc, alpha in ramp.items():
        assert berg.iceberg_lock(conc, 1.0, 1.0) == pytest.approx(alpha, abs=1e-12)
    assert berg.iceberg_lock(0.86, 1.0, 1.0) == 0.0 and berg.iceberg_lock(0.90, 1.0, 1.0) == 1.0

    def strong(conc, volume, conc_ok=1.0, uv_ok=1.0, thick_ok=1.0):
        return berg.iceberg_lock_strong(conc, conc_ok, uv_ok, volume / conc, thick_ok)

    assert strong(0.95, 1.0) == pytest.approx(0.11919627447628015, rel=1e-12)
    assert strong(0.90, 3.6945281) == pytest.approx(1.0, abs=1e-7)
    assert strong(1.005, 0.5) == 1.0
    assert strong(1.005, 0.46) == pytest.approx(0.7333333333333333, rel=1e-12)
    assert strong(0.88, 10.0) == pytest.approx(0.5, abs=1e-12)
    for missing in ("conc_ok", "uv_ok", "thick_ok"):
        assert bits(strong(1.0, 3.0, **{missing: 0.0})) == bits(0.0)
    assert bits(berg.iceberg_lock(1.0, 0.0, 1.0)) == bits(0.0)
    assert bits(berg.iceberg_lock(1.0, 1.0, 0.0)) == bits(0.0)


# ---------------------------------------------------------------------------
# melt
# ---------------------------------------------------------------------------

def test_rates_one_step():
    """The three rates, the sizes and the quanta of one day.

    Mutants: the basal melt from the temperature at the surface -> red; the quanta of the erosion
    taken before those of the side -> red."""
    np.testing.assert_allclose(melt_rates(), (0.10390597151446278, 0.004, 2.5972373688902373),
                               rtol=1e-13)
    out = step()
    np.testing.assert_allclose(
        [out[k] for k in ("berg_length", "berg_width", "berg_thickness")],
        (997.3987626311098, 797.3987626311098, 249.89609402848555), rtol=1e-14)
    assert [out[k] for k in ("berg_melt_basal", "berg_melt_side", "berg_melt_erosion")] == [
        70_656.0, 1_529.0, 991_594.0]
    assert out["berg_draft"] == RATIO * out["berg_thickness"]
    assert out["berg_dmelt"] == melted(out) * 1000.0
    assert out["berg_mass"] == (170_000_000.0 - melted(out)) * 1000.0
    assert pair(out) == NO_CHANGE and out["z"] == 0.0
    assert not any(out[k] for k in WRITES if k.startswith("berg_n_"))


def test_two_heads_agree():
    """The step without a depth output gives the same values."""
    for changes in ({}, dict(depth_nn=100.0), dict(berg_q0=0.0)):
        full = raw_step(**changes)
        assert raw_step("iceberg_step_2d", **changes) == full[:2] + full[3:]
    assert step(z_top=0.5)["z"] == 0.5


def test_side_options():
    """The side melt from the surface temperature, and from the thermal driving of Rackow et al.
    (2017) with the freezing point at half the draft.

    Mutant: the freezing point at the surface pressure -> red."""
    assert melt_rates(side_kind=1.0)[1] == pytest.approx(0.00891, rel=1e-13)
    assert melt_rates(side_kind=2.0, t_mean=0.6, s_mean=34.5)[1] == pytest.approx(
        0.028127667502913276, rel=1e-13)
    assert melt_rates(side_kind=2.0, t_mean=-3.0, s_mean=34.5)[1] == 0.0


def test_england():
    """The coefficients and the erosion of England et al. (2020)."""
    got = melt_rates(cb=0.57888, b1=0.0076032, b2=0.001296, basal_keel=0.0, gate=0.0,
                     side_kind=1.0, u10=10.0, england=1.0)
    np.testing.assert_allclose(got, (0.11522813944500425, 0.0088992, 2.768598157273261), rtol=1e-13)


def test_erosion_takes_the_wind_over_the_surface_current():
    """Mutant: the current at the surface left out -> red."""
    moving = melt_rates(u_top=1.0, v_top=2.0, u10=10.0, v10=2.0)
    np.testing.assert_allclose(moving[2], melt_rates()[2], rtol=1e-14)
    assert melt_rates(england=1.0, u_top=5.0)[2] == melt_rates(england=1.0)[2]


def test_freezing_gate():
    """No basal melt at the freezing point of the surface water; just above it the berg melts.

    Mutant: ``>=`` -> red."""
    at = berg._t_freeze(34.0, 0.0)
    assert at == pytest.approx(-1.8650023084471001, rel=1e-15)
    assert melt_rates(t_top=at)[0] == 0.0
    assert melt_rates(t_top=math.nextafter(at, 0.0))[0] > 0.1
    assert melt_rates(t_top=at, gate=0.0)[0] > 0.1


def test_side_melt_not_negative():
    """Between about -5.9 and 0 degC the quadratic is negative; the berg does not grow.

    Mutant: no lower limit -> red (-0.0095 m/day)."""
    assert melt_rates(side_kind=1.0, t_top=-1.8)[1] == 0.0
    out = step(side_kind=1.0, t_top=-1.8, u10=0.0)
    assert out["berg_length"] == 1000.0 and out["berg_melt_side"] == 0.0


def test_kelvin():
    """Temperatures in kelvin give the same quanta.  The side rate has its offset already.

    Mutant: one of the three temperatures without the offset -> red."""
    for kind in (0.0, 1.0, 2.0):
        water = dict(side_kind=kind, s_mean=34.5)
        cold = step(t_top=1.0, t_keel=0.5, t_mean=0.6, **water)
        warm = step(t_top=274.15, t_keel=273.65, t_mean=273.75, t_offset=273.15, **water)
        names = ("berg_mass", "berg_melt_basal", "berg_melt_side", "berg_melt_erosion",
                 "berg_dmelt")
        assert bits(*(cold[k] for k in names)) == bits(*(warm[k] for k in names))


@pytest.mark.parametrize("flag", ["u_ref_ok", "v_ref_ok", "u_top_ok", "v_top_ok", "t_top_ok",
                                  "t_keel_ok", "side_ok", "t_mean_ok", "s_top_ok", "s_mean_ok"])
def test_missing_water(flag):
    """Without a sample of the water the berg keeps its size, the step is counted, and the
    grounding test still runs.

    Mutant: a validity left out -> red."""
    out = step(**{flag: 0.0}, depth_nn=100.0)
    assert [out[k] for k in WRITES[:3]] == [1000.0, 800.0, 250.0]
    assert melted(out) == 0.0 and out["berg_dmelt"] == 0.0
    assert out["berg_n_no_water"] == 1.0 and out["berg_n_no_wind"] == 0.0
    assert pair(out) == AGROUND
    assert step(**{flag: 0.0}, decay=0.0)["berg_n_no_water"] == 0.0


@pytest.mark.parametrize("flag", ["u10_ok", "v10_ok"])
def test_missing_wind(flag):
    """A missing wind is a calm for the erosion, and counted."""
    out = step(**{flag: 0.0}, u10=50.0, u_top=0.3)
    calm = step(u10=0.0, u_top=0.3)
    assert (out["berg_n_no_wind"], calm["berg_n_no_wind"]) == (1.0, 0.0)
    assert {**out, "berg_n_no_wind": 0.0} == calm
    assert out["berg_melt_erosion"] > 0.0 and out["berg_n_no_water"] == 0.0


def test_no_melt_keeps_the_quanta():
    """A berg that does not melt keeps every quantum, also after it rolled, where the product of
    the three sizes may round otherwise; seen with counts just below ``2**53``.

    Mutant: the quanta computed again from the volume without melt -> red."""
    rng = np.random.default_rng(5)
    q, rolled = 2e-5, 0.0
    for length, width, thickness in rng.uniform(300.0, 500.0, (400, 3)).tolist():
        state = new_berg(max(length, width), min(length, width), thickness, q=q)
        assert 1e15 < state["berg_q0"] < 2.0 ** 53
        for changes in (NO_DECAY, dict(t_keel_ok=0.0)):
            now = after(state, step(**state, **changes, q=q))
            out = step(**now, **changes, q=q)
            assert [out[k] for k in WRITES[6:10]] == [0.0] * 4
            assert out["berg_mass"] == state["berg_q0"] * q
            rolled += out["berg_n_capsized"]
    assert rolled > 100.0


def test_melt_to_zero():
    """A small berg melts out on day 273, with every quantum booked.

    Mutant: the sizes kept at the end -> red."""
    state = new_berg(300.0, 300.0, 40.0)
    assert state["berg_q0"] == 3_060_000.0
    for day in range(1, 400):
        out = step(**state, t_top=1.0, t_keel=1.0, side_kind=1.0, u10=0.0, conc=1.0)
        state = after(state, out)
        if pair(out) != NO_CHANGE:
            break
    assert day == 273 and pair(out) == MELTED
    assert [out[k] for k in ("berg_length", "berg_width", "berg_thickness", "berg_draft",
                             "berg_mass")] == [0.0] * 5
    assert melted(out) == 3_060_000.0 and out["z"] == 0.0


def test_identity_400_steps():
    """Released mass = present mass + the three melts, in whole quanta, at every step; the melt of
    the step is the difference of two masses.

    Mutant: each decrement rounded from its own volume -> red."""
    rng = np.random.default_rng(20261223)
    state = new_berg(900.0, 215.0, 210.0)
    q0, mass = state["berg_q0"], state["berg_q0"] * 1000.0
    for _ in range(400):
        out = step(**state, dt=21600.0, t_top=rng.uniform(-1.8, 3.0), t_keel=rng.uniform(-1.8, 2.0),
                   side_rate=rng.uniform(0.0, 0.02), u_start=rng.uniform(-0.3, 0.3),
                   u10=rng.uniform(-9.0, 9.0), conc=rng.uniform(0.0, 1.0),
                   u10_ok=float(rng.random() > 0.05), t_keel_ok=float(rng.random() > 0.05),
                   depth_nn=rng.uniform(100.0, 250.0))
        parts = [out[k] for k in ("berg_melt_basal", "berg_melt_side", "berg_melt_erosion")]
        assert all(p == math.floor(p) for p in parts)
        assert q0 == out["berg_mass"] / 1000.0 + sum(parts)
        assert out["berg_dmelt"] == mass - out["berg_mass"] >= 0.0
        mass = out["berg_mass"]
        state = after(state, out)
    assert 0.0 < mass < q0 * 1000.0 and out["berg_n_capsized"] >= 1.0


# ---------------------------------------------------------------------------
# capsize
# ---------------------------------------------------------------------------

def test_capsize():
    """A berg losing 1 m a day at its sides rolls on day 16 and again on day 47 (Wagner et al.
    2017b); at the critical ratio it does not roll, one bit below it does.

    Mutants: the threshold with the wrong sign (1.1023) -> red; the test before the melt of the
    step -> a day later, red; ``<=`` -> red at the critical ratio."""
    state = new_berg(300.0, 200.0, 200.0)
    # erosion: (1/12) (T + 2) (1.5 sqrt(4) + 0.1 * 4) * 2 = 1 m/day
    water = dict(t_top=-0.2352941176470589, t_keel=-4.0, side_rate=0.0, gate=0.0, u10=4.0, conc=0.0)
    rolls = []
    for day in range(1, 48):
        out = step(**state, **water)
        if out["berg_n_capsized"] > state.get("berg_n_capsized", 0.0):
            rolls.append(day)
        if day == 16:
            np.testing.assert_allclose([out[k] for k in WRITES[:3]], (284.0, 200.0, 184.0),
                                       rtol=0.0, atol=1e-9)
        state = after(state, out)
    assert rolls == [16, 47]


def test_capsize_threshold():
    thickness = 200.0
    ratio = 0.9
    at = dict(NO_DECAY, berg_length=500.0, berg_width=ratio * thickness, berg_thickness=thickness)
    w_h = at["berg_width"] / thickness
    assert step(**at, eps_c=w_h)["berg_n_capsized"] == 0.0
    below = step(**at, eps_c=math.nextafter(w_h, 1.0))
    assert below["berg_n_capsized"] == 1.0
    assert [below[k] for k in WRITES[:3]] == [500.0, 200.0, 180.0]
    assert below["berg_draft"] == RATIO * 180.0
    # a tall berg: the thickness becomes the length
    tall = dict(NO_DECAY, berg_length=100.0, berg_width=90.0, berg_thickness=200.0)
    assert [step(**tall)[k] for k in WRITES[:3]] == [200.0, 100.0, 90.0]
    assert [step(**tall, capsize=0.0)[k] for k in WRITES[:3]] == [100.0, 90.0, 200.0]


# ---------------------------------------------------------------------------
# grounding
# ---------------------------------------------------------------------------

def test_grounding():
    """A berg is aground where its draft exceeds the bed depth plus the surface elevation, and
    floats again at equality.

    Mutants: the draft of the step start -> red (the berg melts free in this step); ``>=`` -> red
    at equality; the elevation left out -> red."""
    draft = RATIO * 250.0
    assert pair(step(**NO_DECAY, depth_nn=draft)) == NO_CHANGE
    assert pair(step(**NO_DECAY, depth_nn=math.nextafter(draft, 0.0))) == AGROUND
    aground = dict(NO_DECAY, status0=7.0)
    assert pair(step(**aground, depth_nn=draft)) == DRIFTING
    assert pair(step(**aground, depth_nn=math.nextafter(draft, 0.0))) == NO_CHANGE

    deep = dict(NO_DECAY, ratio=200.5 / 250.0, depth_nn=200.0)
    assert pair(step(**deep, eta_nn=1.0)) == NO_CHANGE
    assert pair(step(**deep, eta_nn=0.0)) == AGROUND
    assert pair(step(**deep, eta_nn=-1.0)) == AGROUND
    assert pair(step(**deep, eta_nn=1.0, status0=7.0)) == DRIFTING

    # the melt of this step keeps a berg afloat, and sets one free
    for status0, expected in ((6.0, NO_CHANGE), (7.0, DRIFTING)):
        new_draft = step(status0=status0)["berg_draft"]
        assert new_draft < draft
        assert pair(step(status0=status0, depth_nn=0.5 * (draft + new_draft))) == expected

    assert pair(step(**NO_DECAY, depth_nn=10.0, grounding=0.0)) == NO_CHANGE
    for status0 in (6.0, 7.0):
        unknown = step(**NO_DECAY, depth_nn=math.nan, status0=status0)
        assert pair(unknown) == NO_CHANGE and unknown["berg_n_no_bed"] == 1.0
    assert step(depth_nn=math.nan, grounding=0.0)["berg_n_no_bed"] == 0.0


def test_slip_at_rest():
    """The slip of a berg aground or held at a coast is the speed of the water around it; afloat
    without wind it is the floor.

    Mutant: the velocity of the integrator used for a held berg -> red."""
    k = 0.58 * (0.5 + 4.0) / 1000.0 ** 0.2
    water = dict(u_ref=0.12, v_ref=-0.16, u_start=0.12, v_start=-0.16)

    def basal(**changes):
        out = step(**water, **changes, capsize=0.0)
        return (250.0 - out["berg_thickness"]) / k

    assert basal(status0=7.0) == pytest.approx(0.2 ** 0.8, rel=1e-10)
    assert basal(held=1.0) == pytest.approx(0.2 ** 0.8, rel=1e-10)
    assert basal() == pytest.approx(0.01 ** 0.8, rel=1e-10)


def test_counters():
    """Held steps, and the ice samples that the lock needed and did not get."""
    assert step(held=1.0, berg_n_held=4.0)["berg_n_held"] == 5.0
    along = step(slid=1.0, berg_n_slid=4.0)
    assert (along["berg_n_slid"], along["berg_n_held"]) == (5.0, 0.0)

    def no_ice(**changes):
        return step(**{**dict(conc=0.95, thick_ok=0.0), **changes})["berg_n_no_ice"]

    assert no_ice() == 1.0
    assert no_ice(thick_ok=1.0) == 0.0
    assert no_ice(thick_ok=1.0, all_masked=1.0) == 1.0
    assert no_ice(strength_on=0.0) == 0.0
    assert no_ice(strength_on=0.0, all_masked=1.0) == 1.0
    for off in (dict(lock_on=0.0), dict(status0=7.0), dict(conc=0.85), dict(conc_ok=0.0)):
        assert no_ice(all_masked=1.0, **off) == 0.0


def test_locked_steps():
    """The steps in which the ice has at least half of the velocity, by the formula of the drift
    from the ice of the step end.  At 95 % the ramp of the concentration is 1, and that of the
    strength 0.5 at 8500 N/m, that is at a volume of 8500 / (20000 exp(-1)) = 1.155270 m per area
    or a thickness of 1.216073 m.  By the concentration alone the half is at 88 %.

    Mutants: the volume in place of the thickness -> red; the strength not looked at -> red;
    ``lock: false`` counted -> red."""
    def locked(**changes):
        return step(**{**dict(conc=0.95, thick=2.0), **changes}, berg_n_locked=3.0)[
            "berg_n_locked"] - 3.0
    assert locked(thick=1.21608) == 1.0 and locked(thick=1.21607) == 0.0
    assert locked(conc=0.8801, strength_on=0.0) == 1.0
    assert locked(conc=0.8799, strength_on=0.0) == 0.0
    assert locked(conc=0.95, thick=0.0, thick_ok=1.0, strength_on=0.0) == 1.0
    for off in (dict(lock_on=0.0), dict(status0=7.0), dict(conc_ok=0.0), dict(all_masked=1.0),
                dict(thick_ok=0.0)):
        assert locked(**off) == 0.0, off


def test_water_depth():
    """The number the grounding test compares the draft with, also with ``grounding: false``; 0
    where the mesh has no bed or no number is known.

    Mutant: the elevation left out -> red."""
    assert step(depth_nn=205.0, eta_nn=-0.5)["berg_water_depth"] == 204.5
    assert step(depth_nn=205.0, eta_nn=1.5, grounding=0.0)["berg_water_depth"] == 206.5
    assert step(depth_nn=math.nan)["berg_water_depth"] == 0.0
    assert step(depth_nn=0.0, eta_nn=0.4)["berg_water_depth"] == 0.0


def test_book():
    """The transitions once the status of the step is settled; a berg that runs aground in the
    step of its release counts.

    Mutant: the grounding counted only from the status 6 -> red for the release."""
    book = berg.iceberg_book
    assert book(6.0, 7.0, 10.0, 2.0, 3.0) == (3.0, 3.0)
    assert book(4.0, 7.0, 10.0, 2.0, 3.0) == (3.0, 3.0)
    assert book(7.0, 6.0, 12.0, 2.0, 3.0) == (2.0, 4.0)
    for same in ((6.0, 6.0, 12.0), (7.0, 7.0, 10.0), (7.0, 8.0, 6.0), (6.0, 7.0, 0.0)):
        assert book(*same, 2.0, 3.0) == (2.0, 3.0)


# ---------------------------------------------------------------------------
# compiled code
# ---------------------------------------------------------------------------

def _samples():
    """One representative call of every kernel."""
    values = tuple(float(BASE[p]) for p in inspect.signature(berg.iceberg_step).parameters)
    return {
        "iceberg_init_status": (), "iceberg_init_longer": (300.0, 500.0),
        "iceberg_init_shorter": (300.0, 500.0), "iceberg_init_value": (250.0,),
        "iceberg_init_draft": (250.0, RATIO), "iceberg_init_volume": (1000.0, 800.0, 250.0),
        "iceberg_init_quanta": (2.0e8, 1.0, 850.0, 1000.0), "iceberg_init_mass": (1.7e8, 1000.0),
        "iceberg_drift": (6.0, 1.0, -65.0, 0.1, 0.2, 1.0, 1.0, 10.0, 3.0, 1.0, 1.0, 2000.0, 1500.0,
                          GAMMA, C_WATER),
        "iceberg_lock": (0.87, 1.0, 1.0), "iceberg_lock_strong": (0.95, 1.0, 1.0, 1.0 / 0.95, 1.0),
        "iceberg_step": values, "iceberg_step_2d": values[:3] + values[4:],
        "iceberg_book": (6.0, 7.0, 10.0, 0.0, 0.0)}


def test_every_kernel_has_a_sample():
    assert set(_samples()) == {fn.__name__ for fn in berg.KERNEL_FUNCTIONS}


@pytest.mark.parametrize("name", sorted(_samples()))
def test_compiled(name):
    """Compiled code gives the bits of the Python body."""
    from numba import njit
    from kelp.backends.numba.ops_numba import register_physics_modules
    register_physics_modules(("kelp.modules.iceberg",))
    args = _samples()[name]
    scope = {"berg": berg}
    exec(f"def run({', '.join(f'x{i}' for i in range(len(args)))}):\n"
         f"    return berg.{name}({', '.join(f'x{i}' for i in range(len(args)))})\n", scope)
    expected, got = getattr(berg, name)(*args), njit(scope["run"])(*args)
    assert bits(*np.atleast_1d(got)) == bits(*np.atleast_1d(expected))
