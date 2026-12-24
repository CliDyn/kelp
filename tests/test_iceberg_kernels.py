"""The kernels of the iceberg module: wind drift, sea-ice lock, melt, capsize and grounding.

The expected numbers are those of the published formulas (Wagner et al. 2017a, 2017b; Rackow et al.
2017; Merino et al. 2016; England et al. 2020; Jenkins et al. 2010) and of the NEMO and FESOM2
iceberg code, worked out apart from the kernels.

Each test names the mutants of the source that turn it red.
"""
from __future__ import annotations

import inspect
import itertools
import math
from decimal import Decimal, localcontext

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
    s_top_ok=1.0, s_keel=0.0, s_keel_ok=1.0, s_mean=0.0, s_mean_ok=1.0, u10=9.0, v10=0.0,
    u10_ok=1.0, v10_ok=1.0, conc=0.5, conc_ok=1.0,
    thick=0.5, thick_ok=1.0, all_masked=0.0, berg_length=1000.0, berg_width=800.0,
    berg_thickness=250.0,
    berg_draft=RATIO * 250.0, berg_v0=2.0e8, berg_q0=170_000_000.0, berg_melt_basal=0.0,
    berg_melt_side=0.0, berg_melt_erosion=0.0, berg_calved=0.0, berg_n_capsized=0.0,
    berg_n_held=0.0, berg_n_slid=0.0, berg_n_locked=0.0,
    berg_n_no_wind=0.0, berg_n_no_water=0.0, berg_n_no_ice=0.0, berg_n_no_bed=0.0, ratio=RATIO,
    q=1000.0, eps_c=EPS_C, slip_floor=0.01, slip_background=0.0, cb=0.58, b1=7.62e-3, b2=1.29e-3,
    t_offset=0.0, decay=1.0, basal_keel=1.0, gate=1.0, three_eq=0.0, heat_transfer=1.1e-3,
    salt_transfer=3.1e-5, ice_temperature=-15.0, side_kind=0.0, england=0.0, basal_factor=1.0,
    side_factor=1.0, erosion_factor=1.0, capsize=1.0, grounding=1.0, lock_on=1.0, strength_on=1.0,
    lock_max_length_m=berg.NO_LIMIT)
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

    def weak(conc, conc_ok=1.0, uv_ok=1.0):
        return berg.iceberg_lock(conc, conc_ok, uv_ok, 1000.0, berg.NO_LIMIT)

    for conc, alpha in ramp.items():
        assert weak(conc) == pytest.approx(alpha, abs=1e-12)
    assert weak(0.86) == 0.0 and weak(0.90) == 1.0

    def strong(conc, volume, conc_ok=1.0, uv_ok=1.0, thick_ok=1.0):
        return berg.iceberg_lock_strong(conc, conc_ok, uv_ok, volume / conc, thick_ok, 1000.0,
                                        berg.NO_LIMIT)

    assert strong(0.95, 1.0) == pytest.approx(0.11919627447628015, rel=1e-12)
    assert strong(0.90, 3.6945281) == pytest.approx(1.0, abs=1e-7)
    assert strong(1.005, 0.5) == 1.0
    assert strong(1.005, 0.46) == pytest.approx(0.7333333333333333, rel=1e-12)
    assert strong(0.88, 10.0) == pytest.approx(0.5, abs=1e-12)
    for missing in ("conc_ok", "uv_ok", "thick_ok"):
        assert bits(strong(1.0, 3.0, **{missing: 0.0})) == bits(0.0)
    assert bits(weak(1.0, conc_ok=0.0)) == bits(0.0)
    assert bits(weak(1.0, uv_ok=0.0)) == bits(0.0)


#: a length and the numbers next to it
LIMIT = 80000.0
BELOW, ABOVE = math.nextafter(LIMIT, 0.0), math.nextafter(LIMIT, math.inf)


def test_lock_of_long_bergs():
    """A berg longer than the limit has no share of the ice velocity, one of exactly the limit
    has that of a berg without a limit, bit for bit, in both forms of the lock, also on the ramp.

    Mutants: ``<`` for ``<=`` -> red; the length not looked at in one form -> red; a ramp around
    the limit in place of the threshold -> red."""
    for conc in (0.87, 0.95, 1.0):
        for lock, ice in ((berg.iceberg_lock, (conc, 1.0, 1.0)),
                          (berg.iceberg_lock_strong, (conc, 1.0, 1.0, 1.25, 1.0))):
            free = lock(*ice, 1000.0, berg.NO_LIMIT)
            assert free > 0.0 or conc == 0.87
            for length in (1.0, BELOW, LIMIT):
                assert bits(lock(*ice, length, LIMIT)) == bits(free)
            for length in (ABOVE, 500000.0):
                assert bits(lock(*ice, length, LIMIT)) == bits(0.0)
                assert bits(lock(*ice, length, berg.NO_LIMIT)) == bits(free)


def test_step_of_long_bergs():
    """The step of a berg longer than the limit is that with ``lock: false`` bit for bit, melt and
    counters included; at the limit it is that without a limit.  A berg that the melt of the step
    takes below the limit was not carried in this step.

    Mutants: the limit left out of the count of missing ice samples, or of the locked steps ->
    red; the length after the melt taken for the count -> red."""
    long = dict(berg_width=50000.0, berg_v0=1e12, berg_q0=8.5e11)
    for strength in (1.0, 0.0):
        for ice, locked, no_ice in ((dict(conc=0.95, thick=2.0), 1.0, 0.0),
                                    (dict(conc=0.95, all_masked=1.0), 0.0, 1.0)):
            def one(length, **changes):
                return step(**long, **ice, strength_on=strength, berg_length=length, **changes)
            for length in (BELOW, LIMIT):
                got = one(length, lock_max_length_m=LIMIT)
                assert (got["berg_n_locked"], got["berg_n_no_ice"]) == (locked, no_ice)
                assert bits(*got.values()) == bits(*one(length).values())
            got = one(ABOVE, lock_max_length_m=LIMIT)
            assert got["berg_length"] < LIMIT and got["berg_melt_basal"] > 0
            assert (got["berg_n_locked"], got["berg_n_no_ice"]) == (0.0, 0.0)
            assert bits(*got.values()) == bits(*one(ABOVE, lock_on=0.0).values())
    assert step(conc=0.95, thick_ok=0.0, berg_length=500.0, lock_max_length_m=499.0)[
        "berg_n_no_ice"] == 0.0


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


# ---------------------------------------------------------------------------
# the three equations at the base (Jenkins et al. 2010)
# ---------------------------------------------------------------------------

#: the freezing point ``L1 S + L2 + L3 p``, the two transfer coefficients, the heat capacities of
#: water and ice, the latent heat and the temperature of the ice
L1, L2, L3 = "-0.0573", "0.0832", "-7.53e-4"
GAMMA_HEAT, GAMMA_SALT, C_SEA, C_ICE, LATENT, T_INSIDE = "1.1e-3", "3.1e-5", "3974", "2009", \
    "3.34e5", "-15"


def by_bisection(speed, temp, salt, draft, heat=GAMMA_HEAT, salty=GAMMA_SALT, ice=T_INSIDE):
    """The melt in m of water per second: the salinity at the base for which the salt balance and
    the heat balance ask for the same melt, by bisection with 40 digits; 0 where the water freezes
    on."""
    with localcontext() as ctx:
        ctx.prec = 40
        l1, l2, l3, g_t, g_s, c_w, c_i, latent, inside = map(Decimal, (
            L1, L2, L3, heat, salty, C_SEA, C_ICE, LATENT, ice))
        u, t, s, p = map(Decimal, (speed, temp, salt, draft))

        def melt(s_b):
            return g_s * u * (s - s_b) / s_b

        def surplus(s_b):
            t_b = l1 * s_b + l2 + l3 * p
            return c_w * g_t * u * (t - t_b) - melt(s_b) * (latent + c_i * (t_b - inside))
        if surplus(s) <= 0:
            return 0.0
        low, high = s / 10 ** 6, s
        assert surplus(low) < 0
        for _ in range(120):
            middle = (low + high) / 2
            low, high = (middle, high) if surplus(middle) < 0 else (low, middle)
        return float(melt((low + high) / 2))


def three(speed, temp, salt, draft, **changes):
    """The basal melt of the three equations, m/day, for the water at the keel."""
    return melt_rates(three_eq=1.0, gate=0.0, slip_floor=0.0, u_start=speed, t_keel=temp,
                      s_keel=salt, berg_draft=draft, **changes)[0]


def test_three_equations_against_bisection():
    """The rate against the solution of the three equations by bisection over the ocean's range,
    from water that freezes on to 5 degC.  A cubic metre of water weighs 1/RATIO of one of the
    berg.

    Mutants: the pressure at half the draft -> red; the density ratio left out -> red; the sign of
    the term of the salt in ``b`` turned -> red."""
    seen = []
    for speed, temp, salt, draft in itertools.product(
            (0.0, 0.01, 0.13, 0.5), (-2.0, -1.8, -1.0, 0.0, 0.7, 2.0, 3.5, 5.0),
            (30.0, 32.7, 34.5, 35.0), (20.0, 100.0, 207.3, 400.0)):
        want = by_bisection(speed, temp, salt, draft) * DAY / RATIO
        got = three(speed, temp, salt, draft)
        assert got == pytest.approx(want, rel=1e-10, abs=0.0), (speed, temp, salt, draft)
        seen.append(want)
    assert min(x for x in seen if x) < 1e-3 and max(seen) > 3.0 and seen.count(0.0) > 128


@pytest.mark.parametrize("numbers", [
    ("6e-4", GAMMA_SALT, T_INSIDE), (GAMMA_HEAT, "9e-5", T_INSIDE), (GAMMA_HEAT, GAMMA_SALT, "-2"),
    ("0.0118", "4.2e-4", "-60"), ("1e-5", "0.1", "0"), ("0.1", "1e-6", "-30")])
def test_other_transfers_and_another_ice(numbers):
    """The rate against the bisection with other transfers of heat and salt and another ice
    temperature, as configured, up to the ends of their ranges.

    Mutants: ``ice_temperature`` fixed at -15 -> red; the two transfers exchanged -> red."""
    heat, salty, ice = map(float, numbers)
    for speed, temp, salt, draft in itertools.product((0.02, 0.4), (-1.5, 0.3, 5.0), (30.0, 34.8),
                                                      (20.0, 400.0)):
        want = by_bisection(speed, temp, salt, draft, *numbers) * DAY / RATIO
        assert want > 0.0
        assert three(speed, temp, salt, draft, heat_transfer=heat, salt_transfer=salty,
                     ice_temperature=ice) == pytest.approx(want, rel=1e-10, abs=0.0)


@pytest.mark.parametrize("law", [dict(), dict(three_eq=1.0, gate=0.0, s_keel=34.5, england=1.0)],
                         ids=["weeks_campbell1973", "three_equation"])
@pytest.mark.parametrize("term", ["basal", "side", "erosion"])
def test_factors(law, term):
    """Each factor multiplies its own rate and leaves the bits of the other two; 0 takes the term
    out of the sizes and the quanta.

    Mutants: a factor on the wrong term -> red; the factor of the base in one law only -> red; the
    side factor left out for the rate that comes as a mean over the draft -> red."""
    i = ("basal", "side", "erosion").index(term)
    for kind in (0.0, 1.0, 2.0):
        water = {**law, "side_kind": kind, "t_mean": 0.6, "s_mean": 34.5}
        plain = melt_rates(**water)
        for factor in (0.0, 0.25, 2.0, 100.0):
            got = melt_rates(**water, **{f"{term}_factor": factor})
            assert plain[i] > 0.0 and got[i] == factor * plain[i]
            assert [got[k] for k in range(3) if k != i] == [plain[k] for k in range(3) if k != i]
    off = step(**law, **{f"{term}_factor": 0.0})
    names = ("berg_melt_basal", "berg_melt_side", "berg_melt_erosion")
    assert [off[name] == 0.0 for name in names] == [k == i for k in range(3)]


def test_three_equations_close_the_balances():
    """From the melt and the heat balance follows the temperature at the base, from its freezing
    point the salinity there, and with that the salt balance closes.

    Mutant: the heat that warms the ice left out -> red."""
    l1, l2, l3, g_t, g_s, c_w, c_i, latent, inside = map(float, (
        L1, L2, L3, GAMMA_HEAT, GAMMA_SALT, C_SEA, C_ICE, LATENT, T_INSIDE))
    for speed, temp, salt, draft in itertools.product((0.02, 0.4), (-1.0, 1.0, 5.0), (30.0, 35.0),
                                                      (20.0, 400.0)):
        w = three(speed, temp, salt, draft) * RATIO / DAY
        assert w > 0.0
        # c_w g_t U (T - T_b) = w (L + c_i (T_b - T_i)) solved for T_b
        t_b = ((c_w * g_t * speed * temp - w * (latent - c_i * inside))
               / (c_w * g_t * speed + w * c_i))
        s_b = (t_b - l2 - l3 * draft) / l1
        assert 0.0 < s_b < salt and l1 * salt + l2 + l3 * draft < t_b < temp
        assert g_s * speed * (salt - s_b) == pytest.approx(w * s_b, rel=1e-11)


def test_three_equations_limits():
    """More melt in warmer and in faster water; none at the freezing point of the water at the keel
    and below it, without motion and without salt, always finite.

    Mutants: no lower limit of the drive -> red (a negative melt); a melt in fresh water -> red."""
    temps = [three(0.1, t, 34.5, 200.0) for t in np.linspace(-2.2, 5.0, 145)]
    assert temps[0] == 0.0 and all(b > a or a == b == 0.0 for a, b in zip(temps, temps[1:]))
    speeds = [three(u, 0.5, 34.5, 200.0) for u in np.linspace(0.0, 0.5, 51)]
    assert speeds[0] == 0.0 and all(b > a for a, b in zip(speeds, speeds[1:]))
    assert speeds[50] == pytest.approx(50.0 * speeds[1], rel=1e-13)
    freezes = -0.0573 * 34.5 + 0.0832 - 7.53e-4 * 200.0
    assert three(0.1, freezes - 1e-9, 34.5, 200.0) == 0.0
    assert 0.0 < three(0.1, freezes + 1e-9, 34.5, 200.0) < 1e-8
    for temp in (-300.0, -50.0, -3.0, 40.0):
        for salt in (0.0, 1e-300, 34.5):
            for speed in (0.0, 0.3):
                got = three(speed, temp, salt, 200.0)
                assert math.isfinite(got) and got >= 0.0
                assert got == 0.0 or (speed and salt and temp > 0.0)


def test_three_equations_take_the_water_of_the_level():
    """At the keel its temperature and its salinity, at the surface those of the top layer; the
    pressure is that at the keel in both; kelvin as degC.

    Mutants: the salinity of the top layer in both -> red; the offset not taken off -> red."""
    keel = three(0.1, 0.5, 34.5, 200.0, t_top=3.0, s_top=31.0)
    assert keel == pytest.approx(by_bisection(0.1, 0.5, 34.5, 200.0) * DAY / RATIO, rel=1e-10)
    top = three(0.1, 0.5, 34.5, 200.0, t_top=3.0, s_top=31.0, basal_keel=0.0)
    assert top == pytest.approx(by_bisection(0.1, 3.0, 31.0, 200.0) * DAY / RATIO, rel=1e-10)
    assert three(0.1, 273.65, 34.5, 200.0, t_offset=273.15) == pytest.approx(keel, rel=1e-12)


@pytest.mark.parametrize("law", [dict(), dict(three_eq=1.0, gate=0.0, s_keel=34.5)],
                         ids=["weeks_campbell1973", "three_equation"])
def test_slip_background(law):
    """0.03 m/s past the base and a background of 0.04 m/s melt it as 0.05 m/s do, afloat and
    aground, and the floor comes after the sum; the sides and the waves do not feel it.

    Mutants: the background added to the slip -> red; the floor taken before the sum -> red; the
    background in the law of Weeks and Campbell only -> red."""
    def lost(**changes):
        out = step(**law, capsize=0.0, grounding=0.0, **changes)
        return 250.0 - out["berg_thickness"], (out["berg_length"], out["berg_width"])
    still, sides = lost(u_start=0.03)
    five, _ = lost(u_start=0.05)
    both, same = lost(u_start=0.03, slip_background=0.04)
    assert both == pytest.approx(five, rel=1e-11) and both > 1.3 * still
    assert same == sides
    aground = dict(status0=7.0, u_start=9.0, u_ref=0.03)
    assert lost(**aground, slip_background=0.04)[0] == both
    assert lost(u_start=0.03, slip_background=0.04, slip_floor=0.1)[0] == lost(u_start=0.1)[0]
    assert lost(u_start=0.0, slip_background=0.04, slip_floor=0.0)[0] == lost(u_start=0.04)[0]


def test_three_equations_book_every_quantum():
    """The melt of a day in quanta: that of the base from the loss of the thickness, and the four
    parts add up to the released mass over 200 steps.

    Mutant: the side melt taken for the base -> red."""
    law = dict(three_eq=1.0, gate=0.0, slip_background=0.05, s_keel=34.6)
    out = step(**law)
    lost = by_bisection(math.hypot(0.1, 0.05), 0.5, 34.6, RATIO * 250.0) * DAY / RATIO
    assert 250.0 - out["berg_thickness"] == pytest.approx(lost, rel=1e-10)
    assert out["berg_melt_basal"] == round(170_000_000.0 * lost / 250.0)
    rng = np.random.default_rng(12)
    state = new_berg(900.0, 700.0, 210.0)
    for _ in range(200):
        out = step(**state, **{**law, "s_keel": rng.uniform(30.0, 35.0)}, t_top=0.0,
                   t_keel=rng.uniform(-2.5, 3.0), s_keel_ok=float(rng.random() > 0.1))
        state = after(state, out)
        assert state["berg_q0"] == out["berg_mass"] / 1000.0 + melted(out)
    assert out["berg_melt_basal"] > 0.0 and out["berg_n_no_water"] > 0.0


@pytest.mark.parametrize("flag", ["u_ref_ok", "v_ref_ok", "u_top_ok", "v_top_ok", "t_top_ok",
                                  "t_keel_ok", "side_ok", "t_mean_ok", "s_top_ok", "s_keel_ok",
                                  "s_mean_ok"])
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
# breakup (England et al. 2020)
# ---------------------------------------------------------------------------

#: a berg of 3000 x 2000 x 250 m in open water that has lost nothing yet, at 4 pieces per step
BIG = dict(
    status0=6.0, status=6.0, reason=12.0, conc=0.0, conc_ok=1.0, seed=7, real_id=0, pid=0, g=0,
    module_id=41, berg_length=3000.0, berg_width=2000.0, berg_thickness=250.0, berg_v0=1.5e9,
    berg_q0=1_275_000_000.0, berg_melt_basal=0.0, berg_melt_side=0.0, berg_melt_erosion=0.0,
    berg_calved=0.0, berg_n_grounded=0.0, berg_n_refloated=0.0, q=1000.0,
    frag=berg.fragment_factor(1e8, RHO_WATER), lam=4.0)
BOOKED = ("berg_n_grounded", "berg_n_refloated", "berg_length", "berg_width", "berg_mass",
          "berg_calved")


def book(**changes):
    """The outputs of the breakup of :data:`BIG` with ``changes``, by name."""
    unknown = set(changes) - set(BIG)
    assert not unknown, unknown
    return dict(zip(BOOKED, berg.iceberg_book_england(**{**BIG, **changes}), strict=True))


def test_fragment_length():
    """The length of a piece for the two stiffnesses in use, for a number and an array.

    Mutant: Poisson's ratio left out of the stiffness -> red."""
    np.testing.assert_allclose(
        berg.fragment_length(np.array([200.0, 250.0, 400.0]), 1e8, RHO_WATER),
        (324.5066, 383.6242, 545.7528), rtol=1e-6)
    assert berg.fragment_length(200.0, 1e7, RHO_WATER) == pytest.approx(182.4835, rel=1e-6)
    assert berg.fragment_length(250.0, 1e7, RHO_WATER) == pytest.approx(215.7277, rel=1e-6)


def _uniform(pid, g):
    from kelp.api import ops
    return ops.rng_uniform01(7, 0, pid, g, ops.comp_code(0, 1, 41))


def test_poisson_draws():
    """The draw of a particle and a step, and the number of pieces that belongs to it; the count
    changes exactly at the sums of the probabilities.

    Mutants: the count starts at P(k <= 1) -> red; ``>`` for ``>=`` -> red."""
    for key, u, at_4, at_1 in (((0, 0), 0.2477251513, 3, 0), ((1, 0), 0.2586863977, 3, 0),
                               ((0, 1), 0.9676493101, 8, 3), ((5, 0), 0.0089423022, 0, 0),
                               ((0, 2), 0.8010632286, 6, 2)):
        assert _uniform(*key) == pytest.approx(u, abs=5e-11)
        assert (berg._poisson(_uniform(*key), 4.0), berg._poisson(_uniform(*key), 1.0)) == (
            at_4, at_1)
    none = math.exp(-1.0)
    assert (berg._poisson(math.nextafter(none, 0.0), 1.0), berg._poisson(none, 1.0)) == (0.0, 1.0)


def test_poisson_ends_at_32():
    """All 32 probabilities are summed, at the largest mean a run may have.

    Mutant: 14 passes in place of 32 -> red."""
    total = 0.0
    for j in range(32):
        total += math.exp(-berg.LAM_MAX) * berg.LAM_MAX ** j / math.factorial(j)
    assert (berg._poisson(total - 1e-14, 8.0), berg._poisson(total + 1e-14, 8.0)) == (31.0, 32.0)


def test_length_stays_above_three_pieces():
    """A loss that would bring the length to exactly ``3 l`` is not taken.

    Mutant: ``floor(x)`` in place of ``ceil(x) - 1`` -> red."""
    assert berg._length_events(400.0, 300.0, 100.0) == 0.0
    assert berg._length_events(math.nextafter(400.0, math.inf), 300.0, 100.0) == 1.0


@pytest.mark.parametrize("lam, mean", [(1.0, 1.00363), (4.0, 4.0065)])
def test_poisson_frequencies(lam, mean):
    """100 000 draws against the probabilities ``lam^k e^-lam / k!`` (Eq. 4 of the article): every
    number of pieces that is expected more than 5 times lies within 4 standard errors.

    Mutant: ``lam`` 1.05 times larger in the draw -> red."""
    k = np.array([berg._poisson(_uniform(pid, g), lam) for pid in range(1000) for g in range(100)])
    assert k.mean() == pytest.approx(mean, rel=1e-5)
    for n in range(33):
        p = lam ** n * math.exp(-lam) / math.factorial(n)
        if p * k.size > 5.0:
            error = math.sqrt(p * (1.0 - p) / k.size)
            assert abs(np.count_nonzero(k == n) / k.size - p) < 4.0 * error, n


def test_breakup_by_hand():
    """Three pieces leave a berg shorter.  The next draw is eight, of which the length allows five;
    the berg is then longer the other way round, and the longer side is again the length.  Eight at
    once take as much as three and five.

    Mutant: the sides not put in order -> red."""
    three = book()
    assert three["berg_length"] == pytest.approx(2337.7460922517, rel=1e-12)
    assert (three["berg_width"], three["berg_mass"], three["berg_calved"]) == (
        2000.0, 993_542_089_000.0, 281_457_911.0)
    for before, allowed in ((three, 5.0), (BIG, 8.0)):
        length = before["berg_length"]
        assert berg._length_events(length, 2000.0, 383.6242107260273) == allowed
        out = book(g=1, berg_length=length, berg_calved=before["berg_calved"])
        assert out["berg_length"] == 2000.0
        assert out["berg_width"] == pytest.approx(1233.9895793380, rel=1e-12)
        assert (out["berg_mass"], out["berg_calved"]) == (524_445_571_000.0, 750_554_429.0)
    # what melted and broke off before stays booked; 1 060 000 000 quanta are left before this step
    later = book(berg_length=2500.0, berg_v0=1.6e9, berg_q0=1_360_000_000.0, berg_melt_basal=1e8,
                 berg_melt_side=1e7, berg_melt_erosion=9e7, berg_calved=1e8)
    assert (later["berg_length"], later["berg_width"]) == (
        2000.0, pytest.approx(1837.7460922517, rel=1e-12))
    assert (later["berg_mass"], later["berg_calved"]) == (781_042_089_000.0, 378_957_911.0)


def test_no_breakup():
    """The limits of the article (a length of ``3 l``, an ice concentration of 0.5) and the bergs
    that do not drift: sizes, mass and calved mass stay as they are.

    Mutants, one per limit: ``status0 != 7`` left out -> red (aground at the start); ``status == 6``
    left out -> red (aground at the end, melted); ``<`` for ``<=`` at the concentration -> red;
    ``conc_ok`` not read -> red; the concentration not read -> red; the length kept above ``l`` in
    place of ``3 l`` -> red (1150 m); one piece more than the length allows -> red (1200 x 600 m).
    """
    def same(**changes):
        given = {**BIG, **changes}
        out = book(**changes)
        assert all(math.isfinite(x) for x in out.values())
        left = given["berg_q0"] - given["berg_calved"]
        return bits(*(out[k] for k in BOOKED[2:])) == bits(
            given["berg_length"], given["berg_width"], left * 1000.0, given["berg_calved"])
    assert not same()
    assert same(status0=7.0) and same(status=7.0, reason=10.0) and same(status=8.0, reason=6.0)
    assert same(conc=0.5000001) and not same(conc=0.5)
    assert not same(conc=1.0, conc_ok=0.0)
    assert not same(status0=4.0)                                # the step of the release
    assert 3.0 * berg.fragment_length(250.0, 1e8, RHO_WATER) == pytest.approx(1150.87, abs=0.01)
    volume = dict(berg_calved=3e8)
    for g in (0, 1):
        assert same(g=g, berg_length=1150.0, berg_width=1100.0, **volume)
        assert same(g=g, berg_length=1200.0, berg_width=600.0, **volume)
    assert same(berg_width=0.0) and same(berg_thickness=0.0) and same(berg_v0=0.0, berg_q0=0.0)
    assert (book(status0=7.0)["berg_n_refloated"], book(status=7.0, reason=10.0)[
        "berg_n_grounded"]) == (1.0, 1.0)


@pytest.mark.parametrize("breakup", ["england2020", "huth2022"])
def test_identity_with_breakup(breakup):
    """A berg of 9000 x 4000 x 300 m under random water, wind and ice until it has melted, the step
    and the breakup in turn: after each step the released mass is exactly the present mass plus the
    three melts plus the mass broken off, and the present mass is that of the volume, off by the
    rounding only.

    Mutants: the mass broken off missing in the mass at the step start -> red (it is taken off
    twice); the mass after a breakup from the mass before it and the ratio of the areas -> red."""
    rng = np.random.default_rng(20261225)
    state = {**new_berg(9000.0, 4000.0, 300.0), "berg_calved": 0.0, "status0": 6.0}
    foot = dict.fromkeys(FOOT, 0.0)
    q0, grounded, refloated, broke = state["berg_q0"], 0.0, 0.0, 0
    for g in range(2000):
        conc = rng.uniform(0.0, 1.0)
        out = step(**state, dt=DAY, t_top=rng.uniform(-1.8, 3.0), t_keel=rng.uniform(-1.8, 2.0),
                   side_rate=rng.uniform(0.0, 0.02), u_start=rng.uniform(-0.3, 0.3),
                   u10=rng.uniform(-9.0, 9.0), conc=conc, depth_nn=rng.uniform(100.0, 1000.0))
        status = out["status"] or state["status0"]
        calved = state["berg_calved"]
        given = dict(status0=state["status0"], status=status, reason=out["reason"],
                     **{k: out[k] for k in BOOKED[2:4] + ("berg_thickness",) + WRITES[6:9]},
                     berg_v0=state["berg_v0"], berg_q0=q0, berg_calved=calved,
                     berg_n_grounded=grounded, berg_n_refloated=refloated)
        if breakup == "england2020":
            broken = book(**given, conc=conc, g=g)
        else:
            broken = huth(**given, **foot)
            foot = {k: broken.pop(k) for k in FOOT}
            assert foot["berg_foot"] >= 0.0
        grounded, refloated = broken.pop("berg_n_grounded"), broken.pop("berg_n_refloated")
        broke += broken["berg_calved"] > calved
        out.update(broken)
        mass = out["berg_mass"] / 1000.0
        assert q0 == mass + melted(out) + out["berg_calved"]
        volume = out["berg_length"] * out["berg_width"] * out["berg_thickness"]
        assert abs(mass - q0 * volume / state["berg_v0"]) <= 0.51
        assert out["berg_length"] >= out["berg_width"]
        if status == 8.0:
            break
        state = {**after(state, out), "berg_calved": out["berg_calved"], "status0": status}
    assert status == 8.0 and mass == 0.0
    assert broke >= 10 and out["berg_n_capsized"] >= 1.0 and grounded and refloated


# ---------------------------------------------------------------------------
# breakup (Huth et al. 2022)
# ---------------------------------------------------------------------------

FOOT = ("berg_foot", "berg_foot_erosion", "berg_foot_side")
#: the berg of :data:`BIG` at the moduli that the article recommends: ``l`` = 215.7277 m, ``l_f`` =
#: 82.62655 m, so that a piece takes 53 474.517 m2 of foot; no foot yet
HUTH = dict(
    status0=6.0, status=6.0, reason=12.0, berg_length=3000.0, berg_width=2000.0,
    berg_thickness=250.0, berg_scale=1.0, berg_v0=1.5e9, berg_q0=1_275_000_000.0,
    berg_melt_basal=0.0, berg_melt_side=0.0, berg_melt_erosion=0.0, berg_calved=0.0, berg_foot=0.0,
    berg_foot_erosion=0.0, berg_foot_side=0.0, berg_n_grounded=0.0, berg_n_refloated=0.0,
    ratio=RATIO, rho=RHO_BERG, q=1000.0, frag=berg.fragment_factor(1e7, RHO_WATER),
    foot=berg.foot_factor(1e7, 2.5e5, RHO_BERG, RHO_WATER))
PIECE = 53474.517               # m2, the foot of a piece


def huth(**changes):
    """The outputs of the breakup of :data:`HUTH` with ``changes``, by name."""
    unknown = set(changes) - set(HUTH)
    assert not unknown, unknown
    return dict(zip(BOOKED + FOOT, berg.iceberg_book_huth(**{**HUTH, **changes}), strict=True))


def test_foot_length():
    """The foot that breaks ice of 250 m: 33 to 93 m over the range of the article's Table 1.

    Mutant: the two densities exchanged -> red."""
    for modulus, stress, length in ((1e7, 2.5e5, 82.62655), (1e8, 5e5, 92.92865),
                                    (1e7, 1e5, 33.05062)):
        factor = berg.foot_factor(modulus, stress, RHO_BERG, RHO_WATER)
        assert factor * 250.0 ** 0.25 == pytest.approx(length, rel=1e-6)


def test_foot_by_hand():
    """What was eroded lengthens the foot by its volume over the freeboard, the melt at the sides
    shortens it by its volume over the draft; two pieces leave from both sides (Eq. 16).

    Mutants: the freeboard and the draft exchanged -> red; the bergs per particle left out -> red;
    the pieces left in the foot -> red."""
    lost = dict(berg_melt_erosion=6e6, berg_melt_side=1e6)
    out = huth(**lost)
    assert out["berg_length"] == pytest.approx(2943.5157530, rel=1e-10)
    assert out["berg_width"] == pytest.approx(1943.5157530, rel=1e-10)
    assert (out["berg_mass"], out["berg_calved"]) == (1_215_663_462_000.0, 52_336_538.0)
    assert out["berg_foot"] == pytest.approx(52754.3762, rel=1e-8)
    assert out["berg_foot"] + 2.0 * PIECE == pytest.approx(159703.4108, rel=1e-8)
    assert (out["berg_foot_erosion"], out["berg_foot_side"]) == (6e6, 1e6)
    # what the foot has taken account of does not count again
    again = huth(**lost, berg_foot_erosion=6e6, berg_foot_side=1e6, berg_foot=1234.5)
    assert (again["berg_foot"], again["berg_calved"]) == (1234.5, 0.0)

    def unbroken(foot, **changes):
        got = huth(**changes)
        assert (got["berg_length"], got["berg_width"], got["berg_calved"]) == (3000.0, 2000.0, 0.0)
        assert got["berg_foot"] == (pytest.approx(foot, rel=1e-8) if foot else 0.0)
    unbroken(27563.0252, berg_melt_erosion=1e6)
    unbroken(0.0, berg_melt_erosion=1e6, berg_melt_side=8e6)
    unbroken(159703.4108 / 4.0, **lost, berg_scale=4.0)


def test_foot_of_a_narrow_berg():
    """A berg narrower than ``3 l`` = 647 m: only the foot along the short sides counts, 600 of
    3600 m, and a piece shortens the length alone.

    Mutant: the share of the long sides -> red."""
    narrow = dict(berg_width=600.0, berg_v0=4.5e8, berg_q0=382_500_000.0)
    out = huth(**narrow, berg_melt_erosion=6e6, berg_melt_side=1e6)
    assert out["berg_foot"] == pytest.approx(26617.2351, rel=1e-8)
    assert (out["berg_length"], out["berg_width"], out["berg_calved"]) == (3000.0, 600.0, 0.0)
    out = huth(**narrow, berg_foot=1.5 * PIECE)
    assert out["berg_width"] == 600.0
    assert out["berg_length"] == pytest.approx(3000.0 - 3.0 * 215.7277 ** 2 / 600.0, rel=1e-7)
    assert out["berg_foot"] == pytest.approx(0.5 * PIECE, rel=1e-6)


def test_many_losses_at_once():
    """A foot for thousands of pieces takes as many as the sides allow, and the sides are those
    after as many single ones by Eq. 16.  A wide berg ends at the first width up to ``3 l``, a
    narrow one stays longer than ``3 l``.

    Mutant: one piece less from both sides -> red."""
    l = berg.fragment_length(250.0, 1e7, RHO_WATER)

    def one(a, b):
        d = ((a + b) - math.sqrt((a + b) ** 2 - 12.0 * l * l)) / 2.0
        return a - d, b - d

    def losses(out):
        return round((1e9 - out["berg_foot"]) / PIECE)
    out = huth(berg_foot=1e9)
    sides, n = (3000.0, 2000.0), 0
    while sides[1] > 3.0 * l:
        sides, n = one(*sides), n + 1
    assert (n, losses(out)) == (36, 36)
    np.testing.assert_allclose((out["berg_length"], out["berg_width"]), sides, rtol=1e-12)
    np.testing.assert_allclose(sides, (1606.2758, 606.2758), rtol=1e-7)
    out = huth(berg_foot=1e9, berg_width=650.0)
    assert losses(out) == 1
    np.testing.assert_allclose((out["berg_length"], out["berg_width"]), one(3000.0, 650.0),
                               rtol=1e-12)
    out = huth(berg_foot=1e9, berg_width=600.0)                 # (3000 - 3 l) / (3 l^2 / 600)
    assert losses(out) == 10 and 3.0 * l < out["berg_length"] < 3.0 * l + 3.0 * l * l / 600.0
    out = huth(berg_foot=1e9, berg_length=640.0, berg_width=600.0)
    assert (out["berg_foot"], out["berg_length"], out["berg_width"]) == (1e9, 640.0, 600.0)


def test_foot_rests():
    """A berg aground, one that has melted, and one not longer than ``3 l``: the foot neither grows
    nor breaks, but what was eroded and melted is passed over, so it does not count later.

    Mutants: the two booked masses kept -> red; the status at the start, or at the end, not read ->
    red."""
    lost = dict(berg_melt_erosion=6e6, berg_melt_side=1e6)
    small = dict(berg_length=640.0, berg_width=600.0)
    for change in (dict(status0=7.0, status=7.0, reason=10.0), dict(status0=7.0),
                   dict(status=7.0, reason=10.0), dict(status=8.0, reason=6.0), small):
        out = huth(**lost, **change, berg_foot=2.5 * PIECE)
        assert tuple(out[k] for k in FOOT) == (2.5 * PIECE, 6e6, 1e6)
        assert out["berg_calved"] == 0.0 and out["berg_length"] == {**HUTH, **change}["berg_length"]
    assert huth(**lost, status0=4.0)["berg_calved"] > 0.0       # the step of the release
    # without a size nothing is divided by 0
    for change in (dict(berg_width=0.0), dict(berg_thickness=0.0),
                   dict(berg_v0=0.0, berg_q0=0.0, berg_scale=0.0)):
        assert all(math.isfinite(x) for x in huth(**change, berg_foot=1e6).values())
        assert huth(**change, berg_foot=1e6)["berg_calved"] == 0.0


def test_foot_at_three_pieces():
    """A berg of exactly ``3 l`` is not longer, and one of exactly this width not wider, than that:
    the first rests, the second loses its pieces from the length.  A foot one rounding short of nine
    pieces never becomes negative.

    Mutants: ``>=`` for ``>`` at the length -> red, at the width -> red; no lower limit of the foot
    that stays -> red."""
    three = 3.0 * (berg.fragment_factor(1e7, RHO_WATER) * 250.0 ** 0.75)
    lost = dict(berg_melt_erosion=6e6, berg_foot=2.5 * PIECE)
    assert huth(**lost, berg_length=three, berg_width=600.0)["berg_foot"] == 2.5 * PIECE
    out = huth(**lost, berg_width=three)
    assert out["berg_width"] == three and out["berg_length"] < 3000.0
    under = three * (berg.foot_factor(1e7, 2.5e5, RHO_BERG, RHO_WATER) * 250.0 ** 0.25)
    assert huth(berg_foot=math.nextafter(9.0 * under, 0.0))["berg_foot"] >= 0.0


def test_foot_of_a_berg_that_does_not_break():
    """Where a piece would leave less than one quantum of the berg, the berg stays as it is and its
    foot too.  Mutant: the foot taken off all the same -> red."""
    narrow = dict(berg_width=600.0, berg_foot=1.5 * PIECE)
    assert huth(**narrow)["berg_length"] < 3000.0
    out = huth(**narrow, berg_q0=1.0)
    assert (out["berg_foot"], out["berg_length"], out["berg_calved"]) == (1.5 * PIECE, 3000.0, 0.0)


def test_ice_does_not_stop_huth():
    """In ice of 0.9 the waves erode little, but the foot fills and pieces break off."""
    state = {**new_berg(3000.0, 2000.0, 250.0), "berg_calved": 0.0}
    foot = dict.fromkeys(FOOT, 0.0)
    for day in range(1, 400):
        out = step(**state, conc=0.9, u10=15.0)
        got = huth(**{k: out[k] for k in BOOKED[2:4] + ("berg_thickness",) + WRITES[6:9]}, **foot)
        foot = {k: got[k] for k in FOOT}
        if got["berg_calved"]:
            break
        state = {**after(state, out), "berg_calved": 0.0}
    assert day > 1 and got["berg_calved"] > 1e7


def random_steps(n):
    """The inputs of ``n`` steps with every law and bergs of 9e4, 9e8 and 6e15 quanta."""
    rng = np.random.default_rng(20261224)
    for _ in range(n):
        u, on = rng.uniform, lambda p: float(rng.random() < p)
        length, width = sorted((u(200.0, 3000.0), u(200.0, 900.0)))[::-1]
        state = new_berg(length, width, u(150.0, 400.0))
        q = state["berg_q0"] * 1000.0 / rng.choice((9e4, 9e8, 6e15))
        state["berg_q0"] = berg.iceberg_init_quanta(state["berg_v0"], 1.0, RHO_BERG, q)
        left = u(0.9, 1.0)
        state["berg_thickness"] *= left
        part = [float(round(state["berg_q0"] * (1.0 - left) * u(0.0, 0.5))) for _ in range(2)]
        yield dict(state, q=q, dt=u(3600.0, DAY), status0=6.0 + on(0.3), held=on(0.1), slid=on(0.1),
                   depth_nn=u(150.0, 600.0), eta_nn=u(-1.0, 1.0), u_start=u(-0.3, 0.3),
                   v_start=u(-0.3, 0.3), u_ref=u(-0.3, 0.3), t_top=u(-1.8, 4.0),
                   t_keel=u(-1.8, 3.0), side_rate=u(0.0, 0.03), side_ok=on(0.95),
                   t_mean=u(-1.8, 3.0), s_keel=34.5, s_mean=34.4, u10=u(-20.0, 20.0),
                   v10=u(-20.0, 20.0), conc=u(0.0, 1.0), thick=u(0.0, 3.0), three_eq=on(0.4),
                   side_kind=float(rng.integers(3)), england=on(0.4), berg_melt_basal=part[0],
                   berg_melt_erosion=part[1])


#: the steps of :func:`random_steps` as the kernel gave them before it knew the mass broken off:
#: length, width, thickness, mass and melt of the step; the three melts and the capsizes
BEFORE = (
    ("0x1.0ef8fdc10d66cp+11 0x1.3bf2815bbd949p+9 0x1.09fa3a20a1665p+8 0x1.206b44fdd55f0p+38 "
     "0x1.4ced6db1ab558p+33", 50331253, 450, 9220048, 0),
    ("0x1.62d6584d582b1p+10 0x1.2df52bd4fd8e8p+8 0x1.0978adc92d1f0p+8 0x1.7f4cd5d85c61fp+36 "
     "0x0.0p+0", 171398715096127, 0, 6499011647822, 1),
    ("0x1.47de596e95831p+10 0x1.047b6e34f1b93p+8 0x1.b6c8027aaa97cp+7 0x1.daa3cd053c71dp+35 "
     "0x1.bfb17dc31c71dp+30", 1613, 8, 1189, 1),
    ("0x1.b63ec47004e05p+10 0x1.17766249a92ffp+9 0x1.67b2cfb1f9beep+8 0x1.16fd600cbd0f1p+38 "
     "0x1.3ca24105aae94p+33", 285456109078400, 36831345095, 18026719783644, 0),
    ("0x1.e2df2fa26f938p+9 0x1.6f3daebdfa158p+9 0x1.3b873bb38c8e9p+8 0x1.62592520c821fp+37 "
     "0x1.f0da02e39b8e9p+30", 24792703, 0, 12940425, 0),
    ("0x1.7f1ef8f22fed5p+10 0x1.8a4bb9c88efc0p+9 0x1.e7e4bf9e32944p+7 0x1.d2c20a27bb333p+37 "
     "0x1.b5e0d6b999999p+29", 347, 5, 142, 0),
    ("0x1.03efd7b23f3b3p+10 0x1.7fbad58a88343p+8 0x1.22975e02d9e6ep+7 0x1.6f203dcac4733p+35 "
     "0x1.92e3d52b3c0a6p+30", 40148320, 35543, 27189571, 0),
    ("0x1.33ac45454fbb4p+8 0x1.f946e647130ccp+7 0x1.ac783f8ea255cp+7 0x1.bb55f7a695555p+33 "
     "0x0.0p+0", 1425, 0, 3446, 1),
    ("0x1.197d005d8b32cp+10 0x1.251b8bc9f0abcp+9 0x1.0ad28d1270e57p+8 0x1.16d5be52d3bbcp+37 "
     "0x1.45e44123527d2p+32", 3834, 4, 4544, 0),
    ("0x1.5a42e99576840p+10 0x1.e130e7969db8ep+8 0x1.69ac51642e226p+8 0x1.7da241bdf3b90p+37 "
     "0x1.f5754f57b48c3p+32", 431518493967190, 10577219798, 40695111929167, 0),
    ("0x1.8a2c5d688f9bdp+9 0x1.63ad5c2df9188p+9 0x1.d9558c4331a66p+7 0x1.a4431207d8f6dp+36 "
     "0x1.0318b158774acp+32", 414078223265773, 325053413660, 80017348612477, 0),
    ("0x1.3ac675479d862p+11 0x1.8ceeaf80416f3p+9 0x1.c2e53d6c76f8bp+7 0x1.64c7fd3f638ebp+38 "
     "0x1.2d1514a8866dcp+34", 46525000, 19887, 28736091, 0),
    ("0x1.ab32964e54a5dp+8 0x1.50601250e67fap+8 0x1.4aad89d42fc8bp+8 0x1.2cee5cad7024bp+35 "
     "0x1.12645123c1239p+31", 51685590, 85347, 45247844, 0),
    ("0x1.5d0e352954da0p+11 0x1.b27679c07a701p+7 0x1.c5b052168e6f1p+7 0x1.b3ba265b3dddep+36 "
     "0x1.6c382a8749f4ap+31", 4640, 1, 4353, 0),
    ("0x1.3869a957ed32bp+11 0x1.74ed45c942c73p+8 0x1.544dc314fcc30p+8 0x1.f62db62d2ca9fp+37 "
     "0x1.7658fb443dcebp+33", 284860106026569, 0, 259176280166981, 0),
    ("0x1.c7abaa9f88cfep+10 0x1.8c7eace7ba4dcp+8 0x1.e2b518efa6a5ep+7 0x1.142774295108bp+37 "
     "0x1.1723a6d6a7605p+31", 36776074, 1675, 20996809, 0),
    ("0x1.fd9b91923fa3ep+10 0x1.8ed0f115d704fp+7 0x1.2319eadb12bafp+7 0x1.76ae5f857a157p+35 "
     "0x1.11997b6d81ca6p+30", 227986114524952, 274074136202, 99995926973110, 0),
    ("0x1.199643eac8153p+11 0x1.69b64d251378bp+9 0x1.3296fa8d2bbc7p+8 0x1.8b86048f1016bp+38 "
     "0x1.35897765706e0p+30", 71250052688018, 10287982698, 66332084350033, 0),
    ("0x1.a6c82da7970d6p+9 0x1.82cf1e74dae33p+8 0x1.a7ac85af3c668p+7 0x1.b6c935b66bbbcp+35 "
     "0x1.d694739f49f4bp+29", 1642, 1, 514, 1),
    ("0x1.3a9321f875099p+10 0x1.c545b02ddc7b0p+8 0x1.289d18a0ef393p+7 0x1.0bd8413fa52e2p+36 "
     "0x1.ec9c384da183bp+29", 13943303, 4032, 8465859, 0),
)


def test_no_breakup_no_change():
    """Without a breakup the step gives the numbers it gave before there was one, bit for bit.

    Mutant: another order of the products in ``_quanta`` -> red."""
    floats = ("berg_length", "berg_width", "berg_thickness", "berg_mass", "berg_dmelt")
    counts = ("berg_melt_basal", "berg_melt_side", "berg_melt_erosion", "berg_n_capsized")
    for inputs, (stored, *numbers) in zip(random_steps(len(BEFORE)), BEFORE, strict=True):
        out = step(**inputs, berg_calved=0.0)
        assert " ".join(float(out[k]).hex() for k in floats) == stored
        assert [out[k] for k in counts] == numbers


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
        "iceberg_lock": (0.87, 1.0, 1.0, 1000.0, 80000.0),
        "iceberg_lock_strong": (0.95, 1.0, 1.0, 1.0 / 0.95, 1.0, 1000.0, 80000.0),
        "iceberg_step": values, "iceberg_step_2d": values[:3] + values[4:],
        "iceberg_no_map": (0.0, 0.0, 2.0), "iceberg_no_map_2d": (1.0, 2.0),
        "iceberg_book": (6.0, 7.0, 10.0, 0.0, 0.0), "iceberg_book_england": tuple(BIG.values()),
        "iceberg_book_huth": tuple({**HUTH, "berg_melt_erosion": 6e6, "berg_scale": 1.5}.values())}


def test_every_kernel_has_a_sample():
    assert set(_samples()) == {fn.__name__ for fn in berg.KERNEL_FUNCTIONS}


@pytest.mark.parametrize("name,changes", [*((name, {}) for name in sorted(_samples())), (
    "iceberg_step", dict(three_eq=1.0, gate=0.0, s_keel=34.5, slip_background=0.04,
                         basal_factor=1.7, side_factor=0.3, erosion_factor=0.9)), (
    "iceberg_step", dict(conc=0.95, thick=2.0, lock_max_length_m=999.0))])
def test_compiled(name, changes):
    """Compiled code gives the bits of the Python body."""
    from numba import njit
    from kelp.backends.numba.ops_numba import register_physics_modules
    register_physics_modules(("kelp.modules.iceberg",))
    args = tuple(float({**BASE, **changes}[p]) for p in inspect.signature(
        berg.iceberg_step).parameters) if changes else _samples()[name]
    scope = {"berg": berg}
    exec(f"def run({', '.join(f'x{i}' for i in range(len(args)))}):\n"
         f"    return berg.{name}({', '.join(f'x{i}' for i in range(len(args)))})\n", scope)
    expected, got = getattr(berg, name)(*args), njit(scope["run"])(*args)
    assert bits(*np.atleast_1d(got)) == bits(*np.atleast_1d(expected))
