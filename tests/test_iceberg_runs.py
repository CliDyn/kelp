"""Icebergs in configured runs on synthetic boxes: melt over a year, drift with the current, the
wind and the ice, grounding on a bank, the hold at a coast, releases, the surface configuration
and what a run says about itself.

The files come from ``tests/_iceberg_case``; every run also passes its check of what holds in
every record (the mass in quanta, the depth, no motion aground).  The expected numbers are those
of the published formulas, written here once more in plain Python, or worked out by hand; none
comes from the module.  Each test names the changes of the source that turn it red.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from kelp.api import ops
from kelp.modules import iceberg as berg
from tests import _iceberg_case as ic
from tests import _oil_case as oc
from tests import _resume_helpers as rh
from tests import _surface_drift_synth as sd
from tests._bitwise import assert_bitwise
from tests._iceberg_case import (DAY, HOUR, LAT0, LON0, MELTED, OUTSIDE, RATIO, RETIRED, SETTLED,
                                 SURFACED, row)
from tests._info_refusal import info_error
from tests._interval_warning import interval_warnings, long_interval

LAYOUTS = ("node", "element", "healpix")
#: the current of the six layers (m/s), its mean over the uppermost 70 m, by hand
SHEAR = np.array([0.30, 0.25, 0.20, 0.10, 0.05, 0.0])
#: the current of the layer that holds the keel at 70 m
KEEL_70 = 0.10
MEAN_70 = (10 * 0.30 + 15 * 0.25 + 25 * 0.20 + 20 * 0.10) / 70.0
H_70 = 70.0 / RATIO
#: the wind drift (m/s) at 65 S of bergs of L = 200 m, 2 km and 20 km with W = L/1.5 in a wind of
#: (10, 3) m/s: the closed solution of Wagner et al. (2017a), worked out apart from the module
WIND_DRIFT = {200.0: (0.171215726, 0.089215383), 2000.0: (-0.00284843, 0.099243203),
              20000.0: (-0.002926858, 0.009855855)}


@pytest.fixture(scope="module", autouse=True)
def _drivers(tmp_path_factory):
    """One folder of generated drivers for the iceberg files: only the first run of a kind
    compiles."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("KELP_GENERATED_DIR", str(tmp_path_factory.getbasetemp() / "iceberg_drivers"))
        yield


# ---------------------------------------------------------------------------
# the melt, written once more
# ---------------------------------------------------------------------------

def basal(slip, temp, length, c=0.58):
    """Melt at the base, m/day (Bigg et al. 1997)."""
    return c * slip ** 0.8 * (temp + 4.0) / length ** 0.2


def side(temp, b1=7.62e-3, b2=1.29e-3):
    """Melt at the sides, m/day."""
    return b1 * temp + b2 * temp ** 2


def waves(temp, speed, conc=0.0):
    """Erosion by waves, m/day."""
    return (temp + 2.0) / 12.0 * (1.5 * math.sqrt(speed) + 0.1 * speed) * (
        1.0 + math.cos(math.pi * conc ** 3))


def freezing(s, p):
    """The freezing point (degC) at the salinity ``s`` and the pressure ``p`` (dbar)."""
    return -0.0575 * s + 1.710523e-3 * s ** 1.5 - 2.154996e-4 * s ** 2 - 7.53e-4 * p


def three_equations(slip, temp, salt, draft):
    """Melt at the base, m/day, by the three equations of Jenkins et al. (2010), their salinity at
    the base found by bisection."""
    low, high = 1e-3, salt
    for _ in range(200):
        at_base = 0.5 * (low + high)
        t_b = -0.0573 * at_base + 0.0832 - 7.53e-4 * draft
        w = 3.1e-5 * slip * (salt - at_base) / at_base
        warms = 3974.0 * 1.1e-3 * slip * (temp - t_b) > w * (3.34e5 + 2009.0 * (t_b + 15.0))
        low, high = (low, at_base) if warms else (at_base, high)
    return w * DAY / RATIO


def calm(folder, days, **kw):
    """The stream of a still air at ``days``."""
    return ic.wind(folder, days, 0.0, 0.0, **kw)


@pytest.mark.heavy
@pytest.mark.parametrize("coeffs,want", [("martin_adcroft2010", (996.74785, 207.846671)),
                                         ("england2020", (996.751792, 207.928087))])
def test_blocks_over_a_year(tmp_path, coeffs, want):
    """Two bergs in still water of 1 degC under a closed ice cover, which damps the waves of a wind
    of 2 m/s fully.  They drift slower than the least speed of the water past a berg (0.1 m/s) to
    the edge of the box and stay at it.  The block of 1000 x 1000 x 250 m keeps the size of a loop
    over the published rates for 365 days; the one of 300 x 300 x 40 m has melted at step 273
    (3 060 000 quanta of a tonne).

    Mutants: the damping by the ice left out -> red; the side melt taken twice -> red."""
    days = np.arange(367.0)
    sea = ic.ocean(tmp_path, days=days, half=1.0)
    streams = {"atmos": ic.wind(tmp_path, days, 2.0, 0.0),
               "ice": ic.ice(tmp_path, sea, days, 1.0, volume=2.0)}
    t = ic.run(ic.berg_config(
        tmp_path, sea, [row(-50.0, -65.0, 1000, 1000, 250), row(-50.2, -65.1, 300, 300, 40)],
        streams, dt=DAY, n_steps=365,
        berg={"lock": False, "slip_floor": 0.1, "coeffs": coeffs, "erosion": coeffs,
              "max_forcing_interval_h": 24.0}))
    c, b = {"martin_adcroft2010": (0.58, (7.62e-3, 1.29e-3)),
            "england2020": (0.57888, (0.0076032, 0.001296))}[coeffs]
    length, thick = 1000.0, 250.0
    for _ in range(365):
        thick -= basal(0.1, 1.0, length, c)
        length -= side(1.0, *b)
    assert (length, thick) == pytest.approx(want, abs=1e-5)
    assert t["berg_length"][0, -1] == pytest.approx(length, abs=1e-8)
    assert t["berg_width"][0, -1] == pytest.approx(length, abs=1e-8)
    assert t["berg_thickness"][0, -1] == pytest.approx(thick, abs=1e-8)
    assert t["berg_n_held"][0] + t["berg_n_slid"][0] > 100 and not t["berg_melt_erosion"].any()
    if coeffs == "martin_adcroft2010":
        status = t["status"][1]
        assert (status[:272] == SURFACED).all() and (status[272:] == RETIRED).all()
        assert (t["failure_reason"][1, 272:] == MELTED).all()
        assert t["berg_q0"][1] == 3_060_000 == sum(t[m][1, -1] for m in ic.MELTS)
        assert not t["berg_length"][1, 272:].any() and not t["berg_dmelt"][1, 273:].any()
        assert "1 drifting, 0 aground, 1 melted" in t["log"]


# ---------------------------------------------------------------------------
# drift: the current over the draft, the wind, the ice
# ---------------------------------------------------------------------------

def _drifting(folder, layout, *, days=6, conc=0.0, volume=0.0, **kw):
    """The box with the sheared current, the wind (10, 3) and ice that moves with (-0.08, 0.03)."""
    recs = np.arange(days + 2.0)
    sea = ic.ocean(folder, layout, days=recs, u=SHEAR, v=-0.5 * SHEAR,
                   half=6.0 if layout == "healpix" else 4.0, **kw)
    return sea, {"atmos": ic.wind(folder, np.arange(0.0, days + 1.1, 0.25), 10.0, 3.0),
                 "ice": ic.ice(folder, sea, recs, conc, -0.08, 0.03, volume)}


@pytest.mark.parametrize("layout", LAYOUTS)
def test_first_step(tmp_path, layout):
    """The velocity at the release is the mean of the current over the draft plus the wind drift,
    and in ice of 95 % and 1 m of volume a share of 0.11919627447628 of it is that of the ice; in
    ice of 80 % none is.  In water that cools with depth the base melts with the temperature at the
    keel, the sides with the mean of the rate over the draft, and the waves with the temperature of
    the top layer.  All of it holds on nodes, on elements and on HEALPix.  Draft 70 m.  The speed
    of the water past the base is that against the layer from 50 to 100 m, which holds the keel;
    with ``slip_ref: current`` (the second case) against the mean over the draft.

    Mutants: the current of the top layer only -> red; the share of the ice from the concentration
    alone -> red; the base melting with the surface temperature -> red; ``slip_ref`` not read ->
    red."""
    seeds = [row(LON0 + 0.1 * i, LAT0, length, length / 1.5, H_70)
             for i, length in enumerate(WIND_DRIFT)]
    free = np.array([(MEAN_70 + a, -0.5 * MEAN_70 + b) for a, b in WIND_DRIFT.values()])
    temp = np.array([2.0, 1.6, 1.0, 0.2, -0.5, -1.0])
    keel = temp[2] + (70.0 - 37.5) / 37.5 * (temp[3] - temp[2])
    rate = (10 * side(2.0) + 15 * side(1.6) + 25 * side(1.0) + 20 * side(0.2)) / 70.0
    for conc, volume, share, slip, below in (
            (0.80, 1.0, 0.0, "keel", KEEL_70),
            (0.95, 1.0, 0.11919627447628015, "current", MEAN_70)):
        folder = tmp_path / str(conc)
        sea, streams = _drifting(folder, layout, days=1, conc=conc, volume=volume, temp=temp)
        t = ic.run(ic.berg_config(folder, sea, seeds, streams, dt=6 * HOUR, n_steps=2,
                                  berg={"slip_ref": slip}))
        want = (1.0 - share) * free + share * np.array([-0.08, 0.03])
        np.testing.assert_allclose(t["vel_u"][:, 0], want[:, 0], atol=2e-9, rtol=0)
        np.testing.assert_allclose(t["vel_v"][:, 0], want[:, 1], atol=2e-9, rtol=0)
        assert not any(t[name].any() for name in ic.COUNTERS if name != "berg_n_capsized")
        for i, length in enumerate(WIND_DRIFT):
            past = math.hypot(want[i, 0] - below, want[i, 1] + 0.5 * below)
            assert H_70 - t["berg_thickness"][i, 0] == pytest.approx(
                basal(past, keel, length) / 4, abs=1e-8)
            lost = (rate + waves(2.0, math.hypot(10.0 - 0.30, 3.0 + 0.15), conc)) / 4
            assert length - t["berg_length"][i, 0] == pytest.approx(lost, abs=1e-9)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_three_equations(tmp_path, layout):
    """The first step with ``basal_law: three_equation`` and ``slip_background: 0.04`` in water
    whose temperature and salinity change with depth: the base melts with both at the keel (70 m)
    and with the background beside the slip; the sides and the waves do as with the other law.
    The output, the run and ``kelp info`` name the law and the background.

    By hand for a slip of 0.05 m/s, 0.306667 degC, 34.346667 psu and 70 m: 0.0953069 m/day.

    Mutants: the salinity of the top layer -> red; the background not read -> red."""
    temp = np.array([2.0, 1.6, 1.0, 0.2, -0.5, -1.0])
    salt = np.array([32.0, 33.0, 34.0, 34.4, 34.6, 34.7])
    part = (70.0 - 37.5) / 37.5
    t_keel, s_keel = temp[2] + part * (temp[3] - temp[2]), salt[2] + part * (salt[3] - salt[2])
    assert three_equations(0.05, t_keel, s_keel, 70.0) == pytest.approx(
        0.0953069, abs=5e-8)
    sea, streams = _drifting(tmp_path, layout, days=1, conc=0.8, volume=1.0, temp=temp, salt=salt)
    seeds = [row(LON0 + 0.1 * i, LAT0, length, length / 1.5, H_70)
             for i, length in enumerate(WIND_DRIFT)]
    out = {}
    for law in ("weeks_campbell1973", "three_equation"):
        cfg = ic.berg_config(tmp_path, sea, seeds, streams, dt=6 * HOUR, n_steps=2,
                             output=f"out_{law}.nc", berg={"basal_law": law,
                                                           "slip_background": 0.04})
        out[law] = t = ic.run(cfg)
        head = ic.attrs(tmp_path / f"out_{law}.nc")
        assert (head["iceberg_basal_law"], head["iceberg_slip_background"]) == (law, 0.04)
        for text in (info(cfg), t["log"]):
            assert f"basal law {law} at the keel" in text and "background speed 0.04 m/s" in text
        assert not t["berg_n_no_water"].any()
    for i, length in enumerate(WIND_DRIFT):
        past = math.hypot(t["vel_u"][i, 0] - KEEL_70, t["vel_v"][i, 0] + 0.5 * KEEL_70, 0.04)
        for law, rate in (("weeks_campbell1973", basal(past, t_keel, length)),
                          ("three_equation", three_equations(past, t_keel, s_keel, 70.0))):
            assert H_70 - out[law]["berg_thickness"][i, 0] == pytest.approx(rate / 4, abs=1e-8)
    assert_bitwise(out["weeks_campbell1973"]["berg_length"][:, 0],
                   out["three_equation"]["berg_length"][:, 0],
                   "length")


def test_factors(tmp_path):
    """One berg of 1000 x 1000 m with a draft of 70 m for one step of six hours, in water of 1 degC
    that stands still, under a wind of 4 m/s. Its slip is the wind drift, 0.0240 m/s. By hand, per
    step: 0.58 * 0.0240^0.8 * 5 / 1000^0.2 / 4 = 0.00922 m at the base, (7.62e-3 + 1.29e-3) / 4 =
    0.0022275 m at the sides, and (1 + 2) / 12 (1.5 * 2 + 0.4) 2 / 4 = 0.425 m by waves. With a
    factor of 2 a term takes twice that and with 0 nothing, neither from the sizes nor in quanta,
    and the other two stay.

    Mutant: the factors of the sides and of the waves exchanged -> red."""
    days = np.arange(3.0)
    sea = ic.ocean(tmp_path, days=days)
    streams = {"atmos": ic.wind(tmp_path, np.arange(0.0, 2.1, 0.25), 4.0, 0.0)}

    def losses(name, **berg):
        t = ic.run(ic.berg_config(tmp_path, sea, [row(LON0, LAT0, 1000, 1000, H_70)], streams,
                                  dt=6 * HOUR, n_steps=1, output=f"out_{name}.nc", berg=berg))
        for key, value in berg.items():
            assert ic.attrs(tmp_path / f"out_{name}.nc")[f"iceberg_{key}"] == value
        past = math.hypot(t["vel_u"][0, 0], t["vel_v"][0, 0])
        return (H_70 - t["berg_thickness"][0, 0], 1000.0 - t["berg_length"][0, 0], past,
                [int(t[m][0, 0]) for m in ic.MELTS])
    thick, length, past, quanta = losses("one")
    base = basal(past, 1.0, 1000.0) / 4
    assert base == pytest.approx(0.00922, abs=5e-6)
    assert thick == pytest.approx(base, abs=1e-10) and length == pytest.approx(0.4272275, abs=1e-9)
    assert all(quanta)
    for term, i in (("basal", 0), ("side", 1), ("erosion", 2)):
        for factor in (0.0, 2.0):
            parts = [0.0022275, 0.425]
            if i:
                parts[i - 1] *= factor
            got = losses(f"{term}{factor:g}", **{f"{term}_factor": factor})
            assert got[0] == pytest.approx(base * (1.0 if i else factor), abs=1e-10)
            assert got[1] == pytest.approx(sum(parts), abs=1e-9)
            assert got[3][i] == pytest.approx(factor * quanta[i], rel=2e-3)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_path_in_a_changing_current(tmp_path, layout):
    """Five days in a current that is sheared, linear in time and in latitude: the path is that of
    the current averaged over the draft by hand and integrated in the test, within 1 mm with RK4,
    5 m with RK2 and 3 km with Euler.  The water has -2 degC, where nothing melts: base (below the
    freezing point), sides and waves.

    Mutants: the average over the draft taken at the start of the step in every stage -> red; no
    limit of the side melt at 0 -> red."""
    profile = SHEAR / SHEAR[0]
    mean = MEAN_70 / SHEAR[0]

    def current(day, lat):
        return 0.30 + 0.04 * day + 0.05 * (lat - LAT0), 0.10 - 0.05 * day
    recs = np.arange(7.0)
    sea = ic.ocean(tmp_path, layout, days=recs, temp=-2.0, half=6.0 if layout == "healpix" else 4.0,
                   u=lambda d, z, lon, lat: profile[:, None] * current(d, lat)[0],
                   v=lambda d, z, lon, lat: profile[:, None] * (current(d, lat)[1] + 0.0 * lat))
    streams = {"atmos": calm(tmp_path, np.arange(0.0, 6.1, 0.25)),
               "ice": ic.ice(tmp_path, sea, recs)}

    def velocity(t, lon, lat):
        u, v = current(t / DAY, lat)
        return mean * u, mean * v
    want = sd.rk4_geo([LON0], [LAT0], velocity, 900.0, 480)
    off = {}
    for scheme in ("rk4", "rk2", "euler"):
        t = ic.run(ic.berg_config(tmp_path, sea, [row(LON0, LAT0, 900, 800, H_70)], streams,
                                  dt=6 * HOUR, n_steps=20, integrator=scheme,
                                  output=f"out_{scheme}.nc"))
        off[scheme] = sd.chord_m(t["lon"][0, -1], t["lat"][0, -1], *want)[0]
        assert not any(t[m].any() for m in ic.MELTS) and (t["berg_length"] == 900.0).all()
    assert off["rk4"] < 1e-3 and off["rk2"] < 5.0 and 100.0 < off["euler"] < 3000.0, off


@pytest.mark.parametrize("layout", LAYOUTS)
def test_path_in_dense_ice(tmp_path, layout):
    """In a closed cover of 2 m of ice a berg moves with the ice for ten days: 69 120 m to the west
    and 25 920 m to the north, whatever the current and the wind do.

    Mutant: the lock left out -> red."""
    sea, streams = _drifting(tmp_path, layout, days=10, conc=1.0, volume=2.0)
    t = ic.run(ic.berg_config(tmp_path, sea, [row(LON0, LAT0, 1500, 1000, 250)], streams,
                              dt=6 * HOUR, n_steps=40))
    lon, lat = np.r_[LON0, t["lon"][0]], np.r_[LAT0, t["lat"][0]]
    middle = np.radians(0.5 * (lat[1:] + lat[:-1]))
    assert np.sum(np.diff(lon) * np.cos(middle)) * ic.M == pytest.approx(-69120.0, rel=1e-6)
    assert (lat[-1] - lat[0]) * ic.M == pytest.approx(25920.0, rel=1e-6)
    np.testing.assert_allclose(t["vel_u"][0], -0.08, rtol=1e-15)
    assert t["berg_melt_basal"][0, -1] > 0
    assert t["berg_n_locked"][0] == 40 and "in the grip of the ice in 40 steps" in t["log"]


@pytest.mark.parametrize("missing", ["velocity", "thickness"])
def test_dense_ice_without_a_velocity(tmp_path, missing):
    """Where the closed cover has no velocity, or no thickness, the berg follows the path of
    ``lock: false`` bit for bit, melt included, and each of the ten steps is counted.  (A volume
    missing on the native mesh is 0: tests/test_fesom2_missing_ice.py.)

    Mutant: a missing thickness not counted -> red."""
    sea, streams = _drifting(tmp_path, "node", days=10)
    recs = np.arange(12.0)
    nan = {"velocity": dict(u=np.nan, v=np.nan, volume=2.0),
           "thickness": dict(u=-0.08, v=0.03, volume=np.nan)}[missing]
    streams["ice"] = ic.ice(tmp_path, sea, recs, 1.0, **nan)
    roles = streams["ice"]["variables"]
    roles["thickness"] = roles.pop("volume")
    seeds = [row(LON0, LAT0, 1500, 1000, 250)]
    out = [ic.run(ic.berg_config(tmp_path, sea, seeds, streams, dt=DAY, n_steps=10,
                                 output=f"out_{lock}.nc",
                                 berg={"lock": lock, "thickness_source": "thickness"}))
           for lock in (True, False)]
    assert out[0]["berg_n_locked"][0] == 0
    assert out[0]["berg_n_no_ice"][0] == 10 and out[1]["berg_n_no_ice"][0] == 0
    assert out[0]["lon"][0, -1] > LON0 + 1.0
    for name in ("lon", "lat", "vel_u", "vel_v", "berg_mass", "berg_length", "berg_thickness"):
        assert_bitwise(out[0][name], out[1][name], name)


def _bergs(t, i):
    """The variables of particle ``i``, by name."""
    return {name: a[i] for name, a in t.items()
            if isinstance(a, np.ndarray) and a.shape[:1] == t["berg_q0"].shape}


@pytest.mark.parametrize("layout, three_d, strength", [
    ("node", True, True), ("element", True, True), ("healpix", True, True), ("node", False, True),
    ("healpix", False, True), ("node", True, False)])
def test_long_bergs_are_not_carried(tmp_path, layout, three_d, strength):
    """A berg of 90 km and one of 1.5 km start together in a closed cover of 2 m of ice, with
    ``lock_max_length_m: 80000``.  Every variable of the long one, its melt too, has the bytes of
    the run with ``lock: false``; every one of the short one those of the run without a limit,
    which takes it along with the ice.  Without a limit the ice carries the long one too, and its
    base melts at another rate.

    Mutants: the limit not read by the kernel of the drift, or not by the step -> red; the width
    in place of the length -> red (60 km); ``>`` and ``<=`` exchanged -> red."""
    sea, streams = _drifting(tmp_path, layout, days=5, conc=1.0, volume=2.0, three_d=three_d)
    seeds = [row(LON0, LAT0, 90000, 60000, 250), row(LON0, LAT0, 1500, 1000, 250)]
    out = {}
    for name, berg in (("free", {"lock": False}), ("ice", {}),
                       ("limit", {"lock_max_length_m": 80000})):
        out[name] = ic.run(ic.berg_config(tmp_path, sea, seeds, streams, dt=6 * HOUR, n_steps=20,
                                          output=f"out_{name}.nc",
                                          berg={"lock_strength": strength, **berg}))
    for i, other in ((0, "free"), (1, "ice")):
        got, want = _bergs(out["limit"], i), _bergs(out[other], i)
        assert {"lon", "vel_u", "berg_melt_basal", "berg_mass", *ic.COUNTERS} <= set(got)
        for name in got:
            assert_bitwise(got[name], want[name], f"berg {i}: {name}")
    np.testing.assert_allclose(out["limit"]["vel_u"][1], -0.08, rtol=1e-15)
    np.testing.assert_array_equal(out["limit"]["berg_n_locked"], [0, 20])
    np.testing.assert_array_equal(out["ice"]["berg_n_locked"], [20, 20])
    assert (out["limit"]["vel_u"][0] > 0.0).all()
    melted = [out[name]["berg_melt_basal"][0, -1] for name in ("limit", "ice")]
    assert min(melted) > 0 and melted[0] != melted[1]
    note = "bergs longer than 80000 m are not carried by the ice"
    assert note in out["limit"]["log"] and note not in out["ice"]["log"]
    heads = {name: ic.attrs(tmp_path / f"out_{name}.nc") for name in out}
    assert heads["limit"]["iceberg_lock_max_length_m"] == 80000.0
    assert not any("iceberg_lock_max_length_m" in heads[name] for name in ("free", "ice"))


@pytest.mark.parametrize("layout", ["node", "healpix"])
def test_carried_once_short_enough(tmp_path, layout):
    """In water of 10 degC under a closed cover the sides of a berg of 1500 m melt by 0.2052 m a
    day, so it is below a limit of 1498.97 m after 21 steps of six hours.  Until then its path is
    that of ``lock: false`` bit for bit; from the next step on it moves with the ice, and each of
    those steps is counted.

    Mutants: the limit not read by the kernel of the drift -> red (carried from the start); the
    length after the melt in the count -> red (a step too many)."""
    limit = 1498.97
    sea, streams = _drifting(tmp_path, layout, days=10, conc=1.0, volume=2.0, temp=10.0)
    free, t = (ic.run(ic.berg_config(tmp_path, sea, [row(LON0, LAT0, 1500, 1000, 250)], streams,
                                     dt=6 * HOUR, n_steps=40, output=f"out_{i}.nc", berg=berg))
               for i, berg in enumerate(({"lock": False}, {"lock_max_length_m": limit})))
    carried = np.r_[1500.0, t["berg_length"][0, :-1]] <= limit
    k = int(np.argmax(carried))
    assert k == 21 and carried[k:].all()
    for name in ("lon", "lat", "vel_u", "vel_v", "berg_mass", "berg_length"):
        assert_bitwise(t[name][0, :k], free[name][0, :k], name)
    np.testing.assert_allclose(t["vel_u"][0, k:], -0.08, rtol=1e-15)
    np.testing.assert_allclose(t["vel_v"][0, k:], 0.03, rtol=1e-15)
    assert (free["vel_u"][0] > 0.0).all()
    assert t["berg_n_locked"][0] == 40 - k and free["berg_n_locked"][0] == 0


@pytest.mark.parametrize("layout", ["node", "healpix"])
def test_uniform_column_is_the_path_of_a_surface_particle(tmp_path, layout):
    """In a current that is the same at every depth and without wind a melting berg follows the
    surface particle of a run without the module bit for bit.

    Mutant: the mean over the draft formed as a sum over all layers minus the top one -> red."""
    recs = np.arange(12.0)

    def u(day, z, lon, lat):
        return 0.2 + 0.05 * np.sin(lon + 0.3 * day) + 0.03 * lat - 0.03 * LAT0

    def v(day, z, lon, lat):
        return 0.1 * np.cos(0.7 * lon - 0.2 * day)
    sea = ic.ocean(tmp_path, layout, days=recs, u=u, v=v, half=6.0 if layout == "healpix" else 4.0)
    streams = {"atmos": calm(tmp_path, np.arange(0.0, 11.1, 0.25))}
    seeds = [row(LON0 - 0.7 * i, LAT0 + 0.4 * i, 900, 700, h) for i, h in enumerate((60, 250, 400))]
    cfg = ic.berg_config(tmp_path, sea, seeds, streams, dt=6 * HOUR, n_steps=40)
    berg = ic.run(cfg)

    def passive(doc):
        del doc["modules"], doc["data"]["aux_streams"]
    plain = ic.read(ic.launch(ic.berg_config(tmp_path, sea, seeds, streams, dt=6 * HOUR,
                                             n_steps=40, output="out_plain.nc",
                                             change=passive))[0])
    assert (plain["status"] == 1).all() and berg["berg_melt_basal"][:, -1].all()
    for name in ("lon", "lat", "vel_u", "vel_v"):
        assert_bitwise(berg[name], plain[name], name)


@pytest.mark.parametrize("layout", ["node", "healpix"])
def test_turned_mesh(tmp_path, layout):
    """On the mesh turned by the angles of FESOM2 the bergs end where they do on the geographic mesh
    after five days of sheared current, wind and partly locking ice: within 1 m with nodes every
    0.25 degrees, within 3 m with HEALPix cells of 0.9 degrees (the direction of a velocity turns
    between the nodes, an error that grows with the square of their distance).

    Mutant: the latitude of the turned mesh in the Coriolis parameter -> red (kilometres)."""
    fine = {} if layout == "healpix" else {"step": 0.25}
    sea, streams = _drifting(tmp_path, layout, conc=0.95, volume=1.0, **fine)
    seeds = [row(LON0 + 0.3 * i, LAT0 - 0.2 * i, length, length / 1.5, H_70)
             for i, length in enumerate(WIND_DRIFT)]
    ends = {}
    for rotation in (None, "fesom2"):
        t = ic.run(ic.berg_config(tmp_path, sea, seeds, streams, dt=3 * HOUR, n_steps=40,
                                  output=f"out_{rotation}.nc",
                                  mesh={"rotation": rotation} if rotation else {}))
        ends[rotation] = t
    a, b = ends[None], ends["fesom2"]
    away = sd.chord_m(a["lon"][:, -1], a["lat"][:, -1], b["lon"][:, -1], b["lat"][:, -1])
    way = sd.chord_m(a["lon"][:, 0], a["lat"][:, 0], a["lon"][:, -1], a["lat"][:, -1])
    assert (way > 50e3).all() and (away < (3.0 if layout == "healpix" else 1.0)).all(), (way, away)
    np.testing.assert_allclose(b["vel_u"][:, 0], a["vel_u"][:, 0], atol=1e-5)


# ---------------------------------------------------------------------------
# the bed
# ---------------------------------------------------------------------------

def _tide(day, lon, lat):
    """The elevation of the sea surface (m)."""
    return (1.2 + 0.05 * (lon - LON0)) * np.sin(np.pi * day)


def _nearest(sea, lon, lat):
    """The node of the mesh nearest to each position, by the angle between the directions."""
    def xyz(lo, la):
        lo, la = np.radians(lo), np.radians(la)
        return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)
    return np.argmax(xyz(lon, lat) @ xyz(sea.lon, sea.lat).T, axis=-1)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_drift_over_a_bank(tmp_path, layout):
    """Bergs drift onto a bank 200 m deep under a tide.  The status of every record follows from the
    written draft, the depth of the bed at the node nearest to the written position and the
    elevation there at the end of the step (records every 6 h, steps of 3 h).  Bergs run aground
    and float again several times, one that is too deep stays.

    Mutants: the elevation of the step start -> red; the depth without the elevation -> red."""
    recs = np.arange(0.0, 8.3, 0.25)
    sea = ic.ocean(tmp_path, layout, days=recs, u=0.25, v=0.02, ssh=lambda d, z, lon, lat: _tide(
        d, lon, lat), bed=lambda lon, lat: np.where(lon < LON0, 400.0, 200.0),
        half=6.0 if layout == "healpix" else 4.0)
    streams = {"atmos": calm(tmp_path, recs)}
    drafts = (199.3, 199.9, 200.4, 204.0, 150.0)
    seeds = [row(LON0 - 0.7, LAT0 + 0.45 * i - 0.9, 900, 800, d / RATIO)
             for i, d in enumerate(drafts)]
    t = ic.run(ic.berg_config(tmp_path, sea, seeds, streams, dt=3 * HOUR, n_steps=64))
    node = _nearest(sea, t["lon"], t["lat"])
    want = np.empty(t["status"].shape, int)
    for g in range(64):
        end = (g + 1) * 3.0 / 24.0
        k = min(int(end // 0.25), recs.size - 2)
        a = (end - recs[k]) / 0.25
        eta = ((1.0 - a) * _tide(recs[k], sea.lon, sea.lat)
               + a * _tide(recs[k + 1], sea.lon, sea.lat))
        column = sea.bed[node[:, g]] + eta[node[:, g]]
        want[:, g] = np.where(t["berg_draft"][:, g] > column, SETTLED, SURFACED)
        # the depth of the water is written as the test uses it
        np.testing.assert_allclose(t["berg_water_depth"][:, g], column, rtol=0, atol=1e-9)
    np.testing.assert_array_equal(t["status"], want)
    before = np.c_[np.full(len(drafts), SURFACED), want[:, :-1]]
    down = ((before == SURFACED) & (want == SETTLED)).sum(axis=1)
    up = ((before == SETTLED) & (want == SURFACED)).sum(axis=1)
    np.testing.assert_array_equal(t["berg_n_grounded"], down)
    np.testing.assert_array_equal(t["berg_n_refloated"], up)
    assert down.sum() >= 3 and up.sum() >= 3 and want[3, -1] == SETTLED and not down[4]
    assert f"went aground {down.sum()} times, refloated {up.sum()}" in t["log"]


def test_bed_of_a_healpix_store(tmp_path):
    """A bed of 150 m inside the layer from 100 to 200 m: with a depth variable a draft of 170 m
    is aground; without one the bed is the lower interface of the deepest layer with data, 200 m,
    the berg floats, and the output and ``kelp info`` say so.

    Mutant: the attribute always, or never, written -> red."""
    recs = np.arange(3.0)
    note = ("modules.iceberg:   bed: stepped, the lower interface of the deepest level with data "
            "(the store has no depth variable)")
    for known in (True, False):
        folder = tmp_path / str(known)
        sea = ic.ocean(folder, "healpix", days=recs, bed=150.0, half=3.0, depth_variable=known)
        cfg = ic.berg_config(folder, sea, [row(LON0, LAT0, 900, 800, 170.0 / RATIO)],
                             {"atmos": calm(folder, np.arange(0, 2.1, 0.25))}, dt=6 * HOUR,
                             n_steps=2)
        t = ic.run(cfg)
        assert (t["status"] == (SETTLED if known else SURFACED)).all()
        assert ic.attrs(folder / "out.nc").get("iceberg_bed") == (None if known else "stepped")
        assert (note in info(cfg)) is not known


# ---------------------------------------------------------------------------
# the coast
# ---------------------------------------------------------------------------

_BEACHING = {"enabled": True, "criteria": ["depth", "coastal_element", "on_failure"],
             "depth_min": 5.0, "zone_depth": 1000.0}


@pytest.mark.parametrize("layout,windy", [("node", False), ("node", True), ("healpix", True)])
def test_stopped_at_a_coast(tmp_path, layout, windy):
    """A berg pushed north against the edge of the mesh, never ``OUTSIDE`` or ``BEACHED``.  Without
    wind the push is straight against the edge: the berg is held, its position stays and its
    velocity is 0.  With wind it slides with the part of the wind drift that goes along the edge
    (on the box exactly: the latitude stays, the eastward velocity is that of open water).  Either
    way it melts with the current past it, the difference of 0.3 m/s and the velocity that is
    written.  When current and wind turn after four days it leaves.  ``numerics.beaching`` with
    all its criteria changes no byte.

    Mutants: the velocity the berg was pushed with in the slip or in the output -> red; no hold ->
    red; held also with wind -> red."""
    recs = np.arange(0.0, 8.1, 0.25)

    def turning(day):
        return np.where(np.asarray(day) < 4.0, 1.0, -0.8)
    half = 3.0
    sea = ic.ocean(tmp_path, layout, days=recs, v=lambda d, *a: 0.3 * turning(d), half=half)
    streams = {"atmos": ic.wind(tmp_path, recs, 0.0, lambda d, *a: 5.0 * windy * turning(d))}
    start = LAT0 + (1.5 if layout == "healpix" else 2.4)
    out = []
    for beaching in ({"enabled": False}, _BEACHING):
        cfg = ic.berg_config(tmp_path, sea, [row(LON0, start, 1000, 800, 200)], streams,
                             dt=6 * HOUR, n_steps=32, numerics={"beaching": beaching},
                             output=f"out_{len(out)}.nc")
        out.append(ic.run(cfg))
        assert ("numerics.beaching has no effect on icebergs" in info(cfg)) is beaching["enabled"]
    t = out[0]
    for name in out[1]:
        if name not in ("log", "warnings"):
            assert_bitwise(t[name], out[1][name], name)
    lat = np.r_[start, t["lat"][0]]
    assert (t["status"] == SURFACED).all() and lat[-1] < lat[16] - 0.5
    stopped = np.abs(t["vel_v"][0]) < 0.25 * np.where(recs[:32] < 4.0, 1.0, 0.8)
    count = "berg_n_slid" if windy else "berg_n_held"
    assert stopped.sum() == t[count][0] >= 4 and not stopped[:4].any() and not stopped[17:].any()
    assert t["berg_n_held"][0] + t["berg_n_slid"][0] == stopped.sum()
    if layout == "node":
        at = np.flatnonzero(stopped)
        np.testing.assert_allclose(lat[at + 1], lat[at], rtol=0, atol=1e-12)
        np.testing.assert_allclose(t["vel_u"][0, at], t["vel_u"][0, 0] if windy else 0.0,
                                   atol=2e-3 if windy else 0.0)
        assert (abs(t["vel_u"][0, at]) > 0.03).all() == windy
        lon = np.r_[LON0, t["lon"][0]]
        np.testing.assert_allclose(
            np.diff(lon)[at] * ic.M * np.cos(np.radians(lat[at])) / (6 * HOUR),
            t["vel_u"][0, at], atol=1e-9)
    # the melt of every step: the speed of the water past the berg, from the written velocity
    length = np.r_[1000.0, t["berg_length"][0]]
    thick = np.r_[200.0, t["berg_thickness"][0]]
    for g in range(32):
        water = 0.3 * float(turning(recs[g]))
        past = max(math.hypot(t["vel_v"][0, g] - water, t["vel_u"][0, g]), 0.01)
        assert thick[g] - thick[g + 1] == pytest.approx(basal(past, 1.0, length[g]) / 4, abs=1e-10)
        speed = abs(5.0 * windy * float(turning(recs[g])) - water)
        assert length[g] - length[g + 1] == pytest.approx(
            (side(1.0) + waves(1.0, speed)) / 4, abs=1e-9)
    # a berg that is stopped feels the current of 0.3 m/s, a drifting one its wind drift only
    loss = -np.diff(thick)
    assert loss[stopped].min() > 1.4 * loss[~stopped].max()


@pytest.mark.parametrize("scheme", ["euler", "rk2", "rk4"])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_along_a_coast(tmp_path, layout, scheme):
    """A current of 0.2 m/s to the north along a coast in the east and 0.06 m/s towards it, for 20
    days: every step at the coast slides.  On the box the berg gets exactly as far north as in open
    water, 345.6 km, at the longitude where it met the coast.  The coast of the HEALPix extract is
    a staircase of cell edges on a circle of 6 degrees; there it gets more than 60 % as far.

    Mutants: the hold as before -> red; the berg held where a second edge is met -> red
    (HEALPix)."""
    recs = np.arange(0.0, 21.1, 1.0)
    healpix = layout == "healpix"
    sea = ic.ocean(tmp_path, layout, days=recs, u=0.06, v=0.2, half=6.0 if healpix else 3.0)
    start = (LON0 + 11.5, LAT0 - 1.5) if healpix else (LON0 + 2.8, LAT0 - 1.5)
    t = ic.run(ic.berg_config(tmp_path, sea, [row(*start, 1000, 800, 200)],
                              {"atmos": calm(tmp_path, np.arange(0.0, 21.1, 0.25))}, dt=6 * HOUR,
                              n_steps=80, integrator=scheme))
    assert (t["status"] == SURFACED).all() and t["berg_n_slid"][0] > (20 if healpix else 40)
    assert f"slid along one in {t['berg_n_slid'][0]}" in t["log"]
    way = (t["lat"][0, -1] - start[1]) * ic.M
    if healpix:
        assert way > 0.6 * 345600.0 and t["berg_n_held"][0] < 5
        return
    assert way == pytest.approx(345600.0, abs=1e-3) and t["berg_n_held"][0] == 0
    assert (np.abs(t["vel_u"][0]) < 1e-9).sum() == t["berg_n_slid"][0]
    assert t["lon"][0].max() < LON0 + 3.0 and np.ptp(t["lon"][0, 20:]) < 1e-9


def test_along_a_coast_of_a_turned_mesh(tmp_path):
    """The box of the test above on the mesh turned by the angles of FESOM2: the coast is no
    meridian of the turned frame, and its edges of 1 degree stay straight there.  The berg slides
    in every step at the coast, gets as far north within 100 m, stays within 100 m of the
    eastern edge, and the written velocity is the geographic one along it, 0.2 m/s to the north.

    Mutant: the slide in geographic directions -> red."""
    recs = np.arange(0.0, 21.1, 1.0)
    sea = ic.ocean(tmp_path, days=recs, u=0.06, v=0.2, half=3.0)
    t = ic.run(ic.berg_config(tmp_path, sea, [row(LON0 + 2.8, LAT0 - 1.5, 1000, 800, 200)],
                              {"atmos": calm(tmp_path, np.arange(0.0, 21.1, 0.25))}, dt=6 * HOUR,
                              n_steps=80, mesh={"rotation": "fesom2"}))
    assert t["berg_n_held"][0] == 0 and t["berg_n_slid"][0] > 40
    assert (t["lat"][0, -1] - LAT0 + 1.5) * ic.M == pytest.approx(345600.0, abs=100.0)
    assert np.ptp(t["lon"][0, 30:]) * ic.M * math.cos(math.radians(LAT0)) < 100.0
    np.testing.assert_allclose(t["vel_u"][0, 30:], 0.0, atol=2e-3)
    np.testing.assert_allclose(t["vel_v"][0, 30:], 0.2, atol=2e-3)


@pytest.mark.parametrize("along", [0.0, 0.05])
def test_released_on_land_or_under_a_shelf(tmp_path, along, monkeypatch):
    """A seed outside the mesh and one under an ice shelf leave the run in their first step with
    ``on_failure`` on, and never melt; a berg that drifts to the shelf front stays before it, and
    with a current of 0.05 m/s along the front it goes that far along it.  The rule that keeps
    particles below the ice (``kelp.engine.ceiling``) is not asked in a run of icebergs alone.

    Mutants: ``on_failure`` strands an iceberg -> red; no test of the shelf at the release ->
    red; the modules of the run not looked at for the rule -> red."""
    from kelp.engine import ceiling

    def asked(*_args, **_kw):
        raise AssertionError("asked")

    monkeypatch.setattr(ceiling, "place_released", asked)
    recs = np.arange(0.0, 5.1, 0.5)
    front = LON0 + 2.0
    sea = ic.ocean(tmp_path, days=recs, u=0.3, v=along,
                   ulevels=lambda lon: np.where(lon.min(axis=1) >= front, 3, 1))
    seeds = [row(LON0 + 4.5, LAT0, 900, 800, 200), row(front + 0.6, LAT0, 900, 800, 200),
             row(front - 0.4, LAT0 + 0.3, 900, 800, 200)]
    t = ic.run(ic.berg_config(tmp_path, sea, seeds,
                              {"atmos": calm(tmp_path, np.arange(0.0, 5.1, 0.25))}, dt=6 * HOUR,
                              n_steps=18, numerics={"beaching": _BEACHING}))
    assert (t["status"][:2] == OUTSIDE).all()
    assert np.isin(t["failure_reason"][:2], (1, 2)).all()
    assert not any(np.nan_to_num(t[m][:2]).any() for m in ic.MELTS)
    assert (t["status"][2] == SURFACED).all()
    assert t["berg_n_slid" if along else "berg_n_held"][2] >= 10
    assert (t["lat"][2, -1] - LAT0 - 0.3) * ic.M == pytest.approx(along * 4.5 * DAY, abs=1e-3)
    assert (t["lon"][2] < front).all() and t["lon"][2, -1] > front - 0.4
    assert t["berg_melt_basal"][2, -1] > 0


# ---------------------------------------------------------------------------
# the release
# ---------------------------------------------------------------------------

def test_delayed_and_pulsed_release(tmp_path):
    """Bergs released later, in two pulses, over 100 m of water: each pulse has the sizes of the
    seed file, a berg waits until its step without melt, and a draft of 207 m is aground in the step
    of its release, which counts.

    Mutant: the first of the two horizontal sizes taken for the length -> red."""
    recs = np.arange(4.0)
    sea = ic.ocean(tmp_path, days=recs, u=0.2, bed=100.0)
    streams = {"atmos": calm(tmp_path, np.arange(0.0, 3.1, 0.25))}
    seeds = [row(LON0, LAT0, 700, 900, 250, release=12 * HOUR), row(LON0 - 1, LAT0, 300, 200, 60)]
    t = ic.run(ic.berg_config(tmp_path, sea, seeds, streams, dt=6 * HOUR, n_steps=8,
                              time={"n_pulses": 2, "pulse_interval": DAY}))
    status = t["status"]
    first = np.array([2, 0, 6, 4])
    assert status.shape[0] == 4
    for i, g in enumerate(first):
        assert (status[i, :g] == ic.NOT_RELEASED).all()
        assert (status[i, g:] == (SETTLED if i % 2 == 0 else SURFACED)).all()
        length, width, thick = (900.0, 700.0, 250.0) if i % 2 == 0 else (300.0, 200.0, 60.0)
        assert t["berg_q0"][i] == round(850.0 * length * width * thick / 1000.0)
        lost = 0.25 * (side(1.0) + waves(1.0, 0.2))
        assert t["berg_length"][i, g] == pytest.approx(length - lost, abs=1e-9)
        assert t["berg_width"][i, g] == pytest.approx(width - lost, abs=1e-9)
        assert t["berg_dmelt"][i, g] > 0
    np.testing.assert_array_equal(t["berg_n_grounded"], [1, 0, 1, 0])
    # a berg aground rests where its first step ended
    assert (t["lon"][0, 2:] == t["lon"][0, 2]).all() and t["lon"][1, -1] > LON0 - 1 + 0.3


def test_ten_classes(tmp_path):
    """The ten size classes of the NEMO iceberg code from the columns 7 to 10 of the seed file: the
    masses of one berg are the published ones to 1 %, times the bergs per particle; the five
    thickest have a draft of 207 m.

    Mutant: ``scale`` left out of the released mass -> red."""
    sizes = [(62.3, 41.5, 40, 2000), (103.9, 69.3, 67, 200), (209.3, 139.5, 133, 50),
             (426.0, 284.0, 175, 20), (517.9, 345.3, 250, 10), (727.6, 485.1, 250, 5),
             (920.4, 613.6, 250, 2), (1246.2, 830.8, 250, 1), (1659.2, 1106.1, 250, 1),
             (2285.5, 1523.7, 250, 1)]
    masses = np.array([8.8e7, 4.1e8, 3.3e9, 1.8e10, 3.8e10, 7.5e10, 1.2e11, 2.2e11, 3.9e11, 7.4e11])
    sea, streams = _drifting(tmp_path, "node", days=2)
    seeds = [row(-50.0 - 0.2 * i, -65.2, length, width, thick, scale=n)
             for i, (length, width, thick, n) in enumerate(sizes)]
    cfg = ic.berg_config(tmp_path, sea, seeds, streams, dt=6 * HOUR, n_steps=4)
    text = info(cfg)
    assert ("sizes: length 62.3-2286 m, width 41.5-1524 m, thickness 40-250 m, draft "
            "33.17-207.3 m; bergs per particle 1-2000") in text
    t = ic.run(cfg)
    scale = np.array([s[3] for s in sizes], float)
    np.testing.assert_allclose(1000.0 * t["berg_q0"], masses * scale, rtol=0.01)
    np.testing.assert_array_equal(t["berg_scale"], scale)
    # a small berg moves with the wind, a large one across it; the melt per mass falls with size
    share = 1.0 - t["berg_mass"][:, -1] / (1000.0 * t["berg_q0"])
    assert (np.diff(share) < 0).all() and share[0] > 20 * share[-1]


# ---------------------------------------------------------------------------
# the surface configuration, cut levels, options
# ---------------------------------------------------------------------------

def _surface_case(folder, *, three_d=True, layout="node", nan_below=None, **kw):
    recs = np.arange(5.0)
    sea = ic.ocean(folder, layout, days=recs, three_d=three_d, u=SHEAR, v=-0.5 * SHEAR,
                   temp=np.array([1.0, 0.8, 0.6, 0.4, 0.2, 0.0]), nan_below=nan_below,
                   half=6.0 if layout == "healpix" else 4.0, **kw)
    streams = {"atmos": ic.wind(folder, np.arange(0.0, 4.1, 0.25), 6.0, -2.0),
               "ice": ic.ice(folder, sea, recs, 0.9, -0.05, 0.02, 3.0)}
    return sea, streams


def _surface_run(folder, *, berg=ic.SURFACE, case=None, **kw):
    sea, streams = case or _surface_case(folder, **kw)
    return ic.run(ic.berg_config(folder, sea, [row(LON0, LAT0, 1500, 1000, 250),
                                               row(LON0 - 1.0, LAT0 + 0.5, 150, 120, 60)],
                                 streams, dt=6 * HOUR, n_steps=12, berg=berg))


def test_surface_configuration(tmp_path):
    """With ``current: surface``, ``side_melt: neshyba_josberger1980`` and
    ``basal_level: surface`` the layers below
    the first play no part: a store whose temperature and salinity are missing there, and a store
    with the top layer only, give the bytes of the full one.  With the default settings the
    missing layers mean no melt: every step is counted and the run warns.

    Mutant: the mean of the temperature asked for in every configuration -> red."""
    full = _surface_run(tmp_path / "full")
    assert full["berg_melt_basal"][:, -1].all() and not full["berg_n_no_water"].any()
    for label, kw in (("missing", dict(nan_below=1)), ("2-D", dict(three_d=False))):
        got = _surface_run(tmp_path / label, **kw)
        for name in ("lon", "lat", "vel_u", "vel_v", "status", "berg_mass", "berg_length",
                     "berg_thickness", *ic.MELTS, *ic.COUNTERS):
            assert_bitwise(got[name], full[name], f"{label}: {name}")
    deep = _surface_run(tmp_path / "deep", nan_below=1, berg={})
    np.testing.assert_array_equal(deep["berg_n_no_water"], 12)
    assert not any(deep[m].any() for m in ic.MELTS)
    assert [w for w in deep["warnings"] if "modules.iceberg" in w] == [
        "modules.iceberg: 100% of the berg steps of this job had no usable current, temperature or "
        "salinity (no melt); berg_n_no_water has the steps per berg"]


def test_three_equations_on_surface_output(tmp_path):
    """With ``basal_level: surface`` the three equations take the temperature and the salinity of
    the top layer: a store with the top layer only gives the bytes of the full one.  With
    ``basal_level: keel`` a berg without a salinity at the keel stays as it is, and the steps are
    counted; the law of Weeks and Campbell does not look at it.

    Mutants: the salinity at the keel asked for in both levels -> red; ``s_keel_ok`` not read ->
    red."""
    from tests._iceberg_case import SURFACE as surface
    berg = {**surface, "basal_law": "three_equation", "slip_background": 0.05}
    full = _surface_run(tmp_path / "full", berg=berg)
    flat = _surface_run(tmp_path / "flat", three_d=False, berg=berg)
    assert full["berg_melt_basal"][:, -1].all() and not full["berg_n_no_water"].any()
    for name in ("lon", "lat", "berg_mass", "berg_length", "berg_thickness", *ic.MELTS,
                 *ic.COUNTERS):
        assert_bitwise(flat[name], full[name], name)
    for law, steps in (("three_equation", 12), ("weeks_campbell1973", 0)):
        deep = _surface_run(tmp_path / law, salt=np.r_[34.0, np.full(5, np.nan)],
                            berg={"basal_law": law})
        np.testing.assert_array_equal(deep["berg_n_no_water"], steps)
        assert all(deep[m][:, -1].any() == (steps == 0) for m in ic.MELTS)


def test_surface_store_without_a_bed(tmp_path):
    """A HEALPix store with the top layer only and no depth: a run with ``grounding: false``, and
    a refusal otherwise.  Mutant: the check of the bed left out -> red."""
    case = _surface_case(tmp_path, three_d=False, layout="healpix", depth_variable=False)
    t = _surface_run(tmp_path, case=case, berg={"grounding": False})
    assert (t["status"] == SURFACED).all() and t["berg_melt_basal"][:, -1].all()
    assert not t["berg_n_no_bed"].any()
    cfg = ic.berg_config(tmp_path, case[0], [row(LON0, LAT0, 1500, 1000, 250)], case[1],
                         dt=6 * HOUR, n_steps=2, output="new.nc")
    assert refusal(cfg).startswith("modules.iceberg: grounding needs the bed depth and the mesh "
                                   "has none")


def test_cut_levels(tmp_path):
    """``mode.max_levels: 6`` reads down to 200 m.  A draft of 180 m needs no more for the averages
    over the draft, and one of 140 m no more for the temperature at the keel either, which lies
    between the middles of two layers (75 and 150 m): both give the bytes of the run with all
    levels.  The temperature at 180 m needs the layer below 200 m (middle 300 m), so that run is
    refused.

    Mutants: the deepest layer that was read left out of the mean -> red; the keel compared with
    the last interface only -> red (no refusal, the temperature of 150 m taken for that of
    180 m)."""
    sea, streams = _drifting(tmp_path, "node", days=3,
                             temp=np.array([1.0, 0.8, 0.6, 0.4, 0.2, 9.0]))

    def run(draft, output, cut, **berg):
        cfg = ic.berg_config(tmp_path, sea, [row(LON0, LAT0, 1500, 1000, draft / RATIO)], streams,
                             dt=6 * HOUR, n_steps=12, output=output, berg=berg,
                             mode={"max_levels": 6} if cut else {})
        return cfg if output.startswith("new") else ic.run(cfg)
    for draft, berg in ((140.0, {}), (180.0, {"basal_level": "surface"})):
        whole, cut = (run(draft, f"out{draft}{c}.nc", c, **berg) for c in (False, True))
        for name in whole:
            if name not in ("log", "warnings"):
                assert_bitwise(cut[name], whole[name], f"{draft}: {name}")
        assert whole["berg_melt_basal"][0, -1] > 0
    assert refusal(run(180.0, "new.nc", True)) == (
        "modules.iceberg: mode.max_levels 6 ends at 200 m and the deepest keel is at 180.0 m, "
        "whose temperature is taken between the middles of two layers (basal_level: keel); valid: "
        "no max_levels")


def test_erosion_with_and_without_an_ice_stream(tmp_path):
    """``lock: false``: without an ice stream the waves erode as in open water and ``kelp info``
    says so; with one the ice of 70 % at the end of the step damps them and moves nothing.

    Mutant: the concentration not read with ``lock: false`` -> red."""
    sea, streams = _drifting(tmp_path, "node", days=1, conc=0.7, volume=2.0)
    note = "modules.iceberg:   no ice stream: erosion as in open water"
    out = {}
    for name, chosen in (("open", {"atmos": streams["atmos"]}), ("ice", streams)):
        cfg = ic.berg_config(tmp_path, sea, [row(LON0, LAT0, 1500, 1000, 100)], chosen, dt=6 * HOUR,
                             n_steps=2, output=f"out_{name}.nc", berg={"lock": False})
        assert (note in info(cfg)) is (name == "open")
        out[name] = t = ic.run(cfg)
        speed = math.hypot(10.0 - 0.30, 3.0 + 0.15)
        lost = 0.25 * (side(1.0) + waves(1.0, speed, 0.7 if name == "ice" else 0.0))
        assert t["berg_length"][0, 0] == pytest.approx(1500.0 - lost, abs=1e-9)
    for name in ("lon", "lat"):
        assert (out["open"][name][0, 0] == out["ice"][name][0, 0]).all()
    assert out["open"]["berg_melt_erosion"][0, -1] > 1.2 * out["ice"]["berg_melt_erosion"][0, -1]


def test_melt_above_the_freezing_point(tmp_path):
    """``side_melt: rackow2017`` with ``basal_gate: none`` over a surface below its freezing point: the
    sides melt with the mean temperature above the freezing point of the mean salinity at half the
    draft (70 m), the base melts with the temperature at the keel, and the waves with that of the
    surface.

    Mutants: the salinity not read without the gate -> red; the freezing point at the surface ->
    red."""
    temp = np.array([-1.9, -1.5, 0.5, 1.5, 2.0, 2.0])
    salt = np.array([33.0, 33.5, 34.0, 34.6, 34.7, 34.7])
    sea, streams = _drifting(tmp_path, "node", days=1, temp=temp, salt=salt)
    parts = np.array([10.0, 15.0, 25.0, 20.0]) / 70.0
    t_mean, s_mean = parts @ temp[:4], parts @ salt[:4]
    drive = t_mean - freezing(s_mean, 35.0)
    # the keel at 70 m lies between the middles of the layers at 37.5 and 75 m
    keel = temp[2] + (70.0 - 37.5) / 37.5 * (temp[3] - temp[2])
    assert temp[0] < freezing(salt[0], 0.0) and drive > 1.0
    t = ic.run(ic.berg_config(tmp_path, sea, [row(LON0, LAT0, 1500, 1000, H_70)], streams,
                              dt=6 * HOUR, n_steps=2,
                              berg={"side_melt": "rackow2017", "basal_gate": "none"}))
    past = math.hypot(t["vel_u"][0, 0] - KEEL_70, t["vel_v"][0, 0] + 0.5 * KEEL_70)
    assert H_70 - t["berg_thickness"][0, 0] == pytest.approx(basal(past, keel, 1500.0) / 4,
                                                             abs=1e-10)
    lost = 0.25 * (side(drive) + waves(-1.9, math.hypot(9.7, 3.15)))
    assert 1500.0 - t["berg_length"][0, 0] == pytest.approx(lost, abs=1e-9)
    assert not t["berg_n_no_water"].any()


def test_monthly_currents(tmp_path):
    """``decay: false`` reads the current alone; one record per month gives a warning that names the
    key of the ocean.  Mutant: the interval of the temperature checked only -> red."""
    recs = np.arange(4.0) * 30.0
    sea = ic.ocean(tmp_path, days=recs)
    cfg = ic.berg_config(tmp_path, sea, [row(LON0, LAT0, 1500, 1000, 100)],
                         {"atmos": calm(tmp_path, np.arange(0.0, 91.0, 0.25))}, dt=DAY, n_steps=30,
                         berg={"decay": False})
    (text,) = interval_warnings(cfg)
    assert text.startswith("modules.iceberg: ") and "data.ncinput: role u:" in text
    assert text.endswith(long_interval("iceberg", "ocean_max_interval_d", 86400))


def test_a_step_of_five_days(tmp_path):
    """Steady water, wind and warmth: the way and the melt of thirty days in steps of five days are
    those in steps of six hours to 2 %, and the mass account closes.  Mutant: the long step refused,
    or cut to a day -> red."""
    out = {}
    for dt, n in ((6 * HOUR, 120), (5 * DAY, 6)):
        tmp = tmp_path / f"dt{int(dt)}"
        days = np.arange(4.0) * 10.0
        sea = ic.ocean(tmp, days=days)
        cfg = ic.berg_config(tmp, sea, [row(LON0, LAT0, 1500, 1000, 100)],
                             {"atmos": calm(tmp, days)}, dt=dt, n_steps=n)
        t = ic.run(cfg)
        assert any("is longer than a day: a step" in w for w in t["warnings"]) == (dt > DAY)
        out[dt] = {k: float(t[k][0, -1]) for k in ("lon", "lat", "berg_mass", "berg_thickness")}
    a, b = out[6 * HOUR], out[5 * DAY]
    print(a, b)
    full = 850.0 * 1500 * 1000 * 100
    assert b["berg_mass"] < full
    assert full - b["berg_mass"] == pytest.approx(full - a["berg_mass"], rel=0.02)
    assert b["lon"] - LON0 == pytest.approx(a["lon"] - LON0, rel=0.02)


# ---------------------------------------------------------------------------
# what a run says
# ---------------------------------------------------------------------------

def test_missing_wind(tmp_path):
    """Without a wind a berg drifts with the current alone, the waves of the current's own speed
    erode it, and each such step is counted.  A run of one step warns; so does one in which 5 of 240
    berg steps have no wind, not one with 2 of 240 (the limit is 1 %).

    Mutants: the counters of the first step of a job left out of the warning -> red; a limit of
    3 % -> red."""
    sea = ic.ocean(tmp_path, days=np.arange(5.0), u=SHEAR)
    text = ("modules.iceberg: {} of the berg steps of this job had no usable wind (no wind drift "
            "and too little erosion); berg_n_no_wind has the steps per berg")

    def run(name, n_steps, seeds, missing):
        folder = tmp_path / name
        folder.mkdir()
        t = ic.run(ic.berg_config(folder, sea, seeds, {"atmos": ic.wind(
            folder, np.arange(0.0, 4.1, 0.25), 9.0, 0.0, missing=missing)}, dt=6 * HOUR,
            n_steps=n_steps))
        return t, [w for w in t["warnings"] if "modules.iceberg" in w]
    t, said = run("one", 1, [row(LON0, LAT0, 1000, 800, H_70)], lambda d, lon, lat: lon > -500)
    assert said == [text.format("100%")] and t["berg_n_no_wind"].tolist() == [1]
    assert t["vel_u"][0, 0] == pytest.approx(MEAN_70, abs=1e-12) and abs(t["vel_v"][0, 0]) < 1e-15
    assert 1000.0 - t["berg_length"][0, 0] == pytest.approx(
        0.25 * (side(1.0) + waves(1.0, 0.30)), abs=1e-10)
    # twenty bergs over twelve steps; the first starts in the west, where the wind is missing at the
    # first records
    seeds = [row(LON0 - 3.2 if i == 0 else LON0 + 0.05 * i, LAT0 + 0.1 * (i % 9), 1000, 800, H_70)
             for i in range(20)]
    for steps, want in ((2, []), (5, [text.format("2%")])):
        t, said = run(str(steps), 12, seeds, lambda d, lon, lat: (lon < LON0 - 1)
                      & (d < 0.25 * steps - 0.1))
        assert t["berg_n_no_wind"].tolist() == [steps] + [0] * 19
        assert said == want


# ---------------------------------------------------------------------------
# breakup
# ---------------------------------------------------------------------------

def test_breakup_in_a_run(tmp_path):
    """200 bergs of 40 km x 30 km x 250 m, without melt, ice or lock, four steps of 6 h: the pieces
    of each berg in each step are the Poisson number (mean 1) drawn for its number and the global
    step, and the mass broken off follows from the length that is left.  Half of the bergs are
    released at step 2 and lose pieces in that step.  The run is cut after step 2 into two jobs.

    Mutant: the step of the job in place of the global step in the draw -> red."""
    n, steps, width, thick = 200, 4, 30000.0, 250.0
    sea = ic.ocean(tmp_path, days=np.arange(3.0), u=0.1)
    streams = {"atmos": calm(tmp_path, np.arange(0.0, 2.1, 0.25))}
    first = np.where(np.arange(n) < n // 2, 0, 2)
    seeds = [row(LON0 - 0.5 + 0.005 * i, LAT0, 40000, width, thick, release=6 * HOUR * first[i])
             for i in range(n)]
    cfg = ic.berg_config(tmp_path, sea, seeds, streams, dt=6 * HOUR, n_steps=steps,
                         output="out.zarr", berg={**ic.BREAK, "decay": False, "lock": False})
    codes = []
    oc.quietly(lambda: codes.extend(rh.jobs(cfg, (2,))))
    assert codes == [75, 0]
    t = ic.read(tmp_path / "out.zarr")
    ic.check_every_record(t)

    # England et al. (2020): the length of a piece; nu = 0.3, E = 1e8 Pa
    piece = (math.pi / (2.0 * math.sqrt(2.0))
             * (1e8 / (12.0 * (1.0 - 0.3 ** 2) * 9.81 * 1025.0)) ** 0.25 * thick ** 0.75)
    code = ops.comp_code(0, 1, 41)
    total = 0
    for i in range(n):
        length, q0 = 40000.0, int(t["berg_q0"][i])
        volume = 40000.0 * width * thick
        left = q0
        for g in range(int(first[i]), steps):
            k = berg._poisson(ops.rng_uniform01(7, 0, i, g, code), 1.0)
            total += int(k)
            length -= k * (3.0 * piece * piece / width)
            if k:
                left = int(round(q0 * (length * width * thick / volume)))
            assert t["berg_calved"][i, g] == q0 - left, (i, g)
    assert t["berg_calved"][n // 2:, 2].any()
    lost = (40000.0 - t["berg_length"][:, -1]) / (3.0 * piece * piece / width)
    assert int(np.rint(lost).sum()) == total > n


def test_breaks_only_in_open_water(tmp_path):
    """Of the two large bergs beside the fleet, the one in ice of 0.95 loses no piece in two days,
    the one in ice of 0.1 does.

    Mutant: the ice concentration not read by the breakup -> red."""
    cfg = ic.fleet(tmp_path, berg=ic.BREAK, seeds=ic.FLEET + ic.BIG, days=2,
                   change=lambda doc: doc["time"].update(n_steps=8))[0]
    t = ic.run(cfg)
    assert (t["lon"][-2] > -51.5).all() and (t["lon"][-1] < -51.5).all()
    assert t["berg_calved"][-2, -1] > 0 and not t["berg_calved"][-1].any()


@pytest.mark.parametrize("breakup,layout", [("england2020", "healpix"), ("huth2022", "node")])
def test_breakup_in_2d(tmp_path, breakup, layout):
    """The two large bergs on the surface layer alone for four days: pieces break off, and in
    every record the mass, the melt and the mass broken off add up to the release in quanta
    (``check_every_record``).

    Mutant: the mass broken off not taken from ``berg_mass`` -> red."""
    sea, streams = _drifting(tmp_path, layout, days=4, three_d=False, temp=4.0)
    t = ic.run(ic.berg_config(tmp_path, sea, ic.BIG, streams, dt=6 * HOUR, n_steps=16,
                              berg={"breakup": breakup}))
    assert (t["berg_calved"][:, -1] > 0).all() and (sum(t[m][:, -1] for m in ic.MELTS) > 0).all()


def test_seed_of_the_breakup(tmp_path):
    """Without ``seed`` the pieces are drawn with ``numerics.diffusion.seed``.

    Mutant: 0 in place of the diffusion seed -> red."""
    sea, streams = _drifting(tmp_path, "node", days=2, temp=1.0)

    def pieces(name, diffusion_seed, **seed):
        return ic.run(ic.berg_config(
            tmp_path / name, sea, ic.BIG, streams, dt=6 * HOUR, n_steps=8,
            numerics={"diffusion": {"enabled": False, "seed": diffusion_seed}},
            berg={"breakup": "england2020", **seed}))
    taken, written, other = pieces("a", 11), pieces("b", 0, seed=11), pieces("c", 12)
    assert taken["berg_calved"].any()
    for name in set(taken) - {"log", "warnings"}:
        assert_bitwise(taken[name], written[name], name)
    assert not np.array_equal(taken["berg_calved"], other["berg_calved"])


def info(cfg) -> str:
    """What ``kelp info`` prints about ``cfg``."""
    from tests._oil_case import kelp
    code, text = kelp("info", cfg)
    assert code == 0, text
    return text


def refusal(cfg) -> str:
    """The refusal of the run, that of ``kelp info`` word for word, with no output written."""
    with pytest.raises(ValueError) as exc:
        ic.launch(cfg)
    text = str(exc.value)
    assert info_error(cfg) == text
    assert not list(cfg.parent.glob("new*"))
    return text
