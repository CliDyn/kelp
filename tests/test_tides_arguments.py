"""The time factors of the tidal constituents: arguments and nodal corrections."""
import datetime as dt

import numpy as np
import pytest

from kelp.numerics.tides import CONSTITUENTS, time_factors

NAMES = ("m2", "s2", "n2", "k2", "k1", "o1", "p1", "q1", "m4", "mn4", "ms4", "2n2", "mu2", "nu2", "l2",
         "t2", "mf", "mm")

# degrees per hour, Schureman (1958), Table 2
SPEEDS = {"m2": 28.9841042, "s2": 30.0, "n2": 28.4397295, "k2": 30.0821373, "k1": 15.0410686,
          "o1": 13.9430356, "p1": 14.9589314, "q1": 13.3986609, "m4": 57.9682084,
          "mn4": 57.4238337, "ms4": 58.9841042, "2n2": 27.8953548, "mu2": 27.9682084,
          "nu2": 28.5125831, "l2": 29.5284789, "t2": 29.9589333, "mf": 1.0980331, "mm": 0.5443747}

# f and V + u (degrees) of an independent program: pyTMD 3.1.0, constituents.arguments with the
# corrections "FES" (the formulas of Schureman 1958), no difference between UT and TT
REFERENCE = {
    dt.datetime(2000, 1, 1, 12): {
        "m2": (1.021709, 122.5589), "s2": (1.0, 0.0), "n2": (1.021709, 347.5957),
        "k2": (0.854059, 185.7719), "k1": (0.943619, 182.5541), "o1": (0.907989, 303.9681),
        "p1": (1.0, 169.5337), "q1": (0.907989, 169.0049), "m4": (1.043890, 245.1178),
        "2n2": (1.021709, 212.6325), "mu2": (1.021709, 246.8585), "nu2": (1.021709, 21.8217),
        "l2": (1.198011, 71.7474), "t2": (1.000000, 2.4737), "mn4": (1.043890, 110.1546),
        "ms4": (1.021709, 122.5589), "mf": (0.806647, 54.6228), "mm": (1.074244, 134.9632)},
    dt.datetime(2010, 7, 2, 3, 20): {
        "m2": (0.992439, 332.1534), "s2": (1.0, 100.0), "n2": (0.992439, 137.6601),
        "k2": (1.076195, 317.2249), "k1": (1.037560, 248.4117), "o1": (1.060175, 80.1070),
        "p1": (1.0, 219.9320), "q1": (1.060175, 245.6137), "m4": (0.984935, 304.3068),
        "2n2": (0.992439, 303.1667), "mu2": (0.992439, 202.2118), "nu2": (0.992439, 36.7051),
        "l2": (0.779017, 359.7321), "t2": (1.000000, 283.0525), "mn4": (0.984935, 109.8135),
        "ms4": (0.992439, 72.1534), "mf": (1.132141, 351.9394), "mm": (0.971948, 194.4933)},
    dt.datetime(1965, 3, 5, 18): {
        "m2": (0.992813, 108.7629), "s2": (1.0, 180.0), "n2": (0.992813, 197.2427),
        "k2": (1.073211, 129.4166), "k1": (1.036486, 334.9046), "o1": (1.058438, 137.5112),
        "p1": (1.0, 196.7217), "q1": (1.058438, 225.9910), "m4": (0.985678, 217.5257),
        "2n2": (0.992813, 285.7225), "mu2": (0.992813, 39.6250), "nu2": (0.992813, 311.1452),
        "l2": (1.280563, 202.7068), "t2": (1.000000, 119.0630), "mn4": (0.985678, 306.0056),
        "ms4": (0.992813, 288.7629), "mf": (1.128010, 13.7404), "mm": (0.973246, 271.5202)},
    dt.datetime(2026, 1, 8, 0, 30): {
        "m2": (0.965044, 269.8972), "s2": (1.0, 15.0), "n2": (0.965044, 171.5007),
        "k2": (1.300850, 235.2866), "k1": (1.108557, 27.4996), "o1": (1.175771, 241.4323),
        "p1": (1.0, 349.9135), "q1": (1.175771, 143.0358), "m4": (0.931310, 179.7944),
        "2n2": (0.965044, 73.1043), "mu2": (0.965044, 164.1207), "nu2": (0.965044, 262.5172),
        "l2": (1.236970, 175.0845), "t2": (1.000000, 10.8008), "mn4": (0.931310, 81.3980),
        "ms4": (0.965044, 284.8972), "mf": (1.432016, 327.0326), "mm": (0.877703, 98.3965)},
}


def days(date):
    return (date - dt.datetime(2000, 1, 1, 12)).total_seconds() / 86400.0


def test_the_table_holds_the_constituents():
    assert set(NAMES) == set(CONSTITUENTS)


@pytest.mark.parametrize("date", list(REFERENCE), ids=lambda d: d.strftime("%Y-%m-%d"))
def test_factors_against_an_independent_program(date):
    got = time_factors(NAMES, days(date))
    for name, z in zip(NAMES, got):
        f, angle = REFERENCE[date][name]
        assert abs(z) == pytest.approx(f, abs=2e-4), name
        off = (np.degrees(np.angle(z)) - angle + 180.0) % 360.0 - 180.0
        assert abs(off) < 0.03, (name, off)


@pytest.mark.parametrize("name", NAMES)
def test_speed(name):
    """The speed of the table and the turn of the factor in an hour (the nodal angle moves by less
    than 3e-3 degrees in it, most for l2, which follows the perigee)."""
    assert CONSTITUENTS[name].speed == pytest.approx(SPEEDS[name], abs=2e-7)
    a, b = (time_factors((name,), 3000.0 + h / 24.0)[0] for h in (0.0, 1.0))
    assert np.degrees(np.angle(b / a)) == pytest.approx(SPEEDS[name], abs=3e-3)


def test_range_of_the_nodal_factor():
    t = np.arange(0.0, 6800.0, 20.0)
    f = np.abs([time_factors(NAMES, x) for x in t])
    low_high = dict(zip(NAMES, zip(f.min(axis=0), f.max(axis=0))))
    for name, (low, high) in {"m2": (0.963, 1.038), "k1": (0.882, 1.113), "o1": (0.806, 1.183),
                              "k2": (0.748, 1.317), "s2": (1.0, 1.0)}.items():
        assert low_high[name] == pytest.approx((low, high), abs=3e-3), name


def test_order_and_choice_of_names():
    a = time_factors(("k1", "m2"), 1234.5)
    b = time_factors(NAMES, 1234.5)
    assert a.dtype == np.complex128 and a.shape == (2,)
    assert a[0] == b[NAMES.index("k1")] and a[1] == b[NAMES.index("m2")]
