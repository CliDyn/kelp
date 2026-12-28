"""Oil records: the fields read from an ``adios_db`` JSON file, the numbers derived from them, the
refusals, and the path and the hash of the file in a run.

The oils are invented (``tests/_oil_records.py``).  Their expected numbers were worked out apart
from the reader, by an implementation of the published rules of ``adios_db`` 1.2.7 on the same
measurements written in SI units and degC.

Each test names the mutants of the source that turn it red.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import warnings
from pathlib import Path

import numpy as np
import pytest
import yaml

from kelp.core.config import load_config
from kelp.engine import registry
from kelp.modules.oil import Oil
from kelp.modules.oil_record import UNIT_FACTORS, read_record
from tests import _oil_records as rec
from tests import _oil_reference as ref
from tests import _surface_drift_synth as sd
from tests._info_refusal import info_error, refusal

VALUES = ("rho_a", "rho_b", "nu_a", "nu_k", "rho15", "mu15", "sigma_ow", "y_max", "f_bull",
          "pour_c", "pct_d")
#: the values of :data:`VALUES`, then the sources of the tension, ``y_max`` and ``f_bull``
WANT = {
    "medium.json": (1082.40772, -0.684008529, 2.67116408e-13, 5498.71537, 885.315385,
                    0.0458525183, 0.0235, 0.9, 0.184754024, -11.5, 18.0,
                    "oil-seawater", "correlation", "correlation"),
    "bitumen.json": (1146.83237, -0.557692308, 3.40550155e-16, 8917.99887, 986.1, 9.27148001,
                     0.0285, 0.402801312, 0.04, 8.5, 5.0,
                     "oil-water", "correlation", "correlation"),
    "light.json": (1029.49242, -0.705, 5.57966763e-11, 3409.72517, 826.44, 0.00635178702,
                   0.02907594, 0.81, 0.19, -21.0, 31.0, "correlation", "emulsion", "emulsion"),
    "diesel.json": (1041.52717, -0.67, 2.11986857e-10, 2968.58917, 848.9, 0.00536252722, 0.0175,
                    0.0, 1.0, -12.0, 0.0, "oil-seawater", "product_type", "product_type"),
    "residual.json": (1161.5475, -0.65, 6.99045588e-15, 7922.15507, 974.25, 5.93342041,
                      0.03524634, 0.0, 1.0, 3.0, 2.8,
                      "correlation", "product_type", "product_type"),
    "condensate.json": (991.686833, -0.89, 1.92879494e-08, 1159.70054, 735.2, 0.000793544497,
                        0.02403678, 0.0, 1.0, -62.0, 100.0,
                        "correlation", "product_type", "product_type"),
    "metals.json": (997.853333, -0.8, 5.25952387e-09, 1754.63494, 767.0, 0.00177949151,
                    0.02550225, 0.9, 0.151635181, -30.0, 53.6842105,
                    "correlation", "correlation", "correlation"),
}
FIX_FIT = "or rho_kgm3, mu_pas and sigma_ow without a record"


@pytest.fixture(autouse=True)
def _folder(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path_factory.mktemp("generated")))


def refused(call, *args, **kw) -> str:
    with pytest.raises(ValueError) as exc:
        call(*args, **kw)
    return str(exc.value)


def densities(*rows, unit="kg/m^3"):
    return rec._table("density", unit, rows)


def viscosities(*rows, unit="cSt"):
    return rec._table("viscosity", unit, rows)


def tensions(*rows, t_unit="C"):
    return rec._table("tension", "N/m", rows, t_unit)


# ---------------------------------------------------------------------------
# the derived numbers
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", WANT)
def test_invented_records(tmp_path, name):
    """The eleven numbers of each oil to 8 digits, and the sources of three of them.  The
    oils give their densities, viscosities, tensions, temperatures and fractions in every unit the
    reader takes, and the pour point as a value or as an upper bound.

    Mutants: a factor of a unit changed -> red; the density at 15 degC from the line -> red; the
    viscosity fitted over T in degC -> red; the emulsions of the first sub-sample only -> red
    (light); an upper bound of the pour point not read -> red."""
    raw = rec.OILS[name]
    if name == "light.json":
        bound = {"measurement": {"min_value": None, "max_value": -21.0, "unit": "C"}}
        raw = rec.changed(name, pour_point=bound)
    path = rec.write(tmp_path, raw, name)
    got = read_record(path)
    want = WANT[name]
    for key, value in zip(VALUES, want):
        np.testing.assert_allclose(getattr(got, key), value, rtol=2e-8, atol=1e-12, err_msg=key)
    assert (got.sigma_ow_source, got.y_max_source, got.f_bull_source) == want[len(VALUES):]
    assert (got.name, got.product_type, got.api) == (
        name, raw["metadata"]["product_type"], raw["metadata"]["API"])
    assert got.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert got.cuts_type.lower() == "mass fraction"


def test_every_unit_is_used():
    """The oils above use a unit of every factor of :data:`UNIT_FACTORS` (its other spellings:
    :func:`test_spellings_of_one_unit`): a changed factor cannot pass."""
    def units(node):
        if isinstance(node, dict):
            if "unit" in node:
                yield node["unit"]
            node = list(node.values())
        if isinstance(node, list):
            for item in node:
                yield from units(item)
    used = set(units(list(rec.OILS.values())))
    assert {"C", "K", "F"} <= used
    for quantity, factors in UNIT_FACTORS.items():
        assert {factors[unit] for unit in used if unit in factors} >= set(factors.values()), quantity


#: an oil with a viscosity of 0.04 Pa s, and one of 1000 Pa s, at 15 degC
_THIN = dict(densities=densities((800.0, 5.0), (800.0, 15.0), (800.0, 25.0)),
             kinematic_viscosities=viscosities((100.0, 5.0), (50.0, 15.0), (25.0, 25.0)))
_STIFF = {**_THIN, "dynamic_viscosities": None,
          "kinematic_viscosities": viscosities((1.0, 15.0), (0.1, 40.0), unit="m^2/s"),
          "densities": densities((1000.0, 15.0), (1000.0, 40.0))}


def _emulsions(*rows):
    """Sub-samples with one emulsion each: ``(fraction evaporated, stability, water)``."""
    raw = rec.record(densities=[], emulsions=rows)
    return [rec.OILS["medium.json"]["sub_samples"][0]] + raw["sub_samples"][1:]


def _oil(product_type="Crude Oil NOS", api=30.0, asphaltenes=None, metals=(), emulsions=(),
         **physical):
    sara = None if asphaltenes is None else {"asphaltenes": {"value": asphaltenes,
                                                             "unit": "fraction"}}
    bulk = [{"name": name, "measurement": {"value": value, "unit": "ppm"}}
            for name, value in metals]
    raw = rec.changed(sub_samples=_emulsions(*emulsions), product_type=product_type, API=api)
    fresh = raw["sub_samples"][0] = {**raw["sub_samples"][0], "SARA": sara,
                                     "bulk_composition": bulk}
    fresh["physical_properties"] = {**fresh["physical_properties"], **physical}
    return raw


STAB = ((0.12, "Stable", 0.8), (0.30, "Mesostable", 0.7), (0.05, "Unknown stability", 0.9))


@pytest.mark.parametrize("oil, want, source", [
    (dict(asphaltenes=0.05, emulsions=STAB), 0.12, "emulsion"),
    (dict(product_type="Distillate Fuel Oil", asphaltenes=0.05), 1.0, "product_type"),
    (dict(asphaltenes=0.05, metals=(("Nickel", 10.0), ("vanadium", 6.0))), 0.042595,
     "correlation"),
    (dict(asphaltenes=0.05, metals=(("nickel", 10.0), ("vanadium", 5.0))), 0.194095,
     "correlation"),
    (dict(asphaltenes=0.05, metals=(("nickel", 20.0),)), 0.194095, "correlation"),
    (dict(api=20.0, asphaltenes=0.0), 0.050241, "correlation"),
    (dict(api=55.0), 0.318614, "correlation"),
    (dict(product_type="Bitumen Blend"), 0.106578, "correlation"),
    (dict(emulsions=((0.05, "Entrained", 0.8),)), 0.106578, "correlation"),
], ids=["stable", "no crude", "metals above 15", "metals at 15", "nickel alone", "API < 26",
        "API > 50", "middle API", "entrained"])
def test_onset_of_the_emulsion(tmp_path, oil, want, source):
    """``f_bull``: the smallest fraction of a stable or mesostable emulsion, 1 for an oil that is no
    crude, else the correlations with the metals, the asphaltenes and the API gravity.

    Mutants: the metals' limit ``>= 15`` -> red; the largest measured fraction -> red; an entrained
    emulsion counted -> red."""
    got = read_record(rec.write(tmp_path, _oil(**oil)))
    assert (round(got.f_bull, 6), got.f_bull_source) == (want, source)


@pytest.mark.parametrize("oil, want, source", [
    (dict(emulsions=STAB, **_STIFF), 0.8, "emulsion"),
    (dict(emulsions=((None, "Entrained", 0.6),), **_STIFF), 0.6, "emulsion"),
    (dict(emulsions=((0.05, "Unknown stability", 0.5),), **_THIN), 0.9, "correlation"),
    (_THIN, 0.9, "correlation"),
    (_STIFF, 0.0, "correlation"),
    (dict(product_type="Residual Fuel Oil", **_THIN), 0.0, "product_type"),
], ids=["stable", "entrained", "unknown stability", "thin", "stiff", "no crude"])
def test_largest_water_content(tmp_path, oil, want, source):
    """``y_max``: the largest measured water content of an emulsion of known stability, whatever has
    evaporated; for crude oil 0.9 up to 0.05 Pa s at 15 degC, less above, and never below 0
    (the correlation gives -0.042812 at 1000 Pa s); 0 for other products.

    Mutants: not clipped at 0 -> red (stiff); an emulsion of unknown stability counted -> red."""
    oil = {**oil, "emulsions": [(gone if gone is not None else 0.0, s, w)
                                for gone, s, w in oil.get("emulsions", ())]}
    raw = _oil(**oil)
    if want == 0.6:                                # the record does not say what has evaporated
        del raw["sub_samples"][1]["metadata"]["fraction_evaporated"]
    got = read_record(rec.write(tmp_path, raw))
    assert (got.y_max, got.y_max_source) == (pytest.approx(want, abs=1e-12), source)
    if want == 0.0:
        assert got.y_max == 0.0


def test_viscosity_limit_of_the_correlation(tmp_path):
    """At 0.05 Pa s the correlation starts from 0.9 and falls above it, to 0.9 - 0.0952 ln 2 at 0.1.

    Mutant: the limit at 0.1 Pa s -> red."""
    for nu, want in ((50.0, 0.9), (80.0, 0.855256), (100.0, 0.834012)):
        oil = _oil(densities=densities((1000.0, 5.0), (1000.0, 25.0)),
                   kinematic_viscosities=viscosities(*_through(nu)))
        got = read_record(rec.write(tmp_path, oil))
        np.testing.assert_allclose(got.mu15, nu * 1e-3, rtol=1e-9)
        assert round(got.y_max, 6) == want


def _through(nu):
    """Two viscosities (cSt) at 5 and 25 degC on a line of ``ln nu`` over ``1/T`` through ``nu`` at
    15 degC."""
    x5, x15, x25 = (1.0 / (t + 273.15) for t in (5.0, 15.0, 25.0))
    return ((nu * np.exp(5000.0 * (x5 - x15)), 5.0), (nu * np.exp(5000.0 * (x25 - x15)), 25.0))


@pytest.mark.parametrize("sea, water, want", [
    (tensions((0.03, 20.0), (0.02, 10.0)), tensions((0.05, 15.0)), 0.02),
    (tensions((0.03, 293.15), (0.02, 283.15), t_unit="K"), None, 0.02),
    (tensions((0.03, 62.6), (0.02, 55.4), t_unit="F"), None, 0.02),
    (tensions((0.03, 65.0), (0.02, 53.0), t_unit="F"), None, 0.02),
    (tensions((0.025, 0.0)), tensions((0.05, 15.0)), 0.025),
    (None, tensions((0.05, 20.0), (0.04, 0.0)), 0.05),
    (None, None, 0.031287),
], ids=["tie", "tie in K", "tie in F", "tie around 59 F", "seawater first", "water", "API"])
def test_interfacial_tension(tmp_path, sea, water, want):
    """``sigma_ow``: against seawater nearest to 15 degC, a tie going to the lower temperature
    in every unit; else against water; else from the API gravity.

    Mutants: the tie to the higher temperature -> red; the distances compared unrounded -> red
    (53 and 65 degF); the water first -> red."""
    raw = _oil(interfacial_tension_seawater=sea, interfacial_tension_water=water)
    assert read_record(rec.write(tmp_path, raw)).sigma_ow == pytest.approx(want, abs=1e-15)


def test_fahrenheit_is_converted_exactly(tmp_path):
    """Mutant: the converted temperature rounded -> red."""
    raw = rec.changed(pour_point={"measurement": {"value": 40.0, "unit": "F"}})
    assert read_record(rec.write(tmp_path, raw)).pour_c == (40.0 - 32.0) / 1.8


@pytest.mark.parametrize("rows", [
    ((131.0, 2.0), (50.0, 14.0), (56.0, 14.0), (24.8, 27.0)),
    ((131.0, 2.0), (52.5, 14.0), (52.5, 14.0), (24.8, 27.0)),
    ((45.0, 0.0), (30.0, 15.0), (55.0, 15.0), (20.0, 25.0)),
], ids=["two shear rates", "replicates", "one above the colder value"])
def test_viscosities_at_one_temperature(tmp_path, rows):
    """Several viscosities at one temperature are taken: their mean has to fall with temperature,
    the line is fitted through all of them, and the order in the file changes nothing.

    Mutants: neighbours of one temperature compared -> red; the largest value of a temperature
    compared -> red (the third); one value of a temperature fitted -> red."""
    slope, ln_a = np.polyfit([1.0 / (t + 273.15) for _nu, t in rows],
                             np.log([1e-6 * nu for nu, _t in rows]), 1)
    got = [read_record(rec.write(tmp_path, rec.changed(
        kinematic_viscosities=viscosities(*order)))) for order in (rows, rows[::-1])]
    assert (got[0].nu_a, got[0].nu_k) == (got[1].nu_a, got[1].nu_k)
    np.testing.assert_allclose((got[0].nu_a, got[0].nu_k), (np.exp(ln_a), slope), rtol=1e-9)


def test_emulsion_of_the_fresh_oil(tmp_path):
    """An emulsion of the fresh sample without a fraction evaporated is one of the fresh oil.

    Mutant: its fraction unknown -> red."""
    emulsions = {"emulsions": [{"visual_stability": "Stable",
                                "water_content": {"value": 0.8, "unit": "fraction"}}]}
    got = read_record(rec.write(tmp_path, rec.changed(environmental_behavior=emulsions)))
    assert (got.f_bull, got.f_bull_source, got.y_max) == (0.0, "emulsion", 0.8)


def test_emulsion_without_water_content(tmp_path):
    """It gives the onset and no water content.

    Mutant: the missing water content read -> red."""
    raw = _oil(emulsions=((0.12, "Stable", 0.8),), **_THIN)
    del raw["sub_samples"][1]["environmental_behavior"]["emulsions"][0]["water_content"]
    got = read_record(rec.write(tmp_path, raw))
    assert (got.f_bull, got.f_bull_source) == (0.12, "emulsion")
    assert (got.y_max, got.y_max_source) == (0.9, "correlation")


def test_densities_below_15_degc(tmp_path):
    """The density at 15 degC above all measurements goes on from the warmest one with the slope of
    the line.

    Mutant: from the coldest one -> red."""
    raw = rec.changed(densities=densities((900.0, 0.0), (897.0, 2.0), (890.0, 10.0)))
    got = read_record(rec.write(tmp_path, raw))
    np.testing.assert_allclose(got.rho15, 890.0 - 5.0 * 54.0 / 56.0, rtol=1e-12)


@pytest.mark.parametrize("points,rho15", [
    (((885.0, 15.0), (887.0, 15.0), (890.0, 10.0)), 886.0),
    (((890.0, 10.0), (894.0, 10.0), (880.0, 20.0)), 886.0),
], ids=["at 15 degC", "at the end"])
def test_densities_at_one_temperature(tmp_path, points, rho15):
    """Several densities at one temperature count with their mean, whatever the order of the file.

    Mutant: the measurements interpolated as they stand -> red (887 or 885)."""
    for k, order in enumerate((points, points[::-1])):
        raw = rec.changed(densities=densities(*order))
        got = read_record(rec.write(tmp_path / str(k), raw))
        np.testing.assert_allclose(got.rho15, rho15, rtol=1e-12)


def test_onset_of_a_very_light_crude(tmp_path):
    """The part of the onset from the boiling point is at most 0.4: (0.303 + 0.4) / 2 at API 65.

    Mutant: no upper limit -> red."""
    got = read_record(rec.write(tmp_path, _oil(api=65.0)))
    assert got.f_bull == pytest.approx(0.3515, abs=1e-12)


@pytest.mark.parametrize("api", [0.0, -5.0])
def test_api_not_above_zero_where_no_correlation_needs_it(tmp_path, api):
    """A measured emulsion, a product that is no crude or a configured ``f_bull`` need no
    correlation with the API gravity.

    Mutants: refused whatever the product or the emulsions -> red; the configured ``f_bull``
    not handed to the reader -> red."""
    for oil in (dict(emulsions=((0.12, "Stable", 0.8),)),
                dict(product_type="Residual Fuel Oil")):
        read_record(rec.write(tmp_path, _oil(api=api, **oil)))
    path = rec.write(tmp_path, _oil(api=api))
    module = Oil.parse_config({**section(f_bull=0.2), "record": str(path)})
    assert module.record.f_bull is None
    assert module._record_value("f_bull") == (0.2, "configured")


def test_dynamic_viscosity_rule(tmp_path):
    """Three dynamic and two kinematic viscosities: the dynamic ones are used, each over the density
    of the fitted line at its temperature; two and two: the kinematic ones; the list that is not
    used is not read (its unit may be unknown).

    Mutants: the kinematic list whenever there is one -> red; the density at 15 degC for every
    temperature -> red."""
    rho = {0.0: 900.0, 15.0: 890.0, 30.0: 878.0}
    line = np.polyfit([t + 273.15 for t in rho], list(rho.values()), 1)
    mu = {0.0: 80.0, 15.0: 30.0, 30.0: 14.0}
    kinematic = viscosities((900.0, 0.0), (300.0, 30.0))
    common = {"densities": densities(*((r, t) for t, r in rho.items())),
              "kinematic_viscosities": kinematic}

    def fit(points):
        slope, ln_a = np.polyfit([1.0 / (t + 273.15) for t in points],
                                 np.log(list(points.values())), 1)
        return np.exp(ln_a), slope
    three = read_record(rec.write(tmp_path, rec.changed(
        **common, dynamic_viscosities=viscosities(*((m, t) for t, m in mu.items()), unit="cP"))))
    want = fit({t: 1e-3 * m / np.polyval(line, t + 273.15) for t, m in mu.items()})
    np.testing.assert_allclose((three.nu_a, three.nu_k), want, rtol=1e-9)
    two = read_record(rec.write(tmp_path, rec.changed(
        **common, dynamic_viscosities=viscosities((80.0, 0.0), (14.0, 30.0), unit="poise"))))
    np.testing.assert_allclose((two.nu_a, two.nu_k), fit({0.0: 900e-6, 30.0: 300e-6}), rtol=1e-9)


# ---------------------------------------------------------------------------
# what the records of the ADIOS Oil Database are like
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("quantity, same", [
    ("density", {"g/cm^3", "g/cm\u00b3", "g/mL"}),
    ("dynamic viscosity", {"cP", "mPa.s", "mPa s", "mPas"}),
    ("dynamic viscosity", {"Pa.s", "Pa s", "kg/(m s)"}),
    ("fraction", {"fraction", "1"}),
    ("metal", {"ppm", "mg/kg", "\u00b5g/g", "\u03bcg/g"})])
def test_spellings_of_one_unit(quantity, same):
    """The spellings of the database for one unit have one factor."""
    assert len({UNIT_FACTORS[quantity][unit] for unit in same}) == 1


@pytest.mark.parametrize("rho, temp, slope", [
    (850.0, 15.6, -0.9), (874.9, 11.0, -0.9), (875.0, 15.0, -0.8), (920.0, 19.0, -0.8),
    (850.0, 25.0, -0.85), (920.0, 0.0, -0.85)])
def test_density_at_one_temperature(tmp_path, rho, temp, slope):
    """Most records give one density.  The line goes through it with the slope of ``adios_db``:
    -0.9 kg m-3 K-1 below 875 kg m-3 and -0.8 above within 5 K of 15 degC, else -0.85; a second
    value at the same temperature counts with its mean.

    Mutants: the threshold 875 moved by 0.2 -> red; the line through 0 degC -> red."""
    for rows in ([(rho, temp)], [(rho - 1.0, temp), (rho + 1.0, temp)]):
        got = read_record(rec.write(tmp_path, rec.changed(densities=densities(*rows))))
        np.testing.assert_allclose(got.rho_a + got.rho_b * (temp + 273.15), rho, rtol=1e-12)
        np.testing.assert_allclose(got.rho_b, slope, rtol=1e-12)
        np.testing.assert_allclose(got.rho15, rho + slope * (15.0 - temp), rtol=1e-12)
        assert got.rho_b_source == "default"
    assert read_record(rec.write(tmp_path, rec.OILS["medium.json"])).rho_b_source == "densities"


def test_viscosity_at_one_temperature(tmp_path):
    """One viscosity: ``nu = A exp(k/T)`` through it, ``k`` from the density at 15 degC and the
    product type (crude oil: 23.991510744131457 rho15 - 15357.265090333929 K, at least
    148.70771832267968 K).  A product type without such a fit is refused with the way out.

    Mutant: ``k`` from the density at the temperature of the viscosity -> red."""
    one = dict(densities=densities((880.0, 15.0), (873.0, 25.0)), dynamic_viscosities=None,
               kinematic_viscosities=viscosities((40.0, 25.0)))
    got = read_record(rec.write(tmp_path, rec.changed(**one)))
    k = 23.991510744131457 * 880.0 - 15357.265090333929
    np.testing.assert_allclose(got.nu_k, k, rtol=1e-12)
    np.testing.assert_allclose(got.nu_a * np.exp(got.nu_k / 298.15), 40e-6, rtol=1e-12)
    np.testing.assert_allclose(got.mu15, 880.0 * 40e-6 * np.exp(k * (1 / 288.15 - 1 / 298.15)), rtol=1e-12)
    assert got.nu_k_source == "default"
    light = read_record(rec.write(tmp_path, rec.changed(**{**one, "densities": densities((640.0, 15.0))})))
    np.testing.assert_allclose(light.nu_k, 148.70771832267968, rtol=1e-12)
    raw = rec.changed(**one)
    raw["metadata"]["product_type"] = "Other"
    msg = refused(read_record, rec.write(tmp_path, raw))
    assert "viscosities at one temperature only" in msg and "'Other'" in msg and FIX_FIT in msg


def test_measurements_without_a_value(tmp_path):
    """A record without a pour point is read (``pour_c`` nan: nothing is counted), and an entry
    whose value is empty is left out, as is a metal without one."""
    base = read_record(rec.write(tmp_path, rec.OILS["medium.json"]))
    empty = {"measurement": {"unit": "C", "unit_type": "temperature"}}
    for pour in (None, empty):
        assert np.isnan(read_record(rec.write(tmp_path, rec.changed(pour_point=pour))).pour_c)
    low = {"measurement": {"min_value": 9.0, "unit": "C"}}
    assert read_record(rec.write(tmp_path, rec.changed(pour_point=low))).pour_c == 9.0
    raw = rec.changed()
    fresh = raw["sub_samples"][0]
    fresh["SARA"] = {"asphaltenes": {"value": None, "unit": "%"}}
    fresh["physical_properties"].setdefault("interfacial_tension_seawater", []).append(
        {"tension": {"unit": "mN/m"}, "ref_temp": {"value": 15.0, "unit": "C"}})
    fresh.setdefault("bulk_composition", []).insert(
        0, {"name": "Nickel", "measurement": {"value": None, "unit": "ppm"}})
    got = read_record(rec.write(tmp_path, raw))
    assert (got.sigma_ow, got.rho15, got.mu15) == (base.sigma_ow, base.rho15, base.mu15)


# ---------------------------------------------------------------------------
# the refusals
# ---------------------------------------------------------------------------

def _cuts(*rows, kind="mass fraction"):
    return {"type": kind, "cuts": [{"fraction": {"value": f, "unit": "fraction"},
                                    "vapor_temp": {"value": t, "unit": "C"}} for f, t in rows]}


FIX_CUTS = "valid: set oil.pct_d"
REFUSED = {
    "no density": (
        dict(densities=None),
        "no density; valid: a record with a density, " + FIX_FIT),
    "no viscosity": (
        dict(kinematic_viscosities=None, dynamic_viscosities=None),
        "no viscosity; valid: a record with a viscosity, " + FIX_FIT),
    "viscosity not decreasing": (
        dict(kinematic_viscosities=viscosities((20.0, 25.0), (40.0, 0.0), (40.0, 15.0))),
        "the viscosity does not decrease from 0 to 15 degC; valid: a record whose viscosities "
        "decrease with temperature, " + FIX_FIT),
    "mean viscosity not decreasing": (
        dict(kinematic_viscosities=viscosities((52.0, 15.0), (40.0, 0.0), (30.0, 15.0))),
        "the viscosity does not decrease from 0 to 15 degC; valid: a record whose viscosities "
        "decrease with temperature, " + FIX_FIT),
    "viscosity of zero": (
        dict(kinematic_viscosities=viscosities((131.0, 2.0), (0.0, 27.0))),
        "kinematic_viscosities[1].viscosity 0; valid: a viscosity above 0"),
    "negative dynamic viscosity": (
        dict(kinematic_viscosities=None,
             dynamic_viscosities=viscosities((-2.0, 2.0), (20.0, 27.0), unit="Pa.s")),
        "dynamic_viscosities[0].viscosity -2; valid: a viscosity above 0"),
    "fitted density below zero": (
        dict(kinematic_viscosities=None, densities=densities((900.0, 0.0), (100.0, 10.0)),
             dynamic_viscosities=viscosities((200.0, 0.0), (20.0, 30.0), unit="cP")),
        "dynamic_viscosities[1].ref_temp: the fitted density at 30 degC is -1500 kg m-3; valid: "
        "densities whose line is above 0 there"),
    "0 K": (
        dict(interfacial_tension_water=tensions((0.03, 0.0), t_unit="K")),
        "interfacial_tension_water[0].ref_temp.value 0 K; valid: a temperature above absolute "
        "zero"),
    "below absolute zero in F": (
        dict(pour_point={"measurement": {"value": -500.0, "unit": "F"}}),
        "pour_point.measurement.value -500 F; valid: a temperature above absolute zero"),
    "API of zero": (
        dict(API=0.0),
        "metadata.API 0; the correlation for the onset of an emulsion needs an API gravity above "
        "0; valid: set oil.f_bull, or a record with a measured emulsion"),
    "volume cuts": (
        dict(distillation_data=_cuts((0.0, 100.0), (0.5, 200.0), (1.0, 300.0),
                                     kind="Volume Fraction")),
        "the distillation cuts are by volume; Fingas's %D is by mass; " + FIX_CUTS),
    "cuts of no type": (
        dict(distillation_data=_cuts((0.0, 100.0), (1.0, 300.0), kind=None)),
        "distillation_data.type None; valid: mass fraction, or set oil.pct_d"),
    "no cuts": (dict(distillation_data=None), "no distillation cuts; " + FIX_CUTS),
    "cuts above": (
        dict(distillation_data=_cuts((0.1, 190.0), (0.5, 250.0), (1.0, 300.0))),
        "180 degC lies below the first distillation cut (190 degC); " + FIX_CUTS),
    "cuts below": (
        dict(distillation_data=_cuts((0.0, 50.0), (0.5, 100.0), (0.9, 150.0))),
        "180 degC lies above the last distillation cut (150 degC); " + FIX_CUTS),
    "density unit": (
        dict(densities=densities((886.0, 14.0)) + densities((55.0, 27.0), unit="lb/ft^3")),
        "densities[1].density.unit 'lb/ft^3'; valid: kg/m^3, g/cm^3, g/cm\u00b3, g/mL"),
    "viscosity unit": (
        dict(kinematic_viscosities=viscosities((131.0, 2.0), (24.8, 27.0), unit="SUS")),
        "kinematic_viscosities[0].viscosity.unit 'SUS'; valid: cSt, mm^2/s, m^2/s"),
    "temperature unit": (
        dict(interfacial_tension_water=tensions((0.03, 520.0), t_unit="R")),
        "interfacial_tension_water[0].ref_temp.unit 'R'; valid: C, K, F"),
    "density that is no number": (
        dict(densities=densities(("880", 2.0), (877.1, 27.0))),
        "densities[0].density.value '880'; valid: a finite number"),
    "no API gravity": (dict(API=None), "metadata.API None; valid: a finite number"),
    "no product type": (dict(product_type=None),
                        "metadata.product_type None; valid: the product type of the oil, e.g. "
                        "Crude Oil NOS"),
}


@pytest.mark.parametrize("name", REFUSED)
def test_record_refusals(tmp_path, name):
    """A record the numbers cannot be derived from is refused naming the record, the field and what
    to do.

    Mutants: volume cuts accepted -> red; a line through one temperature -> red; an unknown
    unit taken as the first valid one -> red."""
    change, text = REFUSED[name]
    path = rec.write(tmp_path, rec.changed(**change), "odd.json")
    assert refused(read_record, path) == f"record odd.json: {text}"


@pytest.mark.parametrize("rows, want", [
    (((0.0, 190.0), (0.5, 250.0), (1.0, 300.0)), 0.0),
    (((0.0, 50.0), (0.5, 100.0), (1.0, 150.0)), 100.0),
    (((1.0, 300.0), (0.0, 100.0), (0.5, 200.0)), 40.0),
    (((0.2, 180.0), (1.0, 300.0)), 20.0),
])
def test_distilled_mass(tmp_path, rows, want):
    """The percentage distilled at 180 degC between the cuts, in any order; 0 where nothing has
    distilled at a first cut above it, 100 where everything has at a last cut below it."""
    path = rec.write(tmp_path, rec.changed(distillation_data=_cuts(*rows)))
    assert read_record(path).pct_d == pytest.approx(want, abs=1e-12)


def test_unreadable_files(tmp_path):
    """A missing file, a folder, a file that is no JSON and one that is no JSON object."""
    assert refused(read_record, tmp_path / "none.json") == (
        f"record {tmp_path / 'none.json'}: no such file")
    assert refused(read_record, tmp_path) == f"record {tmp_path}: no such file"
    bad = tmp_path / "bad.json"
    bad.write_text("{")
    assert refused(read_record, bad).startswith("record bad.json: no JSON file (")
    bad.write_text("[]")
    assert refused(read_record, bad) == "record bad.json: the file is no JSON object"


# ---------------------------------------------------------------------------
# the record of a module and of a run
# ---------------------------------------------------------------------------

def section(record="medium.json", **kw):
    """The settings of a slick of the record's oil under the wind of ``atmos``."""
    raw = {"record": str(record), "temp_var": "temp", "salt_var": "salt", "f_max": 0.6,
           "atmos_stream": "atmos", **kw}
    return {k: v for k, v in raw.items() if v is not None}


def test_canonical_configuration(tmp_path, monkeypatch):
    """The canonical configuration names the file and the SHA-256 of its bytes, never the path; the
    folder the file lies in does not change it, one byte of the file does.  A path given to the
    parser directly is taken from the working folder, with ``~`` expanded.

    Mutants: the path in the canonical configuration -> red; the hash of the parsed content -> red
    (a space more)."""
    a, b = rec.write(tmp_path / "a"), rec.write(tmp_path / "b")
    want = Oil.parse_config(section(a)).canonical_config()
    assert want["record"] == "medium.json"
    assert want["record_sha256"] == hashlib.sha256(a.read_bytes()).hexdigest()
    assert want["emulsification"] is True and "pct_d" not in want and "y_max" not in want
    assert Oil.parse_config(section(b)).canonical_config() == want
    b.write_text(b.read_text() + " ")
    other = Oil.parse_config(section(b)).canonical_config()
    assert {k for k in want if want[k] != other[k]} == {"record_sha256"}

    monkeypatch.chdir(tmp_path)
    assert Oil.parse_config(section(Path("a") / "medium.json")).canonical_config() == want
    monkeypatch.setenv("HOME", str(tmp_path / "a"))
    assert Oil.parse_config(section(Path("~") / "medium.json")).canonical_config() == want


def test_cuts_read_only_where_used(tmp_path):
    """With ``pct_d``, MEDSLIK or no evaporation a record is taken whatever its distillation cuts
    are; with the law of Fingas and no ``pct_d`` volume cuts are refused.

    Mutant: the percentage derived whatever ``pct_d`` is -> red."""
    volume = REFUSED["volume cuts"][0]
    path = rec.write(tmp_path, rec.changed(**volume))
    assert refused(Oil.parse_config, section(path)) == (
        "record medium.json: " + REFUSED["volume cuts"][1])
    for change in ({"pct_d": 20}, {"evaporation": "none"},
                   {"evaporation": "medslik", "p0_bar": 0.05, "film_m": 0.02}):
        module = Oil.parse_config(section(path, **change))
        assert module.record.pct_d is None and module.record.cuts_type == "Volume Fraction"


def _main(*argv):
    from kelp.cli.main import main
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out), \
            warnings.catch_warnings():
        warnings.simplefilter("ignore")
        code = main([str(a) for a in argv])
    return code, out.getvalue()


def _run_config(folder, raw, **kw):
    from tests.test_oil_config import _run_config as config
    folder.mkdir(parents=True, exist_ok=True)
    return config(folder, raw, seeds=[(5.0, 5.0), (5.1, 5.0)], **kw)


def _set_record(cfg, value):
    doc = yaml.safe_load(Path(cfg).read_text())
    doc["modules"]["oil"]["record"] = str(value)
    Path(cfg).write_text(yaml.safe_dump(doc))


def test_record_paths(tmp_path, monkeypatch):
    """A record named relative to the folder of the configuration, one with volume cuts and
    ``pct_d: 20``: ``kelp info``, a run and its resumed leg from three other folders find it.  In
    each of the six steps the oil has the density and the viscosity of the reference in water of 10
    degC, the first included, and the store says where they come from.

    Mutants: the percentage derived whatever ``pct_d`` is -> refused -> red; the path of the working
    folder -> red (no such file)."""
    raw = rec.changed(**REFUSED["volume cuts"][0])
    cfg = _run_config(tmp_path / "cfg", section("oils/medium.json", pct_d=20), n_steps=6)
    rec.write(tmp_path / "cfg" / "oils", raw)
    codes = []
    for place, argv in (("one", ("info", cfg)),
                        ("two", ("run", cfg, "--resume", "--stop-every", "3")),
                        ("three", ("run", cfg, "--resume", "--stop-every", "3"))):
        (tmp_path / place).mkdir()
        monkeypatch.chdir(tmp_path / place)
        codes.append(_main(*argv))
    assert [c for c, _ in codes] == [0, 75, 0], codes[-1][1][-2000:]
    line = ("  modules.oil:       record: medium.json (Crude Oil NOS, API 27.4): rho15 885.315 "
            "kg m-3, mu15 0.04585 Pa s, sigma_ow 0.0235 N m-1, Y_max 0.9, F_bull 0.1848, pour "
            "point -11.5 degC, %D 20 (configured)")
    assert line in codes[0][1]
    t, a = sd.traj(cfg.parent / "out.nc"), sd.attrs(cfg.parent / "out.nc")
    f = np.c_[np.zeros(2), t["oil_f_evap"][:, :-1]]        # at the start of each step
    _ok, _t, rho_w, _nu = ref.water_state(10.0, 35.0, 0.0, "eos80", 0.0)
    rho, mu = ref.oil_state(10.0, f, 0.0, rho_w, *WANT["medium.json"][:4])
    assert t["oil_mu"].shape == (2, 6) and (f[:, -1] > 0.1).all()
    np.testing.assert_allclose(t["oil_rho"], rho, rtol=1e-8)
    np.testing.assert_allclose(t["oil_mu"], mu, rtol=1e-7)
    assert (a["oil_form"], a["oil_record"], a["oil_pct_d"], a["oil_pct_d_source"]) == (
        "record", "medium.json", 20.0, "configured")
    np.testing.assert_allclose(a["oil_density_fit"], WANT["medium.json"][:2], rtol=1e-8)


def test_record_hash_and_resume(tmp_path):
    """A resumed run with one byte of the record changed is refused naming the hash; with the first
    bytes back it goes on.

    Mutant: the hash left out of the canonical configuration -> red (the run goes on)."""
    cfg = _run_config(tmp_path / "cfg", section(), n_steps=6)
    path = rec.write(tmp_path / "cfg")
    assert _main("run", cfg, "--resume", "--stop-every", "3")[0] == 75
    first = path.read_bytes()
    path.write_bytes(first + b" ")
    with refusal() as said:
        _main("run", cfg, "--resume")
    text = str(said.value)
    assert "differs from the checkpoint" in text and "modules.oil.config.record_sha256" in text
    path.write_bytes(first)
    assert _main("run", cfg, "--resume")[0] == 0


def test_record_moved_resume_accepted(tmp_path):
    """The same bytes in another folder, the configuration edited to the new path: the run goes
    on.

    Mutant: the path in the canonical configuration -> refused -> red."""
    cfg = _run_config(tmp_path / "cfg", section(), n_steps=6)
    path = rec.write(tmp_path / "cfg")
    assert _main("run", cfg, "--resume", "--stop-every", "3")[0] == 75
    (tmp_path / "moved").mkdir()
    path.rename(tmp_path / "moved" / "medium.json")
    _set_record(cfg, tmp_path / "moved" / "medium.json")
    code, text = _main("run", cfg, "--resume")
    assert code == 0, text[-2000:]
    assert sd.traj(cfg.parent / "out.nc")["oil_mu"].shape == (2, 6)


def test_missing_record_of_a_run(tmp_path):
    """A record that is not there is refused at the load of the configuration and by ``kelp
    info``, with the path looked at; its other refusals carry the prefix of the module too."""
    cfg = _run_config(tmp_path / "cfg", section("none.json"))
    text = f"modules.oil: record {tmp_path / 'cfg' / 'none.json'}: no such file"
    assert refused(load_config, str(cfg)) == text and info_error(cfg) == text
    rec.write(tmp_path / "cfg", rec.changed(**REFUSED["no density"][0]), "none.json")
    assert refused(load_config, str(cfg)) == (
        "modules.oil: record none.json: " + REFUSED["no density"][1])


def test_resolved_configuration_reads_the_record(tmp_path):
    """The resolved module holds the numbers of the record, and its configuration in the run records
    the hash."""
    rec.write(tmp_path / "cfg")
    cfg = _run_config(tmp_path / "cfg", section())
    (module,) = registry.resolve_config(load_config(str(cfg))).modules
    assert module.config["record"] == "medium.json" and len(module.config["record_sha256"]) == 64
