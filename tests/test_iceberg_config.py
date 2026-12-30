"""The iceberg module's configuration, its declarations and its checks before any output.

A setting is refused with its key and the valid values; a module asks only for the fields its
options use and binds the inputs of the others to the constants 0 and 1; ``kelp run`` and
``kelp info`` refuse a run with the same text before any output.  No test here makes a run: the
numbers of the kernels are in ``tests/test_iceberg_kernels.py``.

The configured cases are a ``tests/_column_mesh`` box of 5 x 5 nodes with the interfaces
:data:`LEVELS`, one wind file and one ice file.  Each test names the mutants of the source that
turn it red.
"""
from __future__ import annotations

import dataclasses
import inspect
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr
import yaml

from kelp.api import BackwardPolicy, RunShape, RunSubsteps
from kelp.core.config import load_config
from kelp.engine import capabilities, registry, resources
from kelp.engine import preflight as pre
from kelp.engine.capabilities import RunFacts
from kelp.modules import iceberg as berg
from kelp.modules.iceberg import Iceberg
from tests import _column_mesh as cm
from tests import _surface_drift_synth as sd
from tests._info_refusal import info_error
from tests._interval_warning import interval_warnings, long_interval
from tests.test_primary_passive import _edit, _info, _run

FLAT, DEEP = RunShape("2d"), RunShape("z_level")
HOUR, DAY = 3600.0, 86400.0
BASE = {"length_m": 1000.0, "width_m": 800.0, "thickness_m": 250.0, "temp_var": "temp",
        "salt_var": "salt", "atmos_stream": "atmos", "ice_stream": "ice"}
THREE = {"basal_law": "three_equation"}
BREAKS = {"breakup": "england2020"}
FOOT = {"breakup": "huth2022"}
SURFACE = {"current": "surface", "side_melt": "neshyba_josberger1980", "basal_level": "surface",
           "slip_ref": "current"}
DEFAULTS = {"scale": 1.0, "current": "draft_mean", "lock": True, "lock_strength": True,
            "lock_max_length_m": None,
            "thickness_source": "volume", "decay": True, "coeffs": "martin_adcroft2010",
            "basal_level": "keel", "slip_ref": "keel", "basal_gate": "freezing",
            "side_melt": "merino2016",
            "erosion": "martin_adcroft2010",
            "basal_law": "weeks_campbell1973", "slip_background": 0.0,
            "basal_factor": 1.0, "side_factor": 1.0, "erosion_factor": 1.0, "heat_transfer": None,
            "salt_transfer": None,
            "ice_temperature": None,
            "slip_floor": 0.01, "capsize": True, "breakup": "none", "breakup_rate_per_day": None,
            "breakup_youngs_modulus": None, "breakup_yield_stress": None, "seed": None,
            "grounding": True,
            "boundaries_as_coast": False,
            "rho_berg": 850.0, "rho_water": 1025.0, "c_air": 1.3, "c_water": 0.9, "gamma": None,
            "mass_quantum_kg": 1000.0, "max_forcing_interval_h": 6.0, "ocean_max_interval_d": 1.0,
            "ice_max_interval_d": 1.0}
LEVELS = [0.0, 5.0] + [10.0 * k for k in range(1, 11)] + [115.0, 135.0, 160.0, 190.0, 230.0]
STREAMS = (("atmos", "cf_latlon", ("u10", "v10")),
           ("ice", "fesom2", ("conc", "u", "v", "volume", "thickness")))


@pytest.fixture(autouse=True)
def _folder(tmp_path_factory, monkeypatch):
    """A folder of the test's own for the generated drivers."""
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path_factory.mktemp("generated")))


def section(**kw):
    """:data:`BASE` with the changes ``kw``; None leaves a key out."""
    return {k: v for k, v in {**BASE, **kw}.items() if v is not None}


def column(k):
    return {"source": "seed_column", "column": k}


def module(shape=DEEP, **kw) -> Iceberg:
    return Iceberg.parse_config(section(**kw)).for_run(shape)


def refused(call, *args, **kw) -> str:
    with pytest.raises(ValueError) as exc:
        call(*args, **kw)
    return str(exc.value)


def resolve(raw, vertical="z_level", *, others=None, **facts):
    ice = raw.get("ice_stream") is not None
    facts = {**dict(mesh="fesom2", integrator="rk2", diffusion="off", composition=None,
                    time_dir=1.0, uv_interp="barycentric", sample_interp="barycentric"), **facts}
    return registry.resolve_modules({"iceberg": raw, **(others or {})}, RunFacts(
        backend="numba", vertical=vertical, aux_streams=STREAMS if ice else STREAMS[:1], **facts))


# ---------------------------------------------------------------------------
# 1. the keys
# ---------------------------------------------------------------------------

def test_defaults_and_round_trip():
    """The canonical configuration has every key at its value in effect and parses to itself;
    ``bed_map`` only when it is set, so a run without a map keeps the record it had.
    Mutants: ``gamma`` written as the derived number -> red; ``bed_map: None`` in it -> red."""
    out = Iceberg.parse_config(section(length_m=column(7))).canonical_config()
    assert out == {**BASE, **DEFAULTS, "length_m": column(7)}
    assert tuple(out) == tuple(key for key in berg.KEYS if key != "bed_map")
    assert Iceberg.parse_config(out).canonical_config() == out
    for given in ({"map": "bed"}, {"map": "bed", "under": "footprint"}):
        out = Iceberg.parse_config(section(bed_map=given)).canonical_config()
        assert out == {**BASE, **DEFAULTS, "bed_map": {"map": "bed", "under": "footprint"}}
        assert Iceberg.parse_config(out).canonical_config() == out


def test_round_trip_of_the_three_equations():
    """The canonical configuration has no gate, the numbers of the law, and parses to itself.
    Mutant: the default of ``basal_gate`` kept in it -> red (refused)."""
    out = module(basal_law="three_equation", slip_background=0.05).canonical_config()
    assert out == {**BASE, **DEFAULTS, "basal_law": "three_equation", "slip_background": 0.05,
                   "basal_gate": None, "heat_transfer": 1.1e-3, "salt_transfer": 3.1e-5,
                   "ice_temperature": -15.0}
    assert Iceberg.parse_config(out).canonical_config() == out


def test_round_trip_of_the_breakup():
    """The canonical configuration has the numbers of the breakup, None for a seed that is not
    given and for a key of the other breakup, and parses to itself.  Young's modulus has a default
    for each breakup.  Mutant: one default for both -> red."""
    for given, seed in (({}, None), ({"seed": 0}, 0), ({"seed": 2 ** 64 - 1}, 2 ** 64 - 1)):
        out = module(**BREAKS, **given).canonical_config()
        assert out == {**BASE, **DEFAULTS, "breakup": "england2020", "breakup_rate_per_day": 4.0,
                       "breakup_youngs_modulus": 1e8, "seed": seed}
        assert Iceberg.parse_config(out).canonical_config() == out
    for given in ({}, {"breakup_youngs_modulus": 1e8}, {"breakup_yield_stress": 1e5}):
        out = module(**FOOT, **given).canonical_config()
        assert out == {**BASE, **DEFAULTS, "breakup": "huth2022", "breakup_youngs_modulus": 1e7,
                       "breakup_yield_stress": 2.5e5, **given}
        assert Iceberg.parse_config(out).canonical_config() == out


LARGE = 1.7e308
#: key -> (values accepted, values refused beside NaN, a text and a boolean)
_NUMBERS = {
    "length_m": ((1.0, 500000), (0.999, 500000.1)),
    "width_m": ((1.0, 500000), (0.999, 500000.1)),
    "thickness_m": ((1.0, 1000), (0.999, 1000.1)),
    "scale": ((1e-9, LARGE), (0, -1.0, np.inf)),
    "lock_max_length_m": ((1e-9, 80000, LARGE), (0, -1.0, np.inf)),
    "slip_floor": ((0.0, 0.1), (-1e-9, 0.1001)),
    "slip_background": ((0.0, 0.3), (-1e-9, 0.3001)),
    "basal_factor": ((0.0, 100), (-1e-9, 100.1)),
    "side_factor": ((0.0, 100), (-1e-9, 100.1)),
    "erosion_factor": ((0.0, 100), (-1e-9, 100.1)),
    "heat_transfer": ((1e-9, 0.1), (0, 0.1001)),
    "salt_transfer": ((1e-9, 0.1), (0, 0.1001)),
    "ice_temperature": ((-60, 0), (-60.1, 0.1, 258.15)),
    "breakup_rate_per_day": ((1e-9, 100), (0, 100.1)),
    "breakup_youngs_modulus": ((1e6, 1e10), (9.99e5, 1.01e10)),
    "breakup_yield_stress": ((1e3, 1e7), (999, 1.01e7)),
    "rho_berg": ((800.001, 919.999), (800, 920)),
    "rho_water": ((990, 1000, 1039.999), (989.9, 1040)),
    "c_air": ((1e-9, LARGE), (0, np.inf)),
    "c_water": ((1e-9, LARGE), (0, np.inf)),
    "gamma": ((0.0, 0.1), (-1e-9, 0.1001)),
    "mass_quantum_kg": ((1e-9, LARGE), (0, np.inf)),
    "max_forcing_interval_h": ((1e-9, LARGE), (0, np.inf)),
    "ocean_max_interval_d": ((1e-9, LARGE), (0, np.inf)),
    "ice_max_interval_d": ((1e-9, LARGE), (0, np.inf)),
}
_CHOICES = {
    "current": ("draft_mean", "surface"), "thickness_source": ("volume", "thickness"),
    "coeffs": ("martin_adcroft2010", "england2020"),
    "basal_law": ("weeks_campbell1973", "three_equation"),
    "basal_level": ("keel", "surface"),
    "slip_ref": ("keel", "current"), "basal_gate": ("freezing", "none"),
    "side_melt": ("merino2016", "neshyba_josberger1980", "rackow2017"),
    "erosion": ("martin_adcroft2010", "england2020"),
    "breakup": ("none", "england2020", "huth2022"),
}
_FLAGS = ("lock", "lock_strength", "decay", "capsize", "grounding", "boundaries_as_coast")
_NAMES = ("temp_var", "salt_var", "atmos_stream", "ice_stream")


def test_every_key_is_tested():
    assert {*_NUMBERS, *_CHOICES, *_FLAGS, *_NAMES, "seed", "bed_map"} == set(berg.KEYS)


def test_bed_map():
    """The settings of the map; without the test of the grounding nothing reads it."""
    assert module(bed_map={"map": "bed", "under": "centre"}).bed_map() == (
        "bed", "centre", "berg_length")
    assert module().bed_map() is None
    for value in ("bed", {}, {"under": "centre"}, {"map": 1}, {"map": "bed", "under": "keel"},
                  {"map": "bed", "radius": 1}):
        assert refused(module, bed_map=value) == (
            f"bed_map: {value!r}; valid: {{map: <name>, under: footprint | centre}} with the name "
            "of a map of data.maps")
    assert refused(module, bed_map={"map": "bed"}, grounding=False) == (
        "bed_map: the map bed is read by the test of the grounding, and this run has grounding: "
        "false; valid: no bed_map, or grounding: true")


def test_map_of_the_run():
    """The run knows the map the module names; a name ``data.maps`` does not hold and a map
    nobody reads are refused, and so are a second module with a map, a rule or a length that does
    not exist, and a kernel that reads the map of a module without one.

    Mutant: the check of the unread map left out -> red."""
    raw = section(bed_map={"map": "bed"})
    use = resolve(raw, maps=("bed",)).bed_map
    assert (use.module, use.map, use.under, use.length) == ("iceberg", "bed", "footprint",
                                                            "berg_length")
    assert resolve(section()).bed_map is None
    assert refused(resolve, raw) == ("modules.iceberg: bed_map: data.maps has no map 'bed'; valid: "
                                     "a map data.maps.bed")
    assert refused(resolve, raw, maps=("a", "b")) == (
        "modules.iceberg: bed_map: data.maps has no map 'bed'; valid: a, b")
    assert refused(resolve, raw, maps=("bed", "other")) == (
        "data.maps.other is read by no module; remove it")
    assert refused(resolve, section(), maps=("bed",)) == (
        "data.maps.bed is read by no module; remove it")

    def asked(*maps, **kw):
        part = [{"optional": {"bed_map": m}, "specs": module(DEEP).properties(), "kernels":
                 module(DEEP, bed_map={"map": "bed"}).kernels(), **kw} for m in maps]
        return refused(registry._check_bed_map, ["a", "b"][:len(maps)], dict(zip("ab", part)),
                       SimpleNamespace(maps=("bed",)))
    good = ("bed", "centre", "berg_length")
    assert asked(good, good) == ("modules: one map of the bed per run: a and b both ask for one")
    assert asked(None) == "modules.a: a kernel reads depth_map_ok and bed_map() is None"
    assert asked(("bed", "centre", "berg_n_rolled")) == (
        "modules.a: bed_map: 'berg_n_rolled' is not a float64 property of the module")
    with pytest.raises(TypeError, match="bed_map must return None or .map, footprint | centre"):
        asked(("bed", "under", "berg_length"))


def test_the_counter_of_the_map():
    """The counter and its kernel exist only with a map, in 2-D and 3-D."""
    for shape in (FLAT, DEEP):
        extra = SURFACE if shape is FLAT else {}
        plain, mapped = module(shape, **extra), module(shape, bed_map={"map": "bed"}, **extra)
        assert ({p.name for p in mapped.properties()} - {p.name for p in plain.properties()}
                == {"berg_n_no_map"})
        assert [k for k in mapped.kernels() if k not in plain.kernels()] == [
            k for k in mapped.kernels() if "depth_map_ok" in k.inputs]
        assert len(mapped.kernels()) == len(plain.kernels()) + 1


@pytest.mark.parametrize("key", _NUMBERS)
def test_numbers(key):
    """Both bounds, NaN, a text and a boolean.  Mutant: a closed bound for an open one -> red."""
    good, bad = _NUMBERS[key]
    law = (THREE if key in berg._LAW_KEYS["three_equation"] else
           BREAKS if key in berg._BREAKUP_KEYS["england2020"] else
           FOOT if key in berg._BREAKUP_KEYS["huth2022"] else {})
    for value in good:
        assert Iceberg.parse_config(section(**law, **{key: value})).settings[key] == float(value)
    for value in (*bad, np.nan, "1", True):
        assert refused(Iceberg.parse_config, section(**{key: value})).startswith(
            f"{key}: {value!r}; valid: a ")


def test_seed():
    """Mutant: 2**64 accepted -> red."""
    for value in (0, 2 ** 64 - 1):
        assert module(**BREAKS, seed=value).settings["seed"] == value
    for value in (-1, 2 ** 64, 1.0, True, "7"):
        assert refused(module, **BREAKS, seed=value) == (
            f"seed: {value!r}; valid: an integer in [0, 2**64)")


@pytest.mark.parametrize("key", [*_CHOICES, *_FLAGS])
def test_choices_and_switches(key):
    """Mutant: a switch read with ``bool()`` -> red (the text ``false`` would be true)."""
    good = _CHOICES.get(key, (True, False))
    for value in good:
        extra = {"slip_ref": "current"} if value == "surface" else {}
        assert Iceberg.parse_config(section(**{**extra, key: value})).settings[key] is value
    bad = ("nemo", 1, True) if key in _CHOICES else ("false", 0, 1.0)
    listed = ", ".join(good) if key in _CHOICES else "true or false"
    for value in bad:
        assert refused(Iceberg.parse_config, section(**{key: value})) == (
            f"{key}: {value!r}; valid: {listed}")


@pytest.mark.parametrize("key", _NAMES)
def test_names(key):
    for value in ("", 7, True):
        assert refused(Iceberg.parse_config, section(**{key: value})).startswith(
            f"{key}: {value!r}; valid: the name of a ")


@pytest.mark.parametrize("key", ["length_m", "width_m", "thickness_m", "scale"])
def test_seed_columns(key):
    """Mutant: column 6 accepted -> red."""
    assert Iceberg.parse_config(section(**{key: column(7)})).settings[key] == column(7)
    for value in (column(6), column(7.0), column(True), {"source": "seed_column"},
                  {"source": "file", "column": 7}, {**column(7), "scale": 2}):
        assert refused(Iceberg.parse_config, section(**{key: value})) == (
            f"{key}: {value!r}; valid: {{source: seed_column, column: k}} with k >= 7 (columns 1-6 "
            "are the seed file's own)")


def test_unknown_key():
    assert refused(Iceberg.parse_config, section(draft_m=200.0)) == (
        "draft_m: unknown setting; valid: " + ", ".join(berg.KEYS))


#: the refusals of a gate beside the three equations, and of their numbers beside the other law
GATE = ("basal_gate: {} belongs to basal_law: weeks_campbell1973, and this run has basal_law: "
        "three_equation; valid: no basal_gate, or basal_law: weeks_campbell1973")
OTHER = ("{0}: {1} belongs to basal_law: three_equation, and this run has basal_law: "
         "weeks_campbell1973; valid: no {0}, or basal_law: three_equation")
#: the refusal of a key of the breakup ``{2}`` in a run with ``{3}``
OTHER_BREAKUP = ("{0}: {1} belongs to breakup: {2}, and this run has breakup: {3}; valid: no {0}, "
                 "or breakup: {2}")
#: the refusal of a limit for a lock that is off
NO_LOCK = ("lock_max_length_m: 80000.0 belongs to lock: true, and this run has lock: false; valid: "
           "no lock_max_length_m, or lock: true")


@pytest.mark.parametrize("change, text", [
    ({"length_m": None}, "length_m is required; valid: a number of metres, or {source: "
                         "seed_column, column: k} with k >= 7"),
    ({"atmos_stream": None}, "atmos_stream is required (the 10-m wind, roles u10 and v10); valid: "
                             "the name of a data.aux_streams entry"),
    ({"ice_stream": None}, "lock: true needs ice_stream, the stream of the sea ice (conc, u, v) in "
                           "data.aux_streams; valid: ice_stream: <name>, or lock: false (bergs "
                           "then never move with the ice and no ice damps their erosion)"),
    ({"temp_var": None}, "temp_var is required with decay: true; valid: the name of a variable of "
                         "the run's output"),
    ({"salt_var": None}, "salt_var is required with basal_gate: freezing (the freezing point "
                         "depends on the salinity); valid: the name of a variable of the run's "
                         "output, or basal_gate: none"),
    ({"salt_var": None, "side_melt": "rackow2017", "basal_gate": "none"},
     "salt_var is required with side_melt: rackow2017 (the freezing point depends on the salinity); "
     "valid: the name of a variable of the run's output, or side_melt: merino2016"),
    ({"salt_var": None, "basal_law": "three_equation"},
     "salt_var is required with basal_law: three_equation (the freezing point depends on the "
     "salinity); valid: the name of a variable of the run's output, or basal_law: "
     "weeks_campbell1973 with basal_gate: none"),
    ({"basal_law": "three_equation", "basal_gate": "freezing"}, GATE.format("freezing")),
    ({"basal_law": "three_equation", "basal_gate": "none"}, GATE.format("none")),
    ({"heat_transfer": 1.1e-3}, OTHER.format("heat_transfer", 0.0011)),
    ({"salt_transfer": 4e-5}, OTHER.format("salt_transfer", 4e-05)),
    ({"ice_temperature": -4, "decay": False}, OTHER.format("ice_temperature", -4.0)),
    ({"breakup_rate_per_day": 4},
     OTHER_BREAKUP.format("breakup_rate_per_day", 4.0, "england2020", "none")),
    ({"breakup_youngs_modulus": 1e8, "breakup": "none"}, OTHER_BREAKUP.format(
        "breakup_youngs_modulus", 1e8, "england2020 or huth2022", "none")),
    ({"seed": 0}, OTHER_BREAKUP.format("seed", 0, "england2020", "none")),
    ({"breakup_yield_stress": 2.5e5},
     OTHER_BREAKUP.format("breakup_yield_stress", 2.5e5, "huth2022", "none")),
    ({"breakup_yield_stress": 1e5, "breakup": "england2020"},
     OTHER_BREAKUP.format("breakup_yield_stress", 1e5, "huth2022", "england2020")),
    ({"breakup_rate_per_day": 4, "breakup": "huth2022"},
     OTHER_BREAKUP.format("breakup_rate_per_day", 4.0, "england2020", "huth2022")),
    ({"seed": 7, "breakup": "huth2022"},
     OTHER_BREAKUP.format("seed", 7, "england2020", "huth2022")),
    ({"breakup": "huth2022", "decay": False},
     "breakup: huth2022 needs decay: true (the foot under the waterline grows by the erosion); "
     "valid: decay: true, or breakup: england2020"),
    ({"lock": False, "lock_max_length_m": 80000}, NO_LOCK),
    ({"lock": False, "lock_max_length_m": 80000, "ice_stream": None, "decay": False}, NO_LOCK),
    ({"current": "surface"}, "slip_ref: keel takes the speed of the water past the base from the "
                             "current at the keel, and current: surface leaves the run with that "
                             "of the top layer; valid: slip_ref: current, or current: draft_mean "
                             "(3-D runs)"),
], ids=["size", "wind", "ice", "temp", "salt_gate", "salt_rackow", "salt_three", "gate_three",
        "no_gate_three", "heat", "salt", "ice_temperature", "rate", "modulus", "seed", "stress",
        "stress_england", "rate_huth", "seed_huth", "huth_no_decay", "limit", "limit_no_ice",
        "slip"])
def test_required_keys(change, text):
    """Mutants: a key of the other law ignored -> red; the limit of a lock that is off ignored ->
    red."""
    assert refused(Iceberg.parse_config, section(**change)) == text


def test_not_required_without_the_process():
    for change in ({"lock": False, "ice_stream": None}, {"salt_var": None, "basal_gate": "none"},
                   {"decay": False, "temp_var": None, "salt_var": None},
                   {"decay": False, "current": "surface"}):
        Iceberg.parse_config(section(**change))


# ---------------------------------------------------------------------------
# 2. the declarations
# ---------------------------------------------------------------------------

#: option set -> (shape, settings, primary fields ``role: (evaluator, depth_from)``, ice
#: evaluators, lock kernel)
DRAFT = "berg_draft"
_ANOM = {"u_anom": ("column_anomaly", DRAFT)}
_REF = {"u_ref": ("column_at", DRAFT)}
_TOP = {"u_top": ("column_top", None), "t_top": (None, None)}
_GATE = {"s_top": (None, None)}
_KEEL = {"t_keel": (None, DRAFT)}
_SIDE = {"side_rate": ("column_mean", DRAFT)}
_SALT = {"s_keel": (None, DRAFT)}
_BOTH_ICE = ("masked_uv", "conc_at")
SETS = {
    "default": (DEEP, {}, {**_ANOM, **_REF, **_TOP, **_GATE, **_KEEL, **_SIDE}, _BOTH_ICE,
                "iceberg_lock_strong"),
    "slip_current": (DEEP, {"slip_ref": "current"},
                     {**_ANOM, "u_ref": ("column_mean", DRAFT), **_TOP, **_GATE, **_KEEL, **_SIDE},
                     _BOTH_ICE, "iceberg_lock_strong"),
    "surface_2d": (FLAT, SURFACE, {**_TOP, **_GATE}, _BOTH_ICE, "iceberg_lock_strong"),
    "surface_3d": (DEEP, SURFACE, {**_TOP, **_GATE}, _BOTH_ICE, "iceberg_lock_strong"),
    "rackow_no_gate": (DEEP, {"side_melt": "rackow2017", "basal_gate": "none"},
                       {**_ANOM, **_REF, **_TOP, **_KEEL, "t_mean": ("column_mean", DRAFT),
                        "s_mean": ("column_mean", DRAFT)}, _BOTH_ICE, "iceberg_lock_strong"),
    "three_keel": (DEEP, THREE, {**_ANOM, **_REF, **_TOP, **_KEEL, **_SALT, **_SIDE}, _BOTH_ICE,
                   "iceberg_lock_strong"),
    "three_surface": (DEEP, {**THREE, "basal_level": "surface"},
                      {**_ANOM, **_REF, **_TOP, **_GATE, **_SIDE}, _BOTH_ICE,
                      "iceberg_lock_strong"),
    "three_2d": (FLAT, {**SURFACE, **THREE}, {**_TOP, **_GATE}, _BOTH_ICE, "iceberg_lock_strong"),
    "no_decay": (DEEP, {"decay": False, "temp_var": None, "salt_var": None}, _ANOM, _BOTH_ICE,
                 "iceberg_lock_strong"),
    "no_strength": (DEEP, {"lock_strength": False},
                    {**_ANOM, **_REF, **_TOP, **_GATE, **_KEEL, **_SIDE}, ("masked_uv",),
                    "iceberg_lock"),
    "no_lock_no_ice": (DEEP, {"lock": False, "ice_stream": None},
                       {**_ANOM, **_REF, **_TOP, **_GATE, **_KEEL, **_SIDE}, (), None),
    "breakup": (DEEP, BREAKS, {**_ANOM, **_REF, **_TOP, **_GATE, **_KEEL, **_SIDE}, _BOTH_ICE,
                "iceberg_lock_strong"),
    "breakup_2d_no_ice": (FLAT, {**SURFACE, **BREAKS, "lock": False, "ice_stream": None},
                          {**_TOP, **_GATE}, (), None),
    "foot": (DEEP, FOOT, {**_ANOM, **_REF, **_TOP, **_GATE, **_KEEL, **_SIDE}, _BOTH_ICE,
             "iceberg_lock_strong"),
    "foot_2d_no_ice": (FLAT, {**SURFACE, **FOOT, "lock": False, "ice_stream": None},
                       {**_TOP, **_GATE}, (), None),
    "no_lock_ice": (DEEP, {"lock": False}, {**_ANOM, **_REF, **_TOP, **_GATE, **_KEEL, **_SIDE},
                    ("masked_uv",), None),
    "map": (DEEP, {"bed_map": {"map": "bed"}},
            {**_ANOM, **_REF, **_TOP, **_GATE, **_KEEL, **_SIDE}, _BOTH_ICE, "iceberg_lock_strong"),
    "map_2d": (FLAT, {**SURFACE, "bed_map": {"map": "bed"}}, {**_TOP, **_GATE}, _BOTH_ICE,
               "iceberg_lock_strong"),
}
#: parameter of the step kernel -> the role it is read from
_ROLE = {"u_ref": "u_ref", "v_ref": "v_ref", "u_top": "u_top", "v_top": "v_top", "t_top": "t_top",
         "t_keel": "t_keel", "side_rate": "side_rate", "t_mean": "t_mean", "s_top": "s_top",
         "s_keel": "s_keel", "s_mean": "s_mean"}


@pytest.mark.parametrize("name", SETS)
def test_option_sets(name):
    """The fields each option set asks for, the evaluators of the ice, the lock kernel, and the
    source of every input of the step kernel; the registry accepts the set, so every field is
    read by a kernel.

    Mutants: ``s_top`` asked for without the gate -> red (read by no kernel); ``u_ref`` bound to 0
    with ``current: surface`` -> red; ``thick_ok`` bound to 0 without the strength -> red;
    ``s_keel`` asked for with the other law -> red; the gate kept with the three equations -> red;
    ``slip_ref`` not read -> red (``slip_current``); the mass broken off not read by the step -> red
    (``breakup``); the steps without a value of the map counted in a run without a map -> red."""
    shape, change, primary, ice, lock = SETS[name]
    mod = module(shape, **change)
    reqs = mod.required_fields()
    assert {r.var: (r.evaluator, r.depth_from) for r in reqs if r.stream == "primary"} == primary
    assert tuple(r.evaluator for r in reqs if r.stream == "ice") == ice
    assert [(r.role, r.north, r.units) for r in reqs if r.stream == "atmos"] == [
        ("active_stage", "v10", "m s-1"), ("passive_step", "v10", "m s-1")]
    maps = {"maps": ("bed",)} if "bed_map" in change else {}
    resolved = resolve(section(**change), shape.vertical, **maps)
    assert resolved.modules[0].module.required_fields() == reqs

    counts = berg.iceberg_no_map_2d if shape is FLAT else berg.iceberg_no_map
    assert [k.function for k in mod.kernels()].count(counts) == ("bed_map" in change)
    kernels = {k.hook: k for k in mod.kernels() if k.function is not counts}
    got = kernels.get("velocity_lock")
    assert (got and got.function.__name__) == lock
    if lock is not None:
        # the length of the step start, the limit that the step has too
        assert got.inputs == ("lock_conc", "lock_conc_ok", "lock_uv_ok") + (
            ("lock_thick", "lock_thick_ok") if "conc_at" in ice else ()) + (
            "berg_length", "const.lock_max_length_m")
    assert ("velocity.lock" in mod.resources().writes) == (lock is not None)
    roles = {x for r in reqs if r.stream == "primary" for x in (r.var, r.north)}
    surface = change.get("current") == "surface"
    step = kernels["post_step"]
    assert step.function is (berg.iceberg_step_2d if shape is FLAT else berg.iceberg_step)
    assert step.outputs[:3] == (("status", "reason", "berg_length") if shape is FLAT
                                else ("status", "reason", "z"))
    bound = dict(zip(inspect.signature(step.function).parameters, step.inputs, strict=True))
    for param, role in _ROLE.items():
        if surface and param in ("u_ref", "v_ref"):
            role = param.replace("ref", "top")
        ok = "side_ok" if param == "side_rate" else f"{param}_ok"
        want = ((f"field.{role}", f"field_ok.{role}") if role in roles
                else ("const.zero", "const.one"))
        assert (bound.pop(param), bound.pop(ok)) == want, param
    assert [bound.pop(p) for p in ("u10", "v10", "u10_ok", "v10_ok")] == [
        "field.u10", "field.v10", "field_ok.u10", "field_ok.v10"]
    assert [bound.pop(p) for p in ("conc", "conc_ok", "thick", "thick_ok", "all_masked")] == [
        "ice_conc" if ice else "const.zero", "ice_conc_ok" if ice else "const.zero",
        "ice_thick" if "conc_at" in ice else "const.zero",
        "ice_thick_ok" if "conc_at" in ice else "const.one",
        "ice_end_all_masked" if ice else "const.zero"]
    own = {p.name for p in mod.properties()}
    breaks = "breakup" in change
    assert ("berg_calved" in own) == breaks
    if not breaks:
        assert bound.pop("berg_calved") == "const.zero"
    book = kernels["post_resolve"]
    foot = change.get("breakup") == "huth2022"
    assert book.function is (berg.iceberg_book_huth if foot else
                             berg.iceberg_book_england if breaks else berg.iceberg_book)
    counters = ("berg_n_grounded", "berg_n_refloated")
    assert book.outputs == counters + (
        ("berg_length", "berg_width", "berg_mass", "berg_calved") if breaks else ()) + (
        ("berg_foot", "berg_foot_erosion", "berg_foot_side") if foot else ())
    booked = dict(zip(inspect.signature(book.function).parameters, book.inputs, strict=True))
    if foot:
        assert [booked.pop(p) for p in ("ratio", "rho", "q", "frag", "foot")] == [
            "const.ratio", "const.rho", "const.q", "const.frag", "const.foot"]
    elif breaks:
        assert [booked.pop(p) for p in ("conc", "conc_ok", "q", "frag", "lam")] == [
            "ice_conc" if ice else "const.zero", "ice_conc_ok" if ice else "const.zero", "const.q",
            "const.frag", "const.lam"]
    assert all(param == source for param, source in booked.items())
    for param, source in bound.items():
        if param in own or param in berg._STEP_FIXED:
            assert source == param
        else:
            assert source == f"const.{param}"
    drift = kernels["velocity_add"]
    assert drift.needs_geo_pos and drift.inputs[3:7] == (
        ("const.zero", "const.zero", "const.one", "const.one") if surface else
        ("field.u_anom", "field.v_anom", "field_ok.u_anom", "field_ok.v_anom"))


def test_side_rate_and_limits():
    """The side melt is averaged with the coefficients of ``coeffs``, in degC; every limit names
    its own key.  Mutants: ``offset_const`` missing -> red; a ``cadence_key`` missing -> red."""
    reqs = module(coeffs="england2020", thickness_source="thickness", max_forcing_interval_h=3,
                  ocean_max_interval_d=5, ice_max_interval_d=2).required_fields()
    side = next(r for r in reqs if r.var == "side_rate")
    assert (dict(side.params), side.offset_const, side.source_var) == (
        {"c1": 0.0076032, "c2": 0.001296}, "t_offset", "temp")
    thick = next(r for r in reqs if r.evaluator == "conc_at")
    assert (thick.var, dict(thick.params)) == ("thickness", {"volume": 0.0})
    assert next(dict(r.params) for r in module().required_fields()
                if r.evaluator == "conc_at") == {"volume": 1.0}
    limits = {"primary": (5 * DAY, "ocean_max_interval_d"),
              "atmos": (3 * HOUR, "max_forcing_interval_h"), "ice": (2 * DAY, "ice_max_interval_d")}
    assert all((r.warn_interval_s, r.cadence_key) == limits[r.stream] for r in reqs)


def test_properties():
    """144 bytes per particle; the amount of one step starts anew; the masses in quanta.  The foot
    is in the restart and not in the output.
    Mutants: ``berg_dmelt`` without ``reset`` -> red; ``berg_foot`` without ``restart`` -> red."""
    props = {p.name: p for p in module(mass_quantum_kg=500).properties()}
    assert sum(np.dtype(p.dtype).itemsize for p in props.values()) == 144
    assert [n for n, p in props.items() if p.reset] == ["berg_dmelt"]
    assert [n for n, p in props.items() if not p.to_write] == ["berg_v0"]
    assert {n: p.units for n, p in props.items() if p.dtype == "int64"} == dict.fromkeys(
        ("berg_melt_basal", "berg_melt_side", "berg_melt_erosion", "berg_q0"), "500 kg")
    assert [n for n, p in props.items() if p.scope == "record"] == [
        "berg_length", "berg_width", "berg_thickness", "berg_draft", "berg_water_depth",
        "berg_mass", "berg_melt_basal", "berg_melt_side", "berg_melt_erosion", "berg_dmelt",
        "berg_v0"]
    assert all(p.restart for p in props.values())
    broken = {p.name: p for p in module(**BREAKS, mass_quantum_kg=500).properties()}
    assert sum(np.dtype(p.dtype).itemsize for p in broken.values()) == 152
    calved = broken.pop("berg_calved")
    assert broken == props
    assert (calved.dtype, calved.scope, calved.units, calved.long_name, calved.to_write,
            calved.restart, calved.reset) == (
        "int64", "record", "500 kg", "mass broken off as fragments since the release", True, True,
        False)
    footed = {p.name: p for p in module(**FOOT, mass_quantum_kg=500).properties()}
    assert sum(np.dtype(p.dtype).itemsize for p in footed.values()) == 176
    foot = {n: footed.pop(n) for n in ("berg_foot", "berg_foot_erosion", "berg_foot_side")}
    assert footed == {**props, "berg_calved": calved}
    assert [(p.dtype, p.scope, p.units, p.to_write, p.restart, p.reset) for p in foot.values()] == [
        ("float64", "record", "m2", False, True, False),
        *[("int64", "record", "500 kg", False, True, False)] * 2]


def test_release_inputs():
    """A number is a run constant, a seed column an input of the release kernel."""
    mod = module(length_m=column(8), scale=column(10))
    init = {k.outputs[0]: k.inputs for k in mod.kernels() if k.hook == "init_particles"}
    assert init["berg_length"] == init["berg_width"] == ("seed_column_8", "const.width_m")
    assert init["berg_thickness"] == ("const.thickness_m",)
    assert init["berg_scale"] == ("seed_column_10",)
    assert list(init)[-4:] == ["berg_draft", "berg_v0", "berg_q0", "berg_mass"]


def test_resolved_module():
    """The statuses, the policies and the name of the velocity in the output."""
    resolved = resolve(section())
    mod = resolved.modules[0]
    assert (mod.module_id, mod.version, mod.capability.row_id) == (41, "1", "iceberg_nodes")
    assert mod.module.initial_pairs() == ((6, 12),)
    assert mod.module.proposals() == ((7, 10), (6, 12), (8, 6))
    assert mod.backward is BackwardPolicy.REFUSE and not mod.rng_streams
    drawing = resolve(section(**BREAKS, seed=11)).modules[0]
    assert dict(drawing.rng_streams) == {"breakup": 1} and drawing.config["seed"] == 11
    assert not resolve(section(**FOOT)).modules[0].rng_streams      # so no modules_seeds either
    assert resolved.needs_reasons
    assert registry.velocity_long_names(resolved)["vel_u"] == (
        "eastward velocity of the particle (geographic): ocean current plus the draft mean and the "
        "wind drift of an iceberg; in sea ice blended with the ice velocity")


# ---------------------------------------------------------------------------
# 3. runs the module does not join
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("change, shape, text", [
    ({}, FLAT, "current: draft_mean averages the current over the draft and needs all layers; valid: "
               "mode.Fdrift3D: true, or for surface output only current: surface with side_melt: "
               "neshyba_josberger1980, basal_level: surface and slip_ref: current"),
    ({**SURFACE, "side_melt": "rackow2017"}, FLAT,
     "side_melt: rackow2017 needs the temperature below the surface; valid: mode.Fdrift3D: true, or "
     "for surface output only side_melt: neshyba_josberger1980"),
    ({**SURFACE, "basal_level": "keel"}, FLAT,
     "basal_level: keel needs the temperature below the surface; valid: mode.Fdrift3D: true, or "
     "for surface output only basal_level: surface"),
    (SURFACE, RunShape("2d", sigma_layer=3),
     "icebergs drift at the sea surface; this 2-D run tracks layer 3 (mode.sigma_layer); valid: "
     "mode.sigma_layer null or 0"),
    (SURFACE, RunShape("2d", sigma_mean=True),
     "icebergs drift at the sea surface; this 2-D run asks for the vertical mean (mode.sigma_mean: "
     "true); valid: mode.sigma_mean false"),
], ids=["current", "side_melt", "basal_level", "layer", "mean"])
def test_refused_in_2d(change, shape, text):
    assert refused(module, shape, **change) == text


def test_backward_refused():
    assert refused(resolve, section(), time_dir=-1.0) == (
        "modules.iceberg: a berg cannot be un-melted or un-grounded: backward runs are refused; "
        "valid: mode.time_dir: 1.0")


@pytest.mark.parametrize("facts, row, reason", [
    (dict(diffusion="uniform", composition="split"), "iceberg_diffusion", "diffusion"),
    (dict(diffusion="em", composition="split", mesh="healpix"), "iceberg_diffusion", "diffusion"),
    (dict(mesh="nemo_tpoint"), "iceberg_other", "mesh"),
    (dict(mesh="side", diffusion="uniform", composition="split"), "iceberg_side_diffusion",
     "diffusion"),
    (dict(mesh="side", vertical="2d", diffusion="uniform", composition="split"),
     "iceberg_side_diffusion", "diffusion"),
])
def test_capability_rows(facts, row, reason):
    """Mutants: the rows after ``sigma_other``; the row of the diffusion on cell sides after
    ``side_3d`` -> red."""
    facts = RunFacts(**{**dict(backend="numba", mesh="fesom2", vertical="z_level", integrator="rk2",
                               diffusion="off", composition=None, time_dir=1.0), **facts})
    text = {"diffusion": "numerics.diffusion.enabled: true; a random walk stands for unresolved "
                         "eddies acting on water parcels, not on a berg of hundreds of metres; "
                         "valid: numerics.diffusion.enabled: false",
            "mesh": "icebergs do not run on this mesh in this version"}
    assert refused(capabilities.check_capabilities, facts, ["iceberg"]) == (
        f"modules: module 'iceberg' is not supported with {facts.describe()}: row {row!r}: "
        f"{text[reason]}")


def test_a_run_without_icebergs_is_told_first():
    """What no setting can repair comes before the demands of the module; a module with an allowed form
    is asked for its settings first.  Mutant: the check after ``parse_config``."""
    facts = dict(backend="numba", integrator="rk2", diffusion="off", composition=None, time_dir=1.0)
    deep = RunFacts(mesh="nemo", vertical="z_level", **facts)
    node = RunFacts(mesh="fesom2", vertical="z_level", **facts)
    for name, run, text in (("iceberg", deep, "module 'iceberg' is not supported"),
                            ("sea_ice", deep, "conc_var is required"),
                            ("iceberg", node, "length_m is required")):
        assert text in refused(registry.resolve_modules, {name: {}}, run)


def test_healpix_allowed():
    assert resolve(section(), mesh="healpix").modules[0].capability.row_id == "iceberg_nodes"


@pytest.mark.parametrize("vertical, shape, change", [("z_level", DEEP, {}), ("2d", FLAT, SURFACE)])
def test_cell_sides_allowed(vertical, shape, change):
    """With velocities on the cell sides icebergs run in 3-D and in 2-D, whatever
    ``sample_interp``, which is ``leastsq`` there.  Red without the row, and with the check of the
    interpolation for this mesh."""
    got = resolve(section(**change), vertical=vertical, mesh="side", uv_interp="side",
                  sample_interp="leastsq")
    assert got.modules[0].capability.row_id == "iceberg_side"


@pytest.mark.parametrize("other", sorted(set(registry.BUILTIN_MODULES) - {"iceberg"}))
def test_no_other_module(other):
    """Mutant: a module left out of the table -> red."""
    facts = RunFacts(backend="numba", mesh="fesom2", vertical="z_level", integrator="rk2",
                     diffusion="off", composition=None, time_dir=1.0)
    text = refused(resources.check_pair_rules, {"iceberg": frozenset(), other: frozenset()}, facts)
    reason = {"windage": "the wind drift of a berg already contains the wind drag; valid: no "
                         "windage section",
              "stokes": "the wind drift of a berg has no term for the Stokes drift; valid: no "
                        "stokes section",
              "tides": "the drag on a berg is computed from the current of the run, which does not "
                       "hold the tide; valid: no tides section"}.get(
        other, "every particle of a run with icebergs is a berg; a run carries one particle type")
    assert text.startswith(f"modules: rule 'iceberg_{other}': ") and text.endswith(f": {reason}")


# ---------------------------------------------------------------------------
# 4. the preflight
# ---------------------------------------------------------------------------

def context(mod: Iceberg, *, columns=None, n=3, units="degC", layers=True, dt=HOUR, three_d=True,
            levels=LEVELS, kept=None, **facts):
    """The context of ``mod.preflight`` over the box, ``kept`` of its interfaces read; ``columns``
    ``{k: values}`` of the seed file."""
    mesh = cm.column_mesh(levels)
    if kept is not None:
        mesh.metadata = {**(mesh.metadata or {}), "sigma_full": np.asarray(levels)}
        mesh.sigma = np.asarray(levels, dtype=np.float64)[:kept]
    config = SimpleNamespace(
        modules=None, mode=SimpleNamespace(Fdrift3D=three_d, time_dir=1.0, var_u="u", var_v="v"),
        mesh=SimpleNamespace(type="fesom2"), data=SimpleNamespace(ts_convention="eos80"),
        numerics=SimpleNamespace(integrator="rk2", Dmin=0.1, z0b_min=1e-3,
                                 diffusion=SimpleNamespace(enabled=False, az_const=0.0,
                                                           var_az=None, seed=7)))
    ctx = pre.build_context(
        config, mesh, dt=dt, time_dir=1.0, integrator="rk2",
        time_units="seconds since 2000-01-01", calendar="standard", t_first=0.0, t_last=6000.0,
        n_particles=0, particle_offset=0, release_step=None, seed_path=None, first_record=None,
        primary_units={"temp": units, "salt": "psu"},
        primary_depths={"temp": layers is True, "salt": layers in (True, "salt")})
    ctx = dataclasses.replace(
        ctx, n_particles=n, release_z=facts.pop("release_z", np.zeros(n)),
        _seed_column=lambda k: np.asarray(columns[k], dtype=np.float64),
        **{"_mesh_share": lambda: 0.7, **facts})
    bound = SimpleNamespace(module=mod, name="iceberg", module_id=mod.module_id)
    return dataclasses.replace(ctx, _field_units=pre._bind_field_units(bound, ctx),
                               _field_has_depth=pre._bind_field_has_depth(bound, ctx))


def check(mod: Iceberg, **kw):
    return mod.preflight(context(mod, **kw))


def test_constants():
    """``gamma`` and the capsize ratio from the densities; ``gamma`` as given; kelvin.
    Mutants: the two drag coefficients exchanged -> red; ``rho_water`` in place of ``rho_berg``
    -> red."""
    const = dict(check(module()).constants)
    assert const["gamma"] == pytest.approx(0.01865901325647753, rel=1e-14)
    assert const["eps_c"] == pytest.approx(0.9216801769605457, rel=1e-14)
    assert const["ratio"] == 850.0 / 1025.0
    assert {k: const[k] for k in ("zero", "one", "rho", "q", "c_water", "slip_floor", "cb", "b1",
                                  "b2", "t_offset", "decay", "basal_keel", "gate", "side_kind",
                                  "england", "capsize", "grounding", "lock_on", "strength_on",
                                  "length_m", "width_m", "thickness_m", "scale")} == dict(
        zero=0, one=1, rho=850, q=1000, c_water=0.9, slip_floor=0.01, cb=0.58, b1=7.62e-3,
        b2=1.29e-3, t_offset=0, decay=1, basal_keel=1, gate=1, side_kind=0, england=0, capsize=1,
        grounding=1, lock_on=1, strength_on=1, length_m=1000, width_m=800, thickness_m=250,
        scale=1)
    const = check(module(gamma=0.02, coeffs="england2020", erosion="england2020",
                         side_melt="rackow2017",
                         basal_gate="none", basal_level="surface", capsize=False, grounding=False,
                         lock=False, scale=column(9)), units="K", columns={9: [1, 2, 3]}).constants
    assert {k: const[k] for k in ("gamma", "cb", "b1", "b2", "t_offset", "side_kind", "england",
                                  "gate", "basal_keel", "capsize", "grounding", "lock_on",
                                  "strength_on")} == dict(
        gamma=0.02, cb=0.57888, b1=0.0076032, b2=0.001296, t_offset=273.15, side_kind=2,
        england=1, gate=0, basal_keel=0, capsize=0, grounding=0, lock_on=0, strength_on=0)
    assert "scale" not in const
    assert const["lock_max_length_m"] == berg.NO_LIMIT == np.finfo(np.float64).max
    assert check(module(lock_max_length_m=80000)).constants["lock_max_length_m"] == 80000.0
    assert (const["three_eq"], const["slip_background"]) == (0.0, 0.0)
    const = check(module(**THREE, slip_background=0.05)).constants
    assert (const["three_eq"], const["gate"], const["slip_background"]) == (1.0, 0.0, 0.05)
    numbers = dict(basal_factor=2.0, side_factor=0.0, erosion_factor=0.5, heat_transfer=2e-3,
                   salt_transfer=5e-5, ice_temperature=-20.0)
    for change, want in ((dict(), dict(basal_factor=1.0, side_factor=1.0, erosion_factor=1.0)),
                         ({**THREE, **numbers}, numbers)):
        const = check(module(**change)).constants
        assert {k: const[k] for k in want} == want


def test_sizes_of_the_seeds():
    """The row is one of the seed file, also when two pulses repeat it.
    Mutant: the last bad row named -> red."""
    mod = module(thickness_m=column(9), scale=column(10))
    ones = np.ones(4)
    thick = np.array([250.0, 0.25, 40.0, 1001.0])
    tail = ("; sizes are in metres; valid: length_m and width_m in [1, 500000], thickness_m in "
            "[1, 1000]")
    assert refused(check, mod, columns={9: thick, 10: ones}) == (
        "thickness_m of 2 of 4 bergs is outside [1, 1000] m, the first in seed row 2 (0.25)" + tail)
    assert refused(check, mod, columns={9: np.tile(thick, 2), 10: np.tile(ones, 2)}) == (
        "thickness_m of 4 of 8 bergs is outside [1, 1000] m, the first in seed row 2 (0.25)" + tail)
    assert refused(check, mod, columns={9: 100 * ones, 10: [1, 2, 0, 1]}) == (
        "scale of 1 of 4 bergs is not above 0, the first in seed row 3 (0); valid: the number of "
        "bergs of the particle, > 0")
    check(mod, columns={9: 100 * ones, 10: 0.5 * ones})


def test_narrow_bergs():
    """Sides in km beside a thickness in m: a warning with the number of bergs narrower than a
    tenth of their thickness and the three sizes of the first one; the run goes on.

    Mutants: the limit at the capsize ratio -> red (the berg of 24 m); the shorter side not looked
    for -> red (row 3)."""
    def told(length, width):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            check(module(length_m=column(7), width_m=column(8)), columns={7: length, 8: width})
        return [str(w.message) for w in caught]
    assert told([2285.0, 1523.0, 25.0], [30.0, 25.0, 1523.0]) == []
    assert told([2285.0, 2.2855, 24.0], [1523.0, 1.5237, 1523.0]) == [
        "modules.iceberg: 2 of 3 bergs are narrower than 0.1 of their thickness, the first in seed "
        "row 2 (length_m 2.2855, width_m 1.5237, thickness_m 250); such a berg rolls over and "
        "over; all three sizes are in metres"]
    assert len(told([24.0], [1523.0])) == 1


def test_release_at_the_surface():
    assert refused(check, module(), release_z=np.array([0.0, 5.0, 7.0])) == (
        "release depth 5 m in seed row 2; valid: 0 (an iceberg floats at the sea surface)")


def test_time_step():
    """A step longer than a day gives a warning and no refusal.  Mutant: the refusal -> red."""
    def told(dt):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            check(module(), dt=dt)
        return [str(w.message) for w in caught]
    assert told(DAY) == []
    for dt, what in ((DAY + 1.0, "86401"), (30 * DAY, "2.592e+06")):
        (text,) = told(dt)
        assert text.startswith(f"modules.iceberg: numerics.dt {what} s is longer than a day: a step")


def test_pieces_per_step():
    """The mean number of pieces in a step is a run constant, at most 8.  Mutants: the limit not
    looked at -> red; the rate taken per step -> red."""
    const = check(module(**BREAKS), dt=6 * HOUR).constants
    assert (const["lam"], const["frag"]) == (1.0, berg.fragment_factor(1e8, 1025.0))
    const = check(module(**BREAKS, breakup_rate_per_day=8, breakup_youngs_modulus=1e7,
                         rho_water=1030.0), dt=DAY).constants
    assert (const["lam"], const["frag"]) == (8.0, berg.fragment_factor(1e7, 1030.0))
    assert refused(check, module(**BREAKS, breakup_rate_per_day=40), dt=6 * HOUR) == (
        "breakup_rate_per_day: 40 makes 10 breakups per step of 21600 s; valid: at most 8 per step "
        "(a shorter numerics.dt or a smaller rate)")
    assert not {"lam", "frag", "foot"} & set(check(module()).constants)


def test_constants_of_the_foot():
    """``l`` and ``l_f`` per power of the thickness, from the moduli and both densities.  Mutant:
    the default of the yield stress in place of the setting -> red."""
    const = check(module(**FOOT)).constants
    assert (const["frag"], const["foot"], "lam" in const) == (
        berg.fragment_factor(1e7, 1025.0), berg.foot_factor(1e7, 2.5e5, 850.0, 1025.0), False)
    const = check(module(**FOOT, breakup_youngs_modulus=1e8, breakup_yield_stress=5e5, rho_berg=880,
                         rho_water=1030)).constants
    assert (const["frag"], const["foot"]) == (
        berg.fragment_factor(1e8, 1030.0), berg.foot_factor(1e8, 5e5, 880.0, 1030.0))


def test_top_interface():
    assert refused(check, module(), levels=[z + 2.0 for z in LEVELS]) == (
        "icebergs need the sea surface at the top interface (z_levels[0] = 0); the mesh's "
        "z_levels[0] is 2 m; valid: a mesh whose first interface is 0")
    check(module(FLAT, **SURFACE), levels=[z + 2.0 for z in LEVELS], three_d=False)


def test_bed():
    assert refused(check, module(), depth=np.zeros(25)) == (
        "grounding needs the bed depth and the mesh has none (zbar_n_bottom of the FESOM2 mesh "
        "file; a depth variable or 3-D output on HEALPix; a bathymetry or a mesh file with levels "
        "on a C-grid); valid: a mesh with depths, or grounding: false")
    check(module(grounding=False), depth=np.zeros(25))


def test_deepest_keel():
    """The smallest ``max_levels`` that reaches the deepest keel.  Mutant: one level less -> red."""
    text = "mode.max_levels 12 ends at 100 m and the deepest keel is at 207.3 m; valid: "
    assert refused(check, module(), kept=12) == text + "no max_levels"
    deeper = LEVELS + [280.0, 340.0]
    assert refused(check, module(), levels=deeper, kept=12) == (
        text + "max_levels of at least 17, or no max_levels")
    assert "at least 17" in refused(check, module(), levels=deeper, kept=16)
    check(module(), levels=deeper, kept=17)
    check(module(**SURFACE), levels=deeper, kept=2)      # nothing below the top layer is read
    check(module(thickness_m=900.0))                     # an uncut table ends where it ends
    # the keel exactly at an interface is enough for the averages; the temperature at the keel lies
    # between the middles of the layers above and below it
    exact = dict(thickness_m=125.0, rho_berg=820.0)      # draft 100 m
    check(module(**exact, basal_level="surface"), levels=deeper, kept=12)
    assert refused(check, module(**exact), levels=deeper, kept=12) == (
        "mode.max_levels 12 ends at 100 m and the deepest keel is at 100.0 m, whose temperature is "
        "taken between the middles of two layers (basal_level: keel); valid: max_levels of at least "
        "13, or no max_levels")
    check(module(**exact), levels=deeper, kept=13)


@pytest.mark.parametrize("change, layers, text", [
    ({}, "salt", "basal_level: keel reads temp below the surface, and the variable has no layers; "
                 "valid: a temp_var with layers, or basal_level: surface"),
    ({"basal_level": "surface"}, "salt",
     "side_melt: merino2016 reads temp below the surface, and the variable has no layers; valid: a "
     "temp_var with layers, or side_melt: neshyba_josberger1980"),
    ({"side_melt": "rackow2017", "basal_level": "surface"}, "salt",
     "side_melt: rackow2017 reads temp below the surface, and the variable has no layers; valid: a "
     "temp_var with layers, or side_melt: neshyba_josberger1980"),
], ids=["keel", "side", "rackow2017"])
def test_variables_with_layers(change, layers, text):
    assert refused(check, module(**change), layers=layers) == text
    check(module(**{**change, **SURFACE}), layers=layers)


def test_salinity_with_layers():
    """Mutant: the layers of the salinity at the keel not looked for -> red."""
    mod = module(**THREE)
    ctx = context(mod)
    ctx = dataclasses.replace(ctx, _field_has_depth=lambda _s, role: role != "s_keel")
    assert refused(mod.preflight, ctx) == (
        "basal_level: keel reads salt below the surface, and the variable has no layers; valid: a "
        "salt_var with layers, or basal_level: surface")
    mod = module(side_melt="rackow2017")
    ctx = context(mod)
    ctx = dataclasses.replace(ctx, _field_has_depth=lambda _s, role: role != "s_mean")
    assert refused(mod.preflight, ctx) == (
        "side_melt: rackow2017 reads salt below the surface, and the variable has no layers; valid: a "
        "salt_var with layers, or side_melt: neshyba_josberger1980")


@pytest.mark.parametrize("units, has", [(None, "no units attribute"), ("degF", "units 'degF'")])
def test_temperature_units(units, has):
    assert refused(check, module(), units=units) == (
        f"the temperature variable temp has {has}; valid: K, kelvin, Kelvin, degC, deg_C, "
        "degree_C, degrees_C, degree_Celsius, degrees_Celsius, celsius, Celsius, C, grad C, °C")
    check(module(decay=False), units=units)


def test_mass_in_quanta():
    """At least one quantum, below 2**53.  1.7e11 kg is the mass of the berg of :data:`BASE`."""
    assert refused(check, module(mass_quantum_kg=1e12)) == (
        "the mass of 1 of 1 bergs is below one quantum of 1e+12 kg, the first in seed row 1; "
        "valid: a smaller mass_quantum_kg")
    small = module(mass_quantum_kg=1e-5, scale=column(10))
    assert refused(check, small, columns={10: [0.01, 1.0]}) == (
        "the mass of 1 of 2 bergs is 2**53 or more quanta of 1e-05 kg, the first in seed row 2; "
        "valid: a larger mass_quantum_kg")
    check(module(mass_quantum_kg=1.7e11))


def test_regional_mesh():
    """The reader's word for a cut mesh first, else the covered area, which is formed only where
    it decides.  Mutants: the switch not read -> red; the area formed for a cut mesh -> red."""
    tail = (", so some of its edges are open water and not coast, and the mesh does not say which; "
            "valid: a global mesh, or boundaries_as_coast: true to hold bergs at every edge")

    def never():
        raise AssertionError("the area is not needed")
    assert refused(check, module(), _mesh_share=lambda: 0.041) == (
        "the mesh covers 4.1 % of the globe" + tail)
    assert refused(check, module(), mesh_cut="a regional extract (healpix_index)",
                   _mesh_share=never) == (
        "the mesh is cut out of a larger one (a regional extract (healpix_index))" + tail)
    check(module(), _mesh_share=lambda: 0.55)
    check(module(boundaries_as_coast=True), mesh_cut="mesh.crop_bbox", _mesh_share=never)
    # a mesh that knows its open edges
    check(module(), open_edges_known=True, _mesh_share=never)
    assert refused(check, module(boundaries_as_coast=True), open_edges_known=True) == (
        "boundaries_as_coast: true, and this mesh knows its open edges: bergs leave there and slide "
        "along the coast; valid: no boundaries_as_coast")


@pytest.mark.parametrize("prop, change, text", [
    ("berg_mass", {"quantum": 500.0}, "statistics.weights.quantum 500.0 differs from "
                                      "mass_quantum_kg 1000.0; valid: the same value"),
    ("berg_dmelt", {"quantum": 500.0}, "statistics.weights.quantum 500.0 differs from "
                                       "mass_quantum_kg 1000.0; valid: the same value"),
    ("berg_dmelt", {"units": "t"}, "statistics.weights.units t; valid: kg (berg_dmelt is in kg)"),
    ("berg_mass", {"max": 1.6e11}, "statistics.weights.max 160000000000.0 is below the mass of the "
                                   "largest berg, 170000000000.0 kg; valid: at least that"),
    ("berg_mass", {}, None), ("berg_dmelt", {"max": 1e9}, None),
    ("berg_length", {"quantum": 1.0, "units": "m"}, None),
], ids=["mass_quantum", "dmelt_quantum", "units", "max", "mass", "dmelt", "other"])
def test_statistics_weights(prop, change, text):
    weights = {"property": prop, "quantum": 1000.0, "max": 1.7e11, "units": "kg", **change}
    if text is None:
        check(module(), _statistics_weights=weights)
    else:
        assert refused(check, module(), _statistics_weights=weights) == text


def test_notes():
    mod = module(thickness_m=column(9), scale=column(10))
    cols = {9: [40.0, 250.0], 10: [2000.0, 1.0]}
    assert check(mod, columns=cols).notes == (
        "sizes: length 1000 m, width 800 m, thickness 40-250 m, draft 33.17-207.3 m; bergs per "
        "particle 1-2000",
        "current draft_mean, wind drift gamma 0.018659; melt: coefficients "
        "martin_adcroft2010, basal law weeks_campbell1973 at "
        "the keel with the slip against the current at the keel, background speed 0 m/s, only "
        "above the freezing point, side merino2016, erosion martin_adcroft2010, "
        "factors basal 1, side 1, "
        "erosion 1; capsize on, grounding on",
        "breakup: none; 1 of 2 bergs are longer than three fragment lengths and would lose "
        "fragments: they live too long in this run (breakup: england2020)",
        "ice lock: concentration 0.86-0.90 and strength 7000-10000 N/m, from the volume",
        "state: 144 bytes per particle")
    notes = check(module(lock=False, ice_stream=None), beaching_enabled=True,
                  bed_stepped=True).notes
    assert notes[2:-1] == (
        "ice lock off", "no ice stream: erosion as in open water",
        "numerics.beaching has no effect on icebergs",
        "bed: stepped, the lower interface of the deepest level with data (the store has no depth "
        "variable)")
    assert "melt: off" in check(module(decay=False)).notes[1]
    assert [check(module(lock_max_length_m=80000, lock_strength=strength)).notes[2]
            for strength in (True, False)] == [
        "ice lock: concentration 0.86-0.90 and strength 7000-10000 N/m, from the volume; bergs "
        "longer than 80000 m are not carried by the ice",
        "ice lock: concentration 0.86-0.90; bergs longer than 80000 m are not carried by the ice"]
    assert ("basal law three_equation at the keel with the slip against the current at the keel, "
            "background speed 0.05 m/s, heat transfer 0.0011, salt transfer 5e-05, ice at -15 "
            "degC, side merino2016, erosion martin_adcroft2010, factors "
            "basal 1.5, side 1, erosion 0; ") in check(
        module(**THREE, slip_background=0.05, salt_transfer=5e-5, basal_factor=1.5,
               erosion_factor=0)).notes[1]
    for change, words in (({}, "current over the draft, "),
                          (SURFACE, "current of the top layer, ")):
        assert "with the slip against the " + words in check(
            module(**{"slip_ref": "current", **change})).notes[1]


def test_note_of_the_breakup():
    """The breakup in effect; without one, the bergs longer than 1150.87 m at 250 m thickness, if
    there are any.  Mutants: the length compared with ``l`` -> red; a berg given by numbers counted
    once for all particles -> red."""
    def told(columns=None, **kw):
        return [n for n in check(module(**kw), columns=columns).notes if n.startswith("breakup")]
    assert told(**BREAKS) == ["breakup: england2020, 4 per day, Young's modulus 1e+08 Pa"]
    assert told(**BREAKS, breakup_rate_per_day=0.5, breakup_youngs_modulus=1.5e7) == [
        "breakup: england2020, 0.5 per day, Young's modulus 1.5e+07 Pa"]
    assert told(**FOOT) == [
        "breakup: huth2022, Young's modulus 1e+07 Pa, yield stress 250000 Pa"]
    text = ("breakup: none; {} bergs are longer than three fragment lengths and would lose "
            "fragments: they live too long in this run (breakup: england2020)")
    lengths = {"length_m": column(7), "width_m": column(8)}
    assert told({7: [1150.0, 1152.0, 900.0], 8: [500.0, 500.0, 5000.0]}, **lengths) == [
        text.format("2 of 3")]
    assert told({7: [1150.0, 1000.0, 900.0], 8: [500.0] * 3}, **lengths) == told() == []
    assert told(length_m=1152.0) == [text.format("3 of 3")]
    assert "state: 152 bytes per particle" in check(module(**BREAKS)).notes
    assert "state: 176 bytes per particle" in check(module(**FOOT)).notes


def test_attributes():
    """Every setting in effect but the seed, which the core writes, and the fixed numbers.
    Mutants: ``gamma`` left out where it is derived -> red; the seed written -> red."""
    mod = module(length_m=column(7), lock=False, ice_stream=None)
    pf = check(mod, columns={7: [900.0]}, bed_stepped=True)
    out = mod.attributes(pf, RunSubsteps(1, HOUR))
    assert set(berg.KEYS) - {k[8:] for k in out} == {
        "ice_stream", "lock_max_length_m", "bed_map", *berg._LAW_KEYS["three_equation"],
        *berg._BREAKUP_KEYS["england2020"], *berg._BREAKUP_KEYS["huth2022"]}
    assert out["iceberg_breakup"] == "none"
    assert {k: out[f"iceberg_{k}"] for k in ("length_m", "width_m", "lock", "decay", "gamma",
                                            "boundaries_as_coast", "bed", "rho_air")} == {
        "length_m": "seed column 7", "width_m": 800.0, "lock": "off", "decay": "on",
        "gamma": pf.constants["gamma"], "boundaries_as_coast": "off", "bed": "stepped",
        "rho_air": 1.2}
    assert (out["iceberg_lock_conc_limits"], out["iceberg_lock_strength_limits"]) == (
        (0.86, 0.90), (7000.0, 10000.0))
    assert pre._check_attributes("iceberg", out) == out
    assert "iceberg_bed" not in mod.attributes(check(mod, columns={7: [900.0]}), None)
    assert (out["iceberg_basal_law"], out["iceberg_slip_background"], out["iceberg_basal_gate"],
            out["iceberg_berg_temperature"]) == ("weeks_campbell1973", 0.0, "freezing", -4.0)
    mod = module(**THREE, slip_background=0.05, salt_transfer=5e-5, side_factor=2)
    out = mod.attributes(check(mod), None)
    assert not {"iceberg_basal_gate", "iceberg_berg_temperature"} & set(out)
    assert {k: out[f"iceberg_{k}"] for k in (
        "basal_law", "slip_background", "heat_transfer", "salt_transfer", "ice_temperature",
        "basal_factor", "side_factor", "erosion_factor")} == {
        "basal_law": "three_equation", "slip_background": 0.05, "heat_transfer": 1.1e-3,
        "salt_transfer": 5e-5, "ice_temperature": -15.0, "basal_factor": 1.0, "side_factor": 2.0,
        "erosion_factor": 1.0}
    mod = module(**BREAKS, breakup_rate_per_day=2, seed=11)
    out = mod.attributes(check(mod), None)
    assert {k: v for k, v in out.items() if k.startswith(("iceberg_breakup", "iceberg_seed"))} == {
        "iceberg_breakup": "england2020", "iceberg_breakup_rate_per_day": 2.0,
        "iceberg_breakup_youngs_modulus": 1e8}
    mod = module(**FOOT, breakup_yield_stress=1e5)
    out = mod.attributes(check(mod), None)
    assert {k: v for k, v in out.items() if k.startswith(("iceberg_breakup", "iceberg_seed"))} == {
        "iceberg_breakup": "huth2022", "iceberg_breakup_youngs_modulus": 1e7,
        "iceberg_breakup_yield_stress": 1e5}
    mod = module(lock_max_length_m=80000)
    assert mod.attributes(check(mod), None)["iceberg_lock_max_length_m"] == 80000.0
    mod = module(bed_map={"map": "bed", "under": "centre"})
    pf = check(mod, maps={"bed": "relief.nc, z"}, bed_stepped=True)
    out = mod.attributes(pf, None)
    assert {k: v for k, v in out.items() if k.startswith("iceberg_bed")} == {
        "iceberg_bed": "map", "iceberg_bed_map": "relief.nc, z, centre"}
    assert ("bed: the map bed (relief.nc, z), the depth at the centre; the mesh where the map has "
            "no value") in pf.notes
    assert [n[:25] for n in pf.notes if n.startswith("bed")] == ["bed of the mesh: stepped,",
                                                                 "bed: the map bed (relief."]


# ---------------------------------------------------------------------------
# 5. the lines at the end of a job
# ---------------------------------------------------------------------------

def _arrays(status, **counters):
    n = len(status)
    return {**{name: np.zeros(n, np.int32) for name, _text in berg._COUNTERS},
            "status0": np.asarray(status), "status": np.asarray(status),
            **{f"berg_n_{k}": np.asarray(v, dtype=np.int32) for k, v in counters.items()}}


def test_leg_summary():
    assert module().leg_summary(_arrays([6, 6, 7, 8, 3], grounded=[1, 2, 3, 0, 0],
                                        refloated=[1, 1, 0, 0, 0], capsized=[0, 4, 0, 0, 0],
                                        held=[0, 0, 0, 5, 6], slid=[7, 0, 1, 0, 0],
                                        locked=[0, 9, 0, 0, 4])) == (
        "iceberg: 2 drifting, 1 aground, 1 melted; went aground 6 times, refloated 2, capsized 4, "
        "held at a coast in 11 steps, slid along one in 8, in the grip of the ice in 13 steps")


def test_leg_summary_of_the_breakup():
    """The mass broken off in kg.  Mutant: the quanta printed -> red."""
    arrays = {**_arrays([6, 8]), "berg_calved": np.array([281_457_911, 0])}
    assert module(**BREAKS).leg_summary(arrays).endswith(
        "in the grip of the ice in 0 steps, 281457911000 kg calved")
    assert module(**BREAKS, mass_quantum_kg=500).leg_summary(arrays).endswith(
        ", 140728955500 kg calved")
    assert module(**FOOT).leg_summary(arrays).endswith(", 281457911000 kg calved")
    assert "calved" not in module().leg_summary(_arrays([6, 8]))


def test_leg_monitor():
    """The share of the berg steps without a sample, over the steps of this job; a melted berg
    has no steps.  Mutants: status 7 not counted -> red; the counts of an earlier job added ->
    red; ``>=`` for the share -> red."""
    def told(*steps):
        watch = module().leg_monitor(HOUR)
        for s in steps:
            watch.update(s)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            assert watch.summary() is None
        return [str(w.message) for w in caught]
    # one step of a fresh run
    assert told(_arrays([6, 7, 8, 6], no_wind=[1, 1, 0, 0])) == [
        "modules.iceberg: 67% of the berg steps of this job had no usable wind (no wind drift and "
        "too little erosion); berg_n_no_wind has the steps per berg"]
    # a resumed job without a gap of its own
    assert told(*[_arrays([6, 6], no_water=[40, 7])] * 3) == []
    # 1 of 100 steps is not above 1 %, 2 of 100 are
    clean, gap = _arrays([6] * 100), _arrays([6] * 100, no_bed=[1] + [0] * 99)
    assert told(clean) == told(gap) == []
    assert "no_bed" in told(_arrays([6] * 100, no_bed=[1, 1] + [0] * 98))[0]
    assert told() == []


# ---------------------------------------------------------------------------
# 6. configured runs: kelp info and kelp run refuse alike
# ---------------------------------------------------------------------------

def case(tmp, *, seeds=None, wind_every=HOUR, ice_every=HOUR, ocean_every=HOUR, roles=None,
         streams=("atmos", "ice"), mode=None, numerics=None, scalars_2d=False, **settings) -> Path:
    """A 3-D run of one berg over the box; its section is :data:`BASE` with every edge a coast."""
    tmp = Path(tmp)
    values = {"temp": (lambda z: 1.0 - 0.01 * z, "degC"), "salt": (lambda z: 34.0 + 0.0 * z, "psu")}
    flat = {k: (np.full(6, 1.0), u) for k, (_f, u) in values.items()}
    mesh, data = cm.column_files(
        tmp, LEVELS, n_time=6, t0="2005-01-01 00:00:00", record_dt=ocean_every,
        **({"scalars_2d": flat} if scalars_2d else {"scalars": values}))
    grid = {"lon": np.arange(3.0, 7.1, 1.0), "lat": np.arange(3.0, 7.1, 1.0)}
    wind = sd.wind_file(tmp / "wind.nc", np.arange(6) * wind_every, 5.0, 3.0, **grid)
    times = np.arange(6) * ice_every
    ice = {name: (("time", "nod2"), np.full((6, 25), value)) for name, value in
           (("a_ice", 0.5), ("uice", 0.1), ("vice", 0.0), ("m_ice", 0.4))}
    xr.Dataset(ice, coords=sd._time(times)).to_netcdf(tmp / "ice.nc")
    roles = roles or {"conc": "a_ice", "u": "uice", "v": "vice", "volume": "m_ice"}
    entries = {"atmos": sd.stream(wind, sd.WIND_ROLES),
               "ice": sd.stream(tmp / "ice.nc", roles, reader="fesom2")}
    cfg = cm.column_config(
        tmp, mesh, data, cm.seed_rows([0.0]) if seeds is None else seeds, dt=HOUR, n_steps=2,
        mode=mode, numerics={"sample_interp": "barycentric", **(numerics or {})},
        modules={"iceberg": section(**{"boundaries_as_coast": True, **settings})})
    return _edit(cfg, data={"aux_streams": {s: entries[s] for s in streams}})


def refusal(cfg: Path) -> str:
    """The refusal of the run, the same as that of ``kelp info``, with no output written."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        text = refused(_run, cfg)
        assert info_error(cfg) == text
    assert not list(cfg.parent.glob("out*"))
    return text


def test_info(tmp_path):
    """The notes stand in ``kelp info``; a second module of another particle type is refused."""
    text = _info(case(tmp_path))
    assert "iceberg 1 (id 41)" in text
    assert "modules.iceberg:   sizes: length 1000 m, width 800 m, thickness 250 m, " in text
    assert "modules.iceberg:   state: 144 bytes per particle" in text
    assert "not carried by the ice" not in text
    assert "bergs longer than 80000 m are not carried by the ice" in _info(
        _edit(tmp_path / "config.yaml", modules={"iceberg": {**yaml.safe_load(
            (tmp_path / "config.yaml").read_text())["modules"]["iceberg"],
            "lock_max_length_m": 80000}}))
    assert "numerics.beaching has no effect" not in text
    beached = _edit(tmp_path / "config.yaml", numerics={"beaching": {"enabled": True}})
    assert "modules.iceberg:   numerics.beaching has no effect on icebergs" in _info(beached)


def _yaml_blocks(heading: str) -> list:
    """All YAML blocks below ``heading`` (a ``### `` heading) of ``docs/iceberg.md`` and its pages."""
    docs = Path(__file__).resolve().parents[1] / "docs"
    pages = [docs / "iceberg.md", *sorted((docs / "iceberg").glob("*.md"))]
    text, = [t for t in (p.read_text() for p in pages) if f"### {heading}\n" in t]
    part = text.split(f"### {heading}\n")[1].split("\n## ")[0].split("\n### ")[0]
    return [block.split("```")[0] for block in part.split("```yaml\n")[1:]]


def _blocks(heading: str) -> list:
    """The sections ``modules.iceberg`` of the YAML blocks below ``heading`` of the guide."""
    return [yaml.safe_load(raw)["modules"]["iceberg"] for raw in _yaml_blocks(heading)]


@pytest.mark.parametrize("block, texts", [
    (0, ("basal law weeks_campbell1973 ", "background speed 0 m/s",
         "factors basal 1, side 1, erosion 1")),
    (1, ("basal law three_equation ", "background speed 0.03 m/s", "ice at -15 degC")),
    (2, ("basal law weeks_campbell1973 ", "factors basal 1, side 1, erosion 0")),
], ids=["weeks_campbell1973", "three_equation", "one_term_off"])
def test_blocks_of_the_guide(tmp_path, block, texts):
    """The three ready blocks of ``docs/iceberg.md`` are taken as they stand, and ``kelp info``
    prints what they choose."""
    blocks = _blocks("3.1 Choosing the melt")
    assert len(blocks) == 3
    text = _info(case(tmp_path, seeds=_seeds(1000.0, 800.0, 250.0), **blocks[block]))
    assert all(t in text for t in texts), text


def test_breakup_and_chain_blocks_of_the_guide(tmp_path):
    """The ``huth2022`` block (§10.2) and the three complete configurations of the meltwater chain
    (§11.2) parse cleanly, and ``kelp info`` reports the configured breakup on the iceberg blocks."""
    huth_blocks = _blocks("10.2 `breakup: huth2022`")
    assert len(huth_blocks) == 1
    (tmp_path / "huth").mkdir()
    info_huth = _info(case(tmp_path / "huth", seeds=_seeds(1000.0, 800.0, 250.0, 1.0),
                           **huth_blocks[0]))
    assert "breakup: huth2022, Young's modulus 1e+07 Pa, yield stress 250000 Pa" in info_huth
    assert "state: 176 bytes per particle" in info_huth

    chain_raw = _yaml_blocks("11.2 Complete configurations for runs A, B, and C")
    assert len(chain_raw) == 3
    parsed = []
    for idx, raw in enumerate(chain_raw):
        cfg_path = tmp_path / f"chain_{idx}.yaml"
        cfg_path.write_text(raw, encoding="utf-8")
        parsed.append(load_config(str(cfg_path)))
    run_a, run_b, run_c = parsed
    assert run_a.modules["iceberg"]["breakup"] == "england2020"
    assert run_b.modules["iceberg"]["breakup"] == "none"
    assert run_c.modules == {} and run_c.statistics is not None
    assert run_c.numerics.diffusion.az_enabled and run_c.numerics.diffusion.az_const == 1.0e-4

    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    info_a = _info(case(tmp_path / "a", seeds=_seeds(3000.0, 2000.0, 250.0, 1.0),
                        **run_a.modules["iceberg"]))
    assert "breakup: england2020, 4 per day, Young's modulus 1e+08 Pa" in info_a
    assert "state: 152 bytes per particle" in info_a
    info_b = _info(case(tmp_path / "b", seeds=_seeds(1000.0, 800.0, 250.0, 1.0),
                        **run_b.modules["iceberg"]))
    assert "state: 144 bytes per particle" in info_b


def _seeds(*columns, z=0.0):
    return cm.seed_rows([z], columns=[[c] for c in columns])


_CONFIGURED = {
    "no_wind_stream": (dict(streams=("ice",)),
                       "modules.iceberg: the configuration has no data.aux_streams.atmos, from which "
                       "the module reads the roles 'u10', 'v10'; valid: add that stream entry "
                       "(configured: ice)"),
    "flat": (dict(mode={"Fdrift3D": False, "Fdrift2D": True}),
             "modules.iceberg: current: draft_mean averages the current over the draft and needs all "
             "layers; valid: mode.Fdrift3D: true, or for surface output only current: surface with "
             "side_melt: neshyba_josberger1980, basal_level: surface and slip_ref: current"),
    "size": (dict(seeds=_seeds(1000.0, 0.8, 250.0), width_m=column(8)),
             "modules.iceberg: width_m of 1 of 1 bergs is outside [1, 500000] m, the first in seed "
             "row 1 (0.8); sizes are in metres; valid: length_m and width_m in [1, 500000], "
             "thickness_m in [1, 1000]"),
    "regional": (dict(boundaries_as_coast=False), None),
    "no_ice": (dict(ice_stream=None),
               "modules.iceberg: lock: true needs ice_stream, the stream of the sea ice (conc, u, v) "
               "in data.aux_streams; valid: ice_stream: <name>, or lock: false (bergs then never "
               "move with the ice and no ice damps their erosion)"),
    "no_volume": (dict(roles={"conc": "a_ice", "u": "uice", "v": "vice"}),
                  "modules.iceberg: data.aux_streams.ice has no variable for the role 'volume', "
                  "which the module reads; valid: add 'volume' under "
                  "data.aux_streams.ice.variables (it has conc, u, v)"),
    "diffusion": (dict(numerics={"diffusion": {"enabled": True}}),
                  "row 'iceberg_diffusion': numerics.diffusion.enabled: true; a random walk "
                  "stands for unresolved eddies acting on water parcels, not on a berg of hundreds "
                  "of metres; valid: numerics.diffusion.enabled: false"),
    "max_levels": (dict(mode={"max_levels": 12}, thickness_m=125.0),
                   "modules.iceberg: mode.max_levels 12 ends at 100 m and the deepest keel is at "
                   "103.7 m; valid: max_levels of at least 13, or no max_levels"),
    "depth": (dict(seeds=_seeds(z=5.0)), "modules.iceberg: release depth 5 m in seed row 1; valid: "
                                         "0 (an iceberg floats at the sea surface)"),
    "sample_interp": (dict(numerics={"sample_interp": "leastsq"}),
                      "modules.iceberg: the mean of 'temp' over a depth is taken with "
                      "numerics.sample_interp barycentric or nearest (got leastsq)"),
    "no_temp": (dict(temp_var="thetao"),
                "modules.iceberg: temp_var: the variable 'thetao' is not in the run's dataset "
                "(needed once per step for t_top); valid: a variable of data.ncinput or "
                "data.ncinput_scalars (there: salt, ssh, temp, unod, vnod, w)"),
    "no_salt": (dict(salt_var="so"),
                "modules.iceberg: salt_var: the variable 'so' is not in the run's dataset (needed "
                "once per step for s_top); valid: a variable of data.ncinput or "
                "data.ncinput_scalars (there: salt, ssh, temp, unod, vnod, w)"),
    "gate_with_three_equations": (dict(basal_law="three_equation", basal_gate="freezing"),
                                  "modules.iceberg: " + GATE.format("freezing")),
    "three_equations_without_salt": (
        dict(basal_law="three_equation", salt_var="so"),
        "modules.iceberg: salt_var: the variable 'so' is not in the run's dataset (needed once per "
        "step for s_keel); valid: a variable of data.ncinput or data.ncinput_scalars (there: salt, "
        "ssh, temp, unod, vnod, w)"),
    "ice_temperature_with_the_law_of_weeks_campbell": (
        dict(ice_temperature=-10.0),
        "modules.iceberg: " + OTHER.format("ice_temperature", -10.0)),
    "limit_without_lock": (dict(lock=False, lock_max_length_m=80000.0),
                           "modules.iceberg: " + NO_LOCK),
    "limit": (dict(lock_max_length_m=0), "modules.iceberg: lock_max_length_m: 0; valid: a finite "
                                         "number > 0 (m)"),
    "factor": (dict(basal_factor=-1.0), "modules.iceberg: basal_factor: -1.0; valid: a number in "
                                        "[0, 100] (0 switches the term off)"),
    "background": (dict(slip_background=0.31),
                   "modules.iceberg: slip_background: 0.31; valid: a number in [0, 0.3] (m s-1)"),
    "edge_leastsq": (dict(numerics={"uv_interp": "edge_leastsq"}), "(got edge_leastsq)"),
    "no_layers": (dict(scalars_2d=True),
                  "modules.iceberg: basal_level: keel reads temp below the surface, and the variable "
                  "has no layers; valid: a temp_var with layers, or basal_level: surface"),
    "breakup_rate_with_none": (dict(breakup_rate_per_day=4.0),
                               "modules.iceberg: " + OTHER_BREAKUP.format(
                                   "breakup_rate_per_day", 4.0, "england2020", "none")),
    "breakup_modulus_with_none": (dict(breakup_youngs_modulus=1e8),
                                  "modules.iceberg: " + OTHER_BREAKUP.format(
                                      "breakup_youngs_modulus", 1e8,
                                      "england2020 or huth2022", "none")),
    "breakup_yield_stress_with_england": (
        dict(breakup="england2020", breakup_yield_stress=1e5),
        "modules.iceberg: " + OTHER_BREAKUP.format(
            "breakup_yield_stress", 1e5, "huth2022", "england2020")),
    "breakup_huth_without_decay": (
        dict(breakup="huth2022", decay=False),
        "modules.iceberg: breakup: huth2022 needs decay: true (the foot under the waterline grows "
        "by the erosion); valid: decay: true, or breakup: england2020"),
    "breakup_too_many_per_step": (
        dict(breakup="england2020", breakup_rate_per_day=40.0, wind_every=6 * HOUR,
             ice_every=6 * HOUR, ocean_every=6 * HOUR, numerics={"dt": 6 * HOUR}),
        "modules.iceberg: breakup_rate_per_day: 40 makes 10 breakups per step of 21600 s; valid: "
        "at most 8 per step (a shorter numerics.dt or a smaller rate)"),
}


@pytest.mark.parametrize("name", _CONFIGURED)
def test_refused_before_any_output(tmp_path, name):
    """Mutant: a check removed -> red."""
    change, want = _CONFIGURED[name]
    text = refusal(case(tmp_path, **change))
    if want is None:
        # the areas are those of the mesh file, which this box writes as 1 m2 per element
        assert text.startswith("modules.iceberg: the mesh covers ") and text.endswith(
            "valid: a global mesh, or boundaries_as_coast: true to hold bergs at every edge")
    elif want.startswith("modules."):
        assert text == want
    else:
        assert text.endswith(want), text


@pytest.mark.parametrize("change, key, limit, roles", [
    (dict(wind_every=DAY), "max_forcing_interval_h", 21600, {"u10"}),
    (dict(ocean_every=2 * DAY), "ocean_max_interval_d", 86400, {"unod", "t_top", "s_top"}),
    (dict(ice_every=2 * DAY), "ice_max_interval_d", 86400, {"conc", "volume"}),
    (dict(ocean_every=2 * DAY, decay=False), "ocean_max_interval_d", 86400, {"unod"})],
    ids=["wind", "ocean", "ice", "ocean_no_decay"])
def test_records_far_apart_warn(tmp_path, change, key, limit, roles):
    """Records further apart than a key says give a warning that names it, and the run goes on; none
    with a larger key.  Mutants: a refusal -> red; a ``cadence_key`` missing
    -> red; one text for every role -> red."""
    texts = interval_warnings(case(tmp_path / "a", **change))
    assert texts and all(t.endswith(long_interval("iceberg", key, limit)) for t in texts), texts
    named = [t.split(": the interval")[0].split("role")[1].lstrip("s ").split(", ") for t in texts]
    assert len(texts) == 1 and roles <= set(named[0]), texts
    assert interval_warnings(case(tmp_path / "b", **change, **{key: 48.0})) == []


def test_seed_file_without_the_sizes(tmp_path):
    cfg = case(tmp_path, seeds=[(5.0, 5.0, 0.0)] * 2, length_m=column(7))
    doc = yaml.safe_load(cfg.read_text())
    name = Path(doc["data"]["inicloud"])
    assert refusal(cfg) == (f"modules.iceberg: seed file '{name}': line 1 has 3 columns, no column "
                            "7; valid: at least 7 columns on every row")
