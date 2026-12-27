"""The declaration of ``modules.biofouling``: the settings and their refusals, the properties, the
fields, the preflight, the attributes and the ``kelp info`` line.

Every refusal is compared whole, in ``load_config`` (or the run) and in ``kelp info``.  The
expected numbers come from Kooi et al. (2017) and Lobelle et al. (2021) as written in the
comments, not from the module.
"""
from __future__ import annotations

import inspect
import math
import re

import numpy as np
import pytest

from kelp.api import ids, seawater
from kelp.engine import registry
from kelp.modules import biofouling as bio
from tests._fouling_config import (BF, BF_STREAM, DAY, HOUR, SECTIONS, attributes,
                                   column_run, load, load_refusal, planned, preflight_refusal,
                                   run_refusal, without)
from tests._interval_warning import interval_warnings, long_interval

NAN, INF = math.nan, math.inf
LAWS = ("dietrich1982", "stokes", "cheng2009")
GROWTHS = {"none": {"growth": "none"}, "npp": {}, "npp_denom": {"npp_denom_vars": ["PhyC"]}}
NOT_FINITE = "; valid: a finite number"
STREAM_NAME = "the name of a stream of data.aux_streams"
TEMP_VALID = ("K, kelvin, Kelvin, degC, deg_C, degree_C, degrees_C, degree_Celsius, degrees_Celsius, celsius, "
              "Celsius, C, grad C")


@pytest.fixture(autouse=True)
def _own_folders(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path_factory.mktemp("generated")))
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})


def _parse(**changes):
    return bio.Biofouling.parse_config({**BF, **changes})


# ---------------------------------------------------------------------------
# the settings
# ---------------------------------------------------------------------------

def _up(x):
    return math.nextafter(x, INF)


def _down(x):
    return math.nextafter(x, -INF)


def _outside(key, value, valid):
    return ({key: value}, f"{key}: {value!r}; valid: a finite number {valid}")


#: name -> (changed keys, the whole message)
REFUSED = {
    "surface": ({"surface_outcome": "to_surfaced"},
                "surface_outcome: to_surfaced; a surfaced particle stops fouling, and fouling is "
                "what ends its floating; valid: clamp_alive"),
    "surface_other": ({"surface_outcome": "to_retired"},
                      "surface_outcome: 'to_retired'; valid: clamp_alive"),
    "bed": ({"bed_outcome": "to_surfaced"},
            "bed_outcome: 'to_surfaced'; valid: clamp_alive, to_settled, to_retired"),
    # one step of the last digit outside every bound
    "r_pl_above": _outside("r_pl", _up(1e-3), "in [1e-7, 1e-3] (m)"),
    "r_pl_below": _outside("r_pl", _down(1e-7), "in [1e-7, 1e-3] (m)"),
    "rho_pl_zero": _outside("rho_pl", 0.0, "in (0, 2000] (kg m-3)"),
    "rho_pl_above": _outside("rho_pl", _up(2000.0), "in (0, 2000] (kg m-3)"),
    "rho_bf_low": _outside("rho_bf", 1000.0, "in (1000, 2000] (kg m-3)"),
    "rho_bf_above": _outside("rho_bf", _up(2000.0), "in (1000, 2000] (kg m-3)"),
    "v_a_zero": _outside("v_a", 0.0, "in (0, 1e-12] (m3)"),
    "v_a_above": _outside("v_a", _up(1e-12), "in (0, 1e-12] (m3)"),
    "a0": _outside("a0", _down(0.0), ">= 0 (m-2)"),
    "m_a": _outside("m_a", _down(0.0), ">= 0 (d-1)"),
    "r20": _outside("r20", _down(0.0), ">= 0 (d-1)"),
    "q10": _outside("q10", 0.0, "> 0"),
    "gamma": _outside("gamma", _down(0.0), ">= 0 (s-1)"),
    "mu_max": _outside("mu_max", _down(0.0), ">= 0 (d-1)"),
    "eff_above": _outside("collision_eff", _up(1.0), "in [0, 1]"),
    "eff_below": _outside("collision_eff", _down(0.0), "in [0, 1]"),
    "dt_ode_zero": _outside("dt_ode", 0.0, "in (0, 86400] (s)"),
    "dt_ode_above": _outside("dt_ode", _up(DAY), "in (0, 86400] (s)"),
    "interval": _outside("max_bgc_interval_s", 0.0, "> 0 (s)"),
    # finite before any range is read
    "interval_inf": ({"max_bgc_interval_s": INF}, "max_bgc_interval_s: inf" + NOT_FINITE),
    "gamma_inf": ({"gamma": INF}, "gamma: inf" + NOT_FINITE),
    "a0_nan": ({"a0": NAN}, "a0: nan" + NOT_FINITE),
    "finite_first": ({"r_pl": 1.0, "dt_ode": NAN}, "dt_ode: nan" + NOT_FINITE),
    "boolean": ({"collision_eff": True}, "collision_eff: True" + NOT_FINITE),
    "text": ({"rho_pl": "920"}, "rho_pl: '920'" + NOT_FINITE),
    # the guard
    "guard_inf": ({"guard": {"w_max": INF}}, "guard.w_max: inf" + NOT_FINITE),
    "guard_zero": ({"guard": {"w_max": 0.0}},
                   "guard.w_max: 0.0; valid: a finite number > 0 (m/s)"),
    "guard_fraction": ({"guard": {"layer_fraction": _up(1.0)}},
                       f"guard.layer_fraction: {_up(1.0)!r}; valid: a number in (0, 1]"),
    "guard_fraction_zero": ({"guard": {"layer_fraction": 0}},
                            "guard.layer_fraction: 0.0; valid: a number in (0, 1]"),
    "guard_key": ({"guard": {"f": 1}},
                  "guard: unknown key f; valid: w_max, layer_fraction"),
    "guard_number": ({"guard": 0.5},
                     "guard: 0.5; valid: a mapping with w_max and layer_fraction"),
    # the choices
    "law": ({"law": "francalanci2021"},
            "law: 'francalanci2021'; valid: dietrich1982, stokes, cheng2009"),
    "growth": ({"growth": "light"}, "growth: 'light'; valid: npp, none"),
    "basis": ({"basis": "chl"}, "basis: 'chl'; valid: carbon, nitrogen"),
    "nitrogen_mgc": ({"basis": "nitrogen", "npp_units": "mgC_m3_d"},
                     "npp_units: mgC_m3_d needs basis: carbon; valid with basis: nitrogen: "
                     "mmol_m3_d, mmol_m3_s, mol_m3_s, mol_m3_d"),
    "npp_units": ({"npp_units": "d-1"}, "npp_units: 'd-1'; valid: mmol_m3_d, mmol_m3_s, mol_m3_s, "
                                        "mol_m3_d, mgC_m3_d"),
    "algae_units": ({"algae_units": "mg_m3"}, "algae_units: 'mg_m3'; valid: mmol_m3, mol_m3"),
    # the fields
    "algae_empty": ({"algae_vars": []},
                    "algae_vars: []; valid: a list of one variable name, or bgc_stream"),
    "npp_empty": ({"npp_vars": []},
                  "npp_vars: []; valid: a list of one variable name, or bgc_stream"),
    "algae_text": ({"algae_vars": "DiaC"},
                   "algae_vars: 'DiaC'; valid: a list of one variable name, or bgc_stream"),
    **{f"{key}_list": ({key: ["DiaC", "PhyC"]}, f"{key}: a list of variables needs an aux stream; "
                                                "valid: one name, or bgc_stream")
       for key in ("algae_vars", "npp_vars", "npp_denom_vars")},
    "denom_without_stream": ({"npp_denom": True},
                             "npp_denom: true reads the role npp_denom of the stream named by "
                             "bgc_stream; valid: npp_denom_vars on the run's own output"),
    "denom_text": ({"npp_denom": "yes"}, "npp_denom: 'yes'; valid: true, false"),
    "stream_primary": ({"bgc_stream": "primary"}, f"bgc_stream: 'primary'; valid: {STREAM_NAME}"),
    "stream_number": ({"bgc_stream": 3}, f"bgc_stream: 3; valid: {STREAM_NAME}"),
    "temp_var": ({"temp_var": ""}, "temp_var: ''; valid: a variable name of the run's dataset"),
}


@pytest.mark.parametrize("name", sorted(REFUSED))
def test_refused_settings(name, tmp_path):
    """Each refused with its whole message, the same in ``kelp info``.  Mutants: a bound's
    comparison made open or closed; the range read before the finiteness; the unit of a mass of
    carbon accepted with nitrogen -> red on their rows."""
    changes, message = REFUSED[name]
    assert load_refusal(tmp_path, "biofouling", {**BF, **changes}) == message


@pytest.mark.parametrize("key,message", [
    ("r_pl", "r_pl is required; valid: a finite number"),
    ("rho_pl", "rho_pl is required; valid: a finite number"),
    ("surface_outcome", "surface_outcome is required; valid: clamp_alive"),
    ("bed_outcome", "bed_outcome is required; valid: clamp_alive, to_settled, to_retired"),
    ("algae_vars", "algae_vars is required without bgc_stream; valid: a list of one variable name, "
                   "or bgc_stream"),
    ("npp_vars", "npp_vars is required without bgc_stream; valid: a list of one variable name, or "
                 "bgc_stream"),
])
def test_required_settings(key, message, tmp_path):
    assert load_refusal(tmp_path, "biofouling", without(BF, key)) == message


def test_unknown_key(tmp_path):
    text = load_refusal(tmp_path, "biofouling", {**BF, "guard_w_max": 0.1, "dt_od": 3600})
    assert text == f"unknown keys dt_od, guard_w_max; valid: {', '.join(bio.KEYS)}"


@pytest.mark.parametrize("key,value", [("algae_vars", ["DiaC"]), ("npp_vars", ["NPPd3D"]),
                                       ("npp_denom_vars", None)])
def test_variables_beside_a_stream(key, value, tmp_path):
    """A variable of the run's output beside ``bgc_stream`` is refused by the presence of its key,
    a null included.  Mutant: the value looked at in place of the key -> red."""
    text = load_refusal(tmp_path, "biofouling", {**BF_STREAM, key: value},
                        streams=("algae", "npp"))
    assert text == (f"{key}: the stream 'bgc' names the variables in "
                    f"data.aux_streams.bgc.variables; remove {key}")


def test_accepted_bounds():
    """The closed ends of the ranges and each outcome at the bed."""
    for changes in ({"r_pl": 1e-3}, {"r_pl": 1e-7}, {"rho_pl": 2000.0}, {"rho_bf": 2000.0},
                    {"rho_bf": _up(1000.0)}, {"v_a": 1e-12}, {"collision_eff": 1},
                    {"collision_eff": 0.0}, {"dt_ode": DAY}, {"a0": 0}, {"gamma": 0.0},
                    {"m_a": 0.0, "r20": 0.0, "mu_max": 0.0}, {"guard": {"layer_fraction": 1}},
                    {"guard": None}, {"bed_outcome": "clamp_alive"}, {"bed_outcome": "to_retired"},
                    {"npp_denom": False}, {"bgc_stream": None}):
        _parse(**changes)


def test_production_ignored_without_growth():
    """With ``growth: none`` the keys of the production are not read: none is required, and none
    is in the canonical configuration.  Mutant: ``npp_units`` checked against the basis -> red."""
    m = _parse(growth="none", basis="nitrogen", npp_units="mgC_m3_d", npp_vars=[],
               npp_denom_vars=["a", "b"], npp_denom=True)
    assert [f.var for f in m.required_fields()] == ["temp", "salt", "algae"]
    assert not [k for k in m.canonical_config() if k.startswith("npp")]


def test_canonical_config():
    """Every key with its default, without the keys of the form not in use; it parses to
    itself.  Mutants: ``npp_denom`` kept without a stream, the variables kept with one -> red."""
    numbers = {"r_pl": 1e-4, "rho_pl": 920.0, "law": "dietrich1982", "rho_bf": 1388.0,
               "v_a": 2e-16, "a0": 0.0, "m_a": 0.39, "r20": 0.1, "q10": 2.0, "gamma": 2.0,
               "mu_max": 1.85, "collision_eff": 1.0, "dt_ode": 3600.0, "basis": "carbon"}
    tail = {"temp_var": "temp", "salt_var": "salt",
            "guard": {"w_max": None, "layer_fraction": 0.5}, "surface_outcome": "clamp_alive",
            "bed_outcome": "to_settled", "max_bgc_interval_s": 432000.0}
    cases = (
        (BF, {"growth": "npp", "algae_vars": ["DiaC"], "npp_vars": ["NPPd3D"],
              "npp_denom_vars": None, "algae_units": None, "npp_units": "mmol_m3_d"}),
        (BF_STREAM, {"growth": "npp", "bgc_stream": "bgc", "npp_denom": False,
                     "algae_units": None, "npp_units": "mmol_m3_d"}),
        ({**BF, "growth": "none"}, {"growth": "none", "algae_vars": ["DiaC"],
                                    "algae_units": None}),
        ({**BF_STREAM, "growth": "none"}, {"growth": "none", "bgc_stream": "bgc",
                                           "algae_units": None}))
    for section, fields in cases:
        got = bio.Biofouling.parse_config(section).canonical_config()
        want = {**numbers, **fields, **tail}
        assert got == want and list(got) == [k for k in bio.KEYS if k in want]
        assert bio.Biofouling.parse_config(got).canonical_config() == got


# ---------------------------------------------------------------------------
# the declaration
# ---------------------------------------------------------------------------

def test_declaration():
    """The id, the properties (44 bytes per particle, all in the restart), the resources, the
    outcomes, the refusal of backward runs.  Mutants: ``backward_policy`` ALLOW; the bed's
    resource written with ``clamp_alive`` -> red."""
    m = _parse()
    assert (m.name, m.version, m.module_id) == ("biofouling", "2", 39)
    assert ids.BUILTIN_MODULE_IDS["biofouling"] == 39
    props = m.properties()
    assert [(p.name, p.dtype, p.units, p.scope) for p in props] == [
        ("bf_a", "float64", "m-2", "record"), ("bf_r_tot", "float64", "m", "record"),
        ("bf_rho_tot", "float64", "kg m-3", "record"), ("bf_w", "float64", "m s-1", "record"),
        ("bf_invalid_ts_steps", "int32", "1", "trajectory"),
        ("bf_invalid_bgc_steps", "int32", "1", "trajectory"),
        ("bf_layer_cross_steps", "int32", "1", "trajectory")]
    assert all(p.restart and p.to_write for p in props)
    assert sum(np.dtype(p.dtype).itemsize for p in props) == 44
    assert set(m.resources().writes) == {"velocity.vertical", "boundary.bottom"}
    assert set(_parse(bed_outcome="clamp_alive").resources().writes) == {"velocity.vertical"}
    assert [o.name for o in (m.boundaries().surface, m.boundaries().bottom)] == [
        "CLAMP_ALIVE", "TO_SETTLED"]
    assert m.backward_policy().name == "REFUSE" and m.reads_ts_convention() is True
    assert m.rng_streams() == {}


def test_backward_refused(tmp_path):
    """A backward run is refused by the module's policy with ``clamp_alive`` at the bed, where no
    outcome refuses it first.  Mutant: ``backward_policy`` ALLOW -> red."""
    text = load_refusal(tmp_path, "biofouling", {**BF, "bed_outcome": "clamp_alive"},
                        time_dir=-1.0)
    assert text == "backward tracking refused by the module (backward policy refuse)"


def test_required_fields():
    """Temperature and salinity always from the run's own output and without a limit on their
    record interval; the others from there or from the stream, with it.  Mutants: ``npp_denom:
    true`` not requested -> red; the limit left out -> red."""
    def fields(section):
        return [(f.stream, f.var, f.source_var, f.role, f.warn_interval_s)
                for f in bio.Biofouling.parse_config(section).required_fields()]

    water = [("primary", "temp", "thetao", "passive_step", None),
             ("primary", "salt", "so", "passive_step", None)]
    names = {"temp_var": "thetao", "salt_var": "so"}
    own = [("primary", r, v, "passive_step", 432000.0)
           for r, v in (("algae", "DiaC"), ("npp", "NPPd3D"), ("npp_denom", "PhyC"))]
    assert fields({**BF, **names}) == water + own[:2]
    assert fields({**BF, **names, "npp_denom_vars": ["PhyC"]}) == water + own
    assert fields({**BF, **names, "growth": "none"}) == water + own[:1]
    aux = [("bgc", r, None, "passive_step", 3 * DAY) for r in ("algae", "npp", "npp_denom")]
    stream = {**BF_STREAM, **names, "max_bgc_interval_s": 3 * DAY}
    assert fields(stream) == water + aux[:2]
    assert fields({**stream, "npp_denom": True}) == water + aux
    assert fields({**stream, "npp_denom": True, "growth": "none"}) == water + aux[:1]


def test_kernel_choice():
    """One kernel per law and form of the growth, its inputs the arguments of the function in
    their order.  Mutants: two constants swapped in the list -> red; the denominator's kernel not
    selected by ``npp_denom`` -> red."""
    for law in LAWS:
        for form, changes in GROWTHS.items():
            update, term = _parse(law=law, **changes).kernels()
            assert update.function is getattr(bio, f"bf_{law}_{form}")
            args = [x.split(".")[-1] + ("_ok" if x.startswith("field_ok.") else "")
                    for x in update.inputs]
            assert args == list(inspect.signature(update.function).parameters)
            assert update.inputs[0] == "const_int.n_ode"
            assert (update.hook, update.statuses) == ("update_state", ("ALIVE",))
            assert update.outputs == ("bf_a", "bf_r_tot", "bf_rho_tot", "bf_w",
                                      "bf_invalid_ts_steps", "bf_invalid_bgc_steps",
                                      "bf_layer_cross_steps")
            assert (term.hook, term.function, term.inputs, term.outputs) == (
                "vertical_velocity", bio.bf_w_term, ("bf_w", "time_dir"), ("dw",))
    m = bio.Biofouling.parse_config({**BF_STREAM, "npp_denom": True})
    assert m.kernels()[0].function is bio.bf_dietrich1982_npp_denom
    m = bio.Biofouling.parse_config({**BF_STREAM, "npp_denom": False})
    assert m.kernels()[0].function is bio.bf_dietrich1982_npp


def test_initials():
    """The release values: without a film exactly the clean sphere, with ``a0`` cells its radius
    and density.  Mutant: the initial radius ``r_pl`` whatever ``a0`` -> red."""
    def initials(**changes):
        return {p.name: p.initial for p in _parse(**changes).properties()}

    clean = initials(r_pl=1e-4, rho_pl=920.0)
    assert (clean["bf_a"], clean["bf_r_tot"], clean["bf_rho_tot"], clean["bf_w"]) == (
        0.0, 1e-4, 920.0, 0.0)
    fouled = initials(r_pl=1e-3, rho_pl=920.0, a0=4.5e11)
    assert (fouled["bf_a"], fouled["bf_r_tot"], fouled["bf_rho_tot"], fouled["bf_w"]) == (
        4.5e11, 0.0010829321328319995, 1019.496062992126, 0.0)


# ---------------------------------------------------------------------------
# the preflight
# ---------------------------------------------------------------------------

def test_cells(tmp_path):
    """Cells per mmol: 12.011 mg over 2726e-9 mg C per cell, 14.007 mg over 356.04e-9 mg N.
    Mutant: 12.0 for the molar mass of carbon -> red."""
    for basis, want in (("carbon", 4406089.5), ("nitrogen", 39341085.3)):
        _, pf, _, _ = planned(tmp_path, "biofouling", {**BF, "basis": basis})
        assert pf.constants["cells"] == pytest.approx(want, abs=0.05)


def test_constants(tmp_path):
    """The run constants in SI units.  Mutants: a rate left in d-1 -> red; the top interface
    taken as 0 -> red."""
    section = {**BF, "r_pl": 2e-4, "v_a": 3e-16, "collision_eff": 0.5,
               "guard": {"layer_fraction": 0.25}}
    _, pf, _, _ = planned(tmp_path, "biofouling", section, dt=7201.0, levels=(5.0, 10.0, 30.0))
    want = {"r_pl": 2e-4, "rho_pl": 920.0, "rho_bf": 1388.0, "v_a": 3e-16,
            "r_a": (0.75 * 3e-16 / math.pi) ** (1.0 / 3.0), "theta": 4.0 * math.pi * 4e-8,
            "m_a": 0.39 / DAY, "r20": 0.1 / DAY, "q10": 2.0, "gamma": 2.0, "mu_max": 1.85 / DAY,
            "eps": 0.5, "cells": 12.011 / 2726e-9, "n_ode": 3.0, "z_top": 5.0, "temp_offset": 0.0,
            "teos10": 0.0, "algae_f": 1.0, "layer_fraction": 0.25, "npp_f": 1.0 / DAY,
            "denom_f": 1.0, "csf": 1.0, "powers": 6.0}
    assert dict(pf.constants) == pytest.approx(want, rel=1e-14, abs=0.0)
    _, pf, _, _ = planned(tmp_path, "biofouling", {**BF, "law": "stokes", "growth": "none"},
                          convention="teos10")
    assert not {"csf", "powers", "npp_f", "denom_f"} & set(pf.constants)
    assert pf.constants["teos10"] == 1.0


@pytest.mark.parametrize("dt,dt_ode,want", [
    (60.0, 60.0, 1), (60.000001, 60.0, 2), (3600.0, 3600.0, 1), (3601.0, 3600.0, 2),
    (86400.0, 3600.0, 24), (30.0, 3600.0, 1), (600.0, 60.0, 10), (3600.0, 86400.0, 1)])
def test_n_ode_constant(dt, dt_ode, want, tmp_path):
    """The sub-steps of the biofilm: the least number with none longer than ``dt_ode``.
    Mutant: ``floor`` in place of ``ceil`` -> red."""
    _, pf, plan, _ = planned(tmp_path, "biofouling", {**BF, "dt_ode": dt_ode}, dt=dt)
    assert pf.constants["n_ode"] == want
    assert attributes(plan, "biofouling")["n_ode"] == want


def test_n_ode_limit(tmp_path):
    """More than 2**31 sub-steps are refused in the run and in ``kelp info``; 2**31 pass.
    Mutant: the limit not checked -> red (the integer check of the constant passes 8.64e9)."""
    text = ("modules.biofouling: dt_ode: 1e-05 s gives 8640000000 sub-steps per step of "
            "numerics.dt 86400 s, above 2**31; valid: a dt_ode of at least |numerics.dt| / 2**31")
    cfg = column_run(tmp_path, "biofouling", {**BF, "dt_ode": 1e-5}, dt=DAY, record_dt=DAY)
    assert run_refusal(cfg) == text
    _, pf, _, _ = planned(tmp_path, "biofouling", {**BF, "dt_ode": DAY / 2 ** 31}, dt=DAY)
    assert pf.constants["n_ode"] == 2 ** 31
    # a quotient beyond the range of the numbers
    assert "gives inf sub-steps" in preflight_refusal(tmp_path, "biofouling",
                                                      {**BF, "dt_ode": 1e-310}, dt=DAY)


@pytest.mark.parametrize("r_pl,dt,limit,warns", [
    (1e-3, 120.0, 120, False), (1e-3, 121.0, 120, True), (_up(1e-4), 600.0, 120, True),
    (1e-4, 600.0, 600, False), (1e-4, 601.0, 600, True), (_up(1e-5), 3600.0, 600, True),
    (1e-5, 3600.0, 3600, False), (1e-5, 3601.0, 3600, True)])
def test_outer_step_warning(r_pl, dt, limit, warns, tmp_path):
    """The longest step without a warning: 120 s above 0.1 mm, 600 s above 10 um, else 3600 s.
    Mutant: the radius compared with ``>=`` -> red at 0.1 mm and at 10 um."""
    _, _, plan, caught = planned(tmp_path, "biofouling", {**BF, "r_pl": r_pl}, dt=dt)
    assert attributes(plan, "biofouling")["outer_step_limit_s"] == limit
    assert len(caught) == int(warns), caught
    if warns:
        assert ("modules.biofouling: the outer-step guard 'biofilm-depth coupling' (the biofilm "
                "is updated once per step at the step-start depth; for spheres of radius "
                f"{r_pl:g} m a step longer than {limit} s misplaces the first dive by more than "
                f"about 1 %) needs |dt| <= {limit} s; ") in caught[0]


def test_layer_guard(tmp_path):
    """With ``guard.w_max`` a step that crosses more than the fraction of the thinnest layer
    (10 m) warns; the sub-steps of the vertical mixing are guarded only with it.  Mutants: the
    guard built without ``w_max``; the sub-step guard without the mixing -> red."""
    section = {**BF, "r_pl": 1e-5, "guard": {"w_max": 0.05, "layer_fraction": 0.5}}
    for az, dt, n_sub, n_outer in ((False, 100.0, 0, 0), (False, 101.0, 0, 1), (True, 101.0, 1, 1)):
        _, pf, _, caught = planned(tmp_path, "biofouling", section, dt=dt, az=az)
        assert len(pf.substep_guards) == n_sub
        assert [g.name for g in pf.outer_guards] == ["biofilm-depth coupling", "layer crossing"]
        assert pf.outer_guards[1].dt_max == 100.0
        assert len([w for w in caught if "outer-step guard 'layer crossing'" in w]) == n_outer
    _, pf, _, _ = planned(tmp_path, "biofouling", BF, az=True)
    assert pf.substep_guards == () and len(pf.outer_guards) == 1


@pytest.mark.parametrize("attr,key,want", [
    ("mmol/m3", None, 1.0), ("mmol m-3", None, 1.0), ("mol/m3", None, 1e3), ("mol m-3", None, 1e3),
    ("mg m-3", "mmol_m3", 1.0), ("mmol/m3", "mol_m3", 1e3), (None, "mol_m3", 1e3)])
def test_algae_factor(attr, key, want, tmp_path):
    """The attribute gives the factor, a key wins over it; the key holds for the denominator too,
    without it each has its own.  Mutants: the attribute wins; the denominator's factor always
    that of the algae -> red."""
    section = {**BF, "npp_denom_vars": ["PhyC"], **({} if key is None else {"algae_units": key})}
    _, pf, plan, _ = planned(tmp_path, "biofouling", section, units={"DiaC": attr})
    assert pf.constants["algae_f"] == want
    assert pf.constants["denom_f"] == (1.0 if key is None else want)
    got = attributes(plan, "biofouling")
    assert (got["algae_factor"], got["npp_denom_factor"]) == (want, pf.constants["denom_f"])


@pytest.mark.parametrize("attr,key,want", [
    ("molC/m3/s", None, 1e3), ("mol/m3/s", None, 1e3), ("mmol/m3/s", None, 1.0),
    ("recom", "mmol_m3_d", 1.0 / 86400.0), ("recom", "mmol_m3_s", 1.0), ("recom", "mol_m3_s", 1e3),
    ("recom", "mol_m3_d", 1e3 / 86400.0), ("recom", "mgC_m3_d", 1.0 / (12.011 * 86400.0))])
def test_npp_factor(attr, key, want, tmp_path):
    """The factor of the production to mmol m-3 s-1.  Mutant: the day left out -> red."""
    section = {**without(BF, "npp_units"), **({} if key is None else {"npp_units": key})}
    _, pf, _, _ = planned(tmp_path, "biofouling", section, units={"NPPd3D": attr})
    assert pf.constants["npp_f"] == want


def test_unknown_units(tmp_path):
    """Units that are not known are never guessed, in the run and in ``kelp info``; a rate per day
    has no attribute that is known.  Mutant: an unknown unit taken as 1 -> red."""
    head = "modules.biofouling: "
    bare = without(BF, "npp_units")
    rates = "mmol_m3_d, mmol_m3_s, mol_m3_s, mol_m3_d or mgC_m3_d"
    cfg = column_run(tmp_path / "a", "biofouling", bare)
    assert run_refusal(cfg) == (f"{head}the units 'mmol m-3 d-1' of npp (NPPd3D) are not known; "
                                f"valid: set npp_units to {rates}")
    cfg = column_run(tmp_path / "b", "biofouling", BF, units={"DiaC": "mg m-3"})
    assert run_refusal(cfg) == (f"{head}the units 'mg m-3' of algae (DiaC) are not known; valid: "
                                "set algae_units to mmol_m3 or mol_m3")
    (tmp_path / "c").mkdir()
    assert preflight_refusal(tmp_path / "c", "biofouling", BF_STREAM,
                             streams={"algae": None, "npp": "x"}) == (
        f"{head}the units None of algae (stream bgc) are not known; valid: set algae_units to "
        "mmol_m3 or mol_m3")
    assert preflight_refusal(tmp_path / "c", "biofouling", {**BF, "npp_denom_vars": ["PhyC"]},
                             units={"PhyC": "g"}) == (
        f"{head}the units 'g' of npp_denom (PhyC) are not known; valid: set algae_units to "
        "mmol_m3 or mol_m3")
    # a mass of carbon is not offered for a nitrogen basis
    assert preflight_refusal(tmp_path / "c", "biofouling", {**bare, "basis": "nitrogen"}).endswith(
        "set npp_units to mmol_m3_d, mmol_m3_s, mol_m3_s or mol_m3_d")


@pytest.mark.parametrize("units,offset", [("K", 273.15), ("C", 0.0), ("degC", 0.0)])
def test_temperature_units(units, offset, tmp_path):
    _, pf, plan, _ = planned(tmp_path, "biofouling", BF, units={"temp": units})
    assert pf.constants["temp_offset"] == offset
    assert attributes(plan, "biofouling")["temp_offset"] == offset


@pytest.mark.parametrize("units,has", [("degF", "units 'degF'"), (None, "no units attribute")])
def test_temperature_units_refused(units, has, tmp_path):
    cfg = column_run(tmp_path, "biofouling", BF, units={"temp": units})
    assert run_refusal(cfg) == (f"modules.biofouling: the temperature variable temp has {has}; "
                                f"valid: {TEMP_VALID}")
    assert TEMP_VALID == ", ".join(seawater.TEMP_KELVIN + seawater.TEMP_CELSIUS)


# ---------------------------------------------------------------------------
# the fields of a run
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name,role,key", [
    ("DiaC", "algae", "algae_vars"), ("temp", "temp", "temp_var"), ("NPPd3D", "npp", "npp_vars")])
def test_missing_variable(name, role, key, tmp_path):
    cfg = column_run(tmp_path, "biofouling", BF, drop=(name,))
    text = run_refusal(cfg)
    assert text.startswith(
        f"modules.biofouling: {key}: the variable '{name}' is not in the run's dataset "
        f"(needed once per step for {role}); valid: a variable of data.ncinput or "
        "data.ncinput_scalars (there: ")
    assert name not in text.split("(there: ")[1]


NO_DEPTH = ("modules.biofouling: {} has no vertical dimension; the module samples it at the "
            "particle's depth and does not spread a surface or column field over the water "
            "column; valid: a 3-D variable")
DENOM = {**BF, "npp_denom_vars": ["PhyC"]}


@pytest.mark.parametrize("name,role", [("NPPd3D", "npp"), ("DiaC", "algae"), ("PhyC", "npp_denom"),
                                       ("temp", "temp"), ("salt", "salt")])
def test_field_without_depth(name, role, tmp_path):
    """A field without a vertical dimension is refused in the run and in ``kelp info``.
    Mutant: ``field_has_depth`` not asked, or not for one of the roles -> red."""
    cfg = column_run(tmp_path, "biofouling", DENOM, flat=(name,))
    assert run_refusal(cfg) == NO_DEPTH.format(f"{role} ({name})")


def test_stream_field_without_depth(tmp_path):
    """The same for a role of the stream; a list with one such member is refused by the stream."""
    roles = {"algae": "DiaC", "npp": "NPPd3D"}
    cfg = column_run(tmp_path / "a", "biofouling", BF_STREAM, stream=roles, flat=("NPPd3D",))
    assert run_refusal(cfg) == NO_DEPTH.format("npp (stream bgc)")
    cfg = column_run(tmp_path / "b", "biofouling", BF_STREAM, flat=("NPPn3D",),
                     stream={**roles, "npp": ["NPPd3D", "NPPn3D"]})
    assert "the variables of role npp lie on different vertical layouts" in run_refusal(cfg)


def test_latlon_stream_has_no_depth(tmp_path):
    """A latitude-longitude stream is read at its surface only, so it cannot give the algae."""
    import xarray as xr
    import yaml
    cfg = column_run(tmp_path, "biofouling", {**BF_STREAM, "growth": "none"},
                     stream={"algae": "DiaC"})
    with xr.open_dataset(tmp_path / "data.nc", decode_times=False) as ds:
        time = ds["time"].load()
    axis = np.arange(3.0, 8.0)
    xr.Dataset({"chl": (("time", "lat", "lon"), np.ones((time.size, 5, 5)), {"units": "mmol/m3"})},
               coords={"time": time, "lat": ("lat", axis, {"units": "degrees_north"}),
                       "lon": ("lon", axis, {"units": "degrees_east"})}
               ).to_netcdf(tmp_path / "chl.nc")
    doc = yaml.safe_load(cfg.read_text())
    doc["data"]["aux_streams"]["bgc"] = {
        "reader": "cf_latlon", "path": str(tmp_path / "chl.nc"), "time_averaging": "instant",
        "variables": {"algae": "chl"}}
    cfg.write_text(yaml.safe_dump(doc))
    assert run_refusal(cfg) == NO_DEPTH.format("algae (stream bgc)")


def test_stream_list_units(tmp_path):
    """Two productions in two units are refused, with ``npp_units`` set and without; a ``units:``
    entry of the stream names the unit of both."""
    units = {"NPPn3D": "mol m-3 s-1"}
    npp = ["NPPd3D", "NPPn3D"]
    text = ("data.aux_streams.bgc: the variables of role npp carry different units — NPPd3D "
            "(mmol m-3 d-1) and NPPn3D (mol m-3 s-1); give the role one units: entry or split it")
    for k, section in enumerate((BF_STREAM, without(BF_STREAM, "npp_units"))):
        cfg = column_run(tmp_path / str(k), "biofouling", section, units=units,
                         stream={"algae": "DiaC", "npp": npp})
        assert run_refusal(cfg) == text
    from tests.test_primary_passive import _info
    cfg = column_run(tmp_path / "c", "biofouling", without(BF_STREAM, "npp_units"), units=units,
                     stream={"algae": "DiaC", "npp": {"name": npp, "units": "mmol/m3/s"}})
    text = _info(cfg)
    assert "npp stream bgc role npp (factor 1.0)" in text
    assert "warning: data.aux_streams.bgc: variables.npp: the units: entry 'mmol/m3/s' wins" in text


def test_stream_roles(tmp_path):
    """A role the module needs and the stream does not name is refused; without ``npp_denom: true``
    the stream's denominator is not requested."""
    text = load_refusal(tmp_path, "biofouling", {**BF_STREAM, "npp_denom": True},
                        streams=("algae", "npp"))
    assert "data.aux_streams.bgc has no variable for the role 'npp_denom'" in text
    assert "the configuration has no data.aux_streams.bgc" in load_refusal(tmp_path, "biofouling",
                                                                           BF_STREAM)


def test_record_interval(tmp_path):
    """Records six days apart give a warning above five days and none with a larger key; the
    temperature alone has no limit.  Mutant: the limit not passed to the requirement -> red."""
    kw = dict(record_dt=6 * DAY, dt=HOUR)
    (text,) = interval_warnings(column_run(tmp_path / "a", "biofouling", BF, **kw))
    assert text.startswith("modules.biofouling: data.ncinput: roles algae, npp: the interval between "
                           "records 0 and 1 ")
    assert text.endswith(long_interval("biofouling", "max_bgc_interval_s", 432000))
    from tests.test_primary_passive import _info
    raised = {**BF, "max_bgc_interval_s": 6 * DAY}
    assert interval_warnings(column_run(tmp_path / "c", "biofouling", raised, **kw)) == []
    text = _info(column_run(tmp_path / "b", "biofouling", raised, **kw))
    assert re.search("  warning: modules.biofouling: .*biofilm-depth coupling", text)
    assert "biofouling_max_bgc_interval_s = 518400" in text


# ---------------------------------------------------------------------------
# where the modules run
# ---------------------------------------------------------------------------

VARIABLE = {"biofouling": "temp", "regulated_sinking": "DIN"}
KERNEL = {"biofouling": "bf_dietrich1982_npp", "regulated_sinking": "rs_relax"}


@pytest.mark.parametrize("module", ["biofouling", "regulated_sinking"])
def test_mesh_and_integrator_scope(module, tmp_path):
    """A 2-D run and the HEALPix pixel geometry (2-D only) are refused by the module's 2-D
    capability row, a sigma mesh by the sigma row (not by the layer the kernel reads), RK45 by
    its row, PCHIP by the sample from the run's own output; 3-D runs on the HEALPix dual geometry
    and on the NEMO C-grid resolve.

    Mutant: the layer input refused before the capability matrix -> red."""
    def refusal(**kw):
        return load_refusal(tmp_path, module, SECTIONS[module], **kw)

    flat = (f"row '{module}_2d': the module moves particles in the vertical and needs a 3-D "
            "run; valid: mode.Fdrift3D true")
    assert refusal(head="modules: ", three_d=False).endswith(flat)
    assert refusal(head="modules: ", mesh={"type": "fesomc"}).endswith(
        "row 'sigma_other': no other module supports sigma coordinates in this version")
    pixel = {"type": "healpix", "healpix_geometry": "pixel"}
    assert refusal(head="modules: ", three_d=False, mesh=pixel).endswith(flat)
    pchip = refusal(numerics={"temporal_reconstruction": "pchip"})
    assert pchip == (f"a once-per-step sample of '{VARIABLE[module]}' from the run's own output is "
                     "not defined with temporal_reconstruction: pchip in this version; valid: "
                     "linear")
    text = refusal(head="modules: ", numerics={"integrator": "rk45"})
    assert text.startswith(f"module '{module}' is not supported with ")
    assert ": row 'rk45': " in text
    for mesh, row in (({"type": "healpix"}, "default"), ({"type": "fesom14"}, "default"),
                      ({"type": "fesom2"}, "default"),
                      ({"type": "nemo", "nemo_grid": "cgrid"}, f"side_3d_{module}")):
        cfg = load(tmp_path, module, SECTIONS[module], mesh=mesh)
        (m,) = registry.resolve_config(cfg).modules
        assert (m.name, m.capability.row_id) == (module, row)
    # the module's own row, which a kernel without the layer would reach
    from kelp.engine import capabilities
    from tests.test_engine_capabilities import _facts
    row = capabilities.verdict(_facts(mesh="fesom2", vertical="2d", integrator="euler"), module)
    assert (row.row_id, row.allowed) == (f"{module}_2d", False)
    assert row.reason == ("the module moves particles in the vertical and needs a 3-D run; valid: "
                          "mode.Fdrift3D true")


# ---------------------------------------------------------------------------
# the attributes, the lines
# ---------------------------------------------------------------------------

#: the attributes of the module, in their order, without the sources of the fields
HEAD = {"law": "dietrich1982", "growth": "npp", "n_ode": 1, "r_pl": 1e-4, "rho_pl": 920.0,
        "rho_bf": 1388.0, "v_a": 2e-16, "a0": 0.0, "m_a": 0.39, "r20": 0.1, "q10": 2.0,
        "gamma": 2.0, "mu_max": 1.85, "collision_eff": 1.0, "dt_ode": 3600.0, "basis": "carbon"}
WATER = {"temp_var": "temp", "salt_var": "salt", "temp_offset": 0.0}
TAIL = {"outer_step_limit_s": 600.0, "guard_w_max": "none", "guard_layer_fraction": 0.5,
        "surface_outcome": "clamp_alive", "bed_outcome": "to_settled", "n_sub": 1,
        "dt_sub_s": 600.0, "dz_min_m": 10.0}
FACTORS = {"algae_factor": 1.0, "npp_factor": 1.0 / DAY, "npp_denom_factor": 1.0}


def _attributes(tmp, section, **kw):
    module, pf, plan, _ = planned(tmp, "biofouling", section, dt=600.0, **kw)
    got = attributes(plan, "biofouling")
    assert all(type(v) in (str, int, float) for v in got.values()), got
    return got


def _same(got, *parts):
    want = {k: v for part in parts for k, v in part.items()}
    assert got == want
    assert list(got) == list(want)


def test_attributes(tmp_path):
    """The global attributes in their order: the variables of the run's output or the stream,
    never both; the production only when the film grows by it; the convention only when it is
    ``teos10``; the record interval only when it is not the default.

    Mutants: ``npp_denom`` a truth value; the variables written beside the stream; the interval
    always written; the denominator's variable left out by default -> red."""
    own = {"algae_var": "DiaC", "npp_var": "NPPd3D", "npp_denom_var": "PhyC"}
    _same(_attributes(tmp_path, DENOM), HEAD, own, FACTORS, WATER, TAIL)
    _same(_attributes(tmp_path, BF), HEAD, {**own, "npp_denom_var": "DiaC"}, FACTORS, WATER, TAIL)
    roles = {"algae": "mmol/m3", "npp": "x", "npp_denom": "mol/m3"}
    _same(_attributes(tmp_path, {**BF_STREAM, "npp_denom": True}, streams=roles), HEAD,
          {"bgc_stream": "bgc", "npp_denom": "on"}, {**FACTORS, "npp_denom_factor": 1e3}, WATER,
          TAIL)
    _same(_attributes(tmp_path, BF_STREAM, streams=roles), HEAD,
          {"bgc_stream": "bgc", "npp_denom": "off"}, FACTORS, WATER, TAIL)
    _same(_attributes(tmp_path, {**BF, "growth": "none"}), {**HEAD, "growth": "none"},
          {"algae_var": "DiaC", "algae_factor": 1.0}, WATER, TAIL)
    _same(_attributes(tmp_path, {**BF, "r_pl": 1e-3, "guard": {"w_max": 0.05}},
                      convention="teos10", units={"temp": "K"}),
          {**HEAD, "r_pl": 1e-3}, {**own, "npp_denom_var": "DiaC"}, FACTORS,
          {**WATER, "temp_offset": 273.15}, {"ts_convention": "teos10"},
          {**TAIL, "outer_step_limit_s": 120.0, "guard_w_max": 0.05})
    assert "max_bgc_interval_s" not in _attributes(tmp_path, {**BF, "max_bgc_interval_s": 432000})
    got = _attributes(tmp_path, {**BF, "max_bgc_interval_s": 86400})
    assert (list(got)[-1], got["max_bgc_interval_s"]) == ("max_bgc_interval_s", 86400.0)


def test_note(tmp_path):
    """The line of ``kelp info`` and the run summary, of each form of the growth and source."""
    label = "  modules.biofouling: "

    def line(section, **kw):
        _, pf, plan, _ = planned(tmp_path, "biofouling", section, dt=600.0, **kw)
        (note,) = pf.notes
        assert label + note in plan.lines
        return note

    assert line(BF, units={"temp": "C"}) == (
        "law dietrich1982, growth npp, n_ode 1 (dt_ode 3600 s); outer step limit 600 s; guard "
        "w_max none, layer_fraction 0.5; temp temp [C], salt salt (eos80); algae DiaC (factor "
        "1.0), npp NPPd3D (factor 1.1574074074074073e-05)")
    assert line({**BF_STREAM, "npp_denom": True, "law": "stokes", "guard": {"w_max": 0.05}},
                convention="teos10",
                streams={"algae": "mol/m3", "npp": "x", "npp_denom": "mmol/m3"}) == (
        "law stokes, growth npp, n_ode 1 (dt_ode 3600 s); outer step limit 600 s; guard w_max 0.05 "
        "m/s, layer_fraction 0.5; temp temp [degC], salt salt (teos10); algae stream bgc role "
        "algae (factor 1000.0), npp stream bgc role npp (factor 1.1574074074074073e-05), npp_denom "
        "stream bgc role npp_denom (factor 1.0)")
    assert line({**BF, "growth": "none"}).endswith("; algae DiaC (factor 1.0)")


def test_leg_summary():
    """The totals of the three counters, summed in 64 bits.  Mutants: ``leg_summary`` left out;
    the sum in the counters' own 32 bits -> red."""
    def line(a, b, c):
        return _parse().leg_summary({"bf_a": np.zeros(3),
                                     "bf_invalid_ts_steps": np.array(a, np.int32),
                                     "bf_invalid_bgc_steps": np.array(b, np.int32),
                                     "bf_layer_cross_steps": np.array(c, np.int32)})
    text = ("biofouling: {} particle-steps with invalid temperature or salinity so far (no "
            "fouling, no settling), {} with an invalid BGC sample so far (decay only), {} with a "
            "layer crossing so far")
    assert line([0, 2, 5], [1, 0, 0], [3, 3, 3]) == text.format(7, 1, 9)
    top = 2 ** 31 - 1
    assert line([top, top, 0], [0, 0, 0], [0, 0, 0]) == text.format(2 * top, 0, 0)


def test_configured_run(tmp_path):
    """A run of two steps moves the particles by ``bf_w``, writes the attributes and prints the
    totals of the counters; ``kelp info`` accepts it."""
    from tests.test_primary_passive import _info, _run
    cfg = column_run(tmp_path, "biofouling", BF, dt=600.0)
    assert "modules.biofouling: law dietrich1982" in _info(cfg)
    got = _run(cfg)
    assert np.all(got["bf_a"][:, -1] > 0.0) and np.all(got["bf_w"][:, -1] < 0.0)
    moved = got["z"][1, 1] - got["z"][1, 0]
    assert moved == pytest.approx(600.0 * got["bf_w"][1, 1], rel=1e-9)
