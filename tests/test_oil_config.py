"""The oil module's frame: configuration, declarations, the initial state and the release mass,
the checks before any output, the scope, the attributes and the run-log line.

The numbers of the defaults are the published ones named in the module's docstring; the masses of
the release come from ``tests/_oil_reference.py``.

Each test names the mutants of the source that turn it red.
"""
from __future__ import annotations

import dataclasses
import math
import warnings
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

import kelp.modules.oil as oil_mod
from kelp.api import BackwardPolicy, Outcome, Preflight, RunShape, RunSubsteps, StatusReason
from kelp.core.config import load_config
from kelp.engine import preflight as pre
from kelp.engine import registry
from kelp.engine.capabilities import RunFacts
from kelp.modules.oil import Oil
from kelp.modules.oil_record import derive
from tests import _column_mesh as cm
from tests import _oil_records as rec
from tests import _oil_reference as ref
from tests import _surface_drift_synth as sd
from tests._info_refusal import info_error
from tests._interval_warning import interval_warnings, long_interval

FLAT, DEEP = RunShape("2d"), RunShape("z_level")
BASE = {"rho_kgm3": 880, "mu_pas": 0.05, "sigma_ow": 0.022, "temp_var": "temp", "salt_var": "salt",
        "pct_d": 15.0, "f_max": 0.6, "atmos_stream": "atmos", "waves_stream": "waves"}
#: no process that reads a stream
BARE = {"windage": 0, "atmos_stream": None, "waves_stream": None, "entrainment": False}
MEDSLIK = {"evaporation": "medslik", "p0_bar": 0.05, "film_m": 0.02}
JONSWAP = {"sea_state": "jonswap_from_wind", "waves_stream": None}
ICE = {"ice_ramp": True, "ice_stream": "ice"}
STREAMS = {"atmos": ("cf_latlon", ("u10", "v10")), "waves": ("cf_latlon", ("hs", "tp")),
           "ice": ("fesom2", ("conc", "u", "v"))}
SURFACE = ("oil_mass", "oil_q0", "oil_mass_evap", "oil_f_evap")
COLUMN = ("oil_d", "oil_w", "oil_q_ent", "oil_hs", "oil_d50", "oil_d_o", "oil_sea_ok")
RECORD = ("oil_y", "oil_rho", "oil_mu")
COUNTERS = ("oil_n_entrained", "oil_n_surfaced", "oil_n_beached", "oil_n_sea_state_invalid",
            "oil_n_ice_invalid", "oil_n_ts_invalid", "oil_n_wind_invalid", "oil_n_not_lighter",
            "oil_n_below_pour_point")
AS_GIVEN = ("vertical", "entrainment", "windage", "stokes_attribution", "mass_max_kg",
            "mass_quantum_kg")
UNITS_VALID = ("valid: K, kelvin, Kelvin, degC, deg_C, degree_C, degrees_C, degree_Celsius, degrees_Celsius, "
               "celsius, Celsius, C, grad C")
CAVEAT = ("Wave entrainment is decided once per time step; the time a slick stays at the surface is "
          "biased by about (1/2 to 3/2) dt/tau, tau = 1/Q the entrainment time scale. Keep dt at or "
          "below 0.3 tau at the strongest wind of interest: about 5 % too much evaporation in a "
          "day.")
NO_WAVES = ("entrainment needs the significant wave height and period: set oil.waves_stream, or "
            "oil.sea_state: jonswap_from_wind (a fetch-limited sea from the 10-m wind)")


@pytest.fixture(autouse=True)
def _folder(tmp_path_factory, monkeypatch):
    """A folder of the test's own for the generated drivers."""
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path_factory.mktemp("generated")))


def section(**kw):
    """:data:`BASE` with the changes ``kw``; None leaves a key out."""
    return {k: v for k, v in {**BASE, **kw}.items() if v is not None}


def shaped(shape=DEEP, **kw) -> Oil:
    return Oil.parse_config(section(**kw)).for_run(shape)


def as_record(shape=DEEP, **kw) -> Oil:
    """The module of an oil record, without a file."""
    cfg = dict(Oil.parse_config(section(**kw)).settings)
    cfg.update(record="medium.json", rho_kgm3=None, mu_pas=None, sigma_ow=None,
               emulsification=True)
    return Oil(cfg, record=derive(rec.OILS["medium.json"], name="medium.json")).for_run(shape)


def streams_read(raw, vertical):
    """The auxiliary streams the module reads in a run of ``vertical`` (all it names where the
    run's shape is refused)."""
    try:
        fields = Oil.parse_config(raw).for_run(RunShape(vertical)).required_fields()
        return tuple(dict.fromkeys(f.stream for f in fields if f.stream != "primary"))
    except ValueError:
        return tuple(raw[k] for k in ("atmos_stream", "waves_stream", "ice_stream") if k in raw)


def resolve(raw, vertical="z_level", *, others=None, streams=None, **facts):
    names = streams_read(raw, vertical) if streams is None else streams
    facts = {"mesh": "fesom2", "integrator": "rk2", "diffusion": "off", "composition": None,
             "time_dir": 1.0, **facts}
    return registry.resolve_modules(
        {"oil": raw, **(others or {})},
        RunFacts(backend="numba", vertical=vertical,
                 aux_streams=tuple((s,) + STREAMS[s] for s in names), **facts))


def refused(call, *args, **kw) -> str:
    with pytest.raises(ValueError) as exc:
        call(*args, **kw)
    return str(exc.value)


def written(tmp_path, raw, *, three_d=True, streams=None, others=None, mesh_type="fesom2",
            time_dir=1.0, beaching=None, mode=None, numerics=None, data=None):
    """The YAML of a run (its files are never opened)."""
    names = streams_read(raw, "z_level" if three_d else "2d") if streams is None else streams
    num = {"integrator": "rk2", **(numerics or {})}
    if beaching is not None:
        num["beaching"] = beaching
    aux = {"aux_streams": {s: {"reader": STREAMS[s][0], "path": f"{s}.nc",
                               "variables": {r: r for r in STREAMS[s][1]},
                               "time_averaging": "instant"} for s in names}} if names else {}
    doc = {"mode": {"Fdrift2D": not three_d, "Fdrift3D": three_d, "time_dir": time_dir,
                    **(mode or {})},
           "mesh": {"type": mesh_type}, "numerics": num, "data": {**aux, **(data or {})},
           "time": {}, "modules": {"oil": raw, **(others or {})}}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(doc))
    return path


def refused_at_load(tmp_path, raw, **kw) -> str:
    """The refusal of ``load_config``, the same as that of ``kelp info``."""
    cfg = written(tmp_path, raw, **kw)
    text = refused(load_config, str(cfg))
    assert info_error(cfg) == text
    return text


def context(module: Oil, *, others=None, units="degC", z0=0.0, release_z=None, masses=None,
            weights=None, dt=600.0, convention="eos80", three_d=True):
    """The context of ``module.preflight`` in a run over 10 layers of 5 m."""
    n = 0 if release_z is None else len(release_z)
    n = n if masses is None else len(masses)
    config = SimpleNamespace(
        mode=SimpleNamespace(Fdrift3D=three_d, time_dir=1.0, var_u="u", var_v="v"),
        modules=None, mesh=SimpleNamespace(type="fesom2"),
        data=SimpleNamespace(ts_convention=convention),
        numerics=SimpleNamespace(integrator="rk2", Dmin=0.1, z0b_min=1e-3,
                                 diffusion=SimpleNamespace(enabled=False, az_const=0.0,
                                                           var_az=None, seed=7)))
    ctx = pre.build_context(
        config, cm.column_mesh(np.arange(0.0, 51.0, 5.0) + z0), dt=dt, time_dir=1.0,
        integrator="rk2", time_units="seconds since 2000-01-01", calendar="standard", t_first=0.0,
        t_last=6000.0, n_particles=0, particle_offset=0, release_step=None, seed_path=None,
        first_record=None, primary_units={"temp": units, "salt": "psu"})
    ctx = dataclasses.replace(
        ctx, modules={"oil": module.canonical_config(), **(others or {})}, n_particles=n,
        release_step=np.zeros(n, np.int64),
        release_z=np.zeros(n) if release_z is None else np.asarray(release_z, float),
        _seed_weights=lambda: None if masses is None else np.asarray(masses, float),
        _statistics_weights=weights)
    bound = SimpleNamespace(module=module, name="oil", module_id=module.module_id)
    return dataclasses.replace(ctx, _field_units=pre._bind_field_units(bound, ctx))


def check(module: Oil, **kw) -> Preflight:
    return module.preflight(context(module, **kw))


# ---------------------------------------------------------------------------
# 1. the configuration
# ---------------------------------------------------------------------------

def test_parse_and_canonical():
    """The canonical configuration holds the defaults that need only the section, numbers as
    floats, and the six keys that depend on the run as given (None where omitted); it parses to
    itself, and is the same in a 2-D and in a 3-D run.

    Mutants: ``for_run`` writes the effective ``vertical`` into the configuration -> red (the
    registry refuses the changed configuration); a default left out of the canonical
    configuration -> red."""
    raw = section(**ICE, mass_max_kg=2.0, seed=11)
    module = Oil.parse_config(raw)
    want = {"rho_kgm3": 880.0, "mu_pas": 0.05, "sigma_ow": 0.022, "temp_var": "temp",
            "salt_var": "salt", "evaporation": "fingas_log", "pct_d": 15.0, "f_max": 0.6,
            "vertical": None, "entrainment": None, "sea_state": "waves", "fetch_m": 170000.0,
            "period_kind": "tp", "sigma_log10": 0.4, "rise_law": "tkalich", "windage": None,
            "stokes_attribution": None, "ice_ramp": True, "emulsification": False,
            "particle_mass_kg": 1.0, "mass_max_kg": 2.0, "mass_quantum_kg": None,
            "atmos_stream": "atmos", "waves_stream": "waves", "ice_stream": "ice",
            "dt_vert_s": 60.0, "max_forcing_interval_h": 6.0, "ice_max_interval_d": 1.0,
            "seed": 11}
    got = module.canonical_config()
    assert got == want
    assert type(got["rho_kgm3"]) is float and type(got["seed"]) is int
    assert Oil.parse_config(got).canonical_config() == got
    empty = Oil.parse_config(section()).canonical_config()
    assert {k for k, v in empty.items() if v is None} == set(AS_GIVEN)
    assert Oil.parse_config(section(vertical=False, windage=0.03)).canonical_config()[
        "windage"] == 0.03
    for vertical in ("2d", "z_level"):
        assert resolve(raw, vertical).modules[0].config == want
    assert module.seed == 11 and Oil.parse_config(section()).seed is None
    assert Oil.PATH_KEYS == ("record",)


@pytest.mark.parametrize("given, flat, deep", [
    ({}, (False, False), (True, True)),
    ({"entrainment": False}, (False, False), (True, False)),
    ({"vertical": False}, (False, False), (False, False)),
])
def test_effective_shape(given, flat, deep):
    """``vertical`` follows the run's dimension and ``entrainment`` follows ``vertical``, where
    they are not given; the declaration needs the run's shape.

    Mutant: ``entrainment`` on in a 2-D run -> red."""
    for shape, want in ((FLAT, flat), (DEEP, deep)):
        module = shaped(shape, **given)
        assert (module._vertical, module._entrainment) == want
        names = {p.name for p in module.properties()}
        assert (set(COLUMN) <= names) is want[1] and (set(COLUMN) & names == set()) is not want[1]
    with pytest.raises(RuntimeError, match="before for_run"):
        Oil.parse_config(section()).properties()


@pytest.mark.parametrize("given, stokes, windage, attribution", [
    ({}, False, 0.03, ""),
    ({}, True, 0.02, "fitted_with_stokes"),
    ({"stokes_attribution": "unknown"}, True, 0.02, "unknown"),
    ({"windage": 0.03, "stokes_attribution": "unknown"}, True, 0.03, "unknown"),
    ({"windage": 0.02}, False, 0.02, ""),
    ({"windage": 0.1}, False, 0.1, ""),
    ({"windage": 0}, False, 0.0, ""),
])
def test_effective_windage(given, stokes, windage, attribution):
    """The wind drag is 0.02 beside the Stokes module and 0.03 without it (Roehrs et al. 2018,
    pp. 1585-1586), where it is not given; the attribution is recorded beside that module only.

    Mutants: the two defaults exchanged -> red; the attribution recorded without the Stokes
    module -> red."""
    pf = check(shaped(**given), others={"stokes": {"source": "waves"}} if stokes else None)
    assert pf.metadata["windage"] == pf.constants["alpha_w"] == windage
    assert pf.metadata["stokes_attribution"] == attribution


PARSE = {
    "percent": ({"windage": 2}, "windage: 2; valid: a fraction in [0, 0.1] (0.02 is 2 %), not a "
                                "percent"),
    "windage above": ({"windage": 0.15}, "windage: 0.15; valid: a fraction in [0, 0.1] (0.02 is "
                                         "2 %), not a percent"),
    "no column": ({"entrainment": True, "vertical": False},
                  "entrainment needs vertical: true (droplets in the water column)"),
    "record and density": ({"record": "r.json", "mu_pas": None, "sigma_ow": None},
                           "rho_kgm3 has no effect with a record (the record gives the density); "
                           "remove it"),
    "record and viscosity": ({"record": "r.json", "rho_kgm3": None, "sigma_ow": None},
                             "mu_pas has no effect with a record (the record gives the viscosity); "
                             "remove it"),
    "medslik sub-steps": ({"medslik_n_sub": 0}, "medslik_n_sub: the MEDSLIK scheme takes 4 "
                          "sub-steps per step in this version; remove the key"),
    "dt_vert": ({"dt_vert": 60}, "dt_vert: valid: dt_vert_s (seconds, the sub-step of the droplet "
                                 "rise)"),
    "unknown": ({"windge": 1, "api": 2},
                f"unknown keys api, windge; valid: {', '.join(oil_mod.KEYS)}"),
    "no density": ({"rho_kgm3": None}, "rho_kgm3 is required without a record; valid: a number in "
                                       "(600, 1100) kg m-3"),
    "no viscosity": ({"mu_pas": None}, "mu_pas is required without a record; valid: a finite "
                                       "number > 0 (Pa s)"),
    "density": ({"rho_kgm3": 1200.0}, "rho_kgm3: 1200.0; valid: a number in (600, 1100) kg m-3"),
    "density at the bound": ({"rho_kgm3": 600}, "rho_kgm3: 600; valid: a number in (600, 1100) kg "
                                                "m-3"),
    "viscosity": ({"mu_pas": 0.0}, "mu_pas: 0.0; valid: a finite number > 0 (Pa s)"),
    "tension": ({"sigma_ow": 0.5}, "sigma_ow: 0.5; valid: a number in (0.001, 0.1) N m-1"),
    "no temperature": ({"temp_var": None}, "temp_var is required; valid: the name of a variable "
                                           "of the run's output"),
    "no pct_d": ({"pct_d": None}, "pct_d is required with evaporation: fingas_log without a "
                 "record; valid: a number in [0, 100] (% of the mass distilled at 180 degC)"),
    "pct_d": ({"pct_d": 120.0}, "pct_d: 120.0; valid: a number in [0, 100] (% of the mass "
                                "distilled at 180 degC)"),
    "no f_max": ({"f_max": None}, "f_max is required with evaporation: fingas_log (the fraction of "
                 "the oil that can evaporate; it has no published default); valid: a fraction in "
                 "(0, 1]"),
    "f_max": ({"f_max": 0}, "f_max: 0; valid: a fraction in (0, 1]"),
    "no p0_bar": ({**MEDSLIK, "p0_bar": None}, "p0_bar is required with evaporation: medslik; "
                                               "valid: a finite number > 0 (bar)"),
    "p0_bar": ({**MEDSLIK, "p0_bar": -1.0}, "p0_bar: -1.0; valid: a finite number > 0 (bar)"),
    "film_m": ({**MEDSLIK, "film_m": 0.0}, "film_m: 0.0; valid: a finite number > 0 (m)"),
    "evaporation": ({"evaporation": "fingas"}, "evaporation: 'fingas'; valid: fingas_log, medslik, "
                                               "fractions, none"),
    "fetch": ({"fetch_m": 0.0}, "fetch_m: 0.0; valid: a finite number > 0 (m)"),
    "droplet width": ({"sigma_log10": 1.5}, "sigma_log10: 1.5; valid: a number in [0.1, 1]"),
    "droplet width below": ({"sigma_log10": 0.05}, "sigma_log10: 0.05; valid: a number in [0.1, "
                                                   "1]"),
    "rise law": ({"rise_law": "stokes"}, "rise_law: 'stokes'; valid: tkalich, johansen2000"),
    "period": ({"period_kind": "tm10"}, "period_kind: 'tm10'; valid: tp, tm02, tm01"),
    "attribution": ({"stokes_attribution": "both"}, "stokes_attribution: 'both'; valid: "
                    "fitted_with_stokes, fitted_without_stokes, unknown"),
    "quantum": ({"mass_quantum_kg": 1e-310}, "mass_quantum_kg: 1e-310; valid: a finite number of "
                "kg >= 2.2250738585072014e-308 (the smallest normal float64)"),
    "particle mass": ({"particle_mass_kg": math.nan}, "particle_mass_kg: nan; valid: a finite "
                                                      "number > 0 (kg)"),
    "largest mass": ({"mass_max_kg": 0}, "mass_max_kg: 0; valid: a finite number > 0 (kg)"),
    "number as a flag": ({"mass_max_kg": True}, "mass_max_kg: True; valid: a finite number > 0 "
                                                "(kg)"),
    "sub-step": ({"dt_vert_s": -60}, "dt_vert_s: -60; valid: a finite number > 0 (s)"),
    "interval": ({"max_forcing_interval_h": 0}, "max_forcing_interval_h: 0; valid: a finite number "
                                                "of hours > 0"),
    "ice interval": ({"ice_max_interval_d": 0}, "ice_max_interval_d: 0; valid: a finite number of "
                                                "days > 0"),
    "seed": ({"seed": 2 ** 64}, f"seed: {2 ** 64}; valid: an integer in [0, 2**64)"),
    "seed as a flag": ({"seed": True}, "seed: True; valid: an integer in [0, 2**64)"),
    "flag as text": ({"vertical": "on"}, "vertical: 'on'; valid: true or false"),
    "flag as text 2": ({"entrainment": "false"}, "entrainment: 'false'; valid: true or false"),
    "flag as a number": ({"ice_ramp": 1}, "ice_ramp: 1; valid: true or false"),
    "stream": ({"atmos_stream": 3}, "atmos_stream: 3; valid: the name of a data.aux_streams entry"),
    "emulsion without a record": (
        {"emulsification": True}, "emulsification: true needs an oil record (the largest water "
        "content and the onset of the emulsion); valid: with record, or emulsification: false"),
    "y_max without a record": ({"y_max": 0.5}, "y_max replaces a value of an oil record; valid: "
                                               "with record, or leave y_max out"),
    "y_max": ({"y_max": 1.0}, "y_max: 1.0; valid: a fraction in [0, 1)"),
    "f_bull": ({"f_bull": 1.2}, "f_bull: 1.2; valid: a fraction in [0, 1]"),
}


@pytest.mark.parametrize("name", PARSE)
def test_parse_refusals(name):
    """Every refusal of the section alone, with its text.

    Mutants: ``windage`` accepted up to 1 -> red; ``f_max: 0`` accepted -> red; a string taken as
    a flag -> red; a subnormal quantum accepted -> red."""
    change, text = PARSE[name]
    assert refused(Oil.parse_config, section(**change)) == text


def test_parse_accepts_the_bounds():
    """The closed ends of the ranges."""
    for change in ({"windage": 0.1}, {"windage": 0}, {"f_max": 1}, {"pct_d": 0}, {"pct_d": 100},
                   {"sigma_log10": 0.1}, {"sigma_log10": 1}, {"seed": 2 ** 64 - 1},
                   {"evaporation": "none", "f_max": None, "pct_d": None},
                   {"mass_quantum_kg": 2.2250738585072014e-308}):
        Oil.parse_config(section(**change))


# ---------------------------------------------------------------------------
# 2. the declaration
# ---------------------------------------------------------------------------

def _bytes(specs):
    return sum(np.dtype(p.dtype).itemsize for p in specs)


def test_property_sets():
    """The properties of the slick (68 bytes per particle), with entrainment those of the droplet
    (117), with a record those of the emulsion (24 more); the nine counters in every set, all kept
    over a restart.

    Mutants: the droplet set declared in a 2-D run -> red; a counter declared only with its process
    -> red; ``oil_q0`` written -> red; ``oil_mass`` not started from the seed's weight -> red."""
    sets = ((shaped(FLAT), SURFACE + COUNTERS, 68), (shaped(), SURFACE + COLUMN + COUNTERS, 117),
            (shaped(entrainment=False), SURFACE + COUNTERS, 68),
            (as_record(FLAT), SURFACE + RECORD + COUNTERS, 92),
            (as_record(), SURFACE + COLUMN + RECORD + COUNTERS, 141))
    for module, names, size in sets:
        specs = module.properties()
        assert tuple(p.name for p in specs) == names
        assert _bytes(specs) == size and all(p.restart for p in specs)
    by_name = {p.name: p for p in as_record().properties()}
    integers = {"oil_q0": "int64", "oil_sea_ok": "int8", **dict.fromkeys(COUNTERS, "int32")}
    for name, p in by_name.items():
        assert p.dtype == integers.get(name, "float64"), name
        assert p.scope == ("trajectory" if name in COUNTERS else "record"), name
        assert p.initial == {"oil_mass": 1.0, "oil_sea_ok": 1}.get(name, 0), name
        assert p.initial_from == ("seed_weight" if name == "oil_mass" else None), name
        assert p.units and p.long_name, name
    hidden = {name for name, p in by_name.items() if not p.to_write}
    assert hidden == {"oil_q0", "oil_w", "oil_q_ent", "oil_hs", "oil_d50", "oil_d_o", "oil_sea_ok"}
    units = {n: by_name[n].units for n in ("oil_mass", "oil_mass_evap", "oil_f_evap", "oil_d",
                                           "oil_w", "oil_q_ent", "oil_rho", "oil_mu")}
    assert units == {"oil_mass": "kg", "oil_mass_evap": "kg", "oil_f_evap": "1", "oil_d": "m",
                     "oil_w": "m s-1", "oil_q_ent": "s-1", "oil_rho": "kg m-3", "oil_mu": "Pa s"}


@pytest.mark.parametrize("given, initial", [
    ({}, 1.0), ({"particle_mass_kg": 3.0}, 3.0), ({"mass_max_kg": 2.0}, 1.0),
    ({"particle_mass_kg": 3.0, "mass_max_kg": 2.0}, 2.0)])
def test_initial_mass(given, initial):
    """``oil_mass`` starts at ``min(particle_mass_kg, mass_max_kg)`` where the seeds have no
    weight.

    Mutant: ``particle_mass_kg`` alone -> red."""
    assert shaped(**given).properties()[0].initial == initial


def _wants(module):
    return [(f.stream, f.var, f.north, f.role, f.units, f.warn_interval_s)
            for f in module.required_fields()][2:]


def test_field_requirements():
    """Temperature and salinity always, from the run's own output by the names of the section; the
    wind at every stage with a wind drag, at the step start with a process that reads it; the waves
    with entrainment from a wave stream; the ice with ``ice_ramp``.

    Mutants: the waves read under JONSWAP -> red; the wind read with ``windage: 0`` and no other
    process -> red; the forcing interval not passed on -> red."""
    module = shaped(temp_var="thetao", salt_var="so")
    assert [(f.stream, f.var, f.role, f.source_var) for f in module.required_fields()[:2]] == [
        ("primary", "temp", "passive_step", "thetao"), ("primary", "salt", "passive_step", "so")]
    h6 = 21600.0
    stage = ("atmos", "u10", "v10", "active_stage", "m s-1", h6)
    step = ("atmos", "u10", "v10", "passive_step", "m s-1", h6)
    hs = ("waves", "hs", None, "passive_step", "m", h6)
    tp = ("waves", "tp", None, "passive_step", "s", h6)
    assert _wants(module) == [stage, step, hs, tp]
    assert _wants(shaped(FLAT)) == [stage] and _wants(shaped(FLAT, **BARE)) == []
    assert _wants(shaped(windage=0)) == [step, hs, tp]
    assert _wants(shaped(FLAT, **MEDSLIK, windage=0)) == [step]
    assert _wants(shaped(**JONSWAP)) == [stage, step]
    assert _wants(as_record(FLAT, windage=0)) == [step]
    assert _wants(shaped(period_kind="tm02", max_forcing_interval_h=24))[2:] == [
        ("waves", "hs", None, "passive_step", "m", 86400.0),
        ("waves", "tm02", None, "passive_step", "s", 86400.0)]
    ice = shaped(FLAT, **BARE, **ICE).required_fields()[2]
    assert (ice.stream, ice.var, ice.role, ice.evaluator, dict(ice.params), ice.warn_interval_s) == (
        "ice", "conc", "active_stage", "masked_uv", {"floor": 0.01}, 86400.0)
    ice = shaped(FLAT, **BARE, **ICE, ice_max_interval_d=2).required_fields()[2]
    assert (ice.warn_interval_s, ice.cadence_key) == (172800.0, "ice_max_interval_d")


def test_resources_and_boundaries():
    """A droplet that reaches the surface joins the slick (``vertical``); without droplets the
    module writes no boundary.  The initial state is ``(SURFACED, SURFACE_HIT)``.

    Mutant: the boundary written without ``vertical`` -> red."""
    for module, deep in ((shaped(), True), (shaped(entrainment=False), True),
                         (shaped(vertical=False), False), (shaped(FLAT), False)):
        writes = module.resources().writes
        assert "status.initial" in writes and ("boundary.surface" in writes) is deep
        assert module.boundaries().surface is (Outcome.TO_SURFACED if deep
                                               else Outcome.CLAMP_ALIVE)
        assert module.boundaries().bottom is Outcome.CLAMP_ALIVE
        assert module.initial_pairs() == ((6, int(StatusReason.SURFACE_HIT)),)
    assert Oil.module_id == 37 and Oil.version == "1"


# ---------------------------------------------------------------------------
# 3. the initial state and the release mass
# ---------------------------------------------------------------------------

def _init_kernels(module):
    return [k for k in module.kernels() if k.hook == "init_particles"]


def test_init_kernels_and_order(tmp_path):
    """The initial state, then the released quanta, then the rounded mass, then a record's density
    and viscosity.  Through the generated driver masses of 1, 2 and 1.5 kg at a quantum of
    ``2**-23`` kg give 8388608, 16777216 and 12582912 quanta, and ``oil_mass == oil_q0 * q`` bit
    for bit also for masses that are not whole quanta; the particle is ``SURFACED`` with
    ``SURFACE_HIT`` at the depth of the surface.

    Mutants: ``oil_init_mass`` returning the seed's mass -> red (0.1 kg); the quanta by
    ``floor(x + 1/2)`` -> red (2.5 quanta round to 2); the status ``ALIVE`` -> red."""
    from kelp.backends.numba.driver_gen import bind_kernel
    from kelp.backends.numba.hook_drivers import layout_of
    from kelp.core.particles import ParticleState
    from kelp.engine.column import InitStep
    assert [k.function.__name__ for k in _init_kernels(as_record())] == [
        "oil_init_status", "oil_init_q0", "oil_init_mass", "oil_init_rho", "oil_init_mu"]
    specs = _init_kernels(shaped())
    assert [(k.function.__name__, k.inputs, k.outputs) for k in specs] == [
        ("oil_init_status", (), ("status", "reason")),
        ("oil_init_q0", ("oil_mass", "const.q"), ("oil_q0",)),
        ("oil_init_mass", ("oil_mass", "const.q"), ("oil_mass",))]
    kernels = tuple(bind_kernel(k, 37) for k in specs)
    plan = SimpleNamespace(init=(None, None, layout_of(kernels, "init_particles"), kernels))
    q = 2.0 ** -23
    masses = np.array([1.0, 2.0, 1.5, 0.1, 2.5 * q, 3.5 * q])
    n = masses.size
    step = InitStep(plan, tmp_path, seed_columns={}, constants=np.array([q]), seeds=(0, 0, 0),
                    z_top=0.0, initial=((6, 3),), writer="oil", module_of={37: "oil"})
    state = ParticleState(lon=np.zeros(n), lat=np.zeros(n), z=np.full(n, 4.0),
                          status=np.ones(n, np.int8),
                          nearest_node=np.zeros(n, np.int64),
                          extras={"oil_mass": masses.copy(), "oil_q0": np.zeros(n, np.int64)})
    out = step.run(state, np.ones(n, bool), g=0, t=0.0, dt=600.0, time_dir=1.0, real_id=0,
                   particle_offset=0)
    q0, mass = ref.release_quanta(masses, q)
    got = out.extras["oil_q0"]
    assert got.dtype == np.int64 and got.tolist() == [8388608, 16777216, 12582912, 838861, 2, 4]
    assert np.array_equal(got, q0)
    assert np.array_equal(out.extras["oil_mass"].view(np.uint64), mass.view(np.uint64))
    assert np.array_equal(out.extras["oil_mass"].view(np.uint64),
                          (got.astype(float) * q).view(np.uint64))
    assert out.extras["oil_mass"][3] != 0.1
    assert set(out.status) == {6} and set(out.failure_reason) == {3} and not out.z.any()


# ---------------------------------------------------------------------------
# 4. the run's shape and the scope
# ---------------------------------------------------------------------------

def test_for_run_refusals(tmp_path):
    """Droplets in 2-D, a 2-D run of another level than the surface, ``entrainment`` without
    droplets: refused at the load of the configuration.

    Mutant: ``sigma_mean`` not looked at -> red."""
    p = "modules.oil: "
    flat = section(waves_stream=None)
    assert refused_at_load(tmp_path, section(vertical=True), three_d=False) == (
        p + "vertical needs a 3-D run (mode.Fdrift3D: true); valid: vertical: false")
    assert refused_at_load(tmp_path, flat, three_d=False, mode={"sigma_layer": 2}) == (
        p + "oil acts at the sea surface; this 2-D run tracks layer 2 (mode.sigma_layer); valid: "
            "mode.sigma_layer null or 0")
    assert refused_at_load(tmp_path, flat, three_d=False, mode={"sigma_mean": True}) == (
        p + "oil acts at the sea surface; this 2-D run asks for the vertical mean "
            "(mode.sigma_mean: true); valid: mode.sigma_mean false")
    assert refused_at_load(tmp_path, section(entrainment=True), three_d=False) == (
        p + "entrainment needs vertical: true (droplets in the water column)")
    load_config(str(written(tmp_path, flat, three_d=False, mode={"sigma_layer": 0})))


def test_a_current_linear_in_depth(tmp_path):
    """``mode.uv_vertical: linear`` changes nothing in the module: the same configuration and the
    same kernels, with the wind, the ice and the droplets; a run without wind loads.

    Mutant: the refusal of ``uv_vertical`` in ``for_run`` put back -> red."""
    linear = RunShape("z_level", uv_vertical="linear")
    for change in ({}, ICE, BARE):
        layer, line = shaped(**change), shaped(linear, **change)
        assert line.settings == layer.settings
        assert [k.hook for k in line.kernels()] == [k.hook for k in layer.kernels()]
    load_config(str(written(tmp_path, section(**BARE), mode={"uv_vertical": "linear"})))


def test_scope():
    """FESOM2, HEALPix and velocities on the cell sides, 2-D and 3-D, are the module's own allowed
    rows; every other mesh is refused, also where no wind or ice term would be refused by its own
    check; the adaptive step by its own row.

    Mutant: the oil rows left out of the matrix -> red (a run on FESOM 1.4 accepted)."""
    quiet = section(windage=0, evaporation="none", atmos_stream=None, waves_stream=None,
                    entrainment=False)
    for mesh in ("fesom2", "healpix"):
        for vertical, tail in (("2d", "2d"), ("z_level", "z")):
            for raw in (section(), quiet):
                got = resolve(raw, vertical, mesh=mesh)
                assert got.modules[0].capability.row_id == f"oil_{mesh}_{tail}"
    for vertical, row in (("2d", "oil_side_2d"), ("z_level", "side_3d_oil")):
        for raw in (section(), quiet):
            got = resolve(raw, vertical, mesh="side", uv_interp="side")
            assert got.modules[0].capability.row_id == row
    for mesh, vertical in (("fesomc", "sigma"), ("fesomc", "2d"), ("fvcom", "sigma"), ("fvcom", "2d")):
        for raw in (section(), quiet):
            assert resolve(raw, vertical, mesh=mesh).modules[0].capability.row_id == "oil_nodes"
    end = "row 'oil_other': oil does not run on this mesh in this version"
    for mesh, vertical in (("fesom14", "z_level"), ("fesom14", "2d"), ("nemo", "2d")):
        for raw in (section(), quiet):
            assert refused(resolve, raw, vertical, mesh=mesh).endswith(end), (mesh, vertical)
    assert refused(resolve, section(), integrator="rk45").endswith(
        "row 'rk45': the adaptive RK45 step has no module hooks")


TWO_STATE = {"mode": "two_state", "stream": "ice"}


@pytest.mark.parametrize("other, vertical, streams, text", [
    ({"buoyancy": {"w_sink": {"source": "constant", "value": 1e-3},
                   "surface_outcome": "clamp_alive", "bed_outcome": "clamp_alive"}}, True,
     ("atmos", "waves"),
     "rule 'oil_buoyancy': module 'oil' and module 'buoyancy': oil and buoyancy move the same "
     "particles vertically by different rules; a run carries one particle type"),
    ({"dvm": {"rule": "solar_switch", "w_down": 0.01, "day_band": [100.0, 150.0],
              "night_band": [0.0, 30.0], "dt_switch": 600.0}}, True, ("atmos", "waves"),
     "rule 'oil_dvm': module 'oil' and module 'dvm': oil and dvm move the same particles "
     "vertically by different rules; a run carries one particle type"),
    ({"windage": {"stream": "atmos", "wind_factor": 0.03}}, True, ("atmos", "waves"),
     "rule 'oil_windage': module 'oil' and module 'windage': the oil module carries its own wind "
     "drag on the slick; use oil.windage instead of the windage module"),
    ({"sea_ice": TWO_STATE}, False, ("atmos", "ice"),
     "rule 'oil_sea_ice': module 'oil' and module 'sea_ice': sea ice as particles and oil in ice "
     "are different particle types; oil in ice uses oil.ice_ramp with an ice stream"),
    ({"sea_ice": {"conc_var": "a_ice"}}, False, ("atmos",),
     "rule 'oil_sea_ice': module 'oil' and module 'sea_ice': sea ice as particles and oil in ice "
     "are different particle types; oil in ice uses oil.ice_ramp with an ice stream"),
], ids=["buoyancy", "dvm", "windage", "two-state ice", "pure ice"])
def test_pair_rules(tmp_path, other, vertical, streams, text):
    """Modules that move the same particle by another rule are refused with oil.

    Mutant: a rule left out -> red; ``oil_sea_ice`` after ``masked_primary_add`` -> red for pure
    ice."""
    kw = {}
    if "conc_var" in other.get("sea_ice", {}):
        kw = {"mode": {"var_u": "uice", "var_v": "vice"}, "data": {"time_averaging": "mean"},
              "numerics": {"uv_interp": "barycentric"}}
    got = refused_at_load(tmp_path, section(), three_d=vertical, others=other, streams=streams,
                          **kw)
    assert got == f"modules: {text}"


def test_combined_composition():
    """The combined composition is refused also where the module has no wind and no ice term.

    Mutant: the rule ``oil_combined`` left out -> red."""
    kw = {"diffusion": "em", "integrator": "euler"}
    assert refused(resolve, section(**BARE), composition="combined", **kw) == (
        "modules: rule 'oil_combined': module 'oil' and the run has composition 'combined': the "
        "combined composition adds the diffusion kick inside the Euler step, where the slick's "
        "wind and ice terms cannot act")
    resolve(section(**BARE), composition="split", **kw)


# ---------------------------------------------------------------------------
# 5. the streams
# ---------------------------------------------------------------------------

WIND_DRAG = ("the wind drag on the slick needs the 10-m wind: set oil.atmos_stream, or "
             "oil.windage: 0")


@pytest.mark.parametrize("change, three_d, text", [
    ({**MEDSLIK, **BARE}, True, "evaporation: medslik needs the 10-m wind: set oil.atmos_stream, "
                                "or oil.evaporation: fingas_log or none"),
    ({**BARE, "ice_ramp": True}, True, "ice_ramp needs the ice concentration and velocity: set "
                                       "oil.ice_stream, or oil.ice_ramp: false"),
    ({**BARE, "record": "r.json", "rho_kgm3": None, "mu_pas": None, "sigma_ow": None}, True,
     "emulsification needs the 10-m wind: set oil.atmos_stream, or oil.emulsification: false"),
    ({**BARE, "windage": None}, True, WIND_DRAG), ({**BARE, "windage": 0.02}, False, WIND_DRAG),
    ({"waves_stream": None}, True, NO_WAVES),
    ({**JONSWAP, "windage": 0, "atmos_stream": None}, True,
     "sea_state: jonswap_from_wind needs the 10-m wind: set oil.atmos_stream, or "
     "oil.entrainment: false"),
    ({"windage": 0, "atmos_stream": None}, True,
     "entrainment needs the 10-m wind (the breaking of the waves): set oil.atmos_stream, or "
     "oil.entrainment: false"),
], ids=["medslik", "ice", "emulsion", "default drag", "drag", "no waves", "JONSWAP", "waves only"])
def test_missing_streams(tmp_path, change, three_d, text):
    """A process without its stream is refused at the load, before the fields of the module are
    looked for, naming the key that gives the stream and the one that switches the process off.

    Mutant: the checks in ``preflight`` -> red (the registry's text on a missing stream)."""
    raw = section(**change)
    assert refused_at_load(tmp_path, raw, three_d=three_d) == f"modules.oil: {text}"


@pytest.mark.parametrize("change, vertical, streams", [
    ({}, "z_level", ("atmos", "waves")),
    (JONSWAP, "z_level", ("atmos",)),
    ({"waves_stream": None}, "2d", ("atmos",)),
    (ICE, "z_level", ("atmos", "waves", "ice")),
    (BARE, "z_level", ()),
    (BARE, "2d", ()),
], ids=["waves and wind", "JONSWAP", "2-D slick", "ice", "no stream", "no stream 2-D"])
def test_accepted_configurations(change, vertical, streams):
    """The configurations the module takes, with the streams they read.  Without wind drag, waves
    and MEDSLIK the module reads no stream, adds no velocity and declares no droplet, also with
    ``vertical`` (the surface boundary stays its own)."""
    raw = section(**change)
    assert streams_read(raw, vertical) == streams
    got = resolve(raw, vertical)
    assert {f.stream for f in got.stream_fields} == set(streams)
    m = got.modules[0]
    assert ("velocity.add" in m.writes) is ("atmos" in streams)
    assert ("boundary.surface" in m.writes) is (vertical == "z_level")
    if change is BARE:
        assert "velocity.vertical" not in m.writes and "status.proposal" not in m.writes
        assert {k.hook for k in m.kernels} == {"init_particles", "update_state", "post_resolve"}


# ---------------------------------------------------------------------------
# 6. the preflight
# ---------------------------------------------------------------------------

def test_stokes_rows():
    """Beside the Stokes module: a Stokes drift made from the wind is refused, an explicit wind
    drag names its attribution; without that module the attribution is refused.

    Mutant: the ``wind_fraction`` source accepted -> red."""
    waves = {"stokes": {"source": "waves"}}
    assert refused(check, shaped(FLAT), others={"stokes": {"source": "wind_fraction"}}) == (
        "the stokes module with source wind_fraction adds a fixed fraction of the 10-m wind along "
        "the wind, the same term as the oil wind drag; valid: stokes.source: waves")
    assert refused(check, shaped(windage=0.03), others=waves) == (
        "stokes_attribution is required with the stokes module and an explicit windage (0.03): a "
        "wind drag fitted to observed drift may already contain the Stokes drift; valid: "
        "fitted_with_stokes, fitted_without_stokes, unknown")
    assert refused(check, shaped(stokes_attribution="unknown")) == (
        "stokes_attribution: unknown has no effect without the stokes module; remove it")


def test_column_rows():
    """The sea surface at the top interface (with ``vertical``), and a release at depth 0 in 2-D
    as in 3-D, naming the first seed row below it.

    Mutants: the release depth not looked at -> red; the row counted from 0 -> red; the interface
    checked without ``vertical`` too -> red."""
    top = ("vertical: true needs the sea surface at the top interface (z_levels[0] = 0); the "
           "mesh's z_levels[0] is 2 m; valid: vertical: false, or a mesh whose first interface is "
           "0")
    assert refused(check, shaped(), z0=2.0) == top
    check(shaped(vertical=False), z0=2.0)
    depth = ("release depth 12.5 m at seed row 3; valid: 0 (a surface release; subsurface "
             "releases arrive in a later version)")
    for module, three_d in ((shaped(), True), (shaped(FLAT), False)):
        assert refused(check, module, release_z=[0.0, 0.0, 12.5, 3.0], three_d=three_d) == depth
        check(module, release_z=[0.0, 0.0], three_d=three_d)


def test_seed_masses_need_the_largest():
    """A weight column needs ``mass_max_kg``: an omitted key and an explicit 1.0 are told apart.

    Mutant: the check on the effective value -> red (accepted with the default)."""
    assert refused(check, shaped(), masses=[0.5, 1.0]) == (
        "mass_max_kg is required with a weight column in the seed file (the same mass quantum in "
        "every shard); valid: the largest release mass of all seeds, kg")
    pf = check(shaped(mass_max_kg=1.0), masses=[0.5, 1.0])
    assert pf.metadata["has_seed_weights"] == 1 and type(pf.metadata["has_seed_weights"]) is int
    assert check(shaped()).metadata["has_seed_weights"] == 0


def test_statistics_weights():
    """Statistics weighted by ``oil_mass`` use the quantum, the largest mass and the unit of the
    module; weights on another property are not looked at.

    Mutants: the quantum compared within 20 % -> red; the unit not looked at -> red."""
    q = 2.0 * 2.0 ** -24
    module = shaped(mass_max_kg=2.0)
    good = {"property": "oil_mass", "quantum": q, "max": 2.0, "units": "kg"}
    check(module, weights=good)
    check(module, weights={"property": "bgc_n", "quantum": 1.0, "max": 9.0, "units": None})
    check(module, weights={"property": None, "quantum": 1.0, "max": None, "units": None})
    valid = "valid: the same value (kelp info prints it)"
    for change, text in (
            ({"quantum": 1.1 * q}, f"statistics.weights.quantum {1.1 * q!r} differs from the oil "
                                   f"mass quantum 1.1920928955078125e-07; {valid}"),
            ({"max": 1.0}, "statistics.weights.max 1.0 differs from the oil mass_max_kg 2.0; "
                           + valid),
            ({"units": "g"}, "statistics.weights.units g; valid: kg (oil_mass is in kg)")):
        assert refused(check, module, weights={**good, **change}) == text


def test_units_and_constants():
    """The unit of the temperature is read, never guessed; the run constants of the processes that
    run, and of those that do not a value with which every branch stays finite.

    Mutants: the Kelvin offset left out -> red; the parameters of an unused scheme passed on -> red;
    ``sigma_ln`` without the factor ``ln 10`` -> red."""
    has = "the temperature variable temp has {}; " + UNITS_VALID
    assert refused(check, shaped(), units=None) == has.format("no units attribute")
    assert refused(check, shaped(), units="degF") == has.format("units 'degF'")
    off = {"zero": 0.0, "one": 1.0, "teos10": 0.0, "temp_offset": 0.0, "evap_scheme": 1.0,
           "pct_d": 15.0, "f_max": 0.6, "p0_bar": 0.0, "film_m": 1.0, "entrain": 0.0,
           "jonswap": 0.0, "fetch": 170000.0, "johansen": 0.0, "wind_used": 0.0, "v2": 0.0,
           "ice": 0.0, "emulsify": 0.0, "q": 2.0 ** -24, "rho_o": 880.0, "mu_o": 0.05,
           "sigma_ow": 0.022, "alpha_w": 0.03, "sigma_ln": 0.4 * math.log(10.0)}
    unused = {"p0_bar": 9.0, "film_m": 9.0, "fetch_m": 9.0, "rise_law": "johansen2000"}
    assert dict(check(shaped(FLAT, **unused)).constants) == off
    assert dict(check(shaped()).constants) == {**off, "entrain": 1.0, "wind_used": 1.0}
    got = check(shaped(**MEDSLIK, **JONSWAP, **ICE, fetch_m=5e4, rise_law="johansen2000",
                       windage=0.01, mass_quantum_kg=0.001), units="K", convention="teos10")
    assert dict(got.constants) == {
        **off, "teos10": 1.0, "temp_offset": 273.15, "evap_scheme": 2.0, "pct_d": 0.0,
        "p0_bar": 0.05, "film_m": 0.02, "entrain": 1.0, "jonswap": 1.0, "fetch": 5e4,
        "johansen": 1.0, "wind_used": 1.0, "ice": 1.0, "q": 0.001, "alpha_w": 0.01}
    none = check(shaped(FLAT, evaporation="none")).constants
    assert (none["evap_scheme"], none["f_max"], none["pct_d"]) == (0.0, 1.0, 0.0)


@pytest.mark.parametrize("dt, dt_vert, n", [(600.0, 60, 10), (600.0, 59, 11), (30.0, 60, 1),
                                            (-600.0, 60, 10)])
def test_sub_steps(dt, dt_vert, n):
    """``ceil(|dt| / dt_vert_s)`` sub-steps with ``vertical``, one without.

    Mutant: the quotient rounded down -> red (59 s)."""
    assert check(shaped(dt_vert_s=dt_vert), dt=dt).n_sub == n
    assert check(shaped(vertical=False, dt_vert_s=dt_vert), dt=dt).n_sub == 1


def test_backward_policy(tmp_path):
    """A backward run with droplets is refused at the load with the module's own text (not that of
    the absorbing boundary); the slick alone runs backward with its weathering frozen.

    Mutants: the policy ``ALLOW`` with ``vertical`` -> red; the module's text left out -> red."""
    text = ("modules.oil: a backward oil run is defined for the surface slick only; valid: "
            "oil.vertical: false")
    for raw in (section(), section(entrainment=False)):
        assert refused_at_load(tmp_path, raw, time_dir=-1.0) == text
    assert shaped().backward_policy() is BackwardPolicy.REFUSE
    for vertical in ("2d", "z_level"):
        got = resolve(section(vertical=False), vertical, time_dir=-1.0)
        assert got.modules[0].backward is BackwardPolicy.FREEZE_STATE
        assert got.frozen_backward == ("oil",)


def test_backward_refusal_text(monkeypatch):
    """The optional text of a backward refusal: None or a non-empty str; it is used only where the
    policy refuses, and only in a backward run.

    Mutant: the text used whatever the policy is -> red."""
    monkeypatch.setattr(Oil, "backward_refusal", lambda self: "no")
    resolve(section())
    resolve(section(vertical=False), time_dir=-1.0)
    assert refused(resolve, section(), time_dir=-1.0) == "modules.oil: no"
    for bad in ("", 3):
        monkeypatch.setattr(Oil, "backward_refusal", lambda self: bad)
        with pytest.raises(TypeError, match="backward_refusal must return None or a non-empty str"):
            resolve(section())


def test_convention_and_resuspension(tmp_path):
    """The module depends on the convention of temperature and salinity, and refuses beaching with
    a return to the water; ``never`` and a switched-off beaching section pass.

    Mutant: no reason given -> red."""
    m = shaped()
    assert m.reads_ts_convention() is True
    reason = ("a beached oil particle would return to the water as a neutral particle without a "
              "droplet diameter")
    assert m.refuses_resuspension() == reason
    assert refused_at_load(tmp_path, section(),
                           beaching={"enabled": True, "resuspension": "auto"}) == (
        "modules.oil: numerics.beaching.resuspension: auto is refused with this module: "
        f"{reason}; valid: never")
    for beaching in ({"enabled": True, "resuspension": "never"},
                     {"enabled": False, "resuspension": "auto"}):
        load_config(str(written(tmp_path, section(), beaching=beaching)))


# ---------------------------------------------------------------------------
# 7. the attributes, the lines of kelp info and of the run log
# ---------------------------------------------------------------------------

RUN = RunSubsteps(n_sub=10, dt_sub=60.0)
_TAIL = {"oil_temp_offset": 0.0, "oil_rho_kgm3": 880.0, "oil_mu_pas": 0.05, "oil_sigma_ow": 0.022}
_FINGAS = {"oil_form": "properties", "oil_evaporation": "fingas_log", "oil_f_max": 0.6,
           "oil_pct_d": 15.0, "oil_pct_d_source": "configured"}
_MASS = {"oil_mass_quantum_kg": 5.960464477539063e-08, "oil_mass_max_kg": 1.0,
         "oil_particle_mass_kg": 1.0}
_FLAT = {**_FINGAS, "oil_vertical": "off", "oil_entrainment": "off", "oil_windage": 0.03,
         "oil_ice_ramp": "off", **_MASS, "oil_max_forcing_interval_s": 21600.0, **_TAIL}
_OIL_LINE = "oil properties: rho 880.0 kg m-3, mu 0.05 Pa s, sigma_ow 0.022 N m-1"
_MASS_LINE = "mass: quantum 5.960464477539063e-08 kg, max 1 kg (16777216 quanta); particle mass 1 kg"
ATTRIBUTES = {
    "2-D slick": (FLAT, {}, {}, _FLAT,
                  (_OIL_LINE, _MASS_LINE, "processes: evaporation fingas_log, entrainment off, wind "
                                          "drag 0.03, ice ramp off")),
    "3-D with stokes and ice": (
        DEEP, ICE, {"others": {"stokes": {"source": "waves"}}},
        {**_FINGAS, "oil_vertical": "on", "oil_entrainment": "on", "oil_sea_state": "waves",
         "oil_wave_period_role": "tp", "oil_sigma_log10": 0.4, "oil_rise_law": "tkalich",
         "oil_windage": 0.02, "oil_windage_stokes_attribution": "fitted_with_stokes",
         "oil_ice_ramp": "on", "oil_ice_ramp_limits": (0.3, 0.8), "oil_kh_scale": 1.0, **_MASS,
         "oil_max_forcing_interval_s": 21600.0, "oil_dt_vert_s": 60.0, "oil_n_sub": 10, **_TAIL,
         "oil_entrainment_caveat": CAVEAT},
        (_OIL_LINE, _MASS_LINE,
         "processes: evaporation fingas_log, entrainment on (waves 'waves', hs and tp), rise "
         "tkalich, wind drag 0.02 (fitted_with_stokes), ice ramp on (alpha = clip((A - 0.3)/0.5, "
         "0, 1) on surfaced oil, per stage; Kh unchanged)",
         "sub-steps: 10 (dt 600 s / dt_vert_s 60 s)")),
    "3-D with MEDSLIK and JONSWAP": (
        DEEP, {**MEDSLIK, **JONSWAP, "windage": 0, "rise_law": "johansen2000",
               "max_forcing_interval_h": 24}, {"units": "K", "convention": "teos10"},
        {"oil_form": "properties", "oil_evaporation": "medslik", "oil_f_max": 0.6,
         "oil_p0_bar": 0.05, "oil_film_m": 0.02, "oil_vertical": "on", "oil_entrainment": "on",
         "oil_sea_state": "jonswap_from_wind", "oil_fetch_m": 170000.0, "oil_sigma_log10": 0.4,
         "oil_rise_law": "johansen2000", "oil_windage": 0.0, "oil_ice_ramp": "off", **_MASS,
         "oil_max_forcing_interval_s": 86400.0, "oil_dt_vert_s": 60.0, "oil_n_sub": 10,
         "oil_temp_offset": 273.15, "oil_ts_convention": "teos10", "oil_rho_kgm3": 880.0,
         "oil_mu_pas": 0.05, "oil_sigma_ow": 0.022, "oil_entrainment_caveat": CAVEAT},
        (_OIL_LINE, _MASS_LINE,
         "processes: evaporation medslik, entrainment on (JONSWAP from the 10-m wind, fetch "
         "170000 m), rise johansen2000, wind drag off, ice ramp off",
         "sub-steps: 10 (dt 600 s / dt_vert_s 60 s)")),
    "2-D slick with seed masses": (
        FLAT, {"mass_max_kg": 2}, {"masses": [0.5, 2.0, 1.0]},
        {k: v for k, v in {**_FLAT, "oil_mass_quantum_kg": 1.1920928955078125e-07,
                           "oil_mass_max_kg": 2.0}.items() if k != "oil_particle_mass_kg"},
        (_OIL_LINE, "mass: quantum 1.1920928955078125e-07 kg, max 2 kg (16777216 quanta); 3 seed "
                    "masses 0.5-2 kg",
         "processes: evaporation fingas_log, entrainment off, wind drag 0.03, ice ramp off")),
    "no stream": (
        DEEP, {**BARE, "evaporation": "none"}, {},
        {"oil_form": "properties", "oil_evaporation": "none", "oil_vertical": "on",
         "oil_entrainment": "off", "oil_windage": 0.0, "oil_ice_ramp": "off", **_MASS,
         "oil_dt_vert_s": 60.0, "oil_n_sub": 10, **_TAIL},
        (_OIL_LINE, _MASS_LINE, "processes: evaporation none, entrainment off, wind drag off, ice "
                                "ramp off", "sub-steps: 10 (dt 600 s / dt_vert_s 60 s)")),
}


@pytest.mark.parametrize("name", ATTRIBUTES)
def test_attributes_and_notes(name):
    """The attributes in their order and the lines of ``kelp info``; the attributes come from the
    preflight result alone: a second call, and a module that never saw the run, give the same.

    Mutants: the mass of a particle written beside seed masses -> red; a switch as a boolean ->
    red; the wind drag of the configuration in place of the effective one -> red; an attribute
    read from the module's own settings -> red (another module's settings)."""
    shape, change, kw, want, notes = ATTRIBUTES[name]
    module = shaped(shape, **change)
    pf = check(module, three_d=shape is DEEP, **kw)
    assert pf.notes == notes
    got = module.attributes(pf, RUN)
    assert got == want and list(got) == list(want)
    assert all(type(got[k]) is type(want[k]) for k in want)
    assert pre._check_attributes("oil", got) == got
    assert module.attributes(pf, RUN) == got
    other = Oil.parse_config(section(sigma_log10=0.9, dt_vert_s=1, period_kind="tm01", rho_kgm3=950,
                                     evaporation="none", particle_mass_kg=7))
    assert other.attributes(pf, RUN) == got
    for key, value in pf.metadata.items():
        assert type(value) in (str, int, float), key


def test_leg_summary():
    """The totals of the nine counters, summed in 64 bits.

    Mutants: the sums in the counters' own 32 bits -> red; two counters exchanged -> red."""
    arrays = {name: np.array([10 * k, 1], np.int32) for k, name in enumerate(COUNTERS)}
    assert shaped().leg_summary(arrays) == (
        "oil: entrained 1, surfaced 11, beached 21; invalid samples (particle-steps so far): "
        "temperature or salinity 51, wind 61, sea state 31, ice 41; oil not lighter than the "
        "water 71; below the pour point 81")
    top = np.full(2, 2 ** 31 - 1, np.int32)
    assert shaped(FLAT).leg_summary(dict.fromkeys(COUNTERS, top)).count("4294967294") == 9


# ---------------------------------------------------------------------------
# 8. runs
# ---------------------------------------------------------------------------

GRID = {"lon": np.arange(4.0, 6.01, 0.5), "lat": np.arange(4.0, 6.01, 0.5)}
LEVELS = (0.0, 5.0, 10.0, 20.0)


def _run_config(tmp_path, raw, *, seeds, three_d=False, wind_every=1.0, n_steps=3, **kw):
    """A run at rest under a wind of 10 m/s and waves, whose temperature is 10 degC."""
    import xarray as xr
    mesh = sd.fesom2_mesh(tmp_path, lon0=4.5, lat0=4.5, nx=5, ny=5, step=0.25,
                          z_levels=LEVELS if three_d else None)
    times = sd.hourly(4) if wind_every == 1.0 else np.arange(3) * wind_every * sd.H
    flow = sd.fesom2_flow(tmp_path / "flow_uv.nc", mesh, sd.hourly(4), 0.0, 0.0,
                          0.0 if three_d else None)
    with xr.open_dataset(flow, decode_times=False) as ds:
        like = ds["unod" if three_d else "u"]
        full = ds.assign(temp=(like.dims, np.full(like.shape, 10.0), {"units": "degC"}),
                         salt=(like.dims, np.full(like.shape, 35.0), {"units": "psu"})).load()
    data = tmp_path / "flow.nc"
    full.to_netcdf(data)
    streams = {"atmos": sd.stream(sd.wind_file(tmp_path / "wind.nc", times, 10.0, 0.0, **GRID),
                                  sd.WIND_ROLES)}
    if three_d:
        waves = sd.wave_file(tmp_path / "waves.nc", times, 0.1, 0.0, 2.0, 6.0, period_name="tp",
                             **GRID)
        streams["waves"] = sd.stream(waves, {"hs": "hs", "tp": "tp"})
    return sd.config(tmp_path, mesh, data, modules={"oil": raw}, streams=streams, dt=600.0,
                     n_steps=n_steps, seeds=seeds, three_d=three_d, integrator="rk2", **kw)


def _info(cfg) -> str:
    import contextlib
    import io
    from kelp.cli.main import main
    out = io.StringIO()
    with contextlib.redirect_stdout(out), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert main(["info", str(cfg)]) == 0
    return out.getvalue()


@pytest.mark.parametrize("three_d", [False, True], ids=["2-D", "3-D"])
def test_released_slick(tmp_path, three_d):
    """A run with seed masses: every particle is ``SURFACED`` at depth 0 from its release, or in a
    3-D run a droplet of its own diameter below the surface, carries its mass in whole quanta
    (what is left and what evaporated add up to it exactly), and the store holds the attributes;
    ``kelp info`` prints the lines.

    Mutants: the initial status left out -> red; ``oil_q0`` in the store -> red."""
    seeds = [(5.0, 5.0, 0.0, 0.0, 0.1), (5.1, 5.0, 0.0, 600.0, 2.0)]
    cfg = _run_config(tmp_path, section(mass_max_kg=2.0), seeds=seeds, three_d=three_d)
    text = _info(cfg)
    assert ("  modules.oil:       mass: quantum 1.1920928955078125e-07 kg, max 2 kg (16777216 "
            "quanta); 2 seed masses 0.1-2 kg") in text
    out = sd.run(cfg)
    t = sd.traj(out["traj"])
    _q0, mass = ref.release_quanta([0.1, 2.0], 2.0 * 2.0 ** -24)
    assert mass[0] != 0.1
    evaporated = t["oil_mass_evap"][:, -1]
    assert (evaporated > 0.0).all() and np.array_equal(t["oil_mass"][:, -1] + evaporated, mass)
    slick = t["status"] == 6
    assert "oil_q0" not in t and ("oil_d" in t) is three_d
    if three_d:
        released = slick | (t["status"] == 1)
        assert slick[:, 0].any() and (t["z"][released] > 0.0).tolist() == (
            t["status"][released] == 1).tolist() == (t["oil_d"][released] > 0.0).tolist()
    else:
        assert slick[:, -1].all() and not t["z"][:, -1].any()
        assert (t["oil_n_entrained"] == 0).all()
    a = sd.attrs(out["traj"])
    assert (a["oil_windage"], a["oil_mass_max_kg"], a["oil_vertical"]) == (
        0.03, 2.0, "on" if three_d else "off")
    assert "oil_particle_mass_kg" not in a


def test_backward_slick(tmp_path):
    """The 2-D slick runs backward and the store names the module whose state is frozen."""
    cfg = _run_config(tmp_path, section(), seeds=[(5.0, 5.0)], time_dir=-1.0, start=3)
    assert sd.attrs(sd.run(cfg)["traj"])["backward_frozen_modules"] == "oil"


def test_forcing_cadence(tmp_path):
    """Daily winds give a warning above the default of 6 h, naming the key; none, and the value
    recorded, with 24 h; none for 6-hourly winds.

    Mutant: the limit not passed on -> red."""
    seeds = [(5.0, 5.0)]
    daily = _run_config(tmp_path / "a", section(), seeds=seeds, wind_every=24.0)
    (text,) = interval_warnings(daily)
    assert text.endswith(long_interval("oil", "max_forcing_interval_h", 21600))
    raised = _run_config(tmp_path / "b", section(max_forcing_interval_h=24), seeds=seeds,
                         wind_every=24.0)
    assert sd.attrs(sd.run(raised)["traj"])["oil_max_forcing_interval_s"] == 86400.0
    assert interval_warnings(_run_config(tmp_path / "c", section(), seeds=seeds,
                                         wind_every=6.0)) == []


@pytest.mark.parametrize("three_d", [False, True], ids=["2-D", "3-D"])
def test_release_depth_of_a_seed_file(tmp_path, three_d):
    """A depth in the seed file is refused in a 2-D run as in a 3-D run, by ``kelp info`` and by the
    run, before any output; a file of ``lon lat`` alone is accepted."""
    seeds = [(5.0, 5.0, 0.0), (5.1, 5.0, 0.0), (5.0, 5.1, 12.5)]
    cfg = _run_config(tmp_path / "a", section(), seeds=seeds, three_d=three_d)
    text = ("modules.oil: release depth 12.5 m at seed row 3; valid: 0 (a surface release; "
            "subsurface releases arrive in a later version)")
    assert info_error(cfg) == text
    from kelp.tracking import run_tracking
    assert refused(run_tracking, load_config(str(cfg))) == text
    assert not (tmp_path / "a" / "out.nc").exists()
    if not three_d:
        _info(_run_config(tmp_path / "b", section(), seeds=[(5.0, 5.0), (5.1, 5.0)]))
